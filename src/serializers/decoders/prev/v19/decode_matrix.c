/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "RG.h"
#include "GraphBLAS.h"
#include "../../../serializer_io.h"
#include "../../../../graph/graphcontext.h"
#include "../../../../graph/tensor/tensor.h"
#include "../../../../graph/graph_statistics.h"
#include "../../../../graph/delta_matrix/delta_matrix.h"

// decode tensors
static void _DecodeTensors
(
	SerializerIO rdb,     // RDB
	Delta_Matrix D,       // matrix to populate with tensors
	uint64_t *n_tensors,  // [output] number of tensors loaded
	uint64_t *n_elem      // [output] number of edges loaded
) {
	// format:
	//  total number of tensors
	//
	//  M - number of tensors
	//  tensors:
	//   tensor i index
	//   tensor j index
	//   tensor
	//
	//  DP - number of tensors
	//  tensors:
	//   tensor i index
	//   tensor j index
	//   tensor

	ASSERT(D         != NULL);
	ASSERT(n_elem    != NULL);
	ASSERT(n_tensors != NULL);

	*n_elem    = 0;
	*n_tensors = 0;

	// read number of tensors
	uint64_t n = SerializerIO_TryReadUnsigned(rdb);

	// no tensors, simply return
	if(n == 0) {
		return;
	}

	GrB_Matrix M  = Delta_Matrix_M  (D) ;
	GrB_Matrix DP = Delta_Matrix_DP (D) ;

	GrB_Matrix matrices[2] = {M, DP} ;

	for (int l = 0; l < 2; l++) {
		GrB_Matrix A = matrices[l] ;

		uint64_t _n_tensors = SerializerIO_TryReadUnsigned (rdb) ;

		// decode and set tensors
		for (uint64_t k = 0; k < _n_tensors; k++) {
			// read tensor i,j indicies
			GrB_Index i = SerializerIO_TryReadUnsigned (rdb) ;
			GrB_Index j = SerializerIO_TryReadUnsigned (rdb) ;

			// read tensor blob (a short read jumps to the landing pad)
			GrB_Index blob_size;
			void *blob = SerializerIO_TryReadBuffer (rdb, (size_t*)&blob_size) ;
			ASSERT (blob != NULL) ;

			GrB_Vector u;
			GrB_Info info =
				GxB_Vector_deserialize (&u, NULL, blob, blob_size, NULL) ;
			rm_free (blob) ;
			if (info != GrB_SUCCESS) {
				SerializerIO_SetError (rdb,
						EMSG_DECODE_GRB, "deserializing tensor",
						(int) info, (unsigned long long) i,
						(unsigned long long) j) ;
				return ;
			}

			// update number of elements loaded
			GrB_Index nvals;
			info = GrB_Vector_nvals (&nvals, u) ;
			ASSERT (info == GrB_SUCCESS) ;
			// a tensor holds at least two edges, a single edge is stored
			// as a scalar entry
			if (nvals < 2) {
				GrB_Vector_free (&u) ;
				SerializerIO_SetError (rdb,
						EMSG_DECODE_MATRIX_MALFORMED, "tensor with too few edges",
						(unsigned long long) i, (unsigned long long) j,
						(unsigned long long) nvals) ;
				return ;
			}
			*n_elem += nvals;

			// set tensor
			uint64_t v = SET_MSB ((uint64_t)(uintptr_t) u) ;
			info = GrB_Matrix_setElement_UINT64 (A, v, i, j) ;
			if (info != GrB_SUCCESS) {
				GrB_Vector_free (&u) ;
				SerializerIO_SetError (rdb,
						EMSG_DECODE_GRB, "setting tensor",
						(int) info, (unsigned long long) i,
						(unsigned long long) j) ;
				return ;
			}
		}

		// set number of loaded tensors
		*n_tensors += _n_tensors;
	}
}

static void _decode_and_load_vector
(
	SerializerIO rdb,
	GrB_Vector *v
) {
	// format:
	//   array
	//   type name
	//   number of entries
	//   number of bytes
	//   handeling

	ASSERT (v   != NULL) ;
	ASSERT (rdb != NULL) ;

	void *arr;              // vector's data
	size_t n;               // number of bytes read
	uint64_t n_entries;     // number of entries
	uint64_t n_bytes;       // data size in bytes
	int handling;           // memory owner GraphBLAS / App
	char   *t_name;         // type name
	GrB_Info info;

	// load vector from stream (a short read jumps to the landing pad)
	arr       = SerializerIO_TryReadBuffer   (rdb, &n) ;
	t_name    = SerializerIO_TryReadCString  (rdb) ;
	n_entries = SerializerIO_TryReadUnsigned (rdb) ;
	n_bytes   = SerializerIO_TryReadUnsigned (rdb) ;
	handling  = SerializerIO_TryReadSigned   (rdb) ;

	// the declared size must match the bytes actually read; GraphBLAS trusts it
	if (n != n_bytes) {
		rm_free (arr) ;
		rm_free (t_name) ;
		*v = NULL ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_MATRIX_MALFORMED, "vector byte count", n,
				(unsigned long long) n_bytes) ;
		return ;
	}

	// get GrB_Type
	GrB_Type t;  // data type
	// an unrecognized name is not an error to GraphBLAS: it returns NULL
	info = GxB_Type_from_name (&t, t_name) ;
	if (info != GrB_SUCCESS || t == NULL) {
		if (info != GrB_SUCCESS) {
			SerializerIO_SetError (rdb,
					EMSG_DECODE_GRB, "resolving a matrix value type",
					(int) info, t_name) ;
		} else {
			SerializerIO_SetError (rdb, EMSG_DECODE_MATRIX_MALFORMED, "unknown value type",
					t_name) ;
		}
		rm_free (t_name) ;
		rm_free (arr) ;
		*v = NULL ;
		return ;
	}
	rm_free (t_name) ;

	// GraphBLAS checks n_entries * type size against n_bytes without guarding
	// the product; an overflowing count passes and reads past the buffer
	size_t t_size = 0 ;
	GxB_Type_size (&t_size, t) ;
	if (t_size == 0 || n_entries > n_bytes / t_size) {
		rm_free (arr) ;
		*v = NULL ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_MATRIX_MALFORMED, "vector entry count",
				(unsigned long long) n_entries, (unsigned long long) n_bytes) ;
		return ;
	}

	// load vector
	info = GrB_Vector_new (v, t, 0) ;
	if (info != GrB_SUCCESS) {
		rm_free (arr) ;
		*v = NULL ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_GRB, "creating a matrix vector", (int) info) ;
		return ;
	}

	info = GxB_Vector_load (*v, &arr, t, n_entries, n_bytes, handling, NULL) ;
	if (info != GrB_SUCCESS) {
		// on failure GraphBLAS leaves 'arr' with us
		rm_free (arr) ;
		GrB_Vector_free (v) ;
		*v = NULL ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_GRB, "loading a matrix vector", (int) info) ;
	}
}

// decode a GraphBLAS matrix
static GrB_Matrix _Decode_GrB_Matrix
(
	SerializerIO rdb  // stream
) {
	// format:
	//  GraphBLAS container
	//  unloaded matrix components

	// decode container
	size_t n;
	GxB_Container container;

	container = SerializerIO_TryReadBuffer (rdb, &n) ;

	// a wrong-sized buffer can't be a container; writing its fields would
	// overflow the allocation (a short read already jumped to the landing pad)
	if (n != sizeof(struct GxB_Container_struct)) {
		rm_free (container) ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_MATRIX_MALFORMED, "container size", n,
				sizeof (struct GxB_Container_struct)) ;
		return NULL ;
	}

	// nullify container's vectors
    container->p = NULL ;
    container->h = NULL ;
    container->b = NULL ;
    container->i = NULL ;
    container->x = NULL ;
    container->Y = NULL ;

	_decode_and_load_vector (rdb, &container->x) ;
	_decode_and_load_vector (rdb, &container->h) ;
	_decode_and_load_vector (rdb, &container->p) ;
	_decode_and_load_vector (rdb, &container->i) ;
	_decode_and_load_vector (rdb, &container->b) ;

	// load A from the container
	GrB_Matrix A;
	GrB_Info info;

	info = GrB_Matrix_new (&A, GrB_BOOL, 0, 0) ;  // matrix type doesn't matter
	ASSERT (info == GrB_SUCCESS) ;

	info = GxB_load_Matrix_from_Container (A, container, NULL) ;
	if (info != GrB_SUCCESS) {
		GrB_Matrix_free (&A) ;
		GxB_Container_free (&container) ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_GRB, "loading a matrix", (int) info) ;
		return NULL ;
	}

	// A is now back to its original state. The container and its p,h,b,i,x
	// GrB_Vectors exist but its vectors all have length 0.

	info = GxB_Container_free (&container) ; // does several O(1)-sized free’s
	ASSERT (info == GrB_SUCCESS) ;

	return A;
}

// a loaded matrix keeps the dimensions its writer gave it, and every reader of
// the graph assumes a node axis is no longer than Graph_RequiredMatrixDim: a
// traversal multiplies a frontier of exactly that size by the matrix, GraphBLAS
// rejects a larger operand with GrB_DIMENSION_MISMATCH, and a release build
// does not check it, so the traversal finds nothing and logs nothing
//
// a writer other than this implementation can size its capacity differently
// (a Rust master grows it in 25% steps), so cut a node axis that is longer than
// the node capacity. entries are indexed by node id and every id is below the
// capacity, so none is dropped. a shorter matrix is grown by the
// synchronization policy
//
// the axes are limited separately because not every axis counts nodes: the
// columns of the node-labels matrix are label ids, and cutting them to the node
// capacity would drop the labels of a graph with more labels than that
static void _ClampDimensions
(
	SerializerIO rdb,    // RDB
	Delta_Matrix D,      // loaded delta matrix
	GrB_Index max_rows,  // longest row axis kept
	GrB_Index max_cols   // longest column axis kept
) {
	GrB_Index nrows = 0 ;
	GrB_Index ncols = 0 ;

	GrB_Info info = Delta_Matrix_nrows (&nrows, D) ;
	ASSERT (info == GrB_SUCCESS) ;
	info = Delta_Matrix_ncols (&ncols, D) ;
	ASSERT (info == GrB_SUCCESS) ;

	if (nrows <= max_rows && ncols <= max_cols) {
		return ;
	}

	info = Delta_Matrix_resize (D, nrows < max_rows ? nrows : max_rows,
			ncols < max_cols ? ncols : max_cols) ;
	if (info != GrB_SUCCESS) {
		SerializerIO_SetError (rdb,
				EMSG_DECODE_GRB, "resizing a delta matrix", (int) info) ;
	}
}

// decode matrix
static void _Decode_Delta_Matrix
(
	SerializerIO rdb,    // RDB
	Delta_Matrix D,      // delta matrix to populate
	GrB_Index min_cols   // columns kept even past D's own, 0 for none
) {
	// format:
	//  M
	//  DP
	//  DM

	ASSERT (D   != NULL) ;
	ASSERT (rdb != NULL) ;

	// D is the graph's matrix of this kind, handed out by a Graph_Get*Matrix
	// getter, which sized it for the graph's node capacity in both axes, so
	// its dimensions are what the loaded matrix is held to. read them before
	// setMatrices replaces D's contents
	GrB_Index max_rows = 0 ;
	GrB_Index max_cols = 0 ;
	GrB_Info dims_info = Delta_Matrix_nrows (&max_rows, D) ;
	ASSERT (dims_info == GrB_SUCCESS) ;
	dims_info = Delta_Matrix_ncols (&max_cols, D) ;
	ASSERT (dims_info == GrB_SUCCESS) ;
	if (max_cols < min_cols) {
		max_cols = min_cols ;
	}

	GrB_Matrix M  = _Decode_GrB_Matrix (rdb) ;
	GrB_Matrix DP = _Decode_GrB_Matrix (rdb) ;
	GrB_Matrix DM = _Decode_GrB_Matrix (rdb) ;

	// defensive: _Decode_GrB_Matrix jumps on a decode failure, so reaching here
	// with a NULL matrix shouldn't happen; free any that decoded and bail
	if (M == NULL || DP == NULL || DM == NULL) {
		if (M  != NULL) GrB_Matrix_free (&M) ;
		if (DP != NULL) GrB_Matrix_free (&DP) ;
		if (DM != NULL) GrB_Matrix_free (&DM) ;
		return ;
	}

	GrB_Info info = Delta_Matrix_setMatrices (D, &M, &DP, &DM) ;
	if (info != GrB_SUCCESS) {
		if (M  != NULL) GrB_Matrix_free (&M) ;
		if (DP != NULL) GrB_Matrix_free (&DP) ;
		if (DM != NULL) GrB_Matrix_free (&DM) ;
		SerializerIO_SetError (rdb,
				EMSG_DECODE_GRB, "setting a delta matrix", (int) info) ;
		return ;
	}

	_ClampDimensions (rdb, D, max_rows, max_cols) ;
}

// decode label matrices from rdb
void RdbLoadLabelMatrices_v19
(
	SerializerIO rdb,  // RDB
	Graph *g           // graph
) {
	// format:
	//  number of label matrices
	//   label id
	//   matrix

	ASSERT(g   != NULL);
	ASSERT(rdb != NULL);

	// read number of label matricies: one per label
	uint64_t n = SerializerIO_TryReadUnsigned(rdb);
	uint64_t label_count = Graph_LabelTypeCount(g);
	if(n != label_count) {
		SerializerIO_SetError(rdb, EMSG_DECODE_LABEL_MATRIX_COUNT,
				(unsigned long long) n, (unsigned long long) label_count);
		return;
	}

	// decode each label matrix
	for(uint64_t i = 0; i < n; i++) {
		// read label ID, validated before narrowing to LabelID
		// (a short read jumps to the landing pad)
		uint64_t l = SerializerIO_TryReadUnsigned(rdb);

		// label matrices are encoded in id order; l must equal i
		// this rejects a duplicate or out-of-order id, which would otherwise
		// decode two matrices onto one label and leave another label empty
		if(l != i) {
			SerializerIO_SetError(rdb, EMSG_DECODE_MATRIX_ORDER, "label",
					(unsigned long long) l);
			return;
		}

		Delta_Matrix lbl = Graph_GetLabelMatrix(g, l);

		GrB_Index nvals;
		Delta_Matrix_nvals(&nvals, lbl);
		if(nvals != 0) {
			SerializerIO_SetError(rdb, EMSG_DECODE_MATRIX_TWICE, "label");
			return;
		}

		_Decode_Delta_Matrix(rdb, lbl, 0);
	}
}

// decode relationship matrices from rdb
void RdbLoadRelationMatrices_v19
(
	SerializerIO rdb,  // RDB
	Graph *g           // graph
) {
	// format:
	//   relation id   X N
	//   matrix        X N
	//   tensors count X N
	//   tensors

	ASSERT(g   != NULL);
	ASSERT(rdb != NULL);

	GrB_Info info;

	// number of relation matricies
	int n = Graph_RelationTypeCount (g) ;

	// decode relationship matrices
	for (int i = 0; i < n; i++) {
		// read relation ID, compared before narrowing to RelationID
		// (a short read jumps to the landing pad)
		uint64_t r = SerializerIO_TryReadUnsigned (rdb) ;

		// relation matrices are encoded in id order
		if (r != (uint64_t) i) {
			SerializerIO_SetError (rdb, EMSG_DECODE_MATRIX_ORDER, "relation") ;
			return ;
		}

		// plant M matrix
		Delta_Matrix DR = Graph_GetRelationMatrix (g, r, false) ;

		GrB_Index nvals;
		Delta_Matrix_nvals (&nvals, DR) ;
		if (nvals != 0) {
			SerializerIO_SetError (rdb, EMSG_DECODE_MATRIX_TWICE, "relation") ;
			return ;
		}

		_Decode_Delta_Matrix(rdb, DR, 0);

		// decode tensors
		uint64_t n_elem    = 0;  // number of tensor edges
		uint64_t n_tensors = 0;  // number of tensors in matrix
		_DecodeTensors (rdb, DR, &n_tensors, &n_elem) ;

		// update graph edge statistics
		// number of edges of type 'r' equals to:
		// |R| - n_tensors + n_elem
		info = Delta_Matrix_nvals (&nvals, DR) ;
		ASSERT (info == GrB_SUCCESS) ;

		GraphStatistics_IncEdgeCount (&g->stats, r, nvals - n_tensors + n_elem) ;
	}
}

// decode adjacency matrix
void RdbLoadAdjMatrix_v19
(
	SerializerIO rdb,  // RDB
	Graph *g           // graph
) {
	// format:
	//   adjacency matrix

	ASSERT(g   != NULL);
	ASSERT(rdb != NULL);

	Delta_Matrix adj = Graph_GetAdjacencyMatrix(g, false);
	_Decode_Delta_Matrix(rdb, adj, 0);
}

// decode labels matrix
void RdbLoadLblsMatrix_v19
(
	SerializerIO rdb,  // RDB
	Graph *g           // graph
) {
	// format:
	//   lbls matrix

	ASSERT(g   != NULL);
	ASSERT(rdb != NULL);

	Delta_Matrix lbl = Graph_GetNodeLabelMatrix(g);

	// nodes x labels: the columns are label ids, and the label ids past the
	// matrix's own columns must not be cut, so the label count is the floor
	_Decode_Delta_Matrix(rdb, lbl, Graph_LabelTypeCount (g));
}
