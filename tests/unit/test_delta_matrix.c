/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "src/util/rmalloc.h"
#include "src/configuration/config.h"
#include "src/graph/tensor/tensor.h"
#include "src/graph/delta_matrix/delta_utils.h"
#include "src/graph/delta_matrix/delta_matrix_iter.h"
#include <time.h>
#include <string.h>

void setup();
void tearDown();

#define TEST_INIT setup();
#define TEST_FINI tearDown();
#include "acutest.h"
#include "globals.h"

#define MATRIX_EMPTY(M)               \
	({                                \
		GrB_Matrix_nvals(&nvals, M);  \
		TEST_CHECK(nvals == 0);       \
	}) 

#define MATRIX_NOT_EMPTY(M)           \
	({                                \
		GrB_Matrix_nvals(&nvals, M);  \
		TEST_CHECK(nvals != 0);       \
	}) 

#define M_EMPTY()   MATRIX_EMPTY(M)
#define DP_EMPTY()  MATRIX_EMPTY(DP)
#define DM_EMPTY()  MATRIX_EMPTY(DM)

#define M_NOT_EMPTY()   MATRIX_NOT_EMPTY(M)
#define DP_NOT_EMPTY()  MATRIX_NOT_EMPTY(DP)
#define DM_NOT_EMPTY()  MATRIX_NOT_EMPTY(DM)

void setup() {
	// use the malloc family for allocations
	Alloc_Reset();

	// initialize GraphBLAS
	GrB_init(GrB_NONBLOCKING);

	// all matrices in CSR format
	GxB_Global_Option_set(GxB_FORMAT, GxB_BY_ROW);

	// set delta matrix flush threshold
	Config_Option_set(Config_DELTA_MAX_PENDING_CHANGES, "10000", NULL);
}

void tearDown() {
	GrB_finalize();
}

// nvals(A + B) == nvals(A) == nvals(B)
void CHECK_GrB_Matrices_EQ
(
	const GrB_Matrix A, 
	const GrB_Matrix B, 
	const GrB_BinaryOp eq
) {
	GrB_Type    t_A                 =  NULL;
	GrB_Type    t_B                 =  NULL;
	GrB_Matrix  C                   =  NULL;
	GrB_Info    info                =  GrB_SUCCESS;
	GrB_Index   nvals_A             =  0;
	GrB_Index   nvals_B             =  0;
	GrB_Index   nvals_C             =  0;
	GrB_Index   nrows_A             =  0;
	GrB_Index   ncols_A             =  0;
	GrB_Index   nrows_B             =  0;
	GrB_Index   ncols_B             =  0;

	//--------------------------------------------------------------------------
	// type(A) == type(B)
	//--------------------------------------------------------------------------

	info = GxB_Matrix_type(&t_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GxB_Matrix_type(&t_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(t_A == t_B);

	//--------------------------------------------------------------------------
	// dim(A) == dim(B)
	//--------------------------------------------------------------------------

	info = GrB_Matrix_nrows(&nrows_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_ncols(&ncols_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_nrows(&nrows_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_ncols(&ncols_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_CHECK(nrows_A == nrows_B);
	TEST_CHECK(ncols_A == ncols_B);

	//--------------------------------------------------------------------------
	// NNZ(A) == NNZ(B)
	//--------------------------------------------------------------------------

	info =GrB_Matrix_nvals(&nvals_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_nvals(&nvals_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// structure(A) == structure(B)
	//--------------------------------------------------------------------------

	info = GrB_Matrix_new(&C, GrB_BOOL, nrows_A, ncols_A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_eWiseMult_BinaryOp(C, NULL, NULL, eq, A, B, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_nvals(&nvals_C, C);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_CHECK(nvals_C == nvals_A);
	TEST_CHECK(nvals_C == nvals_B);

	bool ok = true;
	info = GrB_Matrix_reduce_BOOL(&ok, NULL, GrB_LAND_MONOID_BOOL, C, NULL);
	TEST_CHECK(ok);

	// clean up
	info = GrB_Matrix_free(&C);
	TEST_ASSERT(info == GrB_SUCCESS);
}

// nvals(A + B) == nvals(A) == nvals(B)
void ASSERT_GrB_Matrices_EQ(const GrB_Matrix A, const GrB_Matrix B) {
	GrB_Type    t_A                 =  NULL;
	GrB_Type    t_B                 =  NULL;
	GrB_Matrix  C                   =  NULL;
	GrB_Info    info                =  GrB_SUCCESS;
	GrB_Index   nvals_A             =  0;
	GrB_Index   nvals_B             =  0;
	GrB_Index   nvals_C             =  0;
	GrB_Index   nrows_A             =  0;
	GrB_Index   ncols_A             =  0;
	GrB_Index   nrows_B             =  0;
	GrB_Index   ncols_B             =  0;

	//--------------------------------------------------------------------------
	// type(A) == type(B)
	//--------------------------------------------------------------------------

	info = GxB_Matrix_type(&t_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GxB_Matrix_type(&t_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(t_A == t_B);

	//--------------------------------------------------------------------------
	// dim(A) == dim(B)
	//--------------------------------------------------------------------------

	info = GrB_Matrix_nrows(&nrows_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_ncols(&ncols_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_nrows(&nrows_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_ncols(&ncols_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_CHECK(nrows_A == nrows_B);
	TEST_CHECK(ncols_A == ncols_B);

	//--------------------------------------------------------------------------
	// NNZ(A) == NNZ(B)
	//--------------------------------------------------------------------------

	info = GrB_Matrix_nvals(&nvals_A, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_nvals(&nvals_B, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// structure(A) == structure(B)
	//--------------------------------------------------------------------------

	info = GrB_Matrix_new(&C, GrB_BOOL, nrows_A, ncols_A);
	TEST_ASSERT(info == GrB_SUCCESS);

	GrB_BinaryOp op = t_A == GrB_BOOL? GrB_EQ_BOOL: GrB_EQ_UINT64;
	info = GrB_Matrix_eWiseMult_BinaryOp(C, NULL, NULL, op, A, B, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_nvals(&nvals_C, C);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_CHECK(nvals_C == nvals_A);
	TEST_CHECK(nvals_C == nvals_B);

	bool ok = true;
	info = GrB_Matrix_reduce_BOOL(&ok, NULL, GrB_LAND_MONOID_BOOL, C, NULL);
	TEST_CHECK(ok);

	// clean up
	info = GrB_Matrix_free(&C);
	TEST_ASSERT(info == GrB_SUCCESS);
}

// make a matrix for testing
// if transpose is false, will return:
// [ . . . . ] A row with entries in M
// [ - - - - ] A row with deleted entries (in M and DM)
// [ + + + + ] A row with added entries (in DP)
// [         ] A row with no entries
Delta_Matrix make_test_matrix
(
	bool transpose
) {
	GrB_Info info = GrB_SUCCESS;
	Delta_Matrix A = NULL;

	// create a new delta matrix
	info = Delta_Matrix_new(&A, GrB_BOOL, 4, 4, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	for(int i = 0; i < 4; ++i){

		int j = 0;

		Delta_Matrix_setElement_BOOL(A, transpose? j : i, transpose? i : j);
		j = 1;

		Delta_Matrix_setElement_BOOL(A, transpose? j : i, transpose? i : j);
	}
	
	Delta_Matrix_wait(A, true);

	for(int i = 0; i < 4; ++i){

		int j = 1;

		Delta_Matrix_removeElement(A, transpose? j : i, transpose? i : j);
		j = 2;

		Delta_Matrix_setElement_BOOL(A, transpose? j : i, transpose? i : j);
	}

	return A;
}

// test RGMatrix initialization
void test_RGMatrix_new() {
	Delta_Matrix  A     = NULL;
	GrB_Matrix    M     = NULL;
	GrB_Matrix    DP    = NULL;
	GrB_Matrix    DM    = NULL;
	GrB_Type      t     = GrB_UINT64;
	GrB_Info      info  = GrB_SUCCESS;
	GrB_Index     nvals = 0;
	GrB_Index     nrows = 100;
	GrB_Index     ncols = 100;

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M  = DELTA_MATRIX_M(A);
	DP = DELTA_MATRIX_DELTA_PLUS(A);
	DM = DELTA_MATRIX_DELTA_MINUS(A);

	// uint64 matrix always maintain transpose
	TEST_ASSERT(DELTA_MATRIX_MAINTAIN_TRANSPOSE(A));

	// a new empty matrix should be synced
	// no data in either DP or DM
	TEST_ASSERT(Delta_Matrix_Synced(A));

	// test M, DP and DM hyper switch
	int format;
	double hyper_switch;

	// M should be either hyper-sparse or sparse
	GxB_Matrix_Option_get(M, GxB_SPARSITY_CONTROL, &format);
	TEST_ASSERT(format == (GxB_SPARSE | GxB_HYPERSPARSE));

	// DP should always be hyper
	GxB_Matrix_Option_get(DP, GxB_HYPER_SWITCH, &hyper_switch);
	TEST_ASSERT(hyper_switch == GxB_ALWAYS_HYPER);
	GxB_Matrix_Option_get(DP, GxB_SPARSITY_CONTROL, &format);
	TEST_ASSERT(format == GxB_HYPERSPARSE);

	// DM should always be hyper
	GxB_Matrix_Option_get(DM, GxB_HYPER_SWITCH, &hyper_switch);
	TEST_ASSERT(hyper_switch == GxB_ALWAYS_HYPER);
	GxB_Matrix_Option_get(DM, GxB_SPARSITY_CONTROL, &format);
	TEST_ASSERT(format == GxB_HYPERSPARSE);

	// matrix should be empty
	M_EMPTY();
	DP_EMPTY(); 
	DM_EMPTY();
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);

	t = GrB_BOOL;

	info = Delta_Matrix_new(&A, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M   =  DELTA_MATRIX_M(A);
	DP  =  DELTA_MATRIX_DELTA_PLUS(A);
	DM  =  DELTA_MATRIX_DELTA_MINUS(A);

	TEST_ASSERT(!(DELTA_MATRIX_MAINTAIN_TRANSPOSE(A)));

	// a new empty matrix should be synced
	// no data in either DP or DM
	TEST_ASSERT(Delta_Matrix_Synced(A));

	// matrix should be empty
	M_EMPTY();
	DP_EMPTY(); 
	DM_EMPTY();

	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
}

// setting an empty entry
// M[i,j] = 1
void test_RGMatrix_simple_set() {
	GrB_Type      t      =  GrB_UINT64;
	Delta_Matrix  A      =  NULL;
	GrB_Matrix    M      =  NULL;
	GrB_Matrix    DP     =  NULL;
	GrB_Matrix    DM     =  NULL;
	GrB_Info      info   =  GrB_SUCCESS;
	GrB_Index     nvals  =  0;
	GrB_Index     nrows  =  100;
	GrB_Index     ncols  =  100;
	GrB_Index     i      =  0;
	GrB_Index     j      =  1;
	uint64_t      x      =  1;

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// set element at position i,j
	//--------------------------------------------------------------------------

	info = Delta_Matrix_setElement_UINT64(A, x, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// make sure element at position i,j exists
	info = Delta_Matrix_extractElement_UINT64(&x, A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);
	TEST_CHECK(x == 1);
	
	// matrix should contain a single element
	Delta_Matrix_nvals(&nvals, A);
	TEST_CHECK(nvals == 1);

	// get internal matrices
	M   =  DELTA_MATRIX_M(A);
	DP  =  DELTA_MATRIX_DELTA_PLUS(A);
	DM  =  DELTA_MATRIX_DELTA_MINUS(A);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// All matrices should be empty
	M_EMPTY();
	DM_EMPTY();
	DP_NOT_EMPTY();

	//--------------------------------------------------------------------------
	// set already existing entry
	//--------------------------------------------------------------------------

	// flush matrix
	Delta_Matrix_wait(A, false);

	// introduce existing entry
	info = Delta_Matrix_setElement_UINT64(A, x, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// All matrices should be empty
	M_EMPTY();
	DM_EMPTY();
	DP_NOT_EMPTY();

	// clean up
	Delta_Matrix_free(&A);
	TEST_CHECK(A == NULL);
}

// multiple delete scenarios
void test_RGMatrix_del() {
	GrB_Type       t                   =  GrB_UINT64;
	Delta_Matrix   A                   =  NULL;
	GrB_Matrix     M                   =  NULL;
	GrB_Matrix     DP                  =  NULL;
	GrB_Matrix     DM                  =  NULL;
	GrB_Info       info                =  GrB_SUCCESS;
	GrB_Index      nvals               =  0;
	GrB_Index      nrows               =  100;
	GrB_Index      ncols               =  100;
	GrB_Index      i                   =  0;
	GrB_Index      j                   =  1;
	uint64_t       x                   =  1;

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M                   =  DELTA_MATRIX_M(A);
	DP                  =  DELTA_MATRIX_DELTA_PLUS(A);
	DM                  =  DELTA_MATRIX_DELTA_MINUS(A);	

	//--------------------------------------------------------------------------
	// remove none flushed addition
	//--------------------------------------------------------------------------

	// set element at position i,j
	info = Delta_Matrix_setElement_UINT64(A, x, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// remove element at position i,j
	info = Delta_Matrix_removeElement(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	// Matrix should be empty
	M_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// remove flushed addition
	//--------------------------------------------------------------------------

	// set element at position i,j
	info = Delta_Matrix_setElement_UINT64(A, x, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// force sync
	// entry should migrated from 'delta-plus' to 'M'
	info = Delta_Matrix_wait(A, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// remove element at position i,j
	info = Delta_Matrix_removeElement(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	// Matrix should be empty
	M_NOT_EMPTY();
	DM_NOT_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// flush
	//--------------------------------------------------------------------------

	info = Delta_Matrix_wait(A, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// entry should be removed from both 'delta-minus' and 'M'
	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	// Matrix should be empty
	M_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------

	// commit an entry M[i,j] = 1
	// delete entry del DM[i,j] = true
	// re-introduce entry DM[i,j] = 0, M[i,j] = 2
	// delete entry DM[i,j] = true
	// commit
	// M[i,j] = 0, DP[i,j] = 0, DM[i,j] = 0

	//--------------------------------------------------------------------------
	// commit an entry M[i,j] = 1
	//--------------------------------------------------------------------------

	// set element at position i,j
	info = Delta_Matrix_setElement_UINT64(A, 1, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// force sync
	info = Delta_Matrix_wait(A, true);

	// M should contain a single element
	M_NOT_EMPTY();
	DP_EMPTY();
	DM_EMPTY();

	//--------------------------------------------------------------------------
	// delete entry del DM[i,j] = true
	//--------------------------------------------------------------------------

	// remove element at position i,j
	info = Delta_Matrix_removeElement(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	M_NOT_EMPTY();
	DP_EMPTY();
	DM_NOT_EMPTY();

	//--------------------------------------------------------------------------
	// introduce an entry DP[i,j] = 2
	//--------------------------------------------------------------------------

	// set element at position i,j
	info = Delta_Matrix_setElement_UINT64(A, 2, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// M should contain a single element
	M_NOT_EMPTY();
	DP_EMPTY();
	DM_EMPTY();

	//--------------------------------------------------------------------------
	// commit
	//--------------------------------------------------------------------------

	// force sync
	info = Delta_Matrix_wait(A, true);

	//--------------------------------------------------------------------------
	// M[i,j] = 2, DP[i,j] = 0, DM[i,j] = 0
	//--------------------------------------------------------------------------

	info = Delta_Matrix_extractElement_UINT64(&x, A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);
	TEST_ASSERT(2 == x);

	M_NOT_EMPTY();
	DP_EMPTY();
	DM_EMPTY();

	//--------------------------------------------------------------------------
	// clean up
	//--------------------------------------------------------------------------

	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
}

// multiple delete entry scenarios
void test_RGMatrix_del_entry() {
	GrB_Type    t               =  GrB_UINT64;
	Tensor      A               =  NULL;
	GrB_Matrix  M               =  NULL;
	GrB_Matrix  DP              =  NULL;
	GrB_Matrix  DM              =  NULL;
	GrB_Info    info            =  GrB_SUCCESS;
	GrB_Index   nvals           =  0;
	GrB_Index   nrows           =  100;
	GrB_Index   ncols           =  100;
	GrB_Index   i               =  0;
	GrB_Index   j               =  1;
	uint64_t    x               =  1;
	bool        entry_deleted   =  false;
	Edge        edges[1]        = {{.id = x, .src_id = i, .dest_id = j}};

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M  = DELTA_MATRIX_M(A);
	DP = DELTA_MATRIX_DELTA_PLUS(A);
	DM = DELTA_MATRIX_DELTA_MINUS(A);	

	//--------------------------------------------------------------------------
	// remove none existing entry ---- No longer supported ----
	//--------------------------------------------------------------------------
	// Tensor_RemoveElements(A, edges, 1, NULL);

	//--------------------------------------------------------------------------
	// remove none flushed addition
	//--------------------------------------------------------------------------

	// set element at position i,j
	Tensor_SetElement(A, i, j, x);

	// remove element at position i,j
	Tensor_RemoveElements(A, edges, 1, NULL);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	M_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// remove flushed addition
	//--------------------------------------------------------------------------

	// set element at position i,j
	Tensor_SetElement(A, i, j, x);

	// force sync
	// entry should migrated from 'delta-plus' to 'M'
	info = Delta_Matrix_wait(A, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// remove element at position i,j
	Tensor_RemoveElements(A, edges, 1, NULL);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_CHECK(nvals == 0);

	M_NOT_EMPTY();
	DM_NOT_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// flush
	//--------------------------------------------------------------------------

	info = Delta_Matrix_wait(A, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// entry should be removed from both 'delta-minus' and 'M'
	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 0);

	M_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------

	// commit an entry M[i,j] = 1
	// delete entry del DM[i,j] = true
	// re-introduce entry DM[i,j] = 0, M[i,j] = 2
	// delete entry DM[i,j] = true
	// commit
	// M[i,j] = 0, DP[i,j] = 0, DM[i,j] = 0

	//--------------------------------------------------------------------------
	// commit an entry M[i,j] = 1
	//--------------------------------------------------------------------------

	// set element at position i,j
	Tensor_SetElement(A, i, j, 1);

	// force sync
	info = Delta_Matrix_wait(A, true);

	// M should contain a single element
	M_NOT_EMPTY();
	DP_EMPTY();
	DM_EMPTY();

	//--------------------------------------------------------------------------
	// delete entry del DM[i,j] = true
	//--------------------------------------------------------------------------

	// remove element at position i,j
	Tensor_RemoveElements(A, edges, 1, NULL);

	M_NOT_EMPTY();
	DP_EMPTY();
	DM_NOT_EMPTY();

	//--------------------------------------------------------------------------
	// introduce an entry DP[i,j] = 2
	//--------------------------------------------------------------------------

	// set element at position i,j
	Tensor_SetElement(A, i, j, 2);

	// M should contain a single element
	M_NOT_EMPTY();
	DP_EMPTY();
	DM_EMPTY();

	//--------------------------------------------------------------------------
	// commit
	//--------------------------------------------------------------------------

	// force sync
	info = Delta_Matrix_wait(A, true);

	//--------------------------------------------------------------------------
	// M[i,j] = 2, DP[i,j] = 0, DM[i,j] = 0
	//--------------------------------------------------------------------------

	M_NOT_EMPTY();
	DP_EMPTY();
	DM_EMPTY();

	//--------------------------------------------------------------------------
	// clean up
	//--------------------------------------------------------------------------

	Tensor_free(&A);
	TEST_ASSERT(A == NULL);
}

void test_RGMatrix_set() {
	GrB_Type       t     = GrB_BOOL;
	Delta_Matrix   A     = NULL;
	GrB_Matrix     M     = NULL;
	GrB_Matrix     DP    = NULL;
	GrB_Matrix     DM    = NULL;
	GrB_Info       info  = GrB_SUCCESS;
	GrB_Index      nvals = 0;
	GrB_Index      nrows = 100;
	GrB_Index      ncols = 100;
	GrB_Index      i     = 0;
	GrB_Index      j     = 1;

	info = Delta_Matrix_new(&A, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	M     = DELTA_MATRIX_M(A);
	DP    = DELTA_MATRIX_DELTA_PLUS(A);
	DM    = DELTA_MATRIX_DELTA_MINUS(A);	

	//--------------------------------------------------------------------------
	// Set element that marked for deletion
	//--------------------------------------------------------------------------

	// set element at position i,j
	info = Delta_Matrix_setElement_BOOL(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// force sync
	// entry should migrated from 'delta-plus' to 'M'
	Delta_Matrix_wait(A, true);

	// set element at position i,j
	info = Delta_Matrix_removeElement(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);
	
	// set element at position i,j
	info = Delta_Matrix_setElement_BOOL(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// A should be empty
	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 1);

	// M should contain a single element
	M_NOT_EMPTY();
	DM_EMPTY();
	DP_EMPTY();


	//--------------------------------------------------------------------------
	// clean up
	//--------------------------------------------------------------------------

	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
}

// flush simple addition
void test_RGMatrix_flus() {
	GrB_Type       t      =  GrB_BOOL;
	Delta_Matrix   A      =  NULL;
	GrB_Matrix     M      =  NULL;
	GrB_Matrix     DP     =  NULL;
	GrB_Matrix     DM     =  NULL;
	GrB_Info       info   =  GrB_SUCCESS;
	GrB_Index      nvals  =  0;
	GrB_Index      nrows  =  100;
	GrB_Index      ncols  =  100;
	GrB_Index      i      =  0;
	GrB_Index      j      =  1;
	bool           sync   =  false;

	info = Delta_Matrix_new(&A, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	// set element at position i,j
	info = Delta_Matrix_setElement_BOOL(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M  = DELTA_MATRIX_M(A);
	DP = DELTA_MATRIX_DELTA_PLUS(A);
	DM = DELTA_MATRIX_DELTA_MINUS(A);

	//--------------------------------------------------------------------------
	// flush matrix, no sync
	//--------------------------------------------------------------------------
	
	// wait, don't force sync
	sync = false;
	Delta_Matrix_wait(A, sync);

	M_EMPTY();
	DM_EMPTY();

	// DP should contain a single element
	DP_NOT_EMPTY();

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);

	Delta_Matrix_nvals(&nvals, A);
	TEST_ASSERT(nvals == 1);

	M_NOT_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	// clean up
	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
}

//------------------------------------------------------------------------------
// transpose test
//------------------------------------------------------------------------------

// M[i,j] = x, M[i,j] = y
void test_GRMatrix_managed_transposed() {
	GrB_Type      t              =  GrB_UINT64;
	Delta_Matrix  T              =  NULL;  // A transposed
	GrB_Matrix    M              =  NULL;  // primary internal matrix
	GrB_Matrix    DP             =  NULL;  // delta plus internal matrix
	GrB_Matrix    DM             =  NULL;  // delta minus internal matrix
	GrB_Info      info           =  GrB_SUCCESS;
	GrB_Index     nvals          =  0;
	GrB_Index     nrows          =  100;
	GrB_Index     ncols          =  100;
	GrB_Index     i              =  0;
	GrB_Index     j              =  1;
	uint64_t      x              =  0;  // M[i,j] = x
	bool          entry_deleted  =  false;
	Edge          edges[1]       = {{.id = x, .src_id = i, .dest_id = j}};

	//--------------------------------------------------------------------------
	// create RGMatrix
	//--------------------------------------------------------------------------

	Tensor A = Tensor_new(nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	// make sure transposed was created
	T = Delta_Matrix_getTranspose(A);
	TEST_CHECK(T != A);
	TEST_CHECK(T != NULL);

	// get internal matrices
	M  = DELTA_MATRIX_M(T);
	DP = DELTA_MATRIX_DELTA_PLUS(T);
	DM = DELTA_MATRIX_DELTA_MINUS(T);

	//--------------------------------------------------------------------------
	// set element at position i,j
	//--------------------------------------------------------------------------

	Tensor_SetElement(A, i, j, x);

	// make sure element at position j,i exists
	info = Delta_Matrix_isStoredElement(T, j, i);
	TEST_ASSERT(info == GrB_SUCCESS);
	
	// matrix should contain a single element
	Delta_Matrix_nvals(&nvals, T);
	TEST_CHECK(nvals == 1);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	M_EMPTY();
	DM_EMPTY();

	// TDP should contain a single element
	DP_NOT_EMPTY();

	//--------------------------------------------------------------------------
	// flush matrix
	//--------------------------------------------------------------------------

	Delta_Matrix_wait(A, true);

	// flushing 'A' should flush 'T' aswell

	// TM should contain a single element
	M_NOT_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// delete element at position i,j
	//--------------------------------------------------------------------------
	
	Tensor_RemoveElements(A, edges, 1, NULL);

	//--------------------------------------------------------------------------
	// validations
	//--------------------------------------------------------------------------

	// TM should contain a single element
	M_NOT_EMPTY();

	// TDM should contain a single element
	DM_NOT_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// flush matrix
	//--------------------------------------------------------------------------

	// flushing 'A' should flush 'T' aswell

	Delta_Matrix_wait(A, true);

	M_EMPTY();
	DM_EMPTY();
	DP_EMPTY();

	//--------------------------------------------------------------------------
	// delete entry at position i,j
	//--------------------------------------------------------------------------

	Tensor_SetElement(A, i, j, x);
	Tensor_SetElement(A, i, j, x + 1);

	Tensor_RemoveElements(A, edges, 1, NULL);

	// make sure element at position j,i exists
	info = Delta_Matrix_isStoredElement(T, j, i);
	TEST_ASSERT(info == GrB_SUCCESS);

	edges[0].id = x + 1;
	Tensor_RemoveElements(A, edges, 1, NULL);
	info = Delta_Matrix_isStoredElement(T, j, i);
	TEST_ASSERT(info == GrB_NO_VALUE);

	//--------------------------------------------------------------------------
	// delete flushed entry at position i,j
	//--------------------------------------------------------------------------

	Tensor_SetElement(A, i, j, x);
	Tensor_SetElement(A, i, j, x + 1);

	Delta_Matrix_wait(A, true);

	edges[0].id = x;
	Tensor_RemoveElements(A, edges, 1, NULL);

	// make sure element at position j,i exists
	info = Delta_Matrix_isStoredElement(T, j, i);
	TEST_ASSERT(info == GrB_SUCCESS);

	edges[0].id = x + 1;
	Tensor_RemoveElements(A, edges, 1, NULL);

	info = Delta_Matrix_isStoredElement(T, j, i);
	TEST_ASSERT(info == GrB_NO_VALUE);

	//--------------------------------------------------------------------------
	// revive deleted entry at position i,j
	//--------------------------------------------------------------------------

	Tensor_SetElement(A, i, j, x);
	Delta_Matrix_wait(A, true);

	info = Delta_Matrix_removeElement(A, i, j);

	Tensor_SetElement(A, i, j, x);
	TEST_ASSERT(info == GrB_SUCCESS);

	// make sure element at position j,i exists
	info = Delta_Matrix_isStoredElement(T, j, i);
	TEST_ASSERT(info == GrB_SUCCESS);

	// clean up
	Tensor_free(&A);
	TEST_ASSERT(A == NULL);
}

//------------------------------------------------------------------------------
// fuzzy test compare Delta_Matrix to GrB_Matrix
//------------------------------------------------------------------------------

void test_RGMatrix_fuzzy() {
	GrB_Type       t           =  GrB_BOOL;
	Delta_Matrix   A           =  NULL;
	Delta_Matrix   T           =  NULL;  // A transposed
	GrB_Matrix     M           =  NULL;  // primary internal matrix
	GrB_Matrix     MT          =  NULL;
	GrB_Matrix     N           =  NULL;
	GrB_Matrix     NT          =  NULL;
	GrB_Info       info        =  GrB_SUCCESS;
	GrB_Index      nrows       =  100;
	GrB_Index      ncols       =  100;
	GrB_Index      i           =  0;
	GrB_Index      j           =  1;
	GrB_Index*     II          =  NULL;
	GrB_Index*     J           =  NULL;
	uint32_t       operations  =  10000;

	//--------------------------------------------------------------------------
	// create RGMatrix
	//--------------------------------------------------------------------------

	srand(time(0));

	II = (GrB_Index*) malloc(sizeof(GrB_Index) * operations);
	J  = (GrB_Index*) malloc(sizeof(GrB_Index) * operations);

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// make sure transposed was created
	T = Delta_Matrix_getTranspose(A);
	TEST_ASSERT(T != A);
	TEST_ASSERT(T != NULL);

	// get internal matrices
	M   =  DELTA_MATRIX_M(A);
	MT  =  DELTA_MATRIX_M(T);

	info = GrB_Matrix_new(&N, t, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_new(&NT, t, ncols, nrows);
	TEST_ASSERT(info == GrB_SUCCESS);

	uint additions = 0;
	for (size_t index = 0; index < operations; index++)
	{
		if (index < 10 || rand() % 100 > 20)
		{
			i = rand() % nrows;
			j = rand() % ncols;

			//------------------------------------------------------------------
			// set element at position i,j
			//------------------------------------------------------------------

			info = Delta_Matrix_setElement_BOOL(A, i, j);
			TEST_ASSERT(info == GrB_SUCCESS);

			info = GrB_Matrix_setElement_BOOL(N, true, i, j);
			TEST_ASSERT(info == GrB_SUCCESS);

			II[additions] = i;
			J[additions] = j;
			additions++;
		}
		else
		{
			uint32_t delete_pos = rand() % additions;
			i = II[delete_pos];
			j = J[delete_pos];

			//------------------------------------------------------------------
			// delete element at position i,j
			//------------------------------------------------------------------
			
			Delta_Matrix_removeElement(A, i, j);

			GrB_Matrix_removeElement(N, i, j);
		}
	}

	//--------------------------------------------------------------------------
	// flush matrix
	//--------------------------------------------------------------------------

	Delta_Matrix_wait(A, true);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	info = GrB_transpose(NT, NULL, NULL, N, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	ASSERT_GrB_Matrices_EQ(M, N);
	ASSERT_GrB_Matrices_EQ(MT, NT);

	//--------------------------------------------------------------------------
	// clean up
	//--------------------------------------------------------------------------

	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);

	info = GrB_Matrix_free(&N);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_free(&NT);
	TEST_ASSERT(info == GrB_SUCCESS);

	free(II);
	free(J);
}

// test exporting Delta_Matrix to GrB_Matrix when there are no pending changes
// by exporting the matrix after flushing
void test_RGMatrix_export_no_changes() {
	GrB_Type       t      =  GrB_BOOL;
	Delta_Matrix   A      =  NULL; 
	GrB_Matrix     M      =  NULL;
	GrB_Matrix     N      =  NULL;  // exported matrix 
	GrB_Info       info   =  GrB_SUCCESS;
	GrB_Index      i      =  0;
	GrB_Index      j      =  1;
	GrB_Index      nrows  =  100;
	GrB_Index      ncols  =  100;
	bool           sync   =  false;

	info = Delta_Matrix_new(&A, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M = DELTA_MATRIX_M(A);

	//--------------------------------------------------------------------------
	// export empty matrix
	//--------------------------------------------------------------------------

	info = Delta_Matrix_export(&N, A, t, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	ASSERT_GrB_Matrices_EQ(M, N);
	GrB_Matrix_free(&N);

	//--------------------------------------------------------------------------
	// export none empty matrix
	//--------------------------------------------------------------------------

	// set element at position i,j
	info = Delta_Matrix_setElement_BOOL(A, i, j);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	info = Delta_Matrix_export(&N, A, t, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	ASSERT_GrB_Matrices_EQ(M, N);

	//--------------------------------------------------------------------------
	// clean up
	//--------------------------------------------------------------------------

	Delta_Matrix_free(&A);
	GrB_Matrix_free(&N);
}

// test exporting Delta_Matrix to GrB_Matrix when there are pending changes
// by exporting the matrix after making changes
// then flush the matrix and compare the internal matrix to the exported matrix
void test_RGMatrix_export_pending_changes() {
	GrB_Type       t      =  GrB_BOOL;
	Delta_Matrix   A      =  NULL;
	GrB_Matrix     M      =  NULL;
	GrB_Matrix     N      =  NULL;  // exported matrix
	GrB_Info       info   =  GrB_SUCCESS;
	GrB_Index      nrows  =  100;
	GrB_Index      ncols  =  100;
	bool           sync   =  false;

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// get internal matrices
	M = DELTA_MATRIX_M(A);

	// set elements
	info = Delta_Matrix_setElement_BOOL(A, 0, 0);
	TEST_ASSERT(info == GrB_SUCCESS);
	info = Delta_Matrix_setElement_BOOL(A, 1, 1);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);

	//--------------------------------------------------------------------------
	// set pending changes
	//--------------------------------------------------------------------------

	// remove element at position 0,0
	info = Delta_Matrix_removeElement(A, 0, 0);
	TEST_ASSERT(info == GrB_SUCCESS);

	// set element at position 2,2
	info = Delta_Matrix_setElement_BOOL(A, 2, 2);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// export matrix
	//--------------------------------------------------------------------------

	info = Delta_Matrix_export(&N, A, t, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	ASSERT_GrB_Matrices_EQ(M, N);

	// clean up
	GrB_Matrix_free(&N);
	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
}

void test_RGMatrix_copy() {
	GrB_Type       t      =  GrB_BOOL;
	Delta_Matrix   A      =  NULL;
	Delta_Matrix   B      =  NULL;
	GrB_Matrix     A_M    =  NULL;
	GrB_Matrix     B_M    =  NULL;
	GrB_Matrix     A_DP   =  NULL;
	GrB_Matrix     B_DP   =  NULL;
	GrB_Matrix     A_DM   =  NULL;
	GrB_Matrix     B_DM   =  NULL;
	GrB_Info       info   =  GrB_SUCCESS;
	GrB_Index      nrows  =  100;
	GrB_Index      ncols  =  100;
	bool           sync   =  false;

	info = Delta_Matrix_new(&A, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	// set elements
	info = Delta_Matrix_setElement_BOOL(A, 0, 0);
	TEST_ASSERT(info == GrB_SUCCESS);
	info = Delta_Matrix_setElement_BOOL(A, 1, 1);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);

	//--------------------------------------------------------------------------
	// set pending changes
	//--------------------------------------------------------------------------

	// remove element at position 0,0
	info = Delta_Matrix_removeElement(A, 0, 0);
	TEST_ASSERT(info == GrB_SUCCESS);

	// set element at position 2,2
	info = Delta_Matrix_setElement_BOOL(A, 2, 2);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// copy matrix
	//--------------------------------------------------------------------------

	info = Delta_Matrix_dup(&B, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	A_M  = DELTA_MATRIX_M(A);
	B_M  = DELTA_MATRIX_M(B);
	A_DP = DELTA_MATRIX_DELTA_PLUS(A);
	B_DP = DELTA_MATRIX_DELTA_PLUS(B);
	A_DM = DELTA_MATRIX_DELTA_MINUS(A);
	B_DM = DELTA_MATRIX_DELTA_MINUS(B);
	
	ASSERT_GrB_Matrices_EQ(A_M, B_M);
	ASSERT_GrB_Matrices_EQ(A_DP, B_DP);
	ASSERT_GrB_Matrices_EQ(A_DM, B_DM);

	//--------------------------------------------------------------------------
	// free
	//--------------------------------------------------------------------------
	Delta_Matrix_free(&A);
	Delta_Matrix_free(&B);
	info = Delta_Matrix_new(&A, GrB_UINT64, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	Delta_Matrix_clear(A);


	// set elements
	info = Delta_Matrix_setElement_UINT64(A, 0, 0, 0);
	TEST_ASSERT(info == GrB_SUCCESS);
	info = Delta_Matrix_setElement_UINT64(A, 0, 1, 1);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);

	//--------------------------------------------------------------------------
	// set pending changes
	//--------------------------------------------------------------------------

	// remove element at position 0,0
	info = Delta_Matrix_removeElement(A, 0, 0);
	TEST_ASSERT(info == GrB_SUCCESS);

	// set element at position 2,2
	info = Delta_Matrix_setElement_UINT64(A, 1, 2, 2);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// copy matrix
	//--------------------------------------------------------------------------

	info = Delta_Matrix_dup(&B, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	A_M  = DELTA_MATRIX_M(A);
	B_M  = DELTA_MATRIX_M(B);
	A_DP = DELTA_MATRIX_DELTA_PLUS(A);
	B_DP = DELTA_MATRIX_DELTA_PLUS(B);
	A_DM = DELTA_MATRIX_DELTA_MINUS(A);
	B_DM = DELTA_MATRIX_DELTA_MINUS(B);
	
	CHECK_GrB_Matrices_EQ(A_M, B_M, GrB_ONEB_BOOL);
	CHECK_GrB_Matrices_EQ(A_DP, B_DP, GrB_ONEB_BOOL);
	CHECK_GrB_Matrices_EQ(A_DM, B_DM, GrB_ONEB_BOOL);

	// clean up
	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
	Delta_Matrix_free(&B);
	TEST_ASSERT(B == NULL);
}

void test_Delta_Matrix_add() {
	GrB_Type      t      =  GrB_BOOL;
	Delta_Matrix  A      =  NULL;
	Delta_Matrix  B      =  NULL;
	Delta_Matrix  C      =  NULL;
	GrB_Matrix    A_GB   =  NULL;
	GrB_Matrix    B_GB   =  NULL;
	GrB_Matrix    C_GB   =  NULL;
	GrB_Matrix    C_M    =  NULL;
	GrB_Matrix    t_Ap   =  NULL;
	GrB_Matrix    t_Bp   =  NULL;
	GrB_Matrix    temp   =  NULL;
	GrB_Info      info   =  GrB_SUCCESS;
	GrB_Index     nrows  =  4;
	GrB_Index     ncols  =  4;
	bool          sync   =  false;

	info = Delta_Matrix_new(&A, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = Delta_Matrix_new(&B, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = Delta_Matrix_new(&C, t, nrows, ncols, false);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_new(&t_Ap, t, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);
	
	info = GrB_Matrix_new(&t_Bp, t, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_new(&A_GB, t, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_new(&B_GB, t, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = GrB_Matrix_new(&C_GB, t, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	// rows of A / columns of B: [M, deleted, new, non-existent]
	// set elements
	for(int i = 0; i < 4; i++) {
		info = Delta_Matrix_setElement_BOOL(A, 0, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = Delta_Matrix_setElement_BOOL(A, 1, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = Delta_Matrix_setElement_BOOL(B, i, 0);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = Delta_Matrix_setElement_BOOL(B, i, 1);
		TEST_ASSERT(info == GrB_SUCCESS);

		info = GrB_Matrix_setElement_BOOL(A_GB, true, 0, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = GrB_Matrix_setElement_BOOL(A_GB, true, 1, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = GrB_Matrix_setElement_BOOL(B_GB, true, i, 0);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = GrB_Matrix_setElement_BOOL(B_GB, true, i, 1);
		TEST_ASSERT(info == GrB_SUCCESS);
	}

	//--------------------------------------------------------------------------
	// flush matrix, sync
	//--------------------------------------------------------------------------
	
	// wait, force sync
	sync = true;
	Delta_Matrix_wait(A, sync);
	Delta_Matrix_wait(B, sync);

	//--------------------------------------------------------------------------
	// A + B
	//--------------------------------------------------------------------------

	info = Delta_eWiseAdd(C, GxB_ANY_PAIR_BOOL, A, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	Delta_Matrix_wait(C, true);

	info = GrB_Matrix_eWiseAdd_BinaryOp(
		C_GB, NULL, NULL, GrB_LOR, A_GB, B_GB, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	C_M  = DELTA_MATRIX_M(C);

	ASSERT_GrB_Matrices_EQ(C_M, C_GB);

	//--------------------------------------------------------------------------
	// set pending additions
	//--------------------------------------------------------------------------
	for(int i = 0; i < 4; i++) {
		info = Delta_Matrix_setElement_BOOL(A, 2, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = Delta_Matrix_setElement_BOOL(B, i, 2);
		TEST_ASSERT(info == GrB_SUCCESS);

		info = GrB_Matrix_setElement_BOOL(A_GB, true, 2, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = GrB_Matrix_setElement_BOOL(B_GB, true, i, 2);
		TEST_ASSERT(info == GrB_SUCCESS);
	}
	
	//--------------------------------------------------------------------------
	// A + B
	//--------------------------------------------------------------------------

	info = Delta_eWiseAdd(C, GxB_ANY_PAIR_BOOL, A, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	Delta_Matrix_wait(C, true);

	info = GrB_Matrix_eWiseAdd_BinaryOp(
		C_GB, NULL, NULL, GrB_LOR, A_GB, B_GB, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);

	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	C_M  = DELTA_MATRIX_M(C);

	ASSERT_GrB_Matrices_EQ(C_M, C_GB);

	//--------------------------------------------------------------------------
	// set pending removals
	//--------------------------------------------------------------------------
	for(int i = 0; i < 4; i++)
	{
		info = Delta_Matrix_removeElement(A, 1, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = Delta_Matrix_removeElement(B, i, 1);
		TEST_ASSERT(info == GrB_SUCCESS);

		info = GrB_Matrix_removeElement(A_GB, 1, i);
		TEST_ASSERT(info == GrB_SUCCESS);
		info = GrB_Matrix_removeElement(B_GB, i, 1);
		TEST_ASSERT(info == GrB_SUCCESS);
	}

	//--------------------------------------------------------------------------
	// A + B
	//--------------------------------------------------------------------------

	info = Delta_eWiseAdd(C, GxB_ANY_PAIR_BOOL, A, B);
	TEST_ASSERT(info == GrB_SUCCESS);

	Delta_Matrix_wait(C, sync);

	info = GrB_Matrix_eWiseAdd_BinaryOp(
		C_GB, NULL, NULL, GrB_LOR, A_GB, B_GB, NULL);
	TEST_ASSERT(info == GrB_SUCCESS);
	
	//--------------------------------------------------------------------------
	// validation
	//--------------------------------------------------------------------------

	C_M  = DELTA_MATRIX_M(C);

	ASSERT_GrB_Matrices_EQ(C_M, C_GB);

	// clean up
	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
	Delta_Matrix_free(&B);
	TEST_ASSERT(B == NULL);
	Delta_Matrix_free(&C);
	TEST_ASSERT(C == NULL);

	GrB_Matrix_free(&A_GB);
	TEST_ASSERT(A_GB == NULL);
	GrB_Matrix_free(&B_GB);
	TEST_ASSERT(B_GB == NULL);
	GrB_Matrix_free(&C_GB);
	TEST_ASSERT(C_GB == NULL);
}

void test_RGMatrix_resize() {
	Delta_Matrix  A        =  NULL;
	Delta_Matrix  T        =  NULL;
	GrB_Info      info     =  GrB_SUCCESS;
	GrB_Type      t        =  GrB_UINT64;
	GrB_Index     nrows    =  10;
	GrB_Index     ncols    =  20;

	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	T = Delta_Matrix_getTranspose(A);

	GrB_Index  A_nrows;
	GrB_Index  A_ncols;
	GrB_Index  T_nrows;
	GrB_Index  T_ncols;

	// verify A and T dimensions
	Delta_Matrix_nrows(&A_nrows, A);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_ncols(&A_ncols, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(A_nrows == nrows);
	TEST_ASSERT(A_ncols == ncols);

	Delta_Matrix_nrows(&T_nrows, T);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_ncols(&T_ncols, T);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(T_nrows == ncols);
	TEST_ASSERT(T_ncols == nrows);

	// resize matrix, increase size by 2
	nrows *= 2;
	ncols *= 2;

	info = Delta_Matrix_resize(A, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	// verify A and T dimensions
	Delta_Matrix_nrows(&A_nrows, A);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_ncols(&A_ncols, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(A_nrows == nrows);
	TEST_ASSERT(A_ncols == ncols);

	Delta_Matrix_nrows(&T_nrows, T);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_ncols(&T_ncols, T);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(T_nrows == ncols);
	TEST_ASSERT(T_ncols == nrows);

	// resize matrix decrease size by 2
	nrows /= 2;
	ncols /= 2;

	info = Delta_Matrix_resize(A, nrows, ncols);
	TEST_ASSERT(info == GrB_SUCCESS);

	// verify A and T dimensions
	Delta_Matrix_nrows(&A_nrows, A);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_ncols(&A_ncols, A);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(A_nrows == nrows);
	TEST_ASSERT(A_ncols == ncols);

	Delta_Matrix_nrows(&T_nrows, T);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_ncols(&T_ncols, T);
	TEST_ASSERT(info == GrB_SUCCESS);

	TEST_ASSERT(T_nrows == ncols);
	TEST_ASSERT(T_ncols == nrows);

	Delta_Matrix_free(&A);
}

// collect (row, col, val) tuples in DeltaMatrixIterator order into the
// caller's arrays; returns the number of tuples collected
static int _collect_tuples
(
	Delta_Matrix  A,      // matrix to scan
	GrB_Index    *rows,   // [output] row indices
	GrB_Index    *cols,   // [output] column indices
	uint64_t     *vals,   // [output] values
	int           cap     // capacity of the output arrays
) {
	Delta_MatrixTupleIter it;
	memset(&it, 0, sizeof(it));

	TEST_ASSERT(Delta_MatrixTupleIter_attach(&it, A) == GrB_SUCCESS);

	int n = 0;
	GrB_Index r, c;
	uint64_t  v;
	while(n < cap &&
		Delta_MatrixTupleIter_next_UINT64(&it, &r, &c, &v) == GrB_SUCCESS) {
		rows[n] = r;
		cols[n] = c;
		vals[n] = v;
		n++;
	}

	Delta_MatrixTupleIter_detach(&it);
	return n;
}

// verify Delta_Matrix_setMatrices - the primitive the graph decoder uses to
// restore a matrix from an RDB - preserves the exact M / DP / DM split of the
// encoded matrix instead of merging the deltas into M, and rebuilds the
// cached transpose from all three matrices.
//
// this guards against replica divergence right after a full sync: the master
// can hold entries in DP / DM that a DeltaMatrixIterator emits in a different
// order than the logically-equivalent, fully-merged matrix. if decoding were
// to merge the deltas (the old Graph_ApplyAllPending behaviour) then an
// order-sensitive LIMIT query - e.g. MATCH ()-[e]->() RETURN e LIMIT k - could
// return different entities on the replica than on the master, even though the
// two graphs are logically identical.
void test_RGMatrix_setMatrices_preserves_deltas() {
	GrB_Type      t     = GrB_UINT64;
	Delta_Matrix  A     = NULL;   // source matrix (as held by the master)
	Delta_Matrix  B     = NULL;   // decoded matrix (as restored by a replica)
	GrB_Info      info  = GrB_SUCCESS;
	GrB_Index     nrows = 100;
	GrB_Index     ncols = 100;
	GrB_Index     nvals = 0;

	//--------------------------------------------------------------------------
	// build a source matrix with a non-trivial M / DP / DM split
	//--------------------------------------------------------------------------

	// a UINT64 delta matrix always maintains a transpose
	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	// populate M with two "high" entries, then flush DP -> M
	info = Delta_Matrix_setElement_UINT64(A, 1, 5, 6);
	TEST_ASSERT(info == GrB_SUCCESS);
	info = Delta_Matrix_setElement_UINT64(A, 2, 7, 8);
	TEST_ASSERT(info == GrB_SUCCESS);
	Delta_Matrix_wait(A, true);   // force sync: M = {(5,6),(7,8)}

	// add a "low" entry that stays in DP; row 2 sorts before M's rows so a
	// merge would move it ahead of (5,6) - changing the iteration order
	info = Delta_Matrix_setElement_UINT64(A, 3, 2, 3);
	TEST_ASSERT(info == GrB_SUCCESS);

	// delete one M entry so it lives in DM (masked, not yet merged out of M)
	info = Delta_Matrix_removeElement(A, 7, 8);
	TEST_ASSERT(info == GrB_SUCCESS);

	// sanity: A really is split across M, DP and DM
	{
		GrB_Matrix M  = DELTA_MATRIX_M(A);
		GrB_Matrix DP = DELTA_MATRIX_DELTA_PLUS(A);
		GrB_Matrix DM = DELTA_MATRIX_DELTA_MINUS(A);
		M_NOT_EMPTY();
		DP_NOT_EMPTY();
		DM_NOT_EMPTY();
	}

	// capture A's iteration order: this is the order a query observes.
	// expected: M first - (5,6) [(7,8) skipped, it is in DM] - then DP (2,3).
	// note this is NOT globally sorted: (5,6) precedes (2,3)
	GrB_Index a_rows[8], a_cols[8];
	uint64_t  a_vals[8];
	int a_n = _collect_tuples(A, a_rows, a_cols, a_vals, 8);
	TEST_ASSERT(a_n == 2);
	TEST_ASSERT(a_rows[0] == 5 && a_cols[0] == 6 && a_vals[0] == 1);
	TEST_ASSERT(a_rows[1] == 2 && a_cols[1] == 3 && a_vals[1] == 3);

	//--------------------------------------------------------------------------
	// simulate an encode / decode round-trip: the encoder writes M, DP and DM
	// separately, the decoder restores them via Delta_Matrix_setMatrices into
	// a fresh, empty matrix
	//--------------------------------------------------------------------------

	GrB_Matrix M, DP, DM;
	TEST_ASSERT(GrB_Matrix_dup(&M,  DELTA_MATRIX_M(A))           == GrB_SUCCESS);
	TEST_ASSERT(GrB_Matrix_dup(&DP, DELTA_MATRIX_DELTA_PLUS(A))  == GrB_SUCCESS);
	TEST_ASSERT(GrB_Matrix_dup(&DM, DELTA_MATRIX_DELTA_MINUS(A)) == GrB_SUCCESS);

	info = Delta_Matrix_new(&B, t, nrows, ncols, true);
	TEST_ASSERT(info == GrB_SUCCESS);

	info = Delta_Matrix_setMatrices(B, &M, &DP, &DM);
	TEST_ASSERT(info == GrB_SUCCESS);

	// setMatrices takes ownership of the provided matrices
	TEST_ASSERT(M == NULL && DP == NULL && DM == NULL);

	//--------------------------------------------------------------------------
	// the decoded matrix must NOT have merged the deltas
	//--------------------------------------------------------------------------

	{
		GrB_Matrix DP = DELTA_MATRIX_DELTA_PLUS(B);
		GrB_Matrix DM = DELTA_MATRIX_DELTA_MINUS(B);
		DP_NOT_EMPTY();   // DP preserved - would be empty had it been merged
		DM_NOT_EMPTY();   // DM preserved - would be empty had it been merged
	}

	// and it must emit entries in the SAME order as the master
	GrB_Index b_rows[8], b_cols[8];
	uint64_t  b_vals[8];
	int b_n = _collect_tuples(B, b_rows, b_cols, b_vals, 8);
	TEST_ASSERT(b_n == a_n);
	for(int k = 0; k < a_n; k++) {
		TEST_ASSERT(b_rows[k] == a_rows[k]);
		TEST_ASSERT(b_cols[k] == a_cols[k]);
		TEST_ASSERT(b_vals[k] == a_vals[k]);
	}

	//--------------------------------------------------------------------------
	// the cached transpose must be rebuilt from M, DP and DM - not left empty.
	// reverse lookups rely on it; before the fix setMatrices did not compute
	// the transpose (the decoder computed it separately from the merged matrix)
	//--------------------------------------------------------------------------

	Delta_Matrix BT = Delta_Matrix_getTranspose(B);
	TEST_ASSERT(BT != NULL);

	// (5,6) in M  -> (6,5) present in the transpose
	TEST_ASSERT(Delta_Matrix_isStoredElement(BT, 6, 5) == GrB_SUCCESS);
	// (2,3) in DP -> (3,2) present in the transpose
	TEST_ASSERT(Delta_Matrix_isStoredElement(BT, 3, 2) == GrB_SUCCESS);
	// (7,8) removed via DM -> (8,7) absent from the transpose
	TEST_ASSERT(Delta_Matrix_isStoredElement(BT, 8, 7) == GrB_NO_VALUE);

	// clean up
	Delta_Matrix_free(&A);
	TEST_ASSERT(A == NULL);
	Delta_Matrix_free(&B);
	TEST_ASSERT(B == NULL);
}

// Delta_Matrix_setMatrices holds the matrices it installs to the dimensions of
// the delta matrix they replace, in each axis on its own: a dump written under
// another node capacity carries other dimensions, and a matrix longer than the
// graph's required dimension makes every traversal over it find nothing
void test_RGMatrix_setMatrices_matches_dimensions() {
	GrB_Type t = GrB_UINT64;

	// destination rows, columns and the loaded matrices' rows, columns
	GrB_Index cases[][4] = {
		{100, 100, 300, 300},  // longer in both axes: cut
		{100, 100,  40,  40},  // shorter in both axes: grown
		{100,  40, 130,  60},  // not square, longer in both axes
		{100,  40,  60, 130},  // not square, one axis shorter and one longer
	};

	for(int i = 0; i < 4; i++) {
		GrB_Index nrows = cases[i][0], ncols = cases[i][1];
		GrB_Index lrows = cases[i][2], lcols = cases[i][3];

		Delta_Matrix B = NULL;
		TEST_ASSERT(Delta_Matrix_new(&B, t, nrows, ncols, true) == GrB_SUCCESS);

		GrB_Matrix M, DP, DM;
		TEST_ASSERT(GrB_Matrix_new(&M,  t, lrows, lcols) == GrB_SUCCESS);
		TEST_ASSERT(GrB_Matrix_new(&DP, t, lrows, lcols) == GrB_SUCCESS);
		TEST_ASSERT(GrB_Matrix_new(&DM, GrB_BOOL, lrows, lcols) == GrB_SUCCESS);

		// an entry inside both the destination's and the loaded dimensions
		TEST_ASSERT(GrB_Matrix_setElement_UINT64(M, 7, 3, 4) == GrB_SUCCESS);
		TEST_ASSERT(GrB_Matrix_wait(M, GrB_MATERIALIZE) == GrB_SUCCESS);

		TEST_ASSERT(Delta_Matrix_setMatrices(B, &M, &DP, &DM) == GrB_SUCCESS);

		GrB_Index r, c;
		TEST_ASSERT(Delta_Matrix_nrows(&r, B) == GrB_SUCCESS);
		TEST_ASSERT(Delta_Matrix_ncols(&c, B) == GrB_SUCCESS);
		TEST_ASSERT(r == nrows && c == ncols);

		// every layer, and the cached transpose, follow the destination
		GrB_Matrix layers[3] = {DELTA_MATRIX_M(B), DELTA_MATRIX_DELTA_PLUS(B),
			DELTA_MATRIX_DELTA_MINUS(B)};
		for(int k = 0; k < 3; k++) {
			TEST_ASSERT(GrB_Matrix_nrows(&r, layers[k]) == GrB_SUCCESS);
			TEST_ASSERT(GrB_Matrix_ncols(&c, layers[k]) == GrB_SUCCESS);
			TEST_ASSERT(r == nrows && c == ncols);
		}

		Delta_Matrix BT = Delta_Matrix_getTranspose(B);
		TEST_ASSERT(Delta_Matrix_nrows(&r, BT) == GrB_SUCCESS);
		TEST_ASSERT(Delta_Matrix_ncols(&c, BT) == GrB_SUCCESS);
		TEST_ASSERT(r == ncols && c == nrows);

		// the entry survived, in the matrix and in its transpose
		TEST_ASSERT(Delta_Matrix_isStoredElement(B,  3, 4) == GrB_SUCCESS);
		TEST_ASSERT(Delta_Matrix_isStoredElement(BT, 4, 3) == GrB_SUCCESS);

		Delta_Matrix_free(&B);
	}
}

TEST_LIST = {
	{"RGMatrix_new", test_RGMatrix_new},
	{"RGMatrix_setMatrices_preserves_deltas", test_RGMatrix_setMatrices_preserves_deltas},
	{"RGMatrix_setMatrices_matches_dimensions", test_RGMatrix_setMatrices_matches_dimensions},
	{"RGMatrix_simple_set", test_RGMatrix_simple_set},
	{"RGMatrix_del", test_RGMatrix_del},
	{"RGMatrix_del_entry", test_RGMatrix_del_entry},
	{"RGMatrix_set", test_RGMatrix_set},
	{"RGMatrix_flus", test_RGMatrix_flus},
	{"GRMatrix_managed_transposed", test_GRMatrix_managed_transposed},
	{"RGMatrix_fuzzy", test_RGMatrix_fuzzy},
	{"RGMatrix_export_no_changes", test_RGMatrix_export_no_changes},
	{"RGMatrix_export_pending_changes", test_RGMatrix_export_pending_changes},
	{"Delta_Matrix_add", test_Delta_Matrix_add},
	{"RGMatrix_resize", test_RGMatrix_resize},
	{NULL, NULL}
};


//#ifndef RG_DEBUG
//// test RGMatrix_pending
//// if RG_DEBUG is defined, each call to setElement will flush all 3 matrices
//// causing this test to fail
//TEST_F(RGMatrixTest, RGMatrix_pending) {
//	Delta_Matrix  A        =  NULL;
//	GrB_Info   info     =  GrB_SUCCESS;
//	GrB_Type   t        =  GrB_UINT64;
//	GrB_Index  nrows    =  100;
//	GrB_Index  ncols    =  100;
//	bool       pending  =  false;
//
//	info = Delta_Matrix_new(&A, t, nrows, ncols, true);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// new Delta_Matrix shouldn't have any pending operations
//	info = Delta_Matrix_pending(A, &pending);
//	ASSERT_EQ(info, GrB_SUCCESS);
//	ASSERT_FALSE(pending);
//
//	// set element, modifies delta-plus
//	info = Delta_Matrix_setElement_UINT64(A, 2, 2, 2);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// expecting pending changes
//	info = Delta_Matrix_pending(A, &pending);
//	ASSERT_EQ(info, GrB_SUCCESS);
//	ASSERT_TRUE(pending);
//
//	// flush pending changes on both DP and DM
//	info = Delta_Matrix_wait(A, false);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// expecting no pending changes
//	info = Delta_Matrix_pending(A, &pending);
//	ASSERT_EQ(info, GrB_SUCCESS);
//	ASSERT_FALSE(pending);
//
//	// remove entry, DP entry is now a zombie
//	info = Delta_Matrix_removeElement_UINT64(A, 2, 2);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// expecting pending changes
//	info = Delta_Matrix_pending(A, &pending);
//	ASSERT_EQ(info, GrB_SUCCESS);
//	ASSERT_TRUE(pending);
//
//	// flush pending changes on both DP and DM
//	info = Delta_Matrix_wait(A, false);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// expecting no pending changes
//	info = Delta_Matrix_pending(A, &pending);
//	ASSERT_EQ(info, GrB_SUCCESS);
//	ASSERT_FALSE(pending);
//
//	// set element, modifies delta-plus
//	info = Delta_Matrix_setElement_UINT64(A, 2, 2, 2);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// flush pending changes on M, DM and DP
//	info = Delta_Matrix_wait(A, true);
//	ASSERT_EQ(info, GrB_SUCCESS);
//
//	// expecting no pending changes
//	info = Delta_Matrix_pending(A, &pending);
//	ASSERT_EQ(info, GrB_SUCCESS);
//	ASSERT_FALSE(pending);
//
//	// clean up
//	Delta_Matrix_free(&A);
//	ASSERT_TRUE(A == NULL);
//}
//#endif
