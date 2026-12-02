/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "RG.h"
#include "delta_matrix.h"
#include "delta_utils.h"

// Set the internal matricies of C
// the operation can only succeed if C's internal matrices are all empty
//
// the new matrices are set to C's dimensions, longer axes cut and shorter ones
// grown: C was sized by the graph for its node capacity, and every reader of
// the graph assumes that size (a traversal multiplies a frontier of exactly
// that size by the matrix, GraphBLAS rejects any other with
// GrB_DIMENSION_MISMATCH, and a release build does not check it, so the
// traversal finds nothing and logs nothing). a dump written by an
// implementation that sizes its capacity differently, e.g. a Rust master's
// 25% growth steps, carries other dimensions. a cut drops no entry: they are
// indexed by node id, all below the capacity
GrB_Info Delta_Matrix_setMatrices
(
	Delta_Matrix C,  // delta matrix
	GrB_Matrix *M,   // new M
	GrB_Matrix *DP,  // new delta-plus
	GrB_Matrix *DM   // new delta-minus
) {
	ASSERT (C   != NULL) ;
	ASSERT (M   != NULL) ;
	ASSERT (DP  != NULL) ;
	ASSERT (DM  != NULL) ;
	ASSERT (*M  != NULL) ;
	ASSERT (*DP != NULL) ;
	ASSERT (*DM != NULL) ;

	GrB_Index nvals = 0;

	// Verify that C is empty
	ASSERT(Delta_Matrix_Synced(C));
	Delta_Matrix_nvals(&nvals, C);
	ASSERT(nvals == 0);

	// hold the new matrices to C's dimensions
	// done first: a failure returns with C and the new matrices untouched, so
	// the caller still owns the new matrices and frees them
	GrB_Index nrows = 0 ;
	GrB_Index ncols = 0 ;
	GrB_RETURN_IF_FAIL (Delta_Matrix_nrows (&nrows, C)) ;
	GrB_RETURN_IF_FAIL (Delta_Matrix_ncols (&ncols, C)) ;
	GrB_RETURN_IF_FAIL (GrB_Matrix_resize (*M,  nrows, ncols)) ;
	GrB_RETURN_IF_FAIL (GrB_Matrix_resize (*DP, nrows, ncols)) ;
	GrB_RETURN_IF_FAIL (GrB_Matrix_resize (*DM, nrows, ncols)) ;

	GrB_OK(GrB_free(&DELTA_MATRIX_M(C)));
	GrB_OK(GrB_free(&DELTA_MATRIX_DELTA_PLUS(C)));
	GrB_OK(GrB_free(&DELTA_MATRIX_DELTA_MINUS(C)));

	DELTA_MATRIX_M(C)           = *M;
	DELTA_MATRIX_DELTA_PLUS(C)  = *DP;
	DELTA_MATRIX_DELTA_MINUS(C) = *DM;

	GrB_OK (GrB_Matrix_wait(*M, GrB_MATERIALIZE));

	// Set correct sparcity controls
	GrB_OK (GrB_set(*M, GxB_SPARSE | GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL));

	GrB_OK (GrB_set(*DP, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL));
	GrB_OK (GrB_set(*DM, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL));

	GrB_OK (GrB_set (*DP, (int32_t) false, GxB_HYPER_HASH));
	GrB_OK (GrB_set (*DM, (int32_t) false, GxB_HYPER_HASH));
	// Using historical method because modern one requires me to create a scalar
	GrB_OK (GxB_set (*DP, GxB_HYPER_SWITCH, GxB_ALWAYS_HYPER));
	GrB_OK (GxB_set (*DM, GxB_HYPER_SWITCH, GxB_ALWAYS_HYPER));

	*M  = NULL;
	*DP  = NULL;
	*DM  = NULL;

	if (DELTA_MATRIX_MAINTAIN_TRANSPOSE(C)) {
		GrB_OK (Delta_transpose_calculate(C)) ;
	}

	Delta_Matrix_validate(C, false);

	return GrB_SUCCESS;
}

// set the internal matrix M
// the operation can only succeed if C's internal matrices are all empty
GrB_Info Delta_Matrix_setM
(
	Delta_Matrix C,  // delta matrix
	GrB_Matrix *M    // new M
) {
	GrB_Index nvals = 0;
	GrB_Index tot   = 0;
	GrB_OK (GrB_Matrix_nvals(&nvals, DELTA_MATRIX_M(C)));
	tot |= nvals;

	GrB_OK (GrB_Matrix_nvals(&nvals, DELTA_MATRIX_DELTA_PLUS(C)));
	tot |= nvals;

	GrB_OK (GrB_Matrix_nvals(&nvals, DELTA_MATRIX_DELTA_MINUS(C)));
	tot |= nvals;

	if (tot != 0)
		return GrB_ALREADY_SET;

	GrB_OK (GrB_free(&DELTA_MATRIX_M(C)));

	// set correct sparcity controls
	GrB_OK (GrB_set(*M, GxB_SPARSE | GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL));
	GrB_OK (GrB_Matrix_wait(*M, GrB_MATERIALIZE));

	DELTA_MATRIX_M(C) = *M;

	*M = NULL;

	if (DELTA_MATRIX_MAINTAIN_TRANSPOSE(C)) {
		GrB_OK (Delta_transpose_calculate(C)) ;
	}

	return GrB_SUCCESS;
}

// get the internal matrix M
GrB_Matrix Delta_Matrix_M
(
	const Delta_Matrix C  // delta matrix
) {
	return DELTA_MATRIX_M(C);
}

// get the internal matrix delta plus
GrB_Matrix Delta_Matrix_DP
(
	const Delta_Matrix C  // delta matrix
) {
	return DELTA_MATRIX_DELTA_PLUS(C);
}

// get the internal matrix delta minus
GrB_Matrix Delta_Matrix_DM
(
	const Delta_Matrix C  // delta matrix
) {
	return DELTA_MATRIX_DELTA_MINUS(C);
}
