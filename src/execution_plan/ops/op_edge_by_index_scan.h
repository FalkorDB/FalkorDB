/*
 * Copyright Redis Ltd. 2018 - present
 * Licensed under your choice of the Redis Source Available License 2.0 (RSALv2) or
 * the Server Side Public License v1 (SSPLv1).
 */

#pragma once

#include "op.h"
#include "../execution_plan.h"
#include "../../graph/graph.h"
#include "../../index/index.h"

typedef struct {
	OpBase op;
	Graph *g;
	bool rebuild_index_query;           // should we rebuild RediSearch index query for each input record
	Index idx;                          // index to query
	QGEdge *edge;                       // edge scanned
	int edgeRecIdx;                     // record index of edge
	int srcRecIdx;                      // record index of source node
	int destRecIdx;                     // record index of destination node
	bool srcAware;                      // src node already resolved
	bool destAware;                     // dest node already resolved
	bool bidirectional;                 // undirected edge, match both orientations
	bool reverse_pending;               // emit pending_key reversed on next call
	EdgeIndexKey pending_key;           // index hit awaiting its reversed record
	RSResultsIterator *iter;            // iterator over an index
	FT_FilterNode *filter;              // index query
	FT_FilterNode *unresolved_filters;  // subset of filter, contains filters that couldn't be resolved by index
	Record child_record;                // input record in case op ins't a tap
} OpEdgeIndexScan;

// creates a new OpEdgeIndexScan operation
OpBase *NewEdgeIndexScanOp
(
	const ExecutionPlan *plan,
	Graph *g,
	QGEdge *e,
	Index idx,
	FT_FilterNode *filter
);

