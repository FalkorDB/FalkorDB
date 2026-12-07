/*
 * Copyright Redis Ltd. 2018 - present
 * Licensed under your choice of the Redis Source Available License 2.0 (RSALv2) or
 * the Server Side Public License v1 (SSPLv1).
 */

#include "op_edge_by_index_scan.h"
#include "../../query_ctx.h"
#include "../../index/index.h"
#include "shared/print_functions.h"

// forward declarations
static OpResult EdgeIndexScanInit(OpBase *opBase);
static Record EdgeIndexScanConsume(OpBase *opBase);
static Record EdgeIndexScanConsumeFromChild(OpBase *opBase);
static OpResult EdgeIndexScanReset(OpBase *opBase);
static void EdgeIndexScanFree(OpBase *opBase);

static void EdgeIndexScanToString
(
	const OpBase *ctx,
	sds *buf
) {
	ASSERT(ctx != NULL);
	ASSERT(buf != NULL);

	OpEdgeIndexScan *op = (OpEdgeIndexScan *)ctx;

	// Edge By Index Scan | [e:R]
	*buf = sdscatprintf(*buf, "%s | ", ctx->name);
	QGEdge_ToString(op->edge, buf);
}

OpBase *NewEdgeIndexScanOp
(
	const ExecutionPlan *plan,
	Graph *g,
	QGEdge *e,
	Index idx,
	FT_FilterNode *filter
) {
	// validate inputs
	ASSERT(g                       != NULL);
	ASSERT(e                       != NULL);
	ASSERT(idx                     != NULL);
	ASSERT(plan                    != NULL);
	ASSERT(filter                  != NULL);
	ASSERT(QGEdge_Alias(e)         != NULL);
	ASSERT(QGEdge_RelationCount(e) == 1);

	OpEdgeIndexScan *op = rm_calloc (1, sizeof(OpEdgeIndexScan)) ;
	op->g               = g;
	op->idx             = idx;
	op->edge            = e;
	op->filter          = filter;
	op->bidirectional   = e->bidirectional;

	// set our Op operations
	OpBase_Init(
			(OpBase *)op,
			OPType_EDGE_BY_INDEX_SCAN,
			"Edge By Index Scan",
			EdgeIndexScanInit,
			EdgeIndexScanConsume,
			EdgeIndexScanReset,
			EdgeIndexScanToString,
			NULL,
			EdgeIndexScanFree,
			false,
			plan);

	op->edgeRecIdx = OpBase_Modifies((OpBase *)op, QGEdge_Alias(e));

	return (OpBase *)op;
}

static OpResult EdgeIndexScanInit
(
	OpBase *opBase
) {
	OpEdgeIndexScan *op = (OpEdgeIndexScan *)opBase;

	// source and destination nodes may or may not already be resolved
	// missing nodes will be resolved by this operation
	const char *src_alias  = QGNode_Alias(QGEdge_Src(op->edge));
	const char *dest_alias = QGNode_Alias(QGEdge_Dest(op->edge));

	op->srcAware = OpBase_ChildrenAware((OpBase *)op, src_alias,
			&op->srcRecIdx);

	op->destAware = OpBase_ChildrenAware((OpBase *)op, dest_alias,
			&op->destRecIdx);

	if(!op->srcAware) {
		op->srcRecIdx = OpBase_Modifies((OpBase *)op, src_alias);
	}

	if(!op->destAware) {
		op->destRecIdx = OpBase_Modifies((OpBase *)op, dest_alias);
	}

	if(opBase->childCount > 0) {
		// bound endpoints are added to the index query per input record
		op->rebuild_index_query = op->srcAware || op->destAware;

		if(!op->rebuild_index_query) {
			// find out how many different entities are refered to
			// within the filter tree, if number of entities equals 1
			// (current edge being scanned) there's no need to re-build the index
			// query for every input record
			rax *entities = FilterTree_CollectModified(op->filter);
			op->rebuild_index_query = raxSize(entities) > 1;
			raxFree(entities);
		}

		OpBase_UpdateConsume(opBase, EdgeIndexScanConsumeFromChild);
	}

	return OP_OK;
}

// populate record with edge, src and destination node
// returns false if the index hit should be skipped
static inline bool _UpdateRecord
(
	OpEdgeIndexScan *op,          // executing operation
	Record r,                     // record to update
	const EdgeIndexKey *edge_key  // value retrieved from the index
) {
	int res;
	UNUSED(res);

	bool reversed = (op->pass == 1);

	// an undirected pattern matches a self-loop once
	if(reversed && edge_key->src_id == edge_key->dest_id) {
		return false;
	}

	Edge e = GE_NEW_LABELED_EDGE(op->edge->reltypes[0], op->edge->reltypeIDs[0]);

	e.src_id          = edge_key->src_id  ;
	e.dest_id         = edge_key->dest_id ;
	EntityID  edge_id = edge_key->edge_id ;

	res = Graph_GetEdge (op->g, edge_id, &e) ;
	ASSERT (res != 0) ;

	if (!op->srcAware) {
		Node src = GE_NEW_NODE ();
		res = Graph_GetNode (op->g, reversed ? e.dest_id : e.src_id, &src) ;
		ASSERT (res != 0) ;
		Record_AddNode (r, op->srcRecIdx, src) ;
	}

	if (!op->destAware) {
		Node dest = GE_NEW_NODE () ;
		res = Graph_GetNode (op->g, reversed ? e.src_id : e.dest_id, &dest) ;
		ASSERT (res != 0) ;
		Record_AddNode (r, op->destRecIdx, dest) ;
	}

	Record_AddEdge(r, op->edgeRecIdx, e);
	return true;
}

static inline bool _PassUnresolvedFilters
(
	const OpEdgeIndexScan *op,
	Record r
) {
	FT_FilterNode *unresolved_filters = op->unresolved_filters ;
	if (unresolved_filters == NULL) {
		return true ; // no filters
	}

	return FilterTree_applyFilters (unresolved_filters, r) == FILTER_PASS ;
}

// AND filter with: edge.attr = id
static FT_FilterNode *_ConstrainEndpoint
(
	FT_FilterNode *filter,  // filter to extend
	const char *alias,      // edge alias
	const char *attr,       // _src_id / _dest_id
	const Node *n           // bound endpoint
) {
	FT_FilterNode *ft = FilterTree_CreatePredicateFilter(OP_EQUAL,
		AR_EXP_NewAttributeAccessNode(AR_EXP_NewVariableOperandNode(alias),
			attr),
		AR_EXP_NewConstOperandNode(SI_LongVal(ENTITY_GET_ID(n))));

	FT_FilterNode *root = FilterTree_CreateConditionFilter(OP_AND);
	FilterTree_AppendLeftChild(root, filter);
	FilterTree_AppendRightChild(root, ft);
	return root;
}

// (re)create the index iterator for the current pass
static void _InitIterator
(
	OpEdgeIndexScan *op
) {
	RSIndex *rsIdx = Index_RSIndex (op->idx) ;

	if (!op->rebuild_index_query) {
		// build index query only once, reset it if already initialized
		if (op->iter == NULL) {
			RSQNode *rs_query_node = Index_BuildQueryTree (
					&op->unresolved_filters, op->idx, op->filter) ;
			ASSERT (rs_query_node != NULL) ;
			op->iter = RediSearch_GetResultsIterator (rs_query_node, rsIdx) ;
		} else {
			RediSearch_ResultsIteratorReset (op->iter) ;
		}
		return ;
	}

	// free previous iterator
	if (op->iter != NULL) {
		RediSearch_ResultsIteratorFree (op->iter) ;
		op->iter = NULL ;
	}

	// free previous unresolved filters
	if (op->unresolved_filters != NULL) {
		FilterTree_Free (op->unresolved_filters) ;
		op->unresolved_filters = NULL ;
	}

	Record r = op->child_record ;

	// drop the entities set by the forward pass
	// so they're not resolved as constants
	if (op->pass == 1) {
		Record_Remove (r, op->edgeRecIdx) ;
		if (!op->srcAware)  Record_Remove (r, op->srcRecIdx) ;
		if (!op->destAware) Record_Remove (r, op->destRecIdx) ;
	}

	// rebuild index query, probably relies on runtime values
	// resolve runtime variables within filter
	FT_FilterNode *filter = FilterTree_Clone (op->filter) ;
	FilterTree_ResolveVariables (filter, r) ;

	// constrain bound endpoints
	// the reversed pass binds the edge's src to the pattern's dest
	const char *alias     = QGEdge_Alias (op->edge) ;
	const char *src_attr  = (op->pass == 0) ? "_src_id"  : "_dest_id" ;
	const char *dest_attr = (op->pass == 0) ? "_dest_id" : "_src_id"  ;

	if (op->srcAware) {
		filter = _ConstrainEndpoint (filter, alias, src_attr,
				Record_GetNode (r, op->srcRecIdx)) ;
	}

	if (op->destAware) {
		filter = _ConstrainEndpoint (filter, alias, dest_attr,
				Record_GetNode (r, op->destRecIdx)) ;
	}

	// make sure there's only one unresolve entity in filter
	#ifdef RG_DEBUG
	{
		rax *entities = FilterTree_CollectModified (filter) ;
		ASSERT (raxSize (entities) == 1) ;
		raxFree (entities) ;
	}
	#endif

	// convert filter into a RediSearch query
	RSQNode *rs_query_node = Index_BuildQueryTree (&op->unresolved_filters,
			op->idx, filter) ;
	FilterTree_Free (filter) ;

	// create iterator
	ASSERT (rs_query_node != NULL) ;
	op->iter = RediSearch_GetResultsIterator (rs_query_node, rsIdx) ;
}

// pull the next index hit passing all filters into r
// an undirected edge continues with the reversed pass
static bool _PullIndex
(
	OpEdgeIndexScan *op,
	Record r
) {
	RSIndex *rsIdx = Index_RSIndex (op->idx) ;
	const EdgeIndexKey *edgeKey = NULL ;

	while (true) {
		while ((edgeKey = RediSearch_ResultsIteratorNext (op->iter, rsIdx, NULL))
				!= NULL) {
			if (_UpdateRecord (op, r, edgeKey) &&
				_PassUnresolvedFilters (op, r)) {
				return true ;
			}
		}

		if (!op->bidirectional || op->pass == 1) {
			return false ; // depleted
		}

		op->pass = 1 ;
		_InitIterator (op) ;
	}
}

static Record EdgeIndexScanConsumeFromChild
(
	OpBase *opBase
) {
	OpEdgeIndexScan	*op = (OpEdgeIndexScan*) opBase ;

	while (true) {
		//----------------------------------------------------------------------
		// pull from index
		//----------------------------------------------------------------------

		if (op->iter != NULL && op->child_record != NULL &&
			_PullIndex (op, op->child_record)) {
			// clone the held Record, as it will be freed upstream
			return OpBase_CloneRecord (op->child_record) ;
		}

		//----------------------------------------------------------------------
		// index depleted, find a new record to operate on
		//----------------------------------------------------------------------

		while (true) {
			// free previous record
			if (op->child_record != NULL) {
				OpBase_DeleteRecord (&op->child_record) ;
			}

			op->child_record = OpBase_Consume (op->op.children [0]) ;
			if (op->child_record == NULL) {
				return NULL ; // depleted
			}

			// make sure bounded nodes exists
			if (op->srcAware &&
				Record_GetType (op->child_record, op->srcRecIdx) != REC_TYPE_NODE) {
					continue ;
			}

			if (op->destAware &&
				Record_GetType (op->child_record, op->destRecIdx) != REC_TYPE_NODE) {
					continue ;
			}

			break ;
		}

		// reset index iterator
		op->pass = 0 ;
		_InitIterator (op) ;
	}
}

static Record EdgeIndexScanConsume
(
	OpBase *opBase
) {
	OpEdgeIndexScan *op = (OpEdgeIndexScan *)opBase;

	// create iterator on first call
	if(op->iter == NULL) {
		op->pass = 0;
		_InitIterator(op);
	}

	// populate the Record with the actual edge
	Record r = OpBase_CreateRecord((OpBase *)op);
	if(_PullIndex(op, r)) {
		return r;
	}

	OpBase_DeleteRecord(&r);

	return NULL;
}

static OpResult EdgeIndexScanReset(OpBase *opBase) {
	OpEdgeIndexScan *op = (OpEdgeIndexScan *)opBase;

	if(op->iter) {
		RediSearch_ResultsIteratorFree(op->iter);
		op->iter = NULL;
	}

	if(op->unresolved_filters) {
		FilterTree_Free(op->unresolved_filters);
		op->unresolved_filters = NULL;
	}

	op->pass = 0;

	return OP_OK;
}
static void EdgeIndexScanFree(OpBase *opBase) {
	OpEdgeIndexScan *op = (OpEdgeIndexScan *)opBase;
	// as long as this Index iterator is alive the index is
	// read locked, if this index scan operation is part of
	// a query which will modified this index we'll be stuck in
	// a dead lock, as we're unable to acquire index write lock
	if(op->iter) {
		RediSearch_ResultsIteratorFree(op->iter);
		op->iter = NULL;
	}

	if(op->child_record) {
		OpBase_DeleteRecord(&op->child_record);
	}

	if(op->filter) {
		FilterTree_Free(op->filter);
		op->filter = NULL;
	}

	if(op->unresolved_filters) {
		FilterTree_Free(op->unresolved_filters);
		op->unresolved_filters = NULL;
	}
}

