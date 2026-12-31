/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "RG.h"
#include "../graph/graphcontext.h"
#include "../replication/divergence_guard.h"
#include "../serializers/decoders/decode_graph.h"

extern RedisModuleType *GraphContextRedisModuleType;

// restore a graph from binary representation
// this command is the counter part of GRAPH.COPY
// which replicates the cloned graph via GRAPH.RESTORE
//
// usage:
// GRAPH.RESTORE <graph> <payload>
//
// this function is ment to execute on redis main thread
int Graph_Restore
(
	RedisModuleCtx *ctx,       // redis module context
	RedisModuleString **argv,  // command argument
	int argc                   // number of argument
) {
	// validations
	ASSERT(ctx  != NULL);
	ASSERT(argv != NULL);

	// expecting exactly 3 arguments:
	// argv[0] command name
	// argv[1] graph key
	// argv[2] graph payload
	if(argc != 3) {
		return RedisModule_WrongArity(ctx);
	}

	// TODO: reject GRAPH.RESTORE if caller isn't the master

	//--------------------------------------------------------------------------
	// make sure graph key doesn't exists
	//--------------------------------------------------------------------------

	RedisModuleKey *key = RedisModule_OpenKey(ctx, argv[1], REDISMODULE_READ);
	int key_type = RedisModule_KeyType(key);
	RedisModule_CloseKey(key);

	// key exists, fail
	if(key_type != REDISMODULE_KEYTYPE_EMPTY) {
		// the master installs the copy and replicates GRAPH.RESTORE under
		// the GIL, only once it found the key empty, and the AOF logs the
		// command at the same point. so a GRAPH.RESTORE that came from the
		// master or is being replayed from disk and still finds the key
		// taken means this node holds a graph its master doesn't: diverged.
		// a client calling GRAPH.RESTORE directly just gets the error
		int flags = RedisModule_GetContextFlags(ctx);
		if(flags & (REDISMODULE_CTX_FLAGS_REPLICATED |
					REDISMODULE_CTX_FLAGS_LOADING)) {
			DivergenceGuard_OnFailure(ctx,
					RedisModule_StringPtrLen(argv[1], NULL), "GRAPH.RESTORE",
					"restore graph failed, key already exists");
		}

		RedisModule_ReplyWithError(ctx, "restore graph failed, key already exists");
		return REDISMODULE_OK;
	}

	//--------------------------------------------------------------------------
	// decode payload
	//--------------------------------------------------------------------------
	
	size_t len;
	const char *payload = RedisModule_StringPtrLen(argv[2], &len);

	char reason[256];
	GraphContext *gc =
		RdbLoadGraphFromPayload(payload, len, argv[1], reason, sizeof(reason));

	if(gc == NULL) {
		// the master holds a graph this node can't decode: diverged
		// a client calling GRAPH.RESTORE directly just gets the error
		int flags = RedisModule_GetContextFlags(ctx);
		if(flags & (REDISMODULE_CTX_FLAGS_REPLICATED |
					REDISMODULE_CTX_FLAGS_LOADING)) {
			DivergenceGuard_OnFailure(ctx,
					RedisModule_StringPtrLen(argv[1], NULL), "GRAPH.RESTORE",
					reason);
		}

		RedisModule_ReplyWithErrorFormat(ctx,
				"ERR restore graph failed, invalid payload: %s", reason);
		return REDISMODULE_OK;
	}

	// add graph to keyspace
	key = RedisModule_OpenKey(ctx, argv[1], REDISMODULE_WRITE);

	// set value in key
	RedisModule_ModuleTypeSetValue(key, GraphContextRedisModuleType, gc);

	RedisModule_CloseKey(key);

	// register graph context for BGSave
	GraphContext_RegisterWithModule(gc);

	//--------------------------------------------------------------------------
	// propagate
	//--------------------------------------------------------------------------

	// a module command reaches this node's AOF and its own replicas only if
	// it replicates itself. without this, a replica that received
	// GRAPH.RESTORE from its master (GRAPH.COPY) held the copy in memory but
	// never logged it: later GRAPH.EFFECTs on the copy were logged, and a
	// restart replayed them against a graph that didn't exist, so the
	// replica diverged and could not load its own AOF. sub-replicas never got
	// the copy at all
	RedisModule_ReplicateVerbatim(ctx);

	RedisModule_ReplyWithSimpleString(ctx, "OK");

	return REDISMODULE_OK;
}

