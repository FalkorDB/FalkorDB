/*
 * Copyright Redis Ltd. 2018 - present
 * Copyright FalkorDB Ltd. 2024 - present
 * Licensed under your choice of the Redis Source Available License 2.0 (RSALv2) or
 * the Server Side Public License v1 (SSPLv1).
 */

#include <unistd.h>
#include <pthread.h>
#include "redismodule.h"
#include "debug.h"
#include "errors.h"
#include "version.h"
#include "globals.h"
#include "LAGraph.h"
#include "util/arr.h"
#include "cron/cron.h"
#include "query_ctx.h"
#include "udf/udf_ctx.h"
#include "udf/classes.h"
#include "util/roaring_include.h"
#include "index/indexer.h"
#include "udf/repository.h"
#include "udf/replication.h"
#include "redisearch_api.h"
#include "arithmetic/func_desc.h"
#include "util/thpool/pool.h"
#include "util/redis_gil.h"
#include "commands/commands.h"
#include "graph/graphcontext.h"
#include "util/redis_version.h"
#include "ast/ast_validations.h"
#include "configuration/config.h"
#include "procedures/procedure.h"
#include "module_event_handlers.h"
#include "serializers/graphmeta_type.h"
#include "configuration/reconf_handler.h"
#include "serializers/graphcontext_type.h"
#include "arithmetic/arithmetic_expression.h"
#include "serializers/encoder/v20/encode_v20.h"
#include "serializers/decoders/current/v20/decode_v20.h"
#include "serializers/encoder/encode_graph.h"
#include "serializers/decoders/decode_graph.h"

// minimal supported Redis version
#define MIN_REDIS_VERSION_MAJOR 8
#define MIN_REDIS_VERSION_MINOR 0
#define MIN_REDIS_VERSION_PATCH 0


static int _RegisterDataTypes(RedisModuleCtx *ctx) {
	if(GraphContextType_Register(ctx) == REDISMODULE_ERR) {
		printf("Failed to register GraphContext type\n");
		return REDISMODULE_ERR;
	}

	if(GraphMetaType_Register(ctx) == REDISMODULE_ERR) {
		printf("Failed to register GraphMeta type\n");
		return REDISMODULE_ERR;
	}
	return REDISMODULE_OK;
}

static int _ExportAPIs
(
	RedisModuleCtx *ctx
) {
	int res ;

	#define EXPORT_API(name, fp)                                                \
		res = RedisModule_ExportSharedAPI (ctx, name, fp) ;                     \
        if (res != REDISMODULE_OK) {                                            \
            RedisModule_Log (ctx, "warning", "failed to export FalkorDB API") ; \
			return res ;                                                        \
		}

	EXPORT_API ("SerializerIO_Free",              SerializerIO_Free)
	EXPORT_API ("GraphContext_Free",              GraphContext_Free)
	EXPORT_API ("RdbSaveGraph_latest",            RdbSaveGraph_latest)
	EXPORT_API ("GraphContext_SetKey",            GraphContext_SetKey)
	EXPORT_API ("GraphContext_Retrieve",          GraphContext_Retrieve)
	EXPORT_API ("GraphContext_RetrieveNoTouch",   GraphContext_RetrieveNoTouch)
	EXPORT_API ("GraphContext_RefCount",          GraphContext_RefCount)
	EXPORT_API ("SerializerIO_FromStream",        SerializerIO_FromStream)
	EXPORT_API ("GraphContext_MemoryUsage",       GraphContext_MemoryUsage)
	EXPORT_API ("RdbLoadGraphContext_latest",     RdbLoadGraphContext_latest)
	EXPORT_API ("GraphContext_DecreaseRefCount",  GraphContext_DecreaseRefCount)
	EXPORT_API ("GraphContextRedisModuleType_Get", GraphContextRedisModuleType_Get)
	EXPORT_API ("Graph_EncodingVersion",          Graph_EncodingVersion)
	EXPORT_API ("Graph_GetDecoder",               Graph_GetDecoder)
	EXPORT_API ("GIL_Lock",                       GIL_Lock)
	EXPORT_API ("GIL_Unlock",                     GIL_Unlock)

#undef EXPORT_API

	return REDISMODULE_OK ;
}

// starts cron
// recurring tasks are registered once the globals are initialized
static bool _Cron_Start(void) {
	return Cron_Start();
}

// print FalkorDB configuration
static void _Print_Config
(
	RedisModuleCtx *ctx
) {
	// TODO: consider adding Config_Print

	uint64_t ompThreadCount;
	Config_Option_get(Config_OPENMP_NTHREAD, &ompThreadCount);
	RedisModule_Log(ctx, "notice", "Maximum number of OpenMP threads set to %"PRIu64, ompThreadCount);

	bool cmd_info_enabled = false;
	if(Config_Option_get(Config_CMD_INFO, &cmd_info_enabled) && cmd_info_enabled) {
		uint64_t info_max_query_count = 0;
		Config_Option_get(Config_CMD_INFO_MAX_QUERY_COUNT, &info_max_query_count);
		RedisModule_Log(ctx, "notice", "Query backlog size: %"PRIu64, info_max_query_count);
	}
}

static int GraphBLAS_Init (RedisModuleCtx *ctx) {
	// initialize GraphBLAS via LAGraph, use Redis allocator
	char msg [LAGRAPH_MSG_LEN] ;
	GrB_Info info = LAGr_Init (GrB_NONBLOCKING, RedisModule_Alloc,
			RedisModule_Calloc, RedisModule_Realloc, RedisModule_Free, msg) ;

	if (info != GrB_SUCCESS) {
		RedisModule_Log (ctx, "warning",
				"Encountered error initializing LAGraph: %s", msg) ;
		return REDISMODULE_ERR ;
	}

	// all matrices in CSR format
	GrB_OK (GrB_set (GrB_GLOBAL, GxB_BY_ROW, GxB_FORMAT)) ;

	// alow only baked-in JIT kernels (pre-jit)
    GrB_OK (GrB_set (GrB_GLOBAL, GxB_JIT_RUN, GxB_JIT_C_CONTROL)) ;
	RedisModule_Log (ctx, REDISMODULE_LOGLEVEL_NOTICE,
			"GraphBLAS JIT restrict to pre-jit kernels") ;

	// turn JIT off
    //GrB_OK (GrB_set (GrB_GLOBAL, GxB_JIT_OFF, GxB_JIT_C_CONTROL)) ;
	//RedisModule_Log (ctx, REDISMODULE_LOGLEVEL_NOTICE,
	//		"GraphBLAS JIT off") ;

	return REDISMODULE_OK ;
}

int RedisModule_OnLoad
(
	RedisModuleCtx *ctx,
	RedisModuleString **argv,
	int argc
) {
	if(RedisModule_Init(ctx, "graph", FALKOR_MODULE_VERSION,
						REDISMODULE_APIVER_1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	// declare that our RDB decoders detect and handle IO errors (short reads)
	// themselves; without this Redis panics ("short read or EOF") on the first
	// truncated read instead of returning an error flag we can act on - e.g. a
	// truncated RESTORE payload or a diskless-replication stream that drops
	RedisModule_SetModuleOptions(ctx, REDISMODULE_OPTIONS_HANDLE_IO_ERRORS);

	if (_ExportAPIs (ctx) != REDISMODULE_OK) {
		return REDISMODULE_ERR ;
	}

	// initialize GraphBLAS
	int res = GraphBLAS_Init(ctx);
	if(res != REDISMODULE_OK) return res;

	roaring_init_memory_hook((roaring_memory_t) {
		.free           = rm_free,
		.malloc         = rm_malloc,
		.calloc         = rm_calloc,
		.realloc        = rm_realloc,
		.aligned_free   = rm_free,
		.aligned_malloc = rm_aligned_malloc
	});

	// validate minimum redis-server version
	if(!Redis_Version_GreaterOrEqual(MIN_REDIS_VERSION_MAJOR,
				MIN_REDIS_VERSION_MINOR, MIN_REDIS_VERSION_PATCH)) {
		RedisModule_Log(ctx, "warning",
				"FalkorDB requires redis-server version %d.%d.%d and up",
				MIN_REDIS_VERSION_MAJOR, MIN_REDIS_VERSION_MINOR,
				MIN_REDIS_VERSION_PATCH);
		return REDISMODULE_ERR;
	}

	if(RediSearch_Init(ctx, REDISEARCH_INIT_LIBRARY) != REDISMODULE_OK) {
		return REDISMODULE_ERR;
	}

	RedisModule_Log(ctx, "notice", "Starting up FalkorDB version %d.%d.%d.",
					FALKOR_VERSION_MAJOR, FALKOR_VERSION_MINOR, FALKOR_VERSION_PATCH);

	Proc_Register();     // register procedures
	AR_InitFuncsRepo();  // initialise UDF repository

	// set up the module's configurable variables,
	// using user-defined values where provided
	// register for config updates
	Config_Subscribe_Changes (reconf_handler) ;
	if (Config_Init (ctx, argv, argc) != REDISMODULE_OK) {
		return REDISMODULE_ERR ;
	}

	RegisterEventHandlers(ctx);

	// create thread local storage keys for query and error contexts
	if(!_Cron_Start())                return REDISMODULE_ERR;
	if(!QueryCtx_Init())              return REDISMODULE_ERR;

	// UDFs
	if (!UDFCtx_Init())  return REDISMODULE_ERR ;
	if (!UDF_RepoInit()) return REDISMODULE_ERR ;
	UDF_InitClasses () ;
	//UDF_ReplicationRegisterReceiver (ctx) ; // disable UDF DB replication

	if(!ErrorCtx_Init())              return REDISMODULE_ERR;
	if(!ThreadPool_Init())            return REDISMODULE_ERR;
	if(!Indexer_Init())               return REDISMODULE_ERR;
	if(!AST_ValidationsMappingInit()) return REDISMODULE_ERR;

	RedisModule_Log(ctx, "notice", "Thread pool created, using %d threads.",
			ThreadPool_ThreadCount());

	uint64_t ompThreadCount;
	Config_Option_get(Config_OPENMP_NTHREAD, &ompThreadCount);

	if(GrB_set(GrB_GLOBAL, (int32_t) ompThreadCount, GxB_NTHREADS)
		!= GrB_SUCCESS) {
		RedisModule_Log(ctx, "warning",
				"Failed to set OpenMP thread count to %" PRIu64, ompThreadCount);
		return REDISMODULE_ERR;
	}

	// log configuration
	_Print_Config(ctx);

	if(_RegisterDataTypes(ctx) != REDISMODULE_OK) return REDISMODULE_ERR;

	if(RedisModule_CreateCommand(ctx,
				"graph.QUERY",
				CommandDispatch,
				"write deny-oom deny-script blocking",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.RO_QUERY",
				CommandDispatch,
				"readonly deny-script blocking",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.DELETE",
				Graph_Delete,
				"write deny-script",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.EXPLAIN",
				CommandDispatch,
				"write deny-oom deny-script",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.PROFILE",
				CommandDispatch,
				"write deny-oom deny-script blocking",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.BULK",
				Graph_BulkInsert,
				"write deny-oom deny-script",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.CONSTRAINT",
				Graph_Constraint,
				"write deny-oom deny-script",
				2, 2, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.SLOWLOG",
				Graph_Slowlog,
				"readonly deny-script allow-busy",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.CONFIG",
				Graph_Config,
				"readonly deny-script allow-busy",
				0, 0, 0) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.LIST",
				Graph_List,
				"readonly deny-script allow-busy",
				0, 0, 0) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.DEBUG",
				Graph_Debug,
				"readonly deny-script",
				0, 0, 0) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.INFO",
				Graph_Info,
				"readonly deny-script allow-busy",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.EFFECT",
				Graph_Effect,
				"write deny-script",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.COPY",
				Graph_Copy,
				"write deny-oom deny-script",
				1, 2, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.RESTORE",
				Graph_Restore,
				"write deny-oom deny-script",
				1, 1, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.MEMORY",
				Graph_Memory,
				"readonly deny-script",
				2, 2, 1) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	if(RedisModule_CreateCommand(ctx,
				"graph.UDF",
				Graph_UDF,
				"deny-script",
				0, 0, 0) == REDISMODULE_ERR) {
		return REDISMODULE_ERR;
	}

	// set up global variables scoped to the entire module
	Globals_Init();

	// register recurring tasks, which read the globals
	Cron_AddRecurringTasks();

	setupCrashHandlers(ctx);

	return REDISMODULE_OK;
}

