#ifndef FALKORDB_1484_1486_OOM_GUARD_H
#define FALKORDB_1484_1486_OOM_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FALKORDB_GUARD_OK = 0,
    FALKORDB_GUARD_ERR_OVERFLOW = -1,
    FALKORDB_GUARD_ERR_EDGE_LIMIT = -2,
    FALKORDB_GUARD_ERR_MEMORY_LIMIT = -3,
    FALKORDB_GUARD_ERR_TIMEOUT = -4,
    FALKORDB_GUARD_ERR_LIST_LIMIT = -5,
    FALKORDB_GUARD_ERR_NESTING_DEPTH = -6
} FalkorOomGuardStatus;

typedef struct {
    size_t max_query_memory_bytes;
    size_t bytes_used;
    uint64_t deadline_ms;

    size_t bytes_per_edge_estimate;
    uint64_t max_edges_per_query;
    uint64_t edges_created;

    size_t bytes_per_list_elem;
    uint64_t max_list_elements;
    uint64_t list_elements_allocated;
    uint32_t max_nesting_depth;
} FalkorQueryOomBudget;

static inline void falkor_query_oom_budget_init(
    FalkorQueryOomBudget *budget,
    size_t max_query_memory_bytes,
    uint64_t max_edges_per_query,
    uint64_t max_list_elements,
    uint32_t max_nesting_depth,
    uint64_t deadline_ms
) {
    budget->max_query_memory_bytes = max_query_memory_bytes;
    budget->bytes_used = 0;
    budget->deadline_ms = deadline_ms;

    budget->bytes_per_edge_estimate = 128;
    budget->max_edges_per_query = max_edges_per_query;
    budget->edges_created = 0;

    budget->bytes_per_list_elem = 32;
    budget->max_list_elements = max_list_elements;
    budget->list_elements_allocated = 0;
    budget->max_nesting_depth = max_nesting_depth > 0 ? max_nesting_depth : 16;
}

static inline FalkorOomGuardStatus falkor_charge_memory_checked(
    FalkorQueryOomBudget *budget,
    uint64_t count,
    size_t bytes_per_item,
    size_t extra_bytes
) {
    if (count > 0 && count > (uint64_t)(SIZE_MAX / bytes_per_item)) {
        return FALKORDB_GUARD_ERR_OVERFLOW;
    }
    size_t item_bytes = (size_t)count * bytes_per_item;
    if (extra_bytes > SIZE_MAX - item_bytes) {
        return FALKORDB_GUARD_ERR_OVERFLOW;
    }
    size_t delta = item_bytes + extra_bytes;
    if (delta > SIZE_MAX - budget->bytes_used) {
        return FALKORDB_GUARD_ERR_OVERFLOW;
    }
    size_t projected = budget->bytes_used + delta;
    if (budget->max_query_memory_bytes > 0 && projected > budget->max_query_memory_bytes) {
        return FALKORDB_GUARD_ERR_MEMORY_LIMIT;
    }
    budget->bytes_used = projected;
    return FALKORDB_GUARD_OK;
}

static inline FalkorOomGuardStatus falkor_edge_budget_reserve(
    FalkorQueryOomBudget *budget,
    uint64_t pending_edges,
    size_t extra_property_bytes,
    uint64_t now_ms
) {
    if (!budget) return FALKORDB_GUARD_ERR_MEMORY_LIMIT;
    if (budget->deadline_ms > 0 && now_ms >= budget->deadline_ms) {
        return FALKORDB_GUARD_ERR_TIMEOUT;
    }
    if (pending_edges > UINT64_MAX - budget->edges_created) {
        return FALKORDB_GUARD_ERR_OVERFLOW;
    }
    uint64_t next_edges = budget->edges_created + pending_edges;
    if (budget->max_edges_per_query > 0 && next_edges > budget->max_edges_per_query) {
        return FALKORDB_GUARD_ERR_EDGE_LIMIT;
    }
    FalkorOomGuardStatus mem_rc = falkor_charge_memory_checked(
        budget, pending_edges, budget->bytes_per_edge_estimate, extra_property_bytes
    );
    if (mem_rc != FALKORDB_GUARD_OK) {
        return mem_rc;
    }
    budget->edges_created = next_edges;
    return FALKORDB_GUARD_OK;
}

static inline FalkorOomGuardStatus falkor_list_comp_budget_reserve(
    FalkorQueryOomBudget *budget,
    uint64_t outer_len,
    uint64_t inner_len,
    uint32_t current_depth,
    uint64_t now_ms
) {
    if (!budget) return FALKORDB_GUARD_ERR_MEMORY_LIMIT;
    if (budget->deadline_ms > 0 && now_ms >= budget->deadline_ms) {
        return FALKORDB_GUARD_ERR_TIMEOUT;
    }
    if (current_depth > budget->max_nesting_depth) {
        return FALKORDB_GUARD_ERR_NESTING_DEPTH;
    }
    if (outer_len > 0 && inner_len > UINT64_MAX / outer_len) {
        return FALKORDB_GUARD_ERR_OVERFLOW;
    }
    uint64_t total_new_elems = outer_len * inner_len;
    if (total_new_elems > UINT64_MAX - budget->list_elements_allocated) {
        return FALKORDB_GUARD_ERR_OVERFLOW;
    }
    uint64_t next_total = budget->list_elements_allocated + total_new_elems;
    if (budget->max_list_elements > 0 && next_total > budget->max_list_elements) {
        return FALKORDB_GUARD_ERR_LIST_LIMIT;
    }
    FalkorOomGuardStatus mem_rc = falkor_charge_memory_checked(
        budget, total_new_elems, budget->bytes_per_list_elem, 0
    );
    if (mem_rc != FALKORDB_GUARD_OK) {
        return mem_rc;
    }
    budget->list_elements_allocated = next_total;
    return FALKORDB_GUARD_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* FALKORDB_1484_1486_OOM_GUARD_H */
