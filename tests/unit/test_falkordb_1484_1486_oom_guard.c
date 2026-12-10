#include <assert.h>
#include <stdio.h>
#include "falkordb_1484_1486_oom_guard.h"

static void test_1484_normal_create_passes(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 64 * 1024 * 1024, 500000, 1000000, 8, 5000);
    assert(falkor_edge_budget_reserve(&b, 1000, 0, 100) == FALKORDB_GUARD_OK);
    assert(b.edges_created == 1000);
    assert(b.bytes_used == 1000 * 128);
}

static void test_1484_dense_cartesian_blocked_by_edge_cap(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 256 * 1024 * 1024, 500000, 1000000, 8, 5000);
    assert(falkor_edge_budget_reserve(&b, 1000000ULL, 0, 100) == FALKORDB_GUARD_ERR_EDGE_LIMIT);
    assert(b.edges_created == 0);
}

static void test_1484_memory_ceiling_blocks_before_oom(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 1024 * 1024, 0, 0, 8, 5000);
    assert(falkor_edge_budget_reserve(&b, 10000ULL, 0, 100) == FALKORDB_GUARD_ERR_MEMORY_LIMIT);
    assert(b.bytes_used == 0);
}

static void test_1484_overflow_rejected(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 256 * 1024 * 1024, 0, 0, 8, 5000);
    assert(falkor_edge_budget_reserve(&b, UINT64_MAX, 0, 100) == FALKORDB_GUARD_ERR_OVERFLOW);
}

static void test_1484_timeout_rejected(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 256 * 1024 * 1024, 500000, 1000000, 8, 1000);
    assert(falkor_edge_budget_reserve(&b, 10, 0, 1000) == FALKORDB_GUARD_ERR_TIMEOUT);
}

static void test_1486_normal_list_comp_passes(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 64 * 1024 * 1024, 500000, 100000, 8, 5000);
    assert(falkor_list_comp_budget_reserve(&b, 100, 100, 2, 100) == FALKORDB_GUARD_OK);
    assert(b.list_elements_allocated == 10000);
    assert(b.bytes_used == 10000 * 32);
}

static void test_1486_nested_explosion_blocked_by_element_limit(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 256 * 1024 * 1024, 500000, 500000, 8, 5000);
    assert(falkor_list_comp_budget_reserve(&b, 1000, 1000, 2, 100) == FALKORDB_GUARD_ERR_LIST_LIMIT);
    assert(b.list_elements_allocated == 0);
}

static void test_1486_excessive_nesting_depth_blocked(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 256 * 1024 * 1024, 500000, 1000000, 4, 5000);
    assert(falkor_list_comp_budget_reserve(&b, 10, 10, 5, 100) == FALKORDB_GUARD_ERR_NESTING_DEPTH);
}

static void test_1486_mul_overflow_blocked(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 256 * 1024 * 1024, 0, 0, 8, 5000);
    assert(falkor_list_comp_budget_reserve(&b, UINT64_MAX / 2, 4, 2, 100) == FALKORDB_GUARD_ERR_OVERFLOW);
}

static void test_1486_shared_memory_ceiling_blocks_list_comp(void) {
    FalkorQueryOomBudget b;
    falkor_query_oom_budget_init(&b, 128 * 1024, 0, 0, 8, 5000);
    assert(falkor_list_comp_budget_reserve(&b, 100, 50, 2, 100) == FALKORDB_GUARD_ERR_MEMORY_LIMIT);
}

int main(void) {
    test_1484_normal_create_passes();
    test_1484_dense_cartesian_blocked_by_edge_cap();
    test_1484_memory_ceiling_blocks_before_oom();
    test_1484_overflow_rejected();
    test_1484_timeout_rejected();
    test_1486_normal_list_comp_passes();
    test_1486_nested_explosion_blocked_by_element_limit();
    test_1486_excessive_nesting_depth_blocked();
    test_1486_mul_overflow_blocked();
    test_1486_shared_memory_ceiling_blocks_list_comp();
    printf("FALKORDB_1484_1486_OOM_GUARD_TESTS: 10/10 PASS\n");
    return 0;
}
