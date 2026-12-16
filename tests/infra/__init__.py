"""Test orchestration shared by every FalkorDB python suite.

`Env()` returns a `(FalkorEnv, FalkorDB)` pair backed by one of four
backends, chosen by environment variable:

    (none)                                     -> local server subprocess
    FALKORDB_TEST_IMAGE + FALKORDB_USE_SERVICE -> shared CI service container
    FALKORDB_TEST_IMAGE                        -> dedicated CI container per Env()
    FALKORDB_ENTERPRISE_TOPOLOGY               -> a FalkorDB Enterprise deployment

Nothing is imported here on purpose: tests/flow/test_matrix_split.py runs as a
bare script before the test requirements are installed and only needs
`infra.module_args`, so importing the package must not pull in pytest or
redis-py. Import from the submodules (`infra.env`, `infra.clients`,
`infra.docker`, `infra.enterprise`, `infra.module_args`).
"""
