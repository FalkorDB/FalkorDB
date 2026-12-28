import asyncio
from common import *
from index_utils import *
from falkordb.asyncio import FalkorDB
from redis.asyncio import BlockingConnectionPool

GRAPH_ID = "timeout"


class testQueryTimeout():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(moduleArgs="TIMEOUT 1000")

        # skip test if we're running under sanitizer
        if SANITIZER:
            cls.env.skip() # sanitizer is not working correctly with replication

        cls.graph = cls.db.select_graph(GRAPH_ID)

    def test01_read_write_query_timeout(self):
        query = "UNWIND range(0, 1000000) AS x WITH x AS x WHERE x = 10000 RETURN x"
        try:
            # The query is expected to timeout
            self.graph.query(query, timeout=1)
            assert False
        except ResponseError as error:
            assert "Query timed out" in str(error)

        try:
            # The query is expected to succeed
            self.graph.query(query, timeout=2000)
        except:
            assert False

        query = """UNWIND range(0, 1000000) AS x CREATE (p:Person {age: x%90, height: x%200, weight: x%80})"""
        try:
            # The query is expected to succeed
            self.graph.query(query, timeout=1)
            assert True
        except:
            assert False

    def test02_configured_timeout(self):
        # Verify that the module-level timeout is set to the default of 0
        timeout = self.db.config_get("timeout")
        assert timeout == 1000

        # Set a default timeout of 1 millisecond
        self.db.config_set("timeout", 1)
        timeout = self.db.config_get("timeout")
        assert timeout == 1

        # Validate that a read query times out
        query = "UNWIND range(0,1000000) AS x WITH x AS x WHERE x = 10000 RETURN x"
        try:
            self.graph.query(query)
            assert False
        except ResponseError as error:
            assert "Query timed out" in str(error)

    def test03_timeout_index_scan(self):
        # set timeout to unlimited
        self.db.config_set("timeout", 0)

        # start from a graph holding only test01's Person nodes, created with its
        # command: with neither TIMEOUT_MAX nor TIMEOUT_DEFAULT set, a timeout does
        # not stop a write
        self.env.getConnection().delete(GRAPH_ID)
        res = self.graph.query("""UNWIND range(0, 1000000) AS x CREATE (p:Person {age: x%90, height: x%200, weight: x%80})""", timeout=1)
        assert res.nodes_created == 1000001

        create_node_range_index(self.graph, 'Person', 'age', 'height', 'weight', sync=True)

        queries = [
                # full scan
                "MATCH (a) RETURN a",
                # ID scan
                "MATCH (a) WHERE ID(a) > 20 RETURN a",
                # label scan
                "MATCH (a:Person) RETURN a",
                # single index scan
                "MATCH (a:Person) WHERE a.age > 40 RETURN a",
                # index scan + full scan
                "MATCH (a:Person), (b) WHERE a.age > 40 RETURN a, b",
                # index scan + ID scan
                "MATCH (a:Person), (b) WHERE a.age > 40 AND ID(b) > 20 RETURN a, b",
                # index scan + label scan
                "MATCH (a:Person), (b:Person) WHERE a.age > 40 RETURN a, b",
                # multi full and index scans
                "MATCH (a:Person), (b:Person), (c), (d) WHERE a.age > 40 AND b.height < 150 RETURN a,b,c,d",
                # multi ID and index scans
                "MATCH (a:Person), (b:Person), (c:Person), (d) WHERE a.age > 40 AND b.height < 150 AND ID(c) > 20 AND ID(d) > 30 RETURN a,b,c,d",
                # multi label and index scans
                "MATCH (a:Person), (b:Person), (c:Person), (d:Person) WHERE a.age > 40 AND b.height < 150 RETURN a,b,c,d",
                # multi index scans
                "MATCH (a:Person), (b:Person), (c:Person) WHERE a.age > 40 AND b.height < 150 AND c.weight = 50 RETURN a,b,c"
                ]

        timeouts = []

        # run each query with timeout and limit
        # expecting queries to run to completion
        for q in queries:
            q += " LIMIT 10"
            try:
                res = self.graph.query(q, timeout=5)
                timeouts.append(res.run_time_ms)
            except ResponseError as error:
                # The only ResponseError we expect here is "Query timed out"
                # — anything else (Cypher error, wrong arity, ...) is a real
                # problem and should surface, not be papered over.
                assert "Query timed out" in str(error)
                # `res` is unbound when the query raises, so we can't use
                # res.run_time_ms. The second loop only needs a number that
                # clamps into [1, 10] ms; the just-attempted 5 ms is a
                # reasonable upper-bound proxy (the query took at least that).
                timeouts.append(5)

        for i, q in enumerate(queries):
            try:
                # query is expected to timeout
                timeout = min(max(int(timeouts[i]), 1), 10)
                res = self.graph.query(q, timeout=timeout)
                assert False
            except ResponseError as error:
                assert "Query timed out" in str(error)

    def test04_query_timeout_free_resultset(self):
        query = "UNWIND range(0,3000000) AS x RETURN toString(x)"

        res = None
        try:
            # The query is expected to succeed
            res = self.graph.query(query + " LIMIT 1000", timeout=3000)
        except:
            assert False

        try:
            # The query is expected to timeout
            res = self.graph.query(query, timeout=max(int(res.run_time_ms), 1))
            assert False
        except ResponseError as error:
            assert "Query timed out" in str(error)

    def test05_invalid_loadtime_config(self):
        try:
            env, db = Env(moduleArgs="TIMEOUT 10 TIMEOUT_DEFAULT 10 TIMEOUT_MAX 10")
            env.getConnection().ping()
            assert False
        except:
            assert True

    def test06_error_timeout_default_higher_than_timeout_max(self):
        type(self).env, type(self).db = Env(moduleArgs="TIMEOUT_DEFAULT 10 TIMEOUT_MAX 10")
        # Refresh self.graph: spawn-mode Env() returns a new client/container,
        # so the self.graph captured in __init__ would still talk to the old
        # one (with its now-stale config). Subsequent tests in this class
        # query via self.graph and rely on the new TIMEOUT_DEFAULT.
        type(self).graph = self.db.select_graph(GRAPH_ID)

        # get current timeout configuration
        max_timeout = self.db.config_get("TIMEOUT_MAX")
        default_timeout = self.db.config_get("TIMEOUT_DEFAULT")

        assert max_timeout == 10
        assert default_timeout == 10

        # try to set default-timeout to a higher value than max-timeout
        try:
            self.db.config_set("TIMEOUT_DEFAULT", max_timeout + 1)
            assert False
        except ResponseError as error:
            assert "TIMEOUT_DEFAULT configuration parameter cannot be set to a value higher than TIMEOUT_MAX" in str(error)

        # try to set max-timeout to a lower value then default-timeout
        try:
            self.db.config_set("TIMEOUT_MAX", default_timeout - 1)
            assert False
        except ResponseError as error:
            assert "TIMEOUT_MAX configuration parameter cannot be set to a value lower than TIMEOUT_DEFAULT" in str(error)

        # disable max timeout
        try:
            self.db.config_set("TIMEOUT_MAX", 0)
            assert True
            # revert timeout_max to 10
            self.db.config_set("TIMEOUT_MAX", 10)
        except ResponseError as error:
            assert False

        # disable default timeout
        try:
            self.db.config_set("TIMEOUT_DEFAULT", 0)
            assert True
            # revert timeout_default to 5
            self.db.config_set("TIMEOUT_DEFAULT", 5)
        except ResponseError as error:
            assert False

    def test07_read_write_query_timeout_default(self):
        self.db.config_set("TIMEOUT_MAX", 10)
        self.db.config_set("TIMEOUT_DEFAULT", 5)

        queries = [
            "UNWIND range(0,1000000) AS x WITH x AS x WHERE x = 10000 RETURN x",
            "UNWIND range(0,1000000) AS x CREATE (:N {v: x})"
        ]

        for _ in range(1, 2):
            for query in queries:
                try:
                    # The query is expected to timeout
                    self.graph.query(query)
                    assert False
                except ResponseError as error:
                    assert "Query timed out" in str(error)

            # disable timeout_default, timeout_max should be enforced
            self.db.config_set("TIMEOUT_DEFAULT", 0)

        # revert timeout_default to 10
        self.db.config_set("TIMEOUT_DEFAULT", 10)

    def test07b_write_honours_query_timeout(self):
        # with TIMEOUT_MAX set, the per-query TIMEOUT applies to writes too
        # and a write that runs out of time is rolled back (as in C)
        self.db.config_set("TIMEOUT_DEFAULT", 0)
        self.db.config_set("TIMEOUT_MAX", 100000)
        g = self.db.select_graph("write_query_timeout")
        try:
            g.query("UNWIND range(1, 300000) AS x CREATE (:T {v: x})", timeout=1)
            assert False
        except ResponseError as error:
            assert "Query timed out" in str(error)

        res = g.query("MATCH (n) RETURN count(n)")
        assert res.result_set[0][0] == 0

        # restore this env's TIMEOUT_MAX 10 / TIMEOUT_DEFAULT 10
        self.db.config_set("TIMEOUT_MAX", 10)
        self.db.config_set("TIMEOUT_DEFAULT", 10)

    def test08_enforce_timeout_configuration(self):
        self.db.config_set("TIMEOUT_MAX", 10)
        self.db.config_set("TIMEOUT_DEFAULT", 10)

        read_q = "RETURN 1"
        write_q = "CREATE ()"
        queries = [read_q, write_q]

        max_timeout = self.db.config_get("TIMEOUT_MAX")

        for query in queries:
            try:
                # query is expected to fail
                self.graph.query(query, timeout=max_timeout+1)
                assert False
            except ResponseError as error:
                assert "The query TIMEOUT parameter value cannot exceed the TIMEOUT_MAX configuration parameter value" in str(error)

    def test09_fallback(self):
        self.env.stop()
        type(self).env, type(self).db = Env(moduleArgs="TIMEOUT 1")
        type(self).graph = self.db.select_graph(GRAPH_ID)

        configs = ["TIMEOUT_DEFAULT", "TIMEOUT_MAX"]

        for config in configs:
            # enable/disable config expecting to fallback to the old timeout
            self.db.config_set(config, 10)
            self.db.config_set(config, 0)

            query = "UNWIND range(0,1000000) AS x WITH x AS x WHERE x = 10000 RETURN x"
            try:
                # The query is expected to timeout
                self.graph.query(query)
                assert False
            except ResponseError:
                assert True

            query = "UNWIND range(0, 1000000) AS x CREATE (:N {v: x})"
            try:
                # The query is expected to succeed
                self.graph.query(query)
                assert True
            except:
                assert False

    def test10_set_old_timeout_when_new_config_set(self):
        self.db.config_set("TIMEOUT_DEFAULT", 10)

        # try to set timeout
        try:
            self.db.config_set("TIMEOUT", 20)
            assert False
        except ResponseError as error:
            assert "The TIMEOUT configuration parameter is deprecated. Please set TIMEOUT_MAX and TIMEOUT_DEFAULT instead" in str(error)

    # When timeout occurs while executing a PROFILE command, only the error-message
    # should return to user
    def test11_profile_no_double_response(self):
        # reset timeout params to default
        self.env.stop()
        type(self).env, type(self).db = Env()
        type(self).graph = self.db.select_graph(GRAPH_ID)

        # Set timeout parameters to small values (1 millisecond)
        self.db.config_set("TIMEOUT_MAX", 1)
        self.db.config_set("TIMEOUT_DEFAULT", 1)

        # Issue a profile query, expect a timeout error
        try:
            q = """UNWIND range(0, 10000) AS x
                   UNWIND range(0, 10000) AS y
                   CREATE (:P{v:x * y + y})"""
            self.graph.profile(q)
            assert False
        except redis.ResponseError as e:
            # expecting to get a timeout error
            assert "Query timed out" in str(e)

        # make sure no pending result exists
        res = self.graph.query("RETURN 1")
        assert res.result_set[0][0] == 1

    # Command arguments are matched case-insensitively, as the C dispatcher does
    # with strcasecmp. Every test above goes through the Python client, which
    # only ever sends `timeout` in lower case — so a case-sensitive match let the
    # documented `TIMEOUT` spelling be silently dropped, and the query then ran
    # with no deadline at all. Issue both spellings as raw commands.
    def test12_timeout_argument_is_case_insensitive(self):
        self.env.stop()
        self.env, self.db = Env()
        self.graph = self.db.select_graph(GRAPH_ID)

        query = "UNWIND range(0, 1000000) AS x WITH x AS x WHERE x = 10000 RETURN x"
        conn = self.env.getConnection()

        for spelling in ("TIMEOUT", "timeout", "TimeOut"):
            try:
                # The query is expected to timeout
                conn.execute_command("GRAPH.QUERY", GRAPH_ID, query, spelling, 1)
                assert False
            except ResponseError as error:
                assert "Query timed out" in str(error)

            # ...and to succeed given room to finish
            res = conn.execute_command("GRAPH.QUERY", GRAPH_ID, query, spelling, 5000)
            assert res is not None

    def test13_concurrent_timeout(self):
        self.env.stop()
        type(self).env, type(self).db = Env()
        type(self).graph = self.db.select_graph(GRAPH_ID)

        self.graph.query("UNWIND range(1, 1000) AS x CREATE (:N {v:x})")

        async def query():
            # connection pool with 16 connections
            # blocking when there's no connections available
            pool = BlockingConnectionPool(max_connections=16, timeout=None,
                                          host=self.env.host,
                                          port=self.env.port,
                                          decode_responses=True)

            db = FalkorDB(connection_pool=pool)
            g = db.select_graph(GRAPH_ID)

            tasks = []
            for i in range(1, 10000):
                q = f"MATCH (n:N) WHERE n.v > $i RETURN count(1)"
                tasks.append(asyncio.create_task(g.query(q, {'i': i}, timeout=1000)))

            # wait for tasks to finish
            await asyncio.gather(*tasks)

            # close the connection pool
            await pool.aclose()

        asyncio.run(query())

