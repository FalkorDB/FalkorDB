import csv

from common import *
from constraint_utils import create_constraint
from index_utils import *
from click.testing import CliRunner
from falkordb_bulk_loader.bulk_insert import bulk_insert

from checked_query import delete_graph, query, query_exception

GRAPH_ID = "identifier_limits"


class testIdentifierLimits:
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.con = cls.env.getConnection()
        cls.con.delete(GRAPH_ID)
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.graph.query("CREATE (:Seed {v: 1})")
        cls.port = cls.env.port

    def _assert_identifier_too_long(self, fn):
        try:
            fn()
            assert False
        except ResponseError as e:
            assert "exceeds maximum length of 512" in str(e)

    # GRAPH.CONSTRAINT consumes command arguments directly (non-AST identifier path).
    def test01_constraint_command_identifier_length_limit(self):
        valid_label = "l" * 512
        valid_prop = "p" * 512
        long_name = "a" * 513

        # 512-byte label and property names are accepted.
        create_constraint(self.graph, "MANDATORY", "NODE", valid_label, "p")
        create_constraint(self.graph, "MANDATORY", "NODE", "L2", valid_prop)

        # 513-byte label and property names fail with an explicit query error.
        self._assert_identifier_too_long(
            lambda: create_constraint(self.graph, "MANDATORY", "NODE", long_name, "p")
        )
        self._assert_identifier_too_long(
            lambda: create_constraint(self.graph, "MANDATORY", "NODE", "L3", long_name)
        )

    # Property-map updates consume runtime map keys (non-AST identifier path).
    def test02_set_map_identifier_length_limit(self):
        valid_key_add = "k" * 512
        valid_key_replace = "m" * 512
        long_key = "z" * 513

        # 512-byte map keys are accepted.
        result = self.graph.query(
            "MATCH (n) SET n += $props RETURN n",
            params={"props": {valid_key_add: 1}},
        )
        assert result.properties_set == 1

        result = self.graph.query(
            "MATCH (n) SET n = $props RETURN n",
            params={"props": {valid_key_replace: 2}},
        )
        assert result.properties_set == 1

        # 513-byte map keys fail with an explicit query error.
        self._assert_identifier_too_long(
            lambda: self.graph.query(
                "MATCH (n) SET n += $props RETURN n",
                params={"props": {long_key: 1}},
            )
        )
        self._assert_identifier_too_long(
            lambda: self.graph.query(
                "MATCH (n) SET n = $props RETURN n",
                params={"props": {long_key: 1}},
            )
        )

    # Fulltext index creation enforces the same 512/513 boundary on label/field names.
    def test03_fulltext_procedure_identifier_length_limit(self):
        valid_label = "f" * 512
        valid_field = "g" * 512
        long_name = "h" * 513

        # 512-byte label and field names are accepted.
        result = create_node_fulltext_index(self.graph, valid_label, 'field')
        assert result.indices_created == 1

        result = create_node_fulltext_index(self.graph, 'L_proc', valid_field)
        assert result.indices_created == 1

        # 513-byte names fail with an explicit query error.
        self._assert_identifier_too_long(
            lambda: create_node_fulltext_index(self.graph, long_name, 'field')
        )
        self._assert_identifier_too_long(
            lambda: create_node_fulltext_index(self.graph, 'L_proc2', long_name)
        )

    # CREATE INDEX path should enforce the same 512/513 boundary.
    def test04_create_index_identifier_length_limit(self):
        valid_prop = "i" * 512
        long_prop = "i" * 513

        # 512-byte property name is accepted.
        result = create_node_range_index(self.graph, 'IndexLabel', valid_prop)
        assert result.indices_created == 1

        # 513-byte property name fails.
        self._assert_identifier_too_long(
            lambda: create_node_range_index(self.graph, 'IndexLabel2', long_prop)
        )

    # Function-name validation should accept length 512 and reject 513.
    def test05_function_name_identifier_length_limit(self):
        self.db.udf_flush()

        lib = "Lib"
        valid_func = "f" * 508  # len("Lib") + 1 + 508 = 512
        long_func = "f" * 509  # len("Lib") + 1 + 509 = 513
        script = f"""
        function valid() {{ return 1; }}
        falkor.register('{valid_func}', valid);
        """

        # Register and call a function with a 512-byte qualified name.
        self.db.udf_load(lib, script, True)
        result = self.graph.query(f"RETURN {lib}.{valid_func}()")
        assert result.result_set == [[1]]

        # Calling a 513-byte function name fails at identifier-length validation.
        self._assert_identifier_too_long(
            lambda: self.graph.query(f"RETURN {lib}.{long_func}()")
        )

    # GRAPH.UDF LOAD should enforce 512/513 on library names.
    def test06_udf_library_name_identifier_length_limit(self):
        self.db.udf_flush()

        valid_lib = "L" * 512
        long_lib = "L" * 513

        # Use invalid JS script so both calls fail, but only 513 should fail
        # due to identifier length.
        invalid_script = "function broken( {"

        try:
            self.db.udf_load(valid_lib, invalid_script, True)
            assert False
        except ResponseError as e:
            assert not "Library name exceeds maximum length of 512" in str(e)

        self._assert_identifier_too_long(
            lambda: self.db.udf_load(long_lib, invalid_script, True)
        )

    # GRAPH.BULK headers should reject overlong label / rel-type / attribute names.
    def test07_bulk_insert_label_identifier_length_limit(self):
        runner = CliRunner()
        bulk_graph = f"{GRAPH_ID}_bulk"
        long_name = "a" * 513

        def assert_bulk_fail(res):
            assert res.exit_code != 0
            combined = res.output + (str(res.exception) if res.exception else "")
            assert "exceeds maximum length of 512" in combined

        with runner.isolated_filesystem():
            # long label via --nodes-with-label
            with open('nodes.csv', 'w') as f:
                out = csv.writer(f)
                out.writerow(["name"])
                out.writerow(["node1"])

            res = runner.invoke(bulk_insert, [
                '--server-url', f"redis://{self.env.host}:{self.port}",
                '--nodes-with-label', long_name, 'nodes.csv',
                bulk_graph,
            ])
            assert_bulk_fail(res)

            # long attribute name via CSV column header
            with open('nodes_long_attr.csv', 'w') as f:
                out = csv.writer(f)
                out.writerow([long_name])
                out.writerow(["val1"])

            res = runner.invoke(bulk_insert, [
                '--server-url', f"redis://{self.env.host}:{self.port}",
                '--nodes', 'nodes_long_attr.csv',
                bulk_graph,
            ])
            assert_bulk_fail(res)

            # long rel-type via --relations-with-type
            with open('seed.csv', 'w') as f:
                out = csv.writer(f)
                out.writerow(["_identifier", "name"])
                out.writerow([0, "a"])
                out.writerow([1, "b"])

            with open('rels.csv', 'w') as f:
                out = csv.writer(f)
                out.writerow(["src", "dest"])
                out.writerow([0, 1])

            res = runner.invoke(bulk_insert, [
                '--server-url', f"redis://{self.env.host}:{self.port}",
                '--nodes', 'seed.csv',
                '--relations-with-type', long_name, 'rels.csv',
                bulk_graph,
            ])
            assert_bulk_fail(res)


# Every clause stacks an operator on the previous clause's, and the optimizer
# passes, the runtime's operator build, every `next()` pull and the operator
# tree's drop recurse once per operator. These queries are far taller than a
# 2 MiB worker stack allows without `planner::with_plan_stack` and
# `with_optimizer_stack`: before them, 2000 chained UNWINDs or ~285 OPTIONAL
# MATCH ... WHERE / CALL {} clauses took the server down with a stack overflow.
# C runs them.
#
# A flow test, so the sanitizer flow job runs them too: the stack budget is
# empirical, and an instrumented build has larger frames than a release one.

LONG_CHAINS_GRAPH_ID = "long_chains"


def long_chain_unwinds(n):
    return " ".join(f"UNWIND [1] AS x{i}" for i in range(n))


class testLongClauseChains:
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(LONG_CHAINS_GRAPH_ID)
        cls.graph.query("CREATE (:N {v: 1})-[:R]->(:N {v: 2}), (:P {id: 0}), (:P {id: 1}), (:P {id: 2})")

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("long_chains_checked")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def server_is_up(self):
        assert self.graph.query("RETURN 1").result_set == [[1]]

    def test01_chained_long_chain_unwinds(self):
        for n in (500, 2000, 5000):
            res = self.graph.query(f"{long_chain_unwinds(n)} RETURN count(*)")
            assert res.result_set == [[1]], f"{n} UNWINDs"
        self.server_is_up()

    def test02_chained_with_and_aggregation(self):
        q = "UNWIND [1] AS x0 " + " ".join(
            f"WITH x{i} AS x{i + 1}, count(*) AS c{i}" for i in range(2000)
        )
        assert self.graph.query(f"{q} RETURN x2000").result_set == [[1]]
        self.server_is_up()

    def test03_chained_optional_match(self):
        for n, where in ((1000, ""), (1000, " WHERE b{i}.v > 0")):
            q = "MATCH (a:N {v: 1}) " + " ".join(
                f"OPTIONAL MATCH (a)-->(b{i})" + where.format(i=i) for i in range(n)
            )
            res = self.graph.query(f"{q} RETURN count(*)")
            assert res.result_set == [[1]], f"{n} OPTIONAL MATCHes {where!r}"
        self.server_is_up()

    def test04_chained_call_subqueries(self):
        q = "UNWIND [1] AS x0 " + " ".join(
            f"CALL {{ WITH x{i} RETURN x{i} + 1 AS x{i + 1} }}" for i in range(1000)
        )
        assert self.graph.query(f"{q} RETURN x1000").result_set == [[1001]]
        self.server_is_up()

    def test05_chained_merge(self):
        g = self.db.select_graph("long_chains_merge")
        q = " ".join(f"MERGE (a{i}:M {{k: {i}}})" for i in range(1000)) + " RETURN count(*)"
        res = g.query(q)
        assert res.result_set == [[1]]
        assert res.nodes_created == 1000
        # the same chain again finds every node
        res = g.query(q)
        assert res.nodes_created == 0
        assert g.query("MATCH (m:M) RETURN count(m)").result_set == [[1000]]
        g.delete()

    def test06_wide_cartesian_product_of_equality_joined_patterns(self):
        # N comma-separated patterns joined by a chain of equalities: the
        # optimizer turns it into a left-deep chain of N-1 hash joins, so it
        # gets taller than it comes in.
        def chain(n):
            pats = ", ".join(f"(a{i}:P)" for i in range(n))
            conds = " AND ".join(f"a{i}.id = a{i + 1}.id" for i in range(n - 1))
            return f"MATCH {pats} WHERE {conds} RETURN count(*)"

        for n in (100, 600):
            assert self.graph.query(chain(n)).result_set == [[3]], f"{n} patterns"
        # taller than anything the optimizer is allowed to build: a clean error
        try:
            self.graph.query(chain(3500))
            assert False, "3500 joined patterns should be rejected"
        except ResponseError as e:
            assert "Query nesting exceeds the maximum depth of 10000" in str(e)
        self.server_is_up()

    def test07_wide_union_is_not_a_tall_plan(self):
        # 2000 independent branches, each a two-way Cartesian product: wide, not tall.
        q = " UNION ALL ".join(["MATCH (a:P), (b:P) RETURN 1 AS x"] * 2000)
        res = self.graph.query(q)
        assert len(res.result_set) == 2000 * 9
        self.server_is_up()

    def test08_too_tall_is_a_clean_error(self):
        try:
            self.graph.query(f"{long_chain_unwinds(10001)} RETURN count(*)")
            assert False, "10001 UNWINDs should be rejected"
        except ResponseError as e:
            assert "Query nesting exceeds the maximum depth of 10000" in str(e)
        self.server_is_up()

    def test09_every_entry_point_and_inline_execution(self):
        q = f"{long_chain_unwinds(3000)} RETURN count(*)"
        assert self.graph.ro_query(q).result_set == [[1]]
        # raw replies: the Python client parses a plan recursively
        conn = self.env.getConnection()
        assert len(conn.execute_command("GRAPH.EXPLAIN", LONG_CHAINS_GRAPH_ID, q)) > 3000
        assert len(conn.execute_command("GRAPH.PROFILE", LONG_CHAINS_GRAPH_ID, q)) > 3000
        # inside MULTI/EXEC the query runs inline on the calling thread
        pipe = conn.pipeline(transaction=True)
        pipe.execute_command("GRAPH.QUERY", LONG_CHAINS_GRAPH_ID, q)
        pipe.execute_command("GRAPH.QUERY", LONG_CHAINS_GRAPH_ID, "RETURN 1")
        out = pipe.execute()
        assert out[0][1] == [[1]]
        self.server_is_up()

    def test10_plan_cache_hit_runs_the_same_tall_plan(self):
        q = f"{long_chain_unwinds(2500)} RETURN count(*)"
        for _ in range(3):
            assert self.graph.query(q).result_set == [[1]]
        self.server_is_up()

    def test11_huge_where_above_a_barrier_is_not_a_tall_plan(self):
        # The filter sits above a projection, so its conjuncts cannot be split
        # into more levels: the depth check must not count each of them.
        pre = long_chain_unwinds(150)
        for n in (9800, 9900, 20000):
            where = " AND ".join(["x149 > 0"] * n)
            res = self.graph.query(f"{pre} WITH x149 WHERE {where} RETURN x149")
            assert res.result_set == [[1]], f"{n} conjuncts"
        self.server_is_up()

    def test12_many_filtered_projections_are_not_a_tall_plan(self):
        # Each filter sits right above its own projection and cannot be split
        # over the levels below it, so the filters must not add up.
        pre = long_chain_unwinds(150)
        for filters, conjuncts in ((12, 1000), (60, 200)):
            where = " AND ".join(["x149 > 0"] * conjuncts)
            res = self.graph.query(f"{pre}{f' WITH x149 WHERE {where}' * filters} RETURN x149")
            assert res.result_set == [[1]], f"{filters} filters of {conjuncts} conjuncts"
        self.server_is_up()

    def test13_wide_match_of_unconnected_nodes_is_not_a_tall_plan(self):
        # Nothing joins the 5000 patterns, so their product stays one level.
        # The label has no nodes, so the product is empty.
        pats = ", ".join(f"(a{i}:Missing)" for i in range(5000))
        for where in ("", " WHERE a0.v > 0"):
            res = self.graph.query(f"MATCH {pats}{where} RETURN 1 LIMIT 1")
            assert res.result_set == []
        self.server_is_up()

    def test14_filter_below_a_long_chain_is_not_a_tall_plan(self):
        # The filter cannot move up into the UNWINDs stacked on it.
        where = " AND ".join(["seed > 0"] * 6000)
        q = f"WITH 1 AS seed WHERE {where} {long_chain_unwinds(5500)} RETURN count(*)"
        assert self.graph.query(q).result_set == [[1]]
        self.server_is_up()

    # The same chains through checked_query, so each read also runs through
    # GRAPH.RECORD and RO_QUERY at full depth.
    def test_long_clause_chains_run(self):
        # Every clause stacks an operator on the previous clause's, and the
        # optimizer and runtime recurse once per operator: 2000 chained UNWINDs,
        # or about 300 OPTIONAL MATCH ... WHERE / CALL {} clauses, overflowed a
        # worker's stack and took the server down. C runs these; so must we.
        query(self.checked_graph, "CREATE (:N {v: 1})-[:R]->(:N {v: 2})", write=True)
        unwinds = lambda n: " ".join(f"UNWIND [1] AS x{i}" for i in range(n))
        assert query(self.checked_graph, f"{unwinds(2000)} RETURN count(*)").result_set == [[1]]
        q = "MATCH (a) " + " ".join(
            f"OPTIONAL MATCH (a)-->(b{i}) WHERE b{i}.v > 0" for i in range(400)
        )
        assert query(self.checked_graph, f"{q} RETURN count(*)").result_set == [[2]]
        q = "UNWIND [1] AS x0 " + " ".join(
            f"CALL {{ WITH x{i} RETURN x{i} + 1 AS x{i + 1} }}" for i in range(400)
        )
        assert query(self.checked_graph, f"{q} RETURN x400").result_set == [[401]]
        # far past anything C runs, it is a clean error and the server stays up
        query_exception(
            self.checked_graph,
            f"{unwinds(10001)} RETURN count(*)",
            "Query nesting exceeds the maximum depth of 10000",
        )
        assert query(self.checked_graph, "RETURN 1").result_set == [[1]]
