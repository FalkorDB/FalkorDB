import math
import random
from common import *

GRAPH_ID = "relation_patterns"


class testRelationPattern(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

    @classmethod
    def populate_graph(cls):
        # Construct a graph with the form:
        # (v1)-[:e]->(v2)-[:e]->(v3)
        node_props = ['v1', 'v2', 'v3']

        nodes = []
        for idx, v in enumerate(node_props):
            node = Node(alias=f"n_{idx}", labels="L", properties={"val": v})
            nodes.append(node)

        e0 = Edge(nodes[0], "e", nodes[1])
        e1 = Edge(nodes[1], "e", nodes[2])

        cls.graph.query(f"CREATE {nodes[0]}, {nodes[1]}, {nodes[2]}, {e0}, {e1}")

    # Test patterns that traverse 1 edge.
    def test01_one_hop_traversals(self):
        # Conditional traversal with label
        query = """MATCH (a)-[:e]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        result_a = self.graph.query(query)

        # Conditional traversal without label
        query = """MATCH (a)-[]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        result_b = self.graph.query(query)

        # Fixed-length 1-hop traversal with label
        query = """MATCH (a)-[:e*1]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        result_c = self.graph.query(query)

        # Fixed-length 1-hop traversal without label
        query = """MATCH (a)-[*1]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        result_d = self.graph.query(query)

        # default minimum length is 1
        # the following query is equivalent to:
        # MATCH (a)-[]->(b) RETURN a.val, b.val ORDER BY a.val, b.val
        query = """MATCH (a)-[*..1]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        result_e = self.graph.query(query)

        assert result_b.result_set == result_a.result_set
        assert result_c.result_set == result_a.result_set
        assert result_d.result_set == result_a.result_set
        assert result_e.result_set == result_a.result_set

    # Test patterns that traverse 2 edges.
    def test02_two_hop_traversals(self):
        # Conditional two-hop traversal without referenced intermediate node
        query = """MATCH (a)-[:e]->()-[:e]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v3']]
        assert actual_result.result_set == expected_result

        # Fixed-length two-hop traversal (same expected result)
        query = """MATCH (a)-[:e*2]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        assert actual_result.result_set == expected_result

        # Variable-length traversal with a minimum bound of 2 (same expected result)
        query = """MATCH (a)-[*2..]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Conditional two-hop traversal with referenced intermediate node
        query = """MATCH (a)-[:e]->(b)-[:e]->(c) RETURN a.val, b.val, c.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2', 'v3']]
        assert actual_result.result_set == expected_result

    # Test variable-length patterns
    def test03_var_len_traversals(self):
        # Variable-length traversal with label
        query = """MATCH (a)-[:e*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2'],
                           ['v1', 'v3'],
                           ['v2', 'v3']]
        assert actual_result.result_set == expected_result

        # Variable-length traversal without label (same expected result)
        query = """MATCH (a)-[*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Variable-length traversal with bounds 1..2 (same expected result)
        query = """MATCH (a)-[:e*1..2]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Variable-length traversal with bounds 0..1
        # This will return every node and itself, as well as all
        # single-hop edges.
        query = """MATCH (a)-[:e*0..1]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v1'],
                           ['v1', 'v2'],
                           ['v2', 'v2'],
                           ['v2', 'v3'],
                           ['v3', 'v3']]
        assert actual_result.result_set == expected_result

    # Test variable-length patterns with alternately labeled source
    # and destination nodes, which can cause different execution sequences.
    def test04_variable_length_labeled_nodes(self):
        # Source and edge labeled variable-length traversal
        query = """MATCH (a:L)-[:e*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2'],
                           ['v1', 'v3'],
                           ['v2', 'v3']]
        assert actual_result.result_set == expected_result

        # Destination and edge labeled variable-length traversal (same expected result)
        query = """MATCH (a)-[:e*]->(b:L) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Source labeled variable-length traversal (same expected result)
        query = """MATCH (a:L)-[*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Destination labeled variable-length traversal (same expected result)
        query = """MATCH (a)-[*]->(b:L) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    # Test traversals over explicit relationship types
    def test05_relation_types(self):
        # Add two nodes and two edges of a new type.
        # The new form of the graph will be:
        # (v1)-[:e]->(v2)-[:e]->(v3)-[:q]->(v4)-[:q]->(v5)
        query = """MATCH (n {val: 'v3'}) CREATE (n)-[:q]->(:L {val: 'v4'})-[:q]->(:L {val: 'v5'})"""
        actual_result = self.graph.query(query)
        assert actual_result.nodes_created == 2
        assert actual_result.relationships_created == 2

        # Verify the graph structure
        query = """MATCH (a)-[e]->(b) RETURN a.val, b.val, TYPE(e) ORDER BY TYPE(e), a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2', 'e'],
                           ['v2', 'v3', 'e'],
                           ['v3', 'v4', 'q'],
                           ['v4', 'v5', 'q']]
        assert actual_result.result_set == expected_result

        # Verify conditional traversals with explicit relation types
        query = """MATCH (a)-[:e]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2'],
                           ['v2', 'v3']]
        assert actual_result.result_set == expected_result

        query = """MATCH (a)-[:q]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v3', 'v4'],
                           ['v4', 'v5']]
        assert actual_result.result_set == expected_result

        # Verify conditional traversals with multiple explicit relation types
        query = """MATCH (a)-[e:e|:q]->(b) RETURN a.val, b.val, TYPE(e) ORDER BY TYPE(e), a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2', 'e'],
                           ['v2', 'v3', 'e'],
                           ['v3', 'v4', 'q'],
                           ['v4', 'v5', 'q']]
        assert actual_result.result_set == expected_result

        # Verify variable-length traversals with explicit relation types
        query = """MATCH (a)-[:e*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2'],
                           ['v1', 'v3'],
                           ['v2', 'v3']]
        assert actual_result.result_set == expected_result

        query = """MATCH (a)-[:q*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v3', 'v4'],
                           ['v3', 'v5'],
                           ['v4', 'v5']]
        assert actual_result.result_set == expected_result

        # Verify variable-length traversals with multiple explicit relation types
        query = """MATCH (a)-[:e|:q*]->(b) RETURN a.val, b.val ORDER BY a.val, b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1', 'v2'],
                           ['v1', 'v3'],
                           ['v1', 'v4'],
                           ['v1', 'v5'],
                           ['v2', 'v3'],
                           ['v2', 'v4'],
                           ['v2', 'v5'],
                           ['v3', 'v4'],
                           ['v3', 'v5'],
                           ['v4', 'v5']]
        assert actual_result.result_set == expected_result

    # Test traversals over transposed edge matrices.
    def test06_transposed_traversals(self):
        # The intermediate node 'b' will be used to form the scan operation because it is filtered.
        # As such, one of the traversals must be transposed.
        query = """MATCH (a)-[e]->(b {val:'v3'})-[]->(c:L) RETURN COUNT(e)"""
        plan = str(self.graph.explain(query))

        # Verify that the execution plan contains two traversals following opposing edge directions.
        assert "<-" in plan
        assert "->" in plan

        # Verify results.
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

    def test07_transposed_multi_hop(self):
        redis_con = self.env.getConnection()
        g = self.db.select_graph("tran_multi_hop")

        # (a)-[R]->(b)-[R]->(c)<-[R]-(d)<-[R]-(e)
        a  = Node(alias='a', properties={"val": 'a'})
        b  = Node(alias='b', properties={"val": 'b'})
        c  = Node(alias='c', properties={"val": 'c'})
        d  = Node(alias='d', properties={"val": 'd'})
        e  = Node(alias='e', properties={"val": 'e'})
        ab = Edge(a, "R", b)
        bc = Edge(b, "R", c)
        ed = Edge(e, "R", d)
        dc = Edge(d, "R", c)

        g.query(f"CREATE {a}, {b}, {c}, {d}, {e}, {ab}, {bc}, {ed}, {dc}")

        q = """MATCH (a)-[*2]->(b)<-[*2]-(c) RETURN a.val, b.val, c.val ORDER BY a.val, b.val, c.val"""
        actual_result = g.query(q)
        expected_result = [['a', 'c', 'a'], ['a', 'c', 'e'], ['e', 'c', 'a'], ['e', 'c', 'e']]
        assert actual_result.result_set == expected_result

    def test08_transposed_varlen_traversal(self):
        # Verify that variable-length traversals with nested transpose operations perform correctly.
        query = """MATCH (a {val: 'v1'})-[*]-(b {val: 'v2'})-[:e]->(:L {val: 'v3'}) RETURN a.val ORDER BY a.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1']]
        assert actual_result.result_set == expected_result

    def test09_transposed_elem_order(self):
        redis_con = self.env.getConnection()
        g = self.db.select_graph("transpose_patterns")

        # Create a new graph of the form:
        # (A)<-[1]-(B)-[2]->(C)
        g.query("CREATE (a:A)<-[:E {val:'ba'}]-(b:B)-[:E {val:'bc'}]->(c:C)")

        queries = ["MATCH (a:A)<-[e1]-(b:B)-[e2]->(c:C) RETURN e1.val, e2.val",
                   "MATCH (a:A) WITH a MATCH (a)<-[e1]-(b:B)-[e2]->(c:C) RETURN e1.val, e2.val",
                   "MATCH (b:B) WITH b MATCH (a:A)<-[e1]-(b)-[e2]->(c:C) RETURN e1.val, e2.val",
                   "MATCH (c:C) WITH c MATCH (a:A)<-[e1]-(b:B)-[e2]->(c) RETURN e1.val, e2.val",
                   ]
        expected_result = [['ba', 'bc']]
        for query in queries:
            actual_result = g.query(query)
            assert actual_result.result_set == expected_result

    def test10_triple_edge_type(self):
        # Construct a simple graph:
        # (A)-[X]->(B)
        # (A)-[Y]->(C)
        # (A)-[Z]->(D)
        g = self.db.select_graph("triple_edge_type")
        q = "CREATE(a:A), (b:B), (c:C), (d:D), (a)-[:X]->(b), (a)-[:Y]->(c), (a)-[:Z]->(d)"
        g.query(q)

        labels = ['X', 'Y', 'Z']
        expected_result = [[['B']], [['C']], [['D']]]

        q = "MATCH (a)-[:{L0}|:{L1}|:{L2}]->(b) RETURN labels(b) AS label ORDER BY label"
        import itertools
        for perm in itertools.permutations(labels):
            res = g.query(q.format(L0=perm[0], L1=perm[1], L2=perm[2]))
            assert res.result_set == expected_result

    def test11_shared_node_detection(self):
        # Construct a simple graph
        # (s)<-[:A]-(x)
        # (x)<-[:B]-(x)
        # (x)-[:B]->(t)
        # (t)<-[:B]-(x)
        g = self.db.select_graph("shared_node")
        q = "MERGE (s)<-[:A]-(x)<-[:B]-(x)-[:B]->(t)<-[:B]-(x)"
        result = g.query(q)

        assert result.nodes_created == 3
        assert result.relationships_created == 4

        result = g.query(q)
        assert result.nodes_created == 0
        assert result.relationships_created == 0

    # test error reporting for invalid min, max variable length edge length
    def test12_lt_zero_hop_traversals(self):
        # Construct an empty graph
        g = self.db.select_graph("lt_zero_hop_traversals")

        queries = [
            "MATCH p=()-[*..0]->() RETURN nodes(p) AS nodes",
            "MATCH p=()-[*1..0]->() RETURN nodes(p) AS nodes",
            "MATCH p=()-[*2..1]->() RETURN nodes(p) AS nodes",
            "MATCH p=()-[e*2..1]->() RETURN nodes(p) AS nodes",
            "MATCH p=()-[e:R*20..10]->() RETURN nodes(p) AS nodes",
            "MATCH p=()-[]->()-[*1..0]->() RETURN nodes(p) AS nodes",
        ]
        for query in queries:
            self._assert_exception(g, query,
                "Variable length path, maximum number of hops must be greater or equal to minimum number of hops.")

    def test13_return_var_len_edge_array(self):
        # Construct a simple graph:
        # (A)-[R]->(b)
        # (b)-[R]->(c)
        g = self.db.select_graph("return_var_len_edge_array")
        q = "CREATE (a)-[:R]->(b)-[:R]->(c)"
        g.query(q)

        query_to_expected_result = [
            ("MATCH (a)-[r*2..2]->(b) RETURN size(nodes(r))" , [[3]]),
            ("MATCH (a)-[r:R*2..2]->(b) RETURN size(nodes(r))" , [[3]]),
            ("MATCH (a)-[r*1..2]->(b) RETURN size(nodes(r)) AS x ORDER BY x" , [[2], [2], [3]]),
            ("MATCH (a)-[r*0..2]->(b) RETURN size(nodes(r)) AS x ORDER BY x" , [[1], [1], [1], [2], [2], [3]]),
            ("MATCH (a)-[r*0..1]->(b) RETURN size(nodes(r)) AS x ORDER BY x" , [[1], [1], [1], [2], [2]]),
            ("MATCH (a)-[r*0..0]->(b) RETURN size(nodes(r)) AS x ORDER BY x" , [[1], [1], [1]]),
        ]
        for query, expected_result in query_to_expected_result:
            actual_result = g.query(query)
            assert actual_result.result_set == expected_result

        # for patterns of length equals to one, the expected result is of type edge
        q = "MATCH (a)-[r*1..1]->(b) RETURN r"
        actual_result = g.query(q)

        e01 = actual_result.result_set[0][0]      
        assert e01.src_node == 0
        assert e01.dest_node == 1
        assert e01.relation == 'R'

        e12 = actual_result.result_set[1][0]
        assert e12.src_node == 1
        assert e12.dest_node == 2
        assert e12.relation == 'R'


SCAN_GRAPH_ID = "large_scans"

# Enough nodes and edges that a traverse spans many batches and moves from
# looking each endpoint's label up to reading the label once.
NODES = 3000
EDGES = 12000


class testLargeScans(FlowTestsBase):
    """Traversals and top-k sorts over many batches, against a model in Python"""

    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(SCAN_GRAPH_ID)
        rng = random.Random(7)

        # :N on every node, :Even on every other one
        cls.graph.query(
            f"""UNWIND range(0, {NODES - 1}) AS i
                CREATE (n:N {{id: i}})
                WITH n, i WHERE i % 2 = 0
                SET n:Even""")

        # `eid` -> (src, dst). Few enough distinct pairs to repeat some, and a
        # node may point at itself.
        cls.edges = {}
        for eid in range(EDGES):
            src = rng.randrange(NODES)
            dst = src if eid % 50 == 0 else (src + rng.randrange(1, 12)) % NODES
            cls.edges[eid] = (src, dst)
        rows = [[eid, s, d] for eid, (s, d) in cls.edges.items()]
        cls.graph.query("CREATE INDEX FOR (n:N) ON (n.id)")
        for at in range(0, EDGES, 4000):
            cls.graph.query(
                """UNWIND $rows AS r
                   MATCH (a:N {id: r[1]}), (b:N {id: r[2]})
                   CREATE (a)-[:R {eid: r[0]}]->(b)""",
                params={"rows": rows[at:at + 4000]})

    def check_edges(self):
        """Every typed scan shape returns exactly the model's edges"""
        both = sorted([e, s, d] for e, (s, d) in self.edges.items())
        for match in ("(a:N)-[e:R]->(b:N)", "(b:N)<-[e:R]-(a:N)", "(a)-[e:R]->(b)"):
            res = self.graph.query(f"MATCH {match} RETURN e.eid, a.id, b.id").result_set
            assert sorted(res) == both, match

        even_dst = sorted(r for r in both if r[2] % 2 == 0)
        res = self.graph.query(
            "MATCH (a:N)-[e:R]->(b:N:Even) RETURN e.eid, a.id, b.id").result_set
        assert sorted(res) == even_dst

        even_src = sorted(r for r in both if r[1] % 2 == 0)
        res = self.graph.query(
            "MATCH (a:Even)-[e:R]->(b:N) RETURN e.eid, a.id, b.id").result_set
        assert sorted(res) == even_src

        # nobody reads the edge: one row for each connected pair
        pairs = {(s, d) for s, d in self.edges.values()}
        res = self.graph.query("MATCH (a:N)-[:R]->(b:N) RETURN a.id, b.id").result_set
        assert sorted(map(tuple, res)) == sorted(pairs)

    def test01_scan(self):
        assert len(set(self.edges.values())) < EDGES
        self.check_edges()

    def test02_scan_after_updates(self):
        """Deletes and additions sit in the delta layers beside the base"""
        gone = [e for e in self.edges if e % 7 == 0]
        self.graph.query(
            "UNWIND $ids AS i MATCH ()-[e:R {eid: i}]->() DELETE e", params={"ids": gone})
        for e in gone:
            del self.edges[e]
        self.check_edges()

        rows = []
        for i in range(500):
            eid = EDGES + i
            src, dst = (i * 5) % NODES, (i * 5 + 1) % NODES
            self.edges[eid] = (src, dst)
            rows.append([eid, src, dst])
        self.graph.query(
            """UNWIND $rows AS r
               MATCH (a:N {id: r[1]}), (b:N {id: r[2]})
               CREATE (a)-[:R {eid: r[0]}]->(b)""",
            params={"rows": rows})
        self.check_edges()

    def test03_edge_uniqueness(self):
        """An edge matched by a sibling pattern is not matched again"""
        out = {}
        for s, d in self.edges.values():
            out.setdefault(s, []).append(d)
        expected = sum(len(v) * (len(v) - 1) for v in out.values())
        res = self.graph.query(
            "MATCH (b:N)<-[e:R]-(a:N)-[f:R]->(c:N) RETURN count(*), count(e), count(f)")
        assert res.result_set[0] == [expected] * 3

        loops = sum(1 for s, d in self.edges.values() if s == d)
        assert loops > 0
        assert self.graph.query(
            "MATCH (a:N)-[e:R]->(a) RETURN count(e)").result_set[0][0] == loops

    def test04_graph_changes_during_the_scan(self):
        """A subquery that commits between two batches of the scan around it"""
        g = self.db.select_graph(SCAN_GRAPH_ID + "_mutating")
        g.query(
            """UNWIND range(0, 4999) AS i
               CREATE (:S {i: i})-[:R {i: i}]->(:D {i: i})-[:R2 {i: i}]->(:T)""")

        # The scan is far along when the label goes: no row after that has it.
        # Each row's own label is removed only after the row was produced.
        res = g.query(
            """MATCH (s:S)-[e:R]->(d:D)
               CALL { WITH d, e REMOVE d:D SET e.seen = true }
               RETURN count(e), count(DISTINCT e.i)""")
        assert res.result_set[0] == [5000, 5000]
        assert g.query("MATCH (d:D) RETURN count(d)").result_set[0][0] == 0
        assert g.query("MATCH (:S)-[e:R]->(:D) RETURN count(e)").result_set[0][0] == 0
        assert g.query(
            "MATCH ()-[e:R]->() WHERE e.seen RETURN count(e)").result_set[0][0] == 5000

        res = g.query(
            """MATCH (s:S)-[e:R]->(d)
               CALL { WITH e DELETE e }
               RETURN count(*)""")
        assert res.result_set[0][0] == 5000
        assert g.query("MATCH ()-[e:R]->() RETURN count(e)").result_set[0][0] == 0
        assert g.query("MATCH ()-[e:R2]->() RETURN count(e)").result_set[0][0] == 5000
        g.delete()

    def test05_label_removed_after_it_was_read(self):
        """Nodes reached over and over, one of which loses its label half way"""
        g = self.db.select_graph(SCAN_GRAPH_ID + "_shared")
        # every source points at the same few nodes, so by the time the label
        # goes the scan has long stopped looking each of them up
        sources, shared = 2000, 20
        g.query(
            f"""UNWIND range(0, {shared - 1}) AS i CREATE (:D {{i: i}})
                WITH count(*) AS _
                UNWIND range(0, {sources - 1}) AS i CREATE (s:S {{i: i}})
                WITH s MATCH (d:D) CREATE (s)-[:R]->(d)""")
        res = g.query(
            f"""MATCH (s:S) WITH s
                MATCH (s)-[e:R]->(d:D)
                CALL {{
                    WITH s, d
                    WITH s, d WHERE s.i = {sources // 2} AND d.i = 7
                    REMOVE d:D
                    RETURN count(*) AS removed
                }}
                RETURN d.i, count(e), sum(removed) ORDER BY d.i""").result_set
        assert [r[0] for r in res] == list(range(shared))
        for i, rows, removed in res:
            if i == 7:
                # at most the batch the removal was in still has the node
                assert removed == 1
                assert sources // 2 < rows < sources * 3 // 4
            else:
                assert (rows, removed) == (sources, 0)
        g.delete()

    def test06_top_k_is_a_prefix_of_the_full_sort(self):
        """LIMIT picks the rows, in the order, that sorting everything does"""
        # each key has many ties, and the last ones mix types and nulls
        keys = [
            "i % 100",
            "toFloat(i % 100) / 3",
            "toString(i % 100)",
            "CASE WHEN i % 5 = 0 THEN null ELSE i % 50 END",
            "CASE WHEN i % 2 = 0 THEN i % 50 ELSE toFloat(i % 50) + 0.5 END",
            "CASE i % 4 WHEN 0 THEN i % 9 WHEN 1 THEN 'a' WHEN 2 THEN true ELSE null END",
            "CASE WHEN i % 10 = 0 THEN 0.0 / 0.0 ELSE toFloat(i % 30) END",
            "[i % 10, i % 3]",
        ]
        for key in keys:
            for order in (f"{key} ASC", f"{key} DESC", f"{key} DESC, i % 7", f"i % 3, {key} DESC"):
                q = f"UNWIND range(0, 4999) AS i WITH (i * 7919) % 5000 AS i RETURN i ORDER BY {order}"
                full = self.graph.query(q).result_set
                assert len(full) == 5000
                for limit in (1, 10, 1500):
                    assert self.graph.query(
                        f"{q} LIMIT {limit}").result_set == full[:limit], (order, limit)
                assert self.graph.query(
                    f"{q} SKIP 20 LIMIT 10").result_set == full[20:30], order

    def test07_order_by_rand(self):
        """One draw for each row, and any row can be the one picked"""
        res = self.graph.query(
            "UNWIND range(1, 5000) AS i WITH rand() AS r RETURN count(DISTINCT r), min(r), max(r), avg(r)")
        distinct, low, high, mean = res.result_set[0]
        assert distinct == 5000
        assert 0 <= low < 0.05 and 0.95 < high < 1
        assert math.isclose(mean, 0.5, abs_tol=0.05)

        picked = {self.graph.query(
            "MATCH (a:N)-[e:R]->(b:N) WITH e ORDER BY rand() LIMIT 1 RETURN e.eid"
        ).result_set[0][0] for _ in range(20)}
        assert len(picked) > 10
        assert picked <= set(self.edges)

    def test08_passthrough_projection(self):
        """Columns a projection only renames keep their values and nulls"""
        res = self.graph.query(
            """MATCH (a:N) WHERE a.id < 2000
               OPTIONAL MATCH (a)-[e:R]->(b:Even)
               WITH b AS x, a AS y, e AS z, a.id AS i
               RETURN x.id, y.id, z.eid, i""").result_set
        expected = {}
        for eid, (s, d) in self.edges.items():
            if s < 2000 and d % 2 == 0:
                expected.setdefault(s, []).append([d, s, eid, s])
        rows = [r for s in range(2000) for r in expected.get(s, [[None, s, None, s]])]
        key = lambda r: (r[1], r[2] if r[2] is not None else -1)
        assert sorted(res, key=key) == sorted(rows, key=key)
