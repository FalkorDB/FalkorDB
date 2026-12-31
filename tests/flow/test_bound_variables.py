from common import *
from index_utils import *

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

GRAPH_ID = "bound_variables"

class testBoundVariables(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

    @classmethod
    def populate_graph(cls):
        # Construct a graph with the form:
        # (v1)-[:E]->(v2)-[:E]->(v3)
        node_props = ['v1', 'v2', 'v3']

        nodes = []
        for idx, v in enumerate(node_props):
            node = Node(alias=f"n_{idx}", labels="L", properties={"val": v})
            nodes.append(node)
        nodes_str = [str(n) for n in nodes]

        e0 = Edge(nodes[0], "E", nodes[1])
        e1 = Edge(nodes[1], "E", nodes[2])

        cls.graph.query(f"CREATE {','.join(nodes_str)}, {e0}, {e1}")

    def test01_with_projected_entity(self):
        query = """MATCH (a:L {val: 'v1'}) WITH a MATCH (a)-[e]->(b) RETURN b.val"""
        actual_result = self.graph.query(query)

        # Verify that this query does not generate a Cartesian product.
        execution_plan = str(self.graph.explain(query))
        assert 'Cartesian Product' not in execution_plan

        # Verify results.
        expected_result = [['v2']]
        assert actual_result.result_set == expected_result

    def test02_match_create_bound_variable(self):
        # Extend the graph such that the new form is:
        # (v1)-[:E]->(v2)-[:E]->(v3)-[:e]->(v4)
        query = """MATCH (a:L {val: 'v3'}) CREATE (a)-[:E]->(b:L {val: 'v4'}) RETURN b.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v4']]
        assert actual_result.result_set == expected_result
        assert actual_result.relationships_created == 1
        assert actual_result.nodes_created == 1

        # the new edge and node are stored
        query = """MATCH (:L {val: 'v3'})-[:E]->(b:L) RETURN b.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    def test03_procedure_match_bound_variable(self):
        # Create a full-text index.
        create_node_fulltext_index(self.graph, "L", "val", sync=True)

        # Project the result of scanning this index into a MATCH pattern.
        query = """CALL db.idx.fulltext.queryNodes('L', 'v1') YIELD node MATCH (node)-[]->(b) RETURN b.val"""
        # Verify that execution begins at the procedure call and proceeds into the traversals.
        execution_plan = str(self.graph.explain(query))
        # Verify that Node By Fulltext Index Scan appears later in the plan than
        # its parent, Conditional Traverse.
        traverse_idx = execution_plan.index("Conditional Traverse")
        call_idx = execution_plan.index("Node By Fulltext Index Scan")
        assert call_idx > traverse_idx

        # Verify the results
        actual_result = self.graph.query(query)
        expected_result = [['v2']]
        assert actual_result.result_set == expected_result

    def test04_projected_scanned_entity(self):
        query = """MATCH (a:L {val: 'v1'}) WITH a MATCH (a), (b {val: 'v2'}) RETURN a.val, b.val"""
        actual_result = self.graph.query(query)

        # Verify that this query generates exactly 2 scan ops.
        execution_plan = str(self.graph.explain(query))
        assert 2 == execution_plan.count('Scan')

        # Verify results.
        expected_result = [['v1', 'v2']]
        assert actual_result.result_set == expected_result

    def test05_unwind_reference_entities(self):
        # start from (v1)-[:E]->(v2)-[:E]->(v3)-[:E]->(v4)
        self.graph.delete()
        self.populate_graph()
        self.graph.query("MATCH (a:L {val: 'v3'}) CREATE (a)-[:E]->(:L {val: 'v4'})")

        query = """MATCH ()-[a]->() UNWIND a as x RETURN id(x)"""
        actual_result = self.graph.query(query)

        # Verify results.
        expected_result = [[0], [1], [2]]
        assert actual_result.result_set == expected_result

    def test06_override_bound_with_label(self):
        """Tests that we override a bound alias with a new scan if it has a
        label"""

        # clear the db
        self.graph.delete()

        # create one node with label `N`
        res = self.graph.query("CREATE (:N)")
        assert res.nodes_created == 1

        res = self.graph.query("MATCH(n:N) WITH n MATCH (n:X) RETURN n")

        # make sure no nodes were returned
        assert len(res.result_set) == 0

    def test07_untyped_incoming_hop(self):
        """An incoming hop without a type returns the same pairs as the typed
        hops together, through creates, deletes and a reload"""

        # clear the db
        self.graph.delete()

        n_types = 20
        self.graph.query("UNWIND range(0, 59) AS i CREATE (:N {v: i})")
        for k in range(n_types):
            self.graph.query(
                f"""MATCH (a:N), (b:N)
                    WHERE b.v = (a.v * 7 + {k * 5 + 1}) % 60 AND a.v % {n_types} = {k}
                    CREATE (a)-[:R{k}]->(b)"""
            )
        # parallel edges of one type, a pair shared by two types, a self-loop
        self.graph.query(
            """MATCH (a:N {v: 7}), (b:N {v: 0})
               CREATE (a)-[:R2]->(b), (a)-[:R2]->(b), (a)-[:R1]->(b), (b)-[:R0]->(b)"""
        )

        def check():
            typed = []
            for k in range(n_types):
                typed += self.graph.query(
                    f"MATCH (a:N)-[e:R{k}]->(b:N) RETURN b.v, a.v, id(e)"
                ).result_set
            for v in range(60):
                expected = sorted([a, e] for b, a, e in typed if b == v)
                actual = self.graph.query(
                    f"MATCH (b:N {{v: {v}}})<-[e]-(a) RETURN a.v, id(e)"
                ).result_set
                assert sorted(actual) == expected

                # an anonymous edge yields one row per pair of nodes
                pairs = self.graph.query(
                    f"MATCH (b:N {{v: {v}}})<-[]-(a) RETURN a.v ORDER BY a.v"
                ).result_set
                assert pairs == [[a] for a in sorted({a for a, _ in expected})]

        check()

        # one of two parallel edges, the only edge of some pairs, and a node
        self.graph.query("MATCH (:N {v: 7})-[e:R2]->(:N {v: 0}) WITH e LIMIT 1 DELETE e")
        self.graph.query("MATCH (a:N)-[e]->() WHERE a.v % 9 = 1 DELETE e")
        self.graph.query("MATCH (a:N {v: 12}) DELETE a")
        check()

        # the transpose is not saved: a load rebuilds it
        self.env.getConnection().execute_command("DEBUG", "RELOAD")
        check()
