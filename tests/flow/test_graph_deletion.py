import re
import threading
import time

import redis
from common import *
from index_utils import wait_for_indices_to_sync

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')

GRAPH_ID = "graph_deletion"

class testGraphDeletionFlow(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.conn = cls.env.getConnection()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

    @classmethod
    def populate_graph(cls):
        nodes = {}
         # Create entities
        people = ["Roi", "Alon", "Ailon", "Boaz", "Tal", "Omri", "Ori"]
        for idx, p in enumerate(people):
            node = Node(alias=f"n_{idx}",labels="person", properties={"name": p})
            nodes[p] = node

        # Fully connected graph
        edges = []
        for src in nodes:
            for dest in nodes:
                if src != dest:
                    edge = Edge(nodes[src], "know", nodes[dest])
                    edges.append(edge)

        # Connect Roi to Alon via another edge type.
        edges.append(Edge(nodes["Roi"], "SameBirthday", nodes["Alon"]))

        nodes_str = [str(n) for n in nodes.values()]
        edges_str = [str(e) for e in edges]
        cls.graph.query(f"CREATE {','.join(nodes_str + edges_str)}")

    # The next three rebuild the graph as test02, test04 and test06 leave it, for
    # the tests that check those deletions.
    def rebuild_without_edges_into_boaz_and_ori(self):
        self.conn.delete(GRAPH_ID)
        self.populate_graph()
        res = self.graph.query("""MATCH (s:person)-[e:know]->(d:person)
                                  WHERE d.name = "Boaz" OR d.name = "Ori"
                                  DELETE e""")
        assert res.relationships_deleted == 12

    def rebuild_without_roi_knows_alon(self):
        self.rebuild_without_edges_into_boaz_and_ori()
        res = self.graph.query("""MATCH (s:person {name: "Roi"})-[e:know]->(d:person {name: "Alon"})
                                  DELETE e""")
        assert res.relationships_deleted == 1

    def rebuild_without_alon_and_boaz(self):
        self.rebuild_without_roi_knows_alon()
        res = self.graph.query("""MATCH (s:person)
                                  WHERE s.name = "Boaz" OR s.name = "Alon"
                                  DELETE s""")
        assert res.nodes_deleted == 2

    # Count how many nodes contains the `name` attribute
    # remove the `name` attribute from some nodes
    # make sure the count updates accordingly,
    # restore `name` attribute from, verify that count returns to its original value.
    def test01_delete_attribute(self):
        # How many nodes contains the 'name' attribute
        query = """MATCH (n) WHERE EXISTS(n.name)=true RETURN count(n)"""
        actual_result = self.graph.query(query)
        nodeCount = actual_result.result_set[0][0]
        assert nodeCount == 7

        # Remove Tal's name attribute.
        query = """MATCH (n) WHERE n.name = 'Tal' SET n.name = NULL"""
        self.graph.query(query)

        # How many nodes contains the 'name' attribute,
        # should reduce by 1 from previous count.
        query = """MATCH (n) WHERE EXISTS(n.name)=true RETURN count(n)"""
        actual_result = self.graph.query(query)
        nodeCount = actual_result.result_set[0][0]
        assert nodeCount == 6

        # Reintroduce Tal's name attribute.
        query = """MATCH (n) WHERE EXISTS(n.name)=false SET n.name = 'Tal'"""
        actual_result = self.graph.query(query)

        # How many nodes contains the 'name' attribute
        query = """MATCH (n) WHERE EXISTS(n.name)=true RETURN count(n)"""
        actual_result = self.graph.query(query)
        nodeCount = actual_result.result_set[0][0]
        assert nodeCount == 7

    # Delete edges pointing into either Boaz or Ori.
    def test02_delete_edges(self):
        query = """MATCH (s:person)-[e:know]->(d:person) WHERE d.name = "Boaz" OR d.name = "Ori" RETURN count(e)"""
        actual_result = self.graph.query(query)
        edge_count = actual_result.result_set[0][0]

        query = """MATCH (s:person)-[e:know]->(d:person) WHERE d.name = "Boaz" OR d.name = "Ori" DELETE e"""
        actual_result = self.graph.query(query)
        assert actual_result.relationships_deleted == edge_count
        assert actual_result.nodes_deleted == 0

    # Make sure there are no edges going into either Boaz or Ori.
    def test03_verify_edge_deletion(self):
        self.rebuild_without_edges_into_boaz_and_ori()

        query = """MATCH (s:person)-[e:know]->(d:person)
                    WHERE d.name = "Boaz" OR d.name = "Ori"
                    RETURN COUNT(s)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 0

    # Remove 'know' edge connecting Roi to Alon
    # Leaving a single edge of type SameBirthday
    # connecting the two.
    def test04_delete_typed_edge(self):
        query = """MATCH (s:person {name: "Roi"})-[e:know]->(d:person {name: "Alon"})
                   RETURN count(e)"""

        actual_result = self.graph.query(query)
        edge_count = actual_result.result_set[0][0]

        query = """MATCH (s:person {name: "Roi"})-[e:know]->(d:person {name: "Alon"})
                   DELETE e"""

        actual_result = self.graph.query(query)
        assert actual_result.relationships_deleted == edge_count
        assert actual_result.nodes_deleted == 0

    # Make sure Roi is still connected to Alon
    # via the "SameBirthday" type edge.
    def test05_verify_delete_typed_edge(self):
        self.rebuild_without_roi_knows_alon()

        query = """MATCH (s:person {name: "Roi"})-[e:SameBirthday]->(d:person {name: "Alon"})
                   RETURN COUNT(s)"""
        actual_result = self.graph.query(query)
        assert len(actual_result.result_set) == 1

        query = """MATCH (s:person {name: "Roi"})-[e:know]->(d:person {name: "Alon"})
                   RETURN COUNT(s)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set[0][0] == 0

    # Remove both Alon and Boaz from the graph.
    def test06_delete_nodes(self):
        rel_count_query = """MATCH (a:person)-[e]->(b:person)
                             WHERE a.name = 'Boaz' OR a.name = 'Alon'
                             OR b.name = 'Boaz' OR b.name = 'Alon'
                             RETURN COUNT(e)"""
        rel_count_result = self.graph.query(rel_count_query)
        # Get the total number of unique edges (incoming and outgoing)
        # connected to Alon and Boaz.
        rel_count = rel_count_result.result_set[0][0]

        query = """MATCH (s:person)
                    WHERE s.name = "Boaz" OR s.name = "Alon"
                    DELETE s"""
        actual_result = self.graph.query(query)
        assert actual_result.relationships_deleted == rel_count
        assert actual_result.nodes_deleted == 2

    # Make sure Alon and Boaz are not in the graph.
    def test07_get_deleted_nodes(self):
        self.rebuild_without_alon_and_boaz()

        query = """MATCH (s:person)
                    WHERE s.name = "Boaz" OR s.name = "Alon"
                    RETURN s"""
        actual_result = self.graph.query(query)
        assert len(actual_result.result_set) == 0

    # Make sure Alon and Boaz are the only removed nodes.
    def test08_verify_node_deletion(self):
        self.rebuild_without_alon_and_boaz()

        query = """MATCH (s:person)
                   RETURN COUNT(s)"""
        actual_result = self.graph.query(query)
        nodeCount = actual_result.result_set[0][0]
        assert nodeCount == 5

    def test09_delete_entire_graph(self):
        # Make sure graph exists.
        query = """MATCH (n) RETURN COUNT(n)"""
        result = self.graph.query(query)
        nodeCount = result.result_set[0][0]
        assert nodeCount > 0

        # Delete graph.
        self.graph.delete()

        # Try to query a deleted graph.
        self.graph.query(query)
        result = self.graph.query(query)
        nodeCount = result.result_set[0][0]
        assert nodeCount == 0

    def test10_bulk_edge_deletion_timing(self):
        # Create large amount of relationships (50000).
        self.graph.query("""UNWIND range(1, 50000) as x CREATE ()-[:R]->()""")
        # Delete and benchmark for 300ms.
        query = """MATCH (a)-[e:R]->(b) DELETE e"""
        result = self.graph.query(query)
        assert result.relationships_deleted == 50000

    def test11_delete_entity_type_validation(self):
        # Currently we only support deletion of either nodes, edges or paths

        # Try to delete an integer.
        query = """UNWIND [1] AS x DELETE x"""
        try:
            self.graph.query(query)
            assert False
        except Exception as error:
            assert "Delete type mismatch" in str(error)

    def test12_delete_unwind_entity(self):
        self.graph.delete()

        # Create 10 nodes.
        self.graph.query("UNWIND range(1, 10) as x CREATE ()")

        # Unwind path nodes.
        query = """MATCH p = () UNWIND nodes(p) AS node DELETE node"""
        actual_result = self.graph.query(query)
        assert actual_result.nodes_deleted == 10
        assert actual_result.relationships_deleted == 0

        self.graph.query("UNWIND range(1, 10) as x CREATE ()")

        # Unwind collected nodes.
        query = """MATCH (n) WITH collect(n) AS nodes UNWIND nodes AS node DELETE node"""
        actual_result = self.graph.query(query)
        assert actual_result.nodes_deleted == 10
        assert actual_result.relationships_deleted == 0

    def test13_delete_path_elements(self):
        self.graph.delete()

        self.graph.query("CREATE ()-[:R]->()")

        # Delete projected
        # Unwind path nodes.
        query = """MATCH p = (src)-[e]->(dest) WITH nodes(p)[0] AS node, relationships(p)[0] as edge DELETE node, edge"""
        actual_result = self.graph.query(query)
        assert actual_result.nodes_deleted == 1
        assert actual_result.relationships_deleted == 1

    # Verify that variable-length traversals in each direction produce the correct results after deletion.
    def test14_post_deletion_traversal_directions(self):
        nodes = {}
        # Create entities.
        labels = ["Dest", "Src", "Src2"]
        for idx, l in enumerate(labels):
            node = Node(alias=f"n_{idx}", labels=l, properties={"val": idx})
            nodes[l] = node

        edges = [Edge(nodes["Src"], "R", nodes["Dest"]),
                 Edge(nodes["Src2"], "R", nodes["Dest"])]

        nodes_str = [str(n) for n in nodes.values()]
        edges_str = [str(e) for e in edges]
        self.graph.query(f"CREATE {','.join(nodes_str + edges_str)}")

        # Delete a node.
        query = """MATCH (n:Src2) DELETE n"""
        actual_result = self.graph.query(query)
        assert actual_result.nodes_deleted == 1
        assert actual_result.relationships_deleted == 1

        query = """MATCH (n1:Src)-[*]->(n2:Dest) RETURN COUNT(*)"""
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

        # Perform the same traversal, this time traveling from destination to source.
        query = """MATCH (n1:Src)-[*]->(n2:Dest {val: 0}) RETURN COUNT(*)"""
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

    def test15_update_deleted_entities(self):
        self.graph.delete()
        self.graph.query("CREATE ()-[:R]->()")

        # Attempt to update entities after deleting them.
        query = """MATCH (a)-[e]->(b) DELETE a, b SET a.v = 1, e.v = 2, b.v = 3"""
        actual_result = self.graph.query(query)
        assert actual_result.nodes_deleted == 2
        assert actual_result.relationships_deleted == 1
        # No properties should be set.
        # (Note that this behavior is left unspecified by Cypher.)
        # self.env.assertEqual(actual_result.properties_set, 0)

        # Validate that the graph is empty.
        query = """MATCH (a) RETURN a"""
        actual_result = self.graph.query(query)
        expected_result = []
        assert actual_result.result_set == expected_result

        # Two new nodes take the ids of the deleted ones, so an edge left behind
        # would show up between them.
        res = self.graph.query("CREATE (a), (b) RETURN ID(a), ID(b)")
        assert res.result_set == [[0, 1]]
        res = self.graph.query("MATCH ()-[e]-() RETURN e")
        assert res.result_set == []

    def test16_repeated_entity_deletion(self):
        self.graph.delete()

        # create 2 nodes cyclically connected by 2 edges
        actual_result = self.graph.query("CREATE (x1:A)-[r:R]->(n2:B)-[t:T]->(x1)")
        assert actual_result.nodes_created == 2
        assert actual_result.relationships_created == 2

        # attempt to repeatedly delete edges
        query = """MATCH ()-[r]-() delete r delete r, r delete r, r"""
        actual_result = self.graph.query(query)
        # 2 edges should be reported as deleted
        assert actual_result.relationships_deleted == 2

        # attempt to repeatedly delete nodes
        query = """MATCH (n) delete n delete n, n delete n, n"""
        actual_result = self.graph.query(query)
        # 2 nodes should be reported as deleted
        assert actual_result.nodes_deleted == 2

    def test17_invalid_deletions(self):
        self.graph.query("CREATE ()")

        # try to delete a value that's not a graph entity
        try:
            query = """DELETE 1"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "DELETE can only be called on nodes, paths and relationships" in str(e)

        # try to delete the output of a nonexistent function call
        try:
            query = """DELETE x()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "Unknown function 'x'" in str(e)

        # try to delete with no child op
        try:
            query = """DELETE rand()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "DELETE can only be called on nodes, paths and relationships" in str(e)

        # try to delete a function return that's not a graph entity
        try:
            query = """MATCH (a) DELETE rand()"""
            self.graph.query(query)
            assert False
        except ResponseError as e:
            assert "DELETE can only be called on nodes, paths and relationships" in str(e)

        # try deleting all scalar types at runtime
        queries = ["WITH 1 AS n DELETE n",
                   "WITH 'str' AS n DELETE n",
                   "WITH true AS n DELETE n",
                   "WITH [] AS n DELETE n",
                   "WITH {} AS n DELETE n"]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except ResponseError as e:
                assert "Delete type mismatch" in str(e)

    def test18_delete_self_edge(self):
        self.graph.query("CREATE (:person{name:'roi',age:32})")
        self.graph.query("CREATE (:person{name:'amit',age:30})")
        self.graph.query("MATCH (a:person) WHERE (a.name = 'roi') DELETE a")

        self.graph.query("CREATE (:person{name:'roi',age:32})")
        self.graph.query("MATCH (a:person), (b:person) WHERE (a.name = 'roi' AND b.name='amit')  CREATE (a)-[:knows]->(a)")
        res = self.graph.query("MATCH (a:person) WHERE (a.name = 'roi') DELETE a")

        assert res.nodes_deleted == 1
        assert res.relationships_deleted == 1

    def test19_random_delete(self):
        # test random graph deletion added as a result of a crash found in Graph_GetNodeEdges
        # when iterating Delta_Matrix of type BOOL with Delta_MatrixTupleIter_next_UINT64
        for i in range(1, 10):
            self.graph.delete()

            query = """UNWIND range(0, 10000) AS x CREATE (src:N {v: x}), (src)-[:R]->(:N), (src)-[:R]->(:N), (src)-[:R]->(:N)"""
            self.graph.query(query)

            query = """MATCH (n:N {v: floor(rand()*100001)}) DELETE n RETURN 1 LIMIT 1"""
            for _ in range(1, 10):
                self.graph.query(query)

    def test20_consecutive_delete_clauses(self):
        """Tests that consecutive `DELETE` clauses are handled correctly."""

        # clean the db
        self.graph.delete()

        # create a graph with 2 nodes, with labels N and M
        self.graph.query("CREATE (n:N) CREATE (m:M)")

        # delete the nodes in 2 consecutive delete clauses
        res = self.graph.query("MATCH p1=(n:N), p2=(m:M) DELETE nodes(p1)[0] \
            DELETE nodes(p2)[0]")

        # validate that the nodes were deleted
        assert res.nodes_deleted == 2

        # create 2 nodes, with the same label N
        self.graph.query("CREATE (:N), (:N)")
        res = self.graph.query("MATCH p=(n:N) DELETE nodes(p)[0] DELETE \
            nodes(p)[0]")

        # validate that the nodes were deleted
        assert res.nodes_deleted == 2

    def test21_not_existed_label(self):
        res = self.graph.query("CREATE (n:Foo:Bar)")
        assert res.nodes_created == 1
        assert res.labels_added == 2

        res = self.graph.query("MATCH (n) REMOVE n:Bar")
        assert res.labels_removed == 1

        res = self.graph.query("MATCH (n) REMOVE n:Bar")
        assert res.labels_removed == 0

        res = self.graph.query("MATCH (n:Bar) RETURN count(n)")
        assert res.result_set[0][0] == 0

    def test22_delete_reserve_id(self):
        # clean the db
        self.graph.delete()

        res = self.graph.query("UNWIND range(0, 10) AS i CREATE (:A {id: i})")
        assert res.nodes_created == 11

        # IDs freed by a query are not handed out again by the same query, as
        # `WITH *` keeps the deleted nodes in scope and a later clause may still
        # name them (#3164): fresh IDs here...
        res = self.graph.query("""
            MATCH (a:A)
            DELETE a
            WITH *
            CREATE (b:A)
            RETURN ID(b) ORDER BY ID(b)"""
        )
        assert res.nodes_deleted == 11
        assert res.nodes_created == 11
        assert res.result_set == [[i] for i in range(11, 22)]

        # ...and expecting them to be reused by the next query
        res = self.graph.query("""
            MATCH (a:A)
            DELETE a
            WITH *
            CREATE (b:A)
            RETURN ID(b) ORDER BY ID(b)"""
        )
        assert res.nodes_deleted == 11
        assert res.nodes_created == 11
        assert res.result_set == [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9], [10]]

        # clean the db
        self.graph.delete()

        res = self.graph.query("UNWIND range(0, 9) AS i CREATE (:A {id: i})")
        assert res.nodes_created == 10

        res = self.graph.query("""
            MATCH (a:A)
            WITH a, a.id as id
            DELETE a
            WITH *
            MERGE (b:A {id: id})
            RETURN ID(b), b.id ORDER BY ID(b)"""
        )
        assert res.nodes_deleted == 10
        assert res.nodes_created == 10
        assert res.result_set == [[i + 10, i] for i in range(10)]

        res = self.graph.query("""
            MATCH (a:A)
            WITH a, a.id as id
            DELETE a
            WITH *
            MERGE (b:A {id: id})
            RETURN ID(b), b.id ORDER BY ID(b) DESC"""
        )
        assert res.nodes_deleted == 10
        assert res.nodes_created == 10
        expected = [[i,i] for i in range(0, 10)]
        expected.reverse()
        assert res.result_set == expected

    def test23_delete_edges(self):
        # clean the db
        self.graph.delete()

        # test deleting edges delete the matrix entries correctly
        # GraphBLAS bug fixed in v9.1.0 https://github.com/DrTimothyAldenDavis/GraphBLAS/commit/01a3b746f29ea3bf03e7599b54d5e9a2b5e9dddb
        self.graph.query("UNWIND range(1, 1000000) AS v CREATE (:N {v: v})")

        for i in range(1, 1000):
            self.graph.query("MATCH (n:N) WITH n LIMIT 10000 DELETE n")
            self.graph.query("MATCH (n:N) RETURN n.v LIMIT 1")

    def test24_delete_visible_to_subsequent_pattern_predicate(self):
        # clean the db
        self.graph.delete()

        # regression test for issue:
        # DELETE not visible to subsequent WHERE pattern predicate in same query
        #
        # after DELETE r, the pattern predicate `NOT (b)<-[]-()` must reflect
        # the deletion - otherwise b is incorrectly filtered out and the
        # following DELETE b silently fails to persist

        # case 1: a single (orphaned) incoming edge - WHERE should pass and
        # the orphaned target node should be deleted
        result = self.graph.query("""CREATE (a:A {id:1})-[e:R]->(b:B {id:2})
        RETURN a, e, b""").result_set
        a = result[0][0]
        e = result[0][1]
        b = result[0][2]

        result = self.graph.query(
            """MATCH (a:A)-[r:R]->(b:B)
            DELETE r
            WITH b
            WHERE NOT (b)<-[]-()
            DELETE b""")

        assert result.nodes_deleted == 1
        assert result.relationships_deleted == 1

        # only the A node should remain
        result = self.graph.query("MATCH (n) RETURN n").result_set
        assert len(result) == 1
        assert result[0][0] == a

        # cleanup
        self.graph.delete()

        # case 2: multiple incoming edges - after deleting one, the target
        # still has another incoming edge so WHERE should filter it out
        # and the target node should NOT be deleted
        result = self.graph.query("""
            CREATE (a0:A {id:1})-[:R]->(b:B {id:2})<-[:R]-(a1:A {id:3})
            RETURN a0, b, a1""").result_set

        a0 = result[0][0]
        b  = result[0][1]
        a1 = result[0][2]

        result = self.graph.query("""
            MATCH (a:A {id:1})-[r:R]->(b:B)
            DELETE r
            WITH b
            WHERE NOT (b)<-[]-()
            DELETE b""")

        assert result.nodes_deleted == 0
        assert result.relationships_deleted == 1

        # both A nodes and the B node should still exist
        result = self.graph.query("""
        MATCH (n)
        RETURN n ORDER BY n.id""").result_set

        assert len(result) == 3
        assert result[0][0] == a0
        assert result[1][0] == b
        assert result[2][0] == a1

    def test25_delete_does_not_leave_phantom_label_entries(self):
        # clean the db
        self.graph.delete()

        # create a single labeled node and then grow the graph dimensions
        self.graph.query("CREATE (ghost:BOO)")
        self.graph.query("UNWIND range(0, 100000) AS x CREATE ()")

        # delete a subset that includes the BOO node (id 0)
        res = self.graph.query("MATCH (x) WITH x LIMIT 10000 DELETE x")
        assert res.nodes_deleted == 10000

        # regression: deleted node must not remain discoverable via label scan
        res = self.graph.query("MATCH (x:BOO) RETURN count(x)")
        assert res.result_set[0][0] == 0

        # regression: property access on labeled result must not hit undefined attribute
        res = self.graph.query("MATCH (x:BOO) WHERE x.id = 0 RETURN x")
        assert res.result_set == []

    def test26_delete_recycled_pending_edge(self):
        # Deleting an edge that was created in the same query must delete it,
        # including when the create was handed a recycled edge id.
        #
        # reserve_relationship() hands out an id from the graph's deleted set
        # without clearing it there, so for the whole life of the pending create
        # the id still reads as deleted. DELETE used to test only that flag and
        # so skipped the edge, leaving the create standing: the edge survived the
        # very query that deleted it. Ids are only recycled once something has
        # been deleted, which is why the first iteration below used to pass and
        # every later one leaked.
        self.graph.delete()

        self.graph.query("CREATE (:P {id: 1}), (:P {id: 2})")

        for i in range(6):
            res = self.graph.query("""
                MATCH (a:P {id: 1}), (b:P {id: 2})
                CREATE (a)-[r:R {uid: 999}]->(b)
                DELETE r
                RETURN id(r)"""
            )
            # The id pins the precondition. On the first pass nothing has been
            # freed yet so id 0 is fresh; from the second on it comes back off
            # the free list, which is the case that used to leak. Asserting it
            # stays 0 is what keeps this test exercising a recycled id — were
            # reclamation to stop, the ids would climb and this would fail
            # rather than quietly testing the already-working fresh-id path.
            assert res.result_set == [[0]]
            assert res.relationships_created == 1
            assert res.relationships_deleted == 1

            res = self.graph.query("MATCH ()-[r:R]->() RETURN count(r)")
            assert res.result_set[0][0] == 0

    def test27_delete_recycled_pending_edge_unique_constraint(self):
        # The leak above was silent until a unique constraint made it fatal: the
        # surviving edge kept its property, so the next execution of the same
        # query failed to create its edge at all.
        self.graph.delete()

        self.graph.query("CREATE (:P {id: 1}), (:P {id: 2})")
        self.graph.query("CREATE INDEX FOR ()-[r:R]-() ON (r.uid)")
        self.conn.execute_command(
            "GRAPH.CONSTRAINT", "CREATE", self.graph.name,
            "UNIQUE", "RELATIONSHIP", "R", "PROPERTIES", "1", "uid")
        wait_for_indices_to_sync(self.graph)

        for i in range(6):
            res = self.graph.query("""
                MATCH (a:P {id: 1}), (b:P {id: 2})
                CREATE (a)-[r:R {uid: 999}]->(b)
                DELETE r
                RETURN id(r)"""
            )
            assert res.result_set == [[0]]
            assert res.relationships_created == 1
            assert res.relationships_deleted == 1

        res = self.graph.query("MATCH ()-[r:R]->() RETURN count(r)")
        assert res.result_set[0][0] == 0

    def test28_delete_subset_of_recycled_pending_edges(self):
        # Same recycled-id path, but only one of two created edges is deleted —
        # guards against a fix that cancels every pending create indiscriminately.
        self.graph.delete()

        self.graph.query("CREATE (:P {id: 1}), (:P {id: 2})")

        # warm the free list so the ids below are recycled rather than fresh
        self.graph.query("""
            MATCH (a:P {id: 1}), (b:P {id: 2})
            CREATE (a)-[r:R]->(b)
            DELETE r""")

        res = self.graph.query("""
            MATCH (a:P {id: 1}), (b:P {id: 2})
            CREATE (a)-[r1:R {n: 1}]->(b), (a)-[r2:R {n: 2}]->(b)
            DELETE r1
            RETURN id(r1), id(r2)"""
        )
        # r1 takes the one id on the free list, r2 is allocated fresh — so the
        # edge being deleted is precisely the recycled one, and the edge that
        # must survive is not.
        assert res.result_set == [[0, 1]]
        assert res.relationships_created == 2
        assert res.relationships_deleted == 1

        res = self.graph.query("MATCH ()-[r:R]->() RETURN id(r), r.n")
        assert res.result_set == [[1, 2]]

    def test29_delete_recycled_pending_node_and_edge(self):
        # Coverage of the node-cascade path with every id reclaimed rather than
        # fresh: both endpoints and the edge come back off the free lists.
        #
        # Unlike test26-test28 this one passes with or without the relationship
        # fix, and deliberately stays here saying so. Deleting the nodes cascades
        # through `remove_pending_relationships_for_node`, which cancels the
        # edge's pending create outright, so the edge never reaches the
        # relationship arm of `delete_entity` and the recycled-id bug cannot
        # bite. What it does pin is that this cascade keeps handling recycled
        # node *and* edge ids correctly, which is the neighbouring path.
        self.graph.delete()

        # warm both free lists
        self.graph.query("CREATE (a:P {t: 0})-[r:R {t: 0}]->(b:P {t: 0})")
        self.graph.query("MATCH (a:P)-[r:R]->(b:P) DELETE a, r, b")

        for i in range(3):
            res = self.graph.query("""
                CREATE (a:P {t: 1})-[r:R {t: 2}]->(b:P {t: 3})
                WITH a, r, b
                DELETE a, r, b
                RETURN id(a), id(r), id(b)"""
            )
            assert res.result_set == [[0, 0, 1]]
            assert res.nodes_created == 2
            assert res.nodes_deleted == 2
            assert res.relationships_created == 1
            assert res.relationships_deleted == 1

            res = self.graph.query("MATCH (n) RETURN count(n)")
            assert res.result_set[0][0] == 0
            res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
            assert res.result_set[0][0] == 0

    def test30_deleted_edges_readable_after_node_delete(self):
        # Deleting a node has to snapshot the edges it carried so later clauses
        # can still read them. This pins that snapshot while the mechanism that
        # collects it changes from a full scan of every relationship tensor to a
        # per-node adjacency lookup.
        #
        # The edge here sits between two nodes that are both deleted, so it is
        # reachable from either end and must still be reported exactly once with
        # its pre-delete property.
        self.graph.delete()

        self.graph.query("CREATE (:A {n: 1})-[:R {w: 7}]->(:B {n: 2})")

        res = self.graph.query("""
            MATCH (a:A)-[r:R]->(b:B)
            DELETE a, b
            RETURN r.w, type(r), startNode(r).n, endNode(r).n"""
        )
        assert res.result_set == [[7, "R", 1, 2]]
        assert res.nodes_deleted == 2
        assert res.relationships_deleted == 1

        res = self.graph.query("MATCH (n) RETURN count(n)")
        assert res.result_set[0][0] == 0
        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 0

    def test31_deleted_edges_readable_across_batches(self):
        # Same snapshot, but over more rows than one runtime batch (1024), so the
        # delete runs as several batches and an edge may be snapshotted by one
        # batch and revisited by a later one. Every edge must still come back
        # with its own property.
        self.graph.delete()

        n = 2500
        self.graph.query(f"""
            UNWIND range(1, {n}) AS i
            CREATE (:Src {{i: i}})-[:E {{i: i}}]->(:Dst {{i: i}})"""
        )

        res = self.graph.query("MATCH (a:Src)-[r:E]->(b:Dst) DELETE a, b RETURN sum(r.i), count(r)")
        assert res.result_set == [[n * (n + 1) // 2, n]]
        assert res.nodes_deleted == 2 * n
        assert res.relationships_deleted == n

        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 0

    def test32_detach_delete_snapshots_only_incident_edges(self):
        # Unrelated edges must be left alone. The scan this replaces filtered a
        # full pass by endpoint membership; a per-node lookup has to reach exactly
        # the same edge set.
        self.graph.delete()

        self.graph.query("CREATE (:Keep {n: 1})-[:K {w: 1}]->(:Keep {n: 2})")
        self.graph.query("CREATE (:Drop {n: 3})-[:D {w: 2}]->(:Other {n: 4})")

        res = self.graph.query("MATCH (d:Drop) DETACH DELETE d RETURN d.n")
        assert res.result_set == [[3]]
        assert res.relationships_deleted == 1

        # the untouched edge and both its endpoints survive
        res = self.graph.query("MATCH (a:Keep)-[r:K]->(b:Keep) RETURN a.n, r.w, b.n")
        assert res.result_set == [[1, 1, 2]]
        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 1
        res = self.graph.query("MATCH (o:Other) RETURN o.n")
        assert res.result_set == [[4]]

    def test33_delete_node_that_is_only_an_edge_destination(self):
        # The deleted node is the *destination* of its edge, never the source. A
        # per-node lookup that followed only outgoing rows would find nothing
        # here and silently leave the edge behind.
        self.graph.delete()

        self.graph.query("CREATE (:Live {n: 1})-[:E {w: 9}]->(:Sink {n: 2})")

        res = self.graph.query("MATCH (s:Sink) DETACH DELETE s RETURN s.n")
        assert res.result_set == [[2]]
        assert res.relationships_deleted == 1

        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 0
        # the surviving source keeps no dangling degree
        res = self.graph.query("MATCH (l:Live) RETURN l.n, outdegree(l)")
        assert res.result_set == [[1, 0]]

    def test34_edge_props_readable_when_only_destination_deleted(self):
        # This is the case the snapshot exists for: the edge is read *after* the
        # node it hangs off is deleted, and the deleted node is the edge's
        # destination. The snapshot is collected per deleted node, so a lookup
        # that followed only outgoing rows would never see this edge and the
        # RETURN would come back empty instead of carrying its property.
        self.graph.delete()

        self.graph.query("CREATE (:Live {n: 1})-[:E {w: 9}]->(:Sink {n: 2})")

        res = self.graph.query("""
            MATCH (l:Live)-[r:E]->(s:Sink)
            DELETE s
            RETURN r.w, type(r), startNode(r).n"""
        )
        assert res.result_set == [[9, "E", 1]]

    def test35_edge_props_readable_when_only_source_deleted(self):
        # The mirror of test34, so neither direction can be dropped.
        self.graph.delete()

        self.graph.query("CREATE (:Live {n: 1})-[:E {w: 9}]->(:Sink {n: 2})")

        res = self.graph.query("""
            MATCH (l:Live)-[r:E]->(s:Sink)
            DELETE l
            RETURN r.w, type(r), endNode(r).n"""
        )
        assert res.result_set == [[9, "E", 2]]

    def test36_implicit_edge_cascade_across_types_and_directions(self):
        # `delete_implicit_edges` reuses one iterator pair per relationship type
        # and re-seeks it for each deleted node, instead of building a fresh pair
        # per node. A seek that failed to reposition would still find the first
        # node's edges and silently miss the rest, which reads as a large speedup
        # rather than as a failure — so this pins the cascade over many nodes and
        # over every type and direction.
        self.graph.delete()

        # one hub carrying both directions of four types, plus a self-loop
        self.graph.query("CREATE (h:Hub {n: 0})")
        for t in range(1, 5):
            self.graph.query(f"MATCH (h:Hub) CREATE (h)-[:T{t} {{w: {t}}}]->(:Out {{n: {t}}})")
            self.graph.query(f"MATCH (h:Hub) CREATE (:In {{n: {t}}})-[:T{t} {{w: {t}}}]->(h)")
        self.graph.query("MATCH (h:Hub) CREATE (h)-[:T1 {w: 99}]->(h)")

        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 9

        res = self.graph.query("MATCH (h:Hub) DELETE h")
        assert res.nodes_deleted == 1
        assert res.relationships_deleted == 9

        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 0
        # the far endpoints survive
        res = self.graph.query("MATCH (n) RETURN count(n)")
        assert res.result_set[0][0] == 8

    def test37_implicit_edge_cascade_over_many_nodes(self):
        # The same cascade spanning more nodes than one runtime batch, with each
        # node's edges reachable only by re-seeking the shared iterator.
        self.graph.delete()

        n = 5000
        self.graph.query(f"UNWIND range(1, {n}) AS i CREATE (:H2 {{i: i}})-[:TA]->(:E1 {{i: i}})")
        self.graph.query(
            f"UNWIND range(1, {n}) AS i MATCH (h:H2 {{i: i}}) CREATE (:E2 {{i: i}})-[:TB]->(h)")

        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 2 * n

        res = self.graph.query("MATCH (h:H2) DELETE h")
        assert res.nodes_deleted == n
        assert res.relationships_deleted == 2 * n

        res = self.graph.query("MATCH ()-[r]->() RETURN count(r)")
        assert res.result_set[0][0] == 0

    def test38_no_phantom_edge_after_endpoint_ids_are_reused(self):
        # #2771. Deleting an edge together with both of its endpoints used to
        # leave the pair's bit set in the adjacency matrix, on the theory that a
        # pair of deleted nodes is unreachable. Node ids are recycled, so the
        # next two nodes created inherit the bit and an anonymous traversal --
        # which reads the adjacency matrix directly, with no tensor lookup to
        # disagree with -- reports an edge that was never created. Binding the
        # relationship forces that lookup, so the two forms disagreed.
        def create(query, ids, msg):
            # The stale bit sits on the ids of the *deleted* nodes, so the bug
            # is only reachable while allocation keeps recycling them. Pinning
            # the ids at both ends -- on the original nodes and again on their
            # replacements -- makes a change in that behaviour fail here,
            # rather than quietly turning the traversal checks below into
            # assertions about a graph that never had the stale bit.
            res = self.graph.query(query)
            assert res.result_set == [ids], msg

        def assert_no_edges(msg):
            anon = self.graph.query("MATCH (x)-->(y) RETURN x.n, y.n").result_set
            bound = self.graph.query("MATCH (x)-[r]->(y) RETURN x.n, y.n").result_set
            assert anon == [], msg
            assert bound == [], msg

        # both endpoints deleted, ids 0 and 1 then reused
        msg = "both endpoints deleted"
        self.graph.delete()
        create("CREATE (a:A {n: 'a'})-[:R]->(b:B {n: 'b'}) RETURN ID(a), ID(b)",
               [0, 1], msg)
        res = self.graph.query("MATCH (a:A)-[r:R]->(b:B) DELETE a, b")
        assert res.nodes_deleted == 2
        assert res.relationships_deleted == 1
        create("CREATE (c:C {n: 'c'}), (d:D {n: 'd'}) RETURN ID(c), ID(d)",
               [0, 1], msg)
        assert_no_edges(msg)

        # self-loop: src and dst are the same recycled id
        msg = "self-loop"
        self.graph.delete()
        create("CREATE (a:A {n: 'a'})-[:R]->(a) RETURN ID(a)", [0], msg)
        self.graph.query("MATCH (a:A) DELETE a")
        create("CREATE (c:C {n: 'c'}) RETURN ID(c)", [0], msg)
        assert_no_edges(msg)

        # parallel edges of several types, deleted across two transactions
        msg = "parallel edges"
        self.graph.delete()
        create("""CREATE (a:A {n: 'a'}), (b:B {n: 'b'}),
                         (a)-[:R]->(b), (a)-[:R]->(b), (a)-[:S]->(b)
                  RETURN ID(a), ID(b)""", [0, 1], msg)
        self.graph.query("MATCH (a:A) DETACH DELETE a")
        self.graph.query("MATCH (b:B) DELETE b")
        create("CREATE (c:C {n: 'c'}), (d:D {n: 'd'}) RETURN ID(c), ID(d)",
               [0, 1], msg)
        assert_no_edges(msg)

        # the edge deleted explicitly alongside its endpoints
        msg = "explicit edge and both endpoints"
        self.graph.delete()
        create("CREATE (a:A {n: 'a'})-[:R]->(b:B {n: 'b'}) RETURN ID(a), ID(b)",
               [0, 1], msg)
        self.graph.query("MATCH (a:A)-[r:R]->(b:B) DELETE r, a, b")
        create("CREATE (c:C {n: 'c'}), (d:D {n: 'd'}) RETURN ID(c), ID(d)",
               [0, 1], msg)
        assert_no_edges(msg)

    def test39_surviving_edges_outlive_a_neighbour_deletion(self):
        # The converse of test38: clearing the adjacency entry must not
        # overreach. An edge between two surviving nodes stays visible to both
        # traversal forms after a neighbour is deleted and its id is reused,
        # and an edge deleted on its own leaves its endpoints intact.
        self.graph.delete()
        res = self.graph.query("""CREATE (a:A {n: 'a'})-[:R]->(b:B {n: 'b'}),
                                         (b)-[:R]->(c:C {n: 'c'}), (b)-[:S]->(c)
                                  RETURN ID(a)""")
        assert res.result_set == [[0]]

        self.graph.query("MATCH (a:A) DETACH DELETE a")
        # d has to take a's id for this to test anything: a stale a->b bit
        # would surface below as d->b.
        res = self.graph.query("CREATE (d:D {n: 'd'}) RETURN ID(d)")
        assert res.result_set == [[0]]

        # The anonymous form emits one row per adjacent pair, the bound form
        # one per relationship.
        res = self.graph.query("MATCH (x)-->(y) RETURN x.n, y.n")
        assert res.result_set == [['b', 'c']]
        res = self.graph.query(
            "MATCH (x)-[r]->(y) RETURN x.n, y.n, type(r) ORDER BY type(r)")
        assert res.result_set == [['b', 'c', 'R'], ['b', 'c', 'S']]

        # dropping one of the two types leaves the pair adjacent
        self.graph.query("MATCH (:B)-[r:S]->(:C) DELETE r")
        res = self.graph.query("MATCH (x)-->(y) RETURN x.n, y.n")
        assert res.result_set == [['b', 'c']]

        # dropping the last one clears it
        self.graph.query("MATCH (:B)-[r:R]->(:C) DELETE r")
        res = self.graph.query("MATCH (x)-->(y) RETURN x.n, y.n")
        assert res.result_set == []

    def test40_delete_same_edge_variable_twice(self):
        # Deleting the same edge variable a second time is a no-op, but it
        # used to decrement the relationship statistics again. That left a
        # phantom edge: a later MERGE saw a stale count and skipped creating
        # a relationship, so two semantically equivalent queries disagreed.
        # https://github.com/FalkorDB/FalkorDB/issues/1018
        self.graph.delete()

        # baseline - a single DELETE of x
        self.graph.query("""CREATE ()-[x:A]->()
                            DELETE x
                            MERGE ()<-[:B]-()
                            MERGE ()-[:C]->()""")
        expected = self.graph.query(
                "MATCH ()-[m]->() RETURN count(m)").result_set[0][0]
        expected_undirected = self.graph.query(
                "MATCH ()-[m]-() RETURN count(m)").result_set[0][0]
        assert expected == 2
        assert expected_undirected == expected

        # the same query with x deleted a second time must be equivalent
        self.graph.delete()
        self.graph.query("""CREATE ()-[x:A]->()
                            DELETE x
                            MERGE ()<-[:B]-()
                            DELETE x
                            MERGE ()-[:C]->()""")
        assert self.graph.query("MATCH ()-[m]->() RETURN count(m)").result_set[0][0] == expected

        # the edge must be reachable through either traversal direction -
        # a phantom edge showed up in one but not the other
        assert self.graph.query("MATCH ()-[m]-() RETURN count(m)").result_set[0][0] == expected_undirected

        # the same shape used to trip an assertion on the relationship
        # statistics (relation_idx / edge_count) rather than corrupt counts
        # https://github.com/FalkorDB/FalkorDB/issues/416
        self.graph.delete()
        self.graph.query("MERGE ()<-[x:A]-() DELETE x MERGE (:B)<-[:C]-() DELETE x")
        assert self.graph.query("MATCH ()-[m]->() RETURN count(m)").result_set[0][0] == 1

        # and this one tripped an 'i < n' assertion while re-deleting
        # https://github.com/FalkorDB/FalkorDB/issues/428
        self.graph.delete()
        self.graph.query("CREATE ()-[y:A]->() DELETE y CREATE ()-[:B]->() DELETE y")
        assert self.graph.query("MATCH ()-[m]->() RETURN count(m)").result_set[0][0] == 1

        # statistics must agree with what a scan actually finds
        res = self.graph.query("MATCH ()-[m:B]->() RETURN count(m)")
        assert res.result_set[0][0] == 1
        res = self.graph.query("MATCH ()-[m:A]->() RETURN count(m)")
        assert res.result_set[0][0] == 0

    def test41_degree_after_deleting_an_edge_created_in_the_same_query(self):
        # An edge created and deleted in one query never reaches the graph, so
        # the degree functions must not look its endpoints up there: doing so
        # panicked and took the server down.
        # https://github.com/FalkorDB/FalkorDB/issues/2769
        self.graph.delete()

        res = self.graph.query("""CREATE (a)-[r:R]->(b)
                                  DELETE r
                                  SET a.d = outdegree(a), b.d = indegree(b),
                                      a.t = outdegree(a, 'R'), b.t = indegree(b, 'R')
                                  RETURN a.d, b.d, a.t, b.t""")
        assert res.result_set == [[0, 0, 0, 0]]
        assert res.relationships_created == 1
        assert res.relationships_deleted == 1

        # mixed with a committed edge deleted and a created edge kept. The
        # degrees are computed in SET, before the query commits, so they read
        # the pending state: committed-edge subtraction, the surviving pending
        # edge's addition, and the created-then-deleted edge left out.
        self.graph.delete()
        self.graph.query("CREATE (:A)-[:R]->(:B)")
        res = self.graph.query("""MATCH (a:A)-[old:R]->(b:B)
                                  CREATE (a)-[gone:R]->(b), (a)-[kept:S]->(b)
                                  DELETE old, gone
                                  SET a.o = outdegree(a), b.i = indegree(b),
                                      a.r = outdegree(a, 'R'), b.s = indegree(b, 'S'),
                                      a.rs = outdegree(a, 'R', 'S')
                                  RETURN a.o, b.i, a.r, b.s, a.rs""")
        assert res.result_set == [[1, 1, 0, 1, 1]]

        res = self.graph.query("MATCH (a:A) RETURN outdegree(a), outdegree(a, 'S')")
        assert res.result_set == [[1, 1]]

    def test43_return_cascaded_edge_of_a_new_type(self):
        # The edge's type is new and its only edge is cascaded away by the
        # DETACH DELETE in the same statement. The compact reply (what this
        # client asks for) states the type by id, so the type has to be
        # registered even though no edge of it survives; it used to panic the
        # server on an unregistered type.
        # https://github.com/FalkorDB/FalkorDB/issues/3447
        self.graph.delete()

        res = self.graph.query(
            "CREATE (a {n: 1})-[r:NEW_TYPE {w: 5}]->(b {n: 2}) DETACH DELETE a RETURN r")
        assert len(res.result_set) == 1
        r = res.result_set[0][0]
        assert r.relation == "NEW_TYPE"
        assert r.properties == {"w": 5}

        # as in C, the type stays registered with no edge carrying it
        res = self.graph.query("CALL db.relationshipTypes()")
        assert res.result_set == [["NEW_TYPE"]]
        res = self.graph.query("MATCH ()-[e]->() RETURN count(e)")
        assert res.result_set[0][0] == 0

        # a later edge of the type resolves the same, registered id
        self.graph.query("CREATE ()-[:NEW_TYPE]->()")
        res = self.graph.query("MATCH ()-[e]->() RETURN type(e), count(e)")
        assert res.result_set == [["NEW_TYPE", 1]]


    def test42_fused_hop_keeps_a_node_a_live_edge_still_reaches(self):
        # s reaches z through x and through y. Deleting x->z must not hide z:
        # y->z is live. A fused anonymous chain multiplies a frontier row that
        # holds both x and y, and masking that product with the deleted layer
        # dropped z. The 1000 filler edges fold the creates into the base
        # matrix, so the delete stays in the deletion layer.
        self.graph.delete()
        self.graph.query("""CREATE (s {n:'s'}), (x {n:'x'}), (y {n:'y'}), (z {n:'z'}),
                                   (s)-[:A]->(x), (s)-[:A]->(y), (x)-[:A]->(z), (y)-[:A]->(z),
                                   (s)-[:B]->(x)
                            WITH 1 AS one UNWIND range(1, 1000) AS i
                            CREATE (:F)-[:A]->(:F)""")
        self.graph.query("MATCH ({n:'x'})-[e:A]->({n:'z'}) DELETE e")

        for q in ["MATCH (s {n:'s'})-[:A]->()-[:A]->(t) RETURN t.n",
                  "MATCH (s {n:'s'})-[:A|B]->()-[:A|B]->(t) RETURN t.n"]:
            assert self.graph.query(q).result_set == [['z']], q

        # with both paths deleted, z is gone
        self.graph.query("MATCH ({n:'y'})-[e:A]->({n:'z'}) DELETE e")
        for q in ["MATCH (s {n:'s'})-[:A]->()-[:A]->(t) RETURN t.n",
                  "MATCH (s {n:'s'})-[:A|B]->()-[:A|B]->(t) RETURN t.n"]:
            assert self.graph.query(q).result_set == [], q


    def test_deleted_node_id_is_not_reused_while_a_row_holds_it(self):
        """#3164: `WITH *` / `WITH a` keep a deleted node in scope; a node
        created after that must not take its id, or `SET a.x` / a second
        `DELETE a` would hit the new node. Deleting a deleted node is a no-op,
        counted once."""
        self.graph.delete()
        self.graph.query("CREATE (:N {id: 1}), (:N {id: 2})")

        res = self.graph.query(
            """MATCH (a:N {id: 1}) DELETE a
               WITH *
               CREATE (b:New {v: 1})
               DELETE a
               SET a.x = 5
               RETURN b.v, b.x""")
        assert res.nodes_created == 1
        assert res.nodes_deleted == 1
        assert res.result_set == [[1, None]]
        assert self.graph.query(
                "MATCH (n) RETURN labels(n), properties(n) ORDER BY n.id").result_set == [[["N"], {"id": 2}], [["New"], {"v": 1}]]


    def test_deleted_id_is_not_reused_in_the_same_query(self):
        # A node deleted before a WITH used to hand its id to a node created
        # after it, in the same query. The deleted node's snapshot stayed keyed
        # by that id and shadowed the live node through every accessor: it read
        # the dead node's labels and properties, WHERE filtered it out, and
        # MERGE did not see it and created a duplicate. A query no longer
        # reuses an id it freed, so the new node gets a fresh one.
        # https://github.com/FalkorDB/FalkorDB/issues/2876
        # https://github.com/FalkorDB/FalkorDB/issues/2759
        def fresh(q):
            self.graph.delete()
            self.graph.query(q)

        fresh("CREATE (:A {v:1})")
        res = self.graph.query("""MATCH (n) DELETE n WITH count(*) AS c
                                  CREATE (m {v:2}) WITH m
                                  MATCH (x) RETURN id(x), x.v, labels(x)""")
        assert res.result_set == [[1, 2, []]]

        fresh("CREATE (:A {v:1})")
        res = self.graph.query("""MATCH (n) DELETE n WITH count(*) AS c
                                  CREATE (m:B {v:2}) WITH m
                                  MATCH (x) WHERE x.v = 2 RETURN count(x)""")
        assert res.result_set == [[1]]

        fresh("CREATE (:A {v:1})")
        res = self.graph.query("""MATCH (n) DELETE n WITH count(*) AS c
                                  CREATE (m:B) RETURN labels(m), m:B, m:A""")
        assert res.result_set == [[["B"], True, False]]

        fresh("CREATE (:A {v:1})")
        res = self.graph.query("""MATCH (n) DELETE n WITH count(*) AS c
                                  CREATE (m {v:2}) SET m.v = 3 RETURN m.v""")
        assert res.result_set == [[3]]

        # MERGE must find the node the CREATE just made, not write a duplicate
        fresh("CREATE (:L {v:1})")
        res = self.graph.query("""MATCH (n) DELETE n WITH count(*) AS c
                                  CREATE (m:L {v:2}) WITH m
                                  MERGE (z:L {v:2}) RETURN id(z)""")
        assert res.nodes_created == 1
        res = self.graph.query("MATCH (z:L {v:2}) RETURN count(z)")
        assert res.result_set == [[1]]

        # a variable still bound to the deleted node keeps naming it: the new
        # node does not take its id
        fresh("CREATE ({v:1})")
        res = self.graph.query("""MATCH (n) DELETE n WITH n AS k
                                  CREATE (m {v:2}) RETURN id(k), id(m), m.v""")
        assert res.result_set == [[0, 1, 2]]

        # the next query may reuse the freed id
        res = self.graph.query("CREATE (m {v:3}) RETURN id(m)")
        assert res.result_set == [[0]]

        # the id came from a node created and deleted in the same query
        self.graph.delete()
        res = self.graph.query("""CREATE (d) DELETE d WITH 1 AS dummy
                                  CREATE (n:V {id: 1, k1: 2})
                                  RETURN n.k1, labels(n), properties(n), id(n)""")
        # `d` took id 0 and freed it; `n` must not be handed it back
        assert res.result_set == [[2, ["V"], {"id": 1, "k1": 2}, 1]]

        # relationships: property, type and endpoints of the new edge
        fresh("CREATE (:X)-[:R {v:1}]->(:Y), (:P), (:Q)")
        res = self.graph.query("""MATCH ()-[r]->() DELETE r WITH count(*) AS c
                                  MATCH (p:P), (q:Q) CREATE (p)-[m:S {v:2}]->(q)
                                  RETURN m.v, type(m), labels(startNode(m)),
                                         labels(endNode(m))""")
        assert res.result_set == [[2, "S", ["P"], ["Q"]]]


class testGraphBulkDeletion(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()

        if SANITIZER:
            cls.env.skip()

        cls.graph = cls.db.select_graph("bulk-delete")

    def leave_only_the_schema(self):
        # the labels A and B and the relationship types R and X stay known with
        # no entity, so db.meta.stats reports them as 0. The graph is not reset:
        # the counts also check that the test before this one deleted everything
        self.graph.query("CREATE (:A)-[:R]->(), (:B)-[:X]->()")
        res = self.graph.query("MATCH (n) DELETE n")
        assert res.nodes_deleted == 4
        assert res.relationships_deleted == 2

    def test01_bulk_delete_tensors(self):
        """ delete a large number of nodes > .5M
            implicitly deleted edges include tensors
        """

        #-----------------------------------------------------------------------
        # populate the graph
        #-----------------------------------------------------------------------

        q = """UNWIND range(1, 500000) as x
               CREATE (:A)-[:R]->()"""
        res = self.graph.query(q)
        assert res.nodes_created == 1000000
        assert res.relationships_created == 500000

        #-----------------------------------------------------------------------
        # introduce tensors
        # connect node s to t via multiple edges of the same type
        #-----------------------------------------------------------------------

        q = """MATCH (s), (t)
               WHERE ID(s) = 32442 AND ID(t) = 559139
               CREATE (s)-[:X]->(t), (s)-[:X]->(t), (s)-[:R]->(t)
               CREATE (t)-[:X]->(s), (t)-[:X]->(s), (t)-[:R]->(s)"""

        res = self.graph.query(q)
        assert res.relationships_created == 6

        #-----------------------------------------------------------------------
        # delete all nodes
        #-----------------------------------------------------------------------

        q = "MATCH (n) DELETE n"
        res = self.graph.query(q)
        assert res.nodes_deleted == 1000000
        assert res.relationships_deleted == 500006

        #-----------------------------------------------------------------------
        # verify graph stats
        #-----------------------------------------------------------------------

        q = "CALL db.meta.stats() YIELD labels, relTypes, nodeCount, relCount"
        res = self.graph.query(q).result_set

        labels    = res[0][0]
        relTypes  = res[0][1]
        nodeCount = res[0][2]
        relCount  = res[0][3]

        labels_expected    = {'A': 0}
        relTypes_expected  = {'R': 0, 'X': 0}
        relCount_expected  = 0
        nodeCount_expected = 0

        assert labels == labels_expected
        assert relTypes == relTypes_expected
        assert relCount == relCount_expected
        assert nodeCount == nodeCount_expected

    def test02_bulk_delete_diff_dim(self):
        """ delete a large number of nodes > .5M
            at the time of the deletion some matrices aren't at the right dimension
        """

        #-----------------------------------------------------------------------
        # populate the graph
        #-----------------------------------------------------------------------

        # introduce a small number of entities
        # these will eventually have their matrices lag behind in terms of dimentionality
        q = "CREATE (:A)-[:R]->()"""
        res = self.graph.query(q)
        assert res.nodes_created == 2
        assert res.relationships_created == 1

        # create additional entities under a different label / rel-types
        q = """UNWIND range(1, 499999) as x
               CREATE (:B)-[:X]->()"""
        res = self.graph.query(q)
        assert res.nodes_created == 999998
        assert res.relationships_created == 499999

        #-----------------------------------------------------------------------
        # delete all nodes
        #-----------------------------------------------------------------------

        q = "MATCH (n) DELETE n"
        res = self.graph.query(q)
        assert res.nodes_deleted == 1000000
        assert res.relationships_deleted == 500000

        #-----------------------------------------------------------------------
        # verify graph stats
        #-----------------------------------------------------------------------

        q = "CALL db.meta.stats() YIELD labels, relTypes, nodeCount, relCount"
        res = self.graph.query(q).result_set

        labels    = res[0][0]
        relTypes  = res[0][1]
        nodeCount = res[0][2]
        relCount  = res[0][3]

        labels_expected    = {'A': 0, 'B': 0}
        relTypes_expected  = {'R': 0, 'X': 0}
        relCount_expected  = 0
        nodeCount_expected = 0

        assert labels == labels_expected
        assert relTypes == relTypes_expected
        assert relCount == relCount_expected
        assert nodeCount == nodeCount_expected

    def test03_bulk_delete_overlap_edges(self):
        """
        combine the deletion of both explicit and implicitly edges
        where the explicit overlap the implicit
        """

        self.leave_only_the_schema()

        #-----------------------------------------------------------------------
        # populate the graph
        #-----------------------------------------------------------------------

        q = """UNWIND range(1, 500000) as x
               CREATE (:A)-[:R]->()"""
        res = self.graph.query(q)
        assert res.nodes_created == 1000000
        assert res.relationships_created == 500000

        #-----------------------------------------------------------------------
        # delete all nodes and a few explicit edges
        #-----------------------------------------------------------------------

        q = "MATCH ()-[e]->() WITH e LIMIT 1 MATCH (n) DELETE e, n"
        res = self.graph.query(q)
        assert res.nodes_deleted == 1000000
        assert res.relationships_deleted == 500000

        #-----------------------------------------------------------------------
        # verify graph stats
        #-----------------------------------------------------------------------

        q = "CALL db.meta.stats() YIELD labels, relTypes, nodeCount, relCount"
        res = self.graph.query(q).result_set

        labels    = res[0][0]
        relTypes  = res[0][1]
        nodeCount = res[0][2]
        relCount  = res[0][3]

        labels_expected    = {'A': 0, 'B': 0}
        relTypes_expected  = {'R': 0, 'X': 0}
        relCount_expected  = 0
        nodeCount_expected = 0

        assert labels == labels_expected
        assert relTypes == relTypes_expected
        assert relCount == relCount_expected
        assert nodeCount == nodeCount_expected

    def test04_bulk_delete_duplicated_nodes(self):
        """
        introduce duplicated nodes to the DELETE op
        """

        self.leave_only_the_schema()

        #-----------------------------------------------------------------------
        # populate the graph
        #-----------------------------------------------------------------------

        q = """UNWIND range(1, 500000) as x
               CREATE (:A)-[:R]->()"""
        res = self.graph.query(q)
        assert res.nodes_created == 1000000
        assert res.relationships_created == 500000

        #-----------------------------------------------------------------------
        # delete all nodes and a few explicit edges
        #-----------------------------------------------------------------------

        q = "MATCH (n) DELETE n, n, n"
        res = self.graph.query(q)
        assert res.nodes_deleted == 1000000
        assert res.relationships_deleted == 500000

        #-----------------------------------------------------------------------
        # verify graph stats
        #-----------------------------------------------------------------------

        q = "CALL db.meta.stats() YIELD labels, relTypes, nodeCount, relCount"
        res = self.graph.query(q).result_set

        labels    = res[0][0]
        relTypes  = res[0][1]
        nodeCount = res[0][2]
        relCount  = res[0][3]

        labels_expected    = {'A': 0, 'B': 0}
        relTypes_expected  = {'R': 0, 'X': 0}
        relCount_expected  = 0
        nodeCount_expected = 0

        assert labels == labels_expected
        assert relTypes == relTypes_expected
        assert relCount == relCount_expected
        assert nodeCount == nodeCount_expected

    def test05_bulk_delete_duplicated_edges(self):
        """
        combine the deletion of both explicit and implicitly edges
        where the explicit edges are duplicated
        """

        self.leave_only_the_schema()

        #-----------------------------------------------------------------------
        # populate the graph
        #-----------------------------------------------------------------------

        q = """UNWIND range(1, 500000) as x
               CREATE (:A)-[:R]->()"""
        res = self.graph.query(q)
        assert res.nodes_created == 1000000
        assert res.relationships_created == 500000

        #-----------------------------------------------------------------------
        # delete all nodes and a few explicit edges
        #-----------------------------------------------------------------------

        q = "MATCH ()-[e]->() WITH e LIMIT 1 MATCH (n) DELETE e, e, n, e, e"
        res = self.graph.query(q)
        assert res.nodes_deleted == 1000000
        assert res.relationships_deleted == 500000

        #-----------------------------------------------------------------------
        # verify graph stats
        #-----------------------------------------------------------------------

        q = "CALL db.meta.stats() YIELD labels, relTypes, nodeCount, relCount"
        res = self.graph.query(q).result_set

        labels    = res[0][0]
        relTypes  = res[0][1]
        nodeCount = res[0][2]
        relCount  = res[0][3]

        labels_expected    = {'A': 0, 'B': 0}
        relTypes_expected  = {'R': 0, 'X': 0}
        relCount_expected  = 0
        nodeCount_expected = 0

        assert labels == labels_expected
        assert relTypes == relTypes_expected
        assert relCount == relCount_expected
        assert nodeCount == nodeCount_expected


# Graphs living in different Redis logical databases (#2782).
#
# The module tracks every graph it holds in one process-wide registry. When
# that registry was keyed by key name alone, a graph created under a name
# another database already used displaced the first graph from it: the
# displaced graph then failed the writer-mode "is this graph still in the
# keyspace" check, and every later write to it aborted with "graph was deleted
# or replaced while the query was running" (a debug build died on an assert
# instead). MOVE and SWAPDB reached the same state without reusing a name in
# the same command, and a multi-key SAVE mixed up two graphs sharing a name.


class testMultiDb:
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env(enableDebugCommand=True)
        cls.conn = cls.env.getConnection()
        cls.port = cls.env.port
        cls.host = cls.env.host

    def teardown_method(self):
        self.conn.flushall()

    def con(self, db):
        return redis.Redis(host=self.host, port=self.port, db=db)

    def scan_type(self, db, key_type):
        # Every key of the type, across all pages of the scan.
        con, cursor, found = self.con(db), 0, []
        while True:
            cursor, keys = con.execute_command("SCAN", cursor, "TYPE", key_type)
            found += keys
            if int(cursor) == 0:
                return found

    def query(self, db, key, q):
        return self.con(db).execute_command("GRAPH.QUERY", key, q)

    def scalar(self, db, key, q):
        v = self.query(db, key, q)[1][0][0]
        # verbose replies carry some numbers as strings
        if isinstance(v, bytes) and re.fullmatch(rb'-?\d+', v):
            return int(v)
        return v

    def assert_writable(self, db, key, label):
        # a write that must not abort, then read it back
        before = self.scalar(db, key, f"MATCH (n:{label}) RETURN count(n)")
        self.query(db, key, f"CREATE (:{label} {{w: true}})")
        after = self.scalar(db, key, f"MATCH (n:{label}) RETURN count(n)")
        assert after == before + 1

    def assert_alive(self):
        assert self.conn.ping()

    def test01_same_name_two_dbs(self):
        self.query(0, "shared", "CREATE (:InDB0 {n: 'zero'})")
        self.query(1, "shared", "CREATE (:InDB1 {n: 'one'})")
        self.assert_alive()

        # each db sees its own graph
        assert self.scalar(0, "shared", "MATCH (n:InDB0) RETURN n.n") == b'zero'
        assert self.scalar(1, "shared", "MATCH (n:InDB1) RETURN n.n") == b'one'
        assert self.scalar(0, "shared", "MATCH (n:InDB1) RETURN count(n)") == 0
        assert self.scalar(1, "shared", "MATCH (n:InDB0) RETURN count(n)") == 0

        # and both are writable
        self.assert_writable(0, "shared", "InDB0")
        self.assert_writable(1, "shared", "InDB1")
        self.assert_alive()

    def test02_del_in_one_db_leaves_other_writable(self):
        self.query(0, "shared", "CREATE (:InDB0)")
        self.query(1, "shared", "CREATE (:InDB1)")
        assert self.con(1).delete("shared") == 1

        self.assert_writable(0, "shared", "InDB0")
        # recreate in db1, both writable again
        self.query(1, "shared", "CREATE (:Again)")
        self.assert_writable(0, "shared", "InDB0")
        self.assert_writable(1, "shared", "Again")
        self.assert_alive()

    def test03_move(self):
        self.query(0, "m", "CREATE (:Moved)")
        assert self.con(0).move("m", 2) is True
        self.query(0, "m", "CREATE (:Fresh)")

        assert self.scalar(2, "m", "MATCH (n:Moved) RETURN count(n)") == 1
        assert self.scalar(0, "m", "MATCH (n:Moved) RETURN count(n)") == 0
        self.assert_writable(2, "m", "Moved")
        self.assert_writable(0, "m", "Fresh")

        # and back again, onto a now-empty key
        self.con(0).delete("m")
        assert self.con(2).move("m", 0) is True
        self.assert_writable(0, "m", "Moved")
        self.assert_alive()

    def test04_swapdb(self):
        self.query(0, "s", "CREATE (:Swapped)")
        self.conn.swapdb(0, 3)
        self.query(0, "s", "CREATE (:Fresh)")

        assert self.scalar(3, "s", "MATCH (n:Swapped) RETURN count(n)") == 1
        self.assert_writable(3, "s", "Swapped")
        self.assert_writable(0, "s", "Fresh")

        # swap back: each graph follows its database
        self.conn.swapdb(0, 3)
        assert self.scalar(0, "s", "MATCH (n:Swapped) RETURN count(n)") == 2
        assert self.scalar(3, "s", "MATCH (n:Fresh) RETURN count(n)") == 2
        self.assert_writable(0, "s", "Swapped")
        self.assert_writable(3, "s", "Fresh")
        self.assert_alive()

    def test05_rename_while_other_db_has_name(self):
        self.query(0, "r", "CREATE (:InDB0)")
        self.query(1, "x", "CREATE (:InDB1)")
        self.con(1).rename("x", "r")

        self.assert_writable(0, "r", "InDB0")
        self.assert_writable(1, "r", "InDB1")
        assert self.scalar(1, "r", "MATCH (n:InDB0) RETURN count(n)") == 0

        # and the name it left is free in db1, while db0 is untouched
        self.query(1, "x", "CREATE (:New)")
        self.assert_writable(1, "x", "New")
        self.assert_writable(0, "r", "InDB0")
        self.assert_alive()

    def test06_save_reload_multi_key_same_name(self):
        if SANITIZER:
            self.env.skip()

        # small virtual-key threshold so both graphs are split across keys
        vkey_max = self.conn.execute_command("GRAPH.CONFIG", "GET", "VKEY_MAX_ENTITY_COUNT")[1]
        self.conn.execute_command("GRAPH.CONFIG", "SET", "VKEY_MAX_ENTITY_COUNT", 10)
        try:
            self.query(0, "g", "UNWIND range(1, 100) AS i CREATE (:A {v: i})-[:R {v: i}]->(:A {v: -i})")
            self.query(1, "g", "UNWIND range(1, 60) AS i CREATE (:B {v: i * 10})")
            # a second, uniquely-named split graph in db1 too
            self.query(1, "solo", "UNWIND range(1, 40) AS i CREATE (:C {v: i})")

            def check():
                assert self.scalar(0, "g", "MATCH (n:A) RETURN count(n)") == 200
                assert self.scalar(0, "g", "MATCH (n:A) RETURN sum(n.v)") == 0
                assert self.scalar(0, "g", "MATCH ()-[e:R]->() RETURN count(e)") == 100
                assert self.scalar(0, "g", "MATCH ()-[e:R]->() RETURN sum(e.v)") == 5050
                assert self.scalar(0, "g", "MATCH (n:B) RETURN count(n)") == 0
                assert self.scalar(1, "g", "MATCH (n:B) RETURN count(n)") == 60
                assert self.scalar(1, "g", "MATCH (n:B) RETURN sum(n.v)") == 18300
                assert self.scalar(1, "g", "MATCH (n:A) RETURN count(n)") == 0
                assert self.scalar(1, "solo", "MATCH (n:C) RETURN sum(n.v)") == 820
                # no virtual keys left behind in any db (telemetry streams
                # live next to their graph, and are not what this checks)
                def keys(db):
                    return sorted(k for k in self.con(db).keys("*") if not k.startswith(b'telemetry{'))
                assert keys(0) == [b'g']
                assert keys(1) == [b'g', b'solo']
                for db in range(16):
                    assert self.scan_type(db, "graphmeta") == []

            check()
            self.conn.execute_command("SAVE")
            check()
            self.conn.execute_command("DEBUG", "RELOAD")
            check()

            self.assert_writable(0, "g", "A")
            self.assert_writable(1, "g", "B")
            self.assert_writable(1, "solo", "C")
            self.assert_alive()
        finally:
            self.conn.execute_command("GRAPH.CONFIG", "SET", "VKEY_MAX_ENTITY_COUNT", vkey_max)

    @staticmethod
    def wait_for_key(con, key, timeout=10):
        # Telemetry is flushed by a background thread: poll for the stream rather
        # than sleep for a guessed time, on the one connection the caller has.
        deadline = time.time() + timeout
        while not con.exists(key) and time.time() < deadline:
            time.sleep(0.05)

    def test07_move_takes_the_telemetry_stream_with_the_graph(self):
        # The stream is named after the graph and sits in its database: moving the
        # graph leaves none behind, so a new graph of the name starts its own.
        self.query(0, "mv", "CREATE (:Moved)")
        stream = "telemetry{mv}"
        self.wait_for_key(self.con(0), stream)
        assert self.con(0).exists(stream) == 1

        assert self.con(0).move("mv", 1) is True
        assert self.con(0).exists(stream) == 0
        self.assert_writable(1, "mv", "Moved")

        self.query(0, "mv", "CREATE (:Fresh)")
        # Before any further query: each one logs an entry of its own.
        self.wait_for_key(self.con(0), stream)
        assert self.con(0).xlen(stream) == 1
        assert self.scalar(0, "mv", "MATCH (n:Moved) RETURN count(n)") == 0
        self.assert_alive()

    def test08_move_of_a_plain_key_leaves_other_keys_alone(self):
        con = self.con(0)
        con.set("k", "value")
        con.set("telemetry{k}", "keep")
        assert con.move("k", 1) is True
        assert con.get("telemetry{k}") == b"keep"
        self.assert_alive()

    def test09a_move_of_a_graph_leaves_a_non_stream_value_at_its_stream_name(self):
        # The cleanup after a move deletes the graph's telemetry stream, not whatever
        # else holds the name: a string at telemetry{ns} is nobody's history.
        con = self.con(0)
        self.query(0, "ns", "CREATE (:T)")
        stream = "telemetry{ns}"
        self.wait_for_key(con, stream)
        con.delete(stream)
        con.set(stream, "keep")
        assert con.move("ns", 1) is True
        assert con.get(stream) == b"keep"
        self.assert_alive()

    def test09b_move_of_a_graph_with_a_lossy_twin_takes_only_its_own_stream(self):
        # Two keys that differ in bytes can look the same once rendered as text. Each
        # graph's stream is named after its exact key bytes, so moving the
        # binary-keyed graph removes its stream and leaves the other's.
        con = self.con(0)
        graph_key, twin_key = "t\ufffd".encode(), b"t\xfe"
        con.execute_command("GRAPH.QUERY", graph_key, "CREATE (:T)")
        con.execute_command("GRAPH.QUERY", twin_key, "CREATE (:T)")
        stream, twin_stream = b"telemetry{" + graph_key + b"}", b"telemetry{" + twin_key + b"}"
        self.wait_for_key(con, stream)
        self.wait_for_key(con, twin_stream)
        assert con.exists(stream, twin_stream) == 2
        assert con.move(twin_key, 1) is True
        assert con.exists(stream) == 1
        assert con.exists(twin_stream) == 0
        self.assert_alive()

    def test09c_move_of_a_graph_with_a_nul_prefix_twin_leaves_the_twins_stream(self):
        # A stream is named after the graph's name up to its first NUL, so the graphs
        # `g` and `g\0tail` (the second made by RENAME) share `telemetry{g}`. Moving
        # the second must not delete the history of the one that stayed.
        con = self.con(0)
        con.execute_command("GRAPH.QUERY", "nulg", "CREATE (:T)")
        con.execute_command("GRAPH.QUERY", "nulsrc", "CREATE (:T)")
        stream = "telemetry{nulg}"
        self.wait_for_key(con, stream)
        assert con.exists(stream) == 1
        # keep the stream name of `nulg` for the renamed graph: its name is cut at the NUL
        assert con.rename("nulsrc", b"nulg\x00tail") is True
        assert con.move(b"nulg\x00tail", 1) is True
        assert con.exists(stream) == 1
        self.assert_alive()

    def test09d_del_of_a_graph_with_a_lossy_twin_takes_only_its_own_stream(self):
        # As test09b, for the deletion `DEL` queues.
        con = self.con(0)
        graph_key, twin_key = "d\ufffd".encode(), b"d\xfe"
        con.execute_command("GRAPH.QUERY", graph_key, "CREATE (:T)")
        con.execute_command("GRAPH.QUERY", twin_key, "CREATE (:T)")
        stream, twin_stream = b"telemetry{" + graph_key + b"}", b"telemetry{" + twin_key + b"}"
        self.wait_for_key(con, stream)
        self.wait_for_key(con, twin_stream)
        assert con.exists(stream, twin_stream) == 2
        assert con.delete(twin_key) == 1
        deadline = time.time() + 10
        while con.exists(twin_stream) and time.time() < deadline:
            time.sleep(0.05)
        assert con.exists(twin_stream) == 0
        assert con.exists(stream) == 1
        self.assert_alive()

    def test09e_del_then_swapdb_in_one_transaction_deletes_the_stream_it_left(self):
        # The deletion queued for db0 by `DEL` must follow the SWAPDB that runs
        # before the queue is drained: it belongs to the stream now in db1.
        stream = "telemetry{sw}"
        for db in (0, 1):
            self.query(db, "sw", "CREATE (:T)")
            self.wait_for_key(self.con(db), stream)
        pipe = self.con(0).pipeline(transaction=True)
        pipe.delete("sw")
        pipe.swapdb(0, 1)
        pipe.execute()
        time.sleep(0.5)
        # db0 now holds the graph that was in db1, with its stream; db1 holds the
        # stream the deleted graph left behind, which is the one to go
        assert self.con(0).exists("sw") == 1
        assert self.con(0).exists(stream) == 1
        assert self.con(1).exists(stream) == 0
        self.assert_alive()

    def test09_move_of_a_key_with_a_lossy_twin_name_leaves_the_graph_stream(self):
        # Key names are bytes, the module's records render them lossily: the
        # plain key b"g\xff" reads "g\ufffd", which is also the (valid UTF-8) name
        # of a graph. Moving the plain key must not delete that graph's
        # telemetry stream.
        con = self.con(0)
        graph_key, plain_key = "g\ufffd".encode(), b"g\xff"
        con.execute_command("GRAPH.QUERY", graph_key, "CREATE (:T)")
        stream = "telemetry{g\ufffd}".encode()
        self.wait_for_key(con, stream)
        assert con.exists(stream) == 1

        con.set(plain_key, "value")
        assert con.move(plain_key, 1) is True
        assert con.exists(stream) == 1
        assert self.con(1).get(plain_key) == b"value"

        # the graph itself still moves with its history removed
        assert con.move(graph_key, 1) is True
        assert con.exists(stream) == 0
        self.assert_alive()

    def test10_rename_of_a_plain_key_leaves_other_keys_alone(self):
        con = self.con(0)
        con.set("k", "value")
        con.set("telemetry{k}", "keep")
        assert con.rename("k", "k2") is True
        assert con.get("telemetry{k}") == b"keep"
        self.assert_alive()

    def test11_rename_of_a_graph_takes_its_telemetry_stream(self):
        self.query(0, "old", "CREATE (:R)")
        stream = "telemetry{old}"
        self.wait_for_key(self.con(0), stream)
        assert self.con(0).exists(stream) == 1
        assert self.con(0).rename("old", "new") is True
        assert self.con(0).exists(stream) == 0
        self.assert_writable(0, "new", "R")
        self.assert_alive()

    def test12_save_reload_multi_key_binary_names(self):
        # Two split graphs whose keys differ only in bytes that are not valid UTF-8:
        # their virtual keys and RDB headers carry the exact names, so each loads
        # back whole, under its own key.
        if SANITIZER:
            self.env.skip()

        con = self.con(1)
        names = [b"b\xfe", b"b\xff", "b\ufffd".encode()]
        vkey_max = self.conn.execute_command("GRAPH.CONFIG", "GET", "VKEY_MAX_ENTITY_COUNT")[1]
        self.conn.execute_command("GRAPH.CONFIG", "SET", "VKEY_MAX_ENTITY_COUNT", 10)
        try:
            for i, name in enumerate(names, 1):
                self.query(1, name, f"UNWIND range(1, {i * 20}) AS x CREATE (:N {{v: {i}}})")

            def check():
                for i, name in enumerate(names, 1):
                    assert self.scalar(1, name, "MATCH (n:N) RETURN count(n)") == i * 20
                    assert self.scalar(1, name, "MATCH (n:N) RETURN sum(n.v)") == i * i * 20
                left = [k for k in con.keys("*") if not k.startswith(b"telemetry{")]
                assert sorted(left) == sorted(names)

            check()
            self.conn.execute_command("SAVE")
            check()
            self.conn.execute_command("DEBUG", "RELOAD")
            check()
            for name in names:
                self.assert_writable(1, name, "N")
        finally:
            self.conn.execute_command("GRAPH.CONFIG", "SET", "VKEY_MAX_ENTITY_COUNT", vkey_max)

    def test13_restore_replace_over_a_graph(self):
        # RESTORE loads the new value, which registers it at the key, before it frees
        # the old one: that free must not unregister the new graph.
        con = self.con(1)
        self.query(1, "src", "CREATE (:New)")
        payload = con.dump("src")
        self.query(1, "dst", "CREATE (:Old)")
        for _ in range(2):
            con.restore("dst", 0, payload, replace=True)
            assert self.scalar(1, "dst", "MATCH (n:Old) RETURN count(n)") == 0
            self.assert_writable(1, "dst", "New")
        self.assert_writable(1, "src", "New")
        self.assert_alive()

    def test14_flush_then_recreate_in_one_transaction(self):
        # An asynchronous flush frees the old graph later, on another thread. The new
        # graph at the same key must be the only one the module knows there: renaming
        # it takes its own telemetry stream along whenever the old one is freed.
        stream = "telemetry{fl}"
        self.query(1, "fl", "CREATE (:Old)")
        self.query(0, "fl", "CREATE (:Kept)")
        con = self.con(1)
        # One thread frees flushed databases, in order: a million keys ahead of the
        # graph keep it alive past the RENAME below.
        self.con(5).execute_command("DEBUG", "POPULATE", 1000000)
        pipe = con.pipeline(transaction=True)
        pipe.execute_command("SELECT", 5)
        pipe.execute_command("FLUSHDB", "ASYNC")
        pipe.execute_command("SELECT", 1)
        pipe.execute_command("FLUSHDB", "ASYNC")
        pipe.execute_command("GRAPH.QUERY", "fl", "CREATE (:New)")
        pipe.xadd(stream, {"a": 1})
        pipe.rename("fl", "fl2")
        pipe.exists(stream)
        assert pipe.execute()[-1] == 0
        assert self.scalar(1, "fl2", "MATCH (n) RETURN count(n)") == 1
        self.assert_writable(1, "fl2", "New")
        # a flush of one database leaves the graphs of the others alone
        self.assert_writable(0, "fl", "Kept")
        self.assert_alive()

    def test15_debug_aux_leaves_the_client_on_its_database(self):
        # GRAPH.DEBUG AUX visits every database on the client's own connection.
        self.query(0, "aux", "CREATE (:A)")
        self.query(2, "aux", "CREATE (:A)")
        with self.con(1).client() as con:
            con.execute_command("GRAPH.DEBUG", "AUX", "START")
            assert con.client_info()["db"] == 1
            con.execute_command("GRAPH.DEBUG", "AUX", "END")
            assert con.client_info()["db"] == 1
        self.assert_alive()


class testMultiDbReplication:
    """What a graph's writes are replicated under: the exact bytes of the key that
    holds it, in its own database."""
    @classmethod
    def setup_class(cls):
        if SANITIZER:
            pytest.skip("sanitizer is not working correctly with replication")
        cls.env, cls.db = Env(env='oss', useSlaves=True)
        cls.conn = cls.env.getConnection()
        cls.replica = cls.env.getSlaveConnection()

    @staticmethod
    def in_db(conn, db):
        kwargs = {**conn.connection_pool.connection_kwargs, "db": db, "decode_responses": False}
        return redis.Redis(connection_pool=redis.ConnectionPool(
            connection_class=conn.connection_pool.connection_class, **kwargs))

    @staticmethod
    def poll(f, expected, timeout=60):
        deadline = time.time() + timeout
        while True:
            try:
                got = f()
            except redis.exceptions.ResponseError as e:
                got = e
            if got == expected or time.time() > deadline:
                return got
            time.sleep(0.05)

    @staticmethod
    def graph_keys(con):
        return sorted(k for k in con.keys("*") if not k.startswith(b"telemetry{"))

    def test01_write_to_a_binary_key(self):
        master, replica = self.in_db(self.conn, 1), self.in_db(self.replica, 1)
        key = b"w\xc3("
        master.execute_command("GRAPH.QUERY", key, "CREATE (:N)")
        master.execute_command("GRAPH.QUERY", key, "CREATE (:N)")
        count = lambda: replica.execute_command("GRAPH.RO_QUERY", key, "MATCH (n:N) RETURN count(n)")[1]
        assert self.poll(count, [[2]]) == [[2]]
        assert self.graph_keys(replica) == [key]

    def test02_write_in_flight_across_a_move_and_recreate(self):
        # The write is running when its graph moves to another database and a new graph
        # takes the key. No key of the client's database holds the graph any more, so
        # the write is refused; published under the name, it would reach the new graph
        # on the replica. The key is valid UTF-8 and holds U+FFFD, which once read as
        # "a name that could not be rendered" and let the write through.
        master, replica = self.in_db(self.conn, 2), self.in_db(self.replica, 2)
        key = "mv\ufffd".encode()
        master.execute_command("GRAPH.QUERY", key, "CREATE (:First)")
        outcome = []

        def write():
            try:
                outcome.append(self.in_db(self.conn, 2).execute_command(
                    "GRAPH.QUERY", key, "UNWIND range(1, 1000000) AS x CREATE (:Late {v: x})"))
            except redis.exceptions.ResponseError as e:
                outcome.append(e)

        t = threading.Thread(target=write)
        t.start()
        running = lambda: any(b":Late" in str(q).encode() for q in
                              self.conn.execute_command("GRAPH.INFO", "RunningQueries"))
        assert self.poll(running, True) is True
        time.sleep(0.05)
        pipe = master.pipeline(transaction=True)
        pipe.move(key, 3)
        pipe.execute_command("GRAPH.QUERY", key, "CREATE (:Second)")
        assert pipe.execute()[0] in (1, True)
        t.join()
        assert isinstance(outcome[0], redis.exceptions.ResponseError), outcome

        q = "MATCH (n) RETURN labels(n)[0], count(n)"
        for con in (master, replica):
            rows = lambda: con.execute_command("GRAPH.RO_QUERY", key, q)[1]
            assert self.poll(rows, [[b"Second", 1]]) == [[b"Second", 1]]

    def test03_settled_constraint_of_a_graph_renamed_to_a_binary_key(self):
        # A constraint settles on a background thread and announces its final status
        # under the key that holds the graph by then, whatever bytes it is made of.
        master, replica = self.in_db(self.conn, 4), self.in_db(self.replica, 4)
        key, renamed = "settling", b"settling\xff"
        master.execute_command("GRAPH.QUERY", key, "CREATE INDEX FOR (p:P) ON (p.id)")
        # Above the 10,000-entity threshold, so validation runs in the background;
        # in batches so that a slow (coverage) build stays under the client timeout.
        for start in range(0, 300000, 50000):
            master.execute_command("GRAPH.QUERY", key,
                                   f"UNWIND range({start}, {start + 49999}) AS x CREATE (:P {{id: x}})")
        # One transaction: the settle thread cannot take the GIL until the RENAME
        # has run, so it never settles before the key has moved.
        pipe = master.pipeline(transaction=True)
        pipe.execute_command("GRAPH.CONSTRAINT", "CREATE", key, "UNIQUE", "NODE", "P", "PROPERTIES", "1", "id")
        pipe.rename(key, renamed)
        assert pipe.execute()[1] is True
        for con in (master, replica):
            def status():
                rows = con.execute_command("GRAPH.RO_QUERY", renamed, "CALL db.constraints()")[1]
                return rows[0][4] if rows else None
            assert self.poll(status, b"OPERATIONAL", 120) == b"OPERATIONAL"
        assert self.graph_keys(replica) == [renamed]
