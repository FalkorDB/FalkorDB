from common import *
from checked_query import query, assert_nrm_rows, assert_result_set_equal_no_order, delete_graph

GRAPH_ID = "G"

class testGraphCreationFlow(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("graph_crud")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def create_people_graph(self, name):
        """a graph for one test: two people, A and B, who each know a C"""
        graph = self.db.select_graph(name)
        graph.query("""CREATE (:person {name:'A'})-[:knows]->({name:'C'}),
                              (:person {name:'B'})-[:knows]->({name:'C'})""")
        return graph

    def test01_create_return(self):
        query = """CREATE (a:person {name:'A'}), (b:person {name:'B'})"""
        result = self.graph.query(query)
        assert result.nodes_created == 2

        query = """MATCH (src:person)
                   CREATE (src)-[e:knows]->(dest {name:'C'})
                   RETURN src,e,dest ORDER BY ID(src) DESC LIMIT 1"""
        result = self.graph.query(query)
        assert result.nodes_created == 2
        assert result.relationships_created == 2
        assert len(result.result_set) == 1
        assert result.result_set[0][0].properties['name'] == 'B'

        # the LIMIT applies to the returned rows, not to what is created
        query = """MATCH (src:person)-[e]->(dest) RETURN src.name, type(e), dest.name ORDER BY src.name"""
        result = self.graph.query(query)
        assert result.result_set == [['A', 'knows', 'C'], ['B', 'knows', 'C']]

    def test02_create_from_prop(self):
        graph = self.create_people_graph("create_from_prop")

        query = """MATCH (p:person)-[e:knows]->()
                   CREATE (c:clone {doublename: p.name + toLower(p.name), source_of: TYPE(e)})
                   RETURN c.doublename, c.source_of ORDER BY c.doublename"""
        result = graph.query(query)
        expected_result = [['Aa', 'knows'], ['Bb', 'knows']]

        assert result.labels_added == 1
        assert result.nodes_created == 2
        assert result.properties_set == 4
        assert result.result_set == expected_result

    def test03_create_from_projection(self):
        query = """UNWIND [10,20,30] AS x CREATE (p:person {age:x}) RETURN p.age ORDER BY p.age"""
        result = self.graph.query(query)
        expected_result = [[10], [20], [30]]
        assert result.nodes_created == 3
        assert result.properties_set == 3
        assert result.result_set == expected_result

        query = """UNWIND ['Vancouver', 'Portland', 'Calgary'] AS city CREATE (p:person {birthplace: city}) RETURN p.birthplace ORDER BY p.birthplace"""
        result = self.graph.query(query)
        expected_result = [['Calgary'], ['Portland'], ['Vancouver']]
        assert result.nodes_created == 3
        assert result.properties_set == 3
        assert result.result_set == expected_result

    def test04_create_with_null_properties(self):
        query = """CREATE (a:L {v1: NULL, v2: 'prop'}) RETURN a"""
        result = self.graph.query(query)
        node = Node(labels="L", properties={"v2": "prop"})
        expected_result = [[node]]

        assert result.labels_added == 1
        assert result.nodes_created == 1
        assert result.properties_set == 1
        assert result.result_set == expected_result

        # Create 2 new nodes, one with no properties and one with a property 'v'
        query = """CREATE (:M), (:M {v: 1})"""
        self.graph.query(query)

        # Verify that a MATCH...CREATE accesses the property correctly.
        query = """MATCH (m:M) WITH m ORDER BY m.v DESC CREATE ({v: m.v})"""
        result = self.graph.query(query)
        assert result.nodes_created == 2
        assert result.properties_set == 1

    def test05_create_with_property_reference(self):
        # Queries that reference properties before they have been created should emit an error.
        try:
            query = """CREATE (a {val: 2}), (b {val: a.val})"""
            self.graph.query(query)
            assert False
        except redis.ResponseError as e:
            assert "'a' not defined" in str(e)

    def test06_create_project_volatile_value(self):
        graph = self.create_people_graph("create_project_volatile_value")

        # The path e is volatile; verify that it can be projected after entity creation.
        query = """MATCH ()-[e*]->() CREATE (:L) WITH e RETURN 5"""
        result = graph.query(query)
        expected_result = [[5], [5]]

        assert result.nodes_created == 2
        assert result.result_set == expected_result

        query = """UNWIND [1, 2] AS val WITH collect(val) AS arr CREATE (:L) RETURN arr"""
        result = graph.query(query)
        expected_result = [[[1, 2]]]

        assert result.nodes_created == 1
        assert result.result_set == expected_result

    # Fail when a property is a complex type nested within an array type
    def test07_create_invalid_complex_type_in_array(self):
        # Test combinations of invalid types with nested and top-level arrays
        # Invalid types are NULL, maps, nodes, edges, and paths
        queries = ["CREATE (a), (b) SET a.v = [b]",
                   "CREATE (a {v: ['str', [1, NULL]]})",
                   "CREATE (a {v: [[{k: 'v'}]]})"]

        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except redis.ResponseError as e:
                assert "Property values can only be of primitive types or arrays of primitive types" in str(e)

    # test creating a node with multiple attributes with the same name
    # expecting node with single attribute 'name' with the last mentioned value 'B'
    def test08_create_node_with_2_attr_same_name(self):
        query = """CREATE (a:N {name:'A', name:'B'})"""
        result = self.graph.query(query)
        assert result.nodes_created == 1
        assert result.properties_set == 1

        query = """MATCH (a:N) RETURN a.name"""
        result = self.graph.query(query)
        expected_result = [['B']]
        assert result.result_set == expected_result

    # test creating a node with some alias, and then creating an edge that touches that node
    # "variable redeclared" error should return only if the relation alias was already declared
    # also, a node cannot be redeclared unless it is used to create new edges in a pattern
    def test09_create_use_alias_in_many_clauses(self):
        query = """CREATE (n1:Node1) CREATE (n2:Node1) CREATE (n1)-[r:Rel1]->(n2)"""
        result = self.graph.query(query)
        assert result.nodes_created == 2
        assert result.relationships_created == 1

        # This is a valid query, even though 'n1' is redeclared in the CREATE clause
        query = """MATCH (n1:Node1) CREATE (n1)-[r:Rel1]->(n2)"""
        result = self.graph.query(query)
        assert result.nodes_created == 2
        assert result.relationships_created == 2

        queries = ["CREATE (n1)-[r:Rel1]->(n2) CREATE (n2)-[r:Rel1]->(n1)",
                   "CREATE (n1)-[r:Rel1]->(n2) CREATE (n2)-[r2:Rel1]->(n3), (n3)-[r:Rel1]->(n2)",
                   "MATCH (r) CREATE (r)",
                   "CREATE (n1)-[r:Rel1]->(n2), (n2)-[r:Rel1]->(n1)"]
        for query in queries:
            try:
                self.graph.query(query)
                assert False
            except redis.ResponseError as e:
                assert "The bound variable 'r' can't be redeclared in a CREATE clause" in str(e)

    # test creating queries with matching relationship type :R|R
    # the results can't report duplicates
    def test10_match_duplicated_reltype(self):
        query = """CREATE (a:A)-[r1:R1]->(b:B), (a:A)-[r2:R2]->(b:B)"""
        result = self.graph.query(query)
        assert result.nodes_created == 2
        assert result.relationships_created == 2
        assert result.labels_added == 2

        # search for same relationship multiple times, should report one relationship
        queries = ["MATCH (a:A)-[r:R1]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R1|R1]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R1|R1|R1|R1]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R2]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R2|R2]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R2|R2|R3]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R2|R2|R3|R4|R4]->(b:B) RETURN count(r)",
                   ]
        for query in queries:
            result = self.graph.query(query)
            expected_result = [[1]]
            assert result.result_set == expected_result

        # search for two relationship multiple times, should report two relationships
        queries = ["MATCH (a:A)-[r:R1|R2]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R1|R2|R1|R2]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R1|R1|R2|R2]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R1|R2|R2|R2]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R2|R1|R1|R1]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R2|R2|R1|R1]->(b:B) RETURN count(r)",
                   ]
        for query in queries:
            result = self.graph.query(query)
            expected_result = [[2]]
            assert result.result_set == expected_result

        # These queries should not report results
        queries = ["MATCH (a:A)<-[r:R1|R2]-(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R3]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R3|R3]->(b:B) RETURN count(r)",
                   "MATCH (a:A)-[r:R3|R3|R4|R4]->(b:B) RETURN count(r)",
                   ]
        for query in queries:
            result = self.graph.query(query)
            expected_result = [[0]]
            assert result.result_set == expected_result

    # Basic create, match, path and delete round trips on nodes and relationships. Every query goes through checked_query.query, which also runs it on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_graph_crud(self):
        res = query(self.checked_graph, "CREATE ()", write=True)
        assert res.result_set == []
        assert res.nodes_created == 1

        res = query(self.checked_graph, "MATCH (n) RETURN n")
        assert res.result_set == [[Node(0)]]

        res = query(self.checked_graph, "MATCH p=() RETURN p")
        assert res.result_set == [[Path([Node(0)], [])]]

        res = query(self.checked_graph, "MATCH (n) DELETE n", write=True)
        assert res.nodes_deleted == 1

        res = query(self.checked_graph, "MATCH (n) RETURN n")
        assert res.result_set == []

        res = query(self.checked_graph, "UNWIND range(1, 3) AS x CREATE (n:N) RETURN n", write=True)
        assert len(res.result_set) == 3
        assert all(row[0].labels == ["N"] for row in res.result_set)
        assert res.nodes_created == 3

        res = query(self.checked_graph, "MATCH (n:N), (m:N) RETURN n, m")
        assert len(res.result_set) == 9
        assert all(row[0].labels == ["N"] and row[1].labels == ["N"] for row in res.result_set)

        self.checked_graph.delete()

        res = query(self.checked_graph, 
            "UNWIND range(0, 2) AS x CREATE (n:N {v: x})-[r:R {v: x}]->(m:M {v: x}) RETURN n, r, m",
            write=True,
        )
        assert res.nodes_created == 6
        assert res.relationships_created == 3
        assert len(res.result_set) == 3
        assert_nrm_rows(res.result_set, [0, 1, 2])

        res = query(self.checked_graph, "MATCH (n)-[r:R]->(m) RETURN n, r, m")
        assert len(res.result_set) == 3
        assert_nrm_rows(res.result_set, [0, 1, 2])

        res = query(self.checked_graph, "MATCH (m)<-[r:R]-(n) RETURN n, r, m")
        assert len(res.result_set) == 3
        assert_nrm_rows(res.result_set, [0, 1, 2])

        res = query(self.checked_graph, "MATCH p=()-[:R]->() RETURN p")
        assert len(res.result_set) == 3
        vs = sorted([row[0].nodes()[0].properties["v"] for row in res.result_set])
        assert vs == [0, 1, 2]
        for row in res.result_set:
            p = row[0]
            assert len(p.nodes()) == 2
            assert len(p.edges()) == 1
            v = p.nodes()[0].properties["v"]
            assert p.nodes()[0].labels == ["N"]
            assert p.nodes()[0].properties == {"v": v}
            assert p.nodes()[1].labels == ["M"]
            assert p.nodes()[1].properties == {"v": v}
            assert p.edges()[0].relation == "R"
            assert p.edges()[0].properties == {"v": v}

        res = query(self.checked_graph, "MATCH (n:N) RETURN n.v")
        assert_result_set_equal_no_order(res, [[0], [1], [2]])

        res = query(self.checked_graph, "MATCH (n:N) DELETE n", write=True)
        assert res.nodes_deleted == 3
        assert res.relationships_deleted == 3
