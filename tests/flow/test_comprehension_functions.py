from common import *
from hypothesis import given, strategies as st
from checked_query import query, query_exception, delete_graph
from execution_plan_util import locate_operation

GRAPH_ID = "list_comprehension"

def _check_pattern_comprehension_plan(plan: ExecutionPlan):
    apply = locate_operation(plan.structured_plan, "Apply")
    return apply and                                          \
        len(apply.children) == 2 and                          \
        apply.children[1].name == "Aggregate" and             \
        locate_operation(apply.children[1], "Argument")

class testComprehensionFunctions(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("quantifiers_and_comprehensions")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    @classmethod
    def populate_graph(cls):
        # Construct a graph with the form:
        # (v1)-[e1]->(v2)-[e2]->(v3)
        node_props = ['v1', 'v2', 'v3']

        nodes = []
        for idx, v in enumerate(node_props):
            node = Node(alias=f"n_{idx}", labels="L", properties={"val": v})
            nodes.append(node)
        nodes_str = [str(node) for node in nodes]

        e0 = Edge(nodes[0], "E", nodes[1], properties={"edge_val": ['v1', 'v2']})
        e1 = Edge(nodes[1], "E", nodes[2], properties={"edge_val": ['v2', 'v3']})

        cls.graph.query(f"CREATE {', '.join(nodes_str)}, {e0}, {e1}")

    # Test list comprehension queries with scalar inputs and a single result row
    def test01_list_comprehension_single_return(self):
        expected_result = [[[2, 6]]]

        # Test logically identical queries that generate the same input array with different methods.
        query = """WITH [1,2,3] AS arr RETURN [elem IN arr WHERE elem % 2 = 1 | elem * 2]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """RETURN [elem IN [1,2,3] WHERE elem % 2 = 1 | elem * 2]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """RETURN [elem IN range(1,3) WHERE elem % 2 = 1 | elem * 2]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    def test02_list_comprehension_no_filter_no_map(self):
        expected_result = [[[1, 2, 3]]]
        query = """WITH [1,2,3] AS arr RETURN [elem IN arr]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result
        query = """RETURN [elem IN [1,2,3]]"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    def test03_list_comprehension_map_no_filter(self):
        query = """WITH [1,2,3] AS arr RETURN [elem IN arr | elem * 2]"""
        actual_result = self.graph.query(query)
        expected_result = [[[2, 4, 6]]]
        assert actual_result.result_set == expected_result

    def test04_list_comprehension_filter_no_map(self):
        query = """WITH [1,2,3] AS arr RETURN [elem IN arr WHERE elem % 2 = 1]"""
        actual_result = self.graph.query(query)
        expected_result = [[[1, 3]]]
        assert actual_result.result_set == expected_result

    def test05_list_comprehension_on_allocated_values(self):
        query = """WITH [toUpper('str1'), toUpper('str2'), toUpper('str3')] AS arr RETURN [elem IN arr]"""
        actual_result = self.graph.query(query)
        expected_result = [[['STR1', 'STR2', 'STR3']]]
        assert actual_result.result_set == expected_result

        query = """WITH [toUpper('str1'), toUpper('str2'), toUpper('str3')] AS arr RETURN [elem IN arr WHERE toLower(elem) = 'str2']"""
        actual_result = self.graph.query(query)
        expected_result = [[['STR2']]]
        assert actual_result.result_set == expected_result

        query = """WITH [toUpper('str1'), toUpper('str2'), toUpper('str3')] AS arr RETURN [elem IN arr WHERE toLower(elem) = 'str2' | elem + 'low']"""
        actual_result = self.graph.query(query)
        expected_result = [[['STR2low']]]
        assert actual_result.result_set == expected_result

    def test06_list_comprehension_on_graph_entities(self):
        query = """MATCH p=()-[*]->() WITH nodes(p) AS nodes RETURN [elem IN nodes]"""
        actual_result = self.graph.query(query)
        assert len(actual_result.result_set) == 3

        query = """MATCH p=()-[*]->() WITH nodes(p) AS nodes WITH [elem IN nodes | elem.val] AS vals RETURN vals ORDER BY vals"""
        actual_result = self.graph.query(query)
        expected_result = [[['v1', 'v2']],
                           [['v1', 'v2', 'v3']],
                           [['v2', 'v3']]]
        assert actual_result.result_set == expected_result

        query = """MATCH p=()-[*]->() WITH nodes(p) AS nodes RETURN [elem IN nodes WHERE elem.val = 'v2' | elem.val]"""
        actual_result = self.graph.query(query)
        expected_result = [[['v2']],
                           [['v2']],
                           [['v2']]]
        assert actual_result.result_set == expected_result

        query = """MATCH p=()-[*]->() WITH nodes(p) AS nodes RETURN [elem IN nodes WHERE elem.val = 'v2' | elem.val + 'a']"""
        actual_result = self.graph.query(query)
        expected_result = [[['v2a']],
                           [['v2a']],
                           [['v2a']]]
        assert actual_result.result_set == expected_result

    def test07_list_comprehension_in_where_predicate(self):
        # List comprehension with predicate in WHERE predicate on MATCH clause - evaluates to true
        query = """MATCH (n) WHERE n.val IN [x in ['v1', 'v3']] RETURN n.val ORDER BY n.val"""
        actual_result = self.graph.query(query)
        expected_result = [['v1'],
                           ['v3']]
        assert actual_result.result_set == expected_result

        # List comprehension with predicate in WHERE predicate - evaluates to true
        query = """WITH 1 AS a WHERE a IN [x in [1, 2]] RETURN a"""
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

        # List comprehension with predicate in WHERE predicate - evaluates to false
        query = """WITH 1 AS a WHERE a IN [x in [2,3]] RETURN a"""
        actual_result = self.graph.query(query)
        expected_result = []
        assert actual_result.result_set == expected_result

        # List comprehension with predicate and eval in WHERE predicate - evaluates to false
        query = """WITH 1 AS a WHERE size([i in [2,3] WHERE i > 5]) > 0 RETURN a"""
        actual_result = self.graph.query(query)
        expected_result = []
        assert actual_result.result_set == expected_result

        # List comprehension without predicate or eval in WHERE predicate - evaluates to true
        query = """WITH 1 AS a WHERE size([i in [2,3]]) > 0 RETURN a"""
        actual_result = self.graph.query(query)
        expected_result = [[1]]
        assert actual_result.result_set == expected_result

    def test08_list_comprehension_on_property_array(self):
        query = """MATCH (n)-[e]->() WITH n, e ORDER BY n.val RETURN [elem IN e.edge_val WHERE elem = n.val]"""
        actual_result = self.graph.query(query)
        expected_result = [[['v1']],
                           [['v2']]]
        assert actual_result.result_set == expected_result

    def test09_nested_list_comprehension(self):
        query = """RETURN [elem IN [nested_val IN range(0, 6) WHERE nested_val % 2 = 0] WHERE elem * 2 >= 4 | elem * 2]"""
        actual_result = self.graph.query(query)
        expected_result = [[[4, 8, 12]]]
        assert actual_result.result_set == expected_result

    def test10_any_all_comprehension_acceptance(self):
        # Reject ANY and ALL comprehensions that don't include a WHERE predicate.
        try:
            self.graph.query("RETURN any(x IN [1,2])")
            assert(False)
        except redis.ResponseError as e:
            # Expecting a type error.
            assert "requires a WHERE predicate" in str(e)

        try:
            self.graph.query("RETURN all(x IN [1,2])")
            assert(False)
        except redis.ResponseError as e:
            # Expecting a type error.
            assert "requires a WHERE predicate" in str(e)

    def test11_any_all_truth_table(self):
        # Test inputs and predicates where ANY and ALL are both false.
        query = """RETURN any(x IN [0,1] WHERE x = 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[False]]

        query = """RETURN all(x IN [0,1] WHERE x = 2)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[False]]

        # Test inputs and predicates where ANY is true and ALL is false.
        query = """RETURN any(x IN [0,1] WHERE x = 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[True]]

        query = """RETURN all(x IN [0,1] WHERE x = 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[False]]

        # Test inputs and predicates where ANY and ALL are both true.
        query = """RETURN any(x IN [0,1] WHERE x = 0 OR x = 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[True]]

        query = """RETURN all(x IN [0,1] WHERE x = 0 OR x = 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[True]]

        # Test inputs and predicates where ANY and ALL are both NULL.
        query = """RETURN any(x IN NULL WHERE x = 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[None]]

        query = """RETURN all(x IN NULL WHERE x = 1)"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[None]]

    def test12_any_all_on_property_arrays(self):
        # The first array evaluates to ['v1', 'v2'] and the second evaluates to ['v2', 'v3']
        query = """MATCH ()-[e]->() WITH e ORDER BY e.edge_val RETURN ANY(elem IN e.edge_val WHERE elem = 'v2' OR elem = 'v3')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[True], [True]]

        query = """MATCH ()-[e]->() WITH e ORDER BY e.edge_val RETURN ALL(elem IN e.edge_val WHERE elem = 'v2' OR elem = 'v3')"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == [[False], [True]]

    def test13_any_all_path_filtering(self):
        # Use ANY and ALL to introspect on named variable-length paths.
        # All paths should be returned using both ANY and ALL filters.
        expected_result = [['v1'], ['v1'], ['v2']]
        query = """MATCH p=()-[*]->() WHERE any(node IN nodes(p) WHERE node.val STARTS WITH 'v') WITH head(nodes(p)) AS n RETURN n.val ORDER BY n.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """MATCH p=()-[*]->() WHERE all(node IN nodes(p) WHERE node.val STARTS WITH 'v') WITH head(nodes(p)) AS n RETURN n.val ORDER BY n.val"""
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        # Run a query in which 2 paths pass an ANY filter and 1 path passes an ALL filter.
        query = """MATCH p=()-[*0..1]->() WHERE any(node IN nodes(p) WHERE node.val = 'v1') RETURN length(p) ORDER BY length(p)"""
        actual_result = self.graph.query(query)
        expected_result = [[0], [1]]
        assert actual_result.result_set == expected_result

        query = """MATCH p=()-[*0..1]->() WHERE all(node IN nodes(p) WHERE node.val = 'v1') RETURN length(p) ORDER BY length(p)"""
        actual_result = self.graph.query(query)
        expected_result = [[0]]
        assert actual_result.result_set == expected_result

    def test14_simple_pattern_comprehension(self):
        # Match all nodes and collect their destination's property in an array
        query = """MATCH (a) RETURN a.val AS v, [(a)-[]->(b) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        expected_result = [['v1', ['v2']],
                           ['v2', ['v3']],
                           ['v3', []]]
        assert actual_result.result_set == expected_result

        # Test logically equivalent rewrites of the pattern comprehension
        query = """MATCH (a) RETURN a.val AS v, [(a)-[:E]->(b:L) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """MATCH (a) RETURN a.val AS v, [(a:L)-[:E]->(b:L) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """MATCH (a) RETURN a.val AS v, [(b)<-[:E]-(a) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """MATCH (a) RETURN a.val AS v, [(b)<-[:E]-(a) WHERE NOT FALSE | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    def test15_variable_length_pattern_comprehension(self):
        # Match all nodes and collect their destination's property over all hops in an array
        query = """MATCH (a) RETURN a.val AS v, [(a)-[*0..]->(b) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        expected_result = [['v1', ['v1', 'v2', 'v3']],
                           ['v2', ['v2', 'v3']],
                           ['v3', ['v3']]]
        assert actual_result.result_set == expected_result

        # Test logically equivalent rewrites of the pattern comprehension
        query = """MATCH (a) RETURN a.val AS v, [(a)-[:E*0..]->(b) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

        query = """MATCH (a) RETURN a.val AS v, [(a)-[:E*0..]->(b:L) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result

    def test16_nested_pattern_comprehension(self):
        # Perform pattern comprehension inside a function call
        query = """MATCH (a) RETURN a.val AS v, size([p=(a)-[*0..]->() | p]) ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        expected_result = [['v1', 3],
                           ['v2', 2],
                           ['v3', 1]]
        assert actual_result.result_set == expected_result

    def test16b_nested_pattern_comprehension_outer_scope(self):
        # Inner pattern comprehensions must be able to reference variables
        # introduced by the enclosing pattern comprehension (e.g. `p` below).
        self.graph.delete()

        self.graph.query("CREATE (:Issue {id:1})-[:RAISED_BY]->"
                         "(:Person {name:'Alice'})-[:WORKS_FOR]->"
                         "(:Organization {name:'Acme'})")

        try:
            query = """MATCH (i:Issue)
                       RETURN [
                        (i)-[:RAISED_BY]->(p:Person)
                        WHERE p.name IS NOT NULL |
                            p { .name, worksFor: [
                                (p)-[:WORKS_FOR]->(o:Organization)
                                WHERE o.name IS NOT NULL |
                                    o { .name }
                                ]}
                            ][0] AS raisedBy"""

            actual_result = self.graph.query(query)
            expected_result = [[{'name': 'Alice',
                                 'worksFor': [{'name': 'Acme'}]}]]
            assert actual_result.result_set == expected_result

            # Triple-nested pattern comprehensions
            query = """MATCH (i:Issue)
                       RETURN [
                        (i)-[:RAISED_BY]->(p:Person) |
                            p { .name, worksFor: [
                                (p)-[:WORKS_FOR]->(o:Organization) |
                                    o { .name, employs: [
                                        (o)<-[:WORKS_FOR]-(p2:Person) |
                                            p2.name]}
                            ]}
                        ][0] AS r"""

            actual_result = self.graph.query(query)
            expected_result = [[{'name': 'Alice',
                                 'worksFor': [{'name': 'Acme',
                                               'employs': ['Alice']}]}]]
            assert actual_result.result_set == expected_result

        finally:
            # Restore the populated graph for subsequent tests
            self.graph.delete()
            self.populate_graph()

    def test17_pattern_comprehension_in_aggregation(self):
        # Perform pattern comprehension as an aggregation key
        query = """UNWIND range(1, 3) AS x MATCH (a) RETURN COUNT(a) AS v, [p=(a)-[]->(b) | b.val] AS w ORDER BY v, w"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        expected_result = [[3, []],
                           [3, ['v2']],
                           [3, ['v3']]]

        assert actual_result.result_set == expected_result

        # Perform pattern comprehension in an aggregation value
        query = """UNWIND range(1, 3) AS x MATCH (a) RETURN a.val AS v, collect([p=(a)-[*0..]->(b) | b.val]) ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        actual_result = self.graph.query(query)
        expected_result = [['v1', [['v1', 'v2', 'v3'], ['v1', 'v2', 'v3'], ['v1', 'v2', 'v3']]],
                           ['v2', [['v2', 'v3'], ['v2', 'v3'], ['v2', 'v3']]],
                           ['v3', [['v3'], ['v3'], ['v3']]]]
        assert actual_result.result_set == expected_result

    def test18_pattern_comprehension_with_filters(self):
        # Match all nodes and collect their destination's property in an array
        query = """MATCH (a) RETURN a.val AS v, [(a)-[]->(b {val: 'v2'}) | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        apply = locate_operation(plan.structured_plan, "Apply")
        filter = locate_operation(apply.children[1], "Filter")
        assert filter is not None
        actual_result = self.graph.query(query)
        expected_result = [['v1', ['v2']],
                           ['v2', []],
                           ['v3', []]]
        assert actual_result.result_set == expected_result

        query = """MATCH (a) RETURN a.val AS v, [(a)-[]->(b) WHERE b.val CONTAINS '3' | b.val] ORDER BY v"""
        plan = self.graph.explain(query)
        assert _check_pattern_comprehension_plan(plan)
        apply = locate_operation(plan.structured_plan, "Apply")
        filter = locate_operation(apply.children[1], "Filter")
        assert filter is not None
        actual_result = self.graph.query(query)
        expected_result = [['v1', []],
                           ['v2', ['v3']],
                           ['v3', []]]
        assert actual_result.result_set == expected_result

    def test19_variable_redefinition(self):
        # Use a list comprehension's variable in two different contexts
        # The shared variable is x
        query = """MATCH x=(a {val: 'v3'})
                   RETURN [x IN nodes(x) | [elem IN range(1, 2) | size(({val: 'v2'})-[]->(x))]]"""
        actual_result = self.graph.query(query)
        expected_result = [[[[1, 1]]]]
        assert actual_result.result_set == expected_result

        # Clear data
        self.graph.delete()

        # Create 10 nodes with incremental v attribute
        self.graph.query("UNWIND range(1, 10) AS x CREATE (:N{v:x})")

        # Validate n used correctly in each scope
        # Iterate each node create an array with v values from 1 to v
        query = """MATCH p=(n) RETURN [n in nodes(p) | [n in range(1, n.v) | n]]"""
        actual_result = self.graph.query(query)
        expected_result = [
            [[[1]]],
            [[[1, 2]]],
            [[[1, 2, 3]]],
            [[[1, 2, 3, 4]]],
            [[[1, 2, 3, 4, 5]]],
            [[[1, 2, 3, 4, 5, 6]]],
            [[[1, 2, 3, 4, 5, 6, 7]]],
            [[[1, 2, 3, 4, 5, 6, 7, 8]]],
            [[[1, 2, 3, 4, 5, 6, 7, 8, 9]]],
            [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]] ]
        assert actual_result.result_set == expected_result

    def test20_pattern_comprehension_in_switch_case(self):
        # start from nodes without relationships
        self.graph.delete()
        self.graph.query("UNWIND range(1, 10) AS x CREATE (:N{v:x})")

        query = "RETURN CASE WHEN [()-[]-() | 1] THEN [()-[]-() | 0] END AS v3"
        actual_result = self.graph.query(query)
        expected_result = [[[]]]
        assert actual_result.result_set == expected_result

        # Create a single relationship
        query = "CREATE ()-[:R]->()"
        self.graph.query(query)

        # Lookup for undirected relationship. For each releationship there will be an entry with the value 1.
        # The result of the case will be to lookup again and for each relationship add the value 0 to an array.
        # Since there is one relationship and the pattern matching is undirected we will get two matches.
        query = "RETURN CASE WHEN [()-[]-() | 1] THEN [()-[]-() | 0] END AS v3"
        actual_result = self.graph.query(query)
        expected_result = [[[0, 0]]]
        assert actual_result.result_set == expected_result

        # Similar but with more complex plan
        query = "RETURN CASE WHEN [()-[]-() | 1] THEN [()-[]-() | 0] WHEN [()-[]-()-[]-() | 1] THEN [()-[]-()-[]-() | 0] END AS v3"
        actual_result = self.graph.query(query)
        expected_result = [[[0, 0]]]
        assert actual_result.result_set == expected_result

        # Clear data
        self.graph.delete()

        # Create:
        # Node a with 2 outgoing relationships to b and c
        # Node d without relationships
        query = "CREATE (a {val: 1})-[:R1]->(b {val: 2}), (a)-[:R2]->(c {val: 3}), (d {val: 4})"
        self.graph.query(query)

        # Lookup for undirected relationship. For each releationship there will be an entry with the value 1.
        # The result of the case will be to lookup again and for each relationship add the LHS node's val field value to an array.
        # Since there is two relationships:
        # a-->b will yield 2 matches
        # a-->c will yield 2 matches
        # The result should be an array with [1, 1, 2, 3]

        query = "RETURN CASE WHEN [()-[]-() | 1] THEN [(a)-[]-() | a.val] END AS v3"
        actual_result = self.graph.query(query)
        expected_result = [[[1, 1, 2, 3]]]
        assert actual_result.result_set == expected_result

        # For each node, lookup for its undirected relationship. For each releationship there will be an entry with the value 1.
        # The result of the case will be to lookup again and for each relationship add the matched node's val field value to an array.
        # Since there is two relationships:
        # a, a-->b, a-->c will yield [1, 1]
        # b, a--b will yield [2]
        # c, a--c will yield [3]
        # d, will yield [] as there are no relationship matches
        # The result should be an array with [1, 1, 2, 3]
        query = "MATCH (n) WITH CASE WHEN [(n)-[]-() | 1] THEN [(n)-[]-() | n.val] END AS v3 RETURN v3"
        actual_result = self.graph.query(query)
        expected_result = [[[1, 1]], [[2]], [[3]], [[]]]
        assert actual_result.result_set == expected_result

    def test21_aggregation_in_pattern_comprehension(self):
        # Aggregation functions are not allowed inside a pattern comprehension's
        # eval expression or predicate. Previously this caused a server crash
        # (double-free / assertion failure) at execution time.
        # Validate that an explicit error is returned instead.

        # aggregation in eval expression
        try:
            self.graph.query("MATCH (n1) RETURN [(n1)-[]->(n2) | count(n1)] AS v1")
            assert(False)
        except redis.ResponseError as e:
            assert "Invalid use of aggregating function" in str(e)

        # aggregation in predicate
        try:
            self.graph.query("MATCH (n1) RETURN [(n1)-[]->(n2) WHERE count(n2) > 0 | n2] AS v1")
            assert(False)
        except redis.ResponseError as e:
            assert "Invalid use of aggregating function" in str(e)

    def test22_comprehension_predicate_after_with(self):
        # Validate that aliases referenced within comprehension predicate
        # (any/all/single/none) private-data are visible to the planner
        g = self.db.select_graph("comprehension_after_with")

        # delete graph in case it exists
        try:
            g.delete()
        except:
            pass

        g.query("CREATE (n:Person {name: 'Alice', tags: ['friend', 'colleague']})")

        try:
            # all() over a carried variable
            query = """MATCH (a:Person)
                       WITH a
                       WHERE all(item IN ['friend', 'colleague'] WHERE item IN a.tags)
                       RETURN a.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # all() over a renamed carried variable
            query = """MATCH (a:Person)
                       WITH a AS p
                       WHERE all(item IN ['friend', 'colleague'] WHERE item IN p.tags)
                       RETURN p.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # any() over a carried variable
            query = """MATCH (a:Person)
                       WITH a
                       WHERE any(item IN ['friend', 'missing'] WHERE item IN a.tags)
                       RETURN a.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # none() over a carried variable
            query = """MATCH (a:Person)
                       WITH a
                       WHERE none(item IN ['x', 'y'] WHERE item IN a.tags)
                       RETURN a.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # single() over a carried variable
            query = """MATCH (a:Person)
                       WITH a
                       WHERE single(item IN ['friend', 'x'] WHERE item IN a.tags)
                       RETURN a.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # list comprehension with predicate over a carried variable
            query = """MATCH (a:Person)
                       WITH a
                       WHERE size([item IN ['friend', 'colleague'] WHERE item IN a.tags]) = 2
                       RETURN a.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # reduce over a carried variable
            query = """MATCH (a:Person)
                       WITH a
                       WHERE reduce(s = 0, x IN a.tags | s + 1) = 2
                       RETURN a.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # negative case - predicate that should filter the row out
            query = """MATCH (a:Person)
                       WITH a
                       WHERE all(item IN ['x', 'y'] WHERE item IN a.tags)
                       RETURN a.name AS name"""
            assert g.query(query).result_set == []

        finally:
            g.delete()


    def test23_pattern_comprehension_in_where_predicate(self):
        # Pattern comprehensions used inside a WHERE predicate must be planned
        # as their own sub-plan, exactly as they are in WITH / RETURN.
        # https://github.com/FalkorDB/FalkorDB/issues/2028
        g = self.db.select_graph("pattern_comprehension_where")

        try:
            g.delete()
        except:
            pass

        g.query("""CREATE (:Person {name: 'Alice'})
                          -[:FRIEND_OF {tags: ['friend']}]->
                          (:Person {name: 'Bob'})""")

        try:
            # the reported repro: ANY() over a pattern comprehension that
            # refers to two already-bound aliases
            query = """MATCH (n:Person {name: 'Alice'}), (m:Person {name: 'Bob'})
                       WHERE ANY(rel IN [(n)-[r:FRIEND_OF]->(m) | r]
                                 WHERE 'friend' IN rel.tags)
                       RETURN n.name AS person1, m.name AS person2"""
            assert g.query(query).result_set == [['Alice', 'Bob']]

            # same shape, predicate that must not match
            query = """MATCH (n:Person {name: 'Alice'}), (m:Person {name: 'Bob'})
                       WHERE ANY(rel IN [(n)-[r:FRIEND_OF]->(m) | r]
                                 WHERE 'enemy' IN rel.tags)
                       RETURN n.name AS person1, m.name AS person2"""
            assert g.query(query).result_set == []

            # an empty comprehension is still a row: size(...) = 0 keeps Bob
            query = """MATCH (n:Person)
                       WHERE size([(n)-[:FRIEND_OF]->(x) | x]) = 0
                       RETURN n.name AS name ORDER BY name"""
            assert g.query(query).result_set == [['Bob']]

            # two pattern comprehensions in one predicate
            query = """MATCH (n:Person)
                       WHERE size([(n)-[:FRIEND_OF]->(a) | a]) +
                             size([(n)<-[:FRIEND_OF]-(b) | b]) = 1
                       RETURN n.name AS name ORDER BY name"""
            assert g.query(query).result_set == [['Alice'], ['Bob']]

            # a pattern comprehension alongside an existential pattern, which
            # is still planned as a SemiApply rather than collected
            query = """MATCH (n:Person)
                       WHERE (n)-[:FRIEND_OF]->()
                          OR size([(n)<-[:FRIEND_OF]-(y) | y]) > 0
                       RETURN n.name AS name ORDER BY name"""
            assert g.query(query).result_set == [['Alice'], ['Bob']]

            # WITH ... WHERE, resolving against the projected scope
            query = """MATCH (n:Person)
                       WITH n
                       WHERE size([(n)-[:FRIEND_OF]->(x) | x]) > 0
                       RETURN n.name AS name"""
            assert g.query(query).result_set == [['Alice']]

            # a preceding clause must still stitch below the comprehension's
            # Apply
            query = """MATCH (n:Person {name: 'Alice'})
                       WITH n
                       MATCH (m:Person {name: 'Bob'})
                       WHERE size([(n)-[:FRIEND_OF]->(m) | m]) > 0
                       RETURN n.name AS person1, m.name AS person2"""
            assert g.query(query).result_set == [['Alice', 'Bob']]

        finally:
            g.delete()

    def test24_unwind_pattern_comprehension(self):
        # UNWIND over a pattern comprehension must plan the comprehension as
        # its own sub-plan instead of evaluating it inline.
        # https://github.com/FalkorDB/FalkorDB/issues/2027
        g = self.db.select_graph("unwind_pattern_comprehension")

        try:
            g.delete()
        except:
            pass

        g.query("CREATE (:A {id: 1})-[:R]->(:B {v: 1})")
        g.query("MATCH (a:A {id: 1}) CREATE (a)-[:R]->(:B {v: 2})")

        try:
            # the reported repro and its variations on the projected expression
            assert g.query("UNWIND [()-[]->() | 1] AS x RETURN x ORDER BY x").result_set == [[1], [1]]
            assert g.query("UNWIND [()-[]->() | true] AS x RETURN DISTINCT x").result_set == [[True]]
            assert g.query("""UNWIND [()-[]->() | reduce(a = 0, b IN [1,2,3] | a + b)]
                           AS x RETURN DISTINCT x""").result_set == [[6]]

            # an explicit path variable in the pattern
            assert g.query("UNWIND [p = ()-[]->() | 1] AS x RETURN x ORDER BY x").result_set == [[1], [1]]

            # correlated with a preceding MATCH
            assert g.query("""MATCH (a:A {id: 1})
                           UNWIND [(a)-[:R]->(b:B) | b.v] AS v
                           RETURN v ORDER BY v""").result_set == [[1], [2]]

            # two comprehensions in one unwound expression
            assert g.query("""MATCH (a:A {id: 1})
                           UNWIND [(a)-[:R]->(b:B) | b.v] + [(a)-[:R]->(c:B) | c.v]
                           AS v RETURN v ORDER BY v""").result_set == [[1], [1], [2], [2]]

            # a predicate inside the comprehension
            assert g.query("""MATCH (a:A {id: 1})
                           UNWIND [(a)-[:R]->(b:B) WHERE b.v = 2 | b.v] AS v
                           RETURN v""").result_set == [[2]]

            # an empty comprehension unwinds to no rows
            assert g.query("""MATCH (n:B)
                           UNWIND [(n)-[:R]->(x) | x] AS y
                           RETURN count(y)""").result_set == [[0]]

            # the unwound values feed a following clause
            assert g.query("""MATCH (a:A {id: 1})
                           UNWIND [(a)-[:R]->(b:B) | b] AS n
                           MATCH (n)<-[:R]-(z)
                           RETURN n.v, z.id ORDER BY n.v""").result_set == [[1, 1], [2, 1]]

        finally:
            g.delete()

    # Lists long enough for the chunked, columnar evaluation of a comprehension
    # body (and spanning several chunks) must give exactly what per-element
    # evaluation gives: nulls filtered out, mixed types, outer variables, the
    # first error in element order, and `size()` counting without building.
    def test25_long_list_comprehension(self):
        g = self.db.select_graph("long_list_comprehension")
        try:
            g.query("""UNWIND range(1, 3000) AS i
                       CREATE (:N {id: i, v: CASE WHEN i % 7 = 0 THEN null
                                                  WHEN i % 11 = 0 THEN 'str'
                                                  ELSE i END})""")
            ns = "MATCH (n:N) WITH n ORDER BY n.id WITH collect(n) AS ns "

            def q(query, params=None):
                return g.query(query, params).result_set[0][0]

            ids = list(range(1, 3001))
            ints = [i for i in ids if i % 7 != 0 and i % 11 != 0]

            # A null property never passes; a string is unequal to any int.
            non_null = [i for i in ids if i % 7 != 0]
            assert q(ns + "RETURN [m IN ns WHERE m.v <> 5 | m.id]") == [i for i in non_null if i != 5]
            assert q(ns + "RETURN size([m IN ns WHERE m.v <> 5])") == len(non_null) - 1
            assert q(ns + "RETURN size([m IN ns WHERE m.v > 5])") == len([i for i in ints if i > 5])
            assert q(ns + "RETURN size([m IN ns WHERE m.v IS NULL])") == len([i for i in ids if i % 7 == 0])
            assert q(ns + "RETURN [m IN ns WHERE m.v = 'str' | m.id][0..3]") == [11, 22, 33]
            # A negative literal compares like any other constant.
            assert q(ns + "RETURN [m IN ns WHERE m.v > -1 AND m.id < 4 | -m.id]") == [-1, -2, -3]

            # Outer variables and parameters reach the body.
            assert q(ns + "WITH ns, 1000 AS k RETURN size([m IN ns WHERE m.id > k])") == 2000
            assert q(ns + "RETURN size([m IN ns WHERE m.id > $k])", {"k": 2990}) == 10
            assert q(ns + "WITH ns, null AS k RETURN size([m IN ns WHERE m.id > k])") == 0

            # Quantifiers count true / false / null over every element.
            assert q(ns + "RETURN all(m IN ns WHERE m.v > 0)") is None
            assert q(ns + "RETURN any(m IN ns WHERE m.v = 3000)") == True
            assert q(ns + "RETURN any(m IN ns WHERE m.v = 3001)") is None
            assert q(ns + "RETURN any(m IN ns WHERE m.id = -1)") == False
            assert q(ns + "RETURN single(m IN ns WHERE m.id = 2999)") == True
            assert q(ns + "RETURN none(m IN ns WHERE m.id < 0)") == True

            # Streamed sources, nested comprehensions.
            assert q("RETURN size([x IN range(1, 5000) WHERE x % 3 = 0])") == 1666
            assert q("""WITH range(1, 3000) AS l
                     RETURN [x IN l WHERE size([y IN l WHERE y < x]) = 2]""") == [3]

            # The error raised is the first one in element order, whichever of
            # the predicate and the projection raises it.
            for query, error in [
                ("""WITH range(0, 3000) AS l RETURN [x IN l
                    WHERE CASE WHEN x = 5 THEN NOT x ELSE true END | 10 / (x - 1)]""",
                 "Division by zero"),
                ("""WITH range(0, 3000) AS l RETURN [x IN l
                    WHERE CASE WHEN x = 1 THEN NOT x ELSE true END | 10 / (x - 5)]""",
                 "Type mismatch"),
                # Counting still evaluates the projection.
                ("WITH range(0, 3000) AS l RETURN size([x IN l | 10 / (x - 2000)])",
                 "Division by zero"),
            ]:
                try:
                    g.query(query)
                    assert False, f"{query} unexpectedly succeeded"
                except ResponseError as e:
                    assert error in str(e)
        finally:
            g.delete()

    def test25b_non_boolean_predicate_over_a_long_list(self):
        # Long enough (>= 16 elements) to take the columnar path: a predicate
        # that is neither a boolean nor null is a type error there too, for
        # the list, `size()` (tally) and quantifier (count) sinks.
        for query in [
            "RETURN [x IN range(1, 20) WHERE x | x]",
            "RETURN [x IN range(1, 20) WHERE x]",
            "RETURN size([x IN range(1, 20) WHERE x | x])",
            "WITH range(1, 20) AS l RETURN [x IN l WHERE x + 1 | x]",
            "WITH range(1, 20) AS l RETURN size([x IN l WHERE x + 1])",
            "WITH range(1, 20) AS l RETURN all(x IN l WHERE x + 1)",
        ]:
            try:
                self.graph.query(query)
                assert False, f"{query} unexpectedly succeeded"
            except ResponseError as e:
                assert "Type mismatch" in str(e)

    def test26_size_of_comprehension_inside_a_list(self):
        # `size([...])` counts inside a list literal and a function's arguments
        # too, where the expression is not evaluated on its own.
        for query, expected in [
            ("RETURN [size([x IN range(1, 5) WHERE x > 2])]", [3]),
            ("RETURN [size([x IN range(1, 5) | x * 2]), size([x IN [1, 2] WHERE x > 1])]", [5, 1]),
            ("RETURN coalesce(null, size([x IN range(1, 4) WHERE x % 2 = 0])) + 1", 3),
            ("RETURN [[size([x IN range(1, 3) | x])]]", [[3]]),
        ]:
            assert self.graph.query(query).result_set[0][0] == expected

    def test25_pattern_comprehension_labels_do_not_constrain_the_match(self):
        # A label on a shared node inside a pattern comprehension filters the
        # comprehension only, not the MATCH that bound the node.
        g = self.db.select_graph("comprehension_label_leak")
        try:
            g.query("CREATE (:A {v:1})-[:R]->(:B {v:0}), (:B {v:5})")
            res = g.query("MATCH (a) RETURN a.v, [(a:A)-->(b) | b.v] AS l ORDER BY a.v")
            assert res.result_set == [[0, []], [1, [0]], [5, []]]
        finally:
            g.delete()

    # List quantifiers and list comprehensions, including their error cases. Every query goes through checked_query.query, which also runs it on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_quantifier(self):
        # Test non-boolean expressions
        q = "RETURN all(x IN [1, 2, 3] WHERE x + 1) AS res"
        query_exception(self.checked_graph, q, "Type mismatch: expected Boolean but was Integer")

        res = query(self.checked_graph, "RETURN any(x IN [1, 2, 3] WHERE null) AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN none(x IN [1, 2, 3] WHERE null) AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN single(x IN [1, 2, 3] WHERE null) AS res")
        assert res.result_set == [[None]]

        # Test mixed boolean and null values
        res = query(self.checked_graph, "RETURN all(x IN [true, null] WHERE x) AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN any(x IN [false, null] WHERE x) AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN none(x IN [false, null] WHERE x) AS res")
        assert res.result_set == [[None]]

        res = query(self.checked_graph, "RETURN single(x IN [true, null] WHERE x) AS res")
        assert res.result_set == [[None]]

    @given(st.lists(st.integers(-10, 10)))
    def test_prop_quantifier(self, a):
        res = query(self.checked_graph, "RETURN all(x IN $a WHERE x > 0)", params={"a": a})
        assert res.result_set == [[all(x > 0 for x in a if x is not None)]]

        res = query(self.checked_graph, "RETURN any(x IN $a WHERE x > 0)", params={"a": a})
        assert res.result_set == [[any(x > 0 for x in a if x is not None)]]

        res = query(self.checked_graph, "RETURN none(x IN $a WHERE x > 0)", params={"a": a})
        assert res.result_set == [[not any(x > 0 for x in a if x is not None)]]

        res = query(self.checked_graph, "RETURN single(x IN $a WHERE x > 0)", params={"a": a})
        assert res.result_set == [[len([x for x in a if x is not None and x > 0]) == 1]]

    def test_list_comprehension(self):
        ## without where and without expr
        res = query(self.checked_graph, "RETURN [x IN range(1, 10)] AS result")
        assert res.result_set == [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]

        ## with where and without expr
        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x % 2 = 0] AS result")
        assert res.result_set == [[[2, 4, 6, 8, 10]]]

        ## with where and with expr
        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x % 2 = 0 | x + 1] AS result")
        assert res.result_set == [[[3, 5, 7, 9, 11]]]

        ## error in where
        q = "RETURN [x IN range(1, 10) WHERE x % 'a' = 2] AS result"
        query_exception(self.checked_graph, q, "Type mismatch: expected Integer, Float, or Null but was")

        ## error in expr
        q = "RETURN [x IN range(1, 10) WHERE x % 2 = 0 | x / 'a'] AS result"
        query_exception(self.checked_graph, q, "Type mismatch: expected Integer, Float, or Null but was")

        ## embedded
        res = query(self.checked_graph, "RETURN [y IN [x IN range(1, 10)]] AS result")
        assert res.result_set == [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) | range(1, x)] AS result")
        expected = [[[list(range(1, i + 1)) for i in range(1, 11)]]]
        assert res.result_set == expected

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x > 5] AS result")
        assert res.result_set == [[[6, 7, 8, 9, 10]]]

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x < 5] AS result")
        assert res.result_set == [[[1, 2, 3, 4]]]

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x = 5] AS result")
        assert res.result_set == [[[5]]]

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x < 0] AS result")
        assert res.result_set == [[[]]]

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x > 0] AS result")
        assert res.result_set == [[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]

        res = query(self.checked_graph, "RETURN [x IN range(1, 10) WHERE x < -5] AS result")
        assert res.result_set == [[[]]]

    def test_list_comprehension_non_list_source(self):
        # A null source gives null, like reduce() and the quantifiers; it is not
        # UNWIND, where null means "no rows".
        for q in [
            "RETURN [x IN null | x] AS result",
            "RETURN [x IN null WHERE x > 1] AS result",
            "WITH null AS l RETURN [x IN l | x + 1] AS result",
        ]:
            assert query(self.checked_graph, q).result_set == [[None]], q

        # A scalar source is a type error, not a one-element list.
        for q in [
            "RETURN [x IN 5 | x] AS result",
            "WITH 'a' AS l RETURN [x IN l | x] AS result",
        ]:
            query_exception(self.checked_graph, q, "Type mismatch: expected List or Null but was")

        # Empty lists and ranges still give [].
        assert query(self.checked_graph, "RETURN [x IN [] | x] AS result").result_set == [[[]]]
        assert query(self.checked_graph, "RETURN [x IN range(1, 0) | x] AS result").result_set == [[[]]]

        # The error names the type the way C does (and typeOf() does): Edge and
        # Vectorf32, not Relationship and VecF32.
        query(self.checked_graph, "CREATE (:TypeNameA)-[:TYPE_NAME_R]->(:TypeNameB)", write=True)
        for src, name in [("r", "Edge"), ("vecf32([1.0])", "Vectorf32"), ("n", "Node")]:
            query_exception(self.checked_graph, 
                f"MATCH (n:TypeNameA)-[r:TYPE_NAME_R]->() RETURN [x IN {src} | x]",
                f"Type mismatch: expected List or Null but was {name}")
        res = query(self.checked_graph, "MATCH (n:TypeNameA)-[r:TYPE_NAME_R]->() RETURN typeOf(r), typeOf(vecf32([1.0])), typeOf(n)")
        assert res.result_set == [["Edge", "Vectorf32", "Node"]]
        query(self.checked_graph, "MATCH (n:TypeNameA)-[r:TYPE_NAME_R]->(m) DELETE r, n, m", write=True)
