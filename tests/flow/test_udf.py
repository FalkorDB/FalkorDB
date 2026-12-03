from common import *

GRAPH_ID = "udfs"

def udf_list(db, lib=None, with_code=None):
    libs = []
    res = db.udf_list(lib, with_code)

    for l in res:
        lib_name  = l[1]
        lib_funcs = l[3]

        lib_script = None
        if with_code:
            lib_script = l[5]

        libs.append({'library_name': lib_name, 'functions': lib_funcs, 'library_code': lib_script })

    return libs

class testUDF():
    def __init__(self):
        # Three tests in this class call env.restart_and_reload(), which is
        # backed by DEBUG RELOAD. Redis rejects DEBUG by default; the flag
        # adds --enable-debug-command yes to the spawn.
        self.env, self.db = Env(enableDebugCommand=True)
        self.graph = self.db.select_graph(GRAPH_ID)
        self.conn = self.env.getConnection()


    def _assert_udf_exists(self, lib, funcs, with_code=False, script=None):
        """
        Helper to assert that a UDF library is loaded correctly.

        Args:
            lib (str): The library name to check.
            funcs (list[str]): Expected list of function names.
            with_code (bool): If True, also checks for presence of the code in response.
            script (str|None): Optional script to compare against if with_code is True.
        """

        res = udf_list(self.db, lib, with_code)
        self.env.assertEqual(len(res), 1)

        res = res[0]

        lib_name   = res["library_name"]
        lib_funcs  = res["functions"]
        lib_script = res["library_code"]

        self.env.assertEqual(lib_name, lib)
        self.env.assertEqual(sorted(lib_funcs), sorted(funcs))

        if with_code:
            self.env.assertEqual(lib_script, script.strip())

    def _assert_any_udfs_missing(self):
        """Helper to assert that no UDF libraries are loaded at all."""

        res = udf_list(self.db)
        self.env.assertEqual(len(res), 0)

    def _assert_udf_missing(self, lib):
        """Helper to assert that a UDF library does not exist."""

        res = udf_list(self.db, lib)
        self.env.assertEqual(len(res), 0)

    def tearDown(self):
        self.db.udf_flush()
        self.conn.flushall()

    def test_return_primitives(self):
        """
        test the returning JS primitives back to FalkorDB works as expected
        """

        script ="""
        function ReturnInt       () { return 12;        }
        function ReturnFloat     () { return 3.14;      }
        function ReturnTrue      () { return true;      }
        function ReturnFalse     () { return false;     }
        function ReturnString    () { return 'hello';   }
        function ReturnNull      () { return null;      }
        function ReturnUndefined () { return undefined; }

        falkor.register ('ReturnInt',       ReturnInt);
        falkor.register ('ReturnFloat',     ReturnFloat);
        falkor.register ('ReturnTrue',      ReturnTrue);
        falkor.register ('ReturnString',    ReturnString);
        falkor.register ('ReturnFalse',     ReturnFalse);
        falkor.register ('ReturnNull',      ReturnNull);
        falkor.register ('ReturnUndefined', ReturnUndefined);
        """

        self.db.udf_load("ReturnTypes", script, True)

        # int
        v = self.graph.query("RETURN ReturnTypes.ReturnInt()").result_set[0][0]
        self.env.assertEqual(v, 12)

        # float
        v = self.graph.query("RETURN ReturnTypes.ReturnFloat()").result_set[0][0]
        self.env.assertEqual(v, 3.14)

        # string
        v = self.graph.query("RETURN ReturnTypes.ReturnString()").result_set[0][0]
        self.env.assertEqual(v, "hello")

        # boolean
        v = self.graph.query("RETURN ReturnTypes.ReturnTrue()").result_set[0][0]
        self.env.assertEqual(v, True)

        v = self.graph.query("RETURN ReturnTypes.ReturnFalse()").result_set[0][0]
        self.env.assertEqual(v, False)

        # null
        v = self.graph.query("RETURN ReturnTypes.ReturnNull()").result_set[0][0]
        self.env.assertEqual(v, None)

        # undefined → maps to NULL
        v = self.graph.query("RETURN ReturnTypes.ReturnUndefined()").result_set[0][0]
        self.env.assertEqual(v, None)

    def test_return_collections(self):
        script ="""
        function ReturnArray  () { return [1, null, 'str', [42]]; }
        function ReturnObject () { return {x: 1, y: 'val', z: [true, false]}; }
        function ReturnNested () { return {nested: [1, {k:'v'}, [true, null]]}; }

        falkor.register ('ReturnArray',  ReturnArray);
        falkor.register ('ReturnObject', ReturnObject);
        falkor.register ('ReturnNested', ReturnNested);
        """

        self.db.udf_load("ReturnCollections", script, True)

        # array
        v = self.graph.query("RETURN ReturnCollections.ReturnArray()").result_set[0][0]
        self.env.assertEqual(v, [1, None, "str", [42]])

        # object (map)
        v = self.graph.query("RETURN ReturnCollections.ReturnObject()").result_set[0][0]
        self.env.assertEqual(v, {"x": 1, "y": "val", "z": [True, False]})

        # nested structures
        v = self.graph.query("RETURN ReturnCollections.ReturnNested()").result_set[0][0]
        self.env.assertEqual(v, {"nested": [1, {"k": "v"}, [True, None]]})

    def test_return_specials(self):
        script ="""
        function ReturnBigInt  () { return 1234567890123456789n; }
        function ReturnDate    () { return new Date('2025-08-22T12:34:56Z'); }
        function ReturnRegExp  () { return /abc.*/; }
        function ReturnSymbol  () { return Symbol('s'); }
        function ReturnF32Array() { return new Float32Array([1.1, 2.2, 3.3]); }

        falkor.register ('ReturnBigInt',   ReturnBigInt);
        falkor.register ('ReturnDate',     ReturnDate);
        falkor.register ('ReturnRegExp',   ReturnRegExp);
        falkor.register ('ReturnSymbol',   ReturnSymbol);
        falkor.register ('ReturnF32Array', ReturnF32Array);
        """

        self.db.udf_load("ReturnSpecials", script, True)

        # BigInt → maps to INT64
        v = self.graph.query("RETURN ReturnSpecials.ReturnBigInt()").result_set[0][0]
        self.env.assertEqual(v, 1234567890123456789)

        # Date → maps to DATETIME
        v = self.graph.query("RETURN ReturnSpecials.ReturnDate()").result_set[0][0]
        self.env.assertTrue(v is not None)

        # RegExp → converted to string
        v = self.graph.query("RETURN ReturnSpecials.ReturnRegExp()").result_set[0][0]
        self.env.assertEqual(v, "/abc.*/")

        # Symbol is not supported
        try:
            v = self.graph.query("RETURN ReturnSpecials.ReturnSymbol()").result_set[0][0]
            self.env.assertTrue(False)
        except Exception:
            pass

        # TypedArray (Float32Array) → VECTOR_F32
        #v = self.graph.query("RETURN ReturnF32Array()").result_set[0][0]
        #print(f"v: {v}")
        #self.env.assertTrue(isinstance(v, list))
        #EPS = 1e-5
        #self.env.assertTrue(all(abs(a - b) < EPS for a, b in zip(v, [1.1, 2.2, 3.3])))

    # Test that a simple "Echo" UDF returns all supported FalkorDB types unchanged
    def test_types(self):
        # Register UDF (overwrites if already exists)
        script ="""
        function Echo(x) { return x; }

        falkor.register ('Echo', Echo);
        """

        self.db.udf_load("Echo", script, True)

        q = "RETURN $item, Echo.Echo($item)"

        #-----------------------------------------------------------------------
        # NULL
        #-----------------------------------------------------------------------

        v, echo_v = self.graph.query(q, {'item': None}).result_set[0]
        self.env.assertEqual(v, echo_v)

        #-----------------------------------------------------------------------
        # Scalars
        #-----------------------------------------------------------------------

        scalars = [
            True,        # BOOL
            False,       # BOOL
            123,         # INT64
            -9999999999, # INT64 large negative
            3.14159,     # DOUBLE
            "hello",     # STRING
        ]

        for item in scalars:
            v, echo_v = self.graph.query(q, {'item': item}).result_set[0]
            self.env.assertEqual(v, echo_v)

        #-----------------------------------------------------------------------
        # Collections
        #-----------------------------------------------------------------------

        collections = [
            [],                     # empty ARRAY
            [1, 2, 3],              # ARRAY of ints
            ["a", "b"],             # ARRAY of strings
            {"k1": "v1", "k2": 2},  # MAP
        ]

        for item in collections:
            v, echo_v = self.graph.query(q, {'item': item}).result_set[0]
            self.env.assertEqual(v, echo_v)

        #-----------------------------------------------------------------------
        # Spatial + Vector
        #-----------------------------------------------------------------------

        q = "WITH point({latitude: 25.21, longitude: 31.7}) AS p RETURN p, Echo.Echo(p)"
        result_set = self.graph.query(q).result_set
        p, echo_p = result_set[0]
        self.env.assertEqual(p, echo_p)

        q = "WITH vecf32([2.1, 0.82, 1.3]) AS vec RETURN vec, Echo.Echo(vec)"
        v, echo_v = self.graph.query(q).result_set[0]

        EPSILON = 1e-5
        self.env.assertEqual(len(v), len(echo_v))
        self.env.assertTrue(all(abs(a - b) < EPSILON for a, b in zip(v, echo_v)))

        #-----------------------------------------------------------------------
        # Graph Entities
        #-----------------------------------------------------------------------

        # Build a small graph to extract Node / Edge / Path
        self.graph.query("CREATE (a:Person {name:'Alice'})-[r:KNOWS {since:2020}]-> (b:Person {name:'Bob'})")

        # Node
        q = "MATCH (n:Person {name:'Alice'}) RETURN n, Echo.Echo(n)"
        n, echo_n = self.graph.query(q).result_set[0]
        self.env.assertEqual(n, echo_n)

        # Edge
        q = "MATCH ()-[e:KNOWS]->() RETURN e, Echo.Echo(e)"
        e, echo_e = self.graph.query(q).result_set[0]
        self.env.assertEqual(e, echo_e)

        # Path
        q = "MATCH p=(a:Person {name:'Alice'})-[:KNOWS]->(b:Person {name:'Bob'}) RETURN p, Echo.Echo(p)"
        p, echo_p = self.graph.query(q).result_set[0]
        self.env.assertEqual(p, echo_p)

        #-----------------------------------------------------------------------
        # Temporal Types
        #-----------------------------------------------------------------------

        unsupported_temporal_types = [
            "WITH duration('P2DT3H4M')  AS x RETURN x, Echo.Echo(x)",
            "WITH localtime('13:37:00') AS x RETURN x, Echo.Echo(x)",
        ]

        for q in unsupported_temporal_types:
            try:
                self.graph.query(q)
                assert False, "Expected failure on missing args"
            except ResponseError as e:
                self.env.assertContains("UDF Exception:", str(e))

        temporal_queries = [
            """WITH date('2025-08-22') AS x
               WITH x, Echo.Echo(x) AS echo_x
               RETURN x.year  = echo_x.year  AND
                      x.month = echo_x.month AND
                      x.day   = echo_x.day""",

            """WITH localdatetime('2025-08-22T13:37:00') AS x
               WITH x, Echo.Echo(x) AS echo_x
               RETURN x.year  = echo_x.year  AND
                      x.month = echo_x.month AND
                      x.day   = echo_x.day"""
        ]

        for q in temporal_queries:
            res = self.graph.query(q).result_set[0][0]
            self.env.assertTrue(res)

    # Test that FalkorDB’s JavaScript Node object exposes
    # - `id`: internal node ID
    # - `labels`: array of labels
    # - `attributes`: dictionary of properties
    # and handles conflicts between internal id vs. user property "id".
    def test_node_object(self):
        # Register UDF that exposes node info
        script ="""
        function InspectNode(n) { return { internal_id: n.id,
                                         labels: n.labels,
                                         attributes: n.attributes}; }

        falkor.register ('InspectNode', InspectNode);
        """

        self.db.udf_load("InspectNode", script, True)

        # 1. Node with no labels
        q = "CREATE (n {height:180}) RETURN InspectNode.InspectNode(n)"
        res = self.graph.query(q).result_set[0][0]

        self.env.assertEqual(res['internal_id'], 0)
        self.env.assertEqual(res["labels"], [])
        self.env.assertEqual(res["attributes"], {'height': 180})

        # 2. Node with a single label
        q = "CREATE (n:Person {height:175}) RETURN InspectNode.InspectNode(n)"
        res = self.graph.query(q).result_set[0][0]

        self.env.assertEqual(res['internal_id'], 1)
        self.env.assertEqual(res["labels"], ["Person"])
        self.env.assertEqual(res["attributes"], {'height': 175})

        # 3. Node with multiple labels
        q = "CREATE (n:Person:Employee {height:190}) RETURN InspectNode.InspectNode(n)"
        res = self.graph.query(q).result_set[0][0]

        self.env.assertEqual(res['internal_id'], 2)
        self.env.assertEqual(res["labels"], ["Person", "Employee"])
        self.env.assertEqual(res["attributes"], {'height': 190})

        # 4. Node with conflicting "id" property
        q = "CREATE (n:Test {id:'user_defined_id', height:160}) RETURN InspectNode.InspectNode(n)"
        res = self.graph.query(q).result_set[0][0]

        # User-defined "id" attribute accessible via n.attributes.id
        self.env.assertEqual(res['internal_id'], 3)
        self.env.assertEqual(res["labels"], ["Test"])
        self.env.assertEqual(res["attributes"], {'id': "user_defined_id", 'height': 160})

    # Test node's get neighbors function
    def test_node_get_neighbors(self):
        """
        The node get neighbors function is quite versatile this test
        validates its correctness
        """

        self.graph = self.db.select_graph("neighbors")

        # Helper function for sorting and comparison
        def sort_entities(entities):
            # Sort by ID for stable comparison
            return sorted(entities, key=lambda x: x.id)

        script = """
        function collect_neighbors(n, config) {
            const actualConfig = config || {};
            return n.getNeighbors(actualConfig) ;
        }

        falkor.register('collect_neighbors', collect_neighbors) ;
        """

        self.db.udf_load("Traversal", script, True)

        # create graph
        q = """CREATE (Alice:Person {name: 'Alice', age: 30}),
        (Bob:Person {name: 'Bob', age: 25}),
        (Charlie:Person {name: 'Charlie', age: 40}),
        (David:Person {name: 'David', age: 22}),
        (Eve:Person {name: 'Eve', age: 28}),

        (London:City {name: 'London', country: 'UK'}),
        (Paris:City {name: 'Paris', country: 'France'}),
        (FalkorDB:Company {name: 'FalkorDB', type: 'Tech'}),

        (Alice)-[alice_knows_bob:KNOWS {since: 2018}]->(Bob),
        (Bob)-[bob_knows_alice:KNOWS {since: 2018}]->(Alice),
        (Bob)-[bob_knows_charlie:KNOWS {since: 2020}]->(Charlie),

        (Alice)-[alice_works_falkor:WORKS_AT {role: 'Engineer'}]->(FalkorDB),
        (Alice)-[alice_lives_london:LIVES_IN]->(London),
        (Bob)-[bob_lives_paris:LIVES_IN]->(Paris),

        (Charlie)-[charlie_visited_london:VISITED {year: 2023}]->(London),
        (product:Item {name: 'Graph Product', version: 1}),
        (Alice)-[alice_uses_product:USES]->(product)

        RETURN Alice, Bob, Charlie, David, Eve, London, Paris, FalkorDB, product,
        alice_knows_bob, bob_knows_alice, bob_knows_charlie, alice_works_falkor,
        alice_lives_london, bob_lives_paris, charlie_visited_london, alice_uses_product
        """

        res = self.graph.query(q).result_set[0]
        alice                  = res[0]
        bob                    = res[1]
        charlie                = res[2]
        david                  = res[3]
        eve                    = res[4]
        london                 = res[5]
        paris                  = res[6]
        falkorDB               = res[7]
        product                = res[8]
        alice_knows_bob        = res[9]
        bob_knows_alice        = res[10]
        bob_knows_charlie      = res[11]
        alice_works_falkor     = res[12]
        alice_lives_london     = res[13]
        bob_lives_paris        = res[14]
        charlie_visited_london = res[15]
        alice_uses_product     = res[16]

        # 1. Default Behavior: outgoing, all types, all relations, one hop, return nodes
        # Expected: Bob (KNOWS), FalkorDB (WORKS_AT), London (LIVES_IN), Product (USES)
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a)"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob, falkorDB, london, product]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 2. Filter by `direction: 'incoming'`
        # Expected: Bob (KNOWS)
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'incoming'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 3. Filter by `direction: 'both'`
        # Expected: Bob, FalkorDB, London, Product (outgoing)
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'both'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob, falkorDB, london, product]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 4. Filter by `direction: 'incoming'` (Testing Charlie)
        # Expected: Bob (KNOWS)
        q = "MATCH (c:Person {name: 'Charlie'}) RETURN Traversal.collect_neighbors(c, {direction: 'incoming'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 5. Filter by `types: ['KNOWS', 'VISITED']`
        # Expected: London (VISITED)
        q = "MATCH (c:Person {name: 'Charlie'}) RETURN Traversal.collect_neighbors(c, {types: ['KNOWS', 'VISITED']})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [london]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 6. Filter by `labels: ['City']`
        # Expected: London
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {labels: ['City']})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [london]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 7. Filter by both `types` and `labels` (Alice -> FalkorDB)
        q = """MATCH (a:Person {name: 'Alice'})
               RETURN Traversal.collect_neighbors(a, {types: ['WORKS_AT'], labels: ['Company']})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = [falkorDB]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 8. Filter by `returnType: 'edges'` (Testing relationship object return)
        # Expected: Edges (KNOWS, WORKS_AT, LIVES_IN, USES)
        q = """MATCH (a:Person {name: 'Alice'})
               RETURN Traversal.collect_neighbors(a, {direction: 'outgoing', returnType: 'edges'})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = [alice_knows_bob, alice_works_falkor, alice_lives_london, alice_uses_product]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 9. No Neighbors Test
        q = "MATCH (e:Person {name: 'Eve'}) RETURN Traversal.collect_neighbors(e)"
        actual = self.graph.query(q).result_set[0][0]
        self.env.assertEqual(actual, [])

        # 10. Non-existent relationship-type, collect nodes
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {types: ['NON_EXISTING']})"
        actual = self.graph.query(q).result_set[0][0]
        self.env.assertEqual(actual, [])

        # 11. Non-existent relationship-type, collect edges
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {types: ['NON_EXISTING'], returnType: 'edges'})"
        actual = self.graph.query(q).result_set[0][0]
        self.env.assertEqual(actual, [])

        # 12. Alice outgoing edges
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'outgoing', returnType: 'edges'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [alice_knows_bob, alice_works_falkor, alice_lives_london, alice_uses_product]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 13 Alice incoming edges
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'incoming', returnType: 'edges'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob_knows_alice]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {types: ['KNOWS'], direction: 'incoming', returnType: 'edges'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob_knows_alice]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 14 Alice incoming edges
        # all possible relationship types except 'KNOWS'
        types = ['WORKS_AT', 'LIVES_IN', 'VISITED', 'USES']
        for t in types:
            # make sure to include the 'KNOWS' relationship type
            t = ['KNOWS'] + [t]
            q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'incoming', types: $types, returnType: 'edges'})"
            actual = self.graph.query(q, {'types': t}).result_set[0][0]
            expected = [bob_knows_alice]

            actual   = sort_entities(actual)
            expected = sort_entities(expected)
            #self.env.assertEqual(actual, expected)

        # all possible relationship types except 'KNOWS'
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'incoming', types: $types, returnType: 'edges'})"
        actual = self.graph.query(q, {'types': types}).result_set[0][0]
        expected = []

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        self.env.assertEqual(actual, expected)

        # 15 Alice incoming & outgoing edges
        q = "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'both', returnType: 'edges'})"
        actual = self.graph.query(q).result_set[0][0]
        expected = [bob_knows_alice, alice_knows_bob, alice_works_falkor, alice_lives_london, alice_uses_product]

        actual   = sort_entities(actual)
        expected = sort_entities(expected)
        #self.env.assertEqual(actual, expected)

        # restore original graph
        self.graph = self.db.select_graph(GRAPH_ID)

    # Test node's get neighbors function edge cases
    def test_node_get_neighbors_edge_cases(self):
        """
        Tests edge cases for the getNeighbors function, ensuring the DB
        does not crash and reports an error (exception) upon miss-use.
        """

        self.graph = self.db.select_graph("neighbors_errors")

        script = """
        function collect_neighbors(n, config) {
            // We still provide a default object to test the API's internal validation of fields
            const actualConfig = config || {};
            return n.getNeighbors(actualConfig) ;
        }

        falkor.register('collect_neighbors', collect_neighbors) ;
        """
        self.db.udf_load("Traversal", script, True)

        # MINIMAL graph setup to get an existing node 'Alice'
        q_setup = "CREATE (Alice:Person {name: 'Alice', age: 30}) RETURN Alice"
        res = self.graph.query(q_setup).result_set[0]
        alice = res[0] # Get the Alice node object

        # Define a helper function to check for query failure (expected behavior for miss-use)
        def assert_query_fails(query):
            try:
                self.graph.query(query)
                # Fail if no exception was raised
                print(f"query: {query}")
                self.env.assertFalse(True and "Query should have failed but succeeded")
            except Exception as e:
                # Success: An exception was caught. Check if the error message is relevant.
                # (Note: Specific error message checking depends on your DB implementation)
                self.env.assertContains('Exception', str(e))

        #-----------------------------------------------------------------------
        # Invalid Inputs
        #-----------------------------------------------------------------------

        queries = [
            # 1. Invalid `direction` value (unsupported string)
            "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {direction: 'sideways'})",

            # 2. Invalid `distance` value (negative)
            "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {distance: -2})",

            # 3. Invalid `distance` value (non-numeric string)
            "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {distance: 'two'})",

            # 4. Invalid `labels` type (passing a string instead of an array)
            "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {labels: 'Person'})",

            # 5. Invalid `types` type (passing a number instead of an array)
            "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {types: 123})",

            # 6. Invalid `returnType` value (unsupported string)
            "MATCH (a:Person {name: 'Alice'}) RETURN Traversal.collect_neighbors(a, {returnType: 'properties'})"
        ]

        for q in queries:
            assert_query_fails(q)

        # restore original graph
        self.graph = self.db.select_graph(GRAPH_ID)

    def test_get_node_by_id(self):
        """
        Test the graph.getNodeById(id) JS binding:
        - Verify retrieval of existing nodes.
        - Verify behavior for non-existent IDs.
        - Verify error handling for invalid argument types.
        - Verify behavior in an empty graph.
        """

        # Register UDF
        script_valid = """
            function getNode(id) {
                let node = graph.getNodeById(id);
                return node;
            }
            falkor.register('getNode', getNode);
        """
        self.db.udf_load("test_lib", script_valid, True)

        # 1. Setup: Create a small graph
        # Node ID 0: Alice, Node ID 1: Bob
        self.graph.query("CREATE (:Person {name: 'Alice'}), (:Person {name: 'Bob'})")

        # 2. Happy Path: Retrieve an existing node
        # We expect the C implementation to return a Node object
        res = self.graph.query("RETURN test_lib.getNode(0)").result_set
        node = res[0][0]

        # Expecting a node object
        self.env.assertEqual(type(node), Node)
        self.env.assertEqual(node.properties['name'], "Alice")

        res = self.graph.query("RETURN test_lib.getNode(1)").result_set
        node = res[0][0]

        # Expecting a node object
        self.env.assertEqual(type(node), Node)
        self.env.assertEqual(node.properties['name'], "Bob")

        # 3. Scenario: Node does not exist
        # The C implementation returns JS_NULL
        res = self.graph.query("RETURN test_lib.getNode(999)").result_set
        self.env.assertEqual(res[0][0], None)

        # 4. Scenario: Invalid Invocation (Wrong Type)
        # The C implementation throws a JS_ThrowTypeError
        _types = ['a', 1.2, -3, [], {}]
        for t in _types:
            try:
                self.graph.query("RETURN test_lib.getNode($x)", {'x': t})
                self.env.assertTrue(False)
            except Exception:
                # Expected: invalid invocation
                # Any exception here indicates the test behaved as expected
                pass

        # 5. Scenario: Invalid Invocation (Missing argument)
        # The C implementation throws a JS_ThrowTypeError
        try:
            self.graph.query("RETURN test_lib.getNode()")
            self.env.assertTrue(False)
        except Exception:
            # Expected: invalid invocation
            # Any exception here indicates the test behaved as expected
            pass

        # 6. Scenario: Invalid Invocation (Missing Arguments)
        # The C implementation throws a JS_ThrowTypeError for argc < 1
        script_no_args = """
            function getNoArgs() {
                return graph.getNodeById();
            }
            falkor.register('getNoArgs', getNoArgs);
        """
        self.db.udf_load("test_lib", script_no_args, True)
        try:
            self.graph.query("RETURN test_lib.getNoArgs()")
            self.env.assertTrue(False)
        except Exception:
            # Expected: invalid invocation
            # Any exception here indicates the test behaved as expected
            pass

    def test_iterate_nodes(self):
        """
        Test the graph.iterateNodes(label) JS binding:
        - Verify retrieval of nodes with a specific label.
        - Verify behavior for labels that do not exist in the graph.
        - Verify error handling for invalid argument types (non-strings).
        """

        # Register UDF
        # We use a for...of loop to consume the iterator and return an array of names
        script_valid = """
            function getNamesByLabel(label) {
                let names = [];
                let it = graph.iterateNodes(label);
                for (let node of it) {
                    names.push(node.name);
                }
                return names;
            }
            falkor.register('getNamesByLabel', getNamesByLabel);
        """
        self.db.udf_load("test_lib", script_valid, True)

        # 1. Setup: Create a multi-label graph
        self.graph.query("""
            CREATE (:Person {name: 'Alice'}),
                   (:Person {name: 'Bob'}),
                   (:Animal {name: 'Charlie'})
        """)

        # 2. Happy Path: Retrieve nodes by existing label
        # We expect an array containing 'Alice' and 'Bob'
        res = self.graph.query("RETURN test_lib.getNamesByLabel('Person')").result_set
        names = res[0][0]

        self.env.assertEqual(len(names), 2)
        self.env.assertContains("Bob", names)
        self.env.assertContains("Alice", names)

        # 3. Happy Path: Single result
        res = self.graph.query("RETURN test_lib.getNamesByLabel('Animal')").result_set
        names = res[0][0]
        self.env.assertEqual(names, ["Charlie"])

        # 4. Scenario: Label does not exist
        # The iterator should be empty, resulting in an empty list, not an error
        res = self.graph.query("RETURN test_lib.getNamesByLabel('Alien')").result_set
        self.env.assertEqual(res[0][0], [])

        # 5. Scenario: Invalid Invocation (Wrong Type)
        # The C implementation should throw a TypeError if label is not a string/null
        _invalid_types = [123, 1.2, [], {}]
        for t in _invalid_types:
            try:
                self.graph.query("RETURN test_lib.getNamesByLabel($x)", {'x': t})
            except Exception:
                # Expected: invalid invocation
                # Any exception here indicates the test behaved as expected
                pass

    def test_iterate_edges(self):
        """
        Test the graph.iterateEdges(relType) JS binding:
        - Verify retrieval of edges with a specific relationship type.
        - Verify behavior for relationship types that do not exist in the graph.
        - Verify error handling for invalid argument types (non-strings).
        """
        # Register UDF
        # We use a for...of loop to consume the iterator and collect edge properties
        script_valid = """
            function getEdgesByType(relType) {
                let edges = [];
                let it = graph.iterateEdges(relType);
                for (let edge of it) {
                    edges.push(edge);
                }
                return edges;
            }
            falkor.register('getEdgesByType', getEdgesByType);
        """
        self.db.udf_load("test_lib", script_valid, True)

        # 1. Setup: Create a graph with multiple relationship types
        self.graph.query("""
            CREATE (a:Person {name: 'Alice'}),
                   (b:Person {name: 'Bob'}),
                   (c:Person {name: 'Charlie'}),
                   (d:Person {name: 'Diana'}),
                   (a)-[:KNOWS {since: 2020}]->(b),
                   (b)-[:KNOWS {since: 2021}]->(c),
                   (a)-[:FOLLOWS {since: 2019}]->(d)
        """)

        # 2. Happy Path: Retrieve edges by existing relationship type with multiple results
        # We expect an array containing the 'since' values of all KNOWS edges
        actual = self.graph.query("RETURN test_lib.getEdgesByType('KNOWS')").result_set[0][0]
        expected = self.graph.query("MATCH ()-[e:KNOWS]->() RETURN collect(e)").result_set[0][0]

        self.env.assertEqual(len(actual), len(expected))
        for e in expected:
            self.env.assertContains(e, actual)

        # 3. Happy Path: Single result
        # Only one FOLLOWS edge exists
        actual = self.graph.query("RETURN test_lib.getEdgesByType('FOLLOWS')").result_set[0][0]
        expected = self.graph.query("MATCH ()-[e:FOLLOWS]->() RETURN collect(e)").result_set[0][0]
        self.env.assertEqual(len(actual), len(expected))
        for e in expected:
            self.env.assertContains(e, actual)

        # 4. Scenario: Relationship type does not exist
        # The iterator should be empty, resulting in an empty list, not an error
        res = self.graph.query("RETURN test_lib.getEdgesByType('MARRIED')").result_set
        self.env.assertEqual(res[0][0], [])

        # 5. Scenario: Invalid Invocation (Wrong Type)
        # The C implementation should throw a TypeError if relType is not a string/null
        _invalid_types = [123, 1.2, [], {}]
        for t in _invalid_types:
            try:
                self.graph.query("RETURN test_lib.getEdgesByType($x)", {'x': t})
            except Exception:
                # Expected: invalid invocation
                # Any exception here indicates the test behaved as expected
                pass

        # 6. Scenario: Verify src/dst node IDs are populated on the edge
        # Register a second UDF that inspects edge topology, not just properties
        script_topology = """
            function getEdgeEndpoints(relType) {
                let endpoints = [];
                let it = graph.iterateEdges(relType);
                for (let edge of it) {
                    endpoints.push({src: edge.source, dst: edge.target});
                }
                return endpoints;
            }
            falkor.register('getEdgeEndpoints', getEdgeEndpoints);
        """
        self.db.udf_load("test_lib", script_topology, True)

        actual = self.graph.query("RETURN test_lib.getEdgeEndpoints('FOLLOWS')").result_set[0][0]
        expected = self.graph.query("MATCH (s)-[:FOLLOWS]->(t) RETURN s, t").result_set[0]
        src = expected[0]
        dst = expected[1]

        # Each entry must have both src and dst populated (non-null, non-negative)
        self.env.assertEqual(src, actual[0]['src'])
        self.env.assertEqual(dst, actual[0]['dst'])

    def test_falkor_multi_source_traverse(self):
        """
        Verifies the correctness of the multi-source graph.traverse function,
        ensuring it correctly handles multiple source nodes and returns
        a nested array of results.
        """

        self.graph = self.db.select_graph("multi_traverse")

        # Helper for stable comparison of nested arrays
        def sort_nested_entities(nested_list):
            return [sorted(inner, key=lambda x: x.id) for inner in nested_list]

        script = """
        function batch_traverse(nodes, config) {
            return graph.traverse(nodes, config || {});
        }
        falkor.register('batch_traverse', batch_traverse);
        """
        self.db.udf_load("MultiTraversal", script, True)

        # 1. Setup the Graph (Reusing the Person/City/Company schema)
        q = """CREATE (Alice:Person {name: 'Alice'}),
        (Bob:Person {name: 'Bob'}),
        (Charlie:Person {name: 'Charlie'}),
        (David:Person {name: 'David'}),
        (London:City {name: 'London'}),
        (Paris:City {name: 'Paris'}),
        (FalkorDB:Company {name: 'FalkorDB'}),

        (Alice)-[akb:KNOWS]->(Bob),
        (Bob)-[bka:KNOWS]->(Alice),
        (Bob)-[bkc:KNOWS]->(Charlie),
        (Alice)-[awf:WORKS_AT]->(FalkorDB),
        (Alice)-[all:LIVES_IN]->(London),
        (Bob)-[blp:LIVES_IN]->(Paris),
        (Charlie)-[cvl:VISITED]->(London)

        RETURN Alice, Bob, Charlie, David, London, Paris, FalkorDB,
               akb, bka, bkc, awf, all, blp, cvl
        """

        res = self.graph.query(q).result_set[0]
        alice, bob, charlie, david, london, paris, falkorDB = res[0:7]
        akb, bka, bkc, awf, all_rel, blp, cvl = res[7:14]

        # --- TEST CASES ---

        # 1. Multi-Source Nodes (Alice & Bob) - Default Config
        # Alice out: [Bob, FalkorDB, London]
        # Bob out: [Alice, Charlie, Paris]
        q = "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'}) RETURN MultiTraversal.batch_traverse([a, b])"
        actual = self.graph.query(q).result_set[0][0]
        expected = [[bob, falkorDB, london], [alice, charlie, paris]]

        self.env.assertEqual(sort_nested_entities(actual), sort_nested_entities(expected))

        # 2. Multi-Source Nodes (Bob & Charlie) - Direction: 'incoming'
        # Bob in: [Alice]
        # Charlie in: [Bob]
        q = """MATCH (b:Person {name: 'Bob'}), (c:Person {name: 'Charlie'})
               RETURN MultiTraversal.batch_traverse([b, c], {direction: 'incoming'})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = [[alice], [bob]]

        self.env.assertEqual(sort_nested_entities(actual), sort_nested_entities(expected))

        # 3. Filtering by Labels (Alice & Charlie)
        # Alice -> labels:['City'] -> [London]
        # Charlie -> labels:['City'] -> [London]
        q = """MATCH (a:Person {name: 'Alice'}), (c:Person {name: 'Charlie'})
               RETURN MultiTraversal.batch_traverse([a, c], {labels: ['City']})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = [[london], [london]]

        self.env.assertEqual(sort_nested_entities(actual), sort_nested_entities(expected))

        # 4. Mixed Results: One node with neighbors, one without (Alice & David)
        # Alice out: [Bob, FalkorDB, London]
        # David out: []
        q = """MATCH (a:Person {name: 'Alice'}), (d:Person {name: 'David'})
               RETURN MultiTraversal.batch_traverse([a, d])"""
        actual = self.graph.query(q).result_set[0][0]
        expected = [[bob, falkorDB, london], []]

        self.env.assertEqual(sort_nested_entities(actual), sort_nested_entities(expected))

        # 5. ReturnType: 'edges' (Alice & Bob)
        # Alice out edges: [akb, awf, all]
        # Bob out edges: [bka, bkc, blp]
        q = """MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'})
               RETURN MultiTraversal.batch_traverse([a, b], {returnType: 'edges'})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = [[akb, awf, all_rel], [bka, bkc, blp]]

        self.env.assertEqual(sort_nested_entities(actual), sort_nested_entities(expected))

        # 6. Stress Test: Same node multiple times in the array
        # Ensures the Frontier Matrix row extraction doesn't "exhaust" results for duplicate IDs
        q = "MATCH (a:Person {name: 'Alice'}) RETURN MultiTraversal.batch_traverse([a, a, a])"
        actual = self.graph.query(q).result_set[0][0]
        alice_neighbors = [bob, falkorDB, london]
        expected = [alice_neighbors, alice_neighbors, alice_neighbors]

        self.env.assertEqual(sort_nested_entities(actual), sort_nested_entities(expected))

    # Test that FalkorDB’s JavaScript Edge object exposes:
    # - `id`: internal edge ID
    # - `type`: relationship type string
    # - `source` / `target`: node IDs
    # - `attributes`: dictionary of properties
    # and handles conflict between internal id vs. user property "id".
    def test_edge_object(self):
        # Register UDF that exposes edge info
        script ="""
        function InspectEdge(e) { return {internal_id: e.id,
                                         type: e.type,
                                         source: e.source,
                                         target: e.target,
                                         attributes: e.attributes}; }

        falkor.register ('InspectEdge', InspectEdge);
        """

        self.db.udf_load("InspectEdge", script, True)


        # 1. Simple edge with attributes
        q = """
        CREATE (a:Person {name:'Alice'})-[e:KNOWS {since:2020}]->(b:Person {name:'Bob'})
        RETURN InspectEdge.InspectEdge(e) AS inspect, a AS source, b AS target
        """
        res = self.graph.query(q).result_set[0]
        inspect = res[0]
        source  = res[1]
        target  = res[2]

        # Internal edge ID
        self.env.assertEqual(inspect["internal_id"], 0)

        # Relationship type
        self.env.assertEqual(inspect["type"], "KNOWS")

        # source/target node IDs must be integers
        self.env.assertEqual(inspect["source"], source)
        self.env.assertEqual(inspect["target"], target)

        # attribute check
        self.env.assertEqual(inspect["attributes"]["since"], 2020)

        # 2. Edge with conflicting "id" property
        q = """
        MATCH (a:Person {name:'Alice'}), (b:Person {name:'Bob'})
        CREATE (a)-[e:WORKS_WITH {id:'edge_custom_id', role:'dev'}]->(b)
        RETURN InspectEdge.InspectEdge(e)
        """
        res = self.graph.query(q).result_set[0][0]

        # Internal ID must be numeric
        self.env.assertEqual(res["internal_id"], 1)

        # Relationship type
        self.env.assertEqual(res["type"], "WORKS_WITH")

        # User-defined "id" attribute is accessible via e.attributes.id
        self.env.assertEqual(res["attributes"]["id"], "edge_custom_id")
        self.env.assertEqual(res["attributes"]["role"], "dev")

    def test_deleted_entities_seen_as_runtime_sees_them(self):
        # Regression for #3454: a node deleted earlier in the same query must
        # look the same to a UDF as it does to labels(n) / n.name, both when
        # passed directly and as an edge endpoint (e.source).
        script = """
        function inspect_node(n) { return [n.labels, n.attributes.name]; }
        function inspect_src(e) { return [e.source.labels, e.source.attributes.name]; }
        falkor.register('inspect_node', inspect_node);
        falkor.register('inspect_src', inspect_src);
        """
        self.db.udf_load("deleted", script, True)

        self.graph.query("CREATE (:P {name: 'A'})-[:R]->(:Q {name: 'B'})")

        q = """MATCH (n:P)-[r:R]->()
               DETACH DELETE n
               RETURN labels(n), n.name, deleted.inspect_node(n), deleted.inspect_src(r)"""
        res = self.graph.query(q)
        self.env.assertEqual(res.nodes_deleted, 1)
        self.env.assertEqual(res.result_set, [[['P'], 'A', [['P'], 'A'], [['P'], 'A']]])

    def test_load_invalid_invocations(self):
        """
        Test invalid invocations of GRAPH.UDF LOAD:
        1. Missing arguments (should error).
        2. Invalid trailing option (should error).
        """

        try:
            self.db.execute_command("GRAPH.UDF", "LOAD")
            assert False, "Expected failure on missing args"
        except ResponseError as e:
            self.env.assertContains("wrong number of arguments", str(e).lower())

        try:
            self.db.execute_command("GRAPH.UDF", "LOAD", "lib", "script", "INVALID")
            assert False, "Expected failure on invalid option"
        except ResponseError as e:
            self.env.assertContains("unknown option given", str(e).lower())

    def test_load_empty_lib_name_or_script(self):
        """
        GRAPH.UDF LOAD rejects an empty library name and an empty script,
        with or without REPLACE, and registers nothing.
        """

        script = "falkor.register('f', function() { return 1; });"
        cases = [
            (["", script], "empty lib name"),
            (["REPLACE", "", script], "empty lib name"),
            (["", ""], "empty lib name"),
            (["lib", ""], "empty script"),
            (["REPLACE", "lib", ""], "empty script"),
            (["x" * 513, ""], "empty script"),
        ]
        for args, msg in cases:
            try:
                self.db.execute_command("GRAPH.UDF", "LOAD", *args)
                self.env.assertTrue(False, message=f"LOAD {args} should fail")
            except ResponseError as e:
                self.env.assertContains(msg, str(e))

        self._assert_any_udfs_missing()

    def test_load_udf_lib(self):
        """
        Test successful loading of a UDF library:
        - Loads a script with two functions (Foo, Bar).
        - Verifies presence via GRAPH.UDF LIST.
        - Executes the functions and validates results.
        """

        script = """
        function Foo() { return 123; }
        function Bar(x) { return x + 1; }
        falkor.register("Foo", Foo);
        falkor.register("Bar", Bar);
        """

        res = self.db.udf_load("mylib", script)
        self.env.assertEqual(res, "OK")

        self._assert_udf_exists("mylib", ["Foo", "Bar"])

        v = self.graph.query("RETURN mylib.Foo()").result_set[0][0]
        self.env.assertEqual(v, 123)

        v = self.graph.query("RETURN mylib.Bar(41)").result_set[0][0]
        self.env.assertEqual(v, 42)

    def test_replace_library(self):
        """
        Test library replacement with REPLACE flag:
        - Load library 'replace_lib' with one version of function X.
        - Replace it with a new version of the same function.
        - Validate the updated function behavior.
        """

        script1 = """
        function X() { return "one"; }
        falkor.register("X", X);
        """

        script2 = """
        function X() { return "two"; }
        falkor.register("X", X);
        """

        self.db.udf_load("replace_lib", script1)
        v = self.graph.query("RETURN replace_lib.X()").result_set[0][0]
        self.env.assertEqual(v, "one")

        self.db.udf_load("replace_lib", script2, True)
        v = self.graph.query("RETURN replace_lib.X()").result_set[0][0]
        self.env.assertEqual(v, "two")

    def test_conflict_on_existing_lib(self):
        """
        Test conflict handling:
        - Load a library normally.
        - Attempt to load the same library again without REPLACE.
        - Expect a conflict error indicating the library already exists.
        """

        script = """
        function Y() { return 1; }
        falkor.register("Y", Y);
        """
        self.db.udf_load("conflict_lib", script)

        try:
            self.db.udf_load("conflict_lib", script, False)
            assert False, "Expected conflict error"
        except ResponseError as e:
            self.env.assertContains("already registered", str(e).lower())

        y = self.graph.query("RETURN conflict_lib.Y()").result_set[0][0]
        self.env.assertEqual(y, 1)

    def test_load_large_script(self):
        """
        Test loading a large JS script without registrating any UDF
        validate its registration by a follow up lib which calls one of the
        previously loaded functions
        """

        template_function = "function {name}() {{ return {result}; }}"

        # Collect all function definitions efficiently in a list
        functions = [
            template_function.format(name=f"func_{i}", result=i)
            for i in range(20000)
        ]

        # Join them once into a single script
        script = "\n".join(functions)

        res = self.db.udf_load("large_lib", script)
        self.env.assertEqual(res, "OK")

        # register a second library which uses the previous one
        script = "falkor.register('proxy_func_515', function() { return func_515();})"
        res = self.db.udf_load("proxy_lib", script)
        self.env.assertEqual(res, "OK")

        # try calling one of large_lib functions
        res = self.graph.query("RETURN proxy_lib.proxy_func_515()").result_set[0][0]
        self.env.assertEqual(res, 515)

    def test_invalid_js_script(self):
        """
        Test invalid JavaScript script:
        - Try loading a malformed script.
        - Expect a parsing/execution error from the engine.
        """

        bad_script = "function Bad() { return ;"
        try:
            self.db.udf_load("badlib", bad_script)
            assert False, "Expected JS parse error"
        except ResponseError as e:
            self.env.assertContains("SyntaxError:", str(e))

    def test_persistence_and_replication(self):
        """
        Test persistence and replication:
        - Load a UDF library.
        - Restart the server (simulate persistency check).
        - Ensure the UDF is still available and functional.
        """

        script = """
        function Persist() { return "I persist"; }
        falkor.register("Persist", Persist);
        """

        self.db.udf_load("persist_lib", script)

        # restart server (test harness utility)
        self.env.restart_and_reload()

        self._assert_udf_exists("persist_lib", ["Persist"])
        v = self.graph.query("RETURN persist_lib.Persist()").result_set[0][0]
        self.env.assertEqual(v, "I persist")

    def test_delete_invalid_invocations(self):
        """
        Test invalid invocations of GRAPH.UDF DELETE:
        - Missing arguments (should error).
        - Extra arguments (should error).
        """

        try:
            self.db.execute_command("GRAPH.UDF", "DELETE")
            assert False, "Expected failure on missing args"
        except ResponseError as e:
            self.env.assertContains("wrong number of arguments", str(e).lower())

        try:
            self.db.execute_command("GRAPH.UDF", "DELETE", "lib", "extra")
            assert False, "Expected failure on extra args"
        except ResponseError as e:
            self.env.assertContains("wrong number of arguments", str(e).lower())

    def test_delete_existing_library(self):
        """
        Test deletion of an existing library:
        - Load a library with a UDF.
        - Verify it exists and works.
        - Delete it using GRAPH.UDF DELETE.
        - Verify it no longer exists and calling its function fails.
        """

        script = """
        function DelTest() { return "bye"; }
        falkor.register("DelTest", DelTest);
        """
        self.db.udf_load("del_lib", script)
        self._assert_udf_exists("del_lib", ["DelTest"])

        v = self.graph.query("RETURN del_lib.DelTest()").result_set[0][0]
        self.env.assertEqual(v, "bye")

        # delete the library
        res = self.db.udf_delete("del_lib")
        self.env.assertTrue(res)

        # verify it's gone
        self._assert_udf_missing("del_lib")

        # function should now error
        try:
            self.graph.query("RETURN del_lib.DelTest()")
            assert False, "Expected failure calling deleted function"
        except ResponseError as e:
            self.env.assertContains("unknown function 'del_lib.deltest'", str(e).lower())

    def test_delete_nonexistent_library(self):
        """
        Test deletion of a non-existing library:
        - Attempt to delete a library that was never loaded.
        - Expect an error indicating the library does not exist.
        """

        try:
            self.db.udf_delete("no_such_lib")
            assert False, "Expected error deleting nonexistent library"
        except ResponseError as e:
            self.env.assertContains("does not exist", str(e).lower())

    def test_multiple_libraries_deletion(self):
        """
        Test deletion when multiple libraries exist:
        - Load two libraries (lib1, lib2).
        - Delete only one of them.
        - Verify the other one remains intact and functional.
        """

        script1 = "function F1() { return 'f1'; } falkor.register('F1', F1);"
        script2 = "function F2() { return 'f2'; } falkor.register('F2', F2);"

        self.db.udf_load("lib1", script1)
        self.db.udf_load("lib2", script2)

        # delete lib1
        self.db.udf_delete("lib1")
        self._assert_udf_missing("lib1")
        self._assert_udf_exists("lib2", ["F2"])

        # verify lib2 still works
        v = self.graph.query("RETURN lib2.F2()").result_set[0][0]
        self.env.assertEqual(v, "f2")

    def test_persistence_delete(self):
        """
        Test persistence of deletion:
        - Load a library.
        - Delete it.
        - Restart the server.
        - Verify the library does not reappear.
        """

        script = """function PersistDel() { return 99; }
                    falkor.register('PersistDel', PersistDel);"""

        self.db.udf_load("persist_del_lib", script)
        self._assert_udf_exists("persist_del_lib", ["PersistDel"])

        # save DB
        self.conn.save()

        # delete library
        self.db.udf_delete("persist_del_lib")
        self._assert_udf_missing("persist_del_lib")

        # restart server
        self.env.restart_and_reload()

        # confirm library did not come back
        self._assert_udf_missing("persist_del_lib")

        # confirm removed function isn't callable
        try:
            self.graph.query ("RETURN persist_del_lib.PersistDel()")
            assert False, f"Expected failure calling deleted function {f}"
        except ResponseError as e:
            self.env.assertContains("unknown function", str(e).lower())

    def test_delete_library_with_multiple_functions(self):
        """
        Test deleting a library with multiple functions:
        - Load a library with two functions.
        - Delete the library.
        - Verify all functions are removed together.
        """

        script = """
        function F3() { return 3; }
        function F4() { return 4; }
        falkor.register("F3", F3);
        falkor.register("F4", F4);
        """

        self.db.udf_load("multi_func_lib", script)
        self._assert_udf_exists("multi_func_lib", ["F3", "F4"])

        # delete library
        self.db.udf_delete("multi_func_lib")
        self._assert_udf_missing("multi_func_lib")

        # calling functions should fail
        for f in ["F3", "F4"]:
            try:
                self.graph.query(f"RETURN multi_func_lib.{f}()")
                assert False, f"Expected failure calling deleted function {f}"
            except ResponseError as e:
                self.env.assertContains("unknown function", str(e).lower())

    def test_flush_invalid_invocations(self):
        """
        Test invalid invocations of GRAPH.UDF FLUSH:
        - Extra arguments (should error).
        """

        try:
            self.db.execute_command("GRAPH.UDF", "FLUSH", "extra")
            assert False, "Expected failure on extra args"
        except ResponseError as e:
            self.env.assertContains("wrong number of arguments", str(e).lower())

    def test_flush_removes_all_libraries(self):
        """
        Test basic functionality of GRAPH.UDF FLUSH:
        - Load multiple libraries.
        - Verify they exist.
        - Flush all libraries.
        - Verify no libraries remain and functions are unavailable.
        """

        script1 = "function A() { return 'a'; } falkor.register('A', A);"
        script2 = "function B() { return 'b'; } falkor.register('B', B);"

        self.db.udf_load("lib1", script1)
        self.db.udf_load("lib2", script2)

        # sanity check they exist
        res = udf_list(self.db)
        libs = [r["library_name"] for r in res]
        self.env.assertContains("lib1", libs)
        self.env.assertContains("lib2", libs)

        # flush all UDFs
        res = self.db.udf_flush()
        self.env.assertEqual(res, "OK")

        # verify empty registry
        self._assert_any_udfs_missing()

        # functions should now fail
        for f in ["lib1.A", "lib2.B"]:
            try:
                self.graph.query(f"RETURN {f}()")
                assert False, f"Expected failure calling flushed function {f}"
            except ResponseError as e:
                self.env.assertContains("unknown function", str(e).lower())

    def test_flush_on_empty_registry(self):
        """
        Test flushing when no libraries:
        - Ensure FLUSH is safe and succeeds even when registry is already empty.
        """

        # make sure registry is empty
        self.db.udf_flush()
        self._assert_any_udfs_missing()

        # flush again should still succeed
        res = self.db.udf_flush()
        self.env.assertEqual(res, "OK")

    def test_persistence_of_flush(self):
        """
        Test persistence of flush:
        - Load a library.
        - Flush all libraries.
        - Restart the server.
        - Ensure no libraries are restored after restart.
        """

        script = "function PersistFlush() { return 'stay?'; } falkor.register('PersistFlush', PersistFlush);"
        self.db.udf_load("flush_lib", script)

        # save
        self.conn.save()

        # flush all
        self.db.udf_flush()
        self._assert_any_udfs_missing()

        # restart server (test infra helper)
        self.env.restart_and_reload()

        # still no libraries
        self._assert_any_udfs_missing()

    def test_list_invalid_invocations(self):
        """
        GRAPH.UDF LIST should not accept extra arguments.
        """

        try:
            self.db.execute_command("GRAPH.UDF", "LIST", "lib", "extra")
            assert False, "Expected LIST with extra args to fail"
        except ResponseError as e:
            self.env.assertContains("unknown option given", str(e).lower())

    def test_list_empty_registry(self):
        """
        When no UDF libraries are loaded, LIST should return an empty result.
        """

        self.db.udf_flush()  # ensure clean state
        res = self.db.udf_list()
        self.env.assertEqual(len(res), 0)

    def test_falkor_log(self):
        # setup the schema
        self.graph.query("CREATE (:Person {name:'Link'})-[:EQUIPS {slot:'hand'}]->(:Item {type:'Sword'})")

        # load logger UDF
        script = """
        function log(obj) {
            falkor.log(obj);
            return true;
        }
        falkor.register('log', log);
        """
        self.db.udf_load("logger", script, True)

        # define the test cases
        test_cases = [
            # primitives
            "RETURN logger.log(100)",
            "RETURN logger.log(3.14)",
            "RETURN logger.log('FalkorDB')",
            "RETURN logger.log(true)",
            "RETURN logger.log(null)",

            # graph entities
            "MATCH (n:Person) RETURN logger.log(n)",
            "MATCH ()-[e:EQUIPS]->() RETURN logger.log(e)",
            "MATCH p=()-[]->() RETURN logger.log(p)",

            # collections
            "RETURN logger.log([1, 2, 3])",
            "RETURN logger.log({key: 'value', nested: {a: 1}})"
        ]

        for query in test_cases:
            res = self.graph.query(query)

        # TODO: not sure how to get server's STDOUT

    def test_heap_size_constraint(self):
        """
        Test that JS_HEAP_SIZE configuration limits memory allocation.
        We attempt to allocate a large array that exceeds the configured limit.
        """

        script = """
        function ExploitHeap() {
            let storage = [];
            // Attempt to allocate a large amount of data
            for(let i = 0; i < 1000000; i++) {
                storage.push("Some large-ish string to consume memory")
            }
            return storage.length;
        }
        falkor.register('ExploitHeap', ExploitHeap);
        """

        # We assume the environment is configured with a restricted JS_HEAP_SIZE
        # If the UDF engine is working correctly, this should throw an out-of-memory exception.
        self.db.udf_load("HeapTest", script, True)

        # update the heap size to 1MB
        response = self.db.config_set("JS_HEAP_SIZE", 1 * 1024 * 1024)
        self.env.assertEqual(response, "OK")

        try:
            # This query should fail because the JS environment runs out of heap space
            self.graph.query("RETURN HeapTest.ExploitHeap()")
            self.env.assertTrue(False, "Query should have failed due to JS_HEAP_SIZE constraint")
        except Exception as e:
            self.env.assertContains("out of memory", str(e).lower())

        # Update JS heap size to 2GB and retry
        response = self.db.config_set("JS_HEAP_SIZE", 2 * 1024 * 1024 * 1024)
        self.env.assertEqual(response, "OK")

        try:
            # This query should succeed because the JS environment runs with a large heap space
            response = self.graph.query("RETURN HeapTest.ExploitHeap()").result_set[0][0]
            self.env.assertEqual(response, 1000000)
        except Exception as e:
            self.env.assertTrue(False, "Query should have succeeded")

    def test_udf_timeout(self):
        """
        Test that UDF timeout is enforced
        """

        # Update timeout to 1 second
        response = self.db.config_set("TIMEOUT_DEFAULT", 1000)
        self.env.assertEqual(response, "OK")

        # Register a UDF with an infinite loop
        script = """
        function LongRunningUDF() {
            let start = Date.now();
            // Loop for much longer than the 1s timeout
            // Or simply an infinite loop
            while(true) {
                // Busy wait
            }
            return true;
        }
        falkor.register('LongRunningUDF', LongRunningUDF);
        """
        self.db.udf_load("TimeoutTest", script, True)

        # Execute and assert that it times out
        try:
            # We use a query that calls the blocking UDF
            self.graph.query("RETURN TimeoutTest.LongRunningUDF()")
            self.env.assertTrue(False, "Query should have been terminated due to timeout")
        except Exception as e:
            # FalkorDB typically returns a 'Query timed out' error
            # We check for the presence of 'timeout' in the error message
            self.env.assertContains("UDF Exception", str(e))

        # Reset timeout to a higher value for subsequent tests
        self.db.config_set("TIMEOUT_DEFAULT", 0)

class test_udf_javascript():
    def __init__(self):
        self.env, self.db = Env()
        self.graph = self.db.select_graph(GRAPH_ID)
        self.conn = self.env.getConnection()

    def tearDown(self):
        self.db.udf_flush()
        self.conn.flushall()

    def test_register_existing_udf(self):
        """
        Registering the same UDF name twice within the same library should fail.
        """

        script = """
        function f() { return 1; }
        falkor.register('f', f);
        falkor.register('f', f);
        """

        try:
            self.db.udf_load("dup", script)
            assert False, "Expected duplicate registration to fail"
        except ResponseError as e:
            self.env.assertContains("Failed to register UDF library", str(e))

        #-----------------------------------------------------------------------

        script = """
        function f() { return 1; }
        falkor.register('f', f);
        """
        self.db.udf_load("lib1", script)

        # redeclare same function name under a different lib
        script2 = """
        function f() { return 2; }
        falkor.register('f', f);
        """
        self.db.udf_load("lib1_dup", script2)

        # call both libs
        result = self.graph.query("RETURN lib1.f() + lib1_dup.f()").result_set[0][0]
        self.env.assertEqual(result, 3)

    def test_call_non_existing_function(self):
        """
        Calling a non-existent UDF should raise an error.
        """

        self.db.udf_flush()
        try:
            self.graph.query("RETURN lib.DoesNotExist()")
            assert False, "Expected error when calling unknown UDF"
        except ResponseError as e:
            self.env.assertContains("unknown function 'lib.doesnotexist'", str(e).lower())

    def test_redeclaration_non_exposed_function(self):
        """
        Redeclaring a plain JS function that is NOT registered should be fine,
        since it's internal to the library.
        """

        script = """
        function helper() { return 1; }
        function helper() { return 2; }  // redeclaration
        function exposed() { return helper(); }
        falkor.register('exposed', exposed);
        """

        self.db.udf_load("lib_redecl", script)
        v = self.graph.query("RETURN lib_redecl.exposed()").result_set[0][0]
        self.env.assertEqual(v, 2)

        #-----------------------------------------------------------------------

        # overwrite helper once again, see that the latest version takes precedence
        script = """
        function helper() { return 3; }
        """

        self.db.udf_load("lib_redecl_new", script)
        v = self.graph.query("RETURN lib_redecl.exposed()").result_set[0][0]
        self.env.assertEqual(v, 3)

    def test_cross_library_calls(self):
        """
        Verify cross-library visibility:
        - Functions in other libraries are accessible to one another
        """

        script1 = """
        function base() { return 100; }
        falkor.register('base', base);
        """
        self.db.udf_load("lib_base", script1)

        script2 = """
        function wrapper() {
            return base();
        }
        falkor.register('wrapper', wrapper);
        """

        self.db.udf_load("lib_wrapper", script2, replace=True)
        res = self.graph.query("RETURN lib_wrapper.wrapper()").result_set[0][0]
        self.env.assertEqual(res, 100)

    def test_invalid_function_access(self):
        """
        Attempting to access built-in globals like console.log should fail
        (sandbox enforcement).
        """

        script = """
        function bad() { console.log('oops'); }
        falkor.register('bad', bad);
        """

        self.db.udf_load("lib_invalid", script)
        try:
            res = self.graph.query("RETURN lib_invalid.bad()").result_set
            assert False, "Expected error when calling unknown UDF"
        except ResponseError as e:
            self.env.assertContains("udf exception: 'console' is not defined", str(e).lower())

    def test_global_variable_usage(self):
        """
        Globals inside a library should persist across calls within the same lib.
        """

        script = """
        var counter = 0;
        function inc() { counter += 1; return counter; }
        falkor.register('inc', inc);
        """
        self.db.udf_load("lib_globals", script)

        v1 = self.graph.query("RETURN lib_globals.inc()").result_set[0][0]
        v2 = self.graph.query("RETURN lib_globals.inc()").result_set[0][0]
        self.env.assertEqual(v1, 1)
        self.env.assertGreaterEqual(v2, 1) # depending on the executing thread and it's js context

    def test_register_anonymous_function(self):
        """
        Registering an anonymous function should work normally.
        """

        script = """
        falkor.register('anon', function(x) { return x * 2; });
        """
        self.db.udf_load("lib_anon", script)

        v = self.graph.query("RETURN lib_anon.anon(5)").result_set[0][0]
        self.env.assertEqual(v, 10)

    def test_exception_propagation(self):
        """
        Exceptions in UDFs should propagate as Cypher errors.
        """

        script = """
        function fail() { throw new Error('boom'); }
        falkor.register('fail', fail);
        """
        self.db.udf_load("lib_fail", script)

        try:
            self.graph.query("RETURN lib_fail.fail()")
            assert False, "Expected JS exception to propagate"
        except ResponseError as e:
            self.env.assertContains("boom", str(e).lower())

    def test_argument_handling(self):
        """
        Validate argument passing:
        - Too few arguments should yield undefined for missing ones.
        - Too many arguments should be ignored.
        """

        script = """
        function f(x, y) { return [x, y]; }
        falkor.register('f', f);
        """
        self.db.udf_load("lib_args", script)

        v1 = self.graph.query("RETURN lib_args.f(1)").result_set[0][0]
        self.env.assertEqual(v1, [1, None])

        v2 = self.graph.query("RETURN lib_args.f(1, 2, 3)").result_set[0][0]
        self.env.assertEqual(v2, [1, 2])

    def test_graph_global_at_load(self):
        """
        A library may reference the `graph` global at top level: LOAD
        validates it in a context that defines `graph`, as the runtime does.
        """

        self.db.udf_load("gg", "var G = graph; falkor.register('f', function() { return typeof G.traverse; });")
        self.env.assertEqual(self.graph.query("RETURN gg.f()").result_set, [['function']])

    def test_roundtrip_fidelity(self):
        """
        Values that C passes through an identity UDF unchanged: -0.0 stays a
        float, a map with a `constructor` key stays a map, and a vecf32
        holding inf survives.
        """

        script = """
        function id(x) { return x; }
        function nz() { return -0; }
        falkor.register('id', id);
        falkor.register('nz', nz);
        """
        self.db.udf_load("rt", script)

        res = self.graph.query("RETURN rt.id(-0.0), 1 / rt.id(-0.0), 1 / rt.nz()").result_set
        self.env.assertEqual(res, [[-0.0, float('-inf'), float('-inf')]])

        for m in ["{constructor: {name: 'Date'}}", "{constructor: {name: 'RegExp'}}"]:
            res = self.graph.query(f"RETURN rt.id({m}) = {m}").result_set
            self.env.assertEqual(res, [[True]])

        res = self.graph.query("RETURN rt.id(vecf32([1e39, 1.5])) = vecf32([1e39, 1.5])").result_set
        self.env.assertEqual(res, [[True]])

        # real Date and RegExp objects still convert
        res = self.graph.query("""RETURN rt.id(localdatetime('2020-01-02T03:04:05'))
                                         = localdatetime('2020-01-02T03:04:05'),
                                         rt.id(date('2020-01-02')) = date('2020-01-02')""").result_set
        self.env.assertEqual(res, [[True, True]])

    def test_qualified_name_collisions(self):
        """
        As in C, two libraries may not claim the same qualified name (compared
        ignoring case), and calls are case-sensitive.
        """

        self.db.udf_load("Coll", "falkor.register('f', function() { return 1; });")
        self.db.udf_load("a", "falkor.register('b.c', function() { return 1; });")

        # `coll.f` collides with `Coll.f`
        try:
            self.db.udf_load("coll", "falkor.register('f', function() { return 2; });")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("'coll.f' already registered", str(e))
        self.env.assertEqual(self.graph.query("RETURN Coll.f()").result_set, [[1]])

        # library `a.b` registering `c` collides with `a`'s `b.c`
        try:
            self.db.udf_load("a.b", "falkor.register('c', function() { return 2; });")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("function 'a.b.c' already registered", str(e))
        self.env.assertEqual(self.graph.query("RETURN a.b.c()").result_set, [[1]])

        # replacing a library with its own names is fine
        self.db.udf_load("Coll", "falkor.register('f', function() { return 3; });", replace=True)
        self.env.assertEqual(self.graph.query("RETURN Coll.f()").result_set, [[3]])

        # function names are case-sensitive
        self.db.udf_load("cased", """falkor.register('f', function() { return 1; });
                                     falkor.register('F', function() { return 2; });""")
        res = self.graph.query("RETURN cased.f(), cased.F()").result_set
        self.env.assertEqual(res, [[1, 2]])
        try:
            self.graph.query("RETURN CASED.f()")
            self.env.assertTrue(False)
        except ResponseError as e:
            self.env.assertContains("Unknown function", str(e))

    def test_get_neighbors_self_loop_once(self):
        """
        getNeighbors({returnType: 'edges'}) and graph.traverse report a
        self-loop once, in every direction.
        """

        script = """
        falkor.register('e', function(x, d) {
            return x.getNeighbors({direction: d, returnType: 'edges'}).map(function(y) { return y.id; });
        });
        falkor.register('t', function(x, d) {
            return graph.traverse([x], {direction: d, returnType: 'edges'})[0].map(function(y) { return y.id; });
        });
        """
        self.db.udf_load("loop", script)
        self.graph.query("""CREATE (a:A {id:0})-[:R {k:'ab'}]->(b:A {id:1})-[:R {k:'bc'}]->(c:A {id:2}),
                                   (a)-[:R {k:'aa'}]->(a), (c)-[:S {k:'ca'}]->(a), (a)-[:R {k:'ab2'}]->(b)""")
        rid = dict(self.graph.query("MATCH ()-[r]->() RETURN r.k, ID(r)").result_set)

        expected = {'outgoing': ['ab', 'aa', 'ab2'], 'incoming': ['aa', 'ca'], 'both': ['ab', 'aa', 'ca', 'ab2']}
        for d, keys in expected.items():
            ids = sorted(rid[k] for k in keys)
            res = self.graph.query(f"MATCH (n {{id: 0}}) RETURN loop.e(n, '{d}'), loop.t(n, '{d}')").result_set
            self.env.assertEqual(sorted(res[0][0]), ids)
            self.env.assertEqual(sorted(res[0][1]), ids)

    def test_deeply_nested_result_is_an_error(self):
        """
        A UDF result nested past the conversion's depth limit is a query
        error, not a stack overflow, and the server keeps answering.
        """

        script = """
        function deep(n) { let a = null; for (let i = 0; i < n; i++) a = [a]; return a; }
        function deepObj(n) { let o = null; for (let i = 0; i < n; i++) o = {k: o}; return o; }
        function cyclic() { const a = []; a.push(a); return a; }
        falkor.register('deep', deep);
        falkor.register('deepObj', deepObj);
        falkor.register('cyclic', cyclic);
        """
        self.db.udf_load("nest", script)

        for q in ["RETURN nest.deep(300000)", "RETURN nest.deepObj(300000)",
                  "RETURN nest.deep(1025)", "RETURN nest.cyclic()"]:
            try:
                self.graph.query(q)
                assert False, f"expected an error for {q}"
            except ResponseError as e:
                self.env.assertContains("nesting exceeds the maximum depth", str(e))
            self.env.assertTrue(self.db.connection.ping())

        # At the limit, and in ordinary use, nested results still convert.
        res = self.graph.query("RETURN size(nest.deep(1024)), nest.deep(2)").result_set
        self.env.assertEqual(res, [[1, [[None]]]])

    def test_returning_undefined(self):
        """
        UDFs returning `undefined` should map to Cypher NULL.
        """

        script = """
        function undef() { return undefined; }
        falkor.register('undef', undef);
        """
        self.db.udf_load("lib_undef", script)

        v = self.graph.query("RETURN lib_undef.undef()").result_set[0][0]
        self.env.assertEqual(v, None)


    def test_traverse_self_loop_reports_start_node(self):
        """
        graph.traverse([a]) reports a when a is its own neighbour (self-loop).
        """

        script = """
        falkor.register('t', function(n, d) {
            return graph.traverse([n], {direction: d})[0].map(function(x) { return x.id; });
        });
        """
        self.db.udf_load("lib_tsl", script)
        self.graph.query("CREATE (a {id:0})-[:R]->(a), (a)-[:R]->(:B {id:1})")

        for d in ['outgoing', 'incoming', 'both']:
            res = self.graph.query(f"MATCH (a {{id:0}}) RETURN lib_tsl.t(a, '{d}')").result_set
            expected = [0] if d == 'incoming' else [0, 1]
            self.env.assertEqual(sorted(res[0][0]), expected)

    def test_traverse_node_list_at_depth_two(self):
        """
        The start node is never reported by walking back to it: only a
        self-loop (a depth-1 neighbour, as in C) reports it, once. Past depth 1
        this is our own design (C ignores `distance` and has no maxDepth).
        """

        script = """
        falkor.register('td', function(n, d) {
            return graph.traverse([n], {direction: d, maxDepth: 2})[0].map(function(x) { return x.attributes.id; });
        });
        """
        self.db.udf_load("lib_td", script)

        # single edge 0->1: walking out and back over it must not report 0
        self.graph.query("CREATE (:S {id:0})-[:R]->(:S {id:1})")
        # cycle 0->1->0 (disjoint from the above)
        self.graph.query("CREATE (a:C {id:10})-[:R]->(b:C {id:11})-[:R]->(a)")
        # self-loop plus an edge out: the start is reported once, at depth 1
        self.graph.query("CREATE (a:L {id:20})-[:R]->(a), (a)-[:R]->(:L {id:21})")

        cases = {
            'S': {'outgoing': [1], 'incoming': [], 'both': [1]},
            'C': {'outgoing': [11], 'incoming': [11], 'both': [11]},
            'L': {'outgoing': [20, 21], 'incoming': [20], 'both': [20, 21]},
        }
        start = {'S': 0, 'C': 10, 'L': 20}
        for lbl, per_dir in cases.items():
            for d, expected in per_dir.items():
                res = self.graph.query(
                    f"MATCH (a:{lbl} {{id:{start[lbl]}}}) RETURN lib_td.td(a, '{d}')").result_set
                self.env.assertEqual(sorted(res[0][0]), expected, message=f"{lbl} {d}: {res}")

    def test_traverse_edges_not_reemitted_when_cycle_returns_to_start(self):
        """
        Re-admitting the start node to the frontier must not make
        returnType 'edges' emit an edge twice (self-loop, a->b->a cycle).
        """

        script = """
        falkor.register('te', function(n, d) {
            return graph.traverse([n], {direction: d, returnType: 'edges', maxDepth: 3})[0].map(function(e) { return e.id; });
        });
        """
        self.db.udf_load("lib_tre", script)
        self.graph.query("CREATE (a {id:7})-[:R]->(a), (a)-[:R]->(b:B), (b)-[:R]->(a)")
        edge_count = self.graph.query("MATCH (a {id:7})-[r]->() RETURN count(r)").result_set[0][0]
        self.env.assertEqual(edge_count, 2)

        for d in ['outgoing', 'incoming', 'both']:
            res = self.graph.query(f"MATCH (a {{id:7}}) RETURN lib_tre.te(a, '{d}')").result_set[0][0]
            self.env.assertEqual(len(res), len(set(res)), message=f"{d}: {res}")
            self.env.assertEqual(len(res), 3, message=f"{d}: {res}")

    def test_forged_entity_by_prototype_tricks(self):
        """
        An object that shares a real entity's prototype or constructor is still
        not that entity: only the instances the engine made are references to
        graph entities.
        """

        script = """
        function viaCreate(n) { return Object.create(Object.getPrototypeOf(n)); }
        function viaSetProto(n) {
            return Object.setPrototypeOf({id: 1000}, Object.getPrototypeOf(n));
        }
        function viaNew(n) { return new n.constructor(); }
        function viaConstruct(n) { return Reflect.construct(n.constructor, []); }
        function viaAssign(n) { return Object.assign(Object.create(n), {id: 1000}); }
        falkor.register('viaCreate', viaCreate);
        falkor.register('viaSetProto', viaSetProto);
        falkor.register('viaNew', viaNew);
        falkor.register('viaConstruct', viaConstruct);
        falkor.register('viaAssign', viaAssign);
        """
        self.db.udf_load("protoforge", script)
        self.graph.query("CREATE (:A {id:0})-[:R]->(:A {id:1})")

        for f in ["viaCreate", "viaSetProto", "viaNew", "viaConstruct", "viaAssign"]:
            for q in [f"MATCH (a {{id:0}}) WITH protoforge.{f}(a) AS n "
                      "MATCH (b {id:1}) CREATE (b)-[:R]->(n)",
                      f"MATCH (a {{id:0}}) RETURN startNode(protoforge.{f}(a))"]:
                # a forged object is not an entity: each of these is refused
                with self.env.assertResponseError():
                    self.graph.query(q)

        # the server is alive and the graph is unchanged
        self.env.assertEqual(self.graph.query("MATCH ()-[r]->() RETURN count(r)").result_set, [[1]])
        self.env.assertEqual(self.graph.query("MATCH (n) RETURN count(n)").result_set, [[2]])

    def test_stale_entity_kept_in_global(self):
        """
        A UDF may keep a node/edge in a JS global, and the context outlives the
        call. A later call must not be able to use that stale reference (here
        the edge was deleted since): it must be refused, not crash the server.
        """

        script = """
        function stash(a) { globalThis.se = a.getNeighbors({returnType: 'edges'})[0]; return 1; }
        function stashN(a) { globalThis.sn = a; return 1; }
        function edge(x) { return globalThis.se; }
        function nb(x) { return globalThis.sn.getNeighbors().length; }
        falkor.register('stash', stash);
        falkor.register('stashN', stashN);
        falkor.register('edge', edge);
        falkor.register('nb', nb);
        """
        self.db.udf_load("stale", script)
        self.graph.query("CREATE (:A {id:5})-[:R]->(:A {id:6})")
        # the calls run on a pool of threads, each with its own JS context:
        # repeat so that the later calls reach a context holding the stash
        for _ in range(60):
            self.graph.query("MATCH (a {id:5}) RETURN stale.stash(a), stale.stashN(a)")
        self.graph.query("MATCH (n) DETACH DELETE n")
        self.graph.query("CREATE (:A {id:7})")

        for q in ["RETURN startNode(stale.edge(1))", "RETURN stale.nb(1)"]:
            for _ in range(60):
                try:
                    self.graph.query(q)
                except ResponseError:
                    pass

        # the server is alive
        self.env.assertEqual(self.graph.query("MATCH (n) RETURN count(n)").result_set, [[1]])

    def test_forged_entity_markers(self):
        """
        A plain JS object that copies the node/edge markers is a Map, not a
        reference to a graph entity: it must not crash the server or create
        an edge to a node that does not exist. Real entities still round-trip.
        """

        script = """
        function fn(n) { return {__falkor_type:'node', __falkor_node_id: n}; }
        function fe(n) { return {__falkor_type:'edge', __falkor_edge_id: n}; }
        function same(x) { return x; }
        function retag(x) { x.__falkor_node_id = 1000; return x; }
        function nb(x) { return x.getNeighbors.call({__falkor_node_id: 1000}, {}); }
        function tr(x) { return graph.traverse([{__falkor_node_id: 1000}]); }
        falkor.register('fn', fn);
        falkor.register('fe', fe);
        falkor.register('same', same);
        falkor.register('retag', retag);
        falkor.register('nb', nb);
        falkor.register('tr', tr);
        """
        self.db.udf_load("forge", script)
        self.graph.query("CREATE (:A {id:0})-[:R]->(:A {id:1})")

        for q in ["RETURN startNode(forge.fe(1000))",
                  "RETURN type(forge.fe(1000))",
                  "WITH forge.fn(7) AS n MATCH (a {id:0}) CREATE (a)-[:R]->(n)",
                  "MATCH (a {id:0}) RETURN forge.nb(a)",
                  "MATCH (a {id:0}) RETURN forge.tr(a)"]:
            with self.env.assertResponseError():
                self.graph.query(q)

        # the server is alive and the graph is unchanged
        res = self.graph.query("MATCH (a)-[r]->(b) RETURN count(r), max(id(b))").result_set
        self.env.assertEqual(res, [[1, 1]])
        self.env.assertEqual(self.graph.query("MATCH (n) RETURN count(n)").result_set, [[2]])

        # real entities round-trip, and editing their markers does not retarget them
        res = self.graph.query("""MATCH p=(a {id:0})-[r]->(b)
                                  RETURN forge.same(a) = a, forge.same(r) = r,
                                         forge.same(p) = p, id(forge.retag(a))""").result_set
        self.env.assertEqual(res, [[True, True, True, 0]])

    def test_get_neighbors_without_config(self):
        """
        node.getNeighbors() with no argument uses the default config.
        """

        script = """
        falkor.register('n', function(x) {
            return x.getNeighbors().map(function(y) { return y.id; });
        });
        """
        self.db.udf_load("lib_nocfg", script)
        self.graph.query("CREATE (a {id:0})-[:R]->(:B {id:1}), (a)<-[:R]-(:C {id:2})")

        res = self.graph.query("MATCH (a {id:0}) RETURN lib_nocfg.n(a)").result_set
        self.env.assertEqual(res, [[[1]]])

    def test_stateful_udf_with_constant_arguments_runs_per_row(self):
        """
        A UDF is user JavaScript that may keep state between calls, so a call
        whose arguments are all constants is still made once per row: the
        vectorized evaluator must not fold it to one call per batch, either on
        its own or inside a map, list or point() literal.
        """

        # The counter is library-global and outlives a query on the thread that
        # ran it, so each query first resets it, in a single row ahead of the
        # UNWIND: one query runs on one thread, so the reset and the calls
        # after it see the same counter.
        script = """
        var calls = 0;
        falkor.register('reset', function(x) { calls = 0; return x; });
        falkor.register('next', function(x) { calls += 1; return calls; });
        """
        self.db.udf_load("lib_counter", script)
        start = "WITH lib_counter.reset(0) AS z UNWIND range(1, 5) AS i WITH i"
        point = "point({latitude: i, longitude: 0})"
        shapes = [
            "lib_counter.next(1) = i",
            "[lib_counter.next(1)] = [i]",
            "{v: lib_counter.next(1)} = {v: i}",
            f"point({{latitude: lib_counter.next(1), longitude: 0}}) = {point}",
            f"distance(point({{latitude: lib_counter.next(1), longitude: 0}}), {point}) < 1",
        ]
        for shape in shapes:
            res = self.graph.query(f"{start} WHERE {shape} RETURN i").result_set
            self.env.assertEqual(res, [[1], [2], [3], [4], [5]], message=shape)
        res = self.graph.query(f"{start} RETURN lib_counter.next(1)").result_set
        self.env.assertEqual(res, [[1], [2], [3], [4], [5]])


class testUDFShutdown():
    """A UDF run on the Redis main thread (GRAPH.QUERY inside MULTI) leaves
    the main thread's QuickJS state alive until exit. Dropping it must free
    the cached functions before the runtime, or QuickJS aborts during
    SHUTDOWN (signal 6)."""

    def __init__(self):
        # A moduleArgs value unique to this class, so RLTest starts a fresh
        # server that this test is free to shut down.
        self.env, self.db = Env(moduleArgs="MAX_INFO_QUERIES 1001")
        self.conn = self.env.getConnection()

    def test_shutdown_after_main_thread_udf(self):
        # Only meaningful when RLTest owns the server process.
        proc = getattr(self.env.envRunner, 'masterProcess', None)
        if proc is None:
            self.env.skip()
            return

        self.db.udf_load("sd", "falkor.register('f', function(x) { return x; });")
        pipe = self.conn.pipeline(transaction=True)
        pipe.execute_command("GRAPH.QUERY", "g", "RETURN sd.f(1)")
        res = pipe.execute()
        self.env.assertEqual(res[0][1][0][0], 1)

        try:
            self.conn.execute_command("SHUTDOWN", "NOSAVE")
        except Exception:
            # SHUTDOWN closes the socket before any reply is read; the exit
            # status checked below is what proves the shutdown was clean.
            pass

        deadline = time.time() + 30
        while time.time() < deadline and proc.poll() is None:
            time.sleep(0.1)
        if proc.poll() is None:
            proc.kill()
        self.env.assertEqual(proc.poll(), 0)

        # The server is gone; keep RLTest from trying to talk to it on the way out.
        self.env.envRunner.masterProcess = None
        self.env.envRunner.envIsUp = False
        self.env.envRunner.envIsHealthy = False
