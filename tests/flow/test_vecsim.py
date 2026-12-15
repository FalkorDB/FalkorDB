from common import *
from index_utils import *

GRAPH_ID = "vecsim"

class testVecsim():
    def __init__(self):
        self.env, self.db = Env()

        # Skip on macOS with ASAN due to VectorSimilarity container-overflow bug
        # https://github.com/RediSearch/VectorSimilarity - needs upstream fix
        if SANITIZER and OS == "macos":
            self.env.skip()

        self.conn = self.env.getConnection()
        self.graph = Graph(self.conn, GRAPH_ID)

        self.populate()
        self.create_indicies()

    def populate(self):
        # introduce Person nodes
        n = 1000 # number of Person nodes
        q = """UNWIND range(0, $n) AS i
               CREATE (:Person {embeddings: vecf32([i,i]), embedding2: vecf32([i,sin(i + 1)])})"""

        self.graph.query(q, params={'n': n})

        # introduce self referencing edges
        q = """MATCH (p:Person)
               WITH vecf32([-ID(p), -ID(p)]) AS embeddings, p
               CREATE (p)-[:Points {embeddings: embeddings}]->(p)"""
        
        self.graph.query(q)

    def create_indicies(self):
        # index nodes
        # create vector index over Person:embeddings
        self.graph.create_node_vector_index("Person", "embeddings", dim=2, similarity_function="euclidean")

        self.graph.create_node_vector_index("Person", "embedding2", dim=2, similarity_function="cosine")

        # index edges
        # create vector index over Points::embeddings
        self.graph.create_edge_vector_index("Points", "embeddings", dim=2, similarity_function="euclidean")

        # wait for indices to be become operational
        wait_for_indices_to_sync(self.graph)

    def test01_vector_distance(self):
        # compute euclidean distance between two vectors
        qs = {"""RETURN vec.euclideanDistance(vecf32($a), vecf32($b)) AS dist""": 1.414,
              """RETURN vec.cosineDistance(vecf32($a), vecf32($b)) AS dist""": 0.008}
              

        for q, d in qs.items():
            # distance between NULL and NULL should be NULL
            # distance between NULL and vector should be NULL
            # distance between vector and NULL should be NULL
            inputs = [ (None, None), (None, [1,1]), ([1,1], None) ]
            for a, b in inputs:
                params = {'a': a, 'b': b}
                distance = self.graph.ro_query(q, params=params).result_set[0][0]
                self.env.assertIsNone(distance)

            # distance between same vectors should be 0
            params = {'a': [1,1], 'b': [1,1]}
            distance = self.graph.ro_query(q, params=params).result_set[0][0]
            distance = round(distance, 3)
            self.env.assertEqual(distance, 0)

            # distance between [1,2] and [2,3] should be d
            params = {'a': [1,2], 'b': [2,3]}
            distance = self.graph.ro_query(q, params=params).result_set[0][0]
            distance = round(distance, 3)
            self.env.assertEqual(distance, d)

            # distance between [1,1] and [2,2,3] should fail
            # dimension mismatch
            inputs = [([1,1], [2,2,3]), ([2,2,3], [1,1]) ]
            for a, b in inputs:
                try:
                    params = {'a': [1,1], 'b': [2,2,3]}
                    distance = self.graph.ro_query(q, params=params).result_set[0][0]
                    self.env.assertFalse("Expected query to fail")
                except Exception as e:
                    self.env.assertContains("Vector dimension mismatch", str(e))

            # distance between incompatible types should fail
            inputs = [([1,1], "foo"), ("foo", [1,1]) ]
            for a, b in inputs:
                try:
                    params = {'a': a, 'b': b}
                    distance = self.graph.ro_query(q, params=params).result_set[0][0]
                    self.env.assertFalse("Expected query to fail")
                except Exception as e:
                    self.env.assertContains("Type mismatch", str(e))

    def test02_locate_similar_nodes(self):
        k = 3
        x = 50
        y = 50

        result = query_node_vector_index(self.graph, "Person", "embeddings", k,
                                         [x,y]).result_set

        assert len(result) == 3
        for row in result:
            embeddings = row[0].properties['embeddings']
            self.env.assertLess(abs(embeddings[0] - x), k)
            self.env.assertLess(abs(embeddings[1] - y), k)

    def test03_locate_similar_edges(self):
        k = 3
        x = -50
        y = -50
        result = query_edge_vector_index(self.graph, "Points", "embeddings", k,
                                         [x,y]).result_set

        assert len(result) == 3
        for row in result:
            embeddings = row[0].properties['embeddings']
            self.env.assertLess(abs(embeddings[0] - x), k)
            self.env.assertLess(abs(embeddings[1] - y), k)

    def test04_vecsim_result_order(self):
        # entities returned from vecsim should be sorted by distance
        # starting with the closest entity and increasing distance

        x = 50  # query vector x
        y = 50  # query vector y
        k = 100 # number of results to return

        q = """WITH vecf32($q) as v
               CALL db.idx.vector.queryNodes('Person', 'embeddings', $k, v)
               YIELD node, score
               RETURN score, vec.euclideanDistance(node.embeddings, v) AS dist"""
        res = self.graph.ro_query(q, params={'k':k, 'q': [x, y]}).result_set

        prev_score = float('-inf')
        for row in res:
            score, dist = row
            self.env.assertEqual(round(score, 3), round(dist, 3))
            self.env.assertGreaterEqual(score, prev_score)
            prev_score = score

        q = """WITH vecf32($q) as v
               CALL db.idx.vector.queryNodes('Person', 'embedding2', $k, v)
               YIELD node, score
               RETURN score, vec.cosineDistance(node.embedding2, v) AS dist"""
        res = self.graph.ro_query(q, params={'k':k, 'q': [x, y]}).result_set

        prev_score = float('-inf')
        for row in res:
            score, dist = row
            self.env.assertEqual(round(score, 3), round(dist, 3))
            self.env.assertGreaterEqual(score, prev_score)
            prev_score = score

    def test05_not_enough_results(self):
        # ask for more results than exist in the index
        # should return all results
        x = 50
        y = 50
        k = 1000000

        q = """WITH vecf32($q) as v
                CALL db.idx.vector.queryNodes('Person', 'embeddings', $k, v)
                YIELD node
                RETURN count(node) AS cnt"""

        count = self.graph.ro_query(q, params={'k':k, 'q': [x, y]}).result_set[0][0]
        self.env.assertEqual(count, 1001)

    def test06_validate_arguments(self):
        # every argument is validated with a message naming the argument,
        # the expected type and the actual type
        node_proc = "db.idx.vector.queryNodes"
        rel_proc  = "db.idx.vector.queryRelationships"

        q = "CALL {proc}($lbl, $attr, $k, $q)"
        v = [1, 1]

        cases = [
            # label
            ({'lbl': 2,    'attr': 'embeddings', 'k': 10, 'q': v}, "'label' must be a String, got Integer"),
            ({'lbl': None, 'attr': 'embeddings', 'k': 10, 'q': v}, "'label' must be a String, got Null"),
            # attribute
            ({'lbl': 'Person', 'attr': 2,     'k': 10, 'q': v}, "'attribute' must be a String, got Integer"),
            ({'lbl': 'Person', 'attr': [1],   'k': 10, 'q': v}, "'attribute' must be a String, got List"),
            # k
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': '10', 'q': v}, "'k' must be an Integer, got String"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': 2.0,  'q': v}, "'k' must be an Integer, got Float"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': None, 'q': v}, "'k' must be an Integer, got Null"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': True, 'q': v}, "'k' must be an Integer, got Boolean"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': -10,  'q': v}, "'k' must be between 1 and 2147483647, got -10"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': 0,    'q': v}, "'k' must be between 1 and 2147483647, got 0"),
            # values above INT_MAX used to wrap around silently
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': 2**32, 'q': v}, "'k' must be between 1 and 2147483647, got 4294967296"),
            # query vector, a plain list is not a vector
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': 10, 'q': v},     "'query' must be a Vectorf32 (use vecf32()), got List"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': 10, 'q': False}, "'query' must be a Vectorf32 (use vecf32()), got Boolean"),
            ({'lbl': 'Person', 'attr': 'embeddings', 'k': 10, 'q': None},  "'query' must be a Vectorf32 (use vecf32()), got Null"),
        ]

        for proc in [node_proc, rel_proc]:
            for p, msg in cases:
                try:
                    self.graph.ro_query(q.format(proc=proc), params=p)
                    self.env.assertFalse(True, message=f"expected failure for {p}")
                except ResponseError as e:
                    self.env.assertEqual(str(e), f"{proc}: {msg}")

        # wrong number of arguments is rejected before the procedure runs
        try:
            self.graph.ro_query(f"CALL {node_proc}('Person', 'embeddings', 10)")
            self.env.assertFalse(True)
        except ResponseError as e:
            self.env.assertContains("requires 4 arguments, got 3", str(e))

    def test06b_missing_index(self):
        v = "vecf32([1,1])"
        cases = [
            # unknown label
            ("db.idx.vector.queryNodes", "Nope", "embeddings",
             "no vector index found for label 'Nope' on attribute 'embeddings'"),
            # unknown attribute
            ("db.idx.vector.queryNodes", "Person", "nope",
             "no vector index found for label 'Person' on attribute 'nope'"),
            # existing attribute of another label's index
            ("db.idx.vector.queryNodes", "Points", "embeddings",
             "no vector index found for label 'Points' on attribute 'embeddings'"),
            # unknown relationship type
            ("db.idx.vector.queryRelationships", "Nope", "embeddings",
             "no vector index found for relationship type 'Nope' on attribute 'embeddings'"),
            # existing relationship type, attribute not vector indexed
            ("db.idx.vector.queryRelationships", "Points", "embedding2",
             "no vector index found for relationship type 'Points' on attribute 'embedding2'"),
        ]

        for proc, lbl, attr, msg in cases:
            try:
                self.graph.ro_query(f"CALL {proc}('{lbl}', '{attr}', 10, {v})")
                self.env.assertFalse(True, message=f"expected failure for {lbl}.{attr}")
            except ResponseError as e:
                self.env.assertEqual(str(e), f"{proc}: {msg}")

        # attribute exists but is covered by a range index, not a vector index
        g = Graph(self.conn, "vecsim_missing_idx")
        g.query("CREATE (:L {name: 'a', e: vecf32([1,1])})")
        g.query("CREATE INDEX FOR (n:L) ON (n.e)")
        wait_for_indices_to_sync(g)
        try:
            g.ro_query(f"CALL db.idx.vector.queryNodes('L', 'e', 1, {v})")
            self.env.assertFalse(True)
        except ResponseError as e:
            self.env.assertEqual(str(e),
                "db.idx.vector.queryNodes: no vector index found for label 'L' on attribute 'e'")
        g.delete()

    def test06c_pending_index(self):
        # querying an index that's still being populated reports so
        g = Graph(self.conn, "vecsim_pending_idx")
        g.query("UNWIND range(0, 200000) AS i CREATE (:L {e: vecf32([i, i])})")

        # MULTI runs the query right after index creation,
        # before the population thread can finish
        pipe = self.conn.pipeline(transaction=True)
        pipe.execute_command("GRAPH.QUERY", g.name,
            "CREATE VECTOR INDEX FOR (n:L) ON (n.e) OPTIONS {dimension:2, similarityFunction:'euclidean'}")
        pipe.execute_command("GRAPH.RO_QUERY", g.name,
            "CALL db.idx.vector.queryNodes('L', 'e', 1, vecf32([1,1])) YIELD node RETURN node")
        res = pipe.execute(raise_on_error=False)

        self.env.assertTrue(isinstance(res[1], ResponseError))
        self.env.assertEqual(str(res[1]),
            "db.idx.vector.queryNodes: the vector index for label 'L' on attribute 'e' is still being built, try again later")

        # once operational, the same query succeeds
        wait_for_indices_to_sync(g)
        res = g.ro_query("CALL db.idx.vector.queryNodes('L', 'e', 1, vecf32([1,1])) YIELD node RETURN count(node)")
        self.env.assertEqual(res.result_set[0][0], 1)
        g.delete()

    def test07_mismatch_vector_dim(self):
        # try to query a vector index using a query vector with mismatched dimension

        k = 10
        q = [1,2,3] # query vector with dimension 3, should be 2

        # query node vector index
        try:
            result = query_node_vector_index(self.graph, "Person", "embeddings", k, q).result_set
            self.env.assertFalse("Expected query to fail")
        except Exception as e:
            self.env.assertEqual("Vector dimension mismatch, expected 2 but got 3", str(e))

        # query edge vector index
        try:
            result = query_edge_vector_index(self.graph, "Points", "embeddings", k, q).result_set
            self.env.assertFalse("Expected query to fail")
        except Exception as e:
            self.env.assertEqual("Vector dimension mismatch, expected 2 but got 3", str(e))

    def test08_reindex_after_update_keeps_node(self):
        # regression: updating a vector-indexed node must not drop it from the
        # vector index.
        #
        # Every property write re-indexes the node as a RediSearch REPLACE, which
        # allocates a new docId and appends a new vector while the previous vector
        # must be removed from the HNSW graph. That removal only runs when the spec
        # flag Index_HasVecSim is set; it was never set for indexes created through
        # the low-level C API, so the old vector was never deleted. Stale vectors
        # accumulated as orphans (docIds no longer resolving to a document) and
        # shadowed the live entry, so the node became unfindable at small k - e.g.
        # k=1 returned nothing after any update to the node.
        g = Graph(self.conn, "vecsim_reindex")

        v = [42.0, 42.0]
        g.query("CREATE (:RUser {id: 1})")
        g.create_node_vector_index("RUser", "emb", dim=2,
                                   similarity_function="euclidean")
        wait_for_indices_to_sync(g)

        def knn_hits(q, k=1):
            return len(query_node_vector_index(g, "RUser", "emb", k, q).result_set)

        # insert the vector - baseline
        g.query("MATCH (u:RUser) SET u.emb = vecf32($v)", params={'v': v})
        self.env.assertEqual(knn_hits(v), 1)

        # re-SET the SAME value - node must still be found at k=1
        g.query("MATCH (u:RUser) SET u.emb = vecf32($v)", params={'v': v})
        self.env.assertEqual(knn_hits(v), 1)

        # SET an unrelated property (embedding untouched) - still found at k=1
        g.query("MATCH (u:RUser) SET u.name = 'bob'")
        self.env.assertEqual(knn_hits(v), 1)

        # SET a different value - found at the new location at k=1
        v2 = [7.0, 7.0]
        g.query("MATCH (u:RUser) SET u.emb = vecf32($v2)", params={'v2': v2})
        self.env.assertEqual(knn_hits(v2), 1)

    def test09_delete_removes_vector_from_index(self):
        # regression: deleting a vector-indexed node must remove its vector from
        # the HNSW graph, not leave it as an orphan.
        #
        # The low-level delete only dropped the doc-table entry and never removed
        # the vector from VecSim, so a deleted node's vector lingered and shadowed
        # a new node inserted at the same coordinates - the new node was
        # unfindable at k=1.
        g = Graph(self.conn, "vecsim_delete")

        v = [42.0, 42.0]
        g.create_node_vector_index("DUser", "emb", dim=2,
                                   similarity_function="euclidean")
        wait_for_indices_to_sync(g)

        def knn_tags(q, k=1):
            res = query_node_vector_index(g, "DUser", "emb", k, q).result_set
            return [row[0].properties['tag'] for row in res]

        # node A at v
        g.query("CREATE (:DUser {tag: 'A', emb: vecf32($v)})", params={'v': v})
        self.env.assertEqual(knn_tags(v), ['A'])

        # delete A - nothing at v anymore
        g.query("MATCH (u:DUser {tag: 'A'}) DELETE u")
        self.env.assertEqual(knn_tags(v), [])

        # a new node B at the SAME coordinates must be found, not shadowed by
        # A's leftover vector
        g.query("CREATE (:DUser {tag: 'B', emb: vecf32($v)})", params={'v': v})
        self.env.assertEqual(knn_tags(v), ['B'])

class testVectorSimilarityFunctionIP():
    """`similarityFunction: 'ip'` builds a genuine inner-product index.

    The storage layer always held all three metrics - the RDB decoder stores
    the metric code unvalidated (decode_graph_schema.c) and index.c hands it
    straight to VecSim - but this parser had no string for inner product, so
    the only way to get one was to load an RDB that already contained it.
    proc_list_indexes.c still reports every non-L2 metric as "cosine", which is
    a separate display bug in the same family.

    THE VECTORS ARE THE TEST. Direction and magnitude have to DISAGREE or every
    metric returns the same order and the test proves nothing:

        query [1,0,0,0]   near [0.2,0,0,0]  aligned but small
                          big  [5,5,0,0]    45 degrees off but large

        euclidean  near first   (0.8 vs 6.4)
        cosine     near first   (1.0 vs 0.707)
        ip         BIG first    (5.0 vs 0.2)   <- only IP reorders

    So asserting 'big' first distinguishes inner product from both other
    metrics, which asserting "it was accepted" would not.
    """

    def __init__(self):
        self.env, self.db = Env()
        self.conn = self.env.getConnection()

    def _build(self, name, sim):
        g = Graph(self.conn, name)
        g.create_node_vector_index("P", "e", dim=4, similarity_function=sim)
        # the index is populated asynchronously; queryNodes rejects a pending
        # index ("still being built"), so wait until it's operational
        wait_for_indices_to_sync(g)
        g.query("CREATE (:P {n:'near', e: vecf32([0.2,0,0,0])}), "
                "       (:P {n:'big',  e: vecf32([5,5,0,0])})")
        return g

    def _order(self, g):
        res = g.query(
            "CALL db.idx.vector.queryNodes('P','e',2,vecf32([1,0,0,0])) "
            "YIELD node RETURN node.n")
        return [row[0] for row in res.result_set]

    def test01_ip_ranks_by_inner_product(self):
        self.env.assertEquals(self._order(self._build("ip_g", "ip")),
                              ["big", "near"])

    def test02_the_other_two_metrics_disagree_with_it(self):
        # the control: without these the first test could pass on any metric
        self.env.assertEquals(self._order(self._build("euc_g", "euclidean")),
                              ["near", "big"])
        self.env.assertEquals(self._order(self._build("cos_g", "cosine")),
                              ["near", "big"])

