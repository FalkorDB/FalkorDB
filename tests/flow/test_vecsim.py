import asyncio
import re
import time
from common import *
from index_utils import *
from long_read_utils import PingProbe

GRAPH_ID = "vecsim"

class testVecsim():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()

        # Skip on macOS with ASAN due to VectorSimilarity container-overflow bug
        # https://github.com/RediSearch/VectorSimilarity - needs upstream fix
        if SANITIZER and OS == "macos":
            cls.env.skip()

        cls.conn = cls.env.getConnection()
        cls.graph = Graph(cls.conn, GRAPH_ID)

        cls.populate()
        cls.create_indicies()

    @classmethod
    def populate(cls):
        # introduce Person nodes
        n = 1000 # number of Person nodes
        q = """UNWIND range(0, $n) AS i
               CREATE (:Person {embeddings: vecf32([i,i]), embedding2: vecf32([i,sin(i + 1)])})"""

        cls.graph.query(q, params={'n': n})

        # introduce self referencing edges
        q = """MATCH (p:Person)
               WITH vecf32([-ID(p), -ID(p)]) AS embeddings, p
               CREATE (p)-[:Points {embeddings: embeddings}]->(p)"""
        
        cls.graph.query(q)

    @classmethod
    def create_indicies(cls):
        # index nodes
        # create vector index over Person:embeddings
        cls.graph.create_node_vector_index("Person", "embeddings", dim=2, similarity_function="euclidean")

        cls.graph.create_node_vector_index("Person", "embedding2", dim=2, similarity_function="cosine")

        # index edges
        # create vector index over Points::embeddings
        cls.graph.create_edge_vector_index("Points", "embeddings", dim=2, similarity_function="euclidean")

        # wait for indices to be become operational
        wait_for_indices_to_sync(cls.graph)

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
                assert distance is None

            # distance between same vectors should be 0
            params = {'a': [1,1], 'b': [1,1]}
            distance = self.graph.ro_query(q, params=params).result_set[0][0]
            distance = round(distance, 3)
            assert distance == 0

            # distance between [1,2] and [2,3] should be d
            params = {'a': [1,2], 'b': [2,3]}
            distance = self.graph.ro_query(q, params=params).result_set[0][0]
            distance = round(distance, 3)
            assert distance == d

            # distance between [1,1] and [2,2,3] should fail
            # dimension mismatch
            inputs = [([1,1], [2,2,3]), ([2,2,3], [1,1]) ]
            for a, b in inputs:
                try:
                    params = {'a': [1,1], 'b': [2,2,3]}
                    distance = self.graph.ro_query(q, params=params).result_set[0][0]
                    assert not "Expected query to fail"
                except Exception as e:
                    assert "Vector dimension mismatch" in str(e)

            # distance between incompatible types should fail
            inputs = [([1,1], "foo"), ("foo", [1,1]) ]
            for a, b in inputs:
                try:
                    params = {'a': a, 'b': b}
                    distance = self.graph.ro_query(q, params=params).result_set[0][0]
                    assert not "Expected query to fail"
                except Exception as e:
                    assert "Type mismatch" in str(e)

    def test02_locate_similar_nodes(self):
        k = 3
        x = 50
        y = 50

        result = query_node_vector_index(self.graph, "Person", "embeddings", k,
                                         [x,y]).result_set

        assert len(result) == 3
        for row in result:
            embeddings = row[0].properties['embeddings']
            assert abs(embeddings[0] - x) < k
            assert abs(embeddings[1] - y) < k

    def test03_locate_similar_edges(self):
        k = 3
        x = -50
        y = -50
        result = query_edge_vector_index(self.graph, "Points", "embeddings", k,
                                         [x,y]).result_set

        assert len(result) == 3
        for row in result:
            embeddings = row[0].properties['embeddings']
            assert abs(embeddings[0] - x) < k
            assert abs(embeddings[1] - y) < k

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
            assert round(score, 3) == round(dist, 3)
            assert score >= prev_score
            prev_score = score

        q = """WITH vecf32($q) as v
               CALL db.idx.vector.queryNodes('Person', 'embedding2', $k, v)
               YIELD node, score
               RETURN score, vec.cosineDistance(node.embedding2, v) AS dist"""
        res = self.graph.ro_query(q, params={'k':k, 'q': [x, y]}).result_set

        prev_score = float('-inf')
        for row in res:
            score, dist = row
            assert round(score, 3) == round(dist, 3)
            assert score >= prev_score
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
        assert count == 1001

    def test06_validate_arguments(self):
        # validate arguments
        # first arugment must be a string
        # second argument must be a string
        # third argument must be a positive integer > 0
        # fourth argument must be a vector

        q = "CALL db.idx.vector.queryNodes($lbl, $attr, $k, vecf32($q))"

        params = [
                    {'lbl': 2, 'attr': 'embeddings', 'k': 10, 'q': [1,1]},
                    {'lbl': 'Person', 'attr':2, 'k': 10, 'q': [1,1]},
                    {'lbl': 'Person', 'attr': 'embeddings', 'k': '10', 'q': [1,1]},
                    {'lbl': 'Person', 'attr': 'embeddings', 'k': -10, 'q': [1,1]}]

        for p in params:
            try:
                self.graph.ro_query(q, params=p)
                assert not "Expected query to fail"
            except Exception as e:
                assert "Invalid arguments for procedure" in str(e)

        p = {'lbl': 'Person', 'attr': 'embeddings', 'k': 10, 'q': False}
        q = "CALL db.idx.vector.queryNodes($lbl, $attr, $k, $q)"
        try:
            self.graph.ro_query(q, params=p)
            assert not "Expected query to fail"
        except Exception as e:
            assert "Invalid arguments for procedure" in str(e)

    def test07_mismatch_vector_dim(self):
        # try to query a vector index using a query vector with mismatched dimension

        k = 10
        q = [1,2,3] # query vector with dimension 3, should be 2

        # query node vector index
        try:
            result = query_node_vector_index(self.graph, "Person", "embeddings", k, q).result_set
            assert not "Expected query to fail"
        except Exception as e:
            assert "Vector dimension mismatch, expected 2 but got 3" == str(e)

        # query edge vector index
        try:
            result = query_edge_vector_index(self.graph, "Points", "embeddings", k, q).result_set
            assert not "Expected query to fail"
        except Exception as e:
            assert "Vector dimension mismatch, expected 2 but got 3" == str(e)

    def test08_reindex_after_update_keeps_node(self):
        # regression: updating a vector-indexed node must not drop it from the
        # vector index.
        #
        # Every property write re-indexes the node as a RediSearch REPLACE, which
        # allocates a new docId and appends a new vector while the previous vector
        # must be removed from the HNSW graph. If the stale vector is not removed
        # it lingers as an orphan (a docId that no longer resolves) and shadows
        # the live entry, making the node unfindable at small k - e.g. k=1
        # returns nothing after any update to the node.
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
        assert knn_hits(v) == 1

        # re-SET the SAME value - node must still be found at k=1
        g.query("MATCH (u:RUser) SET u.emb = vecf32($v)", params={'v': v})
        assert knn_hits(v) == 1

        # SET an unrelated property (embedding untouched) - still found at k=1
        g.query("MATCH (u:RUser) SET u.name = 'bob'")
        assert knn_hits(v) == 1

        # SET a different value - found at the new location at k=1
        v2 = [7.0, 7.0]
        g.query("MATCH (u:RUser) SET u.emb = vecf32($v2)", params={'v2': v2})
        assert knn_hits(v2) == 1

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
        assert knn_tags(v) == ['A']

        # delete A - nothing at v anymore
        g.query("MATCH (u:DUser {tag: 'A'}) DELETE u")
        assert knn_tags(v) == []

        # a new node B at the SAME coordinates must be found, not shadowed by
        # A's leftover vector
        g.query("CREATE (:DUser {tag: 'B', emb: vecf32($v)})", params={'v': v})
        assert knn_tags(v) == ['B']


    def test10_wrong_dimension_vector_keeps_other_indexes(self):
        # regression: a vector whose dimension differs from the index's is not
        # indexed, but the entity must stay in every other index on its label
        # (RediSearch rejects the whole document if the vector is added).
        g = Graph(self.conn, "vecsim_wrong_dim")

        # pre-existing entity, indexed by background population
        g.query("CREATE (:WUser {name: 'old', emb: vecf32([1,2,3])})")
        create_node_range_index(g, "WUser", "name")
        g.create_node_vector_index("WUser", "emb", dim=2,
                                   similarity_function="euclidean")
        wait_for_indices_to_sync(g)

        # entities indexed on write: wrong dimension, then a good one
        g.query("CREATE (:WUser {name: 'new', emb: vecf32([1,2,3])})")
        g.query("CREATE (:WUser {name: 'good', emb: vecf32([1,2])})")
        # updating the wrong-dimension vector re-indexes the entity
        g.query("MATCH (u:WUser {name: 'old'}) SET u.emb = vecf32([4,5,6])")

        for name in ['old', 'new', 'good']:
            q = "MATCH (u:WUser) WHERE u.name = $name RETURN u.name"
            assert "Node By Index Scan" in str(g.explain(q, {'name': name}))
            res = g.ro_query(q, {'name': name}).result_set
            assert res == [[name]]

        # only the vector of the index's dimension is in the vector index
        res = query_node_vector_index(g, "WUser", "emb", 10, [1, 2]).result_set
        assert [row[0].properties['name'] for row in res] == ['good']

    def test11_vector_index_without_dimension_keeps_other_indexes(self):
        # regression: a vector field created without a dimension has no vector
        # params in RediSearch; adding a vector to it must not drop the entity
        # from the label's other indexes.
        g = Graph(self.conn, "vecsim_no_dim")

        g.query("CREATE (:NUser {name: 'old', emb: vecf32([1,2,3])})")
        create_node_range_index(g, "NUser", "name")
        try:
            # may be refused (no dimension); what matters is the range index
            g.query("CREATE VECTOR INDEX FOR (n:NUser) ON (n.emb)")
        except ResponseError:
            pass
        wait_for_indices_to_sync(g)

        g.query("CREATE (:NUser {name: 'new', emb: vecf32([1,2,3])})")

        for name in ['old', 'new']:
            q = "MATCH (u:NUser) WHERE u.name = $name RETURN u.name"
            assert "Node By Index Scan" in str(g.explain(q, {'name': name}))
            res = g.ro_query(q, {'name': name}).result_set
            assert res == [[name]]

    def test12_huge_k_is_clamped(self):
        # regression: k far larger than the index used to size an allocation by
        # k (crashing the server) or make the KNN query return nothing.
        for k in [1000000000000000, 9223372036854775807]:
            res = query_node_vector_index(self.graph, "Person", "embeddings", k, [50, 50])
            assert len(res.result_set) == 1001
            res = query_edge_vector_index(self.graph, "Points", "embeddings", k, [50, 50])
            assert len(res.result_set) > 0
        assert self.conn.ping()

    def test13_query_while_index_is_under_construction(self):
        # regression (#3382): a vector query used to answer from the half-built
        # index. Like C, it is refused until that index is OPERATIONAL, for node
        # and relationship queries alike, whatever the number of rows it would
        # have returned.
        g = self.db.select_graph("vecsim_under_construction")
        # Population runs in the background, 10k entities per batch. This many
        # keeps each index UNDER CONSTRUCTION for about a second, orders of
        # magnitude longer than it takes to issue the first query after CREATE.
        # (There is no hook to pause population; if it ever finished before the
        # first query, the refused > 0 check below fails loudly, never silently.)
        g.query("""UNWIND range(1, 100000) AS i
                   CREATE (:V {e: vecf32([toFloat(i), 1.0])})-[:R {e: vecf32([toFloat(i), 1.0])}]->(:W)""")

        def constructing(label):
            # only the index the query targets matters: another label's index
            # may still be building while this one is already operational
            res = g.ro_query("CALL db.indexes() YIELD label, status RETURN label, status")
            return any(l == label and "UNDER CONSTRUCTION" in status
                       for l, status in res.result_set)

        def error_of(q):
            try:
                g.ro_query(q)
                return None
            except ResponseError as e:
                return str(e)

        def check_refused_until_operational(label, name, q):
            # a wrong k is refused first, and then the build: before the query
            # vector's dimension or its elements
            arguments = f"Invalid arguments for procedure '{name}'"
            assert error_of(q.replace(", 3, ", ", 0, ")) == arguments
            for vector in ["vecf32([1.0])", "vecf32([0.0 / 0.0, 1.0])"]:
                error = error_of(q.replace("vecf32([1.0, 1.0])", vector))
                assert error == f"The vector index on '{label}' is under construction"

            refused = 0
            deadline = time.time() + 120
            while constructing(label):
                if time.time() >= deadline:
                    assert False, f"{name}: index still under construction after 120s"
                    raise TimeoutError(f"{name}: index still under construction after 120s")
                try:
                    g.ro_query(q)
                except Exception as e:
                    assert f"The vector index on '{label}' is under construction" in str(e)
                    refused += 1
                    time.sleep(0.01)
                    continue
                # answered: only acceptable if population finished meanwhile
                assert not constructing(label), f"{name} answered from an index under construction"
            assert refused > 0, f"{name} was never refused"
            assert g.ro_query(q).result_set == [[3]]

        create_node_vector_index(g, "V", "e", dim=2)
        check_refused_until_operational(
            "V", "db.idx.vector.queryNodes",
            "CALL db.idx.vector.queryNodes('V', 'e', 3, vecf32([1.0, 1.0])) YIELD node RETURN count(node)")

        create_edge_vector_index(g, "R", "e", dim=2)
        check_refused_until_operational(
            "R", "db.idx.vector.queryRelationships",
            "CALL db.idx.vector.queryRelationships('R', 'e', 3, vecf32([1.0, 1.0])) YIELD relationship RETURN count(relationship)")

        wait_for_indices_to_sync(g)

    def test14_server_answers_while_an_index_builds(self):
        # a build needs the global lock only to publish: PINGs go on while it
        # runs, and so do reads and writes, on its graph and on another. its
        # status line counts the label's nodes its batches have read
        if "vector-index" not in os.getenv("FALKORDB_FEATURES", ""):
            return  # RediSearch builds the index

        vectors = 20000
        g = self.db.select_graph("vecsim_build")
        g.query("""UNWIND range(1, $n) AS i
                   CREATE (:V {e: vecf32([rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand()])}),
                          (:V {other: i})""", params={'n': vectors})
        other = self.db.select_graph("vecsim_build_other")
        other.query("CREATE (:N {v: 0})")
        latencies = []

        def timed(query, q):
            t0 = time.monotonic()
            result = query(q)
            latencies.append(time.monotonic() - t0)
            return result

        async def run():
            probe = PingProbe(self.env.port, host=self.env.host)
            await probe.start()
            call = asyncio.to_thread
            started = time.monotonic()
            await call(g.create_node_vector_index, "V", "e", dim=8, similarity_function="euclidean")
            counts, writes = [], 0
            while True:
                q = "CALL db.indexes() YIELD label, status WHERE label = 'V' RETURN status"
                status = (await call(timed, g.ro_query, q)).result_set[0][0]
                if status == "OPERATIONAL":
                    break
                assert time.monotonic() - started < 120, status
                line = re.fullmatch(r"\[Indexing\] (\d+)/(\d+): UNDER CONSTRUCTION", status)
                counts.append((int(line[1]), int(line[2])))
                await call(timed, g.query, "CREATE (:Written)")
                await call(timed, other.query, "MATCH (n:N) SET n.v = n.v + 1")
                writes += 1
                assert (await call(timed, other.ro_query, "MATCH (n:N) RETURN n.v")).result_set == [[writes]]
            return counts, writes, time.monotonic() - started, await probe.stop()

        counts, writes, build_sec, worst = asyncio.run(run())
        assert counts == sorted(counts) and counts[-1][0] > 0, counts
        assert all(total == 2 * vectors for _, total in counts), counts
        assert writes > 10
        assert g.ro_query("MATCH (w:Written) RETURN count(w)").result_set == [[writes]]
        # a build that held the global lock, or its graph's, would keep a PING or a
        # query waiting until it is done
        assert worst < build_sec / 2, f"worst PING {worst:.3f}s during a {build_sec:.1f}s build"
        assert max(latencies) < build_sec / 2, f"worst query {max(latencies):.3f}s during a {build_sec:.1f}s build"

    def test15_errors_and_their_order(self):
        # A KNN query on a built index is refused for its arguments first, then for its vector's
        # dimension, and by the native index also for a NaN or an infinite element. The number of
        # entities, here 0, limits k only after that. With no vector index there are no rows,
        # whatever the vector. (test13 has the place of "under construction" among these.)
        g = self.db.select_graph("vecsim_errors")
        native = "vector-index" in os.getenv("FALKORDB_FEATURES", "")

        for procedure, pattern in [("db.idx.vector.queryNodes", "(x:L)"),
                                   ("db.idx.vector.queryRelationships", "()-[x:L]->()")]:
            arguments = f"Invalid arguments for procedure '{procedure}'"
            dimension = "Vector dimension mismatch, expected 2 but got "
            not_finite = "Query vector contains non-finite values" if native else []

            def answer(k, vector, attr="v"):
                try:
                    return g.ro_query(f"CALL {procedure}('L', '{attr}', {k}, {vector})").result_set
                except ResponseError as e:
                    return str(e)

            def check(with_index):
                # each wrong k and each value that is no vecf32, with and without the other
                for k, vector in [(0, "vecf32([1, 1])"), (-1, "vecf32([1])"), (0, "vecf32([0.0 / 0.0])"),
                                  (1.5, "vecf32([1, 1])"), (3, "[1, 1]"), (0, "[1, 1]")]:
                    assert answer(k, vector) == arguments, (k, vector)
                for k in [1, 9223372036854775807]:
                    for vector, expected in [("vecf32([1, 1])", []),
                                             ("vecf32([1])", dimension + "1"),
                                             ("vecf32([1, 1, 1])", dimension + "3"),
                                             ("vecf32([])", dimension + "0"),
                                             ("vecf32([0.0 / 0.0])", dimension + "1"),
                                             ("vecf32([0.0 / 0.0, 1])", not_finite),
                                             ("vecf32([1, 1.0 / 0.0])", not_finite),
                                             ("vecf32([1, -1.0 / 0.0])", not_finite)]:
                        assert answer(k, vector) == (expected if with_index else []), (k, vector)
                        assert answer(k, vector, attr="w") == []

            create = f"CREATE VECTOR INDEX FOR {pattern} ON (x.v) OPTIONS {{dimension: 2, similarityFunction: 'euclidean'}}"
            g.query(create)
            wait_for_indices_to_sync(g)
            check(with_index=True)
            g.query(f"DROP VECTOR INDEX FOR {pattern} ON (x.v)")
            check(with_index=False)

    def test16_write_query_finds_its_own_writes(self):
        # a KNN after a WITH in a write query sees what the query wrote before it, and so does the
        # next query. An entity whose vector the index cannot hold any more does not come back.
        # The vectors are on a line, and no two next to each other go: before a merge, a KNN may miss
        # what is only behind two that went (#4030).
        g = Graph(self.conn, "vecsim_own_writes")
        g.create_node_vector_index("W", "v", dim=2, similarity_function="euclidean")
        wait_for_indices_to_sync(g)
        g.query("UNWIND range(0, 5) AS i CREATE (:W {i: i, v: vecf32([i, 0])})")

        knn = """CALL db.idx.vector.queryNodes('W', 'v', 10, vecf32([0, 0]))
                 YIELD node, score WITH node ORDER BY score RETURN collect(node.i)"""
        writes = [("CREATE (:W {i: 6, v: vecf32([0.5, 0])})", [0, 6, 1, 2, 3, 4, 5]),
                  ("MATCH (n:W {i: 1}) SET n.v = vecf32([9, 0])", [0, 6, 2, 3, 4, 5, 1]),
                  ("MATCH (n:W {i: 3}) DELETE n", [0, 6, 2, 4, 5, 1]),
                  ("MATCH (n:W {i: 5}) SET n.v = NULL", [0, 6, 2, 4, 1])]
        if "vector-index" in os.getenv("FALKORDB_FEATURES", ""):
            writes.append(("MATCH (n:W {i: 6}) SET n.v = vecf32([0.0 / 0.0, 0])", [0, 2, 4, 1]))
        for write, expected in writes:
            res = g.query(f"{write} WITH count(*) AS written {knn}").result_set
            assert res == [[expected]], write
            assert g.ro_query(knn).result_set == [[expected]], write

    def test17_writes_during_a_build_are_kept(self):
        # writes to nodes the build has read and to nodes it has not: the built index holds exactly
        # what they left
        if "vector-index" not in os.getenv("FALKORDB_FEATURES", ""):
            return  # RediSearch builds the index

        g = self.db.select_graph("vecsim_writes_in_build")
        g.query("UNWIND range(0, 399) AS i CREATE (:V {i: i, e: vecf32([i, 0])})")
        expected = {i: i for i in range(400)}

        def nodes_read():
            status = g.ro_query("CALL db.indexes() YIELD status RETURN status").result_set[0][0]
            line = re.fullmatch(r"\[Indexing\] (\d+)/\d+: UNDER CONSTRUCTION", status)
            assert line, status
            return int(line[1])

        # each batch reads 50 nodes and then waits for a second
        self.conn.execute_command("GRAPH.DEBUG", "INDEX_BUILD", 50, 1000)
        try:
            g.create_node_vector_index("V", "e", dim=2, similarity_function="euclidean")
            while nodes_read() < 100:
                time.sleep(0.02)
            for i in (10, 380):
                self.write_each_kind(g, i, expected)
            # the batch that reads the last 50 has not begun
            assert nodes_read() <= 300
        finally:
            self.conn.execute_command("GRAPH.DEBUG", "INDEX_BUILD", 0, 0)
        wait_for_indices_to_sync(g, timeout=60)
        self.assert_holds(g, expected)

    def test18_writes_beside_folds_and_merges_are_kept(self):
        # writes to a built index while background jobs fold the ones before them and merge them into
        # its main graph, then none
        if "vector-index" not in os.getenv("FALKORDB_FEATURES", ""):
            return  # RediSearch has neither

        g = self.db.select_graph("vecsim_writes_beside_jobs")
        g.query("UNWIND range(0, 99) AS i CREATE (:V {i: i, e: vecf32([i, 0])})")
        expected = {i: i for i in range(100)}
        g.create_node_vector_index("V", "e", dim=2, similarity_function="euclidean")
        wait_for_indices_to_sync(g)

        def counts():
            stats = self.conn.execute_command("GRAPH.DEBUG", "MVCC_STATS")
            stats = dict(zip(stats[::2], stats[1::2]))
            return stats["vector_fold"], stats["vector_seal"], stats["vector_merge_publish"]

        def counts_at_rest():
            # the counters are the server's: they rest once no index has a job left to do
            before = None
            while before != (before := counts()):
                time.sleep(1.5)  # longer than an open graph's idle second
            return before

        folds, seals, merges = counts_at_rest()
        # enough to be sealed, and so merged, at once: the writes after it run beside its merge
        g.query("UNWIND range(10000, 14999) AS i CREATE (:V {i: i, e: vecf32([i, 0])})")
        expected |= {i: i for i in range(10000, 15000)}
        for i in range(0, 100, 10):
            self.write_each_kind(g, i, expected)
            self.assert_holds(g, expected)
        # what the last writes left is sealed for a query a second after them, and then merged too
        deadline = time.time() + 30
        while (jobs := counts_at_rest())[2] - merges != jobs[1] - seals or jobs[2] < merges + 2:
            assert time.time() < deadline
            self.assert_holds(g, expected)
        assert jobs[0] >= folds + 2
        self.assert_holds(g, expected)

    def write_each_kind(self, g, i, expected):
        # every kind of write to an indexed node, from i on; expected maps each i left to its x
        for write in [f"MATCH (n:V {{i: {i}}}) DELETE n",
                      f"MATCH (n:V {{i: {i + 2}}}) SET n.e = NULL",
                      f"MATCH (n:V {{i: {i + 4}}}) SET n.e = vecf32([1, 2, 3])",
                      f"MATCH (n:V {{i: {i + 6}}}) REMOVE n:V",
                      f"MATCH (n:V {{i: {i + 8}}}) SET n.e = vecf32([{i + 1000}, 0])",
                      f"CREATE (:V {{i: {i + 2000}, e: vecf32([{i + 2000}, 0])}})",
                      "CREATE (n:V {i: -1, e: vecf32([3000, 0])}) WITH n DELETE n"]:
            g.query(write)
        for gone in range(i, i + 8, 2):
            del expected[gone]
        expected[i + 8] = i + 1000
        expected[i + 2000] = i + 2000

    def assert_holds(self, g, expected):
        rows = g.ro_query("""CALL db.idx.vector.queryNodes('V', 'e', 10000, vecf32([0, 0]))
                             YIELD node, score RETURN node.i ORDER BY score""").result_set
        assert [i for i, in rows] == sorted(expected, key=expected.get)
