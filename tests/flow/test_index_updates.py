import string
import time
import random
from common import *
from infra.clients import db_handle
from index_utils import *
from constraint_utils import create_mandatory_node_constraint
from checked_query import delete_graph, query, query_exception

GRAPH_ID = "G"
labels = ["label_a", "label_b"]
fields = ['unique', 'group', 'doubleval', 'intval', 'stringval']
groups = ["Group A", "Group B", "Group C","Group D", "Group E"]
node_ctr = 0


class testIndexUpdatesFlow(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
        cls.populate_graph()
        cls.build_indices()

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("index_lifecycle_checked")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    @classmethod
    def new_node(cls):
        return Node(labels = labels[node_ctr % 2],
                    properties = {'unique': node_ctr,
                                  'group': random.choice(groups),
                                  'doubleval': round(random.uniform(-1, 1), 2),
                                  'intval': random.randint(1, 10000),
                                  'stringval': ''.join(random.choice(string.ascii_lowercase) for x in range(6))})

    @classmethod
    def populate_graph(cls):
        global node_ctr
        nodes = []
        for i in range(1000):
            nodes.append(cls.new_node())
            node_ctr += 1
        nodes_str = [str(node) for node in nodes]
        cls.graph.query(f"CREATE {','.join(nodes_str)}")

    @classmethod
    def build_indices(cls):
        for field in fields:
            cls.graph.create_node_range_index('label_a', field)
            cls.graph.create_node_range_index('label_b', field)
        wait_for_indices_to_sync(cls.graph)

    # Validate that all properties are indexed
    def validate_indexed(self):
        for field in fields:
            resp = str(self.graph.explain(f"MATCH (a:label_a) WHERE a.{field} > 0 RETURN a"))
            assert 'Node By Index Scan' in resp

    # So long as 'unique' is not modified, label_a.unique will always be even and label_b.unique will always be odd
    def validate_unique(self):
        result = self.graph.query("MATCH (a:label_a) RETURN a.unique")
        # Remove the header
        result.result_set.pop(0)
        for val in result.result_set:
            assert int(float(val[0])) % 2 == 0

        result = self.graph.query("MATCH (b:label_b) RETURN b.unique")
        # Remove the header
        result.result_set.pop(0)
        for val in result.result_set:
            assert int(float(val[0])) % 2 == 1

    # The index scan ought to return identical results to a label scan over the same range of values.
    def validate_doubleval(self):
        for label in labels:
            resp = str(self.graph.explain(f"MATCH (a:{label}) WHERE a.doubleval < 100 RETURN a.doubleval ORDER BY a.doubleval"))
            assert 'Node By Index Scan' in resp
            indexed_result = self.graph.query("""MATCH (a:%s) WHERE a.doubleval < 100 RETURN a.doubleval ORDER BY a.doubleval""" % (label))
            scan_result = self.graph.query("""MATCH (a:%s) RETURN a.doubleval ORDER BY a.doubleval""" % (label))

            assert len(indexed_result.result_set) == len(scan_result.result_set)
            # Collect any elements between the two result sets that fail a string comparison
            # so that we may compare them as doubles (specifically, -0 and 0 should be considered equal)
            differences = [[i[0], j[0]] for i, j in zip(indexed_result.result_set, scan_result.result_set) if i != j]
            for pair in differences:
                assert float(pair[0]) == float(pair[1])

    # The intval property can be assessed similar to doubleval, but the result sets should be identical
    def validate_intval(self):
        for label in labels:
            resp = str(self.graph.explain(f"MATCH (a:{label}) WHERE a.intval > 0 RETURN a.intval ORDER BY a.intval"))
            assert 'Node By Index Scan' in resp
            indexed_result = self.graph.query(f"MATCH (a:{label}) WHERE a.intval > 0 RETURN a.intval ORDER BY a.intval")
            scan_result = self.graph.query(f"MATCH (a:{label}) RETURN a.intval ORDER BY a.intval")

            assert indexed_result.result_set == scan_result.result_set

    # Validate a series of premises to ensure that the graph has not been modified unexpectedly
    def validate_state(self):
        self.validate_unique()
        self.validate_indexed()
        self.validate_doubleval()
        self.validate_intval()

    # Modify a property, triggering updates to all nodes in two indices
    def test01_full_property_update(self):
        result = self.graph.query("MATCH (a) SET a.doubleval = a.doubleval + 1.1")
        assert result.properties_set == 1000
        # Verify that index scans still function and return correctly
        self.validate_state()

    # Modify a property, triggering updates to a subset of nodes in two indices
    def test02_partial_property_update(self):
        self.graph.query("MATCH (a) WHERE a.doubleval > 0 SET a.doubleval = a.doubleval + 1.1")
        # Verify that index scans still function and return correctly
        self.validate_state()

    #  Add 100 randomized nodes and validate indices
    def test03_node_creation(self):
        global node_ctr
        nodes = []
        for i in range(100):
            nodes.append(self.new_node())
            node_ctr += 1
        nodes_str = [str(node) for node in nodes]
        self.graph.query(f"CREATE {','.join(nodes_str)}")
        self.validate_state()

    # Delete every other node in first 100 and validate indices
    def test04_node_deletion(self):
        global node_ctr
        # Delete nodes one at a time
        for i in range(0, 100, 2):
            result = self.graph.query("MATCH (a) WHERE ID(a) = %d DELETE a" % (i))
            assert result.nodes_deleted == 1
            node_ctr -= 1
        self.validate_state()

        # Delete all nodes matching a filter
        result = self.graph.query("MATCH (a:label_a) WHERE a.group = 'Group A' DELETE a")
        assert result.nodes_deleted > 0
        self.validate_state()

    def test05_unindexed_property_update(self):
        # Add an unindexed property to all nodes.
        self.graph.query("MATCH (a) SET a.unindexed = 'unindexed'")

        # Retrieve a single node
        result = self.graph.query("MATCH (a) RETURN a.unique LIMIT 1")
        unique_prop = result.result_set[0][0]
        query = f"""MATCH (a {{unique: {unique_prop} }}) SET a.unindexed = 5, a.unique = {unique_prop} RETURN a.unindexed, a.unique"""
        result = self.graph.query(query)
        expected_result = [[5, unique_prop]]
        assert result.result_set == expected_result
        assert result.properties_set == 1

    # Validate that after deleting an indexed property, that property can no longer be found in the index.
    def test06_remove_indexed_prop(self):
        # Create a new node with a single indexed property
        query = """CREATE (:NEW {v: 5})"""
        result = self.graph.query(query)
        assert result.properties_set == 1
        assert result.labels_added == 1
        create_node_range_index(self.graph, 'NEW', 'v', sync=True)

        # Delete the entity's property
        query = """MATCH (a:NEW {v: 5}) SET a.v = NULL"""
        result = self.graph.query(query)
        assert result.properties_set == 0
        assert result.properties_removed == 1

        # Query the index for the entity
        query = """MATCH (a:NEW {v: 5}) RETURN a"""
        plan = str(self.graph.explain(query))
        assert "Node By Index Scan" in plan
        result = self.graph.query(query)
        # No entities should be returned
        expected_result = []
        assert result.result_set == expected_result

    # Validate that when a label has both exact-match and full-text indexes
    # on different properties, an update operation checks all indexes to
    # determine whether they must be updated.
    # This is necessary because either one of the indexes may not track the
    # property being updated, but that does not guarantee that the other
    # index does not track the property.
    def test07_update_property_only_on_fulltext_index(self):
        # Remove the exact-match index on a property
        drop_node_range_index(self.graph, 'label_a', 'group')

        # Add a full-text index on the property
        result = create_node_fulltext_index(self.graph, 'label_a', 'group', sync=True)
        assert result.indices_created == 1

        # Modify the values of the property
        result = self.graph.query("MATCH (a:label_a) WHERE a.group = 'Group C' SET a.group = 'Group NEW'")
        modified_count = result.properties_set
        assert modified_count > 0

        # Validate that the full-text index reflects the update
        result = self.graph.query("CALL db.idx.fulltext.queryNodes('label_a', 'Group NEW')")
        assert len(result.result_set) == modified_count

        # Validate that the previous value has been removed
        result = self.graph.query("CALL db.idx.fulltext.queryNodes('label_a', 'Group C')")
        assert len(result.result_set) == 0

    # A query that fails *after* an inner Commit already published index documents
    # must leave nothing behind: the rollback discards the entities those documents
    # point at, and `get_indexed_nodes` does not validate ids against the reader's
    # snapshot, so a leftover document surfaces as a phantom row.
    def test08_failed_create_leaves_no_index_entry(self):
        create_node_range_index(self.graph, 'RB', 'v', sync=True)

        # Fails on the division, i.e. after the CREATE has been committed and its
        # index document published by the nested Commit.
        try:
            self.graph.query(
                "CREATE (n:RB {v: 1}) WITH n UNWIND [1, 0] AS d RETURN n.v / d")
            assert False
        except ResponseError as e:
            assert "Division by zero" in str(e)

        # The node itself is rolled back ...
        result = self.graph.query("MATCH (n:RB) RETURN count(n)")
        assert result.result_set[0][0] == 0

        # ... and so is its index document (an index scan must not find a phantom).
        result = self.graph.query("MATCH (n:RB) WHERE n.v = 1 RETURN count(n)")
        assert result.result_set[0][0] == 0

    # The undo for a failed *update* must restore the previous document, not delete
    # it: the entity still exists with its old value, so deleting would drop a live
    # entity out of the index and cause silent false negatives.
    def test09_failed_update_restores_previous_index_entry(self):
        create_node_range_index(self.graph, 'RBU', 'v', sync=True)
        self.graph.query("CREATE (:RBU {v: 10})")

        result = self.graph.query("MATCH (n:RBU) WHERE n.v = 10 RETURN count(n)")
        assert result.result_set[0][0] == 1

        try:
            self.graph.query(
                """MATCH (n:RBU) WHERE n.v = 10 SET n.v = 20
                   WITH n UNWIND [1, 0] AS d RETURN n.v / d""")
            assert False
        except ResponseError as e:
            assert "Division by zero" in str(e)

        # The old value is still indexed ...
        result = self.graph.query("MATCH (n:RBU) WHERE n.v = 10 RETURN count(n)")
        assert result.result_set[0][0] == 1

        # ... the rolled-back new value is not ...
        result = self.graph.query("MATCH (n:RBU) WHERE n.v = 20 RETURN count(n)")
        assert result.result_set[0][0] == 0

        # ... and the graph agrees with the index.
        result = self.graph.query("MATCH (n:RBU) RETURN n.v")
        assert result.result_set == [[10]]

    # An index scan above a nested Commit must see what an earlier part of the same
    # query wrote (read-your-own-writes across a write -> read boundary).
    def test10_index_scan_sees_earlier_subquery_writes(self):
        create_node_range_index(self.graph, 'RYOW', 'v', sync=True)

        # The MATCH is served by a Node By Index Scan above the Commit that created
        # the node, so it only yields a row if that write is visible to the index.
        result = self.graph.query(
            """CREATE (n:RYOW {v: 77}) WITH n
               MATCH (m:RYOW) WHERE m.v = 77 CREATE (:RYOW {v: 78})""")
        assert result.nodes_created == 2

        result = self.graph.query("MATCH (n:RYOW) WHERE n.v = 78 RETURN count(n)")
        assert result.result_set[0][0] == 1

    # A query that publishes index documents and then fails must not disturb a
    # background index population running over the same graph version.
    #
    # The undo path resyncs the *published* version's index while the populate worker
    # is reading that same version. While the undo took a *mutable* borrow of it, the
    # two collided — `atomic_refcell` reports that by panicking, so the module died on
    # the first failing write (verified against the pre-fix build).
    def test11_failed_write_during_index_population(self):
        g = self.db.select_graph('idx_pop_race')
        g.query("UNWIND range(1, 20000) AS i CREATE (:PopRace {v: i})")
        # Returns as soon as the spec exists; population continues in the background.
        create_node_range_index(g, 'PopRace', 'v', sync=False)

        # Hammer failing writes while the index is still building. Each one publishes
        # a document in its inner Commit, then fails, which invokes the undo.
        for _ in range(300):
            try:
                g.query("CREATE (n:PopRace {v: -1}) WITH n UNWIND [1, 0] AS d RETURN 1/d")
                assert False
            except ResponseError as e:
                assert "Division by zero" in str(e)
            status = g.ro_query(
                "CALL db.indexes() YIELD status RETURN status").result_set
            if status and status[0][0] == 'OPERATIONAL':
                break

        # The server survived and the population completed.
        wait_for_indices_to_sync(g)

        # The index holds exactly the committed nodes: no phantom document for the
        # rolled-back `v: -1`, and nothing dropped by the resync either.
        result = g.query("MATCH (n:PopRace) WHERE n.v = -1 RETURN count(n)")
        assert result.result_set[0][0] == 0
        result = g.query("MATCH (n:PopRace) WHERE n.v > 0 RETURN count(n)")
        assert result.result_set[0][0] == 20000
        g.delete()

    # Rolling back a failed query must restore the edge index exactly, also when the
    # query reused an edge id for an edge with other endpoints. Edge documents are
    # keyed by (src, dst, id): re-adding the committed edge's document is not enough,
    # the one published under the rolled-back endpoints must be deleted too, or the
    # index scan returns a phantom relationship.
    # https://github.com/FalkorDB/FalkorDB/issues/2781
    def test12_failed_edge_id_reuse_leaves_no_index_entry(self):
        g = self.db.select_graph('edge_id_reuse')
        g.query("""CREATE (:A {n: 'a'})-[:R {w: 1}]->(:B {n: 'b'}),
                          (:C {n: 'c'}), (:D {n: 'd'})""")
        create_edge_range_index(g, 'R', 'w', sync=True)

        # The first Commit deletes edge 0 and frees its id, the second reuses it for
        # c->d and publishes that document, then the division fails the query.
        try:
            g.query("""MATCH ()-[r:R]->() DELETE r
                       WITH 1 AS x
                       MATCH (c:C), (d:D) CREATE (c)-[:R {w: 1}]->(d)
                       WITH 1 AS x
                       RETURN 1 / 0""")
            assert False
        except ResponseError as e:
            assert "Division by zero" in str(e)

        expected = [['a', 0, 'b']]
        # the index scan sees only the committed edge ...
        query = "MATCH (s)-[r:R]->(t) WHERE r.w = 1 RETURN s.n, id(r), t.n"
        plan = str(g.explain(query))
        assert "Edge By Index Scan" in plan
        assert g.query(query).result_set == expected

        # ... as a full scan does
        query = "MATCH (s)-[r:R]->(t) WHERE r.w + 0 = 1 RETURN s.n, id(r), t.n"
        assert "Edge By Index Scan" not in str(g.explain(query))
        assert g.query(query).result_set == expected

        # the id reused by an edge of another type, between the same endpoints:
        # the committed R document stays, the S one is deleted
        create_edge_range_index(g, 'S', 'w', sync=True)
        try:
            g.query("""MATCH ()-[r:R]->() DELETE r
                       WITH 1 AS x
                       MATCH (a:A), (b:B) CREATE (a)-[:S {w: 1}]->(b)
                       WITH 1 AS x
                       RETURN 1 / 0""")
            assert False
        except ResponseError as e:
            assert "Division by zero" in str(e)

        query = "MATCH (s)-[r:R]->(t) WHERE r.w = 1 RETURN s.n, id(r), t.n"
        assert g.query(query).result_set == expected
        query = "MATCH (s)-[r:S]->(t) WHERE r.w = 1 RETURN s.n, id(r), t.n"
        assert "Edge By Index Scan" in str(g.explain(query))
        assert g.query(query).result_set == []

        # the replacement edge is deleted again by the segment that then fails: the
        # failure comes from the Commit itself, before that deletion is published,
        # so the rollback must still know the key the replacement was published under
        create_mandatory_node_constraint(g, 'K', 'q', sync=True)
        try:
            g.query("""MATCH ()-[r:R]->() DELETE r
                       WITH 1 AS x
                       MATCH (c:C), (d:D) CREATE (c)-[:R {w: 1}]->(d)
                       WITH 1 AS x
                       MATCH ()-[r:R]->() DELETE r
                       CREATE (:K)""")
            assert False
        except ResponseError as e:
            assert "mandatory constraint violation" in str(e)

        query = "MATCH (s)-[r:R]->(t) WHERE r.w = 1 RETURN s.n, id(r), t.n"
        assert "Edge By Index Scan" in str(g.explain(query))
        assert g.query(query).result_set == expected

    def _build_while_writing(self, g, acked, create):
        # Starts the build once the writer has had a mutation acknowledged, polls until the index is
        # operational, and returns how many mutations were acknowledged while the build was still
        # running. `acked` holds the time each one was acknowledged. A build only goes from
        # building to operational, so a poll issued at time t that finds it still building shows it
        # was building at every time up to t: a mutation acknowledged by then committed during the
        # build, not before CREATE INDEX returned and not in the sleep after the build finished.
        deadline = time.monotonic() + 60
        while not acked:
            assert time.monotonic() < deadline, "the writer made no progress"
            time.sleep(0.01)
        create()
        created = time.monotonic()
        still_building = created
        q = "CALL db.indexes() YIELD status WHERE status <> 'OPERATIONAL' RETURN count(1)"
        deadline = created + 300
        while True:
            polled = time.monotonic()
            if g.ro_query(q).result_set[0][0] == 0:
                break
            still_building = polled
            assert polled < deadline, "the index was not operational in 300 s"
            time.sleep(0.005)
        return sum(1 for t in list(acked) if created < t <= still_building)

    def test14_concurrent_writes_during_index_population(self):
        # Writes that race background index population must not leave stale
        # documents: population reads the committed graph, while a writer
        # publishes its documents before its commit, so a batch in between used
        # to overwrite the writer's newer document with the old value.
        import threading
        g = self.db.select_graph('idx_pop_writes')
        # Large enough that the build outlasts several of the writer's statements.
        n = 2000000
        g.query("UNWIND range(0, $n - 1) AS k CREATE (:PW {k: k, v: 0})", {'n': n})

        overlapped = 0
        for _ in range(3):
            stop = threading.Event()
            errors = []
            acked = []

            def writer():
                try:
                    # own client: redis connections are not shared across threads
                    wg = db_handle(self.env.host, self.env.port).select_graph('idx_pop_writes')
                    i = 0
                    while not stop.is_set():
                        # a fixed key space and a few distinct values keep the
                        # dataset and the index the same size in every round
                        wg.query("MATCH (n:PW) WHERE id(n) = $id SET n.v = (n.v + 1) % 8", {'id': (i * 7919) % n})
                        acked.append(time.monotonic())
                        k = i % 1000
                        wg.query("MATCH (n:PW {k: $k}) DELETE n", {'k': k})
                        acked.append(time.monotonic())
                        wg.query("CREATE (:PW {k: $k, v: 0})", {'k': k})
                        acked.append(time.monotonic())
                        i += 1
                except Exception as e:
                    errors.append(e)

            t = threading.Thread(target=writer)
            t.start()
            try:
                overlapped += self._build_while_writing(
                    g, acked, lambda: create_node_range_index(g, 'PW', 'v'))
            finally:
                stop.set()
                t.join(timeout=60)
            assert not t.is_alive(), "writer thread did not stop"
            assert errors == []

            # every value's index count agrees with a label scan
            for v, expected in g.ro_query(
                    "MATCH (n:PW) RETURN n.v, count(n) ORDER BY n.v").result_set:
                q = "MATCH (n:PW) WHERE n.v = $v RETURN count(n)"
                assert "Node By Index Scan" in str(g.explain(q, {'v': v}))
                actual = g.ro_query(q, {'v': v}).result_set[0][0]
                assert actual == expected, f"v = {v}"

            g.query("DROP INDEX FOR (n:PW) ON (n.v)")
        # Without it the rounds above could all have run before or after the build.
        assert overlapped > 0, "no write was acknowledged during a build"
        g.delete()

    def test15_concurrent_edge_writes_during_index_population(self):
        # The edge counterpart of test12: edge population resumes from
        # (src, dst, edge id) cursors, and a deleted edge's id is reused by a
        # later CREATE, so a stale or resurrected document is easy to leave.
        import threading
        g = self.db.select_graph('idx_pop_edge_writes')
        # Two nodes and many edges between them: the edge build is what has to outlast the writer.
        n = 4000000
        g.query("CREATE (a:PE), (b:PE) WITH a, b UNWIND range(0, $n - 1) AS k CREATE (a)-[:PR {k: k, v: 0}]->(b)", {'n': n})

        overlapped = 0
        for _ in range(3):
            stop = threading.Event()
            errors = []
            acked = []

            def writer():
                try:
                    wg = db_handle(self.env.host, self.env.port).select_graph('idx_pop_edge_writes')
                    i = 0
                    while not stop.is_set():
                        wg.query("MATCH ()-[r:PR]->() WHERE id(r) = $id SET r.v = (r.v + 1) % 8", {'id': (i * 7919) % n})
                        acked.append(time.monotonic())
                        k = i % 1000
                        wg.query("MATCH ()-[r:PR {k: $k}]->() DELETE r", {'k': k})
                        acked.append(time.monotonic())
                        wg.query("CREATE (:PE)-[:PR {k: $k, v: 0}]->(:PE)", {'k': k})
                        acked.append(time.monotonic())
                        i += 1
                except Exception as e:
                    errors.append(e)

            t = threading.Thread(target=writer)
            t.start()
            try:
                overlapped += self._build_while_writing(
                    g, acked, lambda: create_edge_range_index(g, 'PR', 'v'))
            finally:
                stop.set()
                t.join(timeout=60)
            assert not t.is_alive(), "writer thread did not stop"
            assert errors == []

            # every value's index count agrees with an edge scan
            for v, expected in g.ro_query(
                    "MATCH ()-[r:PR]->() RETURN r.v, count(r) ORDER BY r.v").result_set:
                q = "MATCH ()-[r:PR]->() WHERE r.v = $v RETURN count(r)"
                assert "Edge By Index Scan" in str(g.explain(q, {'v': v}))
                actual = g.ro_query(q, {'v': v}).result_set[0][0]
                assert actual == expected, f"v = {v}"

            drop_edge_range_index(g, 'PR', 'v')
        assert overlapped > 0, "no write was acknowledged during a build"
        g.delete()

    def test16_index_scan_sees_attributes_set_earlier_in_the_query(self):
        # An index holds committed values, so a scan beginning after a SET of the same query must
        # still find the entity by its new value, as a label scan does: MERGE must match it rather
        # than create a duplicate. Each shape is compared with the same data and no index.
        def run(name, indexed, create, setup_index, queries):
            g = self.db.select_graph(name)
            if indexed:
                setup_index(g)
            g.query(create)
            results = [g.query(q).result_set for q in queries]
            g.delete()
            return results

        node_queries = [
            "MATCH (n:PS) SET n.v = 5 MERGE (m:PS {v: 5}) RETURN count(m)",
            "MATCH (n:PS) RETURN count(n)",
            "MATCH (n:PS) SET n.v = date('2020-01-01') MERGE (m:PS {v: date('2020-01-01')}) RETURN count(m)",
            "MATCH (n:PS) RETURN count(n)",
            "MATCH (n:PS) SET n.v = 7 WITH n MATCH (m:PS) WHERE m.v = 7 RETURN count(m)",
            "MATCH (n:PS) SET n.v = 'x' WITH n MATCH (m:PS) WHERE m.v = 'x' RETURN count(m)",
        ]
        make = lambda g: create_node_range_index(g, 'PS', 'v', sync=True)
        data = "CREATE (:PS {v: 0})"
        expected = run('pending_scan_truth', False, data, make, node_queries)
        actual = run('pending_scan_index', True, data, make, node_queries)
        assert actual == expected
        assert expected[0] == [[1]]
        assert expected[1] == [[1]]

        edge_queries = [
            "MATCH ()-[r:PR]->() SET r.v = 5 WITH r MATCH ()-[m:PR]->() WHERE m.v = 5 RETURN count(m)",
            "MATCH (a)-[r:PR]->(b) SET r.v = 7 MERGE (a)-[m:PR {v: 7}]->(b) RETURN count(m)",
            "MATCH ()-[r:PR]->() RETURN count(r)",
        ]
        make = lambda g: create_edge_range_index(g, 'PR', 'v', sync=True)
        data = "CREATE (:PE)-[:PR {v: 0}]->(:PE)"
        expected = run('pending_edge_scan_truth', False, data, make, edge_queries)
        actual = run('pending_edge_scan_index', True, data, make, edge_queries)
        assert actual == expected
        assert expected[2] == [[1]]

    def test20_merge_after_set_enumerates_only_the_columns_it_scans(self):
        # A node SET earlier in the query is re-offered to a later MERGE's index scan only when the
        # scan looks it up by an attribute that was written: its committed value there is stale.
        # A write to another indexed attribute leaves the lookup right, and re-offering every such
        # node to every MERGE row made the batch quadratic.
        n = 50
        queries = [
            f"UNWIND range(1, {n}) AS i MATCH (n:PK {{id: i}}) SET n.v = n.v + 1 "
            "MERGE (m:PK {id: i}) RETURN count(m), sum(m.v)",
            "MATCH (n:PK {id: 1}) SET n.id = 100 MERGE (m:PK {id: 100}) RETURN count(m)",
            "MATCH (n:PK) RETURN count(n), sum(n.v)",
        ]
        data = f"UNWIND range(1, {n}) AS i CREATE (:PK {{id: i, v: 0}})"
        results = []
        for indexed in (False, True):
            g = self.db.select_graph(f'merge_after_set_{indexed}')
            if indexed:
                create_node_range_index(g, 'PK', 'id', sync=True)
                create_node_range_index(g, 'PK', 'v', sync=True)
            g.query(data)
            if indexed:
                # One record per MERGE row, not one per row per updated node.
                pending = g.profile(queries[0]).collect_operations("Include Pending")
                assert [op.records_produced for op in pending] == [n]
            else:
                g.query(queries[0])
            results.append([g.query(q).result_set for q in queries])
            g.delete()
        assert results[1] == results[0]
        # No MERGE created a node: each matched the one SET before it.
        assert results[0][2][0][0] == n

    def test19_distance_type_error_survives_a_null_operand(self):
        # A NULL or missing operand makes `distance()` null, but the other operand's type error
        # is raised first, with or without an index: an integer centre over a missing property,
        # and an integer property under a NULL centre, on nodes and on edges.
        cases = [
            ("MATCH (n:PN) WHERE distance(n.loc, 5) < 100 RETURN count(n)",
             "CREATE (:PN {x: 1})", 'node'),
            ("MATCH (n:PN) WHERE distance(n.loc, null) < 100 RETURN count(n)",
             "CREATE (:PN {loc: 1})", 'node'),
            ("MATCH ()-[r:PN]->() WHERE distance(r.loc, 5) < 100 RETURN count(r)",
             "CREATE (:PE)-[:PN {x: 1}]->(:PE)", 'edge'),
            ("MATCH ()-[r:PN]->() WHERE distance(r.loc, null) < 100 RETURN count(r)",
             "CREATE (:PE)-[:PN {loc: 1}]->(:PE)", 'edge'),
            # A NULL or non-numeric radius selects nothing too, and must not hide an integer
            # property's error either.
            ("MATCH (n:PN) WHERE distance(n.loc, point({latitude: 0, longitude: 0})) < null "
             "RETURN count(n)", "CREATE (:PN {loc: 1})", 'node'),
            ("CYPHER radius=null MATCH (n:PN) WHERE "
             "distance(n.loc, point({latitude: 0, longitude: 0})) < $radius RETURN count(n)",
             "CREATE (:PN {loc: 1})", 'node'),
            ("MATCH (n:PN) WHERE distance(n.loc, point({latitude: 0, longitude: 0})) < 'x' "
             "RETURN count(n)", "CREATE (:PN {loc: 1})", 'node'),
            ("CYPHER radius=null MATCH ()-[r:PN]->() WHERE "
             "distance(r.loc, point({latitude: 0, longitude: 0})) < $radius RETURN count(r)",
             "CREATE (:PE)-[:PN {loc: 1}]->(:PE)", 'edge'),
            ("MATCH ()-[r:PN]->() WHERE distance(r.loc, point({latitude: 0, longitude: 0})) < 'x' "
             "RETURN count(r)", "CREATE (:PE)-[:PN {loc: 1}]->(:PE)", 'edge'),
        ]
        for i, (query, data, kind) in enumerate(cases):
            outcomes = []
            for indexed in (False, True):
                g = self.db.select_graph(f'distance_null_{i}_{indexed}')
                if indexed:
                    make = create_node_range_index if kind == 'node' else create_edge_range_index
                    make(g, 'PN', 'loc', sync=True)
                g.query(data)
                try:
                    outcomes.append(g.query(query).result_set)
                except ResponseError as e:
                    outcomes.append(str(e))
                g.delete()
            assert "Type mismatch" in str(outcomes[0]), query
            assert outcomes[1] == outcomes[0], query

    def test18_edge_scan_keeps_a_raising_conjunct_and_staged_sets(self):
        # The edge counterpart of test17's array case, and a staged SET of an unindexed attribute
        # beside a MERGE on the indexed one: same answers as without indexes.
        def outcome(name, indexed, data, query):
            g = self.db.select_graph(name)
            if indexed:
                create_edge_range_index(g, 'PX', 'v')
                create_edge_range_index(g, 'PX', 'a', sync=True)
                create_node_range_index(g, 'PM', 'id', sync=True)
            g.query(data)
            try:
                result = g.query(query).result_set
            except ResponseError as e:
                result = str(e)
            g.delete()
            return result

        data = "CREATE (:PE)-[:PX {a: 3}]->(:PE), (:PE)-[:PX {v: date('2020-01-01'), a: []}]->(:PE)"
        query = "MATCH ()-[r:PX]->() WHERE r.v = date('2020-01-01') AND 1 IN r.a RETURN count(r)"
        expected = outcome('edge_array_truth', False, data, query)
        assert "Type mismatch" in str(expected)
        assert outcome('edge_array_index', True, data, query) == expected

        data = "UNWIND range(0, 49) AS i CREATE (:PM {id: i})"
        query = ("UNWIND range(0, 49) AS i MATCH (n:PM {id: i}) SET n.scratch = i "
                 "MERGE (m:PM {id: i}) RETURN count(m)")
        expected = outcome('merge_scratch_truth', False, data, query)
        assert expected == [[50]]
        assert outcome('merge_scratch_index', True, data, query) == expected

    def test17_invalid_distance_operand_raises_on_an_indexed_scan(self):
        # A property `distance()` rejects must reach the filter that raises the type error, as it
        # does without an index, even when another predicate of the query is answered by a scan
        # that checks it itself (a date is not answered by an index lookup).
        query = ("MATCH (n:PD) WHERE n.v = date('2020-01-01') "
                 "AND distance(n.loc, point({latitude: 0, longitude: 0})) < 100 RETURN count(n)")
        data = "CREATE (:PD {v: date('2020-01-01'), loc: 1})"

        def outcome(name, indexed):
            g = self.db.select_graph(name)
            if indexed:
                create_node_range_index(g, 'PD', 'v')
                create_node_range_index(g, 'PD', 'loc', sync=True)
                create_node_range_index(g, 'PD', 'a', sync=True)
            g.query(data)
            try:
                result = g.query(query).result_set
            except ResponseError as e:
                result = str(e)
            g.delete()
            return result

        expected = outcome('distance_operand_truth', False)
        assert "Type mismatch" in str(expected)
        assert outcome('distance_operand_index', True) == expected

        # A row the scan's own predicate rejects (here a missing `v`) must not hide another
        # conjunct's error: `1 IN n.a` over a property that is not a list is a type error.
        query = ("MATCH (n:PD) WHERE n.v = date('2020-01-01') AND 1 IN n.a RETURN count(n)")
        data = "CREATE (:PD {a: 3}), (:PD {v: date('2020-01-01'), a: []})"
        expected = outcome('array_operand_truth', False)
        assert "Type mismatch" in str(expected)
        assert outcome('array_operand_index', True) == expected

    # Index creation and node mutations over 100000 nodes, checking node IDs and plan step counts. Every query goes through checked_query.query, which also runs reads on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_index(self):
        res = query(self.checked_graph,
            "UNWIND range(1, 100000) AS x CREATE (n:Node {vi: x, vs: tostring(x)})",
            write=True,
        )
        assert res.nodes_created == 100000

        res = query(self.checked_graph, "MATCH (n:Node {vi: 5}) RETURN n")
        assert res.result_set == [
            [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
        ]

        query(self.checked_graph, "CREATE INDEX FOR (n:Node) ON (n.vi, n.vs)", write=True)

        wait_for_indices_to_sync(self.checked_graph)

        res = query(self.checked_graph, "MATCH (n:Node {vi: 5}) RETURN n", steps=2)
        assert res.result_set == [
            [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
        ]

        res = query(self.checked_graph, "MATCH (n:Node {vs: '5'}) RETURN n", steps=2)
        assert res.result_set == [
            [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
        ]

        res = query(self.checked_graph, "MATCH (n:Node {vi: 5}) SET n.vi = 0", write=True)
        assert res.properties_set == 1

        res = query(self.checked_graph, "MATCH (n:Node {vi: 5}) RETURN n")
        assert res.result_set == []

        res = query(self.checked_graph, "MATCH (n:Node {vi: 0}) RETURN n")
        assert res.result_set == [
            [Node(4, labels=["Node"], properties={"vi": 0, "vs": "5"})]
        ]

        res = query(self.checked_graph, "MATCH (n:Node {vi: 0}) REMOVE n:Node", write=True)

        res = query(self.checked_graph, "MATCH (n:Node {vi: 0}) RETURN n")
        assert res.result_set == []

        res = query(self.checked_graph, "MATCH (n {vi: 0}) SET n:Node", write=True)

        res = query(self.checked_graph, "MATCH (n:Node {vi: 0}) RETURN n")
        assert res.result_set == [
            [Node(4, labels=["Node"], properties={"vi": 0, "vs": "5"})]
        ]

        res = query(self.checked_graph, "MATCH (n:Node {vi: 0}) DELETE n", write=True)
        assert res.nodes_deleted == 1

        res = query(self.checked_graph, "MATCH (n:Node {vi: 0}) RETURN n")
        assert res.result_set == []

        res = query(self.checked_graph, "CREATE (n:Node {vi: 5, vs: '5'})", write=True)
        assert res.nodes_created == 1

        res = query(self.checked_graph, "MATCH (n:Node {vi: 5}) RETURN n")
        assert res.result_set == [
            [Node(4, labels=["Node"], properties={"vi": 5, "vs": "5"})]
        ]

        query(self.checked_graph, "DROP INDEX FOR (n:Node) ON (n.vi, n.vs)", write=True)


class testNativeOnlyFeedFlow(FlowTestsBase):
    # The native index is the only Range index, so nothing may also feed Range fields to
    # RediSearch: not a write, not the build after CREATE INDEX, not the build after an RDB load.
    # `indices_sz_mb` in GRAPH.MEMORY USAGE is what makes those feeds visible from a client:
    # RediSearch's own memory plus the native columns, which cost several times less than a
    # RediSearch copy of the same entries.
    @classmethod
    def setup_class(cls):
        # enableDebugCommand: the test reloads via DEBUG RELOAD, which redis refuses by default.
        cls.env, cls.db = Env(enableDebugCommand=True)

    def test01_native_only_build_feeds_no_range_fields_to_redisearch(self):
        key = 'native_only_feed'
        g = self.db.select_graph(key)

        def indices_mb():
            res = self.env.getConnection().execute_command("GRAPH.MEMORY", "USAGE", key)
            fields = [f.decode() if isinstance(f, bytes) else f for f in res[0::2]]
            return res[2 * fields.index('indices_sz_mb') + 1]

        # Writes: the indexes exist before the data, so every entry arrives through the per-write
        # feed and none through a build.
        create_node_range_index(g, 'NF', 'v', sync=True)
        create_edge_range_index(g, 'RF', 'w', sync=True)

        g.query("UNWIND range(1, 50000) AS i CREATE (:NF {v: i})")
        after_nodes = indices_mb()
        g.query("UNWIND range(1, 50000) AS i CREATE ()-[:RF {w: i}]->()")
        after_writes = indices_mb()

        # The indexes the writes filled, and those a build fills below: each must still be one the
        # planner uses and that answers.
        written = [("MATCH (n:NF) WHERE n.v = 7 RETURN n.v", "Node By Index Scan"),
                   ("MATCH ()-[r:RF]->() WHERE r.w = 7 RETURN r.w", "Edge By Index Scan")]
        built = [("MATCH (n:NB) WHERE n.v = 7 RETURN n.v", "Node By Index Scan"),
                 ("MATCH ()-[r:RB]->() WHERE r.w = 7 RETURN r.w", "Edge By Index Scan")]

        def answers(queries):
            for q, scan in queries:
                assert scan in str(g.explain(q))
                assert g.query(q).result_set == [[7]]

        answers(written)

        # A predicate the native index does not answer is answered by a scan, not an error: a union
        # with a member on an attribute that has no index (`u`, set on one node, so the member
        # selects something). The native index does serve a union with a range member on its own
        # attribute (`n.v = 1 OR n.v > 7`), so that shape would not reach the scan.
        g.query("MATCH (n:NF {v: 7}) SET n.u = 3")
        declined = "MATCH (n:NF) WHERE n.v = 1 OR n.u = 3 RETURN count(n)"
        assert "Node By Label Scan" in str(g.explain(declined))
        assert g.query(declined).result_set == [[2]]

        # The build after CREATE INDEX: the data exists before the indexes.
        g.query("UNWIND range(1, 50000) AS i CREATE (:NB {v: i})")
        g.query("UNWIND range(1, 50000) AS i CREATE ()-[:RB {w: i}]->()")
        create_node_range_index(g, 'NB', 'v')
        create_edge_range_index(g, 'RB', 'w')
        # The build runs in the background; it has to finish before the reading shows it.
        wait_for_indices_to_sync(g, timeout=300)
        after_build = indices_mb()

        # The build after an RDB load.
        self.env.dumpAndReload()
        after_reload = indices_mb()

        # Only the native columns: an entry takes at most 16 bytes in its page and the
        # branches above it under one more, so 32 is a ceiling with room to spare; the fixed
        # cost is under 1 MiB, and the reading truncates to whole MiB. A RediSearch copy is
        # 3.5x to 5x this bound at each step (7, 18, 36 and 36 MiB against 2, 4, 7 and 7).
        def native_mb(entries):
            return entries * 32 // (1 << 20) + 1

        assert after_nodes <= native_mb(50000)
        assert after_writes <= native_mb(100000)
        assert after_build <= native_mb(200000)
        assert after_reload <= native_mb(200000)
        # Both builds, and the reload of what the writes filled, still leave an index the planner
        # uses and that answers.
        answers(written + built)

        # Filtering is per field, not per index: a label with both kinds keeps its Fulltext half,
        # whether its document came from a write (NFT) or a build (NFB), and after a reload.
        create_node_fulltext_index(g, 'NFT', 't', sync=True)
        create_node_range_index(g, 'NFT', 'v', sync=True)
        g.query("CREATE (:NFT {t: 'needle', v: 1})")
        g.query("CREATE (:NFB {t: 'needle', v: 2})")
        create_node_fulltext_index(g, 'NFB', 't', sync=True)
        create_node_range_index(g, 'NFB', 'v', sync=True)
        for reload in [False, True]:
            if reload:
                self.env.dumpAndReload()
            for label, v in [('NFT', 1), ('NFB', 2)]:
                q = f"CALL db.idx.fulltext.queryNodes('{label}', 'needle') YIELD node RETURN node.v"
                assert g.query(q).result_set == [[v]]

        # Removing the Fulltext value: with its Range field served natively, the entity's document
        # is left with no fields, and replacing the old document with that empty one is what takes
        # the old text out of RediSearch. Skipping empty documents would leave `needle` findable.
        create_edge_fulltext_index(g, 'EFT', 't', sync=True)
        create_edge_range_index(g, 'EFT', 'w', sync=True)
        g.query("CREATE ()-[:EFT {t: 'needle', w: 1}]->()")
        node_q = "CALL db.idx.fulltext.queryNodes('NFT', 'needle') YIELD node RETURN node.v"
        edge_q = ("CALL db.idx.fulltext.queryRelationships('EFT', 'needle') YIELD relationship "
                  "RETURN relationship.w")
        assert g.query(edge_q).result_set == [[1]]
        g.query("MATCH (n:NFT) SET n.t = null")
        g.query("MATCH ()-[r:EFT]->() SET r.t = null")
        assert g.query(node_q).result_set == []
        assert g.query(edge_q).result_set == []
        g.delete()
