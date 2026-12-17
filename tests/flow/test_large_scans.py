import math
import random
from common import *

GRAPH_ID = "large_scans"

# Enough nodes and edges that a traverse spans many batches and moves from
# looking each endpoint's label up to reading the label once.
NODES = 3000
EDGES = 12000


class testLargeScans(FlowTestsBase):
    """Traversals and top-k sorts over many batches, against a model in Python"""

    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)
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
        g = self.db.select_graph(GRAPH_ID + "_mutating")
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

    def test05_top_k_is_a_prefix_of_the_full_sort(self):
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

    def test06_order_by_rand(self):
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

    def test07_passthrough_projection(self):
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
