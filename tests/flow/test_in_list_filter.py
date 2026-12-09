from common import *

GRAPH_ID = "in_list_filter"


class testInListFilter():
    """`x IN $list` over a long parameter list is a hashed lookup. It must
    answer exactly as the linear scan does, including NULL and type rules."""

    def __init__(self):
        self.env, self.db = Env()
        self.graph = self.db.select_graph(GRAPH_ID)

    def tearDown(self):
        self.graph.delete()

    def probe(self, ls, values):
        """`v IN $ls` for each probe, in order."""
        q = "UNWIND range(0, size($vs) - 1) AS i RETURN $vs[i] IN $ls ORDER BY i"
        return [r[0] for r in self.graph.query(q, {'ls': ls, 'vs': values}).result_set]

    def test01_strings(self):
        short = ['a', 'b', 'c']
        long = short + ['pad%d' % i for i in range(40)]
        probes = ['a', 'zzz', 5, 1.0, None, True]
        want = [True, False, False, False, None, False]
        self.env.assertEquals(self.probe(short, probes), want)
        self.env.assertEquals(self.probe(long, probes), want)

    def test02_null_member_turns_a_miss_into_null(self):
        short = ['a', None]
        long = short + ['pad%d' % i for i in range(40)]
        probes = ['a', 'zzz', 5, None]
        want = [True, None, False, None]
        self.env.assertEquals(self.probe(short, probes)[:2], want[:2])
        self.env.assertEquals(self.probe(long, probes)[:2], want[:2])
        # a probe of another type goes the linear way, hashed or not
        self.env.assertEquals(self.probe(long, probes), self.probe(short, probes))

    def test03_ints(self):
        short = [1, 2, 3]
        long = short + list(range(100, 140))
        probes = [1, 7, 2.0, 2.5, 'x', None, True]
        self.env.assertEquals(self.probe(long, probes), self.probe(short, probes))
        self.env.assertEquals(self.probe(long, [1, 7, 139]), [True, False, True])

    def test04_int_list_with_null(self):
        long = [None] + list(range(40))
        self.env.assertEquals(self.probe(long, [3, 99]), [True, None])

    def test05_mixed_and_float_lists_keep_cypher_equality(self):
        long = [1.0, 'x'] + list(range(100, 140))
        self.env.assertEquals(self.probe(long, [1, 'x', 100, 'y', 1.0]),
                              [True, True, True, False, True])
        nested = [[1, None]] + list(range(40))
        self.env.assertEquals(self.probe(nested, [[1, None], [2, 2]]),
                              self.probe(nested[:1], [[1, None], [2, 2]]))

    def test06_filter_with_another_predicate(self):
        self.graph.query("UNWIND range(0, 99) AS i CREATE (:F {k: 'key' + toString(i), x: i})")
        ls = ['key%d' % i for i in range(60)]
        q = "MATCH (n:F) WHERE n.k IN $ls AND n.x IS NOT NULL RETURN count(n)"
        self.env.assertEquals(self.graph.query(q, {'ls': ls}).result_set[0][0], 60)
        q = "MATCH (n:F) WHERE n.x IN $ls RETURN count(n)"
        self.env.assertEquals(
            self.graph.query(q, {'ls': list(range(30, 130))}).result_set[0][0], 70)
