from common import *
from index_utils import *

GRAPH_ID = "fulltext_field_order"

# How many nodes each way of writing gets. With two fields laid out at random
# a node has one chance in two of each layout, so 2 * NODE_COUNT nodes agree by
# chance once in 2^(2 * NODE_COUNT - 1) runs.
NODE_COUNT = 10


# A full-text index on several properties gives the same text the same score
# however it was written. RediSearch numbers a document's words across its
# fields in the order the fields are added, and divides the score of a
# multi-word query by the distance between the words, so the fields must be
# added in the order they were declared, for every document.
#
# In `a` the words `x` and `y` are six apart. With `a` before `b` that is the
# smallest distance; with `b` first, the `y` that ends `b` sits next to the `x`
# that starts `a`.
class testFulltextFieldOrder():
    def __init__(self):
        self.env, self.db = Env(enableDebugCommand=True)
        self.graph = self.db.select_graph(GRAPH_ID)

    def create_node(self, label, id):
        self.graph.query(
            f"CREATE (:{label} {{id: {id}, a: 'x f1 f2 f3 f4 f5 y', b: 'z y'}})")

    def scores(self, label, query):
        result = self.graph.query(
            f"CALL db.idx.fulltext.queryNodes('{label}', '{query}') "
            "YIELD node, score RETURN node.id, score ORDER BY node.id")
        return result.result_set

    def assert_one_score(self, label, query, count):
        scores = self.scores(label, query)
        self.env.assertEqual([row[0] for row in scores], list(range(count)))
        distinct = sorted({row[1] for row in scores})
        self.env.assertEqual(len(distinct), 1,
                             message=f"'{query}' on {label}: scores {distinct}")
        return distinct[0]

    def test01_same_text_same_score(self):
        # half the nodes exist before the index and are indexed by population
        for id in range(NODE_COUNT):
            self.create_node('Doc', id)
        self.graph.query("CREATE FULLTEXT INDEX FOR (n:Doc) ON (n.a, n.b)")
        wait_for_indices_to_sync(self.graph)
        # the other half are indexed by their own commit, one write query each
        for id in range(NODE_COUNT, 2 * NODE_COUNT):
            self.create_node('Doc', id)

        self.assert_one_score('Doc', 'x y', 2 * NODE_COUNT)
        self.assert_one_score('Doc', 'x | y', 2 * NODE_COUNT)

    # `a` was declared first, so the `z` that starts `b` follows the `y` that
    # ends `a`, and nothing follows `b`
    def test02_fields_are_laid_out_in_declaration_order(self):
        self.env.assertEqual(len(self.scores('Doc', '"y z"')), 2 * NODE_COUNT)
        self.env.assertEqual(self.scores('Doc', '"y x"'), [])

    # the declaration order, not the alphabetical one
    def test03_declaration_order_is_not_alphabetical(self):
        self.graph.query("CREATE FULLTEXT INDEX FOR (n:Reversed) ON (n.b, n.a)")
        wait_for_indices_to_sync(self.graph)
        for id in range(NODE_COUNT):
            self.create_node('Reversed', id)

        self.env.assertEqual(len(self.scores('Reversed', '"y x"')), NODE_COUNT)
        self.env.assertEqual(self.scores('Reversed', '"y z"'), [])

    def test04_relationships(self):
        for id in range(NODE_COUNT):
            self.graph.query(
                f"CREATE (:N)-[:R {{id: {id}, a: 'x f1 f2 f3 f4 f5 y', b: 'z y'}}]->(:N)")
        self.graph.query("CREATE FULLTEXT INDEX FOR ()-[e:R]-() ON (e.a, e.b)")
        wait_for_indices_to_sync(self.graph)
        for id in range(NODE_COUNT, 2 * NODE_COUNT):
            self.graph.query(
                f"CREATE (:N)-[:R {{id: {id}, a: 'x f1 f2 f3 f4 f5 y', b: 'z y'}}]->(:N)")

        result = self.graph.query(
            "CALL db.idx.fulltext.queryRelationships('R', 'x y') "
            "YIELD relationship, score RETURN relationship.id, score ORDER BY relationship.id")
        self.env.assertEqual([row[0] for row in result.result_set], list(range(2 * NODE_COUNT)))
        self.env.assertEqual(len({row[1] for row in result.result_set}), 1)

    # the indexes are rebuilt from the graph when it is loaded (#3847)
    def test05_scores_survive_a_reload(self):
        before = [self.assert_one_score('Doc', query, 2 * NODE_COUNT)
                  for query in ['x y', 'x | y']]
        for _ in range(5):
            self.env.dumpAndReload()
            self.graph = self.db.select_graph(GRAPH_ID)
            wait_for_indices_to_sync(self.graph)
            after = [self.assert_one_score('Doc', query, 2 * NODE_COUNT)
                     for query in ['x y', 'x | y']]
            self.env.assertEqual(after, before)
            self.env.assertEqual(len(self.scores('Reversed', '"y x"')), NODE_COUNT)
