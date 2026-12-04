from common import *
from index_utils import *

GRAPH_ID = "fulltext_language"


# A full-text index stems its documents in the index's language, as it stems
# the queries. With a French index `cheval` finds `chevaux`: both stem to
# `cheval` in French, while the English stemmer leaves `chevaux` alone.
class testFulltextIndexLanguage():
    def __init__(self):
        self.env, self.db = Env(enableDebugCommand=True)
        self.graph = self.db.select_graph(GRAPH_ID)

    def node_ids(self, label, query):
        result = self.graph.query(
            f"CALL db.idx.fulltext.queryNodes('{label}', '{query}') "
            "YIELD node RETURN node.id ORDER BY node.id")
        return [row[0] for row in result.result_set]

    def edge_ids(self, relationship_type, query):
        result = self.graph.query(
            f"CALL db.idx.fulltext.queryRelationships('{relationship_type}', '{query}') "
            "YIELD relationship RETURN relationship.id ORDER BY relationship.id")
        return [row[0] for row in result.result_set]

    # documents written after the index exists (the commit path)
    def test01_nodes_written_after_index_creation(self):
        self.graph.query(
            "CREATE FULLTEXT INDEX FOR (n:Written) ON (n.text) OPTIONS {language: 'french'}")
        wait_for_indices_to_sync(self.graph)
        self.graph.query(
            "CREATE (:Written {id: 1, text: 'les chevaux'}), "
            "(:Written {id: 2, text: 'le cheval'}), "
            "(:Written {id: 3, text: 'il faut manger'}), "
            "(:Written {id: 4, text: 'il mangeait'}), "
            "(:Written {id: 5, text: 'le parking'})")

        self.env.assertEqual(self.node_ids('Written', 'cheval'), [1, 2])
        self.env.assertEqual(self.node_ids('Written', 'chevaux'), [1, 2])
        self.env.assertEqual(self.node_ids('Written', 'manger'), [3, 4])
        self.env.assertEqual(self.node_ids('Written', 'mangeait'), [3, 4])

        # `park` is what the English stemmer makes of `parking`; the French
        # one leaves the word alone, so a French index holds no such term
        self.env.assertEqual(self.node_ids('Written', 'park'), [])
        self.env.assertEqual(self.node_ids('Written', 'parking'), [5])

    # documents that exist before the index does (the population path)
    def test02_nodes_indexed_by_population(self):
        self.graph.query(
            "CREATE (:Populated {id: 1, text: 'les chevaux'}), "
            "(:Populated {id: 2, text: 'le cheval'})")
        self.graph.query(
            "CREATE FULLTEXT INDEX FOR (n:Populated) ON (n.text) OPTIONS {language: 'french'}")
        wait_for_indices_to_sync(self.graph)

        self.env.assertEqual(self.node_ids('Populated', 'cheval'), [1, 2])
        self.env.assertEqual(self.node_ids('Populated', 'chevaux'), [1, 2])

    def test03_edges(self):
        # population
        self.graph.query(
            "CREATE (:A)-[:Populated {id: 1, text: 'les chevaux'}]->(:A), "
            "(:A)-[:Populated {id: 2, text: 'le cheval'}]->(:A)")
        self.graph.query(
            "CREATE FULLTEXT INDEX FOR ()-[e:Populated]-() ON (e.text) OPTIONS {language: 'french'}")
        # commit
        self.graph.query(
            "CREATE FULLTEXT INDEX FOR ()-[e:Written]-() ON (e.text) OPTIONS {language: 'french'}")
        wait_for_indices_to_sync(self.graph)
        self.graph.query(
            "CREATE (:A)-[:Written {id: 1, text: 'les chevaux'}]->(:A), "
            "(:A)-[:Written {id: 2, text: 'le cheval'}]->(:A)")

        self.env.assertEqual(self.edge_ids('Populated', 'cheval'), [1, 2])
        self.env.assertEqual(self.edge_ids('Populated', 'chevaux'), [1, 2])
        self.env.assertEqual(self.edge_ids('Written', 'cheval'), [1, 2])
        self.env.assertEqual(self.edge_ids('Written', 'chevaux'), [1, 2])

    # an index with no language is English, and stays so
    def test04_default_language_is_english(self):
        self.graph.query("CREATE FULLTEXT INDEX FOR (n:English) ON (n.text)")
        wait_for_indices_to_sync(self.graph)
        self.graph.query(
            "CREATE (:English {id: 1, text: 'running'}), "
            "(:English {id: 2, text: 'he runs'}), "
            "(:English {id: 3, text: 'les chevaux'}), "
            "(:English {id: 4, text: 'le cheval'})")

        self.env.assertEqual(self.node_ids('English', 'run'), [1, 2])
        self.env.assertEqual(self.node_ids('English', 'cheval'), [4])

    # the indexes are rebuilt from the graph when it is loaded
    def test05_after_reload(self):
        self.env.dumpAndReload()
        self.graph = self.db.select_graph(GRAPH_ID)
        wait_for_indices_to_sync(self.graph)

        self.env.assertEqual(self.node_ids('Written', 'cheval'), [1, 2])
        self.env.assertEqual(self.node_ids('Populated', 'chevaux'), [1, 2])
        self.env.assertEqual(self.edge_ids('Populated', 'cheval'), [1, 2])
        self.env.assertEqual(self.edge_ids('Written', 'chevaux'), [1, 2])
        self.env.assertEqual(self.node_ids('English', 'cheval'), [4])
