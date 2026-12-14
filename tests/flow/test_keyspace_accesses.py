import time
from common import *

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')
from demo import QueryInfo

GRAPH_ID = "G"
NEW_GRAPH_ID = "G2"


class testKeyspaceAccesses(FlowTestsBase):
    def __init__(self):
        self.env, self.db = Env()
        self.redis_con = self.env.getConnection()
        self.graph = self.db.select_graph(GRAPH_ID)
    
    def test00_test_data_valid_after_rename(self):
        node0 = Node(node_id=0, labels="L", properties={'name':'x', 'age':1})
        self.graph.query(f"CREATE {node0}")
        self.redis_con.rename(GRAPH_ID, NEW_GRAPH_ID)

        self.graph = self.db.select_graph(NEW_GRAPH_ID)

        node1 = Node(node_id=1, labels="L", properties={'name':'x', 'age':1})
        self.graph.query(f"CREATE {node1}")

        query = "MATCH (n) return n"
        expected_results = [[node0], [node1]]
        query_info = QueryInfo(query = query, description="Tests data is valid after renaming", expected_result = expected_results)
        self._assert_resultset_and_expected_mutually_included(self.graph.query(query), query_info)

    # Graph queries should fail gracefully on accessing non-graph keys.
    def test01_graph_access_on_invalid_key(self):
        self.redis_con.set("integer_key", 5)
        self.graph = self.db.select_graph("integer_key")
        try:
            query = """MATCH (n) RETURN noneExistingFunc(n.age) AS cast"""
            self.graph.query(query)
            assert(False)
        except redis.exceptions.ResponseError as e:
            # Expecting an error.
            assert("WRONGTYPE" in str(e))
            pass

        try:
            self.redis_con.execute_command("GRAPH.DELETE", "integer_key")
            assert(False)
        except redis.exceptions.ResponseError as e:
            self.env.assertIn("Invalid graph operation on empty key", str(e))

    # Fail gracefully on attempting a graph deletion of an empty key.
    def test02_graph_delete_on_empty_key(self):
        self.graph = self.db.select_graph("nonexistent_key")
        try:
            self.graph.delete()
            assert(False)
        except redis.exceptions.ResponseError as e:
            # Expecting an error.
            assert("empty key" in str(e))
            pass

    # introspection commands must not reset the graph key's LRU idle time
    # (idle-based offload relies on it), while real queries must
    def test03_introspection_does_not_touch_lru(self):
        key = "lru_graph"
        g = self.db.select_graph(key)
        g.query("CREATE (:L {v:1})")

        # LRU clock resolution is 1 second
        time.sleep(3)

        g.explain("MATCH (n) RETURN n")
        g.slowlog()
        self.redis_con.execute_command("GRAPH.MEMORY", "USAGE", key)

        self.env.assertGreaterEqual(self.redis_con.object("idletime", key), 2)

        # a query is a real access and resets the idle time
        g.ro_query("MATCH (n) RETURN count(n)")
        self.env.assertLess(self.redis_con.object("idletime", key), 2)
