import threading

from common import *

GRAPH_ID = "multiexec-graph"

# Fully connected 3 nodes graph,
CREATE_QUERY = """CREATE (al:person {name:'Al'}), (betty:person {name:'Betty'}), (michael:person {name:'Michael'}),
                    (al)-[:knows]->(betty), (al)-[:knows]->(michael),
                    (betty)-[:knows]->(al), (betty)-[:knows]->(michael),
                    (michael)-[:knows]->(al), (michael)-[:knows]->(betty)"""
CREATE_QUERY = CREATE_QUERY.replace("\n", "")

# Count outgoing connections from Al.
MATCH_QUERY = """MATCH (al:person {name:'Al'})-[]->(b:person) RETURN al.name, count(b)"""

# Disconnect edge connecting Al to Betty.
DEL_QUERY = """MATCH (al:person {name:'Al'})-[e:knows]->(b:person {name:'Betty'}) DELETE e"""

# Change Al name from Al to Steve.
UPDATE_QUERY = "MATCH (al:person {name:'Al'}) SET al.name = 'Steve'"


class testMultiExecFlow(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.redis_con = cls.env.getConnection()

    def test_graph_entities(self):
        # Delete previous graph if exists.
        self.redis_con.execute_command("DEL", GRAPH_ID)

        # Start a multi exec transaction.
        self.redis_con.execute_command("MULTI")

        # Create graph.
        self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID, CREATE_QUERY)

        # Count outgoing connections from Al, expecting 2 edges.
        # (Al)-[e]->() count (e)
        self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)

        # Disconnect edge connecting Al to Betty.
        # (Al)-[e]->(Betty) delete (e)
        self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID, DEL_QUERY)

        # Count outgoing connections from Al, expecting 1 edges.
        # (Al)-[e]->() count (e)
        self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)

        # Change Al name from Al to Steve.
        # (Al) set Al.name = Steve
        self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID, UPDATE_QUERY)

        # Count outgoing connections from Al, expecting 0 edges.
        # (Al)-[e]->() count (e)
        self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)

        # Commit transaction.
        results = self.redis_con.execute_command("EXEC")

        # [
        #   [
        #       ['al.name', 'count(b)'],
        #       ['Al', '2']
        #   ],
        #       ['Query internal execution time: 0.143000 milliseconds']
        # ]

        two_edges = results[1]
        two_edges = two_edges[1][0][1]        
        assert two_edges == 2

        one_edge = results[3]
        one_edge = one_edge[1][0][1]
        assert one_edge == 1

        no_edges = results[5]
        no_edges = no_edges[1]
        assert len(no_edges) == 0

    def test_transaction_failure(self):
        redis_con_a = self.env.getConnection()
        redis_con_b = self.env.getConnection()
        results = redis_con_b.execute_command("INFO", "CLIENTS")
        assert results['connected_clients'] >= 2

        # Delete previous graph if exists.
        redis_con_a.execute_command("DEL", GRAPH_ID)
        redis_con_a.execute_command("GRAPH.QUERY", GRAPH_ID, CREATE_QUERY)

        redis_con_a.execute_command("WATCH", GRAPH_ID)
        redis_con_a.execute_command("MULTI")
        redis_con_a.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)
        results = redis_con_a.execute_command("EXEC")

        assert results != None

        # read only query from client B - transaction OK
        redis_con_a.execute_command("WATCH", GRAPH_ID)
        redis_con_a.execute_command("MULTI")
        redis_con_b.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)
        redis_con_a.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)
        results = redis_con_a.execute_command("EXEC")

        assert results != None

        # write query from client B - transaction fails
        redis_con_a.execute_command("WATCH", GRAPH_ID)
        redis_con_a.execute_command("MULTI")
        redis_con_b.execute_command("GRAPH.QUERY", GRAPH_ID, UPDATE_QUERY)
        redis_con_a.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)
        results = redis_con_a.execute_command("EXEC")

        assert results == None

        # GRAPH.EXPLAIN is read only - no data change - transaction OK
        redis_con_a.execute_command("WATCH", GRAPH_ID)
        redis_con_a.execute_command("MULTI")
        redis_con_b.execute_command("GRAPH.EXPLAIN", GRAPH_ID, UPDATE_QUERY)
        redis_con_a.execute_command("GRAPH.QUERY", GRAPH_ID, MATCH_QUERY)
        results = redis_con_a.execute_command("EXEC")

        assert results != None

    def test_write_while_queued_write_matches(self):
        # A write inside MULTI runs inline on the main thread. While a queued write
        # on the same graph is still matching (a reader, no mutation yet), the inline
        # write used to fail with "another write is in progress" and be lost (#3093).
        # Both must commit, the queued one exactly once.
        graph_id = "multiexec-race"
        con = self.env.getConnection()
        con.execute_command("DEL", graph_id)
        con.execute_command("GRAPH.QUERY", graph_id, "CREATE (:Seed)")

        n = 20_000_000
        runs = 0
        overlapped = False
        while not overlapped and runs < 5:
            runs += 1
            slow_con = self.env.getConnection()
            slow = ("UNWIND range(1, %d) AS x WITH x WHERE x %% 3 = 0 "
                    "WITH count(x) AS c CREATE (:N {c: c})") % n
            t = threading.Thread(target=slow_con.execute_command,
                                 args=("GRAPH.QUERY", graph_id, slow))
            t.start()
            time.sleep(0.2)

            p = con.pipeline(transaction=True)
            p.execute_command("GRAPH.QUERY", graph_id, "CREATE (:M)")
            res = p.execute(raise_on_error=False)
            # Only a run where the queued write was still going exercises the race.
            overlapped = t.is_alive()
            t.join()

            assert not isinstance(res[0], Exception), str(res[0])
            n *= 4

        assert overlapped
        res = con.execute_command("GRAPH.QUERY", graph_id,
                                  "MATCH (n) RETURN labels(n)[0], count(n) ORDER BY labels(n)[0]")
        assert res[1] == [["M", runs], ["N", runs], ["Seed", 1]]

    # A MULTI holds the server until EXEC, so a background index build cannot
    # publish before the transaction ends. An index created in the transaction
    # must serve the queries that follow it there, whether its label or
    # relationship type is new or already has entities.
    def index_created_in_a_transaction(self, graph_id, existing):
        node_query = "UNWIND range(1, 5) AS i MATCH (n:L {v: i}) RETURN n.v"
        edge_query = "MATCH ()-[e:R {w: 3}]->() RETURN e.w"
        create = "UNWIND range(%d, %d) AS i CREATE (:L {v: i})-[:R {w: i}]->(:M)"

        if existing:
            self.redis_con.execute_command("GRAPH.QUERY", graph_id, create % (1, existing))

        pipe = self.redis_con.pipeline(transaction=True)
        for query in ["CREATE INDEX FOR (n:L) ON (n.v)",
                      "CREATE INDEX FOR ()-[e:R]-() ON (e.w)",
                      create % (existing + 1, existing + 100)]:
            pipe.execute_command("GRAPH.QUERY", graph_id, query)
        for query in [node_query, edge_query]:
            pipe.execute_command("GRAPH.EXPLAIN", graph_id, query)
            pipe.execute_command("GRAPH.QUERY", graph_id, query)
        # A value written after the index was created.
        pipe.execute_command("GRAPH.QUERY", graph_id,
                             f"MATCH (n:L {{v: {existing + 100}}}) RETURN count(n)")
        pipe.execute_command("GRAPH.QUERY", graph_id,
                             "CALL db.indexes() YIELD status RETURN status")
        res = pipe.execute()

        node_plan, nodes, edge_plan, edges, last, status = res[3:]
        assert "Node By Index Scan" in str(node_plan), node_plan
        assert "Edge By Index Scan" in str(edge_plan), edge_plan
        assert [row[0] for row in nodes[1]] == [1, 2, 3, 4, 5]
        assert edges[1] == [[3]]
        assert last[1] == [[1]]
        assert status[1] == [["OPERATIONAL"], ["OPERATIONAL"]]
        self.redis_con.delete(graph_id)

    def test_index_created_in_a_transaction_on_new_labels(self):
        self.index_created_in_a_transaction("multiexec-new-index", 0)

    def test_index_created_in_a_transaction_on_existing_entities(self):
        self.index_created_in_a_transaction("multiexec-existing-index", 1000)
