import asyncio
import pytest
from common import *
from time import sleep
from index_utils import *
from time import sleep, time
from collections import OrderedDict
from falkordb.asyncio import FalkorDB
from redis.asyncio import BlockingConnectionPool
from execution_plan_util import locate_operation


GRAPH_ID = "index_create"

class testIndexCreationFlow():
    @classmethod
    def setup_class(cls):
        # DEBUG LOADAOF, for the AOF replay test.
        cls.env, cls.db = Env(enableDebugCommand=True)
        cls.conn = cls.env.getConnection()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def _clear_graph(self):
        # GRAPH.DELETE refuses a graph that does not exist, which is the case
        # when no earlier test of this class created it
        if GRAPH_ID in self.db.list_graphs():
            self.graph.delete()

    # full-text index creation
    def test01_fulltext_index_creation(self):
        # create an index over L:v0
        result = create_node_fulltext_index(self.graph, 'L', 'v0')
        assert result.indices_created == 1

        # create an index over L:v1 and L:v2
        result = create_node_fulltext_index(self.graph, 'L', 'v1', 'v2')
        assert result.indices_created == 2

        # create an index over L:v3, L:v4, L:v5 and L:v6
        result = create_node_fulltext_index(self.graph, 'L', 'v3', 'v4', 'v5', 'v6', sync=True)
        assert result.indices_created == 4

    def test02_fulltext_index_creation_label_config(self):
        # create an index over L1:v1
        result = self.graph.create_node_fulltext_index('L1', 'v1')
        assert result.indices_created == 1

        # create an index over L1:v2, v3
        result = self.graph.create_node_fulltext_index('L1', 'v2', 'v3')
        assert result.indices_created == 2

        # create an index over L2:p1 with stopwords
        result = self.graph.query(
            "CREATE FULLTEXT INDEX FOR (n:L2) ON (n.p1) OPTIONS {stopwords: ['The']}"
        )
        assert result.indices_created == 1

        # create an index over L2:v2
        result = self.graph.create_node_fulltext_index('L2', 'v2')
        assert result.indices_created == 1

        try:
            # try to add stopwords to L1 which already has fulltext fields - should fail
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L1) ON (n.p4) OPTIONS {stopwords: ['The']}"
            )
            assert False
        except ResponseError as e:
            assert "Can not override index configuration" in str(e)

        # create an index over L3:p1 with stopwords on a fresh label
        result = self.graph.query(
            "CREATE FULLTEXT INDEX FOR (n:L3) ON (n.p1) OPTIONS {stopwords: ['The']}"
        )
        assert result.indices_created == 1

        # try to update L1 index stopwords should failed
        try:
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L1) ON (n.p5) OPTIONS {stopwords: ['The']}"
            )
            assert False
        except ResponseError as e:
            assert "Can not override index configuration" in str(e)

        # create an index over L4:p1 with language on a fresh label
        result = self.graph.query(
            "CREATE FULLTEXT INDEX FOR (n:L4) ON (n.p1) OPTIONS {language: 'english'}"
        )
        assert result.indices_created == 1

        # try to update L1 index language should failed
        try:
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L1) ON (n.p6) OPTIONS {language: 'italian'}"
            )
            assert False
        except ResponseError as e:
            assert "Can not override index configuration" in str(e)

        # drop L1:p6 - not indexed, so an error should be raised
        try:
            self.graph.query("DROP FULLTEXT INDEX FOR (n:L1) ON (n.p6)")
            raise AssertionError("Expected DROP FULLTEXT INDEX for L1.p6 to fail")
        except ResponseError as e:
            assert "Unable to drop index on :L1(p6): no such index." in str(e)

        # drop L1:v1 - is indexed, so indices_deleted should be 1
        result = self.graph.query("DROP FULLTEXT INDEX FOR (n:L1) ON (n.v1)")
        assert result.indices_deleted == 1

        try:
            # create an index over L5:p1 with unsupported language - should fail
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L5) ON (n.p1) OPTIONS {language: 'x'}"
            )
            assert False
        except ResponseError as e:
            assert "Language is not supported" in str(e)

        try:
            # try to add language to L1 which still has fulltext fields - should fail
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L1) ON (n.p4) OPTIONS {language: 'english'}"
            )
            assert False
        except ResponseError as e:
            assert "Language is already set" in str(e)

        # create an index over L6:p1 with language on a fresh label
        result = self.graph.query(
            "CREATE FULLTEXT INDEX FOR (n:L6) ON (n.p1) OPTIONS {language: 'english'}"
        )
        assert result.indices_created == 1

        # --- Type validation errors (all on fresh label L7) ---

        try:
            # stopwords must be provided as an array
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L7) ON (n.p1) OPTIONS {stopwords: 'The'}"
            )
            assert False
        except ResponseError as e:
            assert "Stopwords must be array" in str(e)

        try:
            # create an index over L3:v1 with language should failed
            # language must be provided as a string
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L7) ON (n.p1) OPTIONS {language: ['english']}"
            )
            assert False
        except ResponseError as e:
            assert "Language must be string" in str(e)

        try:
            # weight must be provided as numeric
            result = self.graph.query("CREATE FULLTEXT INDEX FOR (n:L7) ON (n.p1) OPTIONS {weight: '1'}")
            assert(False)
        except ResponseError as e:
            assert "Weight must be numeric" in str(e)

        try:
            # create an index over L3:v1 with nostem of type string should failed
            # nostem must be boolean
            result = self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L7) ON (n.p1) OPTIONS {nostem: 'true'}"
            )
            assert False
        except ResponseError as e:
            assert "Nostem must be bool" in str(e)
        
        try:
            # phonetic accepts either a bool or the 'dm:en' algorithm
            # code. Any other string is rejected as unsupported.
            self.graph.query(
                "CREATE FULLTEXT INDEX FOR (n:L7) ON (n.p1) OPTIONS {phonetic: 'true'}"
            )
            raise AssertionError(
                "Expected unsupported phonetic algorithm to raise"
            )
        except ResponseError as e:
            assert "Unsupported phonetic algorithm" in str(e)

    def test03_multi_prop_index_creation(self):
        # create an index over person:age and person:name
        result = self.graph.query("CREATE INDEX ON :person(age, name)")
        assert result.indices_created == 2

        # try to create an index over person:age and person:name, index shouldn't be created as it already exist
        try:
            result = self.graph.query("CREATE INDEX ON :person(age, name)")
            assert(False)
        except ResponseError as e:
            assert "Attribute 'age' is already indexed" in str(e)

        # try to create an index over person:name and person:age, index shouldn't be created as it already exist
        try:
            result = self.graph.query("CREATE INDEX ON :person(name, age)")
            assert(False)
        except ResponseError as e:
            assert "Attribute 'name' is already indexed" in str(e)

        # try to create an index over person: age, name height,
        # operation should fail as 'age' and 'name' are already indexed
        try:
            result = self.graph.query("CREATE INDEX ON :person(age, name, height)")
            assert(False)
        except ResponseError as e:
            assert "Attribute 'age' is already indexed" in str(e)

        # try to create an index over person: gender, name and height
        # operation should fail as 'name' is already indexed
        try:
            result = self.graph.query("CREATE INDEX ON :person(gender, name, height)")
            assert(False)
        except ResponseError as e:
            assert "Attribute 'name' is already indexed" in str(e)

        # try to create an index with a duplicated field
        try:
            result = self.graph.query("CREATE INDEX ON :person(height, height)")
            assert(False)
        except ResponseError as e:
            # "duplicated in the same request" distinguishes this from
            # the "already indexed" case when `height` is previously
            # registered in a separate statement.
            assert "Attribute 'height' is duplicated in the same request" in str(e)

    def test04_index_creation_pattern_syntax(self):
        # create an index over user:age and user:name
        result = self.graph.query("CREATE INDEX FOR (p:user) ON (p.age, p.name)")
        assert result.indices_created == 2

        # create an index over follow:prop1 and follow:prop2
        result = self.graph.query("CREATE INDEX FOR ()-[r:follow]-() ON (r.prop1, r.prop2)")
        assert result.indices_created == 2

    def test05_index_delete(self):
        async def create_drop_index(g):
            for _ in range(1, 30):
                await g.query("CREATE (n:L)-[:T]->(a:L)")
                await g.create_edge_range_index('T', 'p')
                await g.delete()

        async def run(self):
            pool = BlockingConnectionPool(max_connections=16, timeout=None,
                                          host=self.env.host, port=self.env.port,
                                          decode_responses=True)
            db = FalkorDB(connection_pool=pool)

            tasks = []
            for i in range(1, 16):
                g = db.select_graph(str(i))
                tasks.append(create_drop_index(g))

            await asyncio.gather(*tasks)

            # close the connection pool
            await pool.aclose()

        asyncio.run(run(self))

    def test06_syntax_error_index_creation(self):
        # create index on invalid property name
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON (p.m.n, p.p.q)")
            assert False
        except ResponseError as e:
            assert "Invalid input '.': expected ')'" in str(e)

        # create index on invalid identifier
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON (1.b)")
            assert False
        except ResponseError as e:
            assert "Invalid input '1': expected an identifier" in str(e)

        # create index on invalid property name: number
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON (b.1)")
            assert False
        except ResponseError as e:
            assert "Invalid input '1': expected a property name" in str(e)

        # create index without label
        try:
            self.graph.query("CREATE INDEX FOR (Person) ON (surname)")
            assert False
        except ResponseError as e:
            assert "Invalid input ')': expected a label" in str(e)

        # create index without property name
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON (surname)")
            assert False
        except ResponseError as e:
            assert "Invalid input ')': expected '.'" in str(e)

        # create index without identifier
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON ()")
            assert False
        except ResponseError as e:
            assert "Invalid input ')': expected an identifier" in str(e)

        # create index for relationship on invalid property name
        try:
            self.graph.query("CREATE INDEX FOR ()-[n:T]-() ON (n.p.q)")
            assert False
        except ResponseError as e:
            assert "Invalid input '.': expected ')'" in str(e)

        # create index for relationship on invalid identifier
        try:
            self.graph.query("CREATE INDEX FOR ()-[n:T]-() ON (1.b)")
            assert False
        except ResponseError as e:
            assert "Invalid input '1': expected an identifier" in str(e)

    def test07_index_creation_undefined_identifier(self):   
        # create index on undefined identifier
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON (a.b)")
            assert False
        except ResponseError as e:
            assert "'a' not defined" in str(e)

        # create index on undefined identifier after defined identifier
        try:
            self.graph.query("CREATE INDEX FOR (p:Person) ON (p.x, a.b)")
            assert False
        except ResponseError as e:
            assert "'a' not defined" in str(e)
        
        # create index for relationship on undefined identifier
        try:
            self.graph.query("CREATE INDEX FOR ()-[n:T]-() ON (a.b)")
            assert False
        except ResponseError as e:
            assert "'a' not defined" in str(e)

        # create index for relationship on undefined identifier after defined identifier
        try:
            self.graph.query("CREATE INDEX FOR ()-[n:T]-() ON (n.x, a.b)")
            assert False
        except ResponseError as e:
            assert "'a' not defined" in str(e)

    def test08_async_index_creation(self):
        # 1. create a large graph
        # 2. create an index
        # 3. while the index is being constructed make sure:
        # 3.a. we're able to write to the graph
        # 3.b. we're able to read
        # 3.c. queries aren't utilizing the index while it is being constructed

        min_node_v = 0
        max_node_v = 1000000 # 1 milion

        g = Graph(self.env.getConnection(), "async-index")

        #-----------------------------------------------------------------------
        # create a large graph
        #-----------------------------------------------------------------------

        q = "UNWIND range($min_v, $max_v) AS x CREATE (:L {v:x})"
        g.query(q, {'min_v': min_node_v, 'max_v': max_node_v})

        #-----------------------------------------------------------------------
        # create an index
        #-----------------------------------------------------------------------

        res = create_node_range_index(g, 'L', 'v', sync=False)
        assert res.indices_created == 1

        #-----------------------------------------------------------------------
        # validate index is being populated
        #-----------------------------------------------------------------------

        assert index_under_construction(g, 'L')

        # while the index is being constructed
        # perform CRUD operations

        #-----------------------------------------------------------------------
        # read while index is being constructed
        #-----------------------------------------------------------------------

        q = "MATCH (n:L) WHERE n.v = 41 RETURN n.v LIMIT 1"
        res = g.query(q)
        assert res.result_set[0][0] == 41

        plan = g.explain(q)
        assert locate_operation(plan.structured_plan, "Node By Index Scan") is None

        #-----------------------------------------------------------------------
        # write while index is being constructed
        #-----------------------------------------------------------------------
    
        # create a new node
        q = "CREATE (:L {v:$v})"
        g.query(q, {'v': max_node_v + 10})

        # update a node which had yet to be indexed
        q = "MATCH (n:L) WHERE ID(n) = $id WITH n LIMIT 1 SET n.v = $new_v"
        g.query(q, {'id': max_node_v - 10, 'new_v': -max_node_v})

        # update a node which is already indexed
        g.query(q, {'id': 1, 'new_v': -1})

        # delete a node which had yet to be indexed
        q = "MATCH (n:L) WHERE ID(n) = $id WITH n LIMIT 1 DELETE n"
        g.query(q, {'id': max_node_v - 9})

        # delete an indexed node
        q = "MATCH (n:L) WHERE ID(n) = $id WITH n LIMIT 1 DELETE n"
        g.query(q, {'id': 2})

        # wait for index to become operational
        wait_for_indices_to_sync(g)

        # index should be operational
        assert not index_under_construction(g, 'L')

        #-----------------------------------------------------------------------
        # validate index results
        #-----------------------------------------------------------------------

        # index should be utilized
        q = "MATCH (n:L) WHERE n.v = 41 RETURN n.v LIMIT 1"
        plan = g.explain(q)
        assert locate_operation(plan.structured_plan, "Node By Index Scan") is not None

        # find newly created node
        q = "MATCH (n:L {v:$v}) RETURN count(n)"
        res = g.query(q, {'v': max_node_v + 10}).result_set
        assert res[0][0] == 1

        # find updated nodes
        q = "MATCH (n:L) WHERE n.v = $new_v RETURN count(n)"
        res = g.query(q, {'new_v': -max_node_v}).result_set
        assert res[0][0] == 1

        # find updated node
        res = g.query(q, {'new_v': -1}).result_set
        assert len(res) == 1

        # make sure deleted nodes aren't found 
        q = "MATCH (n:L) WHERE n.v = $id RETURN count(n)"
        res = g.query(q, {'id': max_node_v - 9}).result_set
        assert res[0][0] == 0
        res = g.query(q, {'id': 2}).result_set
        assert res[0][0] == 0

    def test09_async_fulltext_index_creation(self):
        # 1. create a large graph
        # 2. create an index
        # 3. while the index is being constructed make sure:
        # 3.a. we're able to write to the graph
        # 3.b. we're able to read
        # 3.c. queries aren't utilizing the index while it is being constructed

        min_node_v = 0
        max_node_v = 1000000
        self._clear_graph()

        #-----------------------------------------------------------------------
        # create a large graph
        #-----------------------------------------------------------------------

        q = "UNWIND range($min_v, $max_v) AS x CREATE (:L {h:toString(x)})"
        self.graph.query(q, {'min_v': min_node_v, 'max_v': max_node_v})

        #-----------------------------------------------------------------------
        # create a fulltext index
        #-----------------------------------------------------------------------

        res = self.graph.create_node_fulltext_index('L', 'h')
        assert res.indices_created == 1

        #-----------------------------------------------------------------------
        # validate index is being populated
        #-----------------------------------------------------------------------

        assert index_under_construction(self.graph, 'L')

        # while the index is being constructed
        # perform CRUD operations

        #-----------------------------------------------------------------------
        # read while index is being constructed
        #-----------------------------------------------------------------------

        q = "RETURN 1"
        res = self.graph.query(q)
        assert res.result_set[0][0] == 1

        #-----------------------------------------------------------------------
        # write while index is being constructed
        #-----------------------------------------------------------------------
    
        uids_to_match = []
        uids_to_unmatch = []

        # create a new node
        q = "CREATE (n:L {h:toString($v)}) RETURN n.h"
        res = self.graph.query(q, {'v': max_node_v + 10})
        uids_to_match.append(res.result_set[0][0])

        # update a node which had yet to be indexed
        q = "MATCH (n:L) WHERE ID(n) = $id WITH n LIMIT 1 SET n.h = toString($new_v) RETURN n.h"
        res = self.graph.query(q, {'id': max_node_v - 10, 'new_v': max_node_v + 15})
        uids_to_match.append(res.result_set[0][0])

        # update a node which is already indexed
        res = self.graph.query(q, {'id': 1, 'new_v': max_node_v + 17})
        uids_to_match.append(res.result_set[0][0])

        # delete a node which had yet to be indexed
        q = "MATCH (n:L) WHERE ID(n) = $id RETURN n.h"
        res = self.graph.query(q, {'id': max_node_v - 9})
        uids_to_unmatch.append(res.result_set[0][0])

        q = "MATCH (n:L) WHERE ID(n) = $id WITH n LIMIT 1 DELETE n"
        self.graph.query(q, {'id': max_node_v - 9})

        # delete an indexed node
        q = "MATCH (n:L) WHERE ID(n) = $id RETURN n.h"
        res = self.graph.query(q, {'id': 2})
        uids_to_unmatch.append(res.result_set[0][0])

        q = "MATCH (n:L) WHERE ID(n) = $id WITH n LIMIT 1 DELETE n"
        self.graph.query(q, {'id': 2})

        # wait for index to become operational
        wait_for_indices_to_sync(self.graph)

        # index should be operational
        assert not index_under_construction(self.graph, 'L')

        #-----------------------------------------------------------------------
        # validate index results
        #-----------------------------------------------------------------------

        for uid in uids_to_match:
            q = "CALL db.idx.fulltext.queryNodes('L', $uid) YIELD node RETURN count(node)"
            res = self.graph.query(q, {'uid': uid}).result_set
            assert res[0][0] == 1

        for uid in uids_to_unmatch:
            q = "CALL db.idx.fulltext.queryNodes('L', $uid) YIELD node RETURN count(node)"
            res = self.graph.query(q, {'uid': uid}).result_set
            assert res[0][0] == 0

    def test10_delete_interrupt_async_index_creation(self):
        # 1. create a large graph
        # 2. create an index
        # 3. delete the graph while the index is being constructed

        min_node_v = 0
        max_node_v = 1000000

        # clear DB
        self._clear_graph()

        #-----------------------------------------------------------------------
        # create a large graph
        #-----------------------------------------------------------------------

        q = "UNWIND range($min_v, $max_v) AS x CREATE (:L {v:x})"
        self.graph.query(q, {'min_v': min_node_v, 'max_v': max_node_v})

        #-----------------------------------------------------------------------
        # create an index
        #-----------------------------------------------------------------------

        res = self.graph.create_node_range_index('L', 'v')
        assert res.indices_created == 1

        #-----------------------------------------------------------------------
        # validate index is being populated
        #-----------------------------------------------------------------------

        assert index_under_construction(self.graph, 'L')

        #-----------------------------------------------------------------------
        # delete graph while the index is being constructed 
        #-----------------------------------------------------------------------

        self.graph.delete()

        # graph key should be removed, index creation should run to completion
        conn = self.env.getConnection()
        assert not conn.exists(GRAPH_ID)

        # at the moment there's no way of checking index status once its graph
        # key had been removed

    def test11_delete_interrupt_async_fulltext_index_creation(self):
        # 1. create a large graph
        # 2. create an index
        # 3. delete the graph while the index is being constructed

        min_node_v = 0
        max_node_v = 1000000
        conn = self.env.getConnection()

        #-----------------------------------------------------------------------
        # create a large graph
        #-----------------------------------------------------------------------

        q = "UNWIND range($min_v, $max_v) AS x CREATE (:L {v:toString(x)})"
        self.graph.query(q, {'min_v': min_node_v, 'max_v': max_node_v})

        #-----------------------------------------------------------------------
        # create an index
        #-----------------------------------------------------------------------

        res = self.graph.create_node_fulltext_index('L', 'v')
        assert res.indices_created == 1

        #-----------------------------------------------------------------------
        # validate index is being populated
        #-----------------------------------------------------------------------

        assert index_under_construction(self.graph, 'L')

        #-----------------------------------------------------------------------
        # delete graph while the index is being constructed 
        #-----------------------------------------------------------------------

        self.graph.delete()

        # graph key should be removed, index creation should run to completion
        assert not conn.exists(GRAPH_ID)

        # at the moment there's no way of checking index status once its graph
        # key had been removed

    def test12_multi_index_creation(self):
        # interrupt index creation by adding/removing fields
        #
        # 1. create a large graph
        # 2. create an index
        # 3. modify the index while it is being populated

        min_node_v = 0
        max_node_v = 500000

        #-----------------------------------------------------------------------
        # create a large graph
        #-----------------------------------------------------------------------

        q = "UNWIND range($min_v, $max_v) AS x CREATE (:L {v:x, a:x, b:x})"
        self.graph.query(q, {'min_v': min_node_v, 'max_v': max_node_v})

        #-----------------------------------------------------------------------
        # create an index
        #-----------------------------------------------------------------------

        # determine how much time does it take to construct our index
        start = time()

        res = create_node_range_index(self.graph, 'L', 'v')
        assert res.indices_created == 1
        wait_on_index(self.graph, 'L', timeout=300)

        # total index creation time
        elapsed = time() - start

        #-----------------------------------------------------------------------
        # drop the index
        #-----------------------------------------------------------------------

        q = "DROP INDEX ON :L(v)"
        res = self.graph.query(q)
        assert res.indices_deleted == 1

        # recreate the index, but this time introduce additionl fields
        # while the index is being populated

        start = time()

        # introduce a new field
        res = self.graph.create_node_range_index('L', 'a')
        assert res.indices_created == 1

        # introduce a new field
        res = self.graph.create_node_range_index('L', 'b')
        assert res.indices_created == 1

        # remove field
        q = "DROP INDEX ON :L(a)"
        res = self.graph.query(q)
        assert res.indices_deleted == 1

        # introduce a new field
        res = self.graph.create_node_range_index('L', 'v')
        assert res.indices_created == 1

        # wait for index to become operational, the way the first build's wait
        # did, so the two times are measured alike
        wait_on_index(self.graph, 'L', timeout=300)

        elapsed_2 = time() - start

        # although we've constructed a larger index
        # new index includes 2 fields (b,v) while the former index included just
        # one (v) we're expecting their overall construction time to be similar
        # using 3x to account for per-field attribute lookup overhead
        #
        # not in a coverage build: its threads share the counters, so indexes
        # that build side by side slow each other down
        if not CODE_COVERAGE:
            assert elapsed_2 < elapsed * 3

    def test13_multi_fulltext_index_creation(self):
        # interrupt index creation by adding/removing fields
        #
        # 1. create a large graph
        # 2. create an index
        # 3. modify the index while it is being populated

        min_node_v = 0
        max_node_v = 500000

        # clear DB
        self._clear_graph()

        #-----------------------------------------------------------------------
        # create a large graph
        #-----------------------------------------------------------------------

        q = "UNWIND range($min_v, $max_v) AS x CREATE (:L {v:toString(x), a:toString(x), b:toString(x)})"
        self.graph.query(q, {'min_v': min_node_v, 'max_v': max_node_v})

        #-----------------------------------------------------------------------
        # create an index
        #-----------------------------------------------------------------------

        res = create_node_fulltext_index(self.graph, 'L', 'v', sync=True)
        assert res.indices_created == 1

        #-----------------------------------------------------------------------
        # drop the index
        #-----------------------------------------------------------------------

        q = "CALL db.idx.fulltext.drop('L')"
        res = self.graph.query(q)
        assert res.indices_deleted == 1

        # recreate the index, but this time introduce additionl fields
        # while the index is being populated

        # introduce a new field
        res = self.graph.create_node_fulltext_index('L', 'a')
        assert res.indices_created == 1

        # introduce a new field
        res = self.graph.create_node_fulltext_index('L', 'b')
        assert res.indices_created == 1

        # remove index
        q = "CALL db.idx.fulltext.drop('L')"
        res = self.graph.query(q)
        assert res.indices_deleted == 2

        # introduce a new field
        res = self.graph.create_node_fulltext_index('L', 'v')
        assert res.indices_created == 1

        # wait for index to become operational
        wait_for_indices_to_sync(self.graph)

    def test14_multi_type_index_listing(self):
        # clear DB
        self._clear_graph()

        # create index of multiple types
        # Label | Attributes | Types
        # --------------------------------------------
        # L     | a          | range
        # L     | b          | vector
        # L     | c          | fulltext
        # L     | d          | range, vector
        # L     | e          | range, fulltext
        # L     | f          | fulltext, vector
        # L     | g          | vector, range, fulltext

        self.graph.create_node_range_index('L', 'a', 'd', 'e', 'g')
        self.graph.create_node_fulltext_index('L', 'c', 'e', 'f', 'g')
        self.graph.create_node_vector_index('L', 'b', 'd', 'f', 'g')

        # list all indices
        res = list_indicies(self.graph).result_set

        label      = res[0][0]
        properties = res[0][1]
        types      = res[0][2]
        language   = res[0][3]
        stopwords  = res[0][4]
        entitytype = res[0][5]

        # sort
        properties.sort()

        # sort by key
        types = OrderedDict(sorted(types.items(), key=lambda t: t[0]))

        # sort values
        for k, v in types.items():
            types[k].sort()

        #-----------------------------------------------------------------------
        # validate
        #-----------------------------------------------------------------------

        assert label == 'L'

        assert properties == ['a', 'b', 'c', 'd', 'e', 'f', 'g']

        expected_types = OrderedDict(
                [
                    ('a', ['RANGE']),
                    ('b', ['VECTOR']),
                    ('c', ['FULLTEXT']),
                    ('d', ['RANGE', 'VECTOR']),
                    ('e', ['FULLTEXT', 'RANGE']),
                    ('f', ['FULLTEXT', 'VECTOR']),
                    ('g', ['FULLTEXT', 'RANGE', 'VECTOR'])
                ]
            )

        assert types == expected_types
        assert language == 'english'
        assert entitytype == 'NODE'

    def test15_index_progress_report(self):
        # create a relatively large graph
        node_count = 200000
        q = "UNWIND range(1, $node_count) AS x CREATE (:P {v:x})"
        self.graph.query(q, {'node_count': node_count})

        # create index over P.v
        self.graph.create_node_range_index('P', 'v')

        # pull index status
        status = self.graph.query("CALL db.indexes() yield status").result_set[0][0]

        # index is operational
        if("OPERATIONAL" in status):
            return

        assert "UNDER CONSTRUCTION" in status
        while "UNDER CONSTRUCTION" in status:
            # extract progress n/m
            # "UNDER CONSTRUCTION 8000001/7537358"
            # "[Indexing] 800001/742387462: UNDER CONSTRUCTION"
            status = status[len("[Indexing] "):]
            status = status[:-len(": UNDER CONSTRUCTION")]
            n, m = status.split('/')
            n = int(n)
            m = int(m)

            assert m >= n # m >= n
            assert m == node_count   # m == node_count

            sleep(0.1)

            # re-pull index status
            status = self.graph.query("CALL db.indexes() yield status").result_set[0][0]

    def test16_index_creation_stats(self):
        graph_name = "index_create_stats_contract"
        graph = self.db.select_graph(graph_name)
        if graph_name in self.db.list_graphs():
            graph.delete()

        result = create_node_range_index(graph, "N", "a")
        assert result.indices_created == 1
        assert result.labels_added == 1

    def test20_failed_fulltext_create_does_not_leak(self):
        # A fulltext CREATE refused while building the RediSearch index
        # (unsupported language, NUL byte in a stopword) must free the
        # options block it allocated: ~56 bytes per statement leaked before.
        conn = self.env.getConnection()
        graph = self.db.select_graph("failed_fulltext_create_leak")
        try:
            graph.query("CREATE (:L {s:'a'})")
            n = 10000
            cases = [
                ("CREATE FULLTEXT INDEX FOR (n:L) ON (n.s) OPTIONS {language:'klingon'}",
                 "Language is not supported"),
                ("CREATE FULLTEXT INDEX FOR (n:L) ON (n.s) OPTIONS {stopwords:['a\\u0000b']}",
                 "nul byte"),
            ]
            for q, expected in cases:
                def run(times):
                    for _ in range(times):
                        try:
                            graph.query(q)
                            assert False, q
                        except ResponseError as e:
                            # Refused by design; only what the refusal leaves
                            # behind is measured, and it must be this refusal.
                            if expected not in str(e):
                                assert False, f"{q}: {e}"
                                return
                run(100)  # warm up
                before = conn.info('memory')['used_memory']
                run(n)
                grown = conn.info('memory')['used_memory'] - before
                # the leak alone was ~560 KB here; allow for allocator noise
                assert grown < 200_000, q
        finally:
            graph.delete()

    def test19_index_options_validation(self):
        # index OPTIONS are validated like C: a vector index needs a dimension
        # and a similarity function (matched case-insensitively), and a
        # fulltext index refuses option keys it does not know
        graph = self.db.select_graph("index_options_validation")

        invalid = [
            ("CREATE VECTOR INDEX FOR (n:A) ON (n.v)",
             "Invalid vector index configuration"),
            ("CREATE VECTOR INDEX FOR (n:A) ON (n.v) OPTIONS {}",
             "Invalid vector index configuration"),
            ("CREATE VECTOR INDEX FOR (n:A) ON (n.v) OPTIONS {similarityFunction:'euclidean'}",
             "Invalid vector index configuration"),
            ("CREATE VECTOR INDEX FOR (n:A) ON (n.v) OPTIONS {dimension:2}",
             "Invalid vector index configuration"),
            # an unknown similarity function is refused whatever the
            # dimension, including 0 (an index no vector can enter)
            ("CREATE VECTOR INDEX FOR (n:A) ON (n.v) OPTIONS {dimension:2, similarityFunction:'bogus'}",
             "Invalid vector index configuration"),
            ("CREATE VECTOR INDEX FOR (n:A) ON (n.v) OPTIONS {dimension:0, similarityFunction:'bogus'}",
             "Invalid vector index configuration"),
            ("CREATE FULLTEXT INDEX FOR (n:A) ON (n.t) OPTIONS {foo:1}",
             "unknown option 'foo'"),
            ("CREATE FULLTEXT INDEX FOR (n:A) ON (n.t) OPTIONS {weight:1, foo:1}",
             "unknown option 'foo'"),
        ]
        for q, msg in invalid:
            try:
                graph.query(q)
                assert False, q
            except ResponseError as e:
                assert msg in str(e)

        res = graph.query("CREATE VECTOR INDEX FOR (n:B) ON (n.v) OPTIONS {dimension:2, similarityFunction:'Euclidean'}")
        assert res.indices_created == 1
        res = graph.query("CREATE VECTOR INDEX FOR (n:C) ON (n.v) OPTIONS {dimension:2, similarityFunction:'COSINE'}")
        assert res.indices_created == 1
        res = graph.query("CREATE FULLTEXT INDEX FOR (n:D) ON (n.t) OPTIONS {weight:2, nostem:true}")
        assert res.indices_created == 1
        # `ip` (inner product) is accepted, a Rust extension over C
        res = graph.query("CREATE VECTOR INDEX FOR (n:F) ON (n.v) OPTIONS {dimension:2, similarityFunction:'ip'}")
        assert res.indices_created == 1
        # dimension 0 is accepted, as in C
        res = graph.query("CREATE VECTOR INDEX FOR (n:E) ON (n.v) OPTIONS {dimension:0, similarityFunction:'cosine'}")
        assert res.indices_created == 1

        # the similarity function is stored normalized
        res = graph.query("CALL db.indexes() YIELD label, options WHERE label = 'B' RETURN options")
        assert res.result_set[0][0]['v']['similarityFunction'] == 'euclidean'

    def test29_vector_option_limits(self):
        # a vector index of a dimension above 0 refuses an M of 1 or above 32,767, and any
        # index refuses a dimension of 2^62; every other value is accepted and reported as given
        graph = self.db.select_graph("vector_option_limits")

        def create(dimension, m):
            return graph.query("CREATE VECTOR INDEX FOR (n:L) ON (n.v) OPTIONS "
                               f"{{dimension:{dimension}, similarityFunction:'euclidean', M:{m}}}")

        def options():
            return graph.query("CALL db.indexes() YIELD options RETURN options").result_set

        largest = 2 ** 63 - 1
        # RediSearch refuses an M by an exception, which ends an ASan server (see test_rdb_load.py)
        for dimension, m in [] if SANITIZER else [(4, 1), (4, 32768), (4, largest), (2 ** 62, 16)]:
            with pytest.raises(ResponseError, match="^failed to configure vector field 'vector:v'$"):
                create(dimension, m)
            assert options() == [], (dimension, m)
        for dimension, m in [(4, 0), (4, 2), (4, 32767), (0, 1), (0, 32768), (0, largest),
                             (65536, 16), (2 ** 62 - 1, 16), (largest, 16)]:
            assert create(dimension, m).indices_created == 1
            reported = options()[0][0]["v"]
            assert (reported["dimension"], reported["M"]) == (dimension, m)
            graph.query("DROP VECTOR INDEX FOR (n:L) ON (n.v)")

        # the options left out are reported as their defaults, and a query finds nothing after a DROP
        graph.query("CREATE VECTOR INDEX FOR (n:L) ON (n.v) OPTIONS {dimension:2, similarityFunction:'euclidean'}")
        assert [options()[0][0]["v"][o] for o in ("M", "efConstruction", "efRuntime")] == [16, 200, 10]
        graph.query("CREATE (:L {v: vecf32([1, 2])})")
        knn = "CALL db.idx.vector.queryNodes('L', 'v', 1, vecf32([1, 2])) YIELD node RETURN node"
        wait_for_indices_to_sync(graph)
        assert len(graph.query(knn).result_set) == 1
        graph.query("DROP VECTOR INDEX FOR (n:L) ON (n.v)")
        assert graph.query(knn).result_set == []
        graph.delete()

    def test30_a_copied_vector_index_is_the_copys_own(self):
        # the copy refuses a second index on the attribute, and its DROP leaves the source's
        source, copy = (self.db.select_graph(name) for name in ("vector_source", "vector_copy"))
        create = ("CREATE VECTOR INDEX FOR (n:L) ON (n.v) "
                  "OPTIONS {dimension:2, similarityFunction:'euclidean'}")
        source.query("CREATE (:L {v: vecf32([1, 2])})")
        source.query(create)
        source.copy("vector_copy")
        with pytest.raises(ResponseError, match="^Attribute 'v' is already indexed$"):
            copy.query(create)
        assert copy.query("DROP VECTOR INDEX FOR (n:L) ON (n.v)").indices_deleted == 1
        indexes = "CALL db.indexes() YIELD types RETURN types"
        assert copy.query(indexes).result_set == []
        assert len(source.query(indexes).result_set) == 1
        source.delete()
        copy.delete()

    def test31_vector_writes_survive_aof_replay(self):
        # each write is one command in the AOF, so the index is made of as many small graphs again
        self.conn.config_set("appendonly", "no")
        self.conn.config_set("appendonly", "yes")
        try:
            deadline = time() + 30
            while ((p := self.conn.info("persistence")).get("aof_rewrite_in_progress", 0)
                   or p.get("aof_rewrite_scheduled", 0)):
                assert time() < deadline, "AOF rewrite did not finish"
                sleep(0.1)

            graph = self.db.select_graph("vector_aof")
            vectors = 3000
            create_node_vector_index(graph, "L", "v", dim=2, efRuntime=vectors)
            pipe = self.conn.pipeline(transaction=False)
            for i in range(vectors):
                pipe.execute_command("GRAPH.QUERY", "vector_aof", f"CREATE (:L {{i: {i}, v: vecf32([{i}, 0])}})")
            pipe.execute()
            graph.query("MATCH (n:L {i: 100}) DELETE n")
            graph.query("MATCH (n:L {i: 2000}) SET n.v = vecf32([100.25, 0])")

            def nearest():
                return graph.ro_query("CALL db.idx.vector.queryNodes('L', 'v', 4, vecf32([100, 0])) "
                                      "YIELD node, score RETURN node.i, score ORDER BY score, node.i").result_set

            def held():
                return len(graph.ro_query("CALL db.idx.vector.queryNodes('L', 'v', $k, vecf32([0, 0])) "
                                          "YIELD node RETURN node", {"k": vectors}).result_set)

            before = nearest()
            assert [i for i, _ in before] == [2000, 99, 101, 98]
            assert held() == vectors - 1
            self.conn.execute_command("DEBUG", "LOADAOF")
            wait_on_index(graph, "L", timeout=30)
            assert nearest() == before
            assert held() == vectors - 1
            graph.delete()
        finally:
            self.conn.config_set("appendonly", "no")

    def test17_index_catalog_response(self):
        graph_name = "index_catalog_response"
        graph = self.db.select_graph(graph_name)
        if graph_name in self.db.list_graphs():
            graph.delete()

        create_node_fulltext_index(graph, "Person", "name", sync=True)
        result = graph.query("CALL db.indexes()")

        expected_header = [
            "label",
            "properties",
            "types",
            "options",
            "language",
            "stopwords",
            "entitytype",
            "status",
            "info",
        ]
        header = [column[1] for column in result.header]
        assert header[: len(expected_header)] == expected_header

        assert len(result.header) == len(result.result_set[0])
        row_by_column = dict(zip(header, result.result_set[0]))
        assert row_by_column["label"] == "Person"
        assert row_by_column["properties"] == ["name"]
        assert row_by_column["types"] == OrderedDict([("name", ["FULLTEXT"])])
        assert row_by_column["options"] == OrderedDict([("name", OrderedDict())])
        assert row_by_column["language"] == "english"
        assert row_by_column["stopwords"] == []
        assert row_by_column["entitytype"] == "NODE"
        assert row_by_column["status"] == "OPERATIONAL"


    def test18_field_added_during_population_is_populated(self):
        # A field added to a label's index while that index is still being
        # populated must itself be populated: the index may only report
        # OPERATIONAL once every field covers every existing node.
        graph_name = "index_field_added_during_population"
        graph = self.db.select_graph(graph_name)
        n = 30000  # several population batches

        for _ in range(5):
            if graph_name in self.db.list_graphs():
                graph.delete()
            graph.query("UNWIND range(1, $n) AS x CREATE (:L {a:x, b:x})", {'n': n})

            # second field arrives while the first is populating
            create_node_range_index(graph, 'L', 'a')
            create_node_range_index(graph, 'L', 'b')
            wait_for_indices_to_sync(graph)

            for attr in ['a', 'b']:
                q = f"MATCH (n:L) WHERE n.{attr} > 0 RETURN count(n)"
                plan = str(graph.explain(q))
                assert "Node By Index Scan" in plan
                count = graph.ro_query(q).result_set[0][0]
                assert count == n, f"index on L.{attr}"

    # CREATE INDEX as the first query on a key that does not exist creates the
    # graph, and commits the index before the graph is registered under its
    # key. An index the engine builds in the background must still be built:
    # its commit starts the build, whether or not the key holds the graph yet.
    # Each test waits a bounded time, so an index left under construction
    # fails it rather than hanging it.
    def _assert_index_serves(self, graph):
        graph.query("UNWIND range(1, 100) AS x CREATE (:L {v:x})")
        q = "MATCH (n:L) WHERE n.v = 42 RETURN n.v"
        assert "Node By Index Scan" in str(graph.explain(q))
        assert graph.ro_query(q).result_set == [[42]]

    def test20_create_index_on_missing_key_in_multi_exec(self):
        graph = self.db.select_graph("index_on_missing_key_multi")
        # A transactional pipeline sends MULTI, the query and EXEC on one connection.
        pipe = self.conn.pipeline(transaction=True)
        pipe.execute_command("GRAPH.QUERY", "index_on_missing_key_multi",
                             "CREATE INDEX FOR (n:L) ON (n.v)")
        res = pipe.execute(raise_on_error=False)
        assert not isinstance(res[0], Exception), str(res[0])
        assert "Indices created: 1" in str(res[0])
        wait_on_index(graph, 'L', timeout=30)
        self._assert_index_serves(graph)
        graph.delete()

    def test21_create_index_on_missing_key_in_aof_replay(self):
        # Turn the AOF on, then replay it in-process with DEBUG LOADAOF. The
        # rewrite that turning it on starts holds the dataset as it is; the
        # CREATE INDEX comes after it, as a GRAPH.EFFECT: every write
        # replicates as effects.
        self.conn.config_set("appendonly", "no")
        self.conn.config_set("appendonly", "yes")
        try:
            deadline = time() + 30
            # A rewrite can be scheduled and not yet started: wait for both, read from one reply.
            while ((p := self.conn.info("persistence")).get("aof_rewrite_in_progress", 0)
                   or p.get("aof_rewrite_scheduled", 0)):
                assert time() < deadline, "AOF rewrite did not finish"
                if time() >= deadline:
                    break
                sleep(0.1)

            graph = self.db.select_graph("index_on_missing_key_aof")
            graph.query("CREATE INDEX FOR (n:L) ON (n.v)")
            self.conn.execute_command("DEBUG", "LOADAOF")

            wait_on_index(graph, 'L', timeout=30)
            self._assert_index_serves(graph)
            graph.delete()
        finally:
            self.conn.config_set("appendonly", "no")

    def test22_create_index_on_a_graph_loaded_from_several_keys(self):
        # A graph saved as several keys loads into a placeholder, unless its
        # own key loads last, and the graph replaces the placeholder once its
        # last key is in. An index created on it afterwards must be built. The reload saves every graph on the server
        # one entity per key, so it starts from an empty server.
        self.conn.flushall()
        vkey_max = self.db.config_get("VKEY_MAX_ENTITY_COUNT")
        self.db.config_set("VKEY_MAX_ENTITY_COUNT", 1)
        try:
            graph = self.db.select_graph("index_after_multi_key_load")
            graph.query("UNWIND range(1, 100) AS x CREATE (:L {v:x})")
            self.conn.execute_command("DEBUG", "RELOAD")
            graph.query("CREATE INDEX FOR (n:L) ON (n.v)")
            wait_on_index(graph, 'L', timeout=30)
            q = "MATCH (n:L) WHERE n.v = 42 RETURN n.v"
            assert "Node By Index Scan" in str(graph.explain(q))
            assert graph.ro_query(q).result_set == [[42]]
            graph.delete()
        finally:
            self.db.config_set("VKEY_MAX_ENTITY_COUNT", vkey_max)

    def test23_range_zero_survives_a_rebuilt_fulltext_label(self):
        # A label with a fulltext index reports language "english". Handing that
        # to RediSearch on every rebuild made the spec carry a schema rule, and
        # a spec with a rule lost the value 0 from its range field. Adding a
        # field and dropping one both rebuild the spec.
        graph = self.db.select_graph("zero_after_rebuild")
        graph.query("CREATE (:L {id: 10}), (:L {id: 0, name: 'abcd'}), (:L {id: 5})")

        def zero_found():
            plan = str(graph.explain("MATCH (n:L) WHERE n.id >= 0 RETURN count(n)"))
            assert "Node By Index Scan" in plan
            eq = graph.ro_query("MATCH (n:L) WHERE n.id = 0 RETURN count(n)")
            ge = graph.ro_query("MATCH (n:L) WHERE n.id >= 0 RETURN count(n)")
            return eq.result_set[0][0], ge.result_set[0][0]

        create_node_range_index(graph, 'L', 'id', sync=True)
        create_node_fulltext_index(graph, 'L', 'name', sync=True)
        assert zero_found() == (1, 3)
        create_node_fulltext_index(graph, 'L', 'title', sync=True)  # rebuild: add
        assert zero_found() == (1, 3)
        drop_node_fulltext_index(graph, 'L', 'title')               # rebuild: drop
        wait_for_indices_to_sync(graph)
        assert zero_found() == (1, 3)

    def test24_a_rebuilt_label_reports_the_language_its_spec_uses(self):
        # The last fulltext field goes, the range field stays, and a new fulltext
        # field names another language. The spec is built with it, so the
        # metadata must say so, and a later rebuild must keep it.
        graph = self.db.select_graph("language_after_rebuild")
        graph.query("CREATE (:L {id: 1, a: 'x', b: 'y', c: 'z'})")
        create_node_range_index(graph, 'L', 'id', sync=True)
        create_node_fulltext_index(graph, 'L', 'a', sync=True)
        drop_node_fulltext_index(graph, 'L', 'a')
        wait_for_indices_to_sync(graph)
        graph.query("CREATE FULLTEXT INDEX FOR (n:L) ON (n.b) OPTIONS {language: 'german'}")
        wait_for_indices_to_sync(graph)

        def language():
            rows = graph.query(
                "CALL db.indexes() YIELD label, language RETURN label, language").result_set
            return [r[1] for r in rows if r[0] == 'L']

        assert language() == ['german']
        create_node_range_index(graph, 'L', 'c', sync=True)  # rebuild
        assert language() == ['german']

    def test25_adding_a_field_keeps_the_existing_field_queryable(self):
        # Adding a field to an indexed label populates it in the background.
        # Fulltext queries are not gated on the index being operational, so they
        # answer from whatever the spec holds: the documents the first field
        # already has must stay in it while the second one populates, not be
        # rebuilt from empty.
        graph = self.db.select_graph("add_field_keeps_old")
        n = 50000
        graph.query("UNWIND range(1, $n) AS x CREATE (:L {a: 'alpha', b: 'beta'})", {'n': n})
        create_node_fulltext_index(graph, 'L', 'a', sync=True)
        probe = "CALL db.idx.fulltext.queryNodes('L', 'alpha') YIELD node RETURN count(node)"
        assert graph.ro_query(probe).result_set == [[n]]

        create_node_fulltext_index(graph, 'L', 'b')  # not waited for
        assert graph.ro_query(probe).result_set == [[n]]
        wait_for_indices_to_sync(graph)
        assert graph.ro_query(probe).result_set == [[n]]
        assert (graph.ro_query("CALL db.idx.fulltext.queryNodes('L', 'beta') "
                               "YIELD node RETURN count(node)").result_set) == [[n]]

    def test26_a_label_with_many_fields_survives_a_copy(self):
        # GRAPH.COPY serializes the graph and loads the stream through the RDB decoder,
        # which rebuilds a label's indexes field by field, batching the consecutive ones
        # that need no options into one call. Range and fulltext fields interleaved with a
        # field that carries options (a language) and a vector field must all come back,
        # answer queries and report the settings. (A DEBUG RELOAD would reload every graph
        # on the shared server, which is slow under a sanitizer.)
        graph = self.db.select_graph("many_fields_source")
        n = 200
        props = ", ".join(f"r{i}: x + {i}" for i in range(12))
        graph.query(f"UNWIND range(1, $n) AS x CREATE (:L {{{props}, a: 'alpha', b: 'beta', c: 'gamma', "
                    f"v: vecf32([x, 1.0])}})", {'n': n})
        create_node_range_index(graph, 'L', *[f"r{i}" for i in range(6)])
        create_node_fulltext_index(graph, 'L', 'a', options={'language': 'german'})
        create_node_range_index(graph, 'L', *[f"r{i}" for i in range(6, 12)])
        create_node_fulltext_index(graph, 'L', 'b', 'c')
        create_node_vector_index(graph, 'L', 'v', dim=2)
        wait_for_indices_to_sync(graph)

        def state(g):
            rows = g.ro_query(
                "CALL db.indexes() YIELD label, properties, types, language, status "
                "RETURN label, properties, types, language, status").result_set
            return [[r[0], sorted(r[1]), {k: sorted(v) for k, v in r[2].items()}, r[3], r[4]]
                    for r in rows]

        before = state(graph)
        assert before[0][4] == 'OPERATIONAL'
        copy = graph.copy("many_fields_copy")
        # a native vector index (the vector-index feature) builds after the load
        wait_for_indices_to_sync(copy, timeout=60)
        assert state(copy) == before

        for i in (0, 5, 6, 11):
            q = f"MATCH (n:L) WHERE n.r{i} = {n} + {i} RETURN count(n)"
            assert "Node By Index Scan" in str(copy.explain(q))
            assert copy.ro_query(q).result_set == [[1]]
        for term in ('alpha', 'beta', 'gamma'):
            assert (copy.ro_query(f"CALL db.idx.fulltext.queryNodes('L', '{term}') "
                                  "YIELD node RETURN count(node)").result_set) == [[n]]
        copy.delete()
        graph.delete()

    def test27_a_label_holds_128_fulltext_fields(self):
        # A spec holds more than 32 fulltext fields only with RediSearch's wide encoding,
        # which it must have from its creation: the 33rd field used to crash the server
        # when its first document was indexed. Fields added one statement at a time cross
        # 32 (the statement that does builds a fresh, wide spec), then one statement fills
        # up to the 128 a field mask holds; the 129th is refused and the server keeps
        # running. The graph then goes through the RDB decoder (GRAPH.COPY), which rebuilds
        # the spec with all of them.
        graph = self.db.select_graph("many_fulltext_fields")
        n = 128
        props = ", ".join(f"t{i}: 'word{i}'" for i in range(n + 1))
        graph.query(f"CREATE (:L {{{props}}}), (:L {{t0: 'word1'}})")
        for i in range(40):
            create_node_fulltext_index(graph, 'L', f"t{i}")
        create_node_fulltext_index(graph, 'L', *[f"t{i}" for i in range(40, n)])
        wait_for_indices_to_sync(graph)

        def hits(g, query):
            return g.ro_query(f"CALL db.idx.fulltext.queryNodes('L', '{query}') "
                              "YIELD node RETURN count(node)").result_set[0][0]

        def check(g):
            for i in (0, 31, 32, 63, 64, n - 1):
                assert hits(g, f"@t{i}:word{i}") == 1
            # The field mask tells the fields apart past 32: `word1` sits in t1 of one
            # node and t0 of the other, and `word127` in t127 alone.
            assert hits(g, "word1") == 2
            assert hits(g, "@t1:word1") == 1
            assert hits(g, f"@t{n - 2}:word{n - 1}") == 0

        check(graph)

        try:
            create_node_fulltext_index(graph, 'L', f"t{n}")
            assert False
        except ResponseError as e:
            assert "129 fulltext fields" in str(e)
        assert self.conn.ping()
        fields = graph.ro_query("CALL db.indexes() YIELD properties RETURN size(properties)")
        assert fields.result_set == [[n]]

        copy = graph.copy("many_fulltext_fields_copy")
        wait_for_indices_to_sync(copy)
        check(copy)
        copy.delete()
        graph.delete()

    def test28_adding_a_field_to_a_wide_label_keeps_the_existing_field_queryable(self):
        # As test25, past 32 fulltext fields: once a label's spec is wide, a field added
        # to it goes into that spec, so the documents its fields already hold stay
        # queryable while the new one populates.
        graph = self.db.select_graph("add_field_keeps_old_wide")
        n = 50000
        graph.query("UNWIND range(1, $n) AS x CREATE (:L {a: 'alpha', b: 'beta'})", {'n': n})
        create_node_fulltext_index(graph, 'L', 'a', *[f"e{i}" for i in range(32)], sync=True)
        probe = "CALL db.idx.fulltext.queryNodes('L', 'alpha') YIELD node RETURN count(node)"
        assert graph.ro_query(probe).result_set == [[n]]

        create_node_fulltext_index(graph, 'L', 'b')  # not waited for
        assert graph.ro_query(probe).result_set == [[n]]
        wait_for_indices_to_sync(graph)
        assert graph.ro_query(probe).result_set == [[n]]
        assert (graph.ro_query("CALL db.idx.fulltext.queryNodes('L', '@b:beta') "
                               "YIELD node RETURN count(node)").result_set) == [[n]]
        graph.delete()
