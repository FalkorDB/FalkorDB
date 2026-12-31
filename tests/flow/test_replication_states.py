from common import *
from itertools import permutations
from enum import Enum
import random
import time

from vector_load_utils import (NATIVE, check_builds_beside_the_server, check_option_indexes,
                               create_option_indexes, create_vectors_to_load, slow_index_builds)


class Connection(Enum):
    Connected = 1
    Disconnected = 2

# TODO: when introducing new encoder/decoder this needs to be updated consider
# using GRAPH.DEBUG command to be able to get this data
#
# Each DUMP payload ends in a footer: a 2-byte RDB version, then a CRC64 of
# every byte before the CRC. These payloads were dumped with RDB version 13,
# which only Redis restores: by default Valkey refuses versions 12-79 as other
# servers' formats. Their footers now carry version 11, the newest version
# both servers restore, with the CRC recomputed. The bytes before the footers
# are what the module dumped.
keys = {
    b'x': b"\x07\x81\x82\xb6\xa9\x85\xd6\xadh\x13\x05\xc3D\x1ce\x86\x02\x00\x02\x00\x80\x00\x03x\x00\x04\x1e\x80\t\x01\x00\x04 \x03`\x00\xe0\n\x08\x00\x01`\x18\xe0\x03\x1a\x00\x03 \r@\x00\xe0\x00\x1a\x00\x00\xc0R\x00v\xe0\x01\x13\xe0\x00I\xe0\x00\x1c\x00N\xe0\x01\x13\xe0\x00\x1c\xe0\x01\x08\xc0\t\xe0\x00T\x01\x04\n ;@\x00\x01\x04\x06@\x05 \x00\xe0\x01\x1a\x00\x08 \r@\x00\xe0\x01\x11\x00\t@\x0e \x00\xe0\x01\x11 \x0c`\x00\xe0\n\x11\x01\x00 `\x19\x01\x00\x03\xe0\x00\xdb\xe0\t\x08 \x1e`\x00\xe0\x01,\xc0\xe4\x00\x04\xe0\x00\x08\xe0\x005`) \x00\xe0\x01,\xe1\x00#\xe0\x00\x08\xe0\x12,\xc0?\xe1\n\x04 T`\x00\xe0\x01Y\x00\x05`\x0f \x11\xe0\x00\x08\xe0\x12Y\xe1\x00:\xe0\x00\x08\xe0\x12,\x00\x07 U@\x00\x00\x04\xe0\x00\x08\xe0\x12,\xe1\x00\x82\xe0\x00\x08\xe0\x12,\xe1\x00\x9d\xe0\x00\x08\xe0\x12,\xe1\x00\xf7\xe0\x08#\x01\x00`\xc1z\x00@ \x0c@\x00\xc0\x07\xa0\x00\x00\xff\xa0\x00\xa0\x0e\xe0P\x00\xc0\x99\xe00\x00\x01\xfcv\x80C\x00\xfd\xa0\x07\x00\xfe\xa0\x07\x00\xff\xa0\x07\x02\xc0[\t\xe08c\xe0\xff\x00\xe04\x00\xc2\xb0\x07GrB_BOOL#\x88\xa0\x00\xe0\x00\x08\xc3\xe1\x01\x00\x00\xc3\n\xe0\x00\x00\xc2\xca@=\x04INT32\xe0\x015\xe3\x007\xe0\x12>\x00\x0b\xa0H@>\x00U\xa0?\xc2\x16\xe0\n?\xe0\x00\x00\xe0\x13v\xc0$\xe0\x01v\xe0\x00\x00\xe0\x03\xeb m\x008\xe0\x01,\xe0\n5\xe3\x0f\x8a\xc6R\xa3\x89\x00\xff\xc0\x0f\xe0O\x00\xc1\x0f\xe00\x00\xc3j\xc3z\xc3\x8a\xc3\x9a\xc3\xaa\xe0\xce\x00\xe18?\xe0W\x00\xc3T\xe0\x00\xa8\xe2\x03\xa6\x83\x92\xc0\x1a\xe3\n\x13\x00x\xe0\x02\x9e@&F@B\xfaB\xd1G@G\x17F\xee@e@XC:Cv\x00\x0c 7\x00\r \x03\x00\x0e \x03\x00\x0f \x03\x00\x10 \x03\x00\x11 \x03\x00\x12 \x03\x00\x13 \x03\x00\x14 \x03\x00\x15 \x03\x00\x16 \x03\x00\x17 \x03\x00\x18 \x03\x00\x19 \x03\x00\x1a \x03\x00\x1b \x03\x00\x1c \x03\x00\x1d \x03`P@\x00C\xc3#TD\x02\xc3\x12\x00\x04\xc0\x9c@\x90\x80\x00\x00|\x80\x06`\x00\xe0k\xae`\x9a@\xff@\x00@\xb2\xc4v\x00\x1f@\x10 \x00\x00\x04\xc0\xa1\xe0\x01\xb3\xc0\xc5@\x00\xe0k\xb3\xe1&b\xe0\x00\x00A\xee@\x00@\xe6!\x99\xe4-\xee\xc0\x00$\xe9`\x00\xc0\x0f\xe0O\x00A`\xe04\x00\xc4\xce\xc4\xde\xc4\xee\xc4\xfe\xc5\x0e\xe0\xff\x00\xe0p\x00\xe2\x03\x9e\x84\xe6\xc0\x8a\xe0\x00\x08\xe3\x01\x83D\xbe\xe0\x04\x00D\xc7@\x00\xa2\xdcDv@\x0e@\x00\xe5\n%\xe0\x08>\xe4\x0b\x02\xc2z\xe0\n?\xe0\x00\x00\xe0\x13v\xc0$\xe0\x01\xb5\xe0\x00\x00\xe0\x03\xeb\xe3\xe1\x8a\xc3j\xc3z\xc3\x8a\xc3\x9a\xc3\xaa\xe0\xff\x00\xe0p\x00\xe2\x03\x9e\xe3\xff\x8a`\x00\xec\x0f\x04\xc0\x00g\x12 \x00\xc0\x0f\xe0O\x00\xc4\x9a\xe00\x00\xc3j\xc3z\xc3\x8a\xc3\x9a\xc3\xaa\xe0\xff\x00\xe0p\x00\xe3\xff\x8a\xa0\x00\xe7\x01K\xe3\xc0\x8a\xc3j\xc3z\xc3\x8a\xc3\x9a\xc3\xaa\xe0\xff\x00\xe0p\x00\xe3\xff\x8a\xa0\x00\xe3\x11\x8a\xe6\x07\x9d'\x10`\x00\xa08\xe0P\x00\xe0\x07w\xe0(\x00\xc3j\xc3z\xc3\x8a\xc3\x9a\xc3\xaa\xe0\xff\x00\xe0g\x00\xed\x08\xb6\xe3\x12\x92\xc0+\xe2\x01\xa6\xc0\x11\xe0\x00\x00\xed\x13\xbc\xc0,\xe0\x12>\xee&3\xc0Q\x03p\x80\xcc\x06b\xa9\xe0%~\xe0\x00\x00\xe0\x03\xf3\xee(;`x \x00r\xf7 \x00c\x97 \x00\xc0\x0f\xe0O\x00\xc0w\xe00\x00\xc3z\xc3\x8a\xc3\x9a\xc3\xaa\xc3\xba\xe0\xce\x00\xe18?\xe0W\x00\xc2\xdd\xe0\x00\xa8\xe2\x03\xa6\x8eC\xc0\x1a\xe3\n[\xf5\xa6R\xd6\x13@\x00@\xd5\xf7gdc\xad\xe4\x0b~\xf6\x1e\xb5\xe0l\x00\xe4\n\xee`\xc7 \x00\xf8\n\x18\xe0\x00\x00\xe2\x03G\xe40\xee\xc0\x00$\xe9`\x00\xc0\x0f\xe0O\x00B\x14\xe04\x00\xc4\xce\xc4\xde\xc4\xee\xc4\xfe\xc5\x0e\xe0\xff\x00\xe0g\x00\xc4\xee\xe0\x00\x00\xe2\x03\xa6\x84\xee\xc0\x1a\xe4\n\xee\xe0\x08=\xe3\n\x1b\xe0#>\xe4\x0b\n\xc2\x82\xe0I~\xe0\x00\x00\xe0\x03\xf3\xe3\x15\x9a\x01\x00\x00\x00\x0b\x00\x93\x86\xb4M\xb59\xd4\xbf",
    b'{x}x_18ad8c69-8abb-4411-b74c-83240285374c': b'\x07\x81\x82\xb6\xa9\x85\xd6\xadh\x13\x05\xc3@\xedBs\x02\x00\x02\x00\x80\x00\x03x\x00\x04\x1e\x80\t\x01\x00\x04 \x03`\x00\xe0\n\x08\x00\x01`\x18\xe0\x03\x1a\x00\x03 \r@\x00\xe0\x00\x1a\x00\x00\xc0R\x00v\xe0\x01\x13\xe0\x00I\xe0\x00\x1c\x00N\xe0\x01\x13\xe0\x00\x1c\xe0\x01\x08\xe0\x00f\xe0\x00\x08\x00\n ;@\x00\x01\x04\x14@\x05 \x00\xe0\x01\x1a \x0c`\x00\x02\x04\x00 `\x07\x02\x00\x03\x15 \x04@\x00\x00\x04\xe0\x00\x08\xe0\x00G@\x16@\x00\xe0\x01,\x00\x16@\x0e \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x17 (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x18@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x19 (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x1a@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x1b (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x1c@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x1d (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x82^\x01\x00\x00\x00\x0b\x00j\xfb\xb1\xa6\x86{\xd6|',
    b'{x}x_18ad8c69-8abb-4d60-8b2f-21aa8654cb2f': b'\x07\x81\x82\xb6\xa9\x85\xd6\xadh\x13\x05\xc3@\xe4Bs\x02\x00\x02\x00\x80\x00\x03x\x00\x04\x1e\x80\t\x01\x00\x04 \x03`\x00\xe0\n\x08\x00\x01`\x18\xe0\x03\x1a\x00\x03 \r@\x00\xe0\x00\x1a\x00\x00\xc0R\x00v\xe0\x01\x13\xe0\x00I\xe0\x00\x1c\x00N\xe0\x01\x13\xe0\x00\x1c\xe0\x01\x08\xe0\x00f\xe0\x00\x08\x00\n ;@\x00\xe0\x01\x08\xe0\x00\x1a@\x16@\x00\x02\x04\x00 @\x06\x03\x00\x00\x03\x0b \x04@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x0c@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\r (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x0e@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x0f (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x10@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x11 (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x12@) \x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x13 (@\x00\x00\x04\xe0\x00\x08\xe0\x12,\x00\x14@) \x00\x00\x0b\x003\xcd\x1cg\xa7\xb5\xd5$'
}

# test to see if replication works as expected when importing data
# RedisGraph should replicate all data using virtual keys mechanism
# in case we imported part of the data validate that we replicate it correctly.

class testReplicationState():
    @classmethod
    def setup_class(cls):
        # skip test if we're running under sanitizer
        if SANITIZER:
            pytest.skip("sanitizer is not working correctly with replication")

        cls.env, cls.db = Env(useSlaves=True, env='oss', moduleArgs='VKEY_MAX_ENTITY_COUNT 10')
        cls.master = cls.env.getConnection()
        cls.slave = cls.env.getSlaveConnection()
        info = cls.slave.info("Replication")
        cls.master_host = info["master_host"]
        cls.master_port = info["master_port"]
        cls.connection_state = Connection.Connected

    # check that the expected key count exists in both master and slave
    def _check(self, keys_master, keys_slave):
        if keys_master is not None:
            keys = self.master.keys('*')
            if len(keys) != keys_master:
                return False
        if keys_slave is not None:
            # the WAIT command forces master slave sync to complete
            self.master.execute_command("WAIT", "1", "0")
            keys = self.slave.keys('*')
            if len(keys) != keys_slave:
                return False
            if keys_master is not None:
                keys = self.master.keys('*')
                if len(keys) != keys_master:
                    return False
        return True

    # restore the key data and validate the # of keys
    def _step(self, key, keys_master):
        self.master.restore(key, '0', keys[key])
        return self._check(keys_master, None)

    # validate that the imported data exists in both master and slave
    def _test_data(self):
        expected = [[i] for i in range(1, 31)]
        q = "MATCH (n:N) RETURN n.v"
        result = self.master.execute_command("GRAPH.RO_QUERY", "x", q)
        if result[1] != expected:
            return False

        result = self.slave.execute_command("GRAPH.RO_QUERY", "x", q)
        return result[1] == expected
    
    def _connect_replication(self):
        if self.connection_state == Connection.Disconnected:
            self.slave.slaveof(self.master_host, self.master_port)
            type(self).connection_state = Connection.Connected

    def _disconnect_replication(self):
        if self.connection_state == Connection.Connected:
            self.slave.slaveof()
            type(self).connection_state = Connection.Disconnected

    def _connection_permutation(self, state, i):
        if state[i] == 1:
            self._connect_replication()   
        elif state[i] == 0:
            self._disconnect_replication()
    
    def _permutation(self, r, d):
        for i in range(r ** d):
            res = []
            for j in range(d):
                res.append((i >> j) % 2)
            yield res

    def _choose_random(self, iter, k):
        is_random = True
        if is_random:
            return random.choices(list(iter), k=k)
        return iter

    def test_replication_permutations(self):
        for scenario in self._choose_random(permutations(keys.keys()), 2):
            for connection_permutation in self._choose_random(self._permutation(2, 5), 3):
                self.master.flushall()
                if not self._check(0, 0):
                    print(f"scenario: {scenario}")
                    print(f"connection_permutation: {connection_permutation}")
                    assert False

                self._connection_permutation(connection_permutation, 0)

                aux = self.master.execute_command("GRAPH.DEBUG", "AUX", "START")
                assert aux == 1

                self._connection_permutation(connection_permutation, 1)

                if not self._step(scenario[0], 1):
                    print(f"scenario: {scenario}")
                    print(f"connection_permutation: {connection_permutation}")
                    assert False

                self._connection_permutation(connection_permutation, 2)

                if not self._step(scenario[1], 2):
                    print(f"scenario: {scenario}")
                    print(f"connection_permutation: {connection_permutation}")
                    assert False

                self._connection_permutation(connection_permutation, 3)

                if not self._step(scenario[2], 3):
                    print(f"scenario: {scenario}")
                    print(f"connection_permutation: {connection_permutation}")
                    assert False

                self._connection_permutation(connection_permutation, 4)

                aux = self.master.execute_command("GRAPH.DEBUG", "AUX", "END")
                assert aux == 0

                self._connect_replication()

                if not self._check(1, 1):
                    print(f"scenario: {scenario}")
                    print(f"connection_permutation: {connection_permutation}")
                    assert False

                if not self._test_data():
                    print(f"scenario: {scenario}")
                    print(f"connection_permutation: {connection_permutation}")
                    assert False



class testVectorIndexReplication():
    """A replica's vector indexes after a full sync, and through a failover."""

    @classmethod
    def setup_class(cls):
        if SANITIZER:
            pytest.skip("sanitizer is not working correctly with replication")
        cls.env, cls.db = Env(useSlaves=True, env='oss')
        cls.primary, cls.replica = cls.env.getConnection(), cls.env.getSlaveConnection()
        # where each finds the other
        info = cls.replica.info("replication")
        cls.primary_address = (info["master_host"], info["master_port"])
        info = cls.primary.info("replication")["slave0"]
        cls.replica_address = (info["ip"], info["port"])

    @classmethod
    def teardown_class(cls):
        # CI's classes share the servers: the next one needs the replica attached
        cls.replica.slaveof(*cls.primary_address)

    def setup_method(self):
        for conn in (self.primary, self.replica):
            conn.slaveof()
            conn.flushall()

    def teardown_method(self):
        for conn in (self.primary, self.replica):
            conn.slaveof()
            slow_index_builds(conn, slow=False)

    # `replica` loads `primary`'s data in a full sync, which it has done once this returns.
    def full_sync(self, replica, primary, address):
        before = primary.info("stats")["sync_full"]
        replica.slaveof(*address)
        deadline = time.monotonic() + 60
        while True:
            info = replica.info("replication")
            if info["master_link_status"] == "up" and not info["master_sync_in_progress"]:
                break
            assert time.monotonic() < deadline, info
            time.sleep(0.01)
        assert primary.info("stats")["sync_full"] == before + 1

    def test_the_options_survive_a_full_sync(self):
        create_option_indexes(Graph(self.primary, "g"))
        self.full_sync(self.replica, self.primary, self.primary_address)
        check_option_indexes(Graph(self.replica, "g"))

    @pytest.mark.skipif(not NATIVE, reason="RediSearch builds the index")
    def test_a_full_sync_and_a_failover_build_beside_the_clients(self):
        create_vectors_to_load(Graph(self.primary, "g"))
        slow_index_builds(self.primary)
        slow_index_builds(self.replica)
        self.full_sync(self.replica, self.primary, self.primary_address)
        promoted = Graph(self.replica, "g")

        # the build goes on in the new primary, which takes writes
        def promote_and_write():
            self.replica.slaveof()
            promoted.query("UNWIND range(1, 5) AS i CREATE (:V {v: vecf32([i, 0.5])})")
            return 5

        check_builds_beside_the_server(promoted, self.env.replica_host, self.env.replica_port,
                                       meanwhile=promote_and_write)

        # the old primary took a write of its own, so it loads all of the new one's data
        Graph(self.primary, "g").query("CREATE (:V {v: vecf32([1, 1])})")
        self.full_sync(self.primary, self.replica, self.replica_address)
        assert Graph(self.primary, "g").ro_query("MATCH (n:V) RETURN count(n)").result_set == [[205]]
        check_builds_beside_the_server(Graph(self.primary, "g"), self.env.host, self.env.port, nodes=205)
