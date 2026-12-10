import os
import time
import subprocess
from graph_utils import graph_eq
from redis import ResponseError
from common import Env, Environment, Graph, SANITIZER, VALGRIND

SRC_ID  = "{copy_aof}_src"
DEST_ID = "{copy_aof}_dest"


def replica_aof_path(replica):
    # path of the replica's current incremental AOF, located via the manifest
    aof_dir = os.path.join(replica.config_get("dir")["dir"],
            replica.config_get("appenddirname")["appenddirname"])
    manifest = replica.config_get("appendfilename")["appendfilename"] + \
            ".manifest"

    incr_name = None
    with open(os.path.join(aof_dir, manifest)) as f:
        for line in f:
            tokens = line.split()
            fields = dict(zip(tokens[0::2], tokens[1::2]))
            if fields.get("type") == "i":
                incr_name = fields["file"]

    return None if incr_name is None else os.path.join(aof_dir, incr_name)


def replica_incr_aof(replica):
    # content of the replica's current incremental AOF
    path = replica_aof_path(replica)
    if path is None:
        return b""
    with open(path, "rb") as f:
        return f.read()


def wait_replica_aof_settled(env, replica):
    # after its full sync the replica rewrites its AOF, folding everything
    # it holds into a new base. a copy made before that rewrite completes
    # lands in the base, where the bug doesn't show, so wait it out
    replica.config_set("appendfsync", "always")
    deadline = time.time() + 30
    while time.time() < deadline:
        repl = replica.info("replication")
        pers = replica.info("persistence")
        if (repl.get("master_link_status") == "up" and
                pers.get("aof_rewrites", 0) >= 1 and
                pers.get("aof_rewrite_in_progress") == 0 and
                pers.get("aof_rewrite_scheduled") == 0):
            return
        time.sleep(0.2)

    env.assertTrue(False, message="replica AOF rewrite didn't finish")


def wait_replica_aof(env, replica, marker):
    # wait until the replica's incremental AOF holds `marker`, the last
    # write, so everything before it has been logged too
    deadline = time.time() + 30
    while time.time() < deadline:
        aof = replica_incr_aof(replica)
        if marker in aof:
            return aof
        time.sleep(0.2)

    env.assertTrue(False, message="replica AOF never caught up")
    return b""


def graph_copy(conn, src, dest):
    # GRAPH.COPY forks; retry on fork errors for up to a minute
    deadline = time.time() + 60
    while True:
        try:
            return conn.execute_command("GRAPH.COPY", src, dest)
        except ResponseError as e:
            if "could not fork" in str(e).lower() and \
                    time.time() + 5 <= deadline:
                time.sleep(5)
            else:
                raise


# a GRAPH.COPY on the master reaches its replica as GRAPH.RESTORE. the replica
# must log that GRAPH.RESTORE to its own AOF (and pass it on to its own
# replicas). it used to apply it in memory only: writes made to the copy
# afterwards were logged as GRAPH.EFFECTs, and on restart the replica replayed
# them against a graph that didn't exist in its AOF, so it could not load
# (a SIGSEGV in GraphContext_GetSchemaByID before the schema id was
# range-checked, a divergence shutdown after).
class testGraphCopyReplicaAOF():
    def __init__(self):
        # replication timing doesn't play well with Valgrind/sanitizers
        if VALGRIND or SANITIZER:
            Environment.skip(None)

        self.env, self.db = Env(env='oss', useSlaves=True, useAof=True,
                                enableDebugCommand=True)

    def test_copy_survives_replica_aof_reload(self):
        env     = self.env
        master  = env.getConnection()
        replica = env.getSlaveConnection()

        wait_replica_aof_settled(env, replica)

        src = Graph(master, SRC_ID)
        src.query("CREATE (:A {v: 1})")

        # copy it, then write to the copy
        graph_copy(master, SRC_ID, DEST_ID)

        dest = Graph(master, DEST_ID)
        dest.query("CREATE INDEX FOR (n:A) ON (n.v)")
        dest.query("CREATE (:A {v: 'after copy'})")
        marker = b"after copy"

        master.execute_command("WAIT", "1", "0")

        # the replica logged the copy itself, not only the writes made to it
        aof = wait_replica_aof(env, replica, marker)
        env.assertTrue(b"GRAPH.RESTORE" in aof,
                message="replica AOF holds writes to the copy but not the copy")

        # replay the replica's AOF: the copy and its index come back
        replica.execute_command("DEBUG", "LOADAOF")
        env.assertEquals(replica.ping(), True)

        replica_dest = Graph(replica, DEST_ID)
        env.assertTrue(graph_eq(dest, replica_dest))

        # graph_eq doesn't compare indexes
        q = ("CALL db.indexes() YIELD label, properties "
             "RETURN label, properties")
        env.assertEquals(replica_dest.ro_query(q).result_set, [["A", ["v"]]])


# the master replicates GRAPH.RESTORE only after finding the destination key
# empty, so a replica that receives one and finds the key taken holds a graph
# its master doesn't. it used to reply with an error, which nobody reads on a
# replication link, and keep its own graph: diverged, silently and for good.
# it must force a full resync instead, as GRAPH.EFFECT does
#
# lives in its own Env: it forces a full resync
class testRestoreDivergenceResync():
    def __init__(self):
        # replication timing doesn't play well with Valgrind/sanitizers
        if VALGRIND or SANITIZER:
            Environment.skip(None)

        self.env, self.db = Env(env='oss', useSlaves=True,
                                enableDebugCommand=True)

    def test_restore_onto_existing_key_forces_resync(self):
        env     = self.env
        master  = env.getConnection()
        replica = env.getSlaveConnection()

        src = Graph(master, SRC_ID)
        src.query("CREATE (:A {v: 1})-[:R]->(:B {v: 2})")
        master.execute_command("WAIT", "1", "0")

        # a graph under the copy's name, on the replica only
        replica.config_set("slave-read-only", "no")
        Graph(replica, DEST_ID).query("CREATE (:Stale {v: 0})")
        replica.config_set("slave-read-only", "yes")

        sync_full_before = master.info()["sync_full"]

        # the master finds DEST_ID free, copies, replicates GRAPH.RESTORE
        graph_copy(master, SRC_ID, DEST_ID)

        # the replica finds DEST_ID taken: it must resync from the master
        deadline = time.time() + 30
        resynced = False
        while time.time() < deadline:
            info = master.info()
            if (info["sync_full"] > sync_full_before and
                    info["connected_slaves"] >= 1):
                resynced = True
                break
            time.sleep(0.5)

        env.assertTrue(resynced)

        # after the full resync the replica holds the master's copy, not its
        # own stale graph
        master.execute_command("WAIT", "1", "5000")
        dest = Graph(master, DEST_ID)
        replica_dest = Graph(replica, DEST_ID)

        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if graph_eq(dest, replica_dest):
                    break
            except Exception:
                pass  # replica still loading the full sync payload
            time.sleep(0.5)

        env.assertTrue(graph_eq(dest, replica_dest))
        res = replica_dest.ro_query("MATCH (n:Stale) RETURN count(n)")
        env.assertEquals(res.result_set[0][0], 0)


# the AOF logs GRAPH.RESTORE at the point the key was installed, so replaying
# one that finds the key taken means the file doesn't describe what this node
# held. loading must stop, as it does for a GRAPH.EFFECT that doesn't apply,
# instead of skipping the copy and loading on
#
# lives in its own Env: it kills the replica process
class testRestoreDivergenceOnLoad():
    def __init__(self):
        # replication timing doesn't play well with Valgrind/sanitizers
        if VALGRIND or SANITIZER:
            Environment.skip(None)

        self.env, self.db = Env(env='oss', useSlaves=True, useAof=True,
                                enableDebugCommand=True)

    def test_restore_onto_existing_key_stops_aof_load(self):
        env     = self.env
        master  = env.getConnection()
        replica = env.getSlaveConnection()

        wait_replica_aof_settled(env, replica)

        src = Graph(master, SRC_ID)
        src.query("CREATE (:A {v: 1})-[:R]->(:B {v: 2})")
        master.execute_command("WAIT", "1", "0")
        wait_replica_aof(env, replica, SRC_ID.encode())

        # copy, and capture exactly the bytes the replica logged for it
        incr_path = replica_aof_path(replica)
        size_before = os.path.getsize(incr_path)

        graph_copy(master, SRC_ID, DEST_ID)
        master.execute_command("WAIT", "1", "0")
        aof = wait_replica_aof(env, replica, b"GRAPH.RESTORE")

        restore_bytes = aof[size_before:]
        env.assertTrue(b"GRAPH.RESTORE" in restore_bytes)

        # log the same GRAPH.RESTORE twice: replaying the file, the second
        # one finds the key the first one installed
        with open(incr_path, "ab") as f:
            f.write(restore_bytes)

        try:
            replica.execute_command("DEBUG", "LOADAOF")
        except Exception:
            pass

        # a clean exit(1) from the divergence guard, not a signal (a crash)
        # and not a replica that loaded on
        slave_process = env.envRunner.slaveProcess
        try:
            exit_code = slave_process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            slave_process.kill()
            slave_process.wait()
            exit_code = None
        env.envRunner.slaveProcess = None
        env.assertEquals(exit_code, 1,
                message="replica must stop loading, it loaded on")

        log_name = env.envRunner._getFileName("slave", ".log")
        try:
            with open(os.path.join(env.logDir, log_name)) as f:
                log = f.read()
        except FileNotFoundError:
            return

        env.assertContains("GRAPH.RESTORE", log)
        env.assertContains("while loading from disk", log)
