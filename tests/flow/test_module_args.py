import os
import subprocess
import tempfile
import time
from common import *
from infra.local import module_path, self_started, server_binary, server_env
from infra.ports import reserve_port

# Module-load arguments (`--loadmodule falkordb.so NAME VALUE ...`) are parsed
# like C's `Config_Init`: names are case-insensitive, values go through the same
# validation as GRAPH.CONFIG SET, and an invalid value, an unknown name or an
# odd argument count refuses the load (#3268).

# (module args, config to read, expected value)
ACCEPTED = [
    ("CMD_INFO YES",              "CMD_INFO",           1),
    ("cmd_info no",               "CMD_INFO",           0),
    ("DELAY_INDEXING YES",        "DELAY_INDEXING",     1),
    ("cache_size 10",             "CACHE_SIZE",         10),
    ("CACHE_SIZE 1000",           "CACHE_SIZE",         1000),
    ("ASYNC_DELETE no",           "ASYNC_DELETE",       0),
    ("async_delete No",           "ASYNC_DELETE",       0),
    ("timeout_max 7",             "TIMEOUT_MAX",        7),
    ("Thread_Count 3",            "THREAD_COUNT",       3),
    ("max_queued_queries 5",      "MAX_QUEUED_QUERIES", 5),
    ("Vkey_Max_Entity_Count 0",   "VKEY_MAX_ENTITY_COUNT", 0),
    ("node_creation_buffer 600",  "NODE_CREATION_BUFFER", 1024),
    ("TIMEOUT_DEFAULT 5 TIMEOUT_MAX 10", "TIMEOUT_DEFAULT", 5),
]

# (module args, message logged before the load is refused)
REFUSED = [
    ("CMD_INFO garbage",          "Failed setting field 'CMD_INFO'"),
    ("DELAY_INDEXING 1",          "Failed setting field 'DELAY_INDEXING'"),
    ("CACHE_SIZE 0",              "Failed setting field 'CACHE_SIZE'"),
    ("THREAD_COUNT 0",            "Failed setting field 'THREAD_COUNT'"),
    ("OMP_THREAD_COUNT 0",        "Failed setting field 'OMP_THREAD_COUNT'"),
    ("MAX_QUEUED_QUERIES 0",      "Failed setting field 'MAX_QUEUED_QUERIES'"),
    ("JS_HEAP_SIZE 5",            "JS_HEAP_SIZE must be at least 1MB (1048576)"),
    ("INDEX_BUILD_THREAD_COUNT 0",    "Failed setting field 'INDEX_BUILD_THREAD_COUNT'"),
    ("INDEX_BUILD_THREAD_COUNT 1025", "Failed setting field 'INDEX_BUILD_THREAD_COUNT'"),
    # Above the range Redis checks a config file's `graph.` lines against
    # (#4046), which C does not have: C accepts these.
    ("CACHE_SIZE 1001",           "Failed setting field 'CACHE_SIZE'"),
    ("THREAD_COUNT 1025",         "Failed setting field 'THREAD_COUNT'"),
    ("INDEX_WORKER_THREADS 1025", "Failed setting field 'INDEX_WORKER_THREADS'"),
    ("NODE_CREATION_BUFFER 1073741825", "Failed setting field 'NODE_CREATION_BUFFER'"),
    ("NODE_CREATION_BUFFER 4611686018427387905", "Failed setting field 'NODE_CREATION_BUFFER'"),
    ("JS_HEAP_SIZE 4294967297",   "JS_HEAP_SIZE must be at most 4GB (4294967296)"),
    ("JS_STACK_SIZE 4294967297",  "JS_STACK_SIZE must be at most 4GB (4294967296)"),
    ("FOO 1",                     "Encountered unknown configuration field 'FOO'"),
    # The logger reads the whole message as a printf format: a `%` in an
    # argument is written as a `%`.
    ("FOO_50%d 1",                "Encountered unknown configuration field 'FOO_50%d'"),
    ("CACHE_SIZE 50%d",           "Failed to set config value CACHE_SIZE to 50%d"),
    ("CACHE_SIZE",                "FalkorDB received 1 arguments, all configurations should be key-value pairs"),
    ("CACHE_SIZE 10 THREAD_COUNT", "FalkorDB received 3 arguments, all configurations should be key-value pairs"),
    ("TIMEOUT 10 TIMEOUT_MAX 10", "The TIMEOUT configuration parameter should be removed"),
    ("TIMEOUT_MAX 10 TIMEOUT 10", "The TIMEOUT configuration parameter is deprecated"),
    ("TIMEOUT_DEFAULT 10 TIMEOUT_MAX 5", "TIMEOUT_MAX configuration parameter cannot be set to a value lower than TIMEOUT_DEFAULT"),
]

# C configs this engine accepts but does not act on
IGNORED = ["ASYNC_DELETE", "DELAY_INDEXING", "DELTA_MAX_PENDING_CHANGES", "EFFECTS_THRESHOLD"]

DEFAULTS = {
    "TIMEOUT": 0,
    "TIMEOUT_DEFAULT": 0,
    "TIMEOUT_MAX": 0,
    "CACHE_SIZE": 25,
    "ASYNC_DELETE": 1,
    "RESULTSET_SIZE": -1,
    "VKEY_MAX_ENTITY_COUNT": 100000,
    "QUERY_MEM_CAPACITY": 0,
    "DELTA_MAX_PENDING_CHANGES": 10000,
    "NODE_CREATION_BUFFER": 16384,
    "CMD_INFO": 1,
    "MAX_INFO_QUERIES": 1000,
    "EFFECTS_THRESHOLD": 300,
    "DELAY_INDEXING": 0,
    "IMPORT_FOLDER": "/var/lib/FalkorDB/import/",
    "TEMP_FOLDER": "/tmp",
    "JS_HEAP_SIZE": 268435456,
    "JS_STACK_SIZE": 1048576,
    "WRITE_LOCK_POLL_INTERVAL": 5,
}


# The largest value of each config registered with Redis that a module argument
# can set. `CONFIG REWRITE` saves such a config as a `graph.` line, and the next
# start checks that line against the registered range (#4046).
REGISTERED_MAXIMA = [
    ("CACHE_SIZE",           1000),
    ("THREAD_COUNT",         1024),
    # RediSearch takes at most 16 workers; above that the module reports 0,
    # which is the default and is not saved.
    ("INDEX_WORKER_THREADS", 16),
    ("NODE_CREATION_BUFFER", 1073741824),
    ("JS_HEAP_SIZE",         4294967296),
    ("JS_STACK_SIZE",        4294967296),
]


def _serve_from_config(conf, port, log):
    """Start a server from the config file `conf` and return (process,
    connection), or raise with its log if it exits before answering."""
    proc = self_started(subprocess.Popen([server_binary(), conf],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         env=server_env()))
    conn = redis.Redis(port=port, decode_responses=True)
    deadline = time.monotonic() + 30
    while True:
        try:
            conn.ping()
            return proc, conn
        except redis.ConnectionError:
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                raise AssertionError(f"the server did not start: {read_log(log)}")
            time.sleep(0.05)


def _stop(proc, conn):
    conn.shutdown(nosave=True)
    assert wait_for_exit(proc, 30) is not None


def _load_locally(module_args):
    """Start a server with the module and `module_args`, without listening
    on a port (so it exits right after loading the module), and return
    (exit code, or None if it did not exit, and its log)."""
    proc, log = start_local_server(tempfile.mkdtemp(), "--save", "",
                                   module_args=module_args.split())
    return wait_for_exit(proc, 20), read_log(log)


class testModuleArgs():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()

    def test01_defaults(self):
        """No module arguments: every config keeps its default."""
        for name, expected in DEFAULTS.items():
            assert self.db.config_get(name) == expected, name

    def test02_accepted(self):
        """Valid arguments take effect, whatever the case of their name."""
        for args, name, expected in ACCEPTED:
            env, db = Env(moduleArgs=args)
            assert db.config_get(name) == expected, args

    def test03_refused(self):
        """Invalid arguments refuse the load, as in C."""
        if SANITIZER:
            # a refused load exits with the module half-initialised
            self.env.skip()

        for args, err in REFUSED:
            loaded = True
            try:
                env, _ = Env(moduleArgs=args)
                env.getConnection().ping()
            except Exception:
                loaded = False
            assert not loaded, args

        # Locally, also check the server exits and logs why.
        if os.getenv("FALKORDB_TEST_IMAGE"):
            return
        for args, err in REFUSED:
            rc, log = _load_locally(args)
            assert rc != None, args
            assert rc != 0, args
            assert err in log, args
            assert "initialization failed. Module not loaded" in log, args

    def test04_ignored_configs_logged(self):
        """C configs this engine does not act on are accepted, stored, and
        logged as deprecated."""
        args = "ASYNC_DELETE no delay_indexing yes DELTA_MAX_PENDING_CHANGES 5 EFFECTS_THRESHOLD 7"
        env, db = Env(moduleArgs=args)
        assert db.config_get("ASYNC_DELETE") == 0
        assert db.config_get("DELAY_INDEXING") == 1
        assert db.config_get("DELTA_MAX_PENDING_CHANGES") == 5
        assert db.config_get("EFFECTS_THRESHOLD") == 7
        if env.log_path is not None:
            with open(env.log_path) as f:
                log = f.read()
            for name in IGNORED:
                assert f"configuration field '{name}' is deprecated and has no effect" in log

    def test05_index_build_thread_count(self):
        """INDEX_BUILD_THREAD_COUNT, a load-time setting of this engine's own,
        takes effect whatever the case of its name. GRAPH.CONFIG does not list
        it (its list mirrors C's), so it is read through Redis's CONFIG. Its
        default is 4."""
        text = lambda s: s if isinstance(s, str) else s.decode()
        for args, expected in (("index_build_thread_count 3", "3"), (None, "4")):
            env, _ = Env(moduleArgs=args)
            reply = env.getConnection().config_get("graph.INDEX_BUILD_THREAD_COUNT")
            assert {text(k): text(v) for k, v in reply.items()} == {"graph.INDEX_BUILD_THREAD_COUNT": expected}

    def test06_rewritten_config_loads_again(self):
        """The largest value a module argument can give a config registered
        with Redis survives `CONFIG REWRITE` and a restart (#4046)."""
        if os.getenv("FALKORDB_TEST_IMAGE"):
            pytest.skip("starts a server of its own from a local config file")

        args = " ".join(f"{name} {value}" for name, value in REGISTERED_MAXIMA)
        with tempfile.TemporaryDirectory() as workdir:
            conf = os.path.join(workdir, "server.conf")
            log = os.path.join(workdir, "server.log")
            reservation = reserve_port()
            port = reservation.port
            with open(conf, "w") as f:
                f.write(f"port {port}\nbind 127.0.0.1\ndir {workdir}\nsave \"\"\n"
                        f"logfile {log}\nloadmodule {module_path()} {args}\n")
            reservation.release()

            proc, conn = _serve_from_config(conf, port, log)
            try:
                conn.execute_command("CONFIG", "REWRITE")
            finally:
                _stop(proc, conn)

            # Each value is now in the file twice: as a module argument, and as
            # the `graph.` line Redis checks against the registered range.
            with open(conf) as f:
                rewritten = f.read().lower()
            for name, value in REGISTERED_MAXIMA:
                assert f"graph.{name.lower()} {value}" in rewritten, name

            proc, conn = _serve_from_config(conf, port, log)
            try:
                for name, value in REGISTERED_MAXIMA:
                    assert conn.execute_command("GRAPH.CONFIG", "GET", name) == [name, value], name
            finally:
                _stop(proc, conn)

    def test07_refused_temp_folder_is_named_verbatim(self):
        """A `graph.TEMP_FOLDER` setting that is missing or not writable
        refuses the load, and the log names the folder as it is, `%` included."""
        if os.getenv("FALKORDB_TEST_IMAGE"):
            pytest.skip("needs folders of the server's own file system")
        if SANITIZER:
            # a refused load exits with the module half-initialised
            pytest.skip("a refused load is not clean under sanitizers")

        with tempfile.TemporaryDirectory() as workdir:
            missing = os.path.join(workdir, "missing_50%d")
            refused = [(missing, f"TEMP_FOLDER '{missing}' is not a valid directory")]
            if os.geteuid() != 0:  # root can write to any folder
                read_only = os.path.join(workdir, "read_only_50%d")
                os.mkdir(read_only, 0o500)
                refused.append((read_only, f"TEMP_FOLDER '{read_only}' is not writable"))
            for folder, err in refused:
                proc, log = start_local_server(workdir, "--save", "", "--graph.TEMP_FOLDER", folder)
                assert wait_for_exit(proc, 20) not in (None, 0), folder
                assert err in read_log(log)
