"""Local backend: one server subprocess per test class.

This is the local-development counterpart to the CI docker backends, and it
is deliberately shaped to match CI spawn mode 1:1 — a fresh server per
`Env()` call, module args passed at load time via `--loadmodule`, replicas
and cluster shards as sibling processes. Reusing a server across classes whose
parameters match would make local runs diverge from CI in exactly the cases
that matter (leftover keys, leftover configs), so none is reused.
"""

import atexit
import itertools
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time

from . import per_test_coverage
from .clients import make_client, probe_client
from .ports import reserve_port

FLOW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOW_DIR = os.path.join(FLOW_DIR, "flow")
LOG_DIR = os.path.join(FLOW_DIR, "logs")
SERVER_CONF = os.path.join(FLOW_DIR, "server.conf")
REPO_ROOT = os.path.dirname(os.path.dirname(FLOW_DIR))


def _child_env():
    """The environment for a spawned server.

    A coverage build writes its profile to LLVM_PROFILE_FILE, by default
    `default_%m.profraw` in the process's working directory. The server chdir()s
    into `--dir`, a temp directory that is deleted when the server stops, so
    the profile would be written there and lost, and the coverage job's
    `find .` would find nothing. Pin it to the workspace; `%p` keeps the
    many servers one run spawns from overwriting each other.
    """
    env = dict(os.environ)
    if env.get("CODE_COVERAGE") and not env.get("LLVM_PROFILE_FILE"):
        env["LLVM_PROFILE_FILE"] = os.path.join(
            REPO_ROOT, "target", "profraw", "falkordb-%p-%m.profraw")
    return env


def server_env():
    """The environment for a server a test starts on its own, outside Env()
    (tests/flow/common.py `start_local_server`): the harness's, so that under a
    coverage build its profile lands with the others instead of in its --dir."""
    return _child_env()


# The servers tests started on their own (`self_started`), for per-test
# coverage to notice one that stops without writing its profile.
_SELF_STARTED = []


def self_started(proc):
    """Register `proc`, a server a test started on its own with server_env(); returns it."""
    _SELF_STARTED.append(proc)
    return proc


def _profile_dir():
    """Where the servers write their coverage profiles (LLVM_PROFILE_FILE's folder)."""
    return os.path.dirname(_child_env().get("LLVM_PROFILE_FILE", ""))


def coverage_before_call(nodeid):
    """Right before a test's body: file what the servers ran so far under its class
    (FLOW_COVERAGE_PER_TEST, tests/infra/per_test_coverage.py)."""
    per_test_coverage.before_call(nodeid, list(_LIVE_PROCS), _profile_dir(), make_client)


def coverage_after_call(nodeid, cut_short=None):
    """Right after a test's body: file what the servers ran during it under the test.
    `cut_short`: why the body did not run to its end, if it did not."""
    per_test_coverage.after_call(nodeid, list(_LIVE_PROCS), _profile_dir(), make_client,
                                 list(_SELF_STARTED), cut_short)


def coverage_after_test(nodeid):
    """After a test's tear-down: file what the servers ran since its body under its class."""
    per_test_coverage.after_test(nodeid, list(_LIVE_PROCS), _profile_dir(), list(_SELF_STARTED))
    _SELF_STARTED[:] = [p for p in _SELF_STARTED if p.poll() is None]


# Module args whose value is a filesystem path. Callers write them relative
# to the repo root, but the server chdir()s into `--dir` before loading modules
# (and the docker backends need to bind-mount them), so both backends have
# to recognise them.
_PATH_ARG_KEYS = ("IMPORT_FOLDER", "TEMP_FOLDER")

# Every ServerProcess that has been started and not yet cleaned up. A spawn
# can outlive its owner: if a later step of LocalBackend.__init__ raises
# (replication never comes up, cluster bootstrap fails), Env() never returns,
# so the backend is never registered for teardown and nothing else knows the
# process exists. Orphans survive pytest's exit and keep holding ports out of
# the worker's band, so repeated failures exhaust it. The docker backend has
# the same safety net for containers.
_LIVE_PROCS = []
# Monotonic across the whole worker process. len(self.nodes) is per-backend
# and restarts at 0 for every Env(), so it does not distinguish the servers
# of two classes — or of two environments alive at once within one class,
# which test_config/test_timeout/test_cache/test_graph_copy all create.
_NAME_SEQ = itertools.count()


def _reap_orphans():
    for node in list(_LIVE_PROCS):
        try:
            node.cleanup()
        except Exception:
            pass


atexit.register(_reap_orphans)


def server_binary():
    """The server executable to spawn: `<server>-server`, found on PATH.

    FALKORDB_SERVER picks `valkey` (the default) or `redis`, exactly as
    flow.sh and tests/common.py do, so one setting steers every suite.
    """
    server = os.environ.get("FALKORDB_SERVER") or "valkey"
    if server not in ("redis", "valkey"):
        raise ValueError(f"FALKORDB_SERVER must be redis or valkey, not {server!r}")
    name = f"{server}-server"
    # An absolute path where one is found, so callers can both check it
    # exists and hand it to Popen.
    return shutil.which(name) or name


def module_path():
    """Absolute path to the module built for the current platform.

    Honours the same TARGET / RELEASE contract as flow.sh and
    tests/common.py so a single build serves every suite.
    """
    explicit = os.environ.get("TARGET")
    if explicit:
        return os.path.abspath(explicit)
    target_dir = os.environ.get("TARGET_DIR")
    if not target_dir:
        release = os.environ.get("RELEASE", "").lower() in ("1", "true", "yes")
        target_dir = os.path.join("target", "release" if release else "debug")
    name = "libfalkordb.dylib" if platform.system() == "Darwin" else "libfalkordb.so"
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_root = os.path.dirname(repo_root)
    return os.path.abspath(os.path.join(repo_root, target_dir, name))


def _absolutize_paths(toks):
    """Resolve relative path-shaped module args against the caller's cwd.

    the server chdir()s into `--dir` before it loads modules, so a relative
    `IMPORT_FOLDER data/` would resolve against the throwaway working
    directory and fail to canonicalize. Callers mean "relative to where I
    started pytest", so bind that here.
    """
    out = list(toks)
    for i, tok in enumerate(out[:-1]):
        if tok in _PATH_ARG_KEYS and not os.path.isabs(out[i + 1]):
            out[i + 1] = os.path.abspath(out[i + 1])
    return out


class ServerProcess:
    """A single server process with the module loaded.

    Owns everything that must outlive a restart: the port, the working
    directory holding its RDB, and the argv needed to bring it back.
    """

    def __init__(self, name, module_args="", server_args=(), workdir=None):
        self.name = name
        self.module_args = module_args or ""
        self.server_args = list(server_args)
        self.workdir = workdir or tempfile.mkdtemp(prefix=f"falkor-{name}-")
        self.log_path = os.path.join(LOG_DIR, f"{name}.log")
        # The server's --logfile captures only what it writes itself. A Rust
        # panic payload, its backtrace, and any ASAN/LSan report go to the
        # process's stderr, which would otherwise be discarded and leave a
        # local crash with no diagnostic at all.
        self.stderr_path = os.path.join(LOG_DIR, f"{name}.stderr")
        self.proc = None
        self._stderr = None
        self.port = None
        self.host = "127.0.0.1"
        os.makedirs(LOG_DIR, exist_ok=True)

    def _argv(self, port):
        mod = module_path()
        if not os.path.exists(mod):
            raise RuntimeError(
                f"module not found at {mod}. Build it first "
                "(`cargo build --release` and run with RELEASE=1), or point "
                "TARGET at an existing build."
            )
        argv = [server_binary()]
        if os.path.exists(SERVER_CONF) and os.path.getsize(SERVER_CONF) > 0:
            argv.append(SERVER_CONF)
        argv += [
            "--port", str(port),
            "--dir", self.workdir,
            "--logfile", self.log_path,
            "--save", "",
            # flow.sh passed --enable-debug-command / --enable-protected-configs
            # for every test, so these were always on locally. Keep
            # them unconditionally: the per-Env enableDebugCommand flag then
            # stays a no-op here exactly as it is in CI services mode, rather
            # than being a third behaviour to reason about.
            "--enable-debug-command", "yes",
            "--enable-protected-configs", "yes",
            "--enable-module-command", "yes",
        ]
        argv += self.server_args
        # --loadmodule must come last: everything after the module path is
        # consumed by the module as its own load-time args.
        argv += ["--loadmodule", mod]
        if self.module_args:
            argv += _absolutize_paths(self.module_args.split())
        return argv

    def start(self, port=None):
        """Spawn the server and block until it answers PING."""
        reservation = None
        if port is None:
            reservation = reserve_port()
            port = reservation.port
        self.port = port
        argv = self._argv(port)
        # Release the reservation as late as possible: the moment it is
        # closed the port is claimable by anything else on the machine, so
        # the spawn follows immediately.
        if reservation is not None:
            reservation.release()
        self._link_fuzz_corpus()
        self._stderr = open(self.stderr_path, "ab", buffering=0)
        self.proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL,
                                     stderr=self._stderr, env=_child_env())
        # Registered before the readiness wait, not after: a module that is
        # slow to load (coverage, sanitizer) can time out below, and the
        # process is very much alive at that point.
        if self not in _LIVE_PROCS:
            _LIVE_PROCS.append(self)
        self._wait_ready()
        return self

    def _link_fuzz_corpus(self):
        """Keep `fuzz/corpus/...` reachable from the server's working dir.

        A module built with `--features fuzz` writes each query to the
        relative path `fuzz/corpus/fuzz_target_runtime/`
        (src/commands/query.rs). The server chdir()s into `--dir`, so without
        this link that write fails and the first query errors. The link is
        made only when the corpus directory exists, i.e. in the fuzz job.
        """
        corpus = os.path.join(REPO_ROOT, "fuzz", "corpus", "fuzz_target_runtime")
        link = os.path.join(self.workdir, "fuzz")
        if os.path.isdir(corpus) and not os.path.lexists(link):
            os.symlink(os.path.join(REPO_ROOT, "fuzz"), link)

    def _wait_ready(self, attempts=600, interval=0.05):
        r = probe_client(self.host, self.port)
        for _ in range(attempts):
            # A module that rejects its load-time args aborts startup. Detect
            # the dead process instead of burning the whole budget, so tests
            # that intentionally pass invalid moduleArgs fail fast and with a
            # message naming the log.
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server for {self.name} exited with code "
                    f"{self.proc.returncode} before becoming ready; "
                    f"see {self.log_path}"
                )
            try:
                if r.ping():
                    return
            except Exception:
                time.sleep(interval)
        raise RuntimeError(
            f"server at {self.host}:{self.port} ({self.name}) did not become "
            f"ready in {attempts * interval:.1f}s; see {self.log_path}"
        )

    def stop(self, save=False):
        """Stop the server, optionally persisting first.

        `save=True` is what restart_and_reload() needs: the RDB written here
        is what the restarted process loads back.
        """
        if self.proc is None or self.proc.poll() is not None:
            self.proc = None
            self._close_stderr()
            if self in _LIVE_PROCS:
                _LIVE_PROCS.remove(self)
            return
        if save:
            # Servers run with `--save ""`, so SIGTERM writes no RDB and this
            # is the only thing persisting the dataset. Swallowing a failure
            # here would restart onto an empty dir and surface as a baffling
            # "expected N nodes, got 0" several assertions later.
            try:
                make_client(self.host, self.port).save()
            except Exception as e:
                raise RuntimeError(
                    f"SAVE failed for {self.name} at {self.host}:{self.port}; "
                    f"restarting now would silently lose the dataset: {e!r}"
                ) from e
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            # SIGTERM is preferred so ASAN's at-exit leak report still prints;
            # SIGKILL only as a last resort for a wedged process.
            self.proc.kill()
            self.proc.wait(timeout=10)
        self.proc = None
        self._close_stderr()
        if self in _LIVE_PROCS:
            _LIVE_PROCS.remove(self)

    def _close_stderr(self):
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        # A clean run leaves one empty .stderr per server; keeping them would
        # bury the interesting ones in the CI artifact.
        try:
            if os.path.getsize(self.stderr_path) == 0:
                os.remove(self.stderr_path)
        except OSError:
            pass

    def restart(self, save=True):
        """Stop and start again on the same port, keeping the working dir."""
        self.stop(save=save)
        self.start(port=self.port)

    def cleanup(self):
        try:
            self.stop()
        finally:
            shutil.rmtree(self.workdir, ignore_errors=True)

    @property
    def pid(self):
        return self.proc.pid if self.proc is not None else None

    def wait(self, timeout=None):
        if self.proc is not None:
            return self.proc.wait(timeout=timeout)
        return None

    def poll(self):
        """The exit code, or None while the process is still running."""
        return self.proc.poll() if self.proc is not None else None


class LocalBackend:
    """Spawns server processes on the host for a single Env()."""

    name = "local"

    def __init__(self, module_args=None, use_slaves=False, shards=None,
                 port=None):
        self.module_args = module_args or ""
        # Bind the (single) master here instead of a reserved free port. Only
        # the root suites ask: some read the port at import time, before any
        # server exists, so it has to be the one the environment names.
        self._fixed_port = port
        self.nodes = []
        self.master = None
        self.replica = None
        self.shards = []

        # Anything raising below leaves servers already running, and Env()
        # will not have registered this backend for teardown yet — so it has
        # to reclaim its own before letting the error out.
        try:
            if shards:
                self._start_cluster(shards)
            else:
                self.master = self._spawn("master")
                if use_slaves:
                    self.replica = self._spawn(
                        "replica",
                        server_args=["--replicaof", self.master.host,
                                    str(self.master.port)],
                    )
                    wait_for_replication(self.replica.host, self.replica.port)
        except Exception:
            self.teardown()
            raise

    def _spawn(self, role, server_args=()):
        # Named off a process-wide counter so two environments alive at the
        # same time never share a log file. Several classes hold more than
        # one, and env.log_path readers (test_encode_decode) would otherwise
        # parse another server's lines.
        name = f"{role}-{os.getpid()}-{next(_NAME_SEQ)}"
        node = ServerProcess(name, module_args=self.module_args,
                            server_args=server_args)
        # Appended before start() so a failed spawn is still reclaimable by
        # the except clause above.
        self.nodes.append(node)
        node.start(port=self._fixed_port if role == "master" else None)
        return node

    def _start_cluster(self, shards):
        from .cluster import bootstrap_cluster
        for i in range(shards):
            node = self._spawn(
                f"shard{i}",
                server_args=[
                    "--cluster-enabled", "yes",
                    "--cluster-config-file", f"nodes-{i}.conf",
                    "--cluster-node-timeout", "5000",
                    # During bootstrap not every slot is owned yet, so the
                    # default 'yes' would refuse client traffic until the very
                    # last ADDSLOTSRANGE lands.
                    "--cluster-require-full-coverage", "no",
                ],
            )
            self.shards.append(node)
        self.master = self.shards[0]
        bootstrap_cluster([(n.host, n.port) for n in self.shards])

    @property
    def host(self):
        return self.master.host

    @property
    def port(self):
        return self.master.port

    @property
    def log_path(self):
        return self.master.log_path

    @property
    def replica_addr(self):
        if self.replica is None:
            return None
        return (self.replica.host, self.replica.port)

    @property
    def shard_addrs(self):
        return [(n.host, n.port) for n in self.shards]

    def stop(self):
        self.master.stop()

    def start(self):
        self.master.start(port=self.master.port)

    def restart_and_reload(self):
        self.master.restart(save=True)

    def teardown(self):
        # Guarded per node: one wedged process must not abandon the rest, or
        # a single TimeoutExpired leaks every server after it in the list.
        errors = []
        for node in self.nodes:
            try:
                node.cleanup()
            except Exception as e:
                errors.append(e)
        self.nodes = []
        if errors:
            raise errors[0]


def wait_for_replication(host, port, attempts=300, interval=0.1):
    """Block until the replica reports it finished syncing from its master.

    A replica's `--replicaof` only starts trying to connect once the server is
    initialized, so the first polls legitimately show 'down' or 'connecting'.
    """
    r = probe_client(host, port)
    last_exc = None
    for _ in range(attempts):
        try:
            info = r.info('replication')
            if (info.get('master_link_status') == 'up'
                    and int(info.get('master_sync_in_progress', 1)) == 0):
                return
        except Exception as e:
            last_exc = e
        time.sleep(interval)
    msg = (f"replica at {host}:{port} did not reach master_link_status=up "
           f"in {attempts * interval:.1f}s")
    if last_exc is not None:
        msg += f"; last error: {last_exc!r}"
    raise RuntimeError(msg)
