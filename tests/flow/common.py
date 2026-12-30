"""Compatibility surface for the flow test suite.

Every flow test does `from common import *`, so this module is the one
import they all share. The orchestration itself lives in `tests/infra`
(shared with the root TCK, LDBC and overflow-crash suites); this file re-exports it
alongside the falkordb and redis-py names the tests expect, and holds the
checked-query helpers (`query`, `delete_graph`, ...).
"""

import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from functools import wraps

try:
    from hypothesis import strategies as st
except ImportError:
    # tests/conftest.py imports this module for the root suites too, and
    # bench's venv, which runs tests/perf, has no hypothesis. The flow suite
    # always has it: tests/flow/conftest.py imports it.
    st = None

import redis
from redis import ResponseError
from redis.backoff import NoBackoff
from redis.retry import Retry
from falkordb import FalkorDB, Graph, Node, Edge, Path, ExecutionPlan

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import pytest

from base import FlowTestsBase
from infra.clients import NO_RETRY, SOCKET_TIMEOUT
from infra.docker import mountable_mkdtemp, mountable_mkstemp
from infra.env import Env, FalkorEnv, teardown_all, uses_existing_service
from infra.local import module_path, self_started, server_binary, server_env
from infra.module_args import partition

SANITIZER     = os.getenv('SANITIZER', '')      != ''
CODE_COVERAGE = os.getenv('CODE_COVERAGE', '0') == '1'

# Normalized OS name for cross-platform test guards (matches the C FalkorDB
# convention used by tests/memcheck): "macos", "linux", "windows", or the
# raw sys.platform value if unrecognized.
OS = {'darwin': 'macos', 'linux': 'linux', 'win32': 'windows'}.get(sys.platform, sys.platform)


def skip(reason="unconditionally skipped"):
    """Decorator form of an unconditional skip, kept for existing call sites.

    Deliberately unconditional: a conditional skip (cluster, macOS, sanitizer)
    belongs in `@pytest.mark.skipif`. Passing a keyword other than `reason`
    raises TypeError rather than silently skipping under the wrong condition.
    """
    def decorate(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            pytest.skip(reason)
        return wrapper
    return decorate


# ──── A server of the test's own (local runs only) ─────────────────────────
#
# For what Env() cannot show: a server that refuses to start. These run the
# binary and module Env() uses, so they need them on this machine: skip the
# test under FALKORDB_TEST_IMAGE, where both live in a container.

def start_local_server(workdir, *server_args, module_args=(), listen=False):
    """Start a server with the module, `workdir` as its --dir, logging to
    `workdir`/server.log. Return (process, log path).

    Without `listen` it has no port, so it exits once the module is loaded,
    before reading any RDB file; with it, it listens on a free local port and
    goes on to load `workdir`/dump.rdb, if there is one."""
    port = 0
    if listen:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    log = os.path.join(workdir, "server.log")
    cmd = [server_binary(), "--port", str(port), "--bind", "127.0.0.1",
           "--dir", workdir, "--dbfilename", "dump.rdb", "--logfile", log,
           *server_args, "--loadmodule", module_path(), *module_args]
    proc = self_started(subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, env=server_env()))
    return proc, log


def wait_for_exit(proc, timeout):
    """The exit code of a `start_local_server` process, or None if it was still
    running after `timeout` seconds (it is then killed)."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return None


def read_log(log):
    """The text of a `start_local_server` log, or '' before there is one."""
    if not os.path.exists(log):
        return ""
    with open(log) as f:
        return f.read()


def assert_error_reply(env, conn, *cmd):
    """Run `cmd`, require an error reply, and require the server to still answer
    afterwards. Returns the error message, so callers can check its text too."""
    try:
        conn.execute_command(*cmd)
    except ResponseError as e:
        msg = str(e)
    else:
        raise AssertionError(f"expected an error reply from {cmd!r}")
    assert conn.ping()
    return msg


# ──── The root suites' server (TCK, LDBC, overflow crashes) ─────────────
#
# These suites are not pytest classes with an Env of their own: they bring one
# server up per module with start_server() and talk to it through the module
# globals `client` / `g` (`common.g.query(...)`).

env = None
client = None
g = None
pytest_config = None  # set by tests/conftest.py
_saved_addr = {}

GRAPH_ID = "test"


def start_server(release=None, moduleEnvs=()):
    """Bring up a server and bind the `client` / `g` globals to it.

    `moduleEnvs` is the flat `[KEY, VALUE, ...]` argv form the suites pass;
    `release` overrides the RELEASE environment variable for module lookup.
    """
    global env, client, g
    if release is not None:
        os.environ["RELEASE"] = "1" if release else "0"
    module_args = " ".join(moduleEnvs)
    if module_args and uses_existing_service():
        # The server is already up and its load-time args are fixed, so
        # load-time-only keys can't be applied: GRAPH.CONFIG SET rejects
        # them outright. Drop them rather than failing the whole module; a
        # suite that passes them must skip the tests that depend on them in
        # this mode.
        mutable, immutable = partition(module_args)
        if immutable:
            warnings.warn(
                "ignoring load-time-only module args "
                + ", ".join(f"{k}={v}" for k, v in immutable)
                + " -- attaching to an existing server, which was loaded with"
                " whatever values it was started with.",
                stacklevel=2)
        module_args = " ".join(f"{k} {v}" for k, v in mutable)
    # A locally spawned server listens where the environment says (6379 by
    # default): some suites read the port at import time.
    port = int(os.environ.get("FALKORDB_PORT", os.environ.get("PORT", "6379")))
    # An existing server is attached to, never flushed: it may not be ours.
    env, client = Env(moduleArgs=module_args, port=port, flush=False)
    # Several suites fan work out over multiprocessing pools. Those children
    # re-import this module from scratch (macOS spawns rather than forks), so
    # the address has to travel in the environment for falkordb() to find it.
    # CI sets these itself to point at the service container, so remember
    # what was there and put it back on shutdown.
    for name in ("FALKORDB_HOST", "FALKORDB_PORT"):
        _saved_addr[name] = os.environ.get(name)
    os.environ["FALKORDB_HOST"] = str(env.host)
    os.environ["FALKORDB_PORT"] = str(env.port)
    g = client.select_graph(GRAPH_ID)


def falkordb():
    """A second client pointed at the running server.

    Bare `FalkorDB()` defaults to localhost:6379, which silently bypasses
    the docker-services CI mode (where the server runs as a sibling container).
    """
    if env is not None:
        return FalkorDB(host=env.host, port=env.port)
    return FalkorDB(
        host=os.environ.get("FALKORDB_HOST", "localhost"),
        port=int(os.environ.get("FALKORDB_PORT", os.environ.get("PORT", "6379"))),
    )


def shutdown_server():
    global env, client, g
    teardown_all()
    env = client = g = None
    # Leaving our address set would point a later falkordb() at a dead
    # server; blanket-deleting would drop CI's service address.
    for name, prev in _saved_addr.items():
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev
    _saved_addr.clear()


def wait_for_indices_to_sync(graph):
    q = "CALL db.indexes() YIELD status WHERE status <> 'OPERATIONAL' RETURN count(1)"
    while True:
        result = graph.ro_query(q)
        if result.result_set[0][0] == 0:
            break
        time.sleep(0.5)


# --------------------------------------------------------------------------
# Checked queries.
#
# - a read goes through GRAPH.RECORD, then through GRAPH.QUERY and
#   GRAPH.RO_QUERY, and the two result sets must be equal;
# - a write must be refused by GRAPH.RO_QUERY, then runs through GRAPH.QUERY.
#
# So a test written with `query()` also checks that the read-only path agrees
# with the read-write one, which a plain `graph.query()` does not.
# --------------------------------------------------------------------------

# Strategies the property tests share: ASCII text, so a value round-trips
# through a query unchanged, and non-empty lower-case names for map keys.
if st is not None:
    text_st = st.text().filter(lambda s: all(0x00 < ord(c) < 0x80 for c in s))
    at_least_1_text_st = st.text("abcdefghijklmnopqrstuvwxyz", min_size=1)


def query(graph, q, params=None, write=False, compare_results=True, steps=None):
    """Run `q` on `graph` with the checks above; return the GRAPH.QUERY result.

    `steps`, when given, is the number of steps GRAPH.RECORD must record.
    """
    if not write:
        record_query = graph._build_params_header(params) + q
        res = graph.execute_command("GRAPH.RECORD", graph.name, record_query)
        if steps is not None:
            assert len(res[0]) == steps
        write_res = graph.query(q, params)
        read_res = graph.ro_query(q, params)
        if compare_results:
            assert len(write_res.result_set) == len(read_res.result_set)
            for w_row, r_row in zip(write_res.result_set, read_res.result_set):
                assert len(w_row) == len(r_row)
                for w, r in zip(w_row, r_row):
                    assert w == r or (
                        isinstance(w, float) and isinstance(r, float)
                        and math.isnan(w) and math.isnan(r)
                    )
        return write_res

    graph.query("RETURN 1")
    try:
        graph.ro_query(q, params)
        assert False, "GRAPH.RO_QUERY ran a write"
    except ResponseError as e:
        assert str(e) == "graph.RO_QUERY is to be executed only on read-only queries"
    return graph.query(q, params)


def query_exception(graph, q, message, params=None):
    """`q` must fail with an error whose text contains `message`."""
    try:
        graph.query(q, params)
        assert False, "Expected an error"
    except ResponseError as e:
        assert message in str(e)


def assert_result_set_equal_no_order(res, expected):
    assert len(res.result_set) == len(expected)
    for record in expected:
        assert record in res.result_set


def assert_float_equal(f1, f2):
    assert abs(f1 - f2) < 1e-10, f"Expected {f1} to be close to {f2}"


def assert_nrm_rows(result_set, expected_vs):
    """Assert n-r-m rows have correct labels, relation, and property values (ignoring IDs)."""
    vs = sorted([row[0].properties["v"] for row in result_set])
    assert vs == expected_vs
    for row in result_set:
        n, r, m = row
        v = n.properties["v"]
        assert n.labels == ["N"]
        assert n.properties == {"v": v}
        assert r.relation == "R"
        assert r.properties == {"v": v}
        assert m.labels == ["M"]
        assert m.properties == {"v": v}


def delete_graph(db, graph):
    """Delete `graph` if it exists, so a test starts from an empty graph."""
    if graph.name in db.list_graphs():
        graph.delete()


__all__ = [
    "Env", "FalkorEnv", "teardown_all", "FlowTestsBase",
    "FalkorDB", "Graph", "Node", "Edge", "Path", "ExecutionPlan",
    "redis", "ResponseError", "Retry", "NoBackoff", "pytest",
    "SANITIZER", "CODE_COVERAGE", "OS", "SOCKET_TIMEOUT", "NO_RETRY",
    "mountable_mkdtemp", "mountable_mkstemp", "skip",
    "start_local_server", "wait_for_exit", "read_log", "assert_error_reply",
    "os", "sys", "time", "tempfile",
    "query", "query_exception", "delete_graph",
    "assert_result_set_equal_no_order", "assert_float_equal", "assert_nrm_rows",
]
if st is not None:
    __all__ += ["text_st", "at_least_1_text_st"]
