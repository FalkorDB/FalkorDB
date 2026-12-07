"""Compatibility surface for the flow test suite.

Every flow test does `from common import *`, so this module is the one
import they all share. The orchestration itself lives in `tests/infra`
(shared with the e2e/TCK/MVCC suites); this file only re-exports it
alongside the falkordb/redis names the tests expect.
"""

import os
import socket
import subprocess
import sys
import tempfile
import time
from functools import wraps

import redis
from redis import ResponseError
from redis.backoff import NoBackoff
from redis.retry import Retry
from falkordb import FalkorDB, Graph, Node, Edge, Path, ExecutionPlan

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import pytest

from base import FlowTestsBase
from infra import (NO_RETRY, SOCKET_TIMEOUT, Env, FalkorEnv, mountable_mkdtemp,
                   mountable_mkstemp, teardown_all)
from infra import db_handle as _db_handle  # noqa: F401  (tests import it by name)
from infra.local import module_path, server_binary

SANITIZER     = os.getenv('SANITIZER', '')      != ''
CODE_COVERAGE = os.getenv('CODE_COVERAGE', '0') == '1'

# Normalized OS name for cross-platform test guards (matches the C FalkorDB
# convention used by tests/memcheck): "macos", "linux", "windows", or the
# raw sys.platform value if unrecognized.
OS = {'darwin': 'macos', 'linux': 'linux', 'win32': 'windows'}.get(sys.platform, sys.platform)


def skip(reason="unconditionally skipped"):
    """Decorator form of an unconditional skip, kept for existing call sites.

    Deliberately narrower than RLTest's `skip`, which also took `cluster=`,
    `macos=`, `asan=` and friends: a conditional skip belongs in
    `@pytest.mark.skipif`. Passing one of those keywords raises TypeError
    rather than silently skipping under the wrong condition.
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
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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


__all__ = [
    "Env", "FalkorEnv", "teardown_all", "FlowTestsBase",
    "FalkorDB", "Graph", "Node", "Edge", "Path", "ExecutionPlan",
    "redis", "ResponseError", "Retry", "NoBackoff", "pytest",
    "SANITIZER", "CODE_COVERAGE", "OS", "SOCKET_TIMEOUT", "NO_RETRY",
    "mountable_mkdtemp", "mountable_mkstemp", "skip",
    "start_local_server", "wait_for_exit", "read_log", "assert_error_reply",
    "os", "sys", "time", "tempfile",
]
