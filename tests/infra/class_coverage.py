"""Code coverage per flow test class, from one server per test file.

Set FLOW_COVERAGE_PER_CLASS to a directory, with CODE_COVERAGE=1 and a module
built with `-C instrument-coverage --features coverage-dump`. Each test class
then gets a folder of its own in that directory, holding the profiles of what
the servers ran during its tests:

- When a server is up, what it ran to get there (loading the module,
  registering every function) goes to `_startup`. Every test pays for start-up,
  so it is credited to every class when the profiles are exported.
- After each test, every live server writes its counters and sets them to zero
  (`GRAPH.DEBUG COVERAGE_DUMP`). Every profile written since then goes to the
  folder of the test's class, including the one a server writes when the test
  stops or restarts it.

The class is the unit because a test may read what the earlier tests of its
class built: a change to what any of them ran may change its outcome, so the
class runs whole. A test function outside any class is a unit of its own.

A replica refuses the command (it is a write command), so a replica's counters
go to the test during which it stops: the last test of its class.

The folder of a class is `folder_name(unit(nodeid))`. It also holds `id`, the
class's pytest id (`tests/flow/test_x.py::testX`).
"""

import glob
import itertools
import os

PER_CLASS_DIR = os.environ.get("FLOW_COVERAGE_PER_CLASS") or None
STARTUP = "_startup"

_seq = itertools.count()


def unit(nodeid):
    """`tests/flow/test_x.py::testX::test01[case]` -> `tests/flow/test_x.py::testX`.

    A test function outside any class (`file::test_f[case]`) is its own unit,
    without its case."""
    parts = nodeid.split("[", 1)[0].split("::")
    return "::".join(parts[:2])


def folder_name(unit_id):
    """`tests/flow/test_x.py::testX` -> `tests_flow_test_x.py--testX`: artifact
    paths may not hold a colon."""
    return unit_id.replace("/", "_").replace(":", "-")


def _profiles(profile_dir, pid=None):
    pattern = f"falkordb-{pid}-*.profraw" if pid is not None else "*.profraw"
    return glob.glob(os.path.join(profile_dir, pattern))


def _move(paths, folder):
    os.makedirs(folder, exist_ok=True)
    for path in paths:
        name = f"{next(_seq)}-{os.path.basename(path)}"
        os.replace(path, os.path.join(folder, name))


def _dump(server, client):
    """Write the server's counters and zero them. False when it can't."""
    try:
        client(server.host, server.port).execute_command("GRAPH.DEBUG", "COVERAGE_DUMP")
        return True
    except Exception:
        return False


def after_start(server, profile_dir, client):
    """Credit what a server ran while starting to every class."""
    if PER_CLASS_DIR is None or server.pid is None:
        return
    if _dump(server, client):
        _move(_profiles(profile_dir, server.pid), os.path.join(PER_CLASS_DIR, STARTUP))


def after_test(nodeid, servers, profile_dir, client):
    """Credit what every server ran since the last test to this test's class."""
    if PER_CLASS_DIR is None:
        return
    for server in servers:
        if server.poll() is None and server.pid is not None:
            _dump(server, client)
    unit_id = unit(nodeid)
    folder = os.path.join(PER_CLASS_DIR, folder_name(unit_id))
    _move(_profiles(profile_dir), folder)
    with open(os.path.join(folder, "id"), "w") as f:
        f.write(unit_id + "\n")
