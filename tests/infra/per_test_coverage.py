"""Code coverage per flow test.

Set FLOW_COVERAGE_PER_TEST to a directory, with CODE_COVERAGE=1 and a module
built with `-C instrument-coverage --features coverage-dump`. Each test then
gets what its body ran, and each test class (or test function outside any
class) gets what its servers ran outside the tests' bodies: starting, the
class's and the tests' set-up and tear-down, and stopping.

Right before a test's body runs and right after, every live server writes its
counters and sets them to zero (`GRAPH.DEBUG COVERAGE_DUMP`), and the profiles
written since the last time are filed:
- right after the body, under the test, with the profile of any server the
  body stopped or restarted;
- right before the body, and after the test's tear-down, under its class's
  shared part.

A pull request runs a test it picks alone: its servers start, its class sets
up, its body runs, and everything tears down. So a test's coverage, for Auryn,
is its class's shared part and its own (tests/flow/per_test_lcov.py).

A replica refuses the command (it is a write command), so what a replica runs
cannot be split by test: every profile of a server that ever refused the dump
goes to its class's shared part, which credits it to every test of the class.
That includes the dumps of a replica a test promotes (the first holds what it
ran before) and its profile when it stops.

A server a test starts on its own, outside Env() (tests/flow/common.py
`start_local_server`, registered with `self_started`), takes no dump: its
profile is filed when it stops, under the test whose body stops it, or with
the class's shared part.

A test is incomplete when part of what it ran may be missing: a server that
was up when its body started is gone after it and wrote no profile (it was
killed, or shut itself down), a server it started on its own stopped and wrote
no profile, a server other than a replica did not take the dump, or its body
(or that of one of its parametrized cases) did not run to its end: it was
skipped before or during its body, or xfailed. Its folder then holds
`incomplete`, with the reason. Every test of a class is incomplete when part
of the class's shared part may be missing: a server stopped outside a test's
body and wrote no profile, or did not take the dump before a body (its
counters then go to that body, and the class's shared part, which is every
test's, lacks them), or a replica that refused the dumps, whose whole run is
the class's, stopped and wrote no profile. Then `_shared/` holds `incomplete`. An incomplete test
gets no coverage report, so Auryn records it as failed and every pull request
runs it.

Each batch of profiles is merged into one sparse .profdata right away
(LLVM_PROFDATA, default llvm-profdata-23): a raw profile holds every counter,
so the raw ones of a whole file would take gigabytes. If the merge fails, the
raw profiles stay, and the export merges them too.

Runs serially: flow.sh forces one worker when FLOW_COVERAGE_PER_TEST is set,
since every worker's servers write into the same folder.

Layout: DIR/<folder_name(unit)>/ holds `id`, the unit's pytest id
(`tests/flow/test_x.py::testX`), `_shared/`, and a folder per test,
`<test function>/`, holding `id` (`tests/flow/test_x.py::testX::test01`).
A test function outside any class is a unit of its own, and its own test.
"""

import glob
import itertools
import os
import re
import shutil
import subprocess

PER_TEST_DIR = os.environ.get("FLOW_COVERAGE_PER_TEST") or None
PROFDATA = os.environ.get("LLVM_PROFDATA", "llvm-profdata-23")
SHARED = "_shared"
INCOMPLETE = "incomplete"

_seq = itertools.count()
_clients = {}       # server pid -> client
_seen = {}          # server pid -> name: the servers up at the last look
_ran = set()        # node ids whose body ran
_refused = set()    # pids of servers that refused the dump: their profiles are the class's
_filed = set()      # pids that have had a profile filed
_settled = set()    # pids of self-started servers already checked after they stopped


def unit(nodeid):
    """`tests/flow/test_x.py::testX::test01[case]` -> `tests/flow/test_x.py::testX`.

    A test function outside any class (`file::test_f[case]`) is its own unit,
    without its case."""
    parts = nodeid.split("[", 1)[0].split("::")
    return "::".join(parts[:2])


def test_id(nodeid):
    """`tests/flow/test_x.py::testX::test01[case]` -> `tests/flow/test_x.py::testX::test01`."""
    return nodeid.split("[", 1)[0]


def folder_name(pytest_id):
    """`tests/flow/test_x.py::testX` -> `tests_flow_test_x.py--testX`: artifact
    paths may not hold a colon."""
    return pytest_id.replace("/", "_").replace(":", "-")


def unit_folder(nodeid):
    return os.path.join(PER_TEST_DIR, folder_name(unit(nodeid)))


def test_folder(nodeid):
    """The test's folder; a test function outside any class is its unit, so its
    folder is inside its unit's like a method's."""
    return os.path.join(unit_folder(nodeid), test_id(nodeid).rsplit("::", 1)[1])


def _write(folder, name, text):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w") as f:
        f.write(text + "\n")


def _pid(path):
    m = re.match(r"falkordb-(\d+)-", os.path.basename(path))
    return int(m.group(1)) if m else None


def _file(profile_dir, folder, shared):
    """Move the profiles written since the last filing into `folder`, or into
    `shared`, the class's shared part, for a server that refused the dump;
    each folder's batch merged into one sparse .profdata. Returns the pids that
    wrote them."""
    paths = sorted(glob.glob(os.path.join(profile_dir, "*.profraw")))  # the same batches on any system
    pids = {_pid(p) for p in paths} - {None}
    _filed.update(pids)
    batches = {}
    for path in paths:
        batches.setdefault(shared if _pid(path) in _refused else folder, []).append(path)
    for dest, batch in batches.items():
        os.makedirs(dest, exist_ok=True)
        n = next(_seq)
        staged = []
        for path in batch:
            staged.append(os.path.join(dest, f"{n}-{os.path.basename(path)}"))
            shutil.move(path, staged[-1])
        try:
            subprocess.run([PROFDATA, "merge", "-sparse", *staged, "-o",
                            os.path.join(dest, f"{n}.profdata")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            continue  # the raw profiles stay; the export merges them as well
        for path in staged:
            os.remove(path)
    return pids


def _live(servers):
    return [s for s in servers if s.pid is not None and s.poll() is None]


def _dump(server, client):
    """Write the server's counters and zero them. None when it did, else why not;
    a replica's refusal is not a failure, but its profiles go to the class."""
    try:
        if server.pid not in _clients:
            _clients[server.pid] = client(server.host, server.port)
        _clients[server.pid].execute_command("GRAPH.DEBUG", "COVERAGE_DUMP")
        return None
    except Exception as e:  # noqa: BLE001 - any failure leaves the counters unread
        # redis-py raises ReadOnlyError for a replica's READONLY, without the code
        if type(e).__name__ == "ReadOnlyError":
            _refused.add(server.pid)
            return None
        _clients.pop(server.pid, None)
        return f"{server.name}: {e}"



def _on(profile_dir):
    return PER_TEST_DIR is not None and bool(profile_dir)


def shared_folder(nodeid):
    return os.path.join(unit_folder(nodeid), SHARED)


def _lost(live, profile_dir):
    """(pid, name) of each server up at the last look that is gone now and wrote no
    profile since (killed, or crashed): what it ran since its last dump is
    missing. Called before the profiles are filed, while a stopped server's last
    profile is still in `profile_dir`."""
    up = {s.pid for s in live}
    lost = [(pid, name) for pid, name in sorted(_seen.items()) if pid not in up
            and not glob.glob(os.path.join(profile_dir, f"falkordb-{pid}-*.profraw"))]
    _seen.clear()
    _seen.update((s.pid, s.name) for s in live)
    return lost


def before_call(nodeid, servers, profile_dir, client):
    """Right before a test's body: what the servers ran so far is its class's."""
    if not _on(profile_dir):
        return
    live = _live(servers)
    why = [f"{name} stopped outside a test's body and wrote no profile"
           for _, name in _lost(live, profile_dir)]
    # a failed dump leaves the counters to the body: the test gets more, its class less
    why += [f"before the body of {nodeid}: {w}" for s in live if (w := _dump(s, client))]
    _file(profile_dir, shared_folder(nodeid), shared_folder(nodeid))
    _write(unit_folder(nodeid), "id", unit(nodeid))
    if why:
        _mark(shared_folder(nodeid), why)


def after_call(nodeid, servers, profile_dir, client, self_started=(), cut_short=None):
    """Right after a test's body: what the servers ran since is the test's.
    `cut_short` says why the body did not run to its end (a skip inside it)."""
    if not _on(profile_dir):
        return
    _ran.add(nodeid)
    live = _live(servers)
    lost = _lost(live, profile_dir)
    why = [f"{name} stopped during the test and wrote no profile" for _, name in lost]
    # a server that refused the dumps ran the class's share all along: that is lost too
    lost_shared = [f"{name} refused the dumps and stopped during {nodeid} without writing a profile"
                   for pid, name in lost if pid in _refused]
    why += [w for s in live if (w := _dump(s, client))]
    folder = test_folder(nodeid)
    _file(profile_dir, folder, shared_folder(nodeid))
    _write(folder, "id", test_id(nodeid))
    if cut_short:
        why.append(f"{nodeid}: {cut_short}")
    why += _self_started_lost(self_started, profile_dir)
    if why:
        _mark(folder, why)
    if lost_shared:
        _mark(shared_folder(nodeid), lost_shared)
    for pid in set(_clients) - {s.pid for s in live}:
        _clients.pop(pid).close()


def after_test(nodeid, servers, profile_dir, self_started=()):
    """After a test's tear-down: what the servers ran since its body is its
    class's, the profiles of the servers the class stopped included."""
    if not _on(profile_dir):
        return
    why = [f"{name} stopped outside a test's body and wrote no profile"
           for _, name in _lost(_live(servers), profile_dir)]
    _file(profile_dir, shared_folder(nodeid), shared_folder(nodeid))
    _write(unit_folder(nodeid), "id", unit(nodeid))
    why += _self_started_lost(self_started, profile_dir)
    if why:
        _mark(shared_folder(nodeid), why)
    if nodeid not in _ran:
        folder = test_folder(nodeid)
        _write(folder, "id", test_id(nodeid))
        _mark(folder, [f"{nodeid} did not run its body in the coverage run"])


def _self_started_lost(self_started, profile_dir):
    """Why, for each server a test started on its own that has stopped since
    the last look and never had a profile filed (killed, or crashed)."""
    why = []
    for proc in self_started:
        if proc.pid in _settled or proc.poll() is None:
            continue
        if glob.glob(os.path.join(profile_dir, f"falkordb-{proc.pid}-*.profraw")):
            continue  # it stopped since the filing: its profile is filed next time
        _settled.add(proc.pid)
        if proc.pid not in _filed:
            why.append(f"a server started on its own (pid {proc.pid}) stopped and wrote no profile")
    return why


def _mark(folder, reasons):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, INCOMPLETE), "a") as f:
        f.writelines(r + "\n" for r in reasons)
