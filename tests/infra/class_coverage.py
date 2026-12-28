"""Code coverage per flow test class.

Set FLOW_COVERAGE_PER_CLASS to a directory, with CODE_COVERAGE=1 and a module
built with `-C instrument-coverage`. Each test class then gets a folder of its
own in that directory, holding the coverage profiles of the servers it ran.

A coverage build writes a server's profile when the server stops, and every
server a class starts is stopped when the class ends (tests/flow/conftest.py,
`_reclaim_environments`). So after each test, the profiles written since the
last one belong to the test's class: whatever the class stopped or restarted
during the test, and, after its last test, every server it ran, its replicas
included, start-up and all.

The class is the unit because a test may read what the earlier tests of its
class built: a change to what any of them ran may change its outcome, so the
class runs whole. A test function outside any class is a unit of its own, and
pytest stops its servers after it, as it does a class's.

Runs serially: flow.sh forces one worker when FLOW_COVERAGE_PER_CLASS is set,
since every worker's servers write into the same folder.

The folder of a class is `folder_name(unit(nodeid))`. It also holds `id`, the
class's pytest id (`tests/flow/test_x.py::testX`).
"""

import glob
import itertools
import os
import shutil

PER_CLASS_DIR = os.environ.get("FLOW_COVERAGE_PER_CLASS") or None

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


def after_test(nodeid, profile_dir):
    """File the profiles written since the last test under this test's class.
    Each gets a sequence number first, so the order the classes ran in can be
    read back (tests/flow/class_lcov.py)."""
    if PER_CLASS_DIR is None or not profile_dir:
        return  # off, or not a coverage run (CODE_COVERAGE unset)
    unit_id = unit(nodeid)
    folder = os.path.join(PER_CLASS_DIR, folder_name(unit_id))
    os.makedirs(folder, exist_ok=True)
    for path in glob.glob(os.path.join(profile_dir, "*.profraw")):
        shutil.move(path, os.path.join(folder, f"{next(_seq)}-{os.path.basename(path)}"))
    with open(os.path.join(folder, "id"), "w") as f:
        f.write(unit_id + "\n")
