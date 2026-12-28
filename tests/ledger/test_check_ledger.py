"""check_ledger.py against real pytest runs: each way a run can disagree with the ledger fails it.

Each case writes a test file, runs pytest on it with --junitxml as CI does, and runs the checker
on the result, from a directory of its own.
"""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

CHECKER = Path(__file__).with_name("check_ledger.py")
HERE = Path(__file__).parent
# The inner pytest's options are this file's alone, whatever the outer run was given.
environment = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}

SUITE = """
import pytest
from base_tests import Inherited

class testS:
    def test_pass(self): pass
    def test_fail(self): assert False, "planted"
    def test_skip(self): pytest.skip("not here")
    @pytest.mark.parametrize("x", ["a b"])
    def test_param(self, x): assert x != "a b"
    class testInner:
        def test_nested(self): pass

class testChild(Inherited):
    pass
"""
BASE = """
class Inherited:
    def test_inherited(self): assert False
"""
FAILING = [
    "tests/flow/test_s.py::testS::test_fail",
    "tests/flow/test_s.py::testS::test_param[a b]",
    "tests/flow/test_s.py::testChild::test_inherited",
]


def run(
    root: Path, ledger: list[str], suite: str = SUITE, expect=("flow",), flags=(), pytest_args=(),
    env=None, target="tests/flow/test_s.py", name="flow",
) -> tuple[int, str]:
    """Run pytest on `target` of `suite` as suite `name`, then the checker with `ledger`'s lines."""
    (root / "tests/flow").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(exist_ok=True)
    (root / "pytest.ini").write_text("[pytest]\npython_classes = test* Test*\n")
    (root / "tests/flow/base_tests.py").write_text(BASE)
    (root / "tests/flow/test_s.py").write_text(suite)
    status = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(root),
         "--junitxml=results/flow.xml", *pytest_args, target],
        cwd=root, capture_output=True,
        env=environment | {"PYTHONPATH": f"{root / 'tests/flow'}{os.pathsep}{HERE}"} | (env or {}),
    ).returncode
    (root / "results/flow.json").write_text(json.dumps({"suite": name, "exit": status}))
    (root / "ledger.txt").write_text("# header\n\n" + "\n".join(ledger) + "\n")
    (root / "expect.txt").write_text("\n".join(expect) + "\n")
    checked = subprocess.run(
        [sys.executable, str(CHECKER), "--ledger", "ledger.txt", "--results", "results",
         "--expect", "expect.txt", *flags],
        cwd=root, capture_output=True, text=True,
    )
    return checked.returncode, checked.stdout + checked.stderr


def entries(*tests: str) -> list[str]:
    return [f"{test}  #4321" for test in tests]


def test_every_failure_ledgered_reconciles(tmp_path):
    status, out = run(tmp_path, entries(*FAILING))
    assert status == 0, out
    assert "ledger reconciled: 1 suites" in out


def test_unledgered_failure_fails(tmp_path):
    status, out = run(tmp_path, entries(*FAILING[1:]))
    assert status == 1
    assert "UNLEDGERED FAILURES" in out and FAILING[0] in out and "planted" in out


def test_ledgered_pass_fails(tmp_path):
    passing = "tests/flow/test_s.py::testS::testInner::test_nested"
    status, out = run(tmp_path, entries(*FAILING, passing))
    assert status == 1
    assert "LEDGERED PASSES" in out and f"{passing}  #4321  (flow)" in out


def test_ledgered_skip_did_not_run(tmp_path):
    skipped = "tests/flow/test_s.py::testS::test_skip"
    status, out = run(tmp_path, entries(*FAILING, skipped))
    assert status == 1
    assert "DID NOT RUN" in out and skipped in out


def test_collection_error_cannot_be_reconciled(tmp_path):
    status, out = run(tmp_path, [], suite="import no_such_module\n")
    assert status == 1
    assert "CANNOT BE RECONCILED" in out and "flow: exit 2" in out


def test_missing_suite_cannot_be_reconciled(tmp_path):
    status, out = run(tmp_path, entries(*FAILING), expect=("flow", "tck"))
    assert status == 1
    assert "tck: reported nothing" in out


@pytest.mark.parametrize("line", ["tests/x 4321", "tests/x issue", FAILING[0]])
def test_entry_without_issue_is_refused(tmp_path, line):
    status, out = run(tmp_path, [line])
    assert status != 0
    assert "is not `<node id>  #<issue>`" in out


def test_tck_is_refused(tmp_path):
    status, out = run(tmp_path, entries("tests/tck/test_tck.py::test_tck", *FAILING))
    assert status != 0
    assert "is the TCK: a TCK failure is a regression, never a line" in out


def test_selection_skips_only_files_it_did_not_run(tmp_path):
    elsewhere = "tests/flow/test_other.py::testO::test_x"
    skipped = "tests/flow/test_s.py::testS::test_skip"
    status, out = run(tmp_path, entries(*FAILING, elsewhere), flags=["--partial"])
    assert status == 0, out
    assert "1 ledgered tests are in files this selection did not run" in out
    status, out = run(tmp_path, entries(*FAILING, elsewhere, skipped), flags=["--partial"])
    assert status == 1
    assert "DID NOT RUN" in out and skipped in out and elsewhere not in out.split("DID NOT RUN")[1]
    status, out = run(tmp_path, entries(*FAILING, elsewhere))
    assert status == 1 and elsewhere in out
    # A selected file that reported nothing: its entries did not run, and its suite is missing.
    died = "tests/flow/test_died.py::testD::test_x"
    status, out = run(tmp_path, entries(*FAILING, died), expect=("flow", "tests/flow/test_died"),
                      flags=["--partial"])
    assert status == 1
    assert died in out.split("DID NOT RUN")[1] and "tests/flow/test_died: reported nothing" in out


def test_a_suite_for_part_of_a_file_selects_only_that_part(tmp_path):
    # A pull request's shard runs a class or a test alone (run_shard.py): the file's other
    # ledgered tests were not selected, while a skip inside the part still did not run.
    def part(name, ledger):
        return run(tmp_path, entries(*ledger), expect=(name,), name=name, target=name,
                   flags=["--partial"])

    status, out = part("tests/flow/test_s.py::testS::test_fail", FAILING)
    assert status == 0, out
    assert "2 ledgered tests are in files this selection did not run" in out
    status, out = part("tests/flow/test_s.py::testS::test_param", FAILING)
    assert status == 0, out
    assert "2 ledgered tests are in files" in out
    status, out = part("tests/flow/test_s.py::testS", FAILING)
    assert status == 0, out
    assert "1 ledgered tests are in files" in out
    skipped = "tests/flow/test_s.py::testS::test_skip"
    status, out = part("tests/flow/test_s.py::testS", [*FAILING, skipped])
    assert status == 1 and skipped in out.split("DID NOT RUN")[1]


HANGS = """
import socket, time

class testHang:
    def test_sleeps(self): time.sleep(60)
    def test_waits_on_a_server(self):
        here, there = socket.socketpair()
        here.recv(1)
    def test_hangs_where_an_error_is_expected(self):
        try:
            time.sleep(60)
        except Exception:
            pass
    def test_after(self): pass

class testSetupHangs:
    @classmethod
    def setup_class(cls): time.sleep(60)
    def test_never_starts(self): pass
"""
HUNG = [
    "tests/flow/test_s.py::testHang::test_sleeps",
    "tests/flow/test_s.py::testHang::test_waits_on_a_server",
    "tests/flow/test_s.py::testHang::test_hangs_where_an_error_is_expected",
    "tests/flow/test_s.py::testSetupHangs::test_never_starts",
]


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["serial", "xdist"])
def test_time_limit_turns_a_hang_into_a_failure(tmp_path, workers):
    pytest.importorskip("xdist") if workers else None
    status, out = run(tmp_path, entries(*HUNG), suite=HANGS, pytest_args=["-p", "time_limit", *workers],
                      env={"TEST_TIME_LIMIT": "1"})
    assert status == 0, out
    outcomes = {}
    for case in ET.parse(tmp_path / "results/flow.xml").getroot().iter("testcase"):
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        outcomes[case.get("name")] = bad.get("message") if bad is not None else "passed"
    assert outcomes.pop("test_after") == "passed"
    assert all("ran past the limit of 1 s per test" in m for m in outcomes.values()), outcomes
    assert len(outcomes) == 4


def test_no_time_limit_without_the_variable(tmp_path):
    suite = "import time\nclass testS:\n    def test_slow(self): time.sleep(2)\n"
    status, out = run(tmp_path, [], suite=suite, pytest_args=["-p", "time_limit"], env={"TEST_TIME_LIMIT": ""})
    assert status == 0, out
