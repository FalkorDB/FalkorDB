#!/usr/bin/env python3
"""The flow tests as Auryn sees them (.auryn/tests.toml, runner `flow`).

  auryn_runner.py list                   the test ids, one per line
  auryn_runner.py run ID COVERAGE_OUT    "runs" one test: copies its LCOV

A test is one flow test function, `tests/flow/test_x.py::testX::test01`, or
`tests/flow/test_x.py::test_f` outside any class, all its parametrized cases
together. A pull request runs a test it picks alone (tests/flow/run_shard.py),
so its coverage is what its body ran and what its class ran around it.

Nothing runs here. rust-push.yml's coverage-flow job runs each flow file on
main under the coverage build, one job per file, and keeps what each of its
tests ran (tests/infra/per_test_coverage.py, tests/flow/per_test_lcov.py):
$FLOW_LCOV_DIR/<file>/ holds `<test folder>.info` per test and `ids.txt`.

A file whose job failed keeps no per-test coverage. It is listed as one test,
its path; its copy of `$FLOW_LCOV_DIR/<file>.info` fails, so Auryn records it
as failed and pull requests run the whole file. A test whose coverage may be
missing (one that stops a server that then writes none, or skips in the
coverage build) is listed with no .info, and fails the same way: pull requests
run it.
"""

import os
import shutil
import subprocess
import sys

FLOW_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(FLOW_DIR))

from infra.per_test_coverage import folder_name  # noqa: E402


def lcov_dir():
    return os.environ["FLOW_LCOV_DIR"]


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def flow_files():
    out = subprocess.run([sys.executable, os.path.join(FLOW_DIR, "test_matrix_split.py"), "--list"],
                         check=True, capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def list_tests():
    for path in flow_files():
        ids = os.path.join(lcov_dir(), stem(path), "ids.txt")
        if os.path.exists(ids) and os.path.getsize(ids) > 0:
            with open(ids) as f:
                sys.stdout.writelines(f.readlines())
        else:
            print(path)


def run(test_id, coverage_out):
    path = test_id.split("::", 1)[0]
    if "::" in test_id:
        source = os.path.join(lcov_dir(), stem(path), folder_name(test_id) + ".info")
    else:
        source = os.path.join(lcov_dir(), stem(path) + ".info")
    if not os.path.exists(source):
        sys.exit(f"no coverage for {test_id}: it failed, or its job did")
    shutil.copyfile(source, coverage_out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        list_tests()
    elif sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        run(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
