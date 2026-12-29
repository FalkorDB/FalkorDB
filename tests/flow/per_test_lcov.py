#!/usr/bin/env python3
"""Turn the coverage of each flow test into an LCOV file, for Auryn.

Usage: per_test_lcov.py PER_TEST_DIR MODULE OUT_DIR

PER_TEST_DIR is what a run with FLOW_COVERAGE_PER_TEST left
(tests/infra/per_test_coverage.py): a folder per test class, holding its shared
part and a folder per test. A test's coverage is its own and its class's shared
part, since a pull request runs a test it picks alone, class set-up and all. It
becomes OUT_DIR/<folder_name(test id)>.info, with source paths relative to the
repository (`SF:graph/src/...`), as .auryn/tests.toml reads them. OUT_DIR/ids.txt
lists the tests' ids in the order they ran.

Run it only after a run that passed: a file whose run failed keeps no per-test
coverage, and Auryn then records the whole file as one failed test
(tests/flow/auryn_runner.py), which pull requests run.

A test marked incomplete, or of a class whose shared part is, or with no
coverage at all (its class's servers wrote no profile), is listed after the
others but gets no .info: Auryn records it as failed, so every pull request
runs it, rather than none.

LLVM_PROFDATA and LLVM_COV name the tools (default: llvm-profdata-23,
llvm-cov-23, as CI's build image has them).
"""

import concurrent.futures
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infra.per_test_coverage import INCOMPLETE, SHARED, folder_name  # noqa: E402

PROFDATA = os.environ.get("LLVM_PROFDATA", "llvm-profdata-23")
COV = os.environ.get("LLVM_COV", "llvm-cov-23")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def profiles(folder):
    """The folder's profiles, merged (.profdata) or raw (.profraw); none if it is missing."""
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.endswith((".profdata", ".profraw")))


def sequence(path):
    """The number tests/infra/per_test_coverage.py gave a profile when it filed it."""
    return int(os.path.basename(path).split("-", 1)[0].split(".", 1)[0])


def repository_lines(lcov):
    """Keep the records of the repository's own files, with paths relative to it."""
    prefix = "SF:" + ROOT + os.sep
    out, keep = [], False
    for line in lcov.splitlines():
        if line.startswith("SF:"):
            keep = line.startswith(prefix)
            if keep:
                line = "SF:" + line[len(prefix):]
        if keep:
            out.append(line)
        if line == "end_of_record":
            keep = False
    return "\n".join(out) + "\n"


def merge(paths, out):
    subprocess.run([PROFDATA, "merge", "-sparse", *paths, "-o", out],
                   check=True, capture_output=True)


def export(paths, module, out_path):
    with tempfile.TemporaryDirectory() as tmp:
        merged = os.path.join(tmp, "test.profdata")
        merge(paths, merged)
        lcov = subprocess.run([COV, "export", "-format=lcov", "-instr-profile", merged, module],
                              check=True, capture_output=True, text=True).stdout
    with open(out_path, "w") as f:
        f.write(repository_lines(lcov))


def read_id(folder):
    with open(os.path.join(folder, "id")) as f:
        return f.read().strip()


def tests(per_test_dir):
    """[(test id, its folder, the profiles of its class's shared part, whether that
    part is complete)], every test of every class, in no particular order."""
    out = []
    for unit in os.scandir(per_test_dir):
        if not unit.is_dir():
            continue
        shared = profiles(os.path.join(unit.path, SHARED))
        whole = not os.path.exists(os.path.join(unit.path, SHARED, INCOMPLETE))
        for entry in os.scandir(unit.path):
            if entry.is_dir() and entry.name != SHARED:
                out.append((read_id(entry.path), entry.path, shared, whole))
    return out


def listed(per_test_dir):
    """(every test's id, [(id, profiles to export)]): the covered tests in the
    order they ran, then the others, by id."""
    covered, uncovered = [], []
    for test, folder, shared, whole in tests(per_test_dir):
        own = profiles(folder)
        if os.path.exists(os.path.join(folder, INCOMPLETE)) or not whole or not (own or shared):
            uncovered.append(test)
        else:
            covered.append((min(map(sequence, own or shared)), test, own + shared))
    covered.sort()
    return [t for _, t, _ in covered] + sorted(uncovered), [(t, p) for _, t, p in covered]


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    per_test_dir, module, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    ids, covered = listed(per_test_dir)
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        jobs = [pool.submit(export, paths, module,
                            os.path.join(out_dir, folder_name(test) + ".info"))
                for test, paths in covered]
        for job in jobs:
            job.result()
    with open(os.path.join(out_dir, "ids.txt"), "w") as f:
        f.writelines(i + "\n" for i in ids)
    print(f"{len(covered)} tests exported, {len(ids) - len(covered)} without coverage")


if __name__ == "__main__":
    main()
