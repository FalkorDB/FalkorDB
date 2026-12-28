#!/usr/bin/env python3
"""Turn the coverage of each flow test class into an LCOV file, for Auryn.

Usage: class_lcov.py PER_CLASS_DIR MODULE OUT_DIR

PER_CLASS_DIR is what a run with FLOW_COVERAGE_PER_CLASS left: a folder per
test class (tests/infra/class_coverage.py). Each class's folder becomes
OUT_DIR/<folder>.info, its source paths relative to the repository
(`SF:graph/src/...`), as .auryn/tests.toml reads them. OUT_DIR/ids.txt lists the classes' ids in the order they ran. Run it
only after a run that passed: a file whose run failed keeps no per-class
coverage, and Auryn then records the whole file as one failed test
(tests/flow/auryn_runner.py), which pull requests run.

LLVM_PROFDATA and LLVM_COV name the tools (default: llvm-profdata-23,
llvm-cov-23, as CI's build image has them).
"""

import concurrent.futures
import os
import subprocess
import sys
import tempfile

PROFDATA = os.environ.get("LLVM_PROFDATA", "llvm-profdata-23")
COV = os.environ.get("LLVM_COV", "llvm-cov-23")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def profiles(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".profraw"))


def first_profile(folder):
    """The sequence number tests/infra/class_coverage.py gave the folder's first profile: the
    order the classes ran in."""
    return min(int(f.split("-", 1)[0]) for f in os.listdir(folder) if f.endswith(".profraw"))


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


def export(folder, module, out_path):
    with tempfile.TemporaryDirectory() as tmp:
        merged = os.path.join(tmp, "class.profdata")
        subprocess.run([PROFDATA, "merge", "-sparse", *profiles(folder), "-o", merged],
                       check=True, capture_output=True)
        lcov = subprocess.run([COV, "export", "-format=lcov", "-instr-profile", merged, module],
                              check=True, capture_output=True, text=True).stdout
    with open(out_path, "w") as f:
        f.write(repository_lines(lcov))


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    per_class_dir, module, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    # A class that ran no server has no coverage to record: Auryn would find
    # no test to give it, so it is left out of ids.txt as well.
    classes = [entry for entry in os.scandir(per_class_dir)
               if entry.is_dir() and profiles(entry.path)]
    classes.sort(key=lambda entry: first_profile(entry.path))
    ids = []
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        jobs = []
        for entry in classes:
            with open(os.path.join(entry.path, "id")) as f:
                ids.append(f.read().strip())
            jobs.append(pool.submit(export, entry.path, module,
                                    os.path.join(out_dir, entry.name + ".info")))
        for job in jobs:
            job.result()
    with open(os.path.join(out_dir, "ids.txt"), "w") as f:
        f.writelines(i + "\n" for i in ids)
    print(f"{len(ids)} test classes exported")


if __name__ == "__main__":
    main()
