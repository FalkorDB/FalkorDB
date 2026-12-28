#!/usr/bin/env python3
"""Turn the coverage of each flow test class into an LCOV file, for Auryn.

Usage: class_lcov.py PER_CLASS_DIR MODULE OUT_DIR

PER_CLASS_DIR is what a run with FLOW_COVERAGE_PER_CLASS left: a folder per
test class (tests/infra/class_coverage.py). Each class's folder becomes
OUT_DIR/<folder>.info, its source paths relative to the repository
(`SF:graph/src/...`), as .auryn/tests.toml reads them. OUT_DIR/ids.txt lists
the classes' ids in the order they ran. Run it only after a run that passed:
a file whose run failed keeps no per-class coverage, and Auryn then records
the whole file as one failed test (tests/flow/auryn_runner.py), which pull
requests run.

A class whose servers wrote no profile (one that shuts its server down, say)
is listed too, after the others, but gets no .info: Auryn records it as
failed, so every pull request runs it, rather than none.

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


def class_id(folder):
    with open(os.path.join(folder, "id")) as f:
        return f.read().strip()


def listed(per_class_dir):
    """(every class's id, the class folders with profiles): those in the order they ran,
    then the classes without coverage, by id."""
    folders = [entry.path for entry in os.scandir(per_class_dir) if entry.is_dir()]
    covered = sorted((f for f in folders if profiles(f)), key=first_profile)
    uncovered = sorted(class_id(f) for f in folders if not profiles(f))
    return [class_id(f) for f in covered] + uncovered, covered


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    per_class_dir, module, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    ids, covered = listed(per_class_dir)
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        jobs = [pool.submit(export, folder, module,
                            os.path.join(out_dir, os.path.basename(folder) + ".info"))
                for folder in covered]
        for job in jobs:
            job.result()
    with open(os.path.join(out_dir, "ids.txt"), "w") as f:
        f.writelines(i + "\n" for i in ids)
    print(f"{len(covered)} test classes exported, {len(ids) - len(covered)} without coverage")


if __name__ == "__main__":
    main()
