#!/usr/bin/env python3
"""Reconcile a feature build's test runs against its strict ledger.

A feature that is off by default (the native vector index's `vector-index`) runs every e2e and
flow suite in CI under the feature. Until each path is wired, some tests fail there; the ledger
(``vector_index.txt``) lists them, each with the Task whose pull request wires its path.

The check runs in BOTH directions and either one fails the job:

* an **unledgered failure**: a test failed that the ledger does not list. A regression, or a gap
  nobody wrote down; both need a person.
* a **ledgered pass**: a listed test passed. The pull request that made it pass deletes its line.
  Without this direction the ledger rots into a list of things that quietly started working.

It also fails on what would let either direction pass unseen: a ledgered test that did not run
(skipped, or its suite died first), and a suite that cannot be read (no results, a pytest exit
status other than 0 or 1, a collection error, no test reported, or an exit status its results
contradict).

Usage::

    check_ledger.py --ledger tests/ledger/vector_index.txt --results DIR --expect SUITES

``DIR`` holds one ``<slug>.json`` per pytest run, ``{"suite": <name>, "exit": <status>}``, next to
its JUnit XML ``<slug>.xml`` (``--junitxml``). ``SUITES`` names every suite that must have
reported, one per line. Run it from the checkout the tests ran from: a JUnit class name is turned
back into a node id by finding its test file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

# `tests/flow/test_x.py::testX::test_y  #4321`: the test's pytest node id, then the issue whose
# pull request wires its path. The node id is everything before the issue, since a parameter id
# may hold spaces.
ENTRY = re.compile(r"(\S.*?)\s+#[0-9]+")


class Result(NamedTuple):
    test: str  # pytest node id
    outcome: str  # passed, failed or skipped
    message: str


class Suite(NamedTuple):
    name: str
    results: list[Result]
    problem: str | None  # why the suite cannot be reconciled, if it cannot


def read_ledger(path: Path) -> dict[str, str]:
    """Map each ledgered node id to its line. A line that names no issue, or a test twice, is an
    error: an entry that cannot say which pull request removes it cannot be held to that. So is a
    line for the TCK, which is one test that stops at its first failing scenario."""
    ledger: dict[str, str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entry = ENTRY.fullmatch(line)
        if entry is None:
            sys.exit(f"{path}:{number}: `{line}` is not `<node id>  #<issue>`")
        test = entry.group(1)
        if test.startswith("tests/tck/"):
            # One pytest test runs every scenario and stops at the first failure: a line for it
            # would excuse the whole TCK, every scenario after the one that failed included.
            sys.exit(f"{path}:{number}: `{test}` is the TCK: a TCK failure is a regression, never a line")
        if test in ledger:
            sys.exit(f"{path}:{number}: `{test}` is ledgered twice")
        ledger[test] = line
    return ledger


def node_id(case: ET.Element, root: Path) -> str | None:
    """A JUnit test case's pytest node id, or None for a case that names no test, such as a module
    that failed to collect (an empty class name).

    pytest writes a node id's file as a dotted module, then its classes, as the class name. The
    longest prefix that is a file under `root` is the module. Not the case's `file`: that is where
    the test function is defined, another module's for an inherited test."""
    parts, name = case.get("classname", "").split("."), case.get("name")
    for end in range(len(parts), 0, -1):
        file = "/".join(parts[:end]) + ".py"
        if name and (root / file).is_file():
            return "::".join([file, *parts[end:], name])
    return None


def read_suite(meta: Path, root: Path) -> Suite:
    """Read one pytest run: its exit status and its JUnit results."""
    try:
        record = json.loads(meta.read_text(encoding="utf-8"))
        name, status = str(record["suite"]), int(record["exit"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Suite(meta.stem, [], f"unreadable {meta.name}: {error}")
    try:
        cases = ET.parse(meta.with_suffix(".xml")).getroot().iter("testcase")
    except (OSError, ET.ParseError) as error:
        return Suite(name, [], f"exit {status}, and no JUnit results: {error}")
    results, unnamed = [], []
    for case in cases:
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        outcome = "skipped" if case.find("skipped") is not None else "passed"
        if bad is not None:
            outcome = "failed"
        test = node_id(case, root)
        if test is None:
            unnamed.append(f"{case.get('name')}: {(bad.get('message') if bad is not None else '')}")
        else:
            message = (bad.get("message") or "") if bad is not None else ""
            results.append(Result(test, outcome, message.splitlines()[0] if message else ""))
    failed = any(r.outcome == "failed" for r in results)
    # pytest: 0 all passed, 1 some failed; 2 interrupted (a collection error), 3 internal error,
    # 4 usage error, 5 nothing collected. Only 0 and 1 mean every test reported. 124 and 137 are
    # the CI step's time limit for a file (`timeout`): it was stopped.
    if status in (124, 137):
        problem = f"exit {status}: stopped at the time limit for a file, before every test reported"
    elif unnamed:
        problem = f"exit {status}; a result that names no test: {unnamed[0]}"
    elif status not in (0, 1):
        problem = f"pytest exit {status}: it stopped before every test reported"
    elif not results:
        problem = f"exit {status}, but no test reported a result"
    elif status != int(failed):
        problem = f"exit {status}, but its results say {'a test failed' if failed else 'all passed'}"
    else:
        problem = None
    return Suite(name, results, problem)


def selected(test: str, files: set[str], parts: set[str]) -> bool:
    """Whether `test`, a node id, is in one of `files` or under one of `parts` (`file::Class`, or
    `file::Class::test` for each of its parametrized cases)."""
    return test.split("::")[0] in files or any(
        test == part or test.startswith((f"{part}::", f"{part}[")) for part in parts
    )


def report(heading: str, lines: list[str], advice: str) -> None:
    if lines:
        print(f"\n{heading}")
        for line in lines:
            print(f"  {line}")
        print(f"\n  {advice}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--expect", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path(), help="the checkout the tests ran from")
    ap.add_argument(
        "--partial",
        action="store_true",
        help="the run is a selection of the flow tests: a ledgered test that no expected suite "
        "covers was not selected, rather than not run. A suite named for part of a file "
        "(`file::Class`, `file::Class::test`) covers that part; any other, its file and every "
        "file it reported results in",
    )
    args = ap.parse_args()

    ledger = read_ledger(args.ledger)
    expected = {s.strip() for s in args.expect.read_text(encoding="utf-8").splitlines() if s.strip()}
    suites = [read_suite(meta, args.root) for meta in sorted(args.results.glob("*.json"))]
    if not expected:
        print("error: no suite is expected: the list of suites is empty", file=sys.stderr)
        return 2

    reported = {s.name for s in suites}
    dead = [f"{s.name}: {s.problem}" for s in suites if s.problem]
    dead += [f"{name}: reported nothing" for name in sorted(expected - reported)]
    dead += [f"{name}: reported, but is not an expected suite" for name in sorted(reported - expected)]

    failures, passes, ran = [], [], set()
    for suite in suites:
        for result in suite.results:
            if result.outcome == "skipped":
                continue
            ran.add(result.test)
            if result.outcome == "failed" and result.test not in ledger:
                failures.append(f"{result.test}  ({suite.name})\n    {result.message}")
            elif result.outcome == "passed" and result.test in ledger:
                passes.append(f"{ledger[result.test]}  ({suite.name})")
    # What this run selected. A flow suite is a file, `.py` or not, or part of one: a pull request
    # can run a class or a test of a file alone. Any other suite selects the files it reported in.
    parts = {name for name in expected if "::" in name}
    files = {r.test.split("::")[0] for suite in suites if "::" not in suite.name for r in suite.results}
    files |= {name.removesuffix(".py") + ".py" for name in expected - parts}
    unselected = [t for t in sorted(set(ledger) - ran) if args.partial and not selected(t, files, parts)]
    never_ran = [ledger[test] for test in sorted(set(ledger) - ran - set(unselected))]

    report(
        "UNLEDGERED FAILURES: failed, and not in the ledger:",
        failures,
        "A regression, or a gap nobody recorded. Fix it, or ledger it with the issue that wires it.",
    )
    report(
        "LEDGERED PASSES: in the ledger, and passed:",
        passes,
        "Delete these lines, in the pull request that made them pass.",
    )
    report(
        "LEDGERED, BUT DID NOT RUN:",
        never_ran,
        "Skipped, or its suite died first: neither a pass nor a failure. Fix the run; keep the lines.",
    )
    report(
        "SUITES THAT CANNOT BE RECONCILED:",
        dead,
        "A suite that did not report every test hides its failures and its passes alike.",
    )
    if failures or passes or never_ran or dead:
        return 1
    tests = sum(len(s.results) for s in suites)
    if unselected:
        print(f"{len(unselected)} ledgered tests are in files this selection did not run")
    print(
        f"ledger reconciled: {len(suites)} suites, {tests} results; "
        f"{len(ledger) - len(unselected)} ledgered tests ran, and each failed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
