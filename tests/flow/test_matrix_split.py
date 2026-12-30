#!/usr/bin/env python3
"""List the flow test files and split them into two GHA-matrix arrays, based on
whether each file needs a private server instance.

The flow test files are every `tests/flow/test_*.py` except this script. Every
reader of that list asks this script for it (`--list`): flow.sh, CI's
flow-test-matrix jobs and select-tests, .auryn/tests.toml and `bench flow`.

A file goes to `spawn_files` if ANY Env() invocation passes one of:
  - moduleArgs WITH an immutable key (see IMMUTABLE_MODULE_ARGS below) —
    immutable keys can't be set at runtime via GRAPH.CONFIG SET, so the
    test genuinely needs a private server loaded with those args
  - env='oss-cluster' — needs a multi-node cluster
  - shardsCount      — same as above
  - a check for FALKORDB_USE_SERVICE or uses_existing_service() — the file
                       skips itself on the shared service, so only a server
                       of its own runs it

NOT spawn-forcing (the services job handles these directly):
  - enableDebugCommand — services container is launched with
                         REDIS_ARGS=--enable-debug-command yes
  - useSlaves          — services job runs a second `replica` container
                         (common.py services mode + _attach_slave)
  - moduleArgs with only runtime-mutable keys (TIMEOUT*, MAX_QUEUED_QUERIES,
                         RESULTSET_SIZE, QUERY_MEM_CAPACITY,
                         DELTA_MAX_PENDING_CHANGES, VKEY_MAX_ENTITY_COUNT) —
                         common.py applies these via GRAPH.CONFIG SET on the
                         shared service after FLUSHALL.

`--list` prints the files one per line and does nothing else.

Otherwise outputs are emitted as `services_files=<json>` and `spawn_files=<json>` lines
suitable for `>> $GITHUB_OUTPUT`.

`--only FILE` keeps only what FILE names, one per line as Auryn's test
selection prints them: a test file (`tests/flow/test_xyz.py`, the .py always
there), a test class in one (`tests/flow/test_xyz.py::testXyz`, or a test
function outside any class), or a test (`tests/flow/test_xyz.py::testXyz::test01`);
the pull-request run passes it (_ci-pipeline.yml, `select-tests`). A picked test
runs alone, as an entry `file::Class::test` (tests/flow/run_shard.py), unless
running its class whole costs less; a class runs whole as an entry
`file::Class`, and a file all of whose classes run whole runs whole (see
`selected()`). Either bucket may then be empty: its matrix jobs skip on `[]`.
Without `--only` every entry is a whole file.

`shards=<json>` packs the same files into shards, one CI job each (see
tests/flow/run_shard.py), so a job's start-up is paid per shard rather than
per file. For each flavour that runs the flow tests (release, a-sanitizer,
coverage) it holds three lists of shards: `services` and `spawn` for the image
vehicle's two buckets, `all` for the artifact vehicle's single matrix. A shard
is {"index", "count", "seconds", "files"}; "files" holds its entries, files,
classes or tests. Entries are packed longest first into the shard with the
least work so far, by their seconds in tests/flow/durations.json; a file the
table does not know counts as its flavour's median, so a stale table only
unbalances the shards. A class counts as its share of its file's test
functions, and a test run alone as its share plus ALONE_SECONDS. The shard
count aims at `--shard-seconds` of tests each (default 300)."""

import ast
import functools
import json
import math
import os
import re
import statistics
import sys
import warnings

# GitHub Actions caps one workflow run's matrix at 256 jobs and drops the rest
# without failing. _flow-flavour.yml is called once per flavour and, for the
# release flavour (_image-leg.yml), once per architecture, so each call gets
# its own budget and runs both buckets on one architecture.
GHA_MATRIX_CAP = 256
MAX_ARCHS = 1

# The flavours the flow tests run under, as the callers name them, and the
# seconds of tests a shard aims at (`--shard-seconds`).
FLAVOURS = ("release", "a-sanitizer", "coverage")
SHARD_SECONDS = 300

# What running one test alone costs on top of its share of its file's time:
# starting pytest, the class's servers and its set-up. 0.4 s per test was the
# median over 104 files on a Mac (12-28, every test alone vs each file whole);
# CI is slower and starts containers for the spawn bucket, so count more.
ALONE_SECONDS = 2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Cluster topology forces spawn regardless of moduleArgs.
CLUSTER_RE = re.compile(
    r"\bEnv\s*\([^)]*\b(oss-cluster|shardsCount)\b",
    re.DOTALL,
)

# moduleArgs keys that can't be changed at runtime — these force spawn so
# the module loads with the right value baked in. Anything not on this list
# is assumed runtime-mutable via GRAPH.CONFIG SET and can ride a shared
# service container.
#
# The list lives in tests/infra/module_args.py so the service backend and the
# root suites agree with this classifier instead of keeping a second copy. This
# file also runs as a bare `python3 tests/flow/test_matrix_split.py` CI step,
# where only the script's own directory is on sys.path, so add tests/ the way
# pytest does for the suites.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infra.module_args import IMMUTABLE_MODULE_ARGS  # noqa: E402

# Lifecycle control the shared service can't provide: a test that stops,
# starts or restarts its server, or reaches for the server process itself,
# needs an instance of its own. Run against the shared service they
# would only appear to pass.
#
# The match is syntactic: it can't tell reachable
# code from a skipped test body, and over-routing to spawn is the safe
# direction — spawn can do everything services can.
LIFECYCLE_RE = re.compile(
    r"\benv\s*\.\s*"
    r"(stop|start|restart_and_reload|masterProcess)\b",
)

# A file that checks for the shared service has said it cannot run there: it
# skips itself, so in the services bucket it would never run at all.
SERVICE_CHECK_RE = re.compile(r"\bFALKORDB_USE_SERVICE\b|\buses_existing_service\s*\(")

# `Env(...moduleArgs="...string...")` — capture the literal string content.
# Handles f-strings (`f"..."`) and both quote styles. re.DOTALL so the
# literal can span multiple lines.
MODULE_ARGS_RE = re.compile(
    r"\bmoduleArgs\s*=\s*f?['\"]([^'\"]*)['\"]",
    re.DOTALL,
)

# `Env(..., moduleArgs=<variable_or_expression>, ...)` — anything where the
# value isn't a string literal. The classifier can't introspect the
# variable's runtime value, so it has to conservatively force the file into
# the spawn bucket (immutable keys might be in there). Negative lookahead
# excludes the literal forms MODULE_ARGS_RE already covers.
MODULE_ARGS_NONLITERAL_RE = re.compile(
    r"\bmoduleArgs\s*=\s*(?!f?['\"])\S",
)


def flow_files():
    """Every flow test file, as a path relative to the repository root."""
    flow_dir = os.path.join(REPO_ROOT, "tests", "flow")
    this = os.path.basename(__file__)
    return sorted(
        f"tests/flow/{name}"
        for name in os.listdir(flow_dir)
        if name.startswith("test_") and name.endswith(".py") and name != this
    )


def split_entry(entry):
    """`file::Class` -> (file, "Class"); `file::Class::test` -> (file, "Class");
    a whole file -> (file, None)."""
    path, _, unit = entry.partition("::")
    return path, unit.split("::", 1)[0] or None


def entry_test(entry):
    """`file::Class::test` -> "test"; any other entry -> None."""
    parts = entry.split("::")
    return parts[2] if len(parts) > 2 else None


@functools.cache
def collected_units(path):
    """What pytest collects at the top of `path` (pytest.ini: `test*` and
    `Test*` classes, `test*` functions), in the file's order:
    {name: (position, its test functions' names)}. A class has its own `test*`
    methods (those it inherits are not seen here); a function outside any class
    is its own one test."""
    with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as f:
        source = f.read()
    with warnings.catch_warnings():
        # old test files have string escapes Python warns about
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source, path)
    units = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith(("test", "Test")):
            tests = tuple(b.name for b in node.body
                          if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and b.name.startswith("test"))
            units[node.name] = (len(units), tests)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            units[node.name] = (len(units), (node.name,))
    return units


def count_tests(tests):
    """A class's test functions for its share of its file's time: at least one."""
    return max(len(tests), 1)


def entry_key(entry):
    """Files in order, a file's classes in the order the file has them, and a
    class's tests in the order the class has them, after the class itself."""
    path, unit = split_entry(entry)
    if unit is None:
        return (path, -1, -1)
    position, tests = collected_units(path).get(unit, (math.inf, ()))
    test = entry_test(entry)
    return (path, position, -1 if test is None else
            tests.index(test) if test in tests else math.inf)


def share(entry):
    """The part of its file's run time an entry takes: a class's test functions,
    or one test, over the file's."""
    path, unit = split_entry(entry)
    if unit is None:
        return 1
    units = collected_units(path)
    total = sum(count_tests(tests) for _, tests in units.values())
    if entry_test(entry) is not None:
        return 1 / total
    return count_tests(units[unit][1]) / total


def alone_is_cheaper(picked, tests, file_seconds, file_tests):
    """Whether running `picked` tests of a class alone, each with its own
    servers and set-up, costs less than running the class's `tests` whole."""
    each = file_seconds / file_tests
    return len(picked) * (each + ALONE_SECONDS) < count_tests(tests) * each + ALONE_SECONDS


def selected(lines, seconds=None):
    """{file: its entries} for --only's lines.

    A test a line names (`file::Class::test`) runs alone, as that entry, unless
    the class runs whole: when a line names the class, when its lines name a
    test the class does not define itself (one it inherits, say), when they name
    every test it has, or when running the picked tests alone costs more than
    the class (alone_is_cheaper(), by `seconds`, {file: seconds}, its file's
    time). A function outside any class is its own one test, its entry
    `file::test_f`.

    A file runs whole when a line names it, when a line names a class its file
    here does not define at the top (one it imports, say: pytest runs whatever
    the id names, but nothing here can check that it still exists), or when
    every class it has runs whole."""
    seconds = seconds or {}
    picked = {}  # {file: None (whole) or {unit: None (whole) or {tests}}}
    for line in lines:
        path, _, rest = line.strip().partition("::")
        if not path:
            continue
        unit, _, test = rest.split("[", 1)[0].partition("::")
        if not unit:
            picked[path] = None
        elif picked.get(path, ()) is not None:
            units = picked.setdefault(path, {})
            if not test:
                units[unit] = None
            elif units.get(unit, ()) is not None:
                units.setdefault(unit, set()).add(test.split("::", 1)[0])
    known = [s for s in seconds.values() if s is not None]
    default = statistics.median(known) if known else 1
    out = {}
    for path, units in picked.items():
        if not os.path.exists(os.path.join(REPO_ROOT, path)):
            continue  # not a test file here: flow_files() drops it anyway
        here = collected_units(path)
        if units is None or not units.keys() <= here.keys():
            out[path] = [path]
            continue
        file_tests = sum(count_tests(tests) for _, tests in here.values())
        entries = []
        for unit, tests in units.items():
            own = here[unit][1]
            if (tests is None or not tests <= set(own) or tests == set(own)
                    or not alone_is_cheaper(tests, own, seconds.get(path, default), file_tests)):
                entries.append(f"{path}::{unit}")
            else:
                entries.extend(f"{path}::{unit}::{t}" for t in tests)
        if all(entry_test(e) is None for e in entries) and len(entries) == len(here):
            out[path] = [path]
        else:
            out[path] = sorted(entries, key=entry_key)
    return out


def needs_spawn(path):
    with open(path, encoding="utf-8") as f:
        content = f.read()
    # Cluster topology — always spawn.
    if CLUSTER_RE.search(content):
        return True
    # Server lifecycle control — always spawn.
    if LIFECYCLE_RE.search(content):
        return True
    # Skips itself on the shared service — spawn, or it never runs.
    if SERVICE_CHECK_RE.search(content):
        return True
    # moduleArgs with at least one immutable key — spawn.
    # Word-boundary match so e.g. "TIMEOUT" doesn't false-positive against
    # "TIMEOUT_DEFAULT" or "TIMEOUT_MAX" (those are genuinely runtime-mutable).
    for match in MODULE_ARGS_RE.finditer(content):
        args_str = match.group(1)
        if any(
            re.search(rf"\b{re.escape(key)}\b", args_str)
            for key in IMMUTABLE_MODULE_ARGS
        ):
            return True
    # moduleArgs passed via variable/expression — we can't introspect
    # the value, so conservatively force spawn. Better to over-spawn
    # than to misclassify a file that needs load-time args.
    if MODULE_ARGS_NONLITERAL_RE.search(content):
        return True
    return False


def durations():
    """{flavour: {file: seconds}} from tests/flow/durations.json."""
    path = os.path.join(REPO_ROOT, "tests", "flow", "durations.json")
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    return {flavour: table.get(flavour, {}) for flavour in FLAVOURS}


def pack(files, seconds, target):
    """Pack `files`, the entries (whole files, `file::Class` or
    `file::Class::test`), into shards of about `target` seconds of tests each.

    `seconds` maps a file to its run time; a file it lacks counts as the
    median of the times it has, a class as its share() of its file's, and a test
    run alone as its share plus ALONE_SECONDS.
    Longest first, each entry goes to the shard with the least work so far.
    Every entry lands in exactly one shard, which is checked here: an entry no
    shard runs is a test that silently stops running."""
    if not files:
        return []
    known = [s for s in seconds.values() if s is not None]
    default = statistics.median(known) if known else 1
    # An entry under a second still costs its start-up: count it as one.
    cost = {f: max(seconds.get(split_entry(f)[0], default) * share(f)
                   + (ALONE_SECONDS if entry_test(f) is not None else 0), 1)
            for f in files}
    count = max(1, min(len(files), math.ceil(sum(cost.values()) / target)))
    shards = [{"seconds": 0, "files": []} for _ in range(count)]
    for f in sorted(files, key=lambda f: (-cost[f], f)):
        shard = min(shards, key=lambda s: s["seconds"])
        shard["files"].append(f)
        shard["seconds"] += cost[f]
    packed = [f for s in shards for f in s["files"]]
    if sorted(packed) != sorted(files) or len(set(packed)) != len(packed):
        raise SystemExit("error: shard packing lost or repeated a file")
    return [
        {"index": i + 1, "count": count, "seconds": round(s["seconds"]),
         "files": sorted(s["files"], key=entry_key)}
        for i, s in enumerate(sorted(shards, key=lambda s: -s["seconds"]))
    ]


def shards_for(services, spawn, target):
    """The `shards` output: {flavour: {"services", "spawn", "all": [shard]}}."""
    table = durations()
    return {
        flavour: {
            "services": pack(services, table[flavour], target),
            "spawn": pack(spawn, table[flavour], target),
            "all": pack(services + spawn, table[flavour], target),
        }
        for flavour in FLAVOURS
    }


def main():
    os.chdir(REPO_ROOT)
    args = sys.argv[1:]
    if args == ["--list"]:
        print("\n".join(flow_files()))
        return
    only = None
    if "--only" in args:
        i = args.index("--only")
        with open(args[i + 1]) as f:
            only = selected(f, durations()["release"])
        del args[i:i + 2]
    target = SHARD_SECONDS
    if "--shard-seconds" in args:
        i = args.index("--shard-seconds")
        target = int(args[i + 1])
        del args[i:i + 2]
        if target <= 0:
            sys.exit("error: --shard-seconds must be positive")
    if args:
        sys.exit(f"usage: {sys.argv[0]} [--list | [--only FILE] [--shard-seconds N]]")

    services, spawn = [], []
    for path in flow_files():
        if only is not None and path not in only:
            continue
        (spawn if needs_spawn(path) else services).extend(only[path] if only is not None else [path])

    # Sort each bucket so the matrix cells come out in the same order across
    # runs.
    services.sort(key=entry_key)
    spawn.sort(key=entry_key)
    print(f"services_files={json.dumps(services)}")
    print(f"spawn_files={json.dumps(spawn)}")
    # `test_files` is the union for callers that don't care about the split
    # (coverage-flow runs against a locally-built .so, no docker involved).
    print(f"test_files={json.dumps(services + spawn)}")
    shards = shards_for(services, spawn, target)
    print(f"shards={json.dumps(shards)}")
    # On stderr so it shows up in the GHA log without polluting $GITHUB_OUTPUT.
    print(f"  services: {len(services)}, spawn: {len(spawn)}", file=sys.stderr)
    for flavour, buckets in shards.items():
        counts = ", ".join(f"{bucket} {len(s)}" for bucket, s in buckets.items())
        print(f"  {flavour} shards: {counts}", file=sys.stderr)

    # GitHub caps a workflow run at 256 matrix jobs and SILENTLY DROPS the
    # over-budget cells — the ceiling arrives as tests quietly ceasing to run,
    # not as a red X. Each _flow-flavour.yml call runs both buckets on one
    # architecture. Fail loudly instead, so the cap announces itself the first
    # time it is reached.
    #
    # rust-push.yml still runs one cell per file (`test_files`), so the file
    # count is the worst case; a call of the shard matrices is far below it.
    # Files, not entries: the classes and tests of one file are still one file there.
    worst_case = len({split_entry(e)[0] for e in services + spawn}) * MAX_ARCHS
    if worst_case > GHA_MATRIX_CAP:
        print(
            f"error: the release flow matrix would be {worst_case} cells "
            f"({len(services)} services + {len(spawn)} spawn, x{MAX_ARCHS} archs), "
            f"over GitHub's cap of {GHA_MATRIX_CAP} jobs per workflow run. "
            f"GHA drops the excess silently. Split the buckets into separate "
            f"_flow-flavour.yml calls, or reduce the file list.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
