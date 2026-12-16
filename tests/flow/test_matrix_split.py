#!/usr/bin/env python3
"""Split flow_tests_done.txt into two GHA-matrix arrays based on whether each
test file calls Env() with arguments that require a private server instance.

A file goes to `spawn_files` if ANY Env() invocation passes one of:
  - moduleArgs WITH an immutable key (see IMMUTABLE_MODULE_ARGS below) —
    immutable keys can't be set at runtime via GRAPH.CONFIG SET, so the
    test genuinely needs a private server loaded with those args
  - env='oss-cluster' — needs a multi-node cluster
  - shardsCount      — same as above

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

Outputs are emitted as `services_files=<json>` and `spawn_files=<json>` lines
suitable for `>> $GITHUB_OUTPUT`. `cluster_files` is the part of the spawn
bucket that needs a cluster, for the run against an Enterprise cluster.

`--only FILE` keeps only the entries FILE names, one test file per line as
Auryn's test selection prints them (`tests/flow/test_xyz.py`, the .py always
there); the pull-request run passes it (rust-pr.yml, `select-tests`). Either
bucket may then be empty: its matrix jobs skip on `[]`."""

import json
import os
import re
import sys

# GitHub Actions caps one workflow run's matrix at 256 jobs and drops the rest
# without failing. _flow-flavour.yml is called once per flavour so each call
# gets its own budget; the release flavour is the binding one because it runs
# both buckets across two architectures.
GHA_MATRIX_CAP = 256
MAX_ARCHS = 2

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


def files_for_entry(entry):
    """Resolve a flow_tests_done.txt entry to the list of .py files to scan.

    Entries come in three shapes:
      - `tests/flow/test_xyz.py`    — direct .py file
      - `tests/flow/test_xyz`       — .py file with the extension omitted
      - `tests/flow/test_xyz`       — directory containing *.py files
    """
    if os.path.isfile(entry):
        return [entry]
    if os.path.isfile(entry + ".py"):
        return [entry + ".py"]
    if os.path.isdir(entry):
        out = []
        # Sort to make the matrix-cell ordering deterministic across runs;
        # otherwise os.walk's directory-entry order varies by filesystem and
        # diffing CI logs across runs becomes harder.
        for root, dirs, names in os.walk(entry):
            dirs.sort()
            for n in sorted(names):
                if n.endswith(".py"):
                    out.append(os.path.join(root, n))
        return out
    return []


def needs_cluster(paths):
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                if CLUSTER_RE.search(f.read()):
                    return True
        except OSError:
            continue
    return False


def needs_spawn(paths):
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue
        # Cluster topology — always spawn.
        if CLUSTER_RE.search(content):
            return True
        # Server lifecycle control — always spawn.
        if LIFECYCLE_RE.search(content):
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


def canonical(entry):
    """The id test selection names an entry by: its file's path, with the .py."""
    return entry if entry.endswith(".py") else entry + ".py"


def main():
    args = sys.argv[1:]
    only = None
    if "--only" in args:
        i = args.index("--only")
        with open(args[i + 1]) as f:
            only = {line.strip() for line in f if line.strip()}
        del args[i:i + 2]
    list_path = args[0] if args else "flow_tests_done.txt"

    services, spawn, cluster = [], [], []
    with open(list_path) as f:
        for line in f:
            entry = line.strip()
            if not entry:
                continue
            if only is not None and canonical(entry) not in only:
                continue
            paths = files_for_entry(entry)
            if not paths:
                # Unresolvable entry — treat as spawn to be safe (better to
                # over-spawn than to miss a moduleArgs file).
                spawn.append(entry)
                continue
            (spawn if needs_spawn(paths) else services).append(entry)
            if needs_cluster(paths):
                cluster.append(entry)

    # Sort each bucket so the matrix cells come out in the same order across
    # runs. Without this the order is whatever flow_tests_done.txt happens to
    # be in, which is usually stable but not guaranteed.
    services.sort()
    spawn.sort()
    cluster.sort()
    print(f"services_files={json.dumps(services)}")
    print(f"spawn_files={json.dumps(spawn)}")
    # The part of the spawn bucket that needs a cluster, for the nightly run
    # against an Enterprise cluster deployment.
    print(f"cluster_files={json.dumps(cluster)}")
    # `test_files` is the union for callers that don't care about the split
    # (coverage-flow runs against a locally-built .so, no docker involved).
    print(f"test_files={json.dumps(services + spawn)}")
    # On stderr so it shows up in the GHA log without polluting $GITHUB_OUTPUT.
    print(f"  services: {len(services)}, spawn: {len(spawn)}", file=sys.stderr)

    # GitHub caps a workflow run at 256 matrix jobs and SILENTLY DROPS the
    # over-budget cells — the ceiling arrives as tests quietly ceasing to run,
    # not as a red X. The worst case is the release flavour, which multiplies
    # both buckets by two architectures. Fail loudly instead, so the cap
    # announces itself the first time it is reached.
    worst_case = (len(services) + len(spawn)) * MAX_ARCHS
    if worst_case > GHA_MATRIX_CAP:
        print(
            f"error: the release flow matrix would be {worst_case} cells "
            f"({len(services)} services + {len(spawn)} spawn, x{MAX_ARCHS} archs), "
            f"over GitHub's cap of {GHA_MATRIX_CAP} jobs per workflow run. "
            f"GHA drops the excess silently. Split a flavour into its own "
            f"_flow-flavour.yml call, or reduce the file list.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
