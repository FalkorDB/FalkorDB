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

`--only FILE` keeps only the entries FILE names, one test file per line as
Auryn's test selection prints them (`tests/flow/test_xyz.py`, the .py always
there); the pull-request run passes it (rust-pr.yml, `select-tests`). Either
bucket may then be empty: its matrix jobs skip on `[]`."""

import json
import os
import re
import sys

# GitHub Actions caps one workflow run's matrix at 256 jobs and drops the rest
# without failing. _flow-flavour.yml is called once per flavour and, for the
# release flavour (_image-leg.yml), once per architecture, so each call gets
# its own budget and runs both buckets on one architecture.
GHA_MATRIX_CAP = 256
MAX_ARCHS = 1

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
            only = {line.strip() for line in f if line.strip()}
        del args[i:i + 2]
    if args:
        sys.exit(f"usage: {sys.argv[0]} [--list | --only FILE]")

    services, spawn = [], []
    for entry in flow_files():
        if only is not None and entry not in only:
            continue
        (spawn if needs_spawn(entry) else services).append(entry)

    # Sort each bucket so the matrix cells come out in the same order across
    # runs.
    services.sort()
    spawn.sort()
    print(f"services_files={json.dumps(services)}")
    print(f"spawn_files={json.dumps(spawn)}")
    # `test_files` is the union for callers that don't care about the split
    # (coverage-flow runs against a locally-built .so, no docker involved).
    print(f"test_files={json.dumps(services + spawn)}")
    # On stderr so it shows up in the GHA log without polluting $GITHUB_OUTPUT.
    print(f"  services: {len(services)}, spawn: {len(spawn)}", file=sys.stderr)

    # GitHub caps a workflow run at 256 matrix jobs and SILENTLY DROPS the
    # over-budget cells — the ceiling arrives as tests quietly ceasing to run,
    # not as a red X. Each _flow-flavour.yml call runs both buckets on one
    # architecture. Fail loudly instead, so the cap announces itself the first
    # time it is reached.
    worst_case = (len(services) + len(spawn)) * MAX_ARCHS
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
