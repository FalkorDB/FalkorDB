#!/usr/bin/env python3
"""Split flow_tests_done.txt into two GHA-matrix arrays based on whether each
test file calls Env() with arguments that require a private redis instance.

A file goes to `spawn_files` if ANY Env() invocation passes one of:
  - moduleArgs WITH an immutable key (see IMMUTABLE_MODULE_ARGS below) —
    immutable keys can't be set at runtime via GRAPH.CONFIG SET, so the
    test genuinely needs a private redis loaded with those args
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
suitable for `>> $GITHUB_OUTPUT`."""

import importlib.util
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
# Loaded straight off its path rather than imported as `infra.module_args`
# because this script also runs as a bare `python3 tests/flow/test_matrix_split.py`
# CI step, before the test requirements exist, and `tests/infra/__init__.py`
# would drag in pytest and redis. The list lives there so the service backend
# and the root suites agree with this classifier instead of keeping a second
# copy.
#
# Deliberately not `sys.path.insert(.../infra)`: pytest imports this file
# during collection of tests/flow, so that would prepend the infra directory
# to sys.path for the whole session and make `clients`, `docker`, `env`,
# `local` and friends resolvable as top-level modules — shadowing e.g. the
# PyPI `docker` SDK if it were ever added.
def _load_immutable_module_args():
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "infra", "module_args.py")
    spec = importlib.util.spec_from_file_location("_falkor_module_args", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IMMUTABLE_MODULE_ARGS


IMMUTABLE_MODULE_ARGS = _load_immutable_module_args()

# Lifecycle control the shared service can't provide: a test that stops,
# starts or restarts its server, or reaches for the server process itself,
# needs an instance of its own. Under RLTest these silently ran against the
# shared service in CI and only appeared to pass.
#
# `masterProcess` is reachable both directly and through the envRunner shim,
# so match either spelling. The match is syntactic: it can't tell reachable
# code from a skipped test body, and over-routing to spawn is the safe
# direction — spawn can do everything services can.
LIFECYCLE_RE = re.compile(
    r"\benv\s*\.\s*(?:envRunner\s*\.\s*)?"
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


def main():
    list_path = "flow_tests_done.txt"
    if len(sys.argv) > 1:
        list_path = sys.argv[1]

    services, spawn = [], []
    with open(list_path) as f:
        for line in f:
            entry = line.strip()
            if not entry:
                continue
            paths = files_for_entry(entry)
            if not paths:
                # Unresolvable entry — treat as spawn to be safe (better to
                # over-spawn than to miss a moduleArgs file).
                spawn.append(entry)
                continue
            (spawn if needs_spawn(paths) else services).append(entry)

    # Sort each bucket so the matrix cells come out in the same order across
    # runs. Without this the order is whatever flow_tests_done.txt happens to
    # be in, which is usually stable but not guaranteed.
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
