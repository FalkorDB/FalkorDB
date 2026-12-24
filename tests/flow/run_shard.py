#!/usr/bin/env python3
"""Run one CI shard of flow test files, one `./flow.sh` per file.

A shard is a list of flow test files that one CI job runs, so the job's
start-up (runner, container, checkout) is paid once per shard instead of once
per file. tests/flow/test_matrix_split.py packs the shards; this script runs
one of them. The files come as a JSON array in $SHARD_FILES.

Each file keeps what it had as a job of its own: its own `./flow.sh` run with
FAIL_FAST, its own exit status and its own timeout (--file-timeout). A failed
or timed-out file does not stop the shard: the next file runs, and the script
exits non-zero at the end if any file failed.

Against the shared service (--services), files share one server and its
replica, so whatever one file leaves behind would reach the next. Each Env()
FLUSHALLs the data; what it leaves is configuration: the runtime module args a
file sets with GRAPH.CONFIG SET, a CONFIG SET, an ACL user. So before the
first file the script takes a snapshot of the server's and the replica's
settings, and after every file it checks that both answer, that the replica
is still linked, and that the settings equal the snapshot. A changed setting
is set back; if that fails, or a server is down or the replica unlinked, both
containers are restarted (through the docker socket the job mounts) and
checked again. A shard whose servers cannot be brought back fails the files
it did not get to run. --restart-each-file restarts them before every file
instead, so whatever a crash or a sanitizer report says, it is about the file
that ran.

Results:
- a table in $GITHUB_STEP_SUMMARY: each file's result, its passed, failed and
  skipped tests, and its seconds;
- the same as JSON in --results, which CI uploads as an artifact;
- an error annotation for each failed file, and a warning for a file whose
  tests all skipped: it ran nothing, and in its own job that went unnoticed;
- the logs of each failed file in --logs/<file>/: flow.sh empties
  tests/flow/logs at every start, so they are moved out before the next file.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FLOW_LOGS = os.path.join(REPO_ROOT, "tests", "flow", "logs")

# How long a restarted server and its replica get to answer and link again.
SERVER_WAIT_SECONDS = 90


def log(msg):
    print(msg, flush=True)


# ── the shared service ──────────────────────────────────────────────────────

class Services:
    """The shared server and its replica: their health, settings and restart."""

    def __init__(self, args):
        import redis  # the test venv's; only services mode needs it

        self.redis = redis
        self.master = (os.getenv("FALKORDB_HOST", "falkordb"),
                       int(os.getenv("FALKORDB_PORT", "6379")))
        self.replica = (os.getenv("FALKORDB_REPLICA_HOST", "replica"),
                        int(os.getenv("FALKORDB_REPLICA_PORT", "6379")))
        self.aliases = (args.master_alias, args.replica_alias)
        self.baseline = None

    def client(self, addr):
        return self.redis.Redis(host=addr[0], port=addr[1], decode_responses=True,
                                socket_timeout=10, socket_connect_timeout=5)

    def settings(self, addr):
        """What a file can change on a server and FLUSHALL leaves."""
        c = self.client(addr)
        graph = c.execute_command("GRAPH.CONFIG", "GET", "*")
        return {
            "config": c.config_get("*"),
            "graph": {k: v for k, v in graph},
            "acl": sorted(c.execute_command("ACL", "LIST")),
        }

    def health(self):
        """None when both servers answer and the replica is linked; else why not."""
        try:
            self.client(self.master).ping()
        except Exception as e:  # noqa: BLE001 - any failure means down
            return f"the server does not answer ({e.__class__.__name__})"
        try:
            info = self.client(self.replica).info("replication")
        except Exception as e:  # noqa: BLE001
            return f"the replica does not answer ({e.__class__.__name__})"
        if info.get("role") != "slave" or info.get("master_link_status") != "up":
            return (f"the replica is not linked (role {info.get('role')}, "
                    f"link {info.get('master_link_status')})")
        return None

    def wait_healthy(self, timeout=SERVER_WAIT_SECONDS):
        deadline = time.monotonic() + timeout
        why = self.health()
        while why and time.monotonic() < deadline:
            time.sleep(1)
            why = self.health()
        return why

    def snapshot(self):
        why = self.wait_healthy()
        if why:
            raise SystemExit(f"error: the shared service is not ready: {why}")
        self.baseline = {"master": self.settings(self.master),
                         "replica": self.settings(self.replica)}

    def changes(self):
        """{server: {kind: {key: (now, then)}}} for every setting off the baseline."""
        out = {}
        for name, addr in (("master", self.master), ("replica", self.replica)):
            now, then = self.settings(addr), self.baseline[name]
            for kind in ("config", "graph"):
                diff = {k: (now[kind].get(k), v) for k, v in then[kind].items()
                        if now[kind].get(k) != v}
                diff.update({k: (v, None) for k, v in now[kind].items()
                             if k not in then[kind]})
                if diff:
                    out.setdefault(name, {})[kind] = diff
            if now["acl"] != then["acl"]:
                out.setdefault(name, {})["acl"] = {"users": (now["acl"], then["acl"])}
        return out

    def set_back(self, changes):
        """Set changed settings back; False if anything can't be."""
        for name, kinds in changes.items():
            c = self.client(self.master if name == "master" else self.replica)
            for kind, diff in kinds.items():
                if kind == "acl":
                    return False
                for key, (_now, then) in diff.items():
                    if then is None:
                        return False
                    try:
                        if kind == "config":
                            c.config_set(key, then)
                        else:
                            c.execute_command("GRAPH.CONFIG", "SET", key, then)
                    except self.redis.RedisError:
                        return False
        return True

    def containers(self):
        """{alias: container id} for the server's and the replica's containers."""
        ids = subprocess.run(["docker", "ps", "-aq"], check=True,
                             capture_output=True, text=True).stdout.split()
        found = {}
        for cid in ids:
            nets = subprocess.run(
                ["docker", "inspect", "--format", "{{json .NetworkSettings.Networks}}", cid],
                capture_output=True, text=True).stdout.strip()
            try:
                networks = json.loads(nets) or {}
            except json.JSONDecodeError:
                continue
            aliases = {a for n in networks.values() for a in (n.get("Aliases") or [])}
            for alias in self.aliases:
                if alias in aliases:
                    found[alias] = cid
        return found

    def restart(self):
        found = self.containers()
        missing = [a for a in self.aliases if a not in found]
        if missing:
            return f"no container has the network alias {', '.join(missing)}"
        # The server first, so the replica links to the new one. A graceful
        # stop lets a coverage build write its profile and a sanitizer its
        # report.
        for alias in self.aliases:
            subprocess.run(["docker", "restart", "--time", "30", found[alias]],
                           check=True, capture_output=True)
        return self.wait_healthy()

    def logs_since(self, since, directory):
        for alias, cid in self.containers().items():
            with open(os.path.join(directory, f"service-{alias}.log"), "w") as f:
                subprocess.run(["docker", "logs", "--since", since, cid],
                               stdout=f, stderr=subprocess.STDOUT)


# ── one file ────────────────────────────────────────────────────────────────

def counts(junit):
    """(passed, failed, errors, skipped) from pytest's JUnit XML, or None."""
    try:
        root = ET.parse(junit).getroot()
    except (OSError, ET.ParseError):
        return None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    total = failures = errors = skipped = 0
    for s in suites:
        total += int(s.get("tests", 0))
        failures += int(s.get("failures", 0))
        errors += int(s.get("errors", 0))
        skipped += int(s.get("skipped", 0))
    return total - failures - errors - skipped, failures, errors, skipped


def run_file(path, timeout, junit):
    """Run one file with ./flow.sh. Returns (exit code or None on timeout, seconds)."""
    env = dict(os.environ, TEST=path, FAIL_FAST="1")
    env["PYTEST_ADDOPTS"] = f"{env.get('PYTEST_ADDOPTS', '')} --junitxml={junit}".strip()
    start = time.monotonic()
    proc = subprocess.Popen(["./flow.sh"], cwd=REPO_ROOT, env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # The whole group: flow.sh execs pytest, which may have servers of its own.
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        code = None
    return code, round(time.monotonic() - start, 1)


def keep_logs(path, logs_dir):
    """Move this file's tests/flow/logs out before the next flow.sh empties it."""
    dest = os.path.join(logs_dir, os.path.basename(path)[:-3])
    os.makedirs(dest, exist_ok=True)
    if os.path.isdir(FLOW_LOGS):
        for name in os.listdir(FLOW_LOGS):
            shutil.move(os.path.join(FLOW_LOGS, name), os.path.join(dest, name))
    return dest


# ── the shard ───────────────────────────────────────────────────────────────

def summary(name, results, restarts):
    icon = {"passed": "✅", "failed": "❌", "timeout": "⏱️", "skipped": "⚠️", "not run": "⛔"}
    lines = [f"### {name}", "",
             "| File | Result | Passed | Failed | Skipped | Seconds |",
             "|---|---|---:|---:|---:|---:|"]
    for r in results:
        failed = (r["failed"] or 0) + (r["errors"] or 0)
        lines.append(f"| `{r['file']}` | {icon.get(r['result'], '')} {r['result']} | "
                     f"{r['passed'] if r['passed'] is not None else ''} | "
                     f"{failed if r['passed'] is not None else ''} | "
                     f"{r['skipped'] if r['passed'] is not None else ''} | {r['seconds']} |")
    lines.append("")
    if restarts:
        lines.append(f"The servers were restarted {len(restarts)} time(s), after: "
                     + ", ".join(f"`{f}` ({why})" for f, why in restarts) + ".")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", required=True, help="the shard's name, for the summary")
    p.add_argument("--services", action="store_true",
                   help="the files share the job's service containers")
    p.add_argument("--restart-each-file", action="store_true",
                   help="restart the service containers before every file but the first")
    p.add_argument("--file-timeout", type=int, default=900, help="seconds one file may take")
    p.add_argument("--results", required=True, help="where to write the results JSON")
    p.add_argument("--logs", required=True, help="where failed files' logs go")
    p.add_argument("--master-alias", default="falkordb")
    p.add_argument("--replica-alias", default="replica")
    args = p.parse_args()

    files = json.loads(os.environ["SHARD_FILES"])
    if not files:
        raise SystemExit("error: SHARD_FILES is empty")
    os.makedirs(args.logs, exist_ok=True)
    services = Services(args) if args.services else None
    if services:
        services.snapshot()

    results, restarts, broken = [], [], None
    tmp = tempfile.mkdtemp(prefix="shard-")
    for i, path in enumerate(files):
        r = {"file": path, "result": "not run", "exit_code": None, "passed": None,
             "failed": None, "errors": None, "skipped": None, "seconds": 0}
        results.append(r)
        if broken:
            continue
        if services and args.restart_each_file and i > 0:
            why = services.restart()
            if why:
                broken = f"the servers did not come back before {path}: {why}"
                continue
        since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log(f"::group::{path}")
        junit = os.path.join(tmp, f"{i}.xml")
        code, r["seconds"] = run_file(path, args.file_timeout, junit)
        log("::endgroup::")
        r["exit_code"] = code
        c = counts(junit)
        if c:
            r["passed"], r["failed"], r["errors"], r["skipped"] = c
        if code is None:
            r["result"] = "timeout"
        elif code != 0:
            r["result"] = "failed"
        elif c and c[0] == 0 and c[3] > 0:
            r["result"] = "skipped"
        else:
            r["result"] = "passed"

        if r["result"] in ("failed", "timeout"):
            dest = keep_logs(path, args.logs)
            if services:
                services.logs_since(since, dest)
            what = "timed out" if code is None else f"failed (exit {code})"
            log(f"::error title={path}::{path} {what} in {args.name}")
        elif r["result"] == "skipped":
            log(f"::warning title={path}::every test in {path} skipped in {args.name}")

        if services:
            why = services.health()
            if not why:
                changes = services.changes()
                if changes and services.set_back(changes) and not services.changes():
                    log(f"{path} changed settings, set back: {json.dumps(changes)}")
                elif changes:
                    why = f"changed settings: {json.dumps(changes)}"
            if why:
                log(f"{path}: {why}; restarting the servers")
                restarts.append((path, why.split(":")[0]))
                failed = services.restart()
                if not failed and services.changes():
                    failed = "settings still differ after a restart"
                if failed:
                    broken = f"the servers did not come back after {path}: {failed}"

    if broken:
        log(f"::error title={args.name}::{broken}")
    out = {"name": args.name, "files": results,
           "restarts": [{"after": f, "why": w} for f, w in restarts], "broken": broken}
    with open(args.results, "w") as f:
        json.dump(out, f, indent=1)
    table = summary(args.name, results, restarts)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(table)
    else:
        log(table)
    bad = [r["file"] for r in results if r["result"] in ("failed", "timeout", "not run")]
    log(f"{len(files) - len(bad)} of {len(files)} files passed or skipped"
        + (f"; not passed: {' '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
