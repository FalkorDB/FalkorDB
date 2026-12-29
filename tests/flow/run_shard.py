#!/usr/bin/env python3
"""Run one CI shard of flow test files, one `./flow.sh` per file.

A shard is a list of flow test files that one CI job runs, so the job's
start-up (runner, container, checkout) is paid once per shard instead of once
per file. tests/flow/test_matrix_split.py packs the shards; this script runs
one of them. The files come as a JSON array in $SHARD_FILES.

Each file keeps what it had as a job of its own: its own `./flow.sh` run with
FAIL_FAST, its own exit status and its own timeout (--file-timeout). A failed
or timed-out file does not stop the shard: the next file runs, and the script
exits non-zero at the end if any file failed. A file that times out gets
SIGINT, so pytest's exit hooks stop the containers it spawned and save their
logs; whatever is left of it after a grace period is killed before the next
file starts.

Against the shared service (--services), files share one server and its
replica, so whatever one file leaves behind would reach the next. Each Env()
FLUSHALLs the data; what it leaves is configuration: the runtime module args a
file sets with GRAPH.CONFIG SET, a CONFIG SET, an ACL user, a UDF library. So
before the first file the script takes a snapshot of the server's and the
replica's settings and the server's UDF libraries, and after every file it
checks that both answer, that the replica is still linked, and that the
settings equal the snapshot. A changed setting is set back and a leftover
library flushed; if that fails, the settings cannot be read, or a server is
down or the replica unlinked, both containers are restarted (through the
docker socket the job mounts) and checked again. A shard whose servers cannot
be brought back fails the files it did not get to run, and fails even when
that happens after its last file. --restart-each-file restarts them after
every file, and stops them after the last one.

A sanitizer build of the server prints a report to stderr for each error, and
one for the leaks it finds when it stops. The server's exit status does not
show either (halt_on_error=0), so a file fails if a server it used printed a
report: the shared servers, read after --restart-each-file stopped them, or the
servers the file spawned, read from the logs tests/infra/docker.py saves. A
restarted shared server first loads the graphs the file before left, so a leak
in loading a graph is reported for the file after the one that made it.

Results:
- a table in $GITHUB_STEP_SUMMARY: each file's result, its passed, failed and
  skipped tests, and its seconds, then the restarts and, if the servers broke,
  why the shard failed;
- the same as JSON in --results, which CI uploads as an artifact;
- an error annotation for each failed file, and the sanitizer reports in the
  job's log. A file whose tests all skipped
  shows as "skipped" in the table and the JSON, with no annotation: several
  files skip on purpose (in a release build, or under a sanitizer), and a
  warning on every run would be read as noise;
- the logs of each failed file in --logs/<file>/: flow.sh empties
  tests/flow/logs at every start, so they are moved out before the next file.
"""

import argparse
import glob
import json
import os
import re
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

# How long a file that timed out gets to stop after SIGINT before whatever is
# left of it is killed: its exit hook stops each container it spawned (up to
# 30 seconds each) and saves their logs.
STOP_GRACE_SECONDS = 120

# How long the processes SIGKILL was sent to get to be gone.
KILL_WAIT_SECONDS = 10


# A sanitizer's report, from its headline to its summary. The second form is
# LeakSanitizer failing to run at all, which would otherwise pass for no leaks.
SANITIZER_REPORT = re.compile(
    r"^==\d+==ERROR: \w+Sanitizer.*?(?:^SUMMARY: [^\n]*|\Z)"
    r"|^==\d+==LeakSanitizer has encountered a fatal error[^\n]*",
    re.MULTILINE | re.DOTALL)


def log(msg):
    print(msg, flush=True)


def sanitizer_reports(output):
    """The sanitizer reports in a server's output."""
    return SANITIZER_REPORT.findall(output)


def spawned_reports():
    """The sanitizer reports of the servers the last file spawned."""
    reports = []
    for path in sorted(glob.glob(os.path.join(FLOW_LOGS, "spawned-*.log"))):
        with open(path, errors="replace") as f:
            reports += sanitizer_reports(f.read())
    return reports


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
        out = {
            "config": c.config_get("*"),
            "graph": {k: v for k, v in graph},
            "acl": sorted(c.execute_command("ACL", "LIST")),
        }
        if addr == self.master:
            # The UDF libraries loaded: process state, so FLUSHALL keeps them.
            # The main server's only: GRAPH.UDF is a write command, LIST
            # included, so a read-only replica refuses it; the main server's
            # LOAD, DELETE and FLUSH replicate.
            out["udf"] = sorted(lib[1] for lib in c.execute_command("GRAPH.UDF", "LIST"))
        return out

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
        """Take the settings every file is checked against; None, or why the
        servers are not ready. Never raises, as check(): the shard still
        writes its report, every file "not run"."""
        try:
            why = self.wait_healthy()
            if why:
                return why
            self.baseline = {"master": self.settings(self.master),
                             "replica": self.settings(self.replica)}
            return None
        except Exception as e:  # noqa: BLE001 - see the docstring
            return f"the settings could not be read: {e.__class__.__name__}: {e}"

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
            if now.get("udf") != then.get("udf"):
                out.setdefault(name, {})["udf"] = {"libraries": (now["udf"], then["udf"])}
        return out

    def set_back(self, changes):
        """Set changed settings back; False if anything can't be."""
        for name, kinds in changes.items():
            c = self.client(self.master if name == "master" else self.replica)
            for kind, diff in kinds.items():
                if kind == "acl":
                    return False
                if kind == "udf":
                    if diff["libraries"][1]:
                        return False  # the snapshot had libraries of its own
                    try:
                        c.execute_command("GRAPH.UDF", "FLUSH")
                    except self.redis.RedisError:
                        return False
                    continue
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
        """{alias: container id} for the server's and the replica's containers;
        raises when one of them is not found."""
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
        missing = [a for a in self.aliases if a not in found]
        if missing:
            raise RuntimeError(f"no container has the network alias {', '.join(missing)}")
        return found

    def docker_each(self, command):
        """`docker stop` or `docker restart` the server, then its replica."""
        found = self.containers()
        # The server first, so the replica links to the new one. A graceful
        # stop lets a coverage build write its profile and a sanitizer its
        # report.
        for alias in self.aliases:
            subprocess.run(["docker", command, "--time", "30", found[alias]],
                           check=True, capture_output=True)

    def restart(self):
        self.docker_each("restart")
        return self.wait_healthy()

    def stop(self):
        """Stop both servers for good; None, or why not. Never raises, as check()."""
        try:
            self.docker_each("stop")
            return None
        except Exception as e:  # noqa: BLE001 - e.g. docker refusing the stop
            return f"{e.__class__.__name__}: {e}"

    def check(self, path):
        """None when both servers answer, the replica is linked and the settings
        are the snapshot's, after setting back what `path` changed; else why not.

        Never raises: a read that fails (a server that went away after the
        health check, a file that took the default user's rights) is a reason
        to restart, not the end of the shard and its report."""
        try:
            why = self.health()
            if why:
                return why
            changes = self.changes()
            if not changes:
                return None
            if self.set_back(changes) and not self.changes():
                log(f"{path} changed settings, set back: {json.dumps(changes)}")
                return None
            return f"changed settings: {json.dumps(changes)}"
        except Exception as e:  # noqa: BLE001 - see the docstring
            return f"the settings could not be read: {e.__class__.__name__}: {e}"

    def recover(self):
        """Restart both servers; None when they are back on the snapshot's
        settings, else why not. Never raises, as check()."""
        try:
            why = self.restart()
            if not why and self.changes():
                why = "settings still differ after a restart"
            return why
        except Exception as e:  # noqa: BLE001 - e.g. docker refusing the restart
            return f"{e.__class__.__name__}: {e}"

    def reports_since(self, since):
        """The sanitizer reports both servers printed since `since`."""
        reports = []
        for cid in self.containers().values():
            # stderr only: the server's own log goes to stdout, and the two
            # come out of `docker logs` interleaved when they are merged
            reports += sanitizer_reports(subprocess.run(
                ["docker", "logs", "--since", since, cid], check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, errors="replace").stderr)
        return reports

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


def run_file(path, timeout, junit, shard):
    """Run one file with ./flow.sh. Returns (exit code or None on timeout, seconds).

    A timeout is annotated as it happens, before the up to two minutes of
    stopping the file: a job that hits its own deadline meanwhile still names
    the file."""
    env = dict(os.environ, TEST=path, FAIL_FAST="1")
    env["PYTEST_ADDOPTS"] = f"{env.get('PYTEST_ADDOPTS', '')} --junitxml={junit}".strip()
    start = time.monotonic()
    proc = subprocess.Popen(["./flow.sh"], cwd=REPO_ROOT, env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"::error title={path}::{path} timed out after {timeout} s in {shard}")
        stop_group(proc, STOP_GRACE_SECONDS)
        code = None
    return code, round(time.monotonic() - start, 1)


def signal_group(pgid, sig):
    """Send `sig` to the process group; False when none of it is running.

    A process that has exited but is not yet reaped stays in its group: Linux
    takes a signal for it and drops it, macOS refuses one (EPERM) when every
    process in the group is such. Either way there is nothing left to stop."""
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def group_alive(pgid):
    """True while a process of the group is left, an exited one included until
    it is reaped. The CI jobs run with `docker --init`, whose first process
    reaps the file's orphans; without it they would count here until the job
    ends."""
    return signal_group(pgid, 0)


def stop_group(proc, grace):
    """Stop the file's whole process group (flow.sh execs pytest, which may run
    servers of its own) and return once none of it is left.

    SIGINT first, as Ctrl-C: pytest ends its session and its exit hooks run,
    so tests/infra/docker.py stops the containers a spawned Env() made, which
    are not in the group, and saves their logs. SIGTERM would skip those hooks.
    What is still there after `grace` (pytest's own servers included, which can
    outlive it) is killed, so the next file never starts beside this one's.

    The file may end between the timeout and the first signal: then nothing
    takes the signals, and the stop is only the wait for its exit status."""
    signal_group(proc.pid, signal.SIGINT)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        proc.poll()  # reap pytest, or its pid keeps the group alive
        if not group_alive(proc.pid):
            break
        time.sleep(0.2)
    signal_group(proc.pid, signal.SIGKILL)
    proc.wait()
    # A signal is sent, not done: wait until the killed processes are gone.
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    while group_alive(proc.pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if group_alive(proc.pid):
        log(f"a process of the stopped file is still there after {KILL_WAIT_SECONDS} s")


def keep_logs(path, logs_dir):
    """Move this file's tests/flow/logs out before the next flow.sh empties it."""
    dest = os.path.join(logs_dir, os.path.basename(path)[:-3])
    os.makedirs(dest, exist_ok=True)
    if os.path.isdir(FLOW_LOGS):
        for name in os.listdir(FLOW_LOGS):
            shutil.move(os.path.join(FLOW_LOGS, name), os.path.join(dest, name))
    return dest


# ── the shard ───────────────────────────────────────────────────────────────

def summary(name, results, restarts, broken):
    icon = {"passed": "✅", "failed": "❌", "timeout": "⏱️", "skipped": "⚠️", "not run": "⛔"}
    lines = [f"### {name}", "",
             "| File | Result | Passed | Failed | Skipped | Seconds |",
             "|---|---|---:|---:|---:|---:|"]
    for r in results:
        failed = (r["failed"] or 0) + (r["errors"] or 0)
        # Without this a file whose tests all passed would show as failed, with
        # no failure in the table.
        reports = (f", sanitizer reports: {r['sanitizer_reports']}"
                   if r["sanitizer_reports"] else "")
        lines.append(f"| `{r['file']}` | {icon.get(r['result'], '')} {r['result']}{reports} | "
                     f"{r['passed'] if r['passed'] is not None else ''} | "
                     f"{failed if r['passed'] is not None else ''} | "
                     f"{r['skipped'] if r['passed'] is not None else ''} | {r['seconds']} |")
    lines.append("")
    if restarts:
        lines.append(f"The servers were restarted {len(restarts)} time(s), after: "
                     + ", ".join(f"`{f}` ({why})" for f, why in restarts) + ".")
        lines.append("")
    if broken:
        lines.append(f"⛔ The shard failed: {broken}.")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", required=True, help="the shard's name, for the summary")
    p.add_argument("--services", action="store_true",
                   help="the files share the job's service containers")
    p.add_argument("--restart-each-file", action="store_true",
                   help="restart the service containers after every file (stop them after the "
                        "last), and fail the file if one of them printed a sanitizer report")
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
    results, restarts, broken = [], [], None
    if services:
        why = services.snapshot()
        if why:
            broken = f"the servers were not ready before the first file: {why}"
    tmp = tempfile.mkdtemp(prefix="shard-")
    for i, path in enumerate(files):
        r = {"file": path, "result": "not run", "exit_code": None, "passed": None,
             "failed": None, "errors": None, "skipped": None, "sanitizer_reports": 0,
             "seconds": 0}
        results.append(r)
        if broken:
            continue
        # To the microsecond: the report of the server stopped after the file
        # before may be less than a second old.
        since = f"{time.time():.6f}"
        log(f"::group::{path}")
        junit = os.path.join(tmp, f"{i}.xml")
        code, r["seconds"] = run_file(path, args.file_timeout, junit, args.name)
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

        if services:
            why = services.check(path)
            if why:
                log(f"{path}: {why}; restarting the servers")
                restarts.append((path, why.split(":")[0]))
            if why or (args.restart_each_file and i < len(files) - 1):
                failed = services.recover()
                if failed:
                    broken = f"the servers did not come back after {path}: {failed}"
            elif args.restart_each_file:
                # No file needs them again, and starting them would load what
                # the last file left.
                failed = services.stop()
                if failed:
                    broken = f"the servers could not be stopped after {path}: {failed}"

        reports = []
        if not services:
            reports = spawned_reports()
        elif args.restart_each_file:
            try:
                reports = services.reports_since(since)
            except Exception as e:  # noqa: BLE001 - unread output is not a clean one
                broken = broken or f"the servers' output could not be read after {path}: {e}"
        if reports:
            r["sanitizer_reports"] = len(reports)
            if r["result"] != "timeout":
                r["result"] = "failed"
            log(f"::group::{path}: sanitizer reports")
            log("\n\n".join(reports))
            log("::endgroup::")
            log(f"::error title={path}::{path}: a server printed {len(reports)} sanitizer "
                f"report(s) in {args.name}: {reports[0].splitlines()[-1]}")

        if r["result"] in ("failed", "timeout"):
            dest = keep_logs(path, args.logs)
            if services:
                try:
                    services.logs_since(since, dest)
                except Exception as e:  # noqa: BLE001 - the logs are extra; the result is not
                    log(f"{path}: the servers' logs could not be saved: {e}")
            if code:  # a timeout was annotated when it happened, a report just above
                log(f"::error title={path}::{path} failed (exit {code}) in {args.name}")

    if broken:
        log(f"::error title={args.name}::{broken}")
    out = {"name": args.name, "files": results,
           "restarts": [{"after": f, "why": w} for f, w in restarts], "broken": broken}
    with open(args.results, "w") as f:
        json.dump(out, f, indent=1)
    table = summary(args.name, results, restarts, broken)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(table)
    else:
        log(table)
    bad = [r["file"] for r in results if r["result"] in ("failed", "timeout", "not run")]
    log(f"{len(files) - len(bad)} of {len(files)} files passed or skipped"
        + (f"; not passed: {' '.join(bad)}" if bad else ""))
    # `broken` fails the shard even when every file passed: after the last
    # file there is none left to mark "not run", and the servers still broke.
    sys.exit(1 if bad or broken else 0)


if __name__ == "__main__":
    main()
