"""The flow-test shards CI runs: how tests/flow/test_matrix_split.py packs the
flow test files into shards, and how tests/flow/run_shard.py reads a file's
results.

What matters most is that a shard never loses a file: a file no shard holds is
a test that silently stops running, in the merge queue as well.
"""

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "tests" / "flow" / "test_matrix_split.py"
WORKFLOWS = ROOT / ".github" / "workflows"
RUN_SHARD = ROOT / "tests" / "flow" / "run_shard.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = load(SPLIT, "flow_matrix_split")
shard_runner = load(RUN_SHARD, "flow_run_shard")


def outputs(*args):
    """The script's `name=value` lines, as $GITHUB_OUTPUT would get them."""
    out = subprocess.run(
        [sys.executable, str(SPLIT), *args], check=True, capture_output=True, text=True
    ).stdout
    return {k: json.loads(v) for k, v in (line.split("=", 1) for line in out.splitlines())}


def files_of(shards):
    return [f for s in shards for f in s["files"]]


def test_every_file_lands_in_exactly_one_shard():
    files = [f"tests/flow/test_{i}.py" for i in range(40)]
    seconds = {f: (i * 7) % 50 for i, f in enumerate(files)}
    shards = split.pack(files, seconds, 60)
    assert sorted(files_of(shards)) == sorted(files)
    assert len(files_of(shards)) == len(set(files_of(shards)))


def test_the_shard_count_follows_the_seconds():
    files = [f"tests/flow/test_{i}.py" for i in range(10)]
    seconds = dict.fromkeys(files, 100)  # 1,000 s in all
    assert len(split.pack(files, seconds, 300)) == 4
    assert len(split.pack(files, seconds, 1000)) == 1
    # Never more shards than files.
    assert len(split.pack(files, seconds, 1)) == 10


def test_shards_are_numbered_and_balanced():
    files = [f"tests/flow/test_{i}.py" for i in range(9)]
    seconds = dict(zip(files, [90, 80, 70, 60, 50, 40, 30, 20, 10], strict=True))  # 450 s
    shards = split.pack(files, seconds, 150)
    assert [s["index"] for s in shards] == [1, 2, 3]
    assert {s["count"] for s in shards} == {3}
    assert all(s["files"] == sorted(s["files"]) for s in shards)
    # Longest first into the emptiest shard: within a fifth of the ideal 150.
    assert max(s["seconds"] for s in shards) <= 1.2 * 150


def test_a_file_the_table_lacks_counts_as_the_median():
    known = {"tests/flow/test_a.py": 10, "tests/flow/test_b.py": 20, "tests/flow/test_c.py": 300}
    shards = split.pack([*known, "tests/flow/test_new.py"], known, 10_000)
    assert shards[0]["seconds"] == 10 + 20 + 300 + 20


def test_a_file_under_a_second_still_counts():
    files = [f"tests/flow/test_{i}.py" for i in range(600)]
    shards = split.pack(files, dict.fromkeys(files, 0), 300)
    assert len(shards) == 2


def test_no_files_no_shards():
    assert split.pack([], {}, 300) == []


def test_the_output_shards_every_bucket_of_every_flavour():
    out = outputs()
    services, spawn = out["services_files"], out["spawn_files"]
    assert set(out["shards"]) == set(split.FLAVOURS)
    for flavour, buckets in out["shards"].items():
        assert sorted(files_of(buckets["services"])) == sorted(services), flavour
        assert sorted(files_of(buckets["spawn"])) == sorted(spawn), flavour
        assert sorted(files_of(buckets["all"])) == sorted(services + spawn), flavour
    # rust-push.yml's per-file matrix still reads test_files.
    assert out["test_files"] == services + spawn


def test_a_selection_shards_only_the_selected_files(tmp_path):
    every = outputs()["test_files"]
    picked = sorted(every[::17])
    selected = tmp_path / "selected.txt"
    selected.write_text("\n".join(picked) + "\n")
    out = outputs("--only", str(selected))
    for buckets in out["shards"].values():
        assert sorted(files_of(buckets["all"])) == picked


def test_an_empty_selection_leaves_every_bucket_empty(tmp_path):
    selected = tmp_path / "selected.txt"
    selected.write_text("")
    out = outputs("--only", str(selected))
    for buckets in out["shards"].values():
        assert buckets == {"services": [], "spawn": [], "all": []}


def test_smaller_shards_make_more_of_them():
    big = outputs("--shard-seconds", "600")["shards"]["release"]["all"]
    small = outputs("--shard-seconds", "60")["shards"]["release"]["all"]
    assert len(small) > len(big) >= 1


def test_the_duration_table_knows_the_flavours():
    table = json.loads((ROOT / "tests" / "flow" / "durations.json").read_text())
    for flavour in split.FLAVOURS:
        assert table[flavour], flavour
        assert all(isinstance(s, (int, float)) and s >= 0 for s in table[flavour].values())


def test_the_runner_reads_pytests_counts(tmp_path):
    junit = tmp_path / "f.xml"
    junit.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites>'
        '<testsuite name="pytest" errors="1" failures="2" skipped="3" tests="10"/>'
        "</testsuites>"
    )
    assert shard_runner.counts(junit) == (4, 2, 1, 3)
    assert shard_runner.counts(tmp_path / "missing.xml") is None


# ── the runner: timeouts, recovery, the exit status ─────────────────────────


def fake_flow_sh(root, body):
    """A ./flow.sh in `root` that runs `body` as Python, as flow.sh execs pytest."""
    (root / "fake_pytest.py").write_text(body)
    flow = root / "flow.sh"
    flow.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root / "fake_pytest.py"}"\n')
    flow.chmod(0o755)


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_timed_out_file_runs_its_exit_hooks_and_leaves_nothing_running(
    tmp_path, monkeypatch, capsys
):
    # The exit hook stands for tests/infra/docker.py's, which stops the containers
    # a spawned Env() made: SIGTERM would skip it. The child stands for a server
    # pytest started that outlives it: it ignores SIGINT, so only the kill after
    # the grace period ends it.
    marker, child_pid = tmp_path / "exit-hook-ran", tmp_path / "child.pid"
    fake_flow_sh(
        tmp_path,
        f"""
import atexit, subprocess, sys, time
subprocess.Popen([sys.executable, "-c", '''
import os, signal, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
open({str(child_pid)!r}, "w").write(str(os.getpid()))
time.sleep(300)
'''])
atexit.register(lambda: open({str(marker)!r}, "w").write("ran"))
time.sleep(300)
""",
    )
    monkeypatch.setattr(shard_runner, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(shard_runner, "STOP_GRACE_SECONDS", 3)
    code, seconds = shard_runner.run_file(
        "tests/flow/test_x.py", 2, str(tmp_path / "j.xml"), "shard 1/1"
    )
    assert code is None  # timed out
    assert marker.read_text() == "ran"
    assert gone(int(child_pid.read_text()))  # already, when run_file returns
    assert seconds < 30
    # Annotated when it timed out, before the stopping, which can take minutes.
    out = capsys.readouterr().out
    assert "::error title=tests/flow/test_x.py::tests/flow/test_x.py timed out after 2 s" in out


@pytest.mark.parametrize("reaped", [True, False], ids=["reaped", "not reaped"])
def test_a_file_that_ends_as_its_timeout_fires_is_stopped_without_an_error(reaped):
    # The file ends between the wait's timeout and the first signal. Reaped, its
    # group is gone (ESRCH); exited but not yet reaped, macOS refuses to signal
    # it (EPERM), where Linux takes the signal and drops it.
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    if reaped:
        proc.wait()
    else:
        while not subprocess.run(
            ["ps", "-o", "stat=", "-p", str(proc.pid)], capture_output=True, text=True
        ).stdout.startswith("Z"):
            time.sleep(0.05)
    start = time.monotonic()
    shard_runner.stop_group(proc, 30)
    assert proc.returncode == 0
    assert time.monotonic() - start < 10  # nothing waited for the grace period


def test_every_job_container_that_runs_the_shards_reaps_exited_processes():
    # A job container's first process is `tail -f /dev/null`, which reaps
    # nothing: what a stopped file leaves would stay in its process group as
    # exited processes, and stop_group() would wait out its grace for them.
    # --init makes docker-init that first process.
    jobs = [
        (path.name, name, job.get("container"))
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for name, job in (yaml.safe_load(path.read_text()).get("jobs") or {}).items()
        if any("run_shard.py" in (step.get("run") or "") for step in job.get("steps") or [])
    ]
    assert jobs, "no job runs run_shard.py: the search is wrong"
    for workflow, name, container in jobs:
        options = container.get("options", "") if isinstance(container, dict) else ""
        assert "--init" in options.split(), f"{workflow}, job {name}: its container has no --init"


class FakeServices(shard_runner.Services):
    """Services whose servers are scripted: `script` maps a call ("health",
    "changes", "restart") to the answers it gives in turn, the last one repeated;
    an exception instance is raised."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def answer(self, name, default):
        self.calls.append(name)
        answers = self.script.get(name)
        if not answers:
            return default
        a = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(a, BaseException):
            raise a
        return a

    def snapshot(self):
        return self.answer("snapshot", None)

    def health(self):
        return self.answer("health", None)

    def changes(self):
        return self.answer("changes", {})

    def restart(self):
        return self.answer("restart", None)

    def stop(self):
        return self.answer("stop", None)

    def reports_since(self, since):
        return self.answer("reports", [])

    def logs_since(self, since, directory):
        pass


def run_main(
    tmp_path,
    monkeypatch,
    services,
    files=("tests/flow/a.py", "tests/flow/b.py"),
    options=("--services",),
    body="pass\n",
):
    """run_shard.main() on `files` with a flow.sh that runs `body`, by default
    one that passes, and `services`; (exit status, results JSON)."""
    fake_flow_sh(tmp_path, body)
    monkeypatch.setattr(shard_runner, "REPO_ROOT", str(tmp_path))
    # A failed file's logs are moved out of here: never the checkout's own.
    (tmp_path / "flow-logs").mkdir()
    monkeypatch.setattr(shard_runner, "FLOW_LOGS", str(tmp_path / "flow-logs"))
    monkeypatch.setattr(shard_runner, "Services", lambda args: services)
    monkeypatch.setenv("SHARD_FILES", json.dumps(list(files)))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    results = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_shard.py",
            "--name",
            "shard",
            *options,
            "--results",
            str(results),
            "--logs",
            str(tmp_path / "logs"),
        ],
    )
    with pytest.raises(SystemExit) as exit_:
        shard_runner.main()
    return exit_.value.code, json.loads(results.read_text())


def test_a_settings_read_that_fails_restarts_the_servers_and_the_shard_goes_on(
    tmp_path, monkeypatch
):
    # After the first file the settings can't be read (as when a file takes the
    # default user's rights); after the restart they can.
    services = FakeServices({"changes": [PermissionError("NOPERM"), {}]})
    code, out = run_main(tmp_path, monkeypatch, services)
    assert code == 0
    assert [f["result"] for f in out["files"]] == ["passed", "passed"]
    assert out["restarts"] == [
        {"after": "tests/flow/a.py", "why": "the settings could not be read"}
    ]
    assert out["broken"] is None


def test_a_restart_that_raises_marks_the_rest_not_run_and_still_reports(tmp_path, monkeypatch):
    services = FakeServices(
        {
            "health": ["the server does not answer"],
            "restart": [subprocess.CalledProcessError(1, "docker restart")],
        }
    )
    code, out = run_main(tmp_path, monkeypatch, services)
    assert code == 1
    assert [f["result"] for f in out["files"]] == ["passed", "not run"]
    assert "CalledProcessError" in out["broken"]


def test_servers_not_ready_before_the_first_file_mark_every_file_not_run(
    tmp_path, monkeypatch, capsys
):
    services = FakeServices({"snapshot": ["the replica is not linked (role slave, link down)"]})
    code, out = run_main(tmp_path, monkeypatch, services)
    assert code == 1
    assert [f["result"] for f in out["files"]] == ["not run", "not run"]
    assert out["broken"].startswith("the servers were not ready before the first file")
    # The job summary says why, not only the results JSON and the annotation.
    assert f"⛔ The shard failed: {out['broken']}." in capsys.readouterr().out


def test_servers_that_break_after_the_last_file_fail_the_shard(tmp_path, monkeypatch, capsys):
    # Every file passed, and there is no file left to mark "not run".
    services = FakeServices(
        {"health": ["the server does not answer"], "restart": ["the server does not answer"]}
    )
    code, out = run_main(tmp_path, monkeypatch, services, files=("tests/flow/a.py",))
    assert [f["result"] for f in out["files"]] == ["passed"]
    assert out["broken"]
    assert code == 1
    assert f"⛔ The shard failed: {out['broken']}." in capsys.readouterr().out


class FakeClient:
    def __init__(self, udf):
        self.udf, self.commands = list(udf), []

    def config_get(self, pattern):
        return {"maxmemory": "0"}

    def execute_command(self, *args):
        self.commands.append(args)
        if args[:2] == ("GRAPH.CONFIG", "GET"):
            return [["CACHE_SIZE", 25]]
        if args == ("ACL", "LIST"):
            return ["user default on nopass ~* &* +@all"]
        if args == ("GRAPH.UDF", "LIST"):
            return [["library_name", name, "functions", []] for name in self.udf]
        if args == ("GRAPH.UDF", "FLUSH"):
            self.udf = []
            return "OK"
        raise AssertionError(args)


def udf_services(master, replica):
    import types

    services = shard_runner.Services.__new__(shard_runner.Services)
    services.redis = types.SimpleNamespace(RedisError=Exception)
    services.master, services.replica = ("falkordb", 6379), ("replica", 6379)
    services.client = lambda addr: master if addr == services.master else replica
    return services


def test_a_udf_library_left_on_the_server_is_flushed():
    master, replica = FakeClient([]), FakeClient([])
    services = udf_services(master, replica)
    services.baseline = {
        "master": services.settings(services.master),
        "replica": services.settings(services.replica),
    }
    # GRAPH.UDF is a write command, LIST included: the read-only replica is not asked.
    assert ("GRAPH.UDF", "LIST") not in replica.commands
    master.udf = ["Lib"]  # as a file stopped after loading one leaves it
    changes = services.changes()
    assert changes == {"master": {"udf": {"libraries": (["Lib"], [])}}}
    assert services.set_back(changes)
    assert ("GRAPH.UDF", "FLUSH") in master.commands
    assert services.changes() == {}


def test_a_udf_library_the_snapshot_had_is_not_flushed():
    master = FakeClient(["Kept"])
    services = udf_services(master, FakeClient([]))
    services.baseline = {
        "master": services.settings(services.master),
        "replica": services.settings(services.replica),
    }
    master.udf = []
    assert not services.set_back(services.changes())  # so the servers restart instead
    assert ("GRAPH.UDF", "FLUSH") not in master.commands


LEAK = """==1==ERROR: LeakSanitizer: detected memory leaks

Direct leak of 7200 byte(s) in 30 object(s) allocated from:
    #0 0x55e9b3273a98 in malloc (/usr/local/bin/valkey-server+0x261a98)

SUMMARY: AddressSanitizer: 7200 byte(s) leaked in 30 allocation(s)."""

USE_AFTER_FREE = """==1==ERROR: AddressSanitizer: heap-use-after-free on address 0x602000000010
READ of size 8 at 0x602000000010 thread T0
SUMMARY: AddressSanitizer: heap-use-after-free graph.rs:1 in graph_free"""

# What a server without a leak prints as it stops.
NO_LEAK = """-----------------------------------------------------
Suppressions used:
  count      bytes template
      4        106 createEmbeddedStringObject
-----------------------------------------------------
"""


def test_the_runner_finds_each_sanitizer_report():
    assert shard_runner.sanitizer_reports(NO_LEAK) == []
    output = f"\n====\n{USE_AFTER_FREE}\n{NO_LEAK}\n====\n{LEAK}\n{NO_LEAK}"
    assert shard_runner.sanitizer_reports(output) == [USE_AFTER_FREE, LEAK]


def test_a_leak_check_that_could_not_run_is_a_report():
    output = "==1==LeakSanitizer has encountered a fatal error.\n==1==HINT: ptrace\n"
    assert len(shard_runner.sanitizer_reports(output)) == 1


def test_a_sanitizer_report_fails_the_file_whose_servers_printed_it(tmp_path, monkeypatch, capsys):
    # The tests of both files pass. The report is the last file's, whose
    # servers are stopped only to have it printed.
    services = FakeServices({"reports": [[], [LEAK]]})
    options = ("--services", "--restart-each-file")
    code, out = run_main(tmp_path, monkeypatch, services, options=options)
    assert code == 1
    assert [f["result"] for f in out["files"]] == ["passed", "failed"]
    assert [f["sanitizer_reports"] for f in out["files"]] == [0, 1]
    # Each time the servers are stopped first, then read; after the last file
    # they are not started again.
    order = [call for call in services.calls if call in ("restart", "stop", "reports")]
    assert order == ["restart", "reports", "stop", "reports"]
    printed = capsys.readouterr().out
    assert LEAK in printed
    assert "::error title=tests/flow/b.py::" in printed
    assert "| `tests/flow/b.py` | ❌ failed, sanitizer reports: 1 |" in printed


def test_servers_that_cannot_be_stopped_after_the_last_file_fail_the_shard(tmp_path, monkeypatch):
    services = FakeServices({"stop": ["no container has the network alias replica"]})
    options = ("--services", "--restart-each-file")
    code, out = run_main(tmp_path, monkeypatch, services, options=options)
    assert code == 1
    assert "could not be stopped after tests/flow/b.py" in out["broken"]


def test_a_server_whose_container_is_not_found_is_not_read_as_clean(monkeypatch):
    # `docker inspect` fails for the replica's container, or it is gone.
    networks = {"0123": '{"net": {"Aliases": ["falkordb"]}}', "4567": ""}

    def docker(command, **kwargs):
        out = "\n".join(networks) if command[1] == "ps" else networks[command[-1]]
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")

    monkeypatch.setattr(shard_runner.subprocess, "run", docker)
    services = shard_runner.Services.__new__(shard_runner.Services)
    services.aliases = ("falkordb", "replica")
    with pytest.raises(RuntimeError, match="network alias replica"):
        services.reports_since("0")
    assert "network alias replica" in services.stop()


def test_servers_whose_output_cannot_be_read_fail_the_shard(tmp_path, monkeypatch):
    services = FakeServices({"reports": [subprocess.CalledProcessError(1, "docker logs")]})
    options = ("--services", "--restart-each-file")
    code, out = run_main(tmp_path, monkeypatch, services, options=options)
    assert code == 1
    assert "output could not be read" in out["broken"]


def test_a_sanitizer_report_of_a_spawned_server_fails_the_file(tmp_path, monkeypatch):
    # tests/infra/docker.py saves the output of each server a file spawned.
    saved = tmp_path / "flow-logs" / "spawned-0123456789ab.log"
    body = f"open({str(saved)!r}, 'w').write({LEAK!r})\n"
    code, out = run_main(
        tmp_path, monkeypatch, None, files=("tests/flow/a.py",), options=(), body=body
    )
    assert code == 1
    assert [(f["result"], f["sanitizer_reports"]) for f in out["files"]] == [("failed", 1)]
    assert (tmp_path / "logs" / "a" / "spawned-0123456789ab.log").exists()
