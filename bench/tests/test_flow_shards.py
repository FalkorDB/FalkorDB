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
CLASS_LCOV = ROOT / "tests" / "flow" / "class_lcov.py"
AURYN_RUNNER = ROOT / "tests" / "flow" / "auryn_runner.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = load(SPLIT, "flow_matrix_split")
shard_runner = load(RUN_SHARD, "flow_run_shard")
class_lcov = load(CLASS_LCOV, "flow_class_lcov")
auryn_runner = load(AURYN_RUNNER, "flow_auryn_runner")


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


def a_file_with_classes(count=3):
    """A flow test file pytest collects at least `count` classes or functions from,
    and their names in the file's order."""
    for path in outputs()["test_files"]:
        units = split.collected_units(path)
        if len(units) >= count:
            return path, sorted(units, key=lambda name: units[name][0])
    pytest.fail(f"no flow test file has {count} test classes")


def selection(tmp_path, *lines):
    selected = tmp_path / "selected.txt"
    selected.write_text("".join(line + "\n" for line in lines))
    return outputs("--only", str(selected))


def test_a_selection_of_classes_runs_those_classes_in_the_files_order(tmp_path):
    # Two classes the file has in the opposite of their names' order: sorting
    # by name would swap them.
    for path in outputs()["test_files"]:
        units = split.collected_units(path)
        order = sorted(units, key=lambda name: units[name][0])
        pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1 :] if a > b]
        if len(units) >= 3 and pairs:
            first, last = pairs[0]
            break
    else:
        pytest.fail("no flow test file has its classes out of name order")
    # Auryn's order is not the file's, and a test's id names its class.
    out = selection(tmp_path, f"{path}::{last}", f"{path}::{first}::test01[case]")
    assert out["test_files"] == [f"{path}::{first}", f"{path}::{last}"]
    for buckets in out["shards"].values():
        assert files_of(buckets["all"]) == [f"{path}::{first}", f"{path}::{last}"]


def test_a_class_the_file_does_not_define_runs_the_whole_file(tmp_path):
    path, units = a_file_with_classes()
    out = selection(tmp_path, f"{path}::{units[0]}", f"{path}::testNoSuchClass")
    assert out["test_files"] == [path]


def test_every_class_of_a_file_runs_the_whole_file(tmp_path):
    path, units = a_file_with_classes()
    out = selection(tmp_path, *(f"{path}::{unit}" for unit in units))
    assert out["test_files"] == [path]


def test_a_file_named_whole_runs_whole_with_its_classes_named_too(tmp_path):
    path, units = a_file_with_classes()
    assert selection(tmp_path, f"{path}::{units[0]}", path)["test_files"] == [path]


def test_a_class_costs_its_share_of_its_files_seconds():
    path, units = a_file_with_classes()
    tests = {name: split.collected_units(path)[name][1] for name in units}
    seconds = {path: 1000}
    for name in units:
        [shard] = split.pack([f"{path}::{name}"], seconds, 10_000)
        assert shard["seconds"] == max(round(1000 * tests[name] / sum(tests.values())), 1)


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

    def logs_since(self, since, directory):
        pass


def run_main(tmp_path, monkeypatch, services, files=("tests/flow/a.py", "tests/flow/b.py")):
    """run_shard.main() on `files` with a flow.sh that passes and `services`;
    (exit status, results JSON)."""
    fake_flow_sh(tmp_path, "pass\n")
    monkeypatch.setattr(shard_runner, "REPO_ROOT", str(tmp_path))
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
            "--services",
            "--results",
            str(results),
            "--logs",
            str(tmp_path / "logs"),
        ],
    )
    with pytest.raises(SystemExit) as exit_:
        shard_runner.main()
    return exit_.value.code, json.loads(results.read_text())


def test_the_classes_of_one_file_run_as_one_flow_sh_run(tmp_path, monkeypatch):
    # The fake flow.sh records what it was asked to run, as flow.sh reads it:
    # TEST for a whole file, else the node ids in TESTS_FILE.
    seen = tmp_path / "seen.jsonl"
    fake_flow_sh(
        tmp_path,
        f"""
import json, os
tests = open(os.environ["TESTS_FILE"]).read().split() if "TESTS_FILE" in os.environ else None
with open({str(seen)!r}, "a") as f:
    f.write(json.dumps([os.environ.get("TEST"), tests]) + "\\n")
""",
    )
    monkeypatch.setattr(shard_runner, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(shard_runner, "Services", lambda args: None)
    monkeypatch.setenv(
        "SHARD_FILES",
        json.dumps(
            [
                "tests/flow/a.py::testA1",
                "tests/flow/b.py",
                "tests/flow/a.py::testA2",
                "tests/flow/c.py::testC",
                "tests/flow/c.py",
            ]
        ),
    )
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    results = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_shard.py",
            "--name",
            "shard",
            "--results",
            str(results),
            "--logs",
            str(tmp_path / "logs"),
        ],
    )
    with pytest.raises(SystemExit) as exit_:
        shard_runner.main()
    assert exit_.value.code == 0
    runs = [json.loads(line) for line in seen.read_text().splitlines()]
    assert runs == [
        [None, ["tests/flow/a.py::testA1", "tests/flow/a.py::testA2"]],
        ["tests/flow/b.py", None],
        ["tests/flow/c.py", None],  # named whole too: it runs whole
    ]
    files = json.loads(results.read_text())["files"]
    assert [(f["file"], f["classes"]) for f in files] == [
        ("tests/flow/a.py", ["testA1", "testA2"]),
        ("tests/flow/b.py", None),
        ("tests/flow/c.py", None),
    ]


def test_a_class_without_coverage_is_listed_without_a_report_so_pull_requests_run_it(
    tmp_path, monkeypatch
):
    # Folders as tests/infra/class_coverage.py leaves them: profiles named by
    # the order they were filed, and the class's id. testB shut its server down
    # and wrote no profile.
    per_class = tmp_path / "per-class"
    for folder, profile in (
        ("a--testA", "3-x.profraw"),
        ("a--testB", None),
        ("b--testC", "1-y.profraw"),
    ):
        (per_class / folder).mkdir(parents=True)
        (per_class / folder / "id").write_text(folder.replace("--", ".py::") + "\n")
        if profile:
            (per_class / folder / profile).write_bytes(b"")
    # Stand-ins for llvm-profdata (writes its -o file) and llvm-cov (one record).
    profdata, cov = tmp_path / "profdata", tmp_path / "cov"
    profdata.write_text('#!/bin/sh\nfor a; do last="$a"; done; : > "$last"\n')
    cov.write_text(f"#!/bin/sh\nprintf 'SF:{class_lcov.ROOT}/graph/src/x.rs\\nend_of_record\\n'\n")
    profdata.chmod(0o755)
    cov.chmod(0o755)
    monkeypatch.setattr(class_lcov, "PROFDATA", str(profdata))
    monkeypatch.setattr(class_lcov, "COV", str(cov))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["class_lcov.py", str(per_class), "module.so", str(out)])
    class_lcov.main()
    # The covered classes in the order they ran, then the uncovered one, which
    # has no report: tests/flow/auryn_runner.py fails it, and Auryn records it
    # as failed, which pull requests run.
    assert (out / "ids.txt").read_text().split() == ["b.py::testC", "a.py::testA", "a.py::testB"]
    assert sorted(p.name for p in out.glob("*.info")) == ["a--testA.info", "b--testC.info"]
    assert (out / "a--testA.info").read_text() == "SF:graph/src/x.rs\nend_of_record\n"


def test_auryn_records_a_class_or_a_file_without_coverage_as_failed(tmp_path, monkeypatch, capsys):
    # What main's coverage job leaves for a.py: its classes' ids, and a report for
    # testA only (testB wrote no counters). b.py's job failed: nothing at all.
    lcov = tmp_path / "lcov"
    (lcov / "a").mkdir(parents=True)
    (lcov / "a" / "ids.txt").write_text("tests/flow/a.py::testA\ntests/flow/a.py::testB\n")
    (lcov / "a" / "tests_flow_a.py--testA.info").write_text("SF:graph/src/x.rs\nend_of_record\n")
    monkeypatch.setenv("FLOW_LCOV_DIR", str(lcov))
    monkeypatch.setattr(auryn_runner, "flow_files", lambda: ["tests/flow/a.py", "tests/flow/b.py"])
    auryn_runner.list_tests()
    assert capsys.readouterr().out.split() == [
        "tests/flow/a.py::testA",
        "tests/flow/a.py::testB",
        "tests/flow/b.py",  # no class ids: listed whole
    ]
    out = tmp_path / "out.info"
    auryn_runner.run("tests/flow/a.py::testA", str(out))
    assert out.read_text() == "SF:graph/src/x.rs\nend_of_record\n"
    # No report: the run fails, Auryn records the test as failed, and pull
    # requests run it.
    for test_id in ("tests/flow/a.py::testB", "tests/flow/b.py"):
        with pytest.raises(SystemExit) as exit_:
            auryn_runner.run(test_id, str(out))
        assert exit_.value.code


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
