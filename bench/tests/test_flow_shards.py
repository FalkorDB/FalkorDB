"""The flow-test shards CI runs: how tests/flow/test_matrix_split.py packs the
flow test files into shards, and how tests/flow/run_shard.py reads a file's
results.

What matters most is that a shard never loses a file: a file no shard holds is
a test that silently stops running, in the merge queue as well.
"""

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "tests" / "flow" / "test_matrix_split.py"
WORKFLOWS = ROOT / ".github" / "workflows"
RUN_SHARD = ROOT / "tests" / "flow" / "run_shard.py"
PER_TEST_LCOV = ROOT / "tests" / "flow" / "per_test_lcov.py"
AURYN_RUNNER = ROOT / "tests" / "flow" / "auryn_runner.py"
PER_TEST_COVERAGE = ROOT / "tests" / "infra" / "per_test_coverage.py"
FLOW_CONFTEST = ROOT / "tests" / "flow" / "conftest.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = load(SPLIT, "flow_matrix_split")
shard_runner = load(RUN_SHARD, "flow_run_shard")
per_test_lcov = load(PER_TEST_LCOV, "flow_per_test_lcov")
auryn_runner = load(AURYN_RUNNER, "flow_auryn_runner")
coverage = load(PER_TEST_COVERAGE, "flow_per_test_coverage")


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


def run_step(job, step_id, env, directory):
    """Run a step of _ci-pipeline.yml as its shell script, and return its outputs."""
    workflow = yaml.safe_load((WORKFLOWS / "_ci-pipeline.yml").read_text())
    [step] = [s for s in workflow["jobs"][job]["steps"] if s.get("id") == step_id]
    directory.mkdir()
    output = directory / "output"
    runner = {"RUNNER_TEMP": directory, "GITHUB_OUTPUT": output,
              "GITHUB_STEP_SUMMARY": directory / "summary"}
    subprocess.run(
        ["bash", "-c", step["run"]], cwd=ROOT, check=True, capture_output=True,
        env={**os.environ, **{name: str(value) for name, value in {**runner, **env}.items()}},
    )
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


def test_a_selection_of_most_tests_reaches_the_split(tmp_path):
    # All but the last test of each class, so that few collapse into whole files.
    ids = [f"{path}::{cls}::{test}" for path in split.flow_files()
           for cls, (_, tests) in split.collected_units(path).items() for test in tests[:-1]]
    # Linux refuses to start a process with an environment variable this long.
    limit = 128 * 1024
    assert len(json.dumps(ids)) > limit
    picked = tmp_path / "picked.txt"
    picked.write_text("\n".join(ids) + "\n")
    # The step also asks git for the test files the pull request edits: none here.
    git = tmp_path / "bin" / "git"
    git.parent.mkdir()
    git.write_text("#!/bin/sh\n")
    git.chmod(0o755)

    pick = run_step("select-tests", "pick", {
        "ALL": "false", "TESTS_FILE": picked, "PATH": f"{git.parent}:{os.environ['PATH']}",
    }, tmp_path / "pick")
    assert pick["scope"] == "selected"
    # Room to grow: the variable holds the list's name and value.
    assert len(pick["tests"]) < limit / 2

    matrix = run_step("flow-test-matrix", "set-matrix", {
        "SELECT": "true", "SCOPE": pick["scope"], "SELECTED": pick["tests"], "SHARD_SECONDS": "300",
    }, tmp_path / "matrix")
    assert matrix["scope"] == "selected"
    assert json.loads(matrix["shards"]) == outputs("--only", str(picked))["shards"]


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
    # Auryn's order is not the file's.
    out = selection(tmp_path, f"{path}::{last}", f"{path}::{first}")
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
    tests = {name: split.count_tests(split.collected_units(path)[name][1]) for name in units}
    seconds = {path: 1000}
    for name in units:
        [shard] = split.pack([f"{path}::{name}"], seconds, 10_000)
        assert shard["seconds"] == max(round(1000 * tests[name] / sum(tests.values())), 1)


def a_class_with_tests(count=4):
    """A flow test file, a class of it with at least `count` test functions of its
    own, and their names in the class's order."""
    for path in outputs()["test_files"]:
        for name, (_, tests) in split.collected_units(path).items():
            if len(tests) >= count and len(split.collected_units(path)) >= 2:
                return path, name, list(tests)
    pytest.fail(f"no flow test file has a class with {count} tests and another class")


def test_picked_tests_run_alone_in_their_classs_order():
    path, cls, tests = a_class_with_tests()
    # Slow tests, so running two alone costs less than the class whole. Auryn's
    # order is not the class's; a parametrized case names its test.
    slow = {path: 100_000}
    out = split.selected([f"{path}::{cls}::{tests[2]}", f"{path}::{cls}::{tests[0]}[case]"], slow)
    picked = [f"{path}::{cls}::{tests[0]}", f"{path}::{cls}::{tests[2]}"]
    assert out[path] == picked
    [shard] = split.pack(list(reversed(picked)), slow, 10**9)
    assert shard["files"] == picked


def test_the_selection_uses_the_release_durations(tmp_path):
    # A class whose two picked tests run alone by tests/flow/durations.json, and
    # whose class would run whole without it (selected() then counts 1 s a file).
    release = split.durations()["release"]
    for path in outputs()["test_files"]:
        units = split.collected_units(path)
        file_tests = sum(split.count_tests(t) for _, t in units.values())
        for cls, (_, tests) in units.items():
            if (len(tests) >= 4 and release.get(path)
                    and split.alone_is_cheaper(tests[:2], tests, release[path], file_tests)
                    and not split.alone_is_cheaper(tests[:2], tests, 1, file_tests)):
                break
        else:
            continue
        break
    else:
        pytest.fail("no class whose picked tests the durations decide")
    lines = [f"{path}::{cls}::{t}" for t in tests[:2]]
    assert selection(tmp_path, *lines)["test_files"] == lines
    # the class whole, which is the file whole when the file has one class
    assert split.selected(lines)[path] == ([path] if len(units) == 1 else [f"{path}::{cls}"])


def test_a_class_runs_whole_when_that_costs_less_than_its_picked_tests_alone():
    path, cls, tests = a_class_with_tests()
    n = len(split.collected_units(path)[cls][1])
    file_tests = sum(split.count_tests(t) for _, t in split.collected_units(path).values())
    lines = [f"{path}::{cls}::{t}" for t in tests[:-1]]  # all but one
    # Fast tests: starting each alone costs more than the class whole.
    fast = {path: file_tests * 0.1}
    assert split.selected(lines, fast)[path] == [f"{path}::{cls}"]
    # Slow tests: running all but one alone still costs more than the class whole
    # when n - 1 > n * t / (t + ALONE_SECONDS) + ...; one slow test alone costs less.
    slow = {path: file_tests * 1000}
    assert split.selected(lines[:1], slow)[path] == [lines[0]]
    assert split.alone_is_cheaper(tests[:1], tests, 1000 * file_tests, file_tests)
    assert not split.alone_is_cheaper(tests[: n - 1], tests, 0.1 * file_tests, file_tests)


def test_a_test_the_class_does_not_define_itself_runs_the_class_whole():
    path, cls, tests = a_class_with_tests()
    slow = {path: 100_000}
    out = split.selected([f"{path}::{cls}::{tests[0]}", f"{path}::{cls}::test_inherited"], slow)
    assert out[path] == [f"{path}::{cls}"]


def test_every_test_of_a_class_runs_the_class_whole_and_every_class_the_file():
    path, cls, tests = a_class_with_tests()
    slow = {path: 100_000}
    assert split.selected([f"{path}::{cls}::{t}" for t in tests], slow)[path] == [f"{path}::{cls}"]
    units = split.collected_units(path)
    lines = [f"{path}::{u}::{t}" for u, (_, own) in units.items() for t in own]
    lines += [f"{path}::{u}" for u, (_, own) in units.items() if not own]
    assert split.selected(lines, slow)[path] == [path]


def test_a_class_named_whole_runs_whole_with_its_tests_named_too():
    path, cls, tests = a_class_with_tests()
    slow = {path: 100_000}
    out = split.selected([f"{path}::{cls}::{tests[0]}", f"{path}::{cls}"], slow)
    assert out[path] == [f"{path}::{cls}"]


def test_a_test_alone_costs_its_share_and_its_start():
    path, cls, tests = a_class_with_tests()
    file_tests = sum(split.count_tests(t) for _, t in split.collected_units(path).values())
    [shard] = split.pack([f"{path}::{cls}::{tests[0]}"], {path: 1000}, 10_000)
    assert shard["seconds"] == round(1000 / file_tests + split.ALONE_SECONDS)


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
                "tests/flow/a.py::testA3::test01",
                "tests/flow/a.py::testA2",
                "tests/flow/a.py::testA3::test02",
                "tests/flow/a.py::testA1::test09",  # its class runs: not alone too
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
        [None, ["tests/flow/a.py::testA3::test01"]],  # each test alone
        [None, ["tests/flow/a.py::testA3::test02"]],
        ["tests/flow/b.py", None],
        ["tests/flow/c.py", None],  # named whole too: it runs whole
    ]
    files = json.loads(results.read_text())["files"]
    assert [(f["file"], f["classes"], f["alone"]) for f in files] == [
        ("tests/flow/a.py", ["testA1", "testA2"], False),
        ("tests/flow/a.py", ["testA3::test01"], True),
        ("tests/flow/a.py", ["testA3::test02"], True),
        ("tests/flow/b.py", None, False),
        ("tests/flow/c.py", None, False),
    ]


def run_alone_and_class(tmp_path, monkeypatch, class_passes, entries=("tests/flow/a.py::testA::test03",),
                        passing_classes=("tests/flow/a.py::testA",), flaky=(), skipped_in_class=(),
                        services=None, options=()):
    """run_shard.main() on `entries`, with a flow.sh that fails every test run
    alone (a test in `flaky` only the first time), passes a whole file, and
    passes a class run if it is one of `passing_classes` and `class_passes`. A
    class run writes JUnit as pytest does: test01, then each picked test of the
    class, skipped if in `skipped_in_class`; `services` and `options` as in
    run_main; (exit status, runs, results)."""
    seen, flow_logs = tmp_path / "seen.jsonl", tmp_path / "flow-logs"
    fake_flow_sh(
        tmp_path,
        f"""
import json, os, re, sys
tests = open(os.environ["TESTS_FILE"]).read().split() if "TESTS_FILE" in os.environ else [os.environ["TEST"]]
before = open({str(seen)!r}).read().count(json.dumps(tests)) if os.path.exists({str(seen)!r}) else 0
with open({str(seen)!r}, "a") as f:
    f.write(json.dumps(tests) + "\\n")
os.makedirs({str(flow_logs)!r}, exist_ok=True)
open(os.path.join({str(flow_logs)!r}, "server.log"), "w").write(f"{{tests}} run {{before}}")
whole = "::" not in tests[0]
ok_class = tests[0].count("::") == 1 and tests[0] in {list(passing_classes)!r} and {class_passes!r}
ok_flaky = tests[0] in {list(flaky)!r} and before > 0
junit = re.search(r"--junitxml=(\\S+)", os.environ.get("PYTEST_ADDOPTS", ""))
if junit and tests[0].count("::") == 1:
    path, cls = tests[0].split("::")
    names = ["test01"] + [e.rsplit("::", 1)[1] for e in {list(entries)!r} if e.startswith(tests[0] + "::")]
    skipped = [n for n in names if f"{{tests[0]}}::{{n}}" in {list(skipped_in_class)!r}]
    failed = [] if ok_class else names[1:]
    cases = "".join(
        f'<testcase classname="{{path[:-3].replace("/", ".")}}.{{cls}}" name="{{n}}">'
        + ("<skipped/>" if n in skipped else "<failure message='x'/>" if n in failed else "")
        + "</testcase>" for n in names)
    open(junit.group(1), "w").write(
        f'<testsuite tests="{{len(names)}}" failures="{{len(failed)}}" skipped="{{len(skipped)}}">'
        + cases + "</testsuite>")
sys.exit(0 if whole or ok_class or ok_flaky else 1)
""",
    )
    monkeypatch.setattr(shard_runner, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(shard_runner, "FLOW_LOGS", str(flow_logs))
    monkeypatch.setattr(shard_runner, "Services", lambda args: services)
    monkeypatch.setenv("SHARD_FILES", json.dumps(list(entries)))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    results = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["run_shard.py", "--name", "shard", *options, "--results",
                                      str(results), "--logs", str(tmp_path / "logs")])
    with pytest.raises(SystemExit) as exit_:
        shard_runner.main()
    runs = [json.loads(line) for line in seen.read_text().splitlines()]
    return exit_.value.code, runs, json.loads(results.read_text())["files"]


def test_a_test_that_fails_alone_and_passes_with_its_class_does_not_fail_the_shard(
    tmp_path, monkeypatch, capsys
):
    code, runs, files = run_alone_and_class(tmp_path, monkeypatch, class_passes=True)
    assert runs == [["tests/flow/a.py::testA::test03"], ["tests/flow/a.py::testA::test03"],
                    ["tests/flow/a.py::testA"]]
    assert [(f["classes"], f["result"], f.get("again")) for f in files] == [
        (["testA::test03"], shard_runner.NEEDS_CLASS, None),
        (["testA::test03"], shard_runner.NEEDS_CLASS, True),
        (["testA"], "passed", None),
    ]
    assert code == 0
    out = capsys.readouterr().out
    assert "::warning title=testA%3A%3Atest03::tests/flow/a.py::testA::test03 fails alone, twice" in out
    assert "::error" not in out
    assert "(testA::test03, alone again)" in out


def test_a_test_that_fails_alone_last_in_a_sanitizer_shard_reruns_on_started_servers(
    tmp_path, monkeypatch
):
    # The servers are stopped after what looks like the last run, so its
    # reports print; the reruns that failure adds start them again first.
    services = FakeServices({})
    code, runs, files = run_alone_and_class(
        tmp_path, monkeypatch, class_passes=True, services=services,
        options=("--services", "--restart-each-file"))
    assert len(runs) == 3
    assert [f["result"] for f in files] == [shard_runner.NEEDS_CLASS] * 2 + ["passed"]
    order = [call for call in services.calls if call in ("restart", "stop", "reports")]
    assert order == ["stop", "reports", "restart"] * 2 + ["stop", "reports"]
    assert code == 0


def test_a_sanitizer_report_of_a_test_alone_fails_it_without_reruns(tmp_path, monkeypatch, capsys):
    # Both runs alone would print it and the class run not: a passing class
    # must not excuse a memory error.
    services = FakeServices({"reports": [[LEAK], [LEAK], []]})
    code, runs, files = run_alone_and_class(
        tmp_path, monkeypatch, class_passes=True, services=services,
        options=("--services", "--restart-each-file"))
    assert runs == [["tests/flow/a.py::testA::test03"]]
    assert [(f["result"], f["sanitizer_reports"]) for f in files] == [("failed", 1)]
    assert code == 1
    out = capsys.readouterr().out
    assert "sanitizer report(s)" in out
    assert "did not run again" not in out


def test_a_sanitizer_report_of_a_tests_second_run_alone_keeps_its_class_from_running(
    tmp_path, monkeypatch
):
    services = FakeServices({"reports": [[], [LEAK]]})
    code, runs, files = run_alone_and_class(
        tmp_path, monkeypatch, class_passes=True, services=services,
        options=("--services", "--restart-each-file"))
    assert runs == [["tests/flow/a.py::testA::test03"]] * 2
    assert [(f["result"], f["sanitizer_reports"]) for f in files] == [("failed", 0), ("failed", 1)]
    assert code == 1


def test_both_runs_alone_of_a_failing_test_keep_their_own_logs(tmp_path, monkeypatch):
    run_alone_and_class(tmp_path, monkeypatch, class_passes=True)
    kept = {d.name: (d / "server.log").read_text() for d in (tmp_path / "logs").iterdir()}
    assert kept == {"a--testA--test03": "['tests/flow/a.py::testA::test03'] run 0",
                    "a--testA--test03--again": "['tests/flow/a.py::testA::test03'] run 1"}


def test_a_failed_runs_log_folder_name_is_bounded_and_its_own(tmp_path, monkeypatch):
    # The first nine classes of test_constraint.py, as one run names them: 276 bytes
    # in all, past the 255 a file system takes.
    classes = ["testConstraintNodes", "testConstraintEdges", "testCompositeUniqueConstraintNulls",
               "testUniqueConstraintBulkWrites", "testConstraintReplication",
               "testConstraintSchemaRegistration", "testUniqueConstraintLookup",
               "testConstraintWriteLock", "testConstraintWriteLockStateChanges"]
    flow_logs, kept = tmp_path / "flow-logs", tmp_path / "kept"
    monkeypatch.setattr(shard_runner, "FLOW_LOGS", str(flow_logs))
    names = []
    for picked in (classes, classes[:-1] + ["testConstraintSettleRace"]):
        flow_logs.mkdir(exist_ok=True)
        (flow_logs / "server.log").write_text(", ".join(picked))
        dest = shard_runner.keep_logs("tests/flow/test_constraint.py", str(kept), ", ".join(picked))
        names.append(os.path.basename(dest))
        assert len(names[-1].encode()) <= shard_runner.LOG_NAME_BYTES
        assert names[-1].startswith("test_constraint--testConstraintNodes, testConstraintEdges")
        assert (kept / names[-1] / "server.log").read_text() == ", ".join(picked)
    assert names[0] != names[1]
    flow_logs.mkdir(exist_ok=True)
    assert os.path.basename(shard_runner.keep_logs("tests/flow/a.py", str(kept), "testA::test03")) \
        == "a--testA--test03"


def test_a_class_that_passes_without_the_test_passing_does_not_clear_it(tmp_path, monkeypatch, capsys):
    # The class passes, but skips the test that failed alone twice: nothing shows it passes.
    code, runs, files = run_alone_and_class(tmp_path, monkeypatch, class_passes=True,
                                            skipped_in_class=("tests/flow/a.py::testA::test03",))
    assert runs == [["tests/flow/a.py::testA::test03"], ["tests/flow/a.py::testA::test03"],
                    ["tests/flow/a.py::testA"]]
    assert [f["result"] for f in files] == ["failed", "failed", "passed"]
    assert code == 1
    out = capsys.readouterr().out
    assert ("test03 failed alone, then failed alone again, and its class passed, "
            "but the test did not pass in it") in out
    assert "::warning" not in out


def test_the_split_script_defines_nothing_pytest_collects_as_a_test():
    # tests/flow/test_matrix_split.py sits among the flow tests: `pytest tests/flow` would
    # collect a module-level function named test* and fail it for its missing fixtures.
    assert [n for n, v in vars(split).items() if n.startswith("test") and callable(v)] == []


def test_a_test_that_fails_alone_once_is_flaky_and_fails_the_shard(tmp_path, monkeypatch, capsys):
    # A change can make a test flaky: a pass with its class must not hide that.
    code, runs, files = run_alone_and_class(tmp_path, monkeypatch, class_passes=True,
                                            flaky=("tests/flow/a.py::testA::test03",))
    assert runs == [["tests/flow/a.py::testA::test03"], ["tests/flow/a.py::testA::test03"]]
    assert [(f["result"], f.get("rerun_of")) for f in files] == [("failed", None), ("passed", 0)]
    assert code == 1
    out = capsys.readouterr().out
    assert "test03 failed alone, then passed alone: it is flaky" in out
    assert "::warning" not in out


def test_each_rerun_follows_its_test_and_the_shard_goes_on(tmp_path, monkeypatch, capsys):
    # Two tests that fail alone, of two classes: testA passes whole, testB does
    # not. Each class runs right after its test, and the file after them.
    code, runs, files = run_alone_and_class(
        tmp_path, monkeypatch, class_passes=True,
        entries=("tests/flow/a.py::testA::test03", "tests/flow/a.py::testB::test05", "tests/flow/b.py"))
    a, b = "tests/flow/a.py::testA::test03", "tests/flow/a.py::testB::test05"
    assert runs == [[a], [a], ["tests/flow/a.py::testA"], [b], [b], ["tests/flow/a.py::testB"],
                    ["tests/flow/b.py"]]
    assert [(f["classes"], f["result"], f.get("rerun_of")) for f in files] == [
        (["testA::test03"], shard_runner.NEEDS_CLASS, None),
        (["testA::test03"], shard_runner.NEEDS_CLASS, 0),
        (["testA"], "passed", 0),
        (["testB::test05"], "failed", None),
        (["testB::test05"], "failed", 3),
        (["testB"], "failed", 3),
        (None, "passed", None),
    ]
    assert code == 1
    out = capsys.readouterr().out
    assert "test05 failed alone, then failed alone again, and its class failed" in out
    assert "::warning title=testA%3A%3Atest03::" in out
    assert "test03 failed alone, then" not in out


def test_a_test_that_fails_alone_and_with_its_class_fails_the_shard(tmp_path, monkeypatch, capsys):
    code, runs, files = run_alone_and_class(tmp_path, monkeypatch, class_passes=False)
    assert runs == [["tests/flow/a.py::testA::test03"], ["tests/flow/a.py::testA::test03"],
                    ["tests/flow/a.py::testA"]]
    assert [f["result"] for f in files] == ["failed", "failed", "failed"]
    assert code == 1
    out = capsys.readouterr().out
    assert "test03 failed alone, then failed alone again, and its class failed" in out
    assert "::warning" not in out


def fake_llvm(tmp_path, monkeypatch, module):
    """Stand-ins for llvm-profdata (writes its -o file, listing its inputs) and
    llvm-cov (one record per input the profile lists)."""
    profdata, cov = tmp_path / "profdata", tmp_path / "cov"
    profdata.write_text(
        '#!/bin/sh\nout=""; ins=""\n'
        'while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift;; merge|-sparse) ;; '
        '*) ins="$ins $(basename "$1")";; esac; shift; done\necho "$ins" > "$out"\n'
    )
    cov.write_text(
        "#!/bin/sh\nfor a; do case \"$a\" in *.profdata) p=\"$a\";; esac; done\n"
        f"for f in $(cat \"$p\"); do printf 'SF:{per_test_lcov.ROOT}/graph/src/%s.rs\\nend_of_record\\n' \"$f\"; done\n"
    )
    profdata.chmod(0o755)
    cov.chmod(0o755)
    monkeypatch.setattr(module, "PROFDATA", str(profdata))
    if hasattr(module, "COV"):
        monkeypatch.setattr(module, "COV", str(cov))


def test_a_tests_report_is_its_own_coverage_and_its_classs_shared_part(tmp_path, monkeypatch):
    # Folders as tests/infra/per_test_coverage.py leaves them: profiles named by
    # the order they were filed, ids, the shared part of each class. testB's
    # test02 is incomplete (it stopped a server that wrote no profile); testC's
    # servers wrote nothing at all.
    per_test = tmp_path / "per-test"
    layout = {
        "a--testA/_shared": ["0.profdata", "5.profdata"],
        "a--testA/test01": ["1.profdata"],
        "a--testA/test02": ["3-falkordb-9-1.profraw"],
        "a--testB/_shared": ["6.profdata"],
        "a--testB/test01": ["7.profdata"],
        "a--testB/test02": ["8.profdata"],
        "c--testC/test01": [],
    }
    for folder, profiles in layout.items():
        (per_test / folder).mkdir(parents=True)
        for profile in profiles:
            (per_test / folder / profile).write_text("")
        unit, _, test = folder.partition("/")
        (per_test / unit / "id").write_text(unit.replace("--", ".py::") + "\n")
        if test != "_shared":
            (per_test / folder / "id").write_text(unit.replace("--", ".py::") + f"::{test}\n")
    (per_test / "a--testB/test02/incomplete").write_text("x stopped and wrote no profile\n")
    fake_llvm(tmp_path, monkeypatch, per_test_lcov)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["per_test_lcov.py", str(per_test), "module.so", str(out)])
    per_test_lcov.main()
    # The covered tests in the order their bodies ran, then those without a
    # report, which tests/flow/auryn_runner.py fails: pull requests run them.
    assert (out / "ids.txt").read_text().split() == [
        "a.py::testA::test01", "a.py::testA::test02", "a.py::testB::test01",
        "a.py::testB::test02", "c.py::testC::test01",
    ]
    assert sorted(p.name for p in out.glob("*.info")) == [
        "a.py--testA--test01.info", "a.py--testA--test02.info", "a.py--testB--test01.info"]
    # A test's report: its own profiles and its class's shared part, nothing of
    # another test's.
    def files_in(name):
        return sorted(line[len("SF:graph/src/"):-len(".rs")]
                      for line in (out / name).read_text().splitlines() if line.startswith("SF:"))
    assert files_in("a.py--testA--test01.info") == ["0.profdata", "1.profdata", "5.profdata"]
    assert files_in("a.py--testA--test02.info") == ["0.profdata", "3-falkordb-9-1.profraw", "5.profdata"]
    assert files_in("a.py--testB--test01.info") == ["6.profdata", "7.profdata"]


class FakeServer:
    """A server as tests/infra/local.py's _LIVE_PROCS holds it; `profile_dir` is
    where its coverage profile goes when it dumps or stops."""

    def __init__(self, name, pid, profile_dir, replica=False):
        self.name, self.pid, self.host, self.port = name, pid, "127.0.0.1", pid
        self.profile_dir, self.replica, self.alive, self.dumps = profile_dir, replica, True, 0
        self.failing_dumps = 0  # how many dumps to come fail, as a dropped connection does

    def poll(self):
        return None if self.alive else 0

    def write_profile(self):
        (self.profile_dir / f"falkordb-{self.pid}-{self.dumps}.profraw").write_text("")
        self.dumps += 1

    def stop(self, writes_profile=True):
        self.alive = False
        if writes_profile:
            self.write_profile()


class ReadOnlyError(Exception):
    """As redis-py raises it for a replica's READONLY: the code is not in the message."""


def fake_client(servers):
    by_port = {s.port: s for s in servers}

    class Client:
        def __init__(self, host, port):
            self.server = by_port[port]

        def execute_command(self, *args):
            assert args == ("GRAPH.DEBUG", "COVERAGE_DUMP")
            if self.server.replica:
                raise ReadOnlyError("You can't write against a read only replica.")
            if not self.server.alive:
                raise ConnectionError("Connection refused")
            if self.server.failing_dumps:
                self.server.failing_dumps -= 1
                raise ConnectionError("Connection reset by peer")
            self.server.write_profile()

        def close(self):
            pass

    return Client


def harness(tmp_path, monkeypatch, servers):
    """per_test_coverage's three hooks, as tests/infra/local.py calls them."""
    profiles = tmp_path / "profraw"
    out = tmp_path / "per-test"
    monkeypatch.setattr(coverage, "PER_TEST_DIR", str(out))
    monkeypatch.setattr(coverage, "_ran", set())
    monkeypatch.setattr(coverage, "_seen", {})
    monkeypatch.setattr(coverage, "_clients", {})
    monkeypatch.setattr(coverage, "_seq", itertools.count())
    monkeypatch.setattr(coverage, "_refused", set())
    monkeypatch.setattr(coverage, "_filed", set())
    monkeypatch.setattr(coverage, "_settled", set())
    fake_llvm(tmp_path, monkeypatch, coverage)
    client = fake_client(servers)
    return out, {
        "before": lambda n: coverage.before_call(n, servers, str(profiles), client),
        "after": lambda n: coverage.after_call(n, servers, str(profiles), client),
        "finish": lambda n: coverage.after_test(n, servers, str(profiles)),
    }


def merged(folder):
    """The raw profiles each .profdata in `folder` merged, by the fake llvm-profdata."""
    return sorted(name for p in folder.glob("*.profdata") for name in p.read_text().split())


def test_each_tests_body_is_filed_apart_from_what_its_class_runs_around_it(tmp_path, monkeypatch):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary = FakeServer("primary", 11, profiles)
    replica = FakeServer("replica", 12, profiles, replica=True)
    servers = [primary, replica]
    out, hook = harness(tmp_path, monkeypatch, servers)
    t1, t2 = "tests/flow/test_x.py::testX::test01[a]", "tests/flow/test_x.py::testX::test02"
    primary.write_profile()  # start-up and class set-up, before any dump: falkordb-11-0
    hook["before"](t1)  # dumps falkordb-11-1; the replica refuses, which is fine
    hook["after"](t1)  # falkordb-11-2: test01's body
    hook["finish"](t1)
    hook["before"](t2)  # falkordb-11-3: test01's tear-down, test02's set-up
    hook["after"](t2)  # falkordb-11-4
    primary.stop()  # class tear-down: falkordb-11-5
    replica.stop()  # its whole run, written when it stops: falkordb-12-0
    hook["finish"](t2)
    unit = out / "tests_flow_test_x.py--testX"
    assert (unit / "id").read_text() == "tests/flow/test_x.py::testX\n"
    assert (unit / "test01" / "id").read_text() == "tests/flow/test_x.py::testX::test01\n"
    assert merged(unit / "_shared") == ["0-falkordb-11-0.profraw", "0-falkordb-11-1.profraw",
                                        "2-falkordb-11-3.profraw", "4-falkordb-11-5.profraw",
                                        "4-falkordb-12-0.profraw"]
    assert merged(unit / "test01") == ["1-falkordb-11-2.profraw"]
    assert merged(unit / "test02") == ["3-falkordb-11-4.profraw"]
    assert not list(out.rglob("*.profraw")), "merged profiles are removed"
    assert not list(out.rglob("incomplete"))


def test_a_test_whose_coverage_may_be_missing_is_marked_incomplete(tmp_path, monkeypatch):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary = FakeServer("primary", 21, profiles)
    killed = FakeServer("killed", 22, profiles)
    out, hook = harness(tmp_path, monkeypatch, [primary, killed])
    t1, t2, t3 = (f"tests/flow/test_y.py::testY::test0{i}" for i in (1, 2, 3))
    hook["before"](t1)
    killed.stop(writes_profile=False)  # killed during the body: its counters are lost
    hook["after"](t1)
    hook["finish"](t1)
    hook["finish"](t2)  # skipped: its body never ran
    hook["before"](t3)
    hook["after"](t3)
    hook["finish"](t3)
    unit = out / "tests_flow_test_y.py--testY"
    assert "killed stopped during the test and wrote no profile" in (unit / "test01" / "incomplete").read_text()
    assert "did not run its body" in (unit / "test02" / "incomplete").read_text()
    assert not (unit / "test03" / "incomplete").exists()
    # it took the dumps: what it ran before the body is filed, so the class keeps its share
    assert not (unit / "_shared" / "incomplete").exists()


@pytest.mark.parametrize("when", ["set-up", "tear-down"])
def test_a_server_killed_outside_a_body_leaves_every_test_of_its_class_incomplete(tmp_path, monkeypatch, when):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary, clean = FakeServer("primary", 81, profiles), FakeServer("clean", 82, profiles)
    clean.alive = False  # the next class's server: not started yet
    out, hook = harness(tmp_path, monkeypatch, [primary, clean])
    t1, t2 = "tests/flow/test_k.py::testK::test01", "tests/flow/test_k.py::testK::test02"
    for t in (t1, t2):
        if t == t2 and when == "set-up":
            primary.stop(writes_profile=False)  # killed in test02's set-up
        hook["before"](t)
        hook["after"](t)
        if t == t2 and when == "tear-down":
            primary.stop(writes_profile=False)  # killed in its class's tear-down
        hook["finish"](t)
    clean.alive = True  # the next class, whose server stops as it should
    u = "tests/flow/test_l.py::testL::test01"
    hook["before"](u)
    hook["after"](u)
    clean.stop()
    hook["finish"](u)
    unit = out / "tests_flow_test_k.py--testK"
    assert (unit / "_shared" / "incomplete").read_text() == \
        "primary stopped outside a test's body and wrote no profile\n"
    assert not list(unit.glob("test0*/incomplete")), "the tests' own parts are whole"
    assert not (out / "tests_flow_test_l.py--testL" / "_shared" / "incomplete").exists()
    ids, covered = per_test_lcov.listed(str(out))
    assert [t for t, _ in covered] == [u]
    assert ids == [u, t1, t2]


def test_a_dump_that_fails_before_a_body_leaves_every_test_of_its_class_incomplete(tmp_path, monkeypatch):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary = FakeServer("primary", 91, profiles)
    out, hook = harness(tmp_path, monkeypatch, [primary])
    t1, t2 = "tests/flow/test_m.py::testM::test01", "tests/flow/test_m.py::testM::test02"
    primary.failing_dumps = 1  # before test01's body; the dumps after it work
    for t in (t1, t2):
        hook["before"](t)
        hook["after"](t)
        hook["finish"](t)
    unit = out / "tests_flow_test_m.py--testM"
    # the class's set-up went to test01 with its body: test02's report would lack it
    assert (unit / "_shared" / "incomplete").read_text() == \
        f"before the body of {t1}: primary: Connection reset by peer\n"
    assert [n.split("-", 1)[1] for n in merged(unit / "test01")] == ["falkordb-91-0.profraw"]
    ids, covered = per_test_lcov.listed(str(out))
    assert covered == [] and ids == [t1, t2]


def test_a_server_stopped_during_a_body_that_wrote_its_profile_is_the_tests(tmp_path, monkeypatch):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    restarted = FakeServer("primary", 31, profiles)
    out, hook = harness(tmp_path, monkeypatch, [restarted])
    t = "tests/flow/test_z.py::test_z"  # a function outside any class: its own unit
    hook["before"](t)
    restarted.stop()  # writes falkordb-31-1 as it stops
    hook["after"](t)
    hook["finish"](t)
    unit = out / "tests_flow_test_z.py--test_z"
    assert merged(unit / "test_z") == ["1-falkordb-31-1.profraw"]
    assert not (unit / "test_z" / "incomplete").exists()


def test_the_flow_suite_wraps_each_body_and_says_when_it_was_cut_short(monkeypatch):
    # conftest.py sets the flow suite's hypothesis profile, and bench has no hypothesis
    hypothesis = types.ModuleType("hypothesis")
    hypothesis.settings = types.SimpleNamespace(register_profile=lambda *a, **k: None,
                                                load_profile=lambda name: None)
    monkeypatch.setitem(sys.modules, "hypothesis", hypothesis)
    conftest = load(FLOW_CONFTEST, "flow_conftest")
    assert conftest.pytest_runtest_call.pytest_impl["hookwrapper"]
    calls = []
    monkeypatch.setattr(conftest, "coverage_before_call", lambda n: calls.append(("before", n)))
    monkeypatch.setattr(conftest, "coverage_after_call", lambda n, why: calls.append(("after", n, why)))
    monkeypatch.setattr(conftest, "coverage_after_test", lambda n: calls.append(("finish", n)))

    class Item:
        nodeid = "tests/flow/test_x.py::testX::test01"

    class Outcome:
        def __init__(self, excinfo):
            self.excinfo = excinfo

    def body(excinfo):
        calls.clear()
        wrapper = conftest.pytest_runtest_call(Item())
        next(wrapper)
        assert calls == [("before", Item.nodeid)], "before the body, and only that"
        with pytest.raises(StopIteration):
            wrapper.send(Outcome(excinfo))
        return calls[1:]

    assert body(None) == [("after", Item.nodeid, None)]
    assert body((AssertionError, AssertionError(), None)) == [("after", Item.nodeid, None)]
    [(_, _, why)] = body((pytest.skip.Exception, pytest.skip.Exception("no"), None))
    assert "Skipped inside its body" in why
    [(_, _, why)] = body((pytest.xfail.Exception, pytest.xfail.Exception("no"), None))
    assert "inside its body" in why
    calls.clear()
    conftest.pytest_runtest_logfinish(Item.nodeid, None)
    assert calls == [("finish", Item.nodeid)]


class FakeProc:
    """A server a test started on its own (tests/infra/local.py `self_started`)."""

    def __init__(self, pid, profile_dir):
        self.pid, self.profile_dir, self.code = pid, profile_dir, None

    def poll(self):
        return self.code

    def exit(self, writes_profile):
        self.code = 0 if writes_profile else -9
        if writes_profile:
            (self.profile_dir / f"falkordb-{self.pid}-0.profraw").write_text("")


def test_a_skip_inside_a_body_or_a_lost_server_of_its_own_marks_the_test_incomplete(
    tmp_path, monkeypatch
):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary = FakeServer("primary", 51, profiles)
    out, hook = harness(tmp_path, monkeypatch, [primary])
    monkeypatch.setattr(coverage, "_filed", set())
    monkeypatch.setattr(coverage, "_settled", set())
    client = fake_client([primary])
    t1, t2, t3 = (f"tests/flow/test_v.py::testV::test0{i}" for i in (1, 2, 3))
    hook["before"](t1)
    coverage.after_call(t1, [primary], str(profiles), client, (), "Skipped inside its body")
    hook["finish"](t1)
    killed, clean = FakeProc(61, profiles), FakeProc(62, profiles)
    hook["before"](t2)
    killed.exit(writes_profile=False)  # start_local_server, then proc.kill()
    clean.exit(writes_profile=True)
    coverage.after_call(t2, [primary], str(profiles), client, [killed, clean])
    hook["finish"](t2)
    hook["before"](t3)
    coverage.after_call(t3, [primary], str(profiles), client, [killed, clean])  # already seen
    unit = out / "tests_flow_test_v.py--testV"
    assert "Skipped inside its body" in (unit / "test01" / "incomplete").read_text()
    why = (unit / "test02" / "incomplete").read_text()
    assert "pid 61" in why and "pid 62" not in why
    assert sorted(n.split("-", 1)[1] for n in merged(unit / "test02")) == [
        "falkordb-51-3.profraw", "falkordb-62-0.profraw"]  # 51: dumps 0-3, 3 after the body
    assert not (unit / "test03" / "incomplete").exists()


def test_a_replicas_profiles_are_its_classs_even_when_it_stops_or_is_promoted_in_a_body(
    tmp_path, monkeypatch
):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary = FakeServer("primary", 71, profiles)
    replica = FakeServer("replica", 72, profiles, replica=True)
    out, hook = harness(tmp_path, monkeypatch, [primary, replica])
    monkeypatch.setattr(coverage, "_refused", set())
    t1, t2 = "tests/flow/test_u.py::testU::test01", "tests/flow/test_u.py::testU::test02"
    hook["before"](t1)  # the replica refuses: it is the class's from now on
    replica.replica = False  # promoted during test01's body: it takes the dump
    hook["after"](t1)
    hook["finish"](t1)
    hook["before"](t2)
    replica.stop()  # stops during test02's body
    hook["after"](t2)
    hook["finish"](t2)
    unit = out / "tests_flow_test_u.py--testU"
    assert not any("falkordb-72-" in name for name in merged(unit / "test01") + merged(unit / "test02"))
    assert sum("falkordb-72-" in name for name in merged(unit / "_shared")) == 3
    assert [n.split("-", 1)[1] for n in merged(unit / "test01")] == ["falkordb-71-1.profraw"]
    assert not list(out.rglob("incomplete"))


def test_a_replica_that_refused_the_dumps_and_is_killed_in_a_body_leaves_its_class_incomplete(
    tmp_path, monkeypatch
):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    primary = FakeServer("primary", 73, profiles)
    replica = FakeServer("replica", 74, profiles, replica=True)
    out, hook = harness(tmp_path, monkeypatch, [primary, replica])
    t1, t2 = "tests/flow/test_v.py::testV::test01", "tests/flow/test_v.py::testV::test02"
    hook["before"](t1)  # the replica refuses: all it runs is the class's, test01's set-up included
    hook["after"](t1)
    hook["finish"](t1)
    hook["before"](t2)
    replica.stop(writes_profile=False)  # killed during test02's body: its whole run is lost
    hook["after"](t2)
    hook["finish"](t2)
    unit = out / "tests_flow_test_v.py--testV"
    # test01 lacks the replica's share as much as test02 does
    assert f"replica refused the dumps and stopped during {t2}" in (unit / "_shared" / "incomplete").read_text()
    assert (unit / "test02" / "incomplete").exists()
    assert not (unit / "test01" / "incomplete").exists()


def test_the_raw_profiles_stay_when_they_cannot_be_merged(tmp_path, monkeypatch):
    profiles = tmp_path / "profraw"
    profiles.mkdir()
    server = FakeServer("primary", 41, profiles)
    out, hook = harness(tmp_path, monkeypatch, [server])
    monkeypatch.setattr(coverage, "PROFDATA", str(tmp_path / "no-such-tool"))
    t = "tests/flow/test_w.py::testW::test01"
    hook["before"](t)
    hook["after"](t)
    assert [p.name for p in (out / "tests_flow_test_w.py--testW" / "test01").glob("*.profraw")] == [
        "1-falkordb-41-1.profraw"]


def test_auryn_records_a_test_or_a_file_without_coverage_as_failed(tmp_path, monkeypatch, capsys):
    # What main's coverage job leaves for a.py: its tests' ids, and a report for
    # test01 only (test02 is incomplete). b.py's job failed: nothing at all.
    lcov = tmp_path / "lcov"
    (lcov / "a").mkdir(parents=True)
    (lcov / "a" / "ids.txt").write_text("tests/flow/a.py::testA::test01\ntests/flow/a.py::testA::test02\n")
    (lcov / "a" / "tests_flow_a.py--testA--test01.info").write_text("SF:graph/src/x.rs\nend_of_record\n")
    monkeypatch.setenv("FLOW_LCOV_DIR", str(lcov))
    monkeypatch.setattr(auryn_runner, "flow_files", lambda: ["tests/flow/a.py", "tests/flow/b.py"])
    auryn_runner.list_tests()
    assert capsys.readouterr().out.split() == [
        "tests/flow/a.py::testA::test01",
        "tests/flow/a.py::testA::test02",
        "tests/flow/b.py",  # no test ids: listed whole
    ]
    out = tmp_path / "out.info"
    auryn_runner.run("tests/flow/a.py::testA::test01", str(out))
    assert out.read_text() == "SF:graph/src/x.rs\nend_of_record\n"
    # No report: the run fails, Auryn records the test as failed, and pull
    # requests run it.
    for test_id in ("tests/flow/a.py::testA::test02", "tests/flow/b.py"):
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
