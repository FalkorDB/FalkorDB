"""The flow-test shards CI runs: how tests/flow/test_matrix_split.py packs the
flow test files into shards, and how tests/flow/run_shard.py reads a file's
results.

What matters most is that a shard never loses a file: a file no shard holds is
a test that silently stops running, in the merge queue as well.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "tests" / "flow" / "test_matrix_split.py"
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
    out = subprocess.run([sys.executable, str(SPLIT), *args], check=True,
                         capture_output=True, text=True).stdout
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
    seconds = dict(zip(files, [90, 80, 70, 60, 50, 40, 30, 20, 10]))  # 450 s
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
        "</testsuites>")
    assert shard_runner.counts(junit) == (4, 2, 1, 3)
    assert shard_runner.counts(tmp_path / "missing.xml") is None
