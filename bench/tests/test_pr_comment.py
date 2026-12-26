"""`bench nightly pr-comment`: a `/perf` comment on a pull request (falkorbench.nightly.pr_comment).

GitHub and the registry are faked: `Fake` answers `gh api` and `docker buildx imagetools inspect`
from tables, and records every POST. One test per rule, each failing when its rule breaks.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from falkorbench.nightly import merge
from falkorbench.nightly import pr_comment as pc
from fixtures import examples

BENCH = Path(__file__).resolve().parents[1]
REPO = "FalkorDB/FalkorDB"
PR = 3967
RUN_ID = 5000
SHA = "727e385d70cdb4bd7a326053314cceeec7b12cd4"
NEW_SHA = "1" * 40
OLD_SHA = "2" * 40
TAG_SHA = "a" * 40
PR_DIGEST = "sha256:" + "f" * 64
C_DIGEST = "sha256:" + "c" * 64
RUST_DIGEST = "sha256:" + "6" * 64
# bench/checks.yaml's checks after #4078 (one soak check per scenario), micro-hw first, then
# the on-demand vector checks (#4311), which `all` leaves out
VECTOR = ["vector-sift-l2", "vector-sift-cos", "vector-cohere-l2", "vector-cohere-cos"]
VALID = ["micro-hw", "pokec", "ldbc", *(f"soak-s{n:02d}" for n in range(1, 13)), "fuzz", *VECTOR]
TITLE = f"/perf on #{PR}"
BUILD_JOBS = [
    f"ci-pipeline / image-valkey / build-rc-image / build ({arch})" for arch in ("x64", "arm64v8")
]
# The job that pushes rc-pr-<N>-valkey; a build is done only once it succeeded.
MANIFEST_JOB = "ci-pipeline / image-valkey / build-rc-image / manifest"
BUILD_AND_MANIFEST = [*BUILD_JOBS, MANIFEST_JOB]


def registry_json() -> str:
    return json.dumps(yaml.safe_load((BENCH / "checks.yaml").read_text(encoding="utf-8")))


class Fake:
    """`gh api` and `docker buildx imagetools inspect`, answered from tables.

    `api` maps a path (query string included) to its JSON answer, or to an int exit status with
    `stderr`. Listings are found by the path before `per_page=`. `images` maps a ref to its digest,
    None (the registry says not found) or an Exception (any other failure).
    """

    def __init__(self):
        self.api: dict[str, object] = {}
        self.images: dict[str, object] = {}
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[str] = []
        self.pull_answers: list[dict] = []
        self.failures: dict[str, list[str]] = {}
        self.post_rc = 0
        self.inspected: list[str] = []

    def __call__(self, argv, **kwargs):
        if argv[:4] == ["docker", "buildx", "imagetools", "inspect"]:
            self.inspected.append(argv[4])
            found = self.images.get(argv[4])
            if isinstance(found, Exception):
                return subprocess.CompletedProcess(argv, 1, "", f"ERROR: {found}")
            if found is None:
                return subprocess.CompletedProcess(argv, 1, "", f"ERROR: {argv[4]}: not found")
            return subprocess.CompletedProcess(argv, 0, json.dumps({"digest": found}), "")
        assert argv[:2] == ["gh", "api"], argv
        if "-X" in argv:
            path = argv[4]
            self.posts.append((path, json.loads(kwargs["input"])))
            return subprocess.CompletedProcess(argv, self.post_rc, "{}", "HTTP 403")
        path = argv[2]
        self.gets.append(path)
        if self.failures.get(path):
            return subprocess.CompletedProcess(argv, 1, "", self.failures[path].pop(0))
        if path == f"repos/{REPO}/pulls/{PR}" and self.pull_answers:
            answer = self.pull_answers.pop(0)
        else:
            key = path.split("per_page=")[0].rstrip("?&")
            answer = self.api.get(path, self.api.get(key))
        if answer is None:
            return subprocess.CompletedProcess(argv, 1, "", f"gh: Not Found (HTTP 404) {path}")
        return subprocess.CompletedProcess(argv, 0, json.dumps(answer), "")


def pull(sha=SHA, repo=REPO, state="open") -> dict:
    return {"state": state, "head": {"sha": sha, "ref": "perf/x", "repo": {"full_name": repo}}}


def rust_pr_run(run_id=900, sha=SHA, pr=PR, number=10, updated="2026-11-26T10:00:00Z") -> dict:
    return {
        "id": run_id,
        "run_number": number,
        "path": pc.RUST_PR,
        "head_sha": sha,
        "pull_requests": [{"number": pr}],
        "updated_at": updated,
    }


BRANCH_RUNS = f"repos/{REPO}/actions/runs?branch=perf%2Fx&event=pull_request"
BUILT_AT = "2026-11-26T09:30:00Z"


@pytest.fixture
def fake() -> Fake:
    """A request that runs: write access, an open same-repo PR whose head's image was built."""
    f = Fake()
    f.api[f"repos/{REPO}/collaborators/dvir/permission"] = {"role_name": "write"}
    f.api[f"repos/{REPO}/pulls/{PR}"] = pull()
    f.api[f"repos/{REPO}/actions/runs/{RUN_ID}"] = {"workflow_id": 77, "display_title": TITLE}
    for status in pc.ACTIVE:
        f.api[f"repos/{REPO}/actions/workflows/77/runs?status={status}"] = {"workflow_runs": []}
    f.api[f"repos/{REPO}/actions/runs?head_sha={SHA}&event=pull_request"] = {
        "workflow_runs": [rust_pr_run()]
    }
    f.api[f"repos/{REPO}/actions/runs/900/jobs"] = {
        "jobs": [
            {"name": n, "conclusion": "success", "completed_at": BUILT_AT}
            for n in BUILD_AND_MANIFEST
        ]
        + [{"name": "ci-pipeline / image-redis / build-rc-image / build (x64)", "conclusion": None}]
    }
    # The pull request's branch: this commit's run, and an older commit's whose build came first.
    f.api[BRANCH_RUNS] = {
        "workflow_runs": [
            rust_pr_run(),
            rust_pr_run(800, sha=OLD_SHA, number=9, updated="2026-11-25T10:00:00Z"),
        ]
    }
    f.api[f"repos/{REPO}/actions/runs/800/jobs"] = {
        "jobs": [
            {"name": BUILD_JOBS[0], "conclusion": "success", "completed_at": "2026-11-25T09:00:00Z"}
        ]
    }
    f.api[f"repos/{REPO}/commits/v4.22.4"] = {"sha": TAG_SHA}
    f.api[f"repos/{REPO}/releases"] = [
        {"tag_name": tag, "draft": False, "prerelease": False}
        for tag in ("v6.2.1", "v6.2.0", "v4.22.4", "v4.22.3", "v6.0.4")
    ] + [{"tag_name": "v6.3.0-rc1", "draft": False, "prerelease": True}]
    f.images[f"{pc.CANDIDATE_REPO}:rc-pr-{PR}-valkey"] = PR_DIGEST
    f.images[f"docker.io/{pc.RELEASE_REPO}:v4.22.4"] = C_DIGEST
    f.images[f"docker.io/{pc.RELEASE_REPO}:6.2.1"] = RUST_DIGEST
    return f


def context(body: str, actor="dvir", actor_type="User") -> pc.Context:
    return pc.Context(REPO, PR, actor, actor_type, body, RUN_ID, valid=VALID)


class Clock:
    """Time that only `sleep` moves, and `after_sleep[n]` (the n-th sleep, from 0) acts on."""

    def __init__(self, after_sleep=()):
        self.now = 0.0
        self.sleeps = 0
        self.after_sleep = list(after_sleep)

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.sleeps < len(self.after_sleep):
            self.after_sleep[self.sleeps]()
        self.sleeps += 1


def resolve(fake: Fake, body: str, clock: Clock | None = None, waits=None, **kw) -> pc.Outcome:
    """`waits` collects what on_wait was told."""
    gh = pc.GitHub(REPO, fake, delays=(0.0, 0.0))
    clock = clock or Clock()
    return pc.resolve(
        context(body, **kw),
        gh,
        lambda ref: pc.image_digest(ref, fake),
        on_wait=(waits if waits is not None else []).append,
        sleep=clock.sleep,
        clock=lambda: clock.now,
    )


# --- the command ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ("/perf pokec", "pokec"),
        ("/perf", ""),
        ("/perf   micro-hw,pokec  baseline 6.2.1  \r\nthanks", "micro-hw,pokec  baseline 6.2.1"),
        ("/perf\tpokec", "pokec"),
        ("/performance is worse", None),
        (" /perf pokec", None),  # the workflow's startsWith filter skips it too
        ("please /perf pokec", None),
        ("thanks\n/perf pokec", None),  # the first line only
        ("", None),
    ],
)
def test_only_a_first_line_starting_with_the_command_is_one(body, text):
    assert pc.command_text(body) == text


def test_a_request_names_checks_and_a_baseline():
    request = pc.parse("micro-hw,pokec,pokec baseline 4.22.4", VALID)
    assert request.checks == ("micro-hw", "pokec")
    assert request.text == "/perf micro-hw,pokec baseline 4.22.4"
    # A C engine release keeps its `v`; a Rust release has none.
    assert request.baseline_ref == "docker.io/falkordb/falkordb-server:v4.22.4"
    assert request.baseline_label == "C v4.22.4"
    rust = pc.parse("pokec baseline 6.2.1", VALID)
    assert (rust.baseline_ref, rust.baseline_label) == (
        "docker.io/falkordb/falkordb-server:6.2.1",
        "6.2.1",
    )
    assert pc.parse("pokec baseline 5.0.0", VALID).engine == "rust"


def test_all_and_a_left_out_baseline():
    request = pc.parse("all", VALID)
    # Empty checks: the nightly's plan runs every registered check.
    assert (request.checks, request.baseline, request.text) == (
        (),
        "main",
        "/perf all baseline main",
    )
    assert request.baseline_ref == "main" and request.baseline_label == ""


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("", "Say which checks"),
        ("pokec baseline", "Could not read"),
        ("pokec base 6.2.1", "Could not read"),
        ("pokec baseline 6.2.1 now", "Could not read"),
        ("pokec,,ldbc", "empty name"),
        ("all,pokec", "`all` stands alone"),
        ("pokecc", "Unknown check `pokecc`"),
        ("micro", "Unknown check `micro`"),  # removed in v1.11
        ("checks-yaml", "Unknown check `checks-yaml`"),
        ("pokec baseline 3.9.9", "Unknown baseline `3.9.9`"),
        ("pokec baseline 6.2", "Unknown baseline `6.2`"),
        ("pokec baseline v6.2.1", "Unknown baseline `v6.2.1`"),
        ("pokec baseline edge", "Unknown baseline `edge`"),
        ("`x`<b>", "Unknown check a name"),
    ],
)
def test_a_request_that_cannot_run_is_answered_with_what_is_valid(text, said):
    with pytest.raises(pc.Refusal) as refused:
        pc.parse(text, VALID)
    reply = str(refused.value)
    assert said in reply
    assert "<b>" not in reply
    for name in VALID:
        assert f"`{name}`" in reply
    assert "`main`" in reply and "`4.Y.Z`" in reply


def test_the_valid_checks_are_micro_hw_and_the_registry():
    assert pc.valid_checks(registry_json()) == VALID
    # A registry entry the nightly would stub (runner unknown) is not offered.
    broken = json.dumps([{"name": "x", "runner": "moon", "command": "c", "timeout_minutes": 1}])
    assert pc.valid_checks(broken) == ["micro-hw"]
    assert pc.valid_checks("") == ["micro-hw"]


def test_an_on_demand_check_may_be_named_and_all_leaves_it_out():
    assert pc.parse("vector-sift-l2 baseline 6.4.0", VALID).checks == ("vector-sift-l2",)
    assert pc.parse("all", VALID).checks == ()  # the nightly's own all: build_plan(…, "")
    plan = merge.build_plan(json.loads(registry_json()), "")
    assert not {row["check"] for row in plan} & set(VECTOR)


# --- resolve --------------------------------------------------------------------------


def test_a_request_resolves_to_the_pinned_head_image_and_the_release(fake):
    outcome = resolve(fake, "/perf micro-hw,pokec baseline 4.22.4")
    assert outcome.go and not outcome.reply, outcome
    assert outcome.outputs == {
        "pr": str(PR),
        "request": "/perf micro-hw,pokec baseline 4.22.4",
        "checks": "micro-hw,pokec",
        "head_sha": SHA,
        "candidate_image": f"ghcr.io/falkordb/falkordb-server@{PR_DIGEST}",
        "candidate_label": f"pr-{PR}@{SHA[:7]}",
        "candidate_commit": SHA,
        "baseline_image": f"falkordb/falkordb-server@{C_DIGEST}",
        "baseline_label": "C v4.22.4",
        "baseline_commit": TAG_SHA,
    }
    assert fake.posts == []


def test_main_is_left_to_the_nightly_walk(fake):
    outcome = resolve(fake, "/perf all")
    assert outcome.go
    assert (outcome.outputs["checks"], outcome.outputs["baseline_image"]) == ("", "main")
    assert outcome.outputs["baseline_label"] == outcome.outputs["baseline_commit"] == ""


def test_a_release_with_no_tag_here_has_no_commit(fake):
    outcome = resolve(fake, "/perf pokec baseline 6.2.1")
    assert outcome.go
    assert outcome.outputs["baseline_image"] == f"falkordb/falkordb-server@{RUST_DIGEST}"
    assert outcome.outputs["baseline_commit"] == ""


@pytest.mark.parametrize(("body", "kw"), [("thanks", {}), ("/perf pokec", {"actor_type": "Bot"})])
def test_other_comments_and_bots_get_no_reply(fake, body, kw):
    outcome = resolve(fake, body, **kw)
    assert not outcome.go and not outcome.reply
    assert fake.gets == []


@pytest.mark.parametrize(
    "answer",
    [
        {"role_name": "read", "permission": "read"},
        {"role_name": "triage", "permission": "read"},
        {"role_name": "reviewer", "permission": "read"},  # a custom role built on read
        None,  # GitHub's 404: no such user
    ],
)
def test_only_write_maintain_or_admin_may_ask(fake, answer):
    fake.api[f"repos/{REPO}/collaborators/dvir/permission"] = answer
    outcome = resolve(fake, "/perf pokec")
    assert not outcome.go
    assert "write, maintain or admin" in outcome.reply
    assert f"repos/{REPO}/pulls/{PR}" not in fake.gets  # checked before anything else


@pytest.mark.parametrize(
    "answer",
    [
        {"role_name": "admin", "permission": "admin"},
        {"role_name": "maintain", "permission": "write"},
        {"role_name": "write", "permission": "write"},
        {"role_name": "release-manager", "permission": "write"},  # a custom role built on write
    ],
)
def test_each_writing_role_may_ask(fake, answer):
    fake.api[f"repos/{REPO}/collaborators/dvir/permission"] = answer
    assert resolve(fake, "/perf pokec").go


def test_a_permission_lookup_that_fails_is_never_read_as_no_access(fake):
    path = f"repos/{REPO}/collaborators/dvir/permission"
    fake.failures[path] = ["gh: API rate limit exceeded (HTTP 403)"]
    with pytest.raises(pc.GitHubError, match="rate limit"):
        resolve(fake, "/perf pokec")


def test_the_permission_comes_before_the_usage_reply(fake):
    fake.api[f"repos/{REPO}/collaborators/dvir/permission"] = {"role_name": "read"}
    assert "write, maintain or admin" in resolve(fake, "/perf nonsense words here").reply


def test_a_fork_or_a_closed_pull_request_is_refused(fake):
    fake.api[f"repos/{REPO}/pulls/{PR}"] = pull(repo="someone/FalkorDB")
    assert "forks" in resolve(fake, "/perf pokec").reply
    fake.api[f"repos/{REPO}/pulls/{PR}"] = pull(state="closed")
    assert "not open" in resolve(fake, "/perf pokec").reply


def jobs_of(fake: Fake, run_id: int, *jobs: tuple[str, str | None]) -> None:
    fake.api[f"repos/{REPO}/actions/runs/{run_id}/jobs"] = {
        "jobs": [{"name": name, "conclusion": conclusion} for name, conclusion in jobs]
    }


def test_a_second_request_while_one_measures_is_refused_with_its_link(fake):
    earlier = {"id": RUN_ID - 3, "display_title": TITLE}
    fake.api[f"repos/{REPO}/actions/workflows/77/runs?status=in_progress"] = {
        "workflow_runs": [earlier, {"id": RUN_ID + 1, "display_title": TITLE}]
    }
    jobs_of(fake, RUN_ID - 3, ("resolve", "success"), ("measure / micro / preflight", None))
    outcome = resolve(fake, "/perf pokec")
    assert not outcome.go
    assert f"/actions/runs/{RUN_ID - 3})" in outcome.reply
    assert "still going" in outcome.reply


@pytest.mark.parametrize(
    "jobs",
    [
        [("resolve", "success"), ("measure", "skipped"), ("answer", "skipped")],  # refused
        [("resolve", "success")],  # not the command, or a refusal
        [("measurement", None)],  # a job merely named alike
    ],
)
def test_a_run_that_does_not_measure_never_blocks_a_request(fake, jobs):
    """Anyone's comment that starts like the command gets the same title; only a run that
    reached its measure job counts as a /perf run that is going."""
    fake.api[f"repos/{REPO}/actions/workflows/77/runs?status=in_progress"] = {
        "workflow_runs": [{"id": RUN_ID - 3, "display_title": TITLE}]
    }
    jobs_of(fake, RUN_ID - 3, *jobs)
    assert resolve(fake, "/perf pokec").go


@pytest.mark.parametrize(
    "others",
    [
        [{"id": RUN_ID + 1, "display_title": TITLE}],  # the later one refuses, not this one
        [{"id": RUN_ID - 1, "display_title": "/perf on #1"}],  # another pull request
        [{"id": RUN_ID - 1, "display_title": "Comment, not /perf"}],
        [{"id": RUN_ID, "display_title": TITLE}],  # this run itself
    ],
)
def test_other_runs_do_not_make_a_request_wait(fake, others):
    fake.api[f"repos/{REPO}/actions/workflows/77/runs?status=queued"] = {"workflow_runs": others}
    assert resolve(fake, "/perf pokec").go


def test_a_run_that_is_still_resolving_counts_as_going(fake):
    """It may be waiting for its image: a second request is refused, as while one measures."""
    fake.api[f"repos/{REPO}/actions/workflows/77/runs?status=in_progress"] = {
        "workflow_runs": [{"id": RUN_ID - 3, "display_title": TITLE}]
    }
    jobs_of(fake, RUN_ID - 3, ("resolve", None))
    outcome = resolve(fake, "/perf pokec")
    assert not outcome.go and "still going" in outcome.reply


@pytest.mark.parametrize("change", ["failure", "skipped"])
def test_the_head_image_is_used_only_when_built_for_that_commit(fake, change):
    fake.api[f"repos/{REPO}/actions/runs/900/jobs"]["jobs"][1]["conclusion"] = change
    waits: list[str] = []
    outcome = resolve(fake, "/perf pokec", waits=waits)
    assert not outcome.go
    assert f"`{SHA[:9]}`" in outcome.reply and "did not build" in outcome.reply
    assert fake.inspected == [] and waits == []  # no wait for a build that is over


RUNS = f"repos/{REPO}/actions/runs?head_sha={SHA}&event=pull_request"
JOBS = f"repos/{REPO}/actions/runs/900/jobs"


def building(fake: Fake) -> None:
    fake.api[JOBS]["jobs"][1]["conclusion"] = None


def test_a_request_waits_for_a_building_image_and_then_runs(fake):
    building(fake)
    clock = Clock([lambda: None, lambda: fake.api[JOBS]["jobs"][1].update(conclusion="success")])
    waits: list[str] = []
    outcome = resolve(fake, "/perf pokec", clock, waits)
    assert outcome.go, outcome
    assert clock.sleeps == 2 and len(waits) == 1 and "waiting for the image" in waits[0]
    assert outcome.outputs["candidate_image"] == f"{pc.CANDIDATE_REPO}@{PR_DIGEST}"


def test_a_build_that_fails_while_waiting_is_a_reply(fake):
    building(fake)
    clock = Clock([lambda: fake.api[JOBS]["jobs"][1].update(conclusion="failure")])
    outcome = resolve(fake, "/perf pokec", clock)
    assert not outcome.go and "did not build" in outcome.reply
    assert fake.inspected == []


def test_a_request_waits_for_a_build_that_has_not_started(fake):
    good = fake.api[RUNS]
    fake.api[RUNS] = {"workflow_runs": []}
    clock = Clock([lambda: fake.api.update({RUNS: good})])
    waits: list[str] = []
    assert resolve(fake, "/perf pokec", clock, waits).go
    assert "no rust-pr.yml run" in waits[0]


def test_a_push_while_waiting_moves_the_wait_to_the_new_head(fake):
    building(fake)
    fake.api[f"repos/{REPO}/actions/runs?head_sha={NEW_SHA}&event=pull_request"] = {
        "workflow_runs": [rust_pr_run(901, sha=NEW_SHA, number=11)]
    }
    fake.api[f"repos/{REPO}/actions/runs/901/jobs"] = {
        "jobs": [
            {"name": n, "conclusion": "success", "completed_at": BUILT_AT}
            for n in BUILD_AND_MANIFEST
        ]
    }
    fake.api[BRANCH_RUNS]["workflow_runs"].insert(0, rust_pr_run(901, sha=NEW_SHA, number=11))
    clock = Clock([lambda: fake.api.update({f"repos/{REPO}/pulls/{PR}": pull(sha=NEW_SHA)})])
    outcome = resolve(fake, "/perf pokec", clock)
    assert outcome.go, outcome
    assert outcome.outputs["candidate_commit"] == NEW_SHA


def test_built_needs_the_manifest_job_that_pushes_the_tag(fake):
    """The build jobs push per-arch tags only; before the manifest job is listed the tag is still
    the previous commit's, so four successful builds are not yet a built image."""
    fake.api[JOBS]["jobs"] = [
        {"name": n, "conclusion": "success", "completed_at": BUILT_AT} for n in BUILD_JOBS
    ]
    assert pc.build_state(pc.GitHub(REPO, fake), PR, SHA).state == "building"
    clock = Clock(
        [
            lambda: fake.api[JOBS]["jobs"].append(
                {"name": MANIFEST_JOB, "conclusion": "success", "completed_at": BUILT_AT}
            )
        ]
    )
    waits: list[str] = []
    outcome = resolve(fake, "/perf pokec", clock, waits)
    assert outcome.go and clock.sleeps == 1 and len(waits) == 1


def test_a_completed_run_with_no_manifest_job_never_pushed_the_tag(fake):
    fake.api[JOBS]["jobs"] = [
        {"name": n, "conclusion": "success", "completed_at": BUILT_AT} for n in BUILD_JOBS
    ]
    fake.api[RUNS]["workflow_runs"][0]["status"] = "completed"
    assert pc.build_state(pc.GitHub(REPO, fake), PR, SHA).state == "failed"


def test_a_run_that_ended_without_a_build_is_not_waited_for(fake):
    """CI failed before build-rc-image was scheduled: no image will come."""
    fake.api[JOBS] = {"jobs": [{"name": "lint", "conclusion": "failure"}]}
    fake.api[RUNS]["workflow_runs"][0]["status"] = "completed"
    waits: list[str] = []
    outcome = resolve(fake, "/perf pokec", waits=waits)
    assert not outcome.go and "did not build" in outcome.reply and waits == []


@pytest.mark.parametrize("answer", [[], [rust_pr_run(pr=PR + 1)]])
def test_only_this_pull_requests_run_ends_the_wait(fake, answer):
    fake.api[RUNS] = {"workflow_runs": answer}
    waits: list[str] = []
    outcome = resolve(fake, "/perf pokec", Clock(), waits)
    assert not outcome.go and "still not built" in outcome.reply
    assert len(waits) == 1  # told once, not on every poll


def test_a_build_cancelled_by_a_push_follows_the_push(fake):
    """A push cancels the old head's run (failed to build_state): the wait moves to the new head."""
    fake.api[f"repos/{REPO}/actions/runs?head_sha={NEW_SHA}&event=pull_request"] = {
        "workflow_runs": [rust_pr_run(901, sha=NEW_SHA, number=11)]
    }
    fake.api[f"repos/{REPO}/actions/runs/901/jobs"] = {
        "jobs": [
            {"name": n, "conclusion": "success", "completed_at": BUILT_AT}
            for n in BUILD_AND_MANIFEST
        ]
    }
    fake.api[BRANCH_RUNS]["workflow_runs"].insert(0, rust_pr_run(901, sha=NEW_SHA, number=11))
    fake.api[JOBS]["jobs"][1]["conclusion"] = "cancelled"
    fake.pull_answers = [pull(), pull(sha=NEW_SHA), pull(sha=NEW_SHA)]
    outcome = resolve(fake, "/perf pokec")
    assert outcome.go, outcome
    assert outcome.outputs["candidate_commit"] == NEW_SHA


def test_a_pull_request_closed_while_waiting_is_a_reply(fake):
    building(fake)
    clock = Clock([lambda: fake.api.update({f"repos/{REPO}/pulls/{PR}": pull(state="closed")})])
    outcome = resolve(fake, "/perf pokec", clock)
    assert not outcome.go and "not open" in outcome.reply


def test_a_wait_past_the_limit_is_a_reply(fake):
    building(fake)
    clock = Clock()
    outcome = resolve(fake, "/perf pokec", clock)
    assert not outcome.go
    assert "still not built after 30 minutes" in outcome.reply and f"`{SHA[:9]}`" in outcome.reply
    assert clock.now <= pc.WAIT_LIMIT and fake.inspected == []


def test_a_built_image_runs_at_once(fake):
    clock = Clock()
    waits: list[str] = []
    assert resolve(fake, "/perf pokec", clock, waits).go
    assert clock.sleeps == 0 and waits == []


def test_the_wait_fits_in_the_resolve_job():
    minutes = comment_workflow()["jobs"]["resolve"]["timeout-minutes"]
    assert minutes * 60 >= pc.WAIT_LIMIT + 5 * 60


def test_the_newest_rust_pr_run_of_the_commit_decides(fake):
    runs = f"repos/{REPO}/actions/runs?head_sha={SHA}&event=pull_request"
    fake.api[runs] = {"workflow_runs": [rust_pr_run(), rust_pr_run(run_id=901, number=11)]}
    fake.api[f"repos/{REPO}/actions/runs/901/jobs"] = {
        "jobs": [{"name": BUILD_JOBS[0], "conclusion": "failure"}]
    }
    assert "did not build" in resolve(fake, "/perf pokec").reply


def test_a_head_that_moves_while_the_image_is_pinned_is_refused(fake):
    fake.pull_answers = [pull(), pull(sha=NEW_SHA)]
    outcome = resolve(fake, "/perf pokec")
    assert not outcome.go
    assert "moved" in outcome.reply and f"`{SHA[:9]}`" in outcome.reply
    # The head is read again after the digest: two reads of the pull request.
    assert fake.gets.count(f"repos/{REPO}/pulls/{PR}") == 2


def test_a_missing_image_is_refused(fake):
    fake.images[f"{pc.CANDIDATE_REPO}:rc-pr-{PR}-valkey"] = None
    assert "does not exist" in resolve(fake, "/perf pokec").reply


def test_an_unknown_release_is_answered_with_the_releases(fake):
    outcome = resolve(fake, "/perf pokec baseline 6.9.9")
    assert not outcome.go
    assert "`docker.io/falkordb/falkordb-server:6.9.9` does not exist" in outcome.reply
    assert "`6.2.1`, `6.2.0`, `6.0.4`, `4.22.4`, `4.22.3`" in outcome.reply
    assert "6.3.0" not in outcome.reply


def test_a_registry_failure_is_never_read_as_no_image(fake):
    fake.images[f"{pc.CANDIDATE_REPO}:rc-pr-{PR}-valkey"] = OSError("connection reset")
    with pytest.raises(pc.GitHubError):
        resolve(fake, "/perf pokec")


def test_a_get_that_fails_without_an_answer_is_tried_again(fake):
    path = f"repos/{REPO}/pulls/{PR}"
    fake.failures[path] = ["stream error: stream ID 1; CANCEL", "HTTP 502"]
    assert resolve(fake, "/perf pokec").go
    fake.failures[path] = ["a", "b", "c"]
    with pytest.raises(pc.GitHubError):
        resolve(fake, "/perf pokec")


def test_a_4xx_answer_is_not_tried_again(fake):
    path = f"repos/{REPO}/pulls/{PR}"
    fake.failures[path] = ["gh: Server Error (HTTP 404)", "never read"]
    with pytest.raises(pc.GitHubError):
        resolve(fake, "/perf pokec")
    assert fake.failures[path] == ["never read"]


# --- the command line -----------------------------------------------------------------


def environ(tmp_path: Path, body: str, **extra) -> dict:
    return {
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": str(RUN_ID),
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "PR": str(PR),
        "ACTOR": "dvir",
        "ACTOR_TYPE": "User",
        "COMMENT_BODY": body,
        "COMMENT_ID": "42",
        **extra,
    }


def outputs(tmp_path: Path) -> dict:
    lines = (tmp_path / "out").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


def test_a_request_that_runs_gets_a_reaction_and_its_outputs(fake, tmp_path):
    registry = tmp_path / "checks.json"
    registry.write_text(registry_json())
    env = environ(tmp_path, "/perf micro-hw baseline 4.22.4")
    assert (
        pc.main(
            ["resolve", "--registry", str(registry), "--github-output", env["GITHUB_OUTPUT"]],
            env,
            run=fake,
        )
        == 0
    )
    got = outputs(tmp_path)
    assert got["go"] == "true" and got["checks"] == "micro-hw"
    assert fake.posts == [(f"repos/{REPO}/issues/comments/42/reactions", {"content": "rocket"})]


def test_a_waiting_request_gets_eyes_then_rocket(fake, tmp_path, monkeypatch):
    building(fake)
    monkeypatch.setattr(
        pc.time, "sleep", lambda s: fake.api[JOBS]["jobs"][1].update(conclusion="success")
    )
    env = environ(tmp_path, "/perf micro-hw")
    assert pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"]], env, run=fake) == 0
    reactions = f"repos/{REPO}/issues/comments/42/reactions"
    assert fake.posts == [(reactions, {"content": "eyes"}), (reactions, {"content": "rocket"})]
    assert outputs(tmp_path)["go"] == "true"


def test_a_waiting_dry_run_reacts_to_nothing(fake, tmp_path, monkeypatch):
    building(fake)
    monkeypatch.setattr(
        pc.time, "sleep", lambda s: fake.api[JOBS]["jobs"][1].update(conclusion="success")
    )
    env = environ(tmp_path, "/perf micro-hw")
    pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"], "--dry-run"], env, run=fake)
    assert fake.posts == []
    assert "The request is waiting for the image" in (tmp_path / "summary").read_text()


def test_a_refusal_is_one_reply_on_the_pull_request(fake, tmp_path):
    env = environ(tmp_path, "/perf nope")
    assert pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"]], env, run=fake) == 0
    assert outputs(tmp_path)["go"] == "false"
    [(path, body)] = fake.posts
    assert path == f"repos/{REPO}/issues/{PR}/comments"
    assert body["body"].startswith(pc.MARKER + "\n") and "Unknown check `nope`" in body["body"]


def test_a_dry_run_posts_nothing_and_writes_the_summary(fake, tmp_path):
    env = environ(tmp_path, "/perf nope")
    pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"], "--dry-run"], env, run=fake)
    env = environ(tmp_path, "/perf micro-hw")
    pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"], "--dry-run"], env, run=fake)
    assert fake.posts == []
    summary = (tmp_path / "summary").read_text()
    assert f"would be posted on #{PR}" in summary and "Unknown check `nope`" in summary
    assert "Dry run: no reaction" in summary


def test_a_reply_that_could_not_be_posted_fails_the_step(fake, tmp_path):
    fake.post_rc = 1
    env = environ(tmp_path, "/perf nope")
    assert pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"]], env, run=fake) == 1
    assert outputs(tmp_path)["go"] == "false"


def test_a_check_that_fails_says_so_and_fails_the_step(fake, tmp_path):
    fake.images[f"{pc.CANDIDATE_REPO}:rc-pr-{PR}-valkey"] = OSError("registry down")
    env = environ(tmp_path, "/perf micro-hw")
    assert pc.main(["resolve", "--github-output", env["GITHUB_OUTPUT"]], env, run=fake) == 1
    assert outputs(tmp_path)["go"] == "false"
    [(_, body)] = fake.posts
    assert "could not be checked" in body["body"] and "registry down" in body["body"]


# --- answer ---------------------------------------------------------------------------


def write(tmp_path: Path, night: dict) -> Path:
    path = tmp_path / "nightly.json"
    path.write_text(json.dumps(night), encoding="utf-8")
    return path


RUN = "https://github.com/FalkorDB/FalkorDB/actions/runs/5000"
SITE = "https://github.com/FalkorDB/FalkorDB/actions/runs/5000/artifacts/77"


def test_the_answer_has_every_verdict_both_images_and_commits_and_both_links(tmp_path):
    night = examples.example("nightly-red.json")
    text = pc.answer(
        write(tmp_path, night),
        "/perf all baseline 6.2.0",
        run=RUN,
        dashboard=SITE,
        measured="failure",
    )
    assert text.startswith(pc.MARKER + "\n### Perf: RED\n")
    assert "`/perf all baseline 6.2.0`" in text
    for side in ("candidate", "baseline"):
        image, commit = night[side]["image"], night[side]["commit"]
        assert f"`{image}`" in text
        assert f"[`{commit[:12]}`](https://github.com/{REPO}/commit/{commit})" in text
    for check in night["checks"]:
        assert f"| {check['check']} | {check['verdict']}" in text
    assert "| micro | regression (confirmed) |" in text
    assert "worst regression rows" in text
    assert f"[run]({RUN})" in text and f"[the page's files]({SITE})" in text
    assert "resolved by the run" not in text


def test_a_check_broken_only_where_the_baseline_breaks_too_reads_so(tmp_path):
    """#4364: its only regression is a pass/fail check the baseline breaks too. The run stays
    red; a break only the candidate has as well makes it a regression again."""
    night = examples.example("nightly-red-both-broken.json")
    text = pc.answer(write(tmp_path, night), "/perf all baseline 6.2.0", run=RUN)
    assert text.startswith(pc.MARKER + "\n### Perf: RED\n")
    assert "| soak-b | broken (baseline too) | 1 pass/fail check broken on the candidate:" in text
    assert "| micro | pass |" in text
    assert "**soak-b**, worst regression rows" in text
    soak = night["checks"][1]
    soak["findings"].insert(
        1,
        {
            "name": "s9 counts add up",
            "metric": "invariant",
            "candidate": 0,
            "baseline": 1,
            "ratio": None,
            "threshold": None,
            "direction": "lower_is_worse",
            "status": "regression",
        },
    )
    soak["broken"].append(
        {"name": "s9 counts add up", "baseline_too": False, "issue": None, "introduced": True}
    )
    text = pc.answer(write(tmp_path, night), "/perf all baseline 6.2.0", run=RUN)
    assert "| soak-b | regression (confirmed) |" in text


def test_a_main_baseline_says_the_run_resolved_it(tmp_path):
    text = pc.answer(
        write(tmp_path, examples.example("nightly-green.json")),
        "/perf pokec baseline main",
        run=RUN,
    )
    assert "### Perf: GREEN" in text
    assert "(main's newest merge-queue image, resolved by the run)" in text


def test_a_run_that_left_no_nightly_is_an_error_never_green(tmp_path):
    for path in (None, tmp_path / "absent.json"):
        text = pc.answer(path, "/perf pokec baseline main", run=RUN, measured="cancelled")
        assert "### Perf: ERROR" in text and "GREEN" not in text
        assert "left no nightly.json (measure job: cancelled)" in text


def test_an_unreadable_nightly_is_an_error(tmp_path):
    path = tmp_path / "nightly.json"
    path.write_text("{not json")
    assert "### Perf: ERROR" in pc.answer(path, "/perf pokec baseline main", run=RUN)
    night = examples.example("nightly-green.json")
    night["status"] = "purple"
    path = write(tmp_path, night)
    assert "### Perf: ERROR" in pc.answer(path, "/perf pokec baseline main", run=RUN)


def test_a_green_night_from_a_job_that_failed_says_so(tmp_path):
    path = write(tmp_path, examples.example("nightly-green.json"))
    assert "measure job ended `failure`" in pc.answer(
        path, "/perf all baseline main", run=RUN, measured="failure"
    )
    assert "measure job ended" not in pc.answer(
        path, "/perf all baseline main", run=RUN, measured="success"
    )


def test_text_from_the_night_cannot_inject_markdown(tmp_path):
    night = examples.example("nightly-green.json")
    night["checks"][0]["summary"] = "<img src=x> | [click](https://evil) `code`"
    night["candidate"]["label"] = "<b>pr</b>"
    path = write(tmp_path, night)
    text = pc.answer(path, "/perf all baseline main", run=RUN)
    assert "<img" not in text and "<b>" not in text
    # Escaped, so it reads as the text it is, not a link.
    assert "\\[click\\](https://evil)" in text and "\\`code\\`" in text
    # A request that is not the normalised form is not quoted back.
    hostile = pc.answer(path, "`/perf` <x>", run=RUN)
    assert "<x>" not in hostile


def test_answer_dry_run_writes_the_summary(tmp_path):
    fake = Fake()
    env = environ(tmp_path, "")
    path = write(tmp_path, examples.example("nightly-green.json"))
    argv = [
        "answer",
        "--nightly",
        str(path),
        "--request",
        "/perf all baseline main",
        "--pr",
        str(PR),
        "--dry-run",
    ]
    assert pc.main(argv, env, run=fake) == 0
    assert fake.posts == []
    assert "### Perf: GREEN" in (tmp_path / "summary").read_text()
    argv.remove("--dry-run")
    assert pc.main(argv, env, run=fake) == 0
    [(path, body)] = fake.posts
    assert path == f"repos/{REPO}/issues/{PR}/comments" and "### Perf: GREEN" in body["body"]
    # An answer that could not be posted fails the step: the run must not end green.
    fake.post_rc = 1
    assert pc.main(argv, env, run=fake) == 1


def test_a_red_night_whose_regressions_are_all_waived_says_so(tmp_path):
    path = write(tmp_path, examples.example("nightly-red.json"))
    waived = pc.answer(path, "/perf all baseline main", run=RUN, measured="success")
    assert "### Perf: RED" in waived and "bench/waivers.yaml waives every regression" in waived
    assert "waives" not in pc.answer(path, "/perf all baseline main", run=RUN, measured="failure")


# --- the workflow ---------------------------------------------------------------------


def comment_workflow() -> dict:
    doc = yaml.safe_load((BENCH.parent / ".github/workflows/perf-comment.yml").read_text())
    doc["on"] = doc.pop(True, doc.get("on"))  # PyYAML reads the key `on` as True
    return doc


def test_the_comment_reaches_a_script_only_through_env():
    """issue_comment runs carry secrets: an expression in a `run:` block is pasted into the
    script before bash reads it, so a comment there could run as code."""
    for name, job in comment_workflow()["jobs"].items():
        for step in job.get("steps", []):
            assert "${{" not in step.get("run", ""), (name, step.get("name"))
    text = (BENCH.parent / ".github/workflows/perf-comment.yml").read_text()
    for line in text.splitlines():
        if "github.event.comment.body" in line:
            assert line.strip().startswith(("COMMENT_BODY:", "&&", "${{", "github.event")), line


def test_every_request_that_runs_is_answered():
    jobs = comment_workflow()["jobs"]
    assert jobs["answer"]["needs"] == ["resolve", "measure"]
    assert jobs["answer"]["if"] == "always() && needs.resolve.outputs.go == 'true'"
    [step] = [s for s in jobs["answer"]["steps"] if s.get("name") == "Answer on the pull request"]
    # Whatever the dashboard did, and even when the run was cancelled: a request that started
    # is always answered.
    assert step["if"] == "${{ always() }}"
    # Only this attempt's nightly.json is used, by the dashboard and the answer alike: checked
    # before either, and a lookup that fails leaves the results out instead of the answer.
    names = [s.get("name") for s in jobs["answer"]["steps"]]
    fresh = names.index("Keep only this attempt's nightly.json")
    assert (
        fresh
        < names.index("Build this run's dashboard")
        < names.index("Answer on the pull request")
    )
    # It runs whenever the answer does: a run cancelled between the download and the check
    # would otherwise answer with an earlier attempt's results.
    assert jobs["answer"]["steps"][fresh]["if"] == step["if"] == "${{ always() }}"
    guard = jobs["answer"]["steps"][fresh]["run"]
    assert "run_started_at" in guard and 'rm -f "$night"' in guard
    assert '|| started=""' in guard and '|| made=""' in guard and "set -e" not in guard
    assert jobs["measure"]["concurrency"] == {
        "group": "perf-comment-${{ needs.resolve.outputs.pr }}",
        "cancel-in-progress": False,
    }
    # The measure job's jobs show as "measure / <job>": what busy_with looks for.
    assert "measure" in jobs and pc.MEASURE_JOB.match("measure / resolve")


def test_the_answer_links_the_runs_page_with_the_artifact_as_fallback(tmp_path):
    page = "https://falkordb.github.io/FalkorDB/pr/3967/2026-11-24-5000/"
    text = pc.answer(
        write(tmp_path, examples.example("nightly-red.json")),
        "/perf all baseline main",
        run=RUN,
        dashboard=SITE,
        page=page,
    )
    assert f"[page]({page}) (appears within minutes of the run's end; kept 30 days)" in text
    assert (
        f"[the page's files]({SITE}) (download, open `index.html`, if the page is not up)" in text
    )
    assert text.index(page) < text.index(SITE)


@pytest.mark.parametrize(
    ("finished", "conclusion", "go"),
    [
        ("2026-11-26T09:45:00Z", "success", False),  # an older commit's re-run pushed the tag after
        ("2026-11-26T09:45:00Z", "failure", True),  # it did not build: it pushed nothing
        ("2026-11-26T09:00:00Z", "success", True),  # it pushed before this commit's build
    ],
)
def test_the_candidate_is_the_image_the_passing_build_pushed_last(fake, finished, conclusion, go):
    """rc-pr-<N>-valkey carries no commit: a build of another commit of the pull request that
    finished after this one's (a re-run of an older run) means the tag is not this commit's."""
    fake.api[BRANCH_RUNS]["workflow_runs"][1]["updated_at"] = "2026-11-26T09:50:00Z"
    fake.api[f"repos/{REPO}/actions/runs/800/jobs"] = {
        "jobs": [{"name": BUILD_JOBS[0], "conclusion": conclusion, "completed_at": finished}]
    }
    outcome = resolve(fake, "/perf pokec")
    assert outcome.go is go, outcome
    if not go:
        assert "pushed again after" in outcome.reply and "run 800 on 222222222" in outcome.reply
        assert fake.inspected == []


@pytest.mark.parametrize(
    ("started", "made", "kept"),
    [
        ("2026-11-26T10:00:00Z", "2026-11-26T10:40:00Z", True),  # this attempt's
        ("2026-11-26T11:00:00Z", "2026-11-26T10:40:00Z", False),  # an earlier attempt's
        ("", "2026-11-26T10:40:00Z", False),  # the run lookup failed: unknown
        ("2026-11-26T10:00:00Z", "", False),  # the artifact lookup failed: unknown
    ],
)
def test_only_this_attempts_nightly_is_kept(tmp_path, started, made, kept):
    step = next(
        s["run"]
        for s in comment_workflow()["jobs"]["answer"]["steps"]
        if s.get("name") == "Keep only this attempt's nightly.json"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(
        "#!/usr/bin/env bash\n"
        'case "$2" in\n'
        f'  */artifacts*) [[ -n "{made}" ]] && echo "{made}" || exit 1 ;;\n'
        f'  *) [[ -n "{started}" ]] && echo "{started}" || exit 1 ;;\n'
        "esac\n"
    )
    (bin_dir / "gh").chmod(0o755)
    night = tmp_path / "nightly" / "nightly.json"
    night.parent.mkdir()
    night.write_text("{}")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "5",
    }
    done = subprocess.run(["bash", "-c", step], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr  # never fails the job: the answer still goes out
    assert night.exists() is kept
