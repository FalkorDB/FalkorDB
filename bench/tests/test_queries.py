"""Invariants of the query set that used to be comments or an import-time assert.

The `write N`-last ordering in particular was enforced only by a comment, and
getting it wrong is expensive but silent: it inflates node capacity / matrix
dimension for every query measured afterwards (algo.pageRank went 150x when
those queries ran first).
"""

from pathlib import Path

import pytest

from falkorbench import callgrind
from falkorbench import queries as qs


class TestQuerySet:
    def test_names_are_unique(self):
        """Names are the CSV key; a duplicate would silently overwrite a row."""
        names = [q.name for q in qs.QUERIES]
        assert len(names) == len(set(names))

    def test_command_follows_the_write_flag(self):
        for q in qs.QUERIES:
            assert q.command == ("GRAPH.QUERY" if q.write else "GRAPH.RO_QUERY")

    def test_every_query_has_text(self):
        for q in qs.QUERIES:
            assert q.cypher.strip(), q.name

    def test_graph_inflating_queries_stay_last(self):
        """The suite ends in one block of rows that grow the graph for good.

        The sized writes inflate node capacity and matrix dimension to max(N);
        the two edge rows add 200k edges. Either would slow every full-graph
        query measured after them, so the property to hold is that the tail is
        *entirely* that block -- not that every row in it is a sized write.
        `bulk edges 200k` and `edge create at 200k` belong to it by what they do
        to the graph rather than by their names, so they are named here.
        """
        sized_prefixes = ("write ", "create ", "delete ")
        edge_rows = ("bulk edges 200k", "edge create at 200k")

        def inflating(q) -> bool:
            return q.name in edge_rows or (
                any(q.name.startswith(p) for p in sized_prefixes)
                and q.name.split()[-1][0].isdigit()
            )

        idx = [i for i, q in enumerate(qs.QUERIES) if inflating(q)]
        assert idx, "expected to find the graph-inflating queries"
        # Everything from the first one onward must also inflate the graph.
        assert idx == list(range(min(idx), len(qs.QUERIES)))

    def test_sized_write_queries_ascend_in_magnitude(self):
        """No sized row may be preceded by one an order of magnitude larger.

        A write costs more while the engine still carries a large deletion:
        creating one node measured 0.05 ms after a 10k delete and 0.69 ms after
        a 1M one. With the create/delete pairs grouped after the mixed rows,
        `create 100` ran directly after `write 1m` and measured recovery from it
        rather than the cost of a create -- 4.4x C, where a fresh graph shows
        1.28x. Ascending order keeps each row's context comparable to its own
        size, and only a test keeps it that way; the previous ordering rule was
        a comment and drifted.
        """
        sized = [
            q.name
            for q in qs.QUERIES
            if any(q.name.startswith(p) for p in ("write ", "create ", "delete "))
            and q.name.split()[-1][0].isdigit()
        ]
        suffix = {"": 1, "k": 1_000, "m": 1_000_000}

        def magnitude(name: str) -> int:
            n = name.split()[-1]
            return int(n.rstrip("km")) * suffix[n[-1] if n[-1] in "km" else ""]

        sizes = [magnitude(n) for n in sized]
        assert sizes == sorted(sizes), f"sized rows must ascend in magnitude, got {sized}"

    def test_large_edge_row_follows_its_builder(self):
        """`edge create at 200k` is meaningless unless the bulk row ran first.

        It measures a write against a large edge population, which only exists
        because `bulk edges 200k` built it. Selected alone -- or reordered ahead
        of the builder -- it measures the same write at SETUP's ~20k edges and
        reports a number that looks fine, the same way a `cg` row running dry
        quietly measures a no-op. Nothing else in the suite is sensitive to |E|,
        so there is no second row to catch the mistake.
        """
        names = [q.name for q in qs.QUERIES]
        assert "bulk edges 200k" in names
        assert "edge create at 200k" in names
        assert names.index("bulk edges 200k") < names.index("edge create at 200k")

        # Declared, not just ordered: selection has to pull the builder in.
        measured = next(q for q in qs.QUERIES if q.name == "edge create at 200k")
        assert "bulk edges 200k" in measured.needs

    def test_named_selection_pulls_in_prerequisites(self):
        """Selecting the measured row alone must still run its builder.

        `_select` keeps only what is named, so without `needs` a run picking
        `edge create at 200k` measures the same write against SETUP's ~20k edges
        and reports a plausible, wrong number -- the failure mode has no symptom.
        """
        from falkorbench.cli import _select

        chosen = [q.name for q in _select(("edge create at 200k",))]
        assert chosen == ["bulk edges 200k", "edge create at 200k"]

        # And an unrelated selection is not dragged into building 200k edges.
        assert [q.name for q in _select(("RETURN 1",))] == ["RETURN 1"]

    def test_rows_that_delete_what_they_did_not_create_drain(self):
        """A row that matches existing entities and deletes them, creating none, empties its pool
        run after run. `profile` repeats one query until it stops sampling, so an unmarked one
        would profile a query that deletes nothing once its pool is gone."""
        for q in qs.QUERIES:
            deletes_found = (
                q.cypher.startswith("MATCH") and "DELETE" in q.cypher and "CREATE" not in q.cypher
            )
            assert q.drains == deletes_found, q.name

    def test_profile_refuses_a_row_that_drains(self):
        from click.testing import CliRunner

        from falkorbench.cli import cli

        # `--reuse` on a port nothing listens on: whatever gets past the check fails at once,
        # instead of starting a server.
        reuse = ["profile", "--reuse", "--port", "1"]
        refused = CliRunner().invoke(cli, [*reuse, "delete indexed node"])
        assert refused.exit_code != 0
        assert "deletes from a finite pool" in refused.output

        # A row that does not drain gets past the check, to the next one: nothing on the port.
        allowed = CliRunner().invoke(cli, [*reuse, "RETURN 1"])
        assert allowed.exit_code != 0
        assert "nothing answers on :1" in allowed.output

    def test_edge_rows_come_after_the_sized_writes(self):
        """The edge rows must not slip in front of `write 1m`.

        `test_graph_inflating_queries_stay_last` only proves the inflating rows
        form a tail; it still passes with the edge rows first. They would then
        run straight after the 1M-node delete and measure recovery from it
        rather than an edge write -- the confound the ascending-magnitude rule
        exists to prevent.
        """
        names = [q.name for q in qs.QUERIES]
        sized_last = max(
            i
            for i, q in enumerate(qs.QUERIES)
            if any(q.name.startswith(p) for p in ("write ", "create ", "delete "))
            and q.name.split()[-1][0].isdigit()
        )
        assert names.index("bulk edges 200k") > sized_last
        assert names.index("edge create at 200k") > sized_last

    def test_sized_row_guard_ignores_the_edge_rows(self):
        """The ascending-magnitude rule is about node churn, not these two.

        `test_sized_write_queries_ascend_in_magnitude` collects rows by name
        shape, and `... 200k` after `write 1m` would look like a violation. They
        are exempt because the rule exists to stop a row measuring recovery from
        a larger *deletion*, and the builder in front of these creates without
        deleting. This pins the exemption to the naming rather than leaving it
        to chance if a row is renamed.
        """
        sized = [
            q.name
            for q in qs.QUERIES
            if any(q.name.startswith(p) for p in ("write ", "create ", "delete "))
            and q.name.split()[-1][0].isdigit()
        ]
        assert "edge create at 200k" not in sized
        assert "bulk edges 200k" not in sized

    def test_scan_limit_rows_have_no_barrier_before_the_limit(self):
        """The scan-limit rows only measure anything if the budget reaches the scan.

        `Runtime::effective_limit` walks up from the scan and stops at any
        row-reducing or eager operator, `ORDER BY` and aggregation included. Every
        other limited row in the suite has one, which is why none of them moved
        when leaf scans became limit-aware. If these two grow an `ORDER BY`, a
        `WITH ... count(*)` or a `WHERE`, they keep passing while silently
        measuring an unrelated plan.
        """
        rows = {q.name: q.cypher for q in qs.QUERIES if q.name.startswith("scan limit ")}
        assert set(rows) == {"scan limit 10", "scan limit 2k"}, rows
        for name, cypher in rows.items():
            upper = cypher.upper()
            for barrier in ("ORDER BY", "WHERE", "COUNT(", "COLLECT(", "DISTINCT", "SKIP"):
                assert barrier not in upper, f"{name} gained a barrier: {barrier}"
            assert "LIMIT" in upper, name

    def test_reps_are_positive_when_set(self):
        for q in qs.QUERIES:
            assert q.reps is None or q.reps > 0, q.name


class TestCallgrindSubset:
    def test_the_control_query_is_in_the_subset(self):
        """`RETURN 1` is the fixed floor the whole callgrind table is read
        against — if it is absent there is nothing to sanity-check a run with."""
        cg_names = {q.name for q in qs.QUERIES if q.cg}
        assert "RETURN 1" in cg_names

    def test_subset_is_a_strict_subset(self):
        cg = [q for q in qs.QUERIES if q.cg]
        assert 0 < len(cg) < len(qs.QUERIES)

    def test_cg_queries_only_need_labels_cg_setup_provides(self):
        """CG_SETUP builds :Person (id/name/age/score + index), a :KNOWS ring and
        :Tmp. A cg-flagged query needing anything else — a fulltext or vector
        index, a constraint, a UDF, LOAD CSV — fails inside CI at ~14s per query,
        which is a slow way to learn about a typo.
        """
        provided = {"Person", "KNOWS", "Tmp"}
        # Labels the reduced graph does not have. :Doc and friends only exist in
        # the full SETUP.
        forbidden = {
            "Doc",
            "SIMILAR",
            "MEnd",
            "MULTI",
            "CIdx",
            "Geo",
            "ZIdx",
            "IDoc",
            "SIdx",
            "Place",
            "UREL",
            "REF",
            "Fan",
            "FAN",
        }
        for q in (q for q in qs.QUERIES if q.cg):
            for label in forbidden:
                assert f":{label}" not in q.cypher, f"{q.name} needs :{label}, not in CG_SETUP"
        assert provided  # documents what is available

    def test_cg_queries_avoid_udfs_and_csv(self):
        for q in (q for q in qs.QUERIES if q.cg):
            lowered = q.cypher.lower()
            assert "load csv" not in lowered, q.name
            assert "udf." not in lowered, q.name

    def test_tmp_pool_outlasts_the_widest_span(self):
        """A destructive cg query runs up to MAX_SPAN + n1 times. Running dry
        does not fail loudly — it quietly measures a no-op and halves the
        reported cost — so the pool must be bigger than the widest span."""
        pool_stmt = next(s for s in callgrind.CG_SETUP if ":Tmp" in s)
        # "UNWIND range(0, 4999) AS i CREATE (:Tmp {x: i})"
        upper = int(pool_stmt.split("range(0, ")[1].split(")")[0])
        assert upper + 1 > callgrind.MAX_SPAN


def _db_indexes_reply(status: str) -> str:
    """What `redis-cli --no-raw` prints for INDEX_STATUS_QUERY with one index."""
    return (
        '1) 1) "status"\n'
        f'2) 1) 1) "{status}"\n'
        '3) 1) "Cached execution: 0"\n'
        '   2) "Query internal execution time: 0.120 milliseconds"\n'
        '   3) "Graph version: 3"\n'
    )


BUILDING = _db_indexes_reply("[Indexing] 0/1000: UNDER CONSTRUCTION")
READY = _db_indexes_reply("OPERATIONAL")
NO_INDEX = (
    '1) 1) "status"\n'
    "2) (empty array)\n"
    '3) 1) "Cached execution: 0"\n'
    '   2) "Query internal execution time: 0.120 milliseconds"\n'
    '   3) "Graph version: 1"\n'
)


class TestCallgrindSetupWaitsForIndexes:
    """CREATE INDEX returns while the index still builds on a background thread,
    and a query planned before it finishes does not use it: CG_SETUP's ring build
    then scans 1000x1000, in whichever run of a differenced pair the race went
    that way. Run 49351352167 lost seven rows to it."""

    @staticmethod
    def runner_sending(tmp_path: Path, replies: list[str]) -> tuple[callgrind.Runner, list[str]]:
        runner = callgrind.Runner(module=Path("module.so"), port=0, outdir=tmp_path)
        sent: list[str] = []
        status = iter(replies)

        def cli(*args: str, check: bool = True, timeout: int = 1800) -> str:
            sent.append(args[-1])
            return next(status) if args[-1] == callgrind.INDEX_STATUS_QUERY else ""

        runner._cli = cli
        return runner, sent

    def test_the_next_statement_waits_until_the_index_is_operational(self, tmp_path, monkeypatch):
        monkeypatch.setattr(callgrind.time, "sleep", lambda _seconds: None)
        runner, sent = self.runner_sending(tmp_path, [BUILDING, BUILDING, READY])

        runner._build_graph()

        create_index = next(i for i, s in enumerate(callgrind.CG_SETUP) if "CREATE INDEX" in s)
        poll = callgrind.INDEX_STATUS_QUERY
        expected = [
            *callgrind.CG_SETUP[: create_index + 1],
            poll,
            poll,
            poll,
            *callgrind.CG_SETUP[create_index + 1 :],
        ]
        assert sent == expected

    def test_a_reply_with_no_index_is_skipped_not_waited_on(self, tmp_path, monkeypatch):
        monkeypatch.setattr(callgrind.time, "sleep", lambda _seconds: None)
        runner, sent = self.runner_sending(tmp_path, [NO_INDEX])

        with pytest.raises(callgrind.Skipped, match="no index"):
            runner._build_graph()
        assert sent.count(callgrind.INDEX_STATUS_QUERY) == 1

    def test_a_build_that_never_finishes_is_skipped_at_the_deadline(self, tmp_path, monkeypatch):
        monkeypatch.setattr(callgrind.time, "sleep", lambda _seconds: None)
        monkeypatch.setattr(callgrind, "INDEX_READY_TIMEOUT_SECONDS", 0)
        runner, sent = self.runner_sending(tmp_path, [BUILDING])

        with pytest.raises(callgrind.Skipped, match="still building"):
            runner._build_graph()
        assert sent.count(callgrind.INDEX_STATUS_QUERY) == 1
        assert not any("KNOWS" in s for s in sent)

    def test_a_measured_lifecycle_builds_the_graph_through_the_wait(self, tmp_path, monkeypatch):
        """`total` is what measures: its setup must be the one that waits."""
        monkeypatch.setattr(callgrind.time, "sleep", lambda _seconds: None)
        outdir = tmp_path / "cg"

        class Server:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                self.done = False

            def poll(self) -> int | None:
                return 0 if self.done else None

            def wait(self, timeout: float | None = None) -> int:
                (outdir / "callgrind.out.1").write_text("totals: 1234\n")
                self.done = True
                return 0

        monkeypatch.setattr(callgrind.subprocess, "Popen", Server)
        runner, sent = self.runner_sending(outdir, [BUILDING, READY])
        runner.outdir = outdir
        runner._wait_ready = lambda _server: None

        assert runner.total("RETURN 1", 10) == 1234
        ring = next(i for i, s in enumerate(sent) if "KNOWS" in s)
        assert sent[ring - 2 : ring] == [callgrind.INDEX_STATUS_QUERY] * 2

    @pytest.mark.parametrize(
        ("stmt", "creates"),
        [
            ("CREATE INDEX FOR (p:Person) ON (p.id)", True),
            ("create range index for (n:A) on (n.x)", True),
            ("CREATE FULLTEXT INDEX FOR (d:Doc) ON (d.t)", True),
            ("CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 2}", True),
            ("CALL db.idx.fulltext.createNodeIndex('Doc', 't')", True),
            ("DROP INDEX FOR (p:Person) ON (p.id)", False),
            ("CALL db.idx.fulltext.drop('Doc')", False),
            ("CREATE (:X {name: 'index'})", False),
        ],
    )
    def test_the_wait_follows_every_statement_that_creates_an_index(self, stmt, creates):
        assert bool(callgrind.CREATES_INDEX.search(stmt)) is creates


class TestSetup:
    def test_setup_is_non_empty_and_ordered(self):
        assert qs.SETUP
        # The Person index must be created before the ring build so the build is
        # index-driven rather than a 10000x10000 nested scan.
        idx = next(i for i, s in enumerate(qs.SETUP) if "CREATE INDEX FOR (p:Person)" in s)
        ring = next(i for i, s in enumerate(qs.SETUP) if "KNOWS" in s and "CREATE (a)-" in s)
        assert idx < ring

    def test_error_queries_are_triples_with_a_known_command(self):
        for name, command, cypher in qs.ERROR_QUERIES:
            assert name and cypher
            assert command in ("GRAPH.QUERY", "GRAPH.RO_QUERY")

    def test_csv_fixtures_are_named_and_non_empty(self):
        for name, body in qs.CSV_FILES.items():
            assert name.endswith(".csv")
            assert body.strip()

    def test_concurrent_and_raw_rows_stay_out_of_callgrind(self):
        """callgrind drives one client through the Cypher text, so it can run
        neither a multi-client row nor a raw command."""
        for q in qs.QUERIES:
            if q.clients != 1 or q.raw:
                assert not q.cg, q.name

    def test_raw_rows_name_the_graph(self):
        for q in (q for q in qs.QUERIES if q.raw):
            # The graph is the second argument, as a substring rather than the
            # whole element: a row may name a graph derived from the
            # benchmark's own (`{graph}_narrow`).
            assert "{graph}" in q.raw[1], q.name
