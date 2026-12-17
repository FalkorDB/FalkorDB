from common import *
from packaging.version import Version

GRAPH_ID = "slowlog_test"

# Rows behind every populate_slowlog entry. The queries that have to out-rank
# those entries are sized as a multiple of it rather than as a literal of their
# own: #2628 raised the populate size tenfold without touching them, which
# quietly took away most of their margin.
POPULATE_ROWS = 2_500_000
DISPLACER_ROWS = POPULATE_ROWS * 10


def slow_query(rows, divisor):
    # Every query here that is ranked against a populate_slowlog entry has this
    # one shape, so which of the two is slower comes down to row count, not to
    # how coverage instrumentation or an engine optimization treats two
    # different expression paths. Kept on one line and short: redis truncates
    # slowlog arguments at 128 bytes, and test01 matches its command in full.
    return f"UNWIND range(0, {rows}) AS x WITH x WHERE x % {divisor} = 0 RETURN count(x)"


class testSlowLog():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.redis_con = cls.env.getConnection()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def populate_slowlog(self, n):
        # Adds n - 1 distinct entries, one query at a time.
        #
        # These used to be issued concurrently, which is what made test01 and
        # test06 flaky (#1896). An entry records the query's own wall-clock
        # latency, so queries that compete for the same cores also record the
        # contention: under coverage-flow the entries left behind read 3-5s
        # each, many times what the same queries take one at a time. The
        # queries that must then displace them run alone, so whether they could
        # depended on how much the runner inflated the entries, not on how big
        # the displacing query was. Nothing in this file asserts on concurrent
        # behaviour.
        #
        # POPULATE_ROWS keeps each entry an order of magnitude past the
        # slowlog's 10ms floor (MIN_LATENCY_MS in src/slow_log.rs).
        # range(0, 250000) dropped below it once `WHERE x % i = 0` moved onto
        # the columnar expression path, and the entries silently stopped being
        # logged.
        for i in range(1, n):
            self.graph.query(slow_query(POPULATE_ROWS, i))

    def test01_slowlog(self):
        # Slowlog should fail when graph doesn't exists
        try:
            slowlog = self.redis_con.execute_command("GRAPH.SLOWLOG", "NONE_EXISTING_GRAPH")
        except ResponseError as e:
            assert "Invalid graph operation on empty key" in str(e)

        # issue the same query twice
        # the range is sized to run an order of magnitude past the slowlog's
        # 10ms floor (SLOW_LOG_MIN_REQ_LATENCY). range(0, 500000) used to sit
        # right on it — ~12ms cold but ~7.9ms once warm, and 8.8-13.8ms under
        # the load `--parallelism` creates — so whether the entry got logged
        # at all was a coin flip. range(0, 5000000) measures 70-84ms.
        q = "UNWIND range (0, 5000000) AS x RETURN max(x)"
        self.graph.query(q)
        self.graph.query(q)

        # slow log should contain a single entry, no duplicates
        slowlog = self.graph.slowlog()
        assert len(slowlog) == 1

        # saturate slowlog
        self.populate_slowlog(20)
        A = self.graph.slowlog()
        B = self.graph.slowlog()

        # calling slowlog multiple times should preduce the same result
        assert A == B
        assert len(A) == 10

        server = self.redis_con.info("Server")
        if Version(server["redis_version"]) < Version("6.2.0"):
            # redis < 6.2.0 not support slowlog time measure
            return

        # Issue a long running query, this should replace an existing entry in
        # the slowlog.
        #
        # It evicts the fastest retained entry, so it has to be slower than
        # that one. Same shape as the populate_slowlog queries (including their
        # heaviest divisor, 1) at ten times the rows, so the margin is the row
        # ratio.
        q = slow_query(DISPLACER_ROWS, 1)

        self.graph.query(q)
        B = self.graph.slowlog()

        assert A != B

        # get redis slowlog
        slowlog = self.redis_con.slowlog_get()
        slowlog_commands = [log["command"].decode('ascii') for log in slowlog]

        # validate the command added to redis slowlog
        assert len(slowlog) > 0
        assert f"GRAPH.QUERY slowlog_test {q} --compact" in slowlog_commands

    def test02_slowlog_reset(self):
        # reset none existing slowlog
        try:
            slowlog = self.redis_con.execute_command("GRAPH.SLOWLOG", "NONE_EXISTING_GRAPH", "RESET")
        except ResponseError as e:
            assert "Invalid graph operation on empty key" in str(e)

        # issue an unknown slowlog sub command
        try:
            slowlog = self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "UNKNOW_SUB_CMD")
        except ResponseError as e:
            assert "Unknown subcommand" in str(e)

        # populate slowlog
        # 20 already saturates the 10-entry log; with populate_slowlog serial,
        # every query past that only adds wall time.
        self.populate_slowlog(20)
        slowlog = self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID)
        assert len(slowlog) > 0

        # clear slowlog
        # make sure there's no harm in double reseting
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        # expecting an empty slowlog
        slowlog = self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID)
        assert len(slowlog) == 0

        # make sure slowlog repopulates after RESET
        self.populate_slowlog(20)
        slowlog = self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID)
        assert len(slowlog) > 0

    def test03_cap_entry(self):
        # make sure slowlog entries are capped

        # clear slowlog
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        #-----------------------------------------------------------------------
        # truncated query
        #-----------------------------------------------------------------------

        # NOTE: the query body must be heavy enough to deterministically exceed
        # the slowlog MIN_LATENCY_MS (10ms) threshold even on a fast engine /
        # under coverage. A single UNWIND range(0, 200000) dropped below 10ms
        # once the engine got faster, leaving the slowlog empty. This is only
        # measured against that fixed floor, never ranked against another
        # entry, so unlike test01 and test06 it does not need slow_query().
        long_string = 'a' * 4000
        query = f"WITH '{long_string}' AS str UNWIND range(0, 2500) AS i UNWIND range(0, 2500) AS j WITH i, j WHERE i > 0 AND j < 500 RETURN SUM(i + j)"
        self.graph.query(query)

        slowlog = self.graph.slowlog()
        entry = slowlog[0]
        cmd     = entry[1]
        q       = entry[2]
        latency = entry[3]
        params  = entry[4]

        assert cmd == "GRAPH.QUERY"
        assert params == None

        # reported query should be truncated
        assert "..." in q
        assert len(q) < len(query)

        #-----------------------------------------------------------------------
        # truncated params
        #-----------------------------------------------------------------------

        # clear slowlog
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        query = "WITH $long_string AS str UNWIND range(0, 2500) AS i UNWIND range(0, 2500) AS j WITH i, j WHERE i > 0 AND j < 500 RETURN SUM(i + j)"
        self.graph.query(query, {'long_string': long_string})

        slowlog = self.graph.slowlog()
        entry = slowlog[0]
        cmd     = entry[1]
        q       = entry[2]
        latency = entry[3]
        params  = entry[4]

        assert cmd == "GRAPH.QUERY"
        assert query == q
        assert "..." in params

        # reported param should be truncated
        assert len(params) < len(long_string)

        #-----------------------------------------------------------------------
        # truncated query & params
        #-----------------------------------------------------------------------

        # clear slowlog
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        query = f"WITH $long_string as long_param, '{long_string}' AS long_string UNWIND range(0, 2500) AS i UNWIND range(0, 2500) AS j WITH i, j WHERE i > 0 AND j < 500 RETURN SUM(i + j)"
        self.graph.query(query, {'long_string': long_string})

        slowlog = self.graph.slowlog()
        entry = slowlog[0]
        cmd     = entry[1]
        q       = entry[2]
        latency = entry[3]
        params  = entry[4]

        assert cmd == "GRAPH.QUERY"

        # reported query should be truncated
        assert "..." in q
        assert len(q) < len(query)

        # reported param should be truncated
        assert "..." in params
        assert len(params) < len(long_string)

    def test04_same_query_diff_params(self):
        # make sure no new entries are added when the query remains the same
        # but the params change

        # clear slowlog
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        # $i drives how many rows the second UNWIND produces, so the same query
        # TEXT (one slowlog entry) does ~10x the work on the second run below.
        # The entry's params are only refreshed on a strictly greater latency
        # (slow_log.rs MIN_LATENCY_MS path; C's slow_log.c returns early when
        # latency <= existing), so run 2 must be the slower of the two. The
        # previous body differed by only ~31ms on a ~400ms baseline and lost
        # that ordering to scheduling noise under --parallelism, failing ~1 run
        # in 12; this pair keeps a ~700ms gap even on a fully loaded machine.
        query = "UNWIND range(0, 500000) AS x UNWIND range(0, $i) AS y RETURN SUM(x + y)"
        self.graph.query(query, {'i': 4})

        slowlog = self.graph.slowlog()
        assert len(slowlog) == 1

        entry = slowlog[0]
        q0 = entry[2]
        latency0 = entry[3]
        p0 = entry[4]

        # re-issue the same query but with different params
        query = "UNWIND range(0, 500000) AS x UNWIND range(0, $i) AS y RETURN SUM(x + y)"
        self.graph.query(query, {'i': 49})

        slowlog = self.graph.slowlog()
        assert len(slowlog) == 1

        entry = slowlog[0]
        q1 = entry[2]
        latency1 = entry[3]
        p1 = entry[4]

        # expecting the same query
        assert q0 == q1

        # expecting params to update
        assert p0 != p1
        assert '49' in p1

    def test_separate_params_are_redacted(self):
        key = "slowlog_separate_params"
        query = "UNWIND range(0, 5000000) AS x RETURN max(x) + $offset"
        self.redis_con.execute_command("GRAPH.QUERY", key, query, "PARAMS", 1, "offset", "123")
        assert [(entry[2], entry[4]) for entry in self.db.select_graph(key).slowlog()] == [
            (query, "PARAMS [redacted]")
        ]

    def test05_fast_queries(self):
        # make sure fast queries do not enter the slowlog

        # clear slowlog
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        # query too fast for slowlog
        q = "RETURN 1"
        self.graph.query(q)

        slowlog = self.graph.slowlog()
        assert len(slowlog) == 0

    def test06_force_replace(self):
        # make sure slowlog entries get replcaed

        # clear slowlog
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        # fill slowlog
        self.populate_slowlog(20)
        entries = self.graph.slowlog()

        # expecting 10 entries
        assert len(entries) == 10

        # issue 2 slower queries
        # expecting to have them replace existing entries
        #
        # q1 evicts whichever entry is the fastest once q0 is in, and that has
        # to be a populate_slowlog entry rather than q0, so both are sized from
        # DISPLACER_ROWS the way test01's query is. The divisors differ only to
        # make the two query texts distinct, since the slowlog keys on text.
        q0 = slow_query(DISPLACER_ROWS, 2)
        self.graph.query(q0)

        q1 = slow_query(DISPLACER_ROWS, 3)
        self.graph.query(q1)

        entries = self.graph.slowlog()

        # expecting 10 entries
        assert len(entries) == 10

        # make sure both q0 & q1 are in entries
        queries = [entry[2] for entry in entries]
        assert q0 in queries
        assert q1 in queries

    def test07_truncate_on_char_boundary(self):
        # A query or parameter longer than the slowlog's 2048-byte cap, with a
        # multi-byte character straddling byte 2048, used to panic the server
        # (the cut landed inside the character, #3233). C stores the first
        # 2048 bytes even if that splits the character; we keep whole
        # characters, so the stored text stays valid UTF-8.
        STR_MAX_LEN = 2048
        body = "UNWIND range(1, 2000000) AS x WITH x WHERE x < 0 RETURN count(x)"

        # make sure the graph key exists, so RESET works when run on its own
        self.graph.query("RETURN 1")

        for c in ['é', '€', '😀']:
            self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

            # query text: `c` occupies bytes 2047.. of the query
            head = f"{body} AS n, '"
            query = head + 'a' * (STR_MAX_LEN - 1 - len(head)) + c + "'"
            self.graph.query(query)

            # parameters: `c` occupies bytes 2047.. of the CYPHER prefix
            head = "CYPHER p='"
            params = head + 'b' * (STR_MAX_LEN - 1 - len(head)) + c + "'"
            self.redis_con.execute_command("GRAPH.QUERY", GRAPH_ID,
                                           f"{params} {body}")

            # server survived and logged both, cut before the character
            assert self.redis_con.ping()
            entries = self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID)
            assert len(entries) == 2

            logged = {e[2]: e[4] for e in entries}
            assert query[:STR_MAX_LEN - 1] + "..." in logged
            assert logged[body] == params[:STR_MAX_LEN - 1] + "..."

    def test08_update_refreshes_min_latency(self):
        # Re-running a logged query slower updates its entry in place. That
        # update used to leave the log's cached minimum latency stale (#3442):
        # once the log was full, a query faster than every retained entry
        # passed the admission check against the stale minimum and evicted a
        # slower one. C recomputes the minimum on the update path too.

        # make sure the graph key exists, so RESET works when run on its own
        self.graph.query("RETURN 1")
        self.redis_con.execute_command("GRAPH.SLOWLOG", GRAPH_ID, "RESET")

        # Each tier is 4x the rows of the one below it, so the latency order
        # Q1 < Q11 < Q2..Q10 < Q1-again holds with a 4x margin.
        rows = 1_000_000

        # Q1: the fastest entry, and so the log's cached minimum.
        q1 = "UNWIND range(0, $n) AS x WITH x WHERE x % 1 = 0 RETURN count(x)"
        self.graph.query(q1, {'n': rows})

        # Q2..Q10 fill the log.
        for d in range(2, 11):
            self.graph.query(slow_query(rows * 16, d))
        assert len(self.graph.slowlog()) == 10

        # Q1 again, now the slowest: its entry is updated in place, and the
        # true minimum moves up to the fastest of Q2..Q10.
        self.graph.query(q1, {'n': rows * 64})

        # Q11 is slower than Q1 was but faster than every retained entry: it
        # must be rejected rather than evict one of Q2..Q10.
        q11 = slow_query(rows * 4, 1)
        self.graph.query(q11)

        queries = [entry[2] for entry in self.graph.slowlog()]
        assert len(queries) == 10
        assert q11 not in queries
        assert q1 in queries
        for d in range(2, 11):
            assert slow_query(rows * 16, d) in queries
