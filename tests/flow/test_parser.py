from common import *
from checked_query import delete_graph, query, query_exception

GRAPH_ID = "parser"

class testParser(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def teardown_method(self):
        self.graph.delete()
    
    def test_multiple_single_line_comments(self):
        q = """
        MATCH (n:N)
        WHERE n.name IN ['A', 'B', 'C' ]
        WITH n AS n, collect(n.v) AS vs
        // first comment
        CALL {
            WITH n, vs
            // second comment
            WITH n AS n, vs AS vs, n.z + n.k AS zk
            UNWIND vs AS v
            RETURN
            count (DISTINCT n.x) AS x
        }

        // Third comment
        RETURN
            1 AS one,
            2 AS two
        ORDER BY x
        LIMIT 100

        // Fourth comment
        UNION ALL

        MATCH (n:N)
        WHERE n.name IN ['A', 'B', 'C' ]
        WITH n AS n, collect(n.v) AS vs
        CALL {
            WITH n, vs
            WITH n AS n, vs AS vs, n.z + n.k AS zk
            UNWIND vs AS v
            RETURN
            count (DISTINCT n.x) AS x
        }

        RETURN
            1 AS one,
            2 AS two
        ORDER BY x
        LIMIT 100
        """
        self.graph.query(q)

        # make sure graph.query ran without raising exception
        assert True

    def test_multiple_multi_line_comments(self):
        q = """
        MATCH (n:N)
        WHERE n.name IN ['A', 'B', 'C' ]
        WITH n AS n, collect(n.v) AS vs
        /* first comment */
        CALL {
            WITH n, vs
            /* second comment

               continue
            */
            WITH n AS n, vs AS vs, n.z + n.k AS zk
            UNWIND vs AS v
            RETURN
            count (DISTINCT n.x) AS x
        }

        /* Third comment   */
        RETURN
            1 AS one,
            2 AS two
        ORDER BY x
        LIMIT 100

        /*Fourth comment*/
        UNION ALL

        MATCH (n:N)
        WHERE n.name IN ['A', 'B', 'C' ]
        WITH n AS n, collect(n.v) AS vs
        CALL {
            WITH n, vs
            WITH n AS n, vs AS vs, n.z + n.k AS zk
            UNWIND vs AS v
            RETURN
            count (DISTINCT n.x) AS x
        }

        RETURN
            1 AS one,
            2 AS two
        ORDER BY x
        LIMIT 100
        """
        self.graph.query(q)

        # make sure graph.query ran without raising exception
        assert True

    def test_complex(self):
        q = """
            MATCH (b:B)
            WHERE b.rn IN [
              'A','Ai','Cl','Co','Cod','K',
              's','sr'
            ]
            MATCH (b)-[:H]->(c:C)
            WHERE c.t >= '2026-01-01' AND c.t <= '2026-02-19'
            WITH b.rn AS ro, collect(c) AS cs

            // First comment
            CALL {
              WITH ro, cs
              UNWIND cs AS cc
              RETURN
                count(DISTINCT cc.h)            AS tc,
                coalesce(sum(cc.la), 0)         AS tla,
                coalesce(sum(cc.ld), 0)         AS tld,
                coalesce(sum(CASE WHEN cc.im = true THEN 1 ELSE 0 END), 0) AS cmt
            }

            CALL {
              WITH ro, cs
              UNWIND cs AS cc
              WITH ro, substring(cc.t,0,10) AS day, count(DISTINCT cc.h) AS cod
              ORDER BY day
              RETURN collect({day: day, count: cod}) AS cpd
            }

            CALL {
              WITH ro, cs
              UNWIND cs AS cc
              WITH ro,
                   substring(cc.t,0,4) AS year,
                   toInteger(substring(cc.t,5,2)) AS mo,
                   toInteger(substring(cc.t,8,2)) AS di,
                   cc
              // second comment
              WITH ro, year, di +
                CASE mo
                  WHEN 1 THEN 0 WHEN 2 THEN 31 WHEN 3 THEN 59 WHEN 4 THEN 90 WHEN 5 THEN 120 WHEN 6 THEN 151
                  WHEN 7 THEN 181 WHEN 8 THEN 212 WHEN 9 THEN 243 WHEN 10 THEN 273 WHEN 11 THEN 304 WHEN 12 THEN 334 END
                AS doy, cc
              WITH ro, year, toInteger((doy - 1) / 7) + 1 AS wn, cc
              WITH ro, year + '-W' + toString(wn) AS wl, count(DISTINCT cc.h) AS ciw
              ORDER BY wl
              RETURN collect({week: wl, count: ciw}) AS cpw
            }

            CALL {
              WITH ro, cs
              UNWIND cs AS cc
              WITH ro, substring(cc.t,0,10) AS day, count(DISTINCT cc.h) AS cod
              ORDER BY cod DESC, day ASC
              LIMIT 5
              RETURN collect({day: day, count: cod}) AS tds
            }

            CALL {
              WITH ro, cs
              UNWIND cs AS cc
              WITH ro,
                   substring(cc.t,0,4) AS year,
                   toInteger(substring(cc.t,5,2)) AS mo,
                   toInteger(substring(cc.t,8,2)) AS di,
                   cc
              WITH ro, year, di +
                CASE mo
                  WHEN 1 THEN 0 WHEN 2 THEN 31 WHEN 3 THEN 59 WHEN 4 THEN 90 WHEN 5 THEN 120 WHEN 6 THEN 151
                  WHEN 7 THEN 181 WHEN 8 THEN 212 WHEN 9 THEN 243 WHEN 10 THEN 273 WHEN 11 THEN 304 WHEN 12 THEN 334 END
                AS doy, cc
              WITH ro, year, toInteger((doy - 1) / 7) + 1 AS wn, cc
              WITH ro, year + '-W' + toString(wn) AS wl, count(DISTINCT cc.h) AS ciw
              ORDER BY ciw DESC, wl ASC
              LIMIT 5
              RETURN collect({week: wl, count: ciw}) AS tw
            }

            // Third comment
            RETURN
              ro                                   AS rn,
              tc,
              cpw                                  AS cpw,     // some comment of {a, b}
              cpd                                  AS cpd,     // diff comment {b, a}
              cmt,
              CASE WHEN tc = 0 THEN 0 ELSE toFloat(cmt) / toFloat(tc) END AS mrt,
              tla,
              tld,
              CASE WHEN tc = 0 THEN 0 ELSE toFloat(tla) / toFloat(tc) END AS aldpc,
              CASE WHEN tc = 0 THEN 0 ELSE toFloat(tld) / toFloat(tc) END AS aldp,
              tds,
              tw
            ORDER BY rn
            LIMIT 100

            // UNION wordings
            UNION ALL

            MATCH (ba:B)
            WHERE ba.rn IN [
              'A','Ai','Cl','Co','Cod','K',
              's','sr'
            ]
            MATCH (ba)-[:H]->(lac:C)
            WHERE lac.t >= '2026-01-01' AND lac.t <= '2026-02-19'
            WITH collect(lac) AS cs

            CALL {
              WITH cs
              UNWIND cs AS cc
              RETURN
                count(DISTINCT cc.h)             AS tc,
                coalesce(sum(cc.la), 0)          AS tla,
                coalesce(sum(cc.ld), 0)          AS tld,
                coalesce(sum(CASE WHEN cc.im = true THEN 1 ELSE 0 END), 0) AS cmt
            }

            CALL {
              WITH cs
              UNWIND cs AS cc
              WITH substring(cc.t,0,10) AS day, count(DISTINCT cc.h) AS cod
              ORDER BY day
              RETURN collect({day: day, count: cod}) AS cpd
            }

            CALL {
              WITH cs
              UNWIND cs AS cc
              WITH substring(cc.t,0,4) AS year,
                   toInteger(substring(cc.t,5,2)) AS mo,
                   toInteger(substring(cc.t,8,2)) AS di,
                   cc
              WITH year, di +
                CASE mo
                  WHEN 1 THEN 0 WHEN 2 THEN 31 WHEN 3 THEN 59 WHEN 4 THEN 90 WHEN 5 THEN 120 WHEN 6 THEN 151
                  WHEN 7 THEN 181 WHEN 8 THEN 212 WHEN 9 THEN 243 WHEN 10 THEN 273 WHEN 11 THEN 304 WHEN 12 THEN 334 END
                AS doy, cc
              WITH year, toInteger((doy - 1) / 7) + 1 AS wn, cc
              WITH year + '-W' + toString(wn) AS wl, count(DISTINCT cc.h) AS ciw
              ORDER BY wl
              RETURN collect({week: wl, count: ciw}) AS cpw
            }

            CALL {
              WITH cs
              UNWIND cs AS cc
              WITH substring(cc.t,0,10) AS day, count(DISTINCT cc.h) AS cod
              ORDER BY cod DESC, day ASC
              LIMIT 5
              RETURN collect({day: day, count: cod}) AS tds
            }

            CALL {
              WITH cs
              UNWIND cs AS cc
              WITH substring(cc.t,0,4) AS year,
                   toInteger(substring(cc.t,5,2)) AS mo,
                   toInteger(substring(cc.t,8,2)) AS di,
                   cc
              WITH year, di +
                CASE mo
                  WHEN 1 THEN 0 WHEN 2 THEN 31 WHEN 3 THEN 59 WHEN 4 THEN 90 WHEN 5 THEN 120 WHEN 6 THEN 151
                  WHEN 7 THEN 181 WHEN 8 THEN 212 WHEN 9 THEN 243 WHEN 10 THEN 273 WHEN 11 THEN 304 WHEN 12 THEN 334 END
                AS doy, cc
              WITH year, toInteger((doy - 1) / 7) + 1 AS wn, cc
              WITH year + '-W' + toString(wn) AS wl, count(DISTINCT cc.h) AS ciw
              ORDER BY ciw DESC, wl ASC
              LIMIT 5
              RETURN collect({week: wl, count: ciw}) AS tw
            }

            RETURN
              'ALL_REPOS'                           AS rn,
              tc,
              cpw                                   AS cpw,
              cpd                                   AS cpd,
              cmt,
              CASE WHEN tc = 0 THEN 0 ELSE toFloat(cmt) / toFloat(tc) END AS mrt,
              tla,
              tld,
              CASE WHEN tc = 0 THEN 0 ELSE toFloat(tla) / toFloat(tc) END AS aldpc,
              CASE WHEN tc = 0 THEN 0 ELSE toFloat(tld) / toFloat(tc) END AS aldp,
              tds,
              tw
            LIMIT 1
        """
        self.graph.query(q)

        # make sure graph.query ran without raising exception
        assert True

    def test_midway_comment(self):
        q = """
        MATCH /**/ (n)
        MATCH /* another match*/ (n)-[]->(m)
        /* projections
        ahead
        */
        RETURN n, m
        """
        self.graph.query(q)

        # make sure graph.query ran without raising exception
        assert True

        q = """
        MATCH (n) // oops -[]->(m)
        MATCH (n)-/*intresting*/[]->(m)
        RETURN n, m
        """

        try:
            self.graph.query(q)
        except:
            pass

    def test_just_comment(self):
        # create graph
        self.graph.query("RETURN 1")

        queries = ["/**/", "//"]
        try:
            self.graph.query(q)
        except:
            pass


# Syntax and lexing edge cases checked through checked_query.query, which also runs every read on GRAPH.RO_QUERY and GRAPH.RECORD and compares the results.
class testParserEdgeCases(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph("parser_edge_cases")

    def setup_method(self):
        delete_graph(self.db, self.graph)

    def test_syntax_outside_the_grammar_is_rejected(self):
        # Each of these used to parse and run.
        query_exception(self.graph, "RETURN abs(-1,)", "Invalid input")
        query_exception(self.graph, "MATCH MATCH (n) RETURN n", "Invalid input")
        query_exception(self.graph, "LOAD CSV WITH FROM 'file://x.csv' AS r RETURN r", "Invalid input")
        query(self.graph, "CREATE (:SetBracket {x: 1})", write=True)
        query_exception(self.graph, "MATCH (n:SetBracket) SET [n).x = 5", "Invalid input")
        query_exception(self.graph, "MATCH (n:SetBracket) REMOVE [n).x", "Invalid input")
        res = query(self.graph, "MATCH (n:SetBracket) RETURN n.x")
        assert res.result_set == [[1]]
        query(self.graph, "MATCH (n:SetBracket) DELETE n", write=True)

    def test_predicates_after_is_null(self):
        res = query(self.graph, "RETURN 1 IS NULL IN [false], 1 IS NOT NULL = true, null IS NULL IS NOT NULL")
        assert res.result_set == [[True, True, True]]

    def test_parentheses(self):
        lparen = "(" * 10000
        rparen = ")" * 10000
        res = query(self.graph, f"RETURN {lparen}1{rparen}")
        assert res.result_set == [[1]]

    def test_literal_lexing_matches_c(self):
        # Lexer and literal cases that differed from the C implementation (#2909).
        assert query(self.graph, "UNWIND [1, 2] AS x\r\nRETURN x").result_set == [[1], [2]]
        assert query(self.graph, "RETURN 0e5, 0E1, 0e-2").result_set == [[0.0, 0.0, 0.0]]
        assert query(self.graph, "RETURN -0x08000000000000000").result_set == [
            [-9223372036854775808]
        ]
        query_exception(self.graph, "RETURN 9223372036854775808.x", "Integer overflow")
        query_exception(self.graph, "RETURN 9223372036854775808[0]", "Integer overflow")
        query_exception(self.graph, "RETURN '\\u+041'", "Invalid unicode escape")

    def test_block_comments(self):
        # A block comment ends at the first `*/`, not at the first `/` (#2901).
        assert query(self.graph, "RETURN 5 /* a/ -1 //*/").result_set == [[5]]
        assert query(self.graph, "RETURN 1 /* a/b */ + 1").result_set == [[2]]
        # A lone `/` is division, and an unterminated `/*` is not a comment.
        query_exception(self.graph, "RETURN 1 /", "Invalid input")
        query_exception(self.graph, "RETURN 1 /* never closed", "Invalid input")
