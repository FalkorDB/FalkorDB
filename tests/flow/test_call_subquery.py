from common import *
from collections import OrderedDict
from index_utils import create_node_range_index
from execution_plan_util import locate_operation, count_operation
from checked_query import delete_graph, query, query_exception

GRAPH_ID = "call_subquery"

def _assert_subquery_contains_single(plan: ExecutionPlan, operation_name: str, env):
    """Asserts that the plan contains a single operation with name
    `operation_name`."""
    assert count_operation(plan.structured_plan, operation_name) == 1

class testCallSubqueryFlow():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

        # create the graph, empty: deleting or explaining on a graph that does
        # not exist is an error, and any test may be the first one to run
        cls.graph.query("RETURN 1")

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("call_subquery_optional_match_filters")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def _start_with_raz_nodes(self, *values):
        """Replace the graph with one that holds a node
        (:N {name: 'Raz', v: value}) for each of `values`, created in the order
        given. Pass the values out of order, so that a query that loses its
        ORDER BY fails the test."""

        self.graph.delete()
        for value in values:
            self.graph.query(f"CREATE (:N {{name: 'Raz', v: {value}}})")

    def _start_with_n_nodes_and_r_paths(self):
        """Replace the graph with one that holds
        - six `N` nodes: three with `v` 1, three without `v`
        - three `R` relationships, two of them forming a path of length 2
        - nodes that are not `N`: two `M` without `v`, one `M` with `v` 1 and
          one without a label
        The first `N` node created has a `v`, so creation order is not the
        order by `v`."""

        self.graph.delete()
        self.graph.query("CREATE (:N {v: 1}), ()")
        self.graph.query("CREATE (:N)-[:R]->(:M), (:N)-[:R]->(:N)-[:R]->(:M)")
        self.graph.query("""CREATE (:N {v: 1}), (:M {v: 1, created: true}),
                                   (:N {id: 1, v: 1})""")

    def get_res_and_assertEquals(self, query, expected_result):
        """Run the query and assert the result set is as expected"""

        actual_result = self.graph.query(query)
        assert actual_result.result_set == expected_result
        return actual_result

    def expect_error(self, query, expected_err_msg):
        """Run the query and expect an error that contains the given message"""

        try:
            self.graph.query(query)
            assert(False)
        except redis.ResponseError as e:
            assert expected_err_msg in str(e)

    def test01_test_validations(self):
        """Make sure we fail on invalid queries"""

        import_error = "WITH imports in CALL {} must consist of only simple references to outside variables"
        match_after_updating = "A WITH clause is required to introduce MATCH after an updating clause"
        union_column_name_error = "All sub queries in a UNION must have the same column names."
        queries_errors = [
            ("WITH 1 AS a CALL {WITH a+1 AS b RETURN b} RETURN b", import_error),
            ("WITH {a: 1} AS map CALL {WITH map.a AS b RETURN b} RETURN b", import_error),
            ("WITH [1, 2, 3] AS list CALL {WITH list[0] AS b RETURN b} RETURN b", import_error),
            ("WITH 'RAZ' AS str CALL {WITH toUpper(str) AS b RETURN b} RETURN b", import_error),
            ("WITH 1 AS a CALL {WITH a AS b RETURN b} RETURN b", import_error),
            ("WITH 1 AS a CALL {WITH a LIMIT 5 RETURN a} RETURN a", import_error),
            ("WITH 1 AS a CALL {WITH a ORDER BY a.v RETURN a} RETURN a", import_error),
            ("WITH 1 AS a CALL {WITH a WHERE a > 5 RETURN a} RETURN a", import_error),
            ("WITH 1 AS a CALL {WITH a SKIP 5 RETURN a} RETURN a", import_error),
            ("WITH true AS a CALL {WITH NOT(a) AS b RETURN b} RETURN b", import_error),
            ("CALL {CREATE (n:N) MATCH (n:N) RETURN n} RETURN 1", match_after_updating),
            ("WITH 1 AS a CALL {WITH a CREATE (n:N) MATCH (n:N) RETURN n} RETURN a", match_after_updating),
            ("CALL {MATCH (n:N) CREATE (n:N2)} RETURN 1 ", "The bound variable 'n' can't be redeclared in a CREATE clause"),
            ("MATCH (n) CALL {WITH n AS n1 RETURN n1 UNION WITH n RETURN n1} RETURN n, n1", import_error),
            ("MATCH (n) CALL {WITH n RETURN n AS n1 UNION WITH n AS n1 RETURN n1} RETURN n, n1", import_error),
            ("CALL {RETURN 1 AS one UNION RETURN 2 AS two} RETURN 1", union_column_name_error),
            ("MATCH (n) CALL {RETURN 1 AS one UNION RETURN 2 AS two} RETURN 1", union_column_name_error)
        ]
        for query, err in queries_errors:
            self.expect_error(query, err)

        # invalid queries: import an undefined identifier
        queries = [
            # There is no variable 'a' to import from the outer scope
            """
            CALL {
                WITH a
                RETURN 1 AS one
            } 
            RETURN one
            """,
            # 'a' is not defined in the first `WITH`
            """
            WITH a
            CALL {
                WITH a 
                RETURN a AS b
            } 
            RETURN b
            """,
            # 'a' in the inner RETURN is not defined
            """
            MATCH (a:N)
            CALL {
                RETURN a.v AS INNERRETURN
            }
            RETURN 1
            """,
            # 'a' in the outer RETURN is not defined
            """
            CALL {
                MATCH (a:N)
                RETURN 1 as innerReturn
            }
            RETURN a
            """,
            # 'a' in inner RETURN is not defined
            """
            UNWIND [1, 2, 3, 4] AS a
            MATCH (n)
            CALL {
                WITH n
                RETURN a + 1
            }
            RETURN a + n.v
            """
        ]
        for query in queries:
            self.expect_error(query, "'a' not defined")

        # outer scope variables (bound) should not be returnable from the sq
        query = "MATCH (n:N) CALL {RETURN 1 AS n} RETURN n"
        self.expect_error(query, "Variable `n` already declared in outer scope")

        # a CALL {} after an updating clause requires a separating WITH
        query = "CREATE (n:N) CALL {RETURN 1} RETURN 1"
        self.expect_error(query,
            "A WITH clause is required to introduce CALL SUBQUERY after an \
updating clause.")

        # a query can not be terminated by a returning subquery
        query = "MATCH (n:N) CALL {WITH n CREATE (m:M {n: n.v}) RETURN m}"
        self.expect_error(query, "Query cannot conclude with a returning subquery \
(must be a RETURN clause, an update clause, a procedure call or a non-returning\
 subquery)")

    def test02_simple_scan_return(self):
        """Tests a simple scan and return subquery"""

        # the graph is empty
        # create a node
        res = self.graph.query("CREATE (n:N {name: 'Raz'})")
        assert res.nodes_created == 1

        # find and return a node via CALL {}
        res = self.graph.query(
            """CALL
                {
                    MATCH (n:N {name: 'Raz'})
                    RETURN n
                }
                RETURN n
            """
        )

        # one node should have been found
        assert len(res.result_set) == 1
        # node labels and props should match created node
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz'})

    def test03_filter_results(self):
        """Tests that no records return from the subquery for scans that found
        nothing."""

        # create one node with label `N` and prop `name` with val `Raz`
        self.graph.delete()
        self.graph.query("CREATE (n:N {name: 'Raz'})")

        # add the `v` property to the one node currently existing, with val 4
        res = self.graph.query("MATCH (n:N) SET n.v = 4")
        assert res.properties_set == 1

        # if a returning subquery doesn't return records, the input record is
        # not passed as well. Here, only one record should be returned
        res = self.graph.query(
            """
            CALL {
                UNWIND [1, 2, 3, 4] AS x
                MATCH (n:N {v: x})
                RETURN n
            }
            RETURN n
            """
        )

        # assert correctness of the result
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 4})

    def test04_reference_innerReturn_alias(self):
        """Tests that the outer scope can reference the returned projections
        from the subquery"""

        self._start_with_raz_nodes(4)

        res = self.graph.query(
            """
            UNWIND [1, 2, 3, 4] AS x
            MATCH (n)
            CALL {
                WITH n
                RETURN n.v as v
            }
            RETURN x + v AS ret ORDER BY ret ASC
            """
        )

        assert res.result_set == [[5], [6], [7], [8]]

        res = self.graph.query (
            """
            UNWIND range(1,4) AS i
            CALL {
                WITH i
                UNWIND range(1, 4) AS j
                WITH j WHERE j >= i
                RETURN count(1) AS v
            }
            RETURN i, v ORDER BY i ASC
            """
        )

        # assert results
        assert len(res.result_set) == 4
        for i in range(0, 4):
            assert res.result_set[i][0] == i + 1
            assert res.result_set[i][1] == 4 - i

    def test05_many_to_one_not_first(self):
        """Tests the case Call {} gets several records, and returns only one,
        that corresponds to a record that is not the first one it gets"""

        self._start_with_raz_nodes(4)

        # first input record to sq yields no records, next inputs do
        res = self.graph.query(
            """
            UNWIND ['Omer', 'Raz', 'Moshe'] as name
            CALL {
                WITH name
                MATCH (n:N {name: name})
                RETURN n
            }
            RETURN n
            """
        )
        # assert correctness of the result
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 4})

    def test06_one_to_many(self):
        """Tests the case Call {} changes the amount of records such that there
        are more output records than input"""

        res = self.graph.query(
            """
            WITH 1 as one
            CALL {
                UNWIND [1, 2] AS x
                RETURN x
            }
            RETURN x, one
            """
        )

        # validate the results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 1
        assert res.result_set[1][0] == 2
        assert res.result_set[1][1] == 1

        # more than one component in the outer loop
        res = self.graph.query(
            """
            UNWIND [1, 2, 3, 4] AS x
            CALL {
                UNWIND [1, 2] AS y
                RETURN y
            }
            RETURN x, y
            """
        )

        # assert results
        assert len(res.result_set) == 8
        for i in range(0, 4):
            for j in range(0, 2):
                assert res.result_set[i * 2 + j][0] == i + 1
                assert res.result_set[i * 2 + j][1] == j + 1

    def test07_optional_match(self):
        """Tests that OPTIONAL MATCH within the subquery works appropriately,
        i.e., passes records with empty columns in case no match was found"""

        self._start_with_raz_nodes(4)
        self.graph.query("CREATE (:N {name: 'Raz', v: 1})")

        res = self.graph.query(
            """
            CALL {
                UNWIND [1, 2, 3, 4] AS x
                OPTIONAL MATCH (n:N {v: x})
                RETURN n
            }
            RETURN n ORDER BY n.v ASC
            """
        )

        # validate the results
        assert len(res.result_set) == 4
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 1})
        assert res.result_set[1][0] == Node(labels='N', properties={'name': 'Raz', 'v': 4})
        assert res.result_set[2][0] is None
        assert res.result_set[3][0] is None

    def test08_filtering(self):
        """Tests filtering within the subquery"""

        self._start_with_raz_nodes(4, 1)

        # test filter using WHERE
        res = self.graph.query(
            """
            CALL {
                MATCH (n:N {v: 1})
                RETURN n
            }
            RETURN n
            """
        )

        # assert the correctness of the results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 1})

    def test09_simple_ret_eager(self):
        """Simple test for the eager and returning subquery case"""

        self._start_with_raz_nodes(4, 1)

        # execute a query with an eager operation and returning subquery inside
        res = self.graph.query(
            """
            CALL {
                MATCH (n:N)
                SET n.v = n.v + 1
                RETURN n
            }
            RETURN n ORDER BY n.v ASC
            """
        )

        # make sure the wanted actions occurred
        assert res.properties_set == 2
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz', 'v': 2})
        assert res.result_set[1][0] == Node(labels='N',
            properties={'name': 'Raz', 'v': 5})

        # import outer-scope aliases, reference them inside and outside the sq
        res = self.graph.query(
            """
            WITH 2 AS x
            CALL {
                WITH x
                MATCH (n:N {v: x})
                SET n.v = 2 * n.v
                RETURN n
            }
            RETURN n, x
            """
        )

        # make sure the wanted actions occurred
        assert res.properties_set == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 4})
        assert res.result_set[0][1] == 2

        # both updates are stored, not only returned
        self.get_res_and_assertEquals(
            "MATCH (n:N) RETURN n.v ORDER BY n.v ASC", [[4], [5]])

    # test FOREACH within CALL {} (updating (eager), returning)
    def test10_embedded_foreach(self):
        """Tests that FOREACH works properly when used inside a subquery"""

        self._start_with_raz_nodes(5, 4)

        res = self.graph.query(
            """
            CALL {
                MATCH (n:N)
                FOREACH (i in [1] |
                    SET n.v = n.v + 1
                )
                RETURN n
            }
            RETURN n ORDER BY n.v ASC
            """
        )

        # assert the correctness of the results
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 5})
        assert res.result_set[1][0] == Node(labels='N', properties={'name': 'Raz', 'v': 6})

        # Test with a non-returning subquery
        # Update properties using FOREACH in subquery
        self.graph.query(
            """
            CALL {
                MATCH (n:N)
                FOREACH (m in [n] |
                    MERGE (:TEMP {v: m.v})
                )
            }
            """
        )

        # assert the correctness of the results
        res = self.graph.query("MATCH (n:TEMP) RETURN n ORDER BY n.v ASC")
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='TEMP', properties={'v': 5})
        assert res.result_set[1][0] == Node(labels='TEMP', properties={'v': 6})

        # delete the nodes with label :TEMP
        res = self.graph.query("MATCH (n:TEMP) DELETE n")
        assert res.nodes_deleted == 2

        # FOREACH is first clause inside {}
        self.graph.query(
            """
            CALL {
                FOREACH (m in [1, 2] |
                    CREATE (:TEMP)
                )
            }
            """
        )

        # assert the correctness of the results
        res = self.graph.query("MATCH (n:TEMP) RETURN n ORDER BY n.v ASC")
        assert len(res.result_set) == 2

        # delete the nodes with label :TEMP
        res = self.graph.query("MATCH (n:TEMP) DELETE n")
        assert res.nodes_deleted == 2

        # tests that `FOREACH` is interpreted as an updating clause, properly
        res = self.graph.query(
            """
            MATCH (n)
            CALL {
                FOREACH (m in [1] |
                    CREATE (:TEMP)
                )
                RETURN 1 AS one
            }
            RETURN n, one ORDER BY n.v ASC
            """
        )

        # assert results
        assert res.nodes_created == 2
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz', 'v': 5})
        assert res.result_set[0][1] == 1
        assert res.result_set[1][0] == Node(labels='N',
            properties={'name': 'Raz', 'v': 6})
        assert res.result_set[1][1] == 1

        # delete the nodes with label :TEMP
        res = self.graph.query("MATCH (n:TEMP) DELETE n")
        self.get_res_and_assertEquals("MATCH (n:TEMP) RETURN n", [])

    def test11_skip_limit(self):
        """Tests that SKIP and LIMIT work properly when placed inside a
        subquery"""

        self._start_with_raz_nodes(6, 5)

        # Test LIMIT
        res = self.graph.query(
            """
            CALL {
                MATCH (n:N)
                RETURN n
                ORDER BY n.v ASC
                LIMIT 1
            }
            RETURN n
            """
        )

        # assert that only one record was returned
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 5})

        # Test SKIP
        res = self.graph.query(
            """
            CALL {
                MATCH (n:N)
                RETURN n
                ORDER BY n.v ASC
                SKIP 1
            }
            RETURN n
            """
        )

        # assert that only one record was returned
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 6})

        # Tests SKIP and LIMIT together

        # Create 10 nodes with label :W
        res = self.graph.query("UNWIND range(1,10) AS i CREATE(:W {name:tostring(i), value:i})")
        assert res.nodes_created == 10

        res = self.graph.query(
            """
            CALL {
                MATCH (n:W)
                RETURN n
                ORDER BY n.value ASC
                SKIP 5
                LIMIT 2
            }
            RETURN n
            """
        )

        # assert that only two records were returned
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='W', properties={'name': '6', 'value': 6})
        assert res.result_set[1][0] == Node(labels='W', properties={'name': '7', 'value': 7})

        # delete the nodes with label :W created only for LIMIT tests purpose
        res = self.graph.query("MATCH (n:W) DELETE n")
        assert res.nodes_deleted == 10

    def test12_order_by(self):
        """Tests the ordering of the output of the sq, and the outer query"""

        self._start_with_raz_nodes(6, 5)

        res = self.graph.query(
            """
            CALL {
                UNWIND range(1, 7) AS x
                MATCH (n:N {v: x})
                RETURN n ORDER BY n.v ASC
            }
            RETURN n
            """
        )

        # validate the results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 5})
        assert res.result_set[1][0] == Node(labels='N', properties={'name': 'Raz', 'v': 6})

        # same query, but with descending order
        res = self.graph.query(
            """
            CALL {
                UNWIND range(1, 7) AS x
                MATCH (n:N {v: x})
                RETURN n ORDER BY n.v DESC
            }
            RETURN n
            """
        )

        # validate the results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 6})
        assert res.result_set[1][0] == Node(labels='N', properties={'name': 'Raz', 'v': 5})

        # multiple Sort operations, in and outside the CallSubquery op
        res = self.graph.query(
            """
            CALL {
                UNWIND range(1, 7) AS x
                MATCH (n:N {v: x})
                RETURN n ORDER BY n.v ASC
            }
            RETURN n ORDER BY n.v ASC
            """
        )

        # validate the results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz', 'v': 5})
        assert res.result_set[1][0] == Node(labels='N', properties={'name': 'Raz', 'v': 6})

    def test13_midrun_fail(self):
        """Tests that mid-run fails are recovered correctly (free'd)"""

        query = """
        UNWIND [1, 0, 3] as x
        CALL {
            WITH x
            CREATE (:TEMP {v: 5 / x})
            RETURN x AS innerReturn
        }
        RETURN innerReturn
        """
        self.expect_error(query, "Division by zero")

        # make sure the TEMP node was deleted
        res = self.graph.query("MATCH (n:TEMP) RETURN n")
        assert len(res.result_set) == 0

        # eager non-returning case
        query = """
        UNWIND [1, 0, 3] as x
        CALL {
            WITH x
            CREATE (:TEMP {v: 5 / x})
        }
        """
        self.expect_error(query, "Division by zero")

        # make sure the TEMP node was deleted
        res = self.graph.query("MATCH (n:TEMP) RETURN n")
        assert len(res.result_set) == 0

    def test14_nested_call_subquery(self):
        """Tests that embedded call subqueries are handled correctly."""

        query_to_expected_result = [
            ("""
            UNWIND [0, 1, 2] AS x
            CALL {
                CALL {
                    RETURN 1 AS one
                }
                RETURN 2 AS two, one
            }
            RETURN one, two, x
            """
            , [[1, 2, 0],[1, 2, 1],[1, 2, 2]]),
            ("""
            UNWIND [0, 1, 2] AS x 
            CALL {
                WITH x
                CALL {
                    RETURN 1 AS one
                }
                RETURN one, 2 AS two
            } 
            RETURN one, two, x
            """
            , [[1, 2, 0],[1, 2, 1],[1, 2, 2]]),
            ("""
            UNWIND [0, 1, 2] AS x
            CALL {
                CALL {
                    RETURN 1 AS x
                }
                RETURN max(x) AS y
            }
            RETURN y, x ORDER BY x ASC
            """
            , [[1, 0], [1, 1], [1, 2]])
        ]
        for query, expected_result in query_to_expected_result:
            self.get_res_and_assertEquals(query, expected_result)

    def test15_complex(self):
        """A more complex test, using more data and inner Call {} calls"""

        # clean db
        type(self).graph = self.db.select_graph(GRAPH_ID)

        # create data
        self.graph.query("""
            CREATE (english: Language {name: 'English'}),
                   (spanish: Language {name: 'Spanish'}),
                   (french: Language {name: 'French'}),
                   (coastal: Property {name: 'Coastal'}),
                   (usa: Country {name: 'USA', extra_data: 'foo'}),
                   (cali: State {name: 'California'}),
                   (sacramento: City {name: 'Sacramento', extra_data: 'bar'}),
                   (ny: State {name: 'New York'}),
                   (nyc: City {name: 'New York City'}),
                   (sacramento)-[:CITY_IN_STATE]->(cali)-[:STATE_IN_COUNTRY]->(usa),
                   (cali)-[:HAS_STATE_PROP]->(coastal),
                   (nyc)-[:CITY_IN_STATE]->(ny)-[:STATE_IN_COUNTRY]->(usa),
                   (ny)-[:HAS_STATE_PROP]->(coastal),
                   (nyc)-[:HAS_CITY_PROP]->(coastal),
                   (canada: Country {name: 'Canada'}),
                   (ontario: State {name: 'Ontario', extra_data: 'baz'}),
                   (toronto: City {name: 'Toronto'}),
                   (bc: State {name: 'British Columbia'}),
                   (victoria: City {name: 'Victoria'}),
                   (toronto)-[:CITY_IN_STATE]->(ontario)-[:STATE_IN_COUNTRY]->(canada),
                   (victoria)-[:CITY_IN_STATE]->(bc)-[:STATE_IN_COUNTRY]->(canada),
                   (bc)-[:HAS_STATE_PROP]->(coastal),
                   (victoria)-[:HAS_CITY_PROP]->(coastal),
                   (canada)-[:OFFICIAL_LANGUAGE]->(english),
                   (canada)-[:OFFICIAL_LANGUAGE]->(french),
                   (mexico: Country {name: 'Mexico'}),
                   (coahuila: State {name: 'Coahuila'}),
                   (saltillo: City {name: 'Saltillo'}),
                   (jalisco: State {name: 'Jalisco'}),
                   (guadalajara: City {name: 'Guadalajara'}),
                   (saltillo)-[:CITY_IN_STATE]->(coahuila)-[:STATE_IN_COUNTRY]->(mexico),
                   (guadalajara)-[:CITY_IN_STATE]->(jalisco)-[:STATE_IN_COUNTRY]->(mexico),
                   (jalisco)-[:HAS_STATE_PROP]->(coastal),
                   (mexico)-[:OFFICIAL_LANGUAGE]->(spanish)"""
        )

        query = """
        MATCH (c:City)-[:CITY_IN_STATE]->(state)-[:STATE_IN_COUNTRY]->(country)-[:OFFICIAL_LANGUAGE]->({name: 'English'})
        WITH collect(distinct country) as counties
        UNWIND counties as country
        MATCH (country)-[:OFFICIAL_LANGUAGE]->(lang)
        WITH country, collect(distinct lang.name) as langs
        MATCH (country)<-[:STATE_IN_COUNTRY]->(state)
        CALL {
            WITH state
            MATCH (state)<-[:CITY_IN_STATE]-(city:City)
            CALL {
                WITH city
                RETURN {type: labels(city)[0], name: city.name} as cityDetails
            }
            WITH state, collect(cityDetails) as citiesDetails
            RETURN {type: labels(state)[0], name:state.name, cities:citiesDetails} as stateDetails
        }
        WITH country, langs, collect(stateDetails) as statesDetails
        ORDER BY statesDetails ASC
        RETURN {name: country.name, langs: langs, states: statesDetails}
        """

        res = self.graph.query(query)

        # assert results
        expected_res = {'name': 'Canada',
                        'langs': ['English', 'French'],
                        'states':
                            [OrderedDict({'type': 'State',
                                          'name': 'Ontario',
                                          'cities':
                                            [OrderedDict({'type': 'City', 'name': 'Toronto'})]}),
                             OrderedDict({'type': 'State',
                                          'name': 'British Columbia',
                                          'cities':
                                            [OrderedDict({'type': 'City', 'name': 'Victoria'})]})]}

        assert res.result_set[0][0] == expected_res

    def test16_rewrite_same_clauses(self):
        """Tests that the AST-rewriting of same consecutive clauses works
        properly in a subquery"""

        # Test SET compression
        query = """
            CALL {
                MATCH (x:X)
                SET x.v = 3 
                SET x.t ='a'
            }"""
        plan = self.graph.explain(query)
        # make sure that Update is called only once
        _assert_subquery_contains_single(plan, "Update", self.env)

        # Test REMOVE compression
        query = """
            CALL {
                MATCH (x:X)
                REMOVE x.v
                REMOVE x.t
            }"""
        plan = self.graph.explain(query)
        # make sure that Update is called only once
        _assert_subquery_contains_single(plan, "Update", self.env)

        # Test DELETE compression
        query = """
            CALL {
                MATCH (x:X)
                MATCH (m:M)
                DELETE x
                DELETE m
            }
            """
        plan = self.graph.explain(query)
        # make sure that DELETE is called only once
        _assert_subquery_contains_single(plan, "Delete", self.env)

    def test17_returning_aggregations(self):
        """Tests that we deal properly with returning aggregations instead of
        regular projections"""

        self.graph.delete()

        # create a node with label N
        self.graph.query("CREATE (:N)")

        query = """
        MATCH (n)
        CALL {
            WITH n
            OPTIONAL MATCH (m:M)
            SET m.v = 1
            RETURN collect(n) AS cn
        }
        WITH n, cn
        UNWIND cn as ns
        RETURN ns
        """

        res = self.graph.query(query)

        # assert results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N')

        query = """
        UNWIND ['a', 'b', 'c', 'a', 'b', 'b'] AS x
        CALL {
            WITH x
            RETURN toUpper(x) AS key, count(1) AS count
        }
        RETURN key, count ORDER BY key
        """

        res = self.graph.query(query)

        # assert results
        assert len(res.result_set) == 6
        assert res.result_set[0][0] == 'A'
        assert res.result_set[0][1] == 1
        assert res.result_set[1][0] == 'A'
        assert res.result_set[1][1] == 1

        assert res.result_set[2][0] == 'B'
        assert res.result_set[2][1] == 1
        assert res.result_set[3][0] == 'B'
        assert res.result_set[3][1] == 1
        assert res.result_set[4][0] == 'B'
        assert res.result_set[4][1] == 1

        assert res.result_set[5][0] == 'C'
        assert res.result_set[5][1] == 1


        query = """UNWIND [ [1,2], [1,3], [1,2] ] AS x
            CALL {
                WITH x
                RETURN x[0] AS k, max(x[1]) AS m
            }
            RETURN x, m"""

        res = self.graph.query(query).result_set

        # assert results
        # expecting 3 records
        assert len(res) == 3

        assert res[0][0] == [1, 2]
        assert res[0][1] == 2
        assert res[1][0] == [1, 3]
        assert res[1][1] == 3
        assert res[2][0] == [1, 2]
        assert res[2][1] == 2

    def test18_optional_match(self):
        """Tests that we deal properly with `OPTIONAL MATCH` clauses in a
        subquery"""

        # a node the OPTIONAL MATCH must not return
        self.graph.delete()
        self.graph.query("CREATE (:N)")

        res = self.graph.query (
            """
            CALL { 
                UNWIND ['S','T'] AS l1 
                OPTIONAL MATCH (n:XX) 
                WITH n 
                RETURN n
            } 
            RETURN n
            """
        )

        # validate the results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] is None
        assert res.result_set[1][0] is None

    def test19_aggregation_in_subquery(self):
        """Tests that we deal properly with aggregations in a subquery"""

        # Create 3 nodes
        self.graph.query("UNWIND range(1, 3) AS i CREATE (n:A {v:i})")
        
        query_to_expected_result = [
            ("""
            CALL {
                MATCH (n:A) 
                    WHERE n.v % 2 = 0 
                WITH max(n.v) AS cn
                RETURN cn
            } 
            RETURN cn
            """ 
            , [[2]]),
            ("""
            CALL {
                OPTIONAL MATCH (n:A)
                    WHERE n.v % 2 = 0
                WITH collect(n.v) AS cn
                OPTIONAL MATCH (m:A)
                    WHERE m.v % 2 = 1
                WITH sum(m.v) AS cm, cn
                RETURN cn, cm
            }
            RETURN cn, cm"""
            , [[[2], 4]])
        ]
        for query, expected_result in query_to_expected_result:
            self.get_res_and_assertEquals(query, expected_result)

    def test20_union(self):
        """Tests that UNION works properly within a subquery"""

        self.graph.delete()

        # a simple subquery, returning 2 rows
        res = self.graph.query(
            """
            CALL {
                RETURN 1 AS num
                UNION
                RETURN 2 AS num
            }
            RETURN num
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 1
        assert res.result_set[1][0] == 2

        # a simple subquery, using input from the outer query
        res = self.graph.query(
            """
            UNWIND range(1, 2) AS i
            WITH i AS i, i AS x
            CALL {
                WITH i
                RETURN i AS num
                UNION
                WITH x
                RETURN x + 1 AS num
            }
            RETURN i, num ORDER BY i, num ASC
            """
        )

        # assert results
        assert len(res.result_set) == 4
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 1
        assert res.result_set[1][0] == 1
        assert res.result_set[1][1] == 2
        assert res.result_set[2][0] == 2
        assert res.result_set[2][1] == 2
        assert res.result_set[3][0] == 2
        assert res.result_set[3][1] == 3

        # create nodes in both branches of the UNION
        res = self.graph.query(
            """
            CALL {
                CREATE (n:N {v: 1})
                RETURN n AS node
                UNION
                CREATE (m:M {v: 2})
                RETURN m AS node
            }
            RETURN node
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='N',
            properties={'v': 1})
        assert res.result_set[1][0] == Node(labels='M',
            properties={'v': 2})

        # match nodes in one branch, and create nodes in the other
        res = self.graph.query(
            """
            CALL {
                MATCH (n:N)
                RETURN n AS node
                UNION
                CREATE (m:M {v: 2})
                RETURN m AS node
            }
            RETURN node
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == Node(labels='N',
            properties={'v': 1})
        assert res.result_set[1][0] == Node(labels='M',
            properties={'v': 2})

        # use bound data
        res = self.graph.query(
            """
            UNWIND range(1, 2) AS i
            CALL {
                WITH i
                CREATE (n:TEMP {v: i})
                RETURN n.v AS num
                UNION ALL
                RETURN 1 AS num
            }
            RETURN i, num ORDER BY i, num ASC
            """
        )

        # assert results
        assert len(res.result_set) == 4
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 1
        assert res.result_set[1][0] == 1
        assert res.result_set[1][1] == 1
        assert res.result_set[2][0] == 2
        assert res.result_set[2][1] == 1
        assert res.result_set[3][0] == 2
        assert res.result_set[3][1] == 2

        # match nodes in both branches
        # the graph contains: (:N {v: 1}), (:M {v: 2}), (:M {v: 2})
        res = self.graph.query(
            """
            CALL {
                MATCH (n:N)
                RETURN n AS node
                UNION
                MATCH (m:M)
                RETURN m AS node
            }
            RETURN node ORDER BY node.v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 3
        assert res.result_set[0][0] == Node(labels='N',
            properties={'v': 1})
        assert res.result_set[1][0] == Node(labels='M',
            properties={'v': 2})
        assert res.result_set[2][0] == Node(labels='M',
            properties={'v': 2})

        # simple embedded call with UNION
        res = self.graph.query(
            """
            CALL {
                CALL {
                    RETURN 1 AS num
                    UNION
                    RETURN 2 AS num
                }
                RETURN num
            }
            RETURN num
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 1
        assert res.result_set[1][0] == 2

        # simple embedded call with UNION
        res = self.graph.query(
            """
            CALL {
                CALL {
                    RETURN 1 AS num
                    UNION
                    RETURN 2 AS num
                }
                RETURN num
            }
            RETURN num, 5
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 5
        assert res.result_set[1][0] == 2
        assert res.result_set[1][1] == 5

        # TODO:
        # this is a subquery that will require a change for the Join operation,
        # as it requires the changes of one input record to be visible to the
        # next input record

        # self.graph.delete()

        # # create two nodes with label N and property v=1, v=2
        # self.graph.query("CREATE (:N {v: 1}), (:N {v: 2})")

        # res = self.graph.query(
        #     """
        #     MATCH (n:N)
        #     CALL {
        #         WITH n
        #         MERGE (:N {v: n.v + 1})
        #         RETURN 1 AS ret
        #         UNION
        #         WITH n
        #         CREATE (:N {v: n.v + 2})
        #         RETURN 1 AS ret
        #     }
        #     RETURN count(1)
        #     """
        # )

        # # assert results
        # self.env.assertEqual(len(res.result_set), 1)
        # self.env.assertEqual(res.result_set[0][0], 2)
        # self.env.assertEqual(res.nodes_created, 2)

        # union and aggregation function
        res = self.graph.query (
            """
            CALL {
                RETURN 1 AS v
                UNION
                MATCH(m:SUM)
                RETURN tointeger(sum(m.v)) AS v
            }
            RETURN v ORDER BY v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 0
        assert res.result_set[1][0] == 1

        # one branch is eager and the other is not
        res = self.graph.query (
            """
            WITH 0 AS i
            CALL {
                WITH i
                RETURN i AS v
                UNION
                CREATE (n:EAGER {v:1})
                RETURN n.v AS v
            }
            RETURN v ORDER BY v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 0
        assert res.result_set[1][0] == 1
        assert res.nodes_created == 1
        assert res.properties_set == 1

        # both branches are eager
        res = self.graph.query (
            """
            CALL {
                MERGE (m:EAGER {v:0})
                RETURN m.v AS v
                UNION
                MERGE (n:EAGER {v:1})
                SET n.v = 2
                RETURN n.v AS v
            }
            RETURN v ORDER BY v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 0
        assert res.result_set[1][0] == 2
        assert res.nodes_created == 1
        assert res.properties_set == 2

        # both branches are not eager
        self.graph.query("CREATE (:X {v: 1})")

        res = self.graph.query (
            """
            CALL {
                MATCH (n:X)
                RETURN n.v AS v
                UNION
                MATCH (n:X {v: 1})
                RETURN n.v AS v
            }
            RETURN v
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == 1
        assert res.nodes_created == 0
        assert res.properties_set == 0

        # UNION ALL with more than 2 branches
        res = self.graph.query (
            """
            CALL {
                MERGE (n:EAGER {v:7})
                WITH n
                RETURN n.v AS v
                UNION ALL
                MATCH (n:X {v: 1})
                RETURN n.v AS v
                UNION ALL
                UNWIND range(1, 3) AS i
                RETURN i AS v
                UNION ALL
                CALL {
                    MERGE (n:X {v: 1})
                    RETURN n.v AS j
                }
                RETURN j AS v
            }
            RETURN v
            """
        )

        # assert results
        assert len(res.result_set) == 6
        assert res.result_set[0][0] == 7
        assert res.result_set[1][0] == 1
        assert res.result_set[2][0] == 1
        assert res.result_set[3][0] == 2
        assert res.result_set[4][0] == 3
        assert res.result_set[5][0] == 1
        assert res.nodes_created == 1
        assert res.properties_set == 1

        # single eager & returning branch out of 2, using input data inside and
        # outside the subquery
        res = self.graph.query(
            """
            UNWIND [1, 2] AS data
            CALL {
                WITH data
                RETURN data AS v
                UNION
                WITH data
                UNWIND data AS i
                RETURN collect(data) AS v
            }
            RETURN data, v ORDER BY data, v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 4
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == [1]
        assert res.result_set[1][0] == 1
        assert res.result_set[1][1] == 1
        assert res.result_set[2][0] == 2
        assert res.result_set[2][1] == [2]
        assert res.result_set[3][0] == 2
        assert res.result_set[3][1] == 2

        # both branches are eager and returning
        res = self.graph.query(
            """
            UNWIND [1, 2] AS data
            CALL {
                WITH data
                RETURN collect(data) AS v
                UNION ALL
                WITH data
                RETURN collect(data) AS v
            }
            RETURN data, v ORDER BY data ASC, v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 4
        for i, subres in enumerate([[1, [1]], [1, [1]], [2, [2]], [2, [2]]]):
            assert res.result_set[i] == subres

        # same query with Distinct (UNION instead of UNION ALL)
        res = self.graph.query(
            """
            UNWIND [1, 2] AS data
            CALL {
                WITH data
                RETURN collect(data) AS v
                UNION
                WITH data
                RETURN collect(data) AS v
            }
            RETURN data, v ORDER BY data ASC, v ASC
            """
        )

        # assert results
        assert len(res.result_set) == 2
        for i in [1, 2]:
            assert res.result_set[i-1][0] == i
            assert res.result_set[i-1][1] == [i]

        # mix union and union all in call sub query
        res = self.graph.query(
            """
            CALL { 
                RETURN 0 AS n1
                UNION ALL
                RETURN 0 AS n1
            }
            RETURN 0 AS n2
            UNION
            RETURN 0 AS n2
            """
        )
        assert res.result_set == [[0]]

    def test21_indexes(self):
        """Tests that operations on indexes are properly executed (and reset)
        in subqueries"""

        self.graph.delete()

        # polulate the graph
        query = """UNWIND range(10,20) AS i
            CREATE (n:N {v:tostring(i)})-[:R]->(m:M {v:tostring(i+1)})"""
        self.graph.query(query)
        create_node_range_index(self.graph, "N", "v", sync=True)

        # use the index in a scan as the lhs of a CallSubquery op, which
        # contains an eager operation
        query = """
        MATCH (n:N {v:'10'})
        CALL {
            WITH n
            SET n.v = '11'
        }
        RETURN n.v
        """

        # assert that we indeed utilize the index to find the node
        plan = self.graph.explain(query)
        index_scan = locate_operation(plan.structured_plan,
            "Node By Index Scan")
        assert index_scan != None

        res = self.graph.query(query)

        # assert results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == '11'

    def test22_named_paths(self):
        """Tests that named paths are handled correctly, when defined/referred
        inside or outside of a subquery"""

        self.graph.delete()

        # create a node with label N
        self.graph.query("CREATE (:N {v: 1})")
        node = Node(labels='N', properties={'v': 1})

        # refer to a named path defined outside of a subquery, from within the
        # subquery
        query = """
        MATCH p = (n:N)
        CALL {
            WITH p
            RETURN nodes(p)[0] AS s
        }
        RETURN s
        """

        res = self.graph.query(query)

        # assert results
        assert len(self.graph.query(query).result_set) == 1
        assert res.result_set[0][0] == node

        # refer a named path defined inside of a subquery, from within the
        # subquery
        query = """
        CALL {
            MATCH p = (n:N)
            RETURN nodes(p)[0] AS s
        }
        RETURN s
        """

        res = self.graph.query(query)

        # assert results
        assert len(self.graph.query(query).result_set) == 1
        assert res.result_set[0][0] == node

        # return a path from a subquery and refer to it outside of the subquery
        query = """
        CALL {
            MATCH p = (n:N)
            RETURN p
        }
        RETURN nodes(p)[0]
        """

        res = self.graph.query(query)

        # assert results
        assert len(self.graph.query(query).result_set) == 1
        assert res.result_set[0][0] == node

        # refer to a named path defined in a subquery, from a nested subquery
        query = """
        CALL {
            MATCH p = (n:N)
            CALL {
                WITH p
                RETURN nodes(p)[0] AS s
            }
            RETURN s
        }
        RETURN s
        """

        res = self.graph.query(query)

        # assert results
        assert len(self.graph.query(query).result_set) == 1
        assert res.result_set[0][0] == node

        # import named paths inside a subquery containing a UNION clause
        query = """
        MATCH p = (n:N)
        CALL {
            RETURN {v: 2} AS node
            UNION
            WITH p
            RETURN nodes(p)[0] AS node
        }
        RETURN node ORDER BY node.v ASC
        """

        res = self.graph.query(query)

        # assert results
        assert len(self.graph.query(query).result_set) == 2
        assert res.result_set[0][0] == node
        assert res.result_set[1][0] == OrderedDict([('v', 2)])

    def test23_eager_returning(self):
        """Tests the eager and returning case of Call {}"""

        self.graph.delete()

        query = """
        OPTIONAL MATCH (m)
        CALL {
            CREATE (n:N {name: 'Raz'})
            RETURN n
        }
        RETURN n
        """

        res = self.graph.query(query)

        # assert results
        assert res.nodes_created == 1
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N', properties={'name': 'Raz'})

        # use memory from outer scope after the subquery
        query = """
        MATCH (n)
        CALL {
            CREATE (m:M {name: 'Moshe'})
            RETURN m
        }
        RETURN n, m
        """

        res = self.graph.query(query)

        # assert results
        assert res.nodes_created == 1
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 2
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz'})
        assert res.result_set[0][1] == Node(labels='M',
            properties={'name': 'Moshe'})

        # nested eager & returning subquery
        query = """
        MATCH (n:N)
        CALL {
            CREATE (m:M {name: 'Moshe'})
            WITH m
            CALL {
                CREATE (o:O {name: 'Omer'})
                RETURN o
            }
            RETURN m, o
        }
        RETURN n, m, o
        """

        res = self.graph.query(query)

        # assert results
        assert res.nodes_created == 2
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz'})
        assert res.result_set[0][1] == Node(labels='M',
            properties={'name': 'Moshe'})
        assert res.result_set[0][2] == Node(labels='O',
            properties={'name': 'Omer'})

        # highly nested eager & returning subquery
        query = """
        MATCH (n:N)
        CALL {
            CREATE (m:M {name: 'Moshe'})
            WITH m
            CALL {
                CREATE (o:O {name: 'Omer'})
                WITH o
                CALL {
                    CREATE (p:P {name: 'Pini'})
                    RETURN p
                }
                RETURN o, p
            }
            RETURN m, o, p
        }
        RETURN n, m, o, p
        """

        res = self.graph.query(query)

        # assert results
        assert res.nodes_created == 3
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 4
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz'})
        assert res.result_set[0][1] == Node(labels='M',
            properties={'name': 'Moshe'})
        assert res.result_set[0][2] == Node(labels='O',
            properties={'name': 'Omer'})
        assert res.result_set[0][3] == Node(labels='P',
            properties={'name': 'Pini'})

        # multiple eager & returning subqueries sequentially
        query = """
        MATCH (n:N)
        CALL {
            CREATE (m:M {name: 'Moshe'})
            RETURN m
        }
        CALL {
            CREATE (o:O {name: 'Omer'})
            RETURN o
        }
        RETURN n, m, o
        """

        res = self.graph.query(query)

        # assert results
        assert res.nodes_created == 2
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz'})
        assert res.result_set[0][1] == Node(labels='M',
            properties={'name': 'Moshe'})
        assert res.result_set[0][2] == Node(labels='O',
            properties={'name': 'Omer'})

        # nested eager & returning subquery in a non-(eager & returning)
        # subquery
        query = """
        MATCH (n:N)
        CALL {
            CALL {
                CREATE (m:M {name: 'Moshe'})
                RETURN m
            }
            RETURN m
        }
        RETURN n, m
        """

        res = self.graph.query(query)

        # assert results
        assert res.nodes_created == 1
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 2
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz'})
        assert res.result_set[0][1] == Node(labels='M',
            properties={'name': 'Moshe'})

        # outer {} is not eager, inner is
        res = self.graph.query(
            """
            WITH 1 AS x
            CALL {
                WITH x
                CALL {
                    UNWIND range(1, 5) AS x
                    RETURN collect(x) as y
                }
                RETURN y
            }
            RETURN x, y
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 2
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == list(range(1, 6))

        # outer {} is eager, but not returning, inner is
        res = self.graph.query(
            """
            MATCH (n:N)
            CALL {
                WITH n
                WITH n, 1 AS x
                CALL {
                    CREATE (m:M {name: 'Moshe'})
                    RETURN m
                }
                SET n.v = 1
            }
            RETURN n
            """
        )

        # assert results
        assert res.nodes_created == 1
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 1
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Raz', 'v': 1})

        # same concept as the above test, using input data
        # create 3 nodes (:TEMP {v: 1\2\3})
        res = self.graph.query("UNWIND range(1, 3) AS x CREATE (n:TEMP {v: x})")
        assert res.nodes_created == 3

        res = self.graph.query(
            """
            UNWIND range(1, 3) AS x
            CALL {
                WITH x
                MATCH (n:TEMP {v: x})
                CALL {
                    WITH n
                    UNWIND range(0, n.v) AS num
                    RETURN collect(num) AS y
                }
                RETURN y
            }
            RETURN x, y ORDER BY x
            """
        )

        # assert results
        assert len(res.result_set) == 3
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == list(range(0, 2))
        assert res.result_set[1][0] == 2
        assert res.result_set[1][1] == list(range(0, 3))
        assert res.result_set[2][0] == 3
        assert res.result_set[2][1] == list(range(0, 4))

    def test24_read_no_with_after_writing_subquery(self):
        """Tests that a read clause following a writing subquery is handled
        correctly with\without a separating `WITH` clause"""

        self.graph.delete()

        # using a separating `WITH`
        res = self.graph.query(
            """
            CALL {
                CREATE (n:N {name: 'Roi'})
                RETURN n
            }
            WITH n
            MATCH (n2:N)
            RETURN n2
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Roi'})

        # delete the node
        res = self.graph.query("MATCH (n) DELETE n")
        assert res.nodes_deleted == 1

        # same query, without a separating `WITH`
        res = self.graph.query(
            """
            CALL {
                CREATE (n:N {name: 'Roi'})
                RETURN n
            }
            MATCH (n2:N)
            RETURN n2
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Roi'})

        # delete the node
        res = self.graph.query("MATCH (n) DELETE n")
        assert res.nodes_deleted == 1

        # same query, without a separating `WITH`, and without a `RETURN` clause
        res = self.graph.query(
            """
            CALL {
                CREATE (n:N {name: 'Roi'})
            }
            MATCH (n2:N)
            RETURN n2
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert res.result_set[0][0] == Node(labels='N',
            properties={'name': 'Roi'})

    def test25_reset(self):
        """Tests that the resetting of a call {} operation is handled
        correctly"""

        self.graph.delete()

        # create 2 nodes (:N {v: 2\4})
        res = self.graph.query("UNWIND [2, 4] AS x CREATE (n:N {v: x})")

        # in the following query, the inner call {} is reset (lhs of outer {})
        res = self.graph.query(
            """
            UNWIND [1, 2 ,3, 4] AS x
            CALL {
                WITH x
                CALL {
                    WITH x
                    MATCH (n {v: x})
                    RETURN n
                }
            RETURN n
            }
            RETURN x, n
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert res.result_set[0][0] == 2
        assert res.result_set[0][1] == Node(labels='N',
            properties={'v': 2})
        assert res.result_set[1][0] == 4
        assert res.result_set[1][1] == Node(labels='N',
            properties={'v': 4})

    def test26_rewrite_star_projections(self):
        """Tests that star projections within call {}are rewritten correctly"""

        self.graph.delete()

        # import data with *
        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH *
                RETURN a + b AS c
            }
            RETURN a, b, c
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        for i in range(3):
            assert res.result_set[0][i] == i + 1

        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH a, b
                RETURN a as c, b as d
            }
            RETURN c, d
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 2
        for i in range(2):
            assert res.result_set[0][i] == i + 1

        # both import with * and return with *
        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH *
                WITH a + b AS c
                RETURN c
            }
            RETURN a, b, c
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        for i in range(3):
            assert res.result_set[0][i] == i + 1

        # using union
        res = self.graph.query(
            """
            WITH 1 AS a
            CALL {
                WITH *
                RETURN a AS num
                UNION
                WITH *
                RETURN a + 1 AS num
            }
            RETURN a, num order by a, num
            """
        )

        # assert results
        assert len(res.result_set) == 2
        assert len(res.result_set[0]) == 2
        assert len(res.result_set[1]) == 2
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 1
        assert res.result_set[1][0] == 1
        assert res.result_set[1][1] == 2

        # embedded call {}
        query = """
            WITH 1 AS a
            CALL {
                WITH *
                CALL {
                    WITH *
                    RETURN a AS num
                    UNION
                    WITH *
                    RETURN a + 1 AS num
                }
                RETURN a, num
            }
            RETURN a, num order by a, num
            """

        self.expect_error(query, "Variable `a` already declared in outer scope")

        # intermediate with *

        # create a node with label N
        res = self.graph.query("CREATE (:N)")

        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH *
                MATCH (n)
                WITH *
                RETURN n
            }
            RETURN a, b, n
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 2
        assert res.result_set[0][2] == Node(labels='N')

        # create node and project it with star
        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH *
                CREATE (n:C)
                WITH *
                RETURN n
            }
            RETURN a, b, n
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 2
        assert res.result_set[0][2] == Node(labels='C')

        # merge node and project it with star
        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH *
                MERGE (n:C)
                WITH *
                RETURN n
            }
            RETURN a, b, n
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 2
        assert res.result_set[0][2] == Node(labels='C')

        # create node and return it
        res = self.graph.query(
            """
            WITH 1 AS a, 2 AS b
            CALL {
                WITH *
                CREATE (n:C)
                WITH n
                RETURN n
            }
            RETURN a, b, n
            """
        )

        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == 1
        assert res.result_set[0][1] == 2
        assert res.result_set[0][2] == Node(labels='C')

    def test27_surrounding_matches(self):
        """Tests that in case the call {} is surrounded by matches, the
        following match does not affect the input records to the call {} op"""

        self.graph.delete()

        # create two nodes with label N, and one with label I with increasing v
        # property values for the N nodes
        res = self.graph.query("CREATE (:N {v: 1}), (:N {v: 2}), (:I)")

        # query with a surrounding match clauses, such that the right-most match
        # is prioritized (less nodes with its label in the graph)
        query = """
            MATCH (n:N)
            CALL {
                RETURN 1 AS x
            }
            MATCH (i:I)
            RETURN n, i, x ORDER BY n.v ASC
            """

        # assert that (i:I) was not scanned and inserted to the call {} op
        plan = self.graph.explain(query)
        # make sure that CREATE is called only once
        label_scan = locate_operation(plan.structured_plan, "Node By Label Scan")
        assert label_scan is not None
        cartesian = locate_operation(plan.structured_plan, "CartesianProduct")
        assert cartesian is None

        res = self.graph.query(query)
        # assert results
        n1 = Node(labels='N', properties={'v': 1})
        n2 = Node(labels='N', properties={'v': 2})
        n3 = Node(labels='I')
        assert len(res.result_set) == 2
        assert len(res.result_set[0]) == 3
        assert res.result_set[0][0] == n1
        assert res.result_set[0][1] == n3
        assert res.result_set[0][2] == 1
        assert res.result_set[1][0] == n2
        assert res.result_set[1][1] == n3
        assert res.result_set[1][2] == 1

    def test28_following_scans(self):
        """Tests that in case the call {} is followed by scans, the
        following scans are planned and executed properly"""

        self.graph.delete()

        # create the node (:N {v: 1})
        res = self.graph.query("CREATE (:N {v: 1})")

        # query with a match clause following a call {} clause with a scan
        res = self.graph.query(
            """
            CALL {
                MATCH (m:M)
                SET m.v = 2
            }
            MATCH (n:N)
            RETURN n
            """
        )

        # assert results
        n = Node(labels='N', properties={'v': 1})
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 1
        assert res.result_set[0][0] == n

        # query with a match clause following a call {} clause with a scan,
        # using the same alias (reduce-scans optimization fixed)
        query = """
            CALL {
                MATCH (n:M)
                SET n.v = 2
            }
            MATCH (n:N)
            RETURN n
        """

        # assert that the execution-plan holds a label scan for :M, and not a
        # conditional-traverse. This is true if we have to label-scans in the
        # plan
        plan = self.graph.explain(query)
        n_label_scans = count_operation(plan.structured_plan,
            "Node By Label Scan")
        assert n_label_scans == 2

        res = self.graph.query(query)
        # assert results
        assert len(res.result_set) == 1
        assert len(res.result_set[0]) == 1
        assert res.result_set[0][0] == n

        # query with a match clause, followed by a call {} clause with a scan
        # with the same alias, followed by a match clause with the same alias.
        # we expect the aliases before and after the call {} to be tied
        # (the `UNWIND` is placed to separate the scan and the call {}, since
        # this was a bug in the past)
        query = """
        MATCH (n:N)
        CALL {
            MATCH (n:M)
            SET n.v = 5
        }
        UNWIND [1] AS one
        MATCH (n:O)
        RETURN n
        """

        plan = self.graph.explain(query)
        assert count_operation(plan.structured_plan, "Node By Label Scan") == 2
        assert count_operation(plan.structured_plan, "Conditional Traverse") == 0

        # assert that the `O` label is scanned via a label scan
        scan = locate_operation(plan.structured_plan, "Node By Label Scan")
        assert str(scan) == "Node By Label Scan | (n:N:O)"

        # return a bound variable from the call {} clause, with a scan on it
        # after. The inner CALL body scans (n:M); the outer MATCH (n:N) adds
        # an Expand Into filter since the inner and outer n are in different
        # scopes.
        query = """
            CALL {
                MATCH (n:M)
                SET n.v = 2
                RETURN n
            }
            MATCH (n:N)
            RETURN n
        """

        plan = self.graph.explain(query)
        scan = locate_operation(plan.structured_plan, "Node By Label Scan")
        assert str(scan) == "Node By Label Scan | (n:M)"

    def test29_rewrite_call_subquery(self):
        self.graph.delete()

        # create the node (:N {v: 1})
        self.graph.query("CREATE (:N {v: 1})")

        res = self.graph.query("""
               MATCH (n)
               CALL {
                       FOREACH ( n2 IN [] | CREATE () )
                       RETURN 0 AS n3
                   UNION
                       RETURN 0 AS n3
               }
               RETURN 0""")
        assert res.result_set == [[0]]

    def test30_merge_after_call_subquery(self):
        self.graph.delete()

        # create the node (:N {v: 1})
        self.graph.query("CREATE (:N {v: 1})")
        res = self.graph.query("""
            CALL {
                RETURN 1 AS x
            }
            MERGE (n:N {v: 1})
            RETURN n.v
            """)
        assert res.result_set == [[1]]

    def test31_create_within_call(self):
        # The query will:
        # 1. Create an entity within a CALL sub query
        # 2. a Match outside the sub query will pull as many records as it can
        #    untill the sub query is depleted

        self.graph.delete()
        self.graph.query("CREATE (:N {v: 1})")

        q = """CALL {
                        CREATE ()
                        RETURN 0 AS X
                    }
               MATCH ()--()
               RETURN 0"""

        res = self.graph.query(q)
        assert res.nodes_created == 1
        assert len(res.result_set) == 0

    def test32_variable_scope_propagation(self):
        q = """WITH 1 AS a, 2 AS b
               CALL {
                   WITH a
                   RETURN a + 1 AS c
               }
               RETURN a, b, c"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # a
        assert res[0][1] == 2 # b
        assert res[0][2] == 2 # c

        q = """WITH 1 AS a
               CALL {
                   WITH a
                   CALL {
                       WITH a RETURN a * 2 AS y
                    }
                    RETURN y
                }
                RETURN a, y"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # a
        assert res[0][1] == 2 # y

        q = """WITH 10 AS base
               CALL {
                   WITH base
                   CALL {
                       WITH base
                       RETURN (base + 5) * 2 AS doubled
                   }
                   RETURN doubled
               } RETURN base, doubled"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 10 # base
        assert res[0][1] == 30 # double

        q = """WITH 1 AS a, 2 AS b
               CALL {
                   WITH *
                   RETURN a + b AS c

                   UNION ALL

                   WITH b, a
                   RETURN b - a AS c
               }
               RETURN c
               ORDER BY c DESC"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 3 # sum
        assert res[1][0] == 1 # diff

        q = """WITH 1 AS a
               CALL {
                   WITH a
                   UNWIND [a, a + 1, a + 2] AS x
                   RETURN collect(x) AS lst
               }
               RETURN lst"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [1, 2, 3] # lst

    def test33_nested_call(self):
        q = """UNWIND range(1, 3) AS i
               CALL {
                   WITH i
                   UNWIND range(1, i) AS j
                   RETURN sum(j) AS s
               }
               RETURN i, s ORDER BY i"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # i
        assert res[0][1] == 1 # s
        assert res[1][0] == 2 # i
        assert res[1][1] == 3 # s
        assert res[2][0] == 3 # i
        assert res[2][1] == 6 # s

        q = """WITH 1 AS dummy
               CALL {
                   UNWIND [10, 20, 30] AS n
                   CALL {
                       WITH n
                       RETURN n * 2 AS doubled
                   }
                   RETURN collect(doubled) AS vals
               } RETURN vals"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [20, 40, 60] # vals

        q = """UNWIND [1, 2] AS x
               CALL {
                   WITH x
                   CALL {
                       WITH x
                       UNWIND range(1, x + 1) AS y
                       RETURN avg(y) AS a
                   }
                   RETURN a
               }
               RETURN x, a"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1   # x
        assert res[0][1] == 1.5 # a
        assert res[1][0] == 2   # x
        assert res[1][1] == 2   # a

    def test34_path_graph_pattern_scope(self):
        # nodes without a relationship, which no path below may include
        self.graph.delete()
        self.graph.query("CREATE (:N {v: 1}), ()")

        q = "CREATE (:N)-[:R]->(:M), (:N)-[:R]->(:N)-[:R]->(:M)"
        self.graph.query(q).result_set

        q = """MATCH p = (a)-[:R*1..2]->(b)
               CALL {
                   WITH p
                   RETURN length(p) AS l
               }
               RETURN p, l
               ORDER BY l ASC"""

        res = self.graph.query(q).result_set
        assert res[0][1] == 1 # l
        assert res[1][1] == 1 # l
        assert res[2][1] == 1 # l
        assert res[3][1] == 2 # l


        q = """MATCH (a:N)-[:R]->(b)
               CALL {
                   WITH b MATCH (b)-->(c)
                   RETURN collect(distinct c) AS cs
               }
               RETURN a, b, cs"""

        res = self.graph.query(q).result_set
        assert len(res) == 3

        q = """MATCH p = (n:N)-[:R]->(m:M)
               CALL {
                   WITH p
                   RETURN nodes(p)[1] AS dest
               }
               RETURN dest"""

        res = self.graph.query(q).result_set
        assert len(res) == 2

    def test_35_recursive(self):
        q = """WITH 2 AS a
               CALL {
                   WITH a
                   CALL {
                       WITH a
                       RETURN a + 1 AS b
                   }
                   RETURN b * 2 AS c
               }
               RETURN c"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 6

        q = """WITH 5 AS a
               CALL {
                   WITH a
                   CALL {
                       WITH a
                       RETURN range(1, a) AS seq
                   }
                   UNWIND seq AS i
                   RETURN sum(i) AS total
               }
               RETURN total"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 15 # total


    def test_36_call_write_interplay(self):
        # with this node, the first query below finds two `N` nodes with `v` 1:
        # its MERGE creates `m` for one of them and matches it for the other
        self.graph.delete()
        self.graph.query("CREATE (:N {v: 1}), (:M)")

        q = """CREATE (:N {v: 1})
               WITH *
               CALL {
                   MATCH (n:N {v: 1})
                   MERGE (m:M {v: n.v})
                   SET m.created = true
                   RETURN m
               }
               RETURN m.v, m.created"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1    # v
        assert res[0][1] == True # created

        q = """WITH 1 AS id
               CALL {
                   WITH *
                   MERGE (n:N {id: id}) ON CREATE SET n.v = 0
                   SET n.v = n.v + 1
                   RETURN n
               }
               RETURN n.v"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # v

        # `v` is stored, not only returned: 1 on each of the three `N` nodes
        self.get_res_and_assertEquals("MATCH (n:N) RETURN n.v", [[1], [1], [1]])

    def test_37_call_inside_optional(self):
        self._start_with_n_nodes_and_r_paths()

        q = """OPTIONAL MATCH (n:N)
               CALL {
                   WITH n
                   RETURN coalesce(n.v, 0) AS v
               }
               RETURN v ORDER BY v ASC"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 0 # v
        assert res[1][0] == 0 # v
        assert res[2][0] == 0 # v
        assert res[3][0] == 1 # v
        assert res[4][0] == 1 # v
        assert res[5][0] == 1 # v

        q = """CALL {
                   OPTIONAL MATCH (n:N {missing: true})
                   RETURN count(n) AS cnt
               }
               RETURN cnt"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 0 # cnt

    def test_38_call_aggregation_distinct(self):
        q = """UNWIND ['a', 'b', 'a', 'c'] AS name
               CALL {
                   WITH name
                   RETURN name AS key, count(DISTINCT name) AS cnt
               }
               RETURN name, key, cnt
               ORDER BY name ASC"""

        res = self.graph.query(q).result_set

        assert res[0][0] == "a" # name
        assert res[0][1] == "a" # key
        assert res[0][2] == 1   # cnt

        assert res[1][0] == "a" # name
        assert res[1][1] == "a" # key
        assert res[1][2] == 1   # cnt

        assert res[2][0] == "b" # name
        assert res[2][1] == "b" # key
        assert res[2][2] == 1   # cnt

        assert res[3][0] == "c" # name
        assert res[3][1] == "c" # key
        assert res[3][2] == 1   # cnt

        q = """CALL {
                   UNWIND range(1, 5) AS x
                   WITH x
                   WHERE x % 2 = 1
                   RETURN collect(x) AS odds
               }
               RETURN odds"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [1,3,5] # odds

    def test_39_call_returning_complex_structures(self):
        q = """WITH 2 AS x
               CALL {
                   WITH x
                   RETURN {val: x, square: x * x} AS info
               } RETURN info.val, info.square"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 2 # val
        assert res[0][1] == 4 # square

        q = """WITH ['a','b'] AS lst
               CALL {
                   WITH lst
                   RETURN {len: size(lst), joined: reduce(s = '', x IN lst | s + x)} AS meta
               }
               RETURN meta"""

        res = self.graph.query(q).result_set
        assert res[0][0] == {"len": 2, "joined": "ab"} # meta

        q = """CALL {
                   UNWIND range(1,3) AS i
                   RETURN collect({num: i, sq: i*i}) AS data
               }
               RETURN data"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [{"num": 1, "sq": 1},
                                          {"num": 2, "sq": 4},
                                          {"num": 3, "sq": 9}] # data

    def test_40_call_with_yield_like_semantics(self):
        q = """CALL {
                   RETURN 1 AS val, 2 AS other
               }
               RETURN val + other AS sum"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 3 # sum

        q = """CALL {
                    RETURN rand() AS r
                }
                RETURN r, r > 0.5 AS gt_half"""

        res = self.graph.query(q).result_set
        r = res[0][0]
        assert res[0][1] == (r > 0.5) # gt_half

    def test_41_deep_nesting_multiple_union(self):
        q = """CALL {
                   RETURN 1 AS x
                   UNION ALL
                   RETURN 2 AS x
                   UNION ALL
                   CALL {
                       RETURN 3 AS x
                   }
                   RETURN x
               }
               RETURN x ORDER BY x ASC"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # x
        assert res[1][0] == 2 # x
        assert res[2][0] == 3 # x

        q = """CALL {
                   UNWIND range(1, 3) AS i
                   RETURN i
                   UNION ALL
                   CALL {
                       UNWIND range(4, 6) AS j
                       RETURN j
                   }
                   RETURN j AS i
               }
               RETURN i
               ORDER BY i ASC"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # i
        assert res[1][0] == 2 # i
        assert res[2][0] == 3 # i
        assert res[3][0] == 4 # i
        assert res[4][0] == 5 # i
        assert res[5][0] == 6 # i

    def test_42_with_where_propagation(self):
        q = """WITH 1 AS a, 2 AS b
               CALL {
                   WITH a, b
                   WITH a AS c, b AS d
                   WHERE c < d
                   RETURN c + d AS sum
               }
               RETURN sum"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 3 # sum

        q = """WITH 10 AS limit
               CALL {
                   WITH *
                   UNWIND range(1, 20) AS i
                   WITH i
                   WHERE i < limit
                   RETURN collect(i) AS filtered
               }
               RETURN size(filtered) AS count"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 9 # count

    def test_43_call_foreach(self):
        q = """CALL {
                   UNWIND range(1,3) AS n
                   FOREACH (x IN [n] | CREATE (:TempX {v:x}))
                   RETURN count(1) AS created
               }
               RETURN created"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 3 # created

    def test_44_subpath_manipulation(self):
        self._start_with_n_nodes_and_r_paths()

        q = """MATCH p = (a)-[:R*1..3]->(b)
               CALL {
                   WITH p
                   UNWIND relationships(p) AS r
                   RETURN type(r) AS relType
               }
               RETURN collect(relType) AS rels"""

        res = self.graph.query(q).result_set
        assert res[0][0] == ["R", "R", "R", "R", "R"] # rels

    def test_45_pattern_comprehension_list_expressions(self):
        q = """CALL {
                   UNWIND range(1, 4) AS i
                   RETURN [x IN range(1, i) | x * 2] AS doubled
               } RETURN doubled"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [2] # doubled
        assert res[1][0] == [2, 4] # rels
        assert res[2][0] == [2, 4, 6] # rels
        assert res[3][0] == [2, 4, 6, 8] # rels

        q = """WITH 3 AS n
               CALL {
                   WITH *
                   RETURN [x IN range(1, n) WHERE x % 2 = 0 | x] AS evens
               }
               RETURN evens"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [2] # evens


    def test_46_reduce(self):
        q = """WITH 'foo' AS s
               CALL {
                   WITH *
                   RETURN toUpper(reverse(s)) AS val
               } RETURN val"""

        res = self.graph.query(q).result_set
        assert res[0][0] == "OOF" # val

        q = """WITH [1,2,3] AS list
               CALL {
                   WITH *
                   RETURN reduce(acc = 0, x IN list | acc + x) AS total
               }
               RETURN total"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 6 # total

    def test_47_type_boundries(self):
        # Divide-by-zero inside subquery
        q = """UNWIND [0, 1, 2] AS x
               CALL {
                   WITH x
                   RETURN 10 / x AS val
               }
               RETURN x, val"""

        try:
            self.graph.query(q).result_set
            assert False
        except Exception as e:
            pass

        # Accessing missing variable from parent
        q = """WITH 1 AS a
               CALL {
                   WITH *
                   RETURN b + 1 AS res
                }
                RETURN res"""
        try:
            self.graph.query(q).result_set
            assert False
        except Exception as e:
            pass

        # Type mismatch propagation
        q = """WITH '5' AS s
               CALL {
                   WITH s
                   RETURN s / 1 AS result
               }
               RETURN result"""

        try:
            self.graph.query(q).result_set
            assert False
        except Exception as e:
            pass

        # Using property access on non-node
        q = """WITH 1 AS a
               CALL {
                   RETURN a.v AS res
               }
               RETURN res"""

        try:
            self.graph.query(q).result_set
            assert False
        except Exception as e:
            pass

        # Null propagation check
        q = """WITH null AS n
               CALL {
                   WITH n
                   RETURN range(n, 99) AS v
               }
               RETURN v"""

        try:
            self.graph.query(q).result_set
            assert False
        except Exception as e:
            pass


    def test_48_limit_skip_order(self):
        q = """UNWIND range(1,10) AS i
               CALL {
                   WITH i
                   RETURN i AS j
                   ORDER BY i DESC
                   LIMIT 2
               }
               RETURN j
               ORDER BY j ASC"""

        res = self.graph.query(q).result_set
        assert len(res) == 10

        q = """CALL {
                   UNWIND range(1,5) AS x
                   RETURN x
                   ORDER BY x DESC
                   SKIP 2
                   LIMIT 1
               }
               RETURN x"""

        res = self.graph.query(q).result_set
        assert len(res) == 1
        assert res[0][0] == 3

        q = """UNWIND [3, 1, 2] AS a
               CALL {
                   WITH a
                   RETURN a AS val
                   ORDER BY val ASC
                   LIMIT 1
               }
               RETURN a, val
               ORDER BY a"""

        res = self.graph.query(q).result_set
        assert len(res) == 3
        assert res[0][0] == 1 # a
        assert res[0][1] == 1 # val
        assert res[1][0] == 2 # a
        assert res[1][1] == 2 # val
        assert res[2][0] == 3 # a
        assert res[2][1] == 3 # val

    def test_49_multiple_calls(self):
        self._start_with_n_nodes_and_r_paths()

        q = """WITH 1 AS a, 2 AS b
               CALL {
                   WITH a
                   RETURN a + 10 AS plus
               }
               CALL {
                   WITH b
                   RETURN b * 2 AS mult
               }
               RETURN a, b, plus, mult"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 1 # a
        assert res[0][1] == 2 # b
        assert res[0][2] == 11 # plus
        assert res[0][3] == 4 # mult

        q = """MATCH (n:N)
               WHERE n.v IS NOT NULL
               CALL {
                   WITH n
                   RETURN n.v AS val
               }
               CALL {
                   WITH n
                   RETURN n.v + 1 AS nextVal
               }
               RETURN val, nextVal"""

        res = self.graph.query(q).result_set
        assert len(res) > 0
        for row in res:
            assert row[0] + 1 == row[1]

    def test_50_Independent_call_chains(self):
        q = """CALL {
                   CALL {
                       RETURN 1 AS a
                   }
                   CALL {
                       RETURN 2 AS b
                   }
                   RETURN a + b AS sum
               } RETURN sum"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 3 # sum

    def test_51_union_limit_aggregation_interplay(self):
        q = """CALL {
                   RETURN 1 AS n
                   UNION
                   RETURN 2 AS n
                   UNION
                   RETURN 3 AS n
               }
               RETURN sum(n) AS total"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 6 # total

        q = """CALL {
                   RETURN 1 AS n
                   UNION ALL
                   RETURN 2 AS n
                   UNION ALL
                   RETURN 2 AS n
               }
               RETURN count(DISTINCT n) AS c"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 2 # c

        q = """CALL {
                   UNWIND range(1,10) AS x
                   RETURN x
                   UNION ALL
                   RETURN 5 AS x
               }
               RETURN collect(DISTINCT x) AS vals
               ORDER BY vals ASC"""

        res = self.graph.query(q).result_set
        assert res[0][0] == [1,2,3,4,5,6,7,8,9,10]

    def test_52_create_delete(self):
        pass
        # q = """CREATE (:Temp {v: 1}), (:Temp {v: 2})
        #        WITH *
        #        CALL {
        #            MATCH (t:Temp)
        #            DELETE t
        #            RETURN count(t) AS deleted
        #        }
        #        RETURN deleted"""

        # res = self.graph.query(q)
        # self.env.assertGreaterEqual(res.nodes_deleted, 2)

        #q = """CALL {
        #           CREATE (n:T {x:1})
        #           RETURN n
        #           UNION
        #           MATCH (m:T)
        #           DELETE m
        #           RETURN 0 AS n
        #       }
        #       RETURN n"""

        #res = self.graph.query(q)
        #self.env.assertEqual(res.nodes_created, 1)
        #self.env.assertEqual(res.nodes_deleted, 1)

    def test_53_nested_union(self):
        q = """CALL {
                   RETURN 1 AS x
                   UNION ALL
                   CALL {
                       RETURN 2 AS x
                       UNION ALL
                       RETURN 3 AS x
                   }
                   RETURN x
               }
               RETURN avg(x) AS avgX"""

        res = self.graph.query(q).result_set
        assert res[0][0] == 2 # avgX


    def test_54_writes_apply_to_every_input_row(self):
        """A subquery performing writes must apply them once per input row.

        A unit subquery used to run its write for the first input row only.
        The remaining rows still passed through, so the cardinality and the
        success reply looked right while the writes were silently dropped.
        """

        # DELETE inside a unit subquery removes every matched relationship,
        # not just the one belonging to the first row
        # https://github.com/FalkorDB/FalkorDB/issues/2159
        self.graph.delete()
        self.graph.query("""CREATE (a1:User {active: true}), (b1:User {active: false}),
                                   (a2:User {active: true}), (b2:User {active: false}),
                                   (a3:User {active: true}), (b3:User {active: false}),
                                   (a1)-[:FRIEND]->(b1),
                                   (a2)-[:FRIEND]->(b2),
                                   (a3)-[:FRIEND]->(b3)""")

        res = self.graph.query("""MATCH (a:User {active: true})-[r:FRIEND]->(b:User {active: false})
                                  CALL { WITH r DELETE r }""")
        assert res.relationships_deleted == 3
        self.get_res_and_assertEquals(
            "MATCH ()-[r:FRIEND]->() RETURN count(r)", [[0]])

        # the same when a filter selects a subset of the relationships: both
        # matching edges go, the third is untouched
        # https://github.com/FalkorDB/FalkorDB/issues/2164
        self.graph.delete()
        self.graph.query("""CREATE (n1:BugA {id: 1}), (n2:BugA {id: 2}),
                                   (n1)-[:E {w: 1}]->(n2),
                                   (n1)-[:E {w: 2}]->(n2),
                                   (n1)-[:E {w: 1}]->(n2)""")

        res = self.graph.query("""MATCH ()-[r:E]->() WHERE r.w = 1
                                  CALL { WITH r DELETE r }""")
        assert res.relationships_deleted == 2
        self.get_res_and_assertEquals(
            "MATCH ()-[r:E]->() RETURN count(r)", [[1]])

        # DETACH DELETE takes the same path: every active node and each of
        # their relationships go, leaving only the inactive endpoints
        # https://github.com/FalkorDB/FalkorDB/issues/2234
        self.graph.delete()
        self.graph.query("""CREATE (a1:U {active: true}), (b1:U {active: false}), (a1)-[:FRIEND]->(b1),
                                   (a2:U {active: true}), (b2:U {active: false}), (a2)-[:FRIEND]->(b2),
                                   (a3:U {active: true}), (b3:U {active: false}), (a3)-[:FRIEND]->(b3)""")

        res = self.graph.query("MATCH (a:U {active: true}) CALL { WITH a DETACH DELETE a }")
        assert res.nodes_deleted == 3
        assert res.relationships_deleted == 3
        self.get_res_and_assertEquals("MATCH (n:U) RETURN count(n)", [[3]])
        self.get_res_and_assertEquals("MATCH ()-[r:FRIEND]->() RETURN count(r)", [[0]])

        # MERGE runs per row as well, so each value of the driving list picks
        # its own branch: three creations and two matches
        # https://github.com/FalkorDB/FalkorDB/issues/2164
        self.graph.delete()
        self.graph.query("""CREATE (:Node {id: 1}), (:Node {id: 2}), (:Node {id: 3}),
                                   (:Node {id: 4}), (:Node {id: 5})""")

        res = self.graph.query("""UNWIND range(4, 8) AS i
                                  CALL {
                                      WITH i
                                      MERGE (n:Node {id: i})
                                        ON CREATE SET n.ctime = 1
                                        ON MATCH  SET n.mtime = 1
                                  }""")
        assert res.nodes_created == 3
        self.get_res_and_assertEquals("MATCH (n:Node) RETURN count(n)", [[8]])
        self.get_res_and_assertEquals(
            "MATCH (n:Node) WHERE n.ctime IS NOT NULL RETURN count(n)", [[3]])
        self.get_res_and_assertEquals(
            "MATCH (n:Node) WHERE n.mtime IS NOT NULL RETURN count(n)", [[2]])

        # a returning subquery that deletes must still emit one row per input
        # row rather than collapsing them into one
        # https://github.com/FalkorDB/FalkorDB/issues/1943
        self.graph.delete()
        self.graph.query("""CREATE (:Person {name: 'Alice'}), (:Person {name: 'Bob'}),
                                   (:Person {name: 'Charlie'})""")

        res = self.graph.query("""MATCH (p:Person)
                                  WITH p LIMIT 2
                                  CALL {
                                      WITH p
                                      DELETE p
                                      RETURN 1 AS deleted
                                  }
                                  RETURN deleted""")
        assert res.result_set == [[1], [1]]
        assert res.nodes_deleted == 2
        self.get_res_and_assertEquals("MATCH (p:Person) RETURN count(p)", [[1]])

    def test_54_1_where_after_a_write_does_not_starve_it(self):
        """A WHERE of a later MATCH filters the rows after the CALL {} body
        wrote, never before: the filter was pushed onto the rows feeding the
        write, so a constant-false WHERE skipped the write altogether
        (#748, #997). The node count must not depend on the predicate."""

        queries = [
            # https://github.com/FalkorDB/FalkorDB/issues/997
            "CALL { CREATE () } UNWIND 0 AS x MATCH () WHERE false RETURN 0",
            "CALL { CREATE () } UNWIND 0 AS x MATCH () WHERE (CASE WHEN true THEN false ELSE x END) RETURN 0",
            # https://github.com/FalkorDB/FalkorDB/issues/748
            "WITH 0 AS n0 CALL { MERGE () RETURN 0 AS n1 } MATCH () WHERE false RETURN 0",
            "WITH 0 AS n0 CALL { MERGE () RETURN 0 AS n1 } WITH * MATCH () WHERE false RETURN 0",
        ]
        for i, q in enumerate(queries):
            g = self.db.select_graph(f"where_after_write_{i}")
            res = g.query(q)
            assert res.nodes_created == 1, q
            assert res.result_set == [], q

        # A predicate on the outer rows runs after the writes of every row
        g = self.db.select_graph("where_after_write_outer")
        g.query("CREATE (:Z {v: 1}), (:Z {v: 2})")
        res = g.query("""UNWIND [1, 2] AS x
                                  CALL { CREATE (:T) }
                                  MATCH (n:Z) WHERE x = 2
                                  RETURN count(*)""")
        assert res.nodes_created == 2
        assert res.result_set == [[2]]

        res = g.query("""MATCH (a:Z)
                                  CALL { WITH a SET a.w = 1 }
                                  MATCH (b:Z) WHERE a.v = 5
                                  RETURN count(*)""")
        assert res.properties_set == 2
        assert res.result_set == [[0]]

    def test_55_body_variables_do_not_alias_the_imported_row(self):
        """A subquery body without an explicit `WITH` import must still be
        isolated from the outer row, not evaluate its own predicates against
        it."""

        self.graph.query("MATCH (n) DETACH DELETE n")
        self.graph.query("CREATE (:A:B {id: 1}), (:A:B {id: 2}), (:A:B {id: 3})")

        # The body's filter constrains `n`, never the imported `x`.
        expected = [[1, 1], [2, 1], [3, 1]]
        for body in ["MATCH (n:A:B {id: 1}) RETURN n.id AS id",
                     "MATCH (n:A:B) WHERE n.id = 1 RETURN n.id AS id"]:
            for imports in ["WITH x", "WITH *", ""]:
                self.get_res_and_assertEquals(
                    f"""MATCH (x:A:B) {imports}
                        CALL {{ {body} }}
                        RETURN x.id AS xid, id ORDER BY xid, id""",
                    expected)

        # A non-entity import used to make the same predicate raise a type
        # error, because `n.id` read the imported scalar.
        for value in ["1", "'q'"]:
            self.get_res_and_assertEquals(
                f"""WITH {value} AS keep
                    CALL {{ MATCH (n:A:B {{id: 1}}) RETURN n.id AS id }}
                    RETURN count(id) AS c""",
                [[1]])

        # The body's entry projection binds nothing here, so it hands the body
        # row count and correlation alone. Every result must still carry the
        # origin of the input row it belongs to, or the whole cross product
        # collapses onto the first `x`.
        self.get_res_and_assertEquals(
            """MATCH (x:A:B)
               WITH x
               CALL { MATCH (n:A:B) RETURN n.id AS id }
               RETURN x.id AS xid, id ORDER BY xid, id""",
            [[a, b] for a in (1, 2, 3) for b in (1, 2, 3)])
        self.get_res_and_assertEquals(
            """MATCH (x:A:B)
               WITH x
               CALL { RETURN 7 AS id }
               RETURN x.id AS xid, id ORDER BY xid""",
            [[1, 7], [2, 7], [3, 7]])

        # The same misresolution let a write in the body escape its filter.
        res = self.graph.query(
            """MATCH (x:A:B)
               WITH x
               CALL { MATCH (n:A:B {id: 1}) SET n.hit = true RETURN n.id AS id }
               RETURN count(*)""")
        assert res.properties_set == 1
        self.get_res_and_assertEquals(
            "MATCH (n) WHERE n.hit IS NOT NULL RETURN n.id ORDER BY n.id", [[1]])

    def test_56_body_scan_not_anchored_to_the_imported_row(self):
        """An unbound scan in the body must scan, not degrade into an expand
        out of whatever the outer scope imported."""

        self.graph.query("MATCH (n) DETACH DELETE n")
        self.graph.query("CREATE (:Hub), (:Leaf), (:Iso)")
        self.graph.query("""MATCH (h:Hub), (l:Leaf)
                            CREATE (h)-[:R]->(l), (h)-[:R]->(l), (h)-[:R]->(l),
                                   (h)-[:R]->(l), (h)-[:R]->(l), (l)-[:R]->(h)""")

        # Every count below used to track the out-degree of the imported node
        # (Hub 5, Leaf 1, Iso 0) or collapse to 0 for a non-node import.
        for imports in ["MATCH (a:Hub) WITH *",
                        "MATCH (a:Leaf) WITH *",
                        "MATCH (a:Iso) WITH *",
                        "MATCH (a:Hub) WITH a, 1 AS k",
                        "MATCH (a:Hub) WITH 1 AS k, a",
                        "MATCH (a:Leaf), (b:Hub) WITH a, b",
                        ""]:
            self.get_res_and_assertEquals(
                f"""{imports}
                    CALL {{ MATCH ()-[r]->() RETURN count(r) AS z }}
                    RETURN z""",
                [[6]])

        # The reported shape: a relationship CREATE anchored the body's
        # fixed-hop traversal to the freshly created edge, yielding 0 rows.
        self.graph.query("MATCH (n) DETACH DELETE n")
        self.graph.query("UNWIND range(0, 7) AS i CREATE (:l10:l5 {id: i})")
        self.graph.query("""UNWIND range(0, 7) AS i
                            MATCH (a {id: i})
                            UNWIND [1, 2, 3, 4] AS d
                            MATCH (b {id: ((i + d) % 8)})
                            CREATE (a)-[:R]->(b)""")
        self.get_res_and_assertEquals(
            """CREATE (a:Seed)-[:R]->(b:Seed)
               WITH *
               CALL { MATCH p = (n3:l10)-[]-(n4:l5) RETURN 1 AS z }
               RETURN count(*) AS c""",
            [[64]])

    def test_57_union_branch_variables_do_not_alias_outer_ones(self):
        # The branches of a UNION inside CALL {} have their own scopes: a
        # branch variable must not read the record slot of an outer one.
        self.graph.delete()
        self.graph.query("CREATE (:A {v:1})-[:R]->(:B {v:0}), (:B {v:5})")

        self.get_res_and_assertEquals(
            """MATCH (n:A)
               CALL { MATCH (q:B) RETURN q UNION MATCH (q:B) RETURN q }
               RETURN n.v, q.v ORDER BY q.v""",
            [[1, 0], [1, 5]])

        self.get_res_and_assertEquals(
            """MATCH (n:A)
               CALL { MATCH (q:B) RETURN q UNION ALL MATCH (q:B) RETURN q }
               RETURN n.v, q.v ORDER BY q.v""",
            [[1, 0], [1, 0], [1, 5], [1, 5]])

        self.get_res_and_assertEquals(
            """MATCH (n)
               CALL { MATCH (q:B) RETURN q.v AS qv UNION ALL MATCH (q:A) RETURN q.v AS qv }
               RETURN n.v, qv ORDER BY n.v, qv""",
            [[0, 0], [0, 1], [0, 5], [1, 0], [1, 1], [1, 5], [5, 0], [5, 1], [5, 5]])

        self.get_res_and_assertEquals(
            """MATCH (n:A)
               CALL { MATCH (q:B) RETURN q.v AS x UNION MATCH (q:A) RETURN q.v AS x }
               WITH n, x MATCH (m:B) RETURN n.v, x, m.v ORDER BY x, m.v""",
            [[1, 0, 0], [1, 0, 5], [1, 1, 0], [1, 1, 5], [1, 5, 0], [1, 5, 5]])

    def _graph_contents(self):
        """Every node (labels, properties) and relationship (type,
        properties), order-independent."""
        nodes = self.graph.query(
            "MATCH (n) RETURN labels(n), properties(n)").result_set
        edges = self.graph.query(
            "MATCH ()-[r]->() RETURN type(r), properties(r)").result_set
        return (sorted(map(str, nodes)), sorted(map(str, edges)))

    def test_58_deleted_ids_are_not_reused_within_the_query(self):
        """#3164: a CALL body commits once per input row. An id its DELETE
        freed must not be handed to a node the next invocation creates, because
        the next input row still holds the old node: its DELETE would remove the
        NEW node, and its labels/properties would be read from the wrong
        entity. Deleting an already-deleted entity is a no-op (Neo4j), and each
        entity counts once in `Nodes deleted`."""

        self.graph.query("MATCH (n) DETACH DELETE n")
        self.graph.query("CREATE (:N {id:16}), (:N {id:120}), (:N {id:40})")
        freed_id = self.graph.query(
            "MATCH (a:N {id: 16}) RETURN id(a)").result_set[0][0]

        res = self.graph.query(
            """UNWIND [1, 2, 3] AS i
               MATCH (a:N {id: 16})
               CALL {
                   WITH a DETACH DELETE a RETURN 0 AS x
                   UNION
                   WITH i CREATE (:New {i: i}) RETURN 1 AS x
               }
               RETURN i, x ORDER BY i, x""")
        assert res.result_set == [[1, 0], [1, 1], [2, 0], [2, 1], [3, 0], [3, 1]]
        assert res.nodes_created == 3
        assert res.nodes_deleted == 1

        assert self.graph.query("MATCH (a:N {id: 16}) RETURN count(a)").result_set == [[0]]
        assert self.graph.query("MATCH (a:New) RETURN a.i ORDER BY a.i").result_set == [[1], [2], [3]]
        # No node the query created took the id its DELETE freed (the
        # corruption of #3164 was exactly that reuse).
        new_ids = [r[0] for r in self.graph.query(
            "MATCH (a:New) RETURN id(a)").result_set]
        assert len(set(new_ids)) == 3
        assert not freed_id in new_ids
        assert self.graph.query("MATCH (a:N) RETURN a.id ORDER BY a.id").result_set == [[40], [120]]
        assert self.graph.query("MATCH (a) RETURN count(a)").result_set == [[5]]

        # The ids are ordinary free ids again for the next query.
        res = self.graph.query("CREATE (:After)")
        assert res.nodes_created == 1

    def test_59_deleted_relationship_ids_are_not_reused_within_the_query(self):
        self.graph.query("MATCH (n) DETACH DELETE n")
        self.graph.query(
            """CREATE (a:N {id:1}), (b:N {id:2}),
                      (a)-[:R {id:1}]->(b), (a)-[:R {id:2}]->(b),
                      (a)-[:R {id:3}]->(b)""")
        freed_id = self.graph.query(
            "MATCH ()-[r:R {id: 1}]->() RETURN id(r)").result_set[0][0]

        res = self.graph.query(
            """UNWIND [1, 2, 3] AS i
               MATCH (:N {id: 1})-[r:R {id: 1}]->()
               CALL {
                   WITH r DELETE r RETURN 0 AS x
                   UNION
                   WITH i
                   MATCH (a:N {id: 1}), (b:N {id: 2})
                   CREATE (a)-[:NEW {i: i}]->(b)
                   RETURN 1 AS x
               }
               RETURN i, x ORDER BY i, x""")
        assert len(res.result_set) == 6
        assert res.relationships_created == 3
        assert res.relationships_deleted == 1
        assert self.graph.query(
                "MATCH ()-[r]->() RETURN type(r), r.id, r.i ORDER BY type(r), r.id, r.i"
            ).result_set == [["NEW", None, 1], ["NEW", None, 2], ["NEW", None, 3],
             ["R", 2, None], ["R", 3, None]]
        new_ids = [r[0] for r in self.graph.query(
            "MATCH ()-[r:NEW]->() RETURN id(r)").result_set]
        assert len(set(new_ids)) == 3
        assert not freed_id in new_ids

    def test_60_nested_call_and_merge_do_not_reuse_deleted_ids(self):
        queries = [
            # nested CALL
            """UNWIND [1, 2, 3] AS i
               MATCH (a:N {id: 1})
               CALL {
                   WITH a, i
                   CALL {
                       WITH a DETACH DELETE a RETURN 0 AS y
                       UNION
                       WITH i CREATE (:New {i: i}) RETURN 1 AS y
                   }
                   RETURN y
               }
               RETURN i, y""",
            # MERGE in the body
            """UNWIND [1, 2, 3] AS i
               MATCH (a:N {id: 1})
               CALL {
                   WITH a DETACH DELETE a RETURN 0 AS y
                   UNION
                   WITH i MERGE (:New {i: i}) RETURN 1 AS y
               }
               RETURN i, y""",
            # delete and create in the same body, one segment
            """UNWIND [1, 2, 3] AS i
               MATCH (a:N {id: 1})
               CALL {
                   WITH a, i
                   DETACH DELETE a
                   CREATE (:New {i: i})
                   RETURN 1 AS y
               }
               RETURN i, y""",
        ]
        for q in queries:
            self.graph.query("MATCH (n) DETACH DELETE n")
            self.graph.query(
                "CREATE (a:N {id: 1})-[:R]->(b:N {id: 2}), (a)-[:R]->(b)")
            res = self.graph.query(q)
            assert res.nodes_created == 3
            assert res.nodes_deleted == 1
            assert res.relationships_deleted == 2
            assert self.graph.query(
                    "MATCH (n) RETURN labels(n), n.id, n.i ORDER BY n.id, n.i"
                ).result_set == [[["N"], 2, None], [["New"], None, 1], [["New"], None, 2],
                 [["New"], None, 3]]

    def test_62_issue_3164_query(self):
        """The reported query: the second branch's creates were shifted onto
        ids the first branch's deletes had just freed, leaving unlabeled
        nodes and deleting freshly created ones."""
        # A graph of its own: `db.relationshipTypes()` feeds the outer rows, so
        # the types other tests left behind would change the row counts.
        g = self.db.select_graph(GRAPH_ID + "_3164")
        g.query(
            """CREATE (s:S {id:93}), (v:V {id:61,k9:true}),
                      (n0:N {id:16,k7:'jUKnRFZAA'}), (n1:N {id:120,k6:'c'}),
                      (n2:N {id:40}), (u:U {id:94,k5:false,klist:['Glgbw']}),
                      (m:l2:l7:l3:l5:l1:l9 {id:96})""")
        g.query(
            """MATCH (s {id:93}), (v {id:61}), (n0 {id:16}), (n1 {id:120}),
                     (n2 {id:40}), (u {id:94}), (m {id:96})
               CREATE (s)-[:rt7 {id:3,k8:'GI'}]->(v),
                      (n0)-[:rt0 {id:72,k8:'XL'}]->(v),
                      (n0)-[:rt9 {id:19,k8:'a'}]->(n1),
                      (n2)-[:R {id:50}]->(u),
                      (n2)-[:R3 {id:160,klist:[]}]->(n2),
                      (n2)-[:R {id:51}]->(n0),
                      (m)-[:rt10 {k2:'wbXu',k6:'c'}]->(n1)""")
        res = g.query(
            """MATCH p0=({id:93})-[r0:rt7 {id:3}]->({k9:true})
                     <-[r1:rt0 {id:72}]-
                     (n0 {k7:'jUKnRFZAA'})-[r2:rt9]->(n1),
                     ({k5:false,klist:['Glgbw']})<-[]-
                     (n2)<-[r3]-(n2)-[]->(n0),(n1)
               CALL db.relationshipTypes() YIELD relationshipType AS alias0
               CALL algo.BFS(n0,2,'rt0') YIELD nodes AS alias1
               UNWIND CASE WHEN r3.klist IS NULL THEN [] ELSE [r3.klist] END AS alias2
               WITH *
               MATCH (:l2:l7:l3:l5:l1:l9)-[:rt10 {k2:'wbXu',k6:'c'}]->(n1)
               WHERE NOT (((true XOR true)
                           OR (toStringOrNull(n1.k6) <= toStringOrNull(r2.k8)))
                          OR (toStringOrNull(r0.k8) CONTAINS 'hD'))
               CALL {
                 WITH n0,n1,n2,alias1
                 DETACH DELETE n2,n0
                 RETURN n1 AS n3, alias1 AS alias3,
                        toFloatOrNull(n1.k3) AS alias4,
                        toIntegerOrNull(n1.k5) AS alias5,
                        right(toStringOrNull(n1.k2),1) AS alias6
                 UNION
                 FOREACH (elem IN [true,false] | CREATE (:l0 {k11:elem}))
                 MERGE (:l6 {id:130})-[:rt8 {id:514}]->(:l8 {id:131})
                 CREATE (:l6 {id:132})
                 RETURN null AS n3, null AS alias3, null AS alias4,
                        null AS alias5, null AS alias6
               }
               RETURN count(*) AS c""")
        # 6 outer rows x 2 branches (deleting twice is a no-op, row continues).
        assert res.result_set == [[12]]
        assert res.nodes_deleted == 2
        assert res.relationships_deleted == 5
        # per invocation: 2 x :l0 and one :l6 {id:132}; the MERGE creates once.
        assert res.nodes_created == 6 * 3 + 2

        # No unlabeled nodes, the deleted ones are gone, the created ones survive.
        assert g.query(
                "MATCH (n) WHERE size(labels(n)) = 0 RETURN count(n)").result_set == [[0]]
        assert g.query("MATCH (n) WHERE n.id IN [16, 40] RETURN count(n)").result_set == [[0]]
        assert g.query(
                "MATCH (n:l0) RETURN count(n)").result_set == [[12]]
        assert g.query(
                "MATCH (n:l6 {id:132}) RETURN count(n)").result_set == [[6]]
        assert g.query(
                "MATCH (n:l6 {id:130})-[:rt8]->(m:l8 {id:131}) RETURN count(n)").result_set == [[1]]
        g.delete()

    def test_63_cancelled_creation_ids_are_not_reused_within_the_query(self):
        """#3164: a creation cancelled by a DELETE in the same segment returns
        its id to the free set. A later segment of the query must not hand that
        id out, since the row still carries the stale node/relationship and a
        later DELETE of it would remove the new entity."""

        g = self.graph
        g.query("MATCH (n) DETACH DELETE n")
        res = g.query(
            """CREATE (a:N) DELETE a
               WITH a
               CALL { CREATE (:X) }
               CREATE (c:Y)
               DELETE a
               RETURN count(*)""")
        assert res.result_set == [[1]]
        assert g.query("MATCH (n) RETURN labels(n) ORDER BY labels(n)").result_set == [[['X']], [['Y']]]

        # cancelled by the cascade of a node delete
        g.query("MATCH (n) DETACH DELETE n")
        g.query(
            """CREATE (a:N)-[r:R]->(c:N) DELETE a
               WITH a, r
               CALL { CREATE (:X)-[:Q]->(:X) }
               CALL { CREATE (:X)-[:Q2]->(:X) }
               DELETE r
               RETURN count(*)""")
        assert g.query("MATCH ()-[r]->() RETURN type(r) ORDER BY type(r)").result_set == [['Q'], ['Q2']]
        assert g.query("MATCH (n:X) RETURN count(n)").result_set == [[4]]

    def test_64_body_varlen_marks_do_not_reach_an_outer_path(self):
        """`r.prop` binds on a variable-length relationship `[r*]` and is a
        type error on a named path. A named path in the outer query that gets
        the scope and id a body's `[r*]` had must still be a path, as in C."""

        g = self.graph
        g.query("MATCH (n) DETACH DELETE n")
        g.query("CREATE (:N {name: 'a'})-[:R {name: 'r1'}]->(:N {name: 'b'})-[:R {name: 'r2'}]->(:N {name: 'c'})")

        # In the body, `r` is id 3 of scope 1, after `u0`, `u1` and `u2`.
        # After the body, `WITH c, 1 AS k1, 2 AS k2` opens scope 1 again, so
        # `p` is id 3 of scope 1 as well. The id differs from the scope id so
        # that the check depends on which part of the key is the scope.
        # This engine raises the same error when it reads `p.name`, so the
        # CASE keeps the read out: the error must come from binding `p.name`.
        self.expect_error(
            """CALL { UNWIND [1] AS u0 UNWIND [1] AS u1 UNWIND [1] AS u2
                      MATCH (a)-[r*]->(b) RETURN count(*) AS c }
               WITH c, 1 AS k1, 2 AS k2
               MATCH p = ()-->()
               RETURN CASE WHEN false THEN p.name END AS x""",
            "Type mismatch: expected Map, Node, Edge, Datetime, Date, Time, Duration, Null, or Point but was Path")

    # OPTIONAL MATCH filter placement inside CALL {} bodies and UNION branches. Every query goes through checked_query.query, which also runs reads on GRAPH.RO_QUERY and GRAPH.RECORD.
    def test_call_optional_match_filter_not_pushed_with_outer_variable_ids(self):
        """A filter in an OPTIONAL MATCH inside a CALL {} body must stay on the
        body's own rows: variable ids are per scope, so the body's `n` must not
        pass for an outer variable with the same id (#2728)."""
        query(self.checked_graph, "UNWIND range(1, 3) AS i CREATE (:A:B {id: i})", write=True)

        res = query(self.checked_graph,
            "MATCH (x:A:B) CALL { OPTIONAL MATCH (n:A:B {id: 3}) RETURN n.id AS nid }"
            " RETURN x.id, nid ORDER BY x.id"
        )
        assert res.result_set == [[1, 3], [2, 3], [3, 3]]

        res = query(self.checked_graph,
            "MATCH (x:A:B) CALL { WITH x OPTIONAL MATCH (n:A:B) WHERE n.id = x.id + 1"
            " RETURN n.id AS nid } RETURN x.id, nid ORDER BY x.id"
        )
        assert res.result_set == [[1, 2], [2, 3], [3, None]]

        # The query from #2728.
        res = query(self.checked_graph,
            """
            UNWIND [1] AS alias0
            CALL { WITH * RETURN alias0 AS alias1, range(0, 4) AS alias2, range(9, 16, 1) AS alias3 SKIP 0 }
            CREATE ({id: 135})
            WITH alias0, alias3, alias2, alias1 AS alias4,
                 toBooleanOrNull(range(23, 9, -3)) AS alias5, localTime('12:00:00') AS alias6
            WHERE true
            CALL {
                WITH alias3, alias2, alias6
                OPTIONAL MATCH (n0)<-[r0:rt11]-(n1 {k6: '9'}), (n0), p0 = (n0)<-[:rt3]-()
                WHERE size(r0.k9) >= 0
                RETURN n1 AS n2, r0 AS r1, p0 AS p1, alias6 AS alias7, alias3 AS alias8,
                       alias2 AS alias9, list.insertListElements(labels(n1), [0], 0, false) AS alias10
            }
            CALL db.relationshipTypes() YIELD relationshipType AS alias11
            RETURN n2
            """,
            write=True,
        )
        assert res.result_set == []

    def test_call_optional_match_filter_after_pattern_predicate(self):
        """A pattern predicate (SemiApply / AntiSemiApply) in the left branch
        contributes only its input's variables; its existence sub-plan's anonymous
        entities must not pass for the body's variables (#2728)."""
        query(self.checked_graph,
            "CREATE (a:A:B {id: 1})-[:R]->(:A:B {id: 2}), (:A:B {id: 3})", write=True
        )

        for pred in ["(x)-[:R]->()", "NOT (x)-[:R]->()", "(x)-[:R]->(:B) OR x.id > 2"]:
            res = query(self.checked_graph,
                f"MATCH (x:A:B) WHERE {pred} CALL {{ OPTIONAL MATCH (n:A:B {{id: 3}})"
                " RETURN n.id AS nid } RETURN x.id, nid ORDER BY x.id"
            )
            expected = {
                "(x)-[:R]->()": [[1, 3]],
                "NOT (x)-[:R]->()": [[2, 3], [3, 3]],
                "(x)-[:R]->(:B) OR x.id > 2": [[1, 3], [3, 3]],
            }[pred]
            assert res.result_set == expected

            res = query(self.checked_graph,
                f"MATCH (x:A:B) WHERE {pred} OPTIONAL MATCH (n:A:B) WHERE n.id = 3"
                " RETURN x.id, n.id ORDER BY x.id"
            )
            assert res.result_set == [[r[0], 3] for r in expected]

    def test_union_branch_optional_match_filter_keeps_anonymous_scan(self):
        """A `WHERE` on an OPTIONAL MATCH inside a UNION branch of a CALL {} stays
        above the anonymous node's scan: the branch's `_anon_0` shares its id with
        an outer variable, and was pushed onto the scan's Argument, where it is
        unbound ("Variable _anon_0 not found", #2742)."""
        query(self.checked_graph, "CREATE (:L {k0: true})", write=True)

        body = """
            MATCH (n0:L)
            CALL { WITH * RETURN n0 AS n1 }
            CALL {
                WITH n0, n1
                RETURN n0 AS n2
                UNION
                OPTIONAL MATCH ({k0: true}), ()
                WHERE true
                %s
                RETURN null AS n2
            }
            RETURN id(n0), id(n1), id(n2) ORDER BY id(n2)
        """
        for barrier in ["", "CALL { RETURN 0 AS __barrier }"]:
            res = query(self.checked_graph, body % barrier)
            assert res.result_set == [[0, 0, 0], [0, 0, None]]
