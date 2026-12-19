import pytest
from common import *
from index_utils import *

GRAPH_ID = "point"

class testPath():
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def assert_distance(self, a, b, expected_distance):
        # A is 18.07 km away from B
        q = """WITH point({latitude:%f, longitude:%f}) AS a,
        point({latitude:%f, longitude:%f}) AS b
        RETURN distance(a, b)""" % (a['lat'], a['lon'], b['lat'], b['lon'])

        distance = self.graph.query(q).result_set[0][0]
        error_rate = 0.1 * expected_distance
        assert distance == pytest.approx(expected_distance, abs=error_rate)

    def test_point_distance(self):
        # 0 m apart
        a = {'lat': 32.070794860, 'lon': 34.820751118}
        expected_distance = 0
        self.assert_distance(a, a, expected_distance)

        # 160 m apart
        a = {'lat': 32.070794860, 'lon': 34.820751118}
        b = {'lat': 32.070109656, 'lon': 34.822351298}
        expected_distance = 160
        self.assert_distance(a, b, expected_distance)

        # 11352 km apart
        a = {'lat': 32.070794860, 'lon': 34.820751118}
        b = {'lat': 30.621734079, 'lon': -96.33775507}
        expected_distance = 11352120
        self.assert_distance(a, b, expected_distance)

        # antipodal points: half the circumference; the haversine term rounds
        # just above 1 here and used to produce NaN
        a = {'lat': -88.3, 'lon': -180}
        b = {'lat': 88.3, 'lon': 0}
        expected_distance = 20037518
        self.assert_distance(a, b, expected_distance)

    def test_point_distance_alias(self):
        q = """WITH point({latitude: 32.070794860, longitude: 34.820751118}) AS a,
                    point({latitude: 32.070109656, longitude: 34.822351298}) AS b
               RETURN distance(a, b),
                      point.distance(a, b),
                      point.distance(a, a),
                      point.distance(a, null),
                      point.distance(null, b)"""
        row = self.graph.query(q).result_set[0]
        self.env.assertAlmostEqual(row[0], row[1], 1e-9)
        self.env.assertEqual(row[2], 0)
        self.env.assertEqual(row[3], None)
        self.env.assertEqual(row[4], None)
        with self.env.assertRaises(ResponseError):
            self.graph.query("RETURN point.distance(1, point({latitude: 0, longitude: 0}))")

    def test_point_values(self):
        try:
            # latitude > 90
            q = "RETURN point({latitude:90.1, longitude:20}) AS p"
            res = self.graph.query(q)
            assert(False)
        except Exception as e:
            # Expecting an error.
            assert 'latitude should be within' in str(e)

        try:
            # latitude < -90
            q = "RETURN point({latitude:-90.1, longitude:20}) AS p"
            res = self.graph.query(q)
            assert(False)
        except Exception as e:
            # Expecting an error.
            assert 'latitude should be within' in str(e)

        try:
            # longitude > 180
            q = "RETURN point({latitude:10, longitude:180.1}) AS p"
            res = self.graph.query(q)
            assert(False)
        except Exception as e:
            # Expecting an error.
            assert 'longitude should be within' in str(e)

        try:
            # longitude < -180
            q = "RETURN point({latitude:10, longitude:-180.1}) AS p"
            res = self.graph.query(q)
            assert(False)
        except Exception as e:
            # Expecting an error.
            assert 'longitude should be within' in str(e)

    def test_point_map_errors(self):
        # the same map gets C's error whether it is written in the call or
        # passed in as a value
        cases = [
            ("{latitude: null, longitude: 1}",
             "'latitude' and 'longitude' values in point map were not both valid numerics"),
            ("{latitude: 1, longitude: 'a'}",
             "'latitude' and 'longitude' values in point map were not both valid numerics"),
            ("{latitude: 1}",
             "A point map should have 2 elements, latitude and longitude"),
            ("{}",
             "A point map should have 2 elements, latitude and longitude"),
            ("{latitude: 1, longitude: 2, x: 3}",
             "A point map should have 2 elements, latitude and longitude"),
            ("{Latitude: 1, longitude: 2}",
             "Did not find 'latitude' value in point map"),
            ("{latitude: 1, Longitude: 2}",
             "Did not find 'longitude' value in point map"),
            ("{latitude: 90.0000001, longitude: 2}",
             "latitude should be within the -90 to 90 range"),
            ("{latitude: 1, longitude: -180.0000001}",
             "longitude should be within the -180 to 180 range"),
        ]
        for m, expected in cases:
            for q in [f"RETURN point({m})", f"WITH {m} AS m RETURN point(m)"]:
                try:
                    self.graph.query(q)
                    assert False, q
                except ResponseError as e:
                    assert str(e) == expected, q

    def test_point_index_lookup(self):
        home = {'lat': 32.070794860, 'lon': 34.820751118}
        univ = {'lat': 30.621734079, 'lon': -96.33775507}
        kiosk = {'lat': 32.07011414663042, 'lon': 34.82235394761603}
        austin = {'lat': 30.274919961709788, 'lon': -97.7403239617543}
        miradouro = {'lat': 37.854010999507736, 'lon': -25.775820972037057}

        # create index over location
        create_node_range_index(self.graph, 'N', 'loc', sync=True)

        # create 2 points: 'home' and 'univ'
        q = """create (:N {name:'home', loc:point({ latitude:%f, longitude:%f })})""" % (home['lat'], home['lon'])
        self.graph.query(q)
        q = """create (:N {name:'univ', loc:point({ latitude:%f, longitude:%f })})""" % (univ['lat'], univ['lon'])
        self.graph.query(q)

        # validate that the entities were created and can be returned properly
        q = """match (n:N) RETURN n.name, n.loc ORDER BY n.name"""
        actual_result = self.graph.query(q)
        assert actual_result.result_set[0][0] == "home"
        assert actual_result.result_set[0][1]["latitude"] == pytest.approx(32.070794860, abs=1e-5)
        assert actual_result.result_set[0][1]["longitude"] == pytest.approx(34.820751118, abs=1e-5)

        assert actual_result.result_set[1][0] == "univ"
        assert actual_result.result_set[1][1]["latitude"] == pytest.approx(30.621734079, abs=1e-5)
        assert actual_result.result_set[1][1]["longitude"] == pytest.approx(-96.33775507, abs=1e-5)

        idx_q = """MATCH (n:N) WHERE distance(n.loc, point({latitude:%f, longitude:%f})) < %d RETURN n.name"""
        none_idx_q = """MATCH (n) WHERE distance(n.loc, point({latitude:%f, longitude:%f})) < %d RETURN n.name"""

        # make sure index is being utilized
        plan = str(self.graph.explain(idx_q % (32.12, 43.32, 100)))
        assert 'Index Scan' in plan

        # near kiosk (200m)
        distance = 200
        idx_res = self.graph.query(idx_q % (kiosk['lat'], kiosk['lon'], distance)).result_set
        none_idx_res = self.graph.query(none_idx_q % (kiosk['lat'], kiosk['lon'], distance)).result_set

        # expecting just a single result: 'home'
        assert len(idx_res) == 1
        assert idx_res == none_idx_res
        assert idx_res[0][0] == 'home'

        # near "Miradouro do Cerrado das Freiras" (100km)
        # expecting no results
        distance = 100000
        idx_res = self.graph.query(idx_q % (miradouro['lat'], miradouro['lon'], distance)).result_set
        none_idx_res = self.graph.query(none_idx_q % (miradouro['lat'], miradouro['lon'], distance)).result_set
        assert idx_res == none_idx_res
        assert len(idx_res) == 0

        # near Austin Texas (200km)
        # expecting just a single result: 'univ'
        distance = 200000
        idx_res = self.graph.query(idx_q % (austin['lat'], austin['lon'], distance)).result_set
        none_idx_res = self.graph.query(none_idx_q % (austin['lat'], austin['lon'], distance)).result_set
        assert idx_res == none_idx_res
        assert len(idx_res) == 1
        assert idx_res[0][0] == 'univ'


        # return all nodes
        q = """MATCH (n:N) WHERE  %d < distance(n.loc, point({latitude:%f, longitude:%f})) RETURN n.name"""
        distance = 0
        res = self.graph.query(q % (distance, austin['lat'], austin['lon'])).result_set
        assert len(res) == 2
        assert res == [['home'], ['univ']]

    def test_nested_point(self):
        expected_value = [{'latitude':32, 'longitude':34}]
        # point as an array element
        q = "RETURN [point({latitude:32, longitude:34})]" 
        res = self.graph.query(q)
        assert res.result_set[0][0] == expected_value

        # test setting an array with a point as an entity attribute
        q = "CREATE (n:L {v: [point({latitude:32, longitude:34})]}) RETURN n.v"
        res = self.graph.query(q)
        assert res.result_set[0][0] == expected_value

        # update expected value
        expected_value = [{'latitude':34, 'longitude':35}]
        # update existing node, place a different point in its array
        q = "MATCH (n:L) SET n.v = [point({latitude:34, longitude:35})] RETURN n.v"
        res = self.graph.query(q)
        assert res.result_set[0][0] == expected_value

        # order a list of points
        expected_value = [
        {'latitude':32, 'longitude':31},
        {'latitude':31, 'longitude':32},
        {'latitude':32, 'longitude':32},
        {'latitude':33, 'longitude':35},
        {'latitude':29, 'longitude':36}
        ]

        q = """UNWIND [
        point({latitude:33, longitude:35}),
        point({latitude:32, longitude:31}),
        point({latitude:32, longitude:32}),
        point({latitude:31, longitude:32}),
        point({latitude:29, longitude:36})] AS p
        WITH p ORDER BY p RETURN collect(p)"""

        res = self.graph.query(q)
        assert res.result_set[0][0] == expected_value

        expected_value = "point({latitude: 32.000000, longitude: 34.000000})"
        q = "RETURN tostring(point({latitude:32, longitude:34}))"
        res = self.graph.query(q)
        assert res.result_set[0][0] == expected_value

    def test_point_coordinates(self):
        # read latitude
        expected_value = 32.070794860
        q = "RETURN point({latitude:32.070794860, longitude:34.820751118}).latitude"
        res = self.graph.query(q).result_set[0]
        assert float(res[0]) == pytest.approx(expected_value, abs=1e-5)

        # read longitude
        expected_value = 34.820751118
        q = "RETURN point({latitude:32.070794860, longitude:34.820751118}).longitude"
        res = self.graph.query(q).result_set[0]
        assert float(res[0]) == pytest.approx(expected_value, abs=1e-5)

        # with point, return latitude
        expected_value = 3
        q = "WITH point({latitude: 3, longitude: 4}) AS p RETURN p.latitude"
        res = self.graph.query(q).result_set[0]
        assert float(res[0]) == pytest.approx(expected_value, abs=1e-5)

        # with point, return longitude
        expected_value = 5
        q = "WITH point({latitude: 3, longitude: 5}) AS p RETURN p.longitude"
        res = self.graph.query(q).result_set[0]
        assert float(res[0]) == pytest.approx(expected_value, abs=1e-5)

        # match, return coordinates
        q = "CREATE (e1:Employer {loc:point({latitude:10.1, longitude:20.3})})"
        res = self.graph.query(q)
        expected_value = 10.1
        q = "MATCH (e1:Employer) RETURN e1.loc.latitude"
        res = self.graph.query(q).result_set[0]
        assert float(res[0]) == pytest.approx(expected_value, abs=1e-5)
        expected_value = 20.3
        q = "MATCH (e1:Employer) RETURN e1.loc.longitude"
        res = self.graph.query(q).result_set[0]
        assert float(res[0]) == pytest.approx(expected_value, abs=1e-5)

        # read invalid key
        q = "RETURN point({latitude:32.070794860, longitude:34.820751118}).v"
        res = self.graph.query(q)
        assert res.result_set == [[None]]
