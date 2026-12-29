from common import *
from datetime import datetime, date, time, timezone
from dateutil.relativedelta import relativedelta

from checked_query import delete_graph, query_exception

GRAPH_ID = "temporal_test"

class testTemporalLocalTime(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    # test localtime construction from individual components
    def test_localtime_component_construction(self):
        test_cases = [
                ({'hour': 12},                                                                                        '12:00:00'),
                ({'hour': 12, 'minute': 31},                                                                          '12:31:00'),
                ({'hour': 12, 'minute': 31, 'second': 14},                                                            '12:31:14'),
                ({'hour': 12, 'minute': 31, 'second': 14, 'millisecond': 645},                                        '12:31:14'),
                ({'hour': 12, 'minute': 31, 'second': 14, 'microsecond': 645876},                                     '12:31:14'),
                ({'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 645876123},                                   '12:31:14'),
                ({'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 789, 'millisecond': 123, 'microsecond': 456}, '12:31:14')
        ]

        query = "RETURN localtime($time)"
        for map_input, expected in test_cases:
            # Construct the map string for the Cypher query
            result = self.graph.query(query, {'time': map_input})
            actual = str(result.result_set[0][0])
            assert actual == expected

    def test_localtime_from_string(self):
        test_cases = [
                ('21',           '21:00:00'),
                ('2140',         '21:40:00'),
                ('21:40',        '21:40:00'),
                ('214032',       '21:40:32'),
                ('21:40:32',     '21:40:32'),
                ('214032.142',   '21:40:32'),
                ('21:40:32.143', '21:40:32')
        ]

        for str_input, expected in test_cases:
            query = f"RETURN localtime($str)"
            result = self.graph.query(query, {'str': str_input})
            actual = str(result.result_set[0][0])
            assert actual == expected

    def test_localtime_components(self):
        q = """WITH localtime({hour: 12, minute: 31, second: 14, nanosecond: 645876123}) AS d
               RETURN d.hour, d.minute, d.second"""

        res = self.graph.query(q).result_set
        actual_hour   = res[0][0]
        actual_minute = res[0][1]
        actual_second = res[0][2]

        assert actual_hour == 12
        assert actual_minute == 31
        assert actual_second == 14

    def test_localtime_to_from_string(self):
        q = """WITH localtime({hour: 12, minute: 31, second: 14}) AS d
               RETURN toString(d) AS ts, localtime(toString(d)) = d AS b"""

        res = self.graph.query(q).result_set
        ts = res[0][0]
        b  = res[0][1]

        assert b
        assert str(ts) == '12:31:14'

    def test_localtime_compare(self):
        q = """WITH localtime({hour: 10, minute: 35}) AS x,
                    localtime({hour: 12, minute: 31, second: 14}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert not gt
        assert lt
        assert not ge
        assert le
        assert not e

class testTemporalDate(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    # test date construction from individual components
    def test_date_component_construction(self):
        test_cases = [
            ({'year': 1984},                                   '1984-01-01'),
            ({'year': 1984, 'month': 10},                      '1984-10-01'),
            ({'year': 1984, 'week': 10},                       '1984-03-05'),
            ({'year': 1984, 'month': 10, 'day': 11},           '1984-10-11'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3},       '1984-03-07'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45}, '1984-08-14'),
            ({'year': 1984, 'quarter': 3 },                    '1984-07-01'),
            #({'year': 1984, 'ordinalDay': 202},                '1984-07-20'),
        ]

        query = "RETURN date($date)"
        for map_input, expected in test_cases:
            # Construct the map string for the Cypher query
            result = self.graph.query(query, {'date': map_input})
            actual = str(result.result_set[0][0])
            assert actual == expected

    def test_date_from_string(self):
        test_cases = [
          ('2015',       '2015-01-01'),
          ('201507',     '2015-07-01'),
          ('2015202',    '2015-07-21'),
          #('2015W30',    '2015-07-20'),
          ('2015-07',    '2015-07-01'),
          #('2015-202',   '2015-07-21'),
          #('2015W302',   '2015-07-21'),
          ('2015-W30',   '2015-07-20'),
          ('20150721',   '2015-07-21'),
          ('2015-07-21', '2015-07-21'),
          ('2015-W30-2', '2015-07-21')
        ]

        for str_input, expected in test_cases:
            query = f"RETURN date($str)"
            result = self.graph.query(query, {'str': str_input})
            actual = str(result.result_set[0][0])
            assert actual == expected

    def test_date_components(self):
        q = """WITH date({year: 1984, month:10, day:21}) AS d
               RETURN d.year, d.quarter, d.month, d.week, d.day, d.dayOfWeek,
                      d.dayOfQuarter, d.ordinalDay"""

        res = self.graph.query(q).result_set

        year         = res[0][0]
        quarter      = res[0][1]
        month        = res[0][2]
        week         = res[0][3]
        day          = res[0][4]
        dayOfWeek    = res[0][5]
        dayOfQuarter = res[0][6]
        ordinalDay   = res[0][7]

        assert year == 1984
        assert quarter == 4
        assert month == 10
        assert week == 42
        assert day == 21
        assert dayOfWeek == 0
        assert dayOfQuarter == 21
        assert ordinalDay == 295

    # years outside 0..9999 keep all their digits and their sign
    def test_date_to_string_extended_years(self):
        q = """RETURN toString(date({year: 12345})),
                      toString(date('2020-01-01') + duration({years: 10000})),
                      toString(date({year: -5})),
                      toString(date({year: 5})),
                      toString(localdatetime('2020-01-01T10:20:30') + duration({years: 300000})),
                      toString(localdatetime({year: -5, month: 3, day: 4, hour: 5}))"""
        actual = self.graph.query(q).result_set[0]
        assert actual == ['12345-01-01', '12020-01-01', '-0005-01-01',
                                      '0005-01-01', '302020-01-01T10:20:30',
                                      '-0005-03-04T05:00:00']

    def test_date_to_from_string(self):
        test_cases = [
            ({'year': 1984},                                   '1984-01-01'),
            ({'year': 1984, 'month': 10},                      '1984-10-01'),
            ({'year': 1984, 'week': 10},                       '1984-03-05'),
            ({'year': 1984, 'month': 10, 'day': 11},           '1984-10-11'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3},       '1984-03-07'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45}, '1984-08-14'),
            ({'year': 1984, 'quarter': 3 },                    '1984-07-01'),
            #({'year': 1984, 'ordinalDay': 202},                '1984-07-20'),
        ]

        for map_input, expected in test_cases:
            # Construct the map string for the Cypher query
            query = """WITH date($comp) AS d
                       RETURN toString(d) AS ts, date(toString(d)) = d AS b"""

            res = self.graph.query(query, {'comp': map_input}).result_set
            ts  = res[0][0]
            b   = res[0][1]

            assert b
            assert ts == expected

    # out-of-range components and malformed week strings used to panic inside
    # chrono and crash the server; they must be rejected with an error
    def test_date_out_of_range_components(self):
        queries = [
            ("RETURN date({year: 2020, week: 10000000000})", "week"),
            ("RETURN date({year: 2020, week: 0})", "week"),
            ("RETURN localdatetime({year: 2020, week: -9223372036854775807})", "week"),
            ("RETURN date({year: 2020, quarter: 2, dayOfQuarter: 9223372036854775807})", "dayOfQuarter"),
            ("RETURN date({year: 2021, quarter: 1, dayOfQuarter: 200})", "dayOfQuarter"),
            ("RETURN date({year: 2020, quarter: 4294967297})", "quarter"),
            ("RETURN date('2020W1é')", "week"),
            ("RETURN date({year: 2021, week: 1, dayOfWeek: 0})", "dayOfWeek"),
            ("RETURN date({year: 2021, week: 1, dayOfWeek: 8})", "dayOfWeek"),
        ]
        for q, msg in queries:
            try:
                self.graph.query(q)
                assert not True
            except ResponseError as e:
                assert msg in str(e)

        # the server is still up and in-range components still work
        q = """RETURN toString(date({year: 1984, week: 53})),
                      toString(date({year: 1984, quarter: 4, dayOfQuarter: 92}))"""
        res = self.graph.query(q)
        assert res.result_set[0] == ['1984-12-31', '1984-12-31']

        # dayOfWeek is ISO 1..7 with 7 = Sunday, like the string form
        q = """RETURN toString(date({year: 2021, week: 1, dayOfWeek: 7})),
                      toString(date('2021-W01-7'))"""
        res = self.graph.query(q)
        assert res.result_set[0] == ['2021-01-10', '2021-01-10']

    def test_date_compare(self):
        q = """WITH date({year: 1980, month: 12, day: 24}) AS x,
                    date({year: 1984, month: 10, day: 11}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert not gt
        assert lt
        assert not ge
        assert le
        assert not e

        q = """WITH date({year: 1984, month: 10, day: 11}) AS x,
                    date({year: 1984, month: 10, day: 11}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert not gt
        assert not lt
        assert ge
        assert le
        assert e

class testTemporalLocalDateTime(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def test_localdatetime_component_construction(self):
        test_cases = [
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 789, 'millisecond': 123, 'microsecond': 456}, '1984-10-11 12:31:14'), # "1984-10-11 12:31:14"
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 645876123}, '1984-10-11 12:31:14'),
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 3}, '1984-10-11 12:31:14'),
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31, 'second': 14, 'microsecond': 645876}, '1984-10-11 12:31:14'),
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31, 'second': 14, 'millisecond': 645}, '1984-10-11 12:31:14'),
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31, 'second': 14}, '1984-10-11 12:31:14'),
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12, 'minute': 31}, '1984-10-11 12:31:00'),
            ({'year': 1984, 'month': 10, 'day': 11, 'hour': 12}, '1984-10-11 12:00:00'),
            ({'year': 1984, 'month': 10, 'day': 11}, '1984-10-11 00:00:00'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3, 'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 645876123}, '1984-03-07 12:31:14'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3, 'hour': 12, 'minute': 31, 'second': 14, 'microsecond': 645876}, '1984-03-07 12:31:14'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3, 'hour': 12, 'minute': 31, 'second': 14, 'millisecond': 645}, '1984-03-07 12:31:14'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3, 'hour': 12, 'minute': 31, 'second': 14}, '1984-03-07 12:31:14'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3, 'hour': 12, 'minute': 31}, '1984-03-07 12:31:00'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3, 'hour': 12}, '1984-03-07 12:00:00'),
            ({'year': 1984, 'week': 10, 'dayOfWeek': 3}, '1984-03-07 00:00:00'),
            #({'year': 1984, 'ordinalDay': 202, 'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 645876123}, '1984-07-20 12:31:14'),
            #({'year': 1984, 'ordinalDay': 202, 'hour': 12, 'minute': 31, 'second': 14, 'microsecond': 645876}, '1984-07-20 12:31:14'),
            #({'year': 1984, 'ordinalDay': 202, 'hour': 12, 'minute': 31, 'second': 14, 'millisecond': 645}, '1984-07-20 12:31:14'),
            #({'year': 1984, 'ordinalDay': 202, 'hour': 12, 'minute': 31, 'second': 14}, '1984-07-20 12:31:14'),
            #({'year': 1984, 'ordinalDay': 202, 'hour': 12, 'minute': 31}, '1984-07-20 12:31:00'),
            #({'year': 1984, 'ordinalDay': 202, 'hour': 12}, '1984-07-20 12:00:00'),
            #({'year': 1984, 'ordinalDay': 202}, '1984-07-20 00:00:00'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45, 'hour': 12, 'minute': 31, 'second': 14, 'nanosecond': 645876123}, '1984-08-14 12:31:14'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45, 'hour': 12, 'minute': 31, 'second': 14, 'microsecond': 645876}, '1984-08-14 12:31:14'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45, 'hour': 12, 'minute': 31, 'second': 14, 'millisecond': 645}, '1984-08-14 12:31:14'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45, 'hour': 12, 'minute': 31, 'second': 14}, '1984-08-14 12:31:14'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45, 'hour': 12, 'minute': 31}, '1984-08-14 12:31:00'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45, 'hour': 12}, '1984-08-14 12:00:00'),
            ({'year': 1984, 'quarter': 3, 'dayOfQuarter': 45}, '1984-08-14 00:00:00'),
            ({'year': 1984}, '1984-01-01 00:00:00')
        ]

        query = "RETURN localdatetime($date)"
        for map_input, expected in test_cases:
            # Construct the map string for the Cypher query
            result = self.graph.query(query, {'date': map_input})
            actual = str(result.result_set[0][0]).replace("+00:00", "")
            assert actual == expected

    def test_localdatetime_week_construction(self):
        test_cases = [
            ({'year': 1916, 'week': 1}, '1916-01-03 00:00:00'),
            ({'year': 1916, 'week': 52}, '1916-12-25 00:00:00'),
            ({'year': 1917, 'week': 1}, '1917-01-01 00:00:00'),
            ({'year': 1917, 'week': 10}, '1917-03-05 00:00:00'),
            ({'year': 1917, 'week': 30}, '1917-07-23 00:00:00'),
            ({'year': 1917, 'week': 52}, '1917-12-24 00:00:00'),
            ({'year': 1918, 'week': 1}, '1917-12-31 00:00:00'),
            ({'year': 1918, 'week': 52}, '1918-12-23 00:00:00'),
            ({'year': 1918, 'week': 53}, '1918-12-30 00:00:00'),
            #({'year': 1919, 'week': 1}, '1919-01-04 00:00:00'),
            ({'year': 1919, 'week': 52}, '1919-12-22 00:00:00'),
            ({'year': 1917, 'week': 1, 'dayOfWeek': 2}, '1917-01-02 00:00:00'),
        ]

        query = "RETURN localdatetime($date)"
        for map_input, expected in test_cases:
            # Construct the map string for the Cypher query
            result = self.graph.query(query, {'date': map_input})
            actual = str(result.result_set[0][0]).replace("+00:00", "")
            assert actual == expected

    def test_localdatetime_components(self):
        q = """WITH localdatetime({year: 1984, month:10, day:21, hour:10, minute:31, second:46}) AS d
               RETURN d.year, d.quarter, d.month, d.week, d.day, d.dayOfWeek,
                      d.dayOfQuarter, d.ordinalDay, d.hour, d.minute, d.second"""

        res = self.graph.query(q).result_set

        year         = res[0][0]
        quarter      = res[0][1]
        month        = res[0][2]
        week         = res[0][3]
        day          = res[0][4]
        dayOfWeek    = res[0][5]
        dayOfQuarter = res[0][6]
        ordinalDay   = res[0][7]
        hour         = res[0][8]
        minute       = res[0][9]
        second       = res[0][10]

        assert year == 1984
        assert quarter == 4
        assert month == 10
        assert week == 42
        assert day == 21
        assert dayOfWeek == 0
        #self.env.assertEqual(dayOfQuarter, 21)
        assert ordinalDay == 295
        assert hour == 10
        assert minute == 31
        assert second == 46

    def test_localdatetime_from_string(self):
        test_cases = [
                ('2025',                datetime(year=2025, month=1, day=1, tzinfo=timezone.utc)),
                ('2025-02',             datetime(year=2025, month=2, day=1, tzinfo=timezone.utc)),
                ('2025-02-18',          datetime(year=2025, month=2, day=18, tzinfo=timezone.utc)),
                ('20250218',            datetime(year=2025, month=2, day=18, tzinfo=timezone.utc)),
                ('2025-02-18T12',       datetime(year=2025, month=2, day=18, hour=12, tzinfo=timezone.utc)),
                ('2025-02-18T12:34',    datetime(year=2025, month=2, day=18, hour=12, minute=34, tzinfo=timezone.utc)),
                ('2025-02-18T12:34:56', datetime(year=2025, month=2, day=18, hour=12, minute=34, second=56, tzinfo=timezone.utc)),
                ('20250218T123456',     datetime(year=2025, month=2, day=18, hour=12, minute=34, second=56, tzinfo=timezone.utc))
                #('2025-049', datetime()), # Year + day-of-year
                #('2025049T12', datetime()), # Year + day-of-year + hour
                #('2025049T1234', datetime()), # Year + day-of-year + hour + minute
        ]

        query = "RETURN localdatetime($str)"
        for str_input, expected in test_cases:
            result = self.graph.query(query, {'str': str_input})
            actual = result.result_set[0][0]
            assert actual == expected

    def test_localdatetime_to_from_string(self):
        query = """WITH localdatetime({year: 1984, month: 10, day: 11, hour: 12, minute: 31, second: 14, nanosecond: 645876123}) AS d
                   RETURN d AS ts, localdatetime(toString(d)) = d AS b"""

        expected = datetime(year=1984, month=10, day=11, hour=12, minute=31, second=14, tzinfo=timezone.utc)
        res = self.graph.query(query).result_set
        ts  = res[0][0]
        b   = res[0][1]

        assert b
        assert ts == expected

    def test_localdatetime_compare(self):
        q = """WITH localdatetime({year: 1980, month: 12, day: 11, hour: 12, minute: 31, second: 14}) AS x,
                    localdatetime({year: 1984, month: 10, day: 11, hour: 12, minute: 31, second: 14, nanosecond: 645876123}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert not gt
        assert lt
        assert not ge
        assert le
        assert not e

        q = """WITH localdatetime({year: 1984, month: 10, day: 11, hour: 12, minute: 31, second: 14, nanosecond: 645876123}) AS x,
                    localdatetime({year: 1984, month: 10, day: 11, hour: 12, minute: 31, second: 14, nanosecond: 645876123}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert not gt
        assert not lt
        assert ge
        assert le
        assert e

    def test_date_arithmetic_year_above_9999(self):
        # a year past 9999 keeps every digit, as in C (%Y); it used to lose the
        # leading digits (1e9 days gave 9933-01-03)
        cases = [
            ("date('2026-01-01') + duration({days: 1000000000})", '2739933-01-03'),
            ("date('9999-12-31') + duration({days: 1})", '10000-01-01'),
            ("date('9999-12-31') + duration({years: 20})", '10019-12-31'),
        ]
        for expr, expected in cases:
            # toString only: the Python client cannot decode years above 9999
            res = self.graph.query(f"RETURN toString({expr})")
            assert res.result_set[0][0] == expected

        # a leap-day-aware bound: this one still fits the i32 year
        res = self.graph.query(
            "RETURN toString(date('1970-01-01') + duration({days: 783831531156}))")
        assert res.result_set[0][0] == '2146059811-06-15'

        # the endpoints: an intermediate year just past the range is fine when
        # the days that follow bring the date back inside it
        for expr, expected in [
            ("date('1970-01-01') + duration({days: 784350846290}) - duration({days: -1})",
             '2147481647-12-31'),
            ("date('1970-01-01') + duration({days: -784352284981}) + duration({days: -1})",
             '-2147481647-01-01'),
        ]:
            res = self.graph.query(f"RETURN toString({expr})")
            assert res.result_set[0][0] == expected

        # beyond what the year can hold is an error, not a wrapped date --
        # also when it is reached by repeated addition or subtraction
        for expr in [
            "date('2026-01-01') + duration({days: 3000000000000})",
            "date('1970-01-01') + duration({days: 438291000000}) + duration({days: 438291000000})",
            "date('1970-01-01') - duration({days: 438291000000}) - duration({days: 438291000000})",
            "date('2026-01-01') + duration({days: 783000000000}) + duration({years: 10000000})",
            "date('1970-01-01') + duration({days: 784350846291}) + duration({days: 1})",
            "date('1970-01-01') + duration({days: -784352284982}) + duration({days: -1})",
        ]:
            try:
                self.graph.query(f"RETURN toString({expr})")
                assert not True
            except ResponseError as e:
                assert "out of range" in str(e)

class testTemporalDuration(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

        # the checked tests write, so they get a graph of their own
        cls.checked_graph = cls.db.select_graph("temporal_constructor_arity")

    def setup_method(self):
        delete_graph(self.db, self.checked_graph)

    def test_duration_component_construction(self):
        test_cases = [
                 ( {'years':   2},                                                                          relativedelta(years=2)),
                 ( {'months':  3},                                                                          relativedelta(months=3)),
                 ( {'weeks':   1},                                                                          relativedelta(weeks=1)),
                 ( {'hours':   6},                                                                          relativedelta(hours=6)),
                 ( {'minutes': 23},                                                                         relativedelta(minutes=23)),
                 ( {'seconds': 15},                                                                         relativedelta(seconds=15)),
                 ( {'years': 2, 'months': 3},                                                               relativedelta(years=2, months=3)),
                 ( {'years': 2, 'months': 3, 'days':  4},                                                   relativedelta(years=2, months=3, days=4)),
                 ( {'years': 2, 'months': 3, 'days':  4, 'hours':   5},                                     relativedelta(years=2, months=3, days=4, hours=5)),
                 ( {'years': 2, 'months': 3, 'days':  4, 'hours':   5,  'minutes': 22},                     relativedelta(years=2, months=3, days=4, hours=5, minutes=22)),
                 ( {'years': 2, 'months': 3, 'days':  4, 'hours':   5,  'minutes': 22, 'seconds': 7},       relativedelta(years=2, months=3, days=4, hours=5, minutes=22, seconds=7)),
                 ( {'years': 2, 'weeks':  1, 'hours': 5, 'minutes': 22, 'seconds': 7},                      relativedelta(years=2, weeks=1, hours=5, minutes=22, seconds=7)),

            # Negative values:

                 ( {'years':   -2},                                                                         relativedelta(years=-2)),
                 ( {'months':  -3},                                                                         relativedelta(months=-3)),
                 ( {'weeks':   -1},                                                                         relativedelta(weeks=-1)),
                 ( {'hours':   -6},                                                                         relativedelta(hours=-6)),
                 ( {'minutes': -23},                                                                        relativedelta(minutes=-23)),
                 ( {'seconds': -15},                                                                        relativedelta(seconds=-15)),
                 ( {'years': -2, 'months': -3},                                                             relativedelta(years=-2, months=-3)),
                 ( {'years': -2, 'months': -3, 'days':  -4},                                                relativedelta(years=-2, months=-3, days=-4)),
                 ( {'years': -2, 'months': -3, 'days':  -4, 'hours':   -5},                                 relativedelta(years=-2, months=-3, days=-4, hours=-5)),
                 ( {'years': -2, 'months': -3, 'days':  -4, 'hours':   -5,  'minutes': -22},                relativedelta(years=-2, months=-3, days=-4, hours=-5, minutes=-22)),
                 ( {'years': -2, 'months': -3, 'days':  -4, 'hours':   -5,  'minutes': -22, 'seconds': -7}, relativedelta(years=-2, months=-3, days=-4, hours=-5, minutes=-22, seconds=-7)),
                 ( {'years': -2, 'weeks':  -1, 'hours': -5, 'minutes': -22, 'seconds': -7},                 relativedelta(years=-2, weeks=-1, hours=-5, minutes=-22, seconds=-7)),
        ]

        for map_input, expected in test_cases:
            # construct the map string for the Cypher query
            query = f"RETURN tostring(duration($d))"
            query = f"RETURN duration($d)"
            result = self.graph.query(query, {'d': map_input})
            actual = result.result_set[0][0]
            assert actual == expected

    def test_duration_from_string(self):
        test_cases = [
                ('P1Y',            relativedelta(years=1,)),
                ('P1M',            relativedelta(months=1)),
                ('P1Y2M',          relativedelta(years=1, months=2)),
                ('P1Y2M3D',        relativedelta(years=1, months=2, days=3)),
                ('P1Y2M3DT4H',     relativedelta(years=1, months=2, days=3, hours=4)),
                ('P1Y2M3DT4H5M',   relativedelta(years=1, months=2, days=3, hours=4, minutes=5)),
                ('P1Y2M3DT4H5M6S', relativedelta(years=1, months=2, days=3, hours=4, minutes=5, seconds=6))
        ]

        query = "RETURN duration($str)"
        for str_input, expected in test_cases:
            result = self.graph.query(query, {'str': str_input})
            actual = result.result_set[0][0]
            assert actual == expected

        result = self.graph.query("RETURN toString(duration('P1M')) AS s")
        assert result.result_set[0] == ["P1M"]

        # huge week/day counts are an overflow error, not a silently wrapped
        # duration (2635249153387078803 * 7 wraps to 5 in i64)
        for s in ['P2635249153387078803W', 'P1W9223372036854775807D']:
            try:
                self.graph.query(f"RETURN duration('{s}')")
                assert not True
            except ResponseError as e:
                assert "overflow" in str(e)

    def test_duration_trailing_number_is_error(self):
        # a number with no unit is not a duration: an error (it used to be
        # dropped silently: duration('P1Y5') was P1Y; C returns null)
        for s in ['P5', 'P-', 'P1Y5', 'P1M2', 'PT4H5', 'PT1M5', 'PT-', 'P1Y-', 'P1Y5T1H', 'PT1.5']:
            try:
                self.graph.query("RETURN duration($s)", {'s': s})
                assert not True
            except ResponseError as e:
                assert "has no unit" in str(e)

        # a bad component or an overflow is still an error with a trailing number
        for s in ['P5T5Q', 'P1Y5T5Q', 'PT5Q5', 'PT9223372036854775807H5']:
            try:
                self.graph.query("RETURN duration($s)", {'s': s})
                assert not True
            except ResponseError:
                pass

        res = self.graph.query("RETURN toString(duration('P1Y5M')), toString(duration('PT4H5M'))")
        assert res.result_set[0] == ['P1Y5M', 'PT4H5M']

    def test_month_end_duration_arithmetic(self):
        result = self.graph.query(
            """
            RETURN toString(date('2024-01-31') + duration('P1M')) AS d,
                   toString(localdatetime('2024-01-31T00:00:00') + duration('P1M')) AS l
            """
        )
        assert result.result_set[0] == ["2024-03-02", "2024-03-02T00:00:00"]

        # subtraction rolls over the same way (C timegm normalisation), so
        # d - dur = d + (-dur)
        result = self.graph.query(
            """
            RETURN toString(date('2020-03-31') - duration({months: 1})) AS a,
                   toString(date('2020-03-31') + duration({months: -1})) AS b,
                   toString(localdatetime('2020-03-31T10:00:00') - duration({months: 1})) AS c
            """
        )
        assert result.result_set[0] == ["2020-03-02", "2020-03-02", "2020-03-02T10:00:00"]

    def test_duration_components(self):
        q = """WITH duration({years: 2, months:3, weeks:1, days:4, hours:5, minutes:22, seconds:7}) AS d
               RETURN d.years, d.months, d.weeks, d.days, d.hours, d.minutes, d.seconds"""

        res = self.graph.query(q).result_set

        years   = res[0][0]
        months  = res[0][1]
        weeks   = res[0][2]
        days    = res[0][3]
        hours   = res[0][4]
        minutes = res[0][5]
        seconds = res[0][6]

        assert years == 2
        assert months == 3
        assert weeks == 0  # weeks seems to move to days
        assert days == 11
        assert hours == 5
        assert minutes == 22
        assert seconds == 7

    def test_duration_compare(self):
        q = """WITH duration({years: 1, months: 11, days: 11, hours: 12, minutes: 31, seconds: 14}) AS x,
                    duration({years: 1, months: 10, days: 11, hours: 12, minutes: 31, seconds: 14}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert gt
        assert not lt
        assert ge
        assert not le
        assert not e

        q = """WITH localdatetime({year: 1, month: 10, day: 11, hour: 12, minute: 31, second: 14}) AS x,
                    localdatetime({year: 1, month: 10, day: 11, hour: 12, minute: 31, second: 14}) AS d
               RETURN x > d, x < d, x >= d, x <= d, x = d"""

        res = self.graph.query(q).result_set
        gt = res[0][0]
        lt = res[0][1]
        ge = res[0][2]
        le = res[0][3]
        e  = res[0][4]

        assert not gt
        assert not lt
        assert ge
        assert le
        assert e

    def test_duration_add(self):
        #-----------------------------------------------------------------------
        # duration + duration
        #-----------------------------------------------------------------------

        a = "duration({years:1, months:1, weeks:1, days:1, hours:1, minutes:32, seconds:10})"
        b = "duration({years:2, months:2, weeks:2, days:2, hours:2, minutes:34, seconds:12})"
        q = f"RETURN {a} + {b}, {b} + {a}"
        expected = relativedelta(years=3, months=3, days=24, hours=4, minutes=6, seconds=22)

        actual = self.graph.query(q).result_set[0][0]
        assert actual == expected

        actual = self.graph.query(q).result_set[0][1]
        assert actual == expected

        #-----------------------------------------------------------------------
        # duration - duration
        #-----------------------------------------------------------------------

        q = """RETURN duration({years:2, months:2, weeks:2, days:2, hours:2, minutes:34, seconds:12})
                      -
                      duration({years:1, months:1, weeks:1, days:1, hours:1, minutes:32, seconds:10})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = relativedelta(years=1, months=1, days=8, hours=1, minutes=2, seconds=2)
        assert actual == expected

        #-----------------------------------------------------------------------
        # date + duration
        #-----------------------------------------------------------------------

        a = "date({year:1984, month:10, day:21})"
        b = "duration({years:1, months:1, days:1, hours:1, minutes:1, seconds:1})"
        q = f"RETURN {a} + {b}, {b} + {a}"
        expected = date(year=1985, month=11, day=22)

        actual = self.graph.query(q).result_set[0][0]
        assert actual == expected

        actual = self.graph.query(q).result_set[0][1]
        assert actual == expected

        #-----------------------------------------------------------------------
        # date - duration
        #-----------------------------------------------------------------------

        q = """RETURN date({year:1984, month:10, day:21})
                      -
                      duration({years:1, months:1, days:1, hours:1, minutes:1, seconds:1})"""
        actual = self.graph.query(q).result_set[0][0]

        try:
            q = """RETURN duration({years:1, months:1, days:1, hours:1, minutes:1, seconds:1})
                   -
                   date({year:1984, month:10, day:21})"""

            self.graph.query(q)
            assert not True
        except Exception:
            pass

        #-----------------------------------------------------------------------
        # time + duration
        #-----------------------------------------------------------------------

        a = "localtime({hour:2, minute: 34, second:32})"
        b = "duration({years:1, months:1, days:1, hours:1, minutes:35, seconds:35})"
        q = f"RETURN {a} + {b}, {b} + {a}"
        expected = time(hour=4, minute=10, second=7)

        actual = self.graph.query(q).result_set[0][0]
        assert actual == expected

        actual = self.graph.query(q).result_set[0][1]
        assert actual == expected

        #-----------------------------------------------------------------------
        # time - duration
        #-----------------------------------------------------------------------

        q = """RETURN localtime({hour:10, minute: 30, second:10})
               -
               duration({hours:2, minutes:40, seconds:30})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = time(hour=7, minute=49, second=40)
        assert actual == expected

        # a time keeps only its time of day: days/months in the duration
        # vanish and the clock wraps around midnight (openCypher, C)
        q = """RETURN localtime('01:00') + duration({days: 1}) = localtime('01:00'),
                      localtime('01:00') + duration({months: 1}) = localtime('01:00'),
                      localtime('01:00') - duration({days: 3}) = localtime('01:00'),
                      localtime('23:00') + duration({hours: 2}) = localtime('01:00'),
                      localtime('01:00') - duration({hours: 2}) = localtime('23:00')"""
        actual = self.graph.query(q).result_set[0]
        assert actual == [True, True, True, True, True]

        try:
            q = """RETURN duration({hours:2, minutes:40, seconds:30})
                   -
                   localtime({hour:10, minute: 30, second:10})"""
            self.graph.query(q)
            assert not True
        except Exception:
            pass

        #-----------------------------------------------------------------------
        # datetime + duration
        #-----------------------------------------------------------------------

        a = "localdatetime({year:1984, month:10, day:21, hour:5, minute:30, second:10})"
        b = "duration({years:1, months:1, days:1, hours:1, minutes:1, seconds:1})"
        q = f"RETURN {a} + {b}, {b} + {a}"
        expected = datetime(year=1985, month=11, day=22, hour=6, minute=31, second=11, tzinfo=timezone.utc)

        actual = self.graph.query(q).result_set[0][0]
        assert actual == expected

        actual = self.graph.query(q).result_set[0][1]
        assert actual == expected

        #-----------------------------------------------------------------------
        # datetime - duration
        #-----------------------------------------------------------------------

        q = """RETURN localdatetime({year:1984, month:10, day:21, hour:5, minute:30, second:10})
               -
               duration({years:1, months:1, days:1, hours:1, minutes:1, seconds:1})"""
        actual = self.graph.query(q).result_set[0][0]
        expected = datetime(year=1983, month=9, day=20, hour=4, minute=29, second=9, tzinfo=timezone.utc)
        assert actual == expected

        try:
            q = """RETURN duration({years:1, months:1, days:1, hours:1, minutes:1, seconds:1})
                   -
                   localdatetime({year:1984, month:10, day:21, hour:5, minute:30, second:10})"""
            self.graph.query(q)
            assert not True
        except Exception:
            pass

    # A temporal constructor takes no argument (now) or one map, and refuses more
    # with C's arity message.
    def test_struct_constructor_extra_args_rejected(self):
        """A temporal constructor called with more arguments than it accepts is
        refused by arity validation, with the message the C implementation gives.

        These constructors were declared `var_arg` so the zero-argument "now" form
        would validate, which also let *any* arity through. That mattered because
        `rewrite_struct_constructor` only rewrites a call with one Map argument and
        emits exactly one child per slot, while the evaluator inferred "this was
        rewritten" from `num_children > 1` — so a genuine two-argument call reached
        a `struct_fn` expecting `slots.len()` values and indexed past the end of a
        2-slice. A debug assertion in test builds; in release, a read past the end
        that killed the server. Found by the fuzzer.

        Capping the arity is what makes the bad call unreachable, and matches C,
        which rejects every one of these. The `== struct_slots.len()` guard in
        eval.rs is the second line of defence behind it.
        """
        for query, message in [
            # the fuzzer's input, reduced
            ("""WITH localdatetime({year: 1980, month: 12, day: 11, hour: 12,
                                   minute: 31, second: 14}) AS x,
                     localdatetime({year: 1984, month: 10, day: 11, hour: 12},
                                   {list: [6], fd: 645876123}) AS d
                RETURN x = d""",
             "Received 2 arguments to function 'localdatetime', expected at most 1"),
            ("RETURN localdatetime({year: 1984}, {x: 1})",
             "Received 2 arguments to function 'localdatetime', expected at most 1"),
            ("RETURN localdatetime({year: 1984}, {x: 1}, {y: 2})",
             "Received 3 arguments to function 'localdatetime', expected at most 1"),
            # a non-Map second argument takes the same path
            ("RETURN localdatetime({year: 1984}, 7)",
             "Received 2 arguments to function 'localdatetime', expected at most 1"),
            ("RETURN localtime({hour: 1}, {x: 1})",
             "Received 2 arguments to function 'localtime', expected at most 1"),
            ("RETURN date({year: 1984}, {x: 1})",
             "Received 2 arguments to function 'date', expected at most 1"),
            # duration and point already capped their arity; they must stay capped
            ("RETURN duration({days: 1}, {x: 1})",
             "Received 2 arguments to function 'duration', expected at most 1"),
            ("RETURN point({x: 1, y: 2}, {x: 1})",
             "Received 2 arguments to function 'point', expected at most 1"),
        ]:
            query_exception(self.checked_graph, query, message)
            assert self.checked_graph.query("RETURN 1").result_set == [[1]], \
                f"server did not survive: {query}"

    def test_struct_constructor_accepted_arities(self):
        """Capping the arity must leave the two forms that are meant to work: the
        zero-argument "now" form the loose signature existed for, and the single-Map
        constructor the binder rewrites into positional slots."""
        for query in [
            "RETURN localdatetime() IS NOT NULL",
            "RETURN localtime() IS NOT NULL",
            "RETURN date() IS NOT NULL",
        ]:
            assert self.checked_graph.query(query).result_set == [[True]], query

        for query, expected in [
            ("RETURN localdatetime({year: 1984, month: 10, day: 11})",
             datetime(1984, 10, 11, tzinfo=timezone.utc)),
            ("RETURN date({year: 1984, month: 10, day: 11})",
             date(1984, 10, 11)),
            ("RETURN localtime({hour: 12, minute: 31})",
             time(12, 31)),
        ]:
            assert self.checked_graph.query(query).result_set[0][0] == expected, query

        # duration decodes to a relativedelta, which compares cleanly to its parts
        duration = self.checked_graph.query("RETURN duration({days: 1, hours: 2})").result_set[0][0]
        assert (duration.days, duration.hours) == (1, 2)
