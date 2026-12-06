import datetime
from itertools import product
from random import choice
import string
from typing import Optional

from redis import ResponseError
import common
from enum import IntFlag
import pytest

def setup_module(module):
    common.start_redis()


def teardown_module(module):
    common.shutdown_redis()

def setup_function(function):
    if common.g.name in common.client.list_graphs():
        common.g.delete()


class Type(IntFlag):
    NULL = 1
    BOOL = 2
    INT = 4
    FLOAT = 8
    STRING = 16
    LIST = 32
    MAP = 64
    NODE = 128
    RELATIONSHIP = 256
    PATH = 512

all_types = [
    Type.NULL,
    Type.BOOL,
    Type.INT,
    Type.FLOAT,
    Type.STRING,
    Type.LIST
]

# Nesting cap for random LIST values. Without one the recursion has no bound,
# and the old `str([...])` form re-quoted every nested level, doubling its
# backslashes each time: a rare deep draw built a multi-GB query string and the
# CI runner OOM-killed pytest partway through this file.
MAX_LIST_DEPTH = 3

def random_value(type, depth=0):
    if type == Type.NULL:
        return "null"
    elif type == Type.BOOL:
        return choice(["true", "false"])
    elif type == Type.INT:
        return str(choice(range(-1000, 1000)))
    elif type == Type.FLOAT:
        return str(choice(list(map(lambda x: x / 10, range(-1000, 1000)))))
    elif type == Type.STRING:
        return f"\"{''.join(choice(string.ascii_letters + string.digits) for _ in range(choice(range(0, 100))))}\""
    elif type == Type.LIST:
        element_types = all_types if depth < MAX_LIST_DEPTH else [t for t in all_types if t != Type.LIST]
        elements = [random_value(choice(element_types), depth + 1) for _ in range(choice(range(0, 10)))]
        return f"[{', '.join(elements)}]"
    elif isinstance(type, Optional):
        return choice([random_value(type.__args__[0], depth), None])
    return None

def is_valid_type(actual_type, expected_type):
    if isinstance(expected_type, Type):
        return actual_type & expected_type
    return actual_type & expected_type.__args__[0]

def validate_function(func, expected_args_type):
    if len(expected_args_type) == 0:
        query = f"RETURN {func}()"
        try:
            common.g.query(query)
            assert True
        except Exception as e:
            assert False, f"Function {func} should accept no arguments but raised an error: {e}"
        
        query = f"RETURN {func}(null)"
        try:
            common.g.query(query)
            assert False
        except Exception as e:
            assert "Received 1 arguments to function" in str(e), f"Function {func} should not accept null as an argument but raised an error: {e}"

    args_type = []
    for _ in range(len(expected_args_type)):
        args_type.append(all_types)
    for args_type in product(*args_type):
        args = [x for x in [random_value(arg_type) for arg_type in args_type] if x is not None]
        is_unexpected = False
        for (arg_type, expected_type) in zip(args_type, expected_args_type):
            if not is_valid_type(arg_type, expected_type):
                is_unexpected = True
                break
        if not is_unexpected:
            args.append("null")
            query = f"RETURN {func}({', '.join(args)})"
            try:
                common.g.query(query)
                assert False
            except Exception as e:
                most = len(expected_args_type)
                assert f"Received {len(args)} arguments to function '{func}', expected at most {most}" in str(e)
            least = len([x for x in expected_args_type if isinstance(x, Type)])
            while len(args) > least:
                args.pop()
            while len(args) > 0:
                args.pop()
                query = f"RETURN {func}({', '.join(args)})"
                try:
                    common.g.query(query)
                    assert False
                except Exception as e:
                    least = len([x for x in expected_args_type if isinstance(x, Type)])
                    assert f"Received {len(args)} arguments to function '{func}', expected at least {least}" in str(e)
        else:
            query = f"RETURN {func}({', '.join(args)})"
            try:
                common.g.query(query)
                assert False
            except Exception as e:
                assert True

@pytest.mark.parametrize("name, types", [
    ("tointeger", [Type.STRING | Type.BOOL | Type.INT | Type.FLOAT | Type.NULL]),
    ("tofloat", [Type.STRING | Type.INT | Type.FLOAT | Type.NULL]),
    ("tostring", [Type.STRING | Type.INT | Type.BOOL | Type.NULL]),
    ("size", [Type.LIST | Type.STRING | Type.NULL]),
    ("head", [Type.LIST | Type.NULL]),
    ("last", [Type.LIST | Type.NULL]),
    ("tail", [Type.LIST | Type.NULL]),
    ("reverse", [Type.LIST | Type.STRING | Type.NULL]),
    ("substring", [Type.STRING | Type.NULL, Type.INT, Optional[Type.INT]]),
    ("split", [Type.STRING | Type.NULL, Type.STRING | Type.NULL]),
    ("tolower", [Type.STRING | Type.NULL]),
    ("toupper", [Type.STRING | Type.NULL]),
    ("replace", [Type.STRING | Type.NULL, Type.STRING | Type.NULL, Type.STRING | Type.NULL]),
    ("left", [Type.STRING | Type.NULL, Type.INT | Type.NULL]),
    ("ltrim", [Type.STRING | Type.NULL]),
    ("right", [Type.STRING | Type.NULL, Type.INT | Type.NULL]),
    ("string.join", [Type.LIST | Type.NULL, Optional[Type.STRING]]),
    ("abs", [Type.INT | Type.FLOAT | Type.NULL]),
    ("ceil", [Type.INT | Type.FLOAT | Type.NULL]),
    ("e", []),
    ("exp", [Type.INT | Type.FLOAT | Type.NULL]),
    ("floor", [Type.INT | Type.FLOAT | Type.NULL]),
    ("log", [Type.INT | Type.FLOAT | Type.NULL]),
    ("log10", [Type.INT | Type.FLOAT | Type.NULL]),
    ("pow", [Type.INT | Type.FLOAT | Type.NULL, Type.INT | Type.FLOAT | Type.NULL]),
    ("rand", []),
    ("round", [Type.INT | Type.FLOAT | Type.NULL]),
    ("sign", [Type.INT | Type.FLOAT | Type.NULL]),
    ("sqrt", [Type.INT | Type.FLOAT | Type.NULL]),
    ("range", [Type.INT, Type.INT, Optional[Type.INT]]),
    ("keys", [Type.MAP | Type.NODE | Type.RELATIONSHIP | Type.NULL]),
    ("toBoolean", [Type.BOOL | Type.STRING | Type.INT | Type.NULL])
])
def test_functions(name, types):
    validate_function(name, types)

@pytest.mark.extra
def test_extra_functions():
    validate_function("string.matchRegEx", [Type.STRING | Type.NULL, Type.STRING | Type.NULL])
    validate_function("string.replaceRegEx", [Type.STRING | Type.NULL, Type.STRING | Type.NULL, Optional[Type.STRING | Type.NULL]])

def query_exception(query: str, message: str, params=None):
    try:
        common.g.query(query, params)
        assert False, "Expected an error"
    except ResponseError as e:
        assert message in str(e)

def test_struct_constructor_extra_args_rejected():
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
        query_exception(query, message)
        assert common.g.query("RETURN 1").result_set == [[1]], \
            f"server did not survive: {query}"

def test_struct_constructor_accepted_arities():
    """Capping the arity must leave the two forms that are meant to work: the
    zero-argument "now" form the loose signature existed for, and the single-Map
    constructor the binder rewrites into positional slots."""
    for query in [
        "RETURN localdatetime() IS NOT NULL",
        "RETURN localtime() IS NOT NULL",
        "RETURN date() IS NOT NULL",
    ]:
        assert common.g.query(query).result_set == [[True]], query

    for query, expected in [
        ("RETURN localdatetime({year: 1984, month: 10, day: 11})",
         datetime.datetime(1984, 10, 11, tzinfo=datetime.timezone.utc)),
        ("RETURN date({year: 1984, month: 10, day: 11})",
         datetime.date(1984, 10, 11)),
        ("RETURN localtime({hour: 12, minute: 31})",
         datetime.time(12, 31)),
    ]:
        assert common.g.query(query).result_set[0][0] == expected, query

    # duration decodes to a relativedelta, which compares cleanly to its parts
    duration = common.g.query("RETURN duration({days: 1, hours: 2})").result_set[0][0]
    assert (duration.days, duration.hours) == (1, 2)

def test_temporal_map_components_are_validated():
    """A key written in a temporal map constructor is validated, never turned
    into a default (#3295): null / string / float date and time components, a
    non-numeric duration component and an unknown key are errors with C's
    messages, on both the positional fast path (map literal) and the map path
    (a map in a variable). Absent keys still default."""
    integer = "{} must be an integer value"
    numeric = "{} must be a numerical value"
    unknown = "datetime components map contains an unknown key"
    for literal, message in [
        ("date({year: 2020, month: null})", integer.format("month")),
        ("date({year: '2020'})", integer.format("year")),
        ("date({year: 2020, month: 1.5})", integer.format("month")),
        ("date({year: 2020, month: 2.0})", integer.format("month")),
        ("localtime({hour: null})", integer.format("hour")),
        ("localtime({hour: 1.5})", integer.format("hour")),
        ("localdatetime({year: 2020, hour: null})", integer.format("hour")),
        # every component is type-checked before the date is built, on both
        # paths and as in C: the bad hour wins over the bad month
        ("localdatetime({year: 2020, month: 13, hour: null})", integer.format("hour")),
        ("localdatetime({year: 2020, hour: 'x', month: 13})", integer.format("hour")),
        ("date({year: 2020, foo: 5})", unknown),
        ("localtime({hour: 1, foo: 5})", unknown),
        ("localdatetime({year: 2020, foo: 5})", unknown),
        ("duration({days: null})", numeric.format("days")),
        ("duration({days: '1'})", numeric.format("days")),
        ("duration({foo: 1})", unknown),
        # a second spelling of one component is left over, as in C
        ("date({year: 2020, month: 1, Month: 2})", unknown),
        ("date({year: 2020, month: 'x', Month: 2})", integer.format("month")),
        ("localtime({hour: 1, Hour: 2})", unknown),
        ("localtime({hour: 1, millisecond: 1, Millisecond: 2})", unknown),
        # the error names the canonical key, whatever the spelling
        ("localtime({hour: 1, Millisecond: null})", integer.format("millisecond")),
        ("localdatetime({year: 2020, NANOSECOND: 1.5})", integer.format("nanosecond")),
        ("duration({days: 1, Days: 2})", unknown),
        ("duration({days: 1.5, foo: 1})", unknown),
        ("duration({days: null, foo: 1})", numeric.format("days")),
        ("duration({days: '1', Days: 2})", numeric.format("days")),
        ("date({year: 2020, month: 1.5, foo: 1})", integer.format("month")),
        # several bad components: C overwrites one error slot while checking
        # them in a fixed order, so the last bad one wins, whatever the order
        # the keys were written in
        ("localtime({hour: 1, millisecond: null, nanosecond: null})", integer.format("nanosecond")),
        ("localtime({hour: 1, nanosecond: null, millisecond: null})", integer.format("nanosecond")),
        ("localdatetime({year: 2020, millisecond: null, nanosecond: null})", integer.format("nanosecond")),
        ("localdatetime({year: 2020, nanosecond: null, microsecond: null})", integer.format("nanosecond")),
        ("localdatetime({year: null, hour: null})", integer.format("hour")),
        ("localdatetime({hour: null, year: null})", integer.format("hour")),
        ("localdatetime({year: null, month: null})", integer.format("month")),
        ("date({week: null, year: null, dayOfWeek: null})", integer.format("dayOfWeek")),
        ("date({quarter: null, dayOfQuarter: null, day: null})", integer.format("day")),
        ("duration({days: 'a', years: 'b'})", numeric.format("days")),
        ("duration({years: 'b', days: 'a'})", numeric.format("days")),
        ("duration({days: 'a', years: 'b', foo: 1})", numeric.format("days")),
        # an integer that does not fit the component is not truncated
        ("localtime({hour: 4294967297})", "Invalid time"),
        ("localtime({hour: 1, minute: 4294967296})", "Invalid time"),
    ]:
        map_literal = literal[literal.index("(") + 1:-1]
        func = literal[:literal.index("(")]
        query_exception(f"RETURN {literal}", message)
        query_exception(f"WITH {map_literal} AS m RETURN {func}(m)", message)

    # a parameter / variable that is null is a written key too
    for func, key, message in [
        ("date({year: 2020, month: $p})", "month", integer),
        ("duration({days: $p})", "days", numeric),
    ]:
        query_exception(f"RETURN {func}", message.format(key), {"p": None})

    # absent keys default; valid components are untouched
    r = lambda q, p=None: common.g.query(q, p).result_set[0][0]
    assert r("RETURN date({year: 2020})") == datetime.date(2020, 1, 1)
    assert r("RETURN date({year: 2020, month: $p})", {"p": 3}) == datetime.date(2020, 3, 1)
    assert r("WITH {year: 2020, Month: 3} AS m RETURN date(m)") == datetime.date(2020, 3, 1)
    assert r("RETURN localtime({hour: 1, millisecond: 5})") == datetime.time(1, 0)

    # duration fractions carry into the smaller units, like C
    for query, text in [
        ("RETURN toString(duration({days: 1.5}))", "P1DT12H"),
        ("RETURN toString(duration({hours: 1.5, minutes: 2.5, seconds: 0.5}))", "PT1H32M30S"),
        ("RETURN toString(duration({years: 1.5}))", "P1Y6M1DT15H"),
        ("RETURN toString(duration({months: 1.5}))", "P1M15DT5H16M48S"),
        ("WITH {days: 1.5} AS m RETURN toString(duration(m))", "P1DT12H"),
        ("RETURN toString(duration({days: $p}))", "P1DT12H"),
    ]:
        assert r(query, {"p": 1.5}) == text, query


def test_list_argument_type_check_is_not_per_row_linear():
    """A function taking `List<Any>` (size, head, last, ...) must not walk the
    list to type-check it: every element is accepted, and the walk made each
    call O(len), so reading one large list variable per row was quadratic.
    100k elements x 100k rows took tens of seconds before the fix and
    milliseconds after; the 10s ceiling is generous. The ceiling is the query's
    own TIMEOUT, so a regression fails at 10s instead of running to the end."""
    for expr in ["size(ns)", "head(ns)", "last(ns)"]:
        q = f"WITH range(0, 99999) AS ns UNWIND range(0, 99999) AS i RETURN count({expr})"
        try:
            res = common.g.query(q, timeout=10_000)
        except ResponseError as e:
            raise AssertionError(f"{expr} per row is quadratic: {e}") from e
        assert res.result_set == [[100000]], q
