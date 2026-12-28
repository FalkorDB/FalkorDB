"""A time limit per test for the `vector-index` jobs: a test that hangs fails, and the run goes on.

Loaded with ``-p time_limit`` (tests/ledger on PYTHONPATH); TEST_TIME_LIMIT is the limit in
seconds, and none is set without it. Under the feature, a wait with no limit of its own hangs
until a later pull request wires the path it waits on: an index that stays under construction
until its build job exists, say. With the limit, that test fails, the ledger can list it, and its
file goes on to the next test. Without it, the file runs into the step's limit for a whole file,
and none of its results count.

SIGALRM, as pytest-timeout's signal method: `pytest.fail` is raised in the test's own thread, so
the test's teardown still runs. Its exception is not an `Exception`, so a test that catches
`Exception` around an expected query error does not swallow it and pass. Setup, call and teardown
each get the limit. pytest-xdist runs each worker's tests in that process's main thread, where a
signal handler can be set.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

LIMIT = float(os.environ.get("TEST_TIME_LIMIT") or 0)


def expire(signum: int, frame: object) -> None:
    pytest.fail(f"ran past the limit of {LIMIT:g} s per test (TEST_TIME_LIMIT)")


@contextmanager
def limited() -> Iterator[None]:
    if LIMIT <= 0:
        yield
        return
    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, LIMIT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> object:
    with limited():
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> object:
    with limited():
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> object:
    with limited():
        return (yield)
