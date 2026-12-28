"""Pytest wiring for the flow suite.

Three things happen here: reclaiming the servers a test class started,
making `from common import *` resolve, and, when FLOW_COVERAGE_PER_CLASS is
set, keeping each test class's coverage apart (tests/infra/class_coverage.py).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infra.env import teardown_all  # noqa: E402  (needs the sys.path above)
from infra.local import coverage_after_test  # noqa: E402

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


@pytest.fixture(scope="class", autouse=True)
def _reclaim_environments():
    """Stop every server a test class started, however it was created.

    Class-scoped and autouse so no test file has to remember it. It drains
    the registry in tests/infra rather than looking at `cls.env`, which is
    what makes it correct for the classes that swap their environment
    part-way through (test_timeout, test_cache, test_config, test_graph_copy):
    the superseded server is registered too, so it gets reclaimed as well.
    """
    yield
    teardown_all()


def pytest_sessionstart(session):
    os.makedirs(LOG_DIR, exist_ok=True)


def pytest_runtest_logfinish(nodeid, location):
    """After a test's teardown: what the servers ran since the last test is its class's."""
    coverage_after_test(nodeid)
