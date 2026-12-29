"""Pytest wiring for the flow suite.

Two things happen here: reclaiming the servers a test class started, and
making `from common import *` resolve.
"""

import os
import sys

import pytest
from hypothesis import settings

# Property tests run in every flow cell: under ASAN, under the coverage build,
# against a shared service, on arm64. Any of those can make one example slower
# than hypothesis's default 200 ms deadline, which it reports as a failure.
settings.register_profile("flow", deadline=None)
settings.load_profile("flow")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infra.env import teardown_all  # noqa: E402  (needs the sys.path above)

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
