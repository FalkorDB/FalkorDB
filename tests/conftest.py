import os
import sys

# The root suites (e2e, functions, TCK, MVCC, concurrency) share the flow
# suite's `common` module rather than keeping a second one of the same name.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "flow"))


def pytest_configure(config):
    global pytest_config
    pytest_config = config