import os
import sys

# The root suites (e2e, functions, TCK, MVCC, concurrency) share the flow
# suite's `common` module rather than keeping a second one of the same name.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "flow"))


def pytest_configure(config):
    # Kept on `common`, not in this module: tests/flow/conftest.py is also named
    # `conftest`, so a mixed flow + root run cannot import it from here.
    import common
    common.pytest_config = config