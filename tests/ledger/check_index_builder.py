#!/usr/bin/env python3
"""Check that a module starts the index builder: its threads exist, and an async build finishes.

A module built with only `graph/`'s feature once compiled the native index in and never started
its builder, so every CREATE INDEX stayed under construction. This loads MODULE into a server of
its own and asks for the two observables:

* the builder's threads (``falkordb-index-build-<n>``, ``falkordb-index-`` once Linux truncates the
  name to 15 bytes) are in the server's process. Read from /proc, so on Linux only;
* a Range index and a vector index, each created over nodes that already hold their attribute,
  reach OPERATIONAL. CREATE INDEX returns first; the builder fills the index after.

Usage::

    check_index_builder.py --module target/release/libfalkordb.so [--server valkey-server]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

INDEXES = {
    "L": "CREATE INDEX FOR (n:L) ON (n.v)",
    "V": "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 2, similarityFunction: 'euclidean'}",
}
NODES = 100_000
TIMEOUT = 120.0


def builder_threads(pid: int) -> list[str] | None:
    """The names of the server's builder threads, or None where /proc cannot say."""
    tasks = Path(f"/proc/{pid}/task")
    if not tasks.is_dir():
        return None
    names = [(task / "comm").read_text().strip() for task in tasks.iterdir()]
    return sorted(name for name in names if name.startswith("falkordb-index-"))


def statuses(db: redis.Redis) -> dict[str, str]:
    rows = db.execute_command("GRAPH.QUERY", "g", "CALL db.indexes() YIELD label, status")[1]
    return {row[0].decode(): row[1].decode() for row in rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--module", type=Path, required=True)
    ap.add_argument("--server", default="valkey-server")
    ap.add_argument("--port", type=int, default=26391)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as workdir:
        server = subprocess.Popen(
            [args.server, "--port", str(args.port), "--save", "", "--dir", workdir,
             "--loadmodule", str(args.module.resolve())],
            stdout=subprocess.DEVNULL,
        )
        try:
            # No retry: a query that outlives a timeout must not run twice (tests/infra/clients.py).
            client = redis.Redis(port=args.port, protocol=2, socket_timeout=600, retry=Retry(NoBackoff(), 0))
            return check(server, client)
        finally:
            server.terminate()
            server.wait(timeout=30)


def check(server: subprocess.Popen, db: redis.Redis) -> int:
    for _ in range(100):
        try:
            db.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.1)
    threads = builder_threads(server.pid)
    print(f"builder threads: {threads if threads is not None else 'not readable here (no /proc)'}")
    ok = threads is None or bool(threads)

    db.execute_command("GRAPH.QUERY", "g", f"UNWIND range(1, {NODES}) AS i CREATE (:L {{v: i}})")
    db.execute_command("GRAPH.QUERY", "g", f"UNWIND range(1, {NODES}) AS i CREATE (:V {{e: vecf32([i, i])}})")
    started = time.monotonic()
    for query in INDEXES.values():
        db.execute_command("GRAPH.QUERY", "g", query)
    seen = statuses(db)
    print(f"right after CREATE INDEX: {seen}")
    while set(seen) != set(INDEXES) or any(s != "OPERATIONAL" for s in seen.values()):
        if time.monotonic() - started > TIMEOUT:
            print(f"error: not built after {TIMEOUT:.0f} s: {seen}")
            return 1
        time.sleep(0.05)
        seen = statuses(db)
    print(f"OPERATIONAL after {time.monotonic() - started:.2f} s: {seen}")
    if not ok:
        print("error: the server has no falkordb-index-build thread")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
