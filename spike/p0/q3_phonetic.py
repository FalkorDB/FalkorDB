#!/usr/bin/env python3
"""Spike P0, question 3: can accented text reach rphonetic through the engine?

Run against a module built from feat/native-fulltext (025c59b5f), and against Rust main or C
for comparison. Each step runs on a fresh server, because a panic may take the server down.

    python3 spike/p0/q3_phonetic.py --module /path/to/libfalkordb.dylib --label native
"""

import argparse
import os
import shutil

import redis

from repro import q, start, wait_index

INDEX = "CREATE FULLTEXT INDEX FOR (n:P) ON (n.name) OPTIONS {phonetic: 'dm:en'}"
PLAIN = "CREATE FULLTEXT INDEX FOR (n:P) ON (n.name)"

# name, statements run in order; the last one is the one under test.
STEPS = [
    ("control: ASCII write and query on a phonetic field",
     [INDEX, "WAIT", "CREATE (:P {name: 'gomez'})",
      "CALL db.idx.fulltext.queryNodes('P', 'gomes') YIELD node RETURN node.name"]),
    ("write: accented value into a phonetic field",
     [INDEX, "WAIT", "CREATE (:P {name: 'gómez'})"]),
    ("write: accented value, uppercase",
     [INDEX, "WAIT", "CREATE (:P {name: 'GÓMEZ'})"]),
    ("build: phonetic index over existing accented data",
     ["CREATE (:P {name: 'señor garcía'})", INDEX, "WAIT",
      "CALL db.idx.fulltext.queryNodes('P', 'senor') YIELD node RETURN node.name"]),
    ("query: accented term against a phonetic field",
     [INDEX, "WAIT", "CREATE (:P {name: 'gomez'})",
      "CALL db.idx.fulltext.queryNodes('P', 'gómez') YIELD node RETURN node.name"]),
    ("write: accented value into a field that is not phonetic",
     [PLAIN, "WAIT", "CREATE (:P {name: 'gómez'})",
      "CALL db.idx.fulltext.queryNodes('P', 'gómez') YIELD node RETURN node.name"]),
    ("query: accented term, no phonetic field",
     [PLAIN, "WAIT", "CREATE (:P {name: 'gomez'})",
      "CALL db.idx.fulltext.queryNodes('P', 'gómez') YIELD node RETURN node.name"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=6497)
    a = ap.parse_args()
    print(f"# engine: {a.label}  module: {a.module}")
    for name, steps in STEPS:
        p, r, d = start(a.module, a.port)
        last = None
        try:
            for s in steps:
                last = s
                if s == "WAIT":
                    wait_index(r, "g")
                else:
                    rows = q(r, "g", s)
            after = "server alive: " + str(r.ping())
            # Is the graph still usable afterwards?
            after += ", next write: " + str(r.execute_command("GRAPH.QUERY", "g", "CREATE (:Q)")[-1][:1])
            print(f"\n{name}\n  {last}\n  -> ok, rows {rows}; {after}")
        except Exception as e:  # noqa: BLE001
            alive = p.poll() is None
            try:
                usable = str(r.execute_command("GRAPH.QUERY", "g", "RETURN 1")[1]) if alive else "-"
            except Exception as e2:  # noqa: BLE001
                usable = f"{type(e2).__name__}: {e2}"
            log = open(os.path.join(d, "redis.log"), errors="replace").read()
            hits = [ln for ln in log.splitlines() if "panic" in ln.lower() or "char boundary" in ln
                    or "rphonetic" in ln or "crashed by signal" in ln]
            print(f"\n{name}\n  {last}\n  -> {type(e).__name__}: {e}\n  server process alive: {alive}"
                  f" (exit {p.poll()}); RETURN 1 afterwards: {usable}")
            for ln in hits[:6]:
                print("  log: " + ln.strip()[:300])
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait()
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
