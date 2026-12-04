#!/usr/bin/env python3
"""Spike P0, question 2: the index-creation race, on fresh servers.

On each fresh server: create the fulltext index and load 1000 docs in one pipeline, four graphs in
a row, and read the score of a term held by 200 docs (2.0 = df right, 1.0 = df doubled).

    python3 spike/p0/q2_race_fresh.py --module target/release/libfalkordb.dylib --servers 12
"""

import argparse
import shutil

from repro import build, ladder_docs, start, top_scores, LADDER

ap = argparse.ArgumentParser()
ap.add_argument("--module", required=True)
ap.add_argument("--servers", type=int, default=12)
ap.add_argument("--port", type=int, default=6498)
a = ap.parse_args()
docs = ladder_docs()
doubled = total = 0
for s in range(a.servers):
    p, r, d = start(a.module, a.port)
    try:
        out = []
        for t in range(4):
            build(r, f"g{t}", docs, "index, data at once (one pipeline)")
            out.append(top_scores(r, f"g{t}")[LADDER.index(200)])
        doubled += sum(x == 1.0 for x in out)
        total += len(out)
        print(f"fresh server {s:2}: {out}", flush=True)
    finally:
        p.terminate()
        p.wait()
        shutil.rmtree(d, ignore_errors=True)
print(f"df doubled in {doubled} of {total} graphs")
