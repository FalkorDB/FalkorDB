#!/usr/bin/env python3
"""Spike P0: reproductions for questions 1 (prefix expansion cap) and 2 (df double count).

Starts a private redis-server with the given FalkorDB module, runs the probes through
GRAPH.QUERY only, prints what it sees and stops the server. Changes nothing in the engine.

    python3 spike/p0/repro.py --module target/release/libfalkordb.dylib --label rust-main q1 q2
    python3 spike/p0/repro.py --module /path/to/falkordb.so --label c q1 q2

Needs `redis` (pip) and a redis-server on PATH (or $REDIS_SERVER).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import redis


def start(module, port):
    d = tempfile.mkdtemp(prefix="p0-")
    exe = os.environ.get("REDIS_SERVER", "redis-server")
    p = subprocess.Popen(
        [exe, "--port", str(port), "--loadmodule", os.path.abspath(module),
         "--save", "", "--dir", d, "--logfile", os.path.join(d, "redis.log")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r = redis.Redis(port=port, decode_responses=True)
    for _ in range(100):
        try:
            r.ping()
            return p, r, d
        except redis.exceptions.ConnectionError:
            time.sleep(0.1)
    raise SystemExit(f"server did not start, see {d}/redis.log")


def q(r, g, query):
    """Rows of a query (verbose protocol: header, rows, stats)."""
    res = r.execute_command("GRAPH.QUERY", g, query)
    return res[1] if len(res) == 3 else []


def wait_index(r, g):
    for _ in range(600):
        rows = q(r, g, "CALL db.indexes() YIELD status RETURN status")
        if rows and all(row[0] == "OPERATIONAL" for row in rows):
            return
        time.sleep(0.05)
    raise SystemExit("index never became operational")


def word(i):
    """A distinct lowercase word per i, letters only (no digits, nothing a stemmer strips)."""
    s = ""
    for _ in range(4):
        s += "bcdfghjklm"[i % 10]
        i //= 10
    return s + "k"


# ---------------------------------------------------------------------------------------------
# Question 1: how many terms does a prefix expand to?
# ---------------------------------------------------------------------------------------------

def q1(r):
    print("## Q1 prefix expansion")
    print("n distinct terms sharing prefix 'zq', one per node; rows of queryNodes('D', 'zq*')")
    for order in ("data-then-index", "index-then-data"):
        for n in (150, 200, 201, 500, 5000):
            g = f"q1-{order}-{n}"
            mk_data = f"UNWIND range(0, {n - 1}) AS i CREATE (:D {{id: i, t: 'zq' + toString(i) + 'x'}})"
            mk_index = "CREATE FULLTEXT INDEX FOR (n:D) ON (n.t)"
            if order == "data-then-index":
                q(r, g, mk_data)
                q(r, g, mk_index)
            else:
                q(r, g, mk_index)
                q(r, g, mk_data)
            wait_index(r, g)
            hits = q(r, g, "CALL db.idx.fulltext.queryNodes('D', 'zq*') YIELD node RETURN count(node)")[0][0]
            # A second prefix on the same index, wider than the first: digits narrow it.
            sub = q(r, g, "CALL db.idx.fulltext.queryNodes('D', 'zq1*') YIELD node RETURN count(node)")[0][0]
            want_sub = sum(1 for i in range(n) if str(i).startswith("1"))
            print(f"  {order:16} n={n:5}  zq* -> {hits:5}   zq1* -> {sub:5} (of {want_sub})")
            r.execute_command("GRAPH.DELETE", g)


# ---------------------------------------------------------------------------------------------
# Question 2: is a document counted twice in df when the index exists before the data?
# ---------------------------------------------------------------------------------------------
#
# RediSearch's TFIDF here: score = tf / maxFreq * idf, idf = logb(1 + N / df) (floor of log2).
# df is not readable through the graph API, so the corpus is built so that the score of a
# one-term query steps when df doubles, for a ladder of df values.

N_DOCS = 1000
LADDER = (1, 2, 5, 10, 20, 50, 100, 200, 333, 345)
INDEX = "CREATE FULLTEXT INDEX FOR (n:D) ON (n.t)"


def term(df):
    return f"w{'abcdefghij'[LADDER.index(df)]}k"


def ladder_docs():
    """Text per doc: term(df) is in exactly df docs, plus one unique word per doc."""
    return [" ".join([word(i)] + [term(df) for df in LADDER if i < df]) for i in range(N_DOCS)]


def order_docs():
    """Two terms; which docs rank first depends on whether df is doubled.

    `rimok` in 333 docs, each `rimok rimok u u u` (tf/maxFreq = 2/3); `kovat` in 345 other docs,
    each `kovat u` (tf/maxFreq = 1). True idf: rimok 2, kovat 1 -> rimok docs score 1.33, kovat
    docs 1.00. With df doubled both idf are 1 -> rimok docs 0.67, kovat docs 1.00: the order flips.
    """
    docs = []
    for i in range(N_DOCS):
        u = word(i)
        docs.append(f"rimok rimok {u} {u} {u}" if i < 333 else f"kovat {u}" if i < 678 else u)
    return docs


def load_queries(docs, chunk=250):
    for s in range(0, len(docs), chunk):
        lit = ", ".join(f"[{s + j}, '{t}']" for j, t in enumerate(docs[s:s + chunk]))
        yield f"UNWIND [{lit}] AS d CREATE (:D {{id: d[0], t: d[1]}})"


def build(r, g, docs, how):
    """Build graph `g` one of the ways under test."""
    if how == "data, index":
        for c in load_queries(docs):
            q(r, g, c)
        q(r, g, INDEX)
    elif how == "index, wait until OPERATIONAL, data":
        q(r, g, INDEX)
        wait_index(r, g)
        for c in load_queries(docs):
            q(r, g, c)
    elif how == "index, data at once (one pipeline)":
        # No round trip between the index creation and the first write: the write can commit
        # before the engine's background population job has run its first batch.
        pipe = r.pipeline(transaction=False)
        pipe.execute_command("GRAPH.QUERY", g, INDEX)
        for c in load_queries(docs):
            pipe.execute_command("GRAPH.QUERY", g, c)
        pipe.execute()
    elif how == "data, index, SET n.t = n.t + ' zz'":
        build(r, g, docs, "data, index")
        wait_index(r, g)
        q(r, g, "MATCH (n:D) SET n.t = n.t + ' zz'")
    elif how == "data, index, SET n.other = 1":
        build(r, g, docs, "data, index")
        wait_index(r, g)
        q(r, g, "MATCH (n:D) SET n.other = 1")
    else:
        raise ValueError(how)
    wait_index(r, g)


def top_scores(r, g):
    out = []
    for df in LADDER:
        rows = q(r, g, f"CALL db.idx.fulltext.queryNodes('D', '{term(df)}') YIELD node, score "
                       f"RETURN count(node), max(score)")
        assert rows[0][0] == df, (g, df, rows)
        out.append(float(rows[0][1]))
    return out


HOWS = ("data, index",
        "index, wait until OPERATIONAL, data",
        "index, data at once (one pipeline)",
        "data, index, SET n.t = n.t + ' zz'",
        "data, index, SET n.other = 1")


def q2(r, gc_wait, trials):
    import math
    print("## Q2 df double count")
    docs = ladder_docs()
    print(f"\n  score of a one-term query (max over hits) per true df, {N_DOCS} docs")
    print("  " + "how the graph was built".ljust(44) + "".join(f"{df:>6}" for df in LADDER))
    for mult in (1, 2):
        print("  " + f"expected, floor(log2(1 + 1001/(df x {mult})))".ljust(44)
              + "".join(f"{math.floor(math.log2(1 + (N_DOCS + 1) / (df * mult))):6.2f}" for df in LADDER))
    kept = []
    for how in HOWS:
        g = f"q2-{HOWS.index(how)}"
        build(r, g, docs, how)
        print("  " + how.ljust(44) + "".join(f"{s:6.2f}" for s in top_scores(r, g)))
        kept.append((how, g))

    # The pipelined build is a race: repeat it and count.
    doubled = 0
    for t in range(trials):
        g = f"q2-race-{t}"
        build(r, g, docs, "index, data at once (one pipeline)")
        doubled += top_scores(r, g)[LADDER.index(200)] == 1.0
        r.execute_command("GRAPH.DELETE", g)
    print(f"\n  'index, data at once' repeated {trials} times on this server: "
          f"df of the df=200 term doubled in {doubled}")

    print("\n  order: queryNodes('D', 'rimok|kovat') top 5 as id:score "
          "(id < 333 holds rimok, 333..677 kovat)")
    for how in HOWS[:4]:
        g = f"q2-order-{HOWS.index(how)}"
        build(r, g, order_docs(), how)
        top = q(r, g, "CALL db.idx.fulltext.queryNodes('D', 'rimok|kovat') YIELD node, score "
                      "RETURN node.id, score ORDER BY score DESC, node.id LIMIT 5")
        print("  " + how.ljust(44) + "  ".join(f"{i}:{float(s):.2f}" for i, s in top))

    if gc_wait:
        print(f"\n  the first table again after {gc_wait}s (RediSearch's fork GC runs every 30s)")
        time.sleep(gc_wait)
        for how, g in kept:
            print("  " + how.ljust(44) + "".join(f"{s:6.2f}" for s in top_scores(r, g)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", help="module to load into a private redis-server")
    ap.add_argument("--connect", type=int, help="instead: port of a server already running the module")
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=6491)
    ap.add_argument("--gc-wait", type=int, default=0, help="seconds to wait before re-reading Q2 scores")
    ap.add_argument("--trials", type=int, default=20, help="repeats of the pipelined Q2 build")
    ap.add_argument("what", nargs="+", choices=["q1", "q2"])
    a = ap.parse_args()
    if a.connect:
        p, d, r = None, None, redis.Redis(port=a.connect, decode_responses=True)
    else:
        p, r, d = start(a.module, a.port)
    try:
        mods = r.execute_command("MODULE", "LIST")
        print(f"# engine: {a.label}  module: {a.module or 'server on port %d' % a.connect}")
        print(f"# MODULE LIST: {mods}")
        print(f"# redis: {r.info('server')['redis_version']}")
        if "q1" in a.what:
            q1(r)
        if "q2" in a.what:
            q2(r, a.gc_wait, a.trials)
    finally:
        if p:
            p.terminate()
            p.wait()
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
