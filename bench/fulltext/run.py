#!/usr/bin/env python3
"""Fulltext benchmark runner for one FalkorDB module on one corpus.

  run.py --module PATH --label NAME --corpus synthetic-100k|synthetic-1m|real \
         --port 6450 --out results/NAME-CORPUS.json [--redis PATH] [--two-field]
Starts a private redis-server (never 6379), runs every phase, kills only that server.
"""
import argparse, json, os, random, re, shutil, signal, statistics, subprocess, sys, threading, time
import redis

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
# A Redis 8.x redis-server: the C module refuses Valkey.
REDIS_DEFAULT = os.environ.get("REDIS_SERVER", "redis-server")
G = "ft"
STATS_RE = re.compile(rb"Query internal execution time: ([0-9.]+) milliseconds")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lit(s):
    return json.dumps(s, ensure_ascii=False)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summarize(xs):
    if not xs:
        return None
    return {"p50": pct(xs, 50), "p99": pct(xs, 99), "mean": statistics.fmean(xs), "n": len(xs)}


def srv_ms(reply):
    stats = reply[-1] if reply and isinstance(reply[-1], list) else reply
    for e in reversed(stats):
        if isinstance(e, bytes):
            m = STATS_RE.search(e)
            if m:
                return float(m.group(1))
    return None


class Server:
    def __init__(self, a):
        self.a = a
        self.dir = os.path.join(WORK, f"run-{a.label}-{a.corpus}")
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        ext = os.path.splitext(a.module)[1]
        self.mod = os.path.join(self.dir, "module" + ext)
        shutil.copy(a.module, self.mod)  # private copy: overwriting a loaded dylib kills redis on macOS
        self.proc = None

    def start(self):
        a = self.a
        assert a.port != 6379
        try:
            redis.Redis(port=a.port).ping()
            raise RuntimeError(f"port {a.port} already in use")
        except redis.ConnectionError:
            pass
        self.proc = subprocess.Popen(
            [a.redis, "--port", str(a.port), "--save", "", "--appendonly", "no", "--dir", self.dir,
             "--loadmodule", self.mod, "--loglevel", "notice", "--logfile", os.path.join(self.dir, "log.txt")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                r = self.conn()
                r.ping()
                return r
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("server did not start; see " + self.dir)

    def conn(self):
        return redis.Redis(port=self.a.port, socket_timeout=1800)

    def stop(self):
        if self.proc:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(30)
            except Exception:
                self.proc.kill()


def gq(r, query, graph=G):
    return r.execute_command("GRAPH.QUERY", graph, query)


def cyparams(**kw):
    return "CYPHER " + " ".join(f"{k}={v}" for k, v in kw.items()) + " "


def pairs(x):
    if isinstance(x, bytes):
        return x.decode()
    if isinstance(x, dict):
        return {pairs(k): pairs(v) for k, v in x.items()}
    if isinstance(x, list):
        if x and len(x) % 2 == 0 and isinstance(x[0], bytes) and all(isinstance(x[i], bytes) for i in range(0, len(x), 2)):
            return {pairs(x[i]): pairs(x[i + 1]) for i in range(0, len(x), 2)}
        return [pairs(v) for v in x]
    return x


def memory(r, graph):
    try:
        r.execute_command("MEMORY", "PURGE")
    except Exception:
        pass
    time.sleep(0.5)
    info = r.info("memory")
    out = {"used_memory": info["used_memory"], "used_memory_rss": info["used_memory_rss"]}
    try:
        out["graph_memory"] = pairs(r.execute_command("GRAPH.MEMORY", "USAGE", graph))
    except Exception as e:
        out["graph_memory_error"] = str(e)
    return out


def load_docs(r, docs, graph, fields, batch=5000):
    t0 = time.perf_counter()
    for i in range(0, len(docs), batch):
        rows = ",".join("{id:%d,%s}" % (d["id"], ",".join(f"{f}:{lit(d[f])}" for f in fields)) for d in docs[i:i + batch])
        props = ",".join(f"{f}:r.{f}" for f in fields)
        gq(r, f"CYPHER rows=[{rows}] UNWIND $rows AS r CREATE (:Doc {{id:r.id,{props}}})", graph)
    return time.perf_counter() - t0


def indexes(r, graph):
    rep = r.execute_command("GRAPH.QUERY", graph, "CALL db.indexes()")
    hdr = [h.decode() if isinstance(h, bytes) else h for h in rep[0]]
    return hdr, rep[1]


def wait_operational(r, graph, label_prop=None, timeout=3600):
    t0 = time.perf_counter()
    last = None
    while time.perf_counter() - t0 < timeout:
        hdr, rows = indexes(r, graph)
        si = hdr.index("status")
        sts = [(x[si].decode() if isinstance(x[si], bytes) else str(x[si])) for x in rows]
        last = sts
        if rows and all(s == "OPERATIONAL" for s in sts):
            return time.perf_counter() - t0, sts
        time.sleep(0.2)
    raise RuntimeError(f"index not operational: {last}")


def create_ft_index(r, graph, props):
    cols = ",".join(f"d.{p}" for p in props)
    t0 = time.perf_counter()
    form = "CREATE FULLTEXT INDEX"
    try:
        gq(r, f"CREATE FULLTEXT INDEX FOR (d:Doc) ON ({cols})", graph)
    except redis.ResponseError as e:
        log("DDL form failed:", e, "-> procedure form")
        form = "db.idx.fulltext.createNodeIndex"
        args = ",".join(f"'{p}'" for p in props)
        gq(r, f"CALL db.idx.fulltext.createNodeIndex('Doc',{args})", graph)
    call_s = time.perf_counter() - t0
    ready_s, sts = wait_operational(r, graph)
    return {"form": form, "create_call_s": call_s, "ready_s": call_s + ready_s, "statuses": sts}


Q_COUNT = "CALL db.idx.fulltext.queryNodes('Doc', $q) YIELD node, score RETURN count(node), max(score)"
Q_TOP = "CALL db.idx.fulltext.queryNodes('Doc', $q) YIELD node, score RETURN node.id, score ORDER BY score DESC LIMIT 10"


def run_series(r, graph, q, cypher, n, cap_s, warm=20):
    full = cyparams(q=lit(q)) + cypher
    err = None
    try:
        t0 = time.perf_counter()
        for _ in range(warm):
            rep = gq(r, full, graph)
            if time.perf_counter() - t0 > min(3.0, cap_s):
                break
    except redis.ResponseError as e:
        return {"error": str(e)}
    cli, srv = [], []
    t_start = time.perf_counter()
    for _ in range(n):
        t0 = time.perf_counter()
        rep = gq(r, full, graph)
        cli.append((time.perf_counter() - t0) * 1000)
        s = srv_ms(rep)
        if s is not None:
            srv.append(s)
        if time.perf_counter() - t_start > cap_s:
            break
    return {"rows": rep[1], "cli": summarize(cli), "srv": summarize(srv)}


def dec(x):
    return x.decode() if isinstance(x, bytes) else x


def query_phase(r, graph, queries, n, cap_s, phase):
    out = []
    for i, qd in enumerate(queries):
        q = qd["q"]
        c = run_series(r, graph, q, Q_COUNT, n, cap_s)
        t = run_series(r, graph, q, Q_TOP, n, cap_s)
        rec = {"cat": qd["cat"], "q": q, "phase": phase, "df": qd.get("df")}
        if "error" in c:
            rec["error"] = c["error"]
        else:
            row = c["rows"][0] if c["rows"] else [0, None]
            rec["hits"] = int(row[0])
            rec["max_score"] = float(row[1]) if row[1] is not None else None
            rec["count"] = {"cli": c["cli"], "srv": c["srv"]}
        if "error" in t:
            rec["error_top"] = t["error"]
        else:
            rec["top_ids"] = [int(x[0]) for x in t["rows"]]
            rec["top_scores"] = [float(x[1]) for x in t["rows"]]
            rec["top"] = {"cli": t["cli"], "srv": t["srv"]}
        out.append(rec)
        s = rec.get("count", {}).get("srv") or {}
        log(f"  [{phase}] {qd['cat']:12s} {q[:40]:40s} hits={rec.get('hits')} srv p50={s.get('p50')}")
    return out


def concurrency_phase(srv, queries, threads=16, secs=20):
    qs = [cyparams(q=lit(x["q"])) + Q_COUNT for x in queries]
    stop = time.time() + secs
    lat, errs = [], [0]
    lock = threading.Lock()

    def worker(seed):
        rng = random.Random(seed)
        c = srv.conn()
        mine = []
        while time.time() < stop:
            q = rng.choice(qs)
            t0 = time.perf_counter()
            try:
                gq(c, q)
            except Exception:
                errs[0] += 1
                continue
            mine.append((time.perf_counter() - t0) * 1000)
        with lock:
            lat.extend(mine)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    el = time.perf_counter() - t0
    return {"threads": threads, "secs": el, "queries": len(lat), "qps": len(lat) / el, "errors": errs[0],
            "p50": pct(lat, 50), "p99": pct(lat, 99), "mean": statistics.fmean(lat)}


def timed_ops(fn, max_ops, cap_s):
    t0 = time.perf_counter()
    n = 0
    lat = []
    while n < max_ops and time.perf_counter() - t0 < cap_s:
        a = time.perf_counter()
        fn(n)
        lat.append((time.perf_counter() - a) * 1000)
        n += 1
    el = time.perf_counter() - t0
    return {"ops": n, "secs": el, "ops_per_s": n / el, "p50_ms": pct(lat, 50), "p99_ms": pct(lat, 99)}


def write_phase(r, docs, cap_s):
    out = {}
    t0 = time.perf_counter()
    gq(r, "CREATE INDEX FOR (d:Doc) ON (d.id)")
    ready, _ = wait_operational(r, G)
    out["range_index_ready_s"] = time.perf_counter() - t0
    BASE = 10_000_000
    texts = [d["text"] for d in docs[:5000]]
    rng = random.Random(7)

    out["create_batch1"] = timed_ops(
        lambda i: gq(r, cyparams(id=BASE + i, t=lit(texts[i % len(texts)])) + "CREATE (:Doc {id:$id, text:$t})"), 3000, cap_s)
    n1 = out["create_batch1"]["ops"]
    B2 = BASE + 1_000_000

    def b100(i):
        rows = ",".join("{id:%d,t:%s}" % (B2 + i * 100 + j, lit(texts[(i * 100 + j) % len(texts)])) for j in range(100))
        gq(r, f"CYPHER rows=[{rows}] UNWIND $rows AS r CREATE (:Doc {{id:r.id, text:r.t}})")

    out["create_batch100"] = timed_ops(b100, 300, cap_s)
    out["create_batch100"]["docs_per_s"] = out["create_batch100"]["ops_per_s"] * 100
    ids = [rng.randrange(0, len(docs)) for _ in range(5000)]
    out["update"] = timed_ops(
        lambda i: gq(r, cyparams(id=ids[i], t=lit(texts[(i * 7 + 3) % len(texts)])) + "MATCH (d:Doc {id:$id}) SET d.text = $t"), 3000, cap_s)
    # visibility sanity: unique token must be searchable right after update, and gone after delete
    gq(r, cyparams(id=ids[0]) + "MATCH (d:Doc {id:$id}) SET d.text = 'zzuniquetokenxx alpha'")
    vis = gq(r, cyparams(q=lit("zzuniquetokenxx")) + Q_COUNT)[1][0][0]
    out["update_visible_hits"] = int(vis)
    out["delete"] = timed_ops(
        lambda i: gq(r, cyparams(id=BASE + i) + "MATCH (d:Doc {id:$id}) DELETE d"), n1, cap_s)
    gone = gq(r, cyparams(q=lit("alpha")) + "CALL db.idx.fulltext.queryNodes('Doc', 'zzuniquetokenxx') YIELD node RETURN count(node)")
    out["live_docs_after"] = int(gq(r, "MATCH (d:Doc) RETURN count(d)")[1][0][0])
    return out


def two_field_phase(srv, r, docs, queries, n, cap_s):
    import collections
    sub = docs[:100000]
    gname = "ft2"
    res = {}
    res["load_s"] = load_docs(r, sub, gname, ["title", "text"])
    res["index"] = create_ft_index(r, gname, ["title", "text"])
    res["memory"] = memory(r, gname)
    rng = random.Random(11)
    tc = collections.Counter(w for d in sub for w in set(re.findall(r"[a-z]{4,}", d["title"].lower())))
    pool = sorted(w for w, c in tc.items() if 10 <= c <= max(50, len(sub) // 500))
    if len(pool) < 3:
        pool = [w for w, _ in tc.most_common(50)]
    tw = rng.sample(pool, 3)
    meds = [x["q"] for x in queries if x["cat"] == "single_med"][:3]
    qs = []
    for a, b in zip(tw, meds):
        qs += [{"cat": "mf_any", "q": a}, {"cat": "mf_title", "q": f"@title:{a}"}, {"cat": "mf_text", "q": f"@text:{a}"},
               {"cat": "mf_both", "q": f"@title:{a} @text:{b}"}, {"cat": "mf_or", "q": f"@title:{a}|@text:{b}"}]
    res["queries"] = query_phase(r, gname, qs, n, cap_s, "two-field")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--redis", default=REDIS_DEFAULT)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--cap", type=float, default=6.0, help="seconds cap per query series")
    ap.add_argument("--conc-secs", type=int, default=20)
    ap.add_argument("--two-field", action="store_true")
    ap.add_argument("--skip", default="", help="comma list: queries,conc,writes")
    a = ap.parse_args()
    skip = set(a.skip.split(","))
    docs = [json.loads(l) for l in open(os.path.join(WORK, f"corpus-{a.corpus}.jsonl"))]
    qd = json.load(open(os.path.join(WORK, f"queries-{a.corpus}.json")))
    queries = qd["queries"]
    srv = Server(a)
    res = {"label": a.label, "corpus": a.corpus, "module": a.module, "n_docs": len(docs),
           "started": time.strftime("%F %T"), "wall_s": None}
    T0 = time.time()
    try:
        r = srv.start()
        log("server up", r.info("server").get("redis_version"))
        res["load_s"] = load_docs(r, docs, G, ["text"])
        log("loaded", len(docs), "docs in", round(res["load_s"], 1), "s")
        res["mem_before_index"] = memory(r, G)
        res["index"] = create_ft_index(r, G, ["text"])
        hdr, rows = indexes(r, G)
        res["index"]["db_indexes"] = [[dec(x) if isinstance(x, bytes) else x for x in row] for row in rows]
        log("index", res["index"]["form"], "ready in", round(res["index"]["ready_s"], 1), "s", res["index"]["statuses"])
        res["mem_after_index"] = memory(r, G)
        if "queries" not in skip:
            res["queries"] = query_phase(r, G, queries, a.runs, a.cap, "main")
        if "conc" not in skip:
            res["concurrency"] = concurrency_phase(srv, queries, 16, a.conc_secs)
            log("concurrency", res["concurrency"])
        if "writes" not in skip:
            res["writes"] = write_phase(r, docs, 10.0)
            log("writes", json.dumps(res["writes"]))
        if a.two_field:
            res["two_field"] = two_field_phase(srv, r, docs, queries, min(a.runs, 100), a.cap)
    except Exception as e:
        import traceback
        traceback.print_exc()
        res["fatal"] = repr(e)
    finally:
        srv.stop()
    res["wall_s"] = time.time() - T0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    log("wrote", a.out, "wall", round(res["wall_s"]))


if __name__ == "__main__":
    main()
