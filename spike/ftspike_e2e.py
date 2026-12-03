"""SPIKE S1 end-to-end: single-node writes of 50-word strings into a 1M-document full-text index,
Rust spike head against the C engine (RediSearch), same workload.

    uv run --project bench python spike/ftspike_e2e.py --engine rust --backend imbl --seal 65536
    uv run --project bench python spike/ftspike_e2e.py --engine c --module /path/falkordb.so

Phases, each timed per query from the client (one connection, sequential):
  1. load N :Doc nodes with a `text` of W Zipf(1.0) words over a V-word vocabulary;
  2. baseline: U updates `SET n.text = <new string>` with no full-text index;
  3. create the index (Rust: native spike; C: RediSearch, nostem, no stopwords) and wait;
  4. U updates of random existing nodes, then C creates of new nodes, with the index.
Memory: phys_footprint and `heap -s` live bytes before and after the index exists.
"""

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import redis

_F = ['ri_user_time', 'ri_system_time', 'ri_pkg_idle_wkups', 'ri_interrupt_wkups', 'ri_pageins',
      'ri_wired_size', 'ri_resident_size', 'ri_phys_footprint']


class RI(ctypes.Structure):
    _fields_ = [('ri_uuid', ctypes.c_uint8 * 16)] + [(f, ctypes.c_uint64) for f in _F] + [
        ('pad', ctypes.c_uint64 * 64)]


_lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib')


def footprint_mb(pid):
    ri = RI()
    if _lib.proc_pid_rusage(int(pid), 4, ctypes.byref(ri)) != 0:
        return float('nan')
    return ri.ri_phys_footprint / 2**20


def heap_mb(pid):
    out = subprocess.run(['heap', '-s', str(pid)], capture_output=True, text=True).stdout
    m = re.search(r'All zones:\s*([\d,]+) nodes \(([\d,]+) bytes\)', out)
    return int(m.group(2).replace(',', '')) / 2**20 if m else float('nan')


def corpus(vocab, seed):
    rng = np.random.default_rng(seed)
    letters = np.array(list('abcdefghijklmnopqrstuvwxyz'))
    words = []
    for i in range(vocab):
        n = 3 + (i * 2654435761 % 8)
        w = ''.join(letters[rng.integers(0, 26, n)])
        r, suffix = i, ''
        while True:
            suffix += letters[r % 26]
            r //= 26
            if r == 0:
                break
        words.append(w + suffix)
    words = np.array(words, dtype=object)
    cdf = np.cumsum(1.0 / np.arange(1, vocab + 1))
    cdf /= cdf[-1]
    return words, cdf, rng


def texts(words, cdf, rng, n, w):
    ranks = np.searchsorted(cdf, rng.random((n, w)))
    ranks = np.minimum(ranks, len(words) - 1)
    return [' '.join(row) for row in words[ranks]]


def q(r, query, timeout=None):
    t = time.perf_counter()
    res = r.execute_command('GRAPH.QUERY', 'g', query, '--compact')
    dt = time.perf_counter() - t
    stats = res[-1]
    internal = None
    for s in stats:
        s = s.decode() if isinstance(s, bytes) else s
        if 'internal execution time' in s:
            internal = float(s.split(':')[1].split()[0])
    return res, dt, internal


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round((len(xs) - 1) * p)))]


def summary(name, lat_s, internal_ms):
    ms = [x * 1000 for x in lat_s]
    d = {
        'phase': name, 'n': len(ms),
        'p50_ms': pct(ms, 0.5), 'p90_ms': pct(ms, 0.9), 'p99_ms': pct(ms, 0.99),
        'p999_ms': pct(ms, 0.999), 'max_ms': max(ms), 'mean_ms': sum(ms) / len(ms),
    }
    if internal_ms and internal_ms[0] is not None:
        d.update({'int_p50_ms': pct(internal_ms, 0.5), 'int_p99_ms': pct(internal_ms, 0.99),
                  'int_max_ms': max(internal_ms)})
    print(json.dumps(d), flush=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=['rust', 'c'], required=True)
    ap.add_argument('--module')
    ap.add_argument('--backend', default='imbl')
    ap.add_argument('--seal', type=int, default=65536)
    ap.add_argument('--docs', type=int, default=1_000_000)
    ap.add_argument('--words', type=int, default=50)
    ap.add_argument('--vocab', type=int, default=200_000)
    ap.add_argument('--updates', type=int, default=20_000)
    ap.add_argument('--creates', type=int, default=10_000)
    ap.add_argument('--port', type=int, default=6420)
    ap.add_argument('--out', default=None)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    module = a.module or str(root / 'target/release/libfalkordb.dylib')
    work = Path(os.environ.get('TMPDIR', '/tmp')) / f'ftspike-{a.engine}-{a.port}'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = dict(os.environ)
    if a.engine == 'rust':
        env['FT_SPIKE'] = a.backend
        env['FT_SPIKE_SEAL'] = str(a.seal)
    log = open(work / 'server.log', 'w')
    proc = subprocess.Popen(
        ['redis-server', '--port', str(a.port), '--save', '', '--dir', str(work),
         '--loadmodule', module, 'THREAD_COUNT', str(a.threads)],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    r = redis.Redis(port=a.port, socket_timeout=None, retry_on_timeout=False, retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0))
    for _ in range(100):
        try:
            r.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.1)
    results = {'args': vars(a), 'phases': []}
    try:
        words, cdf, rng = corpus(a.vocab, 42)
        t0 = time.time()
        q(r, 'CREATE (:Warm)')
        batch = 5000
        for start in range(0, a.docs, batch):
            n = min(batch, a.docs - start)
            rows = texts(words, cdf, rng, n, a.words)
            lit = '[' + ','.join(f"'{s}'" for s in rows) + ']'
            q(r, f'UNWIND {lit} AS t CREATE (:Doc {{text: t}})')
        load_s = time.time() - t0
        print(f'loaded {a.docs} docs in {load_s:.0f}s', flush=True)
        def updates(n, phase):
            lat, internal = [], []
            ids = rng.integers(0, a.docs, n)
            new = texts(words, cdf, rng, n, a.words)
            for i, s in zip(ids, new):
                _, dt, it = q(r, f"MATCH (n:Doc) WHERE id(n) = {int(i) + 1} SET n.text = '{s}'")
                lat.append(dt)
                internal.append(it)
            results['phases'].append(summary(phase, lat, internal))

        def creates(n, phase):
            lat, internal = [], []
            for s in texts(words, cdf, rng, n, a.words):
                _, dt, it = q(r, f"CREATE (:Doc {{text: '{s}'}})")
                lat.append(dt)
                internal.append(it)
            results['phases'].append(summary(phase, lat, internal))

        updates(min(a.updates, 5000), 'update_no_index')
        time.sleep(2)
        mem0 = {'footprint_mb': footprint_mb(proc.pid), 'heap_mb': heap_mb(proc.pid)}
        print('memory before index', mem0, flush=True)


        t0 = time.time()
        if a.engine == 'rust':
            q(r, 'CREATE FULLTEXT INDEX FOR (n:Doc) ON (n.text)')
        else:
            q(r, "CALL db.idx.fulltext.createNodeIndex({label: 'Doc', stopwords: [], language: 'english'}, {field: 'text', nostem: true})")
        probe = words[0]
        while True:
            try:
                res, _, _ = q(r, f"CALL db.idx.fulltext.queryNodes('Doc', '{probe}') YIELD node RETURN count(node)")
                cnt = res[1][0][0][1] if isinstance(res[1][0][0], list) else res[1][0][0]
                if cnt and int(cnt) > 0:
                    break
            except redis.ResponseError as e:
                if 'construction' not in str(e) and 'operational' not in str(e):
                    raise
            time.sleep(1)
        # C builds in the background: wait until the count stops moving.
        last = None
        while True:
            res, _, _ = q(r, f"CALL db.idx.fulltext.queryNodes('Doc', '{probe}') YIELD node RETURN count(node)")
            cnt = str(res[1])
            if cnt == last:
                break
            last = cnt
            time.sleep(3)
        build_s = time.time() - t0
        print(f'index ready in {build_s:.0f}s; probe count {last}', flush=True)
        time.sleep(2)
        mem1 = {'footprint_mb': footprint_mb(proc.pid), 'heap_mb': heap_mb(proc.pid)}
        print('memory after index', mem1, flush=True)
        results['memory'] = {'before': mem0, 'after_index': mem1,
                             'index_heap_bytes_per_doc': (mem1['heap_mb'] - mem0['heap_mb']) * 2**20 / a.docs,
                             'index_footprint_bytes_per_doc': (mem1['footprint_mb'] - mem0['footprint_mb']) * 2**20 / a.docs}
        print(json.dumps(results['memory']), flush=True)
        results['build_s'] = build_s

        updates(a.updates, 'update_indexed')
        creates(a.creates, 'create_indexed')
        mem2 = {'footprint_mb': footprint_mb(proc.pid), 'heap_mb': heap_mb(proc.pid)}
        results['memory']['after_writes'] = mem2
        print('memory after writes', mem2, flush=True)
        # Answers: counts for a few terms of several ranks.
        counts = {}
        for rank in (0, 10, 1000, 50000):
            res, _, _ = q(r, f"CALL db.idx.fulltext.queryNodes('Doc', '{words[rank]}') YIELD node RETURN count(node)")
            counts[str(words[rank])] = str(res[1])
        results['counts'] = counts
        print(json.dumps(counts), flush=True)
    finally:
        proc.terminate()
        proc.wait()
        log.close()
        if a.out:
            Path(a.out).write_text(json.dumps(results, indent=1))
        print(open(work / 'server.log').read()[-3000:] if a.engine == 'rust' else '', file=sys.stderr)


if __name__ == '__main__':
    main()
