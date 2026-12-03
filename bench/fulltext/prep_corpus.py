#!/usr/bin/env python3
"""Corpus + query-set generator.  Output (cached in work/):
  corpus-<name>.jsonl   one {"id":int,"title":str,"text":str} per line
  queries-<name>.json   list of {"cat","q","kind"} chosen from corpus df stats
Usage: prep_corpus.py synthetic-100k|synthetic-1m|real [--force]
"""
import json, os, random, re, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
SEED = 20261203
STOP = set("a is the an and are as at be but by for if in into it no not of on or such that their then there these they this to was will with".split())
TOK = re.compile(r"[a-z0-9]+")


def synth_vocab(rng, n=50000):
    cons = "bcdfghjklmnprstvwz"
    vow = "aeiou"
    words, seen = [], set()
    while len(words) < n:
        syl = rng.choice([1, 2, 2, 3, 3, 4, 5])
        w = "".join(rng.choice(cons) + rng.choice(vow) + (rng.choice(cons) if rng.random() < .35 else "") for _ in range(syl))
        if rng.random() < .05:
            w += str(rng.randrange(1, 999))
        if w in seen or w in STOP or len(w) < 3:
            continue
        seen.add(w)
        words.append(w)
    return words


def gen_synthetic(n_docs, path):
    rng = random.Random(SEED)
    vocab = synth_vocab(rng)
    ranks = np.arange(1, len(vocab) + 1, dtype=np.float64)
    p = ranks ** -1.1
    p /= p.sum()
    nrng = np.random.default_rng(SEED)
    with open(path, "w") as f:
        done = 0
        while done < n_docs:
            chunk = min(50000, n_docs - done)
            lens = nrng.integers(10, 61, size=chunk)
            draw = nrng.choice(len(vocab), size=int(lens.sum()), p=p)
            tl = nrng.integers(3, 7, size=chunk)
            tdraw = nrng.choice(len(vocab), size=int(tl.sum()), p=p)
            o = to = 0
            for i in range(chunk):
                text = " ".join(vocab[j] for j in draw[o:o + lens[i]])
                title = " ".join(vocab[j] for j in tdraw[to:to + tl[i]])
                o += lens[i]; to += tl[i]
                f.write(json.dumps({"id": done + i, "title": title, "text": text}) + "\n")
            done += chunk


def gen_real(path):
    import pyarrow.parquet as pq
    src = os.path.join(WORK, "raw", "simple.parquet")
    if not os.path.exists(src):
        sys.exit("download %s first (see README)" % src)
    pf = pq.ParquetFile(src)
    rng = random.Random(SEED)
    n = 0
    with open(path, "w") as f:
        for rb in pf.iter_batches(batch_size=2000, columns=["title", "text"]):
            for title, text in zip(rb.column("title").to_pylist(), rb.column("text").to_pylist()):
                for para in text.split("\n"):
                    para = para.strip()
                    if len(para) < 150:
                        continue
                    if len(para) > 1000:
                        para = para[:1000].rsplit(" ", 1)[0]
                    f.write(json.dumps({"id": n, "title": title, "text": para}) + "\n")
                    n += 1
    print("real docs:", n)


def pick_queries(path, qpath):
    rng = random.Random(SEED + 1)
    df = collections.Counter()
    docs_tokens = []
    n = 0
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            toks = TOK.findall(d["text"].lower())
            df.update(set(toks))
            n += 1
            # sample docs for co-occurrence picks
            if n % 50 == 0:
                docs_tokens.append(toks)
    cand = [(w, c) for w, c in df.items() if w not in STOP and len(w) >= 3 and w.isalpha()]
    cand.sort(key=lambda x: -x[1])
    words = [w for w, _ in cand]

    def by_df(lo, hi):
        return [w for w, c in cand if lo <= c <= hi]

    # df-banded pools
    freq = words[3:60]                              # frequent: top-ranked
    med = by_df(max(5, int(n * 0.0005)), max(10, int(n * 0.005)))
    rare = by_df(2, max(6, n // 50000))
    mid = by_df(max(3, int(n * 0.0002)), max(10, int(n * 0.01)))   # general-purpose mid pool
    pool = lambda p, k: rng.sample(p, min(k, len(p)))
    Q = []
    add = lambda cat, q: Q.append({"cat": cat, "q": q})
    for w in [freq[0], freq[len(freq) // 3], freq[2 * len(freq) // 3]]:
        add("single_freq", w)
    for w in pool(med, 3): add("single_med", w)
    for w in pool(rare, 3): add("single_rare", w)
    # AND: terms co-occurring in a sampled doc
    def doc_terms(k, lo_df, hi_df):
        for _ in range(1000):
            t = rng.choice(docs_tokens)
            ts = list(dict.fromkeys(x for x in t if x in df and x not in STOP and x.isalpha() and len(x) >= 3 and lo_df <= df[x] <= hi_df))
            if len(ts) >= k:
                return rng.sample(ts, k)
        raise SystemExit("cannot pick co-occurring terms")
    hi = max(50, int(n * 0.05))
    lo = max(5, int(n * 0.0005))
    for _ in range(3): add("and2", " ".join(doc_terms(2, lo, hi)))
    for _ in range(3): add("and3", " ".join(doc_terms(3, lo, hi)))
    for _ in range(3):
        a, b = pool(mid, 2); add("or", f"{a}|{b}")
    for _ in range(3):
        a = rng.choice(freq[:25]); b = pool(med, 1)[0]; add("not", f"{a} -{b}")
    # prefix: 3-4 char prefixes of mid words, vary breadth
    seenp = set()
    for _ in range(3):
        while True:
            w = rng.choice(mid)
            k = rng.choice([3, 4, 5])
            if len(w) > k and w[:k] not in seenp:
                seenp.add(w[:k]); add("prefix", w[:k] + "*"); break
    long_mid = [w for w in mid if len(w) >= 6]
    for _ in range(3): add("fuzzy1", "%" + rng.choice(long_mid) + "%")
    for _ in range(3): add("fuzzy2", "%%" + rng.choice(long_mid) + "%%")
    # phrase: adjacent pair from a doc
    for _ in range(3):
        for _ in range(1000):
            t = rng.choice(docs_tokens)
            i = rng.randrange(0, max(1, len(t) - 1))
            if i + 1 < len(t) and all(x in df and x not in STOP and x.isalpha() and len(x) >= 3 for x in t[i:i + 2]):
                add("phrase", '"%s %s"' % (t[i], t[i + 1])); break
    for _ in range(3):
        a, b = pool(mid, 2); c = rng.choice(freq[:25]); add("group", f"({a}|{b}) {c}")
    for _ in range(3):
        a = rng.choice(freq[:25]); b = pool(mid, 1)[0]; add("optional", f"{a} ~{b}")
    for w in pool(med, 3): add("field", f"@text:{w}")
    add("matchall", "*")
    for x in Q:
        x["df"] = [df.get(t, 0) for t in TOK.findall(x["q"].lower()) if t in df]
    json.dump({"n_docs": n, "queries": Q}, open(qpath, "w"), indent=1)
    print("queries:", len(Q))


def main():
    name = sys.argv[1]
    force = "--force" in sys.argv
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, f"corpus-{name}.jsonl")
    if force or not os.path.exists(path):
        if name == "synthetic-100k": gen_synthetic(100_000, path)
        elif name == "synthetic-1m": gen_synthetic(1_000_000, path)
        elif name == "real": gen_real(path)
        else: sys.exit("unknown corpus")
    qpath = os.path.join(WORK, f"queries-{name}.json")
    if force or not os.path.exists(qpath):
        pick_queries(path, qpath)
    print(path, os.path.getsize(path) // 1000000, "MB")


if __name__ == "__main__":
    main()
