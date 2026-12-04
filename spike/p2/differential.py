"""Spike P2, test (b): the native query path against RediSearch through Rust `main`.

For each case: the native side (an ignored Rust test, `ftspike_differential_emit`) builds an
index with churn (segments, a head, deletes), runs named query shapes on it, and writes the
live documents, the queries as RediSearch strings and its hits. This script loads the same live
documents into a fresh reference graph, never updated, runs the strings through
`db.idx.fulltext.queryNodes`, and compares hit sets, scores and order.

    python3 spike/p2/differential.py --module <rust main>/libfalkordb.dylib

Ties: two scores are the same when they differ by less than 1e-9 (relative; the reference's
scores arrive as decimal text). Both sides are then ordered by score, highest first, and by
node id, lowest first, among equal scores. "Order agrees" means the two id sequences are equal.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import ref

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_binary():
    """The graph crate's release test executable (built once)."""
    out = subprocess.run(
        ["cargo", "test", "--release", "-p", "graph", "--lib", "--no-run", "--message-format=json"],
        cwd=REPO, capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if message.get("executable") and message.get("target", {}).get("name") == "graph":
            return message["executable"]
    raise SystemExit("no test executable")


def emit(binary, path, **settings):
    env = dict(os.environ, FTD_OUT=path, **{f"FTD_{k.upper()}": str(v) for k, v in settings.items()})
    done = subprocess.run([binary, "ftspike_differential_emit", "--ignored", "--nocapture"],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(done.stdout + done.stderr)
    with open(path) as handle:
        return json.load(handle)


def close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def ordered(hits):
    """Ids, best first; ties (scores equal to 9 significant digits) by id."""
    return [doc for doc, _ in sorted(hits, key=lambda hit: (-float(f"{hit[1]:.9g}"), hit[0]))]


def compare(reference, native):
    """(hit sets equal, scores equal, full order equal, top 10 equal)"""
    reference_scores, native_scores = dict(reference), dict(native)
    if set(reference_scores) != set(native_scores):
        return False, False, False, False
    scores = all(close(reference_scores[d], native_scores[d]) for d in reference_scores)
    reference_order, native_order = ordered(reference), ordered(native)
    return True, scores, reference_order == native_order, reference_order[:10] == native_order[:10]


def run_case(client, binary, name, weights, documents, vocabulary, seed, queries, seal,
             longest_field=8, emit_limit=None, time_reference=False, natural_batch=None):
    graph = f"p2-{name}-{seed}"
    fields = [f"f{i}" for i in range(len(weights))]

    def create_indexes():
        for field, weight in zip(fields, weights):
            ref.rows(client, graph,
                     f"CREATE FULLTEXT INDEX FOR (n:D) ON (n.{field}) OPTIONS {{nostem: true, weight: {weight}}}")
            ref.wait_index(client, graph)

    path = os.path.join(tempfile.gettempdir(), f"{graph}.json")
    settings = dict(seed=seed, documents=documents, vocabulary=vocabulary, queries=queries,
                    seal=seal, weights=",".join(map(str, weights)), longest_field=longest_field)
    if emit_limit:
        settings["emit"] = emit_limit
    started = time.time()
    if natural_batch:
        # What an application sees: documents arrive over many write queries, so the reference
        # lays the fields out differently from one batch to the next. The native index uses
        # the declared order throughout.
        create_indexes()
        order = list(range(len(weights)))
        case = emit(binary, path, order=",".join(map(str, order)), **settings)
        ref.build_rows(client, graph, case["documents"], fields, batch=natural_batch)
        ref.wait_index(client, graph)
    elif len(weights) > 1:
        # Index first, on the empty graph: adding a field to a populated index re-adds every
        # document and doubles df. Then every document in ONE write query: Rust `main` lays the
        # fields out in a new random order for each write query (see the findings note), and
        # the comparison needs one order for the whole corpus. Read it back from the sentinel.
        create_indexes()
        corpus = emit(binary, path, order=",".join(map(str, range(len(weights)))), **settings)
        ref.build_rows(client, graph, corpus["documents"], fields, batch=len(corpus["documents"]))
        ref.wait_index(client, graph)
        order = ref.field_order(client, graph, len(weights))
        case = emit(binary, path, order=",".join(map(str, order)), **settings)
        assert case["documents"] == corpus["documents"]
    else:
        order = [0]
        case = emit(binary, path, order="0", **settings)
        ref.build_rows(client, graph, case["documents"], fields)
        create_indexes()  # data first, index second
        ref.wait_index(client, graph)
    os.remove(path)
    load_seconds = time.time() - started
    count = ref.rows(client, graph, "MATCH (n:D) RETURN count(n)")[0][0]
    assert int(count) == case["live"], (count, case["live"])

    tally, examples, timings = {}, {}, {}
    # For the two artefacts of the reference that depend on its iterators running dry: the last
    # document of each term, and the terms themselves.
    last_document = {}
    for doc, texts in case["documents"]:
        for text in texts:
            for token in text.split():
                last_document[token] = max(last_document.get(token, 0), doc)
    artefact = {}
    for query in case["queries"]:
        shape, text = query["shape"], query["query"]
        if time_reference:
            # One timed run each, as the engine reports it, of the top-10 query a user would write.
            result = client.execute_command(
                "GRAPH.QUERY", graph,
                f"CALL db.idx.fulltext.queryNodes('D', {ref.quote(text)}) YIELD node, score "
                "RETURN node.id, score ORDER BY score DESC, node.id LIMIT 10")
            internal = [s for s in result[-1] if "internal execution time" in s][0]
            reference_ms = float(internal.split(":")[1].split()[0])
            top = [(int(row[0]), float(row[1])) for row in result[1]]
            timings.setdefault(shape, []).append(
                (reference_ms, query["top_nanoseconds"] / 1e6, query["all_nanoseconds"] / 1e6, query["count"]))
            native_top = [tuple(hit) for hit in query["hits"][:10]]
            same_top = ([d for d, _ in top] == [d for d, _ in native_top]
                        and all(close(a[1], b[1]) for a, b in zip(top, native_top)))
            entry = tally.setdefault((shape, "top10 of ORDER BY score"), [0, 0, 0, 0, 0])
            entry[0] += 1
            entry[4] += same_top
            continue
        reference = ref.search(client, graph, text)
        variants = [("first expansion" if "hits_all_expansions" in query else "", query["hits"])]
        if "hits_all_expansions" in query:
            variants.append(("all expansions", query["hits_all_expansions"]))
        for variant, native in variants:
            native = [tuple(hit) for hit in native]
            result = compare(reference, native)
            entry = tally.setdefault((shape, variant), [0, 0, 0, 0, 0])
            entry[0] += 1
            for index, ok in enumerate(result):
                entry[index + 1] += ok
            if result[0] and not result[1] and shape in ("or5", "prefix") and variant != "all expansions":
                # Where do the documents that score differently sit? The reference's union keeps
                # its children in an array and, when one runs dry, moves the last into its slot.
                # Until the first child runs dry the array is in query (or term) order.
                if shape == "or5":
                    terms = text.strip("()").split("|")
                else:
                    terms = [term for term in last_document if term.startswith(text[:-1])]
                first_dry = min(last_document[term] for term in terms if term in last_document)
                reference_scores, native_scores = dict(reference), dict(native)
                differing = [d for d in reference_scores if not close(reference_scores[d], native_scores[d])]
                kind = shape if shape == "or5" else (
                    "prefix, up to 20 expansions" if len(terms) <= 20 else "prefix, more than 20 expansions")
                held = artefact.setdefault(kind, [0, 0, 0, 0])
                held[0] += 1
                held[1] += len(differing)
                held[2] += sum(1 for d in differing if d > first_dry)
                held[3] += len(reference)
            if not all(result):
                kept = examples.setdefault((shape, variant), [])
                if len(kept) < 3:
                    reference_scores, native_scores = dict(reference), dict(native)
                    differing = [d for d in reference_scores
                                 if d in native_scores and not close(reference_scores[d], native_scores[d])]
                    kept.append({
                        "graph": graph, "query": text, "weights": weights, "order": order,
                        "reference_hits": len(reference), "native_hits": len(native),
                        "only_reference": sorted(set(reference_scores) - set(native_scores))[:5],
                        "only_native": sorted(set(native_scores) - set(reference_scores))[:5],
                        "scores_differ_on": len(differing),
                        "sample": [(d, reference_scores[d], native_scores[d]) for d in differing[:3]],
                    })
    client.execute_command("GRAPH.DELETE", graph)
    info = {k: v for k, v in case.items() if k not in ("documents", "queries")}
    info["load_seconds"] = round(load_seconds, 2)
    info["artefact"] = artefact
    return info, tally, examples, timings


CASES = [
    # name, weights, documents, vocabulary, seal tokens, longest field
    ("one-field", [1.0], 3000, 300, 4000, 8),
    ("one-field-wide-vocabulary", [1.0], 6000, 3000, 8000, 10),
    ("two-fields", [1.0, 3.0], 3000, 300, 4000, 8),
    ("three-fields", [2.5, 1.0, 0.5], 3000, 300, 4000, 6),
    ("three-fields-equal", [1.0, 1.0, 1.0], 3000, 120, 4000, 6),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--port", type=int, default=6483)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--queries", type=int, default=30, help="per shape, per seed, per case")
    parser.add_argument("--measure", action="store_true",
                        help="one larger corpus, timings instead of the full comparison")
    parser.add_argument("--documents", type=int, default=200000)
    parser.add_argument("--natural", type=int, default=0,
                        help="load the multi-field references in write queries of this many "
                             "documents and keep the declared field order on the native side")
    parser.add_argument("--out", default=os.path.join(REPO, "spike", "p2", "results"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    binary = test_binary()
    process, client = ref.start(args.module, args.port)
    try:
        if args.measure:
            info, tally, _, timings = run_case(
                client, binary, "measure", [1.0], args.documents, 20000, 1, args.queries,
                524288, longest_field=40, emit_limit=10, time_reference=True)
            print(json.dumps(info))
            print(f"{'shape':18} {'n':>3} {'hits p50':>9} | reference internal ms p50 / max | "
                  "native top-10 ms p50 / max | native all hits ms p50 / max | top-10 same")
            report = {"info": info, "shapes": {}}
            for shape, rows in timings.items():
                column = lambda i: [row[i] for row in rows]
                same = tally[(shape, "top10 of ORDER BY score")]
                report["shapes"][shape] = {
                    "queries": len(rows), "hits_p50": statistics.median(column(3)),
                    "reference_ms_p50": statistics.median(column(0)), "reference_ms_max": max(column(0)),
                    "native_top10_ms_p50": statistics.median(column(1)), "native_top10_ms_max": max(column(1)),
                    "native_all_ms_p50": statistics.median(column(2)), "native_all_ms_max": max(column(2)),
                    "top10_same": same[4],
                }
                r = report["shapes"][shape]
                print(f"{shape:18} {len(rows):3} {r['hits_p50']:9.0f} | {r['reference_ms_p50']:9.3f} / {r['reference_ms_max']:9.3f} | "
                      f"{r['native_top10_ms_p50']:9.3f} / {r['native_top10_ms_max']:9.3f} | "
                      f"{r['native_all_ms_p50']:9.3f} / {r['native_all_ms_max']:9.3f} | {same[4]}/{same[0]}")
            with open(os.path.join(args.out, "measure.json"), "w") as handle:
                json.dump(report, handle, indent=1)
            return
        total, all_examples, infos = {}, {}, []
        cases = [case for case in CASES if len(case[1]) > 1] if args.natural else CASES
        for name, weights, documents, vocabulary, seal, longest in cases:
            case_total = {}
            for seed in range(1, args.seeds + 1):
                info, tally, examples, _ = run_case(
                    client, binary, name, weights, documents, vocabulary, seed, args.queries, seal, longest,
                    natural_batch=args.natural or None)
                info["case"] = name
                infos.append(info)
                for key, entry in tally.items():
                    for bucket in (total, case_total):
                        held = bucket.setdefault(key, [0, 0, 0, 0, 0])
                        for index, value in enumerate(entry):
                            held[index] += value
                for key, kept in examples.items():
                    all_examples.setdefault(f"{name} | {key[0]} | {key[1]}", []).extend(kept)
            print(f"\n## {name}: weights {weights}, {documents} documents, vocabulary {vocabulary}, {args.seeds} seeds")
            print_table(case_total)
        print("\n## all cases")
        print_table(total)
        print("\n## where the documents that score differently sit")
        print("kind | queries with a score difference | documents differing | of those, after the "
              "first term's last document | hits of those queries")
        summed = {}
        for info in infos:
            for kind, values in info.pop("artefact").items():
                held = summed.setdefault(kind, [0, 0, 0, 0])
                for index, value in enumerate(values):
                    held[index] += value
        for kind, values in summed.items():
            print(kind, "|", " | ".join(map(str, values)))
        for info in infos:
            print(json.dumps(info))
        name = "differential-natural.json" if args.natural else "differential.json"
        with open(os.path.join(args.out, name), "w") as handle:
            json.dump({"cases": infos, "artefact": summed,
                       "total": {f"{k[0]} | {k[1]}": v for k, v in total.items()},
                       "examples": all_examples}, handle, indent=1)
    finally:
        process.terminate()


def print_table(tally):
    print(f"{'shape':18} {'prefix scoring':16} {'queries':>7} {'hit set':>8} {'scores':>7} {'order':>6} {'top 10':>7}")
    for (shape, variant), (count, hits, scores, order, top) in tally.items():
        print(f"{shape:18} {variant:16} {count:7} {hits:8} {scores:7} {order:6} {top:7}")


if __name__ == "__main__":
    sys.exit(main())
