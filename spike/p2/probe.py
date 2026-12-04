"""Spike P2: find RediSearch's TFIDF formula by experiment. A Python model of the hypothesis
(read from deps/RediSearch, see spike-p2-query-path.md) against the reference on small random
corpora. Prints every disagreement.

    python3 spike/p2/probe.py --module <rust main>/libfalkordb.dylib
"""

import argparse
import math
import random
import sys

import ref

LETTERS = "bcdfghjklm"
FIRST_EXPANSION = True


def word(index):
    """Letters only; the most significant digit first, so words share prefixes."""
    text = ""
    for _ in range(3):
        text = LETTERS[index % 10] + text
        index //= 10
    return text + "k"


def to_string(query):
    kind = query[0]
    if kind == "term":
        return query[1]
    if kind == "prefix":
        return query[1] + "*"
    if kind == "phrase":
        return '"' + " ".join(query[1]) + '"'
    if kind == "and":
        return "(" + " ".join(to_string(child) for child in query[1]) + ")"
    if kind == "or":
        return "(" + "|".join(to_string(child) for child in query[1]) + ")"
    if kind == "not":
        return "-" + to_string(query[1])
    if kind == "opt":
        return "~" + to_string(query[1])
    raise ValueError(kind)


class Model:
    def __init__(self, documents, weights, order=None):
        order = order or list(range(len(weights)))
        self.weights = weights
        self.docs = []
        self.df = {}
        for document in documents:
            position = 0
            frequency, positions = {}, {}
            for text, weight in ((document[i], weights[i]) for i in order):
                for token in text.lower().split():
                    position += 1
                    frequency[token] = frequency.get(token, 0) + max(1, int(weight))
                    positions.setdefault(token, []).append(position)
            self.docs.append((frequency, positions, max(frequency.values(), default=0)))
            for token in frequency:
                self.df[token] = self.df.get(token, 0) + 1
        self.total = len(documents) + 1

    def idf(self, term):
        return float(math.floor(math.log2(1.0 + self.total / self.df[term])))

    def estimate(self, query):
        kind = query[0]
        if kind == "term":
            return self.df.get(query[1], 0)
        if kind == "prefix":
            return sum(count for term, count in self.df.items() if term.startswith(query[1]))
        if kind in ("and", "phrase"):
            children = query[1] if kind == "and" else [("term", t) for t in query[1]]
            return min(self.estimate(child) for child in children)
        if kind == "or":
            return sum(self.estimate(child) for child in query[1])
        return len(self.docs)

    # A result is (value, positions or None, children or None).
    def evaluate(self, query, doc):
        frequency, positions, _ = self.docs[doc]
        kind = query[0]
        if kind == "term":
            term = query[1]
            if term not in frequency:
                return None
            return (frequency[term] * self.idf(term), positions[term], None)
        if kind == "prefix":
            children = [self.evaluate(("term", term), doc)
                        for term in sorted(frequency) if term.startswith(query[1])]
            if not children:
                return None
            # RediSearch evaluates a prefix as a "quick exit" union: the result carries one
            # expanded term only, the first of its children that holds the document.
            return self.aggregate(children[:1]) if FIRST_EXPANSION else self.aggregate(children)
        if kind == "phrase":
            children = [self.evaluate(("term", term), doc) for term in query[1]]
            if any(child is None for child in children):
                return None
            starts = set(children[0][1])
            for offset, child in enumerate(children[1:], 1):
                starts &= {p - offset for p in child[1]}
            return self.aggregate(children) if starts else None
        if kind == "and":
            ordered = sorted(query[1], key=self.estimate)
            children = [self.evaluate(child, doc) for child in ordered]
            if any(child is None for child in children):
                return None
            return self.aggregate(children)
        if kind == "or":
            children = [self.evaluate(child, doc) for child in query[1]]
            children = [child for child in children if child is not None]
            return self.aggregate(children) if children else None
        if kind == "not":
            return None if self.evaluate(query[1], doc) is not None else (0.0, None, None)
        if kind == "opt":
            return self.evaluate(query[1], doc) or (0.0, None, None)
        raise ValueError(kind)

    @staticmethod
    def aggregate(children):
        merged = sorted(set(p for child in children if child[1] for p in child[1]))
        return (sum(child[0] for child in children), merged or None, children)

    @staticmethod
    def slop(result):
        children = result[2]
        if children is None or len(children) <= 1:
            return 1
        with_offsets = [child[1] for child in children if child[1]]
        distance = 0
        for first, second in zip(with_offsets, with_offsets[1:]):
            best = min(abs(a - b) for a in first for b in second)
            distance += best * best
        return int(math.sqrt(distance)) if distance else len(children) - 1

    def search(self, query):
        hits = []
        for doc, (_, _, max_frequency) in enumerate(self.docs):
            result = self.evaluate(query, doc)
            if result is not None:
                hits.append((doc, result[0] / max_frequency / self.slop(result)))
        return hits


def corpus(rng, documents, vocabulary, fields):
    weights = [1.0 / (rank + 1) for rank in range(vocabulary)]
    out = []
    for _ in range(documents):
        out.append(tuple(
            " ".join(word(rng.choices(range(vocabulary), weights)[0]) for _ in range(rng.randint(2, 9)))
            for _ in range(fields)))
    return out


def shapes(rng, vocabulary):
    pick = lambda: word(rng.choices(range(vocabulary), [1.0 / (r + 1) for r in range(vocabulary)])[0])
    term = lambda: ("term", pick())

    def distinct(count):
        words = []
        while len(words) < count:
            candidate = pick()
            if candidate not in words:
                words.append(candidate)
        return words
    return {
        "term": lambda: term(),
        "and2": lambda: ("and", [term(), term()]),
        "and3": lambda: ("and", [term(), term(), term()]),
        "or2": lambda: ("or", [term(), term()]),
        "or3": lambda: ("or", [term(), term(), term()]),
        "phrase2": lambda: ("phrase", distinct(2)),
        "phrase3": lambda: ("phrase", distinct(3)),
        "phrase5": lambda: ("phrase", distinct(5)),
        "phrase-repeat": lambda: ("phrase", (lambda w: [w[0], w[0], w[1]])(distinct(2))),
        "and-not": lambda: ("and", [term(), ("not", term())]),
        "and-not-not": lambda: ("and", [term(), ("not", term()), ("not", term())]),
        "and-opt": lambda: ("and", [term(), ("opt", term())]),
        "prefix1": lambda: ("prefix", pick()[:rng.choice((2, 2, 3))]),
        "and-of-or": lambda: ("and", [("or", [term(), term()]), ("or", [term(), term()])]),
        "or-of-and": lambda: ("or", [("and", [term(), term()]), ("and", [term(), term()])]),
        "and-prefix": lambda: ("and", [term(), ("prefix", pick()[:2])]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--port", type=int, default=6481)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--verbose", type=int, default=3)
    args = parser.parse_args()
    process, client = ref.start(args.module, args.port)
    try:
        for fields, field_weights in ((1, [1.0]), (2, [1.0, 3.0]), (3, [2.5, 1.0, 0.5])):
            tally = {}
            for seed in range(args.seeds):
                rng = random.Random(seed * 100 + fields)
                documents = ref.with_sentinel(corpus(rng, 300, 40, fields), fields)
                graph = f"probe-{fields}-{seed}"
                ref.build(client, graph, documents, [f"f{i}" for i in range(fields)], field_weights)
                order = ref.field_order(client, graph, fields)
                model = Model(documents, field_weights, order)
                for name, make in shapes(rng, 40).items():
                    for _ in range(args.queries):
                        query = make()
                        text = to_string(query)
                        got = dict(ref.search(client, graph, text))
                        want = dict(model.search(query))
                        entry = tally.setdefault(name, [0, 0, 0, 0])
                        entry[0] += 1
                        if set(got) != set(want):
                            entry[1] += 1
                            if entry[1] <= args.verbose:
                                print(f"  HITS {name} {text}: ref {len(got)} model {len(want)} "
                                      f"only-ref {sorted(set(got) - set(want))[:5]} "
                                      f"only-model {sorted(set(want) - set(got))[:5]}")
                            continue
                        bad = [d for d in got if abs(got[d] - want[d]) > 1e-9]
                        entry[3] += len(got)
                        if bad:
                            entry[2] += 1
                            if entry[2] <= args.verbose:
                                d = bad[0]
                                print(f"  SCORE {name} {text}: {len(bad)}/{len(got)} docs differ; "
                                      f"doc {d} ref {got[d]:.4f} model {want[d]:.4f} text {documents[d]}")
                client.execute_command("GRAPH.DELETE", graph)
            print(f"fields={fields} weights={field_weights}")
            for name, (count, hit_bad, score_bad, docs) in tally.items():
                print(f"  {name:14} queries {count:4}  hit-set differs {hit_bad:3}  scores differ {score_bad:3}  (docs compared {docs})")
    finally:
        process.terminate()


if __name__ == "__main__":
    sys.exit(main())
