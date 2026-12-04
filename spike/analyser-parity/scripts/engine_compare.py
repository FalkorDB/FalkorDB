"""Spike P3, end to end: does Rust `main` (RediSearch 8.6) find, for every word of a
text sample, exactly the documents our analyser's terms say it should?

For each language file (one document per line) and each index mode, the script loads
the documents into a graph with a full-text index, asks our analyser for the terms of
every document, and then queries the engine once per distinct word. The expected
answer is computed from our terms alone:

    documents holding the word
  + documents holding `+stem` and documents holding the bare stem   (query-side stem)
  + documents holding `<CODE`                                        (phonetic index)

Two facts about the engine as linked shape the expectation (engine_probes.py shows
both): documents are always stemmed in English whatever the index language, and the
query side stems in the index language; and the index has no stop words by default.

usage: python3 engine_compare.py <module> <analyser binary> <corpus directory>
           [documents per language] [port]
"""
import collections
import os
import subprocess
import sys
import tempfile

import redis

from engine import Engine

STEMMED_LANGUAGES = [
    "arabic", "armenian", "basque", "catalan", "danish", "dutch", "english", "finnish",
    "french", "german", "greek", "hindi", "hungarian", "indonesian", "irish", "italian",
    "lithuanian", "nepali", "norwegian", "portuguese", "romanian", "russian", "serbian",
    "spanish", "swedish", "tamil", "turkish", "yiddish",
]

# name, index options, analyser stem flag, analyser phonetic flag
MODES = [
    ("plain", "nostem: true", False, False),
    ("stem", "", True, False),
    ("phonetic", "nostem: true, phonetic: 'dm:en'", False, True),
]

# What the engine does today (see engine_probes.py). P3_INDEX_STEMMER=index-language
# models the engine one would expect instead, to show that the comparison notices.
INDEX_SIDE_STEMMER = os.environ.get("P3_INDEX_STEMMER", "english")


def our_terms(analyser, path, index_stemmer, stem, phonetic):
    """term -> set of documents, and the set of words, from our analyser."""
    output = subprocess.run(
        [analyser, "index", path, index_stemmer, str(int(stem)), str(int(phonetic)), "none"],
        check=True, capture_output=True).stdout.decode("utf-8")
    postings = collections.defaultdict(set)
    words = set()
    terms = 0
    for line in output.split("\n"):
        if not line:
            continue
        document, kind, _position, term = line.split("\t", 3)
        postings[term].add(int(document))
        terms += 1
        if kind == "word":
            words.add(term)
    return postings, words, terms


def expansions(analyser, language, words):
    """word -> (stem in the query language, primary phonetic code)."""
    output = subprocess.run(
        [analyser, "expand", language], input="\n".join(words).encode("utf-8"),
        check=True, capture_output=True).stdout.decode("utf-8")
    result = {}
    for line in output.split("\n"):
        if line:
            word, stem, code = line.split("\t")
            result[word] = (stem, code)
    return result


SEPARATORS = set(" \t,./(){}[]:;~!@#$%^&*-=+|'`\"<>?\\")


def escaped_for_query(word):
    """A word that kept a separator (it was escaped in the text) needs the escape again."""
    return "".join("\\" + character if character in SEPARATORS else character
                   for character in word)


def compare(engine, analyser, path, name, language, limit, totals, examples):
    with open(path, encoding="utf-8") as source:
        documents = [line.rstrip("\n") for line in source if line.strip()][:limit]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as sample:
        sample.write("\n".join(documents) + "\n")
    for mode, field_options, stem, phonetic in MODES:
        graph = f"cmp-{name}-{mode}"
        for start in range(0, len(documents), 100):
            batch = [[start + i, text] for i, text in enumerate(documents[start:start + 100])]
            engine.query(graph, "UNWIND $docs AS d CREATE (:D {id: d[0], t: d[1]})", docs=batch)
        options = ", ".join(part for part in (f"language: '{language}'", field_options) if part)
        engine.query(graph, f"CREATE FULLTEXT INDEX FOR (n:D) ON (n.t) OPTIONS {{{options}}}")
        engine.wait_for_indexes(graph)

        index_stemmer = language if INDEX_SIDE_STEMMER == "index-language" else INDEX_SIDE_STEMMER
        postings, words, term_count = our_terms(analyser, sample.name, index_stemmer, stem, phonetic)
        expanded = expansions(analyser, language, sorted(words))
        row = collections.Counter(documents=len(documents), words=len(words), terms=term_count)
        for word in sorted(words):
            query_stem, code = expanded[word]
            expected = set(postings.get(word, ()))
            expected |= postings.get("+" + query_stem, set())
            expected |= postings.get(query_stem, set())
            if phonetic and code:
                expected |= postings.get("<" + code, set())
            found = engine.search(graph, "D", escaped_for_query(word))
            if isinstance(found, str):
                row["query errors"] += 1
                if len(examples["query errors"]) < 12:
                    examples["query errors"].append(f"{name} {mode} {word!r}: {found[:80]}")
            elif found != sorted(expected):
                row["mismatches"] += 1
                if len(examples[f"{name} {mode}"]) < 4:
                    missing = sorted(expected - set(found))[:5]
                    extra = sorted(set(found) - expected)[:5]
                    examples[f"{name} {mode}"].append(
                        f"{word!r} (stem {query_stem!r}, code {code!r}): engine lacks {missing}, "
                        f"engine also has {extra}")
            else:
                row["agree"] += 1
        print(f"{name}\t{language}\t{mode}\t{row['documents']}\t{row['terms']}\t{row['words']}\t"
              f"{row['agree']}\t{row['mismatches']}\t{row['query errors']}", flush=True)
        totals.update(row)
        engine.client.execute_command("GRAPH.DELETE", graph)
    os.unlink(sample.name)


def main():
    module, analyser, corpus = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    port = int(sys.argv[5]) if len(sys.argv) > 5 else 6498
    engine = Engine(module, port)
    totals = collections.Counter()
    examples = collections.defaultdict(list)
    print("corpus\tindex language\tmode\tdocuments\tterms (ours)\tdistinct words queried\tagree\t"
          "mismatches\tquery errors")
    try:
        for file in sorted(os.listdir(corpus)):
            if not file.endswith(".txt"):
                continue
            name = file[:-4]
            language = name if name in STEMMED_LANGUAGES else "english"
            compare(engine, analyser, os.path.join(corpus, file), name, language, limit,
                    totals, examples)
    finally:
        engine.stop()
    print(f"TOTAL\t\t\t{totals['documents']}\t{totals['terms']}\t{totals['words']}\t"
          f"{totals['agree']}\t{totals['mismatches']}\t{totals['query errors']}")
    print("\n# examples")
    for key, lines in examples.items():
        for line in lines:
            print(f"{key}: {line}")


if __name__ == "__main__":
    main()
