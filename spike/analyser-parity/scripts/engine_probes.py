"""Spike P3: single facts about what Rust `main` hands to RediSearch and what comes
back, each as a tiny index and a few queries.

usage: python3 engine_probes.py <module> [port]
"""
import sys

from engine import Engine


def probe(engine, name, options, documents, queries, field_options=""):
    graph = f"probe-{name}"
    index = f"CREATE FULLTEXT INDEX FOR (n:D) ON (n.t) {options}".strip()
    try:
        engine.query(graph, "UNWIND $docs AS d CREATE (:D {id: d[0], t: d[1]})",
                     docs=[[i, text] for i, text in enumerate(documents)])
        engine.query(graph, index)
        engine.wait_for_indexes(graph)
    except Exception as error:  # the probe reports, it does not judge
        print(f"## {name}\n  {index}\n  setup error: {error}")
        return
    print(f"## {name}\n  {index}")
    for i, text in enumerate(documents):
        shown = text if len(text) < 70 else text[:30] + f"... ({len(text.encode())} bytes)"
        print(f"  doc {i}: {shown!r}")
    for text in queries:
        shown = text if len(text) < 70 else text[:30] + f"... ({len(text.encode())} bytes)"
        print(f"    query {shown!r:40} -> {engine.search(graph, 'D', text)}")
    engine.client.execute_command("GRAPH.DELETE", graph)


def main():
    module = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 6497
    engine = Engine(module, port)
    try:
        probe(engine, "default-stopwords", "",
              ["the cat", "cat", "is it"],
              ["the", "cat", "is", "the cat", "it"])
        probe(engine, "own-stopwords", "OPTIONS {stopwords: ['cat', 'ÉTÉ']}",
              ["the cat", "cat", "the été"],
              ["the", "cat", "été", "ÉTÉ"])
        probe(engine, "stemming-default-language", "",
              ["running", "runs", "run", "mangeons", "mangeait"],
              ["run", "running", "runs", "mangeons", "mangeait", "manger", "mang", "mangeon"])
        probe(engine, "stemming-french", "OPTIONS {language: 'french'}",
              ["running", "runs", "run", "mangeons", "mangeait", "chevaux"],
              ["run", "running", "runs", "mangeons", "mangeait", "manger", "mang", "mangeon",
               "cheval", "chevaux"])
        probe(engine, "stemming-german", "OPTIONS {language: 'german'}",
              ["häuser", "haus", "laufen", "gelaufen", "running"],
              ["haus", "häuser", "hauses", "laufen", "lauf", "run", "runs"])
        probe(engine, "language-name-case", "OPTIONS {language: 'French'}", ["chevaux"], ["cheval"])
        probe(engine, "language-armenian", "OPTIONS {language: 'armenian'}", ["x"], ["x"])
        probe(engine, "language-hindi", "OPTIONS {language: 'hindi'}", ["x"], ["x"])
        probe(engine, "language-chinese", "OPTIONS {language: 'chinese'}", ["x"], ["x"])
        probe(engine, "language-unknown", "OPTIONS {language: 'klingon'}", ["x"], ["x"])
        probe(engine, "nostem", "OPTIONS {nostem: true}",
              ["running", "run"], ["run", "running", "runs"])
        probe(engine, "phonetic", "OPTIONS {phonetic: 'dm:en'}",
              ["smith", "schmidt", "gómez", "gomez", "ab", "smith ab", "005a"],
              ["smith", "smyth", "schmidt", "gomes", "gómes", "ab", "005a", "a"])
        probe(engine, "four-byte-characters", "",
              ["😀", "a😀b", "𐐀", "grin 😀 face"],
              ["😀", "a😀b", "𐐀", "𐐨", "grin", "face"])
        long = {n: "q" * n for n in (100, 127, 128, 129, 200, 255, 256, 1000, 5000, 70000)}
        probe(engine, "long-terms", "", list(long.values()), list(long.values()))
        probe(engine, "line-feed-inside-token", "",
              ["foo\nbar", "foo bar", "foo\tbar", "foo\rbar", "foo_bar"],
              ["foo", "bar", "foobar", "foo_bar"])
        probe(engine, "lowercasing", "",
              ["İstanbul", "STRASSE", "Straße", "ΣΟΦΟΣ", "ǅ"],
              ["istanbul", "İstanbul", "i̇stanbul", "strasse", "straße", "σοφοσ", "σοφος", "ǆ"])
        probe(engine, "escapes-in-text", "",
              ["foo\\-bar", "a\\ b", "back\\\\slash"],
              ["foo", "bar", "foo\\-bar", "a\\ b", "backslash"])
        probe(engine, "embedded-nul", "", ["before\x00after", "after"], ["before", "after", "beforeafter"])
        probe(engine, "empty-and-separators-only", "", ["", "...", " "], ["x"])
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
