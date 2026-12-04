"""Spike P2: the reference side. A private redis-server with Rust `main`'s module, graphs built
data first and index second (P0), queried through db.idx.fulltext.queryNodes only."""

import os
import subprocess
import tempfile
import time

import redis


def start(module, port):
    directory = tempfile.mkdtemp(prefix="p2-")
    exe = os.environ.get("REDIS_SERVER", "redis-server")
    process = subprocess.Popen(
        [exe, "--port", str(port), "--loadmodule", os.path.abspath(module),
         "--save", "", "--dir", directory, "--logfile", os.path.join(directory, "redis.log")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = redis.Redis(port=port, decode_responses=True)
    for _ in range(100):
        try:
            client.ping()
            return process, client
        except redis.exceptions.ConnectionError:
            time.sleep(0.1)
    raise SystemExit(f"server did not start, see {directory}/redis.log")


def rows(client, graph, query):
    result = client.execute_command("GRAPH.QUERY", graph, query)
    return result[1] if len(result) == 3 else []


def wait_index(client, graph):
    for _ in range(2400):
        status = rows(client, graph, "CALL db.indexes() YIELD status RETURN status")
        if status and all(row[0] == "OPERATIONAL" for row in status):
            return
        time.sleep(0.05)
    raise SystemExit("index never became operational")


def quote(text):
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def build(client, graph, documents, fields, weights=None, batch=2000):
    """documents: list of tuples of field texts; node id = list position.

    One field: data, then the index. Several fields: every `CREATE FULLTEXT INDEX` on the empty
    graph, wait for OPERATIONAL, then the data. Adding a second field to an index that already
    holds documents re-adds every document, which doubles df (P0, fact 2).
    """
    weights = weights or [1.0] * len(fields)

    def create_indexes():
        for field, weight in zip(fields, weights):
            rows(client, graph,
                 f"CREATE FULLTEXT INDEX FOR (n:D) ON (n.{field}) OPTIONS {{nostem: true, weight: {weight}}}")
            wait_index(client, graph)

    if len(fields) > 1:
        create_indexes()
    for begin in range(0, len(documents), batch):
        chunk = documents[begin:begin + batch]
        literal = ",".join(
            "[" + ",".join([str(begin + offset)] + [quote(text) for text in document]) + "]"
            for offset, document in enumerate(chunk))
        sets = ", ".join(f"{field}: r[{index + 1}]" for index, field in enumerate(fields))
        rows(client, graph, f"UNWIND [{literal}] AS r CREATE (:D {{id: r[0], {sets}}})")
    if len(fields) == 1:
        create_indexes()
    wait_index(client, graph)


def build_rows(client, graph, documents, fields, batch=2000):
    """Create nodes for `(id, field texts)` pairs, in the order given. No index statement."""
    for begin in range(0, len(documents), batch):
        chunk = documents[begin:begin + batch]
        literal = ",".join(
            "[" + ",".join([str(doc)] + [quote(text) for text in texts]) + "]" for doc, texts in chunk)
        sets = ", ".join(f"{field}: r[{index + 1}]" for index, field in enumerate(fields))
        rows(client, graph, f"UNWIND [{literal}] AS r CREATE (:D {{id: r[0], {sets}}})")


def search(client, graph, query_string):
    """[(node id, score)] in the order RediSearch yields them (its internal doc id order)."""
    result = rows(client, graph,
                  f"CALL db.idx.fulltext.queryNodes('D', {quote(query_string)}) YIELD node, score "
                  "RETURN node.id, score")
    return [(int(row[0]), float(row[1])) for row in result]


SENTINEL = "zzsentinel{}k"


def with_sentinel(documents, field_count):
    """One more document holding a unique word per field, to read the field order back."""
    return documents + [tuple(SENTINEL.format("bcdfghjklm"[i]) for i in range(field_count))]


def field_order(client, graph, field_count):
    """The order in which this index concatenates fields into one position space.

    Rust `main` adds a document's fields in the iteration order of a `HashMap`
    (`Index::fields`, graph/src/index/mod.rs), which changes from one server run to the next.
    Read it back from which sentinel words are adjacent.
    """
    if field_count == 1:
        return [0]
    words = [SENTINEL.format("bcdfghjklm"[i]) for i in range(field_count)]
    follows = {}
    for a in range(field_count):
        for b in range(field_count):
            if a != b and search(client, graph, f'"{words[a]} {words[b]}"'):
                follows[a] = b
    first = (set(range(field_count)) - set(follows.values())).pop()
    order = [first]
    while order[-1] in follows:
        order.append(follows[order[-1]])
    assert len(order) == field_count, (order, follows)
    return order
