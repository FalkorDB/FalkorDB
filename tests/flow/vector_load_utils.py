"""What a vector index must be after its graph is loaded, whichever way: what the tests of the RDB
(test_rdb_load.py) and of replication (test_replication_states.py) share."""

import asyncio
import os
import time

from redis import ResponseError

from index_utils import create_edge_vector_index, create_node_vector_index, wait_for_indices_to_sync
from long_read_utils import PingProbe

NATIVE = "vector-index" in os.getenv("FALKORDB_FEATURES", "")


def knn(graph, label, k, vector):
    """How many entities a KNN query on the index of `label` finds, or None if it says that the
    index is under construction. Labels that start with an R are relationship types."""
    entity = "Relationships" if label.startswith("R") else "Nodes"
    try:
        return len(graph.ro_query(f"CALL db.idx.vector.query{entity}($label, 'v', $k, vecf32($vector))",
                                  {"label": label, "k": k, "vector": vector}).result_set)
    except ResponseError as e:
        assert str(e) == f"The vector index on '{label}' is under construction"
        return None


# ---- the options ----

LARGEST = 2 ** 63 - 1  # Cypher's largest integer
METRICS = ("euclidean", "ip", "cosine")  # each at the number the RDB and the effects write for it

# The options of a vector index: dimension, metric, M, efConstruction and efRuntime. Each is 0, left out
# (None), ordinary and the largest accepted, in each metric.
OPTIONS = [
    (4, "euclidean", None, None, None),
    (4, "cosine", 8, 64, 32),
    (4, "ip", 0, 0, 0),
    (0, "cosine", 0, 0, 0),
    (4, "euclidean", 32767, LARGEST, LARGEST),
    (0, "ip", LARGEST, LARGEST, LARGEST),
    (LARGEST, "cosine", None, None, None),
]
OPTION_VECTORS = "CREATE " + ", ".join(
    f"(:N{i} {{v: vecf32([1, 0, 0, {i}])}})-[:R{i} {{v: vecf32([0, 1, 0, {i}])}}]->(:N{i} {{v: vecf32([0, 0, 1, {i}])}})"
    for i in range(len(OPTIONS)))


def with_defaults(options):
    dimension, metric, *rest = options
    return (dimension, metric, *(default if given is None else given for given, default in zip(rest, (16, 200, 10))))


def option_indexes():
    """An index on nodes and one on relationships for each of `OPTIONS`: label, pattern, options."""
    for i, options in enumerate(OPTIONS):
        yield f"N{i}", f"(e:N{i})", options
        yield f"R{i}", f"()-[e:R{i}]->()", options


def create_option_index(graph, pattern, options):
    dimension, metric, *rest = options
    given = "".join(f", {name}:{value}" for name, value in zip(("M", "efConstruction", "efRuntime"), rest)
                    if value is not None)
    graph.query(f"CREATE VECTOR INDEX FOR {pattern} ON (e.v) "
                f"OPTIONS {{dimension:{dimension}, similarityFunction:'{metric}'{given}}}")


def create_option_indexes(graph):
    graph.query(OPTION_VECTORS)
    for _, pattern, options in option_indexes():
        create_option_index(graph, pattern, options)


def reported_options(graph):
    rows = graph.ro_query("CALL db.indexes() YIELD label, options, entitytype "
                          "RETURN label, options, entitytype").result_set
    return {label: (entity, *(options["v"][name] for name in (
        "dimension", "similarityFunction", "M", "efConstruction", "efRuntime"))) for label, options, entity in rows}


def check_option_indexes(graph):
    """`graph` (`create_option_indexes`) reports the options its indexes were created with, and each index
    of dimension 4 finds its label's vectors."""
    assert reported_options(graph) == {
        label: ("NODE" if label.startswith("N") else "RELATIONSHIP", *with_defaults(options))
        for label, _, options in option_indexes()}
    wait_for_indices_to_sync(graph, timeout=60)
    for label, _, options in option_indexes():
        if options[0] == 4:
            assert knn(graph, label, 10, [0.0, 1.0, 1.0, 1.0]) == (2 if label.startswith("N") else 1), (label, options)


# ---- the build ----

def create_vectors_to_load(graph, vectors=200, **options):
    """`vectors` nodes and relationships with a vector, an index on each, and one on a label without
    nodes, all built."""
    graph.query("UNWIND range(1, $n) AS i "
                "CREATE (:V {v: vecf32([i, rand()])})-[:R {v: vecf32([i, rand()])}]->(:W)", {"n": vectors})
    create_node_vector_index(graph, "V", "v", dim=2, **options)
    create_edge_vector_index(graph, "R", "v", dim=2, **options)
    create_node_vector_index(graph, "Empty", "v", dim=2)
    wait_for_indices_to_sync(graph, timeout=120)


def slow_index_builds(conn, slow=True):
    """Each batch of a build reads 10 entities and takes 100 ms, so 200 take 2 s at least."""
    conn.execute_command("GRAPH.DEBUG", "INDEX_BUILD", *((10, 100) if slow else (0, 0)))


def start_aof(conn):
    """Turns the AOF on: its first part is an RDB of what the server holds, and each write from now
    on is one command after it."""
    conn.config_set("appendonly", "no")
    conn.config_set("appendonly", "yes")
    deadline = time.monotonic() + 30
    while ((p := conn.info("persistence")).get("aof_rewrite_in_progress", 0)
           or p.get("aof_rewrite_scheduled", 0)):
        assert time.monotonic() < deadline, "AOF rewrite did not finish"
        time.sleep(0.1)


def check_builds_beside_the_server(graph, host, port, nodes=200, relationships=200, meanwhile=None):
    """Call as soon as `graph` (`create_vectors_to_load`) is loaded. Its indexes build beside the
    server: PINGs go on, and a KNN query is refused until its index is built and then finds every
    vector. The index of the label without nodes answers at once.

    `meanwhile` runs once the first queries were refused, and returns how many nodes it added to V."""
    k = 1000
    asked = [100.0, 1.0]

    def status(label):
        return graph.ro_query("CALL db.indexes() YIELD label, status WHERE label = $label RETURN status",
                              {"label": label}).result_set[0][0]

    async def run():
        call = asyncio.to_thread
        started = time.monotonic()
        first = {label: await call(knn, graph, label, k, asked) for label in ("V", "R", "Empty")}
        assert first == {"V": None, "R": None, "Empty": 0}
        probe = PingProbe(port, host=host)
        await probe.start()
        added = await call(meanwhile) if meanwhile else 0
        building = {"V": nodes + added, "R": relationships}
        while building:
            assert time.monotonic() - started < 120, building
            for label in list(building):
                before = await call(status, label)
                found = await call(knn, graph, label, k, asked)
                if found is None:
                    assert "UNDER CONSTRUCTION" in before
                else:
                    assert await call(status, label) == "OPERATIONAL"
                    expected = min(k, building.pop(label))
                    assert found == expected, f"{label}: {found} of {expected}"
            await asyncio.sleep(0.01)
        return time.monotonic() - started, await probe.stop(), sorted(probe.latencies)

    build_sec, worst, pings = asyncio.run(run())
    # a build on the main thread would keep a PING waiting to its end, and one that held the global
    # lock while a batch reads would keep most of them waiting for a batch
    assert len(pings) > 10 and worst < build_sec / 2, f"worst PING {worst:.3f}s during a {build_sec:.1f}s build"
    assert pings[len(pings) // 2] < 0.03, f"median PING {pings[len(pings) // 2]:.3f}s"
