"""Starts a private redis-server with a FalkorDB module and talks to it through
GRAPH.QUERY only. Shared by the engine scripts of spike P3."""
import os
import subprocess
import tempfile
import time

import redis


class Engine:
    def __init__(self, module, port):
        self.directory = tempfile.mkdtemp(prefix="p3-")
        executable = os.environ.get("REDIS_SERVER", "redis-server")
        self.process = subprocess.Popen(
            [executable, "--port", str(port), "--loadmodule", os.path.abspath(module),
             "--save", "", "--dir", self.directory,
             "--logfile", os.path.join(self.directory, "redis.log")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.client = redis.Redis(port=port, decode_responses=True)
        for _ in range(100):
            try:
                self.client.ping()
                return
            except redis.exceptions.ConnectionError:
                time.sleep(0.1)
        raise SystemExit(f"server did not start, see {self.directory}/redis.log")

    def stop(self):
        self.process.terminate()
        self.process.wait()

    def query(self, graph, text, **parameters):
        """Rows of a query. Parameters travel in a CYPHER prefix, never spliced in."""
        if parameters:
            prefix = " ".join(f"{name}={quote(value)}" for name, value in parameters.items())
            text = f"CYPHER {prefix} {text}"
        result = self.client.execute_command("GRAPH.QUERY", graph, text)
        return result[1] if len(result) == 3 else []

    def wait_for_indexes(self, graph):
        for _ in range(1200):
            rows = self.query(graph, "CALL db.indexes() YIELD status RETURN status")
            if rows and all(row[0] == "OPERATIONAL" for row in rows):
                return
            time.sleep(0.05)
        raise SystemExit("index never became operational")

    def search(self, graph, label, text):
        """Ids of the nodes a full-text query finds, or the error text."""
        try:
            rows = self.query(
                graph,
                f"CALL db.idx.fulltext.queryNodes('{label}', $q) YIELD node RETURN node.id",
                q=text)
        except redis.exceptions.ResponseError as error:
            return f"error: {error}"
        return sorted(row[0] for row in rows)


def quote(value):
    """A Cypher literal for a string, a number or a list of them."""
    if isinstance(value, list):
        return "[" + ", ".join(quote(item) for item in value) + "]"
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"
    return repr(value)
