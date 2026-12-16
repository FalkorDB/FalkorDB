"""The Enterprise backend: attach to a deployment FalkorDB Enterprise runs.

Unlike the other backends this one never starts a server. The nightly workflow
brings up Enterprise (the `setup-falkordb-enterprise` action), creates one
deployment of the topology under test, and hands this module its addresses:

    FALKORDB_ENTERPRISE_TOPOLOGY   standalone | replication | cluster
    FALKORDB_ENTERPRISE_NODES      host:port,host:port,...  every FalkorDB pod
    FALKORDB_ENTERPRISE_SENTINELS  host:port,...            replication only
    FALKORDB_ENTERPRISE_PASSWORD   the deployment's password

What a test sees follows from the topology, resolved from the servers
themselves rather than from the order of the lists above:

    standalone   one server; no replica
    replication  the primary Sentinel reports, and one of its replicas
    cluster      the shard masters, in slot order

Enterprise gives every deployment a password (a generated one if none is
asked for), and the sentinels take the same one. Tests build clients of their
own from `env.host` and `env.port`, so the password is made the default of
every connection that names no credentials; see `_default_password`.

The deployment outlives every test class, so what one class changes in the
server's settings is put back when the next class attaches; see `_restore`.

A test that needs something the deployment cannot give (a server to stop or
restart, a load-time module argument, a topology of another shape) skips with
the reason, as the shared services container does for what it cannot do.
"""

import functools
import os

import pytest
import redis.asyncio.connection
import redis.connection

from .clients import make_client, probe_client
from .docker import apply_module_args_via_config_set
from .local import wait_for_replication
from .module_args import partition

TOPOLOGIES = ("standalone", "replication", "cluster")

# The cluster the action's deployment describes: 3 shards x 2 replicas.
CLUSTER_SHARDS = 3


def topology():
    """The topology under test, or "" when Env() should not use Enterprise."""
    value = os.getenv("FALKORDB_ENTERPRISE_TOPOLOGY", "")
    if value and value not in TOPOLOGIES:
        raise RuntimeError(
            f"FALKORDB_ENTERPRISE_TOPOLOGY={value!r}; expected one of "
            + ", ".join(TOPOLOGIES))
    return value


def _addresses(name):
    """`host:port,host:port` in the environment variable `name`."""
    out = []
    for item in os.getenv(name, "").split(","):
        item = item.strip()
        if not item:
            continue
        host, _, port = item.rpartition(":")
        if not host:
            raise RuntimeError(f"{name}: {item!r} is not host:port")
        out.append((host, int(port)))
    return out


_PASSWORD = None


def _default_password(password):
    """Make `password` the default of every connection that names no
    credentials, for the rest of this process.

    redis-py has no setting for this, and the flow tests build clients in a
    dozen places from nothing but a host and a port: a pool for an asyncio
    stress test, a one-off connection on a thread. A connection that names a
    username, a password or a credential provider is left alone, so a test of
    authentication still controls its own.
    """
    global _PASSWORD
    _PASSWORD = password
    for cls in (redis.connection.AbstractConnection,
                redis.asyncio.connection.AbstractConnection):
        original = cls.__init__
        if getattr(original, "_default_password", False):
            continue

        @functools.wraps(original)
        def init(self, *args, __original=original, **kwargs):
            if (_PASSWORD and len(args) < 2
                    and kwargs.get("password") is None
                    and kwargs.get("username") is None
                    and kwargs.get("credential_provider") is None):
                kwargs["password"] = _PASSWORD
            __original(self, *args, **kwargs)

        init._default_password = True
        cls.__init__ = init


# What the server's settings were when this process first attached to each
# address, as {address: {"graph": {...}, "server": {...}}}.
_BASELINE = {}

# Settings that are not the test's to restore: the credentials the run itself
# uses and replication is built on.
_KEEP = {"requirepass", "masterauth", "masteruser"}


def _settings(client):
    return {
        "graph": {key: value for key, value
                  in client.execute_command("GRAPH.CONFIG", "GET", "*")},
        "server": {key: value for key, value in client.config_get("*").items()
                   if key not in _KEEP},
    }


def _set(client, command, key, value):
    """Set one setting back; a refusal leaves it as it is.

    GRAPH.CONFIG GET reports a boolean as 0 or 1 but SET takes only yes or no,
    so a refused 0 or 1 is tried once more in that spelling.
    """
    spellings = [value]
    if value in (0, 1):
        spellings.append("yes" if value else "no")
    for spelling in spellings:
        try:
            client.execute_command(*command, key, spelling)
            return
        except redis.ResponseError:
            # A setting the server only reads at start-up (or one that is not
            # a boolean, for the second spelling): it cannot have been changed
            # at run time, so there is nothing to put back.
            continue


def _restore(host, port):
    """Put the server's settings back to what they were at first attach.

    A test class may change a setting (a memory cap, a timeout) and leave it,
    and the next class, on the same deployment, would inherit it. Settings the
    server refuses to change at run time are skipped: those are the ones a
    running deployment cannot have had changed.
    """
    client = make_client(host, port)
    now = _settings(client)
    baseline = _BASELINE.setdefault((host, port), now)
    for kind, command in (("graph", ("GRAPH.CONFIG", "SET")),
                          ("server", ("CONFIG", "SET"))):
        for key, value in baseline[kind].items():
            if now[kind].get(key) != value:
                _set(client, command, key, value)


def shard_masters(cluster_nodes):
    """The (host, port) of every master that owns slots, in slot order.

    `cluster_nodes` is what redis-py returns for CLUSTER NODES: a dict keyed
    by `host:port@bus-port`, each value carrying `flags` and `slots`.
    """
    masters = []
    for address, node in cluster_nodes.items():
        if "master" not in node["flags"].split(",") or not node["slots"]:
            continue
        host, _, port = address.split("@")[0].rpartition(":")
        masters.append((min(int(s[0]) for s in node["slots"]), host, int(port)))
    return [(host, port) for _, host, port in sorted(masters)]


class EnterpriseBackend:
    """A deployment someone else started. Nothing here starts or stops it."""

    name = "enterprise"

    # The deployment's logs live in its pods, not on a path this process reads.
    log_path = None

    def __init__(self, module_args=None, use_slaves=False, shards=None,
                 flush=True):
        self.topology = topology()
        self._check_request(module_args, use_slaves, shards)

        password = os.getenv("FALKORDB_ENTERPRISE_PASSWORD", "")
        if password:
            _default_password(password)

        nodes = _addresses("FALKORDB_ENTERPRISE_NODES")
        if not nodes:
            raise RuntimeError(
                "FALKORDB_ENTERPRISE_NODES names no server; the workflow "
                "that creates the deployment has to export its pod addresses")

        self.shards = []
        self.replica = None
        if self.topology == "cluster":
            self.shards = self._shard_addrs(nodes[0])
            if len(self.shards) != CLUSTER_SHARDS:
                raise RuntimeError(
                    f"cluster has {len(self.shards)} shards with slots, "
                    f"expected {CLUSTER_SHARDS}")
            self.host, self.port = self.shards[0]
        elif self.topology == "replication":
            self.host, self.port = self._sentinel_primary()
            if use_slaves:
                self.replica = self._pick_replica(nodes)
        else:
            self.host, self.port = nodes[0]

        # Every server a test can reach, replicas too: a class may leave a
        # replica writable. Only the ones tests write to are flushed; a replica
        # empties itself from its primary.
        for host, port in dict.fromkeys(
                nodes + [(self.host, self.port)] + self.shards):
            _restore(host, port)
        if flush:
            for host, port in (self.shards or [(self.host, self.port)]):
                make_client(host, port).flushall()
        if module_args:
            apply_module_args_via_config_set(self.host, self.port, module_args)

    # ── what this deployment cannot give, as skips ─────────────────────
    def _check_request(self, module_args, use_slaves, shards):
        where = f"the Enterprise {self.topology} deployment"
        if shards and self.topology != "cluster":
            pytest.skip(f"needs a cluster; {where} is not one")
        if not shards and self.topology == "cluster":
            pytest.skip(f"a single-node test; {where} is a cluster")
        if shards and int(shards) != CLUSTER_SHARDS:
            pytest.skip(f"needs {shards} shards; {where} has {CLUSTER_SHARDS}")
        if use_slaves and self.topology != "replication":
            pytest.skip(f"needs a replica; {where} has none")
        if module_args:
            _, immutable = partition(module_args)
            if immutable:
                keys = ", ".join(key for key, _ in immutable)
                pytest.skip(
                    f"module arguments {keys} are read at server start; "
                    f"{where} is already running")

    # ── resolving addresses from the servers ───────────────────────────
    @staticmethod
    def _shard_addrs(node):
        return shard_masters(make_client(*node).cluster("nodes"))

    @staticmethod
    def _sentinel_primary():
        """The primary, asked of the first Sentinel that answers."""
        sentinels = _addresses("FALKORDB_ENTERPRISE_SENTINELS")
        if not sentinels:
            raise RuntimeError(
                "a replication deployment needs FALKORDB_ENTERPRISE_SENTINELS")
        last = None
        for host, port in sentinels:
            try:
                client = probe_client(host, port)
                masters = client.sentinel_masters()
                if len(masters) != 1:
                    raise RuntimeError(
                        f"sentinel {host}:{port} monitors {len(masters)} "
                        "primaries, expected 1")
                (name,) = masters
                primary_host, primary_port = (
                    client.sentinel_get_master_addr_by_name(name))
                if isinstance(primary_host, bytes):
                    primary_host = primary_host.decode()
                return primary_host, int(primary_port)
            except Exception as e:
                last = e
        raise RuntimeError(f"no sentinel answered: {last!r}")

    def _pick_replica(self, nodes):
        for host, port in nodes:
            info = probe_client(host, port).info("replication")
            if info.get("role") == "slave":
                wait_for_replication(host, port)
                return (host, port)
        raise RuntimeError("no node of the deployment is a replica")

    # ── the backend surface ────────────────────────────────────────────
    @property
    def replica_addr(self):
        return self.replica

    @property
    def shard_addrs(self):
        return list(self.shards)

    def _unsupported(self, what):
        pytest.skip(
            f"{what} needs a server this process started; the Enterprise "
            "deployment is not one")

    def stop(self):
        self._unsupported("env.stop()")

    def start(self):
        self._unsupported("env.start()")

    def restart_and_reload(self):
        self._unsupported("env.restart_and_reload()")

    def teardown(self):
        # The workflow owns the deployment.
        pass
