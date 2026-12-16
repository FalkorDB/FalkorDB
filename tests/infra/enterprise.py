"""The Enterprise backend: attach to a deployment FalkorDB Enterprise runs.

Unlike the other backends this one never starts a server. The nightly workflow
brings up Enterprise (the `setup-falkordb-enterprise` action), creates one
deployment of the topology under test, and hands this module its addresses:

    FALKORDB_ENTERPRISE_TOPOLOGY   standalone | replication | cluster
    FALKORDB_ENTERPRISE_NODES      host:port,host:port,...  every FalkorDB pod
    FALKORDB_ENTERPRISE_SENTINELS  host:port,...            replication only

What a test sees follows from the topology, resolved from the servers
themselves rather than from the order of the lists above:

    standalone   one server; no replica
    replication  the primary Sentinel reports, and one of its replicas
    cluster      the shard masters, in slot order

A test that needs something the deployment cannot give (a server to stop or
restart, a load-time module argument, a topology of another shape) skips with
the reason, as the shared services container does for what it cannot do.
"""

import os

import pytest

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
