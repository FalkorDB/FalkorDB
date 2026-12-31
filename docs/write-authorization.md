# Write authorization

Which graph writes are re-checked against live server state before they commit, and
which are not — and why every case is covered.

## The invariant

Redis asserts that a command may not propagate while the server is paused for a
failover, or after it has become a replica:

```
server.c  ==> '!(isPausedActions(PAUSE_ACTION_REPLICA) && !server.client_pause_in_transaction)'
```

It is an assert rather than an error return because by the time it fires the write is
already applied: there is nothing to roll back, and letting it into the replication
stream breaks the guarantee a failover is predicated on.

Ordinary Redis commands satisfy this for free, because **admit → apply → propagate is
one uninterrupted turn on the main thread**. FalkorDB breaks that atomicity: a write is
admitted on the main thread but mutates and propagates later, from a worker. Anything in
that gap — a `CLIENT PAUSE`, a `FAILOVER`, a demotion — invalidates the admission-time
decision. So the check has to be made again, immediately before the commit.

## Two independent axes

Authorization is decided by two questions that are easy to conflate:

| axis | question | answered by |
| --- | --- | --- |
| **where it runs** | inline on the main thread, or blocked + handed to the pool? | `dispatch::must_run_inline` — a property of the *command's context* |
| **what is true now** | is a pause window open? are we a read-only replica? | `query_session::reauthorize_write` — a property of the *server*, read under the GIL |

A write only needs re-authorization when it runs **off** the main thread — everything
inline is already covered by Redis's own dispatch, for the reasons below.

## Instance states

`READONLY` — not `MASTER` — is the flag that decides. Redis sets it only when
`SLAVE && repl_slave_ro`, so a replica running `replica-read-only no` deliberately
accepts writes.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> MASTER: masterhost unset
    [*] --> LOADING: restart, replay AOF/RDB

    MASTER --> REPLICA_RO: REPLICAOF / failover
    REPLICA_RO --> MASTER: REPLICAOF NO ONE / promotion
    REPLICA_RO --> REPLICA_RW: CONFIG SET replica-read-only no
    REPLICA_RW --> REPLICA_RO: CONFIG SET replica-read-only yes
    REPLICA_RW --> MASTER: REPLICAOF NO ONE
    REPLICA_RO --> ASYNC_LOADING: diskless full resync
    ASYNC_LOADING --> REPLICA_RO: load complete
    LOADING --> MASTER: load complete, no master configured
    LOADING --> REPLICA_RO: load complete, replicaof in config

    MASTER: MASTER
    MASTER: READONLY clear — writes authorized
    REPLICA_RO: REPLICA (read-only)
    REPLICA_RO: SLAVE + READONLY — writes refused
    REPLICA_RW: REPLICA (writable)
    REPLICA_RW: SLAVE, READONLY clear — writes authorized
    LOADING: LOADING
    LOADING: replaying our own AOF/RDB
    ASYNC_LOADING: ASYNC_LOADING
    ASYNC_LOADING: serving reads while an RDB loads
```

**A pause is orthogonal to all of it.** `CLIENT PAUSE ... WRITE` and `FAILOVER` set
`PAUSE_ACTION_REPLICA` in any of these states; it is a window, not a state, and it is
read with `AvoidReplicaTraffic` rather than a context flag.

The `MASTER → REPLICA_RO → MASTER` flip-flop needs no separate check: the only flip that
matters resynced, which frees and re-registers the graph key, so `graph_is_registered`
has already aborted the write. A flip that resynced nothing left the data unchanged.

## Does this write need authorization?

```mermaid
flowchart TD
    A[graph write command] --> B{must_run_inline?<br/>MULTI · REPLICATED · LUA<br/>DENY_BLOCKING · LOADING}

    B -->|yes| C[runs inline on the main thread]
    C --> C1[no session at all — takes the graph<br/>write lock directly and replicates<br/>GRAPH.CONSTRAINT · DELETE · RESTORE<br/>UDF · EFFECT with index or constraint<br/>records or on a Fulltext/Vector graph]
    C --> C3[no session — GRAPH.EFFECT otherwise:<br/>applied under the read lock beside<br/>the readers, published with commit_concurrent]
    C3 --> CZ
    C --> C2[begin — a reader that runs beside the readers<br/>or escalates; on the main thread<br/>neither re-checks · query_sync · profile_sync · RECORD]
    C1 --> CZ([authorized by Redis at dispatch])
    C2 --> CZ

    B -->|no| D[block client, hand to pool]
    D --> G[escalate: drop read lock,<br/>take GIL]
    G --> H{graph still registered?}
    H -->|no| X1[abort: GraphUnregistered]
    H -->|yes| J{facts.replicates<br/>AND traffic paused?}
    J -->|yes| X2[abort: ReplicaTrafficPaused]
    J -->|no| K{facts.originated_here<br/>AND READONLY?}
    K -->|yes| X3[abort: NotAMaster]
    K -->|no| I{interval 0 when the wait began,<br/>or this thread already held the GIL?}
    I -->|yes| Z[wait for the write lock,<br/>holding the GIL] --> L
    I -->|no| W{write lock within<br/>WRITE_LOCK_POLL_INTERVAL?}
    W -->|no| Y[release GIL, sleep 1 ms] --> G
    W -->|yes| L([commit and propagate])

    S[spawned thread<br/>constraint validation] --> G

    B -->|no, GRAPH.COPY| P[block client, make the copy on the pool,<br/>then take GIL]
    P --> P1{traffic paused,<br/>or READONLY?}
    P1 -->|yes| X4[abort: ReplicaTrafficPaused<br/>or NotAMaster]
    P1 -->|no| P2{destination key<br/>still empty?}
    P2 -->|no| X5[abort: destination key already exists]
    P2 -->|yes| P3([store the copy and propagate])
```

The checks run on every attempt, because the GIL is released between attempts: a writer
waits for the write lock in slices so that it never holds the GIL for longer than one
slice (`acquire_write` in `src/query_session.rs`). Two cases wait once instead, holding
the GIL until the lock is free: every writer when `WRITE_LOCK_POLL_INTERVAL` is 0, and a
thread that already held the GIL, which cannot give it back mid-wait. On the attempt
that gets the lock,
everything from the `graph_is_registered` check to the commit happens under **one
continuous GIL hold**. That is what makes the check race-free rather than merely
well-timed: `CLIENT PAUSE` and role-change events both run on the main thread, which
needs the GIL we are holding, so neither can move between the check and the commit.

## Why an inline write needs no check of its own

**Redis's dispatch is the authorization.** Every graph command is registered `write`
(`src/lib.rs`), so `processCommand` postpones it while `PAUSE_ACTION_CLIENT_WRITE` is set
and rejects it with `-READONLY` on a read-only replica — before the handler is ever
called. And no pause or role change can land mid-command, because both are applied by the
main thread, which the command is occupying.

That is the whole justification, and it covers two shapes that look different in the code
but are identical here:

* **with a session** — `query_sync` / `profile_sync` (and an inline `GRAPH.RECORD`) begin
  as a reader, then run beside the readers as a concurrent writer or escalate. Either way
  the re-checks return at once on the main thread: `graph_is_registered` because the command
  holds the GIL from its key lookup on, so no key can change under it (and a graph the
  command is creating is registered only after it returns), and `reauthorize_write` because
  the main thread holds no detached context to ask with;
* **with no session at all** — `GRAPH.DELETE`, `GRAPH.RESTORE` and `GRAPH.UDF`
  take the graph write lock directly, commit, and replicate inline, and so does
  `GRAPH.CONSTRAINT` when `must_run_inline` keeps it on the main thread. So does `GRAPH.COPY`
  then, which needs no graph lock: it writes a new key. `GRAPH.EFFECT`
  applies its buffer under the read lock, beside the readers, and publishes it with
  `commit_concurrent`; it takes the write lock instead when the graph has a Fulltext or
  Vector index or a record creates or drops an index or a constraint. They never enter this
  machinery.

So `GRAPH.CONSTRAINT` appears **twice** in the table below, and the two rows have
different answers for different reasons: a client's command waits for the write lock on
the pool like a write query, and is re-authorized there, while the validation thread it
spawns is a separate write that outlives the command and has to answer for itself.

## Coverage

| write origin | runs | escalates | re-authorized | why |
| --- | --- | --- | --- | --- |
| client command (`GRAPH.QUERY` / `PROFILE` / `RECORD` / `BULK` / `CONSTRAINT`) | pool | yes | **yes** | the case the guard exists for |
| client command, no session (`DELETE` / `RESTORE` / `UDF`) | inline | no | n/a | mutates and replicates on the main thread; dispatch already gated it |
| client command, no session (`COPY`) | pool | no | **yes**, separately | makes the copy with no lock, then calls `reauthorize_write` under the GIL it stores and replicates the copy under |
| replication stream (`REPLICATED`) | inline | no | n/a | our master committed it; rejecting diverges us |
| AOF/RDB replay (`LOADING`) | inline | no | n/a | in `must_run_inline`, so it never reaches a worker |
| diskless load (`ASYNC_LOADING`) | pool | yes | **no** | not in `must_run_inline`, so it does reach the check — bypassed there, and captured at admission by `bulk_insert` |
| `MULTI` / `LUA` / `DENY_BLOCKING` | inline | no | n/a | Redis forbids blocking; nothing to re-check |
| constraint validation thread | own thread | yes | **no** | outlives the command that spawned it — see below |
| telemetry flusher | own thread | n/a — no session | **yes**, separately | replicates `XADD`s; checks pause *and* role itself |

### How a call site answers

`WriteFacts` carries two facts about the *write*, not two names for the checks — so a
path that later starts replicating flips the field named after replication.

| site | `replicates` | `originated_here` | why |
| --- | --- | --- | --- |
| query drainer, `record`, `bulk` (normal), `constraint` command, `copy` | `true` | `true` | `WriteFacts::CLIENT`, the default |
| `bulk` under `ASYNC_LOADING` | `true` | `false` | already authorized and persisted, but it still replicates, so only the role check is waived |
| `constraint` validation thread | `false` | `false` | emits no replication of its own; also runs on a replica applying the master's command |
| — once #2419 adds the re-announce | **`true`** | `false` | one field, flipped in the commit that adds the replication |

Narrower than C on one point, deliberately: C's authorization bypass is wholesale on
`REPLICATED | LOADING | ASYNC_LOADING`, which drops the pause check along with the role
check. Here `ASYNC_LOADING` waives only the role check, because that worker does
replicate.

Both fields are independently load-bearing, and were ablated separately to prove it:
forcing `replicates` false fails `test_pause_replication_race`; forcing `originated_here`
true fails `test_constraint`.

## The rule

Answering it for a new or changed path is two questions, in this order:

```mermaid
flowchart TD
    Q0[new or changed write path] --> Q1{does it mutate or replicate<br/>off the main thread?}
    Q1 -->|no| N([nothing to carry —<br/>Redis's dispatch already<br/>authorized it])
    Q1 -->|yes| Q2{can it reach the replication<br/>stream from that thread?}
    Q2 -->|yes| R1["replicates: true<br/><i>a pause window must be respected</i>"]
    Q2 -->|no| R0["replicates: false<br/><i>nothing to propagate into it</i>"]
    R1 --> Q3{did this instance decide it,<br/>or is it replaying a decision<br/>made elsewhere?}
    R0 --> Q3
    Q3 -->|our decision| O1["originated_here: true<br/><i>we must still be a writable master</i>"]
    Q3 -->|replaying| O0["originated_here: false<br/><i>rejecting it would diverge us</i>"]
```

The two are independent: a write can replicate without originating here (`bulk` under
`ASYNC_LOADING`) or originate here without replicating (`constraint` validation today).
That is exactly what a single "is it exempt" boolean could not express, and why the one
it replaced waived the pause check on a path that replicates.

## Adding a new write path

Answer the two questions above and pass the result as [`WriteFacts`]; the guard derives
the checks. The trap is assuming a path is exempt because it looks internal — the
telemetry flusher needed both checks and had neither, and re-crashed the master under `CLIENT PAUSE` after the query path was
already fixed. Ablate each guard — remove it and confirm a test fails — rather than
assuming it is load-bearing.
