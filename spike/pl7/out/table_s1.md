| | S1: 200k single CREATEs, B's settings |
|---|---|
| **all writes: p50 / p99 / p99.9 / max, ms** | 0.2 / 0.4 / 0.6 / 7.4 |
| writes over 1 s / over 0.5 s | 0 / 0 |
| writer waits by reason (count, total, max) | none |
| most not in main | 6,314 (sampled 6,314; at a write 0) |
| 1 s samples above the hard cap | 0 s |
| reads during the load, p50 / p99 / p99.9 ms | 0.30 / 0.63 / 0.82 |
| graphs per read during the load: mean; p99, max | 2.51; p99 4, max 5 (most one read searched: 5) |
| reads in the 30 s after the last write | 0.26 / 0.33 / 0.55 |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.13 / 0.29 / 6.25 (404) |
| load time, s | 40.4 |
| last write → one graph / first write → one graph, s | 1.7 / 42.1 |
| merger throughput during the load, vectors/s | 4,866 |
| nodes at the end | 200,000 |
| RSS peak, MiB | 450 |
| Mac load average (1 min) | 3.8-4.8 |
