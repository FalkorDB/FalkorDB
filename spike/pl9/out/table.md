| | D: PL8's G, the door | C: wait before commit | D2: D again | C2: C again |
|---|---|---|---|---|
| **N (no vector, same graph): latency p50 / p99 / max, ms** | 0.2 / 289.4 / 15,016.0 (8,653 writes) | 0.3 / 225.9 / 14,104.1 (8,487 writes) | 0.2 / 280.4 / 14,821.7 (8,301 writes) | 0.3 / 213.1 / 14,159.1 (8,428 writes) |
| N writes over 100 / 250 / 500 ms | 296 / 206 / 2 | 227 / 84 / 2 | 290 / 193 / 2 | 227 / 83 / 3 |
| N, server: queued behind other writes, p50 / p99 / max ms | 0.0 / 113.0 / 15,014.6 | 0.0 / 225.5 / 14,102.6 | 0.0 / 99.6 / 14,820.0 | 0.0 / 212.8 / 14,157.9 |
| N sent while no big write ran: p50 / p99 / max ms (n) | 0.2 / 342.7 / 446.7 (7,729) | 0.3 / 261.2 / 285.1 (7,652) | 0.2 / 342.1 / 445.8 (7,398) | 0.3 / 257.2 / 510.0 (7,541) |
| the same, server: queued, p50 / p99 / max ms | 0.0 / 113.7 / 195.5 | 0.0 / 260.9 / 284.8 | 0.0 / 101.2 / 195.1 | 0.0 / 256.9 / 504.5 |
| those N queued over 1 ms: the write just ahead | 800 behind a vector write, 0 behind an N write; queued longer than the write ahead ran (+2 ms): 0 | 800 behind a vector write, 0 behind an N write; queued longer than the write ahead ran (+2 ms): 0 | 800 behind a vector write, 0 behind an N write; queued longer than the write ahead ran (+2 ms): 0 | 800 behind a vector write, 0 behind an N write; queued longer than the write ahead ran (+2 ms): 0 |
| N, server: its own wait (door in D, pre-commit in C) | 309 of 8,654 waited; 52.52 s in all, max 251 ms | 0 of 8,488 waited | 303 of 8,302 waited; 50.83 s in all, max 251 ms | 0 of 8,429 waited |
| N's own waits by reason (count, total, max) | paced 226, 31.73 s, max 183 ms; paced, cut at W_max 83, 20.80 s, max 251 ms | none | paced 220, 30.04 s, max 174 ms; paced, cut at W_max 83, 20.80 s, max 251 ms | none |
| N's paced decisions that charged vectors | 309 of 3,073 paced decisions charged vectors (n > 0); 309,000 vectors in all | – | 303 of 2,338 paced decisions charged vectors (n > 0); 303,000 vectors in all | – |
| N, server: dequeue to published, p50 / p99 / max ms | 0.07 / 182.55 / 251.42 | 0.07 / 2.58 / 19.63 | 0.06 / 174.16 / 251.39 | 0.07 / 2.49 / 10.55 |
| **O (no vector, second graph): latency p50 / p99 / max, ms** | 0.3 / 0.8 / 36.5 (8,716 writes) | 0.3 / 0.5 / 17.2 (8,488 writes) | 0.3 / 0.6 / 23.2 (8,375 writes) | 0.2 / 0.8 / 23.2 (8,428 writes) |
| O writes over 100 / 250 / 500 ms | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| O, server: queued, p50 / p99 / max ms | 0.0 / 0.0 / 0.1 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| O, server: its own wait | 0 of 8,717 waited | 0 of 8,489 waited | 0 of 8,376 waited | 0 of 8,429 waited |
| **vector writes: p50 / p99 / p99.9 / max, ms** | 108.0 / 432.1 / 17115.2 / 24,096.5 | 115.4 / 366.6 / 22359.1 / 22,558.7 | 98.7 / 433.3 / 16590.2 / 23,674.5 | 117.4 / 357.6 / 22484.6 / 23,110.7 |
| vector writes of 1,000: p50 / p99 / max, ms | 107.9 / 429.9 / 446.1 | 115.1 / 364.6 / 382.9 | 98.6 / 432.5 / 446.1 | 117.0 / 355.3 / 629.2 |
| vector writes over 1 s / over 0.5 s | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 3 |
| vector writes, server: queued (behind N), p50 / p99 / max ms | 0.0 / 187.1 / 190.1 | 0.0 / 0.0 / 0.1 | 0.0 / 186.7 / 189.5 | 0.0 / 0.0 / 0.1 |
| vector writes, server: their own wait | 82 of 802 waited; 4.08 s in all, max 84 ms | 447 of 802 waited; 47.38 s in all, max 254 ms | 82 of 802 waited; 3.18 s in all, max 86 ms | 444 of 802 waited; 45.88 s in all, max 251 ms |
| vector writes of 1,000, server: dequeue to published (own wait included), p50 / p99 / max ms | 31.1 / 179.1 / 195.8 | 44.2 / 281.6 / 291.2 | 29.0 / 181.7 / 195.3 | 44.1 / 281.3 / 514.7 |
| vector writes' waits by reason (count, total, max) | paced 82, 4.08 s, max 84 ms | pre-commit, to its deadline 437, 46.58 s, max 254 ms; pre-commit, ended early by a publish 10, 0.80 s, max 135 ms | paced 82, 3.18 s, max 86 ms | pre-commit, to its deadline 434, 45.16 s, max 251 ms; pre-commit, ended early by a publish 10, 0.71 s, max 134 ms |
| C's decisions | – | 802 decisions; 447 waited (437 to the deadline, 10 ended early); level above S 447, at or above the cap 84; GIL held 0 | – | 802 decisions; 444 waited (434 to the deadline, 10 ended early); level above S 444, at or above the cap 81; GIL held 0 |
| **big write 1: its own latency** | 15.38 s | 22.31 s | 14.83 s | 22.33 s |
| its own wait (server) | 0 ms (queued 0.0 ms) | 250 ms (queued 0.0 ms) | 0 ms (queued 0.0 ms) | 251 ms (queued 0.0 ms) |
| N sent during it: p50 / p99 / max ms (n) | 0.2 / 1.2 / 6,780.7 (469) | 0.2 / 0.9 / 14,073.8 (412) | 0.2 / 0.9 / 6,621.7 (450) | 0.2 / 2.2 / 13,604.1 (438) |
| graphs its commit published | 2 (freezes counted 2) | 2 (freezes counted 2) | 2 (freezes counted 2) | 2 (freezes counted 2) |
| its writer CPU per entry (apply / whole write) | 62.9 µs apply, 145.0 µs whole write | 63.4 µs apply, 209.5 µs whole write | 62.1 µs apply, 145.1 µs whole write | 63.1 µs apply, 210.7 µs whole write |
| most graphs a read searched after it | 5 | 5 | 5 | 5 |
| the 50 vector writes after it: p50 / p99 / max, ms | 364 / 397 / 405 | 344 / 371 / 373 | 343 / 358 / 360 | 343 / 360 / 360 |
| their waits by reason | paced 36, 0.80 s, max 25 ms | pre-commit, to its deadline 50, 10.39 s, max 251 ms | paced 36, 0.16 s, max 6 ms | pre-commit, to its deadline 50, 10.39 s, max 251 ms |
| most not in main after it (sampled) | 116,000 | 117,000 | 119,000 | 116,000 |
| above the cap from its commit (1 s samples) | 13 s in a row; peak 116,000 against a cap of 65,536 | 12 s in a row; peak 117,000 against a cap of 65,536 | 13 s in a row; peak 119,000 against a cap of 65,536 | 13 s in a row; peak 116,000 against a cap of 65,536 |
| reads from its commit until back under the cap, p50 / p99 / p99.9 ms | 0.55 / 1.11 / 1.79 (22,558 reads over 14 s) | 0.53 / 1.08 / 1.43 (22,202 reads over 13 s) | 0.54 / 1.04 / 1.33 (22,404 reads over 13 s) | 0.54 / 1.01 / 1.40 (23,112 reads over 13 s) |
| reads in the 30 s after it, p50 / p99 / p99.9 ms | 0.57 / 1.09 / 1.88 | 0.51 / 1.03 / 1.42 | 0.53 / 1.03 / 1.67 | 0.53 / 0.99 / 1.50 |
| graphs per read in those 30 s: mean; p99, max | 3.40; p99 5, max 5; most in any second until the next big write 5 | 3.40; p99 5, max 5; most in any second until the next big write 5 | 3.39; p99 5, max 5; most in any second until the next big write 5 | 3.43; p99 5, max 5; most in any second until the next big write 5 |
| **big write 2: its own latency** | 24.10 s | 22.56 s | 23.67 s | 23.11 s |
| its own wait (server) | 0 ms (queued 0.0 ms) | 250 ms (queued 0.0 ms) | 0 ms (queued 0.0 ms) | 250 ms (queued 0.0 ms) |
| N sent during it: p50 / p99 / max ms (n) | 0.3 / 1.5 / 15,016.0 (455) | 0.3 / 0.4 / 14,104.1 (423) | 0.3 / 1.5 / 14,821.7 (453) | 0.3 / 0.8 / 14,159.1 (449) |
| graphs its commit published | 2 (freezes counted 2) | 2 (freezes counted 2) | 2 (freezes counted 2) | 2 (freezes counted 2) |
| its writer CPU per entry (apply / whole write) | 67.6 µs apply, 226.7 µs whole write | 62.9 µs apply, 213.9 µs whole write | 65.3 µs apply, 225.1 µs whole write | 61.1 µs apply, 215.9 µs whole write |
| most graphs a read searched after it | 5 | 5 | 5 | 5 |
| the 50 vector writes after it: p50 / p99 / max, ms | 420 / 443 / 446 | 351 / 378 / 383 | 422 / 442 / 446 | 344 / 365 / 367 |
| their waits by reason | paced 38, 2.95 s, max 81 ms | pre-commit, to its deadline 50, 11.53 s, max 254 ms | paced 38, 2.86 s, max 86 ms | pre-commit, to its deadline 50, 11.08 s, max 251 ms |
| most not in main after it (sampled) | 118,000 | 121,000 | 119,000 | 120,000 |
| above the cap from its commit (1 s samples) | 7 s in a row; peak 118,000 against a cap of 70,000 | 8 s in a row; peak 121,000 against a cap of 70,000 | 8 s in a row; peak 119,000 against a cap of 70,000 | 7 s in a row; peak 120,000 against a cap of 70,000 |
| reads from its commit until back under the cap | 0.63 / 1.10 / 2.16 (11,520 reads over 8 s) | 0.63 / 1.15 / 2.64 (12,082 reads over 8 s) | 0.64 / 1.25 / 1.67 (12,777 reads over 9 s) | 0.58 / 1.07 / 1.31 (12,768 reads over 8 s) |
| reads in the 30 s after it, p50 / p99 / p99.9 ms | 0.68 / 1.12 / 2.55 | 0.62 / 1.13 / 2.35 | 0.58 / 1.13 / 1.67 | 0.54 / 1.02 / 1.42 |
| graphs per read in those 30 s | 3.46; p99 5, max 5; most in any second until the next big write 5 | 3.47; p99 5, max 5; most in any second until the next big write 5 | 3.45; p99 5, max 5; most in any second until the next big write 5 | 3.44; p99 5, max 5; most in any second until the next big write 5 |
| **most not in main** | 120,000 (sampled 118,000; at a write 120,000) | 124,000 (sampled 121,000; at a write 124,000) | 121,000 (sampled 119,000; at a write 121,000) | 123,000 (sampled 120,000; at a write 123,000) |
| 1 s samples above the cap | 27 s; most over the cap 50,464 (backlog 118,000) | 28 s; most over the cap 51,464 (backlog 121,000) | 27 s; most over the cap 53,464 (backlog 119,000) | 28 s; most over the cap 50,464 (backlog 120,000) |
| **reads during the load, p50 / p99 / p99.9 ms** | 0.49 / 1.05 / 1.99 | 0.46 / 1.02 / 1.69 | 0.47 / 1.01 / 1.64 | 0.47 / 0.96 / 1.74 |
| graphs per read during the load: mean; p99, max | 2.57; p99 4, max 5 (most one read searched: 5) | 2.48; p99 4, max 5 (most one read searched: 5) | 2.55; p99 4, max 5 (most one read searched: 5) | 2.47; p99 4, max 5 (most one read searched: 5) |
| reads in the 30 s after the last write | 0.34 / 0.62 / 0.94 | 0.33 / 0.72 / 0.92 | 0.34 / 0.68 / 0.90 | 0.34 / 0.59 / 0.82 |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.15 / 0.38 / 3.84 (1,745) | 0.15 / 0.35 / 7.41 (1,698) | 0.15 / 0.49 / 24.72 (1,677) | 0.15 / 0.34 / 15.32 (1,686) |
| load time, s | 174.5 | 169.8 | 167.7 | 168.6 |
| last write → one graph / first write → one graph, s | 6.1 / 180.6 | 7.8 / 177.6 | 6.1 / 173.8 | 7.3 / 175.9 |
| merger throughput during the load, vectors/s | 5,427 | 5,553 | 5,642 | 5,582 |
| V nodes at the end | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 |
| recall@10 ef 10 / 40 / 100 | .8263 / .9710 / .9948 | .8244 / .9719 / .9947 | .8294 / .9707 / .9951 | .8246 / .9728 / .9953 |
| RSS peak, MiB | 5,527 | 5,520 | 5,205 | 5,398 |
| Mac load average (1 min) | 4.7-6.8 | 4.6-7.7 | 4.6-5.5 | 4.4-5.5 |
