| | R master | R replica | T master | T replica |
|---|---|---|---|---|
| **main thread** | | | | |
| PING every 100 ms during the load: p50 / p99 / max ms (n) | 0.16 / 1.34 / 23.27 (1,832) | 0.16 / 31.02 / 7,605.85 (1,832) | 0.19 / 347.83 / 32,478.91 (3,525) | 0.11 / 706.14 / 33,356.21 (2,795) |
| PINGs over 10 / 100 / 1,000 ms | 1 / 0 / 0 | 194 / 6 / 2 | 794 / 736 / 2 | 510 / 458 / 2 |
| big write 1: the main thread | write latency 15.79 s (concurrent writer; main thread only for the publish) | 7.54 s (lock 0.0 ms, apply 7.54 s, commit 0 ms); 100,000 entries, 75 µs each; 50.7 MiB payload | write latency 37.53 s (locked writer: holds the GIL from its first mutation) | 29.65 s, the longest PING from the master's big write to 60 s after it (no effect rows in T) |
| big write 1: longest PING sent during it | 23.3 ms (PINGs sent during it: 158) | 7,606 ms (PINGs sent during it: 3) | 28,586.2 ms (PINGs sent during it: 375) | 29,649 ms |
| big write 2: the main thread | write latency 23.49 s (concurrent writer; main thread only for the publish) | 7.22 s (lock 0.0 ms, apply 7.22 s, commit 0 ms); 100,000 entries, 72 µs each; 50.7 MiB payload | write latency 41.15 s (locked writer: holds the GIL from its first mutation) | 33.36 s, the longest PING from the master's big write to 60 s after it (no effect rows in T) |
| big write 2: longest PING sent during it | 3.5 ms (PINGs sent during it: 235) | 7,251 ms (PINGs sent during it: 3) | 32,478.9 ms (PINGs sent during it: 412) | 33,356 ms |
| effects applies of 1,000 vectors: p50 / p99 / max ms (n) | – | 29.9 / 44.4 / 60.2 (800 applies with vectors) | – | – |
| their apply per vector, µs (mean) | – | 29.8 | – | – |
| effects applies with no vector (N's writes, O's): p50 / p99 / max ms (n) | – | 0.03 / 1.16 / 10.58 (18,326) | – | – |
| main thread in effects applies, from the load's start to 120 s after its end | – | 40.8 s of 183.3 s (22%) | – | 284.8 s of 352.8 s (81%), 20,207 applies (fx_ counters) |
| time waiting for the graph's write lock (readers in flight) | – | max 12.9 ms, total 1.03 s | – | – |
| longest effects apply (fx_ns_max) | – | – | – | 33.38 s |
| **backlog** | | | | |
| most not in main (1 s samples) | 121,000 | 143,000 | – | – |
| 1 s samples over the cap, whole load and drain | 30 s | 104 s | – | – |
| over the cap from big write 1's commit | 14 s in a row; peak 117,000 | 57 s in a row; peak 138,000 | – | – |
| over the cap from big write 2's commit | 8 s in a row; peak 121,000 | 37 s in a row; peak 143,000 | – | – |
| **reads (KNN k 40)** | | | | |
| reads during the load: p50 / p99 / p99.9 / max ms (n) | 0.68 / 1.20 / 3.22 / 119.92 (286,553) | 0.63 / 1.73 / 33.84 / 7,563.95 (228,529) | 0.40 / 353.03 / 400.01 / 32,514.67 (11,670) | 0.31 / 0.39 / 240.29 / 33,392.36 (281,930) |
| reads over 10 / 100 / 1,000 ms | 24 / 1 / 0 | 777 / 6 / 2 | 1610 / 775 / 4 | 450 / 418 / 51 |
| reads that failed / returned no rows | 0 errors, 7101 empty | 0 errors, 7320 empty | 0 errors, 7055 empty | 0 errors, 7954 empty |
| graphs per read during the load: mean; p99, max | 2.55; p99 4, max 5 | 2.70; p99 5, max 28 | – | – |
| reads that overlapped the replica's apply of big write 1 | 11400 reads; longest 26 ms | 1 reads; longest 7,564 ms | 1134 reads; longest 350 ms | 1 reads; longest 29,672 ms |
| reads that overlapped the replica's apply of big write 2 | 10148 reads; longest 6 ms | 1 reads; longest 7,228 ms | 1146 reads; longest 406 ms | 1 reads; longest 33,392 ms |
| reads in the 30 s after big write 1's commit (own): p50 / p99 / p99.9 / max ms (n) | 0.80 / 1.37 / 4.43 / 25.96 (37,844) | 0.93 / 2.59 / 35.89 / 342.96 (25,995) | 0.41 / 345.44 / 349.74 / 352.91 (1,052) | 924.61 / 1,028.27 / 1,030.12 / 1,030.32 (34) |
| graphs per read in those 30 s | 3.30; p99 5, max 5 | 4.22; p99 26, max 28 | – | – |
| reads in the 30 s after big write 2's commit (own) | 0.83 / 1.41 / 4.02 / 12.31 (36,219) | 0.95 / 2.59 / 35.15 / 350.38 (26,085) | 0.52 / 367.57 / 405.82 / 406.26 (839) | 994.40 / 1,105.03 / 1,110.38 / 1,110.97 (31) |
| graphs per read in those 30 s | 3.37; p99 5, max 5 | 4.28; p99 24, max 26 | – | – |
| reads in the 30 s after the last write | 0.31 / 0.90 / 1.17 / 6.21 (77,901) | 0.31 / 0.94 / 1.16 / 9.66 (76,169) | 0.32 / 0.38 / 0.74 / 5.61 (94,249) | 0.29 / 0.36 / 0.94 / 1,089.76 (35,004) |
| **lag** | | | | |
| replication offset lag (master's offset - slave0's acked offset), 1 s samples | – | peak 62.0 MiB at +59 s; median 1.02 MiB; samples over 10 MiB: 17 | – | peak 96.7 MiB at +308 s; median 26.98 MiB; samples over 10 MiB: 214 |
| vector entries applied, master minus replica, 1 s samples | – | peak 123,000 entries at +59 s; median 0; samples over 50,000: 17 | – | – |
| the replica's commit of each big write after the master's | – | +7.54 s, +7.18 s | – | +29.59 s, +33.25 s |
| after the last write | – | caught up 9.5 s after the last write; one graph: master 8.9 s, replica 14.7 s | – | caught up 19.9 s after the last write; one graph: master 0.6 s, replica 19.9 s |
| **waits** | | | | |
| wait decisions by reason (VFOLDLOG): count (total, max, with the GIL held) | precommit 460 (51.43 s, max 252 ms, gil 0); precommit_early 11 (1.11 s, max 235 ms, gil 0); precommit_none 331 (0.00 s, max 0 ms, gil 0) | inline_none 802 (0.00 s, max 0 ms, gil 802) | none | none |
| VSTATS pc_ counters at the end | decisions 802, waited 471, inline 0, none 18328, pc_gil 0 | decisions 0, waited 0, inline 802, none 0, pc_gil 0 | decisions 0, waited 0, inline 0, none 0, pc_gil 0 | decisions 0, waited 0, inline 0, none 0, pc_gil 0 |
| inline decisions above S | – | 562 of 802 inline decisions were above S (a concurrent writer would have waited 128.2 s in all, max 250 ms) | – | – |
| **after the drain** | | | | |
| V nodes; index live entries | 1,000,000 V nodes; main live 1,000,000; frozen 0, W 0 | 1,000,000 V nodes; main live 1,000,000; frozen 0, W 0 | 1,000,000 V nodes (RediSearch's index: no VIDS) | 1,000,000 V nodes (RediSearch's index: no VIDS) |
| index ids (VIDS fingerprint of main) | 1,000,000 ids; sum 503,979,392,000; xor be0b70b0100a75fd | 1,000,000 ids; sum 503,979,392,000; xor be0b70b0100a75fd | – | – |
| recall@40 / recall@10 at k 40, 1,000 queries | 0.9365 / 0.9719 (p99 0.39 ms, graphs 1.0) | 0.9371 / 0.9719 (p99 0.42 ms, graphs 1.0) | 0.9009 / 0.9541 (p99 0.62 ms, graphs 0.0) | 0.9009 / 0.9541 (p99 0.37 ms, graphs 0.0) |
| top 40 of 200 queries, master against replica | – | 54 of 200 differ as sets; same order 136; top 10 in the same order 185; overlap mean 0.9891, min 0.8750 | – | 0 of 200 differ as sets; same order 200; top 10 in the same order 200; overlap mean 1.0000, min 1.0000 |
| **memory and the master's load** | | | | |
| RSS peak, MiB | 5,390 | 1,580 | 4,930 | 1,835 |
| both together, peak MiB | – | 6,174 (watchdog tripped: False) | – | 5,716 (watchdog tripped: False) |
| vector writes: p50 / p99 / p99.9 / max ms (n) | 147.0 / 387.5 / 17,323.5 / 23,485.2 (802) | – | 358.2 / 458.1 / 38,247.0 / 41,148.6 (802) | – |
| big writes, client latency | 15.79 s, 23.49 s | – | 37.53 s, 41.15 s | – |
| N (no vector, same graph): p50 / p99 / max ms (n) | 0.3 / 239.7 / 14,091.6 (9,162) | – | 58.5 / 396.8 / 33,120.4 (1,836) | – |
| O (no vector, second graph): p50 / p99 / max ms (n) | 0.3 / 1.6 / 26.3 (9,164) | – | 0.1 / 333.2 / 32,502.9 (17,626) | – |
| load time | 183.3 s | – | 352.8 s | – |
