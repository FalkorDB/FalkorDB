| | C | Cb | N | P | Pb |
|---|---|---|---|---|---|
| a write's own time (latency less its waits) p50 / p99 / max, ms | 89.6 / 154.5 / 804.0 | 94.0 / 161.1 / 196.1 | 91.9 / 113.9 / 132.3 | 95.3 / 184.1 / 641.2 | 94.8 / 177.8 / 205.5 |
| writes with a wait of 10 ms or more: the write before and after the wait | 20 writes; before the wait p50 63 ms; after it p50 89, p99 103 ms | 19 writes; before the wait p50 68 ms; after it p50 95, p99 104 ms | – | 299 writes; before the wait p50 66 ms; after it p50 91, p99 133 ms | 280 writes; before the wait p50 66 ms; after it p50 91, p99 115 ms |
| merger throughput during the load | 7,536 vectors/s (53 merges published during the load) | 7,404 vectors/s (54 merges published during the load) | 7,431 vectors/s (44 merges published during the load) | 7,070 vectors/s (61 merges published during the load) | 7,365 vectors/s (61 merges published during the load) |
| first write → one graph, s | 130.9 (load 121.8 + 9.1) | 133.6 (load 124.5 + 9.1) | 132.3 (load 93.5 + 38.8) | 137.5 (load 131.3 + 6.2) | 135.6 (load 128.7 + 6.8) |
| not yet in main at the last write (sampled) | 82,000 | 78,000 | 305,000 | 72,000 | 52,000 |
| share of the load's 1 s samples with entries not in main | above S 79%, above 3/4 of the cap 52%, above the cap 25% (121 samples) | above S 80%, above 3/4 of the cap 47%, above the cap 22% (123 samples) | above S 76%, above 3/4 of the cap 72%, above the cap 66% (93 samples) | above S 68%, above 3/4 of the cap 9%, above the cap 0% (130 samples) | above S 67%, above 3/4 of the cap 9%, above the cap 0% (128 samples) |
