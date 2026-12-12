| | G1 (K=1, per graph) | S4_1 (K=1, pool 4) |
|---|---|---|
| load time, s (first write → last write) | 126.1 | 104.5 |
| reads in the load, p50 / p99 / p99.9 / max ms | all 0.49 / 0.92 / 1.22 / 49.1<br>g0 0.49 / 0.92 / 1.22 / 49.1 | all 0.51 / 0.95 / 1.51 / 20.3<br>g0 0.51 / 0.95 / 1.51 / 20.3 |
| graphs per read in the load: mean; most (process-wide; 32 = 32+) | 3.14; 4 | 3.09; 4 |
| writes at the client, p50 / p99 / max ms | all 103 / 231 / 240<br>g0 103 / 231 / 240 | all 103 / 151 / 178<br>g0 103 / 151 / 178 |
| pre-commit waits: count, total s, max ms (wq rows) | all 548, 35.35 s, 151<br>g0 548, 35.35 s, 151 | all 155, 4.13 s, 69<br>g0 155, 4.13 s, 69 |
| VSTATS pc_waited, pc_ns s, pc_ns_max ms (pooled, in the load) | 548, 35.35 s, 151 | 155, 4.13 s, 69 |
| 1 s samples with the backlog over the cap (per graph; any) | g0 0, any 0 | g0 0, any 0 |
| backlog peak (entries not in main), per graph | g0 72,000 | g0 54,000 |
| merge: vectors into main per s, all graphs (to the last merge; in the load) | 7,547; 7,359 | 9,228; 9,167 |
| merges published; merge CPU s / wall s | 63; 230 / 129 | 104; 265 / 100 |
| last write → every graph one main, s | 6.4 | 3.9 |
| folds: count; push → publish p50 / p99 / max ms | 937; 58 / 85 / 93 | 896; 50 / 90 / 103 |
| folds: wait in the pool's queue p50 / p99 / max ms | – | 0.1 / 2.5 / 3.5 |
| process CPU in the load, cores: mean / max (1 s) | 3.68 / 4.37 | 4.65 / 5.81 |
| build threads busy: mean in the load; most at one instant | 1.94; 3 | 2.58; 4 |
| build threads alive (1 s samples): mean / max; most ever | 2.4 / 3; 3 | 4.0 / 4; 4 |
| OS threads in the process: at start; max | 23; 82 | 22; 89 |
| load average (1 min): mean in the load; max | 6.6; 8.8 | 5.3; 5.7 |
| PING p50 / p99 / max ms | 0.14 / 0.26 / 2.9 | 0.15 / 0.35 / 2.4 |
| peak RSS MiB (1 s samples) | 1,716 | 1,722 |
| recall@40 (200 q) per graph; ids match | g0 0.9431; all | g0 0.9437; all |

| | G2 (K=2, per graph) | G2b (K=2, per graph) | S4_2 (K=2, pool 4) | S4_2b (K=2, pool 4) | S2_2 (K=2, pool 2) | S1_2 (K=2, pool 1) |
|---|---|---|---|---|---|---|
| load time, s (first write → last write) | 71.9 | 73.2 | 74.2 | 72.5 | 114.9 | 155.7 |
| reads in the load, p50 / p99 / p99.9 / max ms | all 0.78 / 1.88 / 5.50 / 64.1<br>g0 0.79 / 1.87 / 5.55 / 60.6<br>g1 0.77 / 1.89 / 5.43 / 64.1 | all 0.78 / 2.03 / 6.49 / 23.9<br>g0 0.80 / 2.06 / 6.57 / 23.1<br>g1 0.77 / 2.00 / 6.38 / 23.9 | all 0.77 / 1.18 / 3.83 / 21.1<br>g0 0.78 / 1.18 / 3.84 / 20.8<br>g1 0.76 / 1.17 / 3.78 / 21.1 | all 0.77 / 1.16 / 3.46 / 21.0<br>g0 0.78 / 1.17 / 3.48 / 21.0<br>g1 0.77 / 1.16 / 3.41 / 20.6 | all 0.57 / 0.90 / 1.21 / 16.8<br>g0 0.58 / 0.90 / 1.20 / 16.5<br>g1 0.57 / 0.89 / 1.21 / 16.8 | all 0.51 / 0.95 / 1.24 / 8.1<br>g0 0.52 / 0.96 / 1.25 / 8.1<br>g1 0.51 / 0.95 / 1.24 / 7.9 |
| graphs per read in the load: mean; most (process-wide; 32 = 32+) | 2.99; 5 | 2.96; 4 | 3.00; 4 | 2.99; 4 | 3.07; 4 | 3.94; 8 |
| writes at the client, p50 / p99 / max ms | all 125 / 253 / 300<br>g0 126 / 257 / 293<br>g1 123 / 238 / 300 | all 128 / 254 / 267<br>g0 129 / 255 / 267<br>g1 127 / 252 / 257 | all 127 / 258 / 297<br>g0 128 / 264 / 297<br>g1 126 / 252 / 271 | all 124 / 253 / 278<br>g0 125 / 252 / 278<br>g1 123 / 255 / 267 | all 228 / 357 / 385<br>g0 232 / 357 / 385<br>g1 224 / 355 / 382 | all 339 / 356 / 367<br>g0 339 / 357 / 367<br>g1 339 / 355 / 363 |
| pre-commit waits: count, total s, max ms (wq rows) | all 361, 19.72 s, 140<br>g0 196, 11.26 s, 140<br>g1 165, 8.46 s, 133 | all 365, 21.09 s, 140<br>g0 199, 11.83 s, 140<br>g1 166, 9.26 s, 133 | all 403, 26.24 s, 163<br>g0 214, 14.77 s, 163<br>g1 189, 11.48 s, 156 | all 409, 26.04 s, 162<br>g0 214, 13.79 s, 155<br>g1 195, 12.25 s, 162 | all 862, 132.53 s, 252<br>g0 432, 67.60 s, 252<br>g1 430, 64.93 s, 252 | all 936, 220.05 s, 253<br>g0 468, 110.06 s, 253<br>g1 468, 109.99 s, 253 |
| VSTATS pc_waited, pc_ns s, pc_ns_max ms (pooled, in the load) | 361, 19.72 s, 140 | 365, 21.09 s, 140 | 403, 26.24 s, 163 | 409, 26.04 s, 162 | 862, 132.53 s, 252 | 936, 220.05 s, 253 |
| 1 s samples with the backlog over the cap (per graph; any) | g0 0, g1 0, any 0 | g0 0, g1 0, any 0 | g0 0, g1 0, any 0 | g0 0, g1 0, any 0 | g0 29, g1 23, any 51 | g0 189, g1 185, any 189 |
| backlog peak (entries not in main), per graph | g0 51,000, g1 46,000 | g0 49,000, g1 50,000 | g0 52,000, g1 50,000 | g0 51,000, g1 51,000 | g0 82,000, g1 77,000 | g0 226,000, g1 221,000 |
| merge: vectors into main per s, all graphs (to the last merge; in the load) | 13,097; 13,177 | 12,873; 12,733 | 12,884; 12,928 | 13,056; 12,778 | 8,081; 7,717 | 4,238; 3,711 |
| merges published; merge CPU s / wall s | 92; 256 / 144 | 92; 259 / 145 | 93; 247 / 143 | 91; 246 / 143 | 39; 204 / 244 | 24; 192 / 469 |
| last write → every graph one main, s | 4.5 | 4.6 | 3.5 | 4.1 | 8.9 | 80.3 |
| folds: count; push → publish p50 / p99 / max ms | 908; 69 / 115 / 185 | 908; 72 / 118 / 137 | 907; 66 / 107 / 124 | 909; 65 / 104 / 116 | 961; 63 / 92 / 97 | 955; 72 / 238 / 406 |
| folds: wait in the pool's queue p50 / p99 / max ms | – | – | 0.5 / 2.9 / 3.5 | 0.6 / 2.8 / 3.5 | 1.1 / 3.3 / 4.2 | 2.0 / 122.5 / 211.5 |
| process CPU in the load, cores: mean / max (1 s) | 7.46 / 8.31 | 7.42 / 8.17 | 7.17 / 7.99 | 7.20 / 7.93 | 4.49 / 5.72 | 3.22 / 4.49 |
| build threads busy: mean in the load; most at one instant | 3.98; 6 | 3.98; 6 | 3.67; 4 | 3.70; 4 | 1.97; 2 | 1.00; 1 |
| build threads alive (1 s samples): mean / max; most ever | 5.1 / 6; 6 | 5.2 / 6; 6 | 4.0 / 4; 4 | 4.0 / 4; 4 | 2.0 / 2; 2 | 1.0 / 1; 1 |
| OS threads in the process: at start; max | 23; 76 | 23; 67 | 23; 72 | 23; 79 | 23; 70 | 23; 71 |
| load average (1 min): mean in the load; max | 6.4; 10.4 | 8.9; 13.0 | 8.5; 8.7 | 9.6; 12.3 | 11.4; 18.5 | 10.4; 20.3 |
| PING p50 / p99 / max ms | 0.17 / 1.40 / 23.9 | 0.16 / 1.28 / 4.2 | 0.16 / 1.18 / 4.6 | 0.15 / 0.87 / 3.2 | 0.14 / 0.25 / 2.8 | 0.14 / 0.26 / 5.5 |
| peak RSS MiB (1 s samples) | 1,622 | 1,615 | 1,627 | 1,634 | 1,619 | 1,603 |
| recall@40 (200 q) per graph; ids match | g0 0.9534, g1 0.9517; all | g0 0.9556, g1 0.9526; all | g0 0.9556, g1 0.9530; all | g0 0.9530, g1 0.9524; all | g0 0.9561, g1 0.9532; all | g0 0.9586, g1 0.9532; all |

| | G4 (K=4, per graph) | G4b (K=4, per graph) | S4_4 (K=4, pool 4) | S4_4b (K=4, pool 4) | S6_4 (K=4, pool 6) | S8_4 (K=4, pool 8) | S12_4 (K=4, pool 12) |
|---|---|---|---|---|---|---|---|
| load time, s (first write → last write) | 54.0 | 53.5 | 66.4 | 63.3 | 56.3 | 54.2 | 50.5 |
| reads in the load, p50 / p99 / p99.9 / max ms | all 0.80 / 7.12 / 19.97 / 79.9<br>g0 0.80 / 7.11 / 19.83 / 79.9<br>g1 0.82 / 7.17 / 19.76 / 70.9<br>g2 0.79 / 7.13 / 21.63 / 72.9<br>g3 0.80 / 7.02 / 18.75 / 74.5 | all 0.73 / 6.72 / 21.23 / 95.6<br>g0 0.74 / 6.58 / 19.49 / 66.2<br>g1 0.73 / 6.82 / 22.76 / 95.6<br>g2 0.73 / 6.70 / 19.11 / 84.0<br>g3 0.73 / 6.82 / 21.47 / 72.4 | all 0.83 / 2.45 / 6.39 / 51.7<br>g0 0.84 / 2.45 / 6.32 / 31.8<br>g1 0.84 / 2.46 / 6.22 / 26.2<br>g2 0.83 / 2.47 / 6.39 / 51.7<br>g3 0.82 / 2.43 / 6.68 / 45.7 | all 0.80 / 2.30 / 5.46 / 50.3<br>g0 0.80 / 2.35 / 5.44 / 27.9<br>g1 0.81 / 2.28 / 5.53 / 50.3<br>g2 0.80 / 2.29 / 5.42 / 27.4<br>g3 0.79 / 2.31 / 5.41 / 43.9 | all 1.01 / 5.09 / 19.51 / 106.7<br>g0 1.01 / 5.03 / 21.13 / 106.7<br>g1 1.01 / 5.09 / 19.97 / 60.7<br>g2 1.01 / 5.14 / 18.43 / 80.9<br>g3 1.00 / 5.03 / 18.82 / 66.7 | all 1.22 / 9.33 / 25.27 / 113.4<br>g0 1.22 / 9.41 / 25.13 / 104.5<br>g1 1.24 / 9.37 / 24.85 / 107.6<br>g2 1.22 / 9.27 / 25.40 / 93.7<br>g3 1.21 / 9.27 / 24.47 / 113.4 | all 1.06 / 9.16 / 20.77 / 127.1<br>g0 1.08 / 9.22 / 20.99 / 107.5<br>g1 1.06 / 9.09 / 20.54 / 127.1<br>g2 1.06 / 9.18 / 20.35 / 71.0<br>g3 1.04 / 9.16 / 20.28 / 106.7 |
| graphs per read in the load: mean; most (process-wide; 32 = 32+) | 2.60; 14 | 2.51; 12 | 3.02; 5 | 3.00; 5 | 2.96; 9 | 3.00; 12 | 3.16; 14 |
| writes at the client, p50 / p99 / max ms | all 175 / 463 / 509<br>g0 188 / 468 / 509<br>g1 175 / 438 / 485<br>g2 170 / 456 / 484<br>g3 180 / 476 / 504 | all 183 / 472 / 632<br>g0 192 / 449 / 592<br>g1 185 / 455 / 570<br>g2 179 / 488 / 586<br>g3 179 / 437 / 632 | all 267 / 397 / 409<br>g0 269 / 398 / 407<br>g1 274 / 396 / 409<br>g2 263 / 396 / 409<br>g3 266 / 397 / 402 | all 252 / 398 / 415<br>g0 249 / 399 / 410<br>g1 253 / 404 / 415<br>g2 252 / 400 / 409<br>g3 249 / 390 / 398 | all 211 / 392 / 444<br>g0 210 / 398 / 416<br>g1 218 / 381 / 413<br>g2 212 / 394 / 444<br>g3 209 / 381 / 399 | all 204 / 389 / 443<br>g0 211 / 390 / 443<br>g1 197 / 389 / 409<br>g2 207 / 389 / 406<br>g3 194 / 376 / 420 | all 188 / 400 / 495<br>g0 188 / 397 / 409<br>g1 188 / 395 / 429<br>g2 179 / 420 / 495<br>g3 194 / 383 / 421 |
| pre-commit waits: count, total s, max ms (wq rows) | all 78, 3.98 s, 164<br>g0 36, 2.36 s, 164<br>g1 17, 0.76 s, 101<br>g2 19, 0.72 s, 80<br>g3 6, 0.14 s, 41 | all 64, 2.95 s, 126<br>g0 22, 1.18 s, 126<br>g1 11, 0.47 s, 78<br>g2 7, 0.10 s, 33<br>g3 24, 1.20 s, 116 | all 812, 131.93 s, 253<br>g0 203, 33.31 s, 253<br>g1 203, 33.61 s, 253<br>g2 203, 32.94 s, 252<br>g3 203, 32.07 s, 253 | all 794, 123.38 s, 253<br>g0 201, 30.50 s, 253<br>g1 198, 31.23 s, 252<br>g2 198, 30.95 s, 252<br>g3 197, 30.70 s, 253 | all 752, 101.31 s, 255<br>g0 188, 25.31 s, 255<br>g1 188, 24.94 s, 253<br>g2 193, 26.23 s, 253<br>g3 183, 24.83 s, 252 | all 668, 85.15 s, 252<br>g0 169, 21.91 s, 252<br>g1 168, 21.80 s, 252<br>g2 165, 21.17 s, 252<br>g3 166, 20.27 s, 251 | all 259, 25.40 s, 251<br>g0 63, 6.01 s, 216<br>g1 73, 7.27 s, 251<br>g2 56, 5.51 s, 247<br>g3 67, 6.60 s, 216 |
| VSTATS pc_waited, pc_ns s, pc_ns_max ms (pooled, in the load) | 78, 3.98 s, 164 | 64, 2.95 s, 126 | 812, 131.93 s, 253 | 794, 123.38 s, 253 | 752, 101.31 s, 255 | 668, 85.15 s, 252 | 259, 25.40 s, 251 |
| 1 s samples with the backlog over the cap (per graph; any) | g0 0, g1 0, g2 0, g3 0, any 0 | g0 0, g1 0, g2 0, g3 0, any 0 | g0 18, g1 17, g2 17, g3 15, any 26 | g0 13, g1 14, g2 13, g3 14, any 41 | g0 4, g1 4, g2 7, g3 3, any 17 | g0 2, g1 3, g2 2, g3 1, any 5 | g0 0, g1 1, g2 0, g3 0, any 1 |
| backlog peak (entries not in main), per graph | g0 53,000, g1 44,000, g2 43,000, g3 38,000 | g0 45,000, g1 41,000, g2 37,000, g3 48,000 | g0 80,000, g1 80,000, g2 80,000, g3 77,000 | g0 79,000, g1 80,000, g2 75,000, g3 75,000 | g0 71,000, g1 71,000, g2 71,000, g3 70,000 | g0 68,000, g1 69,000, g2 68,000, g3 68,000 | g0 59,000, g1 66,000, g2 65,000, g3 60,000 |
| merge: vectors into main per s, all graphs (to the last merge; in the load) | 16,794; 16,006 | 16,973; 16,268 | 12,989; 10,735 | 13,472; 11,974 | 15,648; 14,165 | 16,489; 14,299 | 17,569; 15,791 |
| merges published; merge CPU s / wall s | 152; 242 / 185 | 156; 239 / 181 | 41; 223 / 300 | 45; 219 / 290 | 52; 246 / 243 | 61; 259 / 225 | 120; 256 / 180 |
| last write → every graph one main, s | 5.6 | 5.6 | 10.6 | 11.0 | 7.7 | 6.7 | 6.4 |
| folds: count; push → publish p50 / p99 / max ms | 781; 57 / 753 / 1272 | 791; 57 / 630 / 1093 | 959; 97 / 171 / 224 | 955; 92 / 160 / 198 | 926; 116 / 267 / 475 | 864; 143 / 522 / 928 | 738; 138 / 974 / 1172 |
| folds: wait in the pool's queue p50 / p99 / max ms | – | – | 0.7 / 4.6 / 15.2 | 0.7 / 4.6 / 17.5 | 0.6 / 3.8 / 13.5 | 0.6 / 5.1 / 18.6 | 0.3 / 3.7 / 6.2 |
| process CPU in the load, cores: mean / max (1 s) | 8.87 / 9.37 | 8.89 / 9.32 | 8.31 / 8.81 | 8.52 / 9.15 | 8.91 / 9.32 | 8.91 / 9.35 | 9.08 / 9.46 |
| build threads busy: mean in the load; most at one instant | 6.69; 12 | 6.45; 12 | 3.99; 4 | 3.99; 4 | 5.90; 6 | 7.76; 8 | 10.47; 12 |
| build threads alive (1 s samples): mean / max; most ever | 9.3 / 12; 12 | 8.8 / 12; 12 | 4.0 / 4; 4 | 4.0 / 4; 4 | 6.0 / 6; 6 | 8.0 / 8; 8 | 12.0 / 12; 12 |
| OS threads in the process: at start; max | 25; 56 | 25; 59 | 25; 54 | 25; 54 | 25; 60 | 25; 63 | 25; 68 |
| load average (1 min): mean in the load; max | 22.1; 40.6 | 35.0; 43.1 | 31.1; 35.2 | 26.2; 29.5 | 38.1; 40.2 | 29.9; 45.5 | 20.3; 44.7 |
| PING p50 / p99 / max ms | 0.16 / 5.28 / 51.1 | 0.16 / 2.36 / 20.4 | 0.17 / 1.57 / 4.0 | 0.17 / 1.70 / 5.0 | 0.16 / 4.62 / 7.1 | 0.16 / 5.42 / 86.5 | 0.16 / 5.70 / 16.0 |
| peak RSS MiB (1 s samples) | 1,696 | 1,687 | 1,692 | 1,685 | 1,744 | 1,703 | 1,731 |
| recall@40 (200 q) per graph; ids match | g0 0.9663, g1 0.9661, g2 0.9640, g3 0.9678; all | g0 0.9672, g1 0.9655, g2 0.9660, g3 0.9682; all | g0 0.9694, g1 0.9671, g2 0.9635, g3 0.9685; all | g0 0.9691, g1 0.9689, g2 0.9659, g3 0.9660; all | g0 0.9712, g1 0.9663, g2 0.9665, g3 0.9685; all | g0 0.9696, g1 0.9654, g2 0.9666, g3 0.9684; all | g0 0.9665, g1 0.9656, g2 0.9661, g3 0.9697; all |
