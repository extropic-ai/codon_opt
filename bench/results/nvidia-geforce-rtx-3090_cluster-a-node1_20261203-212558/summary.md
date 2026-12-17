# Benchmark summary: nvidia-geforce-rtx-3090_cluster-a-node1_20261203-212558

GPU: NVIDIA GeForce RTX 3090 (driver 570.195.03), power limit 370.0 W, idle 108.3 W.
CPU: AMD Ryzen Threadripper PRO 5965WX 24-Cores; RAPL package energy not readable.

Per-chain columns divide by the number of chains run in parallel in one call. Energies are
for the whole device (idle power included) unless marked above idle.

| algorithm | chains | time/call | time/chain | mean power | util | energy/call | energy/chain | energy/chain above idle | host CPU energy/chain | score mean ± std (best) | matches paper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| potts | 1 | 357 µs | 357 µs | 118.2 W | 67% | 42.2 mJ | 42.2 mJ | 3.33 mJ | n/a | 234.3 ± 0.0 (234.3) | yes |
| potts | 8 | 380 µs | 47.5 µs | 131.5 W | 69% | 49.9 mJ | 6.24 mJ | 1.03 mJ | n/a | 234.4 ± 0.2 (234.2) | yes |
| potts | 64 | 779 µs | 12.2 µs | 186.7 W | 68% | 146 mJ | 2.27 mJ | 928 µJ | n/a | 234.5 ± 0.2 (234.1) | yes |
| potts | 512 | 2.93 ms | 5.72 µs | 276.4 W | 88% | 809 mJ | 1.58 mJ | 942 µJ | n/a | 234.6 ± 0.2 (234.0) | yes |
| potts | 4096 | 28 ms | 6.83 µs | 366.1 W | 96% | 10.2 J | 2.5 mJ | 1.72 mJ | n/a | 234.6 ± 0.2 (233.9) | yes |
| potts | 32768 | 225 ms | 6.88 µs | 368.7 W | 100% | 83.1 J | 2.54 mJ | 1.73 mJ | n/a | 234.6 ± 0.2 (233.9) | yes |
| ising | 1 | 375 ms | 375 ms | 162.8 W | 100% | 61 J | 61 J | 17.1 J | n/a | 243.4 ± 0.0 (243.4) | yes |
| ising | 8 | 554 ms | 69.2 ms | 175.1 W | 100% | 97 J | 12.1 J | 4.14 J | n/a | 243.0 ± 0.7 (241.6) | yes |
| ising | 64 | 979 ms | 15.3 ms | 213.7 W | 100% | 209 J | 3.27 J | 1.51 J | n/a | 243.0 ± 0.9 (240.9) | yes |
| ising | 512 | 2.65 s | 5.18 ms | 364.0 W | 100% | 966 J | 1.89 J | 1.28 J | n/a | 243.0 ± 0.9 (240.3) | yes |
| ising | 4096 | 17.7 s | 4.31 ms | 368.3 W | 99% | 6.51e+03 J | 1.59 J | 1.07 J | n/a | 243.0 ± 0.9 (240.3) | yes |
| ising | 32768 | skipped_too_slow: predicted 141 s per run > --max-call-seconds 120 |
| ga | 1 | 49.8 ms | 49.8 ms | 279.8 W | 98% | 13.9 J | 13.9 J | 7.87 J | n/a | 234.3 ± 0.0 (234.3) | yes |
| ga | 8 | 190 ms | 23.8 ms | 367.5 W | 99% | 69.8 J | 8.73 J | 5.91 J | n/a | 234.6 ± 0.8 (233.9) | yes |
| ga | 64 | 1.31 s | 20.5 ms | 368.9 W | 100% | 484 J | 7.56 J | 5.09 J | n/a | 234.5 ± 0.4 (233.7) | yes |
| ga | 512 | 11.4 s | 22.3 ms | 367.8 W | 97% | 4.2e+03 J | 8.2 J | 5.47 J | n/a | 234.5 ± 0.4 (233.6) | yes |
| ga | 4096 | 92.1 s | 22.5 ms | 363.6 W | 100% | 3.35e+04 J | 8.17 J | 5.29 J | n/a | 234.5 ± 0.4 (233.5) | yes |

Full-load reference (float32 matrix products, n = 16384): 37.11 TFLOP/s, 9.89 pJ per FLOP measured, 6.52 pJ above idle.

Warnings:
- none
