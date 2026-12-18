# Benchmark summary: nvidia-rtx-pro-6000-blackwell-max-q-workstation-edition_cluster-a-node3_20261203-221128

GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (driver 580.178.04), power limit 300.0 W, idle 59.4 W.
CPU: AMD EPYC 9384X 32-Core Processor; RAPL package energy not readable.

Per-chain columns divide by the number of chains run in parallel in one call. Energies are
for the whole device (idle power included) unless marked above idle.

| algorithm | chains | time/call | time/chain | mean power | util | energy/call | energy/chain | energy/chain above idle | host CPU energy/chain | score mean ± std (best) | matches paper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| potts | 1 | 307 µs | 307 µs | 75.0 W | 57% | 23 mJ | 23 mJ | 4.8 mJ | n/a | 234.5 ± 0.0 (234.5) | yes |
| potts | 8 | 325 µs | 40.6 µs | 80.2 W | 54% | 26 mJ | 3.25 mJ | 840 µJ | n/a | 234.7 ± 0.2 (234.3) | yes |
| potts | 64 | 507 µs | 7.92 µs | 128.8 W | 62% | 65.3 mJ | 1.02 mJ | 547 µJ | n/a | 234.5 ± 0.3 (234.1) | yes |
| potts | 512 | 2 ms | 3.91 µs | 206.8 W | 77% | 414 mJ | 809 µJ | 575 µJ | n/a | 234.5 ± 0.2 (234.0) | yes |
| potts | 4096 | 12.7 ms | 3.11 µs | 271.3 W | 94% | 3.46 J | 844 µJ | 656 µJ | n/a | 234.5 ± 0.2 (233.9) | yes |
| potts | 32768 | 94.7 ms | 2.89 µs | 300.3 W | 99% | 28.4 J | 867 µJ | 689 µJ | n/a | 234.5 ± 0.2 (233.8) | yes |
| ising | 1 | 411 ms | 411 ms | 84.4 W | 100% | 34.7 J | 34.7 J | 9.12 J | n/a | 243.3 ± 0.0 (243.3) | yes |
| ising | 8 | 820 ms | 103 ms | 88.7 W | 97% | 72.8 J | 9.1 J | 2.88 J | n/a | 243.1 ± 0.6 (242.0) | yes |
| ising | 64 | 856 ms | 13.4 ms | 105.8 W | 97% | 90.6 J | 1.42 J | 605 mJ | n/a | 242.8 ± 0.9 (241.2) | yes |
| ising | 512 | 1.78 s | 3.47 ms | 214.8 W | 99% | 382 J | 745 mJ | 536 mJ | n/a | 243.0 ± 0.9 (240.7) | yes |
| ising | 4096 | 16.3 s | 3.97 ms | 266.4 W | 99% | 4.33e+03 J | 1.06 J | 808 mJ | n/a | 243.0 ± 0.9 (240.1) | yes |
| ising | 32768 | skipped_too_slow: predicted 130 s per run > --max-call-seconds 120 |
| ga | 1 | 44 ms | 44 ms | 157.3 W | 98% | 6.92 J | 6.92 J | 4.13 J | n/a | 235.9 ± 0.0 (235.9) | yes |
| ga | 8 | 85.5 ms | 10.7 ms | 243.7 W | 98% | 20.8 J | 2.6 J | 1.95 J | n/a | 234.8 ± 0.8 (233.8) | yes |
| ga | 64 | 520 ms | 8.12 ms | 300.2 W | 100% | 156 J | 2.44 J | 1.93 J | n/a | 234.5 ± 0.3 (233.7) | yes |
| ga | 512 | 4.64 s | 9.06 ms | 299.1 W | 98% | 1.39e+03 J | 2.71 J | 2.12 J | n/a | 234.5 ± 0.4 (233.6) | yes |
| ga | 4096 | 42.9 s | 10.5 ms | 299.8 W | 100% | 1.29e+04 J | 3.14 J | 2.42 J | n/a | 234.5 ± 0.4 (233.5) | yes |

Full-load reference (float32 matrix products, n = 16384): 120.91 TFLOP/s, 2.48 pJ per FLOP measured, 1.93 pJ above idle.

Warnings:
- none
