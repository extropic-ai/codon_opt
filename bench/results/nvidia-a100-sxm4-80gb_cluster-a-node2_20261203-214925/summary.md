# Benchmark summary: nvidia-a100-sxm4-80gb_cluster-a-node2_20261203-214925

GPU: NVIDIA A100-SXM4-80GB (driver 570.195.03), power limit 400.0 W, idle 68.5 W.
CPU: AMD EPYC 7742 64-Core Processor; RAPL package energy not readable.

Per-chain columns divide by the number of chains run in parallel in one call. Energies are
for the whole device (idle power included) unless marked above idle.

| algorithm | chains | time/call | time/chain | mean power | util | energy/call | energy/chain | energy/chain above idle | host CPU energy/chain | score mean ± std (best) | matches paper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| potts | 1 | 620 µs | 620 µs | 89.0 W | 50% | 55.2 mJ | 55.2 mJ | 12.8 mJ | n/a | 234.9 ± 0.0 (234.9) | yes |
| potts | 8 | 634 µs | 79.3 µs | 93.7 W | 49% | 59.4 mJ | 7.43 mJ | 2 mJ | n/a | 234.7 ± 0.2 (234.4) | yes |
| potts | 64 | 902 µs | 14.1 µs | 125.0 W | 55% | 113 mJ | 1.76 mJ | 807 µJ | n/a | 234.5 ± 0.2 (234.1) | yes |
| potts | 512 | 2.86 ms | 5.58 µs | 191.4 W | 83% | 547 mJ | 1.07 mJ | 689 µJ | n/a | 234.6 ± 0.2 (234.0) | yes |
| potts | 4096 | 15.3 ms | 3.75 µs | 240.1 W | 95% | 3.68 J | 900 µJ | 644 µJ | n/a | 234.5 ± 0.2 (234.0) | yes |
| potts | 32768 | 118 ms | 3.59 µs | 255.3 W | 99% | 30 J | 917 µJ | 668 µJ | n/a | 234.6 ± 0.2 (233.9) | yes |
| ising | 1 | 530 ms | 530 ms | 94.8 W | 100% | 50.2 J | 50.2 J | 13.9 J | n/a | 243.1 ± 0.0 (243.1) | yes |
| ising | 8 | 695 ms | 86.8 ms | 101.5 W | 100% | 70.5 J | 8.81 J | 2.91 J | n/a | 243.1 ± 0.5 (242.0) | yes |
| ising | 64 | 1.57 s | 24.5 ms | 115.4 W | 100% | 181 J | 2.83 J | 1.16 J | n/a | 243.0 ± 0.8 (241.4) | yes |
| ising | 512 | 3.24 s | 6.34 ms | 175.2 W | 99% | 569 J | 1.11 J | 674 mJ | n/a | 243.0 ± 0.9 (240.6) | yes |
| ising | 4096 | 17.2 s | 4.19 ms | 244.1 W | 99% | 4.19e+03 J | 1.02 J | 734 mJ | n/a | 243.0 ± 0.9 (240.5) | yes |
| ising | 32768 | skipped_too_slow: predicted 137 s per run > --max-call-seconds 120 |
| ga | 1 | 67.9 ms | 67.9 ms | 138.7 W | 99% | 9.41 J | 9.41 J | 4.69 J | n/a | 233.8 ± 0.0 (233.8) | yes |
| ga | 8 | 175 ms | 21.8 ms | 241.5 W | 100% | 42.2 J | 5.27 J | 3.78 J | n/a | 234.6 ± 0.3 (234.1) | yes |
| ga | 64 | 1.09 s | 17 ms | 304.2 W | 100% | 331 J | 5.17 J | 3.99 J | n/a | 234.4 ± 0.4 (233.9) | yes |
| ga | 512 | 8.07 s | 15.8 ms | 314.3 W | 99% | 2.54e+03 J | 4.96 J | 3.86 J | n/a | 234.5 ± 0.4 (233.6) | yes |
| ga | 4096 | 65.4 s | 16 ms | 327.8 W | 100% | 2.14e+04 J | 5.23 J | 4.09 J | n/a | 234.5 ± 0.4 (233.5) | yes |

Full-load reference (float32 matrix products, n = 16384): 127.13 TFLOP/s, 3.13 pJ per FLOP measured, 2.58 pJ above idle.

Warnings:
- none
