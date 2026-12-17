# Benchmark summary: nvidia-b300-sxm6-ac_cluster-b-node1_20261204-153033

GPU: NVIDIA B300 SXM6 AC (driver 580.178.04), power limit 1100.0 W, idle 242.7 W with the benchmark process alive (188.3 W before it touched the GPU).
CPU: Intel(R) Xeon(R) 6776P; RAPL package energy not readable.

Per-chain columns divide by the number of chains run in parallel in one call. Energies are
for the whole device (idle power included) unless marked above idle.

| algorithm | chains | time/call | time/chain | mean power | util | energy/call | energy/chain | energy/chain above idle | host CPU energy/chain | score mean ± std (best) | matches paper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| potts | 1 | 335 µs | 335 µs | 246.3 W | 73% | 82.5 mJ | 82.5 mJ | 1.27 mJ | n/a | 234.9 ± 0.0 (234.9) | yes |
| potts | 8 | 367 µs | 45.9 µs | 254.2 W | 64% | 93.3 mJ | 11.7 mJ | 535 µJ | n/a | 234.6 ± 0.2 (234.2) | yes |
| potts | 64 | 490 µs | 7.65 µs | 300.2 W | 61% | 147 mJ | 2.3 mJ | 442 µJ | n/a | 234.5 ± 0.2 (234.2) | yes |
| potts | 512 | 989 µs | 1.93 µs | 468.2 W | 80% | 463 mJ | 904 µJ | 434 µJ | n/a | 234.5 ± 0.2 (234.0) | yes |
| potts | 4096 | 3.95 ms | 965 ns | 697.3 W | 92% | 2.76 J | 673 µJ | 437 µJ | n/a | 234.6 ± 0.2 (234.0) | yes |
| potts | 32768 | 26.6 ms | 813 ns | 818.0 W | 99% | 21.8 J | 665 µJ | 465 µJ | n/a | 234.6 ± 0.2 (233.8) | yes |
| ising | 1 | 493 ms | 493 ms | 245.7 W | 100% | 121 J | 121 J | 195 mJ | n/a | 242.1 ± 0.0 (242.1) | yes |
| ising | 8 | 494 ms | 61.7 ms | 257.0 W | 99% | 127 J | 15.9 J | 869 mJ | n/a | 243.5 ± 1.0 (241.6) | yes |
| ising | 64 | 1.02 s | 16 ms | 279.6 W | 98% | 287 J | 4.48 J | 594 mJ | n/a | 243.0 ± 0.9 (241.2) | yes |
| ising | 512 | 1.67 s | 3.26 ms | 385.5 W | 99% | 644 J | 1.26 J | 466 mJ | n/a | 243.0 ± 0.9 (240.2) | yes |
| ising | 4096 | 7.47 s | 1.82 ms | 542.9 W | 99% | 4.06 kJ | 990 mJ | 544 mJ | n/a | 243.0 ± 0.9 (240.3) | yes |
| ising | 32768 | 50.7 s | 1.55 ms | 650.7 W | 100% | 33 kJ | 1.01 J | 625 mJ | n/a | 243.0 ± 0.9 (239.9) | yes |
| ga | 1 | 50.2 ms | 50.2 ms | 329.9 W | 98% | 16.6 J | 16.6 J | 4.2 J | n/a | 234.4 ± 0.0 (234.4) | yes |
| ga | 8 | 103 ms | 12.9 ms | 476.3 W | 99% | 49 J | 6.12 J | 2.98 J | n/a | 234.4 ± 0.3 (233.9) | yes |
| ga | 64 | 584 ms | 9.12 ms | 647.0 W | 100% | 378 J | 5.9 J | 3.67 J | n/a | 234.5 ± 0.4 (233.7) | yes |
| ga | 512 | 3.73 s | 7.29 ms | 714.0 W | 99% | 2.67 kJ | 5.21 J | 3.4 J | n/a | 234.5 ± 0.4 (233.5) | yes |
| ga | 4096 | 30.2 s | 7.38 ms | 721.1 W | 100% | 21.8 kJ | 5.32 J | 3.49 J | n/a | 234.5 ± 0.4 (233.5) | yes |

Full-load reference (float32 matrix products, n = 16384): 693.48 TFLOP/s, 1.57 pJ per FLOP measured, 1.22 pJ above idle; relative error of the product 2.9e-04.

Warnings:
- The working tree differs from the recorded commit (or git was unavailable); see code.diff.
