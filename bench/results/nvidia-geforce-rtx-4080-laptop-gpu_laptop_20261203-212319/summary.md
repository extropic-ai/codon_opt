# Benchmark summary: nvidia-geforce-rtx-4080-laptop-gpu_laptop_20261203-212319

GPU: NVIDIA GeForce RTX 4080 Laptop GPU (driver 580.196.07), power limit 150.0 W, idle 24.3 W.
CPU: 13th Gen Intel(R) Core(TM) i9-13900HX; RAPL package energy not readable.

Per-chain columns divide by the number of chains run in parallel in one call. Energies are
for the whole device (idle power included) unless marked above idle.

| algorithm | chains | time/call | time/chain | mean power | util | energy/call | energy/chain | energy/chain above idle | host CPU energy/chain | score mean ± std (best) | matches paper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| potts | 1 | 350 µs | 350 µs | 39.1 W | 58% | 13.7 mJ | 13.7 mJ | 5.21 mJ | n/a | 234.4 ± 0.0 (234.4) | yes |
| potts | 8 | 372 µs | 46.5 µs | 47.3 W | 58% | 17.6 mJ | 2.2 mJ | 1.06 mJ | n/a | 234.6 ± 0.2 (234.2) | yes |
| potts | 64 | 1.05 ms | 16.4 µs | 72.8 W | 53% | 76.5 mJ | 1.19 mJ | 791 µJ | n/a | 234.6 ± 0.3 (234.2) | yes |
| potts | 512 | 4.86 ms | 9.5 µs | 107.3 W | 81% | 522 mJ | 1.02 mJ | 786 µJ | n/a | 234.6 ± 0.2 (234.0) | yes |
| potts | 4096 | 30.9 ms | 7.54 µs | 133.0 W | 96% | 4.11 J | 1 mJ | 814 µJ | n/a | 234.6 ± 0.2 (234.0) | yes |
| potts | 32768 | 252 ms | 7.68 µs | 141.1 W | 99% | 35.5 J | 1.08 mJ | 889 µJ | n/a | 234.6 ± 0.2 (233.8) | yes |
| ising | 1 | 363 ms | 363 ms | 42.4 W | 100% | 15.4 J | 15.4 J | 6.21 J | n/a | 241.4 ± 0.0 (241.4) | yes |
| ising | 8 | 565 ms | 70.6 ms | 48.5 W | 100% | 27.4 J | 3.42 J | 1.67 J | n/a | 243.0 ± 0.8 (241.8) | yes |
| ising | 64 | 1.03 s | 16.2 ms | 66.1 W | 100% | 68.4 J | 1.07 J | 667 mJ | n/a | 243.0 ± 0.9 (241.1) | yes |
| ising | 512 | 2.72 s | 5.31 ms | 120.0 W | 100% | 326 J | 637 mJ | 504 mJ | n/a | 243.0 ± 0.9 (240.9) | yes |
| ising | 4096 | 21.4 s | 5.21 ms | 160.6 W | 99% | 3.43e+03 J | 837 mJ | 702 mJ | n/a | 243.0 ± 0.9 (240.3) | yes |
| ising | 32768 | skipped_too_slow: predicted 171 s per run > --max-call-seconds 120 |
| ga | 1 | 47.5 ms | 47.5 ms | 93.8 W | 98% | 4.45 J | 4.45 J | 3.2 J | n/a | 234.6 ± 0.0 (234.6) | yes |
| ga | 8 | 174 ms | 21.8 ms | 153.2 W | 99% | 26.7 J | 3.34 J | 2.78 J | n/a | 234.7 ± 0.6 (234.1) | yes |
| ga | 64 | 1.88 s | 29.4 ms | 165.2 W | 100% | 311 J | 4.86 J | 4.09 J | n/a | 234.4 ± 0.4 (233.6) | yes |
| ga | 512 | 14.8 s | 28.9 ms | 157.4 W | 99% | 2.33e+03 J | 4.55 J | 3.8 J | n/a | 234.5 ± 0.4 (233.5) | yes |
| ga | 4096 | out_of_memory: JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 11.66GiB with allocator GPU_0_bfc on device 0. [executable_name='jit_run'] [tf-allocator-allocation-error=''] |

Full-load reference (float32 matrix products, n = 16384): 32.59 TFLOP/s, 5.05 pJ per FLOP measured, 4.25 pJ above idle.

Warnings:
- The GPU's energy counter disagreed with its sampled power in 30 of 30 windows (counter / sampled between 1.17 and 2.33); the affected configurations use sampled power x time instead (energy.gpu_source).
- GPU idle power moved from 24.3 W at the start to 9.0 W at the end. Each configuration subtracts the idle reading taken just before it, so this is information about the machine's stability, not an error in itself.
