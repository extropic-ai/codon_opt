# CPU baseline: cpu_13th-gen-intel-r-core-tm-i9-13900hx_laptop_20261217-123830

CPU: 13th Gen Intel(R) Core(TM) i9-13900HX (32 logical cores); cc (Ubuntu 15.2.0-16ubuntu1) 15.2.0, flags `-O3 -march=native -ffast-math -fopenmp`.
RAPL package energy: read.

Potts annealing, 512 chains: score 234.6 ± 0.2 (best 234.0); matches paper: yes. Dynamic-programming solution: score 233.48.

Medians over the measurement windows. Time per run is per thread; energy is the CPU package (cores, caches, integrated graphics; no memory, no rest of the machine).

| workload | threads | time/run | runs/s | mean power | idle power | energy/run | energy/run above idle |
|---|---|---|---|---|---|---|---|
| Potts annealing run | 1 | 161 µs | 6223 | 56.1 W | 17.1 W | 9 mJ | 6.24 mJ |
| Potts annealing run | 32 | 408 µs | 7.843e+04 | 134.6 W | 17.6 W | 1.72 mJ | 1.49 mJ |
| dynamic programming | 1 | 25.9 µs | 3.867e+04 | 52.6 W | 15.7 W | 1.36 mJ | 937 µJ |
| dynamic programming | 32 | 65.7 µs | 4.872e+05 | 133.4 W | 17.1 W | 274 µJ | 237 µJ |
