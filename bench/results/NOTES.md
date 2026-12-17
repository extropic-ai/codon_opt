# Notes on the runs in this directory

Host names, user names, home-directory paths, GPU UUIDs and serial numbers, PCI bus
identifiers and job identifiers have been removed or replaced by neutral names in the
published copy (`cluster-a-node1` to `cluster-a-node3` are three nodes of one GPU cluster,
`cluster-b-node1` is a node of another, `laptop` is a laptop). The measurements are unchanged.
`results.json` records the commit of the working repository that the script was run from
(`code.commit`); those commits are not part of this repository.

## The four GPU runs of 2026-12-03

These runs were made with an earlier version of `gpu_energy_benchmark.py` (commit `152652a` of
the working repository, clean tree, default options) to test the benchmark on real GPUs. That
version differs from the one in this repository only in what it reports (the fields mentioned
below), not in the code that is timed:

| Directory | Where | How |
|---|---|---|
| `nvidia-geforce-rtx-3090_cluster-a-node1_…` | cluster A, node 1 | SLURM job, 1 GPU, 2 CPUs |
| `nvidia-a100-sxm4-80gb_cluster-a-node2_…` | cluster A, node 2 | SLURM job, 1 GPU, 2 CPUs |
| `nvidia-rtx-pro-6000-blackwell-max-q-workstation-edition_cluster-a-node3_…` | cluster A, node 3 | SLURM job, 1 GPU, 2 CPUs |
| `nvidia-geforce-rtx-4080-laptop-gpu_laptop_…` | a laptop | run directly |

Other users' jobs were running on the cluster nodes' CPUs, and on other GPUs of node 2, during
the runs; each run had its own GPU to itself. CPU package energy (RAPL) was not readable on
any of the machines, so the host CPU columns are empty.

Things to know when reading them:

- **The laptop GPU's energy counter is wrong.** It rose 1.2 to 2.3 times faster than the
  sampled power in every window (and about 80 times faster when polled at 100 Hz with the GPU
  idle), so that run's energies are mean sampled power × time (`energy.gpu_source`). On the
  three cluster GPUs the counter agreed with the sampled power within 10% in every window.
- **"Idle" is with a CUDA context open.** Before the benchmark started, `nvidia-smi` showed
  between 18 and 28 W on the RTX 3090 (28 W in that run's `nvidia-smi.txt`); with the
  benchmark process alive but not computing it drew 108 W.
  Later versions of the script record the draw before JAX starts as `idle_before_jax`; these
  four runs do not have that field.
- **The matrix-product reference used TF32 arithmetic.** These runs predate the
  `relative_rms_error_vs_float64` field. In a separate check on the same day, whose output is not among these files, JAX's `float32`
  product had a relative error of 2.9e-4 against a `float64` product on the RTX 3090, the A100
  and the laptop GPU (true single precision gives about 1e-7); the RTX PRO 6000 was not
  checked.
- **The laptop GPU did not run at its default power limit.** Its `nvidia-smi-q.txt` shows a
  current limit of 150 W against a default of 80 W (maximum 175 W); the three cluster GPUs ran
  at their defaults.
- The Ising sweep stopped at 4096 chains on all four GPUs because one run at 32768 chains was
  predicted to exceed `--max-call-seconds` (120 s), and the GA ran out of memory at 4096
  chains on the laptop's 12 GB.

## The B300 run of 2026-12-04

`nvidia-b300-sxm6-ac_cluster-b-node1_20261204-153033` was made by a collaborator on an NVIDIA
B300 (SXM6), with default options, in an interactive SLURM allocation.

- The script was run from a zip download of the repository, so the run records no commit and
  carries the warning about the working tree (which mentions a `code.diff` that does not
  exist, because there was no git repository to take a diff from). Its
  `benchmark_script_snapshot.py` is byte-identical to the current
  `bench/gpu_energy_benchmark.py`.
- The energy counter agreed with the sampled power in every window, and every score matched
  the paper. It is the only run that reached 32768 Ising chains (50.7 s per call) and the
  only one with `idle_before_jax`: 188 W before JAX started, 243 W with the process alive.
- What else was running on that machine during the run is not recorded beyond the
  `nvidia-smi` snapshots, which show only the benchmark process on the GPU.
- cuBLAS printed a notice at start-up (not captured in `run.log`): "cuBLAS < 13.2 (120902
  found) has a known issue where many kernels free TMEM buffers multiple times. Executing a
  cuBLAS kernel concurrently with another kernel (e.g. on another stream) can lead to silent
  data corruption."

## The CPU baseline run of 2026-12-17

`cpu_13th-gen-intel-r-core-tm-i9-13900hx_laptop_20261217-123830` was made with
`bench/cpu/cpu_baseline.py` (default options: 512 scored chains, 20 s windows, one thread and
all 32 logical cores) on the same laptop as the RTX 4080 run above; its CPU is an Intel Core
i9-13900HX. RAPL package energy was readable (domain `package-0`).

- The scripts in `bench/cpu/` and `bench/summarise_results.py` had not been committed when the
  run was made, hence `code.dirty: true`. They are the versions that ran (their file
  modification times precede the run), and `potts_cpu_snapshot.c` in the result directory is a
  byte-identical copy of `bench/cpu/potts_cpu.c`. The `code.diff` that the run wrote held only
  edits to documentation files of the working repository and is not published;
  `code.untracked` lists only the entries under `bench/`.

## `all_runs.json`

Written by `bench/summarise_results.py` from the five GPU runs (the CPU run is skipped).
Rerunning the script on the directories as published gives the same numbers as the version
computed from the unredacted originals; only the `label` fields differ, by the host-name
replacement.
