# GPU energy benchmark

This directory holds `gpu_energy_benchmark.py`, which measures how much time and energy a GPU
needs to run the three optimisers of the paper (Potts, Ising and genetic algorithm), the
results of its runs on five GPUs (`results/`), and a few scripts around it. This file says what
is measured and how, how to run the benchmark, and what may be changed if the script does not
fit your machine as it is and the measurement is still to mean the same. It is written for
whoever runs the benchmark, human or coding agent; an agent should read all of it before
changing anything.

Status (2026-12-17): the script has run to completion, with every score matching the paper, on
an RTX 3090, an A100 (80 GB) and an RTX PRO 6000 Blackwell under SLURM, on a laptop RTX 4080,
and on a B300; those results are in `results/`, and `results/NOTES.md` says how they were made
and what to know when reading them. The script has not run in a container or on an Arm host,
so the parts that deal with those may still need small fixes.

## Why this benchmark

The paper compares the energy that a thermodynamic sampling chip would need for a
codon-optimisation problem with the energy a GPU needs. A GPU figure made from wall-clock time
of one single-chain run multiplied by the card's TDP, as in the first version of the paper, is
an upper bound, not a measurement, and
a single chain uses a tiny fraction of the GPU, so its time is mostly launch overhead. The
benchmark replaces it with three kinds of numbers:

1. **Time per single-chain run**, as in the energy table of the first version of the paper, so
   that different GPUs can be compared like for like.
2. **Measured energy** in place of time x TDP: the GPU's own energy counter and power readings
   during the runs, both in total and above the idle draw.
3. **Energy per chain when many chains run at once.** A GPU is at its best when it is full.
   Running thousands of independent chains in one call spreads the overhead over all of them,
   so the energy per chain at the largest chain counts is the GPU's best case, with the
   execution overhead removed.

It also measures one reference load, large `float32` matrix products, which gives the energy
per floating-point operation of the GPU when it is fully used. An "idealised" GPU estimate
multiplies an algorithm's operation count by that figure. JAX's default matrix product uses
TF32 tensor-core arithmetic on the NVIDIA GPUs we tried, which is faster and less precise than
true single precision, so the figure is generous to the GPU; the script records the product's
error so that this is visible.

The same script can repeat the measurement on the host CPU (see *The CPU run*).

## What to run

You need one whole GPU that nothing else is using for about half an hour, an NVIDIA driver recent
enough for it, and a current [uv](https://docs.astral.sh/uv/) (the lockfile was written by uv
0.13; update uv if it cannot read it).

```bash
git clone https://github.com/extropic-ai/codon_opt.git
cd codon_opt
uv sync --locked                                          # JAX (CUDA 12 build), THRML, NVML bindings

uv run python bench/gpu_energy_benchmark.py --quick      # 2-3 minutes: does everything work here?
uv run python bench/gpu_energy_benchmark.py              # the real run: 15-25 minutes on the GPUs in results/
```

The GPU is the first entry of `CUDA_VISIBLE_DEVICES` if that is set, else GPU 0; `--gpu N`
(the index `nvidia-smi` shows) or `--gpu GPU-<uuid>` chooses another. The script restricts JAX
to that one GPU and reads power from the same one. `--help` lists the other options.

The `--quick` run uses much smaller workloads and writes to `bench/results/_quick/`, which git
ignores. Its numbers mean nothing; it only shows that JAX reaches the GPU, that power can be
read and that all three optimisers run. Look at its warnings before starting the real run.

The real run writes `bench/results/<gpu>_<host>_<time>/`:

| File | Content |
|---|---|
| `results.json` | everything measured, plus the machine, package versions, settings and code state |
| `summary.md` | one table of the main numbers and the list of warnings |
| `run.log` | what the script printed |
| `nvidia-smi.txt`, `nvidia-smi-q.txt` | the GPU's state at the start |
| `code.diff`, `benchmark_script_snapshot.py` | only if the code differed from the commit |

### After a run, check `summary.md`

- **"matches paper" says yes in every row.** The final scores must agree with the paper's table of
  solution quality (Potts 234.6 ± 0.2, Ising 243.0 ± 0.8, GA 234.8 ± 0.4; lower is better). A "NO" means
  the run was not the paper's algorithm, and its timings are of no use.
- **The warnings are understood.** Each one names something that could make the numbers
  wrong: another process on the GPU, a lowered power limit, an energy counter that disagrees
  with the sampled power, idle power that drifted during the run. "Could not confirm
  that JAX runs on the measured GPU" means that NVML showed neither a new process nor more
  memory in use on that GPU after JAX started; if `nvidia-smi` shows the benchmark's process
  on the intended GPU during the run, the warning can be ignored (say so in `NOTES.md`).
- **The numbers are plausible.** Single-chain times should be of the same order as on the
  GPUs in `results/` (0.3-0.6 ms for Potts, 40-70 ms for the GA, 0.35-0.55 s for Ising), since
  they are dominated by overhead. Mean power should lie between the
  idle power and the power limit, and should rise with the chain count. Energy per chain
  should fall as the chain count grows and then level off.

### Sharing a run

A run's directory holds the machine's host name, the GPU's UUID and serial number (in
`nvidia-smi-q.txt`) and home-directory paths. The directories in `results/` have had these
replaced by neutral names; do the same before publishing your own. If you have run the
benchmark on another GPU model and want it added, a pull request with the whole
`bench/results/<label>/` directory is welcome. If you changed anything or noticed anything
unusual (a shared node, a container, a different JAX build, a failure you worked around), add a
short `NOTES.md` to the results directory saying what and why. Every run makes its own
directory, so several can sit side by side; a rerun of one optimiser (`--algorithms ising`) is
fine.

## What the script measures

For each optimiser and each chain count, in ascending order:

1. It builds one jitted function that performs a complete optimisation for `n` independent
   chains from an integer seed, calls it once to compile, and a few more times to warm up.
2. It rests for 5 s and reads idle power for 10 s, with the process alive but not computing.
   "Energy above idle" subtracts this reading, taken just before the load, because for a
   single chain the load adds little to the idle draw and a baseline from half an hour
   earlier could be off by more than the difference. This idle is not the draw of an unused
   GPU: once a process holds a CUDA context, a GPU can idle much higher (an RTX 3090 went
   from 18 W to 108 W). The draw before JAX starts is recorded once, as `idle_before_jax`.
3. It runs the function back to back for a measurement window of at least 20 s (at least
   three runs), each run with a new seed and each waited for until its result is ready.
4. During the window it reads the GPU's cumulative energy counter at both ends and samples
   power, utilisation and temperature ten times a second. If the kernel exposes RAPL counters,
   it records the CPU package energy as well.
5. It scores the final state of every chain of the last run, outside the timed part.

A chain count is skipped, along with the larger ones for that optimiser, if it runs out of
memory or if one run is predicted to take more than two minutes. After the sweep the script
measures the matrix-product reference in the same way (`reference_matmul` in `results.json`).

GPU power and energy are what NVML reports for that GPU, which is the board or module, not the
node: no host CPU, memory, fans or power-supply losses.

The workloads are the paper's standard setting (the supplementary note "Algorithm details and hyperparameters") on the SARS-CoV-2 spike
protein, 1273 amino acids:

| Optimiser | One run is | Code |
|---|---|---|
| Potts | 10 annealing steps of 1 Gibbs sweep, β from 0.3 to 100 | `potts/model.py`, `run_annealing` |
| Ising | 10 annealing steps of 2000 sweeps over 3147 spins, β and penalty P from 2 to 200 | `ising/ising_model.py`, `run_ising_annealing` |
| GA | population 200, 1000 generations, 10 elite and 2 lucky survivors, mutation rate 0.003 | `qodon/fast_ga/ga.py`, `FastGA` |

In `results.json`, each entry of `results` has `time_per_call_s` (window length divided by
the number of runs), the raw `readings` of the window, the `idle` reading taken before it, the
`quality` of the solutions, and `energy`, in joules per run (`_per_call`) and per chain
(`_per_chain`):

- `gpu_measured`: the energy counter's increase over the window, where the GPU has a counter
  and it agrees with the sampled power to within 10%; otherwise mean sampled power × time
  (`gpu_source` says which);
- `gpu_above_idle`: the same minus idle power × time;
- `gpu_time_x_power_limit`: time × the GPU's power limit (the "wall time × TDP" upper bound that the measured energy replaces);
- `cpu_rapl`, `cpu_rapl_above_idle`: the host CPU's share, where RAPL is readable.

## If something does not fit your machine

We do not know your setup, so adapt the script where you need to. What matters is that the
measurement keeps its meaning.

**Keep these fixed.** They define the experiment:

- The problem and hyperparameter blocks at the top of the script (`PROBLEM`, `POTTS`, `ISING`,
  `GA`) and the sampler code they call (`problem.py`, `potts/`, `ising/`, `qodon/`). We are
  timing the paper's implementation, in single precision, with the THRML version in `uv.lock`.
  Please do not optimise it. If you see an obvious inefficiency, record it in `NOTES.md`.
- What one timed run is: a complete optimisation from a fresh seed, with compilation excluded
  and the result awaited (`jax.block_until_ready`), so that asynchronous dispatch cannot hide
  the time.
- Energy taken over a window of many back-to-back runs, on the device JAX computes on, with
  nothing else using that device. Power readings are too slow to resolve a single
  millisecond run.
- A single-chain row for every optimiser, because the table of the paper's first version is
  per single chain, and chain counts that grow until the energy per chain levels off or the GPU runs out of memory
  or time.
- The GPU as it normally runs: the whole device (NVML's power covers the whole GPU, so a MIG
  slice or a shared GPU cannot be attributed), with its default power limit and without locked
  clocks. If your site fixes any of these differently, run as it is and say so in `NOTES.md`.
- The score check against the paper.

**Change these freely**, and say in `NOTES.md` what you changed:

- *The environment.* `uv.lock` pins JAX 0.12.1 with the CUDA 12.9 runtime wheels. (The earlier pin,
  JAX 0.11.2 with the same wheels, ran on a Blackwell workstation GPU: RTX PRO 6000, driver 580.)
  If your system needs another JAX or CUDA build
  (for example `jax[cuda13]`), change the `gpu` group in `pyproject.toml`; the versions used
  are recorded in `results.json`. If `uv run` cannot be used, `.venv/bin/python` works too.
- *How the job is launched*: a scheduler script, a container, a different GPU index.
- *How power is read*, if NVML does not work as the script expects (below).
- *Chain counts and window lengths*: `--chains`, `--ga-chains`, `--min-seconds`,
  `--max-call-seconds`. On a GPU with a lot of memory, larger chain counts than the defaults
  are useful if the energy per chain is still falling at the top of the sweep.

Things that may go wrong:

- **"JAX is computing on 'cpu'".** JAX falls back to the CPU silently when CUDA fails to
  initialise, which is why the script refuses to continue. Run
  `uv run python -c "import jax; print(jax.devices())"` and read the error it prints: usually
  the driver is too old for the CUDA wheels, or the wheels do not know the GPU. The script sets
  `CUDA_VISIBLE_DEVICES` to the GPU's UUID (`select_gpu`); if your setup does not accept UUIDs
  there (some MIG or virtualised setups), change that function to pass an index, and make sure
  the GPU whose power is read is still the one JAX uses.
- **"NVML could not be used", or no power reading.** NVML can be missing in a container (mount
  the host's NVIDIA libraries) or power can be hidden on a virtualised GPU. Alternatives, in
  order of preference: sample `nvidia-smi --query-gpu=power.draw` or DCGM in the monitor
  thread (`GpuProbe.power_w`); a node-level meter (BMC/IPMI, PDU) read at the start and end of
  each window, with a note of what else the node was doing. As a last resort
  `--allow-no-power` records timings only, and we fall back to time × rated power.
- **No energy counter, or one that cannot be trusted.** Nothing to do: the script then uses
  mean sampled power × time and says so in a warning. On a laptop RTX 4080 the counter rose
  about 80 times faster than the power reading allowed, which is why the script checks it
  against the sampled power in every window. If the two disagree on your GPU, please say in
  `NOTES.md` which you believe (for example after comparing with `nvidia-smi` or a node power
  meter).
- **A Grace-based node (GB200, GH200).** We have not tried one. NVML may report power for the
  GPU alone or for the whole module; the script warns if the energy counter and the sampled
  power disagree, which is how a difference in scope would show. Please note in `NOTES.md`
  which one your readings cover, if you can tell. The Arm CPU has no RAPL counters, so the
  host CPU energy will be missing, which is fine.
- **Other processes on the GPU.** The script looks before it starts JAX and stops if it finds
  any. Wait for exclusive use if you can. `--allow-shared-gpu` overrides the check, but then
  the energy is not attributable to our runs.
- **An optimiser fails at some chain count.** Out-of-memory at a large chain count is expected
  and handled. Any other error is recorded in `results.json` with its traceback, and the
  script goes on to the next optimiser; `--algorithms ising` reruns one of them alone.
- **The run takes far longer than expected.** Each configuration costs one compilation (up
  to a minute or so for the Ising model) plus about 40 s, and several minutes once a single
  run takes tens of seconds at the top of the sweep. `--chains 1,64,4096` thins the sweep,
  and `--max-call-seconds` lowers the point at which it stops.

## The CPU run

```bash
uv run python bench/gpu_energy_benchmark.py --device cpu
```

This repeats the measurement with JAX on the host CPU and smaller chain counts. It is the same
JAX code, not a CPU-optimised implementation, so it only shows what the paper's implementation
costs on a CPU. It is less important than the GPU run: do it if it is easy.

The energy comes from the RAPL counters in `/sys/class/powercap/intel-rapl:*/energy_uj`. On
most kernels only root can read those; `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`
(until the next reboot) makes them readable. Without them the script stops unless
`--allow-no-power` is given, in which case it records timings only. RAPL counts everything the
CPU does, so the machine should be otherwise idle: in particular, do not run the CPU and GPU
benchmarks at the same time. The CPU run takes longer than the GPU run, because the Ising
model and the GA are slow on a CPU; `--chains 1,8,64 --ga-chains 1,8` shortens it.

## The CPU baseline and the other scripts

`--device cpu` above times the paper's JAX code, which is written for GPUs. To answer what a
CPU needs when the code is written for it, `cpu/potts_cpu.c` implements the Potts annealing
run (the cheapest of the three optimisers) natively, with OpenMP over chains:

```bash
uv run python bench/cpu/cpu_baseline.py
```

The script compiles the C file with the system compiler, exports the problem's tables from the
Python code, checks 512 runs against the paper's table of solution quality with the same test as the GPU
benchmark, and then measures time and CPU package energy (RAPL) per run on one thread and on
all threads, with an idle reading before each window. Results go to
`bench/results/cpu_<cpu>_<host>_<time>/`. It needs readable RAPL counters (see above) unless
`--allow-no-power` is given. The same C file contains the exact dynamic-programming solution
of the chain part of the objective, which the script also times; `cpu/exact_optimum.py`
computes the exact minimum of the full objective for both weight settings.

Three small scripts support the paper's text: `summarise_results.py` collects the per-chain
energies of all GPU runs into `results/all_runs.json` and prints them as a Markdown table
(the energy figure and the per-GPU tables of the revised version of the paper are made from
that file by `paper/plos/figures/make_energy_figure.py` and `paper/plos/make_tables.py`),
`ising_graph_stats.py` prints the size and degree distribution of the Ising graph, and
`random_sequence_loss.py` prints the loss of random codon sequences, which the paper gives
as a scale for its quality table. `ruff.toml` holds the formatting settings (line length 120)
for the files in this
directory.

