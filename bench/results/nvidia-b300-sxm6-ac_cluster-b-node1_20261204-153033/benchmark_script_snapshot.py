#!/usr/bin/env python3
"""Wall-clock time and measured energy of the paper's three optimisers on one GPU (or the CPU).

Runs the Potts sampler, the Ising sampler and the tuned genetic algorithm with the paper's
standard-setting hyperparameters on the SARS-CoV-2 spike protein, for a sweep of chain counts.
For every (algorithm, chain count) it compiles the run once, then repeats it back-to-back for a
measurement window while recording the GPU's power and energy counter through NVML (and the CPU
package energy through RAPL, where the kernel lets us read it). It reports time and energy per
run and per chain, and the solution quality, which must match Table 1 of the paper.

Usage, from anywhere inside the repository:

    uv run python bench/gpu_energy_benchmark.py              # one GPU, about 20 minutes
    uv run python bench/gpu_energy_benchmark.py --quick      # two-minute smoke test, not for the paper
    uv run python bench/gpu_energy_benchmark.py --device cpu # same measurements on the host CPU

Output goes to bench/results/<label>/ (results.json, summary.md, run.log and a record of the
machine and code). bench/README.md explains what is measured, what may be adapted and what
must stay fixed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
SCHEMA = 1

# --------------------------------------------------------------------------------------------
# What is benchmarked: the paper's standard (Fox) setting. Changing anything in this block
# changes the experiment; see bench/README.md, "Keep these fixed".
# --------------------------------------------------------------------------------------------

PROBLEM = {
    "sequence": "SARS-CoV-2 spike protein (problem.SPIKE_PROTEIN_SEQ, L = 1273)",
    "codon_freqs": "ecoli (python_codon_tables e_coli_316407)",
    "target_gc": 0.5,
    "weight_usage": 0.1,
    "weight_gc": 1.0,
    "weight_repeat": 0.1,
}
# Supplementary Note 3 of the paper, tables "Potts model / Ising model / Genetic algorithm
# hyperparameters", standard setting.
POTTS = {"n_anneal_steps": 10, "sweeps_per_step": 1, "beta_min": 0.3, "beta_max": 100.0, "gc_coeff_adapt_mult": 1.0}
ISING = {
    "n_anneal_steps": 10,
    "sweeps_per_step": 2000,
    "beta_min": 2.0,
    "beta_max": 200.0,
    "P_min": 2.0,
    "P_max": 200.0,
    "n_const_P_steps": 5,
    "gc_coeff_adapt_mult": 0.9,
}
GA = {"pop_size": 200, "n_elite": 10, "n_lucky": 2, "n_generations": 1000, "mutation_rate": 0.003}
# Table 1 of the paper, standard setting, 512 chains: final score mean, std and best. The
# tolerance is on the mean; it is loose enough for a few chains and tight enough to catch a
# run that is not the paper's algorithm.
PAPER_SCORES = {
    "potts": {"mean": 234.6, "std": 0.2, "best": 234.0, "tolerance": 1.0},
    "ising": {"mean": 243.0, "std": 0.8, "best": 240.5, "tolerance": 2.0},
    "ga": {"mean": 234.8, "std": 0.4, "best": 233.9, "tolerance": 1.5},
}
# Reduced work for --quick: only checks that everything runs. Never use its numbers.
# The energy counter is used only where it agrees with the sampled power to within this
# fraction: on an RTX 4080 Laptop GPU (driver 580.196) the counter rose about 80 times faster
# than the power reading allowed, at idle and under load.
COUNTER_TOLERANCE = 0.10
QUICK_OVERRIDES = {"ising_sweeps_per_step": 20, "ga_n_generations": 20}

_LOG_FILE: Path | None = None


def log(text: str = "") -> None:
    print(text, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a") as f:
            f.write(text + "\n")


# --------------------------------------------------------------------------------------------
# Power and energy probes
# --------------------------------------------------------------------------------------------


class GpuProbe:
    """One NVIDIA GPU seen through NVML: power, the cumulative energy counter, utilisation."""

    def __init__(self, pynvml: Any, handle: Any, index: int):
        self.nv = pynvml
        self.handle = handle
        self.index = index
        self.uuid = _text(pynvml.nvmlDeviceGetUUID(handle))
        self.name = _text(pynvml.nvmlDeviceGetName(handle))
        self.has_energy_counter = self.energy_j() is not None
        self.has_instant_power = self._field_w("NVML_FI_DEV_POWER_INSTANT") is not None

    def _try(self, fn_name: str, *args: Any) -> Any:
        try:
            return getattr(self.nv, fn_name)(self.handle, *args)
        except Exception:  # noqa: BLE001 - an unsupported query is recorded as unknown
            return None

    def _field_w(self, field_name: str) -> float | None:
        """A power field (mW in NVML) in watts, or None where the GPU or driver lacks it."""
        field_id = getattr(self.nv, field_name, None)
        if field_id is None:
            return None
        try:
            value = self.nv.nvmlDeviceGetFieldValues(self.handle, [field_id])[0]
            if value.nvmlReturn != self.nv.NVML_SUCCESS:
                return None
            # nvmlValueType_t: 0 double, 1 unsigned int, 2 unsigned long, 3 unsigned long long.
            member = {0: "dVal", 1: "uiVal", 2: "ulVal", 3: "ullVal"}.get(int(value.valueType))
            return None if member is None else float(getattr(value.value, member)) / 1e3
        except Exception:  # noqa: BLE001
            return None

    def power_w(self) -> float | None:
        """Board power as nvidia-smi reports it (on recent GPUs a one-second average)."""
        mw = self._try("nvmlDeviceGetPowerUsage")
        return None if mw is None else mw / 1e3

    def instant_power_w(self) -> float | None:
        return self._field_w("NVML_FI_DEV_POWER_INSTANT")

    def energy_j(self) -> float | None:
        """Cumulative energy since the driver was loaded (NVML counts millijoules)."""
        mj = self._try("nvmlDeviceGetTotalEnergyConsumption")
        return None if mj is None else mj / 1e3

    def utilisation_pct(self) -> float | None:
        rates = self._try("nvmlDeviceGetUtilizationRates")
        return None if rates is None else float(rates.gpu)

    def temperature_c(self) -> float | None:
        temp = self._try("nvmlDeviceGetTemperature", self.nv.NVML_TEMPERATURE_GPU)
        return None if temp is None else float(temp)

    def memory_used_mib(self) -> float | None:
        mem = self._try("nvmlDeviceGetMemoryInfo")
        return None if mem is None else mem.used / 2**20

    def processes(self) -> list[dict[str, Any]] | None:
        """Compute processes on this GPU; None if NVML cannot list them. Call it before JAX
        starts to see who else is there: inside a container NVML reports host process ids, so
        our own process cannot be recognised by its pid once it has a CUDA context."""
        procs = self._try("nvmlDeviceGetComputeRunningProcesses")
        if procs is None:
            return None
        return [{"pid": p.pid, "used_mib": None if p.usedGpuMemory is None else p.usedGpuMemory / 2**20} for p in procs]

    def static_info(self) -> dict[str, Any]:
        def watts(fn_name: str) -> float | None:
            mw = self._try(fn_name)
            return None if mw is None else mw / 1e3

        mem = self._try("nvmlDeviceGetMemoryInfo")
        limits = self._try("nvmlDeviceGetPowerManagementLimitConstraints")
        try:
            driver = _text(self.nv.nvmlSystemGetDriverVersion())
        except Exception:  # noqa: BLE001
            driver = None
        return {
            "name": self.name,
            "uuid": self.uuid,
            "nvml_index": self.index,
            "driver_version": driver,
            "memory_total_mib": None if mem is None else mem.total / 2**20,
            # The limit in force is what "wall time x TDP" in the paper corresponds to.
            "power_limit_w": watts("nvmlDeviceGetEnforcedPowerLimit"),
            "power_management_limit_w": watts("nvmlDeviceGetPowerManagementLimit"),
            "power_default_limit_w": watts("nvmlDeviceGetPowerManagementDefaultLimit"),
            "power_limit_range_w": None if limits is None else [limits[0] / 1e3, limits[1] / 1e3],
            "has_energy_counter": self.has_energy_counter,
            "has_instant_power": self.has_instant_power,
        }


class RaplProbe:
    """CPU package energy from the Linux powercap interface (Intel RAPL; AMD uses the same
    files). The counters are often readable by root only, in which case `available` is False."""

    def __init__(self) -> None:
        self.domains: list[dict[str, Any]] = []
        self.reason: str | None = None
        base = Path("/sys/class/powercap")
        try:
            candidates = sorted(p for p in base.glob("intel-rapl:*") if p.name.count(":") == 1)
        except OSError as e:
            candidates = []
            self.reason = f"cannot list {base}: {e}"
        for path in candidates:
            try:
                name = (path / "name").read_text().strip()
                if not name.startswith("package"):
                    continue  # e.g. "psys", which already contains the packages
                int((path / "energy_uj").read_text())
                max_range = int((path / "max_energy_range_uj").read_text())
            except (OSError, ValueError) as e:
                self.reason = f"cannot read {path}: {e}"
                self.domains = []
                break
            self.domains.append({"path": path / "energy_uj", "name": name, "max_range_uj": max_range})
        if not self.domains and self.reason is None:
            self.reason = "no intel-rapl package domain under /sys/class/powercap"
        self.available = bool(self.domains)

    def read_uj(self) -> list[int] | None:
        try:
            return [int(d["path"].read_text()) for d in self.domains]
        except (OSError, ValueError):
            return None

    def delta_j(self, before: list[int], after: list[int]) -> float:
        """Energy between two readings, allowing each counter to have wrapped once."""
        total = 0
        for domain, a, b in zip(self.domains, before, after):
            total += b - a if b >= a else b - a + domain["max_range_uj"]
        return total / 1e6


class EnergyMonitor:
    """Records power and energy between `start()` and `stop()`.

    The GPU's energy counter is read once at each end. A background thread samples power,
    utilisation and temperature (for the mean power, and for an energy estimate where the
    counter is missing) and accumulates the RAPL counters, so that a wrap between two samples
    is handled.
    """

    def __init__(self, gpu: GpuProbe | None, rapl: RaplProbe | None, interval_s: float):
        self.gpu = gpu
        self.rapl = rapl if rapl is not None and rapl.available else None
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._samples: list[tuple[float, float | None, float | None, float | None, float | None]] = []
        self._rapl_j = 0.0
        self._rapl_ok = self.rapl is not None
        self._rapl_last = self.rapl.read_uj() if self.rapl is not None else None
        self._stop.clear()
        self._energy_start = self.gpu.energy_j() if self.gpu is not None else None
        self._t_start = time.perf_counter()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        now = time.perf_counter()
        if self.gpu is not None:
            self._samples.append(
                (
                    now,
                    self.gpu.power_w(),
                    self.gpu.instant_power_w() if self.gpu.has_instant_power else None,
                    self.gpu.utilisation_pct(),
                    self.gpu.temperature_c(),
                )
            )
        if self.rapl is not None and self._rapl_ok:
            reading = self.rapl.read_uj()
            if reading is None or self._rapl_last is None:
                self._rapl_ok = False
            else:
                self._rapl_j += self.rapl.delta_j(self._rapl_last, reading)
                self._rapl_last = reading

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        assert self._thread is not None
        self._thread.join()
        self._sample()
        t_stop = time.perf_counter()
        energy_stop = self.gpu.energy_j() if self.gpu is not None else None
        duration = t_stop - self._t_start
        out: dict[str, Any] = {"duration_s": duration, "gpu": None, "cpu_rapl_energy_j": None}
        if self.rapl is not None and self._rapl_ok:
            out["cpu_rapl_energy_j"] = self._rapl_j
            out["cpu_rapl_mean_power_w"] = self._rapl_j / duration
        if self.gpu is not None:
            times = [s[0] for s in self._samples]
            usage = _time_average(times, [s[1] for s in self._samples])
            instant = _time_average(times, [s[2] for s in self._samples])
            utils = [s[3] for s in self._samples if s[3] is not None]
            temps = [s[4] for s in self._samples if s[4] is not None]
            powers = [s[1] for s in self._samples if s[1] is not None]
            counter_j = None
            if self._energy_start is not None and energy_stop is not None:
                counter_j = energy_stop - self._energy_start
            out["gpu"] = {
                "n_samples": len(self._samples),
                "energy_counter_j": counter_j,
                "mean_power_from_counter_w": None if counter_j is None else counter_j / duration,
                "counter_vs_sampled_ratio": None if counter_j is None or not usage else counter_j / duration / usage,
                "mean_power_sampled_w": usage,
                "mean_power_instant_sampled_w": instant,
                "min_power_sampled_w": min(powers) if powers else None,
                "max_power_sampled_w": max(powers) if powers else None,
                "mean_utilisation_pct": sum(utils) / len(utils) if utils else None,
                "max_temperature_c": max(temps) if temps else None,
            }
        return out


def _time_average(times: list[float], values: list[float | None]) -> float | None:
    """Trapezoidal time average of the samples that have a value."""
    pts = [(t, v) for t, v in zip(times, values) if v is not None]
    if not pts:
        return None
    if len(pts) == 1 or pts[-1][0] == pts[0][0]:
        return pts[0][1]
    area = sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in itertools.pairwise(pts))
    return area / (pts[-1][0] - pts[0][0])


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


# --------------------------------------------------------------------------------------------
# Device selection (must run before JAX is imported)
# --------------------------------------------------------------------------------------------


def select_gpu(requested: str | None) -> GpuProbe | None:
    """Pick the GPU to benchmark, restrict CUDA (hence JAX) to it and return its NVML probe.

    The GPU is `--gpu` if given (an NVML index or a GPU UUID), else the first entry of
    CUDA_VISIBLE_DEVICES, else NVML index 0. CUDA_VISIBLE_DEVICES is then set to that GPU's
    UUID, so that the device JAX computes on is the device whose power we read whatever order
    CUDA would enumerate in. Returns None if NVML is unusable.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception as e:  # noqa: BLE001
        log(f"NVML is not usable ({type(e).__name__}: {e}).")
        return None

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    choice = requested
    if choice is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        choice = visible.split(",")[0].strip() if visible else "0"
    try:
        if choice.isdigit():
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(choice))
        else:
            handle = pynvml.nvmlDeviceGetHandleByUUID(choice.encode())
        index = int(pynvml.nvmlDeviceGetIndex(handle))
    except Exception as e:  # noqa: BLE001
        log(f"Could not find GPU {choice!r} through NVML ({type(e).__name__}: {e}).")
        return None
    probe = GpuProbe(pynvml, handle, index)
    os.environ["CUDA_VISIBLE_DEVICES"] = probe.uuid
    return probe


# --------------------------------------------------------------------------------------------
# The three workloads. Each builder returns
#   run(seed)      a jitted function doing one complete optimisation for n_chains chains,
#   score(output)  the final score of every chain (not part of the timed work).
# --------------------------------------------------------------------------------------------


def make_problem():
    from problem import SPIKE_PROTEIN_SEQ, CodonProblem, get_ecoli_codon_rarity_scores

    seq = SPIKE_PROTEIN_SEQ.replace(" ", "").upper()
    assert len(seq) == 1273, len(seq)
    return CodonProblem(
        amino_acid_seq=seq,
        codon_rarity_scores=get_ecoli_codon_rarity_scores(),
        target_gc_fraction=PROBLEM["target_gc"],
        weight_codon_usage=PROBLEM["weight_usage"],
        weight_gc=PROBLEM["weight_gc"],
        weight_repeat=PROBLEM["weight_repeat"],
    )


def build_potts(n_chains: int, hp: dict[str, Any]) -> tuple[Callable, Callable]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from potts.model import run_annealing
    from problem import create_energy_fn

    problem = make_problem()
    betas = jnp.logspace(jnp.log10(hp["beta_min"]), jnp.log10(hp["beta_max"]), hp["n_anneal_steps"])
    adapt_mult = jnp.array(hp["gc_coeff_adapt_mult"])

    @jax.jit
    def run(seed):
        final_states, _, _ = run_annealing(
            problem,
            jax.random.key(seed),
            n_chains=n_chains,
            steps_per_beta=hp["sweeps_per_step"],
            betas=betas,
            gc_coeff_adapt_mult=adapt_mult,
            only_return_final=True,
            metrics=None,
        )
        return final_states  # (n_chains, L) codon indices

    energy_fn = create_energy_fn(problem)

    def score(final_states):
        return np.asarray(energy_fn(final_states[:, None, :])["total"][:, 0])

    return run, score


def build_ising(n_chains: int, hp: dict[str, Any]) -> tuple[Callable, Callable]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ising.dwc import compute_spin_layout, spin_to_potts
    from ising.ising_model import run_ising_annealing
    from problem import compute_unary_biases, create_energy_fn

    problem = make_problem()
    n_steps, n_const = hp["n_anneal_steps"], hp["n_const_P_steps"]
    betas = jnp.logspace(jnp.log10(hp["beta_min"]), jnp.log10(hp["beta_max"]), n_steps)
    # P stays at P_min for the first n_const steps, then ramps (ising/ising_main.py).
    Ps = jnp.concatenate(
        [
            jnp.full(n_const, hp["P_min"]),
            jnp.logspace(jnp.log10(hp["P_min"]), jnp.log10(hp["P_max"]), n_steps - n_const),
        ]
    )
    adapt_mult = jnp.array(hp["gc_coeff_adapt_mult"])

    @jax.jit
    def run(seed):
        final_spins, _, _ = run_ising_annealing(
            problem,
            jax.random.key(seed),
            n_chains=n_chains,
            steps_per_beta=hp["sweeps_per_step"],
            betas=betas,
            Ps=Ps,
            gc_coeff_adapt_mult=adapt_mult,
            only_return_final=True,
            metrics=None,
        )
        return final_spins  # (n_chains, n_spins) bool

    _, Ks = compute_unary_biases(problem)
    _, _, pos_matrix, _ = compute_spin_layout(Ks)
    pos_matrix = jnp.array(pos_matrix)
    assert pos_matrix.shape[0] == 3147, pos_matrix.shape
    energy_fn = create_energy_fn(problem)

    def score(final_spins):
        potts = spin_to_potts(final_spins, pos_matrix)
        return np.asarray(energy_fn(potts[:, None, :])["total"][:, 0])

    return run, score


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_ga(n_chains: int, hp: dict[str, Any]) -> tuple[Callable, Callable]:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from problem import SPIKE_PROTEIN_SEQ

    # qodon/ modules use flat imports (see the main README), as qodon/fast_ga/run_spike.py does.
    qodon_dir = REPO_ROOT / "qodon"
    if str(qodon_dir) not in sys.path:
        sys.path.insert(0, str(qodon_dir))
    import constants as qc

    scoring = _load_module("fast_ga_scoring", qodon_dir / "fast_ga" / "scoring.py")
    ga_mod = _load_module("fast_ga_ga", qodon_dir / "fast_ga" / "ga.py")

    assert (qc.gc_constant, qc.repeat_constant, qc.rarity_constant) == (
        PROBLEM["weight_gc"],
        PROBLEM["weight_repeat"],
        PROBLEM["weight_usage"],
    )
    ga = ga_mod.FastGA(
        amino_acid_seq=SPIKE_PROTEIN_SEQ.replace(" ", "").upper(),
        codon_table=qc.codon_table,
        codon_scores=qc.codon_scores,
        code_map=qc.code_map,
        ga_config=ga_mod.GAConfig(
            pop_size=hp["pop_size"],
            n_elite=hp["n_elite"],
            n_lucky=hp["n_lucky"],
            n_generations=hp["n_generations"],
            mutation_rate=hp["mutation_rate"],
            n_chains=n_chains,
        ),
        scoring_config=scoring.ScoringConfig(
            gc_weight=qc.gc_constant,
            repeat_weight=qc.repeat_constant,
            rarity_weight=qc.rarity_constant,
            target_gc=PROBLEM["target_gc"],
        ),
    )
    run_chain, score_fn = ga._jit_run_chain, ga.score_fn

    @jax.jit
    def run(seed):
        keys = jax.random.split(jax.random.key(seed), n_chains)
        final_pops, _, _ = jax.vmap(run_chain)(keys)  # (n_chains, pop_size, L)
        # A GA run ends by picking the best individual of its final population.
        totals = jax.vmap(score_fn)(final_pops)["total"]  # (n_chains, pop_size)
        best = jnp.argmin(totals, axis=1)
        best_individuals = final_pops[jnp.arange(n_chains), best]
        return jnp.min(totals, axis=1), best_individuals

    def score(output):
        return np.asarray(output[0])

    return run, score


BUILDERS = {"potts": build_potts, "ising": build_ising, "ga": build_ga}


# --------------------------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------------------------


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "resource_exhausted" in text or "out of memory" in text or "oom" in text.split()


def _counter_trusted(gpu_readings: dict[str, Any]) -> bool:
    """Whether a window's energy-counter reading agrees with its sampled power. With no
    sampled power to compare against, the counter is all there is and is taken as it comes."""
    if gpu_readings.get("energy_counter_j") is None:
        return False
    ratio = gpu_readings.get("counter_vs_sampled_ratio")
    return ratio is None or abs(ratio - 1.0) <= COUNTER_TOLERANCE


def measure_idle(monitor: EnergyMonitor, settle_s: float, seconds: float) -> dict[str, Any]:
    """Power with the benchmark process alive but doing no work, after `settle_s` of rest."""
    time.sleep(settle_s)
    monitor.start()
    try:
        time.sleep(seconds)
    finally:
        readings = monitor.stop()
    gpu = readings.get("gpu")
    if gpu is not None:
        # One idle figure for the GPU: from the energy counter where that can be trusted.
        gpu["mean_power_w"] = gpu["mean_power_from_counter_w"] if _counter_trusted(gpu) else gpu["mean_power_sampled_w"]
    return readings


def measure_window(call: Callable[[], Any], monitor: EnergyMonitor, args: argparse.Namespace) -> dict[str, Any]:
    """Repeat `call` (already compiled; it must wait for its own result) and measure it.

    Order: a few warm-up calls, an idle-power reading taken just before the load (so that the
    energy above idle is a difference of two readings in the same thermal state), a short ramp
    to bring the device to its steady state under this load, then the measurement window.
    """
    import numpy as np

    def timed():
        t0 = time.perf_counter()
        out = call()
        return out, time.perf_counter() - t0

    # Warm-up, which also tells us how long one call takes.
    warm_times: list[float] = []
    t_warm = time.perf_counter()
    while len(warm_times) < 3 and (not warm_times or time.perf_counter() - t_warm < 10.0):
        warm_times.append(timed()[1])

    idle = measure_idle(monitor, args.idle_settle_seconds, args.idle_seconds)

    if float(np.median(warm_times)) < args.ramp_seconds:
        t_ramp = time.perf_counter()
        while time.perf_counter() - t_ramp < args.ramp_seconds:
            call()

    call_times: list[float] = []
    out = None
    monitor.start()
    try:
        t_window = time.perf_counter()
        while len(call_times) < args.min_reps or time.perf_counter() - t_window < args.min_seconds:
            out, dt = timed()
            call_times.append(dt)
    finally:
        readings = monitor.stop()

    times = np.asarray(call_times)
    return {
        "warmup_call_s": warm_times,
        "idle": idle,
        "reps": len(call_times),
        "window_s": readings["duration_s"],
        # window / reps includes the Python loop between calls; it is the time that the
        # energy of the window is divided by.
        "time_per_call_s": readings["duration_s"] / len(call_times),
        "call_time_s": {
            "mean": float(times.mean()),
            "median": float(np.median(times)),
            "min": float(times.min()),
            "max": float(times.max()),
            "std": float(times.std()),
        },
        "readings": readings,
        "last_output": out,
    }


def measure_config(
    algorithm: str,
    n_chains: int,
    hp: dict[str, Any],
    monitor: EnergyMonitor,
    args: argparse.Namespace,
    seeds: SeedCounter,
) -> dict[str, Any]:
    """Compile one (algorithm, chain count), repeat it for the measurement window and return
    the timings, the monitor's readings and the solution quality."""
    import jax
    import numpy as np

    run, score = BUILDERS[algorithm](n_chains, hp)

    def call():
        out = run(np.int32(seeds.next()))
        jax.block_until_ready(out)
        return out

    result: dict[str, Any] = {"algorithm": algorithm, "n_chains": n_chains, "status": "ok"}
    result["first_seed"] = seeds.peek()
    t0 = time.perf_counter()
    call()
    result["compile_and_first_call_s"] = time.perf_counter() - t0

    window = measure_window(call, monitor, args)
    scores = score(window.pop("last_output"))
    result.update(window)
    result["last_seed"] = seeds.peek() - 1
    result["quality"] = {
        "n_chains_scored": int(scores.size),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "best": float(scores.min()),
        "worst": float(scores.max()),
        "all_finite": bool(np.isfinite(scores).all()),
    }
    return result


def measure_matmul(
    n: int, monitor: EnergyMonitor, args: argparse.Namespace, power_limit_w: float | None
) -> dict[str, Any]:
    """Reference load: repeated float32 n x n matrix products, a workload that fills the device.

    Gives the floating-point throughput this device achieves through JAX and the energy per
    floating-point operation at that throughput, for the paper's "idealised" GPU estimate
    (FLOP count of an algorithm x energy per FLOP at full utilisation).

    JAX's default matrix product is not necessarily full single precision: on the NVIDIA GPUs
    we tried (RTX 3090, A100, RTX 4080 Laptop) it uses TF32 tensor-core arithmetic, with a
    relative error near 3e-4 instead of 1e-7. The error against a float64 product is recorded
    so that the precision behind the throughput figure is known.
    """
    import jax
    import numpy as np

    result: dict[str, Any] = {"algorithm": "matmul_float32", "n_chains": 1, "matrix_size": n, "status": "ok"}
    a = jax.random.normal(jax.random.key(0), (n, n), dtype=jax.numpy.float32)
    b = jax.random.normal(jax.random.key(1), (n, n), dtype=jax.numpy.float32)
    matmul = jax.jit(lambda x, y: x @ y)

    m = min(n, 1024)
    small_a, small_b = np.asarray(a[:m, :m]), np.asarray(b[:m, :m])
    exact = small_a.astype(np.float64) @ small_b.astype(np.float64)
    got = np.asarray(matmul(small_a, small_b)).astype(np.float64)
    result["relative_rms_error_vs_float64"] = float(np.sqrt(((got - exact) ** 2).mean() / (exact**2).mean()))

    def call():
        return jax.block_until_ready(matmul(a, b))

    call()
    window = measure_window(call, monitor, args)
    window.pop("last_output")
    result.update(window)
    derive_energies(result, power_limit_w)
    flops = 2.0 * n**3  # n^3 multiplications and (about) n^3 additions
    energy = result["energy"]
    result["flops_per_call"] = flops
    result["achieved_flops_per_s"] = flops / result["time_per_call_s"]
    result["joules_per_flop"] = {
        k.replace("_j_per_call", ""): v / flops for k, v in energy.items() if k.endswith("_j_per_call")
    }
    return result


class SeedCounter:
    """Every call gets its own seed, so every repetition is an independent optimisation."""

    def __init__(self, first: int):
        self._next = first

    def next(self) -> int:
        self._next += 1
        return self._next - 1

    def peek(self) -> int:
        return self._next


def derive_energies(result: dict[str, Any], power_limit_w: float | None) -> None:
    """Add energy per call and per chain to an "ok" result, from the window's readings.

    For the GPU: `measured` is the energy counter where the GPU has one that agrees with its
    sampled power (COUNTER_TOLERANCE), else mean sampled power x time; `above_idle` subtracts idle power x time, with the idle power read just
    before this configuration's window; `time_x_power_limit` is the paper's "wall time x TDP"
    bound. For the CPU: RAPL package energy, total and above idle.
    """
    reps, n_chains = result["reps"], result["n_chains"]
    idle = result["idle"]
    window = result["window_s"]
    readings = result["readings"]
    energy: dict[str, Any] = {}

    gpu = readings.get("gpu")
    if gpu is not None:
        idle_gpu = idle.get("gpu") or {}
        # One source for the window and for the idle reading subtracted from it.
        if _counter_trusted(gpu) and _counter_trusted(idle_gpu):
            total_j, idle_w, source = (
                gpu["energy_counter_j"],
                idle_gpu["mean_power_from_counter_w"],
                "nvml_energy_counter",
            )
        elif gpu["mean_power_sampled_w"] is not None:
            total_j, source = gpu["mean_power_sampled_w"] * window, "sampled_power_x_time"
            idle_w = idle_gpu.get("mean_power_sampled_w")
        else:
            total_j, idle_w, source = None, None, None
        energy["gpu_source"] = source
        if total_j is not None:
            energy["gpu_measured_j_per_call"] = total_j / reps
            if idle_w is not None:
                energy["gpu_above_idle_j_per_call"] = (total_j - idle_w * window) / reps
        if gpu["mean_power_sampled_w"] is not None:
            energy["gpu_sampled_j_per_call"] = gpu["mean_power_sampled_w"] * window / reps
        if power_limit_w is not None:
            energy["gpu_time_x_power_limit_j_per_call"] = power_limit_w * window / reps

    cpu_j = readings.get("cpu_rapl_energy_j")
    if cpu_j is not None:
        energy["cpu_rapl_j_per_call"] = cpu_j / reps
        idle_cpu_w = idle.get("cpu_rapl_mean_power_w")
        if idle_cpu_w is not None:
            energy["cpu_rapl_above_idle_j_per_call"] = (cpu_j - idle_cpu_w * window) / reps

    per_chain = {
        k.replace("_per_call", "_per_chain"): v / n_chains for k, v in energy.items() if k.endswith("_per_call")
    }
    result["energy"] = {**energy, **per_chain}
    result["time_per_chain_s"] = result["time_per_call_s"] / n_chains


def check_quality(result: dict[str, Any], quick: bool) -> None:
    """Compare the final scores with Table 1 of the paper (not meaningful under --quick)."""
    ref = PAPER_SCORES[result["algorithm"]]
    quality = result["quality"]
    if quick:
        quality["matches_paper"] = None
        return
    # A mean over few chains is noisier: allow three standard errors on top of the tolerance.
    allowed = ref["tolerance"] + 3 * ref["std"] / math.sqrt(quality["n_chains_scored"])
    quality["paper"] = {**ref, "allowed_deviation_of_mean": allowed}
    quality["matches_paper"] = bool(quality["all_finite"] and abs(quality["mean"] - ref["mean"]) <= allowed)


# --------------------------------------------------------------------------------------------
# Records of the machine, the environment and the code
# --------------------------------------------------------------------------------------------


def _run_cmd(cmd: list[str], cwd: Path | None, timeout: float) -> str | None:
    """stdout of a command, or None if it failed or timed out (recorded as unknown)."""
    try:
        done = subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.decode(errors="replace") if done.returncode == 0 else None


def code_state(out_dir: Path) -> dict[str, Any]:
    """Commit and working-tree state of the code that runs. A modified tree is saved, not only
    flagged: the diff against the commit goes to code.diff and this script is copied. `dirty`
    is None, never False, when git could not be asked."""
    state: dict[str, Any] = {"commit": None, "branch": None, "dirty": None, "diff_file": None, "untracked": None}
    commit = _run_cmd(["git", "rev-parse", "HEAD"], REPO_ROOT, 10)
    if commit is None:
        shutil.copy2(Path(__file__), out_dir / "benchmark_script_snapshot.py")
        state["script_snapshot"] = "benchmark_script_snapshot.py"
        return state
    state["commit"] = commit.strip()
    branch = _run_cmd(["git", "symbolic-ref", "--short", "-q", "HEAD"], REPO_ROOT, 10)
    state["branch"] = branch.strip() if branch else None
    diff = _run_cmd(["git", "diff", "HEAD"], REPO_ROOT, 20)
    untracked = _run_cmd(["git", "ls-files", "--others", "--exclude-standard"], REPO_ROOT, 10)
    if diff is not None and untracked is not None:
        # Result directories (this run's, and earlier runs not yet committed) are not code.
        files = [f for f in untracked.splitlines() if f and not f.startswith("bench/results/")]
        state["untracked"] = files
        state["dirty"] = bool(diff.strip()) or bool(files)
        if diff.strip():
            (out_dir / "code.diff").write_text(diff)
            state["diff_file"] = "code.diff"
    if state["dirty"] is not False:
        shutil.copy2(Path(__file__), out_dir / "benchmark_script_snapshot.py")
        state["script_snapshot"] = "benchmark_script_snapshot.py"
    return state


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _mem_total_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return None


def environment_record(out_dir: Path, gpu: GpuProbe | None) -> dict[str, Any]:
    lock = REPO_ROOT / "uv.lock"
    try:
        lock_hash = hashlib.sha256(lock.read_bytes()).hexdigest()
    except OSError:
        lock_hash = None
    packages = ["jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin", "thrml", "equinox", "numpy", "nvidia-ml-py"]
    smi = _run_cmd(["nvidia-smi"], None, 10)
    if smi is not None:
        (out_dir / "nvidia-smi.txt").write_text(smi)
    if gpu is not None:
        detail = _run_cmd(["nvidia-smi", "-q", "-i", gpu.uuid], None, 15)
        if detail is not None:
            (out_dir / "nvidia-smi-q.txt").write_text(detail)
    keep = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS")
    return {
        "command": {"argv": list(sys.argv), "cwd": os.getcwd(), "executable": sys.executable},
        "code": code_state(out_dir),
        "uv_lock_sha256": lock_hash,
        "python": platform.python_version(),
        "packages": {name: _package_version(name) for name in packages},
        "variables": {
            k: v for k, v in os.environ.items() if k in keep or k.startswith(("JAX_", "XLA_", "SLURM_JOB", "TF_"))
        },
        "machine": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
            "cpu_logical_cores": os.cpu_count(),
            "cpu_cores_usable": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "memory_total_gib": _mem_total_gib(),
        },
    }


def write_json(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------


def _si(value: float | None, unit: str) -> str:
    """A value with an SI prefix and three significant figures, e.g. 245 mJ."""
    if value is None or not math.isfinite(value):
        return "n/a"
    if value == 0:
        return f"0 {unit}"
    for factor, prefix in ((1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n")):
        if abs(value) >= factor:
            return f"{value / factor:.3g} {prefix}{unit}"
    return f"{value / 1e-12:.3g} p{unit}"


def summary_markdown(record: dict[str, Any]) -> str:
    device = record["device"]
    gpu_info = record.get("gpu") or {}
    idle = record.get("idle_before") or {}
    lines = [f"# Benchmark summary: {record['label']}", ""]
    if record["quick"]:
        lines += ["**QUICK SMOKE TEST: reduced workloads, numbers are not for the paper.**", ""]
    if device == "gpu":
        lines.append(
            f"GPU: {gpu_info.get('name')} (driver {gpu_info.get('driver_version')}), power limit "
            f"{gpu_info.get('power_limit_w')} W, idle {_fmt((idle.get('gpu') or {}).get('mean_power_w'))} W "
            f"with the benchmark process alive ({_fmt(((record.get('idle_before_jax') or {}).get('gpu') or {}).get('mean_power_w'))} W "
            "before it touched the GPU)."
        )
    cpu_idle = idle.get("cpu_rapl_mean_power_w")
    lines.append(
        f"CPU: {record['environment']['machine']['cpu_model']}; RAPL package energy "
        + (f"readable, idle {_fmt(cpu_idle)} W." if cpu_idle is not None else "not readable.")
    )
    lines += [
        "",
        "Per-chain columns divide by the number of chains run in parallel in one call. Energies are",
        "for the whole device (idle power included) unless marked above idle.",
        "",
    ]
    energy_key = "gpu_measured" if device == "gpu" else "cpu_rapl"
    idle_key = "gpu_above_idle" if device == "gpu" else "cpu_rapl_above_idle"
    head = [
        "algorithm",
        "chains",
        "time/call",
        "time/chain",
        "mean power",
        "util",
        "energy/call",
        "energy/chain",
        "energy/chain above idle",
    ]
    if device == "gpu":
        head.append("host CPU energy/chain")
    head += ["score mean ± std (best)", "matches paper"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in record["results"]:
        if r["status"] != "ok":
            lines.append(f"| {r['algorithm']} | {r['n_chains']} | {r['status']}: {r.get('detail', '')} |")
            continue
        e, q = r["energy"], r["quality"]
        if device == "gpu":
            readings = r["readings"]["gpu"] or {}
            measured = e.get("gpu_measured_j_per_call")
            power = None if measured is None else measured / r["time_per_call_s"]
            util = readings.get("mean_utilisation_pct")
        else:
            power, util = r["readings"].get("cpu_rapl_mean_power_w"), None
        row = [
            r["algorithm"],
            str(r["n_chains"]),
            _si(r["time_per_call_s"], "s"),
            _si(r["time_per_chain_s"], "s"),
            f"{_fmt(power)} W",
            "n/a" if util is None else f"{util:.0f}%",
            _si(e.get(f"{energy_key}_j_per_call"), "J"),
            _si(e.get(f"{energy_key}_j_per_chain"), "J"),
            _si(e.get(f"{idle_key}_j_per_chain"), "J"),
        ]
        if device == "gpu":
            row.append(_si(e.get("cpu_rapl_j_per_chain"), "J"))
        match = q.get("matches_paper")
        row += [
            f"{q['mean']:.1f} ± {q['std']:.1f} ({q['best']:.1f})",
            "n/a" if match is None else ("yes" if match else "**NO**"),
        ]
        lines.append("| " + " | ".join(row) + " |")
    reference = record.get("reference_matmul")
    if reference and reference.get("status") == "ok":
        per_flop = reference["joules_per_flop"]
        key, idle_key = ("gpu_measured", "gpu_above_idle") if device == "gpu" else ("cpu_rapl", "cpu_rapl_above_idle")
        reference_line = (
            f"Full-load reference (float32 matrix products, n = {reference['matrix_size']}): "
            f"{reference['achieved_flops_per_s'] / 1e12:.2f} TFLOP/s, {_si(per_flop.get(key), 'J')} per FLOP "
            f"measured, {_si(per_flop.get(idle_key), 'J')} above idle; relative error of the product "
            f"{reference.get('relative_rms_error_vs_float64', float('nan')):.1e}."
        )
        lines += ["", reference_line]
    elif reference:
        lines += ["", f"Full-load reference: {reference['status']} ({reference.get('detail', '')})"]
    lines += ["", "Warnings:"] + ([f"- {w}" for w in record["warnings"]] or ["- none"])
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="where JAX computes (default: gpu)")
    p.add_argument(
        "--gpu",
        default=None,
        help="GPU to benchmark: NVML index (as in nvidia-smi) or GPU UUID.\n"
        "Default: first entry of CUDA_VISIBLE_DEVICES, else index 0.",
    )
    p.add_argument("--algorithms", default="potts,ising,ga", help="comma-separated subset of potts,ising,ga")
    p.add_argument(
        "--chains",
        default=None,
        help="chain counts for Potts and Ising, ascending (default: 1,8,64,512,4096,32768 on GPU,\n"
        "1,8,64,512 on CPU). A count is skipped if it runs out of memory or would be too slow.",
    )
    p.add_argument(
        "--ga-chains",
        default=None,
        help="chain counts for the GA, whose memory use per chain is 200 times larger\n"
        "(default: 1,8,64,512,4096 on GPU, 1,8,64 on CPU)",
    )
    p.add_argument("--min-seconds", type=float, default=20.0, help="length of each measurement window")
    p.add_argument("--min-reps", type=int, default=3, help="least number of runs in a window")
    p.add_argument(
        "--max-call-seconds",
        type=float,
        default=120.0,
        help="stop increasing an algorithm's chain count once one run is predicted to take longer",
    )
    p.add_argument("--ramp-seconds", type=float, default=3.0, help="load applied before each window opens")
    p.add_argument(
        "--idle-seconds",
        type=float,
        default=10.0,
        help="length of each idle-power reading (one before every measurement window)",
    )
    p.add_argument("--idle-settle-seconds", type=float, default=5.0, help="rest before each idle-power reading")
    p.add_argument(
        "--matmul-size",
        type=int,
        default=None,
        help="n of the n x n float32 matrix product used as a full-load reference\n"
        "(default: 16384 on GPU, 4096 on CPU; 0 skips it)",
    )
    p.add_argument("--sample-interval", type=float, default=0.1, help="power sampling period in seconds")
    p.add_argument("--seed", type=int, default=1000, help="first seed; every run uses the next integer")
    p.add_argument("--label", default=None, help="name of the output directory (default: device, host, time)")
    p.add_argument("--output-dir", default=str(BENCH_DIR / "results"), help="where the output directory is made")
    p.add_argument("--quick", action="store_true", help="smoke test with reduced workloads; not for the paper")
    p.add_argument("--allow-no-power", action="store_true", help="run even if no power reading is available")
    p.add_argument("--allow-shared-gpu", action="store_true", help="run even if other processes use the GPU")
    return p.parse_args()


def main() -> int:
    global _LOG_FILE
    args = parse_args()
    warnings: list[str] = []

    # ---- device selection, before JAX is imported ----
    gpu: GpuProbe | None = None
    if args.device == "gpu":
        gpu = select_gpu(args.gpu)
        if gpu is None and not args.allow_no_power:
            print(
                "No GPU power reading: NVML could not be used. Fix that (bench/README.md, 'If something\n"
                "does not fit your machine'), or pass --allow-no-power to record timings only.",
                file=sys.stderr,
            )
            return 2
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    # Who is on the GPU before we start, and how much memory is in use (for the checks below).
    processes_before = gpu.processes() if gpu is not None else None
    memory_before_mib = gpu.memory_used_mib() if gpu is not None else None
    if processes_before and not args.allow_shared_gpu:
        print(
            f"Other processes are using this GPU: {processes_before}.\n"
            "The GPU must be otherwise idle (or pass --allow-shared-gpu).",
            file=sys.stderr,
        )
        return 2
    rapl = RaplProbe()
    if args.device == "cpu" and not rapl.available and not args.allow_no_power:
        print(
            f"No CPU energy reading: {rapl.reason}. See bench/README.md, 'The CPU run', or pass\n"
            "--allow-no-power to record timings only.",
            file=sys.stderr,
        )
        return 2

    # Power before JAX creates its CUDA context. A GPU can draw much more once a process
    # holds a context on it (an RTX 3090 went from 18 W to about 108 W), so "idle" below, read
    # with the benchmark process alive, is not the draw of an unused GPU; this reading is.
    monitor = EnergyMonitor(gpu, rapl, args.sample_interval)
    idle_before_jax = measure_idle(monitor, 0.0, 2.0 if args.quick else 5.0)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import jax

    backend = jax.default_backend()
    if backend != args.device:
        # JAX falls back to the CPU with only a warning when CUDA does not initialise.
        print(f"JAX is computing on {backend!r}, not on {args.device!r}: refusing to benchmark.", file=sys.stderr)
        return 2

    # ---- output directory ----
    cpu_model = _cpu_model() or "cpu"
    device_name = gpu.name if gpu is not None else ("gpu" if args.device == "gpu" else cpu_model)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = args.label or f"{_slug(device_name)}_{_slug(socket.gethostname())}_{stamp}"
    out_dir = Path(args.output_dir) / ("_quick" if args.quick else "") / label
    out_dir.mkdir(parents=True, exist_ok=False)
    _LOG_FILE = out_dir / "run.log"
    log(f"Output directory: {out_dir}")

    # ---- settings ----
    potts_hp, ising_hp, ga_hp = dict(POTTS), dict(ISING), dict(GA)
    if args.quick:
        ising_hp["sweeps_per_step"] = QUICK_OVERRIDES["ising_sweeps_per_step"]
        ga_hp["n_generations"] = QUICK_OVERRIDES["ga_n_generations"]
        (args.min_seconds, args.idle_seconds, args.idle_settle_seconds, args.ramp_seconds) = 2.0, 2.0, 1.0, 0.5
    if args.matmul_size is None:
        args.matmul_size = 2048 if args.quick else (16384 if args.device == "gpu" else 4096)
    hps = {"potts": potts_hp, "ising": ising_hp, "ga": ga_hp}
    default_chains = "1,8,64,512,4096,32768" if args.device == "gpu" else "1,8,64,512"
    default_ga_chains = "1,8,64,512,4096" if args.device == "gpu" else "1,8,64"
    if args.quick:
        default_chains = default_ga_chains = "1,8"
    chains = sorted(int(c) for c in (args.chains or default_chains).split(","))
    ga_chains = sorted(int(c) for c in (args.ga_chains or default_ga_chains).split(","))
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    unknown = [a for a in algorithms if a not in BUILDERS]
    if unknown:
        print(f"Unknown algorithms: {unknown}", file=sys.stderr)
        return 2

    record: dict[str, Any] = {
        "schema": SCHEMA,
        "label": label,
        "quick": args.quick,
        "device": args.device,
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "finished": None,
        "environment": environment_record(out_dir, gpu),
        "gpu": gpu.static_info() if gpu is not None else None,
        "cpu_rapl": {"available": rapl.available, "reason": rapl.reason, "domains": [d["name"] for d in rapl.domains]},
        "settings": {
            "problem": PROBLEM,
            "hyperparameters": hps,
            "chains": {"potts": chains, "ising": chains, "ga": ga_chains},
            "measurement": {
                k: getattr(args, k)
                for k in (
                    "min_seconds",
                    "min_reps",
                    "max_call_seconds",
                    "ramp_seconds",
                    "idle_seconds",
                    "idle_settle_seconds",
                    "matmul_size",
                    "sample_interval",
                    "seed",
                )
            },
            "jax_backend": backend,
            "jax_devices": [str(d) for d in jax.devices()],
            "jax_x64": bool(jax.config.jax_enable_x64),
        },
        "warnings": warnings,
        "idle_before_jax": idle_before_jax,
        "idle_before": None,
        "idle_after": None,
        "results": [],
        "reference_matmul": None,
    }
    write_json(out_dir / "results.json", record)
    code = record["environment"]["code"]
    log(f"Code: commit {code['commit']}, dirty={code['dirty']}; JAX {jax.__version__} on {jax.devices()}")
    if code["dirty"] is not False:
        warnings.append("The working tree differs from the recorded commit (or git was unavailable); see code.diff.")
    if len(jax.devices()) != 1:
        warnings.append(f"JAX sees {len(jax.devices())} devices; only the first one is used and measured.")

    # ---- GPU sanity checks ----
    if gpu is not None:
        info = record["gpu"]
        log(f"GPU: {info['name']} [{info['uuid']}], driver {info['driver_version']}, limit {info['power_limit_w']} W")
        log(f"     energy counter: {gpu.has_energy_counter}, instantaneous power field: {gpu.has_instant_power}")
        if gpu.power_w() is None and not args.allow_no_power:
            print("NVML does not report power for this GPU; see bench/README.md.", file=sys.stderr)
            return 2
        record["gpu"]["processes_before_start"] = processes_before
        if processes_before:
            warnings.append(f"Other processes were using this GPU at the start: {processes_before}")
        if not gpu.has_energy_counter:
            warnings.append("No NVML energy counter: GPU energy is mean sampled power x time.")
        if gpu.power_w() is None:
            warnings.append("NVML reports no power for this GPU: the energy counter cannot be cross-checked.")
        if (
            info["power_limit_w"]
            and info["power_default_limit_w"]
            and info["power_limit_w"] < info["power_default_limit_w"]
        ):
            warnings.append(
                f"The GPU's power limit ({info['power_limit_w']} W) is below its default ({info['power_default_limit_w']} W)."
            )
        # JAX must be on the GPU we read. Once JAX has computed something, that GPU has one
        # more process than before, or (where NVML cannot list processes) more memory in use.
        jax.block_until_ready(jax.numpy.ones((4096, 4096)) @ jax.numpy.ones((4096, 4096)))
        processes_now = gpu.processes()
        memory_now_mib = gpu.memory_used_mib()
        by_process = by_memory = False
        if processes_before is not None and processes_now is not None:
            by_process = len(processes_now) > len(processes_before)
        if memory_before_mib is not None and memory_now_mib is not None:
            by_memory = memory_now_mib - memory_before_mib > 50
        record["gpu"]["jax_binding_verified"] = bool(by_process or by_memory)
        if not (by_process or by_memory):
            warnings.append(
                "Could not confirm that JAX runs on the measured GPU: after a JAX computation NVML shows "
                f"no new process on it and its memory use went {memory_before_mib} -> {memory_now_mib} MiB. "
                "Check with nvidia-smi during the run that this process is on that GPU."
            )
    if not rapl.available:
        log(f"CPU RAPL energy is not readable ({rapl.reason}); host CPU energy will be missing.")

    # ---- idle power ----
    log(f"Measuring idle power for {args.idle_seconds:.0f} s ...")
    record["idle_before"] = idle = measure_idle(monitor, args.idle_settle_seconds, args.idle_seconds)
    idle_gpu_w = (idle.get("gpu") or {}).get("mean_power_w")
    log(f"  idle: GPU {_fmt(idle_gpu_w)} W, CPU {_fmt(idle.get('cpu_rapl_mean_power_w'))} W")
    idle_util = (idle.get("gpu") or {}).get("mean_utilisation_pct")
    if idle_util is not None and idle_util > 5:
        warnings.append(
            f"The GPU was {idle_util:.0f}% utilised while this benchmark was idle: is something else using it?"
        )
    write_json(out_dir / "results.json", record)

    # ---- the sweep ----
    seeds = SeedCounter(args.seed)
    counter_windows, counter_ratios = 0, []
    power_limit_w = (record["gpu"] or {}).get("power_limit_w")
    for algorithm in algorithms:
        previous: dict[str, Any] | None = None
        for n_chains in ga_chains if algorithm == "ga" else chains:
            if previous is not None:
                predicted = previous["time_per_call_s"] * n_chains / previous["n_chains"]
                if predicted > args.max_call_seconds:
                    detail = f"predicted {predicted:.0f} s per run > --max-call-seconds {args.max_call_seconds:.0f}"
                    record["results"].append(
                        {"algorithm": algorithm, "n_chains": n_chains, "status": "skipped_too_slow", "detail": detail}
                    )
                    log(f"[{algorithm} x{n_chains}] skipped: {detail}")
                    break
            log(f"[{algorithm} x{n_chains}] compiling ...")
            try:
                result = measure_config(algorithm, n_chains, hps[algorithm], monitor, args, seeds)
            except Exception as e:  # noqa: BLE001 - one failed configuration must not lose the others
                status = "out_of_memory" if _is_oom(e) else "error"
                record["results"].append(
                    {
                        "algorithm": algorithm,
                        "n_chains": n_chains,
                        "status": status,
                        "detail": f"{type(e).__name__}: {str(e)[:300]}",
                        "traceback": traceback.format_exc()[-4000:],
                    }
                )
                log(f"[{algorithm} x{n_chains}] {status}: {type(e).__name__}: {str(e)[:300]}")
                if status == "error":
                    warnings.append(f"{algorithm} x{n_chains} failed with {type(e).__name__}; see results.json.")
                write_json(out_dir / "results.json", record)
                gc.collect()
                jax.clear_caches()
                break
            derive_energies(result, power_limit_w)
            check_quality(result, args.quick)
            record["results"].append(result)
            previous = result
            e, q = result["energy"], result["quality"]
            primary = e.get("gpu_measured_j_per_chain", e.get("cpu_rapl_j_per_chain"))
            log(
                f"[{algorithm} x{n_chains}] {result['reps']} runs in {result['window_s']:.1f} s: "
                f"{_si(result['time_per_call_s'], 's')}/run, {_si(primary, 'J')}/chain, "
                f"score {q['mean']:.1f} ± {q['std']:.1f} (best {q['best']:.1f})"
            )
            if q.get("matches_paper") is False:
                warnings.append(
                    f"{algorithm} x{n_chains}: mean score {q['mean']:.1f} is not within "
                    f"{q['paper']['allowed_deviation_of_mean']:.1f} of the paper's {q['paper']['mean']}. "
                    "The benchmark may not be running the paper's algorithm."
                )
            for window_readings in (result["readings"].get("gpu"), result["idle"].get("gpu")):
                if window_readings and window_readings["energy_counter_j"] is not None:
                    counter_windows += 1
                    if not _counter_trusted(window_readings):
                        counter_ratios.append(window_readings["counter_vs_sampled_ratio"])
            write_json(out_dir / "results.json", record)
        gc.collect()
        jax.clear_caches()

    if counter_ratios:
        warnings.append(
            f"The GPU's energy counter disagreed with its sampled power in {len(counter_ratios)} of {counter_windows} "
            f"windows (counter / sampled between {min(counter_ratios):.2f} and {max(counter_ratios):.2f}); the affected "
            "configurations use sampled power x time instead (energy.gpu_source)."
        )

    # ---- idle power again ----
    log(f"Measuring idle power again for {args.idle_seconds:.0f} s ...")
    record["idle_after"] = idle_after = measure_idle(monitor, 2 * args.idle_settle_seconds, args.idle_seconds)
    idle_after_gpu_w = (idle_after.get("gpu") or {}).get("mean_power_w")
    if idle_gpu_w and idle_after_gpu_w and abs(idle_after_gpu_w - idle_gpu_w) > max(3.0, 0.05 * idle_gpu_w):
        warnings.append(
            f"GPU idle power moved from {idle_gpu_w:.1f} W at the start to {idle_after_gpu_w:.1f} W at the end. "
            "Each configuration subtracts the idle reading taken just before it, so this is information "
            "about the machine's stability, not an error in itself."
        )
    write_json(out_dir / "results.json", record)

    # ---- full-load reference: float32 matrix products ----
    if args.matmul_size > 0:
        log(f"[matmul_float32 n={args.matmul_size}] ...")
        try:
            reference = measure_matmul(args.matmul_size, monitor, args, power_limit_w)
            per_flop = reference["joules_per_flop"]
            primary = per_flop.get("gpu_measured", per_flop.get("cpu_rapl"))
            log(
                f"[matmul_float32 n={args.matmul_size}] {reference['achieved_flops_per_s'] / 1e12:.2f} TFLOP/s, "
                f"{_si(primary, 'J')}/FLOP"
            )
        except Exception as e:  # noqa: BLE001 - the reference must not lose the sweep's results
            reference = {
                "algorithm": "matmul_float32",
                "matrix_size": args.matmul_size,
                "status": "out_of_memory" if _is_oom(e) else "error",
                "detail": f"{type(e).__name__}: {str(e)[:300]}",
            }
            log(f"[matmul_float32] {reference['status']}: {reference['detail']}")
        record["reference_matmul"] = reference

    record["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(out_dir / "results.json", record)
    summary = summary_markdown(record)
    (out_dir / "summary.md").write_text(summary)
    log("")
    log(summary)
    log(f"Wrote {out_dir}/results.json and summary.md")
    ok = [r for r in record["results"] if r["status"] == "ok"]
    return 0 if ok and not any(r["status"] == "error" for r in record["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
