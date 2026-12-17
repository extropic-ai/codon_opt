"""CPU energy baseline: a native implementation of the paper's Potts annealing run.

Builds `potts_cpu.c`, checks that its solutions score like the paper's Potts model (Table 1),
and measures the time and, where the RAPL counters are readable, the CPU package energy of one
optimisation run: on one thread and on all threads. It also times the exact dynamic-programming
solution of the chain part of the objective. `bench/README.md` ("The CPU baseline") explains
why and how to read the numbers.

    uv run python bench/cpu/cpu_baseline.py

RAPL is root-only on most kernels; until the next reboot,
`sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj` makes it readable. Without it the
script records timings only.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # scoring only; never touch a GPU

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE.parent))

import gpu_energy_benchmark as bench

SOURCE = HERE / "potts_cpu.c"
CFLAGS = ["-O3", "-march=native", "-ffast-math", "-fopenmp"]


def export_tables(path: Path) -> dict[str, Any]:
    """Write the problem's weights in the layout `load_tables` of potts_cpu.c reads."""
    from problem import MAX_SYNONYMOUS_CODONS, compute_pairwise_penalties, compute_unary_biases

    problem = bench.make_problem()
    hp = bench.POTTS
    if hp["sweeps_per_step"] != 1:
        raise SystemExit("potts_cpu.c does one sweep per annealing step")
    base, counts = compute_unary_biases(problem, linear_gc_coeff=0.0)
    with_gc, _ = compute_unary_biases(problem, linear_gc_coeff=1.0)
    base = np.asarray(base, dtype=np.float32)
    gc = np.asarray(with_gc, dtype=np.float32) - base
    pairwise = np.asarray(compute_pairwise_penalties(problem), dtype=np.float32)
    n_pos, n_states = base.shape
    assert n_states == MAX_SYNONYMOUS_CODONS and pairwise.shape == (n_pos - 1, n_states, n_states)
    # The same schedule as build_potts in the GPU benchmark.
    betas = np.logspace(np.log10(hp["beta_min"]), np.log10(hp["beta_max"]), hp["n_anneal_steps"])
    with open(path, "wb") as f:
        f.write(np.array([n_pos, n_states, len(betas)], dtype="<i4").tobytes())
        params = [problem.target_gc_fraction, problem.weight_gc, hp["gc_coeff_adapt_mult"]]
        f.write(np.array(params, dtype="<f8").tobytes())
        f.write(betas.astype("<f8").tobytes())
        f.write(np.array(counts, dtype="<i4").tobytes())
        f.write(base.astype("<f4").tobytes())
        f.write(gc.astype("<f4").tobytes())
        f.write(pairwise.astype("<f4").tobytes())
    return {"n_positions": n_pos, "n_states": n_states, "betas": betas.tolist()}


def compile_binary(out: Path, compiler: str) -> dict[str, Any]:
    cmd = [compiler, *CFLAGS, "-o", str(out), str(SOURCE), "-lm"]
    subprocess.run(cmd, check=True)
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False).stdout
    return {"compiler": version.splitlines()[0] if version else compiler, "flags": CFLAGS}


def scores_of(states: np.ndarray) -> np.ndarray:
    from problem import create_energy_fn

    energy_fn = create_energy_fn(bench.make_problem())
    return np.asarray(energy_fn(states[:, None, :])["total"][:, 0])


def validate(binary: Path, tables: Path, tmp: Path, n_chains: int, seed: int) -> dict[str, Any]:
    """Score `n_chains` runs and the dynamic-programming solution with the repository's energy
    function, and compare the runs with the paper as the GPU benchmark does."""
    n_pos = bench.make_problem().seq_length
    out = tmp / "states.bin"
    subprocess.run([str(binary), str(tables), "sample", str(n_chains), str(seed), str(out)], check=True)
    states = np.fromfile(out, dtype=np.uint8).reshape(n_chains, n_pos)
    scores = scores_of(states)
    quality = {
        "n_chains_scored": n_chains,
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "best": float(scores.min()),
        "all_finite": bool(np.isfinite(scores).all()),
    }
    result = {"algorithm": "potts", "quality": quality}
    bench.check_quality(result, quick=False)
    subprocess.run([str(binary), str(tables), "dp", str(out)], check=True)
    dp_state = np.fromfile(out, dtype=np.uint8).reshape(1, n_pos)
    return {"potts": quality, "dp_score": float(scores_of(dp_state)[0])}


class Timer:
    """The binary in `time` mode: it loads its tables once and runs windows on request."""

    def __init__(self, binary: Path, tables: Path, what: str, threads: int):
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "true"}
        self.proc = subprocess.Popen(
            [str(binary), str(tables), "time", what, str(threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        if self.proc.stdout.readline().strip() != "READY":
            raise RuntimeError("potts_cpu did not start")

    def window(self, seconds: float, rapl: bench.RaplProbe) -> dict[str, Any]:
        before = rapl.read_uj() if rapl.available else None
        self.proc.stdin.write(f"{seconds}\n")
        self.proc.stdin.flush()
        runs, elapsed = self.proc.stdout.readline().split()
        after = rapl.read_uj() if rapl.available else None
        energy = rapl.delta_j(before, after) if before is not None and after is not None else None
        return {"runs": int(runs), "elapsed_s": float(elapsed), "cpu_energy_j": energy}

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def idle_power(rapl: bench.RaplProbe, settle_s: float, seconds: float) -> float | None:
    """Package power with the timing process alive but waiting, as in the GPU benchmark."""
    time.sleep(settle_s)
    if not rapl.available:
        return None
    before, start = rapl.read_uj(), time.perf_counter()
    time.sleep(seconds)
    after, stop = rapl.read_uj(), time.perf_counter()
    if before is None or after is None:
        return None
    return rapl.delta_j(before, after) / (stop - start)


def measure(binary: Path, tables: Path, what: str, threads: int, args: argparse.Namespace, rapl) -> dict[str, Any]:
    timer = Timer(binary, tables, what, threads)
    try:
        timer.window(1.0, rapl)  # warm caches and let the cores reach their working frequency
        windows = []
        for _ in range(args.repeats):
            idle_w = idle_power(rapl, args.settle_seconds, args.idle_seconds)
            w = timer.window(args.min_seconds, rapl)
            w["idle_power_w"] = idle_w
            w["time_per_run_s"] = w["elapsed_s"] * threads / w["runs"]  # per run on one thread
            w["runs_per_s"] = w["runs"] / w["elapsed_s"]
            if w["cpu_energy_j"] is not None:
                w["mean_power_w"] = w["cpu_energy_j"] / w["elapsed_s"]
                w["energy_per_run_j"] = w["cpu_energy_j"] / w["runs"]
                if idle_w is not None:
                    w["energy_per_run_above_idle_j"] = (w["cpu_energy_j"] - idle_w * w["elapsed_s"]) / w["runs"]
            windows.append(w)
            bench.log(
                f"[{what} x{threads} threads] {w['runs']} runs in {w['elapsed_s']:.1f} s: "
                f"{bench._si(w['time_per_run_s'], 's')}/run per thread, "
                f"{bench._si(w.get('energy_per_run_j'), 'J')}/run"
            )
    finally:
        timer.close()

    def median(key: str) -> float | None:
        values = [w[key] for w in windows if w.get(key) is not None]
        return float(np.median(values)) if values else None

    keys = ["time_per_run_s", "runs_per_s", "mean_power_w", "idle_power_w", "energy_per_run_j"]
    keys.append("energy_per_run_above_idle_j")
    return {"what": what, "threads": threads, "windows": windows, "median": {k: median(k) for k in keys}}


def summary_markdown(record: dict[str, Any]) -> str:
    si = bench._si
    q = record["validation"]["potts"]
    lines = [
        f"# CPU baseline: {record['label']}",
        "",
        (
            f"CPU: {record['machine']['cpu_model']} ({record['machine']['cpu_logical_cores']} logical cores); "
            f"{record['build']['compiler']}, flags `{' '.join(record['build']['flags'])}`."
        ),
        f"RAPL package energy: {'read' if record['rapl_available'] else 'not readable (' + str(record['rapl_reason']) + ')'}.",
        "",
        (
            f"Potts annealing, {q['n_chains_scored']} chains: score {q['mean']:.1f} ± {q['std']:.1f} "
            f"(best {q['best']:.1f}); matches paper: {'yes' if q['matches_paper'] else 'NO'}. "
            f"Dynamic-programming solution: score {record['validation']['dp_score']:.2f}."
        ),
        "",
        (
            "Medians over the measurement windows. Time per run is per thread; energy is the CPU "
            "package (cores, caches, integrated graphics; no memory, no rest of the machine)."
        ),
        "",
        "| workload | threads | time/run | runs/s | mean power | idle power | energy/run | energy/run above idle |",
        "|---|---|---|---|---|---|---|---|",
    ]
    names = {"potts": "Potts annealing run", "dp": "dynamic programming"}
    for m in record["measurements"]:
        d = m["median"]
        power = "n/a" if d["mean_power_w"] is None else f"{d['mean_power_w']:.1f} W"
        idle = "n/a" if d["idle_power_w"] is None else f"{d['idle_power_w']:.1f} W"
        lines.append(
            f"| {names[m['what']]} | {m['threads']} | {si(d['time_per_run_s'], 's')} | {d['runs_per_s']:.4g} | "
            f"{power} | {idle} | {si(d['energy_per_run_j'], 'J')} | {si(d['energy_per_run_above_idle_j'], 'J')} |"
        )
    return "\n".join(lines) + "\n"


def code_state(out_dir: Path) -> dict[str, Any]:
    """The GPU benchmark's record of commit and working tree, with this run's own source file
    as the snapshot (copied in `main`) instead of the GPU script."""
    state = bench.code_state(out_dir)
    (out_dir / "benchmark_script_snapshot.py").unlink(missing_ok=True)
    state["script_snapshot"] = "potts_cpu_snapshot.c"
    return state


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-seconds", type=float, default=20.0, help="length of one measurement window")
    p.add_argument("--repeats", type=int, default=3, help="windows per configuration")
    p.add_argument("--settle-seconds", type=float, default=5.0)
    p.add_argument("--idle-seconds", type=float, default=10.0)
    p.add_argument("--threads", default=None, help="comma-separated thread counts (default: 1 and all)")
    p.add_argument("--chains", type=int, default=512, help="chains scored against the paper")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compiler", default=os.environ.get("CC", "cc"))
    p.add_argument("--allow-no-power", action="store_true", help="record timings if RAPL is unreadable")
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rapl = bench.RaplProbe()
    if not rapl.available and not args.allow_no_power:
        print(f"CPU RAPL energy is not readable ({rapl.reason}).\nSee this script's docstring, or pass "
              "--allow-no-power to record timings only.")  # fmt: skip
        return 2
    n_logical = len(os.sched_getaffinity(0))
    threads = [int(t) for t in args.threads.split(",")] if args.threads else [1, n_logical]
    label = f"cpu_{bench._slug(bench._cpu_model() or 'cpu')}_{bench._slug(socket.gethostname())}"
    label += f"_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir = args.output_dir or REPO_ROOT / "bench" / "results" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    bench._LOG_FILE = out_dir / "run.log"

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        binary, tables = tmp / "potts_cpu", tmp / "tables.bin"
        build = compile_binary(binary, args.compiler)
        settings = export_tables(tables)
        validation = validate(binary, tables, tmp, args.chains, args.seed)
        q = validation["potts"]
        bench.log(f"Potts, {args.chains} chains: score {q['mean']:.2f} ± {q['std']:.2f} (best {q['best']:.2f}), "
                  f"matches paper: {q['matches_paper']}; dynamic programming: {validation['dp_score']:.2f}")  # fmt: skip
        measurements = [measure(binary, tables, what, t, args, rapl) for what in ("potts", "dp") for t in threads]

    record = {
        "schema": "codon_opt.cpu_baseline/1",
        "label": out_dir.name,
        "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": {"argv": list(sys.argv), "cwd": os.getcwd()},
        "code": code_state(out_dir),
        "machine": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_model": bench._cpu_model(),
            "cpu_logical_cores": os.cpu_count(),
            "cpu_cores_usable": n_logical,
        },
        "build": build,
        "settings": {"problem": bench.PROBLEM, "potts": bench.POTTS, **settings, "args": vars(args)},
        "rapl_available": rapl.available,
        "rapl_reason": rapl.reason,
        "rapl_domains": [d["name"] for d in rapl.domains],
        "validation": validation,
        "measurements": measurements,
    }
    shutil.copy2(SOURCE, out_dir / "potts_cpu_snapshot.c")
    bench.write_json(out_dir / "results.json", record)
    (out_dir / "summary.md").write_text(summary_markdown(record))
    bench.log("\n" + summary_markdown(record))
    return 0 if q["matches_paper"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
