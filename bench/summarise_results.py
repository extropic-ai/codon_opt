"""Collect the per-chain energies of all benchmark runs in bench/results/ into one table.

For every GPU run: the idle power, and for each optimiser the single-chain time and energy and
the lowest energy per chain over the chain counts tried (whole device, and above idle). Writes
`bench/results/all_runs.json`, which the energy figure and tables of the revised paper are made
from, and prints the table as Markdown.

    uv run python bench/summarise_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
ALGORITHMS = ("potts", "ising", "ga")


def summarise(path: Path) -> dict | None:
    record = json.loads(path.read_text())
    if record.get("quick") or record.get("device") != "gpu":
        return None
    gpu = record["gpu"]
    out = {
        "label": record["label"],
        "gpu": gpu["name"],
        "power_limit_w": gpu.get("power_limit_w"),
        "idle_w": record["idle_before"]["gpu"]["mean_power_w"],
        "algorithms": {},
    }
    matmul = record.get("reference_matmul") or {}
    energy = matmul.get("energy") or {}
    if matmul.get("status") == "ok":
        out["matmul_j_per_flop"] = energy["gpu_measured_j_per_call"] / matmul["flops_per_call"]
    for name in ALGORITHMS:
        rows = [r for r in record["results"] if r["algorithm"] == name and r["status"] == "ok"]
        if not all(r["quality"]["matches_paper"] for r in rows):
            raise SystemExit(f"{path}: a {name} configuration does not match the paper")
        single = next(r for r in rows if r["n_chains"] == 1)
        best = min(rows, key=lambda r: r["energy"]["gpu_measured_j_per_chain"])
        out["algorithms"][name] = {
            "energy_source": single["energy"]["gpu_source"],
            "single_time_s": single["time_per_call_s"],
            "single_j": single["energy"]["gpu_measured_j_per_chain"],
            "single_above_idle_j": single["energy"]["gpu_above_idle_j_per_chain"],
            "best_chains": best["n_chains"],
            "best_j_per_chain": best["energy"]["gpu_measured_j_per_chain"],
            "best_above_idle_j_per_chain": best["energy"]["gpu_above_idle_j_per_chain"],
            "best_time_per_chain_s": best["time_per_chain_s"],
            "best_mean_power_w": best["energy"]["gpu_measured_j_per_call"] / best["time_per_call_s"],
        }
    return out


def fmt(value: float, unit: str) -> str:
    for factor, prefix in ((1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")):
        if abs(value) >= factor:
            return f"{value / factor:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


def main() -> None:
    runs = [s for p in sorted(RESULTS.glob("*/results.json")) if (s := summarise(p)) is not None]
    runs.sort(key=lambda r: r["algorithms"]["potts"]["best_j_per_chain"])
    (RESULTS / "all_runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    print("| GPU | idle | algorithm | 1 chain: time, energy (above idle) | best: chains, energy/chain (above idle) |")
    print("|---|---|---|---|---|")
    for run in runs:
        for name, a in run["algorithms"].items():
            print(
                f"| {run['gpu']} | {run['idle_w']:.0f} W | {name} | {fmt(a['single_time_s'], 's')}, "
                f"{fmt(a['single_j'], 'J')} ({fmt(a['single_above_idle_j'], 'J')}) | ×{a['best_chains']}, "
                f"{fmt(a['best_j_per_chain'], 'J')} ({fmt(a['best_above_idle_j_per_chain'], 'J')}) |"
            )
        if "matmul_j_per_flop" in run:
            print(f"| {run['gpu']} | | matmul reference | {fmt(run['matmul_j_per_flop'], 'J')} per FLOP | |")


if __name__ == "__main__":
    main()
