"""Fill the per-GPU tables of S1 Text from the benchmark results.

Reads bench/results/all_runs.json (made by bench/summarise_results.py) and rewrites the rows
between the "% BEGIN generated <name>" and "% END generated <name>" comments of S1_Text.tex.

    python3 bench/summarise_results.py && python3 paper/plos/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = json.loads((HERE.parents[1] / "bench" / "results" / "all_runs.json").read_text())
NAMES = {
    "NVIDIA GeForce RTX 3090": "RTX 3090",
    "NVIDIA A100-SXM4-80GB": "A100 (80 GB)",
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": "RTX PRO 6000 Blackwell Max-Q",
    "NVIDIA B300 SXM6 AC": "B300",
    "NVIDIA GeForce RTX 4080 Laptop GPU": "RTX 4080 Laptop",
}
ORDER = list(NAMES)


def si(value: float, unit: str) -> str:
    """Two significant figures with an SI prefix, e.g. 0.000665 J -> 670 µJ."""
    for factor, prefix in ((1.0, ""), (1e-3, "m"), (1e-6, r"\textmu "), (1e-9, "n"), (1e-12, "p")):
        if abs(value) >= factor:
            scaled = float(f"{value / factor:.2g}")
            digits = 1 if scaled < 10 else 0
            return f"{scaled:.{digits}f}~{prefix}{unit}"
    raise ValueError(value)


def main() -> None:
    runs = sorted(RUNS, key=lambda r: ORDER.index(r["gpu"]))
    best, single = [], []
    for run in runs:
        a = run["algorithms"]
        cells = [NAMES[run["gpu"]], f"{run['power_limit_w']:.0f}", f"{run['idle_w']:.0f}"]
        for name in ("potts", "ising", "ga"):
            cells.append(f"{si(a[name]['best_j_per_chain'], 'J')} ({a[name]['best_chains']})")
        cells.append(f"{run['matmul_j_per_flop'] * 1e12:.2g}")
        best.append(" & ".join(cells) + r" \\")
        cells = [NAMES[run["gpu"]]]
        for name in ("potts", "ising", "ga"):
            cells.append(f"{si(a[name]['single_time_s'], 's')}, {si(a[name]['single_j'], 'J')}")
        single.append(" & ".join(cells) + r" \\")
    path = HERE / "S1_Text.tex"
    text = path.read_text()
    for name, rows in (("gpu_best", best), ("gpu_single", single)):
        begin, end = f"% BEGIN generated {name}\n", f"% END generated {name}\n"
        head, rest = text.split(begin)
        text = head + begin + "\n".join(rows) + "\n" + end + rest.split(end)[1]
    path.write_text(text)
    print("\n".join(best), "\n", "\n".join(single), sep="")
    for name in ("potts", "ising", "ga"):
        lo = min(r["algorithms"][name]["best_j_per_chain"] for r in runs)
        hi = max(r["algorithms"][name]["best_j_per_chain"] for r in runs)
        slo = min(r["algorithms"][name]["single_j"] for r in runs)
        shi = max(r["algorithms"][name]["single_j"] for r in runs)
        above = [r["algorithms"][name]["best_above_idle_j_per_chain"] for r in runs]
        print(f"% {name}: best {lo:.3g}-{hi:.3g} J (ratio to 5.78 uJ: {lo / 5.78e-6:.3g}-{hi / 5.78e-6:.3g}); "
              f"single {slo:.3g}-{shi:.3g} J; above idle {min(above):.3g}-{max(above):.3g} J")  # fmt: skip


if __name__ == "__main__":
    main()
