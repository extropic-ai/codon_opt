"""Draw the energy comparison figure of the paper from the benchmark results.

Reads bench/results/all_runs.json (made by bench/summarise_results.py) for the GPU measurements;
the chip estimate and the CPU measurement are the constants below, which must agree with the
manuscript. Writes energy_comparison.pdf and Fig3.tif next to this script.

    MPLBACKEND=Agg uv run python paper/plos/figures/make_energy_figure.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
RUNS = json.loads((HERE.parents[2] / "bench" / "results" / "all_runs.json").read_text())

# Thermodynamic chip, Eq (1) of the manuscript: joules per run.
# Twice the published 7.09 fJ per update, for four update phases instead of two.
TSU_SAMPLING = 2e4 * 3147 * 2 * 7.09e-15
TSU_TOTAL = TSU_SAMPLING + 10 * 3147 * 153.6e-12 + 10 * 3147 * 1.692e-12
# CPU baseline, joules per run (bench/cpu/cpu_baseline.py).
# Median over three windows with all 32 threads busy (bench/results/cpu_*_20261217-123830).
CPU_POTTS = 1.72e-3

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"


def label(values: list[float]) -> str:
    """The value, or the range of the values, in the unit of the largest (at least µJ)."""
    factor, unit = next((f, u) for f, u in ((1.0, "J"), (1e-3, "mJ"), (1e-6, "µJ")) if max(values) >= f or f == 1e-6)
    numbers = [f"{float(f'{v / factor:.2g}'):g}" for v in (values[0], values[-1])[: min(len(values), 2)]]
    return "–".join(numbers) + f" {unit}"


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    per_gpu = {
        name: sorted(r["algorithms"][name]["best_j_per_chain"] for r in RUNS) for name in ("potts", "ising", "ga")
    }
    rows = [
        ("Ising sampler, TSU\n(sampling only)", [TSU_SAMPLING], BLUE),
        ("Ising sampler, TSU\n(with programming and readout)", [TSU_TOTAL], BLUE),
        ("Potts sampler, GPU", per_gpu["potts"], ORANGE),
        ("Ising sampler, GPU", per_gpu["ising"], ORANGE),
        ("Genetic algorithm, GPU", per_gpu["ga"], ORANGE),
    ]
    if CPU_POTTS is not None:
        rows.insert(3, ("Potts sampler, CPU", [CPU_POTTS], ORANGE))

    fig, ax = plt.subplots(figsize=(6.5, 0.48 * len(rows) + 0.9))
    for y, (_, values, color) in enumerate(rows):
        estimate = color == BLUE
        if len(values) > 1:
            ax.plot([values[0], values[-1]], [y, y], color=color, linewidth=1, alpha=0.5, zorder=2)
        ax.scatter(
            values,
            [y] * len(values),
            s=42 if estimate else 16,
            marker="D" if estimate else "o",
            facecolor="white" if estimate else color,
            edgecolor=color,
            linewidth=1.6 if estimate else 0.0,
            zorder=3,
        )
        ax.annotate(label(values), (values[-1], y), xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-7, 1e3)
    ax.set_xticks([1e-6, 1e-3, 1.0], ["1 µJ", "1 mJ", "1 J"])
    ax.set_xlabel("Energy per optimization run (one chain), log scale", color=GREY)
    ax.grid(axis="x", which="major", color="#e4e4e4", linewidth=0.8, zorder=0)
    ax.tick_params(axis="x", which="both", colors=GREY, length=0)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.minorticks_off()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    handles = [
        Line2D(
            [], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.6
        ),
        Line2D([], [], marker="o", color=ORANGE, linewidth=2, markerfacecolor=ORANGE, markeredgecolor="white"),
    ]
    labels = ["Thermodynamic chip (estimate)", "Conventional hardware (measured; one marker per device)"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=1, frameon=False, labelcolor=INK)
    fig.savefig(HERE / "energy_comparison.pdf", bbox_inches="tight")
    # PLOS wants TIFF without an alpha channel: render to PNG, then flatten to RGB.
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=600, bbox_inches="tight", facecolor="white")
    image = Image.open(buffer).convert("RGB")
    image.save(HERE / "Fig3.tif", compression="tiff_lzw", dpi=(600, 600))


if __name__ == "__main__":
    main()
