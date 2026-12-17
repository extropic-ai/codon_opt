"""Size and connectivity of the Ising graph of the spike-protein problem (domain-wall encoding).

Prints the numbers the paper quotes: spins, couplings within and between amino acid positions,
how many of the latter are non-zero at the standard weights, and the degree distribution.

    uv run python bench/ising_graph_stats.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_energy_benchmark as bench

from ising.dwc import compute_ising_couplings, compute_spin_layout
from problem import compute_pairwise_penalties, compute_unary_biases


def main() -> None:
    problem = bench.make_problem()  # the paper's standard setting
    _, counts = compute_unary_biases(problem, linear_gc_coeff=0.0)
    pos_of_spin, _, _, _ = compute_spin_layout(counts)
    within, _, between, weights = compute_ising_couplings(compute_pairwise_penalties(problem), counts, 1.0)
    weights = np.asarray(weights)
    n_spins = len(pos_of_spin)
    degree: Counter[int] = Counter()
    for a, b in list(within) + list(between):
        degree[a] += 1
        degree[b] += 1
    n_edges = len(within) + len(between)
    print(f"positions {len(counts)}, codons per position {sorted(Counter(counts).items())}")
    print(f"spins {n_spins} ({n_spins / len(counts):.2f} per position)")
    print(f"couplings {n_edges}: {len(within)} within positions, {len(between)} between adjacent positions")
    print(f"non-zero couplings between positions at the standard weights: {int((np.abs(weights) > 1e-9).sum())}")
    print(f"degree: max {max(degree.values())}, mean {2 * n_edges / n_spins:.2f}")
    print(f"degree histogram {sorted(Counter(degree.values()).items())}")


if __name__ == "__main__":
    main()
