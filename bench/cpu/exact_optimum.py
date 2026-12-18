"""Exact minimum of the codon objective on the spike protein by dynamic programming.

The objective is a chain (usage and repeat terms) plus a function of the total GC count, so a
Viterbi recursion over the state (codon at this position, GC count so far) minimises it
exactly: the GC term is added at the end, where the count is known. Prints the minimum for the
paper's standard and hard weights, scored with the repository's own energy function.

    uv run python bench/cpu/exact_optimum.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from problem import (
    SPIKE_PROTEIN_SEQ,
    CodonProblem,
    compute_pairwise_penalties,
    compute_unary_biases,
    create_energy_fn,
    get_ecoli_codon_rarity_scores,
)

SETTINGS = {"standard": {"weight_gc": 1.0, "weight_repeat": 0.1}, "hard": {"weight_gc": 2e4, "weight_repeat": 0.2}}


def exact_minimum(problem: CodonProblem) -> np.ndarray:
    """Codon indices of a global minimiser of the full objective."""
    base, counts = compute_unary_biases(problem, linear_gc_coeff=0.0)
    with_gc, _ = compute_unary_biases(problem, linear_gc_coeff=1.0)
    unary = -np.asarray(base, dtype=np.float64)  # the repository stores weights = -energy
    gc = np.rint(np.asarray(with_gc, dtype=np.float64) - np.asarray(base, dtype=np.float64)).astype(int)
    pair = -np.asarray(compute_pairwise_penalties(problem), dtype=np.float64)
    n_pos, n_gc = len(counts), 3 * len(counts) + 1
    # value[c, g]: lowest chain energy of a prefix ending in codon c with GC count g
    value = np.full((6, n_gc), np.inf)
    for c in range(counts[0]):
        value[c, gc[0, c]] = unary[0, c]
    back = np.zeros((n_pos, 6, n_gc), dtype=np.int8)
    for p in range(1, n_pos):
        new = np.full((6, n_gc), np.inf)
        for c in range(counts[p]):
            cand = value[: counts[p - 1]] + pair[p - 1, : counts[p - 1], c][:, None]
            best_prev = cand.argmin(axis=0)
            best = cand[best_prev, np.arange(n_gc)] + unary[p, c]
            shift = gc[p, c]
            new[c, shift:] = best[: n_gc - shift]
            back[p, c, shift:] = best_prev[: n_gc - shift]
        value = new
    gc_term = problem.weight_gc * (np.arange(n_gc) / (3 * n_pos) - problem.target_gc_fraction) ** 2
    c, g = np.unravel_index(np.argmin(value + gc_term[None, :]), value.shape)
    state = np.zeros(n_pos, dtype=np.int64)
    for p in range(n_pos - 1, -1, -1):
        state[p] = c
        prev = back[p, c, g]
        g -= gc[p, c]
        c = prev
    return state


def main() -> None:
    seq = SPIKE_PROTEIN_SEQ.replace(" ", "").upper()
    for name, weights in SETTINGS.items():
        problem = CodonProblem(
            amino_acid_seq=seq,
            codon_rarity_scores=get_ecoli_codon_rarity_scores(),
            target_gc_fraction=0.5,
            weight_codon_usage=0.1,
            **weights,
        )
        state = exact_minimum(problem)
        terms = create_energy_fn(problem)(state[None, None, :])
        print(f"{name}: " + ", ".join(f"{k} {float(v[0, 0]):.4f}" for k, v in sorted(terms.items())))


if __name__ == "__main__":
    main()
