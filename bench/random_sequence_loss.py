"""Loss of random codon sequences for the spike protein, as a scale for the paper's Table 1.

Draws the codon of every position uniformly at random from its synonymous codons and prints
the mean and standard deviation of the loss under the paper's standard and hard weights
(Note C of S1 Text: 573 +- 13 and 1,110 +- 30 over 1,000 sequences).

    uv run python bench/random_sequence_loss.py

Takes about two minutes on a laptop CPU (2,000 evaluations of the loss, not compiled).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from problem import SPIKE_PROTEIN_SEQ, CodonProblem, compute_energy, get_ecoli_codon_rarity_scores

SETTINGS = {"standard": {"weight_gc": 1.0, "weight_repeat": 0.1}, "hard": {"weight_gc": 2e4, "weight_repeat": 0.2}}
NUM_SEQUENCES = 1000


def main() -> None:
    sequence = "".join(ch for ch in SPIKE_PROTEIN_SEQ if ch.isalpha())
    rng = np.random.default_rng(0)
    for name, weights in SETTINGS.items():
        problem = CodonProblem(
            amino_acid_seq=sequence,
            codon_rarity_scores=get_ecoli_codon_rarity_scores(),
            target_gc_fraction=0.5,
            weight_codon_usage=0.1,
            **weights,
        )
        losses = []
        for _ in range(NUM_SEQUENCES):
            codons = [problem.codons_at(p)[rng.integers(problem.num_codons_at(p))] for p in range(problem.seq_length)]
            losses.append(float(compute_energy(problem, codons)))
        print(f"{name}: {np.mean(losses):.1f} +- {np.std(losses):.1f} over {NUM_SEQUENCES} random sequences")


if __name__ == "__main__":
    main()
