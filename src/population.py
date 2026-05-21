"""
population.py — Population management and fitness-weighted parent sampling.

Implements the Darwin Gödel Machine sampling strategy:
  - Organisms are sampled proportional to their fitness (sigmoid-scaled)
  - A novelty bonus favors organisms with fewer children
  - Dynamic midpoint tracking keeps the sigmoid in its useful range
  - All weights are strictly positive (even bad organisms get sampled occasionally)
"""

from __future__ import annotations

import numpy as np

from src.models import Organism, EvaluationResult


class Population:
    """
    Manages the population of organisms and their evaluation results.

    Core responsibilities:
      - Store (organism, evaluation_result) pairs
      - Sample parents using fitness-proportionate selection
      - Track the dynamic midpoint (75th percentile of scores)
      - Track organism IDs and parent-child relationships

    Sampling formula (from Darwin Gödel Machines):
        weight(o) = sigmoid(sharpness * (score - midpoint)) * novelty_bonus
        novelty_bonus = 1 / (1 + num_children)^novelty_weight

    Args:
        sharpness:      Controls how aggressively high-scoring organisms are preferred.
                        Higher = more exploitation; lower = more exploration. Default: 10.
        midpoint_pctile: Percentile of scores used as the sigmoid midpoint. Default: 75.
        novelty_weight:  How quickly the novelty bonus decays. Default: 1.0.
    """

    def __init__(
        self,
        sharpness: float = 10.0,
        midpoint_pctile: float = 75.0,
        novelty_weight: float = 1.0,
    ):
        self._organisms: list[tuple[Organism, EvaluationResult]] = []
        self._next_id = 0
        self._sharpness = sharpness
        self._midpoint_pctile = midpoint_pctile
        self._novelty_weight = novelty_weight

    @property
    def size(self) -> int:
        """Number of organisms in the population."""
        return len(self._organisms)

    @property
    def organisms(self) -> list[tuple[Organism, EvaluationResult]]:
        """All (organism, result) pairs."""
        return self._organisms

    def add(self, organism: Organism, result: EvaluationResult) -> None:
        """
        Add an organism and its evaluation result to the population.

        Assigns a unique ID and increments the parent's child counter.
        """
        organism.organism_id = self._next_id
        self._next_id += 1
        self._organisms.append((organism, result))

        # Increment parent's child counter
        if organism.parent_id is not None:
            for org, _ in self._organisms:
                if org.organism_id == organism.parent_id:
                    org.num_children += 1
                    break

    def get_best_score(self) -> float:
        """Return the highest score in the population."""
        if not self._organisms:
            return 0.0
        return max(r.score for _, r in self._organisms)

    def get_organism_by_id(self, organism_id: int) -> tuple[Organism, EvaluationResult] | None:
        """Look up an organism by its ID."""
        for org, result in self._organisms:
            if org.organism_id == organism_id:
                return org, result
        return None

    def sample_parents(self, n: int = 1) -> list[tuple[Organism, EvaluationResult]]:
        """
        Sample n parents from the population, weighted by fitness + novelty.

        The sampling weight for each organism is:
            weight = sigmoid(sharpness * (score - midpoint)) * novelty_bonus

        where:
            sigmoid(x) = 1 / (1 + exp(-x))
            midpoint = p-th percentile of all scores (dynamic)
            novelty_bonus = 1 / (1 + num_children)^novelty_weight

        The dynamic midpoint ensures the sigmoid stays in its high-gradient
        range even as the population's score distribution shifts.

        Args:
            n: Number of parents to sample.

        Returns:
            List of (organism, evaluation_result) tuples.
        """
        if len(self._organisms) <= n:
            return list(self._organisms)

        # Compute dynamic midpoint from current score distribution
        scores = np.array([r.score for _, r in self._organisms])
        midpoint = float(np.percentile(scores, self._midpoint_pctile))

        # Compute sampling weights
        weights = []
        for org, result in self._organisms:
            # Sigmoid-scaled fitness
            x = self._sharpness * (result.score - midpoint)
            sigmoid = 1.0 / (1.0 + np.exp(-x))

            # Novelty bonus (fewer children → higher weight)
            novelty = 1.0 / (1.0 + org.num_children) ** self._novelty_weight

            weights.append(sigmoid * novelty)

        # Normalize to probability distribution
        weights = np.array(weights)
        weights = weights / weights.sum()

        # Sample without replacement
        indices = np.random.choice(len(self._organisms), size=n, replace=False, p=weights)
        return [self._organisms[i] for i in indices]

    def get_top_distinct_outputs(self, k: int = 1) -> list[tuple[Organism, EvaluationResult]]:
        """
        Select the top-k organisms with distinct test output predictions.

        ARC-AGI allows submitting 2 solution attempts per task.
        We select the highest-scoring organisms that produce different
        outputs on the challenge inputs, maximizing our chances.

        Args:
            k: Number of distinct solutions to return (default: 1).

        Returns:
            Up to k (organism, result) pairs with distinct test outputs.
        """
        # Sort by score descending
        sorted_pop = sorted(self._organisms, key=lambda x: x[1].score, reverse=True)

        selected: list[tuple[Organism, EvaluationResult]] = []
        seen_outputs: list[str] = []

        for org, result in sorted_pop:
            # Create a signature from the test outputs
            output_sig = "|".join(fc.output for fc in result.holdout_failure_cases)

            if output_sig not in seen_outputs:
                selected.append((org, result))
                seen_outputs.append(output_sig)

            if len(selected) >= k:
                break

        return selected

    def summary(self) -> str:
        """Return a brief summary of the population state."""
        if not self._organisms:
            return "Population: empty"

        scores = [r.score for _, r in self._organisms]
        correct_count = sum(
            1 for _, r in self._organisms
            if r.correctness_score > 0.99
        )
        return (
            f"Population: {len(self._organisms)} organisms | "
            f"best={max(scores):.4f} | avg={np.mean(scores):.4f} | "
            f"fully_correct={correct_count}"
        )
