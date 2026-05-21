"""
mutators.py — LLM-driven mutation operators for code evolution.

Implements two types of mutators:
  1. StandardMutator:  Takes a parent organism + failure feedback, asks the LLM
                       to generate an improved version. Randomly alternates between
                       "normal" (incremental fix) and "aggressive" (radical rethink).
  2. CrossoverMutator: Samples 3 parents from the population and asks the LLM to
                       synthesize the best insights into a single improved solution.
                       Runs 25% of the time to enable knowledge transfer across branches.
"""

from __future__ import annotations

import random

from src.models import Organism, EvaluationResult, FailureCase
from src.grid_utils import format_problem, build_feedback, parse_code_from_llm
from src.llm_client import prompt_llm
from src.prompts import (
    MUTATION_PROMPT,
    FEEDBACK_NORMAL,
    FEEDBACK_AGGRESSIVE,
    FEEDBACK_STREAMLINE,
    CROSSOVER_PROMPT,
)


class StandardMutator:
    """
    Standard mutation operator: improve a single parent organism.

    For each mutation, the LLM receives:
      - The full ARC task (all example input/output pairs + challenge inputs)
      - The parent's current code and natural-language explanation
      - Feedback showing which examples the parent got right/wrong
      - Mutation guidance (randomly normal or aggressive)

    The LLM responds with:
      1. A natural-language explanation of the transformation
      2. A Python code block implementing it

    Args:
        train_inputs:          Training input grids.
        train_outputs:         Training output grids.
        test_inputs:           Challenge input grids.
        aggressive_fraction:   Probability of using aggressive mutation guidance (default: 0.5).
    """

    def __init__(
        self,
        train_inputs: list[list[list[int]]],
        train_outputs: list[list[list[int]]],
        test_inputs: list[list[list[int]]],
        aggressive_fraction: float = 0.5,
    ):
        self._train_in = train_inputs
        self._train_out = train_outputs
        self._test_in = test_inputs
        self._aggressive_fraction = aggressive_fraction

    def mutate(
        self,
        organism: Organism,
        eval_result: EvaluationResult,
        retries_remaining: int = 1,
    ) -> Organism | None:
        """
        Generate a mutated child from the given parent organism.

        Process:
        1. Format the ARC problem as text
        2. Build the mutation prompt with parent code + feedback
        3. Choose normal or aggressive mutation guidance
        4. If all training examples correct → use streamline prompt instead
        5. Send to LLM, parse code from response
        6. Create and return child organism

        Args:
            organism:    The parent organism to mutate.
            eval_result: The parent's evaluation result (for feedback).

        Returns:
            A new child Organism, or None if mutation failed.
        """
        # ── Step 1: Format the ARC problem ──────────────────────────────
        problem_str = format_problem(self._train_in, self._train_out, self._test_in)
        message = MUTATION_PROMPT.format(problem=problem_str)

        # ── Step 2: Build feedback from evaluation results ──────────────
        feedback_str = build_feedback(
            eval_result.trainable_failure_cases,
            self._train_in,
            self._train_out,
            eval_result.holdout_failure_cases,
        )

        # ── Step 3: Choose feedback template ────────────────────────────
        all_train_correct = all(fc.success for fc in eval_result.trainable_failure_cases)

        if all_train_correct:
            # Already solves examples → focus on generalization
            feedback_message = FEEDBACK_STREAMLINE.format(
                explanation=organism.from_explanation or "N/A",
                code=organism.code_block,
                feedback=feedback_str,
            )
        else:
            # Still has errors → choose normal or aggressive guidance
            if random.random() < self._aggressive_fraction:
                template = FEEDBACK_AGGRESSIVE
            else:
                template = FEEDBACK_NORMAL

            feedback_message = template.format(
                explanation=organism.from_explanation or "N/A",
                code=organism.code_block,
                feedback=feedback_str,
            )

        message += "\n\n" + feedback_message

        # ── Step 4: Call the LLM ────────────────────────────────────────
        try:
            response_text = prompt_llm(message, thinking_level="high")

            new_code = parse_code_from_llm(response_text)
            if new_code is None:
                if retries_remaining > 0:
                    return self.mutate(organism, eval_result, retries_remaining - 1)
                print("  [Mutator] LLM did not return a code block.")
                return None

            # Extract explanation (everything before the code block)
            explanation = response_text.split("```python")[0].strip()

            return Organism(
                code_block=new_code,
                from_explanation=explanation or "No explanation provided.",
                from_change_summary=explanation or None,
                parent_id=organism.organism_id,
            )

        except Exception as e:
            if retries_remaining > 0:
                return self.mutate(organism, eval_result, retries_remaining - 1)
            print(f"  [Mutator] LLM mutation failed: {e}")
            return None


class CrossoverMutator:
    """
    Crossover mutation: combine insights from multiple parents.

    Samples 3 parent organisms from the population and asks the LLM to
    analyze what each got right/wrong, then synthesize a single improved
    solution. This enables knowledge transfer across evolutionary branches.

    Only fires 25% of the time (controlled by crossover_frequency).
    Requires at least min_population_size organisms in the population.

    Args:
        train_inputs:           Training input grids.
        train_outputs:          Training output grids.
        test_inputs:            Challenge input grids.
        num_parents:            Number of parents to sample for crossover (default: 3).
        crossover_frequency:    Probability of performing crossover (default: 0.25).
        min_population_size:    Minimum population size to enable crossover (default: 3).
    """

    def __init__(
        self,
        train_inputs: list[list[list[int]]],
        train_outputs: list[list[list[int]]],
        test_inputs: list[list[list[int]]],
        num_parents: int = 3,
        crossover_frequency: float = 0.25,
        min_population_size: int = 3,
    ):
        self._train_in = train_inputs
        self._train_out = train_outputs
        self._test_in = test_inputs
        self._num_parents = num_parents
        self._crossover_frequency = crossover_frequency
        self._min_population_size = min_population_size

    def mutate(
        self,
        population,
        retries_remaining: int = 1,
    ) -> Organism | None:
        """
        Attempt a crossover mutation from the population.

        Process:
        1. Random check: only fire crossover_frequency of the time
        2. Sample num_parents parents from the population
        3. Format each parent's explanation, code, and feedback
        4. Ask the LLM to synthesize a combined solution
        5. Parse and return the child organism

        Args:
            population: The Population object to sample parents from.

        Returns:
            A new child Organism, or None if crossover was skipped or failed.
        """
        # Random gate — only do crossover 25% of the time
        if random.random() > self._crossover_frequency:
            return None

        # Need enough organisms to do meaningful crossover
        if population.size < self._min_population_size:
            return None

        # ── Step 1: Sample parents ──────────────────────────────────────
        parents = population.sample_parents(n=self._num_parents)

        # ── Step 2: Format parent solutions ─────────────────────────────
        parent_solutions = self._format_parents(parents)

        # ── Step 3: Build the prompt ────────────────────────────────────
        problem_str = format_problem(self._train_in, self._train_out, self._test_in)
        prompt = CROSSOVER_PROMPT.format(
            problem=problem_str,
            parent_solutions=parent_solutions,
        )

        # ── Step 4: Call the LLM ────────────────────────────────────────
        try:
            response_text = prompt_llm(prompt, thinking_level="high")

            new_code = parse_code_from_llm(response_text)
            if new_code is None:
                if retries_remaining > 0:
                    return self.mutate(population, retries_remaining - 1)
                print("  [Crossover] LLM did not return a code block.")
                return None

            explanation = response_text.split("```python")[0].strip()

            # Use the first parent as the primary parent
            primary_parent = parents[0][0]

            return Organism(
                code_block=new_code,
                from_explanation=explanation or "No explanation provided.",
                from_change_summary=explanation or None,
                parent_id=primary_parent.organism_id,
            )

        except Exception as e:
            if retries_remaining > 0:
                return self.mutate(population, retries_remaining - 1)
            print(f"  [Crossover] Mutation failed: {e}")
            return None

    def _format_parents(
        self,
        parents: list[tuple[Organism, EvaluationResult]],
    ) -> str:
        """Format parent organisms with their explanations, code, and feedback."""
        parts = []
        for i, (parent, result) in enumerate(parents, start=1):
            feedback_str = build_feedback(
                result.trainable_failure_cases,
                self._train_in,
                self._train_out,
                result.holdout_failure_cases,
            )

            part = f"## Parent Solution {i}\n\n"
            part += "**Explanation**:\n```\n"
            part += parent.from_explanation or "No explanation provided"
            part += "\n```\n\n"
            part += "**Code**:\n```python\n"
            part += parent.code_block
            part += "\n```\n\n"
            part += "**Evaluation**:\n"
            part += feedback_str
            part += "\n"

            parts.append(part)

        return "\n".join(parts)
