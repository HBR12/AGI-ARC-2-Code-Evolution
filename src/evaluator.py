"""
evaluator.py — Fitness scoring for organisms.

Computes the 3-component fitness score:
    score = 0.90 * correctness + 0.07 * transfer + 0.03 * simplicity

Components:
  1. Correctness (90%):  Run code on training examples, compare cell-by-cell.
  2. Transfer (7%):      LLM-as-judge assessing generalization to challenge inputs.
  3. Simplicity (3%):    Code complexity heuristics (fewer hardcoded values = better).
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from math import floor

import numpy as np

from src.models import Organism, EvaluationResult, FailureCase
from src.sandbox import execute_organism
from src.grid_utils import (
    format_problem,
    build_feedback,
    soft_score,
    compute_baseline_similarity,
)
from src.llm_client import prompt_llm
from src.prompts import TRANSFER_SCORE_PROMPT, SIMPLICITY_SCORE_PROMPT


class Evaluator:
    """
    Evaluates an organism's fitness on a specific ARC task.

    Given the training inputs/outputs and test inputs for a task, the evaluator:
    1. Runs the organism's code on all training inputs (correctness)
    2. Runs the organism's code on test/challenge inputs (for transfer feedback)
    3. Asks an LLM to judge how well the solution generalizes (transfer score)
    4. Asks an LLM to assess code simplicity (simplicity score)
    5. Combines all three into a single fitness score

    Args:
        train_inputs:   List of training input grids.
        train_outputs:  List of training output grids (ground truth).
        test_inputs:    List of test/challenge input grids.
        gt_outputs:     Optional ground-truth test outputs (for analysis only).
    """

    # Score where the trivial "return input" organism lands
    CORRECTNESS_BASELINE_POINT = 0.2
    # Bonus added when ALL training examples are perfectly correct
    FULL_CORRECTNESS_BONUS = 0.1

    def __init__(
        self,
        train_inputs: list[list[list[int]]],
        train_outputs: list[list[list[int]]],
        test_inputs: list[list[list[int]]],
        gt_outputs: list[list[list[int]]] | None = None,
    ):
        self._train_in = train_inputs
        self._train_out = train_outputs
        self._test_in = test_inputs
        self._gt_outputs = gt_outputs
        self._baseline_similarity = compute_baseline_similarity(train_inputs, train_outputs)

    def evaluate(self, organism: Organism) -> EvaluationResult:
        """
        Compute the full fitness score for an organism.

        Steps:
          1. Execute code on all training inputs → correctness score
          2. Execute code on test inputs → predictions for transfer assessment
          3. If all training correct AND organism has explanation → transfer score
          4. Assess code simplicity → simplicity score
          5. Combine: score = 0.90 * correctness + 0.07 * transfer + 0.03 * simplicity

        Returns:
            EvaluationResult with all scores and failure cases.
        """
        with ProcessPoolExecutor(max_workers=1) as executor:
            # ── Step 1: Run on training examples ────────────────────────
            train_results: list[FailureCase] = []
            for i, (inp, out) in enumerate(zip(self._train_in, self._train_out)):
                result = execute_organism(
                    organism.code_block, i, inp, out, executor=executor,
                )
                train_results.append(result)

            all_train_correct = all(tr.success for tr in train_results)

            # ── Step 2: Run on test/challenge inputs ────────────────────
            test_results: list[FailureCase] = []
            for i, inp in enumerate(self._test_in):
                gt_out = (
                    self._gt_outputs[i]
                    if self._gt_outputs is not None and i < len(self._gt_outputs)
                    else []
                )
                result = execute_organism(
                    organism.code_block, i, inp, gt_out, executor=executor,
                )
                test_results.append(result)

        # ── Step 3: Compute correctness score ───────────────────────────
        correctness_score = self._compute_correctness(train_results, all_train_correct)

        # ── Step 4: Compute transfer score (only if all training correct) ─
        transfer_score = 0.0
        transfer_subscores: dict[str, float] = {}
        if all_train_correct and organism.from_explanation:
            transfer_score, transfer_subscores = self._compute_transfer(
                organism.from_explanation, test_results,
            )

        # ── Step 5: Compute simplicity score ────────────────────────────
        simplicity_score, simplicity_subscores = self._compute_simplicity(organism.code_block)

        # ── Step 6: Combine into final score ────────────────────────────
        score = (
            0.90 * correctness_score
            + 0.07 * transfer_score
            + 0.03 * simplicity_score
        )

        # Ground-truth score for analysis (not used in training)
        gt_score = None
        if self._gt_outputs is not None:
            gt_score = sum(1.0 if tr.success else 0.0 for tr in test_results) / max(len(test_results), 1)

        return EvaluationResult(
            score=score,
            correctness_score=correctness_score,
            transfer_score=transfer_score,
            transfer_subscores=transfer_subscores,
            simplicity_score=simplicity_score,
            simplicity_subscores=simplicity_subscores,
            trainable_failure_cases=train_results,
            holdout_failure_cases=test_results,
            gt_score=gt_score,
        )

    def verify_mutation(
        self,
        child: Organism,
        parent: Organism,
    ) -> bool:
        """
        Post-mutation verification: reject children that produce identical outputs.

        A mutation is only accepted if the child's code produces at least one
        different output compared to the parent on any of the inputs. This
        prevents trivial/cosmetic code changes from polluting the population.

        Returns:
            True if the child is meaningfully different; False to reject.
        """
        all_inputs = self._train_in + self._test_in

        with ProcessPoolExecutor(max_workers=1) as executor:
            for i, inp in enumerate(all_inputs):
                parent_result = execute_organism(parent.code_block, i, inp, [], executor=executor)
                child_result = execute_organism(child.code_block, i, inp, [], executor=executor)

                if parent_result.output != child_result.output:
                    return True  # Found a difference → accept

        return False  # All outputs identical → reject

    # ── Private scoring methods ─────────────────────────────────────────

    def _compute_correctness(
        self,
        train_results: list[FailureCase],
        all_correct: bool,
    ) -> float:
        """
        Compute the correctness score from training results.

        The raw soft score is rescaled so that:
          - The trivial "return input" gets CORRECTNESS_BASELINE_POINT (0.2)
          - A fully correct solution gets 0.9
          - An additional FULL_CORRECTNESS_BONUS (0.1) bumps perfect to 1.0
        """
        raw = float(np.mean([tr.soft_score for tr in train_results]))

        # Rescale relative to baseline
        if self._baseline_similarity >= 1.0:
            rescaled = 1.0 if raw >= 1.0 else self.CORRECTNESS_BASELINE_POINT
        else:
            rescaled = self.CORRECTNESS_BASELINE_POINT + (
                (1.0 - self.CORRECTNESS_BASELINE_POINT)
                * (raw - self._baseline_similarity)
                / (1.0 - self._baseline_similarity)
            )
        rescaled = max(0.0, rescaled)

        # Full correctness bonus
        bonus = self.FULL_CORRECTNESS_BONUS if all_correct else 0.0
        return (1.0 - self.FULL_CORRECTNESS_BONUS) * rescaled + bonus

    def _compute_transfer(
        self,
        explanation: str,
        test_results: list[FailureCase],
        retries_remaining: int = 1,
    ) -> tuple[float, dict[str, float]]:
        """
        Use an LLM to judge how well the solution generalizes to challenge inputs.

        The LLM assesses three dimensions:
          1. applies_to_challenges:     Is the pattern general enough?
          2. correctly_applied_pattern: Are the challenge outputs correct?
          3. consistent_with_examples:  Is it consistent with training examples?

        Returns:
            (transfer_score, {subscores dict})
        """
        if not explanation.strip():
            return 0.0, {}

        problem_str = format_problem(self._train_in, self._train_out, self._test_in)
        feedback_str = build_feedback([], [], [], test_results)

        prompt = TRANSFER_SCORE_PROMPT.format(
            problem=problem_str,
            explanation=explanation,
            feedback=feedback_str,
        )

        try:
            response_text = prompt_llm(prompt, thinking_level="medium")
        except Exception as e:
            if retries_remaining > 0:
                return self._compute_transfer(explanation, test_results, retries_remaining - 1)
            print(f"Transfer score LLM call failed: {e}")
            return 0.0, {}

        # Parse JSON from response
        m = re.search(r"(\{.*?\})", response_text, re.DOTALL)
        if not m:
            if retries_remaining > 0:
                return self._compute_transfer(explanation, test_results, retries_remaining - 1)
            print("Could not find JSON in transfer score response.")
            return 0.0, {}

        try:
            scores = json.loads(m.group(1))
            applies = min(1.0, max(0.0, scores.get("applies_to_challenges", 0)))
            correctly = min(1.0, max(0.0, scores.get("correctly_applied_pattern", 0)))
            consistent = min(1.0, max(0.0, scores.get("consistent_with_examples", 0)))

            # Multiplicative combination — all three must be high
            transfer_score = applies * correctly * consistent

            return transfer_score, {
                "applies_to_challenges": applies,
                "correctly_applied_pattern": correctly,
                "consistent_with_examples": consistent,
            }
        except Exception as e:
            if retries_remaining > 0:
                return self._compute_transfer(explanation, test_results, retries_remaining - 1)
            print(f"Failed to parse transfer scores: {e}")
            return 0.0, {}

    def _compute_simplicity(
        self,
        code_block: str,
        retries_remaining: int = 1,
    ) -> tuple[float, dict[str, float]]:
        """
        Assess code simplicity using an LLM + code length heuristic.

        The LLM counts branches, literals, and hardcoded colors.
        These are combined with code length into a simplicity score.

        Simpler, more general code tends to generalize better to unseen inputs.
        """
        BRANCH_UNIT = 20.0
        LITERAL_UNIT = 20.0
        COLOR_HARDCODED_UNIT = 2.0
        CODE_LENGTH_UNIT = 3000.0

        prompt = SIMPLICITY_SCORE_PROMPT.format(code=code_block)

        try:
            response_text = prompt_llm(prompt, thinking_level="low")
        except Exception as e:
            if retries_remaining > 0:
                return self._compute_simplicity(code_block, retries_remaining - 1)
            print(f"Simplicity score LLM call failed: {e}")
            return 0.0, {}

        m = re.search(r"(\{.*?\})", response_text, re.DOTALL)
        if not m:
            if retries_remaining > 0:
                return self._compute_simplicity(code_block, retries_remaining - 1)
            print("Could not find JSON in simplicity score response.")
            return 0.0, {}

        try:
            scores = json.loads(m.group(1))
            branch_count = scores.get("branch_count", 0)
            literal_count = scores.get("literal_count", 0)
            color_hardcoded_count = scores.get("color_hardcoded_count", 0)

            code_length = len(code_block)

            branch_score = 1.0 / (1.0 + branch_count / BRANCH_UNIT)
            literal_score = 1.0 / (1.0 + literal_count / LITERAL_UNIT)
            color_score = 1.0 / (1.0 + color_hardcoded_count / COLOR_HARDCODED_UNIT)
            length_score = 1.0 / (1.0 + code_length / CODE_LENGTH_UNIT)

            # Weighted combination (from Imbue's tuned coefficients)
            simplicity = 0.2 * literal_score + 0.4 * color_score + 0.4 * (1.0 - length_score)

            return simplicity, {
                "branch_score": branch_score,
                "literal_score": literal_score,
                "color_hardcoded_score": color_score,
                "length_score": length_score,
            }
        except Exception as e:
            if retries_remaining > 0:
                return self._compute_simplicity(code_block, retries_remaining - 1)
            print(f"Failed to parse simplicity scores: {e}")
            return 0.0, {}
