"""
evolver.py — Main evolution loop for a single ARC task.

Orchestrates the complete evolutionary cycle:
  1. Initialize population with a trivial "return input" organism
  2. For each iteration (up to max_iterations):
     a. Sample parent organisms (fitness-weighted)
     b. Apply standard mutation (LLM generates improved code)
     c. Optionally apply crossover mutation (combine 3 parents)
     d. Verify mutations are non-trivial
     e. Evaluate children and add to population
  3. Early-stop when 2 fully-correct solutions are found
  4. Return top-2 distinct outputs for submission
"""

from __future__ import annotations

import json
import time

from src.models import Organism, EvaluationResult
from src.evaluator import Evaluator
from src.population import Population
from src.mutators import StandardMutator, CrossoverMutator
from src.llm_client import get_current_cost


# The trivial initial organism — just returns the input unchanged.
# Evolution starts from here and improves via mutations.
INITIAL_CODE = """import numpy as np

def transform(grid: np.ndarray) -> np.ndarray:
    # Placeholder — returns the input unchanged.
    return grid
"""


def evolve_task(
    task_id: str,
    task: dict,
    gt_outputs: list | None = None,
    max_iterations: int = 16,
    parents_per_iteration: int = 2,
    target_solutions: int = 1,
    enable_crossover: bool = True,
    verbose: bool = True,
    log_prefix: str = "",
) -> dict:
    """
    Run the evolutionary loop for a single ARC task.

    This is the main algorithm. For each ARC task, we:
    1. Create a population with one trivial organism
    2. Iteratively mutate → evaluate → add to population
    3. Stop early if we find enough good solutions
    4. Return the best predictions for submission

    Args:
        task_id:                Unique identifier for this task.
        task:                   Dict with "train" (list of {input, output}) and
                                "test" (list of {input}).
        gt_outputs:             Optional ground-truth test outputs for analysis.
        max_iterations:         Maximum evolution iterations (default: 16).
        parents_per_iteration:  How many parents to sample each iteration (default: 2).
        target_solutions:       Stop early when this many correct solutions found (default: 2).
        enable_crossover:       Whether to use crossover mutations (default: True).
        verbose:                Print progress info (default: True).
        log_prefix:             Prefix for all console output (e.g. "[task_id]").

    Returns:
        Dict with:
          - "task_id": The task identifier
          - "predictions": List of predicted test outputs (top-2 distinct)
          - "solved": Whether the task was solved (gt_score == 1.0)
          - "best_score": Highest fitness score achieved
          - "iterations": Number of iterations run
          - "population_size": Final population size
          - "cost_usd": API cost for this task
    """
    # Helper for prefixed printing
    prefix = log_prefix or ""
    def _print(msg: str) -> None:
        if verbose:
            print(f"{prefix}{msg}", flush=True)

    start_time = time.time()
    start_cost = get_current_cost()

    # ── Parse task data ─────────────────────────────────────────────────
    train = task.get("train", [])
    test = task.get("test", [])
    train_inputs = [ex["input"] for ex in train]
    train_outputs = [ex["output"] for ex in train]
    test_inputs = [ex["input"] for ex in test]

    _print(f"\n{'='*60}")
    _print(f"Task: {task_id}")
    _print(f"  Training examples: {len(train)}")
    _print(f"  Challenge inputs:  {len(test)}")
    _print(f"  Max iterations:    {max_iterations}")
    _print(f"{'='*60}")

    # ── Initialize components ───────────────────────────────────────────
    evaluator = Evaluator(train_inputs, train_outputs, test_inputs, gt_outputs=gt_outputs)
    population = Population(sharpness=10.0, midpoint_pctile=75.0, novelty_weight=1.0)
    standard_mutator = StandardMutator(train_inputs, train_outputs, test_inputs)
    crossover_mutator = (
        CrossoverMutator(train_inputs, train_outputs, test_inputs)
        if enable_crossover
        else None
    )

    # ── Step 1: Initialize with trivial organism ────────────────────────
    initial_organism = Organism(
        code_block=INITIAL_CODE.strip(),
        from_explanation="Initial placeholder — returns input unchanged.",
    )

    _print("\n  Evaluating initial organism...")
    initial_result = evaluator.evaluate(initial_organism)
    population.add(initial_organism, initial_result)

    _print(f"  Initial score: {initial_result.score:.4f}")
    _print(f"  {population.summary()}")

    solutions_found = 0

    # ── Step 2: Evolution loop ──────────────────────────────────────────
    for iteration in range(1, max_iterations + 1):
        _print(f"\n--- Iteration {iteration}/{max_iterations} ---")

        # Sample parents
        parents = population.sample_parents(n=parents_per_iteration)

        for parent_idx, (parent, parent_result) in enumerate(parents):
            _print(f"\n  Parent {parent_idx + 1} (id={parent.organism_id}, "
                   f"score={parent_result.score:.4f}):")

            # ── Standard mutation ───────────────────────────────────────
            _print(f"    Generating mutation...")

            child = standard_mutator.mutate(parent, parent_result)

            if child is not None:
                # Post-mutation verification
                if evaluator.verify_mutation(child, parent):
                    _print(f"    Evaluating child...")

                    child_result = evaluator.evaluate(child)
                    population.add(child, child_result)

                    score_delta = child_result.score - parent_result.score
                    arrow = "↑" if score_delta > 0 else "↓" if score_delta < 0 else "→"
                    _print(f"    Child score: {child_result.score:.4f} "
                           f"({arrow} {score_delta:+.4f} from parent)")

                    if child_result.correctness_score > 0.99:
                        solutions_found += 1
                        _print(f"    ★ Found correct solution! ({solutions_found}/{target_solutions})")
                else:
                    _print(f"    Rejected: outputs identical to parent.")
            else:
                _print(f"    Mutation returned None.")

            # ── Crossover mutation (25% of the time) ────────────────────
            if crossover_mutator is not None:
                crossover_child = crossover_mutator.mutate(population)

                if crossover_child is not None:
                    _print(f"    [Crossover] Generated child, evaluating...")

                    # Find parent for verification
                    crossover_parent_data = population.get_organism_by_id(crossover_child.parent_id)
                    if crossover_parent_data:
                        crossover_parent = crossover_parent_data[0]
                        if evaluator.verify_mutation(crossover_child, crossover_parent):
                            crossover_result = evaluator.evaluate(crossover_child)
                            population.add(crossover_child, crossover_result)

                            _print(f"    [Crossover] Score: {crossover_result.score:.4f}")

                            if crossover_result.correctness_score > 0.99:
                                solutions_found += 1
                        else:
                            _print(f"    [Crossover] Rejected: identical outputs.")

        # ── Progress summary ────────────────────────────────────────────
        elapsed = time.time() - start_time
        cost = get_current_cost() - start_cost
        _print(f"\n  {population.summary()}")
        _print(f"  Elapsed: {elapsed:.1f}s | Cost: ${cost:.3f}")

        # ── Early stopping ──────────────────────────────────────────────
        if solutions_found >= target_solutions:
            _print(f"\n  ✅ Early stop: found {solutions_found} correct solutions.")
            break

    # ── Step 3: Select top distinct outputs ─────────────────────────────
    top_organisms = population.get_top_distinct_outputs(k=target_solutions)

    predictions = []
    for org, result in top_organisms:
        # Extract test outputs from holdout failure cases
        test_outputs = []
        for fc in result.holdout_failure_cases:
            try:
                test_outputs.append(json.loads(fc.output))
            except json.JSONDecodeError:
                test_outputs.append([])
        predictions.append(test_outputs)

    # Final summary
    elapsed = time.time() - start_time
    cost = get_current_cost() - start_cost
    best_score = population.get_best_score()

    # Check if we actually solved it (if gt_outputs available)
    solved = False
    if gt_outputs is not None:
        for _, result in top_organisms:
            if result.gt_score is not None and result.gt_score >= 1.0:
                solved = True
                break

    _print(f"\n{'='*60}")
    _print(f"Task {task_id} complete")
    _print(f"  Best score:      {best_score:.4f}")
    _print(f"  Solved:          {'✅ YES' if solved else '❌ NO'}")
    _print(f"  Iterations:      {iteration}")
    _print(f"  Population size: {population.size}")
    _print(f"  Time:            {elapsed:.1f}s")
    _print(f"  Cost:            ${cost:.3f}")
    _print(f"{'='*60}")

    return {
        "task_id": task_id,
        "predictions": predictions,
        "solved": solved,
        "best_score": best_score,
        "iterations": iteration,
        "population_size": population.size,
        "cost_usd": cost,
        "elapsed_secs": elapsed,
    }

