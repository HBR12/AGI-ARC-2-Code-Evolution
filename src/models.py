"""
models.py — Core data models for the evolutionary system.

Defines the three fundamental entities:
  - Organism: A candidate solution (Python code) that attempts to solve an ARC task.
  - EvaluationResult: The fitness assessment of an organism (correctness + transfer + simplicity).
  - FailureCase: Details about how an organism performed on a single input/output pair.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FailureCase(BaseModel):
    """
    Records the result of running an organism's code on a single input/output pair.

    Fields:
        data_point_id: Index identifier for this input (e.g. "0", "1", "2").
        success:       Whether the organism produced the exact correct output.
        output:        JSON string of the predicted grid (e.g. "[[0,1],[2,3]]").
        soft_score:    Partial credit — fraction of cells that matched (0.0 to 1.0).
        error:         Error/traceback string if the code crashed, else None.
    """
    data_point_id: str
    success: bool
    output: str = "[]"
    soft_score: float = 0.0
    error: str | None = None


class EvaluationResult(BaseModel):
    """
    Full fitness assessment of an organism.

    The overall `score` is a weighted combination:
        score = 0.90 * correctness_score
              + 0.07 * transfer_score
              + 0.03 * simplicity_score

    Fields:
        score:              Final weighted fitness (0.0 to 1.0).
        correctness_score:  How well the code matches training outputs (90% weight).
        transfer_score:     LLM-judged generalization to challenge inputs (7% weight).
        simplicity_score:   Code simplicity heuristic (3% weight).
        trainable_failure_cases: Results on training examples (used for mutation feedback).
        holdout_failure_cases:   Results on test/challenge inputs (used for transfer scoring).
        gt_score:           Ground-truth accuracy on test outputs (for analysis only, not training).
    """
    score: float = 0.0
    correctness_score: float = 0.0
    transfer_score: float = 0.0
    transfer_subscores: dict[str, float] = Field(default_factory=dict)
    simplicity_score: float = 0.0
    simplicity_subscores: dict[str, float] = Field(default_factory=dict)
    trainable_failure_cases: list[FailureCase] = Field(default_factory=list)
    holdout_failure_cases: list[FailureCase] = Field(default_factory=list)
    gt_score: float | None = None


class Organism(BaseModel):
    """
    A candidate solution in the evolutionary population.

    Each organism contains:
      - code_block:  Python source code defining a `transform(grid) -> grid` function.
      - from_explanation:  Natural-language description of the transformation approach.
      - from_change_summary:  What changed from the parent (used in learning log).
      - parent_id:   ID of the parent organism (None for the initial/root organism).
      - organism_id: Unique identifier assigned by the Population.
      - num_children: Counter tracking how many children have been derived from this organism.
    """
    code_block: str
    from_explanation: str | None = None
    from_change_summary: str | None = None
    parent_id: int | None = None
    organism_id: int = -1
    num_children: int = 0
