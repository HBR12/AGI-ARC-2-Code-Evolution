"""
grid_utils.py — Utilities for converting ARC grids to/from text for LLM prompts.

Handles:
  - Rendering grids as human-readable text tables
  - Differential formatting (highlighting only changed cells)
  - Formatting full ARC problems (examples + challenges) for prompts
  - Building feedback strings showing organism performance
  - Parsing Python code blocks from LLM responses
"""

from __future__ import annotations

import json
import re

import numpy as np


# ── Grid rendering ──────────────────────────────────────────────────────────

def grid_to_text(grid: list[list[int]]) -> str:
    """
    Convert a 2D grid to a space-separated text representation.

    Example:
        [[0, 1, 2], [3, 4, 5]]  →  "0 1 2\\n3 4 5"
    """
    return "\n".join(" ".join(str(c) for c in row) for row in grid)


def grid_to_text_with_diff(
    output_grid: list[list[int]],
    input_grid: list[list[int]],
) -> str:
    """
    Render an output grid highlighting cells that differ from the input.

    Unchanged cells show their value; changed cells are wrapped with asterisks.
    Only used when input and output have the same dimensions.

    Example:
        input:  [[0, 1], [2, 3]]
        output: [[0, 5], [2, 3]]
        result: "0 *5*\\n2 3"
    """
    rows = []
    for r, (in_row, out_row) in enumerate(zip(input_grid, output_grid)):
        cells = []
        for c, (iv, ov) in enumerate(zip(in_row, out_row)):
            if iv != ov:
                cells.append(f"*{ov}*")
            else:
                cells.append(str(ov))
        rows.append(" ".join(cells))
    return "\n".join(rows)


# ── Problem formatting ──────────────────────────────────────────────────────

def format_problem(
    train_inputs: list[list[list[int]]],
    train_outputs: list[list[list[int]]],
    test_inputs: list[list[list[int]]],
) -> str:
    """
    Format a full ARC task as text for inclusion in an LLM prompt.

    Produces sections for each training example (input + output) and each
    challenge/test input. When input and output have the same dimensions,
    an additional diff-highlighted view of the output is included to help
    the LLM focus on what actually changes.
    """
    parts = []

    # Training examples
    for i, (inp, out) in enumerate(zip(train_inputs, train_outputs), 1):
        parts.append(f"## Example {i}")
        parts.append(f"### Input ({len(inp)}x{len(inp[0])})")
        parts.append(grid_to_text(inp))
        parts.append(f"### Output ({len(out)}x{len(out[0])})")
        parts.append(grid_to_text(out))

        # Differential view if dimensions match
        if len(inp) == len(out) and len(inp[0]) == len(out[0]):
            parts.append("### Output (changed cells highlighted with *)")
            parts.append(grid_to_text_with_diff(out, inp))
        parts.append("")

    # Challenge inputs
    for i, inp in enumerate(test_inputs, 1):
        parts.append(f"## Challenge Input {i} ({len(inp)}x{len(inp[0])})")
        parts.append(grid_to_text(inp))
        parts.append("")

    return "\n".join(parts)


# ── Feedback formatting ─────────────────────────────────────────────────────

def build_feedback(
    train_results: list,
    train_inputs: list[list[list[int]]],
    train_outputs: list[list[list[int]]],
    test_results: list,
) -> str:
    """
    Build a feedback string showing how an organism performed.

    For each training example:
      - Shows whether it passed or failed
      - Shows the predicted output grid
      - If failed, highlights incorrect cells vs. expected output

    For each challenge/test input:
      - Shows what the organism predicted (no ground truth available to show)
    """
    parts = []

    # Training example feedback
    for i, result in enumerate(train_results):
        if result.success:
            parts.append(f"### Example {i + 1}: ✅ CORRECT (score: {result.soft_score:.2f})")
        else:
            parts.append(f"### Example {i + 1}: ❌ INCORRECT (score: {result.soft_score:.2f})")

        if result.error:
            parts.append(f"**Error**: {result.error}")
        else:
            try:
                predicted = json.loads(result.output)
                parts.append("**Predicted output:**")
                parts.append(grid_to_text(predicted))

                if not result.success and i < len(train_outputs):
                    expected = train_outputs[i]
                    parts.append("**Expected output:**")
                    parts.append(grid_to_text(expected))

                    # Show cell-level diff if dimensions match
                    if (len(predicted) == len(expected) and
                            len(predicted) > 0 and len(expected) > 0 and
                            len(predicted[0]) == len(expected[0])):
                        parts.append("**Diff (X = wrong cell):**")
                        diff_rows = []
                        for pr, er in zip(predicted, expected):
                            diff_cells = []
                            for pv, ev in zip(pr, er):
                                if pv != ev:
                                    diff_cells.append("X")
                                else:
                                    diff_cells.append(str(pv))
                            diff_rows.append(" ".join(diff_cells))
                        parts.append("\n".join(diff_rows))
            except (json.JSONDecodeError, TypeError):
                parts.append(f"**Raw output**: {result.output}")
        parts.append("")

    # Challenge/test feedback
    for i, result in enumerate(test_results):
        parts.append(f"### Challenge {i + 1} prediction:")
        if result.error:
            parts.append(f"**Error**: {result.error}")
        else:
            try:
                predicted = json.loads(result.output)
                parts.append(grid_to_text(predicted))
            except (json.JSONDecodeError, TypeError):
                parts.append(f"**Raw output**: {result.output}")
        parts.append("")

    return "\n".join(parts)


# ── Soft scoring ────────────────────────────────────────────────────────────

def soft_score(predicted: np.ndarray, truth: np.ndarray) -> float:
    """
    Compute partial credit between predicted and truth grids.

    Returns the fraction of cells that match. If shapes differ, returns 0.0.
    """
    if predicted.size == 0 or truth.size == 0:
        return 0.0
    if predicted.shape != truth.shape:
        return 0.0
    return float(np.mean(predicted == truth))


# ── Code parsing ────────────────────────────────────────────────────────────

def parse_code_from_llm(response_text: str) -> str | None:
    """
    Extract a Python code block from an LLM response.

    Looks for ```python ... ``` fenced code blocks. Returns the content
    of the last such block found (in case the LLM outputs multiple),
    or None if no code block is found.
    """
    # Find all ```python ... ``` blocks
    pattern = r"```python\s*\n(.*?)```"
    matches = re.findall(pattern, response_text, re.DOTALL)

    if not matches:
        # Try without the language specifier
        pattern = r"```\s*\n(.*?)```"
        matches = re.findall(pattern, response_text, re.DOTALL)

    if matches:
        return matches[-1].strip()
    return None


def compute_baseline_similarity(
    train_inputs: list[list[list[int]]],
    train_outputs: list[list[list[int]]],
) -> float:
    """
    Compute how similar input and output grids are on average.

    This is the score the trivial "return input unchanged" organism would get.
    Used to rescale correctness scores so the identity function gets a baseline
    score of 0.2, making better use of the [0, 1] score range.
    """
    if not train_inputs or not train_outputs:
        return 0.0

    similarities = []
    for inp, out in zip(train_inputs, train_outputs):
        inp_arr = np.array(inp)
        out_arr = np.array(out)
        similarities.append(soft_score(inp_arr, out_arr))

    return float(np.mean(similarities)) if similarities else 0.0
