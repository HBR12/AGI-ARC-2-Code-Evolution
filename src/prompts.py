"""
prompts.py — All prompt templates used in the evolutionary system.

Contains:
  - MUTATION_PROMPT:          Main prompt for generating improved code from a parent
  - FEEDBACK_NORMAL:          Guidance for incremental improvements
  - FEEDBACK_AGGRESSIVE:      Guidance for radical rethinking
  - FEEDBACK_STREAMLINE:      Guidance when examples are solved but generalization needed
  - CROSSOVER_PROMPT:         Prompt for combining multiple parent solutions
  - TRANSFER_SCORE_PROMPT:    Prompt for LLM-as-judge transfer scoring
  - SIMPLICITY_SCORE_PROMPT:  Prompt for code simplicity assessment
"""


# ── Main Mutation Prompt ────────────────────────────────────────────────────

MUTATION_PROMPT = """You are an expert in solving Abstract Reasoning Corpus (ARC) tasks. Your goal is to analyze input-output examples and create a 'transform' function that correctly transforms any given input grid into the corresponding output grid.

Here's how to approach the problem:

1. Analyze the Examples:
   * Identify the key objects in the input and output grids (e.g., shapes, lines, regions).
   * Determine the relationships between these objects (e.g., spatial arrangement, color, size).
   * Identify the operations that transform the input objects into the output (e.g., rotation, reflection, color change, object addition/removal).
   * Consider the grid dimensions, symmetries, and other visual features.

2. Review the existing solution:
   * You will be given an existing attempt at solving the problem. However, that solution will be incomplete or might even be entirely incorrect.
   * Carefully analyze the existing solution to understand whether it can be fixed or needs to be replaced by something different.

3. Formulate a Hypothesis BASED ON NATURAL LANGUAGE:
   * Based on your analysis, formulate a natural language description that works consistently across all examples.
   * **CRITICAL**: Express your solution as NATURAL LANGUAGE INSTRUCTIONS that a human could follow, not as an algorithm.
   * **AVOID EDGE CASE THINKING**: ARC tasks have a unified solution that works for all examples. Look for the simpler, more general principle that explains ALL examples uniformly.
   * Make sure that the transformation step can also be applied to the challenge inputs.
   * Express the solution as a sequence of clear transformation steps.
   * Prioritize simpler steps first.
   * Consider these types of transformations:
       * **Object Manipulation:** Moving, rotating, reflecting, resizing, or copying objects.
       * **Color Changes:** Changing the color of specific objects or regions.
       * **Spatial Arrangements:** Rearranging the objects in a specific pattern.
       * **Object Addition/Removal:** Adding or removing objects based on certain criteria.
       * **Drawing, Filling, and Copying:** Drawing lines, filling in regions with patterns, or copying patterns from a source to a destination.
       * **Physics-based Transformations:** Simulating gravity, collisions, or other physical interactions.

4. Break Down Into Steps:
   * Your explanation MUST include a "## Transformation Steps" section.
   * List the transformation as numbered steps (e.g., "1. Identify all blue regions", "2. For each region...", etc.)
   * Each step should be concrete and verifiable against the examples.
   * The steps should read like instructions for a human, not a computer program.

5. Implement the Code:
   * Write a Python function called `transform(grid: np.ndarray) -> np.ndarray` that implements your transformation step.
   * Use NumPy for array manipulations. Other standard libraries are also available.
   * The code should implement the natural language steps you described.
   * If it is too hard to distill the transformation step into general code, you can hard-code elements of the solutions as a last resort. Make sure to cover all example AND challenge inputs in that case. ONLY do this if you have exhausted all other options.

6. Test and Refine:
   * Test your code on all examples. If it fails for any example, refine your hypothesis and code.
   * Also make sure the code will function correctly on the challenge inputs.

7. Output Format:
   * Your response must have two parts: First, an explanation with transformation steps. Then, a code block.
   * **Explanation**:
      - Describe the transformation step in natural language
      - Include a "## Transformation Steps" section with numbered steps
      - Briefly mention what you are changing from the previous solution (~1 sentence)
   * **Code block**: Include the complete Python code for the `transform` function within a single markdown code block (```python). Do not include any `__name__ == "__main__"` block or any code outside the function definition.
   * Do not add any other reasoning notes besides the explanation and code block.

# PROBLEM TO SOLVE:
Below is a textual representation of the input-output examples and the challenge(s) to be solved.

{problem}
"""


# ── Feedback templates (appended after MUTATION_PROMPT) ─────────────────────

FEEDBACK_NORMAL = """
Following is the current, though not yet correct, solution, together with a corresponding evaluation regarding its outputs on the input examples.

Study the current solution and corresponding evaluation and produce a new solution that fixes the parts that it gets wrong.
First see if you can adapt and/or extend the current solution to make it work on the input examples. Only if there is no simple fix, you might need to come up with a different transformation step that fits the examples better.

## Explanation
```
{explanation}
```

## Code
```python
{code}
```

## Evaluation
{feedback}

# REMINDER
Make sure to follow the output format specified earlier:
...explanation...
```python
...code...
```
"""

FEEDBACK_AGGRESSIVE = """
Following is the current, though not yet correct, solution, together with a corresponding evaluation regarding its outputs on the input examples.

Study the current solution and corresponding evaluation and produce a new solution that fixes the parts that it gets wrong.
IMPORTANT: You have already tried to fix this solution several times and it hasn't worked! Please go back to the drawing board and come up with a different transformation step, based on the example input/outputs.

## Explanation
```
{explanation}
```

## Code
```python
{code}
```

## Evaluation
{feedback}

# REMINDER
Make sure to follow the output format specified earlier:
...explanation...
```python
...code...
```
"""

FEEDBACK_STREAMLINE = """
# EXISTING INCORRECT SOLUTION:
Following is the current solution. While this solution solves all of the example inputs correctly, it does not yet generalize to the challenge inputs.
Study the current solution and produce a new solution that generalizes to the challenge inputs, while still solving all the examples correctly.

As few guidelines for improving generalization:
1. Carefully study the *challenge* inputs. Do they contain any variations or edge cases that are not covered by the current solution?
2. Make as few assumptions about the input as is possible and needed to match the input-output examples.
3. While we don't know the correct output for the challenge inputs, make sure that the solution applies to those inputs and makes sense for them.

You can first try to adjust the existing solution. Or, if that doesn't work, try an entirely different idea.

## Explanation
```
{explanation}
```

## Code
```python
{code}
```

## Evaluation
{feedback}

Make sure to follow the output format specified earlier:
...explanation...
```python
...code...
```
"""


# ── Crossover Prompt ────────────────────────────────────────────────────────

CROSSOVER_PROMPT = """You are an expert in solving Abstract Reasoning Corpus (ARC) tasks by writing Python code. You are given multiple candidate solutions from different attempts at solving the same problem. Your goal is to synthesize insights from these attempts to create an improved solution.

Here's how to approach the problem:

1. Analyze the Examples:
   * Study the input-output pairs carefully to understand the transformation pattern.
   * Focus on identifying the transformation in terms of NATURAL LANGUAGE INSTRUCTIONS.
   * Think about what visual changes occur, not just algorithmic steps.

2. Review the Parent Solutions:
   * Multiple solution attempts are provided below, each with an explanation and code.
   * Analyze what each attempt got right and what it got wrong.
   * Look for common insights across the attempts — these are likely correct.
   * Identify where the attempts diverge — one may have the right insight while others don't.

3. Formulate Your Transformation Step:
   * Synthesize a transformation step that combines the best insights from the parents.
   * **CRITICAL**: Express your solution as NATURAL LANGUAGE INSTRUCTIONS, not as an algorithm.
   * **AVOID EDGE CASE THINKING**: ARC tasks have a unified solution that works for all examples.

4. Break Down Into Steps:
   * Your explanation MUST include a "## Transformation Steps" section.
   * List the transformation as numbered steps.
   * Each step should be concrete and verifiable against the examples.

5. Implement the Code:
   * Write a Python function called `transform(grid: np.ndarray) -> np.ndarray`.
   * Use NumPy for array manipulations. Other standard libraries are also available.

6. Output Format:
   * Your response must have two parts: explanation with transformation steps, then a code block.
   * **Explanation**: Include a "## Transformation Steps" section with numbered steps.
   * **Code block**: Complete Python code within ```python ... ```.

# PROBLEM TO SOLVE:
{problem}

# PARENT SOLUTIONS:
{parent_solutions}

Synthesize the insights from the parent solutions above to create an improved solution.
"""


# ── Transfer Score Prompt ───────────────────────────────────────────────────

TRANSFER_SCORE_PROMPT = """You are an expert in solving Abstract Reasoning Corpus (ARC) tasks. Your goal is to analyze input-output examples to derive a pattern, and transform any given input grid into the corresponding output grid.

Someone has already identified a pattern and corresponding transformation in an attempt to solve the example input/output pairs for this problem. The pattern is described below.

The person has also applied the suggested transformation to the so called "challenge" inputs. For the challenge inputs, the correct outputs are not known.

Your task is to assess whether the transformation step works for the challenge inputs, and to check whether the person did correctly apply the steps to the challenge inputs.

# PROBLEM
For context, here is the problem to be solved, including the challenge inputs:

{problem}

# PATTERN
Here is the pattern and transformation step that someone has previously identified (this might or might not be the correct pattern):
```
{explanation}
```

# RESULTS ON CHALLENGE(S)
And here is what the person claims the outputs are for the challenge inputs, based on their transformation step above:

{feedback}

--
Please assess:
1. [applies_to_challenges] Is the identified pattern general enough to apply to the challenge inputs? Or does it need to be extended, generalized or modified to apply correctly?
2. [correctly_applied_pattern] Carefully review the challenge outputs given by the person. Do they correctly apply their transformation steps to the challenge inputs? You might want to manually apply the transformation steps to the challenge inputs yourself and compare the results to see if there are any discrepancies (even minor ones).
3. [consistent_with_examples] As a final sanity check, is the transformation as applied to the challenge inputs consistent with what is illustrated in the example input/output pairs?

Carefully assess these three aspects and then assign a score for each between 0.0 and 1.0. Only assign a score of 1 if you're COMPLETELY confident that the output is correct.
Pay special attention to part 2 (correctly_applied_pattern).

If there are more than one challenge input, verify the above for each challenge separately and report the lowest score among them.

Be VERY RIGOROUS! Even a small discrepancy (e.g. off-by-one error or incorrect order of colors) or sliver of doubt should lead to a reduction in your assessment score.

Common issues to look out for, among others:
* The transformation step contains a trigger condition that is not met for one of the challenge inputs.
* Even though the transformation step would apply to the challenge input, the result provided by the person does not follow the steps.
* A challenge input uses different color assignments than the examples, and hence the transformation is not applied correctly to the challenge input.
* A challenge input exposes a different variation of the pattern than what the transformation step covers.
* The person mixed up the order of a color or shape when producing the challenge output.

Please output three numbers as a JSON object with the following format:
```json
{{
    "applies_to_challenges": <score>,
    "correctly_applied_pattern": <score>,
    "consistent_with_examples": <score>
}}
```
Do not include any other text outside the JSON object.
"""


# ── Simplicity Score Prompt ─────────────────────────────────────────────────

SIMPLICITY_SCORE_PROMPT = """You are an expert code reviewer. Your task is to evaluate the simplicity and generality of the provided Python function based on the following criteria:
1. Number of branches: Fewer branches indicate simpler logic.
2. Number of literals and constants in the code: Fewer constants/literal values indicate more general code.
3. How many "color" values are hard-coded with special behavior in the solution? A color is a specific integer field value in the input grid. (can be zero)

Here is the code:
```python
{code}
```

Please output three numbers as a JSON object with the following format:
```json
{{
    "branch_count": <number_of_branches>,
    "literal_count": <number_of_literals>,
    "color_hardcoded_count": <number_of_hardcoded_colors>
}}
```
Do not include any other text outside the JSON object.

Don't overthink it! An approximate count is sufficient.
"""
