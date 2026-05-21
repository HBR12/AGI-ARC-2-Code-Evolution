# ARC-AGI-2 Code Evolution Solver

A high-performance, parallelized Python framework for solving the ARC-AGI-2 (Abstraction and Reasoning Corpus) challenges using LLM-driven program synthesis. 

By iteratively evolving, sandboxing, and evaluating code solutions within a Darwinian-style population structure, this framework searches the space of Python programs to find robust and generalizable grid transformation functions.

> [!NOTE]
> This framework's core scoring metrics and simplicity optimization weights are inspired by **Imbue's tuned coefficients**.

---

## 🏗️ Architecture Overview

The system operates as a Darwinian Code Evolver, maintaining a population of Python program organisms that are mutated and evaluated against training and challenge grids.

```mermaid
flowchart TB
    subgraph "Entry Point"
        A["main.py\n(CLI + Parallel Dispatcher)"]
    end

    subgraph "Evolution Engine"
        B["evolver.py\n(Orchestrates Loop)"]
    end

    subgraph "Population Control"
        C["population.py\n(Dynamic Selection & Archive)"]
    end

    subgraph "Code Mutation"
        D["mutators.py\n(Standard & Crossover Mutations)"]
    end

    subgraph "Evaluation & Scoring"
        E["evaluator.py\n(3-Part Fitness scoring)"]
    end

    subgraph "Execution Sandbox"
        F["sandbox.py\n(Subprocess Isolation)"]
    end

    subgraph "LLM Gateway"
        G["llm_client.py\n(DeepSeek API + Cost Tracking)"]
    end

    subgraph "Supporting Utilities"
        H["grid_utils.py\n(Formatting & Diffing)"]
        I["prompts.py\n(Structured Templates)"]
        J["models.py\n(Data Abstractions)"]
    end

    A --> B
    B --> C
    B --> D
    B --> E
    D --> G
    D --> H
    D --> I
    E --> F
    E --> G
    E --> H
    E --> I
    C --> J
    D --> J
    E --> J
    F --> J
```

---

## 🔄 The Code Evolution Pipeline

The framework treats the search for a reasoning solution as a code generation and refinement loop:

```mermaid
sequenceDiagram
    participant Main as main.py
    participant Evo as evolver.py
    participant Pop as population.py
    participant Mut as mutators.py
    participant Eval as evaluator.py
    participant Sand as sandbox.py
    participant LLM as llm_client.py

    Main->>Evo: evolve_task(task_id, task_data)
    
    Note over Evo: Initialize with identity function (transform(grid) -> grid)
    Evo->>Eval: evaluate(identity)
    Eval->>Sand: execute(code, input)
    Sand-->>Eval: Outputs & Soft Scores
    Eval-->>Evo: Baseline EvaluationResult (~0.2)
    Evo->>Pop: add(identity_organism, result)

    loop Every Generation (up to max_iterations)
        Evo->>Pop: sample_parents(n=2)
        Pop-->>Evo: [(Parent A, Result A), (Parent B, Result B)]
        
        loop For each sampled parent
            Evo->>Mut: standard_mutator.mutate(parent, feedback)
            Mut->>LLM: request_mutation(high_thinking)
            LLM-->>Mut: New code block & explanation
            Mut-->>Evo: Child Organism
            
            Evo->>Eval: verify_mutation(child, parent)
            Eval->>Sand: execute on all inputs
            Note over Eval: Rejects mutation if all outputs match the parent
            
            alt Outputs differ (Accept)
                Evo->>Eval: evaluate(child)
                Eval->>Sand: execute on all training & test inputs
                Eval->>LLM: transfer score (if all training outputs correct)
                Eval->>LLM: simplicity score
                Eval-->>Evo: Child EvaluationResult
                Evo->>Pop: add(child, result)
            else Outputs match (Reject)
                Note over Evo: Skip evaluation to save tokens
            end
        end

        opt Crossover Opportunity (~25% probability)
            Evo->>Mut: crossover_mutator.mutate(population)
            Mut->>Pop: sample_parents(n=3)
            Mut->>LLM: request_crossover(high_thinking)
            LLM-->>Mut: Synthesized Child Organism
            Evo->>Eval: evaluate(crossover_child)
            Evo->>Pop: add(crossover_child, result)
        end
        
        break When 2 distinct correct solutions are found
            Note over Evo: Early Exit!
        end
    end
    
    Evo->>Pop: get_top_distinct_outputs(k=2)
    Pop-->>Evo: Two best performing distinct organisms
    Evo-->>Main: Predictions & Stats
    Main->>Main: Save incrementally to CSV, JSON & JSONL
```

---

## 🧩 Module Deep Dive

### 1. The Orchestration Layer (`main.py`)
Provides the command-line interface and drives parallel execution over tasks using thread-safe mechanisms:
* **Parallel Task Solving**: Dispatches tasks to a `ThreadPoolExecutor` with a configurable number of workers (`--num_workers`).
* **Thread-Safe Writing**: A single global lock protects real-time saving. Results are written incrementally after each task is solved, preventing loss during crashes.
* **Resume Support**: Checks the existing `task_results.csv` and skips completed tasks when the `--resume` flag is supplied.

### 2. The Evolution Loop (`evolver.py`)
Coordinates the generation-by-generation advancement:
* Automatically boots from an identity function (`def transform(grid): return grid`).
* Conducts mutation verification to prune "no-op" semantic duplicates.
* Supports early termination immediately upon obtaining two distinct perfect candidates.

### 3. Population and Dynamic Selection (`population.py`)
Maintains active and historical candidates. Instead of random sampling, it selects parents proportionally to a weighted score:

$$\text{Weight} = \text{sigmoid}\big(\text{sharpness} \times (\text{score} - \text{midpoint})\big) \times \text{novelty\_bonus}$$

* **Sigmoid Activation**: Highlights top performers while suppressing mediocre solutions. The selection curve's gradient is set to a sharpness of `10`.
* **Dynamic Midpoint**: Adapts automatically by setting the midpoint to the **75th percentile** of all scores currently in the population. As the population grows smarter, selection pressure scales up seamlessly.
* **Novelty Bonus**: Boosts lesser-known branches by dividing the weight by $(1 + \text{children\_count})^{1.0}$, stopping the run from collapsing into a single local minimum.

### 4. Code Mutation Operators (`mutators.py`)
Translates evolutionary feedback into concrete code modifications:
* **StandardMutator**: Delivers structured prompts displaying grid visuals, error outputs, parent code, and natural language descriptions. It alternates between **Normal (50%)** mode (extending and fixing the code) and **Aggressive (50%)** mode (throwing out assumptions and rewriting the approach).
* **StreamlineMutator**: Activates if an organism solves all training examples but fails to generalise, requesting code styling, cleaning, and simplification.
* **CrossoverMutator**: Synthesizes ideas by passing three different parent codes to the LLM, prompting it to identify what each did correctly and build a hybrid version merging all distinct strengths.

### 5. Multi-Component Fitness Evaluator (`evaluator.py`)
Scores organisms based on a three-tier model using **Imbue's tuned coefficients**:

$$\text{Fitness Score} = 0.90 \times \text{Correctness} + 0.07 \times \text{Transfer} + 0.03 \times \text{Simplicity}$$

#### A. Correctness Score (90%)
Measures training execution. Soft scores are calculated by comparing cell-by-cell accuracy on the training grids. The score rescales according to baseline grid similarity, ensuring that the identity function lands at a benchmark of `0.2`. A bonus of `+0.1` is granted if every training grid matches perfectly.

#### B. Transfer Score (7%)
Acts as an automated generalization judge when all training cases are solved. An LLM assesses how clean and logical the program's reasoning is across three indices (each from 0 to 1):
1. `applies_to_challenges`: Generality of the logical reasoning.
2. `correctly_applied_pattern`: Correct application to unseen dimensions.
3. `consistent_with_examples`: Continuity with established examples.

These are multiplied together: $\text{Transfer} = a \times b \times c$.

#### C. Simplicity Score (3%)
Incentivizes general code and discourages over-fitting. An LLM acts as an analyzer to count branches, literal constants, and hardcoded colors. These metrics are combined with standard text length to calculate a penalty score using **Imbue's tuned simplicity coefficients**:

$$\text{Simplicity} = 0.2 \times \text{literal\_score} + 0.4 \times \text{color\_score} + 0.4 \times (1.0 - \text{length\_score})$$

### 6. Exec Sandbox Environment (`sandbox.py`)
Secures the system while executing machine-generated code:
* Runs generated Python strings inside isolated `ProcessPoolExecutor` subprocesses.
* Enforces a hard **30-second execution timeout** per test case.
* Catches all exceptions, infinite loops, and execution faults, wrapping them safely as `FailureCase` errors rather than crashing the main thread.

### 7. LLM Client & Routing (`llm_client.py`)
Optimizes API consumption and costs:
* **Logical Routing**: Passes complex mutation and crossover prompts to high-reasoning engines (`deepseek-reasoner` / R1) and lightweight evaluation tasks to standard fast chat engines (`deepseek-chat` / V3).
* **Exponential Backoff**: Integrates resilient automatic retries to absorb network issues or rate-limiting spikes.
* **Cost Tracking**: Logs token counts and maintains a global, thread-safe counter representing total API expenditure in USD.

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.11+
* DeepSeek API Key ([Platform Portal](https://platform.deepseek.com/))

### Installation
1. Clone the repository and navigate to the project directory:
   ```bash
   cd "Approach 2 Code Evolution"
   ```
2. Install the necessary packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your API credential by creating a `.env` file:
   ```bash
   cp .env.example .env
   ```
   Then open `.env` and paste your API key:
   ```env
   DEEPSEEK_API_KEY=your_key_here
   ```

---

## 🚀 Usage Guide

The solver parses files and saves output details locally. Here are standard commands to interact with the evolutionary loop:

### 1. Run a Specific Task
Target a single task for isolation and detailed logging:
```bash
python -m src.main --challenges data/arc-agi_training_challenges.json \
                   --solutions data/arc-agi_training_solutions.json \
                   --task_id 007bbfb7 --num_workers 1
```

### 2. Multi-Task Batch Run
Dispatch and solve a set of random tasks using parallel thread workers:
```bash
python -m src.main --challenges data/arc-agi_training_challenges.json \
                   --solutions data/arc-agi_training_solutions.json \
                   --num_tasks 5 --shuffle --num_workers 4
```

### 3. Resume Interrupted Solving
Instantly skip tasks that are already logged in your results CSV to save cost and pick up where you left off:
```bash
python -m src.main --challenges data/arc-agi_training_challenges.json \
                   --solutions data/arc-agi_training_solutions.json \
                   --resume
```

---

## 📂 Output Logs and Structure

All results are automatically output to the `--output_dir` (defaults to `results/`):

| Resource | Scope | Details |
|---|---|---|
| `results/task_results.csv` | Overview | CSV table detailing solved status, best evolutionary score, iteration count, and API cost. |
| `results/predictions.json` | Final Output | JSON mappings containing predicted test output grids formatted for direct leaderboard submission. |
| `results/results.jsonl` | Complete Log | Granular line-by-line dumps of task events, child populations, and raw scores. |
