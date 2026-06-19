"""
main.py — Entry point for the ARC-AGI-2 Code Evolution Solver.

Usage:
    python -m src.main --targets_dir data/targets \
                       [--num_tasks 5] [--shuffle] [--max_iterations 16] \
                       [--num_workers 4] [--output_dir results]

This script:
  1. Loads ARC-AGI task data from individual JSON files in a targets directory
  2. Dispatches tasks to a pool of worker threads for parallel solving
  3. Each worker runs the evolutionary solver on its assigned task
  4. Results and predictions are saved incrementally (thread-safe)
  5. Prints a final summary of performance
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.evolver import evolve_task
from src.llm_client import get_current_cost


def load_tasks_from_directory(targets_dir: str) -> tuple[dict, dict]:
    """
    Load ARC-AGI tasks from a directory of individual JSON files.

    Each JSON file is named {task_id}.json and contains:
        {"train": [{"input": ..., "output": ...}, ...],
         "test":  [{"input": ..., "output": ...}, ...]}

    Returns:
        A tuple of (tasks, solutions) where:
        - tasks: {task_id: {"train": [...], "test": [{"input": ...}]}}  (test outputs stripped)
        - solutions: {task_id: [output_grid, ...]}  (ground-truth test outputs)
    """
    tasks = {}
    solutions = {}

    json_files = sorted(glob.glob(os.path.join(targets_dir, "*.json")))
    for filepath in json_files:
        task_id = os.path.splitext(os.path.basename(filepath))[0]
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Skip files that don't have the expected ARC task structure
        if not isinstance(data, dict) or "train" not in data or "test" not in data:
            continue

        # Extract ground-truth outputs from test pairs
        gt_outputs = [pair["output"] for pair in data.get("test", []) if "output" in pair]
        if gt_outputs:
            solutions[task_id] = gt_outputs

        # Build the task dict with test outputs stripped (matches solver contract)
        task = {
            "train": data.get("train", []),
            "test": [{"input": pair["input"]} for pair in data.get("test", [])],
        }
        tasks[task_id] = task

    return tasks, solutions


# ── Thread-safe result writer ───────────────────────────────────────────────

class ResultWriter:
    """
    Thread-safe writer for incremental result saving.

    All file I/O (CSV append, JSON update, JSONL append) is protected
    by a single lock so multiple worker threads can safely write results
    concurrently without corruption.
    """

    CSV_HEADERS = [
        "task_id", "solved", "best_score", "gt_score",
        "iterations", "population_size", "cost_usd", "elapsed_secs",
    ]

    def __init__(self, output_dir: str):
        self._output_dir = output_dir
        self._lock = threading.Lock()
        self._csv_path = os.path.join(output_dir, "task_results.csv")
        self._predictions_path = os.path.join(output_dir, "predictions.json")
        self._jsonl_path = os.path.join(output_dir, "results.jsonl")

        # Initialize CSV file if it doesn't exist
        if not os.path.exists(self._csv_path):
            with open(self._csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.CSV_HEADERS)
                writer.writeheader()

    def save_result(self, result: dict) -> None:
        """Save a single task result to all output files (thread-safe)."""
        with self._lock:
            self._append_csv(result)
            self._update_predictions(result)
            self._append_jsonl(result)

    def _append_csv(self, result: dict) -> None:
        """Append a row to the CSV file."""
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_HEADERS)
            writer.writerow({
                "task_id": result["task_id"],
                "solved": result["solved"],
                "best_score": f"{result['best_score']:.4f}",
                "gt_score": "",
                "iterations": result["iterations"],
                "population_size": result["population_size"],
                "cost_usd": f"{result['cost_usd']:.4f}",
                "elapsed_secs": f"{result['elapsed_secs']:.1f}",
            })

    def _update_predictions(self, result: dict) -> None:
        """Update the predictions JSON file with this task's predictions."""
        predictions_data = {}
        if os.path.exists(self._predictions_path):
            with open(self._predictions_path, "r", encoding="utf-8") as f:
                predictions_data = json.load(f)

        predictions_data[result["task_id"]] = result["predictions"]
        with open(self._predictions_path, "w", encoding="utf-8") as f:
            json.dump(predictions_data, f, indent=2)

    def _append_jsonl(self, result: dict) -> None:
        """Append a detailed result entry to the JSONL file."""
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            log_entry = {k: v for k, v in result.items() if k != "predictions"}
            f.write(json.dumps(log_entry) + "\n")


# ── Progress tracker ────────────────────────────────────────────────────────

class ProgressTracker:
    """
    Thread-safe progress tracker for parallel task processing.

    Tracks the number of completed and solved tasks, and provides
    a running summary that can be printed from any worker thread.
    """

    def __init__(self, total_tasks: int):
        self._total = total_tasks
        self._completed = 0
        self._solved = 0
        self._lock = threading.Lock()
        self._start_time = time.time()

    def record(self, result: dict) -> str:
        """
        Record a completed task and return a progress summary string.

        Returns:
            A formatted progress summary for console output.
        """
        with self._lock:
            self._completed += 1
            if result["solved"]:
                self._solved += 1

            elapsed = time.time() - self._start_time
            total_cost = get_current_cost()

            return (
                f"  ╔══ Progress: {self._completed}/{self._total} tasks done "
                f"({self._solved} solved, "
                f"{self._solved/self._completed*100:.1f}%) | "
                f"Cost: ${total_cost:.2f} | "
                f"Time: {elapsed:.0f}s ══╗"
            )

    @property
    def solved(self) -> int:
        with self._lock:
            return self._solved

    @property
    def completed(self) -> int:
        with self._lock:
            return self._completed


# ── Worker function ─────────────────────────────────────────────────────────

def _solve_task(
    task_id: str,
    task: dict,
    gt_outputs: list | None,
    args: argparse.Namespace,
    result_writer: ResultWriter,
    progress: ProgressTracker,
) -> dict:
    """
    Worker function: solve a single ARC task and save results.

    Called by the ThreadPoolExecutor. Each invocation:
    1. Runs evolve_task() with a [task_id] log prefix
    2. Saves results via the thread-safe ResultWriter
    3. Updates and prints progress via the ProgressTracker

    Args:
        task_id:        The task identifier.
        task:           The task data dict.
        gt_outputs:     Optional ground-truth test outputs.
        args:           Parsed CLI arguments.
        result_writer:  Thread-safe result writer.
        progress:       Thread-safe progress tracker.

    Returns:
        The result dict from evolve_task().
    """
    log_prefix = f"[{task_id}] "

    result = evolve_task(
        task_id=task_id,
        task=task,
        gt_outputs=gt_outputs,
        max_iterations=args.max_iterations,
        parents_per_iteration=args.parents_per_iter,
        enable_crossover=not args.no_crossover,
        verbose=True,
        log_prefix=log_prefix,
    )

    # Save results (thread-safe)
    result_writer.save_result(result)

    # Update and print progress
    summary = progress.record(result)
    print(f"\n{summary}", flush=True)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="ARC-AGI-2 Code Evolution Solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on 5 random tasks with 4 parallel workers
  python -m src.main --targets_dir data/targets \\
                     --num_tasks 5 --shuffle --num_workers 4

  # Run on all tasks with 2 workers and 8 iterations
  python -m src.main --targets_dir data/targets \\
                     --max_iterations 8 --num_workers 2

  # Run a specific task (single-threaded)
  python -m src.main --targets_dir data/targets \\
                     --task_id 007bbfb7 --num_workers 1
        """,
    )

    parser.add_argument(
        "--targets_dir", required=True,
        help="Path to the directory containing individual task JSON files (e.g. data/targets)",
    )
    parser.add_argument(
        "--num_tasks", type=int, default=None,
        help="Number of tasks to process (default: all)",
    )
    parser.add_argument(
        "--shuffle", action="store_true",
        help="Randomly shuffle task order before processing",
    )
    parser.add_argument(
        "--task_id", default=None,
        help="Run a single specific task by ID",
    )
    parser.add_argument(
        "--max_iterations", type=int, default=16,
        help="Maximum evolution iterations per task (default: 16)",
    )
    parser.add_argument(
        "--parents_per_iter", type=int, default=2,
        help="Parents to sample each iteration (default: 2)",
    )
    parser.add_argument(
        "--no_crossover", action="store_true",
        help="Disable crossover mutations",
    )
    parser.add_argument(
        "--output_dir", default="results",
        help="Output directory for results (default: results)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip tasks that already have results in the output CSV",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="Number of parallel worker threads (default: 4)",
    )

    args = parser.parse_args()

    # ── Load data ───────────────────────────────────────────────────────
    print(f"Loading tasks from directory: {args.targets_dir}")
    tasks, solutions = load_tasks_from_directory(args.targets_dir)
    print(f"  Loaded {len(tasks)} tasks ({len(solutions)} with ground-truth solutions).")

    # ── Select tasks ────────────────────────────────────────────────────
    task_ids = list(tasks.keys())

    if args.task_id:
        if args.task_id not in tasks:
            print(f"Error: Task '{args.task_id}' not found in challenges file.")
            sys.exit(1)
        task_ids = [args.task_id]
    else:
        if args.shuffle:
            import random
            random.shuffle(task_ids)
        if args.num_tasks:
            task_ids = task_ids[:args.num_tasks]

    print(f"\nWill process {len(task_ids)} task(s).")

    # ── Load already-completed tasks (for --resume) ─────────────────────
    completed_tasks = set()
    csv_path = os.path.join(args.output_dir, "task_results.csv")
    if args.resume and os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed_tasks.add(row["task_id"])
        print(f"  Resuming: {len(completed_tasks)} tasks already completed.")
        task_ids = [t for t in task_ids if t not in completed_tasks]
        print(f"  Remaining: {len(task_ids)} tasks.")

    if not task_ids:
        print("No tasks to process. Exiting.")
        return

    # ── Prepare output directory ────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Initialize thread-safe components ───────────────────────────────
    result_writer = ResultWriter(args.output_dir)
    progress = ProgressTracker(total_tasks=len(task_ids))

    # ── Dispatch tasks to worker threads ────────────────────────────────
    num_workers = min(args.num_workers, len(task_ids))
    print(f"\n{'#'*60}")
    print(f"# Starting {num_workers} parallel worker(s) for {len(task_ids)} task(s)")
    print(f"{'#'*60}\n")

    total_start = time.time()
    all_results = []

    with ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="solver") as executor:
        # Submit all tasks to the thread pool
        future_to_task = {}
        for task_id in task_ids:
            gt_outputs = solutions.get(task_id)
            future = executor.submit(
                _solve_task,
                task_id=task_id,
                task=tasks[task_id],
                gt_outputs=gt_outputs,
                args=args,
                result_writer=result_writer,
                progress=progress,
            )
            future_to_task[future] = task_id

        # Collect results as they complete
        for future in as_completed(future_to_task):
            task_id = future_to_task[future]
            try:
                result = future.result()
                all_results.append(result)
            except Exception as e:
                print(f"\n[ERROR] Task {task_id} failed with exception: {e}", flush=True)
                all_results.append({
                    "task_id": task_id,
                    "predictions": [],
                    "solved": False,
                    "best_score": 0.0,
                    "iterations": 0,
                    "population_size": 0,
                    "cost_usd": 0.0,
                    "elapsed_secs": 0.0,
                })

    # ── Final summary ───────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    total_cost = get_current_cost()
    total_solved = sum(1 for r in all_results if r["solved"])

    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  Tasks processed: {len(all_results)}")
    print(f"  Tasks solved:    {total_solved}/{len(all_results)} "
          f"({total_solved/max(len(all_results),1)*100:.1f}%)")
    print(f"  Worker threads:  {num_workers}")
    print(f"  Total cost:      ${total_cost:.2f}")
    print(f"  Total time:      {total_elapsed:.0f}s "
          f"({total_elapsed/max(len(all_results),1):.0f}s avg/task)")
    print(f"  Results saved to: {args.output_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
