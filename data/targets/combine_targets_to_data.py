from __future__ import annotations

import argparse
import json
from pathlib import Path


def _build_key(task_dir: Path, json_path: Path) -> str:
    """
    Key format: relative path from task_dir, without the `.json` suffix.

    Examples:
      - task_dir/a/b/xyz.json -> "a/b/xyz"
      - task_dir/xyz.json     -> "xyz"
    """
    rel = json_path.relative_to(task_dir).with_suffix("")
    return rel.as_posix()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Combine per-task ARC JSON files into a single data.json bundle."
    )
    parser.add_argument(
        "--task-dir",
        default=str(Path(__file__).resolve().parent),
        help="Root directory containing per-task *.json files (default: data/evaluation/targets).",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "data.json"),
        help="Where to write the combined JSON (default: data/evaluation/data.json).",
    )
    parser.add_argument(
        "--pattern",
        default="*.json",
        help="Glob pattern for task files under task-dir (default: *.json).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan for JSON files under task-dir.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N JSON files (0 = no limit). Useful for smoke tests.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print output JSON (larger file).",
    )
    parser.add_argument(
        "--on-duplicate",
        choices=["error", "overwrite"],
        default="error",
        help="What to do if two files map to the same key (default: error).",
    )

    args = parser.parse_args()

    task_dir = Path(args.task_dir).resolve()
    out_path = Path(args.output).resolve()

    if not task_dir.is_dir():
        raise FileNotFoundError(f"--task-dir not found or not a directory: {task_dir}")

    if args.recursive:
        json_paths = sorted(task_dir.rglob(args.pattern))
    else:
        json_paths = sorted(task_dir.glob(args.pattern))

    # Exclude the output if it's inside the task dir (common when user sets --output=task-dir/data.json)
    json_paths = [p for p in json_paths if p.resolve() != out_path]

    if args.limit and args.limit > 0:
        json_paths = json_paths[: args.limit]

    if not json_paths:
        raise FileNotFoundError(f"No JSON files found in {task_dir} (pattern: {args.pattern}).")

    combined: dict[str, dict] = {}

    for json_path in json_paths:
        key = _build_key(task_dir, json_path)
        raw = json.loads(json_path.read_text(encoding="utf-8"))

        if not isinstance(raw, dict) or "train" not in raw or "test" not in raw:
            raise ValueError(f"File does not look like a task bundle: {json_path} (key={key})")

        if key in combined:
            if args.on_duplicate == "error":
                raise ValueError(f"Duplicate key '{key}' from {json_path}")
            # overwrite if requested

        combined[key] = {"train": raw["train"], "test": raw["test"]}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(combined, f, indent=2, ensure_ascii=False)
        else:
            json.dump(combined, f, separators=(",", ":"), ensure_ascii=False)

    print(f"Wrote {len(combined)} task(s) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

