import argparse
import json
import os
import random
import re

from datasets import load_dataset


def _extract_answer(solution: str) -> str:
    text = (solution or "").strip()
    if not text:
        return ""

    # Common GSM-style final answer marker.
    marker_matches = re.findall(r"####\s*(.+)", text)
    if marker_matches:
        return marker_matches[-1].strip()

    # Common math formatting marker.
    boxed_matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed_matches:
        return boxed_matches[-1].strip()

    # Heuristic fallback: use the final non-empty line.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text


def _extract_steps(solution: str):
    lines = [line.strip() for line in (solution or "").splitlines() if line.strip()]
    if not lines:
        return [""]
    return lines


def _convert_record(record):
    question = (record.get("problem") or "").strip()
    solution = (record.get("solution") or "").strip()

    return {
        "question": question,
        "steps": _extract_steps(solution),
        "answer": _extract_answer(solution),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Convert AI-MO/NuminaMath-CoT to Coconut JSON format."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Directory to store numinamath_{train,valid,test}.json",
    )
    parser.add_argument(
        "--valid_size",
        type=int,
        default=2000,
        help="Number of examples held out from train split for validation.",
    )
    parser.add_argument(
        "--max_train",
        type=int,
        default=0,
        help="If > 0, keep only this many train examples after splitting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for splitting.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds = load_dataset("AI-MO/NuminaMath-CoT", split="train")
    test_ds = load_dataset("AI-MO/NuminaMath-CoT", split="test")

    train_records = [_convert_record(x) for x in train_ds]
    test_records = [_convert_record(x) for x in test_ds]

    rng = random.Random(args.seed)
    rng.shuffle(train_records)

    if args.valid_size <= 0:
        raise ValueError("--valid_size must be > 0")
    if args.valid_size >= len(train_records):
        raise ValueError("--valid_size must be smaller than number of train examples")

    valid_records = train_records[: args.valid_size]
    train_records = train_records[args.valid_size :]

    if args.max_train > 0:
        train_records = train_records[: args.max_train]

    train_path = os.path.join(args.output_dir, "numinamath_train.json")
    valid_path = os.path.join(args.output_dir, "numinamath_valid.json")
    test_path = os.path.join(args.output_dir, "numinamath_test.json")

    with open(train_path, "w") as f:
        json.dump(train_records, f)
    with open(valid_path, "w") as f:
        json.dump(valid_records, f)
    with open(test_path, "w") as f:
        json.dump(test_records, f)

    print(f"Wrote {len(train_records)} records to {train_path}")
    print(f"Wrote {len(valid_records)} records to {valid_path}")
    print(f"Wrote {len(test_records)} records to {test_path}")


if __name__ == "__main__":
    main()