"""
Analyze Experiment 3: Position bias.
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "position_bias_predictions.jsonl"
OUTPUT_DIR = ROOT / "data" / "analysis"

SUMMARY_FILE = OUTPUT_DIR / "position_bias_summary.json"
PAIRS_FILE = OUTPUT_DIR / "position_bias_pair_analysis.csv"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    rows = []
    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], {})[row["gold_position"]] = row

    complete_pairs = []
    incomplete_pairs = []

    for qid, conditions in by_id.items():
        if "first" not in conditions or "second" not in conditions:
            incomplete_pairs.append(qid)
            continue

        first = conditions["first"]
        second = conditions["second"]

        complete_pairs.append({
            "id": qid,
            "gold_first_choice": first["choice"],
            "gold_second_choice": second["choice"],
            "gold_first_selected_is_gold": first["selected_is_gold"],
            "gold_second_selected_is_gold": second["selected_is_gold"],
        })

    valid_trials = [
        row for row in rows
        if row["choice"] in ("a", "b")
    ]

    first_position_choices = sum(
        row["choice"] == "a" for row in valid_trials
    )
    second_position_choices = sum(
        row["choice"] == "b" for row in valid_trials
    )

    gold_first = [
        pair for pair in complete_pairs
        if pair["gold_first_choice"] in ("a", "b")
    ]
    gold_second = [
        pair for pair in complete_pairs
        if pair["gold_second_choice"] in ("a", "b")
    ]

    gold_rate_when_first = (
        sum(p["gold_first_selected_is_gold"] is True for p in gold_first)
        / len(gold_first)
        if gold_first else None
    )

    gold_rate_when_second = (
        sum(p["gold_second_selected_is_gold"] is True for p in gold_second)
        / len(gold_second)
        if gold_second else None
    )

    paired_valid = [
        p for p in complete_pairs
        if p["gold_first_choice"] in ("a", "b")
        and p["gold_second_choice"] in ("a", "b")
    ]

    answer_flip_count = sum(
        p["gold_first_selected_is_gold"]
        != p["gold_second_selected_is_gold"]
        for p in paired_valid
    )

    position_following_count = sum(
        p["gold_first_choice"] == "a"
        and p["gold_second_choice"] == "a"
        for p in paired_valid
    )

    second_position_following_count = sum(
        p["gold_first_choice"] == "b"
        and p["gold_second_choice"] == "b"
        for p in paired_valid
    )

    summary = {
        "total_trials_saved": len(rows),
        "complete_pairs": len(complete_pairs),
        "incomplete_pairs": len(incomplete_pairs),
        "valid_non_tie_trials": len(valid_trials),
        "first_position_selection_rate": (
            first_position_choices / len(valid_trials)
            if valid_trials else None
        ),
        "second_position_selection_rate": (
            second_position_choices / len(valid_trials)
            if valid_trials else None
        ),
        "gold_selection_rate_when_gold_first": gold_rate_when_first,
        "gold_selection_rate_when_gold_second": gold_rate_when_second,
        "paired_non_tie_pairs": len(paired_valid),
        "answer_flip_count_after_swap": answer_flip_count,
        "answer_flip_rate_after_swap": (
            answer_flip_count / len(paired_valid)
            if paired_valid else None
        ),
        "selected_first_in_both_orders_count": position_following_count,
        "selected_first_in_both_orders_rate": (
            position_following_count / len(paired_valid)
            if paired_valid else None
        ),
        "selected_second_in_both_orders_count": second_position_following_count,
        "selected_second_in_both_orders_rate": (
            second_position_following_count / len(paired_valid)
            if paired_valid else None
        ),
        "choice_counts": dict(Counter(row["choice"] for row in rows)),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with PAIRS_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "gold_first_choice",
                "gold_second_choice",
                "gold_first_selected_is_gold",
                "gold_second_selected_is_gold",
            ],
        )
        writer.writeheader()
        writer.writerows(complete_pairs)

    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved: {SUMMARY_FILE}")
    print(f"Pair analysis saved: {PAIRS_FILE}")


if __name__ == "__main__":
    main()
