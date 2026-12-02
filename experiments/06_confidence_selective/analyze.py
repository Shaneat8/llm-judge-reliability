"""
Experiment 06: Confidence and Selective Evaluation Analysis.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = ROOT / "data" / "processed" / "confidence_predictions.jsonl"
CONSENSUS_FILE = ROOT / "data" / "annotations" / "consensus_annotations_all_300.json"

SUMMARY_FILE = ROOT / "data" / "analysis" / "confidence_summary.json"
PAIR_FILE = ROOT / "data" / "analysis" / "confidence_pair_analysis.csv"


def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def accuracy(rows):
    if not rows:
        return None
    return sum(human == judge for human, judge in rows) / len(rows)


def main():
    predictions = read_jsonl(PREDICTIONS_FILE)

    with CONSENSUS_FILE.open("r", encoding="utf-8-sig") as f:
        consensus = json.load(f)

    matched = []

    for pred in predictions:
        qid = pred["id"]
        human = consensus.get(qid, {}).get("correctness")
        judge = pred.get("correctness")
        confidence = pred.get("confidence")

        if human in (0, 1) and judge in (0, 1):
            matched.append({
                "id": qid,
                "human": human,
                "judge": judge,
                "confidence": int(confidence),
                "quality": pred.get("answer_quality"),
            })

    all_pairs = [(row["human"], row["judge"]) for row in matched]

    summary = {
        "total_predictions": len(predictions),
        "evaluable_examples": len(matched),
        "overall_accuracy": accuracy(all_pairs),
        "confidence_distribution": {},
        "accuracy_by_confidence": {},
        "selective_results": {},
    }

    for level in range(1, 6):
        level_rows = [
            row for row in matched
            if row["confidence"] == level
        ]

        level_pairs = [
            (row["human"], row["judge"])
            for row in level_rows
        ]

        summary["confidence_distribution"][str(level)] = len(level_rows)
        summary["accuracy_by_confidence"][str(level)] = {
            "count": len(level_rows),
            "accuracy": accuracy(level_pairs),
        }

    for threshold in (3, 4, 5):
        selected = [
            row for row in matched
            if row["confidence"] >= threshold
        ]

        selected_pairs = [
            (row["human"], row["judge"])
            for row in selected
        ]

        summary["selective_results"][str(threshold)] = {
            "confidence_threshold": threshold,
            "retained_examples": len(selected),
            "coverage": len(selected) / len(matched) if matched else None,
            "accuracy": accuracy(selected_pairs),
        }

    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with PAIR_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "id",
            "human_correctness",
            "judge_correctness",
            "confidence",
            "answer_quality",
            "judge_matches_human",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in matched:
            writer.writerow({
                "id": row["id"],
                "human_correctness": row["human"],
                "judge_correctness": row["judge"],
                "confidence": row["confidence"],
                "answer_quality": row["quality"],
                "judge_matches_human": int(row["human"] == row["judge"]),
            })

    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved: {SUMMARY_FILE}")
    print(f"Pair analysis saved: {PAIR_FILE}")


if __name__ == "__main__":
    main()
