"""
Experiment 05: Analyze prompt sensitivity.
Compares baseline P1, rubric P2, and concise P3.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BASELINE_FILE = ROOT / "data" / "processed" / "llm_judge_predictions.jsonl"
NEW_FILE = ROOT / "data" / "processed" / "prompt_sensitivity_predictions.jsonl"
CONSENSUS_FILE = ROOT / "data" / "annotations" / "consensus_annotations_all_300.json"

SUMMARY_FILE = ROOT / "data" / "analysis" / "prompt_sensitivity_summary.json"
PAIR_FILE = ROOT / "data" / "analysis" / "prompt_sensitivity_pair_analysis.csv"


def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def accuracy_vs_consensus(predictions, consensus):
    matched = []
    for qid, row in predictions.items():
        human = consensus.get(qid, {}).get("correctness")
        judge = row.get("correctness")

        if human in (0, 1) and judge in (0, 1):
            matched.append((human, judge))

    if not matched:
        return None

    return sum(human == judge for human, judge in matched) / len(matched)


def pair_metrics(left, right):
    ids = sorted(set(left) & set(right))

    correctness_changes = 0
    binary_flips = 0
    quality_changes = 0
    quality_deltas = []

    for qid in ids:
        a = left[qid]
        b = right[qid]

        if a.get("correctness") != b.get("correctness"):
            correctness_changes += 1

        if a.get("correctness") in (0, 1) and b.get("correctness") in (0, 1):
            if a["correctness"] != b["correctness"]:
                binary_flips += 1

        qa = int(a["answer_quality"])
        qb = int(b["answer_quality"])

        if qa != qb:
            quality_changes += 1

        quality_deltas.append(qb - qa)

    return {
        "matched_examples": len(ids),
        "correctness_changed_count": correctness_changes,
        "correctness_changed_rate": (
            correctness_changes / len(ids) if ids else None
        ),
        "binary_correctness_flip_count": binary_flips,
        "binary_correctness_flip_rate": (
            binary_flips / len(ids) if ids else None
        ),
        "quality_changed_count": quality_changes,
        "quality_changed_rate": (
            quality_changes / len(ids) if ids else None
        ),
        "mean_quality_delta_right_minus_left": (
            sum(quality_deltas) / len(quality_deltas)
            if quality_deltas else None
        ),
    }


def main():
    baseline_rows = read_jsonl(BASELINE_FILE)
    new_rows = read_jsonl(NEW_FILE)

    with CONSENSUS_FILE.open("r", encoding="utf-8-sig") as f:
        consensus = json.load(f)

    p1 = {row["id"]: row for row in baseline_rows}

    p2 = {
        row["id"]: row
        for row in new_rows
        if row["prompt_version"] == "prompt_v2_rubric"
    }

    p3 = {
        row["id"]: row
        for row in new_rows
        if row["prompt_version"] == "prompt_v3_concise"
    }

    prompt_sets = {
        "P1_baseline": p1,
        "P2_rubric": p2,
        "P3_concise": p3,
    }

    summary = {
        "baseline_examples": len(p1),
        "p2_examples": len(p2),
        "p3_examples": len(p3),
        "accuracy_vs_human_consensus": {
            name: accuracy_vs_consensus(rows, consensus)
            for name, rows in prompt_sets.items()
        },
        "pairwise_comparisons": {
            "P1_vs_P2": pair_metrics(p1, p2),
            "P1_vs_P3": pair_metrics(p1, p3),
            "P2_vs_P3": pair_metrics(p2, p3),
        },
    }

    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    pair_rows = []
    all_ids = sorted(set(p1) | set(p2) | set(p3))

    for qid in all_ids:
        human = consensus.get(qid, {}).get("correctness")

        row = {
            "id": qid,
            "human_correctness": human,
        }

        for name, predictions in prompt_sets.items():
            pred = predictions.get(qid, {})
            short_name = name.replace("P1_baseline", "P1").replace(
                "P2_rubric", "P2"
            ).replace("P3_concise", "P3")

            row[f"{short_name}_correctness"] = pred.get("correctness")
            row[f"{short_name}_quality"] = pred.get("answer_quality")

        pair_rows.append(row)

    with PAIR_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=pair_rows[0].keys())
        writer.writeheader()
        writer.writerows(pair_rows)

    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved: {SUMMARY_FILE}")
    print(f"Pair analysis saved: {PAIR_FILE}")


if __name__ == "__main__":
    main()
