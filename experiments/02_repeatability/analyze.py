
"""
Experiment 2: Analyze LLM Judge Repeatability

Compares:
Run 1 = baseline
Run 2 = repeatability run 2
Run 3 = repeatability run 3

Does not call Ollama.
Does not read human consensus labels.
"""

import csv
import json
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]

RUN_FILES = {
    "run_1": ROOT / "data" / "processed" / "llm_judge_predictions.jsonl",
    "run_2": ROOT / "data" / "processed" / "repeatability_run_2.jsonl",
    "run_3": ROOT / "data" / "processed" / "repeatability_run_3.jsonl",
}

OUTPUT_DIR = ROOT / "data" / "analysis"
SUMMARY_FILE = OUTPUT_DIR / "repeatability_summary.json"
DISAGREEMENTS_FILE = OUTPUT_DIR / "repeatability_disagreements.csv"

LABEL_NAMES = {
    0: "Incorrect",
    1: "Correct",
    2: "Uncertain",
}


def normalize_label(value):
    if value is None:
        return 2

    if isinstance(value, str):
        value = value.strip().lower()

        if value in ("correct", "true"):
            return 1
        if value in ("incorrect", "false"):
            return 0
        if value in ("uncertain", "unknown", "none", "null"):
            return 2

        value = int(value)

    if value == 1:
        return 1
    if value == 0:
        return 0

    return 2


def load_predictions(path):
    predictions = {}

    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                predictions[item["id"]] = item

    return predictions


def pairwise_metrics(pred_a, pred_b, common_ids):
    labels_a = []
    labels_b = []
    quality_a = []
    quality_b = []

    for qid in common_ids:
        a = pred_a[qid]
        b = pred_b[qid]

        labels_a.append(normalize_label(a.get("correctness")))
        labels_b.append(normalize_label(b.get("correctness")))

        qa = a.get("answer_quality")
        qb = b.get("answer_quality")

        if qa is not None and qb is not None:
            quality_a.append(int(qa))
            quality_b.append(int(qb))

    n = len(labels_a)

    exact_agreement = (
        sum(a == b for a, b in zip(labels_a, labels_b)) / n
        if n else None
    )

    kappa = (
        cohen_kappa_score(labels_a, labels_b, labels=[0, 1, 2])
        if n else None
    )

    quality_n = len(quality_a)

    quality_exact = (
        sum(a == b for a, b in zip(quality_a, quality_b))
        / quality_n
        if quality_n else None
    )

    quality_mae = (
        sum(abs(a - b) for a, b in zip(quality_a, quality_b))
        / quality_n
        if quality_n else None
    )

    return {
        "n": n,
        "correctness_exact_agreement": exact_agreement,
        "correctness_cohen_kappa": kappa,
        "quality_n": quality_n,
        "quality_exact_agreement": quality_exact,
        "quality_mae": quality_mae,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, path in RUN_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} predictions: {path}"
            )

    runs = {
        name: load_predictions(path)
        for name, path in RUN_FILES.items()
    }

    common_ids = sorted(
        set(runs["run_1"])
        & set(runs["run_2"])
        & set(runs["run_3"])
    )

    if not common_ids:
        raise ValueError("No matching IDs across the three runs.")

    print(f"Matched records across all runs: {len(common_ids)}")

    pair_comparisons = {
        "run_1_vs_run_2": ("run_1", "run_2"),
        "run_1_vs_run_3": ("run_1", "run_3"),
        "run_2_vs_run_3": ("run_2", "run_3"),
    }

    pair_results = {}

    for comparison, (a_name, b_name) in pair_comparisons.items():
        metrics = pairwise_metrics(
            runs[a_name],
            runs[b_name],
            common_ids,
        )

        pair_results[comparison] = metrics

        print(f"\n{comparison.upper().replace('_', ' ')}")
        print(
            "Correctness exact agreement: "
            f"{metrics['correctness_exact_agreement']:.4f}"
        )
        print(
            "Correctness Cohen's Kappa: "
            f"{metrics['correctness_cohen_kappa']:.4f}"
        )
        print(
            "Quality exact agreement: "
            f"{metrics['quality_exact_agreement']:.4f}"
        )
        print(
            "Quality MAE: "
            f"{metrics['quality_mae']:.4f}"
        )

    # Check if all three runs agree for each question
    all_three_correctness_match = 0
    all_three_quality_match = 0

    disagreement_rows = []

    for qid in common_ids:
        p1 = runs["run_1"][qid]
        p2 = runs["run_2"][qid]
        p3 = runs["run_3"][qid]

        c1 = normalize_label(p1.get("correctness"))
        c2 = normalize_label(p2.get("correctness"))
        c3 = normalize_label(p3.get("correctness"))

        q1 = p1.get("answer_quality")
        q2 = p2.get("answer_quality")
        q3 = p3.get("answer_quality")

        correctness_match = c1 == c2 == c3

        quality_match = (
            q1 is not None
            and q2 is not None
            and q3 is not None
            and int(q1) == int(q2) == int(q3)
        )

        if correctness_match:
            all_three_correctness_match += 1

        if quality_match:
            all_three_quality_match += 1

        if not correctness_match or not quality_match:
            disagreement_rows.append({
                "id": qid,
                "run_1_correctness": LABEL_NAMES[c1],
                "run_2_correctness": LABEL_NAMES[c2],
                "run_3_correctness": LABEL_NAMES[c3],
                "run_1_quality": q1,
                "run_2_quality": q2,
                "run_3_quality": q3,
                "correctness_all_three_match": int(
                    correctness_match
                ),
                "quality_all_three_match": int(
                    quality_match
                ),
            })

    n = len(common_ids)

    correctness_consistency = all_three_correctness_match / n
    quality_consistency = all_three_quality_match / n

    print("\nALL THREE RUNS")
    print(
        "Correctness consistency: "
        f"{correctness_consistency:.4f}"
    )
    print(
        "Quality-score consistency: "
        f"{quality_consistency:.4f}"
    )
    print(
        "Questions with any disagreement: "
        f"{len(disagreement_rows)}"
    )

    summary = {
        "experiment": "Repeatability",
        "model": "qwen3:8b",
        "prompt_version": "baseline_v1",
        "matched_records": n,
        "pairwise_comparisons": pair_results,
        "all_three_runs": {
            "correctness_exact_consistency": correctness_consistency,
            "quality_exact_consistency": quality_consistency,
            "correctness_identical_count": (
                all_three_correctness_match
            ),
            "quality_identical_count": (
                all_three_quality_match
            ),
            "questions_with_any_disagreement": (
                len(disagreement_rows)
            ),
        },
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    with DISAGREEMENTS_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        fieldnames = [
            "id",
            "run_1_correctness",
            "run_2_correctness",
            "run_3_correctness",
            "run_1_quality",
            "run_2_quality",
            "run_3_quality",
            "correctness_all_three_match",
            "quality_all_three_match",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(disagreement_rows)

    print("\nSaved results:")
    print(SUMMARY_FILE)
    print(DISAGREEMENTS_FILE)


if __name__ == "__main__":
    main()
