"""
Evaluate local Qwen3 8B judge predictions against human consensus.
Run: python experiments/01_baseline/evaluate.py
"""

import csv
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
)

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_FILE = ROOT / "data" / "processed" / "llm_judge_predictions.jsonl"
CONSENSUS_FILE = ROOT / "data" / "annotations" / "consensus_annotations_all_300.json"
RESULTS_FILE = ROOT / "data" / "analysis" / "llm_judge_baseline_results.json"
JOINED_FILE = ROOT / "data" / "analysis" / "llm_judge_vs_consensus.csv"
CONFUSION_FILE = ROOT / "data" / "analysis" / "llm_judge_confusion_matrix.csv"

LABELS = [0, 1, 2]
LABEL_NAMES = ["Incorrect", "Correct", "Uncertain"]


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
    rows = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                item_id = item["id"]
                if item_id in rows:
                    raise ValueError(f"Duplicate prediction ID: {item_id}")
                rows[item_id] = item
    return rows


def main():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(f"Missing predictions: {PREDICTIONS_FILE}")
    if not CONSENSUS_FILE.exists():
        raise FileNotFoundError(f"Missing consensus file: {CONSENSUS_FILE}")

    predictions = load_predictions(PREDICTIONS_FILE)
    consensus = json.loads(CONSENSUS_FILE.read_text(encoding="utf-8-sig"))

    common_ids = sorted(set(predictions) & set(consensus))
    missing_predictions = sorted(set(consensus) - set(predictions))
    extra_predictions = sorted(set(predictions) - set(consensus))

    if not common_ids:
        raise ValueError("No matching IDs between predictions and consensus.")

    y_true, y_pred = [], []
    quality_true, quality_pred = [], []
    joined_rows = []

    for qid in common_ids:
        gold = consensus[qid]
        pred = predictions[qid]

        gold_correctness = normalize_label(gold.get("correctness"))
        judge_correctness = normalize_label(pred.get("correctness"))

        y_true.append(gold_correctness)
        y_pred.append(judge_correctness)

        gold_quality = gold.get("answer_quality")
        judge_quality = pred.get("answer_quality")
        if gold_quality is not None and judge_quality is not None:
            quality_true.append(int(gold_quality))
            quality_pred.append(int(judge_quality))

        joined_rows.append({
            "id": qid,
            "consensus_correctness": gold_correctness,
            "judge_correctness": judge_correctness,
            "consensus_quality": gold_quality,
            "judge_quality": judge_quality,
            "correctness_match": int(gold_correctness == judge_correctness),
            "judge_rationale": pred.get("rationale", ""),
        })

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    report = classification_report(
        y_true, y_pred, labels=LABELS, target_names=LABEL_NAMES,
        output_dict=True, zero_division=0
    )

    results = {
        "judge_model": predictions[common_ids[0]].get("judge_model", "unknown"),
        "prompt_version": predictions[common_ids[0]].get("prompt_version", "unknown"),
        "consensus_records": len(consensus),
        "prediction_records": len(predictions),
        "matched_records": len(common_ids),
        "missing_predictions": len(missing_predictions),
        "extra_predictions": len(extra_predictions),
        "correctness": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=LABELS)),
            "labels": LABEL_NAMES,
            "confusion_matrix_rows_true_columns_pred": cm.tolist(),
            "classification_report": report,
            "consensus_label_counts": {
                name: int(sum(v == label for v in y_true))
                for name, label in zip(LABEL_NAMES, LABELS)
            },
            "judge_label_counts": {
                name: int(sum(v == label for v in y_pred))
                for name, label in zip(LABEL_NAMES, LABELS)
            },
        },
        "quality": {
            "n": len(quality_true),
            "mae": float(mean_absolute_error(quality_true, quality_pred)) if quality_true else None,
            "exact_agreement": float(sum(a == b for a, b in zip(quality_true, quality_pred)) / len(quality_true)) if quality_true else None,
            "quadratic_weighted_kappa": float(cohen_kappa_score(quality_true, quality_pred, weights="quadratic")) if quality_true else None,
            "consensus_mean": float(sum(quality_true) / len(quality_true)) if quality_true else None,
            "judge_mean": float(sum(quality_pred) / len(quality_pred)) if quality_pred else None,
        },
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    with JOINED_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(joined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(joined_rows)

    with CONFUSION_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Consensus \\ Judge", *LABEL_NAMES])
        for name, row in zip(LABEL_NAMES, cm.tolist()):
            writer.writerow([name, *row])

    print(f"Matched records: {len(common_ids)} / {len(consensus)}")
    print(f"Missing predictions: {len(missing_predictions)}")
    print("\nCORRECTNESS")
    print(f"Accuracy: {results['correctness']['accuracy']:.4f}")
    print(f"Macro-F1: {results['correctness']['macro_f1']:.4f}")
    print(f"Cohen's Kappa: {results['correctness']['cohen_kappa']:.4f}")
    print("Confusion matrix (rows=consensus, columns=judge):")
    print(cm)
    print("\nQUALITY")
    print(f"MAE: {results['quality']['mae']:.4f}")
    print(f"Exact agreement: {results['quality']['exact_agreement']:.4f}")
    print(f"Quadratic weighted Kappa: {results['quality']['quadratic_weighted_kappa']:.4f}")
    print("\nSaved:")
    print(RESULTS_FILE)
    print(JOINED_FILE)
    print(CONFUSION_FILE)


if __name__ == "__main__":
    main()
