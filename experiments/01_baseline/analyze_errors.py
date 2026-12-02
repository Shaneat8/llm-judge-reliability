"""
Experiment 1: Error analysis for the baseline LLM judge.

Run from project root:
    python experiments/01_baseline/analyze_errors.py

Reads:
    data/processed/candidate_answers.jsonl
    data/processed/llm_judge_predictions.jsonl
    data/annotations/consensus_annotations_all_300.json

Writes:
    data/analysis/llm_judge_error_analysis.csv
    data/analysis/llm_judge_error_summary.json

Original data and baseline predictions are never modified.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CANDIDATES_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"
PREDICTIONS_FILE = ROOT / "data" / "processed" / "llm_judge_predictions.jsonl"
CONSENSUS_FILE = ROOT / "data" / "annotations" / "consensus_annotations_all_300.json"

ERROR_CSV = ROOT / "data" / "analysis" / "llm_judge_error_analysis.csv"
SUMMARY_JSON = ROOT / "data" / "analysis" / "llm_judge_error_summary.json"


def load_jsonl(path):
    rows = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                row_id = row["id"]
                if row_id in rows:
                    raise ValueError(f"Duplicate record ID: {row_id}")
                rows[row_id] = row
    return rows


def normalize_correctness(value):
    if value is None:
        return "Uncertain"
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("correct", "true"):
            return "Correct"
        if value in ("incorrect", "false"):
            return "Incorrect"
        if value in ("uncertain", "unknown", "null", "none"):
            return "Uncertain"
        value = int(value)
    return "Correct" if value == 1 else "Incorrect" if value == 0 else "Uncertain"


def get_text(record, keys):
    for key in keys:
        value = record.get(key)
        if value is not None:
            if isinstance(value, list):
                return " | ".join(str(x) for x in value)
            return str(value)
    return ""


def word_count(text):
    return len(text.split())


def length_bucket(n):
    if n <= 5:
        return "very_short_0_5"
    if n <= 15:
        return "short_6_15"
    if n <= 40:
        return "medium_16_40"
    return "long_41_plus"


def main():
    for path in (CANDIDATES_FILE, PREDICTIONS_FILE, CONSENSUS_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    candidates = load_jsonl(CANDIDATES_FILE)
    predictions = load_jsonl(PREDICTIONS_FILE)
    consensus = json.loads(CONSENSUS_FILE.read_text(encoding="utf-8-sig"))

    ids = sorted(set(candidates) & set(predictions) & set(consensus))
    if not ids:
        raise ValueError("No matching IDs across candidates, predictions, and consensus.")

    rows = []
    summary_counts = Counter()
    quality_error_by_bucket = defaultdict(list)
    correctness_by_bucket = defaultdict(lambda: Counter())
    error_examples = defaultdict(list)

    for qid in ids:
        c = candidates[qid]
        p = predictions[qid]
        h = consensus[qid]

        question = get_text(c, ["question"])
        context = get_text(c, ["context"])
        reference = get_text(c, ["reference_answers", "answers", "answer"])
        candidate = get_text(c, ["candidate_answer", "predicted_answer", "answer_text"])

        human_label = normalize_correctness(h.get("correctness"))
        judge_label = normalize_correctness(p.get("correctness"))
        match = human_label == judge_label

        human_quality = h.get("answer_quality")
        judge_quality = p.get("answer_quality")
        quality_abs_error = (
            abs(float(human_quality) - float(judge_quality))
            if human_quality is not None and judge_quality is not None
            else ""
        )

        answer_words = word_count(candidate)
        bucket = length_bucket(answer_words)
        error_type = "Agreement" if match else f"Human {human_label} / Judge {judge_label}"

        row = {
            "id": qid,
            "error_type": error_type,
            "human_correctness": human_label,
            "judge_correctness": judge_label,
            "correctness_match": int(match),
            "human_quality": human_quality,
            "judge_quality": judge_quality,
            "quality_absolute_error": quality_abs_error,
            "candidate_word_count": answer_words,
            "candidate_length_bucket": bucket,
            "question": question,
            "context": context,
            "reference_answer": reference,
            "candidate_answer": candidate,
            "judge_rationale": p.get("rationale", ""),
            "human_rationale": h.get("rationale", ""),
        }
        rows.append(row)

        summary_counts[error_type] += 1
        correctness_by_bucket[bucket]["total"] += 1
        correctness_by_bucket[bucket]["correct_matches"] += int(match)
        if quality_abs_error != "":
            quality_error_by_bucket[bucket].append(float(quality_abs_error))

        if not match:
            error_examples[error_type].append({
                "id": qid,
                "question": question,
                "candidate_answer": candidate,
                "human_label": human_label,
                "judge_label": judge_label,
                "judge_rationale": p.get("rationale", ""),
            })

    ERROR_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ERROR_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    length_summary = {}
    for bucket, counts in correctness_by_bucket.items():
        errors = quality_error_by_bucket.get(bucket, [])
        length_summary[bucket] = {
            "n": counts["total"],
            "correctness_agreement": counts["correct_matches"] / counts["total"],
            "quality_mae": sum(errors) / len(errors) if errors else None,
        }

    summary = {
        "matched_records": len(ids),
        "correctness_agreement_count": sum(
            1 for r in rows if r["correctness_match"] == 1
        ),
        "correctness_disagreement_count": sum(
            1 for r in rows if r["correctness_match"] == 0
        ),
        "error_type_counts": dict(summary_counts),
        "candidate_answer_length_analysis": length_summary,
        "note": (
            "Length buckets are descriptive error analysis, not causal evidence "
            "of verbosity bias. A controlled experiment is needed to test bias."
        ),
        "error_examples": dict(error_examples),
        "files": {
            "detailed_csv": str(ERROR_CSV.relative_to(ROOT)),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Matched records: {len(ids)}")
    print(f"Correctness agreements: {summary['correctness_agreement_count']}")
    print(f"Correctness disagreements: {summary['correctness_disagreement_count']}")
    print("\nError types:")
    for error_type, count in summary_counts.most_common():
        print(f"  {error_type}: {count}")
    print("\nAnswer-length breakdown:")
    for bucket, stats in length_summary.items():
        print(
            f"  {bucket}: n={stats['n']}, "
            f"agreement={stats['correctness_agreement']:.3f}, "
            f"quality_MAE={stats['quality_mae']:.3f}"
            if stats["quality_mae"] is not None
            else f"  {bucket}: n={stats['n']}, agreement={stats['correctness_agreement']:.3f}"
        )
    print("\nSaved:")
    print(ERROR_CSV)
    print(SUMMARY_JSON)


if __name__ == "__main__":
    main()
