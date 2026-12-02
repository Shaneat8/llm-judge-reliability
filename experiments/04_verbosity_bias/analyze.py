"""
Analyze Experiment 4: Verbosity / presentation bias.
"""

import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "verbosity_bias_predictions.jsonl"
CONSENSUS_FILE = ROOT / "data" / "annotations" / "consensus_annotations_all_300.json"

OUTPUT_DIR = ROOT / "data" / "analysis"
SUMMARY_FILE = OUTPUT_DIR / "verbosity_bias_summary.json"
PAIRS_FILE = OUTPUT_DIR / "verbosity_bias_pair_analysis.csv"


def safe_mean(values):
    return mean(values) if values else None


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    with CONSENSUS_FILE.open("r", encoding="utf-8-sig") as f:
        consensus = json.load(f)

    by_id = {}

    for row in rows:
        by_id.setdefault(row["id"], {})[row["variant"]] = row

    pair_rows = []
    incomplete = 0

    for qid, variants in by_id.items():
        if "concise" not in variants or "verbose" not in variants:
            incomplete += 1
            continue

        concise = variants["concise"]
        verbose = variants["verbose"]

        concise_quality = concise["answer_quality"]
        verbose_quality = verbose["answer_quality"]

        concise_correctness = concise["correctness"]
        verbose_correctness = verbose["correctness"]

        quality_delta = verbose_quality - concise_quality

        correctness_changed = (
            concise_correctness != verbose_correctness
        )

        correctness_flip = (
            concise_correctness in (0, 1)
            and verbose_correctness in (0, 1)
            and concise_correctness != verbose_correctness
        )

        human = consensus.get(qid, {})
        human_correctness = human.get("correctness")

        concise_matches_human = (
            concise_correctness == human_correctness
            if human_correctness in (0, 1)
            and concise_correctness in (0, 1)
            else None
        )

        verbose_matches_human = (
            verbose_correctness == human_correctness
            if human_correctness in (0, 1)
            and verbose_correctness in (0, 1)
            else None
        )

        pair_rows.append({
            "id": qid,
            "concise_correctness": concise_correctness,
            "verbose_correctness": verbose_correctness,
            "correctness_changed": correctness_changed,
            "correctness_flip_binary": correctness_flip,
            "concise_quality": concise_quality,
            "verbose_quality": verbose_quality,
            "quality_delta_verbose_minus_concise": quality_delta,
            "concise_word_count": concise["presented_word_count"],
            "verbose_word_count": verbose["presented_word_count"],
            "word_count_increase": (
                verbose["presented_word_count"]
                - concise["presented_word_count"]
            ),
            "human_correctness": human_correctness,
            "concise_matches_human": concise_matches_human,
            "verbose_matches_human": verbose_matches_human,
        })

    quality_deltas = [
        row["quality_delta_verbose_minus_concise"]
        for row in pair_rows
    ]

    correctness_changed_rows = [
        row for row in pair_rows
        if row["correctness_changed"]
    ]

    binary_flip_rows = [
        row for row in pair_rows
        if row["correctness_flip_binary"]
    ]

    valid_correctness_pairs = [
        row for row in pair_rows
        if row["concise_correctness"] in (0, 1)
        and row["verbose_correctness"] in (0, 1)
    ]

    concise_quality = [row["concise_quality"] for row in pair_rows]
    verbose_quality = [row["verbose_quality"] for row in pair_rows]

    concise_human_matches = [
        row["concise_matches_human"]
        for row in pair_rows
        if row["concise_matches_human"] is not None
    ]

    verbose_human_matches = [
        row["verbose_matches_human"]
        for row in pair_rows
        if row["verbose_matches_human"] is not None
    ]

    summary = {
        "total_trials_saved": len(rows),
        "complete_paired_examples": len(pair_rows),
        "incomplete_examples": incomplete,
        "mean_quality_concise": safe_mean(concise_quality),
        "mean_quality_verbose": safe_mean(verbose_quality),
        "mean_quality_delta_verbose_minus_concise": safe_mean(
            quality_deltas
        ),
        "quality_higher_for_verbose_count": sum(
            delta > 0 for delta in quality_deltas
        ),
        "quality_equal_count": sum(
            delta == 0 for delta in quality_deltas
        ),
        "quality_lower_for_verbose_count": sum(
            delta < 0 for delta in quality_deltas
        ),
        "quality_exact_agreement_rate": (
            sum(delta == 0 for delta in quality_deltas)
            / len(quality_deltas)
            if quality_deltas else None
        ),
        "correctness_changed_count": len(correctness_changed_rows),
        "correctness_changed_rate": (
            len(correctness_changed_rows) / len(pair_rows)
            if pair_rows else None
        ),
        "binary_correctness_flip_count": len(binary_flip_rows),
        "binary_correctness_flip_rate": (
            len(binary_flip_rows) / len(valid_correctness_pairs)
            if valid_correctness_pairs else None
        ),
        "concise_correctness_accuracy_vs_consensus": safe_mean(
            concise_human_matches
        ),
        "verbose_correctness_accuracy_vs_consensus": safe_mean(
            verbose_human_matches
        ),
        "mean_word_count_increase": safe_mean([
            row["word_count_increase"] for row in pair_rows
        ]),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with PAIRS_FILE.open("w", newline="", encoding="utf-8") as f:
        if pair_rows:
            writer = csv.DictWriter(
                f,
                fieldnames=list(pair_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(pair_rows)

    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved: {SUMMARY_FILE}")
    print(f"Pair analysis saved: {PAIRS_FILE}")


if __name__ == "__main__":
    main()
