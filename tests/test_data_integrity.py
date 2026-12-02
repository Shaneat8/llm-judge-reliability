import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ANNOTATIONS = DATA / "annotations"
ANALYSIS = DATA / "analysis"


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_candidate_dataset_has_300_unique_examples():
    candidates = load_jsonl(
        DATA / "processed" / "candidate_answers.jsonl"
    )

    assert len(candidates) == 300

    ids = [str(row["id"]) for row in candidates]
    assert len(ids) == len(set(ids))


def test_candidate_dataset_has_required_fields():
    candidates = load_jsonl(
        DATA / "processed" / "candidate_answers.jsonl"
    )

    required = {
        "id",
        "question",
        "context",
        "reference_answers",
        "candidate_answer",
    }

    for row in candidates:
        assert required.issubset(row.keys())


def test_consensus_annotations_match_dataset():
    candidates = load_jsonl(
        DATA / "processed" / "candidate_answers.jsonl"
    )
    consensus = load_json(
        ANNOTATIONS / "consensus_annotations_all_300.json"
    )

    candidate_ids = {str(row["id"]) for row in candidates}
    consensus_ids = {str(key) for key in consensus.keys()}

    assert len(consensus) == 300
    assert candidate_ids == consensus_ids


def test_consensus_annotations_have_required_fields():
    consensus = load_json(
        ANNOTATIONS / "consensus_annotations_all_300.json"
    )

    required = {
        "id",
        "correctness",
        "answer_status",
        "answer_quality",
    }

    for entry in consensus.values():
        assert required.issubset(entry.keys())


def test_baseline_confusion_matrix_totals_300():
    matrix = pd.read_csv(
        ANALYSIS / "llm_judge_confusion_matrix.csv",
        index_col=0,
    )

    assert matrix.values.sum() == 300


def test_baseline_confusion_matrix_accuracy_is_73_percent():
    matrix = pd.read_csv(
        ANALYSIS / "llm_judge_confusion_matrix.csv",
        index_col=0,
    )

    diagonal = sum(
        matrix.loc[label, label]
        for label in matrix.index
        if label in matrix.columns
    )

    accuracy = diagonal / matrix.values.sum()

    assert diagonal == 219
    assert abs(accuracy - 0.73) < 1e-9
