import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "experiments" / "01_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from evaluate import load_predictions, normalize_label
from analyze_errors import (
    get_text,
    length_bucket,
    load_jsonl,
    normalize_correctness,
    word_count,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("correct", 1),
        ("true", 1),
        (1, 1),
        ("incorrect", 0),
        ("false", 0),
        (0, 0),
        ("uncertain", 2),
        ("unknown", 2),
        (None, 2),
    ],
)
def test_evaluation_script_normalizes_labels(value, expected):
    assert normalize_label(value) == expected


def test_error_analysis_script_normalizes_labels():
    assert normalize_correctness("Correct") == "Correct"
    assert normalize_correctness("false") == "Incorrect"
    assert normalize_correctness(None) == "Uncertain"


def test_error_analysis_text_and_length_helpers():
    record = {"reference_answers": ["first", "second"], "candidate_answer": "one two"}
    assert get_text(record, ["reference_answers"]) == "first | second"
    assert word_count(record["candidate_answer"]) == 2
    assert length_bucket(5) == "very_short_0_5"
    assert length_bucket(15) == "short_6_15"
    assert length_bucket(40) == "medium_16_40"
    assert length_bucket(41) == "long_41_plus"


def test_prediction_loader_indexes_by_id(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        json.dumps({"id": "q1", "correctness": "correct"}) + "\n"
        + json.dumps({"id": "q2", "correctness": "incorrect"}) + "\n",
        encoding="utf-8",
    )

    predictions = load_predictions(path)

    assert set(predictions) == {"q1", "q2"}
    assert predictions["q1"]["correctness"] == "correct"


def test_prediction_loader_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = json.dumps({"id": "q1", "correctness": "correct"})
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate prediction ID"):
        load_predictions(path)


def test_error_analysis_loader_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "records.jsonl"
    row = json.dumps({"id": "q1", "candidate_answer": "answer"})
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate record ID"):
        load_jsonl(path)
