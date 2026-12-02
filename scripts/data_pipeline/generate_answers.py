
import json
from pathlib import Path

import torch
from transformers import pipeline
from tqdm import tqdm


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "qa_dataset.jsonl"

OUTPUT_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"
MODEL_NAME = "deepset/roberta-base-squad2"

# Keep this fixed for reproducibility.
MAX_ANSWER_LENGTH = 100


# --------------------------------------------------
# 1. Check input dataset
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}\n"
        "Run scripts/data_pipeline/prepare_data.py first."
    )


# --------------------------------------------------
# 2. Load questions
# --------------------------------------------------

records = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:

    for line in f:
        records.append(json.loads(line))

print(f"Questions loaded: {len(records)}")


# --------------------------------------------------
# 3. Load pretrained QA model
# --------------------------------------------------

device = 0 if torch.cuda.is_available() else -1

print(f"Using device: {'GPU' if device == 0 else 'CPU'}")

print(f"Loading model: {MODEL_NAME}")

qa_model = pipeline(
    "question-answering",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=device
)


# --------------------------------------------------
# 4. Generate answers
# --------------------------------------------------

results = []

for record in tqdm(records, desc="Generating answers"):

    question = record["question"]
    context = record["context"]

    try:

        prediction = qa_model(
            question=question,
            context=context,
            handle_impossible_answer=True,
            max_answer_len=MAX_ANSWER_LENGTH
        )

        answer = prediction["answer"].strip()

        score = float(prediction["score"])

        # Empty answer means the model predicts
        # that the question is unanswerable.
        predicted_unanswerable = answer == ""

        result = {
            "id": record["id"],
            "split": record["split"],
            "question": question,
            "context": context,
            "reference_answers": record[
                "reference_answers"
            ],
            "has_answer": record["has_answer"],
            "candidate_answer": answer,
            "answerer_model": MODEL_NAME,
            "answerer_score": score,
            "predicted_unanswerable":
                predicted_unanswerable
        }

    except Exception as e:

        print(f"\nError on question {record['id']}: {e}")

        result = {
            "id": record["id"],
            "split": record["split"],
            "question": question,
            "context": context,
            "reference_answers": record[
                "reference_answers"
            ],
            "has_answer": record["has_answer"],
            "candidate_answer": "",
            "answerer_model": MODEL_NAME,
            "answerer_score": None,
            "predicted_unanswerable": None,
            "error": str(e)
        }

    results.append(result)


# --------------------------------------------------
# 5. Save generated answers
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    for result in results:

        f.write(
            json.dumps(result, ensure_ascii=False)
            + "\n"
        )


# --------------------------------------------------
# 6. Print summary
# --------------------------------------------------

successful = [
    r for r in results
    if "error" not in r
]

empty_answers = [
    r for r in successful
    if r["candidate_answer"] == ""
]

print("\nAnswer generation complete!")

print(f"Total questions: {len(results)}")
print(f"Successful: {len(successful)}")
print(f"Empty answers: {len(empty_answers)}")

print(f"\nSaved to: {OUTPUT_FILE}")
