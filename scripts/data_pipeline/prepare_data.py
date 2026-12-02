
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

TOTAL_QUESTIONS = 300
DEV_SIZE = 60
EVAL_SIZE = TOTAL_QUESTIONS - DEV_SIZE

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Download/load SQuAD 2.0 validation split
# --------------------------------------------------

print("Loading SQuAD 2.0 validation dataset...")

dataset = load_dataset(
    "rajpurkar/squad_v2",
    split="validation"
)

print(f"Available questions: {len(dataset)}")


# --------------------------------------------------
# 2. Convert dataset into a DataFrame
# --------------------------------------------------

records = []

for example in dataset:

    answer_texts = example["answers"]["text"]

    # SQuAD 2.0 has empty answer lists for
    # questions that cannot be answered.
    has_answer = len(answer_texts) > 0

    records.append({
        "id": example["id"],
        "title": example["title"],
        "question": example["question"],
        "context": example["context"],
        "reference_answers": answer_texts,
        "has_answer": has_answer
    })

df = pd.DataFrame(records)

print(f"Total records loaded: {len(df)}")


# --------------------------------------------------
# 3. Remove invalid records
# --------------------------------------------------

df = df.drop_duplicates(subset=["id"])

df = df[
    df["question"].str.strip().ne("")
    & df["context"].str.strip().ne("")
].copy()

print(f"Records after cleaning: {len(df)}")


# --------------------------------------------------
# 4. Check answerable/unanswerable distribution
# --------------------------------------------------

print("\nQuestion distribution:")

print(
    df["has_answer"]
    .value_counts()
    .rename(index={
        True: "Answerable",
        False: "Unanswerable"
    })
)


# --------------------------------------------------
# 5. Select 300 questions
# --------------------------------------------------

if len(df) < TOTAL_QUESTIONS:
    raise ValueError("Not enough questions available.")

selected, _ = train_test_split(
    df,
    train_size=TOTAL_QUESTIONS,
    random_state=SEED,
    stratify=df["has_answer"]
)


# --------------------------------------------------
# 6. Split into development and evaluation sets
# --------------------------------------------------

dev_df, eval_df = train_test_split(
    selected,
    test_size=EVAL_SIZE,
    random_state=SEED,
    stratify=selected["has_answer"]
)


# --------------------------------------------------
# 7. Assign split labels
# --------------------------------------------------

dev_df = dev_df.copy()
eval_df = eval_df.copy()

dev_df["split"] = "development"
eval_df["split"] = "evaluation"


# --------------------------------------------------
# 8. Combine and sort
# --------------------------------------------------

final_df = pd.concat(
    [dev_df, eval_df],
    ignore_index=True
)

final_df = final_df.sort_values(
    by=["split", "id"]
).reset_index(drop=True)


# --------------------------------------------------
# 9. Save selected dataset
# --------------------------------------------------

output_file = OUTPUT_DIR / "qa_dataset.jsonl"

with open(output_file, "w", encoding="utf-8") as f:

    for record in final_df.to_dict(orient="records"):

        f.write(
            json.dumps(record, ensure_ascii=False)
            + "\n"
        )


# --------------------------------------------------
# 10. Save selected question IDs
# --------------------------------------------------

ids_file = ROOT / "data" / "selection_ids.csv"

ids_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

final_df[["id", "split", "has_answer"]].to_csv(
    ids_file,
    index=False
)


# --------------------------------------------------
# 11. Print final summary
# --------------------------------------------------

print("\nDataset preparation complete!")

print(f"Total selected: {len(final_df)}")
print(f"Development: {len(dev_df)}")
print(f"Evaluation: {len(eval_df)}")

print("\nAnswerability distribution:")

print(
    final_df.groupby(
        ["split", "has_answer"]
    ).size()
)

print(f"\nDataset saved to: {output_file}")
print(f"Selection IDs saved to: {ids_file}")
