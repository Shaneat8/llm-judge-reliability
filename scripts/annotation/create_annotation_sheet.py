
import csv
import json
import random
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_FILE = Path("data/processed/candidate_answers.jsonl")
OUTPUT_DIR = Path("data/annotations")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load candidate answers
# --------------------------------------------------

records = []

with INPUT_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        records.append(json.loads(line))

print(f"Loaded {len(records)} candidate answers")

# --------------------------------------------------
# Annotation columns
# --------------------------------------------------

fieldnames = [
    "id",
    "question",
    "context",
    "reference_answers",
    "candidate_answer",
    "correctness",
    "answer_status",
    "answer_quality",
    "rationale",
]

# --------------------------------------------------
# Create / resume annotation sheets
# --------------------------------------------------

annotators = {
    "annotator_1": 101,
    "annotator_2": 202,
}

for annotator, seed in annotators.items():

    output_file = OUTPUT_DIR / f"{annotator}.csv"

    # Load existing annotations
    existing_rows = {}

    if output_file.exists():
        with output_file.open(
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                existing_rows[row["id"]] = row

    # Identify unanswered records
    unanswered_records = [
        record
        for record in records
        if (
            record["id"] not in existing_rows
            or not existing_rows[record["id"]].get(
                "correctness", ""
            ).strip()
        )
    ]

    # Same randomized order every time
    shuffled_records = unanswered_records.copy()
    random.Random(seed).shuffle(shuffled_records)

    # Write remaining unanswered questions
    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for record in shuffled_records:

            # Preserve existing annotation if available
            if record["id"] in existing_rows:
                writer.writerow(existing_rows[record["id"]])

            else:
                writer.writerow({
                    "id": record["id"],
                    "question": record["question"],
                    "context": record["context"],
                    "reference_answers": " | ".join(
                        record.get("reference_answers", [])
                    ),
                    "candidate_answer": record.get(
                        "candidate_answer", ""
                    ),
                    "correctness": "",
                    "answer_status": "",
                    "answer_quality": "",
                    "rationale": "",
                })

    print(
        f"{annotator}: "
        f"{len(unanswered_records)} unanswered questions"
    )

print("Remaining annotation sheets created!")
