
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    accuracy_score,
)

# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = ROOT / "data" / "annotations"
OUTPUT_DIR = ROOT / "data" / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE_1 = ANNOTATION_DIR / "annotator_1.json"
FILE_2 = ANNOTATION_DIR / "annotator_2.json"


# --------------------------------------------------
# Load annotations
# --------------------------------------------------

def load_annotations(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


annotations_1 = load_annotations(FILE_1)
annotations_2 = load_annotations(FILE_2)


# --------------------------------------------------
# Convert correctness into consistent labels
# --------------------------------------------------

def get_correctness(annotation):
    status = annotation.get("answer_status")
    correctness = annotation.get("correctness")

    if status == "uncertain" or correctness is None:
        return "Uncertain"

    if correctness == 1:
        return "Correct"

    if correctness == 0:
        return "Incorrect"

    raise ValueError(
        f"Unexpected correctness value: {correctness}"
    )


# --------------------------------------------------
# Find common annotated questions
# --------------------------------------------------

ids_1 = set(annotations_1.keys())
ids_2 = set(annotations_2.keys())

common_ids = sorted(ids_1.intersection(ids_2))

only_1 = sorted(ids_1 - ids_2)
only_2 = sorted(ids_2 - ids_1)

print("\n========== ANNOTATION COVERAGE ==========")
print(f"Annotator 1 total: {len(ids_1)}")
print(f"Annotator 2 total: {len(ids_2)}")
print(f"Common questions:  {len(common_ids)}")
print(f"Only annotator 1: {len(only_1)}")
print(f"Only annotator 2: {len(only_2)}")

if not common_ids:
    raise ValueError(
        "No common question IDs found between annotators."
    )


# --------------------------------------------------
# Build comparison dataframe
# --------------------------------------------------

rows = []

for question_id in common_ids:
    a1 = annotations_1[question_id]
    a2 = annotations_2[question_id]

    correctness_1 = get_correctness(a1)
    correctness_2 = get_correctness(a2)

    quality_1 = int(a1["answer_quality"])
    quality_2 = int(a2["answer_quality"])

    rows.append({
        "id": question_id,
        "correctness_annotator_1": correctness_1,
        "correctness_annotator_2": correctness_2,
        "quality_annotator_1": quality_1,
        "quality_annotator_2": quality_2,
        "correctness_agreement": (
            correctness_1 == correctness_2
        ),
        "quality_agreement": quality_1 == quality_2,
        "quality_difference": abs(
            quality_1 - quality_2
        ),
    })

df = pd.DataFrame(rows)


# --------------------------------------------------
# Correctness agreement
# --------------------------------------------------

correctness_1 = df["correctness_annotator_1"]
correctness_2 = df["correctness_annotator_2"]

exact_correctness = accuracy_score(
    correctness_1,
    correctness_2
)

correctness_kappa = cohen_kappa_score(
    correctness_1,
    correctness_2,
    labels=["Correct", "Incorrect", "Uncertain"]
)

correctness_matrix = confusion_matrix(
    correctness_1,
    correctness_2,
    labels=["Correct", "Incorrect", "Uncertain"]
)

print("\n========== CORRECTNESS AGREEMENT ==========")
print(f"Exact agreement: {exact_correctness:.4f}")
print(f"Cohen's Kappa:  {correctness_kappa:.4f}")

print("\nConfusion matrix:")
print(
    pd.DataFrame(
        correctness_matrix,
        index=["A1 Correct", "A1 Incorrect", "A1 Uncertain"],
        columns=["A2 Correct", "A2 Incorrect", "A2 Uncertain"]
    )
)


# --------------------------------------------------
# Quality agreement
# --------------------------------------------------

quality_1 = df["quality_annotator_1"]
quality_2 = df["quality_annotator_2"]

exact_quality = accuracy_score(
    quality_1,
    quality_2
)

weighted_kappa = cohen_kappa_score(
    quality_1,
    quality_2,
    weights="quadratic"
)

mean_absolute_difference = (
    df["quality_difference"].mean()
)

print("\n========== QUALITY AGREEMENT ==========")
print(f"Exact quality agreement: {exact_quality:.4f}")
print(f"Quadratic weighted Kappa: {weighted_kappa:.4f}")
print(
    "Mean absolute quality difference: "
    f"{mean_absolute_difference:.4f}"
)

print("\nQuality rating distribution:")
print(
    pd.DataFrame({
        "Annotator 1": quality_1.value_counts().sort_index(),
        "Annotator 2": quality_2.value_counts().sort_index(),
    }).fillna(0).astype(int)
)


# --------------------------------------------------
# Save comparison and disagreements
# --------------------------------------------------

comparison_path = OUTPUT_DIR / "annotator_comparison.csv"
df.to_csv(comparison_path, index=False)

disagreements = df[
    (~df["correctness_agreement"])
    | (~df["quality_agreement"])
].copy()

disagreement_path = (
    OUTPUT_DIR / "annotation_disagreements.csv"
)

disagreements.to_csv(
    disagreement_path,
    index=False
)


# --------------------------------------------------
# Save summary metrics
# --------------------------------------------------

summary = {
    "annotator_1_count": len(ids_1),
    "annotator_2_count": len(ids_2),
    "common_questions": len(common_ids),
    "correctness_exact_agreement": float(
        exact_correctness
    ),
    "correctness_cohen_kappa": float(
        correctness_kappa
    ),
    "quality_exact_agreement": float(
        exact_quality
    ),
    "quality_quadratic_weighted_kappa": float(
        weighted_kappa
    ),
    "quality_mean_absolute_difference": float(
        mean_absolute_difference
    ),
    "correctness_disagreement_count": int(
        (~df["correctness_agreement"]).sum()
    ),
    "quality_disagreement_count": int(
        (~df["quality_agreement"]).sum()
    ),
}

summary_path = OUTPUT_DIR / "agreement_summary.json"

with summary_path.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2)


print("\n========== OUTPUT FILES ==========")
print(f"Comparison:    {comparison_path}")
print(f"Disagreements: {disagreement_path}")
print(f"Summary:       {summary_path}")

print("\nAgreement analysis completed.")
