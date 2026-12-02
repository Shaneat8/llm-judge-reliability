import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "data" / "analysis"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

def load_json(filename):
    with open(ANALYSIS / filename, "r", encoding="utf-8") as f:
        return json.load(f)

def save_fig(filename):
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: figures/{filename}")


# --------------------------------------------------
# Figure 1: Baseline confusion matrix
# --------------------------------------------------
cm = pd.read_csv(ANALYSIS / "llm_judge_confusion_matrix.csv", index_col=0)

plt.figure(figsize=(7, 5.5))
plt.imshow(cm.values, cmap="Blues")
plt.colorbar(label="Number of examples")

plt.xticks(range(len(cm.columns)), cm.columns, rotation=15)
plt.yticks(range(len(cm.index)), cm.index)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        value = cm.iloc[i, j]
        text_color = "white" if value > cm.values.max() * 0.5 else "black"
        plt.text(j, i, str(value), ha="center", va="center",
                 color=text_color, fontsize=12)

plt.xlabel("LLM judge prediction")
plt.ylabel("Human consensus")
plt.title("Baseline Judge Confusion Matrix (n=300)")
save_fig("baseline_confusion_matrix.png")


# --------------------------------------------------
# Figure 2: Prompt sensitivity
# --------------------------------------------------
prompt = load_json("prompt_sensitivity_summary.json")
accuracy = prompt["accuracy_vs_human_consensus"]

labels = ["P1 Baseline", "P2 Rubric", "P3 Concise"]
values = [
    accuracy["P1_baseline"] * 100,
    accuracy["P2_rubric"] * 100,
    accuracy["P3_concise"] * 100,
]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, values)
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Under Different Prompt Formulations")
plt.ylim(0, 100)

for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 1,
             f"{value:.2f}%",
             ha="center", va="bottom")

plt.figtext(
    0.5, -0.02,
    "P1/P2/P3 evaluated on the same 300-example set; "
    "accuracy uses evaluable human-consensus labels.",
    ha="center", fontsize=8
)
save_fig("prompt_sensitivity_accuracy.png")


# --------------------------------------------------
# Figure 3: Prompt-induced changes
# --------------------------------------------------
pairs = prompt["pairwise_comparisons"]
pair_labels = ["P1 vs P2", "P1 vs P3", "P2 vs P3"]

correctness_rates = [
    pairs["P1_vs_P2"]["correctness_changed_rate"] * 100,
    pairs["P1_vs_P3"]["correctness_changed_rate"] * 100,
    pairs["P2_vs_P3"]["correctness_changed_rate"] * 100,
]
quality_rates = [
    pairs["P1_vs_P2"]["quality_changed_rate"] * 100,
    pairs["P1_vs_P3"]["quality_changed_rate"] * 100,
    pairs["P2_vs_P3"]["quality_changed_rate"] * 100,
]

x = range(len(pair_labels))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar([i - width / 2 for i in x], correctness_rates,
        width, label="Correctness changed")
plt.bar([i + width / 2 for i in x], quality_rates,
        width, label="Quality changed")

plt.xticks(list(x), pair_labels)
plt.ylabel("Examples changed (%)")
plt.title("Judge Output Changes Across Prompt Pairs (n=300)")
plt.legend()
save_fig("prompt_sensitivity_changes.png")


# --------------------------------------------------
# Figure 4: Verbosity/presentation experiment
# --------------------------------------------------
verbosity = load_json("verbosity_bias_summary.json")

labels = ["Concise", "Verbose"]
quality = [
    verbosity["mean_quality_concise"],
    verbosity["mean_quality_verbose"],
]
accuracy = [
    verbosity["concise_correctness_accuracy_vs_consensus"] * 100,
    verbosity["verbose_correctness_accuracy_vs_consensus"] * 100,
]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

axes[0].bar(labels, quality)
axes[0].set_title("Mean Quality Score")
axes[0].set_ylabel("Mean score")
axes[0].set_ylim(0, 5)

for i, value in enumerate(quality):
    axes[0].text(i, value + 0.05, f"{value:.2f}",
                 ha="center")

axes[1].bar(labels, accuracy)
axes[1].set_title("Correctness Accuracy")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_ylim(0, 100)

for i, value in enumerate(accuracy):
    axes[1].text(i, value + 1, f"{value:.2f}%",
                 ha="center")

fig.suptitle(
    f"Verbosity Presentation Experiment (n=300; "
    f"average length increase: "
    f"{verbosity['mean_word_count_increase']:.2f} words)"
)
save_fig("verbosity_experiment.png")


# --------------------------------------------------
# Figure 5: Confidence score distribution
# --------------------------------------------------
confidence = load_json("confidence_summary.json")
distribution = confidence["confidence_distribution"]

scores = [1, 2, 3, 4, 5]
counts = [distribution[str(score)] for score in scores]

plt.figure(figsize=(7, 5))
bars = plt.bar(scores, counts)
plt.xticks(scores)
plt.xlabel("Self-reported confidence score")
plt.ylabel("Number of predictions")
plt.title(
    f"Judge Confidence Distribution "
    f"(n={confidence['evaluable_examples']} evaluable)"
)
plt.ylim(0, max(counts) * 1.15)

for bar, count in zip(bars, counts):
    if count > 0:
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2,
                 str(count), ha="center")

save_fig("confidence_distribution.png")

print("\nAll figures generated.")
