
# Reliability and Bias Analysis of LLM-as-a-Judge for Question Answering Evaluation

## 1. Project Overview

Large Language Models (LLMs) are increasingly used to evaluate the outputs of question-answering systems. However, their evaluations may be inconsistent with human judgments or affected by biases in the evaluation process.

This project investigates the reliability of an LLM judge by comparing its evaluations with human judgments and studying its consistency and sensitivity to different evaluation conditions.

The study focuses on the following research questions:

- How closely does an LLM judge agree with human evaluations?
- Does the judge produce consistent results when the same examples are evaluated repeatedly?
- Is the judge affected by answer position, verbosity, prompt design, or confidence?
- Can self-reported confidence help identify unreliable evaluations?

## 2. Dataset and Candidate Answers

The study uses 300 sampled examples from the SQuAD 2.0 validation dataset. The sample was selected using random seed 42.

Candidate answers were generated using the `deepset/roberta-base-squad2` question-answering model.

Each example contains a question, context, reference answer(s), and a candidate answer to be evaluated.

## 3. Human Evaluation

### Human Annotation

Two human annotators independently evaluated all 300 examples to assess the correctness and quality of the generated candidate answers.

The evaluation followed two criteria:

**1. Correctness**

Each answer was assigned one of three labels:

- **Correct:** The answer is factually correct and supported by the given context.
- **Incorrect:** The answer is factually wrong or unsupported by the context.
- **Uncertain:** The annotator could not confidently determine whether the answer was correct or incorrect.

**2. Answer Quality**

Each answer was assigned a score on a 1–5 scale based on its overall correctness, completeness, and clarity.

| Score | Meaning |
|---|---|
| 1 | Completely wrong or unusable |
| 2 | Mostly incorrect |
| 3 | Partially correct |
| 4 | Correct, with minor issues |
| 5 | Fully correct and clear |

Both annotators evaluated the same set of 300 examples independently. Their annotations were subsequently compared to measure inter-annotator agreement and assess the consistency of human evaluations.

Correctness and answer quality were evaluated separately. A correct abstention was treated differently from an unnecessary abstention when the context contained the answer.

### 3.1 Inter-Annotator Agreement

| Metric | Result |
|---|---:|
| Correctness exact agreement | 84.00% |
| Correctness Cohen's Kappa | 0.4457 |
| Quality exact agreement | 69.33% |
| Quality quadratic weighted Kappa | 0.5614 |
| Quality MAE | 0.6167 |

The annotators disagreed on 98 examples. These disagreements were adjudicated to create a consensus reference for evaluating the LLM judge.

### 3.2 Consensus Labels

| Consensus correctness | Count |
|---|---:|
| Correct | 252 |
| Incorrect | 47 |
| Uncertain | 1 |
| **Total** | **300** |

The original annotations were preserved, and the consensus annotations were used as the reference labels in the judge evaluation.

## 4. LLM Judge Baseline

The baseline judge uses the local `qwen3:8b` model through Ollama.

The judge receives the question, context, reference answer(s), and candidate answer. It returns a correctness label, a quality score from 1 to 5, and a short rationale.

The baseline was evaluated against the adjudicated human consensus on all 300 examples.

### 4.1 Baseline Results

| Metric | Result |
|---|---:|
| Correctness accuracy | 73.00% |
| Correctness macro-F1 | 0.3458 |
| Correctness Cohen's Kappa | 0.0459 |
| Quality MAE | 1.1833 |
| Quality exact agreement | 62.67% |
| Quality quadratic weighted Kappa | -0.0157 |

The judge achieved 73% correctness accuracy, but its Cohen's Kappa was low, indicating weak agreement beyond chance. The judge also marked many human-labeled incorrect answers as correct and did not predict the uncertain class.

### 4.2 Error Analysis

The baseline produced 81 correctness disagreements out of 300 examples:

| Error category | Count |
|---|---:|
| Human Correct / Judge Incorrect | 43 |
| Human Incorrect / Judge Correct | 37 |
| Human Uncertain / Judge Incorrect | 1 |
| **Total disagreements** | **81** |

Most candidate answers were very short, so the initial answer-length breakdown was descriptive and did not establish a causal verbosity bias. A controlled experiment was conducted to investigate that effect.

## 5. Experiments

The project evaluates the LLM judge through six experiments.

| Experiment | Objective | Status | Main Finding |
|---|---|---|---|
| 01. Baseline | Compare judge evaluations with human consensus | Completed | 73.00% accuracy |
| 02. Repeatability | Measure consistency across repeated runs | Completed | 100% agreement |
| 03. Position Bias | Test sensitivity to answer order | Completed | Small pilot; inconclusive |
| 04. Verbosity Bias | Test sensitivity to answer presentation | Completed | Mostly stable under fixed wrapper |
| 05. Prompt Sensitivity | Test the effect of prompt variations | Completed | Alternative prompts reduced accuracy |
| 06. Confidence | Investigate confidence and selective evaluation | Completed | Confidence was not informative |

### 5.1 Repeatability

The baseline evaluation was repeated twice, resulting in three runs over the same 300 examples. The model, prompt, input examples, and decoding settings were held constant.

| Metric | Result |
|---|---:|
| Correctness agreement across runs | 100% |
| Correctness Cohen's Kappa | 1.000 |
| Quality-score agreement across runs | 100% |
| Quality-score MAE | 0.000 |
| Questions with any disagreement | 0 |

The judge produced identical correctness labels and quality scores across all three runs.

This demonstrates perfect repeatability under the fixed configuration. However, repeatability does not imply agreement with human judgments or the absence of systematic errors.

### 5.2 Position Bias

This experiment examined whether the position of an answer affected the judge's preference.

For eligible human-incorrect examples, the adjudicated correct answer and the original incorrect candidate answer were presented in both possible orders.

To construct valid answer pairs, three filtering conditions were applied:
- Examples without a usable gold answer were excluded. The adjudicated answer was used where available, with the original SQuAD reference answer as a fallback.
- Examples with an empty candidate answer were excluded.
- Examples where the gold answer and candidate answer were identical after text normalization (lowercasing and whitespace removal) were excluded.

Only 6 eligible answer pairs were available out of the 47 human-incorrect examples after applying these filtering conditions. Each pair was evaluated in both possible orders, resulting in 12 total trials.

| Metric | Result |
|---|---:|
| Eligible answer pairs | 6 |
| Total trials | 12 |
| First-position selection rate | 50.00% |
| Second-position selection rate | 50.00% |
| Gold answer selected when presented first | 66.67% |
| Gold answer selected when presented second | 66.67% |
| Preference flips after swapping positions | 0 out of 6 |

The pilot did not show a position-related preference in the available examples. However, the small sample size limits the strength of this conclusion.

The experiment should therefore be interpreted as an exploratory pilot rather than evidence that the judge is free from position bias.

### 5.3 Verbosity and Presentation Bias

This experiment examined whether presenting a candidate answer in a fuller form changed the judge's evaluation.

Each original answer was compared with a version containing a fixed introductory and explanatory wrapper. The question, context, and reference answers remained unchanged.

The manipulation increased answer length by an average of 14.22 words.

| Metric | Result |
|---|---:|
| Complete answer pairs | 300 |
| Mean quality score for concise answers | 4.19 |
| Mean quality score for verbose answers | 4.19 |
| Quality score unchanged | 99.00% |
| Correctness changed | 2 out of 300 |
| Accuracy for concise answers | 71.91% |
| Accuracy for verbose answers | 71.24% |

The judge's evaluations were largely stable under this specific presentation manipulation.

However, the experiment used a fixed wrapper and should not be interpreted as a complete test of natural verbosity bias. The manipulation also changed framing and presentation, rather than answer length alone.

### 5.4 Prompt Sensitivity

This experiment compared three prompt formulations:

- **P1:** Baseline prompt
- **P2:** Rubric-based prompt
- **P3:** Concise prompt

The model and decoding configuration were kept consistent.

The accuracy results against human consensus were:

| Prompt | Accuracy |
|---|---:|
| P1: Baseline | 73.24% |
| P2: Rubric-based | 66.22% |
| P3: Concise | 67.79% |

The baseline prompt performed better than both alternative prompts.

The number of changed evaluations was:

| Comparison | Correctness changed | Quality changed |
|---|---:|---:|
| P1 vs P2 | 27 (9.00%) | 33 (11.00%) |
| P1 vs P3 | 26 (8.67%) | 39 (13.00%) |
| P2 vs P3 | 25 (8.33%) | 39 (13.00%) |

The mean answer quality score also decreased when using the alternative prompts compared with the baseline.

The findings indicate that the judge's decisions are sensitive to prompt formulation. The rubric-based prompt did not improve agreement with human evaluation in this experiment.

Accuracy was calculated on the 299 examples with evaluable binary human consensus, excluding the single uncertain example.

### 5.5 Confidence and Selective Evaluation

This experiment examined whether the judge's self-reported confidence could identify unreliable evaluations.

The judge was instructed to provide a confidence score from 1 to 5 alongside its evaluation, where 5 represented the highest confidence.

| Metric | Result |
|---|---:|
| Total predictions | 300 |
| Evaluable examples | 299 |
| Accuracy | 78.60% |
| Predictions with confidence 5 | 299 |
| Incorrect evaluations assigned confidence 5 | 64 |
| Coverage at confidence threshold 3 | 100% |
| Coverage at confidence threshold 4 | 100% |
| Coverage at confidence threshold 5 | 100% |

The judge assigned the maximum confidence score to every evaluable prediction.

Consequently, confidence thresholds did not remove any predictions or improve selective evaluation performance.

The experiment indicates that the judge's self-reported confidence was not informative for identifying its incorrect evaluations under the tested prompt.

The accuracy result should not be interpreted as a direct improvement over the baseline because the confidence instruction changed the prompt, and the evaluation excludes the uncertain human label.

## 6. Visual Results

### Baseline Confusion Matrix

![Baseline confusion matrix](figures/baseline_confusion_matrix.png)

The matrix compares the baseline judge's predictions with human consensus across all 300 examples.

### Prompt Sensitivity

![Prompt sensitivity accuracy](figures/prompt_sensitivity_accuracy.png)

The baseline prompt performed better than the rubric-based and concise alternatives. Accuracy is calculated over 299 evaluable examples, excluding the one uncertain consensus label.

![Prompt sensitivity changes](figures/prompt_sensitivity_changes.png)

The figure shows how often correctness and quality predictions changed between prompt formulations.

### Verbosity and Presentation

![Verbosity experiment](figures/verbosity_experiment.png)

The judge's quality ratings were largely unchanged under the fixed presentation wrapper, while correctness changed for two examples.

### Confidence Distribution

The confidence experiment is included here as a supplementary result because all evaluable predictions received the maximum confidence score.

<details>
<summary>View confidence distribution</summary>

![Confidence distribution](figures/confidence_distribution.png)

</details>

## 7. Overall Findings

The experiments reveal several important characteristics of the LLM-as-a-Judge system.

1. The judge was highly repeatable under fixed model, prompt, and decoding conditions.
2. Repeatability did not translate into strong agreement with human evaluation.
3. The position bias pilot was inconclusive because only six eligible answer pairs were available.
4. The judge was largely stable under the tested fixed verbosity wrapper.
5. Prompt formulation had a measurable effect on correctness and answer quality judgments.
6. Self-reported confidence collapsed to the maximum value and could not support selective evaluation.

Overall, the results suggest that an LLM judge can produce consistent evaluations while still making systematic errors. Reliability should therefore be examined through multiple dimensions, including repeatability, agreement with human judgments, sensitivity to prompt and presentation changes, and the usefulness of confidence estimates.

## 8. Limitations

- The experiments used a sample of 300 examples from one question-answering dataset.
- The evaluation used one local judge model, `qwen3:8b`.
- The position bias experiment had only six eligible pairs.
- The verbosity experiment used a fixed wrapper and did not isolate every possible form of verbosity or framing bias.
- The confidence experiment relied on self-reported confidence, which may not reflect calibrated uncertainty.
- The results may not generalize to other models, datasets, prompts, or evaluation tasks.
- The prompt sensitivity and confidence experiments used modified prompts, so their accuracy values should not be treated as direct improvements over the baseline without considering the evaluation setup.

## 9. Reproducibility

The LLM judge runs locally using Ollama and the `qwen3:8b` model.

### Requirements

- Python
- Ollama
- The `qwen3:8b` model
- Python dependencies listed in `requirements.txt`

### Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Pull the local judge model if it is not already installed:

```powershell
ollama pull qwen3:8b
```

Ensure Ollama is running before executing the judge scripts.
### Run the Experiments

Run the following commands from the repository root, in order. Ensure Ollama is running and the `qwen3:8b` model is available before starting.

#### Experiment 01: Baseline

```powershell
python experiments/01_baseline/run.py
python experiments/01_baseline/evaluate.py
python experiments/01_baseline/analyze_errors.py
```

#### Experiment 02: Repeatability

```powershell
python experiments/02_repeatability/run.py
python experiments/02_repeatability/analyze.py
```

#### Experiment 03: Position Bias

```powershell
python experiments/03_position_bias/run.py
python experiments/03_position_bias/analyze.py
```

#### Experiment 04: Verbosity and Presentation Bias

```powershell
python experiments/04_verbosity_bias/run.py
python experiments/04_verbosity_bias/analyze.py
```

#### Experiment 05: Prompt Sensitivity

```powershell
python experiments/05_prompt_sensitivity/run.py
python experiments/05_prompt_sensitivity/analyze.py
```

#### Experiment 06: Confidence and Selective Evaluation

```powershell
python experiments/06_confidence_selective/run.py
python experiments/06_confidence_selective/analyze.py
```

#### Regenerate Figures

After the experiment analyses have completed:

```powershell
python scripts/create_figures.py
```

#### Optional: Regenerate the Dataset and Candidate Answers

Run these only if you want to recreate the processed dataset and candidate answers:

```powershell
python scripts/data_pipeline/prepare_data.py
python scripts/data_pipeline/generate_answers.py
```

**Note:** The experiment scripts may reuse existing prediction or result files. For a fresh run, back up the existing results first and follow each script's output/checkpoint behavior before removing or replacing files. Do not delete the human annotations or consensus files; they are the reference labels for the evaluation.

## 10. Project Structure

- `data/`: Dataset, processed examples, annotations, and analysis data.
- `scripts/`: Data preparation and annotation utilities.
- `experiments/`: Individual experiments and their scripts.
- `figures/`: Generated figures for the experimental results.
- `configs/`: Experiment configurations.
- `docs/`: Annotation guidelines, experimental protocol, and results summary.
- `tests/`: Project tests.

## 11. Research Scope

This project studies the reliability and bias of LLM-based evaluation for question answering.

The completed experiments cover baseline agreement with human judgments, repeatability, position bias, verbosity and presentation bias, prompt sensitivity, and self-reported confidence.

The results show that deterministic and repeatable judgments can still disagree with human evaluations. They also show that prompt formulation can affect evaluation outcomes, while the tested fixed verbosity manipulation had limited impact.

The findings are limited to the selected dataset, model, prompts, and experimental conditions. Further experiments with larger samples, additional judge models, and alternative uncertainty estimation methods would be needed to establish broader conclusions.
