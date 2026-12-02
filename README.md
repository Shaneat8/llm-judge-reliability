# Reliability and Bias Analysis of LLM-as-a-Judge for Question Answering Evaluation

## 1. Project Overview

Large Language Models (LLMs) are increasingly used to evaluate the outputs of question-answering systems. However, their evaluations may be inconsistent with human judgments or affected by biases in the evaluation process.

This project investigates the reliability of an LLM judge by comparing its evaluations with human judgments and studying its consistency and sensitivity to different evaluation conditions.

The study focuses on the following research questions:

- How closely does an LLM judge agree with human evaluations?
- Does the judge produce consistent results when the same examples are evaluated repeatedly?
- Is the judge affected by answer position, verbosity, prompt design, or confidence?

## 2. Dataset and Candidate Answers

The study uses 300 sampled examples from the SQuAD 2.0 validation dataset. The sample was selected using random seed 42.

Candidate answers were generated using the `deepset/roberta-base-squad2` question-answering model.

Each example contains a question, context, reference answer(s), and a candidate answer to be evaluated.

## 3. Human Evaluation

Two human annotators independently evaluated all 300 examples.

The evaluation rubric included:

- **Correctness:** Correct, Incorrect, or Uncertain.
- **Answer quality:** A score from 1 to 5.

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

Most candidate answers were very short, so the initial answer-length breakdown was descriptive and did not establish a causal verbosity bias. A controlled experiment is required to investigate that effect.

## 5. Experiments

The project evaluates the LLM judge through the following experiments.

| Experiment | Objective | Status | Result |
|---|---|---|---|
| 01. Baseline | Compare judge evaluations with human consensus | Completed | Accuracy: 73.00% |
| 02. Repeatability | Measure consistency across repeated runs | Completed | 100% agreement |
| 03. Position Bias | Test sensitivity to answer order | Planned | — |
| 04. Verbosity Bias | Test sensitivity to answer length and style | Planned | — |
| 05. Prompt Sensitivity | Test the effect of prompt variations | Planned | — |
| 06. Confidence | Investigate confidence and selective evaluation | Planned | — |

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

## 6. Overall Findings So Far

The completed experiments show that the local LLM judge is perfectly repeatable under the fixed configuration but has limited agreement with human consensus.

The baseline results suggest that accuracy alone does not fully describe judge reliability, particularly when the correctness labels are imbalanced. Agreement metrics and error analysis provide additional insight into the judge's behavior.

The remaining experiments will investigate whether the judge's evaluations are affected by answer order, verbosity, prompt variations, and confidence.

## 7. Reproducibility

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

## 8. Project Structure

- `data/`: Dataset, processed examples, annotations, and analysis data.
- `scripts/`: Data preparation and annotation utilities.
- `experiments/`: Individual experiments and their scripts.
- `results/`: Tables, figures, and experiment summaries.
- `configs/`: Experiment configurations.
- `docs/`: Annotation guidelines and experimental protocol.
- `tests/`: Project tests.

## 9. Research Scope

This project focuses on the reliability and bias of LLM-based evaluation for question answering. The completed results represent the baseline and repeatability stages. Results for the remaining experiments will be added after their execution and analysis.
