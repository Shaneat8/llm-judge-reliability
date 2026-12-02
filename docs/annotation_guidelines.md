# Annotation Guidelines

## 1. Purpose

The annotation task evaluates the correctness and quality of candidate answers generated for question-answering examples.

Two annotators independently evaluated the candidate answers. Their annotations were compared, and disagreements were adjudicated to produce the final consensus annotations.

## 2. Annotation Fields

Each annotation contains the following fields.

### Correctness

The `correctness` field represents whether the candidate answer was considered correct.

- `1`: The answer was considered correct.
- `0`: The answer was considered incorrect.

Correctness was evaluated in relation to the question, provided context, and reference answer information.

### Answer Status

The `answer_status` field describes the answer's outcome.

The observed labels include:

- `correct`
- `abstained_correctly`
- `abstained_incorrectly`

These labels distinguish correct answers from cases where the system abstained, including whether the abstention was appropriate.

### Answer Quality

The `answer_quality` field records the answer-quality rating on a scale from 1 to 5.

The score was assigned by the annotator as part of the answer evaluation.

### Rationale

The `rationale` field contains an explanation supporting the annotation when provided.

Rationales were used to clarify judgments, particularly when an answer was incorrect or required explanation.

## 3. Independent Annotation

Two annotators independently evaluated the candidate answers.

The annotations were stored separately in:

- `data/annotations/annotator_1.json`
- `data/annotations/annotator_2.json`

The annotations were compared to measure agreement before adjudication.

## 4. Disagreement Resolution

When annotators disagreed, the example was reviewed and adjudicated.

The final consensus annotations were stored in:

`data/annotations/consensus_annotations_all_300.json`

The consensus file includes the final correctness, answer status, and answer-quality labels.

Where applicable, it also records:

- `adjudicator`
- `adjudicated_answer`
- `disagreement_index`

The adjudicated answer provides the answer determined during disagreement resolution.

## 5. Use in Evaluation

The consensus annotations were used as the reference labels for evaluating the LLM judge.

Judge predictions were compared with consensus correctness and answer-quality labels.

Examples with an uncertain consensus label were excluded from binary accuracy calculations where required by the analysis.

## 6. Annotation Agreement

Inter-annotator agreement was measured before adjudication.

The agreement analysis included correctness and answer-quality ratings.

The agreement results are reported separately from the judge's performance because human annotators may also disagree when evaluating answers.
