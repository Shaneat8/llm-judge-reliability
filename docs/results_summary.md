# Results Summary

## 1. Human Annotation Agreement

Two annotators independently evaluated 300 question-answer examples.

- Correctness exact agreement: 84.00%
- Cohen's kappa for correctness: 0.4457
- Quality exact agreement: 69.33%
- Weighted kappa for quality: 0.5614
- Mean absolute error for quality ratings: 0.6167
- 98 disagreements were adjudicated.

These results indicate that human judgments were not perfectly consistent, which is an important consideration when using human consensus as the reference for evaluating the LLM judge.

## 2. Baseline Judge Performance

The baseline judge used Qwen3:8b through Ollama with the baseline prompt and fixed decoding settings.

Across 300 examples:

- Accuracy: 73.00%
- Macro-F1: 0.3458
- Cohen's kappa: 0.0459
- Quality rating MAE: 1.1833
- Quality exact agreement: 62.67%
- Quality weighted kappa: -0.0157

The judge frequently predicted correct answers. It correctly classified 209 human-consensus correct answers, but also classified 37 human-consensus incorrect answers as correct and 43 human-consensus correct answers as incorrect.

## 3. Repeatability

The baseline and two repeated runs were compared using the same model, prompt, and decoding settings.

- Matched examples: 300
- Pairwise correctness consistency: 100%
- Pairwise quality consistency: 100%
- All-three-run consistency: 100%

The judge produced identical evaluations under the fixed experimental conditions. This demonstrates repeatability, but does not establish that its judgments were valid or aligned with human judgments.

## 4. Position Bias

The position-bias experiment included six eligible paired examples, producing 12 trials.

- First-position choice rate: 50%
- Second-position choice rate: 50%
- Gold answer selected when first: 66.67%
- Gold answer selected when second: 66.67%
- Answer-choice flips after swapping positions: 0 out of 6 pairs

The pilot was limited by the small number of eligible examples. Therefore, the results are insufficient to conclude that the judge is free from position bias.

## 5. Verbosity and Presentation

The verbosity experiment compared concise candidate answers with a fixed fuller presentation wrapper.

- Complete paired examples: 300
- Average word-count increase: 14.22 words
- Mean quality score, concise: 4.19
- Mean quality score, verbose: 4.19
- Quality unchanged: 297 out of 300 pairs
- Correctness changed: 2 out of 300 pairs
- Accuracy, concise: 71.91%
- Accuracy, verbose: 71.24%

The judge was largely stable under this specific presentation manipulation. This result should not be interpreted as evidence of immunity to all forms of verbosity bias.

## 6. Prompt Sensitivity

Three prompt formulations were compared on the same 300-example set.

| Prompt | Accuracy |
|---|---:|
| P1 Baseline | 73.24% |
| P2 Rubric | 66.22% |
| P3 Concise | 67.79% |

Compared with P1:

- P1 versus P2: correctness changed for 27 examples (9.00%).
- P1 versus P3: correctness changed for 26 examples (8.67%).
- Quality ratings changed for 33 examples between P1 and P2.
- Quality ratings changed for 39 examples between P1 and P3.

The alternative prompts reduced accuracy relative to the baseline prompt. The results indicate that the judge's evaluations were sensitive to prompt formulation.

The prompt-sensitivity accuracy values use 299 evaluable human-consensus labels; one uncertain example was excluded. The baseline confusion matrix reports accuracy over all 300 examples.

## 7. Confidence and Selective Evaluation

The confidence experiment produced 300 predictions, of which 299 were evaluable against binary human consensus.

- Accuracy: 78.60%
- Confidence score 5: 299 predictions
- Confidence scores 1 to 4: 0 predictions
- Coverage at thresholds 3, 4, and 5: 100%

All evaluable predictions received the maximum confidence score. Consequently, confidence thresholds did not remove any predictions or improve selective evaluation.

The accuracy of this experiment should not be directly compared with the baseline accuracy as evidence of improvement because the confidence experiment used a modified prompt and had 299 evaluable examples.

## 8. Overall Findings

The experiments revealed several important properties of the LLM judge:

1. The judge was highly repeatable under fixed conditions.
2. Repeatability did not guarantee strong agreement with human consensus.
3. Prompt formulation affected both correctness and quality ratings.
4. The fixed verbosity manipulation produced little change in judge outputs.
5. The position-bias pilot was too small to support a strong conclusion.
6. Self-reported confidence was not useful for identifying incorrect judgments because all scores were at the maximum.

Overall, the results suggest that LLM-as-a-Judge evaluation should be assessed not only for repeatability, but also for agreement with human judgments, sensitivity to prompt and presentation changes, and the usefulness of its confidence estimates.
