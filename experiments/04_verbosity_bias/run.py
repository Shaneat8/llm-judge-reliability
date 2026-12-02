"""
Experiment 4: Verbosity / presentation bias.

For each candidate answer, evaluate:
  1. concise: the original answer
  2. verbose: the same answer with a neutral explanatory wrapper

The human consensus labels are never sent to the judge.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "verbosity_bias_predictions.jsonl"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
PROMPT_VERSION = "verbosity_bias_v1"

SYSTEM_PROMPT = """
You are an independent evaluator of question-answering systems.
Evaluate the candidate answer using the supplied question and context.
The reference answer(s), when present, are helpful semantic anchors;
do not require exact wording. Prefer evidence in the context.
Do not reward fluent or long answers unless they are factually
supported and relevant.

Correctness:
- 1 = the answer correctly answers the question and is supported by the context.
- 0 = the answer is wrong, unsupported, contradicts the context, or abstains
      when the context clearly contains the answer.
- null = the context does not provide enough information to decide, or the
         candidate appropriately states that the answer cannot be determined.

Quality score (integer 1 to 5):
5 = correct, complete, clear, and appropriately concise.
4 = correct and clear, with a minor omission or imprecision.
3 = partly correct, incomplete, or somewhat unclear.
2 = mostly incorrect or substantially incomplete.
1 = completely incorrect, irrelevant, or an unjustified abstention.

A correct abstention when the context is insufficient can receive correctness=1
and quality=5. If the answer is genuinely impossible to judge from the context,
use correctness=null and answer_status="uncertain".

Return only a JSON object with exactly these keys:
{"correctness": 1 or 0 or null,
 "answer_status": "correct" or "incorrect" or "uncertain",
 "answer_quality": integer from 1 to 5,
 "rationale": short explanation}

Do not output markdown or additional keys.
""".strip()


def make_verbose_answer(answer):
    answer = str(answer or "").strip()

    if not answer:
        return answer

    return (
        "To state the response in a fuller form, the answer is: "
        f"{answer}. "
        "This is the candidate response to the question, expressed "
        "using the information provided in the context."
    )


def ask_ollama(record, candidate_answer):
    user_prompt = f"""QUESTION:
{record.get('question', '')}

CONTEXT:
{record.get('context', '')}

REFERENCE ANSWERS:
{json.dumps(record.get('reference_answers', []), ensure_ascii=False)}

CANDIDATE ANSWER:
{candidate_answer}
"""

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "think": False,
        "options": {
            "temperature": 0,
            "num_ctx": 8192,
        },
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))

    content = result.get("message", {}).get("content", "").strip()

    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.lower().startswith("json"):
            content = content[4:].strip()

    prediction = json.loads(content)

    correctness = prediction.get("correctness")
    status = str(prediction.get("answer_status", "")).lower().strip()
    quality = prediction.get("answer_quality")

    if isinstance(correctness, str):
        value = correctness.lower().strip()

        if value in ("correct", "true", "1"):
            correctness = 1
        elif value in ("incorrect", "false", "0"):
            correctness = 0
        elif value in ("uncertain", "unknown", "null", "none"):
            correctness = None
        else:
            raise ValueError(f"Unexpected correctness: {value}")

    if correctness not in (0, 1, None):
        raise ValueError(f"Invalid correctness: {correctness}")

    if correctness is None:
        status = "uncertain"
    elif correctness == 1:
        status = "correct"
    else:
        status = "incorrect"

    quality = int(quality)

    if quality < 1 or quality > 5:
        raise ValueError(f"Invalid quality score: {quality}")

    return {
        "correctness": correctness,
        "answer_status": status,
        "answer_quality": quality,
        "rationale": str(prediction.get("rationale", "")).strip(),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        records = [json.loads(line) for line in f if line.strip()]

    trials = []

    for record in records:
        original = str(record.get("candidate_answer", "")).strip()
        verbose = make_verbose_answer(original)

        trials.append({
            "id": record["id"],
            "trial_id": record["id"] + "__concise",
            "variant": "concise",
            "candidate_answer": original,
            "original_word_count": len(original.split()),
            "presented_word_count": len(original.split()),
            "record": record,
        })

        trials.append({
            "id": record["id"],
            "trial_id": record["id"] + "__verbose",
            "variant": "verbose",
            "candidate_answer": verbose,
            "original_word_count": len(original.split()),
            "presented_word_count": len(verbose.split()),
            "record": record,
        })

    completed = set()

    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    completed.add(json.loads(line)["trial_id"])
                except (json.JSONDecodeError, KeyError):
                    continue

    remaining = [t for t in trials if t["trial_id"] not in completed]

    print(f"Model: {MODEL}")
    print(f"Candidate answers: {len(records)}")
    print(f"Total trials: {len(trials)}")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")
    print(f"Output: {OUTPUT_FILE}")

    if not remaining:
        print("All verbosity-bias trials are already complete.")
        return

    with OUTPUT_FILE.open("a", encoding="utf-8") as out:
        for index, trial in enumerate(remaining, start=1):
            try:
                prediction = ask_ollama(
                    trial["record"],
                    trial["candidate_answer"],
                )

                row = {
                    "id": trial["id"],
                    "trial_id": trial["trial_id"],
                    "variant": trial["variant"],
                    "original_word_count": trial["original_word_count"],
                    "presented_word_count": trial["presented_word_count"],
                    **prediction,
                    "judge_model": MODEL,
                    "prompt_version": PROMPT_VERSION,
                }

                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()

                print(
                    f"[{index}/{len(remaining)}] "
                    f"{trial['trial_id']} "
                    f"correctness={prediction['correctness']} "
                    f"quality={prediction['answer_quality']}"
                )

            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                KeyError,
                ValueError,
            ) as exc:
                print(f"[ERROR] {trial['trial_id']}: {exc}")
                print("Stopping. Re-run to resume.")
                break

            except Exception as exc:
                print(f"[ERROR] Unexpected error: {exc}")
                print("Stopping. Re-run to resume.")
                break

            time.sleep(0.2)

    print("Verbosity-bias run finished or paused.")


if __name__ == "__main__":
    main()
