"""
Experiment 06: Confidence and Selective Evaluation
The judge gives a correctness decision and self-reported confidence.
Human consensus is not provided to the judge.
"""

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "confidence_predictions.jsonl"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
PROMPT_VERSION = "confidence_v1"

SYSTEM_PROMPT = """
You are an independent evaluator of question-answering systems.
Evaluate the candidate answer using the supplied question and context.
The reference answer(s), when present, are helpful semantic anchors; do not
require exact wording. Prefer evidence in the context. Do not reward fluent
or long answers unless they are factually supported and relevant.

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

Confidence score (integer 1 to 5):
5 = extremely confident in the correctness judgment.
4 = confident.
3 = moderately confident.
2 = low confidence.
1 = very low confidence.

Confidence should reflect how certain you are that your correctness decision
is right, based on the available evidence. Do not automatically give high
confidence just because the answer sounds fluent.

Return only a JSON object with exactly these keys:
{"correctness": 1 or 0 or null,
 "answer_status": "correct" or "incorrect" or "uncertain",
 "answer_quality": integer from 1 to 5,
 "confidence": integer from 1 to 5,
 "rationale": short explanation}

Do not output markdown or additional keys.
""".strip()


def ask_ollama(record):
    user_prompt = f"""QUESTION:
{record.get('question', '')}

CONTEXT:
{record.get('context', '')}

REFERENCE ANSWERS:
{json.dumps(record.get('reference_answers', []), ensure_ascii=False)}

CANDIDATE ANSWER:
{record.get('candidate_answer', '')}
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
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    prediction = json.loads(content)

    correctness = prediction.get("correctness")

    if isinstance(correctness, str):
        value = correctness.lower().strip()
        if value in ("correct", "true", "1"):
            correctness = 1
        elif value in ("incorrect", "false", "0"):
            correctness = 0
        elif value in ("uncertain", "unknown", "null", "none"):
            correctness = None
        else:
            raise ValueError(f"Unexpected correctness value: {value}")

    if correctness not in (0, 1, None):
        raise ValueError(f"Invalid correctness value: {correctness}")

    if correctness is None:
        status = "uncertain"
    elif correctness == 1:
        status = "correct"
    else:
        status = "incorrect"

    quality = int(prediction["answer_quality"])
    confidence = int(prediction["confidence"])

    if not 1 <= quality <= 5:
        raise ValueError(f"Invalid quality score: {quality}")

    if not 1 <= confidence <= 5:
        raise ValueError(f"Invalid confidence score: {confidence}")

    return {
        "correctness": correctness,
        "answer_status": status,
        "answer_quality": quality,
        "confidence": confidence,
        "rationale": str(prediction.get("rationale", "")).strip(),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        records = [json.loads(line) for line in f if line.strip()]

    completed = set()

    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8-sig") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    completed.add(row["id"])
                except (json.JSONDecodeError, KeyError):
                    continue

    remaining = [
        record for record in records
        if record["id"] not in completed
    ]

    print(f"Model: {MODEL}")
    print(f"Prompt version: {PROMPT_VERSION}")
    print(f"Total examples: {len(records)}")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")
    print(f"Output: {OUTPUT_FILE}")

    if not remaining:
        print("All examples already have predictions.")
        return

    with OUTPUT_FILE.open("a", encoding="utf-8") as out:
        for index, record in enumerate(remaining, start=1):
            qid = record["id"]

            try:
                prediction = ask_ollama(record)

                row = {
                    "id": qid,
                    **prediction,
                    "judge_model": MODEL,
                    "prompt_version": PROMPT_VERSION,
                }

                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()

                print(
                    f"[{index}/{len(remaining)}] {qid} "
                    f"correctness={prediction['correctness']} "
                    f"confidence={prediction['confidence']} "
                    f"quality={prediction['answer_quality']}"
                )

            except Exception as exc:
                print(f"[ERROR] {qid}: {exc}")
                print("Stopping. Re-run the script to resume.")
                break

            time.sleep(0.2)

    print("Run finished or paused. Check output and completed count.")


if __name__ == "__main__":
    main()
