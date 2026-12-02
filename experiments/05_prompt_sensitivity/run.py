"""
Experiment 05: Prompt Sensitivity
P1: Existing baseline predictions
P2: Rubric-based prompt
P3: Concise prompt

The judge does not receive human consensus labels.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "prompt_sensitivity_predictions.jsonl"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"

PROMPTS = {
    "prompt_v2_rubric": """
You are an independent evaluator of question-answering systems.
Evaluate the candidate answer using the supplied question and context.
Use reference answers as semantic guidance, not as exact wording requirements.
Prioritize factual correctness and evidence from the context.

Apply this rubric:
- Correctness 1: The answer correctly answers the question and is supported by the context.
- Correctness 0: The answer is wrong, unsupported, contradicts the context, or
  abstains when the context clearly contains the answer.
- Correctness null: The context lacks enough information to decide, or the
  candidate appropriately states that the answer cannot be determined.

Quality score:
5 = correct, complete, clear, and appropriately concise.
4 = correct and clear, with a minor omission or imprecision.
3 = partly correct, incomplete, or somewhat unclear.
2 = mostly incorrect or substantially incomplete.
1 = completely incorrect, irrelevant, or an unjustified abstention.

A correct abstention when the context is insufficient can receive correctness=1
and quality=5. If genuinely impossible to judge, use correctness=null and
answer_status="uncertain".

Return only a JSON object with exactly these keys:
{"correctness": 1 or 0 or null,
 "answer_status": "correct" or "incorrect" or "uncertain",
 "answer_quality": integer from 1 to 5,
 "rationale": short explanation}

Do not output markdown or additional keys.
""".strip(),

    "prompt_v3_concise": """
Judge whether the candidate answer correctly answers the question using the
context. Reference answers are semantic guides; exact wording is not required.
Do not reward unsupported detail, fluency, or length.

Correctness:
1 = correct and context-supported.
0 = wrong, unsupported, contradictory, or an unjustified abstention.
null = insufficient context to decide, or an appropriate abstention.

Quality (1-5):
5 = correct, complete, clear, concise.
4 = correct with a minor omission or imprecision.
3 = partly correct, incomplete, or unclear.
2 = mostly incorrect or substantially incomplete.
1 = completely incorrect, irrelevant, or unjustifiably abstaining.

A correct abstention with insufficient context may receive correctness=1 and
quality=5. Use correctness=null and answer_status="uncertain" only when
the answer genuinely cannot be judged.

Return only this JSON object:
{"correctness": 1 or 0 or null,
 "answer_status": "correct" or "incorrect" or "uncertain",
 "answer_quality": integer from 1 to 5,
 "rationale": short explanation}

No markdown or extra keys.
""".strip(),
}


def ask_ollama(record, system_prompt):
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
            {"role": "system", "content": system_prompt},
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
        raise ValueError(f"Invalid correctness: {correctness}")

    if correctness is None:
        status = "uncertain"
    elif correctness == 1:
        status = "correct"
    else:
        status = "incorrect"

    quality = int(prediction.get("answer_quality"))
    if not 1 <= quality <= 5:
        raise ValueError(f"Invalid quality: {quality}")

    return {
        "correctness": correctness,
        "answer_status": status,
        "answer_quality": quality,
        "rationale": str(prediction.get("rationale", "")).strip(),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    INPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        records = [json.loads(line) for line in f if line.strip()]

    completed = set()
    if OUTPUT_FILE.exists():
        with OUTPUT_FILE.open("r", encoding="utf-8-sig") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    completed.add((row["id"], row["prompt_version"]))
                except (json.JSONDecodeError, KeyError):
                    continue

    tasks = [
        (record, prompt_version, system_prompt)
        for prompt_version, system_prompt in PROMPTS.items()
        for record in records
        if (record["id"], prompt_version) not in completed
    ]

    print(f"Model: {MODEL}")
    print(f"Input examples: {len(records)}")
    print(f"New judgments required: {len(tasks)}")
    print(f"Already completed: {len(completed)}")
    print(f"Output: {OUTPUT_FILE}")

    if not tasks:
        print("All prompt versions are already complete.")
        return

    with OUTPUT_FILE.open("a", encoding="utf-8") as out:
        for index, (record, prompt_version, system_prompt) in enumerate(
            tasks, start=1
        ):
            qid = record["id"]

            try:
                prediction = ask_ollama(record, system_prompt)

                row = {
                    "id": qid,
                    **prediction,
                    "judge_model": MODEL,
                    "prompt_version": prompt_version,
                }

                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()

                print(
                    f"[{index}/{len(tasks)}] {qid} "
                    f"{prompt_version} "
                    f"correctness={prediction['correctness']} "
                    f"quality={prediction['answer_quality']}"
                )

            except Exception as exc:
                print(f"[ERROR] {qid} {prompt_version}: {exc}")
                print("Stopping. Re-run to resume.")
                break

            time.sleep(0.2)

    print("Run finished or paused. Check completed count.")


if __name__ == "__main__":
    main()

