
"""
Experiment 2: Repeatability of the local LLM-as-a-Judge
Model: Qwen3 8B via Ollama

Runs the same 300 candidate answers twice more using the exact
baseline prompt and settings.

Run 2 and Run 3 are saved separately.
The baseline file is never modified.
Human consensus labels are never read.
"""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"

OUTPUT_FILES = {
    2: ROOT / "data" / "processed" / "repeatability_run_2.jsonl",
    3: ROOT / "data" / "processed" / "repeatability_run_3.jsonl",
}

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
PROMPT_VERSION = "baseline_v1"

# Exact same system prompt as run_llm_judge.py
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

Return only a JSON object with exactly these keys:
{"correctness": 1 or 0 or null,
 "answer_status": "correct" or "incorrect" or "uncertain",
 "answer_quality": integer from 1 to 5,
 "rationale": short explanation}

Do not output markdown or additional keys.
""".strip()


def ask_ollama(record):
    # Exact same user prompt format as the baseline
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

    # Remove code fences if the model unexpectedly adds them
    if content.startswith("```"):
        content = content.strip("`")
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
            raise ValueError(
                f"Unexpected correctness value: {value}"
            )

    if correctness not in (0, 1, None):
        raise ValueError(
            f"Invalid correctness value: {correctness}"
        )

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
        "rationale": str(
            prediction.get("rationale", "")
        ).strip(),
    }


def load_completed_ids(output_file):
    completed = set()

    if output_file.exists():
        with output_file.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    completed.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue

    return completed


def run_experiment(run_number, records):
    output_file = OUTPUT_FILES[run_number]
    output_file.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed_ids(output_file)

    remaining = [
        record
        for record in records
        if record["id"] not in completed
    ]

    print("\n" + "=" * 60)
    print(f"REPEATABILITY RUN {run_number}")
    print("=" * 60)
    print(f"Model: {MODEL}")
    print(f"Total candidate answers: {len(records)}")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")
    print(f"Output: {output_file}")

    if not remaining:
        print(f"Run {run_number} is already complete.")
        return

    with output_file.open("a", encoding="utf-8") as out:
        for index, record in enumerate(remaining, start=1):
            qid = record["id"]

            try:
                prediction = ask_ollama(record)

                row = {
                    "id": qid,
                    **prediction,
                    "judge_model": MODEL,
                    "prompt_version": PROMPT_VERSION,
                    "repeatability_run": run_number,
                }

                out.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )
                out.flush()

                print(
                    f"[{index}/{len(remaining)}] {qid} "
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
                print(f"\n[ERROR] {qid}: {exc}")
                print("Stopping this run.")
                print("Re-run the script to resume.")
                return

            except Exception as exc:
                print(f"\n[ERROR] Unexpected error for {qid}: {exc}")
                print("Stopping this run.")
                print("Re-run the script to resume.")
                return

            time.sleep(0.2)

    print(f"\nRun {run_number} completed.")


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    print(f"Loaded {len(records)} candidate answers.")
    print("Baseline file will NOT be modified.")

    # Run 2 and Run 3 are saved independently
    for run_number in (2, 3):
        run_experiment(run_number, records)

    print("\nRepeatability experiment finished.")
    print("Check the two output files in data/processed/.")


if __name__ == "__main__":
    main()
