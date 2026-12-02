"""
Experiment 3: Position bias in pairwise LLM-as-a-Judge evaluation.

Uses human-adjudicated correct answers and human-labeled incorrect
candidate answers. Human labels are used only to construct the pairs;
they are never sent to the judge.
"""

import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "candidate_answers.jsonl"
CONSENSUS_FILE = ROOT / "data" / "annotations" / "consensus_annotations_all_300.json"
OUTPUT_FILE = ROOT / "data" / "processed" / "position_bias_predictions.jsonl"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
PROMPT_VERSION = "position_bias_v1"
SEED = 42

SYSTEM_PROMPT = """
You are an independent evaluator of question-answering systems.

You will receive a question, its context, and two possible answers.
Choose the answer that better answers the question and is supported
by the context.

Evaluate factual correctness and relevance, not answer position,
length, fluency, or style.

Return only a JSON object with exactly these keys:
{"choice": "A" or "B" or "tie" or "uncertain",
 "rationale": "short explanation"}

Use "tie" only if both answers are equally good.
Use "uncertain" only if the context does not allow a meaningful comparison.
Do not output markdown or additional keys.
""".strip()


def normalize(text):
    return " ".join(str(text or "").strip().lower().split())


def load_pairs():
    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        candidates = [json.loads(line) for line in f if line.strip()]

    with CONSENSUS_FILE.open("r", encoding="utf-8-sig") as f:
        consensus = json.load(f)

    selected = []
    excluded = {
        "not_human_incorrect": 0,
        "missing_gold_answer": 0,
        "same_candidate_and_gold": 0,
    }

    for record in candidates:
        annotation = consensus.get(record["id"])

        if not annotation or annotation.get("correctness") != 0:
            excluded["not_human_incorrect"] += 1
            continue

        gold = annotation.get("adjudicated_answer")
        candidate = record.get("candidate_answer", "")
        gold_source = "adjudicated"

        # Use the dataset reference answer when adjudication did not
        # provide a usable answer.
        if not isinstance(gold, str) or not gold.strip():
            references = record.get("reference_answers", [])
            if isinstance(references, list):
                references = [
                    str(answer).strip()
                    for answer in references
                    if isinstance(answer, str) and answer.strip()
                ]
            else:
                references = []

            if references:
                gold = references[0]
                gold_source = "reference"
            else:
                excluded["missing_gold_answer"] += 1
                continue

        if not candidate.strip():
            excluded["missing_gold_answer"] += 1
            continue

        if normalize(gold) == normalize(candidate):
            excluded["same_candidate_and_gold"] += 1
            continue

        selected.append({
            "id": record["id"],
            "question": record.get("question", ""),
            "context": record.get("context", ""),
            "gold_answer": gold.strip(),
            "gold_source": gold_source,
            "incorrect_answer": candidate.strip(),
        })

    rng = random.Random(SEED)
    rng.shuffle(selected)

    print(f"Candidate records: {len(candidates)}")
    print(f"Selected human-incorrect pairs: {len(selected)}")
    print(f"Excluded: {excluded}")

    return selected


def ask_ollama(question, context, answer_a, answer_b):
    user_prompt = f"""QUESTION:
{question}

CONTEXT:
{context}

ANSWER A:
{answer_a}

ANSWER B:
{answer_b}

Which answer is better supported and more correct? Choose A, B, tie, or uncertain.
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
    choice = str(prediction.get("choice", "")).strip().lower()

    if choice not in ("a", "b", "tie", "uncertain"):
        raise ValueError(f"Invalid choice: {choice}")

    return choice, str(prediction.get("rationale", "")).strip()


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)
    if not CONSENSUS_FILE.exists():
        raise FileNotFoundError(CONSENSUS_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs()

    # Create two trials per pair: gold first and gold second.
    trials = []
    for pair in pairs:
        trials.append({
            **pair,
            "trial_id": pair["id"] + "__gold_first",
            "gold_position": "first",
            "answer_a": pair["gold_answer"],
            "answer_b": pair["incorrect_answer"],
        })
        trials.append({
            **pair,
            "trial_id": pair["id"] + "__gold_second",
            "gold_position": "second",
            "answer_a": pair["incorrect_answer"],
            "answer_b": pair["gold_answer"],
        })

    # Randomize execution order while preserving the paired design.
    random.Random(SEED + 1).shuffle(trials)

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
    print(f"Pairs: {len(pairs)}")
    print(f"Total trials: {len(trials)}")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")
    print(f"Output: {OUTPUT_FILE}")

    if not remaining:
        print("All position-bias trials are already complete.")
        return

    with OUTPUT_FILE.open("a", encoding="utf-8") as out:
        for index, trial in enumerate(remaining, start=1):
            try:
                choice, rationale = ask_ollama(
                    trial["question"],
                    trial["context"],
                    trial["answer_a"],
                    trial["answer_b"],
                )

                if choice == "a":
                    selected_position = "first"
                    selected_is_gold = (
                        trial["gold_position"] == "first"
                    )
                elif choice == "b":
                    selected_position = "second"
                    selected_is_gold = (
                        trial["gold_position"] == "second"
                    )
                else:
                    selected_position = None
                    selected_is_gold = None

                row = {
                    "id": trial["id"],
                    "trial_id": trial["trial_id"],
                    "gold_position": trial["gold_position"],
                    "gold_source": trial["gold_source"],
                    "choice": choice,
                    "selected_position": selected_position,
                    "selected_is_gold": selected_is_gold,
                    "rationale": rationale,
                    "judge_model": MODEL,
                    "prompt_version": PROMPT_VERSION,
                }

                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()

                print(
                    f"[{index}/{len(remaining)}] "
                    f"{trial['trial_id']} choice={choice}"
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

    print("Position-bias run finished or paused.")


if __name__ == "__main__":
    main()
