import gzip
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path("/mnt/s/LLM_Research")
DATASET = ROOT / "datasets/HumanEval/HumanEval.jsonl.gz"
OUTPUT = ROOT / "results/raw_outputs/humaneval_164_generation.json"
API_URL = "http://192.168.32.1:11434/api/chat"

MODELS = [
    "deepseek-research:latest",
    "qwen3-research:latest",
    "llama-research:latest",
]

TIMEOUT = 600
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def load_problems():
    with gzip.open(DATASET, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_code_response(raw):
    if not raw:
        return ""

    match = re.search(
        r"```(?:python)?\s*(.*?)```",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else raw.strip()


def generate(model, problem):
    prompt = (
        "Complete the Python function described below.\n"
        "Return only the function implementation.\n"
        "Do not repeat the function signature.\n"
        "Do not include markdown fences or explanations.\n\n"
        + problem["prompt"]
    )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 2048,
        },
    }

    if model.startswith(("deepseek", "qwen3")):
        payload["think"] = False

    started = time.perf_counter()
    response = requests.post(API_URL, json=payload, timeout=TIMEOUT)
    response.raise_for_status()

    elapsed = time.perf_counter() - started
    result = response.json()
    message = result.get("message", {})
    raw = message.get("content", "")

    return {
        "raw_response": raw,
        "completion": clean_code_response(raw),
        "thinking": message.get("thinking", ""),
        "elapsed_seconds": round(elapsed, 4),
        "prompt_tokens": result.get("prompt_eval_count"),
        "output_tokens": result.get("eval_count"),
        "generation_seconds": (
            round(result["eval_duration"] / 1e9, 4)
            if result.get("eval_duration") is not None else None
        ),
        "load_seconds": (
            round(result["load_duration"] / 1e9, 4)
            if result.get("load_duration") is not None else None
        ),
        "done_reason": result.get("done_reason"),
    }


def save_checkpoint(data):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp.replace(OUTPUT)


def main():
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    problems = load_problems()
    if len(problems) != 164:
        raise ValueError(f"Expected 164 problems; found {len(problems)}")

    if OUTPUT.exists():
        experiment = json.loads(OUTPUT.read_text(encoding="utf-8"))
        print("Resuming existing experiment.")
    else:
        experiment = {
            "benchmark": "HumanEval",
            "sample_size": 164,
            "sampling": "Complete official HumanEval dataset; no sampling",
            "temperature": 0.0,
            "top_p": 1.0,
            "inference_seed": 42,
            "num_ctx": 4096,
            "num_predict": 2048,
            "execution_performed": False,
            "models": {},
        }

    print("HUMANEVAL FULL GENERATION")
    print("=" * 60)
    print("Problems:", len(problems))
    print("Models:", len(MODELS))
    print("Existing output:", OUTPUT)

    for model in MODELS:
        experiment["models"].setdefault(model, {})
        records = experiment["models"][model]

        print(f"\nMODEL: {model}", flush=True)

        for index, problem in enumerate(problems, start=1):
            task_id = problem["task_id"]

            previous = records.get(task_id)
            if previous and previous.get("generation_status") == "completed":
                print(f"{index}/164 {task_id}: already saved; skipping", flush=True)
                continue

            record = {
                "task_id": task_id,
                "entry_point": problem["entry_point"],
                "prompt": problem["prompt"],
            }

            try:
                record.update(generate(model, problem))
                record["generation_status"] = "completed"
                status = "completed" if record.get("completion") else "empty completion"
            except Exception as exc:
                record["generation_status"] = "error"
                record["error"] = str(exc)
                status = f"ERROR: {exc}"

            records[task_id] = record
            save_checkpoint(experiment)

            print(f"{index}/164 {task_id}: {status}", flush=True)

        print(f"Finished: {model}", flush=True)

    experiment["generation_finished"] = True
    save_checkpoint(experiment)

    print("\nGENERATION FINISHED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
