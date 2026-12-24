
import argparse
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

import requests


ROOT = Path(r"S:\LLM_Research")
DATASET = ROOT / "datasets" / "GSM8K" / "gsm8k_test.jsonl"
OUTPUT_DIR = ROOT / "results" / "raw_outputs"

API_URL = "http://localhost:11434/api/chat"

SAMPLE_SIZE = 100
SAMPLE_SEED = 2026
INFERENCE_SEED = 42

MODELS = [
    {"name": "DeepSeek", "tag": "deepseek-research:latest", "think": False},
    {"name": "Qwen3", "tag": "qwen3-research:latest", "think": False},
    {"name": "Llama", "tag": "llama-research:latest", "think": None},
]

TEMPERATURE = 0.0
TOP_P = 1.0
NUM_CTX = 4096
NUM_PREDICT = 2048
TIMEOUT_SECONDS = 600


def extract_reference_answer(answer_text):
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer_text)
    if not match:
        raise ValueError("Could not extract reference answer from GSM8K record.")
    return normalize_number(match.group(1))


def normalize_number(value):
    value = str(value).strip().replace(",", "").replace("$", "")
    value = value.replace("%", "")
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
        return format(number, ".12g")
    except ValueError:
        return None


def extract_model_answer(output):
    # Preferred format: the model's final line is #### <number>.
    matches = re.findall(
        r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)",
        output,
        flags=re.IGNORECASE,
    )
    if matches:
        return normalize_number(matches[-1]), "hash_marker"

    # Fallback: explicitly labelled final answer.
    labelled = re.findall(
        r"(?:final answer|answer)\s*(?:is|:|=)?\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
        output,
        flags=re.IGNORECASE,
    )
    if labelled:
        return normalize_number(labelled[-1]), "labelled_answer"

    return None, "not_extracted"


def load_questions():
    records = []
    with DATASET.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            reference = extract_reference_answer(item["answer"])
            records.append({
                "dataset_index": line_number - 1,
                "question": item["question"],
                "reference_answer": reference,
            })

    if len(records) < SAMPLE_SIZE:
        raise ValueError(
            f"Dataset contains only {len(records)} records; "
            f"{SAMPLE_SIZE} are required."
        )

    rng = random.Random(SAMPLE_SEED)
    selected = rng.sample(records, SAMPLE_SIZE)

    for sample_number, item in enumerate(selected, start=1):
        item["sample_number"] = sample_number

    return selected


def make_initial_results(questions):
    return {
        "experiment_name": "GSM8K 100-question evaluation",
        "created_at": datetime.now().isoformat(),
        "experiment_status": "in_progress",
        "dataset": "GSM8K test",
        "dataset_path": str(DATASET),
        "dataset_total_questions": 1319,
        "sample_size": SAMPLE_SIZE,
        "sampling_method": "Uniform random sample without replacement",
        "sampling_seed": SAMPLE_SEED,
        "inference_seed": INFERENCE_SEED,
        "settings": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
            "timeout_seconds": TIMEOUT_SECONDS,
        },
        "models": [
            {
                "name": model["name"],
                "tag": model["tag"],
                "think": model["think"],
                "results": [],
            }
            for model in MODELS
        ],
        "questions": questions,
    }


def save_checkpoint(data, output_path):
    temporary_path = output_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    temporary_path.replace(output_path)


def run_one_question(model, question):
    prompt = (
        "Solve the following mathematical word problem carefully. "
        "Show your calculation briefly. On the final line, write ONLY "
        "your final numerical answer in this exact format: #### number. "
        "Do not put units or explanatory text after the number.\n\n"
        f"Problem: {question}"
    )

    payload = {
        "model": model["tag"],
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "seed": INFERENCE_SEED,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
    }

    if model["think"] is not None:
        payload["think"] = model["think"]

    start_time = time.time()
    response = requests.post(
        API_URL,
        json=payload,
        timeout=TIMEOUT_SECONDS,
    )
    total_seconds = time.time() - start_time
    response.raise_for_status()

    data = response.json()
    message = data.get("message", {})
    output = message.get("content", "") or ""
    thinking = message.get("thinking", "") or ""

    predicted_answer, extraction_method = extract_model_answer(output)

    done_reason = data.get("done_reason")
    completed = bool(output.strip()) and done_reason != "length"

    if not output.strip():
        status = "incomplete"
    elif done_reason == "length":
        status = "incomplete"
    elif predicted_answer is None:
        status = "answer_not_extracted"
    else:
        status = "completed"

    return {
        "status": status,
        "output": output,
        "thinking": thinking,
        "predicted_answer": predicted_answer,
        "extraction_method": extraction_method,
        "completed": completed,
        "done_reason": done_reason,
        "total_seconds": round(total_seconds, 4),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "prompt_eval_duration_ns": data.get("prompt_eval_duration"),
        "eval_count": data.get("eval_count"),
        "eval_duration_ns": data.get("eval_duration"),
        "tokens_per_second": (
            round(data["eval_count"] / (data["eval_duration"] / 1e9), 3)
            if data.get("eval_count") and data.get("eval_duration")
            else None
        ),
        "timestamp": datetime.now().isoformat(),
    }


def find_result(model_result, sample_number):
    for result in model_result["results"]:
        if result["sample_number"] == sample_number:
            return result
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the latest GSM8K evaluation checkpoint.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.resume:
        candidates = sorted(
            OUTPUT_DIR.glob("gsm8k_100_evaluation_*.json"),
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError("No GSM8K checkpoint found to resume.")

        output_path = candidates[-1]
        with output_path.open("r", encoding="utf-8") as file:
            results = json.load(file)

        if results["sample_size"] != SAMPLE_SIZE:
            raise ValueError("Checkpoint sample size does not match this script.")
        if results["sampling_seed"] != SAMPLE_SEED:
            raise ValueError("Checkpoint sampling seed does not match.")
        if [m["tag"] for m in results["models"]] != [
            m["tag"] for m in MODELS
        ]:
            raise ValueError("Checkpoint model list does not match this script.")

        print(f"Resuming checkpoint: {output_path}")
    else:
        questions = load_questions()
        results = make_initial_results(questions)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"gsm8k_100_evaluation_{timestamp}.json"
        save_checkpoint(results, output_path)
        print(f"New evaluation checkpoint: {output_path}")

    for model in MODELS:
        model_result = next(
            item for item in results["models"]
            if item["tag"] == model["tag"]
        )

        print(f"\n{'=' * 60}")
        print(f"MODEL: {model['name']} ({model['tag']})")
        print(f"{'=' * 60}")

        for question in results["questions"]:
            sample_number = question["sample_number"]
            existing = find_result(model_result, sample_number)

            if existing and existing.get("status") in (
                "completed",
                "answer_not_extracted",
            ):
                continue

            print(f"\n{model['name']} | Question {sample_number}/{SAMPLE_SIZE}")

            try:
                result = run_one_question(model, question)
                result["sample_number"] = sample_number
                result["dataset_index"] = question["dataset_index"]
                result["reference_answer"] = question["reference_answer"]

                if result["status"] == "completed":
                    result["correct"] = (
                        result["predicted_answer"] == question["reference_answer"]
                    )
                else:
                    result["correct"] = False

                print(
                    f"Status: {result['status']} | "
                    f"Predicted: {result['predicted_answer']} | "
                    f"Reference: {question['reference_answer']} | "
                    f"Correct: {result['correct']}"
                )

            except Exception as error:
                result = {
                    "sample_number": sample_number,
                    "dataset_index": question["dataset_index"],
                    "reference_answer": question["reference_answer"],
                    "status": "error",
                    "correct": False,
                    "error": str(error),
                    "timestamp": datetime.now().isoformat(),
                }
                print(f"ERROR: {error}")

            if existing:
                model_result["results"].remove(existing)

            model_result["results"].append(result)
            model_result["results"].sort(
                key=lambda item: item["sample_number"]
            )

            # Save after every question so progress is preserved.
            save_checkpoint(results, output_path)

    all_terminal = all(
        len(model["results"]) == SAMPLE_SIZE
        and all(
            result.get("status") in (
                "completed",
                "answer_not_extracted",
                "incomplete",
                "error",
            )
            for result in model["results"]
        )
        for model in results["models"]
    )

    results["experiment_status"] = (
        "completed" if all_terminal else "in_progress"
    )
    results["last_updated"] = datetime.now().isoformat()
    save_checkpoint(results, output_path)

    print("\n" + "=" * 60)
    print("GSM8K EVALUATION SUMMARY")
    print("=" * 60)

    for model_result in results["models"]:
        entries = model_result["results"]
        correct = sum(item.get("correct", False) for item in entries)
        completed = sum(
            item.get("status") == "completed" for item in entries
        )
        print(
            f"{model_result['name']}: "
            f"{correct}/{SAMPLE_SIZE} correct | "
            f"{completed}/{SAMPLE_SIZE} completed | "
            f"{len(entries)}/{SAMPLE_SIZE} records saved"
        )

    print(f"\nExperiment status: {results['experiment_status']}")
    print(f"Saved file: {output_path}")


if __name__ == "__main__":
    main()
