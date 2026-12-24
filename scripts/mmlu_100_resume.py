
import json
import re
import shutil
import urllib.request
import urllib.error

from pathlib import Path
from datetime import datetime


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(r"S:\LLM_Research")

OUTPUT_DIR = ROOT / "results" / "raw_outputs"

API_URL = "http://localhost:11434/api/chat"

SAMPLE_SIZE = 100

TEMPERATURE = 0.0
TOP_P = 1.0
INFERENCE_SEED = 42
NUM_PREDICT = 4096
NUM_CTX = 4096

REQUEST_TIMEOUT = 900

MODELS = [
    {
        "name": "deepseek-research:latest",
        "think": False
    },
    {
        "name": "qwen3-research:latest",
        "think": False
    },
    {
        "name": "llama-research:latest",
        "think": None
    }
]


# ==================================================
# 2. FIND AND LOAD EXISTING CHECKPOINT
# ==================================================

def load_checkpoint():

    files = sorted(
        OUTPUT_DIR.glob("mmlu_100_evaluation_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    if not files:
        raise FileNotFoundError(
            "No MMLU 100-question checkpoint found."
        )

    checkpoint_path = files[0]

    print("\nCheckpoint found:")
    print(checkpoint_path)

    with checkpoint_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if data.get("experiment_status") == "completed":
        raise RuntimeError(
            "This experiment is already marked completed."
        )

    questions = data.get("sampled_questions", [])

    if len(questions) != SAMPLE_SIZE:
        raise ValueError(
            f"Expected {SAMPLE_SIZE} saved questions, "
            f"found {len(questions)}."
        )

    expected_model_names = [
        model["name"] for model in MODELS
    ]

    saved_model_names = [
        item["summary"]["model"]
        for item in data.get("models", [])
    ]

    if saved_model_names != expected_model_names:
        raise ValueError(
            "Checkpoint model configuration does not match "
            "the resume script."
        )

    settings = data.get("settings", {})

    expected_settings = {
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "inference_seed": INFERENCE_SEED,
        "context_length": NUM_CTX,
        "maximum_output_tokens": NUM_PREDICT
    }

    for key, expected in expected_settings.items():

        if settings.get(key) != expected:
            raise ValueError(
                f"Setting mismatch for {key}: "
                f"checkpoint={settings.get(key)}, "
                f"script={expected}"
            )

    # Create a backup before changing anything.
    backup_path = checkpoint_path.with_name(
        checkpoint_path.stem
        + "_before_resume_backup.json"
    )

    if not backup_path.exists():

        shutil.copy2(
            checkpoint_path,
            backup_path
        )

        print("\nBackup created:")
        print(backup_path)

    return data, checkpoint_path, questions


# ==================================================
# 3. SAVE CHECKPOINT
# ==================================================

def save_checkpoint(data, checkpoint_path):

    temporary_path = checkpoint_path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_path.replace(checkpoint_path)


# ==================================================
# 4. ANSWER EXTRACTION
# ==================================================

def extract_answer(response):

    if not response or not response.strip():
        return None

    cleaned = response.strip()

    if re.fullmatch(
        r"[ABCD]",
        cleaned,
        flags=re.IGNORECASE
    ):
        return cleaned.upper()

    patterns = [

        r"(?im)^\s*(?:final\s+)?answer\s*[:：]\s*"
        r"[\(\[]?([ABCD])[\)\].]?\s*$",

        r"(?i)\b(?:the\s+)?answer\s+is\s+([ABCD])\b",

        r"(?i)\b(?:correct\s+)?option\s*[:：]?\s*"
        r"([ABCD])\b"
    ]

    for pattern in patterns:

        matches = re.findall(pattern, cleaned)

        if matches:
            return matches[-1].upper()

    lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]

    if lines:

        last_line = lines[-1].strip("*`_ ")

        match = re.fullmatch(
            r"(?:answer\s*[:：]\s*)?"
            r"[\(\[]?([ABCD])[\)\].]?",
            last_line,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(1).upper()

    return None


# ==================================================
# 5. PROMPT
# ==================================================

def build_prompt(item):

    labels = ["A", "B", "C", "D"]

    choices = "\n".join(
        f"{label}. {choice}"
        for label, choice in zip(
            labels,
            item["choices"]
        )
    )

    return (
        "Answer the following multiple-choice question.\n\n"
        f"Question: {item['question']}\n\n"
        f"{choices}\n\n"
        "Return exactly one uppercase letter: A, B, C, or D. "
        "Do not include an explanation, labels, punctuation, "
        "markdown, or any additional text."
    )


# ==================================================
# 6. TIMING
# ==================================================

def seconds(value):

    if value is None:
        return None

    return round(
        value / 1_000_000_000,
        4
    )


# ==================================================
# 7. QUERY MODEL
# ==================================================

def query_model(model, prompt, is_last_question):

    payload = {

        "model": model["name"],

        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],

        "stream": False,

        "keep_alive": (
            0 if is_last_question else "5m"
        ),

        "options": {

            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "seed": INFERENCE_SEED,
            "num_predict": NUM_PREDICT,
            "num_ctx": NUM_CTX
        }
    }

    if model["think"] is not None:
        payload["think"] = model["think"]

    request = urllib.request.Request(

        API_URL,

        data=json.dumps(payload).encode("utf-8"),

        headers={
            "Content-Type": "application/json"
        },

        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT
    ) as response:

        result = json.load(response)

    message = result.get("message", {})

    final_response = message.get(
        "content", ""
    ).strip()

    thinking = message.get("thinking", "")

    predicted = extract_answer(final_response)

    done_reason = result.get("done_reason")

    if not result.get("done"):
        status = "not_completed"

    elif done_reason == "length":
        status = "incomplete_token_limit"

    elif not final_response:
        status = "empty_final_response"

    elif predicted is None:
        status = "unparsed_answer"

    else:
        status = "completed"

    return {

        "response": final_response,

        "predicted_answer": predicted,

        "status": status,

        "thinking_characters": len(thinking),

        "done": result.get("done"),

        "done_reason": done_reason,

        "output_tokens": result.get("eval_count"),

        "prompt_tokens": result.get("prompt_eval_count"),

        "generation_seconds": seconds(
            result.get("eval_duration")
        ),

        "load_seconds": seconds(
            result.get("load_duration")
        ),

        "total_seconds": seconds(
            result.get("total_duration")
        )
    }


# ==================================================
# 8. MODEL SUMMARY
# ==================================================

def calculate_summary(results, model):

    total = SAMPLE_SIZE

    valid = [
        item for item in results
        if item.get("predicted_answer") is not None
    ]

    correct = sum(
        item.get("correct") is True
        for item in results
    )

    completed = sum(
        item.get("status") == "completed"
        for item in results
    )

    incomplete = sum(
        item.get("status") == "incomplete_token_limit"
        for item in results
    )

    errors = sum(
        item.get("status") == "error"
        for item in results
    )

    unparsed = sum(
        item.get("status") == "unparsed_answer"
        for item in results
    )

    empty = sum(
        item.get("status") == "empty_final_response"
        for item in results
    )

    generation_times = [
        item["generation_seconds"]
        for item in results
        if item.get("generation_seconds") is not None
    ]

    total_times = [
        item["total_seconds"]
        for item in results
        if item.get("total_seconds") is not None
    ]

    if model["think"] is True:
        thinking_mode = "enabled"

    elif model["think"] is False:
        thinking_mode = "disabled_requested"

    else:
        thinking_mode = "model_default"

    return {

        "model": model["name"],

        "thinking_mode_requested": thinking_mode,

        "questions": total,

        "attempted_questions": len(results),

        "completed_generations": completed,

        "completion_rate_percent": round(
            completed / total * 100, 2
        ),

        "valid_answers": len(valid),

        "correct": correct,

        "strict_accuracy_percent": round(
            correct / total * 100, 2
        ),

        "accuracy_on_parsed_answers_percent": (
            round(correct / len(valid) * 100, 2)
            if valid else None
        ),

        "incomplete_generations": incomplete,

        "unparsed_answers": unparsed,

        "empty_responses": empty,

        "errors": errors,

        "average_generation_seconds": (
            round(
                sum(generation_times) / len(generation_times),
                4
            )
            if generation_times else None
        ),

        "average_total_seconds": (
            round(
                sum(total_times) / len(total_times),
                4
            )
            if total_times else None
        )
    }


# ==================================================
# 9. RESUME EVALUATION
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data, checkpoint_path, questions = load_checkpoint()

    print("\n" + "=" * 65)
    print("MMLU EVALUATION - RESUME MODE")
    print("=" * 65)

    print("\nTotal questions:", len(questions))

    print("Checkpoint:", checkpoint_path)

    print("\nExisting progress:")

    for saved in data["models"]:

        print(
            saved["summary"]["model"],
            ":",
            len(saved["results"]),
            "records"
        )

    # Resume each model.
    for model_index, model in enumerate(MODELS):

        print("\n" + "=" * 65)
        print("MODEL:", model["name"])
        print("=" * 65)

        saved_results = data["models"][model_index]["results"]

        # Index existing records by question ID.
        results_by_id = {
            item["question_id"]: item
            for item in saved_results
        }

        for index, question in enumerate(
            questions,
            start=1
        ):

            question_id = question["question_id"]

            existing = results_by_id.get(question_id)

            # Skip only a successful, valid completed answer.
            if (
                existing is not None
                and existing.get("status") == "completed"
                and existing.get("predicted_answer") in ("A", "B", "C", "D")
            ):

                print(
                    f"\nQuestion {index}/100 already completed. "
                    "Skipping."
                )

                continue

            print(
                f"\nQuestion {index}/100"
                f" | Subject: {question['subject']}"
            )

            try:

                prompt = build_prompt(question)

                result = query_model(
                    model,
                    prompt,
                    is_last_question=(index == len(questions))
                )

                predicted = result["predicted_answer"]

                correct = (
                    predicted == question["correct_answer"]
                    if predicted is not None
                    else None
                )

                record = {

                    "question_id": question_id,

                    "question_number": index,

                    "subject": question["subject"],

                    "question": question["question"],

                    "choices": question["choices"],

                    "expected_answer": question["correct_answer"],

                    **result,

                    "correct": correct
                }

                print("Expected:", question["correct_answer"])

                print(
                    "Predicted:",
                    predicted if predicted else "UNPARSED"
                )

                print("Status:", result["status"])

                print("Correct:", correct)

                print(
                    "Generation time:",
                    result["generation_seconds"],
                    "seconds"
                )

            except urllib.error.HTTPError as error:

                details = error.read().decode(
                    "utf-8",
                    errors="replace"
                )

                error_message = (
                    f"HTTP {error.code}: {details}"
                )

                print("HTTP ERROR:", error_message)

                record = {

                    "question_id": question_id,

                    "question_number": index,

                    "subject": question["subject"],

                    "expected_answer": question["correct_answer"],

                    "status": "error",

                    "error": error_message,

                    "predicted_answer": None,

                    "correct": None
                }

            except Exception as error:

                print("ERROR:", str(error))

                record = {

                    "question_id": question_id,

                    "question_number": index,

                    "subject": question["subject"],

                    "expected_answer": question["correct_answer"],

                    "status": "error",

                    "error": str(error),

                    "predicted_answer": None,

                    "correct": None
                }

            # Replace an old failed record or add a new one.
            results_by_id[question_id] = record

            # Keep results in original sample order.
            current_results = [
                results_by_id[q["question_id"]]
                for q in questions
                if q["question_id"] in results_by_id
            ]

            data["models"][model_index] = {

                "summary": calculate_summary(
                    current_results,
                    model
                ),

                "results": current_results
            }

            data["experiment_status"] = "in_progress"

            # Save after every attempted question.
            save_checkpoint(
                data,
                checkpoint_path
            )

            print("Checkpoint saved.")

        # Refresh final model summary.
        current_results = [
            results_by_id[q["question_id"]]
            for q in questions
            if q["question_id"] in results_by_id
        ]

        data["models"][model_index] = {

            "summary": calculate_summary(
                current_results,
                model
            ),

            "results": current_results
        }

        save_checkpoint(
            data,
            checkpoint_path
        )

        print("\nMODEL SUMMARY")

        print(
            json.dumps(
                data["models"][model_index]["summary"],
                indent=2
            )
        )

    # Check if every model has a successful answer for every question.
    all_completed = all(

        len(item["results"]) == SAMPLE_SIZE

        and all(
            result.get("status") == "completed"
            and result.get("predicted_answer") in ("A", "B", "C", "D")
            for result in item["results"]
        )

        for item in data["models"]
    )

    if all_completed:

        data["experiment_status"] = "completed"

        data["completion_timestamp"] = datetime.now().isoformat()

    else:

        data["experiment_status"] = "in_progress"

    save_checkpoint(
        data,
        checkpoint_path
    )

    print("\n" + "=" * 65)

    print("RESUME SESSION FINISHED")

    print("Experiment status:", data["experiment_status"])

    print("\nFINAL PROGRESS")

    for item in data["models"]:

        summary = item["summary"]

        print("\nModel:", summary["model"])

        print(
            "Recorded:",
            summary["attempted_questions"],
            "/ 100"
        )

        print(
            "Correct:",
            summary["correct"]
        )

        print(
            "Completion rate:",
            summary["completion_rate_percent"],
            "%"
        )

        print(
            "Errors:",
            summary["errors"]
        )

    print("\nCheckpoint updated:")
    print(checkpoint_path)

    print("=" * 65)


# ==================================================
# 10. EXECUTE
# ==================================================

if __name__ == "__main__":
    main()
