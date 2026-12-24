
import json
import re
from pathlib import Path
from datetime import datetime

ROOT = Path(r"S:\LLM_Research")

SOURCE = (
    ROOT / "results" / "raw_outputs"
    / "gsm8k_100_evaluation_20261218_171425.json"
)

OUTPUT = (
    ROOT / "results" / "benchmark_scores"
    / "gsm8k_100_reanalyzed_v3_20261218.json"
)


def normalize_number(value):
    if value is None:
        return None

    value = str(value).strip().replace(",", "").replace("$", "")

    try:
        number = float(value)

        if not number.is_integer():
            return format(number, ".12g")

        return str(int(number))

    except (ValueError, OverflowError):
        return None


def extract_answer(text):
    if not text or not text.strip():
        return None, "empty_text", "manual_review"

    # Explicit benchmark answer markers.
    patterns = [
        (
            r"####\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
            "hash_marker",
        ),
        (
            r"\\boxed\s*\{\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
            "boxed_answer",
        ),
    ]

    for pattern, method in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)

        if matches:
            return normalize_number(matches[-1]), method, "automatic"

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines:
        return None, "empty_text", "manual_review"

    # Only inspect the final few lines for a labelled final answer.
    final_lines = lines[-5:]

    for line in reversed(final_lines):
        match = re.search(
            r"^(?:\*\*)?(?:final\s+answer|answer)"
            r"(?:\*\*)?\s*(?:is|:|=)?\s*"
            r"\$?([-+]?\d[\d,]*(?:\.\d+)?)"
            r"(?:\s|[.!]|$)",
            line,
            flags=re.IGNORECASE,
        )

        if match:
            return (
                normalize_number(match.group(1)),
                "final_answer_label",
                "automatic",
            )

    last_line = lines[-1]

    # Standalone final numeric line.
    match = re.fullmatch(
        r"(?:\*\*)?\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)"
        r"\s*(?:\*\*)?[.!]?",
        last_line,
    )

    if match:
        return (
            normalize_number(match.group(1)),
            "final_numeric_line",
            "automatic",
        )

    # Final quantity with a known unit.
    match = re.search(
        r"([-+]?\d[\d,]*(?:\.\d+)?)\s*"
        r"(?:dozens?|eggs?|balloons?|minutes?|hours?|"
        r"dollars?|pesos?|items?|rings?|widgets?|"
        r"gumballs?|miles?|years?|apples?|stamps?|"
        r"pencils?|pens?|yards?|points?|people?|"
        r"workers?|toys?|kilometers?|km|cards?|"
        r"percent|%)\s*[.!]?$",
        last_line,
        flags=re.IGNORECASE,
    )

    if match:
        return (
            normalize_number(match.group(1)),
            "final_quantity_line",
            "automatic",
        )

    # No reliable automatic answer found.
    return None, "not_extracted", "manual_review"


def get_response_text(result):
    output_text = result.get("output") or ""
    thinking_text = result.get("thinking") or ""

    if output_text.strip():
        return output_text, "output"

    if thinking_text.strip():
        return thinking_text, "thinking"

    return "", "neither"


def get_completion_status(result):
    done_reason = result.get("done_reason")

    if done_reason == "length":
        return "incomplete"

    if done_reason == "stop":
        return "completed"

    return "unknown"


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source file not found: {SOURCE}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with SOURCE.open("r", encoding="utf-8") as file:
        original = json.load(file)

    analysis = {
        "analysis_name": "GSM8K answer extraction re-analysis V3",
        "created_at": datetime.now().isoformat(),
        "source_file": str(SOURCE),
        "methodology": {
            "answer_extraction": (
                "Conservative extraction using benchmark markers, "
                "final answer labels, and final numeric lines."
            ),
            "completion": (
                "stop = completed; length = incomplete; "
                "other or missing values = unknown."
            ),
            "manual_review": (
                "Ambiguous and unextracted answers must be "
                "checked against the original model response."
            ),
            "original_data_modified": False,
        },
        "models": [],
    }

    for model in original["models"]:
        rows = []

        for result in model["results"]:
            text, source_field = get_response_text(result)

            predicted, method, review_status = extract_answer(text)

            reference = normalize_number(
                result.get("reference_answer")
            )

            completion = get_completion_status(result)

            # Only automatically extracted answers are scored here.
            correct = (
                predicted == reference
                if predicted is not None
                else None
            )

            rows.append({
                "sample_number": result.get("sample_number"),
                "dataset_index": result.get("dataset_index"),
                "reference_answer": reference,
                "predicted_answer": predicted,
                "automatic_correct": correct,
                "extraction_method": method,
                "source_field": source_field,
                "review_status": review_status,
                "done_reason": result.get("done_reason"),
                "generation_status": completion,
                "original_status": result.get("status"),
                "manual_adjudication": None,
            })

        total = len(rows)

        extracted_rows = [
            row for row in rows
            if row["predicted_answer"] is not None
        ]

        correct_count = sum(
            row["automatic_correct"] is True
            for row in rows
        )

        completed_count = sum(
            row["generation_status"] == "completed"
            for row in rows
        )

        incomplete_count = sum(
            row["generation_status"] == "incomplete"
            for row in rows
        )

        unknown_count = sum(
            row["generation_status"] == "unknown"
            for row in rows
        )

        analysis["models"].append({
            "name": model["name"],
            "tag": model.get("tag"),
            "total_questions": total,
            "extracted_answers": len(extracted_rows),
            "manual_review_required": total - len(extracted_rows),
            "automatically_correct": correct_count,
            "completed_generations": completed_count,
            "incomplete_generations": incomplete_count,
            "unknown_completion_status": unknown_count,
            "automatic_strict_accuracy_percent": round(
                correct_count / total * 100, 2
            ) if total else None,
            "accuracy_among_extracted_percent": round(
                correct_count / len(extracted_rows) * 100, 2
            ) if extracted_rows else None,
            "results": rows,
        })

    with OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(analysis, file, indent=2, ensure_ascii=False)

    print("\nGSM8K RE-ANALYSIS V3")
    print("=" * 55)

    for model in analysis["models"]:
        print(f"\nMODEL: {model['name']}")
        print(
            f"Extracted answers: "
            f"{model['extracted_answers']}/{model['total_questions']}"
        )
        print(
            f"Manual review required: "
            f"{model['manual_review_required']}"
        )
        print(
            f"Automatically correct: "
            f"{model['automatically_correct']}"
        )
        print(
            f"Completed: {model['completed_generations']}"
        )
        print(
            f"Incomplete: {model['incomplete_generations']}"
        )
        print(
            f"Unknown completion: "
            f"{model['unknown_completion_status']}"
        )
        print(
            f"Automatic strict accuracy: "
            f"{model['automatic_strict_accuracy_percent']}%"
        )

    print(f"\nSaved to:\n{OUTPUT}")
    print("Original experiment file was not modified.")


if __name__ == "__main__":
    main()
