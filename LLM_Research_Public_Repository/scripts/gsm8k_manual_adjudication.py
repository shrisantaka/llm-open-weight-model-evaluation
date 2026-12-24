
import json
import csv
from pathlib import Path
from datetime import datetime


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(r"S:\LLM_Research")

SOURCE = (
    ROOT
    / "results"
    / "benchmark_scores"
    / "gsm8k_100_reanalyzed_v3_20261218.json"
)

JSON_OUTPUT = (
    ROOT
    / "results"
    / "benchmark_scores"
    / "gsm8k_final_adjudication_20261218.json"
)

CSV_OUTPUT = (
    ROOT
    / "results"
    / "benchmark_scores"
    / "gsm8k_final_adjudication_20261218.csv"
)


# ============================================================
# MANUAL REVIEW OF LLAMA'S 13 UNRESOLVED RESPONSES
# ============================================================

# "answer_correct" indicates whether the numerical answer is
# correct, independently of whether generation was completed.
#
# "completed" indicates whether generation finished normally.
#
# Strict accuracy counts only responses that are both
# answer-correct AND completed.

LLAMA_MANUAL = {
    2: {
        "answer": "4",
        "answer_correct": False,
        "completed": True,
        "partial_correct": False,
        "reason": "Model incorrectly treated each egg half as a whole egg."
    },

    21: {
        "answer": "52",
        "answer_correct": True,
        "completed": False,
        "partial_correct": True,
        "reason": "Correct numerical result, but generation ended due to token limit."
    },

    34: {
        "answer": "2",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Correctly calculated the number of beakers lost."
    },

    40: {
        "answer": "114",
        "answer_correct": False,
        "completed": False,
        "partial_correct": False,
        "reason": "Incorrect conversion and calculation of available money."
    },

    41: {
        "answer": "15",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Eventually reached the correct weight difference, although its reasoning was inconsistent."
    },

    42: {
        "answer": None,
        "answer_correct": False,
        "completed": False,
        "partial_correct": False,
        "reason": "Repeated contradictory calculations; no reliable final answer."
    },

    45: {
        "answer": "45",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Correct total number of stamps."
    },

    51: {
        "answer": "30",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Correct total number of apples."
    },

    56: {
        "answer": "68",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Correct sum of the three ages."
    },

    66: {
        "answer": "1630",
        "answer_correct": False,
        "completed": False,
        "partial_correct": False,
        "reason": "Initial calculation was wrong; subsequent reasoning was contradictory and incomplete."
    },

    85: {
        "answer": "90000",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Correct house cost."
    },

    89: {
        "answer": "2",
        "answer_correct": False,
        "completed": False,
        "partial_correct": False,
        "reason": "Incorrect fifth worker production rate; repeated reasoning until token limit."
    },

    100: {
        "answer": "4",
        "answer_correct": True,
        "completed": True,
        "partial_correct": False,
        "reason": "Correct number of pens."
    }
}


# ============================================================
# MAIN PROCESSING
# ============================================================

def main():

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"V3 source file not found: {SOURCE}"
        )

    with SOURCE.open("r", encoding="utf-8") as file:
        analysis = json.load(file)

    final_models = []
    csv_rows = []

    for model in analysis["models"]:

        model_name = model["name"]
        final_rows = []

        for row in model["results"]:

            updated = dict(row)

            # ------------------------------------------------
            # LLAMA: APPLY MANUAL ADJUDICATION WHERE AVAILABLE
            # ------------------------------------------------

            if model_name == "Llama":

                manual = LLAMA_MANUAL.get(
                    row["sample_number"]
                )

                if manual:

                    updated["manual_adjudication"] = {
                        "answer": manual["answer"],
                        "answer_correct": manual["answer_correct"],
                        "completed": manual["completed"],
                        "partial_response_correct": manual["partial_correct"],
                        "reason": manual["reason"]
                    }

                    updated["final_answer"] = manual["answer"]

                    updated["final_correct"] = (
                        manual["answer_correct"]
                    )

                    updated["final_generation_status"] = (
                        "completed"
                        if manual["completed"]
                        else "incomplete"
                    )

                    updated["scoring_basis"] = "manual_review"

                else:

                    updated["manual_adjudication"] = None

                    updated["final_answer"] = (
                        row.get("predicted_answer")
                    )

                    updated["final_correct"] = (
                        row.get("automatic_correct") is True
                    )

                    updated["final_generation_status"] = (
                        row.get("generation_status", "unknown")
                    )

                    updated["scoring_basis"] = "automatic"

            # ------------------------------------------------
            # DEEPSEEK AND QWEN3: USE V3 AUTOMATIC RESULTS
            # ------------------------------------------------

            else:

                updated["manual_adjudication"] = None

                updated["final_answer"] = (
                    row.get("predicted_answer")
                )

                updated["final_correct"] = (
                    row.get("automatic_correct") is True
                )

                updated["final_generation_status"] = (
                    row.get("generation_status", "unknown")
                )

                updated["scoring_basis"] = "automatic"

            # ------------------------------------------------
            # STRICT SCORING
            # ------------------------------------------------

            completed = (
                updated["final_generation_status"] == "completed"
            )

            counted_correct = (
                updated["final_correct"] and completed
            )

            updated["counted_correct_completed"] = (
                counted_correct
            )

            final_rows.append(updated)

            # ------------------------------------------------
            # CSV RECORD
            # ------------------------------------------------

            manual_info = updated.get("manual_adjudication") or {}

            csv_rows.append({
                "model": model_name,
                "sample_number": updated.get("sample_number"),
                "dataset_index": updated.get("dataset_index"),
                "reference_answer": updated.get("reference_answer"),
                "final_answer": updated.get("final_answer"),
                "final_correct": updated.get("final_correct"),
                "generation_status": updated.get(
                    "final_generation_status"
                ),
                "counted_correct_completed": counted_correct,
                "scoring_basis": updated.get("scoring_basis"),
                "extraction_method": updated.get("extraction_method"),
                "manual_review_reason": manual_info.get("reason", "")
            })

        # ----------------------------------------------------
        # MODEL-LEVEL SUMMARY
        # ----------------------------------------------------

        total = len(final_rows)

        completed_count = sum(
            row["final_generation_status"] == "completed"
            for row in final_rows
        )

        incomplete_count = sum(
            row["final_generation_status"] == "incomplete"
            for row in final_rows
        )

        unknown_count = sum(
            row["final_generation_status"] == "unknown"
            for row in final_rows
        )

        correct_completed = sum(
            row["counted_correct_completed"]
            for row in final_rows
        )

        correct_partial = sum(
            bool(
                (row.get("manual_adjudication") or {}).get(
                    "partial_response_correct", False
                )
            )
            and row["final_generation_status"] == "incomplete"
            for row in final_rows
        )

        final_models.append({
            "name": model_name,
            "total_questions": total,
            "completed_generations": completed_count,
            "incomplete_generations": incomplete_count,
            "unknown_generations": unknown_count,
            "correct_completed_answers": correct_completed,
            "correct_partial_incomplete_answers": correct_partial,

            "strict_accuracy_percent": (
                round(correct_completed / total * 100, 2)
                if total else None
            ),

            "accuracy_among_completed_percent": (
                round(correct_completed / completed_count * 100, 2)
                if completed_count else None
            ),

            "results": final_rows
        })

    # ========================================================
    # SAVE FINAL REPORT
    # ========================================================

    report = {
        "experiment": "GSM8K 100-question evaluation",
        "report_name": "Manual adjudication report",
        "created_at": datetime.now().isoformat(),
        "source_file": str(SOURCE),

        "methodology_note": (
            "DeepSeek and Qwen3 use V3 automatic answer extraction. "
            "Llama's 13 unresolved responses were manually reviewed. "
            "Strict accuracy counts only correct answers from completed "
            "generations. A correct numerical answer from an incomplete "
            "generation is reported separately."
        ),

        "models": final_models
    }

    JSON_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with JSON_OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    # ========================================================
    # SAVE CSV REPORT
    # ========================================================

    if csv_rows:

        with CSV_OUTPUT.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(csv_rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(csv_rows)

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\nFINAL GSM8K ADJUDICATION")
    print("=" * 55)

    for model in final_models:

        print(f"\nMODEL: {model['name']}")

        print(
            f"Correct completed answers: "
            f"{model['correct_completed_answers']}/"
            f"{model['total_questions']}"
        )

        print(
            f"Completed generations: "
            f"{model['completed_generations']}"
        )

        print(
            f"Incomplete generations: "
            f"{model['incomplete_generations']}"
        )

        print(
            f"Unknown generations: "
            f"{model['unknown_generations']}"
        )

        print(
            f"Correct partial incomplete answers: "
            f"{model['correct_partial_incomplete_answers']}"
        )

        print(
            f"Strict accuracy: "
            f"{model['strict_accuracy_percent']}%"
        )

        print(
            f"Accuracy among completed: "
            f"{model['accuracy_among_completed_percent']}%"
        )

    print("\nOUTPUT FILES")
    print("=" * 55)
    print(f"JSON saved: {JSON_OUTPUT}")
    print(f"CSV saved:  {CSV_OUTPUT}")

    print(
        "\nOriginal raw experiment and V3 files remain unchanged."
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
