
import json
import csv
from pathlib import Path
from datetime import datetime


ROOT = Path(r"S:\LLM_Research")

SOURCE = (
    ROOT / "results" / "benchmark_scores"
    / "gsm8k_final_adjudication_20261218.json"
)

JSON_OUTPUT = (
    ROOT / "results" / "benchmark_scores"
    / "gsm8k_corrected_answer_key_20261218.json"
)

CSV_OUTPUT = (
    ROOT / "results" / "benchmark_scores"
    / "gsm8k_corrected_answer_key_20261218.csv"
)


# Independently verified corrections to the original GSM8K answer key.
CORRECTIONS = {
    76: {
        "dataset_index": 962,
        "original_answer": "1000",
        "corrected_answer": "600",
        "reason": (
            "The question asks for travel cost only. "
            "400 + (50% of 400) = 600. "
            "The original solution incorrectly reports total expenditure."
        )
    },
    87: {
        "dataset_index": 823,
        "original_answer": "14",
        "corrected_answer": "18",
        "reason": (
            "Sasha scores 14 in the first game and 4 in the second. "
            "Her total is 14 + 4 = 18. "
            "The original solution incorrectly adds Julie's first-game score."
        )
    }
}


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Source file not found: {SOURCE}"
        )

    with SOURCE.open("r", encoding="utf-8") as file:
        report = json.load(file)

    csv_rows = []
    corrected_models = []

    for model in report["models"]:

        model_name = model["name"]
        results = model["results"]

        for row in results:

            sample = int(row["sample_number"])

            if sample in CORRECTIONS:

                correction = CORRECTIONS[sample]

                if int(row["dataset_index"]) != correction["dataset_index"]:
                    raise ValueError(
                        f"Dataset index mismatch for {model_name}, "
                        f"sample {sample}"
                    )

                if str(row["reference_answer"]) != correction["original_answer"]:
                    raise ValueError(
                        f"Unexpected original reference for {model_name}, "
                        f"sample {sample}: {row['reference_answer']}"
                    )

                row["original_reference_answer"] = (
                    row["reference_answer"]
                )

                row["reference_answer"] = (
                    correction["corrected_answer"]
                )

                row["answer_key_correction"] = {
                    "applied": True,
                    "reason": correction["reason"]
                }

                row["final_correct"] = (
                    str(row["final_answer"]).strip()
                    == correction["corrected_answer"]
                )

            else:
                row["answer_key_correction"] = {
                    "applied": False
                }

            completed = (
                row["final_generation_status"] == "completed"
            )

            row["counted_correct_completed"] = (
                row["final_correct"] and completed
            )

            csv_rows.append({
                "model": model_name,
                "sample_number": sample,
                "dataset_index": row["dataset_index"],
                "original_reference_answer": row.get(
                    "original_reference_answer",
                    row["reference_answer"]
                ),
                "corrected_reference_answer": row["reference_answer"],
                "final_answer": row["final_answer"],
                "final_correct": row["final_correct"],
                "generation_status": row["final_generation_status"],
                "counted_correct_completed": (
                    row["counted_correct_completed"]
                ),
                "answer_key_corrected": (
                    row["answer_key_correction"]["applied"]
                )
            })

        total = len(results)

        completed = sum(
            row["final_generation_status"] == "completed"
            for row in results
        )

        incomplete = sum(
            row["final_generation_status"] == "incomplete"
            for row in results
        )

        unknown = sum(
            row["final_generation_status"] == "unknown"
            for row in results
        )

        correct_completed = sum(
            row["counted_correct_completed"]
            for row in results
        )

        model["correct_completed_answers"] = correct_completed
        model["completed_generations"] = completed
        model["incomplete_generations"] = incomplete
        model["unknown_generations"] = unknown

        model["strict_accuracy_percent"] = (
            round(correct_completed / total * 100, 2)
            if total else None
        )

        model["accuracy_among_completed_percent"] = (
            round(correct_completed / completed * 100, 2)
            if completed else None
        )

        corrected_models.append(model)

    output_report = {
        "experiment": report["experiment"],
        "report_name": "GSM8K corrected answer-key evaluation",
        "created_at": datetime.now().isoformat(),
        "source_file": str(SOURCE),
        "answer_key_corrections": CORRECTIONS,
        "methodology_note": (
            "Two original GSM8K reference answers were corrected "
            "after inspecting the original questions and solutions. "
            "Original references are retained in each affected record. "
            "All model predictions and generation statuses are preserved. "
            "Strict accuracy counts only correct completed generations. "
            "Llama's manual adjudications are retained."
        ),
        "models": corrected_models
    }

    JSON_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with JSON_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(
            output_report,
            file,
            indent=2,
            ensure_ascii=False
        )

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

    print("\nCORRECTED GSM8K RESULTS")
    print("=" * 55)

    for model in corrected_models:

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
            f"Strict accuracy: "
            f"{model['strict_accuracy_percent']}%"
        )

        print(
            f"Accuracy among completed: "
            f"{model['accuracy_among_completed_percent']}%"
        )

    print("\nCORRECTED ANSWER KEY")
    print("=" * 55)

    for sample, correction in CORRECTIONS.items():
        print(
            f"Sample {sample}: "
            f"{correction['original_answer']} -> "
            f"{correction['corrected_answer']}"
        )

    print("\nFILES CREATED")
    print(JSON_OUTPUT)
    print(CSV_OUTPUT)

    print("\nOriginal adjudication file remains unchanged.")


if __name__ == "__main__":
    main()
