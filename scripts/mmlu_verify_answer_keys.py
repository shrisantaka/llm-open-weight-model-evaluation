
import csv
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(r"S:\LLM_Research")
RAW_FILE = ROOT / "results" / "raw_outputs" / (
    "mmlu_100_evaluation_20261218_135533_331673.json"
)
DATASET_DIR = ROOT / "datasets" / "MMLU" / "data" / "test"

OUTPUT_DIR = ROOT / "results" / "benchmark_scores"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JSON_OUT = OUTPUT_DIR / "mmlu_answer_key_verification_20261219.json"
CSV_OUT = OUTPUT_DIR / "mmlu_answer_key_verification_20261219.csv"
TXT_OUT = OUTPUT_DIR / "mmlu_answer_key_verification_20261219.txt"


def normalize(value):
    """Normalize whitespace without changing the actual wording."""
    value = str(value or "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", value).strip()


def load_csv_rows(path):
    """Read CSV rows safely, including quoted fields containing commas."""
    rows = []

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)

        for row_number, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) != 6:
                continue

            rows.append({
                "csv_row": row_number,
                "question": normalize(row[0]),
                "choices": [normalize(x) for x in row[1:5]],
                "answer": normalize(row[5]).upper()
            })

    return rows


def main():
    print("=" * 72)
    print("MMLU ANSWER KEY VERIFICATION")
    print("=" * 72)

    if not RAW_FILE.exists():
        raise FileNotFoundError(RAW_FILE)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(DATASET_DIR)

    with RAW_FILE.open("r", encoding="utf-8") as f:
        experiment = json.load(f)

    sampled = experiment["sampled_questions"]
    models = experiment["models"]

    # Cache subject CSVs so each file is loaded only once.
    cache = {}
    report = []

    for index, question in enumerate(sampled, start=1):
        subject = question["subject"]
        csv_path = DATASET_DIR / f"{subject}.csv"

        if subject not in cache:
            if csv_path.exists():
                cache[subject] = load_csv_rows(csv_path)
            else:
                cache[subject] = None

        source_rows = cache[subject]

        base = {
            "sample_number": index,
            "question_id": question["question_id"],
            "subject": subject,
            "question": question["question"],
            "sampled_answer_key": str(
                question["correct_answer"]
            ).strip().upper()
        }

        if source_rows is None:
            base.update({
                "csv_match_count": 0,
                "csv_row_numbers": [],
                "csv_answer_keys": [],
                "verification_status": "CSV_FILE_MISSING"
            })
            report.append(base)
            continue

        target_question = normalize(question["question"])
        target_choices = [
            normalize(choice) for choice in question["choices"]
        ]

        matches = []

        for source in source_rows:
            if (
                source["question"] == target_question
                and source["choices"] == target_choices
            ):
                matches.append(source)

        csv_answers = sorted(set(
            row["answer"] for row in matches
        ))

        base.update({
            "csv_match_count": len(matches),
            "csv_row_numbers": [
                row["csv_row"] for row in matches
            ],
            "csv_answer_keys": csv_answers
        })

        if len(matches) == 0:
            status = "QUESTION_NOT_FOUND"
        elif len(matches) > 1:
            status = "DUPLICATE_MATCH"
        elif len(csv_answers) != 1:
            status = "INVALID_SOURCE_ANSWER"
        elif csv_answers[0] != base["sampled_answer_key"]:
            status = "ANSWER_KEY_MISMATCH"
        else:
            status = "VERIFIED"

        base["verification_status"] = status
        report.append(base)

    # Compare the expected answer stored in each model's result.
    model_consistency = []

    for model_data in models:
        summary = model_data.get("summary", {})
        model_name = summary.get("model", "unknown")

        results_by_id = {
            result.get("question_id"): result
            for result in model_data.get("results", [])
        }

        for record in report:
            result = results_by_id.get(record["question_id"])

            if result is None:
                model_expected = None
                consistency = "MODEL_RECORD_MISSING"
            else:
                model_expected = str(
                    result.get("expected_answer", "")
                ).strip().upper()

                consistency = (
                    "CONSISTENT"
                    if model_expected == record["sampled_answer_key"]
                    else "MODEL_EXPECTED_ANSWER_MISMATCH"
                )

            model_consistency.append({
                "model": model_name,
                "question_id": record["question_id"],
                "sampled_answer_key": record["sampled_answer_key"],
                "model_expected_answer": model_expected,
                "consistency_status": consistency
            })

    verification_counts = Counter(
        item["verification_status"] for item in report
    )

    consistency_counts = Counter(
        item["consistency_status"] for item in model_consistency
    )

    verified_count = verification_counts.get("VERIFIED", 0)

    final_data = {
        "experiment": experiment.get("experiment"),
        "source_raw_file": str(RAW_FILE),
        "source_dataset_directory": str(DATASET_DIR),
        "sample_size": len(sampled),
        "subject_files_checked": len(cache),
        "verification_counts": dict(verification_counts),
        "verified_questions": verified_count,
        "model_expected_answer_consistency": dict(consistency_counts),
        "question_verification": report,
        "model_consistency": model_consistency
    }

    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)

    # Flat CSV: one row per sampled question.
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as f:
        fields = [
            "sample_number",
            "question_id",
            "subject",
            "sampled_answer_key",
            "csv_match_count",
            "csv_row_numbers",
            "csv_answer_keys",
            "verification_status"
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for item in report:
            row = dict(item)
            row["csv_row_numbers"] = ";".join(
                map(str, row["csv_row_numbers"])
            )
            row["csv_answer_keys"] = ";".join(
                row["csv_answer_keys"]
            )
            writer.writerow({
                key: row.get(key) for key in fields
            })

    # Human-readable report.
    lines = [
        "MMLU ANSWER KEY VERIFICATION REPORT",
        "=" * 72,
        f"Sample size: {len(sampled)}",
        f"Subject CSV files checked: {len(cache)}",
        "",
        "QUESTION VERIFICATION SUMMARY",
        "-" * 72
    ]

    for status, count in sorted(verification_counts.items()):
        lines.append(f"{status}: {count}")

    lines.extend([
        "",
        "MODEL EXPECTED-ANSWER CONSISTENCY",
        "-" * 72
    ])

    for status, count in sorted(consistency_counts.items()):
        lines.append(f"{status}: {count}")

    lines.extend([
        "",
        "QUESTIONS REQUIRING ATTENTION",
        "-" * 72
    ])

    for item in report:
        if item["verification_status"] != "VERIFIED":
            lines.append(
                f"Sample {item['sample_number']} | "
                f"{item['question_id']} | "
                f"{item['verification_status']} | "
                f"Sampled key: {item['sampled_answer_key']} | "
                f"CSV keys: {item['csv_answer_keys']}"
            )

    for item in model_consistency:
        if item["consistency_status"] != "CONSISTENT":
            lines.append(
                f"MODEL ISSUE | {item['model']} | "
                f"{item['question_id']} | "
                f"Sampled: {item['sampled_answer_key']} | "
                f"Model expected: {item['model_expected_answer']} | "
                f"{item['consistency_status']}"
            )

    lines.extend([
        "",
        "OUTPUT FILES",
        "-" * 72,
        str(JSON_OUT),
        str(CSV_OUT),
        str(TXT_OUT),
        "",
        "Original experiment and dataset files were not modified."
    ])

    TXT_OUT.write_text("\n".join(lines), encoding="utf-8")

    print("\nVERIFICATION SUMMARY")
    print("-" * 72)
    print("Total sampled questions:", len(sampled))
    print("Subject CSV files checked:", len(cache))
    print("Verified questions:", verified_count)

    for status, count in sorted(verification_counts.items()):
        print(f"{status}: {count}")

    print("\nMODEL CONSISTENCY")
    for status, count in sorted(consistency_counts.items()):
        print(f"{status}: {count}")

    print("\nOUTPUT FILES")
    print(JSON_OUT)
    print(CSV_OUT)
    print(TXT_OUT)

    print("\nOriginal experiment data was not modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
