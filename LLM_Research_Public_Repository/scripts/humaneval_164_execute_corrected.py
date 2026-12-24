import csv
import gzip
import json
import os
import re
import subprocess
import textwrap
import time
from pathlib import Path

ROOT = Path("/mnt/s/LLM_Research")
GENERATION_FILE = ROOT / "results/raw_outputs/humaneval_164_generation.json"
DATASET_FILE = ROOT / "datasets/HumanEval/HumanEval.jsonl.gz"
OUTPUT_DIR = ROOT / "results/benchmark_scores"
JSON_OUT = OUTPUT_DIR / "humaneval_164_execution_corrected.json"
CSV_OUT = OUTPUT_DIR / "humaneval_164_execution_corrected.csv"

IMAGE = "python:3.12-slim"
TIMEOUT_SECONDS = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with GENERATION_FILE.open(encoding="utf-8") as f:
    experiment = json.load(f)

problems = {}
with gzip.open(DATASET_FILE, "rt", encoding="utf-8") as f:
    for line in f:
        problem = json.loads(line)
        problems[problem["task_id"]] = problem


def build_program(problem, completion):
    """Build the official HumanEval test program using completion only."""
    if not completion or not completion.strip():
        return None

    code = completion.strip()

    # If the model returned a fenced code block, use its first code block.
    fenced = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.I | re.S)
    if fenced:
        code = fenced.group(1).strip()

    entry = problem["entry_point"]
    prompt = problem["prompt"]

    # Full-function completion: preserve the prompt's imports, then use
    # the generated function. Do not execute reasoning/raw_response.
    if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", code, flags=re.M):
        signature_pos = prompt.find(f"def {entry}")
        prefix = prompt[:signature_pos] if signature_pos >= 0 else ""
        solution = prefix + code
    else:
        # Body-only completion: normalize inconsistent leading indentation,
        # then indent every nonblank line under the supplied function header.
        # Normalize indentation even when the first generated line starts at
        # column 0 but later lines already contain indentation. Prefixing all
        # nonblank lines before dedent makes the first line participate in the
        # common-indent calculation.
        raw_lines = code.splitlines()
        padded = "\\n".join(
            ("    " + line) if line.strip() else ""
            for line in raw_lines
        )
        body = textwrap.dedent(padded)
        body_lines = [
            ("    " + line) if line.strip() else ""
            for line in body.splitlines()
        ]
        solution = prompt + "\\n".join(body_lines)

    return solution + "\n\n" + problem["test"] + f"\n\ncheck({entry})\n"


def execute(program):
    if program is None:
        return "NO_CODE", "No usable code in the saved completion.", 0.0

    command = [
        "sudo", "docker", "run", "-i", "--rm",
        "--network", "none",
        "--memory", "512m",
        "--memory-swap", "512m",
        "--cpus", "1",
        "--pids-limit", "64",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,size=64m",
        "--security-opt", "no-new-privileges",
        "--cap-drop", "ALL",
        "--user", "65534:65534",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        IMAGE, "python", "-"
    ]

    start = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            input=program,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS
        )
        elapsed = time.perf_counter() - start

        if result.returncode == 0:
            return "PASS", "All official tests passed.", elapsed

        error = (result.stderr or result.stdout or "Unknown execution error")[-2000:]
        if "AssertionError" in error:
            status = "FAIL_TEST"
        elif "SyntaxError" in error or "IndentationError" in error:
            status = "SYNTAX_ERROR"
        else:
            status = "RUNTIME_ERROR"

        return status, error, elapsed

    except subprocess.TimeoutExpired:
        return "TIMEOUT", f"Execution exceeded {TIMEOUT_SECONDS} seconds.", TIMEOUT_SECONDS
    except Exception as exc:
        return "EXECUTION_ERROR", repr(exc), time.perf_counter() - start


def save_results(rows):
    temp_json = JSON_OUT.with_suffix(".json.tmp")
    with temp_json.open("w", encoding="utf-8") as f:
        json.dump({
            "benchmark": "HumanEval",
            "dataset_size": 164,
            "execution_image": IMAGE,
            "timeout_seconds": TIMEOUT_SECONDS,
            "models": list(experiment["models"].keys()),
            "results": rows
        }, f, indent=2)
    os.replace(temp_json, JSON_OUT)

    if rows:
        with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


results = []
total = sum(len(records) for records in experiment["models"].values())
completed = 0

print("HUMANEVAL FULL EXECUTION", flush=True)
print(f"Models: {len(experiment['models'])} | Tasks per model: 164 | Total: {total}", flush=True)
print("Only saved completion code will be executed; thinking/raw_response are excluded.", flush=True)

for model, records in experiment["models"].items():
    print(f"\nMODEL: {model}", flush=True)

    # The experiment stores each model's records as a task_id-keyed dictionary.
    for task_id, record in records.items():
        completed += 1
        problem = problems[task_id]
        completion = record.get("completion", "")
        program = build_program(problem, completion)
        status, detail, elapsed = execute(program)

        row = {
            "model": model,
            "task_id": task_id,
            "entry_point": record.get("entry_point", problem["entry_point"]),
            "generation_status": record.get("generation_status"),
            "done_reason": record.get("done_reason"),
            "output_tokens": record.get("output_tokens"),
            "execution_status": status,
            "execution_seconds": round(elapsed, 3),
            "execution_detail": detail
        }
        results.append(row)
        save_results(results)

        print(
            f"{completed}/{total} | {model} | {task_id}: {status}",
            flush=True
        )

print("\nFINAL HUMAN EVAL RESULTS", flush=True)
for model in experiment["models"]:
    model_rows = [r for r in results if r["model"] == model]
    passed = sum(r["execution_status"] == "PASS" for r in model_rows)
    no_code = sum(r["execution_status"] == "NO_CODE" for r in model_rows)
    print(f"{model}: {passed}/164 passed ({passed / 164 * 100:.2f}%), NO_CODE={no_code}", flush=True)

print(f"\nSaved JSON: {JSON_OUT}", flush=True)
print(f"Saved CSV:  {CSV_OUT}", flush=True)
