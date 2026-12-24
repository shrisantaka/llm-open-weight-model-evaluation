import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "IFEval" / "ifeval_input_data.jsonl"
OUT_DIR = ROOT / "results" / "raw_outputs"
API_URL = "http://localhost:11434/api/chat"

MODELS = [
    ("deepseek-research:latest", False),
    ("qwen3-research:latest", False),
    ("llama-research:latest", None),
]

TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 42
NUM_CTX = 4096
NUM_PREDICT = 2048
TIMEOUT = (30, 900)


def read_dataset():
    rows = []
    with DATASET.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != 541:
        raise ValueError(f"Expected 541 IFEval prompts, found {len(rows)}")
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate IFEval keys found")
    for row in rows:
        for field in ("key", "prompt", "instruction_id_list", "kwargs"):
            if field not in row:
                raise ValueError(f"Dataset row missing required field: {field}")
    return rows


def load_completed(path):
    completed = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    completed[item["key"]] = item
    return completed


def run_model(model_name, think_setting, prompts):
    safe_name = model_name.split(":")[0].replace("/", "_")
    output_path = OUT_DIR / f"ifeval_541_{safe_name}.jsonl"
    completed = load_completed(output_path)
    print(f"\nMODEL: {model_name}")
    print(f"Already completed: {len(completed)}/541")
    print(f"Saving to: {output_path}")

    with output_path.open("a", encoding="utf-8") as out:
        for index, item in enumerate(prompts, start=1):
            key = item["key"]
            if key in completed:
                continue

            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "stream": False,
                "options": {
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "seed": SEED,
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                },
                "keep_alive": "10m",
            }
            if think_setting is not None:
                payload["think"] = think_setting

            started = time.perf_counter()
            record = {
                "key": key,
                "prompt": item["prompt"],
                "instruction_id_list": item["instruction_id_list"],
                "kwargs": item["kwargs"],
                "model": model_name,
                "status": "error",
                "response": "",
                "thinking": "",
                "error": None,
            }

            try:
                response = requests.post(API_URL, json=payload, timeout=TIMEOUT)
                response.raise_for_status()
                data = response.json()
                message = data.get("message", {})
                record.update({
                    "status": "completed" if data.get("done", False) else "incomplete",
                    "response": message.get("content", "") or "",
                    "thinking": message.get("thinking", "") or "",
                    "done_reason": data.get("done_reason"),
                    "prompt_eval_count": data.get("prompt_eval_count"),
                    "prompt_eval_duration": data.get("prompt_eval_duration"),
                    "eval_count": data.get("eval_count"),
                    "eval_duration": data.get("eval_duration"),
                    "total_duration": data.get("total_duration"),
                    "load_duration": data.get("load_duration"),
                })
            except Exception as exc:
                record["error"] = repr(exc)

            record["wall_time_seconds"] = round(time.perf_counter() - started, 3)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            completed[key] = record

            if len(completed) % 10 == 0 or len(completed) == 541:
                print(
                    f"{model_name}: {len(completed)}/541 saved "
                    f"(latest status: {record['status']}, key: {key})",
                    flush=True,
                )

    errors = sum(1 for x in completed.values() if x["status"] == "error")
    incomplete = sum(1 for x in completed.values() if x["status"] == "incomplete")
    empty = sum(1 for x in completed.values() if not x.get("response"))
    print(
        f"FINISHED {model_name}: {len(completed)}/541 records; "
        f"errors={errors}, incomplete={incomplete}, empty_response={empty}"
    )


def main():
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompts = read_dataset()
    print(f"Loaded and validated {len(prompts)} IFEval prompts.")
    print("Settings: temperature=0, top_p=1, seed=42, num_ctx=4096, num_predict=2048")
    for model_name, think_setting in MODELS:
        run_model(model_name, think_setting, prompts)
    print("\nALL THREE MODEL RUNS FINISHED.")


if __name__ == "__main__":
    main()
