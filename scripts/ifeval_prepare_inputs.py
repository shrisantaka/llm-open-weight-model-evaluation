#!/usr/bin/env python3
"""Prepare Google IFEval response JSONL files from saved Ollama JSONL runs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "IFEval" / "ifeval_input_data.jsonl"
RAW_DIR = ROOT / "results" / "raw_outputs"
OUT_DIR = ROOT / "results" / "ifeval_official_inputs"
MODELS = ["deepseek-research", "qwen3-research", "llama-research"]

def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Invalid JSON in {path}, line {line_no}: {exc}")
    return rows

def main():
    if not DATASET.exists():
        raise SystemExit(f"Dataset not found: {DATASET}")
    prompts = read_jsonl(DATASET)
    if len(prompts) != 541:
        raise SystemExit(f"Expected 541 dataset prompts, found {len(prompts)}")
    prompt_by_key = {}
    for row in prompts:
        key = str(row["key"])
        if key in prompt_by_key:
            raise SystemExit(f"Duplicate dataset key: {key}")
        prompt_by_key[key] = row["prompt"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        raw_path = RAW_DIR / f"ifeval_541_{model}.jsonl"
        if not raw_path.exists():
            raise SystemExit(f"Raw model file not found: {raw_path}")
        raw_rows = read_jsonl(raw_path)
        raw_by_key = {}
        for row in raw_rows:
            key = str(row.get("key"))
            if key in raw_by_key:
                raise SystemExit(f"{model}: duplicate key in raw output: {key}")
            raw_by_key[key] = row
        missing = set(prompt_by_key) - set(raw_by_key)
        extra = set(raw_by_key) - set(prompt_by_key)
        if missing or extra:
            raise SystemExit(f"{model}: key mismatch; missing={len(missing)}, extra={len(extra)}")
        if len(raw_rows) != 541:
            raise SystemExit(f"{model}: expected 541 raw records, found {len(raw_rows)}")

        out_path = OUT_DIR / f"ifeval_{model}_responses.jsonl"
        empty_count = truncated_count = 0
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for prompt_row in prompts:
                raw = raw_by_key[str(prompt_row["key"])]
                response = raw.get("response")
                if response is None:
                    response = ""
                if not isinstance(response, str):
                    raise SystemExit(f"{model}: non-text response for key {prompt_row['key']}")
                empty_count += int(not response.strip())
                truncated_count += int(raw.get("done_reason") == "length")
                f.write(json.dumps({"prompt": prompt_row["prompt"], "response": response}, ensure_ascii=False) + "\n")
        print(f"\n{model}: {len(raw_rows)} source records -> {len(prompts)} evaluator records")
        print(f"  Empty responses preserved: {empty_count}")
        print(f"  Token-limit responses: {truncated_count}")
        print(f"  Created: {out_path}")

    print("\nSUCCESS: all three evaluator inputs prepared. Original files unchanged.")

if __name__ == "__main__":
    main()
