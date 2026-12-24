import csv
import json
import statistics
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(r"S:\LLM_Research")
OUT_DIR = ROOT / "results" / "performance_metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "http://localhost:11434/api/chat"
MODELS = [
    "deepseek-research:latest",
    "qwen3-research:latest",
    "llama-research:latest",
]

# Same five prompts are sent to every model.
PROMPTS = [
    ("general_knowledge", "Explain the difference between supervised and unsupervised machine learning in 120 words or fewer."),
    ("reasoning", "A shop sells a notebook for 40 rupees and a pen for 15 rupees. What is the total cost of 3 notebooks and 4 pens? Show the calculation briefly."),
    ("coding", "Write a Python function named is_prime(n) that returns True if n is prime and False otherwise. Return only the function code."),
    ("summarization", "Summarize the purpose of an operating system in exactly 4 bullet points."),
    ("instruction_following", "Explain what a database index does. Use exactly 3 numbered points, and keep each point under 20 words."),
]

TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 42
NUM_CTX = 4096
NUM_PREDICT = 256
WARMUP_PROMPT = "In one sentence, explain what a computer network is."
TIMEOUT_SECONDS = 600
POLL_INTERVAL_SECONDS = 0.25

session = requests.Session()
gpu_lock = threading.Lock()
gpu_samples = []
gpu_stop = threading.Event()


def nvidia_memory_used_mib():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True
        )
        first_line = result.stdout.strip().splitlines()[0]
        return float(first_line.strip())
    except Exception:
        return None


def gpu_sampler():
    while not gpu_stop.is_set():
        value = nvidia_memory_used_mib()
        if value is not None:
            with gpu_lock:
                gpu_samples.append(value)
        gpu_stop.wait(POLL_INTERVAL_SECONDS)


def run_chat(model, prompt, label):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "seed": SEED,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
        "think": False,
    }

    with gpu_lock:
        gpu_samples.clear()

    sampler = threading.Thread(target=gpu_sampler, daemon=True)
    gpu_stop.clear()
    sampler.start()

    start = time.perf_counter()
    first_token_time = None
    response_text_parts = []
    thinking_parts = []
    final_chunk = None

    try:
        with session.post(API_URL, json=payload, stream=True, timeout=TIMEOUT_SECONDS) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                message = chunk.get("message") or {}
                content = message.get("content") or ""
                thinking = message.get("thinking") or ""

                if first_token_time is None and (content or thinking):
                    first_token_time = time.perf_counter()

                if content:
                    response_text_parts.append(content)
                if thinking:
                    thinking_parts.append(thinking)

                if chunk.get("done"):
                    final_chunk = chunk
                    break
    finally:
        end = time.perf_counter()
        gpu_stop.set()
        sampler.join(timeout=2)

    if final_chunk is None:
        raise RuntimeError(f"{label}: Ollama stream ended without a final done chunk.")

    ttft = (first_token_time - start) if first_token_time is not None else None
    wall_time = end - start
    eval_count = int(final_chunk.get("eval_count") or 0)
    eval_duration_ns = int(final_chunk.get("eval_duration") or 0)
    prompt_eval_count = int(final_chunk.get("prompt_eval_count") or 0)
    prompt_eval_duration_ns = int(final_chunk.get("prompt_eval_duration") or 0)
    load_duration_ns = int(final_chunk.get("load_duration") or 0)
    total_duration_ns = int(final_chunk.get("total_duration") or 0)

    with gpu_lock:
        samples = list(gpu_samples)

    return {
        "model": model,
        "label": label,
        "ttft_seconds": round(ttft, 4) if ttft is not None else None,
        "wall_time_seconds": round(wall_time, 4),
        "ollama_total_seconds": round(total_duration_ns / 1e9, 4),
        "load_duration_seconds": round(load_duration_ns / 1e9, 4),
        "prompt_eval_duration_seconds": round(prompt_eval_duration_ns / 1e9, 4),
        "generation_duration_seconds": round(eval_duration_ns / 1e9, 4),
        "prompt_tokens": prompt_eval_count,
        "generated_tokens": eval_count,
        "tokens_per_second": round(eval_count / (eval_duration_ns / 1e9), 3) if eval_duration_ns > 0 else None,
        "gpu_memory_peak_mib": max(samples) if samples else None,
        "gpu_memory_baseline_mib": min(samples) if samples else None,
        "response_characters": len("".join(response_text_parts)),
        "thinking_characters": len("".join(thinking_parts)),
        "done_reason": final_chunk.get("done_reason"),
        "response_preview": "".join(response_text_parts)[:180].replace("\n", " "),
    }


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"efficiency_raw_{timestamp}.json"
    csv_path = OUT_DIR / f"efficiency_raw_{timestamp}.csv"
    rows = []

    print("Ollama efficiency experiment")
    print(f"Models: {len(MODELS)} | Prompts: {len(PROMPTS)} | Repeats per prompt: 3")
    print("Each model: one cold-load measurement, one warm-up, then 15 measured requests.")
    print("Do not run other GPU-heavy tasks during this experiment.\n")

    for model in MODELS:
        print(f"\n=== {model}: cold-load measurement ===")
        cold = run_chat(model, WARMUP_PROMPT, "cold_load")
        rows.append(cold)
        print(f"Cold request: {cold['wall_time_seconds']} s | Ollama load: {cold['load_duration_seconds']} s | TTFT: {cold['ttft_seconds']} s")

        print(f"=== {model}: warm-up (not included in averages) ===")
        run_chat(model, WARMUP_PROMPT, "warmup")

        for prompt_name, prompt in PROMPTS:
            for repeat in range(1, 4):
                label = f"{prompt_name}_run{repeat}"
                result = run_chat(model, prompt, label)
                rows.append(result)
                print(
                    f"{model} | {label} | TTFT {result['ttft_seconds']} s | "
                    f"total {result['wall_time_seconds']} s | "
                    f"{result['tokens_per_second']} tok/s | "
                    f"GPU peak {result['gpu_memory_peak_mib']} MiB"
                )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "Ollama local inference efficiency",
            "timestamp": timestamp,
            "settings": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "seed": SEED,
                "num_ctx": NUM_CTX,
                "num_predict": NUM_PREDICT,
                "repeats_per_prompt": 3,
                "prompts_per_model": len(PROMPTS),
            },
            "results": rows,
        }, f, indent=2, ensure_ascii=False)

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("\n=== WARM-RUN SUMMARY (15 requests per model) ===")
    for model in MODELS:
        warm_rows = [r for r in rows if r["model"] == model and r["label"] not in ("cold_load", "warmup")]
        for metric in ("ttft_seconds", "wall_time_seconds", "tokens_per_second", "gpu_memory_peak_mib"):
            values = [r[metric] for r in warm_rows if r[metric] is not None]
            mean = statistics.mean(values) if values else None
            print(f"{model} | mean {metric}: {mean:.4f}" if mean is not None else f"{model} | mean {metric}: N/A")

    print("\nSaved:")
    print(json_path)
    print(csv_path)
    print("\nNote: GPU memory is sampled globally and may miss very brief peaks. "
          "The baseline/peak values are system-level readings, not per-process attribution.")


if __name__ == "__main__":
    main()
