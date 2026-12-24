# Comparative Evaluation of Open-Weight Large Language Models

A research project comparing three locally executed open-weight language models across general knowledge, mathematical reasoning, code generation, instruction following, and computational efficiency.

## Models evaluated

- DeepSeek-R1-Distill-Qwen-7B
- Qwen3-8B
- Llama-3.1-8B-Instruct

The models were run locally with Ollama using Q4_K_M quantization. The shared experiment settings were a 2,048-token context length, temperature 0.6, and top-p 0.95. Qwen3 was configured in thinking mode during initial testing; the other models used their default response behaviour.

## Benchmarks

| Benchmark | Evaluation area | Sample / size |
|---|---|---:|
| MMLU | General knowledge and academic subjects | 95 scored questions (from an initial 100) |
| GSM8K | Mathematical reasoning | 100 questions |
| HumanEval | Code generation | 164 problems; one generated solution per problem; pass@1 |
| IFEval | Instruction following | 541 prompts / 834 instructions |

## Main results

See [`results/summary_results.csv`](results/summary_results.csv) for the numerical results and [`figures/`](figures/) for charts.

| Benchmark | DeepSeek-R1-Distill-Qwen-7B | Qwen3-8B | Llama-3.1-8B-Instruct |
|---|---:|---:|---:|
| MMLU accuracy | 67.37% | **83.16%** | 61.05% |
| GSM8K accuracy | **96.00%** | 93.00% | 88.00% |
| HumanEval pass@1 | 56.71% | **62.80%** | 43.29% |

Qwen3 achieved the strongest results in MMLU, HumanEval and IFEval. DeepSeek achieved the highest GSM8K score. In the efficiency experiment, Qwen3 had the lowest mean response time (4.77 seconds). DeepSeek had the highest generation speed (24.77 tokens/second), but reached its generation token limit in 14 of 15 measured requests; token speed therefore did not directly represent useful-response completion time.

## Experimental environment

- Laptop: Dell G15
- CPU: Intel Core i5-13450HX
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB dedicated VRAM
- System RAM: approximately 16 GB
- Operating system: Windows
- Shell: Windows PowerShell 5.1
- Ollama: 0.40.22
- NVIDIA driver: 616.87

Because the GPU had limited dedicated memory, CPU and GPU resources were shared during model execution. Results are specific to this hardware and the documented configuration.

## Repository layout

```text
.
├── figures/              # Result charts
├── model-configs/        # Ollama Modelfiles for the three models
├── results/
│   ├── summary_results.csv
│   └── analysis_charts.xlsx
├── scripts/              # Selected experiment and evaluation scripts
├── docs/                 # Additional project notes
├── DATASETS.md           # Dataset acquisition and redistribution notes
└── README.md
```

## Reproducing the setup

1. Install Ollama for Windows and install a compatible NVIDIA driver.
2. Pull the model tags referenced by the Modelfiles. The tags are listed in `model-configs/`.
3. Create each Ollama model from its Modelfile, for example:

   ```powershell
   ollama create deepseek-r1-local -f .\model-configs\Modelfile.deepseek
   ollama create qwen3-local -f .\model-configs\Modelfile.qwen3
   ollama create llama31-local -f .\model-configs\Modelfile.llama
   ```

4. Obtain benchmark datasets from their original sources and review their licences/terms before use. See [`DATASETS.md`](DATASETS.md).
5. Review the script paths and command-line arguments before running scripts. Scripts may require local path adjustments and Python dependencies appropriate to the selected benchmark.

This repository is a research artifact, not a one-command benchmark package. The original experimental environment used Windows, PowerShell, Ollama and local benchmark files.

## Important limitations

- MMLU and GSM8K were evaluated on selected samples rather than their complete datasets.
- HumanEval used one generated solution per problem.
- Efficiency measurements used five common prompts, with one warm-up and three measured runs per prompt (15 measured responses per model).
- Results may differ on other hardware, software versions, prompts, model tags or settings.

## Attribution

Please cite the original papers and benchmark projects when reusing their methods or datasets. See [`DATASETS.md`](DATASETS.md) for benchmark source references. Model names and trademarks belong to their respective owners.

## Licence

No open-source licence is included yet. Public visibility on GitHub does not automatically grant permission to reuse this project's code or materials. Add a licence only after deciding which rights you want to grant and confirming that you have rights to license every included file.
