# Benchmarks

All runs used one harness (EvalScope, OpenAI-compatible API), fixed seed `20261214` and the same questions for every
model. They ran on a single host with 2 × RTX 5060 Ti 16 GB, 1 × RTX 4070 12 GB, a Ryzen 9 9950X and 96 GB RAM, in
December 2026.

## Settings

- **Sampling:** temperature 0.6, top-p 1.0, top-k off, min-p 0. Chat template with `reasoning_effort` 0.9.
- **Output cap:** 32,768 tokens per answer (65,536 for the 64K rows).
- **Server:** `llama-server`, 4 slots × 48K context, q8_0 KV cache, flash attention, one GPU per model. Prime was split
  over two GPUs.
- **LoopCD:** logits mode, weight 0.3. This is built into the release GGUF; we passed it as `--override-kv` during the runs.
- **Harness:** EvalScope 1.15.1, [bench/run_eval.py](../bench/run_eval.py). Commands are in [HARNESSES.md](HARNESSES.md#6-benchmark-harness-reproducing-our-scores).
- **One sample per question.** A difference of a few points is within noise.

| Benchmark | Questions | Notes |
|---|---|---|
| GPQA Diamond | 100 of 198 | multiple choice |
| MMLU-Pro | 210 | 14 subjects × 15 |
| IFEval | 270 | prompt-level strict accuracy |
| AIME 2026 | 30 | all problems |
| LiveCodeBench v6 | 50 | problems from 2025-02-01 to 2025-05-01 |

## Results

| Build | Size | GPQA | MMLU-Pro | IFEval | AIME | LCB |
|---|---|---|---|---|---|---|
| Inkling 2 Mini Prime, Q4_K_M (reference) | 17.8 GB | 84.0 | 80.0 | 90.0 | 86.7 | 76.0 |
| **T-Inkling 2 Mini Prime v1.1 + LoopCD (this release)** | 8.0 GB | **84.0** | **81.4** | **93.3** | 83.3 | **78.0** |
| v1.1 before blending (full distillation) | 8.0 GB | 75.0 | 78.6 | 91.9 | 93.3 | 76.0 |
| v1.1 recipe at 30% blend | 8.0 GB | 79.0 | 76.7 | – | – | – |
| T-Inkling 2 Mini Prime v1.0 + LoopCD | 8.0 GB | 80.0 | 81.0 | 90.0 | 86.7 | 76.0 |
| v1.0, 64K output cap, 2 slots | 8.0 GB | 85.0 | 77.1 | – | – | – |
| v1.0, LoopCD off | 8.0 GB | 75.0 | 75.7 | – | – | – |
| T-Inkling2-Mini + full Prime LoRA at runtime (no merge) | 7.8 + 2.6 GB | 76.0 | 77.6 | 89.3 | 83.3 | 70.0 |

Averages over the five tests: v1.1 84.0, Prime 83.3, full distillation 83.0, v1.0 82.7.

### MMLU (2,000-question sample)

57 subjects × 35 questions = 1,995 questions, same settings.

| Build | Score |
|---|---|
| Inkling 2 Mini Prime, published (full precision, 2,000 stratified questions) | 89.0 (95% CI 87.6-90.3) |
| Inkling 2 Mini Prime, Q4_K_M, our run | 89.5 |
| T-Inkling 2 Mini Prime v1.1 | 88.5 |

### Agent and tool calling

The server ran 2 slots × 98K context with a 4,096-token reasoning budget.

| Build | BFCL v4 (556) | tau2-bench (100) |
|---|---|---|
| Inkling 2 Mini Prime, Q4_K_M | 77.2 | 91.0 |
| T-Inkling 2 Mini Prime v1.0 | 77.7 | 90.0 |
| T-Inkling 2 Mini Prime v1.1 | in progress | in progress |

What we learned:

- **LoopCD matters most.** It added 5 points on GPQA and 5.3 on MMLU-Pro, at a cost of about 15% decode speed.
- **Merging only the attention LoRA keeps Prime's quality.** The experts can't take the LoRA: re-rounding them to
  ternary loses about 99% of the change, so we left the expert LoRA out.
- **Keeping part of the distillation works better than all of it.** Full distillation lowered the KL to Prime and
  shortened answers by 22-52%, but GPQA fell to 75. Blending 60% of the change back into v1.0's weights gave the best
  average. The 30% blend scored lower, so the curve is not smooth: these test sets are small.
- **A longer output cap helps GPQA.** The ternary model reasons about 1.17× longer than the original (as TernaryNet
  reports), so the 32K cap cuts off some answers.

## Speed

### Benchmark load

Median per request while 4 requests ran at once on one GPU (Prime: 2 GPUs).

| Build | Decode tok/s per request | Prefill tok/s |
|---|---|---|
| Prime Q4_K_M (2 GPUs) | 26.6 | 519 |
| This release, LoopCD off | 39.4 | 912 |
| T-Inkling2-Mini + full Prime LoRA at runtime | 24.5 | 529 |

### Single request

| Setup | Decode tok/s |
|---|---|
| RTX 5060 Ti 16 GB, LoopCD on | 89 |
| RTX 4070 12 GB, LoopCD on | 89-92 |
| RTX 4070 12 GB, LoopCD off | 105-108 |

### Speculative decoding (v1.1, RTX 4070 12 GB, 8 prompts × 2, 512-token answers)

| Mode | Total tok/s, 1 request (temp 0.6 / 0) | Total tok/s, 2 requests (temp 0.6 / 0) | Same output as normal decoding |
|---|---|---|---|
| Off | 87.5 / 87.6 | 132.3 / 134.0 | – |
| **n-gram (`ngram-mod`, match 24, min 48, max 64)** | **93.0 / 113.0** | **146.2 / 171.9** | **yes (8/8, greedy)** |
| DSpark draft model, best setting | 61-70 (greedy) | – | no (1/8) |

The DSpark draft is slower here: it accepts only 41-56% of its guesses, and the draft costs more than it saves.

## Not yet measured

- **Vision quality.** We only checked that images work: v1.0 and v1.1 described a test image correctly.
- **n-gram decoding** with 4 or more requests at once, on CPU only and on Windows.
- **Long-document behaviour beyond 64K.**
