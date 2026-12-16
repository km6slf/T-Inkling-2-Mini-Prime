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
| **T-Inkling 2 Mini Prime + LoopCD (this release)** | 8.0 GB | 80.0 | 81.0 | 90.0 | 86.7 | 76.0 |
| same, 64K output cap, 2 slots | 8.0 GB | 85.0 | 77.1 | – | – | – |
| same, LoopCD off | 8.0 GB | 75.0 | 75.7 | – | – | – |
| T-Inkling2-Mini + full Prime LoRA at runtime (no merge) | 7.8 + 2.6 GB | 76.0 | 77.6 | 89.3 | 83.3 | 70.0 |

What we learned:

- **LoopCD matters most.** It added 5 points on GPQA and 5.3 on MMLU-Pro, at a cost of about 15% decode speed.
- **Merging only the attention LoRA keeps Prime's quality.** The experts can't take the LoRA: re-rounding them to
  ternary loses about 99% of the change, so we left the expert LoRA out.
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

## Not yet measured

- **Tool calling and agent tasks** (BFCL v4, tau2-bench). These are planned.
- **Vision quality.** We only checked that images work: the model described a test image correctly.
- **Long-document behaviour beyond 64K.**
