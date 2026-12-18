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

### Tuning the blend (held-out set)

After v1.1 we tried eight other blends. To avoid tuning on the reported benchmarks, we scored them on a separate
set: 420 MMLU-Pro questions that are not among the 210 reported ones, plus 125 hard SuperGPQA questions, 545 in
all. Same settings as above, 18 Dec 2026.

| Variant | Score (545 questions) |
|---|---|
| **v1.1 (60% blend, LoopCD 0.3)** | **72.7** |
| 50% blend | 74.1 |
| 70% blend | 73.4 |
| 80% blend | 73.4 |
| Expert scales 80%, norms and attention 40% | 73.8 |
| Expert scales 40%, norms and attention 80% | 72.5 |
| Soup: 60% of run 2 + 30% of run 3 | 73.4 |
| LoopCD weight 0.2 | 72.8 |
| LoopCD weight 0.4 | 73.8 |

The spread is 1.6 points and the standard error is about 1.9 points, so none is clearly better. v1.1 stays the
release; we did not spend more benchmark runs on confirming a variant.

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
| **T-Inkling 2 Mini Prime v1.1** | **79.5** | **92.0** |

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

### n-gram decoding with 4 and 8 requests at once

v1.1 on an RTX 5060 Ti 16 GB, 18 Dec 2026. Same 8 prompts, 4 rounds (32 requests), 512-token answers, 16K context per
slot. Total tok/s across all requests:

| Requests at once | Temperature | Off | n-gram | Gain |
|---|---|---|---|---|
| 4 | 0.6 | 150.1 | 148.3 | -1% |
| 4 | 0 | 184.1 | 208.2 | +13% |
| 8 | 0.6 | 174.4 | 161.8 | -7% |
| 8 | 0 | 208.2 | 228.0 | +10% |

With several requests at once, n-gram decoding helps only when the output is predictable (temperature 0, or
repetitive agent output). At temperature 0.6 with ordinary prompts it gains nothing and can cost a few percent, because
the GPU is already busy with the other requests. A first pass with 2 rounds gave the same picture (-4% / +13% with 4
requests, -3% / +16% with 8).

### CPU only

v1.1 on a Ryzen 9 9950X, 18 Dec 2026. `-ngl 0 -t 8`, 8K context, one request, 8 prompts, 256-token answers. Other jobs
were using the CPU at the time (load average about 17), so an idle machine will be faster.

| Mode | Decode tok/s (temp 0.6 / 0) | Total tok/s with prompt reading (temp 0.6 / 0) |
|---|---|---|
| Off | 4.2 / 4.2 | 3.6 / 3.6 |
| n-gram | 3.8 / 3.8 | 3.1 / 3.2 |

On the CPU n-gram decoding is about 10% slower, even at temperature 0: checking the guessed tokens costs more than it
saves when there is no spare compute. The launcher turns it off for CPU-only runs. Prompt reading ran at about 6
tokens/s for these short prompts, so a long agent prompt takes minutes.

### Long context

v1.1 on an RTX 5060 Ti 16 GB, 18 Dec 2026. One slot with a 128K context, q8_0 KV cache, n-gram on, greedy decoding. Each
prompt was a long list of made-up town records with three facts hidden in it (at 10%, 50% and 90% of the way through);
the question asked for all three.

| Prompt (tokens) | Prompt reading (tok/s) | Time to read it | Decode tok/s | Facts found |
|---|---|---|---|---|
| 2,000 | 1,527 | 1.4 s | 82 | 3/3 |
| 30,000 | 1,610 | 19 s | 64 | 3/3 |
| 60,000 | 1,362 | 44 s | 57 | 3/3 |
| 90,000 | 1,170 | 77 s | 54 | 3/3 |
| 120,000 | 1,034 | 116 s | 54 | 3/3 |
| 120,000, `-ub 128` | 671 | 179 s | 47 | 3/3 |

The same test with the context sized to each prompt (8K, 32K, 64K, 96K and 128K at `-ub 256`) also found 3/3 every
time. This is a simple retrieval check: it shows the model can use the whole 128K window, not that it reasons equally
well over it. Peak VRAM for each context is in [MEMORY.md](MEMORY.md#measured-vram).

### Vision check

v1.1 with the Q8_0 image adapter, 18 Dec 2026. A small check, not a benchmark: 15 questions about 14 images we drew
ourselves (bar, line, pie and scatter charts, an invoice, a table, counting shapes, left/right, an arrow, an arithmetic
expression, an analog clock and a colour), each with one known answer. Greedy decoding, answers checked against the
expected values and read by hand.

| Type | Correct |
|---|---|
| Charts (read the largest and smallest bar, a peak, a value from the grid, a pie share, a correlation) | 6/6 |
| Text (invoice number and total, a table lookup, an arithmetic expression) | 3/3 |
| Counting (4 triangles; 9 shapes in all) | 2/2 |
| Position, direction, colour, an analog clock at 9:15 | 4/4 |
| **Total** | **15/15** |

The images are clean and synthetic, so this shows the image path works and reads charts and printed text well. It
does not measure photos, handwriting, dense documents or small text; we have not tested those.

## Not yet measured

- **Windows and macOS:** every number here is from Linux with NVIDIA GPUs.
- **Splitting the model across two GPUs** (the launcher's speed estimate for a split is a guess).
- **Vision on real photos and documents**, and on public vision benchmarks.
