# T-Inkling 2 Mini Prime

A ternary build of **Inkling 2 Mini Prime** that fits on one consumer GPU. It is an **8.0 GB** GGUF that runs at about
**89 tokens/s on a single RTX 5060 Ti 16 GB**. **Version 1.1** averages 84.0 on our five-benchmark set, against 83.3
for Prime (17.8 GB as Q4_K_M). It is level with Prime on GPQA, ahead on MMLU-Pro, IFEval and LiveCodeBench, and
behind on AIME.

It combines two Apache-2.0 releases:

- **[T-Inkling2-Mini](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF)** by TernaryNet: Inkling 2 Mini with its
  expert weights stored as dense ternary (T3_1) and 5-level (P5_1) values.
- **[Inkling 2 Mini Prime](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime)** by nokeep: a LoRA fine-tune of
  Inkling 2 Mini. We merged the attention part of Prime's LoRA into the ternary model (see
  [How it was built](docs/HOW-IT-WAS-BUILT.md)).

**What's new in v1.1 (17 Dec 2026):**
- **Distilled from Prime.** The expert scales, norm gains and attention were trained to match Prime's answers, with the
  ternary codes left unchanged. The release keeps 60% of that change (a weight-space blend), which scored better than
  the full change. File size, format and speed are the same as v1.0. See [How it was built](docs/HOW-IT-WAS-BUILT.md).
- **n-gram speculative decoding is on by default** in the Docker image and run scripts. Its output is the same as
  normal decoding, and it is faster on repetitive text such as code edits, JSON and tool calls. See [Speed](#speed-and-memory).
- v1.0 is still available: on Hugging Face, choose the `v1.0` tag.

**LoopCD**, a decoding option of the model's loop layers, is turned on by default in the release file.
Vision works with the Inkling 2 Mini image adapter.

> **Download:** [huggingface.co/km6slf/T-Inkling-2-Mini-Prime](https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime). It has the model (v1.1, 8.0 GB, LoopCD on by default), the image
> adapter and checksums. We tested on Linux with NVIDIA GPUs; the Windows steps have not been tested yet. An easy
> launcher is planned; see the [roadmap](docs/ROADMAP.md).

## Results

We ran the same harness, settings, questions and seed for each model. Settings: temperature 0.6, top-p 1.0, 32K output
cap, one sample per question.

| Model | Size | GPQA Diamond | MMLU-Pro | IFEval | AIME 2026 | LiveCodeBench v6 |
|---|---|---|---|---|---|---|
| Inkling 2 Mini Prime (Q4_K_M) | 17.8 GB | 84.0 | 80.0 | 90.0 | 86.7 | 76.0 |
| **T-Inkling 2 Mini Prime v1.1 + LoopCD** | **8.0 GB** | **84.0** | **81.4** | **93.3** | **83.3** | **78.0** |
| T-Inkling 2 Mini Prime v1.0 + LoopCD | 8.0 GB | 80.0 | 81.0 | 90.0 | 86.7 | 76.0 |
| v1.0, LoopCD off | 8.0 GB | 75.0 | 75.7 | – | – | – |
| v1.0 + LoopCD, 64K cap | 8.0 GB | 85.0 | 77.1 | – | – | – |

- **Sample sizes are small.** GPQA uses 100 questions, MMLU-Pro 210, IFEval 270, AIME 30 and LCB 50. Each score is
  uncertain by about ±3-8 points, so read "matches" as "within noise".
- **The 64K cap** helps GPQA, where the ternary model reasons longer than Prime. It did not help MMLU-Pro.
- **MMLU, 1,995 questions** (57 subjects × 35): v1.1 scored 88.5% and our Prime Q4_K_M 89.5% on the same
  questions. Prime's published score at full precision is 89.0%.
- **Agent and tool-calling benchmarks:** v1.0 scored 77.7% on BFCL (Prime 77.2%) and 90.0% on tau2 (Prime 91.0%).
  v1.1's runs are in progress; [docs/BENCHMARKS.md](docs/BENCHMARKS.md) will be updated when they finish.

The full method, every run and the speeds are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Speed and memory

Measured with one request at a time, q8_0 KV cache and LoopCD on. The first three rows use v1.0 with `-ub 128` and no
speculative decoding. The `RAM_EXPERTS` rows use v1.1 with the run script's defaults and n-gram on, on an RTX 4070.

| Setup | VRAM | Decode |
|---|---|---|
| Whole model on GPU, 8K context | 7.9 GB | ~89 tok/s |
| Whole model on GPU, 32K context | 8.7 GB | 89 tok/s (RTX 5060 Ti 16 GB); 89-92 tok/s (RTX 4070 12 GB) |
| Whole model on GPU, 64K context | 9.6 GB | ~89 tok/s |
| 5 expert layers in system RAM (`RAM_EXPERTS=5`), 32K | 8.2 GiB | 38 tok/s |
| 12 non-loop expert layers in RAM (`RAM_EXPERTS=12`), 32K | 6.5 GiB (+3 GB RAM) | 20 tok/s |
| All experts in system RAM (`RAM_EXPERTS=24`), 32K | 3.4 GiB (+6.5 GB RAM) | 8 tok/s |

**n-gram speculative decoding** guesses the next tokens from text already in the context, and the model checks every
guess, so the output is the same as normal decoding. It needs no extra file and almost no memory. Measured on an RTX
4070 12 GB, total tokens/s across all requests:

| Requests at once | Temperature | Off | n-gram | Gain |
|---|---|---|---|---|
| 1 | 0.6 | 87.5 | 93.0 | +6% |
| 1 | 0 | 87.6 | 113.0 | +29% |
| 2 | 0.6 | 132.3 | 146.2 | +10% |
| 2 | 0 | 134.0 | 171.9 | +28% |

On very repetitive output, such as an agent rewriting a file, a single request reached 460 tokens/s. The Docker image
and run scripts turn it on by default (`SPEC=off` or `-Spec off` turns it off). The DSpark draft model that comes with
Inkling was slower on this build and is not used.

Context is cheap: each extra 1K tokens adds about 30 MB. Only 4 of the 24 layers keep the full context; the rest use a
1,024-token window. The image adapter adds about 0.35 GB. **Smaller GPUs:** the run scripts and Docker image take `RAM_EXPERTS=N` (Windows: `-RamExperts N`) to keep N expert
layers in system RAM. The rows above were measured on an RTX 4070 with the run script; the full table is in
[docs/MEMORY.md](docs/MEMORY.md#quick-option-ram_experts). See also [docs/MEMORY.md](docs/MEMORY.md) for how to split the
model when it does not fit on one GPU.

## Quick start

The model needs **TernaryNet's llama.cpp fork**
([TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp), tag `inkling-v1.1-93375f4`). Stock llama.cpp,
Ollama and LM Studio cannot load its ternary weight types. The fork has kernels for NVIDIA (CUDA), Apple (Metal) and
CPU. It has none for Vulkan or Intel GPUs.

- **Linux:** [docs/INSTALL-linux.md](docs/INSTALL-linux.md)
- **Windows:** [docs/INSTALL-windows.md](docs/INSTALL-windows.md) (native build, or WSL2 + Docker)
- **Docker** (Linux, or Windows with WSL2): [docs/DOCKER.md](docs/DOCKER.md)

Once the fork is built, run it like this:

```bash
llama-server -m T-Inkling-2-Mini-Prime.gguf --mmproj mmproj-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -fa on -c 32768 -np 1 -ctk q8_0 -ctv q8_0 --jinja \
  --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --alias t-inkling-2-mini-prime \
  --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

The last line turns on n-gram speculative decoding. It is optional and doesn't change the output.

Then open `http://127.0.0.1:8080` for the chat page. Other apps can use the OpenAI-compatible API at
`http://127.0.0.1:8080/v1`.

- **LoopCD is on by default** in the release GGUF. To turn it off, which is faster but scores lower, add
  `--override-kv inkling2_loop.loopcd.mode=str:off`.
- **For hard reasoning, allow long answers.** Use a 64K context (`-c 65536`) and a large `max_tokens`.

## Launching harnesses

Full details, including config files for each tool, are in [docs/HARNESSES.md](docs/HARNESSES.md).

**Agent harnesses.** Start the server with a 64K context, because agent prompts are large:

```bash
llama-server -m T-Inkling-2-Mini-Prime.gguf --mmproj mmproj-Inkling-2-Mini-Q8_0.gguf -ngl 99 -fa on \
  -c 65536 -np 1 -ctk q8_0 -ctv q8_0 --jinja --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --alias t-inkling-2-mini-prime --port 8080 \
  --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

| Harness | Setup | Launch |
|---|---|---|
| **OpenCode** (tested with 1.19.6) | `provider.tinkling` in `~/.config/opencode/opencode.json`, with `npm` set to `@ai-sdk/openai-compatible` and `baseURL` set to `http://127.0.0.1:8080/v1` | `opencode -m tinkling/t-inkling-2-mini-prime` |
| **Hermes Agent** | `hermes model`, then choose "Custom endpoint" and enter the URL and model `t-inkling-2-mini-prime` | `hermes chat` |
| **OpenClaw** | custom provider in `~/.openclaw/openclaw.json` with `api` set to `openai-completions`, or `openclaw onboard` with `--custom-*` flags | restart the Gateway, then use `tinkling/t-inkling-2-mini-prime` |
| **Open WebUI, Continue, others** | OpenAI-compatible API at `http://127.0.0.1:8080/v1` | |

`--jinja` is required for tool calls. Ollama cannot load this model; point Ollama-based apps at the OpenAI endpoint
instead.

**Benchmark harness.** We used EvalScope 1.15.1 with [bench/run_eval.py](bench/run_eval.py). The server ran 4 slots ×
48K context with q8_0 KV and these sampling settings: temperature 0.6, top-p 1.0, 32K output cap, seed 20261214. The
exact commands are in [docs/HARNESSES.md](docs/HARNESSES.md#6-benchmark-harness-reproducing-our-scores).

An all-in-one launcher with `launch` and `connect` commands is planned ([roadmap](docs/ROADMAP.md)).

## Credits and licence

- **Inkling 2 Mini** by Thinking Machines Lab, Apache-2.0. Use is subject to Thinking Machines Lab's
  [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
- **T-Inkling2-Mini** ternary weights and the llama.cpp fork by TernaryNet, Apache-2.0 (llama.cpp itself is MIT).
- **Inkling 2 Mini Prime** LoRA by nokeep, Apache-2.0.
- **Distillation prompts** (v1.1) came from UltraChat 200k (MIT), GSM8K (MIT), MATH (MIT), Magicoder-OSS-Instruct-75K
  (MIT) and Glaive function calling v2 (Apache-2.0). The answers were generated by Prime.
- This repository's documents, scripts and benchmark data are under Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
  The model is a modified version of the works above: we merged weights and changed storage formats.

This is an independent community build. It is not affiliated with or endorsed by Thinking Machines Lab, TernaryNet or
nokeep.
