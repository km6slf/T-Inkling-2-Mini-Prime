# T-Inkling 2 Mini Prime

A ternary build of **Inkling 2 Mini Prime** that fits on one consumer GPU. It is an **8.0 GB** GGUF that runs at about
**89 tokens/s on a single RTX 5060 Ti 16 GB**. **Version 1.1** averages 84.0 on our five-benchmark set, against 83.3
for Prime (17.8 GB as Q4_K_M). It is level with Prime on GPQA, ahead on MMLU-Pro, IFEval and LiveCodeBench, and
behind on AIME.

**Community:** questions, results and help on [Discord](https://discord.gg/weAmrTWFkW).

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
Vision works with the Inkling 2 Mini image adapter: it answered all 15 questions of our small check with charts,
printed text and shapes ([vision check](docs/BENCHMARKS.md#vision-check)).

> **Download:** [huggingface.co/km6slf/T-Inkling-2-Mini-Prime](https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime). It has the model (v1.1, 8.0 GB, LoopCD on by default), the image
> adapter and checksums. We tested on Linux with NVIDIA GPUs; the Windows steps have not been tested yet. The
> [launcher](#quick-start-with-the-launcher) downloads everything and starts the server with one command.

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
- **Agent and tool-calling benchmarks:** v1.1 scored **79.5% on BFCL** (Prime 77.2%, v1.0 77.7%) and **92.0% on
  tau2** (Prime 91.0%, v1.0 90.0%).

### v1.1 vs Inkling 2 Mini Prime Q4_K_M at a glance

| | **T-Inkling 2 Mini Prime v1.1** | **Inkling 2 Mini Prime Q4_K_M** |
|---|---|---|
| File size | **8.0 GB** | 17.8 GB |
| GPUs needed | **one** 16 GB card (12 GB at 64K; 8 GB with expert layers in RAM) | two cards in our tests (16 + 12 GB) |
| GPQA Diamond (100) | 84.0 | 84.0 |
| MMLU-Pro (210) | **81.4** | 80.0 |
| IFEval (270) | **93.3** | 90.0 |
| AIME 2026 (30) | 83.3 | **86.7** |
| LiveCodeBench v6 (50) | **78.0** | 76.0 |
| **Average of the five** | **84.0** | 83.3 |
| MMLU, 1,995 questions | 88.5 | **89.5** (published at full precision: 89.0) |
| BFCL v4 tool calling (556) | **79.5** | 77.2 |
| tau2-bench agent tasks (100) | **92.0** | 91.0 |
| Private agent-skills benchmark, OpenClaw-style harness (105 runs) | 93 | **96** |
| Same benchmark, [Freehand](https://github.com/microsoft/FreeHand) harness (105 runs) | **100** | 97 |

**How to read it:**
- **Most gaps are within noise.** Each test uses 30-556 questions, so a difference of 1-3 points could go either way.
- **Strengths:** v1.1 is at least as good at following instructions, tool calling and agent work. It is ahead on
  IFEval, BFCL and tau2-bench.
- **Weaknesses:** it is slightly behind on AIME (one problem of 30), on broad knowledge (MMLU, by 1 point) and on the
  private benchmark with the OpenClaw-style harness. About 2 of those 3 points came from a grading rule that counted
  a clarifying question as a failed action.
- **The private benchmark** is 35 real agent tasks (run a skill, plan, or refuse unsafe actions), 3 runs each, with
  simulated tools. It isn't published because the tasks contain personal data. Freehand's grading was adapted to its
  single bash tool, so compare its rows with each other, not with the OpenClaw-style rows.
- **Speed:** v1.1 decodes at about 89 tokens/s on one RTX 5060 Ti 16 GB. n-gram decoding adds up to about 30% on
  repetitive output. In our benchmark runs, with 4 requests sharing one GPU, the ternary build decoded faster per
  request than Prime split across two GPUs (39.4 vs 26.6 tok/s, with LoopCD off). Prime's speed for a single
  request was not measured.

**Bottom line:** for agent and tool use, v1.1 is at least as good as Prime Q4_K_M at less than half the memory.
Prime keeps a small edge on hard maths and raw knowledge, within noise at these sample sizes.

The full method, every run and the speeds are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Speed and memory

Measured with one request at a time, q8_0 KV cache and LoopCD on. The first three rows use v1.0 with `-ub 128` and no
speculative decoding. The `RAM_EXPERTS` rows use v1.1 with the run script's defaults and n-gram on, on an RTX 4070 with
a Ryzen 9 9950X; prompt speeds are for a prompt that fills about 90% of the context.

| Setup | VRAM | Decode |
|---|---|---|
| Whole model on GPU, 8K context | 7.9 GB | ~89 tok/s |
| Whole model on GPU, 32K context | 8.7 GB | 89 tok/s (RTX 5060 Ti 16 GB); 89-92 tok/s (RTX 4070 12 GB) |
| Whole model on GPU, 64K context | 9.6 GB | ~89 tok/s |
| 5 expert layers in system RAM (`RAM_EXPERTS=5`), 32K, images on | 8.1 GiB | 38 tok/s; prompts read at 980 tok/s |
| 12 expert layers in RAM (`RAM_EXPERTS=12`), 32K, images on | 7.6 GiB (+3 GB RAM) | 16 tok/s; prompts 630 tok/s |
| 17 expert layers in RAM (`RAM_EXPERTS=17`), 32K, images on | 6.4 GiB (+4.5 GB RAM) | 10 tok/s; prompts 490 tok/s |
| 17 expert layers in RAM, 64K, `KV=q4_0`, images on (8 GB cards, agents) | 7.3 GiB (+4.5 GB RAM) | 10 tok/s; prompts 460 tok/s |
| All experts in system RAM (`RAM_EXPERTS=24`), 32K | 3.4 GiB (+6.5 GB RAM) | 8 tok/s; prompts about 10 tok/s |
| Whole model on GPU, 128K context, full (v1.1, launcher settings) | 14.9 GiB peak | 54 tok/s with 120K tokens in context |
| CPU only, 8 threads, 8K context (v1.1) | none | 4.2 tok/s on a busy Ryzen 9 9950X |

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
and run scripts turn it on by default (`SPEC=off` or `-Spec off` turns it off). With 4 or 8 requests at once it still
adds 10-13% at temperature 0, but at temperature 0.6 it gains nothing and can cost up to 7%
([details](docs/BENCHMARKS.md#n-gram-decoding-with-4-and-8-requests-at-once)). The DSpark draft model that comes with
Inkling was slower on this build and is not used.

Context is cheap: only 4 of the 24 layers keep the full context; the rest use a 1,024-token window. With the default
batch size each extra 1K tokens adds about 50 MB of VRAM (KV cache and compute buffer). The full 128K context works: in
our test the model found three facts hidden in a 120K-token prompt, which it read in about 2 minutes ([long-context
results](docs/BENCHMARKS.md#long-context)). The image adapter adds about 0.4 GiB. **Smaller GPUs:** the run scripts and
Docker image take `RAM_EXPERTS=N` (Windows: `-RamExperts N`) to keep N expert layers in system RAM: 5 for a 10 GB
card, 17 for an 8 GB card (with `KV=q4_0` for the 64K that agent apps need). Up to 17 layers they still read prompts
on the GPU; with more, or with `PROMPTS=cpu`, prompts are read at about 10 tokens/s, far too slow for agents. The
launcher picks all of this for you. Full table: [docs/MEMORY.md](docs/MEMORY.md#quick-option-ram_experts); how to
split the model across GPUs: [docs/MEMORY.md](docs/MEMORY.md); 8 GB cards at 64K:
[details](docs/MEMORY.md#small-gpus-8-gb-at-64k).

## Quick start with the launcher

[`tinkling.py`](tinkling.py) is one Python file (3.9 or newer, no packages to install), written for Linux, Windows and
macOS.

```bash
python tinkling.py launch
```

- **It checks your hardware:** NVIDIA GPUs and their free VRAM, system RAM and CPU.
- **It asks three questions, one at a time:** context length, image support, and whether other machines may connect.
  For each context size (8K, 32K, 64K, 128K) it shows the VRAM, RAM and speed to expect on your machine, from our
  measurements, and recommends one. Every question has a flag (`--context 64k --vision on --listen local`), and
  `--yes` takes the defaults.
- **It places the model** on one GPU if it fits (the newest card that fits), splits it across GPUs only if no single
  card fits, and as a last resort moves expert layers to system RAM, non-loop layers first. On an 8 GB card it can
  still run 64K for agents: it keeps prompt reading on the GPU (a few hundred tokens/s) and, if needed, uses a q4_0
  KV cache (`--kv auto|q8|q4`). See [8 GB cards](docs/MEMORY.md#small-gpus-8-gb-at-64k).
- **On the first run it downloads** the model (and the image adapter) from Hugging Face and checks their SHA-256. It
  also downloads a prebuilt runner (the fork's `llama-server`) for your system from this repo's
  [releases](https://github.com/km6slf/T-Inkling-2-Mini-Prime/releases), built by GitHub Actions. Already have the
  files? Use `--model`, `--mmproj` and `--server`.
- **It starts the server** with our tested settings (LoopCD on; n-gram decoding on except CPU-only), opens the chat page
  and prints the API address. It remembers your answers; `--reconfigure` asks again. `--gpu 1` or `CUDA_VISIBLE_DEVICES`
  picks the GPU, and `--dry-run` prints the command without starting anything. Extra llama-server flags go after
  `--`, for example `python tinkling.py launch -- --no-op-offload`.

Then connect an agent harness:

```bash
python tinkling.py connect opencode            # print the settings
python tinkling.py connect opencode --write    # add them to ~/.config/opencode/opencode.json (keeps a backup)
python tinkling.py connect hermes --write --start
python tinkling.py connect openclaw --url http://192.168.1.20:8080/v1 --api-key KEY --write
```

`connect` reads the context and image support from the running server and warns if the context is below 64K.

The launcher was tested on Linux, on an NVIDIA GPU and on the CPU only (with a runner built with the release
workflow's settings), and `connect` was tested with OpenCode, Hermes Agent and OpenClaw. It has not been tested on
Windows or macOS yet (GitHub Actions runs its unit tests there), and the prebuilt Windows, macOS and Linux CUDA runners
have not been tried on real hardware.

## Quick start by hand

The model needs **TernaryNet's llama.cpp fork**
([TernaryNet/llama.cpp](https://github.com/TernaryNet/llama.cpp), tag `inkling-v1.1-93375f4`). Stock llama.cpp,
Ollama and LM Studio cannot load its ternary weight types. The fork has kernels for NVIDIA (CUDA), Apple (Metal) and
CPU. It has none for Vulkan or Intel GPUs; for an Intel Arc Pro B60, use [our Intel version](docs/INTEL-B60.md) instead.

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

## Running on an Intel Arc Pro B60

There is a separate version for the Intel Arc Pro B60 (24 GB), using Vulkan. It has its own model file,
`T-Inkling-2-Mini-Prime-v1.1-B60.gguf` (15.27 GB), with exactly the same weights in a format Vulkan can run, and LoopCD on by default like the main release. It writes
about 36 tokens/s and needs about 18 GB of graphics memory for a 64K context with images.

Install the build tools (Ubuntu 26.04), then build our branch of the fork:

```bash
sudo apt-get install -y git ca-certificates curl cmake ninja-build g++ glslc libvulkan-dev spirv-headers \
  mesa-vulkan-drivers vulkan-tools
git clone --depth 1 --branch inkling-v1.1-b60 https://github.com/km6slf/llama.cpp
cd llama.cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build --target llama-server
```

Download the model and image adapter, then start the server:

```bash
mkdir -p models
B=https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime/resolve/main
curl -L -C - -o models/T-Inkling-2-Mini-Prime-v1.1-B60.gguf $B/T-Inkling-2-Mini-Prime-v1.1-B60.gguf
curl -L -C - -o models/mmproj-Inkling-2-Mini-Q8_0.gguf $B/mmproj-Inkling-2-Mini-Q8_0.gguf
build/bin/llama-server -m models/T-Inkling-2-Mini-Prime-v1.1-B60.gguf \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --device Vulkan0 -ngl 99 -fa on -c 65536 -ub 256 -np 1 --jinja \
  --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --alias t-inkling-2-mini-prime --port 8080
```

Then open `http://127.0.0.1:8080`. Don't use a q8_0 cache on this card: it is much slower. The benchmark scores
on this page were measured on NVIDIA cards, not on the B60. Checks, speeds and limits:
[docs/INTEL-B60.md](docs/INTEL-B60.md).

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

Or let the launcher do it ([details](#quick-start-with-the-launcher)):

```bash
python tinkling.py launch --context 64k
python tinkling.py connect opencode --write     # or hermes, openclaw
```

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
