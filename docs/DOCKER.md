# Docker (NVIDIA)

Works on Linux, and on Windows through Docker Desktop with WSL2. You need the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on Linux; Docker Desktop on Windows includes GPU support.

## Build the image

This compiles the fork for GPUs from the GTX 16 / RTX 20 series up to the RTX 50 series. It takes 20-60 minutes.

```bash
git clone https://github.com/km6slf/T-Inkling-2-Mini-Prime && cd T-Inkling-2-Mini-Prime
docker build -t t-inkling-2-mini-prime -f docker/Dockerfile .
```

To build for your GPU only, which is faster, add `--build-arg CUDA_ARCHS=89` (RTX 40) or `=120` (RTX 50), and so on.

## Run

Put `T-Inkling-2-Mini-Prime.gguf` (and optionally `mmproj-Inkling-2-Mini-Q8_0.gguf`) in a folder, then:

```bash
docker run --gpus device=0 -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro t-inkling-2-mini-prime
```

Or use Compose:

```bash
MODELS_DIR=/path/to/models docker compose -f docker/compose.yaml up -d
```

Open http://127.0.0.1:8080.

## Settings

Set these as environment variables (`-e NAME=value`):

| Variable | Default | Meaning |
|---|---|---|
| `CTX` | 32768 | context length in tokens (64K: `65536`) |
| `SLOTS` | 1 | parallel requests (context is shared between them). With 4+ slots at temperature 0.6, n-gram decoding gives no gain ([BENCHMARKS](BENCHMARKS.md#n-gram-decoding-with-4-and-8-requests-at-once)) |
| `LOOPCD` | on | `off` to disable LoopCD (faster, lower scores) |
| `RAM_EXPERTS` | 0 | expert layers (0-24) to keep in system RAM for GPUs with less VRAM; see [MEMORY.md](MEMORY.md#quick-option-ram_experts) |
| `PROMPTS` | `gpu` up to 17 layers, else `cpu` | with `RAM_EXPERTS`: read prompts on the GPU (fast) or the CPU (less VRAM) |
| `KV` | `q8_0` | KV cache type; `q4_0` halves it (for 64K on 8 GB cards) |
| `THREADS` | half the cores, at most 16 | CPU threads, used when `RAM_EXPERTS` is above 0 |
| `SPEC` | ngram | n-gram speculative decoding: same output, faster on repetitive text (code edits, JSON, tool calls). `off` to disable |
| `MODEL` | /models/T-Inkling-2-Mini-Prime.gguf | model path inside the container |
| `MMPROJ` | /models/mmproj-Inkling-2-Mini-Q8_0.gguf | image adapter, used if present; `none` to disable |
| `API_KEY` | (none) | require this key; set it if you expose the port on your network |
| `EXTRA_ARGS` | (none) | extra llama-server flags, e.g. the RAM split from [MEMORY.md](MEMORY.md) |

Any arguments after the image name are also passed to llama-server.

If the model doesn't fit in VRAM, set `RAM_EXPERTS` (for example `-e RAM_EXPERTS=5` for a 10 GB card, or 17 for an 8 GB
card; for 64K on 8 GB add `-e KV=q4_0 -e CTX=65536`). Up to 17 layers, prompts are still read on the GPU, at hundreds
of tokens/s; `-e PROMPTS=cpu` trades that for less VRAM (prompts at about 10 tokens/s). See
[MEMORY.md](MEMORY.md#quick-option-ram_experts).

**Tested (16 Dec 2026):** the image builds from scratch in about 50 minutes for all six GPU architectures, at 6.4 GB.
It serves the model, image adapter and alias correctly, both with the weights in system RAM and fully on one GPU.
On an RTX 5060 Ti 16 GB with `CTX=32768` and the image adapter, it used 9.8 GB of VRAM and decoded at about 76 tokens/s.
