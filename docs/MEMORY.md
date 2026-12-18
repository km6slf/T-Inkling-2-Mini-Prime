# Memory and GPU placement

## What takes the memory

| Part | Size |
|---|---|
| Expert weights (24 layers, about 0.25 GB each) | 6.05 GiB |
| Attention, embeddings, output head, router, loop weights | 1.4 GiB |
| KV cache (q8_0) and compute buffer | about 50 MB per 1K tokens of context at the default batch size (`-ub 512`), about 30 MB at `-ub 128` |
| Image adapter (optional) | 0.35 GB file, 0.42 GiB of VRAM |
| CUDA context and compute buffers | about 0.4-0.8 GB |

Context is cheap because 20 of the 24 layers use a 1,024-token sliding window.

## Measured VRAM

**With the launcher's and run scripts' settings** (default batch size), one slot, q8_0 KV cache, LoopCD and n-gram
on, text only. RTX 5060 Ti 16 GB, v1.1, 18 Dec 2026. "Peak" is after reading a prompt that fills 94% of the context:
CUDA's memory pool grows while long prompts are read, so plan for the peak.

| Context | After loading | Peak, context full |
|---|---|---|
| 8K | 8,159 MiB (8.0 GiB) | 8,259 MiB (8.1 GiB) |
| 32K | 9,399 MiB (9.2 GiB) | 9,603 MiB (9.4 GiB) |
| 64K | 11,003 MiB (10.7 GiB) | 11,333 MiB (11.1 GiB) |
| 96K | 12,607 MiB (12.3 GiB) | 13,057 MiB (12.8 GiB) |
| 128K | 14,267 MiB (13.9 GiB) | 15,261 MiB (14.9 GiB) |
| 128K, `-ub 256` | 12,391 MiB (12.1 GiB) | 12,973 MiB (12.7 GiB) |
| 128K, `-ub 128` | 11,549 MiB (11.3 GiB) | 12,987 MiB (12.7 GiB) |
| 64K, `-ub 128` | 9,581 MiB (9.4 GiB) | 10,815 MiB (10.6 GiB) |

Add 0.42 GiB for the image adapter (measured at 32K and 128K). 128K with images peaks at about 15.3 GiB, which only
fits a 16 GB card with nothing else on it. A smaller batch (`-ub 256`) saves about 2 GiB at 128K and reads long
prompts about 15% more slowly (882 instead of 1,034 tokens/s at 120K); the launcher uses it only when the default
does not fit.

**Earlier v1.0 figures with `-ub 128`**, after loading, one slot unless noted:

| Context | VRAM |
|---|---|
| 8K | 7.9 GB |
| 32K | 8.7 GB |
| 64K | 9.6 GB |
| 4 slots × 48K | 12.8 GB |

## Quick option: `RAM_EXPERTS`

The run scripts and the Docker image take one setting for this: the number of expert layers (0-24) to keep in system
RAM. They choose the layers for you (non-loop layers first), add `--no-op-offload` and set a sensible CPU thread
count.

```bash
RAM_EXPERTS=5 scripts/run-linux.sh T-Inkling-2-Mini-Prime.gguf 32768                    # Linux
docker run ... -e RAM_EXPERTS=5 ...                                                      # Docker
scripts\run-windows.ps1 -Model C:\models\T-Inkling-2-Mini-Prime.gguf -RamExperts 5       # Windows
```

| `RAM_EXPERTS` | Run script and Docker | VRAM at 32K | Decode |
|---|---|---|---|
| 0 (default) | everything on the GPU | 9.4 GiB | 81 tok/s |
| 5 | layers 0-4 | 8.2 GiB | 38 tok/s |
| 12 | all non-loop layers (0-5, 18-23) | 6.5 GiB | 20 tok/s |
| 24 | all experts | 3.4 GiB | 8 tok/s |

Measured with v1.1 on an RTX 4070 12 GB and a Ryzen 9 9950X, with n-gram decoding on, the run script's defaults and no
image adapter. Other programs were using the CPU at the time, so an idle machine may be a little faster. Each layer
moved saves about 0.25 GiB of VRAM and adds about 3 ms per token. Reading the prompt (prefill) is also much slower
with experts in RAM: about 10-80 tokens/s instead of hundreds.

**Rough guide:**

| VRAM | Setting |
|---|---|
| 12 GB or more | 0 |
| 10 GB | 5 |
| 8 GB | 12 |
| 6 GB or less | 24 |

Add about 0.35 GB if you also load the image adapter, and about 30 MB per extra 1K tokens of context.

**CPU threads matter.** With experts in RAM, llama.cpp by default uses every core. If anything else is using the CPU,
that can make it 5-10 times slower: in one of our tests it dropped from 36 to 6 tok/s. The scripts therefore use half
the cores, at most 16. To choose yourself, set `THREADS` (Linux and Docker) or `-Threads` (Windows).

## Where to put the model

Use the first of these that fits:

1. **One GPU.** If the model plus your context fits on one card, use that card alone, even if you have several. Pick
   the fastest card that fits.
2. **Several GPUs.** If no single card fits, split across them with `-ts`, for example `-ts 60,40`. This is much faster
   than moving weights to system RAM.
3. **Expert layers in system RAM.** Keep the loop layers (6-17) on the GPU, because they run three times per token.
   Move the others first:

```bash
# experts of layers 0-5 and 18-23 to RAM (about 3 GB), loop layers stay on GPU
-ot 'blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.weight=CPU' --no-op-offload
```

| Experts in RAM | VRAM at 32K | Decode |
|---|---|---|
| none | 8.7 GB | 89 tok/s |
| 12 non-loop layers | 5.7 GB | 20 tok/s |
| all 24 layers | 2.5 GB | 8.7 tok/s |

These v1.0 figures were measured with `-ub 128`, which uses less VRAM than the run scripts' default batch size. Add
`-ub 128` (or `EXTRA_ARGS="-ub 128"` in Docker) to save about 0.7-1 GB more, at the cost of slower prompt reading.
Each expert layer moved to RAM costs about 3 ms per token on a Ryzen 9 9950X. If you set `-ot` by hand, also set
`-t` (see "CPU threads matter" above).

**Always add `--no-op-offload` when experts are in RAM.** Without it, llama.cpp copies them back to the GPU while it
reads your prompt, which adds 1-4 GB of VRAM.
