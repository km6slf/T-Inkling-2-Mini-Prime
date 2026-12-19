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
RAM. They choose the layers for you (non-loop layers first) and set a sensible CPU thread count. Up to 17 layers they
also keep prompt reading on the GPU (`-ub 256`, CUDA graphs off), so prompts are read at hundreds of tokens/s; above 17
they add `--no-op-offload` (least VRAM, but prompts are read at about 10 tokens/s; see "Op offload" below).
`PROMPTS=gpu|cpu` (Windows `-Prompts gpu|cpu`) overrides that, and `KV=q4_0` (Windows `-Kv q4_0`) halves the KV cache.

```bash
RAM_EXPERTS=5 scripts/run-linux.sh T-Inkling-2-Mini-Prime.gguf 32768                    # Linux
RAM_EXPERTS=17 KV=q4_0 scripts/run-linux.sh T-Inkling-2-Mini-Prime.gguf 65536            # 8 GB card, 64K for agents
docker run ... -e RAM_EXPERTS=5 ...                                                      # Docker
scripts\run-windows.ps1 -Model C:\models\T-Inkling-2-Mini-Prime.gguf -RamExperts 5       # Windows
```

| `RAM_EXPERTS` | Layers in RAM | Context | Peak VRAM | Reading a long prompt | Decode |
|---|---|---|---|---|---|
| 0 (default) | none | 32K | 9.4 GiB (text only) | about 1,000 tok/s or more | 81 tok/s |
| 5 | 0-4 | 32K | 8.1 GiB | 981 tok/s | 38 tok/s |
| 12 | all non-loop layers (0-5, 18-23) | 32K | 7.6 GiB | 626 tok/s | 16 tok/s |
| 17 | non-loop layers + 6-10 | 32K | 6.4 GiB | 494 tok/s | 10 tok/s |
| 17, `KV=q4_0` | the same | 64K | 7.3 GiB | 462 tok/s | 10 tok/s |
| 24 (`PROMPTS=cpu` by default) | all experts | 32K | 3.4 GiB (text only) | about 10 tok/s | 8 tok/s |

Measured with v1.1 and the updated run script (18 Dec 2026) on an RTX 4070 12 GB and a Ryzen 9 9950X, `THREADS=8`,
n-gram decoding on, the image adapter loaded (about 0.4 GiB less without it). "Peak" is after reading a prompt that
fills about 90% of the context (29K or 61K tokens); every run found all three facts hidden in it. The 0 and 24 rows
are earlier measurements without the image adapter. Other programs were using the CPU at the time, so an idle machine
may be a little faster. Beyond 17 layers, keeping prompt reading on the GPU saves no more VRAM, which is why the
scripts switch to `--no-op-offload` there.

**Rough guide:**

| VRAM | Setting |
|---|---|
| 12 GB or more | 0 |
| 10 GB | 5 |
| 8 GB | 17 (32K; for 64K add `KV=q4_0`) |
| 6 GB or less | 24 (prompts are read slowly) |

The figures include the image adapter; without it (`MMPROJ=none` in Docker, or no adapter file next to the model) you
save about 0.4 GiB.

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

**Op offload: fast prompts or less VRAM.** With experts in RAM, llama.cpp by default copies them to the GPU while it
reads a prompt ("op offload"). That costs VRAM but reads prompts on the GPU. `--no-op-offload` turns it off: it uses
less VRAM, but the prompt is then read on the CPU, at about 10 tokens/s. An agent's 60K-token prompt would take over
an hour and a half. The launcher, the run scripts and the Docker image keep op offload on (with `-ub 256` and CUDA
graphs off) up to 17 layers in RAM. Above that they use `--no-op-offload`, because op offload then saves no more VRAM.

## Small GPUs (8 GB) at 64K

Agent harnesses such as Hermes need 64K of context. On an 8 GB card the launcher keeps op offload on and, if needed,
uses a q4_0 KV cache and a smaller batch (`-ub 256`, then `-ub 128`, with CUDA graphs off).

Measured on an RTX 4070 12 GB standing in for an 8 GB card, with a Ryzen 9 9950X, `-t 8`, 64K context, a 55-61K-token
prompt with three hidden facts, n-gram decoding off and temperature 0. Peak VRAM is the model's own (another program's
395 MiB is taken off). Decode speed is with about 60K tokens in the context.

| KV cache | Batch | Images | Layers in RAM | Op offload | Peak VRAM | Prompt | Decode | Facts found |
|---|---|---|---|---|---|---|---|---|
| q8_0 | 512 | on | 18 | off | 6,890 MiB after loading | 10.6 tok/s | not measured | not measured |
| q8_0 | 512 | on | 18 | on | 8,868 MiB | 695 tok/s | 8.9 tok/s | 3/3 |
| q8_0 | 256 | off | 18 | on | 7,384 MiB | 441 tok/s | 8.8 tok/s | 3/3 |
| q4_0 | 256 | off | 18 | on | 6,752 MiB | 442 tok/s | 8.8 tok/s | 3/3 |
| q4_0 | 256 | off | 15 | on | 7,376 MiB | 509 tok/s | 11.3 tok/s | 3/3 |
| q4_0 | 256 | on | 16 | on | 7,502 MiB | 485 tok/s | 10.3 tok/s | 3/3 |
| q4_0 | 128 | on | 17 | on | 6,722 MiB | 272 tok/s | 9.5 tok/s | 3/3 |

The first row was stopped after 4K tokens of the prompt.

Two more runs went through the launcher itself (n-gram on, `-t 14`, a 55K-token prompt). q4_0 with `-ub 256`, images
and 19 layers in RAM peaked at 7,158 MiB, read the prompt at 440 tok/s and found 3/3. The launcher's final 64K plan for an 8 GB card with images (16 layers, q4_0, `-ub 128`, planned while told only 7.4 GiB
was free) peaked at 7,030 MiB, read the prompt at 289 tok/s, decoded at 16 tok/s at the start of a
conversation and found 3/3.

What we learned:

- **With op offload on, more than 17 layers in RAM saves no VRAM.** After loading, 17, 18, 19, 20, 21 and 24 layers
  used the same VRAM (64K, q4_0, text). Below that, each layer saves its weights: 213-304 MiB.
- **q4_0 KV cache** saves 632 MiB at 64K (about half that at 32K, not measured). It found all three facts in every
  run.
- **`-ub 128`** saves about 450 MiB more than `-ub 256` and reads prompts at about 270 tok/s instead of 440.
- **`-ub 512`** costs about 1 GiB more than `-ub 256` here and reads prompts about 1.6 times as fast.
- **Peak VRAM** was 250-280 MiB above the VRAM after loading in all of these runs.
- **`--no-op-offload`** saves much more: 4,846 MiB after loading with 18 layers in RAM (64K, q4_0, text) instead of
  6,472, and 3,236 MiB with all 24. The launcher falls back to it when nothing faster fits, as on 6 GB cards, and
  warns that prompts will be slow.

**What the launcher picks** (8 GB card with 7.4 GiB free, keeping 0.5 GiB spare):

| Context | Images | Plan |
|---|---|---|
| 32K | on | 16 layers in RAM, q8_0, `-ub 256` |
| 32K | off | 15 layers in RAM, q8_0, `-ub 256` |
| 64K | on | 16 layers in RAM, q4_0, `-ub 128` |
| 64K | off | 17 layers in RAM, q4_0, `-ub 256` |

`--kv q8` or `--kv q4` overrides the KV cache type. To trade fast prompts for less VRAM, add `-- --no-op-offload`
to the launch command. Cards with 12 GB or more usually fit the whole model at 64K, so nothing changes for them.
