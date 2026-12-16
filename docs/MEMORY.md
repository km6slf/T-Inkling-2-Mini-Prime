# Memory and GPU placement

## What takes the memory

| Part | Size |
|---|---|
| Expert weights (24 layers, about 0.25 GB each) | 6.05 GiB |
| Attention, embeddings, output head, router, loop weights | 1.4 GiB |
| KV cache (q8_0) | about 30 MB per 1K tokens of context, per slot |
| Image adapter (optional) | 0.35 GB |
| CUDA context and compute buffers | about 0.4-0.8 GB |

Context is cheap because 20 of the 24 layers use a 1,024-token sliding window.

## Measured VRAM

One slot, q8_0 KV cache, LoopCD on, text only.

| Context | VRAM |
|---|---|
| 8K | 7.9 GB |
| 32K | 8.7 GB |
| 64K | 9.6 GB |
| 4 slots × 48K | 12.8 GB |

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

Each expert layer moved to RAM costs about 3 ms per token on a Ryzen 9 9950X. For an 8 GB card, moving 4-5 non-loop
layers should fit at an estimated 35-40 tok/s. That figure is estimated, not measured.

**Always add `--no-op-offload` when experts are in RAM.** Without it, llama.cpp copies them back to the GPU while it
reads your prompt, which adds 1-4 GB of VRAM.
