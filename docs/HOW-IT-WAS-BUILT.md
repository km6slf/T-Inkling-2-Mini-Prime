# How it was built

1. **Start from T-Inkling2-Mini** (TernaryNet). The expert weights are stored in a rotated basis: gate/up as T3_1
   (ternary, 128-weight blocks with one fp16 scale) and down as P5_1 (5 levels). Attention is Q5_0.
2. **Take the Prime LoRA** (nokeep, rank 32, alpha 32, attention and expert targets). Rotate its expert part into the
   same basis as the ternary experts.
3. **Merge the attention LoRA** into the attention weights, `W += (alpha/r)·B·A`, and store the merged tensors as
   Q8_0 so the small change isn't rounded away. BF16 tensors stay BF16. Script: [tools/merge_attn_lora.py](../tools/merge_attn_lora.py).
   - A check with greedy decoding on three prompts: the merged model matched the runtime LoRA for 200, 92 and 57
     tokens. Without the LoRA, the match was 42, 0 and 12 tokens.
4. **Leave out the expert LoRA.** Re-rounding the merged experts to T3_1/P5_1 kept only about 1% of the change. Q4/Q5
   formats added more error than the change itself, and Q8_0 experts would make the file about 26 GB. Running the
   expert LoRA at runtime added only 1-2 points on GPQA and MMLU-Pro, which is within noise, and cost about 40% of the
   decode speed.
5. **Turn on LoopCD** (logits mode, weight 0.3) at runtime. It was the biggest single gain (+5 GPQA, +5.3 MMLU-Pro).

Things that did not work, for the record:

- Re-quantizing Prime's full weights to ternary (round-to-nearest with group scales): GPQA 61, MMLU-Pro 71.
- Layer-wise QAT of the experts against Prime: GPQA 58, MMLU-Pro 67.6.
- The DSpark draft head for speculative decoding: acceptance was only 40-75%, so it gave no speed-up.

## Version 1.1: distillation and blending

6. **Generate teacher data.** Prime (Q4_K_M) answered about 1,870 prompts, with thinking included: 2.2M tokens. We
   kept its top-64 log-probabilities for every generated token. The prompts came from UltraChat 200k, GSM8K, MATH,
   Magicoder-OSS-Instruct-75K and Glaive function calling v2. None come from the benchmark sets.
7. **Train against Prime with the ternary codes frozen.** The trainable parts were the fp16 scale of every expert
   block, a per-row scale, the RMSNorm gains and a rank-16 LoRA on attention. The loss was KL divergence to Prime's
   top-64 distribution. One epoch on one RTX 5060 Ti took about 6 hours. The KL on held-out data fell from 0.088 to
   0.068.
8. **Export to the same format.** The new block scales are written into the existing T3_1/P5_1 blocks, and the LoRA is
   merged into the Q8_0 attention weights. The file is the same size and runs at the same speed.
9. **Blend.** The fully trained model wrote shorter answers and lost GPQA points. We took v1.0's weights plus 60% of the
   trained change (a WiSE-FT style blend). This scored best on our benchmarks.
10. **Bake LoopCD** (logits, 0.3) into the file header, as in v1.0.

A second run that added 1,700 science and knowledge prompts and pulled the weights back toward v1.0 (an anchor
penalty) scored lower on GPQA and MMLU-Pro (80.0 and 75.7), so it was not used.
