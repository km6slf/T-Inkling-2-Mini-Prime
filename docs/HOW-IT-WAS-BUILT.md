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

Next, we are training the expert scales against Prime's outputs (distillation, codes frozen), so the file format and
speed stay the same.
