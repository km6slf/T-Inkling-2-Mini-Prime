#!/bin/bash
# Run T-Inkling 2 Mini Prime with the tested settings.
# usage: scripts/run-linux.sh MODEL.gguf [CONTEXT] [extra llama-server args...]
# env: LLAMA_SERVER (path to the fork's llama-server; default ./build/bin/llama-server or llama-server on PATH),
#      LOOPCD (on|off; on is built into the release GGUF), MMPROJ (image adapter; default: mmproj-Inkling-2-Mini-Q8_0.gguf next to the model, if present), PORT (8080),
#      RAM_EXPERTS (0-24 expert layers in system RAM, default 0), PROMPTS (gpu|cpu: where prompts are read when
#   experts are in RAM; default gpu up to 17 layers, else cpu), KV (q8_0|q4_0 KV cache, default q8_0), THREADS (CPU threads when
#   experts are in RAM; default half the cores, at most 16), SPEC (ngram|off; lossless n-gram speculative decoding, on by default)
set -e
MODEL=${1:?usage: run-linux.sh MODEL.gguf [CONTEXT] [extra args]}; CTX=${2:-32768}; shift; [ $# -gt 0 ] && shift
SERVER=${LLAMA_SERVER:-$( [ -x ./build/bin/llama-server ] && echo ./build/bin/llama-server || command -v llama-server )}
[ -x "$SERVER" ] || { echo "llama-server from the TernaryNet fork not found; set LLAMA_SERVER"; exit 1; }
MMPROJ=${MMPROJ:-$(dirname "$MODEL")/mmproj-Inkling-2-Mini-Q8_0.gguf}
ARGS=(-m "$MODEL" -ngl 99 -fa on -c "$CTX" -np 1 -ctk "${KV:-q8_0}" -ctv "${KV:-q8_0}" --jinja
      --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --alias t-inkling-2-mini-prime --host 127.0.0.1 --port "${PORT:-8080}")
[ -f "$MMPROJ" ] && ARGS+=(--mmproj "$MMPROJ")
[ "${LOOPCD:-on}" = off ] && ARGS+=(--override-kv inkling2_loop.loopcd.mode=str:off)   # LoopCD is on in the release GGUF
# RAM_EXPERTS=N (0-24): move the expert weights of N layers to system RAM for GPUs with less VRAM. Non-loop layers
# (0-5, 18-23) go first; the loop layers (6-17) run three times per token, so they go last. See docs/MEMORY.md.
if [ "${RAM_EXPERTS:-0}" -gt 0 ]; then
  L=$(echo 0 1 2 3 4 5 18 19 20 21 22 23 6 7 8 9 10 11 12 13 14 15 16 17 | tr ' ' '\n' | head -n "$RAM_EXPERTS" | paste -sd'|')
  ARGS+=(-ot "blk\.($L)\.ffn_.*_exps\.weight=CPU")
  # PROMPTS=gpu (default up to 17 layers): llama.cpp copies the RAM experts to the GPU while it reads a prompt, so
  # prompts are read at hundreds of tokens/s, with -ub 256 and CUDA graphs off to keep the extra VRAM small.
  # PROMPTS=cpu (--no-op-offload): less VRAM, but prompts are read at about 10 tokens/s. Beyond 17 layers gpu saves
  # no more VRAM, so cpu is the default there. See docs/MEMORY.md.
  P=${PROMPTS:-$( [ "$RAM_EXPERTS" -le 17 ] && echo gpu || echo cpu )}
  if [ "$P" = gpu ]; then ARGS+=(-ub 256); export GGML_CUDA_DISABLE_GRAPHS=1; else ARGS+=(--no-op-offload); fi
  # Too many CPU threads slow the RAM experts down sharply when anything else uses the CPU: default to half the
  # cores, at most 16. THREADS overrides it.
  T=$(( $(nproc) / 2 )); [ "$T" -gt 16 ] && T=16; [ "$T" -lt 1 ] && T=1
  ARGS+=(-t "${THREADS:-$T}")
fi
[ "${SPEC:-ngram}" = ngram ] && ARGS+=(--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64)   # same output, faster on repetitive text
echo "Chat page: http://127.0.0.1:${PORT:-8080}   API: http://127.0.0.1:${PORT:-8080}/v1"
exec "$SERVER" "${ARGS[@]}" "$@"
