#!/bin/bash
# Run T-Inkling 2 Mini Prime with the tested settings.
# usage: scripts/run-linux.sh MODEL.gguf [CONTEXT] [extra llama-server args...]
# env: LLAMA_SERVER (path to the fork's llama-server; default ./build/bin/llama-server or llama-server on PATH),
#      LOOPCD (on|off; on is built into the release GGUF), MMPROJ (image adapter; default: mmproj-Inkling-2-Mini-Q8_0.gguf next to the model, if present), PORT (8080),
#      SPEC (ngram|off; lossless n-gram speculative decoding, on by default)
set -e
MODEL=${1:?usage: run-linux.sh MODEL.gguf [CONTEXT] [extra args]}; CTX=${2:-32768}; shift; [ $# -gt 0 ] && shift
SERVER=${LLAMA_SERVER:-$( [ -x ./build/bin/llama-server ] && echo ./build/bin/llama-server || command -v llama-server )}
[ -x "$SERVER" ] || { echo "llama-server from the TernaryNet fork not found; set LLAMA_SERVER"; exit 1; }
MMPROJ=${MMPROJ:-$(dirname "$MODEL")/mmproj-Inkling-2-Mini-Q8_0.gguf}
ARGS=(-m "$MODEL" -ngl 99 -fa on -c "$CTX" -np 1 -ctk q8_0 -ctv q8_0 --jinja
      --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --alias t-inkling-2-mini-prime --host 127.0.0.1 --port "${PORT:-8080}")
[ -f "$MMPROJ" ] && ARGS+=(--mmproj "$MMPROJ")
[ "${LOOPCD:-on}" = off ] && ARGS+=(--override-kv inkling2_loop.loopcd.mode=str:off)   # LoopCD is on in the release GGUF
[ "${SPEC:-ngram}" = ngram ] && ARGS+=(--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64)   # same output, faster on repetitive text
echo "Chat page: http://127.0.0.1:${PORT:-8080}   API: http://127.0.0.1:${PORT:-8080}/v1"
exec "$SERVER" "${ARGS[@]}" "$@"
