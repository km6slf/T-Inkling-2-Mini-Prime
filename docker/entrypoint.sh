#!/bin/bash
# Starts llama-server with the tested settings. Override with environment variables:
#   MODEL (default /models/T-Inkling-2-Mini-Prime.gguf), MMPROJ (default /models/mmproj-Inkling-2-Mini-Q8_0.gguf,
#   used if present; set MMPROJ=none to disable), CTX (32768), SLOTS (1), LOOPCD (on|off), SPEC (ngram|off: lossless
#   n-gram speculative decoding, on by default), API_KEY, EXTRA_ARGS.
#   Any arguments given to the container are passed to llama-server as well.
set -e
MODEL=${MODEL:-/models/T-Inkling-2-Mini-Prime.gguf}
MMPROJ=${MMPROJ:-/models/mmproj-Inkling-2-Mini-Q8_0.gguf}
[ -f "$MODEL" ] || { echo "Model not found: $MODEL (mount your model folder at /models)"; exit 1; }
ARGS=(-m "$MODEL" -ngl 99 -fa on -c "${CTX:-32768}" -np "${SLOTS:-1}" -ctk q8_0 -ctv q8_0 --jinja
      --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --alias t-inkling-2-mini-prime --host 0.0.0.0 --port 8080)
[ "${LOOPCD:-on}" = off ] && ARGS+=(--override-kv inkling2_loop.loopcd.mode=str:off)   # LoopCD is on in the release GGUF
[ "${SPEC:-ngram}" = ngram ] && ARGS+=(--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64)   # same output, faster on repetitive text
[ "$MMPROJ" != none ] && [ -f "$MMPROJ" ] && ARGS+=(--mmproj "$MMPROJ")
[ -n "$API_KEY" ] && ARGS+=(--api-key "$API_KEY")
exec llama-server "${ARGS[@]}" ${EXTRA_ARGS} "$@"
