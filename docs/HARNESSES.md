# Launching harnesses

How to run T-Inkling 2 Mini Prime under agent harnesses (OpenCode, Hermes Agent, OpenClaw) and under the benchmark
harness we used.

**The quick way:** the [launcher](../README.md#quick-start-with-the-launcher) starts the server and writes these
configs for you:

```bash
python tinkling.py launch --context 64k
python tinkling.py connect opencode --write     # or hermes / openclaw; --start also starts the tool
```

`connect` reads the address, model name, context and image support from the running server, keeps a backup of the
config file it changes, and warns if the context is below 64K. For a server on another machine add
`--url http://<server-ip>:8080/v1 --api-key <key>`. The sections below show what it writes.

## 1. Start the server for agents

Agent harnesses send large system prompts and tool lists, often 10-20K tokens. Use a 64K context and give the model a
fixed name with `--alias`:

```bash
llama-server -m T-Inkling-2-Mini-Prime.gguf --mmproj mmproj-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -fa on -c 65536 -np 1 -ctk q8_0 -ctv q8_0 --jinja \
  --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --alias t-inkling-2-mini-prime --host 127.0.0.1 --port 8080 \
  --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

- **`--jinja` is required for tool calls.** Without it, tool calls come back as plain text.
- **LoopCD is on by default** in the release GGUF, so no flag is needed.
- **The last line turns on n-gram speculative decoding.** It doesn't change the output and helps most with agents,
  which repeat a lot of text (tool calls, file edits). The Docker image and run scripts turn it on by default.
- **Docker:** use `-e CTX=65536`. The container already sets the alias.
- **Harness on another machine:** add `--host 0.0.0.0 --api-key <key>`, use `http://<server-ip>:8080/v1` below, and
  give the harness the key.
- **Several agents at once:** each slot gets `-c` divided by `-np`. For two agents use `-np 2 -c 131072`, which adds
  about 2 GB of VRAM.

Check that the server is up:

```bash
curl http://127.0.0.1:8080/v1/models
```

## 2. OpenCode

Tested with OpenCode 1.19.6: it reads this config, lists the model, and turns on tool calls and image input.

Add the provider to `~/.config/opencode/opencode.json`, or to `opencode.json` in a project:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "tinkling": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "T-Inkling (llama-server)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "t-inkling-2-mini-prime": {
          "name": "T-Inkling 2 Mini Prime",
          "tool_call": true,
          "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 65536, "output": 16384 }
        }
      }
    }
  }
}
```

Launch it:

```bash
opencode -m tinkling/t-inkling-2-mini-prime
# or one-shot:
opencode run -m tinkling/t-inkling-2-mini-prime "Explain what this repository does"
```

If the server needs a key, add `"apiKey": "{env:TINKLING_API_KEY}"` under `options`.

## 3. Hermes Agent

The documented route is the setup wizard:

```bash
hermes model          # choose "Custom endpoint"
#   base URL: http://127.0.0.1:8080/v1
#   API key:  any text (or your --api-key)
#   model:    t-inkling-2-mini-prime
hermes chat
```

The wizard writes `~/.hermes/config.yaml`. The result should look like this:

```yaml
model:
  provider: custom
  default: t-inkling-2-mini-prime
  base_url: http://127.0.0.1:8080/v1
  context_length: 65536
  supports_vision: true
```

Run `hermes config check` after editing it by hand. If the server needs a key, add `api_key: <key>` under `model`.
Without `supports_vision`, Hermes describes images with a separate tool instead of sending them to the model.

**Tested (18 Dec 2026)** with Hermes Agent 0.19.0 (installed with pip, no admin rights needed) and the config above,
written by `tinkling.py connect hermes --write`: a one-shot answer (`hermes chat -q ... -Q`), a terminal tool call that
created a file, and an image sent with `--image`, which the model described correctly.

## 4. OpenClaw

Add a custom provider to `~/.openclaw/openclaw.json` (JSON5), then restart the Gateway:

```json5
{
  agents: { defaults: { model: { primary: "tinkling/t-inkling-2-mini-prime" } } },
  models: {
    mode: "merge",
    providers: {
      tinkling: {
        baseUrl: "http://127.0.0.1:8080/v1",
        apiKey: "sk-local",                 // any text on loopback, or your --api-key
        api: "openai-completions",
        timeoutSeconds: 600,
        models: [{
          id: "t-inkling-2-mini-prime",
          name: "T-Inkling 2 Mini Prime",
          reasoning: true,                  // the model thinks before answering
          input: ["text", "image"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 65536,
          maxTokens: 16384,
        }],
      },
    },
  },
}
```

Or set it up without prompts:

```bash
openclaw onboard --non-interactive --accept-risk --skip-health \
  --auth-choice custom-api-key --custom-base-url "http://127.0.0.1:8080/v1" \
  --custom-provider-id tinkling --custom-compatibility openai \
  --custom-model-id "t-inkling-2-mini-prime" --custom-image-input
```

The onboard command has no context-window flag. Set `contextWindow` in the file afterwards.

Test it:

```bash
openclaw infer model run --gateway --model tinkling/t-inkling-2-mini-prime --prompt "Reply with exactly: pong" --json
```

**Tested (18 Dec 2026)** with OpenClaw 2026.12.15 (installed with npm into a user folder; it needs Node 24.16 or
newer) and the config above, written by `tinkling.py connect openclaw --write`: `openclaw config validate` accepts it,
and the embedded agent (`openclaw agent --local --agent main --message ...`) answered and ran an exec tool call that
created a file. We did not test the Gateway service or the `onboard` command. With `reasoning: false` OpenClaw warns
that the model emitted reasoning and hides it, so use `true`.

## 5. Other apps

Anything that speaks the OpenAI chat API works the same way: base URL `http://127.0.0.1:8080/v1`, model
`t-inkling-2-mini-prime`, any API key. That includes Open WebUI, Continue and LibreChat. Ollama cannot load this model;
point Ollama-based apps at the OpenAI endpoint instead.

## 6. Benchmark harness (reproducing our scores)

We used [EvalScope](https://github.com/modelscope/evalscope) 1.15.1 against `llama-server`, with
[bench/run_eval.py](../bench/run_eval.py).

```bash
pip install "evalscope[all]==1.15.1"

# server exactly as benchmarked: 4 slots x 48K, q8_0 KV, LoopCD on (built into the GGUF)
llama-server -m T-Inkling-2-Mini-Prime.gguf -ngl 99 -fa on -np 4 --no-kv-unified -c 196608 -b 512 -ub 128 \
  -ctk q8_0 -ctv q8_0 --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":0.9}' --jinja --alias bench --port 8080

for b in gpqa mmlupro ifeval aime lcb; do python bench/run_eval.py $b --url http://127.0.0.1:8080/v1; done
```

- **Settings:** temperature 0.6, top-p 1.0, 32,768-token output cap, seed 20261214, one sample per question.
- **Question counts:** GPQA Diamond 100, MMLU-Pro 210 (14 subjects × 15), IFEval 270, AIME 2026 30, LiveCodeBench v6
  50 (Feb-May 2025).
- **64K-cap row:** run the server with `-np 2` and pass `--max-tokens 65536 --par 2`.
- **Run time:** about 6-7 hours for all five on one RTX 5060 Ti 16 GB.
