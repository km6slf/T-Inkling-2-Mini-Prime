# Roadmap

## 1. Hugging Face release (v1.0 16 Dec 2026, v1.1 17 Dec 2026)

- https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime: the GGUF with LoopCD on by default, the image adapter, a model card and checksums.

## 2. Launcher

One command that does the setup for you.

**`launch`**
- **Detects your hardware:** GPUs with free VRAM, system RAM and CPU. It picks the matching runner build (CUDA, Metal
  or CPU).
- **Asks one question at a time, each with a matching flag:** context length, image support on or off, and whether to
  listen on this machine only or on the network (with a key).
  - Context options are 8K, 32K, 64K or 128K. For each one it shows the VRAM, RAM and estimated speed on your hardware,
    with a recommended default.
- **Places the model:**
  1. on one GPU if it fits, choosing the fastest card that fits;
  2. split across GPUs only if no single card fits;
  3. as a last resort, expert layers in system RAM, non-loop layers first.
- **Starts the server:** tested settings, LoopCD on. It opens the chat page and prints the API address.
- **Remembers your choices:** `--reconfigure` changes them.
- **First run:** it downloads and checks the model files.

**`connect openclaw | hermes | opencode`**
- **Prints the settings** each tool needs to use the local model: address, model name, context and vision.
- **`--write`** adds them to the tool's config and keeps a backup. **`--start`** starts the tool. It also works with
  a server on another machine.
- **Warns** if the server's context is below 64K, since agent prompts are large.

**Prebuilt runners** come from GitHub Actions builds of the fork for Linux CUDA, Windows CUDA, macOS Metal and CPU.

## 3. Model

- **Done in v1.1 (17 Dec 2026):** distilled expert scales, blended at 60%. Agent benchmarks for v1.0 and v1.1
  (v1.1: BFCL v4 79.5, tau2-bench 92.0). n-gram speculative decoding on by default, and a `RAM_EXPERTS` option
  for smaller GPUs.
- **Tuning the blend:** other blend ratios, separate ratios for experts and for norms/attention, and a different LoopCD
  weight, chosen on a held-out set of questions that are not in the reported benchmarks. A new version will be released
  only if it is clearly better.
