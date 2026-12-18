# Roadmap

## 1. Hugging Face release (v1.0 16 Dec 2026, v1.1 17 Dec 2026)

- **Done:** https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime: the GGUF with LoopCD on by default, the image
  adapter, a model card and checksums.

## 2. Launcher

One command that does the setup for you: [`tinkling.py`](../tinkling.py) (one Python file, standard library only).
See the [README](../README.md#quick-start-with-the-launcher).

**`launch`** (done; tested on Linux with an NVIDIA GPU and CPU only)
- **Detects your hardware:** GPUs with free VRAM, system RAM and CPU. It picks the matching runner build (CUDA, Metal
  or CPU). It honours `CUDA_VISIBLE_DEVICES` and `--gpu`.
- **Asks one question at a time, each with a matching flag:** context length (`--context`), image support
  (`--vision`), and whether to listen on this machine only or on the network with a key (`--listen`, `--api-key`).
  - Context options are 8K, 32K, 64K or 128K. For each one it shows the VRAM, RAM and estimated speed on your
    hardware, with a recommended default.
- **Places the model:**
  1. on one GPU if it fits, choosing the newest card that fits (at long context it tries a smaller batch, `-ub 256`,
     before splitting);
  2. split across GPUs only if no single card fits;
  3. as a last resort, expert layers in system RAM, non-loop layers first.
- **Starts the server:** tested settings, LoopCD on, n-gram decoding on (off when running on the CPU only, where
  it is slower). It opens the chat page and prints the API address.
- **Remembers your choices:** `--reconfigure` changes them.
- **First run:** it downloads the model files from Hugging Face and checks their SHA-256 (downloads resume if
  interrupted).

**`connect openclaw | hermes | opencode`** (done; tested with OpenCode 1.19.6, Hermes Agent 0.19.0 and OpenClaw
2026.12.15)
- **Prints the settings** each tool needs to use the local model: address, model name, context and vision, read from
  the running server.
- **`--write`** adds them to the tool's config and keeps a backup. **`--start`** starts the tool. `--url` works
  with a server on another machine.
- **Warns** if the server's context is below 64K, since agent prompts are large.

**Prebuilt runners** (workflow written, not yet run): [.github/workflows/runners.yml](../.github/workflows/runners.yml)
builds the fork for Linux CUDA, Windows CUDA, macOS Metal and CPU (Linux and Windows) and attaches the archives and
their checksums to the release `runner-<fork tag>`. The launcher downloads the one that matches your system.

**Still to do:**
- Test the launcher and the prebuilt runners on Windows and macOS.
- Test the split across two GPUs with this model (the launcher's speed estimate for it is not measured).

## 3. Model

- **Done in v1.1 (17 Dec 2026):** distilled expert scales, blended at 60%. Agent benchmarks for v1.0 and v1.1
  (v1.1: BFCL v4 79.5, tau2-bench 92.0). n-gram speculative decoding on by default, and a `RAM_EXPERTS` option
  for smaller GPUs.
- **Done (18 Dec 2026): tuning the blend.** Eight variants (blend 0.5, 0.7 and 0.8; experts weighted more than
  norms and attention, and the reverse; a soup of two training runs; LoopCD weight 0.2 and 0.4) were scored on a
  held-out set of 545 questions that are not in the reported benchmarks. All were within about 1.6 points of v1.1,
  which is within noise, so v1.1 stays the release. See [BENCHMARKS.md](BENCHMARKS.md#tuning-the-blend-held-out-set).
