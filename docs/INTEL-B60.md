# T-Inkling 2 Mini Prime v1.1 on an Intel Arc Pro B60

This version runs on an Intel Arc Pro B60 (24 GB) through Vulkan. It needs its own model file and our branch of
TernaryNet's llama.cpp fork. Stock llama.cpp, Ollama and LM Studio cannot load it.

| What | Where |
|---|---|
| Model: `T-Inkling-2-Mini-Prime-v1.1-B60.gguf` (15.27 GB) | [Hugging Face](https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime) |
| Image adapter (optional): `mmproj-Inkling-2-Mini-Q8_0.gguf` (346 MB) | same page |
| Code: tag `inkling-v1.1-b60` | [km6slf/llama.cpp](https://github.com/km6slf/llama.cpp/tree/inkling-v1.1-b60) |

**Why a separate file?** The main release stores the expert weights in ternary types that have no Vulkan kernels. This
file holds exactly the same weights and scales as Q4_0, which Vulkan can run. No weight was changed, but the file is
nearly twice the size. LoopCD, the decoding option of the model's loop layers, is on by default, as in the main release.

## You need

- Linux with a recent kernel and Mesa. We tested Ubuntu 26.04 with kernel 7.0.
- About 18 GB of free graphics memory for a 64K context with images.
- About 20 GB of free disk space.

## 1. Install the build tools

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates curl cmake ninja-build g++ glslc libvulkan-dev spirv-headers \
  mesa-vulkan-drivers vulkan-tools
vulkaninfo --summary | grep deviceName      # the B60 should be listed
```

If the card is missing, add yourself to the group that owns `/dev/dri/renderD128` (usually `render`) and sign in again.

## 2. Build the server

```bash
git clone --depth 1 --branch inkling-v1.1-b60 https://github.com/km6slf/llama.cpp
cd llama.cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build --target llama-server
```

## 3. Download the model

From the `llama.cpp` folder:

```bash
mkdir -p models
B=https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime/resolve/main
curl -L -C - -o models/T-Inkling-2-Mini-Prime-v1.1-B60.gguf $B/T-Inkling-2-Mini-Prime-v1.1-B60.gguf
curl -L -C - -o models/mmproj-Inkling-2-Mini-Q8_0.gguf $B/mmproj-Inkling-2-Mini-Q8_0.gguf
curl -L -o models/SHA256SUMS $B/SHA256SUMS
(cd models && sha256sum -c --ignore-missing SHA256SUMS)
```

## 4. Run it

```bash
build/bin/llama-server --list-devices       # find the B60, for example Vulkan0
build/bin/llama-server -m models/T-Inkling-2-Mini-Prime-v1.1-B60.gguf \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --device Vulkan0 -ngl 99 -fa on -c 65536 -ub 256 -np 1 --jinja \
  --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --alias t-inkling-2-mini-prime --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` to chat. Other apps can use the OpenAI-compatible API at `http://127.0.0.1:8080/v1`.
Leave out the `--mmproj` line if you don't need images.

- **Don't add `-ctk q8_0 -ctv q8_0`.** The other guides use a q8_0 cache, but on this card it cuts writing speed at 56K
  tokens by more than half. The default f16 cache is the right choice here.
- **For faster reading,** use `-ub 512` if nothing else needs the card. It uses about 2.4 GB more graphics memory.
- **To turn LoopCD off,** add `--override-kv inkling2_loop.loopcd.mode=str:off`. Writing rises from about 36 to 41
  tokens/s, but LoopCD scored about 5 points higher in our tests of v1.0.
- **To let other machines connect,** use `--host 0.0.0.0` and add `--api-key` with a key of your own.
- **Check it:**

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 times 23?"}]}'
```

## Speed

Arc Pro B60, LoopCD on, one request at a time:

| | `-ub 256` (the command above) | `-ub 512` |
|---|---|---|
| Reading a 2,048-token prompt | 459 tokens/s | 635 tokens/s |
| Writing | 36 tokens/s | not measured |
| Writing with 55K tokens in context | 24 tokens/s | not measured |
| Graphics memory, 64K context with images | about 18 GiB | about 20 GiB |

For comparison, an RTX 4070 writes about 90 tokens/s with the main release file.

## What we checked, and what we didn't

- All 180 of our operation tests match the CPU results.
- With LoopCD on in both, the most likely next word matched the main release on an NVIDIA card at 40 of 40 positions.
  Small rounding differences remain.
- It described a test picture correctly, and found a code hidden in 55K tokens of text.
- **Not tested:** the full benchmarks, LoRA adapters, Windows, and other Intel or AMD cards. The scores in the main
  README come from NVIDIA cards.
- The `tinkling.py` launcher and our Docker image do not support this version yet.

## How the file was made

[`tools/repack_b60.cpp`](../tools/repack_b60.cpp) converts the ternary (T3_1) and five-level (P5_1) weights to Q4_0 with
the same scales, and checks every weight. None of the 24.5 billion weights changed.
