# Linux install (NVIDIA)

Tested on Ubuntu with an RTX 5060 Ti 16 GB and an RTX 4070 12 GB.

**Easiest:** `python3 tinkling.py launch` downloads the model and a prebuilt runner and starts the server (see the
[README](../README.md#quick-start-with-the-launcher)). The steps below build the runner yourself; pass the result to the
launcher with `--server ./build/bin/llama-server` if you like.

## 1. Requirements

- NVIDIA driver and CUDA toolkit. Use 12.8 or newer for RTX 50-series cards; 12.4 or newer is fine for older cards.
- `git`, `cmake` (3.21+), `ninja-build`, `gcc`/`g++`.
- 10 GB of disk for the model and adapter, plus 2 GB for the build.

```bash
sudo apt install git cmake ninja-build build-essential
nvcc --version   # check that the CUDA toolkit is installed
```

## 2. Build the runner

```bash
git clone --branch inkling-v1.1-93375f4 --depth 1 https://github.com/TernaryNet/llama.cpp tinkling-llama.cpp
cd tinkling-llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
ninja -C build llama-server
```

The build takes 10-30 minutes. `native` builds for the GPUs in this machine. To build for other cards too, list
their architectures, for example `-DCMAKE_CUDA_ARCHITECTURES="75;86;89;120"`.

## 3. Get the model

Download both files from [Hugging Face](https://huggingface.co/km6slf/T-Inkling-2-Mini-Prime):

```bash
pip install -U huggingface_hub
hf download km6slf/T-Inkling-2-Mini-Prime --exclude "*B60*" --local-dir models      # skips the Intel version
cd models && sha256sum -c --ignore-missing SHA256SUMS
```

The files are:

- `T-Inkling-2-Mini-Prime.gguf` (8.0 GB)
- `mmproj-Inkling-2-Mini-Q8_0.gguf` (346 MB, optional, for images)

## 4. Run

```bash
scripts/run-linux.sh /path/to/T-Inkling-2-Mini-Prime.gguf
```

Or run it by hand:

```bash
./build/bin/llama-server -m T-Inkling-2-Mini-Prime.gguf --mmproj mmproj-Inkling-2-Mini-Q8_0.gguf \
  -ngl 99 -fa on -c 32768 -np 1 -ctk q8_0 -ctv q8_0 --jinja \
  --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --alias t-inkling-2-mini-prime --host 127.0.0.1 --port 8080 \
  --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

The last line turns on n-gram speculative decoding, which is optional and doesn't change the output.

Then open http://127.0.0.1:8080.

- **Several GPUs:** select one with `CUDA_VISIBLE_DEVICES=0`. Only split if the model does not fit on one card
  (see [MEMORY.md](MEMORY.md)).
- **Less than 12 GB of VRAM:** run `RAM_EXPERTS=5 scripts/run-linux.sh T-Inkling-2-Mini-Prime.gguf` (10 GB cards), or
  use 17 for 8 GB cards (add `KV=q4_0` for 64K) and 24 for smaller ones. See [MEMORY.md](MEMORY.md#quick-option-ram_experts) for the table.
- **CPU only:** build without `-DGGML_CUDA=ON` and use `-ngl 0 -t 8` (or your core count). We measured 4.2 tok/s
  with 8 threads on a Ryzen 9 9950X that was busy with other jobs, and prompt reading is slow. Leave out the
  `--spec-type ...` line: n-gram decoding was about 10% slower on the CPU.
- **LAN access:** use `--host 0.0.0.0 --api-key <key>` and allow the port in your firewall.
