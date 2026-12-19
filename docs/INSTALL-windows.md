# Windows install (NVIDIA)

> These steps follow the fork's standard CMake build but **have not been tested on Windows yet**. Please open an issue
> if something fails. The Docker route (option B) uses the same Linux build we tested.

## Option 0: the launcher (untested on Windows)

Install [Python](https://www.python.org/downloads/) 3.9 or newer and a current NVIDIA driver, then in PowerShell:

```powershell
py tinkling.py launch
```

It downloads the model and a prebuilt Windows runner (built by GitHub Actions, with the CUDA 12.8 runtime included;
it needs NVIDIA driver 570 or newer) and starts the server. This is the easiest route: no compiler or CUDA Toolkit. Its unit tests run on Windows in GitHub Actions, but nobody has run it on a Windows PC with a
GPU yet. Please report how it goes.

On an 8 GB card, `py tinkling.py launch --context 64k` keeps some expert layers in system RAM but still reads prompts
on the GPU, so agents such as Hermes can use 64K. `--dry-run` shows the plan and command first.

## Option A: native build

1. Install:
   - [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with the "Desktop development with
     C++" workload;
   - [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), 12.8 or newer for RTX 50-series;
   - [Git](https://git-scm.com/download/win);
   - [CMake](https://cmake.org/download/) 3.21+.
2. Open the **x64 Native Tools Command Prompt for VS 2022** and build:

The fork calls `__builtin_popcountll` in `src/models/inkling2.cpp`, which Microsoft's compiler doesn't have, so the
build stops there with error C3861. Our release builds work around it with a small header that the compiler includes
first. After cloning, save these five lines as `msvc-compat.h` in the `tinkling-llama.cpp` folder (for example with
Notepad):

```c
#pragma once
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define __builtin_popcountll(x) ((int)__popcnt64((unsigned long long)(x)))
#endif
```

```bat
git clone --branch inkling-v1.1-93375f4 --depth 1 https://github.com/TernaryNet/llama.cpp tinkling-llama.cpp
cd tinkling-llama.cpp
rem create msvc-compat.h here (above), then:
set "CXXFLAGS=/FI%CD%\msvc-compat.h"
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release --target llama-server
```

3. Download the model files (see the README), then run in PowerShell:

```powershell
scripts\run-windows.ps1 -Model C:\models\T-Inkling-2-Mini-Prime.gguf
```

   On a GPU with less than 12 GB of VRAM, add `-RamExperts 5` (10 GB cards), 12 (8 GB cards) or 24 (smaller cards); see
   [MEMORY.md](MEMORY.md#quick-option-ram_experts). The script then reads prompts slowly (10.6 tokens/s with 18 layers in
   RAM at 64K), which is too slow for agents. For agents at 64K on an 8 GB card, use the launcher (option 0); see
   [MEMORY.md](MEMORY.md#small-gpus-8-gb-at-64k). n-gram decoding is on by default (`-Spec off` turns it off).

4. Open http://127.0.0.1:8080.

## Option B: WSL2 + Docker

1. Install a current NVIDIA Windows driver and
   [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) with the WSL2 backend. GPU support
   is built into WSL2 with recent drivers.
2. Follow [DOCKER.md](DOCKER.md) from a WSL2 shell or PowerShell.
