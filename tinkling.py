#!/usr/bin/env python3
"""T-Inkling 2 Mini Prime launcher.

  python tinkling.py launch                 detect hardware, ask a few questions, download, start the server
  python tinkling.py launch --reconfigure   ask the questions again
  python tinkling.py connect opencode|hermes|openclaw [--write] [--start]
  python tinkling.py download               only download the model files and the runner

Python 3.9+ standard library only; works on Linux, Windows and macOS. Run `python tinkling.py launch -h` for flags.
Every question has a matching flag, so it can also run without questions (`--yes` takes the defaults).
"""
import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile

VERSION = "1.0"
REPO = "km6slf/T-Inkling-2-Mini-Prime"
MODEL_ALIAS = "t-inkling-2-mini-prime"
FORK_REF = "inkling-v1.1-93375f4"                 # TernaryNet/llama.cpp tag the runners are built from
RUNNER_TAG = "runner-" + FORK_REF                  # GitHub release of this repo that holds the prebuilt runners
HF_REVISION = "v1.1"
HF_BASE = os.environ.get("TINKLING_HF_BASE", f"https://huggingface.co/{REPO}/resolve/{HF_REVISION}")
RUNNER_BASE = os.environ.get("TINKLING_RUNNER_BASE", f"https://github.com/{REPO}/releases/download/{RUNNER_TAG}")

MODEL_FILE = "T-Inkling-2-Mini-Prime.gguf"
MMPROJ_FILE = "mmproj-Inkling-2-Mini-Q8_0.gguf"
FILES = {  # name: (size in bytes, sha256), the v1.1 release on Hugging Face
    MODEL_FILE: (8010132512, "e6b89c5ab7a090d2c93b5eb9718044d9eef25fdcee95dcd4ed19510afad0c7e4"),
    MMPROJ_FILE: (345910944, "233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb"),
}

# Expert layers in the order they move to system RAM: non-loop layers first, then the loop layers (6-17), which run
# three times per token.
RAM_LAYER_ORDER = [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23] + list(range(6, 18))
LOOP_LAYERS = set(range(6, 18))

# ---- measured numbers (docs/MEMORY.md, docs/BENCHMARKS.md); one slot, q8_0 KV, LoopCD on, default batch sizes ----
GIB = 1024 ** 3
# Peak VRAM (MiB) with the whole model on one GPU, text only, after filling 94% of the context. Measured with this
# launcher's settings on an RTX 5060 Ti 16 GB (18 Dec 2026). -ub 256 is used only when -ub 512 does not fit: it reads
# long prompts about 15% more slowly (the 64K point was measured with -ub 128, which needs no more than -ub 256).
PEAK_MIB = {512: {8192: 8259, 32768: 9603, 65536: 11333, 98304: 13057, 131072: 15261},
            256: {65536: 10815, 131072: 12973}}
UBATCHES = (512, 256)
VISION_GIB = 0.42            # image adapter (measured 434 MiB)
EXPERT_LAYER_GIB = 0.25      # VRAM saved per expert layer moved to RAM
GPU_TOKS = 89.0              # decode tok/s, whole model on one RTX 5060 Ti / RTX 4070, short context
MS_NONLOOP_LAYER_IN_RAM = 3.0   # extra ms per token for each non-loop expert layer in RAM (Ryzen 9 9950X)
MS_LOOP_LAYER_IN_RAM = 6.4      # loop layers run three times per token
CPU_TOKS_8T = 4.2            # decode tok/s, CPU only, 8 threads, Ryzen 9 9950X with other jobs running (18 Dec 2026)
SAFETY_GIB = 0.5             # VRAM kept free on each GPU
# Expert layers in RAM, as the launcher runs them: llama.cpp's op offload on (the experts are copied to the GPU while a
# prompt is read, so prompts are read at hundreds of tok/s instead of about 10), -ub 256 (128 if needed), CUDA graphs
# off. Measured on an RTX 4070 with a Ryzen 9 9950X, -t 8 (18 Dec 2026). In seven runs with a 55-61K-token prompt at
# 64K, peak VRAM was 250-280 MiB above the VRAM after loading, so other points were measured after loading, + 280:
#   peak MiB = RAM_PEAK_MIB[ctx] - expert weights of the layers in RAM (at most RAM_OP_MAX_LAYERS)
#              + images (VISION_GIB) - q4_0 saving - -ub 128 saving
# This was 0-40 MiB above every measured peak, never below. With op offload, moving more than 17 layers saved no VRAM
# (17, 18, 19, 20, 21 and 24 layers measured the same), so the launcher moves at most 17. 32K was measured with q8_0
# and -ub 256 only; other contexts are extrapolated.
EXPERT_LAYER_MIB = {0: 243, 1: 243, 2: 243, 3: 243, 4: 243, 5: 243, 6: 213, 7: 243, 8: 243, 9: 304, 10: 304,
                    11: 304, 12: 273, 13: 243, 14: 243, 15: 304, 16: 243, 17: 304, 18: 243, 19: 243, 20: 243,
                    21: 243, 22: 304, 23: 243}          # expert weights of each layer in the GGUF
RAM_PEAK_MIB = {32768: 10512, 65536: 11684}            # q8_0 KV, text, -ub 256, before subtracting the RAM layers
RAM_OP_MAX_LAYERS = 17
RAM_UB_SAVING_MIB = {256: 0, 128: 448}                 # -ub 128: 448 MiB less at 64K (15, 17, 20 layers measured)
KV_Q4_SAVING_GIB_64K = 632 / 1024   # q4_0 instead of q8_0 KV cache at 64K (measured at 17 and 18 layers); scales
#                                     with the context
RAM_PROMPT_TPS = {256: "440-510", 128: "about 270"}   # 55-61K-token prompts, 15-19 layers in RAM, Ryzen 9 9950X
CONTEXTS = [8192, 32768, 65536, 131072]
SPEC_ARGS = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48",
             "--spec-ngram-mod-n-max", "64"]
AGENT_MIN_CTX = 65536


def log(msg=""):
    print(msg, flush=True)


def warn(msg):
    print("Warning: " + msg, file=sys.stderr, flush=True)


class LauncherError(Exception):
    pass


# ------------------------------------------------------------------------------------------------ paths and config

def data_dir():
    if os.environ.get("TINKLING_HOME"):
        return os.environ["TINKLING_HOME"]
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "T-Inkling")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/T-Inkling")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "t-inkling")


def config_path():
    return os.path.join(data_dir(), "config.json")


def load_config():
    try:
        with open(config_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_config(cfg):
    os.makedirs(data_dir(), exist_ok=True)
    tmp = config_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    os.replace(tmp, config_path())


# ------------------------------------------------------------------------------------------------ hardware

class GPU:
    def __init__(self, index, uuid, name, total_mib, free_mib, cc=0.0, driver=""):
        self.index, self.uuid, self.name = index, uuid, name
        self.total_mib, self.free_mib, self.cc, self.driver = total_mib, free_mib, cc, driver

    @property
    def free_gib(self):
        return self.free_mib / 1024

    def __repr__(self):
        return f"GPU({self.index}, {self.name}, free {self.free_gib:.1f} GiB)"


def _num(s, default=0.0):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def parse_nvidia_smi(text):
    gpus = []
    for line in text.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5 or not p[0].isdigit():
            continue
        gpus.append(GPU(int(p[0]), p[1], p[2], _num(p[3]), _num(p[4]), _num(p[5]) if len(p) > 5 else 0.0,
                        p[6] if len(p) > 6 else ""))
    return gpus


def detect_nvidia(run=subprocess.run):
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        cand = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        exe = cand if os.path.exists(cand) else None
    if not exe:
        return []
    try:
        r = run([exe, "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap,driver_version",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    return parse_nvidia_smi(r.stdout)


def select_gpus(gpus, cuda_visible=None, gpu_flag=None):
    """Apply CUDA_VISIBLE_DEVICES and --gpu. Indices are nvidia-smi (PCI bus) indices; UUIDs also work."""
    def pick(spec, pool):
        out = []
        for tok in [t.strip() for t in str(spec).split(",") if t.strip()]:
            if tok.isdigit():
                m = [g for g in pool if g.index == int(tok)]
            else:
                m = [g for g in pool if g.uuid == tok or g.uuid.startswith(tok)]
            if not m:
                raise LauncherError(f"GPU '{tok}' not found (available: "
                                    + ", ".join(f"{g.index} {g.name}" for g in pool) + ")" if pool else
                                    f"GPU '{tok}' not found: no visible NVIDIA GPU")
            out += [g for g in m if g not in out]
        return out
    pool = list(gpus)
    if cuda_visible is not None:
        if cuda_visible.strip() in ("", "-1", "none", "NoDevFiles"):
            pool = []
        else:
            # entries that do not match (e.g. MIG ids) are ignored rather than fatal
            keep = []
            for tok in cuda_visible.split(","):
                try:
                    keep += [g for g in pick(tok, gpus) if g not in keep]
                except LauncherError:
                    pass
            pool = keep
    if gpu_flag not in (None, "", "auto"):
        if str(gpu_flag).lower() in ("none", "cpu"):
            return []
        pool = pick(gpu_flag, pool)
    return pool


def detect_ram():
    """(total, available) system RAM in bytes; (0, 0) if unknown."""
    try:
        if sys.platform.startswith("linux"):
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) * 1024
            return info.get("MemTotal", 0), info.get("MemAvailable", info.get("MemFree", 0))
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys, m.ullAvailPhys
        if sys.platform == "darwin":
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
            vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
            page = int(re.search(r"page size of (\d+)", vm).group(1)) if "page size of" in vm else 4096
            free = sum(int(m) for m in re.findall(r"Pages (?:free|inactive|speculative):\s+(\d+)", vm)) * page
            return total, free
    except Exception:  # noqa: BLE001 - detection must never crash the launcher
        pass
    return 0, 0


def detect_cpu():
    name = platform.processor() or platform.machine()
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        elif sys.platform == "darwin":
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip() or name
    except Exception:  # noqa: BLE001
        pass
    return name, os.cpu_count() or 1


def default_threads(cores):
    # Half the logical cores, at most 16: more threads slow RAM experts down sharply when the CPU is busy.
    return max(1, min(16, cores // 2))


class Hardware:
    def __init__(self, system, machine, gpus, ram_total, ram_avail, cpu_name, cores):
        self.system, self.machine, self.gpus = system, machine, gpus
        self.ram_total, self.ram_avail, self.cpu_name, self.cores = ram_total, ram_avail, cpu_name, cores

    @property
    def apple_silicon(self):
        return self.system == "Darwin" and self.machine in ("arm64", "aarch64")

    def backend(self):
        if self.apple_silicon:
            return "metal"
        return "cuda" if self.gpus else "cpu"


def detect_hardware(gpu_flag=None, run=subprocess.run):
    all_gpus = detect_nvidia(run)
    gpus = select_gpus(all_gpus, os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_flag)
    # For testing only: plan as if each selected GPU had at most this much free VRAM (MiB), e.g. 7578 to try an
    # 8 GB card's plan on a bigger card.
    cap = _num(os.environ.get("TINKLING_FREE_VRAM_MIB"), 0)
    if cap > 0:
        for g in gpus:
            g.free_mib = min(g.free_mib, cap)
    total, avail = detect_ram()
    name, cores = detect_cpu()
    return Hardware(platform.system(), platform.machine().lower(), gpus, total, avail, name, cores)


# ------------------------------------------------------------------------------------------------ memory model

def _interp(points, x):
    pts = sorted(points.items())
    if len(pts) == 1:
        return pts[0][1]
    i = 1
    while i < len(pts) - 1 and pts[i][0] < x:
        i += 1
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def kv_saving_gib(ctx, kv):
    return KV_Q4_SAVING_GIB_64K * ctx / 65536 if kv == "q4" else 0.0


def vram_full_gib(ctx, vision, ub=512, kv="q8"):
    """Peak VRAM in GiB with the whole model on one GPU and the context full."""
    mib = _interp(PEAK_MIB[512], ctx)
    if ub != 512 and ctx >= min(PEAK_MIB[ub]):
        mib = min(mib, _interp(PEAK_MIB[ub], ctx))
    return mib / 1024 + (VISION_GIB if vision else 0.0) - kv_saving_gib(ctx, kv)


def ram_weights_mib(layers):
    return sum(EXPERT_LAYER_MIB[l] for l in RAM_LAYER_ORDER[:layers])


def vram_ram_gib(ctx, vision, layers, kv="q8", ub=256):
    """Peak VRAM in GiB with `layers` expert layers in system RAM and op offload on (the launcher's fast setting)."""
    mib = _interp(RAM_PEAK_MIB, ctx) - ram_weights_mib(min(layers, RAM_OP_MAX_LAYERS)) - RAM_UB_SAVING_MIB[ub]
    return mib / 1024 + (VISION_GIB if vision else 0.0) - kv_saving_gib(ctx, kv)


def fewest_ram_layers(ctx, vision, avail_gib, kv="q8", ub=256):
    """The fewest expert layers in RAM (op offload on) that fit in avail_gib, or None."""
    for n in range(1, RAM_OP_MAX_LAYERS + 1):
        if vram_ram_gib(ctx, vision, n, kv, ub) <= avail_gib:
            return n
    return None


def ram_layers_toks(n):
    layers = RAM_LAYER_ORDER[:n]
    ms = 1000.0 / GPU_TOKS + sum(MS_LOOP_LAYER_IN_RAM if l in LOOP_LAYERS else MS_NONLOOP_LAYER_IN_RAM
                                 for l in layers)
    return 1000.0 / ms


class Plan:
    def __init__(self, kind, gpus=(), ram_layers=0, vram_gib=0.0, ram_gib=0.0, toks=0.0, measured=True,
                 tensor_split=None, note="", ub=512, kv="q8", op_offload=True):
        self.kind, self.gpus, self.ram_layers, self.ub = kind, list(gpus), ram_layers, ub
        self.vram_gib, self.ram_gib, self.toks, self.measured = vram_gib, ram_gib, toks, measured
        self.tensor_split, self.note, self.kv, self.op_offload = tensor_split, note, kv, op_offload

    def describe(self):
        kv = ", q4_0 KV cache" if self.kv == "q4" else ""
        if self.kind == "gpu":
            return f"one GPU ({self.gpus[0].name}, #{self.gpus[0].index})" + \
                (f", batch {self.ub} (slower prompt reading)" if self.ub != 512 else "") + kv
        if self.kind == "split":
            return "split over " + " + ".join(f"#{g.index}" for g in self.gpus) + kv
        if self.kind == "ram":
            return f"{self.ram_layers} expert layers in RAM, rest on #{self.gpus[0].index}" + kv + \
                (f", batch {self.ub}" if self.ub != 256 and self.op_offload else "") + \
                ("" if self.op_offload else ", --no-op-offload (slow prompt reading)")
        if self.kind == "metal":
            return "Apple GPU (unified memory)" + kv
        return "CPU only" + kv

    def speed(self):
        if self.toks <= 0:
            return "speed not measured"
        s = f"~{self.toks:.0f} tok/s" if self.toks >= 1 else "<1 tok/s"
        return s if self.measured else s + " (not measured)"


def plan_placement(hw, ctx, vision, threads=None, kv="auto"):
    """Use the first that fits: one GPU (newest architecture first), a split over GPUs, expert layers in system RAM,
    then the CPU. kv: 'q8' or 'q4' KV cache, or 'auto' (q8_0, except with many expert layers in RAM)."""
    kvf = "q4" if kv == "q4" else "q8"  # KV cache for every placement but RAM experts with kv auto
    need = vram_full_gib(ctx, vision, kv=kvf)
    if hw.backend() == "metal":
        budget = hw.ram_total / GIB * 0.65
        p = Plan("metal", vram_gib=need, ram_gib=need, toks=0, measured=False, kv=kvf)
        if need > budget:
            p.note = f"needs about {need:.1f} GiB of the {budget:.1f} GiB macOS lets the GPU use"
        return p
    gpus = sorted(hw.gpus, key=lambda g: (-g.cc, -g.free_mib, g.index))  # newest architecture first
    for ub in UBATCHES:  # a smaller micro-batch shrinks the compute buffer at long context
        n = vram_full_gib(ctx, vision, ub, kvf)
        for g in gpus:
            if g.free_gib - SAFETY_GIB >= n:
                return Plan("gpu", [g], vram_gib=n, ram_gib=1.0, toks=GPU_TOKS, ub=ub, kv=kvf)
    if len(gpus) > 1:
        by_free = sorted(gpus, key=lambda g: -g.free_mib)
        chosen = []
        for g in by_free:
            chosen.append(g)
            # each extra GPU holds its own compute buffers, about 0.4 GiB
            if sum(x.free_gib - SAFETY_GIB for x in chosen) >= need + 0.4 * (len(chosen) - 1) and len(chosen) > 1:
                total = sum(x.free_mib for x in chosen)
                ts = [round(100 * x.free_mib / total) for x in chosen]
                chosen_sorted = sorted(chosen, key=lambda x: x.index)
                ts = [ts[chosen.index(x)] for x in chosen_sorted]
                return Plan("split", chosen_sorted, vram_gib=need + 0.4 * (len(chosen) - 1), ram_gib=1.0,
                            toks=GPU_TOKS * 0.85, measured=False, tensor_split=ts, kv=kvf)
    if gpus:
        g = max(gpus, key=lambda x: (x.free_mib, x.cc))
        avail = g.free_gib - SAFETY_GIB
        # Fast (op offload on), in this order: q8_0 KV at -ub 256, q4_0 KV at -ub 256, then the same at -ub 128; the
        # fewest layers in RAM that fit. --kv q8 or q4 keeps to that type.
        kvs = ["q8", "q4"] if kv == "auto" else [kvf]
        for ub, k in [(ub, k) for ub in (256, 128) for k in kvs]:
            n = fewest_ram_layers(ctx, vision, avail, k, ub)
            if n is not None:
                ram = n * EXPERT_LAYER_GIB + 1.0
                p = Plan("ram", [g], ram_layers=n, vram_gib=vram_ram_gib(ctx, vision, n, k, ub), ram_gib=ram,
                         toks=ram_layers_toks(n), ub=ub, kv=k)
                if hw.ram_avail and ram * GIB > hw.ram_avail:
                    p.note = "not enough free system RAM"
                return p
        # Slow: --no-op-offload uses less VRAM (each layer saves its weights) but reads prompts at about 10 tok/s.
        n = 0
        while n < 24 and need - n * EXPERT_LAYER_GIB > avail:
            n += 1
        if need - n * EXPERT_LAYER_GIB <= avail:
            ram = n * EXPERT_LAYER_GIB + 1.0
            p = Plan("ram", [g], ram_layers=n, vram_gib=need - n * EXPERT_LAYER_GIB, ram_gib=ram,
                     toks=ram_layers_toks(n), kv=kvf, op_offload=False)
            p.note = "prompts are read slowly here (about 10 tok/s); a smaller context or --vision off may avoid that"
            if hw.ram_avail and ram * GIB > hw.ram_avail:
                p.note = "not enough free system RAM"
            return p
    t = threads or default_threads(hw.cores)
    # CPU only: the same weights and buffers, in system RAM. Speed was measured with 8 threads.
    p = Plan("cpu", vram_gib=0.0, ram_gib=need, toks=CPU_TOKS_8T * min(t, 8) / 8, measured=t >= 8, kv=kvf)
    if hw.ram_avail and p.ram_gib * GIB > hw.ram_avail:
        p.note = "not enough free system RAM"
    return p


def recommend_context(hw, vision, kv="auto"):
    """64K if it runs at full speed, else 32K, else 8K; a smaller batch or a split only if nothing else fits. With
    expert layers in RAM, 64K (what agents need) if it fits, else 32K: reading prompts is fast either way, and 64K
    costs only a few more layers in RAM or a q4_0 KV cache."""
    plans = {c: plan_placement(hw, c, vision, kv=kv) for c in CONTEXTS}
    for ok, ctxs in ((lambda p: p.kind in ("gpu", "metal") and p.ub == 512, (65536, 32768, 8192)),
                     (lambda p: p.kind == "gpu", (65536, 32768, 8192)),
                     (lambda p: p.kind == "split", (65536, 32768, 8192)),
                     (lambda p: p.kind == "ram", (AGENT_MIN_CTX, 32768))):
        for c in ctxs:
            if ok(plans[c]) and not plans[c].note:
                return c
    return 32768


# ------------------------------------------------------------------------------------------------ server command

def server_args(plan, ctx, vision, listen, port, model, mmproj, api_key=None, threads=None, spec=True, cores=None):
    kv = "q4_0" if getattr(plan, "kv", "q8") == "q4" else "q8_0"
    a = ["-m", model, "-fa", "on", "-c", str(ctx), "-np", "1", "-ctk", kv, "-ctv", kv, "--jinja",
         "--temp", "0.6", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0", "--alias", MODEL_ALIAS,
         "--host", "0.0.0.0" if listen == "network" else "127.0.0.1", "--port", str(port)]
    if plan.kind == "cpu":
        a += ["-ngl", "0", "-t", str(threads or default_threads(cores or os.cpu_count() or 1))]
    else:
        a += ["-ngl", "99"]
    if plan.ub != 512:
        a += ["-ub", str(plan.ub)]
    if plan.kind == "split":
        a += ["-ts", ",".join(str(x) for x in plan.tensor_split)]
    if plan.kind == "ram" and plan.ram_layers > 0:
        layers = "|".join(str(l) for l in RAM_LAYER_ORDER[:plan.ram_layers])
        # op offload stays on: the experts are copied to the GPU while a prompt is read (hundreds of tok/s instead of
        # ~10 with --no-op-offload). The planner uses --no-op-offload only when nothing else fits.
        a += ["-ot", rf"blk\.({layers})\.ffn_.*_exps\.weight=CPU"] + \
            ([] if getattr(plan, "op_offload", True) else ["--no-op-offload"]) + \
            ["-t", str(threads or default_threads(cores or os.cpu_count() or 1))]
    if vision and mmproj:
        a += ["--mmproj", mmproj]
    if spec:
        a += SPEC_ARGS
    if api_key:
        a += ["--api-key", api_key]
    return a


def server_env(plan, runner_dir=None, base=None):
    env = dict(os.environ if base is None else base)
    if plan.kind in ("gpu", "split", "ram"):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(g.uuid or str(g.index) for g in plan.gpus)
    elif plan.kind == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if plan.kind in ("gpu", "ram") and plan.ub != 512:
        # A tight fit (a smaller micro-batch was needed): CUDA graphs keep extra buffers, and on a 12 GB card at 64K
        # long agent runs still ran out of memory with -ub 256 alone. Without graphs they ran (local-browser-agent,
        # RTX 4070, 18 Dec 2026). Expert layers in RAM use -ub 256 or 128 and were measured without graphs. A value
        # the user set is kept.
        env.setdefault("GGML_CUDA_DISABLE_GRAPHS", "1")
    if runner_dir:
        var = {"linux": "LD_LIBRARY_PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(sys.platform, "PATH")
        env[var] = runner_dir + (os.pathsep + env[var] if env.get(var) else "")
    return env


# ------------------------------------------------------------------------------------------------ downloads

def http_open(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": f"t-inkling-launcher/{VERSION}", **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def sha256_file(path, progress=True, name=None):
    name = name or os.path.basename(path)
    h = hashlib.sha256()
    size = os.path.getsize(path)
    done, last = 0, 0.0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
            done += len(chunk)
            if progress and size > 64 << 20 and time.time() - last > 2:
                last = time.time()
                print(f"\r  checking {name}: {100 * done // size}%", end="", flush=True)
    if progress and size > 64 << 20:
        print(f"\r  checking {name}: done   ", flush=True)
    return h.hexdigest()


def download(url, dest, sha256=None, size=None, progress=True):
    """Download url to dest through dest.part, resuming a partial file, then check size and SHA-256."""
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if size and have > size:
        os.remove(part)
        have = 0
    if not (size and have == size):
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            resp = http_open(url, headers)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # already complete
                resp = None
            else:
                e.close()
                raise LauncherError(f"download failed: {url}: HTTP {e.code}") from e
        except (urllib.error.URLError, OSError) as e:
            raise LauncherError(f"download failed: {url}: {e}") from e
        if resp is not None:
            with resp:
                if have and resp.status != 206:  # server ignored the range: start again
                    have = 0
                total = size or (int(resp.headers.get("Content-Length", 0)) + have) or None
                mode = "ab" if have else "wb"
                done, last, t0 = have, 0.0, time.time()
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if progress and time.time() - last > 1:
                            last = time.time()
                            rate = (done - have) / max(1e-6, time.time() - t0) / 1e6
                            pct = f"{100 * done / total:5.1f}%" if total else f"{done / 1e6:.0f} MB"
                            print(f"\r  {os.path.basename(dest)}: {pct}  {rate:.1f} MB/s   ", end="", flush=True)
                if progress:
                    print(flush=True)
    got = os.path.getsize(part)
    if size and got != size:
        raise LauncherError(f"{os.path.basename(dest)}: got {got} bytes, expected {size}; run again to resume")
    if sha256:
        digest = sha256_file(part, progress, os.path.basename(dest))
        if digest.lower() != sha256.lower():
            os.remove(part)
            raise LauncherError(f"{os.path.basename(dest)}: SHA-256 mismatch (got {digest}); the file was deleted, "
                                "run again to download it again")
    os.replace(part, dest)
    return dest


def parse_sha256sums(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if m:
            out[os.path.basename(m.group(2))] = m.group(1).lower()
    return out


def check_disk(path, need_bytes):
    os.makedirs(path, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < need_bytes:
        raise LauncherError(f"not enough disk space in {path}: {free / 1e9:.1f} GB free, "
                            f"{need_bytes / 1e9:.1f} GB needed")


def verify_existing(path, name, cfg, progress=True):
    """Check a model file the user already has: size always, SHA-256 once (remembered in the config)."""
    size, sha = FILES[name]
    real = os.path.getsize(path)
    if real != size:
        raise LauncherError(f"{path} is {real} bytes, expected {size} for {name} (v1.1). Remove it or pass the "
                            "right file.")
    key = f"{os.path.abspath(path)}|{real}|{int(os.path.getmtime(path))}"
    if key in cfg.get("verified", []):
        return
    log(f"Checking {name} (once)...")
    digest = sha256_file(path, progress)
    if digest != sha:
        raise LauncherError(f"{path}: SHA-256 mismatch (got {digest}, expected {sha})")
    cfg.setdefault("verified", []).append(key)


def ensure_models(cfg, model_dir, vision, model=None, mmproj=None, progress=True):
    """Return (model_path, mmproj_path or None), downloading what is missing."""
    want = [(MODEL_FILE, model)] + ([(MMPROJ_FILE, mmproj)] if vision else [])
    paths = {}
    missing = []
    for name, given in want:
        p = given or os.path.join(model_dir, name)
        if given and not os.path.exists(given):
            raise LauncherError(f"file not found: {given}")
        if os.path.exists(p):
            verify_existing(p, name, cfg, progress)
            paths[name] = p
        else:
            missing.append((name, p))
    if missing:
        check_disk(model_dir, sum(FILES[n][0] for n, _ in missing) + (256 << 20))
        for name, p in missing:
            log(f"Downloading {name} ({FILES[name][0] / 1e9:.2f} GB) from Hugging Face...")
            download(f"{HF_BASE}/{name}", p, FILES[name][1], FILES[name][0], progress)
            cfg.setdefault("verified", []).append(f"{os.path.abspath(p)}|{os.path.getsize(p)}|"
                                                  f"{int(os.path.getmtime(p))}")
            paths[name] = p
    return paths[MODEL_FILE], paths.get(MMPROJ_FILE)


# ------------------------------------------------------------------------------------------------ runner

def runner_variant(system, machine, backend):
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    osn = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}.get(system)
    if osn is None:
        raise LauncherError(f"no prebuilt runner for {system}; build the fork yourself and pass --server")
    if osn == "macos":
        if arch != "arm64":
            raise LauncherError("no prebuilt runner for Intel Macs; build the fork yourself and pass --server")
        return "macos-arm64-metal"
    if arch != "x64":
        raise LauncherError(f"no prebuilt runner for {system} {machine}; build the fork yourself and pass --server")
    return f"{osn}-x64-{'cuda' if backend == 'cuda' else 'cpu'}"


def runner_asset(variant):
    return f"tinkling-runner-{FORK_REF}-{variant}" + (".zip" if variant.startswith("windows") else ".tar.gz")


def _safe_extract(archive, dest):
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                target = os.path.realpath(os.path.join(dest, n))
                if not target.startswith(os.path.realpath(dest) + os.sep) and target != os.path.realpath(dest):
                    raise LauncherError(f"unsafe path in {archive}: {n}")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                target = os.path.realpath(os.path.join(dest, m.name))
                if not target.startswith(os.path.realpath(dest) + os.sep) and target != os.path.realpath(dest):
                    raise LauncherError(f"unsafe path in {archive}: {m.name}")
                if m.issym() or m.islnk():
                    link = os.path.realpath(os.path.join(os.path.dirname(target), m.linkname))
                    if not link.startswith(os.path.realpath(dest) + os.sep):
                        raise LauncherError(f"unsafe link in {archive}: {m.name}")
            if hasattr(tarfile, "data_filter"):
                t.extractall(dest, filter="data")
            else:
                t.extractall(dest)


def find_server_in(path):
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    for root, _, files in os.walk(path):
        if exe in files:
            return os.path.join(root, exe)
    return None


def ensure_runner(variant, progress=True):
    """Download and unpack the prebuilt runner for this machine; return the llama-server path."""
    dest = os.path.join(data_dir(), "runner", RUNNER_TAG, variant)
    found = find_server_in(dest) if os.path.isdir(dest) else None
    if found:
        return found
    asset = runner_asset(variant)
    log(f"Downloading the runner ({asset}) from GitHub...")
    try:
        with http_open(f"{RUNNER_BASE}/SHA256SUMS") as r:
            sums = parse_sha256sums(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError) as e:
        if isinstance(e, urllib.error.HTTPError):
            e.close()
        raise LauncherError(f"could not get the runner checksums from {RUNNER_BASE}: {e}. Build the fork yourself "
                            "(docs/INSTALL-linux.md, docs/INSTALL-windows.md) and pass --server PATH") from e
    if asset not in sums:
        raise LauncherError(f"no runner '{asset}' in release {RUNNER_TAG}; build the fork and pass --server PATH")
    tmp_dir = os.path.join(data_dir(), "runner", "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    archive = os.path.join(tmp_dir, asset)
    download(f"{RUNNER_BASE}/{asset}", archive, sums[asset], None, progress)
    staging = dest + ".new"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    _safe_extract(archive, staging)
    os.remove(archive)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(staging, dest)
    exe = find_server_in(dest)
    if not exe:
        raise LauncherError(f"llama-server not found in {asset}")
    if sys.platform != "win32":
        os.chmod(exe, 0o755)
    return exe


def resolve_server(args, cfg, hw, progress=True):
    """--server, then LLAMA_SERVER, then the saved path, then a downloaded runner."""
    for cand, src in ((args.server, "--server"), (os.environ.get("LLAMA_SERVER"), "LLAMA_SERVER"),
                      (cfg.get("server"), "saved setting")):
        if cand:
            if os.path.isfile(cand):
                return cand, os.path.dirname(os.path.abspath(cand))
            if src != "saved setting":
                raise LauncherError(f"{src}: {cand} not found")
    variant = runner_variant(hw.system, hw.machine, hw.backend())
    exe = ensure_runner(variant, progress)
    return exe, os.path.dirname(exe)


# ------------------------------------------------------------------------------------------------ questions

def parse_context(v):
    s = str(v).strip().lower()
    m = re.fullmatch(r"(\d+)\s*k", s)
    if m:
        return int(m.group(1)) * 1024
    if s.isdigit():
        return int(s)
    raise argparse.ArgumentTypeError(f"bad context '{v}': use 8k, 32k, 64k, 128k or a number of tokens")


def ask(question, options, default, flag, interactive, input_fn=input):
    """One question; options is a list of (value, label). Returns the chosen value."""
    if not interactive:
        return default
    if default not in [v for v, _ in options]:
        options = [(default, f"{default} (current)")] + list(options)
    log("")
    log(question + f"   (flag: {flag})")
    for i, (val, label) in enumerate(options, 1):
        log(f"  {i}) {label}" + ("   <- recommended" if val == default else ""))
    di = [v for v, _ in options].index(default) + 1
    while True:
        try:
            ans = input_fn(f"Choose 1-{len(options)} [{di}]: ").strip()
        except EOFError:
            return default
        if not ans:
            return default
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            return options[int(ans) - 1][0]
        log("Please type a number from the list.")


def fmt_ctx(c):
    return f"{c // 1024}K"


def context_table(hw, vision, kv="auto"):
    rows = []
    for c in CONTEXTS:
        p = plan_placement(hw, c, vision, kv=kv)
        vram = f"{p.vram_gib:4.1f} GiB" if p.kind not in ("cpu",) else "   -    "
        rows.append((c, f"{fmt_ctx(c):>4}  VRAM {vram}  RAM {p.ram_gib:4.1f} GiB  {p.speed():<26} {p.describe()}"
                        + (f"  [{p.note}]" if p.note else "")))
    return rows


def print_hardware(hw):
    log(f"T-Inkling 2 Mini Prime launcher {VERSION}")
    log(f"System: {hw.system} {hw.machine}, CPU: {hw.cpu_name} ({hw.cores} threads), "
        f"RAM: {hw.ram_total / GIB:.0f} GiB ({hw.ram_avail / GIB:.0f} GiB free)")
    if hw.gpus:
        for g in hw.gpus:
            log(f"GPU #{g.index}: {g.name}, {g.total_mib / 1024:.1f} GiB, {g.free_gib:.1f} GiB free")
    elif hw.apple_silicon:
        log("GPU: Apple silicon (Metal), unified memory")
    else:
        log("GPU: no NVIDIA GPU found; running on the CPU (slow)")


# ------------------------------------------------------------------------------------------------ launch

def port_free(port):
    """True if nothing accepts connections on the port (a connect test, so sockets in TIME_WAIT don't count)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_health(proc, port, timeout=900, key=None):
    t0 = time.time()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with http_open(f"http://127.0.0.1:{port}/health", headers, timeout=5) as r:
                if r.status == 200:
                    return True
        except urllib.error.HTTPError as e:
            e.close()
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    return False


def cmd_launch(args):
    cfg = load_config()
    interactive = (not args.yes) and sys.stdin.isatty()
    first = "context" not in cfg
    asking = interactive and (first or args.reconfigure)
    gpu_flag = args.gpu if args.gpu is not None else cfg.get("gpu")
    hw = detect_hardware(gpu_flag)
    print_hardware(hw)
    if not (first or args.reconfigure):
        log("Using your saved choices (launch --reconfigure to change them).")

    kv_choice = args.kv or cfg.get("kv", "auto")
    # 1. context
    vision_guess = args.vision != "off" and cfg.get("vision", True)
    if args.context:
        ctx = args.context
    elif cfg.get("context") and not args.reconfigure:
        ctx = cfg["context"]
    else:
        rows = context_table(hw, vision_guess, kv_choice)
        rec = recommend_context(hw, vision_guess, kv_choice)
        if not asking:
            ctx = cfg.get("context", rec)
        else:
            log("\nContext is how much text the model sees at once. Agents need 64K. Estimates for this machine"
                + (" (with the image adapter)" if vision_guess else "") + ". Speeds are for the start of a "
                "conversation: with 90-120K tokens in the context, decoding on one GPU drops to about 54 tok/s.")
            ctx = ask("Context length?", rows, cfg.get("context", rec) if not first else rec,
                      "--context 8k|32k|64k|128k", True, args.input_fn)
    # 2. vision
    if args.vision:
        vision = args.vision == "on"
    elif "vision" in cfg and not args.reconfigure:
        vision = cfg["vision"]
    else:
        vision = ask("Image support (the image adapter adds about 0.4 GiB)?", [(True, "on"), (False, "off")],
                     cfg.get("vision", True), "--vision on|off", asking, args.input_fn)
    # 3. listen
    if args.listen:
        listen = args.listen
    elif "listen" in cfg and not args.reconfigure:
        listen = cfg["listen"]
    else:
        listen = ask("Who can use the server?", [("local", "this machine only (127.0.0.1)"),
                                                 ("network", "other machines on the network (needs an API key)")],
                     cfg.get("listen", "local"), "--listen local|network", asking, args.input_fn)
    api_key = args.api_key or cfg.get("api_key")
    if listen == "network" and not api_key:
        api_key = "tk-" + secrets.token_urlsafe(24)
        log(f"Created an API key for network use: {api_key}")
    port = args.port or cfg.get("port", 8080)
    spec_choice = args.spec or cfg.get("spec", "auto")

    threads = args.threads or cfg.get("threads")
    plan = plan_placement(hw, ctx, vision, threads, kv_choice)
    # n-gram decoding: on by default, but off on the CPU only, where it measured about 10% slower
    spec = spec_choice == "ngram" or (spec_choice == "auto" and plan.kind != "cpu")
    log("")
    mem = f"RAM ~{plan.ram_gib:.1f} GiB" if plan.kind == "cpu" else f"VRAM ~{plan.vram_gib:.1f} GiB"
    log(f"Plan: {fmt_ctx(ctx)} context, images {'on' if vision else 'off'}, {plan.describe()}; {mem}, "
        f"{plan.speed()}.")
    if plan.note:
        warn(plan.note)
    if plan.kind == "ram":
        log("The model does not fit on one GPU at this context, so some expert layers run from system RAM. "
            "A smaller context may fit fully."
            + (f" Prompts are read on the GPU: {RAM_PROMPT_TPS.get(plan.ub, 'a few hundred')} tok/s for a 55-61K-token "
               "prompt in our tests (RTX 4070, Ryzen 9 9950X)." if plan.op_offload else ""))
        if plan.kv == "q4" and kv_choice == "auto":
            log("A q4_0 KV cache keeps more layers on the GPU (--kv q8 for q8_0).")
    if ctx < AGENT_MIN_CTX:
        log(f"Note: agent harnesses need 64K context; you chose {fmt_ctx(ctx)}.")

    cfg.update({"context": ctx, "vision": vision, "listen": listen, "port": port, "spec": spec_choice,
                "kv": kv_choice})
    if api_key:
        cfg["api_key"] = api_key
    if args.gpu is not None:
        cfg["gpu"] = args.gpu
    if args.threads:
        cfg["threads"] = args.threads
    if args.model:
        cfg["model"] = os.path.abspath(args.model)
    if args.mmproj:
        cfg["mmproj"] = os.path.abspath(args.mmproj)
    if args.model_dir:
        cfg["model_dir"] = os.path.abspath(args.model_dir)
    if args.server:
        cfg["server"] = os.path.abspath(args.server)

    model_dir = cfg.get("model_dir") or os.path.join(data_dir(), "models")
    if args.dry_run:
        model = cfg.get("model") or os.path.join(model_dir, MODEL_FILE)
        mmproj = (cfg.get("mmproj") or os.path.join(model_dir, MMPROJ_FILE)) if vision else None
        server = args.server or os.environ.get("LLAMA_SERVER") or cfg.get("server") or "llama-server"
        a = server_args(plan, ctx, vision, listen, port, model, mmproj, api_key, threads, spec, hw.cores)
        env = server_env(plan, None, {})
        envs = " ".join(f"{k}={v}" for k, v in sorted(env.items()))
        log("\nCommand (dry run, nothing started):")
        log((envs + " " if envs else "") + " ".join(_q(x) for x in [server] + a + args.extra))
        save_config(cfg)
        return 0

    model, mmproj = ensure_models(cfg, model_dir, vision, cfg.get("model"), cfg.get("mmproj"))
    save_config(cfg)
    server, runner_dir = resolve_server(args, cfg, hw)
    if not port_free(port):
        raise LauncherError(f"port {port} is in use; pick another with --port")
    a = server_args(plan, ctx, vision, listen, port, model, mmproj, api_key, threads, spec, hw.cores)
    env = server_env(plan, runner_dir)
    log("Starting: " + " ".join(_q(x) for x in [server] + a + args.extra))
    logf = open(os.path.join(data_dir(), "server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen([server] + a + args.extra, env=env, stdout=logf, stderr=subprocess.STDOUT)
    state = {"pid": proc.pid, "port": port, "context": ctx, "vision": vision, "listen": listen}
    with open(os.path.join(data_dir(), "server.json"), "w", encoding="utf-8") as f:
        json.dump(state, f)
    log(f"Loading the model (log: {logf.name})...")
    try:
        if not wait_health(proc, port, key=api_key):
            logf.flush()
            tail = read_text(logf.name)[-2000:]
            proc.poll() is None and proc.terminate()
            raise LauncherError("the server did not start. Last lines of the log:\n" + tail)
        url = f"http://127.0.0.1:{port}"
        log("")
        log(f"Ready. Chat page: {url}   API: {url}/v1   model: {MODEL_ALIAS}")
        if listen == "network":
            log(f"Other machines: http://<this-machine-ip>:{port}/v1 with API key {api_key}")
        log("Connect an agent: python tinkling.py connect opencode|hermes|openclaw --write")
        log("Press Ctrl+C to stop the server.")
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass
        if args.exit_when_ready:
            proc.terminate()
            proc.wait(30)
            return 0
        return proc.wait()
    except KeyboardInterrupt:
        log("\nStopping the server...")
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0
    finally:
        logf.close()


def _q(s):
    s = str(s)
    return s if re.fullmatch(r"[\w@%+=:,./\\-]+", s) else "'" + s.replace("'", "'\\''") + "'"


def cmd_download(args):
    cfg = load_config()
    hw = detect_hardware(args.gpu if args.gpu is not None else cfg.get("gpu"))
    model_dir = args.model_dir or cfg.get("model_dir") or os.path.join(data_dir(), "models")
    m, mp = ensure_models(cfg, model_dir, args.vision != "off", args.model, args.mmproj)
    save_config(cfg)
    log(f"Model: {m}" + (f"\nImage adapter: {mp}" if mp else ""))
    if not args.no_runner:
        exe, _ = resolve_server(args, cfg, hw)
        log(f"Runner: {exe}")
    return 0


# ------------------------------------------------------------------------------------------------ connect

class ServerInfo:
    def __init__(self, base_url, model, ctx, vision, api_key, reachable):
        self.base_url, self.model, self.ctx, self.vision = base_url, model, ctx, vision
        self.api_key, self.reachable = api_key, reachable


def probe_server(base_url, api_key=None, fallback=None):
    fallback = fallback or {}
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    model, ctx, vision, ok = MODEL_ALIAS, fallback.get("context"), fallback.get("vision"), False
    try:
        with http_open(root + "/v1/models", headers, timeout=10) as r:
            data = json.load(r).get("data") or []
            if data:
                model = data[0].get("id", model)
        ok = True
        with http_open(root + "/props", headers, timeout=10) as r:
            props = json.load(r)
            ctx = (props.get("default_generation_settings") or {}).get("n_ctx", ctx)
            vision = (props.get("modalities") or {}).get("vision", vision)
    except urllib.error.HTTPError as e:
        e.close()
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return ServerInfo(root + "/v1", model, ctx, bool(vision), api_key, ok)


def opencode_path():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "opencode", "opencode.json")


def hermes_path():
    return os.path.join(os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes"),
                        "config.yaml")


def openclaw_path():
    if os.environ.get("OPENCLAW_CONFIG_PATH"):
        return os.environ["OPENCLAW_CONFIG_PATH"]
    return os.path.join(os.environ.get("OPENCLAW_STATE_DIR") or os.path.join(os.path.expanduser("~"), ".openclaw"),
                        "openclaw.json")


def opencode_provider(info):
    ctx = info.ctx or AGENT_MIN_CTX
    model = {"name": "T-Inkling 2 Mini Prime", "tool_call": True, "attachment": info.vision,
             "modalities": {"input": ["text", "image"] if info.vision else ["text"], "output": ["text"]},
             "limit": {"context": ctx, "output": min(16384, ctx // 4)}}
    opts = {"baseURL": info.base_url}
    if info.api_key:
        opts["apiKey"] = info.api_key
    return {"npm": "@ai-sdk/openai-compatible", "name": "T-Inkling (llama-server)", "options": opts,
            "models": {info.model: model}}


def openclaw_provider(info):
    ctx = info.ctx or AGENT_MIN_CTX
    return {"baseUrl": info.base_url, "apiKey": info.api_key or "sk-local", "api": "openai-completions",
            "timeoutSeconds": 600,
            "models": [{"id": info.model, "name": "T-Inkling 2 Mini Prime", "reasoning": True,
                        "input": ["text", "image"] if info.vision else ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": ctx, "maxTokens": min(16384, ctx // 4)}]}


def hermes_block(info):
    lines = ["model:", "  provider: custom", f"  default: {info.model}", f"  base_url: {info.base_url}"]
    if info.api_key:
        lines.append(f"  api_key: {info.api_key}")
    lines += [f"  context_length: {info.ctx or AGENT_MIN_CTX}", f"  supports_vision: {'true' if info.vision else 'false'}"]
    return "\n".join(lines) + "\n"


def replace_yaml_top_block(text, key, block):
    """Replace the top-level `key:` block (the key line and its indented lines) of a YAML file, or append it."""
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if re.match(rf"^{re.escape(key)}\s*:", l)), None)
    if start is None:
        sep = "" if not text or text.endswith("\n") else "\n"
        return text + sep + block
    end = start + 1
    while end < len(lines) and (lines[end].strip() == "" or lines[end][0] in " \t" or
                                (lines[end].lstrip().startswith("#") and lines[end][0] in " \t")):
        end += 1
    # keep blank lines that separate the block from the next key
    while end > start + 1 and lines[end - 1].strip() == "":
        end -= 1
    return "".join(lines[:start]) + block + "".join(lines[end:])


# Minimal JSON5 reader (comments, unquoted keys, single quotes, trailing commas, hex, +/-Infinity, NaN).
class _J5:
    def __init__(self, s):
        self.s, self.i = s, 0

    def err(self, msg):
        line = self.s.count("\n", 0, self.i) + 1
        raise ValueError(f"JSON5 parse error at line {line}: {msg}")

    def ws(self):
        s = self.s
        while self.i < len(s):
            c = s[self.i]
            if c in " \t\r\n\ufeff\u00a0\u2028\u2029":
                self.i += 1
            elif s.startswith("//", self.i):
                j = s.find("\n", self.i)
                self.i = len(s) if j < 0 else j + 1
            elif s.startswith("/*", self.i):
                j = s.find("*/", self.i + 2)
                if j < 0:
                    self.err("unclosed comment")
                self.i = j + 2
            else:
                break

    def value(self):
        self.ws()
        if self.i >= len(self.s):
            self.err("unexpected end")
        c = self.s[self.i]
        if c == "{":
            return self.obj()
        if c == "[":
            return self.arr()
        if c in "\"'":
            return self.string()
        for lit, val in (("true", True), ("false", False), ("null", None)):
            if self.s.startswith(lit, self.i):
                self.i += len(lit)
                return val
        return self.number()

    def obj(self):
        self.i += 1
        out = {}
        while True:
            self.ws()
            if self.s[self.i:self.i + 1] == "}":
                self.i += 1
                return out
            if self.s[self.i] in "\"'":
                k = self.string()
            else:
                m = re.compile(r"[A-Za-z_$][\w$]*").match(self.s, self.i)
                if not m:
                    self.err("expected a key")
                k, self.i = m.group(0), m.end()
            self.ws()
            if self.s[self.i:self.i + 1] != ":":
                self.err("expected ':'")
            self.i += 1
            out[k] = self.value()
            self.ws()
            c = self.s[self.i:self.i + 1]
            if c == ",":
                self.i += 1
            elif c == "}":
                self.i += 1
                return out
            else:
                self.err("expected ',' or '}'")

    def arr(self):
        self.i += 1
        out = []
        while True:
            self.ws()
            if self.s[self.i:self.i + 1] == "]":
                self.i += 1
                return out
            out.append(self.value())
            self.ws()
            c = self.s[self.i:self.i + 1]
            if c == ",":
                self.i += 1
            elif c == "]":
                self.i += 1
                return out
            else:
                self.err("expected ',' or ']'")

    def string(self):
        q = self.s[self.i]
        self.i += 1
        out = []
        esc = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0", "/": "/", "\\": "\\",
               "'": "'", '"': '"'}
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == q:
                self.i += 1
                return "".join(out)
            if c == "\\":
                n = self.s[self.i + 1]
                if n == "u":
                    out.append(chr(int(self.s[self.i + 2:self.i + 6], 16)))
                    self.i += 6
                    continue
                if n == "\n":
                    self.i += 2
                    continue
                out.append(esc.get(n, n))
                self.i += 2
                continue
            out.append(c)
            self.i += 1
        self.err("unclosed string")

    def number(self):
        m = re.compile(r"[+-]?(Infinity|NaN|0[xX][0-9a-fA-F]+|(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?)").match(self.s, self.i)
        if not m:
            self.err(f"unexpected character {self.s[self.i]!r}")
        self.i = m.end()
        t = m.group(0)
        sign = -1 if t.startswith("-") else 1
        b = t.lstrip("+-")
        if b == "Infinity":
            return sign * float("inf")
        if b == "NaN":
            return float("nan")
        if b[:2].lower() == "0x":
            return sign * int(b, 16)
        return sign * (float(b) if any(ch in b for ch in ".eE") else int(b))


def loads_json5(text):
    p = _J5(text)
    v = p.value()
    p.ws()
    if p.i != len(text):
        p.err("extra data after the value")
    return v


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def backup(path):
    if os.path.exists(path):
        b = f"{path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(path, b)
        return b
    return None


def write_tool_config(tool, info, path=None):
    """Add the T-Inkling provider to the tool's config. Returns (path, backup path or None)."""
    if tool == "opencode":
        path = path or opencode_path()
        cfg = {}
        if os.path.exists(path):
            text = read_text(path)
            try:
                cfg = json.loads(text) if text.strip() else {}
            except ValueError:
                cfg = loads_json5(text)  # opencode accepts JSONC
        cfg.setdefault("$schema", "https://opencode.ai/config.json")
        cfg.setdefault("provider", {})["tinkling"] = opencode_provider(info)
        out = json.dumps(cfg, indent=2) + "\n"
    elif tool == "openclaw":
        path = path or openclaw_path()
        cfg = {}
        if os.path.exists(path):
            text = read_text(path)
            cfg = loads_json5(text) if text.strip() else {}
        models = cfg.setdefault("models", {})
        models.setdefault("mode", "merge")
        models.setdefault("providers", {})["tinkling"] = openclaw_provider(info)
        cfg.setdefault("agents", {}).setdefault("defaults", {}).setdefault("model", {})["primary"] = \
            f"tinkling/{info.model}"
        out = json.dumps(cfg, indent=2) + "\n"
    elif tool == "hermes":
        path = path or hermes_path()
        text = read_text(path) if os.path.exists(path) else ""
        out = replace_yaml_top_block(text, "model", hermes_block(info))
    else:
        raise LauncherError(f"unknown tool {tool}")
    # New config folders and files are private (they can hold an API key); existing ones keep their permissions.
    os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
    b = backup(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(out)
    if os.path.exists(path):
        shutil.copymode(path, tmp)
    elif sys.platform != "win32":
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path, b


START = {"opencode": lambda m: ["opencode", "-m", f"tinkling/{m}"],
         "hermes": lambda m: ["hermes", "chat"],
         "openclaw": lambda m: ["openclaw", "chat"]}


def cmd_connect(args):
    cfg = load_config()
    if args.url:
        base = args.url if re.search(r"/v1/?$", args.url) else args.url.rstrip("/") + "/v1"
    else:
        base = f"http://127.0.0.1:{cfg.get('port', 8080)}/v1"
    key = args.api_key or (cfg.get("api_key") if not args.url else None)
    info = probe_server(base, key, {"context": cfg.get("context"), "vision": cfg.get("vision")})
    if not info.reachable:
        warn(f"no server answered at {base}; using your saved launch settings. Start it with: python tinkling.py "
             "launch")
    tool = args.tool
    log(f"Settings for {tool}:")
    log(f"  base URL : {info.base_url}")
    log(f"  model    : {info.model}  (in {tool}: tinkling/{info.model})" if tool != "hermes" else
        f"  model    : {info.model}")
    log(f"  API key  : {info.api_key or 'any text (the server has no key)'}")
    log(f"  context  : {info.ctx if info.ctx else 'unknown'}")
    log(f"  images   : {'yes' if info.vision else 'no'}")
    if info.ctx and info.ctx < AGENT_MIN_CTX:
        warn(f"the server's context is {info.ctx} tokens. Agent prompts are large: relaunch with --context 64k "
             "(python tinkling.py launch --context 64k).")
    path = args.config or {"opencode": opencode_path, "hermes": hermes_path, "openclaw": openclaw_path}[tool]()
    if tool == "opencode":
        snippet = json.dumps({"provider": {"tinkling": opencode_provider(info)}}, indent=2)
    elif tool == "openclaw":
        snippet = json.dumps({"agents": {"defaults": {"model": {"primary": f"tinkling/{info.model}"}}},
                              "models": {"mode": "merge", "providers": {"tinkling": openclaw_provider(info)}}},
                             indent=2)
    else:
        snippet = hermes_block(info).rstrip()
    if args.write:
        p, b = write_tool_config(tool, info, path)
        log(f"Wrote {p}" + (f" (backup: {b})" if b else ""))
        if tool == "openclaw":
            log("Note: comments in openclaw.json are not kept; the backup has the original. If the OpenClaw "
                "Gateway runs as a service, restart it: openclaw gateway restart")
    else:
        log(f"\nAdd this to {path} (or rerun with --write to do it for you):\n")
        log(snippet)
    if args.start:
        cmd = START[tool](info.model)
        if not shutil.which(cmd[0]):
            raise LauncherError(f"{cmd[0]} is not installed or not on PATH")
        log("Running: " + " ".join(cmd))
        env = dict(os.environ)
        if info.api_key and tool == "opencode":
            env.setdefault("TINKLING_API_KEY", info.api_key)
        return subprocess.call(cmd, env=env)
    return 0


# ------------------------------------------------------------------------------------------------ main

def build_parser():
    p = argparse.ArgumentParser(prog="tinkling.py", description="Launcher for T-Inkling 2 Mini Prime.")
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION} (runner {FORK_REF})")
    sub = p.add_subparsers(dest="cmd")

    def common(sp):
        sp.add_argument("--gpu", help="GPU(s) to use: nvidia-smi index or UUID, comma-separated; 'none' for CPU. "
                                      "CUDA_VISIBLE_DEVICES is honoured too.")
        sp.add_argument("--model", help="path to an existing T-Inkling-2-Mini-Prime.gguf (skips the download)")
        sp.add_argument("--mmproj", help="path to an existing mmproj-Inkling-2-Mini-Q8_0.gguf")
        sp.add_argument("--model-dir", help="where to download the model files")
        sp.add_argument("--server", help="path to the fork's llama-server (skips the runner download)")
        sp.add_argument("--vision", choices=["on", "off"], help="image support (the image adapter)")

    lp = sub.add_parser("launch", help="start the server")
    common(lp)
    lp.add_argument("--context", type=parse_context, help="8k, 32k, 64k, 128k or a number of tokens")
    lp.add_argument("--listen", choices=["local", "network"], help="local: this machine only; network: all "
                                                                   "interfaces, with an API key")
    lp.add_argument("--api-key", help="API key to require (default for network: one is generated and saved)")
    lp.add_argument("--port", type=int, help="port (default 8080)")
    lp.add_argument("--threads", type=int, help="CPU threads when layers run on the CPU (default: half the cores, "
                                                "at most 16)")
    lp.add_argument("--spec", choices=["auto", "ngram", "off"],
                    help="n-gram speculative decoding, same output (auto: on, except when running on the CPU only)")
    lp.add_argument("--kv", choices=["auto", "q8", "q4"],
                    help="KV cache type (auto: q8_0, or q4_0 when many expert layers would have to go to system RAM)")
    lp.add_argument("--reconfigure", action="store_true", help="ask the questions again")
    lp.add_argument("--yes", "-y", action="store_true", help="no questions: use saved choices or defaults")
    lp.add_argument("--no-browser", action="store_true", help="don't open the chat page")
    lp.add_argument("--dry-run", action="store_true", help="print the server command and stop")
    lp.add_argument("--exit-when-ready", action="store_true", help=argparse.SUPPRESS)  # for tests
    lp.add_argument("extra", nargs="*", help="extra llama-server arguments, after --")

    dp = sub.add_parser("download", help="download the model files and the runner only")
    common(dp)
    dp.add_argument("--no-runner", action="store_true", help="only the model files")

    cp = sub.add_parser("connect", help="set up an agent harness to use the server")
    cp.add_argument("tool", choices=["opencode", "hermes", "openclaw"])
    cp.add_argument("--url", help="server address, e.g. http://192.168.1.20:8080/v1 (default: the local launch)")
    cp.add_argument("--api-key", help="the server's API key")
    cp.add_argument("--write", action="store_true", help="add the settings to the tool's config (with a backup)")
    cp.add_argument("--config", help="config file to write (default: the tool's usual file)")
    cp.add_argument("--start", action="store_true", help="start the tool afterwards")
    return p


def main(argv=None, input_fn=input):
    p = build_parser()
    args = p.parse_args(argv)
    if not args.cmd:
        p.print_help()
        return 1
    args.input_fn = input_fn
    try:
        return {"launch": cmd_launch, "download": cmd_download, "connect": cmd_connect}[args.cmd](args)
    except LauncherError as e:
        print("Error: " + str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
