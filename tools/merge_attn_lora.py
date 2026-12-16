#!/usr/bin/env python3
"""Merge the attention part of Prime's LoRA into T-Inkling2-Mini's attention weights (W += alpha/r * B@A).
Q5_0 targets are re-stored as Q8_0 (so the small delta isn't rounded away); BF16 targets stay BF16. Everything else is copied raw.
usage: merge_attn_lora.py base.gguf lora.gguf out.gguf [--exp-lora-out exp.gguf]"""
import sys, numpy as np
import os
sys.path.insert(0, os.environ.get("GGUF_PY", "llama.cpp/gguf-py"))  # the fork's gguf-py (knows T3_1/P5_1)
import gguf
from gguf import quants as Q
base, lora, out = sys.argv[1:4]
L = gguf.GGUFReader(lora); B = gguf.GGUFReader(base)
alpha = float(L.fields["adapter.lora.alpha"].contents())
lt = {t.name: t for t in L.tensors}
arch = B.fields["general.architecture"].contents()
w = gguf.GGUFWriter(out, arch)
for k, f in B.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture": continue
    v = f.contents(); t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        w.add_key_value(k, v, t, sub_type=f.types[-1])
    else:
        w.add_key_value(k, v, t)
w.add_string("general.merged_lora", "Prime-LoRA attention (A2), alpha %g" % alpha)
n = 0; maxrel = 0
for t in B.tensors:
    a, b = lt.get(t.name + ".lora_a"), lt.get(t.name + ".lora_b")
    shp = [int(x) for x in reversed(t.shape)]
    if a is None or "exps" in t.name:
        w.add_tensor(t.name, t.data, raw_shape=None if t.data.dtype == np.uint8 else shp, raw_dtype=t.tensor_type)
        continue
    A = np.asarray(a.data, np.float32).reshape(int(a.shape[1]), int(a.shape[0]))   # [r, in]
    Bm = np.asarray(b.data, np.float32).reshape(int(b.shape[1]), int(b.shape[0]))  # [out, r]
    r = A.shape[0]
    W = Q.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shp)        # [out, in]
    d = (alpha / r) * (Bm @ A)
    assert d.shape == W.shape, (t.name, d.shape, W.shape)
    maxrel = max(maxrel, float(np.linalg.norm(d) / np.linalg.norm(W)))
    M = W + d
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        qt = gguf.GGMLQuantizationType.BF16
    else:
        qt = gguf.GGMLQuantizationType.Q8_0
    qd = Q.quantize(M, qt)
    w.add_tensor(t.name, qd, raw_shape=None if qd.dtype == np.uint8 else list(M.shape), raw_dtype=qt)
    n += 1
print(f"merged {n} tensors, max |delta|/|W| = {maxrel:.4f}")
assert n == len([x for x in lt if x.endswith(".lora_a") and "exps" not in x]), "not every attention LoRA tensor matched"
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
