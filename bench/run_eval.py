#!/usr/bin/env python3
"""Reproduce the README benchmarks with EvalScope (tested with evalscope 1.15.1) against a running llama-server.

Start the server the way we did (4 slots x 48K context, LoopCD on):
  llama-server -m T-Inkling-2-Mini-Prime.gguf -ngl 99 -fa on -np 4 --no-kv-unified -c 196608 -b 512 -ub 128 \
    -ctk q8_0 -ctv q8_0 --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --chat-template-kwargs '{"reasoning_effort":0.9}' --jinja --alias bench --port 8080
(For the 64K-cap row: -np 2 and --max-tokens 65536 below.)

usage: python run_eval.py BENCH [--url http://127.0.0.1:8080/v1] [--max-tokens 32768] [--out results]
BENCH: gpqa | mmlupro | ifeval | aime | lcb
"""
import argparse, json
from evalscope import TaskConfig, run_task

ap = argparse.ArgumentParser()
ap.add_argument("bench", choices=["gpqa", "mmlupro", "ifeval", "aime", "lcb"])
ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
ap.add_argument("--max-tokens", type=int, default=32768)
ap.add_argument("--par", type=int, default=4, help="parallel requests (match the server's -np)")
ap.add_argument("--out", default="results")
a = ap.parse_args()

GEN = dict(max_tokens=a.max_tokens, timeout=3600, stream=False, temperature=0.6, top_p=1.0)
B = {
    "gpqa":    dict(datasets=["gpqa_diamond"], limit=100),
    "mmlupro": dict(datasets=["mmlu_pro"], limit=15),            # 14 subjects x 15 = 210
    "ifeval":  dict(datasets=["ifeval"], limit=270),
    "aime":    dict(datasets=["aime26"], limit=30),
    "lcb":     dict(datasets=["live_code_bench"], limit=50,
                    args={"live_code_bench": {"subset_list": ["v6"],
                          "extra_params": {"start_date": "2025-02-01", "end_date": "2025-05-01"}}}),
}[a.bench]
cfg = TaskConfig(model="bench", api_url=a.url, api_key="none", eval_type="openai_api",
                 datasets=B["datasets"], dataset_args=B.get("args", {}), limit=B["limit"], eval_batch_size=a.par,
                 generation_config=GEN, work_dir=f"{a.out}/{a.bench}", no_timestamp=True, seed=20261214)
if __name__ == "__main__":  # LiveCodeBench spawns worker processes that re-import this file
    print(json.dumps(run_task(cfg), default=str)[:4000])
