#!/usr/bin/env python3
"""
P3 benchmark driver: inspect-ai benchmarks on saved BitLinear checkpoints.

For each checkpoint: serve it with vLLM (OpenAI-compatible endpoint), run
inspect_evals tasks (hellaswag, arc, piqa, winogrande) with generation-based
multiple-choice scoring at a FIXED sample limit (internally consistent across
checkpoints; NOT comparable to published lm-eval numbers), collect accuracies,
shut the server down, move on.

Usage (eval env):
  ~/miniforge3/envs/eval/bin/python bench_eval.py \
      --checkpoints olmo2-1b_ternary_only_w32 [more names...] \
      --limit 500 --gpu-mem 0.30
Names are subdirs of checkpoints/ (all checkpoints, if omitted).

Results append to results/bench_summary.json (one row per ckpt x task).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"
OUT_JSON = HERE / "results" / "bench_summary.json"

TASK_FACTORIES = None  # imported lazily inside main (slow imports)


def wait_health(base, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(5)
    return False


def serve(ckpt, port, gpu_mem, log_path):
    env = dict(os.environ)
    # eager mode routes sampling through flashinfer JIT, which needs nvcc —
    # bench nodes have no CUDA toolkit, so force the native sampler
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
         "--model", str(ckpt), "--served-model-name", "m",
         "--port", str(port), "--gpu-memory-utilization", str(gpu_mem),
         "--max-model-len", "2048", "--dtype", "bfloat16",
         "--enforce-eager"],
        stdout=log, stderr=subprocess.STDOUT, env=env,
        start_new_session=True,
    )
    base = f"http://127.0.0.1:{port}"
    if not wait_health(base):
        proc.send_signal(signal.SIGTERM)
        raise RuntimeError(f"vLLM failed to come up; see {log_path}")
    return proc, base


def run_tasks(base, port, limit, log_dir):
    os.environ["OPENAI_API_KEY"] = "dummy"
    os.environ["OPENAI_BASE_URL"] = base + "/v1"
    os.environ["OPENAI_VLLM_API_KEY"] = "dummy"
    os.environ["OPENAI_VLLM_BASE_URL"] = base + "/v1"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    from inspect_ai import eval as ia_eval
    from inspect_evals.hellaswag import hellaswag
    from inspect_evals.arc import arc_challenge
    from inspect_evals.piqa import piqa
    from inspect_evals.winogrande import winogrande

    tasks = [hellaswag(), arc_challenge(), piqa(), winogrande()]
    logs = ia_eval(
        tasks,
        model="openai-api/vllm/m",
        limit=limit,
        log_dir=str(log_dir),
        max_connections=16,
        temperature=0.0,
        max_tokens=8,
    )
    rows = []
    for lg in logs:
        name = lg.eval.task
        acc = None
        if lg.results and lg.results.scores:
            m = lg.results.scores[0].metrics
            acc = m.get("accuracy", {}).get("value")
        rows.append({"task": name, "accuracy": acc, "samples": limit})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--gpu-mem", type=float, default=0.30)
    ap.add_argument("--port", type=int, default=8556)
    args = ap.parse_args()

    names = args.checkpoints or sorted(
        d.name for d in CKPT_DIR.iterdir() if d.is_dir())
    log_dir = HERE / "logs" / "inspect"
    log_dir.mkdir(parents=True, exist_ok=True)

    summary = {"limit": args.limit, "rows": [],
               "note": "generation-scored, inspect-ai; internally consistent only"}
    if OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text())
        if old.get("limit") == args.limit:
            done = {(r["checkpoint"], r["task"]) for r in old["rows"]}
            summary["rows"] = list(old["rows"])
        else:
            done = set()  # limit changed -> redo everything
    else:
        done = set()

    for name in names:
        ckpt = CKPT_DIR / name
        # skip checkpoint if all 4 tasks already recorded at this limit
        have = {t for (c, t) in done if c == name}
        if have >= {"hellaswag", "arc", "piqa", "winogrande"}:
            print(f"[skip] {name} already benched at limit={args.limit}")
            continue
        print(f"[serve] {name} (gpu_mem={args.gpu_mem}) ...", flush=True)
        proc, base = serve(ckpt, args.port, args.gpu_mem,
                           HERE / "logs" / f"bench_{name}_vllm.log")
        try:
            rows = run_tasks(base, args.port, args.limit, log_dir)
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        for r in rows:
            r["checkpoint"] = name
            summary["rows"].append({
                "checkpoint": name, "task": r["task"],
                "accuracy": r["accuracy"], "samples": r["samples"]})
            print(f"  {r['task']:12s} acc {r['accuracy']}", flush=True)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT_JSON.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=1))
        tmp.rename(OUT_JSON)

    # console table
    print(f"\n{'checkpoint':42s} {'hellaswag':>9s} {'arc':>7s} {'piqa':>7s} {'winogrande':>10s}")
    by_ckpt = {}
    for r in summary["rows"]:
        by_ckpt.setdefault(r["checkpoint"], {})[r["task"]] = r["accuracy"]
    for c, ts in sorted(by_ckpt.items()):
        vals = [ts.get(t) for t in ("hellaswag", "arc", "piqa", "winogrande")]
        print(f"{c:42s} " + " ".join(f"{v:>9.4f}" if v is not None else f"{'--':>9}" for v in vals))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
