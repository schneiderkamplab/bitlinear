#!/usr/bin/env python3
"""Render the overnight-queue overview table from queue.txt + results/ + status_live.json."""
import json
import os
import re
import time
from pathlib import Path

HERE = Path(__file__).parent


def name_of(cfg):
    m = re.search(r"(_?)w(\d+)$", cfg)
    suffix = ""
    if m:
        suffix = "_w" + m.group(2)
        cfg = cfg[:m.start()]
    if cfg in ("bf16", "ternary_only"):
        return cfg + suffix
    return "block=" + cfg.replace(":", "_bits=", 1) + suffix


def fmt(x, f):
    if x is None or x != x:
        return "--"
    return f.format(x)


def main():
    queue = []
    queue_file = os.environ.get("DASH_QUEUE", "queue.txt")
    for line in (HERE / queue_file).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            parts = line.split()
            if len(parts) in (2, 3):  # [seed] column tolerated (tiny tier)
                queue.append(tuple(parts[:2]))

    status = {}
    sf = HERE / "status_live.json"
    if sf.exists():
        try:
            status = json.loads(sf.read_text())
        except Exception:
            status = {}

    evals = {}
    edir = HERE / "eval_results"
    if edir.exists():
        for p in edir.glob("*.json"):
            try:
                evals[p.stem] = json.loads(p.read_text())
            except Exception:
                pass

    done = sum(1 for tag, cfg in queue if (HERE / "results" / f"{tag}_{name_of(cfg)}_seed42.json").exists())
    live = status.get("run_id", "")
    lines = []
    lines.append("=" * 132)
    lines.append(f"  BITLINEAR MX QUEUE  ({done}/{len(queue)} training units done)  "
                 f"—  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if live:
        step = status.get("step", 0)
        tot = status.get("total_steps", 0)
        lines.append(f"  RUNNING: {live}  phase={status.get('phase')}  "
                     f"step {step}/{tot}  loss={fmt(status.get('loss'), '{:.4f}')}  "
                     f"heartbeat={time.strftime('%H:%M:%S', time.localtime(status.get('ts_epoch', 0)))}")
    lines.append("=" * 132)
    hdr = (f"  {'unit':<38} {'status':<16} {'val':>7} {'test':>7} {'train':>7} "
           f"{'gap':>6} {'SNR':>6} {'wall':>6} {'ckpt':>5} {'bench':>5}")
    lines.append(hdr)
    lines.append("  " + "-" * 130)

    for tag, cfg in queue:
        run_id = f"{tag}_{name_of(cfg)}_seed42"
        rf = HERE / "results" / f"{run_id}.json"
        ckpt = HERE / "checkpoints" / run_id
        ev = evals.get(run_id)
        if rf.exists():
            r = json.loads(rf.read_text())
            bench = "yes" if ev else "..."
            lines.append(
                f"  {run_id:<38} {'done':<16} {fmt(r.get('val_loss'), '{:7.4f}')} "
                f"{fmt(r.get('test_loss'), '{:7.4f}')} {fmt(r.get('train_loss'), '{:7.4f}')} "
                f"{fmt(r.get('gen_gap_test_minus_train'), '{:+.4f}')} "
                f"{fmt(r.get('act_snr_db_post'), '{:6.1f}')} "
                f"{r.get('total_wall_time_s', 0)/60:>5.0f}m "
                f"{'yes' if (ckpt.exists() or r.get('checkpoint')) else 'NO':>5} {bench:>5}")
        elif status.get("run_id") == run_id:
            s = f"step {status.get('step',0)}/{status.get('total_steps',0)}"
            lines.append(f"  {run_id:<38} {s:<16} {'--':>7} {'--':>7} {'--':>7} {'--':>6} {'--':>6} {'--':>6} {'--':>5} {'--':>5}")
        else:
            lines.append(f"  {run_id:<38} {'pending':<16} {'--':>7} {'--':>7} {'--':>7} {'--':>6} {'--':>6} {'--':>6} {'--':>5} {'--':>5}")

    lines.append("=" * 132)

    led = HERE / "ledger.jsonl"
    if led.exists():
        tail = led.read_text().splitlines()[-8:]
        lines.append("  recent ledger:")
        for ln in tail:
            lines.append("    " + ln)

    text = "\n".join(lines)
    print(text)
    (HERE / "overview.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
