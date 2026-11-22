#!/usr/bin/env python3
"""
Generate publication-style figures + summary CSV from results/<run_id>.json.

Figures (saved to figures/):
  snr_by_depth.png        per-config activation-quantization SNR, early/mid/late/global
  snr_pre_post.png        SNR before vs after fine-tuning (noise reduction through training)
  block_tradeoff.png      val/test loss vs activation block size (per model, per bit-width)
  loss_curves.png         training loss curves per config
  val_curves.png          mid-run val-probe curves per config
  generalization_gap.png  test - train loss per config
Also writes results/summary.csv (one row per completed unit).

Run anywhere the results/ dir exists:  python plot_results.py [--dir examples/feasibility]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLOCK_POS = {16: 0, 32: 1, 64: 2, 128: 3, 256: 4, "full": 5}
BLOCK_LBL = {16: "16", 32: "32", 64: "64", 128: "128", 256: "256", "full": "full"}


def parse_config(config):
    """'block=32_bits=8' -> (32, 8); mixed -> first-half values + flag.

    Strips a trailing '_wN' weight-block suffix; returns it as 4th value.
    """
    if config == "bf16":
        return None, None, False, None
    if config == "ternary_only":
        return None, None, True, None
    wm = re.search(r"_w(\d+)$", config)
    wblock = int(wm.group(1)) if wm else None
    if wm:
        config = config[:wm.start()]
    m = re.match(r"block=([\d\-full]+)_bits=([\d\-]+)", config)
    if not m:
        return None, None, False, wblock
    bp, bits = m.group(1), m.group(2)
    mixed = "-" in bp or "-" in bits
    block = int(bp.split("-")[0]) if bp.split("-")[0] != "full" else "full"
    b = int(bits.split("-")[0])
    return block, b, mixed, wblock


def label_of(run):
    block, bits, mixed, wblock = parse_config(run["config"])
    wsuf = f"+w{wblock}" if wblock else ""
    if run["config"] == "bf16":
        return "bf16"
    if run["config"] == "ternary_only":
        return "ternary_only" + wsuf
    s = f"{block}:{bits}"
    if mixed:
        s = re.sub(r"_w\d+$", "", run["config"]).replace("block=", "").replace("_bits=", ":")
    return s + wsuf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    args = ap.parse_args()
    root = Path(args.dir)
    resdir = root / "results"
    figdir = root / "figures"
    figdir.mkdir(exist_ok=True)

    runs = []
    for p in sorted(resdir.glob("*.json")):
        try:
            runs.append(json.loads(p.read_text()))
        except Exception as e:
            print(f"  skipping {p.name}: {e}")
    if not runs:
        print("No results found.")
        return

    runs.sort(key=lambda r: (r.get("run_id", ""),))
    runs.sort(key=lambda r: (
        r["run_id"].split("_")[0],                      # model tag
        BLOCK_POS.get(parse_config(r["config"])[0], -1),
        parse_config(r["config"])[1] or 99,
    ))
    print(f"Loaded {len(runs)} completed units")

    # ------------------------------------------------------------ summary CSV
    cols = ["run_id", "config", "seed", "train_loss", "train_loss_last100", "val_loss",
            "val_best", "test_loss", "gen_gap_test_minus_train", "steps",
            "act_snr_db_pre", "act_snr_db_post",
            "snr_early", "snr_mid", "snr_late", "ms_per_step", "peak_mem_gb",
            "total_wall_time_s", "checkpoint"]
    with open(resdir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in runs:
            d = r.get("act_snr_db_post_by_depth", {})
            w.writerow([
                r["run_id"], r["config"], r["seed"],
                f"{r['train_loss']:.6f}", f"{r.get('train_loss_last100', float('nan')):.6f}",
                f"{r['val_loss']:.6f}", f"{r.get('val_best', float('nan')):.6f}",
                f"{r['test_loss']:.6f}", f"{r.get('gen_gap_test_minus_train', float('nan')):.6f}",
                r["steps"],
                f"{r.get('act_snr_db_pre', float('nan')):.4f}",
                f"{r.get('act_snr_db_post', float('nan')):.4f}",
                f"{d.get('early', float('nan')):.4f}", f"{d.get('mid', float('nan')):.4f}",
                f"{d.get('late', float('nan')):.4f}",
                f"{r.get('ms_per_step', float('nan')):.2f}", f"{r.get('peak_mem_gb', float('nan')):.2f}",
                f"{r.get('total_wall_time_s', float('nan')):.1f}", r.get("checkpoint", ""),
            ])
    print(f"  wrote {resdir}/summary.csv")

    labels = [label_of(r) for r in runs]

    # -------------------------------------------------------- SNR by depth
    depth = ["early", "mid", "late"]
    has_depth = any(r.get("act_snr_db_post_by_depth") for r in runs)
    if has_depth:
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(runs)), 4.2))
        width = 0.2
        xs = range(len(runs))
        series = [("global", [r.get("act_snr_db_post") for r in runs], 0.0),
                  ("early", [r.get("act_snr_db_post_by_depth", {}).get("early") for r in runs], -width),
                  ("mid", [r.get("act_snr_db_post_by_depth", {}).get("mid") for r in runs], width / 2),
                  ("late", [r.get("act_snr_db_post_by_depth", {}).get("late") for r in runs], 1.5 * width)]
        colors = {"global": "#444", "early": "#1f77b4", "mid": "#2ca02c", "late": "#d62728"}
        for name, vals, off in series:
            ax.bar([x + off for x in xs], [v if v == v else 0 for v in vals],
                   width, label=name, color=colors[name])
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("activation SNR (dB), post-training")
        ax.set_title("Activation quantization SNR by depth (higher = less quantization noise)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figdir / "snr_by_depth.png", dpi=150)
        plt.close(fig)
        print(f"  wrote figures/snr_by_depth.png")

    # -------------------------------------------------------- SNR pre/post
    if any(r.get("act_snr_db_pre", 0) not in (0.0,) and r.get("act_snr_db_pre") == r.get("act_snr_db_pre") for r in runs):
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(runs)), 4.2))
        xs = range(len(runs))
        pre = [r.get("act_snr_db_pre") for r in runs]
        post = [r.get("act_snr_db_post") for r in runs]
        ax.bar([x - 0.2 for x in xs], [v if v == v else 0 for v in pre], 0.4, label="pre-training", color="#9ecae1")
        ax.bar([x + 0.2 for x in xs], [v if v == v else 0 for v in post], 0.4, label="post-training", color="#3182bd")
        for x, (p, q) in enumerate(zip(pre, post)):
            if p == p and q == q and p > 0:
                ax.annotate(f"{q - p:+.1f}", (x + 0.2, q), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("activation SNR (dB)")
        ax.set_title("Quantization noise before vs after fine-tuning (Δ = noise reduction)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figdir / "snr_pre_post.png", dpi=150)
        plt.close(fig)
        print(f"  wrote figures/snr_pre_post.png")

    # -------------------------------------------------------- block trade-off
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    series_keys = {}
    for r in runs:
        tag = r["run_id"].split("_")[0]
        block, bits, mixed, _wb = parse_config(r["config"])
        if r["config"] in ("bf16", "ternary_only") or block is None:
            continue
        series_keys.setdefault((tag, bits), []).append((block, r))
    for (tag, bits), items in sorted(series_keys.items()):
        items.sort(key=lambda t: BLOCK_POS.get(t[0], 9))
        xs = [BLOCK_POS[b] for b, _ in items]
        ax.plot(xs, [r["val_loss"] for _, r in items], marker="o",
                label=f"{tag} {bits}-bit (val)")
        ax.plot(xs, [r["test_loss"] for _, r in items], marker="s", linestyle="--",
                alpha=0.6, label=f"{tag} {bits}-bit (test)")
    # mixed configs + reference points as annotations
    for r in runs:
        block, bits, mixed, _wb = parse_config(r["config"])
        tag = r["run_id"].split("_")[0]
        if mixed and block is not None:
            x = BLOCK_POS.get(block, 1)
            ax.scatter([x], [r["val_loss"]], marker="*", s=140, color="purple", zorder=5)
            ax.annotate(label_of(r), (x, r["val_loss"]), textcoords="offset points",
                        xytext=(6, 6), fontsize=8, color="purple")
    # bf16 / ternary_only reference lines per tag
    for tag in sorted({r["run_id"].split("_")[0] for r in runs}):
        for cfg, ls in (("bf16", ":"), ("ternary_only", "-.")):
            rr = [r for r in runs if r["run_id"].startswith(tag + "_") and r["config"] == cfg]
            if rr:
                ax.axhline(rr[0]["val_loss"], linestyle=ls, alpha=0.5,
                           label=f"{tag} {cfg} (val)")
    ax.set_xticks(list(BLOCK_POS.values()))
    ax.set_xticklabels([BLOCK_LBL[k] for k in BLOCK_POS])
    ax.set_xlabel("activation block size (log2 spacing)")
    ax.set_ylabel("loss")
    ax.set_title("Quality vs activation block size")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "block_tradeoff.png", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/block_tradeoff.png")

    # -------------------------------------------------------- loss curves
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for r, lab in zip(runs, labels):
        lc = r.get("loss_curve") or []
        if not lc:
            continue
        ax.plot(range(1, len(lc) + 1), lc, label=f"{lab}", alpha=0.85)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("train loss (running avg)")
    ax.set_title("Training loss curves")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "loss_curves.png", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/loss_curves.png")

    # -------------------------------------------------------- val curves
    if any(r.get("val_curve") for r in runs):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for r, lab in zip(runs, labels):
            vc = r.get("val_curve") or []
            if vc:
                ax.plot([v["step"] for v in vc], [v["loss"] for v in vc],
                        marker="o", label=lab, alpha=0.85)
        for tag in sorted({r["run_id"].split("_")[0] for r in runs}):
            rr = [r for r in runs if r["run_id"].startswith(tag + "_") and r["config"] == "bf16"]
            if rr and rr[0].get("val_loss") == rr[0].get("val_loss"):
                ax.axhline(rr[0]["val_loss"], linestyle=":", alpha=0.5, label=f"{tag} bf16 final val")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("val loss (probe subset)")
        ax.set_title("Validation loss during training")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figdir / "val_curves.png", dpi=150)
        plt.close(fig)
        print(f"  wrote figures/val_curves.png")

    # -------------------------------------------------------- generalization gap
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(runs)), 4.2))
    gaps = [r.get("gen_gap_test_minus_train") for r in runs]
    ax.bar(labels, [g if g == g else 0 for g in gaps], color="#756bb1")
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("test − train loss")
    ax.set_title("Generalization gap (quantization as regularizer → negative gap)")
    plt.xticks(rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "generalization_gap.png", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/generalization_gap.png")

    print("Done.")


if __name__ == "__main__":
    main()
