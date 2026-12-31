#!/usr/bin/env python3
"""
Minimal viability test for block-wise ternary WEIGHT quantization (wN).

Zero-training forward evaluation: load the pretrained model ONCE, then for
each quantization variant measure the loss on a slice of the frozen val
split. No optimizer, no steps — this measures how much of the pretrained
model each scheme destroys immediately. If per-block scales do their job,
wN should land much closer to bf16 than the global-scale ternary baseline.

Variants: bf16, ternary_only, ternary_only_w{16,32,64,128}, 32:8, 32:8w32.

Run on the remote box (GPU-light: 1B model, batch 4):
  python3 test_w32_minimal.py --model /work/dfm/brainsurgery/models/olmo_2_1b \
      --n 256 --out results/weightblock_minimal.json
"""
import argparse
import json
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from study import (build_or_load_pool, collate_fn, evaluate_loss,
                   load_or_make_splits, parse_config_token)
from transformers import AutoModelForCausalLM, AutoTokenizer
from bitlinear import BitLinear, replace_modules

VARIANTS = ["bf16", "ternary_only", "ternary_only_w16", "ternary_only_w32",
            "ternary_only_w64", "ternary_only_w128", "32:8", "32:8w32"]


def variant_kwargs(token, hidden_size):
    spec = parse_config_token(token)
    if spec["no_quant"]:
        return None
    kw = {
        "mx": True,
        "weight_range": (-1, 1),
        "weight_measure": "AbsMean",
        "strategy": "round_clamp",
        "norm": "LayerNorm",
        "lambda_": 1.0,
    }
    if spec["no_act_quant"]:
        kw["mx_block_size"] = None
        kw["mx_activation_range"] = 0
        kw["activation_measure"] = None
    else:
        kw["mx_block_size"] = (spec["block_size"] if spec["block_size"] != "full"
                               else hidden_size)
        kw["mx_activation_range"] = spec["bits"]
    if spec.get("weight_block"):
        kw["weight_block_size"] = int(spec["weight_block"])
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/work/dfm/brainsurgery/models/olmo_2_1b")
    ap.add_argument("--n", type=int, default=256, help="val examples to evaluate")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--splits-file", default="splits/seed42.json")
    ap.add_argument("--pool-cache", default="cache/pool.pt")
    ap.add_argument("--out", default="results/weightblock_minimal.json")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"Loading model {args.model} (once, to CPU) ...")
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    base.config.use_cache = False
    hidden = base.config.hidden_size

    splits_obj = json.loads(Path(args.splits_file).read_text())
    n_pool = len(splits_obj["train"]) + len(splits_obj["val"]) + len(splits_obj["test"])
    examples = build_or_load_pool(None, None, tok, 1024, n_pool, args.pool_cache)
    train_idx, val_idx, test_idx = load_or_make_splits(
        args.splits_file, len(examples), 20000, 4000, 4000, 42, {})
    val_examples = [examples[i] for i in val_idx[: args.n]]
    loader = DataLoader(val_examples, batch_size=args.batch_size, collate_fn=lambda b: collate_fn(b, tok.pad_token_id))
    n_tokens = sum((torch.tensor(b["labels"]) != -100).sum().item() for b in val_examples)
    print(f"Val slice: {len(val_examples)} examples, {n_tokens} loss tokens")

    results = {"model": args.model, "n_val": len(val_examples),
               "n_tokens": n_tokens, "rows": [], "ts": time.strftime("%F %T")}
    bf16_loss = None
    for token in args.variants:
        kw = variant_kwargs(token, hidden)
        t0 = time.time()
        model = copy.deepcopy(base).to(device)  # fresh copy: replace mutates in place
        if kw is not None:
            replace_modules(model, nn.Linear, BitLinear, kw)
        model.eval()
        loss = evaluate_loss(model, loader, device)
        wall = time.time() - t0
        if token == "bf16":
            bf16_loss = loss
        row = {"variant": token, "loss": loss, "delta_vs_bf16": loss - bf16_loss,
               "wall_s": wall}
        results["rows"].append(row)
        print(f"  {token:20s} loss {loss:.4f}  (+{loss - bf16_loss:.4f} vs bf16)  [{wall:.0f}s]",
              flush=True)
        del model
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1))
    tmp.rename(out)
    print(f"\nWrote {out}")
    print("\nVerdict: wN viable if ternary_only_w* loss << ternary_only loss "
          "(less immediate destruction of the pretrained model).")


if __name__ == "__main__":
    main()
