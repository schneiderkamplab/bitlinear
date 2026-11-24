#!/usr/bin/env python3
"""
Track D — interp probes: per-layer mechanism stats for any checkpoint.

For each nn.Linear (2D weight) in the model:
  WEIGHTS (no forward pass needed):
    - dead fraction under global ternary (AbsMean, range (-1,1), round_clamp)
    - dead fraction under block-wise ternary for wN in {8,16,32,64,128}
    - revived fraction (nonzero under block, zero under global)
    - per-block scale utilization: CV of per-block AbsMean scales
    - relative quantization MSE: block vs global
  ACTIVATIONS (a few real Dolci batches through the model, hooked at the
  input of every Linear — pre-LayerNorm, the standard vantage for outlier
  structure):
    - per-channel outlier mass: kurtosis, max/sigma
    - quantization SNR (dB) at bits {4,8} x block {full,16,32,64} using the
      EXACT production functions (round_clamp / round_clamp_blockwise)

Usage:
  ~/miniforge3/bin/python probe.py --model checkpoints/olmo3-7b_bf16_seed42 \
      [--out results/probes/<name>.json] [--batches 8] [--device cuda]

Writes JSON (default: results/probes/<basename>.json).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent  # examples/feasibility -> repo root
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from bitlinear.bitlinear import (  # noqa: E402
    round_clamp, round_clamp_blockwise, quantize_weights_blockwise,
)
from bitlinear.measures import AbsMean  # noqa: E402

TERNARY_RANGE = (-1.0, 1.0)
WN_LIST = [8, 16, 32, 64, 128]
ACT_BITS = [4, 8]
ACT_BLOCKS = [None, 16, 32, 64]


def weight_stats(w):
    """w: (out, in) 2D weight tensor. Returns dict of scalar/structure stats."""
    w = w.detach().float()
    out_f, in_f = w.shape
    stats = {"shape": [int(out_f), int(in_f)]}

    m_global = w.abs().mean()
    s_global = 1.0 / max(m_global.item(), 1e-8)
    wq_g = round_clamp(w * s_global, TERNARY_RANGE) / s_global
    dead_g = (wq_g == 0).float().mean().item()
    stats["dead_global"] = dead_g

    per_wn = {}
    for n in WN_LIST:
        wq_b, _ = quantize_weights_blockwise(w, TERNARY_RANGE, AbsMean(), 1e-5, n)
        wq_b = wq_b.detach()
        dead_b = (wq_b == 0).float().mean().item()
        revived = ((wq_b != 0) & (wq_g == 0)).float().mean().item()
        mse_b = ((wq_b - w) ** 2).mean().item()
        mse_g = ((wq_g - w) ** 2).mean().item()
        # per-block scale utilization: CV of per-block AbsMean
        nb = (in_f + n - 1) // n
        wp = torch.nn.functional.pad(w, (0, nb * n - in_f))
        mb = wp.view(out_f, nb, n).abs().mean(dim=-1)  # (out, nb)
        cv = (mb.std() / mb.mean().clamp(min=1e-12)).item() if nb > 1 else 0.0
        per_wn[str(n)] = {
            "dead": round(dead_b, 5),
            "revived_vs_global": round(revived, 5),
            "rel_mse_vs_global": round(mse_b / max(mse_g, 1e-12), 4),
            "scale_cv": round(cv, 4),
        }
    stats["block"] = per_wn
    stats["mse_global"] = mse_g
    return stats


def act_snr(x, bits, block):
    """SNR (dB) of quantizing x with the production path. block=None => global."""
    r = range_from_bits(bits)
    if block is None:
        s = r[1] / x.abs().max().clamp(min=1e-8)
        xq = round_clamp(x * s, r) / s
    else:
        xq, _ = round_clamp_blockwise(x, r, block_size=block)
    mse = ((xq - x) ** 2).mean().item()
    var = x.var().item()
    if mse <= 0 or var <= 0:
        return None
    return 10.0 * torch.log10(torch.tensor(var / mse)).item()


def range_from_bits(bits):
    from math import ceil
    return (ceil(-2 ** (bits - 1)), ceil(2 ** (bits - 1) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", default="allenai/Dolci-Instruct-SFT")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = Path(args.model).name
    out_path = args.out or str(HERE / "results" / "probes" / f"{name}.json")
    print(f"[probe] {name} -> {out_path}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device)
    model.eval()

    # ---- weight stats (pure tensor math, no forward)
    linears = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and m.weight.dim() == 2]
    print(f"  {len(linears)} Linear layers")
    w_results = {}
    for i, (lname, m) in enumerate(linears):
        w_results[lname] = weight_stats(m.weight)
        if (i + 1) % 25 == 0:
            print(f"    weights {i + 1}/{len(linears)}")

    # ---- activation stats via hooks on Linear inputs
    batches = get_batches(args, model)
    captured = {}
    hooks = []

    def mk_hook(lname):
        def hook(mod, inp, out):
            x = inp[0].detach().float()
            captured.setdefault(lname, []).append(x)
        return hook

    for lname, m in linears:
        hooks.append(m.register_forward_hook(mk_hook(lname)))
    with torch.no_grad():
        for b in batches:
            model(**b)
    for h in hooks:
        h.remove()

    a_results = {}
    for lname, xs in captured.items():
        x = torch.cat([xx.reshape(-1, xx.shape[-1]) for xx in xs])  # (tokens, feat)
        x = x[torch.randperm(x.shape[0], device=x.device)[:65536]]  # subsample tokens
        per = {}
        # outlier structure
        var = x.var(dim=0, unbiased=False)
        mu = x.mean(dim=0)
        kurt = ((x - mu) ** 4).mean(dim=0) / (var ** 2 + 1e-12)
        mx = x.abs().max(dim=0).values
        sig = var.sqrt().clamp(min=1e-12)
        per["kurtosis_mean"] = round(kurt.mean().item(), 3)
        per["kurtosis_p90"] = round(kurt.quantile(0.9).item(), 3)
        per["max_over_sigma_mean"] = round((mx / sig).mean().item(), 3)
        # SNR lattice
        snr = {}
        for bits in ACT_BITS:
            for block in ACT_BLOCKS:
                key = f"b{bits}_{block if block else 'full'}"
                snr[key] = round(act_snr(x, bits, block) or float("nan"), 2)
        per["snr_db"] = snr
        a_results[lname] = per

    result = {"model": name, "n_linears": len(linears),
              "weights": w_results, "activations": a_results,
              "config": {"batches": args.batches, "batch_size": args.batch_size,
                          "seq_len": args.seq_len, "dataset": args.dataset}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out_path + ".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(out_path)
    print(f"  wrote {out_path}")


def get_batches(args, model):
    """A few real Dolci batches, tokenized with the model's own tokenizer."""
    from transformers import AutoTokenizer
    import study

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.chat_template is None:
        tok.chat_template = study.OLMO_CHAT_TEMPLATE
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cache = HERE / "cache" / f"pool_probe_{Path(args.model).name}.pt"
    examples = study.build_or_load_pool(
        args.dataset, None, tok, args.seq_len, args.batches * args.batch_size + 8,
        str(cache))
    ids = [e["input_ids"][:args.seq_len] for e in examples[:args.batches * args.batch_size]]
    out = []
    for i in range(0, len(ids), args.batch_size):
        chunk = ids[i:i + args.batch_size]
        mx = max(len(x) for x in chunk)
        input_ids = torch.tensor([x + [tok.pad_token_id] * (mx - len(x)) for x in chunk],
                                 device=model.device)
        attn = torch.tensor([[1] * len(x) + [0] * (mx - len(x)) for x in chunk],
                            device=model.device)
        out.append({"input_ids": input_ids, "attention_mask": attn,
                    "labels": input_ids.clone()})
    return out


if __name__ == "__main__":
    main()
