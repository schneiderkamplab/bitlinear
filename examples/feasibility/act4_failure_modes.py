#!/usr/bin/env python3
"""
Track D-b — WHY does 4-bit activation quantization fail?

Runs the failure-mode hierarchy on captured activations. For every Linear
input tensor and each config (4-bit block-32, 4-bit per-tensor, 8-bit
control), quantizes each block several ways and decomposes the error:

  absmax    the deployed quantizer: per-block AbsMax scale (BitLinear's own)
  clip      per-block scale set to c*sigma, outliers clamped (best c in a grid)
  oracle    per-block MSE-optimal scale from a grid search — the ceiling of
            what ANY single per-block scale can achieve
  fp4e2m1   true FP4 codebook {0,+-0.5,+-1,+-1.5,+-2,+-3,+-4,+-6} at its own
            per-block scale — tests alphabet GEOMETRY, not scale quality

Reads the gaps as failure modes:
  outlier-share  = SNR(oracle) - SNR(absmax)    scale misallocated by outliers;
                                                recoverable by smarter scaling
  floor-gap      = ~25.8 dB theory - SNR(oracle) irreducible at 16 uniform
                                                levels => expressiveness
  fp4-delta      = SNR(fp4) - SNR(absmax)       does geometric alphabet help?
  tail-err-frac  = err^2 on |x|>4sigma / total  direct outlier attribution

Zero training; same pool/probe protocol as act4_failure_probe.py.
Usage:
  python act4_failure_modes.py --model google/gemma-3-270m --tag gemma3-270m
Results: results/act4_modes_<tag>.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import study  # noqa: E402
from bitlinear.bitlinear import round_clamp_blockwise  # noqa: E402

# e2m1 codebook levels and decision boundaries (midpoints in log space)
FP4_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
HEADROOMS = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0]
SQNR_4BIT_DB = 25.8   # 6.02*4 + 1.76, ideal uniform quantizer
TAIL_SIGMA = 4.0

CONFIGS = [("b4_blk32", 4, 32), ("b4_blkfull", 4, None), ("b8_blkfull", 8, None)]


def _blocks(xf, blk):
    """(*bd, feat) -> (*bd, nb, blk); blk=None -> per-tensor (*bd, 1, feat)."""
    *bd, feat = xf.shape
    if blk is None:
        return xf.reshape(*bd, 1, feat), 0, feat
    nb = (feat + blk - 1) // blk
    pad = nb * blk - feat
    return F.pad(xf, (0, pad)).view(*bd, nb, blk), pad, feat


def block_max(xf, blk):
    if blk is None:
        return xf.abs().amax()          # true per-tensor scalar
    bp, _, _ = _blocks(xf.abs(), blk)
    return bp.amax(dim=-1)          # (*bd, nb)


def block_sigma(xf, blk):
    if blk is None:
        return xf.std().clamp_min(1e-8)
    bp, _, _ = _blocks(xf, blk)
    return bp.std(dim=-1).clamp_min(1e-8)


def quantize_absmax(xf, quant_max, blk):
    if blk is None:
        s = quant_max / xf.abs().amax().clamp_min(1e-8)
        return torch.clamp((xf * s).round(), -quant_max, quant_max) / s
    q, _ = round_clamp_blockwise(xf, (-quant_max, quant_max), block_size=blk)
    return q


def quantize_scaled(xf, blk, target, quant_max):
    """Scale blocks so `target` (shape (*bd, nb), or scalar for blk=None)
    maps to quant_max. Generalizes AbsMax (target=block max) and clipping
    (target=c*sigma)."""
    *bd, feat = xf.shape
    if blk is None:
        s = quant_max / target.clamp_min(1e-8)
        return torch.clamp((xf * s).round(), -quant_max, quant_max) / s
    bp, pad, feat_eff = _blocks(xf, blk)
    s = quant_max / target.reshape(*bd, -1, 1).clamp_min(1e-8)
    q = torch.clamp((bp * s).round(), -quant_max, quant_max)
    out = (q / s).reshape(*bd, -1)
    return out[..., :feat] if pad else out


def quantize_fp4(xf, blk):
    """True e2m1 codebook, per-block scale from block max (max level = 6)."""
    bp, pad, feat = _blocks(xf, blk)
    lv = FP4_LEVELS.to(xf.device)
    bo = FP4_BOUNDS.to(xf.device)
    if blk is None:
        bmax = xf.abs().amax().clamp_min(1e-8)      # true per-tensor scalar
    else:
        bmax = bp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    y = bp / (bmax / 6.0)
    idx = torch.bucketize(y.abs(), bo)
    q = lv[idx] * y.sign()
    out = (q * (bmax / 6.0)).reshape(*xf.shape[:-1], -1)
    return out[..., :feat] if pad else out


def snr_db(xf, q):
    err = (xf - q).float()
    sig = xf.float().pow(2).sum().clamp_min(1e-30)
    e = err.pow(2).sum().clamp_min(1e-30)
    return (10 * torch.log10(sig / e)).item(), e.item()


def decompose(x, bits, blk):
    """All counterfactual quantizers for one captured tensor."""
    quant_max = abs(study.range_from_bits(bits)[0])
    xf = x.float()
    # --- absmax (deployed)
    q1 = quantize_absmax(xf, quant_max, blk)
    s_abs, e_abs = snr_db(xf, q1)
    # --- clipped scale: per-block sigma * headroom c
    s_clip = -1e9
    sig_blk = block_sigma(xf, blk)
    for c in HEADROOMS:
        qc = quantize_scaled(xf, blk, sig_blk * c, quant_max)
        s_c, _ = snr_db(xf, qc)
        s_clip = max(s_clip, s_c)
    # --- oracle scale: per-block headroom grid on block max
    s_oracle = -1e9
    bm = block_max(xf, blk)
    for m in HEADROOMS + [32.0, 64.0]:
        qo = quantize_scaled(xf, blk, bm / m, quant_max)
        s_o, _ = snr_db(xf, qo)
        s_oracle = max(s_oracle, s_o)
    # --- fp4 codebook
    q4 = quantize_fp4(xf, blk)
    s_fp4, _ = snr_db(xf, q4)
    # --- victim-side attribution (absmax quantizer): the outlier itself maps
    # exactly to quant_max (error ~0); the damage lands on the bulk of its
    # block/tensor. Measure err^2 on non-outlier elements, and (block case)
    # err^2 concentrated in high-max blocks.
    sigma = xf.std()
    bulk = ~(xf.abs() > TAIL_SIGMA * sigma)
    e_bulk = ((xf - q1) ** 2 * bulk).sum().item()
    res = {
        "snr_absmax": s_abs, "snr_clip": s_clip, "snr_oracle": s_oracle,
        "snr_fp4e2m1": s_fp4,
        "outlier_share_db": s_oracle - s_abs,
        "floor_gap_db": (SQNR_4BIT_DB - s_oracle) if bits == 4 else None,
        "bulk_err_frac": e_bulk / max(e_abs, 1e-30),
    }
    if blk is not None:
        bp, _, _ = _blocks(xf, blk)
        q1b, _, _ = _blocks(q1, blk)
        eb = (bp - q1b).pow(2).sum(-1)
        mb = bp.abs().amax(-1)
        med = mb.median().clamp_min(1e-8)
        hi = mb > 4 * med
        res["outlier_block_err_frac"] = (
            (eb[hi].sum() / eb.sum().clamp_min(1e-30)).item()
            if hi.any() else 0.0)
        res["outlier_block_frac"] = hi.float().mean().item()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    tag = args.tag or Path(args.model).name
    if args.device is None:
        free = [(torch.cuda.mem_get_info(i)[0], i)
                for i in range(torch.cuda.device_count())]
        device = f"cuda:{min(free)[1]}"
    else:
        device = args.device
    print(f"device: {device}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.chat_template is None:
        tok.chat_template = study.OLMO_CHAT_TEMPLATE   # same fallback as study.py
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = study.build_or_load_pool(
        "allenai/Dolci-Instruct-SFT", ".", tok, 1024, 2048,
        HERE / "cache" / f"pool_probe_{tag}.pt")
    _, va, _ = study.load_or_make_splits(
        HERE / "splits" / f"probe_{tag}.json", 2048, 1024, 512, 512,
        42, {"probe": True})
    loader = torch.utils.data.DataLoader(
        study.PoolDataset(examples, va), batch_size=args.batch_size,
        collate_fn=lambda b: study.collate_fn(b, tok.pad_token_id))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    model.eval()

    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    acc = {}

    def hook(name):
        def fn(mod, a):
            x = a[0].detach()
            if name not in acc:
                acc[name] = {k: [] for k, _, _ in CONFIGS}
            for key, bits, blk in CONFIGS:
                acc[name][key].append((decompose(x, bits, blk), x.numel()))
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in lin]
    base = getattr(model, "model", model)  # skip the LM head (huge logits)
    it = iter(loader)
    with torch.no_grad():
        for _ in range(args.n_batches):
            try:
                batch = next(it)
            except StopIteration:
                break
            inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
            base(**inputs)
    for h in handles:
        h.remove()

    # numel-weighted aggregate per layer
    out = {}
    for name, cfgs in acc.items():
        entry = {}
        for key, rs in cfgs.items():
            tot = sum(w for _, w in rs)
            if not tot:
                continue
            fields = [f for f in rs[0][0] if rs[0][0][f] is not None]
            entry[key] = {f: sum(r[f] * w for r, w in rs) / tot for f in fields}
        out[name] = entry

    dest = HERE / "results" / f"act4_modes_{tag}.json"
    dest.parent.mkdir(exist_ok=True)
    json.dump({"configs": [k for k, _, _ in CONFIGS],
               "sqnr_4bit_db": SQNR_4BIT_DB, "layers": out},
              open(dest, "w"), indent=1)
    print(f"wrote {dest}")

    def mtype(n):
        for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                  "up_proj", "down_proj"):
            if t in n:
                return t
        return "other"
    agg = {}
    for name, cfgs in out.items():
        for key, v in cfgs.items():
            agg.setdefault((mtype(name), key), []).append(v)
    print(f"\n{'module':10s} {'config':10s} {'absmax':>7s} {'clip':>7s} "
          f"{'oracle':>7s} {'fp4':>7s} {'outl.sh':>8s} {'blk.fr':>7s} {'bulk.fr':>7s}")
    for (t, key), vs in sorted(agg.items()):
        def m(f):
            vals = [v[f] for v in vs if f in v]
            return sum(vals) / len(vals) if vals else float("nan")
        print(f"{t:10s} {key:10s} {m('snr_absmax'):7.1f} {m('snr_clip'):7.1f} "
              f"{m('snr_oracle'):7.1f} {m('snr_fp4e2m1'):7.1f} "
              f"{m('outlier_share_db'):8.1f} {m('outlier_block_frac'):7.3f} "
              f"{m('bulk_err_frac'):7.3f}")


if __name__ == "__main__":
    main()
