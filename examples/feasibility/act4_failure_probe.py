#!/usr/bin/env python3
"""
Track D — 4-bit activation FAILURE MAP: when does 4-bit act quant fail?

Zero training. Ternary weights (w32) are fixed; the swept axis is activations.
Two instruments in one script:

  stats pass  — hook every nn.Linear input on the plain bf16 model, stream N
                val batches, and for each (bits, block) config quantize the
                captured tensors OFFLINE (round_clamp_blockwise, the same
                operator BitLinear uses). Records per-layer SNR/MSE, the
                per-block SNR distribution (p10/p50, frac below the ~18-20 dB
                absorption threshold), and config-independent tensor shape
                statistics (max/sigma, kurtosis, outlier-channel fraction)
                as candidate failure predictors.

  loss pass   — for each config, BitLinear-replace the model with TERNARY w32
                weights + the activation config (ptq_test.make_model, the x
                mode) and measure val loss on the same split. Locates the
                cliff in block-size space end to end.

Data: Dolci-Instruct-SFT stream-order pool, same machinery as study.py.
NOTE: the probe builds its own small pool (default 2048) with stream-order
slices, so its val slice is protocol-consistent in ordering but not the same
rows as the QAT runs' 20k/4k/4k splits. Treat absolute losses as
probe-relative; deltas across configs are the signal.

Usage:
  python act4_failure_probe.py --model google/gemma-3-270m-pt --tag gemma3-270m
  python act4_failure_probe.py --model HuggingFaceTB/SmolLM2-135M --tag smollm2-135m --stats-only
Results: results/act4_failure_<tag>.json (resumable: stats cached, loss per config).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import study  # noqa: E402
import ptq_test  # noqa: E402
from bitlinear.bitlinear import round_clamp_blockwise  # noqa: E402

ABSORPTION_DB = 18.0   # from Phase 4/6: SNR below ~18-20 dB starts costing loss
WEIGHT_BLOCK = 32      # ternary weights fixed at w32 (deployable family)


def pick_device():
    """Least-used GPU by free memory (this box shares 4x 2080 Ti)."""
    free = []
    for i in range(torch.cuda.device_count()):
        try:
            t, u = torch.cuda.mem_get_info(i)
            free.append((u, i))
        except Exception:
            continue
    if not free:
        return "cpu"
    return f"cuda:{min(free)[1]}"


# ---------------------------------------------------------------- stats pass

def tensor_shape_stats(x):
    """Config-independent per-tensor failure-predictor candidates (all dims flattened)."""
    flat = x.reshape(-1).float()
    mean = flat.mean()
    std = flat.std().clamp_min(1e-12)
    z = (flat - mean) / std
    kurt = (z ** 4).mean().item()
    mx = flat.abs().max().item()
    # channel view: outliers = channels whose absmax >> median channel absmax
    ch = x.abs().amax(dim=-1).float().squeeze()  # (batch*seq,)
    if ch.numel() > 1:
        med = ch.median()
        out_frac = (ch > 8 * med.clamp_min(1e-12)).float().mean().item()
    else:
        out_frac = 0.0
    return {"max_over_std": mx / std.item(), "kurtosis": kurt, "outlier_chan_frac_8x": out_frac}


def blockwise_probe(x, rng, block_size):
    """Quantize x offline exactly like BitLinear does; return per-layer error and
    per-block SNR distribution summaries."""
    if block_size == "full":
        # per-tensor AbsMax path (BitLinear mx=False): one scale for the tensor
        s = max(abs(rng[0]), abs(rng[1])) / x.abs().amax().clamp_min(1e-8)
        q = torch.clamp((x * s).round(), rng[0], rng[1]) / s
    else:
        q, _ = round_clamp_blockwise(x, rng, block_size=block_size)
    err = (x - q).float()
    sig_sq = x.float().pow(2).sum().item()
    err_sq = err.pow(2).sum().item()
    snr_db = 10 * torch.log10(torch.tensor(sig_sq / max(err_sq, 1e-30))).item()
    # per-block SNR distribution ("full" = one block per tensor)
    *bd, feat = x.shape
    if block_size == "full":
        b_snr_db = torch.tensor([snr_db], device=x.device)
    else:
        nb = (feat + block_size - 1) // block_size
        pad = nb * block_size - feat
        xp = torch.nn.functional.pad(x.float(), (0, pad))
        xp = xp.view(*bd, nb, block_size)
        ep = torch.nn.functional.pad(err, (0, pad)).view(*bd, nb, block_size)
        b_sig = xp.pow(2).sum(-1)
        b_err = ep.pow(2).sum(-1)
        b_snr_db = 10 * torch.log10((b_sig / b_err.clamp_min(1e-30)).clamp_min(1e-30))
    # quantile on a flat subsample (full sort per batch is the bottleneck)
    flat = b_snr_db.reshape(-1)
    if flat.numel() > 200_000:
        flat = flat[torch.randperm(flat.numel(), device=flat.device)[:200_000]]
    return {
        "snr_db": snr_db,
        "block_snr_p10": b_snr_db.quantile(0.10).item(),
        "block_snr_p50": b_snr_db.quantile(0.50).item(),
        "frac_blocks_below_thresh": (b_snr_db < ABSORPTION_DB).float().mean().item(),
    }


def run_stats_pass(model, loader, device, n_batches, cfg_keys, grid):
    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    print(f"  stats pass: {len(lin)} Linear inputs, {n_batches} batches, "
          f"{len(grid)} act configs")
    acc = {}   # name -> cfg_key -> running sums
    shape = {}  # name -> running shape stats
    counts = {}

    def hook(name):
        def fn(mod, args):
            x = args[0].detach()
            if name not in acc:
                acc[name] = {key: {"sig": 0.0, "err": 0.0, "n": 0,
                                   "bp10": 0.0, "bp50": 0.0, "bfrac": 0.0,
                                   "mse": 0.0}
                             for key in cfg_keys}
                shape[name] = {"m0": 0.0, "m1": 0.0, "m2": 0.0, "m3": 0.0,
                               "m4": 0.0, "mx": 0.0, "ch8x": 0.0, "n": 0}
            s = shape[name]
            flat = x.float().reshape(-1)
            n = flat.numel()
            mean = flat.mean()
            std = flat.std().clamp_min(1e-12)
            z = (flat - mean) / std
            s["m0"] += n
            s["m1"] += (z ** 1).sum().item()
            s["m2"] += (z ** 2).sum().item()
            s["m4"] += (z ** 4).sum().item()
            s["mx"] = max(s["mx"], (flat.abs().max() / std).item())
            ch = x.abs().amax(dim=-1).float().reshape(-1)
            med = ch.median().clamp_min(1e-12)
            s["ch8x"] += (ch > 8 * med).float().sum().item()
            s["n"] += ch.numel()
            for k, (bits, blk) in zip(cfg_keys, grid):
                rng = study.range_from_bits(bits)
                r = blockwise_probe(x, rng, blk)
                a = acc[name][k]
                a["sig"] += r["snr_db"]
                a["bp10"] += r["block_snr_p10"]
                a["bp50"] += r["block_snr_p50"]
                a["bfrac"] += r["frac_blocks_below_thresh"]
                a["n"] += 1
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in lin]
    base = getattr(model, "model", model)  # skip the LM head (huge logits)
    try:
        it = iter(loader)
        for i in range(n_batches):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                base(**inputs)
            print(f"    stats batch {i + 1}/{n_batches}", flush=True)
    finally:
        for h in handles:
            h.remove()

    # proper aggregate: recompute per-batch snr was averaged; keep batch-mean SNR
    # (batch-mean of SNR_db is fine for ranking; err/sig totals kept too)
    out = {}
    for name, cfgs in acc.items():
        s = shape[name]
        n_tok = max(s["m0"], 1)
        m1, m2, m4 = s["m1"], s["m2"], s["m4"]
        mu, var = m1 / n_tok, max(m2 / n_tok - (m1 / n_tok) ** 2, 1e-12)
        kurt = m4 / n_tok / (var ** 2)
        entry = {
            "shape": {"max_over_std": s["mx"], "kurtosis": kurt,
                      "outlier_chan_frac_8x": s["ch8x"] / max(s["n"], 1)},
            "configs": {},
        }
        for k, a in cfgs.items():
            if a["n"]:
                entry["configs"][k] = {
                    "snr_db": a["sig"] / a["n"],
                    "block_snr_p10": a["bp10"] / a["n"],
                    "block_snr_p50": a["bp50"] / a["n"],
                    "frac_blocks_below_thresh": a["bfrac"] / a["n"],
                }
        out[name] = entry
    return out


# ------------------------------------------------------------------ loss pass

def run_loss_pass(model_path, device, loader, n_batches, grid, tag, out_file,
                  weight_mode="ternary"):
    results = {}
    key = f"loss_pass_{weight_mode}"
    if out_file.exists():
        results = json.load(open(out_file)).get(key, {})
    for bits, blk in grid:
        name = f"act{bits}_block{blk}"
        if name in results:
            print(f"  loss {name}: cached ({results[name]['val_loss']:.4f})")
            continue
        model = ptq_test.make_model(model_path, device, weights=weight_mode,
                                    act_bits=bits,
                                    act_block=None if blk == "full" else int(blk))
        tot, n = 0.0, 0
        it = iter(loader)
        for _ in range(n_batches):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k2: v.to(device) for k2, v in batch.items()}
            with torch.no_grad():
                out = model(**batch)
            tot += out.loss.item() * batch["input_ids"].shape[0]
            n += batch["input_ids"].shape[0]
        vl = tot / max(n, 1)
        results[name] = {"val_loss": vl}
        print(f"  loss {name}: {vl:.4f}")
        doc = json.load(open(out_file)) if out_file.exists() else {}
        doc[key] = results
        json.dump(doc, open(out_file, "w"), indent=1)
        del model
        torch.cuda.empty_cache()
    return results


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--pool-size", type=int, default=2048)
    ap.add_argument("--n-batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--blocks", default="full,256,128,64,32,16,8")
    ap.add_argument("--bits", default="4,8")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--loss-only", action="store_true")
    ap.add_argument("--weight-mode", default="ternary", choices=["ternary", "bf16"],
                    help="loss-pass weights: 'ternary' (saturated, see Phase 4) "
                         "or 'bf16' (clean activation-cost curve)")
    args = ap.parse_args()
    tag = args.tag or Path(args.model).name
    device = args.device or pick_device()
    print(f"device: {device}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.chat_template is None:
        tok.chat_template = study.OLMO_CHAT_TEMPLATE   # same fallback as study.py
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    blocks = [b if b == "full" else int(b) for b in args.blocks.split(",")]
    bits_list = [int(b) for b in args.bits.split(",")]
    grid = [(bits, blk) for bits in bits_list for blk in blocks]
    cfg_keys = [f"b{bits}_blk{blk}" for bits, blk in grid]

    # data: stream-order pool + stream-order slices (probe-scale, see docstring)
    examples = study.build_or_load_pool(
        "allenai/Dolci-Instruct-SFT", ".", tok, 1024, args.pool_size,
        HERE / "cache" / f"pool_probe_{tag}.pt")
    n_train, n_val = args.pool_size // 2, args.pool_size // 4
    tr, va, te = study.load_or_make_splits(
        HERE / "splits" / f"probe_{tag}.json", args.pool_size,
        n_train, n_val, n_val, 42, {"probe": True})
    val_ds = torch.utils.data.DataLoader(
        study.PoolDataset(examples, va), batch_size=args.batch_size,
        collate_fn=lambda b: study.collate_fn(b, tok.pad_token_id))

    out_file = HERE / "results" / f"act4_failure_{tag}.json"
    out_file.parent.mkdir(exist_ok=True)
    out = json.load(open(out_file)) if out_file.exists() else {}

    if not args.loss_only:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16).to(device)
        model.config.use_cache = False
        model.eval()
        stats = run_stats_pass(model, val_ds, device, args.n_batches,
                               cfg_keys, grid)
        out["stats_pass"] = {"absorption_db": ABSORPTION_DB,
                             "grid": cfg_keys, "layers": stats}
        json.dump(out, open(out_file, "w"), indent=1)
        print(f"  stats pass -> {out_file}")
        del model
        torch.cuda.empty_cache()

    if not args.stats_only:
        # batch 1: gemma3's 262k-vocab logits dominate memory on 11GB GPUs
        loss_loader = torch.utils.data.DataLoader(
            study.PoolDataset(examples, va), batch_size=1,
            collate_fn=lambda b: study.collate_fn(b, tok.pad_token_id))
        loss = run_loss_pass(args.model, device, loss_loader, 48,
                             grid, tag, out_file, weight_mode=args.weight_mode)
        out[f"loss_pass_{args.weight_mode}"] = loss
        json.dump(out, open(out_file, "w"), indent=1)
        print(f"  loss pass -> {out_file}")


if __name__ == "__main__":
    main()
