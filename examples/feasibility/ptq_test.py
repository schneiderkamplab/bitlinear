#!/usr/bin/env python3
"""
Track C — PTQ factorial: post-training quantization, ZERO training.

Quantize a pretrained model post-hoc and measure val loss immediately.
Discriminates "expressiveness" (block scales help with no optimizer at all)
from "trainability" (they only help once trained).

Configs:
  bf16 reference
  weights mode: ternary weights, global scale vs block wN {8,16,32,64,128},
                activations unquantized
  acts mode:    bf16 weights, activation quant at bits {4,8} x block {full,16,32,64}
  x mode:       ternary_w32 weights x activation quant (the practical lattice)

Usage:
  ~/miniforge3/bin/python ptq_test.py --model /work/.../smollm2_135m \
      [--tag smollm2-135m] [--batches 24] [--mode both]
Results append to results/ptq_<tag>.json (resumable per config).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from bitlinear.bitlinear import BitLinear  # noqa: E402
import study  # noqa: E402

TERNARY = dict(weight_range=(-1, 1), weight_measure="AbsMean", strategy="round_clamp",
               norm="LayerNorm", lambda_=1.0)


def make_model(path, device, weights="bf16", weight_block=None, weight_residual=False,
               act_bits=None, act_block=None, weight_int=None):
    """BitLinear-ized model for one PTQ config (or plain bf16 if weights='bf16'
    and act_bits is None). weight_block may be an int (blocks along
    in_features), 'row'/'col' (per-row/per-column scales), or a (h, w) 2D tile.
    weight_residual may be True (2 passes) or an int = number of passes.
    weight_int selects the uniform int-N weights control (AbsMax scale)."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                 device_map=device)
    model.config.use_cache = False
    if weights == "bf16" and act_bits is None:
        model.eval()
        return model
    kw = dict(TERNARY)
    if weights == "bf16":
        kw["weight_measure"] = None
    else:
        if weight_int is not None:
            kw["weight_range"] = study.range_from_bits(weight_int)
            kw["weight_measure"] = "AbsMax"
        if weight_block is not None:
            kw["weight_block_size"] = weight_block
    if weight_residual:
        kw["weight_residual"] = weight_residual
    if act_bits is None:
        kw["activation_measure"] = None      # activations unquantized
        kw["mx"] = False
    else:
        kw["activation_range"] = act_bits
        kw["mx_activation_range"] = act_bits
        if act_block is None:
            kw["mx"] = False                 # global per-tensor AbsMax path
        else:
            kw["mx"] = True
            kw["mx_block_size"] = int(act_block)
    study.replace_modules(model, nn.Linear, BitLinear, kw)
    model.eval()
    return model


@torch.no_grad()
def val_loss(model, loader, device):
    tot, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        tot += out.loss.item() * batch["input_ids"].shape[0]
        n += batch["input_ids"].shape[0]
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--mode", default="both", choices=["weights", "acts", "both"])
    ap.add_argument("--batches", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", default="allenai/Dolci-Instruct-SFT")
    args = ap.parse_args()

    tag = args.tag or Path(args.model).name
    out_path = HERE / "results" / f"ptq_{tag}.json"
    rows, done = [], set()
    if out_path.exists():
        old = json.loads(out_path.read_text())
        rows, done = old["rows"], {r["config"] for r in old["rows"]}

    _state = {}

    def get_loader():
        if "loader" not in _state:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.model)
            if tok.chat_template is None:
                tok.chat_template = study.OLMO_CHAT_TEMPLATE
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            cache = HERE / "cache" / f"pool_ptq_{tag}.pt"
            examples = study.build_or_load_pool(
                args.dataset, None, tok, args.seq_len,
                args.batches * args.batch_size + 8, str(cache))
            ds = study.PoolDataset(examples[:args.batches * args.batch_size],
                                   list(range(args.batches * args.batch_size)))
            _state["loader"] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                collate_fn=lambda b: study.collate_fn(b, tok.pad_token_id))
        return _state["loader"]

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tag": tag, "rows": rows}, indent=1))
        tmp.rename(out_path)

    def run(cfg_name, **kw):
        if cfg_name in done:
            print(f"[skip] {cfg_name}")
            return
        model = make_model(args.model, args.device, **kw)
        loss = val_loss(model, get_loader(), args.device)
        del model
        torch.cuda.empty_cache()
        rows.append({"config": cfg_name, "val_loss": round(loss, 4)})
        done.add(cfg_name)
        print(f"  {cfg_name:28s} val {loss:.4f}", flush=True)
        save()

    if "bf16" not in done:
        run("bf16", weights="bf16")

    if args.mode in ("weights", "both"):
        run("ternary_global", weights="ternary", weight_block=None)
        for wb in [8, 16, 32, 64, 128]:
            run(f"ternary_w{wb}", weights="ternary", weight_block=wb)
        # block-size curve continuation toward the per-row limit
        for wb in [256, 512, 1024]:
            run(f"ternary_w{wb}", weights="ternary", weight_block=wb)
        # partition geometry: per-row / per-column / 2D tiles
        run("ternary_wrow", weights="ternary", weight_block="row")
        run("ternary_wcol", weights="ternary", weight_block="col")
        run("ternary_w32x32", weights="ternary", weight_block=(32, 32))
        run("ternary_w64x64", weights="ternary", weight_block=(64, 64))
        # alphabet enrichment: per-block residual ternary (two ternary passes)
        run("ternary_wr32", weights="ternary", weight_block=32, weight_residual=True)
        run("ternary_wr128", weights="ternary", weight_block=128, weight_residual=True)
        # the bits-vs-accuracy ladder: 3rd and 4th ternary pass (+1.58 bits each)
        run("ternary_wr32p3", weights="ternary", weight_block=32, weight_residual=3)
        run("ternary_wr128p3", weights="ternary", weight_block=128, weight_residual=3)
        run("ternary_wr32p4", weights="ternary", weight_block=32, weight_residual=4)
        # uniform int-weights controls (the bits-matched opponents)
        run("int4_w32", weights="ternary", weight_int=4, weight_block=32)
        run("int4_w128", weights="ternary", weight_int=4, weight_block=128)
        run("int8_w32", weights="ternary", weight_int=8, weight_block=32)

    if args.mode in ("acts", "both"):
        for bits in [4, 8]:
            for block in [None, 16, 32, 64]:
                run(f"act_{bits}bit_{block if block else 'full'}",
                    weights="bf16", act_bits=bits, act_block=block)

    if args.mode == "both":
        for bits in [4, 8]:
            for block in [None, 32]:
                run(f"w32_act{bits}_{block if block else 'full'}",
                    weights="ternary", weight_block=32, act_bits=bits, act_block=block)
                # fair comparison: global-scale weights under the SAME activation
                # path (both then include BitLinear's internal LayerNorm)
                run(f"ternaryglobal_act{bits}_{block if block else 'full'}",
                    weights="ternary", weight_block=None, act_bits=bits, act_block=block)

    print(f"\n== PTQ summary ({tag}) ==")
    for r in sorted(rows, key=lambda r: r["config"]):
        print(f"  {r['config']:28s} {r['val_loss']:.4f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
