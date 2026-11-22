#!/usr/bin/env python3
"""
Weight ternary fidelity analysis: is more of the matrix mapped to the
"correct" ternary value when the AbsMean scale is per-block instead of global?

For every Linear weight matrix W (out_features x in_features) of a pretrained
model, blocks along the contraction dim (in_features, MX convention), compare:

  global     one AbsMean scale for the whole matrix (current BitLinear default)
  blockN     per-block AbsMean scale, blocks of N along in_features

Per scheme and block size:
  nonzero_frac     fraction of weights surviving as +-1
  dead_frac        fraction of blocks that quantize to all-zero ("dead blocks")
  rel_mse / snr    ||W - Wq||^2 / ||W||^2 and 10log10(||W||^2/||W-Wq||^2)
  oracle_mse       best achievable MSE for that partition (scale grid search)
  correct_frac     fraction of weights whose ternary LEVEL matches the oracle's
                   (i.e. quantized to the "correct" value: same zero/nonzero
                   decision AND same sign)

Cross-scheme (block32 vs global):
  agree / revive (0 -> +-1) / kill (+-1 -> 0) / signflip

Runs on CPU only (safe to run next to the GPU training queue). Streams tensors
straight from the safetensors shards so the full 7B never sits in RAM.

Usage:
  python3 analysis_weights.py --model /path/to/model \
      --out results/weight_block_analysis.json [--block-sizes 16 32 64 128]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

# scale multipliers t applied on top of the AbsMean scale, for the oracle search
ORACLE_GRID = np.round(np.linspace(0.25, 3.0, 28), 4).astype(np.float32)

def parse_name(name):
    """('model.layers.12.mlp.down_proj.weight') -> (depth or None, kind)."""
    if "lm_head" in name:
        return None, "lm_head"
    m = re.search(r"layers\.(\d+)\.", name)
    depth = int(m.group(1)) if m else None
    if "mlp" in name:
        return depth, "mlp"
    if "attn" in name:
        return depth, "attn"
    return depth, "other"


def analyze_matrix(W, block_sizes):
    """W: float32 (out, in). Returns dict of metrics."""
    out_f, in_f = W.shape
    res = {"shape": [out_f, in_f]}
    w_norm = float((W * W).sum())
    if w_norm <= 0:
        return None

    assignments = {}
    for scheme in ["global"] + [f"block{b}" for b in block_sizes]:
        if scheme == "global":
            units = [(slice(None), slice(None))]  # one unit = whole matrix
            unit_axes = None
        else:
            b = int(scheme[5:])
            nb = (in_f + b - 1) // b
            pad = nb * b - in_f
            Wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
            units_shape = (out_f, nb, b) if pad == 0 else (out_f, nb, b)
            Wp3 = Wp.reshape(out_f, nb, b)[:, :, :]
            # mask tail padding of the last block
            valid = np.ones((nb, b), dtype=bool)
            if pad:
                valid[-1, b - pad:] = False
            globals()[f"_tmp_{scheme}"] = (Wp3, valid, nb)
            assignments[scheme] = _analyze_partitioned(Wp3, valid, nb, W, w_norm,
                                                       scheme, out_f, in_f)
            continue
        # global partition
        assignments[scheme] = _analyze_global(W, w_norm)

    res.update(assignments)

    # cross-scheme block32 vs global (first two rows of the ternary code)
    if "block32" in assignments and "global" in assignments:
        qg = assignments["global"]["_q"]
        qb = assignments["block32"]["_q"]
        if qg.shape == qb.shape:
            diff = qg != qb
            n = qg.size
            res["cross32"] = {
                "agree_frac": float(1.0 - diff.mean()),
                "revive_frac": float(((qg == 0) & (qb != 0)).sum() / n),
                "kill_frac": float(((qg != 0) & (qb == 0)).sum() / n),
                "signflip_frac": float(((qg * qb) < 0).sum() / n),
            }
    # drop the raw ternary codes before serialization
    for scheme in list(res):
        if isinstance(res[scheme], dict) and "_q" in res[scheme]:
            del res[scheme]["_q"]
    return res


def _levels(q, W, w_norm):
    """Fidelity of ternary code q (same shape as W) to W."""
    err = float(((W - q) ** 2).sum())
    nz = float((q != 0).mean())
    return err, nz


def _analyze_global(W, w_norm):
    out_f, in_f = W.shape
    m = float(np.abs(W).mean())
    s = 1.0 / max(m, 1e-12)
    a = W * s
    q = np.clip(np.rint(a), -1, 1)
    err, nz = _levels(q / s, W, w_norm)
    out = {
        "nonzero_frac": nz,
        "dead_frac": None,  # no blocks
        "rel_mse": err / w_norm,
        "snr_db": 10 * np.log10(w_norm / max(err, 1e-30)),
        "_q": q,
    }
    # oracle: single scale for the whole matrix
    best = None
    for t in ORACLE_GRID:
        qt = np.clip(np.rint(a * t), -1, 1)
        e = float(((a - qt / t) ** 2).sum()) / (s * s)  # = ||W - q/(s t)||^2
        if best is None or e < best[1]:
            best = (t, e, qt)
    t, e, qt = best
    out["oracle_t"] = float(t)
    out["oracle_rel_mse"] = e / w_norm
    out["correct_frac"] = float((qt == q).mean())
    out["oracle_nonzero_frac"] = float((qt != 0).mean())
    return out


def _analyze_partitioned(Wp3, valid, nb, W_orig, w_norm, scheme, out_f, in_f):
    """Wp3: (out, nb, b) padded blocks; valid: (nb, b) mask of real elements.
    Returns metrics where the dequantized matrix is compared to the ORIGINAL W
    (padding excluded)."""
    b = Wp3.shape[-1]
    s = None
    absmean = np.abs(Wp3).sum(axis=-1, keepdims=True) / valid.sum(axis=-1, keepdims=True)
    s = 1.0 / np.maximum(absmean, 1e-12)  # (out, nb, 1)
    a = Wp3 * s  # scaled; padding is zero so contributes nothing
    q = np.clip(np.rint(a), -1, 1)
    # dequantized (padded) and strip padding for fidelity
    Wq3 = q / s
    Wq = Wq3.reshape(out_f, nb * b)[:, :in_f]
    err = float(((W_orig - Wq) ** 2).sum())
    qf = q.reshape(out_f, nb * b)[:, :in_f]
    nz = float((qf != 0).mean())
    # dead blocks: a block is dead if ALL its real elements quantize to zero
    qm = q.reshape(out_f, nb * b)[:, :in_f].reshape(out_f, nb, b)
    alive = (qm != 0).any(axis=-1)  # (out, nb)
    dead_frac = float(1.0 - alive.mean())
    out = {
        "nonzero_frac": nz,
        "dead_frac": dead_frac,
        "rel_mse": err / w_norm,
        "snr_db": 10 * np.log10(w_norm / max(err, 1e-30)),
        "_q": q.reshape(out_f, nb * b)[:, :in_f],
    }
    # oracle: per-block scale grid search (exact, on the real elements only)
    best_e = np.full((out_f, nb), np.inf, dtype=np.float64)
    best_q = np.zeros_like(q)
    best_t = np.ones((out_f, nb), dtype=np.float32)
    for t in ORACLE_GRID:
        qt = np.clip(np.rint(a * t), -1, 1)
        # per-element error in original units: (a - q/t)/s ; masked padding -> 0
        e = ((a - qt / t) ** 2) / (s * s)  # (out, nb, b)
        e = np.where(valid[None, :, :], e, 0.0)
        e_sum = e.sum(axis=-1)  # (out, nb)
        better = e_sum < best_e
        best_e = np.where(better, e_sum, best_e)
        best_q = np.where(better[..., None], qt, best_q)
        best_t = np.where(better, t, best_t)
    out["oracle_t"] = float(np.median(best_t))
    out["oracle_rel_mse"] = float(best_e.sum()) / w_norm
    qf = q.reshape(out_f, nb * b)[:, :in_f]
    qof = best_q.reshape(out_f, nb * b)[:, :in_f]
    out["correct_frac"] = float((qof == qf).mean())
    out["oracle_nonzero_frac"] = float((qof != 0).mean())
    return out


def iter_weight_tensors(model_dir):
    """Yield (name, ndarray float32) for every 2D weight in the safetensors shards."""
    import torch  # numpy cannot read bfloat16; torch can
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors found under {model_dir}")
    for f in files:
        with safe_open(f, framework="pt") as sf:
            for name in sf.keys():
                sl = sf.get_slice(name)
                if len(sl.get_shape()) != 2:
                    continue
                if not name.endswith(".weight"):
                    continue
                if "layernorm" in name.lower() or "norm" in name.lower():
                    continue
                if "embed" in name.lower():
                    continue
                yield name, sl[...].to(torch.float32).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--max-matrices", type=int, default=None,
                    help="limit number of matrices (for quick tests)")
    args = ap.parse_args()

    per_depth = {}
    rows = []
    n = 0
    t0 = time.time()
    for name, W in iter_weight_tensors(args.model):
        depth, kind = parse_name(name)
        r = analyze_matrix(W, args.block_sizes)
        if r is None:
            continue
        r = {"name": name, "depth": depth, "kind": kind, **r}
        rows.append(r)
        n += 1
        if args.max_matrices and n >= args.max_matrices:
            break
        if n % 25 == 0:
            print(f"  ... {n} matrices ({time.time() - t0:.0f}s)", flush=True)

    # aggregate: overall + by depth bucket + by kind
    def agg(sel):
        out = {"n_matrices": len(sel)}
        for scheme in ["global"] + [f"block{b}" for b in args.block_sizes]:
            keys = ["nonzero_frac", "dead_frac", "rel_mse", "snr_db",
                    "oracle_rel_mse", "correct_frac", "oracle_nonzero_frac"]
            d = {k: [] for k in keys}
            for r in sel:
                v = r.get(scheme)
                if not isinstance(v, dict):
                    continue
                for k in keys:
                    if v.get(k) is not None:
                        d[k].append(v[k])
            out[scheme] = {
                k: (float(np.mean(v)) if v else None) for k, v in d.items()
            }
        c32 = [r["cross32"] for r in sel if "cross32" in r]
        if c32:
            out["cross32"] = {k: float(np.mean([c[k] for c in c32]))
                              for k in c32[0]}
        return out

    layers = sorted({r["depth"] for r in rows if r["depth"] is not None})
    buckets = {}
    if layers:
        e = layers[: max(1, len(layers) // 3)]
        m = layers[len(layers) // 3: 2 * len(layers) // 3] or layers[-1:]
        l = layers[2 * len(layers) // 3:]
        buckets = {
            "early": agg([r for r in rows if r["depth"] in e]),
            "mid": agg([r for r in rows if r["depth"] in m]),
            "late": agg([r for r in rows if r["depth"] in l]),
        }

    result = {
        "model": str(args.model),
        "block_sizes": args.block_sizes,
        "oracle_grid": [float(x) for x in ORACLE_GRID],
        "n_matrices": n,
        "overall": agg(rows),
        "by_kind": {k: agg([r for r in rows if r["kind"] == k])
                    for k in sorted({r["kind"] for r in rows})},
        "by_depth": buckets,
        "per_matrix": rows,
        "elapsed_s": time.time() - t0,
    }

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(outp)

    # console summary
    print(f"\n{'=' * 100}\n  WEIGHT TERNARY FIDELITY  ({n} matrices, "
          f"{time.time() - t0:.0f}s)\n{'=' * 100}")
    ov = result["overall"]
    hdr = f"{'scheme':10s} {'nonzero':>8s} {'dead':>7s} {'relMSE':>9s} {'SNR dB':>7s} {'oracleMSE':>9s} {'correct':>8s}"
    print(hdr)
    for scheme in ["global"] + [f"block{b}" for b in args.block_sizes]:
        v = ov[scheme]
        print(f"{scheme:10s} {v['nonzero_frac']:8.3f} "
              f"{(v['dead_frac'] if v['dead_frac'] is not None else float('nan')):7.3f} "
              f"{v['rel_mse']:9.5f} {v['snr_db']:7.1f} {v['oracle_rel_mse']:9.5f} "
              f"{v['correct_frac']:8.3f}")
    if "cross32" in ov:
        c = ov["cross32"]
        print(f"\n  block32 vs global: agree {c['agree_frac']:.3f}  "
              f"revive(0->+-1) {c['revive_frac']:.4f}  kill {c['kill_frac']:.4f}  "
              f"signflip {c['signflip_frac']:.5f}")
    for bucket, v in buckets.items():
        if not v:
            continue
        print(f"\n  [{bucket}]")
        for scheme in ["global"] + [f"block{b}" for b in args.block_sizes]:
            x = v[scheme]
            print(f"    {scheme:10s} nonzero {x['nonzero_frac']:.3f}  "
                  f"relMSE {x['rel_mse']:.5f}  correct {x['correct_frac']:.3f}  "
                  f"dead {x['dead_frac'] if x['dead_frac'] is not None else '--'}")
    print(f"\n  wrote {outp}")


if __name__ == "__main__":
    main()
