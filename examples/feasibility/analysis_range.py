#!/usr/bin/env python3
"""Range/outlier analysis for the ternary-weights x quantized-activations study.

Three prongs, all forward-only (PTQ-style, minutes):
  1. Distribution census per Linear input: kurtosis, skew, outlier structure,
     zero-mass under the ternary grid -- pre vs post random-orthogonal rotation
     (the statistical analog of BitNet-v2's online Hadamard smoothing).
  2. Oracle-range headroom: MSE-optimal per-block scale (sweep) vs the deployed
     heuristic (AbsMax for ints, AbsMean for ternary) at matched bits.
  3. Combination decomposition: output-error terms for ternary W x quantized x
     (weight term / act term / cross term), and what a rotation buys on the act
     term (with the caveat that W@R^T is dense -- the BitNet-v2 fusion problem).

Usage: python analysis_range.py <tag> [--batches 8] [--seqlen 512] [--out ...]
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_PATHS = {
    "gemma3-270m": "/work/dfm/brainsurgery/models/gemma3",
    "smollm2-135m": "/work/dfm/brainsurgery/models/smollm2_135m",
    "olmo2-1b": "/work/dfm/brainsurgery/models/olmo_2_1b",
    "olmo3-7b": "/work/dfm/brainsurgery/models/olmo3_1025_7b",
}
OUTLIER_LAYER_PAT = ("o_proj", "down_proj", "Wo", "attn.out", "self_attn.o", "mlp.down")


def load_calib_batches(path, n_batches, seqlen, device):
    p = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(p, dict) and "examples" in p:
        ex = p["examples"]
        ids_list = []
        for e in ex:
            v = e.get("input_ids") if isinstance(e, dict) else e
            if torch.is_tensor(v):
                ids_list.append(v.reshape(-1).long())
            elif isinstance(v, (list, tuple)):
                ids_list.append(torch.tensor(v, dtype=torch.long))
        p = torch.cat(ids_list) if ids_list else p
    elif isinstance(p, dict):
        for v in p.values():
            if torch.is_tensor(v) and v.dtype in (torch.long, torch.int):
                p = v
                break
    elif isinstance(p, (list, tuple)):
        p = p[0] if torch.is_tensor(p[0]) else torch.cat([t.reshape(-1) for t in p if torch.is_tensor(t)])
    if not torch.is_tensor(p):
        raise RuntimeError(f"cannot interpret pool format: {type(p)}")
    ids = p.reshape(-1).long()
    ids = ids[ids >= 0]
    batches = []
    g = torch.Generator().manual_seed(42)
    for _ in range(n_batches):
        start = torch.randint(0, len(ids) - seqlen - 1, (1,), generator=g).item()
        batches.append(ids[start:start + seqlen].to(device))
    return batches


def q_block(v, mode, block=32, alpha=1.0):
    """Blockwise quantize along last dim. mode: ('int', bits) or 'ternary'.
    alpha<1 clips the range (the oracle sweep dimension). Returns dequantized."""
    b = v.reshape(*v.shape[:-1], -1, block)
    if mode[0] == "int":
        bits = mode[1]
        qmax = 2 ** (bits - 1) - 1
        qmin = -2 ** (bits - 1)
        s = alpha * b.abs().amax(dim=-1, keepdim=True) / qmax
        s = torch.where(s > 0, s, torch.ones_like(s))
        q = (b / s).round().clamp(qmin, qmax)
    else:
        s = alpha * b.abs().mean(dim=-1, keepdim=True)
        s = torch.where(s > 0, s, torch.ones_like(s))
        q = (b / s).round().clamp(-1, 1)
    return (q * s).reshape(v.shape)


def mse(a, b):
    return ((a - b) ** 2).mean().item()


def oracle_sweep(v, mode, block=32):
    """MSE at heuristic alpha=1 vs best over a clip-scale sweep."""
    base = mse(v, q_block(v, mode, block, 1.0))
    best = base
    alphas = torch.linspace(0.3, 1.0, 15).tolist() if mode[0] == "int" else \
             torch.linspace(0.5, 1.6, 23).tolist()
    for a in alphas:
        m = mse(v, q_block(v, mode, block, a))
        best = min(best, m)
    return base, best


def residual_ternary(v, block=32):
    """Two-pass ternary residual oracle (the wr-style codebook, applied to acts):
    q = s1*T1 + s2*T2 with s1 from the block absmean, s2 from the residual absmean,
    swept over small scale multipliers. Returns (heuristic_mse, best_mse)."""
    b = v.reshape(*v.shape[:-1], -1, block)
    am = b.abs().mean(dim=-1, keepdim=True).clamp_min(1e-30)
    def two_pass(a1, a2):
        s1 = a1 * am
        q1 = (b / s1).round().clamp(-1, 1)
        r = b - q1 * s1
        s2 = a2 * r.abs().mean(dim=-1, keepdim=True).clamp_min(1e-30)
        q2 = (r / s2).round().clamp(-1, 1)
        e = ((b - (q1 * s1 + q2 * s2)) ** 2).mean()
        return e.item()
    base = two_pass(1.0, 1.0)
    best = base
    for a1 in torch.linspace(0.6, 1.5, 10).tolist():
        for a2 in torch.linspace(0.4, 1.5, 12).tolist():
            best = min(best, two_pass(a1, a2))
    return base, best


def rand_ortho(d, gen):
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    return q


def block_sample(x, n_blocks, block, gen):
    """Sample n_blocks windows of length `block` along the feature dim."""
    N, d = x.shape
    nb = d // block
    rows = torch.randint(0, N, (min(n_blocks, N),), generator=gen)
    cols = torch.randint(0, nb, (min(n_blocks, N),), generator=gen)
    ar = torch.arange(block)
    return x[rows[:, None], cols[:, None] * block + ar].float()


def census(x, gen, n_blocks=128, block=32):
    x = x.float()
    mu, sd = x.mean(), x.std().clamp_min(1e-12)
    z = (x - mu) / sd
    kurt = (z ** 4).mean().item()
    skew = (z ** 3).mean().item()
    ax = x.abs().flatten()
    if ax.numel() > 3_000_000:
        ax = ax[torch.randperm(ax.numel(), generator=gen)[:3_000_000]]
    p999 = torch.quantile(ax, 0.999)
    mx = x.abs().max()
    out_ratio = (mx / p999).item() if p999 > 0 else float("inf")
    k = max(1, int(0.01 * ax.numel()))
    topk = torch.topk(ax, k).values.sum() / ax.sum().clamp_min(1e-12)
    s = x.abs().mean()
    zf = ((x / s).round().abs() < 0.5).float().mean().item() if s > 0 else 1.0
    out = {"kurtosis": kurt, "skew": skew, "max_over_p999": out_ratio,
           "top1pct_mass": topk.item(), "ternary_zero_frac": zf}
    vs = block_sample(x, n_blocks, block, gen)
    for mode in [("int", 8), ("int", 4), ("int", 3), ("int", 2), ("ternary",)]:
        base, best = oracle_sweep(vs, mode, block)
        name = mode[0] if mode[0] == "ternary" else f"int{mode[1]}"
        out[f"mse_{name}_heuristic"] = base
        out[f"mse_{name}_oracle"] = best
        out[f"headroom_{name}"] = base / max(best, 1e-30)
    rt_base, rt_best = residual_ternary(vs, block)
    out["mse_rt2_heuristic"] = rt_base
    out["mse_rt2_oracle"] = rt_best
    # the gate number: two-pass ternary residual vs uniform int at ~matched bits
    out["rt2_over_int3"] = rt_best / max(out["mse_int3_oracle"], 1e-30)
    out["rt2_over_int4"] = rt_best / max(out["mse_int4_oracle"], 1e-30)
    return out


def combo_decomposition(W, xs, block=32, acts=(("int", 8), ("int", 4))):
    """y = W x; ternary-quantize W, int-quantize x; decompose output error."""
    Wq = q_block(W, "ternary", block)
    res = {}
    for x in xs:
        y0 = x @ W.t()
        den = (y0 ** 2).mean().clamp_min(1e-30)
        for mode in acts:
            xq = q_block(x, mode, block)
            name = f"int{mode[1]}"
            e_w = ((x @ Wq.t() - y0) ** 2).mean() / den
            e_x = ((xq @ W.t() - y0) ** 2).mean() / den
            e_j = ((xq @ Wq.t() - y0) ** 2).mean() / den
            cross = e_j - e_w - e_x
            res.setdefault(name, {}).setdefault("e_w", []).append(e_w.item())
            res[name].setdefault("e_x", []).append(e_x.item())
            res[name].setdefault("e_joint", []).append(e_j.item())
            res[name].setdefault("cross", []).append(cross.item())
    return {k: {kk: sum(vv) / len(vv) for kk, vv in v.items()} for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--n_rows", type=int, default=4096, help="token rows kept per layer")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = MODEL_PATHS.get(args.tag, args.tag)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(dev).eval()
    gen = torch.Generator(device="cpu").manual_seed(42)

    batches = load_calib_batches(f"cache/pool_{args.tag}.pt"
                                 if os.path.exists(f"cache/pool_{args.tag}.pt")
                                 else "cache/pool.pt",
                                 args.batches, args.seqlen, dev)
    with torch.no_grad():
        batch_acts = [model.get_input_embeddings()(b.unsqueeze(0)).squeeze(0).float()
                      for b in batches]

    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    store = {}
    def mk_hook(name):
        def hook(mod, inp):
            x = inp[0].detach()
            store.setdefault(name, []).append(x.reshape(-1, x.shape[-1]))
        return hook
    handles = [m.register_forward_pre_hook(mk_hook(n)) for n, m in linears]
    with torch.no_grad():
        for b in batches:
            model(b.unsqueeze(0))
    for h in handles:
        h.remove()

    results = {"model": args.tag, "layers": {}, "meta": {
        "batches": args.batches, "seqlen": args.seqlen, "block": 32,
        "rotation": "random_orthogonal (hadamard-analog)"}}
    t0 = time.time()
    for name, mod in linears:
        if not store.get(name):
            continue
        x = torch.cat(store[name]).float()[-args.n_rows:]   # [N, d]
        d = x.shape[-1]
        R = rand_ortho(d, gen).to(dev)
        xR = x @ R                                          # rotated view
        is_outlier_layer = any(p in name for p in OUTLIER_LAYER_PAT)
        rec = {"d": d, "outlier_layer_class": is_outlier_layer}
        rec["raw"] = census(x, gen)
        rec["rot"] = census(xR, gen)
        W = mod.weight.detach().float()
        wb = W.reshape(W.shape[0], -1, 32)
        wmax_over_mean = (wb.abs().amax(-1) / wb.abs().mean(-1).clamp_min(1e-12)).mean().item()
        w_base, w_best = oracle_sweep(block_sample(W.t().contiguous(), 128, 32, gen),
                                      ("ternary",), 32)
        rec["weights"] = {"max_over_mean": wmax_over_mean,
                          "ternary_headroom": w_base / max(w_best, 1e-30)}
        xs = [ba[:1024] for ba in batch_acts[:4]]
        if d == xs[0].shape[-1]:
            rec["combo"] = combo_decomposition(W, xs)
            # rotation-based act quantization: quantize x in the rotated basis,
            # rotate back, keep W untouched (no fusion). This is the accuracy
            # a BitNet-v2-style online rotation could buy on this layer.
            e_rot = []
            for xi in xs:
                y0 = xi @ W.t()
                den = (y0 ** 2).mean().clamp_min(1e-30)
                xr = xi @ R
                xrq = q_block(xr, ("int", 4))
                e_rot.append((((xrq @ R.t()) @ W.t() - y0) ** 2).mean() / den)
            rec["combo_rot_act4_relerr"] = (sum(e_rot) / len(e_rot)).item()
        results["layers"][name] = rec
        print(f"[{time.time()-t0:5.1f}s] {name}: kurt {rec['raw']['kurtosis']:8.1f} -> "
              f"{rec['rot']['kurtosis']:6.1f} | headroom a4 {rec['raw']['headroom_int4']:5.2f} -> "
              f"{rec['rot']['headroom_int4']:5.2f}"
              + (f" | combo x-term {rec['combo']['int4']['cross']:+.3f}"
                 if "combo" in rec else ""), flush=True)

    L = results["layers"]
    summary = {}
    for cls, label in [(True, "outlier_class"), (False, "ordinary")]:
        ks = [n for n, r in L.items() if r["outlier_layer_class"] == cls]
        if not ks:
            continue
        s = {"n_layers": len(ks)}
        for pre in ["raw", "rot"]:
            s[f"{pre}_kurtosis_mean"] = sum(L[n][pre]["kurtosis"] for n in ks) / len(ks)
            s[f"{pre}_headroom_a4_mean"] = sum(L[n][pre]["headroom_int4"] for n in ks) / len(ks)
        summary[label] = s
    results["summary"] = summary
    out = args.out or f"results/range_{args.tag}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(results, open(out, "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("WROTE", out)
    print("SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
