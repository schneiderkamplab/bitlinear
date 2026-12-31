"""CIFAR-100 BitLinear MX signal investigation.

Captures post-norm, pre-quant activations from BitLinear layers of a trained
CIFAR-100 model (early / mid / late), then analyzes how per-block MX-style
quantization shapes the signal:

  1. 3D activation magnitude surfaces (raw) and quantization error surfaces
     (|raw - dequantized|, shared color scale) per config — the outlier
     isolation story at toy scale.
  2. Per-channel distribution plots (violin / box) and per-channel statistics:
     kurtosis and outlier fraction — channels are where outliers live.
  3. Block-scale histograms: how much per-block scales vary for block sizes
     16 / 32 / 64 / full.
  4. Quantization SNR / MSE table per config and layer.

Usage:
    python signals.py --config b32:8 --arch vit
    python signals.py --config cnn_b32:8 --arch cnn
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import build_model, get_loaders
from bitlinear import BitLinear
from bitlinear.bitlinear import round_clamp_blockwise, range_from_bits

QUANT_CONFIGS = [
    ("full:4", None, 4), ("full:8", None, 8),
    ("b16:4", 16, 4), ("b16:8", 16, 8),
    ("b32:4", 32, 4), ("b32:8", 32, 8),
    ("b64:4", 64, 4), ("b64:8", 64, 8),
]


def pick_layers(model, n=3):
    """Return (labels, modules) for first/mid/last BitLinear layers."""
    mods = [(name, m) for name, m in model.named_modules() if isinstance(m, BitLinear)]
    if len(mods) < n:
        n = len(mods)
    idx = sorted({0, len(mods) // 2, len(mods) - 1})[:n]
    labels = ["early", "mid", "late"][: len(idx)]
    return labels, [mods[i][1] for i in idx]


def capture_activations(model, loader, device, n_batches=4):
    labels, modules = pick_layers(model)
    captured, hooks = {}, []

    def make_hook(label):
        def hook_fn(mod, inp):
            x = inp[0]
            with torch.no_grad():
                x_norm = mod.norm(x) if mod.norm is not None else x
            if label not in captured:
                captured[label] = x_norm.detach().float().cpu().numpy()
        return hook_fn

    for label, mod in zip(labels, modules):
        hooks.append(mod.register_forward_pre_hook(make_hook(label)))

    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            model(x.to(device))
    for h in hooks:
        h.remove()
    return labels, captured


def quantize(raw, block, bits):
    """Quantize-dequantize a captured activation; block=None means per-tensor."""
    features = raw.shape[-1]
    bs = features if block in (None, "full") else block
    raw_t = raw if isinstance(raw, torch.Tensor) else torch.from_numpy(raw)
    with torch.no_grad():
        deq, _ = round_clamp_blockwise(raw_t, range_from_bits(bits), block_size=bs, lambda_=1.0)
    return deq.numpy()


def surface(Z, title, path, vmin=None, vmax=None, cmap="viridis", zlabel="|value|"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = np.abs(np.asarray(Z, dtype=np.float64))
    if Z.ndim == 2:  # (batch, features) -> present batch index as the second axis
        X, Y = np.meshgrid(np.arange(Z.shape[1]), np.arange(Z.shape[0]))
    else:  # (batch, tokens, features)
        Z2 = Z[0] if Z.shape[0] > 1 else Z[0]
        max_c, max_t = 256, 128
        cstep, tstep = max(1, Z2.shape[1] // max_c), max(1, Z2.shape[0] // max_t)
        Z2 = Z2[::tstep, ::cstep]
        X, Y = np.meshgrid(np.arange(Z2.shape[1]), np.arange(Z2.shape[0]))
        Z = Z2
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, edgecolor="none", alpha=0.95,
                           vmin=vmin, vmax=vmax, rstride=1, cstride=1)
    ax.set_xlabel("Channel", labelpad=10)
    ax.set_ylabel("Position" if Z.ndim == 2 else "Token")
    ax.set_zlabel(zlabel, labelpad=8)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
    ax.view_init(elev=30, azim=-60)
    fig.colorbar(surf, shrink=0.5, aspect=10, label=zlabel)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def per_channel_stats(act):
    """Return per-channel (kurtosis, outlier_fraction) for a (…, C) activation."""
    x = act if isinstance(act, np.ndarray) else act.numpy()
    x = x.reshape(-1, x.shape[-1])
    m, v = x.mean(0), x.var(0) + 1e-12
    z = (x - m) / np.sqrt(v)
    kurt = (z ** 4).mean(0) - 3.0
    outlier = (np.abs(z) > 6).mean(0)
    return kurt, outlier


def channel_plots(act, label, out_dir, max_channels=48):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kurt, outlier = per_channel_stats(act)
    C = act.shape[-1]

    # kurtosis + outlier profile across all channels
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].bar(np.arange(C), kurt, width=1.0, color="tab:blue")
    axes[0].set_ylabel("excess kurtosis")
    axes[0].set_title(f"Per-channel kurtosis — {label} layer (heavy tails = outlier channels)")
    axes[1].bar(np.arange(C), outlier, width=1.0, color="tab:red")
    axes[1].set_ylabel("fraction |z|>6")
    axes[1].set_xlabel("channel")
    plt.tight_layout()
    plt.savefig(out_dir / f"channel_stats_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # violin/box of a subsample of channels
    flat = act.reshape(-1, C)
    channels = np.linspace(0, C - 1, max_channels).astype(int)
    data = [flat[:, c] for c in channels]
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.violinplot(data, positions=channels, widths=2.5, showextrema=False, showmedians=True)
    ax.set_xlabel("channel")
    ax.set_ylabel("activation value")
    ax.set_title(f"Per-channel activation distributions — {label} layer")
    plt.tight_layout()
    plt.savefig(out_dir / f"channel_violin_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()
    return kurt, outlier


def block_scale_histogram(act, label, out_dir):
    """Histogram of per-block absmax scales for several block sizes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    act = act if isinstance(act, np.ndarray) else act.numpy()
    flat = torch.from_numpy(act.reshape(-1, act.shape[-1]))
    C = flat.shape[-1]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, bs in zip(axes, [16, 32, 64, C]):
        blocks = flat.view(flat.shape[0], -1, min(bs, C))
        scales = blocks.abs().amax(dim=-1).flatten().numpy()
        scales = scales[scales > 0] + 1e-12
        ax.hist(np.log10(scales), bins=80, color="tab:purple")
        ax.set_yscale("log")
        ax.set_title(f"block={bs if bs < C else 'full'}")
        ax.set_xlabel("log10 absmax scale")
    axes[0].set_ylabel("blocks")
    fig.suptitle(f"Per-block scale spread — {label} layer")
    plt.tight_layout()
    plt.savefig(out_dir / f"block_scales_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def snr_table(raw, labels, out_dir):
    rows = {}
    for name, block, bits in QUANT_CONFIGS:
        rows[name] = {}
        for label in labels:
            q = quantize(raw[label], block, bits)
            err = raw[label] - q
            mse = float((err ** 2).mean())
            sig = float((raw[label] ** 2).mean())
            snr_db = 10 * np.log10(sig / (mse + 1e-12))
            rows[name][label] = {"mse": mse, "snr_db": snr_db}
    with open(out_dir / "snr_table.json", "w") as f:
        json.dump(rows, f, indent=2)
    lines = ["| config | " + " | ".join(labels) + " |",
             "|---|" + "---|" * len(labels)]
    for name in rows:
        lines.append(f"| {name} | " + " | ".join(f"{rows[name][l]['snr_db']:.1f} dB" for l in labels) + " |")
    (out_dir / "snr_table.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="b32:8", help="config whose checkpoint to load")
    parser.add_argument("--arch", type=str, default="cnn", choices=["cnn", "vit"])
    parser.add_argument("--results-dir", type=str, default=str(Path(__file__).parent / "results"))
    parser.add_argument("--data", type=str, default=str(Path(__file__).parent / "data"))
    parser.add_argument("--out", type=str, default=None, help="figures dir (default results/figures_{arch})")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    device = args.device
    out_dir = Path(args.out) if args.out else Path(args.results_dir) / f"figures_{args.arch}"
    (out_dir / "magnitude").mkdir(parents=True, exist_ok=True)
    (out_dir / "error").mkdir(parents=True, exist_ok=True)

    model, quantized = build_model(args.config, args.arch)
    ckpt = Path(args.results_dir) / f"model_{args.arch}_{args.config}_seed{args.seed}.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device).eval()
    print(f"loaded {ckpt} (quantized={quantized})")

    _, test_loader = get_loaders(args.data, batch_size=256)
    labels, raw = capture_activations(model, test_loader, device, n_batches=args.n_batches)
    for label in labels:
        print(f"  {label}: {tuple(raw[label].shape)}")

    # shared scales across all configs/layers
    mag_vmax = max(float(np.abs(raw[l]).max()) for l in labels)

    # 1. magnitude + error surfaces
    for label in labels:
        surface(raw[label], f"Activation magnitude — {label} (raw)",
                out_dir / "magnitude" / f"raw_{label}.png", vmax=mag_vmax)
    err_vmax = 0.0
    quantized_acts = {}
    for name, block, bits in QUANT_CONFIGS:
        quantized_acts[name] = {l: quantize(raw[l], block, bits) for l in labels}
        err_vmax = max(err_vmax, max(float(np.abs(raw[l] - quantized_acts[name][l]).max()) for l in labels))
    for name, block, bits in QUANT_CONFIGS:
        for label in labels:
            err = np.abs(raw[label] - quantized_acts[name][label])
            surface(err, f"Quantization error — {label} ({name})",
                    out_dir / "error" / f"error_{name.replace(':', '_')}_{label}.png",
                    vmax=err_vmax, cmap="hot", zlabel="|raw - quant|")

    # 2/3. per-channel stats, violins, block-scale histograms
    report = {"config": args.config, "arch": args.arch, "layers": {}}
    for label in labels:
        kurt, outlier = channel_plots(raw[label], label, out_dir)
        block_scale_histogram(raw[label], label, out_dir)
        report["layers"][label] = {
            "kurtosis_mean": float(np.mean(kurt)), "kurtosis_max": float(np.max(kurt)),
            "outlier_frac_mean": float(np.mean(outlier)), "outlier_frac_max": float(np.max(outlier)),
            "shape": list(raw[label].shape),
        }
        print(f"  {label}: kurtosis mean {np.mean(kurt):.2f} max {np.max(kurt):.2f}, "
              f"outlier frac mean {np.mean(outlier):.4f}")

    # 4. SNR table
    report["snr"] = snr_table(raw, labels, out_dir)
    with open(out_dir / "signal_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone — figures in {out_dir}/, table in {out_dir}/snr_table.md")


if __name__ == "__main__":
    main()
