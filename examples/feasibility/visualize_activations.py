#!/usr/bin/env python3
"""Generate 3D Activation Magnitude Surface Plots for BitLinear MX ablation configs.

Captures post-LayerNorm activations (pre-quantization) from BitLinear layers at
different depths in OLMo-3-7B, then renders 3D surface plots showing:
  1. Activation magnitude landscape (raw vs dequantized)
  2. Quantization error surface (|raw - quantized|) — reveals where error concentrates

Usage:
    python visualize_activations.py \
        --model /work/dfm/brainsurgery/models/olmo3_1025_7b \
        --hf-dataset allenai/Dolci-Instruct-SFT \
        --output-dir figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from bitlinear import BitLinear, replace_modules
from bitlinear.bitlinear import round_clamp_blockwise, range_from_bits

sys.path.insert(0, str(Path(__file__).parent))
from study import OLMO_CHAT_TEMPLATE, DolciHFDataset, collate_fn

from torch.utils.data import DataLoader

LAYER_INDICES = [0, 16, 31]
LAYER_LABELS = ["early", "mid", "late"]

QUANT_CONFIGS = [
    ("full_4bit",    "full", 4),
    ("full_8bit",    "full", 8),
    ("block32_4bit", 32,    4),
    ("block32_8bit", 32,    8),
]


def load_model(model_path, device="cuda", dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = OLMO_CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, device_map=device,
    )
    model.config.use_cache = False

    replace_kwargs = {
        "mx": True,
        "mx_block_size": 32,
        "mx_activation_range": 8,
        "weight_range": (-1, 1),
        "weight_measure": "AbsMean",
        "strategy": "round_clamp",
        "norm": "LayerNorm",
        "lambda_": 1.0,
    }
    replace_modules(model, nn.Linear, BitLinear, replace_kwargs)
    model.eval()
    return model, tokenizer


def capture_activations(model, data_loader, device, n_batches=5):
    """Capture post-LayerNorm activations (pre-quantization) from target BitLinear layers."""
    captured = {}
    hooks = []

    target_modules = {}
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            for li, ln in zip(LAYER_INDICES, LAYER_LABELS):
                pattern = f"model.layers.{li}.self_attn.q_proj"
                if pattern in name:
                    target_modules[ln] = module

    def make_hook(layer_label, module):
        def hook_fn(mod, inp, out):
            x = inp[0]
            x_norm = mod.norm(x) if mod.norm is not None else x
            if layer_label not in captured:
                captured[layer_label] = x_norm[0].detach().cpu().float()
        return hook_fn

    for ln, mod in target_modules.items():
        h = mod.register_forward_hook(make_hook(ln, mod))
        hooks.append(h)

    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if i >= n_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
            if len(captured) == len(LAYER_LABELS):
                break

    for h in hooks:
        h.remove()

    return captured


def apply_quantization(activation, block_size, bits, hidden_size, device="cuda"):
    """Apply block-wise quantization and return dequantized activation."""
    if block_size is None:
        return activation

    actual_block = hidden_size if block_size == "full" else block_size
    bits_range = range_from_bits(bits)

    with torch.no_grad():
        dequant, _ = round_clamp_blockwise(
            activation.to(device),
            bits_range,
            block_size=actual_block,
            lambda_=1.0,
        )
    return dequant.cpu().float()


def subsample(Z, max_channels=256, max_positions=128):
    """Subsample a 2D array for manageable surface plot density."""
    seq_len, features = Z.shape
    channel_step = max(1, features // max_channels)
    seq_step = max(1, seq_len // max_positions)
    channels = np.arange(0, features, channel_step)
    positions = np.arange(0, seq_len, seq_step)
    Z_sub = Z[np.ix_(positions, channels)]
    X, Y = np.meshgrid(channels, positions)
    return X, Y, Z_sub


def plot_surface(Z, title, save_path, vmin=None, vmax=None, zlabel="|Activation|", cmap="viridis"):
    """Generate a 3D surface plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, Y, Z_sub = subsample(np.abs(Z))

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(
        X, Y, Z_sub,
        cmap=cmap,
        edgecolor="none",
        alpha=0.9,
        rstride=1,
        cstride=1,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xlabel("Channel Index", fontsize=11, labelpad=10)
    ax.set_ylabel("Sequence Position", fontsize=11, labelpad=10)
    ax.set_zlabel(zlabel, fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    fig.colorbar(surf, shrink=0.5, aspect=10, label=zlabel)

    ax.view_init(elev=30, azim=-60)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="3D Activation Magnitude Surface Plots")
    parser.add_argument("--model", type=str, default="/work/dfm/brainsurgery/models/olmo3_1025_7b")
    parser.add_argument("--hf-dataset", type=str, default="allenai/Dolci-Instruct-SFT")
    parser.add_argument("--output-dir", type=str, default="figures")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--n-samples", type=int, default=50,
                        help="Number of Dolci examples to load (more = richer surface)")
    parser.add_argument("--n-batches", type=int, default=5,
                        help="Number of batches to run through model")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mag_dir = output_dir / "magnitude"
    err_dir = output_dir / "error"
    mag_dir.mkdir(parents=True, exist_ok=True)
    err_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    dtype = torch.bfloat16

    print("Loading model and replacing Linears with BitLinear ...")
    model, tokenizer = load_model(args.model, device, dtype)
    hidden_size = model.config.hidden_size
    print(f"  hidden_size={hidden_size}, {sum(1 for m in model.modules() if isinstance(m, BitLinear))} BitLinear layers")

    print(f"Loading Dolci data from HF ({args.n_samples} samples, max_seq_len={args.max_seq_len}) ...")
    dataset = DolciHFDataset(
        args.hf_dataset, tokenizer,
        max_seq_len=args.max_seq_len,
        max_samples=args.n_samples,
    )
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    print("Capturing activations ...")
    raw_activations = capture_activations(model, loader, device, n_batches=args.n_batches)
    print(f"  Captured from layers: {list(raw_activations.keys())}")

    for layer_label, act in raw_activations.items():
        print(f"  {layer_label}: shape={tuple(act.shape)}")

    del model
    torch.cuda.empty_cache()

    # Compute all quantized activations and errors
    print("\nComputing quantized activations and errors ...")
    quantized_activations = {}
    error_activations = {}

    for config_name, block_size, bits in QUANT_CONFIGS:
        quantized_activations[config_name] = {}
        error_activations[config_name] = {}
        for layer_label in LAYER_LABELS:
            if layer_label not in raw_activations:
                continue
            raw = raw_activations[layer_label]
            quant = apply_quantization(raw, block_size, bits, hidden_size)
            quantized_activations[config_name][layer_label] = quant
            error_activations[config_name][layer_label] = (raw - quant).abs()

    # Compute shared color scales
    # Magnitude: use raw activation range as shared vmin/vmax
    all_mag = []
    for layer_label in raw_activations:
        all_mag.append(np.abs(raw_activations[layer_label].numpy()))
    mag_vmin, mag_vmax = 0, max(m.max() for m in all_mag)

    # Error: use max error across all configs for shared scale
    all_err = []
    for config_name in error_activations:
        for layer_label in error_activations[config_name]:
            all_err.append(error_activations[config_name][layer_label].numpy())
    err_vmin, err_vmax = 0, max(m.max() for m in all_err) if all_err else (0, 1)

    print(f"  Shared magnitude scale: [0, {mag_vmax:.4f}]")
    print(f"  Shared error scale:    [0, {err_vmax:.6f}]")

    # Generate magnitude surface plots
    print("\n=== Magnitude surface plots ===")
    for layer_label in LAYER_LABELS:
        if layer_label not in raw_activations:
            continue
        raw = raw_activations[layer_label]
        title = f"Activation Magnitude — {layer_label} layer (raw, no quantization)"
        plot_surface(raw, title, mag_dir / f"raw_{layer_label}.png",
                     vmin=mag_vmin, vmax=mag_vmax, zlabel="|Activation|")

    for config_name, block_size, bits in QUANT_CONFIGS:
        for layer_label in LAYER_LABELS:
            if layer_label not in quantized_activations[config_name]:
                continue
            quant = quantized_activations[config_name][layer_label]
            bits_str = f"{bits}-bit"
            block_str = f"block={block_size}"
            title = f"Activation Magnitude — {layer_label} layer ({block_str}, {bits_str})"
            plot_surface(quant, title, mag_dir / f"{config_name}_{layer_label}.png",
                         vmin=mag_vmin, vmax=mag_vmax, zlabel="|Activation|")

    # Generate error surface plots
    print("\n=== Quantization error surface plots ===")
    for config_name, block_size, bits in QUANT_CONFIGS:
        for layer_label in LAYER_LABELS:
            if layer_label not in error_activations[config_name]:
                continue
            err = error_activations[config_name][layer_label]
            bits_str = f"{bits}-bit"
            block_str = f"block={block_size}"
            title = f"Quantization Error — {layer_label} layer ({block_str}, {bits_str})"
            plot_surface(err, title, err_dir / f"error_{config_name}_{layer_label}.png",
                         vmin=err_vmin, vmax=err_vmax, zlabel="|Raw - Quant|", cmap="hot")

    n_mag = (1 + len(QUANT_CONFIGS)) * len(LAYER_LABELS)
    n_err = len(QUANT_CONFIGS) * len(LAYER_LABELS)
    print(f"\nDone — {n_mag} magnitude plots in {mag_dir}/, {n_err} error plots in {err_dir}/")


if __name__ == "__main__":
    main()
