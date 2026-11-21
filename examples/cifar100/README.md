# CIFAR-100 BitLinear MX study

Toy-scale counterpart to the OLMo feasibility study (`../feasibility`): train a
small CIFAR-100 model with BitLinear layers (ternary weights + MX-style
block-wise activation quantization) and investigate the activation signal.

## train

```bash
python train.py --config b32:8 --arch cnn --epochs 20          # single config
./sweep.sh cnn 20                                               # full sweep over 10 configs
./sweep.sh vit 20                                               # ViT variant
```

Configs: `fp32` (no quantization), `ternary_only` (ternary weights, float
activations), `full:B` (per-tensor activation quantization, B bits), and
`bK:B` (MX-style per-block activation quantization with block size K).
Models default to `cnn` (conv stem + BitLinear MLP head); `--arch vit` uses a
tiny ViT where every linear projection (attention + MLP) is a BitLinear.

## signal investigation

```bash
python signals.py --config b32:8 --arch cnn
```

Loads a trained checkpoint, captures post-norm pre-quant activations at
early/mid/late BitLinear layers, and produces in `results/figures_<arch>/`:

- `magnitude/` — 3D |activation| surfaces, raw
- `error/` — 3D |raw − dequantized| surfaces per quant config (shared scale)
- `channel_stats_*.png` — per-channel kurtosis and |z|>6 outlier fraction
- `channel_violin_*.png` — per-channel activation distributions
- `block_scales_*.png` — per-block absmax scale histograms (block 16/32/64/full)
- `snr_table.md` / `snr_table.json` — quantization SNR per config and layer

The per-channel statistics make the mechanism visible: a few heavy-tailed
channels dominate per-tensor scaling, while block-wise scaling isolates them.
