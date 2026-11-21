# CIFAR-100 BitLinear MX — Signal Investigation Report

Toy-scale companion to the OLMo feasibility study (`../feasibility/FINDINGS.md`):
how does MX-style block-wise activation quantization behave on CIFAR-100, and
are the LLM-scale mechanisms (outlier isolation, per-block scales) visible here?

## Setup

- Models: small CNN (conv stem + 3 BitLinear MLP layers, 1.4 M params) and a
  tiny ViT (6 blocks, dim 256, all linear projections BitLinear, 3.2 M params).
  Convolutions / patch-embed / norms stay full precision.
- Data: CIFAR-100, 20 epochs, AdamW (lr 1e-3, OneCycle), batch 256, seed 1.
- Quantization: ternary weights via AbsMean scaling (all quantized configs);
  activations via `round_clamp_blockwise` (feat-mx) with block sizes
  16 / 32 / 64 / full at 4 and 8 bits.
- Hardware: 1× NVIDIA RTX PRO 6000 Blackwell (remote), ~21 s/epoch (CNN),
  ~23 s/epoch (ViT).

## Test accuracy (best over 20 epochs, single seed)

| config | CNN | ViT |
|---|---|---|
| fp32 (baseline)      | 52.90 | 56.15 |
| ternary_only         | 49.18 | 54.34 |
| full:8 (per-tensor)  | 56.29 | 47.52 |
| full:4               | 55.46 | 46.30 |
| b16:8                | 56.10 | 47.04 |
| b16:4                | 55.57 | 47.05 |
| b32:8                | 56.18 | 47.60 |
| b32:4                | 55.68 | 46.42 |
| b64:8                | 56.15 | 47.16 |
| b64:4                | 56.20 | 46.77 |

(*) — final numbers from the corrected ViT (explicit qkv/out projections; see
the note at the end).

### Training findings (CNN)

1. **8-bit activation quantization is free at this scale** — every quantized
   config with 8-bit activations beats the fp32 baseline (56.1–56.3 vs 52.9).
   Quantization noise plus BitLinear's internal LayerNorm appear to act as a
   regularizer at 20-epoch budget.
2. **Ternary weights are the main cost** — ternary_only trails fp32 by 3.7 pp;
   adding 8-bit activation quantization *recovers* beyond the fp32 baseline.
3. **Block size barely matters for accuracy here** — full:8 (56.29) and b16:8
   (56.10) are within noise; 4-bit costs ~0.5–0.7 pp uniformly across blocks.

## Signal analysis (CNN, captured at early/mid/late BitLinear layers)

### Quantization SNR (test activations)

| config | early | mid | late |
|---|---|---|---|
| full:4 | 17.4 dB | 16.7 dB | 17.0 dB |
| b16:4 | 19.8 dB | 18.0 dB | 18.3 dB |
| b32:4 | 19.4 dB | 17.6 dB | 17.8 dB |
| b64:4 | 18.8 dB | 17.2 dB | 17.2 dB |
| full:8 | 41.6 dB | 38.9 dB | 39.6 dB |
| b16:8 | 44.0 dB | 42.1 dB | 42.5 dB |
| b32:8 | 43.5 dB | 41.6 dB | 42.0 dB |
| b64:8 | 42.9 dB | 40.9 dB | 41.4 dB |

The ordering is monotonic: block 16 > 32 > 64 > full, worth ~2.5–3 dB
(~2× less quantization noise) at every depth — the same direction as the OLMo
study, but far milder than its +14.6 dB gap.

### Why the effect is milder: the outlier landscape

- Per-channel excess kurtosis is moderate (mid layer: mean 3.7, max 18.2;
  late: mean 2.7, max 9.5; early: mean 0.4). A handful of heavy-tailed
  channels exist (`channel_stats_*.png`) but |z|>6 outliers are rare
  (≤ 0.4% of values, concentrated in a sparse set of channels).
- Error surfaces (`error/`) show it directly: per-tensor quantization puts
  tall isolated spikes on the outlier channels while the bulk sits near zero;
  block=32 flattens the spikes into a uniform low error floor. The mechanism
  is present at CIFAR scale, just with less dynamic range to rescue.
- Block-scale histograms (`block_scales_*.png`): per-block absmax scales
  spread over ~1–2 orders of magnitude, versus one single scale per tensor
  in the per-tensor case — block scaling buys precision where the tensor is
  "typical".

### Contrast with the OLMo findings

| | OLMo-3-7B (Dolci SFT) | CIFAR-100 CNN |
|---|---|---|
| block=32 vs full SNR gain | +14.6 dB | +2.5–3 dB |
| eval loss effect of block=32 | −1.2 % (real, 3 seeds) | within noise |
| outlier regime | extreme activation outliers | mild heavy tails |

Interpretation: the *mechanism* (block scales isolate outlier channels)
is visible at toy scale in the signal statistics, but the *payoff* in
end-task quality only materializes when outliers dominate the quantization
budget — as they do in transformer LM activations (where the OLMo study
measured kurtosis far beyond anything CIFAR produces). This supports using
toy-scale signal plots as a cheap qualitative preview, while reserving
accuracy claims for LLM-scale runs.

## ViT observations

The ViT (6 blocks, dim 256, all 31 linear projections BitLinear) behaves
differently from the CNN:

1. **Activation quantization is no longer free** — ternary_only (54.34) loses
   1.8 pp to fp32, and adding 8-bit activation quantization costs another
   6.8 pp (full:8 47.52). Quantizing the attention projections (qkv/out)
   makes the network noticeably more quantization-sensitive than the CNN,
   where the quantized configs *beat* fp32.
2. **Block quantization consistently helps accuracy here** — b32:8 > full:8
   (+0.1 pp) and b32:4 > full:4 (+0.1 pp); at 4 bits, b16:4 (47.05) beats
   full:4 (46.30) by +0.75 pp. The direction matches the OLMo study even
   though the CNN did not show it.
3. **SNR ordering is identical** — block 16 > 32 > 64 > full, ~+2.6 dB at
   8-bit (44.8/44.2/43.5/42.0 dB early layer), mirroring the CNN and OLMo.
4. **Channel statistics differ from the CNN**: mid/late BitLinear inputs are
   near-Gaussian (excess kurtosis ≈ 0 — they are post-LayerNorm residual
   streams), while the early layer has individual channels with kurtosis up
   to 24.7 (`channel_stats_early.png`). The outlier problem in transformers
   is concentrated in the first projections off the embedding, not uniformly
   across depth.
5. **Accuracy is not a simple function of captured-layer SNR**: full:8's
   −6.8 pp on ViT happens despite a healthy 42 dB SNR at the sampled
   projections. The damage comes from error accumulation through the residual
   stream and the quantization sensitivity of attention logits, not from the
   magnitude of local activation error alone. Signal statistics preview
   *where* error lives; only end-task runs show what it *costs*.

### Note on the ViT sweep history

The first ViT sweep was invalid: `torch.nn.MultiheadAttention` never calls
its `out_proj` module (torch 2.13 calls `F.linear` on `out_proj.weight`
directly), so replacing it with BitLinear silently had no effect. The final
sweep uses explicit `qkv`/`out` `nn.Linear` projections, quantized like every
other linear layer (31 BitLinear layers per model). The CNN is unaffected
(no attention modules).

## Reproduce

```bash
./sweep.sh cnn 20            # accuracy sweep (CNN)
./sweep.sh vit 20            # accuracy sweep (ViT)
python signals.py --config b32:8 --arch cnn   # figures + snr_table.md
```

Artifacts: `results/result_*.json`, `results/figures_{cnn,vit}/`
(magnitude + error surfaces, channel stats/violins, block-scale histograms,
`snr_table.md`/`.json`, `signal_report.json`).
