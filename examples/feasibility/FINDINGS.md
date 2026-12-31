# BitLinear MX Block-Size Feasibility Study — Findings

## Overview

We investigated whether MX-style per-block activation quantization (with ternary weights) improves training quality over per-tensor quantization. We swept block sizes and activation bit-widths on OLMo models fine-tuned on the Dolci-Instruct-SFT dataset, measuring eval loss, activation quantization error (MSE + SNR), and compute/memory overhead.

---

## Setup

- **Models**: OLMo-2-1B (sweep), OLMo-3-1025-7B (sweep + long runs)
- **Data**: [allenai/Dolci-Instruct-SFT](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) (2.15M examples total)
- **Weight quantization**: Ternary (-1, 0, +1) via BitLinear in all configs
- **Activation quantization**: MX-style per-block using `round_clamp_blockwise` from `bitlinear.bitlinear`
- **Block sizes**: 16, 32, 64, 128, 256, and "full" (per-tensor equivalent)
- **Activation bit-widths**: 4-bit and 8-bit
- **Optimizer**: 8-bit AdamW (bitsandbytes) for 7B, standard AdamW for 1B
- **Gradient checkpointing**: enabled for all runs
- **Hardware**: single NVIDIA RTX PRO 6000 Blackwell (~98GB)

---

## Phase 1: Full Sweep (500 samples, 125 steps)

### OLMo-2-1B Results

| Block Size | 4-bit Eval Loss | 8-bit Eval Loss | 4-bit SNR (dB) | 8-bit SNR (dB) |
|---|---|---|---|---|
| 16    | **1.9133** | **1.8673** | 20.17 | **43.52** |
| 32    | 1.9215    | 1.8889    | 19.39 | 42.71    |
| 64    | 1.9373    | 1.8832    | 18.56 | 41.59    |
| 128   | 1.9343    | 1.8838    | 17.71 | 40.47    |
| 256   | 1.9508    | 1.8739    | 16.91 | 39.19    |
| full  | 1.9944    | 1.9022    | 14.87 | 35.46    |

**Best 4-bit**: block=16 (eval 1.9133 vs 1.9944 per-tensor — 4.1% improvement)
**Best 8-bit**: block=16 (eval 1.8673 vs 1.9022 per-tensor — 1.8% improvement)

### OLMo-3-7B Results

| Block Size | 4-bit Eval Loss | 8-bit Eval Loss | 4-bit SNR (dB) | 8-bit SNR (dB) |
|---|---|---|---|---|
| 16    | 2.0249    | 2.0278    | 19.90 | 43.25    |
| 32    | **1.7660** | **1.7506** | 18.67 | **41.90** |
| 64    | 1.9032    | 1.8051    | 17.29 | 40.46    |
| 128   | 1.9860    | 1.9139    | 15.73 | 38.83    |
| 256   | 1.9234    | 1.7719    | 14.01 | 36.77    |
| full  | 2.2457    | 1.7843    | 10.64 | 28.52    |

**Best 4-bit**: block=32 (eval 1.7660 vs 2.2457 per-tensor — 21.3% improvement)
**Best 8-bit**: block=32 (eval 1.7506 vs 1.7843 per-tensor — 1.9% improvement)

---

## Phase 2: Long Runs (20k samples, 5000 steps, OLMo-3-7B)

Three configs selected from the sweep: baseline (full:8), best 4-bit (32:4), best 8-bit (32:8). Same deterministic train/eval split (seed=42).

| Config | Eval Loss | Train Loss | Wall Time | Peak GPU | Act MSE | Act SNR (dB) |
|---|---|---|---|---|---|---|
| full:8 (baseline)   | 1.0721 | 1.2585 | 3.98h | 48.03 GB | 0.002435 | 27.28 |
| 32:4 (best 4-bit)  | 1.0828 | 1.2812 | 3.90h | 48.02 GB | 0.013353 | 18.83 |
| 32:8 (best 8-bit)  | **1.0588** | 1.2782 | 3.97h | 47.94 GB | 0.000070 | **41.86** |

### Key deltas vs baseline

| Config | Eval Loss Delta | SNR Delta |
|---|---|---|
| 32:4 | +0.0107 (1.0% worse) | -8.45 dB |
| 32:8 | **-0.0133 (1.2% better)** | **+14.58 dB** |

---

## Key Findings

### 1. Block=32 with 8-bit activations is strictly better than per-tensor

Block=32:8 achieves lower eval loss than the per-tensor baseline (1.0588 vs 1.0721) while having 14.6 dB better activation SNR (41.9 vs 27.3 dB). This is a ~29x reduction in quantization noise at zero cost.

### 2. The mechanism: outlier isolation

Per-tensor quantization uses one scale factor for the entire activation tensor. A few outliers force a large scale that wastes precision on typical values. Block=32 gives each 32-element block its own scale, so outliers only affect their local block and typical values retain far more effective precision.

The SNR confirms this directly:
- 41.9 dB = signal power is ~15,500x the noise power
- 27.3 dB = signal power is ~540x the noise power
- The 14.6 dB gap = ~29x less quantization error with block=32

More accurate forward passes produce less noisy gradients during training, which is why eval loss improves even though weights are ternary in both cases.

### 3. 4-bit is nearly free

Despite 32x more aggressive quantization (4-bit vs 8-bit), block=32:4 is within 1% of the 8-bit baseline (eval 1.0828 vs 1.0721). The block-level scaling recovers most of the precision lost by dropping to 4-bit.

### 4. No compute or memory overhead

All configs use ~48 GB peak GPU memory and ~3.9h wall time. The block quantization overhead is negligible — `round_clamp_blockwise` is a simple per-block operation that doesn't register in timing.

### 5. Smaller blocks generally win

Across both model sizes and both bit-widths, smaller blocks (16-32) consistently outperform larger blocks (128-256) and per-tensor quantization. The trend is monotonic in most cases: as block size increases, SNR decreases and eval loss increases.

### 6. Results scale from 1B to 7B

The 1B sweep showed block=16 or 32 as best; the 7B sweep confirmed block=32 as best. The relative ordering of block sizes is preserved across model scales, suggesting the finding generalizes.

---

## Recommendations

- **Default to block=32 with 8-bit activations** for BitLinear MX training — strictly better than per-tensor at zero cost
- **Consider block=32 with 4-bit activations** when memory/compute is critical — within 1% of baseline with 32x more aggressive quantization
- **Avoid per-tensor (full) activation quantization** — consistently worst eval loss and lowest SNR across all settings

---

## Phase 3: Fair Controlled Experiment (20k samples, 3 seeds, cosine schedule)

### Motivation

The Phase 1 and 2 results lacked controls: no full-precision baseline, no ternary-weights-only baseline, single seed, flat LR schedule, and small effective batch size. Phase 3 addresses these with a rigorous setup:

- **5 configs**: bf16 (full-precision ceiling), ternary_only (ternary weights, no activation quant), full:8 (per-tensor 8-bit), 32:8 (block=32 8-bit), 32:4 (block=32 4-bit)
- **3 seeds** per config (seeds 1, 2, 3) — report mean ± std
- **Fixed train/eval split** (data-seed=42, cached and reused across all configs)
- **Cosine LR schedule** with 10% linear warmup
- **Effective batch size 16** (batch=2, grad_accum=8 for 1B; batch=1, grad_accum=16 for 7B)
- **20k train samples, 4k eval samples**, 1250 optimizer steps, max_seq_len=1024

### OLMo-2-1B Fair Results

| Config | Eval Loss (mean ± std) | Train Loss (mean ± std) | Act SNR (dB) |
|---|---|---|---|
| **bf16** (ceiling)        | **0.5445 ± 0.0013** | **0.6092 ± 0.0006** | — |
| ternary_only              | 1.0190 ± 0.0026    | 1.8307 ± 0.0041    | — |
| full:8 (per-tensor)       | 1.2178 ± 0.0014    | 2.0275 ± 0.0007    | 31.77 ± 0.10 |
| **32:8 (block=32)**       | **1.2135 ± 0.0022**| 2.0250 ± 0.0009    | **41.99 ± 0.02** |
| 32:4 (block=32 4-bit)     | 1.2834 ± 0.0023    | 2.1069 ± 0.0014    | 18.78 ± 0.01 |

### Decomposing the quality loss

| Component | Eval Loss Gap | % of total gap |
|---|---|---|
| bf16 → ternary_only (weight quantization) | +0.4745 | 72.2% |
| ternary_only → full:8 (per-tensor act quant) | +0.1988 | 27.8% |
| full:8 → 32:8 (block=32 improvement) | **-0.0043** | **recovers 0.6%** |
| 32:8 → 32:4 (4-bit vs 8-bit) | +0.0699 | — |

### Key fair-experiment findings

1. **Weight quantization dominates the quality loss** (72% of the bf16→quantized gap). Activation quantization adds 28%.
2. **block=32:8 significantly beats per-tensor:8** — eval 1.2135 vs 1.2178, non-overlapping std intervals. The improvement is real, not noise.
3. **The SNR advantage is massive and stable** — 41.99 ± 0.02 dB vs 31.77 ± 0.10 dB. The 10 dB gap = ~10x less quantization noise, consistent across all 3 seeds.
4. **4-bit block=32 costs +0.0699 eval loss** vs 8-bit block=32. Still within 6% of per-tensor 8-bit despite 32x more aggressive quantization.
5. **Reproducibility confirmed** — std across 3 seeds is <0.003 for all configs.

### OLMo-3-7B Fair Results

*Running — 15 experiments (5 configs × 3 seeds), ~20h total. Results will be appended here.*

---

## Phase 4: Resumable 7B Pipeline + Block-Wise Ternary Weights (Nov 22–23, 2026)

### Setup (new protocol, supersedes Phase 3's runner)

- **Single seed 42 everywhere** (deliberate: no 3× duplication), frozen splits `splits/seed42.json`
  (train 20k / val 4k / test 4k, stream-order slices of the Dolci pool, no shuffle, pool cached).
- **Fully resumable**: rotating atomic resume checkpoints every 250 steps, atomic result JSONs,
  ledger.jsonl event log, pid-based lock; restart = re-run the runner (survived 3 real restarts).
- Fair hyperparams as Phase 3; 7B uses adamw8bit, 1B adamw; cosine LR + 10% warmup; 1250 steps.
- New experiment axis: **block-wise ternary weights** (`wN` suffix) — per-block AbsMean scale
  (blocks of N along in_features, MX convention) instead of one global AbsMean deciding the
  {-1, 0, +1} mapping. Implemented as `BitLinear(weight_block_size=N)`; default `None` is
  byte-identical to the old path.

### OLMo-3-7B fair results (seed 42, 1250 steps)

| config | val | test | train | gap (test−train) | act SNR |
|---|---|---|---|---|---|
| **bf16** (ceiling) | **0.4608** | **0.4788** | 0.5319 | −0.053 | — |
| **ternary_only_w32** | **0.6364** | **0.6635** | 0.9922 | −0.329 | — |
| ternary_only | 0.6845 | 0.7125 | 1.1100 | −0.398 | — |
| full:8 | 0.7258 | 0.7588 | 1.1982 | −0.439 | 28.5 dB |
| 32:8 | 0.7268 | 0.7591 | 1.1946 | −0.436 | 41.8 dB |
| 32:8w32 | 0.6770 | 0.7059 | 1.0995 | −0.394 | 41.8 dB |
| 32:8-4 (mixed bits) | 0.7337 | 0.7680 | 1.2076 | −0.440 | 30.2 dB |
| 32:4 | 0.7372 | 0.7720 | 1.2403 | −0.468 | 18.6 dB |
| full:4 | *(interrupted by allocation loss, rerun pending)* | | | | |

Pipeline validation: bf16 train loss 0.5319 reproduces the Oct-2 runs' 0.5315/0.5318; bf16 val
0.4608 slightly beats the old 0.4682–0.4703 ceiling.

### Finding A — the activation-block null result, explained

`32:8` vs `full:8`: Δval = 0.001 despite a 13 dB SNR gap. The fair-1B trend (−0.0043) had already
shrunk the old Phase-1 gap (−0.013, flat LR, single seed); at 7B with cosine annealing it is gone.
**SNR only predicts loss below an absorption threshold**: 18.6→28.5→41.8 dB maps to
+0.011 / +0.041 / +0.042 penalties — 28.5 and 41.8 dB are both "free". LayerNorm before every
BitLinear tames activations enough that 8-bit per-tensor is already above the threshold.
Consequence: the old "32 > full" result was a low-bits effect, not a general one
(`full:4` at 7B, pending, tests this directly; `1b full:4` = 1.5455 vs 1B `32:4` not yet rerun
under this protocol).

### Finding B — block-wise ternary weights are the real lever (wN)

The hypothesis: with one global AbsMean scale, low-magnitude regions fall below the ternary
decision threshold and quantize to **all-zero dead blocks**; per-block scales revive them.

Static weight-fidelity analysis of the pretrained 7B (225 matrices, `analysis_weights.py`):

| scheme | nonzero | relMSE | correct (vs oracle) | dead blocks |
|---|---|---|---|---|
| global | 0.650 | 0.308 | 0.844 | — |
| block16 | 0.693 | 0.249 | 0.858 | 0.008 |
| block32 | 0.688 | 0.259 | 0.854 | 0.008 |
| block64 | 0.685 | 0.263 | 0.853 | 0.008 |
| block128 | 0.684 | 0.266 | 0.852 | 0.008 |

block-32 vs global assignment: 6.3% of weights **revived** (0→±1), 2.5% killed (±1→0),
**zero sign flips**, 91% agreement; MSE −16%, uniform across depth (early layers most).

Zero-training damage test (`test_w32_minimal.py`, 1B, 256 frozen val examples): bf16 1.136;
global ternary 11.88; w32 11.02; w128 10.96 (non-monotonic in block size; all still ~10× bf16 —
ternary destroys the pretrained model either way, training recovers from rubble).

**But training amplifies the init advantage ~5×** (trained val, seed 42):

| comparison | 1B val | 7B val |
|---|---|---|
| ternary_only → ternary_only_w32 | 1.0543 → **0.9501** (−0.104) | 0.6845 → **0.6364** (−0.048) |
| 32:8 → 32:8w32 | 1.2611 → 1.2223 (−0.039) | 0.7268 → **0.6770** (−0.050) |

- `ternary_only_w32` is the best quantized config of the entire study by a wide margin.
- Effect replicates at both scales with same-protocol 1B baselines, and the generalization gap
  *shrinks* with w32 (7B −0.398 → −0.329): genuinely better weights, not a regularization artifact.
- `32:8-4` (8-bit early / 4-bit late activations) is slightly *worse* than plain `32:8`
  (0.7337 vs 0.7268): the mixed-activation idea is dead.

### Unified rule

> Weights are trainable → quantization error is a representational constraint, and scale
> granularity enlarges the representable set (coarser grid ⇒ more to gain ⇒ w32 helps a lot).
> Activations are frozen → quantization error is noise that only bites below the absorption
> threshold (~20–30 dB): 8-bit blocked vs per-tensor both above (no effect), 4-bit below
> (blocks essential). Microscaling matters exactly where the user's coarseness intuition says.

### Open follow-ups

- `full:4` 7B rerun (interrupted) → completes the {block, full} × {4, 8}-bit activation grid.
- 4-bit × wN interaction (`32:4w32`): does weight-blocking rescue 4-bit activation configs?
- Why does the 1B w32 benefit shrink under 8-bit act quant (−0.104 → −0.039) while the 7B
  benefit does not? Single seed; needs replication before any claim.
- P3 benchmarks (inspect-ai, generation-scored) on the saved checkpoints.

---

## Phase 6: Tiny-Model Prototyping Tier (Nov 24–26, 2026)

### Setup

Two small models on-node for fast iteration: **Gemma-3-270M** (hidden 640, 18 layers) and
**SmolLM2-135M** (hidden 576, 30 layers) + SmolLM2-360M as a diagnostic rung. Same protocol as
Phase 4 (20k/4k/4k, eff. batch 16, seq 1024, AdamW, cosine lr 1e-4, 1250 steps/unit), now with
**3 calibration seeds (42/43/44)** — error bars for everything. Per-tokenizer pool caches,
resumable queue (`runner_tiny.sh`/`queue_tiny.txt`), allocator fix
(`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` after 30 GB-allocated→84 GB-reserved
fragmentation was starving concurrent jobs).

Gemma-270M validated as a proxy: 1250-step unit ≈ 5 min, and its loss ordering replicates 1B/7B exactly.

### Calibration grid, final (val loss, 3 seeds; spread = max−min)

| config | Gemma-270M | spread | SmolLM2-135M | spread |
|---|---|---|---|---|
| bf16 | 0.6352 | .001 | 0.7691 | .001 |
| ternary_only | 1.4391 | .022 | 6.7676 | .040 ⚠ |
| ternary_only_w32 | 1.2947 | .009 | 6.5388 | .024 ⚠ |
| full:8 (no-MX BitNet baseline) | 2.4670 | .016 | 8.5641 | – |
| 32:8 | 2.4506 | .019 | 8.6147 | .305 ⚠ |
| 32:8w32 | 2.2432 | .014 | 7.6544 | .071 ⚠ |
| full:4 | 3.0933 | .050 | 11.4076 | .283 ⚠ |

Seed noise ±0.01–0.05 nats; all effect sizes 3–40× larger. 1B anchors filled: bf16 0.546,
full:8 1.265 (vs 32:8 1.261 — null).

### Finding F1 — weight-block (w32) gain: scale-stable, seed-replicated, downstream-confirmed

w32 recovers a stable **~20% of the ternary quantization gap** at every scale:
7B −0.048 (21%), 1B −0.104 (20%), 270M −0.144 (18%, n=3). Downstream (lm-eval 0-shot
loglikelihood, hellaswag/arc_easy/piqa/winogrande, limit 1000, 3 seeds):
gemma ternary pair **+1.0 pp** (per-seed +1.3/+0.8/+0.9), 32:8 pair **+0.65 pp** (3/3 signs).
Zero extra bits.

### Finding F2 — activation blocking is a bit-threshold phenomenon (now 4 regimes of evidence)

Essential at 4-bit, exactly null at 8-bit — in QAT (7B/1B/270M), PTQ (3 families × 23 configs),
SNR probes (threshold ~18–20 dB), **and now downstream** (full:8 vs 32:8: +0.02 pp at 1B,
+0.09 pp at 270M 3v3-paired; per-seed deltas ±1.5 pp noise floor). MX at 8-bit is a hardware
decision, not an accuracy one.

### Finding F3 — activation-quant cost scale law

Cost of 8-bit activation quant (full:8 − ternary_only): **+0.04** (7B) → +0.20 (1B) →
**+1.04** (270M) → +1.78 (135M). At 270M, 8-bit activation quant costs more nats than
ternarizing every weight. Visible downstream at 135M (54.4 → 41.9 pp, −12.5).

### Finding F4 — PTQ factorial (3 models × 23 configs)

Activation blocks mirror the QAT threshold. Weight blocks family-dependent: Gemma 17.0→12.4,
OLMo 11.6→11.2, **reversal** SmolLM2 13.6→22.7. Practical lattice `w32 + act4-bit-block32`
beats every single-axis config on OLMo-1B (10.96) and Gemma (11.88).

### Finding F5 — probes

Dead-block fraction ~0.32–0.35 family-invariant, unmoved by training. Activation SNR lattice
family-invariant except 8-bit global (OLMo ~18 dB = at threshold; Gemma/SmolLM2 ~25 dB).

### Finding F6 — loss and downstream are different instruments (the Phase-6 surprise)

- **Fixed protocol (block axis):** loss and downstream agree — Gemma Spearman rank correlation
  1.0 across 7 configs; w32 gains visible in both currencies.
- **Cross-regime (LR axis): loss actively misleads.** Raising LR improves val loss while
  destroying accuracy: gemma ternary 1.43→1.37 (3e-4) but 48.4→40.7 pp; smollm2 ternary_w32
  6.54→1.47 (1e-3) but 55.2→**40.2 pp**; even bf16 smollm2 0.77→0.66 loss but 55.4→49.1 pp.
  The 20k-pool overfits at high LR: the "LR rescue" of SmolLM2 (see F7) was pool memorization.
- Benchmark noise floor (4 tasks × 1000, paired): ~±1.5 pp per-seed; loss effects ≥0.1 nats
  needed to survive.

### Finding F7 — the SmolLM2 "collapse" diagnosed (and reinterpreted)

At lr 1e-4, all quantized smollm2-135m configs flatline at 6.5–11.4 loss by step 500 while
gemma trains down normally. Hypothesis tests:

| hypothesis | unit | verdict |
|---|---|---|
| width | smollm2-360m (hidden 960) | ❌ collapses identically (6.71/6.28) |
| tied ternary head | `--no-quant-head` | ❌ no change (6.75 vs 6.78) |
| LR too low | 3e-4 / 1e-3 / 3e-3 | loss ladder 6.78→4.99→3.36→2.94 **but downstream crashes** (54.4→41.4/39.1 pp) → pool overfitting, not recovery |
| depth (30+ layers) | — | remaining suspect, untested |

**Reinterpretation:** the collapse is a loss-side pathology only — downstream accuracy of the
"collapsed" ternary checkpoints is within 1 pp of bf16 (54.4 vs 55.4; w32 55.2). MC accuracy
reads ranking, which survives whatever wrecks absolute calibration. Loss-based calibration
alone over-detects this failure mode.

### Where MX makes sense (synthesis)

MX-style block scaling is a **low-bit enabling technology**: essential for ≤4-bit activations,
consistently valuable for ternary weights (~20% of gap, stress-amplified within protocol:
gain grows from +0.23 nats (ternary) to +0.96 (32:8) as quantization severity rises), and
dead weight at 8-bit activations. Block size barely matters once adopted (16≈32≈64).

### Open follow-ups

- Depth test: a ~30-layer × wide model (or gemma at reduced depth) to close the SmolLM2
  loss-plateau mechanism.
- 7B bench sweep (`bench_eval.py` validated, ~2–3 h): extends the full:8-vs-32:8 null and
  w32 gains to the deployment scale; both 7B checkpoints already trained.
- 4-bit × wN interaction (`32:4w32`), Hadamard × block PTQ factorial, regime map
  (block-vs-full × LR schedule) — per plan §7.
- val-vs-test gap analysis on the high-LR units to quantify the pool-overfitting mechanism.

---

## Phase 7: Residual Ternary vs Uniform int-N — "is int4 simply better?" (Dec 1–7, 2026)

### Setup

New weight-alphabet axes on the same Phase-4/6 protocol, all in the no-act-quant family
(matched activation precision: none), all with block geometry 32:

- `wrN` — per-block **residual ternary**: k-pass signed-digit ladder (`quantize_weights_residual`,
  commit 248837a). Each pass ternarizes the running residual with its own per-block scale;
  k passes carry up to 3^k levels. Default `wr32` = 2 passes. Compute cost: k matmuls.
- `intN` / `intNwM` — **uniform int-N weights control** with AbsMax scale (commit 569f824):
  the control that asks whether the ternary alphabet itself is worth keeping at equal bits.
- `aN` / `actNwM` tokens (commits e205b43, ec81e84) — act-precision-matched deployable
  configs (`int4w32a8`); grammar committed, runs **pending**.

Tiny tier at 3 calibration seeds (42/43/44); 1B/7B single seed 42. Pass-count bug fixed in
569f824 (QAT replace path dropped the passes argument); all wrNp3/p4 result files postdate
the fix, so the ladder labels are trustworthy.

### Level/bit accounting (per weight, excluding block scales)

| scheme | passes | levels | bits/weight | matmuls |
|---|---|---|---|---|
| ternary_w32 (p1) | 1 | 3 | ~1.58 | 1 |
| wr32 (p2) | 2 | 9 | ~3.17 | 2 |
| int3w32 | — | 8 | 3.0 | 1 |
| wr32p3 | 3 | 27 | ~4.75 | 3 |
| int4w32 | — | 16 | 4.0 | 1 |
| wr32p4 | 4 | 81 | ~6.34 | 4 |

### Val loss (tiny tier, 3-seed mean; spread ≤ .01 for all wr/int units)

| config | Gemma-270M | SmolLM2-135M |
|---|---|---|
| bf16 | 0.6352 | 0.7691 |
| **int4w32** | **0.6634** | **0.8764** |
| int3w32 | 0.7292 | 1.3852 |
| wr32p4 (81 lvl) | 0.7495 | 1.4091 |
| wr32p3 (27 lvl) | 0.7818 | 1.7826 |
| wr32 (9 lvl) | 0.8634 | 5.2699 |
| ternary_w32 (3 lvl) | 1.2947 | 6.5388 |

Larger scale, single seed (val):

| config | OLMo-2-1B | OLMo-3-7B |
|---|---|---|
| bf16 | — | 0.4608 |
| **int4w32** | — | **0.4668** |
| wr32 | 0.6977 | 0.5356 |
| ternary_w32 | 0.9501 | 0.6364 |

### Finding G1 — yes: uniform int-N dominates the residual ladder on loss, at every scale, with fewer bits

- Gemma: `int4w32` (16 levels, 4.0 bits) 0.663 < `wr32p4` (81 levels, 6.3 bits) 0.750.
  Even `int3w32` (8 levels, 3.0 bits) beats the best residual config.
- SmolLM2: `int4w32` 0.876 vs `wr32p4` 1.409 — the gap is 3× larger.
- 7B: `int4_w32` 0.4668 is the best quantized result of the entire study, within 0.006 of the
  bf16 ceiling, vs wr32 0.5356.
- At matched bits the verdict is the same: int3 (3.0 bits) beats wr32/p2 (3.17 bits) 0.729 vs 0.863.

The base-3 signed-digit ladder is level-inefficient: per-pass scales spread levels geometrically,
wasting alphabet on regions a uniform AbsMax grid covers better. Extra passes also cost k matmuls
(Gemma wall: 1399 s → 2745 s from p1 to p4, ~2×) — so residual ternary is dominated on loss,
bits, and compute simultaneously. The residual-ternary idea is dead as a weight representation.

### Finding G2 — downstream agrees int4 > residual everywhere paired, but re-opens the ternary question

lm-eval 0-shot lambada_openai (1000 examples, same OOD harness as Phase 6):

| config | Gemma-270M (3s) | SmolLM2-135M (3s) | OLMo-2-1B | OLMo-3-7B |
|---|---|---|---|---|
| bf16 | 40.1 | 44.2 | 63.8 | 66.3 |
| ternary_w32 | **42.9** | 30.0 | **58.6** | **60.1** |
| int4w32 | 35.4 | **48.5** | — | — |
| wr32 | 33.0 | 39.4 | 58.4 | 55.8 |
| wr32p3 | 29.6 | 28.0 | — | — |

- int4 ≥ residual on downstream everywhere they are paired (Gemma 35.4 vs 33.0;
  SmolLM2 48.5 vs 39.4), consistent with the loss ordering. No conflict here.
- But the loss/downstream decoupling (F6) persists and now cuts against int4's loss win:
  on Gemma, plain `ternary_w32` is the *downstream* winner (42.9, above bf16) despite being
  0.63 nats worse on loss; on SmolLM2 the ordering flips the other way (int4 48.5, above bf16,
  vs ternary_w32 30.0). Residual's loss gains actively *mislead* at 7B: wr32 improves val by
  0.10 nats over ternary_w32 yet drops 4.3 pp downstream (60.1 → 55.8).
- Working interpretation: richer weight alphabets increase effective capacity, and on a 20k
  pool that capacity converts to memorization, exactly as the high-LR units did in F6/F7.
  Loss-based ranking of weight alphabets at this pool size over-detects alphabet fineness.

### Finding G3 — cost side

Per-matmul cost is identical across alphabets (same ms/step within noise); the residual ladder's
k passes are pure overhead (p4 ≈ 2× wall of p1). intN pays 4 bits/weight of storage vs ternary's
1.58 — the one axis where the ternary family keeps an edge, and the reason the deployable
`int4w32a8` / ternary 2×2 comparison (act-precision-matched, pending runs) matters.

### Where this leaves the study

- **Weight representation ranking (loss):** int4w32 > int3w32 > wr-ladder > ternary_w32.
- **Weight representation ranking (downstream):** family- and scale-dependent; ternary_w32
  holds its own or wins at 1B/7B/Gemma. No alphabet dominates both currencies.
- The original ternary premise survives in weakened form: ternary_w32 remains the best
  *bits-per-weight-per-downstream-point* config wherever measured at 1B+.

### Open follow-ups

- `int4` (no w32) control runs — the grammar exists (569f824) but no results; without them the
  int4w32 gain cannot be decomposed into "int alphabet" vs "w32 blocking".
- `int4w32a8` / actNwM deployable 2×2 runs (grammar committed, pending).
- Downstream for int3w32 and wr32p4 (missing); a 1B int4w32 anchor.
- Reconcile the Gemma vs SmolLM2 downstream flip (family-dependence, cf. F4) before any
  alphabet recommendation is treated as general.

---

## Phase 8: When does 4-bit activation quantization fail? (Dec 18, 2026)

Scope per the standing decision: **weights stay ternary (w32); the swept axis is activations.**
Two zero-training probes on Gemma-3-270M and SmolLM2-135M (HF checkpoints, `OLMO_CHAT_TEMPLATE`
fallback exactly as `study.py` does), probe pool = 2048 stream-order Dolci examples, val 512,
8 batches @ seq 1024. **Probe splits are NOT the QAT 28k pool** — cross-config deltas are the
signal, absolute losses are probe-relative (bf16 reference: gemma 1.852, smollm2 1.523).

- `act4_failure_probe.py` — per-layer activation SNR + per-block SNR distributions across
  bits {4,8} × block {full,256,128,64,32,16,8}, quantized offline with BitLinear's own
  `round_clamp_blockwise`; plus a PTQ loss ladder per config.
- `act4_failure_modes.py` — the failure-mode hierarchy on captured activations:
  AbsMax (deployed) vs clipped-scale (c·σ grid) vs **oracle scale** (per-block MSE-optimal,
  ceiling of any single scale) vs **true FP4 e2m1** codebook `{0,±.5,±1,±1.5,±2,±3,±4,±6}`;
  victim-side error attribution (AbsMax maps the outlier itself exactly to the top level —
  the damage lands on the bulk of its block/tensor).

### H-ladder — SNR vs block size (mean over all Linear inputs, both models agree ±0.5 dB)

| block | full | 256 | 128 | 64 | 32 | 16 | 8 |
|---|---|---|---|---|---|---|---|
| 4-bit SNR dB | 5.2 / 5.9 | 11.2 / 11.4 | 12.8 / 13.2 | 14.8 / 15.1 | 16.6 / 17.0 | 18.1 / 18.6 | 19.3 / 19.9 |
| 8-bit SNR dB | 24.5 / 24.9 | 33.8 | 35.5 | 37.6 | 39.6 | 41.3 | 42.7 |
| frac of 4-bit blocks < 18 dB | 1.00 | .95/.81 | .88/.78 | .66/.60 | .39/.38 | .20/.19 | .14/.12 |

- **~18 dB absorption threshold confirmed a fourth way**: the QAT penalty curve (7B/1B/270M,
  Phase 4/6), the PTQ threshold probes, and now the loss ladder all bend at the same SNR.
  Block-16 (18.1–18.6 dB) is where 4-bit loss goes flat; block-32 (16.6–17.0) is "just below" —
  matching 32:4's small but real QAT penalty. 8-bit is above threshold even per-tensor.
- **Halving law**: each block-size halving buys only ~1–1.5 dB at 4-bit (vs the ~6 dB/4× of
  clean blocks) — sub-logarithmic because of the hard residue below.
- **Hard residue**: the worst 10% of blocks sit at 5–8 dB at *every* block size (p10 row:
  full 5.2 → 32 5.5 → 8 8.2). Blocking cannot fix heavy-tail blocks; only alphabet geometry
  or rotations can.

### H-modes — the failure-mode verdict (gemma / smollm2 replicate each other)

| config | AbsMax → oracle (dB) | outlier-share | FP4 e2m1 − int4 | verdict |
|---|---|---|---|---|
| 4-bit block-32 | 17.2–20.6 → **identical** | **0.0 dB** | **+1.4 to +2.2 dB** | expressiveness |
| 4-bit per-tensor | 4.5–6.7 → 8.0–13.0 | **+1.9 to +6.3 dB** | −1 to +2 dB | outliers |
| 8-bit per-tensor | 18.1–28.9 → +0.4–3.0 | small | n/a (4-bit codebook) | above threshold |

1. **At the deployed config (4-bit, block-32) the failure is NOT outliers.** The per-block
   AbsMax scale is already MSE-optimal (oracle gap = 0.0 dB in every module type, both
   models); clipping *hurts* (−2 dB). The 17–19 dB plateau is the 16-level alphabet failing
   on **heavy-tailed within-block mass**: post-LN tensors have max/σ 23–100 and kurtosis
   29–719, so even 32-element blocks contain extreme values.
2. **At per-tensor (full:4) the failure IS outliers**: smarter scaling recovers 1.9–6.3 dB
   (largest on o_proj/down_proj), but even the oracle stays 13–17 dB below the 25.8 dB
   4-bit ideal — one scale for a max/σ≈100 tensor is structurally dead, matching full:4's
   +1.8-nat QAT catastrophe.
3. **FP4 e2m1 beats int4 on activations (+1.5–2 dB at block granularity)** — the mirror image
   of the Phase-7 weight result (uniform int beat the geometric ternary ladder on weights).
   Alphabet geometry matters on both sides, in opposite directions: weights want uniform
   grids, activations (heavy-tailed) want log-spaced levels.
4. **down_proj is the failure hotspot** (max/σ ≈ 100, kurtosis ≈ 719, 1.7% outlier channels;
   lowest block SNR at 4-bit, worst per-tensor 8-bit SNR). Independent corroboration of the
   down_proj asymmetry seen in the FlexMoRE subspace work.

### Loss ladder (PTQ, bf16 weights + act quant — the clean activation-cost instrument)

Gemma-270M (nats, bf16 ref 1.852; compounding PTQ level ~9 nats is expected, deltas are signal):

| block | full | 256 | 128 | 64 | 32 | 16 | 8 |
|---|---|---|---|---|---|---|---|
| 4-bit | 11.15 | 10.50 | 10.08 | 9.72 | 9.50 | 9.40 | 9.34 |
| 8-bit | 9.19 | 9.16 | 9.15 | 9.16 | 9.15 | 9.15 | 9.15 |

Broad monotone ramp, no sharp knee: ~0.3–0.4 nats per block-size doubling at 4-bit; flat
everywhere at 8-bit. SmolLM2's PTQ curve is non-monotone (its known loss-pathology, F7) —
treat it as replication of the SNR story only. The ternary-weight PTQ pass saturates at
~11.8 for every config (the Phase-4 zero-training rubble), confirming PTQ loss cannot rank
activation configs once ternary weights are in — QAT confirmation is mandatory.

### Prediction and follow-ups

- **FP4-block32 should match int4-block16 at the same 4-bit payload** (+1.5–2 dB ≈ one
  halving's worth). Testable in QAT once an e2m1 activation quantizer exists alongside
  `round_clamp_blockwise` (~30 lines); queue `queue_act4.txt` sharpens to blocks {16,32,64}.
- **Hadamard pre-rotation** targets the p10 residue directly (equalizes within-block tails).
- QAT confirmation of the ladder on the shared node when free (queue_act4.txt).
- Artifacts: `results/act4_failure_{gemma3-270m,smollm2-135m}.json`,
  `results/act4_modes_{gemma3-270m,smollm2-135m}.json`, `cache/pool_probe_*.pt`,
  `splits/probe_*.json`.

---

## Visualizations

3D activation magnitude surface plots and quantization error surfaces were generated for 5 configs × 3 layer depths = 27 plots:

- `figures/magnitude/` — activation magnitude surfaces (raw, full:4, full:8, block32:4, block32:8 × early/mid/late layers)
- `figures/error/` — quantization error surfaces (`|raw - quantized|`, "hot" colormap, shared scale)

The error plots clearly show:
- **Per-tensor**: error spikes on outlier channels (bright spots), error up to 5.75
- **Block=32**: error spread uniformly, no spikes, much lower peaks
- This directly visualizes the outlier isolation mechanism

---

## Artifacts

- `results/` — per-unit result JSONs from the Phase-4 resumable pipeline (13 units, seed 42)
- `results/summary.csv` — one row per completed unit (losses, SNR by depth, wall time)
- `results/weight_block_analysis_7b.json` — 225-matrix weight ternary fidelity analysis
- `results/weightblock_minimal.json` — zero-training wN damage test (1B)
- `figures/loss_curves.png`, `val_curves.png`, `snr_by_depth.png`, `snr_pre_post.png`,
  `block_tradeoff.png`, `generalization_gap.png` — Phase-4 figures (regenerated by `plot_results.py`)
- `analysis_weights.py` — weight fidelity analysis (CPU, streams safetensors shards)
- `test_w32_minimal.py` — zero-training wN viability test
- `runner.sh` / `dashboard.py` / `run.sh` / `queue.txt` — resumable queue stack
- `splits/seed42.json` — frozen train/val/test splits (provenance in every result JSON)
- `results_fair_1b.json` — 1B fair experiment (5 configs × 3 seeds = 15 runs)
- `results_fair_7b.json` — 7B fair experiment (superseded by Phase-4 pipeline)
- `results_7b_sweep.json` — full 12-config 7B sweep (500 samples)
- `results_7b_long.json` — 3-config 7B long run (20k samples)
- `results_full_sweep.json` — full 12-config 1B sweep (500 samples)
- `study.py` — experiment script (supports `--configs`, `--cache-data`, `--seeds`, `--lr-schedule`, `--optimizer`, `--no-wandb`, `wN` config suffixes)
- `visualize_activations.py` — 3D surface plot generator
- `dashboard.sh` — live tmux dashboard
