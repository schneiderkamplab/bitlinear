# Experimental Protocol — BitLinear MX on OLMo-3 / Dolci

This document specifies the experimental setup, metrics, and reproducibility
measures for the 7B/1B fine-tuning study. It is written so that the results in
`results/` and the figures in `figures/` can be interpreted and reproduced
without access to the authors.

## 1. Research questions

1. **RQ1 (fair comparison):** Does MX-style block-wise activation quantization
   (block = 32) outperform per-tensor activation quantization (block = full)
   when training a 7B LM with ternary weights, under identical budgets and data?
2. **RQ2 (block-size trade-off):** How does quality degrade as the activation
   block grows (16→32→64→128→256→full)? Where is the practical knee?
3. **RQ3 (mixed precision):** Do per-depth mixed schemes (bits and/or block size
   by layer depth) retain quality at lower average cost?
4. **RQ4 (downstream):** Do the loss differences translate into downstream
   benchmark differences?
5. **RQ5 (mechanism):** Where in depth does the SNR advantage of small blocks
   originate (early/mid/late thirds)?

## 2. Model and data

| Item | Value |
|---|---|
| Model (7B) | OLMo-3-1025-7B, `/work/dfm/brainsurgery/models/olmo3_1025_7b` |
| Model (1B, ablation) | OLMo-2-1B, `/work/dfm/brainsurgery/models/olmo_2_1b` |
| Data | `allenai/Dolci-Instruct-SFT` (HF streaming, deterministic order) |
| Pool | first 28,000 tokenized examples (stream order) |
| Train / Val / Test | 20,000 / 4,000 / 4,000 — **stream-order slices, no shuffle**, frozen in `splits/seed42.json` |
| Sequence length | 1024 tokens (prompt-masked loss on assistant tokens) |

**Split protocol.** The pool is tokenized once and cached
(`cache/pool.pt`). Splits are contiguous slices of the deterministic stream
order: train = [0:20000], val = [20000:24000], test = [24000:28000]. The val
slice is identical to the "eval" split of the earlier pre-checkpoint runs, so
their bf16 loss numbers remain comparable. The test slice is never seen during
training or model selection and is evaluated **once**, on the final checkpoint
(`test_protocol` field in each result JSON). The splits file carries a SHA-256
in every result's provenance block; a pool/splits size mismatch aborts the run.

## 3. Quantization configurations

All BitLinear layers use ternary weights {−1, 0, +1} with AbsMean scaling
(`weight_range=(-1,1)`, `strategy=round_clamp`, `norm=LayerNorm`, `lambda_=1`).
Configurations vary only in **activation** quantization:

| Name | Meaning |
|---|---|
| `bf16` | no quantization (full-precision ceiling) |
| `ternary_only` | ternary weights, activations in bf16 (isolates weight-quant cost) |
| `full:8` / `full:4` | one scale per whole activation tensor (per-tensor), 8/4-bit grid |
| `32:8` / `32:4` | one scale per 32-channel block (MX style), 8/4-bit grid |
| `64:8`, `128:8`, `256:8`, `64:4` | larger MX blocks |
| `32:8-4` | mixed **bits**: 8-bit in the first half of layers (by depth), 4-bit in the second half |
| `16-64:8` | mixed **blocks**: block 16 early, block 64 late |
| `16-full:4` | mixed blocks: block 16 early, per-tensor 4-bit late |

Mixed overrides are applied to exactly half of the BitLinear modules
(`half = (n+1)//2` early layers keep the base config); the full per-layer map
is recorded in `layer_quant_map` in every result JSON.

## 4. Training protocol

Identical across all configs (fair comparison):

- 1 epoch over the 20k train split; effective batch 16.
  - 7B: micro-batch 1 × grad-accum 16 → 1250 optimizer steps
  - 1B: micro-batch 2 × grad-accum 8 → 1250 optimizer steps
- AdamW, lr 1e-4, weight decay 0.01, cosine schedule with 10 % linear warmup.
- 7B uses bitsandbytes **AdamW8bit** (memory); 1B uses fp32 AdamW. This choice
  is per-model and constant across configs, so it cannot confound comparisons.
- Gradient clip 1.0; gradient checkpointing on; bf16 compute dtype.
- Seed **42** for everything (data order, dropout, init noise). Data order is a
  pure function of (seed, epoch) — a deterministic per-epoch permutation — so
  resumed runs reproduce the exact same batch sequence.

Single-seed justification: the fair 3-seed runs at 1B measured seed std
< 0.003 eval loss; any 7B contrast larger than ~0.01 is interpretable
single-seeded. If a key contrast lands within ~0.005, that config is promoted
to additional seeds rather than paying 3× for all configs.

## 5. Metrics

- **train_loss**: token-weighted mean cross-entropy over non-masked label
  tokens (running average over the whole run); `train_loss_last100` is the mean
  over the final 100 steps.
- **val_loss**: token-weighted loss on the full 4k val split at the final
  checkpoint. During training, a 1k-sample val **probe** is evaluated at every
  resume point (every 250 steps) → `val_curve`; `val_best` is its minimum.
- **test_loss**: token-weighted loss on the fresh 4k test split, evaluated once
  at the end on the saved checkpoint.
- **gen_gap_test_minus_train** = test_loss − train_loss (negative ⇒ quantized
  run generalizes relatively better; cf. quantization-as-regularizer).
- **act SNR / MSE**: for every BitLinear layer, activations after the internal
  LayerNorm are quantized with the exact training-time operator
  (`round_clamp_blockwise` with the layer's own block size / bit range) on 5
  real batches; SNR = 10·log10(signal power / noise power) per layer, averaged
  over layers. Reported pre- and post-training, globally and per depth tercile
  (early/mid/late) in `act_snr_db_{pre,post}_by_depth`.
- **efficiency**: ms/step, peak GPU memory, wall time.

## 6. Resumability & state (all state on disk, nothing in process memory)

- A unit is **done iff** `results/<run_id>.json` exists (atomic tmp+rename).
- Resume checkpoints every 250 optimizer steps at `resume/<run_id>/state.pt`
  (model + optimizer + scheduler + RNG states + loss bookkeeping), written
  atomically and rotated; deleted after the final checkpoint is saved.
- `ledger.jsonl` is append-only (claimed/ckpt/done events); `status_live.json`
  carries a heartbeat; `running.lock` prevents double-booking and is
  auto-broken when the pid is dead.
- Restart = re-run `runner.sh`: done units are skipped, the interrupted unit
  resumes from its last checkpoint. Verified by a kill-and-resume test
  (killed mid-run, resumed exactly at the saved step with a continuous loss
  curve).

## 7. Provenance

Every result JSON contains a `provenance` block: git commit of the training
code, torch/transformers/bitsandbytes versions, GPU model, model path, dataset
id, splits SHA-256, hyperparameters, metric definitions, and timestamps.

## 8. File layout

```
results/<run_id>.json        one file per completed unit (the done-marker)
results/summary.csv          flat table of all units (generated by plot_results.py)
checkpoints/<run_id>/        final HF checkpoint (bf16 safetensors + tokenizer)
resume/<run_id>/             transient mid-run state (deleted on completion)
splits/seed42.json           frozen train/val/test index lists
figures/*.png                SNR / trade-off / curve figures (plot_results.py)
logs/<run_id>.log            full stdout/stderr per unit and attempt
queue.txt                    ordered unit list (the runner's script)
ledger.jsonl                 append-only event log
status_live.json             live heartbeat of the running unit
```

## 9. Known limitations (stated up front)

- Single seed (42) per config; see §4 for the promotion rule.
- The 7B ablation (64:8, 128:8) and 1B ablation are separate model families;
  cross-size comparisons are directional, not paired.
- SNR is computed on a small probe batch set (5 batches); it is a
  diagnostic, not an error bar.
- Downstream benchmarks (P3, inspect-ai) score multiple-choice by generation
  of a letter, not log-likelihood: internally consistent across our configs,
  not directly comparable to published lm-eval numbers.
