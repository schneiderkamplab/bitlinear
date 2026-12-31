# Literature scan — morning of Dec 19, 2026

Scanned via alphaXiv the night of Dec 18–19, targeted at the two open decisions:
**(a)** is act-residual QAT worth building (vs. the rotation school), and
**(b)** where our 7B frontier results sit relative to the published record.

Node status while you were asleep: gsm8k n=500 ladder + matched-act OOD chain running,
tiny runner up, aggressive cells (`32:4w32`, `32:3w32`, `int4w32a3`) queued behind,
range analysis re-running after a JSON-serialization fix (tensor leaked into the dump).

---

## 1. The field has sorted into three schools on activation outliers

Every low-bit-activation method answers the same question — *what do you do about the
few huge outlier channels* — with one of three moves:

| School | Move | Cost at inference | Exemplars |
|---|---|---|---|
| **Rotation** | Multiply acts by a fixed/learned orthogonal (Hadamard) so outliers smear across channels | Hadamard fused into weights (free, fp-only) or **online FHT per token/layer** (ternary can't absorb it) | QuaRot, SpinQuant, BitNet v2, TWLA |
| **Migration / mixed precision** | Move outlier scale into the weights (SmoothQuant), or keep outlier channels in fp (LLM.int8, a4.8's sparsification) | Mixed-precision branches, dequant bookkeeping | LLM.int8, SmoothQuant, BitNet a4.8 |
| **Residual compensation** | Let quantization round, then *correct the output* with a low-rank residual term | Extra low-rank matmul per layer (+2.25% prefill at rank-32, ResCom's own accounting) | ResCom (acts), **ours (weights)** |

Our proposed act-residual direction belongs to school 3; everything else in the
2026 literature is in school 1 or 2. That's the novelty claim in one sentence —
but read §3 before getting excited: ResCom already occupies the activation-side
residual ground, at PTQ.

---

## 2. Paper-by-paper, decision-relevant only

### The BitNet line (the regime we're attacking)

- **BitNet** [2310.11453] and **BitNet b1.58** [2402.17764] — ternary weights {−1,0,+1}
  per-tensor AbsMean, 8-bit activations, trained from scratch. Established the
  "well-defined" regime we discussed: our act-8 cells (+0.03–0.04 nats) confirm the
  alphabet-independence of that regime under QAT.
- **BitNet b1.58 2B4T** [2504.12285] — the open native 1-bit model at 2B/4T tokens.
  The scale bar for any "native" claim.
- **BitNet a4.8** [2411.04965] — the *hybrid* answer to low-bit acts: 4-bit
  activations for most inputs, **8-bit + sparsification for the intermediate states**
  (Wo / Wdown inputs). Works, but sparsification is explicitly not what batched
  inference kernels want. This is the paper v2 was written to replace.
- **BitNet v2** [2504.18415] — H-BitLinear: **online Hadamard before activation
  quantization, on Wo and Wdown only**. From-scratch: A8 matches b1.58; native A4
  has minimal degradation. Two facts we've now verified directly from the PDF:
  the transformation targets exactly the two layers our `OUTLIER_LAYER_PAT` census
  flags, and the Hadamard is **kept online** because fusing it into ternary weights
  (Q_w(WRᵀ)) hurts them in their ablation — WHᵀ is dense, ternary structure dies.
  So v2 pays an FHT per token per layer forever. **This is the deployment-asymmetry
  our residual-scale idea exploits** — but see TWLA below, which muddies it.

### The rotation school (our direct competition on the act side)

- **QuaRot** [2404.00456] — PTQ; randomized Hadamard **fused into fp weights** via
  computational invariance → W4A4 + KV4 end-to-end, 0.47 WikiText-2 ppl cost at
  Llama2-70B, 3.33× prefill speedup. Fusion is free *because fp weights absorb
  the rotation exactly*. No story below 4-bit acts.
- **SpinQuant** [2405.16406] — the same rotations **learned**, and the key empirical
  point: random rotations differ by **up to 13 zero-shot points** from each other;
  learning closes the W4A4 gap to fp down to 2.9 points on Llama2-7B.
  Two implications for us: (1) rotation quality is not interchangeable — our
  random-orthogonal census is a *lower bound* on what a Hadamard/learned R buys;
  (2) "adaptive, data-driven" is a respected axis in this literature — residual
  scales are exactly an adaptive per-block statistic.
- **TWLA** [2606.13054] — **the closest thing to our flagship cell, and a threat to
  one of our arguments.** PTQ, W1.58A4 (ternary weights + 4-bit acts). Its KOTMS
  component applies a **Kronecker-structured orthogonal rotation that is fused into
  the weights** to make them *ternary-friendly* (tri-modal) while the *same shared
  rotation* suppresses activation outliers — plus per-layer mixed-precision bit
  allocation. Read carefully: **this contradicts the simple reading of BitNet v2's
  fusion ablation.** The reconciliation is probably: v2 fuses a *random* Hadamard
  and the result is dense-but-unstructured, while TWLA *optimizes the rotation for
  ternary-friendliness* (Kronecker structure keeps fusion cheap). If that holds,
  our "ternary can't absorb rotations, so the online-FHT cost is unavoidable"
  argument needs re-qualifying as "random rotations can't be absorbed; structured/
  learned ones maybe can." **Action: deep-read TWLA's KOTMS section first thing.**
  Its existence also sets the PTQ bar our `32:4w32` QAT cell (running tonight)
  will be compared against by any reviewer.

### The migration school (context, not competition)

- **LLM.int8()** [2208.07339] — the origin of the outlier literature: systematic
  emergent outlier **features** (not random noise) appear at ≥6.7B scale, few
  dimensions, huge magnitude, and they dominate attention/FFN outputs. Their fix:
  keep those columns in fp (mixed decomposition). Our 7B model sits right at the
  emergence scale — our census numbers (kurtosis 20–3000 raw, max/p99.9 ratios)
  are the modern-dialect version of their Figure 1.
- **SmoothQuant** [**2211.10438**] — migrate outlier scale from acts to weights via
  a per-channel scale s_j^α with α<1; W8A8 lossless-ish, W4A8 viable. Note: the
  alphaXiv record for 2211.10449 is a *different (astronomy) paper* — cite 10438.

### Weight-side codebooks (the accuracy ceiling school)

- **AQLM** [2401.06118] — additive multi-codebook weight PTQ; the accuracy
  champion at 2–3.5 bits/weight, but the cost is codebook lookup compute, not
  multiply-free MACs, plus codebook storage overhead. Useful as the *ceiling*
  reference: our int3w32 (3.25 b/w, block-uniform, plain MAC-friendly) at 0.4835
  nats is in AQLM's bit regime with a far simpler format — that comparison is a
  legitimate paper figure if we ever need one.

### Residual compensation (school 3 — the neighborhood of our claim)

- **ResCom** [2610.35955] — **the activation-side twin of our weight-side residual.**
  PTQ; after activation rounding, fit a **low-rank correction from the activation
  rounding residual**, output-reconstruction-aware, closed form, no weight edits.
  At W4A4 Llama-3-8B: ppl 7.708 → 7.147, MMLU +2.9, **GSM8K 23.96 → 36.16 (+12.2)**.
  Cost: +2.25% prefill at rank-32 (fp correction branch). Three takeaways:
  1. "Residual error is structured and exploitable" is now *established on the
     activation side* — our weight-side residual (wrN) is the same principle
     applied to the memory operand, which nobody in this list does.
  2. Their +12 GSM8K at W4A4 *via a correction branch* resonates uncomfortably
     with our finding that loss and generation instruments diverge — corrections
     that look modest in loss can be large downstream.
  3. The cost bar for any act-residual QAT scheme we build is now quantified:
     beat or match rank-32's accuracy at lower/equal runtime overhead, with the
     advantage ours stays block-scaled/quantized (no fp branch, memory-side story
     intact).

### MX / block-scale literature (the frame our grammar lives in)

- **AdaMX** [2608.03867], **HBQ** [2609.00450], **SoScale** [2611.16426],
  **CHALICE** [2612.04850], **MXFP4-PTQ-interactions** [2611.32873],
  **SHq** [2611.02966] — MXFP4/NVFP4 block-scale design space is a *very* active
  2026 topic (Cornell/Intel, Google, Huawei, Alibaba, ETH all publishing). The
  shared premise: per-block scales are the industry frame, and the open question
  is how to spend scale bits. **Our uniform-int-dominates-ternary-residual result
  is precisely a statement in this design space** — at matched total bits, spending
  them on a wider integer alphabet (int3/int4 + one scale per block) beats spending
  them on residual ternary passes at 7B. That's a publishable sentence with our
  data behind it.

### Ternary-capability literature (echoes of our gsm8k inversion)

- **RoleQ** [2610.21808] — "perplexity looks acceptable, but factual knowledge and
  task accuracy degrade" for ternary conversion; role-aligned scales as the fix.
- **Capability-Stratified Degradation** [2608.28809] — degradation is stratified,
  not uniform, across capabilities in ternary LLMs.
- **Post-training ternarization of Qwen3-4B** [2609.01962] — "1.58-bit" nominal
  vs effective bit budget vs retained capability are three different numbers.

  All three independently reproduce, in 2026 PTQ form, the phenomenon our gsm8k
  ladder found under QAT: **loss instruments under-detect ternary damage, and the
  damage is capability-stratified** (our ternary cells *gained* on gsm8k while
  residual passes' loss gains turned out Dolci-local). This pair of facts — our
  generation inversion + their stratified-degradation reports — is worth a section
  in FINDINGS Phase 7.

### Newest act-quant refinements (post-QuaRot state of the art)

- **Scale-Weighted Lloyd-Max codebooks** [2612.18502] and **PLoQ** [2611.27092] —
  the 2026 consensus pipeline: rotate (spread outliers) → then *non-uniform
  codebooks / low-rank bases* recover what uniform grids still lose. Both implicitly
  concede that rotation alone doesn't finish the job — consistent with our range
  result that **oracle-range headroom at act-4 stays 1.00–1.18 even after kurtosis
  collapses to ~3**: the outlier *energy* is gone but the distribution is still not
  grid-friendly. MSE-optimal scales refuse to clip outliers; their error dominates.

---

## 3. Where our results sit — the honest map

**Genuinely ours (not in the literature we scanned):**
1. **Weight-side residual as a memory-side format** — everyone's residual/compensation
   work is on activations or PTQ corrections. Our wrN line (and its measured loss to
   uniform int) is a data point that doesn't exist elsewhere.
2. **The uniform-int dominance result at matched bits, under QAT, at 7B** — the MX
   design-space papers optimize FP4-class formats; the ternary papers compare against
   fp16 baselines, not against block-uniform int3/int4 at matched deployment bits.
3. **The downstream inversion finding** (ternary beats bf16 on gsm8k at 7B while
   losing on loss; residual passes' loss gains don't transfer downstream) — the
   2026 ternary-capability papers rhyme with it but nobody has the QAT-ladder
   version.

**Where we're behind the field:**
1. TWLA already ships W1.58A4 (PTQ) with a rotation that serves both operands.
   Our `32:4w32` cell must beat or match its framing, and our fusion argument
   must survive its existence (§2 above).
2. ResCom quantifies the residual-correction cost/accuracy trade at W4A4 on the
   activation side. An act-residual QAT proposal from us needs its own cost
   accounting stated against theirs.
3. Everything rotation-based has learned/structured variants; our census uses one
   random orthogonal draw. SpinQuant's 13-point spread says single-draw conclusions
   are fragile — cheap fix: 3–5 draws in the census (it's minutes).

---

## 4. Decisions this scan sets up for today

1. **Deep-read TWLA (KOTMS + ILA-AMP)** before touching the act-residual
   implementation. It decides whether our paper's framing is
   "residual vs. Hadamard" (clean either/or) or "residual vs. Hadamard vs.
   ternary-friendly structured rotation" (three-way, and TWLA set the bar).
2. **The range JSONs (re-running now) remain the gate** for act-residual QAT.
   The lit sharpens the prediction: rotation fixes *kurtosis*, not *grid fit*
   (our headroom 1.0–1.18 at act-4; the 2612/2611 papers say the same in their
   dialect). Residual scales should therefore be pitched at act-3/act-2, where
   range headroom explodes — matching our earlier expectation that act-4
   residual is flat.
3. **Add multi-seed rotations to the census** (3 draws, report mean/spread) —
   SpinQuant-proofing our headline census numbers. Minutes of compute.
4. **FINDINGS Phase 7 material is now richer than planned**: the three-school map
   (§1), the TWLA tension, and the capability-stratification convergence are all
   directly writable from this scan.

## 5. Links

All papers: https://www.alphaxiv.org/abs/&lt;ID&gt; (IDs above). Key four for the
morning read, in order: TWLA (2606.13054), BitNet v2 (2504.18415), ResCom
(2610.35955), SpinQuant (2405.16406).
