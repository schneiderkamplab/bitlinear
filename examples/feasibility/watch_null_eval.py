import glob, json, os, time

eval_targets = [
    "gemma3-270m_block=full_bits=8_seed43",
    "gemma3-270m_block=full_bits=8_seed44",
    "olmo2-1b_block=full_bits=8_seed42",
    "olmo2-1b_bf16_seed42",
]
train_targets = [
    "gemma3-270m_ternary_only_lr1e3_seed42",
    "gemma3-270m_ternary_only_w32_lr1e3_seed42",
]
t0 = time.time()
while time.time() - t0 < 3 * 3600:
    ev = all(os.path.exists(f"results/lmeval/{n}/DONE") for n in eval_targets)
    tr = all(glob.glob(f"results/{n}.json") for n in train_targets)
    if ev and tr:
        break
    time.sleep(90)

def accs(name):
    js = sorted(glob.glob(f"results/lmeval/{name}/**/*.json", recursive=True))
    d = json.load(open(js[-1]))
    vals = [d["results"][t].get("acc_norm,none", d["results"][t].get("acc,none"))
            for t in ["hellaswag", "arc_easy", "piqa", "winogrande"]]
    return vals

def mean3(name_base):
    """seed-mean accuracy if any seeds evaled, else None"""
    vals = []
    for s in ("42", "43", "44"):
        n = f"{name_base}_seed{s}"
        if os.path.exists(f"results/lmeval/{n}/DONE"):
            try:
                vals.append(accs(n))
            except Exception:
                pass
    if not vals:
        return None, 0
    cols = list(zip(*vals))
    return [sum(c) / len(c) for c in cols], len(vals)

print(f"after {(time.time() - t0) / 60:.0f} min")
print()
print("== full:8 (standard BitNet) vs 32:8 (MX block-32) — downstream ==")
tasks = ["hellaswag", "arc_easy", "piqa", "winogrande"]
for base in ["gemma3-270m", "smollm2-135m", "olmo2-1b"]:
    a, na = mean3(f"{base}_block=full_bits=8")
    b, nb = mean3(f"{base}_block=32_bits=8")
    if a is None or b is None:
        print(f"  {base:16s} pending (full:8 n={na}, 32:8 n={nb})")
        continue
    d = sum(a) / 4 - sum(b) / 4
    row = f"  {base:16s} full:8 " + " ".join(f"{v*100:5.1f}" for v in a) + \
          f" | 32:8 " + " ".join(f"{v*100:5.1f}" for v in b) + \
          f" | delta {d*100:+.2f} pp (n={na}v{nb})"
    print(row)
    if na > 1 and nb > 1:
        pass

# paired per-seed deltas where both sides have 3 seeds
print()
print("== per-seed paired deltas (pp) ==")
for base in ["gemma3-270m", "smollm2-135m"]:
    pairs = []
    for s in ("42", "43", "44"):
        n8 = f"{base}_block=full_bits=8_seed{s}"
        n3 = f"{base}_block=32_bits=8_seed{s}"
        if os.path.exists(f"results/lmeval/{n8}/DONE") and os.path.exists(f"results/lmeval/{n3}/DONE"):
            try:
                pairs.append((accs(n8) and (sum(accs(n8)) - sum(accs(n3))) * 100))
            except Exception:
                pass
    print(f"  {base:16s} {[f'{d:+.2f}' for d in pairs]}")

print()
print("== gemma LR controls (w32 x LR generality) ==")
for rid in ["gemma3-270m_ternary_only_seed42", "gemma3-270m_ternary_only_lr1e3_seed42",
            "gemma3-270m_ternary_only_w32_seed42", "gemma3-270m_ternary_only_w32_lr1e3_seed42"]:
    try:
        d = json.load(open(f"results/{rid}.json"))
        print(f"  {rid[:52]:52s} val {d['val_loss']:.4f}")
    except FileNotFoundError:
        print(f"  {rid[:52]:52s} pending")
