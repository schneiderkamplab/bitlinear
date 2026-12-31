import glob, json, os, time

# wait for: all non-olmo checkpoints evaled + both LR-ladder results
t0 = time.time()
while time.time() - t0 < 4 * 3600:
    names = sorted(os.path.basename(p.rstrip("/")) for p in glob.glob("checkpoints/*/"))
    names = [n for n in names if not n.startswith("olmo")]
    done_eval = sum(1 for n in names if os.path.exists(f"results/lmeval/{n}/DONE"))
    r1 = glob.glob("results/smollm2-135m_ternary_only_lr3e3_seed42.json")
    r2 = glob.glob("results/smollm2-135m_ternary_only_w32_lr1e3_seed42.json")
    if done_eval == len(names) and r1 and r2:
        break
    time.sleep(120)

print(f"after {(time.time() - t0) / 60:.0f} min: evals {done_eval}/{len(names)}, "
      f"lr3e3={'y' if r1 else 'n'}, w32lr1e3={'y' if r2 else 'n'}")
print()

# ---- LR ladder + interaction
print("== LR ladder (smollm2-135m ternary, seed 42) ==")
for rid in ["smollm2-135m_ternary_only_seed42",
            "smollm2-135m_ternary_only_lr3e4_seed42",
            "smollm2-135m_ternary_only_lr1e3_seed42",
            "smollm2-135m_ternary_only_lr3e3_seed42",
            "smollm2-135m_ternary_only_w32_seed42",
            "smollm2-135m_ternary_only_w32_lr1e3_seed42",
            "smollm2-135m_bf16_seed42",
            "gemma3-270m_ternary_only_seed42",
            "gemma3-270m_ternary_only_lr3e4_seed42"]:
    try:
        d = json.load(open(f"results/{rid}.json"))
        print(f"  {rid[:52]:52s} val {d['val_loss']:.4f}")
    except FileNotFoundError:
        print(f"  {rid[:52]:52s} pending")

# ---- eval accuracies for the newly scored checkpoints
def accs(name):
    js = sorted(glob.glob(f"results/lmeval/{name}/**/*.json", recursive=True))
    d = json.load(open(js[-1]))
    vals = []
    for t in ["hellaswag", "arc_easy", "piqa", "winogrande"]:
        r = d["results"][t]
        vals.append(r.get("acc_norm,none", r.get("acc,none")))
    return sum(vals) / 4

print()
print("== new checkpoints, downstream accuracy ==")
new = ["gemma3-270m_block=full_bits=8_seed43", "gemma3-270m_block=full_bits=8_seed44",
       "gemma3-270m_ternary_only_lr3e4_seed42",
       "smollm2-135m_block=32_bits=8_seed44", "smollm2-135m_block=32_bits=8_w32_seed44",
       "smollm2-135m_block=full_bits=4_seed44",
       "smollm2-135m_ternary_only_lr3e4_seed42", "smollm2-135m_ternary_only_lr1e3_seed42",
       "smollm2-135m_ternary_only_nohd_seed42", "smollm2-135m_ternary_only_w32_seed44"]
for n in new:
    try:
        print(f"  {n[:52]:52s} acc {accs(n)*100:5.1f} pp")
    except Exception as e:
        print(f"  {n[:52]:52s} ERROR {type(e).__name__}")
