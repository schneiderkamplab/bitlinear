import glob, json, os, time

targets = [
    "gemma3-270m_ternary_only_lr1e3_seed42",
    "gemma3-270m_ternary_only_w32_lr1e3_seed42",
    "smollm2-135m_bf16_lr1e3_seed42",
    "smollm2-135m_ternary_only_lr3e3_seed42",
    "smollm2-135m_ternary_only_w32_lr1e3_seed42",
]
t0 = time.time()
while time.time() - t0 < 2 * 3600:
    if all(os.path.exists(f"results/lmeval/{n}/DONE") for n in targets):
        break
    time.sleep(120)

def accs(name):
    js = sorted(glob.glob(f"results/lmeval/{name}/**/*.json", recursive=True))
    d = json.load(open(js[-1]))
    vals = [d["results"][t].get("acc_norm,none", d["results"][t].get("acc,none"))
            for t in ["hellaswag", "arc_easy", "piqa", "winogrande"]]
    return sum(vals) / 4

print(f"after {(time.time() - t0) / 60:.0f} min — loss vs downstream on the LR axis:")
print()
print(f"{'unit':52s} {'val':>7s} {'acc':>6s}")
for n in targets:
    try:
        d = json.load(open(f"results/{n}.json"))
        v = f"{d['val_loss']:7.4f}"
    except FileNotFoundError:
        v = "  pend "
    try:
        a = f"{accs(n)*100:6.1f}"
    except Exception:
        a = "  pend"
    print(f"  {n[:52]:52s} {v} {a}")

print()
print("reference points:")
for n, v, a in [("smollm2-135m_ternary_only_w32 (lr1e-4)", 6.54, 55.2),
                ("smollm2-135m_ternary_only (lr1e-4)", 6.78, 54.4),
                ("smollm2-135m_bf16 (lr1e-4)", 0.77, 55.4),
                ("gemma3-270m_ternary_only (lr1e-4)", 1.43, 48.4),
                ("gemma3-270m_ternary_only_w32 (lr1e-4)", 1.30, 49.4),
                ("gemma3-270m_bf16 (lr1e-4)", 0.64, 52.9)]:
    print(f"  {n:52s} {v:7.2f} {a:6.1f}")
