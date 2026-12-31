import glob, json, time

t0 = time.time()
while time.time() - t0 < 30 * 3600:
    if glob.glob("ladder2.DONE") and all(glob.glob(f"results/{u}.json") for u in
            ["gemma3-270m_ternary_only_wr32p3_seed42", "smollm2-135m_ternary_only_wr32p3_seed42"]):
        break
    time.sleep(600)

print(f"after {(time.time() - t0) / 3600:.1f} h — the complete pass ladder:\n")

print("== PTQ (zero training) ==")
print(f"{'passes':18s} {'gemma270m':>10s} {'smollm2':>9s} {'olmo1b':>9s}   bits/weight")
rows = [("1 (w32)", "ternary_w32", "1.58"), ("2 (wr32)", "ternary_wr32", "3.17"),
        ("3 (wr32p3)", "ternary_wr32p3", "4.75"), ("4 (wr32p4)", "ternary_wr32p4", "6.33"),
        ("1 (w128)", "ternary_w128", "1.58"), ("2 (wr128)", "ternary_wr128", "3.17"),
        ("3 (wr128p3)", "ternary_wr128p3", "4.75"), ("bf16", "bf16", "16")]
for label, cfg, bits in rows:
    line = f"{label:18s}"
    for tag in ["gemma3-270m", "smollm2-135m", "olmo2-1b"]:
        try:
            by = {r["config"]: r["val_loss"] for r in json.load(open(f"results/ptq_{tag}.json"))["rows"]}
            v = by.get(cfg)
            line += f" {v:9.4f}" if v is not None else "         -"
        except FileNotFoundError:
            line += "         -"
    print(f"{line}   {bits}")

print("\n== QAT (seed 42) ==")
qat = [("wr32  2 passes", "gemma3-270m_ternary_only_wr32_seed42", 0.863),
       ("wr32p3 3 passes", "gemma3-270m_ternary_only_wr32p3_seed42", None),
       ("wr32  2 passes", "smollm2-135m_ternary_only_wr32_seed42", 5.270),
       ("wr32p3 3 passes", "smollm2-135m_ternary_only_wr32p3_seed42", None)]
for label, u, ref in qat:
    try:
        v = json.load(open(f"results/{u}.json"))["val_loss"]
        delta = f"  ({v - ref:+.3f} vs 2-pass)" if ref else ""
        print(f"  {u:44s} {v:8.4f}{delta}")
    except FileNotFoundError:
        print(f"  {u:44s}  pending")

# 7B units if they've landed
print("\n== 7B ==")
for t, ref in [("olmo3-7b_ternary_only_wr32_seed42", 0.636), ("olmo3-7b_ternary_only_wr128_seed42", None)]:
    try:
        v = json.load(open(f"results/{t}.json"))["val_loss"]
        d = f"  (w32 ref 0.636, delta {v - ref:+.3f})" if ref else ""
        print(f"  {t:44s} {v:8.4f}{d}")
    except FileNotFoundError:
        print(f"  {t:44s}  pending")
