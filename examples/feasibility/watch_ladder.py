import json, time

t0 = time.time()
while time.time() - t0 < 3 * 3600:
    try:
        open("ptq_ladder.DONE")
        break
    except FileNotFoundError:
        time.sleep(120)

print(f"after {(time.time() - t0) / 60:.0f} min — residual-ternary pass ladder, PTQ (zero training):\n")
print(f"{'config':16s} {'gemma270m':>10s} {'smollm2':>9s} {'olmo1b':>9s}   bits/weight")
labels = {"ternary_w32": "1 pass (1.58b)", "ternary_wr32": "2 passes (3.17b)",
          "ternary_wr32p3": "3 passes (4.75b)", "ternary_wr32p4": "4 passes (6.33b)",
          "ternary_w128": "1 pass @128", "ternary_wr128": "2 passes @128",
          "ternary_wr128p3": "3 passes @128", "bf16": "bf16"}
for cfg in ["bf16", "ternary_w32", "ternary_wr32", "ternary_wr32p3", "ternary_wr32p4",
            "ternary_w128", "ternary_wr128", "ternary_wr128p3"]:
    row = f"{labels[cfg]:16s}"
    for tag in ["gemma3-270m", "smollm2-135m", "olmo2-1b"]:
        try:
            by = {r["config"]: r["val_loss"] for r in json.load(open(f"results/ptq_{tag}.json"))["rows"]}
            row += f" {by.get(cfg, float('nan')):9.4f}"
        except FileNotFoundError:
            row += "         -"
    print(row)
print()
print("bit accounting: each pass = +1.58 bits/weight (ternary stream) + 1 scale per block;")
print("int4 weights = 4.00 bits uniform levels; int8 = 8.00. The question the ladder answers:")
print("at 4.75 bits (3 passes), do we already beat what uniform int codes do at more bits?")
