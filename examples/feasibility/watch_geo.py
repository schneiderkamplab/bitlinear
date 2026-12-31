import json, time

t0 = time.time()
while time.time() - t0 < 4 * 3600:
    try:
        open("ptq_geo.DONE")
        break
    except FileNotFoundError:
        time.sleep(120)

print(f"after {(time.time() - t0) / 60:.0f} min — PTQ partition-geometry / residual screen (zero training):\n")
for tag in ["gemma3-270m", "smollm2-135m", "olmo2-1b"]:
    try:
        rows = json.load(open(f"results/ptq_{tag}.json"))["rows"]
    except FileNotFoundError:
        print(f"{tag}: no file"); continue
    want = ["ternary_global", "ternary_w32", "ternary_w64", "ternary_w128",
            "ternary_w256", "ternary_w512", "ternary_w1024",
            "ternary_wrow", "ternary_wcol", "ternary_w32x32", "ternary_w64x64",
            "ternary_wr32", "ternary_wr128"]
    by = {r["config"]: r["val_loss"] for r in rows}
    bf = by.get("bf16")
    print(f"== {tag} (bf16 ref {bf}) ==")
    for w in want:
        if w in by:
            print(f"  {w:16s} {by[w]:8.4f}   (+{by[w]-bf:.4f} over bf16)")
    # the verdict: best geometry vs w32 baseline
    cands = {w: by[w] for w in want if w in by and w not in ("ternary_global",)}
    base = by.get("ternary_w32")
    if base:
        best = min(cands, key=cands.get)
        print(f"  --> best {best} {cands[best]:.4f} vs w32 {base:.4f}  (delta {cands[best]-base:+.4f})")
    print()
