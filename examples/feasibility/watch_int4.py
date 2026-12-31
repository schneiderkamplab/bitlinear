import glob, json, time

t0 = time.time()
while time.time() - t0 < 40 * 3600:
    if glob.glob("chain_int4.DONE") and all(glob.glob(
            f"results/olmo3-7b_{n}_seed42.json") for n in
            ["int4_w32", "block=32_bits=8_wr32", "ternary_only_wr32p3"]):
        break
    time.sleep(600)

print(f"after {(time.time() - t0) / 3600:.1f} h — int4 control + deployable combo + TRUE pass-3:\n")

# PTQ: the int rows against the ternary ladder
print("== PTQ weights-only (val loss) ==")
rows_of_interest = ["ternary_w32", "ternary_wr32", "ternary_wr32p3",
                    "int4_w32", "int4_w128", "int8_w32", "bf16"]
labels = {"ternary_w32": "ternary 1p (1.58b)", "ternary_wr32": "ternary 2p (3.17b)",
          "ternary_wr32p3": "ternary 3p (4.75b)", "int4_w32": "int4 w32 (4.00b)",
          "int4_w128": "int4 w128 (4.00b)", "int8_w32": "int8 w32 (8.00b)",
          "bf16": "bf16 (16b)"}
for tag in ["gemma3-270m", "smollm2-135m", "olmo2-1b"]:
    try:
        by = {r["config"]: r["val_loss"] for r in json.load(open(f"results/ptq_{tag}.json"))["rows"]}
    except FileNotFoundError:
        continue
    print(f"  [{tag}]")
    for c in rows_of_interest:
        if c in by:
            print(f"    {labels[c]:20s} {by[c]:10.4f}")

# QAT tiny: p3 (true) vs wr32, int4w32 vs wr32, 32:8wr32 composition
print("\n== QAT tiny (3 seeds where present) ==")
def seeds(tag, name):
    vs = sorted(json.load(open(f))["val_loss"] for f in glob.glob(f"results/{tag}_{name}_seed*.json"))
    return vs

refs = {"gemma3-270m": {"bf16": 0.635, "ternary_only": 1.439, "w32": 1.295, "wr32": 0.8634},
        "smollm2-135m": {"bf16": 0.769, "ternary_only": 6.768, "w32": None, "wr32": 5.2699},
        "olmo2-1b": {"bf16": 0.546, "ternary_only": 1.054, "w32": 0.950, "wr32": 0.698}}
for tag in ["gemma3-270m", "smollm2-135m", "olmo2-1b"]:
    print(f"  [{tag}]  (bf16 {refs[tag]['bf16']})")
    for name in ["ternary_only_wr32p3", "int4_w32", "block=32_bits=8_wr32"]:
        vs = seeds(tag, name)
        if vs:
            m = sum(vs) / len(vs)
            extra = ""
            if name == "ternary_only_wr32p3" and tag in refs and refs[tag]["wr32"]:
                extra = f"  (wr32 2-pass ref {refs[tag]['wr32']:.4f}, delta {m - refs[tag]['wr32']:+.4f})"
            if name == "int4_w32" and tag in refs and refs[tag]["wr32"]:
                extra = f"  (wr32 ref {refs[tag]['wr32']:.4f}: int4 {'BEATS' if m < refs[tag]['wr32'] else 'LOSES TO'} wr32 at +0.83 bits)"
            if name == "block=32_bits=8_wr32":
                w32ref = seeds(tag, "block=32_bits=8_w32")
                if w32ref:
                    extra = f"  (32:8w32 ref {sum(w32ref)/len(w32ref):.4f}: composition delta {m - sum(w32ref)/len(w32ref):+.4f})"
            print(f"    {name:24s} {' '.join(f'{v:.4f}' for v in vs)}  mean {m:.4f}{extra}")
        else:
            print(f"    {name:24s}  pending")

# 7B
print("\n== QAT 7B (seed 42) ==")
b7 = {"bf16": 0.461, "ternary_only": 0.685, "w32": 0.636, "wr32": 0.5356, "wr128": 0.5414}
for name in ["int4_w32", "block=32_bits=8_wr32", "ternary_only_wr32p3"]:
    vs = seeds("olmo3-7b", name)
    if vs:
        print(f"    {name:24s} {vs[0]:.4f}")
        if name == "int4_w32":
            print(f"      vs wr32 0.5356: int4 {'BEATS' if vs[0] < 0.5356 else 'LOSES TO'} wr32 despite +0.83 bits")
        if name == "block=32_bits=8_wr32":
            print(f"      vs 32:8w32 0.6770: composition delta {vs[0] - 0.6770:+.4f}"
                  "  (act-8 cost at 7B is +0.041 nats; wr bonus -0.100 -> additive prediction ~0.577)")
        if name == "ternary_only_wr32p3":
            print(f"      vs wr32 0.5356: pass-3 delta {vs[0] - 0.5356:+.4f} (knee check at scale)")
    else:
        print(f"    {name:24s}  pending")
