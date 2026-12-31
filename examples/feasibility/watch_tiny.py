import json, glob, time

t0 = time.time()
while time.time() - t0 < 6 * 3600:
    n = len(glob.glob("results/gemma3-270m_*.json")) + \
        len(glob.glob("results/smollm2-135m_*.json")) + \
        len([f for f in glob.glob("results/olmo2-1b_*.json")
             if "full_bits=8" in f or f.endswith("bf16_seed42.json")])
    if n >= 39:
        break
    time.sleep(300)

print(f"tiny-tier results: {n}/39")
print()
rows = {}
for f in (sorted(glob.glob("results/gemma3-270m_*.json")) +
          sorted(glob.glob("results/smollm2-135m_*.json")) +
          sorted(glob.glob("results/olmo2-1b_*.json"))):
    if "ptq" in f:
        continue
    d = json.load(open(f))
    base, seed = d["run_id"].rsplit("_seed", 1)
    rows.setdefault(base, {})[seed] = d["val_loss"]

hdr = "config".ljust(44) + "".join(f"{s:>9s}" for s in ("s42", "s43", "s44"))
print(hdr)
for k in sorted(rows):
    line = k[:44].ljust(44)
    for s in ("42", "43", "44"):
        v = rows[k].get(s)
        line += f"{v:9.4f}" if v is not None else "        --"
    print(line)

# w32 gains with seed means where available
print()
print("w32 gains (val, mean over available seeds):")
def gain(base_a, base_b):
    a, b = rows.get(base_a, {}), rows.get(base_b, {})
    common = [s for s in ("42", "43", "44") if s in a and s in b]
    if not common:
        return None
    return sum(a[s] - b[s] for s in common) / len(common), len(common)

for plain, w32, tag in [("gemma3-270m_ternary_only", "gemma3-270m_ternary_only_w32", "ternary"),
                        ("gemma3-270m_block=32_bits=8", "gemma3-270m_block=32_bits=8_w32", "32:8"),
                        ("smollm2-135m_ternary_only", "smollm2-135m_ternary_only_w32", "ternary"),
                        ("smollm2-135m_block=32_bits=8", "smollm2-135m_block=32_bits=8_w32", "32:8")]:
    g = gain(plain, w32)
    if g:
        print(f"  {tag:8s} {plain.split('_')[0]:14s} {g[0]:+.4f} (n={g[1]})")
