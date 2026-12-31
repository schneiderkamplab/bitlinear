import glob, json, time

targets = ["gemma3-270m_full_bits=8_w32_seed42",
           "smollm2-135m_full_bits=8_w32_seed42",
           "olmo2-1b_full_bits=8_w32_seed42"]
t0 = time.time()
while time.time() - t0 < 4 * 3600:
    if all(glob.glob(f"results/{t}.json") for t in targets):
        break
    time.sleep(120)

print(f"after {(time.time() - t0) / 60:.0f} min — the missing 2x2 cell (w32 weights, vanilla per-token acts):")
print()
print(f"{'config':40s} {'val':>8s}")
for t in targets:
    try:
        d = json.load(open(f"results/{t}.json"))
        print(f"  {t[:40]:40s} {d['val_loss']:8.4f}")
    except FileNotFoundError:
        print(f"  {t[:40]:40s}  pending")

print()
print("reference cells of the 8-bit 2x2 (val):")
for t, v in [("gemma full:8   (global w, token acts)", 2.476),
             ("gemma 32:8    (global w, blk acts)", 2.451),
             ("gemma 32:8w32 (w32,     blk acts)", 2.239),
             ("smollm2 full:8", 8.564),
             ("smollm2 32:8", 8.438),
             ("smollm2 32:8w32", 7.656),
             ("olmo1b full:8", 1.265),
             ("olmo1b 32:8", 1.261),
             ("olmo1b 32:8w32", 1.222)]:
    print(f"  {t:40s} {v:8.3f}")
