import json, time

targets = [f"gemma3-270m_ternary_only_wrow_seed{s}" for s in (42, 43, 44)] + \
          [f"gemma3-270m_ternary_only_wr128_seed{s}" for s in (42, 43, 44)] + \
          ["smollm2-135m_ternary_only_wr32_seed42"]
t0 = time.time()
while time.time() - t0 < 8 * 3600:
    done = []
    for t in targets:
        try:
            d = json.load(open(f"results/{t}.json"))
            done.append((t, d["val_loss"]))
        except FileNotFoundError:
            pass
    if len(done) == len(targets):
        break
    time.sleep(300)

print(f"after {(time.time() - t0) / 60:.0f} min — QAT: partition geometry + residual ternary (val loss, seed 42/43/44):\n")
anchors = {"gemma3-270m_ternary_only_seed42": 1.439, "gemma3-270m_ternary_only_w32_seed42": 1.295,
           "smollm2-135m_ternary_only_seed42": 6.768, "smollm2-135m_ternary_only_w32_seed42": 6.539}
for t, v in sorted(done):
    print(f"  {t:44s} {v:8.4f}")
print()
print("anchors from the main grid:")
for t, v in anchors.items():
    print(f"  {t:44s} {v:8.4f}")
import glob
missing = [t for t in targets if not any(t in d for d in done)]
if missing:
    print("\nstill missing:", ", ".join(missing))
