import json, time

targets = ["olmo3-7b_ternary_only_wr32_seed42", "olmo3-7b_ternary_only_wr128_seed42"]
t0 = time.time()
while time.time() - t0 < 30 * 3600:
    try:
        if all(json.load(open(f"results/{t}.json")) for t in targets):
            break
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    time.sleep(900)

print(f"after {(time.time() - t0) / 3600:.1f} h — 7B residual ternary (val loss, seed 42):\n")
anchors = [("olmo3-7b bf16", 0.461), ("olmo3-7b ternary_only", 0.685),
           ("olmo3-7b ternary_only_w32", 0.636)]
for name, v in anchors:
    print(f"  [anchor] {name:32s} {v:.4f}")
for t in targets:
    try:
        d = json.load(open(f"results/{t}.json"))
        print(f"  {t:44s} {d['val_loss']:.4f}")
    except FileNotFoundError:
        print(f"  {t:44s}  MISSING")
print()
gap = 0.685 - 0.461
for t in targets:
    try:
        d = json.load(open(f"results/{t}.json"))
        rec = 0.685 - d["val_loss"]
        print(f"  {t.split('_')[-2]}: recovery {rec:.3f} nats = {rec/gap*100:.0f}% of the ternary gap "
              f"(w32 reference: 21%)")
    except FileNotFoundError:
        pass
