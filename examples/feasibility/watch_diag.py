import json, glob, time

targets = [
    "smollm2-360m_bf16_seed42",
    "smollm2-360m_ternary_only_seed42",
    "smollm2-360m_ternary_only_w32_seed42",
    "smollm2-135m_ternary_only_lr3e4_seed42",
    "smollm2-135m_ternary_only_nohd_seed42",
]
t0 = time.time()
while time.time() - t0 < 4 * 3600:
    have = [t for t in targets if glob.glob(f"results/{t}.json")]
    if len(have) == len(targets):
        break
    time.sleep(180)

print(f"diagnostic results present: {len(have)}/{len(targets)}")
print()
for t in targets:
    try:
        d = json.load(open(f"results/{t}.json"))
        print(f"{t[:52]:52s} val {d['val_loss']:8.4f}  test {d['test_loss']:8.4f}")
    except FileNotFoundError:
        print(f"{t[:52]:52s} MISSING")
    except Exception as e:
        print(f"{t[:52]:52s} ERROR {e}")

# trajectories for the diagnostics: does it train down or flatline?
print()
print("trajectories (val @ 250-step checkpoints):")
traj = {}
for line in open("ledger.jsonl"):
    e = json.loads(line)
    if e.get("event") == "ckpt" and any(t in e["run_id"] for t in targets):
        traj.setdefault(e["run_id"], {})[e["step"]] = round(e["val"], 3)
for k in sorted(traj):
    t = traj[k]
    line = k[:52].ljust(52)
    for s in (250, 500, 750, 1000, 1250):
        v = t.get(s)
        line += f"{v:8.3f}" if v is not None else "       -"
    print(line)
