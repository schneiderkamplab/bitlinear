import glob, json, os, subprocess, time

# wait until the tiny queue drains (runner exited) or 12 h pass
t0 = time.time()
while time.time() - t0 < 12 * 3600:
    r = subprocess.run(["pgrep", "-f", "runner_tin[y]"], capture_output=True, text=True)
    s = subprocess.run(["pgrep", "-f", "study.p[y]"], capture_output=True, text=True)
    if not r.stdout.strip() and not s.stdout.strip():
        break
    # also break once every expected result exists (belt and braces)
    time.sleep(600)

print(f"queue drained after {(time.time() - t0) / 3600:.1f} h (or timeout)")
print()

# ---- full calibration table, seed means
losses = {}
for f in glob.glob("results/*_seed*.json"):
    if "ptq" in f:
        continue
    try:
        d = json.load(open(f))
        losses[d["run_id"]] = d["val_loss"]
    except Exception:
        pass

groups = {}
for rid, v in losses.items():
    base, seed = rid.rsplit("_seed", 1)
    groups.setdefault(base, {})[seed] = v

print("== calibration, final (val loss, seed mean over available) ==")
print("config".ljust(44) + f"{'mean':>9s} {'n':>3s} {'spread':>8s}   s42 / s43 / s44")
for base in sorted(groups):
    seeds = groups[base]
    vals = [seeds[s] for s in ("42", "43", "44") if s in seeds]
    mean = sum(vals) / len(vals)
    spread = max(vals) - min(vals) if len(vals) > 1 else 0.0
    line = base[:44].ljust(44) + f"{mean:9.4f} {len(vals):3d} {spread:8.4f}   "
    line += " / ".join(f"{seeds.get(s, float('nan')):.3f}" if s in seeds else "  -  "
                      for s in ("42", "43", "44"))
    print(line)

print()
print("== w32 gains (seed-paired means) ==")
for plain, w32 in [("gemma3-270m_ternary_only", "gemma3-270m_ternary_only_w32"),
                   ("gemma3-270m_block=32_bits=8", "gemma3-270m_block=32_bits=8_w32"),
                   ("smollm2-135m_ternary_only", "smollm2-135m_ternary_only_w32"),
                   ("smollm2-135m_block=32_bits=8", "smollm2-135m_block=32_bits=8_w32"),
                   ("smollm2-360m_ternary_only", "smollm2-360m_ternary_only_w32")]:
    a, b = groups.get(plain, {}), groups.get(w32, {})
    common = [s for s in ("42", "43", "44") if s in a and s in b]
    if common:
        g = sum(a[s] - b[s] for s in common) / len(common)
        print(f"  {plain:42s} {g:+.4f} (n={len(common)})")

# ---- lmeval summary if present
print()
try:
    names = sorted(os.path.basename(p.rstrip("/")) for p in glob.glob("checkpoints/*/"))
    names = [n for n in names if not n.startswith("olmo")]
    done = [n for n in names if os.path.exists(f"results/lmeval/{n}/DONE")]
    print(f"== lm-eval: {len(done)}/{len(names)} checkpoints scored ==")
except Exception as e:
    print("lmeval summary failed:", e)

print()
print("== ledger tail ==")
os.system("tail -4 ledger.jsonl")
