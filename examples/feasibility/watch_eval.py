import glob, json, os, time

names = sorted(os.path.basename(p.rstrip("/"))
               for p in glob.glob("checkpoints/*/"))
names = [n for n in names if not n.startswith("olmo")]
t0 = time.time()
while time.time() - t0 < 3 * 3600:
    done = [n for n in names if os.path.exists(f"results/lmeval/{n}/DONE")]
    if len(done) == len(names):
        break
    time.sleep(120)

# gather: config base -> {seed: {task: acc_norm}}
def accs(name):
    try:
        f = sorted(glob.glob(f"results/lmeval/{name}/**/*.json", recursive=True))[-1]
        d = json.load(open(f))
        out = {}
        for task, res in d["results"].items():
            for k in ("acc_norm,none", "acc,none"):
                if k in res:
                    out[task] = res[k]
                    break
        return out
    except Exception:
        return None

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
for n in names:
    a = accs(n)
    if not a:
        continue
    base = n.rsplit("_seed", 1)[0]
    seed = n.rsplit("_seed", 1)[1]
    groups.setdefault(base, {})[seed] = a

tasks = ["hellaswag", "arc_easy", "piqa", "winogrande"]
print(f"evaluated: {len(done)}/{len(names)} checkpoints (lm-eval, 0-shot, limit 1000)")
print()
hdr = "config".ljust(40) + "".join(f"{t[:11]:>12s}" for t in tasks) + f"{'val_loss':>10s}"
print(hdr)
for base in sorted(groups):
    seeds = groups[base]
    line = base[:40].ljust(40)
    for t in tasks:
        vals = [s[t] for s in seeds.values() if t in s]
        line += f"{sum(vals)/len(vals):12.4f}" if vals else f"{'--':>12s}"
    vl = [losses[f"{base}_seed{s}"] for s in ("42", "43", "44") if f"{base}_seed{s}" in losses]
    line += f"{sum(vl)/len(vl):10.4f}" if vl else f"{'--':>10s}"
    print(line)
print()
print("per-seed spread where n>1:")
for base in sorted(groups):
    seeds = groups[base]
    if len(seeds) < 2:
        continue
    for t in tasks:
        vals = [s[t] for s in seeds.values() if t in s]
        if len(vals) > 1:
            spread = max(vals) - min(vals)
            if spread > 0.005:
                print(f"  {base[:44]:44s} {t:12s} spread {spread:.4f}")
