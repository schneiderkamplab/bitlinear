import glob, json, time, os

units = ([f"gemma3-270m_ternary_only_wrow_seed{s}" for s in (42, 43, 44)] +
         [f"gemma3-270m_ternary_only_wr128_seed{s}" for s in (42, 43, 44)] +
         [f"gemma3-270m_ternary_only_wr32_seed{s}" for s in (42, 43, 44)] +
         [f"smollm2-135m_ternary_only_wr32_seed{s}" for s in (42, 43, 44)] +
         ["smollm2-135m_ternary_only_wr128_seed42",
          "olmo2-1b_ternary_only_wr32_seed42", "olmo2-1b_ternary_only_wr128_seed42"])

t0 = time.time()
while time.time() - t0 < 10 * 3600:
    if os.path.exists("eval_geo.DONE") and all(glob.glob(f"results/{u}.json") for u in units):
        break
    time.sleep(300)

def lmeval_mean(name):
    js = sorted(glob.glob(f"results/lmeval/{name}/checkpoints__{name}/*.json"))
    if not js:
        return None
    d = json.load(open(js[-1]))
    vals = []
    for t in ["hellaswag", "arc_easy", "piqa", "winogrande"]:
        r = d["results"][t]
        vals.append(r.get("acc_norm,none", r.get("acc,none")) * 100)
    return sum(vals) / 4, vals

print(f"after {(time.time() - t0) / 60:.0f} min\n== QAT val loss (residual/row grid) ==")
anchors = {"gemma3-270m_ternary_only": 1.439, "gemma3-270m_ternary_only_w32": 1.295,
           "smollm2-135m_ternary_only": 6.768, "smollm2-135m_ternary_only_w32": 6.539,
           "olmo2-1b_ternary_only": 1.054, "olmo2-1b_ternary_only_w32": 0.950}
by_model = {}
for u in units:
    try:
        by_model.setdefault(u.rsplit("_seed", 1)[0], {})[u] = json.load(open(f"results/{u}.json"))["val_loss"]
    except FileNotFoundError:
        pass
for cfg, seeds in sorted(by_model.items()):
    vs = list(seeds.values())
    line = f"  {cfg:44s} " + " ".join(f"{v:.3f}" for v in vs)
    if len(vs) > 1:
        line += f"  (mean {sum(vs)/len(vs):.3f})"
    a = anchors.get(cfg)
    if a:
        line += f"   [anchor {a:.3f}]"
    print(line)
missing = [u for u in units if not glob.glob(f"results/{u}.json")]
if missing:
    print("  MISSING:", ", ".join(missing))

print("\n== downstream (lm-eval 4-task mean, pp) ==")
danchors = {"gemma3-270m_ternary_only": 48.4, "gemma3-270m_ternary_only_w32": 49.4,
            "gemma3-270m_bf16": 52.9, "smollm2-135m_ternary_only": 54.4,
            "smollm2-135m_ternary_only_w32": 55.2, "smollm2-135m_bf16": 55.4,
            "olmo2-1b_ternary_only": 65.0, "olmo2-1b_ternary_only_w32": 63.9,
            "olmo2-1b_bf16": 66.3}
for u in units:
    m = lmeval_mean(u)
    base = u.rsplit("_seed", 1)[0]
    if m:
        print(f"  {u:44s} {m[0]:5.1f}   ({' '.join(f'{v:.1f}' for v in m[1])})")
for a, v in danchors.items():
    print(f"  [anchor] {a:36s} {v:5.1f}")
