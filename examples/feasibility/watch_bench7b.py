import glob, json, time

names = ["olmo3-7b_bf16_seed42", "olmo3-7b_ternary_only_seed42",
         "olmo3-7b_ternary_only_w32_seed42", "olmo3-7b_ternary_only_wr32_seed42",
         "olmo3-7b_ternary_only_wr128_seed42", "olmo3-7b_block=32_bits=8_w32_seed42",
         "olmo3-7b_block=full_bits=4_seed42", "olmo3-7b_block=32_bits=8_seed42",
         "olmo3-7b_block=32_bits=4_seed42"]

t0 = time.time()
while time.time() - t0 < 24 * 3600:
    if glob.glob("bench7b.DONE"):
        break
    time.sleep(600)

print(f"after {(time.time() - t0) / 3600:.1f} h — OLMo-7B downstream (lm-eval loglikelihood, "
      f"hellaswag/arc_easy/piqa/winogrande, 0-shot, limit 1000):\n")
print(f"{'checkpoint':44s} {'hswag':>6s} {'arc':>6s} {'piqa':>6s} {'wg':>6s} {'mean':>6s}")
for n in names:
    js = sorted(glob.glob(f"results/lmeval/{n}/checkpoints__{n}/*.json"))
    if not js:
        print(f"  {n:44s}  pending")
        continue
    d = json.load(open(js[-1]))
    vals = []
    for t in ["hellaswag", "arc_easy", "piqa", "winogrande"]:
        r = d["results"][t]
        vals.append(r.get("acc_norm,none", r.get("acc,none")) * 100)
    print(f"  {n:44s} " + " ".join(f"{v:6.1f}" for v in vals) + f" {sum(vals)/4:6.1f}")
print()
print("paired noise floor at limit 1000: about +/-1.5 pp")
print("the wr question in benchmark currency: does wr32 close its share of the")
print("bf16->ternary benchmark gap, the way it closed 67% of it in nats?")
