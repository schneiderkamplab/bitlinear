import json, glob, time

targets = {
    "gemma3-270m_block=full_bits=8_seed42",
    "smollm2-135m_block=full_bits=8_seed42",
    "olmo2-1b_block=full_bits=8_seed42",
    "olmo2-1b_bf16_seed42",
}
t0 = time.time()
while time.time() - t0 < 3 * 3600:
    have = {t for t in targets if glob.glob(f"results/{t}.json")}
    if len(have) == len(targets):
        break
    time.sleep(120)

print(f"sanity results present: {len(have) & len(targets) == len(targets) and 4 or len(have)}/4")
for t in sorted(targets):
    try:
        d = json.load(open(f"results/{t}.json"))
        print(f"{t[:52]:52s} val {d['val_loss']:.4f}  test {d['test_loss']:.4f}  peak {d.get('peak_mem_gb', 0):.1f} GB")
    except FileNotFoundError:
        print(f"{t[:52]:52s} MISSING")
