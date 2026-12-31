from huggingface_hub import snapshot_download
for repo, dst in [
    ("google/gemma-3-270m", "/work/dfm/brainsurgery/models/gemma3"),
    ("HuggingFaceTB/SmolLM2-135M", "/work/dfm/brainsurgery/models/smollm2_135m"),
    ("allenai/OLMo-2-0425-1B", "/work/dfm/brainsurgery/models/olmo_2_1b"),
]:
    print("restoring", repo, "->", dst, flush=True)
    snapshot_download(repo, local_dir=dst)
    print("DONE", repo, flush=True)
