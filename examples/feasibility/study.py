#!/usr/bin/env python3
"""
Feasibility study (unit mode): BitLinear MX on OLMo with Dolci — resumable.

Runs ONE (config, seed) unit per invocation. Designed to be driven by a
runner script that walks a queue; every unit is idempotent and resumable:

  - Frozen data splits: splits/seed42.json (train/val/test index lists into
    the tokenized pool, stream order, no shuffle).
  - Tokenized pool cached to disk so every unit starts fast.
  - Mid-run resume checkpoints every --resume-every steps to
    resume/<run_id>/state.pt (model + optimizer + scheduler + RNG + step).
    Rotated in place (atomic tmp+rename); deleted after the final save.
  - Final checkpoint saved to checkpoints/<run_id>/ (HF save_pretrained,
    bf16 safetensors + tokenizer) — eval-ready.
  - Unit results written atomically to results/<run_id>.json.
    A unit is DONE iff that file exists.
  - Train / val / test losses + per-depth (early/mid/late) activation
    quantization SNR recorded per unit.

Split layout (Dolci-Instruct-SFT stream order, data-seed 42):
  train = pool[0:20000]  val = pool[20000:24000]  test = pool[24000:28000]
(val == the old "eval" split of the pre-checkpoint runs, so their bf16 loss
numbers stay comparable.)

Usage:
    python study.py --hf-dataset allenai/Dolci-Instruct-SFT \
        --model /work/dfm/brainsurgery/models/olmo3_1025_7b \
        --configs 32:8 --seed 42 ...
    python study.py --smoke-7b     # quick 7B smoke test (tiny budget)
    python study.py --smoke        # quick 1B smoke test (tiny budget)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer

from bitlinear import BitLinear, replace_modules
from bitlinear.bitlinear import range_from_bits, round_clamp_blockwise

try:
    import wandb
    WANDB = True
except ImportError:
    WANDB = False

try:
    import bitsandbytes as bnb
    BNB_AVAILABLE = True
except ImportError:
    BNB_AVAILABLE = False

try:
    import numpy as np
    NP_AVAILABLE = True
except ImportError:
    NP_AVAILABLE = False


def set_seed(seed):
    random.seed(seed)
    if NP_AVAILABLE:
        np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_write_json(path, obj):
    """Write JSON atomically: tmp file + fsync + rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_append_ledger(ledger_file, event):
    """Append one JSON line to the append-only ledger."""
    if not ledger_file:
        return
    entry = {"ts": time.time(), "ts_h": time.strftime("%Y-%m-%d %H:%M:%S"), **event}
    Path(ledger_file).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def make_cosine_schedule(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


OLMO_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' }}"
    "{{ message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)


def tokenize_messages(messages, tokenizer, max_seq_len):
    """Shared tokenization logic for both local and HF Dolci data."""
    prompt_msgs = []
    target_text = None
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "") or ""
        tool_calls = msg.get("tool_calls")
        if role == "assistant" and (content.strip() or tool_calls):
            if tool_calls:
                content = json.dumps(tool_calls, ensure_ascii=False)
            target_text = content
            break
        prompt_msgs.append({"role": role, "content": content})

    if not target_text or len(prompt_msgs) < 2:
        return None

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = prompt_text + target_text + tokenizer.eos_token

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]

    if len(full_ids) <= len(prompt_ids):
        return None

    labels = full_ids.copy()
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100

    return {"input_ids": full_ids, "labels": labels}


class DolciDataset(Dataset):
    def __init__(self, data_dir, tokenizer, max_seq_len=2048, max_samples=None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []

        data_path = Path(data_dir) / "dolci_instruct_sft_tool_use" / "data"
        if not data_path.exists():
            data_path = Path(data_dir)

        files = sorted(data_path.glob("train-*.jsonl"))
        if not files:
            files = sorted(data_path.glob("*.jsonl"))

        count = 0
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    messages = row.get("messages", [])
                    if not messages:
                        continue
                    tokenized = tokenize_messages(messages, tokenizer, max_seq_len)
                    if tokenized is None:
                        continue
                    self.examples.append(tokenized)
                    count += 1
                    if max_samples and count >= max_samples:
                        break
                if max_samples and count >= max_samples:
                    break

        print(f"  Loaded {len(self.examples)} examples from {len(files)} files")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class DolciHFDataset(Dataset):
    """Load Dolci from HuggingFace datasets allenai/Dolci-Instruct-SFT."""
    def __init__(self, hf_dataset_id, tokenizer, max_seq_len=2048, max_samples=None, split="train"):
        from datasets import load_dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []

        print(f"  Loading HF dataset {hf_dataset_id} (split={split}) ...")
        ds = load_dataset(hf_dataset_id, split=split, streaming=True)

        count = 0
        for row in ds:
            messages = row.get("messages", [])
            if not messages:
                continue
            tokenized = tokenize_messages(messages, tokenizer, max_seq_len)
            if tokenized is None:
                continue
            self.examples.append(tokenized)
            count += 1
            if max_samples and count >= max_samples:
                break

        print(f"  Loaded {len(self.examples)} examples from HF")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class PoolDataset(Dataset):
    """A dataset view over a cached list of tokenized examples."""
    def __init__(self, examples, indices=None):
        self.examples = examples
        self.indices = indices  # None => identity view
    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.examples)
    def __getitem__(self, idx):
        real = idx if self.indices is None else self.indices[idx]
        return self.examples[real]


def collate_fn(batch, pad_token_id):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = []
    labels = []
    attention_mask = []
    for b in batch:
        ids = b["input_ids"]
        lbls = b["labels"]
        pad_len = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad_len)
        labels.append(lbls + [-100] * pad_len)
        attention_mask.append([1] * len(ids) + [0] * pad_len)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def build_or_load_pool(hf_dataset, data_dir, tokenizer, max_seq_len, n_pool, pool_cache):
    """Tokenized Dolci pool, cached to disk so every unit starts fast."""
    if pool_cache and Path(pool_cache).exists():
        print(f"  Loading tokenized pool cache {pool_cache} ...")
        obj = torch.load(pool_cache, weights_only=False)
        if obj.get("n", 0) == len(obj["examples"]) and len(obj["examples"]) >= n_pool \
                and obj.get("max_seq_len") == max_seq_len:
            print(f"  Pool cache OK: {len(obj['examples'])} examples")
            return obj["examples"]
        print(f"  Pool cache stale/mismatched — rebuilding")

    if hf_dataset:
        ds = DolciHFDataset(hf_dataset, tokenizer, max_seq_len, n_pool)
    else:
        ds = DolciDataset(data_dir, tokenizer, max_seq_len, n_pool)
    examples = ds.examples

    if len(examples) < n_pool:
        raise RuntimeError(
            f"Pool too small: got {len(examples)} examples, need {n_pool} "
            f"(train+val+test). Increase the pool or reduce split sizes.")

    if pool_cache:
        Path(pool_cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(pool_cache) + ".tmp"
        torch.save({"examples": examples, "n": len(examples), "max_seq_len": max_seq_len}, tmp)
        os.replace(tmp, pool_cache)
        print(f"  Saved pool cache to {pool_cache}")
    return examples


def load_or_make_splits(splits_file, n_pool, n_train, n_val, n_test, seed, metadata):
    """Frozen train/val/test index lists: stream-order slices, no shuffle.

    val == the old pre-checkpoint runs' eval split (positions n_train:n_train+n_val).
    """
    if splits_file and Path(splits_file).exists():
        obj = json.load(open(splits_file))
        if len(obj["train"]) + len(obj["val"]) + len(obj["test"]) > n_pool:
            raise RuntimeError(
                f"Splits file {splits_file} references pool of "
                f"{len(obj['train'])+len(obj['val'])+len(obj['test'])} > {n_pool} — "
                f"pool/splits mismatch. Delete the splits file to rebuild.")
        print(f"  Using frozen splits {splits_file}: "
              f"train={len(obj['train'])} val={len(obj['val'])} test={len(obj['test'])}")
        return obj["train"], obj["val"], obj["test"]

    train = list(range(n_train))
    val = list(range(n_train, n_train + n_val))
    test = list(range(n_train + n_val, n_train + n_val + n_test))
    if n_train + n_val + n_test > n_pool:
        raise RuntimeError(f"Splits need {n_train+n_val+n_test} > pool {n_pool}")
    obj = {"seed": seed, "n_pool": n_pool, "order": "stream-order slices (no shuffle)",
           "train": train, "val": val, "test": test, **metadata}
    if splits_file:
        atomic_write_json(splits_file, obj)
        print(f"  Froze splits to {splits_file}: train={n_train} val={n_val} test={n_test}")
    return train, val, test


def measure_quant_error(model, data_loader, device, n_batches=5):
    """Measure activation quantization error (MSE + SNR) across BitLinear layers.

    Uses the exact same round_clamp_blockwise and norm from bitlinear.py,
    replaying the real quantization path on a few batches of real data.
    Returns global averages plus a per-depth (early/mid/late thirds) breakdown.
    """
    hooks = []
    accumulators = {}

    bl_modules = [(name, m) for name, m in model.named_modules() if isinstance(m, BitLinear)]
    n_bl = len(bl_modules)

    def depth_bucket(index):
        if n_bl == 0:
            return "none"
        if index < n_bl / 3:
            return "early"
        if index < 2 * n_bl / 3:
            return "mid"
        return "late"

    def make_hook(module, name):
        def hook_fn(mod, inp, out):
            x = inp[0]
            x_norm = mod.norm(x) if mod.norm is not None else x
            with torch.no_grad():
                x_quant, _ = round_clamp_blockwise(
                    x_norm,
                    mod.mx_activation_range,
                    block_size=mod.mx_block_size,
                    lambda_=mod.lambda_,
                )
                mse = F.mse_loss(x_norm.float(), x_quant.float())
                signal_power = x_norm.float().pow(2).sum()
                noise_power = (x_norm.float() - x_quant.float()).pow(2).sum()
                snr_db = 10 * torch.log10(signal_power / noise_power.clamp(min=1e-12))
            for key in [name, f"__depth__{depth_bucket(accumulators[name]['depth_index'])}"]:
                accumulators[key]["mse_sum"] += mse.item()
                accumulators[key]["snr_sum"] += snr_db.item()
                accumulators[key]["count"] += 1
        return hook_fn

    depth_indices = {}
    for i, (name, module) in enumerate(bl_modules):
        accumulators[name] = {"mse_sum": 0.0, "snr_sum": 0.0, "count": 0, "depth_index": i}
        depth_indices[i] = depth_bucket(i)
        for bucket in ("early", "mid", "late"):
            accumulators.setdefault(f"__depth__{bucket}", {"mse_sum": 0.0, "snr_sum": 0.0, "count": 0})
        h = module.register_forward_hook(make_hook(module, name))
        hooks.append(h)

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if i >= n_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)

    for h in hooks:
        h.remove()

    def agg(acc):
        if acc["count"] == 0:
            return float("nan"), float("nan")
        return acc["mse_sum"] / acc["count"], acc["snr_sum"] / acc["count"]

    # global average: pool all layer entries
    layer_keys = [k for k in accumulators if not k.startswith("__depth__")]
    tot_mse = sum(accumulators[k]["mse_sum"] for k in layer_keys)
    tot_snr = sum(accumulators[k]["snr_sum"] for k in layer_keys)
    tot_cnt = sum(accumulators[k]["count"] for k in layer_keys)
    if tot_cnt:
        g_mse, g_snr = tot_mse / tot_cnt, tot_snr / tot_cnt

    by_depth = {}
    for bucket in ("early", "mid", "late"):
        m, s = agg(accumulators[f"__depth__{bucket}"])
        by_depth[bucket] = {"mse": m, "snr_db": s}

    if tot_cnt == 0:
        return {"act_mse": float("nan"), "act_snr_db": float("nan"),
                "act_mse_by_depth": {}, "act_snr_db_by_depth": {}}

    return {
        "act_mse": g_mse,
        "act_snr_db": g_snr,
        "act_mse_by_depth": {k: v["mse"] for k, v in by_depth.items()},
        "act_snr_db_by_depth": {k: v["snr_db"] for k, v in by_depth.items()},
    }


def git_commit():
    try:
        import subprocess
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def sha256_of(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(args):
    """Environment + protocol provenance, recorded in every results JSON."""
    prov = {
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "bitsandbytes": __import__("bitsandbytes").__version__ if BNB_AVAILABLE else None,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_path": args.model,
        "hf_dataset": args.hf_dataset or args.data,
        "max_seq_len": args.max_seq_len,
        "splits_file": args.splits_file,
        "splits_sha256": sha256_of(args.splits_file) if args.splits_file and Path(args.splits_file).exists() else None,
        "seed": args.seed,
        "lr_schedule": args.lr_schedule,
        "optimizer": args.optimizer,
        "loss_definition": "token-weighted mean cross-entropy over non-masked label tokens",
        "test_protocol": "single final evaluation on the held-out test split, on the saved checkpoint",
        "val_probe_samples": args.val_probe_samples,
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return prov


def write_live_status(status_file, run_id, config_name, step, total_steps, loss,
                      ms_per_step, elapsed_s, phase="train"):
    if not status_file:
        return
    with open(status_file, "w") as f:
        f.write(json.dumps({
            "run_id": run_id,
            "config": config_name,
            "phase": phase,
            "step": step,
            "total_steps": total_steps,
            "loss": loss,
            "ms_per_step": ms_per_step,
            "elapsed_s": elapsed_s,
            "ts_epoch": time.time(),
            "timestamp": time.strftime("%H:%M:%S"),
        }))


def apply_mixed_overrides(model, mix_blocks, mix_bits, hidden_size):
    """Per-depth (first half vs second half) override of block size / bits.

    BitLinear layers are ordered by depth; the first half is 'early'.
    Pattern from examples/cifar100/train.py (MIXED_CONFIGS).
    """
    mods = [m for m in model.modules() if isinstance(m, BitLinear)]
    half = (len(mods) + 1) // 2
    for i, m in enumerate(mods):
        if i >= half:
            if mix_blocks is not None:
                b2 = mix_blocks[1]
                m.mx_block_size = hidden_size if b2 == "full" else int(b2)
            if mix_bits is not None:
                m.mx_activation_range = range_from_bits(int(mix_bits[1]))
    n_overridden = len(mods) - half
    parts = []
    if mix_blocks is not None:
        parts.append(f"block {mix_blocks[0]}->{mix_blocks[1]}")
    if mix_bits is not None:
        parts.append(f"bits {mix_bits[0]}->{mix_bits[1]}")
    print(f"  Mixed config: {' & '.join(parts)} — {half} early / {n_overridden} late layers overridden")


def parse_config_token(token):
    """Parse a config token into a spec dict.

    Supported: 'bf16', 'ternary_only', 'block:bits' (e.g. '32:8', 'full:8'),
    mixed bits '32:8-4', mixed blocks '16-64:8', '16-full:4'.
    Optional weight-partition suffix:
      'wN'      blocks of N along in_features (e.g. 'ternary_only_w32', '32:8w32')
      'wrow'    per-row scales (one scale per output channel)
      'wcol'    per-column scales (one scale per input channel)
      'wHxW'    2D tiles (e.g. 'w32x32')
      'wrN'     per-block residual ternary, 2 passes (second ternary pass on
                the rounding residual; alphabet enrichment, runtime-free)
      'wrNpK'   residual ternary with K passes (up to 3^K levels)
      'intN'    uniform int-N weights control, AbsMax scale (e.g. 'int4')
      'intNwM'  int-N weights with blocks of M (e.g. 'int4w32' vs 'wr32')
      'actNwM'  bf16 weights + N-bit activations in blocks of M — the
                activation-decomposition cells ('act4w32', 'act8w32')
    """
    weight_block = None
    weight_residual = False
    suffix = ""
    base = token
    # optional act-precision suffix 'aN' (e.g. 'int4w32a8' = int-4 weights in
    # blocks of 32 PLUS 8-bit activations in the same block shape): the
    # deployable 2x2 cells. Parsed off the end first, then the wN suffix.
    act_bits = None
    m_a = re.search(r"a(\d+)$", token)
    if m_a:
        act_bits = int(m_a.group(1))
        token = token[:m_a.start()]
    base = token
    m = re.search(r"w(row|col|r(\d+)(?:p(\d+))?|(\d+(?:x\d+)?))$", token)
    if m:
        prefix = token[:m.start()].rstrip("_")
        if ":" in prefix or prefix == "ternary_only" \
                or re.fullmatch(r"int\d+|act\d+", prefix):
            base = prefix
            if m.group(1) == "row":
                weight_block, suffix = "row", "wrow"
            elif m.group(1) == "col":
                weight_block, suffix = "col", "wcol"
            elif m.group(2):
                weight_block = int(m.group(2))
                passes = int(m.group(3)) if m.group(3) else 2
                weight_residual = passes
                suffix = f"wr{m.group(2)}" + (f"p{m.group(3)}" if m.group(3) else "")
            else:
                parts = m.group(4).split("x")
                weight_block = (int(parts[0]), int(parts[1])) if len(parts) == 2 else int(parts[0])
                suffix = f"w{m.group(4)}"
    if base == "bf16":
        if weight_block:
            raise ValueError("bf16 has no weight quantization; wN suffix not applicable")
        return {"name": "bf16", "no_quant": True, "no_act_quant": False,
                "block_size": None, "bits": None, "mix_blocks": None, "mix_bits": None,
                "weight_block": None, "weight_residual": False}
    if base == "ternary_only":
        return {"name": "ternary_only" + (f"_{suffix}" if suffix else ""),
                "no_quant": False, "no_act_quant": True,
                "block_size": None, "bits": None, "mix_blocks": None, "mix_bits": None,
                "weight_block": weight_block, "weight_residual": weight_residual}
    m_int = re.fullmatch(r"int(\d+)", base)
    if m_int:
        # uniform int-N weights control (AbsMax scale per block/partition),
        # no activation quantization by default — the bits-matched opponent
        # for the residual-ternary alphabet (e.g. 'int4w32' vs 'ternary_only_wr32').
        # 'aN' re-enables activation quantization for the deployable cells.
        if act_bits is not None:
            act_blk = weight_block if isinstance(weight_block, int) else 32
            return {"name": f"int{m_int.group(1)}" + (f"_{suffix}" if suffix else "") + f"_a{act_bits}",
                    "no_quant": False, "no_act_quant": False,
                    "block_size": act_blk, "bits": act_bits,
                    "mix_blocks": None, "mix_bits": None,
                    "weight_block": weight_block, "weight_residual": weight_residual,
                    "weight_int": int(m_int.group(1))}
        return {"name": f"int{m_int.group(1)}" + (f"_{suffix}" if suffix else ""),
                "no_quant": False, "no_act_quant": True,
                "block_size": None, "bits": None, "mix_blocks": None, "mix_bits": None,
                "weight_block": weight_block, "weight_residual": weight_residual,
                "weight_int": int(m_int.group(1))}
    if act_bits is not None:
        raise ValueError(f"act-precision suffix 'a{act_bits}' only supported on intN tokens (got '{token}')")
    m_act = re.fullmatch(r"act(\d+)", base)
    if m_act:
        # activation-decomposition cells: bf16 weights + quantized activations
        # ('act4w32' = bf16 weights, 4-bit acts in blocks of 32). Isolates the
        # activation-side cost from the weight-side cost in the 2x2.
        blk = weight_block if isinstance(weight_block, int) else None
        return {"name": f"act{m_act.group(1)}" + (f"_w{blk}" if blk else ""),
                "no_quant": False, "no_act_quant": False,
                "block_size": blk, "bits": int(m_act.group(1)),
                "mix_blocks": None, "mix_bits": None,
                "weight_block": None, "weight_residual": False,
                "weight_bf16": True}
    if ":" not in base:
        raise ValueError(f"unknown config token {token!r}")
    block_part, bits_part = base.split(":", 1)

    mix_bits = None
    if "-" in bits_part:
        b1, b2 = bits_part.split("-", 1)
        mix_bits = (int(b1), int(b2))
        bits = mix_bits[0]
    else:
        bits = int(bits_part)

    mix_blocks = None
    if "-" in block_part:
        p1, p2 = block_part.split("-", 1)
        b1 = p1 if p1 == "full" else int(p1)
        b2 = p2 if p2 == "full" else int(p2)
        mix_blocks = (b1, b2)
        block = b1
    else:
        block = block_part if block_part == "full" else int(block_part)

    suffix = f"_{suffix}" if suffix else ""
    return {"name": f"block={block_part}_bits={bits_part}{suffix}", "no_quant": False,
            "no_act_quant": False, "block_size": block, "bits": bits,
            "mix_blocks": mix_blocks, "mix_bits": mix_bits,
            "weight_block": weight_block, "weight_residual": weight_residual}


def save_resume_state(resume_dir, model, optimizer, scheduler, step, total_steps, extra=None):
    """Atomically save full mid-run state (rotates: single state.pt)."""
    resume_dir = Path(resume_dir)
    resume_dir.mkdir(parents=True, exist_ok=True)
    tmp = resume_dir / "state.pt.tmp"
    final = resume_dir / "state.pt"
    state = {
        "step": step,
        "total_steps": total_steps,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state() if NP_AVAILABLE else None,
        "extra": extra or {},
        "saved_at": time.time(),
    }
    torch.save(state, tmp)
    os.replace(tmp, final)


def load_resume_state(resume_dir, model, optimizer, scheduler, device):
    """Returns (step, extra). extra carries loss bookkeeping across restarts."""
    final = Path(resume_dir) / "state.pt"
    if not final.exists():
        return 0, {}
    print(f"  Resuming from {final} ...")
    state = torch.load(final, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng_torch"].cpu())
    if state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
    random.setstate(state["rng_python"])
    if state["rng_numpy"] is not None and NP_AVAILABLE:
        np.random.set_state(state["rng_numpy"])
    step = state["step"]
    print(f"  Resumed at step {step} (saved {time.strftime('%H:%M:%S', time.localtime(state['saved_at']))})")
    return step, state.get("extra") or {}


def evaluate_loss(model, loader, device):
    """Token-weighted mean loss over a loader."""
    model.eval()
    total = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            n_tokens = (batch["labels"] != -100).sum().item()
            total += outputs.loss.item() * n_tokens
            total_tokens += n_tokens
    model.train()
    return total / max(total_tokens, 1)


def layer_quant_map(model):
    """Per-layer quantization configuration (for reproducibility of mixed configs).

    bits is recovered from the activation range: (a, b) with b = 2^(k-1) - 1 -> k bits.
    """
    m = {}
    for name, mod in model.named_modules():
        if isinstance(mod, BitLinear):
            hi = mod.mx_activation_range[1]
            bits = (int(hi) + 1).bit_length() if mod.mx_activation_range is not None else None
            m[name] = {
                "block": None if mod.mx_block_size is None else int(mod.mx_block_size),
                "bits": bits if mod.mx_activation_range is not None else None,
                "activation_measure": type(mod.activation_measure).__name__ if mod.activation_measure is not None else None,
                "weight_block": None if mod.weight_block_size is None else (
                    mod.weight_block_size if isinstance(mod.weight_block_size, str)
                    else (list(mod.weight_block_size) if isinstance(mod.weight_block_size, (tuple, list))
                          else int(mod.weight_block_size))),
            }
    return m


def run_experiment(
    model_path,
    data_dir,
    spec,
    run_id,
    seed=42,
    epochs=1,
    max_seq_len=2048,
    batch_size=1,
    grad_accum=16,
    eval_batch_size=8,
    lr=1e-4,
    device="cuda",
    dtype=torch.bfloat16,
    wandb_enabled=False,
    optimizer_type="adamw",
    lr_schedule="cosine",
    train_ds=None,
    val_ds=None,
    test_ds=None,
    quant_probe_ds=None,
    resume_dir=None,
    checkpoint_dir=None,
    results_file=None,
    status_file=None,
    ledger_file=None,
    resume_every=250,
    val_probe_samples=1000,
    provenance=None,
):
    config_name = spec["name"]
    print(f"\n{'='*60}")
    print(f"  Experiment: {run_id}  ({config_name}, seed={seed})")
    print(f"{'='*60}")

    set_seed(seed)

    exp_t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = OLMO_CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model from {model_path} ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    load_time = time.time() - t0
    print(f"  Model loaded in {load_time:.1f}s (gradient checkpointing ON)")

    block_size = spec["block_size"]
    activation_bits = spec["bits"]
    no_quant = spec["no_quant"]
    no_act_quant = spec["no_act_quant"]

    if no_quant:
        print(f"  Skipping quantization (full-precision bf16 baseline)")
    else:
        mx_block = block_size if block_size != "full" else model.config.hidden_size
        activation_range = activation_bits if isinstance(activation_bits, (tuple, list)) else activation_bits
        if activation_range is None:
            # ternary_only: activation_measure is None; BitLinear still requires a
            # valid range at construction (old study passed 0 the same way)
            activation_range = 0

        replace_kwargs = {
            "mx": True,
            "mx_block_size": mx_block,
            "mx_activation_range": activation_range,
            "weight_range": (-1, 1),
            "weight_measure": "AbsMean",
            "strategy": "round_clamp",
            "norm": "LayerNorm",
            "lambda_": 1.0,
        }
        if no_act_quant:
            replace_kwargs["activation_measure"] = None
            print(f"  Replacing Linears with BitLinear (ternary weights, NO activation quantization)")
        else:
            print(f"  Replacing Linears with BitLinear(mx=True, block_size={mx_block}, bits={activation_range})")
        if spec.get("weight_block"):
            replace_kwargs["weight_block_size"] = spec["weight_block"]
            if spec["weight_block"] == "row":
                print("  Block-wise ternary WEIGHTS: per-row scales (one per output channel)")
            elif spec["weight_block"] == "col":
                print("  Block-wise ternary WEIGHTS: per-column scales (one per input channel)")
            elif isinstance(spec["weight_block"], tuple):
                print(f"  Block-wise ternary WEIGHTS: 2D tiles {spec['weight_block'][0]}x{spec['weight_block'][1]}")
            else:
                print(f"  Block-wise ternary WEIGHTS: blocks of {spec['weight_block']} along in_features")
        if spec.get("weight_bf16"):
            # decomposition cell: bf16 weights, only the activation path is
            # quantized (the 'actNwM' tokens)
            replace_kwargs["weight_measure"] = None
            print(f"  BF16 WEIGHTS + activation quant only "
                  f"(act bits {activation_range}, block {mx_block})")
        if spec.get("weight_int"):
            replace_kwargs["weight_range"] = range_from_bits(spec["weight_int"])
            replace_kwargs["weight_measure"] = "AbsMax"
            print(f"  UNIFORM int{spec['weight_int']} WEIGHTS control: AbsMax scale, "
                  f"{spec['weight_block'] if spec['weight_block'] else 'per-tensor'} partition")
        if spec.get("weight_residual"):
            replace_kwargs["weight_residual"] = spec["weight_residual"]
            _p = spec["weight_residual"] if isinstance(spec["weight_residual"], int) and spec["weight_residual"] > 1 else 2
            print(f"  RESIDUAL ternary WEIGHTS: {_p} ternary passes on the residual ladder "
                  f"(blocks of {spec['weight_block']})")
        orig_head = getattr(model, "lm_head", None)
        replace_modules(model, nn.Linear, BitLinear, replace_kwargs)
        if spec.get("no_quant_head") and orig_head is not None:
            model.lm_head = orig_head
            print("  lm_head restored to bf16 (no_quant_head sanity diagnostic)")

        if spec["mix_blocks"] is not None or spec["mix_bits"] is not None:
            apply_mixed_overrides(model, spec["mix_blocks"], spec["mix_bits"], model.config.hidden_size)

        num_bitlinear = sum(1 for m in model.modules() if isinstance(m, BitLinear))
        print(f"  Replaced with {num_bitlinear} BitLinear layers")
        quant_map = layer_quant_map(model)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params/1e9:.2f}B total, {n_trainable/1e9:.2f}B trainable")

    # ------------------------------------------------------------------ data
    collate = lambda b: collate_fn(b, tokenizer.pad_token_id)

    train_loader_len = len(train_ds) // batch_size
    print(f"  Data: train={len(train_ds)} val={len(val_ds) if val_ds else 0} "
          f"test={len(test_ds) if test_ds else 0}")

    has_bitlinear = any(isinstance(m, BitLinear) for m in model.modules()) and not no_act_quant
    if has_bitlinear:
        probe_loader = DataLoader(quant_probe_ds, batch_size=batch_size, shuffle=False,
                                  collate_fn=collate, num_workers=0)
        print(f"  Measuring pre-training quantization error ...")
        quant_pre = measure_quant_error(model, probe_loader, device, n_batches=5)
        print(f"    act_mse={quant_pre['act_mse']:.6f}  act_snr_db={quant_pre['act_snr_db']:.2f}  "
              f"snr_by_depth={ {k: round(v, 2) for k, v in quant_pre['act_snr_db_by_depth'].items()} }")
    else:
        print(f"  Skipping quantization error measurement (no activation quantization)")
        quant_pre = {"act_mse": 0.0, "act_snr_db": 0.0,
                     "act_mse_by_depth": {}, "act_snr_db_by_depth": {}}
    if wandb_enabled and has_bitlinear:
        wandb.log({
            f"{config_name}/quant/mse_pre": quant_pre["act_mse"],
            f"{config_name}/quant/snr_db_pre": quant_pre["act_snr_db"],
        })

    # ------------------------------------------------------------- optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_type == "adamw8bit" and BNB_AVAILABLE:
        print(f"  Using 8-bit AdamW (bitsandbytes) for memory efficiency")
        optimizer = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.01)
    elif optimizer_type == "adamw8bit" and not BNB_AVAILABLE:
        print(f"  WARNING: 8-bit AdamW requested but bitsandbytes not available, falling back to AdamW")
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    batches_per_epoch = len(train_ds) // batch_size
    total_train_steps = epochs * (batches_per_epoch // grad_accum)
    print(f"  Training plan: {epochs} epoch(s), {batches_per_epoch} batches/epoch, "
          f"batch={batch_size}, grad_accum={grad_accum} -> {total_train_steps} steps")

    scheduler = None
    if lr_schedule == "cosine" and total_train_steps > 0:
        warmup_steps = max(1, total_train_steps // 10)
        scheduler = make_cosine_schedule(optimizer, warmup_steps, total_train_steps)
        print(f"  LR schedule: cosine (warmup={warmup_steps}, total={total_train_steps})")

    start_step, resumed_extra = 0, {}
    if resume_dir:
        start_step, resumed_extra = load_resume_state(resume_dir, model, optimizer, scheduler, device)
        if start_step >= total_train_steps:
            print(f"  Resume state at/after final step ({start_step}) — skipping training")
        atomic_append_ledger(ledger_file, {"event": "resume" if start_step else "start",
                                           "run_id": run_id, "step": start_step})

    # ------------------------------------------------------- data order
    # Deterministic per-epoch permutation (pure function of seed+epoch), so the
    # data position at step s is always s*grad_accum batches into the epoch
    # sequence — no dataloader state needs saving for resume.
    def epoch_order(epoch):
        g = torch.Generator()
        g.manual_seed(seed * 100003 + epoch)
        return torch.randperm(len(train_ds), generator=g).tolist()

    # ------------------------------------------------------------- train
    model.train()
    total_steps = start_step
    total_loss = resumed_extra.get("total_loss", 0.0)
    step_losses = resumed_extra.get("step_losses", [])
    val_curve = resumed_extra.get("val_curve", [])
    step_times = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    val_probe_ds = None
    if val_ds is not None and val_probe_samples and len(val_ds) > val_probe_samples:
        val_probe_ds = PoolDataset(val_ds.examples, list(range(val_probe_samples)))
    elif val_ds is not None:
        val_probe_ds = val_ds

    def mid_val():
        if val_probe_ds is None:
            return None
        loader = DataLoader(val_probe_ds, batch_size=eval_batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0)
        return evaluate_loss(model, loader, device)

    train_t0 = time.time()
    pbar = tqdm(total=total_train_steps, initial=start_step,
                desc=f"  {run_id}", unit="step", leave=True)

    for epoch in range(epochs):
        epoch_start_batch = epoch * batches_per_epoch
        epoch_end_batch = epoch_start_batch + batches_per_epoch
        consumed_start = start_step * grad_accum
        if consumed_start >= epoch_end_batch:
            continue  # epoch already fully done
        lo = max(consumed_start, epoch_start_batch) - epoch_start_batch

        order = epoch_order(epoch)[lo:]
        batch_lists = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        loader = DataLoader(train_ds, batch_sampler=batch_lists, collate_fn=collate, num_workers=0)

        optimizer.zero_grad()
        for local_idx, batch in enumerate(loader):
            global_batch = epoch_start_batch + lo + local_idx
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            total_loss += loss.item() * grad_accum

            if (global_batch + 1) % grad_accum == 0:
                step_t0 = time.time()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()
                step_time = time.time() - step_t0
                step_times.append(step_time)
                total_steps += 1
                avg_loss = total_loss / (total_steps * grad_accum)
                step_losses.append(avg_loss)

                ms_step = step_times[-1] * 1000
                elapsed = time.time() - train_t0
                pbar.set_postfix({
                    "loss": f"{avg_loss:.4f}",
                    "ms/step": f"{ms_step:.1f}",
                    "elapsed": f"{elapsed:.0f}s",
                })
                pbar.update(1)

                write_live_status(status_file, run_id, config_name, total_steps,
                                  total_train_steps, avg_loss, ms_step,
                                  time.time() - exp_t0)

                if wandb_enabled and (total_steps % 5 == 0 or total_steps == 1):
                    wandb.log({
                        f"{config_name}/train/loss": avg_loss,
                        f"{config_name}/train/step": total_steps,
                    })

                # ---- periodic resume checkpoint + mid-run val probe
                if resume_dir and resume_every and total_steps % resume_every == 0 \
                        and total_steps < total_train_steps:
                    v = mid_val()
                    if v is not None:
                        val_curve.append({"step": total_steps, "loss": v})
                        print(f"\n  [step {total_steps}] val(probe)={v:.4f}")
                    save_resume_state(resume_dir, model, optimizer, scheduler,
                                      total_steps, total_train_steps,
                                      extra={"val_curve": val_curve,
                                             "step_losses": step_losses,
                                             "total_loss": total_loss})
                    atomic_append_ledger(ledger_file, {"event": "ckpt", "run_id": run_id,
                                                       "step": total_steps, "val": v})
                    print(f"  [step {total_steps}] resume state saved")

        print(f"  Epoch {epoch+1}/{epochs} done — steps={total_steps} "
              f"avg_loss={total_loss/max(total_steps*grad_accum,1):.4f}")
    pbar.close()

    # final resume checkpoint (crash between training end and final save)
    if resume_dir and start_step < total_steps:
        save_resume_state(resume_dir, model, optimizer, scheduler, total_steps,
                          total_train_steps,
                          extra={"val_curve": val_curve, "step_losses": step_losses,
                                 "total_loss": total_loss})

    train_wall_time = time.time() - train_t0
    ms_per_step = (sum(step_times) / len(step_times) * 1000) if step_times else 0.0
    print(f"  Train wall time: {train_wall_time:.1f}s  ({ms_per_step:.1f} ms/step)")

    if has_bitlinear:
        print(f"  Measuring post-training quantization error ...")
        quant_post = measure_quant_error(model, probe_loader, device, n_batches=5)
        print(f"    act_mse={quant_post['act_mse']:.6f}  act_snr_db={quant_post['act_snr_db']:.2f}  "
              f"snr_by_depth={ {k: round(v, 2) for k, v in quant_post['act_snr_db_by_depth'].items()} }")
    else:
        quant_post = {"act_mse": 0.0, "act_snr_db": 0.0,
                      "act_mse_by_depth": {}, "act_snr_db_by_depth": {}}
    if wandb_enabled and has_bitlinear:
        wandb.log({
            f"{config_name}/quant/mse_post": quant_post["act_mse"],
            f"{config_name}/quant/snr_db_post": quant_post["act_snr_db"],
        })

    # ------------------------------------------------------------- final evals
    val_loss = float("nan")
    if val_ds is not None:
        write_live_status(status_file, run_id, config_name, total_steps, total_train_steps,
                          step_losses[-1] if step_losses else 0.0, ms_per_step,
                          time.time() - exp_t0, phase="val")
        loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0)
        t0 = time.time()
        val_loss = evaluate_loss(model, loader, device)
        print(f"  Val loss (full): {val_loss:.4f}  ({time.time()-t0:.1f}s)")
        if wandb_enabled:
            wandb.log({f"{config_name}/val/loss": val_loss})

    test_loss = float("nan")
    if test_ds is not None:
        write_live_status(status_file, run_id, config_name, total_steps, total_train_steps,
                          step_losses[-1] if step_losses else 0.0, ms_per_step,
                          time.time() - exp_t0, phase="test")
        loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0)
        t0 = time.time()
        test_loss = evaluate_loss(model, loader, device)
        print(f"  Test loss (held-out): {test_loss:.4f}  ({time.time()-t0:.1f}s)")
        if wandb_enabled:
            wandb.log({f"{config_name}/test/loss": test_loss})

    # ------------------------------------------------------------- checkpoint
    ckpt_path = None
    if checkpoint_dir:
        write_live_status(status_file, run_id, config_name, total_steps, total_train_steps,
                          step_losses[-1] if step_losses else 0.0, ms_per_step,
                          time.time() - exp_t0, phase="save_ckpt")
        ckpt_path = Path(checkpoint_dir) / run_id
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model.save_pretrained(ckpt_path, safe_serialization=True)
        tokenizer.save_pretrained(ckpt_path)
        print(f"  Checkpoint saved to {ckpt_path}  ({time.time()-t0:.1f}s)")
        atomic_append_ledger(ledger_file, {"event": "ckpt_final", "run_id": run_id,
                                           "path": str(ckpt_path)})

    peak_mem_gb = 0.0
    if device == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"  Peak GPU memory: {peak_mem_gb:.2f} GB")

    total_wall_time = time.time() - exp_t0
    print(f"  Total wall time: {total_wall_time:.1f}s")

    if wandb_enabled:
        wandb.log({
            f"{config_name}/train/wall_time_s": train_wall_time,
            f"{config_name}/train/ms_per_step": ms_per_step,
            f"{config_name}/peak_mem_gb": peak_mem_gb,
            f"{config_name}/total_wall_time_s": total_wall_time,
            f"{config_name}/load_time_s": load_time,
        })

    del model
    torch.cuda.empty_cache()

    # resume dir no longer needed once the final checkpoint exists
    if resume_dir and Path(resume_dir).exists():
        shutil.rmtree(resume_dir, ignore_errors=True)
        print(f"  Removed resume dir {resume_dir}")

    train_loss_avg = total_loss / max(total_steps * grad_accum, 1)
    last100 = step_losses[-100:] if step_losses else []
    result = {
        "run_id": run_id,
        "config": config_name,
        "seed": seed,
        "block_size": block_size,
        "activation_bits": activation_bits,
        "no_quant": no_quant,
        "no_act_quant": no_act_quant,
        "mix_blocks": list(spec["mix_blocks"]) if spec["mix_blocks"] else None,
        "mix_bits": list(spec["mix_bits"]) if spec["mix_bits"] else None,
        "weight_block": spec.get("weight_block"),
        "weight_residual_passes": (spec.get("weight_residual")
                                   if isinstance(spec.get("weight_residual"), int)
                                   and spec.get("weight_residual", 0) > 1 else None),
        "weight_int_bits": spec.get("weight_int"),
        "layer_quant_map": quant_map if not no_quant else {},
        "lr_schedule": lr_schedule,
        "optimizer": optimizer_type,
        "train_loss": train_loss_avg,
        "train_loss_last100": sum(last100) / len(last100) if last100 else train_loss_avg,
        "val_loss": val_loss,
        "val_best": min([val_loss] + [v["loss"] for v in val_curve]) if val_loss == val_loss else (
            min([v["loss"] for v in val_curve]) if val_curve else float("nan")),
        "val_curve": val_curve,
        "test_loss": test_loss,
        "gen_gap_test_minus_train": (test_loss - train_loss_avg)
            if (test_loss == test_loss and train_loss_avg == train_loss_avg) else float("nan"),
        "steps": total_steps,
        "total_steps_planned": total_train_steps,
        "resumed_from_step": start_step,
        "load_time_s": load_time,
        "train_wall_time_s": train_wall_time,
        "total_wall_time_s": total_wall_time,
        "ms_per_step": ms_per_step,
        "peak_mem_gb": peak_mem_gb,
        "act_mse_pre": quant_pre["act_mse"],
        "act_snr_db_pre": quant_pre["act_snr_db"],
        "act_snr_db_pre_by_depth": quant_pre["act_snr_db_by_depth"],
        "act_mse_post": quant_post["act_mse"],
        "act_snr_db_post": quant_post["act_snr_db"],
        "act_snr_db_post_by_depth": quant_post["act_snr_db_by_depth"],
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "loss_curve": step_losses,
        "provenance": provenance or {},
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if results_file:
        atomic_write_json(results_file, result)
        print(f"  Results written to {results_file}")

    atomic_append_ledger(ledger_file, {"event": "done", "run_id": run_id,
                                       "val": val_loss, "test": test_loss})
    write_live_status(status_file, run_id, config_name, total_steps, total_train_steps,
                      train_loss_avg, ms_per_step, time.time() - exp_t0, phase="done")
    return result


def derive_model_tag(model_path):
    p = str(model_path).lower()
    if "olmo3" in p or "olmo-3" in p:
        size = "7b" if "7b" in p else ("1b" if "1b" in p else "x")
        return f"olmo3-{size}"
    if "olmo" in p:
        size = "7b" if "7b" in p else ("1b" if "1b" in p else "x")
        return f"olmo2-{size}"
    return Path(model_path).name


def _user_set(flag):
    """True if the user explicitly passed the flag (smoke presets must not clobber it)."""
    argv = sys.argv
    if flag in argv:
        return True
    return any(a.startswith(flag + "=") for a in argv)


def main():
    parser = argparse.ArgumentParser(description="BitLinear MX on OLMo/Dolci — resumable unit runner")
    parser.add_argument("--model", type=str, default="/work/dfm/brainsurgery/models/olmo3_1025_7b",
                        help="Path to OLMo model")
    parser.add_argument("--model-tag", type=str, default=None,
                        help="Short tag for run_ids (default: derived from --model)")
    parser.add_argument("--data", type=str,
                        default="/work/dfm/HRM-Text/data/dfm10_dolci_tool_use_repaired_sources/dolci_tool_use_repaired",
                        help="Path to Dolci dataset root (used only if --hf-dataset is not set)")
    parser.add_argument("--hf-dataset", type=str, default="allenai/Dolci-Instruct-SFT",
                        help="HuggingFace dataset ID")
    parser.add_argument("--configs", type=str, required=True,
                        help="Exactly ONE config token: bf16 | ternary_only | block:bits | "
                             "mixed: '32:8-4' (bits), '16-64:8' (blocks), '16-full:4'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-samples", type=int, default=20000)
    parser.add_argument("--val-samples", type=int, default=4000)
    parser.add_argument("--test-samples", type=int, default=4000)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=["flat", "cosine"])
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adamw8bit"])
    parser.add_argument("--resume-every", type=int, default=250,
                        help="Save a resume checkpoint every N optimizer steps (0 = never)")
    parser.add_argument("--val-probe-samples", type=int, default=1000,
                        help="Val subset size for mid-run loss probes")
    # state locations
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--resume-dir-root", type=str, default="resume",
                        help="Per-unit resume dirs are <root>/<run_id>/")
    parser.add_argument("--splits-file", type=str, default="splits/seed42.json")
    parser.add_argument("--pool-cache", type=str, default="cache/pool.pt",
                        help="Tokenized pool cache (shared across units)")
    parser.add_argument("--ledger", type=str, default="ledger.jsonl")
    parser.add_argument("--status-file", type=str, default="status_live.json")
    parser.add_argument("--run-id", type=str, default=None,
                        help="Override the run_id (default: <model-tag>_<config>_seed<seed>)")
    # presets
    parser.add_argument("--no-quant-head", action="store_true",
                        help="Sanity diagnostic: keep lm_head in bf16 (not BitLinear)")
    parser.add_argument("--smoke", action="store_true", help="Quick 1B smoke test")
    parser.add_argument("--smoke-7b", action="store_true", help="Quick 7B smoke test")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb entirely")
    parser.add_argument("--wandb-project", type=str, default="bitlinear-mx-feasibility")
    parser.add_argument("--wandb-offline", action="store_true", help="Run wandb in offline mode")
    args = parser.parse_args()

    if args.smoke or args.smoke_7b:
        if args.smoke_7b:
            args.model = "/work/dfm/brainsurgery/models/olmo3_1025_7b"
            args.optimizer = "adamw8bit"
        else:
            args.model = "/work/dfm/brainsurgery/models/olmo_2_1b"
        args.hf_dataset = "allenai/Dolci-Instruct-SFT"
        args.train_samples, args.val_samples, args.test_samples = 120, 40, 40
        args.epochs = 1
        args.batch_size = 1
        args.grad_accum = 2
        args.max_seq_len = 512
        if not _user_set("--resume-every"):
            args.resume_every = 5
        args.val_probe_samples = 20
        if not _user_set("--configs"):
            args.configs = "32:8"

    spec = parse_config_token(args.configs.strip())
    spec["no_quant_head"] = args.no_quant_head
    model_tag = args.model_tag or derive_model_tag(args.model)
    run_id = args.run_id or f"{model_tag}_{spec['name']}_seed{args.seed}"
    results_file = Path(args.results_dir) / f"{run_id}.json"
    resume_dir = Path(args.resume_dir_root) / run_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    # ---- skip if done
    if results_file.exists():
        print(f"  {run_id} already done ({results_file}) — skipping")
        # clean up any stale resume dir for a done unit
        if resume_dir.exists():
            shutil.rmtree(resume_dir, ignore_errors=True)
        return

    print(f"\nBitLinear MX unit: {run_id}")
    print(f"  Model: {args.model} (tag={model_tag})")
    print(f"  Data:  {args.hf_dataset or args.data}")
    print(f"  Config: {args.configs} | seed={args.seed} | optimizer={args.optimizer} | "
          f"lr={args.lr} ({args.lr_schedule}) | seq={args.max_seq_len} | "
          f"batch={args.batch_size} x accum={args.grad_accum}")
    print(f"  Splits: {args.splits_file} | resume-every={args.resume_every}")

    wandb_enabled = WANDB and not args.no_wandb
    if wandb_enabled:
        if args.wandb_offline:
            os.environ["WANDB_MODE"] = "offline"
        try:
            wandb.init(project=args.wandb_project, config=vars(args), name=run_id)
        except Exception as e:
            print(f"  WARNING: wandb.init failed ({type(e).__name__}) — falling back to JSON-only logging")
            wandb_enabled = False
    if not wandb_enabled:
        print(f"  Wandb disabled — logging to JSON only")

    atomic_append_ledger(args.ledger, {"event": "claimed", "run_id": run_id})

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = OLMO_CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_pool = args.train_samples + args.val_samples + args.test_samples
    pool_cache = args.pool_cache
    if args.smoke or args.smoke_7b:
        # keep smoke runs out of the real pool cache
        pool_cache = str(Path(args.pool_cache).with_suffix("")) + f".smoke{args.max_seq_len}.pt"

    examples = build_or_load_pool(args.hf_dataset, args.data, tokenizer,
                                  args.max_seq_len, n_pool, pool_cache)

    metadata = {"hf_dataset": args.hf_dataset or args.data, "max_seq_len": args.max_seq_len,
                "tokenizer": type(tokenizer).__name__, "pool_cache": str(pool_cache)}
    train_idx, val_idx, test_idx = load_or_make_splits(
        args.splits_file, len(examples), args.train_samples, args.val_samples,
        args.test_samples, args.seed, metadata)

    train_ds = PoolDataset(examples, train_idx)
    val_ds = PoolDataset(examples, val_idx)
    test_ds = PoolDataset(examples, test_idx)
    quant_probe_ds = PoolDataset(examples, train_idx[:16])

    result = run_experiment(
        model_path=args.model,
        data_dir=args.data,
        spec=spec,
        run_id=run_id,
        seed=args.seed,
        epochs=args.epochs,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        device=device,
        dtype=dtype,
        wandb_enabled=wandb_enabled,
        optimizer_type=args.optimizer,
        lr_schedule=args.lr_schedule,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        quant_probe_ds=quant_probe_ds,
        resume_dir=str(resume_dir) if args.resume_every > 0 else None,
        checkpoint_dir=args.checkpoint_dir,
        results_file=str(results_file),
        status_file=args.status_file,
        ledger_file=args.ledger,
        resume_every=args.resume_every,
        val_probe_samples=args.val_probe_samples,
        provenance=collect_provenance(args),
    )

    print(f"\n  UNIT DONE: {run_id}")
    print(f"    train={result['train_loss']:.4f}  val={result['val_loss']:.4f}  "
          f"test={result['test_loss']:.4f}  snr={result['act_snr_db_post']:.2f} dB  "
          f"wall={result['total_wall_time_s']/60:.1f} min")


if __name__ == "__main__":
    main()
