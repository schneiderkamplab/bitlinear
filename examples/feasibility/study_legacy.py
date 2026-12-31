#!/usr/bin/env python3
"""
Feasibility study: BitLinear MX block-size sweep on OLMo with Dolci.

Loads a HuggingFace OLMo model, replaces all nn.Linear layers with BitLinear
in MX mode (per-block activation quantization with ternary weights), then
fine-tunes on the Dolci tool-use dataset. Sweeps over activation block sizes
and MX activation bit-widths to measure which configuration gives the best
trade-off between quantization granularity and downstream performance.

Usage:
    python study.py --model /path/to/olmo_2_7b --data /path/to/dolci/data --epochs 1
    python study.py --model /path/to/olmo_2_1b --data /path/to/dolci/data --epochs 1 --max-samples 500
    python study.py --smoke   # quick 1B smoke test with tiny sample
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer

from bitlinear import BitLinear, replace_modules
from bitlinear.bitlinear import round_clamp_blockwise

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


def measure_quant_error(model, data_loader, device, n_batches=5):
    """Measure activation quantization error (MSE + SNR) across BitLinear layers.

    Uses the exact same round_clamp_blockwise and norm from bitlinear.py,
    replaying the real quantization path on a few batches of real data.
    """
    hooks = []
    accumulators = {}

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
            accumulators[name]["mse_sum"] += mse.item()
            accumulators[name]["snr_sum"] += snr_db.item()
            accumulators[name]["count"] += 1
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            accumulators[name] = {"mse_sum": 0.0, "snr_sum": 0.0, "count": 0}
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

    total_mse = sum(a["mse_sum"] for a in accumulators.values())
    total_snr = sum(a["snr_sum"] for a in accumulators.values())
    total_count = sum(a["count"] for a in accumulators.values())

    if total_count == 0:
        return {"act_mse": float("nan"), "act_snr_db": float("nan")}

    return {
        "act_mse": total_mse / total_count,
        "act_snr_db": total_snr / total_count,
    }


def fmt_val(val, fmt, done=True):
    if not done:
        return "--"
    return fmt.format(val) if val == val else "--"


def build_overview(all_configs, all_results, current_idx=None, live_status=None):
    n_done = len(all_results)
    n_total = len(all_configs)
    lines = []
    status_line = f"  EXPERIMENT OVERVIEW  ({n_done}/{n_total} complete)"
    if current_idx is not None and current_idx < n_total:
        status_line += f"  — running: {all_configs[current_idx]}"
        if live_status:
            status_line += f"  |  {live_status}"

    lines.append(f"{'='*120}")
    lines.append(status_line)
    lines.append(f"{'='*120}")
    lines.append(f"{'#':>3}  {'Config':<24} {'Status':<10} {'Eval Loss':>10} {'Train Loss':>11} {'ms/step':>8} {'Peak GB':>8} {'Wall Time':>10} {'Act MSE':>10} {'Act SNR':>9}")
    lines.append(f"{'-'*120}")

    for i, config in enumerate(all_configs):
        if i < len(all_results):
            r = all_results[i]
            status = "done"
            lines.append(f"{i+1:>3}  {config:<24} {status:<10} {r['eval_loss']:>10.4f} {r['train_loss']:>11.4f} {r['ms_per_step']:>8.1f} {r['peak_mem_gb']:>8.2f} {r['total_wall_time_s']:>9.1f}s {r['act_mse_post']:>10.6f} {r['act_snr_db_post']:>8.2f}")
        elif i == current_idx:
            ls = live_status or "running"
            lines.append(f"{i+1:>3}  {config:<24} {ls:<10} {'--':>10} {'--':>11} {'--':>8} {'--':>8} {'--':>10} {'--':>10} {'--':>9}")
        else:
            lines.append(f"{i+1:>3}  {config:<24} {'pending':<10} {'--':>10} {'--':>11} {'--':>8} {'--':>8} {'--':>10} {'--':>10} {'--':>9}")

    lines.append(f"{'='*120}")
    return "\n".join(lines)


def print_overview(all_configs, all_results, current_idx=None, live_status=None, overview_file=None):
    text = build_overview(all_configs, all_results, current_idx, live_status)
    print(f"\n{text}\n")
    if overview_file:
        with open(overview_file, "w") as f:
            f.write(text + "\n")


def write_live_status(status_file, config_name, step, total_steps, loss, ms_per_step, elapsed_s, phase="train"):
    if not status_file:
        return
    with open(status_file, "w") as f:
        f.write(json.dumps({
            "config": config_name,
            "phase": phase,
            "step": step,
            "total_steps": total_steps,
            "loss": loss,
            "ms_per_step": ms_per_step,
            "elapsed_s": elapsed_s,
            "timestamp": time.strftime("%H:%M:%S"),
        }))


class _SimpleSubset(Dataset):
    """Lightweight subset view over a pre-loaded dataset."""
    def __init__(self, base, indices):
        self.base = base
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        return self.base[self.indices[idx]]


def run_experiment(
    model_path,
    data_dir,
    block_size,
    activation_bits,
    epochs=1,
    max_samples=None,
    max_seq_len=2048,
    batch_size=2,
    grad_accum=4,
    lr=1e-4,
    device="cuda",
    dtype=torch.bfloat16,
    eval_samples=100,
    wandb_enabled=False,
    exp_index=None,
    total_experiments=None,
    overview_file=None,
    status_file=None,
    all_configs=None,
    all_results=None,
    hf_dataset=None,
    optimizer_type="adamw",
    cached_data=None,
    seed=42,
    no_quant=False,
    no_act_quant=False,
    lr_schedule="flat",
    config_name_override=None,
):
    config_name = config_name_override or f"block={block_size}_bits={activation_bits}"
    exp_label = f"[{exp_index}/{total_experiments}]" if exp_index and total_experiments else ""
    print(f"\n{'='*60}")
    print(f"  {exp_label} Experiment: {config_name} (seed={seed})")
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

    num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    print(f"  Found {num_linear} nn.Linear layers")

    if no_quant:
        print(f"  Skipping quantization (full-precision bf16 baseline)")
    else:
        mx_block = block_size if block_size != "full" else model.config.hidden_size
        activation_range = activation_bits if isinstance(activation_bits, tuple) else activation_bits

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
        replace_modules(model, nn.Linear, BitLinear, replace_kwargs)

        num_bitlinear = sum(1 for m in model.modules() if isinstance(m, BitLinear))
        print(f"  Replaced with {num_bitlinear} BitLinear layers")

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params/1e9:.2f}B total, {n_trainable/1e9:.2f}B trainable")

    if cached_data is not None:
        train_ds, eval_ds = cached_data
        print(f"  Using cached data: {len(train_ds)} train, {len(eval_ds) if eval_ds else 0} eval")
    elif hf_dataset:
        print(f"  Loading HF dataset {hf_dataset} ...")
        n_train = max_samples or 2000
        n_eval = min(eval_samples, n_train // 5) if n_train >= 5 else 0
        train_ds = DolciHFDataset(hf_dataset, tokenizer, max_seq_len, n_train)
        if n_eval > 0 and len(train_ds) > n_eval:
            eval_ds = DolciHFDataset(hf_dataset, tokenizer, max_seq_len, n_train + n_eval)
            eval_ds.examples = eval_ds.examples[n_train:n_train + n_eval]
        else:
            eval_ds = None
    else:
        print(f"  Loading Dolci data from {data_dir} ...")
        n_train = max_samples or 2000
        n_eval = min(eval_samples, n_train // 5) if n_train >= 5 else 0
        train_ds = DolciDataset(data_dir, tokenizer, max_seq_len, n_train)
        if n_eval > 0 and len(train_ds) > n_eval:
            eval_ds = DolciDataset(data_dir, tokenizer, max_seq_len, n_train + n_eval)
            eval_ds.examples = eval_ds.examples[n_train:n_train + n_eval]
        else:
            eval_ds = None

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
        num_workers=0,
    )

    eval_loader = None
    if eval_ds is not None:
        eval_loader = DataLoader(
            eval_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
            num_workers=0,
        )

    has_bitlinear = any(isinstance(m, BitLinear) for m in model.modules()) and not no_act_quant
    if has_bitlinear:
        print(f"  Measuring pre-training quantization error ...")
        quant_pre = measure_quant_error(model, train_loader, device, n_batches=5)
        print(f"    act_mse={quant_pre['act_mse']:.6f}  act_snr_db={quant_pre['act_snr_db']:.2f}")
    else:
        print(f"  Skipping quantization error measurement (no activation quantization)")
        quant_pre = {"act_mse": 0.0, "act_snr_db": 0.0}
    if wandb_enabled and has_bitlinear:
        wandb.log({
            f"{config_name}/quant/mse_pre": quant_pre["act_mse"],
            f"{config_name}/quant/snr_db_pre": quant_pre["act_snr_db"],
        })

    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_type == "adamw8bit" and BNB_AVAILABLE:
        print(f"  Using 8-bit AdamW (bitsandbytes) for memory efficiency")
        optimizer = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.01)
    elif optimizer_type == "adamw8bit" and not BNB_AVAILABLE:
        print(f"  WARNING: 8-bit AdamW requested but bitsandbytes not available, falling back to AdamW")
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    total_train_steps = epochs * (len(train_loader) // grad_accum)

    scheduler = None
    if lr_schedule == "cosine" and total_train_steps > 0:
        warmup_steps = max(1, total_train_steps // 10)
        scheduler = make_cosine_schedule(optimizer, warmup_steps, total_train_steps)
        print(f"  LR schedule: cosine (warmup={warmup_steps}, total={total_train_steps})")

    model.train()
    total_steps = 0
    total_loss = 0.0
    step_losses = []
    step_times = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"  Training: {epochs} epoch(s), batch={batch_size}, grad_accum={grad_accum}, lr={lr}, steps={total_train_steps}")
    train_t0 = time.time()
    pbar = tqdm(
        total=total_train_steps,
        desc=f"  {exp_label} {config_name}",
        unit="step",
        leave=True,
    )
    for epoch in range(epochs):
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            total_loss += loss.item() * grad_accum

            if (batch_idx + 1) % grad_accum == 0:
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

                if status_file:
                    write_live_status(status_file, config_name, total_steps, total_train_steps, avg_loss, ms_step, elapsed)

                if all_configs and overview_file:
                    live = f"step {total_steps}/{total_train_steps} loss={avg_loss:.4f}"
                    print_overview(all_configs, all_results or [], current_idx=exp_index - 1, live_status=live, overview_file=overview_file)

                if wandb_enabled and (total_steps % 5 == 0 or total_steps == 1):
                    wandb.log({
                        f"{config_name}/train/loss": avg_loss,
                        f"{config_name}/train/step": total_steps,
                    })

        print(f"  Epoch {epoch+1}/{epochs} done — steps={total_steps} avg_loss={total_loss/max(total_steps*grad_accum,1):.4f}")
    pbar.close()
    train_wall_time = time.time() - train_t0
    ms_per_step = (sum(step_times) / len(step_times) * 1000) if step_times else 0.0
    print(f"  Train wall time: {train_wall_time:.1f}s  ({ms_per_step:.1f} ms/step)")

    if has_bitlinear:
        print(f"  Measuring post-training quantization error ...")
        quant_post = measure_quant_error(model, train_loader, device, n_batches=5)
        print(f"    act_mse={quant_post['act_mse']:.6f}  act_snr_db={quant_post['act_snr_db']:.2f}")
    else:
        quant_post = {"act_mse": 0.0, "act_snr_db": 0.0}
    if wandb_enabled and has_bitlinear:
        wandb.log({
            f"{config_name}/quant/mse_post": quant_post["act_mse"],
            f"{config_name}/quant/snr_db_post": quant_post["act_snr_db"],
        })

    eval_loss = float("nan")
    eval_wall_time = 0.0
    if eval_loader is not None:
        model.eval()
        eval_loss_total = 0.0
        eval_count = 0
        eval_t0 = time.time()
        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                eval_loss_total += outputs.loss.item()
                eval_count += 1
        eval_wall_time = time.time() - eval_t0
        eval_loss = eval_loss_total / max(eval_count, 1)
        print(f"  Eval loss: {eval_loss:.4f}  ({eval_wall_time:.1f}s)")
        if wandb_enabled:
            wandb.log({
                f"{config_name}/eval/loss": eval_loss,
                f"{config_name}/eval/wall_time_s": eval_wall_time,
            })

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

    result = {
        "config": config_name,
        "seed": seed,
        "block_size": block_size,
        "activation_bits": activation_bits,
        "no_quant": no_quant,
        "no_act_quant": no_act_quant,
        "lr_schedule": lr_schedule,
        "train_loss": total_loss / max(total_steps * grad_accum, 1),
        "eval_loss": eval_loss,
        "steps": total_steps,
        "load_time_s": load_time,
        "train_wall_time_s": train_wall_time,
        "eval_wall_time_s": eval_wall_time,
        "total_wall_time_s": total_wall_time,
        "ms_per_step": ms_per_step,
        "peak_mem_gb": peak_mem_gb,
        "act_mse_pre": quant_pre["act_mse"],
        "act_snr_db_pre": quant_pre["act_snr_db"],
        "act_mse_post": quant_post["act_mse"],
        "act_snr_db_post": quant_post["act_snr_db"],
        "loss_curve": step_losses,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="BitLinear MX block-size feasibility study")
    parser.add_argument("--model", type=str, default="/work/dfm/brainsurgery/models/olmo_2_7b",
                        help="Path to OLMo model")
    parser.add_argument("--data", type=str,
                        default="/work/dfm/HRM-Text/data/dfm10_dolci_tool_use_repaired_sources/dolci_tool_use_repaired",
                        help="Path to Dolci dataset root")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit training samples")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--block-sizes", type=str, default="16,32,64,128,256,full",
                        help="Comma-separated block sizes to sweep")
    parser.add_argument("--activation-bits", type=str, default="4,8",
                        help="Comma-separated MX activation bit-widths to sweep")
    parser.add_argument("--configs", type=str, default=None,
                        help="Specific configs, comma-separated. Supports 'bf16', 'ternary_only', and 'block:bits' (e.g. 'full:8,32:4'). Overrides --block-sizes/--activation-bits cross product.")
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated seeds for multi-seed runs (e.g. '1,2,3'). Default: single run with --data-seed.")
    parser.add_argument("--lr-schedule", type=str, default="flat",
                        choices=["flat", "cosine"],
                        help="LR schedule: flat (constant) or cosine (linear warmup 10% + cosine decay)")
    parser.add_argument("--output", type=str, default="results.json",
                        help="Output JSON file for results")
    parser.add_argument("--overview-file", type=str, default="overview.txt",
                        help="Live overview table file (for tmux dashboard)")
    parser.add_argument("--status-file", type=str, default="status.json",
                        help="Live status JSON file (for tmux dashboard)")
    parser.add_argument("--hf-dataset", type=str, default=None,
                        help="HuggingFace dataset ID (e.g. allenai/Dolci-Instruct-SFT). Overrides --data")
    parser.add_argument("--optimizer", type=str, default="adamw",
                        choices=["adamw", "adamw8bit"],
                        help="Optimizer type. adamw8bit uses bitsandbytes for low memory")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="Enable gradient checkpointing to save memory")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test with 1B model and tiny sample")
    parser.add_argument("--smoke-7b", action="store_true", help="Quick smoke test with 7B model, HF Dolci, 8-bit AdamW")
    parser.add_argument("--data-seed", type=int, default=42, help="Random seed for reproducible train/eval split")
    parser.add_argument("--cache-data", action="store_true",
                        help="Pre-load and cache dataset once, reuse across all configs (same train/eval split)")
    parser.add_argument("--wandb-project", type=str, default="bitlinear-mx-feasibility",
                        help="Wandb project name")
    parser.add_argument("--wandb-offline", action="store_true", help="Run wandb in offline mode")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb entirely")
    args = parser.parse_args()

    if args.smoke:
        args.model = "/work/dfm/brainsurgery/models/olmo_2_1b"
        args.max_samples = 100
        args.epochs = 1
        args.batch_size = 1
        args.grad_accum = 2
        args.eval_samples = 20
        args.max_seq_len = 512
        args.block_sizes = "32,full"
        args.activation_bits = "8"

    if args.smoke_7b:
        args.model = "/work/dfm/brainsurgery/models/olmo3_1025_7b"
        args.hf_dataset = "allenai/Dolci-Instruct-SFT"
        args.optimizer = "adamw8bit"
        args.max_samples = 20
        args.epochs = 1
        args.batch_size = 1
        args.grad_accum = 2
        args.eval_samples = 10
        args.max_seq_len = 512
        args.block_sizes = "32,full"
        args.activation_bits = "8"

    block_sizes = []
    for bs in args.block_sizes.split(","):
        bs = bs.strip()
        block_sizes.append(bs if bs == "full" else int(bs))

    activation_bits_list = [int(b) for b in args.activation_bits.split(",")]

    if args.configs:
        config_specs = []
        for token in args.configs.split(","):
            token = token.strip()
            if token == "bf16":
                config_specs.append({"name": "bf16", "no_quant": True, "no_act_quant": False, "block_size": None, "bits": None})
            elif token == "ternary_only":
                config_specs.append({"name": "ternary_only", "no_quant": False, "no_act_quant": True, "block_size": None, "bits": None})
            else:
                bs_str, bits_str = token.split(":")
                bs = bs_str if bs_str == "full" else int(bs_str)
                bits = int(bits_str)
                config_specs.append({"name": f"block={bs}_bits={bits}", "no_quant": False, "no_act_quant": False, "block_size": bs, "bits": bits})
    else:
        config_specs = [
            {"name": f"block={bs}_bits={bits}", "no_quant": False, "no_act_quant": False, "block_size": bs, "bits": bits}
            for bits in activation_bits_list
            for bs in block_sizes
        ]

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.data_seed]

    all_configs = []
    for spec in config_specs:
        for seed in seeds:
            all_configs.append(f"{spec['name']}_seed{seed}")
    total_experiments = len(all_configs)

    dtype = torch.bfloat16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    wandb_enabled = WANDB and not args.no_wandb
    if wandb_enabled:
        if args.wandb_offline:
            os.environ["WANDB_MODE"] = "offline"
        wandb.init(
            project=args.wandb_project,
            config={
                "model": args.model,
                "data": args.data,
                "block_sizes": block_sizes,
                "activation_bits": activation_bits_list,
                "epochs": args.epochs,
                "max_samples": args.max_samples,
                "max_seq_len": args.max_seq_len,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "lr_schedule": args.lr_schedule,
                "seeds": seeds,
                "eval_samples": args.eval_samples,
                "device": device,
                "dtype": str(dtype),
            },
        )
        print(f"  Wandb enabled: project={args.wandb_project}")
    else:
        print(f"  Wandb not installed — logging to JSON only")

    print(f"\nFeasibility study: OLMo + BitLinear MX")
    print(f"  Model: {args.model}")
    print(f"  Data: {args.data if not args.hf_dataset else args.hf_dataset}")
    print(f"  Block sizes: {block_sizes}")
    print(f"  Activation bits: {activation_bits_list}")
    print(f"  Epochs: {args.epochs}, max_samples: {args.max_samples}, batch: {args.batch_size}")
    print(f"  Device: {device}, dtype: {dtype}")
    print(f"  Total experiments: {total_experiments}")

    cached_data = None
    if args.cache_data:
        print(f"\n  Pre-loading and caching dataset (seed={args.data_seed}) ...")
        from transformers import AutoTokenizer
        cache_tokenizer = AutoTokenizer.from_pretrained(args.model)
        if cache_tokenizer.chat_template is None:
            cache_tokenizer.chat_template = OLMO_CHAT_TEMPLATE
        if cache_tokenizer.pad_token is None:
            cache_tokenizer.pad_token = cache_tokenizer.eos_token

        n_total = args.max_samples or 2000
        n_eval = min(args.eval_samples, n_total // 5) if n_total >= 5 else 0
        n_load = n_total + n_eval

        if args.hf_dataset:
            full_ds = DolciHFDataset(args.hf_dataset, cache_tokenizer, args.max_seq_len, n_load)
        else:
            full_ds = DolciDataset(args.data, cache_tokenizer, args.max_seq_len, n_load)

        import random
        rng = random.Random(args.data_seed)
        indices = list(range(len(full_ds)))
        rng.shuffle(indices)
        eval_indices = set(indices[:n_eval]) if n_eval > 0 else set()
        train_indices = indices[n_eval:] if n_eval > 0 else indices

        train_ds = _SimpleSubset(full_ds, train_indices)
        eval_ds = _SimpleSubset(full_ds, list(eval_indices)) if n_eval > 0 else None
        cached_data = (train_ds, eval_ds)
        print(f"  Cached: {len(train_ds)} train, {len(eval_ds) if eval_ds else 0} eval (deterministic split)")

    all_results = []
    done_configs = set()
    if args.output and Path(args.output).exists():
        try:
            with open(args.output) as f:
                prev = json.load(f)
            for r in prev:
                if "config" in r and "eval_loss" in r:
                    all_results.append(r)
                    done_configs.add(r["config"])
            if done_configs:
                print(f"  Resuming: {len(done_configs)} experiments already completed, skipping them")
        except (json.JSONDecodeError, KeyError):
            pass
    print_overview(all_configs, all_results, current_idx=None, overview_file=args.overview_file)

    sweep_t0 = time.time()
    exp_idx = 0
    for spec in config_specs:
        for seed in seeds:
            exp_idx += 1
            config_name = f"{spec['name']}_seed{seed}"
            if config_name in done_configs:
                print(f"  [{exp_idx}/{total_experiments}] {config_name} already done, skipping")
                continue
            result = run_experiment(
                model_path=args.model,
                data_dir=args.data,
                block_size=spec["block_size"] or "full",
                activation_bits=spec["bits"] or 0,
                epochs=args.epochs,
                max_samples=args.max_samples,
                max_seq_len=args.max_seq_len,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                device=device,
                dtype=dtype,
                eval_samples=args.eval_samples,
                wandb_enabled=wandb_enabled,
                exp_index=exp_idx,
                total_experiments=total_experiments,
                overview_file=args.overview_file,
                status_file=args.status_file,
                all_configs=all_configs,
                all_results=all_results,
                hf_dataset=args.hf_dataset,
                optimizer_type=args.optimizer,
                cached_data=cached_data,
                seed=seed,
                no_quant=spec["no_quant"],
                no_act_quant=spec["no_act_quant"],
                lr_schedule=args.lr_schedule,
                config_name_override=config_name,
            )
            all_results.append(result)

            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"  Saved intermediate results to {args.output}")

            print_overview(all_configs, all_results, current_idx=exp_idx if exp_idx < total_experiments else None, overview_file=args.overview_file)

    total_sweep_time = time.time() - sweep_t0
    print(f"  Total sweep time: {total_sweep_time:.1f}s ({total_sweep_time/60:.1f}m)")

    if wandb_enabled:
        table = wandb.Table(columns=[
            "Config", "Train Loss", "Eval Loss", "ms/step", "Peak GB",
            "Train Time", "Eval Time", "Act MSE", "Act SNR (dB)",
        ])
        for r in all_results:
            table.add_data(
                r["config"],
                f"{r['train_loss']:.4f}",
                f"{r['eval_loss']:.4f}",
                f"{r['ms_per_step']:.1f}",
                f"{r['peak_mem_gb']:.2f}",
                f"{r['train_wall_time_s']:.1f}",
                f"{r['eval_wall_time_s']:.1f}",
                f"{r['act_mse_post']:.6f}",
                f"{r['act_snr_db_post']:.2f}",
            )
        wandb.log({"summary_table": table})
        wandb.finish()

    print(f"\n{'='*120}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*120}")
    print(f"{'#':>3}  {'Config':<30} {'Eval Loss':>10} {'Train Loss':>11} {'ms/step':>8} {'Peak GB':>8} {'Train Time':>11} {'Eval Time':>10} {'Act MSE':>10} {'Act SNR':>9}")
    print(f"{'-'*120}")
    for i, r in enumerate(all_results):
        print(f"{i+1:>3}  {r['config']:<30} {r['eval_loss']:>10.4f} {r['train_loss']:>11.4f} {r['ms_per_step']:>8.1f} {r['peak_mem_gb']:>8.2f} {r['train_wall_time_s']:>10.1f}s {r['eval_wall_time_s']:>9.1f}s {r['act_mse_post']:>10.6f} {r['act_snr_db_post']:>8.2f}")

    if len(seeds) > 1:
        print(f"\n{'='*120}")
        print(f"  AGGREGATED (mean ± std across {len(seeds)} seeds)")
        print(f"{'='*120}")
        print(f"  {'Config':<30} {'Eval Loss':>18} {'Train Loss':>18} {'Act SNR':>14}")
        print(f"  {'-'*80}")
        for spec in config_specs:
            name = spec["name"]
            seed_results = [r for r in all_results if r["config"].startswith(name + "_seed")]
            if not seed_results:
                continue
            evals = [r["eval_loss"] for r in seed_results]
            trains = [r["train_loss"] for r in seed_results]
            snrs = [r["act_snr_db_post"] for r in seed_results]
            eval_mean = sum(evals) / len(evals)
            eval_std = (sum((e - eval_mean) ** 2 for e in evals) / len(evals)) ** 0.5
            train_mean = sum(trains) / len(trains)
            train_std = (sum((t - train_mean) ** 2 for t in trains) / len(trains)) ** 0.5
            snr_mean = sum(snrs) / len(snrs)
            snr_std = (sum((s - snr_mean) ** 2 for s in snrs) / len(snrs)) ** 0.5
            print(f"  {name:<30} {eval_mean:>8.4f} ± {eval_std:.4f}  {train_mean:>8.4f} ± {train_std:.4f}  {snr_mean:>6.2f} ± {snr_std:.2f}")

    print(f"\n  Total sweep time: {total_sweep_time:.1f}s ({total_sweep_time/60:.1f}m)")
    print(f"  Full results saved to {args.output}")


if __name__ == "__main__":
    main()
