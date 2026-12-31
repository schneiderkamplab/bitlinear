"""CIFAR-100 BitLinear MX training.

Trains a small model on CIFAR-100 with configurable BitLinear quantization
(ternary weights + per-block MX-style activation quantization) and reports
test accuracy, so quantization configs can be compared at toy scale.

Usage:
    python train.py --config fp32
    python train.py --config b32:8 --arch vit --epochs 20 --device cuda:0
    python train.py --list-configs
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[2]))

from bitlinear import BitLinear, replace_modules
from bitlinear.bitlinear import range_from_bits


# ---------------------------------------------------------------------------
# model definitions
# ---------------------------------------------------------------------------

class ConvStem(nn.Module):
    """FP32 convolutions; BitLinear replaces the linear layers after the stem."""

    def __init__(self, width=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1, stride=2), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, width, 3, padding=1, stride=2), nn.BatchNorm2d(width), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.width = width

    def forward(self, x):
        return self.features(x)


class CNN(nn.Module):
    def __init__(self, width=256, num_classes=100):
        super().__init__()
        self.stem = ConvStem(width)
        self.head = nn.Sequential(
            nn.Linear(width, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.stem(x))


class Attention(nn.Module):
    """Explicit attention with nn.Linear qkv/out projections so that
    replace_modules quantizes them (nn.MultiheadAttention would bypass them:
    torch's MHA calls F.linear on out_proj.weight directly, never the module)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out(att.transpose(1, 2).reshape(B, T, D))


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    def __init__(self, dim=256, depth=6, heads=4, patch=4, num_classes=100):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch, stride=patch)
        num_patches = (32 // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, num_patches + 1, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        x = x + self.pos
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))


# ---------------------------------------------------------------------------
# quantization configs (names match the OLMo feasibility study)
# ---------------------------------------------------------------------------

BASE_KWARGS = dict(
    weight_range=(-1, 1),
    weight_measure="AbsMean",
    strategy="round_clamp",
    norm="LayerNorm",
    lambda_=1.0,
)


# mixed-precision configs: (block_first_half, block_second_half, bits_first_half, bits_second_half)
# the BitLinear layers are ordered by depth; the first half is the "early" layers
MIXED_CONFIGS = {
    "mx16-32:8": (16, 32, 8, 8),
    "mx16-32:4": (16, 32, 4, 4),
    "mx32:8-4": (32, 32, 8, 4),
}


def config_kwargs(name):
    """Map a config name like b32:8 / full:8 / ternary_only / fp32 to BitLinear kwargs."""
    if name == "fp32":
        return None
    if name == "ternary_only":
        return dict(BASE_KWARGS, activation_measure=None)
    assert ":" in name, f"unknown config {name!r} (expected bK:bits, e.g. b32:8)"
    block, bits = name.split(":")
    block = block.lstrip("b")
    kwargs = dict(
        BASE_KWARGS,
        mx=True,
        mx_activation_range=range_from_bits(int(bits)),
        activation_range=range_from_bits(int(bits)),
    )
    if block == "full":
        # block size is set per-layer after replacement (== in_features)
        kwargs["mx_full"] = True
    else:
        kwargs["mx_block_size"] = int(block)
    return kwargs


def build_model(config, arch="cnn"):
    if arch == "cnn":
        model = CNN()
    elif arch == "vit":
        model = ViT()
    else:
        raise ValueError(arch)
    if config in MIXED_CONFIGS:
        b1, b2, bits1, bits2 = MIXED_CONFIGS[config]
        kwargs = dict(
            BASE_KWARGS, mx=True,
            mx_activation_range=range_from_bits(bits1),
            activation_range=range_from_bits(bits1),
            mx_block_size=b1,
        )
        replace_modules(model, nn.Linear, BitLinear, kwargs)
        mods = [m for m in model.modules() if isinstance(m, BitLinear)]
        half = (len(mods) + 1) // 2
        for i, m in enumerate(mods):
            if i >= half:
                m.mx_block_size = b2
                m.mx_activation_range = range_from_bits(bits2)
        return model, True
    kwargs = config_kwargs(config)
    if kwargs is None:
        return model, False
    kwargs = dict(kwargs)
    mx_full = kwargs.pop("mx_full", False)
    replace_modules(model, nn.Linear, BitLinear, kwargs)
    if mx_full:
        for m in model.modules():
            if isinstance(m, BitLinear):
                m.mx_block_size = m.in_features
    return model, True


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def get_loaders(data_dir, batch_size, workers=4):
    mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train = datasets.CIFAR100(data_dir, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR100(data_dir, train=False, download=True, transform=test_tf)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True),
        DataLoader(test, batch_size=512, shuffle=False, num_workers=workers),
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="b32:8", help="fp32 | ternary_only | full:8 | b32:8 ...")
    parser.add_argument("--arch", type=str, default="cnn", choices=["cnn", "vit"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--data", type=str, default=str(Path(__file__).parent / "data"))
    parser.add_argument("--out", type=str, default=str(Path(__file__).parent / "results"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--list-configs", action="store_true")
    args = parser.parse_args()

    if args.list_configs:
        for c in ["fp32", "ternary_only", "full:8", "full:4", "b16:8", "b32:8", "b64:8",
                  "b16:4", "b32:4", "b64:4", *MIXED_CONFIGS]:
            print(c)
        return

    torch.manual_seed(args.seed)
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, quantized = build_model(args.config, args.arch)
    model.to(device)
    n_bitlinear = sum(1 for m in model.modules() if isinstance(m, BitLinear))

    train_loader, test_loader = get_loaders(args.data, args.batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps)

    print(f"config={args.config} arch={args.arch} quantized={quantized} bitlinear_layers={n_bitlinear} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    history, best_acc, t0 = [], 0.0, time.time()
    for epoch in range(args.epochs):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * y.size(0)
            seen += y.size(0)
        acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, acc)
        history.append({"epoch": epoch + 1, "train_loss": running / seen, "test_acc": acc})
        print(f"epoch {epoch+1}/{args.epochs} loss {running/seen:.4f} test_acc {acc:.4f} "
              f"({(time.time()-t0)/(epoch+1):.0f}s/ep)")

    wall = time.time() - t0
    tag = f"{args.arch}_{args.config}_seed{args.seed}"
    torch.save(model.state_dict(), out / f"model_{tag}.pt")
    result = {
        "config": args.config, "arch": args.arch, "quantized": quantized,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "final_test_acc": history[-1]["test_acc"], "best_test_acc": best_acc,
        "train_loss": history[-1]["train_loss"], "wall_time_s": wall,
        "s_per_epoch": wall / args.epochs, "history": history,
        "n_bitlinear_layers": n_bitlinear,
    }
    with open(out / f"result_{tag}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved {out}/result_{tag}.json — best acc {best_acc:.4f}")


if __name__ == "__main__":
    main()
