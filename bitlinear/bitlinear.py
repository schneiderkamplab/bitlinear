from collections.abc import Sequence
from math import ceil
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import TorchLinear
from .norms import LayerNorm
from .measures import AbsMax, AbsMedian, AbsMean

def round_clamp(input, range, lambda_=1):
    return lambda_ * (input.round().clamp(range[0], range[1]) - input).detach() + input


def round_clamp_blockwise(input, range, block_size=32, lambda_=1):
    """
    Block-wise quantize-dequantize with per-block scaling (MX-FP4/NV-FP4 style).
    Quantizes each block to the integer range using per-block scales, then
    dequantizes back to float immediately. This preserves outlier robustness
    because each block's scale handles its own dynamic range.
    Returns: (dequantized_output, 1.0) — scale is 1.0 because dequant is done per-block.
    """
    *batch_dims, features = input.shape
    num_blocks = (features + block_size - 1) // block_size
    pad_size = num_blocks * block_size - features

    if pad_size > 0:
        input_padded = torch.nn.functional.pad(input, (0, pad_size))
    else:
        input_padded = input

    input_blocked = input_padded.view(*batch_dims, num_blocks, block_size)

    # Per-block scale: map block max to quantization range
    block_max = input_blocked.abs().amax(dim=-1, keepdim=True)
    block_max = torch.clamp(block_max, min=1e-8)

    quant_max = max(abs(range[0]), abs(range[1]))
    block_scale = quant_max / block_max  # (..., num_blocks, 1)

    # Quantize to integer range
    input_scaled = input_blocked * block_scale
    input_quant = input_scaled.round().clamp(range[0], range[1])

    # STE: gradient flows through as if identity in backward
    input_quant = lambda_ * (input_quant - input_scaled).detach() + input_scaled

    # Dequantize: divide out the per-block scale to return to float domain
    input_dequant = input_quant / block_scale

    # Reshape and remove padding
    input_dequant = input_dequant.view(*batch_dims, num_blocks * block_size)
    if pad_size > 0:
        input_dequant = input_dequant[..., :features]

    return input_dequant, 1.0


def quantize_weights_blockwise(weight, weight_range, measure, eps, block_size, lambda_=1):
    """
    Block-wise ternary weight quantization: per-block scale instead of one
    global AbsMean scale for the whole matrix. Blocks split the last
    (contraction / in_features) dimension, matching the MX convention.

    With a single global scale, low-magnitude regions of the matrix can fall
    entirely below the {-1,0,+1} decision threshold and quantize to all-zeros
    ("dead blocks"); a per-block scale revives them, analogous to how MX
    blocks protect activations from outlier channels.

    block_size: int -> blocks of that size along the last dim (MX convention),
                or (tile_h, tile_w) -> 2D tiles over (out_features, in_features),
                where 0/None means "full extent on this axis":
                  (1, in)  = per-row scales (one per output channel)
                  (out, 1) = per-column scales (one per input channel)

    measure: a Measure instance (e.g. AbsMean()) applied per block.
    Returns: (w_dequant, 1.0) — same shape as `weight`, scale folded in.
    """
    if isinstance(block_size, (tuple, list)):
        return quantize_weights_tiled(weight, weight_range, measure, eps,
                                      tuple(block_size), lambda_)
    *leading, features = weight.shape
    num_blocks = (features + block_size - 1) // block_size
    pad_size = num_blocks * block_size - features

    if pad_size > 0:
        w = F.pad(weight, (0, pad_size))
    else:
        w = weight
    w = w.reshape(*leading, num_blocks, block_size)

    # Per-block measure (e.g. AbsMean). For a partial tail block, exclude the
    # zero padding from the statistic so the block's scale is not biased.
    m = measure(w.detach(), keepdim=True)  # (..., num_blocks, 1)
    if pad_size > 0:
        valid = block_size - pad_size
        tail = w[..., -1, :valid].detach().abs()
        tail = (tail.mean(dim=-1, keepdim=True) if isinstance(measure, AbsMean)
                else tail.max(dim=-1, keepdim=True).values)
        m = torch.cat([m[..., :-1, :], tail.unsqueeze(-2)], dim=-2)

    quant_max = max(abs(weight_range[0]), abs(weight_range[1]))
    w_scale = quant_max / m.clamp(min=eps)  # (..., num_blocks, 1)

    w_scaled = w * w_scale
    w_quant = round_clamp(w_scaled, weight_range, lambda_)

    w_dequant = w_quant / w_scale
    w_dequant = w_dequant.reshape(*leading, num_blocks * block_size)
    if pad_size > 0:
        w_dequant = w_dequant[..., :features]

    return w_dequant, 1.0

def quantize_weights_tiled(weight, weight_range, measure, eps, tile, lambda_=1):
    """
    2D-tile generalization of block-wise ternary weight quantization.

    tile = (tile_h, tile_w) over (out_features, in_features); 0/None = full
    extent on that axis. So (1, in) is per-row scaling (one scale per output
    channel — what int8 kernels call per-channel quantization), (out, 1) is
    per-column scaling (one scale per input channel), and (32, 32) is a 2D
    tile. The classic MX convention (blocks along in_features only) is the
    (1, block) special case handled by quantize_weights_blockwise.

    Same math as the 1D path: per-tile scale = quant_max / measure(tile),
    rounding STE, scale folded into the returned weights. Padding cells
    (partial bottom/right tiles) are excluded from the statistic.
    """
    rows, cols = weight.shape
    th = rows if not tile[0] else min(int(tile[0]), rows)
    tw = cols if not tile[1] else min(int(tile[1]), cols)
    nb_r = (rows + th - 1) // th
    pad_r = nb_r * th - rows
    nb_c = (cols + tw - 1) // tw
    pad_c = nb_c * tw - cols

    if pad_r > 0 or pad_c > 0:
        w = F.pad(weight, (0, pad_c, 0, pad_r))
    else:
        w = weight
    w = w.reshape(nb_r, th, nb_c, tw)

    # per-tile statistic over (th, tw), with zero padding excluded so partial
    # edge tiles are not biased toward zero
    row_valid = torch.arange(nb_r * th, device=weight.device) < rows
    col_valid = torch.arange(nb_c * tw, device=weight.device) < cols
    mask = (row_valid.reshape(nb_r, th, 1, 1) &
            col_valid.reshape(1, 1, nb_c, tw)).to(weight.dtype)
    aw = w.detach().abs() * mask
    if isinstance(measure, AbsMean):
        m = aw.sum(dim=(1, 3), keepdim=True) / mask.sum(dim=(1, 3), keepdim=True).clamp(min=1)
    else:  # AbsMax and friends: padding zeros never raise the max
        m = aw.amax(dim=(1, 3), keepdim=True)
    # shape (nb_r, 1, nb_c, 1)

    quant_max = max(abs(weight_range[0]), abs(weight_range[1]))
    w_scale = quant_max / m.clamp(min=eps)

    w_scaled = w * w_scale
    w_quant = round_clamp(w_scaled, weight_range, lambda_)

    w_dequant = w_quant / w_scale
    w_dequant = w_dequant.reshape(nb_r * th, nb_c * tw)
    if pad_r > 0 or pad_c > 0:
        w_dequant = w_dequant[:rows, :cols]

    return w_dequant, 1.0

def quantize_weights_residual(weight, weight_range, measure, eps, block_size, lambda_=1, passes=2):
    """
    Per-block residual ternary: alphabet enrichment at fixed partition geometry.

    Pass 1 = standard block-wise ternary (AbsMean scale per block). Each
    further pass = block-wise ternary of the running residual W - sum(W_k),
    with its own per-block scale (same measure). k passes carry up to 3^k
    effective levels per block (a signed-digit / bitplane expansion in base 3
    with data-adaptive place values) and k scales of side information per
    block. All scales fold into the weights: runtime-free, no extra online
    ops, no extra memory traffic at inference.

    Gradient flows through all passes (each is an STE identity), so QAT
    trains all scales jointly with the weights.
    """
    total, _ = quantize_weights_blockwise(weight, weight_range, measure, eps,
                                          block_size, lambda_)
    for _ in range(passes - 1):
        r = weight - total
        delta, _ = quantize_weights_blockwise(r, weight_range, measure, eps,
                                              block_size, lambda_)
        total = total + delta
    return total, 1.0

def scale(input, range, measure, keepdim, eps):
    return max(abs(k) for k in range) / measure(input.detach(), keepdim=keepdim).clamp_(min=eps)

def range_from_bits(bits):
    return (ceil(-2**(bits-1)), ceil(2**(bits-1)-1))

def sample(input, range, lambda_=1):
    if range[0] != -1 or range[1] != 1:
        return round_clamp(input, range, lambda_)
    rand = torch.rand(input.size(), device=input.device, dtype=input.dtype)
    result = input.sign() * torch.where(input.abs() < rand, 0, 1)
    return lambda_ * (result-input).detach() + input

class BitLinear(nn.Linear):
    def __init__(
            self,
            in_features,
            out_features,
            bias=True,
            device=None,
            dtype=None,
            eps=1e-5,
            weight_range=1.58,
            weight_measure="AbsMean",
            activation_range=8,
            mx_activation_range=8,
            activation_measure="AbsMax",
            kernel="TorchLinear",
            strategy="round_clamp",
            norm="LayerNorm",
            lambda_=1.0,
            mx=False, # use mixed precision (fp8) for activation quantization in online manner
            mx_block_size=32,
            weight_block_size=None, # block-wise ternary weight quantization (None = per-tensor scale);
                                    # int = blocks along in_features, "row"/"col" = per-row/per-column
                                    # scales, (h, w) = 2D tiles
            weight_residual=False,  # per-block residual ternary: second ternary pass on the rounding
                                    # residual (alphabet enrichment, still runtime-free)
        ):
        super(BitLinear, self).__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.eps = eps
        self.weight_range = weight_range if isinstance(weight_range, Sequence) else range_from_bits(weight_range)
        self.weight_measure = eval(weight_measure)() if isinstance(weight_measure, str) else weight_measure
        self.activation_range = activation_range if isinstance(activation_range, Sequence) else range_from_bits(activation_range)
        self.activation_measure = eval(activation_measure)() if isinstance(activation_measure, str) else activation_measure
        self.kernel = eval(kernel)() if isinstance(kernel, str) else kernel
        self.strategy = eval(strategy) if isinstance(strategy, str) else strategy
        self.norm = eval(norm)(in_features) if isinstance(norm, str) else norm
        self.lambda_ = lambda_
        self.mx = mx
        self.mx_block_size = mx_block_size
        self.weight_block_size = weight_block_size
        self.weight_residual = weight_residual
        self.mx_activation_range = mx_activation_range if isinstance(mx_activation_range, Sequence) else range_from_bits(mx_activation_range)

    def __repr__(self):
        return f"BitLinear(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, eps={self.eps}, weight_range={self.weight_range}, weight_measure={self.weight_measure}, activation_range={self.activation_range}, activation_measure={self.activation_measure}, kernel={self.kernel}, strategy={self.strategy}, lambda_={self.lambda_}, mx={self.mx}, mx_block_size={self.mx_block_size})"

    def forward(self, x):
        x_norm = self.norm(x) if self.norm is not None else x
        if self.activation_measure is None:
            x_scale, x_quant = 1, x
        elif self.mx:
            x_quant, x_scale = round_clamp_blockwise(
                x_norm, 
                self.mx_activation_range, 
                block_size=self.mx_block_size,
                lambda_=self.lambda_
            )
        else:
            x_scale = scale(x_norm, self.activation_range, self.activation_measure, True, self.eps)
            x_quant = self.strategy(x_norm * x_scale, self.activation_range, self.lambda_)
        if self.weight_measure is None:
            w_scale, w_quant = 1, self.weight
        elif self.weight_block_size:
            wbs = self.weight_block_size
            if wbs == "row":
                wbs = (1, self.in_features)      # one scale per output channel
            elif wbs == "col":
                wbs = (self.out_features, 1)     # one scale per input channel
            wfn = None
            passes = 0
            if self.weight_residual:
                wfn = quantize_weights_residual
                passes = self.weight_residual if isinstance(self.weight_residual, int) and self.weight_residual > 1 else 2
            else:
                wfn = quantize_weights_blockwise
            w_quant, w_scale = wfn(
                self.weight, self.weight_range, self.weight_measure,
                self.eps, wbs, self.lambda_, **({"passes": passes} if wfn is quantize_weights_residual else {})
            )
        else:
            w_scale = scale(self.weight, self.weight_range, self.weight_measure, False, self.eps)
            w_quant = self.strategy(self.weight * w_scale, self.weight_range, self.lambda_)
        y_quant = self.kernel(x_quant, w_quant, self.bias)
        y_quant = y_quant / (w_scale * x_scale)
        return y_quant

class FrozenBitLinear(nn.Linear):
    def __init__(self, bitlinear):
        bias = bitlinear.bias is not None
        super(FrozenBitLinear, self).__init__(
            in_features=bitlinear.in_features,
            out_features=bitlinear.out_features,
            bias=bias,
            device=bitlinear.device,
            dtype=bitlinear.dtype,
        )
        if bias:
            self.bias.data = bitlinear.bias.data
        self.eps = bitlinear.eps
        self.activation_range = bitlinear.activation_range
        self.activation_measure = bitlinear.activation_measure
        if self.weight_measure is None:
            self.w_scale, self.w_quant = 1, bitlinear.weight
        else:
            self.w_scale = scale(bitlinear.weight, bitlinear.weight_range, bitlinear.weight_measure, False, self.eps)
            self.w_quant = self.strategy(bitlinear.weight * self.w_scale, bitlinear.weight_range)

    def forward(self, x):
        if self.activation_measure is None:
            x_scale, x_quant = 1, x
        else:
            x_norm = torch.layer_norm(x, x.size()[1:])
            x_scale = scale(x_norm, self.activation_range, self.activation_measure, True, self.eps)
            x_quant = self.strategy(x_norm * x_scale, self.activation_range)
        y_quant = self.kernel(x_quant, self.w_quant, self.bias)
        y = y_quant / (self.w_scale * x_scale)
        return y

def replace_modules(model, old_class=nn.Linear, new_class=BitLinear, new_class_kwargs={}, match_name="", prefix=""):
    for name, module in model.named_children():
        qual_name = prefix + "." + name
        if isinstance(module, old_class) and re.search(match_name, qual_name) is not None:
            kwargs = dict(new_class_kwargs)
            kwargs["in_features"] = module.in_features
            kwargs["out_features"] = module.out_features
            bias = getattr(module, "bias", None) is not None
            kwargs["bias"] = bias
            kwargs["device"] = module.weight.device
            new_module = new_class(**kwargs)
            new_module.weight.data = module.weight.data
            if bias:
                new_module.bias.data = module.bias.data
            setattr(model, name, new_module)
        else:
            replace_modules(module, old_class, new_class, new_class_kwargs, match_name, prefix=qual_name)

def bitlinearize(model, old_class=nn.Linear, new_class=BitLinear, replacements=[{}]):
    for replacement in replacements:
        replacement = dict(replacement)
        match_name = replacement.pop("match_name", "")
        replace_modules(
            model=model,
            old_class=old_class,
            new_class=new_class,
            new_class_kwargs=replacement,
            match_name=match_name,
        )
    return model

def set_lambda_(model, lambda_=1.0):
    assert 0.0 <= lambda_ <= 1.0
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.lambda_ = lambda_
