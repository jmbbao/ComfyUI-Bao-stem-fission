# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modifications for ComfyUI-Bao-stem-fission INT8 ConvRot quantization and inference.
#
# Licensed under the MIT license (see LICENSE).

"""ConvRot INT8 quantization helpers and runtime linear layer for Stem Fission."""

from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

CONVROT_GROUP_SIZES = (256, 64, 16)
DEFAULT_CONVROT_GROUP_SIZE = 256

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], Tensor] = {}


def get_regular_hadamard(
    size: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Returns a cached normalized Regular Hadamard matrix of power-of-4 size."""
    dev = torch.device(device)
    cache_key = (size, str(dev), dtype)
    cached = _HADAMARD_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cpu_key = (size, "cpu", torch.float32)
    base = _HADAMARD_CACHE.get(cpu_key)
    if base is None:
        if size < 4 or (size & (size - 1)) != 0 or (size.bit_length() - 1) % 2 != 0:
            raise ValueError(f"ConvRot Regular Hadamard size must be a power of 4 >= 4, got {size}")
        h4 = torch.tensor(
            [
                [1.0, 1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        base = (h / (size**0.5)).contiguous()
        _HADAMARD_CACHE[cpu_key] = base

    result = base.to(device=dev, dtype=dtype).contiguous()
    _HADAMARD_CACHE[cache_key] = result
    return result


def select_convrot_group_size(in_features: int, max_group_size: int = DEFAULT_CONVROT_GROUP_SIZE) -> int | None:
    """Returns the largest power-of-4 ConvRot group size <= max_group_size dividing in_features."""
    for candidate in CONVROT_GROUP_SIZES:
        if candidate <= max_group_size and in_features % candidate == 0:
            return candidate
    return None


def quantize_linear_int8_convrot(
    weight: Tensor,
    orig_dtype_str: str,
    max_group_size: int = DEFAULT_CONVROT_GROUP_SIZE,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    """Quantizes a 2D linear weight [out_features, in_features] to ComfyUI INT8 ConvRot format.

    Applies block-wise Regular Hadamard rotation along in_features (using the largest power-of-4
    block size up to 256 dividing in_features), then per-output-row symmetric INT8 quantization
    with [out_features, 1] float32 scales.
    """
    out_features, in_features = weight.shape
    w_fp32 = weight.detach().to(device="cpu", dtype=torch.float32)

    group_size = select_convrot_group_size(in_features, max_group_size)
    use_convrot = group_size is not None
    if use_convrot and group_size is not None:
        hadamard = get_regular_hadamard(group_size, device="cpu", dtype=torch.float32)
        w_fp32 = torch.matmul(
            w_fp32.reshape(out_features, in_features // group_size, group_size),
            hadamard.T,
        ).reshape(out_features, in_features)

    row_max = w_fp32.abs().amax(dim=1, keepdim=True)
    weight_scale = (row_max / 127.0).clamp(min=1e-12).to(torch.float32).contiguous()
    weight_int8 = (w_fp32 / weight_scale).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()

    layer_config: dict[str, Any] = {
        "format": "int8_tensorwise",
        "orig_dtype": orig_dtype_str,
        "convrot": use_convrot,
        "per_row": True,
    }
    if use_convrot and group_size is not None:
        layer_config["convrot_groupsize"] = group_size

    comfy_quant = torch.tensor(list(json.dumps(layer_config).encode("utf-8")), dtype=torch.uint8)
    return weight_int8, weight_scale, comfy_quant, layer_config


def decode_comfy_quant(tensor: Tensor) -> dict[str, Any]:
    """Decodes a uint8 JSON .comfy_quant tensor into a dictionary."""
    raw_bytes = bytes(tensor.detach().to("cpu", torch.uint8).flatten().tolist())
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid .comfy_quant metadata tensor: expected a JSON object.")
    return data


class ConvRotInt8Linear(nn.Module):
    """Drop-in replacement for nn.Linear storing INT8 weights with optional ConvRot activation rotation.

    Keeps weights compressed in INT8 in VRAM and applies online block-wise Regular Hadamard
    activation rotation before linear projection. Uses full activation precision (W8A16/W8A32)
    to preserve high-dynamic-range audio fidelity across CUDA, MPS, and CPU.
    """

    def __init__(
        self,
        weight: Tensor,
        weight_scale: Tensor,
        bias: Tensor | None = None,
        *,
        convrot: bool = False,
        convrot_groupsize: int | None = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.convrot = bool(convrot and convrot_groupsize)
        self.convrot_groupsize = int(convrot_groupsize) if self.convrot and convrot_groupsize else None
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.contiguous(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        if self.convrot and self.convrot_groupsize is not None:
            g = self.convrot_groupsize
            hadamard = get_regular_hadamard(g, device=x.device, dtype=x.dtype)
            orig_shape = x.shape
            x = torch.matmul(
                x.reshape(*orig_shape[:-1], orig_shape[-1] // g, g),
                hadamard,
            ).reshape(orig_shape)

        if x.dtype == torch.float16:
            dequant_weight = (self.weight.to(torch.float32) * self.weight_scale).to(torch.float16)
        else:
            dequant_weight = self.weight.to(x.dtype) * self.weight_scale.to(x.dtype)

        bias = self.bias.to(x.dtype) if self.bias is not None and self.bias.dtype != x.dtype else self.bias
        return F.linear(x, dequant_weight, bias)


def set_module_by_name(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    """Replaces a nested submodule (including ModuleList / Sequential numeric entries) by dotted path."""
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)
