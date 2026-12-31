# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The released models and their weights."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar
from urllib.error import HTTPError

import torch
from torch import Tensor, nn

from .encoder import EncoderConfig
from .quant import ConvRotInt8Linear, decode_comfy_quant, set_module_by_name
from .separator import SeparatorConfig

logger = logging.getLogger("ComfyUI-Bao-stem-fission")

WEIGHTS_URL = "https://huggingface.co/facebook/stem-fission/resolve/main"
WEIGHTS_FORMATS = ("auto", "pt", "safetensors", "int8_convrot")

Module = TypeVar("Module", bound=nn.Module)


@dataclass(frozen=True)
class Model:
    """A released model.

    Attributes:
        stems: Names of the stems, in the order they are returned.
        encoder: Configuration of the audio encoder.
        encoder_weights: Checkpoint of the audio encoder.
        separator: Configuration shared by the model's separators.
        separator_weights: Checkpoint of each separator, keyed by its output stems in order.
        residual: Stem computed as the input minus every separated stem, if any.
        extend_edges: Whether songs are extended by reflection beyond both ends.
        default_quality: Quality setting used unless another one is chosen.
    """

    stems: tuple[str, ...]
    encoder: EncoderConfig
    encoder_weights: str
    separator: SeparatorConfig
    separator_weights: dict[tuple[str, ...], str]
    residual: str | None = None
    extend_edges: bool = True
    default_quality: str = "highest"


MODELS = {
    "v1-Large": Model(
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1280, depth=32),
        encoder_weights="stem-fission-v1-Large-encoder-8045edcd.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            refinement_passes=3,
        ),
        separator_weights={
            ("vocals",): "stem-fission-v1-Large-vocals-9b7b98a7.pt",
            ("drums",): "stem-fission-v1-Large-drums-d6cba0a7.pt",
            ("bass",): "stem-fission-v1-Large-bass-ebeedc44.pt",
        },
        residual="other",
    ),
    "v1-Small": Model(
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1024, depth=24),
        encoder_weights="stem-fission-v1-Small-encoder-da2aaa09.pt",
        separator=SeparatorConfig(
            stems=4,
            dim=384,
            heads=6,
            bands=128,
            spectral_dim=128,
            spectral_heads=4,
            feature_layers=25,
            strides=(1, 2, 4, 8, 8, 4, 2, 1),
            conv_kernel=9,
            value_gain=True,
        ),
        separator_weights={
            ("drums", "bass", "other", "vocals"): "stem-fission-v1-Small-separator-967e9642.pt",
        },
        default_quality="medium",
    ),
    "dereverb-v1-Large": Model(
        stems=("vocals", "reverb"),
        encoder=EncoderConfig(dim=1280, depth=32, loudest_channel=True),
        encoder_weights="stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            value_gain=True,
            band_bias=True,
        ),
        separator_weights={("vocals",): "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"},
        residual="reverb",
        extend_edges=False,
    ),
}


def resolve_checkpoint_path(
    weights: str,
    weights_dir: str | Path | None = None,
    weights_format: str = "auto",
) -> tuple[Path | None, str]:
    """Resolves a local safetensors path (or None to load/download .pt via torch.hub).

    In ``auto`` mode, prefers local ``-int8_convrot.safetensors`` -> ``.safetensors`` -> ``.pt``.
    """
    fmt = (weights_format or "auto").strip().lower()
    if fmt not in WEIGHTS_FORMATS:
        raise ValueError(f"Unsupported weights_format '{weights_format}'. Choose from: {', '.join(WEIGHTS_FORMATS)}")

    if fmt == "pt":
        return None, "pt"

    search_dir = Path(weights_dir) if weights_dir is not None else Path(torch.hub.get_dir()) / "checkpoints"
    stem = Path(weights).stem
    int8_path = search_dir / f"{stem}-int8_convrot.safetensors"
    st_path = search_dir / f"{stem}.safetensors"

    if fmt == "int8_convrot":
        if int8_path.is_file():
            return int8_path, "safetensors"
        raise FileNotFoundError(
            f"INT8 ConvRot checkpoint not found: {int8_path}. "
            f"Convert {weights} using 'Stem Fission Convert .pt to Safetensors' with save_int8_convrot enabled, "
            "or set weights_format to 'auto'."
        )

    if fmt == "safetensors":
        if st_path.is_file():
            return st_path, "safetensors"
        raise FileNotFoundError(
            f"Safetensors checkpoint not found: {st_path}. "
            f"Convert {weights} using 'Stem Fission Convert .pt to Safetensors', or set weights_format to 'auto'."
        )

    # auto: prefer local int8_convrot -> local safetensors -> pt (local or download)
    if int8_path.is_file():
        return int8_path, "safetensors"
    if st_path.is_file():
        return st_path, "safetensors"
    return None, "pt"


def _extract_quantized_layers(
    state: dict[str, Tensor],
) -> dict[str, tuple[Tensor, Tensor, Tensor | None, dict[str, Any]]]:
    """Extracts ConvRot/INT8 quantized linear layers and strips their metadata keys from state."""
    quant_prefixes: set[str] = set()
    for key in list(state.keys()):
        if key.endswith(".comfy_quant"):
            quant_prefixes.add(key[: -len(".comfy_quant")])
        elif key.endswith(".weight_scale"):
            prefix = key[: -len(".weight_scale")]
            weight = state.get(f"{prefix}.weight")
            if isinstance(weight, Tensor) and weight.dtype == torch.int8:
                quant_prefixes.add(prefix)

    quantized: dict[str, tuple[Tensor, Tensor, Tensor | None, dict[str, Any]]] = {}
    for prefix in sorted(quant_prefixes):
        comfy_quant_tensor = state.pop(f"{prefix}.comfy_quant", None)
        if comfy_quant_tensor is not None:
            layer_cfg = decode_comfy_quant(comfy_quant_tensor)
        else:
            layer_cfg = {"format": "int8_tensorwise", "convrot": False, "per_row": True}
        w_int8 = state.pop(f"{prefix}.weight")
        w_scale = state.pop(f"{prefix}.weight_scale")
        bias = state.pop(f"{prefix}.bias", None)
        quantized[prefix] = (w_int8, w_scale, bias, layer_cfg)
    return quantized


def load_pretrained(
    module: type[Module],
    config: EncoderConfig | SeparatorConfig,
    weights: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    weights_dir: str | Path | None = None,
    weights_format: str = "auto",
) -> Module:
    """Builds ``module(config)`` with released weights (supports .pt, .safetensors, and -int8_convrot.safetensors)."""
    local_path, resolved_kind = resolve_checkpoint_path(weights, weights_dir=weights_dir, weights_format=weights_format)

    if resolved_kind == "safetensors" and local_path is not None:
        try:
            from safetensors.torch import load_file  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The 'safetensors' package is required to load .safetensors weights. Install it with: pip install safetensors"
            ) from exc
        logger.info("Loading Stem Fission weights from safetensors: %s", local_path)
        state = dict(load_file(str(local_path), device="cpu"))
    else:
        model_dir: str | None = None
        if weights_dir is not None:
            resolved = Path(weights_dir)
            resolved.mkdir(parents=True, exist_ok=True)
            model_dir = str(resolved)
        logger.info("Loading Stem Fission weights from .pt: %s (dir=%s)", weights, model_dir or "torch_hub")
        try:
            state = torch.hub.load_state_dict_from_url(
                f"{WEIGHTS_URL}/{weights}",
                model_dir=model_dir,
                map_location="cpu",
                check_hash=True,
                weights_only=True,
            )
        except HTTPError as error:
            if error.code in (401, 403):
                error.add_note(
                    f"Access denied for {weights}. Automatic downloads are anonymous. "
                    "If you have access, download the weights with the hf CLI and point "
                    "weights_dir to the directory containing them."
                )
            raise

    quantized = _extract_quantized_layers(state) if resolved_kind == "safetensors" else {}

    with torch.device("meta"):
        model = module(config)

    if quantized:
        expected_quant_keys: set[str] = set()
        for prefix, (w_int8, w_scale, bias, layer_cfg) in quantized.items():
            q_linear = ConvRotInt8Linear(
                w_int8.to(device=device, dtype=torch.int8),
                w_scale.to(device=device, dtype=torch.float32),
                bias.to(device=device, dtype=dtype) if bias is not None else None,
                convrot=bool(layer_cfg.get("convrot", False)),
                convrot_groupsize=layer_cfg.get("convrot_groupsize"),
            )
            set_module_by_name(model, prefix, q_linear)
            expected_quant_keys.add(f"{prefix}.weight")
            expected_quant_keys.add(f"{prefix}.weight_scale")
            if bias is not None:
                expected_quant_keys.add(f"{prefix}.bias")

        incompatible = model.load_state_dict(
            {name: tensor.to(device, dtype) for name, tensor in state.items()},
            strict=False,
            assign=True,
        )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys while loading quantized checkpoint {local_path}: {incompatible.unexpected_keys}"
            )
        real_missing = [k for k in incompatible.missing_keys if k not in expected_quant_keys]
        if real_missing:
            raise RuntimeError(
                f"Missing keys while loading quantized checkpoint {local_path}: {real_missing}"
            )
        for name, param in model.named_parameters():
            if param.device.type == "meta":
                raise RuntimeError(f"Parameter '{name}' was left uninitialized on meta device.")
        for name, buf in model.named_buffers():
            if buf.device.type == "meta":
                raise RuntimeError(f"Buffer '{name}' was left uninitialized on meta device.")
    else:
        model.load_state_dict({name: tensor.to(device, dtype) for name, tensor in state.items()}, assign=True)

    return model.eval().requires_grad_(False)
