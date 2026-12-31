# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modifications for ComfyUI custom node integration by ComfyUI-Bao-stem-fission contributors.
#
# Licensed under the MIT license (see LICENSE).

"""ComfyUI custom nodes for Meta Stem Fission."""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor

from .stem_fission.audio import load_audio, save_wav
from .stem_fission.encoder import AudioEncoder
from .stem_fission.models import MODELS, WEIGHTS_FORMATS, Model, load_pretrained
from .stem_fission.pipeline import QUALITY, StemSeparator
from .stem_fission.quant import DEFAULT_CONVROT_GROUP_SIZE, quantize_linear_int8_convrot
from .stem_fission.separator import CHANNELS, Separator

logger = logging.getLogger("ComfyUI-Bao-stem-fission")

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:
    folder_paths = None  # type: ignore[assignment]

try:
    import comfy.model_management as comfy_mm  # type: ignore[import-not-found]
except ImportError:
    comfy_mm = None  # type: ignore[assignment]

try:
    from comfy.utils import ProgressBar as ComfyProgressBar  # type: ignore[import-not-found]
except ImportError:
    ComfyProgressBar = None  # type: ignore[assignment]


CATEGORY = "audio/Stem Fission"
FOUR_STEM_MODELS = ["v1-Large", "v1-Small"]
ALL_MODEL_NAMES = list(MODELS.keys())
QUALITY_CHOICES = ["auto", *QUALITY.keys()]
DEVICE_CHOICES = ["auto", "cuda", "cpu", "mps"]
DTYPE_CHOICES = ["auto", "bfloat16", "float16", "float32"]
WEIGHTS_FORMAT_CHOICES = list(WEIGHTS_FORMATS)
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".aiff", ".aif"}
_STANDARD_MODEL_KEYS = (
    "checkpoints",
    "diffusion_models",
    "unet",
    "loras",
    "vae",
    "clip",
    "text_encoders",
    "controlnet",
    "embeddings",
    "upscale_models",
    "audio_encoders",
)


def _add_comfy_folder_path(folder_name: str, full_path: Path, *, is_default: bool = False) -> None:
    """Safely registers a folder with ComfyUI's folder_paths across ComfyUI versions."""
    if folder_paths is None:
        return
    try:
        folder_paths.add_model_folder_path(folder_name, str(full_path), is_default=is_default)
    except TypeError:
        try:
            folder_paths.add_model_folder_path(folder_name, str(full_path))
        except Exception:
            pass
    except Exception:
        pass


def _collect_extra_model_yaml_paths() -> list[Path]:
    """Finds ComfyUI extra_model_paths.yaml files from CLI arguments and ComfyUI's base path."""
    candidates: list[Path] = []

    # Check --extra-model-paths-config CLI flags if present.
    argv = sys.argv[1:]
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--extra-model-paths-config":
            idx += 1
            while idx < len(argv) and not argv[idx].startswith("-"):
                candidates.append(Path(argv[idx]).expanduser())
                idx += 1
            continue
        if arg.startswith("--extra-model-paths-config="):
            candidates.append(Path(arg.split("=", 1)[1]).expanduser())
        idx += 1

    # Check default ComfyUI/extra_model_paths.yaml.
    if folder_paths is not None:
        base_path = getattr(folder_paths, "base_path", None)
        if base_path:
            candidates.append(Path(base_path) / "extra_model_paths.yaml")
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            candidates.append(Path(models_dir).parent / "extra_model_paths.yaml")

    unique_existing: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            unique_existing.append(resolved)
    return unique_existing


def _parse_yaml_paths(value: Any, base_path: str | None, *, yaml_dir: Path | None = None) -> list[Path]:
    """Parses a ComfyUI extra_model_paths.yaml entry (string, multiline string, or list) into Paths."""
    raw_entries: list[str] = []
    if isinstance(value, str):
        raw_entries = [line.strip() for line in value.splitlines() if line.strip()]
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str):
                raw_entries.extend(line.strip() for line in item.splitlines() if line.strip())

    resolved_base: str | None = None
    if isinstance(base_path, str) and base_path.strip():
        expanded_base = os.path.expanduser(base_path.strip())
        if not os.path.isabs(expanded_base) and yaml_dir is not None:
            resolved_base = str((yaml_dir / expanded_base).resolve())
        else:
            resolved_base = expanded_base

    results: list[Path] = []
    for entry in raw_entries:
        expanded = os.path.expanduser(entry)
        if resolved_base:
            joined = os.path.join(resolved_base, expanded)
        elif not os.path.isabs(expanded) and yaml_dir is not None:
            joined = str((yaml_dir / expanded).resolve())
        else:
            joined = expanded
        results.append(Path(joined))
    return results


def _resolve_from_extra_model_paths_yaml(yaml_paths: Iterable[Path]) -> Path | None:
    """Resolves the Stem Fission weights folder from ComfyUI extra_model_paths.yaml files.

    Priority:
    1. Explicit ``stem_fission`` key in any section (prioritizing ``is_default: true``).
    2. Inferred ``<external_models_root>/stem_fission`` from standard model folders
       (e.g. ``checkpoints``, ``diffusion_models``, ``loras``, ``vae``) or ``base_path``.
    """
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return None

    sections: list[tuple[bool, Path, dict[str, Any]]] = []
    for yaml_path in yaml_paths:
        try:
            loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not parse %s: %s", yaml_path, exc)
            continue
        if not isinstance(loaded, dict):
            continue
        for section in loaded.values():
            if isinstance(section, dict) and section:
                is_default = bool(section.get("is_default", False))
                sections.append((is_default, yaml_path.parent, section))

    if not sections:
        return None

    # Stable sort: sections marked is_default: true first.
    sections.sort(key=lambda item: not item[0])

    # Pass 1: explicit `stem_fission` entry.
    for _, yaml_dir, section in sections:
        if "stem_fission" in section:
            paths = _parse_yaml_paths(section["stem_fission"], section.get("base_path"), yaml_dir=yaml_dir)
            if paths:
                return paths[0]

    # Pass 2: infer `<external_models_root>/stem_fission` from standard model paths or base_path.
    fallback_candidate: Path | None = None
    for _, yaml_dir, section in sections:
        base_path = section.get("base_path")
        inferred_root: Path | None = None
        for key in _STANDARD_MODEL_KEYS:
            if key in section:
                paths = _parse_yaml_paths(section[key], base_path, yaml_dir=yaml_dir)
                if paths:
                    inferred_root = paths[0].parent
                    break
        if inferred_root is None and isinstance(base_path, str) and base_path.strip():
            bp_raw = os.path.expanduser(base_path.strip())
            bp = (yaml_dir / bp_raw).resolve() if not os.path.isabs(bp_raw) else Path(bp_raw)
            inferred_root = bp / "models" if (bp / "models").is_dir() else bp

        if inferred_root is not None:
            candidate = inferred_root / "stem_fission"
            if inferred_root.exists():
                return candidate
            if fallback_candidate is None:
                fallback_candidate = candidate

    return fallback_candidate


def _resolve_from_folder_paths_external() -> Path | None:
    """Finds an external models directory already loaded into ComfyUI's folder_paths."""
    if folder_paths is None:
        return None

    models_dir = getattr(folder_paths, "models_dir", None)
    builtin_models = Path(models_dir).expanduser().resolve() if models_dir else None

    # 1. Explicit stem_fission folder registered in folder_paths outside ComfyUI/models.
    try:
        stem_paths = folder_paths.get_folder_paths("stem_fission")
    except Exception:
        stem_paths = []
    for raw_path in stem_paths:
        path = Path(raw_path).expanduser()
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if builtin_models is None or not resolved.is_relative_to(builtin_models):
            return path

    # 2. Any standard model folder registered outside ComfyUI/models (from extra_model_paths.yaml).
    if builtin_models is not None:
        for key in _STANDARD_MODEL_KEYS:
            try:
                registered = folder_paths.get_folder_paths(key)
            except Exception:
                continue
            for raw_path in registered:
                path = Path(raw_path).expanduser()
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if resolved != builtin_models and not resolved.is_relative_to(builtin_models):
                    return path.parent / "stem_fission"

    return None


def _resolve_default_weights_dir() -> Path | None:
    """Resolves the default weights directory, respecting ComfyUI's extra_model_paths.yaml."""
    if folder_paths is None:
        return None

    # Respect extra_model_paths.yaml first so models are never placed inside ComfyUI/models when an
    # external models folder is configured.
    yaml_target = _resolve_from_extra_model_paths_yaml(_collect_extra_model_yaml_paths())
    if yaml_target is not None:
        _add_comfy_folder_path("stem_fission", yaml_target, is_default=True)
        return yaml_target

    external_target = _resolve_from_folder_paths_external()
    if external_target is not None:
        _add_comfy_folder_path("stem_fission", external_target, is_default=True)
        return external_target

    models_dir = getattr(folder_paths, "models_dir", None)
    if not models_dir:
        return None
    builtin_target = Path(models_dir) / "stem_fission"
    _add_comfy_folder_path("stem_fission", builtin_target)
    return builtin_target


# Register default folder on import so ComfyUI's folder_paths knows about stem_fission immediately.
_resolve_default_weights_dir()


def resolve_weights_dir(weights_dir: str | None) -> Path | None:
    """Resolves weights_dir option.

    - Empty string: respects ComfyUI/extra_model_paths.yaml (external models/stem_fission),
      falling back to ComfyUI/models/stem_fission or PyTorch hub cache outside ComfyUI.
    - "torch_hub": PyTorch default cache (~/.cache/torch/hub/checkpoints).
    - Any other string: explicit directory path.
    """
    cleaned = (weights_dir or "").strip()
    if not cleaned:
        return _resolve_default_weights_dir()
    if cleaned.lower() == "torch_hub":
        return None
    return Path(cleaned).expanduser()


_MODEL_FORMAT_LABELS: dict[str, str] = {
    "pt": ".pt",
    "safetensors": ".safetensors",
    "int8_convrot": "-int8_convrot.safetensors",
}
_LABEL_TO_FORMAT: dict[str, str] = {label: fmt for fmt, label in _MODEL_FORMAT_LABELS.items()}


def _iter_stem_fission_dirs(custom_weights_dir: str = "") -> list[Path]:
    """Returns deduplicated candidate directories where Stem Fission model files live."""
    candidates: list[Path] = []
    cleaned = (custom_weights_dir or "").strip()
    if cleaned:
        resolved = resolve_weights_dir(cleaned)
        if resolved is not None:
            candidates.append(resolved)
    else:
        default_dir = _resolve_default_weights_dir()
        if default_dir is not None:
            candidates.append(default_dir)
        if folder_paths is not None:
            try:
                for raw in folder_paths.get_folder_paths("stem_fission"):
                    candidates.append(Path(raw).expanduser())
            except Exception:
                pass

    unique: list[Path] = []
    seen: set[Path] = set()
    for directory in candidates:
        try:
            key = directory.resolve()
        except OSError:
            key = directory
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


def format_model_choice(model_name: str, fmt: str = "pt") -> str:
    """Formats a model selector entry such as 'v1-Large (.pt)' or 'v1-Large (-int8_convrot.safetensors)'."""
    return f"{model_name} ({_MODEL_FORMAT_LABELS[fmt]})"


def _model_weight_stems(model_name: str) -> tuple[str, ...]:
    spec = MODELS[model_name]
    stems = [Path(spec.encoder_weights).stem]
    stems.extend(Path(w).stem for w in spec.separator_weights.values())
    return tuple(stems)


def _model_has_local_format(model_name: str, fmt: str, dirs: list[Path]) -> bool:
    stems = _model_weight_stems(model_name)
    suffix = _MODEL_FORMAT_LABELS[fmt]
    for directory in dirs:
        if not directory.is_dir():
            continue
        for stem in stems:
            if (directory / f"{stem}{suffix}").is_file():
                return True
    return False


def _discover_model_choices(
    allowed_models: Iterable[str],
    custom_weights_dir: str = "",
) -> tuple[list[str], str]:
    """Builds the model selector dropdown: default (.pt) models + local (.safetensors / -int8_convrot.safetensors)."""
    model_names = list(allowed_models)
    dirs = _iter_stem_fission_dirs(custom_weights_dir)

    choices: list[str] = [format_model_choice(name, "pt") for name in model_names]
    for name in model_names:
        if _model_has_local_format(name, "safetensors", dirs):
            choices.append(format_model_choice(name, "safetensors"))
        if _model_has_local_format(name, "int8_convrot", dirs):
            choices.append(format_model_choice(name, "int8_convrot"))

    first = model_names[0]
    default_choice = format_model_choice(first, "pt")
    if not _model_has_local_format(first, "pt", dirs):
        if format_model_choice(first, "int8_convrot") in choices:
            default_choice = format_model_choice(first, "int8_convrot")
        elif format_model_choice(first, "safetensors") in choices:
            default_choice = format_model_choice(first, "safetensors")

    return choices, default_choice


def parse_model_selection(model_choice: str, weights_format: str = "auto") -> tuple[str, str]:
    """Parses a model selector value like 'v1-Large (.safetensors)' into (base_model, weights_format)."""
    raw = (model_choice or "").strip()
    fmt_override = (weights_format or "auto").strip().lower()

    base_name = raw
    embedded_fmt: str | None = None
    match = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", raw)
    if match:
        candidate_name = match.group(1).strip()
        candidate_label = match.group(2).strip().lower()
        if candidate_name in MODELS and candidate_label in _LABEL_TO_FORMAT:
            base_name = candidate_name
            embedded_fmt = _LABEL_TO_FORMAT[candidate_label]

    if base_name not in MODELS:
        raise ValueError(f"Unknown Stem Fission model '{model_choice}'. Available: {', '.join(MODELS.keys())}")

    if fmt_override != "auto":
        effective_format = fmt_override
    elif embedded_fmt is not None:
        effective_format = embedded_fmt
    else:
        effective_format = "auto"

    return base_name, effective_format


def _resolve_weights_dir_for_format(weights_dir: str, model_name: str, weights_format: str) -> Path | None:
    """Resolves weights_dir, checking secondary stem_fission dirs if local safetensors live there."""
    cleaned = (weights_dir or "").strip()
    if cleaned:
        return resolve_weights_dir(cleaned)
    primary = _resolve_default_weights_dir()
    if weights_format in ("safetensors", "int8_convrot"):
        if primary is not None and _model_has_local_format(model_name, weights_format, [primary]):
            return primary
        for directory in _iter_stem_fission_dirs():
            if _model_has_local_format(model_name, weights_format, [directory]):
                return directory
    return primary


def _validate_model_choice(model: str | None, allowed_models: Iterable[str]) -> bool | str:
    """Validates model selector values (including legacy bare names and safetensors labels)."""
    if model is None:
        return True
    try:
        base_name, _ = parse_model_selection(model)
    except ValueError as exc:
        return str(exc)
    allowed = set(allowed_models)
    if base_name not in allowed:
        return f"Model '{model}' is not supported by this node. Choose one of: {', '.join(sorted(allowed))}."
    return True


def resolve_device(device_choice: str) -> torch.device:
    """Resolves ComfyUI/PyTorch execution device."""
    choice = (device_choice or "auto").strip().lower()
    if choice == "auto":
        if comfy_mm is not None:
            return comfy_mm.get_torch_device()
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested for Stem Fission, but no CUDA device is available. Falling back to CPU.")
        return torch.device("cpu")
    if choice == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        logger.warning("MPS requested for Stem Fission, but MPS is not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(choice)


def resolve_dtype(dtype_choice: str, device: torch.device) -> torch.dtype:
    """Resolves computation dtype (defaults to bfloat16 on CUDA, float32 otherwise)."""
    choice = (dtype_choice or "auto").strip().lower()
    if choice == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if choice not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_choice}'. Choose from: {', '.join(DTYPE_CHOICES)}")
    return mapping[choice]


def resolve_quality(
    model_name: str,
    quality_choice: str,
    custom_passes: int = 0,
    custom_overlap: int = 0,
) -> tuple[int, int]:
    """Resolves (passes, overlap) from model default, quality preset, and optional overrides."""
    spec = MODELS[model_name]
    quality_key = spec.default_quality if quality_choice == "auto" else quality_choice
    if quality_key not in QUALITY:
        raise ValueError(f"Unsupported quality '{quality_choice}'. Choose from: {', '.join(QUALITY_CHOICES)}")
    passes, overlap = QUALITY[quality_key]
    if custom_passes > 0:
        passes = int(custom_passes)
    if custom_overlap > 0:
        overlap = int(custom_overlap)
    return passes, overlap


def parse_stems_string(model_name: str, stems_text: str) -> tuple[str, ...]:
    """Parses a comma/space-separated stems string (or 'all') for a given model."""
    spec = MODELS[model_name]
    cleaned = (stems_text or "").strip()
    if not cleaned or cleaned.lower() == "all":
        return spec.stems
    parts = [token.strip().lower() for token in re.split(r"[\s,;]+", cleaned) if token.strip()]
    # Preserve order while deduplicating.
    deduped = tuple(dict.fromkeys(parts))
    if not deduped:
        raise ValueError("stems must name at least one stem")
    if unknown := set(deduped) - set(spec.stems):
        raise ValueError(f"{model_name} separates {', '.join(spec.stems)}, not {', '.join(sorted(unknown))}")
    return deduped


def _required_separator_keys(spec: Model, stems: Iterable[str]) -> frozenset[tuple[str, ...]]:
    stem_set = set(stems)
    return frozenset(
        names
        for names in spec.separator_weights
        if spec.residual in stem_set or not set(names).isdisjoint(stem_set)
    )


def _soft_empty_cache() -> None:
    gc.collect()
    if comfy_mm is not None:
        comfy_mm.soft_empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _throw_if_interrupted() -> None:
    if comfy_mm is not None:
        comfy_mm.throw_exception_if_processing_interrupted()


@dataclass
class StemFissionModelHandle:
    """Loaded Stem Fission networks and default inference parameters."""

    model_name: str
    spec: Model
    encoder: AudioEncoder
    separators: dict[tuple[str, ...], Separator]
    stems: tuple[str, ...]
    passes: int
    overlap: int
    device: torch.device
    dtype: torch.dtype
    weights_dir: Path | None
    weights_format: str = "auto"

    def build_separator(
        self,
        *,
        stems: tuple[str, ...] | None = None,
        passes: int | None = None,
        overlap: int | None = None,
    ) -> StemSeparator:
        requested = self.stems if stems is None else stems
        required_keys = _required_separator_keys(self.spec, requested)
        missing = required_keys - set(self.separators.keys())
        if missing:
            missing_names = sorted(stem for group in missing for stem in group)
            raise ValueError(
                f"The connected loaded_model ('{self.model_name}') was loaded without weights for "
                f"{', '.join(missing_names)}. Include them (or 'all') in the Stem Fission Model Loader."
            )
        active_separators = {
            names: module for names, module in self.separators.items() if names in required_keys
        }
        return StemSeparator(
            self.encoder,
            active_separators,
            requested,
            residual=self.spec.residual,
            extend_edges=self.spec.extend_edges,
            passes=self.passes if passes is None else passes,
            overlap=self.overlap if overlap is None else overlap,
        )


_CACHED_HANDLE: StemFissionModelHandle | None = None


def clear_model_cache() -> None:
    """Releases any cached Stem Fission weights from memory/VRAM."""
    global _CACHED_HANDLE
    _CACHED_HANDLE = None
    _soft_empty_cache()


def _load_handle(
    model_name: str,
    stems: tuple[str, ...],
    passes: int,
    overlap: int,
    device: torch.device,
    dtype: torch.dtype,
    weights_dir: Path | None,
    *,
    weights_format: str = "auto",
    use_cache: bool,
) -> StemFissionModelHandle:
    global _CACHED_HANDLE
    spec = MODELS[model_name]
    required_keys = _required_separator_keys(spec, stems)
    normalized_format = (weights_format or "auto").strip().lower()

    if use_cache and _CACHED_HANDLE is not None:
        cached = _CACHED_HANDLE
        same_target = (
            cached.model_name == model_name
            and cached.device == device
            and cached.dtype == dtype
            and cached.weights_dir == weights_dir
            and cached.weights_format == normalized_format
        )
        if same_target and required_keys.issubset(cached.separators.keys()):
            return StemFissionModelHandle(
                model_name=model_name,
                spec=spec,
                encoder=cached.encoder,
                separators=cached.separators,
                stems=stems,
                passes=passes,
                overlap=overlap,
                device=device,
                dtype=dtype,
                weights_dir=weights_dir,
                weights_format=normalized_format,
            )
        # Evict stale cached model before loading a new one to prevent VRAM OOM.
        clear_model_cache()

    logger.info(
        "Loading Stem Fission model '%s' (stems=%s, device=%s, dtype=%s, weights_format=%s, weights_dir=%s)",
        model_name,
        ",".join(stems),
        device,
        dtype,
        normalized_format,
        weights_dir if weights_dir is not None else "torch_hub",
    )
    load = partial(
        load_pretrained,
        device=device,
        dtype=dtype,
        weights_dir=weights_dir,
        weights_format=normalized_format,
    )
    encoder = load(AudioEncoder, spec.encoder, spec.encoder_weights)
    separators = {
        names: load(Separator, spec.separator, weights)
        for names, weights in spec.separator_weights.items()
        if names in required_keys
    }
    handle = StemFissionModelHandle(
        model_name=model_name,
        spec=spec,
        encoder=encoder,
        separators=separators,
        stems=stems,
        passes=passes,
        overlap=overlap,
        device=device,
        dtype=dtype,
        weights_dir=weights_dir,
        weights_format=normalized_format,
    )
    if use_cache:
        _CACHED_HANDLE = handle
    return handle


def _extract_audio(audio: dict[str, Any]) -> tuple[Tensor, int]:
    """Extracts normalized [batch, channels, samples] float32 CPU waveform and sample rate."""
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("Invalid ComfyUI AUDIO object: expected dict with 'waveform' and 'sample_rate'.")
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if not isinstance(waveform, Tensor):
        waveform = torch.as_tensor(waveform)

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim != 3:
        raise ValueError(f"Expected audio waveform with 1-3 dimensions, got shape {list(waveform.shape)}")

    if waveform.shape[-1] == 0:
        raise ValueError("Input audio waveform is empty (0 samples).")

    waveform = waveform.detach().to("cpu", torch.float32)
    channels = waveform.shape[1]
    if channels > CHANNELS:
        logger.warning(
            "Input audio has %d channels; Stem Fission expects mono or stereo. Downmixing to stereo.",
            channels,
        )
        left = waveform[:, 0::2, :].mean(dim=1, keepdim=True)
        right = waveform[:, 1::2, :].mean(dim=1, keepdim=True)
        waveform = torch.cat((left, right), dim=1)
    elif channels < 1:
        raise ValueError(f"Expected at least 1 audio channel, got {channels}")

    return waveform, sample_rate


def _separate_comfy_audio(
    separator: StemSeparator,
    audio: dict[str, Any],
    all_output_stems: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Separates a ComfyUI AUDIO dict (supporting batches) and returns a dict of ComfyUI AUDIO outputs."""
    waveform, sample_rate = _extract_audio(audio)
    batch_size, _, num_samples = waveform.shape

    per_stem_batches: dict[str, list[Tensor]] = {stem: [] for stem in separator.stems}
    pbar: Any = None
    completed_before = 0

    for batch_idx in range(batch_size):
        _throw_if_interrupted()
        item_waveform = waveform[batch_idx]  # [channels, samples]

        def _on_progress(current_chunk: int, total_chunks: int) -> None:
            nonlocal pbar
            if ComfyProgressBar is None:
                return
            if pbar is None:
                pbar = ComfyProgressBar(total_chunks * batch_size)
            pbar.update_absolute(completed_before + current_chunk, total_chunks * batch_size)

        separated = separator.separate(
            item_waveform,
            sample_rate,
            progress_callback=_on_progress,
            interrupt_check=_throw_if_interrupted,
        )
        if pbar is not None:
            completed_before = pbar.current
        for stem in separator.stems:
            per_stem_batches[stem].append(separated[stem])

    results: dict[str, dict[str, Any]] = {}
    for stem in all_output_stems:
        if stem in per_stem_batches:
            stacked = torch.stack(per_stem_batches[stem], dim=0)  # [B, 2, S]
        else:
            stacked = torch.zeros((batch_size, CHANNELS, num_samples), dtype=torch.float32)
        results[stem] = {"waveform": stacked, "sample_rate": sample_rate}
    return results


def _file_id(path: Path) -> tuple[int, int]:
    """Identifies a file across hard links and symbolic links (matches stem_fission.cli)."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


class BaoStemFissionModelLoader:
    """Loads and caches a Meta Stem Fission model for reuse across multiple separation nodes."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        model_choices, default_model = _discover_model_choices(ALL_MODEL_NAMES)
        return {
            "required": {
                "model": (
                    model_choices,
                    {
                        "default": default_model,
                        "tooltip": "Shows the 3 default (.pt) models plus any local (.safetensors / -int8_convrot.safetensors) models in stem_fission. Refresh ComfyUI (R) after converting.",
                    },
                ),
                "quality": (QUALITY_CHOICES, {"default": "auto"}),
                "stems": (
                    "STRING",
                    {
                        "default": "all",
                        "multiline": False,
                        "tooltip": "Comma-separated stems to load (e.g. 'vocals', 'vocals,other') or 'all'.",
                    },
                ),
                "device": (DEVICE_CHOICES, {"default": "auto"}),
                "dtype": (DTYPE_CHOICES, {"default": "auto"}),
            },
            "optional": {
                "weights_format": (
                    WEIGHTS_FORMAT_CHOICES,
                    {
                        "default": "auto",
                        "tooltip": "auto: uses the format selected in 'model' (for legacy bare model names, prefers local -int8_convrot.safetensors -> .safetensors -> .pt). Select another value to override.",
                    },
                ),
                "weights_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave empty for extra_model_paths.yaml (<models>/stem_fission) or ComfyUI/models/stem_fission, 'torch_hub' for PyTorch cache, or enter a custom path.",
                    },
                ),
                "custom_passes": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 10,
                        "step": 1,
                        "tooltip": "0 = use quality preset. >0 overrides refinement passes (v1-Large only).",
                    },
                ),
                "custom_overlap": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 16,
                        "step": 1,
                        "tooltip": "0 = use quality preset. >0 overrides chunks covering each sample.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STEM_FISSION_MODEL",)
    RETURN_NAMES = ("stem_fission_model",)
    FUNCTION = "load_model"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, model: str | None = None) -> bool | str:
        return _validate_model_choice(model, ALL_MODEL_NAMES)

    def load_model(
        self,
        model: str,
        quality: str,
        stems: str,
        device: str,
        dtype: str,
        weights_format: str = "auto",
        weights_dir: str = "",
        custom_passes: int = 0,
        custom_overlap: int = 0,
    ) -> tuple[StemFissionModelHandle]:
        model_name, effective_format = parse_model_selection(model, weights_format)
        resolved_stems = parse_stems_string(model_name, stems)
        resolved_device = resolve_device(device)
        resolved_dtype = resolve_dtype(dtype, resolved_device)
        resolved_weights = _resolve_weights_dir_for_format(weights_dir, model_name, effective_format)
        passes, overlap = resolve_quality(model_name, quality, custom_passes, custom_overlap)

        handle = _load_handle(
            model_name,
            resolved_stems,
            passes,
            overlap,
            resolved_device,
            resolved_dtype,
            resolved_weights,
            weights_format=effective_format,
            use_cache=True,
        )
        return (handle,)


class BaoStemFissionSeparate:
    """Separates music audio into vocals, drums, bass, and other stems using Meta Stem Fission."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        model_choices, default_model = _discover_model_choices(FOUR_STEM_MODELS)
        return {
            "required": {
                "audio": ("AUDIO",),
                "model": (
                    model_choices,
                    {
                        "default": default_model,
                        "tooltip": "Shows the default (.pt) 4-stem models plus any local (.safetensors / -int8_convrot.safetensors) models in stem_fission. Refresh ComfyUI (R) after converting.",
                    },
                ),
                "quality": (QUALITY_CHOICES, {"default": "auto"}),
                "extract_vocals": ("BOOLEAN", {"default": True}),
                "extract_drums": ("BOOLEAN", {"default": True}),
                "extract_bass": ("BOOLEAN", {"default": True}),
                "extract_other": ("BOOLEAN", {"default": True}),
                "device": (DEVICE_CHOICES, {"default": "auto"}),
                "dtype": (DTYPE_CHOICES, {"default": "auto"}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "weights_format": (
                    WEIGHTS_FORMAT_CHOICES,
                    {
                        "default": "auto",
                        "tooltip": "auto: uses the format selected in 'model' (for legacy bare model names, prefers local -int8_convrot.safetensors -> .safetensors -> .pt). Select another value to override.",
                    },
                ),
                "weights_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave empty for extra_model_paths.yaml (<models>/stem_fission) or ComfyUI/models/stem_fission, 'torch_hub' for PyTorch cache, or enter a custom path.",
                    },
                ),
                "custom_passes": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 10,
                        "step": 1,
                        "tooltip": "0 = use quality preset. >0 overrides refinement passes (v1-Large only).",
                    },
                ),
                "custom_overlap": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 16,
                        "step": 1,
                        "tooltip": "0 = use quality preset. >0 overrides chunks covering each sample.",
                    },
                ),
                "loaded_model": ("STEM_FISSION_MODEL",),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "drums", "bass", "other")
    FUNCTION = "separate"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, model: str | None = None) -> bool | str:
        return _validate_model_choice(model, FOUR_STEM_MODELS)

    def separate(
        self,
        audio: dict[str, Any],
        model: str,
        quality: str,
        extract_vocals: bool,
        extract_drums: bool,
        extract_bass: bool,
        extract_other: bool,
        device: str,
        dtype: str,
        keep_model_loaded: bool,
        weights_format: str = "auto",
        weights_dir: str = "",
        custom_passes: int = 0,
        custom_overlap: int = 0,
        loaded_model: StemFissionModelHandle | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        selected = tuple(
            stem
            for stem, enabled in (
                ("vocals", extract_vocals),
                ("drums", extract_drums),
                ("bass", extract_bass),
                ("other", extract_other),
            )
            if enabled
        )
        if not selected:
            raise ValueError("Select at least one stem to extract (vocals, drums, bass, or other).")

        all_stems = ("vocals", "drums", "bass", "other")
        if loaded_model is not None:
            if loaded_model.model_name not in FOUR_STEM_MODELS:
                raise ValueError(
                    f"Connected loaded_model is '{loaded_model.model_name}', which is not a 4-stem music model. "
                    "Use 'Stem Fission Dereverb (Vocals)' for dereverb-v1-Large."
                )
            passes_override = custom_passes if custom_passes > 0 else (
                QUALITY[quality][0] if quality != "auto" else None
            )
            overlap_override = custom_overlap if custom_overlap > 0 else (
                QUALITY[quality][1] if quality != "auto" else None
            )
            separator = loaded_model.build_separator(
                stems=selected,
                passes=passes_override,
                overlap=overlap_override,
            )
            outputs = _separate_comfy_audio(separator, audio, all_stems)
        else:
            model_name, effective_format = parse_model_selection(model, weights_format)
            if model_name not in FOUR_STEM_MODELS:
                raise ValueError(
                    f"Selected model '{model}' is not a 4-stem music model. "
                    "Use 'Stem Fission Dereverb (Vocals)' for dereverb-v1-Large."
                )
            resolved_device = resolve_device(device)
            resolved_dtype = resolve_dtype(dtype, resolved_device)
            resolved_weights = _resolve_weights_dir_for_format(weights_dir, model_name, effective_format)
            passes, overlap = resolve_quality(model_name, quality, custom_passes, custom_overlap)

            handle = _load_handle(
                model_name,
                selected,
                passes,
                overlap,
                resolved_device,
                resolved_dtype,
                resolved_weights,
                weights_format=effective_format,
                use_cache=keep_model_loaded,
            )
            try:
                separator = handle.build_separator(stems=selected, passes=passes, overlap=overlap)
                outputs = _separate_comfy_audio(separator, audio, all_stems)
            finally:
                if not keep_model_loaded:
                    del handle
                    _soft_empty_cache()

        return (outputs["vocals"], outputs["drums"], outputs["bass"], outputs["other"])


class BaoStemFissionDereverb:
    """Separates isolated vocals into dry vocals and reverb using Meta Stem Fission dereverb-v1-Large."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        model_choices, default_model = _discover_model_choices(["dereverb-v1-Large"])
        return {
            "required": {
                "audio": ("AUDIO",),
                "model": (
                    model_choices,
                    {
                        "default": default_model,
                        "tooltip": "Shows dereverb-v1-Large (.pt) plus any local (.safetensors / -int8_convrot.safetensors) version in stem_fission. Refresh ComfyUI (R) after converting.",
                    },
                ),
                "quality": (QUALITY_CHOICES, {"default": "auto"}),
                "extract_vocals": ("BOOLEAN", {"default": True}),
                "extract_reverb": ("BOOLEAN", {"default": True}),
                "device": (DEVICE_CHOICES, {"default": "auto"}),
                "dtype": (DTYPE_CHOICES, {"default": "auto"}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "weights_format": (
                    WEIGHTS_FORMAT_CHOICES,
                    {
                        "default": "auto",
                        "tooltip": "auto: uses the format selected in 'model' (for legacy bare model names, prefers local -int8_convrot.safetensors -> .safetensors -> .pt). Select another value to override.",
                    },
                ),
                "weights_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave empty for extra_model_paths.yaml (<models>/stem_fission) or ComfyUI/models/stem_fission, 'torch_hub' for PyTorch cache, or enter a custom path.",
                    },
                ),
                "custom_overlap": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 16,
                        "step": 1,
                        "tooltip": "0 = use quality preset. >0 overrides chunks covering each sample.",
                    },
                ),
                "loaded_model": ("STEM_FISSION_MODEL",),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "reverb")
    FUNCTION = "dereverb"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, model: str | None = None) -> bool | str:
        return _validate_model_choice(model, ("dereverb-v1-Large",))

    def dereverb(
        self,
        audio: dict[str, Any],
        model: str = "dereverb-v1-Large (.pt)",
        quality: str = "auto",
        extract_vocals: bool = True,
        extract_reverb: bool = True,
        device: str = "auto",
        dtype: str = "auto",
        keep_model_loaded: bool = True,
        weights_format: str = "auto",
        weights_dir: str = "",
        custom_overlap: int = 0,
        loaded_model: StemFissionModelHandle | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        expected_model = "dereverb-v1-Large"
        selected = tuple(
            stem
            for stem, enabled in (("vocals", extract_vocals), ("reverb", extract_reverb))
            if enabled
        )
        if not selected:
            raise ValueError("Select at least one output stem (vocals or reverb).")

        all_stems = ("vocals", "reverb")
        if loaded_model is not None:
            if loaded_model.model_name != expected_model:
                raise ValueError(
                    f"Connected loaded_model is '{loaded_model.model_name}', expected '{expected_model}'."
                )
            overlap_override = custom_overlap if custom_overlap > 0 else (
                QUALITY[quality][1] if quality != "auto" else None
            )
            separator = loaded_model.build_separator(stems=selected, overlap=overlap_override)
            outputs = _separate_comfy_audio(separator, audio, all_stems)
        else:
            model_name, effective_format = parse_model_selection(model, weights_format)
            if model_name != expected_model:
                raise ValueError(
                    f"Selected model '{model}' is not '{expected_model}'."
                )
            resolved_device = resolve_device(device)
            resolved_dtype = resolve_dtype(dtype, resolved_device)
            resolved_weights = _resolve_weights_dir_for_format(weights_dir, model_name, effective_format)
            passes, overlap = resolve_quality(model_name, quality, custom_passes=0, custom_overlap=custom_overlap)

            handle = _load_handle(
                model_name,
                selected,
                passes,
                overlap,
                resolved_device,
                resolved_dtype,
                resolved_weights,
                weights_format=effective_format,
                use_cache=keep_model_loaded,
            )
            try:
                separator = handle.build_separator(stems=selected, passes=passes, overlap=overlap)
                outputs = _separate_comfy_audio(separator, audio, all_stems)
            finally:
                if not keep_model_loaded:
                    del handle
                    _soft_empty_cache()

        return (outputs["vocals"], outputs["reverb"])


class BaoStemFissionSaveWav32:
    """Saves ComfyUI AUDIO as 32-bit float WAV preserving samples beyond full scale (exact Stem Fission format)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "stem_fission/stem"}),
            },
            "optional": {
                "output_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave empty to use ComfyUI's default output directory.",
                    },
                ),
                "stem_name": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional stem suffix (e.g. vocals, drums, bass, other, reverb).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepaths",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(
        self,
        audio: dict[str, Any],
        filename_prefix: str,
        output_dir: str = "",
        stem_name: str = "",
    ) -> dict[str, Any]:
        waveform, sample_rate = _extract_audio(audio)
        batch_size = waveform.shape[0]
        clean_prefix = (filename_prefix or "stem_fission/stem").strip().strip("/\\")
        clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", (stem_name or "").strip())

        comfy_output_dir: Path | None = None
        if folder_paths is not None:
            comfy_output_dir = Path(folder_paths.get_output_directory()).resolve()

        custom_dir = (output_dir or "").strip()
        if custom_dir:
            base_dir = Path(custom_dir).expanduser().resolve()
        elif comfy_output_dir is not None:
            base_dir = comfy_output_dir
        else:
            base_dir = Path("output").resolve()

        prefix_path = Path(clean_prefix)
        subfolder_rel = prefix_path.parent if str(prefix_path.parent) != "." else Path("")
        base_name = prefix_path.name or "stem"
        if clean_stem:
            base_name = f"{base_name}_{clean_stem}"

        target_dir = (base_dir / subfolder_rel).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        # Find next unused counter to avoid overwriting previous ComfyUI outputs.
        counter = 1
        existing = [p.name for p in target_dir.glob(f"{base_name}_*.wav")]
        for name in existing:
            match = re.match(rf"^{re.escape(base_name)}_(\d+)(?:_\d+)?\.wav$", name)
            if match:
                counter = max(counter, int(match.group(1)) + 1)

        saved_paths: list[str] = []
        ui_audio: list[dict[str, str]] = []

        for idx in range(batch_size):
            suffix = f"_{counter:05d}" if batch_size == 1 else f"_{counter:05d}_{idx:02d}"
            filename = f"{base_name}{suffix}.wav"
            file_path = target_dir / filename
            save_wav(file_path, waveform[idx], sample_rate)
            saved_paths.append(str(file_path))

            if comfy_output_dir is not None:
                try:
                    rel_subfolder = file_path.parent.relative_to(comfy_output_dir)
                    ui_audio.append(
                        {
                            "filename": filename,
                            "subfolder": "" if str(rel_subfolder) == "." else rel_subfolder.as_posix(),
                            "type": "output",
                        }
                    )
                except ValueError:
                    # Saved outside ComfyUI output directory; skip /view preview entry.
                    pass

        return {
            "ui": {"audio": ui_audio},
            "result": ("\n".join(saved_paths),),
        }


class BaoStemFissionBatchFiles:
    """Separates one or more audio files (or a folder) directly to disk as 32-bit float WAVs, matching the CLI."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        model_choices, default_model = _discover_model_choices(ALL_MODEL_NAMES)
        return {
            "required": {
                "input_paths": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "One or more audio file paths (one per line) or a folder path containing audio files.",
                    },
                ),
                "model": (
                    model_choices,
                    {
                        "default": default_model,
                        "tooltip": "Shows the 3 default (.pt) models plus any local (.safetensors / -int8_convrot.safetensors) models in stem_fission. Refresh ComfyUI (R) after converting.",
                    },
                ),
                "stems": (
                    "STRING",
                    {
                        "default": "all",
                        "multiline": False,
                        "tooltip": "Comma-separated stems to write (e.g. 'vocals', 'vocals,other') or 'all'.",
                    },
                ),
                "quality": (QUALITY_CHOICES, {"default": "auto"}),
                "output_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Output directory (writes <output_dir>/<song>/<stem>.wav). Leave empty for ComfyUI/output/separated.",
                    },
                ),
                "device": (DEVICE_CHOICES, {"default": "auto"}),
                "dtype": (DTYPE_CHOICES, {"default": "auto"}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "weights_format": (
                    WEIGHTS_FORMAT_CHOICES,
                    {
                        "default": "auto",
                        "tooltip": "auto: uses the format selected in 'model' (for legacy bare model names, prefers local -int8_convrot.safetensors -> .safetensors -> .pt). Select another value to override.",
                    },
                ),
                "weights_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Leave empty for extra_model_paths.yaml (<models>/stem_fission) or ComfyUI/models/stem_fission, 'torch_hub' for PyTorch cache, or enter a custom path.",
                    },
                ),
                "custom_passes": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1}),
                "custom_overlap": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1}),
                "loaded_model": ("STEM_FISSION_MODEL",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("output_paths",)
    FUNCTION = "separate_files"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, model: str | None = None) -> bool | str:
        return _validate_model_choice(model, ALL_MODEL_NAMES)

    def _collect_songs(self, input_paths: str) -> list[Path]:
        raw_lines = [line.strip().strip('"').strip("'") for line in (input_paths or "").splitlines() if line.strip()]
        if not raw_lines:
            raise ValueError("input_paths must specify at least one audio file or directory.")

        songs: list[Path] = []
        for entry in raw_lines:
            path = Path(entry).expanduser()
            if path.is_dir():
                found = sorted(
                    child for child in path.iterdir() if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS
                )
                if not found:
                    raise ValueError(f"No supported audio files found in directory: {path}")
                songs.extend(found)
            elif path.is_file():
                songs.append(path)
            else:
                raise ValueError(f"{path} is not a valid file or directory.")

        if len({song.stem for song in songs}) < len(songs):
            raise ValueError("Songs must have distinct file names, ignoring extensions.")
        for song in songs:
            if song.stem in (".", ".."):
                raise ValueError(f"{song} needs a file name before the extension.")
        return songs

    def separate_files(
        self,
        input_paths: str,
        model: str,
        stems: str,
        quality: str,
        output_dir: str,
        device: str,
        dtype: str,
        keep_model_loaded: bool,
        weights_format: str = "auto",
        weights_dir: str = "",
        custom_passes: int = 0,
        custom_overlap: int = 0,
        loaded_model: StemFissionModelHandle | None = None,
    ) -> dict[str, Any]:
        songs = self._collect_songs(input_paths)

        if loaded_model is not None:
            effective_model = loaded_model.model_name
            effective_format = loaded_model.weights_format
        else:
            effective_model, effective_format = parse_model_selection(model, weights_format)
        resolved_stems = parse_stems_string(effective_model, stems)

        clean_out = (output_dir or "").strip()
        if clean_out:
            out_root = Path(clean_out).expanduser()
        elif folder_paths is not None:
            out_root = Path(folder_paths.get_output_directory()) / "separated"
        else:
            out_root = Path("separated")

        # Validate overwrite safety BEFORE loading any weights (mirrors stem_fission.cli).
        inputs_by_id = {_file_id(song): song for song in songs}
        for song in songs:
            for stem in resolved_stems:
                target = (out_root / song.stem / f"{stem}.wav").resolve()
                if target.exists() and (source := inputs_by_id.get(_file_id(target))) is not None:
                    raise ValueError(f"{source} would be overwritten by {target}")

        handle: StemFissionModelHandle | None = None
        if loaded_model is not None:
            passes_override = custom_passes if custom_passes > 0 else (
                QUALITY[quality][0] if quality != "auto" else None
            )
            overlap_override = custom_overlap if custom_overlap > 0 else (
                QUALITY[quality][1] if quality != "auto" else None
            )
            separator = loaded_model.build_separator(
                stems=resolved_stems,
                passes=passes_override,
                overlap=overlap_override,
            )
        else:
            resolved_device = resolve_device(device)
            resolved_dtype = resolve_dtype(dtype, resolved_device)
            resolved_weights = _resolve_weights_dir_for_format(weights_dir, effective_model, effective_format)
            passes, overlap = resolve_quality(effective_model, quality, custom_passes, custom_overlap)
            handle = _load_handle(
                effective_model,
                resolved_stems,
                passes,
                overlap,
                resolved_device,
                resolved_dtype,
                resolved_weights,
                weights_format=effective_format,
                use_cache=keep_model_loaded,
            )
            separator = handle.build_separator(stems=resolved_stems, passes=passes, overlap=overlap)

        written_paths: list[str] = []
        pbar = ComfyProgressBar(len(songs)) if ComfyProgressBar is not None else None
        try:
            for idx, song in enumerate(songs, start=1):
                _throw_if_interrupted()
                waveform, sample_rate = load_audio(song)
                if waveform.ndim == 2 and waveform.shape[0] > CHANNELS:
                    left = waveform[0::2, :].mean(dim=0, keepdim=True)
                    right = waveform[1::2, :].mean(dim=0, keepdim=True)
                    waveform = torch.cat((left, right), dim=0)
                directory = out_root / song.stem
                directory.mkdir(parents=True, exist_ok=True)
                separated = separator.separate(
                    waveform,
                    sample_rate,
                    interrupt_check=_throw_if_interrupted,
                )
                for stem, stem_wave in separated.items():
                    out_path = directory / f"{stem}.wav"
                    save_wav(out_path, stem_wave, sample_rate)
                    written_paths.append(str(out_path.resolve()))
                if pbar is not None:
                    pbar.update_absolute(idx, len(songs))
        finally:
            if loaded_model is None and not keep_model_loaded and handle is not None:
                del handle
                _soft_empty_cache()

        return {
            "ui": {"text": written_paths},
            "result": ("\n".join(written_paths),),
        }


class BaoStemFissionRemix:
    """Mixes and recombines any subset of separated stems with individual gain controls."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        gain_spec = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05})
        return {
            "required": {
                "vocals_gain": gain_spec,
                "drums_gain": gain_spec,
                "bass_gain": gain_spec,
                "other_gain": gain_spec,
                "reverb_gain": gain_spec,
                "prevent_clipping": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "vocals": ("AUDIO",),
                "drums": ("AUDIO",),
                "bass": ("AUDIO",),
                "other": ("AUDIO",),
                "reverb": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "mix"
    CATEGORY = CATEGORY

    def mix(
        self,
        vocals_gain: float,
        drums_gain: float,
        bass_gain: float,
        other_gain: float,
        reverb_gain: float,
        prevent_clipping: bool,
        vocals: dict[str, Any] | None = None,
        drums: dict[str, Any] | None = None,
        bass: dict[str, Any] | None = None,
        other: dict[str, Any] | None = None,
        reverb: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any]]:
        sources = [
            (audio, gain)
            for audio, gain in (
                (vocals, vocals_gain),
                (drums, drums_gain),
                (bass, bass_gain),
                (other, other_gain),
                (reverb, reverb_gain),
            )
            if audio is not None
        ]
        if not sources:
            raise ValueError("Connect at least one stem AUDIO input to mix.")

        extracted: list[tuple[Tensor, int, float]] = []
        target_sr = 0
        max_batch = 1
        max_channels = 1

        for audio, gain in sources:
            waveform, sr = _extract_audio(audio)
            if target_sr == 0:
                target_sr = sr
            extracted.append((waveform, sr, float(gain)))
            max_batch = max(max_batch, waveform.shape[0])
            max_channels = max(max_channels, waveform.shape[1])

        aligned: list[tuple[Tensor, float]] = []
        max_samples = 0
        for waveform, sr, gain in extracted:
            if sr != target_sr:
                waveform = torchaudio.functional.resample(waveform, sr, target_sr)
            if waveform.shape[1] == 1 and max_channels == 2:
                waveform = waveform.expand(-1, 2, -1)
            if waveform.shape[0] == 1 and max_batch > 1:
                waveform = waveform.expand(max_batch, -1, -1)
            elif waveform.shape[0] != max_batch:
                raise ValueError(
                    f"Batch size mismatch across stem inputs: expected {max_batch}, got {waveform.shape[0]}."
                )
            max_samples = max(max_samples, waveform.shape[-1])
            aligned.append((waveform, gain))

        mixed = torch.zeros((max_batch, max_channels, max_samples), dtype=torch.float32)
        for waveform, gain in aligned:
            if gain == 0.0:
                continue
            if waveform.shape[-1] < max_samples:
                waveform = F.pad(waveform, (0, max_samples - waveform.shape[-1]))
            mixed = mixed + waveform * gain

        if prevent_clipping:
            peak = mixed.abs().amax(dim=(1, 2), keepdim=True)
            scale = torch.where(peak > 0.9885, 0.9885 / peak.clamp(min=1e-8), torch.ones_like(peak))
            mixed = mixed * scale

        return ({"waveform": mixed, "sample_rate": target_sr},)


_NO_PT_MODELS_PLACEHOLDER = "(No .pt files found in stem_fission)"
SAFETENSORS_DTYPE_CHOICES = ["keep_original", "bfloat16", "float16", "float32"]


def _discover_pt_models(custom_weights_dir: str = "") -> dict[str, Path]:
    """Maps downloaded .pt filenames in the stem_fission folder(s) to their full paths."""
    found: dict[str, Path] = {}
    for directory in _iter_stem_fission_dirs(custom_weights_dir):
        if not directory.is_dir():
            continue
        for file_path in sorted(directory.glob("*.pt"), key=lambda p: p.name.lower()):
            if file_path.is_file() and file_path.name not in found:
                found[file_path.name] = file_path.resolve()
    return found


def _resolve_pt_model_path(model_file: str, weights_dir: str = "") -> Path:
    """Resolves a selected Stem Fission .pt filename or path from the stem_fission directory."""
    if not model_file or model_file == _NO_PT_MODELS_PLACEHOLDER:
        dirs = ", ".join(str(d) for d in _iter_stem_fission_dirs(weights_dir)) or "stem_fission"
        raise FileNotFoundError(
            f"No .pt files found in {dirs}. Download a Stem Fission model first and refresh ComfyUI."
        )

    discovered = _discover_pt_models(weights_dir)
    resolved = discovered.get(model_file)
    if resolved is None:
        direct = Path(model_file).expanduser()
        if direct.is_file():
            resolved = direct.resolve()
        else:
            for directory in _iter_stem_fission_dirs(weights_dir):
                candidate = directory / model_file
                if candidate.is_file():
                    resolved = candidate.resolve()
                    break

    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(f"Selected .pt model file not found: {model_file}")
    if resolved.suffix.lower() != ".pt":
        raise ValueError(f"Expected a .pt checkpoint file, got: {resolved.name}")

    return resolved


class BaoStemFissionConvertToSafetensors:
    """Selects a downloaded Stem Fission .pt checkpoint and converts it to .safetensors in the same stem_fission folder."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        pt_files = list(_discover_pt_models().keys()) or [_NO_PT_MODELS_PLACEHOLDER]
        return {
            "required": {
                "model_file": (
                    pt_files,
                    {
                        "tooltip": "Select one of the downloaded .pt files in your stem_fission models folder. Refresh ComfyUI (R) after downloading new files.",
                    },
                ),
                "dtype": (
                    SAFETENSORS_DTYPE_CHOICES,
                    {
                        "default": "keep_original",
                        "tooltip": "Keep original tensor dtype or convert floating-point tensors (e.g. bfloat16). When save_int8_convrot is enabled, applies to non-quantized tensors.",
                    },
                ),
                "save_int8_convrot": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Quantize linear weights to INT8 ConvRot (Hadamard-rotated per-row INT8 with comfy_quant metadata) and append '-int8_convrot' to the output filename.",
                    },
                ),
                "overwrite": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Overwrite an existing .safetensors file with the same name.",
                    },
                ),
                "delete_original_pt": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Delete the original .pt file after the .safetensors file is safely written.",
                    },
                ),
            },
            "optional": {
                "weights_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional override folder. Leave empty to use extra_model_paths.yaml (<models>/stem_fission) or ComfyUI/models/stem_fission.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("safetensors_path",)
    FUNCTION = "convert"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(
        cls,
        model_file: str,
        dtype: str = "keep_original",
        save_int8_convrot: bool = False,
        overwrite: bool = False,
        delete_original_pt: bool = False,
        weights_dir: str = "",
    ) -> tuple[str, str, bool, bool, bool, str, float]:
        discovered = _discover_pt_models(weights_dir)
        path = discovered.get(model_file)
        if path is None and model_file and model_file != _NO_PT_MODELS_PLACEHOLDER:
            candidate = Path(model_file).expanduser()
            if candidate.is_file():
                path = candidate
        mtime = path.stat().st_mtime if path is not None and path.is_file() else 0.0
        return (model_file, dtype, save_int8_convrot, overwrite, delete_original_pt, weights_dir, mtime)

    def convert(
        self,
        model_file: str,
        dtype: str,
        save_int8_convrot: bool,
        overwrite: bool,
        delete_original_pt: bool,
        weights_dir: str = "",
    ) -> dict[str, Any]:
        try:
            from safetensors.torch import save_file  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The 'safetensors' package is required to convert checkpoints. Install it with: pip install safetensors"
            ) from exc

        pt_path = _resolve_pt_model_path(model_file, weights_dir)

        if save_int8_convrot:
            out_path = pt_path.with_name(f"{pt_path.stem}-int8_convrot.safetensors")
        else:
            out_path = pt_path.with_suffix(".safetensors")

        if out_path.exists() and not overwrite:
            raise FileExistsError(
                f"Safetensors file already exists: {out_path}. Enable 'overwrite' to replace it."
            )

        target_dtype: torch.dtype | None = None
        if dtype != "keep_original":
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            if dtype not in dtype_map:
                raise ValueError(f"Unsupported dtype '{dtype}'. Choose from: {', '.join(SAFETENSORS_DTYPE_CHOICES)}")
            target_dtype = dtype_map[dtype]

        logger.info(
            "Converting Stem Fission checkpoint %s -> %s (dtype=%s, save_int8_convrot=%s)",
            pt_path,
            out_path,
            dtype,
            save_int8_convrot,
        )
        raw_state = torch.load(pt_path, map_location="cpu", weights_only=True)
        if isinstance(raw_state, dict) and "state_dict" in raw_state and isinstance(raw_state["state_dict"], dict):
            state_dict = raw_state["state_dict"]
        elif isinstance(raw_state, dict):
            state_dict = raw_state
        else:
            raise ValueError(f"Unexpected checkpoint format in {pt_path.name}: expected a state_dict mapping.")

        tensors: dict[str, Tensor] = {}
        seen_storage_ptrs: set[int] = set()
        quantized_layers: dict[str, dict[str, Any]] = {}
        items = [(str(k), v) for k, v in state_dict.items() if isinstance(v, Tensor)]
        pbar = ComfyProgressBar(len(items)) if ComfyProgressBar is not None and items else None

        def _store_unique(tensor_key: str, tensor_val: Tensor) -> None:
            t = tensor_val.contiguous()
            storage_ptr = t.untyped_storage().data_ptr()
            if storage_ptr in seen_storage_ptrs:
                t = t.clone()
                storage_ptr = t.untyped_storage().data_ptr()
            seen_storage_ptrs.add(storage_ptr)
            tensors[tensor_key] = t

        for idx, (key, value) in enumerate(items, start=1):
            _throw_if_interrupted()
            tensor = value.detach().to("cpu")

            should_quantize = (
                save_int8_convrot
                and key.endswith(".weight")
                and tensor.ndim == 2
                and tensor.is_floating_point()
                and tensor.shape[0] >= 16
                and tensor.shape[1] >= 16
            )

            if should_quantize:
                prefix = key[: -len(".weight")]
                orig_dtype_str = str(target_dtype if target_dtype is not None else tensor.dtype)
                w_int8, w_scale, comfy_quant, layer_cfg = quantize_linear_int8_convrot(
                    tensor,
                    orig_dtype_str=orig_dtype_str,
                )
                _store_unique(key, w_int8)
                _store_unique(f"{prefix}.weight_scale", w_scale)
                _store_unique(f"{prefix}.comfy_quant", comfy_quant)
                quantized_layers[prefix] = layer_cfg
            else:
                if target_dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype=target_dtype)
                _store_unique(key, tensor)

            if pbar is not None:
                pbar.update_absolute(idx, len(items))

        if not tensors:
            raise ValueError(f"No tensors found in checkpoint: {pt_path.name}")

        metadata = {
            "source_file": pt_path.name,
            "converted_by": "ComfyUI-Bao-stem-fission",
            "dtype": dtype,
        }
        if save_int8_convrot:
            metadata["quantization"] = "int8_convrot"
            metadata["convrot_groupsize"] = str(DEFAULT_CONVROT_GROUP_SIZE)
            metadata["_quantization_metadata"] = json.dumps(
                {"format_version": "1.0", "layers": quantized_layers}
            )

        tmp_path = out_path.with_name(f".{out_path.name}.tmp")
        try:
            save_file(tensors, str(tmp_path), metadata=metadata)
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        finally:
            del raw_state, state_dict, tensors
            gc.collect()

        if delete_original_pt and out_path.is_file():
            pt_path.unlink()
            logger.info("Deleted original .pt file after conversion: %s", pt_path)

        size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info(
            "Saved safetensors checkpoint: %s (%.1f MB, quantized_layers=%d)",
            out_path,
            size_mb,
            len(quantized_layers),
        )
        return {
            "ui": {"text": [str(out_path)]},
            "result": (str(out_path),),
        }


NODE_CLASS_MAPPINGS = {
    "BaoStemFissionSeparate": BaoStemFissionSeparate,
    "BaoStemFissionDereverb": BaoStemFissionDereverb,
    "BaoStemFissionModelLoader": BaoStemFissionModelLoader,
    "BaoStemFissionSaveWav32": BaoStemFissionSaveWav32,
    "BaoStemFissionBatchFiles": BaoStemFissionBatchFiles,
    "BaoStemFissionRemix": BaoStemFissionRemix,
    "BaoStemFissionConvertToSafetensors": BaoStemFissionConvertToSafetensors,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BaoStemFissionSeparate": "Stem Fission Separate (4-Stem)",
    "BaoStemFissionDereverb": "Stem Fission Dereverb (Vocals)",
    "BaoStemFissionModelLoader": "Stem Fission Model Loader",
    "BaoStemFissionSaveWav32": "Stem Fission Save WAV (32-bit Float)",
    "BaoStemFissionBatchFiles": "Stem Fission Separate Files (Batch)",
    "BaoStemFissionRemix": "Stem Fission Mix / Recombine Stems",
    "BaoStemFissionConvertToSafetensors": "Stem Fission Convert .pt to Safetensors",
}
