"""Unit tests for ComfyUI-Bao-stem-fission node registration, validation, and utilities.

Runs both with PyTorch installed (full integration tests) and in lightweight
Python environments without PyTorch (AST/syntax verification).
"""

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchaudio") is not None


class StaticSyntaxAndStructureTest(unittest.TestCase):
    """Verifies all Python modules compile cleanly and export expected ComfyUI symbols."""

    def test_all_python_files_parse_cleanly(self) -> None:
        py_files = sorted(PACKAGE_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 9)
        for path in py_files:
            with self.subTest(file=str(path.relative_to(PACKAGE_ROOT))):
                source = path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(path))

    def test_relative_imports_only_inside_bundled_stem_fission(self) -> None:
        pkg_dir = PACKAGE_ROOT / "stem_fission"
        for path in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    self.assertFalse(
                        node.module.startswith("stem_fission"),
                        f"{path.name} uses absolute import 'from {node.module}' instead of relative import",
                    )

    def test_comfyui_entrypoint_exports_mappings(self) -> None:
        tree = ast.parse((PACKAGE_ROOT / "__init__.py").read_text(encoding="utf-8"))
        imported_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "nodes":
                imported_names.update(alias.name for alias in node.names)
        self.assertIn("NODE_CLASS_MAPPINGS", imported_names)
        self.assertIn("NODE_DISPLAY_NAME_MAPPINGS", imported_names)


@unittest.skipUnless(HAS_TORCH, "torch and torchaudio are required for runtime node tests")
class ComfyUINodesRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib

        # Load the hyphenated package directory as a proper Python package.
        spec = importlib.util.spec_from_file_location(
            "comfyui_bao_stem_fission",
            PACKAGE_ROOT / "__init__.py",
            submodule_search_locations=[str(PACKAGE_ROOT)],
        )
        assert spec and spec.loader
        cls.pkg = importlib.util.module_from_spec(spec)
        sys.modules["comfyui_bao_stem_fission"] = cls.pkg
        spec.loader.exec_module(cls.pkg)
        cls.nodes = importlib.import_module("comfyui_bao_stem_fission.nodes")

    def test_node_mappings_and_schemas(self) -> None:
        mappings = self.pkg.NODE_CLASS_MAPPINGS
        display = self.pkg.NODE_DISPLAY_NAME_MAPPINGS
        self.assertEqual(set(mappings.keys()), set(display.keys()))
        self.assertEqual(len(mappings), 7)
        self.assertNotIn("BaoStemFissionSelectPtModel", mappings)
        self.assertIn("BaoStemFissionConvertToSafetensors", mappings)

        for key, node_cls in mappings.items():
            with self.subTest(node=key):
                input_types = node_cls.INPUT_TYPES()
                self.assertIn("required", input_types)
                self.assertTrue(hasattr(node_cls, "RETURN_TYPES"))
                self.assertTrue(hasattr(node_cls, "RETURN_NAMES"))
                self.assertEqual(len(node_cls.RETURN_TYPES), len(node_cls.RETURN_NAMES))
                self.assertTrue(hasattr(node_cls, node_cls.FUNCTION))

    def test_parse_stems_and_quality(self) -> None:
        self.assertEqual(
            self.nodes.parse_stems_string("v1-Large", "all"),
            ("vocals", "drums", "bass", "other"),
        )
        self.assertEqual(
            self.nodes.parse_stems_string("v1-Large", "vocals, bass"),
            ("vocals", "bass"),
        )
        self.assertEqual(
            self.nodes.parse_stems_string("dereverb-v1-Large", "all"),
            ("vocals", "reverb"),
        )
        with self.assertRaises(ValueError):
            self.nodes.parse_stems_string("v1-Small", "vocals, guitar")

        self.assertEqual(self.nodes.resolve_quality("v1-Small", "auto"), (1, 2))
        self.assertEqual(self.nodes.resolve_quality("v1-Large", "auto"), (3, 4))
        self.assertEqual(self.nodes.resolve_quality("v1-Large", "medium", custom_passes=2, custom_overlap=3), (2, 3))

    def test_save_wav32_and_remix(self) -> None:
        import torch

        sr = 44100
        a = {"waveform": torch.full((1, 2, 1000), 0.5), "sample_rate": sr}
        b = {"waveform": torch.full((1, 2, 1000), 1.0), "sample_rate": sr}

        remix = self.nodes.BaoStemFissionRemix()
        (mixed,) = remix.mix(
            vocals_gain=2.0,
            drums_gain=0.5,
            bass_gain=1.0,
            other_gain=1.0,
            reverb_gain=1.0,
            prevent_clipping=False,
            vocals=a,
            drums=b,
        )
        self.assertEqual(mixed["sample_rate"], sr)
        torch.testing.assert_close(mixed["waveform"], torch.full((1, 2, 1000), 1.5))

        with tempfile.TemporaryDirectory() as tmp:
            saver = self.nodes.BaoStemFissionSaveWav32()
            out = saver.save(mixed, filename_prefix="test_track", output_dir=tmp, stem_name="mix")
            saved_path = Path(out["result"][0])
            self.assertTrue(saved_path.is_file())
            from comfyui_bao_stem_fission.stem_fission.audio import load_audio

            loaded, loaded_sr = load_audio(saved_path)
            self.assertEqual(loaded_sr, sr)
            torch.testing.assert_close(loaded, mixed["waveform"][0], rtol=0, atol=0)

    def test_batch_files_rejects_overwrite(self) -> None:
        import torch
        from comfyui_bao_stem_fission.stem_fission.audio import save_wav

        batch_node = self.nodes.BaoStemFissionBatchFiles()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song_dir = root / "vocals"
            song_dir.mkdir()
            song_path = song_dir / "vocals.wav"
            save_wav(song_path, torch.zeros(2, 100), 44100)
            with patch.object(self.nodes, "_load_handle") as mock_load:
                with self.assertRaisesRegex(ValueError, "would be overwritten"):
                    batch_node.separate_files(
                        input_paths=str(song_path),
                        model="v1-Large",
                        stems="vocals",
                        quality="medium",
                        output_dir=str(root),
                        device="cpu",
                        dtype="float32",
                        keep_model_loaded=False,
                    )
                mock_load.assert_not_called()

    def test_extra_model_paths_resolution(self) -> None:
        import types

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfy_dir = root / "ComfyUI"
            comfy_models = comfy_dir / "models"
            ext_models = root / "models"
            comfy_models.mkdir(parents=True)
            (ext_models / "checkpoints").mkdir(parents=True)

            fake_paths = {"checkpoints": [str(ext_models / "checkpoints"), str(comfy_models / "checkpoints")]}
            fake_fp = types.SimpleNamespace(
                base_path=str(comfy_dir),
                models_dir=str(comfy_models),
                get_folder_paths=lambda key: fake_paths.get(key, []),
                add_model_folder_path=lambda key, path, is_default=False: fake_paths.setdefault(key, []).insert(0, path)
                if is_default
                else fake_paths.setdefault(key, []).append(path),
            )
            with patch.object(self.nodes, "folder_paths", fake_fp):
                self.assertEqual(self.nodes.resolve_weights_dir(""), ext_models / "stem_fission")

    def test_convert_pt_to_safetensors(self) -> None:
        import json
        import torch

        if importlib.util.find_spec("safetensors") is None:
            self.skipTest("safetensors package not installed")
        from safetensors.torch import load_file

        with tempfile.TemporaryDirectory() as tmp:
            stem_dir = Path(tmp) / "stem_fission"
            stem_dir.mkdir()
            pt_path = stem_dir / "stem-fission-test.pt"
            shared = torch.randn(32, 64, dtype=torch.float32)
            bias = torch.randn(32, dtype=torch.float32)
            torch.save({"proj.weight": shared, "proj_copy.weight": shared, "proj.bias": bias}, pt_path)

            converter = self.nodes.BaoStemFissionConvertToSafetensors()
            input_types = converter.INPUT_TYPES()
            self.assertIn("model_file", input_types["required"])
            self.assertIn("weights_dir", input_types["optional"])
            self.assertNotIn("pt_model", input_types["required"])

            changed_key = converter.IS_CHANGED(
                model_file="stem-fission-test.pt",
                dtype="bfloat16",
                save_int8_convrot=False,
                overwrite=False,
                delete_original_pt=False,
                weights_dir=str(stem_dir),
            )
            self.assertGreater(changed_key[-1], 0.0)

            result = converter.convert(
                model_file="stem-fission-test.pt",
                dtype="bfloat16",
                save_int8_convrot=False,
                overwrite=False,
                delete_original_pt=False,
                weights_dir=str(stem_dir),
            )
            out_path = Path(result["result"][0])
            self.assertEqual(out_path, pt_path.with_suffix(".safetensors").resolve())
            self.assertTrue(out_path.is_file())
            self.assertTrue(pt_path.is_file())

            loaded = load_file(str(out_path))
            self.assertEqual(loaded["proj.weight"].dtype, torch.bfloat16)
            torch.testing.assert_close(loaded["proj.weight"], shared.to(torch.bfloat16))

            # Test INT8 ConvRot conversion (-int8_convrot suffix + weight_scale + comfy_quant)
            res_q = converter.convert(
                model_file="stem-fission-test.pt",
                dtype="bfloat16",
                save_int8_convrot=True,
                overwrite=False,
                delete_original_pt=False,
                weights_dir=str(stem_dir),
            )
            out_q_path = Path(res_q["result"][0])
            self.assertEqual(out_q_path, (stem_dir / "stem-fission-test-int8_convrot.safetensors").resolve())
            self.assertTrue(out_q_path.is_file())

            loaded_q = load_file(str(out_q_path))
            self.assertEqual(loaded_q["proj.weight"].dtype, torch.int8)
            self.assertEqual(tuple(loaded_q["proj.weight_scale"].shape), (32, 1))
            self.assertEqual(loaded_q["proj.weight_scale"].dtype, torch.float32)
            self.assertEqual(loaded_q["proj.bias"].dtype, torch.bfloat16)
            meta = json.loads(bytes(loaded_q["proj.comfy_quant"].tolist()).decode("utf-8"))
            self.assertEqual(meta["format"], "int8_tensorwise")
            self.assertTrue(meta["convrot"])
            self.assertEqual(meta["convrot_groupsize"], 64)

            with self.assertRaises(FileNotFoundError):
                converter.convert(
                    model_file=self.nodes._NO_PT_MODELS_PLACEHOLDER,
                    dtype="keep_original",
                    save_int8_convrot=False,
                    overwrite=False,
                    delete_original_pt=False,
                    weights_dir=str(stem_dir),
                )

    def test_resolve_checkpoint_path_and_convrot_runtime(self) -> None:
        import torch
        from torch import nn

        from comfyui_bao_stem_fission.stem_fission.models import load_pretrained, resolve_checkpoint_path
        from comfyui_bao_stem_fission.stem_fission.quant import ConvRotInt8Linear, quantize_linear_int8_convrot

        # 1. Verify checkpoint resolution order (auto: int8_convrot -> safetensors -> pt)
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            pt_name = "stem-fission-dummy-12345678.pt"
            st_path = wdir / "stem-fission-dummy-12345678.safetensors"
            int8_path = wdir / "stem-fission-dummy-12345678-int8_convrot.safetensors"

            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "auto"), (None, "pt"))
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "pt"), (None, "pt"))
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_path(pt_name, wdir, "safetensors")
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_path(pt_name, wdir, "int8_convrot")

            st_path.write_bytes(b"")
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "auto"), (st_path, "safetensors"))
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "safetensors"), (st_path, "safetensors"))
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "pt"), (None, "pt"))

            int8_path.write_bytes(b"")
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "auto"), (int8_path, "safetensors"))
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "int8_convrot"), (int8_path, "safetensors"))
            self.assertEqual(resolve_checkpoint_path(pt_name, wdir, "safetensors"), (st_path, "safetensors"))

        # 2. Verify ConvRotInt8Linear numerical accuracy vs full-precision nn.Linear
        torch.manual_seed(42)
        linear = nn.Linear(256, 64, bias=True)
        w_int8, w_scale, _, cfg = quantize_linear_int8_convrot(linear.weight.data, "torch.float32")
        q_linear = ConvRotInt8Linear(
            w_int8,
            w_scale,
            linear.bias.data.clone(),
            convrot=bool(cfg["convrot"]),
            convrot_groupsize=cfg.get("convrot_groupsize"),
        )
        x = torch.randn(2, 5, 256)
        ref = linear(x)
        approx = q_linear(x)
        rel_err = (ref - approx).norm() / ref.norm().clamp(min=1e-6)
        self.assertLess(rel_err.item(), 0.02)

        # 3. Verify load_pretrained with both regular .safetensors and -int8_convrot.safetensors
        if importlib.util.find_spec("safetensors") is None:
            return
        from safetensors.torch import save_file

        class TinyNet(nn.Module):
            def __init__(self, _cfg: object) -> None:
                super().__init__()
                self.proj = nn.Linear(64, 32, bias=True)
                self.seq = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 16, bias=False))

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                return self.seq(self.proj(inp))

        ref_net = TinyNet(None).eval()
        inp = torch.randn(2, 64)
        ref_out = ref_net(inp)

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            pt_name = "tiny-model-00000000.pt"
            save_file(ref_net.state_dict(), str(wdir / "tiny-model-00000000.safetensors"))

            loaded_st = load_pretrained(
                TinyNet, None, pt_name, device=torch.device("cpu"), dtype=torch.float32, weights_dir=wdir, weights_format="safetensors"
            )
            torch.testing.assert_close(loaded_st(inp), ref_out)

            q_state: dict[str, torch.Tensor] = {}
            for k, v in ref_net.state_dict().items():
                if k.endswith(".weight") and v.ndim == 2:
                    prefix = k[: -len(".weight")]
                    wi, ws, cq, _ = quantize_linear_int8_convrot(v, "torch.float32")
                    q_state[k] = wi
                    q_state[f"{prefix}.weight_scale"] = ws
                    q_state[f"{prefix}.comfy_quant"] = cq
                else:
                    q_state[k] = v.clone()
            save_file(q_state, str(wdir / "tiny-model-00000000-int8_convrot.safetensors"))

            loaded_q = load_pretrained(
                TinyNet, None, pt_name, device=torch.device("cpu"), dtype=torch.float32, weights_dir=wdir, weights_format="auto"
            )
            self.assertIsInstance(loaded_q.proj, ConvRotInt8Linear)
            self.assertIsInstance(loaded_q.seq[1], ConvRotInt8Linear)
            q_out = loaded_q(inp)
            rel = (q_out - ref_out).norm() / ref_out.norm().clamp(min=1e-6)
            self.assertLess(rel.item(), 0.03)

    def test_model_selector_listing_and_no_pt_redownload(self) -> None:
        from comfyui_bao_stem_fission.stem_fission.models import MODELS, resolve_checkpoint_path

        with tempfile.TemporaryDirectory() as tmp:
            stem_dir = Path(tmp) / "stem_fission"
            stem_dir.mkdir()

            # Fresh install: only the 3 default (.pt) models appear.
            choices, default = self.nodes._discover_model_choices(self.nodes.ALL_MODEL_NAMES, str(stem_dir))
            self.assertEqual(choices, ["v1-Large (.pt)", "v1-Small (.pt)", "dereverb-v1-Large (.pt)"])
            self.assertEqual(default, "v1-Large (.pt)")

            # Create local safetensors & int8_convrot files for v1-Small, with NO .pt files on disk.
            spec = MODELS["v1-Small"]
            enc_stem = Path(spec.encoder_weights).stem
            sep_stem = Path(next(iter(spec.separator_weights.values()))).stem
            (stem_dir / f"{enc_stem}.safetensors").write_bytes(b"")
            (stem_dir / f"{sep_stem}.safetensors").write_bytes(b"")
            (stem_dir / f"{enc_stem}-int8_convrot.safetensors").write_bytes(b"")
            (stem_dir / f"{sep_stem}-int8_convrot.safetensors").write_bytes(b"")

            choices_after, _ = self.nodes._discover_model_choices(self.nodes.ALL_MODEL_NAMES, str(stem_dir))
            self.assertEqual(
                choices_after,
                [
                    "v1-Large (.pt)",
                    "v1-Small (.pt)",
                    "dereverb-v1-Large (.pt)",
                    "v1-Small (.safetensors)",
                    "v1-Small (-int8_convrot.safetensors)",
                ],
            )

            # Selecting safetensors or int8_convrot resolves strictly to local safetensors (never .pt download).
            base, fmt = self.nodes.parse_model_selection("v1-Small (.safetensors)", "auto")
            self.assertEqual((base, fmt), ("v1-Small", "safetensors"))
            for weights_file in (spec.encoder_weights, *spec.separator_weights.values()):
                path, kind = resolve_checkpoint_path(weights_file, stem_dir, fmt)
                self.assertEqual(kind, "safetensors")
                self.assertIsNotNone(path)

            base_q, fmt_q = self.nodes.parse_model_selection("v1-Small (-int8_convrot.safetensors)", "auto")
            self.assertEqual((base_q, fmt_q), ("v1-Small", "int8_convrot"))
            for weights_file in (spec.encoder_weights, *spec.separator_weights.values()):
                path, kind = resolve_checkpoint_path(weights_file, stem_dir, fmt_q)
                self.assertEqual(kind, "safetensors")
                self.assertIsNotNone(path)

            # Only selecting (.pt) triggers the .pt path.
            self.assertEqual(self.nodes.parse_model_selection("v1-Small (.pt)", "auto"), ("v1-Small", "pt"))


if __name__ == "__main__":
    unittest.main()
