
<p align="left">
    ENGLISH ｜ <a href="README_LEEME.md">ESPAÑOL</a>
</p>


# ComfyUI-Bao-stem-fission v0.1

Porting to **ComfyUI** of the original **Meta Stem Fission**, 

https://github.com/facebookresearch/stem-fission

providing 100% of the original project's functionality: 

- 4-stem music source separation (`vocals`, `drums`, `bass`, `other`)
- mixing/recombination
- vocal dereverberation (`dereverb-v1-Large`)
- lossless 32-bit float WAV saving without clipping
- batch file processing from disk
- modular model loading
- .pt to .safetensors conversion (int8_convrot optional)

---

## Installation

1. Copy or clone the `ComfyUI-Bao-stem-fission` folder into `ComfyUI/custom_nodes/`:

   ```bash
   ComfyUI/custom_nodes/ComfyUI-Bao-stem-fission/
   ```
   
2. Install the dependencies in your ComfyUI Python environment (these are `torch` and `torchaudio`, which you likely already have installed, so I recommend trying it without performing this step):

   ```bash
   pip install -r ComfyUI/custom_nodes/ComfyUI-Bao-stem-fission/requirements.txt
   ```
   
   *(Optional)* To decode MP3/FLAC files via TorchCodec in the batch processing node:
   
   ```bash
   pip install torchcodec
   ```
   
   *(WAV files work natively with no extra dependencies, and `torchaudio` acts as an automatic fallback for other audio formats.)*
   
3. Restart ComfyUI. All nodes will appear under the **`audio/Stem Fission`** category. You can also double-click on the workflow screen, enter "Stem" into the search bar, and you will see all the nodes.

4. In the /workflow folder on the node, there is a file containing several workflows.

---

## Available Models

| Model | Input | Output Stems | Parameters | Disk Size | Est. VRAM (bf16) | Default Quality |
|---|---|---|---|---|---|---|
| `v1-Large` | Full song | `vocals`, `drums`, `bass`, `other` | 1034M | 4.1 GB | ~7 GB | `highest` |
| `v1-Small` | Full song | `vocals`, `drums`, `bass`, `other` | 444M | 1.8 GB | ~4 GB | `medium` |
| `dereverb-v1-Large` | Isolated vocals | `vocals` (dry), `reverb` | 909M | 3.6 GB | ~7 GB | `highest` |

> **Performance note (`v1-Large`):** `v1-Large` uses a separate network per stem (`vocals`, `drums`, `bass`; `other` is the residual). If you disable the stems you do not need (and leave `other` disabled), only the selected networks are loaded and run, reducing runtime and VRAM usage by up to 1/3.

---

## Included Nodes (`audio/Stem Fission`)

### 1. `Stem Fission Separate (4-Stem)`
Separates a ComfyUI `AUDIO` input into 4 stereo `AUDIO` outputs matching the input duration and sample rate:
- **Outputs:** `vocals`, `drums`, `bass`, `other`
- **Options:**
  - `model`: shows the default `.pt` models (`v1-Large (.pt)`, `v1-Small (.pt)`) and, once converted, automatically adds any local `(.safetensors)` and `(-int8_convrot.safetensors)` variants found in your `stem_fission` folder.
  - `quality`: `auto`, `medium`, `high`, `highest`
  - `extract_vocals`, `extract_drums`, `extract_bass`, `extract_other`: choose which stems to extract (disabled outputs return silence of the same length and are skipped on `v1-Large` if `extract_other` is disabled).
  - `device`: `auto`, `cuda`, `cpu`, `mps`
  - `dtype`: `auto` (`bfloat16` on CUDA, `float32` on CPU/MPS), `bfloat16`, `float16`, `float32`
  - `keep_model_loaded`: keeps the model cached between runs or releases VRAM after execution.
  - *(Optional)* `weights_format` (`auto` by default: respects the format selected in `model`), `weights_dir`, `custom_passes`, `custom_overlap`, `loaded_model`.

### 2. `Stem Fission Dereverb (Vocals)`
Uses the `dereverb-v1-Large` model to separate reverb from an isolated vocal track (you can connect the `vocals` output of the separation node directly). Lets you choose `dereverb-v1-Large (.pt)` or its local `(.safetensors)` / `(-int8_convrot.safetensors)` variants.
- **Outputs:** `vocals` (dry vocals), `reverb` (residual reverberation).

### 3. `Stem Fission Model Loader`
Loads a model (`v1-Large`, `v1-Small`, or `dereverb-v1-Large`, in `.pt` or local `.safetensors` / `-int8_convrot.safetensors` formats) and exposes it as `STEM_FISSION_MODEL` to reuse across multiple nodes without reloading weights from disk. Supports `stems` (e.g. `"all"` or `"vocals,other"`), `quality`, `device`, `dtype`, `weights_format`, `weights_dir`, `custom_passes`, and `custom_overlap`.

### 4. `Stem Fission Save WAV (32-bit Float)`
Saves any `AUDIO` output in **32-bit float WAV** format matching Stem Fission's native output, preserving samples above 0 dBFS without clipping and showing an audio preview in ComfyUI when saved inside ComfyUI's output directory.

### 5. `Stem Fission Separate Files (Batch)`
Direct equivalent of the `stem-fission` CLI: accepts one or more audio file paths (one per line) or an entire folder, validates against name collisions and overwriting source files, and writes `<output_dir>/<song>/<stem>.wav` as 32-bit float WAVs. Lists the three default `.pt` models plus any local `.safetensors` / `-int8_convrot.safetensors` variants in `model`.

### 6. `Stem Fission Mix / Recombine Stems`
Mixes and recombines any subset of stems (`vocals`, `drums`, `bass`, `other`, `reverb`) with independent gain controls (ideal for karaoke/instrumental mixes or dialing in vocal reverb) and optional clipping protection (`prevent_clipping`).

### 7. `Stem Fission Convert .pt to Safetensors`
Lists downloaded `.pt` files in your `stem_fission` folder (`model_file`, respecting `extra_model_paths.yaml` or an optional `weights_dir` override) and converts the selected checkpoint to `.safetensors` in the **same `stem_fission` folder**. Includes options for `dtype` (`keep_original`, `bfloat16`, `float16`, `float32`), `save_int8_convrot` (disabled by default; quantizes linear layers to INT8 ConvRot with Regular Hadamard rotation and `comfy_quant` metadata, saving the file with the `-int8_convrot.safetensors` suffix), `overwrite`, and optionally deleting the original `.pt` file (`delete_original_pt`).

---

## Quality Settings

| Quality | Passes (`v1-Large`) | Chunks per sample (`overlap`) | `v1-Large` Runtime | `v1-Small` Runtime |
|---|---|---|---|---|
| `medium` | 1 | 2 | 1× | 1× |
| `high` | 3 | 2 | 3× | 1× |
| `highest` | 3 | 4 | 6× | 2× |

The optional `custom_passes` and `custom_overlap` inputs (when `> 0`) override the `quality` preset.

---

## Model Weights

Original `.pt` weights are downloaded automatically from [Hugging Face (`facebook/stem-fission`)](https://huggingface.co/facebook/stem-fission) only when you select a `(.pt)` model that is not yet on /models/stem_fission, with SHA256 hash verification.

- **Model selector (`.pt`, `.safetensors`, and `-int8_convrot.safetensors`):**
  - On a fresh install, the selector shows the 3 default models labeled with `(.pt)`: `v1-Large (.pt)`, `v1-Small (.pt)`, and `dereverb-v1-Large (.pt)`.
  - Once you convert models to `.safetensors` or `-int8_convrot.safetensors` (and refresh ComfyUI with `R`), those local variants automatically appear alongside the default `.pt` entries.
  - If you delete the `.pt` files and select a `(.safetensors)` or `(-int8_convrot.safetensors)` variant, the node loads only your local files and **never downloads any `.pt` file again**. A `.pt` download will only occur if you explicitly select a `(.pt)` entry.
- **`extra_model_paths.yaml` support:** If you use `ComfyUI/extra_model_paths.yaml` the models will be downloaded to the /models folder indicated in the yaml file
- **Default folder (when `extra_model_paths.yaml` is not present):** `ComfyUI/models/stem_fission/`
- **Use PyTorch cache (`~/.cache/torch/hub/checkpoints`):** enter `torch_hub` in `weights_dir`.
- **Optional manual download:**
  ```bash
  hf download facebook/stem-fission --include "stem-fission-v1-Small-*.pt" --local-dir /path/to/your/models/stem_fission
  ```

---

## Licenses & Credits

Implemented using: [Meta Stem Fission](https://github.com/facebookresearch/stem-fission) under the **MIT** license (`LICENSE`). Audio encoder weights are derived from [PupuM2D](https://github.com/sizigi/PupuM2D) under the **MIT** license (`LICENSE_PupuM2D`).

