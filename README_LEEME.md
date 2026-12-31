
<p align="left">
    <a href="README.md">ENGLISH</a> ｜ ESPAÑOL
</p>


# ComfyUI-Bao-stem-fission v0.1

Adaptación para **ComfyUI** de **Meta Stem Fission**, 

https://github.com/facebookresearch/stem-fission

con el 100% de la funcionalidad del programa original: 

- separación musical en 4 pistas (`vocals`, `drums`, `bass`, `other`) 
- mezcla/recombinación de pistas
- eliminación de reverberación en voces (`dereverb-v1-Large`)
- guardar en WAV float de 32 bits sin recorte (*clipping*)
- batch processing of files
- carga modular de modelos
- conversion de modelos .pt a .safetensors (int8_convrot opcional)

---

## Instalación

1. Copia o clona la carpeta `ComfyUI-Bao-stem-fission` dentro de `ComfyUI/custom_nodes/`:

   ```bash
   ComfyUI/custom_nodes/ComfyUI-Bao-stem-fission/
   ```
   
2. Instala las dependencias en el entorno de Python de tu ComfyUI (son `torch` y `torchaudio` que seguramente ya tienes instalados así que te recomiendo probar sin hacer este paso):

   ```bash
   pip install -r ComfyUI/custom_nodes/ComfyUI-Bao-stem-fission/requirements.txt
   ```
   
   *(Opcional)* Para decodificar archivos MP3/FLAC mediante TorchCodec en el nodo de procesamiento por lotes:
   
   ```bash
   pip install torchcodec
   ```
   
   *(Los archivos WAV funcionan de forma nativa sin dependencias extra y `torchaudio` actúa como respaldo automático para otros formatos.)*
   
3. Reinicia ComfyUI. Encontrarás todos los nodos en la categoría **`audio/Stem Fission`**. También puedes hacer doble clic en la pantalla del workflow y en el buscador meter "Stem" y ya verás todos los nodos.

4. En la carpeta /workflow en el nodo tienes un fichero con varios workflows

---

## Modelos disponibles

| Modelo | Entrada | Pistas de salida | Parámetros | Espacio en disco | VRAM estimada (bf16) | Calidad por defecto |
|---|---|---|---|---|---|---|
| `v1-Large` | Canción completa | `vocals`, `drums`, `bass`, `other` | 1034M | 4.1 GB | ~7 GB | `highest` |
| `v1-Small` | Canción completa | `vocals`, `drums`, `bass`, `other` | 444M | 1.8 GB | ~4 GB | `medium` |
| `dereverb-v1-Large` | Voz aislada | `vocals` (seca), `reverb` | 909M | 3.6 GB | ~7 GB | `highest` |

> **Nota de rendimiento (`v1-Large`):** `v1-Large` utiliza una red independiente por pista (`vocals`, `drums`, `bass`; `other` es el residual). Si desactivas las pistas que no necesitas (sin activar `other`), solo se cargan y ejecutan las redes seleccionadas, reduciendo hasta a 1/3 el tiempo y el consumo de VRAM.

---

## Nodos incluidos (`audio/Stem Fission`)

### 1. `Stem Fission Separate (4-Stem)`
Separa un `AUDIO` de ComfyUI en 4 salidas `AUDIO` estéreo con la misma duración y frecuencia de muestreo que la entrada:
- **Salidas:** `vocals`, `drums`, `bass`, `other`
- **Opciones:**
  - `model`: muestra los modelos `.pt` por defecto (`v1-Large (.pt)`, `v1-Small (.pt)`) y, en cuanto los conviertas, añade automáticamente las versiones locales `(.safetensors)` y `(-int8_convrot.safetensors)` detectadas en tu carpeta `stem_fission`.
  - `quality`: `auto`, `medium`, `high`, `highest`
  - `extract_vocals`, `extract_drums`, `extract_bass`, `extract_other`: selecciona qué pistas extraer (las desactivadas devuelven silencio del mismo tamaño y no se computan en `v1-Large` si `extract_other` está desactivado).
  - `device`: `auto`, `cuda`, `cpu`, `mps`
  - `dtype`: `auto` (`bfloat16` en CUDA, `float32` en CPU/MPS), `bfloat16`, `float16`, `float32`
  - `keep_model_loaded`: mantiene el modelo en caché entre ejecuciones o libera VRAM al terminar.
  - *(Opcionales)* `weights_format` (`auto` por defecto: respeta el formato elegido en `model`), `weights_dir`, `custom_passes`, `custom_overlap`, `loaded_model`.

### 2. `Stem Fission Dereverb (Vocals)`
Usa el modelo `dereverb-v1-Large` para separar la reverberación de una pista de voz aislada (puedes conectar directamente la salida `vocals` del nodo anterior). Permite elegir `dereverb-v1-Large (.pt)` o sus versiones locales `(.safetensors)` / `(-int8_convrot.safetensors)`.
- **Salidas:** `vocals` (voz seca), `reverb` (reverberación residual).

### 3. `Stem Fission Model Loader`
Carga un modelo (`v1-Large`, `v1-Small` o `dereverb-v1-Large`, en `.pt` o en sus versiones locales `.safetensors` / `-int8_convrot.safetensors`) y lo expone como `STEM_FISSION_MODEL` para reutilizarlo en varios nodos sin volver a cargar pesos desde disco. Permite elegir `stems` (por ejemplo `"all"` o `"vocals,other"`), `quality`, `device`, `dtype`, `weights_format`, `weights_dir`, `custom_passes` y `custom_overlap`.

### 4. `Stem Fission Save WAV (32-bit Float)`
Guarda cualquier salida `AUDIO` en formato **WAV float de 32 bits** exacto al de Stem Fission, conservando muestras por encima de 0 dBFS sin recorte y mostrando previsualización de audio en ComfyUI cuando se guarda dentro de la carpeta de salida de ComfyUI.

### 5. `Stem Fission Separate Files (Batch)`
Equivalente directo al CLI `stem-fission`: recibe una o varias rutas de archivos de audio (una por línea) o una carpeta completa, valida que no haya colisiones ni sobrescritura de los archivos originales y escribe `<output_dir>/<canción>/<pista>.wav` en WAV float de 32 bits. Muestra en `model` los tres modelos `.pt` por defecto más las versiones `.safetensors` / `-int8_convrot.safetensors` locales.

### 6. `Stem Fission Mix / Recombine Stems`
Mezcla y recombina cualquier subconjunto de pistas (`vocals`, `drums`, `bass`, `other`, `reverb`) con controles de ganancia independientes (ideal para crear instrumentales/karaoke o ajustar la cantidad de reverberación de la voz) y protección opcional contra *clipping* (`prevent_clipping`).

### 7. `Stem Fission Convert .pt to Safetensors`
Lista los archivos `.pt` descargados en tu carpeta `stem_fission` (`model_file`, respetando `extra_model_paths.yaml` o una carpeta personalizada opcional en `weights_dir`) y convierte el archivo seleccionado a `.safetensors` guardándolo en la **misma carpeta `stem_fission`**. Incluye opciones para elegir el `dtype` (`keep_original`, `bfloat16`, `float16`, `float32`), activar `save_int8_convrot` (desactivada por defecto; cuantiza las capas lineales a INT8 ConvRot con rotación Hadamard y metadatos `comfy_quant` guardando el archivo con sufijo `-int8_convrot.safetensors`), sobrescribir si ya existe (`overwrite`) y eliminar opcionalmente el `.pt` original (`delete_original_pt`).

---

## Ajustes de calidad

| Calidad | Pasadas (`v1-Large`) | Fragmentos por muestra (`overlap`) | Tiempo `v1-Large` | Tiempo `v1-Small` |
|---|---|---|---|---|
| `medium` | 1 | 2 | 1× | 1× |
| `high` | 3 | 2 | 3× | 1× |
| `highest` | 3 | 4 | 6× | 2× |

Los parámetros opcionales `custom_passes` y `custom_overlap` (si son `> 0`) sobrescriben el ajuste de `quality`.

---

## Pesos de los modelos

Los pesos `.pt` se descargan automáticamente desde [Hugging Face (`facebook/stem-fission`)](https://huggingface.co/facebook/stem-fission) solo si seleccionas un modelo `(.pt)` que no está ya en /models/stem_fission, verificando su hash SHA256.

- **Selector de modelos (`.pt`, `.safetensors` y `-int8_convrot.safetensors`):**
  - En una instalación limpia, el selector muestra los 3 modelos por defecto indicando `(.pt)`: `v1-Large (.pt)`, `v1-Small (.pt)` y `dereverb-v1-Large (.pt)`.
  - Al convertir modelos a `.safetensors` o `-int8_convrot.safetensors` (y refrescar ComfyUI con `R`), el selector añade automáticamente esas versiones locales junto a los `.pt` por defecto.
  - Si borras los `.pt` y seleccionas una versión `(.safetensors)` o `(-int8_convrot.safetensors)`, el nodo carga únicamente tus archivos locales y **nunca vuelve a descargar ningún `.pt`**. Solo volverá a descargar un `.pt` si seleccionas explícitamente una entrada `(.pt)`.
- **Soporte para `extra_model_paths.yaml`:** Si usas `ComfyUI/extra_model_paths.yaml` se descargarán los modelos a la carpeta /models que se indique en el fichero yaml.
- **Carpeta por defecto (si no existe `extra_model_paths.yaml`):** `ComfyUI/models/stem_fission/`
- **Usar caché de PyTorch (`~/.cache/torch/hub/checkpoints`):** escribe `torch_hub` en `weights_dir`.
- **Descarga manual opcional:**
  ```bash
  hf download facebook/stem-fission --include "stem-fission-v1-Small-*.pt" --local-dir /ruta/a/tu/models/stem_fission
  ```

---

## Licencias y créditos

Implementado usando: [Meta Stem Fission](https://github.com/facebookresearch/stem-fission) bajo licencia **MIT** (`LICENSE`). Los pesos de los codificadores de audio derivan de [PupuM2D](https://github.com/sizigi/PupuM2D) bajo licencia **MIT** (`LICENSE_PupuM2D`).
