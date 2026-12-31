# Models, Direct Downloads, and `basalama` GGUF Guide

`basalama` uses **`.gguf`** as its primary model format — reading original weight files strictly **read-only** via an in-memory reference manifest (`.local/cache/`) without duplicating weights on disk.

> **Important**: `basalama` supports **two distinct kinds of GGUF**:
> 1. **Standard GGML GGUFs** (from `llama.cpp` / Unsloth / community quantizations) for supported dense and MoE paths.
> 2. **Custom extended GGUFs** using non-standard GGML tensor type IDs (`type 40 NVFP4`, `type 43 F8_E4M3_RAW`, `type 45 NVFP4_PLANES`) or stage-slice metadata — these **cannot** be produced by stock `llama-quantize`.

---

## 1. Format & Compatibility Matrix by Architecture

| Architecture | Models | Standard `llama.cpp` GGUF? | Custom `basalama` GGUF | `.basalt` v2 Pack | Key Requirements |
|---|---|---|---|---|---|
| **`gemma4` (Dense)** | Gemma 4 12B, 31B | **Yes** (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, etc.) | **Yes** (NVFP4 `type 40` + `F8_E4M3_RAW` `type 43` or `BF16`) | Not loaded directly | Gemma 4 E2B is unsupported. `Q2_K` is not supported. |
| **`gemma4` (MoE)** | Gemma 4 26B A4B | **No** (routed experts must be `NVFP4` or `MXFP8`) | **Required** (NVFP4 `type 40` experts + `.scale`) | Not loaded directly | Standard `Q4_K` GGUF is rejected by `src/models/gemma4/model.cpp`. |
| **`qwen35` (Dense)** | Qwen3.8-27B | **Yes** (`IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, etc.) | **Yes** (NVFP4 `type 40` + `.scale`) | Not loaded directly | Trailing embedded `blk.64.nextn` MTP block is auto-trimmed on load. |
| **`qwen4exp` (MoE)** | Qwen4-35B-A3B, Qwen3.8-Flash-Next | **Yes, with rules** (`UD-Q4_K_XL`, `IQ3_S`, `IQ4_XS`, etc.) | **Yes** (NVFP4 `type 40` experts + `.scale`) | Not loaded directly | Solo execution **requires a separate single-tensor Engram GGUF** in `attachments/engram/` and only allowed metadata prefixes (`general`, `tokenizer`, `split`, `quantize`, `imatrix`, `qwen4exp`). |
| **`museglimmer`** | Muse Glimmer 1.5 30B | **No** | **Yes** (`NVFP4_PLANES` `type 45` + `basalt.tokenizer.*`, extracted via `scripts/split_museglimmer_basalt.py`) | **Yes** (`jesdga/Muse-Glimmer-1.5-Basalt`) | Supports full `.basalt` pack OR split base/draft/vision GGUFs. Local engine only (no TCP split). |
| **`deepseek41`** | DeepSeek-V4.1 Flash | **No** | **2-PC split only** (layer-sliced `IQ1_M` GGUF + disk Engram) | **Required for solo** (`jesdga/DeepSeek-V4.1-Flash-1017-Basalt`) | Live 2-PC GPU verification still pending ([basalama-deepseek-verification.md](basalama-deepseek-verification.md)). |

**Supported standard GGML tensor types** (`native_mmvq_supported` in `src/kernels/cuda/native_mmvq.cu`):
- `Q4_0` (2), `Q5_0` (6), `Q5_1` (7), `Q8_0` (8), `Q3_K` (11), `Q4_K` (12), `Q5_K` (13), `Q6_K` (14), `IQ2_XXS` (16), `IQ2_XS` (17), `IQ3_XXS` (18), `IQ4_NL` (20), `IQ3_S` (21), `IQ2_S` (22), `IQ4_XS` (23), `IQ1_M` (29), `Q2_0` (42), plus `BF16` (30) / `F32` (0) / `F16` (1) where expected.
- **`Q2_K` (10) is NOT in `native_mmvq_supported`.**

---

## 2. Folder Layout & Multi-Folder Scanning

Run `basalama.bat init` (or click **기본 폴더 초기화 (`./models`)** in `http://127.0.0.1:8100/manager/`) to create the default folder tree inside `basalama`:

```text
basalama/
└─ models/                         # Primary built-in models folder (always scanned)
   ├─ <model-id-1>/                # One immediate folder = one Model ID
   │  └─ model.gguf                # Single GGUF, split GGUF shards, or supported .basalt pack
   ├─ <model-id-2>/
   │  ├─ model-00001-of-00002.gguf # Split GGUFs stay together in the same model folder
   │  └─ model-00002-of-00002.gguf
   └─ attachments/                 # Default modules folder (<models>/attachments)
      ├─ engram/                   # Separate Engram / PLE GGUFs (single per_layer_token_embd.weight)
      ├─ mmproj/                   # Vision projector GGUFs (mmproj)
      ├─ mtp/                      # MTP drafter GGUFs (e.g., Qwen4Exp Q8_0 MTP)
      ├─ dflash/                   # DFlash 2 drafter GGUFs
      ├─ dspark/                   # DSpark drafter GGUFs
      └─ rank/                     # Expert placement ranks (.prof, STRP .bin, int32 pair .bin)
```

### Adding Extra External Model Folders (Scanned Together with `./models`)
Add one or more external `models` folders directly in the Web GUI (`http://127.0.0.1:8100/manager/` → **모델 · 모듈 폴더 경로 설정 → 추가 모델 폴더**) or via CLI:

```cmd
:: Scan D:\AI\models alongside basalama's own ./models (all strictly read-only)
basalama.bat config set --add-models-dir "D:\AI\models"

:: Remove an extra folder or clear all extra folders
basalama.bat config set --remove-models-dir "D:\AI\models"
basalama.bat config set --clear-extra-models-dirs
```

- `basalama` scans **both `./models` and every configured extra models folder together**, including each folder's `attachments/` directory.
- If the same `<model-id>` folder name appears in multiple roots, the earlier root (`./models` first) wins.
- NTFS junctions/symlinks are supported safely (cycle-safe, deduplicated). `*.part`, `*.tmp`, `archive/`, `source/`, `original/` are ignored.

---

## 3. Downloading Directly in `basalama`

Use `/manager/` (**모델 · 모듈 직접 다운로드**) or `basalama.bat download` (pure Python stdlib, `.part` resume, automatic split-shard expansion). For gated repos, set `HF_TOKEN` first (`set HF_TOKEN=hf_...`).

```cmd
:: Initialize ./models and ./models/attachments/*
basalama.bat init

:: List and download GGUF files from any Hugging Face repo
basalama.bat download --repo <org>/<model-GGUF> --list
basalama.bat download --repo <org>/<model-GGUF> --file model-Q4_K_M.gguf --model-id my_model
basalama.bat download --repo <org>/<model-GGUF> --file model-00001-of-00002.gguf --model-id my_model --all-shards

:: Download an external module into models/attachments/<kind>/
basalama.bat download --repo <org>/<model-GGUF> --file mmproj-BF16.gguf --kind mmproj
basalama.bat download --repo <org>/<model-GGUF> --file engram-Q8_0.gguf --kind engram

:: Native .basalt pack presets (Muse Glimmer / DeepSeek solo only)
basalama.bat download --presets
```

---

## 4. How to Create `basalama` GGUFs

### 4.1 Standard GGML GGUF (`gemma4` 12B/31B, `qwen35` 27B, `qwen4exp` GGML)

Convert a Hugging Face BF16/FP16 safetensors checkpoint with [llama.cpp](https://github.com/ggml-org/llama.cpp):

```cmd
:: 1. Convert safetensors -> BF16 GGUF
python convert_hf_to_gguf.py C:\path\to\hf-checkpoint --outtype bf16 --outfile model-bf16.gguf

:: 2. Quantize using a type in `native_mmvq_supported` (e.g., Q4_K_M, Q5_K_M, Q6_K, IQ4_XS, IQ4_NL, IQ3_S — avoid Q2_K)
llama-quantize model-bf16.gguf model-Q4_K_M.gguf Q4_K_M

:: 3. (Optional) Export vision projector GGUF
python convert_hf_to_gguf.py C:\path\to\hf-checkpoint --mmproj --outtype bf16 --outfile mmproj-bf16.gguf
```

Place outputs in:
- `models/<model-id>/model-Q4_K_M.gguf`
- `models/attachments/mmproj/mmproj-bf16.gguf` (optional)

#### Extra requirements for `qwen4exp` GGML GGUF
1. **Separate single-tensor Engram GGUF (required for solo runs)**:
   - `basalama/reference_loader.py` requires `engram_path` to be a GGUF containing **exactly one tensor named `per_layer_token_embd.weight`** (`Q8_0`, `IQ4_NL`, `I8`/FP8, `Q5_0`, `Q5_1`, `Q4_0`, or `BF16`).
   - Place that file in `models/attachments/engram/` (for example, if a community split GGUF puts `per_layer_token_embd.weight` alone in shard 2, or if you extract that tensor into a standalone GGUF with `tools/gguf_writer.py`).
   - Keep the main body GGUF in `models/<model-id>/`. (If you split out the PLE shard, make sure the main GGUF does not carry a dangling `split.count > 1` header without its sibling shards.)
2. **Metadata key prefix check**:
   - `tools/convert/model_sections.py` rejects unknown top-level GGUF KV prefixes outside `{general, tokenizer, split, quantize, imatrix, qwen4exp}`. Avoid custom metadata keys with other prefixes.
3. **Dense projections & head**:
   - Dense projections (`blk.L.attn_*`, `ssm_out`, `ffn_*_shexp`) should be `Q8_0`, `Q6_K`, `Q5_K`, or 128-aligned `BF16` (128-aligned `BF16` projections and `output.weight` are automatically quantized to `dense_i8`/`head_i8` in RAM on load).
4. **Optional drafters**:
   - Standard GGUF `Q8_0` Qwen4Exp MTP modules go in `models/attachments/mtp/`.
   - External DFlash 2 GGUFs go in `models/attachments/dflash/`.

---

### 4.2 Custom NVFP4 GGUF Specification (`type 40 NVFP4`, `type 43 F8_E4M3_RAW`)

Stock `llama-quantize` does **not** write `NVFP4` (type 40) or `F8_E4M3_RAW` (type 43). `basalama` reads custom NVFP4 GGUFs directly via `basalama/reference_loader.py` (using `tools/gguf_reader.py` / `tools/gguf_writer.py` type IDs). If you write a converter from NVIDIA ModelOpt NVFP4 or BF16 safetensors into a `basalama` NVFP4 GGUF, match the exact binary contract below:

#### Block Format: GGML `type 40` (`NVFP4`)
- **Geometry**: 64 values per block, **36 bytes per block** (`cols` must be a multiple of 64).
- **Layout of each 36-byte block**:
  - Bytes `0..3`: 4 × `uint8` **UE4M3** sub-block scales (one scale per 16 consecutive values, bit 7 masked to 0).
  - Bytes `4..35`: 32 × packed `uint8` **E2M1** nibbles (`[4 sub-blocks × 8 bytes]`). Within each 16-value sub-block of 8 bytes:
    - Low nibbles (`byte & 0x0F`) decode values `0..7`
    - High nibbles (`(byte >> 4) & 0x0F`) decode values `8..15`
    - E2M1 lookup table: `[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`
- **Companion global scale tensor (`<tensor>.scale`)**:
  - Every `NVFP4` weight tensor `<name>.weight` must have a matching FP32 tensor `<name>.scale` storing ModelOpt's `weight_scale_2` (`[1]` for 2D matrices, `[n_expert]` for 3D MoE routed experts).
  - Effective value: `e2m1 * ue4m3_subblock_scale * fp32_tensor_scale`.

#### Per-Architecture NVFP4 GGUF Tensor Contract
- **`qwen4exp` NVFP4 GGUF (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`)**:
  - Routed experts: `blk.L.ffn_{gate,up,down}_exps.weight` as `NVFP4` (type 40) + `blk.L.ffn_{gate,up,down}_exps.scale` as `F32` `[n_expert]`.
  - Dense projections & `output.weight`: `Q8_0` / `Q6_K` / `Q5_K`, or 128-aligned `BF16` (auto-bridged to `dense_i8`/`head_i8` in RAM).
  - Norms, routers, SSM gates, indexer weights, hyper-connections: `F32` / `BF16` (small tensors as expected by `tools/convert/arch/qwen4exp.py`).
  - External Engram GGUF (`per_layer_token_embd.weight`, single tensor) in `models/attachments/engram/` (e.g. `Q8_0` or `I8` FP8).
- **`gemma4` NVFP4 GGUF (`12B` dense & `26B A4B` MoE)**:
  - `token_embd.weight`: `BF16` (tied `output.weight` / `output.scale` are synthesized as per-row `F8_E4M3` in RAM automatically if `output.weight` is omitted).
  - Attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_output`): `F8_E4M3_RAW` (`type 43`, raw `uint8` E4M3FN codes + per-row `F32` `<name>.scale` `[rows]`) or `BF16` (`type 30`) — auto-bridged to per-tensor `F8_E4M3` (`type 44`) in RAM.
  - Dense MLP (`ffn_gate`, `ffn_up`, `ffn_down`): `NVFP4` (`type 40`) + scalar `F32` `.scale`. (When `n_ff` is not a multiple of 256, e.g. Gemma 4 26B `n_ff=2112`, `basalama` automatically pads & bridges it to 128-aligned `F8_E4M3` in RAM.)
  - 26B MoE routed experts: `blk.L.ffn_{gate,up,down}_exps.weight` as `NVFP4` (`type 40`) + `F32` `.scale` `[n_expert]`, plus router `blk.L.ffn_gate_inp.weight` + optional `blk.L.ffn_gate_inp.scale` (folded in RAM).
  - `blk.L.layer_output_scale.weight` is automatically aliased to `blk.L.layer_scalar`.
- **`qwen35` Dense NVFP4 GGUF (`Qwen3.8-27B`)**:
  - Linear/MLP/head matrices: `NVFP4` (`type 40`) + `F32` `.scale` (converted to `NVFP4_PLANES` on GPU at load by `src/models/qwen35/adapter.cpp`).
  - Norms, embeddings, GDN state weights: `BF16` / `F32` / `Q8_0`.

---

### 4.3 Muse Glimmer 1.5 GGUF (From `.basalt` Pack via Bundled Script)

Muse Glimmer 1.5 uses `NVFP4_PLANES` (type 45) weights and `basalt.tokenizer.*` KV metadata — not standard `llama.cpp` GGUF.

1. Download the official `.basalt` pack (`jesdga/Muse-Glimmer-1.5-Basalt`), or convert Meta safetensors locally:
   ```cmd
   python tools/convert/convert.py --checkpoint BASE --drafter ASSISTANT --out Muse-Glimmer-1.5-30B-NVFP4.basalt
   python tools/convert/convert.py --checkpoint BASE --drafter ASSISTANT --verify Muse-Glimmer-1.5-30B-NVFP4.basalt
   ```
2. You can either drop the `.basalt` file directly into `models/muse-glimmer-1.5-30b-nvfp4/`, **or** split it into zero-copy `basalama` GGUFs (base + optional external DFlash2 + optional external Vision) using the bundled script [`scripts/split_museglimmer_basalt.py`](../scripts/split_museglimmer_basalt.py):
   ```cmd
   python scripts/split_museglimmer_basalt.py Muse-Glimmer-1.5-30B-NVFP4.basalt ^
     --out-base   models\muse-glimmer-1.5-30b-nvfp4\Muse-Glimmer-1.5-30B-NVFP4.gguf ^
     --out-dflash models\attachments\dflash\muse_glimmer.gguf ^
     --out-vision models\attachments\mmproj\muse_glimmer_vision.gguf
   ```
   *(Omit `--out-vision` to keep native vision embedded inside the base GGUF.)*

---

### 4.4 DeepSeek-V4.1 Flash (Solo `.basalt` Pack vs. 2-PC Sliced `IQ1_M` GGUF)

- **Solo execution**: place a full `deepseek41` `.basalt` v2 pack in `models/<model-id>/` (official `jesdga/DeepSeek-V4.1-Flash-1017-Basalt` or built with `tools/convert/convert.py`; see [docs/model-file/deepseek.md](model-file/deepseek.md)).
- **2-PC distributed execution**: uses layer-sliced `IQ1_M` GGUFs containing:
  - `general.architecture = "deepseek41"`, `deepseek41.block_count = 40`, `deepseek41.expert_count = 384`
  - Inclusive stage bounds metadata `basalama.stage.first_layer` and `basalama.stage.last_layer` (uint32, `0 <= first <= last < block_count`), or a companion `layers-XX-YY.json`
  - 3D routed expert tensors `blk.L.ffn_{gate,up,down}_exps.weight` shaped `[k, n, n_expert]`
  - Separate disk Engram table for the front stage.
  - Inspect a sliced GGUF offline with `python basalama/deepseek_reference.py <path-to-slice.gguf>`.
  - Note: live 2-PC GPU verification is still pending (see [basalama-deepseek-verification.md](basalama-deepseek-verification.md)).

---

## 5. Offline Verification (No GPU Required)

After creating or downloading a model/module file, verify catalog discovery, header parsing, and module compatibility without using a GPU:

```cmd
:: List all discovered models across ./models and any extra models folders
basalama.bat list

:: Inspect one model's header metadata and compatible engram / mmproj / mtp / rank modules
basalama.bat inspect <model-id>

:: Validate a specific model + module selection offline
basalama.bat validate --model <model-id> --engram <engram-file.gguf>
```
