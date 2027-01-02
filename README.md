# basalama

`basalama` is an independent local LLM inference project built on top of **Basalt 0.7.3** (preserving its native Blackwell CUDA inference performance and model-adapter architecture) with a standalone `models/` & modules folder layout, read-only GGUF execution, unified Web GUI, OpenAI-compatible API, and multi-PC distributed stage inference.

> **Attribution & Licenses**: This project is an independent derivative of [Basalt](https://github.com/jesdga95/basalt) (`v0.7.3` base, with the Muse Glimmer 1.5 adapter ported from `v0.10.0`; archived upstream notes in [UPSTREAM_BASALT_README.md](docs/UPSTREAM_BASALT_README.md)). Original copyright notices and third-party licenses are preserved in [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

---

## What Changed vs. Upstream Basalt (v0.7.3)

Compared to upstream Basalt `v0.7.3`, `basalama` adds the following capabilities (see [MODEL_SUPPORT.md](docs/MODEL_SUPPORT.md) for the verified model matrix):

- **Read-Only GGUF Reference Loader & Multi-Folder Layout**:
  - Runs unmodified `.gguf` weights and external Engram (PLE) tables strictly **read-only** via Windows RAM mappings (`basalt-ram:`), streaming GGUF mmap (`ExpertSource`), and temporary manifests in `.local/cache/` — no re-quantization or weight duplication. (`qwen4exp`, `gemma4`, and `qwen35` load `.gguf` directly; `museglimmer` supports `.gguf` or `.basalt`; `deepseek41` uses `.basalt` for solo runs or sliced `IQ1_M` `.gguf` for 2-PC split.)
  - One visible folder under `models/` = one model ID (even when folder name and `.gguf` filename differ), with cycle-safe NTFS junction traversal.
  - Scans `./models` together with any extra external model folders configured in the `/manager/` GUI or CLI (`--add-models-dir`), plus each root's `attachments/` and any separate `modules_dir` (`engram`, `mmproj`, `mtp`, `dflash`, `dspark`, `rank`) validated from GGUF headers / explicit bindings (never by filename alone).
- **Extended Quantization & Model Support**:
  - Adds native GGML (`Q4_K`, `IQ3_S`, `IQ4_XS`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, etc.) paths and NVFP4 RAM bridges (`dense_i8`, FP8 PLE) across `qwen4exp`, `qwen35`, `gemma4`, and `deepseek41`.
  - Backports **Muse Glimmer 1.5 30B** from Basalt `v0.10.0`, plus GGUF reference loading and external drafter/vision module support.
  - Supports standard GGUF `Q8_0` Qwen4Exp MTP modules (native Q8_0 routed experts / cached Q2_0 conversion).
- **Unified Web GUI, `/manager/`, and OpenAI Loopback API**:
  - Integrated Chat GUI (`:8100/`: streaming, `<think>` controls, KaTeX math, attachments, separate K/V KV cache selection, pause/TPS limits, Exact Continue, mid-generation `추론에 추가`, and named RAM cache snapshots).
  - `/manager/` UI for folder/module configuration (including multi-folder scanning and direct Hugging Face downloads), saved solo & multi-PC presets, live per-PC VRAM/RAM/SSD residency telemetry, expert activity heatmaps, interactive manual expert placement/pinning/slot limits, and automatic swap policies.
  - OpenAI-compatible loopback API (`:19543/v1`) plus a key-protected API on port 19544.
- **Multi-PC Distributed Stage Splitting (Native TCP Stages)**:
  - HMAC-authenticated binary TCP stage pipeline (`BASALAMA_STAGE_KEY`) supporting 2-PC and N-PC arbitrary-order / multi-segment pipelines (`1-2-3-1`, `1-2-1-3` on `qwen4exp`), 128-token batched prefill, distributed speculative `VERIFY/COMMIT` and lookup, UVA pinned RAM (DecMoe) pipeline overlap, per-PC mixed models/quantizations, DeepSeek-V4.1 Flash 1214 contiguous 2-PC stages (cuts 1–39, FP16 KV), and dense Gemma 4 FP8 KV split contract.
- **Standalone Model Setup & Direct Hugging Face Downloader**:
  - Works out of the box with its own `./models` and `./models/attachments/{engram,mmproj,mtp,dflash,dspark,rank}` tree (`basalama.bat init` or Manager's **기본 폴더 초기화** button), while also scanning any user-configured extra model folders alongside `./models`.
  - Built-in resumable Hugging Face downloader (Web UI `/manager/` + CLI `basalama.bat download`, pure Python stdlib) for GGUF repos (with automatic split-shard downloads), supported `.basalt` packs (Muse Glimmer / DeepSeek solo), and external modules. See [MODELS_AND_GGUF.md](docs/MODELS_AND_GGUF.md) for supported formats and GGUF creation instructions.
- **Portable Windows Build & Safe Git Tooling**:
  - `build.bat` (auto-detecting VS 2022 / Build Tools via `vswhere`), `basalama.bat`, `basalama-gui.bat`, `git-push.bat`, and `git-update.bat` (with automatic `basalt.exe` rebuild on C++/CUDA/CMake updates).

---

## Caveats & Limitations

### Hardware & Feature Boundaries
- **Blackwell GPU only**: Requires an NVIDIA Blackwell GPU (`sm_120`, e.g., RTX 5090; or `sm_121` Arm64 Spark), CUDA 13.0+, Visual Studio 2022 (Windows), and Python 3.11+. RTX 30/40 series GPUs are not supported.
- **Unsupported / optional features**:
  - No runtime **LoRA** adapter loader (upstream Basalt 0.7.3 C++ engine limitation).
  - **Gemma 4 E2B** geometry is unsupported (`12B`, `26B`, and `31B` only).
  - **Muse Glimmer 1.5** runs on the local engine only (no TCP distributed stage adapter).
  - **Video input** requires user-installed compatible FFmpeg shared DLLs on `PATH` or via `ffmpeg_dir` (not bundled).

### Verification Boundaries
- **Multi-PC stage splitting**: Real two-PC GPU smoke testing is verified on `qwen4_35b_nvfp4`. Dense Gemma 4 (including FP8 KV) and Qwen3.5 split candidates have 1-PC two-process parity checks rather than full multi-PC hardware acceptance.
- **DeepSeek-V4.1 Flash 1214**: Two-PC contiguous stages (cuts 1–39, FP16 KV) have CPU/wire verification, but **still require live multi-PC GPU verification** (see [basalama-deepseek-verification.md](docs/basalama-deepseek-verification.md)).
- **Simulator vs. real worker**: `basalama_worker.py` is a simulator fixture that does not execute model layers. Real distributed inference uses the Manager's native authenticated stage worker (`managed_worker` / `native_stage`).
- **Revision parity across PCs**: Front and rear PCs must build and run matching `basalt.exe` and manager revisions (required for DRY penalties, live expert placement, binary prompt batching, etc.).

### Network & Security Trust Model
- **Local PC / trusted private LAN / personal Tailnet only**:
  - The Web GUI (`:8100`) automatically binds your Tailscale IP (`100.64.0.0/10`) when available without authentication, and the loopback OpenAI API (`:19543/v1`) runs without authentication and sends `Access-Control-Allow-Origin: *`. **Do not expose these ports to the public internet, untrusted Wi-Fi, or shared Tailnets.**
  - Distributed TCP stage frames (`native_stage`) are **HMAC-authenticated (`BASALAMA_STAGE_KEY`) but not encrypted**. Use only on a trusted private LAN, and keep `.local/native_stage.key` and `.local/status_link.key` out of Git and private to the local operator.

---

## Quick Start on Another PC (Git Clone -> Build -> Configure)

### Prerequisites (Windows x64)
- NVIDIA Blackwell GPU (`sm_120`, e.g., RTX 5090; or `sm_121` for Arm64/Spark)
- **CUDA Toolkit 13.0+** (`CUDA_PATH` set; tested with CUDA 13.2)
- **Visual Studio 2022** (Community / Professional / Enterprise / Build Tools with *"Desktop development with C++"* — `vswhere.exe` auto-detects any edition/drive)
- **CMake 3.24+** & **Ninja** (bundled with Visual Studio CMake tools or installed on `PATH`)
- **Python 3.11+** (`pip install -r requirements.txt` if using Basalt's Python server/tools)

### 1. Clone from Git
```cmd
git clone https://github.com/doubleillan/basalama.git
cd basalama
```

### 2. Build Executables (`bin\`)
```cmd
:: Default: builds qwen4exp + basalt-probe, basalt-bench, basalt-vision into bin\
build.bat

:: Build all built-in Basalt models + tools
build.bat all

:: Build only bin\basalt.exe or specify CUDA arch / parallel jobs
build.bat --models qwen4exp --arch 120 --jobs 8 --target basalt
```
Linux / Arm64:
```bash
bash scripts/build_linux.sh        # default qwen4exp
bash scripts/build_linux.sh all    # all built-in models
```

Generated executables (Git-ignored, built locally in `bin\`):
- `bin\basalt.exe` — main inference engine
- `bin\basalt-probe.exe` — hardware/environment probe
- `bin\basalt-bench.exe` — kernel & model benchmark tool
- `bin\basalt-vision.exe` — vision encoder helper

### 3. Initialize `./models` & Download (or Add Extra Model Folders)

Initialize `basalama`'s own `./models` directory and download GGUF models (or `.basalt` packs for Muse Glimmer / DeepSeek solo) directly from Hugging Face:

```cmd
:: Create ./models and ./models/attachments/{engram,mmproj,mtp,dflash,dspark,rank}
basalama.bat init

:: List and download GGUF files from any Hugging Face repo into ./models/<model-id>/
basalama.bat download --repo <org>/<model-GGUF> --list
basalama.bat download --repo <org>/<model-GGUF> --file <model-Q4_K_M.gguf> --model-id my_model --all-shards

:: Download an external module (mmproj / engram / mtp / dflash / dspark / rank)
basalama.bat download --repo <org>/<model-GGUF> --file <mmproj.gguf> --kind mmproj

:: (Muse Glimmer / DeepSeek solo only) Show directly supported .basalt pack repos
basalama.bat download --presets
```

You can also browse and download models directly inside the Web UI (`http://127.0.0.1:8100/manager/` → **모델 · 모듈 직접 다운로드**). For gated models, set `HF_TOKEN` first.

> **Supported formats & how to create `basalama` GGUF files**: `basalama` uses standard GGML GGUFs (`gemma4` 12B/31B, `qwen35` 27B, `qwen4exp` GGML + separate Engram), custom extended NVFP4/`NVFP4_PLANES` GGUFs (`type 40/43/45`, required for `gemma4` 26B MoE and NVFP4 models), and `.basalt` packs (`museglimmer`, `deepseek41` solo). See [docs/MODELS_AND_GGUF.md](docs/MODELS_AND_GGUF.md) for the exact format matrix, `llama.cpp` conversion commands, NVFP4 binary spec, and `scripts/split_museglimmer_basalt.py` usage.

If you also keep models in another folder on another drive, add that folder in the **Manager GUI** (`http://127.0.0.1:8100/manager/` → **모델 · 모듈 폴더 경로 설정 → 추가 모델 폴더**) or via CLI — `basalama` scans **both `./models` and your added folder(s) together** (all strictly read-only):

```cmd
:: Scan D:\AI\models alongside basalama's own ./models
basalama.bat config set --add-models-dir "D:\AI\models"

:: Optional: set an additional shared modules directory
basalama.bat config set --modules-dir "D:\AI\modules"

:: Remove an extra models folder or reset modules folder
basalama.bat config set --remove-models-dir "D:\AI\models"
basalama.bat config set --reset-modules-dir

:: Check all scanned paths and sources
basalama.bat config show
```

Original weight files are treated strictly **read-only**. All temporary manifests and header caches are written under `.local/cache/`.

---

## Unified Web GUI & OpenAI Loopback API

Launch the unified web GUI (Chat UI + `/manager/` model/module/folder settings UI) and the loopback OpenAI-compatible API server:

```cmd
:: Double-click or run from terminal (opens http://127.0.0.1:8100/)
basalama-gui.bat

:: Custom ports or headless mode
basalama-gui.bat --no-browser --port 8100 --api-port 19543
```

- **Chat GUI**: `http://127.0.0.1:8100/` (streaming, `<think>` reasoning display, Continue, KaTeX math, chat history stored separately in `.local/chat_data`)
- **Model & Module Manager**: `http://127.0.0.1:8100/manager/` (configure `models_dir` and `modules_dir`, inspect/select `engram`/`mmproj`/`mtp`/`rank` modules, load/unload/cancel)
- **OpenAI Loopback API**: `http://127.0.0.1:19543/v1` (`/health`, `/v1/models`, `/v1/chat/completions` with streaming SSE & mid-stream cancellation via `STOP`)

### API access from another PC

The unified server prints its API key and base URLs to the interactive console. Enter the displayed LAN or Tailscale URL (`http://<IP>:19544/v1`) and the key in your OpenAI-compatible client. Remote clients can list models and use Chat Completions. The same API key can change model execution settings for everyone on the server, so only share it with trusted users. Models with `x_model_settings: 1` support `POST /v1/model-settings`. Send `{"model":"model-id"}` to read the controls and revision. Send `{"model":"model-id","revision":"returned revision","changes":{"kv-cache":"fp16"}}` to persist changes. The server may reload the active model. The server generates a per-user LocalLLMAPI/basalama.key on first launch and reuses it. Restart with --rotate-api-key to replace it. Keep the key file and console contents private.

The default --api-network private listens on loopback, private LAN and Tailscale-range IPv4 addresses. Use local for loopback only, or lan or tailscale to add only that network. Plain HTTP on a LAN is unencrypted. Use trusted networks only. Firewall settings are unchanged.

### Checking and updating the installed source

Startup checks the public GitHub `main` branch in the background. Open **GitHub** below the chat history or run `python github_version.py` to check again. Git installs report the commit and tracked edits. ZIP installs compare published source files. The result excludes the native executable and model weights. Set `LOCAL_APP_VERSION_CHECK=0` to disable the startup request. A failed check leaves the server running.

Use `git-update.bat --preview` to compare commits and `git-update.bat` to update a clean Git installation. Starting with this version the updater checks the selected commit for the authenticated API listener, key handling and model settings before a fast-forward. It rejects updates containing private API settings. Python-only updates keep the installed engine. Restart the server after updating and verify the addresses in its console. The existing valid API key remains in place unless you request rotation.

The model list distinguishes `max_context_length` (model capacity), `configured_context_length` (saved preset) and `loaded_context_length` (current allocation). Unknown values may be absent or null.

### Live expert placement

Open the Manager's **PC별 적재 현황** panel with an MoE model loaded.
The manager, each native worker and its engine must be updated together.
The Qwen4Exp, Gemma 4 and DeepSeek 4.1 expert caches report their live placement to this panel.

- Click a layer to select experts and move their weights between VRAM, RAM and SSD. A manual move pins the selected experts. The sliders adjust a layer or a whole group.
- Setting any per-layer slot limit suspends automatic swaps on that layer. Choose **기본값** to release its manual pins and resume automatic swaps. The available physical cache and GPU ownership still limit placement.
- Set the token window, miss threshold and calculation order under **자동 가중치 스왑**. The manager applies this policy to the running engines and remembers it in `.local/expert_policy.json`.
- Choose **현재 배치를 프리셋으로 저장** to capture the active model, modules, PC ranges, individual expert positions, manual pins and limits. Applying that preset restores them. Reusing the active split in a later chat turn keeps subsequent edits.

The engine moves weights at safe execution boundaries and confirms the resulting placement.
SSD uses the original read-only model files. An unloaded worker, a stale engine PID or an incompatible layout cannot accept a placement update.

In distributed Qwen4Exp runs, the engine sends each result before copying weights for the next step.
Independent exchanges share a transfer round. Pinned experts and per-layer limits still apply.
The Flash Next NVFP4 stage copies eligible RAM weights into GPU staging buffers. With CPU-first swaps, the CPU computes the qualifying misses before promotion. CPU and GPU rounding can lead to different token choices.

Update the engine and manager on each participating PC, then reload the stages. Existing presets and model files need no conversion.

### Muse Glimmer 1.5 30B

The Muse adapter and tests are ported from [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0/src/models/museglimmer).
Build the integrated Windows engine with the following command.

```bat
build.bat --models qwen4exp+qwen35+gemma4+deepseek41+museglimmer --arch 120 --jobs 8 --target basalt
```

Place the [official NVFP4 pack](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt)
in its own directory under the configured models root, for example
`models/muse-glimmer-1.5-30b-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.basalt`.
To convert local Meta safetensors instead, use the following commands with the base and assistant directories.
Omit both `--drafter ASSISTANT` arguments for a base-only pack.

```bat
python tools/convert/convert.py --checkpoint BASE --drafter ASSISTANT --out OUTPUT.basalt
python tools/convert/convert.py --checkpoint BASE --drafter ASSISTANT --verify OUTPUT.basalt
```

The native loader reads the complete v2 pack in place. Its internal weight section cannot be opened as a standalone GGUF.
Existing GGUF reference models retain their own loading paths.

The pack supplies the tokenizer, Jinja template and vision tower. The optional embedded DFlash 2 drafter
defaults to its pack window (16 on the published assistant pack). Disable drafting in the model settings for plain decoding.
The available KV types are fp16, fp8, int8 and nvfp4. Reasoning effort accepts low, medium, high and xhigh.
For local image or video input, use base64 data URLs with the image_url or video_url content type.
Video requires compatible shared FFmpeg libraries (avformat, avcodec, avutil and swscale) on the engine PATH. On Windows the local config key
`ffmpeg_dir` may point to an absolute directory containing those DLLs. Only the Muse child process uses this setting.
Muse uses the local engine. There is no Muse TCP stage adapter.

Set `BASALT_MUSEGLIMMER_PACK` to the absolute pack path for the optional GPU tests. For an alternate verification build,
set `BASALAMA_TEST_ENGINE` to the absolute path of its basalt.exe. Run
`python -m pytest tests/test_basalama_museglimmer.py` for chat and loader coverage and
`ctest --test-dir BUILD_DIR -R "^museglimmer" --output-on-failure` after building the native tests with BUILD_TESTING enabled.

### Standalone chat

Build both `basalt` and `basalt-vision` from the same revision before using image attachments. Choose a compatible image module in execution settings and apply it. Basalama records the exact paths in `.local/mmproj-bindings.json`. Registration does not certify inference. Qwen supports CPU or CUDA image encoding. The supported Gemma 4 pooled tower uses CUDA. Sequential mode releases the encoder before loading the body. Resident mode keeps both loaded.

The default prompt formatter is unchanged. Choose **모델 내장 (GGUF)** to render the model's Jinja chat template. Qwen4Exp accepts automatic or fixed prefill chunks and a CPU expert worker count. CPU image threads are separate. Pause and TPS controls apply to the current local generation. A deferred settings change applies on the next request.

**Exact Continue** is a separate localhost Chat action. A compatible native engine may offer it after an explicit Stop from the same browser tab, for solo text with temperature set to 0, other sampling fields unset, speculation off, and no web search, math tools or attachments. It uses the same live model state instead of submitting a new prompt. The one-shot action expires after five minutes and cannot be reused after a page reload, model switch, history edit or loss of the native checkpoint. The ordinary Continue action still submits a new prompt. Exact Continue is not exposed through the OpenAI API.

During a supported generation with those same settings, localhost Chat can offer **추론에 추가** in the originating tab when the native engine reports readiness. It inserts only the typed text into the current inference (up to 4 KiB and 128 tokens), not a new chat message or added instruction. The UI distinguishes queued, applied, partially committed, rejected and unconfirmed input. Once tokens from an edit commit, the original Exact Continue checkpoint is no longer available for that response. The OpenAI API does not expose this control.

#### Native two-PC test in Manager (opt-in)

**Integrated worker.** On the rear PC, place its config in `.local/native_worker.json` (or pass `--native-worker-config`). The normal app owns the private authenticated listener, and closes it when the app exits. Set `host` to the rear's private address, `front_host` to the one allowed front address, and `port` to a dedicated inference port. With only these fields the worker is connection-only. A local operator can opt into loading a locally configured model at app startup with `load_model_on_start: true`. Alternatively, setting `allow_prepare: true` on **both** PCs lets Chat request preparation from a saved preset. The rear accepts only the exact model, cut and context pinned in its local config; peers cannot supply a path, command, or override. Readiness checks never load a model. The front reads its settings from `.local/native_front.json` or the existing CLI flag. Both apps accept the inference-only key in `BASALAMA_STAGE_KEY` or their local `.local/native_stage.key` file. Keep this file out of Git and accessible only to the local operator. PC telemetry is unchanged.

**Connection only.** Use the existing configured private IPv4 endpoint and the same process-local `BASALAMA_STAGE_KEY` on both PCs (32–128 UTF-8 bytes). The key stays out of JSON. Do not start a second listener on an occupied port. These commands are for an authorized private LAN session. They do not discover peers or launch remote processes.

- A worker with no model uses `python -m basalama.stage_link worker worker.json`. Its local JSON contains only `host` (its own private bind IP), `port`, and `front_host` (the one allowed front IP). It accepts a signed link check and rejects model operations. It cannot load models. A current model-serving worker already implements the same check.
- The front uses `python -m basalama.stage_link probe front.json` with only `host` (the configured worker IP) and `port`. The same two fields suffice for the Manager's `--native-split-config` in connection-only mode. The Manager's **작업기 연결 확인** button also works with a full configuration. It accepts no address from the browser.
- The probe uses one short-lived connection, the existing per-connection nonce, message counter and HMAC, plus a fresh client challenge echoed in the signed response. It never opens a model session. Exit 0 means a compatible authenticated response. Both `model_not_ready` and `connected` pass this check. A ready adapter does not guarantee a matching model, free lease or completed generation.
- `authentication_failed` indicates a bad reply MAC. A worker drops a bad request MAC silently, so an unexplained close yields `authentication_unconfirmed`. `version_mismatch` means the signed reply echoed the challenge with a different protocol version. Older workers may return `unsupported_probe`; the existing v1 describe/open path still works.

**Model check and generation.** The Manager's registered HTTP workers are separate from native split decoding. On the front PC, start `basalama_app.py` with `--native-split-config` pointing to a local JSON file, for example:

```json
{"model":"YOUR_CATALOG_MODEL_ID","host":"192.168.1.20","port":19549,"cut":32,"context":512}
```

Use the same `BASALAMA_STAGE_KEY` on both processes (a random secret of 32–128 bytes; never put it in the JSON). The rear must already be serving the authenticated native protocol with the corresponding full model, partition and context. The model ID used at the protocol level is the same sampled-GGUF fingerprint as the native-stage client. The front uses a catalog Qwen4Exp GGUF with compatible Engram. Its standalone model must be unloaded before starting this test.

Open Manager on `127.0.0.1` to check the rear's reported readiness or run a single greedy text prompt (maximum 128 new tokens). Only generation exercises both stages. The panel does not start a remote process. Frames are authenticated but not encrypted; use a trusted private LAN.

Ordinary Chat can also select a compatible saved two-PC preset on the front PC. Its model, layer cut, context capacity, and rear PC must match the configured native worker. Chat supports streaming text and optional sampling. A compatible rear stage accepts temperature, top-k, top-p, min-p, seed, repetition, presence, frequency and DRY penalties. Older stages reject unsupported sampling requests. Qwen4Exp negotiates a prefill window across the active stages. Other adapters use one prompt row per step. Flash Next uses its template's low, medium, and xhigh reasoning effort; other supported Qwen paths currently offer on/off only. This is a prompt instruction, not a reasoning token limit. Attachments and exact continuation are not supported on this route. An unavailable worker gives an error instead of falling back to local execution. The loopback API lists eligible saved-preset/ IDs for generation. A split chat prepares its stages on demand. DeepSeek 1214 supports two contiguous FP16 KV stages at any boundary from 1 to 39 covered by their local GGUF files. Managed peers verify both sources when preparing a preset. A fixed configuration still requires explicit `stage_pair` digests. See [DeepSeek split verification](docs/basalama-deepseek-verification.md). Multi-segment and remote-first plans require Qwen4Exp.

The front can select compatible Qwen4Exp Engram assets. Each PC can apply a compatible rank asset when preparing a stage. Distributed MTP and DFlash remain disabled. Manager can query measured expert activity and capture local Qwen4Exp placement order as a rank hint for a later load. Live manual moves and slot edits remain unavailable.

#### Local sampling, cache & FP8 KV notes

Local text requests can include `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `dry_multiplier`, `dry_base`, and `dry_allowed_length` (64-token penalty window; zero multiplier disables DRY). Rebuild both ends of a distributed split before enabling DRY.

Named RAM KV cache snapshots are supported for loaded standalone models (snapshots can be evicted under pressure and are cleared on unload; the first named save enables a RAM tier with a default 1 GiB budget when no explicit RAM tier is set).

Dense Gemma 4 can carry FP8 KV through the distributed startup contract when the preset and both native configurations explicitly agree. Existing FP16 settings are unchanged; the stage rejects mismatched cache modes, and other distributed architectures stay FP16. This contract has synthetic test coverage, not a two-GPU FP8 benchmark.

---

## CLI Usage

```cmd
:: Initialize standalone ./models and ./models/attachments/* folders
basalama.bat init --use-default

:: Browse and download models or modules directly from Hugging Face
basalama.bat download --presets
basalama.bat download --repo <org/repo> --list
basalama.bat download --repo <org/repo> --file <file.gguf> --model-id <model-id> --all-shards
basalama.bat download --repo <org/repo> --file <mmproj.gguf> --kind mmproj

:: List discovered models (including NTFS junctions and mismatched folder/file names)
basalama.bat list

:: Override modules directory for a single run
basalama.bat --modules-dir "E:\shared_modules" inspect qwen4_35b_nvfp4

:: Inspect a model's metadata and module compatibility (engram, mmproj, mtp, rank)
basalama.bat inspect qwen4_35b_nvfp4

:: Validate a model + module selection without GPU
basalama.bat validate --model qwen4_35b_nvfp4 --engram Qwen4-35B-A3B-engram-Q8_0.gguf

:: Run generation with explicit model ID and engram module
basalama.bat generate --model qwen4_35b_nvfp4 --engram Qwen4-35B-A3B-engram-Q8_0.gguf --prompt "Hello!" --max-new 32

:: Run token-ID generation via --serve (READY -> GEN -> T -> DONE -> QUIT)
basalama.bat generate --model qwen4_35b_nvfp4 --engram Qwen4-35B-A3B-engram-Q8_0.gguf --tokens-file <tokens-file> --max-new 32 --kv fp16 --max-context 16384
```

---

## Windows Git Batch Scripts

Both scripts anchor their working directory (`cd /d "%~dp0"`), support spaces and Korean paths (UTF-8), support double-click execution, and return clear exit codes.

### `git-push.bat`
- Displays target remote/branch, staged, modified, untracked files, and unpushed commits.
- Never runs `git add -A` or `--force`. Automatically stages safe new (untracked) files while skipping forbidden ones; use `--no-untracked` to skip new files or `--add <file>` to pick specific files.
- Blocks forbidden files (weights, binaries, caches, `.local/`, `.agents/`, `graphify-out/`, credentials, files > 20 MiB) even if already staged or present in unpushed commits.

```cmd
git-push.bat --preview
git-push.bat "commit message"
git-push.bat --no-untracked "commit tracked changes only"
git-push.bat --add path\to\new_file.py "add specific file"
```

### `git-update.bat`
- Fetches `origin` and allows **fast-forward only** (`git merge --ff-only`).
- Preserves all local edits, untracked files, and diverged commits (never runs `reset`, `clean`, `stash`, or `checkout -f`).
- Automatically rebuilds `bin\basalt.exe` when C++/CUDA/CMake sources change (pass `--no-build` to skip, or `--build` to force a rebuild).

```cmd
git-update.bat --preview
git-update.bat
git-update.bat --no-build
```

---

## Running Tests

```cmd
:: CPU-only catalog, modules_dir, NTFS junction/cycle safety, and module validation tests
python -m unittest discover -s tests -p "test_basalama_*.py" -v

:: Two-clone local bare remote tests for git-push.bat and git-update.bat
python -m unittest discover -s tests -p "test_git_bats.py" -v
```
