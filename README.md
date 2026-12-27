# basalama

`basalama` is an independent local LLM inference project built on top of **Basalt 0.7.3** (preserving its native Blackwell CUDA inference performance and model-adapter architecture) while incrementally porting `illama`'s model/module folder layout and user workflows.

> **Attribution & Licenses**: This project is derived from [Basalt](docs/UPSTREAM_BASALT_README.md) (`0.7.3`). Original copyright notices and third-party licenses are preserved in [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

---

## Key Features (Phase 1)

- **Native Basalt Engine + Reference Loader**: Runs unmodified GGUF weights and external Engram (PLE) tables read-only via anonymous Windows RAM mappings (`basalt-ram:`) and temporary `.basalt` manifests in `.local/cache/`.
- **illama `models/` & Separate Modules Folder Support**:
  - One visible folder under `models/` = one model ID (even when folder name and `.gguf` filename differ).
  - Follows NTFS junctions safely while preventing duplicate visits and directory cycles.
  - Supports configuring a **custom modules (attachments) directory** independently of `models/` (`--modules-dir`, `BASALAMA_MODULES_DIR`, or `basalama.bat config set --modules-dir ...`).
  - Separates body models from optional modules (`engram`, `mmproj`, `mtp`, `dflash`, `dspark`, `rank`) and validates compatibility from GGUF headers / explicit bindings (never auto-binding by filename alone).
- **Portable One-Click Build & Safe Git Scripts**: `build.bat`, `basalama.bat`, `git-push.bat`, and `git-update.bat` work on any Windows PC after cloning from Git.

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

### 3. Configure Models & Modules Folder Paths (Per-PC, Git-Excluded)

Use `basalama.bat config` to save your local paths into `.local/local_config.json` (excluded from Git):

```cmd
:: Set both models folder and a separate modules (attachments) folder
basalama.bat config set --models-dir "D:\AI\models" --modules-dir "D:\AI\modules"

:: Or set only models folder (modules folder defaults to <models_dir>\attachments)
basalama.bat config set --models-dir "D:\AI\models"

:: Reset modules folder back to default (<models_dir>\attachments)
basalama.bat config set --reset-modules-dir

:: Check resolved paths and sources
basalama.bat config show
```

**Resolution priority**:
- **Models dir**: `--models-dir` CLI arg → `BASALAMA_MODELS_DIR` env → `.local/local_config.json` (`models_dir`) → `./models`
- **Modules dir**: `--modules-dir` CLI arg → `BASALAMA_MODULES_DIR` env → `.local/local_config.json` (`modules_dir`) → `<models_dir>/attachments`

Original weight files are treated strictly **read-only**. All temporary manifests and header caches are written under `.local/cache/`.

---

## Unified Web GUI & OpenAI Loopback API (illama-compatible)

Launch the unified web GUI (ported from `illama`'s chat UI + basalama's `/manager/` model/module/folder settings UI) and the loopback OpenAI-compatible API server:

```cmd
:: Double-click or run from terminal (opens http://127.0.0.1:8100/)
basalama-gui.bat

:: Custom ports or headless mode
basalama-gui.bat --no-browser --port 8100 --api-port 19543
```

- **Chat GUI**: `http://127.0.0.1:8100/` (streaming, `<think>` reasoning display, Continue, KaTeX math, chat history stored separately in `.local/chat_data`)
- **Model & Module Manager**: `http://127.0.0.1:8100/manager/` (configure `models_dir` and `modules_dir`, inspect/select `engram`/`mmproj`/`mtp`/`rank` modules, load/unload/cancel)
- **OpenAI Loopback API**: `http://127.0.0.1:19543/v1` (`/health`, `/v1/models`, `/v1/chat/completions` with streaming SSE & mid-stream cancellation via `STOP`)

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

On localhost, **illama 기록 가져오기** lists records in `ILLAMA_CHAT_DATA` or the sibling `LLM/ollama_mobile_data` folder. Select a record to copy its messages and available attachments to a fresh local chat ID. The importer never opens the source for writing. Model aliases are read from `connection-data/model-aliases.json` next to the models directory.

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

#### Local compatibility API

A loaded standalone model supports POST /v1/illama/count_tokens with model and messages. POST /v1/illama/cache accepts a drop_ids array and returns the current named RAM snapshots. Supply illama_ram_cache with an id on a chat request to retain a snapshot, optionally with limit_bytes, owner and actor. Native token, image and model compatibility checks determine actual reuse. Names label snapshots and allow eviction. The first named save enables a RAM tier with a default 1 GiB budget if the model has no explicit RAM tier. Snapshots can be evicted under pressure, and disappear on unload. The active conversation remains independent of the named RAM list.

Local text requests can include presence_penalty, frequency_penalty, repeat_penalty, dry_multiplier, dry_base and dry_allowed_length. The penalty window is 64 tokens. A zero multiplier disables DRY. An older executable cannot honor DRY. Rebuild both ends of a split before enabling it.

One-shot raw output capture requires a locally prepared .local/native-output-capture/arm.json containing nonce (16–128 characters), expires_at (Unix seconds) and optional max_tokens. Submit the matching nonce as illama_capture_output on one local request. The capture directory holds sensitive generated output. No capture occurs by default.

Dense Gemma 4 can now carry FP8 KV through the distributed startup contract when the preset and both native configurations explicitly agree. Existing FP16 settings are unchanged; the stage rejects mismatched cache modes, and other distributed architectures stay FP16. This contract has synthetic test coverage, not a two-GPU FP8 benchmark.

---

## CLI Usage

```cmd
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
- Never runs `git add -A` or `--force`. Untracked files must be explicitly selected (`--add <file>` or interactive prompt).
- Blocks forbidden files (weights, binaries, caches, `.local/`, credentials, files > 20 MiB) even if already staged.

```cmd
git-push.bat --preview
git-push.bat "commit message"
git-push.bat --add path\to\new_file.py "add new feature"
```

### `git-update.bat`
- Fetches `origin` and allows **fast-forward only** (`git merge --ff-only`).
- Preserves all local edits, untracked files, and diverged commits (never runs `reset`, `clean`, `stash`, or `checkout -f`).
- Reports whether C++/CUDA/CMake sources changed and whether rebuilding `bin\basalt.exe` is required.

```cmd
git-update.bat --preview
git-update.bat
```

---

## Running Tests

```cmd
:: CPU-only catalog, modules_dir, NTFS junction/cycle safety, and module validation tests
python -m unittest discover -s tests -p "test_basalama_*.py" -v

:: Two-clone local bare remote tests for git-push.bat and git-update.bat
python -m unittest discover -s tests -p "test_git_bats.py" -v
```

---

## Roadmap (Post-Phase 1)

1. Connect a second model with a different quantization/adapter path without modifying common decode loops.
2. Port presets/samplers, OpenAI-compatible API, chat UI, streaming/cancel/slot cache restore, Continue, live input, pause, TPS control, and thinking controls.
3. Modular support for vision (`mmproj`), LoRA, MTP, DFlash, and lookup speculative decoding (individually toggleable and benchmarked against off-path baseline).
4. Expert placement/ranks, VRAM/RAM/SSD tier management, and multi-PC stage splitting with real multi-host verification.
