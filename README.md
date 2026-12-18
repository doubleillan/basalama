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

Ordinary Chat can also select a compatible saved two-PC preset on the front PC. Its model, layer cut, context capacity, and rear PC must match the configured native worker. Chat can lower its context budget below the preset capacity, and streams greedy text. Flash Next uses its template's low, medium, and xhigh reasoning effort; other supported Qwen paths currently offer on/off only. This is a prompt instruction, not a reasoning token limit. Attachments and exact continuation are not supported on this route. An unavailable worker gives an error instead of falling back to local execution. The separate OpenAI-compatible API does not expose these preset IDs.

The shared chat settings allow compatible front-owned Qwen4Exp Engram and expert rank assets. These selections affect only the front engine; the rear's cache placement is independent. Distributed MTP and DFlash remain disabled. A CPU reference test for speculative windows and a private Qwen rear sampling parser are not end-to-end features: MTP still needs native tentative KV and recurrent-state rollback on both stages, and sampling needs signed forwarding plus GPU verification.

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
