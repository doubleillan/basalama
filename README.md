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
