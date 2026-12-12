# basalama

`basalama` is an independent local LLM inference project built on top of **Basalt 0.7.3** (preserving its native Blackwell CUDA inference performance and model-adapter architecture) while incrementally porting `illama`'s model/module folder layout and user workflows.

> **Attribution & Licenses**: This project is derived from [Basalt](docs/UPSTREAM_BASALT_README.md) (`0.7.3`). Original copyright notices and third-party licenses are preserved in [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

---

## Key Features (Phase 1)

- **Native Basalt Engine + Reference Loader**: Runs unmodified GGUF weights and external Engram (PLE) tables read-only via anonymous Windows RAM mappings (`basalt-ram:`) and temporary `.basalt` manifests in `.local/cache/`.
- **illama `models/` Layout Preservation**:
  - One visible folder under `models/` = one model ID (even when folder name and `.gguf` filename differ).
  - Follows NTFS junctions safely while preventing duplicate visits and directory cycles.
  - Excludes `.registry`, `attachments`, `archive`, `source`, `original`, and intermediate conversion files from chat model registration.
  - Separates body models from optional modules (`attachments/engram`, `mmproj`, `mtp`, `dflash`, `dspark`, `rank`) and validates compatibility from GGUF headers / explicit bindings (never auto-binding by filename alone).
- **Safe Windows Git Batch Scripts**: `git-push.bat` and `git-update.bat` with preview mode, forbidden-file blocking, fast-forward-only updates, and zero-destruction guarantees.

---

## Requirements & Build (Windows x64)

- NVIDIA Blackwell GPU (`sm_120`, e.g., RTX 5090) with CUDA Toolkit 13.0+ (tested with CUDA 13.2)
- Visual Studio 2022 (MSVC 19.41+, Ninja included)
- CMake 3.24+
- Python 3.11+ (`pip install -r requirements.txt` if using Basalt's Python server/tools)

### Reproducible Build

From the repository root:

```cmd
scripts\build_windows.cmd
```

This runs:
```cmd
cmake -S . -B build\qwen4exp-release -G Ninja -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build\qwen4exp-release --target basalt -j 8
```

Output executable: `bin\basalt.exe` (Git-ignored). To build all built-in Basalt models instead of `qwen4exp` only:

```cmd
scripts\build_windows.cmd build\all-release all 120
```

---

## Model Root Configuration

Model root resolution order:
1. CLI argument: `--models-dir <path>`
2. Environment variable: `BASALAMA_MODELS_DIR`
3. Git-excluded local config: `.local/local_config.json` (`"models_dir": "..."`)
4. Project default: `./models`

Example `.local/local_config.json` (never committed to Git):

```json
{
  "models_dir": "<path-to-existing-models-directory>",
  "readonly_mmproj_bindings": "<optional-path-to-mmproj-bindings.json>",
  "cache_dir": ".local/cache"
}
```

Original weight files are treated strictly **read-only**. All temporary manifests and header caches are written under `.local/cache/`.

---

## CLI Usage

```cmd
:: List discovered models (including NTFS junctions and mismatched folder/file names)
python basalama.py list

:: Inspect a model's metadata and module compatibility (engram, mmproj, mtp, rank)
python basalama.py inspect qwen4_35b_nvfp4

:: Validate a model + module selection without GPU
python basalama.py validate --model qwen4_35b_nvfp4 --engram Qwen4-35B-A3B-engram-Q8_0.gguf

:: Run generation with explicit model ID and engram module
python basalama.py generate --model qwen4_35b_nvfp4 --engram Qwen4-35B-A3B-engram-Q8_0.gguf --prompt "Hello!" --max-new 32

:: Run token-ID generation via --serve (READY -> GEN -> T -> DONE -> QUIT)
python basalama.py generate --model qwen4_35b_nvfp4 --engram Qwen4-35B-A3B-engram-Q8_0.gguf --tokens-file <tokens-file> --max-new 32 --kv fp16 --max-context 16384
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
:: CPU-only catalog, NTFS junction/cycle safety, and module validation tests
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
