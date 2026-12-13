# basalama Model Support Matrix

This table separates **Discovery** (catalog/header inspection), **Load** (reference loader + Basalt engine), **Generate** (live GPU output verified), and **Module Attachment** (`engram`, `mmproj`, `mtp`/`dflash`, `rank`).

| Model ID | Arch | Quant / Layout | Discovery | Load | Generate | Modules / Notes |
|---|---|---|---|---|---|---|
| `qwen4_35b_nvfp4` | `qwen4exp` | NVFP4 MoE (40L, 256E, PLE) | **Verified** | **Verified** (RAM ref) | **Verified** (RTX 5090, 312–329 tok/s, A/B parity, `--serve`, `--prompt`, OpenAI streaming & cancel) | `engram` verified; `mmproj` binding checked; `rank` `.prof` supported |
| `qwen3.8_27b_nvfp4` | `qwen35` | NVFP4 Dense (64L) | **Verified** | **Verified** (direct GGUF ref + GPU `nvfp4p::from_blocks`) | **Verified** (RTX 5090: `"Hello from Qwen35!"`, 37.43 tok/s, zero disk copy) | `mmproj` binding checked |
| `gemma4-12b-nvfp4` | `gemma4` | NVFP4 MLP + FP8 Attn (48L) | **Verified** | **Verified** (`basalt-ram:` tied FP8 head + per-tensor FP8 attn + GPU `nvfp4p::from_blocks`) | **Verified** (RTX 5090: `"The capital of France is Paris."`, **174.60 tok/s**, 5.73 ms/tok, zero disk copy) | `mmproj` binding checked; SentencePiece respell + Gemma 4 turn template verified |
| `gemma4-26b-nvfp4` | `gemma4` | NVFP4 MoE (30L, 128E) + BF16 Attn | **Verified** | **Verified** (`basalt-ram:` tied FP8 head + FP8 attn/MLP + folded router + NVFP4 expert arena) | **Verified** (RTX 5090: `"The capital of France is Paris."`, **177.42 tok/s**, 5.64 ms/tok, zero disk copy) | `gemma4-30x128.prof` auto-attached; zero disk copy |
| `qwen3.8-flash-next-nvfp4` | `qwen4exp` | NVFP4 MoE (48L, 512E, NTFS junction) | **Verified** | **Passes all weight/PLE loaders** (`dense_i8` 2798 MiB, `head_i8` 636 MB, `hc8` 659 MiB, FP8 PLE 320M rows) | **Blocked on host RAM ceiling**: `experts need 63.3 GiB of RAM, 20.2 GiB can be pinned` (`basalt-gguf:` currently uses `ArenaExpertSource` instead of on-demand mmap streaming) | `qwen3.8-flash-next-ple-fp8.gguf` (`I8` FP8) & `qfn.bin` verified |
| `qwen3.8_27b_hrt_multilingual` | `qwen35` | Q4_K Dense (65L) | **Verified** | Reaches `basalt qwen35` `plan_load` | Non-NVFP4 (deferred) | — |
| `qwen4_35b_q4` / `qwen3.8-flash-next-iq3_s` | `qwen4exp` | Q4_K_XL / IQ3_S MoE | **Verified** | Non-NVFP4 expert layout not yet implemented in `basalt-gguf:` | Non-NVFP4 (deferred) | `engram` header verified |
| `gemma4-12b-q4` / `gemma4-31b` | `gemma4` | Q4/Q8 | **Verified** | Non-BF16 embedding / non-FP8 weights | Non-NVFP4 (deferred) | — |
| `gemma4-e2b-q4` | `gemma4` | E2B (PLE) | **Verified** | Unsupported geometry in Basalt 0.7.3 | Unsupported by Basalt 0.7.3 | Basalt 0.7.3 supports Gemma 4 12B/26B/31B only |

## Notes
- **Separate K/V KV Cache Settings**: Chat UI & controller expose `kv-cache` (K) and `kv-cache-v` (V) separately, resolving valid combinations to Basalt's `--kv` flag (`fp16`, `int8`, `q4_0`, `nvfp4`, `k8v4`, `k8v5`, `fp8`).
- **LoRA**: Basalt 0.7.3 C++ engine does not include a runtime LoRA adapter loader.
- **Multi-PC Stage Splitting**: Verified via **single-PC loopback simulation** (`tests/test_basalama_phase2_4.py`). Physical multi-PC verification requires two networked hosts running `basalama_worker.py`.
