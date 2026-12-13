# basalama Model Support Matrix

This table separates **Discovery** (catalog/header inspection), **Load** (reference loader + Basalt engine), **Generate** (live GPU output verified), and **Module Attachment** (`engram`, `mmproj`, `mtp`/`dflash`, `rank`).

| Model ID | Arch | Quant / Layout | Discovery | Load | Generate | Modules / Notes |
|---|---|---|---|---|---|---|
| `qwen4_35b_nvfp4` | `qwen4exp` | NVFP4 MoE (40L, 256E, PLE) | **Verified** | **Verified** (RAM ref) | **Verified** (RTX 5090, A/B parity, `--serve`, `--prompt`, OpenAI streaming & cancel) | `engram` verified; `mmproj` binding checked; `rank` `.prof` supported |
| `qwen3.8_27b_nvfp4` | `qwen35` | NVFP4 Dense (64L) | **Verified** | Reaches `basalt qwen35` `plan_load` via `illama_reference` | **Blocked on format**: `blk.0.ffn_gate.weight` is GGML-block NVFP4; Basalt 0.7.3 `qwen35` requires planar `NVFP4_PLANES` | Needs in-RAM GGML-block -> `NVFP4_PLANES` unpacker (no decode-loop change) |
| `qwen3.8_27b_hrt_multilingual` | `qwen35` | Q4_K Dense (65L) | **Verified** | Reaches `basalt qwen35` `plan_load` via `illama_reference` | **Blocked on format**: `token_embd.weight` type mismatch for Basalt `qwen35` | Needs compatible embedding quant or in-RAM unpack |
| `qwen4_35b_q4` | `qwen4exp` | Q4_K_XL MoE (mismatched filename) | **Verified** | Requires non-NVFP4 expert arena support | Not yet verified | `engram` header verified |
| `qwen3.8-flash-next-nvfp4` | `qwen4exp` | NVFP4 MoE (48L, 512E, NTFS junction) | **Verified** | Compatible with `qwen4exp` ref loader | Not yet verified (requires `qwen3.8-flash-next` PLE table) | `rank` (`qfn.bin`) verified |
| `gemma4-12b-nvfp4` / `gemma4-26b-nvfp4` | `gemma4` | NVFP4 Dense / MoE | **Verified** | Compiled into multi-arch `basalt.exe` (`gemma4` adapter) | Pending `gemma4` `illama_reference` section mapper | `mmproj` binding checked |

## Notes
- **LoRA**: Basalt 0.7.3 C++ engine does not include a runtime LoRA adapter loader; LoRA selection is explicitly reported as unsupported rather than silently ignored.
- **Multi-PC Stage Splitting**: Protocol, contiguous stage validation, KV state signature check, and disconnect/reconnect recovery are verified via **single-PC loopback simulation** (`tests/test_basalama_phase2_4.py`). Physical multi-PC verification requires two networked hosts running `basalama_worker.py`.
