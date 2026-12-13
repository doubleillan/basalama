# basalama Model Support Matrix

This table separates **Discovery** (catalog/header inspection), **Load** (reference loader + Basalt engine), **Generate** (live GPU output verified), and **Module Attachment** (`engram`, `mmproj`, `mtp`/`dflash`, `rank`).

| Model ID | Arch | Quant / Layout | Discovery | Load | Generate | Modules / Notes |
|---|---|---|---|---|---|---|
| `qwen4_35b_nvfp4` | `qwen4exp` | NVFP4 MoE (40L, 256E, PLE) | **Verified** | **Verified** (RAM ref) | **Verified** (RTX 5090, 312–329 tok/s, A/B parity, `--serve`, `--prompt`, OpenAI streaming & cancel) | `engram` verified; `mmproj` binding checked; `rank` `.prof` supported |
| `qwen3.8_27b_nvfp4` | `qwen35` | NVFP4 Dense (64L) | **Verified** | **Verified** (direct GGUF ref + GPU `nvfp4p::from_blocks`) | **Verified** (RTX 5090: `"Hello from Qwen35!"`, 37.43 tok/s, zero disk copy) | `mmproj` binding checked |
| `qwen3.8-flash-next-nvfp4` | `qwen4exp` | NVFP4 MoE (48L, 512E, NTFS junction) | **Verified** | Passes `illama.*` meta filter, dynamic RAM map, 48x512 profile & `hc8` | **Blocked on GDN/QSA quant**: `native dense: no supported GDN/QSA matrices in supplied shards` (GGUF stores BF16 GDN/QSA vs Basalt Q8_0/Q6_K) | `qwen3.8-flash-next-ple-fp8.gguf` & `qfn.bin` verified compatible |
| `gemma4-12b-nvfp4` | `gemma4` | NVFP4 MLP + FP8 Attn (48L) | **Verified** | Passes `gemma4` SentencePiece tokenizer, `illama_reference`, normalized KV meta & GPU `NVFP4_PLANES` hook | **Blocked on head/attn scale**: tied `output.weight` absent & `attn_*` uses `F8_E4M3_RAW` (type 43) per-row scales vs Basalt `F8_E4M3` (type 44) per-tensor scale | `mmproj` binding checked |
| `qwen3.8_27b_hrt_multilingual` | `qwen35` | Q4_K Dense (65L) | **Verified** | Reaches `basalt qwen35` `plan_load` | **Blocked on quant**: `token_embd.weight` quant unsupported by `qwen35` | Excluded (Q4) |
| `qwen4_35b_q4` / `qwen3.8-flash-next-iq3_s` | `qwen4exp` | Q4_K_XL / IQ3_S MoE | **Verified** | Non-NVFP4 expert layout not yet implemented in `basalt-gguf:` | Excluded (IQ3/Q4) | `engram` header verified |

## Notes
- **LoRA**: Basalt 0.7.3 C++ engine does not include a runtime LoRA adapter loader.
- **Multi-PC Stage Splitting**: Verified via **single-PC loopback simulation** (`tests/test_basalama_phase2_4.py`). Physical multi-PC verification requires two networked hosts running `basalama_worker.py`.
