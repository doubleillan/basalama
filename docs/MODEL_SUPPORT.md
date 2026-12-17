# basalama Model Support Matrix

This table separates **Discovery** (catalog/header inspection), **Load** (reference loader + Basalt engine), **Generate** (live GPU output verified), and **Module Attachment** (`engram`, `mmproj`, `mtp`/`dflash`, `rank`).

| Model ID | Arch | Quant / Layout | Discovery | Load | Generate (RTX 5090 Live) | Modules / Notes |
|---|---|---|---|---|---|---|
| `qwen4_35b_nvfp4` | `qwen4exp` | NVFP4 MoE (40L, 256E, PLE) | **Verified** | **Verified** (RAM ref) | **Verified** (312–329 tok/s, A/B parity 0 diffs, `--serve`, `--prompt`, OpenAI streaming & cancel) | `engram` verified; `mmproj` binding checked; `rank` `.prof` supported |
| `qwen4_35b_q4` | `qwen4exp` | UD-Q4_K_XL MoE (40L, 256E, PLE) | **Verified** | **Verified** (native GGUF experts) | **Verified** (`"The capital of France is Paris."`, **225.81 tok/s**, 4.43 ms/tok) | `engram` Q8_0 verified; zero re-quantization |
| `qwen3.8-flash-next-nvfp4` | `qwen4exp` | NVFP4 MoE (48L, 512E, NTFS junction) | **Verified** | **Verified** (`dense_i8` + `head_i8` + FP8 PLE + streaming GGUF mmap + auto RAM release on READY) | **Verified** (`"The capital of France is Paris."`, **2.25 tok/s** cold SSD streaming on 32 GB RAM: 25.0 GiB VRAM + 38.3 GiB SSD) | `qwen3.8-flash-next-ple-fp8.gguf` (`I8` FP8) & `qfn.bin` verified |
| `qwen3.8-flash-next-iq3_s` | `qwen4exp` | IQ3_S / IQ4_XS MoE (48L, 512E) | **Verified** | **Verified** (native GGUF streaming mmap + FP8 PLE) | **Verified** (`"The capital of France is Paris."`, **4.07 tok/s** SSD streaming on 32 GB RAM) | `qwen3.8-flash-next-ple-fp8.gguf` verified; zero re-quantization |
| `qwen3.8_27b_nvfp4` | `qwen35` | NVFP4 Dense (64L) | **Verified** | **Verified** (direct GGUF ref + GPU `nvfp4p::from_blocks`) | **Verified** (`"Hello from Qwen35!"`, **37.43 tok/s**, zero disk copy) | `mmproj` binding checked |
| `qwen3.8_27b_hrt_multilingual` | `qwen35` | IQ4_NL / Q5_K / Q6_K Dense (64L + MTP) | **Verified** | **Verified** (native MMQ + `iq_embed_rows` + GPU BF16 `ssm_alpha/beta`, 0 B RAM map) | **Verified** (`"The capital of France is Paris."`, **64.22 tok/s**, 15.57 ms/tok) | Embedded `blk.64.nextn` auto-trimmed; zero re-quantization |
| `gemma4-12b-nvfp4` | `gemma4` | NVFP4 MLP + FP8 Attn (48L) | **Verified** | **Verified** (`basalt-ram:` tied FP8 head + per-tensor FP8 attn + GPU `nvfp4p::from_blocks`) | **Verified** (`"The capital of France is Paris."`, **174.60 tok/s**, 5.73 ms/tok) | Gemma 4 SentencePiece respell + turn template + `<\|channel>thought` splitter |
| `gemma4-12b-q4` | `gemma4` | Q4_K / Q5_K / Q6_K Dense (48L) | **Verified** | **Verified** (native `native_mmvq` + `iq_embed_rows`, 0 B RAM map) | **Verified** (`"The capital of France is Paris."`, **141.03 tok/s**, 7.09 ms/tok) | Zero re-quantization, zero VRAM bloat |
| `gemma4-26b-nvfp4` | `gemma4` | NVFP4 MoE (30L, 128E) + BF16 Attn | **Verified** | **Verified** (`basalt-ram:` tied FP8 head + FP8 attn/MLP + folded router + NVFP4 expert arena) | **Verified** (`"The capital of France is Paris."`, **177.42 tok/s**, 5.64 ms/tok) | `gemma4-30x128.prof` auto-attached; zero disk copy |
| `gemma4-31b` | `gemma4` | Q4_K / Q6_K Dense (60L) | **Verified** | **Verified** (native `native_mmvq` + `iq_embed_rows`, 0 B RAM map) | **Verified** (`"The capital of France is Paris."`, **78.01 tok/s**, 12.82 ms/tok) | Zero re-quantization, zero VRAM bloat |
| `gemma4-e2b-q4` | `gemma4` | E2B (PLE) | **Verified** | Unsupported geometry in Basalt 0.7.3 | Unsupported by Basalt 0.7.3 | Basalt 0.7.3 supports Gemma 4 12B/26B/31B only |
| DeepSeek V4.1 Flash 1214 | `deepseek41` | IQ1_M sliced GGUF (40L, 384E, disk Engram) | Cut-20 header and load-plan checks; cut-31 CPU wire checks | Stage adapters in source; native GPU load unverified | **Unverified** | Front-only disk Engram, rear-only output head; cut-31 replica [release gate](basalama-deepseek-verification.md) |

## Notes
- **Separate K/V KV Cache Settings**: Chat UI & controller expose `kv-cache` (K) and `kv-cache-v` (V) separately, resolving valid combinations to Basalt's `--kv` flag (`fp16`, `int8`, `q4_0`, `nvfp4`, `k8v4`, `k8v5`, `fp8`).
- **Expert rank selection**: The GUI and CLI accept compatible Basalt `.prof`, illama `STRP` and `int32` pair ranks. The latter two use a cached rank-only `.prof`; the source file, pair order and model weights are unchanged. A selected profile is used in place of the bundled default.
- **Generation metrics**: The Basalt `DONE` frame supplies engine-side prefill/decode timing and speculative proposals/acceptances to the chat UI and both response formats. An engine-level draft count is not proof that an external MTP or DFlash module selected in the GUI was attached.
- **Zero NVFP4 Impact**: All GGML native paths (`qwen4exp`, `qwen35`, `gemma4`) branch cleanly on tensor type and leave existing NVFP4/FP8 CUDA kernels and decode graphs untouched.
- **LoRA**: Basalt 0.7.3 C++ engine does not include a runtime LoRA adapter loader.
- **Multi-PC Stage Splitting**: The Manager's native authenticated stage worker executes model layers; the separate `basalama_worker.py` is only a simulator. Qwen 4 35B NVFP4 has a real two-PC smoke result. Dense Gemma 4 and Qwen 35 candidates have one-PC two-process GPU parity for tested variants, not two-PC acceptance. DeepSeek 1214 is not yet GPU-verified. A connected worker is not an inference-ready stage.
- **Expert activity monitor**: Engines advertising the detailed lookup table publish per-layer decode lookup counts and current residency over the persistent serve protocol. Basalama accumulates the samples per engine process, independently of when the UI is opened. Qwen4exp implements the capability; other adapters and old engine builds stay explicitly unsupported. Decode lookups are not accepted-token counts and do not measure prompt routing, historical tier hit rates, or remote PC execution.

### Qwen4Exp expert prediction experiments

The RAM-cache experiment warms up to four RAM-resident experts for the next
layer and adjusts its budget using actual routed CPU demand. Disabled, the engine
keeps its original single-hint warm-up.

The single-GPU VRAM experiment stages fixed-layout RAM blobs only while a draft
is already running. There is no scratch allocation or extra transfer without drafts. It does not affect routing or promotion order. The regular
promotion uses a staged blob only if its round, layer, expert and byte size
match and the copy is already complete. The scratch allocation never appears
in the active residency map. SSD, peer-GPU and cross-PC paths are not covered.
