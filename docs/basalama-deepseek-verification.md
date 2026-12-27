# DeepSeek 1214 split release gate

Basalt supports the DeepSeek V4.1 architecture. A Basalama binary must be
built with `deepseek41` and with the local-stage code before it can run the
sliced IQ1_M checkpoint. A stock Basalt binary or a checkout that only
recognizes the GGUF headers does not pass this gate.

## Candidate and offline evidence

- Preserve the normal GUI/API executables. Use the [isolated output
  setting](building.md#isolating-a-basalama-candidate) and a separate build
  directory. Select `qwen4exp;qwen35;gemma4;deepseek41`, and tie the exact
  engine and Python revisions to the result. Do not substitute a configuration
  cache for proof of the compiled binary.
- Check native CPU tests for the stage descriptor, hyper-connection handoff,
  Engram and cache ownership, and the Python catalog, Manager and worker
  tests. The model-free connection probe does not imply a worker can load or
  execute a model. Report those stages separately.
- Both GGUF slices stay local. At every cut, only the front owns the token
  embedding and disk-backed Engram, and only the rear owns the output head
  and norm. Overlapping file coverage does not duplicate layer execution.
  Verify pinned source hashes and the agreed layout before the first token.

Each endpoint must cover its assigned layers. For example, files with layers
0–30 and 20–39 allow boundaries 20 through 31. The engine accepts any nonempty
two-way split of the 40 layers. With remote preparation enabled and no fixed
model, the authenticated worker returns the digest of one unambiguous local
catalog source. Each side checks its source again before loading. The front
pin includes any external Engram table. This binds the files in use for the
session. To enforce a previously approved checkpoint, configure both peers
with the same explicit `stage_pair`.

| Cut | Front / rear layers | One native row | KV/cache contract |
| --- | --- | ---: | --- |
| 1 | `0` / `1-39` | 88,928 bytes | The front sends selected Engram rows for layers 1 and 14. |
| 11 | `0-10` / `11-39` | 88,800 bytes | The front sends the layer 8 cache delta and layer 14 Engram rows. |
| 20 | `0-19` / `20-39` | 82,016 bytes | Each stage owns all KV and index buffers it reads. |
| 24 | `0-23` / `24-39` | 93,540 bytes | The rear imports layer 20 compressed rows, selections and candidate blocks before running layer 24. |
| 31 | `0-30` / `31-39` | 93,540 bytes | The rear keeps a read-only FP16 replica of layer 20's accumulated compressed KV and index-key rows. |

The first 82,016 bytes are four FP32 residual streams plus the 24 FP32
coefficients from the final front layer. Cut 31 adds 11,524 bytes for the
current position: one layer 20 latent row, one layer 20 index-key row, layer 28
selected indices, and layer 20 candidate block count/indices. The rear
appends the two persistent rows and replaces the per-position index scratch
before its first layer. It does not run layer 20 or transfer a full prefix.
The network path uses FP16 KV and sequential decode steps. For a cut
inside a compressed group, the front exports the latest selected indices and
a new latent/key pair whenever a row completes. Producers 2, 8 and 14 finish
one row every two tokens. Producer 20 finishes a row every token and also
sends candidate blocks. When a rear layer uses Engram, the front appends
24 selected IQ4_NL rows (3,456 bytes) per such layer. The rear projects them
with its own weights. The signed contract binds source pins, cut, layout
and row width.

## Distributed prompt processing

Both engines must advertise batch prefill. The coordinator uses the smaller
of their limits. It reserves the final prompt token for the first sampled
step and sends up to 1,024 preceding tokens per batch. Short prefixes can
use the existing hex prompt command. A stage without prompt support keeps
the sequential path. Reset clears the sampling history and replica cursor.

A batch stores all FP32 residual rows, all FP32 mix rows, one cache delta per
position where required, then the selected IQ4_NL rows grouped by Engram
layer. Each GPU can split these arrays into smaller windows to fit its own
workspace. A network stage budgets for one batch alongside its full KV
cache when sizing permanent expert slots. If memory is tight, the GPU
can process a 1,024-token batch in 512- or 256-token windows with
smaller attention buffers and groups of 16 or 8 staged MMQ experts.
The front can work one batch ahead while the rear runs. Only
the coordinator sends requests and advances the shared position on a
successful reply. It joins the front task before recovery or release.

Binary batches use a signed JSON header and bounded body frames. Each
frame is authenticated against the connection, request, header and byte
offset. The individual frame limit remains 32 MiB and the complete binary
body is capped at 96 MiB. Both sides check the exact size against the
negotiated row width before passing bytes to the engine. The Windows child
pipes run in binary mode and read the body by size.

CPU checks exercise exact byte layout, native index bounds, signed synthetic
handoffs and replay/reset, including a lost reply after rear mutation. A
completed backend reply is deduplicated by position/session; a failed or
ambiguous step poisons the coordinator until both stages reset. None of the
CPU or header checks prove linked CUDA execution or a two-PC result.

## Hardware acceptance

1. Only run a native candidate after the toolchain and the permitted network
   scope have been verified. Use the isolated executable on both PCs with
   an authenticated link between the configured private peers. Verify no
   model request was needed to establish the link.
2. Run the 24 + 16 preset, then check cuts 20 and 31 on the RTX 5090 front and RTX 5070 Ti rear with
   fixed synthetic token prompts, FP16 KV, greedy sampling and no draft
   modules. Capture both native ready ranges, row sizes and step completion.
   Start with a short smoke prompt. Time 2,048 and 8,192 input tokens after
   chat formatting. Use identical token IDs on repeat runs and reset both
   stages between prompts. Record first and subsequent runs separately,
   including context, KV type, power limit, placement, both batch limits
   and the number of batch requests. Report load time, prompt time through
   the first token and subsequent decode time separately.
   Require a nonempty stream of generated token IDs, not just CUDA
   initialization or the front's input token count. Compare cut 31 against
   cut 20 and equivalent same-weight unsplit Basalama decoding if available;
   record any missing comparable reference explicitly.
3. Reopen after release/reset with a different prompt. Include an
   interrupted session, then verify both peers restart at position zero;
   no old rear replica may be visible to the new prompt. Reject a mixed
   cut or width while keeping the model-free link usable. Do not treat
   mismatching tokens or a local loopback as a two-PC pass.
4. Check the same Manager and chat entry points used by working adapters:
   selection, readiness, streaming, cancellation and error state. Verify
   pause/continue and live input from actual engine acknowledgments in modes
   that advertise them. Exercise thinking, loaded optional modules and
   statistics only where the selected engine emits the necessary capability
   and measurements. Speculation, per-expert activity and same-KV resume
   are not implied by successful greedy distributed decoding. Label untested
   or unsupported operations as such.
5. Recheck the known Qwen 4 Exp two-PC case and representative Qwen 35 and
   Gemma 4 local cases on the same candidate; report regression results
   separately from the DeepSeek run.

A native build stopping before compiler detection completes is not evidence
of a model bug or telemetry sender. A permitted compiler configuration
and a DeepSeek-enabled candidate that actually links are prerequisites
to the hardware gate. The offline configuration check is not a workaround
for a refused compiler or GPU operation.
