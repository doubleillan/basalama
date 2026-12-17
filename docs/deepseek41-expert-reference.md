# DeepSeek41 IQ routed experts by reference

`tools/convert/convert.py --gguf ORIGINAL.gguf --out MODEL.basalt
--reference-deepseek-experts --dry-run` plans a native DeepSeek41 pack without writing it.
The opt-in conversion omits the packed `experts` and `experts.layout` sections.
It still writes the ordinary non-expert sections, including Engram, when run
without `--dry-run`. Keep the original GGUF family beside the `.basalt` file.

The native loader activates this path only for the versioned `meta.experts_gguf`
record. It validates the recorded file sizes, model geometry, complete owned
layer range, and all three routed roles before loading. File sizes and geometry
are structural checks, not checkpoint authentication; do not replace or change
the source files. The ordinary packed expert path is unchanged.

This is for a complete, colocated DeepSeek41 GGUF family with supported IQ
routed weights, not a distributed checkpoint composed of independently sliced
GGUFs. It does not replace an external Engram loader or the DeepSeek stage
execution protocol. CPU tests cover native pack opening, raw expert bytes,
and positional reads; this change has not been verified with GPU inference.

For separate source slices, `basalama.deepseek_stages.plan_deepseek_stage_manifest`
checks explicit, ordered layer assignments from headers only. It leaves the token
embedding and disk-backed Engram on the front and the output head on the rear.
The generic planner rejects cuts that move a compressed KV/index consumer away
from its owning layer. The specialized 1214 cut-31 candidate instead defines an
explicit replica; see the [split release gate](basalama-deepseek-verification.md).
Neither manifest preparation nor local header tests verify GPU inference.

## Cut-20 hand-off and stage invariants

`stage_handoff.hpp` describes the native row layout for 1214. The local
card split already copies the complete native activation: the four FP32 residual
streams *after* layer 19's FFN expansion, plus the previous FFN's FP32 mix slot
1 (`4 pre + 4 post + 16 combine`). A single row uses 81,920 + 96 bytes in that
order. The rear must feed both into layer 20; a regular 5,120-wide hidden vector
does not reproduce `hc_pre_rms_norm`. The primitive adds no network endpoint.

The stage adapter and its hardware verification must preserve these invariants:

1. Give the DeepSeek adapter an explicit per-stage source and global `[lo, hi)`
   layer ownership; reject a missing layer or geometry mismatch. Resolve each
   non-expert tensor to the correct source descriptor and offset in the ordinary
   load plan, retaining the existing router conversion. Start the expert tier
   only for the owned layer range and map local profile indices to global ones.
2. Open Engram directly from the front's existing file/table offset with hash
   metadata and token history, not a new copied section. Keep layers 2/8/14's
   compressed KV/index, local sliding rings, and front token state there. The
   rear keeps its own rings, layer 20's compressed KV/index, the later local
   query indexers, and the head. Layer owners are not inferred from overlapping
   file coverage.
3. Expose actual begin/end entry points around the existing layer loop in
   `session.cpp`. The front drains layer 19's tail; the rear starts layer 20
   without re-running layer 19 or embedding the token again. Initial validation should
   use single-sequence greedy steps only, without DSpark, speculative verification
   or the prompt-skip optimization. Keep both endpoint caches and the logical
   cursor for the same conversation; advance only after the rear acknowledges
   completion. If either side may have mutated state before failure, reset both
   before replay rather than treating a cursor reset as KV rollback.
4. Compare the bytes at the cut and rear logits against the ordinary local split
   for fixed tokens and positions before enabling an external link. Exercise
   stream synchronization, row boundaries, context end, and failure/reset after
   one side has written KV. The CPU layout tests do not establish GPU parity.


## Local cut20 non-expert preparation (CPU/header only)

For the validated DeepSeek 1214 variant, `plan_deepseek1214_stage_weights(local_gguf, "front" | "rear")` in
`basalama/deepseek_stage_weights.py` produces stage-local source extents and byte/shape/type checks. It can run on
each PC without the other PC's file. The front selects layers 0–19 only, with a disk-only token-embedding source
and validated Engram extent/hash metadata; it does not select the head. The rear selects layers 20–39 plus the
final head and norm and does not select the redundant token embedding or any Engram section. Its compressed
key/index cache is produced at layer 20; query-only index layers 24, 28, 32 and 36 reuse the local keys.
The physical front [0,31) and rear [20,40) extents may overlap, but this plan never assigns the same global layer
to two stages.

Device load records preserve GGUF order and original bytes, with exactly the BF16-router widening in
`DsModel::load`. The optional `packed_record()` representation gives section-relative offsets for the
ordinary canonical `meta.tensors` ABI; it neither creates a packed section/file nor duplicates the legacy dense
pool. Source offsets and possible packed offsets are separate. The explicit local `native_descriptor()` emits
`deepseek1214-device-extents-v1` with shard indexes and exact offsets but no paths. The native
`StageDeviceReader::bind` matches it against a caller-selected raw local GGUF, rejects unknown, unowned or
missing local tensor records and inconsistent extents, and returns a reader that can read one owned device tensor
into caller-provided bytes. It does not allocate, convert, expose disk-only embedding/Engram, or start a worker.
The bound source files must not be replaced or modified; this recipe is not a checkpoint hash or authentication.
The descriptor alone is not a loadable artifact. The stage adapter consumes the temporary manifest, applies
the read plan to local device placement, and passes FP32 residual and mixing state through the native stage
pipe. These paths do not constitute release verification: [DeepSeek split verification](basalama-deepseek-verification.md)
records the build, runtime and feature acceptance gates.
