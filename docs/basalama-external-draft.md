# External speculative drafts in Basalama

A Qwen4Exp reference session can mount a separately selected DFlash2 GGUF
with a matching vocabulary, hidden width, target-layer taps, and tensor layout.
Select the draft in the model's module settings and choose the DFlash speculative
mode with at least two draft tokens. This path currently supports single-PC
inference only.

The source model and draft stay read-only. Only the draft is converted into a
temporary section in Basalama's cache. The section is removed with its session.
The draft's Q8_0 matrix weights stay Q8_0; codebooks that the engine requires
in BF16 are converted in bounded chunks. Allow cache space for the resulting
section. The base model is not copied.

Qwen3.8 Flash Next also accepts its separate `qwen4exp-mtp` Q2_0 GGUF
sidecar in MTP mode on a single PC. The target must have the known
48-layer Flash Next geometry and token-ID order, and the sidecar must embed
the draft vocabulary. The experts are rearranged in the engine's native
Q2_0 layout without requantization. The draft's dense projections use the
engine's Q8_0 format, and its RMSNorm offsets and hyper-connection table use
the same layout as the Basalt packer. The installed sidecar creates about
786 MiB of temporary draft sections; source GGUF files are not changed.

The catalog checks file format compatibility, not device memory or actual
decoding performance. Embedded NextN tensors and the separate Qwen4 35B
MTP overlay are not handled by this Qwen3.8 Flash Next bridge. Distributed
drafting, external DSpark, and other architectures' DFlash drafts are also
outside this feature.
