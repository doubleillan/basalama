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

The catalog checks file format compatibility, not device memory or actual
decoding performance. It does not indicate support for mounting an external
MTP, DSpark, or another architecture's DFlash draft. Existing built-in native
drafts are separate from this feature.
