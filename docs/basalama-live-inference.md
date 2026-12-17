# Private native live input

Local, single-sequence greedy decode can opt in with `CGEN … live_input=1`.
Until the engine sends `CONTROL_INPUT_READY <request>`, the operation is
unavailable. It opens only after at least one model token has been emitted.
Python forwards only the user's original string, tokenized as plain text
without special-token parsing, role delimiters, or additional instructions.
`FORCE` follows the same literal token insertion path as `INPUT`.

`CONTROL <request> INPUT|FORCE <edit> <token-id,token-id,…>` is bound to the
active request and accepts at most 128 token IDs, one edit at a time. The
adapter additionally caps user text at 4 KiB of UTF-8. A paused request may
queue an edit, but the engine will not modify its context until decoding
resumes. This path refuses stale or closed requests, native stop IDs, and
edits that would leave too little room for the request's remaining output.

A submitted edit is not yet applied. In a series of single-row decode
windows, each supplied ID becomes the next model input; supplied tokens are
neither emitted as model text nor charged to the generated token count. Only
committing the final supplied ID yields `applied`. If a request stops mid-edit,
its terminal receipt gives the number actually committed. A literal context
edit invalidates strict stop-and-continue for that turn.

The Python bridge is private. This mode excludes speculative decoding,
batching, distributed execution, conditioned sampling, grammar, and media.
Offline tests do not establish GPU or GUI behavior.

## DeepSeek solo sessions

The local model catalog can open a complete DeepSeek V4.1 Basalt v2 pack
directly. Put the pack in its own model folder. Its tokenizer, Engram and
optional embedded DSpark are read from the existing pack; the adapter does not
build a new copy. A GGUF layer shard is not a solo pack.

The text-only Chat and loopback completions API use the DeepSeek turn template.
Reasoning off, low/high/max, and DeepSeek effort 1–100 change the template, not
a token budget. DSpark is available only with its section in a full pack.
Ordinary single-row greedy sessions with speculation off can negotiate the
existing pause, control, and exact-stop protocols; an engine confirmation is
required before treating a saved stop or live input as usable. The two-PC
stage protocol does not expose speculation, live input, or same-KV resume.
