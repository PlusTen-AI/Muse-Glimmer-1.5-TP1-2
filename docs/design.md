# Engine design — Muse Glimmer 1.5 on one or two GB10 (TP = 1 or 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's weights, as Meta's own engine computes them

This section is Meta's NVFP4 checkpoint; the recommended FITQ2 4.5 pack (the default download since 1.2.0) runs
the same engine with its own linears ([the FITQ form](#the-fitq-form-recommended-weights-120)). The NVFP4 checkpoint,
`meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0a` ([README](../README.md#weights)): Meta's quantization-aware NVFP4 model as a modelopt `MIXED_PRECISION` package (five
safetensors shards, 17.43 GB), with its DFlash-2 assistant @ `29586efd` beside it (1.87 GB). The reference precision is
that of Meta's own engine, muse-inference @ `57869f06`, on its NVFP4 build for SM120 (RTX PRO 6000 / 5090: GB10's
tensor-core family; ExecuTorch `examples/models/muse-glimmer` and `backends/cuda` @ `3c0b0e2a`, exported with
`--kv-cache-dtype nvfp4 --nvfp4-attn-act mxfp8_prefill`): the engine computes every tensor in the form that build does
and rounds where it rounds — also where one rounding fewer would be more exact (1.1.0). Three deliberate differences:
the vision tower runs the checkpoint's own weights (the reference's CUDA build re-quantizes the tower to a GGUF),
batch invariance (below) wins where the reference changes a row's precision with the batch, and the global layers' KV
cache is FP8 by default (1.1.11; the reference's NVFP4 cache stays as `kv_dtype = "nvfp4"`). The global scales are
recomputed from the stored bf16 amax as the reference's converter does (`amax = bf16(weight_scale_2 · 2688)`,
`gs = (1 / amax) · 2688`, `pts = amax / 2688`, each fp32-rounded; `model/load.cc`).

| tensors | stored | how they run |
|---|---|---|
| FFN `gate_proj`, `up_proj`, `down_proj` (52 × 3) | NVFP4: e2m1 codes, e4m3 scales per 16, F32 global scale, F32 static `input_scale` | **NVFP4 W4A4** — the common `kernels/gemm` library (`kGemmNv4A4`): x quantized to NVFP4 by the static `gs = 1 / input_scale` with the multiplier `gs / bs` (`GemmLin::os_div`), FP4 MMA with fp32 accumulate, α = `fl(1 / gs) · pts`; gate‖up one GEMM whose epilogue takes SwiGLU on the unrounded fp32 halves (`GemmLin::glu_f32`) and writes it already quantized for down. Decode, verify and prefill alike |
| attention `q_proj`, `k_proj`, `v_proj`, `gate_proj` (one GEMM), `o_proj` — prompt rows | NVFP4 (`W4A16_NVFP4`), no input scale | **MXFP8** — the common `kernels/linear` `lin_forward_mx8` on prefill-kind steps: activations e4m3 per 32 with a ue8m0 scale `ceil(log2(amax / 448))`, the NVFP4 weights converted to MXFP8 per 32 (P4734, on: once at load into a second copy — 2.13 GiB a rank at TP2, ≈ 4.3 at TP1 — and read by the format library's MXFP8 tiles; off: inside the kernel, no copy; the same operands, scales and k chain, the same bits), block-scaled FP8 MMA, fp32 accumulate, one bf16 rounding |
| the same — generated and verify rows; `lm_head` | NVFP4 (`W4A16_NVFP4`) | **NVFP4 W4A16** — the common `kernels/linear` in its 16-bit decode form (`lin_nvfp4_muse`): weights `bf16(e2m1 · e4m3 / gs)`, bf16 activations, fp32 accumulate, the sums not scaled; decode, mid-M (P2924) and prefill paths with the same operands |
| `embed_tokens` | NVFP4 (`W4A16_NVFP4`) | gathered and dequantized per element, `bf16(e2m1 · (e4m3 / gs))` (`kernels/glue`) |
| norms (4 a layer, the final one, the embedding's weightless norm) | BF16 | fp32 math in a fixed order; the sandwich norms' gain `bf16(1 + w)` (both references fold the +1 into the bf16 weight) |
| logits | — | `lm_head`'s value rounded to bf16 (the reference head's output), then `20 · tanh(x · 0.19611613513818404 / 20)` in fp32 |
| KV cache (`[model] kv_dtype`) | — | `fp8` (default, 1.1.11): the global layers' rows e4m3 with unit scale, saturating at ±448 (SGLang's `fp8_e4m3` with no checkpoint scales; read back exactly — 256 B a token-row per KV head), the window layers' rings bf16; `nvfp4` (the reference's): the global layers' rows NVFP4 (e2m1 codes and an e4m3 scale per 16, unit global scale, K's blocks in the reference's interleaved row order — 144 B a token-row per KV head); `bf16`: every layer bf16. The drafter's rings bf16 |
| vision `attn.{q,k,v,proj}`, `mlp.fc2` | MXFP8: e4m3, E8M0 scales per 32 | **MXFP8 W8A8** — `kGemmMxfp8A8`, the activations MXFP8 per 32 (the checkpoint's tower: a deliberate difference) |
| vision `mlp.fc1` | NVFP4 | **W4A16** (`kernels/vision/tower.cu`) |
| vision patch embedding, position table, adapter, `vision_projection` | BF16 | bf16 |
| DFlash-2 drafter | NVFP4 W4A16 linears; conv, hidden projection and code books BF16 | W4A16 in the 16-bit decode form `bf16(e2m1 · e4m3 · weight_scale_2)`, the convolution and selector scores in fp32 (`Config::muse_round`), bf16 rings; drafts only — the target checks every token |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step. Decode, verify rows, copy rounds and cache reuse therefore give the same bits for the
same token, and a prompt row gives the same bits however its prefill call is packed or cut (`engine/tests/pack_check.py`).
Prefill-kind and decode-kind attention sum in their own fixed orders (one pass against chunk partials) — the same
rounding points, deterministic, but not each other's last bits; they are held to the reference gate instead (below).

## The FITQ form (recommended weights, 1.2.0)

The default weights since 1.2.0 are a FITQ 2.0 pack of the BF16 original (`meta-models/Muse-Glimmer-1.5-30B`):
`karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw` @ `1b552f09` (FITQ v2.0.1, 4.50 bpw, 18.0 GB) — attention fq5 / fq5p5 /
fq6, FFN fq4 / fq4p5, `lm_head` fq6, the embedding int8row, the vision tower's linears and position table fq6. Against
the BF16 original it is closer than Meta's NVFP4 checkpoint (KL of the model's own answers 0.0046 vs 0.0185, of held-out
text 0.0152 vs 0.0550 — the same harness and tokens), so it is the recommended form; the NVFP4 checkpoint stays fully
supported (`./start.sh download nvfp4`) and keeps its bits. The form comes from the weights folder: a
`fitq_manifest.json` there makes `tools/tensor_table.py` write the pack's records as rows (module doc "FITQ"), and the
engine loads whichever form the table holds (`model/load_fitq.cc`). No setting, no second start script.

| tensors | stored | how they run |
|---|---|---|
| q / k / v / gate, o_proj, gate / up / down (52 × 8) | FITQ `packed`: input-major trellis streams, FP32 `s_row`, ±1 signs, rot 128 / 128 | the common `kernels/fitq` library (`fitq_dense.h`): prompt chunks A8 (`server.fitq_act = "a8_prefill"`: int8 per row and 128-block of the fp32 rotated activation, FORMAT.md §4 — the pack's activation route), decode / verify / draft A16; q ‖ k ‖ v ‖ gate as one `fitq_linear_n` set; gate and up with fp32 outputs and SwiGLU on the fp32 halves `bf16(fl(fl(g / fl(1 + e^−g)) · u))` (muse's fused gate ‖ up, as the NVFP4 form's `glu_f32`; `kernels/glue swiglu_f32`) |
| `lm_head` | `packed` fq6, rot_out 1 | A16 in every step (the first token's logits too), the vocabulary rows as they are (101,024 a rank), then the soft cap as above |
| `embed_tokens` | `int8row`: U8 + FP16 scale a row | `bf16(fp32(scale) · (u − 128))` (`kernels/glue embed_gather8`), then the weightless embed_norm |
| norms | BF16 exact | as above |
| vision tower, adapter, projection | linears and the position table `packed` fq6; biases, norms, patch embedding BF16 | the tower's linears by the FITQ library in the prompt-chunk kind (A8 under `a8_prefill`) with their bf16 biases; the position table decoded at load as FITQ's reader does; the rest of the tower code as above |
| DFlash-2 drafter | the NVFP4 checkpoint's assistant | unchanged; it reads the pack's embedding and head |

Prompt chunks (1.2.1, each the same bits as the plain form): gate ‖ up and its SwiGLU in one launch with the same
operations, the gate's fp32 values kept per CTA (`fitq_glu_n`); every layer's int8 weight fragments decoded once, at
the first prompt after load, and kept resident for every later chunk (11.7 GiB a rank at TP2, 23.4 GiB at TP1 — the KV
pool gets that much less); the persistent prompt GEMM leaves one SM so the collectives' kernels run under it; the rows
between layers carried as the next linears' int8 operand (6,880 B a row instead of 13,312 B of bf16), the embedding
writing layer 0's and the final norm writing the head's bf16 input.

The KV cache, the attention, the norms' arithmetic and every serving rule are the NVFP4 form's. The gate's reference
for this form is `tools/ref/mg15_ref.py --model <pack> --fitq-act a16 | a8_prefill` (`tools/ref/mg15_fitq_ref.py`):
the same muse arithmetic with the pack's linears in the library's A16 / A8 arithmetic, so the gate holds this form to
the NVFP4 gate's columns.

## TP = 2

- **Attention** (52 layers): heads split — rank r holds query heads 16r … 16r + 15 and KV head r (GQA 16 : 1), so
  each rank's attention, its KV rows and its window rings are its own. q‖k‖v‖gate by the rank's heads; `o_proj` by its
  input columns: one bf16 all-reduce a layer.
- **FFN**: gate‖up by columns (the rank's half of the 19,968 hidden), down by rows of its input: one bf16 all-reduce.
- **Embedding and head**: vocabulary halves; a rank's tokens outside its half are 0 rows, so the embedding's all-reduce
  gives the exact rows; the head's logits (fp32 rows of the official bf16 values, soft-capped) all-gathered.
- **Vision tower**: rank 0 only. Rank 1 writes zero rows at the media positions, and the embedding's all-reduce adds
  them — no collective inside the tower.
- **DFlash-2**: its KV heads split like the target's; every rank takes rank 0's drafts (P3110), so the verify rows
  are the same everywhere.
- A two-rank bf16 sum is the same in either order.

## TP = 1

`cluster.world = 1` runs the whole model on one GB10 — the same build, the world read from the settings at start.
Every tensor is whole on the one GPU: the 32 query and 2 KV heads, the FFN's whole hidden, the embedding and the head
over the whole vocabulary, the vision tower, the drafter. The step program carries no collectives: the communication
layer passes through, with no NCCL, no cable and no transport. Prefill lanes (P260) still split a step; the
sequence-parallel projections (P261) need two ranks and are off. The sums a TP2 rank splits in two partials run whole
here, so TP1 is its own engine to the last bits — deterministic and batch-invariant like TP2, held to the same
reference gate and to its own stage hashes (`golden/golden-tp1.json`). The engine took about 23 GiB of the node
before its caches at 1.0.0 (measured at an 8,192-row chunk; 1.1.0's MXFP8 copy of the prompt projections adds ≈ 4.3); TP1 serves 8 slots and a pool of at most 72 GiB (`serve.model.toml`
`[world.1.server]`; the FITQ2 4.5 pack measured 48.2 GiB at the 1.2.1 start, its resident prompt weights' 23.4 GiB first). The drafter's verify lengths use a round-cost table measured at world 1.

## The layer

The residual is one bf16 stream. A layer: the input norm → q‖k‖v‖gate (one GEMM: MXFP8 for prompt rows, W4A16 for
generated rows) → the attention (weightless qk-norm to bf16, q × 3.87 to bf16, RoPE on the window layers from fp32 cos /
sin of an fp32 angle, the KV row in the layer's form — window bf16, global FP8, NVFP4 or bf16 —, the window or global softmax
at 1/√128, the output gate bf16(attention) × bf16(sigmoid)) → `o_proj` → the boundary → gate‖up (W4A4) → down (W4A4) → the boundary. A boundary — the
branch's post norm (`bf16(1 + w)`, ε 1e-8), the residual add and the next norm — is one kernel (`kernels/glue`), after the
all-reduce at TP2; after layers 1, 13, 25, 37 and 49 the new residual is also the drafter's tap. The embedding's
output passes a weightless RMSNorm first (media rows are taken as they come from the tower).

## The two ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (the head) serves HTTP and
  runs the scheduler, rank 1 replays rank 0's engine calls over a command link on the cable. At start the ranks compare
  a digest of settings, engine switches (`MG15_PATCHES`, …) and sources and refuse to run if they differ. If either goes
  away, both go down. At world 1 rank 0 is alone: one container, no command link, no worker steps in `./start.sh`
  (its check says "world 1: skip" for ssh and the link).
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, the only
  thread that calls the engine.
- **Chat side** (`server/chat_model.py`, `server/proto/chat_template.jinja`): the checkpoint's template, unchanged,
  rendered as Hugging Face renders it (transformers' environment, its `{% generation %}` tag, the tokenizer's special
  tokens); the ids equal `apply_chat_template`'s on every tested conversation. Client text that spells a control token
  stays text.
- **Reply parser**: the Muse reasoning parser's Glimmer profile (Meta's vLLM pull request) on token ids for the
  message split, each tool message's calls by Meta's own server parser (muse-inference `atem.py`), streaming and not. The generation prompt is the bare `<|start|>assistant`; the model writes a header
  ` to=<recipient>` up to `<|message|>`, the body, then `<|eom|>` (the turn goes on) or `<|eot|>` (its end). `to=self`
  is reasoning, `to=user` the answer, `to=commentary` an update between calls (content, as Meta's server shows it:
  each visible message joined to the text before it by a blank line), any other recipient a tool whose body is one
  `<atem:function_calls>` block (each parameter typed by the tool's JSON schema as Meta's server types it — a
  string-declared "42" stays a string; a tool without parameters by the empty schema).
  `tool_choice: "none"` renders the prompt without the tools and parses the reply without them (as Meta's server does).
- **Efforts**: the template has low / medium / high / xhigh (`Reasoning strength` 8 / 32 / 256 / 512), default xhigh,
  and no off. `minimal` / `low` → low, `medium`, `high`, `xhigh` / `max` → xhigh, not sent → xhigh. `none` (or
  `enable_thinking: false`) is the default prompt with the answer's header ` to=user<|message|>` after the generation
  prompt — the form the template writes for a turn without reasoning; off and on share the prompt up to its end. With
  tools offered off is the official lowest level instead: low's prompt ending at the bare generation prompt, nothing
  forced (Meta's server rejects off; the model opens every reply with a reasoning header, so a budget of 0 there turned
  calls into words).
- **Images and video** (`server/media.py`): the official preprocessing (LANCZOS resize as Meta's engine does, patch
  layout, 2 fps frame sampling, up to 600 frames); an image as `<|image_start|>` + its patch tokens + `<|image_end|>`. The tower runs on rank 0 before
  the prompt chunk that holds the media.
- **Model hooks** (`server/model.py`): what the server needs from the model (the worlds, limits, the memory estimate,
  the drafter and its files, the verify rows and the round-cost tables) — the rest of the server is model-independent.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`, 16; TP1 8): each running request holds one; prompts are read in 8,192-row prefill chunks,
  prompts that need several chunks taking turns, fewest rows left first (one that waited four chunks of others' rows
  goes first); prompts arriving together share calls (`server.prefill_pack`, a 40 ms gather on an idle server); while
  others decode, a prompt is read in pieces of 4,096 rows with one decode round after each. A reply that finds the pool
  full preempts the newest request, which is read again.
- Decode is a speculative round over every decoding sequence: the drafts for each are verified in one target step, the
  accepted tokens plus the target's own next one are emitted, and the next drafts are made. Greedy requests get plain
  decoding's tokens, sampled ones the same distribution (P016 block verification for T > 0).
- Verify lengths: a round's verify rows chosen together from each draft's confidence and the round's cost, from a table
  measured on this engine at 8K (TP2 1 / 4 / 8 / 16 sequences, TP1 1 / 4 / 8) — one rule at every temperature, no
  fixed count; past the table each sequence by its own stopping rule (P684 / P809). Every rule keeps the output
  distribution.
- Forced tokens (the header mode): the reasoning header is several tokens (`<|start|>assistant to=self<|message|>`), so
  the scheduler follows a reply's headers token by token. The thinking budget and the loop guard count only a
  reasoning body and close it with `<|eom|>`; after that a reasoning header the model opens becomes the answer's.
  `tool_choice` named opens the template's call message for that tool; required opens a call of one of the request's
  tools (the model's pick while it matches one, else the first) — forced where the reply leaves its reasoning, or at
  once when it does not think. The official stacks decode `tool_choice` natively, without forcing.
- `/metrics` speculative counters (vLLM's names) count the scheduler's rounds; the warm-up is not in them.

## Caches and the KV pool

- The growing caches — the 13 global layers' K / V rows, by position — are counted by P125 `kv_pool` in 2 MiB chunks:
  3,328 B a token on each node at TP2 (one KV head a rank), 6,656 B at TP1 (FP8; `kv_dtype` nvfp4 1,872 / 3,744 B,
  bf16 6,656 / 13,312 B).
  The pool is a GiB budget, at most 81 / 72 GiB (`serve.model.toml` `[world.N.server]`; the start also keeps
  `memory_free_gib 20` free, and the window and drafter rings come out of the pool too, so the memory left after start
  is unchanged by the KV form) so every node gets the same pool, shared by the 16 (TP1 8) slots. The FITQ2 4.5 pack
  at FP8: 67.7 GiB ≈ 21.2M tokens at TP2 and 48.2 GiB ≈ 7.5M at TP1 (measured at the 1.2.1 start: P4795's resident
  int8 weights of the prompt GEMMs take 11.7 / 23.4 GiB first — 1.2.0, without them: 79.7 GiB ≈ 25.0M and 70.6 GiB ≈
  11.0M). Meta's NVFP4 checkpoint at FP8: 77.1 GiB ≈ 24.15M tokens at TP2 (measured at a 1.1.11 start on a pair with
  1.56 GiB less memory a node; 80.0 GiB ≈ 24.5M) and 70.3 GiB ≈ 10.7M at TP1 (estimate; its NVFP4 KV: 80.0 GiB ≈ 43.6M
  and 70.3 GiB ≈ 19.0M, measured at the 1.1.0 start, with P4734's weight copy loaded). A request is placed when the
  pool holds its prompt and its output reservation.
- What only moves forward has a fixed size, mapped at a slot's first step: the 39 window layers' bf16 rings (2,048 + 64
  rows: 40.2 MiB a slot a rank at TP2, 80.4 at TP1) and the drafter's five bf16 rings (2,048 + 16 + 64 rows: 21.3 /
  42.5 MiB). Every cache row is positional — a rejected verify row is
  rewritten before it is read; nothing rolls back.
- **Prefix checkpoints** (P146): a checkpoint is a copy of a slot's window rings at a position (the global rows stay
  where they are), taken at a prompt's end and inside long prompts into buffers all slots share (least recently used
  first); a prompt that leaves the history part-way (an agent that drops the last reasoning, an edited message)
  restores the longest one at or below the common prefix and reads only the rest. A reply with a tool call comes back
  re-rendered from its parsed arguments, so the next turn restores the checkpoint before the first prompt's last row.
- **Memory**: the step CUDA graphs up to 128 (least recently used out), reserved at start; new requests wait while a
  node has under 3 GiB available and get HTTP 503 under 2 GiB; the start checks each rank after the pool with the
  graphs, the HTTP process (1.9 GiB on rank 0: measured, the high-water of rendering and tokenizing a 1M-token prompt)
  and a dip reserved; after a minute idle the engine gives back what serving took beyond its warm-up. Measured at ready
  with the served pools (1.2.1, the FITQ2 4.5 pack): TP2 19.8 GiB available on the head, 22.4 on the worker; TP1 19.2 GiB.

## Speculative decoding (`engine/src/model/dflash.{h,cc}`, `model/dfl_len.h`)

- **Drafter**: the checkpoint's DFlash-2 assistant — 5 layers over a block of 16 (the last accepted token and 15 mask
  rows, attention non-causal within a 2,048 window), its context rows from the target's residual after layers 1 / 13 /
  25 / 37 / 49, the target's embedding and head; a candidate selector (rank 256, the top 16 of the head) walks the
  block to 15 drafts (P3390: a 32-row block — 31 drafts — for a call of one greedy sequence averaging ≥ 12 tokens a round).
  Its linears run at a call's whole M (P3340); its drafting is one CUDA graph a shape (P751).
- **Draws**: greedy sequences take the walk's argmax; sampled ones draw from the selector's softmax and keep its q
  rows, and the target accepts by the standard rule with block verification — the official stacks' acceptance for this
  drafter.
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history, or
  of the request's `prediction`, verifies the tokens that followed it there (a round of up to 64 rows) in place of the drafter's; a wrong
  copy only costs rows.

Engine-level decode (one load, no HTTP; 8K context, thinking on, served sampling; tok/s summed over the sequences,
verify rows a round in brackets; measured before P2923 / P4730; one sequence's rows swing ±15 % between stretches of
the same run):

| Decode, engine-level | prose tok/s (rows) | code tok/s (rows) |
|---|---:|---:|
| TP2 · 1 sequence | 91.6 (8.0) | 83.6 (8.6) |
| TP2 · 4 sequences | 268.3 (24.3) | 298.6 (25.5) |
| TP2 · 16 sequences | **607.0** (74.1) | **647.5** (84.5) |
| TP1 · 1 sequence | 41.8 (6.9) | 53.7 (9.6) |
| TP1 · 4 sequences | 143.6 (25.2) | 148.0 (27.8) |
| TP1 · 8 sequences | **248.0** (39.0) | **274.2** (44.8) |

Two file edits after a 4,096-token filler (TP1, T 0, one sequence) go from 153.2 tok/s without copies to 225.1 with
copy rounds of up to 64 tokens — the same tokens.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `attn` | the attention of both layer kinds on the common `kernels/gqa` library: the step's RoPE table, prep (qk-norm, q × 3.87, RoPE, the KV row — window bf16, global e4m3, NVFP4 by muse's quantizer or bf16 — into the ring or the pages), the core (window and global, decode and prefill kinds: P2900 / P2902 / P2910, the decode turns P2928–P2930, the prefill turns P2911 / P2912, the global layers' prefill stream P4738), the key split of a long decode chunk (P2931, TP2), the fold with the sigmoid gate |
| `gemm` | this model's build of the common format GEMM library: NVFP4 W4A4 for the FFN (decode, the dec route past 128 rows P2923, the prefill tiles P2920–P2922), MXFP8 W8A8 for the tower (P2941 at k ≥ 4096) and for the prompt rows' attention projections (`mx8pf`: P4734 the load-time MXFP8 copy and the row kernel quantizing the activation once a call, P4735 the FFN boundary writing the next layer's q‖k‖v‖gate input, P4736 the same for prompts under 513 rows) |
| `glue` | the NVFP4 embedding, the weightless embedding norm, the sandwich boundary (with P4733 the FFN's NVFP4 input by the quotient multiplier), the logit scale and soft cap |
| `vision` | the tower's ops: patch embedding, position lookup, 2D rope (P2938), LayerNorm into MXFP8 (P2936), fc1 W4A16 (P2935 / P2937), pixel shuffle, video pooling, adapter; attention in the common `kernels/vision` vit at head dim 96 (P2934, P2939, P2940) |
| common `linear`, `dsk`, `sample`, `comm`, `misc` | bf16 / NVFP4 linears (the 16-bit decode form, mid-M P2924, the MXFP8 prefill GEMM `lin_forward_mx8`), the DFlash-2 drafter library (`Config::muse_round`), sampling and `spec_accept` (P016), the RDMA collectives, decode PDL and small glue |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant and has an off switch: `[patches] name = false` in `serve.local.toml`, or
`MG15_PATCHES="+name,-name"`. A patch that changes arithmetic must give the base's bits — each kernel patch held
against its base kernel bit for bit in its unit test, and the whole default set against recorded stage hashes
([patch_check.py](../engine/tests/patch_check.py), `golden/`). Patches that change only the drafts or how many are
verified keep the output distribution. Patch numbers are one list across the plus engines (common 1–999, formats
1000s, blocks 2000s, drafters 3000s, model-only 4000s); this engine's own are its blocks' (P2920–P2924, P2928–P2931,
P2934–P2941), the drafter's P3301 and P3340, and the model-only P4730, P4733–P4736 and P4738; P900 (the tune table)
picks the same-bits tiles of the W4A16 mid-M linears from this model's table.

## Communication

The code: `engine/src/core/comm.*`, `engine/src/kernels/comm/`. TP1 has none of this: no cable, no collectives.

- **The cable.** At every start the route to `cluster.worker_addr` gives the interface, this node's address, the RDMA
  device and its RoCE v2 GID; the other half of the same ConnectX-7 port is found on both nodes and used as a second
  rail.
- **Transport** (P001): one-sided RDMA WRITEs on both rails with a CPU proxy, no SMs; all-gathers too (P076). Small
  calls go as a planned low-latency path (P118–P120), large ones through copy-engine staging (P131).
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260); in lanes the
  replicated per-row projections run sequence-parallel on each rank's half of the rows (P261). Decode-path steps up to
  256 rows (16 sequences × 16 verify rows) run as CUDA graphs with asynchronous collectives (P530, P4730).
- With `cluster.weights_on = "head"` the worker reads its half of the weights from the head over the same cable while
  loading (`cluster.weights_port`).

## Numerics against the reference

The reference is Meta's muse-inference @ `57869f06` on its SM120 NVFP4 build (ExecuTorch `examples/models/muse-glimmer`
and `backends/cuda` @ `3c0b0e2a`: `model/model.py`, `source_transformations/cuda.py`, `nvfp4_kv.py`,
`nvfp4_attn_act.py`, `loaders/convert_hf_checkpoint.py`, `triton/kernels/nvfp4_*.py`), with the structure
cross-checked against Meta's SGLang pull request #59492 @ `871b8b40`, its vLLM pull request #75696 @ `9a768a06` and
transformers' `muse_glimmer` @ `6829bfa6`. Its arithmetic is written out in plain PyTorch on the original weights
([tools/ref/mg15_ref.py](../tools/ref/mg15_ref.py) with the drafter, [mg15_tower_ref.py](../tools/ref/mg15_tower_ref.py)
for the tower). The rounding points follow it ([model.md](model.md)): the recomputed global scales, the MXFP8 prompt
projections and the 16-bit W4A16 weights, the NVFP4 activation rule with the quotient multiplier, the fp32 SwiGLU, the
bf16 norm gains, q × 3.87 rounded before RoPE, the bf16 sigmoid gate, the bf16 head value before the fp32 soft cap,
the drafter's fp32 convolution and scores. Where the engine differs, on purpose:

- the global layers' KV cache is FP8 (e4m3, unit scale) by default — `kv_dtype = "nvfp4"` runs the reference's NVFP4
  cache, `bf16` every layer in bf16;

- the vision tower runs the checkpoint's own weights (the reference's CUDA build reads a 4/8-bit GGUF of the tower);
- generated and verify rows always run their attention projections on W4A16 (the reference runs every row of a step
  that mixes prompt and generated rows past 64 on MXFP8);
- the attention's softmax is online over key tiles, and decode-kind attention folds chunk partials — the same function,
  its last bits its own; every kernel keeps one fixed order a row, so a token's bits never depend on the batch (the
  reference's kernels are chosen by batch size and split);
- where the reference leaves a choice open (ties, sum orders), the engine fixes one rule.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) runs both ranks (at TP1 the one) on six prompts — short,
Korean, code, an image, a video, a 4,974-token document — layer by layer and by the final logits, the whole prompt and
its last row through the served step, the cached decode path, a drafter round, and greedy draft rounds against plain
greedy decoding. 1.1.0 against the muse-inference reference (NVFP4 KV): every prompt passes at TP1 and TP2; greedy with
drafts gives plain greedy decoding's tokens on all 12 runs, and the served step (TP2's document through prefill lanes,
sequence-parallel projections and asynchronous collectives) gives the eager path's bits on all 12. The reference's 17
greedy tokens come out on 4 of 6 prompts at each world; the others split at near-ties (KL 0.015 / 0.076 at TP1, 0.037 /
0.033 at TP2 at the split). The whole-prompt NLL is within ±0.08 of the reference's on five prompts (the document
below it); the image is +0.16 at both worlds. 1.1.11 at TP2 with the FP8 KV (the reference's KV in the same form):
every prompt passes; drafts give plain greedy decoding's tokens and the served step the eager bits on all 6; the
reference's 17 greedy tokens on 4 of 6 (Korean at 8, the video at 9: near-ties, decode KL ≤ 0.028); the whole-prompt
NLL within −0.06 … +0.03 of the reference's on all six (the image 7.946 vs 7.930).

## Phases

1. **Runs and answers correctly** — every kernel in its format, plain collectives. The gate: the engine against the
   reference forward layer by layer on both ranks, then greedy decoding and draft rounds.
2. **Speed** — measured with the common step profile on the pair and on one GB10, then patches that keep the bits.
