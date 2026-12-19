# Engine design — Muse Glimmer 1.5 on one or two GB10 (TP = 1 or 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's labels, as Meta's serving code runs them

The served weights are the original checkpoint, `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0a`
([README](../README.md#weights)): Meta's quantization-aware NVFP4 model as a modelopt `MIXED_PRECISION` package (five
safetensors shards, 17.43 GB), with its DFlash-2 assistant @ `29586efd` beside it (1.87 GB). The reference precision is
that of Meta's own serving code, its SGLang pull request #59492 @ `871b8b40`: the engine computes every tensor at the
precision the checkpoint labels and that code defines, and nothing below it.

| tensors | stored | how they run |
|---|---|---|
| FFN `gate_proj`, `up_proj`, `down_proj` (52 × 3) | NVFP4: e2m1 codes, e4m3 scales per 16, F32 global scale, F32 static `input_scale` | **NVFP4 W4A4** — the common `kernels/gemm` library (`kGemmNv4A4`, `kernels/gemm/gemm.cu`): x quantized to NVFP4 by the static `1 / input_scale` (gate‖up share the larger), FP4 MMA with fp32 accumulate, α = `input_scale · weight_scale_2`; gate‖up one GEMM whose epilogue writes SwiGLU already quantized for down. Decode, verify and prefill alike (on GB10 the official SGLang switches this path to a W4A16 kernel; the engine runs the label) |
| attention `q_proj`, `k_proj`, `v_proj`, `gate_proj` (one GEMM), `o_proj`, `lm_head` | NVFP4 (`W4A16_NVFP4`), no input scale | **NVFP4 W4A16** — the common `kernels/linear`: bf16 activations, the codes decoded in registers, fp32 accumulate; decode, mid-M (P2924) and prefill paths |
| `embed_tokens` | NVFP4 (`W4A16_NVFP4`) | gathered and dequantized per element, `bf16(e2m1 · fp32(e4m3) · g)`, the official arithmetic (`kernels/glue`) |
| norms (4 a layer, the final one, the embedding's weightless norm) | BF16 | fp32 math in a fixed order; the sandwich norms' `1 + w` held as fp32 weights (exact) |
| logits | — | `lm_head` in fp32, × 0.19611613513818404, then `20 · tanh(x / 20)` in fp32 |
| KV cache (`[model] kv_dtype`) | — | `fp8` (default): E4M3 with unit scales, the bf16 K (after qk-norm and RoPE) and V cast with saturation — the official SGLang `fp8_e4m3` form for a checkpoint without KV scales; `bf16`: the official default. The global layers' rows, the window layers' rings and the drafter's rings alike |
| vision `attn.{q,k,v,proj}`, `mlp.fc2` | MXFP8: e4m3, E8M0 scales per 32 | **MXFP8 W8A8** — `kGemmMxfp8A8`, the activations MXFP8 per 32 by the official rule (FlashInfer `mxfp8_quantize`'s scale) |
| vision `mlp.fc1` | NVFP4 | **W4A16** (`kernels/vision/tower.cu`) |
| vision patch embedding, position table, adapter, `vision_projection` | BF16 | bf16 |
| DFlash-2 drafter | NVFP4 W4A16 linears; conv, hidden projection and code books BF16 | as stored: W4A16 through `kernels/linear`, the bf16 parts bf16; drafts only — the target checks every token |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step. Decode, verify rows, copy rounds and cache reuse therefore give the same bits for the
same token, and a prompt row gives the same bits however its prefill call is packed or cut (`engine/tests/pack_check.py`).
Prefill-kind and decode-kind attention sum in their own fixed orders (one pass against chunk partials) — the same
rounding points, deterministic, but not each other's last bits; they are held to the reference gate instead (below).

## TP = 2

- **Attention** (52 layers): heads split — rank r holds query heads 16r … 16r + 15 and KV head r (GQA 16 : 1), so
  each rank's attention, its KV rows and its window rings are its own. q‖k‖v‖gate by the rank's heads; `o_proj` by its
  input columns: one bf16 all-reduce a layer.
- **FFN**: gate‖up by columns (the rank's half of the 19,968 hidden), down by rows of its input: one bf16 all-reduce.
- **Embedding and head**: vocabulary halves; a rank's tokens outside its half are 0 rows, so the embedding's all-reduce
  gives the exact rows; the head's fp32 logits all-gathered.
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
reference gate and to its own stage hashes (`golden/golden-tp1.json`). The engine takes about 23 GiB of the node
before its caches (measured at an 8,192-row chunk); TP1 serves 8 slots and a 72 GiB pool (`serve.model.toml`
`[world.1.server]`). The drafter's verify lengths use a round-cost table measured at world 1.

## The layer

The residual is one bf16 stream. A layer: the input norm → q‖k‖v‖gate (one W4A16 GEMM) → the attention (weightless
qk-norm with q × 3.87, RoPE on the window layers, the KV row in `kv_dtype`'s form, the window or global softmax, the
sigmoid output gate) → `o_proj` → the boundary → gate‖up (W4A4) → down (W4A4) → the boundary. A boundary — the
branch's post norm (`1 + w`, ε 1e-8), the residual add and the next norm — is one kernel (`kernels/glue`), after the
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
- **Reply parser**: the Muse reasoning and tool parsers' Glimmer profile (Meta's vLLM pull request) on token ids,
  streaming and not. The generation prompt is the bare `<|start|>assistant`; the model writes a header
  ` to=<recipient>` up to `<|message|>`, the body, then `<|eom|>` (the turn goes on) or `<|eot|>` (its end). `to=self`
  is reasoning, `to=user` the answer, `to=commentary` an update between calls (left out of the content, as the vLLM
  profile does), any other recipient a tool whose body is one `<atem:function_calls>` block, typed by the tool's
  schema.
- **Efforts**: the template has low / medium / high / xhigh (`Reasoning strength` 8 / 32 / 256 / 512), default xhigh,
  and no off. `minimal` / `low` → low, `medium`, `high`, `xhigh` / `max` → xhigh, not sent → xhigh. `none` (or
  `enable_thinking: false`) is the default prompt with the answer's header ` to=user<|message|>` after the generation
  prompt — the form the template writes for a turn without reasoning; off and on share the prompt up to its end. With
  tools offered the off prompt ends at the generation prompt (the template's call turn without reasoning is
  `<|start|>assistant to=<tool><|message|>…`) and the reply gets a thinking budget of 0: a call's header stays the
  model's, a reasoning header becomes the answer's — at once and later in the reply.
- **Images and video** (`server/media.py`): the official preprocessing (resize, patch layout, 2 fps frame sampling, up
  to 600 frames); an image as `<|image_start|>` + its patch tokens + `<|image_end|>`. The tower runs on rank 0 before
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
  3,328 B a token on each node at TP2 (one KV head a rank), 6,656 B at TP1 (FP8; BF16 twice). At start with
  `memory_free_gib 20` the pool measured 81.5 GiB a rank ≈ 25.8M tokens at TP2 and 72.8 GiB ≈ 11.6M at TP1; it is
  served fixed at 81 / 72 GiB so every node gets the same pool, shared by the 16 (TP1 8) slots. A request is placed
  when the pool holds its prompt and its output reservation.
- What only moves forward has a fixed size, mapped at a slot's first step: the 39 window layers' rings (2,048 + 64
  rows) and the drafter's five rings (2,048 + 16 + 64 rows). Every cache row is positional — a rejected verify row is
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
  with the served pools: TP2 19.8 GiB available on the head, 22.0 on the worker; TP1 20.3–20.5 GiB.

## Speculative decoding (`engine/src/model/dflash.{h,cc}`, `model/dfl_len.h`)

- **Drafter**: the checkpoint's DFlash-2 assistant — 5 layers over a block of 16 (the last accepted token and 15 mask
  rows, attention non-causal within a 2,048 window), its context rows from the target's residual after layers 1 / 13 /
  25 / 37 / 49, the target's embedding and head; a candidate selector (rank 256, the top 16 of the head) walks the
  block to 15 drafts. Its linears run at a call's whole M (P3340); its drafting is one CUDA graph a shape (P751).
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
| `attn` | the attention of both layer kinds on the common `kernels/gqa` library: the step's RoPE table, prep (qk-norm, RoPE, the KV row in `kv_dtype`'s form into the ring or the pages), the core (window and global, decode and prefill kinds: P2900 / P2902 / P2910, the decode turns P2928–P2930, the prefill turns P2911 / P2912), the fold with the sigmoid gate |
| `gemm` | this model's build of the common format GEMM library: NVFP4 W4A4 for the FFN (decode, the dec route past 128 rows P2923, the prefill tiles P2920–P2922) and MXFP8 W8A8 for the tower (P2941 at k ≥ 4096) |
| `glue` | the NVFP4 embedding, the weightless embedding norm, the sandwich boundary, the logit scale and soft cap |
| `vision` | the tower's ops: patch embedding, position lookup, 2D rope (P2938), LayerNorm into MXFP8 (P2936), fc1 W4A16 (P2935 / P2937), pixel shuffle, video pooling, adapter; attention in the common `kernels/vision` vit at head dim 96 (P2934, P2939, P2940) |
| common `linear`, `dsk`, `sample`, `comm`, `misc` | bf16 / NVFP4 linears (mid-M P2924), the DFlash-2 drafter library, sampling and `spec_accept` (P016), the RDMA collectives, decode PDL and small glue |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant and has an off switch: `[patches] name = false` in `serve.local.toml`, or
`MG15_PATCHES="+name,-name"`. A patch that changes arithmetic must give the base's bits — each kernel patch held
against its base kernel bit for bit in its unit test, and the whole default set against recorded stage hashes
([patch_check.py](../engine/tests/patch_check.py), `golden/`). Patches that change only the drafts or how many are
verified keep the output distribution. Patch numbers are one list across the plus engines (common 1–999, formats
1000s, blocks 2000s, drafters 3000s, model-only 4000s); this engine's own are its blocks' (P2920–P2924, P2928–P2930,
P2934–P2941), the drafter's P3301 and P3340, and the model-only P4730.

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

The reference is Meta's SGLang pull request #59492 @ `871b8b40` (`python/sglang/srt/models/muse_glimmer.py`,
`dflash.py`, `layers/quantization/modelopt_quant.py`), cross-checked with Meta's vLLM pull request #75696 @ `9a768a06`
and transformers' `muse_glimmer` @ `6829bfa6`. Its arithmetic is written out in plain PyTorch on the original weights
([tools/ref/mg15_ref.py](../tools/ref/mg15_ref.py) with the drafter, [mg15_tower_ref.py](../tools/ref/mg15_tower_ref.py)
for the tower). The rounding points follow it ([model.md](model.md)): the bf16 residual, the NVFP4 activation rule
with the static input scales, the MXFP8 activation rule, fp32 norms and logits. Where the engine differs, on purpose:

- the attention's softmax is online over key tiles, and decode-kind attention folds chunk partials — the same function,
  its last bits its own;
- the drafter's rounding points are the common selector kernels' (drafts only: the target verifies);
- where the official code leaves a choice open (ties, sum orders), the engine fixes one rule.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) runs both ranks (at TP1 the one) on six prompts — short,
Korean, code, an image, a video, a 4,974-token document — layer by layer and by the final logits, the whole prompt and
its last row through the served step, the cached decode path, a drafter round, and greedy draft rounds against plain
greedy decoding. Greedy with drafts gives plain greedy decoding's tokens on every prompt (TP1 with FP8 and BF16 KV,
TP2); the served step (TP2: prefill lanes, sequence-parallel projections, asynchronous collectives) gives the eager
path's bits. The reference's 17 greedy tokens come out in 12 of the 14 runs (every TP1 FP8 prompt); the TP1 BF16
document and the TP2 video split at a near-tie (KL 0.0995 / 0.035 at the split). The whole-prompt NLL is within
max(0.05, 1 %) of the reference's on every TP2 and BF16 prompt; at TP1 with FP8 four short prompts are just over it
(+0.074 … +0.129). That is the noise of the format, not a wrong path: layer differences start at 3.4e-3 at layer 0
(the same as the single operators' measured distance) and grow with depth through W4A4 code flips, TP2 — which differs
from TP1 only in its partial sums' rounding — moves the same prompts to +0.052 and +0.017, and the reference itself
moves the document by 0.051 between FP8 and BF16 KV.

## Phases

1. **Runs and answers correctly** — every kernel in its format, plain collectives. The gate: the engine against the
   reference forward layer by layer on both ranks, then greedy decoding and draft rounds.
2. **Speed** — measured with the common step profile on the pair and on one GB10, then patches that keep the bits.
