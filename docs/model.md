# Muse Glimmer 1.5 30B (NVFP4) — what one forward pass computes

The math this engine implements, written 2026-12-19 from the model maker's own code (nothing run), its numerics
re-based on 2026-12-21 on Meta's own engine (below). Sources, each pinned (code under `ref/`, git-ignored):

| tag | what | commit |
|---|---|---|
| `MI` | Meta muse-inference (Meta's own engine; its CUDA NVFP4 build for SM120 = **the numeric reference**) | `57869f06` |
| `G` | its model: ExecuTorch `examples/models/muse-glimmer` (model, loaders, source_transformations, serving) | `3c0b0e2a` |
| `CB` | its kernels: ExecuTorch `backends/cuda` (nvfp4_tensor.py, quantize_op_dispatch/, triton/kernels/nvfp4_*.py) | `3c0b0e2a` |
| `SG` | SGLang PR #59492 "Muse glimmer 1.5 — draft changes" (Meta; the guide's recommended NVFP4 + DFlash-2 runtime), head `ruanslv/sglang` | `871b8b40bbc70334b8384e1d7f8f60dcc05a7b00` (base `aac935ce`) |
| `VL` | vLLM PR #75696 (same author), head `ruanslv/vllm` | `9a768a06047ee64ea7c9b8598d4f3c67e3174162` |
| `TF` | transformers `models/muse_glimmer` (the HF reference the vLLM port says it matches; 1.0 vision position grid only) | `6829bfa6a398c5c0cfab26a4f652586c2a2641c2` |
| `GS` | `meta-models/Muse-Glimmer-1.5-30B` `GETTING_STARTED.md` (official serving commands) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| ckpt | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (5 shards, 17.43 GB) | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| draft | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (1 file, 1.87 GB) | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |
| other | exllamav3 v1.7.1 `architecture/muse_glimmer*.py`, `dflash2.py` (cross-check only) | v1.7.1 |

Paths: `SG/` = `python/sglang/srt/`, `VL/` = `vllm/`, `TF/` = `src/transformers/models/muse_glimmer/`. The numerics
are `MI`'s CUDA NVFP4 build for SM120 (RTX PRO 6000 / 5090 — GB10's tensor-core family; boss 12-21 night), exported with
`--target-torchao --draft-modelopt NVFP4-assistant --kv-cache-dtype nvfp4 --nvfp4-attn-act mxfp8_prefill`, off-graph
KV; AOTI compiles it with `emulate_precision_casts` (`CB/cuda_backend.py:2072`), so every bf16 rounding of `G`'s model
code is a real rounding. Where a result differs the engine rounds where `MI` rounds, also where one rounding fewer
would be more exact; free only in sum order, tiling and fusion, kept deterministic and batch-invariant. Two choices
differ by decision: the vision tower runs the checkpoint's own weights (`MI`'s CUDA build reads a 4/8-bit GGUF of the
tower instead), and batch invariance wins over `MI`'s mixed steps (past 64 rows `MI` runs every row of a step that
mixes prompt and generated rows on MXFP8; here prompt rows are MXFP8 and generated / verify rows W4A16, always).
`SG` / `VL` / `TF` give the structure and the parsers. The QAT spec shipped in the checkpoint
(`qat_quantization_spec.json`) describes the trained recipe; the serving package (config + scales) is what the
runtimes load.

## Shapes

| | |
|---|---|
| hidden H | 6656, plain residual stream (bf16), Gemma-2-style sandwich norms |
| layers | 52: `[S S S G] × 13` — S = sliding window 2048 with RoPE (39), G = global NoPE (13: 3, 7, …, 51) |
| attention | GQA 32 q heads / 2 kv heads, head_dim 128, weightless per-head qk RMSNorm, per-channel sigmoid output gate |
| FFN | SwiGLU, 19968 |
| vocab | 202,048 (200,000 BPE + 2,048 special) · bos 200000 `<\|begin_of_text\|>` · eos 200001 `<\|end_of_text\|>`, 200008 `<\|eot\|>` · pad 200018 |
| logits | lm_head (untied) × 0.19611613513818404, then `20 · tanh(x / 20)` |
| context | `max_position_embeddings` 1,048,576; RoPE θ 500,000 (default type, no scaling) on S layers only; G layers NoPE |
| draft | DFlash-2 block drafter: 5 layers, block 16, mask token 201818, target taps 1/13/25/37/49 |
| vision | perception encoder ViT 50 layers × 1536, 16 heads (head_dim 96), patch 14, temporal patch 2, window (37) + full (13) attention, 2×2 pixel shuffle → 6144 → adapter 4096 → 6656 |
| video | 2 fps, ≤ 600 frames, ≤ 256 tokens a frame group, 2×2 average pool after the ViT (`video_compression_ratio` 4) |

## Precision (the reference precision = muse-inference's SM120 NVFP4 build)

Global scales (`G/loaders/convert_hf_checkpoint.py:375-485`): per group sharing one `weight_scale_2` (q‖k‖v‖gate,
o_proj, gate‖up, down, lm_head, embed_tokens) `amax = bf16(fl(ws2 · 2688))` (≤ 8 ulp from ws2, checked),
`gs = fl(fl(1 / amax) · 2688)` (the quantizer's global scale), `pts = fl(amax / 2688)`. The drafter keeps
`per_tensor_scale = weight_scale_2` as stored (`G/loaders/dflash_loader.py:476-535`).

| tensors | stored (header) | reference compute (`MI` SM120) | engine |
|---|---|---|---|
| `mlp.{gate,up,down}_proj` (52 × 3) | NVFP4: e2m1 codes U8 [N, K/2], e4m3 `weight_scale` [N, K/16], F32 `weight_scale_2`, F32 `input_scale` (static) | **W4A4**: x → NVFP4 with `gs_a = fl(1 / input_scale)`, block scale `e4m3(min(fl(fl(amax · fp32(1/6)) · gs_a), 448))`, multiplier `fl(gs_a / bs)` (IEEE), e2m1 RN; FP4 MMA; out = acc · fl(fl(1 / gs_a) · pts) (`CB/triton/kernels/nvfp4_quantized_gemm.py:197-232, 411-466, 700-778`); SwiGLU in fp32 on the unrounded gate / up, one rounding (`CB/…/nvfp4_gated_gemm.py:40-45`) | same (common `kGemmNv4A4` with `os_div`, `glu_f32`) |
| `self_attn.{q,k,v,gate,o}_proj` — prompt rows | NVFP4 codes + scales, no `input_scale` | **MXFP8** (`--nvfp4-attn-act mxfp8_prefill`, `G/source_transformations/nvfp4_attn_act.py`): activations e4m3 per 32 with ue8m0 `ceil(log2(amax / 448))`, weights converted per 32 in the kernel (`c = e4m3 / gs`, ue8m0 `ceil(log2(6 · max c / 448))`, `e4m3(bf16(e2m1 · c) · 2^-e)`), e4m3 MMA, fp32 → bf16 (`CB/…/nvfp4_mxfp8.py`) | same (`lin_forward_mx8`, prefill-kind steps) |
| `self_attn.{q,k,v,gate,o}_proj` — generated / verify rows, `lm_head` | as above | **W4A16**: weights decoded `bf16(fl(e2m1 · fl(e4m3 / gs)))`, bf16 activations, fp32 sums not scaled, → bf16 (`CB/…/nvfp4_quantized_gemm.py:336-385, 1295-1350`, `nvfp4_small_m_gemm.py:20-45`) | same (common Lin form 2) |
| `embed_tokens` | NVFP4 (`W4A16_NVFP4`) | gather + `bf16(fl(e2m1 · fl(e4m3 / gs)))` (`CB/…/nvfp4_quantized_gemm.py:1510-1590`) | same |
| norms (4 a layer, final), vision LN | BF16 | fp32 math, gains `bf16(1 + w)` held in fp32 (`G/loaders/convert_hf_checkpoint.py:301-308`), one bf16 rounding | same |
| vision `attn.{q,k,v,proj}`, `mlp.fc2` (250) | MXFP8: e4m3 weights, U8 E8M0 `weight_scale_inv` [N, K/32], no input scale | `MI`'s CUDA build does not read them: a Q4_1 / Q8_0 GGUF of the tower (`mmproj`) | **the checkpoint's: MXFP8 W8A8**, dynamic 1×32 activations (by decision) |
| vision `mlp.fc1` (50) | NVFP4 | (GGUF Q4_1) | **W4A16** (by decision) |
| vision patch embed, pos table, adapter fc1/fc2, `vision_projection` | BF16 | bf16 | bf16 |
| KV cache | — | `--kv-cache-dtype nvfp4`: the 13 G layers NVFP4, the 39 S layers bf16 (`G/source_transformations/cuda.py:848-851`, `nvfp4_kv.py`), the drafter bf16 | `[model] kv_dtype` `nvfp4` (default, the same) · `bf16` (every layer) |

NVFP4 KV format (`CB/triton/kernels/nvfp4_kv.py:1-60, 320-400`): per token and kv head, along head_dim: 64 B e2m1 codes
(element 2m in the low nibble of byte m) + 8 e4m3 block scales (block 16), global scale fixed 1.0 — block scale
`e4m3(min(fl(amax · fp32(1/6)), 448))`, code `e2m1(fl(x · fl(1 / s)))` (+0 codes where s = 0); K the rounded bf16 k after
the qk-norm (G layers have no RoPE), V the projection's bf16 v. Read back exactly in bf16 (e2m1 · e4m3 has ≤ 6
significant bits), then bf16 attention. 72 B a token-head: 3,744 B a token over the 13 G layers vs 13,312 B bf16.

The QAT recipe trained the MLP with a **dynamic per-token** global scale `2688 / row_amax` (spec `activations.mlp`);
the serving package replaced it with calibrated static `input_scale` and every official W4A4 path loads the static one.
The engine follows the package (the label), not the training recipe.

## One forward (text)

Notation: `rms(x, ε) = x · (mean(x²) + ε)^-½` in fp32; `[ ]` = a bf16 rounding the reference makes (TF / VL);
the engine may move roundings, not change formulas.

```
h0 = [rms(E[t], 1e-5)]                       # E = [e2m1 · (e4m3 / gs)] NVFP4 row; weightless "embed_norm" (G/model/model.py:696-718)
for l in 0..51:
  a  = [rms(h, 1e-5) · w_in]                 # input_layernorm, w = [1 + w] the bf16 sum, fp32 math (G convert_hf_checkpoint.py:301-308)
  q  = a Wq  [T, 32, 128]; k = a Wk [T, 2, 128]; v = a Wv [T, 2, 128]; g = a Wg   # prompt rows MXFP8, generated rows W4A16
  q  = [[rms(q, 1e-5)] · 3.87]; k = [rms(k, 1e-5)]   # weightless per head, then scale_query on the fp32 product (G model.py:338, 496-499)
  if S layer: q, k = [rope_neox(q, k, pos, θ = 5e5, dim 128)]  # fp32 cos / sin of fp32 pos · inv_freq, fp32 rotation (G model.py:198-246, 501-506);
                                             # inv_freq = fl(1 / powf(5e5, 2i / 128)) built on the CPU (G model.py:425-434, 1151-1157)
  o  = [softmax(q kᵀ / √128 + mask) v]       # SDPA at its default scale; fp32 softmax, bf16 probabilities; GQA 16:1
       S: keys j ∈ [i − 2047, i] (window 2048 incl. self) · G: all j ≤ i — K / V read back from the cache's form
  o  = [o ⊙ [σ(g)]]                          # torch.sigmoid on bf16 → bf16, bf16 × bf16 → bf16 (G cuda.py:787-829)  [T, 4096]
  y  = o Wo                                  # prompt rows MXFP8, generated rows W4A16; TP: all-reduce
  h  = h + [rms(y, 1e-8) · [1 + w_postattn]]       # post_attention_layernorm, ε = post_norm_eps 1e-8
  m  = [rms(h, 1e-5) · [1 + w_preffn]]             # pre_feedforward_layernorm
  u  = [silu(m Wgate) ⊙ (m Wup)]             # gate‖up W4A4, both fp32 (× α, unrounded), one rounding (CB nvfp4_gated_gemm.py:40-45)
  z  = u Wdown                               # W4A4 (input u → NVFP4 with its own 1/input_scale), TP: all-reduce
  h  = h + [rms(z, 1e-8) · [1 + w_postffn]]        # post_feedforward_layernorm
hN = [rms(h, 1e-5) · w_final]                # final norm: weight as is, no +1
logits = 20 · tanh(([hN Whead] · 0.19611613513818404) / 20)    # the head's bf16 output, then fp32 (G model.py:690-694)
```

- Scale: `MI` multiplies the normed q by 3.87 (`43.7840518911 / √128`, 3.87f in fp32) and rounds to bf16 before RoPE;
  SDPA runs at its default 1/√128 (`SG` folds 3.87 into the softmax scale instead — not followed).
- Norm weights: the four per-layer norms store an offset (`x · (1 + w)`; the converter adds 1.0 to the bf16 weight in
  bf16); the final norm stores the scale itself.
- Residual: one bf16 stream; the reference adds in bf16 after each post-norm (the engine too). (`MI`'s note: 1.5 was
  trained with an fp32 residual stream and runs with a bf16 one, as here.)
- RoPE: GPT-J-interleaved on the native weights (`MI` re-interleaves the HF rows), NEOX on the HF export — this
  checkpoint is the HF export (`model.language_model.*` names) → NEOX half-split here: the same rotation.
- Attention sink, attention softcap, biases: none.

## KV and state a sequence

| layer kind | rows | bytes a token (all heads) | TP2 placement |
|---|---|---|---|
| S × 39 | window ring: 2048 + the round's block / verify rows | 1,024 B a layer bf16 → ring ≈ 80 MiB a slot (2,112 rows) | kv head 1 per rank (q heads 16 per rank) |
| G × 13 | every position | 288 B a layer NVFP4 = 3,744 B (`kv_dtype` bf16: 1,024 B a layer = 13,312 B) | kv head 1 per rank (no position split needed) |

TP2 splits by heads (2 kv heads → 1 a rank, each rank its 16 q heads): no attention merge across ranks. TP1 holds both.

## Logits, sampling, stop

- Head: vocab split by rank (101,024 rows each at TP2), the W4A16 head's fp32 sums rounded to bf16 (`MI`'s head
  output), then `20 · tanh(x · 0.196 / 20)` in fp32 per row (monotone: top-k candidates unchanged, values change).
- Defaults (`generation_config.json`, model card): T 1.0, top_p 0.95, top_k 64, `do_sample` true. Stop ids 200001,
  200008. `<|eom|>` (200007) ends a message, not the turn: the model goes on with `<|start|>assistant to=…`.

## Chat format (checkpoint `chat_template.jinja`, 17,034 B, copied token for token in stage 2)

- `<|begin_of_text|><|start|>system<|message|>` + fixed preamble (maker line, knowledge cutoff 2026-02-28, current date,
  the caller's system text with "reasoning effort" renamed "reasoning strength", tool schemas, json_schema response
  format, `Reasoning strength: N.`, valid recipients) `<|eot|>`; user `<|start|>user<|message|>…<|eot|>`; tool results
  `<|start|>tool NAME<|message|><tool_output name="NAME">\n…\n</tool_output><|eot|>`.
- Assistant: recipient channels — `<|start|>assistant to=self<|message|>REASONING<|eom|>`, `to=commentary` (visible
  progress), `to=TOOL<|message|><atem:function_calls>\n<atem:invoke name="…">\n<atem:parameter name="k">v</atem:parameter>\n…`
  (one call a message, parallel calls = consecutive messages), final `to=user<|message|>…<|eot|>`. Generation prompt:
  `<|start|>assistant`.
- Effort: `reasoning_effort` ∈ low / medium / high / xhigh → `Reasoning strength:` 8 / 32 / 256 / 512, default xhigh;
  anything else raises. **No off level.** The template escapes caller text (`<|` → `< |`, `<image>` / `<video>`).
- Images: `<|patch|>` (200092) once per image in the text, the processor repeats it to the image's token count;
  video `<|video|>` (200091) (`SG/configs/muse_glimmer_processing.py:437-497`).
- Parsers (stage 2 port): vLLM `VL/reasoning/muse_reasoning_parser.py` + `VL/tool_parsers/muse_tool_parser.py` with the
  Glimmer profile (`muse_glimmer_*_parser.py`: reasoning recipients `self`; content `None`/`user`); SGLang equivalent
  `SG/parser/reasoning_parser.py:2523` `MuseGlimmerDetector`, `SG/function_call/muse_glimmer_detector.py`.

## DFlash-2 drafter (`meta-models/…-NVFP4-assistant`)

Config: Qwen3-style, hidden 6656, 5 layers, 32 q / 8 kv heads × 128, inter 19968, RoPE θ 5e5, all layers
`sliding_attention` window 2048, **non-causal** (`is_causal` false), block 16, mask token 201818, taps
`target_layer_ids` [1, 13, 25, 37, 49], conv taps 2 group 16 (416 groups), selector rank 256 top 16. Format
`W4A16_NVFP4` on q/k/v/o, MLP and `fc`; BF16: conv `kernel_projection` [1664, 6656] + `base_kernel` [2, 2, 6656],
selector `hidden_projection` [256, 6656], codebooks [202048, 256] × 2, norms. No embedding / head of its own: it uses
the target's NVFP4 embedding (raw — **without** the target's embed_norm: `TF:416-418` "Dflash implem needs to embed
without the norm"; vLLM `qwen3_dflash2.py` `embed_input_ids × input_embedding_scale (1.0)`) and the target's NVFP4
head.

Forward (vLLM `VL/model_executor/models/qwen3_dflash2.py` + `VL/v1/worker/gpu/spec_decode/dflash2/speculator.py`;
unchanged in the parts GLM-5.3-Flash ported from vLLM `1b9e16f` except optional watermarking and the head-dtype cast):
- Context rows: the target's residual **after** layers 1, 13, 25, 37, 49 (SG captures "before layer i + 1",
  `SG/speculative/dflash_utils.py:314-328`) → concat [5 · 6656] → `fc` (NVFP4) → `hidden_norm` → each draft layer's
  K/V for those positions (ring of 2048 + block per slot).
- Block rows: anchor token + 15 mask tokens, embedded raw; 5 layers of x = norm(res) → conv(side 0) → attention
  (q/k RMSNorm with weight, RoPE, non-causal over context + block within the window) → conv(side 1) → residual; same
  around the MLP. Final `norm`.
- Candidates: target head on the block rows; the top 16 a row by **raw** logit (the draft config has no
  `output_multiplier` / softcap, so neither runtime applies the target's 0.196 · softcap here: vLLM
  `qwen3_dflash2.py:549-575`, SGLang `SG/models/dflash.py:2295-2299`) → scores
  `S[t][p][c] = u_c + Σ_r (A[prev_p][r] · hp[r]) · B[c][r]` (`_score_edges_reference`, `qwen3_dflash2.py:440-464`) →
  one walk from the anchor (greedy: argmax; sampled: softmax(S/T) over the 16).
- Accept: the target verifies the block (≤ 16 rows) with the request's sampling; the official `num_speculative_tokens`
  15 is the block (not a knob, vLLM recipe). The engine keeps the common rule (no fixed count, CLAUDE.md §4 ①–⑤).
- Precision (`MI`: `G/model/dflash2.py:31-86`, `G/loaders/dflash_loader.py:476-535`, `G/export/export_dflash.py:399,
  1525`, `G/model/dflash_model.py:553-568`): the linears W4A16 with weights decoded `bf16(fl(e2m1 · fl(e4m3 ·
  weight_scale_2)))`; the convolution's coefficients `base + delta` and taps in fp32, one bf16 rounding; the selector
  scores kept fp32; the KV rings bf16; the 16 candidates ranked on the head's bf16 values (ties: the lower id). The
  drafter changes proposals only: the target's verification decides the output.

## Vision (stage 2 detail; formulas from `SG/models/muse_glimmer.py:437-1100`, 1.5 deltas from `SG`/`VL` PRs; `MI`'s
resize and RoPE tables — its tower weights are not used, see Precision)

- Patches: image resized (aspect kept) to a grid of 28-px units, ≤ 4096 units (`max_image_tokens`, processing
  `:37-75, :125-140`) → tokens ≤ 4096 after the 2×2 merge, ViT patches ≤ 16,384; resized with LANCZOS on uint8
  (`MI` `vision/preprocess.h:227-383`, the processor's `resample: 1`); the frame is repeated to the temporal
  patch 2; pixels `(x/255 − 0.5)/0.5`, bf16. Video: 2 fps (≤ 600 frames), pad frames to even, LANCZOS resize to ≤ 256
  tokens a frame group with unit 14·2·2 (`:290-436`).
- Patch embed (bf16 linear 1176 → 1536) + learned 32×32 position grid, bilinear resample with **`ij`** indexing in 1.5
  (`use_ij_pos_encoding`; 1.0 used `xy`, `SG:437-509`) → `ln_pre` → 50 blocks (LayerNorm 1e-5, attention with qkv bias,
  2D RoPE θ 1e4 over (w + 1, h + 1) halves — cos / sin computed in double, kept fp32 (`MI` `vision/preprocess.h:455-488`) — window blocks of 448 px = 32×32 patches as separate sequences, full blocks
  per image; GELU MLP 8960) → `ln_post` → (video: 2×2 mean in fp32) → pixel shuffle 2×2 → 6144 → adapter
  `gelu(gelu(x W1) W2)` (bf16, 6144 → 4096 → 4096) → `vision_projection` 4096 → 6656 → weightless RMSNorm
  (`perception_emb_norm`, 1e-5) → replaces the `<|patch|>` rows' embeddings (no embed_norm on them: `TF:885`,
  `VL:1878`; SGLang re-norms the whole input — an extra rounding of a unit-RMS row, not followed).
- Chunked: ≤ 16,384 patches a ViT call, video split on temporal-group boundaries (exact, `SG:827-855`).

## Not on sm_121 in the official stacks (we write it)

`MI`'s CUDA NVFP4 build stops at SM120 (its SM121 entry is the INT4 build); its Triton kernels (FP4 / MXFP8
`dot_scaled`, the NVFP4 KV attention) are not run here. TRT-LLM GenMHA NVFP4 KV attention and FlashInfer FP4 cubins are
SM100; SGLang on SM12x falls back to Marlin W4A16 for every FP4 linear. Everything here is written in the engine's own
kernels, with `MI`'s arithmetic.
