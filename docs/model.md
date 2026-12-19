# Muse Glimmer 1.5 30B (NVFP4) — what one forward pass computes

The math this engine implements, written 2026-12-19 from the model maker's own code (nothing run). Sources, each
pinned (code under `ref/`, git-ignored):

| tag | what | commit |
|---|---|---|
| `SG` | SGLang PR #59492 "Muse glimmer 1.5 — draft changes" (Meta; the guide's recommended NVFP4 + DFlash-2 runtime), head `ruanslv/sglang` | `871b8b40bbc70334b8384e1d7f8f60dcc05a7b00` (base `aac935ce`) |
| `VL` | vLLM PR #75696 (same author), head `ruanslv/vllm` | `9a768a06047ee64ea7c9b8598d4f3c67e3174162` |
| `TF` | transformers `models/muse_glimmer` (the HF reference the vLLM port says it matches; 1.0 vision position grid only) | `6829bfa6a398c5c0cfab26a4f652586c2a2641c2` |
| `GS` | `meta-models/Muse-Glimmer-1.5-30B` `GETTING_STARTED.md` (official serving commands) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| ckpt | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (5 shards, 17.43 GB) | `10be8b0abc62ea899ac715f7d9ad29517b203604` |
| draft | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (1 file, 1.87 GB) | `29586efd3008f8df8f0c6fd573ec283e3cd85e43` |
| other | exllamav3 v1.7.1 `architecture/muse_glimmer*.py`, `dflash2.py` (cross-check only) | v1.7.1 |

Paths: `SG/` = `python/sglang/srt/`, `VL/` = `vllm/`, `TF/` = `src/transformers/models/muse_glimmer/`. Where `SG`,
`VL` and `TF` differ only in rounding placement, the engine is free (common rules §1); where they differ in behaviour it
is written below. The QAT spec shipped in the checkpoint (`qat_quantization_spec.json`) describes the trained recipe;
the serving package (config + scales) is what the official runtimes load.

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

## Precision (the reference precision = the official serving path)

| tensors | stored (header) | official compute | engine |
|---|---|---|---|
| `mlp.{gate,up,down}_proj` (52 × 3) | NVFP4: e2m1 codes U8 [N, K/2], e4m3 `weight_scale` [N, K/16], F32 `weight_scale_2`, F32 `input_scale` (static) | label `NVFP4` = **W4A4**: x → NVFP4 with the static global `1/input_scale` (gate‖up share `max(input_scale)`), 16-element e4m3 block scales, e2m1 RN, FP4 MMA, α = `input_scale · weight_scale_2` (`SG/layers/quantization/modelopt_quant.py:2098-2124, 2318-2349`). **But** `SG/arg_groups/model_overrides/muse_glimmer.py:18` switches the FP4 runner to Marlin on SM12x (`is_sm120` = capability major 12, `SG/utils/device.py:333`, so GB10 included) → Marlin ignores `input_scale` (`modelopt_quant.py:2293`): **W4A16** there | decision D2 (plan): W4A4 (label) |
| `self_attn.{q,k,v,gate,o}_proj`, `lm_head` | NVFP4 codes + scales, no `input_scale` | label `W4A16_NVFP4`: bf16 activations, weights e2m1 · e4m3 · g (`modelopt_quant.py:2357-2370`, `:2397-2520`) | W4A16 |
| `embed_tokens` | NVFP4 (`W4A16_NVFP4`) | gather + dequant: `bf16(e2m1 · fp32(e4m3) · g)` per element (`modelopt_quant.py:831-855`) | same |
| norms (4 a layer, final), vision LN | BF16 | fp32 math, see below | same |
| vision `attn.{q,k,v,proj}`, `mlp.fc2` (250) | MXFP8: e4m3 weights, U8 E8M0 `weight_scale_inv` [N, K/32], no input scale | MXFP8 **W8A8**, dynamic 1×32 activations (`modelopt_quant.py:1000-1048` mxfp8 config) | W8A8 |
| vision `mlp.fc1` (50) | NVFP4 | W4A16 | W4A16 |
| vision patch embed, pos table, adapter fc1/fc2, `vision_projection` | BF16 | bf16 | bf16 |
| KV cache | — | **bf16 by default** (`GS` both runtimes: `--kv-cache-dtype bf16` / `auto`; spec: "engines keep the KV cache in bfloat16 unless NVFP4 KV … is enabled at runtime"). Opt-in: NVFP4 on the 13 G layers (SGLang `--kv-cache-dtype nvfp4`: G NVFP4 + S bf16 = the QAT recipe; vLLM `nvfp4_swa_fp8`: + S layers FP8) | bf16; NVFP4 G = loss proposal L1 |

NVFP4 KV format (the QAT recipe, `qat_quantization_spec.json` `kv_cache`; layout `SG/layers/quantization/nvfp4_kv_cache.py`):
per token, per kv head, along head_dim: 64 B e2m1 codes + 8 e4m3 block scales (block 16), global scale fixed 1.0;
K after qk-norm (G layers have no RoPE), V straight from v_proj. 3,744 B a token over the 13 G layers vs 13,312 B bf16.

The QAT recipe trained the MLP with a **dynamic per-token** global scale `2688 / row_amax` (spec `activations.mlp`);
the serving package replaced it with calibrated static `input_scale` and every official W4A4 path loads the static one.
The engine follows the package (the label), not the training recipe.

## One forward (text)

Notation: `rms(x, ε) = x · (mean(x²) + ε)^-½` in fp32; `[ ]` = a bf16 rounding the reference makes (TF / VL);
the engine may move roundings, not change formulas.

```
h0 = [rms(E[t], 1e-5)]                       # E = dequantized NVFP4 row; weightless "embed_norm" (TF:414-424, VL:1611-1631)
for l in 0..51:
  a  = [rms(h, 1e-5) · (1 + w_in)]           # input_layernorm, (1+w) in fp32 then one rounding (TF:108-122)
  q  = a Wq  [T, 32, 128]; k = a Wk [T, 2, 128]; v = a Wv [T, 2, 128]          # W4A16
  q  = [rms(q, 1e-5) · 3.87]; k = [rms(k, 1e-5)]   # weightless per head, fp32 (TF:316-317, VL:1516-1522)
  if S layer: q, k = rope_neox(q, k, pos, θ = 5e5, dim 128)   # half-split pairs: the HF export permuted q/k (VL:17-23)
  o  = softmax(q kᵀ / √128 + mask) v                           # fp32 softmax; GQA 16:1; no attention softcap
       S: keys j ∈ [i − 2047, i] (window 2048 incl. self; SG:124 `sliding_window − 1`, VL:1504) · G: all j ≤ i
  o  = o ⊙ σ(a Wg)                           # gate reads the layer's normed input a (TF:344, VL:1531)  [T, 4096]
  y  = o Wo                                  # W4A16, TP: all-reduce
  h  = h + [rms(y, 1e-8) · (1 + w_postattn)]       # post_attention_layernorm, ε = post_norm_eps 1e-8
  m  = [rms(h, 1e-5) · (1 + w_preffn)]             # pre_feedforward_layernorm
  u  = silu(m Wgate) ⊙ (m Wup)               # gate‖up W4A4 (input m → NVFP4 with 1/input_scale)
  z  = u Wdown                               # W4A4 (input u → NVFP4 with its own 1/input_scale), TP: all-reduce
  h  = h + [rms(z, 1e-8) · (1 + w_postffn)]        # post_feedforward_layernorm
hN = [rms(h, 1e-5) · w_final]                # final norm: weight as is, no +1 (TF:443, SG:403-404)
logits = 20 · tanh((hN Whead) · 0.19611613513818404 / 20)      # TF:1157-1162, VL:1923-1927
```

- Scale: `SG` folds 3.87 into the softmax scale (`qk_scale_factor · √128 / 128`, `SG/configs/muse_glimmer.py:208`,
  `SG/models/muse_glimmer.py:190`); `TF`/`VL` multiply q by 3.87 after the norm and round to bf16. Same formula.
- Norm weights: the four per-layer norms store an offset (`x · (1 + w)`; SGLang adds 1.0 at load,
  `SG/models/muse_glimmer.py:86-91, 1003`); the final norm stores the scale itself.
- Residual: one bf16 stream; the reference adds in bf16 after each post-norm. Free to keep fp32 between (rounding
  placement).
- RoPE: GPT-J-interleaved on the native weights, NEOX on the HF export (q/k rows permuted) — this checkpoint is the
  HF export (`model.language_model.*` names) → NEOX half-split (`SG/configs/muse_glimmer.py:209` sets it for HF
  configs; `VL:1486-1488`; exllamav3 `RopeStyle.NEOX`). cos / sin from fp32 `pos · inv_freq`, inv_freq =
  θ^(−2i/128).
- Attention sink, attention softcap, biases: none.

## KV and state a sequence

| layer kind | rows | bytes a token (all heads) | TP2 placement |
|---|---|---|---|
| S × 39 | window ring: 2048 + the round's block / verify rows | 1,024 B a layer bf16 → ring ≈ 81 MiB a slot (2,128 rows) | kv head 1 per rank (q heads 16 per rank) |
| G × 13 | every position | 1,024 B a layer bf16 = 13,312 B (NVFP4: 3,744 B) | kv head 1 per rank (no position split needed) |

TP2 splits by heads (2 kv heads → 1 a rank, each rank its 16 q heads): no attention merge across ranks. TP1 holds both.

## Logits, sampling, stop

- Head: vocab split by rank (101,024 rows each at TP2), fp32 logits from the W4A16 head; scale + softcap per row in the
  sampling prologue (monotone: top-k candidates unchanged, values change).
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

## Vision (stage 2 detail; formulas from `SG/models/muse_glimmer.py:437-1100`, 1.5 deltas from `SG`/`VL` PRs)

- Patches: image resized (aspect kept) to a grid of 28-px units, ≤ 4096 units (`max_image_tokens`, processing
  `:37-75, :125-140`) → tokens ≤ 4096 after the 2×2 merge, ViT patches ≤ 16,384; the frame is repeated to the temporal
  patch 2; pixels `(x/255 − 0.5)/0.5`, bf16. Video: 2 fps (≤ 600 frames), pad frames to even, LANCZOS resize to ≤ 256
  tokens a frame group with unit 14·2·2 (`:290-436`).
- Patch embed (bf16 linear 1176 → 1536) + learned 32×32 position grid, bilinear resample with **`ij`** indexing in 1.5
  (`use_ij_pos_encoding`; 1.0 used `xy`, `SG:437-509`) → `ln_pre` → 50 blocks (LayerNorm 1e-5, attention with qkv bias,
  2D RoPE θ 1e4 over (w + 1, h + 1) halves, window blocks of 448 px = 32×32 patches as separate sequences, full blocks
  per image; GELU MLP 8960) → `ln_post` → (video: 2×2 mean in fp32) → pixel shuffle 2×2 → 6144 → adapter
  `gelu(gelu(x W1) W2)` (bf16, 6144 → 4096 → 4096) → `vision_projection` 4096 → 6656 → weightless RMSNorm
  (`perception_emb_norm`, 1e-5) → replaces the `<|patch|>` rows' embeddings (no embed_norm on them: `TF:885`,
  `VL:1878`; SGLang re-norms the whole input — an extra rounding of a unit-RMS row, not followed).
- Chunked: ≤ 16,384 patches a ViT call, video split on temporal-group boundaries (exact, `SG:827-855`).

## Not on sm_121 in the official stacks (we write it)

TRT-LLM GenMHA NVFP4 KV attention and FlashInfer FP4 cubins (SM100); SGLang on SM12x already falls back to Marlin
W4A16 for every FP4 linear. Everything here is written in the engine's own kernels.
