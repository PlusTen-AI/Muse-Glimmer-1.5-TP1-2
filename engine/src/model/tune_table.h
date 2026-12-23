// tune_table.h — Muse Glimmer 1.5: P900 tune's table (core/tune.h), read by the build. The calls below are the NVFP4
// W4A16 Lins of a TP2 rank's decode-kind steps (kLinMid, per form and rows ≤ 256: P2924 lin_mid's launch shapes, the
// decode kernel — also with its half-size chunks — or P004): the target's q ‖ k ‖ v ‖ gate and o_proj in muse's form 2
// (verify rows; q ‖ k ‖ v ‖ gate read from L2 — P350 prefetches it during the previous FFN's all-reduce), the DFlash-2
// drafter's in form 1 (block rows 16 · B; fc on a verify step's context rows; split 1: core/drafter.cc nvfp4_of). Forms
// 1 / 2 run the same kNvMu kernels: one key (o_proj's shape is the target's and the drafter's). lm_head (fp32 out) and
// the drafter's k / v have no P2924 shape (too many / too few tiles): only the decode kernel's chunks to choose. Not
// here (tune.py): the prompt rows (MXFP8 — below, by hand).
// TP1's calls (glspeed3 12-23, results/runs/2026-12-23-glspeed/glspeed3.md): the same calls at world 1 (heads, the
// drafter's columns and the vocabulary whole; no P350 prefetch at world 1: q ‖ k ‖ v ‖ gate timed cold) — measured on
// their own (the TP2 rows above stay as glspeed2 measured them), merged here.
// P4734 / P4736's MXFP8 prompt projections (kGemmPf, kGemmMxfp8A8: mx8pf_forward / mx8pf_gemm) below 513 rows — by
// hand from engine/tests/test_mx8pf.py --small (glspeed3 12-23, B: cold weights, every tile == lin_forward_mx8
// bitwise; a row where its tile beat the rule's — cfg 1, 128 × 64 — by ≥ 3 % at the range's top M): kept above the
// mark, tools/tune.py leaves them as they are (pf ranges here are the projection's M: a lane's or the step's rows).
PLUS_TUNE(3, 3, 4352, 6656, 0, 1, 128, 3)
PLUS_TUNE(3, 3, 4352, 6656, 0, 129, 256, 6)
PLUS_TUNE(3, 3, 4352, 6656, 0, 385, 512, 6)
PLUS_TUNE(3, 3, 6656, 2048, 0, 65, 128, 0)
PLUS_TUNE(3, 3, 6656, 2048, 0, 257, 512, 6)
PLUS_TUNE(3, 3, 8704, 6656, 0, 65, 128, 6)
PLUS_TUNE(3, 3, 8704, 6656, 0, 129, 256, 3)
PLUS_TUNE(3, 3, 8704, 6656, 0, 257, 512, 6)
PLUS_TUNE(3, 3, 6656, 4096, 0, 65, 128, 6)
PLUS_TUNE(3, 3, 6656, 4096, 0, 257, 512, 6)
// By hand after tools/tune.py (12-23, results/runs/2026-12-23-glspeed/glspeed2.md): dfl.fc's 41 … 64-row row (pick 21,
// unit 560 → 360 µs) left out — the step A/B at 48 rows, where it is the table's only difference, read +0.3 ms.
// tools/tune.py measures the same-bit candidates on one GPU with random weights and rewrites the rows after its mark
// (edit the calls only).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_CALL("attn.qkvg", lin, nvfp4, "4352", 6656, bf16, "dec", f2w, 0)
PLUS_TUNE_CALL("attn.o / dfl.o", lin, nvfp4, "6656", 2048, bf16, "dec", f2, 0)
PLUS_TUNE_CALL("dfl.q", lin, nvfp4, "2048", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.conv", lin, nvfp4, "1664", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.gate‖up", lin, nvfp4, "19968", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.down", lin, nvfp4, "6656", 9984, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.fc", lin, nvfp4, "3328", 33280, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.k / dfl.v", lin, nvfp4, "512", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("lm_head", lin, nvfp4, "101024", 6656, f32, "dec", f2, 0)
PLUS_TUNE_CALL("attn.qkvg TP1", lin, nvfp4, "8704", 6656, bf16, "dec", f2, 0)
PLUS_TUNE_CALL("attn.o / dfl.o TP1", lin, nvfp4, "6656", 4096, bf16, "dec", f2, 0)
PLUS_TUNE_CALL("dfl.q TP1", lin, nvfp4, "4096", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.conv TP1", lin, nvfp4, "3328", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.gate‖up TP1", lin, nvfp4, "39936", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.down TP1", lin, nvfp4, "6656", 19968, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.fc TP1", lin, nvfp4, "6656", 33280, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("dfl.k / dfl.v TP1", lin, nvfp4, "1024", 6656, bf16, "dec", f1, 1)
PLUS_TUNE_CALL("lm_head TP1", lin, nvfp4, "202048", 6656, f32, "dec", f2, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)
PLUS_TUNE(5, 5, 4352, 6656, 0, 25, 40, 1)
PLUS_TUNE(5, 5, 6656, 2048, 0, 1, 8, 11)
PLUS_TUNE(5, 5, 6656, 2048, 0, 9, 16, 12)
PLUS_TUNE(5, 5, 6656, 2048, 0, 25, 32, 11)
PLUS_TUNE(5, 5, 2048, 6656, 0, 49, 64, 1)
PLUS_TUNE(5, 5, 2048, 6656, 0, 193, 256, 11)
PLUS_TUNE(5, 5, 1664, 6656, 0, 49, 64, 1)
PLUS_TUNE(5, 5, 1664, 6656, 0, 65, 80, 12)
PLUS_TUNE(5, 5, 1664, 6656, 0, 81, 128, 21)
PLUS_TUNE(5, 5, 1664, 6656, 0, 193, 256, 11)
PLUS_TUNE(5, 5, 19968, 6656, 0, 49, 64, 1)
PLUS_TUNE(5, 5, 6656, 9984, 0, 1, 8, 1)
PLUS_TUNE(5, 5, 6656, 9984, 0, 9, 24, 11)
PLUS_TUNE(5, 5, 6656, 9984, 0, 33, 40, 11)
PLUS_TUNE(5, 5, 3328, 33280, 0, 25, 32, 11)
PLUS_TUNE(5, 5, 3328, 33280, 0, 33, 40, 12)
PLUS_TUNE(5, 5, 3328, 33280, 0, 65, 80, 11)
PLUS_TUNE(5, 5, 512, 6656, 0, 49, 64, 1)
PLUS_TUNE(5, 5, 101024, 6656, 1, 49, 64, 1)
PLUS_TUNE(5, 5, 8704, 6656, 0, 17, 24, 11)
PLUS_TUNE(5, 5, 6656, 4096, 0, 1, 16, 1)
PLUS_TUNE(5, 5, 6656, 4096, 0, 17, 32, 11)
PLUS_TUNE(5, 5, 4096, 6656, 0, 25, 32, 11)
PLUS_TUNE(5, 5, 3328, 6656, 0, 25, 40, 1)
PLUS_TUNE(5, 5, 3328, 6656, 0, 41, 64, 22)
PLUS_TUNE(5, 5, 3328, 6656, 0, 65, 80, 11)
PLUS_TUNE(5, 5, 3328, 6656, 0, 129, 160, 11)
PLUS_TUNE(5, 5, 39936, 6656, 0, 49, 64, 1)
PLUS_TUNE(5, 5, 6656, 19968, 0, 1, 8, 11)
PLUS_TUNE(5, 5, 6656, 19968, 0, 9, 16, 1)
PLUS_TUNE(5, 5, 6656, 19968, 0, 17, 24, 11)
PLUS_TUNE(5, 5, 6656, 19968, 0, 33, 40, 11)
PLUS_TUNE(5, 5, 6656, 33280, 0, 1, 8, 1)
PLUS_TUNE(5, 5, 6656, 33280, 0, 9, 24, 11)
PLUS_TUNE(5, 5, 6656, 33280, 0, 33, 40, 11)
PLUS_TUNE(5, 5, 1024, 6656, 0, 49, 64, 1)
PLUS_TUNE(5, 5, 202048, 6656, 1, 49, 64, 1)
