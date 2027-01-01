"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). Import has no side effects, stdlib only.

Muse Glimmer 1.5 30B, world 1 (one GB10) | 2 (TP2). Two weight forms, one engine, picked from the weights folder: a
FITQ 2.0 pack of the BF16 original (fitq_manifest.json present — FORM; the recommended FITQ2 4.5 pack is the default
download since 1.2.0) or Meta's NVFP4 checkpoint (./start.sh download nvfp4). The engine's numbers below that are not the checkpoint's
are first estimates (marked): the first load measures them (engine/tests/mem_report.py, step_prof) and replaces them."""

# the banner's engine name
NAME = "meta-models/Muse-Glimmer-1.5"

# the model's positions (config.json text max_position_embeddings 1,048,576; the card: "Context length 1M+")
MAX_CONTEXT = 1048576

# ranks (cluster.world) the engine builds for (one engine, TP1 and TP2 from the start; world 1 needs the
# common world-1 path, branch tp1)
WORLDS = (1, 2)

# drafts a round: the DFlash-2 assistant's block 16 − 1 (vLLM's recipe: num_speculative_tokens 15, "not a tuning
# knob: the head has block_size 16 and slot 0 re-presents the last accepted token"). How many a round verifies is the
# drafter rule's (12-13: by the sequences and the drafter's confidence, the round-cost table — s2d / S5)
DRAFTS = 15


def _patch_on(name):
    """a patch's state as the engine takes it: patches.def's default, then XX_PATCHES (the launcher sets it from
    [patches]; the last word for a name wins)"""
    import os
    import names     # (server/names.py, stdlib only)
    import settings  # (server/settings.py, stdlib only)
    on = bool(settings.patch_names().get(name, False))
    for w in os.environ.get(names.env("PATCHES"), "").split(","):
        w = w.strip()
        if w.lstrip("+-") == name:
            on = not w.startswith("-")
    return on


# P3390 dfl_block32: the drafter's forward over a 32-row block — 31 drafts a round (greedy sequences verify up to 31,
# sampled ones up to 15: the engine's model/dfl_len.h); the engine checks DRAFTS against the patch at init
BLOCK32 = _patch_on("dfl_block32")
if BLOCK32:
    DRAFTS = 31
# the drafter (init's cfg.draft.kind, draft_init's kind): the checkpoint's DFlash-2 assistant (EXTRA_FILES below);
# without its files the server decodes plainly (patch dflash2 off)
DRAFTER = "dflash2"
# rows of one sequence in one verify step at most (the engine's kMaxSeqRows): a P168 copy round's (decode.copy_rows ≤ 64:
# serve.model.toml); a DFlash-2 round's ≤ 16 (the last token + 15 drafts) — every cache row is positional (the window
# rings hold 2048 + 64 rows, the drafter's 2048 + 16 + 64), nothing rolls back
VERIFY_ROWS = 64
# the DFlash-2 drafts are drawn from its own distribution when a sequence samples (GLM's DFlash2 frame, the same
# selector walk — s2d confirms)
PROB_DRAFTS = True
# engine binding methods after init: none (the vision tower is made by init on the rank that holds it — the engine
# needs its weights before it drops the shards' pages)
INIT_CALLS = ()

# tests (engine/tests: ext.prompts): the reference dump's prompt ids when tools/ref's prompts.json is missing (s1's N2)
PROMPTS_FALLBACK = "/work/dumps/ref/meta.json"
# tests (conc_prof.py): the drafter's stage names start with this; the profile request thinks (the template's default)
DRAFT_PREFIXES = ("dfl.",)
CHAT_THINKING = True
# tests (patch_screen.py): patches it does not flip in-process — the common ones, then the model's
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin12_prefill": "load (the prefill linears' bf16 copy is not uploaded)",
    "copy_draft": "server (scheduler: copy drafts)",
    "dflash2": "init (the drafter loaded at start)",
}


# The drafter rule (12-13; engine model/dfl_len.h): a round's verify rows chosen together, one at a time while each
# raises the round's expected tokens per ms — ms(B sequences, R verify rows) from this round-cost table, a draft's value
# Π q-probabilities of the drafts before it × the conditional rate of its index; without a table (more sequences than
# its rows) each sequence by P684 / P809's stopping rule with DRAFT_TH. Only the drafts a round verifies change: the
# tokens are plain decoding's (greedy) or the same distribution (sampled).
# Measured 12-23 (glspeed4, 1.1.0 + P900's tables, P4734 / P4735 / P4736 / P4738 — glim u5's way, 12-19): step_prof
# --seqs at --ctx 8192, thinking on, prose + code at the serving sampling, one load a world — world 2 on A–B (--seqs
# 1,4,8,16, 16 slots), world 1 on B (--seqs 1,4,8, 8 slots); the verify step's wall by its rows ([width], prose: B
# sequences × 1 … 16 rows), the rest of a round (draft + accept + commit under the earlier table, the mean of prose and
# code) and the rates below (results/runs/2026-12-23-glspeed/node5: measure-w2.log, cost-w1.log; P2931 is off below
# 23,040 — the 8K steps are its base). Against 12-19's: the steps +0.3 … +3.1 ms (world 2 B 16 R 96), the rest of a
# B 8 / 16 round +1 … +2 ms; the rule's picks with the new table vs 12-19's, the same run in turns (8K, B 1 / 4 / 8 or
# 16, prose + code): world 1 rows a round and round walls within 1 % at every B (rounds-w1.log); world 2 rows a round
# the same but B 16 code 85.9 → 78.2, round walls 0 … −2.4 % (rounds-w2-r0.log); greedy replies the same tokens
# (greedy-w1 / w2-r0); patch_check / golden of both worlds unchanged. World 2 R 128 → 144 +17 ms and world 1 R 32 → 36
# +7 ms are still the steps the rule stops before (the FFN's W4A4 decode GEMMs past 128 / 32 rows).
ROUND_VERIFY_MS = {                                                                                       # world 2
    1: ((1, 37.02), (2, 37.33), (3, 37.61), (4, 37.83), (5, 38.11), (6, 38.23), (7, 38.22), (8, 38.43), (9, 38.54),
        (10, 38.65), (11, 38.87), (12, 39.17), (13, 39.15), (14, 39.27), (15, 39.49), (16, 39.68)),
    4: ((4, 38.21), (8, 38.82), (12, 39.33), (16, 39.96), (20, 40.93), (24, 41.74), (28, 43.67), (32, 44.33),
        (36, 45.89), (40, 46.49), (44, 49.16), (48, 49.97), (52, 50.41), (56, 50.91), (60, 51.42), (64, 52.13)),
    8: ((8, 40.11), (16, 41.34), (24, 42.61), (32, 45.33), (40, 47.04), (48, 50.10), (56, 51.53), (64, 53.42),
        (72, 57.83), (80, 59.83), (88, 61.51), (96, 63.49), (104, 68.02), (112, 70.28), (120, 72.88), (128, 75.21)),
    16: ((16, 43.88), (32, 47.85), (48, 51.91), (64, 54.96), (80, 61.47), (96, 66.23), (112, 72.25), (128, 76.96),
         (144, 93.63), (160, 95.82), (176, 100.05), (192, 102.00), (208, 109.56), (224, 113.04), (240, 116.89),
         (256, 120.73))}
ROUND_REST_MS = ((1, 7.32), (4, 9.98), (8, 14.73), (16, 25.55))
ROUND_VERIFY_MS_W = {1: {                                                                                 # world 1
    1: ((1, 68.57), (2, 68.80), (3, 69.04), (4, 69.17), (5, 69.46), (6, 69.53), (7, 69.70), (8, 69.90), (9, 70.96),
        (10, 71.14), (11, 71.33), (12, 71.51), (13, 71.77), (14, 71.93), (15, 72.12), (16, 72.27)),
    4: ((4, 70.62), (8, 71.20), (12, 72.30), (16, 72.97), (20, 74.30), (24, 74.97), (28, 75.27), (32, 75.64),
        (36, 82.93), (40, 83.51), (44, 84.20), (48, 84.78), (52, 85.84), (56, 86.82), (60, 87.39), (64, 88.28)),
    8: ((8, 73.48), (16, 75.34), (24, 76.84), (32, 78.90), (40, 84.28), (48, 86.01), (56, 88.04), (64, 89.50),
        (72, 98.62), (80, 99.39), (88, 101.13), (96, 102.91), (104, 105.32), (112, 107.57), (120, 109.48),
        (128, 111.55))}}
ROUND_REST_MS_W = {1: ((1, 11.70), (4, 15.46), (8, 21.70))}
# The FITQ form's own (world 2; 12-28, mg15-fitq-c4, A–B): the same measure (step_prof --seqs 1,4,8,16 --reps 48
# --reps-at 1=96 at --ctx 8192, prose + code at the serving sampling, 16 slots) with P1401 + P1404 + P1406 … P1409 (A16
# verify ≤ 128 rows by fdk; past 128 rows the prompt GEMM: B 16 at 144 rows 191 ms — the steps the rule stops before):
# [width] prose and the rest of a round (draft + accept + commit, the mean of prose and code) — results/runs/
# 2026-12-28-mg15-fitq-c4/measure2-w2.log. The rates stay the NVFP4 form's (the drafter's, measured against it). World 1
# (12-28, mg15-rel, A alone, the merged 1.2.0 tree): the same measure at --seqs 1,4,8 (8 slots) — results/runs/
# 2026-12-28-mg15-rel/measure-w1.log.
# 12-30 (mg15-int: 1.2.6 + P2993 / P812 / P1427 / tt): every B row of both worlds measured again — step_prof --seqs
# 1,4,8,16 (TP2) / 1,4,8 (TP1), 8K, prose + code after think (results/runs/2026-12-29-mg15-spd/final/2-w2.log, 2-w1.log;
# rows and rest by final/gen_table.py). B 1 past 16 rows (P3390 / P4061: a lone sequence's 17 … 32; 01-01 mg15-spd28,
# step_prof --rows 16 … 32 at 8K, its 16 rows 76.10 against the table's 76.13 — session28 glim/logs/g2-tp1.log; world 2
# the same run's 16 rows 41.32 against 41.74: its points + 0.42 — glim/logs/g2-tp2.log)
ROUND_VERIFY_MS_FITQ_W = {
    1: {
        1: ((1, 72.66), (2, 72.89), (3, 73.09), (4, 73.30), (5, 73.50), (6, 73.47), (7, 73.61), (8, 73.87), (9, 74.60), (10, 74.90), (11, 75.12), (12, 75.32), (13, 75.50), (14, 75.72), (15, 75.93), (16, 76.13),
            (18, 78.32), (20, 78.81), (22, 79.44), (24, 79.94), (26, 80.90), (28, 81.18), (30, 81.48), (32, 81.93)),
        4: ((4, 75.70), (8, 76.48), (12, 77.64), (16, 78.42), (20, 80.75), (24, 81.68), (28, 82.81), (32, 83.86), (36, 88.69), (40, 89.58), (44, 98.11), (48, 99.31), (52, 110.87), (56, 112.89), (60, 115.04), (64, 116.81)),
        8: ((8, 79.81), (16, 81.77), (24, 84.93), (32, 87.41), (40, 92.20), (48, 102.17), (56, 114.88), (64, 118.63), (72, 159.29), (80, 162.46), (88, 168.73), (96, 171.94), (104, 209.44), (112, 212.52), (120, 216.21), (128, 219.43)),
    },
    2: {
        1: ((1, 38.26), (2, 38.33), (3, 38.50), (4, 38.58), (5, 38.86), (6, 38.81), (7, 38.75), (8, 39.04), (9, 39.49), (10, 39.79), (11, 40.08), (12, 40.36), (13, 40.95), (14, 41.28), (15, 41.75), (16, 41.74),
            (18, 43.85), (20, 44.20), (22, 44.74), (24, 45.20), (26, 45.93), (28, 46.38), (30, 46.89), (32, 47.51)),
        4: ((4, 39.11), (8, 39.98), (12, 41.17), (16, 42.23), (20, 45.34), (24, 46.23), (28, 47.87), (32, 48.56), (36, 53.22), (40, 53.69), (44, 58.52), (48, 59.97), (52, 63.66), (56, 64.46), (60, 66.86), (64, 68.46)),
        8: ((8, 42.47), (16, 44.78), (24, 47.98), (32, 50.24), (40, 54.50), (48, 59.92), (56, 65.26), (64, 69.39), (72, 93.69), (80, 97.40), (88, 101.05), (96, 103.44), (104, 117.94), (112, 120.25), (120, 123.27), (128, 125.82)),
        16: ((16, 47.93), (32, 53.70), (48, 62.97), (64, 72.73), (80, 99.95), (96, 106.31), (112, 124.01), (128, 129.27), (144, 196.98), (160, 200.08), (176, 204.08), (192, 209.93), (208, 218.60), (224, 225.12), (240, 230.30), (256, 236.62)),
    },
}
ROUND_REST_MS_FITQ_W = {1: ((1, 12.96), (4, 17.01), (8, 22.8)), 2: ((1, 8.03), (4, 10.96), (8, 15.44), (16, 25.98))}
# r_1 … r_15: r_j = a_j / a_{j−1} from the emitted-length histogram of whole chains (every draft verified: no table,
# P684 off; B 1 and 4, prose + code at the serving sampling, 576 sequence-rounds a world, 12-23) — each world its own
# measurement (world 1 emitted 1…16 137/115/105/67/37/29/15/16/9/7/4/7/2/1/2/23, world 2 137/138/97/69/41/42/15/9/8/3/3/
# 4/3/1/1/5: the rates past j ≈ 8 rest on few chains)
DRAFT_RATES = (0.762, 0.686, 0.678, 0.662, 0.696, 0.553, 0.712, 0.757, 0.714, 0.850, 0.824, 0.714, 0.700, 0.857,
               0.833)                                                                                     # world 2
DRAFT_RATES_W = {1: (0.762, 0.738, 0.676, 0.694, 0.757, 0.748, 0.826, 0.775, 0.836, 0.848, 0.897, 0.800, 0.929, 0.962,
                     0.920)}                                                                              # world 1
# th[2 …] — only without a table (GLM-5.3-Flash P3303's values)
DRAFT_TH = (0.45, 0.42, 0.40, 0.39, 0.39, 0.38) + (0.38,) * 8
# The check (drafter rule (5), glim u5 12-19, one load a world: prose + code at the serving sampling and at T 0, B 1 /
# 4 / the served slots, in turns against every draft verified — check-w2.log, w1.log): the table's rows give equal or
# more tokens a second at every B and temperature beyond the turns' noise (world 2 B 16: 607 / 648 tok/s vs 341 / 353 —
# prose / code, the serving sampling; B 4 268 / 299 vs 229 / 266; world 1 B 8 248 / 274 vs 223 / 244).


def _world(S):
    """the served world: S's cluster.world; S None (tests): the run's (XX_WORLD, else 2 — engine/tests/ext.py run_world)"""
    if S is not None:
        return int(S["cluster"]["world"])
    import os
    import names  # (server/names.py, stdlib only: the environment prefix)
    return int(os.environ.get(names.env("WORLD")) or 2)


def draft_args(S):
    """draft_init's args (docs/iface.md §1.2; engine/tests/bind/engine.cpp): round_cost (ms by B = 1 … slots and R = 0 …
    rmax verify rows, flattened — server/dspark_cost.py over the tables above: the world's own, the FITQ form's when
    the weights are a FITQ pack and the world has one), rmax, rate (r_1 …
    r_15, the world's own), th (drafts 2 …). S None (tests): the run's world's serving defaults (serve.model.toml [world.<N>] tables)."""
    import dspark_cost  # (common server/, stdlib only)
    w = _world(S)
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults(world=w)[0]
    slots = int(S["server"]["slots"])
    dc = S.get("decode", {})  # (decode.copy_shared: a shared round's copies reach the logit rows — max(slots × (drafts
    # + 1), copy_rows); the table's values for R ≤ slots × (drafts + 1) are the same either way)
    # (P3390: the table's rows stay slots × 16 — the measured widths' reach; a sequence's 17 … 32 rows fit inside it)
    rmax = dspark_cost.rmax_of(slots, min(DRAFTS, 15), dc.get("copy_rows", 0) if dc.get("copy") and dc.get("copy_shared") else 0)
    vm, rm = ROUND_VERIFY_MS_W.get(w, ROUND_VERIFY_MS), ROUND_REST_MS_W.get(w, ROUND_REST_MS)
    if w in ROUND_VERIFY_MS_FITQ_W and weights_form(S)[0] == "fitq":  # (the FITQ form's own steps)
        vm, rm = ROUND_VERIFY_MS_FITQ_W[w], ROUND_REST_MS_FITQ_W[w]
    if BLOCK32:
        vm = _b1_to_32(vm)
    return {"round_cost": dspark_cost.round_cost(slots, rmax, vm, rm), "rmax": rmax,
            "rate": list(DRAFT_RATES_W.get(w, DRAFT_RATES)), "th": list(DRAFT_TH)}


def _b1_to_32(vm):
    """P3390 (until its own B 1 widths past 16 are measured): B 1's 17 … 32 verify rows priced as B 4's step of the same
    rows less B 4's excess at 16 rows (the same M through the linears; B 1 past its measured 16 otherwise extends its last
    segment, ~0.2 ms a row — the steps at 17 … 32 rows are B 4's)"""
    one, four = list(vm[1]), vm.get(4)
    if not four or max(r for r, _ in one) >= 32:
        return vm
    e = dict(four)[16] - dict(one)[16]
    one += [(r, round(ms - e, 2)) for r, ms in four if 16 < r <= 32]
    return {**vm, 1: tuple(one)}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    w = _world(S)
    fq = w in ROUND_VERIFY_MS_FITQ_W and weights_form(S)[0] == "fitq"
    return "verify lengths by the round-cost table (drafter rule 12-13; measured %s, world %d)" % (
        "12-28, the FITQ form" if fq else "12-23", w)


# P3352 dfl_lrhead's factor (server/lrbuild.py, common — Mistral 5 Flash P3241's first-start build): the draft states'
# principal directions B = lr_b.bin (tools/draft_lowrank.py over the calibration replies' draft rows); the engine makes A
# from the pack's own head at attach (draft_lr). Cache key: the pack (its fitq_manifest.json's sha256) and the drafter's
# sha256 (EXTRA_FILES); not published yet (LR_RELEASE None: a first start makes it, ~minutes, then every start reuses it)
LR_PATCH, LR_TAG, LR_HIDDEN = "dfl_lrhead", "P3370", 6656
LR_FILES = ("lr_b.bin",)
LR_RELEASE = None


def lr_key(model_dir, rank, world, fmt):
    import hashlib
    import os
    with open(os.path.join(model_dir, "fitq_manifest.json"), "rb") as f:  # (the NVFP4 checkpoint: none — no factor)
        pack = hashlib.sha256(f.read()).hexdigest()
    return f"mg15-lr format {fmt} · pack {pack} · drafter {EXTRA_FILES[0]['sha256']} · rank {rank} world {world}"


def lr_release_ok(model_dir, ident):
    return False


class _Eng:
    """wrap's engine: every call forwarded, except draft_init — after it, P3352's factor attached or made
    (server/lrbuild.py), on every rank in step"""

    def __init__(self, eng, rank, S):
        self._eng, self._rank, self._S = eng, rank, S

    def __getattr__(self, name):
        v = getattr(self._eng, name)
        setattr(self, name, v)  # (the next lookup: a plain attribute)
        return v

    def draft_init(self, kind, args):
        import os
        import sys
        f = self._eng.draft_init(kind, args)
        import lrbuild
        main = sys.modules.get("__main__")
        md = getattr(getattr(main, "a", None), "model", None) or \
            "/models/" + os.path.basename(str(self._S["paths"]["weights"]).rstrip("/"))  # (server/main.py --model)
        lrbuild.run(self._eng, self._rank, self._S, md)
        return f


def wrap(eng, rank, S):
    """MODEL (server/main.py): the engine calls of every rank through _Eng (P3352's factor at draft_init)"""
    return _Eng(eng, rank, S)


# MODEL (control.py): rank 0's log lines ./start.sh shows while it waits — the first start's factor (server/lrbuild.py)
START_PROGRESS = r"^(.\[36m)?\[lr\]"


KV_DTYPES = ("fp8", "nvfp4", "bf16")


def kv_dtype(S):
    """[model] kv_dtype (the 13 global layers' K / V cache; the window layers' rings and the drafter's are bf16 either
    way): "fp8" (default, 12-26: e4m3 with unit scale, saturating — SGLang's --kv-cache-dtype fp8_e4m3 with no
    checkpoint scales), "nvfp4" (muse-inference's SM120 export, --kv-cache-dtype nvfp4 — e2m1 codes, an e4m3 scale a
    block of 16, unit global scale) or "bf16" (the global layers in bf16 too)"""
    kd = str(S.get("model", {}).get("kv_dtype", "fp8"))
    if kd not in KV_DTYPES:
        raise ValueError(f"model.kv_dtype {kd!r}: fp8, nvfp4 or bf16")
    return kd


# [model] ablit (default "" = off): OpenUncensored's refusal edit applied at run time — their
# Muse-Glimmer-1.5-30B-Uncensored's abliteration_edit.safetensors (@ c3dfca9f; published unchanged as
# Plus-Ten/Muse-Glimmer-1.5-Uncensored-Edit, ABLIT_RELEASE) (per layer and writer a unit v and a strength s: W' =
# (I − s v vᵀ) W on o_proj and down_proj of layers 0 … 51), as their card serves it: "Meta's own NVFP4 checkpoint,
# unchanged, with this edit applied in the forward pass" — the engine's boundaries take a − s·v·(vᵀa) on each branch's
# rows before the post norm (kernels/glue post_add_norm, model/load.h load_ablit). The weights stay as stored; off = the
# forward as always. The value: "on" (= ABLIT_PATH), the file relative to the checkpoint folder, a full path inside it,
# or a development path under /work; ./start.sh download fetches the release there when it is set.
ABLIT_RELEASE = ("Plus-Ten/Muse-Glimmer-1.5-Uncensored-Edit", "7607fbf3a621e1a87601e65deb42b91346a07fb5",
                 "abliteration_edit.safetensors", 6983184,
                 "75909a1e314cd9b379fbf9a9a6973b78fcfb25455551cf2d1df31442dc670888")
ABLIT_PATH = "ablit/abliteration_edit.safetensors"  # model.ablit "on": the file here in the checkpoint folder
ABLIT_SOURCE = "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored @ c3dfca9f"  # whose edit it is (the same bytes)
WORK_MOUNT = "/work"  # paths.work in every container (server/control.py run, tools/agent.sh)
_ablit_seen = {}      # (value, its container path, here) → ablit()'s answer: the file is hashed once a process


def _ablit_fail(msg):
    import sys
    import qlog
    r = getattr(getattr(sys.modules.get("__main__"), "a", None), "rank", None)
    qlog.fail("ablit", (f"rank {r}: " if r is not None else "") + msg)


def _ckpt_dir(S):
    """the checkpoint folder in the container: server/main.py's --model (the tests' too), else /models/<the name of
    paths.weights> (server/control.py's mount); "" when unknown"""
    import os
    import sys
    m = getattr(getattr(sys.modules.get("__main__"), "a", None), "model", None)
    if m:
        return os.path.normpath(m)
    w = str((S or {}).get("paths", {}).get("weights", "") or "").rstrip("/")
    return f"/models/{os.path.basename(w)}" if w else ""


def _ablit_place(raw, cd, hw):
    """[model] ablit (set) → (its path relative to the checkpoint folder, "" for a development path under /work; its path
    in the container). cd: the checkpoint folder in the container, hw: paths.weights on the host ("" unknown)."""
    import os
    if raw.startswith("~"):
        _ablit_fail(f"model.ablit {raw}: ~ is not the host's home in the containers — write it relative to the "
                    "checkpoint folder (e.g. ablit/abliteration_edit.safetensors) or in full")
    n = os.path.normpath(raw)

    def inside(d):
        return bool(d) and (n == d or n.startswith(d + os.sep))
    if os.path.isabs(n) and inside(cd):  # (as the container sees it)
        return os.path.relpath(n, cd), n
    if os.path.isabs(n) and inside(WORK_MOUNT):  # (development, the tests)
        return "", n
    if os.path.isabs(n) and inside(hw):  # a full host path inside paths.weights
        return os.path.relpath(n, hw), os.path.join(cd, os.path.relpath(n, hw))
    if os.path.isabs(n) or n == ".." or n.startswith(".." + os.sep) or not cd:
        _ablit_fail(f"model.ablit {raw} is not inside the checkpoint folder ({hw or cd or '?'}): the containers see that "
                    "folder and nothing else beside it — put the edit file there (e.g. its ablit/) and write the path "
                    "relative to it")
    return n, os.path.join(cd, n)


def _ablit_raw(S):
    """model.ablit → "" (off) or the path it names ("on" / "true": ABLIT_PATH)"""
    raw = str(S.get("model", {}).get("ablit", "")).strip()
    if raw.lower() in ("", "off", "none", "false", "0"):
        return ""
    return ABLIT_PATH if raw.lower() in ("on", "true", "1") else raw


def ablit(S=None):
    """[model] ablit as the engine takes it: (the edit file as the container sees it, "" = off; the start line's words,
    "" when off). S None: the settings files and the environment (settings.load(): MG15_MODEL_ABLIT too). Refuses a path outside the checkpoint folder (and /work); on a node with the checkpoint's files also a
    missing file (its sha256 named against the release this engine was checked with); a node without them
    (cluster.weights_on, MG15_WEIGHTS_FROM) checks no file: its engine reads the bytes from the other rank. The edit's
    entries (names, shapes, unit v) are checked by the engine at load (model/load.h load_ablit)."""
    import hashlib
    import os
    import names  # (server/names.py, stdlib only)
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.load()
    raw = _ablit_raw(S)
    if not raw:
        return "", ""
    hw = str(S.get("paths", {}).get("weights", "") or "")
    _, f = _ablit_place(raw, _ckpt_dir(S), os.path.normpath(hw) if hw else "")
    here = not os.environ.get(names.env("WEIGHTS_FROM"))  # this node has the checkpoint's files (cluster.weights_on)
    key = (raw, f, here)
    if key in _ablit_seen:
        return _ablit_seen[key]
    if not here:
        _ablit_seen[key] = (f, f"{raw}{'' if raw == f else ' (' + f + ')'} · on the node with the checkpoint "
                               "(cluster.weights_on), read from there")
        return _ablit_seen[key]
    if not os.path.isfile(f):
        _ablit_fail(f"model.ablit {raw}: {f} not found on this node (the container's view of the checkpoint folder; "
                    "./start.sh download fetches the release there when model.ablit is set)")
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    h = h.hexdigest()
    rel = (f"{ABLIT_SOURCE}'s edit, as {ABLIT_RELEASE[0]}" if h == ABLIT_RELEASE[4] else
           f"not {ABLIT_SOURCE}'s edit ({ABLIT_RELEASE[0]}), the one this engine was checked with")
    _ablit_seen[key] = (f, f"{raw}{'' if raw == f else ' (' + f + ')'} · sha256 {h[:12]} ({rel}) · o_proj and down_proj "
                           "of layers 0 … 51, a − s·v·(vᵀa) before the post norms (weights as stored)")
    return _ablit_seen[key]


def ablit_sets(S):
    """./start.sh --ablit (server/control.py): the uncensored variant — model.ablit "on" (a model.ablit already set
    stays); the start fetches the edit file into the checkpoint's ablit/ when it is missing (download_extra, as
    ./start.sh download does). → (settings, what to do when a folder is missing: none here)"""
    raw = str(S.get("model", {}).get("ablit", "")).strip()
    return [f"model.ablit={raw if _ablit_raw(S) else 'on'}"], ""


def download_extra(S):
    """./start.sh download (server/control.py): the ablit release's file (ABLIT_RELEASE) at model.ablit in the checkpoint
    folder — [] when off (or a development path under /work). → [(repo, revision, file, dest relative to the checkpoint
    folder, sha256)]"""
    import os
    raw = _ablit_raw(S)
    if not raw:
        return []
    hw = os.path.normpath(S["paths"]["weights"])
    rel, _ = _ablit_place(raw, f"/models/{os.path.basename(hw)}", hw)
    if not rel:
        return []
    repo, rev, name, _, oid = ABLIT_RELEASE
    return [(repo, rev, name, rel, oid)]


# ---- the weight form (12-27): a FITQ 2.0 pack of the BF16 original in paths.weights (its fitq_manifest.json) or the NVFP4
# checkpoint. tools/tensor_table.py reads the folder the same way, and the engine takes the form from the table
# (model/load.h) — no setting, no second start script.
FITQ_MANIFEST = "fitq_manifest.json"
# MODEL (optional): the FITQ activation forms beside "a16" that serve.toml server.fitq_act may name (cfg.extra
# ["fitq_act"]): "a8" — every FITQ linear with int8 activations; "a8_prefill" — the same in prompt chunks only (decode /
# verify / draft A16). Read by the FITQ form only; the NVFP4 checkpoint has no FITQ linears (the engine says so).
FITQ_ACT = ("a8", "a8_prefill")


def weights_form(S=None):
    """("fitq" | "nvfp4", the manifest path or "") of the weights folder: the container's view (_ckpt_dir) first, else
    paths.weights on the host; a folder this node cannot see: "nvfp4" (the engine decides by its table at load)"""
    import os
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.load()
    for d in (_ckpt_dir(S), str((S or {}).get("paths", {}).get("weights", "") or "")):
        if d and os.path.isfile(os.path.join(d, FITQ_MANIFEST)):
            return "fitq", os.path.join(d, FITQ_MANIFEST)
    return "nvfp4", ""


def fitq_note(path):
    """the start line's words for a FITQ 2.0 pack: snapshot, final bpw, its packed linears' GiB by code (whole pack,
    from the manifest's shapes and FORMAT.md §2's tile words)"""
    import json
    words = {"fq2p5": 20, "fq3": 24, "fq3p5": 28, "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48}
    m = json.load(open(path))
    by = {}
    for r in m.get("tensors", {}).values():
        if r.get("kind") == "packed":
            n, k = r["shape"]
            c = r["code"]
            b = (n // 16) * (k // 16) * words.get(c, 0) * 4 + 4 * n
            x = by.setdefault(c, [0, 0])
            x[0], x[1] = x[0] + 1, x[1] + b
    meta = m.get("meta", {})
    codes = " · ".join(f"{c} {v[1] / 2**30:.2f} GiB ({v[0]})" for c, v in sorted(by.items(), key=lambda x: words.get(x[0], 0)))
    return f"FITQ 2.0 pack (snapshot {meta.get('snapshot')}, final_bpw {meta.get('final_bpw')}) · {codes}"


def init_extra(S):
    """init's cfg.extra: draft_dir — the DFlash-2 assistant's folder (empty: the folder of MG15_DFLASH2, the launcher's
    mount of EXTRA_FILES, else beside the checkpoint: ../Muse-Glimmer-1.5-30B-NVFP4-assistant); graph_cap — step graphs
    kept (serve.model.toml [model], the bound on graph memory after start); kv_dtype — the global layers' K / V cache
    (fp8 | nvfp4 | bf16);
    ablit — the edit file in the container ("" = off; ablit() above). S None (tests): the defaults < serve.local.toml <
    MG15_MODEL_KV_DTYPE, MG15_MODEL_ABLIT etc. Rank 0 of the server says the ablit line when it is on."""
    import sys
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.load()
    f, note = ablit(S)
    rank0 = getattr(getattr(sys.modules.get("__main__"), "a", None), "rank", None) == 0
    if note and rank0:
        import qlog
        qlog.ok("ablit", f"on · {note}")
    form, man = weights_form(S)
    if rank0:
        try:
            import qlog  # (the server's: the start line; a test's process has none — no line)
        except ImportError:
            qlog = None
        if qlog:
            fa = str(S.get("server", {}).get("fitq_act", "a16"))
            qlog.ok("weights", (fitq_note(man) + f" · server.fitq_act {fa}") if form == "fitq" else
                    "NVFP4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-NVFP4)")
    m = S.get("model", {})
    # (fitq_act: the server lays its own server.fitq_act over this key; the tests' init takes this one)
    return {"draft_dir": "", "graph_cap": int(m.get("graph_cap", 128)), "kv_dtype": kv_dtype(S), "ablit": f,
            "fitq_act": str(S.get("server", {}).get("fitq_act", "a16"))}


# The DFlash-2 drafter: meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant @ 29586efd (W4A16 NVFP4 as stored, 1.87 GB),
# beside the checkpoint folder (paths.dflash2 / paths.dflash2_config override the files). server/control.py: fetched
# with the checkpoint (./start.sh download), sha256-checked, mounted read-only at /dflash2/<file> and named in
# MG15_DFLASH2 / MG15_DFLASH2_CONFIG; a node without them starts with patch dflash2 off (plain decoding).
DFLASH2 = ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "29586efd3008f8df8f0c6fd573ec283e3cd85e43",
           "Muse-Glimmer-1.5-30B-NVFP4-assistant")
EXTRA_FILES = (
    {"what": "DFlash-2 drafter", "repo": DFLASH2[0], "rev": DFLASH2[1], "file": "model.safetensors",
     "bytes": 1870223840, "sha256": "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe",
     "dir": DFLASH2[2], "path_key": "dflash2", "mount": "/dflash2", "env": "DFLASH2", "patch": "dflash2",
     "off": "plain decoding", "tag": "draft", "check": "drafter",
     "note": "the DFlash-2 assistant's weights, W4A16 NVFP4"},
    {"what": "DFlash-2 drafter config", "repo": DFLASH2[0], "rev": DFLASH2[1], "file": "config.json",
     "bytes": 1473, "sha256": "f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53",
     "dir": DFLASH2[2], "path_key": "dflash2_config", "mount": "/dflash2", "env": "DFLASH2_CONFIG", "patch": "dflash2",
     "off": "plain decoding", "tag": "draft", "check": "drafter",
     "note": "the DFlash-2 assistant's config.json"},
)

# memory per rank (the start check; engine/tests/mem_report.py). ESTIMATES (glim.md: the tensor table's bytes + an
# engine share of ~8 GiB from Nano's record) until the first load measures them:
#   weights: world 1 16.2 + drafter 1.7; world 2 rank 0 8.9 + 1.1 (with the vision tower), rank 1 7.4 + 1.1
ENGINE_GIB = 14.5        # world 2, rank 0 at a 4096-row chunk: measured (S3 srv2 A–B 12-19, 16 slots, 256 logit rows,
                         # chunk 8192: MemAvailable 117.40 → 49.24 GiB at ready less the init pool's 53.1 = 15.1) less 0.6
ENGINE_GIB_W1 = 21.6     # world 1: measured (S3 srv1 on D alone 12-19, 8 slots, 128 logit rows, chunk 8192: MemAvailable
                         # 116.13 → 40.51 GiB at ready less the init pool's 52.8 GiB = 22.8) less the chunk's 1.2 above 4096
RANK1_LESS_GIB = 2.0     # world 2: rank 1 holds no tower (its weights 1.655 + own buffers 0.354 GiB, the load line)
# rank 0's server process growth after start beyond rank 1's (GiB) — the post-load check's "rank 0 server" take
# (server/main.py; the common default 0.2 is DeepSeek-V4.1's). Measured 12-19 (gfin, served defaults): world 2 on A–B,
# the rank difference of MemAvailable over its value at ready at most 1.84 GiB — a 998,964-token prompt's rendering and
# tokenizing high-water (server_check's needle) — and 1.59 after an agent-like load (24 conversations, ≤ 16 at once,
# prompts to 132K tokens); world 1 alone: MemAvailable 20.51 → 18.94 GiB at the same prompt
RANK0_GIB = 1.9
CHUNK_GIB = 0.6          # per 4096 chunk rows above 4096: activations 6656 + FFN 19968 (TP2 half) wide (estimate)
# growing caches a token on one rank: the 13 global layers' K + V, 2 heads (world 2 splits them: one a rank) — a
# head's K or V 128 B at kv_dtype fp8 (default: e4m3, attn.h attn_row_bytes) → 6,656 B world 1 / 3,328 B world 2;
# nvfp4 72 B (64 code bytes + 8 e4m3 scales) → 3,744 / 1,872; bf16 256 B → 13,312 / 6,656. The constants below follow [model] kv_dtype as the files /
# MG15_MODEL_KV_DTYPE set it at import; the server and the test tools read the hooks token_bytes(S) / slot_bytes(S)
# (settings.model_bytes: --set too)
HEAD_BYTES = {"fp8": 128, "nvfp4": 72, "bf16": 256}  # one head's K (or V) of one token in the global layers' rows


def _files_kv_dtype():
    try:
        import settings  # (server/settings.py, stdlib only)
        return kv_dtype(settings.load())
    except Exception:  # (a tool without the settings files: the default)
        return "fp8"


def _token_bytes(world, kd):
    return 13 * 2 * (2 // world) * HEAD_BYTES[kd]


KV_DTYPE = _files_kv_dtype()
TOKEN_BYTES = {1: _token_bytes(1, KV_DTYPE), 2: _token_bytes(2, KV_DTYPE)}
# fixed a slot on one rank (mapped from the pool at its first step, never grows), bf16 whatever kv_dtype: the 39 window
# layers' rings (kAttnRing 2,112 rows × K + V × heads × 128 × 2 B: 84.3 MB world 1) + the drafter's 5 window rings
# (2,176 rows × K + V × 8 heads × 128 × 2 B, the heads split at world 2: 44.6 MB world 1) — 128.9 MB world 1, 64.5 MB
# world 2
def _slot_bytes(world):
    return 39 * 2112 * 2 * (2 // world) * 128 * 2 + 5 * 2176 * 2 * (8 // world) * 128 * 2


SLOT_BYTES = {1: _slot_bytes(1), 2: _slot_bytes(2)}


def token_bytes(S):
    """TOKEN_BYTES of the effective settings (settings.model_bytes): S's kv_dtype and world"""
    return _token_bytes(int(S["cluster"]["world"]), kv_dtype(S))


def slot_bytes(S):
    """SLOT_BYTES of the effective settings (settings.model_bytes): S's world (bf16 rings whatever kv_dtype)"""
    return _slot_bytes(int(S["cluster"]["world"]))
MEM_GROUPS = [("vision (rank 0)", ("visual",)), ("attention", ("attn",)), ("ffn", ("mlp",)),
              ("embed + lm_head", ("embed", "lm_head")), ("norms", ("norm",)), ("drafter", ("dfl",))]


# the FITQ form's extra over the values above (ESTIMATES from the plan-4.0 pack's bytes — 18.8 GB: text 14.96, the bf16
# tower 3.84 —, until its first load measures them): world 2 rank 0 +1.6 (the bf16 tower 3.58 GiB vs 1.66, the text
# −0.3) + 0.8 (gate / up / SwiGLU rows 0.46, the padded head's rows 0.1, the FITQ workspace and A8 decode cache ~0.35,
# less the NVFP4 operand rows) = 2.4; rank 1 −0.3 + 0.8 = 0.5; world 1 −0.6 + 1.9 + 1.5 = 2.8
FITQ_EXTRA_GIB = {(2, 0): 2.4, (2, 1): 0.5, (1, 0): 2.8}


def _files_form():
    try:
        return weights_form()[0]
    except Exception:  # (a tool without the settings files: the default form)
        return "nvfp4"


FORM = _files_form()


def engine_gib(chunk, rank=0, world=2):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (world 2 rank 1: no tower); the FITQ form
    (FORM, from the settings' weights folder at import) adds FITQ_EXTRA_GIB."""
    base = ENGINE_GIB_W1 if world == 1 else ENGINE_GIB - (RANK1_LESS_GIB if rank else 0.0)
    if FORM == "fitq":
        base += FITQ_EXTRA_GIB.get((world, 0 if world == 1 else rank), 0.0)
    return base + max(0, chunk - 4096) * CHUNK_GIB * (2 if world == 1 else 1) / 4096


# (server/control.py) ./start.sh download <variant> --set paths.weights=<its own folder>: other weight sets — name →
# (what, pinned commit, GiB fetched, repository). The default (serve.model.toml weights_repo) is the FITQ2 4.5 pack;
# nvfp4: Meta's own quantization-aware NVFP4 checkpoint (the 1.0.0 … 1.1.12 default; the same engine runs it). No
# shared files (the forms have none in common)
VARIANTS = {
    "nvfp4": ("Meta's NVFP4 checkpoint", "10be8b0abc62ea899ac715f7d9ad29517b203604", 16,
              "meta-models/Muse-Glimmer-1.5-30B-NVFP4"),
}
SHARED = {}
# MemAvailable a node needs before a start (./start.sh check): 0 = not checked until the first load measures it
NEED_MEM_GIB = 0
WEIGHT_GLOBS = ("*.safetensors",)

# checks/server_check.py: images and video; the 448×224 test image: 8 × 16 cells of 28 px = 128 <|patch|> rows
# (between its <|image_start|> / <|image_end|>)
MEDIA = ("image", "video")
IMAGE_ROWS = 128
# the template has no off form of its own (reasoning_effort low … xhigh; anything else is an error): the server's off
THINK_OFF = ()
# a next turn holds the first prompt and the reply when the template renders the reply as generated (plain answers and
# reasoning: chat_check.py A2; server_check "next turn" 275 of 286 reused, S3 12-19); a reply with a tool call is
# re-rendered from its parsed arguments (the JSON's spacing: not token for token the generated call) — then the next
# turn reads the P146 checkpoint before the first prompt's last row (server_check "tool turn" 736 of the first prompt's
# 737, S3 srv1 12-19): 1
REUSE_SHORT = 1
# thinking off: the prompt opens the answer (` to=user<|message|>`): the reply is its text + <|eot|>
ANSWER_FRAME = 0

# [prefix] (server/diskcache.py): the prefill rate a restore from disk is weighed against before the server measured its
# own (a cold prompt's tok/s, TP2 128K, README)
PREFIX_PREFILL_TPS = 3032
