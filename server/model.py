"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). Import has no side effects, stdlib only.

Muse Glimmer 1.5 30B (NVFP4), world 1 (one GB10) | 2 (TP2). The engine's numbers below that are not the checkpoint's
are first estimates (marked): the first load measures them (engine/tests/mem_report.py, step_prof) and replaces them."""

# the banner's engine name
NAME = "meta-models/Muse-Glimmer-1.5"

# the model's positions (config.json text max_position_embeddings 1,048,576; the card: "Context length 1M+")
MAX_CONTEXT = 1048576

# ranks (cluster.world) the engine builds for (boss 12-19: one engine, TP1 and TP2 from the start; world 1 needs the
# common world-1 path, branch tp1)
WORLDS = (1, 2)

# drafts a round: the DFlash-2 assistant's block 16 − 1 (vLLM's recipe: num_speculative_tokens 15, "not a tuning
# knob: the head has block_size 16 and slot 0 re-presents the last accepted token"). How many a round verifies is the
# drafter rule's (12-13: by the sequences and the drafter's confidence, the round-cost table — s2d / S5)
DRAFTS = 15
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
# Measured 12-19 (glim u5, after u4's P2924 / P004 Small5; Mistral 5 Nano's way, tp1 b0e6fc9): step_prof --seqs at
# --ctx 8192, thinking on, prose + code at the serving sampling, one load a world — world 2 on A–B (--seqs 1,4,8,16, 16
# slots), world 1 on D (--seqs 1,4,8, 8 slots); results/runs/2026-12-19-engine19/glim-u5-node/measure-w2.log / w1.log.
# The verify step's wall by its rows ([width], prose: B sequences × 1 … 16 rows) and the rest of a round (draft + accept
# + commit of the rounds under the earlier estimate, the mean of prose and code). Re-measured 12-19 after glim u7
# (P2923 nv4_dec_pf: the FFN's W4A4 GEMMs as one prefill-form launch — down at 33–64 / 97–128 rows, both past 128;
# P4730 conc_rows256: graphs up to 256 rows) where the paths changed: world 2 B 4 / 8 / 16 on A–B, world 1 B 4 / 8 on
# D, the same measure (glim-u7-node/measure-w2.log / measure-w1.log); B 1 (≤ 16 rows) and the rows where the rule keeps
# the dec kernel (B 8 R 72–96, world 2 B 16 R 80 / 96: down's 65–96 rows) are u5's — the same kernels. World 2 R 128 →
# 144 is now +15 ms (was +39: the weights read once, the step a graph); world 1 R 32 → 33+ still +8 ms (gate‖up's dec
# kernel past 32 rows — its prefill forms were not faster in the unit runs) — the rule verifies up to a step unless the
# drafts' value pays for it.
ROUND_VERIFY_MS = {                                                                                       # world 2
    1: ((1, 36.72), (2, 36.56), (3, 36.86), (4, 37.00), (5, 37.38), (6, 37.23), (7, 37.31), (8, 37.72), (9, 37.74),
        (10, 38.02), (11, 38.13), (12, 38.19), (13, 38.45), (14, 38.52), (15, 38.65), (16, 38.78)),
    4: ((4, 37.43), (8, 37.85), (12, 38.60), (16, 39.39), (20, 39.88), (24, 40.66), (28, 43.01), (32, 43.45),
        (36, 45.93), (40, 46.32), (44, 47.26), (48, 47.98), (52, 49.44), (56, 50.01), (60, 50.62), (64, 51.52)),
    8: ((8, 39.09), (16, 40.19), (24, 41.30), (32, 44.10), (40, 46.83), (48, 48.47), (56, 50.53), (64, 51.87),
        (72, 56.36), (80, 59.67), (88, 60.49), (96, 62.51), (104, 66.75), (112, 68.98), (120, 71.66), (128, 73.72)),
    16: ((16, 42.16), (32, 45.89), (48, 50.06), (64, 53.75), (80, 59.65), (96, 63.09), (112, 70.38), (128, 74.95),
         (144, 90.07), (160, 92.23), (176, 95.31), (192, 99.65), (208, 105.72), (224, 109.83), (240, 113.66),
         (256, 118.14))}
ROUND_REST_MS = ((1, 7.21), (4, 10.64), (8, 13.60), (16, 23.44))
ROUND_VERIFY_MS_W = {1: {                                                                                 # world 1
    1: ((1, 68.19), (2, 68.36), (3, 68.62), (4, 68.63), (5, 69.04), (6, 69.24), (7, 69.58), (8, 69.86), (9, 71.24),
        (10, 71.39), (11, 71.61), (12, 71.69), (13, 72.11), (14, 72.22), (15, 72.32), (16, 72.46)),
    4: ((4, 70.04), (8, 70.77), (12, 72.31), (16, 72.92), (20, 73.57), (24, 74.34), (28, 75.03), (32, 75.27),
        (36, 83.22), (40, 83.65), (44, 84.28), (48, 84.89), (52, 86.28), (56, 86.84), (60, 87.77), (64, 88.44)),
    8: ((8, 72.48), (16, 74.42), (24, 75.43), (32, 76.56), (40, 84.19), (48, 85.76), (56, 87.65), (64, 89.58),
        (72, 94.98), (80, 96.49), (88, 98.36), (96, 100.51), (104, 103.73), (112, 103.93), (120, 106.30),
        (128, 108.46))}}
ROUND_REST_MS_W = {1: ((1, 11.71), (4, 15.62), (8, 19.63))}
# r_1 … r_15: r_j = a_j / a_{j−1} from the emitted-length histogram of whole chains (every draft verified: no table,
# P684 off; B 1 and 4, prose + code at the serving sampling, 576 sequence-rounds a world) — each world its own
# measurement, as its check ran (the two agree within the samples: world 1 emitted 1…16 134/144/83/72/35/30/26/11/4/7/3/
# 2/1/3/2/19, world 2 142/127/108/51/42/30/13/14/7/7/3/1/2/1/4/24)
DRAFT_RATES = (0.753, 0.707, 0.648, 0.744, 0.716, 0.717, 0.829, 0.778, 0.857, 0.833, 0.914, 0.969, 0.935, 0.966,
               0.857)                                                                                     # world 2
DRAFT_RATES_W = {1: (0.767, 0.674, 0.721, 0.665, 0.755, 0.722, 0.667, 0.788, 0.902, 0.811, 0.900, 0.926, 0.960, 0.875,
                     0.905)}                                                                              # world 1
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
    rmax verify rows, flattened — server/dspark_cost.py over the tables above: the world's own), rmax, rate (r_1 …
    r_15, the world's own), th (drafts 2 …). S None (tests): the run's world's serving defaults (serve.model.toml [world.<N>] tables)."""
    import dspark_cost  # (common server/, stdlib only)
    w = _world(S)
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults(world=w)[0]
    slots = int(S["server"]["slots"])
    rmax = dspark_cost.rmax_of(slots, DRAFTS)
    vm, rm = ROUND_VERIFY_MS_W.get(w, ROUND_VERIFY_MS), ROUND_REST_MS_W.get(w, ROUND_REST_MS)
    return {"round_cost": dspark_cost.round_cost(slots, rmax, vm, rm), "rmax": rmax,
            "rate": list(DRAFT_RATES_W.get(w, DRAFT_RATES)), "th": list(DRAFT_TH)}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    return "verify lengths by the round-cost table (drafter rule 12-13; measured 12-19, world %d)" % _world(S)


KV_DTYPES = ("nvfp4", "bf16")


def kv_dtype(S):
    """[model] kv_dtype (the 13 global layers' K / V cache; the window layers' rings and the drafter's are bf16 either
    way): "nvfp4" (default, boss 12-21: muse-inference's SM120 export, --kv-cache-dtype nvfp4 — e2m1 codes, an e4m3
    scale a block of 16, unit global scale) or "bf16" (the global layers in bf16 too)"""
    kd = str(S.get("model", {}).get("kv_dtype", "nvfp4"))
    if kd not in KV_DTYPES:
        raise ValueError(f"model.kv_dtype {kd!r}: nvfp4 or bf16")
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


def init_extra(S):
    """init's cfg.extra: draft_dir — the DFlash-2 assistant's folder (empty: the folder of MG15_DFLASH2, the launcher's
    mount of EXTRA_FILES, else beside the checkpoint: ../Muse-Glimmer-1.5-30B-NVFP4-assistant); graph_cap — step graphs
    kept (serve.model.toml [model], the bound on graph memory after start); kv_dtype — the global layers' K / V cache
    (nvfp4 | bf16);
    ablit — the edit file in the container ("" = off; ablit() above). S None (tests): the defaults < serve.local.toml <
    MG15_MODEL_KV_DTYPE, MG15_MODEL_ABLIT etc. Rank 0 of the server says the ablit line when it is on."""
    import sys
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.load()
    f, note = ablit(S)
    if note and getattr(getattr(sys.modules.get("__main__"), "a", None), "rank", None) == 0:
        import qlog
        qlog.ok("ablit", f"on · {note}")
    m = S.get("model", {})
    return {"draft_dir": "", "graph_cap": int(m.get("graph_cap", 128)), "kv_dtype": kv_dtype(S), "ablit": f}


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
# head's K or V 72 B at kv_dtype nvfp4 (default: 64 code bytes + 8 e4m3 scales, attn.h attn_row_bytes) → 3,744 B world
# 1 / 1,872 B world 2; bf16 256 B → 13,312 / 6,656. The constants below follow [model] kv_dtype as the files /
# MG15_MODEL_KV_DTYPE set it at import; the server and the test tools read the hooks token_bytes(S) / slot_bytes(S)
# (settings.model_bytes: --set too)
HEAD_BYTES = {"nvfp4": 72, "bf16": 256}  # one head's K (or V) of one token in the global layers' rows


def _files_kv_dtype():
    try:
        import settings  # (server/settings.py, stdlib only)
        return kv_dtype(settings.load())
    except Exception:  # (a tool without the settings files: the default)
        return "nvfp4"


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


def engine_gib(chunk, rank=0, world=2):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (world 2 rank 1: no tower)."""
    base = ENGINE_GIB_W1 if world == 1 else ENGINE_GIB - (RANK1_LESS_GIB if rank else 0.0)
    return base + max(0, chunk - 4096) * CHUNK_GIB * (2 if world == 1 else 1) / 4096


# ./start.sh download variants / shared files: none
VARIANTS = {}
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
