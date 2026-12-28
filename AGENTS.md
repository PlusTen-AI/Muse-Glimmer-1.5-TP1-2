# AGENTS.md — for an AI agent installing or running this server

You are setting up Meta's Muse Glimmer 1.5 (the recommended FITQ2 4.5 pack
`karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw`, or Meta's NVFP4 checkpoint, with Meta's DFlash-2 drafter) on one
GB10 machine (DGX Spark; TP1) or two (TP2) for a person. This page is the whole procedure: each step, the command, what
a good result looks like, and when to stop and ask. The README has the background.

**Done means:** `./start.sh` (one machine: `./start-tp1.sh`) ends with `[start] ready · … · http://<head>:8888/v1`, and
a chat request to that URL returns text. Then tell the person the URL, the model name (`meta-models/Muse-Glimmer-1.5`)
and the API key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the weights folders: report them and let the person decide. Never stop another workload to make room
  on your own. Never delete a weights folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `MG15_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the engine's first build a few minutes, the
  download 19.9 GB. Run them in the background and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. **One machine or two.** One (TP1, `./start-tp1.sh`): the whole model on it, no cable, no ssh — skip step 2 and
   every worker item below. Two (TP2): which machine is the head (serves the API) and how it reaches the other one by
   ssh (`user@host` or a `~/.ssh/config` name).
2. Which weights: the FITQ2 4.5 pack `karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw` (recommended — closer to the
   original model; 18.0 GB: `config.json`, the tokenizer files, `chat_template.jinja`, `fitq_manifest.json`, six
   `model-0000N-of-00006.safetensors` and their index) or Meta's NVFP4 checkpoint
   `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB, five shards; supported, lower quality). Either one needs the
   drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (1.87 GB, a folder of that name **beside** the weights'
   folder). Whether they are already there, and at which path (one machine: their folders there; two machines:)
   - on both machines, at the same path (the usual way: `cluster.weights_on = "both"`, the default), or
   - the checkpoint on the head only (`weights_on = "head"`: the worker reads its half over the cable while loading
     and keeps only the small files at the same path); the drafter stays on each machine.
   If not: a folder with ~21 GB free at the same path on both machines (on the head only with `weights_on = "head"`;
   the same path must be creatable on the worker), and whether to download now.
3. Optional: a port other than 8888, an API key, fewer requests at once (16 on two machines, 8 on one), a smaller KV
   pool, or another KV cache form (`[model] kv_dtype`: `"nvfp4"` — Meta's engine's form, about 1.8× the tokens in the
   pool — or `"bf16"`, every layer bf16, about half the tokens). The prefix cache is on: idle conversations' KV is
   saved on each machine's disk (up to 64 GiB a machine, in `<paths.work>/prefix`; `prefix.disk_gib`, `prefix.dir`)
   and stays across restarts. Say so, and set `prefix.enabled = false` if the person does not want conversations kept
   on disk.

## 1. Prerequisites (on the head; with two machines the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
# two machines only: key login, no password prompt
ssh -o BatchMode=yes <worker> true && echo ok
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The cable address of the worker (two machines only)

One machine: skip this step. The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do
  i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough. If the CX7 interfaces have no IPv4 address,
stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/Muse-Glimmer-1.5-TP1-2.git \
  && cd Muse-Glimmer-1.5-TP1-2
cp serve.local.toml.example serve.local.toml
```

Set the required values in `serve.local.toml`. **One machine (TP1):** only the checkpoint's folder — every command
below then runs as `./start-tp1.sh` in place of `./start.sh` (`./stop.sh` stays one for both):

```toml
[paths]
# the weights' folder (the drafter's folder beside it)
weights = "/data/models/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw"
```

`./start-tp1.sh` is `./start.sh` at `cluster.world = 1`, which does not read the worker settings, so a two-machine file
serves TP1 as it is. (Or put `world = 1` under `[cluster]` in `serve.local.toml` and keep `./start.sh`.)

**Two machines (TP2):**

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2
# only when the worker has no copy (default "both": the same path on each machine)
# weights_on = "head"

[paths]
# the weights' folder (the same path on both machines)
weights = "/data/models/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw"
```

Weights or drafter missing: look first, then download (`HF_TOKEN` is used if set). It fetches the FITQ2 4.5 pack at its
pinned commit into `paths.weights` and the drafter at its pinned commit into the folder beside it (or to
`paths.dflash2` / `paths.dflash2_config` when set), checked by sha256
(two machines: on both; with `weights_on = "head"`: the checkpoint on the head, its small files and the drafter on the
worker too); what is already in place is kept.

```sh
# nothing fetched or changed: what each node has and what would be fetched
./start.sh download --dry-run
# into each machine's folder (one machine: ./start-tp1.sh download)
./start.sh download
# instead: Meta's NVFP4 checkpoint (set paths.weights to its own folder first —
./start.sh download nvfp4
                                #   into the FITQ2 pack's folder name it stops)
```

A rerun resumes. It ends with `[download] checkpoint on both nodes · 6 shards · 17 GiB` (NVFP4: 5 shards · 16 GiB) (one machine: on this node;
with `weights_on = "head"`: `checkpoint on <head> · its small files on <worker>`), then the drafter.

## 4. Check

```sh
./start.sh check        # one machine: ./start-tp1.sh check
```

One line per item, ending in `[check] ready to start`. **One machine:** `settings · world 1 · one node · …`, then
`ssh · world 1: skip (no worker)` and `link · world 1: skip (no CX7 link, no MTU ping)` — green and normal: there is
no worker to reach and no cable to probe, so nothing is checked there; the docker, image, GPU and ports lines name
this machine only (ports: the HTTP port), and `weights` ends `on this node (world 1)`. Worker settings left in the
file show as `(cluster.worker, worker_addr not used)` on the settings line, also normal. What a red or yellow line
means:

| Line | Fix |
| --- | --- |
| `settings` | `weights` not set in `serve.local.toml` (two machines: also `worker`), or `weights_on` not `both` / `head` / `worker` (one machine: not `worker`) |
| `model` | `cluster.world` is not 1 or 2: remove `nodes` / set `world` to 1 or 2 in `serve.local.toml` (or use `./start-tp1.sh`) |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process holds the GPU or memory: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port` / `weights_port`) in `serve.local.toml` |
| `weights` | missing, or not the same files on both machines (with `weights_on = "head"`: the weight files on the head, the small files on the worker): `./start.sh download` puts them in place |
| `drafter` (yellow) | the DFlash-2 drafter missing on a machine: the server would decode plainly (`patches.dflash2` off); `./start.sh download` fetches it |
| `prefix` | yellow `… below cap + 20 GiB: the start turns saving off`: a machine's free disk (with the saved files) is under `prefix.disk_gib` + 20 GiB — free room, lower `prefix.disk_gib` or put `prefix.dir` on another disk (a full path, the same on every machine); red: `prefix.dir` is not a full path |
| `server` / `idle CPU` | the server is already running (a note); an idle server busy on CPU: report it |

A good `weights` line: `<paths.weights> · index … · config … · 6 shards · 17 GiB · same on both` (NVFP4: 5 shards · 16 GiB) (with
`weights_on = "head"`: `on <head> · <worker> reads its half from it`); a good `drafter` line: `<its folder> · present on
…`. `image … built here on the first start` and `… copied from the head on the first start` are notes, not errors.

## 5. Start

```sh
# first start: image build + copy to the worker + engine build
nohup ./start.sh > start.log 2>&1 &
# one machine (first start: image build + engine build):
# nohup ./start-tp1.sh > start.log 2>&1 &
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (the first start includes the image build, with two
machines its copy to the worker, and the engine's build; a later start about a minute). Two machines, before it:
`[kv pool] rank0 · … · 67.7 GiB · ≈ 21.2M tokens …`, `[prefix] on · <dir> · cap 64 GiB a node · …` (`[prefix] saving
off: …` = the disk is short: report it) and `[serve] … · 16 slots · KV pool 67.7 GiB · ≤ 1,048,576 tokens a
request · chunk 8192 · 15 drafts a round …` (as measured on two DGX Sparks; a pool well below that: report it). One machine:
`[start] link · world 1: one node, no link`, `[comm] rank0 · TP1 · one GPU — no NCCL, no transport …`, then
`[kv pool] rank0 · … · 48.2 GiB · ≈ 7.5M tokens · MemAvailable now …` and `[serve] … · 8 slots · KV pool 48.2 GiB · ≤
1,048,576 tokens a request …` (as measured on one DGX Spark; a pool well below that: report it). If a rank stops, the server goes down
(two machines: both) and the line names the log folder (`.work/results/serve/`, one machine
`.work/results/serve-tp1/`); read the last lines there and report them.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "meta-models/Muse-Glimmer-1.5", "messages": [
       {"role": "user", "content":
        "What is the capital of France? Answer in one sentence."}]}'
# every line ok, exit code 0
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`).

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `meta-models/Muse-Glimmer-1.5`, the key if set, and the weights (the FITQ2
  4.5 pack @ `1b552f09`, or Meta's NVFP4 checkpoint @ `10be8b0a`, with Meta's DFlash-2 drafter @ `29586efd`).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients); a request without
  `max_tokens` may write up to 131,072.
- Thinking is on by default (the template's xhigh). `reasoning_effort` `none` turns it off (with tools offered it runs
  as `low` — Meta's server has no off); `minimal` / `low` → the
  template's low, `medium` → medium, `high` → high, `xhigh` / `max` → xhigh (also when not sent). The reasoning comes
  back as `reasoning_content`.
- Tools (OpenAI `tools` / `tool_calls`, arguments streamed as the model writes them; `tool_choice` `required` and a
  named function are forced), images (`image_url` parts) and video (`video_url` parts), JSON output
  (`response_format`), the Responses API (`/v1/responses`, for Codex CLI and the Agents SDK).
- Idle conversations' prefixes are saved on each machine's disk (up to 64 GiB) and restored instead of prefilled when
  that is faster; they stay across restarts (`prefix.enabled = false`: none).
- The FITQ2 4.5 pack's linears run at 16-bit activations while replying and 8-bit activations while reading a prompt
  (the pack's own form); Meta's NVFP4 checkpoint runs as Meta's engine runs it. The KV cache is FP8 by default (global layers e4m3 with unit scale, window layers
  bf16); `[model] kv_dtype = "nvfp4"` is Meta's engine's form (global layers NVFP4, about 1.8× the tokens in the pool),
  `"bf16"` puts every layer in bf16 (about half the tokens). There is no other precision setting.
- Up to 16 requests are served at once on two machines, 8 on one; more wait in line. One machine or two: the same
  precision; two are faster and hold a bigger KV pool.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart` (one machine: `./start-tp1.sh status`,
  `./start-tp1.sh logs 100`, `./start-tp1.sh restart`; `./stop.sh` the same).
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/Muse-Glimmer-1.5-TP1-2) helps the project (ask;
  do not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart` (one machine: `./start-tp1.sh restart`). A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls mg15-plus` on each machine).
- **Uncensored variant** (only if the person asks for it; README "Weights"): `[model] ablit = "on"` in
  `serve.local.toml` → `./start.sh download` (one machine: `./start-tp1.sh download`; the 7 MB edit file into the
  checkpoint's `ablit/`) → `./start.sh restart`. Normal: two `[ablit]` lines at start — `[ablit] on · … ·
  sha256 75909a1e314c (OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored @ c3dfca9f's edit, …)` and `[ablit] rank0 · on ·
  … 104 writers …`. `./start.sh --ablit` (`./start-tp1.sh --ablit`; a llama-swap command line the same) is the
  same as `[model] ablit = "on"` and fetches the edit file itself when it is missing (`[ablit] on (--ablit) · model.ablit
  = on · …`). Tell the person that refusals are removed and its use is their responsibility.
- **Remove:** `./stop.sh`, then on each machine `docker rmi` the `mg15-plus` tags and delete the repo folder (its
  `.work/` holds the build, caches and logs). Ask before deleting the checkpoint or the drafter.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
