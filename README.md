<h1 align="center">DeepSeek-V4.1-Flash-1214 Abliterated EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a> · abliterated community fork maintained by <a href="https://github.com/alessio-ds">alessio-ds</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`; or the opt-in `ABLIT=1` abliterated graft) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/0001`–`0119`). Community fork of [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) that tracks upstream merges and adds the abliterated variant.

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images + video (`video_url`)**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 118 CUDA/Zig patches (`zig/patches-upstream/0001`–`0119`), TP=2 (one rank per Spark) + GPU vision/video sidecar (`dsv41-vision` on rank 0).
- **Total KV Cache:** **1,572,864 tokens (1.5M) shared FP8 MLA KV pool** (`fp8_bf16`, `1,790 B/token`, `2.62 GiB/rank`, replicated `KV_SPLIT=0`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`), leaving **`~7.8–11.5 GiB` free RAM per Spark after load** (including GPU vision sidecar, with `v1.5.2` memory reclaim defaults).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on 2× NVIDIA DGX Spark (`spark5` + `spark6`, dual-rail 200 GbE RoCEv2, `EXPERT_TOPP=0.85`, DSpark drafts on, strictly 100% unbiased sampling):

### Decode — SparkDash Prose (`temp 1.0`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **66.2** | **66.2** | `260 ms` |
| **×2** | **93.3** | **48.3** | `435 ms` |
| **×3** | **114.2** | **40.0** | `405 ms` |
| **×4** | **129.6** | **35.6** | `668 ms` |

### Prefill — SparkDash (2K → 256K)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **2K** | `2,069` | **2,985.4** | `931 ms` |
| **4K** | `4,115` | **2,688.7** | `1.77 s` |
| **8K** | `8,209` | **2,944.8** | `3.03 s` |
| **16K** | `16,402` | **3,003.5** | `5.70 s` |
| **32K** | `32,787` | **3,005.7** | `11.15 s` |
| **64K** | `65,552` | **2,906.7** | `22.79 s` |
| **128K** | `131,090` | **2,656.0** | `49.60 s` |
| **256K** | `262,164` | **2,327.9** | `112.86 s` |

### Decode — Non-Greedy Prose (`T=1.0`, thinking on) & Additional Workloads

| Benchmark | Result | Notes |
| --- | ---: | --- |
| **Prose `T=1.0` (`top_k=20`, C=1..4)** | **66.2 / 93.3 / 114.2 / 129.6 tok/s** | `66.2 / 48.3 / 40.0 / 35.6 tok/s` per stream (thinking on) |
| **Code `T=1.0 / T=0.7` (`top_p=0.95`, C=1)** | **86–93 tok/s** | up to **99.0 tok/s** peak |
| **OpenAI `prediction` Copy-Drafting (`T=0`, C=1)** | **196.4 tok/s** | **2.07×** speedup vs `95.0 tok/s` off (0 diffs; `COPY_DRAFTER=1`, `COPY_FIRST=1`, `PREDICTION=1`) |
| **`tools/bench.py` Decode C=1 / Multi C=4 (`T=0`)** | **55.9 / 119.3 tok/s** | **124.7 tok/s** peak C=4 |
| **Structured `T=0` (C=1)** | **131.6 tok/s** | exact greedy SHA parity |
| **Needle-in-a-Haystack (8K / 32K / 128K)** | **3/3 PASS** | `2,621–2,745 tok/s` prefill |

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~2.62 GiB FP8 KV pool per Spark (`~7.8–11.5 GiB` free RAM after load with `v1.5.2` defaults).
- **Matched GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).

---

## Quick Start

```bash
git clone https://github.com/alessio-ds/DeepSeek-V4.1-Flash-1214-Abliterated-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-Abliterated-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER, MODEL_DIR, WORKER_MODEL_DIR
# Download the EXL3 mul1 checkpoint (198 GiB) to MODEL_DIR on the head; prepare.sh does not fetch it, only syncs it to the worker
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
./scripts/prepare.sh   # builds Docker image (0001-0119), syncs weights, downloads (~189 GiB) and packs Engram, generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test

# Or serve the DERISKED EXL3 variant (reuses the same packed Engram shards):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw
DERISKED=1 ./scripts/prepare.sh && DERISKED=1 ./start.sh
```

### Abliterated variant (`ABLIT=1`)

This fork adds an opt-in Keys rank-1 abliteration overlay (`λ=3.5`, `attn.wo_b`, layers 10–35, `104` tensors, EXL3 `5.0 bpw` `mul1`) from [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit). The stock checkpoint is never modified: `prepare.sh` grafts the overlay into `${MODEL_DIR}-ablit`, keeping `/prepared`, `/assets`, sessions, and the served model name isolated.

1. Download the stock EXL3 checkpoint as in [Quick Start](#quick-start).
2. Set `ABLIT=1` in `scripts/local.sh` (or prefix each command with `ABLIT=1`). Accept the gated overlay's terms on Hugging Face and authenticate with `hf auth login` or `HF_TOKEN=...`; alternatively set `ABLIT_OVERLAY=/path/to/exl3_wo_b_l10_35_drowzeys.safetensors` to use a local copy (its hash is recorded in the prepared marker).
3. Run `./scripts/prepare.sh && ./start.sh`. The default `ABLIT=0` still serves the stock checkpoint.

`ABLIT_ID`, `ABLIT_REVISION`, and `ABLIT_SIDECAR` can override the pinned overlay repository/revision/file (defaults `0a33e2e9`, `exl3_wo_b_l10_35_drowzeys.safetensors`).

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./start.sh vision                                  # replace only the vision sidecar at the current endpoint
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
python3 tools/vision_order.py                       # optional, requires vision and eight images per request
```

The optional order check sends 22 requests one at a time to the running server. It compares six single-color
controls with two sets of eight rotated galleries, including repeated colors. Use `--url`, `--model` and
`--api-key-file` as needed. No external images or downloads are involved. Each line is JSON. The summary
counts exact mappings by group and how often every slot names the first card's color. Exit status 0 means
all checks passed, 1 means at least one answer failed, and 2 signals a request error. An incorrect order
does not identify which part of the vision path caused it.

---

## Updating to v1.5.2 (Memory Reclaim Defaults)

All five `v1.5.2` engine memory reclaim fixes and the `#284` vision streaming/lazy-load fix are **enabled by default** and require **no Docker/Zig image rebuild** and **no `scripts/local.sh` edits** (reclaiming **`~3.5–5.2 GiB` per Spark** / `~7–10 GiB` cluster-wide with zero quality or speed loss).

### 1. Pull and restart

```bash
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
git pull
./start.sh restart
```

> **Note:** If you are upgrading from **before `v1.5.1`** (older patches than `0118`), `./start.sh restart` will automatically trigger `./scripts/prepare.sh` to rebuild the engine image. If you are already on `v1.5.1`, `./start.sh restart` skips the build completely and only restarts both containers + the vision sidecar.

### 2. Check `scripts/local.sh` for conflicting overrides (if any)

If you previously added manual overrides in `scripts/local.sh`, make sure none of these disable the new defaults:

- `ENGINE_NCCL_TRIM=0` (default `1` — caps NCCL from 128 to 8 NET/IB connections, saving `~1.13 GiB` shmem/Spark)
- `ENGINE_MALLOC_TUNING=0` (default `1` — returns `~1.4 GiB` of temporary boot heap back to Linux on both ranks)
- `ARENA=0` / `TF_DSV41_ARENA=0` (default `pack` — packs `~3,090` permanent boot GPU buffers into 1 contiguous mapping)
- `EX_STACKS=0` / `TF_DSV41_EX_STACKS=0` (default `1` — reads 258 expert `suh`/`svh` stacks in place, saving `0.55 GiB` GPU RAM/Spark)
- `STREAM_LAZY=0` / `TF_DSV41_STREAM_LAZY=0` (default `1` — releases `256 MiB` 1M-context stream top-k scratch when not streaming long prefills)
- Explicit `NCCL_MAX_NCHANNELS`, `NCCL_BUFFSIZE`, or `NCCL_PROTO` in your shell/`local.sh` override the corresponding `ENGINE_NCCL_TRIM` default cleanly.

### 3. Verify all fixes are active after restart

```bash
docker logs dsv41-1017-exl3-tf 2>&1 | grep -E "NCCL transport|expert stacks|device arena:|boot growth"
```

Expected output on each rank:
- `NCCL transport ... NET/IB (8 connections)` *(was `128 connections`)*
- `expert stacks (TF_DSV41_EX_STACKS): 258 stacks read in place, 0.55 GiB not allocated`
- `device arena: ... 3090 boot buffers packed, ... in 1 mapping(s)`
- `boot growth ... worst serving point` *(~`+2.3 GiB` higher `MemAvailable` per Spark vs `v1.5.1`)*

To opt out of any individual fix for A/B debugging, set its variable to `0` in `scripts/local.sh` (e.g. `ENGINE_NCCL_TRIM=0` or `ARENA=0`) and run `./start.sh restart`.

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `DERISKED` | `0` | `0`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw); `1`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on each Spark (`...-DERISKED-EXL3-v3-2.9bpw` when `DERISKED=1`) |
| `ABLIT`, `ABLIT_OVERLAY` | `0`, *(unset)* | `1` grafts the EXL3 `5.0 bpw mul1` Keys `λ=3.5` `L10–35 attn.wo_b` overlay into `${MODEL_DIR}-ablit` (keeping stock & `/prepared` isolated; set `ABLIT_OVERLAY` for a local `.safetensors` file) |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**; independent of `POOL_TOKENS` — lowering `CONTEXT` alone does not free KV pool RAM) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `1,790 B/token`, `2.62 GiB/rank`, `KV_SPLIT=0`); lower this explicitly (e.g. `1048576` or `786432`) to reclaim KV memory |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool |
| `PREFILL_OLDEST_PCT` | unset (`0`) | Optional minimum share (`0`–`100`) of an eligible prefill round kept for the oldest admitted prompt (try `25` if long prompts starve behind repeated short ones; larger values can delay short prompts; see [#238](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/238)) |
| `SESSIONS`, `SESSION_SLOTS` | `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`, `256 MiB` RAM + `64 GiB` NVMe `/sessions`) |
| `SESSION_RESIDENT_GIB` | unset | Optional limit in GiB on idle session state kept in the KV pool (unset = unlimited, `0` = none idle; overrides `--prompt-cache-gib`; lower values leave more pool headroom and may increase restores) |
| `VISION`, `VISION_ON_WORKER`, `VISION_MAX_IMAGES` | `1`, `0`, `50` | GPU vision/video sidecar (`dsv41-vision`, up to 50 images/video frames; set `VISION_ON_WORKER=1` to run on the worker over CX7 and balance head/worker RAM; on tight hosts with large multi-image batches, lowering `VISION_MAX_IMAGES=32` bounds peak rank-0 embedding memory) |
| `VISION_WARMUP` | `0` | `1` encodes one synthetic 640×480 image before listening so the engine's startup memory check sees first-use RSS (allow extra time in `VISION_WAIT`) |
| `VISION_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to the vision sidecar only to reduce retained host memory (`0` disables) |
| `VISION_EMBED_CACHE_MIB` | `0` | Opt-in bounded CPU LRU embedding cache in `vision_encoder.py` (`0`–`4096` MiB of BF16 payloads; `0` disables; cleared on idle unload; retained across requests in sidecar process memory) |
| `VISION_IDLE_UNLOAD_S` | `0` (`60` on worker) | Idle timeout in seconds (`0`–`999999`) before `vision_encoder.py` unloads vision weights (`60` by default when `VISION_ON_WORKER=1`, `0` on head; nonzero also skips startup `VISION_PRELOAD` so weights stay off the host during boot; forwarded as `--idle-unload-s`) |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `LOOKUP_MAX_ROWS` | unset (`16`) | Optional per-stream lookup/copy window including current token (`2`–`16`, maps to `TF_DSV41_MAX_ROWS`; smaller windows can trade copy throughput for batch stability) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `PREFILL_ROWS` | unset | Optional prompt segment size for asset generation and both ranks. Use multiples of 16 from 32 to 2048, or 4096 with `PF_4K=1`. Changing this can change which Triton kernels are needed. Leave preparation on automatic and use `./start.sh restart` to rebuild missing kernels. |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode |
| `THINKING_BUDGET_LOW`, `THINKING_BUDGET_MEDIUM` | `0`, `0` | Opt-in per-effort reasoning token caps (`--thinking-budget-low` / `--thinking-budget-medium`) when a request omits `thinking_budget` (`0` disables) |
| `LOOP_GUARD` | `0` | `1` adds the engine's `--loop-guard`: closes an open think block that repeats itself verbatim (off: replies unchanged) |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | `3.5` / `2.0` / `2.0` / `2.0` | Memory admission floors, serve-dip reserve (`4.0 GiB` plus `POST_BOOT_GIB` required after startup), and `memguard` watchdog |
| `GRAPH_FLOOR_GIB`, `PF_WS_FLOOR_GIB` | `3.5` / `3.0` | Minimum available memory for new CUDA graph captures (`max(3.5, FLOOR_HARD_GIB+0.0625, PF_WS_FLOOR_GIB+0.125)`) and projected remaining memory for optional 4K/TBO workspace allocations (`max(3.0, FLOOR_HARD_GIB)`); other serving allocations can still reduce available memory below these thresholds |
| `GRAPHS_MAX`, `PROGRAMS_MAX`, `DRAFT_GRAPHS_MAX` | `24` / `64` / unset (`64`) | Per-cache limits on CUDA row/decode graph keys (`24` keys = up to `48` split graphs; `0` disables), host program arenas (`64`; `0` unlimited), and optional DSpark draft graphs (`0` disables) |
| `POST_BOOT_GIB` | unset (`0`) | Optional reserve (`TF_DSV41_POST_BOOT_GIB`) for post-boot memory growth (CUDA graphs, host programs, Engram cache, held sessions); checked in the post-boot admission check (`idle - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB`) |
| `ENGINE_NCCL_TRIM` | `1` | `1` (default) caps NCCL from 128 to 8 NET/IB connections (`NCCL_MAX_NCHANNELS=4`, `NCCL_BUFFSIZE=2097152`, and `NCCL_PROTO=Simple` under `COMM_BACKEND=roce`), reclaiming `~1.13 GiB` shmem/Spark (`0` disables; explicit `NCCL_*` env vars override) |
| `ENGINE_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to both engine containers so `~1.4 GiB` of boot weight/RoPE scratch returns to Linux (`0` disables) |
| `ARENA` | `pack` | `TF_DSV41_ARENA=pack` (default) packs all permanent boot GPU buffers into 1 contiguous mapping (`0.9–2.1 MiB` slack); set `0` to disable |
| `EX_STACKS` | `1` | `TF_DSV41_EX_STACKS=1` (default) reads 258 routed+shared expert `suh`/`svh` stacks in place, saving `0.55 GiB` GPU RAM/Spark (`0` disables) |
| `STREAM_LAZY` | `1` | `TF_DSV41_STREAM_LAZY=1` (default) allocates the `256 MiB` 1M-context stream top-k scratch only while streaming prefills run and releases it afterward (`0` disables) |
| `SPARK_ATTIC`, `SPARK_ATTIC_MIB` | `auto`, `auto` | Optional [spark-attic](https://github.com/bertholomus/spark-attic) GB10 display carveout (`auto` borrows unused display memory per rank whenever `atticd` is ready; `1` requires it on both ranks; `0` disables it) |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

### Single-Stream (`C=1`) Low-Latency Profile

If your pair primarily serves a single interactive chat or coding agent stream (`C=1`), see [`scripts/local.sh.c1-example`](scripts/local.sh.c1-example) for an opt-in low-latency preset (keeps the stock `EXPERT_TOPP=0.85` setting; note that backbone expert top-p pruning is lossy, not unpruned bit-exact):

- Uses `PARALLEL=2` (avoid `PARALLEL=1`, which disables `slot_drafts` / `MARKOV_FP8`), `LOOKUP_MIN=3`, `DSPARK_NARROW=0`, `DSPARK_FORCE_W=5`, `MHC_PROJ_MIN_ROWS=2`, `ROCE_BLOCKS=8`, `L2PF_O_NO_IX=1`, `COEF_LATE=1`, `LIN2_CLUSTER=1`, `DENSE_PDL=1`, and `SESSION_RAM_MIB=512` (`+256 MiB` host RAM over stock default).
- Pins `ROCE_CPU=18` to a GB10 Cortex-X925 P-core (verify your host's core map with `lscpu -e=CPU,MODELNAME,MAXMHZ`).
- Enables 4K prefill (`PF_4K=1`, `PF_WS_SHARE=1`, `GM_GU2=1`, `PREFILL_PIECES=0`) on the `1.5M` KV pool — run `./scripts/prepare.sh` once after enabling `PF_4K=1` to compile the 4K Triton AOT cubins (omit `PREFILL_PIECES=0`/`PF_4K` for multi-user `C>=2` interactivity).
- Author-reported results on 2× DGX Spark (`v1.4.2` + `#236` FP8 scratch fix, driver `595.112.07`, `1.5M` pool, `VISION=1`, passing author's math/code/parallel-tool/`103K` 3-needle gate): `3,010–3,182 tok/s` `50.5K` cold prefill, `3,039 tok/s` `103K` cold prefill, `71.6 tok/s` greedy prose (`T=0`), `82.4 tok/s` sampled prose (`T=1`), `120.5 tok/s` fresh code, `189.6 tok/s` history edit, and `216.8 tok/s` OpenAI `prediction` copy-edit.

## Client Prefix Caching with `billion-context` (bili)

TensorFold's session prefix cache can only resume from a **stored prefix snapshot**. A client that rewrites already-sent history mid-conversation — for example [`billion-context`](https://github.com/ranxianglei/billion-context) inserting a `[Compressed conversation section]` block at an earlier message — breaks the prompt prefix at that point. The server reports `cache=prompt_changed`, loses the cached continuation, and re-prefills the whole resulting prompt.

This was observed live with Hermes + bili: comparing two consecutive captured requests, the newer request inserted a new `[Compressed conversation section]` at message index 11 and shifted every later message down. That request logged:

```text
cache=prompt_changed at=82176 lost=82176
```

on a 107k-token prompt, producing a ~94 s TTFT. During diagnosis, `prompt_changed` dominated `tensorfold:prompt_cache_lost_tokens_total` (tens of millions of tokens lost) while `evicted`, `shed`, `expired`, `cleared`, `not_kept`, and `restore_failed` remained zero — so this is client prompt rewriting, not server cache eviction or RAM/disk pressure.

### Recommended bili settings

Pin bili to a 200k working window and make folds large and rare. Without `modelContextLimit`, bili uses the model's native 1M window and would not fold until ~750k; with a 200k cap, bili's other defaults fold more often and preserve less live context than the settings below.

```json
{
  "providers": {},
  "security": {
    "adminRelay": true
  },
  "compress": {
    "modelContextLimit": 200000,
    "maxContextLimit": "75%",
    "emergencyThresholdPercent": "90%",
    "nudgeGrowthTokens": 100000,
    "minPressureBenefitTokens": 20000,
    "preserveRecentMessages": 10,
    "preserveRecentTokens": 20000,
    "preserveRecentTools": [
      "read"
    ]
  }
}
```

Why these values:

- `modelContextLimit: 200000` bounds each session well inside the shared 1.5M-token KV pool (4 × 200k = 800k) and avoids bili treating the server's native 1M context as its denominator. It is bili's working ceiling, not a TensorFold limit.
- `maxContextLimit: "75%"` waits until ~150k tokens before forcing a fold (bili's default percentage).
- `emergencyThresholdPercent: "90%"` starts emergency truncation at ~180k, leaving 20k headroom for large tool results below the hard 200k preflight wall.
- `nudgeGrowthTokens: 100000` roughly halves proactive fold frequency versus bili's 50k default.
- `minPressureBenefitTokens: 20000` blocks tiny pressure-driven folds; a captured fold that saved only ~1.6k tokens still forced a full re-prefill.
- `preserveRecentMessages: 10` and `preserveRecentTokens: 20000` keep the live task raw so folds consume older history.
- `preserveRecentTools: ["read"]` protects freshly read files from fold→re-read loops (bili's recommended remedy).

### Limits and verification

No bili threshold makes a mid-history summary insertion free: every compression event still changes the prefix and costs one cold re-prefill of the compressed prompt. These settings reduce how often and how small those events are. For maximum cache reuse, disable compression (`"passthrough": true`, or remove the plugin) and accept raw context growth.

These thresholds are derived from the observed capture and bili's documented defaults; they have not yet been A/B benchmarked on this deployment. After restarting the client (no Spark/TensorFold restart needed), verify:

- TensorFold logs stop showing frequent `cache=prompt_changed` entries during ordinary turns.
- `tensorfold:prompt_tokens_cached_total / tensorfold:prompt_tokens_total` rises toward 95%.
- The slope of `tensorfold:prompt_cache_lost_tokens_total{reason="prompt_changed"}` falls, while `evicted`/`expired` stay at zero.

## Anthropic Messages API

`POST /v1/messages` accepts Anthropic Messages requests (streamed or not) alongside the OpenAI chat route. Send the key in `x-api-key` or `Authorization: Bearer`.

`thinking` and `output_config.effort` map to the engine's reasoning controls:

- `thinking.type: "disabled"` turns thinking off. If `thinking` is omitted on the Anthropic route, it is treated as `disabled`.
- `thinking.type: "enabled"` turns thinking on. `budget_tokens` is optional: when given it must be a positive integer strictly less than `max_tokens`, otherwise the request is refused with `thinking.budget_tokens must be positive and less than max_tokens`; when omitted or `null` the server default applies, as on the OpenAI route.
- `thinking.type: "adaptive"` turns thinking on without a fixed budget (`budget_tokens` is ignored). Use it when the client lowers `max_tokens` as the prompt grows, as Claude Code and ZCode do: with `enabled`, a fixed `budget_tokens` becomes invalid once the client shrinks `max_tokens` to that value or below.
- `output_config.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) sets `reasoning_effort`; it applies with thinking enabled.

Example:

```json
{
  "model": "DeepSeek-V4.1-Flash-1214",
  "max_tokens": 16384,
  "thinking": { "type": "adaptive" },
  "output_config": { "effort": "high" },
  "messages": [{ "role": "user", "content": "Hello" }]
}
```

---

## Troubleshooting

- **`prepare.sh`: `MODEL_DIR does not exist`** — the EXL3 checkpoint is not downloaded by `prepare.sh`. Fetch it with the `hf download` line in [Quick Start](#quick-start) (or point `MODEL_DIR` at where it already is), then re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **Repeated sentence markers in replies** ([#173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173), [#210](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/210)) — on an isolated server, run `python3 -I tools/concurrent_check.py --streams 4 --reps 2` (or with `--distinct`, `--stream`, `--tool --thinking --tokens 512`). Validates tool calls locally without executing them.
- **`start.sh`: `dsv41-vision` exits with `RuntimeError: No CUDA GPUs are available`** ([#256](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/256)) — Docker did not pass the GPU through to the sidecar container (on the head, or on the worker when `VISION_ON_WORKER=1`). Verify host `nvidia-smi`, then test passthrough inside Docker with `docker run --rm --gpus all "$IMAGE" nvidia-smi` on that Spark. After an NVIDIA driver or Docker update, reboot if host `nvidia-smi` reports a driver/library version mismatch, or refresh the NVIDIA Container Toolkit (`sudo nvidia-ctk runtime configure --runtime=docker && sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml && sudo systemctl restart docker`).
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy). If it still does not fit (for example with a desktop session on the head), lower `POOL_TOKENS` (e.g. `1048576`) or set `VISION_ON_WORKER=1` in `scripts/local.sh`. Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.
- **Server exits after ~20–40 minutes of traffic (even with lower `CONTEXT`)** — check `~/.cache/dsv41-tensorfold/logs/memguard.log` on **both** Sparks (a common signature is exit `137` on one rank followed by fail-fast exit `70` on its peer, though neither code uniquely identifies `memguard`) and `journalctl -k -n 40`. Lowering `CONTEXT` alone does not shrink `POOL_TOKENS` (`1572864` = `2.62 GiB/rank`). On tight hosts (no `spark-attic` or desktop services running), lower `POOL_TOKENS` (e.g. `1048576` or `786432`), move vision to the worker (`VISION_ON_WORKER=1`, which defaults `VISION_IDLE_UNLOAD_S=60` and skips startup preload) or set `VISION_IDLE_UNLOAD_S=60` on the head / cap `VISION_MAX_IMAGES=32`, and keep the runtime defaults (`GRAPH_FLOOR_GIB=3.5`, `GRAPHS_MAX=24`, `PROGRAMS_MAX=64`, `VISION_MALLOC_TUNING=1`). If `memguard.log` is clean and a node hard-reboots under sustained prefill at `2,200 MHz`, inspect SoC/GPU temperatures and cooling; users have reported `1,700–1,800 MHz` (`nvidia-smi -lgc 0,1800`) as a useful thermal mitigation. These script/sidecar defaults require only `./start.sh restart` (no Docker image rebuild).

---

## Repository Layout

```text
start.sh, stop.sh            start and stop both TP2 ranks
scripts/config.sh            all settings and defaults
scripts/nodes.sh             SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh           Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh   engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/memguard.sh          OOM memory watchdog on both Sparks
scripts/fleet-doctor.py      2-Spark live health, RoCE, thermal, and image/env parity check
scripts/weights-integrity.py fast/full SHA-256 manifest generator and verifier across both Sparks
scripts/hang-capture.sh      two-node hang diagnostic bundle collector
zig/Dockerfile               reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/        patches 0001-0119 applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner + PyAV video frame extraction sidecar
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0).
- `v1.5.0` lossless engine, vision, and 2-Spark fleet tooling ports draw on the sister 4× DGX Spark recipe ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) / [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) by [`@Picom-code`](https://github.com/Picom-code), MIT), including isolated truncated-JPEG recovery by [`@Suoriks`](https://github.com/Suoriks) (PR `#13`, MIT), `hang-capture.sh` by [`@njs-io`](https://github.com/njs-io) (MIT), and fleet-doctor / weight-integrity concepts inspired by Christopher Owen ([`@christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)). Full contributor list in [`CREDITS.md`](CREDITS.md).
