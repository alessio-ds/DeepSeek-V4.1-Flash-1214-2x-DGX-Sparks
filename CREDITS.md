# Credits

This repository is a recipe: scripts, a Dockerfile, and a patch series that run **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook) across two NVIDIA DGX Sparks (GB10, TP=2). Its own work is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) carries the accompanying notices.

## Model and Weights

- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash, its DSpark draft blocks, its reference inference code, and its unquantized Engram n-gram tables (shards 47 and 48 of `deepseek-ai/DeepSeek-V4.1-Flash-1017`, MIT).
- **[Mia's AI Lab](https://huggingface.co/Mia-AiLab)**: the `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` EXL3 1.7.1 (`mul1`, 2.92 bpw) quantization served by this recipe (MIT).
- **[turboderp](https://github.com/turboderp-org)**: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 quantization format (`mul1` codebook), and its quantizer (MIT).

## Engine and Kernels

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart ([ashhart](https://github.com/ashhart))** and the TensorFold contributors (Apache-2.0): the native Zig (`0.17.0`) `dsv41-serve` engine, CUDA kernels, dual-rail RoCEv2 transport, and OpenAI-compatible server (`83b5b7f1`).
- **[spark-attic](https://github.com/bertholomus/spark-attic)** by **bertholomus** (MIT OR Apache-2.0): GB10 display-carveout lending daemon (`atticd`) used optionally to place KV pool tensors in unused display memory on headless DGX Sparks.
- **[jayleaton](https://github.com/jayleaton)**: DeepSeek-V4.1 EXL3 integration and reference Triton AOT / RoPE asset tooling ([`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)).
- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: the GB10 / 2× DGX Spark TP2 CUDA & Zig optimization patch series (`zig/patches-upstream/0001`–`0113`) — including FP8 `QMMA.16832` `mul1` prefill, full-vocab graphed Markov-Gumbel DSpark drafting, `W=3→J=2` draft compaction, `KV_SPLIT=0` replicated compressed MLA KV, Engram WKV sharding & NVMe APST keepalive, deferred ALL4 mHC, compact target nucleus sampling, PTX L2 eviction hints (`0110`), RoCE extended verbs / thread-domain / 924B inline RC writes (`0111`), decode site `.x` L2PF `skip_ix` (`0112`), and bounded Engram `io_uring` `flushSq()` deadline hardening (`0113`) ported from the sister 4× DGX Spark recipe ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) / [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)).
- **Robert Wojciechowski ([`@rwojo`](https://x.com/rwojo) / `wojo`)**: spill v2, chat continuation, KV sharding, and parked-pages engine ports (`zig/patches/`), plus patch `0079` (deferred mHC coefs and per-stream PlainBlas workspaces).
- **[NiloLemos](https://github.com/NiloLemos)**: patches `0088` and `0090`–`0092` (content-keyed image rows in prompt cache, `SESSION_MARKS`, and image-aware prefill pieces), plus `VISION_IDLE_UNLOAD_S` forwarding (#254).
- **[lxman](https://github.com/lxman)**: patches `0114` (`tool_choice: "none"` prefix cache preservation, #277), `0116` (unspaced `function_calls` & nested DSML parsing, #273), `0117` (deliver active decode tokens before non-join finals, #281), `0119` (TensorFold #9830 `forgetDamaged` & slot growth, #292), `0123` (forced tool-call grammar probe/`$defs`/pattern/property order, #307), `0124` (`tool_choice: "none"` suppressed DSML stripping, #308), `0125`–`0126` (prepared digest cache & opt-in prepared-only boot, #274), plus `start.sh` fail-fast vision startup (#268), `TOOL_GRAMMAR`/sampling knobs (#312), `SESSION_DISK=0` RAM-only toggle (#310), `VISION_ADAPTIVE_TOKENS` (#309), and `POOL_TOKENS` sizing docs (#269).
- **[jds1-ai](https://github.com/jds1-ai)**: patch `0115` (pre-image text snapshot preservation across image swaps, #265).
- **[matrixfede](https://github.com/matrixfede)**: patch `0118` (vision image socket deadline / `VisionIo` fix, #271), vision sidecar reply streaming & buffer release (#270), and forwarding non-exported local NCCL memory overrides (#298).
- **[hackenschere](https://github.com/hackenschere)**: patch `0120` (count piece GPU time as prefill so writing streams keep `PREFILL_SHARE`, #287), parallel rank-0/rank-1 Triton `aot-needs` checks (#288), `PARALLEL=6` many-agents profile docs (#299), and patches `0134`–`0135` (graph-capture failure backoff & `longpf.window` prefetch stream join fixing `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`, #314).
- **[JesstLe](https://github.com/JesstLe)**: `VISION_ON_WORKER=auto` memory-aware vision sidecar placement and `./start.sh vision` live endpoint tracking (#313).
- **[olivierzach](https://github.com/olivierzach)**: patch `0121` (stop whole-prompt replay prefill on client disconnect, #285).
- **[alessio-ds](https://github.com/alessio-ds)**: patch `0122` (bounded 600 s slow-body upload deadline, #294).
- **[ldenaeyer](https://github.com/ldenaeyer)**: patch `0127` (opt-in Linux Engram in-place release shard reader & verifier, #261) and repeated required-tool troubleshooting docs (#260).
- **[NguyenPhan2810](https://github.com/NguyenPhan2810)**: patch `0128` (single-copy vision sidecar image rows, #278).
- **[npushkarev](https://github.com/npushkarev)**: patches `0129`–`0130` (opt-in FP8 QMMA MoE prefill + BF16 down2 + TC router + persistent 4K ws, #257), `0131` (bit-exact `C=1` decode turbo & DSML orphan recovery, #262), and `0132` (opt-in FP8 `engram.wkv` + bit-exact CUDA `_fuse_dec` & `x3seg.rot_in`, #263).
- **[smkzw](https://github.com/smkzw)**: `safetensors` `backend="pread"` vision weight loading fix for GB10 64K-page hosts (#291).
- **[christiantakle](https://github.com/christiantakle)**: multi-stage BuildKit `zig/Dockerfile` keeping Zig out of the runtime image with compiler cache reuse (#280).
- **[Coinupbtc](https://github.com/Coinupbtc)**: `VISION_WARMUP=1` vs `VISION_IDLE_UNLOAD_S>0` warning (#306).
- **[jensenloke](https://github.com/jensenloke)**: opt-in `tools/dsml_guard.py` client-side DSML guard (#301).

## Sister Recipes, Vision Sidecar, and Operations Tools

- **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** by **Pico (Patrick Moorhead, [`@Picom-code`](https://github.com/Picom-code))** and **[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)** by **Andy Shu ([`@blaesus`](https://github.com/blaesus))** (MIT), together with **[`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)**: sister 4× DGX Spark DeepSeek-V4.1-Flash stack from which the `v1.5.0` lossless RoCE thread-domain/inline, decode `.x` L2PF `skip_ix`, Engram `io_uring` `flushSq()` hardening, `MAX_TOKENS=262144` default, truncated-JPEG recovery, and fleet operations tools were ported and adapted.
- **[Suoriks](https://github.com/Suoriks)**: isolated subprocess truncated-JPEG recovery in `tools/vision/jpeg_recovery.py` and `tools/vision/inference/image_processor.py` (ported from `Picom-code/pico-dgx-ds4` PR `#13` / `f8ef193`, MIT).
- **[njs-io](https://github.com/njs-io)**: `scripts/hang-capture.sh` read-only stuck-engine evidence collector (adapted for 2× DGX Spark TensorFold from `Picom-code/pico-dgx-ds4` commit `6ffc606`, MIT).
- **Christopher Owen ([`@christopherowen`](https://github.com/christopherowen))**: authored [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f), whose clean-room audit inspired the fleet-doctor (`scripts/fleet-doctor.py`) and SHA-256 weight integrity manifest (`scripts/weights-integrity.py`) concepts adapted from `DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks` (zero code copied from `spark-ds41f`).

## Recipe Scripts and Validation Tools

- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: `start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/generate_assets.sh`, `scripts/memguard.sh`, `scripts/fleet-doctor.py`, `scripts/weights-integrity.py`, and `tools/exact.py` (adapted from [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold), [DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks), and [DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)).
- **webzone**: dual PCIe ConnectX-7 twin-rail RoCE detection in `scripts/nodes.sh`.
- **[Alexbob0](https://github.com/Alexbob0)**: SSH hostname worker support and `tools/end_of_turn.py`.
- **john**: per-rank rendezvous addressing.
- **[SvangenStudios](https://github.com/SvangenStudios)**: `stop.sh` exit status handling and `tools/validate.py` checks.
- **[yume-arasaki](https://github.com/yume-arasaki)**: `tools/bench.py` port default resolution.
- **Eduardo Florencio ([eduffd](https://github.com/eduffd))**: `tools/anthropiccheck.py`.
- **[krunkosaurus](https://github.com/krunkosaurus)**: `tools/concurrent_check.py`, `tools/vision_order.py`, `memguard.sh` locale-safe timing, and script/cold-vision tests.
- **Mauvis Ledford ([luciusbono](https://github.com/luciusbono))**: vision EXIF orientation handling, 128 MB request limit reporting, and checkpoint read guards.
- **[laidick](https://github.com/laidick)**: `LOOP_GUARD=1` configuration and `bash -c` worker shell execution.
- **[npushkarev](https://github.com/npushkarev)**: `scripts/local.sh.c1-example` single-stream low-latency tuning and GB10 P-core notes.
- **[Mikehutu](https://github.com/Mikehutu)**: `tools/smoothness.py` improvements.

## Hardware and Base Container

- **[NVIDIA](https://www.nvidia.com)**: DGX Spark / GB10 hardware and the `nvcr.io/nvidia/pytorch:26.07-py3` base container (CUDA, NCCL, cuBLAS; under NVIDIA's container license).
