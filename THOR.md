# Basalt on NVIDIA Jetson AGX Thor (sm_110)

This branch (`nvidia-thor-main`) is upstream [Basalt](https://github.com/jesdga95/basalt) `main` of 2026-12-29 (`9c3af8ee4`, after
the 0.12.0 release) with the same small patches as `nvidia-thor` (which stays on 0.12.0), that let it build and run on the **NVIDIA Jetson AGX Thor**: compute capability **11.0** (`sm_110`), JetPack 7 /
L4T R39, a CUDA 13 driver, 20 SMs and one ~123 GiB memory pool shared by the CPU and the GPU.

Tested model: **Qwen4-35B-A3B NVFP4** (`Qwen4-35B-A3B-NVFP4.basalt`) with its DFlash 2 drafter, on one Thor, one request at a
time. Other models are built by upstream's code but have not been run on Thor here (see [Limitations](#limitations)).

- [Why a Thor branch](#why-a-thor-branch)
- [What changed](#what-changed)
- [Measured on Thor](#measured-on-thor)
- [Build](#build)
- [Deploy](#deploy)
- [Verify](#verify)
- [Tuning notes](#tuning-notes)
- [Limitations](#limitations)
- [Keeping up with upstream](#keeping-up-with-upstream)
- [Credits and licences](#credits-and-licences)

## Why a Thor branch

1. **Upstream builds only for compute capability 12.0 and 12.1** (`cmake/target_arch.cmake`): RTX 50-series cards and the
   DGX Spark (GB10). Thor is 11.0. Upstream closed the Thor port (#2102), so Thor has to carry its own patches.
2. **Thor lacks the warp-level block-scaled FP4/FP8 tensor-core MMA** that Basalt's prompt kernels use on sm_120/121:
   `ptxas` for `sm_110a` rejects `mma.sync.aligned.kind::mxf4nvf4.block_scale...` and `...kind::mxf8f6f4.block_scale...`
   ("mma with block scale not supported on .target sm_110a"). Thor's tensor cores are of the datacenter (tcgen05) family
   instead. These instructions appear only in prompt-read (prefill) kernels and the FP8 tile header; **no Qwen4 decode
   kernel uses them**, so decode runs upstream's kernels unchanged.

Without these patches a Qwen4-only build of the `basalt` target stops at 6 of its 399 build steps, and a full build
at one more (`stq_prompt_mxfp8.cu`), every one with that `ptxas` error.

The first Thor port, [DobricLilujun/basalt `v0.7.2-thor.1`](https://github.com/DobricLilujun/basalt), stayed on Basalt
0.7.2. This branch carries its approach forward to 0.12.0, so Thor gets the five releases since then (decode kernels,
drafting, integrated-GPU and unified-memory work, and many race and synchronization fixes).

## What changed

Four commits on top of upstream, 11 files, +217 / -3 lines:

| Commit | Files | Change |
|---|---|---|
| Allow sm_110; FP8 MMA on sm_110 | `cmake/target_arch.cmake`, `include/basalt/kernels/fp8_tma/common.cuh`, `src/prefill/fp8_gemm.cu`, `src/models/qwen4exp/prefill/layout.cpp` | The build accepts 110. Where an FP8 product uses unit UE8M0 scales, sm_110 runs the plain `mma.sync.m16n8k32...e4m3` (the identical dot product). `thor_prefer_mmq_moe()`: on compute capability 11.x the NVFP4 experts' prompt path prefers MMQ (`BASALT_THOR_MOE_MODE=mmq\|fp16\|fp4` overrides). |
| sm_110 bodies for the block-scaled MMA wrappers | `src/prefill/moe_fp4_common.cuh`, `src/prefill/fp4_dense.cu`, `src/prefill/mx8_dense.cu`, `src/prefill/moe_mxfp8.cu`, `src/kernels/cuda/stq_prompt_mxfp8.cu` (a fourth commit; the `basalt` target alone does not build it) | Under `__CUDA_ARCH__ < 1200` each wrapper computes the same product with instructions sm_110 has. NVFP4 (`mma_fp4`): each K=16 slice converted with `cvt.rn.f16x2.e2m1x2` and multiplied with `mma.sync.m16n8k16.f16`, the UE4M3 scales applied in FP32. MXFP8 (`mma_mx`, `mma_mxfp8`): `mma.sync.m16n8k32.e4m3`, the UE8M0 scale bytes applied in FP32. The sm_120/121 path is untouched. |
| NVFP4 MoE prompt experts take MMQ on sm_110 | `src/models/qwen4exp/prefill/experts.hpp`, `src/models/qwen4exp/prefill/layout.hpp` | Upstream sends a Qwen4 prompt chunk of 1,024 tokens or more to the 4-bit-activation FP4 expert kernels. On Thor those run on the substitute above and are slow, so the chunk takes the INT8 MMQ kernels instead, as the 0.7.2 Thor port did. A cold 1,143-token read: 5.1 s without this commit, 0.72 s with it. |

Plus `Dockerfile.thor`, `deploy/thor/` and this file.

## Measured on Thor

One Jetson AGX Thor, nvpmodel 120 W mode, L4T R39.2.1 (CUDA driver 13.2), the GPU otherwise idle. Qwen4-35B-A3B NVFP4,
`kv fp16`, `mmap-experts`, one request at a time, the default DFlash 2 drafter. Voice-assistant style turns: a 20-question
conversation on a ~750-token system prompt, temperature 0.7, up to 220 tokens a reply, prompts cached between turns.
Three alternating rounds per engine. "v0.7.2-thor.1 (+fix)" is the 0.7.2 Thor port with one extra bit-exact kernel fix
(coalesced `dense_sk` loads, which upstream also has since 0.11.0); the unmodified 0.7.2 port is ~0.9 ms a window slower still.

| | v0.7.2-thor.1 (+fix) | **this branch (0.12.0)** |
|---|---:|---:|
| decode, tok/s | 76.6 | **89.6** (+17%) |
| ms per decode window (verify part) | 25.16 (19.81) | **22.83 (18.40)** |
| tokens per window (drafts kept) | 1.93 | 2.05 |
| cold 1,143-token prompt read | 0.78-0.83 s | **0.72-0.79 s** |
| first text of a cached turn | 121 ms | 125 ms |
| first 8 words of a cached turn | 216 ms | **196 ms** |

**This branch against `nvidia-thor` (0.12.0)**, same Thor, protocol and voice turns (3 alternating rounds): upstream's
post-0.12.0 decode kernel work brings each decode window from 22.94 to **22.37 ms** (verify 18.36 to 17.61 ms, lower in
every round) and decode from 90.9 to **92.3 tok/s**; tokens per window and prompt reads are unchanged. Its new drafting
(a second DFlash choice verified in a spare row) only runs in windows 5-8 rows wide, so it shows little on short
temperature-0.7 replies (~2.5-3-row windows); expect more from greedy or structured output.

**End to end in a voice assistant** on the same Thor (speech-to-text, this engine, streaming TTS and a remote speaker
client, all on the one GPU): 20 spoken questions per round, rounds alternated old / new / new / old, the
`basalt-thor:0.12.0` image from `Dockerfile.thor` against the 0.7.2 port, same config and client build:

| | v0.7.2-thor.1 | **this branch (0.12.0 image)** |
|---|---:|---:|
| first answer sentence reaches the speaker, median (p90) | 1.02 s (1.91) | **0.90 s (1.91)** |
| speech-to-text transcript ready | 0.48 s | 0.49 s |
| TTS wait for the answer's first audio | 0.27 s | 0.26 s |
| questions with no reply | 0 of 38 | 0 of 38 |

0.12.0 streams a decode window's tokens as one chunk (about half as many chunks per reply as 0.7.2), so count time to
words, not to chunks, when you compare the two.

Basalt's own Thor figures for the 0.7.2 port (`basalt-bench --community`, MAXN 130 W) put Thor's decode at 0.91x a DGX
Spark and its prompt reads at 0.58x: the gap is the FP4 instruction above, not memory bandwidth.

## Build

On the Thor itself (aarch64), with Docker and the NVIDIA container runtime that JetPack installs:

```sh
git clone -b nvidia-thor-main https://github.com/Shubhkirti24/basalt-Nvidia_Thor.git basalt
cd basalt
docker build -f Dockerfile.thor -t basalt-thor:0.12.0 .
```

The build downloads the CUDA 13.0.2 base images (`nvidia/cuda:13.0.2-devel-ubuntu24.04` and `-runtime-`), Ubuntu packages,
[uv](https://github.com/astral-sh/uv) (a pinned release, SHA-256 checked by `cmake/python_env.cmake`) and the server's Python
packages at the versions `uv.lock` pins. It needs no GPU; the Qwen4-only image built in about 5.5 minutes on Thor's 14 cores (5.1 GB). `docker run --rm --entrypoint cat basalt-thor:0.12.0 /opt/basalt/ELF_ARCHS.txt` shows the machine code it carries
(`sm_110` and `sm_110a`).

Other models: `--build-arg BASALT_MODELS="qwen4exp;gemma4"` (ids in `cmake/models.cmake`: qwen4exp deepseek41 qwen35 hy4flash inkling2 ernie55 gemma4 glm5next mistral5 museglimmer), see [Limitations](#limitations).

Without Docker:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=110 -DBASALT_MODELS=qwen4exp
cmake --build build -j"$(nproc)"
bin/basalt serve --config deploy/thor/basalt_config.json
```

(CUDA 13.0+ toolkit, CMake 3.24+, GCC 13, Ninja; see [building](docs/building.md).)

## Deploy

1. Put the pack in `./models`: `hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models`
   ([Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt); see [the model guide](docs/models/qwen4-35b-a3b.md)).
2. Review `deploy/thor/basalt_config.json`. The example is tuned for one Thor serving short interactive turns:
   - `max-running 1`, `kv fp16`: one request at a time, full-precision K/V (fits easily in the shared pool).
   - `mmap-experts`: experts from the file mapping, no second RAM copy; every expert still fits in the GPU's share.
   - `prompt-cache-root 512` and `tail-role-token 846`: checkpoints that let a chat's next turn resume its prompt
     (846 is Qwen's `user` token after `<|im_start|>`), so a follow-up question reads only its new tokens.
   - `reasoning-effort none`: no thinking tokens for chat replies.
   - `vram-reserve-mib 2048`: room left for other GPU programs on the same Thor.
3. Start it:

   ```sh
   docker compose -f deploy/thor/docker-compose.yml up -d
   docker logs -f basalt        # "loaded ... GiB", then "weights loaded"
   ```

   The first start reads ~30 GiB and takes about a minute from NVMe (~14 s when the pack is in the page cache). Readiness: a completion answering (`/health` can answer
   before the weights are loaded with `"loaded": false`; set `"health-loading": 503` under `server` for a proxy or a
   health check that treats any 200 as ready).
4. **Set an API key on any shared network.** Since 0.11.0 the web console can edit the config, and without a key anyone who
   reaches the port can (all but the `by_hand` settings). Put a key in `deploy/thor/api_key` and uncomment the `command:`
   line in the compose file.
5. Memory on Thor: CPU and GPU share one pool. With the example config the engine takes ~19 GiB of GPU share, ~0.5 GiB of
   RAM and, by default in 0.12.0, keeps the 10.7 GiB n-gram table in RAM (`ple-io ram` behaviour); budget ~31 GiB plus the
   page cache of the pack. Leave the rest for the other programs on the Thor.

## Verify

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"In two sentences, what is a humanoid robot?"}],"max_tokens":80,"temperature":0}'
```

`docker exec basalt sh -c 'tail -3 /data/.cache/basalt/*/engine.log'` shows each request's prompt read and decode speed
(`decode-timing: true` in the config adds per-window figures).

## Tuning notes

Measured on Thor while making this branch, so others don't have to:

- **Decode is bandwidth-bound and already close to the ceiling** for the expert kernels and the output head. A plain
  streaming read on Thor's GPU reaches 240-255 GB/s; the routed-expert kernels run at ~230-240 GB/s.
- **Clocks are not a lever** in the 120 W mode: the memory and GPU clocks already ramp to their maximum during decode.
- **`ple-io ram` vs `direct`** made no decode difference for this pack.
- **A shared GPU costs more than any kernel change**: a vision model looping on the same GPU stretched decode windows
  from ~25 ms to 30-53 ms.
- **Keep each turn's prompt prefix stable.** A client that trims its history every few turns changes the prompt's start
  and forces a full re-read (~1 s for ~1,500 tokens). Trimming in larger, rarer blocks (e.g. keep 32 lines, drop 16 at a
  time) removed almost all such re-reads in a 39-turn test with no decode cost.
- Basalt's `--profile` turns off programmatic dependent launch and side-stream overlap: use it for a breakdown, never
  for A/B timing.

## Limitations

- Tested end to end only with **Qwen4-35B-A3B NVFP4** on one Thor, one request at a time. Peer, split and tensor modes
  (several GPUs) do not apply to a single Thor.
- **MXFP4-weight (W4A8) prompt kernels trap on sm_110** (`mma_mxfp8` with E2M1 weights has no plain-MMA substitute yet).
  Packs with MXFP4 experts will stop on their first long prompt; NVFP4 and MXFP8 packs do not use that path.
- The NVFP4 and MXFP8 prompt substitutes are correct but slower than native tensor cores; Qwen4's prompt reads avoid them
  through MMQ. The 0.7.2 port's cuBLASLt (tcgen05) path for NVFP4 *dense* prompt products is not carried over: Qwen4's
  dense projections are int8, so it does not use it.
- Replies are not bit-identical to the 0.7.2 port's (upstream changed kernels, drafting and sampling since).
- Upstream's `ctest` suite has not been run on this branch.

## Keeping up with upstream

```sh
git remote add upstream https://github.com/jesdga95/basalt.git
git fetch upstream
git rebase upstream/main          # on nvidia-thor
cmake --build build -j"$(nproc)" -- -k 0 2>&1 | grep -E "FAILED|block scale"
```

A new upstream kernel that uses the block-scaled MMA fails the build with "mma with block scale not supported on .target
sm_110a"; give its wrapper an `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200` body like the ones in the second commit.

## Credits and licences

- [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo and contributors, MIT licence (`LICENSE`,
  `THIRD_PARTY_LICENSES`).
- The sm_110 substitutes and the MMQ preference are from the first Thor port,
  [DobricLilujun/basalt `v0.7.2-thor.1`](https://github.com/DobricLilujun/basalt), carried forward to 0.12.0 here.
- Thor port to 0.12.0, measurements and documentation: Shubhkirti Prasad, with Claude.
