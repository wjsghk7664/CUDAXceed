# CUDAXceed

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="docs/RELEASE_NOTES_v1.2.4.md"><img src="https://img.shields.io/badge/Version-v1.2.4-10B981.svg" alt="Version: v1.2.4" /></a>
  <a href="https://wjsghk7664.github.io/CUDAXceed/"><img src="https://img.shields.io/badge/Setup%20Hub-Interactive%20Web%20Guide-0EA5E9.svg" alt="Interactive Setup Hub" /></a>
  <a href="https://karwin7664-xceed-simulator.static.hf.space"><img src="https://img.shields.io/badge/XceedSimulator-Live%20Web%20App-8B5CF6.svg" alt="XceedSimulator Web App" /></a>
  <a href="#architecture--model-support-matrix"><img src="https://img.shields.io/badge/GPUs-Volta%20..%20Hopper%20..%20Blackwell%20sm__70..sm__121a%20(%2Bsm__61)-76B900.svg" alt="GPUs: sm_70..sm_121a (+sm_61)" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#the-xceed-ecosystem-12-fork-hub-and-spoke-architecture"><img src="https://img.shields.io/badge/Forks-12%20Specialized%20(6%20MoE%20%2B%206%20Dense)-0D9488.svg" alt="12 Specialized Forks" /></a>
  <a href="#verification--release-gate-summary"><img src="https://img.shields.io/badge/QA-37%2F37%20H100%20CTest%20%7C%20178%2F178%20E2E%20%7C%20P0%3D0%2FP1%3D0-059669.svg" alt="Verification Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>The unified C++20/CUDA upstream inference engine for the entire Xceed ecosystem — natively specialized across all 6 NVIDIA architectures (Volta <code>sm_70</code>, Turing <code>sm_75</code>, Ampere <code>sm_80/86</code>, Ada <code>sm_89</code>, Hopper <code>sm_90a</code>, Blackwell <code>sm_100a/103a/120a/121a</code>) plus Pascal <code>sm_61</code> portable compatibility, running Frontier MoE/Hybrid and Universal Dense/VLM models with native <code>FITQ 2.0</code> under one canonical <code>vx</code> suite.</strong>
</p>

<p align="center">
  <a href="https://wjsghk7664.github.io/CUDAXceed/">Interactive Setup Hub</a> &nbsp;·&nbsp;
  <a href="https://karwin7664-xceed-simulator.static.hf.space">XceedSimulator</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#architecture--model-support-matrix">Support Matrix</a> &nbsp;·&nbsp;
  <a href="#the-xceed-ecosystem-12-fork-hub-and-spoke-architecture">12-Fork Ecosystem</a> &nbsp;·&nbsp;
  <a href="#unified-engine-capabilities">Capabilities</a> &nbsp;·&nbsp;
  <a href="#verified-multi-architecture-benchmarks-v110">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#verification--release-gate-summary">QA &amp; Review Gate</a> &nbsp;·&nbsp;
  <a href="#documentation-map">Docs</a>
</p>

---

**CUDAXceed v1.1.0** is the canonical upstream Single Source of Truth (SSOT) from which all **12** specialized **`*Xceed`** (6 full MoE + Dense) and **`*Xceed-Dense`** (6 lean standalone Dense/VLM) repositories are deterministically exported and maintained.

- **One Canonical Binary Suite (`vx`)**:
  - `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, and `vx-tier` inspect, plan, chat, serve, and benchmark **MoE/Hybrid** (`hy4` `Hy4.1-flash`, `qwen4exp`, `mistral5` Nano-95B & Flash-422B, `gemma4` 26B-A4B, `ds41` `DeepSeek-V4.1-Flash`).
  - Also transparently routes **Universal Dense/VLM** (`Muse-Glimmer-1.5-30B`, `Gemma 2/3/4 12B/31B`, `Llama 3/3.3 70B`, `Qwen 2.5/3 32B`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`) with full `FITQ 2.0`, `DFlash-2`, and prefix cache parity.
  - Lean `*-Dense` standalone repos exclude all MoE translation units and emit `vx` alongside `vxd` / `txd` / `axd` / `adx` / `hxd` / `bxd` compatibility aliases.
- **Always-Runnable 2-Tier Execution Guarantee**:
  - All **6** native architecture packs (`volta`, `turing`, `ampere`, `ada`, `hopper`, `blackwell`) compile into one fat binary and dispatch at runtime per GPU (`RankRoute` + `PerDeviceOnce`, zero global static CUDA caches).
  - The universal `portable` pack runs Pascal (`sm_61`) and unspecialized combinations out-of-the-box (`✅ Portable Compat`).
- **Zero External Runtime Frameworks & Dedicated Quantization Codecs**:
  - Self-contained C++20/CUDA Tensor Core PTX/SASS: dedicated **`FITQ 2.0`** (`Container v2`, 15-code trellis, Block-128 A8, Dense/MoE/AVX2, `0 B` spills), **`XQ v4.0` + `XQ-KV v2`** (100% wire-compatible with v2.2 / v3.0: `VXQ v2.1` `80..92` & `ATXQ v2` `96..108` across Dense, MoE, CPU AVX2 INT8 offload, `TP=2/4` NVLink, and `DFlash-2`; `TXQ v1` `112..117` across Dense, CPU AVX2 offload, `TP=2/4` NVLink, and `DFlash-2`; zero-barrier 4-warp `VXQ`/`ATXQ` `M=1` `dp4a.u32.s32` + `-kCtrF*sum_a` kernels unlocked for all `cc_maj >= 7`, direct `sm_75+` `VXQ`/`ATXQ` `INT8 IMMA` prefill, 1-launch 32-warp fused `FlashAttn+Rot128`, 144/160-block decoupled `wo`/`ffn_down` mixed-precision fusion across single-GPU and `TP=2/4` NVLink, direct `HMMA.884` `M=2..32`, wide `RMSNorm+Rot128`, `FlashAttn_Glob` tree reduction, and native `--kv-mode xq2|xq3|xq4` `XQ-KV v2` online mean-centered orthonormal `R_128` spherical Lloyd-Max + unbiased QJL KV compression supporting `head_dim ∈ {128, 256, 512}` and `TP=2/4` NVLink with `O(N)` zero-VRAM decompress FP16 Tensor-Core FlashPrefill at `98.7%–99.5%` of FP16 speed and `0 B`-inner-stack `GQA4-Shared + Split-KV` long-context decode), Volta `HMMA.884`, Turing `TuringQ TQ4` `IMMA.8832` bit-sliced `W4A8`/`W4A4`, Ampere `IMMA`/`m16n8k64`, Ada `Ada-Dual-8` `AdaPair-S8` + full-rate `FP8 E4M3/128` QMMA, **Hopper `sm_90a`** native **`MXFP8`** WGMMA (`667.0 TFLOPS` H100 / `695.9–700.8 TFLOPS` H200) + 3-WG Ping-Pong WGMMA + `2×1` Cluster TMA 2D + 228 KiB FA3/MLA + `W4A8-FP8` + double-buffered SMEM VTQ WGMMA + `P4B coop4` + 2-rank 128-bit Lamport (`lamport2=0ULP`) + PDL + 50 MiB L2, and **Blackwell** 5th-gen `tcgen05`/TMEM (`sm_100a/103a`), `mxf4nvf4`, unit-scale `MXFP8` `2.00×`, and hardware 1D TMA Reduce-Add Split-K (`sm_120a/121a`) + 3-tier `VRAM ↔ RAM ↔ NVMe SSD` offload.
  - Lossless speculative decoding (`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`) and multi-protocol OpenAI / Anthropic / Responses / Ollama HTTP serving with atomic Router Mode hot-swap.

> [!NOTE]
> **What's New in `v1.1.0` + `XQ v4.0` / `XQ-KV v2` & Hopper Cycle 11b / `2× H200` Cycle 2**: Ships native **`XQ v4.0` + `XQ-KV v2`** (100% wire-compatible with v2.2 / v3.0; `VXQ v2.1` `80..92`, `ATXQ v2` `96..108`, `TXQ v1` `112..117`; `0.5–6.0 bpw` + `XQ-Forge v4.0` Beam-32/LA-6 + exact monotonic full-Hessian BCD + 144/160-block decoupled mixed-bit & Proximal Forward-KL healing cutting 0%-overlap OOD-AVG KL by `-60.7%` to `-66.1%` vs. v2.2; single-V100 `Qwen3-8B` reaches **`232.83 tok/s` `M=1` / `1,180.77 tok/s` `C=16` pure decode** on `VXQ_T2.0 + VXQ_T4F LMH` (`+15.2%` vs. v3), **`222.61 tok/s` `M=1` / `1,149.39 tok/s` `C=16`** on 144-block fused Mixed-`VXQ` `2.25 bpw` (`+13.3%`), and **`155.10 tok/s` `M=1` / `900.58 tok/s` `C=16`** on Mixed-`TXQ` `2.125 bpw` (`OOD-AVG KL 0.1588`, `0 B` spills); `XQ-KV v2` adds `O(N)` zero-VRAM decompress FlashPrefill at **`98.7%–99.5%` of FP16 prefill speed**, `0 B`-inner-stack `GQA4-Shared + Split-KV` decode (**`1.45×–1.57×`** faster than `FP16` KV at `27.5K` on `1× V100` and **`5.08×`** faster at `13.7K` on `2× V100 NV2 TP=2`), `head_dim ∈ {128, 256, 512}` (Gemma4), `TP=2/4` NVLink, and **`300/300 (100.0%)`** `4K–32K` NIAH across 15 `Qwen3-8B`/`Qwen3-14B` configs; `Qwen3-14B` `v4_b2` (`2.250 bpw`, `4.611 GiB`) scores **`73.78%` HumanEval** (`121/164`), hits **`125.81 tok/s`** (`1× V100`) / **`176.59 tok/s`** (`2× V100 NV2 TP=2`), and runs **`32K` context 100% Full-VRAM (`4.90 / 5.16 GiB`) on consumer `RTX 3060 12GB` at `656.9 tok/s` `32K` prefill**; RTX 3060 `gemma4-12b` `VXQ_T2` rises `65.92 → 69.46 tok/s`), native **`FITQ 2.0`** (Dense, MoE, TP2, Vision, DFlash-2 & 8-way AVX2 CPU offload), the **`Hopper sm_90a`** native pack + **`HopperXceed` / `HopperXceed-Dense`** forks (12-fork ecosystem; **1× H100 80GB SXM5 Cycle 11b & Large-MoE W5–W6**: native **`MXFP8`** WGMMA **`667.0 TFLOPS`**, `Muse-30B FITQ 2.0` 4K PF `11,951 tok/s` `7.01×`, `NVFP4-SP` 4K PF `12,235 tok/s` `6.58×` & `C=16` `1,248.7`, `Qwen4-35B` 4K PF `23,263 tok/s` & lossless `DFlash2` `826.6 tok/s`, `NemoChonk-95B MXFP4` 16K PF `13,254 tok/s` `6.75×` & `MTP` `373.4 tok/s`, plus single-H100 `NemoChonk-422B` 32K PF `2,816` / `MTP` `62.7` / `C=16` `152.0` & `DeepSeek-V4.1-Flash` `DSpark` KO `49.1`; **`2× H200 141GB SXM5 NV18` 100% HBM3e Full-VRAM Cycle 2**: native `MXFP8` **`695.9 / 700.8 TFLOPS`**, `NemoChonk-422B` 16K PF `6,236` / RAW `115.3` / flag-free `C=16` `642.7` (`3.81×` vs. C1 auto-DP) / `MTP` `166.7`, and `DeepSeek-V4.1-Flash` 32K PF `8,227` (`+52.3%`, exact `next=` parity) / `lamport2=0ULP` RAW `130.0` / lossless `DSpark` EN `320.4` & KO `322.4` / `T=0.7` `295.3`), **40-GPU Silicon Atlas Waves 1–4** (`acc_f32_halved` dynamic micro-probe, hardware 1D TMA Reduce-Add Split-K, `sm_120a` `MXFP8` `2.00×`, `sm_90a` WGMMA & `sm_100a/103a` `tcgen05`/TMEM hardening), **Phase 1 Roofline** (`Gemma4Moe` native `sm_70`/`sm_120a`, SuperChunk-Auto, build-time kernel stack ratchet, lossless 2-bit draft head proxy), **7 RTX 3090 regression fixes**, and **3 integrated community PRs** (`#16`, `#17`, `VoltaXceed#76`). See **[docs/RELEASE_NOTES_v1.1.0.md](docs/RELEASE_NOTES_v1.1.0.md)** and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

> [!NOTE]
> **Scope Boundary**: Video diffusion inference (**[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)** for Wan 2.1/2.2) is maintained as a standalone repository outside the LLM/VLM core.

---

## Quick Start

### 1. Build

#### Linux (`x86_64`, CUDA 12.8/12.9 or CUDA 13.x, GCC 13+ or Clang 17+)

```bash
# Unified all-architecture hub build (CUDA 12.8/12.9 covers sm_61..sm_121a incl. Volta sm_70 & Turing sm_75;
# CUDA 13.x automatically covers sm_75..sm_121a)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# Fast local-GPU developer build
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build-native -j

# Build any of the 12 specialized fork profiles (e.g., hopperxceed, turingxceed-dense, hopperxceed-dense)
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=hopperxceed-dense
cmake --build build-dense -j

# Host-only build & full unit test suite (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure

# Deterministically export all 12 specialized repos (6 MoE + 6 lean Dense) from CUDAXceed SSOT
python scripts/export_fork.py --target all --dest-root ../fanout --sync-existing
```

#### NVIDIA DGX Spark (`aarch64` / ARM64, GB10 `sm_121a` 128 GB Unified Memory, CUDA 12.9+)

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real
cmake --build build-spark -j
```

#### Windows (`x64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 or 13.x)

```powershell
# Run from "x64 Native Tools Command Prompt for VS 2022" (with nvcc on PATH)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real"
cmake --build build-cuda --parallel 8

# Host-only unit tests
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker (Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 Multi-Arch)

```bash
docker build -t cudaxceed:latest .
# Non-loopback binding (--host 0.0.0.0) requires --api-key (or --allow-unauthenticated for isolated local containers)
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080 --api-key change-me
```

### 2. Verify Support Matrix, Kernels & Prompt Integrity

```bash
# Print compiled Architecture x Model support matrix (add --live for per-GPU routes, or --json -)
./build-cuda/vx arch-matrix --live

# Synthetic GPU kernel self-checks (MoE/Core + Universal Dense/VLM — 0 failures expected)
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Standardized sparkDash / sparkDash-KO prompt checksums
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. Pull & Run Any Model Family Under `vx`

#### A. MoE & Hybrid Models (`Hy4.1-flash`, `Qwen4-35B`, `Qwen3.8-Flash-Next 125.7B`, `Mistral 5 95B/422B`, `Gemma 4 26B-A4B`, `DeepSeek-V4.1-Flash`)

```bash
# List GPU-VRAM-aware presets & pull Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 drafter
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# Probe local GPUs & inspect VRAM/offload plan + active execution tier
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# Interactive chat (strict lossless greedy)
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Responses / Ollama server (Auto Pure-PCIe / NVLink TP+EP + Zero-Copy DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# Pure prefill benchmark (TTFT-separated, f16 KV; opt-in hi-throughput prefill kernels)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# Optional: Explicit kernel opt-in/disable examples (e.g., HOBBIT mixed precision or disabling dense2)
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. Universal Dense & VLM Models (`Muse-Glimmer-1.5-30B`, `Gemma 4 12B/31B`, `Qwen3-32B`, `Llama-3.3-70B`)

```bash
# Auto-delegated unified OpenAI / Anthropic / Responses / Ollama server (full DFlash-2 + prefix cache)
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# Direct Dense CLI: Continuous Batching, 4-bit FP4-KV, Vision VLM, and Multi-GPU (FITQ)
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080

# Native 2/3/4-bit XQ-KV v2 (`xq2|xq3|xq4`, GGUF `head_dim=128|256|512`, single-GPU / PP / TP=2/4 NVLink)
./build-cuda/vx dense serve \
  --model ./models/qwen3_8b_vxq.gguf --max-slots 16 --ctx 4096 \
  --kv-mode xq3 --host 127.0.0.1 --port 8080
```

**V100 and Q4_K.** When a single SM70 GPU holds the full model and DFlash and all layer projections use Q4_K, automatic FP16 KV verification shares eight rows across active slots. Steps with more than four active slots skip drafting.

With `--kv-f16`, eligible Q4_K prompt passes of 33–192 rows use a Tensor Core MMQ kernel that unpacks weights in registers. INT8 KV keeps the previous prompt path by default. Set `AXD_VOLTA_Q4K_MMQ_INT8=1` to try MMQ with INT8 KV. The different summation order can change text even at temperature zero. This switch is independent of `AXD_VOLTA_Q4K_TC_INT8`.

The Q4_K DFlash drafter uses Tensor Cores by default when active. Set `AXD_VOLTA_Q4K_DRAFT_TC=0` to restore its previous arithmetic.

Automatic INT8 KV decoding skips GPU drafter allocation and decodes one token per slot. Pass a window of at least two such as `--spec-m 8` to draft. Set `AXD_VOLTA_Q4K_TC_INT8=1` to enable Tensor Core decoding for 3–32 rows and the eight-row automatic budget. This can change text even at temperature zero.

For multi-slot INT8 KV servers with 128-wide heads, Q4_K prompt passes of up to 128 rows use the same Tensor Core path across prefix hit lengths. Longer passes use one large matrix product, which is several times faster for long prompts. With INT8 KV, a long prompt can therefore get a different answer when part of it is already cached. Default decoding keeps the reduction order consistent across active batch sizes, which can cost throughput at four or more requests. Run `python tests/check_dense_batch_parity.py` against a local server to check repeatability. It can report mismatches with INT8 KV. `--kv-f16` makes them rare but does not rule them out.

#### C. `Hy4.1-flash` (`hy4`) & `DeepSeek-V4.1-Flash` (`ds41`)

```bash
# Hy4.1-flash (220B Hybrid Gated-MLA + LatentMoE + 0-VRAM Engram RAM + DFly2.1)
./build-cuda/vx serve /path/to/hy41-flash-vtq.gguf --stages auto --host 127.0.0.1 --port 8080

# DeepSeek-V4.1-Flash (raw HF SafeTensors directory, VTQ GGUF v3, or .vxds shards)
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

---

## Architecture × Model Support Matrix

Derived directly from [`src/arch/execution_tier.h`](src/arch/execution_tier.h) — query your local binary at any time with **`vx arch-matrix`** (or `vx arch-matrix --json -`):

| Model Family (Representative Models) | Volta (`sm_70`: V100 / Titan V) | Turing (`sm_75`: RTX 6000/8000 / 2080 Ti / T4) | Ampere (`sm_80/86`: A100 / CMP 170HX / RTX 30) | Ada (`sm_89`: RTX 4060–4090 / L40S / 6000 Ada) | Hopper (`sm_90a`: H100 / H200 / GH200) | Blackwell (`sm_100a/103a/120a/121a`: B200 / B300 Ultra / RTX 50 / Spark) | Pascal (`sm_61`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Universal Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama-3.3 70B, Qwen3-32B)* | ⭐ **Native Specialized**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`, `TP=2/4`, 50L Vision | ⭐ **Native Specialized**<br>`TuringQ TQ4` `IMMA.8832`, `IMMA.8816`, `HMMA.1688` (`<=64 KiB` SMEM) | ⭐ **Native Specialized**<br>`FITQ 2.0` / `FITQ 1.0` & `FITQ-128` `IMMA`, INT4 TC, 3-Way Hybrid, `DFlash-2` | ⭐ **Native Specialized**<br>`Ada-Dual-8`: `AdaPair-S8` IMMA + Full-Rate `FP8 E4M3/128` + Adaptive L2 | ⭐ **Native Specialized**<br>Native **`MXFP8`** (`667–701 TFLOPS`), `FITQ 2.0` `wgmma.s8`, `W4A8-FP8` WGMMA, 228 KiB FA3/FP8-KV, `2×1` Cluster TMA 2D + PDL, 50 MiB L2 | ⭐ **Native Specialized**<br>`sm_100a/103a` `tcgen05`/TMEM (227 KiB) · `sm_120a/121a` `NVFP4`, `MXFP8` 2×, TMA Reduce-Add | ✅ **Portable Compat**<br>Universal GGUF & dequant TC/SIMT |
| **`hy4` Hybrid MLA + LatentMoE**<br>*(Hy4.1-flash 220B + Engram + DFly2.1)* | ⭐ **Native Specialized**<br>`HMMA.884` / DirectRegBook `VTQ`, Lamport Hier-6, `DFly2.1` | ⭐ **Native Specialized**<br>`IMMA.8816` / `HMMA.1688` (`<=32 KiB/CTA`), `VTQ`+`FITQ`, `DFly2.1` | ⭐ **Native Specialized**<br>`IMMA.16832` / `HMMA.16816` `cp.async`, Lamport NVLink, CUDA Graph | ⭐ **Native Specialized**<br>`AdaPair-S8` + `FP8 E4M3` prefill + 17.7 MiB SWA L2 Pinning | ⭐ **Native Specialized**<br>`FITQ 2.0` + `W4A8-FP8`/`MXFP8` WGMMA + 228 KiB MLA + TMA + PDL + 50 MiB L2 | ⭐ **Native Specialized**<br>`MXFP8`/`VTQ`/`FITQ` Gated-MLA + LatentMoE + `DFly2.1` | ✅ **Portable Compat**<br>Universal CUDA fallback |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **Native Specialized**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`, 3-Tier, `DFlash2`/`MTP` | ⭐ **Native Specialized**<br>`IMMA.8816/8832` `FITQ-128` & `HMMA.1688` GDN/QSA | ⭐ **Native Specialized**<br>`FITQ 2.0` / `FITQ-128` `IMMA`, PCIe/NVLink `TP+EP`, `1×RAM mmap` | ⭐ **Native Specialized**<br>`Ada-Dual-8`: IMMA `FITQ`/`VTQ` + Adaptive L2 Persistence | ⭐ **Native Specialized**<br>`FITQ 2.0` / `FITQ-128` 2-WG WGMMA + QSA WGMMA + Q8 V2 + TMA + PDL + NVLink 4.0 | ⭐ **Native (`sm_120a/121a`)** · ✅ **Portable (`sm_100a/103a`)**<br>5th-gen `NVFP4`/`MXFP4` (`mxf4nvf4`) + `MXFP8`/`VTQ` MoE | ✅ **Portable Compat**<br>Universal TC / `__dp4a` fallback |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B & Flash-422B)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, Asymmetric `TP+EP` | ⭐ **Native Specialized**<br>`FITQ 1.0` `IMMA.8816` + `HMMA.1688` MQA/Linear | ⭐ **Native Specialized**<br>`FITQ 1.0` `128×128 IMMA`, `LL128-F16` Host-Ring, `0 B` spill | ⭐ **Native Specialized**<br>IMMA `FITQ 1.0` + Adaptive L2 Persistence | ⭐ **Native Specialized**<br>Grouped `MXFP4` `W4A8-FP8` 2-WG WGMMA + FP16 dense shadow pool (`R>=8`, Graph-safe) + flag-free `TP+EP` auto-DP bypass + Pack 5J NM ZeroSkip + NVLink 4.0 | ⭐ **Native (`sm_120a/121a`)** · ✅ **Portable (`sm_100a/103a`)**<br>5th-gen `MXFP4`/`NVFP4` & `MXFP8` + Flash-422B ragged `ffn_exp_ff` | ✅ **Portable Compat**<br>Universal FP16/dequant fallback |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ⭐ **Native Specialized**<br>Native `sm_70` `HMMA.884` + FlashPrefill + `DFlash B=16` | ⭐ **Native Specialized**<br>Native `sm_75` `HMMA.1688` + `DFlash B=16` | ⭐ **Native Specialized**<br>Native `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ⭐ **Native Specialized**<br>Native `sm_89` SWA+Global `K==V` + `DFlash B=16` + Adaptive L2 | ⭐ **Native Specialized**<br>`FITQ 2.0` + `W4A8-FP8` WGMMA + FA3 + TMA + PDL + 50 MiB L2 | ⭐ **Native (`sm_120a/121a`)** · ✅ **Portable (`sm_100a/103a`)**<br>Native `sm_120a/121a` `MXFP8`/`mxf4nvf4`/`IMMA` + Full-Rate FlashPrefill + `DFlash B=16` | ✅ **Portable Compat**<br>Universal FP16/dequant fallback |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **Native Specialized**<br>`HMMA.884` Reg-FP8/MXFP4, Zero-Serial Multi-GPU | ✅ **Portable Compat**<br>Universal CUDA fallback | ⭐ **Native Specialized**<br>`IMMA` + `cp.async` CSA2 + TP2 Graphs + 40 MB L2 Persistence | ⭐ **Native Specialized**<br>`HMMA.16816` + 72 MiB L2 Persistence + Host-Mapped `LL128` | ⭐ **Native Specialized**<br>Double-buffered SMEM VTQ WGMMA + `P4B coop4` zero-spill + 2-rank 128-bit Lamport (`lamport2=0ULP`) + `Ds41GpuKvSlab` + 228 KiB MLA + `pf_super=16384` | ⭐ **Native (`sm_120a/121a`)** · ✅ **Portable (`sm_100a/103a`)**<br>5th-gen `MXFP4`/`NVFP4` & Full-Rate `MXFP8` CED MoE | ✅ **Portable Compat**<br>Universal CUDA fallback |

---

## The Xceed Ecosystem: 12-Fork Hub-and-Spoke Architecture

Every specialized fork builds deterministically from this SSOT via two orthogonal CMake axes: **`CX_ARCH_PACKS`** × **`CX_MODEL_SCOPE`** (`all` vs `dense`), exported via `scripts/export_fork.py`:

```mermaid
flowchart TD
  HUB["CUDAXceed v1.1.0 — Upstream SSOT Hub\nVolta sm_70 · Turing sm_75 · Ampere sm_80/86 · Ada sm_89 · Hopper sm_90a · Blackwell sm_100a/103a/120a/121a (+Pascal sm_61)\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["6 Full MoE + Dense Forks (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · FITQ 2.0 / VTQ 1.0 · HMMA.884"]
    TX["TuringXceed\nsm_75 · TuringQ TQ4 · IMMA.8832"]
    AX["AmpereXceed\nsm_80/86 · FITQ 2.0 / 1.0 · IMMA"]
    ADX_M["AdaXceed\nsm_89 · Ada-Dual-8 (IMMA+FP8)"]
    HX["HopperXceed\nsm_90a · WGMMA · MXFP8 · W4A8-FP8"]
    BX["BlackwellXceed\nsm_100a/103a/120a/121a · tcgen05 / NVFP4"]
  end

  subgraph DENSE["6 Lean Standalone Dense/VLM Forks (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vxd + vx)\nsm_70 · FITQ 2.0 / VTQ 1.0 · TP=2/4"]
    TXD["TuringXceed-Dense (txd + vx)\nsm_75 · TuringQ TQ4 · 64 KiB SMEM"]
    AXD["AmpereXceed-Dense (axd + vx)\nsm_80/86 · FITQ 2.0 / 1.0 · INT4 TC"]
    ADXD["AdaXceed-Dense (adx + vx)\nsm_89 · Ada-Dual-8 · Adaptive L2"]
    HXD["HopperXceed-Dense (hxd + vx)\nsm_90a · FITQ 2.0 · MXFP8 · 228 KiB FA3"]
    BXD["BlackwellXceed-Dense (bxd + vx)\nsm_100a/103a/120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["Companion Quantization & Tuning Ecosystem"]
    T1["Morrowmake/fitq (FITQ 2.0) · XQ (VTQ) · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & TX & AX & ADX_M & HX & BX
  HUB --> VXD & TXD & AXD & ADXD & HXD & BXD
  T1 --- HUB
```

### All 12 Specialized Derivative Repositories & Profiles (`v1.1.0`)

| Fork Profile / Repository | Target GPU Architecture | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | Emitted Binaries |
| :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *(default hub)* | All nvcc-supported SMs (`sm_61..sm_121a`) | `all` *(auto-filtered)* | `all` *(MoE + Dense)* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **`voltaxceed`** (`VoltaXceed`) | Volta `sm_70` *(V100 / Titan V, CUDA 12.8–12.9)* | `volta;portable` | `all` | `vx` *(+ suite)* |
| **`turingxceed`** (`TuringXceed`) | Turing `sm_75` *(Quadro RTX 6000/8000 / 2080 Ti / T4)* | `turing;portable` | `all` | `vx` *(+ suite)* |
| **`amperexceed`** (`AmpereXceed`) | Ampere `sm_80;sm_86` *(A100 / CMP 170HX / RTX 30)* | `ampere;portable` | `all` | `vx` *(+ suite)* |
| **`adaxceed`** (`AdaXceed`) | Ada `sm_89` *(RTX 4060–4090 / L40S / RTX 6000 Ada)* | `ada;ampere;portable` | `all` | `vx` *(+ suite)* |
| **`hopperxceed`** (`HopperXceed`) | Hopper `sm_90a` *(H100 SXM5/PCIe/NVL / H200 / GH200)* | `hopper;ampere;portable` | `all` | `vx` *(+ suite)* |
| **`blackwellxceed`** (`BlackwellXceed`) | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *(B200 / B300 Ultra / RTX 50 / Spark)* | `blackwell;ampere;portable` | `all` | `vx` *(+ suite)* |
| **`voltaxceed-dense`** (`VoltaXceed-Dense`) | Volta `sm_70` *(Lean Dense/VLM only)* | `volta;portable` | `dense` *(no MoE TUs)* | `vxd` + `vx` alias |
| **`turingxceed-dense`** (`TuringXceed-Dense`) | Turing `sm_75` *(Lean Dense/VLM only)* | `turing;portable` | `dense` *(no MoE TUs)* | `txd` + `vx` alias |
| **`amperexceed-dense`** (`AmpereXceed-Dense`) | Ampere `sm_86;sm_80` *(Lean Dense/VLM only)* | `ampere;portable` | `dense` *(no MoE TUs)* | `axd` + `vx` alias |
| **`adaxceed-dense`** (`AdaXceed-Dense`) | Ada `sm_89` *(Lean Dense/VLM only)* | `ada;ampere;portable` | `dense` *(no MoE TUs)* | `adx` + `vx` alias |
| **`hopperxceed-dense`** (`HopperXceed-Dense`) | Hopper `sm_90a` *(Lean Dense/VLM only)* | `hopper;ampere;portable` | `dense` *(no MoE TUs)* | `hxd` + `vx` alias |
| **`blackwellxceed-dense`** (`BlackwellXceed-Dense`) | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *(Lean Dense/VLM only)* | `blackwell;ampere;portable` | `dense` *(no MoE TUs)* | `bxd` + `vx` alias |

> **Blackwell Datacenter Opt-In (`B200` / `B300 Ultra`)**: Default release builds target `sm_70..sm_120a` (`120a-real` / ARM64 `121a-real` on `BlackwellXceed*`), while `sm_100a` / `sm_103a` (`B200` / `B300 Ultra`) are explicit opt-in build targets via `-DVX_CUDA_ARCH="100a-real;103a-real"`.

---

## Unified Engine Capabilities

| Pillar | Summary of Built-In Capabilities |
| :--- | :--- |
| **Native Quantization Codecs & 70+ Weight Formats** | Dedicated **`XQ v4.0` + `XQ-KV v2`** (100% wire-compatible with v2.2 / v3.0: `VXQ v2.1` `80..92` & `ATXQ v2` `96..108` — Dense, MoE, CPU AVX2 INT8 offload, `TP=2/4` NVLink, `DFlash-2`; `TXQ v1` `112..117` — Dense, CPU AVX2, `TP=2/4`, `DFlash-2`; 144/160-block decoupled `wo`/`ffn_down` fusion, `XQ-Forge v4.0`, and `head_dim ∈ {128, 256, 512}` `TP=2/4` `O(N)`-prefill + `GQA4-Shared Split-KV` `XQ-KV v2`), **`FITQ 2.0`** (`Container v2`, 15 trellis codes + Plain8 + Block-128 A8 + 8-way AVX2 CPU offload), Volta `VTQ 1.0`, Turing `TuringQ TQ4`, Official `FITQ 1.0`, `FITQ-128`, Hopper **`MXFP8`** (`667.0–700.8 TFLOPS`)/`W4A8-FP8`/`FP8-E4M3-KV`, Blackwell `NVFP4`/`MXFP4`/`MXFP8`, `NL3`/`NL4`, 30+ GGUF, raw SafeTensors |
| **Lossless Speculative Decoding & Quality** | Strict lossless default (`--mode default`), `DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`, lossless 2-bit draft head proxy & fused `topk_sliced`, Grammar Jump-Forward, `--lang-guard`, `--ko-en-penalty`, `--reasoning-replay` |
| **3-Tier Memory, KV Cache & Heterogeneous Multi-GPU** | `VRAM ↔ RAM ↔ NVMe`, 3-Way Hybrid, 1× `mmap`, PCIe/NVLink `TP+EP`/`PP`/`Peer`/`Hybrid`, SuperChunk-Auto, 10 KV modes (incl. `FP8-E4M3`, Paged Radix FP4 KV, & mean-centered `2/3/4-bit` `XQ-KV v2`), `HiCache`, cross-arch `RankRoute` + `PeerLinkPolicy` + Silicon Atlas dynamic fuse probing |
| **Production Multi-Protocol Serving & VLM** | OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`), Anthropic (`/v1/messages`, `/count_tokens`), Ollama (`/api/*`), Prometheus (`/metrics`), atomic Router Mode hot-swap, Muse `to=self` reasoning split, 27L/50L Vision, Runtime LoRA |

---

## Verified Multi-Architecture Benchmarks (`v1.1.0`)

All numbers below are verified directly on physical, full-TDP hardware across **14 physical rigs / 15 master summary profiles** covering all **6 native architectures** using standardized **`sparkDash` (EN) + `sparkDash-KO` (KO)**, TTFT-separated `vx-prefill`, Best-of-3 excluding warmup (`--reps 4`; Best-of-2 where noted), and strict lossless verification (`--no-relax`). Full per-rig benchmark tables: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### 1. Cross-Architecture Verified Highlights (Single-GPU & Multi-GPU)

| Architecture & Hardware | Model & Quantization / Placement | Pure Prefill (`4K / 16K / 32K`, `tok/s`) | Lossless RAW `T=0.0` (`mean / max tok/s`) | Lossless Spec `T=0.0` (`mean / max tok/s`, `E[τ]`) | Multi-User Serve / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Volta `sm_70`**<br>`1× / 2× V100` (`FITQ 2.0`) | **`Muse-Glimmer-1.5-30B`**<br>**`FITQ 2.0`** *(Full-VRAM & 64c EPYC AVX2 Offload)* | 1× 4K: **`626.2`** *(4.11×)*<br>2× TP2 4K: **`1,133.3`** *(3.82×)* | 1× `M=1`: **`51.80`** *(2.49×)*<br>2× TP2: **`74.39`** *(2.39×)* | — | 1× `C=2` **`55.90/75.60`** · `C=8` **`78.65`** · AVX2 offload **`9.60`** (`22.9×`), `0 B` spills |
| **Volta `sm_70`**<br>`6× V100-SXM2-16GB` (`NV2 4+2`) | **`Hy4.1-flash` (`220B`)**<br>`VTQ 3.1 bpw` *(100% HBM2 + RAM Engram)* | **`1,741.8 / 1,585.3 / 1,488.6`**<br>*(8K: `1,656.2`)* | **`85.47 / 87.55`** | `DFly2.1`: **`130.46 / 180.91`**<br>*(`E[τ]` `3.51 / 5.77`)* | 6 cycles, `CUPTI dropped=0` |
| **Volta `sm_70`**<br>`1× V100` (`16G SXM2` / `32G PCIe`) | **`Muse-Glimmer-1.5-30B`**<br>`VTQ T3.5` (16G) / `VTQ T4` (32G) | 32G: **`1,351.4 / 1,265.4 / 1,100.1`** | 16G: **`41.89 / 42.50`**<br>*(+65.4% vs C1 `25.33`)* | `DFlash2`: 16G **`192.72 / 322.72`**<br>32G **`180.38 / 339.94`** *(`E[τ]` `15.94`)* | 32G `C=16` agg **`420.29`** / pure **`544.76`** |
| **Turing `sm_75`**<br>`1× / 2× Quadro RTX 6000 24GB` | **`Gemma-4-12B`** `VTQ` (1×) · **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw` (2×) | 12B: **`1,623.4 / 1,250.7 / 940.6`**<br>95B: **`2,032.8 / 2,007.7 / 1,970.7`** | 12B: **`56.64 / 57.77`**<br>95B: **`127.39 / 137.63`** | 12B `DFlash2`: **`218.13 / 358.35`**<br>95B `MTP`: **`138.12 / 161.68`** | `TuringQ TQ4` `W4A4` **`190.3 T`** GEMM / **`156.5 T`** E2E (`cos >= 0.999978`, `0 B` spill) |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`NemoChonk-Flash-422B`**<br>`FITQ 1.0 + MTP-MXFP4` *(100% HBM2e)* | **`4,124.2 / 3,856.9 / 3,845.5`**<br>*(+23.0% vs VTQ C4 `3,354.1`)* | **`81.27 / 82.98`** | `MTP`: **`176.18 / 254.28`**<br>*(`E[τ]` `4.45 / 7.29`)* | `C=16` **`1,194.81`** / overlap **`1,282.02`**, `CUPTI dropped=0`, `0 B` spill |
| **Ampere `sm_80`**<br>`1× / 2× A100-SXM4-80GB NV12` | **`Hy4.1-flash` (`220B`)**<br>`VTQ 3.1 bpw` *(100% HBM2e + RAM Engram)* | 1×: **`2,444.0 / 2,358.4 / 2,298.0`**<br>2×: **`3,980.1 / 3,791.1 / 3,636.6`** | 1×: **`75.80 / 76.44`**<br>2×: **`94.59 / 95.97`** | `DFly2.1 v2`: 1× **`101.05 / 157.11`**<br>2× **`137.55 / 217.53`** *(`E[τ]` `6.27`)* | 10 cycles, 100% CUDA Graph, `CUPTI dropped=0` |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`DeepSeek-V4.1-Flash-1214`**<br>`VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** | `DSpark`: **`128.02 / 160.84`**<br>*(`E[τ]` `5.58 / 6.54`)* | C5 converged (`<0.5%` C4→C5), `CUPTI dropped=0` |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` (`350W`) | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B: **`2,555.9 / 2,026.8 / 1,556.7`**<br>*(8.72× / 11.74× vs C1)* | Q4: **`174.69 / 228.75`**<br>G4: **`89.83 / 104.36`** | Q4 `DFlash2/DMTP`: **`331.72/508.00`** & **`356.09/482.89`** · G4: **`118.97 / 221.54`** | Q4 `C=16` **`1,803.87 / 1,999.37`** · Muse `C=16` **`1,328.76 / 1,800.91`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *(Win11 WDDM)* | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` Hybrid | Q4: **`3,120.3 / 3,415.5 / 3,410.7`**<br>Muse: **`1,043.1 / 936.4 / 847.0`** | Q4: **`68.66 / 69.86`**<br>Muse: **`16.31 / 16.48`** | Q4 `DFlash2`: **`140.35 / 203.38`**<br>Muse `DFlash2`: **`75.69 / 125.91`** | Dual-NUMA AVX2 hybrid offload + WDDM safe |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB` (`450W`) | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4: **`14,407.3 / 16,522.1 / 17,272.2`**<br>G12B: **`9,258.1 / 7,825.8 / 6,544.4`** | Q4: **`222.97 / 296.30`**<br>G12B: **`111.58 / 112.39`** | Q4: **`490.15 / 772.35`** · G12B: **`603.87 / 916.40`** · Muse: **`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** |
| **Ada `sm_89`**<br>`1× RTX 4060 Ti 16GB` (`165W`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`4,786.2 / 5,263.2 / 5,294.9`**<br>G12B: **`2,615.7 / 2,192.8 / 1,802.8`** | Q4: **`96.92 / 134.98`**<br>G12B: **`37.26 / 37.43`** | Q4: **`221.31 / 322.25`** · G12B: **`218.97 / 312.34`** · Muse: **`150.38 / 238.36`** | G12B `C=16` **`987.41 / 1,054.13`** |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *(Cycle 11b)* | **`Muse-30B`** `FITQ 2.0` / `NVFP4-SP` · **`Qwen4-35B`** `FITQ 3.4bpw` · **`NemoChonk-95B`** `MXFP4` | FITQ2: **`11,951.1 / 10,899.1 / 9,839.0`** *(7.01×)*<br>NVFP4: **`12,235.0 / 10,956.6 / 9,896.4`** *(6.58×)*<br>Q4: **`23,263.0 / 22,159.8 / 21,673.6`** · 95B: **`12,682.7 / 13,254.2 / 12,777.2`** *(6.75×)* | FITQ2: **`133.58`** · NVFP4: **`127.74`** *(5.81×)*<br>Q4: **`288.34`** · 95B: **`203.62`** *(opt-in `213.30`)* | Q4 `DFlash2-B16`: EN Struct **`826.55`** (`E[τ]=8.47`), Code **`760.91`** (`8.47`), JSON-G **`529.51`** (`4.98`), KO **`817.51`** (`8.47`) · 95B `MTP`: Code **`373.43`** (`3.10`) / Struct **`292.12`** (`2.65`) | `C=16` FITQ2 **`908.65/1,036.84`** (`6.59×`) · NVFP4 **`1,106.24/1,248.65`** · Q4 **`933.01/1,123.32`** · 95B **`897.27/998.10`** · `MXFP8` **`667.0 TFLOPS`**, `CUPTI dropped=0`, `STL=0` |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *(Large-MoE Offload W5–W6)* | **`NemoChonk-422B`** `MXFP4` *(32.3–34.4% HBM3)* · **`DeepSeek-V4.1-Flash`** `VTQ-T3` *(70.7–84.1% S3-FIFO hits + Engram)* | 422B: **`1,179.7 / 2,332.9 / 2,815.6`** *(2.30×)*<br>DS4.1: **`1,049.3 / 1,486.5 / 1,547.4`** *(mmap `1,681.3`)* | 422B: **`33.52`** *(1.43×)*<br>DS4.1: Struct **`38.25`** / Code **`23.52`** | 422B `MTP`: EN Struct **`61.09`** (`2.67`) / KO Code **`62.74`** (`3.43`) · DS4.1 `DSpark`: EN Struct **`44.46`** (`6.35`) / KO Struct **`49.08`** (`6.35`) | 422B `C=16` **`103.01/151.97`** (`noimma 157.26`) · DS4.1 `C=8` **`50.31/56.27`** · `CUPTI dropped=0` |
| **Hopper `sm_90a`**<br>`2× H200 141GB SXM5 NV18` *(100% HBM3e Cycle 2)* | **`NemoChonk-422B`** `MXFP4` (`TP+EP-2`) · **`DeepSeek-V4.1-Flash`** `VTQ-T3` (`TP+EP-2`, `0` cold + Engram) | 422B: **`6,023.7 / 6,235.8 / 6,103.9`**<br>DS4.1: **`6,241.0 / 7,920.9 / 8,227.0`** *(exact `next=`, `+52–56%`)* | 422B: **`115.33`** (`45 ms`)<br>DS4.1: **`130.00`** (`38 ms`, `lamport2=0ULP`) | 422B `MTP`: EN Struct **`166.72`** (`2.70`) / Code **`147.64`** (`2.44`) · DS4.1 `DSpark`: EN Struct **`320.41`** (`6.35`) / KO Struct **`322.38`** (`6.35`) / KO Code **`305.03`** (`6.51`) / `T=0.7` **`295.26`** | 422B Flag-Free `C=16` **`578.54/642.69`** (`411 ms`, `3.81×` vs C1 auto-DP) · DS4.1 `C=8` **`80.14/81.10`** · `MXFP8` **`695.9/700.8 TFLOPS`**, `CUPTI dropped=0` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` (`600W`) | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4: **`20,603.3 / 23,962.8 / 25,670.0`**<br>Muse: **`11,879.7 / 10,921.7 / 10,047.4`** | Q4: **`282.96 / 369.35`**<br>G31B: **`76.23 / 76.79`** · 70B: **`47.01`** | Q4 `DFlash2/DMTP`: **`552.28/866.72`** & **`590.16/818.73`** · G31B: **`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **Blackwell `sm_120a`**<br>`1× RTX 5060 Ti 16GB` (`180W`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`5,890.7 / 6,542.6 / 6,606.4`**<br>G12B: **`4,967.3 / 3,746.6 / 2,527.3`** | Q4: **`128.58 / 175.95`**<br>G12B: **`56.18 / 56.56`** | Q4: **`253.45 / 372.90`** · G12B: **`302.08 / 441.16`** · Muse: **`204.66 / 320.96`** | `C=16` G12B **`2,217.32/2,347.56`** · Q4 **`1,482.06/1,649.53`** |
| **Blackwell `sm_120a`**<br>`2× RTX 5090 64GB` *(PCIe 5.0 x8)* | **`NemoChonk-Flash-422B`**<br>`MXFP4 184.2 GiB + MTP-MXFP4` *(swap=0)* | **`1,427.9 / 2,626.1 / 3,010.0`**<br>*(4K ctx4k: `1,487.8`, 2.50× vs C1)* | C4B-LRU: **`30.52`** Struct / **`29.25`** Code | `MTP`: **`36.46`** Struct (`8.10×`) / **`34.24`** Code (`7.54×`) / **`30.87`** JSON-Guided | `C=16` RAW **`76.11 / 96.39`**, `CUPTI dropped=0` |

---

## Verification & Release Gate Summary

| Verification Gate | Verified Result |
| :--- | :--- |
| **Linux 7-Arch CUDA & Hopper `sm_90a` Gate (`v1.1.0` + Cycle 11b / H200 Cycle 2, GCC 13.3 + CUDA 12.9, `-DVX_WERROR=ON`)** | **37/37 CTest** (H100 `47.02 s`), Cycle 11b `vx dense kcheck` **`0 failure(s)`**, `vx gpu-kcheck --synthetic` Hopper **`0 failure(s)`** on H100 & both `2× H200` GPUs (incl. `hopper sm_90a ds41` `0 failure(s)` & Test 17 native **`MXFP8`** WGMMA **`667.0 TFLOPS`** H100 / **`695.9–700.8 TFLOPS`** H200), `CUPTI dropped=0`, `SW/HW Thermal Slowdown = 0 us`, WGMMA `STL=0`, FITQ 2.0 `0 B` spills (`296` Dense + `119` MoE kernels on `sm_70`/`sm_86`), `12/12` fork export selftest PASS |
| **Linux 6-Arch CUDA 12.9 Baseline (`v1.0.0`, `70;75;80;86;89;120a`)** | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels (`0` >64 KiB static SMEM) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`)** | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **Live GPU Kernel Self-Checks** | **0 failures** on Tesla V100 (`sm_70`), RTX 3060 (`sm_86` WDDM), H100 SXM5 & `2× H200` SXM5 (`sm_90a`) (`vx gpu-kcheck --synthetic` & `vx dense kcheck`) |
| **3-Lane Real-World E2E QA (`0 failed`)** | **178/178 passed**: Lane A Mock Linux+Windows (`39/39`), Lane B Live V100 (`48/48` Gemma 4 31B+Vision+DFlash2 & `44/44` Qwen4-35B+DFlash2), Lane C Live Windows 11 RTX 3060 WDDM (`47/47` Muse 30B+DFlash2) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | Bounded rounds (`max`/`high`, `-s read-only`) across every milestone & final release diff → **`P0=0 / P1=0`** |
| **License & Attribution Hygiene** | **MIT License** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (`Morrowmake/fitq`, `sparkDash`, `VTQ`, `stb`, Hopper) + banned-license scan **0 hits** |

---

## Pre-Quantized Companion Model Hub

<!-- XCEED_HF_MODELS_START -->
Curated, SHA-256-verified bundles with speculative drafters live on Hugging Face under [**`karwin7664`**](https://huggingface.co/karwin7664) — **178** checkpoints total (**178** live · **0** uploading; full 4-language catalog: **[docs/MODELS.md](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)**):

| Model Family | Checkpoints | Formats | Flagship Checkpoints (Standard & Uncensored) |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.md#1-nemochonk-flash-422b) | **6** (`6` live) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **Standard**: **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)<br>**Uncensored**: [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) |
| [**Hy4.1-flash (220B)**](docs/MODELS.md#2-hy41-flash-220b) | **8** (`8` live) | `Shared`, `VTQ 1.0` | **Standard**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.md#3-deepseek-v41-flash-1214) | **8** (`8` live) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` | **Shared / Engram**: [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) · [Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)<br>**Standard**: [FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) · [FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) · [FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) · **Uncensored**: **[VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3)** |
| [**NemoChonk-Nano-95B**](docs/MODELS.md#4-nemochonk-nano-95b) | **18** (`18` live) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **Standard**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)<br>**Uncensored**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` live) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` | **Standard**: [FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) · [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) · **Drafters**: [DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)<br>**Uncensored**: [FITQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [FITQ 4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) · [Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) |
| [**Qwen4-35B-A3B**](docs/MODELS.md#6-qwen4-35b-a3b) | **39** (`39` live) | `XQ v4.0`, `FITQ 2.0`, `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` | **Standard**: [FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) · [FITQ-128 3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) · [FITQ-128 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · **Drafters**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)<br>**Uncensored**: [FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw) · [FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw) · [FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.md#7-gemma-4-26b-a4b-moe) | **5** (`5` live) | `FITQ 1.0` | **Standard**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) |
| [**Universal Dense & VLM**](docs/MODELS.md#8-universal-dense--vlm) | **65** (`65` live) | `XQ v4.0`, `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` | **Standard**: [Muse-30B FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Muse-30B FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw) · [Muse-30B NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) · [Muse-30B VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [Gemma-4-31B NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [Gemma-4-12B NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [Llama-3.3-70B](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [Qwen3-32B](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)<br>**Uncensored**: [Muse-30B Unc FITQ2 12G](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full) · [Muse-30B Unc FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Muse-30B Unc NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) · [Gemma-4-31B Unc VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) · [Gemma-4-12B Unc NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) · [Llama-3.3-70B Unc](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) · [Qwen3-32B Unc](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) · [G4-MeroMero-v2-31B](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) |

- **Full 178-Checkpoint Catalog**: **[docs/MODELS.md](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)** · Pull VRAM-matched presets via `vx pull --list`.
- **Bidirectional Sync**: Keep GitHub catalogs and Hugging Face model cards synchronized with `python scripts/sync_hf_catalog.py --fetch-live --with-sizes --sync-github`.
<!-- XCEED_HF_MODELS_END -->

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/RELEASE_NOTES_v1.2.2.md](docs/RELEASE_NOTES_v1.2.2.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.2.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.2.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.2.ja.md)** | `v1.2.2` patch release notes: Native Gemma 4 MoE FITQ 1.0 `.fitq` serving (`VoltaXceed#83`, single-GPU & TP+EP shared-`amax` A8, `Int8Row` embeddings, `42.78`/`56.81 tok/s` V100 verified) & Mistral 5 `vtq_mod` 64-token Paged/Hybrid VRAM+RAM KV (`VoltaXceed#84`, `--kv-ram[=auto|0|1]`, `+1.77 GB` expert VRAM at 256K/512K with `2.86×` faster TTFT vs. pure RAM), `163/163` hardening fixture & 3-round Codex `gpt-6.3-astra` (`P0=0 · P1=0`) |
| **[docs/RELEASE_NOTES_v1.2.1.md](docs/RELEASE_NOTES_v1.2.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.1.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.1.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.1.ja.md)** | `v1.2.1` patch release notes: End-to-end real-world hardening (12 P0 + 17 P1 + 7 Codex R1 fixes across serving/API/tokenizer/CLI, multi-slot/multi-GPU/Paged-KV/Hopper, 128-bit `GgmlTypeBitset` & WDDM guards), permanent CI/GPU regression gates (`144/144` hardening fixture, `0` UBSan UB, `39/39` E2E Lane A), and Codex `gpt-6.3-astra` `# READY TO MERGE` (`P0=0 · P1=0`) |
| **[docs/RELEASE_NOTES_v1.2.0.md](docs/RELEASE_NOTES_v1.2.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.0.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.0.ja.md)** | `v1.2.0` minor release notes: CUDA 12.5+ Green Contexts SM partitioning (zero `libcuda` static linkage, `212.0×` p50 / `104.5×` p95 aux latency isolation), SM-level single-launch persistent `ATXQ`/`VXQ` FFN decode megakernel (`0 B` spill), upstreamed `VoltaXceed` PR `#77` `CpuLane` generation cache (+2 concurrency fixes), and 6 real-silicon fixes (`CUDAXceed #37`, `VoltaXceed #78–#82`) |
| **[docs/RELEASE_NOTES_v1.1.3.md](docs/RELEASE_NOTES_v1.1.3.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.3.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.3.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.3.ja.md)** | `v1.1.3` patch release notes: Multi-arch dedicated quantization roofline (`VXQ`/`ATXQ`/`TXQ`/`HXQ WGMMA+TMA`/`XQ-KV v2`/`FITQ 2.0 MoE`) across V100, RTX 3060 & H100 (`C=64` up to `6,137.5 tok/s`, `~5K` PF `3.76×`, `XQ-KV v2` `4.05×`–`5.56×`, `FITQ 2.0` `M=16/256` up to `3.19×`/`156.2 TOPS`, `0 B` spills) |
| **[docs/RELEASE_NOTES_v1.1.2.md](docs/RELEASE_NOTES_v1.1.2.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.2.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.2.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.2.ja.md)** | `v1.1.2` patch release notes: Hopper `sm_90a` `Qwen3-8B-Q8_0` roofline saturation (PR `#34`, `C=128` `13,065 tok/s`), FITQ 2.0 `plain8` Tensor Core prefill (`#28`), Paged KV admission control, `OpenAIServer` high-concurrency burst hardening & 6-shard CI OOM fix |
| **[docs/RELEASE_NOTES_v1.1.1.md](docs/RELEASE_NOTES_v1.1.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.1.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.1.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.1.ja.md)** | `v1.1.1` patch release notes: Hopper `sm_90a` Cycle 11b & `2× H200` Full-VRAM Cycle 2 (`MXFP8` `667–701 TFLOPS`), `DeepSeek-V4.1` true multi-slot continuous batching (`M=B` up to 16 slots), `XQ v4.0`/`XQ-KV v2`, CUDA 13 auto-probing & `@USSUERNAME` PRs (`#21`, `#24`) |
| **[docs/RELEASE_NOTES_v1.1.0.md](docs/RELEASE_NOTES_v1.1.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.0.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.0.ja.md)** | `v1.1.0` minor release notes: native `FITQ 2.0`, Hopper `sm_90a` + 12-fork ecosystem (`HopperXceed` / `HopperXceed-Dense`), H100 Cycle 5 roofline, 40-GPU Silicon Atlas Waves 1–4, Phase 1 Roofline, 7 RTX 3090 fixes & 3 community PRs (`#16`, `#17`, `VoltaXceed#76`) |
| **[docs/RELEASE_NOTES_v1.0.1.md](docs/RELEASE_NOTES_v1.0.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.1.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.0.1.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.0.1.ja.md)** | `v1.0.1` patch release notes: single all-in-one 7-arch Linux CUDA tarball (`499.99 MiB`), Windows 4-pack zips, community GGUF fast-GEMVs, agentic server hardening & 7 merged community PRs |
| **[docs/RELEASE_NOTES_v1.0.0.md](docs/RELEASE_NOTES_v1.0.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.0.0.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.0.0.ja.md)** | Full `v1.0.0` GA release notes, convergence summary, and 10-fork version bump map |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · **[한국어](docs/BENCHMARKS.ko.md)** · **[简体中文](docs/BENCHMARKS.zh-CN.md)** · **[日本語](docs/BENCHMARKS.ja.md)** | Complete 14-rig (15 master summary profiles) verified 6-architecture physical benchmark tables (incl. `1× H100` Cycle 11b + Large-MoE W5–W6, `2× H200` NV18 Full-VRAM Cycle 2 & native `MXFP8` `667.0–700.8 TFLOPS`) |
| **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** · **[한국어](docs/ARCH_FORK_GUIDE.ko.md)** · **[简体中文](docs/ARCH_FORK_GUIDE.zh-CN.md)** · **[日本語](docs/ARCH_FORK_GUIDE.ja.md)** | Two-axis `CX_ARCH_PACKS × CX_MODEL_SCOPE` system, all 12 fork profiles, and deterministic SSOT export |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** · **[한국어](docs/QUALITY_GUIDE.ko.md)** · **[简体中文](docs/QUALITY_GUIDE.zh-CN.md)** · **[日本語](docs/QUALITY_GUIDE.ja.md)** | Foreign-script leak prevention, `--lang-guard`, `--ko-en-penalty`, and recommended sampling recipes |
| **[docs/MODELS.md](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)** | Complete 4-language catalog of all 178 `karwin7664/*` Hugging Face checkpoints (178 live + 0 uploading) & engine compatibility |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** · **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Execution pipeline, 3-tier memory, precision modes, CLI flags, and `VX_*` environment variables |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | Full changelog (EN/KO/ZH-CN/JA), contributor verification gates, and security policy |
| **[Interactive Setup Hub](https://wjsghk7664.github.io/CUDAXceed/)** *(Web)* | 10-second GPU setup generator, quick fit check, verified multi-architecture benchmarks & single all-in-one 7-arch Linux (`< 500 MiB`) / Windows download guide |
| **[XceedSimulator (Web App)](https://karwin7664-xceed-simulator.static.hf.space)** · **[GitHub Repo](https://github.com/wjsghk7664/XceedSimulator)** | Full calibrated multi-architecture physics simulator (VRAM, bandwidth, multi-GPU, multi-node & diffusion planning with 4-language UI) |

---

## License

**MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Companion Hugging Face checkpoints follow their respective upstream model licenses (bundled in each model repository).
