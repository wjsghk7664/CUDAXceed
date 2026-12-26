# CUDAXceed v1.0.1 Release Notes — Community GGUF Kernels, Agentic Serving Hardening & 4-Pack Prebuilt Releases

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.1** is the first coordinated ecosystem patch release across `CUDAXceed` and all **10 specialized derivative repositories** (`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, and all five lean `*-Dense` forks). Building on `v1.0.0`, this release delivers vectorized community GGUF fast-GEMV kernels (`0 B` spills across all 6 architectures), production coding-agent and HTTP server hardening, 4-pack (`<2 GiB`) Linux and Windows prebuilt release packaging, Windows UTF-8 / WDDM TDR / host RAM safety fixes, and four merged community pull requests.

---

## 1. Release Highlights

### 1.1 Server, Coding Agents & WebUI Hardening

- **Multi-Protocol Agentic API Hardening**: Strengthened OpenAI `/v1/chat/completions` & `/v1/responses`, Anthropic `/v1/messages`, and Ollama `/api/chat` & `/api/generate` handling across both MoE (`src/serve/{openai,anthropic,http_server,cli,chat_template,gpu_backend,webui_html}.*`) and Dense (`src/dense/server/{openai_server,protocol_adapters,webui_html}.*`) servers, returning structured `context_length_exceeded` error codes on context-window overflow.
- **Strict Qwen4 Jinja `reasoning_effort` Normalization (`src/serve/openai.cpp`)**: Automatically maps `"none" -> "off"` when templates require `'off'`, normalizes `"medium" -> "high"` for strict templates without a `'medium'` branch, and resolves conflicts between `reasoning_effort` and explicit `enable_thinking` overrides to prevent Jinja `Conflicting thinking settings` exceptions.
- **Fail-Closed Non-Loopback Auth Guards (`src/serve/{cli,http_server}.cpp`, `src/dense/cli/axd_main.cpp`)**: Binding to non-loopback addresses (such as `--host 0.0.0.0`) requires `--api-key <key>` or `VX_API_KEY` by default, with explicit `--allow-unauthenticated` opt-in available for isolated local containers; lightweight `GET`/`HEAD` `/api/version` probes remain accessible for client discovery.
- **Clean Shutdown, UTF-8 Truncation & Scheduler Stability**: Guaranteed clean `SIGINT`/`SIGTERM` shutdown (`rc=0`) even while HTTP Keep-Alive sockets remain open, eliminated trailing `U+FFFD` (`0 \ufffd`) on mid-codepoint token-limit truncation, and hardened WebUI rendering plus `src/dense/spec/batch_scheduler.{h,cpp}` (`tests/serve_protocol_fixture.cpp`: **`3,235` checks**).

### 1.2 CLI, `vx pull`, Auto-Discovery & 4-Pack Prebuilt Release DX

- **Centralized Version & Diagnostic Banner (`src/core/version.h`)**: Unified `VX_VERSION_STR = "1.0.1"` (`print_version_banner`) across `CMakeLists.txt`, `scripts/export_fork.py`, and all 10 `fork/profiles/*.cmake` profiles.
- **Linux & Windows 4-Pack Prebuilt Release Workflows (`<2 GiB` Each)**: Expanded `.github/workflows/release.yml` (exported across all 10 forks) to build and verify 4 CUDA 12.9 architecture packs (`sm_70..75`, `sm_80..86`, `sm_89..90a`, `sm_120a`) plus host-only archives on both Linux (`glibc <= 2.35`, static `libstdc++`) and Windows x64 (`MSVC /WX`), each hard-checked `<2 GiB` with combined `SHA256SUMS.txt`, alongside updated `scripts/package_windows_release.ps1`.
- **Installer, `vx pull`, Bundle Auto-Discovery & CLI Parity**: Upgraded `scripts/vx_pull.py`, `scripts/install.sh`, `scripts/install.ps1`, and `Dockerfile`; improved automatic bundle/drafter discovery (`src/serve/bundle_discovery.cpp`, `src/dense/cli/bundle_hub.cpp`) and Dense/MoE CLI flag parity (`--kv` alias for `--kv-mode`, `--stages`, `--exact-fp32`, `--allow-unauthenticated` across `src/cli/{vx_main,vx_dense_only_main}.cpp`, `src/dense/cli/axd_main.cpp`, `src/dense/plan/dense_planner.{h,cpp}`, `src/spec/tree.{h,cpp}`, and `src/mistral5/mistral5_backend.cpp`).
- **4-Language 147-Model Catalog & Single-V100 Offload Speedup**: Added the 4-language 147-checkpoint `karwin7664/*` Hugging Face catalog and `scripts/sync_hf_catalog.py` (`a6e40e4`), plus faster long-context prefill and decode on a single offloading V100 for `Mistral 5` (`34196a9`).

### 1.3 Community GGUF Kernels, Loader, Windows & Multi-GPU Stability

- **Vectorized Community GGUF Fast-GEMV Kernels (`0 B` Spills Across All 6 Archs)**: Added vectorized fast GEMV kernels (`src/dense/kern/gpu_ggml_dequant_sm86.cuh`, `src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`) for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, and `Q4_0`, verified at `0 B` spills across `sm_70/75/80/86/89/120a` and passing **`196/196` Fast-GEMV Sweep** + **`30/30` Suite 7a** (`src/dense/cli/axd_kcheck.cu`).
- **GGUF Loader, Gemma 3 SWA & Community Drafter / SafeTensors Support**: Added Gemma 3 scalar `attention.sliding_window_pattern` periodicity handling (`src/dense/model/dense_model.cpp`), improved multi-shard GGUF filename resolution with explicit missing-shard diagnostics (`src/gguf/gguf.cpp`), and broadened community DFlash GGUF and raw Hugging Face SafeTensors directory loading (`src/dense/spec/dflash_drafter.{h,cu}`, `src/dense/cli/axd_main.cpp`).
- **Multi-GPU `TP` / `PP` & Heterogeneous BAR1 P2P Safety**: Added `can_use_gguf_tp()` (`src/dense/engine/tp2_engine.cu`) with clean Pipeline Parallelism (`PP`) fallback when model dimensions or devices are ineligible for TP, and enforced `vx::multi::probe_live_pair_link()` BAR1 P2P safety across `src/multi/multi_engine.cpp` to prevent unsafe cross-arch or non-atomic P2P hangs.
- **Windows UTF-8, WDDM TDR & Host RAM Preflight Protection**:
  - Added UTF-8 safe file I/O (`vx::platform::fopen_utf8` via `_wfopen_s` on Windows in `src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}`), VT100 Unicode console handling, and Windows `VirtualUnlock` working-set cache release.
  - Added WDDM command-queue flush (`cudaStreamQuery` every 8 layers on prefill chunks `M >= 512`) in `src/dense/engine/hybrid_engine.cu` to stay safely inside the Windows 2-second TDR window.
  - Unified `vx::platform::ram_probe()` host RAM preflight checks across `DeepSeek-V4.1` (`src/ds41/ds41_engram.cpp`), `Hy4.1-flash` (`src/hy4/hy4_engram.cpp`), and Dense planning (`enforce_host_ram_preflight` in `src/dense/plan/dense_planner.cpp`).

### 1.4 Upcoming `v1.1` Quantization Roadmap

> [!NOTE]
> **Upcoming `v1.1` Roadmap**: Dedicated **`FITQ 2.0`** quantization format support remains scheduled for the upcoming **`v1.1`** minor release across `CUDAXceed` and all 10 architecture forks. `v1.0.1` ships with verified `VTQ 1.0`, `TuringQ TQ4`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `MXFP8`, `NL3`/`NL4`, and 30+ community GGUF formats.

---

## 2. Integrated Community Pull Requests

Thank you to the community contributors whose merged PRs are integrated into `CUDAXceed v1.0.1` and propagated across all 10 forks:

- **`@bsc00111130-droid`** (**`CUDAXceed#13`**, merged `8f21922` / commit `a08f9c2`): Prevented FITQ/VTQ exact S1 reference fallbacks from shadowing specialized `dense2` and `hc3` kernels in `src/kern/registry.{h,cpp}`, pinned with **`77` selection invariants** in `tests/plan_fixture.cpp`.
- **`@ALLOC20`** (**`VoltaXceed-Dense#13`**, merged `e440905b`, resolving `VoltaXceed-Dense#12`): Fixed `sm_70` TP=2 DFlash-2 startup crash (rank-0 full LM head + DFlash-2 with rank-1 `VisionEncoder` VRAM balance), added `sm_70` Tensor-Core GQA `k_flash_spec_m8n8k4_d128_sm70` (`168` registers, `0 B` spills), added paged KV support to `k_flash_prefill_m8n8k4_d128_sm70`, upgraded P2P AllReduce to 128-bit (`k_tpn_cta_torq_fused_norm_rot128`, `0 B` spills across `sm_70`/`sm_86`/`sm_120a`), and added hybrid host prefill.
- **`@SINANJJ-tech`** (**`CUDAXceed#12`**, merged `d5f5515`): Split prebuilt CUDA release tarballs into 4 architecture packs (`<2 GiB` each to comply with GitHub Release asset size limits), extended to both Linux and Windows workflows in `v1.0.1`.
- **`@USSUERNAME`** (**`CUDAXceed#10`** merged `b357f1b` / `65e5faf` & **`CUDAXceed#11`** merged `29f0705` / `e2fc31a`): Added the initial vectorized `Q4_K` GEMV fast path + community DFlash GGUF compatibility, and eliminated `U+FFFD` corruption on partial UTF-8 bytes at token-limit boundaries.

---

## 3. Verified Dual-Platform Test Matrix

All results below are primary measurements recorded on physical hardware prior to tagging `v1.0.1` (zero estimates):

| Verification Target | Platform, Hardware & Conditions | Verified Result |
| :--- | :--- | :--- |
| **Linux 6-Arch CUDA 12.9 Build & CTest** | GCC 13.3 + CUDA 12.9 (`70;75;80;86;89;120a`, `-DVX_WERROR=ON`) | **247/247 targets**, `0` errors, `0` warnings, **30/30 CTest** (`3,235` serve protocol checks, `77` S1 selection invariants) |
| **Live V100 Kernel Self-Checks** | Tesla V100 (`sm_70`), Linux CUDA 12.9 | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV + Native FITQ 1.0 + Volta `m8n8k4`) |
| **Live Dual-V100 TP=2 (`Qwen3-8B`)** | 2× Tesla V100-SXM2-16GB (`sm_70`), `Qwen3-8B-Q8_0.gguf`, `T=0.0` lossless | PCIe `PIX`: **`78.31 tok/s`** · NVLink `NV2`: **`114.24 tok/s`** (bit-identical, strictly lossless) |
| **Live Dual-V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB (`sm_70`), NVLink `NV2`, `gemma4-31b-win16g-dflash.gguf`, `T=0.0` lossless | **`64.47 tok/s`** (`E[τ]=2.14`, lossless; `VisionEncoder` balanced on rank-1, `free_after=5916.8 MiB`) |
| **Live V100 MoE & Dense HTTP/SSE Soak** | Tesla V100 (`sm_70`), `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` & Dense server | `reasoning_effort="none"` & `"medium"` HTTP `200`, clean `SIGINT` shutdown (`rc=0`), Dense HTTP/SSE soak **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 Build & CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`, RTX 3060 12 GB WDDM) | **236/236 targets**, `0` errors, `0` MSVC warnings, **30/30 CTest** |
| **Live Windows RTX 3060 Functional Suite** | Windows 11, RTX 3060 12 GB (`sm_86` WDDM) | `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV), `vx gpu-kcheck --synthetic` **`0 failure(s)`**, Korean UTF-8 path `fopen_utf8` **PASS** (`0 \ufffd`), non-loopback fail-closed **PASS**, PowerShell AST **`0` errors** |
| **Pre-Release PR Review Gate** | Codex PR Review Gate v2.1 (`gpt-6.3-astra`) | Scheduled as final pre-tag merge gate on the frozen `v1.0.1` diff |

---

## 4. 10-Fork Ecosystem Patch Version Bump Map (`v1.0.0 → v1.0.1`)

All 10 specialized derivative repositories are deterministically synchronized from `CUDAXceed v1.0.1` via `scripts/export_fork.py --target all --sync-existing` (verified by `tests/test_export_fork.py` — `ALL 10 TARGETS PASS`) and receive a coordinated patch bump to **`v1.0.1`**:

| Repository | Scope | Target SM (`CX_ARCH_PACKS`) | Binary / Alias | Version Bump |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ suite) | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | Lean Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ suite) | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | Lean Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ suite) | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | Lean Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ suite) | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | Lean Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ suite) | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | Lean Dense/VLM | `sm_120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
