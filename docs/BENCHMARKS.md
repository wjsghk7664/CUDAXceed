# CUDAXceed v1.1.0 — Verified Multi-Architecture Physical Benchmarks

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="BENCHMARKS.ko.md">한국어</a> &nbsp;|&nbsp; <a href="BENCHMARKS.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="BENCHMARKS.ja.md">日本語</a>
</p>

All numbers below are transcribed verbatim from the verified `CUDAXceed v1.0.0–v1.1.0` physical benchmark campaign (**14 physical hardware rigs / 15 master summary profiles**, covering all **6 native NVIDIA GPU architectures**: **Volta `sm_70`**, **Turing `sm_75`**, **Ampere `sm_80/86`**, **Ada `sm_89`**, **Hopper `sm_90a`**, and **Blackwell `sm_120a`**). No estimates, extrapolations, or unmeasured comparisons are included.

---

## 1. Measurement Policy & Hardware Gate

- **Standard Prompt Suites**: TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO) only (legacy `bench12` excluded).
- **Pure Prefill**: Measured TTFT-separated via `vx-prefill` across `4K / 8K / 16K / 32K` context lengths.
- **Decode & Speculative Decoding**: Best-of-3 excluding warmup (`--reps 4`, or Best-of-2 excluding warmup where explicitly noted), strictly lossless (`--no-relax`, `E[τ]` verified), reporting `T=0.0` / `T=0.7` and multi-user continuous batching (`C=1/2/4/8/16`) with exact quantization format, bit-width (`bpw`), VRAM/RAM placement, and interconnect.
- **Physical Roofline Convergence**: Multi-cycle CUPTI (`dropped=0`), zero-spill `ptxas` (`STL=0`), and `<2%` remaining physical roofline headroom proof across flagship single-GPU and multi-GPU workloads.
- **Quantization Format Coverage (`v1.1.0` + `XQ v4.0` + Hopper Cycle 11b / `2× H200` Cycle 2)**: Dedicated **`FITQ 2.0`** (`Container v2`, 15-code trellis, Block-128 A8, Dense/MoE/AVX2), **`XQ v4.0`** (`VXQ`/`ATXQ`/`TXQ`), and native Hopper **`MXFP8`** WGMMA (`667.0 TFLOPS` on H100 / `695.9–700.8 TFLOPS` on H200, `0 failures`) are shipped and physically verified alongside `VTQ 1.0`, `TuringQ TQ4`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, and standard GGUF.

---

## 2. Build, CTest, 3-Lane E2E QA & Code Review Gate Summary

| Gate / Target | Platform & Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Linux 7-Arch CUDA & Hopper `sm_90a` Gate (`v1.1.0` + Cycle 11b / H200 Cycle 2)** | GCC 13.3 + CUDA 12.9 (`70;75;80;86;89;90a;120a`, `-DVX_WERROR=ON`) | **37/37 CTest** (H100 `47.02 s`), `vx dense kcheck` `0 failure(s)`, `vx gpu-kcheck --synthetic` `0 failure(s)` on H100 & both `2× H200` GPUs (incl. `hopper sm_90a ds41` `0 failure(s)` & Test 17 native **`MXFP8`** WGMMA **`667.0 TFLOPS`** H100 / **`695.9–700.8 TFLOPS`** H200), `CUPTI dropped=0`, `SW/HW Thermal Slowdown = 0 us`, WGMMA `STL=0`, FITQ 2.0 `0 B` spills (`sm_70`/`sm_86` `296` Dense + `119` MoE kernels) |
| **Linux 6-Arch CUDA Baseline (`v1.0.0`)** | GCC 13.3 + CUDA 12.9 (`70;75;80;86;89;120a`, `-DVX_WERROR=ON`) | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels (`0` >64 KiB static SMEM) |
| **Windows MSVC + CUDA Build** | MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`) | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **GPU Synthetic Kernel Checks** | Live Tesla V100 (`sm_70`), RTX 3060 (`sm_86` WDDM), H100 SXM5 & 2× H200 SXM5 (`sm_90a`) | **0 failures** (`vx gpu-kcheck --synthetic` & `vx dense kcheck`) |
| **3-Lane Real-World E2E QA** | Lane A Mock (Linux+Win `39/39`) · Lane B V100 (`48/48` + `44/44`) · Lane C Win11 RTX 3060 (`47/47`) | **178/178 passed, 0 failed** (OpenAI, Anthropic, Responses, Ollama, Vision, DFlash2, Tool Calling, Router Mode) |
| **Codex PR Review Gate v2.1** | `gpt-6.3-astra` (bounded rounds, `-s read-only`) | **`P0=0 / P1=0`** · MIT license & `THIRD_PARTY_NOTICES.md` · Banned-license scan `0 hits` |

---

## 3. Single-GPU Verified Physical Benchmarks (9 Profiles)

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | **FITQ 2.0** (1× V100 `sm_70`, `0 B` spills) | 4K: **`626.2`** *(DirectRegTC `HMMA.884`)* | `M=1`: **`51.80`** *(72.5% of `71.4` roofline; GEMV `89.6%` HBM2)* | — | C=2 agg **`55.90`** / pure **`75.60`** · C=4 **`66.48`** · C=8 **`78.65`** | 4K PF `152.4→626.2` (`4.11×`); RAW `20.81→51.80` (`2.49×`); C=2 `7.62×` / `9.00×` |
| **`Muse-Glimmer-1.5-30B`** | **FITQ 2.0** (1× V100 + 64-core EPYC 7452, 65.1% FFN AVX2 offload) | — | E2E **`9.60`** *(CPU kernel `47.3 ms/tok`, PCIe H2D roofline saturated)* | — | — | E2E `0.42→9.60` (`22.9×`); CPU kernel `1,580.3→47.3 ms/tok` (`33.4×`) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |
| **`VX-P6-120B (MoE)`** | VTQ 3.4 bpw (V100-PCIE-32GB 250W, f16 KV) | 4K: `898.8` / 16K: `857.5` / 32K: `840.0` | EN Struct `35.70` / EN Code `40.52` | DFlash2 (Lossless): mean `56.84` / max `77.02`, E[τ] mean 6.32 / max 11.09 | — | C1 P0 hang fixed |
| **`Qwen4-35B-A3B`** | FITQ 4.2 bpw (V100-PCIE-32GB 250W) | 4K: `3,937.8` | — | — | C=1 `328.80` · C=16 steady `809.59` / overlap `891.61` | — |

### Turing (`sm_75`) — 1x Quadro RTX 6000 24GB (260W, 549 GB/s GDDR6)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | VTQ (100% Full-VRAM) | 4K: `1,623.4` / 16K: `1,250.7` / 32K: `940.6` | mean `56.64` / max `57.77` (10p) | DFlash2 (Lossless): mean `218.13` / max `358.35`, E[τ] 2.27–11.55 | — | — |
| **`Muse-Glimmer-1.5-30B`** | VTQ 3.6 bpw (100% Full-VRAM) | 4K: `799.5` / 16K: `750.7` / 32K: `689.6` | mean `27.44` / max `28.42` (10p) | DFlash2 (Lossless): mean `138.76` / max `238.79`, E[τ] 2.54–15.88 | — | — |
| **`Gemma-4-31B-IT`** | VTQ (1x 24GB) | 4K: `589.5` / 16K: `460.0` / 32K: `362.9` | mean `23.41` / max `24.36` (10p) | DFlash2 (Lossless): mean `110.40` / max `187.21`, E[τ] 2.49–14.11 | — | — |
| **`Qwen4-35B-A3B-KO`** | VTQ 4.2 bpw (1x 24GB) | — | mean `73.12` / max `97.71` | DFlash2-B16 (Lossless): mean `102.19` / max `128.63`, E[τ] max 8.47 | — | — |
| **`NemoChonk-Nano-95B`** | VTQ 3.4 bpw (~49.9% VRAM + 20T CPU offload) | 4K: `589.3` / 16K: `583.2` / 32K: `571.3` | mean `54.48` / max `62.83` | — | — | — |

### Ampere (`sm_86`) — 1x RTX 3060 12GB (170W, Windows 11 WDDM + TR 2970WX)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (100% Full-VRAM) | 4K: `3,120.3` / 16K: `3,415.5` / 32K: `3,410.7` | mean `68.66` / max `69.86` (10p) | DFlash2 / Native MTP (Lossless): mean `140.35` / max `203.38`, E[τ] mean 4.52 / max 7.73; MTP mean `137.77` / max `177.95` (E[τ] 5.07/7.50) | — | RAW `63.56→68.66` (1.08×) |
| **`Muse-Glimmer-1.5-30B`** | FITQ 1.0 (Hybrid GPU+Dual-NUMA CPU AVX2 offload) | 4K: `1,043.1` / 16K: `936.4` / 32K: `847.0` | mean `16.31` / max `16.48` (10p) | DFlash2 (Lossless): mean `75.69` / max `125.91`, E[τ] mean 9.97 / max 15.94 | — | RAW `10.47→16.31` (1.56×); Spec `55.12→75.69` (1.37×) |
| **`Gemma-4-31B-IT`** | FITQ GGUF (Hybrid 12GB VRAM + 59/60 i8 CPU AVX2) | 4K: `633.6` / 16K: `486.8` | mean `4.51` / max `4.58` (10p) | DFlash2 (Lossless): mean `18.38` / max `33.88`, E[τ] mean 7.64 / max 14.17 | — | 4K PF `470.0→633.6` (1.35×); C1 crash fixed |
| **`NemoChonk-Nano-95B`** | FITQ 2.0 bpw (Hybrid 12GB VRAM + CPU offload) | — | EN Struct `15.54` / EN Code `10.74` | Native MTP (Lossless): EN Struct `46.55` (E[τ]=2.47) / EN Code `39.07` (E[τ]=4.19) | — | — |

### Ampere (`sm_86`) — 1x RTX 3090 24GB (350W, 843.6 GB/s GDDR6X)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM, f16 KV) | 4K: `2,555.9` / 16K: `2,026.8` / 32K: `1,556.7` | mean `89.83` / max `104.36` (10p) | DFlash2 (Lossless): mean `118.97` / max `221.54`, E[τ] mean 6.91 / max 13.19 | — | 4K PF `293.1→2,555.9` (8.72×); RAW `57.00→89.83` (1.58×); Spec `67.47→118.97` (1.76×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.2 bpw (100% Full-VRAM, 10,240 experts) | — | mean `174.69` / max `228.75` (10p) | DFlash2 / DMTP (Lossless): mean `331.72` / max `508.00`, E[τ] mean 5.46 / max 9.44; DMTP mean `356.09` / max `482.89` (E[τ] 6.16/9.44) | C=16 steady `1,803.87` / overlap `1,999.37` | — |
| **`Muse-Glimmer-1.5-30B`** | FITQ 4.5 bpw (100% Full-VRAM, int8 KV) | — | C1 Struct `43.02` (pure `43.40`) | DFlash2 (Lossless): C1 `439.90` (pure `504.99`, E[τ]=15.94) | C=16 agg `1,328.76` / pure `1,800.91` (E[τ]=15.94) | — |
| **`Gemma-4-31B-IT`** | AX FITQ (100% Full-VRAM, int8 KV) | — | C1 Struct `37.52` (pure `37.68`) | DFlash2 (Lossless): C1 `326.76` (pure `350.51`, E[τ]=13.42) | C=8 agg `796.89` / pure `857.25` (E[τ]=12.83) | — |

### Ada (`sm_89`) — 1x RTX 4060 Ti 16GB (165W, 256.1 GB/s GDDR6)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `2,615.7` / 16K: `2,192.8` / 32K: `1,802.8` | mean `37.26` / max `37.43` (10p) | DFlash2 (Lossless): mean `218.97` / max `312.34`, E[τ] mean 7.65 / max 10.62 | C=16 agg `987.41` / pure `1,054.13` (E[τ]=9.29) | 4K PF `2,369.0→2,615.7` (1.10×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,316.2` / 16K: `1,252.3` / 32K: `1,183.8` | mean `19.53` / max `19.54` (5p) | DFlash2 (Lossless): mean `150.38` / max `238.36`, E[τ] mean 10.26 / max 15.94 | C=8 agg `513.83` / pure `760.89` (E[τ]=15.94) | 4K PF `1,248.2→1,316.2` (1.05×); Spec `145.38→150.38` (1.03×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (100% Full-VRAM C=1) | 4K: `927.8` / 16K: `783.9` / 32K: `655.5` | mean `18.29` / max `18.36` (5p) | DFlash2 (Lossless): mean `124.34` / max `221.18`, E[τ] mean 8.33 / max 14.17 | — | — |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (100% Full-VRAM) | 4K: `4,786.2` / 16K: `5,263.2` / 32K: `5,294.9` | mean `96.92` / max `134.98` (10p) | DFlash2 (Lossless): mean `221.31` / max `322.25`, E[τ] mean 5.50 / max 8.79 | C=8 agg `691.55` | — |

### Ada (`sm_89`) — 1x RTX 4090 24GB (450W, 919.8 GB/s GDDR6X, 72 MiB L2)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.2 bpw (100% Full-VRAM) | 4K: `14,407.3` / 16K: `16,522.1` / 32K: `17,272.2` | mean `222.97` / max `296.30` (10p) | DFlash2 / DMTP (Lossless): mean `490.15` / max `772.35`, E[τ] mean 5.76 / max 9.22; DMTP mean `498.68` / max `704.09` (E[τ] 6.21/9.44) | C=16 agg `2,894.87` / overlap `3,178.73` | — |
| **`Gemma-4-12B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `9,258.1` / 16K: `7,825.8` / 32K: `6,544.4` | mean `111.58` / max `112.39` (10p) | DFlash2 (Lossless): mean `603.87` / max `916.40`, E[τ] mean 7.41 / max 10.62 | C=16 agg `2,916.33` / pure `3,087.22` (E[τ]=9.13) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `4,837.3` / 16K: `4,549.2` / 32K: `4,329.1` | mean `55.67` / max `55.76` (10p) | DFlash2 (Lossless): mean `404.29` / max `687.88`, E[τ] mean 9.54 / max 15.94 | C=16 agg `1,888.63` / pure `2,591.13` (E[τ]=15.94) | 4K PF `4,323.2→4,837.3` (1.12×); Spec `429.17→404.29` (0.94×) |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `3,675.6` / 16K: `3,100.9` / 32K: `2,592.7` | — | DFlash2 (Lossless): mean `317.32` / max `563.67`, E[τ] mean 8.29 / max 14.17 | C=8 agg `908.50` / pure `1,106.28` (E[τ]=12.44) | 4K PF `3,277.9→3,675.6` (1.12×); Spec `297.76→317.32` (1.07×) |

### Hopper (`sm_90a`) — 1x NVIDIA H100 80GB HBM3 SXM5 (132 SMs, measured HBM3 ~2,910–2,974 GB/s, `CUPTI dropped=0`, `STL=0`, `SW/HW Thermal Slowdown = 0 us`)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0` / `T=0.7`, `tok/s` & `E[τ]`) | Multi-User Serve (`T=0.0`, `tok/s`) | C0 → Cycle 11b Final |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B-FITQ2-16G-32k`** *(W1)* | **FITQ 2.0** (`3.61 bpw`, `11.69 GiB`, 100% HBM3, INT8 KV) | 4K: **`11,951.1`** / 16K: **`10,899.1`** / 32K: **`9,839.0`** | `M=1` Struct: **`133.58`** | — | Pure-AR `C=1`: `124.43`/`128.91` · `C=4`: `270.87`/`281.69` · `C=8`: `500.46`/`537.36` · `C=16`: **`908.65`** agg / **`1,036.84`** pure | 4K/16K/32K PF **`7.01× / 6.51× / 6.00×`** (C0 `1,704.5/1,673.9/1,639.9`); `C=16` **`6.59×`** vs C0 (`+34.2% / +35.6%` vs C5 `677.23/764.40`); RAW `121.47→133.58` |
| **`AX-Muse-Glimmer-1.5-30B-NVFP4`** *(W2)* | **NVFP4-SP** (`W4A8-FP8` WGMMA, `4.50 bpw`, `14.60 GiB`, 100% HBM3, INT8 KV) | 4K: **`12,235.0`** / 16K: **`10,956.6`** / 32K: **`9,896.4`** | `M=1` Struct: **`127.74`** | — | Pure-AR `C=1`: `119.72`/`123.44` · `C=4`: `354.40`/`373.08` · `C=8`: `665.84`/`717.64` · `C=16`: **`1,106.24`** agg / **`1,248.65`** pure | 4K/16K/32K PF **`6.58× / 6.01× / 5.57×`** (C0 `1,859.5/1,821.9/1,775.4`); RAW `22.00→127.74` (**`5.81×`** vs C0, **`+50.7%`** vs C5 `84.76`); `C=16` **`+40.2% / +43.4%`** vs C5 (`789.15/870.93`) |
| **`VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`** *(W3)* | **FITQ-128** `3.4 bpw` (100% HBM3 `10,240` experts `13.25 GB`, `f16` KV) + `DFlash2-B16` | 4K: **`23,263.0`** / 16K: **`22,159.8`** / 32K: **`21,673.6`** *(`br4`/`br8` QSA ITS deadlock fixed, `0 failures`)* | EN Struct: **`288.34`** | `DFlash2-B16` (Lossless, `--no-relax`) C11b `T=0.0`: EN Struct **`826.55`** (`E[τ]=8.47`), EN Code **`760.91`** (`8.47`), EN JSON-Guided **`529.51`** (`4.98`), KO Struct **`817.51`** (`8.47`) *(C10: EN `T=0.7` Struct `763.79` / Code `673.92`, KO `T=0.0` Code `697.03` / Free JSON `528.37`)* | `C=16` Struct: **`933.01`** steady / **`1,123.32`** overlap-dec | 4K/16K/32K PF **`+29.3% / +35.1% / +40.5%`** (C0 `17,998.1/16,400.4/15,422.8`); RAW **`+25.6%`** vs C5 (`229.50`); `CUPTI dropped=0` |
| **`BX-NemoChonk-Nano-95B-Uncensored-MXFP4`** *(W4)* | **MXFP4** (`W4A8-FP8` WGMMA, 100% HBM3 `47.92 GB` experts, `f16` KV) | 4K: **`12,682.7`** / 16K: **`13,254.2`** / 32K: **`12,777.2`** | `T=0.0` Struct: **`203.62`** *(min TTFT `30 ms`; `213.30` w/ `VX_HOPPER_M5_MOE_R1=1`)* | Native MTP (`depth=3`, `T=0.0`): Code **`373.43`** (`E[τ]=3.10`, min TTFT `40 ms`), Struct **`292.12`** (`E[τ]=2.65`, min TTFT `30 ms`) | `C=16` Struct: **`897.27`** steady / **`998.10`** overlap-dec · Code: **`826.04`** steady / **`933.11`** overlap-dec | 4K/16K PF **`6.42× / 6.75×`** (C0 `1,975.9/1,963.9`); `C=16` CUPTI `1,485.4 ms → 937.53 ms` (`dropped=0`) |
| **`NemoChonk-Flash-422B-Pruned-MXFP4`** *(W5 · Large-MoE Offload)* | **MXFP4** (`32.3–34.4%` HBM3 `[58.15–61.83/179.95 GB]` + pinned RAM `119.4–130.8 GB`, `12× AVX-512 VNNI` + Pack 5J NM ZeroSkip, `f16` KV) | 4K: **`1,179.7`** / 16K: **`2,332.9`** / 32K: **`2,815.6`** *(C2 `super_chunk=32768`, exact `next=1095/2085/1135`)* | `T=0.0` Struct: **`33.52`** *(min TTFT `949 ms`)* | Native MTP (`depth=3`, `31.9%` HBM3): C2 `T=0.0` EN Struct **`61.09`** (`E[τ]=2.67`), KO Code **`62.74`** (`3.43`), EN Code `48.89` (`1.95`); C1b 7-suite `T=0.0` EN Code **`56.37`** (`2.62`), Prose `51.90` (`1.95`), Free JSON `50.20` (`2.07`), JSON-G `43.92` (`3.22`), KO Struct `60.01` (`2.82`); `T=0.7` EN Code `43.75` (`1.87`) / Struct `42.06` (`2.25`) | `C=16` RAW `T=0.0`: Struct **`103.01`** steady / **`151.97`** overlap-dec (`noimma` `105.55/157.26`) · Code **`69.57`** steady / **`100.12`** overlap-dec *(C1b `70.77/102.93`)* | 4K/16K/32K PF **`1.50× / 2.06× / 2.30×`** vs C0 (`785.9/1,132.3/1,225.7`); RAW **`1.43×`** vs C0 (`23.40`); `CUPTI dropped=0` |
| **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *(W6 · Large-MoE Offload)* | **VTQ-T3** (`32.1–35.1%` HBM3 slots `[4,924–5,395/15,360]`, S3-FIFO **`70.7%`** DSpark / **`76.9%`** RAW / **`84.1%`** `C=8` HBM3 hits + `202.8 GB` Pinned-RAM Engram-FP8 + `6.06 GB` VRAM DSpark) | 4K: **`1,049.3`** / 16K: **`1,486.5`** / 32K: **`1,547.4`** *(C1b default `pf_super=16384`, `next=223/340/223`; `mmap=1` 16K **`1,681.3`** / 32K **`1,664.6`**)* | `T=0.0` Struct: **`38.25`** (`484 ms`) / Code: **`23.52`** (`1,015 ms`) | `DSpark` (Lossless, auto cold-steal ON): C1b `T=0.0` EN Struct **`44.46`** (`E[τ]=6.35`), Code **`28.86`** (`4.70`), Prose **`30.56`** (`2.51`), Free JSON **`28.61`** (`4.88`), JSON-G **`31.63`** (`5.52`), KO Struct **`49.08`** (`6.35`), KO Code **`34.58`** (`6.05`); C0 `T=0.7` EN Struct `36.31` (`5.40`) / Code `24.03` (`3.79`) | `C=8` RAW `T=0.0`: Struct **`50.31`** steady / **`56.27`** overlap-dec (`2,504 ms`) · Code **`24.00`** steady / **`26.46`** overlap-dec (`5,126 ms`) | `DSpark` Struct **`+18.8%`**, Code **`+15.8%`**, KO Code **`+16.6%`** vs C0 (`37.43/24.92/29.65`); `CUPTI dropped=0` |

### Blackwell (`sm_120a`) — 1x RTX 5060 Ti 16GB (180W, 386.6 GB/s GDDR7, PCIe 5.0 x8)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 4.50 bpw (6.24 GiB Full-VRAM) | 4K: `4,967.3` / 16K: `3,746.6` / 32K: `2,527.3` | mean `56.18` / max `56.56` (10p) | DFlash2 (Lossless): mean `302.08` / max `441.16`, E[τ] mean 7.45 / max 11.09 | C=16 agg `2,217.32` / pure `2,347.56` (E[τ]=9.09) | 4K PF `4,773.2→4,967.3` (1.04×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ 3.85 bpw (12.48 GiB Full-VRAM) | 4K: `1,688.2` / 16K: `1,609.1` / 32K: `1,531.8` | mean `30.62` / max `30.65` (10p) | DFlash2 (Lossless): mean `204.66` / max `320.96`, E[τ] mean 10.32 / max 15.94 | C=16 agg `641.88` / pure `930.44` (E[τ]=15.94) | 4K PF `1,089.9→1,688.2` (1.55×); RAW `25.98→30.62` (1.18×); Spec `195.28→204.66` (1.05×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (11.95 GiB Full-VRAM) | 4K: `1,141.6` / 16K: `936.4` / 32K: `704.2` | mean `28.07` / max `28.24` (10p) | DFlash2 (Lossless): mean `159.91` / max `285.22`, E[τ] mean 8.32 / max 14.17 | — | 4K PF `851.1→1,141.6` (1.34×); RAW `20.87→28.07` (1.34×); Spec `153.52→159.91` (1.04×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (8.56 GB Full-VRAM) | 4K: `5,890.7` / 16K: `6,542.6` / 32K: `6,606.4` | mean `128.58` / max `175.95` (10p) | DFlash2-B16 (Lossless): mean `253.45` / max `372.90`, E[τ] mean 5.33 / max 8.79 | C=16 steady `1,482.06` / overlap `1,649.53` | — |

### Blackwell (`sm_120a`) — 1x RTX 5090 32GB (600W, 1,525.6 GB/s GDDR7, 96 MiB L2)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.5 bpw (100% Full-VRAM) | 4K: `20,603.3` / 16K: `23,962.8` / 32K: `25,670.0` | mean `282.96` / max `369.35` (10p) | DFlash2 / DMTP (Lossless): mean `552.28` / max `866.72`, E[τ] mean 5.70 / max 9.44; DMTP mean `590.16` / max `818.73` (E[τ] 6.14/9.44) | C=16 agg `3,449.58` / overlap `3,984.34` | — |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `8,084.9` / 16K: `5,920.4` / 32K: `4,248.4` | mean `76.23` / max `76.79` (10p) | DFlash2 (Lossless): mean `496.00` / max `870.27`, E[τ] mean 8.47 / max 14.17 | C=16 agg `3,849.86` / pure `4,133.64` (E[τ]=12.79) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `11,879.7` / 16K: `10,921.7` / 32K: `10,047.4` | mean `93.20` / max `93.45` (10p) | — | C=16 agg `1,143.33` / pure `1,212.86` (E[τ]=1.00) | — |
| **`Llama-3.3-70B-Instruct`** | Win32G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,741.5` / 16K: `1,492.3` | mean `47.01` / max `47.10` (10p) | — | — | RAW `30.82→47.01` (1.53×) |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM) | 4K: `961.7` / 16K: `622.6` / 32K: `345.0` *(C1)* | mean `107.89` / max `121.00` (10p) | DFlash2 (Lossless): mean `176.89` / max `333.79`, E[τ] mean 6.94 / max 13.19 | C=16 agg `1,348.97` / overlap `1,402.35` | — |

---

## 4. Multi-GPU Verified Physical Benchmarks (6 Rigs)

### Volta (`sm_70`) — 6x Tesla V100 SXM2 16GB (96 GiB HBM2, NV2 4-GPU + 2 PCIe, Dual EPYC 7452 1 TiB RAM)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 + DSpark (Zero-Swap Offload) | 4K: `855.2` / 16K: `1,100.3` / 32K: `1,141.1` | mean `47.65` / max `73.21` (10p) | DSpark (Lossless): mean `109.66` / max `148.10`, E[τ] mean 5.70 / max 6.83 | — | 4K PF `749.5→855.2` (1.14×); Spec `97.66→109.66` (1.12×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed + Native MTP (Zero-Swap Offload) | 4K: `1,393.9` / 16K: `1,391.9` / 32K: `1,396.4` | mean `53.25` / max `66.74` (10p) | Native MTP (Lossless): mean `64.89` / max `121.85`, E[τ] mean 2.95 / max 3.96 | — | 4K PF `390.1→1,393.9` (3.57×); RAW `29.85→53.25` (1.78×); Spec `45.04→64.89` (1.44×) |
| **`Hy4.1-flash (220B MoE)`** | VTQ 3.1 bpw (100% HBM2 Experts + 0-VRAM Engram RAM) | 4K: `1,741.8` / 8K: `1,656.2` / 16K: `1,585.3` / 32K: `1,488.6` | mean `85.47` / max `87.55` (10p) | DFly2.1 (Lossless): mean `130.46` / max `180.91`, E[τ] mean 3.51 / max 5.77 | — | 4K PF `111.1→1,741.8` (15.68×); RAW `14.88→85.47` (5.74×); Spec `19.66→130.46` (6.64×); `CUPTI dropped=0` |

### Turing (`sm_75`) — 2x Quadro RTX 6000 48GB (PCIe 3.0 x16 cross-NUMA, Dual Xeon 4114, 187 GiB RAM)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Nano-95B`** | VTQ 3.4 bpw (100% Full-VRAM across 2x 24GB) | 4K: `2,032.8` / 16K: `2,007.7` / 32K: `1,970.7` *(C4 probe 4K: `2,512.8`)* | mean `127.39` / max `137.63` | Native MTP (Lossless): mean `138.12` / max `161.68`, E[τ] max 3.17 | — | 4K PF `1,440.5→2,032.8` (1.41×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed 140.69 GiB (Zero-Swap Offload) | 4K: `372.3` / 16K: `468.3` / 32K: `481.2` | mean `8.15` / max `10.52` | — | — | 4K PF `125.6→372.3` (2.96×) |
| **`Qwen4-35B-A3B-KO`** | VTQ 4.2 bpw (2x TP/EP Full-VRAM) | — | mean `96.40` / max `131.66` | DFlash2-B16 (Lossless): mean `152.17` / max `194.90`, E[τ] max 8.47 | — | — |
| **`Qwen3.8-Flash-Next-125.7B`** | GGUF (PP-2 Zero-Swap) | 4K: `673.3` / 16K: `930.3` / 32K: `1,023.4` | mean `56.89` / max `83.82` | Native MTP (Lossless): mean `109.93` / max `178.13`, E[τ] max 7.06 | — | — |

### Ampere (`sm_80`) — 2x A100-SXM4-80GB NV12 (160 GiB HBM2e, 600 GB/s NVLink, 500W/GPU, EPYC 7763)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 (189 GB) + DSpark (~155 GiB HBM2e + RAM, swap=0) | 4K: `2,075.6` / 16K: `2,582.8` / 32K: `2,662.8` | mean `70.75` / max `106.22` (10p) | DSpark (Lossless): mean `128.02` / max `160.84`, E[τ] mean 5.58 / max 6.54 | — | 4K PF `1,030.6→2,075.6` (2.01×); RAW `35.62→70.75` (1.99×); Spec `71.14→128.02` (1.80×); `CUPTI dropped=0` |
| **`NemoChonk-Flash-422B-Pruned (FITQ)`** | FITQ 1.0 + MTP-MXFP4 (100% HBM2e VRAM 142.7 GiB) | 4K: `4,124.2` / 16K: `3,856.9` / 32K: `3,845.5` | mean `81.27` / max `82.98` (10p) | Native MTP (Lossless): mean `176.18` / max `254.28`, E[τ] mean 4.45 / max 7.29 | C=16 MTP steady `1,194.81` / overlap `1,282.02` | 4K PF `1,266.1→4,124.2` (3.26×); RAW `42.19→81.27` (1.93×); `CUPTI dropped=0` |
| **`NemoChonk-Flash-422B-Pruned (VTQ)`** | VTQ-mixed 140.69 GiB (100% HBM2e VRAM 128.15 GiB) | 4K: `3,354.1` / 16K: `3,289.5` / 32K: `3,124.1` | mean `77.59` / max `79.64` (10p) | Native MTP (Lossless): mean `118.33` / max `151.70`, E[τ] mean 3.03 / max 3.83 | C=16 MTP steady `950.86` / overlap `1,103.21` | 4K PF `925.8→3,354.1` (3.62×); Spec `80.67→118.33` (1.47×); `CUPTI dropped=0` |
| **`Hy4.1-flash (220B MoE)`** (1× A100-SXM4-80GB) | VTQ 3.1 bpw (100% HBM2e Experts + 0-VRAM Engram RAM) | 4K: `2,444.0` / 8K: `2,400.7` / 16K: `2,358.4` / 32K: `2,298.0` | mean `75.80` / max `76.44` (10p) | DFly2.1 v2 (Lossless): mean `101.05` / max `157.11`, E[τ] mean 3.56 / max 6.17 | — | 4K PF `110.0→2,444.0` (22.22×); `CUPTI dropped=0` |
| **`Hy4.1-flash (220B MoE)`** (2× A100-SXM4-80GB NV12) | VTQ 3.1 bpw (100% HBM2e Experts + 0-VRAM Engram RAM) | 4K: `3,980.1` / 8K: `3,889.5` / 16K: `3,791.1` / 32K: `3,636.6` | mean `94.59` / max `95.97` (10p) | DFly2.1 v2 (Lossless): mean `137.55` / max `217.53`, E[τ] mean 3.68 / max 6.27 | — | 4K PF `107.6→3,980.1` (36.99×); `CUPTI dropped=0` |

### Ada (`sm_89`) — 2x RTX 4090 48GB (450W/GPU, Dual EPYC 7702, 961 GiB RAM, Zero-Swap)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 (~402 GiB 100% In-Memory, swap=0) | 4K: `903.9` / 16K: `1,152.6` / 32K: `1,207.2` | mean `50.33` / max `59.52` (10p) | DSpark (Lossless): mean `70.59` / max `96.99`, E[τ] mean 5.36 / max 6.74 | — | 4K PF `477.2→903.9` (1.89×); RAW `20.80→50.33` (2.42×); Spec `19.96→70.59` (3.54×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed 140.69 GiB (~21% VRAM / ~79% RAM, swap=0) | 4K: `980.2` / 16K: `1,006.1` / 32K: `1,086.2` | mean `22.41` / max `26.36` (10p) | Native MTP (Lossless): mean `25.61` / max `42.73`, E[τ] mean 2.92 / max 3.85 | C=16 MTP steady `180.49` / overlap `204.47`; C=16 RAW steady `230.58` / overlap `244.02` | 4K PF `364.3→980.2` (2.69×); RAW `21.04→22.41` (1.07×); Spec `21.74→25.61` (1.18×) |

### Hopper (`sm_90a`) — 2x NVIDIA H200 141GB HBM3e SXM5 NV18 (279.6 GiB usable HBM3e, measured 4,028–4,033 GB/s/GPU, 700W/GPU, NvLinkP2P, Dual Xeon 8570 112c, 2,164 GB RAM, 100% Full-VRAM Cycle 2)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0` / `T=0.7`, `tok/s` & `E[τ]`) | Multi-User Serve (`T=0.0`, `tok/s`) | Cycle 1 → Cycle 2 Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Flash-422B-Pruned-MXFP4`** *(W5 · Full-VRAM Cycle 2)* | **MXFP4** (`TP+EP-2` NV18, **100.0% HBM3e** `[179.95/179.95 GB]` / `185.94 GB` w/ MTP, `graph=on`, `ll8=nvlink`, `VX_M5_HOPPER_DENSE_F16=1`, `f16` KV) | 4K: **`6,023.7`** / 16K: **`6,235.8`** / 32K: **`6,103.9`** *(exact `next=1095/1009/27602`, `super_chunk=8192`)* | EN Struct: **`115.33`** (`min TTFT 45 ms`) / EN Code: **`114.98`** (`66 ms`) | Native MTP (`depth=3`, `T=0.0`): C2 EN Struct **`166.72`** (`E[τ]=2.70`, `45 ms`), EN Code **`147.64`** (`2.44`, `66 ms`) *(C1 full 7-suite: KO Code `229.33` `E[τ]=4.62`, KO Struct `186.04`, EN Struct `178.89`, JSON-G `162.04`, `T=0.7` Code `138.72`)* | **Flag-free Auto-DP Bypass `C=16` RAW**: Struct **`578.54`** steady / **`642.69`** overlap-dec (`min TTFT 411 ms`) · Code **`479.58`** steady / **`538.09`** overlap-dec (`546 ms`) | PF **`+4.3–4.4%`** vs C1 (`5,770.4/5,970.4/5,853.1`); `C=16` Struct **`+34.0% / +32.0%`** & TTFT `-34.7%` vs C1 TP+EP (`431.88/486.81`, `629 ms`; **`3.81×`** vs C1 auto-DP `168.75`); `CUPTI dropped=0` |
| **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *(W6 · Full-VRAM Cycle 2)* | **VTQ-T3** (`TP+EP-2` NV18, **100.0% HBM3e** `15,360/15,360` experts, `0` cold / `0.00 GiB` H2D, `lamport2=0ULP`, `pf_super=16384`, `PINNED_RAM` Engram-FP8 + `VRAM` DSpark) | 4K: **`6,241.0`** / 16K: **`7,920.9`** / 32K: **`8,227.0`** *(default `VX_HOPPER_DS41_MHC_TF32=0`, exact `next=223/685/4693`)* | EN Struct: **`130.00`** (`38 ms`) / EN Code: **`129.24`** (`68 ms`) *(`lamport2=0ULP`)* | `DSpark` (Lossless, `P4B coop4` + `lamport2=0ULP`): `T=0.0` EN Struct **`320.41`** (`E[τ]=6.35`), Code **`228.55`** (`5.52`), Prose **`180.13`** (`3.10`), Free JSON **`260.56`** (`5.52`), JSON-G **`276.59`** (`5.77`), KO Struct **`322.38`** (`6.35`), KO Code **`305.03`** (`6.51`); `T=0.7` EN Struct **`295.26`** (`6.35`), Code **`276.85`** (`6.05`) | `C=8` RAW `T=0.0` *(pre-batching serial 1-slot `Ds41GpuKvSlab` swap)*: Struct **`80.14`** steady / **`81.10`** overlap-dec (`187 ms`) · Code **`77.68`** steady / **`79.15`** overlap-dec (`309 ms`) | 4K/16K/32K PF **`+55.5% / +56.3% / +52.3%`** vs C1 (`4,013.5/5,066.6/5,402.5`); `DSpark` Prose **`+22.0%`**, KO Code **`+18.5%`**, EN Struct **`+15.1%`**, `T=0.7` Code **`+14.4%`**; `CUPTI dropped=0` |

> **DeepSeek-V4.1 (`ds41`) True Multi-Slot Continuous Batching (`M = B` Resident KV, up to `16` slots) — Controlled Real-Silicon A/B Verification (`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`, `ctx=4096`, `T=0.0`, `PINNED_RAM` Engram-FP8)**: The `2× H200` Cycle 2 `C=8` row above (`80.14 tok/s`) was captured on the prior serial 1-slot KV-swap path before `forward_decode_batch` (`M = B`) was implemented (`2× H200` re-measurement with true `M = B` batching is not yet measured). On `4× Tesla V100-SXM2 16GB` (`sm_70`, PP-4, `37.4%` VRAM resident + CPU AVX2 offload), controlled A/B serving measured `C=1` **`30.14 tok/s`**, legacy serial `C=8` (`VXDS_RESIDENT_KV_SLOTS=1`) **`29.09 tok/s`** (`0.97×`), true `M = B` batched `C=4` **`61.60 tok/s`** (`2.04×`), `C=8` **`78.45 tok/s`** (**`2.60×` vs `C=1` / `2.70×` vs serial `C=8`**), `C=16` (`kv_slots=16`) **`80.40 tok/s`** (`2.30×` vs `34.94` `C=1`), pinned LRU eviction (`8` slots on `4` resident) **`52.80 tok/s`** (`1.44×` vs `36.60`), and `DSpark` `C=1` (`63.66`) → `C=4` batched (`61.38`) → `C=1` (`63.54`, exact match); on `2× V100` `TP+EP-2` (`lamport2=0ULP`, `13.9%` VRAM), `C=1` `32.27` → `C=8` batched **`51.01 tok/s`** (`1.58×`).

### Blackwell (`sm_120a`) — 2x RTX 5090 64GB (575W/GPU, PCIe 5.0 x8, Core Ultra 9 285K, 187 GiB RAM)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Flash-422B-Pruned`** | MXFP4 184.2 GiB + MTP-MXFP4 5.85 GiB (100% Pinned RAM+VRAM, swap=0) | 4K: `1,427.9` / 4K(ctx4k): `1,487.8` / 16K: `2,626.1` / 32K: `3,010.0` | C4B-LRU EN Struct `30.52` / Code `29.25` (C5 whole `22.45` / `22.63`) | Native MTP (Lossless): EN Struct `36.46` (E[τ]=2.54) / EN Code `34.24` (E[τ]=2.06) / JSON-Guided `30.87` (E[τ]=3.17) | C=16 RAW steady `76.11` / overlap `96.39` | 4K PF `594.1→1,427.9` (2.40×); 4K PF `2.50x (+150.4%)`, MTP Struct `8.10x (+710.2%)`, RAW C4B `6.02x (+502.0%)`; `CUPTI dropped=0` |

---

## 5. Multi-Rig Scaling & Native Microkernel Benchmarks

### 5.1 Hy4.1-flash (220B MoE): Multi-Rig Scaling (Volta & Ampere)

| Configuration & Hardware | 8K Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless DFly2.1 Spec (`mean / max tok/s`) |
| :--- | ---: | ---: | ---: |
| CUDAXceed v1.0.0 (6x V100 SXM2 16GB sm_70, 2017 Volta) | **`1,656.2`** | **`85.47`** | `130.46` / **`180.91`** (E[τ]=3.51) |
| CUDAXceed v1.0.0 (1x A100 SXM4 80GB sm_80) | **`2,400.7`** | **`75.80`** | `101.05` / **`157.11`** |
| CUDAXceed v1.0.0 (2x A100 SXM4 80GB NV12 sm_80) | **`3,889.5`** | **`94.59`** | `137.55` / **`217.53`** |

### 5.2 Turing `sm_75` (Quadro RTX 6000): Native TuringQ `TQ4` (`IMMA.8832`) Microkernel Benchmarks

Verified parity: `cos >= 0.999978`, `max_spill_bytes = 0`.

| Matrix Shape (`M × N × K`) | `TQ4 W4A8` E2E (`T`) | `TQ4 W4A8` GEMM (`T`) | `TQ4 W4A4` E2E (`T`) | `TQ4 W4A4` GEMM (`T`) |
| :--- | ---: | ---: | ---: | ---: |
| `1024 × 4096 × 14336` | `114.5` | `132.5` | **`156.5`** | **`190.3`** |
| `1024 × 8192 × 8192` | `124.8` | `135.4` | **`166.0`** | **`183.6`** |
| `1 × 14336 × 4096` | `2.1` | `2.2` | **`2.1`** | **`2.2`** |

### 5.3 NemoChonk-Flash-422B-Pruned (`2× A100-SXM4-80GB NV12`, 100% HBM2e): `FITQ 1.0 C7` vs `VTQ-Mixed C4`

| Metric (`sparkDash` Lossless `T=0.0`) | `FITQ 1.0 C7` (`tok/s`) | `VTQ-Mixed C4` (`tok/s`) | Delta |
| :--- | ---: | ---: | ---: |
| 4K Pure Prefill | **`4,124.2`** | `3,354.1` | **`+23.0%`** |
| Lossless RAW T=0.0 (10-prompt mean) | **`81.27`** | `77.59` | **`+4.7%`** |
| Lossless Native MTP T=0.0 (10-prompt mean) | **`176.18`** | `118.33` | **`+48.9%`** |
| Lossless Native MTP T=0.0 (peak) | **`254.28`** | `151.70` | **`+67.6%`** |
| Serve C=16 MTP Structured (steady) | **`1,194.81`** | `950.86` | **`+25.7%`** |
| Serve C=16 MTP Structured (overlap decode) | **`1,282.02`** | `1,103.21` | **`+16.2%`** |

### 5.4 Hopper `sm_90a` (1× H100 80GB & 2× H200 141GB SXM5 NV18): Cycle 11b `DFlash2-B16`, Native `MXFP8` WGMMA & `2× H200` Full-VRAM Cycle 2

#### 5.4.1 `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` Lossless `DFlash2-B16` EN/KO (Cycle 11b & Cycle 10)

Measured Best-of-2 excluding warmup on 100% HBM3 `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` (`10,240` experts `13.25 GB`, `f16` KV, strict lossless `--no-relax`, `CUPTI dropped=0`, `SW/HW Thermal Slowdown = 0 us`):

| Prompt Suite & Domain | Cycle | Temp | Throughput (`tok/s`) | `E[τ]` | Min TTFT |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `sparkDash` EN — Structured (`structured_c1.json`) | **Cycle 11b** | `T=0.0` | **`826.55`** | `8.47` | `41 ms` |
| `sparkDash` EN — Code (`code_c1.json`) | **Cycle 11b** | `T=0.0` | **`760.91`** | `8.47` | `67 ms` |
| `sparkDash` EN — Grammar-Guided JSON (`json_guided_c1.json`) | **Cycle 11b** | `T=0.0` | **`529.51`** | `4.98` | `61 ms` |
| `sparkDash-KO` KO — Structured (`structured_c1.json`) | **Cycle 11b** | `T=0.0` | **`817.51`** | `8.47` | `55 ms` |
| `sparkDash` EN — Structured (`structured_c1.json`) | Cycle 10 | `T=0.7` | **`763.79`** | `8.47` | `43 ms` |
| `sparkDash` EN — Code (`code_c1.json`) | Cycle 10 | `T=0.7` | **`673.92`** | `7.94` | `69 ms` |
| `sparkDash` EN — Free JSON (`json_c1.json`) | Cycle 10 | `T=0.0` | **`394.99`** | `3.53` | `62 ms` |
| `sparkDash` EN — Prose (`prose_c1.json`) | Cycle 10 | `T=0.0` | **`347.51`** | `2.29` | `46 ms` |
| `sparkDash-KO` KO — Code (`code_c1.json`) | Cycle 10 | `T=0.0` | **`697.03`** | `7.94` | `91 ms` |
| `sparkDash-KO` KO — Free JSON (`json_c1.json`) | Cycle 10 | `T=0.0` | **`528.37`** | `5.52` | `91 ms` |

#### 5.4.2 Native Hopper `MXFP8` WGMMA (`sm_90a`, Test 17 `gpu-kcheck` & `dense kcheck`)

Verified on `1× NVIDIA H100 80GB HBM3 SXM5` and `2× NVIDIA H200 141GB HBM3e SXM5` (`STL=0`, `0 failure(s)` across `vx gpu-kcheck --synthetic` and `vx dense kcheck`):

| Hardware & Kernel Tile | Parity (`relL2` / `max_err`) | End-to-End Throughput (`4096×5120×5120`) |
| :--- | :--- | :--- |
| **`1× H100 80GB SXM5` — `MXFP8` Native `128×128` & `128×256` FP8 WGMMA** (`1-CTA` & `2×1 Cluster`, `256×512×512`) | `relL2 = 2.59e-02`, `max_err = 3.26e-01` (`0 failures`) | **`667.0 TFLOPS` (`0.32 ms`)** *(`gpu-kcheck`; `667.3 TFLOPS` in `dense kcheck`)* |
| **`2× H200 141GB SXM5` — `MXFP8` Native `128×128` & `128×256` FP8 WGMMA** (`GPU 0 / GPU 1`, `c2_kcheck`) | `relL2 = 2.59e-02`, `max_err = 3.26e-01` (`0 failures`) | **`695.9 TFLOPS` (GPU 0) / `700.8 TFLOPS` (GPU 1) (`0.31 ms`)** |

#### 5.4.3 `2× H200 141GB SXM5 NV18` Full-VRAM Cycle 2: `DeepSeek-V4.1-Flash` (`DSpark`) & `NemoChonk-Flash-422B` (`C=16` Auto-DP Bypass)

**`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3` (`100.0% HBM3e`, `15,360/15,360` experts, `lamport2=0ULP`, `P4B coop4`, Best-of-2 excl. warmup, `CUPTI dropped=0`)**:

| Prompt Suite & Domain (`DSpark` Lossless) | Temp | Cycle 1 (`tok/s`) | Cycle 2 (`tok/s`) | `E[τ]` (C2) | Min TTFT (C2) | Cycle 1 → Cycle 2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `sparkDash` EN — Structured (`structured_c1.json`) | `T=0.0` | `278.27` | **`320.41`** | `6.35` | `37 ms` | **`+15.1%`** |
| `sparkDash` EN — Code (`code_c1.json`) | `T=0.0` | `255.84` | **`228.55`** | `5.52` | `69 ms` | `-10.7%` *(`E[τ] 5.64→5.52`)* |
| `sparkDash` EN — Prose (`prose_c1.json`) | `T=0.0` | `147.66` | **`180.13`** | `3.10` | `42 ms` | **`+22.0%`** |
| `sparkDash` EN — Free JSON (`json_c1.json`) | `T=0.0` | `239.65` | **`260.56`** | `5.52` | `65 ms` | **`+8.7%`** |
| `sparkDash` EN — Grammar-Guided JSON (`json_guided_c1.json`) | `T=0.0` | — | **`276.59`** | `5.77` | `65 ms` | `100%` HBM3e |
| `sparkDash-KO` KO — Structured (`structured_c1.json`) | `T=0.0` | `280.73` | **`322.38`** | `6.35` | `56 ms` | **`+14.8%`** |
| `sparkDash-KO` KO — Code (`code_c1.json`) | `T=0.0` | `257.50` | **`305.03`** | `6.51` | `66 ms` | **`+18.5%`** |
| `sparkDash` EN — Structured (`structured_c1.json`) | `T=0.7` | `276.32` | **`295.26`** | `6.35` | `41 ms` | **`+6.9%`** |
| `sparkDash` EN — Code (`code_c1.json`) | `T=0.7` | `241.91` | **`276.85`** | `6.05` | `73 ms` | **`+14.4%`** |

**`NemoChonk-Flash-422B-Pruned-MXFP4` (`2× H200 NV18`, `C=16` RAW `T=0.0`, Flag-Free Auto-DP Bypass + `VX_M5_HOPPER_DENSE_F16=1`, `CUPTI dropped=0`)**:

| Workload (`sparkDash` `C=16` RAW) | C1 Auto-DP (2× Offload) | C1 Explicit `TP+EP-2` | **C2 Flag-Free `TP+EP-2` + Dense FP16** | C2 vs. C1 `TP+EP-2` | C2 vs. C1 Auto-DP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| EN Structured (`steady / overlap-dec`, `min TTFT`) | `159.86 / 168.75` (`1,530 ms`) | `431.88 / 486.81` (`629 ms`) | **`578.54 / 642.69`** (**`411 ms`**) | **`+34.0% / +32.0%`** (`-34.7%` TTFT) | **`3.62× / 3.81×`** |
| EN Code (`steady / overlap-dec`, `min TTFT`) | `96.35 / 103.80` (`2,232 ms`) | `376.67 / 427.73` (`767 ms`) | **`479.58 / 538.09`** (**`546 ms`**) | **`+27.3% / +25.8%`** (`-28.8%` TTFT) | **`4.98× / 5.18×`** |

### 5.5 Volta `sm_70` (Tesla V100): `FITQ 2.0` (`Muse-Glimmer-1.5-30B`) Physical Roofline Progression

Verified `0 B` spills/stack across `296` Dense + `119` MoE FITQ 2.0 kernels on `sm_70` and `sm_86`:

| Workload & Topology | Baseline (`tok/s`) | Final `v1.1.0` (`tok/s`) | Speedup & Roofline Evidence |
| :--- | ---: | ---: | :--- |
| 1× V100 `M=1` Decode (Lossless RAW) | `20.81` | **`51.80`** | **`2.49×`** (`72.5%` of `71.4 tok/s` HBM2 roofline, GEMV `89.6%` HBM2) |
| 2× V100 NVLink TP2 `M=1` Decode (Lossless RAW) | `31.11` | **`74.39`** | **`2.39×`** (exact greedy `T=0.0` parity) |
| 1× V100 4K Pure Prefill (`HMMA.884` DirectRegTC) | `152.4` | **`626.2`** | **`4.11×`** |
| 2× V100 NVLink TP2 4K Pure Prefill | `296.6` | **`1,133.3`** | **`3.82×`** |
| 1× V100 Serve `C=2` (agg / pure decode) | `7.34 / 8.40` | **`55.90 / 75.60`** | **agg `7.62×` / pure `9.00×`** (`C=4`: `66.48` `5.13×`; `C=8`: `78.65` `3.75×`) |
| 1× V100 + 64-core EPYC 7452 CPU AVX2 Offload (`65.1%` FFN) | `0.42` | **`9.60`** | **E2E `22.9×`** (CPU kernel `1,580.3 → 47.3 ms/tok`, `33.4×`, PCIe H2D roofline saturated) |

### 5.6 XQ v2.2 (`VXQ v2.1` / `ATXQ v2` / `TXQ v1` + `XQ-Forge v2.2`): `Qwen3-8B` Quality & Real-Silicon Speed

All `Qwen3-8B` (36 layers / 252 linear projections, `Q8_0` LM head) checkpoints were quantized with `XQ-Forge v2.2` (Block-ActOrder Schur-Complement LDLQ + Asymmetric GPTAQ `asym_alpha=0.25` + `+0 B` Dimensionless Multiplicative-Gain E2E Forward-KL Healing on strictly disjoint `wiki.train.raw`, `64 × 2048 = 131,072` tokens) and evaluated on `wiki.test.raw` (`299,078` total BPE tokens → `146` non-overlapping `2048`-token chunks = `299,008` input tokens with trailing `70` tokens dropped; `146 × 2047 = 298,862` scored next-token targets for both PPL and full-vocab Top-64+tail Forward-KL). All 270 `M=1` instantiations of the `TXQ v1` Roofline decode kernel (`k_txq_dp4a_gemv<KS, 1, NWARPS, ..., SK>` in `src/dense/kern/gpu_xq_v22.cuh`, `KS=3..8`, `(NWARPS, SK) ∈ {(1,1),(2,1),(4,1),(8,1),(8,3)}`) across all 9 GPU architectures (`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`) compile with `0 B` register spills (`39–66 regs`, `<= 8,704 B` SMEM).

#### 5.6.1 `Qwen3-8B` WikiText-2 Test Quality (`seq = 2048`, `146` Chunks = `299,008` Input / `298,862` Scored Tokens)

| Configuration | Eff. `bpw` | GGUF Size | Scale Mode | Pre-Heal PPL | Pre-Heal Test KL | Post `+0 B` Heal PPL | Post-Heal Test KL |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `Q8_0` Teacher Reference | `8.500` | `8.11 GiB` | `Blk32` | `9.7397` | `0.0000` | — | — |
| **`VXQ_T4.0-Fast`** (`Q2` 1-IMAD) | `4.125` | `4.574 GiB` | `Blk128F16` | **`9.8598`** | **`0.0162`** | **`9.6218`**\* | **`0.0170`** |
| **`VXQ_T3.5`** | `3.625` | `4.169 GiB` | `Blk128F16` | **`9.9761`** | **`0.0325`** | **`9.6068`**\* | **`0.0307`** |
| **`VXQ_T3.0`** | `3.125` | `3.765 GiB` | `Blk128F16` | **`10.1784`** | **`0.0625`** | **`9.7137`**\* | **`0.0546`** |
| **`TXQ_T3.0` (`1D-0OutHad`)** | **`3.008`** | **`3.669 GiB`** | `RowF32` | **`10.1843`** | **`0.0703`** | **`9.8376`** (`+1.00%`) | **`0.0602`** (`-14.4%`) |
| **`TXQ_T2.5` (`1D-0OutHad`)** | **`2.508`** | **`3.265 GiB`** | `RowF32` | **`10.7298`** | **`0.1344`** | **`10.0698`** (`+3.39%`) | **`0.1050`** (`-21.9%`) |
| **`VXQ_T2.0`** | **`2.125`** | **`2.957 GiB`** | `Blk128F16` | **`11.7020`** | **`0.2716`** | **`10.4818`** (`+7.62%`) | **`0.1904`** (`-29.9%`) |
| **`TXQ_T2.0` (`1D-0OutHad`)** | **`2.008`** | **`2.861 GiB`** | `RowF32` | **`11.9490`** | **`0.2886`** | **`10.6359`** (`+9.20%`) | **`0.1956`** (`-32.2%`) |
| `TXQ-2D` (2D Double-Had A/B) | `2.008` | — | `RowF32` | `11.8066` | `0.2646` | `10.6517` (`+9.36%`) | `0.1939` |
| `TXQ_T2.0` RTN (Ablation) | `2.008` | — | `RowF32` | `45.9511` | `1.7604` | `45.9511` | `1.7604` |

> *\*`VXQ` (`Blk128F16`, `54.26M` FP16 block scales) lowers Teacher Forward-KL while gaining mild in-domain calibration on `wiki.test.raw`, so Pre-Heal PPL, Post-Heal PPL, and Teacher Forward-KL are all reported side by side.*

#### 5.6.2 Real-Silicon Runtime Speed (`Qwen3-8B`, 100% Full-VRAM, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `--no-drafter`, Best-of-3)

**Volta `sm_70` (`Tesla V100-SXM2-16GB`, 80 SMs, `815 GB/s` HBM2, `Q8_0` LM head)**:

| Configuration | Size | `1×` Decode (EN / KO) | `2× NVLink TP=2` | `4K / 16K / 32K` Pure Prefill (`tok/s`) | `C=16` Pure Decode (`agg`, `TTFT`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` Reference | `8.11 GiB` | `80.26` | `119.63` | `3,473.1 / 2,428.4 / 1,780.6` | `249.82` (`167.50`, `255.8 ms`) |
| **`VXQ_T4.0-Fast`** | `4.57 GiB` | **`127.20`** / `126.65` | **`166.22`** | `3,591.0 / 2,485.9 / 1,804.7` | **`881.45`** (`774.65`, `21.1 ms`, `4.62×`) |
| **`VXQ_T3.5`** | `4.17 GiB` | **`117.09`** / `116.88` | **`153.44`** | `3,571.8 / 2,487.7 / 1,810.2` | **`853.74`** (`753.69`, `21.1 ms`, `4.50×`) |
| **`VXQ_T3.0`** | `3.77 GiB` | **`120.42`** / `120.33` | **`175.86`** | `3,571.4 / 2,486.1 / 1,809.4` | **`851.18`** (`751.71`, `21.1 ms`, `4.49×`) |
| **`VXQ_T2.0`** | `2.96 GiB` | **`150.50`** / `150.64` (`1.88×`) | **`207.66`** (`1.74×`) | `3,593.4 / 2,487.9 / 1,803.9` | **`932.66`** (`814.31`, `21.0 ms`, **`4.86×`**) |
| **`TXQ_T3.0`** (`PRMT` `W=8/SK=3`) | `3.67 GiB` | **`132.14`** (`+19.3%`) | **`169.20`** | **`3,619.0 / 2,504.0 / 1,807.7`** | `576.77` (`462.79`, `56.4 ms`, `2.76×`) |
| **`TXQ_T2.5`** (`PRMT` `W=8/SK=3`) | `3.27 GiB` | **`135.78`** / `135.30` | **`170.94`** | — | — |
| **`TXQ_T2.0`** (`PRMT` `W=8/SK=3`) | `2.86 GiB` | **`141.96`** / `141.76` (`1.77×`) | **`191.36`** (`1.60×`) | `3,610.2 / 2,495.2 / 1,812.1` | `535.92` (`429.64`, `54.9 ms`, `2.56×`) |

**Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, 28 SMs, `335 GB/s` GDDR6, Windows 11 WDDM, MSVC 19.44 `/W4 /WX` + CUDA 12.9, `Q8_0` LM head)**:

| Configuration | Size | `1×` Decode (EN / KO) | `4K / 16K / 32K` Pure Prefill (`tok/s`) | `C=16` Pure Decode (`agg`, `kv=int8 ctx=1024`) |
| :--- | ---: | ---: | ---: | ---: |
| **`TXQ_T3.0`** (`PRMT` `W=8/SK=3`) | `3.67 GiB` | **`69.16`** / **`69.38`** (`+10.8%`) | **`2,067.6 / 1,472.9 / 1,051.5`** | **`564.30`** (`496.09`, `TTFT 32.9 ms`) |
| **`TXQ_T2.0`** (`PRMT` `W=8/SK=3`) | `2.86 GiB` | **`75.03`** / **`75.24`** (`+16.4%`) | **`2,126.0 / 1,592.1 / 1,065.5`** | **`546.38`** (`481.12`, `TTFT 32.0 ms`) |

### 5.7 XQ v3.0 (`XQ-Forge v3.0` + Volta Roofline Runtime & 72-Block Engine-Fused Mixed-`VXQ`)

All `XQ v3.0` checkpoints are **100% wire-compatible with XQ v2.2** (`VXQ v2.1` `80..92`, `ATXQ v2` `96..108`, `TXQ v1` `112..117`). Runtime upgrades include `k_vxq2_dp4a_m1_splitk_sm70` (`u8x4` `dp4a.u32.s32` + `sum_a` split-K, `0 B` spills), `k_txq_hmma_sm70` (`0x6000` direct `HMMA.884` `M=2..32`, `0 B` spills, `+45–59%` batched `TXQ`), wide `k_rmsnorm_and_rot128_wide` (`8→32` warps/CTA, `1024` threads/row) + dead `M=1` FP32/FP16 rotation skip, `FlashAttn_Glob` split-K tree reduction (`2.38×` at `C=16`), and 40-GPU Silicon Atlas `sm_90a`/`sm_100a`/`sm_103a` fixes.

#### 5.7.1 `Qwen3-8B` 0%-Overlap 4-Split OOD Quality (`wt_test` + `ood_code` + `ood_en` + `ood_ko`, Teacher `Q8_0` PPL `9.740 / 3.115 / 8.124 / 6.235`, `Q8_0` LMH Body Comparison)

Calibrated and healed (`200` steps Proximal Forward-KL, `prox_lambda=5e-3`) strictly on disjoint balanced multi-domain chunks (0% overlap with all 4 test splits; `KL` and `EAR` evaluated via `Top-64 + aggregated-tail` sparse teacher probabilities, where `EAR` is the Top-64 + aggregated-tail upper bound):

| Configuration (`Qwen3-8B`) | Eff. `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL (vs. v2.2)** | **OOD-AVG EAR** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wave 4 v2.2 `VXQ_T2.0` (baseline) | `2.125` | `10.481 / 0.1904` | — | — | — | `0.4716` | `0.7788` |
| Wave 4 v2.2 `TXQ_T2.0` (baseline) | `2.008` | `10.635 / 0.1955` | — | — | — | `0.4690` | `0.7827` |
| Wave 4 v2.2 `TXQ_T2.5` (baseline) | `2.508` | `10.071 / 0.1050` | — | — | — | `0.2469` | `0.8514` |
| Wave 4 v2.2 `TXQ_T3.0` (baseline) | `3.008` | `9.835 / 0.0602` | — | — | — | `0.1382` | `0.8931` |
| **`B8` `VXQ_T2.0` v3** (uniform) | `2.125` | `11.399 / 0.2775` | `3.717 / 0.2774 / 0.8619` | `8.899 / 0.2071 / 0.8625` | `6.342 / 0.0905 / 0.9095` | **`0.1917`** (`-59.4%`) | **`0.8780`** |
| **`B1` `TXQ_2.0` v3** (uniform) | `2.008` | `11.223 / 0.2616` | `3.681 / 0.2633 / 0.8673` | `8.899 / 0.2002 / 0.8636` | `6.309 / 0.0883 / 0.9113` | **`0.1839`** (`-60.8%`) | **`0.8807`** |
| **`B7` `TXQ_2.0` v3 Mixed** (`min_ks=3`) | `2.008` | `11.230 / 0.2570` | `3.669 / 0.2582 / 0.8701` | `8.898 / 0.1966 / 0.8669` | `6.352 / 0.0851 / 0.9131` | **`0.1800`** (`-61.6%`) | **`0.8834`** |
| **`B10` 72-Block Fused Mixed-`VXQ` v3** | **`2.250`** | `11.255 / 0.2527` | `3.654 / 0.2567 / 0.8688` | `8.864 / 0.1866 / 0.8714` | **`6.359 / 0.0778 / 0.9166`** | **`0.1737`** (`-63.2%`) | **`0.8856`** |
| **`B9` `TXQ_2.125` v3 Mixed** (`min_ks=4`) | **`2.125`** | **`10.994 / 0.2259`** | **`3.618 / 0.2367 / 0.8769`** | **`8.730 / 0.1741 / 0.8748`** | **`6.315 / 0.0734 / 0.9194`** | **`0.1614`** (`-65.8%`) | **`0.8904`** |

#### 5.7.2 Live Single-V100 Runtime Speed (`Tesla V100-SXM2-16GB`, 100% Full-VRAM, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3)

Reproducible via the Universal Dense CLI (note: Dense `qwen3` models use `vx dense run --prefill-only <L>` with synthetic prompt tokens and excluded warmup rather than MoE `vx-prefill`):
- `M=1` Decode: `vx dense run <model.gguf> --devices 0 --no-drafter --no-vision --ctx 4096 --max-tokens 128 --temp 0.0 --reps 3 --prompt-file benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json`
- `C=16` Serve: `vx dense bench-serve --model <model.gguf> --devices 0 --ctx 4096 --max-tokens 128 --concurrency 16 --prompt-file benchmarks/prompts/qwen4_35b/sparkdash/code_c16.json`
- `4K / 16K / 32K` Pure Prefill (synthetic prompt tokens, warmup excluded, Best-of-3): `vx dense run <model.gguf> --devices 0 --no-drafter --no-vision --ctx $((L+64)) --prefill-only $L --reps 3` (`L ∈ {4096, 16384, 32768}`)

| Configuration (`Qwen3-8B` + `VXQ_T4F` LMHead unless noted) | GGUF Size | `M=1` Decode (`tok/s`) | `C=16` Serve (`agg / pure_dec`, `TTFT`) | `4K / 16K / 32K` Pure Prefill (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: |
| **`B8` `VXQ_T2.0` v3 + `VXQ_T4F` LMH** (uniform fused) | `2.640 GiB` | **`202.18`** | **`1,012.76 / 1,161.38`** (`20.7 ms`) | `3,594.2 / 2,509.2 / 1,823.4` |
| **`B10` 72-Block Fused Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.740 GiB`** | **`196.48`** | **`964.12 / 1,130.07`** (`20.0 ms`) | **`3,737.7 / 2,634.9 / 1,892.1`** |
| **`B10` 72-Block Fused Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.057 GiB` | **`182.96`** | **`842.44 / 964.48`** (`20.3 ms`) | — |
| **`B9` Mixed-`TXQ` `2.125` (5 tiers) + `VXQ_T4F` LMH** | `2.639 GiB` | **`145.49`** | **`799.63 / 850.68`** | `3,607.5 / 2,563.2` (`4K / 16K`) |
| **`B7` Mixed-`TXQ` `2.0` (6 tiers) + `VXQ_T4F` LMH** | `2.544 GiB` | **`141.54`** | **`791.11 / 841.90`** | `3,510.5` (`4K`) |

### 5.8 XQ v4.0 (`XQ-Forge v4.0` + Zero-Barrier 4-Warp `dp4a`, 1-Launch `FlashAttn+Rot128`, & 144-Block Decoupled Mixed-`VXQ`)

All `XQ v4.0` checkpoints are **100% wire-compatible with XQ v2.2 / v3.0** (`VXQ v2.1` `80..92`, `ATXQ v2` `96..108`, `TXQ v1` `112..117`). Runtime upgrades include zero-barrier 4-warp `k_vxq2_dp4a_m1_4warp_sm70` (`REG:40, LOCAL:0`, `N > 8192`) and `k_atxq_dp4a_m1_4warp` (`dp4a.u32.s32` + `-kCtrF*sum_a`, unlocked for all `cc_maj >= 7`), 1-launch 32-warp fused `k_flash_tree_attention_d128_rot128_m1<KV_INT8, 32>` (`REG:43/45, LOCAL:0`), and 144-block decoupled `wo`/`ffn_down` mixed-precision fusion on VRAM-resident layers (`0` extra launches). Verified `24/24` `axd_kcheck` PASS (`0` failures) on both Tesla V100 (`sm_70`) and GeForce RTX 3060 (`sm_86`, MSVC 19.44 `/W4 /WX` + CUDA 12.9).

#### 5.8.1 `Qwen3-8B` 0%-Overlap 4-Split OOD Quality (`XQ-Forge v4.0`, `240` Steps Proximal Forward-KL, `Q8_0` LMH Body Comparison)

| Configuration (`Qwen3-8B`) | Eff. `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL (vs. v2.2 / v3)** | **OOD-AVG EAR** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V4_A2` `VXQ_T2.0` v4.0** (uniform, `+0 B`) | `2.125` | **`11.359 / 0.2662`** | **`3.727 / 0.2696 / 0.8653`** | **`8.966 / 0.2011 / 0.8652`** | **`6.347 / 0.0859 / 0.9121`** | **`0.1855`** (`-60.7%` / `-3.2%`) | **`0.8809`** |
| **`V4_B2` 144-Block Fused Mixed-`VXQ` v4.0** (`min=T2.0`) | **`2.250`** | **`11.219 / 0.2456`** | **`3.663 / 0.2519 / 0.8701`** | **`8.865 / 0.1848 / 0.8724`** | **`6.311 / 0.0770 / 0.9178`** | **`0.1712`** (`-63.7%` / `-1.4%`) | **`0.8868`** |
| **`V4_C2` Mixed-`TXQ` `2.125` v4.0** (`min_ks=4`, `+0 B`) | **`2.125`** | **`11.043 / 0.2251`** | **`3.606 / 0.2338 / 0.8777`** | **`8.817 / 0.1727 / 0.8775`** | **`6.286 / 0.0699 / 0.9211`** | **`0.1588`** (`-66.1%` / `-1.6%`) | **`0.8921`** |

#### 5.8.2 Live Real-Silicon Runtime Speed (`Tesla V100-SXM2-16GB` & `RTX 3060 12GB`, 100% Full-VRAM, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3)

**Volta `sm_70` (`Tesla V100-SXM2-16GB`, `Qwen3-8B`, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, `--prefill-only`)**:

| Configuration (`Qwen3-8B`) | GGUF Size | `M=1` Decode EN / KO (`tok/s`) | `C=16` Serve (`agg / pure_dec`, `TTFT`) | `4K / 16K / 32K` Pure Prefill (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: |
| **`V4_A2` `VXQ_T2.0` v4.0 + `VXQ_T4F` LMH** | `2.640 GiB` | **`232.83 / 231.24`** (`+15.2%` vs. v3) | **`1,002.01 / 1,180.77`** (`20.2 ms`) | **`3,760.5 / 2,642.2 / 1,896.7`** |
| **`V4_A2` `VXQ_T2.0` v4.0 + `Q8_0` LMH** | `2.957 GiB` | **`214.45 / 212.36`** | **`857.81 / 983.56`** (`20.1 ms`) | — |
| **`V4_B2` 144-Block Fused Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.741 GiB`** | **`222.61 / 221.23`** (`+13.3%` vs. v3) | **`977.51 / 1,149.39`** (`20.4 ms`) | **`3,711.7 / 2,583.9 / 1,881.6`** |
| **`V4_B2` 144-Block Fused Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.058 GiB` | **`204.41 / 203.22`** (`+11.7%` vs. v3) | **`843.67 / 967.31`** (`20.4 ms`) | — |
| **`V4_C2` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH** | `2.639 GiB` | **`155.10 / 154.71`** (`+6.6%` vs. v3) | **`796.47 / 900.58`** (`19.7 ms`) | **`3,628.0 / 2,581.7 / 1,862.1`** |
| **`V4_C2` Mixed-`TXQ` `2.125` + `Q8_0` LMH** | `2.956 GiB` | **`147.77 / 146.89`** | **`703.41 / 783.17`** (`19.8 ms`) | — |

**Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, Windows 11 WDDM, MSVC 19.44 `/W4 /WX` + CUDA 12.9, `gemma4-12b`)**:
- `VXQ_T2`: `65.92 → 69.46 tok/s` (`+5.4%`) · `ATXQ_T2`: `67.47 → 67.97 tok/s` (`+0.7%`).

### 5.9 XQ v4.0 Consumer Ampere (`sm_86`), Native `XQ-KV v2`, & 176B MoE `VXQ_T2.0` Production Verification

All changes are verified with `0` warnings / `0` errors on both Linux 7-arch CUDA (`-Werror`, `sm_70;75;80;86;89;90a;120a`) and Windows 11 MSVC 19.44 (`/W4 /WX` + CUDA 12.9 `sm_86`): `AXD_KCHECK_ONLY_XQ=1 vx dense kcheck` passes **`35/35` (`0` failures)** on `Tesla V100-SXM2-16GB` (`sm_70`), and the full `vx.exe dense kcheck --device 0` suite passes with **`0` failures** on `GeForce RTX 3060 12GB` (`sm_86`, including `VXQ_T2 M=64` IMMA parity `pf_KL=1.25e-05`, `XQ-KV v2` `scalar_cos=1.000000` / `wmma_cos=1.000000`, `code_byte_diffs=0`, and `2L E2E Tree+Commit+BatchedPrefill+C=2` `c2_iso_KL=0.00e+00`).

#### 5.9.1 Consumer Ampere `sm_86` 4-Way `XQ v4.0` Runtime & Direct `INT8 IMMA` Prefill (`GeForce RTX 3060 12GB`)

Hardware & conditions: `NVIDIA GeForce RTX 3060 12GB` (`sm_86`, 28 SMs, `339.2 GB/s` GDDR6 read, Windows 11 WDDM, `5.25 GiB` usable VRAM guard), `Qwen3-8B XQ v4.0`, `INT8 KV` (`ctx=4096` / `max-tokens=128` for `M=1`; `ctx=1024` / `max-tokens=64` for `C=16`), `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3. Unlocking direct `sm_75+` `VXQ` `INT8 IMMA` prefill (`0 B` weight SMEM, `0` spills) raises `V4_A2 VXQ_T2.0` `4K` pure prefill **`9.92×`** (`208.5 → 2,067.3 tok/s`).

| Configuration (`Qwen3-8B XQ v4.0`, `RTX 3060 12GB`) | GGUF Size | `M=1` Decode EN / KO (`tok/s`) | `C=16 ctx=1024` (`agg / pure_dec`, `TTFT`) | `4K / 16K` Pure Prefill (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: |
| **`V4_A2` `VXQ_T2.0` + `VXQ_T4F` LMH** | `2.640 GiB` | **`113.64`** (`114.19` FP16 KV) / `104.86` | `501.78 / 669.02` (`33.4 ms`) | **`2,067.3 / 1,557.0`** (`9.92×` vs. `208.5`) |
| **`ATXQ_T2.0` + `ATXQ_T4F` LMH** | `2.640 GiB` | `105.97` / `104.74` | **`689.89 / 972.69`** (`27.6 ms`, `+45.4%`) | **`2,345.1 / 1,716.5`** (`+13.4% / +10.2%`) |
| **`V4_B2` 144-Block Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | `2.741 GiB` | `108.34` / **`107.01`** | `522.09 / 698.60` (`32.4 ms`) | **`2,039.1 / 1,558.1`** (`32K`: `1,175.7`*) |
| **`V4_C2` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH** | `2.639 GiB` | `78.99` / `76.25` | `547.60 / 734.19` (`31.0 ms`) | **`2,124.8 / 1,577.6`** |

*\*`V4_B2` `32K` pure prefill (`ctx=32832`, `INT8 KV`, `4.67 / 5.28 GiB` VRAM) measured Best-of-2 (`4K / 16K / 32K = 2,074.5 / 1,557.9 / 1,175.7 tok/s`).*

#### 5.9.2 Native `XQ-KV v2` (`--kv-mode xq2 | xq3 | xq4`) Real-Silicon Speed & VRAM Compression (`Qwen3-8B V4_B2`)

`XQ-KV v2` applies online mean-centered orthonormal `R_128` (`H_128 * D_s`) rotation, spherical Beta Lloyd-Max (`2/3/4`-bit), and 1-bit unbiased QJL (`86 / 118 / 150 B` per `128`-dim K+V head vs. `512 B` FP16 = `-83.2% / -77.0% / -70.7%`), accelerated by 1-cycle `SHFL.IDX` warp-register centroid LUTs, Warp-0 hoisted `q_rot/sq`, coalesced KV loads, true batched prefill (`k_xq_kv2_compute_head_means_batch`), universal Anti-Stagger Burst Coalescing, and `sm_70..sm_120a` Tensor-Core `WMMA` FlashPrefill (`k_flash_prefill_xq_kv2_wmma` via exact QJL symmetric-orthogonal adjoint `sq^T s_k = q_rot^T (D (H s_k))`, `29.25 KiB` SMEM, `wmma_cos = 1.000000`).

**Volta `sm_70` (`Tesla V100-SXM2-16GB`, 100% Idle GPU, `Qwen3-8B V4_B2`, `sparkDash code_c1` `max-tokens=128` & `code_c16` `max-tokens=64`, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3; `FP16/INT8` prefill Best-of-2, `XQ-KV` WMMA prefill Best-of-3)**:

| KV Mode (`Bytes / 128-d K+V`) | `M=1` KV (`ctx=4096`) | `M=1` Decode (`tok/s`) | `C=16 ctx=4096` KV (`65,536` tok) | `C=16 ctx=4096` (`agg / pure_dec`, `TTFT`) | `4K / 16K / 32K` Prefill (`tok/s`, `ctx=32832` KV) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FP16` (`512 B`, `0%`) | `581.6 MiB` | `228.14` | `9,306.0 MiB` | `856.42 / 1,143.84` (`19.6 ms`) | `3,686.8 / 2,583.7 / 1,876.7` (`4,622.6 MiB`) |
| `INT8` (`256 B`, `-48.4%`) | `299.9 MiB` | `217.73` | `4,798.4 MiB` | `865.91 / 1,159.14` (`19.6 ms`) | `3,655.9 / 2,554.6 / 1,854.8` (`2,383.5 MiB`) |
| `FP4` (`136 B`, `-71.9%`) | `163.6 MiB` | `164.34` | `2,617.3 MiB` | `378.72 / 1,063.56` (`109.7 ms`) | — |
| **`XQ-KV4`** (`150 B`, **`-70.7%`**) | `170.4 MiB` | **`185.86`** (`+60.5%`†) | `2,726.4 MiB` (`-6.34 GiB`) | **`790.30 / 1,068.99`** (`21.8 ms`) | **`2,694.2 / 1,400.1 / 842.3`** (`1,354.3 MiB`) |
| **`XQ-KV3`** (`118 B`, **`-77.0%`**) | `134.0 MiB` | **`185.13`** (`+30.6%`†) | `2,144.7 MiB` (`-6.91 GiB`) | **`784.69 / 1,054.36`** (`21.6 ms`) | **`2,609.9 / 1,324.5 / 764.9`** (`1,065.4 MiB`) |
| **`XQ-KV2`** (`86 B`, **`-83.2%`**) | **`97.7 MiB`** | **`188.86`** (`+13.6%`†) | **`1,563.1 MiB`** (`-7.47 GiB`) | **`800.70 / 1,085.84`** (`21.7 ms`, `95.0%` FP16) | **`2,699.7 / 1,348.6 / 785.2`** (`776.5 MiB`) |

*†`M=1` gains on identical `V4_B2` checkpoint vs. pre-`SHFL.IDX` baseline (`115.77 / 141.76 / 166.29 tok/s`). `C=16` gains vs. pre-batched-prefill/anti-stagger baseline (`362.47 / 357.43 / 365.48` agg; `394.78 / 388.80 / 398.05` pure dec; `111.0 / 111.7 / 110.5 ms` TTFT): **`2.18–2.20×` aggregate**, **`2.71–2.73×` pure decode**, **`5.1×` lower TTFT**.*

**Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, Desktop `5.27 GiB` Usable VRAM Guard, `Qwen3-8B V4_B2`, `sparkDash code_c1 / code_c16` `max-tokens=64`, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3; `4K/16K/32K` prefill Best-of-2)**:

| KV Mode | `M=1` Decode (`ctx=4096`) | `C=16 ctx=4096` (`5.27 GiB` VRAM Budget) | `C=16 ctx=1024` (`agg / pure_dec`, `TTFT`) | `4K / 16K / 32K` Prefill (`ctx=32832`, Total VRAM) |
| :--- | ---: | ---: | ---: | ---: |
| `FP16` | `111.51` | **OOM** (`required >= 9.57 GiB`) | — | **OOM** (`4,622.6 MiB` KV, `10/36` attn layers) |
| `INT8` | `109.98` | **OOM** (`4,798.4 MiB` KV, `9/36` attn layers) | `522.09 / 698.60` (`32.4 ms`, `3.67 GiB`) | `2,074.5 / 1,557.9 / 1,175.7` (`4.67 GiB`) |
| `FP4` | `102.55` | `418.36 / 633.16` (`53.4 ms`, `5.02 GiB`) | `415.16 / 621.96` (`52.8 ms`, `3.12 GiB`) | — |
| **`XQ-KV4`** | **`100.69`** | **`458.64 / 626.77`** (`37.7 ms`, `5.13 GiB`) | `451.84 / 627.61` (`39.9 ms`, `3.15 GiB`) | `1,348.3 / 588.3 / 335.7` (`3.66 GiB`) |
| **`XQ-KV3`** | **`104.27`** | **`447.48 / 618.62`** (`39.8 ms`, `4.56 GiB`) | `446.53 / 614.11` (`39.5 ms`, `3.00 GiB`) | `1,331.6 / 583.9 / 334.6` (`3.38 GiB`) |
| **`XQ-KV2`** | **`104.57`** (`95.1%` INT8) | **`458.17 / 633.51`** (`38.9 ms`, **`3.99 GiB`**, `1.28 GiB` free) | **`459.37 / 636.89`** (`39.2 ms`, `2.86 GiB`) | `1,327.7 / 582.9 / 333.7` (`3.10 GiB`) |

#### 5.9.3 Large-Scale 176B MoE `VXQ_T2.0` Pilot & AVX2 INT8 CPU Offload (`Qwen3.8-Flash-Next`, 48L × 512 Experts)

Quantizing all `24,576` routed experts (`48 × 512`) of `Qwen3.8-Flash-Next` (176B MoE) to `VXQ_T2.0` (`2.125 bpw`, zero healing) compresses expert weights **`4.0×`** (`128.35 GB` `Q8_0` → **`32.09 GB`** `VXQ_T2.0`), fitting **100% of all routed experts in `3× Tesla V100-SXM2-16GB` (`48 GB` VRAM, `0` misses)** while unlocking AVX2 INT8 `VXQ`/`ATXQ` CPU offload (`VX_FITQ_CPU_I8=1`) for single-GPU RAM-offload deployments (`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, `--gen 64`, `T=0.0`):

| Configuration (`Qwen3.8-Flash-Next` 176B MoE, `sparkDash` / `sparkDash-KO`) | Expert Residency / Hit Rate | Cold 64-tok (`tok/s`) | Warm Bench (`tok/s`) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `Q8_0` Teacher Reference (`3× V100 16GB --gpu-mode pp`, `128.35 GB` experts) | `7,654` VRAM + `16,922` RAM (`0.8610`) | `8.01` (EN) | `32.62` | `load 2,051.6 s`; `4.0×` larger expert footprint |
| `VXQ_T2.0` `1× V100 16GB` + EPYC RAM (`FP32` CPU act, `int8 0/467`) | `8,220` VRAM + `16,356` RAM (`0.9496`) | `39.33` (EN) | `50.01` | Pre-`VX_FITQ_CPU_I8` baseline (`32.09 GB` experts) |
| **`VXQ_T2.0` `1× V100 16GB` + EPYC RAM (`VX_FITQ_CPU_I8=1`, `int8 5/5`)** | `8,220` VRAM + `16,356` RAM (`0.9503`) | **`44.98`** (EN, **`+14.4%`**, `5.62×` vs. `Q8_0`) | **`51.01`** | 64 tokens **100% bit-identical** to `3× V100` Full-VRAM |
| **`VXQ_T2.0` `3× V100 16GB` Hybrid (`PP[0,17) -> TP-EP-2[17,48)`)** | **`24,576 / 24,576` VRAM (`1.0000`, `0` misses)** | **`73.66`** (EN, **`9.20×`** vs. `Q8_0`) / `60.39` (KO) | **`74.79`** / `54.53` | `M=1` fastest 3-card layout |
| **`VXQ_T2.0` `3× V100 16GB` Pure PP (`--gpu-mode pp`, `M=1`)** | **`24,576 / 24,576` VRAM (`1.0000`, `0` misses)** | **`62.55`** (EN, **`7.81×`** vs. `Q8_0`) / **`62.64`** (KO) | **`63.18`** / **`62.53`** | `load 65.8 s` (`31.2×` faster); `3.60–4.29 GB` free/GPU; **51/51** consecutive Python body tokens identical to `Q8_0` Teacher |
| **`VXQ_T2.0` `3× V100 16GB` Pure PP (`--gpu-mode pp`, `C=16` EN `code_c16`)** | **`24,576 / 24,576` VRAM (`1.0000`, `0` misses)** | **`181.82`** (`921` tok / `5.066 s`) | — | **`14.7×`** vs. spilled hybrid `12.34 tok/s`; `2.90–3.83 GB` free VRAM / GPU |

### 5.10 `XQ-KV v2` Roofline Upgrade, `Qwen3-14B` Multi-Model Generalization, & Real Downstream / `4K–32K` NIAH Verification

Verification across the final committed tree passes with `0` warnings / `0` errors: Linux Host-only (`-DVX_CUDA=OFF -DVX_WERROR=ON`) **`38/38` CTest (`61.24 s`)**; Linux 7-arch Dense (`sm_70;75;80;86;89;90a;120a`, `-DVX_WERROR=ON`) **`0 B` spills** on all new `XQ-KV v2` kernels (`gqa4_split` `80` regs / `16 B` stack, `split_combine`, `decompress_to_f16`, `head_dim ∈ {256, 512}`); Linux Volta (`sm_70`) **`6/6` CTest** + `V100 GPUs 2,3` `AXD_KCHECK_ONLY_XQ=1 vx dense kcheck` **`0` failures** (incl. `head_dim=256/512` `cos=1.000000`, `TP=2` vs. 1-GPU `ar_KL=0.00e+00`, `tree_commit_KL=0.00e+00`); Windows MSVC 19.44 (`/W4 /WX`, CUDA 12.9 `sm_86`) **`0` warnings** + `RTX 3060 12GB` `AXD_KCHECK_ONLY_XQ=1 vx.exe dense kcheck --device 0` **`34/34` PASS (`0` failures)**.

#### 5.10.1 `XQ-KV v2` `O(N)` Zero-VRAM Decompress Prefill, `GQA4-Shared + Split-KV` Decode, & `TP=2` NVLink (`Qwen3-8B`, `V100`)

Replacing inline KV-compressed prefill with tiled `O(N)` zero-VRAM decompress (`k_xq_kv2_decompress_to_f16<BITS>` → FP16 Tensor-Core FlashPrefill) and replacing the single-head decode loop with `0 B`-inner-stack `GQA4-Shared + Split-KV` (`k_flash_attention_xq_kv2_gqa4_split<BITS>`, `80` regs = `3 CTAs/SM`) plus native `TP=2/4` NVLink (`tp2_engine.cu`) closes both the prefill and long-context decode gaps (`Tesla V100-SXM2-16GB`, Pure-AR `T=0.0`, `--no-drafter`, Best-of-3):

| Hardware & Model | KV Mode (`ctx=36000` / `28672`) | `4K / 16K / 32K` Pure Prefill (`tok/s`) | `13.7K` `M=1` Decode (`tok/s`) | `27.5K` `M=1` Decode (`tok/s`) | `27.5K` `DFlash2` (`tok/s`, `E[τ]`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1× V100` `Qwen3-8B Q8_0` | `FP16` (`5,068 MiB` at `36K`) | `3,688.9 / 2,609.6 / 1,888.8` | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | `INT8` (`2,613 MiB` at `36K`) | `3,641.1 / 2,577.8 / 1,861.5` | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | **`XQ-KV4`** (`1,485 MiB`) | **`3,478.5 / 2,553.0 / 1,862.2`** (`98.6%`) | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | **`XQ-KV3`** (`1,168 MiB`, `4.34×`↓) | **`3,495.1 / 2,554.4 / 1,863.5`** (`98.7%`) | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | **`XQ-KV2`** (`851 MiB`, `5.95×`↓) | **`3,479.7 / 2,553.0 / 1,861.9`** (`98.6%`) | — | — | — |
| `1× V100` `Qwen3-8B V4_B2` (`2.25 bpw`) | `FP16` (`4,038 MiB` at `28K`) | — | `62.13` | `35.80` | `33.99` (`1.09`) |
| `1× V100` `Qwen3-8B V4_B2` (`2.25 bpw`) | `INT8` (`2,082 MiB` at `28K`) | — | `51.42` | — | — |
| `1× V100` `Qwen3-8B V4_B2` (`2.25 bpw`) | **`XQ-KV4`** (`GQA4-Split`) | — | **`87.32`** (`1.41×` FP16) | **`56.06`** (`1.57×` FP16) | — |
| `1× V100` `Qwen3-8B V4_B2` (`2.25 bpw`) | **`XQ-KV3`** (`GQA4-Split`) | — | **`84.63`** (`1.36×` FP16) | **`52.03`** (`1.45×` FP16) | **`47.40`** (`1.39×`, `1.43`) |
| `1× V100` `Qwen3-8B V4_B2` (`2.25 bpw`) | **`XQ-KV2`** (`GQA4-Split`) | — | **`89.53`** (`1.44×` FP16) | **`55.52`** (`1.55×` FP16) | **`47.28`** (`1.39×`, `1.21`) |
| `2× V100 NV2 TP=2` `Qwen3-8B Q8_0` | `FP16` (`2,534 MiB`/GPU at `36K`) | `32K: 3,275.2` | `16.80` (`pf 4,623.9`) | — | — |
| `2× V100 NV2 TP=2` `Qwen3-8B Q8_0` | **`XQ-KV4` / `XQ-KV3` / `XQ-KV2`** | `XQ-KV3 32K`: **`3,244.7`** (`99.1%`, `584 MiB`/GPU) | **`77.17` / `75.92` / `78.41`** (`4.52–4.67×`) | — | — |
| `2× V100 NV2 TP=2` `Qwen3-8B V4_B2` | `FP16` (`2,019 MiB`/GPU) vs. **`XQ-KV3`** (`465 MiB`/GPU) | — | — | `9.35` → **`66.81`** (**`7.15×`**, `pf 3,638.9`) | — |

#### 5.10.2 Multi-Model Generalization: `Qwen3-14B` `XQ-Forge v4.0 v4_b2` (`160-Group`, `2.250 bpw`, `4.611 GiB`)

Quantizing `Qwen3-14B` (`BF16`, 40 layers, `160` decoupled groups with `VXQ_T4F` LMHead, `3.84 GiB` GPU weights + `0.77 GiB` Host TokenEmbd) with `XQ-Forge v4.0` (`Beam-32/LA-6` + monotonic BCD + `160`-step Proximal E2E Forward-KL Healing, `+0 B`) and unlocking decoupled `wo_type`/`ffn_down_type` in `tp2_engine.cu` yields:

**0%-Overlap 4-Split Full-Vocab OOD (`16 × 512` = `8,176` scored tokens/split, `32,704` total, vs. `BF16` Teacher)**:

| Stage (`Qwen3-14B V4_B2`, `2.250 bpw`) | `wt_test` (`BF16 10.9463`) PPL / KL / Top-1 | `ood_code` (`BF16 3.4509`) PPL / KL / Top-1 | `ood_en` (`BF16 8.5724`) PPL / KL / Top-1 | `ood_ko` (`BF16 9.3144`) PPL / KL / Top-1 | **3-Split OOD-AVG KL / EAR / Top-1** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PTQ` (`Beam-32/LA-6` + BCD) | `12.8172 / 0.34717 / 77.03%` | `4.7203 / 0.34997 / 83.92%` | `9.4365 / 0.18457 / 84.48%` | `9.5687 / 0.11701 / 85.69%` | `0.21718 / 0.8600 / 84.70%` |
| **`HEAL-1`** (`160`-step Proximal KL, `+0 B`) | **`12.0372 / 0.28967`** (`-16.6%`) / **`79.17%`** | **`4.2964 / 0.30079`** (`-14.1%`) / **`84.36%`** | **`9.0986 / 0.16430`** (`-11.0%`) / **`85.38%`** | **`9.5322 / 0.10653`** (`-9.0%`) / **`86.29%`** | **`0.19054`** (`-12.3%`) / **`0.8627`** / **`85.34%`** |

**Live Multi-Rig Runtime (`Qwen3-14B V4_B2 HEAL-1`, `4.611 GiB`, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3; RTX 3060 long-ctx prefill Best-of-2)**:

| Hardware & Topology | KV Mode (Total VRAM / KV) | `M=1` Decode EN / KO (`tok/s`) | `4K / 16K / 32K` Pure Prefill (`tok/s`) | `13.7K / 27.5K` `M=1` Decode (`tok/s`) | `C=16 ctx=4096` (`agg / pure_dec`, `TTFT`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1× V100 16GB` (`sm_70`) | `FP16` (`4.69 GiB` at `4K`, `5,631.2 MiB` at `36K`) | `125.81 / 125.27` | `2,064.7 / 1,565.1 / 1,191.7` | `44.58 / 28.38` | `454.50 / 673.00` (`47.2 ms`, `14.28 GiB`) |
| `1× V100 16GB` (`sm_70`) | **`XQ-KV3`** (`4.20 GiB` at `4K`, `1,297.8 MiB` at `36K`) | `114.37 / 113.96` | **`2,011.6 / 1,548.6 / 1,184.3`** (`99.4%`) | **`46.43 / 28.32`** | `450.42 / 627.13` (`41.2 ms`, `6.51 GiB`) |
| `1× V100 16GB` (`sm_70`) | **`XQ-KV2`** (`4.16 GiB` at `4K`, `945.9 MiB` at `36K`) | `116.20 / 115.95` | **`2,013.6 / 1,541.5 / 1,184.4`** (`99.4%`) | **`49.96 / 30.97`** (`+12.1% / +9.1%`) | **`460.91 / 644.37`** (`40.9 ms`, `5.88 GiB`) |
| `2× V100 NV2 TP=2` (`sm_70`) | `FP16` (`2.50 GiB`/GPU at `4K`, `2,815.6 MiB`/GPU at `36K`) | **`176.59 / 175.43`** | **`3,873.1 / 2,920.2 / 2,244.7`** (`1.88×`) | `15.83 / 8.30` | — |
| `2× V100 NV2 TP=2` (`sm_70`) | **`XQ-KV3`** (`2.26 GiB`/GPU at `4K`, `648.9 MiB`/GPU at `36K`) | `153.01 / 166.04` | **`3,572.2 / 2,890.3 / 2,232.9`** (`99.5%`) | **`80.43 / 52.83`** (`5.08× / 6.37×`) | — |
| `2× V100 NV2 TP=2` (`sm_70`) | **`XQ-KV2`** (`2.24 GiB`/GPU at `4K`, `376.8 MiB`/GPU at `28K`) | **`168.81 / 168.90`** | — | **`85.41 / 57.35`** (`5.40× / 6.91×`) | — |
| `1× RTX 3060 12GB` (`5.16 GiB` WDDM) | `FP16` / `INT8` (`4.69` / `4.38 GiB` at `4K`) | `57.90/58.25` · `58.33/57.24` | `ctx=32,832`: `FP16` **OOM** · `INT8` **spilled `60.5%` FFN** | — | — |
| `1× RTX 3060 12GB` (`5.16 GiB` WDDM) | **`XQ-KV3`** (`4.20 GiB` at `4K`, `4.64 GiB` Full-VRAM at `16.6K`) | `55.54 / 55.58` | **`1,080.8 / 866.5`** (`ctx=16,640`, `100%` VRAM) | — | — |
| `1× RTX 3060 12GB` (`5.16 GiB` WDDM) | **`XQ-KV2`** (`4.16 GiB` at `4K`, **`4.90 GiB` Full-VRAM at `32.8K`**) | **`60.07 / 53.03`** | **`1,072.2 / 851.6 / 656.9`** (`ctx=32,832`, `100%` VRAM) | — | — |

#### 5.10.3 Real Downstream Accuracy & `300/300 (100.0%)` `4K–32K` NIAH (`T=0.0`, `/no_think`, `1× V100`)

Evaluated end-to-end through `vx dense serve` on real HumanEval (`164` code problems, `pass@1`), GSM8K (`200` math problems), ARC-Challenge (`250` science questions), and `4K / 8K / 16K / 32K` Needle-In-A-Haystack (`5` depths × `4` lengths = `20` needles per config; **`300 / 300 = 100.0%`** across all 15 `Qwen3-8B` + `Qwen3-14B` weight × KV configurations):

| Model & Weight Quantization (GGUF Size) | KV Mode | HumanEval (`164`) | GSM8K (`200`) | ARC-Challenge (`250`) | `4K–32K` NIAH (`20`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen3-8B Q8_0` Teacher (`8.54 GiB`) | `FP16` | `120 / 164` (`73.2%`) | `181 / 200` (`90.5%`) | `221 / 250` (`88.4%`) | **`20 / 20` (`100.0%`)** |
| `Qwen3-8B Q8_0` Teacher (`8.54 GiB`) | `XQ-KV4` / `XQ-KV3` | — | `179` (`89.5%`) / `173` (`86.5%`) | **`224`** (`89.6%`) / **`221`** (`88.4%`) | **`20 / 20`** · **`20 / 20`** (`INT8`/`XQ-KV2`: `20/20`) |
| `Qwen3-8B TXQ` `2.125 bpw` (`B9`, `2.70 GiB`) | `FP16` / `XQ-KV3` | `108` (`65.9%`) / `104` (`63.4%`) | **`174`** (`87.0%`) / `158` (`79.0%`) | `198` (`79.2%`) / `191` (`76.4%`) | **`20 / 20`** · **`20 / 20`** |
| `Qwen3-8B VXQ` `2.25 bpw` (`B10`, `2.80 GiB`) | `FP16` / `XQ-KV3` | `107` (`65.2%`) / **`108`** (`65.9%`) | `160` (`80.0%`) / `151` (`75.5%`) | `194` (`77.6%`) / `182` (`72.8%`) | **`20 / 20`** · **`20 / 20`** (`XQ-KV4`/`XQ-KV2`: `20/20`) |
| `Qwen3-8B VXQ` `2.00 bpw` (`B8`, `2.70 GiB`) | `FP16` | `99 / 164` (`60.4%`) | `154 / 200` (`77.0%`) | `195 / 250` (`78.0%`) | **`20 / 20` (`100.0%`)** |
| **`Qwen3-14B V4_B2 HEAL-1` (`2.250 bpw`, `4.611 GiB`)** | **`FP16`** | **`121 / 164` (`73.78%`)** | **`172 / 200` (`86.0%`)** | **`209 / 250` (`83.6%`)** | **`20 / 20` (`100.0%`)** |
| **`Qwen3-14B V4_B2 HEAL-1` (`2.250 bpw`, `4.611 GiB`)** | **`XQ-KV3`** (`4.34×`↓) | **`116 / 164` (`70.73%`)** | **`172 / 200` (`86.0%`)** | **`213 / 250` (`85.2%`)** | **`20 / 20` (`100.0%`)** |
| **`Qwen3-14B V4_B2 HEAL-1` (`2.250 bpw`, `4.611 GiB`)** | **`XQ-KV2`** (`5.95×`↓) | — | — | — | **`20 / 20` (`100.0%`)** |

> [!NOTE]
> All figures above are self-contained standalone CUDAXceed measurements transcribed verbatim from the verified campaign logs across 14 physical rigs / 15 profiles (including `v1.1.0` H100 80GB SXM5 Cycle 11b + Large-MoE W5–W6 offload, `2× H200 141GB SXM5 NV18` Full-VRAM Cycle 2 + native `MXFP8` WGMMA `667.0–700.8 TFLOPS`, V100 FITQ 2.0 roofline, and verified XQ v2.2 / v3.0 / v4.0 / XQ-KV v2 / 176B MoE / `Qwen3-14B` real-silicon verification logs).
