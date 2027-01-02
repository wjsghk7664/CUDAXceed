# CUDAXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="docs/RELEASE_NOTES_v1.2.4.zh-CN.md"><img src="https://img.shields.io/badge/Version-v1.2.4-10B981.svg" alt="Version: v1.2.4" /></a>
  <a href="https://wjsghk7664.github.io/CUDAXceed/"><img src="https://img.shields.io/badge/Setup%20Hub-Interactive%20Web%20Guide-0EA5E9.svg" alt="交互式配置中心" /></a>
  <a href="https://karwin7664-xceed-simulator.static.hf.space"><img src="https://img.shields.io/badge/XceedSimulator-Live%20Web%20App-8B5CF6.svg" alt="XceedSimulator 在线应用" /></a>
  <a href="#架构--模型支持矩阵"><img src="https://img.shields.io/badge/GPUs-Volta%20..%20Hopper%20..%20Blackwell%20sm__70..sm__121a%20(%2Bsm__61)-76B900.svg" alt="GPUs: sm_70..sm_121a (+sm_61)" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#xceed-生态12-分支-hub-and-spoke-架构"><img src="https://img.shields.io/badge/Forks-12%20Specialized%20(6%20MoE%20%2B%206%20Dense)-0D9488.svg" alt="12 Specialized Forks" /></a>
  <a href="#验证与发布门禁汇总"><img src="https://img.shields.io/badge/QA-37%2F37%20H100%20CTest%20%7C%20178%2F178%20E2E%20%7C%20P0%3D0%2FP1%3D0-059669.svg" alt="Verification Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>面向整个 Xceed 生态的统一 C++20/CUDA 上游推理引擎 —— 原生特化覆盖全部 6 代 NVIDIA 架构（Volta <code>sm_70</code>、Turing <code>sm_75</code>、Ampere <code>sm_80/86</code>、Ada <code>sm_89</code>、Hopper <code>sm_90a</code>、Blackwell <code>sm_100a/103a/120a/121a</code>）并兼容 Pascal <code>sm_61</code>，通过单一标准 <code>vx</code> 套件与原生 <code>FITQ 2.0</code> 运行前沿 MoE/混合架构与通用 Dense/VLM 模型。</strong>
</p>

<p align="center">
  <a href="https://wjsghk7664.github.io/CUDAXceed/">交互式配置中心</a> &nbsp;·&nbsp;
  <a href="https://karwin7664-xceed-simulator.static.hf.space">XceedSimulator</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#架构--模型支持矩阵">支持矩阵</a> &nbsp;·&nbsp;
  <a href="#xceed-生态12-分支-hub-and-spoke-架构">12 分支生态</a> &nbsp;·&nbsp;
  <a href="#统一引擎能力">核心能力</a> &nbsp;·&nbsp;
  <a href="#已验证的多架构实测基准v110">实测基准</a> &nbsp;·&nbsp;
  <a href="#验证与发布门禁汇总">QA 与审查门禁</a> &nbsp;·&nbsp;
  <a href="#文档导航">文档</a>
</p>

---

**CUDAXceed v1.1.0** 是规范的上游单一事实来源（SSOT），全部 **12** 个特化派生仓库 **`*Xceed`**（6 个完整 MoE + Dense）和 **`*Xceed-Dense`**（6 个精简独立 Dense/VLM）均从本仓库确定性导出与维护。

- **单一规范二进制套件（`vx`）**：
  - `vx`、`vx-serve`、`vx-prefill`、`vx-spec` 与 `vx-tier` 统一完成 **MoE/混合架构**（`hy4` `Hy4.1-flash`、`qwen4exp`、`mistral5` Nano-95B 与 Flash-422B、`gemma4` 26B-A4B、`ds41` `DeepSeek-V4.1-Flash`）的检查、规划、对话、服务化与基准测试。
  - 同时透明路由 **通用 Dense/VLM**（`Muse-Glimmer-1.5-30B`、`Gemma 2/3/4 12B/31B`、`Llama 3/3.3 70B`、`Qwen 2.5/3 32B`、`Phi-3/4`、`EXAONE`、`Mistral`、`Command-R`），完整保持 `FITQ 2.0`、`DFlash-2` 与前缀缓存对等能力。
  - 精简 `*-Dense` 独立仓库排除全部 MoE 编译单元，并同时输出 `vx` 与 `vxd` / `txd` / `axd` / `adx` / `hxd` / `bxd` 兼容别名。
- **始终可运行的两级执行保障**：
  - 全部 **6** 个原生架构包（`volta`、`turing`、`ampere`、`ada`、`hopper`、`blackwell`）编译进同一多架构二进制并在运行时按 GPU 独立调度（`RankRoute` + `PerDeviceOnce`，零全局静态 CUDA 缓存）。
  - 通用 `portable` 包开箱支持 Pascal（`sm_61`）及非特化组合（`✅ Portable Compat`）。
- **零外部运行时框架与专用量化编解码器**：
  - 纯自包含 C++20/CUDA Tensor Core PTX/SASS：专用 **`FITQ 2.0`**（`Container v2`、15-code 格状量化、Block-128 A8、Dense/MoE/AVX2、`0 B` 溢出）、**`XQ v4.0` + `XQ-KV v2`**（与 v2.2 / v3.0 100% 线格式兼容：`VXQ v2.1` `80..92` 与 `ATXQ v2` `96..108` 覆盖 Dense、MoE、CPU AVX2 INT8 卸载、`TP=2/4` NVLink 与 `DFlash-2`；`TXQ v1` `112..117` 覆盖 Dense、CPU AVX2 卸载、`TP=2/4` NVLink 与 `DFlash-2`；向全 `cc_maj >= 7` 解锁无屏障 4-warp `VXQ`/`ATXQ` `M=1` `dp4a.u32.s32` + `-kCtrF*sum_a` 内核、`sm_75+` 直连 `VXQ`/`ATXQ` `INT8 IMMA` 预填充、单次启动 32-warp 融合 `FlashAttn+Rot128`、覆盖单卡与 `TP=2/4` NVLink 的 144/160 块解耦 `wo`/`ffn_down` 混合精度融合、直连 `HMMA.884` `M=2..32`、宽 `RMSNorm+Rot128`、`FlashAttn_Glob` 树归约，以及支持 `head_dim ∈ {128, 256, 512}` 与 `TP=2/4` NVLink 的原生 `--kv-mode xq2|xq3|xq4` `XQ-KV v2` 在线均值中心化正交 `R_128` 球面 Lloyd-Max + 无偏 QJL KV 压缩〔`O(N)` 零显存解压缩 FP16 Tensor-Core FlashPrefill 达 FP16 预填充速度的 `98.7%–99.5%`，`0 B` 内栈 `GQA4-Shared + Split-KV` 长上下文解码〕）、Volta `HMMA.884`、Turing `TuringQ TQ4` `IMMA.8832` 位切片 `W4A8`/`W4A4`、Ampere `IMMA`/`m16n8k64`、Ada `Ada-Dual-8` `AdaPair-S8` + 全速 `FP8 E4M3/128` QMMA、**Hopper `sm_90a`** 原生 **`MXFP8`** WGMMA（`667.0 TFLOPS` H100 / `695.9–700.8 TFLOPS` H200）+ 3-WG 乒乓 WGMMA + `2×1` Cluster TMA 2D + 228 KiB FA3/MLA + `W4A8-FP8` + 双缓冲 SMEM VTQ WGMMA + `P4B coop4` + 双 Rank 128-bit Lamport（`lamport2=0ULP`）+ PDL + 50 MiB L2、**Blackwell** 第 5 代 `tcgen05`/TMEM（`sm_100a/103a`）、`mxf4nvf4`、单位缩放 `MXFP8` `2.00×` 与硬件 1D TMA Reduce-Add Split-K（`sm_120a/121a`）以及三层 `VRAM ↔ RAM ↔ NVMe SSD` 卸载。
  - 无损推测解码（`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`）与 OpenAI / Anthropic / Responses / Ollama 多协议 HTTP 服务及原子 Router Mode 热切换。

> [!NOTE]
> **`v1.1.0` + `XQ v4.0` / `XQ-KV v2` 与 Hopper Cycle 11b / `2× H200` Cycle 2 新特性亮点**：正式交付原生 **`XQ v4.0` + `XQ-KV v2`**（与 v2.2 / v3.0 100% 线格式兼容；`VXQ v2.1` `80..92`、`ATXQ v2` `96..108`、`TXQ v1` `112..117`；`0.5–6.0 bpw` + `XQ-Forge v4.0` Beam-32/LA-6、精确单调全海森 BCD、144/160 块解耦混合比特与 Proximal Forward-KL 修复，使零重叠 OOD-AVG KL 相对 v2.2 降低 `-60.7%` 至 `-66.1%`；单卡 V100 运行 `Qwen3-8B` 时 `VXQ_T2.0 + VXQ_T4F LMH` 达 **`232.83 tok/s` `M=1` / `1,180.77 tok/s` `C=16` 纯解码**（较 v3 `+15.2%`），144 块融合 Mixed-`VXQ` `2.25 bpw` 达 **`222.61 tok/s` `M=1` / `1,149.39 tok/s` `C=16`**（`+13.3%`），Mixed-`TXQ` `2.125 bpw` 达 **`155.10 tok/s` `M=1` / `900.58 tok/s` `C=16`**（`OOD-AVG KL 0.1588`，`0 B` 溢出）；`XQ-KV v2` 新增 `O(N)` 零显存解压缩 FlashPrefill（达 FP16 预填充速度的 **`98.7%–99.5%`**）、`0 B` 内栈 `GQA4-Shared + Split-KV` 解码（单卡 V100 `27.5K` 较 `FP16` KV 快 **`1.45×–1.57×`**，`2× V100 NV2 TP=2` `13.7K` 快 **`5.08×`**）、`head_dim ∈ {128, 256, 512}`（Gemma4）、`TP=2/4` NVLink 以及 15 组 `Qwen3-8B`/`Qwen3-14B` 配置 **`300/300 (100.0%)`** `4K–32K` NIAH；`Qwen3-14B` `v4_b2`（`2.250 bpw`，`4.611 GiB`）取得 **HumanEval `73.78%`**（`121/164`）、单卡 V100 **`125.81 tok/s`** / `2× V100 NV2 TP=2` **`176.59 tok/s`**，并在消费级 **`RTX 3060 12GB` 上以 100% 全显存（`4.90 / 5.16 GiB`）运行 `32K` 上下文（`32K` 预填充 `656.9 tok/s`）**；RTX 3060 `gemma4-12b` `VXQ_T2` 提升 `65.92 → 69.46 tok/s`）、原生 **`FITQ 2.0`**（Dense、MoE、TP2、视觉、DFlash-2 与 8 路 AVX2 CPU 卸载）、**`Hopper sm_90a`** 原生架构包与 **`HopperXceed` / `HopperXceed-Dense`** 分支（12 分支生态；**1× H100 80GB SXM5 Cycle 11b 与超大 MoE W5–W6**：原生 **`MXFP8`** WGMMA **`667.0 TFLOPS`**、`Muse-30B FITQ 2.0` 4K PF `11,951 tok/s` `7.01×`、`NVFP4-SP` 4K PF `12,235 tok/s` `6.58×` 与 `C=16` `1,248.7`、`Qwen4-35B` 4K PF `23,263 tok/s` 与无损 `DFlash2` `826.6 tok/s`、`NemoChonk-95B MXFP4` 16K PF `13,254 tok/s` `6.75×` 与 `MTP` `373.4 tok/s`，叠加单卡 H100 `NemoChonk-422B` 32K PF `2,816` / `MTP` `62.7` / `C=16` `152.0` 与 `DeepSeek-V4.1-Flash` `DSpark` KO `49.1`；**`2× H200 141GB SXM5 NV18` 100% HBM3e 全显存 Cycle 2**：原生 `MXFP8` **`695.9 / 700.8 TFLOPS`**、`NemoChonk-422B` 16K PF `6,236` / RAW `115.3` / 无标志 `C=16` `642.7`（较 C1 auto-DP `3.81×`）/ `MTP` `166.7`，`DeepSeek-V4.1-Flash` 32K PF `8,227`（`+52.3%`，精确 `next=` 一致）/ `lamport2=0ULP` RAW `130.0` / 无损 `DSpark` EN `320.4` 与 KO `322.4` / `T=0.7` `295.3`）、**40-GPU Silicon Atlas Wave 1–4**（`acc_f32_halved` 动态微探针、硬件 1D TMA Reduce-Add Split-K、`sm_120a` `MXFP8` `2.00×`、`sm_90a` WGMMA 与 `sm_100a/103a` `tcgen05`/TMEM 加固）、**Phase 1 屋顶线优化**（`Gemma4Moe` 原生 `sm_70`/`sm_120a`、SuperChunk-Auto、构建期内核栈棘轮、无损 2-bit 草稿头代理）、**7 项 RTX 3090 回归修复**以及 **3 个社区 PR**（`#16`、`#17`、`VoltaXceed#76`）。详见 **[docs/RELEASE_NOTES_v1.1.0.zh-CN.md](docs/RELEASE_NOTES_v1.1.0.zh-CN.md)** 与 **[docs/BENCHMARKS.zh-CN.md](docs/BENCHMARKS.zh-CN.md)**。

> [!NOTE]
> **范围边界**：视频扩散推理（面向 Wan 2.1/2.2 的 **[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)**）作为独立仓库在 LLM/VLM 核心之外单独维护。

---

## 快速开始

### 1. 构建

#### Linux（`x86_64`，CUDA 12.8/12.9 或 CUDA 13.x，GCC 13+ 或 Clang 17+）

```bash
# 统一全架构主干构建（CUDA 12.8/12.9 覆盖 sm_61..sm_121a 含 Volta sm_70 与 Turing sm_75；
# CUDA 13.x 自动覆盖 sm_75..sm_121a）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# 针对本机 GPU 的快速开发构建
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build-native -j

# 按 12 个特化分支配置构建（如 hopperxceed、turingxceed-dense、hopperxceed-dense）
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=hopperxceed-dense
cmake --build build-dense -j

# 仅主机端构建与完整单元测试套件（无需 GPU）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure

# 从 CUDAXceed SSOT 确定性导出全部 12 个特化分支仓库（6 MoE + 6 精简 Dense）
python scripts/export_fork.py --target all --dest-root ../fanout --sync-existing
```

#### NVIDIA DGX Spark（`aarch64` / ARM64，GB10 `sm_121a` 128 GB 统一内存，CUDA 12.9+）

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real
cmake --build build-spark -j
```

#### Windows（`x64`，Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 或 13.x）

```powershell
# 在“x64 Native Tools Command Prompt for VS 2022”中运行（确保 nvcc 在 PATH 中）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real"
cmake --build build-cuda --parallel 8

# 仅主机端单元测试
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker（Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 多架构）

```bash
docker build -t cudaxceed:latest .
# 绑定非回环地址（--host 0.0.0.0）需要 --api-key（在隔离的本地容器中可使用 --allow-unauthenticated）
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080 --api-key change-me
```

### 2. 验证支持矩阵、内核自检与提示词完整性

```bash
# 打印已编译的 架构 × 模型 支持矩阵（加 --live 查看每张 GPU 的实时路由，或 --json -）
./build-cuda/vx arch-matrix --live

# GPU 合成内核自检（MoE/核心 + 通用 Dense/VLM — 预期 0 失败）
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# 校验标准 sparkDash / sparkDash-KO 提示词 SHA-256
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. 使用 `vx` 拉取并运行任意模型家族

#### A. MoE 与混合架构模型（`Hy4.1-flash`、`Qwen4-35B`、`Qwen3.8-Flash-Next 125.7B`、`Mistral 5 95B/422B`、`Gemma 4 26B-A4B`、`DeepSeek-V4.1-Flash`）

```bash
# 列出按显存推荐的预设，并拉取 Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 草稿模型
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# 探测本机 GPU 并查看显存/卸载规划与当前执行层级
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# 交互式对话（严格无损贪心采样）
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Responses / Ollama 服务（自动纯 PCIe / NVLink TP+EP + 零拷贝 DFlash2）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 纯预填充基准（与 TTFT 分离，f16 KV；启用高吞吐预填充内核）
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# 可选：显式内核启用/禁用示例（例如启用 HOBBIT 混合精度或禁用 dense2）
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. 通用 Dense 与 VLM 模型（`Muse-Glimmer-1.5-30B`、`Gemma 4 12B/31B`、`Qwen3-32B`、`Llama-3.3-70B`）

```bash
# 自动委派的统一 OpenAI / Anthropic / Responses / Ollama 服务（完整 DFlash-2 + 前缀缓存）
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# 直接调用 Dense CLI：连续批处理、4-bit FP4-KV、多模态视觉与多 GPU（FITQ）
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080

# 原生 2/3/4-bit XQ-KV v2（`xq2|xq3|xq4`，GGUF `head_dim=128|256|512`，单卡 / PP / TP=2/4 NVLink）
./build-cuda/vx dense serve \
  --model ./models/qwen3_8b_vxq.gguf --max-slots 16 --ctx 4096 \
  --kv-mode xq3 --host 127.0.0.1 --port 8080
```

**V100 与 Q4_K。** 当单张 SM70 GPU 装下完整模型和 DFlash 且所有层线性投影均使用 Q4_K 时，FP16 KV 自动验证模式会在活跃槽位之间共享 8 行验证预算；活跃槽位超过 4 个的步骤会跳过草稿生成。

使用 `--kv-f16` 时，满足条件且单次为 33–192 行的 Q4_K 提示词处理会启用在寄存器中解包权重的 Tensor Core MMQ 内核。INT8 KV 默认保持原有提示词路径；设置 `AXD_VOLTA_Q4K_MMQ_INT8=1` 可在 INT8 KV 下试用 MMQ，但由于累加顺序不同，即使温度为 0 也可能改变生成文本。该开关独立于 `AXD_VOLTA_Q4K_TC_INT8`。

启用 Q4_K DFlash 草稿器时默认使用 Tensor Core；设置 `AXD_VOLTA_Q4K_DRAFT_TC=0` 可恢复原有算术路径。

INT8 KV 自动解码模式会跳过 GPU 草稿器分配，每个槽位单步解码 1 个 token。如需启用草稿生成，请传入至少为 2 的验证窗口（例如 `--spec-m 8`）。设置 `AXD_VOLTA_Q4K_TC_INT8=1` 可为 3–32 行解码启用 Tensor Core 加速及 8 行自动预算；此时即使温度为 0 也可能改变输出文本。

对于头宽为 128 的多槽位 INT8 KV 服务，单次不超过 128 行的 Q4_K 提示词处理在不同前缀缓存命中长度下会保持同一 Tensor Core 路径；更长的提示词则改用单次大矩阵乘，在长提示词下快数倍。因此使用 INT8 KV 时，若长提示词的部分内容已命中缓存，输出答案可能会有所不同。默认解码会在不同活跃批大小间保持一致的归约顺序，在 4 个及以上并发请求时可能影响吞吐。可针对运行中的本地服务执行 `python tests/check_dense_batch_parity.py` 检查可重复性；该检查在 INT8 KV 下可能报告不一致，使用 `--kv-f16` 可大幅降低但无法完全消除差异。

#### C. `Hy4.1-flash`（`hy4`）与 `DeepSeek-V4.1-Flash`（`ds41`）

```bash
# Hy4.1-flash（220B 混合门控 MLA + LatentMoE + 零显存 RAM Engram + DFly2.1）
./build-cuda/vx serve /path/to/hy41-flash-vtq.gguf --stages auto --host 127.0.0.1 --port 8080

# DeepSeek-V4.1-Flash（原生 HF SafeTensors 目录、VTQ GGUF v3 或 .vxds 分片）
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

---

## 架构 × 模型支持矩阵

直接派生自 [`src/arch/execution_tier.h`](src/arch/execution_tier.h) —— 可随时在本地通过 **`vx arch-matrix`**（或 `vx arch-matrix --json -`）查询实际编译结果：

| 模型家族（代表模型） | Volta（`sm_70`：V100 / Titan V） | Turing（`sm_75`：RTX 6000/8000 / 2080 Ti / T4） | Ampere（`sm_80/86`：A100 / CMP 170HX / RTX 30） | Ada（`sm_89`：RTX 4060–4090 / L40S / 6000 Ada） | Hopper（`sm_90a`：H100 / H200 / GH200） | Blackwell（`sm_100a/103a/120a/121a`：B200 / B300 Ultra / RTX 50 / Spark） | Pascal（`sm_61`） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Universal Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama-3.3 70B, Qwen3-32B)* | ⭐ **原生特化**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`、`TP=2/4`、50L 视觉 | ⭐ **原生特化**<br>`TuringQ TQ4` `IMMA.8832`、`IMMA.8816`、`HMMA.1688`（`<=64 KiB` SMEM） | ⭐ **原生特化**<br>`FITQ 2.0` / `FITQ 1.0` & `FITQ-128` `IMMA`、INT4 TC、3-Way 混合、`DFlash-2` | ⭐ **原生特化**<br>`Ada-Dual-8`：`AdaPair-S8` IMMA + 全速 `FP8 E4M3/128` + 自适应 L2 | ⭐ **原生特化**<br>原生 **`MXFP8`**（`667–701 TFLOPS`）、`FITQ 2.0` `wgmma.s8`、`W4A8-FP8` WGMMA、228 KiB FA3/FP8-KV、`2×1` Cluster TMA 2D + PDL、50 MiB L2 | ⭐ **原生特化**<br>`sm_100a/103a` `tcgen05`/TMEM（227 KiB）· `sm_120a/121a` `NVFP4`、`MXFP8` 2×、TMA Reduce-Add | ✅ **通用兼容**<br>通用 GGUF 与反量化 TC/SIMT |
| **`hy4` 混合 MLA + LatentMoE**<br>*(Hy4.1-flash 220B + Engram + DFly2.1)* | ⭐ **原生特化**<br>`HMMA.884` / DirectRegBook `VTQ`、Lamport Hier-6、`DFly2.1` | ⭐ **原生特化**<br>`IMMA.8816` / `HMMA.1688`（`<=32 KiB/CTA`）、`VTQ`+`FITQ`、`DFly2.1` | ⭐ **原生特化**<br>`IMMA.16832` / `HMMA.16816` `cp.async`、Lamport NVLink、CUDA Graph | ⭐ **原生特化**<br>`AdaPair-S8` + `FP8 E4M3` 预填充 + 17.7 MiB SWA L2 驻留 | ⭐ **原生特化**<br>`FITQ 2.0` + `W4A8-FP8`/`MXFP8` WGMMA + 228 KiB MLA + TMA + PDL + 50 MiB L2 | ⭐ **原生特化**<br>`MXFP8`/`VTQ`/`FITQ` 门控 MLA + LatentMoE + `DFly2.1` | ✅ **通用兼容**<br>通用 CUDA 回退路径 |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **原生特化**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`、三层卸载、`DFlash2`/`MTP` | ⭐ **原生特化**<br>`IMMA.8816/8832` `FITQ-128` & `HMMA.1688` GDN/QSA | ⭐ **原生特化**<br>`FITQ 2.0` / `FITQ-128` `IMMA`、PCIe/NVLink `TP+EP`、`1×RAM mmap` | ⭐ **原生特化**<br>`Ada-Dual-8`：IMMA `FITQ`/`VTQ` + 自适应 L2 驻留 | ⭐ **原生特化**<br>`FITQ 2.0` / `FITQ-128` 2-WG WGMMA + QSA WGMMA + Q8 V2 + TMA + PDL + NVLink 4.0 | ⭐ **原生特化（`sm_120a/121a`）** · ✅ **通用兼容（`sm_100a/103a`）**<br>第 5 代 `NVFP4`/`MXFP4`（`mxf4nvf4`）+ `MXFP8`/`VTQ` MoE | ✅ **通用兼容**<br>通用 TC / `__dp4a` 回退路径 |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B & Flash-422B)* | ⭐ **原生特化**<br>`VTQ 1.0` `HMMA.884`、非对称 `TP+EP` | ⭐ **原生特化**<br>`FITQ 1.0` `IMMA.8816` + `HMMA.1688` MQA/Linear | ⭐ **原生特化**<br>`FITQ 1.0` `128×128 IMMA`、`LL128-F16` Host-Ring、`0 B` 溢出 | ⭐ **原生特化**<br>IMMA `FITQ 1.0` + 自适应 L2 驻留 | ⭐ **原生特化**<br>分组 `MXFP4` `W4A8-FP8` 2-WG WGMMA + FP16 稠密影子池（`R>=8`、Graph 安全）+ 无标志 `TP+EP` auto-DP 旁路 + Pack 5J NM ZeroSkip + NVLink 4.0 | ⭐ **原生特化（`sm_120a/121a`）** · ✅ **通用兼容（`sm_100a/103a`）**<br>第 5 代 `MXFP4`/`NVFP4` & `MXFP8` + Flash-422B 可变 `ffn_exp_ff` | ✅ **通用兼容**<br>通用 FP16/反量化回退路径 |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ⭐ **原生特化**<br>原生 `sm_70` `HMMA.884` + FlashPrefill + `DFlash B=16` | ⭐ **原生特化**<br>原生 `sm_75` `HMMA.1688` + `DFlash B=16` | ⭐ **原生特化**<br>原生 `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ⭐ **原生特化**<br>原生 `sm_89` SWA+Global `K==V` + `DFlash B=16` + 自适应 L2 | ⭐ **原生特化**<br>`FITQ 2.0` + `W4A8-FP8` WGMMA + FA3 + TMA + PDL + 50 MiB L2 | ⭐ **原生特化（`sm_120a/121a`）** · ✅ **通用兼容（`sm_100a/103a`）**<br>原生 `sm_120a/121a` `MXFP8`/`mxf4nvf4`/`IMMA` + 全速 FlashPrefill + `DFlash B=16` | ✅ **通用兼容**<br>通用 FP16/反量化回退路径 |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **原生特化**<br>`HMMA.884` Reg-FP8/MXFP4、零串行多 GPU | ✅ **通用兼容**<br>通用 CUDA 回退路径 | ⭐ **原生特化**<br>`IMMA` + `cp.async` CSA2 + TP2 Graph + 40 MB L2 驻留 | ⭐ **原生特化**<br>`HMMA.16816` + 72 MiB L2 驻留 + 主机映射 `LL128` | ⭐ **原生特化**<br>双缓冲 SMEM VTQ WGMMA + `P4B coop4` 零溢出 + 双 Rank 128-bit Lamport（`lamport2=0ULP`）+ `Ds41GpuKvSlab` + 228 KiB MLA + `pf_super=16384` | ⭐ **原生特化（`sm_120a/121a`）** · ✅ **通用兼容（`sm_100a/103a`）**<br>第 5 代 `MXFP4`/`NVFP4` & 全速 `MXFP8` CED MoE | ✅ **通用兼容**<br>通用 CUDA 回退路径 |

---

## Xceed 生态：12 分支 Hub-and-Spoke 架构

全部特化派生仓库均通过两条正交 CMake 轴（**`CX_ARCH_PACKS`** × **`CX_MODEL_SCOPE`**，`all` 对 `dense`）由 `scripts/export_fork.py` 从本 SSOT 确定性导出：

```mermaid
flowchart TD
  HUB["CUDAXceed v1.1.0 — 上游 SSOT 主干\nVolta sm_70 · Turing sm_75 · Ampere sm_80/86 · Ada sm_89 · Hopper sm_90a · Blackwell sm_100a/103a/120a/121a (+Pascal sm_61)\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["6 个完整 MoE + Dense 分支 (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · FITQ 2.0 / VTQ 1.0 · HMMA.884"]
    TX["TuringXceed\nsm_75 · TuringQ TQ4 · IMMA.8832"]
    AX["AmpereXceed\nsm_80/86 · FITQ 2.0 / 1.0 · IMMA"]
    ADX_M["AdaXceed\nsm_89 · Ada-Dual-8 (IMMA+FP8)"]
    HX["HopperXceed\nsm_90a · WGMMA · MXFP8 · W4A8-FP8"]
    BX["BlackwellXceed\nsm_100a/103a/120a/121a · tcgen05 / NVFP4"]
  end

  subgraph DENSE["6 个精简独立 Dense/VLM 分支 (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vxd + vx)\nsm_70 · FITQ 2.0 / VTQ 1.0 · TP=2/4"]
    TXD["TuringXceed-Dense (txd + vx)\nsm_75 · TuringQ TQ4 · 64 KiB SMEM"]
    AXD["AmpereXceed-Dense (axd + vx)\nsm_80/86 · FITQ 2.0 / 1.0 · INT4 TC"]
    ADXD["AdaXceed-Dense (adx + vx)\nsm_89 · Ada-Dual-8 · 自适应 L2"]
    HXD["HopperXceed-Dense (hxd + vx)\nsm_90a · FITQ 2.0 · MXFP8 · 228 KiB FA3"]
    BXD["BlackwellXceed-Dense (bxd + vx)\nsm_100a/103a/120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["配套量化与调优工具生态"]
    T1["Morrowmake/fitq (FITQ 2.0) · XQ (VTQ) · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & TX & AX & ADX_M & HX & BX
  HUB --> VXD & TXD & AXD & ADXD & HXD & BXD
  T1 --- HUB
```

### 全部 12 个特化派生仓库与配置（`v1.1.0`）

| 分支配置 / 仓库名 | 目标 GPU 架构 | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | 输出二进制 |
| :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *（默认主干）* | nvcc 支持的全部 SM（`sm_61..sm_121a`） | `all` *（自动过滤）* | `all` *（MoE + Dense）* | `vx`、`vx-serve`、`vx-prefill`、`vx-spec`、`vx-tier` |
| **`voltaxceed`**（`VoltaXceed`） | Volta `sm_70` *（V100 / Titan V，CUDA 12.8–12.9）* | `volta;portable` | `all` | `vx` *（+ 套件）* |
| **`turingxceed`**（`TuringXceed`） | Turing `sm_75` *（Quadro RTX 6000/8000 / 2080 Ti / T4）* | `turing;portable` | `all` | `vx` *（+ 套件）* |
| **`amperexceed`**（`AmpereXceed`） | Ampere `sm_80;sm_86` *（A100 / CMP 170HX / RTX 30）* | `ampere;portable` | `all` | `vx` *（+ 套件）* |
| **`adaxceed`**（`AdaXceed`） | Ada `sm_89` *（RTX 4060–4090 / L40S / RTX 6000 Ada）* | `ada;ampere;portable` | `all` | `vx` *（+ 套件）* |
| **`hopperxceed`**（`HopperXceed`） | Hopper `sm_90a` *（H100 SXM5/PCIe/NVL / H200 / GH200）* | `hopper;ampere;portable` | `all` | `vx` *（+ 套件）* |
| **`blackwellxceed`**（`BlackwellXceed`） | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *（B200 / B300 Ultra / RTX 50 / Spark）* | `blackwell;ampere;portable` | `all` | `vx` *（+ 套件）* |
| **`voltaxceed-dense`**（`VoltaXceed-Dense`） | Volta `sm_70` *（精简 Dense/VLM 专用）* | `volta;portable` | `dense` *（不含 MoE）* | `vxd` + `vx` 别名 |
| **`turingxceed-dense`**（`TuringXceed-Dense`） | Turing `sm_75` *（精简 Dense/VLM 专用）* | `turing;portable` | `dense` *（不含 MoE）* | `txd` + `vx` 别名 |
| **`amperexceed-dense`**（`AmpereXceed-Dense`） | Ampere `sm_86;sm_80` *（精简 Dense/VLM 专用）* | `ampere;portable` | `dense` *（不含 MoE）* | `axd` + `vx` 别名 |
| **`adaxceed-dense`**（`AdaXceed-Dense`） | Ada `sm_89` *（精简 Dense/VLM 专用）* | `ada;ampere;portable` | `dense` *（不含 MoE）* | `adx` + `vx` 别名 |
| **`hopperxceed-dense`**（`HopperXceed-Dense`） | Hopper `sm_90a` *（精简 Dense/VLM 专用）* | `hopper;ampere;portable` | `dense` *（不含 MoE）* | `hxd` + `vx` 别名 |
| **`blackwellxceed-dense`**（`BlackwellXceed-Dense`） | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *（精简 Dense/VLM 专用）* | `blackwell;ampere;portable` | `dense` *（不含 MoE）* | `bxd` + `vx` 别名 |

> **Blackwell 数据中心显式构建（`B200` / `B300 Ultra`）**：默认发布构建面向 `sm_70..sm_120a`（`BlackwellXceed*` 在 x86_64 上默认 `120a-real` / ARM64 默认 `121a-real`），而 `sm_100a` / `sm_103a`（`B200` / `B300 Ultra`）通过 `-DVX_CUDA_ARCH="100a-real;103a-real"` 显式指定构建。

---

## 统一引擎能力

| 能力支柱 | 内置功能摘要 |
| :--- | :--- |
| **原生量化编解码器与 70+ 权重格式** | 专用 **`XQ v4.0` + `XQ-KV v2`**（与 v2.2 / v3.0 100% 线格式兼容：`VXQ v2.1` `80..92` 与 `ATXQ v2` `96..108` — Dense、MoE、CPU AVX2 INT8 卸载、`TP=2/4` NVLink、`DFlash-2`；`TXQ v1` `112..117` — Dense、CPU AVX2、`TP=2/4`、`DFlash-2`；144/160 块解耦 `wo`/`ffn_down` 融合、`XQ-Forge v4.0` 及 `head_dim ∈ {128, 256, 512}` `TP=2/4` `O(N)` 预填充 + `GQA4-Shared Split-KV` `XQ-KV v2`）、**`FITQ 2.0`**（`Container v2`、15 格状编码 + Plain8 + Block-128 A8 + 8 路 AVX2 CPU 卸载）、Volta `VTQ 1.0`、Turing `TuringQ TQ4`、官方 `FITQ 1.0`、`FITQ-128`、Hopper **`MXFP8`**（`667.0–700.8 TFLOPS`）/`W4A8-FP8`/`FP8-E4M3-KV`、Blackwell `NVFP4`/`MXFP4`/`MXFP8`、`NL3`/`NL4`、30+ GGUF、原生 SafeTensors |
| **无损推测解码与质量守护** | 默认严格无损（`--mode default`）、`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`、无损 2-bit 草稿头代理与融合 `topk_sliced`、语法跳进（Grammar Jump-Forward）、`--lang-guard`、`--ko-en-penalty`、`--reasoning-replay` |
| **三层内存、KV 缓存与异构多 GPU** | `VRAM ↔ RAM ↔ NVMe`、3-Way 混合、1× `mmap`、PCIe/NVLink `TP+EP`/`PP`/`Peer`/`Hybrid`、SuperChunk-Auto、10 种 KV 模式（含 `FP8-E4M3`、分页 Radix FP4 KV 与均值中心 `2/3/4-bit` `XQ-KV v2`）、`HiCache`、跨架构 `RankRoute` + `PeerLinkPolicy` + Silicon Atlas 动态微探针 |
| **生产级多协议服务与多模态** | OpenAI（`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`）、Anthropic（`/v1/messages`、`/count_tokens`）、Ollama（`/api/*`）、Prometheus（`/metrics`）、原子 Router Mode 热切换、Muse `to=self` 推理拆分、27L/50L 视觉、运行时 LoRA |

---

## 已验证的多架构实测基准（`v1.1.0`）

下表全部数值均在满 TDP 物理硬件上实测采集，覆盖 **14 套物理平台 / 15 份主汇总实测档案**（全部 **6 代原生架构**），统一采用 **`sparkDash`（英文）+ `sparkDash-KO`（韩文）**标准提示词、TTFT 分离的 `vx-prefill`、剔除预热的 Best-of-3（`--reps 4`；注明处为 Best-of-2）以及严格无损校验（`--no-relax`）。完整分平台实测表见 **[docs/BENCHMARKS.zh-CN.md](docs/BENCHMARKS.zh-CN.md)**。

### 1. 跨架构已验证亮点（单卡与多卡）

| 架构与硬件 | 模型、量化格式与放置 | 纯预填充（`4K / 16K / 32K`，`tok/s`） | 无损 RAW `T=0.0`（`mean / max tok/s`） | 无损推测 `T=0.0`（`mean / max tok/s`，`E[τ]`） | 多并发服务 / 收敛验证 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Volta `sm_70`**<br>`1× / 2× V100`（`FITQ 2.0`） | **`Muse-Glimmer-1.5-30B`**<br>**`FITQ 2.0`** *（全显存 & 64 核 EPYC AVX2 卸载）* | 1× 4K：**`626.2`** *（4.11×）*<br>2× TP2 4K：**`1,133.3`** *（3.82×）* | 1× `M=1`：**`51.80`** *（2.49×）*<br>2× TP2：**`74.39`** *（2.39×）* | — | 1× `C=2` **`55.90/75.60`** · `C=8` **`78.65`** · AVX2 卸载 **`9.60`**（`22.9×`），`0 B` 溢出 |
| **Volta `sm_70`**<br>`6× V100-SXM2-16GB`（`NV2 4+2`） | **`Hy4.1-flash`（`220B`）**<br>`VTQ 3.1 bpw` *（100% HBM2 + RAM Engram）* | **`1,741.8 / 1,585.3 / 1,488.6`**<br>*（8K：`1,656.2`）* | **`85.47 / 87.55`** | `DFly2.1`：**`130.46 / 180.91`**<br>*（`E[τ]` `3.51 / 5.77`）* | 6 轮收敛，`CUPTI dropped=0` |
| **Volta `sm_70`**<br>`1× V100`（`16G SXM2` / `32G PCIe`） | **`Muse-Glimmer-1.5-30B`**<br>`VTQ T3.5`（16G）/ `VTQ T4`（32G） | 32G：**`1,351.4 / 1,265.4 / 1,100.1`** | 16G：**`41.89 / 42.50`**<br>*（较 C1 `25.33` +65.4%）* | `DFlash2`：16G **`192.72 / 322.72`**<br>32G **`180.38 / 339.94`** *（`E[τ]` `15.94`）* | 32G `C=16` 总计 **`420.29`** / 纯解 **`544.76`** |
| **Turing `sm_75`**<br>`1× / 2× Quadro RTX 6000 24GB` | **`Gemma-4-12B`** `VTQ`（1×）· **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw`（2×） | 12B：**`1,623.4 / 1,250.7 / 940.6`**<br>95B：**`2,032.8 / 2,007.7 / 1,970.7`** | 12B：**`56.64 / 57.77`**<br>95B：**`127.39 / 137.63`** | 12B `DFlash2`：**`218.13 / 358.35`**<br>95B `MTP`：**`138.12 / 161.68`** | `TuringQ TQ4` `W4A4` **`190.3 T`** GEMM / **`156.5 T`** 端到端（`cos >= 0.999978`，`0 B` 溢出） |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`NemoChonk-Flash-422B`**<br>`FITQ 1.0 + MTP-MXFP4` *（100% HBM2e）* | **`4,124.2 / 3,856.9 / 3,845.5`**<br>*（较 VTQ C4 `3,354.1` +23.0%）* | **`81.27 / 82.98`** | `MTP`：**`176.18 / 254.28`**<br>*（`E[τ]` `4.45 / 7.29`）* | `C=16` **`1,194.81`** / 重叠 **`1,282.02`**，`CUPTI dropped=0`，`0 B` 溢出 |
| **Ampere `sm_80`**<br>`1× / 2× A100-SXM4-80GB NV12` | **`Hy4.1-flash`（`220B`）**<br>`VTQ 3.1 bpw` *（100% HBM2e + RAM Engram）* | 1×：**`2,444.0 / 2,358.4 / 2,298.0`**<br>2×：**`3,980.1 / 3,791.1 / 3,636.6`** | 1×：**`75.80 / 76.44`**<br>2×：**`94.59 / 95.97`** | `DFly2.1 v2`：1× **`101.05 / 157.11`**<br>2× **`137.55 / 217.53`** *（`E[τ]` `6.27`）* | 10 轮收敛，100% CUDA Graph，`CUPTI dropped=0` |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`DeepSeek-V4.1-Flash-1214`**<br>`VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** | `DSpark`：**`128.02 / 160.84`**<br>*（`E[τ]` `5.58 / 6.54`）* | C5 收敛（C4→C5 `<0.5%`），`CUPTI dropped=0` |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB`（`350W`） | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B：**`2,555.9 / 2,026.8 / 1,556.7`**<br>*（较 C1 提升 8.72× / 11.74×）* | Q4：**`174.69 / 228.75`**<br>G4：**`89.83 / 104.36`** | Q4 `DFlash2/DMTP`：**`331.72/508.00`** & **`356.09/482.89`** · G4：**`118.97 / 221.54`** | Q4 `C=16` **`1,803.87 / 1,999.37`** · Muse `C=16` **`1,328.76 / 1,800.91`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *（Win11 WDDM）* | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` 混合 | Q4：**`3,120.3 / 3,415.5 / 3,410.7`**<br>Muse：**`1,043.1 / 936.4 / 847.0`** | Q4：**`68.66 / 69.86`**<br>Muse：**`16.31 / 16.48`** | Q4 `DFlash2`：**`140.35 / 203.38`**<br>Muse `DFlash2`：**`75.69 / 125.91`** | 双 NUMA AVX2 混合卸载 + WDDM 安全 |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB`（`450W`） | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4：**`14,407.3 / 16,522.1 / 17,272.2`**<br>G12B：**`9,258.1 / 7,825.8 / 6,544.4`** | Q4：**`222.97 / 296.30`**<br>G12B：**`111.58 / 112.39`** | Q4：**`490.15 / 772.35`** · G12B：**`603.87 / 916.40`** · Muse：**`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** |
| **Ada `sm_89`**<br>`1× RTX 4060 Ti 16GB`（`165W`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`4,786.2 / 5,263.2 / 5,294.9`**<br>G12B：**`2,615.7 / 2,192.8 / 1,802.8`** | Q4：**`96.92 / 134.98`**<br>G12B：**`37.26 / 37.43`** | Q4：**`221.31 / 322.25`** · G12B：**`218.97 / 312.34`** · Muse：**`150.38 / 238.36`** | G12B `C=16` **`987.41 / 1,054.13`** |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *（Cycle 11b）* | **`Muse-30B`** `FITQ 2.0` / `NVFP4-SP` · **`Qwen4-35B`** `FITQ 3.4bpw` · **`NemoChonk-95B`** `MXFP4` | FITQ2：**`11,951.1 / 10,899.1 / 9,839.0`** *（7.01×）*<br>NVFP4：**`12,235.0 / 10,956.6 / 9,896.4`** *（6.58×）*<br>Q4：**`23,263.0 / 22,159.8 / 21,673.6`** · 95B：**`12,682.7 / 13,254.2 / 12,777.2`** *（6.75×）* | FITQ2：**`133.58`** · NVFP4：**`127.74`** *（5.81×）*<br>Q4：**`288.34`** · 95B：**`203.62`** *（可选 `213.30`）* | Q4 `DFlash2-B16`：EN Struct **`826.55`**（`E[τ]=8.47`）、Code **`760.91`**（`8.47`）、JSON-G **`529.51`**（`4.98`）、KO **`817.51`**（`8.47`）· 95B `MTP`：Code **`373.43`**（`3.10`）/ Struct **`292.12`**（`2.65`） | `C=16` FITQ2 **`908.65/1,036.84`**（`6.59×`）· NVFP4 **`1,106.24/1,248.65`** · Q4 **`933.01/1,123.32`** · 95B **`897.27/998.10`** · `MXFP8` **`667.0 TFLOPS`**，`CUPTI dropped=0`，`STL=0` |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *（超大 MoE 卸载 W5–W6）* | **`NemoChonk-422B`** `MXFP4` *（32.3–34.4% HBM3）* · **`DeepSeek-V4.1-Flash`** `VTQ-T3` *（70.7–84.1% S3-FIFO 命中 + Engram）* | 422B：**`1,179.7 / 2,332.9 / 2,815.6`** *（2.30×）*<br>DS4.1：**`1,049.3 / 1,486.5 / 1,547.4`** *（mmap `1,681.3`）* | 422B：**`33.52`** *（1.43×）*<br>DS4.1：Struct **`38.25`** / Code **`23.52`** | 422B `MTP`：EN Struct **`61.09`**（`2.67`）/ KO Code **`62.74`**（`3.43`）· DS4.1 `DSpark`：EN Struct **`44.46`**（`6.35`）/ KO Struct **`49.08`**（`6.35`） | 422B `C=16` **`103.01/151.97`**（`noimma 157.26`）· DS4.1 `C=8` **`50.31/56.27`** · `CUPTI dropped=0` |
| **Hopper `sm_90a`**<br>`2× H200 141GB SXM5 NV18` *（100% HBM3e Cycle 2）* | **`NemoChonk-422B`** `MXFP4`（`TP+EP-2`）· **`DeepSeek-V4.1-Flash`** `VTQ-T3`（`TP+EP-2`，`0` 冷加载 + Engram） | 422B：**`6,023.7 / 6,235.8 / 6,103.9`**<br>DS4.1：**`6,241.0 / 7,920.9 / 8,227.0`** *（精确 `next=`，`+52–56%`）* | 422B：**`115.33`**（`45 ms`）<br>DS4.1：**`130.00`**（`38 ms`，`lamport2=0ULP`） | 422B `MTP`：EN Struct **`166.72`**（`2.70`）/ Code **`147.64`**（`2.44`）· DS4.1 `DSpark`：EN Struct **`320.41`**（`6.35`）/ KO Struct **`322.38`**（`6.35`）/ KO Code **`305.03`**（`6.51`）/ `T=0.7` **`295.26`** | 422B 无标志 `C=16` **`578.54/642.69`**（`411 ms`，较 C1 auto-DP `3.81×`）· DS4.1 `C=8` **`80.14/81.10`** · `MXFP8` **`695.9/700.8 TFLOPS`**，`CUPTI dropped=0` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB`（`600W`） | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4：**`20,603.3 / 23,962.8 / 25,670.0`**<br>Muse：**`11,879.7 / 10,921.7 / 10,047.4`** | Q4：**`282.96 / 369.35`**<br>G31B：**`76.23 / 76.79`** · 70B：**`47.01`** | Q4 `DFlash2/DMTP`：**`552.28/866.72`** & **`590.16/818.73`** · G31B：**`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **Blackwell `sm_120a`**<br>`1× RTX 5060 Ti 16GB`（`180W`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`5,890.7 / 6,542.6 / 6,606.4`**<br>G12B：**`4,967.3 / 3,746.6 / 2,527.3`** | Q4：**`128.58 / 175.95`**<br>G12B：**`56.18 / 56.56`** | Q4：**`253.45 / 372.90`** · G12B：**`302.08 / 441.16`** · Muse：**`204.66 / 320.96`** | `C=16` G12B **`2,217.32/2,347.56`** · Q4 **`1,482.06/1,649.53`** |
| **Blackwell `sm_120a`**<br>`2× RTX 5090 64GB` *（PCIe 5.0 x8）* | **`NemoChonk-Flash-422B`**<br>`MXFP4 184.2 GiB + MTP-MXFP4` *（swap=0）* | **`1,427.9 / 2,626.1 / 3,010.0`**<br>*（4K ctx4k：`1,487.8`，较 C1 提升 2.50×）* | C4B-LRU：**`30.52`** Struct / **`29.25`** Code | `MTP`：**`36.46`** Struct（`8.10×`）/ **`34.24`** Code（`7.54×`）/ **`30.87`** JSON-Guided | `C=16` RAW **`76.11 / 96.39`**，`CUPTI dropped=0` |

---

## 验证与发布门禁汇总

| 验证门禁 | 已验证结果 |
| :--- | :--- |
| **Linux 7 架构 CUDA 与 Hopper `sm_90a` 门禁（`v1.1.0` + Cycle 11b / H200 Cycle 2，GCC 13.3 + CUDA 12.9，`-DVX_WERROR=ON`）** | **37/37 CTest**（H100 `47.02 s`），Cycle 11b `vx dense kcheck` **`0 failure(s)`**，H100 及 `2× H200` 双卡 `vx gpu-kcheck --synthetic` Hopper **`0 failure(s)`**（含 `hopper sm_90a ds41` `0 failure(s)` 与 Test 17 原生 **`MXFP8`** WGMMA **`667.0 TFLOPS`** H100 / **`695.9–700.8 TFLOPS`** H200），`CUPTI dropped=0`，`SW/HW Thermal Slowdown = 0 us`，WGMMA `STL=0`，FITQ 2.0 `0 B` 溢出（`sm_70`/`sm_86` `296` Dense + `119` MoE 内核），`12/12` 分支导出自检通过 |
| **Linux 6 架构 CUDA 12.9 基线（`v1.0.0`，`70;75;80;86;89;120a`）** | **247/247 目标**，0 错误，0 警告，**30/30 CTest**，`119,938` 个内核（`0` 个超过 64 KiB 静态 SMEM） |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`）** | **236/236 目标**，0 错误，0 警告，**30/30 CTest** |
| **真机 GPU 内核自检** | Tesla V100（`sm_70`）、RTX 3060（`sm_86` WDDM）、H100 SXM5 与 `2× H200` SXM5（`sm_90a`）均 **0 失败**（`vx gpu-kcheck --synthetic` 与 `vx dense kcheck`） |
| **3-Lane 真实场景端到端 QA（`0 failed`）** | **178/178 全部通过**：Lane A Mock Linux+Windows（`39/39`）、Lane B 真机 V100（`48/48` Gemma 4 31B+Vision+DFlash2 与 `44/44` Qwen4-35B+DFlash2）、Lane C 真机 Windows 11 RTX 3060 WDDM（`47/47` Muse 30B+DFlash2） |
| **Codex PR 审查门禁 v2.1（`gpt-6.3-astra`）** | 各里程碑与最终发布 diff 全程有界审查（`max`/`high`，`-s read-only`）→ **`P0=0 / P1=0`** |
| **许可证与归属合规** | **MIT 许可证**（[LICENSE](LICENSE)）+ [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（`Morrowmake/fitq`、`sparkDash`、`VTQ`、`stb`、Hopper）+ 禁用许可证扫描 **0 命中** |

---

## 预量化配套模型库

<!-- XCEED_HF_MODELS_START -->
附带 SHA-256 校验与配套推测草稿模型的精选检查点托管于 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) —— 共 **178** 个（**178** 个已上线 · **0** 个上传中；完整四语目录：**[docs/MODELS.zh-CN.md](docs/MODELS.zh-CN.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[日本語](docs/MODELS.ja.md)**）：

| 模型家族 | 检查点数 | 量化格式 | 旗舰检查点（Standard 与 Uncensored） |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.zh-CN.md#1-nemochonk-flash-422b) | **6** (`6` 已上线) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **标准版**: **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)<br>**Uncensored**: [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) |
| [**Hy4.1-flash (220B)**](docs/MODELS.zh-CN.md#2-hy41-flash-220b) | **8** (`8` 已上线) | `Shared`, `VTQ 1.0` | **标准版**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.zh-CN.md#3-deepseek-v41-flash-1214) | **8** (`8` 已上线) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` | **共享 / Engram**: [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) · [Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)<br>**标准版**: [FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) · [FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) · [FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) · **Uncensored**: **[VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3)** |
| [**NemoChonk-Nano-95B**](docs/MODELS.zh-CN.md#4-nemochonk-nano-95b) | **18** (`18` 已上线) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **标准版**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)<br>**Uncensored**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.zh-CN.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` 已上线) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` | **标准版**: [FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) · [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) · **草稿模型**: [DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)<br>**Uncensored**: [FITQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [FITQ 4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) · [Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) |
| [**Qwen4-35B-A3B**](docs/MODELS.zh-CN.md#6-qwen4-35b-a3b) | **39** (`39` 已上线) | `XQ v4.0`, `FITQ 2.0`, `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` | **标准版**: [FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) · [FITQ-128 3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) · [FITQ-128 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · **草稿模型**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)<br>**Uncensored**: [FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw) · [FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw) · [FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.zh-CN.md#7-gemma-4-26b-a4b-moe) | **5** (`5` 已上线) | `FITQ 1.0` | **标准版**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) |
| [**通用 Dense 与 VLM**](docs/MODELS.zh-CN.md#8-universal-dense--vlm) | **65** (`65` 已上线) | `XQ v4.0`, `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` | **标准版**: [Muse-30B FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Muse-30B FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw) · [Muse-30B NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) · [Muse-30B VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [Gemma-4-31B NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [Gemma-4-12B NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [Llama-3.3-70B](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [Qwen3-32B](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)<br>**Uncensored**: [Muse-30B Unc FITQ2 12G](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full) · [Muse-30B Unc FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Muse-30B Unc NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) · [Gemma-4-31B Unc VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) · [Gemma-4-12B Unc NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) · [Llama-3.3-70B Unc](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) · [Qwen3-32B Unc](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) · [G4-MeroMero-v2-31B](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) |

- **完整 178 模型四语目录**：**[docs/MODELS.zh-CN.md](docs/MODELS.zh-CN.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[日本語](docs/MODELS.ja.md)** · 亦可通过 `vx pull --list` 拉取按显存匹配的预设。
- **双向自动同步**：运行 `python scripts/sync_hf_catalog.py --fetch-live --with-sizes --sync-github` 即可保持 GitHub 目录与 Hugging Face 模型卡实时同步。
<!-- XCEED_HF_MODELS_END -->

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| **[docs/RELEASE_NOTES_v1.2.2.zh-CN.md](docs/RELEASE_NOTES_v1.2.2.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.2.2.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.2.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.2.ja.md)** | `v1.2.2` 补丁发布说明：原生 Gemma 4 MoE FITQ 1.0 `.fitq` 服务（`VoltaXceed#83`，单卡与 TP+EP 全局 `amax` A8、`Int8Row` 词嵌入、V100 `42.78`/`56.81 tok/s` 实测）与 Mistral 5 `vtq_mod` 64 词元分页/混合 VRAM+RAM KV（`VoltaXceed#84`，`--kv-ram[=auto|0|1]`，256K/512K 释放 `+1.77 GB` 专家显存且 TTFT 较纯内存快 `2.86×`）、`163/163` 加固测试及 Codex `gpt-6.3-astra` 3 轮审查（`P0=0 · P1=0`） |
| **[docs/RELEASE_NOTES_v1.2.1.zh-CN.md](docs/RELEASE_NOTES_v1.2.1.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.2.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.1.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.1.ja.md)** | `v1.2.1` 补丁发布说明：端到端真实场景加固（服务/API/分词器/CLI、多槽位/多卡/Paged-KV/Hopper、128 位 `GgmlTypeBitset` 与 WDDM 防护，修复 12 项 P0 + 17 项 P1 + 7 项 Codex R1）、永久 CI/GPU 防回归门禁（`144/144` 加固测试、`0` UBSan UB、`39/39` E2E Lane A）及 Codex `gpt-6.3-astra` `# READY TO MERGE`（`P0=0 · P1=0`） |
| **[docs/RELEASE_NOTES_v1.2.0.zh-CN.md](docs/RELEASE_NOTES_v1.2.0.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.2.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.0.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.0.ja.md)** | `v1.2.0` 次版本发布说明：CUDA 12.5+ Green Contexts SM 分区（零 `libcuda` 静态链接，辅助核延迟 `p50 212.0×` / `p95 104.5×` 隔离）、`M=1` `ATXQ`/`VXQ` FFN 单次启动 Persistent Megakernel（`0 B` 溢出）、合入 `VoltaXceed` PR `#77` `CpuLane` 代际缓存（+2 项并发修复）及 6 项实机修复（`CUDAXceed #37`、`VoltaXceed #78–#82`） |
| **[docs/RELEASE_NOTES_v1.1.3.zh-CN.md](docs/RELEASE_NOTES_v1.1.3.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.1.3.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.3.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.3.ja.md)** | `v1.1.3` 补丁发布说明：V100·RTX 3060·H100 专用量化格式（`VXQ`/`ATXQ`/`TXQ`/`HXQ WGMMA+TMA`/`XQ-KV v2`/`FITQ 2.0 MoE`）物理屋顶线优化（`C=64` 最高 `6,137.5 tok/s`，`~5K` PF `3.76×`，`XQ-KV v2` `4.05×`–`5.56×`，`FITQ 2.0` `M=16/256` 最高 `3.19×`/`156.2 TOPS`，`0 B` 溢出） |
| **[docs/RELEASE_NOTES_v1.1.2.zh-CN.md](docs/RELEASE_NOTES_v1.1.2.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.1.2.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.2.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.2.ja.md)** | `v1.1.2` 补丁发布说明：Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理屋顶线饱和（PR `#34`，`C=128` `13,065 tok/s`）、FITQ 2.0 `plain8` Tensor Core 预填充（`#28`）、Paged KV 准入控制、`OpenAIServer` 高并发突发加固及 6 分片 CI 防 OOM 修复 |
| **[docs/RELEASE_NOTES_v1.1.1.zh-CN.md](docs/RELEASE_NOTES_v1.1.1.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.1.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.1.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.1.ja.md)** | `v1.1.1` 补丁发布说明：Hopper `sm_90a` Cycle 11b 与 `2× H200` 全显存 Cycle 2（`MXFP8` `667–701 TFLOPS`）、`DeepSeek-V4.1` 真多槽连续批处理（`M=B` 最高 16 槽）、`XQ v4.0`/`XQ-KV v2`、CUDA 13 自动探测及 `@USSUERNAME` PR（`#21`、`#24`） |
| **[docs/RELEASE_NOTES_v1.1.0.zh-CN.md](docs/RELEASE_NOTES_v1.1.0.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.1.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.0.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.0.ja.md)** | `v1.1.0` 次版本发布说明：原生 `FITQ 2.0`、Hopper `sm_90a` + 12 分支生态（`HopperXceed` / `HopperXceed-Dense`）、H100 Cycle 5 屋顶线、40-GPU Silicon Atlas Wave 1–4、Phase 1 屋顶线、7 项 RTX 3090 修复与 3 个社区 PR（`#16`、`#17`、`VoltaXceed#76`） |
| **[docs/RELEASE_NOTES_v1.0.1.zh-CN.md](docs/RELEASE_NOTES_v1.0.1.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.0.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.1.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.0.1.ja.md)** | `v1.0.1` 补丁发布说明：单一全架构 7-SM Linux CUDA 发行包（`499.99 MiB`）、Windows 四分包 zip、社区 GGUF 高速 GEMV、智能体服务加固与 7 个社区 PR 集成 |
| **[docs/RELEASE_NOTES_v1.0.0.zh-CN.md](docs/RELEASE_NOTES_v1.0.0.zh-CN.md)** · **[English](docs/RELEASE_NOTES_v1.0.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.0.ko.md)** · **[日本語](docs/RELEASE_NOTES_v1.0.0.ja.md)** | 完整 `v1.0.0` GA 发布说明、生态收敛汇总与 10 分支大版本升级映射 |
| **[docs/BENCHMARKS.zh-CN.md](docs/BENCHMARKS.zh-CN.md)** · **[English](docs/BENCHMARKS.md)** · **[한국어](docs/BENCHMARKS.ko.md)** · **[日本語](docs/BENCHMARKS.ja.md)** | 完整 14 平台（15 份主汇总档案）已验证 6 代架构物理基准测试表（含 `1× H100` Cycle 11b + 超大 MoE W5–W6、`2× H200` NV18 全显存 Cycle 2 与原生 `MXFP8` `667.0–700.8 TFLOPS`） |
| **[docs/ARCH_FORK_GUIDE.zh-CN.md](docs/ARCH_FORK_GUIDE.zh-CN.md)** · **[English](docs/ARCH_FORK_GUIDE.md)** · **[한국어](docs/ARCH_FORK_GUIDE.ko.md)** · **[日本語](docs/ARCH_FORK_GUIDE.ja.md)** | 双轴 `CX_ARCH_PACKS × CX_MODEL_SCOPE` 体系、全部 12 个分支配置及确定性 SSOT 导出机制 |
| **[docs/QUALITY_GUIDE.zh-CN.md](docs/QUALITY_GUIDE.zh-CN.md)** · **[English](docs/QUALITY_GUIDE.md)** · **[한국어](docs/QUALITY_GUIDE.ko.md)** · **[日本語](docs/QUALITY_GUIDE.ja.md)** | 外语混字防控、`--lang-guard`、`--ko-en-penalty` 及推荐采样配方 |
| **[docs/MODELS.zh-CN.md](docs/MODELS.zh-CN.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[日本語](docs/MODELS.ja.md)** | 全部 178 个 `karwin7664/*` Hugging Face 检查点（178 个已上线 + 0 个上传中）与引擎兼容性四语完整目录 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** · **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 执行管线、三层内存、精度模式、CLI 参数与 `VX_*` 环境变量 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | 完整变更日志（EN/KO/ZH-CN/JA）、贡献验证门禁与安全策略 |
| **[交互式配置中心](https://wjsghk7664.github.io/CUDAXceed/)** *(Web)* | 10 秒 GPU 配置生成器、快速显存适配检查、多架构实测基准及单一全架构 7-SM Linux（`< 500 MiB`）/ Windows 预编译下载指南 |
| **[XceedSimulator（在线应用）](https://karwin7664-xceed-simulator.static.hf.space)** · **[GitHub 仓库](https://github.com/wjsghk7664/XceedSimulator)** | 完整多架构实测校准物理模拟器（显存、带宽、多 GPU、多节点与扩散模型规划，四语界面） |

---

## 许可证

**MIT License** — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

配套 Hugging Face 权重检查点遵循各自上游模型许可证（随各模型仓库一同附带）。
