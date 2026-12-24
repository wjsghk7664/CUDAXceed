# CUDAXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#架构--模型支持矩阵"><img src="https://img.shields.io/badge/Version-v1.0.0-10B981.svg" alt="版本：v1.0.0" /></a>
  <a href="#架构--模型支持矩阵"><img src="https://img.shields.io/badge/GPUs-Pascal..Blackwell%20sm__61..sm__121a-76B900.svg" alt="支持 GPU: sm_61..sm_121a" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#xceed-生态系统中心辐射架构"><img src="https://img.shields.io/badge/Scope-MoE%2FHybrid%20%2B%20Universal%20Dense%2FVLM-0D9488.svg" alt="覆盖范围：MoE/混合架构 + 通用 Dense/VLM" /></a>
  <a href="#快速开始"><img src="https://img.shields.io/badge/Platforms-Linux%20x64%2FARM64%20%7C%20Windows%20x64-6366F1.svg" alt="支持平台：Linux x64/ARM64 | Windows x64" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="许可证：MIT" /></a>
</p>

<p align="center">
  <strong>面向整个 Xceed 生态的统一 C++20/CUDA 上游推理引擎 — 全面覆盖 NVIDIA Pascal (<code>sm_61</code>) 至 Blackwell (<code>sm_121a</code>) 全代际架构，通过单一标准 <code>vx</code> 工具套件同时驱动前沿 MoE/混合架构与通用 Dense/VLM 模型。</strong>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#架构--模型支持矩阵">支持矩阵</a> &nbsp;·&nbsp;
  <a href="#xceed-生态系统中心辐射架构">生态架构</a> &nbsp;·&nbsp;
  <a href="#统一引擎核心能力">核心能力</a> &nbsp;·&nbsp;
  <a href="#实测多架构基准测试">基准测试</a> &nbsp;·&nbsp;
  <a href="#预量化配套模型库">模型库</a> &nbsp;·&nbsp;
  <a href="#文档导览">文档导览</a>
</p>

---

**CUDAXceed** 是整个生态的核心上游枢纽（Canonical Hub），所有面向特定架构优化的 **`*Xceed`**（完整 MoE + Dense）与 **`*Xceed-Dense`**（仅 Dense/VLM）分支引擎均由此配置、构建，并将各代际的内核优化合回主干。

- **单一标准二进制套件（`vx`）**：
  - `vx`、`vx-serve`、`vx-prefill`、`vx-spec` 与 `vx-tier` 统一完成 **MoE/混合架构**（`qwen4exp`、`mistral5`、`gemma4`、`ds41`）的模型检查、显存规划、交互对话、在线服务与基准测试。
  - 同时自动路由 **通用 Dense/VLM** 模型（`Muse-Glimmer`、`Gemma 2/3/4 Dense`、`Llama 3/3.3`、`Qwen 2.5/3`、`Phi-3/4`、`EXAONE`、`Mistral`、`Command-R`）。
  - 轻量级 `*-Dense` 分支配置会排除所有 MoE 编译单元，并在生成 `vx` 的同时提供 `vxd` / `axd` / `adx` / `bxd` 兼容别名。
- **始终可运行的双层执行保障**：
  - 多架构内核包（`volta`、`ampere`、`ada`、`blackwell`）可编译进同一胖二进制（fat binary），并在运行时按检测到的 SM 版本动态派发。
  - 通用 `portable` CUDA 内核包可让尚未特化的模型开箱即用（`✅ 便携兼容`），直至对应分支的专属内核合回上游（`⭐ 原生特化`）。
- **零外部运行时框架依赖**：
  - 全自研 C++20/CUDA Tensor Core PTX/SASS 内核（`HMMA.884`、`m16n8k16`/`m16n8k32` `IMMA`、Ada 全速 `FP8 E4M3/128` QMMA、第五代 `mxf4nvf4` `NVFP4`）+ `VRAM ↔ RAM ↔ NVMe SSD` 三级卸载。
  - 支持无损投机解码（`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`Suffix 2.0`）以及生产级 OpenAI / Anthropic / Ollama HTTP 服务接口。

> [!NOTE]
> **范围边界**：视频扩散推理引擎（面向 Wan 2.1/2.2 的 **[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)**）刻意作为独立仓库维护在 LLM/VLM 核心之外。

---

## 快速开始

### 1. 构建

#### Linux（`x86_64`，CUDA 12.8/12.9 或 CUDA 13.x，GCC 13+ 或 Clang 17+）

```bash
# 统一全架构上游枢纽构建（自动启用当前 nvcc 支持的全部架构包：
# CUDA 12.8/12.9 覆盖含 Volta sm_70 在内的 sm_61..sm_121a；CUDA 13.x 覆盖 sm_75..sm_121a）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# 本地 GPU 快速开发构建（仅针对本机已连接的 GPU 编译）
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON -DVX_WERROR=ON
cmake --build build-native -j

# 构建任意特化分支配置（或输出 vx + vxd/axd/adx/bxd 的轻量级纯 Dense 配置）
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-dense -j

# 纯主机端构建与完整单元测试套件（27/27 CTest，无需 GPU）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure

# 从 CUDAXceed 单一真相源（SSOT）确定性导出轻量级（~148 文件）*-Dense 或特化 MoE 分支
python scripts/export_fork.py --target voltaxceed-dense --dest ../VoltaXceed-Dense --sync-existing
```

#### NVIDIA DGX Spark（`aarch64` / ARM64，GB10 `sm_121a` 128 GB 统一内存，CUDA 12.9+）

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real -DVX_WERROR=ON
cmake --build build-spark -j
```

#### Windows（`x64`，Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 或 13.x）

```powershell
# 在“x64 Native Tools Command Prompt for VS 2022”中运行（确保 PATH 中包含 nvcc）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real" -DVX_WERROR=ON
cmake --build build-cuda --parallel 8

# 纯主机端单元测试（19/19 CTest）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker（Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 多架构）

```bash
docker build -t cudaxceed:latest .
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080
```

### 2. 验证支持矩阵、内核与提示词完整性

```bash
# 打印当前二进制编译的“架构 x 模型”支持矩阵（加 --live 查看逐 GPU 路由，或使用 --json - 输出 JSON）
./build-cuda/vx arch-matrix --live

# 合成 GPU 内核自检（MoE/核心 + 通用 Dense/VLM — 预期 0 失败）
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# 校验标准 sparkDash / sparkDash-KO 提示词集哈希（72/72 文件）
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. 使用 `vx` 拉取并运行任意模型家族

#### A. MoE 与混合架构模型（`Qwen4-35B`、`Qwen3.8-Flash-Next 125.7B`、`Mistral 5 95B`、`Gemma 4 26B-A4B`）

```bash
# 列出适配当前 GPU 显存的预设，并拉取 Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 草稿模型
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# 探测本机 GPU 并查看显存/卸载规划及生效的执行层级
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# 交互式对话（严格无损贪心解码）
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama 兼容服务（自动选择纯 PCIe / NVLink TP+EP + 零拷贝 DFlash2）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 纯预填充（Pure Prefill）基准测试（与 TTFT 分离，f16 KV；启用高吞吐预填充内核）
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# 可选：显式启用/禁用特定内核示例（如 HOBBIT 混合精度，或禁用 dense2）
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. 通用 Dense 与 VLM 模型（`Muse-Glimmer-30B`、`Gemma 4 12B/31B`、`Qwen3-32B`、`Llama-3.3-70B`）

`vx inspect`、`vx plan` 与 `vx serve` 会自动识别 Dense 格式的 `.fitq` 与 `.gguf` 模型，并将其无缝路由至内置的 `DenseBackend`。

如需使用 `bench-serve`、`quantize`、`vision-check` 等 Dense 专属工具，可直接调用 `vx dense <subcmd>`：

```bash
# 自动路由的统一 OpenAI 服务（支持 .fitq、FITQ-128、VTQ 1.0、Blackwell NVFP4 及标准 GGUF）
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# 专用 Dense CLI：支持连续批处理、4-bit FP4-KV、视觉 VLM 与多 GPU
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080
```

#### C. `DeepSeek-V4.1-Flash`（`ds41` CED MoE + Engram + DSpark）

```bash
# 支持零转换直读 HuggingFace 原始 SafeTensors 目录、VTQ GGUF v3 或 .vxds 分片
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080

# 可选：分布式辅助计算工作节点（RDMA / TCP）
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

```powershell
# Windows PowerShell 服务启动示例
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve `
  .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## 架构 × 模型支持矩阵

随时可运行 **`vx arch-matrix`**（或 `vx arch-matrix --json -`）查询本地二进制实际编译包含的支持矩阵：

| 模型家族（代表模型） | Volta（`sm_70`：V100 / Titan V） | Ampere（`sm_80/86`：A100 / CMP 170HX / RTX 30） | Blackwell（`sm_100a/120a/121a`：RTX 50 / PRO 6000 / DGX Spark） | Turing · Ada · Hopper（`sm_75/89/90a`） |
| :--- | :--- | :--- | :--- | :--- |
| **通用 Dense 与 VLM**<br>*（Muse-Glimmer-30B、Gemma 2/3/4 12B·31B、Llama 3/3.3 70B、Qwen 2.5/3 32B、Phi-3/4、EXAONE）* | ⭐ **原生特化**<br>`VTQ 1.0` `HMMA.884`、`TP=2`、50L 视觉 | ⭐ **原生特化**<br>`FITQ 1.0` 与 `FITQ-128` `IMMA`、三路混合、批处理 `DFlash-2` | ⭐ **原生特化**<br>第 5 代 `NVFP4`（`mxf4nvf4`）、`W4A4`/`MXFP8`、ARM64 UMA | ✅ **便携兼容**<br>通用 GGUF 与反量化 TC/SIMT |
| **`qwen4exp` MoE**<br>*（Qwen4-35B-A3B、Qwen3.8-Flash-Next 125.7B）* | ⭐ **原生特化**<br>`VTQ 1.0` `HMMA.884`、三级卸载、`DFlash2`/`MTP` | ⭐ **原生特化**<br>`FITQ-128` `IMMA`、PCIe/NVLink `TP+EP`、`1×RAM mmap` | ✅ **便携兼容**<br>🔜 *将陆续推进 `BlackwellXceed` `NVFP4` MoE 支持* | ✅ **便携兼容**<br>通用 TC / `__dp4a` 回退 |
| **`mistral5` Latent MoE**<br>*（NemoChonk-Nano-95B-A7B-Preview）* | ⭐ **原生特化**<br>`VTQ 1.0` `HMMA.884`、非对称 `TP(N)+EP(N+K)` | ⭐ **原生特化**<br>`FITQ 1.0` `128×128 IMMA`、`LL128-F16` 主机环形通信 | ✅ **便携兼容**<br>🔜 *将陆续推进 `BlackwellXceed` `NVFP4` 支持* | ✅ **便携兼容**<br>通用 FP16/反量化回退 |
| **`gemma4` MoE**<br>*（Gemma 4 26B-A4B-it + DFlash B=16）* | ✅ **便携兼容**<br>🔜 *将陆续推进 `VoltaXceed` `VTQ` 支持* | ⭐ **原生特化**<br>原生 `sm_80/86` SWA+全局 `K==V` + `DFlash B=16` | ✅ **便携兼容**<br>🔜 *将陆续推进 `BlackwellXceed` `NVFP4` 支持* | ✅ **便携兼容**<br>通用 FP16/反量化回退 |
| **`ds41` CED MoE + Engram**<br>*（DeepSeek-V4.1-Flash + DSpark）* | ⭐ **原生特化**<br>`HMMA.884` Reg-FP8/MXFP4、零串行多 GPU | ✅ **便携兼容**<br>🔜 *将陆续推进 `AmpereXceed` `IMMA`/FP4 支持* | ✅ **便携兼容**<br>🔜 *将陆续推进 `BlackwellXceed` 原生 `MXFP4` 支持* | ✅ **便携兼容**<br>通用 CUDA 回退 |

- **⭐ `原生特化`（`native_specialized`）**：
  - 专属 Tensor Core PTX/SASS 内核（Volta `HMMA.884`、Ampere `m16n8k16`/`m16n8k32` `IMMA` + `cp.async`、Blackwell 第 5 代 `kind::mxf4nvf4` `NVFP4`）。
  - 搭配与硬件深度匹配的专用编解码格式（`VTQ 1.0` / `FITQ 1.0` / `FITQ-128` / `NVFP4`）。
- **✅ `便携兼容`（`portable_compat`）**：
  - 通过 `src/arch/portable/` 通用 CUDA 内核与 warp-shuffle 回退实现开箱即用（`vx inspect`、`vx plan`、`vx chat`、`vx serve`、`vx bench`）。
  - 专属 SM 特化内核将按各分支节奏逐步落地并合回上游；启动日志与 `vx plan --notice` 均会透明报告当前生效的执行层级。

---

## Xceed 生态系统：中心辐射架构

所有特化分支均直接基于本上游源码树，通过两个正交的 CMake 配置轴完成构建：**`CX_ARCH_PACKS`**（微架构内核包）× **`CX_MODEL_SCOPE`**（`all` 与 `dense`）。

只需指定 `-DCX_FORK_PROFILE=<name>` 或编写 5 行 `fork/profile.cmake` 即可切换任意分支配置；各分支的内核优化可直接无冲突地合回 `src/arch/<pack>/`。

```mermaid
flowchart TD
  HUB["CUDAXceed — 上游核心枢纽\nsm_61..sm_121a · MoE/混合架构 + Dense/VLM\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["完整 MoE + Dense 分支配置 (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · VTQ 1.0 · HMMA.884"]
    AX["AmpereXceed\nsm_80/86 · FITQ · IMMA"]
    BX["BlackwellXceed 配置\nsm_100a/120a/121a · NVFP4"]
  end

  subgraph DENSE["轻量级 Dense/VLM 分支配置 (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vx + vxd)\nsm_70 · VTQ 1.0 · 50L VLM"]
    AXD["AmpereXceed-Dense (vx + axd)\nsm_80/86 · FITQ 1.0 · 三路混合"]
    BXD["BlackwellXceed-Dense (vx + bxd)\nsm_120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["配套量化与调优工具链"]
    T1["VTQ · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & AX & BX
  HUB --> VXD & AXD & BXD
  VX -. "内核合回主干" .-> HUB
  AX -. "内核合回主干" .-> HUB
  BX -. "内核合回主干" .-> HUB
  VXD & AXD & BXD -. "src/dense/ 同步" .-> HUB
  T1 --- HUB
```

### 生态仓库与内置分支配置

| 项目 / 分支配置 | 公开仓库 | 目标 GPU 架构 | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | 生成的二进制文件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *（默认枢纽）* | [`wjsghk7664/CUDAXceed`](https://github.com/wjsghk7664/CUDAXceed) | 全部 nvcc 支持的 SM（`sm_61..sm_121a`） | `all` *（自动过滤）* | `all` *（MoE + Dense）* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **`voltaxceed`** | [`wjsghk7664/VoltaXceed`](https://github.com/wjsghk7664/VoltaXceed) | Volta `sm_70` *（V100 / Titan V，CUDA 12.8–12.9）* | `volta;portable` | `all` | `vx` *（+ 全套件）* |
| **`amperexceed`** | [`wjsghk7664/AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed) | Ampere `sm_80;sm_86` *（A100 / CMP 170HX / RTX 30）* | `ampere;portable` | `all` | `vx` *（+ 全套件）* |
| **`blackwellxceed`** | 内置配置（`-DCX_FORK_PROFILE=blackwellxceed`） | Blackwell `sm_100a;sm_120a;sm_121a` *（B200 / RTX 50 / Spark）* | `blackwell;ampere;portable` | `all` | `vx` *（+ 全套件）* |
| **`voltaxceed-dense`** | [`wjsghk7664/VoltaXceed-Dense`](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta `sm_70` *（仅 Dense/VLM）* | `volta;portable` | `dense` *（无 MoE 编译单元）* | `vx` + `vxd` 别名 |
| **`amperexceed-dense`** | [`wjsghk7664/AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere `sm_80;sm_86` *（仅 Dense/VLM）* | `ampere;portable` | `dense` *（无 MoE 编译单元）* | `vx` + `axd` 别名 |
| **`blackwellxceed-dense`** | [`wjsghk7664/BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell `sm_120a;sm_121a` *（仅 Dense/VLM）* | `blackwell;ampere;portable` | `dense` *（无 MoE 编译单元）* | `vx` + `bxd` 别名 |

**配套工具链**：

- [`VTQ`](https://github.com/wjsghk7664/VTQ)（Volta Quadpair 编解码器与编码工具） · [`fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta)（`FITQ 1.0` `.fitq` 量化工具）
- [`fitq-engram-assembler`](https://github.com/wjsghk7664/fitq-engram-assembler)（Engram 表组装工具） · [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor)（V100 频率/TDP 调优工具）
- [`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion) *（独立视频扩散推理引擎）*

---

## 统一引擎核心能力

| 核心支柱 | 内置能力概览 |
| :--- | :--- |
| **44+ 权重格式与原生编解码器** | Volta `VTQ 1.0`、官方 `FITQ 1.0`、`FITQ-128`、Blackwell `NVFP4`/`MXFP4`/`MXFP8`、`NL3`/`NL4`、30+ 种 GGUF、原始 SafeTensors |
| **无损投机解码与生成质量** | 默认无损（`--mode default`）、`DFlash`/`DFlash-2`/`DMTP`/`MTP`/`DSpark`/`Suffix 2.0`、语法跳步前推、`--lang-guard` |
| **三级内存、KV 缓存与多 GPU** | `VRAM ↔ RAM ↔ NVMe`、三路混合、1× `mmap`、PCIe/NVLink `TP+EP`/`PP`/`Hybrid`、7 种 KV 模式、分页 FP4 KV、`HiCache` |
| **生产级服务与多模态 VLM** | OpenAI / Anthropic / Ollama / Prometheus API、32 槽位批处理、27L/50L 视觉、运行时 LoRA、在线热切换 |

- **44+ 权重格式与原生编解码器**：
  - **Volta `VTQ 1.0`**（`VTQ_T2..T5`，GGML `64..69`）、**官方 `FITQ 1.0`**（`.fitq` 零重排）、**`FITQ-128`**（`58..63`）以及 **`NL3`/`NL4`**。
  - **Blackwell 第 5 代 `NVFP4`（`mxf4nvf4`）/ `MXFP4` / `MXFP8`**、**30+ 种标准 GGUF K/IQ 量化格式**（`Q2_K`..`Q8_0`、`IQ1_S`..`IQ4_XS`、`F16`、`BF16`、`F32`）。
  - 针对 `ds41` 的 **零转换直读 HuggingFace 原始 SafeTensors** 与 `.vxds` 分片。
- **无损投机解码与生成质量**：
  - **默认 100% 无损**（`--mode default`，`relax=0.0`），内置 **`DFlash` / `DFlash-2`（`B=16`）**、**`DMTP`（`B=16`）**、**原生 `MTP`** 与 **`DSpark`（`ds41`）**。
  - **Suffix Decoding 2.0**（`0 MB` 草稿模型显存占用）与 **无损语法跳步前推（Grammar Jump-Forward）**（受约束 JSON 提速 `+22–24%`）。
  - 可选 5 域自适应松弛模式（`--mode fast`）、提示词感知的 **`--lang-guard`**（`auto`/`auto-en`/`auto-ko-only`）、**`--ko-en-penalty`**、`Top-N-Sigma`、`XTC` 与 `DRY`。
- **三级内存、KV 缓存与多 GPU**：
  - **三级动态显存调度（3-Tier Moving Market）**（`VRAM ↔ 锁页/mmap RAM ↔ NVMe SSD`）以及 **三路 Dense 混合执行**（`静态 VRAM || 异步 PCIe DMA || 多 NUMA AVX2`）。
  - **1× 内存零拷贝 `mmap` 卸载（`VX_MMAP_OFFLOAD=auto`）** 与持久化重排量化缓存（**`VX_RQ_CACHE=1`**）。
  - 多 GPU 并行：**纯 PCIe 与 NVLink `TP+EP`**、**非对称 `TP(N)+EP(N+K)`**、**`PP`** 以及 **`Hybrid`**。
  - KV 缓存：**7 种 KV 模式**（`f32`/`f16`/`k32`/`k16v8`/`i8`/`k8v4`/`q4+1-bit QJL`）、**动态分页 Radix KV + 4-bit `NVFP4+FWHT-32` KV**，以及 **`HiCache` L2 RAM / L3 NVMe**。
- **生产级服务与多模态 VLM**：
  - **OpenAI**（`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/models`、`/v1/lora`、`/v1/models/swap`）与 **Anthropic**（`/v1/messages`、`/count_tokens`）。
  - **Ollama**（`/api/chat`、`/api/generate`、`/api/tags`）与 **Prometheus**（`/metrics`）。
  - **32 槽位连续批处理**、**多模态视觉**（`27L` Gemma 4 SigLIP、`50L` Muse Vision、`mmproj`）、**运行时 LoRA** 与 **在线热切换**。
  - 原生兼容 Qwen、Mistral Tekken v15、Gemma 4 与 DeepSeek 的思维链推理和工具调用方言。

---

## 异构多 GPU 执行（同代与跨代混插）

CUDAXceed 原生支持 **混插多卡平台**，绝不将更新或更快的显卡降级到最低公分母架构：

- **支持的混插多卡组合**：
  - **同代混插**：`RTX 3090 + RTX 3060`、`A100 + RTX 3090`、`V100 32 GB + 16 GB`。
  - **跨代混插**：`RTX 5090 sm_120a + RTX 3090 sm_86`、`A100 sm_80 + V100 sm_70`、`RTX 4090 + RTX 3060`。
- **逐 GPU 独立最优路由（`RankRoute` + `PerDeviceOnce`）**：
  - 每张 GPU 各自独立解析已编译的最优架构包（`blackwell` / `ampere` / `volta` / `portable`）、Tensor Core MMA 路径与 `cp.async` 流水级深度。
  - 按 SM 独立配置 opt-in 共享内存上限（`sm_80` `164 KB`、`sm_86` `100 KB`、`sm_120a` `99 KB`、`sm_70` `96 KB`），杜绝跨设备共享静态缓存（通过 CI 规则 `vx-no-global-cuda-static` 强制校验）。
- **四种异构执行拓扑（`--gpu-mode` / `--parallel` + `--gpu-share`）**：
  - **`peer`（主卡 + 对等专家缓存层）**：将 Dense 层、KV 缓存、LM Head、`DFlash2` 草稿模型及最热门的 MoE 专家常驻主 GPU。
    - 将副卡 `100%` 显存专用于温热专家缓存并支持零命中跳过 —— 在强非对称混插组合（如 `RTX 5090 + RTX 3060`、`A100 + T4`）下自动选用。
  - **`tp_ep`（非对称 EP + TP）**：按各卡扣除 Dense 层后的剩余显存与算力比例“注水式”分配 MoE 专家（或通过 `--gpu-share 70:30` / `VX_GPU_SHARE` 指定比例）。
    - 在常规 `50/50` 均分会导致小卡爆显存的非对称组合（如 `24 GB + 12 GB`）上实现 `100%` 显存常驻。
  - **`pp` / `split`（异构流水线并行）**：独立设置逐卡显存预算，并通过两阶段 `VRAM × BW` 动态规划平衡各层延迟，经由可移植锁页异步中转缓冲区通信。
    - 示例（`Llama-3.3-70B`）：`RTX 5090` 负责 55L @ `12.2 ms` + `RTX 3090` 负责 25L @ `12.3 ms`。
  - **`hybrid`**：将 PCIe 前置阶段与 NVLink `TP+EP` 集群岛组合运行（如 `RTX 3090 PCIe + 2× V100 NVLink`）。
- **跨架构与 IOMMU 安全互联（`PeerLinkPolicy`）**：
  - 仅对经验证支持原生原子操作的同架构 NVLink 互联组启用直接 BAR1 P2P。
  - 跨架构及受 PCIe IOMMU 隔离的设备对统一经由零同步映射主机环形缓冲区传输，并采用安全 IEEE `FP16`/`FP32` 线协议类型。

```bash
# 查看各 GPU 实时独立的架构包路由与两两设备互联策略
./build-cuda/vx arch-matrix --live

# 针对任意预设显卡组合演练异构 Dense 规划（即使在纯 CPU 主机上也可运行）
./build-cuda/vx dense plan --preset llama3-70b --card rtx5090-32g,rtx3090-24g --ctx 8192 --drafter-mib 0

# 在混插平台上部署 MoE 服务（自动选择 Peer / 非对称 TP+EP / Hybrid / PP，或强制指定模式与比例）
./build-cuda/vx serve /path/to/model.gguf --stages 0,1 --gpu-mode peer --gpu-share 75:25 --port 8080

# 在异构多 GPU 上以显式负载比例部署通用 Dense 服务
./build-cuda/vx dense serve --model /path/to/model.fitq --devices 0,1 --gpu-share 70:30 --port 8080
```

---

## 实测多架构基准测试

所有解码成绩均在满血 TDP 物理硬件上使用标准化 **`sparkDash`（EN）+ `sparkDash-KO`** 套件实测得出（[`benchmarks/prompts/`](benchmarks/prompts/README.md)）。

- **解码（Decode）**：除明确标注松弛（relaxed）模式外，均以**排除预热后的 3 次取最佳（Best-of-3）**报告，并通过 **`100%` 无损校验**（`--no-relax`，`invariance_mismatches = 0`）。
- **纯预填充（Pure Prefill）**：使用 `vx-prefill` 与 TTFT 分离独立实测。

### 跨架构旗舰实测亮点（一览）

| 架构与硬件 | 模型与编解码格式 | 无损解码（`T=0.0`） | `T=0.7` / 多用户亮点 | 纯预填充（`4K / 16K / 32K`） |
| :--- | :--- | ---: | :--- | ---: |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Muse-Glimmer-1.5-30B`<br>*纯 `NVFP4`（`14.61 GiB`）* | **`1,034.5 tok/s`**<br>*（`DFlash-2` 无损）* | `DGX Spark GB10`（`sm_121a`）：**`172.6 tok/s`** | 全显存第 5 代 `NVFP4` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Gemma 4 31B Dense`<br>*纯 `NVFP4`（`16.10 GiB`）* | **`776.3 tok/s`**<br>*（`DFlash` 无损，`256K`）* | `16GB` `Win16G`：**`261.0`** · `12GB` `Win12G`：**`228.4 tok/s`** | 全显存第 5 代 `NVFP4` |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw`（`DFlash2`/`DMTP`）* | **`799.8 tok/s`**<br>*（`E[τ]=9.85`，1× `697.1`）* | `C=8` **`1,314 tok/s`** · `T=0.7` 代码 **`698.3 tok/s`** | **`18,237 / 18,952 / 18,809`** |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen3.8-Flash-Next 125.7B`<br>*`FITQ-4.2bpw`（`DFlash2`）* | **`552.5 tok/s`**<br>*（`E[τ]=13.5`，1× `453.7`）* | `C=8` **`819.6 tok/s`** · `T=0.7` 代码 **`475.6 tok/s`** | **`10,421 / 11,888 / 11,811`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw`（`100%` VRAM）* | **`639.3 tok/s`**<br>*（KO Struct，EN `636.6`）* | `C=8` **`905.6`** *（重叠 `1,074.8`）* · `T=0.7` **`526.3 tok/s`** | **`8,947 / 7,957 / 7,674`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Muse-Glimmer-1.5-30B`<br>*官方 `FITQ 1.0`（`4.5bpw`）* | **`527.6 tok/s`**<br>*（EN，KO `525.4`，AR `45.6`）* | **`C=16` `1,305.3` E2E / `1,929.7` 纯解码**（`16/16` 一致性） | **`2,527 / 2,376 / 2,223`** |
| **Ampere `sm_86`**<br>`2× RTX 3090 24GB` *（PCIe）* | `Mistral 5 95B`<br>*官方 `FITQ 1.0`（`4.0bpw`）* | **`222.8 tok/s`**<br>*（10 提示词均值 `162.5`）* | `T=0.7` 10 提示词均值 **`140.7 tok/s`** *（无 NVLink）* | **`4,248 / 4,112 / 3,649`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *（Win）* | `Qwen4-35B`（`4.2bpw`）与<br>`Muse-30B`（`4.5bpw` 混合） | **`256.3 tok/s`** *（MoE）*<br>**`80.7 tok/s`** *（30B Dense）* | `C=8`（`2.2bpw` MoE）：12 GB 显存跑出 **`1,032.3 tok/s`**！ | **`2,843 / 2,658`** *（MoE）*<br>**`535–599`** *（30B Dense）* |
| **Volta `sm_70`**<br>`4× V100-16GB NVL2` *（出厂默认）* | `Qwen4-35B-A3B`<br>*`VTQ 1.0`（`5.1bpw`）* | **`742.0 tok/s`**<br>*（`E[τ]=9.33`，1× `391.6`）* | `6× V100` `4+2`（300W TDP 调优）：**`886.3`** 无损 / **`1,002.3`** 松弛 | **`14,531 / 13,756 / 13,525`** |
| **Volta `sm_70`**<br>`4× / 6× V100-16GB` *（出厂默认）* | `Flash-Next 120B`（`3.4bpw`）与<br>`Mistral 5 95B`（`5.1bpw`） | **`405.1 tok/s`** *（120B）*<br>**`267.8 tok/s`** *（95B 6×）* | `T=0.7` **`382.6`** *（120B）* · **`223.0`** *（95B 5× 非对称）* | **`6,702 / 6,534 / 6,178`**<br>**`5,242 / 4,827 / 4,603`** |
| **Volta `sm_70`**<br>`1× / 2× V100-16GB` *（出厂默认）* | `Muse-30B`（`4.1bpw`）· `Gemma 4`<br>`12B`/`31B` · `Llama-3.3-70B` | **`362.9`** *（1× Muse）*<br>**`482`** *（2× NVL TP=2）* | `2×` 批处理 **`962`** · `Gemma 12B` **`490.6`** · `31B` **`247.7`** · `70B` **`63.4`** | 原生 `VTQ` `HMMA.884` |

<details>
<summary><b>深度实测 1 — Ampere（<code>sm_80</code> A100 · <code>sm_86</code> RTX 3090 与 RTX 3060）详细数据表</b></summary>

#### A. NVIDIA A100-SXM4-80GB（`1×` 与 `2× NVLink 3.0`，全 HBM）

| 模型与编解码格式 | 工作负载（`sparkDash EN / KO`） | `2× NVLink`（`4.2` / `5.1bpw`） | `1× A100 80GB`（`4.2` / `5.1bpw`） |
| :--- | :--- | ---: | ---: |
| **`Qwen4-35B-A3B`**（`FITQ-128`） | EN / KO Struct（`T=0.0`，无损） | **799.8** / **796.0 tok/s** | **697.1** / 667.1 tok/s |
| **`Qwen4-35B-A3B`**（`FITQ-128`） | EN / KO Code（`T=0.0`，无损） | **788.2** / **764.9 tok/s** | **710.2** / 641.1 tok/s |
| **`Qwen4-35B-A3B`**（`DMTP B=16`） | EN Code / EN Prose（`T=0.7`，无损） | **698.3** / **370.8 tok/s** | **590.9** / **305.6 tok/s** |
| **`Qwen4-35B-A3B`**（`FITQ-128`） | 多用户 `C8` Struct（8 并发用户） | **1,314 / 1,275 tok/s** | **946.9 / 913.2 tok/s** |
| **`Qwen4-35B-A3B`**（`vx-prefill`） | 纯预填充 `4K / 16K / 32K`（`pf_hi,pf_far`） | **18,237 / 18,952 / 18,809** | **13,247 / 14,028 / 14,176** |
| **`Flash-Next 125.7B`**（`FITQ-128`） | EN / KO Struct（`T=0.0`，无损） | 530.1 / **552.5 tok/s** | 429.1 / **453.7 tok/s** |
| **`Flash-Next 125.7B`**（`FITQ-128`） | 多用户 `C8` Struct（8 并发用户） | **819.6 / 782.8 tok/s** | **531.0 tok/s** *（4.2bpw）* |
| **`Flash-Next 125.7B`**（`vx-prefill`） | 纯预填充 `4K / 16K / 32K`（`4.2bpw`） | **10,421 / 11,888 / 11,811** | **7,106 / 8,261 / 8,361** |

#### B. 消费级与工作站 Ampere（`1× / 2× RTX 3090 24GB` 与 `1× RTX 3060 12GB` Windows WDDM）

- **`1× RTX 3090 24GB` — `Qwen4-35B-A3B FITQ-4.2bpw`（`100%` VRAM，严格无损）**：
  - `T=0.0` 解码：EN/KO Struct **`636.6 / 639.3`**、EN/KO Code **`493.6 / 605.0`**、EN/KO Prose **`222.9 / 230.8`**、自由/受约束 JSON **`393.2 / 370.2 tok/s`**。
  - `T=0.7` 与批处理：DMTP EN/KO Code **`462.3 / 526.3 tok/s`** · `C=8` 多用户 **`905.55 tok/s`** *（重叠 `1,074.83`）*。
  - `v0.5.1` IMMA 纯预填充（`F16 KV`）：`4K/16K/32K` **`8,947.0 / 7,957.1 / 7,674.1 tok/s`**。
- **`1× RTX 3090 24GB` — `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw`（`15.70 GiB` 全显存，通用 Dense）**：
  - `C=1` 无损 `DFlash-2`：**`527.56` EN / `525.42` KO tok/s** · 纯自回归 AR **`45.62 tok/s`**（`85.9%` DRAM 带宽屋顶线）。
  - 连续批处理 `C=16`：**`1,305.26 tok/s` 端到端 / `1,929.65 tok/s` 纯解码**（`parity=16/16`）。
  - 4-bit `NVFP4+FWHT-32` 分页 Radix KV（16K 下占用 `243.1 MiB`）：`C=8` **`716.98 tok/s`** · 纯预填充 `4K/16K/32K` **`2,527.2 / 2,375.8 / 2,223.2 tok/s`**。
- **`2×` / `1× RTX 3090` — `Mistral 5 95B FITQ 1.0 4.0bpw`（纯 PCIe `TP+EP`，零 NVLink）**：
  - `2×` 纯预填充 `4K/16K/32K`：**`4,247.5 / 4,111.9 / 3,649.3 tok/s`**。
  - `2×` 无损 MTP：`T=0.0` 10 提示词均值 **`162.5 tok/s`**（峰值 **`222.8`** EN / **`211.0`** KO Struct，`E[τ]=5.08`）；`T=0.7` 均值 **`140.7 tok/s`**。
  - `1×`（40% VRAM + AVX2）：`4K/16K/32K` **`3,143.0 / 3,092.9 / 2,979.7 tok/s`** · MTP `T=0.0` 峰值 **`176.4 tok/s`**。
- **`1× RTX 3060 12GB`（Windows WDDM 卸载，严格无损）**：
  - `Qwen4-35B FITQ-4.2bpw`（`T=0.0`）：EN/KO Struct **`255.0 / 256.3`**、Code **`157.8 / 218.7`**、Prose **`99.8 / 83.5`**、受约束 JSON **`151.6 / 167.0 tok/s`**。
  - `Qwen4-35B`（`T=0.7` / 预填充 / 批处理）：单用户 KO Prose `T=0.7` **`70–84 tok/s`** · `4K/16K` **`2,843.1 / 2,658.4`** · `C=8`（`FITQ-2.2bpw`）**`1,032.3 tok/s`**。
  - `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw`（27.85B Dense 三路混合）：**`80.68` EN / `78.76` KO tok/s** 无损 `DFlash-2`。
    - 纯自回归 AR **`11.39–12.72 tok/s`** · `4K–32K` 预填充 **`534.6–598.8 tok/s`**。

</details>

<details>
<summary><b>深度实测 2 — Volta（<code>sm_70</code> Tesla V100-SXM2 / PCIe 16–32GB）详细数据表</b></summary>

#### A. 六种标准纯出厂默频 `qwen4exp` 拓扑（`300 W` / `250 W` 默认频率，`ECC DBE = 0`）

| 模型（`VTQ 1.0`） | V100 拓扑（出厂默认） | 并行策略与草稿模型 | 无损 `T=0.0`（`峰值` · `Code` · `E[τ]`） | 无损 `T=0.7`（`峰值` · `Code`） | 纯预填充 `4K / 16K / 32K` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B`**（`5.1bpw`） | `1× V100-16GB` *（PCIe+RAM）* | 单卡 `VR` + AVX2 `i8`，`DFlash2` | **`391.55`**（`291.82`，`7.97`） | **`351.90`**（`229.02`） | **`4,246.9 / 4,720.6 / 4,450.8`** |
| **`Qwen4-35B`**（`5.1bpw`） | `2× V100-16GB` *（纯 PCIe）* | `TP-EP-2`（`0` miss，`DFlash2`） | **`530.83`**（`529.51`，`9.11`） | **`470.52`**（`389.19`） | **`5,622.7 / 5,574.7 / 5,564.3`** |
| **`Qwen4-35B`**（`5.1bpw`） | `4× V100-16GB` *（NVLink 2.0）* | `TP-EP-4`（`0` miss，`DFlash2`） | **`742.02`**（`742.02`，`9.33`） | **`662.74`**（`607.96`） | **`14,530.9 / 13,755.8 / 13,525.0`** |
| **`Flash-Next 120B`**（`3.4bpw`） | `1× V100-16GB` *（PCIe+RAM）* | 单卡 `VR` + AVX2 `i8`，`mtp.vxd` | **`178.02`**（`115.50`，`7.97`） | **`168.15`**（`103.15`） | **`1,147.9 / 1,914.8 / 1,876.5`** |
| **`Flash-Next 120B`**（`3.4bpw`） | `2× V100-16GB` *（纯 PCIe）* | `PP-2` + AVX2 `i8`，`mtp.vxd` | **`271.43`**（`179.42`，`7.15`） | **`248.68`**（`188.55`） | **`1,503.0 / 2,541.3 / 2,755.2`** |
| **`Flash-Next 120B`**（`3.4bpw`） | `4× V100-16GB` *（NVLink 2.0）* | `TP-EP-4`（`0` miss，`mtp.vxd`） | **`405.07`**（`344.93`，`7.50`） | **`382.58`**（`346.52`） | **`6,702.4 / 6,533.6 / 6,178.0`** |

- **`6× V100-SXM2-16GB`（`4+2` 双草稿模型展示，`Qwen4-35B VTQ-5.1bpw`）**：
  - 纯出厂默频可达 **`748.34 tok/s`** 严格无损（松弛模式 `797.67`）。
  - 在出厂 `300 W` TDP 范围内调频（`volta-doctor`）：**`886.28 tok/s`** 严格无损（`T=0.7` 下 `804.50`），松弛模式 **`1,002.26 tok/s`**（`E[τ]=11.59`，`4K` 预填充 **`10,148.6 tok/s`**）。
- **`Mistral 5 95B`（`VTQ 1.0`，出厂默频 V100）**：
  - 无损 MTP：`1×` **`101.85`** · `2× PCIe` **`163.86`** · `4× NVL2` **`263.95`** · `6× Hybrid Asym TP4-NVL+EP6`（`5.1bpw`）**`267.79 tok/s`**。
  - 纯预填充（`4.2bpw`）：`4K/16K/32K` **`5,242.3 / 4,827.3 / 4,602.9 tok/s`**。
- **V100 通用 Dense `VTQ 1.0`（无损 `T=0.0`）**：
  - `Muse-Glimmer-30B 4.1bpw`：**`362.9 tok/s`**（`1× 16GB`，`0%` 卸载） · **`482` 单流 / `962` 批处理 tok/s**（`2× NVL TP=2`）。
  - `Gemma 4 12B` **`434.1–490.6 tok/s`** · `Gemma 4 31B` **`236.1–247.7 tok/s`**（`1× 16GB`） · `Qwen3-32B` **`184.4–221.8 tok/s`**。
  - `Llama-3.3-70B VTQ_T3`（`1× V100 32GB`，`0%` 溢出）：**`63.36 tok/s`**（`T=0.7` EN Code **`48.50 tok/s`**）。

</details>

<details>
<summary><b>深度实测 3 — Blackwell（<code>sm_120a</code> RTX 50 系列与 <code>sm_121a</code> DGX Spark ARM64）Dense/VLM 亮点</b></summary>

| 模型与 Blackwell 量化方案 | 体积 | 目标硬件 | 无损 `DFlash` / `DFlash-2` 实测亮点 |
| :--- | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** — 纯 `NVFP4`（`4.50 bpw`） | `14.61 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`1,034.5 tok/s`** *（RTX 5090）* · **`172.6 tok/s`** *（DGX Spark `sm_121a`）* |
| **`Gemma 4 31B Dense`** — 纯 `NVFP4`（`4.50 bpw`） | `16.10 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`776.3 tok/s`** 无损（`256K` 上下文全显存常驻） |
| **`Gemma 4 31B Dense`** — `Win16G-DFlash`（`NVFP4+VTQ`） | `11.95 GiB` | `16 GB` 消费级（`RTX 5060 Ti / 5080`） | **`261.0 tok/s`**（`0%` 卸载 + DFlash + 27L 视觉 `F16`） |
| **`Gemma 4 31B Dense`** — `Win12G-DFlash`（`NVFP4+VTQ`） | `10.24 GiB` | `12 GB` 消费级（`RTX 5070`） | **`228.4 tok/s`**（+ DFlash `VTQ_T3` + 27L 视觉 `F16`） |
| **`Llama-3.3-70B`** — `Win32G-NVFP4-VTQ`（`Constant-RMS`） | `27.95 GiB` | `1× RTX 5090 32GB` | 单张 32 GB GPU **100% 全显存常驻**（`+ Llama-3.2-1B NVFP4`） |

</details>

<details>
<summary><b>深度实测 4 — 最佳多 GPU 拓扑、草稿模型与质量速查表</b></summary>

| 硬件层级 | 推荐 MoE 配置 | 推荐通用 Dense 配置 | 关键建议 |
| :--- | :--- | :--- | :--- |
| **`1× 8 GB`**（`RTX 3070`） | `qwen4-2.2bpw` / `Gemma 4 26B Q4_K_M` | `Gemma 4 12B FITQ_T4`（`5.73 GiB`） | 开箱支持 `1×8192` + `KvTier::Ram` 兜底；`VX_MMAP_OFFLOAD=1` 维持 `1×` 内存占用 |
| **`1× 12 GB`**（`RTX 3060 / 5070`） | `qwen4-4.2bpw` + `DFlash2`（`VX_RQ_CACHE=1`） | `Gemma 4 12B`（`NVFP4`/`FITQ`） · `Win12G` 31B（`5070`） | 开箱支持 `1×16384`；聊天界面建议搭配 `--lang-guard auto` |
| **`1× 16 GB`**（`V100-16G / 5060 Ti / 5080`） | `V100`：`qwen4-vtq-5.1bpw`（`VR`） | `V100`：`Muse-30B VTQ 4.1bpw` · `50xx`：`Win16G` | 尽量保持 `0`-miss 全显存常驻 |
| **`1× 24–32 GB`**（`3090 / V100-32G / 5090`） | `3090`：`qwen4-4.2bpw` · `V100-32G`：`vtq-5.1bpw` | `3090`：`Muse FITQ 4.5bpw` · `5090`：`Pure NVFP4` / `Llama 70B Win32G` | 同卡零拷贝 `DFlash2` / `DMTP` |
| **`2× 12–24 GB PCIe`**（`2× 3060 / 3090 / V100`） | **纯 PCIe `TP+EP`**（`--stages auto`）+ `DFlash2` | `TP=2` NVLink（`V100`） / 流水线（`--devices 0,1`） | **优先使用 `TP+EP` + `DFlash2` 而非 `PP`**（快 `+47–80%` 乃至 `2×+`） |
| **`4×–6× V100` / `1×–2× A100 80GB`** | `A100`：`qwen4`/`flash` `FITQ-4.2/5.1` · `V100`：`VTQ-3.4/5.1` | `Llama-3.3-70B FITQ` / `VTQ` 全显存常驻 | `2× A100` `799.8 tok/s` · `6× V100` `4+2` `1,002 tok/s` |

- **草稿模型选择**：
  - **`DFlash2 B=16`**（`qwen4-dflash2-b16` / `flash-dflash2`）：最适合 `T=0.0`、代码生成、结构化 JSON 与 `C8` 批处理。
  - **`DMTP B=16`**（`qwen4-dmtp-b16` / `flash-dmtp-b16`）：最适合 `T=0.7` 创意写作与散文（提速 `+16–35%`）。
  - **极简显存占用**：不设置 `VX_DFLASH2_MODEL` 即可自动回退至 `@embedded` / `mtp.vxd` 或 `0 MB` Suffix Decoding 2.0。
- **语言纯度与推理质量**（[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)）：
  - 纯韩语对话可使用 `--lang-guard auto-ko-only`（遇到代码/英文自动解除）；纯英文对话可使用 `--lang-guard auto-en`（64K 英文草稿词表）。
  - 使用 `--max-think-tokens <N>` 或 `reasoning_budget_tokens` 限制过长的思维链输出。

</details>

---

## 预量化配套模型库

经严格筛选与 SHA-256 校验且附带投机草稿模型的预量化权重均托管于 Hugging Face **[`karwin7664`](https://huggingface.co/karwin7664)**（完整梯度与 KL 散度表请参阅 **[docs/MODELS.md](docs/MODELS.md)**）：

- **MoE — `Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next 125.7B`** *（也可通过 `vx pull --list` 直接拉取）*：
  - **Ampere `FITQ-128`**：[`Qwen4 FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [`FITQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) · [`Flash-Next 125.7B FITQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [`FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw)
  - **Volta `VTQ 1.0`**：[`Qwen4 VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [`VTQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · [`Flash-Next 120B VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)
  - **Block-16 投机草稿模型**：[`Qwen4 DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [`Qwen4 DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) · [`Flash-Next DFlash2-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [`Flash-Next DMTP-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)
- **通用 Dense 与 VLM（`Muse-Glimmer-30B`、`Gemma 4 12B/31B`、`Qwen3-32B`、`Llama-3.3-70B`）**：
  - **Blackwell `NVFP4` 与 `NVFP4+VTQ`**：[`BX-Gemma-4-31B-Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`BX-Gemma-4-12B-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`BX-Muse-30B-Win16G`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`BX-Llama-3.3-70B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ)
  - **Ampere `FITQ 1.0` 与 `FITQ-128`**：[`Muse-30B FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`AX-Gemma-4-12B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) · [`AX-Gemma-4-31B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) · [`AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) · [`AX-Llama-3.3-70B-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)
  - **Volta `VTQ 1.0`**：[`VX-Muse-30B VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [`VX-Gemma-4-12B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) · [`VX-Gemma-4-31B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) · [`VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) · [`VX-Llama-3.3-70B-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)

---

## 文档导览

| 文档 | 内容简介 |
| :--- | :--- |
| **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | 双轴 `CX_ARCH_PACKS × CX_MODEL_SCOPE` 构建体系、6 套分支配置与零冲突上游合回工作流 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 端到端执行流水线、三级动态显存调度、窗口追踪钩子与源码目录结构 |
| **[docs/MODELS.md](docs/MODELS.md)** | 完整 MoE、Dense/VLM 与 `DFlash2`/`DMTP` 模型目录、量化梯度、KL 散度表及内存运行区间 |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、严格与松弛模式保障及 `--opt-in` / `--disable` 规则 |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** · **[한국어](docs/QUALITY_GUIDE.ko.md)** | 异语种字符泄漏防护、`--lang-guard`、`--ko-en-penalty` 与推荐采样配方 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 完整 CLI 命令行参考、HTTP 服务控制项与公开 `VX_*` 环境变量目录 |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** · **[profiles/volta/README.md](profiles/volta/README.md)** | 分架构硬件配置文件、显存预算与多卡拓扑基准测试 |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 标准化 `sparkDash` / `sparkDash-KO` 提示词集与 `SHA256SUMS.txt` |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | 版本发布记录、贡献者验证门槛与安全策略 |

---

## 许可证

**MIT License** — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

配套 Hugging Face 检查点均遵循各自上游模型的许可证（随附于每个模型仓库中）。
