# CUDAXceed v1.0.1 发布说明 — 社区 GGUF 加速内核、编程智能体服务加固与四分包预构建发行版

<p align="center">
  <a href="RELEASE_NOTES_v1.0.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.1** 是面向 `CUDAXceed` 与全部 **10 个特化派生仓库**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed` 以及 5 个精简 `*-Dense` 分支）的首个生态协同补丁版本。在 `v1.0.0` 基础上，本版本交付面向社区 GGUF 量化的向量化高速 GEMV 内核（全部 6 代架构 `0 B` 溢出）、生产级编程智能体与 HTTP 服务加固、Linux 与 Windows 四分包（每包 `<2 GiB`）预构建发行流水线、Windows UTF-8 / WDDM TDR / 主机内存安全保护，以及 4 个已合入的社区 Pull Request。

---

## 1. 发布亮点

### 1.1 服务器、编程智能体与 WebUI 加固

- **多协议智能体 API 加固**：全面加固 MoE（`src/serve/{openai,anthropic,http_server,cli,chat_template,gpu_backend,webui_html}.*`）与 Dense（`src/dense/server/{openai_server,protocol_adapters,webui_html}.*`）服务器中的 OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages` 以及 Ollama `/api/chat`、`/api/generate` 协议处理，在上下文溢出时返回结构化 `context_length_exceeded` 错误码。
- **严格 Qwen4 Jinja `reasoning_effort` 归一化（`src/serve/openai.cpp`）**：当模板要求 `'off'` 时自动映射 `"none" -> "off"`，在不含 `'medium'` 分支的严格模板中将 `"medium" -> "high"` 归一化，并协调 `reasoning_effort` 与显式 `enable_thinking` 的冲突，彻底消除 Jinja `Conflicting thinking settings` 异常。
- **非回环地址 Fail-Closed 绑定与鉴权保护（`src/serve/{cli,http_server}.cpp`、`src/dense/cli/axd_main.cpp`）**：监听 `--host 0.0.0.0` 等非回环地址时默认要求 `--api-key <key>` 或 `VX_API_KEY`，并为隔离本地容器场景提供显式 `--allow-unauthenticated` 开关；客户端探测所需的轻量 `GET`/`HEAD` `/api/version` 接口保持可访问。
- **优雅退出、UTF-8 安全截断与调度器稳定性**：即便存在活跃的 HTTP Keep-Alive 连接也可确保 `SIGINT`/`SIGTERM` 干净退出（`rc=0`）；消除达到 token 上限时多字节 UTF-8 截断产生的尾部 `U+FFFD`（`0 \ufffd`）；同时加固 WebUI 与 `src/dense/spec/batch_scheduler.{h,cpp}`（`tests/serve_protocol_fixture.cpp`：**`3,235` 项校验**）。

### 1.2 CLI、`vx pull`、自动发现与四分包预构建发行体验

- **统一版本头文件与诊断横幅（`src/core/version.h`）**：在 `CMakeLists.txt`、`scripts/export_fork.py` 以及全部 10 个 `fork/profiles/*.cmake` 中统一升级至 `VX_VERSION_STR = "1.0.1"`（`print_version_banner`）。
- **Linux 与 Windows 四分包预构建发行流水线（每包 `<2 GiB`）**：扩展 `.github/workflows/release.yml`（同步导出至全部 10 个分支），在 Linux（`glibc <= 2.35`，静态链接 `libstdc++`）与 Windows x64（`MSVC /WX`）上分别构建并验证 4 个 CUDA 12.9 架构包（`sm_70..75`、`sm_80..86`、`sm_89..90a`、`sm_120a`）及纯主机包，严格校验每包 `<2 GiB` 并生成汇总 `SHA256SUMS.txt`，同时更新 `scripts/package_windows_release.ps1`。
- **安装脚本、`vx pull`、自动发现与 CLI 对等**：升级 `scripts/vx_pull.py`、`scripts/install.sh`、`scripts/install.ps1` 与 `Dockerfile`；强化模型/草稿包自动发现（`src/serve/bundle_discovery.cpp`、`src/dense/cli/bundle_hub.cpp`）及 Dense/MoE CLI 参数一致性（`--kv-mode` 的 `--kv` 别名、`--stages`、`--exact-fp32`、`--allow-unauthenticated`，覆盖 `src/cli/{vx_main,vx_dense_only_main}.cpp`、`src/dense/cli/axd_main.cpp`、`src/dense/plan/dense_planner.{h,cpp}`、`src/spec/tree.{h,cpp}`、`src/mistral5/mistral5_backend.cpp`）。
- **四语 147 模型目录与单卡 V100 卸载提速**：新增 147 个 `karwin7664/*` Hugging Face 检查点的四语目录与 `scripts/sync_hf_catalog.py` 双向同步工具（`a6e40e4`），并提升单卡卸载 V100 上 `Mistral 5` 长上下文预填充与解码速度（`34196a9`）。

### 1.3 社区 GGUF 内核、加载器、Windows 与多 GPU 稳定性

- **社区 GGUF 向量化高速 GEMV 内核（全 6 代架构 `0 B` 溢出）**：为 `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0` 实现向量化高速 GEMV 内核（`src/dense/kern/gpu_ggml_dequant_sm86.cuh`、`src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`），在 `sm_70/75/80/86/89/120a` 全部 6 代架构上实现 `0 B` 寄存器溢出，并通过 **`196/196` Fast-GEMV 扫描**与 **`30/30` Suite 7a**（`src/dense/cli/axd_kcheck.cu`）。
- **GGUF 加载器、Gemma 3 SWA 与社区草稿 / SafeTensors 加载**：支持 Gemma 3 标量 `attention.sliding_window_pattern` 周期配置（`src/dense/model/dense_model.cpp`），强化多分片 GGUF 文件名解析与缺失分片提示（`src/gguf/gguf.cpp`），并扩展社区 DFlash GGUF 与原生 Hugging Face SafeTensors 目录加载能力（`src/dense/spec/dflash_drafter.{h,cu}`、`src/dense/cli/axd_main.cpp`）。
- **多 GPU `TP` / `PP` 与异构 BAR1 P2P 安全**：新增 `can_use_gguf_tp()`（`src/dense/engine/tp2_engine.cu`），在不满足 TP 条件时自动平滑回退至流水线并行（`PP`）；在 `src/multi/multi_engine.cpp` 全面接入 `vx::multi::probe_live_pair_link()` 异构 BAR1 P2P 安全校验，防止跨架构或非原子 P2P 挂死。
- **Windows UTF-8、WDDM TDR 与主机内存预检保护**：
  - 新增 UTF-8 安全文件 I/O（`src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}` 中的 `vx::platform::fopen_utf8`，Windows 下采用 `_wfopen_s`）、VT100 Unicode 控制台支持及 Windows `VirtualUnlock` 工作集缓存释放。
  - 在 `src/dense/engine/hybrid_engine.cu` 的大块预填充（`M >= 512`）中每 8 层刷新 WDDM 命令队列（`cudaStreamQuery`），稳妥避开 Windows 2 秒 TDR 超时。
  - 在 `DeepSeek-V4.1`（`src/ds41/ds41_engram.cpp`）、`Hy4.1-flash`（`src/hy4/hy4_engram.cpp`）与 Dense 规划器（`src/dense/plan/dense_planner.cpp` 的 `enforce_host_ram_preflight`）中统一采用 `vx::platform::ram_probe()` 进行主机内存预检。

### 1.4 后续 `v1.1` 量化路线图

> [!NOTE]
> **后续 `v1.1` 路线图**：专用 **`FITQ 2.0`** 量化格式支持仍按计划排期在即将发布的 **`v1.1`** 次版本中落地，覆盖 `CUDAXceed` 与全部 10 个架构分支。`v1.0.1` 当前提供经完整验证的 `VTQ 1.0`、`TuringQ TQ4`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`MXFP8`、`NL3`/`NL4` 以及 30+ 种社区 GGUF 格式。

---

## 2. 已合入的社区 Pull Request

衷心感谢以下社区贡献者，其已合入的 PR 均已集成至 `CUDAXceed v1.0.1` 并同步至全部 10 个架构分支：

- **`@bsc00111130-droid`**（**`CUDAXceed#13`**，合入 `8f21922` / 提交 `a08f9c2`）：修复 `src/kern/registry.{h,cpp}` 中 FITQ/VTQ exact S1 参考回退路径遮蔽专用 `dense2`/`hc3` 内核的问题，并在 `tests/plan_fixture.cpp` 固化 **`77` 项内核选择不变量**。
- **`@ALLOC20`**（**`VoltaXceed-Dense#13`**，合入 `e440905b`，解决 `VoltaXceed-Dense#12`）：修复 `sm_70` TP=2 DFlash-2 启动崩溃（rank-0 承担完整 LM 头 + DFlash-2、rank-1 放置 `VisionEncoder` 实现显存均衡），新增 `sm_70` Tensor-Core GQA `k_flash_spec_m8n8k4_d128_sm70`（`168` 寄存器、`0 B` 溢出），为 `k_flash_prefill_m8n8k4_d128_sm70` 新增分页 KV 支持，升级 128-bit P2P AllReduce（`k_tpn_cta_torq_fused_norm_rot128`，在 `sm_70`/`sm_86`/`sm_120a` 均 `0 B` 溢出），并新增混合主机预填充。
- **`@SINANJJ-tech`**（**`CUDAXceed#12`**，合入 `d5f5515`）：将预构建 CUDA 发行包拆分为 4 个架构分包（每包 `<2 GiB` 以满足 GitHub Release 单文件上限），并在 `v1.0.1` 扩展覆盖 Linux 与 Windows 双平台。
- **`@USSUERNAME`**（**`CUDAXceed#10`** 合入 `b357f1b` / `65e5faf` 与 **`CUDAXceed#11`** 合入 `29f0705` / `e2fc31a`）：贡献初代向量化 `Q4_K` 高速 GEMV 与社区 DFlash GGUF 兼容支持，并修复 token 上限截断不完整 UTF-8 字节导致输出 `U+FFFD` 的问题。

---

## 3. 双平台实测验证矩阵

以下全部结果为 `v1.0.1` 打标前在物理硬件上直接采集的一手实测数据（零估算）：

| 验证目标 | 平台、硬件与测试条件 | 已验证结果 |
| :--- | :--- | :--- |
| **Linux 6 架构 CUDA 12.9 构建与 CTest** | GCC 13.3 + CUDA 12.9（`70;75;80;86;89;120a`，`-DVX_WERROR=ON`） | **247/247 目标**，`0` 错误，`0` 警告，**30/30 CTest**（`3,235` 项服务协议校验、`77` 项 S1 选择不变量） |
| **真机 V100 内核自检** | Tesla V100（`sm_70`），Linux CUDA 12.9 | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV + 原生 FITQ 1.0 + Volta `m8n8k4`） |
| **真机双 V100 TP=2（`Qwen3-8B`）** | 2× Tesla V100-SXM2-16GB（`sm_70`），`Qwen3-8B-Q8_0.gguf`，`T=0.0` 无损 | PCIe `PIX`：**`78.31 tok/s`** · NVLink `NV2`：**`114.24 tok/s`**（比特完全一致，严格无损） |
| **真机双 V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB（`sm_70`），NVLink `NV2`，`gemma4-31b-win16g-dflash.gguf`，`T=0.0` 无损 | **`64.47 tok/s`**（`E[τ]=2.14`，无损；`VisionEncoder` 位于 rank-1，`free_after=5916.8 MiB`） |
| **真机 V100 MoE 与 Dense HTTP/SSE 压测** | Tesla V100（`sm_70`），`VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` 与 Dense 服务 | `reasoning_effort="none"` 与 `"medium"` HTTP `200`，`SIGINT` 干净退出（`rc=0`），Dense HTTP/SSE 压测 **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 构建与 CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`，RTX 3060 12 GB WDDM） | **236/236 目标**，`0` 错误，`0` MSVC 警告，**30/30 CTest** |
| **真机 Windows RTX 3060 功能验证** | Windows 11，RTX 3060 12 GB（`sm_86` WDDM） | `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV），`vx gpu-kcheck --synthetic` **`0 failure(s)`**，韩文 UTF-8 路径 `fopen_utf8` **PASS**（`0 \ufffd`），非回环 fail-closed **PASS**，PowerShell AST **`0` 错误** |
| **发布前 PR 审查门禁** | Codex PR 审查门禁 v2.1（`gpt-6.3-astra`） | 排期在冻结的 `v1.0.1` diff 上作为打标前最终合并门禁执行 |

---

## 4. 10 分支生态补丁版本同步映射（`v1.0.0 → v1.0.1`）

全部 10 个特化派生仓库均通过 `scripts/export_fork.py --target all --sync-existing` 从 `CUDAXceed v1.0.1` 确定性同步（经 `tests/test_export_fork.py` 验证 `ALL 10 TARGETS PASS`），并统一升级至补丁版本 **`v1.0.1`**：

| 仓库名 | 模型范围 | 目标 SM（`CX_ARCH_PACKS`） | 二进制 / 别名 | 版本变更 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ 套件） | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | 精简 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ 套件） | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | 精简 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ 套件） | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | 精简 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ 套件） | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | 精简 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ 套件） | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | 精简 Dense/VLM | `sm_120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
