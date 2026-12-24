# CUDAXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#アーキテクチャ別モデルサポートマトリクス"><img src="https://img.shields.io/badge/GPUs-Pascal..Blackwell%20sm__61..sm__121a-76B900.svg" alt="GPUs: sm_61..sm_121a" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#xceed-エコシステムのハブアンドスポーク構成"><img src="https://img.shields.io/badge/Scope-MoE%2FHybrid%20%2B%20Universal%20Dense%2FVLM-0D9488.svg" alt="MoE/Hybrid + Universal Dense/VLM" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/Platforms-Linux%20x64%2FARM64%20%7C%20Windows%20x64-6366F1.svg" alt="Platforms" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>Xceed エコシステム全体を支える統合 C++20/CUDA アップストリーム推論エンジン — NVIDIA Pascal（<code>sm_61</code>）から Blackwell（<code>sm_121a</code>）までを網羅し、フロンティア MoE/Hybrid モデルと汎用 Dense/VLM モデルの両方を単一の標準 <code>vx</code> スイートで実行します。</strong>
</p>

<p align="center">
  <a href="#クイックスタート">クイックスタート</a> &nbsp;·&nbsp;
  <a href="#アーキテクチャ別モデルサポートマトリクス">サポートマトリクス</a> &nbsp;·&nbsp;
  <a href="#xceed-エコシステムのハブアンドスポーク構成">エコシステム</a> &nbsp;·&nbsp;
  <a href="#統合エンジンの主な機能">主な機能</a> &nbsp;·&nbsp;
  <a href="#マルチアーキテクチャ実測ベンチマーク">ベンチマーク</a> &nbsp;·&nbsp;
  <a href="#事前量子化コンパニオンモデルハブ">モデルハブ</a> &nbsp;·&nbsp;
  <a href="#ドキュメント一覧">ドキュメント</a>
</p>

---

**CUDAXceed** は、各種特化型 **`*Xceed`**（フル MoE + Dense）および **`*Xceed-Dense`**（Dense/VLM 専用）エンジンのプロファイリング・ビルド・還元マージを行う中央アップストリームハブです。

- **単一の標準バイナリスイート（`vx`）**:
  - `vx`、`vx-serve`、`vx-prefill`、`vx-spec`、`vx-tier` により、**MoE/Hybrid**（`qwen4exp`、`mistral5`、`gemma4`、`ds41`）の検査・実行計画・チャット・サービング・ベンチマークを一貫して処理します。
  - **汎用 Dense/VLM**（`Muse-Glimmer`、`Gemma 2/3/4 Dense`、`Llama 3/3.3`、`Qwen 2.5/3`、`Phi-3/4`、`EXAONE`、`Mistral`、`Command-R`）も自動ルーティングします。
  - 軽量な `*-Dense` フォークプロファイルではすべての MoE 翻訳単位を除外し、`vx` に加えて `vxd` / `axd` / `bxd` 互換エイリアスを生成します。
- **常に実行可能な 2 階層実行保証**:
  - マルチアーキテクチャパック（`volta`、`ampere`、`blackwell`）を 1 つのファットバイナリにコンパイルし、実行時に検出した SM に応じて自動ディスパッチします。
  - 汎用の `portable` CUDA パックにより、フォーク側の特化カーネルがアップストリームへ統合される前（`⭐ Native Specialized`）でも、未特化モデルをそのまま実行できます（`✅ Portable Compat`）。
- **外部ランタイムフレームワーク不要**:
  - 自己完結型の C++20/CUDA Tensor Core PTX/SASS（`HMMA.884`、`m16n8k16`/`m16n8k32` `IMMA`、第 5 世代 `mxf4nvf4` `NVFP4`）に加え、3 階層 `VRAM ↔ RAM ↔ NVMe SSD` オフロードを内蔵しています。
  - ロスレス投機的デコーディング（`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`Suffix 2.0`）および本番運用向け OpenAI / Anthropic / Ollama HTTP サービングを備えています。

> [!NOTE]
> **適用範囲の境界**: 動画拡散モデル推論（Wan 2.1/2.2 向けの **[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)**）は、LLM/VLM コアとは独立したスタンドアロンリポジトリとして意図的に管理されています。

---

## クイックスタート

### 1. ビルド

#### Linux（`x86_64`、CUDA 12.8/12.9 または CUDA 13.x、GCC 13+ または Clang 17+）

```bash
# 全アーキテクチャ統合ハブビルド（使用中の nvcc がサポートする全アーキテクチャパックを自動有効化:
# CUDA 12.8/12.9 は Volta sm_70 を含む sm_61..sm_121a、CUDA 13.x は sm_75..sm_121a をカバー）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# ローカル GPU 専用高速開発ビルド（ローカル接続 GPU 向けのみコンパイル）
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON -DVX_WERROR=ON
cmake --build build-native -j

# 任意の特化フォークプロファイルをビルド（または vx + axd/bxd/vxd を生成する軽量 Dense 専用プロファイル）
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=amperexceed-dense -DVX_WERROR=ON
cmake --build build-dense -j

# ホスト専用ビルド＆全単体テストスイート実行（19/19 CTests、GPU 不要）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### NVIDIA DGX Spark（`aarch64` / ARM64、GB10 `sm_121a` 128 GB ユニファイドメモリ、CUDA 12.9+）

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real -DVX_WERROR=ON
cmake --build build-spark -j
```

#### Windows（`x64`、Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 または 13.x）

```powershell
# "x64 Native Tools Command Prompt for VS 2022"（nvcc が PATH に通った環境）から実行
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real" -DVX_WERROR=ON
cmake --build build-cuda --parallel 8

# ホスト専用単体テスト（19/19 CTests）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker（Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 マルチアーキテクチャ）

```bash
docker build -t cudaxceed:latest .
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080
```

### 2. サポートマトリクス・カーネル・プロンプト整合性の検証

```bash
# コンパイル済み Architecture x Model サポートマトリクスを表示（GPU 別ルート表示は --live、JSON 出力は --json -）
./build-cuda/vx arch-matrix --live

# GPU カーネルの合成セルフチェック（MoE/Core + 汎用 Dense/VLM — 失敗 0 件が正常）
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# 標準化された sparkDash / sparkDash-KO プロンプトのチェックサム検証（72/72 ファイル）
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. `vx` による各種モデルファミリーの取得と実行

#### A. MoE・ハイブリッドモデル（`Qwen4-35B`、`Qwen3.8-Flash-Next 125.7B`、`Mistral 5 95B`、`Gemma 4 26B-A4B`）

```bash
# GPU の VRAM 容量に応じたプリセット一覧表示と、Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 ドラフターの取得
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# ローカル GPU のプローブ、および VRAM/オフロード計画と有効な実行ティアの確認
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# 対話チャット（厳密ロスレス貪欲デコード）
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama サーバー（自動 Pure-PCIe / NVLink TP+EP + ゼロコピー DFlash2）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# Pure プリフィルベンチマーク（TTFT 分離、f16 KV、高スループットプリフィルカーネルをオプトイン）
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# オプション: カーネルの明示的なオプトイン/無効化例（HOBBIT 混合精度の有効化や dense2 の無効化など）
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. 汎用 Dense・VLM モデル（`Muse-Glimmer-30B`、`Gemma 4 12B/31B`、`Qwen3-32B`、`Llama-3.3-70B`）

`vx inspect`、`vx plan`、`vx serve` は Dense の `.fitq` および `.gguf` モデルを自動検出し、統合 `DenseBackend` へルーティングします。

`bench-serve`、`quantize`、`vision-check` などの Dense 専用ツールを直接呼び出す場合は `vx dense <subcmd>` を使用します。

```bash
# 自動ルーティング統合 OpenAI サーバー（.fitq、FITQ-128、VTQ 1.0、Blackwell NVFP4、標準 GGUF に対応）
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# Dense 専用 CLI: 連続バッチ処理、4-bit FP4-KV、Vision VLM、マルチ GPU
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080
```

#### C. `DeepSeek-V4.1-Flash`（`ds41` CED MoE + Engram + DSpark）

```bash
# 変換不要の HuggingFace 生 SafeTensors ディレクトリ、VTQ GGUF v3、または .vxds シャードに対応
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080

# オプション: 分散補助ワーカーノード（RDMA / TCP）
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

```powershell
# Windows PowerShell サービング例
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve `
  .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## アーキテクチャ別モデルサポートマトリクス

ローカルバイナリの正確なコンパイル済みサポートマトリクスは、いつでも **`vx arch-matrix`**（または `vx arch-matrix --json -`）で確認できます。

| モデルファミリー（代表モデル） | Volta（`sm_70`: V100 / Titan V） | Ampere（`sm_80/86`: A100 / CMP 170HX / RTX 30） | Blackwell（`sm_100a/120a/121a`: RTX 50 / PRO 6000 / DGX Spark） | Turing · Ada · Hopper（`sm_75/89/90a`） |
| :--- | :--- | :--- | :--- | :--- |
| **汎用 Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama 3/3.3 70B, Qwen 2.5/3 32B, Phi-3/4, EXAONE)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, `TP=2`, 50L Vision | ⭐ **Native Specialized**<br>`FITQ 1.0` & `FITQ-128` `IMMA`, 3-Way Hybrid, バッチ対応 `DFlash-2` | ⭐ **Native Specialized**<br>第 5 世代 `NVFP4`（`mxf4nvf4`）, `W4A4`/`MXFP8`, ARM64 UMA | ✅ **Portable Compat**<br>汎用 GGUF & 逆量子化 TC/SIMT |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, 3 階層オフロード, `DFlash2`/`MTP` | ⭐ **Native Specialized**<br>`FITQ-128` `IMMA`, PCIe/NVLink `TP+EP`, `1×RAM mmap` | ✅ **Portable Compat**<br>🔜 *`BlackwellXceed` `NVFP4` MoE を順次展開予定* | ✅ **Portable Compat**<br>汎用 TC / `__dp4a` フォールバック |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B-A7B-Preview)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, 非対称 `TP(N)+EP(N+K)` | ⭐ **Native Specialized**<br>`FITQ 1.0` `128×128 IMMA`, `LL128-F16` ホストリング | ✅ **Portable Compat**<br>🔜 *`BlackwellXceed` `NVFP4` を順次展開予定* | ✅ **Portable Compat**<br>汎用 FP16/逆量子化フォールバック |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ✅ **Portable Compat**<br>🔜 *`VoltaXceed` `VTQ` を順次展開予定* | ⭐ **Native Specialized**<br>ネイティブ `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ✅ **Portable Compat**<br>🔜 *`BlackwellXceed` `NVFP4` を順次展開予定* | ✅ **Portable Compat**<br>汎用 FP16/逆量子化フォールバック |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **Native Specialized**<br>`HMMA.884` Reg-FP8/MXFP4, ゼロシリアル マルチ GPU | ✅ **Portable Compat**<br>🔜 *`AmpereXceed` `IMMA`/FP4 を順次展開予定* | ✅ **Portable Compat**<br>🔜 *`BlackwellXceed` ネイティブ `MXFP4` を順次展開予定* | ✅ **Portable Compat**<br>汎用 CUDA フォールバック |

- **⭐ `Native Specialized`（`native_specialized`）**:
  - 専用の Tensor Core PTX/SASS（Volta 向け `HMMA.884`、Ampere 向け `m16n8k16`/`m16n8k32` `IMMA` + `cp.async`、Blackwell 向け第 5 世代 `kind::mxf4nvf4` `NVFP4`）を使用します。
  - ハードウェアに最適化されたコーデック（`VTQ 1.0` / `FITQ 1.0` / `FITQ-128` / `NVFP4`）と組み合わせて動作します。
- **✅ `Portable Compat`（`portable_compat`）**:
  - `src/arch/portable/` の汎用 CUDA カーネルおよびワープシャッフルフォールバックにより、設定不要ですぐに動作します（`vx inspect`、`vx plan`、`vx chat`、`vx serve`、`vx bench`）。
  - SM 特化カーネルは各フォークから順次展開され、アップストリームへ統合されます。現在有効な実行ティアは起動ログおよび `vx plan --notice` に明示されます。

---

## Xceed エコシステムのハブアンドスポーク構成

すべての特化フォークは、直交する 2 つの CMake 軸 **`CX_ARCH_PACKS`**（マイクロアーキテクチャパック）× **`CX_MODEL_SCOPE`**（`all` vs `dense`）を通じて、このアップストリームソースツリーから直接ビルドされます。

`-DCX_FORK_PROFILE=<name>` または 5 行の `fork/profile.cmake` で任意のプロファイルを選択でき、フォーク側で行われたカーネル最適化はコンフリクトゼロで `src/arch/<pack>/` へ直接還元マージされます。

```mermaid
flowchart TD
  HUB["CUDAXceed — アップストリームハブ\nsm_61..sm_121a · MoE/Hybrid + Dense/VLM\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["フル MoE + Dense フォークプロファイル (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · VTQ 1.0 · HMMA.884"]
    AX["AmpereXceed\nsm_80/86 · FITQ · IMMA"]
    BX["BlackwellXceed プロファイル\nsm_100a/120a/121a · NVFP4"]
  end

  subgraph DENSE["軽量 Dense/VLM フォークプロファイル (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vx + vxd)\nsm_70 · VTQ 1.0 · 50L VLM"]
    AXD["AmpereXceed-Dense (vx + axd)\nsm_80/86 · FITQ 1.0 · 3-Way Hybrid"]
    BXD["BlackwellXceed-Dense (vx + bxd)\nsm_120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["コンパニオン量子化・チューニングエコシステム"]
    T1["VTQ · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & AX & BX
  HUB --> VXD & AXD & BXD
  VX -. "カーネル還元マージ" .-> HUB
  AX -. "カーネル還元マージ" .-> HUB
  BX -. "カーネル還元マージ" .-> HUB
  VXD & AXD & BXD -. "src/dense/ 同期" .-> HUB
  T1 --- HUB
```

### エコシステムリポジトリと組み込みフォークプロファイル

| プロジェクト / フォークプロファイル | 公開リポジトリ | 対象 GPU アーキテクチャ | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | 生成バイナリ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *（デフォルトハブ）* | [`wjsghk7664/CUDAXceed`](https://github.com/wjsghk7664/CUDAXceed) | nvcc 対応全 SM（`sm_61..sm_121a`） | `all` *（自動フィルタ）* | `all` *（MoE + Dense）* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **`voltaxceed`** | [`wjsghk7664/VoltaXceed`](https://github.com/wjsghk7664/VoltaXceed) | Volta `sm_70` *（V100 / Titan V, CUDA 12.8–12.9）* | `volta;portable` | `all` | `vx` *（+ スイート）* |
| **`amperexceed`** | [`wjsghk7664/AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed) | Ampere `sm_80;sm_86` *（A100 / CMP 170HX / RTX 30）* | `ampere;portable` | `all` | `vx` *（+ スイート）* |
| **`blackwellxceed`** | 組み込みプロファイル（`-DCX_FORK_PROFILE=blackwellxceed`） | Blackwell `sm_100a;sm_120a;sm_121a` *（B200 / RTX 50 / Spark）* | `blackwell;ampere;portable` | `all` | `vx` *（+ スイート）* |
| **`voltaxceed-dense`** | [`wjsghk7664/VoltaXceed-Dense`](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta `sm_70` *（Dense/VLM 専用）* | `volta;portable` | `dense` *（MoE TU 除外）* | `vx` + `vxd` エイリアス |
| **`amperexceed-dense`** | [`wjsghk7664/AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere `sm_80;sm_86` *（Dense/VLM 専用）* | `ampere;portable` | `dense` *（MoE TU 除外）* | `vx` + `axd` エイリアス |
| **`blackwellxceed-dense`** | [`wjsghk7664/BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell `sm_120a;sm_121a` *（Dense/VLM 専用）* | `blackwell;ampere;portable` | `dense` *（MoE TU 除外）* | `vx` + `bxd` エイリアス |

**コンパニオンツール群**:

- [`VTQ`](https://github.com/wjsghk7664/VTQ)（Volta Quadpair コーデック＆エンコーダ） · [`fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta)（`FITQ 1.0` `.fitq` 量子化ツール）
- [`fitq-engram-assembler`](https://github.com/wjsghk7664/fitq-engram-assembler)（Engram テーブルアセンブラ） · [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor)（V100 クロック/TDP ユーティリティ）
- [`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion) *（独立した動画拡散推論エンジン）*

---

## 統合エンジンの主な機能

| 柱 | 組み込み機能の概要 |
| :--- | :--- |
| **44 種以上の重み形式とネイティブコーデック** | Volta `VTQ 1.0`、公式 `FITQ 1.0`、`FITQ-128`、Blackwell `NVFP4`/`MXFP4`/`MXFP8`、`NL3`/`NL4`、30 種以上の GGUF、生 SafeTensors |
| **ロスレス投機的デコーディングと品質制御** | ロスレス既定（`--mode default`）、`DFlash`/`DFlash-2`/`DMTP`/`MTP`/`DSpark`/`Suffix 2.0`、Grammar Jump-Forward、`--lang-guard` |
| **3 階層メモリ・KV キャッシュ・マルチ GPU** | `VRAM ↔ RAM ↔ NVMe`、3-Way Hybrid、1× `mmap`、PCIe/NVLink `TP+EP`/`PP`/`Hybrid`、7 種の KV モード、Paged FP4 KV、`HiCache` |
| **本番サービングとマルチモーダル VLM** | OpenAI / Anthropic / Ollama / Prometheus API、32 スロット連続バッチ処理、27L/50L Vision、ランタイム LoRA、ライブホットスワップ |

- **44 種以上の重み形式とネイティブコーデック**:
  - **Volta `VTQ 1.0`**（`VTQ_T2..T5`、GGML `64..69`）、**公式 `FITQ 1.0`**（`.fitq` ゼロスウィズル）、**`FITQ-128`**（`58..63`）、および **`NL3`/`NL4`**。
  - **Blackwell 第 5 世代 `NVFP4`（`mxf4nvf4`） / `MXFP4` / `MXFP8`**、**30 種以上の標準 GGUF K/IQ 量子化**（`Q2_K`..`Q8_0`、`IQ1_S`..`IQ4_XS`、`F16`、`BF16`、`F32`）。
  - **変換不要の HuggingFace 生 SafeTensors**、および `ds41` 向け `.vxds`。
- **ロスレス投機的デコーディングと品質制御**:
  - **100% ロスレスがデフォルト**（`--mode default`、`relax=0.0`）で、**`DFlash` / `DFlash-2`（`B=16`）**、**`DMTP`（`B=16`）**、**ネイティブ `MTP`**、**`DSpark`（`ds41`）** に対応します。
  - **Suffix Decoding 2.0**（ドラフター VRAM `0 MB`）および **ロスレス Grammar Jump-Forward**（Guided JSON で `+22–24%`）。
  - オプションの 5 ドメイン適応型リラックス（`--mode fast`）、プロンプト認識型 **`--lang-guard`**（`auto`/`auto-en`/`auto-ko-only`）、**`--ko-en-penalty`**、`Top-N-Sigma`、`XTC`、`DRY` を搭載します。
- **3 階層メモリ・KV キャッシュ・マルチ GPU**:
  - **3 階層 Moving Market**（`VRAM ↔ Pinned/mmap RAM ↔ NVMe SSD`）および **3-Way Dense ハイブリッド**（`Static VRAM || Async PCIe DMA || Multi-NUMA AVX2`）。
  - **1× RAM ゼロコピー `mmap` オフロード（`VX_MMAP_OFFLOAD=auto`）** および永続再量子化キャッシュ（**`VX_RQ_CACHE=1`**）。
  - マルチ GPU: **Pure-PCIe & NVLink `TP+EP`**、**非対称 `TP(N)+EP(N+K)`**、**`PP`**、**`Hybrid`**。
  - KV キャッシュ: **7 種の KV モード**（`f32`/`f16`/`k32`/`k16v8`/`i8`/`k8v4`/`q4+1-bit QJL`）、**Dynamic Paged Radix KV + 4-bit `NVFP4+FWHT-32` KV**、**`HiCache` L2 RAM / L3 NVMe**。
- **本番サービングとマルチモーダル VLM**:
  - **OpenAI**（`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/models`、`/v1/lora`、`/v1/models/swap`）および **Anthropic**（`/v1/messages`、`/count_tokens`）。
  - **Ollama**（`/api/chat`、`/api/generate`、`/api/tags`）および **Prometheus**（`/metrics`）。
  - **32 スロット連続バッチ処理（Continuous Batching）**、**マルチモーダル Vision**（`27L` Gemma 4 SigLIP、`50L` Muse Vision、`mmproj`）、**ランタイム LoRA**、**ライブホットスワップ**。
  - Qwen、Mistral Tekken v15、Gemma 4、DeepSeek の各ネイティブ推論（Reasoning）・ツール呼び出しダイアレクトに対応します。

---

## ヘテロジニアス マルチ GPU 実行（同世代混在・異世代混在）

CUDAXceed は、新しい GPU や高速な GPU を低性能側へ引き下げることなく、**異種 GPU 混在リグ**をネイティブに実行します。

- **対応する異種 GPU 混在構成**:
  - **同世代混在**: `RTX 3090 + RTX 3060`、`A100 + RTX 3090`、`V100 32 GB + 16 GB`。
  - **異世代混在**: `RTX 5090 sm_120a + RTX 3090 sm_86`、`A100 sm_80 + V100 sm_70`、`RTX 4090 + RTX 3060`。
- **GPU ごとの独立最適ルーティング（`RankRoute` + `PerDeviceOnce`）**:
  - 各 GPU が自身のコンパイル済みアーキテクチャパック（`blackwell` / `ampere` / `volta` / `portable`）、Tensor Core MMA パス、`cp.async` ステージ深度を独立して解決します。
  - 共有静的キャッシュを一切持たず（CI Lint `vx-no-global-cuda-static`）、SM ごとのオプトイン共有メモリ（`sm_80` で `164 KB`、`sm_86` で `100 KB`、`sm_120a` で `99 KB`、`sm_70` で `96 KB`）を個別に構成します。
- **4 種のヘテロジニアス実行トポロジ（`--gpu-mode` / `--parallel` + `--gpu-share`）**:
  - **`peer`（プライマリ + ピアエキスパート層）**: Dense レイヤー、KV キャッシュ、LM ヘッド、`DFlash2` ドラフター、および最も参照頻度の高い MoE エキスパートをプライマリ GPU に配置します。
    - セカンダリ GPU の VRAM を `100%` ウォームエキスパートに割り当て、ヒットなし時のスキップにも対応します（`RTX 5090 + RTX 3060`、`A100 + T4` のような強い非対称構成では自動選択）。
  - **`tp_ep`（非対称 EP + TP）**: Dense 配置後の各 GPU 残余 VRAM と演算速度に比例して MoE エキスパートをウォーターフィル配置します（`--gpu-share 70:30` / `VX_GPU_SHARE` での指定も可）。
    - 均等 `50/50` 分割では小容量カードが溢れる非対称ペア（`24 GB + 12 GB`）でも、`100%` VRAM 常駐を実現します。
  - **`pp` / `split`（ヘテロジニアス・パイプライン並列）**: GPU ごとの独立した VRAM 予算と 2 パス `VRAM × BW` DP により、ポータブルなピン留め非同期バウンスバッファ経由でレイヤーレイテンシを均衡させます。
    - 例（`Llama-3.3-70B`）: `RTX 5090` 55L @ `12.2 ms` + `RTX 3090` 25L @ `12.3 ms`。
  - **`hybrid`**: PCIe プレフィックスステージと NVLink `TP+EP` アイランドを組み合わせます（例: `RTX 3090 PCIe + 2× V100 NVLink`）。
- **異世代・IOMMU 安全インターコネクト（`PeerLinkPolicy`）**:
  - 直接 BAR1 P2P の使用を、検証済みの同世代ネイティブアトミック NVLink クリークのみに限定します。
  - 異世代ペアおよび PCIe IOMMU ペアは、安全な IEEE `FP16`/`FP32` ワイヤ型を用いたゼロ同期マップドホストリング経由で通信します。

```bash
# 稼働中 GPU ごとの独立アーキテクチャパックルートとペア間リンクポリシーを確認
./build-cuda/vx arch-matrix --live

# 任意のプリセットカード構成でヘテロジニアス Dense 実行計画をドライラン（CPU のみのホストでも実行可能）
./build-cuda/vx dense plan --preset llama3-70b --card rtx5090-32g,rtx3090-24g --ctx 8192 --drafter-mib 0

# 異種混在リグで MoE をサービング（Peer / 非対称 TP+EP / Hybrid / PP を自動選択、またはモードと比率を明示指定）
./build-cuda/vx serve /path/to/model.gguf --stages 0,1 --gpu-mode peer --gpu-share 75:25 --port 8080

# 負荷配分比率を明示して異種混在 GPU で汎用 Dense をサービング
./build-cuda/vx dense serve --model /path/to/model.fitq --devices 0,1 --gpu-share 70:30 --port 8080
```

---

## マルチアーキテクチャ実測ベンチマーク

すべてのデコード数値は、フル TDP の実機ハードウェア上で標準化された **`sparkDash`（EN）+ `sparkDash-KO`** スイート（[`benchmarks/prompts/`](benchmarks/prompts/README.md)）を用いて実測した値です。

- **デコード**: リラックス明記のある項目を除き、**`100%` ロスレス検証**（`--no-relax`、`invariance_mismatches = 0`）の下で **ウォームアップを除く Best-of-3** を報告しています。
- **Pure プリフィル**: `vx-prefill` を用いて TTFT と分離して計測しています。

### アーキテクチャ横断フラッグシップハイライト（一覧）

| アーキテクチャ＆ハードウェア | モデル＆コーデック | ロスレスデコード（`T=0.0`） | `T=0.7` / マルチユーザーハイライト | Pure プリフィル（`4K / 16K / 32K`） |
| :--- | :--- | ---: | :--- | ---: |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Muse-Glimmer-1.5-30B`<br>*Pure `NVFP4` (`14.61 GiB`)* | **`1,034.5 tok/s`**<br>*(`DFlash-2` ロスレス)* | `DGX Spark GB10`（`sm_121a`）: **`172.6 tok/s`** | 全 VRAM 常駐 第 5 世代 `NVFP4` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Gemma 4 31B Dense`<br>*Pure `NVFP4` (`16.10 GiB`)* | **`776.3 tok/s`**<br>*(`DFlash` ロスレス, `256K`)* | `16GB` `Win16G`: **`261.0`** · `12GB` `Win12G`: **`228.4 tok/s`** | 全 VRAM 常駐 第 5 世代 `NVFP4` |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw` (`DFlash2`/`DMTP`)* | **`799.8 tok/s`**<br>*(`E[τ]=9.85`, 1× `697.1`)* | `C=8` **`1,314 tok/s`** · `T=0.7` Code **`698.3 tok/s`** | **`18,237 / 18,952 / 18,809`** |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen3.8-Flash-Next 125.7B`<br>*`FITQ-4.2bpw` (`DFlash2`)* | **`552.5 tok/s`**<br>*(`E[τ]=13.5`, 1× `453.7`)* | `C=8` **`819.6 tok/s`** · `T=0.7` Code **`475.6 tok/s`** | **`10,421 / 11,888 / 11,811`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw` (`100%` VRAM)* | **`639.3 tok/s`**<br>*(KO Struct, EN `636.6`)* | `C=8` **`905.6`** *(ov `1,074.8`)* · `T=0.7` **`526.3 tok/s`** | **`8,947 / 7,957 / 7,674`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Muse-Glimmer-1.5-30B`<br>*公式 `FITQ 1.0` (`4.5bpw`)* | **`527.6 tok/s`**<br>*(EN, KO `525.4`, AR `45.6`)* | **`C=16` `1,305.3` E2E / `1,929.7` pure dec** (`16/16` parity) | **`2,527 / 2,376 / 2,223`** |
| **Ampere `sm_86`**<br>`2× RTX 3090 24GB` *(PCIe)* | `Mistral 5 95B`<br>*公式 `FITQ 1.0` (`4.0bpw`)* | **`222.8 tok/s`**<br>*(10 プロンプト平均 `162.5`)* | `T=0.7` 10 プロンプト平均 **`140.7 tok/s`** *（NVLink なし）* | **`4,248 / 4,112 / 3,649`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *(Win)* | `Qwen4-35B` (`4.2bpw`) &<br>`Muse-30B` (`4.5bpw` Hybrid) | **`256.3 tok/s`** *(MoE)*<br>**`80.7 tok/s`** *(30B Dense)* | `C=8`（`2.2bpw` MoE）: 12 GB で **`1,032.3 tok/s`**！ | **`2,843 / 2,658`** *(MoE)*<br>**`535–599`** *(30B Dense)* |
| **Volta `sm_70`**<br>`4× V100-16GB NVL2` *(Stock)* | `Qwen4-35B-A3B`<br>*`VTQ 1.0` (`5.1bpw`)* | **`742.0 tok/s`**<br>*(`E[τ]=9.33`, 1× `391.6`)* | `6× V100` `4+2`（300W TDP 調整）: **`886.3`** ロスレス / **`1,002.3`** リラックス | **`14,531 / 13,756 / 13,525`** |
| **Volta `sm_70`**<br>`4× / 6× V100-16GB` *(Stock)* | `Flash-Next 120B` (`3.4bpw`) &<br>`Mistral 5 95B` (`5.1bpw`) | **`405.1 tok/s`** *(120B)*<br>**`267.8 tok/s`** *(95B 6×)* | `T=0.7` **`382.6`** *(120B)* · **`223.0`** *(95B 5× Asym)* | **`6,702 / 6,534 / 6,178`**<br>**`5,242 / 4,827 / 4,603`** |
| **Volta `sm_70`**<br>`1× / 2× V100-16GB` *(Stock)* | `Muse-30B` (`4.1bpw`) · `Gemma 4`<br>`12B`/`31B` · `Llama-3.3-70B` | **`362.9`** *(1× Muse)*<br>**`482`** *(2× NVL TP=2)* | `2×` バッチ **`962`** · `Gemma 12B` **`490.6`** · `31B` **`247.7`** · `70B` **`63.4`** | ネイティブ `VTQ` `HMMA.884` |

<details>
<summary><b>詳細データ 1 — Ampere（<code>sm_80</code> A100 · <code>sm_86</code> RTX 3090 &amp; RTX 3060）詳細ベンチマーク表</b></summary>

#### A. NVIDIA A100-SXM4-80GB（`1×` および `2× NVLink 3.0`、全 HBM 常駐）

| モデル＆コーデック | ワークロード（`sparkDash EN / KO`） | `2× NVLink`（`4.2` / `5.1bpw`） | `1× A100 80GB`（`4.2` / `5.1bpw`） |
| :--- | :--- | ---: | ---: |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | EN / KO Struct（`T=0.0`、ロスレス） | **799.8** / **796.0 tok/s** | **697.1** / 667.1 tok/s |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | EN / KO Code（`T=0.0`、ロスレス） | **788.2** / **764.9 tok/s** | **710.2** / 641.1 tok/s |
| **`Qwen4-35B-A3B`** (`DMTP B=16`) | EN Code / EN Prose（`T=0.7`、ロスレス） | **698.3** / **370.8 tok/s** | **590.9** / **305.6 tok/s** |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | マルチユーザー `C8` Struct（8 ユーザー） | **1,314 / 1,275 tok/s** | **946.9 / 913.2 tok/s** |
| **`Qwen4-35B-A3B`** (`vx-prefill`) | Pure プリフィル `4K / 16K / 32K`（`pf_hi,pf_far`） | **18,237 / 18,952 / 18,809** | **13,247 / 14,028 / 14,176** |
| **`Flash-Next 125.7B`** (`FITQ-128`) | EN / KO Struct（`T=0.0`、ロスレス） | 530.1 / **552.5 tok/s** | 429.1 / **453.7 tok/s** |
| **`Flash-Next 125.7B`** (`FITQ-128`) | マルチユーザー `C8` Struct（8 ユーザー） | **819.6 / 782.8 tok/s** | **531.0 tok/s** *(4.2bpw)* |
| **`Flash-Next 125.7B`** (`vx-prefill`) | Pure プリフィル `4K / 16K / 32K`（`4.2bpw`） | **10,421 / 11,888 / 11,811** | **7,106 / 8,261 / 8,361** |

#### B. コンシューマー・ワークステーション向け Ampere（`1× / 2× RTX 3090 24GB` および `1× RTX 3060 12GB` Windows WDDM）

- **`1× RTX 3090 24GB` — `Qwen4-35B-A3B FITQ-4.2bpw`（`100%` VRAM、厳密ロスレス）**:
  - `T=0.0` デコード: EN/KO Struct **`636.6 / 639.3`**、EN/KO Code **`493.6 / 605.0`**、EN/KO Prose **`222.9 / 230.8`**、Free/Guided JSON **`393.2 / 370.2 tok/s`**。
  - `T=0.7`＆バッチ: DMTP EN/KO Code **`462.3 / 526.3 tok/s`** · `C=8` マルチユーザー **`905.55 tok/s`** *（オーバーラップ `1,074.83`）*。
  - `v0.5.1` IMMA Pure プリフィル（`F16 KV`）: `4K/16K/32K` **`8,947.0 / 7,957.1 / 7,674.1 tok/s`**。
- **`1× RTX 3090 24GB` — `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw`（`15.70 GiB` 全 VRAM 常駐、汎用 Dense）**:
  - `C=1` ロスレス `DFlash-2`: **`527.56` EN / `525.42` KO tok/s** · Pure AR **`45.62 tok/s`**（DRAM ルーフライン比 `85.9%`）。
  - 連続バッチ処理 `C=16`: **`1,305.26 tok/s` E2E / `1,929.65 tok/s` pure decode**（`parity=16/16`）。
  - 4-bit `NVFP4+FWHT-32` Paged Radix KV（16K 時 `243.1 MiB`）: `C=8` **`716.98 tok/s`** · Pure プリフィル `4K/16K/32K` **`2,527.2 / 2,375.8 / 2,223.2 tok/s`**。
- **`2×` / `1× RTX 3090` — `Mistral 5 95B FITQ 1.0 4.0bpw`（Pure-PCIe `TP+EP`、NVLink なし）**:
  - `2×` Pure プリフィル `4K/16K/32K`: **`4,247.5 / 4,111.9 / 3,649.3 tok/s`**。
  - `2×` ロスレス MTP: `T=0.0` 10 プロンプト平均 **`162.5 tok/s`**（ピーク EN **`222.8`** / KO Struct **`211.0`**、`E[τ]=5.08`）、`T=0.7` 平均 **`140.7 tok/s`**。
  - `1×`（40% VRAM + AVX2）: `4K/16K/32K` **`3,143.0 / 3,092.9 / 2,979.7 tok/s`** · MTP `T=0.0` ピーク **`176.4 tok/s`**。
- **`1× RTX 3060 12GB`（Windows WDDM オフロード、厳密ロスレス）**:
  - `Qwen4-35B FITQ-4.2bpw`（`T=0.0`）: EN/KO Struct **`255.0 / 256.3`**、Code **`157.8 / 218.7`**、Prose **`99.8 / 83.5`**、Guided JSON **`151.6 / 167.0 tok/s`**。
  - `Qwen4-35B`（`T=0.7` / プリフィル / バッチ）: シングルユーザー KO Prose `T=0.7` **`70–84 tok/s`** · `4K/16K` **`2,843.1 / 2,658.4`** · `C=8`（`FITQ-2.2bpw`）**`1,032.3 tok/s`**。
  - `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw`（27.85B Dense 3-Way Hybrid）: ロスレス `DFlash-2` **`80.68` EN / `78.76` KO tok/s**。
    - Pure AR **`11.39–12.72 tok/s`** · `4K–32K` プリフィル **`534.6–598.8 tok/s`**。

</details>

<details>
<summary><b>詳細データ 2 — Volta（<code>sm_70</code> Tesla V100-SXM2 / PCIe 16–32GB）詳細ベンチマーク表</b></summary>

#### A. 6 種の標準ファクトリーストック `qwen4exp` トポロジ（`300 W` / `250 W` 定格クロック、`ECC DBE = 0`）

| モデル（`VTQ 1.0`） | V100 トポロジ（定格） | 並列方式＆ドラフター | ロスレス `T=0.0`（`Peak` · `Code` · `E[τ]`） | ロスレス `T=0.7`（`Peak` · `Code`） | Pure プリフィル `4K / 16K / 32K` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | `1× V100-16GB` *(PCIe+RAM)* | Single `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`4,246.9 / 4,720.6 / 4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | `2× V100-16GB` *(Pure PCIe)* | `TP-EP-2` (`0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`5,622.7 / 5,574.7 / 5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | `4× V100-16GB` *(NVLink 2.0)* | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`14,530.9 / 13,755.8 / 13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `1× V100-16GB` *(PCIe+RAM)* | Single `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`1,147.9 / 1,914.8 / 1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `2× V100-16GB` *(Pure PCIe)* | `PP-2` + AVX2 `i8`, `mtp.vxd` | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`1,503.0 / 2,541.3 / 2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `4× V100-16GB` *(NVLink 2.0)* | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`6,702.4 / 6,533.6 / 6,178.0`** |

- **`6× V100-SXM2-16GB`（`4+2` デュアルドラフター構成、`Qwen4-35B VTQ-5.1bpw`）**:
  - 完全ファクトリーストック状態で厳密ロスレス **`748.34 tok/s`**（リラックス時 `797.67`）を達成します。
  - 定格 `300 W` TDP 範囲内でのクロック調整（`volta-doctor`）時: 厳密ロスレス **`886.28 tok/s`**（`T=0.7` で `804.50`）、リラックス時 **`1,002.26 tok/s`**（`E[τ]=11.59`、`4K` プリフィル **`10,148.6 tok/s`**）。
- **`Mistral 5 95B`（`VTQ 1.0`、定格 V100）**:
  - ロスレス MTP: `1×` **`101.85`** · `2× PCIe` **`163.86`** · `4× NVL2` **`263.95`** · `6× Hybrid Asym TP4-NVL+EP6`（`5.1bpw`）**`267.79 tok/s`**。
  - Pure プリフィル（`4.2bpw`）: `4K/16K/32K` **`5,242.3 / 4,827.3 / 4,602.9 tok/s`**。
- **V100 上の汎用 Dense `VTQ 1.0`（ロスレス `T=0.0`）**:
  - `Muse-Glimmer-30B 4.1bpw`: **`362.9 tok/s`**（`1× 16GB`、`0%` オフロード） · **`482` ソロ / `962` バッチ tok/s**（`2× NVL TP=2`）。
  - `Gemma 4 12B` **`434.1–490.6 tok/s`** · `Gemma 4 31B` **`236.1–247.7 tok/s`**（`1× 16GB`） · `Qwen3-32B` **`184.4–221.8 tok/s`**。
  - `Llama-3.3-70B VTQ_T3`（`1× V100 32GB`、`0%` スピル）: **`63.36 tok/s`**（`T=0.7` EN Code **`48.50 tok/s`**）。

</details>

<details>
<summary><b>詳細データ 3 — Blackwell（<code>sm_120a</code> RTX 50 シリーズ &amp; <code>sm_121a</code> DGX Spark ARM64）Dense/VLM ハイライト</b></summary>

| モデル＆Blackwell レシピ | サイズ | 対象ハードウェア | ロスレス `DFlash` / `DFlash-2` ハイライト |
| :--- | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** — Pure `NVFP4` (`4.50 bpw`) | `14.61 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`1,034.5 tok/s`** *（RTX 5090）* · **`172.6 tok/s`** *（DGX Spark `sm_121a`）* |
| **`Gemma 4 31B Dense`** — Pure `NVFP4` (`4.50 bpw`) | `16.10 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`776.3 tok/s`** ロスレス（`256K` ctx 全 VRAM 常駐） |
| **`Gemma 4 31B Dense`** — `Win16G-DFlash` (`NVFP4+VTQ`) | `11.95 GiB` | `16 GB` コンシューマー（`RTX 5060 Ti / 5080`） | **`261.0 tok/s`**（`0%` オフロード + DFlash + 27L Vision `F16`） |
| **`Gemma 4 31B Dense`** — `Win12G-DFlash` (`NVFP4+VTQ`) | `10.24 GiB` | `12 GB` コンシューマー（`RTX 5070`） | **`228.4 tok/s`**（+ DFlash `VTQ_T3` + 27L Vision `F16`） |
| **`Llama-3.3-70B`** — `Win32G-NVFP4-VTQ` (`Constant-RMS`) | `27.95 GiB` | `1× RTX 5090 32GB` | 単一 32 GB GPU 上で **100% 全 VRAM 常駐**（`+ Llama-3.2-1B NVFP4`） |

</details>

<details>
<summary><b>詳細データ 4 — 最適マルチ GPU トポロジ・ドラフター・品質チートシート</b></summary>

| ハードウェアティア | 推奨 MoE 構成 | 推奨 汎用 Dense 構成 | 重要なポイント |
| :--- | :--- | :--- | :--- |
| **`1× 8 GB`** (`RTX 3070`) | `qwen4-2.2bpw` / `Gemma 4 26B Q4_K_M` | `Gemma 4 12B FITQ_T4` (`5.73 GiB`) | 標準 `1×8192` + `KvTier::Ram` 退避、`VX_MMAP_OFFLOAD=1` で RAM を `1×` に維持 |
| **`1× 12 GB`** (`RTX 3060 / 5070`) | `qwen4-4.2bpw` + `DFlash2` (`VX_RQ_CACHE=1`) | `Gemma 4 12B` (`NVFP4`/`FITQ`) · `Win12G` 31B (`5070`) | 標準 `1×16384`、チャット UI では `--lang-guard auto` の併用を推奨 |
| **`1× 16 GB`** (`V100-16G / 5060 Ti / 5080`) | `V100`: `qwen4-vtq-5.1bpw` (`VR`) | `V100`: `Muse-30B VTQ 4.1bpw` · `50xx`: `Win16G` | 可能な限り `0`-miss 全 VRAM 常駐を維持 |
| **`1× 24–32 GB`** (`3090 / V100-32G / 5090`) | `3090`: `qwen4-4.2bpw` · `V100-32G`: `vtq-5.1bpw` | `3090`: `Muse FITQ 4.5bpw` · `5090`: `Pure NVFP4` / `Llama 70B Win32G` | 同一 GPU ゼロコピー `DFlash2` / `DMTP` |
| **`2× 12–24 GB PCIe`** (`2× 3060 / 3090 / V100`) | **Pure-PCIe `TP+EP`**（`--stages auto`）+ `DFlash2` | `TP=2` NVLink (`V100`) / Pipeline (`--devices 0,1`) | **`PP` よりも `TP+EP` + `DFlash2` を優先**（`+47–80%`、最大 `2×+`） |
| **`4×–6× V100` / `1×–2× A100 80GB`** | `A100`: `qwen4`/`flash` `FITQ-4.2/5.1` · `V100`: `VTQ-3.4/5.1` | `Llama-3.3-70B FITQ` / `VTQ` 全 VRAM 常駐 | `2× A100` `799.8 tok/s` · `6× V100` `4+2` `1,002 tok/s` |

- **ドラフター選定**:
  - **`DFlash2 B=16`**（`qwen4-dflash2-b16` / `flash-dflash2`）: `T=0.0`、コーディング、構造化 JSON、`C8` バッチ処理に最適です。
  - **`DMTP B=16`**（`qwen4-dmtp-b16` / `flash-dmtp-b16`）: `T=0.7` の創作文章生成に最適です（`+16–35%`）。
  - **最小 VRAM 構成**: `VX_DFLASH2_MODEL` を省略すると、`@embedded` / `mtp.vxd` または VRAM `0 MB` の Suffix Decoding 2.0 へフォールバックします。
- **言語・推論品質**（[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)）:
  - 純粋な韓国語チャットには `--lang-guard auto-ko-only`（コード/英語入力時は自動解除）、英語専用には `--lang-guard auto-en`（64K EN ドラフト語彙）を使用します。
  - `--max-think-tokens <N>` または `reasoning_budget_tokens` で長大な思考チェーンの上限を設定できます。

</details>

---

## 事前量子化コンパニオンモデルハブ

投機的ドラフターを同梱した SHA-256 検証済みの厳選バンドルは、Hugging Face の **[`karwin7664`](https://huggingface.co/karwin7664)** で公開しています（全量子化ラダーおよび KL 表は **[docs/MODELS.md](docs/MODELS.md)** を参照してください）。

- **MoE — `Qwen4-35B-A3B` および `Qwen3.8-Flash-Next 125.7B`** *（`vx pull --list` からも取得可能）*:
  - **Ampere `FITQ-128`**: [`Qwen4 FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [`FITQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) · [`Flash-Next 125.7B FITQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [`FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw)
  - **Volta `VTQ 1.0`**: [`Qwen4 VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [`VTQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · [`Flash-Next 120B VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)
  - **Block-16 投機的ドラフター**: [`Qwen4 DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [`Qwen4 DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) · [`Flash-Next DFlash2-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [`Flash-Next DMTP-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)
- **汎用 Dense & VLM（`Muse-Glimmer-30B`、`Gemma 4 12B/31B`、`Qwen3-32B`、`Llama-3.3-70B`）**:
  - **Blackwell `NVFP4` & `NVFP4+VTQ`**: [`BX-Gemma-4-31B-Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`BX-Gemma-4-12B-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`BX-Muse-30B-Win16G`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`BX-Llama-3.3-70B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ)
  - **Ampere `FITQ 1.0` & `FITQ-128`**: [`Muse-30B FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`AX-Gemma-4-12B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) · [`AX-Gemma-4-31B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) · [`AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) · [`AX-Llama-3.3-70B-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)
  - **Volta `VTQ 1.0`**: [`VX-Muse-30B VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [`VX-Gemma-4-12B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) · [`VX-Gemma-4-31B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) · [`VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) · [`VX-Llama-3.3-70B-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)

---

## ドキュメント一覧

| ドキュメント | 内容 |
| :--- | :--- |
| **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | `CX_ARCH_PACKS × CX_MODEL_SCOPE` の 2 軸構成、6 種のフォークプロファイル、コンフリクトゼロのアップストリームマージ手順 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | エンドツーエンド実行パイプライン、3 階層 Moving Market、ウィンドウトラックフック、ディレクトリ構成図 |
| **[docs/MODELS.md](docs/MODELS.md)** | MoE・Dense/VLM・`DFlash2`/`DMTP` の全カタログ、量子化ティア、KL 表、メモリレジーム |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、厳密 vs リラックス保証、および `--opt-in` / `--disable` ルール |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** · **[韓国語](docs/QUALITY_GUIDE.ko.md)** | 異言語文字混入の防止、`--lang-guard`、`--ko-en-penalty`、推奨サンプリングレシピ |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 完全な CLI リファレンス、HTTP サービング制御、および公開 `VX_*` 環境変数カタログ |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** · **[profiles/volta/README.md](profiles/volta/README.md)** | アーキテクチャ別ハードウェアプロファイル、VRAM 予算、トポロジベンチマーク |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 標準化 `sparkDash` / `sparkDash-KO` プロンプトスイートおよび `SHA256SUMS.txt` |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | リリース履歴、コントリビューター検証ゲート、セキュリティポリシー |

---

## ライセンス

**MIT License** — 詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

コンパニオンの Hugging Face チェックポイントは、各アップストリームモデルのライセンスに従います（各モデルリポジトリに同梱されています）。
