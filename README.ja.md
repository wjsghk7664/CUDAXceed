# CUDAXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="docs/RELEASE_NOTES_v1.2.4.ja.md"><img src="https://img.shields.io/badge/Version-v1.2.4-10B981.svg" alt="Version: v1.2.4" /></a>
  <a href="https://wjsghk7664.github.io/CUDAXceed/"><img src="https://img.shields.io/badge/Setup%20Hub-Interactive%20Web%20Guide-0EA5E9.svg" alt="インタラクティブセットアップハブ" /></a>
  <a href="https://karwin7664-xceed-simulator.static.hf.space"><img src="https://img.shields.io/badge/XceedSimulator-Live%20Web%20App-8B5CF6.svg" alt="XceedSimulator Web アプリ" /></a>
  <a href="#アーキテクチャ--モデル対応マトリクス"><img src="https://img.shields.io/badge/GPUs-Volta%20..%20Hopper%20..%20Blackwell%20sm__70..sm__121a%20(%2Bsm__61)-76B900.svg" alt="GPUs: sm_70..sm_121a (+sm_61)" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#xceed-エコシステム12-フォーク-hub-and-spoke-構成"><img src="https://img.shields.io/badge/Forks-12%20Specialized%20(6%20MoE%20%2B%206%20Dense)-0D9488.svg" alt="12 Specialized Forks" /></a>
  <a href="#検証リリースゲート総括"><img src="https://img.shields.io/badge/QA-37%2F37%20H100%20CTest%20%7C%20178%2F178%20E2E%20%7C%20P0%3D0%2FP1%3D0-059669.svg" alt="Verification Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>Xceed エコシステム全体を支える統合 C++20/CUDA アップストリーム推論エンジン — 6 世代すべての NVIDIA アーキテクチャ（Volta <code>sm_70</code>、Turing <code>sm_75</code>、Ampere <code>sm_80/86</code>、Ada <code>sm_89</code>、Hopper <code>sm_90a</code>、Blackwell <code>sm_100a/103a/120a/121a</code>）向けネイティブ特化と Pascal <code>sm_61</code> ポータブル互換を両立し、最先端 MoE/ハイブリッドモデルおよび汎用 Dense/VLM モデルをネイティブ <code>FITQ 2.0</code> とともに単一の標準 <code>vx</code> スイートで実行します。</strong>
</p>

<p align="center">
  <a href="https://wjsghk7664.github.io/CUDAXceed/">インタラクティブセットアップハブ</a> &nbsp;·&nbsp;
  <a href="https://karwin7664-xceed-simulator.static.hf.space">XceedSimulator</a> &nbsp;·&nbsp;
  <a href="#クイックスタート">クイックスタート</a> &nbsp;·&nbsp;
  <a href="#アーキテクチャ--モデル対応マトリクス">対応マトリクス</a> &nbsp;·&nbsp;
  <a href="#xceed-エコシステム12-フォーク-hub-and-spoke-構成">12 フォーク構成</a> &nbsp;·&nbsp;
  <a href="#統合エンジン機能">主要機能</a> &nbsp;·&nbsp;
  <a href="#検証済みマルチアーキテクチャ実測ベンチマークv110">ベンチマーク</a> &nbsp;·&nbsp;
  <a href="#検証リリースゲート総括">QA・レビューゲート</a> &nbsp;·&nbsp;
  <a href="#ドキュメントマップ">ドキュメント</a>
</p>

---

**CUDAXceed v1.1.0** は、全 **12** 個の特化派生リポジトリ **`*Xceed`**（6 種の完全 MoE + Dense）および **`*Xceed-Dense`**（6 種の軽量スタンドアロン Dense/VLM）を決定論的に生成・保守するための公式アップストリーム SSOT（Single Source of Truth）です。

- **単一の標準バイナリスイート（`vx`）**：
  - `vx`、`vx-serve`、`vx-prefill`、`vx-spec`、`vx-tier` で **MoE/ハイブリッドモデル**（`hy4` `Hy4.1-flash`、`qwen4exp`、`mistral5` Nano-95B & Flash-422B、`gemma4` 26B-A4B、`ds41` `DeepSeek-V4.1-Flash`）の検査・計画・チャット・サービング・ベンチマークを一貫して実行します。
  - **汎用 Dense/VLM モデル**（`Muse-Glimmer-1.5-30B`、`Gemma 2/3/4 12B/31B`、`Llama 3/3.3 70B`、`Qwen 2.5/3 32B`、`Phi-3/4`、`EXAONE`、`Mistral`、`Command-R`）も透過的にルーティングし、`FITQ 2.0`、`DFlash-2`、プレフィックスキャッシュを完全互換で提供します。
  - 軽量 `*-Dense` スタンドアロンリポジトリは MoE 翻訳単位を一切含まず、`vx` とともに `vxd` / `txd` / `axd` / `adx` / `hxd` / `bxd` 互換エイリアスを出力します。
- **常に動作する 2 段階実行保証**：
  - **6 つ**のネイティブアーキテクチャパック（`volta`、`turing`、`ampere`、`ada`、`hopper`、`blackwell`）を 1 本のファットバイナリに収録し、実行時に GPU ごとに独立ディスパッチします（`RankRoute` + `PerDeviceOnce`、グローバル静的 CUDA キャッシュゼロ）。
  - 汎用 `portable` パックにより Pascal（`sm_61`）や未特化組み合わせもそのまま動作します（`✅ Portable Compat`）。
- **外部ランタイム依存ゼロと専用量子化コーデック**：
  - 自己完結型 C++20/CUDA Tensor Core PTX/SASS：専用 **`FITQ 2.0`**（`Container v2`、15 コードトレリス、Block-128 A8、Dense/MoE/AVX2、`0 B` スピル）、**`XQ v4.0` + `XQ-KV v2`**（v2.2 / v3.0 と 100% ワイヤ互換：`VXQ v2.1` `80..92`・`ATXQ v2` `96..108` を Dense・MoE・CPU AVX2 INT8 オフロード・`TP=2/4` NVLink・`DFlash-2` に、`TXQ v1` `112..117` を Dense・CPU AVX2 オフロード・`TP=2/4` NVLink・`DFlash-2` に統合；全 `cc_maj >= 7` 向けバリアレス 4-ワープ `VXQ`/`ATXQ` `M=1` `dp4a.u32.s32` + `-kCtrF*sum_a` カーネル、`sm_75+` 直結 `VXQ`/`ATXQ` `INT8 IMMA` プリフィル、1 起動 32-ワープ融合 `FlashAttn+Rot128`、単一 GPU および `TP=2/4` NVLink 全域の 144/160 ブロック分離 `wo`/`ffn_down` 混合精度融合、直結 `HMMA.884` `M=2..32`、ワイド `RMSNorm+Rot128`、`FlashAttn_Glob` ツリー縮約、さらに `head_dim ∈ {128, 256, 512}` と `TP=2/4` NVLink に対応し FP16 プリフィル速度の `98.7%–99.5%` を達成する `O(N)` ゼロ VRAM 展開 FP16 Tensor-Core FlashPrefill と `0 B` 内スタック `GQA4-Shared + Split-KV` 長文デコードを備えたネイティブ `--kv-mode xq2|xq3|xq4` `XQ-KV v2` オンライン平均中心化直交 `R_128` 球面 Lloyd-Max + 不偏 QJL KV 圧縮）、Volta `HMMA.884`、Turing `TuringQ TQ4` `IMMA.8832` ビットスライス `W4A8`/`W4A4`、Ampere `IMMA`/`m16n8k64`、Ada `Ada-Dual-8` `AdaPair-S8` + フルレート `FP8 E4M3/128` QMMA、**Hopper `sm_90a`** ネイティブ **`MXFP8`** WGMMA（`667.0 TFLOPS` H100 / `695.9–700.8 TFLOPS` H200）+ 3-WG ピンポン WGMMA + `2×1` クラスター TMA 2D + 228 KiB FA3/MLA + `W4A8-FP8` + ダブルバッファ SMEM VTQ WGMMA + `P4B coop4` + 2 ランク 128-bit Lamport（`lamport2=0ULP`）+ PDL + 50 MiB L2、**Blackwell** 第 5 世代 `tcgen05`/TMEM（`sm_100a/103a`）、`mxf4nvf4`、単位スケール `MXFP8` `2.00×`、ハードウェア 1D TMA Reduce-Add Split-K（`sm_120a/121a`）および 3 階層 `VRAM ↔ RAM ↔ NVMe SSD` オフロードを内蔵。
  - ロスレス投機デコーディング（`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`）および OpenAI / Anthropic / Responses / Ollama マルチプロトコル HTTP サービングとアトミックな Router Mode ホットスワップに対応。

> [!NOTE]
> **`v1.1.0` + `XQ v4.0` / `XQ-KV v2` および Hopper Cycle 11b / `2× H200` Cycle 2 の主な新機能**：ネイティブ **`XQ v4.0` + `XQ-KV v2`**（v2.2 / v3.0 と 100% ワイヤ互換；`VXQ v2.1` `80..92`・`ATXQ v2` `96..108`・`TXQ v1` `112..117`；`0.5–6.0 bpw` + `XQ-Forge v4.0` Beam-32/LA-6・厳密単調フルヘシアン BCD・144/160 ブロック分離混合ビット＆Proximal Forward-KL ヒーリングにより非重複 OOD-AVG KL を v2.2 比 `-60.7%`〜`-66.1%` 削減；単一 V100 `Qwen3-8B` で `VXQ_T2.0 + VXQ_T4F LMH` **`232.83 tok/s` `M=1` / `1,180.77 tok/s` `C=16` 純デコード**（v3 比 `+15.2%`）、144 ブロック融合 Mixed-`VXQ` `2.25 bpw` **`222.61 tok/s` `M=1` / `1,149.39 tok/s` `C=16`**（`+13.3%`）、Mixed-`TXQ` `2.125 bpw` **`155.10 tok/s` `M=1` / `900.58 tok/s` `C=16`**（`OOD-AVG KL 0.1588`、`0 B` スピル）；`XQ-KV v2` は FP16 プリフィル比 **`98.7%–99.5%`** の `O(N)` ゼロ VRAM 展開 FlashPrefill、`0 B` 内スタック `GQA4-Shared + Split-KV` デコード（`1× V100` `27.5K` で `FP16` KV 比 **`1.45×–1.57×`**、`2× V100 NV2 TP=2` `13.7K` で **`5.08×`**）、`head_dim ∈ {128, 256, 512}`（Gemma4）、`TP=2/4` NVLink および 15 構成の `Qwen3-8B`/`Qwen3-14B` で **`300/300 (100.0%)`** `4K–32K` NIAH を達成；`Qwen3-14B` `v4_b2`（`2.250 bpw`、`4.611 GiB`）は **HumanEval `73.78%`**（`121/164`）、`1× V100` **`125.81 tok/s`** / `2× V100 NV2 TP=2` **`176.59 tok/s`**、コンシューマー **`RTX 3060 12GB` 100% Full-VRAM で `32K` コンテキスト（`4.90 / 5.16 GiB`、`32K` プリフィル `656.9 tok/s`）**を実証；RTX 3060 `gemma4-12b` `VXQ_T2` は `65.92 → 69.46 tok/s`）、ネイティブ **`FITQ 2.0`**（Dense、MoE、TP2、Vision、DFlash-2、8-way AVX2 CPU オフロード）、**`Hopper sm_90a`** ネイティブパック + **`HopperXceed` / `HopperXceed-Dense`** フォーク（12 フォーク構成；**1× H100 80GB SXM5 Cycle 11b & 大規模 MoE W5–W6**：ネイティブ **`MXFP8`** WGMMA **`667.0 TFLOPS`**、`Muse-30B FITQ 2.0` 4K PF `11,951 tok/s` `7.01×`、`NVFP4-SP` 4K PF `12,235 tok/s` `6.58×` & `C=16` `1,248.7`、`Qwen4-35B` 4K PF `23,263 tok/s` & ロスレス `DFlash2` `826.6 tok/s`、`NemoChonk-95B MXFP4` 16K PF `13,254 tok/s` `6.75×` & `MTP` `373.4 tok/s`、さらに単一 H100 `NemoChonk-422B` 32K PF `2,816` / `MTP` `62.7` / `C=16` `152.0` & `DeepSeek-V4.1-Flash` `DSpark` KO `49.1`；**`2× H200 141GB SXM5 NV18` 100% HBM3e フル VRAM Cycle 2**：ネイティブ `MXFP8` **`695.9 / 700.8 TFLOPS`**、`NemoChonk-422B` 16K PF `6,236` / RAW `115.3` / フラグ不要 `C=16` `642.7`（C1 auto-DP 比 `3.81×`）/ `MTP` `166.7`、`DeepSeek-V4.1-Flash` 32K PF `8,227`（`+52.3%`、厳密 `next=` 一致）/ `lamport2=0ULP` RAW `130.0` / ロスレス `DSpark` EN `320.4` & KO `322.4` / `T=0.7` `295.3`）、**40-GPU Silicon Atlas Wave 1–4**（`acc_f32_halved` 動的マイクロプローブ、ハードウェア 1D TMA Reduce-Add Split-K、`sm_120a` `MXFP8` `2.00×`、`sm_90a` WGMMA・`sm_100a/103a` `tcgen05`/TMEM 強化）、**Phase 1 ルーフライン**（`Gemma4Moe` ネイティブ `sm_70`/`sm_120a`、SuperChunk-Auto、ビルド時カーネルスタックラチェット、ロスレス 2-bit ドラフトヘッドプロキシ）、**RTX 3090 リグレッション 7 件修正**、および **コミュニティ PR 3 件**（`#16`、`#17`、`VoltaXceed#76`）を収録。詳細：**[docs/RELEASE_NOTES_v1.1.0.ja.md](docs/RELEASE_NOTES_v1.1.0.ja.md)**・**[docs/BENCHMARKS.ja.md](docs/BENCHMARKS.ja.md)**。

> [!NOTE]
> **スコープ境界**：動画拡散推論（Wan 2.1/2.2 向け **[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)**）は LLM/VLM コア外の独立リポジトリとして保守されます。

---

## クイックスタート

### 1. ビルド

#### Linux（`x86_64`、CUDA 12.8/12.9 または CUDA 13.x、GCC 13+ または Clang 17+）

```bash
# 統合オールアーキテクチャハブビルド（CUDA 12.8/12.9 は Volta sm_70・Turing sm_75 を含む sm_61..sm_121a に対応；
# CUDA 13.x は sm_75..sm_121a を自動対象）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# ローカル GPU 向け高速開発ビルド
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build-native -j

# 12 個の特化フォークプロファイルの任意指定ビルド（例：hopperxceed、turingxceed-dense、hopperxceed-dense）
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=hopperxceed-dense
cmake --build build-dense -j

# ホスト単体ビルドと全ユニットテスト（GPU 不要）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure

# CUDAXceed SSOT から全 12 個の特化リポジトリ（6 MoE + 6 軽量 Dense）を決定論的にエクスポート
python scripts/export_fork.py --target all --dest-root ../fanout --sync-existing
```

#### NVIDIA DGX Spark（`aarch64` / ARM64、GB10 `sm_121a` 128 GB ユニファイドメモリ、CUDA 12.9+）

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real
cmake --build build-spark -j
```

#### Windows（`x64`、Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 または 13.x）

```powershell
# 「x64 Native Tools Command Prompt for VS 2022」から実行（nvcc が PATH に通っていること）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real"
cmake --build build-cuda --parallel 8

# ホスト単体ユニットテスト
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker（Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 マルチアーキテクチャ）

```bash
docker build -t cudaxceed:latest .
# 非ループバックバインド（--host 0.0.0.0）には --api-key が必要（隔離されたローカルコンテナでは --allow-unauthenticated を使用可）
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080 --api-key change-me
```

### 2. 対応マトリクス・カーネル自己診断・プロンプト整合性の確認

```bash
# コンパイル済み アーキテクチャ × モデル 対応マトリクスを表示（--live で各 GPU の実ルート確認、--json - も可）
./build-cuda/vx arch-matrix --live

# 合成 GPU カーネル自己診断（MoE/コア + 汎用 Dense/VLM — 0 失敗が期待値）
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# 標準 sparkDash / sparkDash-KO プロンプトの SHA-256 検証
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. `vx` による各モデルファミリーの取得と実行

#### A. MoE・ハイブリッドモデル（`Hy4.1-flash`、`Qwen4-35B`、`Qwen3.8-Flash-Next 125.7B`、`Mistral 5 95B/422B`、`Gemma 4 26B-A4B`、`DeepSeek-V4.1-Flash`）

```bash
# GPU VRAM に応じたプリセット一覧と Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 ドラフター取得
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# ローカル GPU のプローブおよび VRAM/オフロード計画と有効な実行ティアの確認
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# 対話チャット（厳密ロスレス greedy）
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Responses / Ollama サーバー（自動 Pure-PCIe / NVLink TP+EP + Zero-Copy DFlash2）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 純粋プリフィルベンチマーク（TTFT 分離、f16 KV；高スループットプリフィルカーネル opt-in）
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# オプション：明示的なカーネル opt-in/disable 例（HOBBIT 混合精度有効化または dense2 無効化）
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. 汎用 Dense・VLM モデル（`Muse-Glimmer-1.5-30B`、`Gemma 4 12B/31B`、`Qwen3-32B`、`Llama-3.3-70B`）

```bash
# 自動委譲される統合 OpenAI / Anthropic / Responses / Ollama サーバー（完全 DFlash-2 + プレフィックスキャッシュ）
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# Dense 直接 CLI：Continuous Batching、4-bit FP4-KV、ビジョン VLM、マルチ GPU（FITQ）
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080

# ネイティブ 2/3/4-bit XQ-KV v2（`xq2|xq3|xq4`、GGUF `head_dim=128|256|512`、単一 GPU / PP / TP=2/4 NVLink）
./build-cuda/vx dense serve \
  --model ./models/qwen3_8b_vxq.gguf --max-slots 16 --ctx 4096 \
  --kv-mode xq3 --host 127.0.0.1 --port 8080
```

**V100 と Q4_K。** 単一の SM70 GPU にモデル全体と DFlash が収まり、すべてのレイヤー線形投影が Q4_K である場合、FP16 KV の自動検証モードはアクティブスロット間で 8 行を共有配分します。アクティブスロットが 5 個以上のステップではドラフトをスキップします。

`--kv-f16` では、条件を満たす 33〜192 行の Q4_K プロンプト処理で、レジスタ内で重みを展開する Tensor Core MMQ カーネルを使用します。INT8 KV はデフォルトで従来のプロンプト経路を維持します。`AXD_VOLTA_Q4K_MMQ_INT8=1` を設定すると INT8 KV でも MMQ を試せますが、加算順序が変わるため温度 0 でも生成テキストが変わる場合があります。このスイッチは `AXD_VOLTA_Q4K_TC_INT8` とは独立しています。

Q4_K DFlash ドラフターが有効な場合、デフォルトで Tensor Core を使用します。`AXD_VOLTA_Q4K_DRAFT_TC=0` で従来の演算経路に戻せます。

自動 INT8 KV デコードは GPU へのドラフター確保をスキップし、スロットあたり 1 トークンずつデコードします。ドラフトを行うには `--spec-m 8` のように 2 以上のウィンドウを指定してください。`AXD_VOLTA_Q4K_TC_INT8=1` を設定すると 3〜32 行のデコードで Tensor Core 加速と 8 行自動配分が有効になりますが、温度 0 でも出力テキストが変わる場合があります。

ヘッド幅 128 のマルチスロット INT8 KV サーバーでは、プレフィックスキャッシュの一致長による差異を抑えるため、128 行以下の Q4_K プロンプト処理に同一の Tensor Core 経路を使用します。それより長い処理では単一の大規模行列積を使い、長いプロンプトで数倍高速になります。そのため INT8 KV では、長いプロンプトの一部がすでにキャッシュされている場合に回答が変わることがあります。デフォルトのデコードはアクティブバッチサイズ間でリダクション順序を統一するため、同時リクエストが 4 件以上ではスループットが低下する場合があります。再現性は稼働中のローカルサーバーに対して `python tests/check_dense_batch_parity.py` を実行して確認できます。INT8 KV では不一致が報告されることがあり、`--kv-f16` を用いると稀になりますが完全には排除されません。

#### C. `Hy4.1-flash`（`hy4`）と `DeepSeek-V4.1-Flash`（`ds41`）

```bash
# Hy4.1-flash（220B ハイブリッド Gated-MLA + LatentMoE + 0-VRAM Engram RAM + DFly2.1）
./build-cuda/vx serve /path/to/hy41-flash-vtq.gguf --stages auto --host 127.0.0.1 --port 8080

# DeepSeek-V4.1-Flash（生 HF SafeTensors ディレクトリ、VTQ GGUF v3、または .vxds シャード）
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

---

## アーキテクチャ × モデル対応マトリクス

[`src/arch/execution_tier.h`](src/arch/execution_tier.h) から直接生成されます。ローカルバイナリではいつでも **`vx arch-matrix`**（または `vx arch-matrix --json -`）で確認可能です：

| モデルファミリー（代表モデル） | Volta（`sm_70`：V100 / Titan V） | Turing（`sm_75`：RTX 6000/8000 / 2080 Ti / T4） | Ampere（`sm_80/86`：A100 / CMP 170HX / RTX 30） | Ada（`sm_89`：RTX 4060–4090 / L40S / 6000 Ada） | Hopper（`sm_90a`：H100 / H200 / GH200） | Blackwell（`sm_100a/103a/120a/121a`：B200 / B300 Ultra / RTX 50 / Spark） | Pascal（`sm_61`） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Universal Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama-3.3 70B, Qwen3-32B)* | ⭐ **ネイティブ特化**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`、`TP=2/4`、50L Vision | ⭐ **ネイティブ特化**<br>`TuringQ TQ4` `IMMA.8832`、`IMMA.8816`、`HMMA.1688`（`<=64 KiB` SMEM） | ⭐ **ネイティブ特化**<br>`FITQ 2.0` / `FITQ 1.0` & `FITQ-128` `IMMA`、INT4 TC、3-Way ハイブリッド、`DFlash-2` | ⭐ **ネイティブ特化**<br>`Ada-Dual-8`：`AdaPair-S8` IMMA + フルレート `FP8 E4M3/128` + 適応 L2 | ⭐ **ネイティブ特化**<br>ネイティブ **`MXFP8`**（`667–701 TFLOPS`）、`FITQ 2.0` `wgmma.s8`、`W4A8-FP8` WGMMA、228 KiB FA3/FP8-KV、`2×1` クラスター TMA 2D + PDL、50 MiB L2 | ⭐ **ネイティブ特化**<br>`sm_100a/103a` `tcgen05`/TMEM（227 KiB）· `sm_120a/121a` `NVFP4`、`MXFP8` 2×、TMA Reduce-Add | ✅ **ポータブル互換**<br>汎用 GGUF & 逆量子化 TC/SIMT |
| **`hy4` ハイブリッド MLA + LatentMoE**<br>*(Hy4.1-flash 220B + Engram + DFly2.1)* | ⭐ **ネイティブ特化**<br>`HMMA.884` / DirectRegBook `VTQ`、Lamport Hier-6、`DFly2.1` | ⭐ **ネイティブ特化**<br>`IMMA.8816` / `HMMA.1688`（`<=32 KiB/CTA`）、`VTQ`+`FITQ`、`DFly2.1` | ⭐ **ネイティブ特化**<br>`IMMA.16832` / `HMMA.16816` `cp.async`、Lamport NVLink、CUDA Graph | ⭐ **ネイティブ特化**<br>`AdaPair-S8` + `FP8 E4M3` プリフィル + 17.7 MiB SWA L2 常駐 | ⭐ **ネイティブ特化**<br>`FITQ 2.0` + `W4A8-FP8`/`MXFP8` WGMMA + 228 KiB MLA + TMA + PDL + 50 MiB L2 | ⭐ **ネイティブ特化**<br>`MXFP8`/`VTQ`/`FITQ` Gated-MLA + LatentMoE + `DFly2.1` | ✅ **ポータブル互換**<br>汎用 CUDA フォールバック |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **ネイティブ特化**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`、3 階層オフロード、`DFlash2`/`MTP` | ⭐ **ネイティブ特化**<br>`IMMA.8816/8832` `FITQ-128` & `HMMA.1688` GDN/QSA | ⭐ **ネイティブ特化**<br>`FITQ 2.0` / `FITQ-128` `IMMA`、PCIe/NVLink `TP+EP`、`1×RAM mmap` | ⭐ **ネイティブ特化**<br>`Ada-Dual-8`：IMMA `FITQ`/`VTQ` + 適応 L2 常駐 | ⭐ **ネイティブ特化**<br>`FITQ 2.0` / `FITQ-128` 2-WG WGMMA + QSA WGMMA + Q8 V2 + TMA + PDL + NVLink 4.0 | ⭐ **ネイティブ特化（`sm_120a/121a`）** · ✅ **ポータブル互換（`sm_100a/103a`）**<br>第 5 世代 `NVFP4`/`MXFP4`（`mxf4nvf4`）+ `MXFP8`/`VTQ` MoE | ✅ **ポータブル互換**<br>汎用 TC / `__dp4a` フォールバック |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B & Flash-422B)* | ⭐ **ネイティブ特化**<br>`VTQ 1.0` `HMMA.884`、非対称 `TP+EP` | ⭐ **ネイティブ特化**<br>`FITQ 1.0` `IMMA.8816` + `HMMA.1688` MQA/Linear | ⭐ **ネイティブ特化**<br>`FITQ 1.0` `128×128 IMMA`、`LL128-F16` Host-Ring、`0 B` スピル | ⭐ **ネイティブ特化**<br>IMMA `FITQ 1.0` + 適応 L2 常駐 | ⭐ **ネイティブ特化**<br>グループ化 `MXFP4` `W4A8-FP8` 2-WG WGMMA + FP16 密重みシャドウプール（`R>=8`、Graph 安全）+ フラグ不要 `TP+EP` auto-DP バイパス + Pack 5J NM ZeroSkip + NVLink 4.0 | ⭐ **ネイティブ特化（`sm_120a/121a`）** · ✅ **ポータブル互換（`sm_100a/103a`）**<br>第 5 世代 `MXFP4`/`NVFP4` & `MXFP8` + Flash-422B 可変 `ffn_exp_ff` | ✅ **ポータブル互換**<br>汎用 FP16/逆量子化フォールバック |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ⭐ **ネイティブ特化**<br>ネイティブ `sm_70` `HMMA.884` + FlashPrefill + `DFlash B=16` | ⭐ **ネイティブ特化**<br>ネイティブ `sm_75` `HMMA.1688` + `DFlash B=16` | ⭐ **ネイティブ特化**<br>ネイティブ `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ⭐ **ネイティブ特化**<br>ネイティブ `sm_89` SWA+Global `K==V` + `DFlash B=16` + 適応 L2 | ⭐ **ネイティブ特化**<br>`FITQ 2.0` + `W4A8-FP8` WGMMA + FA3 + TMA + PDL + 50 MiB L2 | ⭐ **ネイティブ特化（`sm_120a/121a`）** · ✅ **ポータブル互換（`sm_100a/103a`）**<br>ネイティブ `sm_120a/121a` `MXFP8`/`mxf4nvf4`/`IMMA` + フルレート FlashPrefill + `DFlash B=16` | ✅ **ポータブル互換**<br>汎用 FP16/逆量子化フォールバック |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **ネイティブ特化**<br>`HMMA.884` Reg-FP8/MXFP4、ゼロシリアルマルチ GPU | ✅ **ポータブル互換**<br>汎用 CUDA フォールバック | ⭐ **ネイティブ特化**<br>`IMMA` + `cp.async` CSA2 + TP2 Graph + 40 MB L2 常駐 | ⭐ **ネイティブ特化**<br>`HMMA.16816` + 72 MiB L2 常駐 + ホストマップ `LL128` | ⭐ **ネイティブ特化**<br>ダブルバッファ SMEM VTQ WGMMA + `P4B coop4` ゼロスピル + 2 ランク 128-bit Lamport（`lamport2=0ULP`）+ `Ds41GpuKvSlab` + 228 KiB MLA + `pf_super=16384` | ⭐ **ネイティブ特化（`sm_120a/121a`）** · ✅ **ポータブル互換（`sm_100a/103a`）**<br>第 5 世代 `MXFP4`/`NVFP4` & フルレート `MXFP8` CED MoE | ✅ **ポータブル互換**<br>汎用 CUDA フォールバック |

---

## Xceed エコシステム：12 フォーク Hub-and-Spoke 構成

全 12 個の特化フォークは 2 本の直交 CMake 軸（**`CX_ARCH_PACKS`** × **`CX_MODEL_SCOPE`**、`all` 対 `dense`）により `scripts/export_fork.py` を通じて本 SSOT から決定論的にエクスポートされます：

```mermaid
flowchart TD
  HUB["CUDAXceed v1.1.0 — アップストリーム SSOT ハブ\nVolta sm_70 · Turing sm_75 · Ampere sm_80/86 · Ada sm_89 · Hopper sm_90a · Blackwell sm_100a/103a/120a/121a (+Pascal sm_61)\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["フル MoE + Dense フォーク 6 種 (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · FITQ 2.0 / VTQ 1.0 · HMMA.884"]
    TX["TuringXceed\nsm_75 · TuringQ TQ4 · IMMA.8832"]
    AX["AmpereXceed\nsm_80/86 · FITQ 2.0 / 1.0 · IMMA"]
    ADX_M["AdaXceed\nsm_89 · Ada-Dual-8 (IMMA+FP8)"]
    HX["HopperXceed\nsm_90a · WGMMA · MXFP8 · W4A8-FP8"]
    BX["BlackwellXceed\nsm_100a/103a/120a/121a · tcgen05 / NVFP4"]
  end

  subgraph DENSE["軽量スタンドアロン Dense/VLM フォーク 6 種 (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vxd + vx)\nsm_70 · FITQ 2.0 / VTQ 1.0 · TP=2/4"]
    TXD["TuringXceed-Dense (txd + vx)\nsm_75 · TuringQ TQ4 · 64 KiB SMEM"]
    AXD["AmpereXceed-Dense (axd + vx)\nsm_80/86 · FITQ 2.0 / 1.0 · INT4 TC"]
    ADXD["AdaXceed-Dense (adx + vx)\nsm_89 · Ada-Dual-8 · 適応 L2"]
    HXD["HopperXceed-Dense (hxd + vx)\nsm_90a · FITQ 2.0 · MXFP8 · 228 KiB FA3"]
    BXD["BlackwellXceed-Dense (bxd + vx)\nsm_100a/103a/120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["コンパニオン量子化・チューニングツール"]
    T1["Morrowmake/fitq (FITQ 2.0) · XQ (VTQ) · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & TX & AX & ADX_M & HX & BX
  HUB --> VXD & TXD & AXD & ADXD & HXD & BXD
  T1 --- HUB
```

### 全 12 特化派生リポジトリおよびプロファイル（`v1.1.0`）

| フォークプロファイル / リポジトリ | 対象 GPU アーキテクチャ | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | 出力バイナリ |
| :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *（既定ハブ）* | nvcc 対応全 SM（`sm_61..sm_121a`） | `all` *（自動フィルタ）* | `all` *（MoE + Dense）* | `vx`、`vx-serve`、`vx-prefill`、`vx-spec`、`vx-tier` |
| **`voltaxceed`**（`VoltaXceed`） | Volta `sm_70` *（V100 / Titan V、CUDA 12.8–12.9）* | `volta;portable` | `all` | `vx` *（+ スイート）* |
| **`turingxceed`**（`TuringXceed`） | Turing `sm_75` *（Quadro RTX 6000/8000 / 2080 Ti / T4）* | `turing;portable` | `all` | `vx` *（+ スイート）* |
| **`amperexceed`**（`AmpereXceed`） | Ampere `sm_80;sm_86` *（A100 / CMP 170HX / RTX 30）* | `ampere;portable` | `all` | `vx` *（+ スイート）* |
| **`adaxceed`**（`AdaXceed`） | Ada `sm_89` *（RTX 4060–4090 / L40S / RTX 6000 Ada）* | `ada;ampere;portable` | `all` | `vx` *（+ スイート）* |
| **`hopperxceed`**（`HopperXceed`） | Hopper `sm_90a` *（H100 SXM5/PCIe/NVL / H200 / GH200）* | `hopper;ampere;portable` | `all` | `vx` *（+ スイート）* |
| **`blackwellxceed`**（`BlackwellXceed`） | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *（B200 / B300 Ultra / RTX 50 / Spark）* | `blackwell;ampere;portable` | `all` | `vx` *（+ スイート）* |
| **`voltaxceed-dense`**（`VoltaXceed-Dense`） | Volta `sm_70` *（軽量 Dense/VLM 専用）* | `volta;portable` | `dense` *（MoE TU なし）* | `vxd` + `vx` エイリアス |
| **`turingxceed-dense`**（`TuringXceed-Dense`） | Turing `sm_75` *（軽量 Dense/VLM 専用）* | `turing;portable` | `dense` *（MoE TU なし）* | `txd` + `vx` エイリアス |
| **`amperexceed-dense`**（`AmpereXceed-Dense`） | Ampere `sm_86;sm_80` *（軽量 Dense/VLM 専用）* | `ampere;portable` | `dense` *（MoE TU なし）* | `axd` + `vx` エイリアス |
| **`adaxceed-dense`**（`AdaXceed-Dense`） | Ada `sm_89` *（軽量 Dense/VLM 専用）* | `ada;ampere;portable` | `dense` *（MoE TU なし）* | `adx` + `vx` エイリアス |
| **`hopperxceed-dense`**（`HopperXceed-Dense`） | Hopper `sm_90a` *（軽量 Dense/VLM 専用）* | `hopper;ampere;portable` | `dense` *（MoE TU なし）* | `hxd` + `vx` エイリアス |
| **`blackwellxceed-dense`**（`BlackwellXceed-Dense`） | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *（軽量 Dense/VLM 専用）* | `blackwell;ampere;portable` | `dense` *（MoE TU なし）* | `bxd` + `vx` エイリアス |

> **Blackwell データセンター明示ビルド（`B200` / `B300 Ultra`）**：既定リリースビルドは `sm_70..sm_120a`（`BlackwellXceed*` は x86_64 既定 `120a-real` / ARM64 既定 `121a-real`）を対象とし、`sm_100a` / `sm_103a`（`B200` / `B300 Ultra`）は `-DVX_CUDA_ARCH="100a-real;103a-real"` による明示的オプトインでビルドします。

---

## 統合エンジン機能

| 柱 | 内蔵機能の概要 |
| :--- | :--- |
| **ネイティブ量子化コーデックと 70+ 重みフォーマット** | 専用 **`XQ v4.0` + `XQ-KV v2`**（v2.2 / v3.0 と 100% ワイヤ互換：`VXQ v2.1` `80..92`・`ATXQ v2` `96..108` — Dense・MoE・CPU AVX2 INT8 オフロード・`TP=2/4` NVLink・`DFlash-2`；`TXQ v1` `112..117` — Dense・CPU AVX2・`TP=2/4`・`DFlash-2`；144/160 ブロック分離 `wo`/`ffn_down` 融合、`XQ-Forge v4.0`、`head_dim ∈ {128, 256, 512}` `TP=2/4` `O(N)` プリフィル + `GQA4-Shared Split-KV` `XQ-KV v2`）、**`FITQ 2.0`**（`Container v2`、15 トレリスコード + Plain8 + Block-128 A8 + 8-way AVX2 CPU オフロード）、Volta `VTQ 1.0`、Turing `TuringQ TQ4`、公式 `FITQ 1.0`、`FITQ-128`、Hopper **`MXFP8`**（`667.0–700.8 TFLOPS`）/`W4A8-FP8`/`FP8-E4M3-KV`、Blackwell `NVFP4`/`MXFP4`/`MXFP8`、`NL3`/`NL4`、30+ GGUF、生 SafeTensors |
| **ロスレス投機デコーディングと品質ガード** | 厳密ロスレス既定（`--mode default`）、`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`、ロスレス 2-bit ドラフトヘッドプロキシ & 融合 `topk_sliced`、Grammar Jump-Forward、`--lang-guard`、`--ko-en-penalty`、`--reasoning-replay` |
| **3 階層メモリ・KV キャッシュ・異種マルチ GPU** | `VRAM ↔ RAM ↔ NVMe`、3-Way ハイブリッド、1× `mmap`、PCIe/NVLink `TP+EP`/`PP`/`Peer`/`Hybrid`、SuperChunk-Auto、10 種の KV モード（`FP8-E4M3`・Paged Radix FP4 KV・平均中心化 `2/3/4-bit` `XQ-KV v2` 含む）、`HiCache`、クロスアーキテクチャ `RankRoute` + `PeerLinkPolicy` + Silicon Atlas 動的フューズプローブ |
| **本番向けマルチプロトコルサービングと VLM** | OpenAI（`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`）、Anthropic（`/v1/messages`、`/count_tokens`）、Ollama（`/api/*`）、Prometheus（`/metrics`）、アトミック Router Mode ホットスワップ、Muse `to=self` 推論分離、27L/50L Vision、実行時 LoRA |

---

## 検証済みマルチアーキテクチャ実測ベンチマーク（`v1.1.0`）

以下の全数値は定格フル TDP の実機ハードウェア **14 物理リグ / 15 マスターサマリープロファイル**（**6 世代ネイティブアーキテクチャ**全域）上で直接実測したものであり、標準 **`sparkDash`（英語）+ `sparkDash-KO`（韓国語）**、TTFT 分離 `vx-prefill`、ウォームアップ除外の Best-of-3（`--reps 4`；注記部は Best-of-2）、および厳密ロスレス検証（`--no-relax`）に基づいています。全リグ詳細実測表は **[docs/BENCHMARKS.ja.md](docs/BENCHMARKS.ja.md)** を参照してください。

### 1. クロスアーキテクチャ検証ハイライト（単一 GPU・マルチ GPU）

| アーキテクチャ & ハードウェア | モデル・量子化 / 配置 | 純粋プリフィル（`4K / 16K / 32K`, `tok/s`） | ロスレス RAW `T=0.0`（`mean / max tok/s`） | ロスレス投機 `T=0.0`（`mean / max tok/s`, `E[τ]`） | マルチユーザーサービング / 収束 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Volta `sm_70`**<br>`1× / 2× V100`（`FITQ 2.0`） | **`Muse-Glimmer-1.5-30B`**<br>**`FITQ 2.0`** *（フル VRAM & 64 コア EPYC AVX2 オフロード）* | 1× 4K：**`626.2`** *（4.11×）*<br>2× TP2 4K：**`1,133.3`** *（3.82×）* | 1× `M=1`：**`51.80`** *（2.49×）*<br>2× TP2：**`74.39`** *（2.39×）* | — | 1× `C=2` **`55.90/75.60`** · `C=8` **`78.65`** · AVX2 オフロード **`9.60`**（`22.9×`）、`0 B` スピル |
| **Volta `sm_70`**<br>`6× V100-SXM2-16GB`（`NV2 4+2`） | **`Hy4.1-flash`（`220B`）**<br>`VTQ 3.1 bpw` *（100% HBM2 + RAM Engram）* | **`1,741.8 / 1,585.3 / 1,488.6`**<br>*（8K：`1,656.2`）* | **`85.47 / 87.55`** | `DFly2.1`：**`130.46 / 180.91`**<br>*（`E[τ]` `3.51 / 5.77`）* | 6 サイクル収束、`CUPTI dropped=0` |
| **Volta `sm_70`**<br>`1× V100`（`16G SXM2` / `32G PCIe`） | **`Muse-Glimmer-1.5-30B`**<br>`VTQ T3.5`（16G）/ `VTQ T4`（32G） | 32G：**`1,351.4 / 1,265.4 / 1,100.1`** | 16G：**`41.89 / 42.50`**<br>*（C1 `25.33` 比 +65.4%）* | `DFlash2`：16G **`192.72 / 322.72`**<br>32G **`180.38 / 339.94`** *（`E[τ]` `15.94`）* | 32G `C=16` 合計 **`420.29`** / 純粋 **`544.76`** |
| **Turing `sm_75`**<br>`1× / 2× Quadro RTX 6000 24GB` | **`Gemma-4-12B`** `VTQ`（1×）· **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw`（2×） | 12B：**`1,623.4 / 1,250.7 / 940.6`**<br>95B：**`2,032.8 / 2,007.7 / 1,970.7`** | 12B：**`56.64 / 57.77`**<br>95B：**`127.39 / 137.63`** | 12B `DFlash2`：**`218.13 / 358.35`**<br>95B `MTP`：**`138.12 / 161.68`** | `TuringQ TQ4` `W4A4` **`190.3 T`** GEMM / **`156.5 T`** E2E（`cos >= 0.999978`、`0 B` スピル） |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`NemoChonk-Flash-422B`**<br>`FITQ 1.0 + MTP-MXFP4` *（100% HBM2e）* | **`4,124.2 / 3,856.9 / 3,845.5`**<br>*（VTQ C4 `3,354.1` 比 +23.0%）* | **`81.27 / 82.98`** | `MTP`：**`176.18 / 254.28`**<br>*（`E[τ]` `4.45 / 7.29`）* | `C=16` **`1,194.81`** / オーバーラップ **`1,282.02`**、`CUPTI dropped=0`、`0 B` スピル |
| **Ampere `sm_80`**<br>`1× / 2× A100-SXM4-80GB NV12` | **`Hy4.1-flash`（`220B`）**<br>`VTQ 3.1 bpw` *（100% HBM2e + RAM Engram）* | 1×：**`2,444.0 / 2,358.4 / 2,298.0`**<br>2×：**`3,980.1 / 3,791.1 / 3,636.6`** | 1×：**`75.80 / 76.44`**<br>2×：**`94.59 / 95.97`** | `DFly2.1 v2`：1× **`101.05 / 157.11`**<br>2× **`137.55 / 217.53`** *（`E[τ]` `6.27`）* | 10 サイクル収束、100% CUDA Graph、`CUPTI dropped=0` |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`DeepSeek-V4.1-Flash-1214`**<br>`VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** | `DSpark`：**`128.02 / 160.84`**<br>*（`E[τ]` `5.58 / 6.54`）* | C5 収束（C4→C5 `<0.5%`）、`CUPTI dropped=0` |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB`（`350W`） | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B：**`2,555.9 / 2,026.8 / 1,556.7`**<br>*（C1 比 8.72× / 11.74×）* | Q4：**`174.69 / 228.75`**<br>G4：**`89.83 / 104.36`** | Q4 `DFlash2/DMTP`：**`331.72/508.00`** & **`356.09/482.89`** · G4：**`118.97 / 221.54`** | Q4 `C=16` **`1,803.87 / 1,999.37`** · Muse `C=16` **`1,328.76 / 1,800.91`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *（Win11 WDDM）* | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` ハイブリッド | Q4：**`3,120.3 / 3,415.5 / 3,410.7`**<br>Muse：**`1,043.1 / 936.4 / 847.0`** | Q4：**`68.66 / 69.86`**<br>Muse：**`16.31 / 16.48`** | Q4 `DFlash2`：**`140.35 / 203.38`**<br>Muse `DFlash2`：**`75.69 / 125.91`** | デュアル NUMA AVX2 ハイブリッドオフロード + WDDM 安全 |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB`（`450W`） | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4：**`14,407.3 / 16,522.1 / 17,272.2`**<br>G12B：**`9,258.1 / 7,825.8 / 6,544.4`** | Q4：**`222.97 / 296.30`**<br>G12B：**`111.58 / 112.39`** | Q4：**`490.15 / 772.35`** · G12B：**`603.87 / 916.40`** · Muse：**`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** |
| **Ada `sm_89`**<br>`1× RTX 4060 Ti 16GB`（`165W`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`4,786.2 / 5,263.2 / 5,294.9`**<br>G12B：**`2,615.7 / 2,192.8 / 1,802.8`** | Q4：**`96.92 / 134.98`**<br>G12B：**`37.26 / 37.43`** | Q4：**`221.31 / 322.25`** · G12B：**`218.97 / 312.34`** · Muse：**`150.38 / 238.36`** | G12B `C=16` **`987.41 / 1,054.13`** |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *（Cycle 11b）* | **`Muse-30B`** `FITQ 2.0` / `NVFP4-SP` · **`Qwen4-35B`** `FITQ 3.4bpw` · **`NemoChonk-95B`** `MXFP4` | FITQ2：**`11,951.1 / 10,899.1 / 9,839.0`** *（7.01×）*<br>NVFP4：**`12,235.0 / 10,956.6 / 9,896.4`** *（6.58×）*<br>Q4：**`23,263.0 / 22,159.8 / 21,673.6`** · 95B：**`12,682.7 / 13,254.2 / 12,777.2`** *（6.75×）* | FITQ2：**`133.58`** · NVFP4：**`127.74`** *（5.81×）*<br>Q4：**`288.34`** · 95B：**`203.62`** *（オプトイン `213.30`）* | Q4 `DFlash2-B16`：EN Struct **`826.55`**（`E[τ]=8.47`）、Code **`760.91`**（`8.47`）、JSON-G **`529.51`**（`4.98`）、KO **`817.51`**（`8.47`）· 95B `MTP`：Code **`373.43`**（`3.10`）/ Struct **`292.12`**（`2.65`） | `C=16` FITQ2 **`908.65/1,036.84`**（`6.59×`）· NVFP4 **`1,106.24/1,248.65`** · Q4 **`933.01/1,123.32`** · 95B **`897.27/998.10`** · `MXFP8` **`667.0 TFLOPS`**、`CUPTI dropped=0`、`STL=0` |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *（大規模 MoE オフロード W5–W6）* | **`NemoChonk-422B`** `MXFP4` *（32.3–34.4% HBM3）* · **`DeepSeek-V4.1-Flash`** `VTQ-T3` *（70.7–84.1% S3-FIFO ヒット + Engram）* | 422B：**`1,179.7 / 2,332.9 / 2,815.6`** *（2.30×）*<br>DS4.1：**`1,049.3 / 1,486.5 / 1,547.4`** *（mmap `1,681.3`）* | 422B：**`33.52`** *（1.43×）*<br>DS4.1：Struct **`38.25`** / Code **`23.52`** | 422B `MTP`：EN Struct **`61.09`**（`2.67`）/ KO Code **`62.74`**（`3.43`）· DS4.1 `DSpark`：EN Struct **`44.46`**（`6.35`）/ KO Struct **`49.08`**（`6.35`） | 422B `C=16` **`103.01/151.97`**（`noimma 157.26`）· DS4.1 `C=8` **`50.31/56.27`** · `CUPTI dropped=0` |
| **Hopper `sm_90a`**<br>`2× H200 141GB SXM5 NV18` *（100% HBM3e Cycle 2）* | **`NemoChonk-422B`** `MXFP4`（`TP+EP-2`）· **`DeepSeek-V4.1-Flash`** `VTQ-T3`（`TP+EP-2`、`0` コールド + Engram） | 422B：**`6,023.7 / 6,235.8 / 6,103.9`**<br>DS4.1：**`6,241.0 / 7,920.9 / 8,227.0`** *（厳密 `next=`、`+52–56%`）* | 422B：**`115.33`**（`45 ms`）<br>DS4.1：**`130.00`**（`38 ms`、`lamport2=0ULP`） | 422B `MTP`：EN Struct **`166.72`**（`2.70`）/ Code **`147.64`**（`2.44`）· DS4.1 `DSpark`：EN Struct **`320.41`**（`6.35`）/ KO Struct **`322.38`**（`6.35`）/ KO Code **`305.03`**（`6.51`）/ `T=0.7` **`295.26`** | 422B フラグ不要 `C=16` **`578.54/642.69`**（`411 ms`、C1 auto-DP 比 `3.81×`）· DS4.1 `C=8` **`80.14/81.10`** · `MXFP8` **`695.9/700.8 TFLOPS`**、`CUPTI dropped=0` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB`（`600W`） | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4：**`20,603.3 / 23,962.8 / 25,670.0`**<br>Muse：**`11,879.7 / 10,921.7 / 10,047.4`** | Q4：**`282.96 / 369.35`**<br>G31B：**`76.23 / 76.79`** · 70B：**`47.01`** | Q4 `DFlash2/DMTP`：**`552.28/866.72`** & **`590.16/818.73`** · G31B：**`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **Blackwell `sm_120a`**<br>`1× RTX 5060 Ti 16GB`（`180W`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`5,890.7 / 6,542.6 / 6,606.4`**<br>G12B：**`4,967.3 / 3,746.6 / 2,527.3`** | Q4：**`128.58 / 175.95`**<br>G12B：**`56.18 / 56.56`** | Q4：**`253.45 / 372.90`** · G12B：**`302.08 / 441.16`** · Muse：**`204.66 / 320.96`** | `C=16` G12B **`2,217.32/2,347.56`** · Q4 **`1,482.06/1,649.53`** |
| **Blackwell `sm_120a`**<br>`2× RTX 5090 64GB` *（PCIe 5.0 x8）* | **`NemoChonk-Flash-422B`**<br>`MXFP4 184.2 GiB + MTP-MXFP4` *（swap=0）* | **`1,427.9 / 2,626.1 / 3,010.0`**<br>*（4K ctx4k：`1,487.8`、C1 比 2.50×）* | C4B-LRU：**`30.52`** Struct / **`29.25`** Code | `MTP`：**`36.46`** Struct（`8.10×`）/ **`34.24`** Code（`7.54×`）/ **`30.87`** JSON-Guided | `C=16` RAW **`76.11 / 96.39`**、`CUPTI dropped=0` |

---

## 検証・リリースゲート総括

| 検証ゲート | 検証結果 |
| :--- | :--- |
| **Linux 7 アーキテクチャ CUDA & Hopper `sm_90a` ゲート（`v1.1.0` + Cycle 11b / H200 Cycle 2、GCC 13.3 + CUDA 12.9、`-DVX_WERROR=ON`）** | **37/37 CTest**（H100 `47.02 s`）、Cycle 11b `vx dense kcheck` **`0 failure(s)`**、H100 および `2× H200` 両 GPU `vx gpu-kcheck --synthetic` Hopper **`0 failure(s)`**（`hopper sm_90a ds41` `0 failure(s)` および Test 17 ネイティブ **`MXFP8`** WGMMA **`667.0 TFLOPS`** H100 / **`695.9–700.8 TFLOPS`** H200 含む）、`CUPTI dropped=0`、`SW/HW Thermal Slowdown = 0 us`、WGMMA `STL=0`、FITQ 2.0 `0 B` スピル（`sm_70`/`sm_86` `296` Dense + `119` MoE カーネル）、`12/12` フォークエクスポート自己検証合格 |
| **Linux 6 アーキテクチャ CUDA 12.9 基準（`v1.0.0`、`70;75;80;86;89;120a`）** | **247/247 ターゲット**、0 エラー、0 警告、**30/30 CTest**、`119,938` カーネル（静的 SMEM >64 KiB `0` 件） |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`）** | **236/236 ターゲット**、0 エラー、0 警告、**30/30 CTest** |
| **実機 GPU カーネル自己診断** | Tesla V100（`sm_70`）、RTX 3060（`sm_86` WDDM）、H100 SXM5 および `2× H200` SXM5（`sm_90a`）で **0 失敗**（`vx gpu-kcheck --synthetic`・`vx dense kcheck`） |
| **3-Lane 実運用 E2E QA（`0 failed`）** | **178/178 合格**：Lane A Mock Linux+Windows（`39/39`）、Lane B 実機 V100（`48/48` Gemma 4 31B+Vision+DFlash2 & `44/44` Qwen4-35B+DFlash2）、Lane C 実機 Windows 11 RTX 3060 WDDM（`47/47` Muse 30B+DFlash2） |
| **Codex PR レビューゲート v2.1（`gpt-6.3-astra`）** | 全マイルストーンおよび最終リリース diff で有界ラウンド（`max`/`high`, `-s read-only`）→ **`P0=0 / P1=0`** |
| **ライセンス・帰属衛生** | **MIT ライセンス**（[LICENSE](LICENSE)）+ [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（`Morrowmake/fitq`、`sparkDash`、`VTQ`、`stb`、Hopper）+ 禁止ライセンス検査 **0 ヒット** |

---

## 事前量子化コンパニオンモデルハブ

<!-- XCEED_HF_MODELS_START -->
SHA-256 検証済み・投機ドラフター同梱の厳選チェックポイントは Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) で公開しています — 全 **178** 件（公開済み **178** 件 · アップロード中 **0** 件；4 言語完全カタログ：**[docs/MODELS.ja.md](docs/MODELS.ja.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)**）：

| モデルファミリー | チェックポイント数 | フォーマット | 主要チェックポイント（Standard・Uncensored） |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.ja.md#1-nemochonk-flash-422b) | **6** (`6` 公開済み) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **標準**: **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)<br>**Uncensored**: [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) |
| [**Hy4.1-flash (220B)**](docs/MODELS.ja.md#2-hy41-flash-220b) | **8** (`8` 公開済み) | `Shared`, `VTQ 1.0` | **標準**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.ja.md#3-deepseek-v41-flash-1214) | **8** (`8` 公開済み) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` | **共有 / Engram**: [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) · [Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)<br>**標準**: [FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) · [FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) · [FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) · **Uncensored**: **[VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3)** |
| [**NemoChonk-Nano-95B**](docs/MODELS.ja.md#4-nemochonk-nano-95b) | **18** (`18` 公開済み) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **標準**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)<br>**Uncensored**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.ja.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` 公開済み) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` | **標準**: [FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) · [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) · **ドラフター**: [DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)<br>**Uncensored**: [FITQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [FITQ 4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) · [Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) |
| [**Qwen4-35B-A3B**](docs/MODELS.ja.md#6-qwen4-35b-a3b) | **39** (`39` 公開済み) | `XQ v4.0`, `FITQ 2.0`, `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` | **標準**: [FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) · [FITQ-128 3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) · [FITQ-128 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · **ドラフター**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)<br>**Uncensored**: [FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw) · [FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw) · [FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.ja.md#7-gemma-4-26b-a4b-moe) | **5** (`5` 公開済み) | `FITQ 1.0` | **標準**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) |
| [**汎用 Dense & VLM**](docs/MODELS.ja.md#8-universal-dense--vlm) | **65** (`65` 公開済み) | `XQ v4.0`, `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` | **標準**: [Muse-30B FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Muse-30B FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw) · [Muse-30B NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) · [Muse-30B VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [Gemma-4-31B NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [Gemma-4-12B NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [Llama-3.3-70B](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [Qwen3-32B](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)<br>**Uncensored**: [Muse-30B Unc FITQ2 12G](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full) · [Muse-30B Unc FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Muse-30B Unc NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) · [Gemma-4-31B Unc VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) · [Gemma-4-12B Unc NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) · [Llama-3.3-70B Unc](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) · [Qwen3-32B Unc](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) · [G4-MeroMero-v2-31B](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) |

- **全 178 チェックポイント 4 言語完全カタログ**：**[docs/MODELS.ja.md](docs/MODELS.ja.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · `vx pull --list` から VRAM 別プリセットを取得可能。
- **双方向自動同期**：`python scripts/sync_hf_catalog.py --fetch-live --with-sizes --sync-github` により GitHub カタログと Hugging Face モデルカードを常に同期できます。
<!-- XCEED_HF_MODELS_END -->

---

## ドキュメントマップ

| ドキュメント | 内容 |
| :--- | :--- |
| **[docs/RELEASE_NOTES_v1.2.2.ja.md](docs/RELEASE_NOTES_v1.2.2.ja.md)** · **[English](docs/RELEASE_NOTES_v1.2.2.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.2.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.2.zh-CN.md)** | `v1.2.2` パッチリリースノート：ネイティブ Gemma 4 MoE FITQ 1.0 `.fitq` サービング（`VoltaXceed#83`、単一 GPU・TP+EP グローバル `amax` A8、`Int8Row` 埋め込み、V100 `42.78`/`56.81 tok/s` 実証）および Mistral 5 `vtq_mod` 64 トークン Paged/Hybrid VRAM+RAM KV（`VoltaXceed#84`、`--kv-ram[=auto|0|1]`、256K/512K でエキスパート VRAM `+1.77 GB` 確保・純 RAM 比 `2.86×` TTFT）、`163/163` 強化テストおよび Codex `gpt-6.3-astra` 3 ラウンド（`P0=0 · P1=0`） |
| **[docs/RELEASE_NOTES_v1.2.1.ja.md](docs/RELEASE_NOTES_v1.2.1.ja.md)** · **[English](docs/RELEASE_NOTES_v1.2.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.1.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.1.zh-CN.md)** | `v1.2.1` パッチリリースノート：実運用エンドツーエンド強化（サービング/API/トークナイザー/CLI・マルチスロット/マルチGPU/Paged-KV/Hopper・128 ビット `GgmlTypeBitset` および WDDM ガード、P0 12 件 + P1 17 件 + Codex R1 7 件修正）、恒久 CI/GPU 回帰ゲート（`144/144` 強化テスト、`0` UBSan UB、`39/39` E2E Lane A）および Codex `gpt-6.3-astra` `# READY TO MERGE`（`P0=0 · P1=0`） |
| **[docs/RELEASE_NOTES_v1.2.0.ja.md](docs/RELEASE_NOTES_v1.2.0.ja.md)** · **[English](docs/RELEASE_NOTES_v1.2.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.2.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.0.zh-CN.md)** | `v1.2.0` マイナーリリースノート：CUDA 12.5+ Green Contexts SM パーティショニング（`libcuda` 静的リンク 0 件、補助カーネル遅延 `p50 212.0×` / `p95 104.5×` 隔離）、`M=1` `ATXQ`/`VXQ` FFN 単一起動 Persistent メガカーネル（`0 B` スピル）、`VoltaXceed` PR `#77` `CpuLane` 世代キャッシュ統合（＋並行性修正 2 件）および実機修正 6 件（`CUDAXceed #37`、`VoltaXceed #78–#82`） |
| **[docs/RELEASE_NOTES_v1.1.3.ja.md](docs/RELEASE_NOTES_v1.1.3.ja.md)** · **[English](docs/RELEASE_NOTES_v1.1.3.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.3.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.3.zh-CN.md)** | `v1.1.3` パッチリリースノート：V100・RTX 3060・H100 向け特化量子化（`VXQ`/`ATXQ`/`TXQ`/`HXQ WGMMA+TMA`/`XQ-KV v2`/`FITQ 2.0 MoE`）物理ルーフライン最適化（`C=64` 最大 `6,137.5 tok/s`、`~5K` PF `3.76×`、`XQ-KV v2` `4.05×`–`5.56×`、`FITQ 2.0` `M=16/256` 最大 `3.19×`/`156.2 TOPS`、`0 B` スピル） |
| **[docs/RELEASE_NOTES_v1.1.2.ja.md](docs/RELEASE_NOTES_v1.1.2.ja.md)** · **[English](docs/RELEASE_NOTES_v1.1.2.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.2.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.2.zh-CN.md)** | `v1.1.2` パッチリリースノート：Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理ルーフライン飽和（PR `#34`、`C=128` `13,065 tok/s`）、FITQ 2.0 `plain8` Tensor Core プリフィル（`#28`）、Paged KV アドミッション制御、`OpenAIServer` 高並列バースト強化および 6 シャード CI OOM 対策 |
| **[docs/RELEASE_NOTES_v1.1.1.ja.md](docs/RELEASE_NOTES_v1.1.1.ja.md)** · **[English](docs/RELEASE_NOTES_v1.1.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.1.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.1.zh-CN.md)** | `v1.1.1` パッチリリースノート：Hopper `sm_90a` Cycle 11b・`2× H200` フル VRAM Cycle 2（`MXFP8` `667–701 TFLOPS`）、`DeepSeek-V4.1` 真のマルチスロット連続バッチ処理（`M=B` 最大 16 スロット）、`XQ v4.0`/`XQ-KV v2`、CUDA 13 自動プローブおよび `@USSUERNAME` PR（`#21`・`#24`） |
| **[docs/RELEASE_NOTES_v1.1.0.ja.md](docs/RELEASE_NOTES_v1.1.0.ja.md)** · **[English](docs/RELEASE_NOTES_v1.1.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.1.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.0.zh-CN.md)** | `v1.1.0` マイナーリリースノート：ネイティブ `FITQ 2.0`、Hopper `sm_90a` + 12 フォーク構成（`HopperXceed` / `HopperXceed-Dense`）、H100 Cycle 5 ルーフライン、40-GPU Silicon Atlas Wave 1–4、Phase 1 ルーフライン、RTX 3090 7 件修正およびコミュニティ PR 3 件（`#16`、`#17`、`VoltaXceed#76`） |
| **[docs/RELEASE_NOTES_v1.0.1.ja.md](docs/RELEASE_NOTES_v1.0.1.ja.md)** · **[English](docs/RELEASE_NOTES_v1.0.1.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.1.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.0.1.zh-CN.md)** | `v1.0.1` パッチリリースノート：単一オールインワン 7-SM Linux CUDA tarball（`499.99 MiB`）、Windows 4 パック zip、コミュニティ GGUF 高速 GEMV、エージェントサービング強化・コミュニティ PR 7 件 |
| **[docs/RELEASE_NOTES_v1.0.0.ja.md](docs/RELEASE_NOTES_v1.0.0.ja.md)** · **[English](docs/RELEASE_NOTES_v1.0.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.0.0.zh-CN.md)** | `v1.0.0` GA フルリリースノート、収束サマリーおよび 10 フォークメジャー更新マップ |
| **[docs/BENCHMARKS.ja.md](docs/BENCHMARKS.ja.md)** · **[English](docs/BENCHMARKS.md)** · **[한국어](docs/BENCHMARKS.ko.md)** · **[简体中文](docs/BENCHMARKS.zh-CN.md)** | 全 14 リグ（15 マスターサマリープロファイル）検証済み 6 世代アーキテクチャ実測表（`1× H100` Cycle 11b + 大規模 MoE W5–W6、`2× H200` NV18 フル VRAM Cycle 2 およびネイティブ `MXFP8` `667.0–700.8 TFLOPS` 含む） |
| **[docs/ARCH_FORK_GUIDE.ja.md](docs/ARCH_FORK_GUIDE.ja.md)** · **[English](docs/ARCH_FORK_GUIDE.md)** · **[한국어](docs/ARCH_FORK_GUIDE.ko.md)** · **[简体中文](docs/ARCH_FORK_GUIDE.zh-CN.md)** | 2 軸 `CX_ARCH_PACKS × CX_MODEL_SCOPE` 構成、全 12 フォークプロファイル、決定論的 SSOT エクスポート |
| **[docs/QUALITY_GUIDE.ja.md](docs/QUALITY_GUIDE.ja.md)** · **[English](docs/QUALITY_GUIDE.md)** · **[한국어](docs/QUALITY_GUIDE.ko.md)** · **[简体中文](docs/QUALITY_GUIDE.zh-CN.md)** | 異言語混入防止、`--lang-guard`、`--ko-en-penalty`、推奨サンプリング設定 |
| **[docs/MODELS.ja.md](docs/MODELS.ja.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** | 全 178 件の `karwin7664/*` Hugging Face チェックポイント（公開済み 178 件 + アップロード中 0 件）とエンジン互換性の 4 言語カタログ |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** · **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 実行パイプライン、3 階層メモリ、精度モード、CLI フラグ、`VX_*` 環境変数 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | 完全変更履歴（EN/KO/ZH-CN/JA）、コントリビュータ検証ゲート、セキュリティポリシー |
| **[インタラクティブセットアップハブ](https://wjsghk7664.github.io/CUDAXceed/)** *(Web)* | 10 秒 GPU セットアップ生成、簡易フィット判定、実機ベンチマーク、単一オールインワン 7-SM Linux（`< 500 MiB`）/ Windows ダウンロードガイド |
| **[XceedSimulator（Web アプリ）](https://karwin7664-xceed-simulator.static.hf.space)** · **[GitHub リポジトリ](https://github.com/wjsghk7664/XceedSimulator)** | マルチアーキテクチャ実測較正物理シミュレーター（VRAM・帯域・マルチ GPU・マルチノード・動画拡散設計、4 言語 UI） |

---

## ライセンス

**MIT License** — [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

コンパニオン Hugging Face チェックポイントはそれぞれのアップストリームモデルライセンス（各モデルリポジトリに同梱）に従います。
