# CUDAXceed v1.1.0 — マルチアーキテクチャ実機検証ベンチマーク

<p align="center">
  <a href="BENCHMARKS.md">English</a> &nbsp;|&nbsp; <a href="BENCHMARKS.ko.md">한국어</a> &nbsp;|&nbsp; <a href="BENCHMARKS.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

以下のすべての数値は、実機検証済み `CUDAXceed v1.0.0–v1.1.0` ベンチマークキャンペーンからそのまま転記しています（**14 実機リグ / 15 マスターサマリープロファイル**、全 **6 世代ネイティブ特化 NVIDIA GPU アーキテクチャ**対応：**Volta `sm_70`**、**Turing `sm_75`**、**Ampere `sm_80/86`**、**Ada `sm_89`**、**Hopper `sm_90a`**、**Blackwell `sm_120a`**）。推測値・外挿値・他プロジェクトとの比較は一切含まれていません。

---

## 1. 計測規約およびハードウェアゲート

- **標準プロンプトセット**：TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）のみ使用（旧 `bench12` は除外）。
- **純粋プリフィル（Pure Prefill）**：`vx-prefill` を用いて TTFT と分離した `4K / 8K / 16K / 32K` コンテキスト長で実測。
- **デコード & 投機デコード**：ウォームアップ除外の Best-of-3（`--reps 4`、注記箇所はウォームアップ除外 Best-of-2）、厳密ロスレス（`--no-relax`、`E[τ]` 検証済み）、正確な量子化形式・ビット幅（`bpw`）・VRAM/RAM 配置・インターコネクト条件とともに `T=0.0` / `T=0.7` およびマルチユーザー連続バッチ（`C=1/2/4/8/16`）を報告。
- **物理ルーフライン収束実証**：主要シングル GPU・マルチ GPU ワークロード全般で多サイクル CUPTI（`dropped=0`）、`ptxas` ゼロスピル（`STL=0`）、`<2%` 残余物理ルーフライン余地を実証。
- **量子化スコープ（`v1.1.0` + `XQ v4.0` + Hopper Cycle 11b / `2× H200` Cycle 2）**：専用 **`FITQ 2.0`**（`Container v2`、15-code トレリス、Block-128 A8、Dense/MoE/AVX2）、**`XQ v4.0`**（`VXQ`/`ATXQ`/`TXQ`）、およびネイティブ Hopper **`MXFP8`** WGMMA（H100 `667.0 TFLOPS` / H200 `695.9–700.8 TFLOPS`、`0 failures`）が正式搭載・実機検証され、`VTQ 1.0`、`TuringQ TQ4`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、標準 GGUF と併せて提供されます。

---

## 2. ビルド・CTest・3 レーン E2E QA・コードレビューゲート検証結果

| 検証ゲート / 対象 | プラットフォーム & ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Linux 7 アーキテクチャ CUDA & Hopper `sm_90a` ゲート（`v1.1.0` + Cycle 11b / H200 Cycle 2）** | GCC 13.3 + CUDA 12.9（`70;75;80;86;89;90a;120a`、`-DVX_WERROR=ON`） | **37/37 CTest**（H100 `47.02 s`）、`vx dense kcheck` `0 failure(s)`、H100 および `2× H200` 両 GPU にて `vx gpu-kcheck --synthetic` `0 failure(s)`（`hopper sm_90a ds41` `0 failure(s)` および Test 17 ネイティブ **`MXFP8`** WGMMA H100 **`667.0 TFLOPS`** / H200 **`695.9–700.8 TFLOPS`** 含む）、`CUPTI dropped=0`、`SW/HW Thermal Slowdown = 0 us`、WGMMA `STL=0`、FITQ 2.0 `0 B` スピル（`sm_70`/`sm_86` 計 `296` Dense + `119` MoE カーネル） |
| **Linux 6 アーキテクチャ CUDA ベースライン（`v1.0.0`）** | GCC 13.3 + CUDA 12.9（`70;75;80;86;89;120a`、`-DVX_WERROR=ON`） | **247/247 ターゲット**、エラー 0、警告 0、**30/30 CTest**、`119,938` カーネル（64 KiB 超静的 SMEM `0` 件） |
| **Windows MSVC + CUDA ビルド** | MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`） | **236/236 ターゲット**、エラー 0、警告 0、**30/30 CTest** |
| **GPU 合成カーネル自己診断** | 実機 Tesla V100（`sm_70`）、RTX 3060（`sm_86` WDDM）、H100 SXM5 & 2× H200 SXM5（`sm_90a`） | **0 failures**（`vx gpu-kcheck --synthetic` および `vx dense kcheck`） |
| **3 レーン実運用 E2E QA** | Lane A Mock（Linux+Win `39/39`）· Lane B V100（`48/48` + `44/44`）· Lane C Win11 RTX 3060（`47/47`） | **178/178 合格、0 失敗**（OpenAI、Anthropic、Responses、Ollama、Vision、DFlash2、ツール呼び出し、Router モード） |
| **Codex PR レビューゲート v2.1** | `gpt-6.3-astra`（有界ラウンド、`-s read-only`） | **`P0=0 / P1=0`** · MIT ライセンス & `THIRD_PARTY_NOTICES.md` · 禁止ライセンス検査 `0 件` |

---

## 3. シングル GPU 実機検証ベンチマーク（9 プロファイル）

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | **FITQ 2.0**（1× V100 `sm_70`、スピル `0 B`） | 4K: **`626.2`** *（DirectRegTC `HMMA.884`）* | `M=1`: **`51.80`** *（`71.4` ルーフラインの 72.5%；GEMV `89.6%` HBM2）* | — | C=2 合計 **`55.90`** / 純粋 **`75.60`** · C=4 **`66.48`** · C=8 **`78.65`** | 4K PF `152.4→626.2`（`4.11×`）；RAW `20.81→51.80`（`2.49×`）；C=2 `7.62×` / `9.00×` |
| **`Muse-Glimmer-1.5-30B`** | **FITQ 2.0**（1× V100 + 64 コア EPYC 7452、FFN 65.1% AVX2 オフロード） | — | E2E **`9.60`** *（CPU カーネル `47.3 ms/tok`、PCIe H2D ルーフライン飽和）* | — | — | E2E `0.42→9.60`（`22.9×`）；CPU カーネル `1,580.3→47.3 ms/tok`（`33.4×`） |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |
| **`VX-P6-120B (MoE)`** | VTQ 3.4 bpw (V100-PCIE-32GB 250W, f16 KV) | 4K: `898.8` / 16K: `857.5` / 32K: `840.0` | EN Struct `35.70` / EN Code `40.52` | DFlash2 (Lossless): mean `56.84` / max `77.02`, E[τ] mean 6.32 / max 11.09 | — | C1 P0 hang fixed |
| **`Qwen4-35B-A3B`** | FITQ 4.2 bpw (V100-PCIE-32GB 250W) | 4K: `3,937.8` | — | — | C=1 `328.80` · C=16 steady `809.59` / overlap `891.61` | — |

### Turing (`sm_75`) — 1x Quadro RTX 6000 24GB (260W, 549 GB/s GDDR6)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | VTQ (100% Full-VRAM) | 4K: `1,623.4` / 16K: `1,250.7` / 32K: `940.6` | mean `56.64` / max `57.77` (10p) | DFlash2 (Lossless): mean `218.13` / max `358.35`, E[τ] 2.27–11.55 | — | — |
| **`Muse-Glimmer-1.5-30B`** | VTQ 3.6 bpw (100% Full-VRAM) | 4K: `799.5` / 16K: `750.7` / 32K: `689.6` | mean `27.44` / max `28.42` (10p) | DFlash2 (Lossless): mean `138.76` / max `238.79`, E[τ] 2.54–15.88 | — | — |
| **`Gemma-4-31B-IT`** | VTQ (1x 24GB) | 4K: `589.5` / 16K: `460.0` / 32K: `362.9` | mean `23.41` / max `24.36` (10p) | DFlash2 (Lossless): mean `110.40` / max `187.21`, E[τ] 2.49–14.11 | — | — |
| **`Qwen4-35B-A3B-KO`** | VTQ 4.2 bpw (1x 24GB) | — | mean `73.12` / max `97.71` | DFlash2-B16 (Lossless): mean `102.19` / max `128.63`, E[τ] max 8.47 | — | — |
| **`NemoChonk-Nano-95B`** | VTQ 3.4 bpw (~49.9% VRAM + 20T CPU offload) | 4K: `589.3` / 16K: `583.2` / 32K: `571.3` | mean `54.48` / max `62.83` | — | — | — |

### Ampere (`sm_86`) — 1x RTX 3060 12GB (170W, Windows 11 WDDM + TR 2970WX)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (100% Full-VRAM) | 4K: `3,120.3` / 16K: `3,415.5` / 32K: `3,410.7` | mean `68.66` / max `69.86` (10p) | DFlash2 / Native MTP (Lossless): mean `140.35` / max `203.38`, E[τ] mean 4.52 / max 7.73; MTP mean `137.77` / max `177.95` (E[τ] 5.07/7.50) | — | RAW `63.56→68.66` (1.08×) |
| **`Muse-Glimmer-1.5-30B`** | FITQ 1.0 (Hybrid GPU+Dual-NUMA CPU AVX2 offload) | 4K: `1,043.1` / 16K: `936.4` / 32K: `847.0` | mean `16.31` / max `16.48` (10p) | DFlash2 (Lossless): mean `75.69` / max `125.91`, E[τ] mean 9.97 / max 15.94 | — | RAW `10.47→16.31` (1.56×); Spec `55.12→75.69` (1.37×) |
| **`Gemma-4-31B-IT`** | FITQ GGUF (Hybrid 12GB VRAM + 59/60 i8 CPU AVX2) | 4K: `633.6` / 16K: `486.8` | mean `4.51` / max `4.58` (10p) | DFlash2 (Lossless): mean `18.38` / max `33.88`, E[τ] mean 7.64 / max 14.17 | — | 4K PF `470.0→633.6` (1.35×); C1 crash fixed |
| **`NemoChonk-Nano-95B`** | FITQ 2.0 bpw (Hybrid 12GB VRAM + CPU offload) | — | EN Struct `15.54` / EN Code `10.74` | Native MTP (Lossless): EN Struct `46.55` (E[τ]=2.47) / EN Code `39.07` (E[τ]=4.19) | — | — |

### Ampere (`sm_86`) — 1x RTX 3090 24GB (350W, 843.6 GB/s GDDR6X)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM, f16 KV) | 4K: `2,555.9` / 16K: `2,026.8` / 32K: `1,556.7` | mean `89.83` / max `104.36` (10p) | DFlash2 (Lossless): mean `118.97` / max `221.54`, E[τ] mean 6.91 / max 13.19 | — | 4K PF `293.1→2,555.9` (8.72×); RAW `57.00→89.83` (1.58×); Spec `67.47→118.97` (1.76×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.2 bpw (100% Full-VRAM, 10,240 experts) | — | mean `174.69` / max `228.75` (10p) | DFlash2 / DMTP (Lossless): mean `331.72` / max `508.00`, E[τ] mean 5.46 / max 9.44; DMTP mean `356.09` / max `482.89` (E[τ] 6.16/9.44) | C=16 steady `1,803.87` / overlap `1,999.37` | — |
| **`Muse-Glimmer-1.5-30B`** | FITQ 4.5 bpw (100% Full-VRAM, int8 KV) | — | C1 Struct `43.02` (pure `43.40`) | DFlash2 (Lossless): C1 `439.90` (pure `504.99`, E[τ]=15.94) | C=16 agg `1,328.76` / pure `1,800.91` (E[τ]=15.94) | — |
| **`Gemma-4-31B-IT`** | AX FITQ (100% Full-VRAM, int8 KV) | — | C1 Struct `37.52` (pure `37.68`) | DFlash2 (Lossless): C1 `326.76` (pure `350.51`, E[τ]=13.42) | C=8 agg `796.89` / pure `857.25` (E[τ]=12.83) | — |

### Ada (`sm_89`) — 1x RTX 4060 Ti 16GB (165W, 256.1 GB/s GDDR6)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `2,615.7` / 16K: `2,192.8` / 32K: `1,802.8` | mean `37.26` / max `37.43` (10p) | DFlash2 (Lossless): mean `218.97` / max `312.34`, E[τ] mean 7.65 / max 10.62 | C=16 agg `987.41` / pure `1,054.13` (E[τ]=9.29) | 4K PF `2,369.0→2,615.7` (1.10×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,316.2` / 16K: `1,252.3` / 32K: `1,183.8` | mean `19.53` / max `19.54` (5p) | DFlash2 (Lossless): mean `150.38` / max `238.36`, E[τ] mean 10.26 / max 15.94 | C=8 agg `513.83` / pure `760.89` (E[τ]=15.94) | 4K PF `1,248.2→1,316.2` (1.05×); Spec `145.38→150.38` (1.03×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (100% Full-VRAM C=1) | 4K: `927.8` / 16K: `783.9` / 32K: `655.5` | mean `18.29` / max `18.36` (5p) | DFlash2 (Lossless): mean `124.34` / max `221.18`, E[τ] mean 8.33 / max 14.17 | — | — |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (100% Full-VRAM) | 4K: `4,786.2` / 16K: `5,263.2` / 32K: `5,294.9` | mean `96.92` / max `134.98` (10p) | DFlash2 (Lossless): mean `221.31` / max `322.25`, E[τ] mean 5.50 / max 8.79 | C=8 agg `691.55` | — |

### Ada (`sm_89`) — 1x RTX 4090 24GB (450W, 919.8 GB/s GDDR6X, 72 MiB L2)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.2 bpw (100% Full-VRAM) | 4K: `14,407.3` / 16K: `16,522.1` / 32K: `17,272.2` | mean `222.97` / max `296.30` (10p) | DFlash2 / DMTP (Lossless): mean `490.15` / max `772.35`, E[τ] mean 5.76 / max 9.22; DMTP mean `498.68` / max `704.09` (E[τ] 6.21/9.44) | C=16 agg `2,894.87` / overlap `3,178.73` | — |
| **`Gemma-4-12B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `9,258.1` / 16K: `7,825.8` / 32K: `6,544.4` | mean `111.58` / max `112.39` (10p) | DFlash2 (Lossless): mean `603.87` / max `916.40`, E[τ] mean 7.41 / max 10.62 | C=16 agg `2,916.33` / pure `3,087.22` (E[τ]=9.13) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `4,837.3` / 16K: `4,549.2` / 32K: `4,329.1` | mean `55.67` / max `55.76` (10p) | DFlash2 (Lossless): mean `404.29` / max `687.88`, E[τ] mean 9.54 / max 15.94 | C=16 agg `1,888.63` / pure `2,591.13` (E[τ]=15.94) | 4K PF `4,323.2→4,837.3` (1.12×); Spec `429.17→404.29` (0.94×) |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `3,675.6` / 16K: `3,100.9` / 32K: `2,592.7` | — | DFlash2 (Lossless): mean `317.32` / max `563.67`, E[τ] mean 8.29 / max 14.17 | C=8 agg `908.50` / pure `1,106.28` (E[τ]=12.44) | 4K PF `3,277.9→3,675.6` (1.12×); Spec `297.76→317.32` (1.07×) |

### Hopper (`sm_90a`) — 1x NVIDIA H100 80GB HBM3 SXM5 (132 SM、実測 HBM3 ~2,910–2,974 GB/s、`CUPTI dropped=0`、`STL=0`、`SW/HW Thermal Slowdown = 0 us`)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0` / `T=0.7`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`T=0.0`、`tok/s`） | C0 → Cycle 11b 最終 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B-FITQ2-16G-32k`** *（W1）* | **FITQ 2.0**（`3.61 bpw`、`11.69 GiB`、100% HBM3、INT8 KV） | 4K: **`11,951.1`** / 16K: **`10,899.1`** / 32K: **`9,839.0`** | `M=1` Struct: **`133.58`** | — | 純粋 AR `C=1`：`124.43`/`128.91` · `C=4`：`270.87`/`281.69` · `C=8`：`500.46`/`537.36` · `C=16`：**`908.65`** 合計 / **`1,036.84`** 純粋 | 4K/16K/32K PF **`7.01× / 6.51× / 6.00×`**（C0 `1,704.5/1,673.9/1,639.9`）；`C=16` C0 比 **`6.59×`**（C5 `677.23/764.40` 比 `+34.2% / +35.6%`）；RAW `121.47→133.58` |
| **`AX-Muse-Glimmer-1.5-30B-NVFP4`** *（W2）* | **NVFP4-SP**（`W4A8-FP8` WGMMA、`4.50 bpw`、`14.60 GiB`、100% HBM3、INT8 KV） | 4K: **`12,235.0`** / 16K: **`10,956.6`** / 32K: **`9,896.4`** | `M=1` Struct: **`127.74`** | — | 純粋 AR `C=1`：`119.72`/`123.44` · `C=4`：`354.40`/`373.08` · `C=8`：`665.84`/`717.64` · `C=16`：**`1,106.24`** 合計 / **`1,248.65`** 純粋 | 4K/16K/32K PF **`6.58× / 6.01× / 5.57×`**（C0 `1,859.5/1,821.9/1,775.4`）；RAW `22.00→127.74`（C0 比 **`5.81×`**、C5 `84.76` 比 **`+50.7%`**）；`C=16` C5（`789.15/870.93`）比 **`+40.2% / +43.4%`** |
| **`VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`** *（W3）* | **FITQ-128** `3.4 bpw`（100% HBM3 `10,240` エキスパート `13.25 GB`、`f16` KV）+ `DFlash2-B16` | 4K: **`23,263.0`** / 16K: **`22,159.8`** / 32K: **`21,673.6`** *（`br4`/`br8` QSA ITS デッドロック修正済み、`0 failures`）* | EN Struct: **`288.34`** | `DFlash2-B16`（ロスレス、`--no-relax`）C11b `T=0.0`：EN Struct **`826.55`**（`E[τ]=8.47`）、EN Code **`760.91`**（`8.47`）、EN JSON-Guided **`529.51`**（`4.98`）、KO Struct **`817.51`**（`8.47`）*（C10：EN `T=0.7` Struct `763.79` / Code `673.92`、KO `T=0.0` Code `697.03` / 自由 JSON `528.37`）* | `C=16` Struct：**`933.01`** steady / **`1,123.32`** overlap-dec | 4K/16K/32K PF **`+29.3% / +35.1% / +40.5%`**（C0 `17,998.1/16,400.4/15,422.8`）；RAW C5（`229.50`）比 **`+25.6%`**；`CUPTI dropped=0` |
| **`BX-NemoChonk-Nano-95B-Uncensored-MXFP4`** *（W4）* | **MXFP4**（`W4A8-FP8` WGMMA、100% HBM3 `47.92 GB` エキスパート、`f16` KV） | 4K: **`12,682.7`** / 16K: **`13,254.2`** / 32K: **`12,777.2`** | `T=0.0` Struct: **`203.62`** *（最小 TTFT `30 ms`；`VX_HOPPER_M5_MOE_R1=1` 指定時 `213.30`）* | Native MTP（`depth=3`、`T=0.0`）：Code **`373.43`**（`E[τ]=3.10`、最小 TTFT `40 ms`）、Struct **`292.12`**（`E[τ]=2.65`、最小 TTFT `30 ms`） | `C=16` Struct：**`897.27`** steady / **`998.10`** overlap-dec · Code：**`826.04`** steady / **`933.11`** overlap-dec | 4K/16K PF **`6.42× / 6.75×`**（C0 `1,975.9/1,963.9`）；`C=16` CUPTI `1,485.4 ms → 937.53 ms`（`dropped=0`） |
| **`NemoChonk-Flash-422B-Pruned-MXFP4`** *（W5 · 大規模 MoE オフロード）* | **MXFP4**（`32.3–34.4%` HBM3 `[58.15–61.83/179.95 GB]` + ピン留め RAM `119.4–130.8 GB`、`12× AVX-512 VNNI` + Pack 5J NM ZeroSkip、`f16` KV） | 4K: **`1,179.7`** / 16K: **`2,332.9`** / 32K: **`2,815.6`** *（C2 `super_chunk=32768`、厳密 `next=1095/2085/1135`）* | `T=0.0` Struct: **`33.52`** *（最小 TTFT `949 ms`）* | Native MTP（`depth=3`、`31.9%` HBM3）：C2 `T=0.0` EN Struct **`61.09`**（`E[τ]=2.67`）、KO Code **`62.74`**（`3.43`）、EN Code `48.89`（`1.95`）；C1b 全 7 種 `T=0.0` EN Code **`56.37`**（`2.62`）、Prose `51.90`（`1.95`）、自由 JSON `50.20`（`2.07`）、JSON-G `43.92`（`3.22`）、KO Struct `60.01`（`2.82`）；`T=0.7` EN Code `43.75`（`1.87`）/ Struct `42.06`（`2.25`） | `C=16` RAW `T=0.0`：Struct **`103.01`** steady / **`151.97`** overlap-dec（`noimma` `105.55/157.26`）· Code **`69.57`** steady / **`100.12`** overlap-dec *（C1b `70.77/102.93`）* | 4K/16K/32K PF C0（`785.9/1,132.3/1,225.7`）比 **`1.50× / 2.06× / 2.30×`**；RAW C0（`23.40`）比 **`1.43×`**；`CUPTI dropped=0` |
| **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *（W6 · 大規模 MoE オフロード）* | **VTQ-T3**（`32.1–35.1%` HBM3 スロット `[4,924–5,395/15,360]`、S3-FIFO HBM3 ヒット率 DSpark **`70.7%`** / RAW **`76.9%`** / `C=8` **`84.1%`** + `202.8 GB` Pinned-RAM Engram-FP8 + `6.06 GB` VRAM DSpark） | 4K: **`1,049.3`** / 16K: **`1,486.5`** / 32K: **`1,547.4`** *（C1b 既定 `pf_super=16384`、`next=223/340/223`；`mmap=1` 16K **`1,681.3`** / 32K **`1,664.6`**）* | `T=0.0` Struct: **`38.25`**（`484 ms`）/ Code: **`23.52`**（`1,015 ms`） | `DSpark`（ロスレス、自動コールドスティール ON）：C1b `T=0.0` EN Struct **`44.46`**（`E[τ]=6.35`）、Code **`28.86`**（`4.70`）、Prose **`30.56`**（`2.51`）、自由 JSON **`28.61`**（`4.88`）、JSON-G **`31.63`**（`5.52`）、KO Struct **`49.08`**（`6.35`）、KO Code **`34.58`**（`6.05`）；C0 `T=0.7` EN Struct `36.31`（`5.40`）/ Code `24.03`（`3.79`） | `C=8` RAW `T=0.0`：Struct **`50.31`** steady / **`56.27`** overlap-dec（`2,504 ms`）· Code **`24.00`** steady / **`26.46`** overlap-dec（`5,126 ms`） | `DSpark` Struct **`+18.8%`**、Code **`+15.8%`**、KO Code **`+16.6%`**（C0 `37.43/24.92/29.65` 比）；`CUPTI dropped=0` |

### Blackwell (`sm_120a`) — 1x RTX 5060 Ti 16GB (180W, 386.6 GB/s GDDR7, PCIe 5.0 x8)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 4.50 bpw (6.24 GiB Full-VRAM) | 4K: `4,967.3` / 16K: `3,746.6` / 32K: `2,527.3` | mean `56.18` / max `56.56` (10p) | DFlash2 (Lossless): mean `302.08` / max `441.16`, E[τ] mean 7.45 / max 11.09 | C=16 agg `2,217.32` / pure `2,347.56` (E[τ]=9.09) | 4K PF `4,773.2→4,967.3` (1.04×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ 3.85 bpw (12.48 GiB Full-VRAM) | 4K: `1,688.2` / 16K: `1,609.1` / 32K: `1,531.8` | mean `30.62` / max `30.65` (10p) | DFlash2 (Lossless): mean `204.66` / max `320.96`, E[τ] mean 10.32 / max 15.94 | C=16 agg `641.88` / pure `930.44` (E[τ]=15.94) | 4K PF `1,089.9→1,688.2` (1.55×); RAW `25.98→30.62` (1.18×); Spec `195.28→204.66` (1.05×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (11.95 GiB Full-VRAM) | 4K: `1,141.6` / 16K: `936.4` / 32K: `704.2` | mean `28.07` / max `28.24` (10p) | DFlash2 (Lossless): mean `159.91` / max `285.22`, E[τ] mean 8.32 / max 14.17 | — | 4K PF `851.1→1,141.6` (1.34×); RAW `20.87→28.07` (1.34×); Spec `153.52→159.91` (1.04×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (8.56 GB Full-VRAM) | 4K: `5,890.7` / 16K: `6,542.6` / 32K: `6,606.4` | mean `128.58` / max `175.95` (10p) | DFlash2-B16 (Lossless): mean `253.45` / max `372.90`, E[τ] mean 5.33 / max 8.79 | C=16 steady `1,482.06` / overlap `1,649.53` | — |

### Blackwell (`sm_120a`) — 1x RTX 5090 32GB (600W, 1,525.6 GB/s GDDR7, 96 MiB L2)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.5 bpw (100% Full-VRAM) | 4K: `20,603.3` / 16K: `23,962.8` / 32K: `25,670.0` | mean `282.96` / max `369.35` (10p) | DFlash2 / DMTP (Lossless): mean `552.28` / max `866.72`, E[τ] mean 5.70 / max 9.44; DMTP mean `590.16` / max `818.73` (E[τ] 6.14/9.44) | C=16 agg `3,449.58` / overlap `3,984.34` | — |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `8,084.9` / 16K: `5,920.4` / 32K: `4,248.4` | mean `76.23` / max `76.79` (10p) | DFlash2 (Lossless): mean `496.00` / max `870.27`, E[τ] mean 8.47 / max 14.17 | C=16 agg `3,849.86` / pure `4,133.64` (E[τ]=12.79) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `11,879.7` / 16K: `10,921.7` / 32K: `10,047.4` | mean `93.20` / max `93.45` (10p) | — | C=16 agg `1,143.33` / pure `1,212.86` (E[τ]=1.00) | — |
| **`Llama-3.3-70B-Instruct`** | Win32G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,741.5` / 16K: `1,492.3` | mean `47.01` / max `47.10` (10p) | — | — | RAW `30.82→47.01` (1.53×) |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM) | 4K: `961.7` / 16K: `622.6` / 32K: `345.0` *(C1)* | mean `107.89` / max `121.00` (10p) | DFlash2 (Lossless): mean `176.89` / max `333.79`, E[τ] mean 6.94 / max 13.19 | C=16 agg `1,348.97` / overlap `1,402.35` | — |

---

## 4. マルチ GPU 実機検証ベンチマーク（6 リグ）

### Volta (`sm_70`) — 6x Tesla V100 SXM2 16GB (96 GiB HBM2, NV2 4-GPU + 2 PCIe, Dual EPYC 7452 1 TiB RAM)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 + DSpark (Zero-Swap Offload) | 4K: `855.2` / 16K: `1,100.3` / 32K: `1,141.1` | mean `47.65` / max `73.21` (10p) | DSpark (Lossless): mean `109.66` / max `148.10`, E[τ] mean 5.70 / max 6.83 | — | 4K PF `749.5→855.2` (1.14×); Spec `97.66→109.66` (1.12×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed + Native MTP (Zero-Swap Offload) | 4K: `1,393.9` / 16K: `1,391.9` / 32K: `1,396.4` | mean `53.25` / max `66.74` (10p) | Native MTP (Lossless): mean `64.89` / max `121.85`, E[τ] mean 2.95 / max 3.96 | — | 4K PF `390.1→1,393.9` (3.57×); RAW `29.85→53.25` (1.78×); Spec `45.04→64.89` (1.44×) |
| **`Hy4.1-flash (220B MoE)`** | VTQ 3.1 bpw (100% HBM2 Experts + 0-VRAM Engram RAM) | 4K: `1,741.8` / 8K: `1,656.2` / 16K: `1,585.3` / 32K: `1,488.6` | mean `85.47` / max `87.55` (10p) | DFly2.1 (Lossless): mean `130.46` / max `180.91`, E[τ] mean 3.51 / max 5.77 | — | 4K PF `111.1→1,741.8` (15.68×); RAW `14.88→85.47` (5.74×); Spec `19.66→130.46` (6.64×); `CUPTI dropped=0` |

### Turing (`sm_75`) — 2x Quadro RTX 6000 48GB (PCIe 3.0 x16 cross-NUMA, Dual Xeon 4114, 187 GiB RAM)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Nano-95B`** | VTQ 3.4 bpw (100% Full-VRAM across 2x 24GB) | 4K: `2,032.8` / 16K: `2,007.7` / 32K: `1,970.7` *(C4 probe 4K: `2,512.8`)* | mean `127.39` / max `137.63` | Native MTP (Lossless): mean `138.12` / max `161.68`, E[τ] max 3.17 | — | 4K PF `1,440.5→2,032.8` (1.41×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed 140.69 GiB (Zero-Swap Offload) | 4K: `372.3` / 16K: `468.3` / 32K: `481.2` | mean `8.15` / max `10.52` | — | — | 4K PF `125.6→372.3` (2.96×) |
| **`Qwen4-35B-A3B-KO`** | VTQ 4.2 bpw (2x TP/EP Full-VRAM) | — | mean `96.40` / max `131.66` | DFlash2-B16 (Lossless): mean `152.17` / max `194.90`, E[τ] max 8.47 | — | — |
| **`Qwen3.8-Flash-Next-125.7B`** | GGUF (PP-2 Zero-Swap) | 4K: `673.3` / 16K: `930.3` / 32K: `1,023.4` | mean `56.89` / max `83.82` | Native MTP (Lossless): mean `109.93` / max `178.13`, E[τ] max 7.06 | — | — |

### Ampere (`sm_80`) — 2x A100-SXM4-80GB NV12 (160 GiB HBM2e, 600 GB/s NVLink, 500W/GPU, EPYC 7763)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 (189 GB) + DSpark (~155 GiB HBM2e + RAM, swap=0) | 4K: `2,075.6` / 16K: `2,582.8` / 32K: `2,662.8` | mean `70.75` / max `106.22` (10p) | DSpark (Lossless): mean `128.02` / max `160.84`, E[τ] mean 5.58 / max 6.54 | — | 4K PF `1,030.6→2,075.6` (2.01×); RAW `35.62→70.75` (1.99×); Spec `71.14→128.02` (1.80×); `CUPTI dropped=0` |
| **`NemoChonk-Flash-422B-Pruned (FITQ)`** | FITQ 1.0 + MTP-MXFP4 (100% HBM2e VRAM 142.7 GiB) | 4K: `4,124.2` / 16K: `3,856.9` / 32K: `3,845.5` | mean `81.27` / max `82.98` (10p) | Native MTP (Lossless): mean `176.18` / max `254.28`, E[τ] mean 4.45 / max 7.29 | C=16 MTP steady `1,194.81` / overlap `1,282.02` | 4K PF `1,266.1→4,124.2` (3.26×); RAW `42.19→81.27` (1.93×); `CUPTI dropped=0` |
| **`NemoChonk-Flash-422B-Pruned (VTQ)`** | VTQ-mixed 140.69 GiB (100% HBM2e VRAM 128.15 GiB) | 4K: `3,354.1` / 16K: `3,289.5` / 32K: `3,124.1` | mean `77.59` / max `79.64` (10p) | Native MTP (Lossless): mean `118.33` / max `151.70`, E[τ] mean 3.03 / max 3.83 | C=16 MTP steady `950.86` / overlap `1,103.21` | 4K PF `925.8→3,354.1` (3.62×); Spec `80.67→118.33` (1.47×); `CUPTI dropped=0` |
| **`Hy4.1-flash (220B MoE)`** (1× A100-SXM4-80GB) | VTQ 3.1 bpw (100% HBM2e Experts + 0-VRAM Engram RAM) | 4K: `2,444.0` / 8K: `2,400.7` / 16K: `2,358.4` / 32K: `2,298.0` | mean `75.80` / max `76.44` (10p) | DFly2.1 v2 (Lossless): mean `101.05` / max `157.11`, E[τ] mean 3.56 / max 6.17 | — | 4K PF `110.0→2,444.0` (22.22×); `CUPTI dropped=0` |
| **`Hy4.1-flash (220B MoE)`** (2× A100-SXM4-80GB NV12) | VTQ 3.1 bpw (100% HBM2e Experts + 0-VRAM Engram RAM) | 4K: `3,980.1` / 8K: `3,889.5` / 16K: `3,791.1` / 32K: `3,636.6` | mean `94.59` / max `95.97` (10p) | DFly2.1 v2 (Lossless): mean `137.55` / max `217.53`, E[τ] mean 3.68 / max 6.27 | — | 4K PF `107.6→3,980.1` (36.99×); `CUPTI dropped=0` |

### Ada (`sm_89`) — 2x RTX 4090 48GB (450W/GPU, Dual EPYC 7702, 961 GiB RAM, Zero-Swap)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 (~402 GiB 100% In-Memory, swap=0) | 4K: `903.9` / 16K: `1,152.6` / 32K: `1,207.2` | mean `50.33` / max `59.52` (10p) | DSpark (Lossless): mean `70.59` / max `96.99`, E[τ] mean 5.36 / max 6.74 | — | 4K PF `477.2→903.9` (1.89×); RAW `20.80→50.33` (2.42×); Spec `19.96→70.59` (3.54×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed 140.69 GiB (~21% VRAM / ~79% RAM, swap=0) | 4K: `980.2` / 16K: `1,006.1` / 32K: `1,086.2` | mean `22.41` / max `26.36` (10p) | Native MTP (Lossless): mean `25.61` / max `42.73`, E[τ] mean 2.92 / max 3.85 | C=16 MTP steady `180.49` / overlap `204.47`; C=16 RAW steady `230.58` / overlap `244.02` | 4K PF `364.3→980.2` (2.69×); RAW `21.04→22.41` (1.07×); Spec `21.74→25.61` (1.18×) |

### Hopper (`sm_90a`) — 2x NVIDIA H200 141GB HBM3e SXM5 NV18 (利用可能 HBM3e 279.6 GiB、GPU あたり実測 4,028–4,033 GB/s、700W/GPU、NvLinkP2P、Dual Xeon 8570 112c、2,164 GB RAM、100% フル VRAM Cycle 2)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0` / `T=0.7`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`T=0.0`、`tok/s`） | Cycle 1 → Cycle 2 収束 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Flash-422B-Pruned-MXFP4`** *（W5 · フル VRAM Cycle 2）* | **MXFP4**（`TP+EP-2` NV18、**100.0% HBM3e** `[179.95/179.95 GB]` / MTP 込 `185.94 GB`、`graph=on`、`ll8=nvlink`、`VX_M5_HOPPER_DENSE_F16=1`、`f16` KV） | 4K: **`6,023.7`** / 16K: **`6,235.8`** / 32K: **`6,103.9`** *（厳密 `next=1095/1009/27602`、`super_chunk=8192`）* | EN Struct: **`115.33`**（`最小 TTFT 45 ms`）/ EN Code: **`114.98`**（`66 ms`） | Native MTP（`depth=3`、`T=0.0`）：C2 EN Struct **`166.72`**（`E[τ]=2.70`、`45 ms`）、EN Code **`147.64`**（`2.44`、`66 ms`）*（C1 全 7 種：KO Code `229.33` `E[τ]=4.62`、KO Struct `186.04`、EN Struct `178.89`、JSON-G `162.04`、`T=0.7` Code `138.72`）* | **フラグ不要 Auto-DP バイパス `C=16` RAW**：Struct **`578.54`** steady / **`642.69`** overlap-dec（`最小 TTFT 411 ms`）· Code **`479.58`** steady / **`538.09`** overlap-dec（`546 ms`） | PF C1（`5,770.4/5,970.4/5,853.1`）比 **`+4.3–4.4%`**；`C=16` Struct C1 TP+EP（`431.88/486.81`、`629 ms`）比 **`+34.0% / +32.0%`**・TTFT `-34.7%`（C1 自動 DP `168.75` 比 **`3.81×`**）；`CUPTI dropped=0` |
| **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *（W6 · フル VRAM Cycle 2）* | **VTQ-T3**（`TP+EP-2` NV18、**100.0% HBM3e** `15,360/15,360` エキスパート、コールド `0` / H2D `0.00 GiB`、`lamport2=0ULP`、`pf_super=16384`、`PINNED_RAM` Engram-FP8 + `VRAM` DSpark） | 4K: **`6,241.0`** / 16K: **`7,920.9`** / 32K: **`8,227.0`** *（既定 `VX_HOPPER_DS41_MHC_TF32=0`、厳密 `next=223/685/4693`）* | EN Struct: **`130.00`**（`38 ms`）/ EN Code: **`129.24`**（`68 ms`）*（`lamport2=0ULP`）* | `DSpark`（ロスレス、`P4B coop4` + `lamport2=0ULP`）：`T=0.0` EN Struct **`320.41`**（`E[τ]=6.35`）、Code **`228.55`**（`5.52`）、Prose **`180.13`**（`3.10`）、自由 JSON **`260.56`**（`5.52`）、JSON-G **`276.59`**（`5.77`）、KO Struct **`322.38`**（`6.35`）、KO Code **`305.03`**（`6.51`）；`T=0.7` EN Struct **`295.26`**（`6.35`）、Code **`276.85`**（`6.05`） | `C=8` RAW `T=0.0` *（バッチ化前の直列 1 スロット `Ds41GpuKvSlab` スワップ）*：Struct **`80.14`** steady / **`81.10`** overlap-dec（`187 ms`）· Code **`77.68`** steady / **`79.15`** overlap-dec（`309 ms`） | 4K/16K/32K PF C1（`4,013.5/5,066.6/5,402.5`）比 **`+55.5% / +56.3% / +52.3%`**；`DSpark` Prose **`+22.0%`**、KO Code **`+18.5%`**、EN Struct **`+15.1%`**、`T=0.7` Code **`+14.4%`**；`CUPTI dropped=0` |

> **DeepSeek-V4.1（`ds41`）真のマルチスロット連続バッチ処理（`M = B` 常駐 KV、最大 `16` スロット）— 実機 GPU 統制 A/B 検証（`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`、`ctx=4096`、`T=0.0`、`PINNED_RAM` Engram-FP8）**：上記 `2× H200` Cycle 2 の `C=8` 数値（`80.14 tok/s`）は `forward_decode_batch`（`M = B`）実装前の直列 1 スロット KV スワップ経路での記録であり、`2× H200` での真 `M = B` バッチ再測定は未計測です。`4× Tesla V100-SXM2 16GB`（`sm_70`、PP-4、VRAM 常駐 `37.4%` + CPU AVX2 オフロード）での統制 A/B 実測では、`C=1` **`30.14 tok/s`**、旧直列 `C=8`（`VXDS_RESIDENT_KV_SLOTS=1`）**`29.09 tok/s`**（`0.97×`）、新真 `M = B` バッチ `C=4` **`61.60 tok/s`**（`2.04×`）、`C=8` **`78.45 tok/s`**（**`C=1` 比 `2.60×` / 旧直列 `C=8` 比 `2.70×`**）、`C=16`（`kv_slots=16`）**`80.40 tok/s`**（`34.94` `C=1` 比 `2.30×`）、ピン留め LRU 退避（`8` スロット / `4` 常駐）**`52.80 tok/s`**（`36.60` 比 `1.44×`）、`DSpark` `C=1`（`63.66`）→ `C=4` バッチ（`61.38`）→ `C=1`（`63.54`、完全一致復帰）を実証し、`2× V100` `TP+EP-2`（`lamport2=0ULP`、VRAM 常駐 `13.9%`）でも `C=1` `32.27` → `C=8` バッチ **`51.01 tok/s`**（`1.58×`）を確認しました。

### Blackwell (`sm_120a`) — 2x RTX 5090 64GB (575W/GPU, PCIe 5.0 x8, Core Ultra 9 285K, 187 GiB RAM)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Flash-422B-Pruned`** | MXFP4 184.2 GiB + MTP-MXFP4 5.85 GiB (100% Pinned RAM+VRAM, swap=0) | 4K: `1,427.9` / 4K(ctx4k): `1,487.8` / 16K: `2,626.1` / 32K: `3,010.0` | C4B-LRU EN Struct `30.52` / Code `29.25` (C5 whole `22.45` / `22.63`) | Native MTP (Lossless): EN Struct `36.46` (E[τ]=2.54) / EN Code `34.24` (E[τ]=2.06) / JSON-Guided `30.87` (E[τ]=3.17) | C=16 RAW steady `76.11` / overlap `96.39` | 4K PF `594.1→1,427.9` (2.40×); 4K PF `2.50x (+150.4%)`, MTP Struct `8.10x (+710.2%)`, RAW C4B `6.02x (+502.0%)`; `CUPTI dropped=0` |

---

## 5. マルチリグスケーリングおよびネイティブマイクロカーネルベンチマーク

### 5.1 Hy4.1-flash（220B MoE）：マルチリグスケーリング実測（Volta & Ampere）

| 構成 & ハードウェア | 8K 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス DFly2.1 投機デコード（`平均 / 最大 tok/s`） |
| :--- | ---: | ---: | ---: |
| CUDAXceed v1.0.0 (6x V100 SXM2 16GB sm_70, 2017 Volta) | **`1,656.2`** | **`85.47`** | `130.46` / **`180.91`** (E[τ]=3.51) |
| CUDAXceed v1.0.0 (1x A100 SXM4 80GB sm_80) | **`2,400.7`** | **`75.80`** | `101.05` / **`157.11`** |
| CUDAXceed v1.0.0 (2x A100 SXM4 80GB NV12 sm_80) | **`3,889.5`** | **`94.59`** | `137.55` / **`217.53`** |

### 5.2 Turing `sm_75`（Quadro RTX 6000）：ネイティブ TuringQ `TQ4`（`IMMA.8832`）マイクロカーネルベンチマーク

検証一致精度：`cos >= 0.999978`、`max_spill_bytes = 0`。

| 行列サイズ（`M × N × K`） | `TQ4 W4A8` E2E（`T`） | `TQ4 W4A8` GEMM（`T`） | `TQ4 W4A4` E2E（`T`） | `TQ4 W4A4` GEMM（`T`） |
| :--- | ---: | ---: | ---: | ---: |
| `1024 × 4096 × 14336` | `114.5` | `132.5` | **`156.5`** | **`190.3`** |
| `1024 × 8192 × 8192` | `124.8` | `135.4` | **`166.0`** | **`183.6`** |
| `1 × 14336 × 4096` | `2.1` | `2.2` | **`2.1`** | **`2.2`** |

### 5.3 NemoChonk-Flash-422B-Pruned（`2× A100-SXM4-80GB NV12`、100% HBM2e）：`FITQ 1.0 C7` vs `VTQ-Mixed C4`

| 指標（`sparkDash` ロスレス `T=0.0`） | `FITQ 1.0 C7`（`tok/s`） | `VTQ-Mixed C4`（`tok/s`） | 差分 |
| :--- | ---: | ---: | ---: |
| 4K Pure Prefill | **`4,124.2`** | `3,354.1` | **`+23.0%`** |
| Lossless RAW T=0.0 (10-prompt mean) | **`81.27`** | `77.59` | **`+4.7%`** |
| Lossless Native MTP T=0.0 (10-prompt mean) | **`176.18`** | `118.33` | **`+48.9%`** |
| Lossless Native MTP T=0.0 (peak) | **`254.28`** | `151.70` | **`+67.6%`** |
| Serve C=16 MTP Structured (steady) | **`1,194.81`** | `950.86` | **`+25.7%`** |
| Serve C=16 MTP Structured (overlap decode) | **`1,282.02`** | `1,103.21` | **`+16.2%`** |

### 5.4 Hopper `sm_90a`（1× H100 80GB & 2× H200 141GB SXM5 NV18）：Cycle 11b `DFlash2-B16`・ネイティブ `MXFP8` WGMMA・`2× H200` フル VRAM Cycle 2

#### 5.4.1 `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw` ロスレス `DFlash2-B16` EN/KO（Cycle 11b & Cycle 10）

100% HBM3 `VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`（`10,240` エキスパート `13.25 GB`、`f16` KV、厳密ロスレス `--no-relax`、`CUPTI dropped=0`、`SW/HW Thermal Slowdown = 0 us`）上でのウォームアップ除外 Best-of-2 実測：

| プロンプトセット・ドメイン | サイクル | 温度 | スループット（`tok/s`） | `E[τ]` | 最小 TTFT |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `sparkDash` EN — Structured（`structured_c1.json`） | **Cycle 11b** | `T=0.0` | **`826.55`** | `8.47` | `41 ms` |
| `sparkDash` EN — Code（`code_c1.json`） | **Cycle 11b** | `T=0.0` | **`760.91`** | `8.47` | `67 ms` |
| `sparkDash` EN — Grammar-Guided JSON（`json_guided_c1.json`） | **Cycle 11b** | `T=0.0` | **`529.51`** | `4.98` | `61 ms` |
| `sparkDash-KO` KO — Structured（`structured_c1.json`） | **Cycle 11b** | `T=0.0` | **`817.51`** | `8.47` | `55 ms` |
| `sparkDash` EN — Structured（`structured_c1.json`） | Cycle 10 | `T=0.7` | **`763.79`** | `8.47` | `43 ms` |
| `sparkDash` EN — Code（`code_c1.json`） | Cycle 10 | `T=0.7` | **`673.92`** | `7.94` | `69 ms` |
| `sparkDash` EN — Free JSON（`json_c1.json`） | Cycle 10 | `T=0.0` | **`394.99`** | `3.53` | `62 ms` |
| `sparkDash` EN — Prose（`prose_c1.json`） | Cycle 10 | `T=0.0` | **`347.51`** | `2.29` | `46 ms` |
| `sparkDash-KO` KO — Code（`code_c1.json`） | Cycle 10 | `T=0.0` | **`697.03`** | `7.94` | `91 ms` |
| `sparkDash-KO` KO — Free JSON（`json_c1.json`） | Cycle 10 | `T=0.0` | **`528.37`** | `5.52` | `91 ms` |

#### 5.4.2 ネイティブ Hopper `MXFP8` WGMMA（`sm_90a`、Test 17 `gpu-kcheck` & `dense kcheck`）

`1× NVIDIA H100 80GB HBM3 SXM5` および `2× NVIDIA H200 141GB HBM3e SXM5` にて検証済み（`STL=0`、`vx gpu-kcheck --synthetic` および `vx dense kcheck` ともに `0 failure(s)`）：

| ハードウェア・カーネルタイル | 一致精度（`relL2` / `max_err`） | エンドツーエンド性能（`4096×5120×5120`） |
| :--- | :--- | :--- |
| **`1× H100 80GB SXM5` — `MXFP8` ネイティブ `128×128` & `128×256` FP8 WGMMA**（`1-CTA` および `2×1 Cluster`、`256×512×512`） | `relL2 = 2.59e-02`、`max_err = 3.26e-01`（`0 failures`） | **`667.0 TFLOPS`（`0.32 ms`）** *（`gpu-kcheck`；`dense kcheck` では `667.3 TFLOPS`）* |
| **`2× H200 141GB SXM5` — `MXFP8` ネイティブ `128×128` & `128×256` FP8 WGMMA**（`GPU 0 / GPU 1`、`c2_kcheck`） | `relL2 = 2.59e-02`、`max_err = 3.26e-01`（`0 failures`） | **`695.9 TFLOPS`（GPU 0）/ `700.8 TFLOPS`（GPU 1）（`0.31 ms`）** |

#### 5.4.3 `2× H200 141GB SXM5 NV18` フル VRAM Cycle 2：`DeepSeek-V4.1-Flash`（`DSpark`）& `NemoChonk-Flash-422B`（`C=16` フラグ不要 Auto-DP バイパス）

**`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`（`100.0% HBM3e`、`15,360/15,360` エキスパート、`lamport2=0ULP`、`P4B coop4`、ウォームアップ除外 Best-of-2、`CUPTI dropped=0`）**：

| プロンプトセット・ドメイン（`DSpark` ロスレス） | 温度 | Cycle 1（`tok/s`） | Cycle 2（`tok/s`） | `E[τ]`（C2） | 最小 TTFT（C2） | Cycle 1 → Cycle 2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `sparkDash` EN — Structured（`structured_c1.json`） | `T=0.0` | `278.27` | **`320.41`** | `6.35` | `37 ms` | **`+15.1%`** |
| `sparkDash` EN — Code（`code_c1.json`） | `T=0.0` | `255.84` | **`228.55`** | `5.52` | `69 ms` | `-10.7%` *（`E[τ] 5.64→5.52`）* |
| `sparkDash` EN — Prose（`prose_c1.json`） | `T=0.0` | `147.66` | **`180.13`** | `3.10` | `42 ms` | **`+22.0%`** |
| `sparkDash` EN — Free JSON（`json_c1.json`） | `T=0.0` | `239.65` | **`260.56`** | `5.52` | `65 ms` | **`+8.7%`** |
| `sparkDash` EN — Grammar-Guided JSON（`json_guided_c1.json`） | `T=0.0` | — | **`276.59`** | `5.77` | `65 ms` | `100%` HBM3e |
| `sparkDash-KO` KO — Structured（`structured_c1.json`） | `T=0.0` | `280.73` | **`322.38`** | `6.35` | `56 ms` | **`+14.8%`** |
| `sparkDash-KO` KO — Code（`code_c1.json`） | `T=0.0` | `257.50` | **`305.03`** | `6.51` | `66 ms` | **`+18.5%`** |
| `sparkDash` EN — Structured（`structured_c1.json`） | `T=0.7` | `276.32` | **`295.26`** | `6.35` | `41 ms` | **`+6.9%`** |
| `sparkDash` EN — Code（`code_c1.json`） | `T=0.7` | `241.91` | **`276.85`** | `6.05` | `73 ms` | **`+14.4%`** |

**`NemoChonk-Flash-422B-Pruned-MXFP4`（`2× H200 NV18`、`C=16` RAW `T=0.0`、フラグ不要 Auto-DP バイパス + `VX_M5_HOPPER_DENSE_F16=1`、`CUPTI dropped=0`）**：

| ワークロード（`sparkDash` `C=16` RAW） | C1 自動 DP（2× オフロード） | C1 明示的 `TP+EP-2` | **C2 フラグ不要 `TP+EP-2` + Dense FP16** | C2 vs. C1 `TP+EP-2` | C2 vs. C1 自動 DP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| EN Structured（`steady / overlap-dec`、`最小 TTFT`） | `159.86 / 168.75`（`1,530 ms`） | `431.88 / 486.81`（`629 ms`） | **`578.54 / 642.69`**（**`411 ms`**） | **`+34.0% / +32.0%`**（TTFT `-34.7%`） | **`3.62× / 3.81×`** |
| EN Code（`steady / overlap-dec`、`最小 TTFT`） | `96.35 / 103.80`（`2,232 ms`） | `376.67 / 427.73`（`767 ms`） | **`479.58 / 538.09`**（**`546 ms`**） | **`+27.3% / +25.8%`**（TTFT `-28.8%`） | **`4.98× / 5.18×`** |

### 5.5 Volta `sm_70`（Tesla V100）：`FITQ 2.0`（`Muse-Glimmer-1.5-30B`）物理ルーフライン進展

`sm_70` および `sm_86` 全域で `296` Dense + `119` MoE FITQ 2.0 カーネルのスピル／スタック `0 B` を検証済み：

| ワークロード・トポロジ | ベースライン（`tok/s`） | `v1.1.0` 最終（`tok/s`） | 高速化倍率・ルーフライン根拠 |
| :--- | ---: | ---: | :--- |
| 1× V100 `M=1` デコード（ロスレス RAW） | `20.81` | **`51.80`** | **`2.49×`**（`71.4 tok/s` HBM2 ルーフラインの `72.5%`、GEMV `89.6%` HBM2） |
| 2× V100 NVLink TP2 `M=1` デコード（ロスレス RAW） | `31.11` | **`74.39`** | **`2.39×`**（厳密 greedy `T=0.0` 完全一致） |
| 1× V100 4K 純粋プリフィル（`HMMA.884` DirectRegTC） | `152.4` | **`626.2`** | **`4.11×`** |
| 2× V100 NVLink TP2 4K 純粋プリフィル | `296.6` | **`1,133.3`** | **`3.82×`** |
| 1× V100 サービング `C=2`（合計 / 純粋デコード） | `7.34 / 8.40` | **`55.90 / 75.60`** | **合計 `7.62×` / 純粋 `9.00×`**（`C=4`：`66.48` `5.13×`；`C=8`：`78.65` `3.75×`） |
| 1× V100 + 64 コア EPYC 7452 CPU AVX2 オフロード（`65.1%` FFN） | `0.42` | **`9.60`** | **E2E `22.9×`**（CPU カーネル `1,580.3 → 47.3 ms/tok`、`33.4×`、PCIe H2D ルーフライン飽和） |

### 5.6 XQ v2.2（`VXQ v2.1` / `ATXQ v2` / `TXQ v1` + `XQ-Forge v2.2`）：`Qwen3-8B` 品質および実機シリコン速度

全 `Qwen3-8B`（36 層 / 252 線形射影、`Q8_0` LM ヘッド）チェックポイントは `XQ-Forge v2.2`（Block-ActOrder シューア補行列 LDLQ + 非対称 GPTAQ `asym_alpha=0.25` + 完全分離 `wiki.train.raw` `64 × 2048 = 131,072` トークンによる `+0 B` 無次元乗算ゲイン E2E Forward-KL ヒーリング）で量子化し、`wiki.test.raw` で評価しました（全 `299,078` BPE トークン → 非重複 `146 × 2048 = 299,008` 入力トークンへ分割し末尾余り `70` トークンを除外；PPL および全語彙 Top-64+テール Forward-KL は `146 × 2047 = 298,862` 次トークン予測を分母として集計）。`TXQ v1` ルーフラインデコードカーネル（`src/dense/kern/gpu_xq_v22.cuh` `k_txq_dp4a_gemv<KS, 1, NWARPS, ..., SK>`、`KS=3..8`、`(NWARPS, SK) ∈ {(1,1),(2,1),(4,1),(8,1),(8,3)}`）の全 9 GPU アーキテクチャ（`sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_89`、`sm_90a`、`sm_100a`、`sm_103a`、`sm_120a`）270 個の `M=1` インスタンスすべてで `0 B` レジスタスピル（`39–66 regs`、`<= 8,704 B` SMEM）を確認済みです。

#### 5.6.1 `Qwen3-8B` WikiText-2 テスト品質（`seq = 2048`、`146` チャンク = 入力 `299,008` / 評価 `298,862` トークン）

| 構成 | 実効 `bpw` | GGUF 容量 | スケール方式 | Pre-Heal PPL | Pre-Heal Test KL | Post `+0 B` Heal PPL | Post-Heal Test KL |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `Q8_0` 教師基準 | `8.500` | `8.11 GiB` | `Blk32` | `9.7397` | `0.0000` | — | — |
| **`VXQ_T4.0-Fast`**（`Q2` 1-IMAD） | `4.125` | `4.574 GiB` | `Blk128F16` | **`9.8598`** | **`0.0162`** | **`9.6218`**\* | **`0.0170`** |
| **`VXQ_T3.5`** | `3.625` | `4.169 GiB` | `Blk128F16` | **`9.9761`** | **`0.0325`** | **`9.6068`**\* | **`0.0307`** |
| **`VXQ_T3.0`** | `3.125` | `3.765 GiB` | `Blk128F16` | **`10.1784`** | **`0.0625`** | **`9.7137`**\* | **`0.0546`** |
| **`TXQ_T3.0`（`1D-0OutHad`）** | **`3.008`** | **`3.669 GiB`** | `RowF32` | **`10.1843`** | **`0.0703`** | **`9.8376`**（`+1.00%`） | **`0.0602`**（`-14.4%`） |
| **`TXQ_T2.5`（`1D-0OutHad`）** | **`2.508`** | **`3.265 GiB`** | `RowF32` | **`10.7298`** | **`0.1344`** | **`10.0698`**（`+3.39%`） | **`0.1050`**（`-21.9%`） |
| **`VXQ_T2.0`** | **`2.125`** | **`2.957 GiB`** | `Blk128F16` | **`11.7020`** | **`0.2716`** | **`10.4818`**（`+7.62%`） | **`0.1904`**（`-29.9%`） |
| **`TXQ_T2.0`（`1D-0OutHad`）** | **`2.008`** | **`2.861 GiB`** | `RowF32` | **`11.9490`** | **`0.2886`** | **`10.6359`**（`+9.20%`） | **`0.1956`**（`-32.2%`） |
| `TXQ-2D`（2D 二重アダマール A/B） | `2.008` | — | `RowF32` | `11.8066` | `0.2646` | `10.6517`（`+9.36%`） | `0.1939` |
| `TXQ_T2.0` RTN（アブレーション） | `2.008` | — | `RowF32` | `45.9511` | `1.7604` | `45.9511` | `1.7604` |

> *\*`VXQ`（`Blk128F16`、`54.26M` FP16 ブロックスケール）は教師 Forward-KL を低下させつつ `wiki.test.raw` に軽微なドメイン校正効果を得るため、Pre-Heal PPL・Post-Heal PPL・Teacher Forward-KL の 3 指標を併記しています。*

#### 5.6.2 実機シリコン・ランタイム速度（`Qwen3-8B`、100% Full-VRAM、`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`、純 AR `T=0.0`、`--no-drafter`、Best-of-3）

**Volta `sm_70`（`Tesla V100-SXM2-16GB`、80 SMs、`815 GB/s` HBM2、`Q8_0` LM ヘッド）**：

| 構成 | 容量 | `1×` デコード（EN / KO） | `2× NVLink TP=2` | `4K / 16K / 32K` 純プリフィル（`tok/s`） | `C=16` 純デコード（`agg`、`TTFT`） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` 基準 | `8.11 GiB` | `80.26` | `119.63` | `3,473.1 / 2,428.4 / 1,780.6` | `249.82`（`167.50`、`255.8 ms`） |
| **`VXQ_T4.0-Fast`** | `4.57 GiB` | **`127.20`** / `126.65` | **`166.22`** | `3,591.0 / 2,485.9 / 1,804.7` | **`881.45`**（`774.65`、`21.1 ms`、`4.62×`） |
| **`VXQ_T3.5`** | `4.17 GiB` | **`117.09`** / `116.88` | **`153.44`** | `3,571.8 / 2,487.7 / 1,810.2` | **`853.74`**（`753.69`、`21.1 ms`、`4.50×`） |
| **`VXQ_T3.0`** | `3.77 GiB` | **`120.42`** / `120.33` | **`175.86`** | `3,571.4 / 2,486.1 / 1,809.4` | **`851.18`**（`751.71`、`21.1 ms`、`4.49×`） |
| **`VXQ_T2.0`** | `2.96 GiB` | **`150.50`** / `150.64`（`1.88×`） | **`207.66`**（`1.74×`） | `3,593.4 / 2,487.9 / 1,803.9` | **`932.66`**（`814.31`、`21.0 ms`、**`4.86×`**） |
| **`TXQ_T3.0`**（`PRMT` `W=8/SK=3`） | `3.67 GiB` | **`132.14`**（`+19.3%`） | **`169.20`** | **`3,619.0 / 2,504.0 / 1,807.7`** | `576.77`（`462.79`、`56.4 ms`、`2.76×`） |
| **`TXQ_T2.5`**（`PRMT` `W=8/SK=3`） | `3.27 GiB` | **`135.78`** / `135.30` | **`170.94`** | — | — |
| **`TXQ_T2.0`**（`PRMT` `W=8/SK=3`） | `2.86 GiB` | **`141.96`** / `141.76`（`1.77×`） | **`191.36`**（`1.60×`） | `3,610.2 / 2,495.2 / 1,812.1` | `535.92`（`429.64`、`54.9 ms`、`2.56×`） |

**Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`、28 SMs、`335 GB/s` GDDR6、Windows 11 WDDM、MSVC 19.44 `/W4 /WX` + CUDA 12.9、`Q8_0` LM ヘッド）**：

| 構成 | 容量 | `1×` デコード（EN / KO） | `4K / 16K / 32K` 純プリフィル（`tok/s`） | `C=16` 純デコード（`agg`、`kv=int8 ctx=1024`） |
| :--- | ---: | ---: | ---: | ---: |
| **`TXQ_T3.0`**（`PRMT` `W=8/SK=3`） | `3.67 GiB` | **`69.16`** / **`69.38`**（`+10.8%`） | **`2,067.6 / 1,472.9 / 1,051.5`** | **`564.30`**（`496.09`、`TTFT 32.9 ms`） |
| **`TXQ_T2.0`**（`PRMT` `W=8/SK=3`） | `2.86 GiB` | **`75.03`** / **`75.24`**（`+16.4%`） | **`2,126.0 / 1,592.1 / 1,065.5`** | **`546.38`**（`481.12`、`TTFT 32.0 ms`） |

### 5.7 XQ v3.0（`XQ-Forge v3.0` + Volta ルーフラインランタイムおよび 72 ブロック融合 Mixed-`VXQ`）

全 `XQ v3.0` チェックポイントは **XQ v2.2 と 100% ワイヤ互換**です（`VXQ v2.1` `80..92`、`ATXQ v2` `96..108`、`TXQ v1` `112..117`）。ランタイム強化として `k_vxq2_dp4a_m1_splitk_sm70`（`u8x4` `dp4a.u32.s32` + `sum_a` split-K、`0 B` スピル）、`k_txq_hmma_sm70`（`0x6000` 直結 `HMMA.884` `M=2..32`、`0 B` スピル、バッチ `TXQ` `+45–59%`）、ワイド `k_rmsnorm_and_rot128_wide`（CTA あたり `8→32` ワープ、行あたり `1024` スレッド）+ `M=1` 未使用 FP32/FP16 回転書込省略、`FlashAttn_Glob` Split-K ツリー縮約（`C=16` `2.38×`）、40-GPU シリコンアトラス `sm_90a`/`sm_100a`/`sm_103a` 強化を含みます。

#### 5.7.1 `Qwen3-8B` 非重複 4 分割 OOD 品質（`wt_test` + `ood_code` + `ood_en` + `ood_ko`、教師 `Q8_0` PPL `9.740 / 3.115 / 8.124 / 6.235`、`Q8_0` LMH 本体同条件比較）

4 テスト分割と重複 0% のバランス多領域チャンクのみで校正および `200` 歩 Proximal Forward-KL ヒーリング（`prox_lambda=5e-3`）を実施（`KL` および `EAR` はスパース教師 `Top-64 + 集約残余テール` 基準で算出し、`EAR` は Top-64 + 集約テール上界）：

| 構成（`Qwen3-8B`） | 実効 `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL（v2.2 比）** | **OOD-AVG EAR** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wave 4 v2.2 `VXQ_T2.0`（基準） | `2.125` | `10.481 / 0.1904` | — | — | — | `0.4716` | `0.7788` |
| Wave 4 v2.2 `TXQ_T2.0`（基準） | `2.008` | `10.635 / 0.1955` | — | — | — | `0.4690` | `0.7827` |
| Wave 4 v2.2 `TXQ_T2.5`（基準） | `2.508` | `10.071 / 0.1050` | — | — | — | `0.2469` | `0.8514` |
| Wave 4 v2.2 `TXQ_T3.0`（基準） | `3.008` | `9.835 / 0.0602` | — | — | — | `0.1382` | `0.8931` |
| **`B8` `VXQ_T2.0` v3**（均一） | `2.125` | `11.399 / 0.2775` | `3.717 / 0.2774 / 0.8619` | `8.899 / 0.2071 / 0.8625` | `6.342 / 0.0905 / 0.9095` | **`0.1917`**（`-59.4%`） | **`0.8780`** |
| **`B1` `TXQ_2.0` v3**（均一） | `2.008` | `11.223 / 0.2616` | `3.681 / 0.2633 / 0.8673` | `8.899 / 0.2002 / 0.8636` | `6.309 / 0.0883 / 0.9113` | **`0.1839`**（`-60.8%`） | **`0.8807`** |
| **`B7` `TXQ_2.0` v3 混合**（`min_ks=3`） | `2.008` | `11.230 / 0.2570` | `3.669 / 0.2582 / 0.8701` | `8.898 / 0.1966 / 0.8669` | `6.352 / 0.0851 / 0.9131` | **`0.1800`**（`-61.6%`） | **`0.8834`** |
| **`B10` 72 ブロック融合 Mixed-`VXQ` v3** | **`2.250`** | `11.255 / 0.2527` | `3.654 / 0.2567 / 0.8688` | `8.864 / 0.1866 / 0.8714` | **`6.359 / 0.0778 / 0.9166`** | **`0.1737`**（`-63.2%`） | **`0.8856`** |
| **`B9` `TXQ_2.125` v3 混合**（`min_ks=4`） | **`2.125`** | **`10.994 / 0.2259`** | **`3.618 / 0.2367 / 0.8769`** | **`8.730 / 0.1741 / 0.8748`** | **`6.315 / 0.0734 / 0.9194`** | **`0.1614`**（`-65.8%`） | **`0.8904`** |

#### 5.7.2 単一 V100 実機ランタイム速度（`Tesla V100-SXM2-16GB`、100% Full-VRAM、純 AR `T=0.0`、`lossless=yes`、Best-of-3）

汎用 Dense CLI で再現可能です（注記：Dense `qwen3` モデルでは MoE 向け `vx-prefill` ではなく、合成プロンプトトークン・ウォームアップ除外の `vx dense run --prefill-only <L>` を使用します）：
- `M=1` デコード：`vx dense run <model.gguf> --devices 0 --no-drafter --no-vision --ctx 4096 --max-tokens 128 --temp 0.0 --reps 3 --prompt-file benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json`
- `C=16` サービング：`vx dense bench-serve --model <model.gguf> --devices 0 --ctx 4096 --max-tokens 128 --concurrency 16 --prompt-file benchmarks/prompts/qwen4_35b/sparkdash/code_c16.json`
- `4K / 16K / 32K` 純プリフィル（合成プロンプトトークン、ウォームアップ除外 Best-of-3）：`vx dense run <model.gguf> --devices 0 --no-drafter --no-vision --ctx $((L+64)) --prefill-only $L --reps 3`（`L ∈ {4096, 16384, 32768}`）

| 構成（`Qwen3-8B` + 別記以外は `VXQ_T4F` LMHead） | GGUF 容量 | `M=1` デコード（`tok/s`） | `C=16` サービング（`agg / pure_dec`、`TTFT`） | `4K / 16K / 32K` 純プリフィル（`tok/s`） |
| :--- | ---: | ---: | ---: | ---: |
| **`B8` `VXQ_T2.0` v3 + `VXQ_T4F` LMH**（均一融合） | `2.640 GiB` | **`202.18`** | **`1,012.76 / 1,161.38`**（`20.7 ms`） | `3,594.2 / 2,509.2 / 1,823.4` |
| **`B10` 72 ブロック融合 Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.740 GiB`** | **`196.48`** | **`964.12 / 1,130.07`**（`20.0 ms`） | **`3,737.7 / 2,634.9 / 1,892.1`** |
| **`B10` 72 ブロック融合 Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.057 GiB` | **`182.96`** | **`842.44 / 964.48`**（`20.3 ms`） | — |
| **`B9` Mixed-`TXQ` `2.125`（5 ティア）+ `VXQ_T4F` LMH** | `2.639 GiB` | **`145.49`** | **`799.63 / 850.68`** | `3,607.5 / 2,563.2`（`4K / 16K`） |
| **`B7` Mixed-`TXQ` `2.0`（6 ティア）+ `VXQ_T4F` LMH** | `2.544 GiB` | **`141.54`** | **`791.11 / 841.90`** | `3,510.5`（`4K`） |

### 5.8 XQ v4.0（`XQ-Forge v4.0` + バリアレス 4-ワープ `dp4a`、1 起動 `FlashAttn+Rot128`、144 ブロック分離 Mixed-`VXQ`）

全 `XQ v4.0` チェックポイントは **XQ v2.2 / v3.0 と 100% ワイヤ互換**です（`VXQ v2.1` `80..92`、`ATXQ v2` `96..108`、`TXQ v1` `112..117`）。ランタイム強化として、バリアレス 4-ワープ `k_vxq2_dp4a_m1_4warp_sm70`（`REG:40, LOCAL:0`、`N > 8192`）および `k_atxq_dp4a_m1_4warp`（`dp4a.u32.s32` + `-kCtrF*sum_a`、全 `cc_maj >= 7` 解放）、1 起動 32-ワープ融合 `k_flash_tree_attention_d128_rot128_m1<KV_INT8, 32>`（`REG:43/45, LOCAL:0`）、VRAM 常駐層向け 144 ブロック分離 `wo`/`ffn_down` 混合精度融合（追加起動 `0` 回）を含みます。Tesla V100（`sm_70`）および GeForce RTX 3060（`sm_86`、MSVC 19.44 `/W4 /WX` + CUDA 12.9）の両方で `axd_kcheck` **`24/24` PASS（`0` 失敗）**を確認済みです。

#### 5.8.1 `Qwen3-8B` 非重複 4 分割 OOD 品質（`XQ-Forge v4.0`、`240` 歩 Proximal Forward-KL、`Q8_0` LMH 本体同条件比較）

| 構成（`Qwen3-8B`） | 実効 `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL（v2.2 / v3 比）** | **OOD-AVG EAR** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V4_A2` `VXQ_T2.0` v4.0**（均一、`+0 B`） | `2.125` | **`11.359 / 0.2662`** | **`3.727 / 0.2696 / 0.8653`** | **`8.966 / 0.2011 / 0.8652`** | **`6.347 / 0.0859 / 0.9121`** | **`0.1855`**（`-60.7%` / `-3.2%`） | **`0.8809`** |
| **`V4_B2` 144 ブロック融合 Mixed-`VXQ` v4.0**（`min=T2.0`） | **`2.250`** | **`11.219 / 0.2456`** | **`3.663 / 0.2519 / 0.8701`** | **`8.865 / 0.1848 / 0.8724`** | **`6.311 / 0.0770 / 0.9178`** | **`0.1712`**（`-63.7%` / `-1.4%`） | **`0.8868`** |
| **`V4_C2` Mixed-`TXQ` `2.125` v4.0**（`min_ks=4`、`+0 B`） | **`2.125`** | **`11.043 / 0.2251`** | **`3.606 / 0.2338 / 0.8777`** | **`8.817 / 0.1727 / 0.8775`** | **`6.286 / 0.0699 / 0.9211`** | **`0.1588`**（`-66.1%` / `-1.6%`） | **`0.8921`** |

#### 5.8.2 実機シリコン・ランタイム速度（`Tesla V100-SXM2-16GB` ＆ `RTX 3060 12GB`、100% Full-VRAM、純 AR `T=0.0`、`lossless=yes`、Best-of-3）

**Volta `sm_70`（`Tesla V100-SXM2-16GB`、`Qwen3-8B`、`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`、`--prefill-only`）**：

| 構成（`Qwen3-8B`） | GGUF 容量 | `M=1` デコード EN / KO（`tok/s`） | `C=16` サービング（`agg / pure_dec`、`TTFT`） | `4K / 16K / 32K` 純プリフィル（`tok/s`） |
| :--- | ---: | ---: | ---: | ---: |
| **`V4_A2` `VXQ_T2.0` v4.0 + `VXQ_T4F` LMH** | `2.640 GiB` | **`232.83 / 231.24`**（v3 比 `+15.2%`） | **`1,002.01 / 1,180.77`**（`20.2 ms`） | **`3,760.5 / 2,642.2 / 1,896.7`** |
| **`V4_A2` `VXQ_T2.0` v4.0 + `Q8_0` LMH** | `2.957 GiB` | **`214.45 / 212.36`** | **`857.81 / 983.56`**（`20.1 ms`） | — |
| **`V4_B2` 144 ブロック融合 Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.741 GiB`** | **`222.61 / 221.23`**（v3 比 `+13.3%`） | **`977.51 / 1,149.39`**（`20.4 ms`） | **`3,711.7 / 2,583.9 / 1,881.6`** |
| **`V4_B2` 144 ブロック融合 Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.058 GiB` | **`204.41 / 203.22`**（v3 比 `+11.7%`） | **`843.67 / 967.31`**（`20.4 ms`） | — |
| **`V4_C2` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH** | `2.639 GiB` | **`155.10 / 154.71`**（v3 比 `+6.6%`） | **`796.47 / 900.58`**（`19.7 ms`） | **`3,628.0 / 2,581.7 / 1,862.1`** |
| **`V4_C2` Mixed-`TXQ` `2.125` + `Q8_0` LMH** | `2.956 GiB` | **`147.77 / 146.89`** | **`703.41 / 783.17`**（`19.8 ms`） | — |

**Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`、Windows 11 WDDM、MSVC 19.44 `/W4 /WX` + CUDA 12.9、`gemma4-12b`）**：
- `VXQ_T2`：`65.92 → 69.46 tok/s`（`+5.4%`）· `ATXQ_T2`：`67.47 → 67.97 tok/s`（`+0.7%`）。

### 5.9 XQ v4.0 コンシューマー Ampere（`sm_86`）、ネイティブ `XQ-KV v2`、176B MoE `VXQ_T2.0` 実運用検証

全変更は Linux 7 アーキテクチャ CUDA（`-Werror`、`sm_70;75;80;86;89;90a;120a`）および Windows 11 MSVC 19.44（`/W4 /WX` + CUDA 12.9 `sm_86`）の両方で警告 `0`・エラー `0` でビルドされ、`Tesla V100-SXM2-16GB`（`sm_70`）で `AXD_KCHECK_ONLY_XQ=1 vx dense kcheck` **`35/35` PASS（`0` 失敗）**、`GeForce RTX 3060 12GB`（`sm_86`）で全 Dense スイート `vx.exe dense kcheck --device 0` **`0` 失敗**を確認済みです（`VXQ_T2 M=64` IMMA 整合 `pf_KL=1.25e-05`、`XQ-KV v2` `scalar_cos=1.000000` / `wmma_cos=1.000000`、`code_byte_diffs=0`、`2L E2E Tree+Commit+BatchedPrefill+C=2` `c2_iso_KL=0.00e+00` を含む）。

#### 5.9.1 コンシューマー Ampere `sm_86` 4 方式 `XQ v4.0` ランタイム＆直結 `INT8 IMMA` プリフィル（`GeForce RTX 3060 12GB`）

ハードウェア・測定条件：`NVIDIA GeForce RTX 3060 12GB`（`sm_86`、28 SMs、GDDR6 実測読込 `339.2 GB/s`、Windows 11 WDDM、使用可能 VRAM ガード `5.25 GiB`）、`Qwen3-8B XQ v4.0`、`INT8 KV`（`M=1` は `ctx=4096` / `max-tokens=128`、`C=16` は `ctx=1024` / `max-tokens=64`）、`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`、純 AR `T=0.0`、`lossless=yes`、Best-of-3。`sm_75+` 直結 `VXQ` `INT8 IMMA` プリフィル（重み SMEM `0 B`、スピル `0`）の解放により、`V4_A2 VXQ_T2.0` の `4K` 純プリフィルが **`9.92×`**（`208.5 → 2,067.3 tok/s`）に向上しました。

| 構成（`Qwen3-8B XQ v4.0`、`RTX 3060 12GB`） | GGUF 容量 | `M=1` デコード EN / KO（`tok/s`） | `C=16 ctx=1024`（`agg / pure_dec`、`TTFT`） | `4K / 16K` 純プリフィル（`tok/s`） |
| :--- | ---: | ---: | ---: | ---: |
| **`V4_A2` `VXQ_T2.0` + `VXQ_T4F` LMH** | `2.640 GiB` | **`113.64`**（FP16 KV `114.19`）/ `104.86` | `501.78 / 669.02`（`33.4 ms`） | **`2,067.3 / 1,557.0`**（`208.5` 比 `9.92×`） |
| **`ATXQ_T2.0` + `ATXQ_T4F` LMH** | `2.640 GiB` | `105.97` / `104.74` | **`689.89 / 972.69`**（`27.6 ms`、`+45.4%`） | **`2,345.1 / 1,716.5`**（`+13.4% / +10.2%`） |
| **`V4_B2` 144 ブロック Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | `2.741 GiB` | `108.34` / **`107.01`** | `522.09 / 698.60`（`32.4 ms`） | **`2,039.1 / 1,558.1`**（`32K`：`1,175.7`\*） |
| **`V4_C2` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH** | `2.639 GiB` | `78.99` / `76.25` | `547.60 / 734.19`（`31.0 ms`） | **`2,124.8 / 1,577.6`** |

*\*`V4_B2` `32K` 純プリフィル（`ctx=32832`、`INT8 KV`、`4.67 / 5.28 GiB` VRAM）は Best-of-2 計測値です（`4K / 16K / 32K = 2,074.5 / 1,557.9 / 1,175.7 tok/s`）。*

#### 5.9.2 ネイティブ `XQ-KV v2`（`--kv-mode xq2 | xq3 | xq4`）実機シリコン速度＆VRAM 圧縮（`Qwen3-8B V4_B2`）

`XQ-KV v2` はオンライン平均中心化直交 `R_128`（`H_128 * D_s`）回転、球面 Beta Lloyd-Max（`2/3/4`-bit）、および 1-bit 不偏 QJL（`128` 次元 K+V ヘッドあたり `86 / 118 / 150 B` 対 `FP16` `512 B` = `-83.2% / -77.0% / -70.7%`）を採用し、1 サイクル `SHFL.IDX` ワープ・レジスタ重心 LUT、Warp-0 ホイスト `q_rot/sq`、コアレス KV ロード、バッチプリフィル（`k_xq_kv2_compute_head_means_batch`）、汎用 Anti-Stagger バースト結合、ならびに全世代 `sm_70..sm_120a` Tensor-Core `WMMA` FlashPrefill（`k_flash_prefill_xq_kv2_wmma`、厳密な QJL 対称直交随伴恒等式 `sq^T s_k = q_rot^T (D (H s_k))`、SMEM `29.25 KiB`、`wmma_cos = 1.000000`）で高速化されます。

**Volta `sm_70`（`Tesla V100-SXM2-16GB`、100% アイドル GPU、`Qwen3-8B V4_B2`、`sparkDash code_c1` `max-tokens=128` & `code_c16` `max-tokens=64`、純 AR `T=0.0`、`lossless=yes`、Best-of-3；`FP16/INT8` プリフィルは Best-of-2、`XQ-KV` WMMA プリフィルは Best-of-3）**：

| KV モード（`128-d K+V バイト`） | `M=1` KV（`ctx=4096`） | `M=1` デコード（`tok/s`） | `C=16 ctx=4096` KV（`65,536` tok） | `C=16 ctx=4096`（`agg / pure_dec`、`TTFT`） | `4K / 16K / 32K` プリフィル（`tok/s`、`ctx=32832` KV） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `FP16`（`512 B`、`0%`） | `581.6 MiB` | `228.14` | `9,306.0 MiB` | `856.42 / 1,143.84`（`19.6 ms`） | `3,686.8 / 2,583.7 / 1,876.7`（`4,622.6 MiB`） |
| `INT8`（`256 B`、`-48.4%`） | `299.9 MiB` | `217.73` | `4,798.4 MiB` | `865.91 / 1,159.14`（`19.6 ms`） | `3,655.9 / 2,554.6 / 1,854.8`（`2,383.5 MiB`） |
| `FP4`（`136 B`、`-71.9%`） | `163.6 MiB` | `164.34` | `2,617.3 MiB` | `378.72 / 1,063.56`（`109.7 ms`） | — |
| **`XQ-KV4`**（`150 B`、**`-70.7%`**） | `170.4 MiB` | **`185.86`**（`+60.5%`†） | `2,726.4 MiB`（`-6.34 GiB`） | **`790.30 / 1,068.99`**（`21.8 ms`） | **`2,694.2 / 1,400.1 / 842.3`**（`1,354.3 MiB`） |
| **`XQ-KV3`**（`118 B`、**`-77.0%`**） | `134.0 MiB` | **`185.13`**（`+30.6%`†） | `2,144.7 MiB`（`-6.91 GiB`） | **`784.69 / 1,054.36`**（`21.6 ms`） | **`2,609.9 / 1,324.5 / 764.9`**（`1,065.4 MiB`） |
| **`XQ-KV2`**（`86 B`、**`-83.2%`**） | **`97.7 MiB`** | **`188.86`**（`+13.6%`†） | **`1,563.1 MiB`**（`-7.47 GiB`） | **`800.70 / 1,085.84`**（`21.7 ms`、FP16 の `95.0%`） | **`2,699.7 / 1,348.6 / 785.2`**（`776.5 MiB`） |

*†同一 `V4_B2` チェックポイント上の `SHFL.IDX` 最適化前（`115.77 / 141.76 / 166.29 tok/s`）比の `M=1` 向上率。`C=16` はバッチプリフィル・Anti-Stagger 適用前（`362.47 / 357.43 / 365.48` agg；`394.78 / 388.80 / 398.05` pure dec；`111.0 / 111.7 / 110.5 ms` TTFT）比で **総スループット `2.18–2.20×`**、**純デコード `2.71–2.73×`**、**TTFT `5.1×` 短縮**。*

**Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`、デスクトップ `5.27 GiB` 使用可能 VRAM ガード、`Qwen3-8B V4_B2`、`sparkDash code_c1 / code_c16` `max-tokens=64`、純 AR `T=0.0`、`lossless=yes`、Best-of-3；`4K/16K/32K` プリフィルは Best-of-2）**：

| KV モード | `M=1` デコード（`ctx=4096`） | `C=16 ctx=4096`（`5.27 GiB` VRAM 予算） | `C=16 ctx=1024`（`agg / pure_dec`、`TTFT`） | `4K / 16K / 32K` プリフィル（`ctx=32832`、総 VRAM） |
| :--- | ---: | ---: | ---: | ---: |
| `FP16` | `111.51` | **OOM**（`必要 >= 9.57 GiB`） | — | **OOM**（`4,622.6 MiB` KV、Attention `10/36` 層のみ常駐） |
| `INT8` | `109.98` | **OOM**（`4,798.4 MiB` KV、Attention `9/36` 層のみ常駐） | `522.09 / 698.60`（`32.4 ms`、`3.67 GiB`） | `2,074.5 / 1,557.9 / 1,175.7`（`4.67 GiB`） |
| `FP4` | `102.55` | `418.36 / 633.16`（`53.4 ms`、`5.02 GiB`） | `415.16 / 621.96`（`52.8 ms`、`3.12 GiB`） | — |
| **`XQ-KV4`** | **`100.69`** | **`458.64 / 626.77`**（`37.7 ms`、`5.13 GiB`） | `451.84 / 627.61`（`39.9 ms`、`3.15 GiB`） | `1,348.3 / 588.3 / 335.7`（`3.66 GiB`） |
| **`XQ-KV3`** | **`104.27`** | **`447.48 / 618.62`**（`39.8 ms`、`4.56 GiB`） | `446.53 / 614.11`（`39.5 ms`、`3.00 GiB`） | `1,331.6 / 583.9 / 334.6`（`3.38 GiB`） |
| **`XQ-KV2`** | **`104.57`**（INT8 の `95.1%`） | **`458.17 / 633.51`**（`38.9 ms`、**`3.99 GiB`**、残 `1.28 GiB`） | **`459.37 / 636.89`**（`39.2 ms`、`2.86 GiB`） | `1,327.7 / 582.9 / 333.7`（`3.10 GiB`） |

#### 5.9.3 大規模 176B MoE `VXQ_T2.0` パイロット＆AVX2 INT8 CPU オフロード（`Qwen3.8-Flash-Next`、48L × 512 エキスパート）

`Qwen3.8-Flash-Next`（176B MoE）の全 `24,576` ルーティングエキスパート（`48 × 512`）を `VXQ_T2.0`（`2.125 bpw`、ヒーリングなし）へ量子化すると、エキスパート重みが **`4.0×`** 圧縮され（`128.35 GB` `Q8_0` → **`32.09 GB`** `VXQ_T2.0`）、**`3× Tesla V100-SXM2-16GB`（`48 GB` VRAM）での 100% Full-VRAM 実行（ミス `0` 件）**が可能になるとともに、単一 GPU RAM オフロード環境向け AVX2 INT8 `VXQ`/`ATXQ` CPU レーン（`VX_FITQ_CPU_I8=1`）も解放されます（`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`、`--gen 64`、`T=0.0`）：

| 構成（`Qwen3.8-Flash-Next` 176B MoE、`sparkDash` / `sparkDash-KO`） | エキスパート配置 / ヒット率 | Cold 64-tok（`tok/s`） | Warm Bench（`tok/s`） | 備考 |
| :--- | :--- | ---: | ---: | :--- |
| `Q8_0` 教師基準（`3× V100 16GB --gpu-mode pp`、`128.35 GB` エキスパート） | VRAM `7,654` + RAM `16,922`（`0.8610`） | `8.01`（EN） | `32.62` | `load 2,051.6 s`；エキスパート容量 `4.0×` |
| `VXQ_T2.0` `1× V100 16GB` + EPYC RAM（`FP32` CPU 活性、`int8 0/467`） | VRAM `8,220` + RAM `16,356`（`0.9496`） | `39.33`（EN） | `50.01` | `VX_FITQ_CPU_I8` 適用前ベースライン（`32.09 GB` エキスパート） |
| **`VXQ_T2.0` `1× V100 16GB` + EPYC RAM（`VX_FITQ_CPU_I8=1`、`int8 5/5`）** | VRAM `8,220` + RAM `16,356`（`0.9503`） | **`44.98`**（EN、**`+14.4%`**、`Q8_0` 比 `5.62×`） | **`51.01`** | 64 トークン出力が `3× V100` Full-VRAM と **100% ビット一致** |
| **`VXQ_T2.0` `3× V100 16GB` Hybrid（`PP[0,17) -> TP-EP-2[17,48)`）** | **`24,576 / 24,576` VRAM（`1.0000`、ミス `0`）** | **`73.66`**（EN、`Q8_0` 比 **`9.20×`**）/ `60.39`（KO） | **`74.79`** / `54.53` | `M=1` 最速 3 カード構成 |
| **`VXQ_T2.0` `3× V100 16GB` Pure PP（`--gpu-mode pp`、`M=1`）** | **`24,576 / 24,576` VRAM（`1.0000`、ミス `0`）** | **`62.55`**（EN、`Q8_0` 比 **`7.81×`**）/ **`62.64`**（KO） | **`63.18`** / **`62.53`** | `load 65.8 s`（`31.2×` 高速）；GPU あたり `3.60–4.29 GB` 余剰；`Q8_0` 教師と Python 本体 **51/51 連続トークン一致** |
| **`VXQ_T2.0` `3× V100 16GB` Pure PP（`--gpu-mode pp`、`C=16` EN `code_c16`）** | **`24,576 / 24,576` VRAM（`1.0000`、ミス `0`）** | **`181.82`**（`921` tok / `5.066 s`） | — | スピル発生 hybrid（`12.34 tok/s`）比 **`14.7×`**；GPU あたり `2.90–3.83 GB` 余剰 VRAM |

### 5.10 `XQ-KV v2` ルーフライン刷新、`Qwen3-14B` マルチモデル汎化、および実タスク / `4K–32K` NIAH 検証

最終コミットツリー全域で警告 `0`・エラー `0` を確認済み：Linux ホスト専用（`-DVX_CUDA=OFF -DVX_WERROR=ON`）**`38/38` CTest（`61.24 s`）**；Linux 7 アーキテクチャ Dense（`sm_70;75;80;86;89;90a;120a`、`-DVX_WERROR=ON`）全新規 `XQ-KV v2` カーネル（`gqa4_split` `80` レジスタ / `16 B` スタック、`split_combine`、`decompress_to_f16`、`head_dim ∈ {256, 512}`）**`0 B` スピル**；Linux Volta（`sm_70`）**`6/6` CTest** + `V100 GPUs 2,3` `AXD_KCHECK_ONLY_XQ=1 vx dense kcheck` **`0` 失敗**（`head_dim=256/512` `cos=1.000000`、`TP=2` 対単一 GPU `ar_KL=0.00e+00`、`tree_commit_KL=0.00e+00` 含む）；Windows MSVC 19.44（`/W4 /WX`、CUDA 12.9 `sm_86`）**警告 `0`** + `RTX 3060 12GB` `AXD_KCHECK_ONLY_XQ=1 vx.exe dense kcheck --device 0` **`34/34` PASS（`0` 失敗）**。

#### 5.10.1 `XQ-KV v2` `O(N)` ゼロ VRAM 展開プリフィル、`GQA4-Shared + Split-KV` デコード、および `TP=2` NVLink（`Qwen3-8B`、`V100`）

インライン圧縮プリフィルをタイル化 `O(N)` ゼロ VRAM 展開（`k_xq_kv2_decompress_to_f16<BITS>` → FP16 Tensor-Core FlashPrefill）へ置換し、単一ヘッドデコードループを `0 B` 内スタック `GQA4-Shared + Split-KV`（`k_flash_attention_xq_kv2_gqa4_split<BITS>`、`80` レジスタ = `3 CTAs/SM`）およびネイティブ `TP=2/4` NVLink（`tp2_engine.cu`）へ刷新することで、プリフィルと長文デコードの両ボトルネックを解消しました（`Tesla V100-SXM2-16GB`、純 AR `T=0.0`、`--no-drafter`、Best-of-3）：

| ハードウェア・モデル | KV モード（`ctx=36000` / `28672`） | `4K / 16K / 32K` 純プリフィル（`tok/s`） | `13.7K` `M=1` デコード（`tok/s`） | `27.5K` `M=1` デコード（`tok/s`） | `27.5K` `DFlash2`（`tok/s`、`E[τ]`） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1× V100` `Qwen3-8B Q8_0` | `FP16`（`36K` `5,068 MiB`） | `3,688.9 / 2,609.6 / 1,888.8` | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | `INT8`（`36K` `2,613 MiB`） | `3,641.1 / 2,577.8 / 1,861.5` | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | **`XQ-KV4`**（`1,485 MiB`） | **`3,478.5 / 2,553.0 / 1,862.2`**（`98.6%`） | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | **`XQ-KV3`**（`1,168 MiB`、`4.34×`↓） | **`3,495.1 / 2,554.4 / 1,863.5`**（`98.7%`） | — | — | — |
| `1× V100` `Qwen3-8B Q8_0` | **`XQ-KV2`**（`851 MiB`、`5.95×`↓） | **`3,479.7 / 2,553.0 / 1,861.9`**（`98.6%`） | — | — | — |
| `1× V100` `Qwen3-8B V4_B2`（`2.25 bpw`） | `FP16`（`28K` `4,038 MiB`） | — | `62.13` | `35.80` | `33.99`（`1.09`） |
| `1× V100` `Qwen3-8B V4_B2`（`2.25 bpw`） | `INT8`（`28K` `2,082 MiB`） | — | `51.42` | — | — |
| `1× V100` `Qwen3-8B V4_B2`（`2.25 bpw`） | **`XQ-KV4`**（`GQA4-Split`） | — | **`87.32`**（`1.41×` FP16） | **`56.06`**（`1.57×` FP16） | — |
| `1× V100` `Qwen3-8B V4_B2`（`2.25 bpw`） | **`XQ-KV3`**（`GQA4-Split`） | — | **`84.63`**（`1.36×` FP16） | **`52.03`**（`1.45×` FP16） | **`47.40`**（`1.39×`、`1.43`） |
| `1× V100` `Qwen3-8B V4_B2`（`2.25 bpw`） | **`XQ-KV2`**（`GQA4-Split`） | — | **`89.53`**（`1.44×` FP16） | **`55.52`**（`1.55×` FP16） | **`47.28`**（`1.39×`、`1.21`） |
| `2× V100 NV2 TP=2` `Qwen3-8B Q8_0` | `FP16`（`36K` `2,534 MiB`/GPU） | `32K: 3,275.2` | `16.80`（`pf 4,623.9`） | — | — |
| `2× V100 NV2 TP=2` `Qwen3-8B Q8_0` | **`XQ-KV4` / `XQ-KV3` / `XQ-KV2`** | `XQ-KV3 32K`：**`3,244.7`**（`99.1%`、`584 MiB`/GPU） | **`77.17` / `75.92` / `78.41`**（`4.52–4.67×`） | — | — |
| `2× V100 NV2 TP=2` `Qwen3-8B V4_B2` | `FP16`（`2,019 MiB`/GPU）対 **`XQ-KV3`**（`465 MiB`/GPU） | — | — | `9.35` → **`66.81`**（**`7.15×`**、`pf 3,638.9`） | — |

#### 5.10.2 マルチモデル汎化：`Qwen3-14B` `XQ-Forge v4.0 v4_b2`（`160 群`、`2.250 bpw`、`4.611 GiB`）

`Qwen3-14B`（`BF16`、40 層、`160` 分離グループ + `VXQ_T4F` LMHead、GPU 重み `3.84 GiB` + ホスト埋込 `0.77 GiB`）を `XQ-Forge v4.0`（`Beam-32/LA-6` + 単調 BCD + `160` 歩 Proximal E2E Forward-KL ヒーリング、`+0 B`）で量子化し、`tp2_engine.cu` の分離 `wo_type`/`ffn_down_type` を解放した実測結果です：

**非重複 4 分割・全語彙 OOD（`16 × 512` = 分割あたり `8,176` 評価トークン、計 `32,704` トークン、`BF16` 教師比）**：

| 段階（`Qwen3-14B V4_B2`、`2.250 bpw`） | `wt_test`（`BF16 10.9463`）PPL / KL / Top-1 | `ood_code`（`BF16 3.4509`）PPL / KL / Top-1 | `ood_en`（`BF16 8.5724`）PPL / KL / Top-1 | `ood_ko`（`BF16 9.3144`）PPL / KL / Top-1 | **3 分割 OOD 平均 KL / EAR / Top-1** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PTQ`（`Beam-32/LA-6` + BCD） | `12.8172 / 0.34717 / 77.03%` | `4.7203 / 0.34997 / 83.92%` | `9.4365 / 0.18457 / 84.48%` | `9.5687 / 0.11701 / 85.69%` | `0.21718 / 0.8600 / 84.70%` |
| **`HEAL-1`**（`160` 歩 Proximal KL、`+0 B`） | **`12.0372 / 0.28967`**（`-16.6%`）/ **`79.17%`** | **`4.2964 / 0.30079`**（`-14.1%`）/ **`84.36%`** | **`9.0986 / 0.16430`**（`-11.0%`）/ **`85.38%`** | **`9.5322 / 0.10653`**（`-9.0%`）/ **`86.29%`** | **`0.19054`**（`-12.3%`）/ **`0.8627`** / **`85.34%`** |

**マルチリグ実機ランタイム（`Qwen3-14B V4_B2 HEAL-1`、`4.611 GiB`、`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`、純 AR `T=0.0`、`lossless=yes`、Best-of-3；RTX 3060 長文プリフィル Best-of-2）**：

| ハードウェア・トポロジ | KV モード（総 VRAM / KV） | `M=1` デコード EN / KO（`tok/s`） | `4K / 16K / 32K` 純プリフィル（`tok/s`） | `13.7K / 27.5K` `M=1` デコード（`tok/s`） | `C=16 ctx=4096`（`agg / pure_dec`、`TTFT`） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `1× V100 16GB`（`sm_70`） | `FP16`（`4K` `4.69 GiB`、`36K` `5,631.2 MiB`） | `125.81 / 125.27` | `2,064.7 / 1,565.1 / 1,191.7` | `44.58 / 28.38` | `454.50 / 673.00`（`47.2 ms`、`14.28 GiB`） |
| `1× V100 16GB`（`sm_70`） | **`XQ-KV3`**（`4K` `4.20 GiB`、`36K` `1,297.8 MiB`） | `114.37 / 113.96` | **`2,011.6 / 1,548.6 / 1,184.3`**（`99.4%`） | **`46.43 / 28.32`** | `450.42 / 627.13`（`41.2 ms`、`6.51 GiB`） |
| `1× V100 16GB`（`sm_70`） | **`XQ-KV2`**（`4K` `4.16 GiB`、`36K` `945.9 MiB`） | `116.20 / 115.95` | **`2,013.6 / 1,541.5 / 1,184.4`**（`99.4%`） | **`49.96 / 30.97`**（`+12.1% / +9.1%`） | **`460.91 / 644.37`**（`40.9 ms`、`5.88 GiB`） |
| `2× V100 NV2 TP=2`（`sm_70`） | `FP16`（`4K` `2.50 GiB`/GPU、`36K` `2,815.6 MiB`/GPU） | **`176.59 / 175.43`** | **`3,873.1 / 2,920.2 / 2,244.7`**（`1.88×`） | `15.83 / 8.30` | — |
| `2× V100 NV2 TP=2`（`sm_70`） | **`XQ-KV3`**（`4K` `2.26 GiB`/GPU、`36K` `648.9 MiB`/GPU） | `153.01 / 166.04` | **`3,572.2 / 2,890.3 / 2,232.9`**（`99.5%`） | **`80.43 / 52.83`**（`5.08× / 6.37×`） | — |
| `2× V100 NV2 TP=2`（`sm_70`） | **`XQ-KV2`**（`4K` `2.24 GiB`/GPU、`28K` `376.8 MiB`/GPU） | **`168.81 / 168.90`** | — | **`85.41 / 57.35`**（`5.40× / 6.91×`） | — |
| `1× RTX 3060 12GB`（`5.16 GiB` WDDM） | `FP16` / `INT8`（`4K` `4.69` / `4.38 GiB`） | `57.90/58.25` · `58.33/57.24` | `ctx=32,832`：`FP16` **OOM** · `INT8` **FFN `60.5%` CPU スピル** | — | — |
| `1× RTX 3060 12GB`（`5.16 GiB` WDDM） | **`XQ-KV3`**（`4K` `4.20 GiB`、`16.6K` `4.64 GiB` Full-VRAM） | `55.54 / 55.58` | **`1,080.8 / 866.5`**（`ctx=16,640`、`100%` VRAM） | — | — |
| `1× RTX 3060 12GB`（`5.16 GiB` WDDM） | **`XQ-KV2`**（`4K` `4.16 GiB`、**`32.8K` `4.90 GiB` Full-VRAM**） | **`60.07 / 53.03`** | **`1,072.2 / 851.6 / 656.9`**（`ctx=32,832`、`100%` VRAM） | — | — |

#### 5.10.3 実タスク精度および `300/300 (100.0%)` `4K–32K` NIAH（`T=0.0`、`/no_think`、`1× V100`）

`vx dense serve` 経由で実タスク HumanEval（`164` 問、`pass@1`）、GSM8K（`200` 問）、ARC-Challenge（`250` 問）、および `4K / 8K / 16K / 32K` Needle-In-A-Haystack（深さ `5` × 長さ `4` = 構成あたり `20` 針；`Qwen3-8B` + `Qwen3-14B` 全 15 種の重み × KV 構成合計 **`300 / 300 = 100.0%`**）をエンドツーエンド評価しました：

| モデル・重み量子化（GGUF 容量） | KV モード | HumanEval（`164`） | GSM8K（`200`） | ARC-Challenge（`250`） | `4K–32K` NIAH（`20`） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen3-8B Q8_0` 教師（`8.54 GiB`） | `FP16` | `120 / 164`（`73.2%`） | `181 / 200`（`90.5%`） | `221 / 250`（`88.4%`） | **`20 / 20`（`100.0%`）** |
| `Qwen3-8B Q8_0` 教師（`8.54 GiB`） | `XQ-KV4` / `XQ-KV3` | — | `179`（`89.5%`）/ `173`（`86.5%`） | **`224`**（`89.6%`）/ **`221`**（`88.4%`） | **`20 / 20`** · **`20 / 20`**（`INT8`/`XQ-KV2`：`20/20`） |
| `Qwen3-8B TXQ` `2.125 bpw`（`B9`、`2.70 GiB`） | `FP16` / `XQ-KV3` | `108`（`65.9%`）/ `104`（`63.4%`） | **`174`**（`87.0%`）/ `158`（`79.0%`） | `198`（`79.2%`）/ `191`（`76.4%`） | **`20 / 20`** · **`20 / 20`** |
| `Qwen3-8B VXQ` `2.25 bpw`（`B10`、`2.80 GiB`） | `FP16` / `XQ-KV3` | `107`（`65.2%`）/ **`108`**（`65.9%`） | `160`（`80.0%`）/ `151`（`75.5%`） | `194`（`77.6%`）/ `182`（`72.8%`） | **`20 / 20`** · **`20 / 20`**（`XQ-KV4`/`XQ-KV2`：`20/20`） |
| `Qwen3-8B VXQ` `2.00 bpw`（`B8`、`2.70 GiB`） | `FP16` | `99 / 164`（`60.4%`） | `154 / 200`（`77.0%`） | `195 / 250`（`78.0%`） | **`20 / 20`（`100.0%`）** |
| **`Qwen3-14B V4_B2 HEAL-1`（`2.250 bpw`、`4.611 GiB`）** | **`FP16`** | **`121 / 164`（`73.78%`）** | **`172 / 200`（`86.0%`）** | **`209 / 250`（`83.6%`）** | **`20 / 20`（`100.0%`）** |
| **`Qwen3-14B V4_B2 HEAL-1`（`2.250 bpw`、`4.611 GiB`）** | **`XQ-KV3`**（`4.34×`↓） | **`116 / 164`（`70.73%`）** | **`172 / 200`（`86.0%`）** | **`213 / 250`（`85.2%`）** | **`20 / 20`（`100.0%`）** |
| **`Qwen3-14B V4_B2 HEAL-1`（`2.250 bpw`、`4.611 GiB`）** | **`XQ-KV2`**（`5.95×`↓） | — | — | — | **`20 / 20`（`100.0%`）** |

> [!NOTE]
> 上記の全数値は 14 実機リグ / 15 プロファイル（`v1.1.0` H100 80GB SXM5 Cycle 11b + 大規模 MoE W5–W6 オフロード、`2× H200 141GB SXM5 NV18` フル VRAM Cycle 2 + ネイティブ `MXFP8` WGMMA `667.0–700.8 TFLOPS`、V100 FITQ 2.0 ルーフライン、および検証済み XQ v2.2 / v3.0 / v4.0 / XQ-KV v2 / 176B MoE / `Qwen3-14B` 実機シリコンログを含む）の検証済みキャンペーンログから原数値のまま記録された CUDAXceed 独自の単体実測結果です。
