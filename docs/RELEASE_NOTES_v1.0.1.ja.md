# CUDAXceed v1.0.1 リリースノート — コミュニティ GGUF カーネル、エージェントサービング強化・4 パック事前ビルド配布

<p align="center">
  <a href="RELEASE_NOTES_v1.0.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.0.1** は、`CUDAXceed` および全 **10 特化派生リポジトリ**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed`、および軽量 `*-Dense` フォーク 5 種）全体で足並みをそろえた初のエコシステムパッチリリースです。`v1.0.0` を基盤として、コミュニティ GGUF 量子化向けベクトル化高速 GEMV カーネル（全 6 アーキテクチャで `0 B` スピル）、本番コーディングエージェントおよび HTTP サーバー堅牢化、Linux・Windows 4 パック（各 `<2 GiB`）事前ビルド配布パイプライン、Windows UTF-8 / WDDM TDR / ホスト RAM 安全機構、そしてマージ済みコミュニティ PR 4 件を収録しています。

---

## 1. リリースハイライト

### 1.1 サーバー・コーディングエージェント・WebUI の堅牢化

- **マルチプロトコル・エージェント API 強化**：MoE（`src/serve/{openai,anthropic,http_server,cli,chat_template,gpu_backend,webui_html}.*`）および Dense（`src/dense/server/{openai_server,protocol_adapters,webui_html}.*`）双方のサーバーで OpenAI `/v1/chat/completions`・`/v1/responses`、Anthropic `/v1/messages`、Ollama `/api/chat`・`/api/generate` 互換性を強化し、コンテキスト長超過時に構造化された `context_length_exceeded` エラーコードを返却します。
- **厳格な Qwen4 Jinja `reasoning_effort` 正規化（`src/serve/openai.cpp`）**：テンプレートが `'off'` を要求する場合に `"none" -> "off"` へ自動変換し、`'medium'` 分岐を持たない厳格テンプレートでは `"medium" -> "high"` へ正規化、さらに `reasoning_effort` と明示的な `enable_thinking` の競合を解消して Jinja `Conflicting thinking settings` 例外を防止します。
- **非ループバック Fail-Closed バインド・認証ガード（`src/serve/{cli,http_server}.cpp`、`src/dense/cli/axd_main.cpp`）**：`--host 0.0.0.0` などの非ループバック公開時は既定で `--api-key <key>` または `VX_API_KEY` を必須とし、隔離されたローカルコンテナ向けに明示的な `--allow-unauthenticated` オプションを用意しました。クライアント検出用の軽量 `GET`/`HEAD` `/api/version` プローブは引き続き利用可能です。
- **正常シャットダウン・UTF-8 安全切り詰め・スケジューラ安定性**：アクティブな HTTP Keep-Alive ソケットが存在しても `SIGINT`/`SIGTERM` で正常終了（`rc=0`）するよう修正し、トークン上限到達時の UTF-8 途中切断による `U+FFFD` 出力を排除（`0 \ufffd`）、WebUI と `src/dense/spec/batch_scheduler.{h,cpp}` も堅牢化しました（`tests/serve_protocol_fixture.cpp`：**`3,235` 件の検証**）。

### 1.2 CLI・`vx pull`・自動検出・4 パック事前ビルド配布 DX

- **一元バージョン定義と診断バナー（`src/core/version.h`）**：`VX_VERSION_STR = "1.0.1"`（`print_version_banner`）を `CMakeLists.txt`、`scripts/export_fork.py`、全 10 件の `fork/profiles/*.cmake` へ統一しました。
- **Linux & Windows 4 パック事前ビルドワークフロー（各 `<2 GiB`）**：`.github/workflows/release.yml`（全 10 フォークへ自動出力）を拡張し、Linux（`glibc <= 2.35`、静的 `libstdc++`）および Windows x64（`MSVC /WX`）双方で CUDA 12.9 アーキテクチャパック 4 種（`sm_70..75`、`sm_80..86`、`sm_89..90a`、`sm_120a`）とホスト専用アーカイブをビルド・検証します。各アーカイブ `<2 GiB` 上限チェックおよび統合 `SHA256SUMS.txt` 生成に加え、`scripts/package_windows_release.ps1` も更新しました。
- **インストーラ・`vx pull`・バンドル自動検出・CLI 統一**：`scripts/vx_pull.py`、`scripts/install.sh`、`scripts/install.ps1`、`Dockerfile` を刷新し、バンドル／ドラフター自動検出（`src/serve/bundle_discovery.cpp`、`src/dense/cli/bundle_hub.cpp`）および Dense/MoE CLI フラグの一貫性（`--kv-mode` の `--kv` エイリアス、`--stages`、`--exact-fp32`、`--allow-unauthenticated` — `src/cli/{vx_main,vx_dense_only_main}.cpp`、`src/dense/cli/axd_main.cpp`、`src/dense/plan/dense_planner.{h,cpp}`、`src/spec/tree.{h,cpp}`、`src/mistral5/mistral5_backend.cpp`）を整備しました。
- **4 言語 147 モデルカタログ & 単一 V100 オフロード高速化**：147 件の `karwin7664/*` Hugging Face チェックポイント 4 言語カタログと `scripts/sync_hf_catalog.py` 双方向同期（`a6e40e4`）、および単一オフロード V100 での `Mistral 5` 長文プリフィル・デコード高速化（`34196a9`）を収録しました。

### 1.3 コミュニティ GGUF カーネル・ローダー・Windows・マルチ GPU 安定性

- **コミュニティ GGUF ベクトル化高速 GEMV カーネル（全 6 アーキテクチャ `0 B` スピル）**：`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0` 向けベクトル化高速 GEMV カーネル（`src/dense/kern/gpu_ggml_dequant_sm86.cuh`、`src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`）を追加し、`sm_70/75/80/86/89/120a` 全 6 アーキテクチャで `0 B` スピルを達成、**`196/196` Fast-GEMV スイープ**および **`30/30` Suite 7a**（`src/dense/cli/axd_kcheck.cu`）を合格しました。
- **GGUF ローダー・Gemma 3 SWA・コミュニティドラフター／SafeTensors 読み込み**：Gemma 3 のスカラー `attention.sliding_window_pattern` 周期対応（`src/dense/model/dense_model.cpp`）、マルチシャード GGUF ファイル名解決と欠損シャード診断強化（`src/gguf/gguf.cpp`）、およびコミュニティ DFlash GGUF・生 Hugging Face SafeTensors ディレクトリ読み込み（`src/dense/spec/dflash_drafter.{h,cu}`、`src/dense/cli/axd_main.cpp`）を拡張しました。
- **マルチ GPU `TP` / `PP` および異種 BAR1 P2P 安全性**：TP 非適合構成を判定してパイプライン並列（`PP`）へ自動フォールバックする `can_use_gguf_tp()`（`src/dense/engine/tp2_engine.cu`）を追加し、`src/multi/multi_engine.cpp` 全体で `vx::multi::probe_live_pair_link()` による異種 BAR1 P2P 安全検証を徹底しました。
- **Windows UTF-8・WDDM TDR・ホスト RAM 事前チェック保護**：
  - UTF-8 安全ファイル I/O（`src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}` の `vx::platform::fopen_utf8`、Windows 上では `_wfopen_s` を使用）、VT100 Unicode コンソール対応、および Windows `VirtualUnlock` ワーキングセットキャッシュ解放を追加しました。
  - Windows 2 秒 TDR 制限内での安定動作のため、`src/dense/engine/hybrid_engine.cu` の大規模プリフィルチャンク（`M >= 512`）実行中に 8 層ごとに WDDM コマンドキューフラッシュ（`cudaStreamQuery`）を実行します。
  - `DeepSeek-V4.1`（`src/ds41/ds41_engram.cpp`）、`Hy4.1-flash`（`src/hy4/hy4_engram.cpp`）、および Dense プランナー（`src/dense/plan/dense_planner.cpp` の `enforce_host_ram_preflight`）で統合 `vx::platform::ram_probe()` ホスト RAM 事前チェックを有効化しました。

### 1.4 次期 `v1.1` 量子化ロードマップ

> [!NOTE]
> **次期 `v1.1` ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマットサポートは予定通り次期 **`v1.1`** マイナーリリースにて `CUDAXceed` および全 10 アーキテクチャフォークへ導入されます。`v1.0.1` では検証済みの `VTQ 1.0`、`TuringQ TQ4`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`MXFP8`、`NL3`/`NL4` および 30 種類以上のコミュニティ GGUF フォーマットを提供します。

---

## 2. 統合されたコミュニティ Pull Request

`CUDAXceed v1.0.1` および全 10 フォークへ統合されたコミュニティコントリビュータの皆様に感謝いたします：

- **`@bsc00111130-droid`**（**`CUDAXceed#13`**、マージ `8f21922` / コミット `a08f9c2`）：`src/kern/registry.{h,cpp}` にて FITQ/VTQ exact S1 リファレンスフォールバックが特化 `dense2`/`hc3` カーネルを覆い隠す問題を修正し、`tests/plan_fixture.cpp` に **`77` 件のカーネル選択不変条件**を追加しました。
- **`@ALLOC20`**（**`VoltaXceed-Dense#13`**、マージ `e440905b`、`VoltaXceed-Dense#12` を解決）：`sm_70` TP=2 DFlash-2 起動クラッシュを修正し（rank-0 にフル LM ヘッド + DFlash-2、rank-1 に `VisionEncoder` を配置して VRAM 均衡化）、`sm_70` Tensor-Core GQA `k_flash_spec_m8n8k4_d128_sm70`（`168` レジスタ、`0 B` スピル）、`k_flash_prefill_m8n8k4_d128_sm70` のページング KV 対応、128-bit P2P AllReduce（`k_tpn_cta_torq_fused_norm_rot128`、`sm_70`/`sm_86`/`sm_120a` 全域 `0 B` スピル）、およびハイブリッドホストプリフィルを追加しました。
- **`@SINANJJ-tech`**（**`CUDAXceed#12`**、マージ `d5f5515`）：GitHub Release アセット上限に適合させるため事前ビルド CUDA リリース tarball を 4 アーキテクチャパック（各 `<2 GiB`）へ分割し、`v1.0.1` では Linux・Windows 両環境へ拡張しました。
- **`@USSUERNAME`**（**`CUDAXceed#10`** マージ `b357f1b` / `65e5faf` & **`CUDAXceed#11`** マージ `29f0705` / `e2fc31a`）：初期ベクトル化 `Q4_K` 高速 GEMV 経路とコミュニティ DFlash GGUF 互換性、およびトークン上限境界での不完全 UTF-8 バイト切断による `U+FFFD` 出力の解消に貢献しました。

---

## 3. デュアルプラットフォーム実測検証マトリクス

以下の数値はすべて `v1.0.1` タグ付け前に実機ハードウェアで直接計測した一次検証結果です（推定値なし）：

| 検証項目 | プラットフォーム・ハードウェア・条件 | 検証結果 |
| :--- | :--- | :--- |
| **Linux 6 アーキテクチャ CUDA 12.9 ビルド & CTest** | GCC 13.3 + CUDA 12.9（`70;75;80;86;89;120a`、`-DVX_WERROR=ON`） | **247/247 ターゲット**、エラー `0`、警告 `0`、**30/30 CTest**（サービングプロトコル `3,235` 件、S1 選択不変条件 `77` 件） |
| **実機 V100 カーネル自己診断** | Tesla V100（`sm_70`）、Linux CUDA 12.9 | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV + ネイティブ FITQ 1.0 + Volta `m8n8k4`） |
| **実機デュアル V100 TP=2（`Qwen3-8B`）** | 2× Tesla V100-SXM2-16GB（`sm_70`）、`Qwen3-8B-Q8_0.gguf`、`T=0.0` ロスレス | PCIe `PIX`：**`78.31 tok/s`** · NVLink `NV2`：**`114.24 tok/s`**（ビット完全一致、厳密ロスレス） |
| **実機デュアル V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB（`sm_70`）、NVLink `NV2`、`gemma4-31b-win16g-dflash.gguf`、`T=0.0` ロスレス | **`64.47 tok/s`**（`E[τ]=2.14`、ロスレス；`VisionEncoder` rank-1 配置、`free_after=5916.8 MiB`） |
| **実機 V100 MoE & Dense HTTP/SSE ソーク** | Tesla V100（`sm_70`）、`VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` & Dense サーバー | `reasoning_effort="none"`・`"medium"` HTTP `200`、正常 `SIGINT` 終了（`rc=0`）、Dense HTTP/SSE ソーク **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 ビルド & CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`、RTX 3060 12 GB WDDM） | **236/236 ターゲット**、エラー `0`、MSVC 警告 `0`、**30/30 CTest** |
| **実機 Windows RTX 3060 機能検証** | Windows 11、RTX 3060 12 GB（`sm_86` WDDM） | `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV）、`vx gpu-kcheck --synthetic` **`0 failure(s)`**、韓国語 UTF-8 パス `fopen_utf8` **PASS**（`0 \ufffd`）、非ループバック fail-closed **PASS**、PowerShell AST **`0` エラー** |
| **リリース前 PR レビューゲート** | Codex PR レビューゲート v2.1（`gpt-6.3-astra`） | 凍結済み `v1.0.1` diff に対するタグ前最終マージゲートとして実施予定 |

---

## 4. 10 フォークエコシステム・パッチバージョン更新マップ（`v1.0.0 → v1.0.1`）

全 10 特化派生リポジトリは `scripts/export_fork.py --target all --sync-existing` により `CUDAXceed v1.0.1` から決定論的に同期され（`tests/test_export_fork.py` — `ALL 10 TARGETS PASS` で検証済み）、一斉にパッチバージョン **`v1.0.1`** へ更新されます：

| リポジトリ | スコープ | 対象 SM（`CX_ARCH_PACKS`） | バイナリ / エイリアス | バージョン更新 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ スイート） | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | 軽量 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ スイート） | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | 軽量 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ スイート） | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | 軽量 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ スイート） | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | 軽量 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ スイート） | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | 軽量 Dense/VLM | `sm_120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
