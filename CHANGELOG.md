# Changelog

All notable changes to **CUDAXceed** (the canonical all-architecture, all-model upstream hub of the Xceed ecosystem) are documented in this file.

This changelog also tracks its 12 specialized derivative fork profiles (`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed`, and all six `*-Dense` standalone profiles).

---

## [1.2.4] - 2027-01-01 — Comprehensive 5-Domain Bug Hardening (51 Verified Fixes: 6 P0, 26 P1, 19 P2)

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.2.4.md](docs/RELEASE_NOTES_v1.2.4.md)** ([한국어](docs/RELEASE_NOTES_v1.2.4.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.2.4.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.2.4.ja.md))

### English

- **6 P0 Critical Fixes (GPU OOB, Heap UAF, Data Race & Vision KV Isolation)**:
  - Fixed multi-GPU TP+EP `--mode exact` (`w.exp_tp`) prefill GPU OOB & FITQ IMMA workspace crash (`eff_ff` & `ep_slice_lo/hi` across `src/prefill/pf_engine.cuh`, `!lw.exp_tp` in `all_layers_fitq()`).
  - Fixed DeepSeek 4.1 Serial-PP sharded `lm_head` (`pp_sharded_head_`) GPU OOB in `forward_single_node` and `run_super_chunk_prefill` (`src/ds41/ds41_engine.cu`).
  - Fixed DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 20-CTA global `comb_out` data race and missing `rsqrt(mean(h^2)+eps)` normalization (`src/ds41/ds41_fitq2_engine.cu`).
  - Fixed Dense `JsonSchemaGrammar::allowed_bitset()` heap use-after-free during speculative GPU verification (`allowed_bitset_shared()` owning `shared_ptr` cache in `src/dense/spec/json_grammar.{h,cpp}`, `speculative.cpp`, `batch_scheduler.cpp`).
  - Fixed Dense GGUF TP=2/4 (`src/dense/engine/tp2_engine.cu`) multimodal Vision KV `mm_tag=0` cross-image overwrite (`slot_had_mm` guards in `commit_slot_kv_tokens`, `prepare_slot_prefix`, and `can_reuse_slot_kv_prefix`).
- **26 P1 High-Impact Fixes (`v1.2.3` PLE/KV-RAM, Serving Security, Multi-Backend & Dense)**:
  - Fixed multi-slot `vx serve` pinned `--ctx` + `KvTier::Ram` allocating 0 RAM pages (`plan_kv_ram_overflow()` in `src/gpu/kv_page_pool.h` & `src/gpu/engine_impl.cuh`), Windows IOCP `PleTier` short-lived prefill thread permanent `-995` fault (`src/tier/ssd_io.{h,cpp}`, `src/tier/ple_tier.{h,cpp}`), TP+EP rank-0 `mapped(auto)` + `--ple-lock` peer propagation (`src/multi/multi_engine.cpp`), `vx-spec` bare `--kv-ram`, `--kv q4` 1-bit QJL prefill QSA bypass, Ampere+ decode LoRA `lora_slot < 0` guards, `--opt-in gdn-fp16` `state_out`/`state_in` sync, and `VX_PF_MOE_ZEROSYNC=0` short-prompt FITQ crash.
  - Fixed `remote_image.cpp` chunked `size_t` overflow DoS, dynamic `POST /v1/lora` hot-swap rollback permanent HTTP 503 (`src/serve/cli.cpp`), pre-depth-check JSON parsing in `HttpServer::acquire_api_for_request` (`src/serve/http_server.cpp`), and DS4.1/HY4 CLI flag registration (`--vision`, `--engram`, `--dfly`, `--draft-depth`, `--gpus`, `--cpu-threads`, etc.).
  - Fixed Gemma 4 multi-wave GGUF MoE H2D sync & multi-GPU (`world > 1`) vision cross-device `cudaEventRecord` crash (`src/gemma4/gemma4_engine.cu`), Mistral 5 DSA `scores_stride` OOB / premature `mtp_kv_pos` mutation / `--kv-ram-gb` enforcement (`src/mistral5/vtq_mod/`), HY4 sharded `lm_head` `T > 0` verify / per-slot `slot_last_h_t_dev_` / DFly context clamp (`src/hy4/`), `vxds_format.cpp` unchecked `uint64_t` overflows, Dense `Tokenizer::encode()` `add_bos_override=false`, `PipelineEngineBackend::extract_embedding()` `max_batch`/`ensure_capacity()`, `fitq_dense_model.cpp` null-safe HF `config.json` parsing, and GGUF TP=2/4 Gemma 4 bidirectional vision attention (`d_vision_block_id`).
- **19 P2 Fixes, Suite #13 Regression Gate & 12-Fork Alignment**:
  - Fixed `MoeStage` `Scheduler::rb_` race, `vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB` parity, CLI-over-Env precedence (`VX_PLE_DIRECT`, `--ple-ram-gb auto`, `--kv-ram-gb auto`), `PleTier::ht_find()` sentinel order & shared `io_report()`, `vx run`/`vx plan`/`vx bench`/`vx chat --url`/`vx ctl swap` CLI gaps, `DenseBackend::lora_json()`, Qwen4 `const` tool fallback, Mistral 5 `pp_multi` null `d_emb`, HY4 `io_uring` `intra` short-read check, direct `fitq_manifest.json` path loading, `--dsampler 0` wiring, `TuringXceed-Dense` `arch-matrix`, Linux release `-static-libstdc++` on `lib*.so`, Dense `vision_image.cpp` decompression-bomb guard, and 48 fork README/doc syncing (`scripts/export_fork.py`, `scripts/install.ps1`). Added Suite #13 (`207/207` checks) and aligned all 12 fork profiles to `1.2.4`.

### 한국어

- **치명 결함 P0 6건 수정 (GPU OOB · 힙 UAF · 데이터 레이스 · 비전 KV 교차 오염)**:
  - 멀티-GPU TP+EP `--mode exact` (`w.exp_tp`) 프리필 GPU OOB 및 FITQ IMMA 크래시 수정 (`src/prefill/pf_engine.cuh` `eff_ff`·`ep_slice_lo/hi`·`!lw.exp_tp`).
  - DeepSeek 4.1 Serial-PP 분할 `lm_head`(`pp_sharded_head_`)의 `forward_single_node`·`run_super_chunk_prefill` GPU OOB 수정 (`src/ds41/ds41_engine.cu`).
  - DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 20-CTA 전역 `comb_out` 데이터 레이스 및 필수 `rsqrt(mean(h^2)+eps)` 정규화 누락 수정 (`src/ds41/ds41_fitq2_engine.cu`).
  - Dense `JsonSchemaGrammar::allowed_bitset()` 추측 검증 중 힙 UAF 수정 (`allowed_bitset_shared()` 소유 `shared_ptr` 캐시, `src/dense/spec/json_grammar.{h,cpp}`, `speculative.cpp`, `batch_scheduler.cpp`).
  - Dense GGUF TP=2/4(`src/dense/engine/tp2_engine.cu`) 멀티모달 비전 KV `mm_tag=0` 이미지 교차 오염 수정 (`commit_slot_kv_tokens`/`prepare_slot_prefix`/`can_reuse_slot_kv_prefix` `slot_had_mm` 가드).
- **고영향 P1 26건 수정 (`v1.2.3` PLE/KV-RAM · 서빙 보안 · 멀티 백엔드 · Dense)**:
  - 멀티슬롯 `vx serve` 고정 `--ctx` + `KvTier::Ram` RAM 0페이지 수정(`plan_kv_ram_overflow()`), Windows IOCP `PleTier` 단명 프리필 스레드 영구 `-995` 오류 차단, TP+EP rank 0 `mapped(auto)+--ple-lock` 피어 전파, `vx-spec` 단독 `--kv-ram`, `--kv q4` 1-bit QJL 프리필 QSA 우회, Ampere+ 디코드 LoRA `lora_slot < 0` 가드, `--opt-in gdn-fp16` `state_out`/`state_in` 동기화, `VX_PF_MOE_ZEROSYNC=0` 짧은 프롬프트 FITQ 크래시 수정.
  - `remote_image.cpp` chunked `size_t` 오버플로 DoS, 동적 `POST /v1/lora` 핫스왑 롤백 영구 503, `HttpServer::acquire_api_for_request` 선행 JSON 파싱 DoS, DS4.1/HY4 CLI 플래그(`--vision`, `--engram`, `--dfly`, `--draft-depth`, `--gpus`, `--cpu-threads` 등) 등록.
  - Gemma 4 멀티웨이브 GGUF MoE H2D 동기화 및 멀티-GPU(`world > 1`) 비전 교차 디바이스 이벤트 크래시, Mistral 5 DSA `scores_stride` OOB·선행 `mtp_kv_pos` 변조·`--kv-ram-gb` 적용, HY4 분할 `lm_head` `T>0` 검증·슬롯별 `slot_last_h_t_dev_`·DFly 컨텍스트 클램프, `vxds_format.cpp` 정수 오버플로, Dense `Tokenizer::encode()` `add_bos_override=false`·`PipelineEngineBackend::extract_embedding()` `max_batch`/`ensure_capacity()`·`fitq_dense_model.cpp` null 안전 HF `config.json` 파싱·GGUF TP=2/4 Gemma 4 양방향 비전 어텐션(`d_vision_block_id`) 수정.
- **P2 19건, 스위트 #13 회귀 게이트 및 12-포크 정렬**:
  - `MoeStage` `Scheduler::rb_` 레이스, `vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB` 정합, CLI > Env 우선순위(`VX_PLE_DIRECT`, `--ple-ram-gb auto`, `--kv-ram-gb auto`), `PleTier::ht_find()` 센티넬 순서·공유 `io_report()`, `vx run`/`vx plan`/`vx bench`/`vx chat --url`/`vx ctl swap` CLI 보강, `DenseBackend::lora_json()`, Qwen4 `const` 툴콜 폴백, Mistral 5 `pp_multi` null `d_emb`, HY4 `io_uring` `intra` short-read, 직접 `fitq_manifest.json` 경로, `--dsampler 0` 연동, `TuringXceed-Dense` `arch-matrix`, Linux 릴리즈 `lib*.so` `-static-libstdc++`, Dense `vision_image.cpp` 디컴프레션 폭탄 차단 및 48개 포크 README/문서 동기화(`scripts/export_fork.py`, `scripts/install.ps1`). 스위트 #13(`207/207`) 추가 및 12개 포크 `1.2.4` 정렬 완료.

### 简体中文

- **6 项 P0 严重缺陷修复（GPU 越界 · 堆 UAF · 数据竞争 · 视觉 KV 覆盖）**：
  - 修复多卡 TP+EP `--mode exact`（`w.exp_tp`）预填充 GPU 越界与 FITQ IMMA 工作区崩溃（`src/prefill/pf_engine.cuh` `eff_ff`、`ep_slice_lo/hi`、`!lw.exp_tp`）。
  - 修复 DeepSeek 4.1 Serial-PP 分片 `lm_head`（`pp_sharded_head_`）在 `forward_single_node` 与 `run_super_chunk_prefill` 中的 GPU 越界（`src/ds41/ds41_engine.cu`）。
  - 修复 DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 20-CTA 全局 `comb_out` 数据竞争及缺失 `rsqrt(mean(h^2)+eps)` 归一化（`src/ds41/ds41_fitq2_engine.cu`）。
  - 修复 Dense `JsonSchemaGrammar::allowed_bitset()` 投机 GPU 验证堆 UAF（`allowed_bitset_shared()` 所有权 `shared_ptr` 缓存，`src/dense/spec/json_grammar.{h,cpp}`、`speculative.cpp`、`batch_scheduler.cpp`）。
  - 修复 Dense GGUF TP=2/4（`src/dense/engine/tp2_engine.cu`）多模态视觉 KV `mm_tag=0` 跨图覆盖（`slot_had_mm` 守卫）。
- **26 项 P1 高影响修复（`v1.2.3` PLE/KV-RAM · 服务安全 · 多后端 · Dense）**：
  - 修复多槽 `vx serve` 固定 `--ctx` + `KvTier::Ram` 分配 0 内存页（`plan_kv_ram_overflow()`）、Windows IOCP `PleTier` 短命预填充线程永久 `-995` 故障、TP+EP rank 0 `mapped(auto)+--ple-lock` 对端传播、`vx-spec` 独立 `--kv-ram`、`--kv q4` 1-bit QJL 预填充绕过、Ampere+ 解码 LoRA `lora_slot < 0` 守卫、`--opt-in gdn-fp16` `state_out`/`state_in` 同步及 `VX_PF_MOE_ZEROSYNC=0` 短提示词 FITQ 崩溃。
  - 修复 `remote_image.cpp` chunked `size_t` 溢出 DoS、动态 `POST /v1/lora` 热切换回滚永久 503、`HttpServer::acquire_api_for_request` 未限深 JSON 解析及 DS4.1/HY4 CLI 参数注册（`--vision`、`--engram`、`--dfly`、`--draft-depth`、`--gpus`、`--cpu-threads` 等）。
  - 修复 Gemma 4 多波次 GGUF MoE H2D 同步与多卡视觉跨设备事件崩溃、Mistral 5 DSA `scores_stride` 越界 / 提前修改 `mtp_kv_pos` / `--kv-ram-gb` 上限、HY4 分片 `lm_head` `T>0` 验证 / 按槽位 `slot_last_h_t_dev_` / DFly 上下文截断、`vxds_format.cpp` 整数溢出、Dense `Tokenizer::encode()` `add_bos_override=false`、`PipelineEngineBackend::extract_embedding()` `max_batch`/`ensure_capacity()`、`fitq_dense_model.cpp` null 安全 HF `config.json` 解析及 GGUF TP=2/4 Gemma 4 双向视觉注意力（`d_vision_block_id`）。
- **19 项 P2 修复、套件 #13 回归门禁与 12 分支对齐**：
  - 修复 `MoeStage` `Scheduler::rb_` 竞争、`vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB` 对齐、CLI 优先于环境变量（`VX_PLE_DIRECT`、`--ple-ram-gb auto`、`--kv-ram-gb auto`）、`PleTier::ht_find()` 哨兵顺序与共享 `io_report()`、`vx run`/`vx plan`/`vx bench`/`vx chat --url`/`vx ctl swap` CLI 缺口、`DenseBackend::lora_json()`、Qwen4 `const` 工具回退、Mistral 5 `pp_multi` 空 `d_emb`、HY4 `io_uring` `intra` 短读、直接 `fitq_manifest.json` 路径、`--dsampler 0` 接入、`TuringXceed-Dense` `arch-matrix`、Linux 发布 `lib*.so` `-static-libstdc++`、Dense `vision_image.cpp` 解压炸弹防护及 48 份分支 README/文档同步（`scripts/export_fork.py`、`scripts/install.ps1`）。新增套件 #13（`207/207`）并同步全部 12 分支至 `1.2.4`。

### 日本語

- **致命不具合 P0 6 件修正（GPU OOB・ヒープ UAF・データ競合・Vision KV 上書き）**：
  - マルチ GPU TP+EP `--mode exact`（`w.exp_tp`）プリフィル GPU OOB および FITQ IMMA クラッシュを修正（`src/prefill/pf_engine.cuh` `eff_ff`・`ep_slice_lo/hi`・`!lw.exp_tp`）。
  - DeepSeek 4.1 Serial-PP 分割 `lm_head`（`pp_sharded_head_`）の `forward_single_node`・`run_super_chunk_prefill` GPU OOB を修正（`src/ds41/ds41_engine.cu`）。
  - DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` の 20-CTA グローバル `comb_out` 競合および `rsqrt(mean(h^2)+eps)` 正規化欠落を修正（`src/ds41/ds41_fitq2_engine.cu`）。
  - Dense `JsonSchemaGrammar::allowed_bitset()` 投機 GPU 検証中のヒープ UAF を修正（`allowed_bitset_shared()` 所有 `shared_ptr` キャッシュ、`src/dense/spec/json_grammar.{h,cpp}`、`speculative.cpp`、`batch_scheduler.cpp`）。
  - Dense GGUF TP=2/4（`src/dense/engine/tp2_engine.cu`）マルチモーダル Vision KV `mm_tag=0` 画像交差汚染を修正（`slot_had_mm` ガード）。
- **高影響 P1 26 件修正（`v1.2.3` PLE/KV-RAM・サービングセキュリティ・マルチバックエンド・Dense）**：
  - マルチスロット `vx serve` 固定 `--ctx` + `KvTier::Ram` の RAM 0 ページ割当て（`plan_kv_ram_overflow()`）、Windows IOCP `PleTier` 短命プリフィルスレッド恒久 `-995` 障害、TP+EP rank 0 `mapped(auto)+--ple-lock` ピア伝播、`vx-spec` 単独 `--kv-ram`、`--kv q4` 1-bit QJL プリフィルバイパス、Ampere+ デコード LoRA `lora_slot < 0` ガード、`--opt-in gdn-fp16` `state_out`/`state_in` 同期、`VX_PF_MOE_ZEROSYNC=0` 短プロンプト FITQ クラッシュを修正。
  - `remote_image.cpp` chunked `size_t` オーバーフロー DoS、動的 `POST /v1/lora` ホットスワップロールバック恒久 503、`HttpServer::acquire_api_for_request` 深さ未検証 JSON パース、DS4.1/HY4 CLI オプション登録（`--vision`、`--engram`、`--dfly`、`--draft-depth`、`--gpus`、`--cpu-threads` など）を修正。
  - Gemma 4 マルチウェーブ GGUF MoE H2D 同期とマルチ GPU ビジョン異デバイスイベントクラッシュ、Mistral 5 DSA `scores_stride` OOB・先行 `mtp_kv_pos` 更新・`--kv-ram-gb` 適用、HY4 分割 `lm_head` `T>0` 検証・スロット別 `slot_last_h_t_dev_`・DFly コンテキストクランプ、`vxds_format.cpp` 整数オーバーフロー、Dense `Tokenizer::encode()` `add_bos_override=false`・`PipelineEngineBackend::extract_embedding()` `max_batch`/`ensure_capacity()`・`fitq_dense_model.cpp` null 安全 HF `config.json` パース・GGUF TP=2/4 Gemma 4 双方向ビジョン注意（`d_vision_block_id`）を修正。
- **P2 19 件・スイート #13 回帰ゲートおよび 12 フォーク整合**：
  - `MoeStage` `Scheduler::rb_` 競合、`vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB` 整合、CLI > Env 優先順位（`VX_PLE_DIRECT`・`--ple-ram-gb auto`・`--kv-ram-gb auto`）、`PleTier::ht_find()` 番兵順序と共有 `io_report()`、`vx run`/`vx plan`/`vx bench`/`vx chat --url`/`vx ctl swap` CLI 欠落、`DenseBackend::lora_json()`、Qwen4 `const` ツールフォールバック、Mistral 5 `pp_multi` null `d_emb`、HY4 `io_uring` `intra` 短読込、直接 `fitq_manifest.json` パス、`--dsampler 0` 接続、`TuringXceed-Dense` `arch-matrix`、Linux リリース `lib*.so` `-static-libstdc++`、Dense `vision_image.cpp` 展開爆弾対策および 48 フォーク README/ドキュメント同期（`scripts/export_fork.py`、`scripts/install.ps1`）を修正。スイート #13（`207/207`）追加および全 12 フォーク `1.2.4` 統一完了。

---

## [1.2.3] - 2027-01-01 — Low-RAM Partial PLE Head Pinning, Shared TP+EP `PleTier`, TP+EP `KvTier::Ram` Decoupling (`VoltaXceed#73`), & Community PRs (`#40`, `#41`)

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.2.3.md](docs/RELEASE_NOTES_v1.2.3.md)** ([한국어](docs/RELEASE_NOTES_v1.2.3.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.2.3.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.2.3.ja.md))

### English

- **Partial Flat RAM PLE Head Pinning, Compact Flat-Hashed CLOCK Cache & Shared TP+EP `PleTier` (`VoltaXceed #73`)**:
  - Added `--ple-ram-gb <GB|auto>` (`VX_PLE_RAM_GB`) and `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>` (`VX_PLE_PIN_HEADS`) across `vx serve`, `vx run`, and `vx-spec` (`src/tier/ple_budget.h`, `src/tier/ple_tier.{h,cpp}`, `src/gpu/engine.{h,api.cuh,impl.cuh}`, `src/cli/vx_{main,gpu_cmd}.cpp`, `src/serve/{cli,gpu_backend}.cpp`, `src/spec/vx_spec_gpu.cpp`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`), partitioning partial host RAM into zero-overhead flat `O_DIRECT` pinned head arenas (trigram-first by default) plus a contiguous open-addressed linear-probing CLOCK row cache (`ht_key_` + `ht_val_`, Knuth Algorithm R backward-shift erase), lock-free pinned fast paths, and `--ple-qd` default `16 -> 32`.
  - Shared rank-0's `std::shared_ptr<tier::PleTier>` across all TP+EP peer ranks (`PLE mode=shared(rank0)`) with raw-pointer deduplication in `SpecEngine::ple_prefetch_all()`, eliminating `K×` duplicate host RAM and `K×` redundant SSD reads.
  - Live `1× Tesla V100-SXM2-16GB` (`sm_70`, GPU 0) A/B on `VX-P6-Uncensored-VTQ-3.4bpw` (`28.80 GB` PLE on `/dev/sdc4` SSD `O_DIRECT`, `sparkDash` `structured` + `code` + `prose`, `909` windows / `14,608` rows): at `14.00 GB` PLE RAM (`RSS 65.04 GB`), trigram-first `auto` (`6/16` pinned `10.80 GB` + `2,155 MB` CLOCK, `qd=32`) achieved **`62.0%`** total hit rate (`37.5%` pinned `0 SSD` + `24.5%` CLOCK), **`6,352`** SSD reads (**`-44.5%`**), and **`268.1 µs/window`** PLE gather (**`-63.0%` / `2.71×`** vs. `2 GB qd=16` baseline `725.4 µs`, **`1.78×`** vs. `14 GB` pure CLOCK `477.3 µs`) while saving `14.79 GB` RSS vs. `--ple-map` (`79.83 GB`), with **100% bit-exact** `--mode reproducible` parity across all 4 modes and live `vx serve` `HTTP 200` verification.
- **TP+EP + `KvTier::Ram` Expert VRAM Decoupling (`VoltaXceed #73`)**:
  - Added `--kv-ram-gb <GB|auto|0>` (`VX_KV_RAM_GB`) and decoupled `KvTier::Ram` from per-rank `expert_vram` in `plan_tp_ep_range()` (including asymmetric `--gpu-share` joint KV-VRAM reservation) so `--parallel tp_ep` assigns lockstep `(kv_vram_pages, kv_ram_pages)` across ranks without draining per-rank expert VRAM on `--slots >= 3` at `28K–32K` context, with fail-closed startup guards for single-GPU pinned `--ctx` `KvTier::Ram` shortfall, explicit `--ple-pin-heads` host RAM bounds, `stage-plan` `[0, 1e6]` GB bounds, non-double-counted direct-load `kv_ram_peer_reserve_bytes`, and `ledger.cpp::evaluate()` `c.kv_ram > 0` support. Verified via `vx-realworld-hardening-fixture` Suite #12 (`197/197` checks covering all 3 Codex `gpt-6.3-astra` review rounds and the `4× V100-16GB` + `31 GiB` RAM `VX-P6` matrix; live 4-GPU run deferred while server GPUs 1–5 hosted concurrent jobs).
- **Spurious QSA Warning Cleanup, Community PRs & CI Flake Fix**:
  - Silenced false-positive `note: layer N: metadata says GDN, tensors say QSA` when `compress_ratios` is empty or all-zero (`src/model/qwen4exp.cpp`, verified `0` notes on `VX-P6-Uncensored-VTQ-3.4bpw` and `VX-P6-Uncensored-NL4`).
  - Integrated community PRs **`#40`** (`hy4` `--chunk` benchmark fix, `@USSUERNAME`) and **`#41`** (Volta QP HC3 prefix cache isolation by VTQ Direct mode, `@USSUERNAME`).
  - Fixed intermittent Windows CI `vx-close-fixture` `check 1002` flake by setting `ac_no_share.temperature = 0.0f` on `TypedFaultBackend` (`tests/close_fixture.cpp`), and synchronized version `1.2.3` across all 12 fork profiles.

### 한국어

- **부분 플랫 RAM PLE 헤드 고정, 콤팩트 플랫 해시 CLOCK 캐시 및 TP+EP `PleTier` 단일 공유 (`VoltaXceed #73`)**:
  - `vx serve`·`vx run`·`vx-spec` 전 진입점에 `--ple-ram-gb <GB|auto>`(`VX_PLE_RAM_GB`)와 `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>`(`VX_PLE_PIN_HEADS`)를 추가하고(`src/tier/ple_budget.h`, `src/tier/ple_tier.{h,cpp}`, `src/gpu/engine.{h,api.cuh,impl.cuh}`, `src/cli/vx_{main,gpu_cmd}.cpp`, `src/serve/{cli,gpu_backend}.cpp`, `src/spec/vx_spec_gpu.cpp`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`), 부분 호스트 RAM을 무오버헤드 플랫 `O_DIRECT` 고정 헤드(기본 trigram 우선)와 연속 오픈 어드레싱 선형 탐사 CLOCK 캐시(`ht_key_` + `ht_val_`, Knuth Algorithm R 역이동 삭제), 락프리 고정 패스트 패스 및 `--ple-qd` 기본값 `16 -> 32`로 개편했습니다.
  - rank 0의 `std::shared_ptr<tier::PleTier>`를 TP+EP 전 랭크가 공유(`PLE mode=shared(rank0)`)하고 `SpecEngine::ple_prefetch_all()` 중복 호출을 제거해 `K×` 호스트 RAM·SSD IOPS 중복을 차단했습니다.
  - 실물 `1× Tesla V100-SXM2-16GB`(`sm_70`, GPU 0) `VX-P6-Uncensored-VTQ-3.4bpw`(`28.80 GB` PLE, `/dev/sdc4` SSD `O_DIRECT`, `sparkDash` `structured`+`code`+`prose`, `909` 윈도우 / `14,608` 행) A/B 실측: `14.00 GB` PLE RAM(`RSS 65.04 GB`)에서 Trigram 우선 `auto`(`6/16` 고정 `10.80 GB` + `2,155 MB` CLOCK, `qd=32`)가 총 히트율 **`62.0%`**(고정 `37.5%` `0 SSD` + CLOCK `24.5%`), SSD 직접 읽기 **`6,352`회(`-44.5%`)**, 윈도우당 gather **`268.1 µs`**(`2 GB qd=16` 기준선 `725.4 µs` 대비 **`-63.0%` / `2.71×`**, `14 GB` 순수 CLOCK `477.3 µs` 대비 **`1.78×`**)를 달성하고 `--ple-map`(`79.83 GB`) 대비 `14.79 GB` RSS를 절감했으며, 4종 `--mode reproducible` **100% bit-exact** 및 실기 `vx serve` `HTTP 200` 검증을 통과했습니다.
- **TP+EP + `KvTier::Ram` 전문가 VRAM 분리 (`VoltaXceed #73`)**:
  - `--kv-ram-gb <GB|auto|0>`(`VX_KV_RAM_GB`)를 추가하고 `plan_tp_ep_range()`에서 `KvTier::Ram`을 랭크당 `expert_vram`에서 분리(비대칭 `--gpu-share` 선행 KV VRAM 예약 포함)해 `--parallel tp_ep` `--slots >= 3`·`28K–32K`에서도 전문가 VRAM을 유지한 채 전 랭크 락스텝 `(kv_vram_pages, kv_ram_pages)`를 배정하며, 단일 GPU 고정 `--ctx` `KvTier::Ram` 부족 fail-closed·명시적 `--ple-pin-heads` 가용 RAM 검증·`stage-plan` `[0, 1e6]` GB 범위 검증·직접 로드 전용 `kv_ram_peer_reserve_bytes` 및 `ledger.cpp::evaluate()` `c.kv_ram > 0` 지원을 적용했습니다(`vx-realworld-hardening-fixture` 스위트 #12 `197/197` 검증 — Codex `gpt-6.3-astra` 3라운드 전수 반영 및 `4× V100-16GB` + `31 GiB` RAM 매트릭스 포함; 서버 GPUs 1–5 타 병행 작업 점유로 4-GPU 실기 서빙은 미실행).
- **허위 QSA 경고 제거, 커뮤니티 PR 통합 및 CI 플레이크 수정**:
  - `compress_ratios`가 비어 있거나 전부 0일 때의 허위 `note: layer N: metadata says GDN, tensors say QSA`를 제거(`src/model/qwen4exp.cpp`, `VX-P6-Uncensored-VTQ-3.4bpw`·`VX-P6-Uncensored-NL4` `0`건 확인)하고, 커뮤니티 PR **`#40`**(`hy4` `--chunk`, `@USSUERNAME`)·**`#41`**(Volta QP HC3 VTQ Direct 모드별 캐시 분리, `@USSUERNAME`)를 통합했으며, `tests/close_fixture.cpp` `TypedFaultBackend`에 `ac_no_share.temperature = 0.0f`를 적용해 Windows CI 간헐적 `check 1002` 실패를 수정하고 12개 포크 프로필을 `1.2.3`으로 동기화했습니다.

### 简体中文

- **部分扁平内存 PLE 头固定、紧凑扁平哈希 CLOCK 缓存与 TP+EP `PleTier` 共享（`VoltaXceed #73`）**：
  - 在 `vx serve`、`vx run` 与 `vx-spec` 全入口新增 `--ple-ram-gb <GB|auto>`（`VX_PLE_RAM_GB`）与 `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>`（`VX_PLE_PIN_HEADS`）（`src/tier/ple_budget.h`、`src/tier/ple_tier.{h,cpp}`、`src/gpu/engine.{h,api.cuh,impl.cuh}`、`src/cli/vx_{main,gpu_cmd}.cpp`、`src/serve/{cli,gpu_backend}.cpp`、`src/spec/vx_spec_gpu.cpp`、`src/core/env_registry.h`、`docs/CLI_AND_ENV.md`），将部分主机内存划分为零额外开销扁平 `O_DIRECT` 固定头区（默认 trigram 优先）与连续开放寻址线性探测 CLOCK 缓存（`ht_key_` + `ht_val_`，Knuth Algorithm R 后移删除），提供无锁固定快速路径并将默认 `--ple-qd` 从 `16` 提升至 `32`。
  - 在 TP+EP 全 rank 间共享 rank 0 的 `std::shared_ptr<tier::PleTier>`（`PLE mode=shared(rank0)`）并在 `SpecEngine::ple_prefetch_all()` 按指针去重，消除 `K×` 重复主机内存与 SSD 读取。
  - 真机 `1× Tesla V100-SXM2-16GB`（`sm_70`，GPU 0）`VX-P6-Uncensored-VTQ-3.4bpw`（`/dev/sdc4` SSD `O_DIRECT` `28.80 GB` PLE，`sparkDash` `structured`+`code`+`prose`，`909` 窗口 / `14,608` 行）A/B 实测：在 `14.00 GB` PLE 内存（`RSS 65.04 GB`）下，Trigram 优先 `auto`（`6/16` 固定 `10.80 GB` + `2,155 MB` CLOCK，`qd=32`）取得 **`62.0%`** 总命中率（固定 `37.5%` `0 SSD` + CLOCK `24.5%`）、**`6,352`** 次 SSD 读取（**`-44.5%`**）与 **`268.1 µs/窗口`** gather 延迟（较 `2 GB qd=16` 基线 `725.4 µs` **`-63.0%` / `2.71×`**，较 `14 GB` 纯 CLOCK `477.3 µs` **`1.78×`**），较 `--ple-map`（`79.83 GB`）节省 `14.79 GB` RSS，通过 4 组 `--mode reproducible` **100% 逐比特一致**与真机 `vx serve` `HTTP 200` 验证。
- **TP+EP + `KvTier::Ram` 专家显存解耦（`VoltaXceed #73`）**：
  - 新增 `--kv-ram-gb <GB|auto|0>`（`VX_KV_RAM_GB`），在 `plan_tp_ep_range()` 将 `KvTier::Ram` 与每卡 `expert_vram` 解耦（含非对称 `--gpu-share` 公共 KV 显存预留），在 `--parallel tp_ep` `--slots >= 3`、`28K–32K` 下保留专家显存并分配一致锁步 `(kv_vram_pages, kv_ram_pages)`，并加入单卡固定 `--ctx` `KvTier::Ram` 不足 fail-closed、显式 `--ple-pin-heads` 主机内存校验、`stage-plan` `[0, 1e6]` GB 校验、直接加载专用 `kv_ram_peer_reserve_bytes` 以及 `ledger.cpp::evaluate()` `c.kv_ram > 0` 支持（已由 `vx-realworld-hardening-fixture` 套件 #12 `197/197` 项检查验证，覆盖 Codex `gpt-6.3-astra` 3 轮审查修复及 `4× V100-16GB` + `31 GiB` RAM 矩阵；因服务器 GPUs 1–5 存在并发任务未执行 4 卡真机实跑）。
- **误报 QSA 清理、社区 PR 合入与 CI 抖动修复**：
  - `compress_ratios` 为空或全零时静默误报 `note: layer N: metadata says GDN, tensors say QSA`（`src/model/qwen4exp.cpp`，`VX-P6-Uncensored-VTQ-3.4bpw` 与 `VX-P6-Uncensored-NL4` 均验证 `0` 条），合入社区 PR **`#40`**（`hy4` `--chunk`，`@USSUERNAME`）与 **`#41`**（Volta QP HC3 按 VTQ Direct 模式隔离前缀缓存，`@USSUERNAME`），在 `tests/close_fixture.cpp` `TypedFaultBackend` 设置 `ac_no_share.temperature = 0.0f` 根除 Windows CI `check 1002` 偶发失败，并将 12 分支同步至 `1.2.3`。

### 日本語

- **部分フラット RAM PLE ヘッド固定、コンパクトフラットハッシュ CLOCK キャッシュおよび TP+EP 単一 `PleTier` 共有（`VoltaXceed #73`）**：
  - `vx serve`・`vx run`・`vx-spec` の全エントリポイントに `--ple-ram-gb <GB|auto>`（`VX_PLE_RAM_GB`）と `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>`（`VX_PLE_PIN_HEADS`）を追加（`src/tier/ple_budget.h`、`src/tier/ple_tier.{h,cpp}`、`src/gpu/engine.{h,api.cuh,impl.cuh}`、`src/cli/vx_{main,gpu_cmd}.cpp`、`src/serve/{cli,gpu_backend}.cpp`、`src/spec/vx_spec_gpu.cpp`、`src/core/env_registry.h`、`docs/CLI_AND_ENV.md`）し、部分ホスト RAM をゼロオーバーヘッドのフラット `O_DIRECT` 固定ヘッド（既定 trigram 優先）と連続オープンアドレス線形探査 CLOCK キャッシュ（`ht_key_` + `ht_val_`、Knuth Algorithm R 後方シフト削除）、ロックフリー固定高速経路、`--ple-qd` 既定値 `16 -> 32` へ刷新しました。
  - rank 0 の `std::shared_ptr<tier::PleTier>` を TP+EP 全ランクで共有（`PLE mode=shared(rank0)`）し、`SpecEngine::ple_prefetch_all()` のポインタ重複排除により `K×` のホスト RAM・SSD IOPS 重複を解消しました。
  - 実機 `1× Tesla V100-SXM2-16GB`（`sm_70`、GPU 0）`VX-P6-Uncensored-VTQ-3.4bpw`（`/dev/sdc4` SSD `O_DIRECT` `28.80 GB` PLE、`sparkDash` `structured`+`code`+`prose`、`909` ウィンドウ / `14,608` 行）A/B 実測：`14.00 GB` PLE RAM（`RSS 65.04 GB`）で Trigram 優先 `auto`（`6/16` 固定 `10.80 GB` + `2,155 MB` CLOCK、`qd=32`）が総ヒット率 **`62.0%`**（固定 `37.5%` `0 SSD` + CLOCK `24.5%`）、SSD 直接読込 **`6,352` 回（`-44.5%`）**、ウィンドウあたり gather **`268.1 µs`**（`2 GB qd=16` 基準 `725.4 µs` 比 **`-63.0%` / `2.71×`**、`14 GB` 純 CLOCK `477.3 µs` 比 **`1.78×`**）を達成し `--ple-map`（`79.83 GB`）比 `14.79 GB` RSS 削減、4 条件 `--mode reproducible` **100% ビット完全一致**および実機 `vx serve` `HTTP 200` 検証を通過しました。
- **TP+EP + `KvTier::Ram` エキスパート VRAM 分離（`VoltaXceed #73`）**：
  - `--kv-ram-gb <GB|auto|0>`（`VX_KV_RAM_GB`）を追加し、`plan_tp_ep_range()` で `KvTier::Ram` をランク別 `expert_vram` から分離（非対称 `--gpu-share` 共通 KV VRAM 先行確保を含む）して `--parallel tp_ep` `--slots >= 3`・`28K–32K` でもエキスパート VRAM を維持したまま全ランクへロックステップ `(kv_vram_pages, kv_ram_pages)` を割当て、単一 GPU 固定 `--ctx` での `KvTier::Ram` 不足 fail-closed・明示 `--ple-pin-heads` ホスト RAM 上限検査・`stage-plan` `[0, 1e6]` GB 境界検査・直接ロード専用 `kv_ram_peer_reserve_bytes` および `ledger.cpp::evaluate()` の `c.kv_ram > 0` 対応を実装しました（`vx-realworld-hardening-fixture` スイート #12 `197/197` 項目で Codex `gpt-6.3-astra` 3 ラウンド修正および `4× V100-16GB` + `31 GiB` RAM マトリクスを検証済み；サーバー GPUs 1–5 の並行ワークロード占有により 4 GPU 実機サービングは未実施）。
- **誤報 QSA 通知除去、コミュニティ PR 統合および CI フレイク修正**：
  - `compress_ratios` が空または全ゼロ時の誤報 `note: layer N: metadata says GDN, tensors say QSA` を抑止（`src/model/qwen4exp.cpp`、`VX-P6-Uncensored-VTQ-3.4bpw`・`VX-P6-Uncensored-NL4` で `0` 件確認）し、コミュニティ PR **`#40`**（`hy4` `--chunk`、`@USSUERNAME`）・**`#41`**（Volta QP HC3 の VTQ Direct モード別キャッシュ分離、`@USSUERNAME`）を統合、`tests/close_fixture.cpp` `TypedFaultBackend` に `ac_no_share.temperature = 0.0f` を設定して Windows CI の間欠的 `check 1002` 失敗を解消し、全 12 フォークプロファイルを `1.2.3` へ同期しました。

---

## [1.2.2] - 2027-01-01 — Native Gemma 4 MoE FITQ 1.0 Serving (`VoltaXceed#83`) & Mistral 5 `vtq_mod` Paged/Hybrid VRAM+RAM KV (`VoltaXceed#84`)

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.2.2.md](docs/RELEASE_NOTES_v1.2.2.md)** ([한국어](docs/RELEASE_NOTES_v1.2.2.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.2.2.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.2.2.ja.md))

### English

- **Native Gemma 4 MoE FITQ 1.0 (`.fitq`) Serving (`VoltaXceed #83`)**:
  - Fixed MoE vs. Dense FITQ dispatch in `is_dense_model_path()` and `bind_dense_fitq()` (inspecting nested `meta.model.config.text_config`, `moe=true`, `num_experts > 1`, and expert tensor roles/names) and unwrapped nested `config.text_config` cleanly inside `ModelFiles::open()`.
  - Implemented `bind_gemma4_fitq()` with untied `lm_head.weight` detection, ignored vision-tower byte accounting (`0` spurious `vx inspect` warnings), and required-tensor validation (permitting `v_proj` omission strictly when `!is_swa && hp.attention_k_eq_v`).
  - Added GPU `launch_g4_embed_lookup_fitq1_int8row()` (`Exact`/`Int8Row`/unrotated `Plain8` embeddings, fail-closed on unsupported storage kinds), full single-GPU & multi-GPU TP+EP FITQ 1.0 routed-expert execution (fused `gate_up` & split `gate`+`up` + `down`, Tier 1/2/3 residency, load-time `rot_out <= 128`/`rot_in <= 4096` validation), and `run_linear_tp_ksharded()` with stream-ordered `cudaMemcpyAsync` + event sync for global per-row `amax` MAX-AllReduce on TP K-sharded A8 linears (`o_proj`, `mlp.down_proj`).
  - Live `1×` & `2×` V100-SXM2-16GB (`sm_70`, PCIe Gen3 x16 `PIX`) verification on `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq`: `vx inspect` `12,625` tensors (`0` unknown, `0` missing, `0` warnings); 1× V100 `vx serve --slots 1 --ctx 32768` `default` `42.78 tok/s` (`92.3%` residency, `520.5 ms` TTFT), `exact` `14.76 tok/s`, `100% LRU` `6.79 tok/s`, `vx run` `56.81 tok/s`, `vx-prefill` 4K `417.8 tok/s`; 2× V100 `PIX` (`--stages 0,1`) `default` (`63.3%` residency) & `exact` (`63.2%`) **100% bit-identical** to 1× V100 `default`.
- **Mistral 5 `vtq_mod` 64-Token Paged/Hybrid VRAM+RAM KV Cache (`VoltaXceed #84`)**:
  - Implemented 64-token paged KV pooling across hot VRAM pages and `cudaHostAlloc(Portable|Mapped)` zero-copy host RAM overflow pages for trunk MQA and Native MTP, with full `--kv-ram[=auto|0|1]` / `VX_KV_RAM`, `VX_KV_POOL_PAGES`, `VX_KV_RAM_PAGES`, and `VX_KV_BUDGET_MB` parity plus `64.0 MiB` row-sliced `d_idx_scores` cap.
  - Added `kv_pool_mu` serialization for `ensure_kv_pages()`/`release_kv_pages()`, RAII-safe `h_bt`/`d_bt` registration before `kv_pool.init()`, immediate speculative-rollback release of rejected tail KV pages past `ceil(sm.pos / 64)`, remote PP snapshot/radix gating (`EngineInfo::has_remote_pp`), strict `end_pos <= cfg.max_context` rejection, and fail-closed init when allocated VRAM+RAM pages cannot fit an explicit `--ctx` or remote PP assignment.
  - Live `1×` & `2×` V100-SXM2-16GB (`sm_70`, PCIe `PIX`) verification on `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + MTP (`256K`/`512K`, `--kv i8 --chunk 4096`): on 1× V100 `auto` Hybrid raised expert VRAM residency from `15.9%` (`6.27 GB`) to **`20.4%` (`8.04 GB`, `+1.77 GB`)** with 3,949-tok TTFT **`2.228 s`** (`2.86×` faster than `VX_KV_POOL_PAGES=0` pure RAM `6.376 s`) and `72.05 tok/s` decode; on 2× V100 `PIX` (`--stages 0,1 --parallel tp_ep`, `--vram-margin-gb 2.5` on shared GPUs) `auto` Hybrid recovered **`+3.19 GB`** expert VRAM (`0.0% → 8.1%`) with 4,395-tok TTFT **`4.250 s`** (`3.21×` faster than pure RAM `13.660 s`) and `30.26`/`34.87 tok/s` decode (`512K` `7.1%` residency), and `--mode exact` (`p32=2,048` spill + `4,096` radix reuse) matched monolithic VRAM identically on both 1× and 2× V100.
- **Permanent Regression Gates & 3-Round Codex Review**:
  - Added Suites #10 & #11 to `tests/realworld_hardening_fixture.cpp` (**`163/163` PASS**), synthetic `PagedHybridKV` F16/Int8 checks in `vx gpu-kcheck --synthetic` (`max_rel=0.000e+00`, `0 failure(s)`), Linux Host `41/41` CTest + `39/39` E2E Lane A + Multi-Arch CUDA `70;75;90a` `0` warnings / `0 B` spills + `12/12` fork profiles synced to `1.2.2`, and resolved all Codex (`gpt-6.3-astra`, read-only) R1–R3 findings (`P0=0 · P1=0` at `c40ff49`).

### 한국어

- **네이티브 Gemma 4 MoE FITQ 1.0 (`.fitq`) 서빙 (`VoltaXceed #83`)**:
  - `is_dense_model_path()`와 `bind_dense_fitq()`의 MoE/Dense 판별을 보강(중첩 `meta.model.config.text_config`, `moe=true`, `num_experts > 1`, 전문가 텐서 역할/이름 검사)하고 `ModelFiles::open()`에서 중첩 `config.text_config`를 표준 `general.architecture=gemma4`로 언래핑하도록 수정했습니다.
  - 비공유 `lm_head.weight` 감지, 비전 타워 바이트 정산(`vx inspect` 오경고 `0`건), 필수 텐서 누락 검증(`!is_swa && hp.attention_k_eq_v`에서만 `v_proj` 생략 허용)을 포함한 `bind_gemma4_fitq()`를 구현했습니다.
  - `Int8Row` 임베딩 GPU 커널 `launch_g4_embed_lookup_fitq1_int8row()`(`Exact`/`Int8Row`/비회전 `Plain8` 지원, 미지원 형식 fail-closed), 단일·멀티-GPU TP+EP FITQ 1.0 라우팅 전문가 실행(fused `gate_up`·split `gate`+`up` + `down`, Tier 1/2/3 상주, `rot_out <= 128`/`rot_in <= 4096` 로드 검증), 그리고 스트림 순서 `cudaMemcpyAsync` + 이벤트 동기화로 TP K-분할 A8 리니어(`o_proj`, `mlp.down_proj`)의 행별 글로벌 `amax`를 MAX-AllReduce하는 `run_linear_tp_ksharded()`를 추가했습니다.
  - 실물 `1×` 및 `2×` V100-SXM2-16GB (`sm_70`, PCIe Gen3 x16 `PIX`) `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq` 실측: `vx inspect` `12,625` 텐서(경고 `0`); 1× V100 `vx serve --slots 1 --ctx 32768` `default` `42.78 tok/s`(상주 `92.3%`, TTFT `520.5 ms`), `exact` `14.76 tok/s`, `100% LRU` `6.79 tok/s`, `vx run` `56.81 tok/s`, `vx-prefill` 4K `417.8 tok/s`; 2× V100 `PIX` (`--stages 0,1`) `default`(`63.3%` 상주)·`exact`(`63.2%`) 출력이 1× V100 `default`와 **100% 비트 동일**.
- **Mistral 5 `vtq_mod` 64-토큰 Paged/Hybrid VRAM+RAM KV 캐시 (`VoltaXceed #84`)**:
  - 본체 MQA와 Native MTP 전반에 핫 VRAM 페이지 + `cudaHostAlloc(Portable|Mapped)` 제로카피 호스트 RAM 오버플로 64-토큰 페이징 KV 풀을 구현하고 `--kv-ram[=auto|0|1]` / `VX_KV_RAM`, `VX_KV_POOL_PAGES`, `VX_KV_RAM_PAGES`, `VX_KV_BUDGET_MB` 및 `64.0 MiB` 행 슬라이싱 `d_idx_scores` 상한을 추가했습니다.
  - `ensure_kv_pages()`/`release_kv_pages()` `kv_pool_mu` 직렬화, `kv_pool.init()` 이전 `h_bt`/`d_bt` 등록, 투기 롤백 거절 꼬리 KV 페이지(`ceil(sm.pos / 64)` 초과) 즉시 반환, 원격 PP 스냅샷/라딕스 차단(`EngineInfo::has_remote_pp`), `end_pos <= cfg.max_context` 엄격 거부, 명시적 `--ctx`·원격 PP 할당량 미충족 시 초기화 실패를 적용했습니다.
  - 실물 `1×` 및 `2×` V100-SXM2-16GB (`sm_70`, PCIe `PIX`) `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + MTP (`256K`/`512K`, `--kv i8 --chunk 4096`) 실측: 1× V100 `auto` Hybrid로 전문가 VRAM 상주율이 `15.9%`(`6.27 GB`)→**`20.4%`(`8.04 GB`, `+1.77 GB`)**로 상승하며 3,949토큰 TTFT **`2.228 s`**(순수 RAM `6.376 s` 대비 `2.86×` 고속) 및 디코드 `72.05 tok/s` 유지; 2× V100 `PIX`(`--stages 0,1 --parallel tp_ep`, 공용 GPU `--vram-margin-gb 2.5`) `auto` Hybrid로 **`+3.19 GB`** 전문가 VRAM 확보(`0.0% → 8.1%`)·4,395토큰 TTFT **`4.250 s`**(순수 RAM `13.660 s` 대비 `3.21×` 고속)·디코드 `30.26`/`34.87 tok/s`(`512K` `7.1%` 상주), 1×·2× 모두 `--mode exact`(`p32=2,048` 스필 + `4,096` 라딕스 재사용) 단일 VRAM과 완전 일치.
- **영구 회귀 게이트 및 3라운드 Codex 리뷰**:
  - `tests/realworld_hardening_fixture.cpp` 스위트 #10·#11(**`163/163` PASS**), `vx gpu-kcheck --synthetic` `PagedHybridKV` F16/Int8(`max_rel=0.000e+00`, 실패 `0`건), Linux Host `41/41` CTest + `39/39` E2E Lane A + Multi-Arch CUDA `70;75;90a` 경고 `0` / 스필 `0 B` + 12개 포크 프로필 `1.2.2` 동기화를 완료하고 Codex(`gpt-6.3-astra`, read-only) R1–R3 지적 전 항목을 해소했습니다(`c40ff49`, `P0=0 · P1=0`).

### 简体中文

- **原生 Gemma 4 MoE FITQ 1.0（`.fitq`）服务（`VoltaXceed #83`）**：
  - 修复 `is_dense_model_path()` 与 `bind_dense_fitq()` 的 MoE/Dense 路由判定（检查嵌套 `meta.model.config.text_config`、`moe=true`、`num_experts > 1` 及专家张量角色/名称），并在 `ModelFiles::open()` 中展开嵌套 `config.text_config` 至标准 `general.architecture=gemma4`。
  - 实现 `bind_gemma4_fitq()`，支持非共享 `lm_head.weight` 检测、被忽略视觉塔字节核算（消除 `vx inspect` 误报警告）及必需张量校验（仅在 `!is_swa && hp.attention_k_eq_v` 时允许省略 `v_proj`）。
  - 新增 `Int8Row` 嵌入 GPU 内核 `launch_g4_embed_lookup_fitq1_int8row()`（支持 `Exact`/`Int8Row`/非旋转 `Plain8`，其余格式 fail-closed）、完整单卡与多卡 TP+EP FITQ 1.0 路由专家执行（融合 `gate_up` 与拆分 `gate`+`up` + `down`、Tier 1/2/3 常驻、加载期 `rot_out <= 128`/`rot_in <= 4096` 校验）以及采用流有序 `cudaMemcpyAsync` + 事件同步的 `run_linear_tp_ksharded()`，对 TP K 轴切分 A8 线性层（`o_proj`、`mlp.down_proj`）执行逐行全局 `amax` MAX-AllReduce。
  - 真机 `1×` 与 `2×` V100-SXM2-16GB（`sm_70`，PCIe Gen3 x16 `PIX`）实测 `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq`：`vx inspect` `12,625` 张量（`0` 警告）；1× V100 `vx serve --slots 1 --ctx 32768` `default` `42.78 tok/s`（常驻 `92.3%`，TTFT `520.5 ms`）、`exact` `14.76 tok/s`、`100% LRU` `6.79 tok/s`、`vx run` `56.81 tok/s`、`vx-prefill` 4K `417.8 tok/s`；2× V100 `PIX`（`--stages 0,1`）`default`（`63.3%` 常驻）与 `exact`（`63.2%`）输出与 1× V100 `default` **100% 逐比特一致**。
- **Mistral 5 `vtq_mod` 64 词元分页/混合 VRAM+RAM KV 缓存（`VoltaXceed #84`）**：
  - 为主干 MQA 与原生 MTP 实现热显存页 + `cudaHostAlloc(Portable|Mapped)` 零拷贝主机内存溢出 64 词元分页 KV 池，提供 `--kv-ram[=auto|0|1]` / `VX_KV_RAM`、`VX_KV_POOL_PAGES`、`VX_KV_RAM_PAGES`、`VX_KV_BUDGET_MB` 对等控制与 `64.0 MiB` 行切片 `d_idx_scores` 上限。
  - 新增 `ensure_kv_pages()`/`release_kv_pages()` 的 `kv_pool_mu` 串行化、`kv_pool.init()` 前即时登记 `h_bt`/`d_bt`、推测回滚立即释放超出 `ceil(sm.pos / 64)` 的尾部 KV 页、远程 PP 快照/基数缓存禁用（`EngineInfo::has_remote_pp`）、严格 `end_pos <= cfg.max_context` 拒绝及显式 `--ctx`/远程 PP 容量不足时初始化 fail-closed。
  - 真机 `1×` 与 `2×` V100-SXM2-16GB（`sm_70`，PCIe `PIX`）实测 `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + MTP（`256K`/`512K`，`--kv i8 --chunk 4096`）：1× V100 `auto` 混合将专家显存常驻率从 `15.9%`（`6.27 GB`）提升至 **`20.4%`（`8.04 GB`，`+1.77 GB`）**，3,949 词元 TTFT **`2.228 s`**（较纯内存 `6.376 s` 快 `2.86×`）与 `72.05 tok/s` 解码；2× V100 `PIX`（`--stages 0,1 --parallel tp_ep`，共享 GPU `--vram-margin-gb 2.5`）`auto` 混合回收 **`+3.19 GB`** 专家显存（`0.0% → 8.1%`），4,395 词元 TTFT **`4.250 s`**（较纯内存 `13.660 s` 快 `3.21×`）与 `30.26`/`34.87 tok/s` 解码（`512K` `7.1%` 常驻），且 1× 与 2× 下 `--mode exact`（`p32=2,048` 溢出 + `4,096` 基数复用）均与单片显存完全一致。
- **永久防回归门禁与 3 轮 Codex 审查**：
  - 在 `tests/realworld_hardening_fixture.cpp` 新增套件 #10 与 #11（**`163/163` PASS**），在 `vx gpu-kcheck --synthetic` 新增 `PagedHybridKV` F16/Int8（`max_rel=0.000e+00`，`0` 失败），通过 Linux Host `41/41` CTest + `39/39` E2E Lane A + 多架构 CUDA `70;75;90a` `0` 警告 / `0 B` 溢出 + 12 分支 `1.2.2` 对齐，并关闭全部 Codex（`gpt-6.3-astra`，只读）R1–R3 问题（`c40ff49`，`P0=0 · P1=0`）。

### 日本語

- **ネイティブ Gemma 4 MoE FITQ 1.0（`.fitq`）サービング（`VoltaXceed #83`）**：
  - `is_dense_model_path()`・`bind_dense_fitq()` の MoE/Dense ルーティング判定（入れ子 `meta.model.config.text_config`、`moe=true`、`num_experts > 1`、エキスパートテンソル役割/名称を検査）を修正し、`ModelFiles::open()` で入れ子 `config.text_config` を標準 `general.architecture=gemma4` へ展開するようにしました。
  - 非共有 `lm_head.weight` 検出、無視ビジョンタワーのバイト集計（`vx inspect` 誤警告 `0` 件）、必須テンソル検証（`!is_swa && hp.attention_k_eq_v` のみ `v_proj` 省略許可）を備えた `bind_gemma4_fitq()` を実装しました。
  - `Int8Row` 埋め込み GPU カーネル `launch_g4_embed_lookup_fitq1_int8row()`（`Exact`/`Int8Row`/非回転 `Plain8` 対応、未対応形式 fail-closed）、単一・マルチ GPU TP+EP FITQ 1.0 ルーティングエキスパート実行（fused `gate_up`・split `gate`+`up` + `down`、Tier 1/2/3 常駐、`rot_out <= 128`/`rot_in <= 4096` ロード検証）、およびストリーム順序付き `cudaMemcpyAsync` + イベント同期による TP K 分割 A8 リニア（`o_proj`、`mlp.down_proj`）向けグローバル行別 `amax` MAX-AllReduce（`run_linear_tp_ksharded()`）を追加しました。
  - 実機 `1×`・`2×` V100-SXM2-16GB（`sm_70`、PCIe Gen3 x16 `PIX`）`karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq` 実測：`vx inspect` `12,625` テンソル（警告 `0`）；1× V100 `vx serve --slots 1 --ctx 32768` `default` `42.78 tok/s`（常駐 `92.3%`、TTFT `520.5 ms`）、`exact` `14.76 tok/s`、`100% LRU` `6.79 tok/s`、`vx run` `56.81 tok/s`、`vx-prefill` 4K `417.8 tok/s`；2× V100 `PIX`（`--stages 0,1`）`default`（`63.3%` 常駐）・`exact`（`63.2%`）とも 1× V100 `default` と**100% ビット完全一致**。
- **Mistral 5 `vtq_mod` 64 トークン Paged/Hybrid VRAM+RAM KV キャッシュ（`VoltaXceed #84`）**：
  - 本体 MQA・Native MTP 向けにホット VRAM ページ + `cudaHostAlloc(Portable|Mapped)` ゼロコピーホスト RAM オーバーフローの 64 トークンページング KV プールを実装し、`--kv-ram[=auto|0|1]` / `VX_KV_RAM`、`VX_KV_POOL_PAGES`、`VX_KV_RAM_PAGES`、`VX_KV_BUDGET_MB` および `64.0 MiB` 行スライシング `d_idx_scores` 上限を追加しました。
  - `ensure_kv_pages()`/`release_kv_pages()` の `kv_pool_mu` 直列化、`kv_pool.init()` 前の `h_bt`/`d_bt` 登録、投機ロールバック時の棄却末尾 KV ページ（`ceil(sm.pos / 64)` 超過分）即時返却、リモート PP スナップショット／基数キャッシュ無効化（`EngineInfo::has_remote_pp`）、厳格な `end_pos <= cfg.max_context` 拒否、明示的 `--ctx`・リモート PP 割り当て不足時の初期化 fail-closed を実装しました。
  - 実機 `1×`・`2×` V100-SXM2-16GB（`sm_70`、PCIe `PIX`）`VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + MTP（`256K`/`512K`、`--kv i8 --chunk 4096`）実測：1× V100 `auto` Hybrid でエキスパート VRAM 常駐率が `15.9%`（`6.27 GB`）→**`20.4%`（`8.04 GB`、`+1.77 GB`）**へ向上し 3,949 トークン TTFT **`2.228 s`**（純 RAM `6.376 s` 比 `2.86×` 高速）・デコード `72.05 tok/s`；2× V100 `PIX`（`--stages 0,1 --parallel tp_ep`、共有 GPU `--vram-margin-gb 2.5`）`auto` Hybrid で **`+3.19 GB`** エキスパート VRAM 確保（`0.0% → 8.1%`）・4,395 トークン TTFT **`4.250 s`**（純 RAM `13.660 s` 比 `3.21×` 高速）・デコード `30.26`/`34.87 tok/s`（`512K` `7.1%` 常駐）、1×・2× 双方で `--mode exact`（`p32=2,048` スピル + `4,096` 基数再利用）が単一 VRAM と完全一致。
- **恒久回帰ゲートおよび 3 ラウンド Codex レビュー**：
  - `tests/realworld_hardening_fixture.cpp` スイート #10・#11（**`163/163` PASS**）、`vx gpu-kcheck --synthetic` `PagedHybridKV` F16/Int8（`max_rel=0.000e+00`、失敗 `0` 件）、Linux Host `41/41` CTest + `39/39` E2E Lane A + マルチアーキテクチャ CUDA `70;75;90a` 警告 `0` / スピル `0 B` + 12 フォークプロファイル `1.2.2` 同期を完了し、Codex（`gpt-6.3-astra`、read-only）R1–R3 指摘をすべて解消しました（`c40ff49`、`P0=0 · P1=0`）。

---

## [1.2.1] - 2027-01-01 — End-to-End Real-World Hardening (12 P0 + 17 P1 + 7 Codex R1 Fixes) & Permanent CI Regression Gates

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.2.1.md](docs/RELEASE_NOTES_v1.2.1.md)** ([한국어](docs/RELEASE_NOTES_v1.2.1.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.2.1.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.2.1.ja.md))

### English

- **Serving, Wire Protocol, Tokenizer & CLI Hardening**:
  - Preserved single-token special `<tool_call>`/`</tool_call>` delimiters in Dense `TagOutputStreamParser::push_token()`, validated UTF-8 with `U+FFFD` replacement in `vx::json_escape()`, synchronized streaming `delta_token_ids` and `logprobs` across split UTF-8 tokens and unrouted SSE tails (`/v1/completions` and `/v1/chat/completions`), and emitted structured SSE/NDJSON error frames on mid-stream errors or stream cancellations.
  - Added exact `serve::Tokenizer` pre-tokenizers (`qwen3`/`llama-bpe`/`deepseek-v3`→3-stage `HyV4`/OpenAI `gpt-2`, fail-closed on unimplemented aliases), duplicate empty token & dangling merge tolerance, and HF `tokenizer.json` gap IDs (`<SPECIAL_N>`).
  - Fixed CLI-over-env precedence (`AXD_EXACT_FP32`, `AXD_NO_RELAX`, `VX_COMMIT_SYNC`), `cmd_run --prefill-chunk`, `cmd_bench_serve` `=false` booleans, `--parallel split` alias, `--track-opt |` splitting, catalog `/v1/models/swap` `drafter-auto=1`, Dense exact FP16 KV policy over `VX_KV_DTYPE`, and `Hy4ServeBackend` / `Qwen4Fitq2ServeBackend` device selection (`cudaSetDevice`, `"stages"`, UUID/PCI), `--slots`, `--draft auto`, and `RequestError` isolation.
- **Multi-Slot, Multi-GPU, Prefix Cache & Hopper Hardening**:
  - Guarded `Ds41GpuKvSlab` shared snapshot ownership (`use_count() == 1`), added `Ds41Fitq2Engine` `cudaSetDevice(cfg.device)`, wired DS4.1 `--vision` serving (`prepare_multimodal_prompt`, `chunk_start_pos`, `vision_key`), and completed `Ds41Backend::prefix_compat_hash()`.
  - Fixed Dense `PagedKvManager` SWA max-window trim & suffix radix reuse, `truncate_slot_kv()` sync, `prepare_write_range()` GPU D2D COW, conservative `paged_glob`/`paged_swa` admission stats, 64-aligned TP vocab shards, Hopper `sm_90a` bounded per-device/stream Split-KV pool & graph key, `DFlashDrafter::propose_chained_continuation()`, slot-indexed prefill taps (`HybridDenseEngine::raw_backend()`), `DFlash2` single-slot rewind, and `Scheduler::deliver()` `think_cap`/early-stop KV guards.
- **Offload, Quantization Dispatch (`0..127`), Turing `sm_75` & WDDM Memory Hardening**:
  - Replaced 64-bit type masks and `[64]` telemetry arrays with 128-bit `GgmlTypeBitset` (`0..127`) and `CpuLaneStats::kMaxTypes = 128`, added Volta VTQ to `launch_gu_to_hbuf`, demoted `s3_q2_live_r7` and `moe_cpu_act` to `OptIn`, fixed `dmtp_diet` auto-residency hint & circular `eff_pool` RAM guard, extreme-RAM `mmap` guard, Gemma 4 / Mistral 5 WDDM VRAM caps & `--ctx auto`, `CardMatch::matches()`, `CX_ARCH_HAS_SM80_PLUS`, and clamped Turing `sm_75` `persistent_min_ctas_per_sm()` (`<= 4` CTAs/SM = `1024` threads/SM) to eliminate `ptxas` out-of-range `.minnctapersm` errors under `-DVX_WERROR=ON`.
- **Permanent CI & GPU Anti-Regression Gates (Wave 3)**:
  - Added `tests/realworld_hardening_fixture.cpp` (`144/144` checks PASS under GCC 13 Host, UBSan `0` UB, V100 CUDA, and Windows MSVC RTX 3060), wired `tests/e2e_realworld/run_ci_mock.sh` (`39/39` PASS) into `.github/workflows/ci.yml` and `tests/test_staged_converters.py` into `CMakeLists.txt`, added `VX_REQUIRE_GPU=1` non-silent skip guards, and added 1-GPU `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW checks to `axd_kcheck.cu`.
  - Passed Codex CLI (`gpt-6.3-astra`, read-only) merge-gate review in 2 rounds (`# READY TO MERGE`, `P0=0 · P1=0`).

### 한국어

- **서빙 · 프로토콜 · 토크나이저 · CLI 하드닝**:
  - Dense `TagOutputStreamParser::push_token()` 단일 특수 토큰 `<tool_call>`/`</tool_call>` 보존, `vx::json_escape()` UTF-8 검증 및 `U+FFFD` 치환, `/v1/completions`·`/v1/chat/completions` UTF-8 분할 토큰 ID·`logprobs` 동기화 및 종료 꼬리 전송, 스트림 중반 오류/취소 시 정상 SSE/NDJSON 오류 프레임 전송을 적용했습니다.
  - 통합 `serve::Tokenizer` 형식별 사전분할(`qwen3`/`llama-bpe`/`deepseek-v3`→3단계 `HyV4`/OpenAI `gpt-2`, 미구현 별칭 fail-closed), 중복 빈 토큰·결손 머지 처리 및 HF `tokenizer.json` gap ID(`<SPECIAL_N>`)를 추가했습니다.
  - 환경변수 대비 CLI 우선순위(`AXD_EXACT_FP32`, `AXD_NO_RELAX`, `VX_COMMIT_SYNC`), `cmd_run --prefill-chunk`, `cmd_bench_serve` `=false` 불리언, `--parallel split` 별칭, `--track-opt |` 분할, 카탈로그 `/v1/models/swap` `drafter-auto=1`, `DenseBackend` exact FP16 KV 정책 및 `Hy4ServeBackend`/`Qwen4Fitq2ServeBackend` 디바이스 선택(`cudaSetDevice`, `"stages"`, UUID/PCI)·`--slots`·`--draft auto`·`RequestError` 격리를 수정했습니다.
- **멀티슬롯 · 멀티GPU · 프리픽스 캐시 · Hopper 하드닝**:
  - `Ds41GpuKvSlab` 공유 소유권(`use_count() == 1`) 분리, `Ds41Fitq2Engine` `cudaSetDevice(cfg.device)`, DS4.1 `--vision` 배선(`prepare_multimodal_prompt`, `chunk_start_pos`, `vision_key`) 및 `Ds41Backend::prefix_compat_hash()`를 보완했습니다.
  - Dense `PagedKvManager` SWA 최대 윈도우 트림 및 suffix 라딕스 재사용, `truncate_slot_kv()` 동기화, `prepare_write_range()` GPU D2D COW, `paged_glob`/`paged_swa` 보수적 입장 통계, 64-정렬 TP 어휘 샤드, Hopper `sm_90a` 디바이스·스트림별 바운드 Split-KV 풀 및 그래프 키, `DFlashDrafter::propose_chained_continuation()`, 슬롯별 프리필 탭(`HybridDenseEngine::raw_backend()`), `DFlash2` 단일 슬롯 리와인드, `Scheduler::deliver()` 조기 종료/`think_cap` KV 오염 가드를 수정했습니다.
- **오프로드 · 양자화 디스패치(`0..127`) · Turing `sm_75` · WDDM 메모리 하드닝**:
  - 128비트 `GgmlTypeBitset`(`0..127`) 및 `CpuLaneStats::kMaxTypes = 128`로 전면 전환하고 Volta VTQ `launch_gu_to_hbuf` 지원, `s3_q2_live_r7`·`moe_cpu_act` `OptIn` 하향, `dmtp_diet` 자동 상주 힌트·순환 `eff_pool` RAM 가드, 극한 RAM 압박 `mmap` 가드, Gemma 4/Mistral 5 WDDM VRAM 상한 및 `--ctx auto`, `CardMatch::matches()`, `CX_ARCH_HAS_SM80_PLUS`, 그리고 Turing `sm_75` `persistent_min_ctas_per_sm()` 상한(`<= 4` CTAs/SM = `1024` 스레드/SM) 클램프로 `-DVX_WERROR=ON` `ptxas` `.minnctapersm` 범위 초과 오류를 수정했습니다.
- **영구 CI 및 GPU 회귀 차단 게이트 (Wave 3)**:
  - `tests/realworld_hardening_fixture.cpp`(`144/144` PASS: Linux GCC 13 Host, UBSan `0` UB, V100 CUDA, Windows MSVC RTX 3060), `.github/workflows/ci.yml` E2E Lane A(`39/39` PASS) 및 `CMakeLists.txt` `vx-staged-converters` 편입, `VX_REQUIRE_GPU=1` 무음 스킵 금지 가드, `axd_kcheck.cu` 1-GPU `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW 검증을 추가했습니다.
  - Codex CLI (`gpt-6.3-astra`, read-only) 머지 게이트 2라운드 통과 (`# READY TO MERGE`, `P0=0 · P1=0`).

### 简体中文

- **服务、线协议、分词器与 CLI 加固**：
  - 修复 Dense `TagOutputStreamParser::push_token()` 单词元特殊 `<tool_call>`/`</tool_call>` 保留、`vx::json_escape()` UTF-8 校验与 `U+FFFD` 替换、`/v1/completions` 与 `/v1/chat/completions` UTF-8 拆分词元 ID 与 `logprobs` 同步及尾部输出，以及流中途错误/取消时的结构化 SSE/NDJSON 错误帧。
  - 为统一 `serve::Tokenizer` 增加各格式精确预分词规则（`qwen3`/`llama-bpe`/`deepseek-v3`→三阶段 `HyV4`/OpenAI `gpt-2`，未实现别名 fail-closed）、重复空词元与缺失 merge 容错及 HF `tokenizer.json` 空洞 ID（`<SPECIAL_N>`）。
  - 修正 CLI 高于环境变量优先级（`AXD_EXACT_FP32`、`AXD_NO_RELAX`、`VX_COMMIT_SYNC`）、`cmd_run --prefill-chunk`、`cmd_bench_serve` `=false` 布尔解析、`--parallel split` 别名、`--track-opt |` 拆分、目录 `/v1/models/swap` `drafter-auto=1`、`DenseBackend` exact FP16 KV 策略及 `Hy4ServeBackend`/`Qwen4Fitq2ServeBackend` 设备选择（`cudaSetDevice`、`"stages"`、UUID/PCI）、`--slots`、`--draft auto` 与 `RequestError` 隔离。
- **多槽位、多卡、前缀缓存与 Hopper 加固**：
  - 为 `Ds41GpuKvSlab` 增加共享所有权保护（`use_count() == 1`），在 `Ds41Fitq2Engine` 补充 `cudaSetDevice(cfg.device)`，打通 DS4.1 `--vision` 服务并补全 `Ds41Backend::prefix_compat_hash()`。
  - 修复 Dense `PagedKvManager` SWA 最大窗口裁剪与后缀基数复用、`truncate_slot_kv()` 同步、`prepare_write_range()` GPU D2D COW、`paged_glob`/`paged_swa` 保守准入统计、64 对齐 TP 词表分片、Hopper `sm_90a` 按设备/流有界 Split-KV 缓冲池与图键、`DFlashDrafter::propose_chained_continuation()`、按槽位 prefill tap（`HybridDenseEngine::raw_backend()`）、`DFlash2` 单槽回退及 `Scheduler::deliver()` 早停/`think_cap` KV 污染防护。
- **卸载、量化分发（`0..127`）、Turing `sm_75` 与 WDDM 内存加固**：
  - 全面迁移至 128 位 `GgmlTypeBitset`（`0..127`）与 `CpuLaneStats::kMaxTypes = 128`，为 `launch_gu_to_hbuf` 增加 Volta VTQ 支持，将 `s3_q2_live_r7` 与 `moe_cpu_act` 下调为 `OptIn`，修复 `dmtp_diet` 自动常驻提示、循环 `eff_pool` RAM 判定、极端内存压力 `mmap` 保护、Gemma 4/Mistral 5 WDDM 显存上限与 `--ctx auto`、`CardMatch::matches()`、`CX_ARCH_HAS_SM80_PLUS`，并将 Turing `sm_75` `persistent_min_ctas_per_sm()` 限制在 `<= 4` CTAs/SM（`1024` 线程/SM）以消除 `-DVX_WERROR=ON` 下 `ptxas` `.minnctapersm` 越界错误。
- **永久 CI 与 GPU 防回归门禁（Wave 3）**：
  - 新增 `tests/realworld_hardening_fixture.cpp`（Linux GCC 13 Host、UBSan `0` UB、V100 CUDA、Windows MSVC RTX 3060 全平台 `144/144` PASS），将 `tests/e2e_realworld/run_ci_mock.sh`（`39/39` PASS）接入 `.github/workflows/ci.yml`、将 `tests/test_staged_converters.py` 注册至 `CMakeLists.txt`，加入 `VX_REQUIRE_GPU=1` 禁止静默跳过保护与 `axd_kcheck.cu` 单卡 `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW 校验。
  - 通过 Codex CLI（`gpt-6.3-astra`，只读）2 轮合并门禁审查（`# READY TO MERGE`，`P0=0 · P1=0`）。

### 日本語

- **サービング・プロトコル・トークナイザー・CLI 強化**：
  - Dense `TagOutputStreamParser::push_token()` の単一特殊 `<tool_call>`/`</tool_call>` 保持、`vx::json_escape()` の UTF-8 検証・`U+FFFD` 置換、`/v1/completions`・`/v1/chat/completions` の UTF-8 分割トークン ID・`logprobs` 同期および末尾送出、ストリーム途中エラー/キャンセル時の SSE/NDJSON エラーフレーム送出を修正しました。
  - 統合 `serve::Tokenizer` の形式別事前分割（`qwen3`/`llama-bpe`/`deepseek-v3`→3 段階 `HyV4`/OpenAI `gpt-2`、未実装別名は fail-closed）、重複空トークン・欠損マージ耐性および HF `tokenizer.json` 欠番 ID（`<SPECIAL_N>`）を追加しました。
  - 環境変数に対する CLI 優先順位（`AXD_EXACT_FP32`、`AXD_NO_RELAX`、`VX_COMMIT_SYNC`）、`cmd_run --prefill-chunk`、`cmd_bench_serve` の `=false` ブール解析、`--parallel split` 別名、`--track-opt |` 分割、カタログ `/v1/models/swap` の `drafter-auto=1`、`DenseBackend` の exact FP16 KV ポリシー、`Hy4ServeBackend`/`Qwen4Fitq2ServeBackend` のデバイス選択（`cudaSetDevice`・`"stages"`・UUID/PCI）・`--slots`・`--draft auto`・`RequestError` 隔離を修正しました。
- **マルチスロット・マルチGPU・プレフィックスキャッシュ・Hopper 強化**：
  - `Ds41GpuKvSlab` 共有所有権保護（`use_count() == 1`）、`Ds41Fitq2Engine` `cudaSetDevice(cfg.device)`、DS4.1 `--vision` 配線および `Ds41Backend::prefix_compat_hash()` を補完しました。
  - Dense `PagedKvManager` の SWA 最大ウィンドウトリム・サフィックス基数再利用、`truncate_slot_kv()` 同期、`prepare_write_range()` GPU D2D COW、`paged_glob`/`paged_swa` 保守的アドミッション統計、64 整列 TP 語彙シャード、Hopper `sm_90a` デバイス・ストリーム別有界 Split-KV プールとグラフキー、`DFlashDrafter::propose_chained_continuation()`、スロット別プリフィルタップ（`HybridDenseEngine::raw_backend()`）、`DFlash2` 単一スロット巻き戻し、`Scheduler::deliver()` 早期停止/`think_cap` KV 汚染ガードを修正しました。
- **オフロード・量子化ディスパッチ（`0..127`）・Turing `sm_75`・WDDM メモリ強化**：
  - 128 ビット `GgmlTypeBitset`（`0..127`）および `CpuLaneStats::kMaxTypes = 128` へ移行し、`launch_gu_to_hbuf` への Volta VTQ 対応、`s3_q2_live_r7`・`moe_cpu_act` の `OptIn` 降格、`dmtp_diet` 自動常駐ヒント・循環 `eff_pool` RAM ガード、極限 RAM 圧迫 `mmap` ガード、Gemma 4/Mistral 5 の WDDM VRAM 上限と `--ctx auto`、`CardMatch::matches()`、`CX_ARCH_HAS_SM80_PLUS` に加え、Turing `sm_75` の `persistent_min_ctas_per_sm()` を `<= 4` CTAs/SM（`1024` スレッド/SM）へクランプして `-DVX_WERROR=ON` 時の `ptxas` `.minnctapersm` 範囲外エラーを修正しました。
- **恒久 CI・GPU 回帰防止ゲート（Wave 3）**：
  - `tests/realworld_hardening_fixture.cpp`（Linux GCC 13 Host・UBSan `0` UB・V100 CUDA・Windows MSVC RTX 3060 で `144/144` PASS）、`.github/workflows/ci.yml` への E2E Lane A（`39/39` PASS）統合、`CMakeLists.txt` への `vx-staged-converters` 登録、`VX_REQUIRE_GPU=1` 暗黙スキップ禁止ガード、`axd_kcheck.cu` の 1-GPU `slot=1` + `truncate_slot_kv(1, 20)` + GPU COW 検証を追加しました。
  - Codex CLI（`gpt-6.3-astra`、read-only）2 ラウンドマージゲート通過（`# READY TO MERGE`、`P0=0 · P1=0`）。

---

## [1.2.0] - 2026-12-31 — CUDA 12.5+ Green Contexts SM Partitioning, Persistent `ATXQ`/`VXQ` Decode Megakernel, `CpuLane` Generation Cache (`VoltaXceed#77`) & Real-Silicon Fixes (`#37`, `VoltaXceed#78–#82`)

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.2.0.md](docs/RELEASE_NOTES_v1.2.0.md)** ([한국어](docs/RELEASE_NOTES_v1.2.0.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.2.0.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.2.0.ja.md))

### English

- **CUDA 12.5+ Green Contexts SM Partitioning (`src/gpu/green_ctx.cuh`, `tests/green_ctx_fixture.cu`, `ds41_expert_pool.cu`, `hybrid_engine.cu`)**:
  - Clean-room dynamic Driver API wrapper (`cudaGetDriverEntryPointByVersion`, zero `libcuda.so` / `nvcuda.dll` static imports, minimum driver `12050` / CUDA 12.5+) with automatic fail-safe fallback to standard non-blocking streams on older drivers or unsupported GPUs (`VX_GREEN_CTX=0|1|auto`, `VX_GREEN_CTX_AUX_SMS`).
  - Verified on `RTX 3060` (`sm_86`, 28 SMs, driver 13.3, CUDA 12.9 runtime): `0` overlapping SMs across `24+4`, `22+6`, and `20+8` splits (`%smid`), cutting aux-kernel latency under saturating compute (15 trials, `24+4` SMs) from `p50=11.721 ms / p95=12.079 ms` to **`p50=0.055 ms / p95=0.116 ms` (`212.0×` p50 / `104.5×` p95)**.
- **SM-Level Single-Launch Persistent Megakernel for `M=1` VRAM-Resident `ATXQ`/`VXQ` FFN Decode (`src/dense/kern/gpu_persistent_decode.cuh`, `tests/persistent_decode_bench.cu`, `hybrid_engine.cu`, `axd_kcheck.cu`)**:
  - Clean-room persistent decode megakernel (`VX_PERSISTENT_DECODE=auto|1|det|0`) with acquire-release device atomics (`atom.acq_rel.gpu.global.add.u32`), `--mode reproducible` / `EngineConfig::deterministic` support, Green Context SM-subset interop, `0 B` spill across `sm_70`/`sm_86`/`sm_90a`, and `0 failure(s)` in `vx dense kcheck` (`gc_sm4_diff=0.0`, `replay_diff=0.0`).
- **Upstreamed `VoltaXceed` PR `#77` (`CpuLane` Worker-Private Generation Cache) + 2 Concurrency Fixes (`src/offload/cpu_lane.{h,cpp}`, `tests/cpu_lane_cache_fixture.cpp`)**:
  - Ported worker-private generation-cached `xbuf`/`e2` offload path, fixed P0 `w->xbuf_gen` invalidation on `try_dq()` reuse and P1 `stop()/start()` generation reset (`50/50` multi-thread stress PASS).
- **Real-Silicon Multi-GPU, Volta `sm_70`, Offload & `vx serve` Fixes (`CUDAXceed #37`, `VoltaXceed #78–#82`)**:
  - **`#37`**: Fixed TP=2 `--max-slots >= 2` GPU sampler lifecycle, slot-indexed sliding-window KV commits (`swa_slot_id`), batch tree routing, `prefill_slot > 0` tap capture, DFlash attention positions, and idle SWA prefix retention across `release_slot_kv()`.
  - **`#78`**: Restored Volta `sm_70` canonical VTQ HC3 + `vtq_direct` fused route-prep path (avoiding 64-bit mask shift overflow for canonical VTQ IDs `64..69`), hoisted `VtqWarpCb` out of the K-loop, restored `VX_TP_HOST_FP16=auto` symmetric FP16 host-mailbox reduction in Default mode (FP32 in Exact/Reproducible/verify), and restored `H=2048` DFlash-2 `gamma`/`gamma_relax` defaults.
  - **`#79`**: Demoted `s3_tail_skip` (`tail-skip-r7`), `s3_tail_depth_r6`, and `shadow_tail` to OptIn so `--mode default` drops 0 routed experts and preserves draft-vs-root parity (auto-bundling `tail-skip-r7` into `--mode fast` and S5 window-tail opt-ins while honoring explicit `--disable`), and safely clamped `--mtp-resident > n_expert`.
  - **`#80`**: Guarded auto MTP LRU against `VX_MMAP_OFFLOAD=auto` RAM-headroom cascades and kept compact `<= 2.0 GB` MTP expert tables fully VRAM-resident (`E/E`) on `>= 15 GB` cards with headroom, with dedicated `MTP residency:` startup reporting.
  - **`#81`**: Added Linux `MappedFile::lock_range()` (`mlock()`) controlled via `--ple-lock` / `VX_PLE_LOCK=1` (CLI overrides env via `std::optional<bool>`), wired `--ple-direct` / `--ple-map` / `--ple-lock` through `vx` and `vx-prefill`, and added structured PLE mode/fallback logging.
  - **`#82`**: Restored workload-aware auto prefill chunk sizing for `mistral5/vtq_mod`, forwarded `--chunk <rows>` through `vx serve`, unlocked native `--lora` / `--lang-guard` on `vtq_mod`, and warned instead of failing on `--lang-guard auto` / `--lang-profile` for primary `mistral5`/`gemma4` (keeping `force` / `--ban-mask` fail-closed).

### 한국어

- **CUDA 12.5+ Green Contexts SM 파티셔닝 (`src/gpu/green_ctx.cuh`, `tests/green_ctx_fixture.cu`, `ds41_expert_pool.cu`, `hybrid_engine.cu`)**:
  - `libcuda.so` / `nvcuda.dll` 정적 링크 없이 `cudaGetDriverEntryPointByVersion`으로 동적 해석하는 클린룸 Driver API 래퍼(최소 드라이버 `12050` / CUDA 12.5+, 미지원 환경 자동 표준 스트림 폴백, `VX_GREEN_CTX=0|1|auto`, `VX_GREEN_CTX_AUX_SMS`)를 추가했습니다.
  - `RTX 3060`(`sm_86`, 28 SMs, 드라이버 13.3, CUDA 12.9 런타임) 실측에서 `24+4`/`22+6`/`20+8` 분할 하드웨어 `%smid` 중첩 `0`을 검증했고, 포화 컴퓨트 하 보조 커널 지연(15회, `24+4` SMs)을 `p50=11.721 ms / p95=12.079 ms`에서 **`p50=0.055 ms / p95=0.116 ms`(`p50 212.0×` / `p95 104.5×`)**로 단축했습니다.
- **`M=1` VRAM 상주 `ATXQ`/`VXQ` FFN 디코드용 SM 단위 단일 런치 Persistent 메가커널 (`src/dense/kern/gpu_persistent_decode.cuh`, `tests/persistent_decode_bench.cu`, `hybrid_engine.cu`, `axd_kcheck.cu`)**:
  - acquire-release 디바이스 아토믹(`atom.acq_rel.gpu.global.add.u32`), `--mode reproducible` / `EngineConfig::deterministic` 및 Green Context SM 서브셋 호환을 갖춘 클린룸 Persistent 디코드 메가커널(`VX_PERSISTENT_DECODE=auto|1|det|0`)을 추가했습니다(`sm_70`/`sm_86`/`sm_90a` `0 B` 스필, `vx dense kcheck` 실패 `0`건, `gc_sm4_diff=0.0`, `replay_diff=0.0`).
- **`VoltaXceed` PR `#77` 업스트림 통합 (`CpuLane` 워커 전용 세대 캐시) + 동시성 수정 2건 (`src/offload/cpu_lane.{h,cpp}`, `tests/cpu_lane_cache_fixture.cpp`)**:
  - 워커 전용 세대 캐시 `xbuf`/`e2` 오프로드 경로를 이식하고 `try_dq()` 재사용 시 `w->xbuf_gen` 무효화(P0)와 `stop()/start()` 세대 초기화(P1) 결함을 함께 수정했습니다(`50/50` 멀티스레드 스트레스 PASS).
- **실기 멀티 GPU · Volta `sm_70` · 오프로드 · `vx serve` 수정 (`CUDAXceed #37`, `VoltaXceed #78–#82`)**:
  - **`#37`**: TP=2 `--max-slots >= 2` GPU 샘플러 생명주기, 슬롯 인덱스 기반 SWA KV 커밋(`swa_slot_id`), 배치 트리 라우팅, `prefill_slot > 0` 탭 캡처, DFlash 어텐션 위치 및 `release_slot_kv()` 이후 유휴 SWA 프리픽스 보존 수정.
  - **`#78`**: Volta `sm_70` 정규 VTQ HC3 + `vtq_direct` 융합 route-prep 경로 복구(정규 VTQ ID `64..69` 64비트 마스크 시프트 오버플로 해소), `VtqWarpCb` K-루프 외부 호이스팅, Default 모드 `VX_TP_HOST_FP16=auto` 대칭 FP16 호스트 메일박스 리덕션(Exact/Reproducible/verify FP32 유지) 및 `H=2048` DFlash-2 `gamma`/`gamma_relax` 기본값 복원.
  - **`#79`**: `s3_tail_skip`(`tail-skip-r7`), `s3_tail_depth_r6`, `shadow_tail`을 OptIn으로 하향해 `--mode default` 0-드롭 및 draft-root 정합성 보장(`--mode fast` 및 S5 window-tail opt-in에 명시적 `--disable`을 존중해 `tail-skip-r7` 자동 번들), `--mtp-resident > n_expert` 경고 후 안전 클램핑.
  - **`#80`**: 자동 MTP LRU의 `VX_MMAP_OFFLOAD=auto` RAM 여유 침범을 가드하고, `>= 15 GB` 카드 여유 시 `<= 2.0 GB` MTP 전문가 테이블 전량(`E/E`) VRAM 상주 유지 및 `MTP residency:` 시작 리포트 추가.
  - **`#81`**: Linux `MappedFile::lock_range()`(`mlock()`) 및 `--ple-lock` / `VX_PLE_LOCK=1`(CLI 우선, `std::optional<bool>`), `vx`·`vx-prefill` `--ple-direct`/`--ple-map`/`--ple-lock` 배선 및 구조화된 PLE 모드/폴백 로깅 추가.
  - **`#82`**: `mistral5/vtq_mod` 워크로드 인식 자동 프리필 청크 사이징 복원, `vx serve --chunk <rows>` 전달, `vtq_mod` 네이티브 `--lora`/`--lang-guard` 활성화, 기본 `mistral5`/`gemma4` `--lang-guard auto` / `--lang-profile` 경고 강등(`force`/`--ban-mask`는 fail-closed 유지).

### 简体中文

- **CUDA 12.5+ Green Contexts SM 分区（`src/gpu/green_ctx.cuh`、`tests/green_ctx_fixture.cu`、`ds41_expert_pool.cu`、`hybrid_engine.cu`）**：
  - 新增纯净室动态 Driver API 封装（基于 `cudaGetDriverEntryPointByVersion`，零 `libcuda.so` / `nvcuda.dll` 静态导入，最低驱动 `12050` / CUDA 12.5+），在旧驱动或不支持的 GPU 上自动回退至标准 non-blocking stream（`VX_GREEN_CTX=0|1|auto`、`VX_GREEN_CTX_AUX_SMS`）。
  - 在 `RTX 3060`（`sm_86`、28 SMs、驱动 13.3、CUDA 12.9 运行时）实测验证 `24+4`/`22+6`/`20+8` 分区 `%smid` 重叠数为 `0`，满载计算下辅助核延迟（15 次、`24+4` SMs）从 `p50=11.721 ms / p95=12.079 ms` 降至 **`p50=0.055 ms / p95=0.116 ms`（`p50 212.0×` / `p95 104.5×`）**。
- **面向 `M=1` 显存常驻 `ATXQ`/`VXQ` FFN 解码的 SM 级单次启动 Persistent Megakernel（`src/dense/kern/gpu_persistent_decode.cuh`、`tests/persistent_decode_bench.cu`、`hybrid_engine.cu`、`axd_kcheck.cu`）**：
  - 新增纯净室持久化解码巨核（`VX_PERSISTENT_DECODE=auto|1|det|0`），采用 acquire-release 设备原子操作（`atom.acq_rel.gpu.global.add.u32`），支持 `--mode reproducible` / `EngineConfig::deterministic` 及 Green Context SM 子集互操作（`sm_70`/`sm_86`/`sm_90a` `0 B` 溢出，`vx dense kcheck` 0 失败，`gc_sm4_diff=0.0`、`replay_diff=0.0`）。
- **合入 `VoltaXceed` PR `#77`（`CpuLane` 工作线程私有代际缓存）并修复 2 项并发缺陷（`src/offload/cpu_lane.{h,cpp}`、`tests/cpu_lane_cache_fixture.cpp`）**：
  - 移植工作线程私有代际缓存 `xbuf`/`e2` 卸载路径，修复 `try_dq()` 复用时 `w->xbuf_gen` 失效（P0）与 `stop()/start()` 代际重置（P1）（`50/50` 多线程压测通过）。
- **实机多卡、Volta `sm_70`、卸载与 `vx serve` 修复（`CUDAXceed #37`、`VoltaXceed #78–#82`）**：
  - **`#37`**：修复 TP=2 `--max-slots >= 2` GPU 采样器生命周期、按槽位索引 SWA KV 提交（`swa_slot_id`）、批处理树路由、`prefill_slot > 0` tap 捕获、DFlash 注意力位置及 `release_slot_kv()` 后的空闲 SWA 前缀保留。
  - **`#78`**：恢复 Volta `sm_70` 规范 VTQ HC3 + `vtq_direct` 融合 route-prep 路径（规避规范 VTQ ID `64..69` 64 位掩码移位溢出），将 `VtqWarpCb` 移出 K 循环，恢复默认模式 `VX_TP_HOST_FP16=auto` 对称 FP16 主机邮箱归约（Exact/Reproducible/verify 保持 FP32）及 `H=2048` DFlash-2 `gamma`/`gamma_relax` 默认值。
  - **`#79`**：将 `s3_tail_skip`（`tail-skip-r7`）、`s3_tail_depth_r6`、`shadow_tail` 下调为 OptIn，保证 `--mode default` 0 路由专家丢弃与草稿/主模型一致性（`--mode fast` 及 S5 window-tail opt-in 自动附带 `tail-skip-r7` 并遵循显式 `--disable`），并对 `--mtp-resident > n_expert` 警告钳制。
  - **`#80`**：保护自动 MTP LRU 不挤压 `VX_MMAP_OFFLOAD=auto` 内存余量，在 `>= 15 GB` 显存且余量充足时保持 `<= 2.0 GB` MTP 专家表全量常驻（`E/E`），并输出 `MTP residency:` 启动报告。
  - **`#81`**：新增 Linux `MappedFile::lock_range()`（`mlock()`）与 `--ple-lock` / `VX_PLE_LOCK=1`（通过 `std::optional<bool>` 确保 CLI 优先于环境变量），打通 `vx`/`vx-prefill` 的 `--ple-direct`/`--ple-map`/`--ple-lock` 及结构化 PLE 模式与回退日志。
  - **`#82`**：恢复 `mistral5/vtq_mod` 工作负载感知自动预填充分块，打通 `vx serve --chunk <rows>`，开放 `vtq_mod` 原生 `--lora`/`--lang-guard`，并将主 `mistral5`/`gemma4` 后端的 `--lang-guard auto`/`--lang-profile` 改为告警降级（`force`/`--ban-mask` 保持 fail-closed）。

### 日本語

- **CUDA 12.5+ Green Contexts SM パーティショニング（`src/gpu/green_ctx.cuh`、`tests/green_ctx_fixture.cu`、`ds41_expert_pool.cu`、`hybrid_engine.cu`）**：
  - `libcuda.so` / `nvcuda.dll` への静的依存なしで `cudaGetDriverEntryPointByVersion` により動的解決するクリーンルーム Driver API ラッパー（最小ドライバ `12050` / CUDA 12.5+、非対応環境は標準ストリームへ安全フォールバック、`VX_GREEN_CTX=0|1|auto`、`VX_GREEN_CTX_AUX_SMS`）を追加しました。
  - `RTX 3060`（`sm_86`、28 SMs、ドライバ 13.3、CUDA 12.9 ランタイム）実測で `24+4`/`22+6`/`20+8` 分割のハードウェア `%smid` 重複 `0` を確認し、飽和コンピュート下の補助カーネル遅延（15 回、`24+4` SMs）を `p50=11.721 ms / p95=12.079 ms` から **`p50=0.055 ms / p95=0.116 ms`（`p50 212.0×` / `p95 104.5×`）** へ短縮しました。
- **`M=1` VRAM 常駐 `ATXQ`/`VXQ` FFN デコード向け SM 単位単一起動 Persistent メガカーネル（`src/dense/kern/gpu_persistent_decode.cuh`、`tests/persistent_decode_bench.cu`、`hybrid_engine.cu`、`axd_kcheck.cu`）**：
  - acquire-release デバイスアトミック（`atom.acq_rel.gpu.global.add.u32`）、`--mode reproducible` / `EngineConfig::deterministic`、Green Context SM サブセット連携を備えたクリーンルーム Persistent デコードメガカーネル（`VX_PERSISTENT_DECODE=auto|1|det|0`）を追加しました（`sm_70`/`sm_86`/`sm_90a` `0 B` スピル、`vx dense kcheck` 失敗 `0` 件、`gc_sm4_diff=0.0`、`replay_diff=0.0`）。
- **`VoltaXceed` PR `#77` アップストリーム統合（`CpuLane` ワーカー専用世代キャッシュ）＋ 並行性修正 2 件（`src/offload/cpu_lane.{h,cpp}`、`tests/cpu_lane_cache_fixture.cpp`）**：
  - ワーカー専用世代キャッシュ `xbuf`/`e2` オフロード経路を移植し、`try_dq()` 再利用時の `w->xbuf_gen` 無効化（P0）と `stop()/start()` 時の世代リセット（P1）を修正しました（`50/50` マルチスレッドストレステスト PASS）。
- **実機マルチ GPU・Volta `sm_70`・オフロード・`vx serve` 修正（`CUDAXceed #37`、`VoltaXceed #78–#82`）**：
  - **`#37`**：TP=2 `--max-slots >= 2` の GPU サンプラーライフサイクル、スロット索引付き SWA KV コミット（`swa_slot_id`）、バッチツリールーティング、`prefill_slot > 0` タップ取得、DFlash アテンション位置、`release_slot_kv()` 後のアイドル SWA プレフィックス保持を修正。
  - **`#78`**：Volta `sm_70` 正規 VTQ HC3 + `vtq_direct` 融合 route-prep 経路を復旧（正規 VTQ ID `64..69` の 64 ビットマスクシフト溢れ解消）、`VtqWarpCb` の K ループ外ホイスト、Default モードの `VX_TP_HOST_FP16=auto` 対称 FP16 ホストメールボックスリダクション（Exact/Reproducible/verify は FP32 維持）、および `H=2048` DFlash-2 `gamma`/`gamma_relax` 既定値を復元。
  - **`#79`**：`s3_tail_skip`（`tail-skip-r7`）、`s3_tail_depth_r6`、`shadow_tail` を OptIn に降格して `--mode default` の 0 ドロップとドラフト対ルート整合性を保証（`--mode fast` と S5 window-tail opt-in では明示的 `--disable` を尊重しつつ `tail-skip-r7` を自動バンドル）、`--mtp-resident > n_expert` を警告付きで安全クランプ。
  - **`#80`**：自動 MTP LRU が `VX_MMAP_OFFLOAD=auto` の RAM 余裕を圧迫しないようガードし、`>= 15 GB` GPU に余裕がある場合は `<= 2.0 GB` MTP エキスパート表を全量（`E/E`）VRAM 常駐として起動レポートに `MTP residency:` 行を追加。
  - **`#81`**：Linux `MappedFile::lock_range()`（`mlock()`）および `--ple-lock` / `VX_PLE_LOCK=1`（`std::optional<bool>` で CLI 優先）を追加し、`vx`・`vx-prefill` へ `--ple-direct`/`--ple-map`/`--ple-lock` と構造化 PLE モード／フォールバックログを配線。
  - **`#82`**：`mistral5/vtq_mod` のワークロード認識自動プリフィルチャンク設定を復旧、`vx serve --chunk <rows>` 伝播を追加、`vtq_mod` ネイティブ `--lora`/`--lang-guard` を有効化し、プライマリ `mistral5`/`gemma4` の `--lang-guard auto`/`--lang-profile` は警告付き無効化（`force`/`--ban-mask` は fail-closed 維持）に変更。

---

## [1.1.3] - 2026-12-31 — Multi-Arch Dedicated Quantization Roofline (`VXQ` / `ATXQ` / `TXQ` / `HXQ` / `XQ-KV v2` / `FITQ 2.0 MoE`) across Volta, Ampere & Hopper (`sm_70` / `sm_86` / `sm_90a`)

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.1.3.md](docs/RELEASE_NOTES_v1.1.3.md)** ([한국어](docs/RELEASE_NOTES_v1.1.3.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.1.3.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.1.3.ja.md))

### English

- **Hopper `sm_90a` 4-Stage TMA 2D+1D `HXQ WGMMA` & High-SM Occupancy (`hxq_wgmma_sm90.cuh`, `gpu_fitq_sm86.cuh`)**:
  - Replaced `5.24M` serialized global `LDG` scale loads inside the K-loop with 4-stage TMA 1D SMEM scales (`0` global `LDG`s / `0` branches in K-loop; TC active `6.75% → 37.22%`, peak `~680 TOPS`), added 4-stage `128×256` 2× A-reuse super-kernel with `TXQ` `CONST_B_SCALE=true` fast path, raised `kFitqLmArgmaxMaxChunks` (`256 → 1024`) and Hopper 2-pass crossover (`M >= 32 → M >= 128`), and added 132-SM `M=1` Split-K / `M=33..64` L2-resident tile defaults.
  - Verified `1× H100 80GB HBM3` (`Qwen3-8B`, INT8 KV, `T=0.0`, `lossless=yes`): `VXQ_T2` `M=1` `308.3/347.6 → 381.2/408.5 tok/s` (`~5K` TTFT `783.6 → 208.3 ms`, `3.76×`; `C=64` pure_dec `2,237.3 → 5,597.6 tok/s`, `2.50×`), `ATXQ_T2` `M=1` `259.4/286.9 → 353.0/374.1 tok/s` (`~5K` TTFT `785.1 → 209.1 ms`, `3.75×`; `C=64` pure_dec `1,636.0 → 6,137.5 tok/s`, `3.75×`), `TXQ_T2` `M=1` `241.8/267.2 → 297.4/312.8 tok/s` (`~5K` TTFT `791.8 → 216.1 ms`, `3.66×`; `C=64` pure_dec `1,054.3 → 5,893.3 tok/s`, `5.59×`).
- **`XQ-KV v2` Batched Tensor-Core Prefill & Deterministic Multi-CTA Means (`gpu_xq_kv_v2.cuh`, `hybrid_engine.cu`, `tp2_engine.cu`)**:
  - Added 8-CTA/head deterministic FP32 `head_means_fast`, Stage-0 causal Tensor-Core batched prefill, CUDA Graph length-bucket hashing, Short-KV guard, and `sm_80+` 1-launch batched decompress + `k_flash_batch_prefill_m16n8k16_d128_sm86` (`7,056 → 72` launches on `C=64`, `23.3×`).
  - Verified (`Qwen3-8B VXQ_T2 + --kv-xq3`, `T=0.0`, `lossless=yes`): H100 `C=64` pure_dec `1,223.5 → 4,955.0 tok/s` (`4.05×`), `C=16 ~2.5K` PF `wall 6,436.5 / TTFT 362.7 → 1,579.9 / 79.2 ms` (`4.07× / 4.58×`); V100 `C=16` KO `635.27 → 774.36 tok/s` (+21.9%) & `C=16 ~2.5K` PF TTFT `4,335 → 828.3 ms` (`5.23×`); RTX 3060 `C=16` EN `458.17 → 628.83 / 750.48 tok/s` (+37.2%).
- **`FITQ 2.0 MoE & Dense` + `XQ v4.0` Multi-Arch Roofline (`gpu_fitq2_moe.cu`, `gpu_fitq2.cu`, `gpu_xq_v22.cuh`, `ada_*.cuh`, `turingq_imma4_sm75.cuh`, `ds41`/`qwen4`)**:
  - Added `M=1` 2-stage register prefetch, `sm_75`/`sm_80+` 2-stage `cp.async` IMMA, Volta `sm_70` `HMMA.884` Grouped MoE & `ATXQ`, `32 MiB` L2-Strip prefill, Hopper `sm_90a` 3-WG `128×256` WGMMA (`M >= 128`), `M=4..32` 4-warp Split-K, sparse `M=16` MoE gating, tight `gu_grid_y`/`dn_grid_y` CTA caps, shared Block-128 A8 quantization in `ds41`/`qwen4`, Ada `sm_89` Block-128 FP8 prefill, and `0 B` local spills across 6 archs (`sm_70..sm_90a`).
  - Verified `VX_FITQ2_MOE_BENCH=1` (`0 failure(s)`): H100 `MoE M=16/256` `+26.9% / +20.0%` (`667.4 / 546.5 GB/s`), `Dense fq3/fq4` `M=16` `3.19× / 3.05×`, `M=256` `1.78× / 1.77×` (`156.2 / 153.0 TOPS`); V100 `MoE M=1/16/256` `+33.8% / +25.5% / +83.7%`, `Dense fq3 M=256` `+30.8%`; RTX 3060 `MoE M=1/16/256` `+48–69% / +78.4% / +57.1%`, `Dense fq3 M=1/256` `2.83× / 2.33×`; `VXQ_T2 C=16` RTX 3060 `+43.7%` (`721.00 / 869.86 tok/s`) & `ATXQ_T2 C=16` V100 `+37.3% / +46.4%` (`796.20 / 967.60 tok/s`).

### 한국어

- **Hopper `sm_90a` 4-Stage TMA 2D+1D `HXQ WGMMA` 및 고SM 점유율 (`hxq_wgmma_sm90.cuh`, `gpu_fitq_sm86.cuh`)**:
  - K-루프 내 직렬 글로벌 스케일 `LDG` 524만 회를 4-stage TMA 1D SMEM 스케일로 대체(K-루프 글로벌 `LDG 0회`·분기 `0개`, TC 활성률 `6.75% → 37.22%`, 최대 `~680 TOPS`), `TXQ` `CONST_B_SCALE=true` 고속 경로가 내장된 4-stage `128×256` 2× A-재사용 슈퍼커널 추가, `kFitqLmArgmaxMaxChunks` (`256 → 1024`) 및 Hopper 2-pass 교차점 (`M >= 32 → M >= 128`) 상향, 132-SM `M=1` Split-K 및 `M=33..64` L2 상주 타일 기본값을 적용했습니다.
  - `1× H100 80GB HBM3` (`Qwen3-8B`, INT8 KV, `T=0.0`, `lossless=yes`) 실측: `VXQ_T2` `M=1` `308.3/347.6 → 381.2/408.5 tok/s` (`~5K` TTFT `783.6 → 208.3 ms`, `3.76×`; `C=64` pure_dec `2,237.3 → 5,597.6 tok/s`, `2.50×`), `ATXQ_T2` `M=1` `259.4/286.9 → 353.0/374.1 tok/s` (`~5K` TTFT `785.1 → 209.1 ms`, `3.75×`; `C=64` pure_dec `1,636.0 → 6,137.5 tok/s`, `3.75×`), `TXQ_T2` `M=1` `241.8/267.2 → 297.4/312.8 tok/s` (`~5K` TTFT `791.8 → 216.1 ms`, `3.66×`; `C=64` pure_dec `1,054.3 → 5,893.3 tok/s`, `5.59×`).
- **`XQ-KV v2` 배치 Tensor-Core 프리필 및 결정론적 멀티-CTA 평균 (`gpu_xq_kv_v2.cuh`, `hybrid_engine.cu`, `tp2_engine.cu`)**:
  - 8-CTA/head 결정론적 FP32 `head_means_fast`, Stage-0 인과 Tensor-Core 배치 프리필, CUDA Graph 길이 버킷 해싱, Short-KV 가드 및 `sm_80+` 1-launch 배치 압축해제 + `k_flash_batch_prefill_m16n8k16_d128_sm86` (`C=64` `7,056 → 72` 런치, `23.3×`)를 도입했습니다.
  - 실측(`Qwen3-8B VXQ_T2 + --kv-xq3`, `T=0.0`, `lossless=yes`): H100 `C=64` pure_dec `1,223.5 → 4,955.0 tok/s` (`4.05×`), `C=16 ~2.5K` PF `wall 6,436.5 / TTFT 362.7 → 1,579.9 / 79.2 ms` (`4.07× / 4.58×`); V100 `C=16` KO `635.27 → 774.36 tok/s` (+21.9%) 및 `C=16 ~2.5K` PF TTFT `4,335 → 828.3 ms` (`5.23×`); RTX 3060 `C=16` EN `458.17 → 628.83 / 750.48 tok/s` (+37.2%).
- **`FITQ 2.0 MoE & Dense` + `XQ v4.0` 멀티-아키텍처 루프라인 (`gpu_fitq2_moe.cu`, `gpu_fitq2.cu`, `gpu_xq_v22.cuh`, `ada_*.cuh`, `turingq_imma4_sm75.cuh`, `ds41`/`qwen4`)**:
  - `M=1` 2-stage 레지스터 프리페치, `sm_75`/`sm_80+` 2-stage `cp.async` IMMA, Volta `sm_70` `HMMA.884` Grouped MoE 및 `ATXQ`, `32 MiB` L2-Strip 프리필, Hopper `sm_90a` 3-WG `128×256` WGMMA (`M >= 128`), `M=4..32` 4-warp Split-K, 희소 `M=16` MoE 게이팅, 타이트 `gu_grid_y`/`dn_grid_y` CTA 상한, `ds41`/`qwen4` 공유 Block-128 A8 양자화, Ada `sm_89` Block-128 FP8 프리필 및 6-아키텍처(`sm_70..sm_90a`) `0 B` 로컬 스필을 달성했습니다.
  - `VX_FITQ2_MOE_BENCH=1` 실측(`0 failure(s)`): H100 `MoE M=16/256` `+26.9% / +20.0%` (`667.4 / 546.5 GB/s`), `Dense fq3/fq4` `M=16` `3.19× / 3.05×`, `M=256` `1.78× / 1.77×` (`156.2 / 153.0 TOPS`); V100 `MoE M=1/16/256` `+33.8% / +25.5% / +83.7%`, `Dense fq3 M=256` `+30.8%`; RTX 3060 `MoE M=1/16/256` `+48–69% / +78.4% / +57.1%`, `Dense fq3 M=1/256` `2.83× / 2.33×`; `VXQ_T2 C=16` RTX 3060 `+43.7%` (`721.00 / 869.86 tok/s`) 및 `ATXQ_T2 C=16` V100 `+37.3% / +46.4%` (`796.20 / 967.60 tok/s`).

### 简体中文

- **Hopper `sm_90a` 4 级 TMA 2D+1D `HXQ WGMMA` 与高 SM 占用率（`hxq_wgmma_sm90.cuh`、`gpu_fitq_sm86.cuh`）**：
  - 将 K 循环内 524 万次串行全局缩放 `LDG` 替换为 4 级 TMA 1D SMEM 缩放（K 循环 `0` 全局 `LDG`、`0` 分支，TC 活跃率 `6.75% → 37.22%`，峰值约 `680 TOPS`），新增带 `TXQ` `CONST_B_SCALE=true` 快速路径的 4 级 `128×256` 2× A 复用超级内核，提升 `kFitqLmArgmaxMaxChunks`（`256 → 1024`）及 Hopper 2-pass 切换点（`M >= 32 → M >= 128`），并加入 132-SM `M=1` Split-K 与 `M=33..64` L2 驻留分块默认配置。
  - `1× H100 80GB HBM3`（`Qwen3-8B`，INT8 KV，`T=0.0`，`lossless=yes`）实测：`VXQ_T2` `M=1` `308.3/347.6 → 381.2/408.5 tok/s`（`~5K` TTFT `783.6 → 208.3 ms`，`3.76×`；`C=64` pure_dec `2,237.3 → 5,597.6 tok/s`，`2.50×`），`ATXQ_T2` `M=1` `259.4/286.9 → 353.0/374.1 tok/s`（`~5K` TTFT `785.1 → 209.1 ms`，`3.75×`；`C=64` pure_dec `1,636.0 → 6,137.5 tok/s`，`3.75×`），`TXQ_T2` `M=1` `241.8/267.2 → 297.4/312.8 tok/s`（`~5K` TTFT `791.8 → 216.1 ms`，`3.66×`；`C=64` pure_dec `1,054.3 → 5,893.3 tok/s`，`5.59×`）。
- **`XQ-KV v2` 批处理 Tensor-Core 预填充与确定性多 CTA 均值（`gpu_xq_kv_v2.cuh`、`hybrid_engine.cu`、`tp2_engine.cu`）**：
  - 新增 8-CTA/head 确定性 FP32 `head_means_fast`、Stage-0 因果 Tensor-Core 批处理预填充、CUDA Graph 长度分桶哈希、Short-KV 保护以及 `sm_80+` 单次启动批处理解压 + `k_flash_batch_prefill_m16n8k16_d128_sm86`（`C=64` 启动次数 `7,056 → 72`，`23.3×`）。
  - 实测（`Qwen3-8B VXQ_T2 + --kv-xq3`，`T=0.0`，`lossless=yes`）：H100 `C=64` pure_dec `1,223.5 → 4,955.0 tok/s`（`4.05×`），`C=16 ~2.5K` PF `wall 6,436.5 / TTFT 362.7 → 1,579.9 / 79.2 ms`（`4.07× / 4.58×`）；V100 `C=16` KO `635.27 → 774.36 tok/s`（+21.9%）与 `C=16 ~2.5K` PF TTFT `4,335 → 828.3 ms`（`5.23×`）；RTX 3060 `C=16` EN `458.17 → 628.83 / 750.48 tok/s`（+37.2%）。
- **`FITQ 2.0 MoE & Dense` + `XQ v4.0` 多架构屋顶线优化（`gpu_fitq2_moe.cu`、`gpu_fitq2.cu`、`gpu_xq_v22.cuh`、`ada_*.cuh`、`turingq_imma4_sm75.cuh`、`ds41`/`qwen4`）**：
  - 引入 `M=1` 2 级寄存器预取、`sm_75`/`sm_80+` 2 级 `cp.async` IMMA、Volta `sm_70` `HMMA.884` 分组 MoE 与 `ATXQ`、`32 MiB` L2-Strip 预填充、Hopper `sm_90a` 3-WG `128×256` WGMMA（`M >= 128`）、`M=4..32` 4-warp Split-K、稀疏 `M=16` MoE 门控、紧致 `gu_grid_y`/`dn_grid_y` 上限、`ds41`/`qwen4` 共享 Block-128 A8 量化、Ada `sm_89` Block-128 FP8 预填充以及 6 架构（`sm_70..sm_90a`）`0 B` 本地溢出。
  - `VX_FITQ2_MOE_BENCH=1` 实测（`0 failure(s)`）：H100 `MoE M=16/256` `+26.9% / +20.0%`（`667.4 / 546.5 GB/s`），`Dense fq3/fq4` `M=16` `3.19× / 3.05×`，`M=256` `1.78× / 1.77×`（`156.2 / 153.0 TOPS`）；V100 `MoE M=1/16/256` `+33.8% / +25.5% / +83.7%`，`Dense fq3 M=256` `+30.8%`；RTX 3060 `MoE M=1/16/256` `+48–69% / +78.4% / +57.1%`，`Dense fq3 M=1/256` `2.83× / 2.33×`；`VXQ_T2 C=16` RTX 3060 `+43.7%`（`721.00 / 869.86 tok/s`）与 `ATXQ_T2 C=16` V100 `+37.3% / +46.4%`（`796.20 / 967.60 tok/s`）。

### 日本語

- **Hopper `sm_90a` 4 段 TMA 2D+1D `HXQ WGMMA` および高 SM 占有率（`hxq_wgmma_sm90.cuh`・`gpu_fitq_sm86.cuh`）**：
  - K ループ内の 524 万回直列グローバルスケール `LDG` を 4 段 TMA 1D SMEM スケールへ置換（K ループ内グローバル `LDG 0 回`・分岐 `0`、TC 稼働率 `6.75% → 37.22%`、ピーク約 `680 TOPS`）、`TXQ` 向け `CONST_B_SCALE=true` 高速経路付き 4 段 `128×256` 2× A 再利用スーパーカーネルを追加し、`kFitqLmArgmaxMaxChunks`（`256 → 1024`）と Hopper 2-pass 切替点（`M >= 32 → M >= 128`）を引き上げ、132-SM `M=1` Split-K と `M=33..64` L2 常駐タイル既定値を導入しました。
  - `1× H100 80GB HBM3`（`Qwen3-8B`、INT8 KV、`T=0.0`、`lossless=yes`）実測：`VXQ_T2` `M=1` `308.3/347.6 → 381.2/408.5 tok/s`（`~5K` TTFT `783.6 → 208.3 ms`、`3.76×`、`C=64` pure_dec `2,237.3 → 5,597.6 tok/s`、`2.50×`）、`ATXQ_T2` `M=1` `259.4/286.9 → 353.0/374.1 tok/s`（`~5K` TTFT `785.1 → 209.1 ms`、`3.75×`、`C=64` pure_dec `1,636.0 → 6,137.5 tok/s`、`3.75×`）、`TXQ_T2` `M=1` `241.8/267.2 → 297.4/312.8 tok/s`（`~5K` TTFT `791.8 → 216.1 ms`、`3.66×`、`C=64` pure_dec `1,054.3 → 5,893.3 tok/s`、`5.59×`）。
- **`XQ-KV v2` バッチ Tensor-Core プリフィルおよび決定論的マルチ CTA 平均（`gpu_xq_kv_v2.cuh`・`hybrid_engine.cu`・`tp2_engine.cu`）**：
  - 8-CTA/head 決定論的 FP32 `head_means_fast`、Stage-0 因果 Tensor-Core バッチプリフィル、CUDA Graph 長バケットハッシュ、Short-KV ガード、および `sm_80+` 1-launch バッチ展開 + `k_flash_batch_prefill_m16n8k16_d128_sm86`（`C=64` ランチ数 `7,056 → 72`、`23.3×`）を追加しました。
  - 実測（`Qwen3-8B VXQ_T2 + --kv-xq3`、`T=0.0`、`lossless=yes`）：H100 `C=64` pure_dec `1,223.5 → 4,955.0 tok/s`（`4.05×`）、`C=16 ~2.5K` PF `wall 6,436.5 / TTFT 362.7 → 1,579.9 / 79.2 ms`（`4.07× / 4.58×`）、V100 `C=16` KO `635.27 → 774.36 tok/s`（+21.9%）および `C=16 ~2.5K` PF TTFT `4,335 → 828.3 ms`（`5.23×`）、RTX 3060 `C=16` EN `458.17 → 628.83 / 750.48 tok/s`（+37.2%）。
- **`FITQ 2.0 MoE & Dense` + `XQ v4.0` マルチアーキテクチャ・ルーフライン（`gpu_fitq2_moe.cu`・`gpu_fitq2.cu`・`gpu_xq_v22.cuh`・`ada_*.cuh`・`turingq_imma4_sm75.cuh`・`ds41`/`qwen4`）**：
  - `M=1` 2 段レジスタプリフェッチ、`sm_75`/`sm_80+` 2 段 `cp.async` IMMA、Volta `sm_70` `HMMA.884` グループ化 MoE および `ATXQ`、`32 MiB` L2-Strip プリフィル、Hopper `sm_90a` 3-WG `128×256` WGMMA（`M >= 128`）、`M=4..32` 4-warp Split-K、疎な `M=16` MoE ゲーティング、厳密な `gu_grid_y`/`dn_grid_y` CTA 上限、`ds41`/`qwen4` 共有 Block-128 A8 量子化、Ada `sm_89` Block-128 FP8 プリフィルおよび 6 アーキテクチャ（`sm_70..sm_90a`）`0 B` ローカルスピルを達成しました。
  - `VX_FITQ2_MOE_BENCH=1` 実測（`0 failure(s)`）：H100 `MoE M=16/256` `+26.9% / +20.0%`（`667.4 / 546.5 GB/s`）、`Dense fq3/fq4` `M=16` `3.19× / 3.05×`、`M=256` `1.78× / 1.77×`（`156.2 / 153.0 TOPS`）、V100 `MoE M=1/16/256` `+33.8% / +25.5% / +83.7%`、`Dense fq3 M=256` `+30.8%`、RTX 3060 `MoE M=1/16/256` `+48–69% / +78.4% / +57.1%`、`Dense fq3 M=1/256` `2.83× / 2.33×`、`VXQ_T2 C=16` RTX 3060 `+43.7%`（`721.00 / 869.86 tok/s`）および `ATXQ_T2 C=16` V100 `+37.3% / +46.4%`（`796.20 / 967.60 tok/s`）。

---

## [1.1.2] - 2026-12-30 — Hopper `sm_90a` Qwen3-8B Roofline Saturation, FITQ 2.0 `plain8` Tensor Core Prefill (`#28`), Paged KV Admission Control & 6-Shard CI Hardening

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.1.2.md](docs/RELEASE_NOTES_v1.1.2.md)** ([한국어](docs/RELEASE_NOTES_v1.1.2.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.1.2.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.1.2.ja.md))

### English

- **Hopper `sm_90a` `Qwen3-8B-Q8_0` Physical-Roofline Saturation (`1× H100 80GB SXM5`, PR `#34`)**:
  - Added Q8S packed Hopper WGMMA (`hopper_q8s_sm90.cuh`), warp-specialized FA3 `D=128` (`WS3`, `583.9 TFLOPS = 91.7%` overlap ceiling), and `gemv_v2` (`2,683 GB/s = 87.5%` Atlas HBM3 Read, `lm_head` `96.1%`), with `0 B` spills and `kcheck 0 failure(s)`.
  - Verified H100 `sparkdash` (`FP16-KV`, `T=0.0`, Best-of-3): `C=1` Pure-AR `252.83–255.48 tok/s` (lossless Suffix-Spec up to `396.50 tok/s`, `E[τ]=1.70`); Pure Prefill `4K 45,308.8` / `16K 34,941.7` / `32K 26,573.3 tok/s`; Batched Serve `structured_c16` `C=128` **`13,065.27`** (`pure_dec 14,451.03 tok/s`).
- **FITQ 2.0 `plain8` Strip-Unpack FP16 cuBLAS Tensor Core Prefill (`#28`)**:
  - Routed `launch_fitq2_plain8_linear` (`R >= 65`, `b_a8 == 128`, `sm_70..sm_120a`, `!exact_mode && !det_mode`) onto `fitq2_unpack_plain8_strip_f16_kernel` + cuBLAS FP16 Tensor Core GEMM (`launch_fitq2_plain8_strip_cublas_prefill`) with fused `inv_rot128` epilogue and `0` extra VRAM (reusing the shared `Fitq2StripSlab`). Resolves the ALU `dp4a` bottleneck on FITQ 2.0 `plain8` matrices (e.g., `Muse-Glimmer-1.5-30B-FITQ2` `layers.39..51.self_attn.o_proj`, verified by `@freshminty00` on CMP 170HX `sm_80`). Added `M=96/141` (`rot_out=128` with `add_to_y=false/true`, `rot_out=1`, and `det_mode=true`) regression coverage in `vx dense kcheck --fitq2`.
- **Dense Continuous-Batching Reliability under High-Concurrency Long-Context Bursts**:
  - Added Paged KV-aware admission control (`paged_kv_admission_allows` / `paged_kv_decode_reserve_blocks` in `batch_scheduler.{h,cpp}` + host unit tests in `test_axd_host.cpp`) so excess long-context requests wait cleanly in `pending_jobs_` instead of over-admitting slots past physical Paged KV capacity and triggering mid-flight HTTP 503 preemptions (while always admitting the head request when idle).
  - Raised `OpenAIServer` concurrent client cap (`kMaxConcurrentClients: 128 → 512`) and socket listen backlog (`32 → 256`) in `src/dense/server/openai_server.cpp` so high-concurrency bursts do not drop connections before reaching `ContinuousBatchScheduler`.
- **CI & Container Build Reliability**:
  - Expanded 7-arch CUDA 12.9 CI compilation in `docker-ghcr.yml` and `release.yml` from 4 shards (`ninja -j 2`) to 6 shards (`ninja -j 1`, `-DVX_NVCC_THREADS=2`) with updated `hopper_kernels.cu.o` LPT weight (`950`) in `scripts/ci_cuda_shard.py` to prevent `exit 137` OOM kills on 16 GB GitHub runners.

### 한국어

- **Hopper `sm_90a` `Qwen3-8B-Q8_0` 물리 상한 포화 (`1× H100 80GB SXM5`, PR `#34`)**:
  - Q8S 패킹 Hopper WGMMA (`hopper_q8s_sm90.cuh`), 워프 특화 FA3 `D=128` (`WS3`, `583.9 TFLOPS = 91.7%` 오버랩 천장), `gemv_v2` (`2,683 GB/s = 87.5%` Atlas HBM3 읽기, `lm_head` `96.1%`)를 `0 B` 스필 및 `kcheck 0 failure(s)`로 통합했습니다.
  - H100 `sparkdash` (`FP16-KV`, `T=0.0`, 3회 중 최고치): `C=1` 순정 AR `252.83–255.48 tok/s` (무손실 Suffix-Spec 최대 `396.50 tok/s`, `E[τ]=1.70`), 순수 프리필 `4K 45,308.8` / `16K 34,941.7` / `32K 26,573.3 tok/s`, 배치 서빙 `structured_c16` `C=128` **`13,065.27`** (`pure_dec 14,451.03 tok/s`).
- **FITQ 2.0 `plain8` 스트립 언팩 FP16 cuBLAS Tensor Core 프리필 (`#28`)**:
  - `launch_fitq2_plain8_linear` (`R >= 65`, `b_a8 == 128`, `sm_70..sm_120a`, `!exact_mode && !det_mode`)를 공유 `Fitq2StripSlab`(추가 VRAM `0`) 기반 `fitq2_unpack_plain8_strip_f16_kernel` + cuBLAS FP16 Tensor Core GEMM(`launch_fitq2_plain8_strip_cublas_prefill`) 및 융합 `inv_rot128` 에필로그로 연결했습니다. `Muse-Glimmer-1.5-30B-FITQ2`의 `plain8` 행렬(`layers.39..51.self_attn.o_proj`, `@freshminty00` CMP 170HX `sm_80` 프로파일링 제보) ALU `dp4a` 병목을 해소하고 `vx dense kcheck --fitq2`에 `M=96/141` (`rot_out=128` `add_to_y=false/true`, `rot_out=1` 및 `det_mode=true`) 회귀 검증을 추가했습니다.
- **고동시성 장문 버스트 환경의 Dense 연속 배칭 안정화**:
  - `batch_scheduler.{h,cpp}`에 Paged KV 용량 인식 입장 제어(`paged_kv_admission_allows` / `paged_kv_decode_reserve_blocks`, `test_axd_host.cpp` 단위 테스트 포함)를 도입해, 물리 Paged KV 풀을 초과하는 장문 동시 요청이 슬롯에 과입장되어 중도 HTTP 503 선점이 발생하지 않고 대기열에서 안전하게 대기하도록 개선했습니다(유휴 시 선두 요청은 항상 입장).
  - `src/dense/server/openai_server.cpp`의 동시 클라이언트 상한(`kMaxConcurrentClients: 128 → 512`)과 소켓 리슨 백로그(`32 → 256`)를 상향해 200+ 동시 스트리밍 버스트에서 스케줄러 도달 전 연결 거절이 발생하지 않도록 했습니다.
- **CI 및 컨테이너 빌드 OOM 방지**:
  - `docker-ghcr.yml`과 `release.yml`의 7-아키텍처 CUDA 12.9 샤드 빌드를 4샤드(`ninja -j 2`)에서 6샤드(`ninja -j 1`, `-DVX_NVCC_THREADS=2`)로 전환하고 `scripts/ci_cuda_shard.py`의 `hopper_kernels.cu.o` LPT 가중치를 `950`으로 보정해 16 GB GitHub 러너의 `exit 137` OOM을 방지했습니다.

### 简体中文

- **Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理屋顶线饱和优化（`1× H100 80GB SXM5`，PR `#34`）**：
  - 集成 Q8S 打包 Hopper WGMMA（`hopper_q8s_sm90.cuh`）、Warp 特化 FA3 `D=128`（`WS3`，`583.9 TFLOPS = 91.7%` 重叠上限）及 `gemv_v2`（`2,683 GB/s = 87.5%` Atlas HBM3 读带宽，`lm_head` `96.1%`），`0 B` 溢出并通过 `kcheck 0 failure(s)`。
  - H100 `sparkdash` 实测（`FP16-KV`，`T=0.0`，Best-of-3）：`C=1` 纯 AR `252.83–255.48 tok/s`（无损 Suffix-Spec 最高 `396.50 tok/s`，`E[τ]=1.70`）；纯预填充 `4K 45,308.8` / `16K 34,941.7` / `32K 26,573.3 tok/s`；批处理 `structured_c16` `C=128` 达 **`13,065.27`**（`pure_dec 14,451.03 tok/s`）。
- **FITQ 2.0 `plain8` 条带解包 FP16 cuBLAS Tensor Core 预填充（`#28`）**：
  - 将 `launch_fitq2_plain8_linear`（`R >= 65`、`b_a8 == 128`、`sm_70..sm_120a`、`!exact_mode && !det_mode`）接入复用共享 `Fitq2StripSlab`（零额外显存）的 `fitq2_unpack_plain8_strip_f16_kernel` + cuBLAS FP16 Tensor Core GEMM（`launch_fitq2_plain8_strip_cublas_prefill`）与融合 `inv_rot128` 尾声。消除 FITQ 2.0 `plain8` 矩阵（如 `@freshminty00` 在 CMP 170HX `sm_80` 上剖析反馈的 `Muse-Glimmer-1.5-30B-FITQ2` `layers.39..51.self_attn.o_proj`）的 ALU `dp4a` 瓶颈，并在 `vx dense kcheck --fitq2` 中新增 `M=96/141`（`rot_out=128` `add_to_y=false/true`、`rot_out=1` 及 `det_mode=true`）回归测试。
- **高并发长上下文突发下的 Dense 连续批处理可靠性修复**：
  - 在 `batch_scheduler.{h,cpp}` 中新增感知 Paged KV 容量的准入控制（`paged_kv_admission_allows` / `paged_kv_decode_reserve_blocks`，含 `test_axd_host.cpp` 单元测试），避免长上下文请求超额进入槽位导致中途 HTTP 503 KV 抢占，使超出物理块预算的请求在队列中安全等待（空闲时始终放行队首请求）。
  - 将 `src/dense/server/openai_server.cpp` 的并发连接上限（`kMaxConcurrentClients: 128 → 512`）和监听队列（`32 → 256`）提升，防止高并发突发在进入调度器前被提前拒绝。
- **CI 与容器构建防 OOM 加固**：
  - 将 `docker-ghcr.yml` 和 `release.yml` 的 7 架构 CUDA 12.9 分片编译由 4 分片（`ninja -j 2`）调整为 6 分片（`ninja -j 1`、`-DVX_NVCC_THREADS=2`），并在 `scripts/ci_cuda_shard.py` 中将 `hopper_kernels.cu.o` LPT 权重更新为 `950`，防止 16 GB GitHub Runner 触发 `exit 137` OOM。

### 日本語

- **Hopper `sm_90a` `Qwen3-8B-Q8_0` 物理ルーフライン飽和（`1× H100 80GB SXM5`、PR `#34`）**：
  - Q8S パック Hopper WGMMA（`hopper_q8s_sm90.cuh`）、ワープ特化 FA3 `D=128`（`WS3`、`583.9 TFLOPS = 91.7%` オーバーラップ上限）、および `gemv_v2`（`2,683 GB/s = 87.5%` Atlas HBM3 読出、`lm_head` `96.1%`）を `0 B` スピル・`kcheck 0 failure(s)` で統合しました。
  - H100 `sparkdash` 実測（`FP16-KV`、`T=0.0`、Best-of-3）：`C=1` 純 AR `252.83–255.48 tok/s`（無損失 Suffix-Spec 最大 `396.50 tok/s`、`E[τ]=1.70`）、純プリフィル `4K 45,308.8` / `16K 34,941.7` / `32K 26,573.3 tok/s`、バッチサービング `structured_c16` `C=128` **`13,065.27`**（`pure_dec 14,451.03 tok/s`）。
- **FITQ 2.0 `plain8` ストリップ展開 FP16 cuBLAS Tensor Core プリフィル（`#28`）**：
  - `launch_fitq2_plain8_linear`（`R >= 65`、`b_a8 == 128`、`sm_70..sm_120a`、`!exact_mode && !det_mode`）を共有 `Fitq2StripSlab`（追加 VRAM `0`）上の `fitq2_unpack_plain8_strip_f16_kernel` + cuBLAS FP16 Tensor Core GEMM（`launch_fitq2_plain8_strip_cublas_prefill`）および融合 `inv_rot128` エピローグへルーティングしました。FITQ 2.0 `plain8` 行列（`@freshminty00` 氏の CMP 170HX `sm_80` プロファイリング報告：`Muse-Glimmer-1.5-30B-FITQ2` `layers.39..51.self_attn.o_proj`）の ALU `dp4a` ボトルネックを解消し、`vx dense kcheck --fitq2` に `M=96/141`（`rot_out=128` の `add_to_y=false/true`、`rot_out=1`、および `det_mode=true`）回帰テストを追加しました。
- **高並列長文バースト時の Dense 連続バッチング安定性改善**：
  - `batch_scheduler.{h,cpp}` に Paged KV 残容量認識アドミッション制御（`paged_kv_admission_allows` / `paged_kv_decode_reserve_blocks`、`test_axd_host.cpp` 単体テスト付き）を追加し、物理 Paged KV プールを超える長文同時リクエストが過入場して途中 HTTP 503 プリエンプションを起こさず安全にキュー待機するよう改善しました（アイドル時は先頭リクエストを常に許可）。
  - `src/dense/server/openai_server.cpp` の同時クライアント上限（`kMaxConcurrentClients: 128 → 512`）とリッスンバックログ（`32 → 256`）を拡張し、高並列バーストでスケジューラ到達前に接続が拒否される問題を解消しました。
- **CI およびコンテナビルドの OOM 対策**：
  - `docker-ghcr.yml` と `release.yml` の 7 アーキテクチャ CUDA 12.9 シャードビルドを 4 シャード（`ninja -j 2`）から 6 シャード（`ninja -j 1`、`-DVX_NVCC_THREADS=2`）へ変更し、`scripts/ci_cuda_shard.py` の `hopper_kernels.cu.o` LPT 重みを `950` に更新して 16 GB GitHub Runner での `exit 137` OOM を防止しました。

---

## [1.1.1] - 2026-12-30 — Hopper `sm_90a` Cycle 11b & `2× H200` Full-VRAM Cycle 2, `DeepSeek-V4.1` True Multi-Slot Continuous Batching, `XQ v4.0` / `XQ-KV v2` & Community PRs (`#21`, `#24`)

> Full 4-language release notes & benchmark tables:
> **[RELEASE_NOTES_v1.1.1.md](docs/RELEASE_NOTES_v1.1.1.md)** ([한국어](docs/RELEASE_NOTES_v1.1.1.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.1.1.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.1.1.ja.md)) ·
> **[BENCHMARKS.md](docs/BENCHMARKS.md)** ([한국어](docs/BENCHMARKS.ko.md) · [简体中文](docs/BENCHMARKS.zh-CN.md) · [日本語](docs/BENCHMARKS.ja.md))

### English

- **Hopper `sm_90a` Cycle 11b (`1× H100 80GB SXM5`) & `2× H200 141GB HBM3e NV18` 100% Full-VRAM Cycle 2**:
  - Added native `MXFP8` WGMMA (`VX_HOPPER_MXFP8_WGMMA=1`, `0 B` spills): **`667.0 TFLOPS`** on `1× H100` / **`695.9–700.8 TFLOPS`** on `2× H200` (`4096×5120×5120`).
  - Converged `1× H100` Cycle 11b (`CUPTI dropped=0`): `Muse-30B FITQ 2.0` 4K **`11,951.1 tok/s`** (`7.01×`) / `C=16` `908.65 / 1,036.84`; `Muse-30B NVFP4-SP` 4K **`12,235.0`** (`6.58×`) / `M=1` `127.74` / `C=16` `1,106.24 / 1,248.65`; `Qwen4-35B FITQ` 4K **`23,262.9`** / lossless `DFlash2` EN Struct **`826.59`** (`E[τ]=9.07`, QSA ITS deadlock fix + V2 Q8 GEMV/Q8S HC); `NemoChonk-95B` 16K **`13,254.0`** (`6.75×`) / `MTP` **`373.41`** / `C=16` **`1,252.93`**.
  - Converged `2× H200` 100% HBM3e Cycle 2 (`CUPTI dropped=0`): `NemoChonk-422B MXFP4` (`VX_M5_HOPPER_DENSE_F16=1`, flag-free Auto-DP bypass) 16K **`6,235.8`** / `M=1` `115.33` / `MTP` `166.72` (KO Code `229.33`) / `C=16` RAW **`578.54`** steady / **`642.69`** overlap-dec (`3.81×` vs C1 auto-DP); `DeepSeek-V4.1-Flash VTQ-T3` (`lamport2=0ULP`, `P4B coop4`, auto `pf_super=16384`) 4K/16K/32K **`6,241.0 / 7,920.9 / 8,227.0`** (`+52.3–56.3%`, exact `next=223/685/4693`) / `M=1` **`130.00`** / lossless `DSpark` EN **`320.41`** & KO **`322.38`** (`E[τ]=6.35`).
- **`DeepSeek-V4.1-Flash` (`ds41`) True Multi-Slot Continuous Batching (`M = B` Resident KV up to `16` Slots)**:
  - Implemented strided `[S, ...]` resident per-slot CSA2 KV (`ds41_select_resident_kv_slots`, `VXDS_RESIDENT_KV_SLOTS`), single-pass `forward_decode_batch(M = B)` across 1-GPU / PP / `TP+EP-2` (`lamport2=0ULP`) / `TP+EP-4`, batched Hopper `sm_90a` CSA2 sparse attention (`108–110 regs`, `0 B` spill), default `8` serving slots (`--slots`/`--max-active` up to `16`), O(1) resident mapping with pinned LRU eviction, `dspark_kv_stale` guard, and Codex R1/R2 verified slot-0 prefill recovery isolation + `kv_global_reset_epoch_`.
  - Controlled real-silicon A/B (`4× V100-SXM2`, PP-4, `37.4%` VRAM + CPU AVX2, `VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`, `ctx=4096`, `T=0.0`): `C=1` `30.14` vs legacy serial `C=8` `29.09` (`0.97×`) vs new `M=B` `C=4` **`61.60`** (`2.04×`), `C=8` **`78.45`** (`2.60×` vs `C=1` / `2.70×` vs serial `C=8`), `C=16` **`80.40`** (`2.30×` vs `34.94`), LRU 8-on-4 **`52.80`** (`1.44×`), `DSpark` `C=1 (63.66) → C=4 (61.38) → C=1 (63.54, exact)`; `2× V100` `TP+EP-2` (`lamport2=0ULP`, `13.9%` VRAM) `C=1` `32.27` → `C=8` **`51.01 tok/s`** (`1.58×`). (`2× H200` `M=B` re-measurement pending.)
- **`XQ v4.0` / `XQ-KV v2`, Community PRs (`#21`, `#24`) & CUDA 13 Probing**:
  - Integrated `XQ v4.0` (`#25`), `XQ-KV v2` + `sm_75+` VXQ IMMA prefill + MoE AVX2 INT8 offload (`#26`), `@USSUERNAME` PR `#21` & `#24` (Volta `sm_70` FP16/`Q4_K`/`Q6_K`/`Q8_0` improvements with multi-arch guards), and automatic `nvcc --list-gpu-code` probing for CUDA 12.8/12.9 and CUDA 13.x.

### 한국어

- **Hopper `sm_90a` Cycle 11b (`1× H100 80GB SXM5`) 및 `2× H200 141GB HBM3e NV18` 100% 풀-VRAM Cycle 2**:
  - 네이티브 `MXFP8` WGMMA (`VX_HOPPER_MXFP8_WGMMA=1`, `0 B` 스필): `1× H100` **`667.0 TFLOPS`** / `2× H200` **`695.9–700.8 TFLOPS`** (`4096×5120×5120`).
  - `1× H100` Cycle 11b (`CUPTI dropped=0`): `Muse-30B FITQ 2.0` 4K **`11,951.1 tok/s`** (`7.01×`) / `C=16` `908.65 / 1,036.84`; `Muse-30B NVFP4-SP` 4K **`12,235.0`** (`6.58×`) / `M=1` `127.74` / `C=16` `1,106.24 / 1,248.65`; `Qwen4-35B FITQ` 4K **`23,262.9`** / 무손실 `DFlash2` EN Struct **`826.59`** (`E[τ]=9.07`, QSA ITS 데드락 수정 + V2 Q8 GEMV/Q8S HC); `NemoChonk-95B` 16K **`13,254.0`** (`6.75×`) / `MTP` **`373.41`** / `C=16` **`1,252.93`**.
  - `2× H200` 100% HBM3e Cycle 2 (`CUPTI dropped=0`): `NemoChonk-422B MXFP4` (`VX_M5_HOPPER_DENSE_F16=1`, 무플래그 Auto-DP 우회) 16K **`6,235.8`** / `M=1` `115.33` / `MTP` `166.72` (KO Code `229.33`) / `C=16` RAW **`578.54`** steady / **`642.69`** overlap-dec (C1 자동-DP 대비 `3.81×`); `DeepSeek-V4.1-Flash VTQ-T3` (`lamport2=0ULP`, `P4B coop4`, 자동 `pf_super=16384`) 4K/16K/32K **`6,241.0 / 7,920.9 / 8,227.0`** (`+52.3–56.3%`, 정확 `next=223/685/4693`) / `M=1` **`130.00`** / 무손실 `DSpark` EN **`320.41`** & KO **`322.38`** (`E[τ]=6.35`).
- **`DeepSeek-V4.1-Flash` (`ds41`) 진짜 멀티슬롯 연속 배칭 (`M = B` 상주 KV, 최대 `16`슬롯)**:
  - 스트라이드 `[S, ...]` 슬롯별 상주 CSA2 KV (`ds41_select_resident_kv_slots`, `VXDS_RESIDENT_KV_SLOTS`), 1-GPU / PP / `TP+EP-2` (`lamport2=0ULP`) / `TP+EP-4` 단일 패스 `forward_decode_batch(M = B)`, Hopper `sm_90a` 배치 CSA2 sparse attention (`108–110 regs`, `0 B` 스필), 기본 `8`슬롯 (`--slots`/`--max-active` 최대 `16`), O(1) 상주 매핑 + 핀드 LRU 축출, `dspark_kv_stale` 가드 및 Codex R1/R2 검증 슬롯 0 복구 격리 + `kv_global_reset_epoch_`를 구현했습니다.
  - 실물 GPU 통제 A/B (`4× V100-SXM2`, PP-4, VRAM `37.4%` + CPU AVX2, `VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`, `ctx=4096`, `T=0.0`): `C=1` `30.14` vs 구형 직렬 `C=8` `29.09` (`0.97×`) vs 신규 `M=B` `C=4` **`61.60`** (`2.04×`), `C=8` **`78.45`** (`C=1` 대비 `2.60×` / 직렬 `C=8` 대비 `2.70×`), `C=16` **`80.40`** (`34.94` 대비 `2.30×`), LRU 8-on-4 **`52.80`** (`1.44×`), `DSpark` `C=1 (63.66) → C=4 (61.38) → C=1 (63.54, 완전 일치)`; `2× V100` `TP+EP-2` (`lamport2=0ULP`, VRAM `13.9%`) `C=1` `32.27` → `C=8` **`51.01 tok/s`** (`1.58×`). (`2× H200` `M=B` 재측정은 미실측.)
- **`XQ v4.0` / `XQ-KV v2`, 커뮤니티 PR (`#21`, `#24`) 및 CUDA 13 프로브**:
  - `XQ v4.0` (`#25`), `XQ-KV v2` + `sm_75+` VXQ IMMA 프리필 + MoE AVX2 INT8 오프로드 (`#26`), `@USSUERNAME` PR `#21`·`#24` (Volta `sm_70` FP16/`Q4_K`/`Q6_K`/`Q8_0` 개선 + 멀티아키텍처 가드), CUDA 12.8/12.9 및 CUDA 13.x용 `nvcc --list-gpu-code` 자동 프로브를 통합했습니다.

### 简体中文

- **Hopper `sm_90a` Cycle 11b（`1× H100 80GB SXM5`）与 `2× H200 141GB HBM3e NV18` 100% 全显存 Cycle 2**：
  - 新增原生 `MXFP8` WGMMA（`VX_HOPPER_MXFP8_WGMMA=1`，`0 B` 溢出）：`1× H100` **`667.0 TFLOPS`** / `2× H200` **`695.9–700.8 TFLOPS`**（`4096×5120×5120`）。
  - 完成 `1× H100` Cycle 11b（`CUPTI dropped=0`）：`Muse-30B FITQ 2.0` 4K **`11,951.1 tok/s`**（`7.01×`）/ `C=16` `908.65 / 1,036.84`；`Muse-30B NVFP4-SP` 4K **`12,235.0`**（`6.58×`）/ `M=1` `127.74` / `C=16` `1,106.24 / 1,248.65`；`Qwen4-35B FITQ` 4K **`23,262.9`** / 无损 `DFlash2` EN Struct **`826.59`**（`E[τ]=9.07`，QSA ITS 死锁修复 + V2 Q8 GEMV/Q8S HC）；`NemoChonk-95B` 16K **`13,254.0`**（`6.75×`）/ `MTP` **`373.41`** / `C=16` **`1,252.93`**。
  - 完成 `2× H200` 100% HBM3e Cycle 2（`CUPTI dropped=0`）：`NemoChonk-422B MXFP4`（`VX_M5_HOPPER_DENSE_F16=1`，免参数 Auto-DP 旁路）16K **`6,235.8`** / `M=1` `115.33` / `MTP` `166.72`（KO Code `229.33`）/ `C=16` RAW **`578.54`** steady / **`642.69`** overlap-dec（较 C1 自动 DP 达 `3.81×`）；`DeepSeek-V4.1-Flash VTQ-T3`（`lamport2=0ULP`，`P4B coop4`，自动 `pf_super=16384`）4K/16K/32K **`6,241.0 / 7,920.9 / 8,227.0`**（`+52.3–56.3%`，严格 `next=223/685/4693`）/ `M=1` **`130.00`** / 无损 `DSpark` EN **`320.41`** 与 KO **`322.38`**（`E[τ]=6.35`）。
- **`DeepSeek-V4.1-Flash`（`ds41`）真多槽连续批处理（`M = B` 常驻 KV，最高 `16` 槽）**：
  - 实现按槽跨步 `[S, ...]` 常驻 CSA2 KV（`ds41_select_resident_kv_slots`、`VXDS_RESIDENT_KV_SLOTS`）、覆盖 1-GPU / PP / `TP+EP-2`（`lamport2=0ULP`）/ `TP+EP-4` 的单遍 `forward_decode_batch(M = B)`、Hopper `sm_90a` 批处理 CSA2 稀疏注意力（`108–110 regs`，`0 B` 溢出）、默认 `8` 服务槽（`--slots`/`--max-active` 最高 `16`）、O(1) 常驻映射与固定 LRU 驱逐、`dspark_kv_stale` 保护以及经 Codex R1/R2 验证的 0 号槽恢复隔离 + `kv_global_reset_epoch_`。
  - 真机受控 A/B（`4× V100-SXM2`，PP-4，显存 `37.4%` + CPU AVX2，`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`，`ctx=4096`，`T=0.0`）：`C=1` `30.14` vs 旧串行 `C=8` `29.09`（`0.97×`）vs 新 `M=B` `C=4` **`61.60`**（`2.04×`）、`C=8` **`78.45`**（较 `C=1` `2.60×` / 较旧串行 `C=8` `2.70×`）、`C=16` **`80.40`**（较 `34.94` `2.30×`）、LRU 8-on-4 **`52.80`**（`1.44×`）、`DSpark` `C=1 (63.66) → C=4 (61.38) → C=1 (63.54，完全一致)`；`2× V100` `TP+EP-2`（`lamport2=0ULP`，显存 `13.9%`）`C=1` `32.27` → `C=8` **`51.01 tok/s`**（`1.58×`）。（`2× H200` 真 `M=B` 批处理复测待测。）
- **`XQ v4.0` / `XQ-KV v2`、社区 PR（`#21`、`#24`）与 CUDA 13 探测**：
  - 集成 `XQ v4.0`（`#25`）、`XQ-KV v2` + `sm_75+` VXQ IMMA 预填充 + MoE AVX2 INT8 卸载（`#26`）、`@USSUERNAME` PR `#21` 与 `#24`（Volta `sm_70` FP16/`Q4_K`/`Q6_K`/`Q8_0` 改进及多架构保护），以及面向 CUDA 12.8/12.9 与 CUDA 13.x 的 `nvcc --list-gpu-code` 自动探测。

### 日本語

- **Hopper `sm_90a` Cycle 11b（`1× H100 80GB SXM5`）および `2× H200 141GB HBM3e NV18` 100% フル VRAM Cycle 2**：
  - ネイティブ `MXFP8` WGMMA（`VX_HOPPER_MXFP8_WGMMA=1`、`0 B` スピル）：`1× H100` **`667.0 TFLOPS`** / `2× H200` **`695.9–700.8 TFLOPS`**（`4096×5120×5120`）。
  - `1× H100` Cycle 11b（`CUPTI dropped=0`）：`Muse-30B FITQ 2.0` 4K **`11,951.1 tok/s`**（`7.01×`）/ `C=16` `908.65 / 1,036.84`；`Muse-30B NVFP4-SP` 4K **`12,235.0`**（`6.58×`）/ `M=1` `127.74` / `C=16` `1,106.24 / 1,248.65`；`Qwen4-35B FITQ` 4K **`23,262.9`** / ロスレス `DFlash2` EN Struct **`826.59`**（`E[τ]=9.07`、QSA ITS デッドロック修正 + V2 Q8 GEMV/Q8S HC）；`NemoChonk-95B` 16K **`13,254.0`**（`6.75×`）/ `MTP` **`373.41`** / `C=16` **`1,252.93`**。
  - `2× H200` 100% HBM3e Cycle 2（`CUPTI dropped=0`）：`NemoChonk-422B MXFP4`（`VX_M5_HOPPER_DENSE_F16=1`、フラグ不要 Auto-DP バイパス）16K **`6,235.8`** / `M=1` `115.33` / `MTP` `166.72`（KO Code `229.33`）/ `C=16` RAW **`578.54`** steady / **`642.69`** overlap-dec（C1 自動 DP 比 `3.81×`）；`DeepSeek-V4.1-Flash VTQ-T3`（`lamport2=0ULP`、`P4B coop4`、自動 `pf_super=16384`）4K/16K/32K **`6,241.0 / 7,920.9 / 8,227.0`**（`+52.3–56.3%`、厳密 `next=223/685/4693`）/ `M=1` **`130.00`** / ロスレス `DSpark` EN **`320.41`** & KO **`322.38`**（`E[τ]=6.35`）。
- **`DeepSeek-V4.1-Flash`（`ds41`）真のマルチスロット連続バッチ処理（`M = B` 常駐 KV、最大 `16` スロット）**：
  - ストライド `[S, ...]` スロット別常駐 CSA2 KV（`ds41_select_resident_kv_slots`、`VXDS_RESIDENT_KV_SLOTS`）、1-GPU / PP / `TP+EP-2`（`lamport2=0ULP`）/ `TP+EP-4` 単一パス `forward_decode_batch(M = B)`、Hopper `sm_90a` バッチ CSA2 スパースアテンション（`108–110 regs`、`0 B` スピル）、既定 `8` スロット（`--slots`/`--max-active` 最大 `16`）、O(1) 常駐割当 + ピン留め LRU 退避、`dspark_kv_stale` ガード、および Codex R1/R2 検証済みスロット 0 復旧分離 + `kv_global_reset_epoch_` を実装しました。
  - 実機 GPU 統制 A/B（`4× V100-SXM2`、PP-4、VRAM `37.4%` + CPU AVX2、`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`、`ctx=4096`、`T=0.0`）：`C=1` `30.14` vs 旧直列 `C=8` `29.09`（`0.97×`）vs 新 `M=B` `C=4` **`61.60`**（`2.04×`）、`C=8` **`78.45`**（`C=1` 比 `2.60×` / 旧直列 `C=8` 比 `2.70×`）、`C=16` **`80.40`**（`34.94` 比 `2.30×`）、LRU 8-on-4 **`52.80`**（`1.44×`）、`DSpark` `C=1 (63.66) → C=4 (61.38) → C=1 (63.54、完全一致)`；`2× V100` `TP+EP-2`（`lamport2=0ULP`、VRAM `13.9%`）`C=1` `32.27` → `C=8` **`51.01 tok/s`**（`1.58×`）。（`2× H200` 真 `M=B` バッチ再測定は未計測。）
- **`XQ v4.0` / `XQ-KV v2`、コミュニティ PR（`#21`・`#24`）および CUDA 13 プローブ**：
  - `XQ v4.0`（`#25`）、`XQ-KV v2` + `sm_75+` VXQ IMMA プリフィル + MoE AVX2 INT8 オフロード（`#26`）、`@USSUERNAME` 氏 PR `#21`・`#24`（Volta `sm_70` FP16/`Q4_K`/`Q6_K`/`Q8_0` 改善 + マルチアーキテクチャガード）、CUDA 12.8/12.9・CUDA 13.x 対応 `nvcc --list-gpu-code` 自動プローブを統合しました。

---

## [1.1.0] - 2026-12-27 — Native FITQ 2.0, Hopper `sm_90a` (12-Fork Ecosystem), Silicon Atlas Waves 1–4 & H100 Roofline Convergence

> Full 4-language release notes & benchmark tables:
> **[RELEASE_NOTES_v1.1.0.md](docs/RELEASE_NOTES_v1.1.0.md)** ([한국어](docs/RELEASE_NOTES_v1.1.0.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.1.0.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.1.0.ja.md)) ·
> **[BENCHMARKS.md](docs/BENCHMARKS.md)** ([한국어](docs/BENCHMARKS.ko.md) · [简体中文](docs/BENCHMARKS.zh-CN.md) · [日本語](docs/BENCHMARKS.ja.md))

### English

**CUDAXceed v1.1.0** delivers dedicated **`FITQ 2.0`** quantization across Dense/MoE/AVX2, introduces the native **Hopper (`sm_90a`)** architecture pack with **`HopperXceed`** & **`HopperXceed-Dense`** (**12-fork** ecosystem), ships **40-GPU Silicon Atlas Waves 1–4** (including Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM and 1D TMA Reduce-Add Split-K), adds **Phase 1 Roofline** accelerations and **7 RTX 3090 regression fixes**, and integrates **3 community PRs**.

- **Dedicated `FITQ 2.0` Quantization Engine (`Container v2`, 15 Trellis Codes, Block-128 A8, Dense + MoE + AVX2)**:
  - Added full `FITQ 2.0` codec (`fq0p5..fq6` + `plain8`), Container v2 reader, Dense/TP2/Vision/DFlash-2 and MoE (`qwen4exp`, `ds41`) runtimes, Muse `to=self` reasoning split, and conformance fixtures (`vx-fitq2-conformance-fixture`, `vx-fitq2-moe-fixture`).
  - Roofline-converged across Volta `sm_70` (`0 B` spills across `296` Dense + `119` MoE kernels on `sm_70`/`sm_86`): 1× V100 `Muse-Glimmer-1.5-30B` `M=1` `20.81 → 51.80 tok/s` (`2.49×`, `72.5%` HBM2 roofline, GEMV `89.6%` HBM2), 2× V100 TP2 `31.11 → 74.39 tok/s` (`2.39×`), 1× V100 4K prefill `152.4 → 626.2 tok/s` (`4.11×`), 2× V100 TP2 4K `296.6 → 1,133.3 tok/s` (`3.82×`), `C=2` serve `55.90 / 75.60 tok/s` (`7.62× / 9.00×`), `C=4` `66.48` (`5.13×`), `C=8` `78.65` (`3.75×`), and 64-core EPYC 7452 8-way AVX2 offload (`65.1%` FFN) `0.42 → 9.60 tok/s` (`22.9×` E2E, CPU kernel `33.4×`).
- **Native Hopper (`sm_90a`) Pack, 12-Fork Ecosystem & H100 Cycle 5 Roofline Convergence (`src/arch/hopper/`, `fork/profiles/hopperxceed*.cmake`)**:
  - Added `HopperXceed` (`vx`) and lean `HopperXceed-Dense` (`hxd` + `vx`), expanding deterministic SSOT fan-out to **12 forks** (`6 MoE + 6 Dense`, `12/12` PASS in `tests/test_export_fork.py`) and bumping all 12 profiles + `src/core/version.h` + `CMakeLists.txt` to `1.1.0`.
  - Implemented 3-WG `128×128` Ping-Pong monolithic WGMMA (`FP8`/`INT8`/`FP16`, `STL=0`, zero C7514), dynamic `dlopen` TMA 2D (zero `libcuda.so` link dep), 228 KiB SMEM FA3/MLA, native `W4A8-FP8` (`NVFP4`/`MXFP4` -> E4M3 WGMMA), `FP8 E4M3` KV attention, Grouped `MXFP4` MoE QGMMA (`kBN=128`, fused smooth-tanh clamped `ReLU^2` Down, `amax > 1e-30f` subnormal guard), PDL (`griddepcontrol`), 50 MiB L2 persistence (`VX_HOPPER_*`), and stream-bound strip scratch.
  - Verified on physical 1× H100 80GB HBM3 SXM5 (`CUPTI dropped=0`, `STL=0`, `37/37` CTest `47.02 s`, `0 failure(s)` kchecks): `Muse-30B FITQ 2.0` 4K/16K/32K `9,883.1 / 8,960.1 / 8,095.9 tok/s` (`5.80×/5.35×/4.94×`), `M=1` `125.71`, `C=16` `677.23 / 764.40`; `Muse-30B NVFP4-SP` 4K `10,067.4` (`5.41×`), `M=1` `84.76` (`3.85×`), `C=16` `789.15 / 870.93`; `Qwen4-35B FITQ 3.4bpw` 4K `21,598.8` (`+20.0%`), lossless `DFlash2-B16` EN Struct `671.62` (`E[τ]=9.07`), EN `T=0.7` Code `640.66` (`9.77`), KO Struct `630.33` (`8.47`); `NemoChonk-Nano-95B MXFP4` 4K `9,933.2` (`5.03×`), `T=0.0` `200.64`.
- **40-GPU Silicon Atlas Waves 1–4 (`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`, `vx-silicon-atlas-policy-fixture`, `vx-blackwell-wave4-policy-fixture`)**:
  - Unified runtime silicon telemetry (`l2_bytes`, `optin_smem_bytes`, `<30 us` `acc_f32_halved` dynamic micro-probe, exact HBM/GDDR bandwidth, `B300 Ultra sm_103a`), hardware 1D TMA Reduce-Add Split-K (`sm_90a/100a/103a/120a`, fail-closed deterministic fallback), consumer `sm_120a` unit-scale UE8M0 (`0x7F7F7F7F`) `MXFP8` `2.00×` audit + FP6 `0.50×` boundary gating, and datacenter `sm_100a`/`sm_103a` `tcgen05`/TMEM (`227 KiB` SMEM, 2-WG `LDTM`, UTCCP scale-factor layout, CLC, `2× MUFU.EX2`, PTX ISA 8.7/8.8 guarded Ultra `K=96` FP4).
- **Phase 1 Roofline, 7 RTX 3090 Fixes & 3 Community PRs**:
  - Added native `Gemma4Moe` `sm_70`/`sm_120a` kernels, `SuperChunk-Auto`, CUDA 13 `cudaMemcpyBatchAsync` wrapper, build-time `cuobjdump` kernel stack ratchet (`vx-kernel-stack-ratchet`), lossless 2-bit draft head proxy (`head_proxy.cuh`), fused 32-slice `topk_sliced.cuh`, and offload/serve 5-pack (`vx-phase1-roofline-fixture`), plus 7 surgical RTX 3090 `v1.0.1` regression fixes (`A1–A4`, `B1–B3`) and `Morrowmake/fitq` / `sparkDash` / `VTQ` / `stb` attributions in `THIRD_PARTY_NOTICES.md`.
  - Integrated **`@USSUERNAME`** (`CUDAXceed#16`: Volta `sm_70` Q4_K batched serving parity, TC MMQ/DFlash acceleration, Muse RoPE & top-p partition), **`@whguswka`** (`CUDAXceed#17`: Mistral 5 long-context MoE & DSA split/compaction + MXFP4 super-chunk/TC MoE kernels), and **`@SINANJJ-tech`** (`VoltaXceed#76`: faster `VTQ_T4` CPU experts, safer loading & 512K single-V100 quality).

### 한국어

**CUDAXceed v1.1.0**은 Dense/MoE/AVX2 전역의 전용 **`FITQ 2.0`** 양자화를 정식 탑재하고, 네이티브 **Hopper (`sm_90a`)** 아키텍처 팩과 **`HopperXceed`** · **`HopperXceed-Dense`**(**12-포크** 생태계)를 도입하며, **40-GPU Silicon Atlas Wave 1–4**(Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM 및 1D TMA Reduce-Add Split-K 포함), **Phase 1 루프라인** 가속, **RTX 3090 회귀 7건 수정**, **커뮤니티 PR 3건**을 통합한 마이너 릴리즈입니다.

- **전용 `FITQ 2.0` 양자화 엔진 (`Container v2`, 15-code 트렐리스, Block-128 A8, Dense + MoE + AVX2)**:
  - 완전한 `FITQ 2.0` 코덱(`fq0p5..fq6` + `plain8`), Container v2 리더, Dense/TP2/비전/DFlash-2 및 MoE(`qwen4exp`, `ds41`) 런타임, Muse `to=self` 추론 분리, 적합성 픽스처(`vx-fitq2-conformance-fixture`, `vx-fitq2-moe-fixture`)를 추가했습니다.
  - Volta `sm_70` 물리 루프라인 수렴(`sm_70`/`sm_86` `296` Dense + `119` MoE 커널 `0 B` 스필): 1× V100 `Muse-Glimmer-1.5-30B` `M=1` `20.81 → 51.80 tok/s`(`2.49×`, HBM2 루프라인 `72.5%`, GEMV `89.6%` HBM2), 2× V100 TP2 `31.11 → 74.39 tok/s`(`2.39×`), 1× V100 4K 프리필 `152.4 → 626.2 tok/s`(`4.11×`), 2× V100 TP2 4K `296.6 → 1,133.3 tok/s`(`3.82×`), `C=2` 서빙 `55.90 / 75.60 tok/s`(`7.62× / 9.00×`), `C=4` `66.48`(`5.13×`), `C=8` `78.65`(`3.75×`), 64코어 EPYC 7452 8-way AVX2 오프로드(`65.1%` FFN) `0.42 → 9.60 tok/s`(E2E `22.9×`, CPU 커널 `33.4×`).
- **네이티브 Hopper (`sm_90a`) 팩, 12-포크 생태계 및 H100 Cycle 5 루프라인 수렴 (`src/arch/hopper/`, `fork/profiles/hopperxceed*.cmake`)**:
  - `HopperXceed`(`vx`)와 경량 `HopperXceed-Dense`(`hxd` + `vx`)를 추가해 결정론적 SSOT 팬아웃을 **12개 포크**(`6 MoE + 6 Dense`, `tests/test_export_fork.py` `12/12` 통과)로 확장하고 12개 프로필·`src/core/version.h`·`CMakeLists.txt`를 `1.1.0`으로 상향했습니다.
  - 3-WG `128×128` 핑퐁 모놀리식 WGMMA(`FP8`/`INT8`/`FP16`, `STL=0`, C7514 0건), 동적 `dlopen` TMA 2D(`libcuda.so` 링크 의존성 제로), 228 KiB SMEM FA3/MLA, 네이티브 `W4A8-FP8`(`NVFP4`/`MXFP4` -> E4M3 WGMMA), `FP8 E4M3` KV 어텐션, 그룹 `MXFP4` MoE QGMMA(`kBN=128`, 융합 스무스-tanh 클램프 `ReLU^2` Down, `amax > 1e-30f` 서브노멀 가드), PDL(`griddepcontrol`), 50 MiB L2 영속성(`VX_HOPPER_*`), 스트림 바인딩 스트립 스크래치를 구현했습니다.
  - 실물 1× H100 80GB HBM3 SXM5 검증(`CUPTI dropped=0`, `STL=0`, `37/37` CTest `47.02 s`, kcheck `0 failure(s)`): `Muse-30B FITQ 2.0` 4K/16K/32K `9,883.1 / 8,960.1 / 8,095.9 tok/s`(`5.80×/5.35×/4.94×`), `M=1` `125.71`, `C=16` `677.23 / 764.40`; `Muse-30B NVFP4-SP` 4K `10,067.4`(`5.41×`), `M=1` `84.76`(`3.85×`), `C=16` `789.15 / 870.93`; `Qwen4-35B FITQ 3.4bpw` 4K `21,598.8`(`+20.0%`), 무손실 `DFlash2-B16` EN Struct `671.62`(`E[τ]=9.07`), EN `T=0.7` Code `640.66`(`9.77`), KO Struct `630.33`(`8.47`); `NemoChonk-Nano-95B MXFP4` 4K `9,933.2`(`5.03×`), `T=0.0` `200.64`.
- **40-GPU Silicon Atlas Wave 1–4 (`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`, `vx-silicon-atlas-policy-fixture`, `vx-blackwell-wave4-policy-fixture`)**:
  - 통합 런타임 실리콘 텔레메트리(`l2_bytes`, `optin_smem_bytes`, `<30 us` `acc_f32_halved` 동적 마이크로 프로브, 정밀 HBM/GDDR 대역폭, `B300 Ultra sm_103a`), 하드웨어 1D TMA Reduce-Add Split-K(`sm_90a/100a/103a/120a`, fail-closed 결정론 폴백), 소비자 `sm_120a` 단위 스케일 UE8M0(`0x7F7F7F7F`) `MXFP8` `2.00×` 감사 및 FP6 `0.50×` 경계 게이팅, 데이터센터 `sm_100a`/`sm_103a` `tcgen05`/TMEM(`227 KiB` SMEM, 2-WG `LDTM`, UTCCP 스케일 팩터 레이아웃, CLC, `2× MUFU.EX2`, PTX ISA 8.7/8.8 가드 Ultra `K=96` FP4)을 구현했습니다.
- **Phase 1 루프라인, RTX 3090 회귀 7건 수정 및 커뮤니티 PR 3건**:
  - 네이티브 `Gemma4Moe` `sm_70`/`sm_120a` 커널, `SuperChunk-Auto`, CUDA 13 `cudaMemcpyBatchAsync` 래퍼, 빌드 타임 `cuobjdump` 커널 스택 래칫(`vx-kernel-stack-ratchet`), 무손실 2-bit 드래프트 헤드 프록시(`head_proxy.cuh`), 융합 32-슬라이스 `topk_sliced.cuh`, 오프로드/서빙 5-팩(`vx-phase1-roofline-fixture`), RTX 3090 `v1.0.1` 회귀 7건(`A1–A4`, `B1–B3`) 정밀 수정, `THIRD_PARTY_NOTICES.md`의 `Morrowmake/fitq` / `sparkDash` / `VTQ` / `stb` 고지를 반영했습니다.
  - **`@USSUERNAME`**(`CUDAXceed#16`: Volta `sm_70` Q4_K 배치 서빙 정합성, TC MMQ/DFlash 가속, Muse RoPE 및 top-p 파티션), **`@whguswka`**(`CUDAXceed#17`: Mistral 5 장문 MoE 및 DSA 분할/압축 + MXFP4 슈퍼청크/TC MoE 커널), **`@SINANJJ-tech`**(`VoltaXceed#76`: 고속 `VTQ_T4` CPU 엑스퍼트, 안전 로딩 및 단일 V100 512K 품질 향상)를 통합했습니다.

### 简体中文

**CUDAXceed v1.1.0** 正式在 Dense/MoE/AVX2 全路径交付专用 **`FITQ 2.0`** 量化引擎，推出原生 **Hopper（`sm_90a`）** 架构包与 **`HopperXceed`** / **`HopperXceed-Dense`**（**12 分支**生态），落地 **40-GPU Silicon Atlas Wave 1–4**（含 Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM 与 1D TMA Reduce-Add Split-K），纳入 **Phase 1 屋顶线**加速与 **7 项 RTX 3090 回归修复**，并合入 **3 个社区 PR**。

- **专用 `FITQ 2.0` 量化引擎（`Container v2`、15 格状编码、Block-128 A8、Dense + MoE + AVX2）**：
  - 新增完整 `FITQ 2.0` 编解码器（`fq0p5..fq6` + `plain8`）、Container v2 读取器、Dense/TP2/视觉/DFlash-2 与 MoE（`qwen4exp`、`ds41`）运行时、Muse `to=self` 推理拆分及一致性测试夹具（`vx-fitq2-conformance-fixture`、`vx-fitq2-moe-fixture`）。
  - 在 Volta `sm_70` 完成物理屋顶线收敛（`sm_70`/`sm_86` `296` Dense + `119` MoE 内核 `0 B` 溢出）：1× V100 `Muse-Glimmer-1.5-30B` `M=1` `20.81 → 51.80 tok/s`（`2.49×`，HBM2 屋顶线 `72.5%`，GEMV `89.6%` HBM2）、2× V100 TP2 `31.11 → 74.39 tok/s`（`2.39×`）、1× V100 4K 预填充 `152.4 → 626.2 tok/s`（`4.11×`）、2× V100 TP2 4K `296.6 → 1,133.3 tok/s`（`3.82×`）、`C=2` 服务 `55.90 / 75.60 tok/s`（`7.62× / 9.00×`）、`C=4` `66.48`（`5.13×`）、`C=8` `78.65`（`3.75×`）及 64 核 EPYC 7452 8 路 AVX2 卸载（`65.1%` FFN）`0.42 → 9.60 tok/s`（端到端 `22.9×`，CPU 内核 `33.4×`）。
- **原生 Hopper（`sm_90a`）包、12 分支生态与 H100 Cycle 5 屋顶线收敛（`src/arch/hopper/`、`fork/profiles/hopperxceed*.cmake`）**：
  - 新增 `HopperXceed`（`vx`）与精简 `HopperXceed-Dense`（`hxd` + `vx`），将确定性 SSOT 导出扩展至 **12 个分支**（`6 MoE + 6 Dense`，`tests/test_export_fork.py` `12/12` 通过），并将全部 12 份配置、`src/core/version.h` 与 `CMakeLists.txt` 升级至 `1.1.0`。
  - 实现 3-WG `128×128` 乒乓单体 WGMMA（`FP8`/`INT8`/`FP16`，`STL=0`，零 C7514）、动态 `dlopen` TMA 2D（零 `libcuda.so` 链接依赖）、228 KiB SMEM FA3/MLA、原生 `W4A8-FP8`（`NVFP4`/`MXFP4` -> E4M3 WGMMA）、`FP8 E4M3` KV 注意力、分组 `MXFP4` MoE QGMMA（`kBN=128`，融合平滑 tanh 截断 `ReLU^2` Down，`amax > 1e-30f` 次正规数保护）、PDL（`griddepcontrol`）、50 MiB L2 驻留（`VX_HOPPER_*`）与流绑定条带暂存。
  - 在真机 1× H100 80GB HBM3 SXM5 完成验证（`CUPTI dropped=0`、`STL=0`、`37/37` CTest `47.02 s`、kcheck `0 failure(s)`）：`Muse-30B FITQ 2.0` 4K/16K/32K `9,883.1 / 8,960.1 / 8,095.9 tok/s`（`5.80×/5.35×/4.94×`），`M=1` `125.71`，`C=16` `677.23 / 764.40`；`Muse-30B NVFP4-SP` 4K `10,067.4`（`5.41×`），`M=1` `84.76`（`3.85×`），`C=16` `789.15 / 870.93`；`Qwen4-35B FITQ 3.4bpw` 4K `21,598.8`（`+20.0%`），无损 `DFlash2-B16` EN Struct `671.62`（`E[τ]=9.07`）、EN `T=0.7` Code `640.66`（`9.77`）、KO Struct `630.33`（`8.47`）；`NemoChonk-Nano-95B MXFP4` 4K `9,933.2`（`5.03×`），`T=0.0` `200.64`。
- **40-GPU Silicon Atlas Wave 1–4（`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`、`vx-silicon-atlas-policy-fixture`、`vx-blackwell-wave4-policy-fixture`）**：
  - 统一运行时硅片遥测（`l2_bytes`、`optin_smem_bytes`、`<30 us` `acc_f32_halved` 动态微探针、精确 HBM/GDDR 带宽、`B300 Ultra sm_103a`）、硬件 1D TMA Reduce-Add Split-K（`sm_90a/100a/103a/120a`，fail-closed 确定性回退）、消费级 `sm_120a` 单位缩放 UE8M0（`0x7F7F7F7F`）`MXFP8` `2.00×` 审计与 FP6 `0.50×` 边界门控，以及数据中心 `sm_100a`/`sm_103a` `tcgen05`/TMEM（`227 KiB` SMEM、2-WG `LDTM`、UTCCP 缩放因子布局、CLC、`2× MUFU.EX2`、受 PTX ISA 8.7/8.8 保护的 Ultra `K=96` FP4）。
- **Phase 1 屋顶线、7 项 RTX 3090 修复与 3 个社区 PR**：
  - 新增原生 `Gemma4Moe` `sm_70`/`sm_120a` 内核、`SuperChunk-Auto`、CUDA 13 `cudaMemcpyBatchAsync` 封装、构建期 `cuobjdump` 内核栈棘轮（`vx-kernel-stack-ratchet`）、无损 2-bit 草稿头代理（`head_proxy.cuh`）、融合 32 切片 `topk_sliced.cuh` 与卸载/服务五件套（`vx-phase1-roofline-fixture`），完成 7 项 RTX 3090 `v1.0.1` 回归修复（`A1–A4`、`B1–B3`），并在 `THIRD_PARTY_NOTICES.md` 补充 `Morrowmake/fitq` / `sparkDash` / `VTQ` / `stb` 归属声明。
  - 合入 **`@USSUERNAME`**（`CUDAXceed#16`：Volta `sm_70` Q4_K 批处理服务一致性、TC MMQ/DFlash 加速、Muse RoPE 与 top-p 分区）、**`@whguswka`**（`CUDAXceed#17`：Mistral 5 长上下文 MoE 与 DSA 拆分/压缩 + MXFP4 超级分块/TC MoE 内核）与 **`@SINANJJ-tech`**（`VoltaXceed#76`：更快的 `VTQ_T4` CPU 专家、更安全的加载与单卡 V100 512K 质量提升）。

### 日本語

**CUDAXceed v1.1.0** は、Dense/MoE/AVX2 全域向けの専用 **`FITQ 2.0`** 量子化エンジンを正式搭載し、ネイティブ **Hopper（`sm_90a`）** アーキテクチャパックと **`HopperXceed`** / **`HopperXceed-Dense`**（**12 フォーク**エコシステム）を導入するとともに、**40-GPU Silicon Atlas Wave 1–4**（Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM および 1D TMA Reduce-Add Split-K を含む）、**Phase 1 ルーフライン**高速化、**RTX 3090 リグレッション 7 件修正**、**コミュニティ PR 3 件**を統合したマイナーリリースです。

- **専用 `FITQ 2.0` 量子化エンジン（`Container v2`、15 トレリスコード、Block-128 A8、Dense + MoE + AVX2）**：
  - 完全な `FITQ 2.0` コーデック（`fq0p5..fq6` + `plain8`）、Container v2 リーダー、Dense/TP2/Vision/DFlash-2・MoE（`qwen4exp`、`ds41`）ランタイム、Muse `to=self` 推論分離、および適合性フィクスチャ（`vx-fitq2-conformance-fixture`、`vx-fitq2-moe-fixture`）を追加。
  - Volta `sm_70` 物理ルーフライン収束（`sm_70`/`sm_86` `296` Dense + `119` MoE カーネル `0 B` スピル）：1× V100 `Muse-Glimmer-1.5-30B` `M=1` `20.81 → 51.80 tok/s`（`2.49×`、HBM2 ルーフライン `72.5%`、GEMV `89.6%` HBM2）、2× V100 TP2 `31.11 → 74.39 tok/s`（`2.39×`）、1× V100 4K プリフィル `152.4 → 626.2 tok/s`（`4.11×`）、2× V100 TP2 4K `296.6 → 1,133.3 tok/s`（`3.82×`）、`C=2` サービング `55.90 / 75.60 tok/s`（`7.62× / 9.00×`）、`C=4` `66.48`（`5.13×`）、`C=8` `78.65`（`3.75×`）、64 コア EPYC 7452 8-way AVX2 オフロード（`65.1%` FFN）`0.42 → 9.60 tok/s`（E2E `22.9×`、CPU カーネル `33.4×`）。
- **ネイティブ Hopper（`sm_90a`）パック・12 フォーク構成・H100 Cycle 5 ルーフライン収束（`src/arch/hopper/`、`fork/profiles/hopperxceed*.cmake`）**：
  - `HopperXceed`（`vx`）と軽量 `HopperXceed-Dense`（`hxd` + `vx`）を追加し、決定論的 SSOT ファンアウトを **12 フォーク**（`6 MoE + 6 Dense`、`tests/test_export_fork.py` `12/12` 合格）へ拡張、全 12 プロファイル・`src/core/version.h`・`CMakeLists.txt` を `1.1.0` に更新。
  - 3-WG `128×128` ピンポン単一 WGMMA（`FP8`/`INT8`/`FP16`、`STL=0`、C7514 ゼロ）、動的 `dlopen` TMA 2D（`libcuda.so` リンク依存ゼロ）、228 KiB SMEM FA3/MLA、ネイティブ `W4A8-FP8`（`NVFP4`/`MXFP4` -> E4M3 WGMMA）、`FP8 E4M3` KV アテンション、グループ化 `MXFP4` MoE QGMMA（`kBN=128`、融合スムーズ tanh クランプ `ReLU^2` Down、`amax > 1e-30f` 非正規化数ガード）、PDL（`griddepcontrol`）、50 MiB L2 常駐（`VX_HOPPER_*`）、およびストリーム結合ストリップスクラッチを実装。
  - 実機 1× H100 80GB HBM3 SXM5 検証済み（`CUPTI dropped=0`、`STL=0`、`37/37` CTest `47.02 s`、kcheck `0 failure(s)`）：`Muse-30B FITQ 2.0` 4K/16K/32K `9,883.1 / 8,960.1 / 8,095.9 tok/s`（`5.80×/5.35×/4.94×`）、`M=1` `125.71`、`C=16` `677.23 / 764.40`；`Muse-30B NVFP4-SP` 4K `10,067.4`（`5.41×`）、`M=1` `84.76`（`3.85×`）、`C=16` `789.15 / 870.93`；`Qwen4-35B FITQ 3.4bpw` 4K `21,598.8`（`+20.0%`）、ロスレス `DFlash2-B16` EN Struct `671.62`（`E[τ]=9.07`）、EN `T=0.7` Code `640.66`（`9.77`）、KO Struct `630.33`（`8.47`）；`NemoChonk-Nano-95B MXFP4` 4K `9,933.2`（`5.03×`）、`T=0.0` `200.64`。
- **40-GPU Silicon Atlas Wave 1–4（`src/arch/blackwell/bw_{tma_reduce,datacenter_policy,tcgen05_sm100}.*`、`vx-silicon-atlas-policy-fixture`、`vx-blackwell-wave4-policy-fixture`）**：
  - 統合ランタイムシリコンテレメトリ（`l2_bytes`、`optin_smem_bytes`、`<30 us` `acc_f32_halved` 動的マイクロプローブ、正確な HBM/GDDR 帯域、`B300 Ultra sm_103a`）、ハードウェア 1D TMA Reduce-Add Split-K（`sm_90a/100a/103a/120a`、fail-closed 決定論フォールバック）、コンシューマ `sm_120a` 単位スケール UE8M0（`0x7F7F7F7F`）`MXFP8` `2.00×` 監査 + FP6 `0.50×` 境界ゲート、およびデータセンター `sm_100a`/`sm_103a` `tcgen05`/TMEM（`227 KiB` SMEM、2-WG `LDTM`、UTCCP スケールファクタ配置、CLC、`2× MUFU.EX2`、PTX ISA 8.7/8.8 ガード付き Ultra `K=96` FP4）を実装。
- **Phase 1 ルーフライン・RTX 3090 7 件修正・コミュニティ PR 3 件**：
  - ネイティブ `Gemma4Moe` `sm_70`/`sm_120a` カーネル、`SuperChunk-Auto`、CUDA 13 `cudaMemcpyBatchAsync` ラッパー、ビルド時 `cuobjdump` カーネルスタックラチェット（`vx-kernel-stack-ratchet`）、ロスレス 2-bit ドラフトヘッドプロキシ（`head_proxy.cuh`）、融合 32 スライス `topk_sliced.cuh`、オフロード／サービング 5 パック（`vx-phase1-roofline-fixture`）、RTX 3090 `v1.0.1` リグレッション 7 件修正（`A1–A4`、`B1–B3`）、および `THIRD_PARTY_NOTICES.md` の `Morrowmake/fitq` / `sparkDash` / `VTQ` / `stb` 帰属表記を追加。
  - **`@USSUERNAME`**（`CUDAXceed#16`：Volta `sm_70` Q4_K バッチサービング整合性、TC MMQ/DFlash 高速化、Muse RoPE・top-p パーティション）、**`@whguswka`**（`CUDAXceed#17`：Mistral 5 長文 MoE・DSA 分割／圧縮 + MXFP4 スーパーチャンク／TC MoE カーネル）、**`@SINANJJ-tech`**（`VoltaXceed#76`：高速 `VTQ_T4` CPU エキスパート、安全ロードおよび単一 V100 512K 品質改善）を統合。

---

## [1.0.1] - 2026-12-26 — All-In-One 7-Arch Linux CUDA Tarball, Community GGUF Kernels & Agentic Serving Hardening

> Full 4-language release notes:
> **[RELEASE_NOTES_v1.0.1.md](docs/RELEASE_NOTES_v1.0.1.md)** ([한국어](docs/RELEASE_NOTES_v1.0.1.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.0.1.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.0.1.ja.md))

### English

**CUDAXceed v1.0.1** is a coordinated ecosystem patch release across `CUDAXceed` and all **10 specialized derivative repositories** (`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, and all five lean `*-Dense` forks).

- **Single All-In-One 7-Arch Portable Linux CUDA Tarball (`499.99 MiB << 2 GiB`) & Release DX**:
  - **Multicall `vx` + Fatbin Compression (`VX_MULTICALL=ON` on Unix, `VX_CUDA_FATBIN_COMPRESS=ON`, `src/cli/multicall.h`, `CMakeLists.txt`, `scripts/export_fork.py`)**: Consolidated `vx-serve`, `vx-spec`, `vx-tier`, and `vx-prefill` into one `bin/vx` (`545.55 MiB` across 7 SMs) with 2-byte relative symlinks `-> vx` and `--compress-mode=size` (CUDA `>= 12.9`; `-Xfatbin=-compress-all` on older CUDA), eliminating 5× fatbin duplication (Windows keeps standalone `.exe` targets with `VX_MULTICALL=OFF` while compiling `VX_MULTICALL_EMBED=1` under MSVC `/W4 /WX`, compressed `vx.exe` = `101.03 MiB`; `CX_MODEL_SCOPE=dense` forks unaffected).
  - **All-In-One Linux Packaging & 4-Shard Parallel CI (`.github/workflows/release.yml`, `scripts/ci_cuda_shard.py`, `scripts/install.sh`)**: Replaced Linux 4-pack split with ONE 7-arch tarball `cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz` (`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`, `499.99 MiB`, `glibc <= 2.35`, static `libstdc++`) for out-of-the-box heterogeneous multi-GPU setups, built via deterministic 4-shard `.cu.o` compilation (`0` CUDA rebuilds) feeding a single link/CTest/package job; Windows CI retains the 4-pack + host `.zip` matrix (`--compress-mode=size`, `<2 GiB` each); `scripts/install.sh` preserves symlinks via `readlink` + `ln -snf` with `--`-guarded `grep` across all 11 repos.
  - **CLI, `vx pull` & Auto-Discovery**: Added centralized `src/core/version.h` (`1.0.1`) and bumped all 10 `fork/profiles/*.cmake`; unified 4/5/6-digit split GGUF regex + fail-closed `1..N` checks in `scripts/vx_pull.py` & `bundle_hub.cpp`; canonicalized CLI aliases before `--config` merge (`src/serve/cli.cpp`); normalized `--kv`/`--kv-mode` (`int4`, `i4`, `kv_fp16`, `kv_int8`, `kv_q4`, `f32`, `k32`) before Dense delegation; added shared `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()` checking `is_dflash_safetensors_dir()` before GGUF open across `run`/`serve`/`chat`/`bench-serve`; included the 4-language 147-checkpoint HF catalog (`a6e40e4`) and single-V100 `Mistral 5` long-context offload speedup (`34196a9`).
- **Server, Coding Agents & WebUI Hardening (incl. 9/9 Codex R1 Verified P1 Closures)**:
  - Hardened OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), and Ollama (`/api/chat`, `/api/generate`) with `context_length_exceeded` error codes, strict Qwen4 Jinja `reasoning_effort` normalization (`"none" -> "off"`, `"medium" -> "high"`, `enable_thinking` conflict resolution), fail-closed non-loopback auth (`--api-key` / `VX_API_KEY` or explicit `--allow-unauthenticated`), clean `SIGINT`/`SIGTERM` shutdown (`rc=0`) with active Keep-Alive sockets, and UTF-8 safe truncation (`0 \ufffd`).
  - Decoupled all 5 Dense SSE paths onto per-request `BoundedStreamQueue` (`kSendTimeoutMs = 30000` in `src/dense/server/openai_server.{h,cpp}`), fixed Gemma 4 `continue_final == true` `Gemma4OutputStreamParser` content-state init, clamped per-slot DFlash `step_adv` in `batch_scheduler.{h,cpp}` to prevent false `503 kv_pool_exhausted`, and published `kv_total_pages`/`kv_free_pages` on the scheduler thread into mutex-protected `SchedStats` for lock-safe `Api::health()` (`tests/serve_protocol_fixture.cpp`: `3,262` checks).
- **Community GGUF Kernels, Loader, Windows & Multi-GPU Stability**:
  - Vectorized fast GEMVs for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, and `Q4_0` (`0 B` spills across all 6 archs; `196/196` Fast-GEMV + `30/30` Suite 7a PASS); Gemma 3 scalar `attention.sliding_window_pattern`; multi-shard GGUF diagnostics; `can_use_gguf_tp()` + PP fallback; `probe_live_pair_link()` heterogeneous BAR1 P2P safety; Windows `fopen_utf8` + VT100 Unicode + `VirtualUnlock` + WDDM 2s TDR queue flush + `ram_probe()` host RAM preflight for DS4.1/HY4/Dense.
- **Integrated Community PRs (7 Merged PRs from 4 Contributors)**:
  - **`@bsc00111130-droid`** (`CUDAXceed#13`, `8f21922` / `a08f9c2`), **`@ALLOC20`** (`VoltaXceed-Dense#13`, `e440905b`, resolving `#12`), **`@SINANJJ-tech`** (`CUDAXceed#12`, `d5f5515`), and **`@USSUERNAME`** (`CUDAXceed#10` `b357f1b` / `65e5faf`, `#11` `29f0705` / `e2fc31a`, `#14` `b6b773d`, & `#15` `b55c3cd`).
- **Verified Dual-Platform Matrix & Roadmap**:
  - Linux host-only (`157/157` targets, `31/31` CTest) + 7-arch CUDA 12.9 (`242/242` targets, `31/31` CTest, `499.99 MiB` tarball, `0` spills on `sm_70` FlashSpec/AllReduce, live V100 `0 failure(s)`, dual-V100 TP=2 `Qwen3-8B` PIX `78.31` / NV2 `114.24 tok/s`, dual-V100 NV2 + DFlash-2 + Vision-27L `64.47 tok/s` `E[τ]=2.14`, V100 MoE `reasoning_effort` HTTP 200 + `SIGINT` `rc=0`, Dense soak `11/11` PASS) and Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`242/242` steps, `vx.exe` `101.03 MiB`, `30/30` CTest, live RTX 3060 `0 failure(s)`, Korean UTF-8 `fopen_utf8` PASS, non-loopback fail-closed PASS, PowerShell AST `0` errors). Codex PR Review Gate v2.1 (`gpt-6.3-astra`, 3 bounded rounds: R1 `9/9` P1, R2 `4/4` P1, R3 clean session `1` P0 + `7` P1 + `2` P2 closed) + final dual-platform build/CTest & line-by-line Self-Audit **`P0=0 / P1=0`**. Dedicated **`FITQ 2.0`** remains scheduled for **`v1.1`**.

### 한국어

**CUDAXceed v1.0.1**은 `CUDAXceed`와 **10개 특화 파생 저장소 전체**(`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` 및 5개 경량 `*-Dense` 포크)를 함께 갱신하는 첫 생태계 통합 패치 릴리즈입니다.

- **단일 올인원 7-아키텍처 포터블 Linux CUDA 타볼 (`499.99 MiB << 2 GiB`) 및 릴리즈 DX**:
  - **멀티콜 `vx` + Fatbin 압축 (`VX_MULTICALL=ON` Unix, `VX_CUDA_FATBIN_COMPRESS=ON`, `src/cli/multicall.h`, `CMakeLists.txt`, `scripts/export_fork.py`)**: `vx-serve`, `vx-spec`, `vx-tier`, `vx-prefill`을 단일 `bin/vx`(7-SM `545.55 MiB`) + 2바이트 상대 심볼릭 링크 `-> vx`로 통합하고 `--compress-mode=size`(CUDA `>= 12.9`, 구버전 `-Xfatbin=-compress-all`)를 적용해 5× fatbin 중복을 제거했습니다(Windows는 독립 `.exe` `VX_MULTICALL=OFF` 유지 및 MSVC `/W4 /WX` 아래 `VX_MULTICALL_EMBED=1` 컴파일, 압축 `vx.exe` `101.03 MiB`; `CX_MODEL_SCOPE=dense` 포크 무영향).
  - **올인원 Linux 패키징 및 4-샤드 병렬 CI (`.github/workflows/release.yml`, `scripts/ci_cuda_shard.py`, `scripts/install.sh`)**: Linux 4-팩 분할을 단일 7-아키텍처 타볼 `cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`(`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`, `499.99 MiB`, `glibc <= 2.35`, 정적 `libstdc++`)로 대체해 이종 멀티-GPU 구성을 즉시 지원하며, 결정론적 4-샤드 `.cu.o` 병렬 컴파일(CUDA 재빌드 `0`회)로 단일 링크/CTest/패키징 잡을 구동합니다. Windows CI는 4-팩 + 호스트 `.zip` 매트릭스(`--compress-mode=size`, 각 `<2 GiB`)를 유지하고, `scripts/install.sh`는 `readlink` + `ln -snf` 심볼릭 링크 보존 및 전 11개 저장소 `--` 가드 `grep`을 적용했습니다.
  - **CLI, `vx pull` 및 자동 탐색**: 통합 `src/core/version.h`(`1.0.1`)와 10개 `fork/profiles/*.cmake` 상향; `scripts/vx_pull.py` · `bundle_hub.cpp`의 4/5/6자리 분할 GGUF 정규식 통합 + fail-closed `1..N` 검증; `--config` 병합 전 CLI 별칭 정규화(`src/serve/cli.cpp`); Dense 위임 전 `--kv`/`--kv-mode`(`int4`, `i4`, `kv_fp16`, `kv_int8`, `kv_q4`, `f32`, `k32`) 정규화; `run`/`serve`/`chat`/`bench-serve` 전반에서 GGUF 오픈 전 `is_dflash_safetensors_dir()`를 확인하는 공용 `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()`; 4개국어 147종 HF 카탈로그(`a6e40e4`) 및 단일 V100 `Mistral 5` 장문 오프로드 가속(`34196a9`)을 반영했습니다.
- **서버, 코딩 에이전트 및 WebUI 하드닝 (Codex R1 검증된 P1 9/9건 종결 포함)**:
  - OpenAI(`/v1/chat/completions`, `/v1/responses`), Anthropic(`/v1/messages`), Ollama(`/api/chat`, `/api/generate`)의 `context_length_exceeded` 오류 코드, 엄격 Qwen4 Jinja `reasoning_effort` 정규화(`"none" -> "off"`, `"medium" -> "high"`, `enable_thinking` 충돌 해소), 비루프백 fail-closed 인증(`--api-key` / `VX_API_KEY` 또는 명시적 `--allow-unauthenticated`), 활성 Keep-Alive 소켓에서의 정상 `SIGINT`/`SIGTERM` 종료(`rc=0`), UTF-8 안전 절단(`0 \ufffd`)을 완료했습니다.
  - Dense SSE 5개 경로 전체를 요청별 `BoundedStreamQueue`(`src/dense/server/openai_server.{h,cpp}`, `kSendTimeoutMs = 30000`)로 분리했고, Gemma 4 `continue_final == true` `Gemma4OutputStreamParser` 본문 상태 시작 수정, `batch_scheduler.{h,cpp}` 슬롯별 DFlash `step_adv` 클램프(허위 `503 kv_pool_exhausted` 방지), 스케줄러 스레드에서 뮤텍스 보호 `SchedStats`로 `kv_total_pages`/`kv_free_pages`를 게시하는 락-안전 `Api::health()`를 적용했습니다(`tests/serve_protocol_fixture.cpp`: `3,262`건).
- **커뮤니티 GGUF 커널, 로더, Windows 및 멀티-GPU 안정성**:
  - `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `Q4_0` 벡터화 고속 GEMV(전 6개 아키텍처 `0 B` 스필; `196/196` Fast-GEMV + `30/30` Suite 7a 통과), Gemma 3 스칼라 `attention.sliding_window_pattern`, 멀티 샤드 GGUF 진단, `can_use_gguf_tp()` + PP 폴백, `probe_live_pair_link()` 이종 BAR1 P2P 안전성, Windows `fopen_utf8` + VT100 유니코드 + `VirtualUnlock` + WDDM 2초 TDR 큐 플러시 + DS4.1/HY4/Dense `ram_probe()` 호스트 RAM 사전 점검을 반영했습니다.
- **병합된 커뮤니티 PR (기여자 4명, 7건 병합)**:
  - **`@bsc00111130-droid`**(`CUDAXceed#13`, `8f21922` / `a08f9c2`), **`@ALLOC20`**(`VoltaXceed-Dense#13`, `e440905b`, `#12` 해결), **`@SINANJJ-tech`**(`CUDAXceed#12`, `d5f5515`), **`@USSUERNAME`**(`CUDAXceed#10` `b357f1b` / `65e5faf`, `#11` `29f0705` / `e2fc31a`, `#14` `b6b773d`, `#15` `b55c3cd`).
- **듀얼 플랫폼 검증 매트릭스 및 로드맵**:
  - Linux 호스트 전용(`157/157` 타깃, `31/31` CTest) + 7-아키텍처 CUDA 12.9(`242/242` 타깃, `31/31` CTest, `499.99 MiB` 타볼, `sm_70` FlashSpec/AllReduce `0 B` 스필, 실장비 V100 `0 failure(s)`, 듀얼 V100 TP=2 `Qwen3-8B` PIX `78.31` / NV2 `114.24 tok/s`, 듀얼 V100 NV2 + DFlash-2 + Vision-27L `64.47 tok/s` `E[τ]=2.14`, V100 MoE `reasoning_effort` HTTP 200 + `SIGINT` `rc=0`, Dense 소크 `11/11` PASS) 및 Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9(`242/242` 스텝, `vx.exe` `101.03 MiB`, `30/30` CTest, 실장비 RTX 3060 `0 failure(s)`, 한글 UTF-8 `fopen_utf8` PASS, 비루프백 fail-closed PASS, PowerShell AST `0` 오류)를 검증했습니다. Codex PR 리뷰 게이트 v2.1 (`gpt-6.3-astra`, 3라운드 상한: R1 `9/9` P1, R2 `4/4` P1, R3 클린 세션 `1` P0 + `7` P1 + `2` P2 종결) + 최종 듀얼 플랫폼 빌드/CTest 및 라인별 자가검수 **`P0=0 / P1=0`**. 전용 **`FITQ 2.0`**은 예정대로 **`v1.1`**에 반영됩니다.

### 简体中文

**CUDAXceed v1.0.1** 是覆盖 `CUDAXceed` 与全部 **10 个特化派生仓库**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed` 以及 5 个精简 `*-Dense` 分支）的首个生态协同补丁版本。

- **单一全架构 7-SM 便携式 Linux CUDA 发行包（`499.99 MiB << 2 GiB`）与发行体验**：
  - **多入口 `vx` + Fatbin 压缩（Unix `VX_MULTICALL=ON`、`VX_CUDA_FATBIN_COMPRESS=ON`、`src/cli/multicall.h`、`CMakeLists.txt`、`scripts/export_fork.py`）**：将 `vx-serve`、`vx-spec`、`vx-tier`、`vx-prefill` 整合进单一 `bin/vx`（7-SM `545.55 MiB`）与 2 字节相对符号链接 `-> vx`，并启用 `--compress-mode=size`（CUDA `>= 12.9`，旧版 `-Xfatbin=-compress-all`），消除 5× fatbin 重复体积（Windows 保留独立 `.exe` `VX_MULTICALL=OFF` 并在 MSVC `/W4 /WX` 下编译 `VX_MULTICALL_EMBED=1`，压缩 `vx.exe` `101.03 MiB`；`CX_MODEL_SCOPE=dense` 分支不受影响）。
  - **Linux 全架构单包与 4 分片并行 CI（`.github/workflows/release.yml`、`scripts/ci_cuda_shard.py`、`scripts/install.sh`）**：以单一 7-SM 发行包 `cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`（`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`，`499.99 MiB`，`glibc <= 2.35`，静态 `libstdc++`）取代 Linux 四分包，开箱支持异构多 GPU，并通过确定性 4 分片 `.cu.o` 编译（`0` 次 CUDA 重建）汇聚至单一链接/CTest/打包作业；Windows CI 延续四分包 + 纯主机 `.zip` 矩阵（`--compress-mode=size`，每包 `<2 GiB`）；`scripts/install.sh` 通过 `readlink` + `ln -snf` 保留符号链接并为全部 11 个仓库的 `grep` 增加 `--` 保护。
  - **CLI、`vx pull` 与自动发现**：引入统一 `src/core/version.h`（`1.0.1`）并升级全部 10 个 `fork/profiles/*.cmake`；在 `scripts/vx_pull.py` 与 `bundle_hub.cpp` 中统一 4/5/6 位分片 GGUF 位数匹配正则 + fail-closed `1..N` 完整性校验；在 `--config` 合并前规范化 CLI 别名（`src/serve/cli.cpp`）；在 Dense 委派前归一化 `--kv`/`--kv-mode`（`int4`、`i4`、`kv_fp16`、`kv_int8`、`kv_q4`、`f32`、`k32`）；在 `run`/`serve`/`chat`/`bench-serve` 中复用 `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()` 先行检查 `is_dflash_safetensors_dir()`；纳入四语 147 检查点 HF 目录（`a6e40e4`）与单卡 V100 `Mistral 5` 长上下文卸载提速（`34196a9`）。
- **服务器、编程智能体与 WebUI 加固（含 Codex R1 9/9 已核实 P1 闭环）**：
  - 加固 OpenAI（`/v1/chat/completions`、`/v1/responses`）、Anthropic（`/v1/messages`）与 Ollama（`/api/chat`、`/api/generate`）并返回 `context_length_exceeded` 错误码，实现严格 Qwen4 Jinja `reasoning_effort` 归一化（`"none" -> "off"`、`"medium" -> "high"`、`enable_thinking` 冲突消除）、非回环 fail-closed 鉴权（`--api-key` / `VX_API_KEY` 或显式 `--allow-unauthenticated`）、活跃 Keep-Alive 连接下 `SIGINT`/`SIGTERM` 干净退出（`rc=0`）以及 UTF-8 安全截断（`0 \ufffd`）。
  - 将全部 5 条 Dense SSE 路径解耦至每请求 `BoundedStreamQueue`（`src/dense/server/openai_server.{h,cpp}`，`kSendTimeoutMs = 30000`），修复 Gemma 4 `continue_final == true` 时 `Gemma4OutputStreamParser` 正文状态初始化，在 `batch_scheduler.{h,cpp}` 中对每槽位 DFlash `step_adv` 做上界夹紧防止误报 `503 kv_pool_exhausted`，并在调度线程向互斥保护 `SchedStats` 发布 `kv_total_pages`/`kv_free_pages` 实现锁安全 `Api::health()`（`tests/serve_protocol_fixture.cpp`：`3,262` 项校验）。
- **社区 GGUF 内核、加载器、Windows 与多 GPU 稳定性**：
  - 为 `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0` 实现向量化高速 GEMV（全 6 代架构 `0 B` 溢出；`196/196` Fast-GEMV + `30/30` Suite 7a 通过）、Gemma 3 标量 `attention.sliding_window_pattern`、多分片 GGUF 诊断、`can_use_gguf_tp()` + PP 回退、`probe_live_pair_link()` 异构 BAR1 P2P 安全、Windows `fopen_utf8` + VT100 Unicode + `VirtualUnlock` + WDDM 2 秒 TDR 队列刷新 + DS4.1/HY4/Dense `ram_probe()` 主机内存预检。
- **已合入的社区 PR（4 位贡献者，7 个 PR）**：
  - **`@bsc00111130-droid`**（`CUDAXceed#13`，`8f21922` / `a08f9c2`）、**`@ALLOC20`**（`VoltaXceed-Dense#13`，`e440905b`，解决 `#12`）、**`@SINANJJ-tech`**（`CUDAXceed#12`，`d5f5515`）与 **`@USSUERNAME`**（`CUDAXceed#10` `b357f1b` / `65e5faf`、`#11` `29f0705` / `e2fc31a`、`#14` `b6b773d` 与 `#15` `b55c3cd`）。
- **双平台验证矩阵与路线图**：
  - 通过 Linux 纯主机（`157/157` 目标，`31/31` CTest）+ 7-SM CUDA 12.9（`242/242` 目标，`31/31` CTest，`499.99 MiB` 发行包，`sm_70` FlashSpec/AllReduce `0 B` 溢出，真机 V100 `0 failure(s)`，双 V100 TP=2 `Qwen3-8B` PIX `78.31` / NV2 `114.24 tok/s`，双 V100 NV2 + DFlash-2 + Vision-27L `64.47 tok/s` `E[τ]=2.14`，V100 MoE `reasoning_effort` HTTP 200 + `SIGINT` `rc=0`，Dense 压测 `11/11` PASS）及 Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9（`242/242` 步骤，`vx.exe` `101.03 MiB`，`30/30` CTest，真机 RTX 3060 `0 failure(s)`，韩文 UTF-8 `fopen_utf8` PASS，非回环 fail-closed PASS，PowerShell AST `0` 错误）。Codex PR 审查门禁 v2.1（`gpt-6.3-astra`，3 轮上限：R1 `9/9` P1、R2 `4/4` P1、R3 全新会话 `1` P0 + `7` P1 + `2` P2 闭环）+ 最终双平台构建/CTest 与逐行自审 **`P0=0 / P1=0`**。专用 **`FITQ 2.0`** 仍按计划排期在 **`v1.1`** 推出。

### 日本語

**CUDAXceed v1.0.1** は、`CUDAXceed` および全 **10 特化派生リポジトリ**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed` および軽量 `*-Dense` フォーク 5 種）を同時に更新する初のエコシステムパッチリリースです。

- **単一オールインワン 7 アーキテクチャ Linux CUDA tarball（`499.99 MiB << 2 GiB`）& リリース DX**：
  - **マルチコール `vx` + Fatbin 圧縮（Unix `VX_MULTICALL=ON`、`VX_CUDA_FATBIN_COMPRESS=ON`、`src/cli/multicall.h`、`CMakeLists.txt`、`scripts/export_fork.py`）**：`vx-serve`、`vx-spec`、`vx-tier`、`vx-prefill` を単一 `bin/vx`（7 SM `545.55 MiB`）+ 2 バイト相対シンボリックリンク `-> vx` へ統合し、`--compress-mode=size`（CUDA `>= 12.9`、旧版 `-Xfatbin=-compress-all`）で 5× fatbin 重複を排除（Windows は独立 `.exe` `VX_MULTICALL=OFF` を維持しつつ MSVC `/W4 /WX` 下で `VX_MULTICALL_EMBED=1` をコンパイル、圧縮 `vx.exe` `101.03 MiB`；`CX_MODEL_SCOPE=dense` フォーク無影響）。
  - **オールインワン Linux パッケージング & 4 シャード並列 CI（`.github/workflows/release.yml`、`scripts/ci_cuda_shard.py`、`scripts/install.sh`）**：Linux 4 パック分割を単一 7 アーキテクチャ tarball `cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`（`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`、`499.99 MiB`、`glibc <= 2.35`、静的 `libstdc++`）へ統合し異種マルチ GPU を標準サポート、決定論的 4 シャード `.cu.o` 並列ビルド（CUDA 再ビルド `0` 回）から単一リンク／CTest／パッケージングジョブへ集約；Windows CI は 4 パック + ホスト `.zip` マトリクス（`--compress-mode=size`、各 `<2 GiB`）を維持；`scripts/install.sh` は `readlink` + `ln -snf` によるシンボリックリンク保持と全 11 リポジトリでの `--` ガード付き `grep` を適用。
  - **CLI・`vx pull`・自動検出**：一元 `src/core/version.h`（`1.0.1`）と全 10 件の `fork/profiles/*.cmake` 更新；`scripts/vx_pull.py`・`bundle_hub.cpp` で桁幅一致 4/5/6 桁分割 GGUF 正規表現 + fail-closed `1..N` 完全性検証を統一；`--config` マージ前の CLI エイリアス正規化（`src/serve/cli.cpp`）；Dense 委譲前の `--kv`/`--kv-mode`（`int4`、`i4`、`kv_fp16`、`kv_int8`、`kv_q4`、`f32`、`k32`）正規化；`run`/`serve`/`chat`/`bench-serve` 全域で GGUF オープン前に `is_dflash_safetensors_dir()` を判定する共通 `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()`；4 言語 147 チェックポイント HF カタログ（`a6e40e4`）と単一 V100 `Mistral 5` 長文オフロード高速化（`34196a9`）を収録。
- **サーバー・コーディングエージェント・WebUI 堅牢化（Codex R1 検証済み P1 9/9 件クローズ含む）**：
  - OpenAI（`/v1/chat/completions`、`/v1/responses`）、Anthropic（`/v1/messages`）、Ollama（`/api/chat`、`/api/generate`）での `context_length_exceeded` エラーコード、厳格 Qwen4 Jinja `reasoning_effort` 正規化（`"none" -> "off"`、`"medium" -> "high"`、`enable_thinking` 競合解消）、非ループバック fail-closed 認証（`--api-key` / `VX_API_KEY` または明示的 `--allow-unauthenticated`）、アクティブ Keep-Alive ソケット維持下の正常 `SIGINT`/`SIGTERM` 終了（`rc=0`）、UTF-8 安全切り詰め（`0 \ufffd`）を完了。
  - Dense の全 5 SSE 経路をリクエスト別 `BoundedStreamQueue`（`src/dense/server/openai_server.{h,cpp}`、`kSendTimeoutMs = 30000`）へ分離、Gemma 4 `continue_final == true` の `Gemma4OutputStreamParser` 本文状態初期化修正、`batch_scheduler.{h,cpp}` のスロット別 DFlash `step_adv` クランプ（誤った `503 kv_pool_exhausted` 防止）、スケジューラスレッドからミューテックス保護 `SchedStats` へ `kv_total_pages`/`kv_free_pages` を公開するロック安全 `Api::health()` を実装（`tests/serve_protocol_fixture.cpp`：`3,262` 件検証）。
- **コミュニティ GGUF カーネル・ローダー・Windows・マルチ GPU 安定性**：
  - `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0` ベクトル化高速 GEMV（全 6 アーキテクチャ `0 B` スピル；`196/196` Fast-GEMV + `30/30` Suite 7a 合格）、Gemma 3 スカラー `attention.sliding_window_pattern`、マルチシャード GGUF 診断、`can_use_gguf_tp()` + PP フォールバック、`probe_live_pair_link()` 異種 BAR1 P2P 安全性、Windows `fopen_utf8` + VT100 Unicode + `VirtualUnlock` + WDDM 2 秒 TDR キューフラッシュ + DS4.1/HY4/Dense `ram_probe()` ホスト RAM 事前チェックを実装。
- **統合されたコミュニティ PR（4 名のコントリビュータによる 7 件の PR）**：
  - **`@bsc00111130-droid`**（`CUDAXceed#13`、`8f21922` / `a08f9c2`）、**`@ALLOC20`**（`VoltaXceed-Dense#13`、`e440905b`、`#12` 解決）、**`@SINANJJ-tech`**（`CUDAXceed#12`、`d5f5515`）、および **`@USSUERNAME`**（`CUDAXceed#10` `b357f1b` / `65e5faf`、`#11` `29f0705` / `e2fc31a`、`#14` `b6b773d`、`#15` `b55c3cd`）。
- **デュアルプラットフォーム検証マトリクス & ロードマップ**：
  - Linux ホスト単体（`157/157` ターゲット、`31/31` CTest）+ 7 アーキテクチャ CUDA 12.9（`242/242` ターゲット、`31/31` CTest、`499.99 MiB` tarball、`sm_70` FlashSpec/AllReduce `0 B` スピル、実機 V100 `0 failure(s)`、デュアル V100 TP=2 `Qwen3-8B` PIX `78.31` / NV2 `114.24 tok/s`、デュアル V100 NV2 + DFlash-2 + Vision-27L `64.47 tok/s` `E[τ]=2.14`、V100 MoE `reasoning_effort` HTTP 200 + `SIGINT` `rc=0`、Dense ソーク `11/11` PASS）および Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9（`242/242` ステップ、`vx.exe` `101.03 MiB`、`30/30` CTest、実機 RTX 3060 `0 failure(s)`、韓国語 UTF-8 `fopen_utf8` PASS、非ループバック fail-closed PASS、PowerShell AST `0` エラー）を検証済み。Codex PR レビューゲート v2.1（`gpt-6.3-astra`、上限 3 ラウンド：R1 `9/9` P1、R2 `4/4` P1、R3 クリーンセッション `1` P0 + `7` P1 + `2` P2 クローズ）+ 最終デュアルプラットフォームビルド/CTest および行単位セルフ監査 **`P0=0 / P1=0`**。専用 **`FITQ 2.0`** は予定通り **`v1.1`** で導入されます。

---

## [1.0.0] - 2026-12-26 — Unified Multi-Architecture GA Release (5 Native Arch Packs · 10 Fork Ecosystem · 12-Rig Verified)

> Full 4-language release notes & benchmark tables:
> **[RELEASE_NOTES_v1.0.0.md](docs/RELEASE_NOTES_v1.0.0.md)** ([한국어](docs/RELEASE_NOTES_v1.0.0.ko.md) · [简体中文](docs/RELEASE_NOTES_v1.0.0.zh-CN.md) · [日本語](docs/RELEASE_NOTES_v1.0.0.ja.md)) ·
> **[BENCHMARKS.md](docs/BENCHMARKS.md)** ([한국어](docs/BENCHMARKS.ko.md) · [简体中文](docs/BENCHMARKS.zh-CN.md) · [日本語](docs/BENCHMARKS.ja.md))

### English

**CUDAXceed v1.0.0** unifies all 5 native NVIDIA architecture packs (`volta`, `turing`, `ampere`, `ada`, `blackwell`) plus `portable` (`sm_61` compat) into one canonical SSOT hub, expands deterministic SSOT fan-out to **10 specialized derivative repositories** (adding **`TuringXceed`** and **`TuringXceed-Dense`**), converges **`Hy4.1-flash` (`hy4`)** and every Frontier MoE + Universal Dense/VLM engine, and closes all physical-roofline, QA, and PR review gates.

- **New Turing (`sm_75`) Native Pack & 10-Fork SSOT Fan-Out (`src/arch/turing/`, `fork/profiles/turingxceed*.cmake`, `scripts/export_fork.py`)**:
  - Added full `TuringXceed` (`vx`) and lean standalone `TuringXceed-Dense` (`txd` + `vx`, zero MoE TUs) profiles with `TuringQ TQ4` (`IMMA.8832` bit-sliced `W4A4` `190.3 T` GEMM / `156.5 T` E2E, `cos >= 0.999978`, `0 B` spill) and `<=64 KiB` static SMEM cap.
  - Updated `scripts/export_fork.py` and `tests/test_export_fork.py` (`vx-export-fork-selftest`) to deterministically export and verify all **10** forks (`Volta/Turing/Ampere/Ada/Blackwell` × `MoE` & `-Dense`), bundle `LICENSE` + `THIRD_PARTY_NOTICES.md` + `src/model/engram_adapter.cpp`, and preserve 4-language READMEs on `--sync-existing`.
- **Unified MoE / Hybrid Core (`hy4`, `qwen4exp`, `mistral5`, `gemma4`, `ds41`) & Production Serving Suite (`src/serve/`)**:
  - **`Hy4.1-flash` (`src/hy4/`)**: Native `220B` Hybrid Gated-MLA + LatentMoE + 0-VRAM RAM Engram + `DFly2.1` speculative decoding across all 5 architectures (6× V100-SXM2-16GB: `1,741.8 / 1,585.3 / 1,488.6 tok/s` prefill, `85.47` RAW, `130.46 / 180.91 tok/s` `DFly2.1`; 2× A100-SXM4-80GB: `3,980.1 / 3,791.1 / 3,636.6 tok/s` prefill, `94.59` RAW, `137.55 / 217.53 tok/s` `DFly2.1 v2`).
  - **`DeepSeek-V4.1` (`src/ds41/`), `Mistral 5` (`src/mistral5/`), `Qwen4` (`src/qwen4/`), `Gemma 4` (`src/gemma4/`, `src/vision/`)**: Unified Volta `VTQ 1.0` + Wave 6C.2 + RemotePP/RemoteAux, Turing `TuringQ TQ4`, Ampere `FITQ 1.0` + AVX-VNNI (`NemoChonk-Flash-422B` on 2× A100-SXM4-80GB: `4,124.2` prefill, `176.18 / 254.28` MTP, `C=16` `1,194.81` / overlap `1,282.02 tok/s`), Ada `Ada-Dual-8`, Blackwell `NVFP4`/`MXFP4` (`2× RTX 5090` Flash-422B `36.46 tok/s` MTP, `swap=0`), SigLIP/Pixtral Q4/Int8 vision, Hyper-Absorption Waves 1A–2 (`ExecTopologyDesc`, strict PTX release/acquire LL8/LL16, `scripts/audit_ptxas_spills.py` zero-spill gate), and multi-protocol OpenAI/Anthropic/Responses/Ollama serving with atomic Router Mode, `logprobs`, `/v1/embeddings`, LoRA hot-load, SSRF-safe `remote_image`, and verified `benchmarks/prompts/SHA256SUMS.txt`.
- **Unified Dense / VLM Core (`src/dense/` — All 5 Architectures Converged)**:
  - Converged Volta `TP=2/4` Extreme Collectives & `DeviceArena`, Turing `TuringQ TQ4` (`Gemma-4-12B` `218.13 / 358.35 tok/s` `DFlash2`), Ampere `FITQ 1.0` INT4 TC + 3-Way Hybrid + WDDM commit guard, Ada `AdaPair-S8` + full-rate `FP8 E4M3/128` + `D=512` FlashPrefill (`RTX 4090` `Gemma-4-12B` `603.87 / 916.40 tok/s`), Blackwell `NVFP4` (`RTX 5090` `Gemma-4-31B` `496.00 / 870.27 tok/s`, `C=16` `3,849.86 / 4,133.64 tok/s`), DGX Spark `sm_121a`, Hyper-W3 policy unification, and canonical fail-closed WebUI (`~97.8 KB`).
- **Verified Benchmarks, 3-Lane E2E QA & Codex PR Review Gate (`P0=0 / P1=0`)**:
  - Verified across **12 physical full-TDP rigs / 13 master summary profiles** (`sparkDash` + `sparkDash-KO`, `CUPTI dropped=0`, `<2%` physical-roofline convergence).
  - Linux 6-arch (`70;75;80;86;89;120a`, GCC 13.3, `-DVX_WERROR=ON`) **247/247** targets & Windows MSVC 19.44 `/W4 /WX` **236/236** targets, **30/30 CTest**, **178/178** 3-Lane Real-World E2E QA (`0 failed`), and Codex PR Review Gate v2.1 (`gpt-6.3-astra`, 3 rounds + final 5 P1 closures → **`P0=0 / P1=0`**).
- **Community Acknowledgements**: Thanks to `@moamoa-code` (`AmpereXceed-Dense#3/#4` FITQ 1.0 `kCodeT6` Split-K tuning & opt-in GPU packed→scaled-plain8 unpack), `@roger-` (`VoltaXceed-Dense#8` Split-K Flash-Decoding gated by `VXD_DECODE_SPLIT`), `@canyn-8` (`BlackwellXceed-Dense#4` RTX 5070 Ti 16 GB Win16G benchmarks & reproduction guide), and `@USSUERNAME` (`VoltaXceed#63` sparse VTQ MoE prefill skip-cuBLAS optimization & `VoltaXceed#58` token logprobs).
- **Upcoming `v1.1` Roadmap**: Dedicated **`FITQ 2.0`** quantization format support is scheduled for the upcoming **`v1.1`** patch/minor release across `CUDAXceed` and all 10 architecture forks.

### 한국어

**CUDAXceed v1.0.0**은 5개 네이티브 NVIDIA 아키텍처 팩(`volta`, `turing`, `ampere`, `ada`, `blackwell`)과 `portable`(`sm_61` 호환)을 단일 캐노니컬 SSOT 허브로 통합하고, **`TuringXceed` · `TuringXceed-Dense`**를 추가해 결정론적 팬아웃 체계를 **10개 특화 파생 저장소**로 확장했으며, **`Hy4.1-flash` (`hy4`)**와 전 MoE + Universal Dense/VLM 엔진의 물리 루프라인 수렴·E2E QA·PR 리뷰 게이트를 완료한 정식 GA 릴리즈입니다.

- **신규 Turing(`sm_75`) 네이티브 팩 & 10-포크 SSOT 팬아웃 (`src/arch/turing/`, `fork/profiles/turingxceed*.cmake`, `scripts/export_fork.py`)**:
  - `TuringQ TQ4`(`IMMA.8832` 비트 슬라이스 `W4A4` `190.3 T` GEMM / `156.5 T` E2E, `cos >= 0.999978`, `0 B` 스필) 및 `<=64 KiB` 정적 SMEM 상한을 갖춘 `TuringXceed`(`vx`)와 경량 독립형 `TuringXceed-Dense`(`txd` + `vx`, MoE TU 없음)를 추가했습니다.
  - `scripts/export_fork.py` 및 `tests/test_export_fork.py`(`vx-export-fork-selftest`)를 전 **10**개 포크(`Volta/Turing/Ampere/Ada/Blackwell` × `MoE` & `-Dense`) 대상으로 확장하고, `LICENSE` + `THIRD_PARTY_NOTICES.md` + `src/model/engram_adapter.cpp` 동기화 및 `--sync-existing` 시 4개국어 README 보존을 보장했습니다.
- **통합 MoE / 하이브리드 코어 (`hy4`, `qwen4exp`, `mistral5`, `gemma4`, `ds41`) & 프로덕션 서빙 스위트 (`src/serve/`)**:
  - **`Hy4.1-flash` (`src/hy4/`)**: 전 5개 아키텍처에서 네이티브 `220B` Hybrid Gated-MLA + LatentMoE + 0-VRAM RAM Engram + `DFly2.1` 추측 디코딩을 지원합니다(6× V100-SXM2-16GB: 프리필 `1,741.8 / 1,585.3 / 1,488.6 tok/s`, RAW `85.47`, `DFly2.1` `130.46 / 180.91 tok/s`; 2× A100-SXM4-80GB: 프리필 `3,980.1 / 3,791.1 / 3,636.6 tok/s`, RAW `94.59`, `DFly2.1 v2` `137.55 / 217.53 tok/s`).
  - **`DeepSeek-V4.1` (`src/ds41/`), `Mistral 5` (`src/mistral5/`), `Qwen4` (`src/qwen4/`), `Gemma 4` (`src/gemma4/`, `src/vision/`)**: Volta `VTQ 1.0` + Wave 6C.2 + RemotePP/RemoteAux, Turing `TuringQ TQ4`, Ampere `FITQ 1.0` + AVX-VNNI(2× A100-SXM4-80GB `NemoChonk-Flash-422B` 프리필 `4,124.2`, MTP `176.18 / 254.28`, `C=16` `1,194.81` / 오버랩 `1,282.02 tok/s`), Ada `Ada-Dual-8`, Blackwell `NVFP4`/`MXFP4`(`2× RTX 5090` Flash-422B MTP `36.46 tok/s`, `swap=0`), SigLIP/Pixtral Q4/Int8 비전, Hyper-Absorption Waves 1A–2(`ExecTopologyDesc`, 엄격 PTX release/acquire LL8/LL16, `scripts/audit_ptxas_spills.py` 제로-스필 게이트), 그리고 OpenAI/Anthropic/Responses/Ollama 멀티 프로토콜 서빙(원자 Router Mode, `logprobs`, `/v1/embeddings`, LoRA 핫로드, SSRF 방지 `remote_image`, 검증된 `benchmarks/prompts/SHA256SUMS.txt`)을 통합했습니다.
- **통합 Dense / VLM 코어 (`src/dense/` — 전 5개 아키텍처 통합 완료)**:
  - Volta `TP=2/4` Extreme Collectives & `DeviceArena`, Turing `TuringQ TQ4`(`Gemma-4-12B` `DFlash2` `218.13 / 358.35 tok/s`), Ampere `FITQ 1.0` INT4 TC + 3-Way Hybrid + WDDM 커밋 가드, Ada `AdaPair-S8` + 풀레이트 `FP8 E4M3/128` + `D=512` FlashPrefill(`RTX 4090` `Gemma-4-12B` `603.87 / 916.40 tok/s`), Blackwell `NVFP4`(`RTX 5090` `Gemma-4-31B` `496.00 / 870.27 tok/s`, `C=16` `3,849.86 / 4,133.64 tok/s`), DGX Spark `sm_121a`, Hyper-W3 정책 통합 및 fail-closed 캐노니컬 WebUI(`~97.8 KB`)를 완성했습니다.
- **실측 벤치마크, 3-Lane E2E QA & Codex PR 리뷰 게이트 (`P0=0 / P1=0`)**:
  - **12대 정격 TDP 실장비 / 13개 마스터 요약 프로필**(`sparkDash` + `sparkDash-KO`, `CUPTI dropped=0`, `<2%` 물리 루프라인 수렴) 실측을 완료했습니다.
  - Linux 6-아키텍처(`70;75;80;86;89;120a`, GCC 13.3, `-DVX_WERROR=ON`) **247/247** 타겟 및 Windows MSVC 19.44 `/W4 /WX` **236/236** 타겟, **30/30 CTest**, **178/178** 3-Lane 실사용 E2E QA(`0 failed`), Codex PR 리뷰 게이트 v2.1(`gpt-6.3-astra`, 3라운드 + 최종 P1 5건 종결 → **`P0=0 / P1=0`**)를 모두 통과했습니다.
- **커뮤니티 기여자 감사**: `@moamoa-code`(`AmpereXceed-Dense#3/#4` FITQ 1.0 `kCodeT6` Split-K 튜닝 및 옵트인 GPU packed→scaled-plain8 언팩), `@roger-`(`VoltaXceed-Dense#8` `VXD_DECODE_SPLIT` 기반 Split-K Flash-Decoding), `@canyn-8`(`BlackwellXceed-Dense#4` RTX 5070 Ti 16 GB Win16G 벤치마크 및 재현 가이드), `@USSUERNAME`(`VoltaXceed#63` 희소 VTQ MoE 프리필 skip-cuBLAS 최적화 및 `VoltaXceed#58` 토큰 logprobs) 기여에 감사드립니다.
- **차기 `v1.1` 로드맵**: 전용 **`FITQ 2.0`** 양자화 포맷 지원은 차기 **`v1.1`** 패치/마이너 릴리즈에서 `CUDAXceed` 및 10개 아키텍처 포크 전체에 반영될 예정입니다.

### 简体中文

**CUDAXceed v1.0.0** 将全部 5 个原生 NVIDIA 架构包（`volta`、`turing`、`ampere`、`ada`、`blackwell`）与 `portable`（`sm_61` 兼容）整合进单一规范 SSOT 主干，新增 **`TuringXceed`** 与 **`TuringXceed-Dense`** 将确定性扇出体系扩展至 **10 个特化派生仓库**，并完成 **`Hy4.1-flash`（`hy4`）** 及全系列 MoE + 通用 Dense/VLM 引擎的物理屋顶线收敛、端到端 QA 与 PR 审查门禁。

- **新增 Turing（`sm_75`）原生包与 10 分支 SSOT 扇出（`src/arch/turing/`、`fork/profiles/turingxceed*.cmake`、`scripts/export_fork.py`）**：
  - 新增具备 `TuringQ TQ4`（`IMMA.8832` 位切片 `W4A4` `190.3 T` GEMM / `156.5 T` 端到端，`cos >= 0.999978`，`0 B` 溢出）与 `<=64 KiB` 静态 SMEM 上限的 `TuringXceed`（`vx`）及精简独立 `TuringXceed-Dense`（`txd` + `vx`，无 MoE 编译单元）。
  - 扩展 `scripts/export_fork.py` 与 `tests/test_export_fork.py`（`vx-export-fork-selftest`）以确定性导出并校验全部 **10** 个分支（`Volta/Turing/Ampere/Ada/Blackwell` × `MoE` & `-Dense`），打包 `LICENSE` + `THIRD_PARTY_NOTICES.md` + `src/model/engram_adapter.cpp`，并在 `--sync-existing` 时保留 4 语种 README。
- **统一 MoE / 混合架构核心（`hy4`、`qwen4exp`、`mistral5`、`gemma4`、`ds41`）与生产服务套件（`src/serve/`）**：
  - **`Hy4.1-flash`（`src/hy4/`）**：全 5 代架构原生支持 `220B` 混合门控 MLA + LatentMoE + 零显存 RAM Engram + `DFly2.1` 推测解码（6× V100-SXM2-16GB：预填充 `1,741.8 / 1,585.3 / 1,488.6 tok/s`，RAW `85.47`，`DFly2.1` `130.46 / 180.91 tok/s`；2× A100-SXM4-80GB：预填充 `3,980.1 / 3,791.1 / 3,636.6 tok/s`，RAW `94.59`，`DFly2.1 v2` `137.55 / 217.53 tok/s`）。
  - **`DeepSeek-V4.1`（`src/ds41/`）、`Mistral 5`（`src/mistral5/`）、`Qwen4`（`src/qwen4/`）、`Gemma 4`（`src/gemma4/`、`src/vision/`）**：统一 Volta `VTQ 1.0` + Wave 6C.2 + RemotePP/RemoteAux、Turing `TuringQ TQ4`、Ampere `FITQ 1.0` + AVX-VNNI（2× A100-SXM4-80GB `NemoChonk-Flash-422B` 预填充 `4,124.2`、MTP `176.18 / 254.28`、`C=16` `1,194.81` / 重叠 `1,282.02 tok/s`）、Ada `Ada-Dual-8`、Blackwell `NVFP4`/`MXFP4`（`2× RTX 5090` Flash-422B MTP `36.46 tok/s`，`swap=0`）、SigLIP/Pixtral Q4/Int8 视觉、Hyper-Absorption Waves 1A–2（`ExecTopologyDesc`、严格 PTX release/acquire LL8/LL16、`scripts/audit_ptxas_spills.py` 零溢出门禁），以及支持原子 Router Mode、`logprobs`、`/v1/embeddings`、LoRA 热加载、SSRF 防护 `remote_image` 与已验证 `benchmarks/prompts/SHA256SUMS.txt` 的 OpenAI/Anthropic/Responses/Ollama 多协议服务。
- **统一 Dense / VLM 核心（`src/dense/` — 全部 5 代架构收敛完毕）**：
  - 融合 Volta `TP=2/4` Extreme Collectives 与 `DeviceArena`、Turing `TuringQ TQ4`（`Gemma-4-12B` `DFlash2` `218.13 / 358.35 tok/s`）、Ampere `FITQ 1.0` INT4 TC + 3-Way 混合 + WDDM 提交保护、Ada `AdaPair-S8` + 全速 `FP8 E4M3/128` + `D=512` FlashPrefill（`RTX 4090` `Gemma-4-12B` `603.87 / 916.40 tok/s`）、Blackwell `NVFP4`（`RTX 5090` `Gemma-4-31B` `496.00 / 870.27 tok/s`，`C=16` `3,849.86 / 4,133.64 tok/s`）、DGX Spark `sm_121a`、Hyper-W3 策略统一及 fail-closed 规范 WebUI（`~97.8 KB`）。
- **实测基准、3-Lane 端到端 QA 与 Codex PR 审查门禁（`P0=0 / P1=0`）**：
  - 完成 **12 套满 TDP 物理平台 / 13 份主汇总实测档案**（`sparkDash` + `sparkDash-KO`，`CUPTI dropped=0`，`<2%` 物理屋顶线收敛）。
  - 通过 Linux 6 架构（`70;75;80;86;89;120a`，GCC 13.3，`-DVX_WERROR=ON`）**247/247** 目标与 Windows MSVC 19.44 `/W4 /WX` **236/236** 目标、**30/30 CTest**、**178/178** 3-Lane 真实场景端到端 QA（`0 failed`），以及 Codex PR 审查门禁 v2.1（`gpt-6.3-astra`，3 轮 + 最终 5 项 P1 闭环 → **`P0=0 / P1=0`**）。
- **社区贡献者致谢**：感谢 `@moamoa-code`（`AmpereXceed-Dense#3/#4` FITQ 1.0 `kCodeT6` Split-K 调优与可选 GPU packed→scaled-plain8 解包）、`@roger-`（`VoltaXceed-Dense#8` 由 `VXD_DECODE_SPLIT` 门控的 Split-K Flash-Decoding）、`@canyn-8`（`BlackwellXceed-Dense#4` RTX 5070 Ti 16 GB Win16G 基准测试与复现指南）以及 `@USSUERNAME`（`VoltaXceed#63` 稀疏 VTQ MoE 预填充跳过 cuBLAS 优化与 `VoltaXceed#58` Token logprobs）。
- **后续 `v1.1` 路线图**：专用 **`FITQ 2.0`** 量化格式支持已排期在即将发布的 **`v1.1`** 补丁/次版本中覆盖 `CUDAXceed` 与全部 10 个架构分支。

### 日本語

**CUDAXceed v1.0.0** は、5 つのネイティブ NVIDIA アーキテクチャパック（`volta`、`turing`、`ampere`、`ada`、`blackwell`）と `portable`（`sm_61` 互換）を単一の標準 SSOT ハブへ統合し、**`TuringXceed`**・**`TuringXceed-Dense`** を加えて決定論的ファンアウトを **10 特化派生リポジトリ**へ拡張、**`Hy4.1-flash`（`hy4`）** および全 MoE + 汎用 Dense/VLM エンジンの物理ルーフライン収束・E2E QA・PR レビューゲートを完了した正式 GA リリースです。

- **新規 Turing（`sm_75`）ネイティブパック & 10 フォーク SSOT ファンアウト（`src/arch/turing/`、`fork/profiles/turingxceed*.cmake`、`scripts/export_fork.py`）**：
  - `TuringQ TQ4`（`IMMA.8832` ビットスライス `W4A4` `190.3 T` GEMM / `156.5 T` E2E、`cos >= 0.999978`、`0 B` スピル）および `<=64 KiB` 静的 SMEM 上限を備えた `TuringXceed`（`vx`）と軽量スタンドアロン `TuringXceed-Dense`（`txd` + `vx`、MoE TU なし）を追加しました。
  - `scripts/export_fork.py` と `tests/test_export_fork.py`（`vx-export-fork-selftest`）を全 **10** フォーク（`Volta/Turing/Ampere/Ada/Blackwell` × `MoE` & `-Dense`）へ拡張し、`LICENSE`・`THIRD_PARTY_NOTICES.md`・`src/model/engram_adapter.cpp` の同期と `--sync-existing` 時の 4 言語 README 保持を保証しました。
- **統合 MoE / ハイブリッドコア（`hy4`、`qwen4exp`、`mistral5`、`gemma4`、`ds41`）& 本番サービングスイート（`src/serve/`）**：
  - **`Hy4.1-flash`（`src/hy4/`）**：全 5 アーキテクチャでネイティブ `220B` ハイブリッド Gated-MLA + LatentMoE + 0-VRAM RAM Engram + `DFly2.1` 投機デコーディングに対応（6× V100-SXM2-16GB：プリフィル `1,741.8 / 1,585.3 / 1,488.6 tok/s`、RAW `85.47`、`DFly2.1` `130.46 / 180.91 tok/s`；2× A100-SXM4-80GB：プリフィル `3,980.1 / 3,791.1 / 3,636.6 tok/s`、RAW `94.59`、`DFly2.1 v2` `137.55 / 217.53 tok/s`）。
  - **`DeepSeek-V4.1`（`src/ds41/`）、`Mistral 5`（`src/mistral5/`）、`Qwen4`（`src/qwen4/`）、`Gemma 4`（`src/gemma4/`、`src/vision/`）**：Volta `VTQ 1.0` + Wave 6C.2 + RemotePP/RemoteAux、Turing `TuringQ TQ4`、Ampere `FITQ 1.0` + AVX-VNNI（2× A100-SXM4-80GB `NemoChonk-Flash-422B` プリフィル `4,124.2`、MTP `176.18 / 254.28`、`C=16` `1,194.81` / オーバーラップ `1,282.02 tok/s`）、Ada `Ada-Dual-8`、Blackwell `NVFP4`/`MXFP4`（`2× RTX 5090` Flash-422B MTP `36.46 tok/s`、`swap=0`）、SigLIP/Pixtral Q4/Int8 Vision、Hyper-Absorption Waves 1A–2（`ExecTopologyDesc`、厳密 PTX release/acquire LL8/LL16、`scripts/audit_ptxas_spills.py` ゼロスピルゲート）、およびアトミック Router Mode・`logprobs`・`/v1/embeddings`・LoRA ホットロード・SSRF 対策 `remote_image`・検証済み `benchmarks/prompts/SHA256SUMS.txt` を備えた OpenAI/Anthropic/Responses/Ollama マルチプロトコルサービングを統合しました。
- **統合 Dense / VLM コア（`src/dense/` — 全 5 アーキテクチャ収束完了）**：
  - Volta `TP=2/4` Extreme Collectives & `DeviceArena`、Turing `TuringQ TQ4`（`Gemma-4-12B` `DFlash2` `218.13 / 358.35 tok/s`）、Ampere `FITQ 1.0` INT4 TC + 3-Way ハイブリッド + WDDM コミットガード、Ada `AdaPair-S8` + フルレート `FP8 E4M3/128` + `D=512` FlashPrefill（`RTX 4090` `Gemma-4-12B` `603.87 / 916.40 tok/s`）、Blackwell `NVFP4`（`RTX 5090` `Gemma-4-31B` `496.00 / 870.27 tok/s`、`C=16` `3,849.86 / 4,133.64 tok/s`）、DGX Spark `sm_121a`、Hyper-W3 ポリシー統合、および fail-closed 標準 WebUI（`~97.8 KB`）を収束しました。
- **検証済みベンチマーク・3-Lane E2E QA・Codex PR レビューゲート（`P0=0 / P1=0`）**：
  - **12 物理フル TDP リグ / 13 マスターサマリープロファイル**（`sparkDash` + `sparkDash-KO`、`CUPTI dropped=0`、`<2%` 物理ルーフライン収束）で実測検証を完了しました。
  - Linux 6 アーキテクチャ（`70;75;80;86;89;120a`、GCC 13.3、`-DVX_WERROR=ON`）**247/247** ターゲットおよび Windows MSVC 19.44 `/W4 /WX` **236/236** ターゲット、**30/30 CTest**、**178/178** 3-Lane 実運用 E2E QA（`0 failed`）、Codex PR レビューゲート v2.1（`gpt-6.3-astra`、3 ラウンド + 最終 5 件の P1 解消 → **`P0=0 / P1=0`**）を通過しました。
- **コミュニティコントリビューターへの感謝**：`@moamoa-code`（`AmpereXceed-Dense#3/#4` FITQ 1.0 `kCodeT6` Split-K 最適化およびオプトイン GPU packed→scaled-plain8 アンパック）、`@roger-`（`VoltaXceed-Dense#8` `VXD_DECODE_SPLIT` 制御の Split-K Flash-Decoding）、`@canyn-8`（`BlackwellXceed-Dense#4` RTX 5070 Ti 16 GB Win16G 実測ベンチマークおよび再現ガイド）、`@USSUERNAME`（`VoltaXceed#63` スパース VTQ MoE プリフィルの cuBLAS スキップ最適化および `VoltaXceed#58` トークン logprobs）の各貢献に感謝いたします。
- **次期 `v1.1` ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマットサポートは、次期 **`v1.1`** パッチ/マイナーリリースにて `CUDAXceed` および全 10 アーキテクチャフォークへ導入予定です。

---

## [0.8.0] - 2026-12-23 — AdaXceed (`sm_89` `Ada-Dual-8`), `head_dim=512` FlashPrefill & GPU Dense SpecInfer

### Ada Lovelace (`sm_89`) Native Pack (`Ada-Dual-8` — Zero Card-Name Hardcoding)

- **Telemetry-Driven Adaptive Policy & Fork Profiles** (`src/arch/ada/{ada_policy.h,ada_l2_policy.cuh,arch_pack.cmake,arch_registry_hook.cpp}`, `fork/profiles/adaxceed*.cmake`, `tests/ada_policy_fixture.cpp`):
  - Added full `ada` architecture pack (`-DCX_FORK_PROFILE=adaxceed` & `-DCX_FORK_PROFILE=adaxceed-dense` emitting `vx` + `adx`), promoted `sm_89` in `src/arch/execution_tier.h`, `src/arch/rank_route.h`, and `vx arch-matrix`, and added Ada consumer/workstation presets to `src/dense/plan/dense_planner.cpp`.
  - All Ada dispatch policies derive strictly from live per-device CUDA telemetry (`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM/TCC mode, and a live 30 us 4-warp `FP8 f32/f16` MMA cycle-ratio probe distinguishing GeForce `F16Block128` `2x` full-rate from datacenter `F32Direct`).
- **`AdaPair-S8` Direct-IMMA & Coalesced `VTQ -> E4M3/128` FP8 Prefill** (`src/arch/ada/adapair_s8_imma_sm89.cuh`):
  - Zero-SMEM, zero-shuffle, zero-`xsum` symmetric `s8` direct-IMMA across all 6 `VTQ 1.0` tiers (`64..69`), `M=1` 2-super-tile/warp (`64 rows/CTA`) + adaptive Split-K (`Muse-30B` Pure AR `50.15 -> 61.91 tok/s`, `+23.4%`).
  - Bank-conflict-free SMEM-staged coalesced `VTQ -> E4M3/128` constant-scale fusion with telemetry-driven crossover `plan_vtq_fp8_min_m` (`Muse-30B` 4K/16K/32K `3,722.5 / 3,957.2 / 3,834.7 tok/s`, `+35.8%..+39.4%` vs OFF, while keeping `C=1..16` Pure Decode at `710.5 / 969.4 / 1,150.7 / 1,463.9 tok/s`, `16/16` parity).
- **Full-Rate `FP8 E4M3/128` QMMA & Hardware `NVFP4` Dequant** (`src/arch/ada/{ada_fp8_gemm_sm89.cuh,ada_nvfp4_e4m3_sm89.cuh}`, `src/gpu/arch_policy.cuh`, `src/dense/kern/arch_policy.cuh`, `src/arch/blackwell/gpu_nvfp4_sm120.cuh`):
  - 3-stage `cp.async` `128x128x64` FP8 GEMM (`F16Block128` / `F32Direct`), L2-resident `NVFP4`/`MXFP8` strip bridge, adaptive `128 MiB` prefill scratch, and 1-cycle `PRMT + cvt.rn.f16x2.e4m3x2` bit-exact `E2M1` dequantization.
  - Wired `AdaL2PersistGuard` into `src/prefill/tpep_pf_ops.cu` MoE prefill and `src/dense/` linear paths.

### Cross-Architecture Dense Acceleration & Hardening

- **`head_dim == 512` Tensor Core FlashAttention-2 Prefill** (`src/dense/kern/gpu_dense_ops.cuh`):
  - Added `k_flash_prefill_m16n8k16_d512_sm80` (`80.5 KiB` dynamic SMEM, `2x4` Q-half/D-quad warp tiling, `binaryVersion >= 80` guard, lock-free atomic capability cache), cutting Gemma-4 Global attention from `258.9 ms -> 26.58 ms` (`9.74x`) and driving RTX 4090 `Gemma-4-12B` `4K/16K/32K` prefill to **`6,518.6 / 6,374.0 / 5,566.1 tok/s`** (`1.77x / 2.79x / 3.80x` vs v1 Legacy).
- **Zero-D2H GPU Dense SpecInfer Sampler & Masked Greedy Argmax** (`src/dense/kern/gpu_dense_ops.cuh`, `src/dense/spec/{dflash_drafter.{h,cu},speculative.cpp}`, `src/dense/engine/{engine_backend.h,hybrid_engine.{h,cu},fitq1_engine_backend.cu}`):
  - Eliminated per-round `33.6 MB` D2H logits copy + CPU softmax on `DFlash v1` `T=0.7` (`Gemma-4 T=0.7` **`2.82x..4.59x`** speedup: Code `656.1`, Free JSON `509.2`, Grammar JSON `488.8 tok/s`) and added zero-D2H masked greedy argmax (`Grammar-Guided T=0.0` `400.5 -> 535.2 tok/s`, `+33.6%`).
- **Upstream Bug Fixes**:
  - Fixed 128-SM `will_fuse_inv_rot` mismatch in `src/dense/kern/gpu_fitq1.cu`, 8-NUMA EPYC `stripe_nodes_` clamp in `src/dense/kern/cpu_fitq_avx2.cpp`, and `scale2` propagation across Dense `GgufEngineBackend` & `DFlashDrafter`.
- **Verification**:
  - Windows MSVC `/WX` host build + **20/20 CTest PASS** (incl. `vx-ada-policy-fixture`, `vx-no-global-cuda-static`), `axd-kcheck` **`0 failure(s)`** on RTX 4060 Ti 16GB & RTX 4090 24GB (incl. `AdaPair-S8` 6 tiers, `NVFP4->E4M3`, `VTQ->E4M3`, `SpecInfer Sampler`, `Masked Greedy Argmax`, `FlashPrefill D=512`), and full standardized `sparkDash` + `sparkDash-KO` physical benchmarks archived in `profiles/ada/README.md`.

---

## [0.7.0] - 2026-12-22 — Unified All-Architecture Hub & Heterogeneous Multi-GPU Execution

### Heterogeneous Multi-GPU Support (Intra-Architecture & Cross-Architecture)

- **Per-GPU Independent Optimal Routing & Zero Global Static Caches** (`src/gpu/device_ctx.cuh`, `src/arch/rank_route.h`, `tests/test_no_global_cuda_static.py`):
  - Replaced all single-GPU mutable `static` CUDA attribute and CC/SM caches with lock-free per-device `DeviceExecInfo`, `PerDeviceOnce`, and `PerDeviceIntCache`.
  - Covers `src/dense/kern/gpu_dense_ops.cuh`, `src/dense/kern/gpu_fitq_sm86.cuh`, and `src/arch/blackwell/gpu_mxfp8_gemm_sm120.cuh`, enforced in CI by `vx-no-global-cuda-static`.
  - Added `vx::arch::resolve_rank_route()` and `ClusterRouteSummary` for mixed rigs (`RTX 5090 + RTX 3090`, `A100 + V100`, `RTX 3090 + RTX 3060`).
  - Each GPU independently selects its own compiled arch pack, MMA route, `cp.async` depth, and opt-in SMEM cap without lowest-common-denominator downgrades.
  - Surfaced via **`vx arch-matrix --live`** and engine startup reports.

- **Unified Cross-Arch & IOMMU-Safe Interconnect Policy** (`src/multi/peer_link_policy.h`):
  - Unified P2P/host-ring link selection across `multi_engine.cpp`, `gemma4_engine.cu`, `mistral5_engine.cu`, and `hybrid_engine.cu`.
  - Restricts raw BAR1 P2P to verified same-arch native-atomic NVLink pairs and routes cross-arch/PCIe pairs through `MappedHostZeroSync` with safe IEEE `FP16`/`FP32` wire types.

- **Universal Dense Heterogeneous Planner & Multi-GPU Pipeline Hardening**:
  - *Files*: `src/dense/plan/dense_planner.{h,cpp}`, `src/dense/engine/{hybrid_engine,fitq1_engine_backend}.cu`, `src/dense/cli/axd_main.cpp`, `src/serve/dense_backend.cpp`.
  - Fixed lumped multi-GPU VRAM accounting by tracking independent per-GPU budgets (`per_device_budgets`).
  - Implemented 2-pass `VRAM × BW` DP layer partitioning with `--gpu-share` and dry-run `--card cardA,cardB` presets (`a100-80g`, `rtx4090-24g`, `rtx5070/5080/5090`).
  - Migrated `PipelineEngineBackend` bounce transfers (`prefill_slot`, `evaluate_batch`, `extract_embedding`) to `cudaHostAllocPortable` pinned host buffers.
  - Caught and fixed two pre-existing P0 multi-GPU Dense `decode_one()` crashes across both `hybrid_engine.cu` and `fitq1_engine_backend.cu`:
    - Fixes `max_slots == 1` unallocated batch descriptors and `commit_batch_paths()` misrouting into `commit_tree_path()`.

- **MoE Asymmetric EP & Basalt-Inspired `Primary + Peer` Expert Tier**:
  - *Files*: `src/multi/asym_expert_map.h`, `src/multi/{multi_engine.h,split_plan.{h,cpp}}`, `src/gemma4/gemma4_engine.cu`, `src/mistral5/mistral5_engine.cu`.
  - Added `AsymmetricExpertMap` with strict bijection validation, popularity-ordered hot-expert placement, and VRAM-capped water-filling across heterogeneous GPUs.
    - Wired into `split_plan`, `gemma4_engine.cu`, and `mistral5_engine.cu`.
  - Added `ParallelMode::Peer` (`--gpu-mode auto|pp|split|tp_ep|hybrid|peer`, `--gpu-share`, `VX_GPU_SHARE`).
    - Auto-selects `Primary + Peer` on strongly asymmetric rigs (`RTX 5090 + RTX 3060`, `A100 + T4`).
    - Keeps Dense+KV+Head+`DFlash2` on Primary and dedicates 100% of secondary GPU VRAM to warm experts.

- **Verification**:
  - Added `vx-hetero-fixture` (Tier 1, 16+ intra/cross-arch topologies) and `vx-no-global-cuda-static` to CTest (**19/19 PASS** on both Host and CUDA).
  - Verified Tier 2 single-GPU virtual heterogeneous asymmetric pipeline parity (`75:25 3L+1L, sm_86+vsm_70`, `pf_diff=0.00e+00`, `dec_diff=0.00e+00`, `emb_cos=1.0000000`).
  - Verified live on RTX 3060 12GB (`vx dense kcheck` & `vx gpu-kcheck --synthetic` `0 failure(s)`).

### Unified Hub-and-Spoke Core (`sm_61..sm_121a` × MoE/Hybrid + Universal Dense/VLM)

- **Two-Axis Multi-Pack Build System & 6 Fork Profiles** (`cmake/arch_pack.cmake`, `CMakeLists.txt`, `fork/profiles/*.cmake`, `docs/ARCH_FORK_GUIDE.md`):
  - Unified `CUDAXceed` as the canonical upstream hub compiling multiple hardware packs (`volta`, `ampere`, `blackwell`, `portable`) into a single fat binary.
    - Uses runtime SM dispatch (`src/arch/arch_registry_dispatch.cpp`) and automatically filters `sm_70` cleanly on CUDA 13.x+ toolkits.
  - Added `CX_MODEL_SCOPE=all|moe|dense` and 6 zero-conflict fork profiles:
    - `-DCX_FORK_PROFILE=voltaxceed|amperexceed|blackwellxceed|voltaxceed-dense|amperexceed-dense|blackwellxceed-dense`.
  - Lightweight `*-dense` profiles exclude all MoE TUs and emit `vx` alongside `vxd`/`axd`/`bxd` compatibility aliases.
  - Added the canonical Architecture × Model Support Matrix (`src/arch/execution_tier.h`, **`vx arch-matrix`** / `--json`).
    - Guarantees an always-runnable 2-tier contract (`⭐ Native Specialized` vs `✅ Portable Compat`).

- **Volta `sm_70` Pack & Native `VTQ 1.0`** (`src/arch/volta/`, `src/quant/vtq.h`, `src/kern/vtq_*.cuh`, `profiles/volta/`):
  - Integrated Volta `sm_70` `HMMA.884` kernel pack (`70-real` per-TU compilation under CUDA 12.8/12.9).
  - Added full `VTQ 1.0` (`VTQ_T2..T5`, GGML types `64..69`) quantization & dequantization codecs across host, prefill, and decode paths.

- **Cross-OS & Cross-SM `DeepSeek-V4.1` (`ds41`) CED MoE + Engram + DSpark** (`src/ds41/*`, `src/serve/ds41_backend.{h,cpp}`, `assets/deepseek_v41_*.bin`):
  - Integrated `DeepSeek-V4.1-Flash` (`ds41`) supporting 0-conversion raw HuggingFace SafeTensors, VTQ GGUF v3, and `.vxds` shards.
  - Supports Engram memory tables, DSpark speculative decoding, and `vx ds41-aux-worker` RDMA/TCP auxiliary pool.
  - Ported cleanly across Linux & Windows with warp-shuffle FP32 FMA fallbacks for non-`sm_70` GPUs (`Portable Compat` on Ampere/Blackwell, `Native Specialized` on Volta `sm_70`).

- **Universal Dense / VLM Engine + Blackwell `sm_120a`/`sm_121a` `NVFP4`**:
  - *Files*: `src/dense/*`, `src/arch/blackwell/`, `src/serve/dense_backend.{h,cpp}`, `src/quant/nvfp4_bxd.h`.
  - Unified the `axd`/`bxd`/`vxd` Universal Dense & VLM engine directly behind `vx` (`vx serve`, `vx inspect`, `vx plan` auto-routing + `vx dense <subcmd>`).
  - Models: `Muse-Glimmer-1.5-30B`, `Gemma 2/3/4 Dense`, `Llama 3/3.3`, `Qwen 2.5/3`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`.
  - Quants: Official `FITQ 1.0` (isolated under `vx::dense_fitq1`), `FITQ-128`, `VTQ 1.0`, and 5th-gen Blackwell `NVFP4` (`kind::mxf4nvf4`).
  - Runtime: 3-Way Hybrid Offload, 32-slot Continuous Batching, Dynamic Paged Radix KV + 4-bit `NVFP4+FWHT-32` KV, and Batched `DFlash-2`.
  - Features: Multimodal Vision (`27L`/`50L`), Runtime LoRA, and `/v1/embeddings`.

- **Deep Cross-Engine Self-Audit Hardening**:
  - Reserved internal Dense engine slot `0` exclusively for `extract_embedding()` (`user_slot -> eng_slot = user_slot + 1`).
    - Prevents concurrent `/v1/embeddings` requests from evicting User Slot `0` active chat KV (verified live on RTX 3060 in `tests/vision_fixture.cpp`).
  - Enabled Dynamic Paged Radix KV (`paged_kv_pool_tokens`, `ensure_paged_room()` → HTTP 503) in `DenseBackend` and hardened `is_dense_gguf()` against MoE `.fitq` containers.
  - Wired Dense Gemma 4 fallback chat template and ensured bidirectional `vxcuda <-> vxdense_cuda` linkage for single-pass Linux `GNU ld`.

- **Verification**:
  - Builds: Windows MSVC 2022 + CUDA 13.5 (`75-real;86-real;120a-real`, `-DVX_WERROR=ON`) **19/19** targets zero-warning build.
  - Tests & kcheck: Host & CUDA **17/17 CTests PASS**, `vx gpu-kcheck --synthetic` **`0 failure(s)`**, `vx dense kcheck` **`0 failure(s)`**.
  - Fork profiles: all **6 fork profiles** (`voltaxceed`, `amperexceed`, `blackwellxceed`, `*-dense`) configured & verified cleanly.

---

### Base Milestone (`v0.7.0` Ampere Foundation — 2026-12-21)

#### Native Ampere `Gemma 4 26B-A4B` MoE + `DFlash B=16`, Ubuntu 22.04 Portable Releases & Docker, 8–12 GB Consumer OOB Defaults, & Fast 1×-RAM Startup (`VX_RQ_CACHE` / `VX_MMAP_OFFLOAD`) (PR #47)

- **Track A — Packaging, Portability & Docker**:
  - *Files*: `.github/workflows/release.yml`, `Dockerfile`, `.dockerignore`, `scripts/package_windows_release.ps1`.
  - Migrated Linux release tarball builds to **Ubuntu 22.04** (`CUDA 12.9.1`, `GCC 13`, static `libstdc++`) with an automated `ldd` / `readelf` portability gate enforcing `glibc <= 2.35`.
  - Added an official multi-stage `Dockerfile` (Ampere `sm_80;sm_86`, non-root runtime).
  - Added a Windows x64 Ampere release zip + SHA-256 packager script (`scripts/package_windows_release.ps1`).

- **Track B — 8–12 GB Consumer Desktop OOB Defaults & GPU Advisor**:
  - *Files*: `src/plan/hw_profile.h`, `src/serve/gpu_backend.cpp`, `scripts/vx_pull.py`, `tests/plan_fixture.cpp`.
  - Updated consumer `< 13 GB` physical GPU OOB defaults to `slots=1` with `ctx=8192` (8 GB) and `ctx=16384` (10–12 GB), while preserving `8×8192` on `>= 16 GB` cards.
  - Fixed unpinned `c.max_context` clamping and lowered `KvTier::Ram` pinned-ctx rescue floor to `fit.ctx >= 1024`.
  - Added GPU-VRAM-aware preset recommendations and the `gemma4-26b-dflash` preset to `vx pull --list`, plus clear 8–12 GB offload drafter guidance in startup logs.

- **Track C — Fast Startup Load & 1× Host RAM**:
  - *Files*: `src/kern/rq_cache.h`, `src/gpu/engine_impl.cuh`, `src/prefill/pf_engine.cuh`, `src/core/env_registry.h`.
  - *Files (offload)*: `src/offload/{cpu_lane.{h,cpp},moe_stage.h,moe_stage_{numa,host,window}.cuh,engine_track.cuh}`.
  - Added **`VX_RQ_CACHE=1`** persistent disk cache (`~/.cache/.../rq_cache`) for load-time `Q8_0 → Q4_K/Q5_K/Q6_K` dense/head requantization.
    - Eliminates repeated multi-second CPU requantization across restarts.
  - Added **`VX_MMAP_OFFLOAD=auto|1|0`** zero-copy split-slab `mmap` backing for S3 offloaded MoE experts across both decode (S3) and prefill (S4).
    - Eliminates 2× host-RAM duplication on constrained systems.

- **Track D — Full Native Ampere (`sm_80` + `sm_86`) `Gemma 4 26B-A4B` MoE Engine + `DFlash B=16`**:
  - *Files*: `src/model/gemma4.cpp`, `src/gemma4/*`, `src/serve/{tokenizer,openai,cli,gpu_backend}.*`.
  - *Files (plan/cli)*: `src/plan/{ledger,vram_budget,vram_plan_cli}.*`, `src/cli/vx_{main,gpu_cmd,pf_cmd}.cpp`.
  - Full `general.architecture == "gemma4"` (`gemma4_text` alias) binder, ledger, planner, and CUDA execution engine.
  - Supports `25` SWA (`hd=256, 16Q/8KV, win=1024`) + `5` Global (`hd=512, 16Q/2KV, K==V, 25% p-RoPE + rope_freqs`) layers.
  - Supports `128E/8A` fused (`ffn_gate_up_exps`) & split (`ffn_gate_exps`/`ffn_up_exps`) MoE + parallel shared GeGLU FFN.
  - Supports direct RMSNorm, `sqrt(H)` embedding scaling, weightless `V`-norm, `layer_output_scale`, and `30.0` softcap.
  - Supports all 30+ standard GGUF quant formats, all 7 KV precision modes, 3-tier Static VRAM / LRU / zero-copy `mmap` CPU-hybrid offload (`VX_G4_CPU_HYBRID`), and multi-GPU PCIe `TP+EP`.
  - Cleanly rejects Dense Gemma 4 (E2B/E4B/31B) with guidance to AmpereXceed-Dense.
  - Integrated native **`z-lab/gemma-4-26B-A4B-it-DFlash` (`B=16`)** GPU block-diffusion drafter (`VX_G4_DFLASH` / `--drafter`), sharing target `token_embd` & `lm_head`.
  - Includes SWA rollback safety and 100% lossless `T=0.0` / `T>0` verification alongside Grammar Jump & Suffix Decoding 2.0.
  - Added Gemma 4 SentencePiece-BPE tokenizer (`▁` metaspace, `<0xNN>` hex byte fallback, merges/scores, HF `tokenizer.json`).
  - Added `<|channel>thought\n...<channel|>` reasoning with `--max-think-tokens`/`reasoning_budget_tokens` and `<|tool_call>call:NAME{...}<tool_call|>` recursive-descent parser & GBNF grammar.

- **Track E — Tests & Documentation**:
  - *Files*: `tests/plan_fixture.cpp`, `tests/serve_protocol_fixture.cpp`, `src/gemma4/gemma4_engine.cu`, `docs/{CLI_AND_ENV,MODELS}.md`, `README{,.ko}.md`.
  - Added `PASS 61` (Gemma 4 30-layer binder/ledger/planner, Dense rejection, 8–12 GB OOB defaults, `VX_RQ_CACHE` round-trip & corrupt-header fallback).
  - Added `test_v070_gemma4_spm_and_serve_protocol` (SPM-BPE merges/scores/HF `tokenizer.json`, `<|channel>thought` streaming & `reasoning_budget_tokens`, `<|tool_call>call:NAME{...}` parsing).
  - Added synthetic GPU FP64 golden parity in `vx gpu-kcheck --synthetic`:
    - Covers T=20 SWA wrap, Global K==V p-RoPE, fused/split MoE, all 7 KV modes, 0% VRAM offload parity, snapshot/restore, and DFlash `B=8` + rollback safety.
  - Updated `README{,.ko}.md` and `docs/{CLI_AND_ENV,MODELS}.md` with transparent single-user Korean Prose numbers and GPU-tier 1-liners (`3070 8GB`, `2× 3060`).
  - Documented Open WebUI `--lang-guard` and Gemma 4 / Mistral 5 `--reasoning-budget-tokens`.

---

## [0.6.1] - 2026-12-21

### Real-World Cross-Audit Hardening: 4 P0 Fixes, 23 P1 Fixes & CUDA 13.3+ Build Fix (PR #46)

- **P0 Correctness, Memory Safety & Lifecycle Fixes**:
  - **Qwen4 Ampere `hc_mix` (`R > 16`) Argument Order** (`src/gpu/engine_impl.cuh`):
    - Fixed swapped `normed`/`mw` arguments in `hc_mix_kernel` for multi-row windows (`R > 16`, concurrent `C >= 17` or `R = 24/32/64` verify windows).
    - Added `R=24` synthetic regression check in `vx gpu-kcheck`.
  - **Mistral 5 FITQ 1.0 LRU Slab Synchronization** (`src/mistral5/mistral5_engine.cu`):
    - Synchronized `Rk.copy_stream` against `Rk.stream` (`moe_compute_done`) before overwriting victim VRAM expert slabs during multi-chunk prefill / decode promotion.
  - **Mistral 5 `mtp_draft_batch_impl` Bounds & Kernel Clamps** (`src/mistral5/{mistral5_engine.cu,mistral5_kernels.cu}`):
    - Added full slot, batch, and `0 <= mp < max_context` bounds validation plus kernel-level `pos < max_ctx` clamping in DSA top-k and MQA decode.
  - **`vx serve` Shutdown & Live Hot-Swap Concurrency** (`src/serve/{http_server.h,http_server.cpp,cli.cpp}`):
    - Replaced blocking `shared_mutex` with ref-counted `ApiLease` + `HttpServer::begin_shutdown()`.
    - Prevents shutdown UAF and `/v1/models/swap` head-of-line stalls on `/health` and `/v1/cancel`.
    - Drained in-flight `POST /v1/lora` updates via `publish(nullptr)` before snapshotting `prev_lora` for rollback.

- **Serving, Thinking, Tool Calling & Sampling Hardening**:
  - *Files*: `src/spec/prose.{h,cpp}`, `src/serve/{openai,ollama,grammar,tokenizer,cli,sched}.{h,cpp}`, `src/spec/sampler.cpp`.
  - Built `ProseTable::from_tokens()` directly from live tokenizer vocab so Mistral 5 & FITQ models enforce lossless `Reasoning` (`[THINK]`/`[/THINK]`) and `Json` (`R=0.0`) guards.
    - Applies cleanly under `--mode fast` / `--relax`.
  - Fixed lazy `[TOOL_CALLS]` GBNF prematurely triggering inside `[THINK]...[/THINK]`, multi-segment thinking re-entry, and `tool_choice: "none"` prompt suppression.
  - Fixed unified XML `scan_param_close()` preserving inner `</function>`/`<tool_call>` payloads across streaming & `strict: true`.
  - Fixed empty `img_pfx` `shared_prefix` system-prompt snapshot reuse, Tekken `role: "developer"` mapping, and Ollama `tool_calls[].id` preservation.
  - Added `O(W)` repeat/frequency/presence/DRY penalty computation with zero-mass `restrict_to()` NaN guard.
  - Added `--swap-dir` / `VX_SWAP_DIR` & `--enable-swap` hot-swap path containment (supporting FITQ model folders via `FitqFile::resolve_folder_file()` across GPU and mock backends).
  - Added JSON-escaped swap errors and slow-body Slowloris request header timeout guards.

- **Windows Portability, WDDM VRAM Planning, Probe, Vision & CUDA 13.3+**:
  - *Files*: `cmake/utf8.manifest`, `src/platform/*`, `src/plan/*`, `src/probe/*`, `src/gpu/cublas_loader.h`, `src/vision/*`, `src/quant/fitq.h`.
  - Eliminated Windows WDDM VRAM safety-margin double-deduction consistently across `compute()`, `evaluate()`, and TP+EP `startup_candidates()` (`eff_card_fixed(..., const Card&)`).
  - Embedded `cmake/utf8.manifest` + UTF-8 `argv` across all 5 CLI binaries (`vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier`).
  - Migrated path-bearing `getenv` / `cache_dir()` / `path::string()` sites to `env_utf8()` / `utf8_path()` / `path_to_utf8()`.
  - Added `#include <cuda_fp16.h>` under `#if defined(__CUDACC__)` in `src/quant/fitq.h` (fixes CUDA 13.3+ standalone build errors).
  - Hardened `cublas_loader.h` CUDA 12/13 priority and NVML fallback, and fixed `probe_cuda` GPU 0 context leaks.
  - Budgeted `--mmproj` VRAM, fixed `smart_resize` `max_pixels` overshoot, and bounded multi-image request counts.

- **Verification**:
  - Builds: Windows MSVC 2022 + CUDA 13.5 (`sm_86`, `-DVX_WERROR=ON`) 47/47 targets zero-warning build; Linux x86_64 Host CI PASS.
  - Unit tests: `CTest` **14/14 PASS** (`PASS 60` + `test_v061_cross_audit_regressions`).
  - Live RTX 3060: `vx gpu-kcheck --synthetic` (`0 failure(s)`) & real 95B FITQ `gpu-kcheck` (`bit_diffs=0, kl=0`).
  - Code review: Codex PR Review Gate (`gpt-6.3-astra`, `max`) **`# READY TO MERGE` (P0=0, P1=0)**.

---

## [0.6.0] - 2026-12-20

### Native Ampere (`sm_80` + `sm_86`) Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`), Native FITQ 1.0 (`.fitq`), Multi-GPU PCIe `TP+EP` (`LL128-F16` + Zero-Sync FP16 AR), & Tekken v15 Serving (PRs #36–#45)

- **Model, Planner & Architecture Dispatch**:
  - *Files*: `src/model/mistral5.cpp`, `src/model/qwen4exp.{h,cpp}`, `src/plan/{ledger.h,ledger.cpp,vram_budget.cpp}`, `src/prefill/host_plan.h`, `src/multi/split_plan.cpp`.
  - Added `model::bind_model()` dispatcher routing `general.architecture == "mistral5"` (`ArchKind::Mistral5`) alongside `qwen4exp` (`ArchKind::Qwen4Exp`).
  - Tightened kernel-bounds validation (`wide_residual.stream_count == 3`, `indexer.head_count <= 8`, `indexer.key_length == 128`).
  - Added full 40-block NemoChonk-Nano-95B layout support (`32 GDP + 8 Sparse MQA+DSA` / `30+10`; `4 DenseReLU2 + 28 Latent Shortcut MoE [512E/10A, latent=768] + 8 Mixer-only`).
  - Added accurate `n_moe_layer`-scaled ledger & byte accounting and zero-blob non-MoE handling in `pf_host` and `split_plan::plan_input`.
  - Added clean `evaluate_model_vram_plan` isolation (never attaching Qwen4 DFlash2 to Mistral 5).

- **Native FITQ 1.0 (`.fitq`) Container & Native Ampere `sm_80` / `sm_86` Kernels** (PRs #36, #37, #39, #41–#45):
  - **Containers & Quants**: Morrowmake FITQ 1.0 (`.fitq`) + GGUF FITQ-128 (`58..63`) + Standard GGUF (`Q8_0`/`BF16`/`F16`/`F32`), with zero load-time swizzling.
  - Added `plain8` `4.0bpw` split2 + dynamic LRU expert cache, MXFP4 MTP sidecar support, single-source `effective_vocab`, and all-shard MTP integrity verification.
  - **Prefill & Tensor Core Acceleration**: Layer-First super-chunk prefill (`VX_M5_SUPER_CHUNK=auto`, lean cap on `>75%`-resident setups), `4`-way WY `GDP` sweep, and XOR-swizzle `ldmatrix`.
  - Added 3-stage MoE IMMA + `128×128` IMMA (`REG:120-122, STACK:0, LOCAL:0`) with hot-expert `n_splits=2..4` and fused Wide-Residual read/write.
  - Added warp-register FWHT-256/512/1024 (`cta_rot256_a8_fast` 0 SMEM, `cta_rot1024_a8_fast` 4 barriers vs 48).
  - Added bit-exact **GPU + CPU AVX2 hybrid FITQ 1.0 MoE offload** (`VX_M5_CPU_HYBRID=auto`).
  - **Decode & MTP**: Coalesced `plain8` `dp4a<1/4/8/12>`, CUDA Graph decode + MTP capture (`VX_M5_GRAPH=1`), compact GDP replay, and Suffix Decoding 2.0.
    - Added draft-only group-32 Q4 shortlist `lm_head` (`VX_M5_DRAFT_LM_Q4=auto`).
  - **Multi-GPU PCIe `TP+EP`**: **Zero-Sync Mapped-Host FP16 Prefill AllReduce** (`128`-bit `.cv` coherent peer loads, cutting `2× 3090` 4K prefill AR `4.0×` from `1,926.9 → 486.9 ms`).
  - **Coalesced `64t LL128-F16` Host-Ring Decode AllReduce** (`VX_M5_LL8_F16=auto`, 64B cache-line flags, `3.75×` less PCIe traffic):
    - `VX_M5_P2P=0` + `VX_M5_LL8=0` strictly preserves host-pinned FP32 fallback; includes parallel multi-rank MoE dispatch and 4-slot pinned async metadata ring.
  - **All 7 KV Precision Modes & Zero-Copy GPU Sampling**: `--kv f32|f16|k32|k16v8|i8|k8v4|q4|auto`, deterministic top-k (`2048`) DSA indexer + FA2 sparse MQA.
  - Added GPU logit shaping + masked argmax + 3-pass radix Top-K, and full batch-invariance (`--mode reproducible` / `--mode exact` / `--mode lossless`).

- **Tekken v15 Tokenizer, Mistral Serving Dialect & Configurable HTTP Limits** (PRs #36, #38):
  - Implemented 7-class Unicode `tekken` / `tekken-num3` pre-tokenizer, `ignore_merges`, exact rank-based BPE, single-BOS handling, and `[THINK]...[/THINK]` reasoning extraction.
  - Added multi-call `[TOOL_CALLS]` streaming & non-streaming parsing and strict per-function JSON Schema GBNF tool constraints.
  - Added `O(N)` `nth_element` top-k sampling and configurable HTTP write timeout / max request body size (`#38`).
  - Registered public `VX_M5_*` runtime controls in `src/core/env_registry.h` and `docs/CLI_AND_ENV.md`:
    - `VX_M5_GRAPH`, `VX_M5_LL8`, `VX_M5_LL8_F16=auto`, `VX_M5_P2P=auto`, `VX_M5_Q8_IMMA`, `VX_M5_ROUTER_F32`.
    - `VX_M5_MMAP_OFFLOAD`, `VX_M5_CPU_HYBRID`, `VX_M5_CPU_THREADS`, `VX_M5_SUPER_CHUNK`, `VX_M5_DRAFT_LM_Q4`, `VX_M5_ADAPTIVE_DEPTH`.

- **Verified Hardware Benchmarks** (`NemoChonk-Nano-95B-A7B-Preview FITQ-4.0bpw`, `--kv f16`, `--no-relax` strictly lossless, Best-of-3):
  - **`2× RTX 3090` PCIe-only `TP+EP` (no NVLink)**:
    - Pure Prefill: **4K `4,247.5 tok/s`** (`3.46×` vs baseline), **16K `4,111.9 tok/s`**, **32K `3,649.3 tok/s`**.
    - Lossless MTP Decode (`sparkDash` EN 5 + `sparkDash-KO` KO 5): **`T=0.0` 10-prompt avg `162.5 tok/s`** (`EN 180.7` / `KO 144.2`; peak **`222.8 tok/s`** `E[τ]=5.08` EN Struct, **`211.0 tok/s`** KO Struct).
    - Sampling & AR: **`T=0.7` avg `140.7 tok/s`**, AR-only **`94.7 tok/s`**.
  - **`1× RTX 3090` (39.5–40.2% VRAM resident)**:
    - Pure Prefill: **4K `3,143.0 tok/s`**, **16K `3,092.9 tok/s`**, **32K `2,979.7 tok/s`**.
    - Lossless MTP Decode: `T=0.0` EN avg **`127.9 tok/s`** (peak **`176.4 tok/s`**), `T=0.7` 10-prompt avg **`101.3 tok/s`**, AR-only **`69.2 tok/s`**.
  - **Verification**:
    - Builds & Tests: Windows `sm_86` (`-DVX_WERROR=ON`) + Linux host-only (`-DVX_CUDA=OFF -DVX_WERROR=ON`) zero-warning builds, `CTest` **14/14 PASS** (`PASS 58–59`).
    - GPU kcheck: `vx gpu-kcheck --synthetic` (`0 failure(s)`), plus real 95B `gpu-kcheck` on `1×/2× RTX 3090` & `1× RTX 3060` (`DEFAULT` & `REPRODUCIBLE`, **8/8 PASS**, `bit_diffs=0`, `kl=0.0000e+00`).

---

<details>
<summary><strong>Archived Releases: v0.5.0 – v0.5.2 (EN-DFlash2, Adaptive Relax, R=64 Scaling &amp; M1–M6)</strong></summary>

## [0.5.2] - 2026-12-19

### EN-DFlash2-B16 & Multi-Profile `--lang-guard` (PR #34), VoltaXceed v0.3.9 Portable Sync, S3 `R=16..64` Lossless `B=16` Unlock & PR #48 Hardening (PR #35)

- **EN-DFlash2-B16, Multi-Profile Language Guard & Unified Native MTP VRAM Accounting** (PR #34):
  - Added auto-discovery of pure-English 64K draft vocabularies (`vocab64k_en.txt`, `*_en_vocab64k_ids.txt`).
  - Added multi-profile `--lang-guard` / `--lang-profile ko-en|en|latin|ko` (`auto-en`/`force-en`/`auto-latin`/`force-latin`/`auto-ko-only`/`force-ko-only`).
  - Unified `--mode lossless` DFlash2/`dense2` gating, `--arm` planner gating, and prefill speedups.
  - Unified Native MTP VRAM & diet accounting (`estimate_native_mtp_vram` prioritizing runtime `resolved_compact_vocab`).

- **S3 `R=16..64` Exact/Lossless Unlock & Auto Draft Window** (`src/offload/s3_registry.{h,cpp}`, `src/serve/gpu_backend.cpp`):
  - Updated S3 exact/lossless selection validation (`s3_registry.cpp`) to accept window caps up to `R=64` while verifying kernels over `min(max_rows, 8)`.
    - Preserves the existing verified `R=1..8` buckets.
  - Enables `DFlash2 B=16` (`R=16`) to run natively under `--mode lossless` with `0` violations (while `--mode exact` keeps its existing strict non-DFlash2 gate).
  - Fixed `GpuBackend` auto draft policy (`gpu_backend.cpp`) to honor `c.sel.lossless_preset` alongside `Mode::Default`.
  - Unlocks full `chain15c0.4` (`nodes=15`, clamped to `min(c.max_rows, sc.max_rows) - 1`) automatically under `--mode lossless` instead of capping at `nodes=3`.

- **Portable VoltaXceed v0.3.9 Core & Serving Hardening** (strictly zero VTQ / Volta `sm_70` leakage):
  - **Adaptive Variable Relaxed Acceptance** (`src/spec/adaptive_relax.h`, `src/serve/sched.cpp`):
    - Per-request `AdaptiveRelaxState` (`VX_ADAPTIVE_RELAX=1` default) composed cleanly on top of AmpereXceed's 5-domain `prose`/`relax_domain` thresholds.
    - Auto-bypasses on high exact hit, tightens/backs off on post-relax drift, and runs an 8-window probe.
    - Lossless `<think>` / `Json` domains remain strictly `0.0` without polluting EMA and propagate `0.0` verbatim to the GPU device sampler.
  - **Security, Privacy, & Atomic Lifecycle Fixes**:
    - *Files*: `src/serve/{cli,sched,openai,anthropic,gpu_backend,prefix_disk_cache,mock_backend}.{h,cpp}`, `src/lora/lora.h`, `src/gguf/gguf.h`.
    - *Files (spec)*: `src/spec/{suffix_drafter.h,spec_step_runtime.cuh,vx_spec_gpu.cpp}`.
    - P0-2 heap `ServeRuntime` + unified `build_runtime` preserving vision (`has_vision`); P0-3 validated 3-phase `POST /v1/models/swap` with automatic rollback & `prev_lora` restoration.
    - Atomic 4-phase `set_lora_scales_batch` (`AdmitPauseGuard` + `defer_publish` rollback + fault latching); GGUF bounded string/array reads + `lora.h` overflow guards.
    - `vx_reuse=false` / `--no-reuse` end-to-end privacy isolation across Radix LCP/snapshots and `SharedSuffixPool` (`shareable=false`); L2 RAM `effective_l2_ram_cap()` + `trim_radix_l2()`.
    - L3 `.vxp` `compat_hash` full-env binding (`VXPFCFG5` via shared `pf_resolve_hilo` including Ampere auto-`pf_hi`) + magic/header validation.
    - Anthropic deferred `message_start` & non-overlapping `input_tokens` / `cache_read_input_tokens` usage; multi-set `vx bench --set a@1;b@1 --out a;b` + `tok/win` + `sample_token_ids`.
  - **Offload & Spec Reliability**:
    - *Files*: `src/offload/*`, `src/gpu/engine*{.h,.cuh}`, `src/kern/registry.h`, `src/plan/vram_budget.{h,cpp}`, `src/prefill/*`, `src/multi/*`.
    - Default `VX_FITQ_CPU_I8=0` (exact FP32 CPU offload activations) and HOBBIT exact-mode guard.
    - Shared `explicit_{dense,head}_rq_allowed` policy across planner and loader (`--verify` & `VX_AUTO_VRAM_PLAN=lossless` parity).
    - Added `kv_token_dump_bytes` across all 7 KV modes + QJL sidecar, and synced `env_registry.h` + `docs/CLI_AND_ENV.md`.

- **Live RTX 3060 12GB Verification** (`Qwen4-35B-A3B-KO FITQ-4.2bpw`, `slots=1 ctx=4096 --no-reuse`, `sparkDash` + `sparkDash-KO`, Best-of-3 excl. warmup, `128` tok, `0` S3 violations):
  - **`--mode lossless` (`T=0.0`, `KO-DFlash2-B16`, 100.0% bit-exact parity `1,280/1,280` tok across `nodes=3`, `nodes=15`, and `EN-DFlash2-B16`)**:
    - Unlocking `nodes=15`: `EN structured` `32.23 → 41.56 tok/s (+29.0%, E[τ]=8.73)`, `EN code` `29.35 → 35.00 (+19.3%, E[τ]=7.53)`.
    - Korean gains: `KO structured` `32.10 → 39.59 (+23.3%, E[τ]=9.85)`, `KO code` `28.36 → 35.28 (+24.4%, E[τ]=7.53)`.
    - English drafter lead (`EN-DFlash2-B16`): `EN json` `29.02` vs `26.62`, `EN json_guided` `28.60` vs `25.82`.
    - Korean drafter lead (`KO-DFlash2-B16`): `KO structured` `39.59` vs `35.51`, `KO json_guided` `26.29` vs `22.85`.
  - **`--mode default --no-relax` (`T=0.0`, 100% lossless, hybrid S3 waterfill + `act=fp32` `int8=0`, `KO-DFlash2-B16`)**:
    - EN: `EN structured` **`246.61`** (`E[τ]=9.85`), `EN code` **`212.70`** (`7.84`), `EN prose` **`95.89`** (`1.99`), `EN json` **`128.43`** (`4.00`), `EN json_guided` **`158.31`** (`4.92`).
    - KO: `KO structured` **`243.45`** (`9.37`), `KO code` **`211.74`** (`9.14`), `KO prose` **`93.86`** (`2.30`), `KO json` **`116.78`** (`3.69`), `KO json_guided` **`142.94`** (`4.47`).
  - **`--mode default --no-relax` (`T=0.7`, lossless, `KO-DFlash2-B16`)**:
    - EN: `EN structured` `196.14` (`9.14`), `EN code` `146.23` (`6.00`), `EN prose` `80.67` (`2.39`), `EN json` `104.34` (`3.80`), `EN json_guided` `126.92` (`4.09`).
    - KO: `KO structured` `199.00` (`9.14`), `KO code` `169.57` (`6.86`), `KO prose` `70.16` (`2.00`), `KO json` `127.41` (`4.86`), `KO json_guided` `156.54` (`5.82`).
  - **Verification**:
    - Builds: Windows `sm_86` & `sm_80` (`-DVX_WERROR=ON`) + Linux GCC 13 `-Werror` zero-warning builds.
    - Tests & GPU kcheck: **`13/13` CTest PASS** (including **`PASS 57`** + all **13 PR #48 `serve_protocol_fixture` suites**), and **`vx gpu-kcheck --synthetic` `0 failure(s)`**.

---

## [0.5.1] - 2026-12-18

### Ampere Prefill / Multi-User `R=64` Scaling, Active `KvTier::Ram`, 5-Domain Adaptive Relax (`--mode fast` / `--relax auto`), & GitHub Issues `#28` / `#29` / `#30`

- **Prefill & Int8 KV Acceleration**:
  - *Files*: `src/arch/ampere/{pf_imma_sm86.cu,pf_attn_gdn_sm86.cu,arch_pf_ops_hook.cuh}`, `src/prefill/pf_engine.cuh`, `src/kern/pf_ops.cuh`.
  - Upgraded `pf_imma_sm86` to B128 FWHT-128 warp-specialized IMMA with `sm_80` FP32 HMMA path, parallel FITQ chunks, and pipelined GDN/Indexer SMEM.
  - Added `cp.async` + `kvq8_u2_to_half8` vectorized `KvMode::I8` FA2 prefill (`--decode-check 8`: `0 failure(s)`).
  - Live RTX 3090 24GB (`Qwen4-35B-A3B-KO FITQ-4.2bpw`, `vx-prefill`, Best-of-3 excl. warmup, `0 failure(s)`):
    - **`F16 KV`**: `4K` **`7,934.6 → 8,947.0 tok/s (+12.8%)`**, `16K` **`7,179.6 → 7,957.1 tok/s (+10.8%)`**, `32K` **`6,941.5 → 7,674.1 tok/s (+10.6%)`**.
    - **`I8 KV`**: `4K` **`8,753.6 tok/s`** (`97.8%` of F16), `16K` **`7,696.6 tok/s`** (`96.7%` of F16), `32K` **`7,399.6 tok/s`** (`96.4%` of F16).

- **Decode, S3 Offload & Multi-User `R=64` Scaling**:
  - *Files*: `src/kern/{ops,hc3_expert}.cuh`, `src/spec/{tree_ops,spec_step_runtime}.cuh`, `src/spec/dflash2_cuda.cu`.
  - *Files (offload/serve)*: `src/offload/{cpu_kernels,moe_stage_host,moe_stage_window}.cuh`, `src/serve/{gpu_backend,sched}.cpp`.
  - Added Q4/Q8 MMA64 kernels, AVX2 INT8 FITQ CPU offload lane, and closed-loop S3 waterfill.
  - Added prepped `lm_head` + fused argmax (`VX_FUSED_HEAD_ARGMAX=1`) and batched DFlash2 multi-user commit.
  - Added active `KvTier::Ram` host-RAM KV spillback with hoisted zero-overhead `!has_ram` 2-tier fast paths in `tree_qsa_attn*` and `qsa_attn_kernel`.
  - Unlocked single-GPU `R=64` at `m >= 5` while keeping `m=2..4` on fused `R=16` (`tc2_16816 + hc3`), preserving multi-GPU TP+EP `R=32/64` policies untouched.
  - Live RTX 3090 24GB Multi-User (`DFlash2 B=16`, `f16 KV`, `T=0.0`, lossless, `slots=16 ctx=4096`, Best-of-3 excl. warmup):
    - **`sparkDash structured_c16` (`N=2, 4`)**: `N=2` **`845.97`** (`ov 921.13`, `v0.5.0` `845.41`); `N=4` **`800.86`** (`ov 908.99`, `v0.5.0` `793.25`).
    - **`sparkDash structured_c16` (`N=8, 16`)**: `N=8` **`905.55`** (`ov 1,074.83`, **`+24.7% / +27.2%`** vs `v0.5.0` `726.16 / 844.92`); `N=16` **`886.08`** (`ov 1,063.45`, **`+18.7% / +20.2%`** vs `v0.5.0` `746.42 / 884.73`).
    - **`sparkDash code_c16` (`N=2, 4`)**: `N=2` **`729.48`** (`ov 803.89`, `v0.5.0` `726.49`); `N=4` **`721.48`** (`ov 849.04`, `+3.3%` vs `v0.5.0` `698.40`).
    - **`sparkDash code_c16` (`N=8, 16`)**: `N=8` **`794.50`** (`ov 994.96`, **`+16.9% / +20.1%`** vs `v0.5.0` `679.52 / 828.62`); `N=16` **`850.18`** (`ov 1,072.68`, **`+25.1% / +26.6%`** vs `v0.5.0` `679.86 / 846.93`).

- **5-Domain Adaptive Relaxed Acceptance** (`--mode fast` / `--relax auto`, keeping `--mode default` strictly lossless `0.0`):
  - *Files*: `src/spec/{prose.h,prose.cpp,sampler.h,sampler.cpp,vx_spec_gpu.cpp,spec_step_runtime.cuh,dflash2_cuda.cu}`.
  - *Files (serve)*: `src/serve/{selection_opts.h,openai.h,openai.cpp,cli.cpp,sched.cpp,gpu_backend.cpp}`.
  - Classifies each active window into 5 domains: `Prose → 0.10`, `Structured → 0.25`, `Code` fence → `0.45`.
  - Enforces **`0.0` strictly lossless** thresholds on `Json` / Grammar and `<think>` / digit-dense `Reasoning`.
  - Isolates `<think>...</think>` reasoning from the post-answer classifier and fixes code-fence boundary `brace_depth` leakage.
  - Routes `0.0`-threshold windows directly onto the zero-overhead plain-greedy fast path and fixes DFlash2 relaxed prose `gamma` calibration.
  - Explicit numeric `--relax <val>` preserves legacy 2-tier compatibility.

- **GitHub Issues `#28`, `#29`, `#30` Fixes**:
  - *Files*: `src/core/kv_mode.h`, `src/gpu/engine_impl.cuh`, `src/spec/spec_env_config.cuh`, `src/prefill/host_plan.h`, `src/serve/gpu_backend.cpp`.
  - *Files (plan)*: `src/plan/{vram_budget.h,vram_budget.cpp,ledger.cpp}`.
  - **`#28`**: Unified `kv_qjl_env_enabled()` across `engine_impl.cuh` and `spec_env_config.cuh` and synced `mp.mrope_sec` after `E` bind.
    - Fixes `--kv q4 --opt-in kv_q4` + `DFlash2` QJL sidecar mismatches (verified live on RTX 3060 and RTX 3090).
  - **`#29`**: Wired exact `kv_k16v8_bytes` / `kv_k8v4_bytes` into `VramBudgetInput` & `cur_kv_bytes()`, and added the `720 B/tok` Q4 QJL sidecar to `state_bytes()`.
    - Excluded embedded MTP tensors (`blk.<n_layer>.*` / `mtp.*`) from `count_rq_eligible_bytes()`.
  - **`#30`**: Accounted for DFlash2 `d2_pf_tap` (`C*5*H*2+4096`) across all `pf_workspace_bytes()` call sites and added a compact 1-buf `960 MB` S4 prefill floor step-down on 8 GB GPUs.

- **Verification**:
  - Windows `sm_86` & `sm_80` (`-DVX_WERROR=ON`) and Linux GCC 13 `-Werror` zero-warning builds.
  - **`13/13` CTest PASS** (including **`PASS 52–54`**), and **`vx gpu-kcheck --synthetic` `0 failure(s)`**.

---

## [0.5.0] - 2026-12-17

### Consolidated M1–M6 Milestone Release: Suffix Decoding 2.0, Asymmetric KV (`K16V8`/`K8V4`) + TurboQuant QJL, Radix `HiCache` L2 RAM / L3 NVMe, Single-GPU Async Overlap, S3 `S3-FIFO`/`LRFU` + Prefill Reuse, & HOBBIT / Runtime LoRA / Live Model Hot-Swap

- **M1 — Suffix Decoding 2.0 (`SharedSuffixPool`)** (`src/spec/suffix_drafter.h`, `src/spec/spec_step_runtime.cuh`, `src/serve/sched.cpp`):
  - Added a 256K-token hashed rolling `SharedSuffixPool` (`VX_SUFFIX_POOL=1` default) capturing cross-request and long-context (32K+) n-gram continuations with zero drafter VRAM.
  - Wired into `--no-drafter` and DFlash2 across both greedy (`T=0.0`) and lossless speculative sampling (`T>0`).
  - Live RTX 3060 12GB (`Qwen4-35B-A3B 4.2bpw`, `--no-drafter`) Python Code-Edit A/B (0 MB drafter VRAM, 100% lossless):
    - **`T=0.0`**: **`49.3 → 70.7 tok/s (+43.5%)`**; **`T=0.7`**: **`49.0 → 69.2 tok/s (+41.2%)`**.

- **M2 — Asymmetric KV (`KvMode::K16V8` / `KvMode::K8V4`) + TurboQuant 1-bit QJL on `KvMode::Q4`**:
  - *Files*: `src/core/kv_mode.h`, `src/kern/{kv_q4,ops,dense_ops,pf_ops}.cuh`, `src/spec/{tree_ops,spec_env_config,spec_step_runtime}.cuh`.
  - *Files (arch/gpu)*: `src/arch/ampere/{r5_mega_ampere.cuh,arch_pf_ops_hook.cuh,pf_attn_gdn_sm86.cu}`, `src/prefill/tpep_pf_ops.cu`.
  - *Files (engine)*: `src/gpu/{engine,engine_impl,engine_api,engine_kcheck}`.
  - Decoupled K and V KV traits across S1 decode, S2 speculative tree, R5 mega-kernel, S4 prefill (FA2 / Sparse / TP+EP TC), CoW paging, snapshots, and `gpu-kcheck`:
    - **`--kv k16v8 --opt-in kv_k16v8`**: K FP16 (zero attention-score error) + V Int8 (`-22.8%` KV bytes/token: `21,760 → 16,800 B/tok`).
      - `gpu-kcheck` relL2 `6.33e-03` (beats symmetric `Int8` `7.65e-03`).
    - **`--kv k8v4 --opt-in kv_k8v4`**: K Int8 (`8.1×` lower K RMSE than Q4) + V NVFP4 (`-56.6%` KV bytes/token: `21,760 → 9,440 B/tok`), `gpu-kcheck` relL2 `1.09e-01` (beats symmetric `Q4` `1.20e-01`).
    - **TurboQuant 1-bit QJL K-cache residual sketch** (`VX_KV_QJL=1` default on `KvMode::Q4`):
      - Compact `36 B/head` Rademacher-Hadamard 1-bit inner-product residual correction improving Q4 K-dot RMSE (`gpu-kcheck` `1.20e-01 → 1.18e-01`).
  - Live RTX 3060 3,426-token needle-in-a-haystack verification:
    - `k16v8` (`3.21s` vs `3.73s` F16), `k8v4` (`3.46s`), and `q4+qjl` all achieved **100.0% exact character-for-character match with `F16`**.

- **M3 — Radix `HiCache` L2 Host RAM Demotion + L3 NVMe Persistent Prefix Cache**:
  - *Files*: `src/serve/prefix_disk_cache.h`, `src/serve/{backend.h,gpu_backend.cpp,mock_backend.cpp,sched.h,sched.cpp,cli.cpp}`.
  - *Files (gpu/spec)*: `src/gpu/engine_impl.cuh`, `src/spec/{spec_engine.h,spec_step_runtime.cuh}`.
  - Under VRAM page pressure, LRU L1 VRAM Radix checkpoints demote seamlessly to **L2 Host RAM** (`--prefix-cache-ram MB` / `VX_PREFIX_CACHE_RAM_MB`, auto default).
    - Frees VRAM pages immediately while keeping prefixes hot for fast PCIe H2D restore.
  - Added **L3 NVMe Persistent Prefix Cache** (`--prefix-cache-dir DIR` / `VX_PREFIX_CACHE_DIR`, `--prefix-cache-max-gb GB` default `16`).
  - Uses atomic temp-file + rename `.vxp` format with model/KV `compat_hash` guard + FNV1a-64 integrity checksum, LRU disk cap eviction, and zero-VRAM/zero-RAM startup index warming.
  - Live RTX 3060 **Cold Server Restart** verification (3,426-token prompt across complete `vx serve` termination & restart):
    - **`3,426 / 3,426` tokens (`100%`) restored from NVMe (`142.4 MB` `.vxp`)**, TTFT **`1,919.5 ms → 357.8 ms (5.4× faster)`**, **100% bit-exact output parity**.

- **M4 — Single-GPU Async CPU Overlap Delivery Scheduler** (`src/serve/{sched.h,sched.cpp,openai.cpp,cli.cpp}`):
  - Dedicated FIFO async delivery worker thread (`VX_ASYNC_OVERLAP=1` default in non-reproducible mode; `--no-async-overlap` to disable) with per-window batched enqueue.
  - Offloads BPE detokenization, `<think>`/`<tool_call>` routing, `logprobs` JSON construction, SSE formatting, and HTTP queue push off the GPU-dispatch Scheduler thread.
  - Requests with custom stop strings stay synchronous for exact 0-overgen stop precision.

- **M5 — S3 VRAM L1 `S3-FIFO` / `LRFU` Cache Policies & S4 Prefill Expert Cache Reuse**:
  - *Files*: `src/offload/{market_dyn.h,market_dyn.cpp,moe_stage.h,moe_stage_host.cuh,moe_stage_window.cuh}`, `src/prefill/pf_engine.cuh`.
  - Integrated scan-resistant **S3-FIFO** (Small probation / Main core / Ghost direct-to-Main promotion, default in non-repro S3) into `MovingMarket` VRAM L1 dynamic eviction.
  - Integrated **LRFU** Combined Recency-Frequency (`VX_S3_EVICT=s3fifo|lrfu|val`, `VX_S3_LRFU_LAMBDA`) into `MovingMarket`.
  - Added **S4 Prefill → S3 Expert Cache Reuse** (`MoeStage::warm_from_prefill`, `VX_S3_PF_REUSE=1` default).
    - Feeds S4 prefill's per-layer expert routing histogram directly into S3 `p_use`/`p_short` and `MovingMarket` warmth so decode token 0 starts domain-warm.

- **M6 — HOBBIT Mixed-Precision Offload, Runtime GGUF LoRA (`--lora`, `/v1/lora`), & Live Model Hot-Swap (`/v1/models/swap`)**:
  - *Files*: `src/offload/hobbit.h`, `src/lora/lora.h`, `src/kern/lora_ops.cuh`, `src/gpu/{engine.h,engine_impl.cuh,engine_api.cuh}`.
  - *Files (serve)*: `src/serve/{http_server.h,http_server.cpp,openai.h,openai.cpp,cli.cpp}`.
  - **HOBBIT Mixed-Precision Expert Offload (`--opt-in hobbit`)**:
    - Routing-weight-adaptive precision tiering + on-the-fly GGML `Q4_0` shadow blob builder (`-47.1%` vs `Q8_0`, `-71.9%` vs `F16`/`BF16` DRAM bandwidth on low-weight tail misses).
  - **Runtime GGUF LoRA (`--lora <adapter.gguf>[:scale]`, repeatable, `GET/POST /v1/lora`, `vx ctl lora`)**:
    - Loads standard llama.cpp GGUF LoRAs across all 30 base quantization formats in both decode (`gemv`) and prefill (`pf_gemm`).
    - GPU-resident scale array enables live hot-scaling even inside captured CUDA Graphs.
  - **Live Model Hot-Swap (`POST /v1/models/swap`, `vx ctl swap <model.gguf>`)**:
    - `std::shared_mutex`-guarded zero-downtime runtime swap draining active requests and freeing 100% of old VRAM/RAM pools.
    - Loads the replacement model + optional LoRA on the same live HTTP port.
  - Verified live on RTX 3060 12GB swapping `Qwen4-35B-A3B 4.2bpw → 2.2bpw` (`HTTP 200`, `0` OOM, seamless `/v1/chat/completions` immediately after swap).

- **Verification**:
  - Windows CUDA `sm_86` (`-DVX_WERROR=ON`) **`13/13` CTest PASS** (including new **`PASS 48–51`** + `serve_protocol_fixture` M3 HiCache L1/L2/L3 + M4 Async Overlap + M6 LoRA & Hot-Swap suites).
  - **`vx gpu-kcheck --synthetic` `0 failure(s)`** across all 7 KV modes.

</details>

---

<details>
<summary><strong>Archived Releases: v0.3.0 – v0.4.2 (Quality Hardening, Anthropic API, DMTP &amp; Auto-TP)</strong></summary>

## [0.4.2] - 2026-12-17

### Lossless Grammar/Tool Jump-Forward, Native Anthropic Messages API (`/v1/messages`), & `Top-N-Sigma` / `XTC` Samplers

- **100% Lossless Grammar & Tool-Call Jump-Forward**:
  - *Files*: `src/serve/grammar.cpp`, `src/serve/sched.cpp`, `src/spec/spec_step_runtime.cuh`, `src/spec/sampler.h`.
  - Added `Grammar::forced_tokens(state, max_tokens)` with `O(1)` per-state memoized GBNF byte-DFA literal-span walking.
  - Supports optional JSON whitespace bridging (`single_forced_cp` + `optional_ws_bridge_cp`).
  - Added greedy longest-match tokenization via `VocabTrie::by_text`, eliminating full 248K-token trie scans during speculative recovery.
  - Integrated into **DFlash2**, **DMTP**, and **target-only (`--no-drafter`)** decode paths (`VX_GRAMMAR_JUMP=1` default, `0` disables; automatically bypassed in `Exact`/`Reproducible` modes).
  - Every forced token proposal is verified by the exact target model in `verify()`, keeping output 100% lossless.
  - Live RTX 3060 12GB (`Qwen4-35B-A3B 4.2bpw` offload) A/B on `sparkDash` Guided JSON:
    - `--no-drafter`: **EN `50.9 → 63.0 tok/s (+23.7%)`**, **KO `49.5 → 60.4 tok/s (+22.0%)`** (zero drafter loaded); DFlash2 EN `111.2 → 112.3 tok/s`.

- **Native Anthropic Messages API (`POST /v1/messages` & `POST /v1/messages/count_tokens`)**:
  - *Files*: `src/serve/anthropic.{h,cpp}`, `src/serve/http_server.cpp`, `src/serve/openai.{h,cpp}`.
  - Direct proxy-free compatibility with **Claude Code, OpenCode, Anthropic Python/TS SDKs, Cline, and Roo Code**.
    - Supports `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, `x-api-key` auth, and `anthropic-version`/`anthropic-beta` CORS headers.
  - Full support for `system` string/block arrays (`cache_control` accepted & `cache_read_input_tokens` mapped from Radix cache hits).
  - Full multi-turn `thinking` + `text` + `image` (base64/URL) + `tool_use` + `tool_result` blocks.
  - Supports `tools` (`input_schema`), `tool_choice` (`auto`/`none`/`any`/`tool` + `disable_parallel_tool_use`), and `thinking` (`enabled`+`budget_tokens`/`disabled`/`adaptive`).
  - Supports non-streaming JSON, Anthropic error envelopes, and exact `/v1/messages/count_tokens`.
  - Supports canonical typed SSE streaming (`message_start`, `content_block_start/delta/stop`, `thinking_delta`, `text_delta`, `input_json_delta`, `message_delta`, `message_stop`, `ping`).

- **`Top-N-Sigma` (`--top-nsigma`) & Exact-Marginal `XTC` (`--xtc-probability`, `--xtc-threshold`) Samplers**:
  - *Files*: `src/spec/sampler.{h,cpp}`, `src/serve/{cli,openai,ollama,anthropic}.cpp`.
  - **`Top-N-Sigma`** (`top_nsigma` / `top_n_sigma`): pre-temperature statistical logit tail cutoff (`max_z - n·σ`) suppressing high-temperature noise tails without curbing creativity.
  - Verified live on RTX 3060 Korean prose stress test at extreme `T=1.2` (`top_p=1, top_k=0, min_p=0`):
    - Foreign-script/garbage collapse dropped **`232 → 6 chars (-97.4%)`** while restoring fluent Korean prose.
  - **`XTC` (Exclude Top Choices)**: implemented via exact closed-form marginal distribution $P_{\text{final}} = (1 - p_{\text{xtc}}) P + p_{\text{xtc}} P_{\text{excluded}}$.
    - Guarantees 100% lossless speculative rejection sampling, exact `logprobs`, and `--mode reproducible` invariance.

- **Verification**:
  - Windows CUDA `sm_86` (`-DVX_WERROR=ON`) **`13/13` CTest PASS** (including new **`PASS 47`** and `serve_protocol_fixture` Jump-Forward + Anthropic `/v1/messages` + `top_nsigma`/`xtc` suites).

---

## [0.4.1] - 2026-12-17

### Opt-In Korean-Conversation-Only Soft English Prose Penalty (`--ko-en-penalty on|off|<val>`)

- **Simple Opt-In Toggle** (`--ko-en-penalty off|on|<0..10>|force[:<val>]`, `VX_KO_EN_PENALTY`, per-request JSON `"vx_ko_en_penalty"`):
  - *Files*: `src/spec/lang_guard.{h,cpp}`, `src/serve/{cli,gpu_backend,openai,sched}.cpp`, `src/spec/dflash2_cuda.cu`.
  - *Files (spec)*: `src/spec/{spec_env_config,spec_drafter_kernels,spec_step_runtime,dflash2_engine,side_drafter}.cuh`.
  - **Strictly `off` by default**: Zero extra VRAM, zero extra kernel launches, and 0% impact on English, coding, JSON, translation, or benchmarks unless enabled.
  - **Automatically Scoped to Korean Conversation Turns Only**: When enabled (`--ko-en-penalty on`, default strength `1.5`), inspects the active user turn.
    - Automatically steps aside (`0.0`, bit-exact) on non-Korean conversation tasks.
    - Exempts English/non-Korean prompts, coding/Python/C++/SQL/JSON/markup requests, explicit English/translation requests, and `"Respond in English"` system directives.
    - Also exempts Grammar/JSON Schema requests and Tool Calling.
  - **Acronyms, Brands & SI Units Preserved**: Builds a compact `30 KB` 1-bit mask (`en_soft_bits`) targeting generic lowercase/Title-case Latin prose words (`counter`, `dryer`, `shelf`, etc.).
    - Keeps ALL-CAPS acronyms (`AI`, `GPU`, `API`, `VRAM`, `TV`, `KTX`) and camelCase brands/units (`iPhone`, `OpenAI`, `mL`, `kWh`) 100% exempt.
    - Keeps SI units (`cm`, `kg`, `ml`, `ms`, `GB`), single letters, digits, code symbols, and Hangul 100% exempt.
  - **Bit-Exact Target + Drafter Alignment**: Bit-packs hard foreign-script ban (`bit 0`) and soft English penalty (`bits 1..15`, 0.01-logit steps) into a single 32-bit per-slot guard code.
  - Shared across Host first-token sampling, `SpecEngine` target head, `Native MTP`, `SideDrafter`, and `DFlash2`/`DMTP` (`d2_topk_stage1_*`) with zero CUDA graph re-capture overhead.
  - **Live Verification** (`RTX 3060 12GB`, `Qwen4-35B-A3B 4.2bpw` + `DFlash2`, `--lang-guard auto --ko-en-penalty on`):
    - 3 pure Korean prompts × 3 seeds (9 runs, `T=0.7`): **`foreign = 0`**; stray English prose leaks in `KO_story` & `KO_advice` reduced to **`0`**.
    - Total EN words fell `16 → 6` (including intentional parenthetical `Superposition`).
    - Throughput unchanged (`61.1 vs 60.7 tok/s`), and `RTX`/`GPU`/`VRAM`/`GB`/`AI` acronyms 100% preserved (`stray_en = []`).
    - Added `PASS 46` unit test suite (`13/13` CTest PASS under `-DVX_WERROR=ON`) and updated `docs/QUALITY_GUIDE.{md,ko.md}` & `docs/CLI_AND_ENV.md`.

---

## [0.4.0] - 2026-12-17

### Quality-First Precision Hardening (0 Foreign Leaks OOB), Unified `sm_80+` Prefill & Decode Kernels, OOB Lightweight `DMTP`, Dynamic `slot_lend`, 5.5× Faster Builds & Unified `--mode lossless|fast` (#20–#27)

- **5 Root-Cause Generation Quality & Precision Fixes** (#27):
  - *Files*: `src/serve/{cli,gpu_backend}.cpp`, `src/arch/ampere/{pf_imma_sm86,pf_attn_gdn_sm86}.cu`, `src/kern/dense_ops.cuh`.
  - *Files (spec/plan/docs)*: `src/spec/tree_ops.cuh`, `src/plan/vram_budget.cpp`, `docs/QUALITY_GUIDE{,.ko}.md`.
  - **Safe API Default Sampling**: Changed `vx serve` / `vx chat` defaults from unfiltered `T=1.0, top_p=1.0, top_k=0, min_p=0.0` to **`T=0.7, top_p=0.95, top_k=20, min_p=0.05`**.
    - Remains 100% overridable via CLI or per-request JSON.
    - Verified on live Korean + English audits: `4.2bpw` OOB foreign-script leaks dropped **`292 → 0`** (RTX 3060 & RTX 3090 `cjk=0, cyr=0, oth=0, fffd=0`).
    - `2.2bpw` OOB leaks dropped **`580 → 24`** (**`0`** with `--lang-guard auto`).
  - **Clean `Q8_0→FP16` / cuBLAS FP32-acc Dense Prefill Default**:
    - Switched `pf_imma_sm86.cu` default `VX_PF_Q8_MODE` from `2` (BF16 FWHT-128 per-row INT8, 512-pos KL `0.0744 / p99 1.14`).
    - New default is **`1` (Exact `Q8_0→FP16` HMMA, KL `0.0415 / p99 0.547`)** on `sm_86+` and **cuBLAS FP16→FP32-acc** on `sm_80`.
    - Keeps `VX_PF_Q8_MODE=2` as opt-in for peak prefill benchmarks (`9,163.3 tok/s` 4K on RTX 3090).
  - **Exact FP32/FP16 `Q × dequant(K_i8)` for `--kv i8`**:
    - Removed `dp4a Q-INT8` double quantization in decode (`dense_ops.cuh`), speculative verify (`tree_ops.cuh`), and default prefill (`pf_attn_gdn_sm86.cu`).
    - Restores full consistency with `ops.cuh` and achieves **`0` foreign leaks** on RTX 3090 `--kv i8`.
  - **Strictly Lossless `--mode default` Greedy Verify (`relax=0`)**:
    - Moved default-on greedy relaxed acceptance (`R=0.30, prose=0.10`) out of `--mode default` into **`--mode fast`** (or explicit `--relax 0.30` / `VX_DEFAULT_RELAX=1`).
  - **`VramBudget` Quality Guard**:
    - Raised Rung 3 `kv_f16_share` threshold (`0.08 → 0.14`) so 20–24 GB long-context runs preserve `f16 KV`.
    - Added **`VX_AUTO_VRAM_PLAN=lossless`** (retains target-lossless Rung 1–2 drafter/staging reclamation while blocking all automatic KV/dense/head downgrades).
  - Added bilingual **[Quality & Troubleshooting Guide](docs/QUALITY_GUIDE.md)** ([한국어](docs/QUALITY_GUIDE.ko.md)).

- **M1 — 9-TU Parallel No-RDC CUDA Build Split** (`CMakeLists.txt`, `src/gpu/engine*.cu`, #20):
  - Split monolithic `engine.cu` / `engine_kcheck.cu` into 9 parallel No-RDC CUDA translation units, cutting full builds **`~5.5×`** (`35–47 min → 6.75–8.85 min` even for dual-arch `sm_80+sm_86`).

- **M2 — Lossless `DFlash2 Q4=2` Rung 2 + Offload-Aware Adaptive Verify Depth** (#21, #27):
  - *Files*: `src/plan/vram_budget.cpp`, `src/spec/{dmtp_policy.{h,cpp},dflash2_cuda.cu}`.
  - Promoted target-lossless `DFlash2 Q4=2` into Rung 2 (`cur_cov < 0.75`, keeping 128K multilingual vocab).
  - Added offload-isolated `DmtpBucketEwma` (smoothly calibrated for S3 PCIe offload while preserving rock-steady All-VRAM RTX 3090 / A100 stability).

- **M3 — Dynamic Idle-Slot VRAM Lending (`slot_lend`)** (`src/serve/sched.{h,cpp}`, `src/gpu/kv_pool.{h,cpp}`, #22):
  - Dynamically lends idle request KV page tails (`KvPagePool::lent_tail_lo` + `reclaim_lent_cb`) to S3 dynamic expert caches.
  - Reclaims lent pages cleanly on demand before concurrent slot activation.

- **M4 & M4.5 — Audited `pf_hi` OOB Default & `sm_80+` Prefill Unification** (`src/arch/ampere/`, `src/prefill/`, #23, #24, #27):
  - Promoted audited `pf_hi` to `Mode::Default` across `sm_80+` (A100 / CMP 170HX / RTX 30·40·50) while strictly preserving 2-limb `hilo` in `exact`/`lossless`/`reproducible`/`--disable pf_hi`.
  - Unified `sm_80` (A100 / CMP 170HX) across Stage A5.2 FITQ IMMA, fused `hc_q8s_up_mix` (`mma.f32.f16`), and `Br=2` sorted-union sparse QSA (`mma.f32.f16`) without FP16-acc downgrades.
  - Verified OOB Pure Prefill (clean `Q8→FP16` HMMA default, `0 fail`):
    - RTX 3090 `4.2bpw`: **`7,714.9 / 6,992.2 / 6,818.9 tok/s`** (`4K/16K/32K`, **`2.64×`** vs v0.3.2 OOB `2,921`; opt-in `VX_PF_Q8_MODE=2`: **`9,163.3 / 8,160.0 / 7,908.6 tok/s`**).
    - RTX 3090 `5.1bpw`: **`6,903.8 / 6,376.6 / 6,248.4 tok/s`**; RTX 3060 `4.2bpw`: **`2,843.1 / 2,658.4 tok/s`** (`4K/16K`, **`+87.0% / +80.9%`** vs v0.3.2 OOB).

- **M5 — S3 Route-Plan Fusion & SM-Aware `R=1..31` Grouped-MoE FITQ Tiles** (`src/kern/fitq_hc3.cuh`, `src/offload/`, #25, #27):
  - Fused inline `shg` + 16-warp `FitqAct128` quant into S3 `k_route_plan` (`-120` launches/window), fused `prep_fitq_kernel`, and added 128T `flat_hbuf_to_hq`.
  - Added SM-aware `fitq_amp_nc_for_rows` (`R<=8 -> NC=2`, `R=9..31 -> NC=8` on `<=48` SMs / `NC=4, gy=96/128` on `>48` SMs RTX 3090/A100).
  - Verified on RTX 3090 350W `4.2bpw`:
    - Multi-request: **`C2 907.21`** (steady `863.01`, `+6.8%`), **`C4 895.48`** (`+3.2%`), **`C8 832.61`** (`+2.5%`).
    - `DMTP T=0.7`: EN/KO Code **`462.27 / 526.26`** (`+9.1% / +11.9%`), EN/KO Prose **`238.98 / 221.11`** (`+39.5% / +48.8%`).
    - `DFlash2`: EN Prose `T=0.7` **`263.12`** (`+46.0%`), KO Code `T=0.0` **`605.02`** (`+6.0%`), EN/KO Guided JSON **`370.23 / 356.53`** (`+9.6% / +6.1%`).
  - Verified on RTX 3060 12 GB OOB:
    - `4.2bpw` DFlash2: EN/KO Code **`157.80 / 218.68`** (`+20.1% / +32.7%`), EN/KO Prose **`99.80 / 83.50`** (`+19.0% / +8.7%`), EN/KO Guided JSON **`151.59 / 167.01`** (`+15.6% / +44.3%`).
    - `2.2bpw`: **`C8 1,032.30 tok/s` steady (`1,126.68` overlap-dec)**.

- **M6 — Safe `pf_slots + ws_lend` Coexistence & OOB Lightweight `DMTP` Diet** (`src/offload/`, `src/plan/vram_budget.{h,cpp}`, `src/serve/gpu_backend.cpp`, #26):
  - Enabled safe `pf_slots + ws_lend` coexistence (`pf_transient > 0` + `pf_min_prec=0.20` gate, RTX 3060 `R=1 +41.6%`).
  - Added target-lossless OOB Lightweight `DMTP` diet (`main-head=1`, `mtp_rows=4/8`, `mtp_resident=96/256`, `dflash2 q4=2`, `-426 MB` Native MTP VRAM).
  - Verified RTX 3090 `5.1bpw` `T=0.7`: KO Code **`437.08` (`+24.1%`)**, EN/KO Prose **`227.52 / 190.58`** (`+47.5% / +23.9%`).
  - Verified RTX 3060 `4.2bpw`: EN Struct **`231.59`**, EN/KO Prose `T=0.7` **`90.75 / 78.76 tok/s`**.

- **VoltaXceed Backports** (`PRs #34, #36–#39`, #27):
  - Unified `--mode exact|lossless|reproducible|default|fast` (`VX_MODE`, `src/serve/selection_opts.h`, `--mode lossless` supporting FITQ/NL4 `kcheck_compat` on `sm_80`/`sm_86`).
  - Backported `--route-tau` (`pf_route_tau_drop_kernel` + `tau_drop_slot`) and `--pf-far-topk`/`--pf-far-near`/`--pf-lastdead`.
  - Backported offload `chain7/chain6` MTP burst depth and `relax_tests_kernel` `want_pmax` certainty guard.
  - Verified Host & CUDA `sm_86` & Linux `sm_80+sm_86` `13/13` CTest PASS (`-DVX_WERROR=ON`, `PASS 45`), `gpu-kcheck 0 failure(s)`, `invariance 0 mismatch(es)`.

---

## [0.3.2] - 2026-12-16

### Same-GPU `DMTP` Direct Zero-Copy Mode (+9–23% `T=0.7`), Bit-Exact Fast Grammar-Guided JSON (+10–16%) & Verified RTX 3090 24 GB (350 W) Benchmarks (#19)

- **Same-GPU `DMTP` Direct Zero-Copy Default** (`src/spec/dflash2_cuda.cu`, #19):
  - Unified single-GPU `DMTP` (`draft_device == target_device && draft_device2 < 0`) with standalone `DFlash2` to default to `worker_on = false, early_l45_on = false`.
  - Eliminates unnecessary thread wakeup, 16-slot staging copies, and same-GPU stream/SM contention.
  - Keeps async worker + `early_l45` on dedicated aux-GPU and dual-GPU topologies (explicit `VX_DFLASH2_WORKER=1` still respected).
  - Verified on full-power **1× RTX 3090 24 GB (350 W, `Qwen4-35B-A3B` FITQ, `T=0.7` lossless)** — **`8/8`** wins across `5.1bpw` & `4.2bpw` EN/KO:
    - `5.1bpw`: EN prose **`141.5 → 154.3 tok/s` (`+9.1%`)**, KO prose **`125.3 → 153.8 tok/s` (`+22.8%`)**, KO code **`338.1 → 352.3 tok/s` (`+4.2%`)**.
    - `4.2bpw`: KO code **`408.1 → 470.2 tok/s` (`+15.2%`)**, EN code **`418.1 → 423.9 tok/s` (`+1.4%`)**.

- **100% Bit-Exact Grammar-Guided JSON Fast Path** (#19):
  - *Files*: `src/spec/sampler.h`, `src/serve/grammar.cpp`, `src/spec/spec_env_config.cuh`, `src/spec/spec_step_runtime.cuh`, `tests/serve_protocol_fixture.cpp`.
  - Added `is_allowed()` (O(1) cached or ~30 ns direct DFA byte step) and `copy_allowed_u32()` (~2 µs direct `uint64_t → uint32_t` bitset copy).
    - Added `unique_allowed_token()` (`std::countr_zero` scan) on `spec::Grammar` / `GbnfGrammar`, eliminating `15× 248 KB` mask expansions per round in `draft()`.
  - Added bit-exact **Lazy Greedy Grammar Walk** in `device_walk()` with per-batch `grammar_state` mask deduplication on fallback.
    - Skips `ensure_main_logits()`, `ds_row_in`, `ds_masks` H2D, `ds_build`, and `ds_walk` whenever unconstrained GPU `argmax` along the greedy path is already grammar-allowed.
  - Verified on **1× RTX 3090 24 GB (350 W, `T=0.0`, JSON Schema GBNF, 100% bit-exact)** — **`4/4`** wins:
    - `5.1bpw`: EN **`240.1 → 275.5 tok/s` (`+14.7%`)**, KO **`275.3 → 320.0 tok/s` (`+16.2%`)**.
    - `4.2bpw`: EN **`302.9 → 337.8 tok/s` (`+11.5%`, 96.7% of unconstrained Free JSON)**, KO **`305.0 → 336.0 tok/s` (`+10.2%`, med `+14.5%`)**.
  - Added exhaustive cold/warm bit-exact parity test `test_grammar_fast_helpers_exact_parity` (`serve_protocol_fixture`: `2,021 checks passed`).

- **Verified 1× RTX 3090 24 GB (350 W) Full `sparkDash` + `vx-prefill` Benchmark Tables** (`README.md`, `README.ko.md`):
  - `Qwen4-35B-A3B` FITQ `4.2bpw` (100% VRAM) / `5.1bpw` (`90–99.6%` VRAM): EN Struct `--no-relax` **`657.2 / 562.7 tok/s`**, KO Struct **`651.3 / 559.9 tok/s`**, EN Code **`605.9 / 498.8 tok/s`**.
  - Multi-Request `C2` **`886.2 / 770.1 tok/s`**; Pure Prefill `4K pf_hi` **`9,007 / 7,968 tok/s`** (`3.08× / 2.93×` over standard).

---

## [0.3.1] - 2026-12-16

### DFlash2 `M=32` Dual-Arch & Multi-Replica Spec/Serve Optimizations, Dynamic Low-VRAM & `KvMode::Q4` Suite, `sm_86+` High-Speed Prefill & Multi-GPU Guide (#14, #15, #16, #17, #18)

- **DFlash2 `M=32` Dual-Arch Kernels, Batched Flash-WMMA GQA, Multi-Replica Lookahead & Serve Zero-Malloc** (#14):
  - *Files*: `src/spec/{dflash2_engine.cuh,dflash2_cuda.cu,dmtp_policy.h,spec_step_runtime.cuh}`, `src/serve/{http_server.cpp,gpu_backend.cpp,sched.cpp}`.
  - *Files (multi)*: `src/multi/{engine_track.cuh,split_plan.cpp}`.
  - Added dual-arch `Q8` `M=32` Tensor Core projection kernels (`d2_q8_mm_m32_*`) with dynamic SMEM guards.
  - Added batched `d2_gqa_flash_wmma_batch_kernel` (unified with `kv_ring_mask` SWA wrapping).
  - Lifted multi-slot RTX 3060 12 GB `Qwen4-35B-A3B 2.2bpw` `DFlash2` throughput at `ctx=8192 (ring=4096)`:
    - `N=1` (`T=0.0`, lossless): **`243.19 tok/s` (`Q8`) / `264.61 tok/s` (`Q4=2`, `E[τ]=9.14`)**; `T=0.7`: **`213.94 tok/s`** (`E[τ]=8.53`).
    - Multi-user overlap-decode: **`327.07 tok/s` (`N=2`) / `309.10 tok/s` (`N=4`)**.
  - Added multi-replica drafter pooling (`VX_DFLASH2_DEVICE=0,1` comma-separated device lists) and dual-GPU async lookahead (`worker2` with exact batch-size non-truncation).
  - Added `TP-EP` planner pool-collision filtering, lazy L3 walk, async `TP-EP` commit, `TCP_NODELAY` + 64 KB SSE chunk coalescing, and zero-malloc steady-state decode.

- **Dynamic Low-VRAM Pareto Suite, `KvMode::Q4` (`--kv q4`), DFlash2 SWA Ring KV & Zero-Warmup Popularity** (#16, #17):
  - *Files*: `src/plan/{vram_budget.{h,cpp},vram_plan_cli.h}`, `src/kern/kv_q4.cuh`, `src/offload/qwen4_default_pop.h`, `src/spec/{dflash2_engine.cuh,dmtp_policy.h}`.
  - Replaced static GB cutoffs with model-footprint × available-VRAM Pareto planning (`VramBudgetPlan`, Rung 1–5) (`--vram-plan`, `VX_SIM_VRAM_GB`).
  - Automatically keeps Tier 0 uncompressed on surplus GPUs (A100 40/80 GB, CMP 170HX, small models).
  - Progressively enables compact DFlash2 (`host_emb`/`host_cb`/`Q4=2`/64K vocab, 16-row single-slot workspace diet), `KvMode::Int8`/`Q4`, and 1-buffer prefill on 6–12 GiB cards.
  - Added `KvMode::Q4` (`--kv q4`, `4-bit` KV cache with per-group FP16 scale+min).
  - Added DFlash2 Sliding-Window Ring KV (`kv_ring_mask` power-of-two ring capping drafter KV at `<= 4096` even on 8K–128K contexts).
  - Added embedded shape-guarded Qwen4-35B-A3B default expert popularity prior (`qwen4_default_pop.h`, gated strictly to `40L × 256E` in Default mode, `VX_NO_POP_CACHE=1` override).
  - Cuts cold-start S3 misses (`111.7 -> 92.7`) and lifts RTX 3060 `4.2bpw` `prose_c1` decode (`76.58 -> 80.34 tok/s`).

- **`sm_86+` High-Speed Prefill (Zero-cuBLAS IMMA + INT8 QSA) & Unified NVIDIA Arch Compatibility Matcher** (#18):
  - *Files*: `src/arch/ampere/{pf_imma_sm86.{h,cu},pf_attn_gdn_sm86.{h,cu},arch_pf_ops_hook.cuh}`, `src/core/cuda_arch_compat.h`, `src/prefill/host_plan.h`, `src/probe/probe_cuda.cu`.
  - Added `sm_86+` zero-cuBLAS INT8 IMMA dense/HC prefill kernels and `QSA` FlashAttention-2 kernels (`pf_attn_gdn_sm86.cu`, `pf_imma_sm86.cu`).
    - Includes `PfArchWsPolicy` workspace sizing and strict `sm_80` / `--mode reproducible` / `--mode exact` isolation.
  - Verified `vx-prefill --opt-in pf_hi` `4K F16` on RTX 3060 12 GB: **`2,658.4 tok/s`**, `0 failure(s)`.
  - Unified NVIDIA SASS/PTX architecture compatibility matching into `src/core/cuda_arch_compat.h` shared across `host_plan.h` and `probe_cuda.cu`.
  - Gated Ampere-specific `PASS 42.1c~e` tests cleanly for `CX_ARCH_PACK=portable`.

- **Multi-GPU `TP+EP` + `DFlash2`/`DMTP` Configuration Guide** (#15):
  - Added comprehensive optimal multi-GPU `TP+EP` + speculative decoding topology and tuning documentation (`README.md`, `README.ko.md`, `profiles/ampere/README.md`, `docs/MODELS.md`).

---

## [0.3.0] - 2026-12-14

### Pure-PCIe Auto-TP + DFlash2/DMTP Auto-Unlock, Distilled `B=16` Drafters, Next-Gen AVX2 FITQ-128 & Release CI / `vx pull` Hardening (#12)

- **Pure-PCIe Auto-TP & DFlash2 Co-Location Auto-Unlock** (`src/multi/split_plan.cpp`, `src/multi/engine_track.cuh`, `src/spec/dmtp_policy.h`, `src/serve/gpu_backend.cpp`, #12):
  - Ported VoltaXceed's **Pure-PCIe Auto-TP (`--stages auto`)** cost model and planner promotion.
    - Homogeneous multi-GPU PCIe rigs whose aggregate VRAM fits the model now automatically promote from `PP` to `TP+EP` (with Host-L3 AllReduce + multi-SM Zero-Bounce + S4 Skip-Own DMA).
  - Automatically unlocks co-resident **`DFlash2` / `DMTP`** speculative decoding with symmetric VRAM budget reservation across ranks and per-rank safe fallback.
  - Verified across 2× RTX 3080 Ti (PCIe), 1×/2× A100-SXM4-80GB (NVLink), and heterogeneous/multi-quant topology simulations (`vx-plan-fixture`, `vx-solo-fixture`).

- **Next-Gen `B=16` DFlash2 / DMTP Engine & Distilled Hugging Face Drafters**:
  - *Files*: `src/spec/{dflash2_cuda.cu,dflash2_engine.cuh,dmtp_policy.{h,cpp},spec_env_config.cuh,spec_step_runtime.cuh}`.
  - Unified checkpoint shape & active-vocab resolution (`resolve_active_vocab`, UTF-8 BOM-safe strict JSON parser).
  - Deferred `DFlash2Engine::init()` auto-vocab matching 128K EN+KO / 64K KO compact heads across `share/amperexceed/assets/`.
  - Added `Q4_0` runtime drafter quantization (`VX_DFLASH2_Q4`), Same-GPU Zero-Copy co-location on both **Linux & Windows**, and `B=16` horizon support.
  - Published distilled **`B=16`** drafters on Hugging Face:
    - [`karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16), [`karwin7664/Qwen4-35B-A3B-KO-DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16).
    - [`karwin7664/vx-p6-ko-dmtp-b16`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16) alongside [`karwin7664/vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3).

- **8-Wide AVX2 Rotated-Activation `FITQ-128` CPU Lane & Windows WDDM Offload Hardening** (`src/offload/`, #12):
  - Added AVX2 FWHT + `FITQ_T2..T5` rotated-activation CPU expert kernels (`11.9×` faster than scalar FWHT on RTX 3060 12 GB offload).
  - Hardened WDDM headroom / `VX_WDDM_POST_MARGIN_MB` guards.

- **`vx pull` Preset Repair, `vx-vision-fixture` GPU-Less CI Fix & Docs/Env Sync**:
  - Fixed 4 broken (`404`/`401`) `Qwen3.8-Flash-Next` presets in `scripts/vx_pull.py` (`flash-3.4bpw`, `flash-4.5bpw`, `flash-nl3`, `flash-dmtp`).
  - Added `flash-4.2bpw`, `flash-5.1bpw`, `flash-dflash2`, `flash-dmtp-b16`, `qwen4-dflash2-b16`, and `qwen4-dmtp-b16`.
  - Fixed `tests/vision_fixture.cpp` LRU cache test (`clear_cache()` before section `1b`) so GPU-less Linux CUDA Release CI containers (`build-ampere`) pass `13/13` CTest cleanly.
    - Eliminates spurious failures when CUDA ViT falls back to CPU.
  - Synced `src/core/env_registry.h` (`vx env`), `docs/CLI_AND_ENV.md`, `docs/MODELS.md`, `docs/ARCHITECTURE.md`, `README.md`, and `README.ko.md` (`13/13` CTest).

</details>

---

<details>
<summary><strong>Archived Releases: v0.1.0 – v0.2.0 (Initial Release, Vision, WDDM &amp; sm_86 Prefill)</strong></summary>

## [0.2.0] - 2026-12-12

### Ampere `sm_86` Prefill Throughput (+13–24% on 4K–16K, 6.02× on 1M Tight VRAM), 334× Vision LRU Cache, 4.17× HDD Load, Opt-in Async `ws_lend` & Community PRs (#4–#11)

- **FITQ MoE Prefill Correctness & `sm_86` Occupancy** (#4, #6, `4a0a750`):
  - *Files*: `src/arch/ampere/pf_fitq_imma_ampere.cuh`, `src/arch/ampere/arch_pf_ops_hook.cuh`, `src/kern/kv_q8.cuh`.
  - Fixed P0 stale `order[]` / `inv_pos` race & OOB in FITQ MoE prefill (`0` tail race across `6/6` deterministic 16K 24-token runs) (#4, `4a0a750`, thanks `@moamoa-code`).
  - Added finite-value guards on `kvfp8_code` / KV scale computation.
  - Packed `GuSmemLayout` for `FITQ_T2..T4` into `<= 50 KiB` shared memory (`static_assert` verified), doubling `sm_86` occupancy from `1 -> 2 CTAs/SM` (#6, thanks `@moamoa-code`).
  - Lifted RTX 3060 12 GB 4K prefill **`1,452.7 -> 1,642.7 tok/s` (+13.1%)** while reclaiming temporary workspace cleanly before growing.

- **Prefill Q8_0 Coalesced Dequant, Auto QSA `BC=32`, Mid-VRAM cuBLAS Tier & Tight Long-Context (`>= 512K`) Chunking** (#5, #11, `4a0a750`):
  - *Files*: `src/prefill/{tpep_pf_ops.{h,cu},pf_engine.cuh}`, `src/gpu/engine_pf_gemm.cu`.
  - Added coalesced `Q8_0 -> FP16` prefill dequantization and auto QSA `BC=32` on 100 KiB SMEM (`sm_86`) with max-shared carveout hardening (#5, thanks `@moamoa-code`).
  - Added mid-VRAM cuBLAS Tier-1 (`416 MiB` IMMA headroom guard), lifting RTX 3060 4K **`+5.3%`** and 16K **`+10.4%`**.
  - Clamped live VRAM `live_cap = cur_free - 144 MiB` *before* `pick_chunk_sub()` (avoiding lockstep `chunk`/`sub` halving under tight live VRAM) (#11, thanks `@moamoa-code`).
  - Added `{512, 1.38}` sub-chunk candidate + `sel_rows <= 64` + exact `idx_tc = false` (S1 v1) fallback on tight `>= 512K` budgets (`< 2.4 GB`).
  - Delivered **`6.02×` faster 1M prefill (`898 -> 5,411 tok/s`)** and `-52%` H2D traffic on 256K+DFlash2 with 4/4 Needle accuracy.

- **Vision Embedding SHA-256 LRU Cache (`334×` Hit Speedup) & `--vision-max-tokens` CLI** (#7, #10, `4a0a750`):
  - *Files*: `src/vision/vision_model.{h,cpp}`, `src/serve/{cli,gpu_backend}.cpp`, `src/core/env_registry.h`, `tests/vision_fixture.cpp`.
  - Added thread-safe bounded SHA-256 LRU cache for `VisionEncoder` (`VX_VISION_CACHE_ENTRIES`, default `16`, `0..256`) (#7, `4a0a750`, thanks `@moamoa-code`).
    - Cuts repeated image encoding **`11,887 -> 35.6 ms` (`334×`)**, hardened with raw `width×height` + actual `ran_cuda` cache keys.
  - Added `--vision-max-tokens N` (`[4, 16384]`) on `vx serve` and `vx chat` with explicit CLI > `VX_VISION_MAX_PIXELS` precedence (#10, thanks `@moamoa-code`).
    - Supports `< 64`-token lower bounds, upfront validation, and unit tests.

- **HDD Sequential Tensor-Pass Load (`4.17×`), Explicit `--load-threads` & Opt-in 8 GiB WDDM / Async `ws_lend` Tuning** (#8, #9):
  - *Files*: `src/offload/{market_dyn.{h,cpp},moe_stage_{host,numa,window}.cuh,engine_track.cuh}`, `src/gpu/engine{,_impl.cuh}.h`, `src/prefill/pf_engine.cuh`, `tests/close_fixture.cpp`.
  - Fixed `--load-threads` propagation via explicit `gpu::Config::load_threads_explicit` across all CLI/serve/spec/tier entrypoints (#9, thanks `@caffentrager`).
  - Added layer-wise sequential `gate`/`up`/`down` tensor-pass copy (`VX_HDD_SEQ_LOAD=1`, isolated dedicated loader thread with full multi-NUMA 3-pass first-touch).
    - Accelerates single-threaded HDD loads up to **`4.17×`**.
  - Added opt-in 8 GiB (`<= 9 GB`) Windows WDDM tuning (`VX_WDDM_S4_SUB`, default `0`; `VX_WDDM_GROW_FLOOR_MB`, default `1050`) (#9, thanks `@caffentrager`).
    - Wired consistently through deferred reservation and `pf_executor()`.
  - Added opt-in progressive async multi-wave `ws_lend` H2D fill (`VX_WS_LEND_ASYNC`, default `0`; `VX_WS_LEND_WAVE_MB`, default `128`) (#8, thanks `@moamoa-code`).
    - Cuts post-prefill TTFT by `-121 ms` to `-189 ms` (and `+7.2%` end-to-end on 2.3K -> 16-tok short replies).
  - Keeps startup lend full-sync with full lifecycle/UAF/drain/`free_after`/S5-tier/mixed-quant/startup-trial safety + unit tests.

- **Release CI & Benchmark Checksums** (`.github/workflows/release.yml`, `benchmarks/prompts/SHA256SUMS.txt`, `4a0a750`, `073c043`):
  - Reduced dual-arch Linux CUDA release workflow concurrency to `-DVX_NVCC_THREADS=1 -j 2` to prevent 16 GB runner OOM during `sm_80+sm_86` compilation.
  - Synced `sparkdash_ko/*_c16.json` checksums in `SHA256SUMS.txt`.

---

## [0.1.9] - 2026-12-12

### Native Qwen4 Vision / Multimodal Encoding (`mmproj` 27L ViT + 3D Interleaved M-RoPE), OpenAI/Ollama API Parity (`logprobs`, `echo`, Streaming `tool_calls`, `/metrics`) & Multi-GPU/FITQ Backports

- **Native Qwen4 / Qwen3-VL Vision Encoding**:
  - *Files*: `src/vision/{vision_types.h,image.{h,cpp},vision_model.{h,cpp},vision_cuda.{h,cu}}`, `third_party/stb/stb_image.h`.
  - Added full end-to-end multimodal image encoding for `Qwen4-35B-A3B` (`mmproj-F16.gguf` / `mmproj-BF16.gguf` / `mmproj-F32.gguf` / quantized `mmproj`).
    - Supports `--mmproj <file>`, `VX_MMPROJ`, auto-discovery beside the model, or embedded `v.*` tensors.
  - Includes `stb_image` decoding (PNG/JPEG/BMP/GIF/TGA/PNM) with SSRF-safe base64/`data:` URI parsing and `smart_resize` (`factor=32`, `VX_VISION_MAX_PIXELS`).
  - Includes antialiased Keys bicubic resampling, spatial-merge 2×2 patch packing, bilinear `align_corners=true` 2D learned position embeddings, and 2D Vision RoPE.
  - Includes 27-layer ViT (`gelu_pytorch_tanh`), post-LayerNorm, and 2×2 spatial patch merger (`mm.0 -> GELU -> mm.2 -> 2048`).
  - **Low-VRAM Block-Streaming CUDA ViT** (`src/vision/vision_cuda.cu`):
    - Streams ViT layers through a compact aliased scratch workspace (`< 128 MB` peak VRAM, freed immediately after encoding).
    - Uses dynamic `cuBLAS` Tensor Core FP16→FP32 GEMMs (with pure-CUDA FP16 GEMM fallback) and `O(N)`-memory tiled online-softmax FlashAttention.
    - Includes automatic multi-threaded CPU FP32 fallback — allowing even 8–12 GB GPUs running `Qwen4-35B-A3B` to process images without evicting LLM expert cache slots.
  - **Exact 3D Interleaved M-RoPE & Vision Embedding Injection**:
    - *Files*: `src/kern/{ops,pf_ops}.cuh`, `src/spec/tree_ops.cuh`, `src/prefill/pf_engine.cuh`, `src/gpu/engine_impl.cuh`, `src/spec/{spec_engine.h,spec_env_config.cuh,spec_step_runtime.cuh}`.
    - Implemented Qwen4 interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`) across QSA `Q`/`K`/`IQ`/pooled `IK` in S1/S2/S4 and embedded MTP kernels.
    - Zero overhead on text-only workloads (`mrope_pos == nullptr`).
    - Added persistent per-slot `mrope_delta` across multi-turn conversations and `SlotSnapshot` / `PrefixCheckpoint` save/restore.
    - Added vision embedding injection in `embed_kernel` across single-GPU, PP, TP+EP, and Hybrid topologies.
  - **Multimodal OpenAI / Ollama / CLI Integration** (`src/serve/{openai,ollama,sched,gpu_backend,cli}.cpp`, `src/cli/vx_main.cpp`):
    - Added OpenAI `/v1/chat/completions` `image_url` / `input_image` parts with anti-injection token-space `<|vision_start|><|image_pad|>...<|vision_end|>` splicing.
    - Added Ollama `/api/chat` & `/api/generate` `images` array + `/api/show` `"vision"` capability.
    - Added prefix-cache SHA-256 image isolation (preserving shared text system-prompt radix hits while preventing cross-image cache poisoning).
    - Added `vx chat --mmproj ... --image <path>` + interactive `/image <path>`, and `vx inspect <mmproj.gguf>`.

- **OpenAI / Ollama Serving Protocol Parity, `logprobs`/`top_logprobs`, `echo` & CLI Infrastructure**:
  - *Files*: `src/serve/{openai,ollama,http_server,sched,gpu_backend,cli}.cpp`, `src/cli/vx_main.cpp`, `src/core/{env_registry,parse_util}.h`, `scripts/vx_pull.py`.
  - Added OpenAI `logprobs` / `top_logprobs` (`0..20`) on `/v1/chat/completions` and `/v1/completions` (streaming & non-streaming) and `/v1/completions` `echo: true`.
    - Computes exact post-mask log-softmax across greedy, sampled, and speculative multi-token windows.
  - Backported incremental SSE streaming OpenAI `tool_calls` (with JSON fallback & GBNF support).
  - Backported `<think>` reasoning-block alignment without prompt prefill (`completion_tokens_details.reasoning_tokens`).
  - Added Prometheus `/metrics`, `GET /`, `GET /v1/models/:id`, Ollama `/api/ps`, and rich `/api/show`.
  - Added `vx env [--json FILE|-]` (central `vx::kPublicEnvVars` registry redacting `VX_API_KEY`) and `vx pull` (`scripts/vx_pull.py` with curated AmpereXceed presets & SHA-256 verification).
  - Added unified `src/gpu/cublas_loader.h` (shared across dense prefill, DFlash2, and CUDA Vision) and Windows UTF-8 `env_utf8`/`set_env_utf8`.
  - Added `.github/workflows/release.yml` and `.github/ISSUE_TEMPLATE/*`.

- **Multi-GPU, Offload, Prefill & Grammar P0/P1 Fixes** (`src/offload/`, `src/multi/`, `src/prefill/`, `src/serve/`, `src/spec/`):
  - Backported `FITQ-128` multi-GPU offload scalar CPU trap guard (`!any_fitq_layer` + `chunk_us0_layer = 2400.0`) and odd-rank Pure-EP S4 prefill fix.
  - Added `VX_DFLASH2_MODEL` + `--parallel pp` embedded MTP fallback and exact `hc_q8` BF16 dense savings accounting.
  - Added decoupled Hybrid suffix `tpep_stage` prefill `chunk`/`sub` (`est_tpep_ws` + `sub <= 4096` + `gch_compact_shape_ok`), Prefix-S3 Hybrid `Family 3b` + state-aware `stage_needs_cpu`, and asymmetric 2-GPU PP (`K >= 2`) L1 balance.
  - Fixed multi-GPU `vx-prefill --stages` over-reservation (plus PP & Hybrid `vx-prefill` dispatch) and P0 L1 pipeline overlap grammar suppression (`c.grammar != nullptr`).
  - Added `apply_first_token_lang_guard` policy-neutral radix logits, `strict_grammar_on_premasked`, and `allow_auto_128` for `C=16`.

- **New Automated Test Coverage & Live GPU Verification**:
  - *Files*: `tests/{vision_fixture,serve_protocol_fixture}.cpp`, `tests/test_vx_pull_offline.py`.
  - Added `vx-vision-fixture` (`1,066` checks): image decode, SSRF guards, smart_resize, bicubic, 3D M-RoPE, and synthetic mmproj ViT CPU+CUDA parity (`max_diff = 3.43e-05`).
    - Also tests OpenAI/Ollama multimodal, anti-injection, prefix-cache isolation, `logprobs`, and `echo`.
  - Added `vx-serve-protocol-fixture` and `vx-pull-offline` (`12/12` Host & CUDA CTest PASS under `-DVX_WERROR=ON`, `vx gpu-kcheck --synthetic` `0 failure(s)`).
  - Verified live end-to-end on RTX 3060 12 GB WDDM with `Qwen4-35B-A3B-KO-FITQ-4.2bpw` + `mmproj-F16.gguf` (`899.3 MB`):
    - Accurate shape/color/spatial-order & English/Korean OCR via OpenAI `/v1/chat/completions` (`logprobs` + `top_logprobs`, `55.3 tok/s`).
    - Multi-turn follow-up with `mrope_delta` + parked-slot reuse (`325/359` cached, `88.1 tok/s`).
    - Real high-res benchmark chart Korean OCR via Ollama `/api/chat`, and `/v1/completions` `echo` + `logprobs`.

---

## [0.1.8] - 2026-12-12

### 8 GB WDDM / Mixed-Quant `ws_lend` Fix, Windows Direct-Pin Load, S4 cuBLAS Margin & `Qwen4-35B-A3B` Popularity Asset (#2, Fixes #1)

- **Zero-Static-Slot & Mixed-Quant `ws_carve()` / `ws_lend()` / `grow_after_capture()`** (`src/offload/moe_stage_host.cuh`, `src/offload/moe_stage_numa.cuh`):
  - Fixed P0 bug where `ws_carve()` skipped size classes with `n_slots == 0` or `arena_bytes == 0`.
    - Previously starved 2 of 3 expert size classes on mixed-quant GGUFs (`UD-Q4_K_XL`) or all classes on tight 8 GB WDDM GPUs.
  - Now proportionally allocates across all non-resident RAM-backed size classes (`!have[i] && host_ptr[i]`) with Pass 2 greedy tail packing.
  - Restored `prepare()`'s `uniform_prior` layer round-robin tie-breaker (`ea < eb`) in `grow_after_capture()` and `ws_lend()`.
  - Ensured `ws_lend()` tops up remaining empty lent slots in descending `p_use` order after every prefill cycle.
  - Guarded `static_excl` (`!has_future_dynamic`) so deferred `ws_lend`/`grow` dynamic slots retain demand-landing and G2 promotions.

- **8 GB Windows WDDM Cap, Direct-Pin Chunk Loading & S4 cuBLAS Headroom** (`src/gpu/engine.h`, `src/offload/moe_stage_{host,numa}.cuh`, `src/offload/engine_track.cuh`):
  - Raised `wddm_proc_cap_bytes()` default from `0.765` (`6.57 GB`) to `0.865` (`7.43 GB / 7,086 MiB` on 8 GiB, overridable via `VX_WDDM_CAP_FRAC` in `[0.50, 0.95]`).
  - Lowered `wddm_post_mb` from `380 → 256 MB` and added Windows direct `<= 256 MiB` `cudaHostAllocMapped` chunk pinning (`VX_WIN_DIRECT_PIN=1` default).
    - Eliminates 2× host RAM spikes and pagefile thrashing during model load.
  - Raised single-stage `<= 18 GiB` default `grow_margin_mb` from `0.0 → 64.0 MB`, preventing multi-class arena padding from starving `tpep_pf_ops.cu`'s cuBLAS dense prefill scratch buffer.
    - Lifted RTX 3070 8 GB prefill: `1,324 → 1,568 tok/s` (4K), `1,308 → 1,559 tok/s` (16K).

- **Empirical `Qwen4-35B-A3B` Popularity Profile** (`assets/qwen4_popularity.txt`, `src/serve/gpu_backend.cpp`, `src/spec/vx_spec_gpu.cpp`):
  - Added `assets/qwen4_popularity.txt` (`40L × 256E = 10,240` exact integer routing counts from 20 `sparkDash` EN + `sparkDash-KO` transcripts totaling `11,359` tokens).
    - Top-15% covers `57.6%`, top-25% covers `73.0%`; auto-resolved for `Qwen4-35B-A3B` and verified in CI install layout.

- **Verified RTX 3070 8 GB & RTX 3060 12 GB WDDM Results**:
  - RTX 3070 8 GB `UD-Q4_K_XL` (`--ctx 16384 --slots 1`, 10-prompt `sparkDash` EN+KO Best-of-3):
    - Decode: Default `relax` ON **`39.46 → 69.62 tok/s`** (**+76.4%**), Lossless `--no-relax` `T=0.0` **`37.12 → 68.51 tok/s`** (**+84.6%**), `T=0.7` lossless **`63.63 tok/s`**.
    - Long-ctx & zero-arena: `5.5K` Post-Prefill Decode **`37.62 → 52.93 tok/s`** (**+40.7%**); true `arena_bytes == 0` (`--expert-vram-gb 0`) **`27.09 → 53.56 tok/s`** (`ws_lend` `0 → 1,317` slots / `2.75 GB`).
    - Pure Prefill `4K/5.5K/16K/32K`: **`1,568 / 1,529 / 1,559 / 1,536 tok/s`**.
  - RTX 3070 8 GB `FITQ-4.2bpw`: OOB `relax` ON **`113.98 tok/s`**, lossless `T=0.0` **`112.69 tok/s`**, `T=0.7` **`98.69 tok/s`**, WDDM `6.57 → 7.43 GB` **`91.80 → 108.86 tok/s`** (**+18.6%**).

### AmpereXceed `sm_80` / `sm_86` Release Readiness — A100 SXM4 NVLink & RTX 3060 12GB Offload Optimization

- **8-Wide AVX2 Rotated-Activation CPU Expert Lane for `FITQ_T2..T5`** (`src/offload/cpu_kernels.cpp`, `tests/quant_30fmt_fixture.cpp`):
  - Replaced scalar 128-point FWHT fallback with once-per-chunk rotated activation (`R_128^T R_128 = I_128`) and 8-wide `__m256i` vectorized `decode_step`.
    - Covers all 6 `FITQ` formats (`FITQ_T2..T5`), registered in `fast_gu()` and `fast_down()`.
  - Cut RTX 3060 + Threadripper 2970WX `FITQ_T4` CPU chunk latency **`11.9×`** (`2,499.7 us → 210.9 us/row`).
    - Eliminates deadline timeouts (`0` skipped across `>1.1M` chunks) and raises CPU miss absorption to `48–52%`.
  - Verified bit-exact `T=1 vs T=3` thread invariance (`inv=0`) and `<3e-6` relative parity across all 6 `FITQ` formats in `vx-quant-30fmt-fixture`.

- **Windows WDDM Stability, Clean Shutdown & Offload `DFlash2`/`DMTP` Auto-Tuning** (`src/gpu/engine_impl.cuh`, `src/offload/{engine_track,moe_stage_numa}.cuh`, `src/serve/gpu_backend.cpp`):
  - Fixed Windows exit double-free crash (`0xC0000005` in `_aligned_free`) on S3-borrowed host pool pointers.
    - Added `bytes == 0` guard in `host_pool_free` / `st_pool_free` + pointer reset in `unload()` / `destroy_runtime()`.
  - Enforced Windows WDDM non-paging process ceiling (`wddm_proc_cap_bytes`) + post-margin inside `grow_after_capture()`, restoring full PCIe Gen3 x16 `13.11 GB/s` bandwidth.
  - Lifted RTX 3060 4K pure prefill **`3.15×`** (`483 → 1,520.1 tok/s`, `16K pf_far 1,639.5 tok/s`) and slashed `TTFT` from `3.88 s → 214–301 ms`.
  - Unlocked automatic `DFlash2`/`DMTP` draft depth on non-all-VRAM offload GPUs (`auto_draft_nodes = min(block_size - 1, window_rows - 1)`).
    - Reaches `7` on `R=8` 12 GB GPUs (`+62%` OOB speedup to `252.2 tok/s`).
  - Reserved `DFlash2` footprint on `<=13.5 GB` GPUs via `s3:reserve_gb` and prevented sequential-MTP `DepthRule::default_16g()` from clipping single-pass parallel `DMTP`.

- **2× A100 SXM4 NVLink `DFlash2`/`DMTP` Fixes & Verified `sparkDash` Sweeps** (`src/spec/`, `src/serve/gpu_backend.cpp`, `benchmarks/prompts/qwen4_35b/{sparkdash,sparkdash_ko}/`):
  - Fixed `2× NVLink` standalone `DFlash2` deadlock and auto-skipped unused `@embedded` MTP weights under standalone `VX_DFLASH2_MODEL` (saving `~0.8 GB` VRAM).
  - Added grammar-aware `DMTP` drafting + `sparkDash` / `sparkDash-KO` benchmark prompt suites with `72/72` verified `SHA256SUMS.txt` entries.
  - Verified `1×` & `2× A100-SXM4-80GB`:
    - `Qwen4-35B`: up to `799.8 tok/s` strict `C1`, `1,314 tok/s` `C8`, `18,952 tok/s` `16K` prefill.
    - `Flash-Next 125.7B`: up to `552.5 tok/s` `C1`, `819.6 tok/s` `C8`, `11,888 tok/s` `16K` prefill.
  - Verified `RTX 3060 12GB`: `Qwen4-35B 4.2bpw` up to `252.2 tok/s` `DFlash2`, `102.4 / 100.5 tok/s` EN/KO Prose `@embedded MTP`, `219.1 tok/s` `C2`, `1,639.5 tok/s` `16K` prefill.

### Upstream Sync: `Qwen4-35B-A3B`, GGUF-Native `FITQ-128`, `DMTP-v3`, `--lang-guard` & Reproducible Prompt Suites

- **Native `Qwen4-35B-A3B` (`40L / H=2048 / 256E-K8 / d.ff=512`) & 38-Format `FITQ-128` (`FITQ_T2..T5`, types `58..63`)**:
  - Backported generalized `qwen4exp` model topology (`Qwen3.8-Flash-Next` + `Qwen4-35B-A3B`), `@embedded` MTP drafters, and community third-party Qwen4 GGUF compatibility.
  - Added `minja` Jinja2 `sort` filter and fragmented-VRAM `grow_after_capture()` backoff.
  - Added all 6 GGUF-native FITQ-128 Hadamard-trellis formats (`src/quant/fitq.h`, `src/kern/fitq_kernels.cuh`) across CPU reference, GPU dense GEMV, HC3 MoE, and S4 prefill.

- **Qwen4 `DMTP-v3` (`L20/24/28/32/36` `attn_mix` Taps), Prompt-Aware `--lang-guard` & `Q8_0` DFlash2/DMTP**:
  - Added Qwen4 5-layer `attn_mix` tap capture, `assets/qwen4_ko_vocab64k_ids.txt`, and `d2_embed_q8_0_kernel` / `d2_dequant_q8_0_to_f16_kernel`.
  - Added `--lang-guard off|auto|force` (`VX_LANG_GUARD`) / `--ban-mask <file>` (`src/spec/lang_guard.{h,cpp}`) across target and speculative drafters.

- **Reproducible Prompt Suites & Host CI** (`benchmarks/`, `.github/workflows/ci.yml`, `SECURITY.md`, `docs/{MODELS,PRECISION_MODES,CLI_AND_ENV}.md`):
  - Added 59 committed `.tok`/`.json` benchmark prompts with `SHA256SUMS.txt` and `eval_kl_bootstrap.py`.
  - Added host-only GitHub Actions CI (`-DVX_CUDA=OFF -DVX_WERROR=ON`) and split precision/CLI/model documentation.

---

## [0.1.7] - 2026-12-05

### Security, Parser & Runtime Safety Hardening (30-Round 4-Domain Audit) & Native DMTP

- **HTTP/1.1, WebSocket, Chat Template (`minja`), Grammar (`vx_gbnf` / `vx_json_schema_to_grammar`) & Runtime Hardening**:
  - Added monotonic pre-auth header deadline (`header_read_timeout_ms`, default 10 s), RFC 9112 §6.3 zero-length body handling, pre-DOM JSON key/node caps, and SSE backlog caps.
  - Added `minja` cumulative work budget & depth caps, `vx_gbnf` / schema depth/rule budgets, and load-time PLE/GDN/Safetensors bounds checks.
  - Added `VX_WERROR=ON` CUDA warning promotion, `vx fetch-mtp` origin-scoped `HF_TOKEN` & atomic `.part` verification, and `share/licenses/<brand>/` install rules.

- **Native DMTP (`T1`-Conditioned Parallel Continuation) Drafter Support** (`src/spec/dflash2_*`):
  - Auto-resolves `model.safetensors`, `model-00001-of-00001.safetensors`, or direct `.safetensors` paths.
  - Auto-detects `mtp_prefix_conditioner.linear_fc.weight` (`norm1`, `norm2`, `linear_fc`).
  - Added single-pass fused `M=1` Q8 GEMV + residual kernel (`d2_q8_gemv_add_kernel<4>`, `0` SMEM, `0` split-K, in-place residual add into slot 1) with clean FP16 fallback.
  - Added CUDA-Graph `M = B - 2` (`T2..T7`) continuation drafting (`run_draft_block_dmtp_staged`).

- **Async P2P / Worker-0 Pipelining, `T1` Confidence Gate & Discrete Bucket-Aware Cutoff**:
  - *Files*: `src/spec/dflash2_bridge.h`, `src/spec/dflash2_stub.cpp`, `src/spec/dflash2_cuda.cu`, `src/spec/spec_step_runtime.cuh`.
  - Stages Native MTP pass-0 post-norm `mixed` hidden state asynchronously via GPU-to-GPU `cudaMemcpyPeerAsync` (with automatic pinned host fallback, `VX_DMTP_P2P`).
  - Overlaps DMTP draft execution on `Worker 0` (`kick_dmtp_async`, `VX_DMTP_EARLY_KICK`) with `ple_ahead_new`, `TreeBuilder`, and suffix matching.
  - Added `T1` confidence gate (`VX_DMTP_MIN_T1_P=0.55` / `VX_DMTP_MIN_T1_P_RELAX=0.40`) so low-confidence prose windows fall back to fast sequential Native MTP passes.
  - Added discrete CUDA-Graph bucket-aware cutoff (`R ∈ {2, 4, 8, 16}`, `VX_DMTP_BUCKET_COST=1`) and full-block option (`VX_DMTP_FULL=1`).
  - Fixed `cap_dmtp` so `VX_PROSE_CAP3=1` does not truncate single-pass DMTP budgets.

- **Long-Context `max_context` Propagation Fix & Multi-Slot GPU-Batched DMTP (`N = 1..8`)**:
  - *Files*: `src/spec/dflash2_{bridge.h,stub.cpp,engine.cuh,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`.
  - Fixed a pre-existing pipeline initialization bug where `dflash2_init_session(mf)` ran before `MultiEngine` attached `E`.
    - Previously clamped `max_ctx = 4096` and disabled DFlash2/DMTP for `pos >= 4096`; now propagates `cfg.max_context` directly (`max_ctx_hint`).
  - Added multi-slot GPU-batched DMTP (`kv_slots <= 8`, per-slot KV cache pool with automatic free-VRAM budget guard, batched T1 conditioner, and block-isolated GDCC).
  - Includes L2-friendly batched sliding-window GQA, single-pass `N × (B-2)` 64K Q8 LM-head, parallel `N`-CTA CandidateSelector, and amortized shared-window cutoff.
  - Preserves the `N == 1` slot-0 CUDA-Graph fast path 100% untouched; verified bit-exact lossless `fnv1a` parity across `N = 4` concurrent requests (`256/256` tokens).

- **Phase 1C–3 DMTP Serving Optimization, S4 Tensor-Core 5-Layer Tap Prefill & Contiguity Hardening**:
  - *Files*: `src/spec/dflash2_{bridge.h,stub.cpp,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`, `src/prefill/pf_engine.cuh`.
  - *Files (cli/scripts)*: `src/cli/vx_main.cpp`, `src/serve/cli.cpp`, `scripts/cx_verify.sh`.
  - **S4 Tensor-Core Prefill 5-Layer Tap Capture (`VX_DFLASH2_S4_PREFILL=1`)**:
    - Captures `L5/15/25/35/45` HC-mean taps directly inside S4 chunked prefill (`d2_pf_tap` + `pf_tpep_allgather_hyper`).
    - Cuts `12K` TTFT `4.46×` (`26.25 s → 5.89 s` on 4× V100) with verified `S1 == S2` `0 mismatches` across odd prompt lengths (`257`, `513`, `2,051`, `4,099` tokens).
  - **Zero-Overhead Auto-Fallback at High Concurrency (`VX_DMTP_BATCH_MIN_CAP=4`) & `MTPHID1` Capture (`VX_DFLASH2_DUMP_MTP_HID=1`)**:
    - Automatically bypasses D2H/ingest with zero overhead (`dmtp_multi_bypass`) during `N >= 4` / low-cap Native MTP fallback (`N=4` `498.37 tok/s`, `N=8` `551.89 tok/s` on 4× V100).
  - **Serving Contiguity & Edge-Case Hardening**:
    - Added `dflash2::invalidate_req()` and per-slot KV contiguity tracking (`slot_kv_valid`/`slot_kv_end`).
    - Wired across `load_slot_local()`, `restore_prefix_checkpoint()`, `prefill_hch()`, `step_certain()`, and `N >= 2` single-slot bypass.
    - Preserved multi-slot DMTP slot 0 in `worker0` across `N=2 → N=1` transitions and separated non-chain single-request disarm from `multi_bypass`.
    - Added `vx --version`/`-V` aliases and portable `cpu_pause()`.
    - Verified `vx bench --mode reproducible --check-invariance --cancel-after 8 --turns 2` (`0 mismatch(es)`) and ASan+UBSan (`9/9 CTest`).
  - *Experimental status*: activated automatically only when `VX_DFLASH2_MODEL` points to a DMTP checkpoint; standard Native MTP and `4+1` DFlash2 paths are completely unchanged.

### 한국어 요약 (`Unreleased` — 실험 기능 및 서빙 하드닝)

- **DMTP (`T1` 조건부 병렬 드래프터) 최적화(Phase 1C–3), S4 텐서 코어 5-레이어 탭 프리필 및 서빙 연속성 하드닝**:
  - `VX_DFLASH2_MODEL`에 DMTP 체크포인트(`mtp_prefix_conditioner.*`) 지정 시 자동 활성화되며 기존 Native MTP 및 DFlash2 경로에는 영향이 없음.
  - `M=1` 전용 퓨즈드 Q8 GEMV+Residual 커널, Pass 0 `mixed` 비동기 P2P/고정 메모리 스테이징 + `Worker 0` 조기 발사(`kick_dmtp_async`) 적용.
  - `T1` 신뢰도 게이트(`VX_DMTP_MIN_T1_P`), 이산 버킷(`R=2/4/8/16`) 컷오프(`VX_DMTP_BUCKET_COST`), 장기 컨텍스트 `max_ctx` 전파 수정 및 멀티슬롯 배치 DMTP(`N=1..8`) 구현.
  - S4 텐서 코어 프리필 5-레이어 탭 추출(`VX_DFLASH2_S4_PREFILL=1`, `12K` TTFT `4.46×` 단축, 홀수 길이 `257/513/2,051/4,099` `0 mismatches`) 구현.
  - `N >= 4` 무오버헤드 자동 폴백(`VX_DMTP_BATCH_MIN_CAP=4` + `dmtp_multi_bypass`) 및 `dflash2::invalidate_req()` 기반 Radix/스냅샷 복원·`N=2→N=1` 전환 KV 연속성 보호 반영.
  - `--mode reproducible --check-invariance` `0 mismatch(es)` 및 ASan+UBSan `9/9 CTest` 검증 완료.

---

## [0.1.6] - 2026-12-01

### Generalized Hybrid / Multi-Group `StageGroup` S4 Prefill, `TP+EP`/`Hybrid` Radix Prefix Cache, Multi-Island NVLink Planner & `1.5–16 bpw` Kernel Backport

- **Generalized Hybrid / Multi-Group `StageGroup` Tensor Core S4 Chunked Prefill**:
  - *Files*: `src/prefill/pf_engine.cuh`, `src/prefill/engine_track.cuh`, `src/spec/prefill_bridge.h`, `src/spec/spec_step_runtime.cuh`.
  - *Files (multi)*: `src/multi/multi_engine.{h,cpp}`, `src/multi/split_plan.cpp`.
  - Enabled full Tensor Core S4 chunked prefill across arbitrary ordered `StageGroup` chains (`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`).
    - Implemented via `run_hch_prefill_hybrid()` and multi-rank `PfPipe::Stage` (`in_done_ranks` / `in_rec_ranks`, `pp_rank`, `pp_is_sender`, `balanced_passes`).
  - Uses double-buffered NUMA-local pinned host staging (`pipe.host_link = true`, zero cross-group P2P DMA, strict `AMD-Vi`/`VT-d` IOMMU safe) for inter-group 1-to-W broadcast.
  - Preserves per-group NVLink P2P or Host-L3 `PfTpEp` AllReduce (`MultiEngine::group_tp_ep_host_link()`).
  - Supports synchronized terminal multi-rank `VX_S4_MTP_BATCH` and non-terminal `TP+EP` head/workspace guards.
  - Preserves **zero deferred S4 reservation** (`prefill_workspace_bytes = 0`, `ws_lend` disabled at load) on Hybrid prefix `PP` stages and `TP+EP` ranks.
    - Keeps **100% decode expert VRAM residency (`0` misses)** intact.
  - Lazily sizes S4 workspaces within live free VRAM with automatic `PfWorkspaceOom` fallback down to `chunk = 128`.

- **Copy-on-Write Radix Prefix Cache & Multi-Rank Snapshots on `TP+EP` and `Hybrid`** (`src/serve/gpu_backend.cpp`, `src/spec/spec_step_runtime.cuh`):
  - Unlocked CoW Paged KV + Radix Prefix Cache + GDN/MTP prefix checkpoints (`info_.radix_cache` & `info_.snapshots`).
    - Enabled across both pure `TP+EP` and `Hybrid` modes (`paged_ckpt_ok = se_->paged_kv_enabled()`).
  - Fixed `restore_prefix_checkpoint()` to restore `n_mtp` & `pend` across all `m_tp_active` terminal `TP+EP` ranks.
    - Added explicit `cudaStreamSynchronize(stg->E->st)` after `install_request_kv_pages`.
  - Fixed `slot_regions()` / `mtp_regions()` to index `d_pend` by `pend_stride()` instead of `Rm + 1` for safe multi-slot serving when `pend_cap > Rm + 1`.

- **Multi-Island NVLink + Mixed-PCIe Topology Planner, Multi-Group `TP+EP` Chaining & NVLink-Aware DP Replicas** (`src/probe/probe_cuda.cu`, `src/multi/`, `src/spec/`, `src/serve/`):
  - Queries per-GPU active NVLink remote PCI bus IDs via runtime `nvmlDeviceGetNvLinkRemotePciInfo_v2` (with legacy fallback).
  - Evaluates `PairTopo::NvLink` after `measure_p2p_pair_bandwidth()` (with corrected `4.0 * bytes` bidirectional byte accounting).
  - Requires direct NVLink remote-PCI match or sustained NVLink P2P bandwidth (`>= 40 GB/s` bi-dir or `>= 28 GB/s` uni-dir).
    - Prevents disjoint NVLink islands from being misclassified across PCIe.
  - Generalized `ParallelMode::Hybrid` to arbitrary ordered `StageGroup` sequences (`PP` size `1` and `TP+EP` size `W ∈ {2, 4, 8}` in any order).
    - Uses dedicated per-group `TpLaunchPool`s, non-terminal `TP+EP` `s7` forward handoff, and group-level L1 wavefront (`VX_L1_PW`) overlap.
  - Added explicit `--parallel hybrid --split CUTS@G0+G1+...` CLI syntax (e.g., `--split 24@4+4`, `--split 27@2+2`, `--split 10,29@1+2+2`).
  - Added exact CPU-side `PlanIn::spec_measure_tp_fn` S2 sizing (`PASS 33.7`) and `K = 8` dense TP sharding parity (`hc_count = 4`).
  - Extracts maximal NVLink cliques (`find_nvlink_islands`) over the full GPU pool before subset truncation.
    - Evaluates Single-Clique `TP+EP`, Multi-Island `Dual TP+EP`, Clique-Aware `Hybrid`, `PP + Dual TP+EP`, and `PP` under calibrated headroom.
    - Verified `0 / 60` suboptimal full-VRAM `PP` fallbacks across 60 simulated topologies.
  - Preserves NVLink islands intact under `--replicas N` via `group_dp_replicas_by_topology()`.

- **Full Precision-Spectrum (`1.5–16 bpw`) Host AVX2 & Dense GPU Kernels + Multi-Stage Offload Margin** (`src/offload/`, `src/kern/dense_expert.cuh`):
  - Replaced scalar `quant::dequant_row` fallback in `gu_rows_t` with bit-exact inline AVX2 decoders `dec_q4k`, `dec_q5k`, and `dec_q6k`.
    - Verified `0.000e+00` max abs; EPYC single-core speedups `7.46×` / `5.48×` / `11.96×`.
  - Added `DN4<T_BF16>` and `DN4<T_F16>` (`GB=256, AL=4, NC=17`, `44.16 KB` SMEM `< 48 KB`) to v4 `expert_down4_kernel`.
  - Raised post-capture multi-stage `s3:grow` VRAM reserve from `96 / 32 MB` to `192 / 128 MB`.
    - Prevents `check_link()` `probe_alloc` OOM failures on tight high-bit multi-GPU offload pipelines.

- **Verification** (`tests/plan_fixture.cpp` `PASS 33.1–33.8`):
  - Host-only (`-DVX_CUDA=OFF -DVX_WERROR=ON`) and CUDA (`-DVX_WERROR=ON`) builds pass with `0` warnings, `CTest 9/9 PASS`, and `vx sim` (`21/21` rigs, `0` violations).
  - Live `6× Tesla V100` (`sm_70`, `2 PIX x8 + 4 NV2`, `1,053 MHz`) validation via **VoltaXceed v0.1.6**:
    - `Dual TP-2 -> TP-2` (`NL3-CNY256`) 4K Hybrid S4 prefill **`2,516.4 tok/s`** (`0` misses, **`25.4×`** vs S1) + decode **`231.85 tok/s`** (`0 mismatches`).
    - `vx serve` `N=4` SSE + Radix Prefix Cache + mid-stream abort recovery: `TP+EP-4` (`7.059 s -> 1.430 s`, **`4.94×`**, `errors: 0`).
    - `Hybrid 1PP+TP-4`: `9.919 s -> 1.656 s` (**`5.99×`**, `errors: 0`).

### 한국어 요약 (`v0.1.6`)

- **일반화 `Hybrid` / 멀티-그룹 `StageGroup` 텐서 코어 S4 청크드 프리필**:
  - `1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP` 등 임의 순서 `StageGroup` 체인에서 풀 S4 프리필(`run_hch_prefill_hybrid`) 구현.
  - 그룹 간 이중 버퍼 NUMA 고정 호스트 브로드캐스트(엄격 IOMMU 호환), 그룹별 NVLink/Host-L3 `PfTpEp`, 다중 랭크 종단 `VX_S4_MTP_BATCH` 지원.
  - 지연 S4 예약 `0`바이트(디코드 전문가 `100%` VRAM 상주 보존, 실시간 여유 VRAM 산정 및 `chunk = 128` 자동 폴백) 구현.

- **`TP+EP` 및 `Hybrid` CoW Radix Prefix Cache · 다중 랭크 스냅샷 활성화**:
  - `gpu_backend.cpp`의 `TP+EP`/`Hybrid` Radix Prefix Cache·스냅샷 차단 해제.
  - `restore_prefix_checkpoint()`의 모든 종단 랭크 `n_mtp`/`pend` 동기 복원 및 `slot_regions()`/`mtp_regions()`의 `pend_stride()` 오프셋 통일.

- **다중 NVLink 아일랜드 + 혼합 PCIe 프로브·클리크 플래너·멀티-그룹 `TP+EP` 체이닝·NVLink 보존 DP 분할**:
  - `probe_cuda.cu` NVML 원격 PCI 버스 ID 조회(`nvmlDeviceGetNvLinkRemotePciInfo_v2`) 및 양방향 P2P 바이트 계산(`4.0 * bytes`) 수정.
  - 최대 NVLink 클리크 추출(`find_nvlink_islands`)과 통합 후보 점수화, 정확한 CPU `PlanIn::spec_measure_tp_fn` S2 실측(`PASS 33.7`), `K = 8` 밀집 `TP` 샤딩 조건 통일.
  - `--parallel hybrid --split CUTS@G0+G1+...` CLI 문법 및 `--replicas N` NVLink 아일랜드 보존 분할(`group_dp_replicas_by_topology`) 백포트.

- **전 비트폭(`1.5–16 bpw`) 호스트 AVX2·밀집 GPU 커널 및 멀티-스테이지 오프로드 마진 개선**:
  - bit-exact inline AVX2 `dec_q4k`/`dec_q5k`/`dec_q6k`(`7.46×`/`5.48×`/`11.96×`), `DN4<T_BF16>`/`DN4<T_F16>`, 멀티-스테이지 `s3:grow` 여유 마진 `192/128 MB` 상향 반영.

- **검증 통과**:
  - 호스트(`-DVX_CUDA=OFF`) 및 CUDA `-DVX_WERROR=ON` 경고 `0`건, **`CTest 9/9 PASS`**(`PASS 33.1–33.8`), `vx sim` `0` 위반 확인.
  - 실기 `6× V100` (`VoltaXceed v0.1.6`) `Dual TP-2 -> TP-2` 4K S4 **`2,516.4 tok/s`** · `vx serve` `N=4` Radix 캐시 `TP+EP-4` **`4.94×`** / `Hybrid 1PP+TP-4` **`5.99×`** 가속 및 중도 중단 복구(`errors: 0`) 확인.

---

## [0.1.2] - 2026-11-30

### Speculative Decoding (`DFlash2` Hybrid Fix) & Companion Model Benchmarks

- **DFlash2 Worker NUMA Affinity Fix** (`src/spec/dflash2_cuda.cu`):
  - Updated `pin_thread_to_device_numa()` to parse the full PCIe `local_cpulist` range mask (e.g. `24-31,88-95`) instead of pinning solely to the node's first core (`std::atoi`).
  - Prevents single-core RT IRQ threads (such as PCIe `aerdrv`) from starving the DFlash2 background worker (`avg_main_commit_ms` `125.9 ms -> 0.010 ms`).
  - Enabled `nonblock_handoff = false` by default in single-auxiliary-GPU (`4+1`, `draft_device2 < 0`) hybrid mode unless `VX_DFLASH2_NONBLOCK` is explicitly overridden.
    - Eliminates `d=2` poll misses (`+8.5 tok/s` out-of-the-box).

- **Verified Base & Uncensored `NL3-CNY256` + Universal `mtp.vxd` + `vx-p6-ko-dflash2-gen3` Benchmarks** (`VoltaXceed README.md`):
  - Documented verified `4× V100-SXM2 NVLink @ 1,053 MHz` (`#120` 12-prompt `512t`, `relax 0.30`, `0 mismatches`) results:
    - **Base `295.50 -> 318.64 tok/s`** (`2.78×`, Korean avg `290.7`), **Uncensored `297.48 -> 315.47 tok/s`** (`2.74×`, Korean avg `288.0`).

### 한국어 요약 (`v0.1.2`)

- **`dflash2_cuda.cu` 워커 NUMA 전체 코어 마스크 패치 및 `4+1` `nonblock_handoff` 자동 기본값 적용**:
  - 단일 코어 IRQ 기아 스톨(`125.9 ms -> 0.010 ms`)을 근본 해결하고 무플래그 `4+1` 하이브리드에서 **Base `318.64 tok/s` · Uncensored `315.47 tok/s`** (`0 mismatches`) 달성.
- **Base/Uncensored `NL3-CNY256` · 공용 `mtp.vxd` · 자체 제작 `vx-p6-ko-dflash2-gen3` 실측 표와 드래프터 목적 안내를 `VoltaXceed README.md`에 반영**.

---

## [0.1.1] - 2026-11-30

### Core Engine & Multi-GPU Serving (`CUDAXceed`)

- **Async 2-Lane `PP` Concurrent Serving (`VX_PP_LANES`, zero-flag auto-probed)**:
  - Enabled `max_lanes() == 2` (`decode_launch` / `decode_wait` with disjoint scratch slots) across `SpecEngine`, `GpuBackend`, and `Scheduler`.
    - Overlaps `Stage 0..N-2` and drafter execution behind `Stage N-1` in multi-GPU Pipeline Parallelism (`PP`) serving (`N >= 2`).
  - Automatic 1-lane / 2-lane prober prevents host-CPU contention regressions on NUMA-constrained offload topologies.
    - Unlocks large `N=2..8` speedups (`+19%` to `+71%`) with unchanged `TTFT`.

- **Variable-bpw Tightest-Stage `PP` Prefill & OOM Guard**:
  - Raised `pc_avs` safety reserve (`0.35 GB` for multi-request/PP) and `ws_lend` all-VRAM reserve tail (`240 MB`).
  - Capped `Prefiller` workspace allocation via live `cudaMemGetInfo` (`cur_free - 144 MiB`) to eliminate `check_link` `probe_alloc` OOMs.
  - Allowed `sub = 512` on tight static-VRAM `PP` stages to unlock `chunk 4096+` (`3.99×` 32K prefill recovery on `3×16 GB` `IQ3_XXS`).

- **Single-GPU & `PP` Prefill Acceleration & Full-VRAM `PP` `KV-BUDGET`**:
  - Enabled runtime `libcublas` dense prefill GEMM on single-GPU and `PP` paths, vectorized `L4` staging, and balanced prefill chunk pass splitting.
  - Fixed asymmetric `PP` `KV-BUDGET` residency sizing and enabled `100% VRAM` batch-MTP scheduling.

- **Exception Safety & Exact-Mode Speculative Compatibility**:
  - Added RAII `cudaStreamEndCapture` unwind guards to all CUDA graph capture sites in `spec_drafter_kernels.cuh` and `dflash2_engine.cuh`.
    - Ensures fallback paths never inherit a stream stuck in capture mode.
  - Fixed `enqueue_mtp()` in `--mode exact` / `--mode reproducible` to dispatch `S1` drafter experts directly without falsely rejecting `IQ4_NL` drafter weights.

- **Brand, Install & Hygiene Unification**:
  - Propagated `CX_BRAND_NAME` / `CX_BRAND_SLUG` consistently across `vx --help`, `vx probe`, `vx plan --notice`, `vx serve`, `/v1/models` (`owned_by`), `/api/version`, and CMake diagnostics.
  - Propagated brand slug into `cmake --install` (`share/${CX_BRAND_SLUG}/` with `share/voltaxceed/` lookup fallback).
  - Normalized repository line endings to LF and stripped UTF-8 BOM from `src/prefill/tpep_pf_ops.cu`.

### Volta `sm_70` Verified 9-Topology Roofline Milestones (`VoltaXceed`)

- **`16+16+32 GB` Pure-PCIe `PP-3` (`NL3-CNY256`, stock `877.5 MHz`)**: `N=8` concurrent serving **`192.4 → 329.7 tok/s` (`+71.4%`, forced 2L `334.7 tok/s`, `TTFT 704 ms`)**; 32K `pf_hi` **`2,667 tok/s` (`+63.0%`)**.
- **`2×16 GB` Pure-PCIe `PP-2`**: `N=4 172.4 (+68.3%)` / `N=8 160.1 (+42.2%)`, overtaking `1×32 GB` (`135.3`) across every workload.
- **`3×16 GB` NVLink `PP-3` (`IQ3_XXS`)**: 32K `pf_hi` **`764 → 3,052 tok/s` (`3.99×`)**; `vx-serve 8×8192` OOM resolved (`N=4 209.9`, `N=8 187.5`, forced 2L `200.0 tok/s`).
- **`4×16 GB` NVLink `TP-4+EP-4`**: 32K `pf_hi` **`5,437 tok/s`** (`IQ3_XXS` `5,611 tok/s`), `N=8` **`527.8 tok/s`** (`TTFT 324 ms`).

### 한국어 요약 (`v0.1.1`)

- **무플래그 비동기 2-레인 `PP` 동시 서빙 (`VX_PP_LANES`)**, **가변 비트폭 최밀 스테이지 `PP` 프리필·OOM 가드**, **단일/`PP` `cuBLAS`·L4 벡터화·균등 패스 프리필** 완료.
- **CUDA 그래프 캡처 RAII 예외 안전성 및 `--mode exact` MTP 호환 수정**, **전역 브랜드(`CUDAXceed`/`VoltaXceed`) 통일 및 LF/BOM 위생 정리** 완료.

---

## [0.1.0] - 2026-11-29

First public release of **CUDAXceed** (`sm_61`–`sm_121a` portable upstream base) and **VoltaXceed** (`sm_70` Tesla V100-SXM2 / V100-PCIe architecture pack).

### Core Engine & Multi-GPU Parallelism (`CUDAXceed`)

- **Zero-Flag Auto Parallelism (`--stages auto`)**: Automatically discovers local GPUs, probes P2P/PCIe/NVLink bandwidth, and chooses the optimal topology:
  - Full-VRAM 4× NVLink 2.0 or Pure-PCIe rigs: auto-selects **TP-4 + EP-4** (toggleable via `VX_AUTO_TP_EP=0` or `--parallel pp|tp_ep|hybrid`).
  - Asymmetric / offload / mixed-capacity rigs (e.g., `16+16+32 GB` non-NVLink): auto-selects latency-optimal **Pipeline Parallelism (`PP`)** with balanced per-card headroom.
    - Verified `0` violations across `1,200` asymmetric 2-card DP checks and `10,500` ledger cells in `vx sim`.

- **NVLink & Pure-PCIe Host-L3 `TP+EP` AllReduce**:
  - Multi-SM Zero-Bounce Host-L3 AllReduce (`VX_TP_HOST_FP16`, lock-free `host_flag` barriers, zero PCIe P2P DMA).
    - Keeps strict `AMD-Vi` / Intel `VT-d` IOMMU hosts running cleanly with `0` IOMMU faults.
  - NVLink 2.0 4× direct P2P fused AllReduce + batched `Q/K/V` / `Gate/Up` GEMMs.

- **64K Long-Context Chunked Prefill**:
  - Verified up to `65,561` tokens (`ctx=67584`, `2,904.6 tok/s` on 4× V100-SXM2-16GB) with zero OOM and `PfPipeSetupGuard` RAII resource safety.

- **3-Tier Offloading & Speculative Decoding**:
  - VRAM / pinned Host RAM / SSD `ExpertTier` with waterfill scheduling and `DFlash2` / `MTP` speculative decoding (`--drafter`).
  - Supports 30+ GGUF quantization formats including `NL3`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q4_K`, `Q8_0`, `BF16`, `FP16`.

- **OpenAI & Ollama-Compatible HTTP Server (`vx serve`) & Control CLI (`vx ctl`)**:
  - Continuous batching, SSE streaming, structured JSON grammar (`json_object`), reasoning/thinking toggles, `/api/tags`, `/api/generate`, `/api/chat`, `/api/version`.
  - Loopback security hardening: `Host` DNS-rebinding protection (`403`), browser `Origin` CSRF guard (`403`), and `POST Content-Type` check (`415`).
  - Added `--api-key` bearer auth (`401`) and `--cors-allow-origin`.

- **Portability & Release Hygiene**:
  - Portable `libcublas` resolution: `VX_CUBLAS_LIB` → `dlopen` via `LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache` → `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT`.
    - Falls back to `/usr/local/cuda/lib64` → `dladdr(&cudaGetDevice)`.
  - Relocatable `cmake --install` (embedding CUDA Toolkit `RUNPATH`) and Win32 MSVC guards (`LoadLibraryA`/`GetProcAddress`, `CX_ENABLE_DFLASH2 AND NOT WIN32`).
  - Unified `PROJECT_VERSION` + per-fork branding in `vx version` and `/api/version`.
  - Zero-conflict architecture fork layout (`cmake/fork_default.cmake`, `src/arch/<pack>/`, `profiles/<pack>/`).

### Volta `sm_70` Architecture Pack (`VoltaXceed`)

- Hand-tuned Volta `mma.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `arch_tc2_table.cuh`).
  - Zero C++ compiler warnings under `-DVX_WERROR=ON` (`-Werror` / `/WX`) and zero `nvcc` warnings/remarks.
- Verified roofline performance on 4× Tesla V100-SXM2-16GB (NVLink 2.0 & Pure-PCIe Host-L3) and 3× non-NVLink V100 (`16+16+32 GB`, strict `AMD-Vi` IOMMU).
- Verified `vx gpu-kcheck` (`0 failure(s)`) on both `V100-SXM2-16GB` and `V100-PCIE-32GB`.

### Verification Summary

- `-DVX_WERROR=ON` clean build (`0` C++ warnings under `-Werror` / `/WX`, `0` `nvcc` warnings/remarks); CPU-only `-DVX_CUDA=OFF` (`CTest 9/9`); cross-arch `sm_80 + sm_86` clean compile.
- `vx sim` full suite (`RC=0`): `21` representative rigs (`0` failures), `1,200` asymmetric 2-card DP (`0` violations), `150` S2 (`0` violations), `10,500` ledger/APU cells (`0` violations).
- `ASan + UBSan` (`0` ASan / `0` UBSan errors across all 9 tests).
- `--mode reproducible --check-invariance` (`N=1,2,4`): `0` mismatches on both NVLink 4× and Pure-PCIe 4×.

---

### 한국어 요약 (`v0.1.0`)

- **CUDAXceed** (이식 가능한 범용 CUDA 코어) 및 **VoltaXceed** (NVIDIA Volta `sm_70` 전용 최적화 포크) 최초 정식 릴리스.
- **제로-플래그 `--stages auto`**: NVLink 4× / Pure-PCIe 4× 풀-VRAM 환경은 `TP+EP` 자동 선택, 비대칭(`16+16+32 GB`)·오프로드 환경은 균형 헤드룸 `PP` 자동 선택.
- **Host-L3 Zero-Bounce Pure-PCIe AllReduce**: PCIe P2P DMA 없이 동작하여 엄격한 `AMD-Vi` / `VT-d` IOMMU 환경에서도 `IOMMU=0 / Xid=0`으로 안정 구동.
- **64K 롱컨텍스트 프리필** 및 **OpenAI·Ollama 호환 `vx serve` + 루프백 보안(DNS 리바인딩/CSRF/Bearer 인증)** 지원.
- **품질·안정성 검증 완료**: C++ 경고 0건(`-DVX_WERROR=ON`, `-Werror` / `/WX`), `nvcc` 경고·remark 0건, `vx sim` 위반 0건, `CTest 9/9`, `vx gpu-kcheck` 실패 0건, `reproducible` 배치 불변성 불일치 0건.

</details>
