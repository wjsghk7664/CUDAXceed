# CUDAXceed v1.0.1 릴리즈 노트 — 커뮤니티 GGUF 커널, 에이전트 서빙 하드닝 및 4-팩 프리빌트 배포

<p align="center">
  <a href="RELEASE_NOTES_v1.0.1.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.1**은 `CUDAXceed`와 **10개 특화 파생 저장소 전체**(`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` 및 5개 경량 `*-Dense` 포크)에 동시 반영되는 첫 생태계 통합 패치 릴리즈입니다. `v1.0.0`을 기반으로 벡터화된 커뮤니티 GGUF 고속 GEMV 커널(전 6개 아키텍처 `0 B` 스필), 코딩 에이전트 및 HTTP 서버 하드닝, Linux·Windows 4-팩(`<2 GiB`) 프리빌트 릴리즈 패키징, Windows UTF-8 / WDDM TDR / 호스트 RAM 안전성 보강, 그리고 병합된 커뮤니티 PR 4건을 제공합니다.

---

## 1. 주요 변경 사항

### 1.1 서버, 코딩 에이전트 및 WebUI 하드닝

- **멀티 프로토콜 에이전트 API 하드닝**: MoE(`src/serve/{openai,anthropic,http_server,cli,chat_template,gpu_backend,webui_html}.*`) 및 Dense(`src/dense/server/{openai_server,protocol_adapters,webui_html}.*`) 서버 전반에서 OpenAI `/v1/chat/completions` · `/v1/responses`, Anthropic `/v1/messages`, Ollama `/api/chat` · `/api/generate` 호환성을 강화하고, 컨텍스트 초과 시 구조화된 `context_length_exceeded` 오류 코드를 반환합니다.
- **엄격한 Qwen4 Jinja `reasoning_effort` 정규화 (`src/serve/openai.cpp`)**: 템플릿이 `'off'`를 요구할 때 `"none" -> "off"`를 자동 매핑하고, `'medium'` 분기가 없는 엄격 템플릿에서 `"medium" -> "high"`로 정규화하며, `reasoning_effort`와 명시적 `enable_thinking` 충돌을 해소해 Jinja `Conflicting thinking settings` 오류를 방지합니다.
- **비루프백 Fail-Closed 바인딩·인증 가드 (`src/serve/{cli,http_server}.cpp`, `src/dense/cli/axd_main.cpp`)**: `--host 0.0.0.0` 등 비루프백 바인딩 시 기본적으로 `--api-key <key>` 또는 `VX_API_KEY`를 필수 요구하며, 격리된 로컬 컨테이너 용도의 명시적 `--allow-unauthenticated` 옵션을 제공합니다. 클라이언트 탐색용 경량 `GET`/`HEAD` `/api/version` 프로브는 유지됩니다.
- **정상 종료, UTF-8 절단 및 스케줄러 안정성**: 활성 HTTP Keep-Alive 소켓이 열려 있는 상태에서도 깔끔한 `SIGINT`/`SIGTERM` 종료(`rc=0`)를 보장하고, 토큰 한계 경계에서 멀티바이트 UTF-8이 잘려 `U+FFFD`가 발생하는 문제를 제거했으며(`0 \ufffd`), WebUI 렌더링 및 `src/dense/spec/batch_scheduler.{h,cpp}`를 하드닝했습니다(`tests/serve_protocol_fixture.cpp`: **`3,235`개 검증**).

### 1.2 CLI, `vx pull`, 자동 탐색 및 4-팩 프리빌트 릴리즈 DX

- **통합 버전 및 진단 배너 (`src/core/version.h`)**: `VX_VERSION_STR = "1.0.1"`(`print_version_banner`)을 `CMakeLists.txt`, `scripts/export_fork.py`, 전 10개 `fork/profiles/*.cmake` 프로필로 단일화했습니다.
- **Linux & Windows 4-팩 프리빌트 릴리즈 워크플로우 (각 `<2 GiB`)**: `.github/workflows/release.yml`(전 10개 포크에도 자동 내보내기)을 확장해 Linux(`glibc <= 2.35`, 정적 `libstdc++`) 및 Windows x64(`MSVC /WX`) 모두에서 4개 CUDA 12.9 아키텍처 팩(`sm_70..75`, `sm_80..86`, `sm_89..90a`, `sm_120a`)과 호스트 전용 아카이브를 빌드·검증하며, 각 아카이브 `<2 GiB` 상한 검증 및 통합 `SHA256SUMS.txt` 생성, `scripts/package_windows_release.ps1` 갱신을 완료했습니다.
- **설치 스크립트, `vx pull`, 번들 자동 탐색 및 CLI 동등성**: `scripts/vx_pull.py`, `scripts/install.sh`, `scripts/install.ps1`, `Dockerfile`을 고도화하고, 자동 번들/드래프터 탐색(`src/serve/bundle_discovery.cpp`, `src/dense/cli/bundle_hub.cpp`)과 Dense/MoE CLI 플래그 일관성(`--kv-mode`의 `--kv` 별칭, `--stages`, `--exact-fp32`, `--allow-unauthenticated` — `src/cli/{vx_main,vx_dense_only_main}.cpp`, `src/dense/cli/axd_main.cpp`, `src/dense/plan/dense_planner.{h,cpp}`, `src/spec/tree.{h,cpp}`, `src/mistral5/mistral5_backend.cpp`)을 맞췄습니다.
- **4개국어 147종 모델 카탈로그 및 단일 V100 오프로드 가속**: 147개 `karwin7664/*` Hugging Face 체크포인트 4개국어 카탈로그와 `scripts/sync_hf_catalog.py` 양방향 동기화(`a6e40e4`), 그리고 단일 오프로드 V100에서의 `Mistral 5` 장문 프리필·디코드 가속(`34196a9`)을 반영했습니다.

### 1.3 커뮤니티 GGUF 커널, 로더, Windows 및 멀티-GPU 안정성

- **벡터화 커뮤니티 GGUF 고속 GEMV 커널 (전 6개 아키텍처 `0 B` 스필)**: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `Q4_0`용 벡터화 고속 GEMV 커널(`src/dense/kern/gpu_ggml_dequant_sm86.cuh`, `src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`)을 추가해 `sm_70/75/80/86/89/120a` 전체에서 `0 B` 스필을 달성하고 **`196/196` Fast-GEMV 스윕** 및 **`30/30` Suite 7a**를 통과했습니다(`src/dense/cli/axd_kcheck.cu`).
- **GGUF 로더, Gemma 3 SWA 및 커뮤니티 드래프터 / SafeTensors 지원**: Gemma 3 스칼라 `attention.sliding_window_pattern` 주기 처리(`src/dense/model/dense_model.cpp`), 멀티 샤드 GGUF 파일명 처리 및 누락 샤드 안내 메시지 강화(`src/gguf/gguf.cpp`), 커뮤니티 DFlash GGUF 및 원시 Hugging Face SafeTensors 디렉터리 로딩(`src/dense/spec/dflash_drafter.{h,cu}`, `src/dense/cli/axd_main.cpp`)을 확장했습니다.
- **멀티-GPU `TP` / `PP` 및 이종 BAR1 P2P 안전성**: TP 부적합 모델/장비 구성을 감지해 파이프라인 병렬(`PP`)로 자동 폴백하는 `can_use_gguf_tp()`(`src/dense/engine/tp2_engine.cu`)와, `src/multi/multi_engine.cpp` 전반에 `vx::multi::probe_live_pair_link()` 기반 이종 BAR1 P2P 안전성 검증을 적용했습니다.
- **Windows UTF-8, WDDM TDR 및 호스트 RAM 사전 점검 보호**:
  - UTF-8 안전 파일 I/O(`src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}`의 `vx::platform::fopen_utf8`, Windows `_wfopen_s` 기반), VT100 유니코드 콘솔, Windows `VirtualUnlock` 워킹셋 캐시 해제를 추가했습니다.
  - Windows 2초 TDR 한계 내 안정 동작을 위해 `src/dense/engine/hybrid_engine.cu`의 대형 프리필 청크(`M >= 512`) 중 8레이어마다 WDDM 커맨드 큐 플러시(`cudaStreamQuery`)를 적용했습니다.
  - `DeepSeek-V4.1`(`src/ds41/ds41_engram.cpp`), `Hy4.1-flash`(`src/hy4/hy4_engram.cpp`), Dense 플래너(`src/dense/plan/dense_planner.cpp`의 `enforce_host_ram_preflight`)에 통합 `vx::platform::ram_probe()` 호스트 RAM 사전 점검을 적용했습니다.

### 1.4 차기 `v1.1` 양자화 로드맵

> [!NOTE]
> **차기 `v1.1` 로드맵**: 전용 **`FITQ 2.0`** 양자화 포맷 지원은 예정대로 차기 **`v1.1`** 마이너 릴리즈에서 `CUDAXceed` 및 10개 아키텍처 포크 전체에 반영됩니다. `v1.0.1`은 검증된 `VTQ 1.0`, `TuringQ TQ4`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `MXFP8`, `NL3`/`NL4` 및 30종 이상의 커뮤니티 GGUF 포맷을 제공합니다.

---

## 2. 병합된 커뮤니티 Pull Request

`CUDAXceed v1.0.1` 및 전 10개 파생 포크에 통합된 커뮤니티 기여자분들께 감사드립니다:

- **`@bsc00111130-droid`** (**`CUDAXceed#13`**, 머지 `8f21922` / 커밋 `a08f9c2`): `src/kern/registry.{h,cpp}`에서 FITQ/VTQ exact S1 레퍼런스 폴백이 특화 `dense2`/`hc3` 커널을 가리는 문제를 차단하고 `tests/plan_fixture.cpp`에 **`77`개 선택 불변식**을 고정했습니다.
- **`@ALLOC20`** (**`VoltaXceed-Dense#13`**, 머지 `e440905b`, `VoltaXceed-Dense#12` 해결): `sm_70` TP=2 DFlash-2 기동 크래시를 수정하고(rank-0 풀 LM 헤드 + DFlash-2, rank-1 `VisionEncoder` VRAM 밸런싱), `sm_70` 텐서 코어 GQA `k_flash_spec_m8n8k4_d128_sm70`(`168` 레지스터, `0 B` 스필), `k_flash_prefill_m8n8k4_d128_sm70` 페이징 KV 지원, 128비트 P2P AllReduce(`k_tpn_cta_torq_fused_norm_rot128`, `sm_70`/`sm_86`/`sm_120a` 전체 `0 B` 스필), 하이브리드 호스트 프리필을 추가했습니다.
- **`@SINANJJ-tech`** (**`CUDAXceed#12`**, 머지 `d5f5515`): GitHub Release 자산 용량 제한을 준수하도록 프리빌트 CUDA 릴리즈 타볼을 4개 아키텍처 팩(각 `<2 GiB`)으로 분할했으며, `v1.0.1`에서 Linux와 Windows 양쪽으로 확장했습니다.
- **`@USSUERNAME`** (**`CUDAXceed#10`** 머지 `b357f1b` / `65e5faf` & **`CUDAXceed#11`** 머지 `29f0705` / `e2fc31a`): 초기 벡터화 `Q4_K` 고속 GEMV 경로 및 커뮤니티 DFlash GGUF 호환성을 추가하고, 토큰 한계 절단 시 미완성 UTF-8 바이트로 인한 `U+FFFD` 출력을 제거했습니다.

---

## 3. 듀얼 플랫폼 실측 검증 매트릭스

아래 수치는 모두 `v1.0.1` 태깅 전 실물 하드웨어에서 직접 측정한 1차 근거입니다(추정치 없음):

| 검증 항목 | 플랫폼, 하드웨어 및 측정 조건 | 검증 결과 |
| :--- | :--- | :--- |
| **Linux 6-아키텍처 CUDA 12.9 빌드 & CTest** | GCC 13.3 + CUDA 12.9 (`70;75;80;86;89;120a`, `-DVX_WERROR=ON`) | **247/247 타깃**, 오류 `0`, 경고 `0`, **30/30 CTest** (`3,235` 서빙 프로토콜 체크, `77` S1 선택 불변식) |
| **실장비 V100 커널 자가진단** | Tesla V100 (`sm_70`), Linux CUDA 12.9 | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV + 네이티브 FITQ 1.0 + Volta `m8n8k4`) |
| **실장비 듀얼 V100 TP=2 (`Qwen3-8B`)** | 2× Tesla V100-SXM2-16GB (`sm_70`), `Qwen3-8B-Q8_0.gguf`, `T=0.0` 무손실 | PCIe `PIX`: **`78.31 tok/s`** · NVLink `NV2`: **`114.24 tok/s`** (비트 동일, 엄격 무손실) |
| **실장비 듀얼 V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB (`sm_70`), NVLink `NV2`, `gemma4-31b-win16g-dflash.gguf`, `T=0.0` 무손실 | **`64.47 tok/s`** (`E[τ]=2.14`, 무손실; `VisionEncoder` rank-1 배치, `free_after=5916.8 MiB`) |
| **실장비 V100 MoE & Dense HTTP/SSE 소크** | Tesla V100 (`sm_70`), `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` & Dense 서버 | `reasoning_effort="none"` · `"medium"` HTTP `200`, 정상 `SIGINT` 종료 (`rc=0`), Dense HTTP/SSE 소크 **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 빌드 & CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`, RTX 3060 12 GB WDDM) | **236/236 타깃**, 오류 `0`, MSVC 경고 `0`, **30/30 CTest** |
| **실장비 Windows RTX 3060 기능 검증** | Windows 11, RTX 3060 12 GB (`sm_86` WDDM) | `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV), `vx gpu-kcheck --synthetic` **`0 failure(s)`**, 한글 UTF-8 경로 `fopen_utf8` **PASS** (`0 \ufffd`), 비루프백 fail-closed **PASS**, PowerShell AST **`0` 오류** |
| **릴리즈 전 PR 리뷰 게이트** | Codex PR 리뷰 게이트 v2.1 (`gpt-6.3-astra`) | 동결된 `v1.0.1` diff 대상 최종 태그 전 머지 게이트로 실행 예정 |

---

## 4. 10-포크 생태계 패치 버전 동기화 맵 (`v1.0.0 → v1.0.1`)

10개 특화 파생 저장소 모두 `scripts/export_fork.py --target all --sync-existing`으로 `CUDAXceed v1.0.1`에서 결정론적으로 동기화되며(`tests/test_export_fork.py` — `ALL 10 TARGETS PASS` 검증 완료), 일괄 **`v1.0.1`** 패치 버전으로 승격됩니다:

| 저장소 | 모델 범위 | 타깃 SM (`CX_ARCH_PACKS`) | 바이너리 / 별칭 | 버전 변경 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ 스위트) | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | 경량 Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ 스위트) | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | 경량 Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ 스위트) | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | 경량 Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ 스위트) | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | 경량 Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ 스위트) | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | 경량 Dense/VLM | `sm_120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
