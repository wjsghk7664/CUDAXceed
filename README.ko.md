# CUDAXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="docs/RELEASE_NOTES_v1.2.4.ko.md"><img src="https://img.shields.io/badge/Version-v1.2.4-10B981.svg" alt="Version: v1.2.4" /></a>
  <a href="https://wjsghk7664.github.io/CUDAXceed/"><img src="https://img.shields.io/badge/Setup%20Hub-Interactive%20Web%20Guide-0EA5E9.svg" alt="인터랙티브 셋업 허브" /></a>
  <a href="https://karwin7664-xceed-simulator.static.hf.space"><img src="https://img.shields.io/badge/XceedSimulator-Live%20Web%20App-8B5CF6.svg" alt="XceedSimulator 웹 앱" /></a>
  <a href="#아키텍처--모델-지원-매트릭스"><img src="https://img.shields.io/badge/GPUs-Volta%20..%20Hopper%20..%20Blackwell%20sm__70..sm__121a%20(%2Bsm__61)-76B900.svg" alt="GPUs: sm_70..sm_121a (+sm_61)" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#xceed-생태계-12-포크-허브-앤-스포크-구조"><img src="https://img.shields.io/badge/Forks-12%20Specialized%20(6%20MoE%20%2B%206%20Dense)-0D9488.svg" alt="12 Specialized Forks" /></a>
  <a href="#검증-및-릴리즈-게이트-요약"><img src="https://img.shields.io/badge/QA-37%2F37%20H100%20CTest%20%7C%20178%2F178%20E2E%20%7C%20P0%3D0%2FP1%3D0-059669.svg" alt="Verification Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>Xceed 생태계 전체의 중심축이 되는 통합 C++20/CUDA 업스트림 추론 엔진 — NVIDIA 6대 아키텍처(Volta <code>sm_70</code>, Turing <code>sm_75</code>, Ampere <code>sm_80/86</code>, Ada <code>sm_89</code>, Hopper <code>sm_90a</code>, Blackwell <code>sm_100a/103a/120a/121a</code>) 네이티브 특화 및 Pascal <code>sm_61</code> 포터블 호환을 단일 표준 <code>vx</code> 스위트로 통합해 프론티어 MoE/하이브리드와 범용 Dense/VLM 모델을 네이티브 <code>FITQ 2.0</code>과 함께 구동합니다.</strong>
</p>

<p align="center">
  <a href="https://wjsghk7664.github.io/CUDAXceed/">인터랙티브 셋업 허브</a> &nbsp;·&nbsp;
  <a href="https://karwin7664-xceed-simulator.static.hf.space">XceedSimulator</a> &nbsp;·&nbsp;
  <a href="#빠른-시작">빠른 시작</a> &nbsp;·&nbsp;
  <a href="#아키텍처--모델-지원-매트릭스">지원 매트릭스</a> &nbsp;·&nbsp;
  <a href="#xceed-생태계-12-포크-허브-앤-스포크-구조">12-포크 생태계</a> &nbsp;·&nbsp;
  <a href="#통합-엔진-핵심-기능">핵심 기능</a> &nbsp;·&nbsp;
  <a href="#실측-멀티-아키텍처-벤치마크-v110">벤치마크</a> &nbsp;·&nbsp;
  <a href="#검증-및-릴리즈-게이트-요약">QA 및 리뷰 게이트</a> &nbsp;·&nbsp;
  <a href="#문서-안내">문서 안내</a>
</p>

---

**CUDAXceed v1.1.0**은 **12개**의 아키텍처 특화 파생 저장소인 **`*Xceed`**(6개 MoE + Dense 통합)와 **`*Xceed-Dense`**(6개 경량 독립 Dense/VLM) 전체가 결정론적으로 내보내기·유지되는 공식 업스트림 단일 진실 공급원(SSOT)입니다.

- **단일 표준 바이너리 스위트 (`vx`)**:
  - `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` 하나로 **MoE/하이브리드**(`hy4` `Hy4.1-flash`, `qwen4exp`, `mistral5` Nano-95B & Flash-422B, `gemma4` 26B-A4B, `ds41` `DeepSeek-V4.1-Flash`)를 점검·플래닝·채팅·서빙·벤치마크합니다.
  - **범용 Dense/VLM**(`Muse-Glimmer-1.5-30B`, `Gemma 2/3/4 12B/31B`, `Llama 3/3.3 70B`, `Qwen 2.5/3 32B`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`)도 완전한 `FITQ 2.0`, `DFlash-2`, 프리픽스 캐시 정합성으로 투명하게 자동 라우팅합니다.
  - 경량 `*-Dense` 독립 저장소는 모든 MoE 번역 단위를 제외하며, `vx`와 함께 `vxd` / `txd` / `axd` / `adx` / `hxd` / `bxd` 호환 별칭을 생성합니다.
- **전 모델 상시 실행 2-Tier 보장**:
  - **6대** 네이티브 아키텍처 팩(`volta`, `turing`, `ampere`, `ada`, `hopper`, `blackwell`)이 단일 팻 바이너리에 함께 컴파일되어 GPU별로 독립 런타임 디스패치됩니다(`RankRoute` + `PerDeviceOnce`, 전역 정적 CUDA 캐시 제로).
  - 범용 `portable` 팩이 Pascal(`sm_61`) 및 미특화 조합의 즉시 실행(`✅ Portable Compat`)을 보장합니다.
- **외부 추론 프레임워크 의존성 제로 & 아키텍처 전용 양자화 코덱**:
  - 자체 C++20/CUDA Tensor Core PTX/SASS: 전용 **`FITQ 2.0`**(`Container v2`, 15-code 트렐리스, Block-128 A8, Dense/MoE/AVX2, `0 B` 스필), **`XQ v4.0` + `XQ-KV v2`**(v2.2 / v3.0과 100% 와이어 호환: `VXQ v2.1` `80..92`·`ATXQ v2` `96..108`의 Dense·MoE·CPU AVX2 INT8 오프로드·`TP=2/4` NVLink·`DFlash-2`; `TXQ v1` `112..117`의 Dense·CPU AVX2 오프로드·`TP=2/4` NVLink·`DFlash-2`; 전 `cc_maj >= 7` 해금 무배리어 4-워프 `VXQ`/`ATXQ` `M=1` `dp4a.u32.s32` + `-kCtrF*sum_a` 커널, `sm_75+` 직결 `VXQ`/`ATXQ` `INT8 IMMA` 프리필, 1-런치 32-워프 융합 `FlashAttn+Rot128`, 단일 GPU 및 `TP=2/4` NVLink 전 구간 144/160-블록 디커플링 `wo`/`ffn_down` 혼합 정밀도 융합, 직결 `HMMA.884` `M=2..32`, 와이드 `RMSNorm+Rot128`, `FlashAttn_Glob` 트리 리덕션, 그리고 `head_dim ∈ {128, 256, 512}` 및 `TP=2/4` NVLink를 지원하며 FP16 프리필 속도의 `98.7%–99.5%`를 달성하는 `O(N)` 제로-VRAM 디컴프레스 FP16 Tensor-Core FlashPrefill과 `0 B` 내부 스택 `GQA4-Shared + Split-KV` 장문 디코드를 갖춘 네이티브 `--kv-mode xq2|xq3|xq4` `XQ-KV v2` 온라인 평균 중심화 직교 `R_128` 구면 Lloyd-Max + 비편향 QJL KV 압축), Volta `HMMA.884`, Turing `TuringQ TQ4` `IMMA.8832` 비트-슬라이스 `W4A8`/`W4A4`, Ampere `IMMA`/`m16n8k64`, Ada `Ada-Dual-8` `AdaPair-S8` + 풀레이트 `FP8 E4M3/128` QMMA, **Hopper `sm_90a`** 네이티브 **`MXFP8`** WGMMA(`667.0 TFLOPS` H100 / `695.9–700.8 TFLOPS` H200) + 3-WG 핑퐁 WGMMA + `2×1` 클러스터 TMA 2D + 228 KiB FA3/MLA + `W4A8-FP8` + 이중 버퍼링 SMEM VTQ WGMMA + `P4B coop4` + 2-랭크 128-bit Lamport(`lamport2=0ULP`) + PDL + 50 MiB L2, **Blackwell** 5세대 `tcgen05`/TMEM(`sm_100a/103a`), `mxf4nvf4`, 단위 스케일 `MXFP8` `2.00×`, 하드웨어 1D TMA Reduce-Add Split-K(`sm_120a/121a`)와 3-Tier `VRAM ↔ RAM ↔ NVMe SSD` 오프로딩 내장.
  - 무손실 투기적 디코딩(`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`) 및 원자적 Router 모드 핫스왑을 지원하는 OpenAI / Anthropic / Responses / Ollama 멀티 프로토콜 HTTP 서버.

> [!NOTE]
> **`v1.1.0` + `XQ v4.0` / `XQ-KV v2` 및 Hopper Cycle 11b / `2× H200` Cycle 2 주요 신기능**: 네이티브 **`XQ v4.0` + `XQ-KV v2`**(v2.2 / v3.0과 100% 와이어 호환; `VXQ v2.1` `80..92`, `ATXQ v2` `96..108`, `TXQ v1` `112..117`; `0.5–6.0 bpw` + `XQ-Forge v4.0` Beam-32/LA-6·정확 단조 전-헤시안 BCD·144/160-블록 디커플링 혼합 비트 및 Proximal Forward-KL 힐링으로 0%-overlap OOD-AVG KL을 v2.2 대비 `-60.7%`~`-66.1%` 감축; 단일 V100 `Qwen3-8B`에서 `VXQ_T2.0 + VXQ_T4F LMH` **`232.83 tok/s` `M=1` / `1,180.77 tok/s` `C=16` 순수 디코드**(v3 대비 `+15.2%`), 144-블록 융합 Mixed-`VXQ` `2.25 bpw` **`222.61 tok/s` `M=1` / `1,149.39 tok/s` `C=16`**(`+13.3%`), Mixed-`TXQ` `2.125 bpw` **`155.10 tok/s` `M=1` / `900.58 tok/s` `C=16`**(`OOD-AVG KL 0.1588`, 스필 `0 B`); `XQ-KV v2`는 FP16 프리필의 **`98.7%–99.5%`**를 달성하는 `O(N)` 제로-VRAM 디컴프레스 FlashPrefill, `0 B` 내부 스택 `GQA4-Shared + Split-KV` 디코드(`1× V100` `27.5K` `FP16` KV 대비 **`1.45×–1.57×`**, `2× V100 NV2 TP=2` `13.7K` **`5.08×`** 가속), `head_dim ∈ {128, 256, 512}`(Gemma4), `TP=2/4` NVLink 및 15개 `Qwen3-8B`/`Qwen3-14B` 조합 **`300/300 (100.0%)`** `4K–32K` NIAH를 달성; `Qwen3-14B` `v4_b2`(`2.250 bpw`, `4.611 GiB`)는 **HumanEval `73.78%`**(`121/164`), `1× V100` **`125.81 tok/s`** / `2× V100 NV2 TP=2` **`176.59 tok/s`**, 소비자 **`RTX 3060 12GB` 100% Full-VRAM `32K` 컨텍스트(`4.90 / 5.16 GiB`, `32K` 프리필 `656.9 tok/s`)** 실증; RTX 3060 `gemma4-12b` `VXQ_T2` `65.92 → 69.46 tok/s`), 네이티브 **`FITQ 2.0`**(Dense, MoE, TP2, 비전, DFlash-2 및 8-way AVX2 CPU 오프로드), **`Hopper sm_90a`** 네이티브 팩 + **`HopperXceed` / `HopperXceed-Dense`** 포크(12-포크 생태계; **1× H100 80GB SXM5 Cycle 11b 및 대형 MoE W5–W6**: 네이티브 **`MXFP8`** WGMMA **`667.0 TFLOPS`**, `Muse-30B FITQ 2.0` 4K PF `11,951 tok/s` `7.01×`, `NVFP4-SP` 4K PF `12,235 tok/s` `6.58×` 및 `C=16` `1,248.7`, `Qwen4-35B` 4K PF `23,263 tok/s` 및 무손실 `DFlash2` `826.6 tok/s`, `NemoChonk-95B MXFP4` 16K PF `13,254 tok/s` `6.75×` 및 `MTP` `373.4 tok/s`, 단일 H100 `NemoChonk-422B` 32K PF `2,816` / `MTP` `62.7` / `C=16` `152.0` 및 `DeepSeek-V4.1-Flash` `DSpark` KO `49.1`; **`2× H200 141GB SXM5 NV18` 100% HBM3e 풀-VRAM Cycle 2**: 네이티브 `MXFP8` **`695.9 / 700.8 TFLOPS`**, `NemoChonk-422B` 16K PF `6,236` / RAW `115.3` / 무플래그 `C=16` `642.7`(C1 auto-DP 대비 `3.81×`) / `MTP` `166.7`, `DeepSeek-V4.1-Flash` 32K PF `8,227`(`+52.3%`, 정확 `next=` 정합) / `lamport2=0ULP` RAW `130.0` / 무손실 `DSpark` EN `320.4` & KO `322.4` / `T=0.7` `295.3`), **40-GPU Silicon Atlas Wave 1–4**(`acc_f32_halved` 동적 마이크로 프로브, 하드웨어 1D TMA Reduce-Add Split-K, `sm_120a` `MXFP8` `2.00×`, `sm_90a` WGMMA 및 `sm_100a/103a` `tcgen05`/TMEM 보강), **Phase 1 루프라인**(`Gemma4Moe` 네이티브 `sm_70`/`sm_120a`, SuperChunk-Auto, 빌드 타임 커널 스택 래칫, 무손실 2-bit 드래프트 헤드 프록시), **RTX 3090 회귀 7건 수정**, **커뮤니티 PR 3건**(`#16`, `#17`, `VoltaXceed#76`)이 포함되었습니다. 상세 내용: **[docs/RELEASE_NOTES_v1.1.0.ko.md](docs/RELEASE_NOTES_v1.1.0.ko.md)** 및 **[docs/BENCHMARKS.ko.md](docs/BENCHMARKS.ko.md)**.

> [!NOTE]
> **통합 범위 안내**: 비디오 확산 추론 엔진(**[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)**, Wan 2.1/2.2)은 LLM/VLM 코어와 분리해 독립 저장소로 유지합니다.

---

## 빠른 시작

### 1. 빌드

#### Linux (`x86_64`, CUDA 12.8/12.9 또는 CUDA 13.x, GCC 13+ / Clang 17+)

```bash
# 통합 전 아키텍처 허브 빌드 (CUDA 12.8/12.9는 Volta sm_70 및 Turing sm_75 포함 sm_61..sm_121a;
# CUDA 13.x는 sm_75..sm_121a 자동 필터링)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# 로컬 GPU 전용 고속 개발 빌드
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build-native -j

# 12종 특화 포크 프로필 중 임의 빌드 (예: hopperxceed, turingxceed-dense, hopperxceed-dense)
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=hopperxceed-dense
cmake --build build-dense -j

# GPU 없는 호스트 빌드 및 전체 단위 테스트
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure

# CUDAXceed SSOT에서 12개 특화 저장소 전체(6 MoE + 6 경량 Dense) 결정론적 내보내기
python scripts/export_fork.py --target all --dest-root ../fanout --sync-existing
```

#### NVIDIA DGX Spark (`aarch64` / ARM64, GB10 `sm_121a` 128 GB 통합 메모리, CUDA 12.9+)

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real
cmake --build build-spark -j
```

#### Windows (`x64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 또는 13.x)

```powershell
# "x64 Native Tools Command Prompt for VS 2022"에서 실행 (nvcc PATH 포함)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real"
cmake --build build-cuda --parallel 8

# 호스트 단위 테스트
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker (Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 멀티-아키텍처)

```bash
docker build -t cudaxceed:latest .
# 비-루프백 바인딩(--host 0.0.0.0)은 --api-key 필요 (격리된 로컬 전용 컨테이너에서는 --allow-unauthenticated 사용 가능)
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080 --api-key change-me
```

### 2. 지원 매트릭스·커널·프롬프트 무결성 검증

```bash
# 컴파일된 아키텍처 x 모델 지원 매트릭스 및 로컬 GPU별 독립 루트 확인 (--json - 지원)
./build-cuda/vx arch-matrix --live

# 합성 GPU 커널 자가 검증 (MoE/코어 + 범용 Dense/VLM — 0 failures 필수)
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# 표준 sparkDash / sparkDash-KO 프롬프트 체크섬 검증
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. 단일 `vx` 명령으로 전 모델 패밀리 실행

#### A. MoE & 하이브리드 모델 (`Hy4.1-flash`, `Qwen4-35B`, `Qwen3.8-Flash-Next 125.7B`, `Mistral 5 95B/422B`, `Gemma 4 26B-A4B`, `DeepSeek-V4.1-Flash`)

```bash
# GPU VRAM 맞춤 프리셋 조회 및 Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 다운로드
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# 로컬 GPU 측정 및 VRAM/오프로드 계획·활성 실행 계층 확인
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# 터미널 대화형 채팅 (엄격 무손실 그리디)
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Responses / Ollama HTTP 서버 (자동 PCIe/NVLink TP+EP + 제로카피 DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 순수 프리필 벤치마크 (TTFT 분리, f16 KV; 고속 프리필 커널 opt-in)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# 선택: 명시적 커널 opt-in / 비활성화 예시 (HOBBIT 혼합 정밀도, dense2 비활성화)
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. 범용 Dense & VLM 모델 (`Muse-Glimmer-1.5-30B`, `Gemma 4 12B/31B`, `Qwen3-32B`, `Llama-3.3-70B`)

```bash
# 자동 위임 통합 OpenAI / Anthropic / Responses / Ollama 서버 (풀 DFlash-2 + 프리픽스 캐시)
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# Dense 전용 직접 CLI: Continuous Batching, 4-bit FP4-KV, 비전 VLM, 멀티-GPU (FITQ)
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080

# 네이티브 2/3/4-bit XQ-KV v2(`xq2|xq3|xq4`, GGUF `head_dim=128|256|512`, 단일 GPU / PP / TP=2/4 NVLink)
./build-cuda/vx dense serve \
  --model ./models/qwen3_8b_vxq.gguf --max-slots 16 --ctx 4096 \
  --kv-mode xq3 --host 127.0.0.1 --port 8080
```

**V100과 Q4_K** 모델 전체와 DFlash가 SM70 GPU 한 장에 들어가고 모든 레이어의 선형 가중치가 Q4_K이면 FP16 KV 자동 모드는 활성 슬롯에 검증용 8행을 나눠 배정합니다. 활성 슬롯이 5개 이상인 단계에서는 드래프트를 건너뜁니다.

`--kv-f16`에서는 한 번에 처리하는 프롬프트가 33~192행이고 커널 조건을 만족하면 Q4_K 가중치를 레지스터에서 푸는 Tensor Core MMQ를 사용합니다. INT8 KV는 기본적으로 기존 프리필 경로를 유지합니다. `AXD_VOLTA_Q4K_MMQ_INT8=1`로 MMQ를 켜면 덧셈 순서가 달라져 온도 0에서도 출력이 바뀔 수 있습니다. 이 설정은 `AXD_VOLTA_Q4K_TC_INT8`과 독립적입니다.

Q4_K DFlash 드래프터가 활성화되면 기본적으로 Tensor Core를 사용합니다. `AXD_VOLTA_Q4K_DRAFT_TC=0`으로 기존 연산 경로를 사용할 수 있습니다.

INT8 KV 자동 모드는 드래프터를 GPU에 올리지 않고 슬롯당 한 토큰씩 디코드합니다. 드래프트를 사용하려면 `--spec-m 8`처럼 창 크기를 2 이상으로 지정합니다. `AXD_VOLTA_Q4K_TC_INT8=1`을 설정하면 3~32행 디코드에 Tensor Core 가속과 8행 자동 배정을 사용합니다. 이때 온도가 0이어도 출력이 달라질 수 있습니다.

헤드 차원이 128인 INT8 KV 다중 슬롯 서버에서는 캐시 적중 길이에 따른 차이를 줄이기 위해 한 번에 처리하는 프롬프트가 128행 이하이면 Q4_K 프리필에 같은 Tensor Core 연산을 적용합니다. 그보다 길면 큰 행렬 곱 한 번으로 처리하며, 긴 프롬프트에서 몇 배 빠릅니다. 그래서 INT8 KV에서는 긴 프롬프트의 일부가 이미 캐시되어 있으면 답이 달라질 수 있습니다. 기본 디코드는 동시 요청 간 누적 순서를 맞추므로 요청 4개 이상에서 느려질 수 있습니다. 회귀 검사는 실행 중인 로컬 서버에 `python tests/check_dense_batch_parity.py`로 수행합니다. INT8 KV에서는 이 검사가 불일치를 보고할 수 있습니다. `--kv-f16`을 사용하면 불일치가 드물어지지만 완전히 없어지지는 않습니다.

#### C. `Hy4.1-flash` (`hy4`) 및 `DeepSeek-V4.1-Flash` (`ds41`)

```bash
# Hy4.1-flash (220B 하이브리드 Gated-MLA + LatentMoE + 0-VRAM Engram RAM + DFly2.1)
./build-cuda/vx serve /path/to/hy41-flash-vtq.gguf --stages auto --host 127.0.0.1 --port 8080

# DeepSeek-V4.1-Flash (무변환 HF SafeTensors 디렉터리, VTQ GGUF v3, 또는 .vxds 샤드)
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

---

## 아키텍처 × 모델 지원 매트릭스

[`src/arch/execution_tier.h`](src/arch/execution_tier.h)에서 직접 도출되며 로컬 바이너리에서 **`vx arch-matrix`** (`--json -`)로 실시간 조회할 수 있습니다:

| 모델 패밀리 (대표 모델) | Volta (`sm_70`: V100 / Titan V) | Turing (`sm_75`: RTX 6000/8000 / 2080 Ti / T4) | Ampere (`sm_80/86`: A100 / CMP 170HX / RTX 30) | Ada (`sm_89`: RTX 4060–4090 / L40S / 6000 Ada) | Hopper (`sm_90a`: H100 / H200 / GH200) | Blackwell (`sm_100a/103a/120a/121a`: B200 / B300 Ultra / RTX 50 / Spark) | Pascal (`sm_61`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **범용 Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama-3.3 70B, Qwen3-32B)* | ⭐ **네이티브 특화**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`, `TP=2/4`, 50L Vision | ⭐ **네이티브 특화**<br>`TuringQ TQ4` `IMMA.8832`, `IMMA.8816`, `HMMA.1688` (`<=64 KiB` SMEM) | ⭐ **네이티브 특화**<br>`FITQ 2.0` / `FITQ 1.0` & `FITQ-128` `IMMA`, INT4 TC, 3-Way 하이브리드, `DFlash-2` | ⭐ **네이티브 특화**<br>`Ada-Dual-8`: `AdaPair-S8` IMMA + 풀레이트 `FP8 E4M3/128` + 적응형 L2 | ⭐ **네이티브 특화**<br>네이티브 **`MXFP8`** (`667–701 TFLOPS`), `FITQ 2.0` `wgmma.s8`, `W4A8-FP8` WGMMA, 228 KiB FA3/FP8-KV, `2×1` 클러스터 TMA 2D + PDL, 50 MiB L2 | ⭐ **네이티브 특화**<br>`sm_100a/103a` `tcgen05`/TMEM (227 KiB) · `sm_120a/121a` `NVFP4`, `MXFP8` 2×, TMA Reduce-Add | ✅ **포터블 호환**<br>범용 GGUF & 역양자화 TC/SIMT |
| **`hy4` 하이브리드 MLA + LatentMoE**<br>*(Hy4.1-flash 220B + Engram + DFly2.1)* | ⭐ **네이티브 특화**<br>`HMMA.884` / DirectRegBook `VTQ`, Lamport Hier-6, `DFly2.1` | ⭐ **네이티브 특화**<br>`IMMA.8816` / `HMMA.1688` (`<=32 KiB/CTA`), `VTQ`+`FITQ`, `DFly2.1` | ⭐ **네이티브 특화**<br>`IMMA.16832` / `HMMA.16816` `cp.async`, Lamport NVLink, CUDA Graph | ⭐ **네이티브 특화**<br>`AdaPair-S8` + `FP8 E4M3` 프리필 + 17.7 MiB SWA L2 고정 | ⭐ **네이티브 특화**<br>`FITQ 2.0` + `W4A8-FP8`/`MXFP8` WGMMA + 228 KiB MLA + TMA + PDL + 50 MiB L2 | ⭐ **네이티브 특화**<br>`MXFP8`/`VTQ`/`FITQ` Gated-MLA + LatentMoE + `DFly2.1` | ✅ **포터블 호환**<br>범용 CUDA 폴백 |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **네이티브 특화**<br>`FITQ 2.0` & `VTQ 1.0` `HMMA.884`, 3-Tier, `DFlash2`/`MTP` | ⭐ **네이티브 특화**<br>`IMMA.8816/8832` `FITQ-128` & `HMMA.1688` GDN/QSA | ⭐ **네이티브 특화**<br>`FITQ 2.0` / `FITQ-128` `IMMA`, PCIe/NVLink `TP+EP`, `1×RAM mmap` | ⭐ **네이티브 특화**<br>`Ada-Dual-8`: IMMA `FITQ`/`VTQ` + 적응형 L2 영속성 | ⭐ **네이티브 특화**<br>`FITQ 2.0` / `FITQ-128` 2-WG WGMMA + QSA WGMMA + Q8 V2 + TMA + PDL + NVLink 4.0 | ⭐ **네이티브 (`sm_120a/121a`)** · ✅ **포터블 (`sm_100a/103a`)**<br>5세대 `NVFP4`/`MXFP4` (`mxf4nvf4`) + `MXFP8`/`VTQ` MoE | ✅ **포터블 호환**<br>범용 TC / `__dp4a` 폴백 |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B & Flash-422B)* | ⭐ **네이티브 특화**<br>`VTQ 1.0` `HMMA.884`, 비대칭 `TP+EP` | ⭐ **네이티브 특화**<br>`FITQ 1.0` `IMMA.8816` + `HMMA.1688` MQA/Linear | ⭐ **네이티브 특화**<br>`FITQ 1.0` `128×128 IMMA`, `LL128-F16` 호스트 링, `0 B` 스필 | ⭐ **네이티브 특화**<br>IMMA `FITQ 1.0` + 적응형 L2 영속성 | ⭐ **네이티브 특화**<br>Grouped `MXFP4` `W4A8-FP8` 2-WG WGMMA + FP16 밀집 섀도 풀(`R>=8`, Graph 안전) + 무플래그 `TP+EP` auto-DP 바이패스 + Pack 5J NM ZeroSkip + NVLink 4.0 | ⭐ **네이티브 (`sm_120a/121a`)** · ✅ **포터블 (`sm_100a/103a`)**<br>5세대 `MXFP4`/`NVFP4` & `MXFP8` + Flash-422B 가변 `ffn_exp_ff` | ✅ **포터블 호환**<br>범용 FP16/역양자화 폴백 |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ⭐ **네이티브 특화**<br>네이티브 `sm_70` `HMMA.884` + FlashPrefill + `DFlash B=16` | ⭐ **네이티브 특화**<br>네이티브 `sm_75` `HMMA.1688` + `DFlash B=16` | ⭐ **네이티브 특화**<br>네이티브 `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ⭐ **네이티브 특화**<br>네이티브 `sm_89` SWA+Global `K==V` + `DFlash B=16` + 적응형 L2 | ⭐ **네이티브 특화**<br>`FITQ 2.0` + `W4A8-FP8` WGMMA + FA3 + TMA + PDL + 50 MiB L2 | ⭐ **네이티브 (`sm_120a/121a`)** · ✅ **포터블 (`sm_100a/103a`)**<br>네이티브 `sm_120a/121a` `MXFP8`/`mxf4nvf4`/`IMMA` + 풀레이트 FlashPrefill + `DFlash B=16` | ✅ **포터블 호환**<br>범용 FP16/역양자화 폴백 |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **네이티브 특화**<br>`HMMA.884` Reg-FP8/MXFP4, Zero-Serial 멀티-GPU | ✅ **포터블 호환**<br>범용 CUDA 폴백 | ⭐ **네이티브 특화**<br>`IMMA` + `cp.async` CSA2 + TP2 그래프 + 40 MB L2 영속성 | ⭐ **네이티브 특화**<br>`HMMA.16816` + 72 MiB L2 영속성 + 호스트 매핑 `LL128` | ⭐ **네이티브 특화**<br>이중 버퍼링 SMEM VTQ WGMMA + `P4B coop4` 제로-스필 + 2-랭크 128-bit Lamport(`lamport2=0ULP`) + `Ds41GpuKvSlab` + 228 KiB MLA + `pf_super=16384` | ⭐ **네이티브 (`sm_120a/121a`)** · ✅ **포터블 (`sm_100a/103a`)**<br>5세대 `MXFP4`/`NVFP4` & 풀레이트 `MXFP8` CED MoE | ✅ **포터블 호환**<br>범용 CUDA 폴백 |

---

## Xceed 생태계: 12-포크 허브-앤-스포크 구조

모든 특화 포크는 이 단일 SSOT에서 직교하는 두 CMake 축 **`CX_ARCH_PACKS`** × **`CX_MODEL_SCOPE`** (`all` vs `dense`)로 결정론적 빌드·추출(`scripts/export_fork.py`)됩니다:

```mermaid
flowchart TD
  HUB["CUDAXceed v1.1.0 — 업스트림 SSOT 허브\nVolta sm_70 · Turing sm_75 · Ampere sm_80/86 · Ada sm_89 · Hopper sm_90a · Blackwell sm_100a/103a/120a/121a (+Pascal sm_61)\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["6개 통합 MoE + Dense 포크 (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · FITQ 2.0 / VTQ 1.0 · HMMA.884"]
    TX["TuringXceed\nsm_75 · TuringQ TQ4 · IMMA.8832"]
    AX["AmpereXceed\nsm_80/86 · FITQ 2.0 / 1.0 · IMMA"]
    ADX_M["AdaXceed\nsm_89 · Ada-Dual-8 (IMMA+FP8)"]
    HX["HopperXceed\nsm_90a · WGMMA · MXFP8 · W4A8-FP8"]
    BX["BlackwellXceed\nsm_100a/103a/120a/121a · tcgen05 / NVFP4"]
  end

  subgraph DENSE["6개 경량 독립 Dense/VLM 포크 (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vxd + vx)\nsm_70 · FITQ 2.0 / VTQ 1.0 · TP=2/4"]
    TXD["TuringXceed-Dense (txd + vx)\nsm_75 · TuringQ TQ4 · 64 KiB SMEM"]
    AXD["AmpereXceed-Dense (axd + vx)\nsm_80/86 · FITQ 2.0 / 1.0 · INT4 TC"]
    ADXD["AdaXceed-Dense (adx + vx)\nsm_89 · Ada-Dual-8 · 적응형 L2"]
    HXD["HopperXceed-Dense (hxd + vx)\nsm_90a · FITQ 2.0 · MXFP8 · 228 KiB FA3"]
    BXD["BlackwellXceed-Dense (bxd + vx)\nsm_100a/103a/120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["동반 양자화 및 튜닝 생태계"]
    T1["Morrowmake/fitq (FITQ 2.0) · XQ (VTQ) · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & TX & AX & ADX_M & HX & BX
  HUB --> VXD & TXD & AXD & ADXD & HXD & BXD
  T1 --- HUB
```

### 12개 아키텍처 특화 파생 저장소 및 프로필 (`v1.1.0`)

| 포크 프로필 / 저장소 | 대상 GPU 아키텍처 | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | 생성 바이너리 |
| :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *(기본 허브)* | `nvcc` 지원 전 SM (`sm_61..sm_121a`) | `all` *(자동 필터)* | `all` *(MoE + Dense)* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **`voltaxceed`** (`VoltaXceed`) | Volta `sm_70` *(V100 / Titan V, CUDA 12.8–12.9)* | `volta;portable` | `all` | `vx` *(+ 스위트)* |
| **`turingxceed`** (`TuringXceed`) | Turing `sm_75` *(Quadro RTX 6000/8000 / 2080 Ti / T4)* | `turing;portable` | `all` | `vx` *(+ 스위트)* |
| **`amperexceed`** (`AmpereXceed`) | Ampere `sm_80;sm_86` *(A100 / CMP 170HX / RTX 30)* | `ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`adaxceed`** (`AdaXceed`) | Ada `sm_89` *(RTX 4060–4090 / L40S / RTX 6000 Ada)* | `ada;ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`hopperxceed`** (`HopperXceed`) | Hopper `sm_90a` *(H100 SXM5/PCIe/NVL / H200 / GH200)* | `hopper;ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`blackwellxceed`** (`BlackwellXceed`) | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *(B200 / B300 Ultra / RTX 50 / Spark)* | `blackwell;ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`voltaxceed-dense`** (`VoltaXceed-Dense`) | Volta `sm_70` *(경량 Dense/VLM 전용)* | `volta;portable` | `dense` *(MoE 제외)* | `vxd` + `vx` 별칭 |
| **`turingxceed-dense`** (`TuringXceed-Dense`) | Turing `sm_75` *(경량 Dense/VLM 전용)* | `turing;portable` | `dense` *(MoE 제외)* | `txd` + `vx` 별칭 |
| **`amperexceed-dense`** (`AmpereXceed-Dense`) | Ampere `sm_86;sm_80` *(경량 Dense/VLM 전용)* | `ampere;portable` | `dense` *(MoE 제외)* | `axd` + `vx` 별칭 |
| **`adaxceed-dense`** (`AdaXceed-Dense`) | Ada `sm_89` *(경량 Dense/VLM 전용)* | `ada;ampere;portable` | `dense` *(MoE 제외)* | `adx` + `vx` 별칭 |
| **`hopperxceed-dense`** (`HopperXceed-Dense`) | Hopper `sm_90a` *(경량 Dense/VLM 전용)* | `hopper;ampere;portable` | `dense` *(MoE 제외)* | `hxd` + `vx` 별칭 |
| **`blackwellxceed-dense`** (`BlackwellXceed-Dense`) | Blackwell `sm_100a;sm_103a;sm_120a;sm_121a` *(경량 Dense/VLM 전용)* | `blackwell;ampere;portable` | `dense` *(MoE 제외)* | `bxd` + `vx` 별칭 |

> **Blackwell 데이터센터 옵트인 (`B200` / `B300 Ultra`)**: 기본 릴리즈 빌드는 `sm_70..sm_120a`(`BlackwellXceed*`는 x86_64 `120a-real` / ARM64 `121a-real`)를 대상으로 하며, `sm_100a` / `sm_103a`(`B200` / `B300 Ultra`)는 `-DVX_CUDA_ARCH="100a-real;103a-real"`로 명시적 옵트인 빌드합니다.

---

## 통합 엔진 핵심 기능

| 영역 | 내장 기능 요약 |
| :--- | :--- |
| **네이티브 양자화 코덱 및 70종+ 가중치 포맷** | 전용 **`XQ v4.0` + `XQ-KV v2`**(v2.2 / v3.0 100% 와이어 호환: `VXQ v2.1` `80..92`·`ATXQ v2` `96..108` — Dense, MoE, CPU AVX2 INT8 오프로드, `TP=2/4` NVLink, `DFlash-2`; `TXQ v1` `112..117` — Dense, CPU AVX2, `TP=2/4`, `DFlash-2`; 144/160-블록 디커플링 `wo`/`ffn_down` 융합, `XQ-Forge v4.0`, `head_dim ∈ {128, 256, 512}` `TP=2/4` `O(N)` 프리필 + `GQA4-Shared Split-KV` `XQ-KV v2`), **`FITQ 2.0`**(`Container v2`, 15-code 트렐리스 + Plain8 + Block-128 A8 + 8-way AVX2 CPU 오프로드), Volta `VTQ 1.0`, Turing `TuringQ TQ4`, 공식 `FITQ 1.0`, `FITQ-128`, Hopper **`MXFP8`**(`667.0–700.8 TFLOPS`)/`W4A8-FP8`/`FP8-E4M3-KV`, Blackwell `NVFP4`/`MXFP4`/`MXFP8`, `NL3`/`NL4`, 표준 GGUF 30종+, 원본 SafeTensors |
| **무손실 투기적 디코딩 및 품질 제어** | 엄격 무손실 기본값(`--mode default`), `DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`DFly2.1`/`Suffix 2.0`, 무손실 2-bit 드래프트 헤드 프록시 및 융합 `topk_sliced`, Grammar Jump-Forward, `--lang-guard`, `--ko-en-penalty`, `--reasoning-replay` |
| **3-Tier 메모리, KV 캐시 및 이종 멀티-GPU** | `VRAM ↔ RAM ↔ NVMe`, 3-Way 하이브리드, 1× `mmap`, PCIe/NVLink `TP+EP`/`PP`/`Peer`/`Hybrid`, SuperChunk-Auto, 10모드 KV(`FP8-E4M3`, Paged Radix FP4 KV, 평균 중심 `2/3/4-bit` `XQ-KV v2` 포함), `HiCache`, 교차 아키텍처 `RankRoute` + `PeerLinkPolicy` + Silicon Atlas 동적 퓨즈 프로브 |
| **상용 멀티 프로토콜 서빙 및 VLM** | OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`), Anthropic (`/v1/messages`, `/count_tokens`), Ollama (`/api/*`), Prometheus (`/metrics`), 원자적 Router 모드 핫스왑, Muse `to=self` 추론 분리, 27L/50L 비전, 런타임 LoRA |

---

## 실측 멀티-아키텍처 벤치마크 (`v1.1.0`)

아래 수치는 모두 **14개 실물 하드웨어 리그 / 15개 마스터 요약 프로필** (**6대 네이티브 아키텍처** 전 세대)의 정격 TDP 장비에서 표준 **`sparkDash` (EN) + `sparkDash-KO` (KO)**, TTFT 분리 `vx-prefill`, 워밍업 제외 Best-of-3(`--reps 4`; 별도 표기 시 Best-of-2), 엄격 무손실 검증(`--no-relax`)으로 직접 실측했습니다. 리그별 전체 실측 표: **[docs/BENCHMARKS.ko.md](docs/BENCHMARKS.ko.md)**.

### 1. 아키텍처별 대표 실측 하이라이트 (단일 GPU & 멀티-GPU)

| 아키텍처 & 하드웨어 | 모델 & 양자화 / 메모리 배치 | 순수 프리필 (`4K / 16K / 32K`, `tok/s`) | 무손실 RAW `T=0.0` (`평균 / 최고 tok/s`) | 무손실 투기 `T=0.0` (`평균 / 최고 tok/s`, `E[τ]`) | 다중 사용자 서빙 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Volta `sm_70`**<br>`1× / 2× V100` (`FITQ 2.0`) | **`Muse-Glimmer-1.5-30B`**<br>**`FITQ 2.0`** *(풀-VRAM & 64코어 EPYC AVX2 오프로드)* | 1× 4K: **`626.2`** *(4.11×)*<br>2× TP2 4K: **`1,133.3`** *(3.82×)* | 1× `M=1`: **`51.80`** *(2.49×)*<br>2× TP2: **`74.39`** *(2.39×)* | — | 1× `C=2` **`55.90/75.60`** · `C=8` **`78.65`** · AVX2 오프로드 **`9.60`** (`22.9×`), 스필 `0 B` |
| **Volta `sm_70`**<br>`6× V100-SXM2-16GB` (`NV2 4+2`) | **`Hy4.1-flash` (`220B`)**<br>`VTQ 3.1 bpw` *(100% HBM2 + RAM Engram)* | **`1,741.8 / 1,585.3 / 1,488.6`**<br>*(8K: `1,656.2`)* | **`85.47 / 87.55`** | `DFly2.1`: **`130.46 / 180.91`**<br>*(`E[τ]` `3.51 / 5.77`)* | 6사이클, `CUPTI dropped=0` |
| **Volta `sm_70`**<br>`1× V100` (`16G SXM2` / `32G PCIe`) | **`Muse-Glimmer-1.5-30B`**<br>`VTQ T3.5` (16G) / `VTQ T4` (32G) | 32G: **`1,351.4 / 1,265.4 / 1,100.1`** | 16G: **`41.89 / 42.50`**<br>*(C1 `25.33` 대비 +65.4%)* | `DFlash2`: 16G **`192.72 / 322.72`**<br>32G **`180.38 / 339.94`** *(`E[τ]` `15.94`)* | 32G `C=16` 합산 **`420.29`** / 순수 **`544.76`** |
| **Turing `sm_75`**<br>`1× / 2× Quadro RTX 6000 24GB` | **`Gemma-4-12B`** `VTQ` (1×) · **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw` (2×) | 12B: **`1,623.4 / 1,250.7 / 940.6`**<br>95B: **`2,032.8 / 2,007.7 / 1,970.7`** | 12B: **`56.64 / 57.77`**<br>95B: **`127.39 / 137.63`** | 12B `DFlash2`: **`218.13 / 358.35`**<br>95B `MTP`: **`138.12 / 161.68`** | `TuringQ TQ4` `W4A4` **`190.3 T`** GEMM / **`156.5 T`** E2E (`cos >= 0.999978`, 스필 `0 B`) |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`NemoChonk-Flash-422B`**<br>`FITQ 1.0 + MTP-MXFP4` *(100% HBM2e)* | **`4,124.2 / 3,856.9 / 3,845.5`**<br>*(VTQ C4 `3,354.1` 대비 +23.0%)* | **`81.27 / 82.98`** | `MTP`: **`176.18 / 254.28`**<br>*(`E[τ]` `4.45 / 7.29`)* | `C=16` **`1,194.81`** / overlap **`1,282.02`**, `CUPTI dropped=0`, 스필 `0 B` |
| **Ampere `sm_80`**<br>`1× / 2× A100-SXM4-80GB NV12` | **`Hy4.1-flash` (`220B`)**<br>`VTQ 3.1 bpw` *(100% HBM2e + RAM Engram)* | 1×: **`2,444.0 / 2,358.4 / 2,298.0`**<br>2×: **`3,980.1 / 3,791.1 / 3,636.6`** | 1×: **`75.80 / 76.44`**<br>2×: **`94.59 / 95.97`** | `DFly2.1 v2`: 1× **`101.05 / 157.11`**<br>2× **`137.55 / 217.53`** *(`E[τ]` `6.27`)* | 10사이클, 100% CUDA Graph, `CUPTI dropped=0` |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NV12` | **`DeepSeek-V4.1-Flash-1214`**<br>`VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** | `DSpark`: **`128.02 / 160.84`**<br>*(`E[τ]` `5.58 / 6.54`)* | C5 수렴 (C4→C5 `<0.5%`), `CUPTI dropped=0` |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` (`350W`) | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B: **`2,555.9 / 2,026.8 / 1,556.7`**<br>*(C1 대비 8.72× / 11.74×)* | Q4: **`174.69 / 228.75`**<br>G4: **`89.83 / 104.36`** | Q4 `DFlash2/DMTP`: **`331.72/508.00`** & **`356.09/482.89`** · G4: **`118.97 / 221.54`** | Q4 `C=16` **`1,803.87 / 1,999.37`** · Muse `C=16` **`1,328.76 / 1,800.91`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *(Win11 WDDM)* | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` 하이브리드 | Q4: **`3,120.3 / 3,415.5 / 3,410.7`**<br>Muse: **`1,043.1 / 936.4 / 847.0`** | Q4: **`68.66 / 69.86`**<br>Muse: **`16.31 / 16.48`** | Q4 `DFlash2`: **`140.35 / 203.38`**<br>Muse `DFlash2`: **`75.69 / 125.91`** | 듀얼-NUMA AVX2 하이브리드 오프로드 + WDDM 안전 |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB` (`450W`) | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4: **`14,407.3 / 16,522.1 / 17,272.2`**<br>G12B: **`9,258.1 / 7,825.8 / 6,544.4`** | Q4: **`222.97 / 296.30`**<br>G12B: **`111.58 / 112.39`** | Q4: **`490.15 / 772.35`** · G12B: **`603.87 / 916.40`** · Muse: **`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** |
| **Ada `sm_89`**<br>`1× RTX 4060 Ti 16GB` (`165W`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`4,786.2 / 5,263.2 / 5,294.9`**<br>G12B: **`2,615.7 / 2,192.8 / 1,802.8`** | Q4: **`96.92 / 134.98`**<br>G12B: **`37.26 / 37.43`** | Q4: **`221.31 / 322.25`** · G12B: **`218.97 / 312.34`** · Muse: **`150.38 / 238.36`** | G12B `C=16` **`987.41 / 1,054.13`** |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *(Cycle 11b)* | **`Muse-30B`** `FITQ 2.0` / `NVFP4-SP` · **`Qwen4-35B`** `FITQ 3.4bpw` · **`NemoChonk-95B`** `MXFP4` | FITQ2: **`11,951.1 / 10,899.1 / 9,839.0`** *(7.01×)*<br>NVFP4: **`12,235.0 / 10,956.6 / 9,896.4`** *(6.58×)*<br>Q4: **`23,263.0 / 22,159.8 / 21,673.6`** · 95B: **`12,682.7 / 13,254.2 / 12,777.2`** *(6.75×)* | FITQ2: **`133.58`** · NVFP4: **`127.74`** *(5.81×)*<br>Q4: **`288.34`** · 95B: **`203.62`** *(옵트인 `213.30`)* | Q4 `DFlash2-B16`: EN Struct **`826.55`** (`E[τ]=8.47`), Code **`760.91`** (`8.47`), JSON-G **`529.51`** (`4.98`), KO **`817.51`** (`8.47`) · 95B `MTP`: Code **`373.43`** (`3.10`) / Struct **`292.12`** (`2.65`) | `C=16` FITQ2 **`908.65/1,036.84`** (`6.59×`) · NVFP4 **`1,106.24/1,248.65`** · Q4 **`933.01/1,123.32`** · 95B **`897.27/998.10`** · `MXFP8` **`667.0 TFLOPS`**, `CUPTI dropped=0`, `STL=0` |
| **Hopper `sm_90a`**<br>`1× H100 80GB SXM5` *(대형 MoE 오프로드 W5–W6)* | **`NemoChonk-422B`** `MXFP4` *(32.3–34.4% HBM3)* · **`DeepSeek-V4.1-Flash`** `VTQ-T3` *(70.7–84.1% S3-FIFO 히트 + Engram)* | 422B: **`1,179.7 / 2,332.9 / 2,815.6`** *(2.30×)*<br>DS4.1: **`1,049.3 / 1,486.5 / 1,547.4`** *(mmap `1,681.3`)* | 422B: **`33.52`** *(1.43×)*<br>DS4.1: Struct **`38.25`** / Code **`23.52`** | 422B `MTP`: EN Struct **`61.09`** (`2.67`) / KO Code **`62.74`** (`3.43`) · DS4.1 `DSpark`: EN Struct **`44.46`** (`6.35`) / KO Struct **`49.08`** (`6.35`) | 422B `C=16` **`103.01/151.97`** (`noimma 157.26`) · DS4.1 `C=8` **`50.31/56.27`** · `CUPTI dropped=0` |
| **Hopper `sm_90a`**<br>`2× H200 141GB SXM5 NV18` *(100% HBM3e Cycle 2)* | **`NemoChonk-422B`** `MXFP4` (`TP+EP-2`) · **`DeepSeek-V4.1-Flash`** `VTQ-T3` (`TP+EP-2`, `0` 콜드 + Engram) | 422B: **`6,023.7 / 6,235.8 / 6,103.9`**<br>DS4.1: **`6,241.0 / 7,920.9 / 8,227.0`** *(정확 `next=`, `+52–56%`)* | 422B: **`115.33`** (`45 ms`)<br>DS4.1: **`130.00`** (`38 ms`, `lamport2=0ULP`) | 422B `MTP`: EN Struct **`166.72`** (`2.70`) / Code **`147.64`** (`2.44`) · DS4.1 `DSpark`: EN Struct **`320.41`** (`6.35`) / KO Struct **`322.38`** (`6.35`) / KO Code **`305.03`** (`6.51`) / `T=0.7` **`295.26`** | 422B 무플래그 `C=16` **`578.54/642.69`** (`411 ms`, C1 auto-DP 대비 `3.81×`) · DS4.1 `C=8` **`80.14/81.10`** · `MXFP8` **`695.9/700.8 TFLOPS`**, `CUPTI dropped=0` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` (`600W`) | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4: **`20,603.3 / 23,962.8 / 25,670.0`**<br>Muse: **`11,879.7 / 10,921.7 / 10,047.4`** | Q4: **`282.96 / 369.35`**<br>G31B: **`76.23 / 76.79`** · 70B: **`47.01`** | Q4 `DFlash2/DMTP`: **`552.28/866.72`** & **`590.16/818.73`** · G31B: **`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **Blackwell `sm_120a`**<br>`1× RTX 5060 Ti 16GB` (`180W`) | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4: **`5,890.7 / 6,542.6 / 6,606.4`**<br>G12B: **`4,967.3 / 3,746.6 / 2,527.3`** | Q4: **`128.58 / 175.95`**<br>G12B: **`56.18 / 56.56`** | Q4: **`253.45 / 372.90`** · G12B: **`302.08 / 441.16`** · Muse: **`204.66 / 320.96`** | `C=16` G12B **`2,217.32/2,347.56`** · Q4 **`1,482.06/1,649.53`** |
| **Blackwell `sm_120a`**<br>`2× RTX 5090 64GB` *(PCIe 5.0 x8)* | **`NemoChonk-Flash-422B`**<br>`MXFP4 184.2 GiB + MTP-MXFP4` *(swap=0)* | **`1,427.9 / 2,626.1 / 3,010.0`**<br>*(4K ctx4k: `1,487.8`, C1 대비 2.50×)* | C4B-LRU: **`30.52`** Struct / **`29.25`** Code | `MTP`: **`36.46`** Struct (`8.10×`) / **`34.24`** Code (`7.54×`) / **`30.87`** JSON-Guided | `C=16` RAW **`76.11 / 96.39`**, `CUPTI dropped=0` |

---

## 검증 및 릴리즈 게이트 요약

| 검증 게이트 | 검증 결과 |
| :--- | :--- |
| **Linux 7-Arch CUDA & Hopper `sm_90a` 게이트 (`v1.1.0` + Cycle 11b / H200 Cycle 2, GCC 13.3 + CUDA 12.9, `-DVX_WERROR=ON`)** | **37/37 CTest** (H100 `47.02 s`), Cycle 11b `vx dense kcheck` **`0 failure(s)`**, H100 및 `2× H200` 양 GPU `vx gpu-kcheck --synthetic` Hopper **`0 failure(s)`** (`hopper sm_90a ds41` `0 failure(s)` 및 Test 17 네이티브 **`MXFP8`** WGMMA **`667.0 TFLOPS`** H100 / **`695.9–700.8 TFLOPS`** H200 포함), `CUPTI dropped=0`, `SW/HW Thermal Slowdown = 0 us`, WGMMA `STL=0`, FITQ 2.0 `0 B` 스필 (`sm_70`/`sm_86` `296` Dense + `119` MoE 커널), `12/12` 포크 내보내기 자가검증 통과 |
| **Linux 6-Arch CUDA 12.9 기준선 (`v1.0.0`, `70;75;80;86;89;120a`)** | **247/247 타깃**, 에러 0, 경고 0, **30/30 CTest**, `119,938` 커널 (`>64 KiB` 정적 SMEM `0`건) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`)** | **236/236 타깃**, 에러 0, 경고 0, **30/30 CTest** |
| **실물 GPU 커널 자가 검증** | Tesla V100 (`sm_70`), RTX 3060 (`sm_86` WDDM), H100 SXM5 및 `2× H200` SXM5 (`sm_90a`) **0 failures** (`vx gpu-kcheck --synthetic` & `vx dense kcheck`) |
| **3-Lane 실사용 E2E QA (`0 failed`)** | **178/178 통과**: Lane A Mock Linux+Windows (`39/39`), Lane B 실물 V100 (`48/48` Gemma 4 31B+비전+DFlash2 & `44/44` Qwen4-35B+DFlash2), Lane C 실물 Windows 11 RTX 3060 WDDM (`47/47` Muse 30B+DFlash2) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 마일스톤 및 최종 릴리즈 diff 전 구간 상한 라운드(`max`/`high`, `-s read-only`) → **`P0=0 / P1=0`** |
| **라이선스 및 저작권 표기 위생** | **MIT License** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (`Morrowmake/fitq`, `sparkDash`, `VTQ`, `stb`, Hopper) + 금지 라이선스 스캔 **0 hits** |

---

## 사전 양자화 모델 허브

<!-- XCEED_HF_MODELS_START -->
SHA-256 검증이 완료된 사전 양자화 번들과 투기적 드래프터가 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)에 공개되어 있습니다 — 총 **178**종 (**178**종 라이브 · **0**종 업로드 중, 전체 4개국어 카탈로그: **[docs/MODELS.ko.md](docs/MODELS.ko.md)** · **[English](docs/MODELS.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)**):

| 모델 패밀리 | 체크포인트 | 포맷 | 대표 체크포인트 (Standard & Uncensored) |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.ko.md#1-nemochonk-flash-422b) | **6** (`6` 라이브) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **표준**: **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)<br>**Uncensored**: [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) |
| [**Hy4.1-flash (220B)**](docs/MODELS.ko.md#2-hy41-flash-220b) | **8** (`8` 라이브) | `Shared`, `VTQ 1.0` | **표준**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.ko.md#3-deepseek-v41-flash-1214) | **8** (`8` 라이브) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` | **공유 / Engram**: [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) · [Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)<br>**표준**: [FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) · [FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) · [FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) · **Uncensored**: **[VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3)** |
| [**NemoChonk-Nano-95B**](docs/MODELS.ko.md#4-nemochonk-nano-95b) | **18** (`18` 라이브) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` | **표준**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)<br>**Uncensored**: [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.ko.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` 라이브) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` | **표준**: [FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) · [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) · **드래프터**: [DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)<br>**Uncensored**: [FITQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [FITQ 4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) · [VTQ 3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) · [Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) |
| [**Qwen4-35B-A3B**](docs/MODELS.ko.md#6-qwen4-35b-a3b) | **39** (`39` 라이브) | `XQ v4.0`, `FITQ 2.0`, `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` | **표준**: [FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) · [FITQ-128 3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) · [FITQ-128 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · **드래프터**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)<br>**Uncensored**: [FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw) · [FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw) · [FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.ko.md#7-gemma-4-26b-a4b-moe) | **5** (`5` 라이브) | `FITQ 1.0` | **표준**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) |
| [**범용 Dense & VLM**](docs/MODELS.ko.md#8-universal-dense--vlm) | **65** (`65` 라이브) | `XQ v4.0`, `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` | **표준**: [Muse-30B FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Muse-30B FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw) · [Muse-30B NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) · [Muse-30B VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [Gemma-4-31B NVFP4+VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [Gemma-4-12B NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [Llama-3.3-70B](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [Qwen3-32B](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)<br>**Uncensored**: [Muse-30B Unc FITQ2 12G](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full) · [Muse-30B Unc FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Muse-30B Unc NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) · [Gemma-4-31B Unc VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) · [Gemma-4-12B Unc NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) · [Llama-3.3-70B Unc](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) · [Qwen3-32B Unc](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) · [G4-MeroMero-v2-31B](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) |

- **전체 178종 상세 카탈로그**: **[docs/MODELS.ko.md](docs/MODELS.ko.md)** · **[English](docs/MODELS.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)** · `vx pull --list`로 VRAM 맞춤 프리셋 즉시 다운로드.
- **양방향 자동 동기화**: `python scripts/sync_hf_catalog.py --fetch-live --with-sizes --sync-github`로 GitHub 카탈로그와 Hugging Face 모델 카드를 상시 동기화할 수 있습니다.
<!-- XCEED_HF_MODELS_END -->

---

## 문서 안내

| 문서 | 내용 |
| :--- | :--- |
| **[docs/RELEASE_NOTES_v1.2.2.ko.md](docs/RELEASE_NOTES_v1.2.2.ko.md)** · **[English](docs/RELEASE_NOTES_v1.2.2.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.2.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.2.ja.md)** | `v1.2.2` 패치 릴리즈 노트: 네이티브 Gemma 4 MoE FITQ 1.0 `.fitq` 서빙(`VoltaXceed#83`, 단일 GPU·TP+EP 글로벌 `amax` A8, `Int8Row` 임베딩, V100 `42.78`/`56.81 tok/s` 실증) 및 Mistral 5 `vtq_mod` 64-토큰 Paged/Hybrid VRAM+RAM KV(`VoltaXceed#84`, `--kv-ram[=auto|0|1]`, 256K/512K 전문가 VRAM `+1.77 GB` 확보·순수 RAM 대비 `2.86×` TTFT), `163/163` 하드닝 픽스처 및 Codex `gpt-6.3-astra` 3라운드 (`P0=0 · P1=0`) |
| **[docs/RELEASE_NOTES_v1.2.1.ko.md](docs/RELEASE_NOTES_v1.2.1.ko.md)** · **[English](docs/RELEASE_NOTES_v1.2.1.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.1.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.1.ja.md)** | `v1.2.1` 패치 릴리즈 노트: 실사용 전방위 하드닝(서빙·API·토크나이저·CLI, 멀티슬롯·멀티GPU·Paged-KV·Hopper, 128비트 `GgmlTypeBitset` 및 WDDM 가드 P0 12건 + P1 17건 + Codex R1 7건 수정), 영구 CI/GPU 회귀 차단 게이트(`144/144` 하드닝 픽스처, UBSan `0` UB, `39/39` E2E Lane A) 및 Codex `gpt-6.3-astra` `# READY TO MERGE` (`P0=0 · P1=0`) |
| **[docs/RELEASE_NOTES_v1.2.0.ko.md](docs/RELEASE_NOTES_v1.2.0.ko.md)** · **[English](docs/RELEASE_NOTES_v1.2.0.md)** · **[简体中文](docs/RELEASE_NOTES_v1.2.0.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.2.0.ja.md)** | `v1.2.0` 마이너 릴리즈 노트: CUDA 12.5+ Green Contexts SM 파티셔닝(`libcuda` 정적 링크 0건, 보조 커널 지연 `p50 212.0×` / `p95 104.5×` 격리), `M=1` `ATXQ`/`VXQ` FFN 단일 런치 Persistent 메가커널(`0 B` 스필), `VoltaXceed` PR `#77` `CpuLane` 세대 캐시 업스트림 통합(+동시성 수정 2건) 및 실기 이슈 6건 수정(`CUDAXceed #37`, `VoltaXceed #78–#82`) |
| **[docs/RELEASE_NOTES_v1.1.3.ko.md](docs/RELEASE_NOTES_v1.1.3.ko.md)** · **[English](docs/RELEASE_NOTES_v1.1.3.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.3.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.3.ja.md)** | `v1.1.3` 패치 릴리즈 노트: V100·RTX 3060·H100 특화 양자화(`VXQ`/`ATXQ`/`TXQ`/`HXQ WGMMA+TMA`/`XQ-KV v2`/`FITQ 2.0 MoE`) 물리 루프라인 최적화 (`C=64` 최대 `6,137.5 tok/s`, `~5K` PF `3.76×`, `XQ-KV v2` `4.05×`–`5.56×`, `FITQ 2.0` `M=16/256` 최대 `3.19×`/`156.2 TOPS`, `0 B` 스필) |
| **[docs/RELEASE_NOTES_v1.1.2.ko.md](docs/RELEASE_NOTES_v1.1.2.ko.md)** · **[English](docs/RELEASE_NOTES_v1.1.2.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.2.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.2.ja.md)** | `v1.1.2` 패치 릴리즈 노트: Hopper `sm_90a` `Qwen3-8B-Q8_0` 물리 상한 포화(PR `#34`, `C=128` `13,065 tok/s`), FITQ 2.0 `plain8` Tensor Core 프리필(`#28`), Paged KV 입장 제어, `OpenAIServer` 고동시성 버스트 안정화 및 6-샤드 CI OOM 방지 |
| **[docs/RELEASE_NOTES_v1.1.1.ko.md](docs/RELEASE_NOTES_v1.1.1.ko.md)** · **[English](docs/RELEASE_NOTES_v1.1.1.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.1.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.1.ja.md)** | `v1.1.1` 패치 릴리즈 노트: Hopper `sm_90a` Cycle 11b · `2× H200` 풀-VRAM Cycle 2 (`MXFP8` `667–701 TFLOPS`), `DeepSeek-V4.1` 진짜 멀티슬롯 연속 배칭 (`M=B` 최대 16슬롯), `XQ v4.0`/`XQ-KV v2`, CUDA 13 자동 프로브 및 `@USSUERNAME` PR (`#21`, `#24`) |
| **[docs/RELEASE_NOTES_v1.1.0.ko.md](docs/RELEASE_NOTES_v1.1.0.ko.md)** · **[English](docs/RELEASE_NOTES_v1.1.0.md)** · **[简体中文](docs/RELEASE_NOTES_v1.1.0.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.1.0.ja.md)** | `v1.1.0` 마이너 릴리즈 노트: 네이티브 `FITQ 2.0`, Hopper `sm_90a` + 12-포크 생태계(`HopperXceed` / `HopperXceed-Dense`), H100 Cycle 5 루프라인, 40-GPU Silicon Atlas Wave 1–4, Phase 1 루프라인, RTX 3090 7건 수정 및 커뮤니티 PR 3건(`#16`, `#17`, `VoltaXceed#76`) |
| **[docs/RELEASE_NOTES_v1.0.1.ko.md](docs/RELEASE_NOTES_v1.0.1.ko.md)** · **[English](docs/RELEASE_NOTES_v1.0.1.md)** · **[简体中文](docs/RELEASE_NOTES_v1.0.1.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.0.1.ja.md)** | `v1.0.1` 패치 릴리즈 노트: 단일 올인원 7-아키텍처 Linux CUDA 타볼(`499.99 MiB`), Windows 4-팩 zip, 커뮤니티 GGUF 고속 GEMV, 에이전트 서빙 하드닝 및 커뮤니티 PR 7건 |
| **[docs/RELEASE_NOTES_v1.0.0.md](docs/RELEASE_NOTES_v1.0.0.md)** · **[한국어](docs/RELEASE_NOTES_v1.0.0.ko.md)** · **[简体中文](docs/RELEASE_NOTES_v1.0.0.zh-CN.md)** · **[日本語](docs/RELEASE_NOTES_v1.0.0.ja.md)** | `v1.0.0` GA 릴리즈 노트, 통합 요약 및 10개 포크 메이저 버전 맵 |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · **[한국어](docs/BENCHMARKS.ko.md)** · **[简体中文](docs/BENCHMARKS.zh-CN.md)** · **[日本語](docs/BENCHMARKS.ja.md)** | 14개 실물 리그(15개 마스터 요약 프로필) 6대 아키텍처 실측 벤치마크 전체 표 (`1× H100` Cycle 11b + 대형 MoE W5–W6, `2× H200` NV18 풀-VRAM Cycle 2 및 네이티브 `MXFP8` `667.0–700.8 TFLOPS` 포함) |
| **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** · **[한국어](docs/ARCH_FORK_GUIDE.ko.md)** · **[简体中文](docs/ARCH_FORK_GUIDE.zh-CN.md)** · **[日本語](docs/ARCH_FORK_GUIDE.ja.md)** | 2축 `CX_ARCH_PACKS × CX_MODEL_SCOPE` 체계, 12종 포크 프로필, 결정론적 SSOT 내보내기 |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** · **[한국어](docs/QUALITY_GUIDE.ko.md)** · **[简体中文](docs/QUALITY_GUIDE.zh-CN.md)** · **[日本語](docs/QUALITY_GUIDE.ja.md)** | 외국어 혼입 차단, `--lang-guard`, `--ko-en-penalty`, 권장 샘플링 레시피 |
| **[docs/MODELS.ko.md](docs/MODELS.ko.md)** · **[English](docs/MODELS.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)** | 전체 178종 `karwin7664/*` Hugging Face 체크포인트(178종 라이브 + 0종 업로드 중) 및 엔진 호환성 4개국어 카탈로그 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** · **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 실행 파이프라인, 3-Tier 메모리, 정밀도 모드, CLI 및 `VX_*` 환경변수 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | 변경 이력(4개국어), 기여자 검증 게이트, 보안 정책 |
| **[인터랙티브 셋업 허브](https://wjsghk7664.github.io/CUDAXceed/)** *(Web)* | 10초 GPU 셋업 생성기, 퀵 핏 점검, 멀티-아키텍처 실측 벤치마크 및 단일 올인원 7-아키텍처 Linux(`< 500 MiB`) / Windows 다운로드 가이드 |
| **[XceedSimulator (웹 앱)](https://karwin7664-xceed-simulator.static.hf.space)** · **[GitHub 저장소](https://github.com/wjsghk7664/XceedSimulator)** | 정밀 보정 다중 아키텍처 물리 시뮬레이터 (VRAM·대역폭·멀티-GPU·멀티노드·디퓨전 플래닝, 4개국어 UI) |

---

## 라이선스

**MIT License** — 자세한 내용은 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.

동반 Hugging Face 체크포인트는 각 업스트림 모델의 라이선스를 따릅니다(각 모델 저장소에 포함).
