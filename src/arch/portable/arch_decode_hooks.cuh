#pragma once
// src/arch/portable/arch_decode_hooks.cuh
// Portable CUDAXceed default stubs for architecture-specialized decode kernels.
// Compiles cleanly on any CUDA SM (sm_61..sm_121a) with zero runtime overhead.
// Architecture forks replace this header inside src/arch/<pack>/arch_decode_hooks.cuh.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "kern/dense_tc2.cuh"
#include "kern/dense_tc2x.cuh"
#include "kern/dense_ops.cuh"

namespace vx::kern::dense::p15 {

[[nodiscard]] inline constexpr bool hc_q8s_on() noexcept { return false; }
[[nodiscard]] inline constexpr bool ss4_on() noexcept { return false; }
[[nodiscard]] inline constexpr bool l1x_on() noexcept { return false; }
[[nodiscard]] inline constexpr bool rtf16_on() noexcept { return false; }
[[nodiscard]] inline constexpr bool fused_rp_on() noexcept { return false; }

inline constexpr int kQ8sDownRowBytes = 40 * 272;
inline constexpr int kQ8sUpRowBytes = 352;
inline constexpr int kQ8sSlots = 1;

static_assert(kQ8sSlots >= 1, "portable p15 requires at least one placeholder slot");
static_assert(kQ8sDownRowBytes > 0, "kQ8sDownRowBytes must be positive");
static_assert(kQ8sUpRowBytes > 0, "kQ8sUpRowBytes must be positive");
static_assert(!hc_q8s_on(), "portable base must keep hc_q8s_on() disabled");
static_assert(!ss4_on(), "portable base must keep ss4_on() disabled");
static_assert(!l1x_on(), "portable base must keep l1x_on() disabled");
static_assert(!rtf16_on(), "portable base must keep rtf16_on() disabled");
static_assert(!fused_rp_on(), "portable base must keep fused_rp_on() disabled");

// Minimal placeholder device symbols with internal linkage so multi-TU (-rdc=true/-rdc=false)
// builds have no ODR duplicate-symbol conflicts; never written when ss4_on() == false.
[[maybe_unused]] static __device__ float g_q8s_ss4[1][1];

inline void pack_q8_to_q8s_down(const uint8_t*, uint8_t*, int, int) noexcept {}
inline void pack_q8_to_q8s_up(const uint8_t*, uint8_t*, int, int) noexcept {}

[[nodiscard]] inline constexpr bool hc_q8s_supported(
    int, int, int, int, int, int, bool = false, int = T_F16, int = 10240, int = 4) noexcept {
  return false;
}

inline void launch_hc_q8s(
    const exec::WindowHeader*, int,
    const uint8_t*, const uint8_t*,
    const uint8_t*, int, int64_t, bool,
    const float*, float, const float*, int,
    float*, float*, int, float*, float*,
    bool, cudaStream_t) noexcept {}

[[nodiscard]] inline constexpr bool l1x_try_launch(int, const GemvArgs&, int, cudaStream_t) noexcept { return false; }
[[nodiscard]] inline constexpr bool try_launch_router_f16_hilo(int, const GemvArgs&, int, cudaStream_t) noexcept {
  return false;
}
inline void init_device() noexcept {}

}  // namespace vx::kern::dense::p15

namespace vx::kern::dense::hc_tc {

inline constexpr int kSlots = 1;

// Minimal placeholder device symbols with internal linkage so multi-TU (-rdc=true/-rdc=false)
// builds have no ODR duplicate-symbol conflicts; never written when hc_tc_fp16_on() == false.
[[maybe_unused]] static __device__ __half g_hc_xnh[1][1];
[[maybe_unused]] static __device__ float g_hc_xnscl[1][1];

[[nodiscard]] inline constexpr bool hc_tc_on() noexcept { return false; }
[[nodiscard]] inline constexpr bool hc_tc_fp16_on() noexcept { return false; }
[[nodiscard]] inline constexpr int hc_tc_min_r() noexcept { return 999; }
[[nodiscard]] inline constexpr bool router_f16_tc_on() noexcept { return false; }
[[nodiscard]] inline constexpr int router_f16_min_r() noexcept { return 999; }
[[nodiscard]] inline constexpr bool q8_tc_on() noexcept { return false; }
[[nodiscard]] inline constexpr int router_bf16_tc_mode() noexcept { return 0; }

static_assert(kSlots >= 1, "portable hc_tc requires at least one placeholder slot");
static_assert(!hc_tc_on(), "portable base must keep hc_tc_on() disabled");
static_assert(!hc_tc_fp16_on(), "portable base must keep hc_tc_fp16_on() disabled");
static_assert(!router_f16_tc_on(), "portable base must keep router_f16_tc_on() disabled");
static_assert(!q8_tc_on(), "portable base must keep q8_tc_on() disabled");
static_assert(router_bf16_tc_mode() == 0, "portable base must keep router_bf16_tc_mode() == 0");

[[nodiscard]] inline constexpr bool hc_tc_supported(int, int, int, bool, int, int, int, int, int) noexcept {
  return false;
}
[[nodiscard]] inline constexpr bool try_launch_router_bf16_tc(int, const GemvArgs&, int, cudaStream_t) noexcept {
  return false;
}
[[nodiscard]] inline constexpr bool try_launch_f16_or_q8_tc(int, const GemvArgs&, int, cudaStream_t) noexcept {
  return false;
}

inline void init_device() noexcept {}

inline void launch_hc_tc(
    const GemvArgs&, const uint8_t*, int64_t,
    const float*, float, int, float*, float*, int,
    const float*, int, float*, int, cudaStream_t,
    bool = false) noexcept {}

}  // namespace vx::kern::dense::hc_tc
