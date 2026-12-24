#pragma once
// src/arch/turing/turingq_imma4_sm75.cuh
// TuringQ (TQ4) — Dedicated NVIDIA Turing (sm_75) Bit-Sliced W4 x A8 & Hadamard W4A4 Engine
// powered by Turing's 522-TOPS INT4 Tensor Core (mma.sync.aligned.m8n8k32.row.col.s32.{s4,u4}.{s4,u4}.s32).
//
// Why TuringQ (TQ4) is unique to Turing (sm_75, Quadro RTX 8000 / Titan RTX / RTX 2080 Ti / T4):
//   - Turing provides 4x FP16 Tensor Core throughput for INT4 (522 TOPS on Quadro RTX 8000 vs 130 TFLOPS FP16)
//     and 2x FP16 throughput for INT8 (261 TOPS), paired with 64 KiB SMEM/SM and hardware ldmatrix.m8n8.x4.
//   - Standard W4A8/W4A16 kernels unpack 4-bit weights into INT8 or FP16 registers/SMEM, burning ALU/SMEM
//     and capping peak compute at 130–261 TFLOPS/TOPS.
//   - TuringQ eliminates weight unpacking AND weight SMEM completely:
//       1. Tq4Block16x128 (4.125 bpw): 16 rows x 128 cols FWHT-128 rotated symmetric s4 in [-7, +7],
//          pre-swizzled into exact IMMA.8832 warp-fragment order `uint4 w_frag[2][32]` (1024 B) +
//          `__half scales[16]` (32 B) = 1056 B/block (16B aligned). Every warp loads its entire
//          16x64 s4 weight tile in ONE coalesced 512-byte __ldg transaction directly into registers
//          (0 B weight SMEM, 0 nibble unpacking, 0 warp shuffles!).
//       2. Bit-Exact Bit-Sliced W4 x A8 (default, 100% mathematically lossless vs W4 x A8):
//          FWHT-128 rotated int8 activation `a in [-127, 127]` is split ONCE in the activation quantizer into:
//            a_hi = a >> 4  (s4 in [-8, +7])
//            a_lo = a & 0xF (u4 in [ 0, 15])
//          so `16 * a_hi + a_lo == a` holds bit-exactly for EVERY int8 value!
//          Inner loop issues:
//            d_hi = mma_m16n8k64_s32_s4(W_s4, B_hi_s4)
//            d_lo = mma_m16n8k64_s32_s4_u4(W_s4, B_lo_u4)
//            d    = (d_hi << 4) + d_lo  (exact int32 dot product, zero zero-point/xsum term!)
//       3. Optional Ultra-Fast Hadamard W4A4 Prefill (VX_TURINGQ_W4A4=1):
//          Quantizes FWHT-128 rotated activations directly to symmetric s4 in [-7, +7] and issues a SINGLE
//          mma_m16n8k64_s32_s4(W_s4, B_s4) per 16x8x64 tile (4x FP16 TOPS, 16.5 KiB SMEM -> 3 CTAs/SM!).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "gpu/arch_policy.cuh"
#include "quant/fitq.h"

namespace vx::arch::turingq {

// =================================================================================================
// 1. TQ4 Weight Block Format (16 output rows x 128 input cols, 4.125 bpw, pre-swizzled for IMMA.8832)
// =================================================================================================
struct alignas(16) Tq4Block16x128 {
  // w_frag[k64][lane] holds {a0, a1, a2, a3} for mma_m16n8k64_s32_s4* directly:
  //   g = lane >> 2 (0..7), t = lane & 3 (0..3)
  //   a0 = row g,     k = k64*64 + t*8 .. +7  (8 signed s4 nibbles, little-endian)
  //   a1 = row g + 8, k = k64*64 + t*8 .. +7
  //   a2 = row g,     k = k64*64 + 32 + t*8 .. +7
  //   a3 = row g + 8, k = k64*64 + 32 + t*8 .. +7
  uint4 w_frag[2][32];  // 1,024 B
  __half scales[16];    //    32 B
};
static_assert(sizeof(Tq4Block16x128) == 1056, "Tq4Block16x128 must be 1056 B (4.125 bpw)");
static_assert(alignof(Tq4Block16x128) == 16, "Tq4Block16x128 must be 16B aligned");

// Bit-sliced activation block (128 elements = 1 FWHT-128 block):
//   - W4A8 mode (default): hi[0..15] = s4 (a >> 4), lo[0..15] = u4 (a & 0xF), scale = amax / 127.0f
//   - W4A4 mode:           hi[0..15] = s4 in [-7, 7], lo unused,             scale = amax / 7.0f
struct alignas(16) Tq4Act128BS {
  uint4 hi[4];    // 64 B: 128 x s4 nibbles (4 x 16B for coalesced ldmatrix.m8n8.x4)
  uint4 lo[4];    // 64 B: 128 x u4 nibbles (4 x 16B for coalesced ldmatrix.m8n8.x4)
  float scale;    //  4 B
  uint32_t pad[3];
};
static_assert(sizeof(Tq4Act128BS) == 144, "Tq4Act128BS must be 144 B");

inline bool turingq_w4a4_env() {
  static const bool on = [] {
    const char* s = std::getenv("VX_TURINGQ_W4A4");
    return (s && *s && std::atoi(s) != 0);
  }();
  return on;
}

inline size_t tq4_num_blocks(int M, int K) {
  return static_cast<size_t>((M + 15) / 16) * static_cast<size_t>(K / 128);
}

inline size_t tq4_weight_bytes(int M, int K) {
  return tq4_num_blocks(M, K) * sizeof(Tq4Block16x128);
}

// =================================================================================================
// 2. Host Reference FWHT-128 + Pre-Swizzled TQ4 Weight Packer (FP32 -> Tq4Block16x128)
// =================================================================================================
inline void fwht128_sign_host(float (&v)[128]) {
  for (int lane = 0; lane < 32; ++lane) {
    const uint32_t sm = (vx::quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
    if (sm & 1u) v[lane * 4 + 0] = -v[lane * 4 + 0];
    if (sm & 2u) v[lane * 4 + 1] = -v[lane * 4 + 1];
    if (sm & 4u) v[lane * 4 + 2] = -v[lane * 4 + 2];
    if (sm & 8u) v[lane * 4 + 3] = -v[lane * 4 + 3];
  }
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) v[i] *= vx::quant::fitq::kInvSqrt128;
}

inline uint32_t pack_s4x8_host(const int8_t* q8) {
  uint32_t u = 0u;
  for (int i = 0; i < 8; ++i) {
    u |= (static_cast<uint32_t>(q8[i]) & 0xFu) << (i * 4);
  }
  return u;
}

// Packs row-major FP32 weights W[M, K] (K % 128 == 0) into pre-swizzled TQ4 blocks [M_blk16][K/128].
// When `apply_fwht == true` (default), applies FWHT-128 randomized Hadamard rotation per 128-col block
// (matching activation quantizer's orthogonal rotation so dot products are preserved identically).
inline void pack_turingq_tq4_weights(
    const float* w_f32, int M, int K, Tq4Block16x128* dst, bool apply_fwht = true) {
  const int n_m16 = (M + 15) / 16;
  const int nb128 = K / 128;
  for (int m16 = 0; m16 < n_m16; ++m16) {
    for (int b = 0; b < nb128; ++b) {
      Tq4Block16x128& blk = dst[static_cast<size_t>(m16) * nb128 + b];
      std::memset(&blk, 0, sizeof(blk));
      int8_t q[16][128];
      std::memset(q, 0, sizeof(q));
      for (int r = 0; r < 16; ++r) {
        const int gr = m16 * 16 + r;
        if (gr >= M) {
          blk.scales[r] = __float2half_rn(0.0f);
          continue;
        }
        float tmp[128];
        std::memcpy(tmp, w_f32 + static_cast<size_t>(gr) * K + static_cast<size_t>(b) * 128, 128 * sizeof(float));
        if (apply_fwht) fwht128_sign_host(tmp);
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(tmp[i]));
        const float sc = (amax > 0.0f && std::isfinite(amax)) ? (amax / 7.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        blk.scales[r] = __float2half_rn(sc);
        for (int i = 0; i < 128; ++i) {
          const int qi = static_cast<int>(std::lrintf(tmp[i] * inv));
          q[r][i] = static_cast<int8_t>(std::max(-7, std::min(7, qi)));
        }
      }
      for (int k64 = 0; k64 < 2; ++k64) {
        const int k_base = k64 * 64;
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2;
          const int t = lane & 3;
          uint4 wf;
          wf.x = pack_s4x8_host(&q[g][k_base + t * 8]);
          wf.y = pack_s4x8_host(&q[g + 8][k_base + t * 8]);
          wf.z = pack_s4x8_host(&q[g][k_base + 32 + t * 8]);
          wf.w = pack_s4x8_host(&q[g + 8][k_base + 32 + t * 8]);
          blk.w_frag[k64][lane] = wf;
        }
      }
    }
  }
}

// Pack pre-quantized int8_t s4 codes q_s4[M, K] (each entry in [-8, +7]) + FP32 scales[M, K/128]
// directly into Tq4Block16x128 (used for exact integer parity checks and offline converters).
inline void pack_turingq_tq4_from_s4(
    const int8_t* q_s4, const float* scales, int M, int K, Tq4Block16x128* dst) {
  const int n_m16 = (M + 15) / 16;
  const int nb128 = K / 128;
  for (int m16 = 0; m16 < n_m16; ++m16) {
    for (int b = 0; b < nb128; ++b) {
      Tq4Block16x128& blk = dst[static_cast<size_t>(m16) * nb128 + b];
      std::memset(&blk, 0, sizeof(blk));
      int8_t q[16][128];
      std::memset(q, 0, sizeof(q));
      for (int r = 0; r < 16; ++r) {
        const int gr = m16 * 16 + r;
        if (gr >= M) {
          blk.scales[r] = __float2half_rn(0.0f);
          continue;
        }
        blk.scales[r] = __float2half_rn(scales[static_cast<size_t>(gr) * nb128 + b]);
        std::memcpy(q[r], q_s4 + static_cast<size_t>(gr) * K + static_cast<size_t>(b) * 128, 128);
      }
      for (int k64 = 0; k64 < 2; ++k64) {
        const int k_base = k64 * 64;
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2;
          const int t = lane & 3;
          uint4 wf;
          wf.x = pack_s4x8_host(&q[g][k_base + t * 8]);
          wf.y = pack_s4x8_host(&q[g + 8][k_base + t * 8]);
          wf.z = pack_s4x8_host(&q[g][k_base + 32 + t * 8]);
          wf.w = pack_s4x8_host(&q[g + 8][k_base + 32 + t * 8]);
          blk.w_frag[k64][lane] = wf;
        }
      }
    }
  }
}

// =================================================================================================
// 3. Device FWHT-128 + Bit-Sliced Activation Quantizer (FP32 -> Tq4Act128BS)
// =================================================================================================
__device__ __forceinline__ void tq4_fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const int sw_idx = lane >> 3;
  const uint32_t sw = (sw_idx == 0) ? vx::quant::fitq::sign128_word(0)
                    : (sw_idx == 1) ? vx::quant::fitq::sign128_word(1)
                    : (sw_idx == 2) ? vx::quant::fitq::sign128_word(2)
                                    : vx::quant::fitq::sign128_word(3);
  const uint32_t sm = (sw >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= vx::quant::fitq::kInvSqrt128;
  v1 *= vx::quant::fitq::kInvSqrt128;
  v2 *= vx::quant::fitq::kInvSqrt128;
  v3 *= vx::quant::fitq::kInvSqrt128;
}

// Quantizes X[N, K] (FP32) into Tq4Act128BS[N, K/128].
//   - W4A4=false (default): exact 8-bit symmetric quant -> bit-sliced s4 (a>>4) + u4 (a&0xF) (100% lossless W4A8!)
//   - W4A4=true:            4-bit symmetric quant in [-7, +7] packed into hi[] (4x FP16 TOPS!)
template <bool W4A4 = false, bool APPLY_FWHT = true>
__global__ void __launch_bounds__(256, 4) k_turingq_quant_act_bs_sm75(
    const float* __restrict__ x, int64_t ldx, int N, int K, Tq4Act128BS* __restrict__ dst) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int64_t total_b = static_cast<int64_t>(N) * nb128;
  const int64_t stride_b = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp; bi < total_b; bi += stride_b) {
    const int tok = static_cast<int>(bi / nb128);
    const int b = static_cast<int>(bi - static_cast<int64_t>(tok) * nb128);
    const float4 fv = __ldg(reinterpret_cast<const float4*>(x + static_cast<int64_t>(tok) * ldx + b * 128) + lane);
    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
    if constexpr (APPLY_FWHT) {
      tq4_fwht128_sign_reg(v0, v1, v2, v3, lane);
    }

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));

    const bool nz = (mx > 0.0f) && isfinite(mx);
    constexpr float kQMax = W4A4 ? 7.0f : 127.0f;
    const float sc = nz ? (mx * (1.0f / kQMax)) : 0.0f;
    const float inv = nz ? (kQMax / mx) : 0.0f;

    const int qmax_i = W4A4 ? 7 : 127;
    const int q0 = max(-qmax_i, min(qmax_i, __float2int_rn(v0 * inv)));
    const int q1 = max(-qmax_i, min(qmax_i, __float2int_rn(v1 * inv)));
    const int q2 = max(-qmax_i, min(qmax_i, __float2int_rn(v2 * inv)));
    const int q3 = max(-qmax_i, min(qmax_i, __float2int_rn(v3 * inv)));

    // Pack 4 nibbles from even lane + 4 nibbles from odd lane -> 1 uint32_t (8 nibbles) per lane pair!
    uint32_t hi4, lo4 = 0u;
    if constexpr (W4A4) {
      hi4 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q2) & 0xFu) << 8) | ((static_cast<uint32_t>(q3) & 0xFu) << 12);
    } else {
      hi4 = (static_cast<uint32_t>(q0 >> 4) & 0xFu) | ((static_cast<uint32_t>(q1 >> 4) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q2 >> 4) & 0xFu) << 8) | ((static_cast<uint32_t>(q3 >> 4) & 0xFu) << 12);
      lo4 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q2) & 0xFu) << 8) | ((static_cast<uint32_t>(q3) & 0xFu) << 12);
    }
    const uint32_t hi4_odd = __shfl_down_sync(0xFFFFFFFFu, hi4, 1);
    const uint32_t lo4_odd = W4A4 ? 0u : __shfl_down_sync(0xFFFFFFFFu, lo4, 1);

    Tq4Act128BS* out = dst + bi;
    if ((lane & 1) == 0) {
      reinterpret_cast<uint32_t*>(out->hi)[lane >> 1] = hi4 | (hi4_odd << 16);
      if constexpr (!W4A4) {
        reinterpret_cast<uint32_t*>(out->lo)[lane >> 1] = lo4 | (lo4_odd << 16);
      }
    }
    if (lane == 0) out->scale = sc;
  }
}

// =================================================================================================
// 4. TuringQ (TQ4) IMMA.8832 GEMM Kernel (Zero Weight SMEM, <= 16.5 KiB CTA SMEM -> 3 CTAs/SM!)
//    - 256 threads (8 warps): M_TILE = 128 (16 rows/warp), N_TILE = 64 (8 N-tiles), K_STEP = 128.
//    - Weights: 0 B SMEM! Loaded directly from Tq4Block16x128::w_frag[k64][lane] via 1 coalesced __ldg(uint4).
//    - Activations: 4 KiB b_hi (+ 4 KiB b_lo for bit-sliced W4A8) in XOR-swizzled SMEM, loaded via
//      hardware ldmatrix.m8n8.x4 (0 bank conflicts).
//    - Compiles cleanly on sm_75 (4x IMMA.8832) AND sm_80+ (native m16n8k64.s4) with STACK:0 LOCAL:0!
// =================================================================================================
template <bool W4A4 = false>
__global__ void __launch_bounds__(256, 2) k_turingq_tq4_imma4_sm75(
    const Tq4Block16x128* __restrict__ w_blk,
    const Tq4Act128BS* __restrict__ x_act,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union Smem {
    struct {
      uint4 b_hi[64][4];   // 4,096 B (XOR-swizzled: c ^ ((r >> 1) & 3))
      uint4 b_lo[64][4];   // 4,096 B (unused when W4A4=true)
      float b_sc[64];      //   256 B
    } st;                  // 8,448 B
    float epi[32][132];    // 16,896 B (2 passes x 32 toks x 128 rows, +4 pad -> 0 bank conflicts)
  };
  __shared__ __align__(16) Smem sm;

  const int m_tile = static_cast<int>(blockIdx.x) * 128;
  const int n_tile = static_cast<int>(blockIdx.y) * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb128 = K >> 7;
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp = tid >> 5;                      // 0..7
  const int lane = tid & 31;                      // 0..31
  const int g_id = lane >> 2;                     // 0..7
  const int t_id = lane & 3;                      // 0..3

  const int m16 = (m_tile >> 4) + warp;
  const bool warp_valid = (m16 * 16 < M);

  // Activation SMEM staging indices (64 toks x 4 uint4 = 256 uint4 -> 1 uint4/thread!)
  const int xr_st = tid >> 2;  // 0..63
  const int xc_st = tid & 3;   // 0..3
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const int x_tok = n_tile + xr_st;
  const bool x_valid = (xr_st < ntok);

  // ldmatrix.m8n8.x4 indices on B (loads 2 N-tiles = 16 toks x 32 B = 64 s4 nibbles per token)
  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;
  const int np_lim = (ntok + 15) >> 4;

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  for (int b = 0; b < nb128; ++b) {
    // 1. Stage 128-col activation block into XOR-swizzled SMEM (1 coalesced 16B load/thread)
    if (x_valid) {
      const Tq4Act128BS* ax = x_act + static_cast<int64_t>(x_tok) * nb128 + b;
      sm.st.b_hi[xr_st][xc_swiz] = __ldg(ax->hi + xc_st);
      if constexpr (!W4A4) {
        sm.st.b_lo[xr_st][xc_swiz] = __ldg(ax->lo + xc_st);
      }
      if (xc_st == 0) sm.st.b_sc[xr_st] = __ldg(&ax->scale);
    } else {
      sm.st.b_hi[xr_st][xc_swiz] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!W4A4) {
        sm.st.b_lo[xr_st][xc_swiz] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (xc_st == 0) sm.st.b_sc[xr_st] = 0.0f;
    }
    __syncthreads();

    if (warp_valid) {
      const Tq4Block16x128* blk = w_blk + static_cast<size_t>(m16) * nb128 + b;
      // Direct coalesced 128-bit weight fragment loads (0 B weight SMEM, 0 unpacking!)
      const uint4 wf0 = __ldg(&blk->w_frag[0][lane]);
      const uint4 wf1 = __ldg(&blk->w_frag[1][lane]);
      const float sc_lo = __half2float(__ldg(&blk->scales[g_id]));
      const float sc_hi = __half2float(__ldg(&blk->scales[g_id + 8]));

      // Loop np (pair of N-tiles = 16 tokens) outside k64 so integer accumulators occupy only
      // 8-16 regs total (STACK:0 LOCAL:0) with zero extra weight/SMEM traffic.
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        if (np < np_lim) {
          const int tok_r = np * 16 + b_tok_off;
          const int nt0 = np * 2;
          const int nt1 = nt0 + 1;

          int32_t dhi0_0 = 0, dhi0_1 = 0, dhi0_2 = 0, dhi0_3 = 0;
          int32_t dhi1_0 = 0, dhi1_1 = 0, dhi1_2 = 0, dhi1_3 = 0;
          int32_t dlo0_0 = 0, dlo0_1 = 0, dlo0_2 = 0, dlo0_3 = 0;
          int32_t dlo1_0 = 0, dlo1_1 = 0, dlo1_2 = 0, dlo1_3 = 0;

#pragma unroll
          for (int k64 = 0; k64 < 2; ++k64) {
            const uint4 wf = (k64 == 0) ? wf0 : wf1;
            const int bc = k64 * 2 + b_c_half;
            const int c_sw = bc ^ ((tok_r >> 1) & 3);

            uint32_t bh[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bh, &sm.st.b_hi[tok_r][c_sw]);
            vx::gpu::mma_m16n8k64_s32_s4(dhi0_0, dhi0_1, dhi0_2, dhi0_3,
                                         wf.x, wf.y, wf.z, wf.w, bh[0], bh[1]);
            vx::gpu::mma_m16n8k64_s32_s4(dhi1_0, dhi1_1, dhi1_2, dhi1_3,
                                         wf.x, wf.y, wf.z, wf.w, bh[2], bh[3]);

            if constexpr (!W4A4) {
              uint32_t bl[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(bl, &sm.st.b_lo[tok_r][c_sw]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(dlo0_0, dlo0_1, dlo0_2, dlo0_3,
                                              wf.x, wf.y, wf.z, wf.w, bl[0], bl[1]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(dlo1_0, dlo1_1, dlo1_2, dlo1_3,
                                              wf.x, wf.y, wf.z, wf.w, bl[2], bl[3]);
            }
          }

          const int c0_0 = nt0 * 8 + 2 * t_id;
          const float2 as0 = *reinterpret_cast<const float2*>(&sm.st.b_sc[c0_0]);
          const int32_t u0_0 = W4A4 ? dhi0_0 : ((dhi0_0 << 4) + dlo0_0);
          const int32_t u0_1 = W4A4 ? dhi0_1 : ((dhi0_1 << 4) + dlo0_1);
          const int32_t u0_2 = W4A4 ? dhi0_2 : ((dhi0_2 << 4) + dlo0_2);
          const int32_t u0_3 = W4A4 ? dhi0_3 : ((dhi0_3 << 4) + dlo0_3);
          acc[nt0][0] = __fmaf_rn(static_cast<float>(u0_0), sc_lo * as0.x, acc[nt0][0]);
          acc[nt0][1] = __fmaf_rn(static_cast<float>(u0_1), sc_lo * as0.y, acc[nt0][1]);
          acc[nt0][2] = __fmaf_rn(static_cast<float>(u0_2), sc_hi * as0.x, acc[nt0][2]);
          acc[nt0][3] = __fmaf_rn(static_cast<float>(u0_3), sc_hi * as0.y, acc[nt0][3]);

          const int c0_1 = nt1 * 8 + 2 * t_id;
          const float2 as1 = *reinterpret_cast<const float2*>(&sm.st.b_sc[c0_1]);
          const int32_t u1_0 = W4A4 ? dhi1_0 : ((dhi1_0 << 4) + dlo1_0);
          const int32_t u1_1 = W4A4 ? dhi1_1 : ((dhi1_1 << 4) + dlo1_1);
          const int32_t u1_2 = W4A4 ? dhi1_2 : ((dhi1_2 << 4) + dlo1_2);
          const int32_t u1_3 = W4A4 ? dhi1_3 : ((dhi1_3 << 4) + dlo1_3);
          acc[nt1][0] = __fmaf_rn(static_cast<float>(u1_0), sc_lo * as1.x, acc[nt1][0]);
          acc[nt1][1] = __fmaf_rn(static_cast<float>(u1_1), sc_lo * as1.y, acc[nt1][1]);
          acc[nt1][2] = __fmaf_rn(static_cast<float>(u1_2), sc_hi * as1.x, acc[nt1][2]);
          acc[nt1][3] = __fmaf_rn(static_cast<float>(u1_3), sc_hi * as1.y, acc[nt1][3]);
        }
      }
    }
    __syncthreads();
  }

  // Coalesced float4 SMEM epilogue: 2 passes x 32 tokens x 128 rows
  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;
  const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 < ntok) {
      const int nt_p = min(32, ntok - tok_p0);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int idx = pass * 4 + nt;
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi[c0][r_lo_loc] = acc[idx][0];
        sm.epi[c0 + 1][r_lo_loc] = acc[idx][1];
        sm.epi[c0][r_hi_loc] = acc[idx][2];
        sm.epi[c0 + 1][r_hi_loc] = acc[idx][3];
      }
      __syncthreads();

      for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
        float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
        if (full_m) {
          reinterpret_cast<float4*>(y_row)[lane] = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
        } else {
          const float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
          const int r0 = lane * 4;
          if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
          if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
          if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
          if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
        }
      }
      if (pass == 0 && 32 < ntok) __syncthreads();
    }
  }
#else
  (void)w_blk; (void)x_act; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// Convenience launcher: quantizes FP32 x[N, K] into scratch x_act[N * (K/128)] and computes Y[N, M] = X * W^T.
inline void launch_turingq_tq4_gemm(
    const Tq4Block16x128* w_blk, const float* x_f32, int64_t ldx,
    Tq4Act128BS* x_act_scratch, int M, int N, int K,
    float* y, int64_t ldy, cudaStream_t s,
    bool force_w4a4 = false, bool apply_fwht = true) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
  const bool w4a4 = force_w4a4 || turingq_w4a4_env();
  const int64_t total_b = static_cast<int64_t>(N) * (K >> 7);
  const unsigned q_grid = static_cast<unsigned>(std::min<int64_t>((total_b + 7) / 8, 65535));
  const dim3 g_gemm(static_cast<unsigned>((M + 127) / 128), static_cast<unsigned>((N + 63) / 64));
  if (w4a4) {
    if (apply_fwht) {
      k_turingq_quant_act_bs_sm75<true, true><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
    } else {
      k_turingq_quant_act_bs_sm75<true, false><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
    }
    k_turingq_tq4_imma4_sm75<true><<<g_gemm, 256, 0, s>>>(w_blk, x_act_scratch, M, N, K, y, ldy);
  } else {
    if (apply_fwht) {
      k_turingq_quant_act_bs_sm75<false, true><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
    } else {
      k_turingq_quant_act_bs_sm75<false, false><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
    }
    k_turingq_tq4_imma4_sm75<false><<<g_gemm, 256, 0, s>>>(w_blk, x_act_scratch, M, N, K, y, ldy);
  }
}

}  // namespace vx::arch::turingq
