#pragma once
// Native CUDA XQ-KV v2 Kernels (Online Per-Head Mean-Centered + Orthonormal R_128 Spherical Lloyd-Max
// + Unbiased 1-Bit Rademacher QJL Residual Keys for head_dim == 128, bits in {2, 3, 4}).
//
// Wire-format bit-exact with `src/quant/xq/xq_kv.h` (Apache-2.0):
//   - Key  (`TQ{b}+QJL-Centered`): `32/48/64 B` packed spherical codes + `20 B` `qjl5[5]` = `52/68/84 B` per head
//   - Value (`V{b}-Centered`):     `32/48/64 B` packed spherical codes + `2 B` FP16 unit  = `34/50/66 B` per head
//   - Total K+V per 128-dim head:  `86 / 118 / 150 B` vs `512 B` FP16 (`-83.2% / -77.0% / -70.7%` KV VRAM!)
//   - Exact attention identities (frozen per-slot `mu_k` / `mu_v` computed from initial prompt prefill):
//       q . k_t       = (q . mu_k) + q_rot . (k_rot_c) + rn_c * (sq . qjl_sign)
//       sum_t p_t v_t = mu_v + R_128^T(sum_t p_t * v_rot_c_t)    [exact since sum_t p_t == 1]
//   - Zero-spill warp-register FWHT-128 (`H_4 x H_32`); compatible with sm_70 .. sm_121a.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <mma.h>
#endif

#include <cstdint>
#include <cstdlib>

#include "quant/xq/xq_kv.h"

namespace axd::kern::gpu {

// Byte counts per 128-dim head (matches `xq::kv::sphere_lloyd_bytes_128` exactly).
__host__ __device__ inline constexpr int xq_kv2_code_bytes_128(int bits) noexcept {
  return (bits == 2) ? 32 : ((bits == 3) ? 48 : ((bits == 4) ? 64 : 0));
}
__host__ __device__ inline constexpr int xq_kv2_k_bytes_per_head(int bits) noexcept {
  return xq_kv2_code_bytes_128(bits) + 20;  // + 5 * uint32_t (qjl5)
}
__host__ __device__ inline constexpr int xq_kv2_v_bytes_per_head(int bits) noexcept {
  return xq_kv2_code_bytes_128(bits) + 2;   // + 1 * uint16_t (FP16 unit)
}
__host__ __device__ inline constexpr double xq_kv2_avg_bytes_per_elem(int bits) noexcept {
  // Average over K and V (2 * 128 = 256 elements per KV head):
  return static_cast<double>(xq_kv2_k_bytes_per_head(bits) + xq_kv2_v_bytes_per_head(bits)) / 256.0;
}

// Warp-register 128-point orthonormal FWHT (32 lanes x 4 elems/lane: v[w] = element `w * 32 + lane`).
// Exact tensor factorization H_128 = H_4 x H_32 scaled by 1/sqrt(128).
__device__ __forceinline__ void xq_kv2_fwht128_warp(float v[4], int lane) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    float x = v[w];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, x, s);
      x = ((lane & s) == 0) ? (x + o) : (o - x);
    }
    v[w] = x;
  }
  // Stage 5 (stride 32): pairs (0,1) and (2,3)
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];
  // Stage 6 (stride 64): pairs (0,2) and (1,3)
  constexpr float kInv = xq::kInvSqrt128;
  v[0] = (a0 + a2) * kInv;
  v[1] = (a1 + a3) * kInv;
  v[2] = (a0 - a2) * kInv;
  v[3] = (a1 - a3) * kInv;
}

__device__ __forceinline__ void xq_kv2_rot128_fwd_warp(float v[4], int lane) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if ((xq::sign128_word(w) >> lane) & 1u) v[w] = -v[w];
  }
  xq_kv2_fwht128_warp(v, lane);
}

__device__ __forceinline__ void xq_kv2_rot128_inv_warp(float v[4], int lane) {
  xq_kv2_fwht128_warp(v, lane);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if ((xq::sign128_word(w) >> lane) & 1u) v[w] = -v[w];
  }
}

template <int BITS>
__device__ __forceinline__ uint8_t xq_kv2_nearest_centroid_shfl(float z, float c_lut) {
  int idx = 0;
  if constexpr (BITS == 2) {
    const float m12 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, 1) + __shfl_sync(0xFFFFFFFFu, c_lut, 2));
    idx = (z > m12) ? 2 : 0;
    const float m_leaf = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 1));
    if (z > m_leaf) idx += 1;
  } else if constexpr (BITS == 3) {
    const float m34 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, 3) + __shfl_sync(0xFFFFFFFFu, c_lut, 4));
    idx = (z > m34) ? 4 : 0;
    const float m2 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx + 1) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 2));
    if (z > m2) idx += 2;
    const float m1 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 1));
    if (z > m1) idx += 1;
  } else {
    const float m78 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, 7) + __shfl_sync(0xFFFFFFFFu, c_lut, 8));
    idx = (z > m78) ? 8 : 0;
    const float m4 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx + 3) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 4));
    if (z > m4) idx += 4;
    const float m2 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx + 1) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 2));
    if (z > m2) idx += 2;
    const float m1 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 1));
    if (z > m1) idx += 1;
  }
  return static_cast<uint8_t>(idx);
}

// Coalesced warp-wide load + shuffle unpack for 128-dim spherical codes (1 cacheline transaction per head!):
template <int BITS>
__device__ __forceinline__ void xq_kv2_load_unpack_4(const uint8_t* codes, int lane, uint8_t out4[4]) {
  if constexpr (BITS == 2) {
    const uint32_t b = static_cast<uint32_t>(__ldg(&codes[lane]));
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const uint32_t bw = __shfl_sync(0xFFFFFFFFu, b, idx >> 2);
      out4[w] = static_cast<uint8_t>((bw >> ((idx & 3) * 2)) & 3u);
    }
  } else if constexpr (BITS == 3) {
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(codes);
    const uint32_t w32 = (lane < 12) ? __ldg(&wptr[lane]) : 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int bit = (w * 32 + lane) * 3;
      const int wi = bit >> 5;
      const int sh = bit & 31;
      const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w32, wi);
      const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w32, (wi + 1 < 12) ? (wi + 1) : 0);
      const uint32_t raw = (sh <= 29) ? (v0 >> sh) : ((v0 >> sh) | (v1 << (32 - sh)));
      out4[w] = static_cast<uint8_t>(raw & 7u);
    }
  } else {
    const uint16_t* hptr = reinterpret_cast<const uint16_t*>(codes);
    const uint32_t h16 = static_cast<uint32_t>(__ldg(&hptr[lane]));
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const uint32_t hw = __shfl_sync(0xFFFFFFFFu, h16, idx >> 2);
      out4[w] = static_cast<uint8_t>((hw >> ((idx & 3) * 4)) & 15u);
    }
  }
}

// Computes frozen per-KV-head mean `mu_k` / `mu_v` `[n_head_kv, 128]` from an initial prompt prefill chunk (`M >= 4`).
// When `M < 4`, zeroes `mu_k` / `mu_v` so single-token cold starts never overfit the center to 1 token.
static __global__ void __launch_bounds__(128) k_xq_kv2_compute_head_means(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    int M, int n_head_kv,
    float* __restrict__ d_mu_k,
    float* __restrict__ d_mu_v) {
  const int hkv = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (hkv >= n_head_kv || d >= 128) return;
  const size_t out_off = static_cast<size_t>(hkv) * 128 + d;
  if (M < 4) {
    d_mu_k[out_off] = 0.0f;
    d_mu_v[out_off] = 0.0f;
    return;
  }
  double sk = 0.0, sv = 0.0;
  for (int m = 0; m < M; ++m) {
    const size_t off = (static_cast<size_t>(m) * n_head_kv + hkv) * 128 + d;
    sk += static_cast<double>(__half2float(d_k_f16_tmp[off]));
    sv += static_cast<double>(__half2float(d_v_f16_tmp[off]));
  }
  const double inv = 1.0 / static_cast<double>(M);
  d_mu_k[out_off] = static_cast<float>(sk * inv);
  d_mu_v[out_off] = static_cast<float>(sv * inv);
}

// Batched variant of `k_xq_kv2_compute_head_means` for `prefill_batch`:
// Initializes per-slot `mu_k` / `mu_v` ONLY for sequences with `sd.prefix_len == 0`, preserving
// already-frozen means on continuing chunked-prefill slots. Bit-identical to single-slot init.
static __global__ void __launch_bounds__(128) k_xq_kv2_compute_head_means_batch(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    const BatchSeqDesc* __restrict__ d_seqs,
    int n_seqs, int n_head_kv, int kv_slot_stride, bool use_paged,
    float* __restrict__ d_mu_k,
    float* __restrict__ d_mu_v) {
  const int hkv = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (hkv >= n_head_kv || s >= n_seqs || d >= 128) return;
  const BatchSeqDesc sd = d_seqs[s];
  if (sd.prefix_len != 0) return;
  const int sid = use_paged ? sd.kv_base : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  const size_t out_off = (static_cast<size_t>(sid) * n_head_kv + hkv) * 128 + d;
  if (sd.tok_count < 4) {
    d_mu_k[out_off] = 0.0f;
    d_mu_v[out_off] = 0.0f;
    return;
  }
  double sk = 0.0, sv = 0.0;
  for (int j = 0; j < sd.tok_count; ++j) {
    const size_t off = (static_cast<size_t>(sd.tok_offset + j) * n_head_kv + hkv) * 128 + d;
    sk += static_cast<double>(__half2float(d_k_f16_tmp[off]));
    sv += static_cast<double>(__half2float(d_v_f16_tmp[off]));
  }
  const double inv = 1.0 / static_cast<double>(sd.tok_count);
  d_mu_k[out_off] = static_cast<float>(sk * inv);
  d_mu_v[out_off] = static_cast<float>(sv * inv);
}

// Encodes FP16 KV tmp rows into bit-exact XQ-KV v2 cache (`k_codes`, `k_qjl5`, `v_codes`, `v_unit`).
// Layout per row (`slot`):
//   - `d_k_codes`: `[rows, n_head_kv, code_bytes]` uint8_t
//   - `d_k_qjl5`:  `[rows, n_head_kv, 5]`          uint32_t  (`qjl5[0..3]` signs, `qjl5[4] = f16(unit) | f16(rn_c)<<16`)
//   - `d_v_codes`: `[rows, n_head_kv, code_bytes]` uint8_t
//   - `d_v_unit`:  `[rows, n_head_kv]`             uint16_t  (`f16(unit)`)
// One warp (32 lanes) encodes one `(m, hkv)` head pair; 8 warps/CTA -> 1 KiB SMEM for exact byte packing.
template <int BITS>
static __global__ void __launch_bounds__(256) k_xq_kv2_quantize_write(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    const float* __restrict__ d_mu_k,   // [n_head_kv, 128] or nullptr
    const float* __restrict__ d_mu_v,   // [n_head_kv, 128] or nullptr
    int M, int n_head_kv,
    bool is_sliding, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    uint8_t* __restrict__ d_k_codes,
    uint32_t* __restrict__ d_k_qjl5,
    uint8_t* __restrict__ d_v_codes,
    uint16_t* __restrict__ d_v_unit,
    const BatchSeqDesc* __restrict__ seqs = nullptr,
    const int32_t* __restrict__ tok_seq_id = nullptr,
    int kv_slot_stride = 0,
    bool use_paged = false) {
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ uint8_t sm_q[8][128];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const int total_items = M * n_head_kv;

  auto pack_smem = [&](uint8_t* dst_codes) {
    __syncwarp();
    if constexpr (BITS == 2) {
      const int i = lane;
      dst_codes[i] = static_cast<uint8_t>((sm_q[warp][4 * i + 0] & 3u) |
                                          ((sm_q[warp][4 * i + 1] & 3u) << 2) |
                                          ((sm_q[warp][4 * i + 2] & 3u) << 4) |
                                          ((sm_q[warp][4 * i + 3] & 3u) << 6));
    } else if constexpr (BITS == 3) {
      if (lane < 16) {
        const int g = lane;
        uint32_t w24 = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) w24 |= (static_cast<uint32_t>(sm_q[warp][8 * g + j] & 7u) << (3 * j));
        dst_codes[3 * g + 0] = static_cast<uint8_t>(w24 & 0xFFu);
        dst_codes[3 * g + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
        dst_codes[3 * g + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
      }
    } else {
      // BITS == 4: 64 bytes -> 2 bytes per lane
      const int i0 = lane;
      const int i1 = lane + 32;
      dst_codes[i0] = static_cast<uint8_t>((sm_q[warp][2 * i0] & 0xFu) | ((sm_q[warp][2 * i0 + 1] & 0xFu) << 4));
      dst_codes[i1] = static_cast<uint8_t>((sm_q[warp][2 * i1] & 0xFu) | ((sm_q[warp][2 * i1 + 1] & 0xFu) << 4));
    }
    __syncwarp();
  };

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = positions[m];
    const int dst_slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_ring_cap) : pos);
    const size_t head_idx = static_cast<size_t>(dst_slot) * n_head_kv + hkv;

    const __half* kh_in = d_k_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
    const __half* vh_in = d_v_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
    const int mu_slot =
        (seqs != nullptr && tok_seq_id != nullptr)
            ? (use_paged ? seqs[tok_seq_id[m]].kv_base
                         : (kv_slot_stride > 0 ? (seqs[tok_seq_id[m]].kv_base / kv_slot_stride) : 0))
            : 0;
    const float* muk = d_mu_k ? (d_mu_k + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;
    const float* muv = d_mu_v ? (d_mu_v + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;

    uint8_t* kc_dst = d_k_codes + head_idx * kCodeB;
    uint32_t* kq_dst = d_k_qjl5 + head_idx * 5;
    uint8_t* vc_dst = d_v_codes + head_idx * kCodeB;
    uint16_t* vu_dst = d_v_unit + head_idx;

    // --- 1. Key: Mean-Centered + R_128 + Spherical Lloyd-Max + Unbiased 1-Bit Rademacher QJL ---
    float kr[4];
    float n2_k = 0.0f;
    bool ok_k = true;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float val = __half2float(kh_in[idx]) - (muk ? muk[idx] : 0.0f);
      if (!isfinite(val)) ok_k = false;
      kr[w] = val;
      n2_k += val * val;
    }
    ok_k = (__all_sync(0xFFFFFFFFu, ok_k) != 0);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) n2_k += __shfl_xor_sync(0xFFFFFFFFu, n2_k, s);
    const float k_unit_raw = sqrtf(n2_k) * xq::kInvSqrt128;
    const uint16_t h_kunit = (ok_k && isfinite(k_unit_raw) && k_unit_raw > 1e-12f) ? xq::f32_to_f16(k_unit_raw) : 0u;
    const float eff_kunit = xq::f16_to_f32(h_kunit);

    if (!ok_k || !(eff_kunit > 0.0f)) {
      if (lane < kCodeB) kc_dst[lane] = 0u;
      if constexpr (BITS == 3) {
        if (lane < 16) kc_dst[32 + lane] = 0u;
      } else if constexpr (BITS == 4) {
        kc_dst[32 + lane] = 0u;
      }
      if (lane < 5) kq_dst[lane] = 0u;
    } else {
      xq_kv2_rot128_fwd_warp(kr, lane);
      const float inv_ku = 1.0f / eff_kunit;
      float r[4];
      float r2 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint8_t qi = xq_kv2_nearest_centroid_shfl<BITS>(kr[w] * inv_ku, c_lut);
        sm_q[warp][w * 32 + lane] = qi;
        const float rv = kr[w] - __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(qi)) * eff_kunit;
        r[w] = rv;
        r2 += rv * rv;
      }
      pack_smem(kc_dst);
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, s);
#pragma unroll
      for (int w = 0; w < 4; ++w) r[w] *= xq::kv::qjl_rademacher(w * 32 + lane);
      xq_kv2_fwht128_warp(r, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, r[w] >= 0.0f);
        if (lane == 0) kq_dst[w] = mask;
      }
      if (lane == 0) {
        const float rn_c = xq::kv::kQjlConst128 * sqrtf(r2);
        const uint16_t h_rn = isfinite(rn_c) ? xq::f32_to_f16(rn_c) : 0u;
        kq_dst[4] = static_cast<uint32_t>(h_kunit) | (static_cast<uint32_t>(h_rn) << 16);
      }
    }

    // --- 2. Value: Mean-Centered + R_128 + Spherical Lloyd-Max ---
    float vr[4];
    float n2_v = 0.0f;
    bool ok_v = true;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float val = __half2float(vh_in[idx]) - (muv ? muv[idx] : 0.0f);
      if (!isfinite(val)) ok_v = false;
      vr[w] = val;
      n2_v += val * val;
    }
    ok_v = (__all_sync(0xFFFFFFFFu, ok_v) != 0);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) n2_v += __shfl_xor_sync(0xFFFFFFFFu, n2_v, s);
    const float v_unit_raw = sqrtf(n2_v) * xq::kInvSqrt128;
    const uint16_t h_vunit = (ok_v && isfinite(v_unit_raw) && v_unit_raw > 1e-12f) ? xq::f32_to_f16(v_unit_raw) : 0u;
    const float eff_vunit = xq::f16_to_f32(h_vunit);

    if (!ok_v || !(eff_vunit > 0.0f)) {
      if (lane < kCodeB) vc_dst[lane] = 0u;
      if constexpr (BITS == 3) {
        if (lane < 16) vc_dst[32 + lane] = 0u;
      } else if constexpr (BITS == 4) {
        vc_dst[32 + lane] = 0u;
      }
      if (lane == 0) *vu_dst = 0u;
    } else {
      xq_kv2_rot128_fwd_warp(vr, lane);
      const float inv_vu = 1.0f / eff_vunit;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        sm_q[warp][w * 32 + lane] = xq_kv2_nearest_centroid_shfl<BITS>(vr[w] * inv_vu, c_lut);
      }
      pack_smem(vc_dst);
      if (lane == 0) *vu_dst = h_vunit;
    }
  }
}

// Universal XQ-KV v2 FlashAttention (`head_dim == 128`, `BITS in {2, 3, 4}`):
// Supports single-seq decode/prefill/tree AND multi-seq batched/paged KV.
// Register-pinned `qr[4]`, `sq[4]`, `or_acc[4]` -> 0 inner-loop SMEM reads!
template <int BITS>
static __global__ void __launch_bounds__(256) k_flash_attention_xq_kv2(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,    // [n_head_kv, 128] or nullptr
    const float* __restrict__ mu_v,    // [n_head_kv, 128] or nullptr
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr,
    int kv_slot_stride = 0) {
  constexpr int kWarps = 8;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];
  __shared__ float s_qr[128];
  __shared__ float s_sq[128];
  __shared__ float s_qmu;

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  // 1-cycle warp-register centroid LUT (`SHFL.IDX`): O(1) for 2/3/4-bit, zero SMEM/local spills!
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;

  const int eff_pref = (seqs == nullptr && prefix_len_ptr != nullptr) ? prefix_len_ptr[0] : prefix_len;
  const BatchSeqDesc sd = seqs ? seqs[tok_seq_id[m]] : BatchSeqDesc{0, M, 0, eff_pref};
  const int m_local = m - sd.tok_offset;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
  const int mu_slot =
      (seqs != nullptr)
          ? ((block_table_stride > 0 && block_tables != nullptr)
                 ? sd.kv_base
                 : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0))
          : 0;
  const float* muk = mu_k ? (mu_k + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;
  const float* muv = mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;

  // Hoist q_mu = q . mu_k, q_rot = R_128(q), and sq = FWHT_128(q_rot * rademacher) to warp 0 ONCE per CTA!
  float qr[4];
  float sq[4];
  if (warp == 0) {
    float q_mu0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float qv = __ldg(&q_src[idx]);
      qr[w] = qv;
      if (muk) q_mu0 = __fmaf_rn(qv, __ldg(&muk[idx]), q_mu0);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
    if (lane == 0) s_qmu = q_mu0;
    xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      s_qr[w * 32 + lane] = qr[w];
      sq[w] = qr[w] * xq::kv::qjl_rademacher(w * 32 + lane);
    }
    xq_kv2_fwht128_warp(sq, lane);
#pragma unroll
    for (int w = 0; w < 4; ++w) s_sq[w * 32 + lane] = sq[w];
  }
  __syncthreads();
  const float q_mu = s_qmu;
  if (warp != 0) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qr[w] = s_qr[w * 32 + lane];
      sq[w] = s_sq[w * 32 + lane];
    }
  }

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float or_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto attend_slot = [&](int slot) {
    const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
    const uint8_t* kc = k_codes + h_off * kCodeB;
    const uint32_t* kq = k_qjl5 + h_off * 5;
    const uint8_t* vc = v_codes + h_off * kCodeB;
    const uint16_t vu_h = __ldg(&v_unit[h_off]);

    // Coalesced 20 B QJL header load (lanes 0..4) + 1-cycle warp broadcast
    const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
    const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));

    float dot_base = 0.0f;
    float dot_qjl = 0.0f;
    if (eff_ku > 0.0f || rn_c > 0.0f) {
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(kc, lane, kq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        dot_base = __fmaf_rn(qr[w], ck, dot_base);
        const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
        dot_qjl += ((bits_w >> lane) & 1u) ? sq[w] : -sq[w];
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        dot_base += __shfl_xor_sync(0xFFFFFFFFu, dot_base, s);
        dot_qjl += __shfl_xor_sync(0xFFFFFFFFu, dot_qjl, s);
      }
    }
    float dot = (q_mu + eff_ku * dot_base + rn_c * dot_qjl) * attn_scale;
    if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
    const float m_new = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(dot - m_new);
    l_sum = l_sum * alpha + beta;

    const float eff_vu = xq::f16_to_f32(vu_h);
    const float bv = beta * eff_vu;
    uint8_t vq4[4];
    xq_kv2_load_unpack_4<BITS>(vc, lane, vq4);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
      or_acc[w] = __fmaf_rn(bv, cv, or_acc[w] * alpha);
    }
    m_max = m_new;
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int vb_m = (vision_block_id != nullptr && tree_mask == nullptr && seqs == nullptr) ? vision_block_id[m] : -1;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    bool visible = false;
    if (tree_mask) {
      visible = (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos);
    } else if (vision_block_id != nullptr && seqs == nullptr) {
      const int vb_j = vision_block_id[j];
      visible = model::gemma4_flash_prefill_mask_allows(
          pos_j, pos_m, min_pos, pos_j + 1, vb_m, vb_j, is_sliding, sliding_window);
    } else {
      visible = (j <= m_local) && (pos_j >= min_pos);
    }
    if (visible) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (pos_j & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
#pragma unroll
  for (int w = 0; w < 4; ++w) s_out[warp][w * 32 + lane] = or_acc[w];
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) if (s_sum[wp] > 0.0f) g_max = fmaxf(g_max, s_max[wp]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) {
      w_scale[wp] = (s_sum[wp] > 0.0f) ? __expf(s_max[wp] - g_max) : 0.0f;
      g_sum += s_sum[wp] * w_scale[wp];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float val[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float acc = 0.0f;
#pragma unroll
      for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][w * 32 + lane], w_scale[wp], acc);
      val[w] = acc * inv_sum;
    }
    xq_kv2_rot128_inv_warp(val, lane);
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      dst[idx] = val[w] + ((g_sum > 0.0f && muv) ? __ldg(&muv[idx]) : 0.0f);
    }
  }
}

inline void launch_xq_kv2_quantize_write(
    cudaStream_t stream, int bits,
    const __half* d_k_f16_tmp, const __half* d_v_f16_tmp,
    const float* d_mu_k, const float* d_mu_v,
    int M, int n_head_kv, bool is_sliding, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    uint8_t* d_k_codes, uint32_t* d_k_qjl5,
    uint8_t* d_v_codes, uint16_t* d_v_unit,
    const BatchSeqDesc* d_seqs = nullptr,
    const int32_t* d_tok_seq_id = nullptr,
    int kv_slot_stride = 0,
    bool use_paged = false) {
  const int items = M * n_head_kv;
  if (items <= 0) return;
  const int grid = (items + 7) / 8 < 1024 ? ((items + 7) / 8) : 1024;
  if (bits == 2) {
    k_xq_kv2_quantize_write<2><<<grid, 256, 0, stream>>>(
        d_k_f16_tmp, d_v_f16_tmp, d_mu_k, d_mu_v, M, n_head_kv, is_sliding, kv_ring_cap,
        d_positions, d_kv_slots, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
        d_seqs, d_tok_seq_id, kv_slot_stride, use_paged);
  } else if (bits == 3) {
    k_xq_kv2_quantize_write<3><<<grid, 256, 0, stream>>>(
        d_k_f16_tmp, d_v_f16_tmp, d_mu_k, d_mu_v, M, n_head_kv, is_sliding, kv_ring_cap,
        d_positions, d_kv_slots, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
        d_seqs, d_tok_seq_id, kv_slot_stride, use_paged);
  } else {
    k_xq_kv2_quantize_write<4><<<grid, 256, 0, stream>>>(
        d_k_f16_tmp, d_v_f16_tmp, d_mu_k, d_mu_v, M, n_head_kv, is_sliding, kv_ring_cap,
        d_positions, d_kv_slots, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
        d_seqs, d_tok_seq_id, kv_slot_stride, use_paged);
  }
}

// Tensor-Core WMMA FlashPrefill for XQ-KV v2 (`head_dim == 128`, `BITS in {2, 3, 4}`, `sm_70..sm_120a`).
// Uses the exact symmetric-orthogonal QJL adjoint identity:
//   `sq^T s_k = (H D q_rot)^T s_k = q_rot^T (D (H s_k))`
// so each `BK=16` KV tile is decoded ONCE in rotated space into FP16 SMEM and shared across `BQ=64`
// query rows via `wmma::mma_sync(16x16x16)` (16x-64x less KV decode work vs per-query scalar attention!),
// while keeping `mu_k` / `mu_v` in full FP32 and aliasing `sm.q` for the inverse-rotation epilogue (`29.25 KiB` SMEM -> 2 CTAs/SM).
struct alignas(16) XqKv2WmmaSmem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 16;
  static constexpr int kPadD = 136;
  __half q[kBQ][kPadD];       // 17,408 B (`>= 4*8*128*4 = 16,384 B` reused in epilogue!)
  __half kv[kBK][kPadD];      //  4,352 B
  float scores[4][16][16];    //  4,096 B
  __half p[4][16][16];        //  2,048 B
  float q_mu[kBQ];            //    256 B
  float row_m[4][16];         //    256 B
  float row_l[4][16];         //    256 B
  float row_alpha[4][16];     //    256 B
  float mu_k[128];            //    512 B
  float mu_v[128];            //    512 B
};

template <int BITS>
static __global__ void __launch_bounds__(128, 2) k_flash_prefill_xq_kv2_wmma(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,    // [n_head_kv, 128] or nullptr
    const float* __restrict__ mu_v,    // [n_head_kv, 128] or nullptr
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ XqKv2WmmaSmem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * XqKv2WmmaSmem::kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;

  // Stage `mu_k` / `mu_v` for this KV head ONCE into SMEM
  sm.mu_k[tid] = mu_k ? __ldg(&mu_k[static_cast<size_t>(hkv) * 128 + tid]) : 0.0f;
  sm.mu_v[tid] = mu_v ? __ldg(&mu_v[static_cast<size_t>(hkv) * 128 + tid]) : 0.0f;
  __syncthreads();

  // Stage 64 `(query_token, gqa_head)` vectors: compute FP32 `q . mu_k` + `R_128(q)` -> FP16 `sm.q`
  for (int r = 0; r < 16; ++r) {
    const int rq = warp * 16 + r;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* q_src = q + (static_cast<size_t>(q_m) * n_head + q_h) * 128;
      float qr[4];
      float q_mu0 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float qv = __ldg(&q_src[idx]);
        qr[w] = qv;
        if (mu_k) q_mu0 = __fmaf_rn(qv, sm.mu_k[idx], q_mu0);
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
      if (lane == 0) sm.q_mu[rq] = q_mu0;
      xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        sm.q[rq][w * 32 + lane] = __float2half_rn(qr[w]);
      }
    } else {
      if (lane == 0) sm.q_mu[rq] = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) sm.q[rq][w * 32 + lane] = __float2half_rn(0.0f);
    }
  }
  if (lane < 16) {
    sm.row_m[warp][lane] = -1e30f;
    sm.row_l[warp][lane] = 0.0f;
    sm.row_alpha[warp][lane] = 1.0f;
  }
  __syncthreads();

  const int first_qm = base_flat_q / gqa;
  const int last_qm = min(total_q - 1, base_flat_q + XqKv2WmmaSmem::kBQ - 1) / gqa;
  const int cta_pos_min = prefix_len + first_qm;
  const int cta_pos_max = prefix_len + last_qm;
  const int cta_t_begin = is_sliding ? max(0, cta_pos_min - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, cta_pos_max + 1);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) wmma::fill_fragment(o_frag[c], 0.0f);

  for (int t0 = cta_t_begin; t0 < cta_t_end; t0 += XqKv2WmmaSmem::kBK) {
    __syncthreads();
    // Decode 16 Keys in rotated space using exact QJL adjoint `eff_ku * c_k + rn_c * D * H(s_k)`
    for (int k = warp; k < XqKv2WmmaSmem::kBK; k += 4) {
      const int t = t0 + k;
      bool valid_t = (t < cta_t_end);
      int slot = 0;
      if (valid_t) {
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          if (bid < 0) valid_t = false;
          else slot = (bid << 4) + (t & 15);
        } else {
          slot = is_sliding ? (t % kv_ring_cap) : t;
        }
      }
      if (!valid_t) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
      const uint32_t* kq = k_qjl5 + h_off * 5;
      const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
      const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
      const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
      const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
      if (!(eff_ku > 0.0f || rn_c > 0.0f)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
      float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (rn_c > 0.0f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          ks[w] = ((bits_w >> lane) & 1u) ? 1.0f : -1.0f;
        }
        xq_kv2_fwht128_warp(ks, lane);
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        const float qjl_val = (rn_c > 0.0f) ? (ks[w] * xq::kv::qjl_rademacher(idx)) : 0.0f;
        sm.kv[k][idx] = __float2half_rn(__fmaf_rn(eff_ku, ck, rn_c * qjl_val));
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
      wmma::load_matrix_sync(qa, &sm.q[warp * 16][c * 16], XqKv2WmmaSmem::kPadD);
      wmma::load_matrix_sync(kb, &sm.kv[0][c * 16], XqKv2WmmaSmem::kPadD);
      wmma::mma_sync(s_frag, qa, kb, s_frag);
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();

    bool need_row_rescale = false;
    if (lane < 16) {
      const int rq = warp * 16 + lane;
      const int flat_q = base_flat_q + rq;
      const bool valid_q = (flat_q < total_q);
      const int pos_q = valid_q ? (prefix_len + (flat_q / gqa)) : -1;
      const int min_p = is_sliding ? max(0, pos_q - sliding_window + 1) : 0;
      const float q_mu_r = sm.q_mu[rq];

      const float old_m = sm.row_m[warp][lane];
      const float old_l = sm.row_l[warp][lane];
      float new_m = old_m;
      float sc[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int t = t0 + k;
        if (valid_q && t < cta_t_end && t >= min_p && t <= pos_q) {
          float v = (sm.scores[warp][lane][k] + q_mu_r) * attn_scale;
          if (softcap > 0.0f) v = softcap * fast_tanhf(v / softcap);
          sc[k] = v;
          new_m = fmaxf(new_m, v);
        } else {
          sc[k] = -1e30f;
        }
      }

      float alpha = 1.0f;
      if (new_m > old_m) {
        if (old_l > 0.0f) {
          alpha = __expf(old_m - new_m);
          need_row_rescale = true;
        }
        sm.row_m[warp][lane] = new_m;
      }

      float p_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float pv = (sc[k] > -1e29f && new_m > -1e29f) ? __expf(sc[k] - new_m) : 0.0f;
        p_sum += pv;
        sm.p[warp][lane][k] = __float2half_rn(pv);
      }
      sm.row_l[warp][lane] = old_l * alpha + p_sum;
      sm.row_alpha[warp][lane] = alpha;
    }
    const bool any_rescale = (__ballot_sync(0xFFFFFFFFu, need_row_rescale) != 0u);
    __syncwarp();

    if (any_rescale) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
          const int r = idx >> 4;
          const int col = idx & 15;
          sm.scores[warp][r][col] *= sm.row_alpha[warp][r];
        }
        __syncwarp();
        wmma::load_matrix_sync(o_frag[c], &sm.scores[warp][0][0], 16, wmma::mem_row_major);
        __syncwarp();
      }
    }

    __syncthreads();
    // Decode 16 Values in rotated space (`eff_vu * c_v`) -> FP16 SMEM
    for (int k = warp; k < XqKv2WmmaSmem::kBK; k += 4) {
      const int t = t0 + k;
      bool valid_t = (t < cta_t_end);
      int slot = 0;
      if (valid_t) {
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          if (bid < 0) valid_t = false;
          else slot = (bid << 4) + (t & 15);
        } else {
          slot = is_sliding ? (t % kv_ring_cap) : t;
        }
      }
      if (!valid_t) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
      const float eff_vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
      if (!(eff_vu > 0.0f)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
        sm.kv[k][w * 32 + lane] = __float2half_rn(eff_vu * cv);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, &sm.p[warp][0][0], 16);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(vb, &sm.kv[0][c * 16], XqKv2WmmaSmem::kPadD);
      wmma::mma_sync(o_frag[c], pa, vb, o_frag[c]);
    }
  }

  // Epilogue: reuse `sm.q` (17,408 B >= 16,384 B) for 8 rows/warp at a time -> `R_128^T(o / l) + mu_v`
  __syncthreads();
  float (*sm_out8)[8][128] = reinterpret_cast<float (*)[8][128]>(sm.q);
  for (int half = 0; half < 2; ++half) {
    const int r_base = half * 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < 128; idx += 32) {
        const int r_sub = idx >> 4;
        const int col = idx & 15;
        sm_out8[warp][r_sub][c * 16 + col] = sm.scores[warp][r_base + r_sub][col];
      }
      __syncwarp();
    }
    for (int r_sub = 0; r_sub < 8; ++r_sub) {
      const int r = r_base + r_sub;
      const int rq = warp * 16 + r;
      const int flat_q = base_flat_q + rq;
      if (flat_q < total_q) {
        const float l_val = sm.row_l[warp][r];
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float val[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) val[w] = sm_out8[warp][r_sub][w * 32 + lane] * inv_l;
        xq_kv2_rot128_inv_warp(val, lane);
        const int q_m = flat_q / gqa;
        const int q_h = hkv * gqa + (flat_q - q_m * gqa);
        float* dst = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * 128;
        const bool has_muv = (l_val > 0.0f && mu_v != nullptr);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int idx = w * 32 + lane;
          dst[idx] = val[w] + (has_muv ? sm.mu_v[idx] : 0.0f);
        }
      }
    }
  }
#else
  (void)q; (void)k_codes; (void)k_qjl5; (void)v_codes; (void)v_unit;
  (void)mu_k; (void)mu_v; (void)M; (void)prefix_len; (void)n_head; (void)n_head_kv;
  (void)attn_scale; (void)softcap; (void)is_sliding; (void)sliding_window;
  (void)kv_ring_cap; (void)attn_out; (void)block_table;
#endif
}

inline bool xq_kv2_wmma_supported(int bits) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static int8_t wmma_cap_per_dev[64] = {};
  if (dev < 64 && wmma_cap_per_dev[dev] != 0) return wmma_cap_per_dev[dev] > 0;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  bool ok = (maj * 10 + minr) >= 70;
  if (ok) {
    cudaFuncAttributes fa{};
    const cudaError_t err =
        (bits == 2) ? cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_wmma<2>)
        : (bits == 3) ? cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_wmma<3>)
                      : cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_wmma<4>);
    ok = (err == cudaSuccess) && (fa.binaryVersion >= 70) &&
         (fa.ptxVersion == 0 || fa.ptxVersion >= 70);
  }
  if (dev < 64) wmma_cap_per_dev[dev] = ok ? 1 : -1;
  return ok;
}

inline void launch_flash_attention_xq_kv2(
    cudaStream_t stream, int bits,
    const float* d_q,
    const uint8_t* d_k_codes, const uint32_t* d_k_qjl5,
    const uint8_t* d_v_codes, const uint16_t* d_v_unit,
    const float* d_mu_k, const float* d_mu_v,
    const BatchSeqDesc* d_seqs, const int32_t* d_tok_seq_id,
    int M, int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask, float* d_attn_out,
    const int32_t* d_block_tables = nullptr, int block_table_stride = 0,
    const int32_t* d_prefix_len_ptr = nullptr,
    const int32_t* d_vision_block_id = nullptr,
    int kv_slot_stride = 0,
    bool force_scalar = false) {
  if (M <= 0 || n_head <= 0) return;
  static const bool disable_wmma_env = []() {
    const char* s = std::getenv("VX_XQ_KV2_SCALAR_PREFILL");
    return (s != nullptr && s[0] == '1');
  }();
  const bool wmma_prefill_ok =
      (!force_scalar) && (!disable_wmma_env) &&
      (d_seqs == nullptr) && (d_tree_mask == nullptr) && (d_kv_slots == nullptr) &&
      (d_prefix_len_ptr == nullptr) && (d_vision_block_id == nullptr) &&
      (M >= 16) && (n_head_kv > 0) && ((n_head % n_head_kv) == 0) &&
      xq_kv2_wmma_supported(bits);
  if (wmma_prefill_ok) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 wgrid(static_cast<unsigned>(n_head_kv),
                     static_cast<unsigned>((total_q + XqKv2WmmaSmem::kBQ - 1) / XqKv2WmmaSmem::kBQ));
    const int32_t* bt_single = (block_table_stride > 0) ? d_block_tables : nullptr;
    if (bits == 2) {
      k_flash_prefill_xq_kv2_wmma<2><<<wgrid, 128, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
          is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
    } else if (bits == 3) {
      k_flash_prefill_xq_kv2_wmma<3><<<wgrid, 128, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
          is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
    } else {
      k_flash_prefill_xq_kv2_wmma<4><<<wgrid, 128, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
          is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
    }
    return;
  }
  const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (bits == 2) {
    k_flash_attention_xq_kv2<2><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id, kv_slot_stride);
  } else if (bits == 3) {
    k_flash_attention_xq_kv2<3><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id, kv_slot_stride);
  } else {
    k_flash_attention_xq_kv2<4><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id, kv_slot_stride);
  }
}

}  // namespace axd::kern::gpu
