// SPDX-License-Identifier: MIT
// Hy4.1-flash (`hy_v4_flash`) Multi-GPU TP+EP + 2-Tier GpuExpertPool Engine Orchestrator.
// Compiled as host C++ (no <<< >>> launches; calls vx::hy4::kern::* & Hy4DflyDrafter).
#include "hy4/hy4_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <numeric>
#include <thread>
#include <vector>

#include "core/ggml_types.h"
#include "hy4/hy4_kernels.cuh"
#include "quant/dequant.h"
#include "quant/vtq.h"

namespace vx::hy4 {
namespace {

uint16_t f32_to_f16_u16(float f) {
  return quant::fp32_to_fp16(f);
}

float f16_u16_to_f32(uint16_t h) {
  return quant::fp16_to_fp32(h);
}

void dense_linear(const DenseWeight& w, const __half* A, __half* C,
                  int M, int cc, cudaStream_t stream) {
  if (w.is_q4k) {
    kern::launch_linear_q4k(A, w.q4k, C, M, w.rows, w.cols, stream);
  } else {
    kern::launch_linear_q8p(A, w.q8_i8, w.q8_s, C, M, w.rows, w.cols, cc, stream);
  }
}

void dense_linear_prequant(const DenseWeight& w, const __half* A_fb, __half* C,
                           int M, int cc, cudaStream_t stream) {
  if (w.is_q4k) {
    kern::launch_linear_q4k(A_fb, w.q4k, C, M, w.rows, w.cols, stream);
  } else {
    kern::launch_linear_q8p_prequant(A_fb, w.q8_i8, w.q8_s, C, M, w.rows, w.cols, cc, stream);
  }
}

// Quantize a float row [cols] into planar Q8P_BLK32 (int8[cols], uint16_t[cols/32])
void quant_row_f32_to_q8p(const float* src, int cols, int8_t* dst_i8, uint16_t* dst_s16) {
  const int nb = cols / 32;
  for (int b = 0; b < nb; ++b) {
    const float* bp = src + b * 32;
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(bp[k]));
    const float sc = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst_s16[b] = f32_to_f16_u16(sc);
    int8_t* qi = dst_i8 + b * 32;
    for (int k = 0; k < 32; ++k) {
      int q = static_cast<int>(std::lrintf(bp[k] * inv));
      qi[k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
  }
}

// Auto-discover DFly2.1 sidecar file near core GGUF
std::filesystem::path discover_dfly_path(const gguf::ModelFiles& mf, const Hy4EngineConfig& cfg) {
  namespace fs = std::filesystem;
  if (!cfg.dfly_path_override.empty() && fs::exists(cfg.dfly_path_override)) {
    return cfg.dfly_path_override;
  }
  if (mf.shards().empty()) return {};
  const fs::path core_dir = mf.shards()[0].path.parent_path();
  std::string fname = "VX-Hy4.1-flash-DFly21-Q8_0.gguf";
  if (const auto* v = mf.kv("hy_v4_flash.dfly.file")) {
    if (!v->as_string().empty()) fname = v->as_string();
  }
  const std::vector<fs::path> cands = {
      core_dir / fname,
      core_dir / "VX-Hy4.1-flash-DFly21-Q8_0.gguf",
      core_dir.parent_path() / "VX-Hy4.1-flash-Shared" / fname,
      core_dir.parent_path() / "VX-Hy4.1-flash-Shared" / "VX-Hy4.1-flash-DFly21-Q8_0.gguf",
  };
  for (const auto& p : cands) {
    std::error_code ec;
    if (fs::exists(p, ec)) return p;
  }
  return {};
}

void fetch_emb_trampoline(void* ctx, int32_t tok_id, __half* dst_f16) {
  static_cast<const Hy4Engine*>(ctx)->fetch_token_emb_f16(tok_id, dst_f16);
}

}  // namespace

void* RankCtx::gpu_alloc(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  owned_allocs.push_back(p);
  return p;
}

Hy4Engine::~Hy4Engine() {
  unload();
}

void Hy4Engine::clear_graph_cache() {
  for (auto& kv : graph_cache_) {
    for (int r = 0; r < 2; ++r) {
      if (kv.second.exec[r]) {
        if (r < static_cast<int>(ranks_.size())) (void)cudaSetDevice(ranks_[r]->device);
        (void)cudaGraphExecDestroy(kv.second.exec[r]);
      }
    }
  }
  graph_cache_.clear();
}

void Hy4Engine::unload() {
  clear_graph_cache();
  dfly_.unload();
  engram_.close_fds();
  engram_.initialized = false;
  for (auto& rk : ranks_) {
    if (!rk) continue;
    (void)cudaSetDevice(rk->device);
    if (rk->stream) {
      (void)cudaStreamSynchronize(rk->stream);
      (void)cudaStreamDestroy(rk->stream);
      rk->stream = nullptr;
    }
    if (rk->ev_ar) { (void)cudaEventDestroy(rk->ev_ar); rk->ev_ar = nullptr; }
    if (rk->ev_ar2) { (void)cudaEventDestroy(rk->ev_ar2); rk->ev_ar2 = nullptr; }
    if (rk->ev_fork) { (void)cudaEventDestroy(rk->ev_fork); rk->ev_fork = nullptr; }
    if (rk->ev_join) { (void)cudaEventDestroy(rk->ev_join); rk->ev_join = nullptr; }
    if (rk->ev_pre) { (void)cudaEventDestroy(rk->ev_pre); rk->ev_pre = nullptr; }
    for (void* p : rk->owned_allocs) {
      if (p) (void)cudaFree(p);
    }
    rk->owned_allocs.clear();
  }
  ranks_.clear();
  for (int i = 0; i < 4; ++i) {
    if (h_eng_raw_pinned_[i]) {
      (void)cudaFreeHost(h_eng_raw_pinned_[i]);
      h_eng_raw_pinned_[i] = nullptr;
    }
  }
  if (h_eng_valid_pinned_) {
    (void)cudaFreeHost(h_eng_valid_pinned_);
    h_eng_valid_pinned_ = nullptr;
  }
  all_experts_vtq_resident_ = false;
  p2p_enabled_ = false;
  experts_.clear();
  cold_vtq_slabs_.clear();
  last_h_t_dev_ = nullptr;
  for (int i = 0; i < 5; ++i) verify_sel_groups_[i] = nullptr;
  loaded_ = false;
}

float* Hy4Engine::load_f32_slice(RankCtx& rk, const gguf::ModelFiles& mf, const std::string& name,
                                 size_t elem_offset, size_t elem_count, bool required, std::string* err_out) {
  const auto* t = mf.tensor(name);
  if (!t) {
    if (required && err_out) *err_out = "hy4: missing F32 tensor " + name;
    return nullptr;
  }
  const uint8_t* raw = mf.tensor_data(*t);
  const size_t total = static_cast<size_t>(t->n_elems);
  const size_t cnt = (elem_count == 0) ? (total - elem_offset) : elem_count;
  std::vector<float> buf(total);
  quant::dequant_row(t->type, raw, buf.data(), static_cast<int>(total));
  auto* dev = static_cast<float*>(rk.gpu_alloc(cnt * sizeof(float)));
  if (!dev) {
    if (err_out) *err_out = "hy4: OOM allocating " + name;
    return nullptr;
  }
  cudaMemcpy(dev, buf.data() + elem_offset, cnt * sizeof(float), cudaMemcpyHostToDevice);
  return dev;
}

bool Hy4Engine::load_dense_weight(RankCtx& rk, const gguf::ModelFiles& mf, const std::string& name,
                                  int row_start, int row_count, int col_start, int col_count,
                                  DenseWeight& dst, bool required, std::string* err_out, bool force_q8p) {
  const auto* t = mf.tensor(name);
  if (!t) {
    if (required && err_out) *err_out = "hy4: missing dense tensor " + name;
    return !required;
  }
  const int full_cols = static_cast<int>(t->shape[0]);
  int full_rows = 1;
  for (size_t i = 1; i < t->shape.size(); ++i) full_rows *= static_cast<int>(t->shape[i]);
  const int r0 = row_start;
  const int nr = (row_count > 0) ? row_count : (full_rows - r0);
  const int c0 = col_start;
  const int nc = (col_count > 0) ? col_count : (full_cols - c0);

  const uint8_t* raw = mf.tensor_data(*t);
  const auto gt = static_cast<GgmlType>(t->type);
  dst.rows = nr;
  dst.cols = nc;

  // Fast path 1: Native Q4_K when 256-col aligned (unless batched-head Q8P required)
  if (!force_q8p && gt == GgmlType::Q4_K && (c0 % 256) == 0 && (nc % 256) == 0) {
    dst.is_q4k = true;
    const size_t full_rb = static_cast<size_t>(full_cols / 256) * 144;
    const size_t slice_rb = static_cast<size_t>(nc / 256) * 144;
    const size_t col_off_b = static_cast<size_t>(c0 / 256) * 144;
    std::vector<uint8_t> buf(static_cast<size_t>(nr) * slice_rb);
    for (int r = 0; r < nr; ++r) {
      std::memcpy(buf.data() + static_cast<size_t>(r) * slice_rb,
                  raw + static_cast<size_t>(r0 + r) * full_rb + col_off_b, slice_rb);
    }
    dst.q4k = static_cast<uint8_t*>(rk.gpu_alloc(buf.size()));
    if (!dst.q4k) {
      if (err_out) *err_out = "hy4: OOM allocating Q4_K " + name;
      return false;
    }
    cudaMemcpy(dst.q4k, buf.data(), buf.size(), cudaMemcpyHostToDevice);
    return true;
  }

  // Fast path 2: Planar Q8P_BLK32 (directly unpacked from Q8_0 or converted from F32/F16/BF16/FITQ)
  dst.is_q4k = false;
  const int nblk = nc / 32;
  std::vector<int8_t> hi8(static_cast<size_t>(nr) * nc);
  std::vector<uint16_t> hs16(static_cast<size_t>(nr) * nblk);

  if (gt == GgmlType::Q8_0 && (c0 % 32) == 0 && (nc % 32) == 0) {
    const int full_nb = full_cols / 32;
    const int b0 = c0 / 32;
    for (int r = 0; r < nr; ++r) {
      const uint8_t* rptr = raw + static_cast<size_t>(r0 + r) * full_nb * 34;
      for (int b = 0; b < nblk; ++b) {
        const uint8_t* bp = rptr + static_cast<size_t>(b0 + b) * 34;
        uint16_t d = 0;
        std::memcpy(&d, bp, 2);
        hs16[static_cast<size_t>(r) * nblk + b] = d;
        std::memcpy(hi8.data() + (static_cast<size_t>(r) * nblk + b) * 32, bp + 2, 32);
      }
    }
  } else {
    const size_t full_rb = quant::row_bytes(t->type, full_cols);
    std::vector<float> tmp_row(full_cols);
    for (int r = 0; r < nr; ++r) {
      quant::dequant_row(t->type, raw + static_cast<size_t>(r0 + r) * full_rb, tmp_row.data(), full_cols);
      quant_row_f32_to_q8p(tmp_row.data() + c0, nc,
                           hi8.data() + static_cast<size_t>(r) * nc,
                           hs16.data() + static_cast<size_t>(r) * nblk);
    }
  }

  dst.q8_i8 = static_cast<int8_t*>(rk.gpu_alloc(hi8.size()));
  dst.q8_s = static_cast<__half*>(rk.gpu_alloc(hs16.size() * sizeof(__half)));
  if (!dst.q8_i8 || !dst.q8_s) {
    if (err_out) *err_out = "hy4: OOM allocating Q8P " + name;
    return false;
  }
  cudaMemcpy(dst.q8_i8, hi8.data(), hi8.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dst.q8_s, hs16.data(), hs16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
  return true;
}

bool Hy4Engine::load(const gguf::ModelFiles& mf,
                     const model::ModelBinding& mb,
                     const Hy4EngineConfig& cfg,
                     std::string* err_out) {
  unload();
  cfg_ = cfg;
  stats_ = Hy4EngineStats{};
  vocab_size_ = mb.hp.n_vocab > 0 ? mb.hp.n_vocab : Hy4Constants::kVocab;
  hidden_size_ = mb.hp.n_embd > 0 ? mb.hp.n_embd : Hy4Constants::kDim;
  n_layers_ = mb.hp.n_layer > 0 ? mb.hp.n_layer : Hy4Constants::kNumLayers;
  max_ctx_ = std::max(512, cfg.max_context);
  max_slots_ = std::max(1, cfg.max_slots);
  max_batch_ = (cfg.prefill_chunk > 0) ? std::max(16, std::min(cfg.prefill_chunk, 4096)) : 1024;
  swa_ring_cap_ = Hy4Constants::kSwaWindow;

  std::vector<int> devs = cfg.devices;
  if (devs.empty()) devs = {0};
  const int W = static_cast<int>(devs.size());

  // 1) Initialize per-GPU RankCtx
  ranks_.resize(W);
  for (int r = 0; r < W; ++r) {
    auto rk = std::make_unique<RankCtx>();
    rk->rank = r;
    rk->device = devs[r];
    if (cudaSetDevice(rk->device) != cudaSuccess) {
      if (err_out) *err_out = "hy4: cudaSetDevice failed";
      unload();
      return false;
    }
    cudaDeviceProp prop{};
    (void)cudaGetDeviceProperties(&prop, rk->device);
    rk->cc = prop.major * 10 + prop.minor;
    rk->gpu_name = prop.name;
    if (cudaStreamCreate(&rk->stream) != cudaSuccess) {
      if (err_out) *err_out = "hy4: cudaStreamCreate failed";
      unload();
      return false;
    }
    (void)cudaEventCreateWithFlags(&rk->ev_ar, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_ar2, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_fork, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_join, cudaEventDisableTiming);
    (void)cudaEventCreateWithFlags(&rk->ev_pre, cudaEventDisableTiming);
    kern::warmup_dev_scratch();
    rk->layers.resize(n_layers_);
    ranks_[r] = std::move(rk);
  }
  if (cfg.prefill_chunk <= 0) {
    size_t min_free_b = SIZE_MAX;
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      size_t fb = 0, tb = 0;
      if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < min_free_b) min_free_b = fb;
    }
    const double min_free_gb = (min_free_b == SIZE_MAX) ? 0.0 : (static_cast<double>(min_free_b) / (1024.0 * 1024.0 * 1024.0));
    const double th4k = (W == 1) ? 68.0 : 42.0;
    const double th2k = (W == 1) ? 64.0 : 38.0;
    if (min_free_gb >= th4k) max_batch_ = 4096;
    else if (min_free_gb >= th2k) max_batch_ = 2048;
    else max_batch_ = 1024;
    std::fprintf(stderr, "[hy4] Auto prefill_chunk=%d (min_free=%.1f GiB across %d GPU(s))\n", max_batch_, min_free_gb, W);
  }
  {
    const char* s = std::getenv("VX_HY4_NO_GRAPH");
    cuda_graphs_enabled_ = !(s && std::atoi(s) != 0);
  }

  // Enable bidirectional CUDA P2P (NVLink / PCIe P2P) for zero-host-bounce GPU AllReduce
  p2p_enabled_ = (W > 1);
  if (W > 1) {
    for (int i = 0; i < W && p2p_enabled_; ++i) {
      cudaSetDevice(ranks_[i]->device);
      for (int j = 0; j < W; ++j) {
        if (i == j) continue;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, ranks_[i]->device, ranks_[j]->device);
        if (!can) {
          p2p_enabled_ = false;
          break;
        }
        const cudaError_t pe = cudaDeviceEnablePeerAccess(ranks_[j]->device, 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
          p2p_enabled_ = false;
          break;
        }
        (void)cudaGetLastError();
      }
    }
    if (p2p_enabled_) {
      std::fprintf(stderr, "[hy4] Enabled GPU-direct P2P/NVLink AllReduce across %d GPUs\n", W);
    }
  }

  // 2) Host token_embd (0 VRAM!)
  const auto* t_emb = mf.tensor("token_embd.weight");
  if (!t_emb) {
    if (err_out) *err_out = "hy4: missing token_embd.weight";
    unload();
    return false;
  }
  tok_emb_raw_ = mf.tensor_data(*t_emb);
  tok_emb_type_ = t_emb->type;
  tok_emb_row_bytes_ = quant::row_bytes(tok_emb_type_, hidden_size_);

  // 3) 0-VRAM Engram Host Runtime
  if (cfg.enable_engram) {
    std::string e_err;
    if (!engram_.init_from_gguf(mf, cfg.engram_path_override, max_slots_, &e_err)) {
      std::fprintf(stderr, "[hy4] Warning: Engram disabled (%s)\n", e_err.c_str());
    } else {
      std::fprintf(stderr, "[hy4] Engram ready (0 VRAM): %s\n", engram_.mode_summary().c_str());
    }
  }

  // 4) Load global output + dense per-layer weights across all TP ranks
  const int D = hidden_size_;
  for (int r = 0; r < W; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);

    rk.hc_head_fn = load_f32_slice(rk, mf, "output_hc_fn.weight", 0, 0, true, err_out);
    rk.hc_head_base = load_f32_slice(rk, mf, "output_hc_base.weight", 0, 0, true, err_out);
    rk.hc_head_scale = load_f32_slice(rk, mf, "output_hc_scale.weight", 0, 0, true, err_out);
    rk.output_norm = load_f32_slice(rk, mf, "output_norm.weight", 0, 0, true, err_out);
    if (!rk.hc_head_fn || !rk.hc_head_base || !rk.hc_head_scale || !rk.output_norm) {
      unload();
      return false;
    }

    // Rank 0 holds BF16 output.weight [V, D] (708 MiB) for exact FP32 lm_head + DFly2.1 reuse!
    if (r == 0) {
      const auto* t_out = mf.tensor("output.weight");
      if (!t_out) {
        if (err_out) *err_out = "hy4: missing output.weight";
        unload();
        return false;
      }
      const size_t n_el = static_cast<size_t>(vocab_size_) * D;
      rk.output_bf16 = static_cast<uint16_t*>(rk.gpu_alloc(n_el * sizeof(uint16_t)));
      if (!rk.output_bf16) {
        if (err_out) *err_out = "hy4: OOM allocating output.weight";
        unload();
        return false;
      }
      if (static_cast<GgmlType>(t_out->type) == GgmlType::BF16) {
        cudaMemcpy(rk.output_bf16, mf.tensor_data(*t_out), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice);
      } else {
        // Convert any non-BF16 output.weight (e.g. Q8_0 / F16 / F32) to BF16 row-by-row
        const size_t rb = quant::row_bytes(t_out->type, D);
        const uint8_t* src = mf.tensor_data(*t_out);
        std::vector<float> frow(D);
        std::vector<uint16_t> bf_all(n_el);
        for (int v = 0; v < vocab_size_; ++v) {
          quant::dequant_row(t_out->type, src + static_cast<size_t>(v) * rb, frow.data(), D);
          for (int d = 0; d < D; ++d) {
            uint32_t u = 0;
            std::memcpy(&u, &frow[d], 4);
            bf_all[static_cast<size_t>(v) * D + d] = static_cast<uint16_t>(u >> 16);
          }
        }
        cudaMemcpy(rk.output_bf16, bf_all.data(), n_el * sizeof(uint16_t), cudaMemcpyHostToDevice);
      }
      rk.output_v_offset = 0;
      rk.output_v_rows = vocab_size_;
    } else if (r == 1 && W == 2 && p2p_enabled_ && ranks_[0]->output_bf16) {
      // TP-shard upper half [V/2 .. V-1] of BF16 lm_head onto GPU1 (2x faster greedy lm_head on 2x A100!)
      const int v_mid = vocab_size_ / 2;
      const int v_hi = vocab_size_ - v_mid;
      const size_t hi_bytes = static_cast<size_t>(v_hi) * D * sizeof(uint16_t);
      size_t fb = 0, tb = 0;
      cudaMemGetInfo(&fb, &tb);
      if (fb > hi_bytes + (4ull << 30)) {
        rk.output_bf16 = static_cast<uint16_t*>(rk.gpu_alloc(hi_bytes));
        if (rk.output_bf16) {
          if (cudaMemcpyPeer(rk.output_bf16, rk.device,
                             ranks_[0]->output_bf16 + static_cast<size_t>(v_mid) * D,
                             ranks_[0]->device, hi_bytes) == cudaSuccess) {
            rk.output_v_offset = v_mid;
            rk.output_v_rows = v_hi;
          } else {
            rk.output_bf16 = nullptr;
            (void)cudaGetLastError();
          }
        }
      }
    }

    for (int l = 0; l < n_layers_; ++l) {
      auto& lw = rk.layers[l];
      const std::string p = "blk." + std::to_string(l) + ".";
      lw.is_swa = !Hy4Constants::is_dsa_layer(l);
      lw.has_indexer = !lw.is_swa && (mf.tensor(p + "indexer.attn_q_b.weight") != nullptr);
      lw.has_engram = (Hy4Constants::engram_layer_index(l) >= 0) && (mf.tensor(p + "engram_kv.weight") != nullptr);
      lw.is_dense_mlp = (l == 0);

      const int total_h = lw.is_swa ? Hy4Constants::kSwaHeads : Hy4Constants::kDsaHeads;
      const int h_base = total_h / W;
      const int h_rem = total_h % W;
      lw.h_start = r * h_base + std::min(r, h_rem);
      lw.h_local = h_base + (r < h_rem ? 1 : 0);

      const int total_ff = lw.is_dense_mlp ? Hy4Constants::kDenseFf : Hy4Constants::kSharedFf;
      // Align TP FFN splits to 32-row multiples for clean Q8P/Q4_K col slicing!
      const int ff_chunks = total_ff / 32;
      const int fc_base = ff_chunks / W;
      const int fc_rem = ff_chunks % W;
      lw.ff_start = (r * fc_base + std::min(r, fc_rem)) * 32;
      lw.ff_local = (fc_base + (r < fc_rem ? 1 : 0)) * 32;

      bool ok = true;
      // iHC
      lw.hc_attn_fn = load_f32_slice(rk, mf, p + "hc_attn_fn.weight", 0, 0, true, err_out);
      lw.hc_attn_base = load_f32_slice(rk, mf, p + "hc_attn_base.weight", 0, 0, true, err_out);
      lw.hc_attn_scale = load_f32_slice(rk, mf, p + "hc_attn_scale.weight", 0, 0, true, err_out);
      lw.hc_ffn_fn = load_f32_slice(rk, mf, p + "hc_ffn_fn.weight", 0, 0, true, err_out);
      lw.hc_ffn_base = load_f32_slice(rk, mf, p + "hc_ffn_base.weight", 0, 0, true, err_out);
      lw.hc_ffn_scale = load_f32_slice(rk, mf, p + "hc_ffn_scale.weight", 0, 0, true, err_out);
      ok &= (lw.hc_attn_fn && lw.hc_attn_base && lw.hc_attn_scale &&
             lw.hc_ffn_fn && lw.hc_ffn_base && lw.hc_ffn_scale);

      // Engram GPU weights
      if (lw.has_engram) {
        lw.engram_lookup_norm = load_f32_slice(rk, mf, p + "engram_lookup_norm.weight", 0, 0, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "engram_kv.weight", 0, 0, 0, 0, lw.engram_kv, true, err_out);
        lw.engram_kv_b = load_f32_slice(rk, mf, p + "engram_kv_b.weight", 0, 0, true, err_out);
        lw.engram_gate = load_f32_slice(rk, mf, p + "engram_gate.weight", 0, 0, true, err_out);
        lw.engram_pre_gamma = load_f32_slice(rk, mf, p + "engram_pre_gamma.weight", 0, 0, true, err_out);
        lw.engram_hc_scale = load_f32_slice(rk, mf, p + "engram_hc_scale.weight", 0, 0, true, err_out);
        ok &= (lw.engram_lookup_norm && lw.engram_kv_b && lw.engram_gate && lw.engram_pre_gamma && lw.engram_hc_scale);
      }

      // Hybrid Gated-MLA
      lw.attn_norm = load_f32_slice(rk, mf, p + "attn_norm.weight", 0, 0, true, err_out);
      lw.attn_q_a_norm = load_f32_slice(rk, mf, p + "attn_q_a_norm.weight", 0, 0, true, err_out);
      lw.attn_kv_a_norm = load_f32_slice(rk, mf, p + "attn_kv_a_norm.weight", 0, 0, true, err_out);
      lw.attn_sinks = load_f32_slice(rk, mf, p + "attn_sinks.weight", lw.h_start, lw.h_local, true, err_out);
      lw.attn_post_norm = load_f32_slice(rk, mf, p + "post_attention_norm.weight", 0, 0, true, err_out);
      ok &= (lw.attn_norm && lw.attn_q_a_norm && lw.attn_kv_a_norm && lw.attn_sinks && lw.attn_post_norm);
      ok &= load_dense_weight(rk, mf, p + "attn_q_a.weight", 0, 0, 0, 0, lw.wq_a, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_q_b.weight", lw.h_start * 256, lw.h_local * 256, 0, 0, lw.wq_b, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_kv_a_mqa.weight", 0, 0, 0, 0, lw.wkv_a_mqa, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_k_b.weight", lw.h_start * 512, lw.h_local * 512, 0, 0, lw.wk_b, true, err_out, true);
      ok &= load_dense_weight(rk, mf, p + "attn_v_b.weight", lw.h_start * 256, lw.h_local * 256, 0, 0, lw.wv_b, true, err_out, true);
      ok &= load_dense_weight(rk, mf, p + "attn_gate.weight", lw.h_start * 256, lw.h_local * 256, 0, 0, lw.wqkv_gate, true, err_out);
      ok &= load_dense_weight(rk, mf, p + "attn_output.weight", 0, D, lw.h_start * 256, lw.h_local * 256, lw.wo, true, err_out);

      // Compressed DSA Indexer
      if (lw.has_indexer) {
        ok &= load_dense_weight(rk, mf, p + "indexer.attn_q_b.weight", 0, 0, 0, 0, lw.idx_q_b, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "indexer.attn_k.weight", 0, 0, 0, 0, lw.idx_k, true, err_out);
        lw.idx_k_norm = load_f32_slice(rk, mf, p + "indexer.k_norm.weight", 0, 0, true, err_out);
        lw.idx_proj = load_f32_slice(rk, mf, p + "indexer.proj.weight", 0, 0, true, err_out);
        lw.idx_comp_v = load_f32_slice(rk, mf, p + "indexer_compressor_value.weight", 0, 0, true, err_out);
        lw.idx_comp_g = load_f32_slice(rk, mf, p + "indexer_compressor_gate.weight", 0, 0, true, err_out);
        lw.idx_comp_ape = load_f32_slice(rk, mf, p + "indexer_compressor_ape.weight", 0, 0, true, err_out);
        lw.idx_comp_norm = load_f32_slice(rk, mf, p + "indexer_compressor_norm.weight", 0, 0, true, err_out);
        ok &= (lw.idx_k_norm && lw.idx_proj && lw.idx_comp_v && lw.idx_comp_g && lw.idx_comp_ape && lw.idx_comp_norm);
      }

      // FFN / LatentMoE
      lw.ffn_norm = load_f32_slice(rk, mf, p + "ffn_norm.weight", 0, 0, true, err_out);
      lw.ffn_post_norm = load_f32_slice(rk, mf, p + "post_ffw_norm.weight", 0, 0, false, err_out);
      if (!lw.ffn_post_norm) {
        lw.ffn_post_norm = load_f32_slice(rk, mf, p + "ffn_post_norm.weight", 0, 0, true, err_out);
      }
      ok &= (lw.ffn_norm && lw.ffn_post_norm);

      if (lw.is_dense_mlp) {
        ok &= load_dense_weight(rk, mf, p + "ffn_gate.weight", lw.ff_start, lw.ff_local, 0, 0, lw.dense_gate, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_up.weight", lw.ff_start, lw.ff_local, 0, 0, lw.dense_up, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_down.weight", 0, D, lw.ff_start, lw.ff_local, lw.dense_down, true, err_out);
      } else {
        lw.moe_router = load_f32_slice(rk, mf, p + "ffn_gate_inp.weight", 0, 0, true, err_out);
        lw.moe_bias = load_f32_slice(rk, mf, p + "exp_probs_b.bias", 0, 0, false, err_out);
        if (!lw.moe_bias) lw.moe_bias = load_f32_slice(rk, mf, p + "exp_probs_b.weight", 0, 0, false, err_out);
        if (!lw.moe_bias) lw.moe_bias = load_f32_slice(rk, mf, p + "ffn_exp_probs_b.bias", 0, 0, false, err_out);
        ok &= (lw.moe_router != nullptr);
        ok &= load_dense_weight(rk, mf, p + "ffn_routed_down.weight", 0, 0, 0, 0, lw.routed_down, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_routed_up.weight", 0, 0, 0, 0, lw.routed_up, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_gate_shexp.weight", lw.ff_start, lw.ff_local, 0, 0, lw.shexp_gate, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_up_shexp.weight", lw.ff_start, lw.ff_local, 0, 0, lw.shexp_up, true, err_out);
        ok &= load_dense_weight(rk, mf, p + "ffn_down_shexp.weight", 0, D, lw.ff_start, lw.ff_local, lw.shexp_down, true, err_out);
      }
      if (!ok) {
        unload();
        return false;
      }
    }

    // 5) Allocate Per-Slot KV Caches + Compressed Indexer Caches + Scratch on this rank
    const int max_groups = (max_ctx_ + 3) / 4;
    rk.slot_kv.resize(max_slots_);
    for (int s = 0; s < max_slots_; ++s) {
      rk.slot_kv[s].resize(n_layers_);
      for (int l = 0; l < n_layers_; ++l) {
        auto& kv = rk.slot_kv[s][l];
        const bool is_swa = rk.layers[l].is_swa;
        const size_t cap = static_cast<size_t>(is_swa ? swa_ring_cap_ : max_ctx_);
        kv.kv_cache = static_cast<__half*>(rk.gpu_alloc(cap * Hy4Constants::kKvCacheDim * sizeof(__half)));
        if (!kv.kv_cache) {
          if (err_out) *err_out = "hy4: OOM allocating KV cache";
          unload();
          return false;
        }
        if (rk.layers[l].has_indexer) {
          kv.idx_iv_ring = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ctx_) * 128 * sizeof(float)));
          kv.idx_ig_ring = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ctx_) * 128 * sizeof(float)));
          kv.idx_pooled_k = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(max_groups) * 128 * sizeof(__half)));
          kv.last_sel_groups = static_cast<int32_t*>(rk.gpu_alloc(Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t)));
          if (!kv.idx_iv_ring || !kv.idx_ig_ring || !kv.idx_pooled_k || !kv.last_sel_groups) {
            if (err_out) *err_out = "hy4: OOM allocating indexer cache";
            unload();
            return false;
          }
        }
      }
    }

    const int M = max_batch_;
    const int Hmax = (Hy4Constants::kSwaHeads + W - 1) / W;
    const int FFmax = std::max((Hy4Constants::kDenseFf + W - 1) / W + 32, Hy4Constants::kSharedFf);
    rk.sc_h4 = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 4 * D * sizeof(float)));
    rk.sc_pre = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 4 * sizeof(float)));
    rk.sc_post = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 4 * sizeof(float)));
    rk.sc_emb = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_x = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_qr = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 1024 * sizeof(__half)));
    rk.sc_q = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 256 * sizeof(__half)));
    rk.sc_q_nope = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 192 * sizeof(__half)));
    rk.sc_q_pe = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 64 * sizeof(__half)));
    rk.sc_q_abs = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 512 * sizeof(__half)));
    rk.sc_kv_raw = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 576 * sizeof(__half)));
    rk.sc_kv = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 576 * sizeof(__half)));
    rk.sc_o_lat = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 512 * sizeof(__half)));
    rk.sc_o = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 256 * sizeof(__half)));
    rk.sc_gate = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hmax * 256 * sizeof(__half)));
    rk.sc_sub = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_split_attn = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(std::min(M, 8)) * Hmax * 8 * 514 * sizeof(float)));
    rk.sc_idx_q = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 16 * 128 * sizeof(__half)));
    rk.sc_idx_k = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 128 * sizeof(__half)));
    rk.sc_idx_w = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 16 * sizeof(float)));
    rk.sc_idx_iv = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 128 * sizeof(float)));
    rk.sc_idx_ig = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 128 * sizeof(float)));
    rk.sc_idx_scores = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * max_groups * sizeof(float)));
    rk.sc_sel_groups = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t)));
    rk.sc_n_sel = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(M) * sizeof(int32_t)));
    rk.sc_eng_raw = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * 1536 * sizeof(float)));
    for (int ei = 0; ei < 4; ++ei) {
      rk.sc_eng_raw_4[ei] = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(16) * 1536 * sizeof(float)));
    }
    rk.sc_eng_valid = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * sizeof(float)));
    rk.sc_eng_r = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 1536 * sizeof(__half)));
    rk.sc_eng_kv = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * 5 * D * sizeof(__half)));
    rk.sc_ffn_g = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * FFmax * sizeof(__half)));
    rk.sc_ffn_u = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * FFmax * sizeof(__half)));
    rk.sc_router_logits = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kNumExperts * sizeof(float)));
    rk.sc_topk_idx = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t)));
    rk.sc_topk_w = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float)));
    rk.sc_lat_in = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(__half)));
    rk.sc_lat_out = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(float)));
    rk.sc_lat_out16 = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(__half)));
    rk.sc_exp_mid = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * Hy4Constants::kExpertFf * sizeof(__half)));
    rk.sc_exp_toks = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t)));
    rk.sc_exp_wts = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float)));
    const size_t act128_sz = kern::hy4_vtq_act128_sizeof();
    rk.sc_lat_act128 = rk.gpu_alloc(static_cast<size_t>(M) * (Hy4Constants::kMoeLatentDim / 128) * act128_sz);
    rk.sc_mid_act128 = rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kTopK * (Hy4Constants::kExpertFf / 128) * act128_sz);
    rk.sc_exp_counts = static_cast<int32_t*>(rk.gpu_alloc(Hy4Constants::kNumExperts * sizeof(int32_t)));
    rk.sc_exp_offsets = static_cast<int32_t*>(rk.gpu_alloc((Hy4Constants::kNumExperts + 1) * sizeof(int32_t)));
    rk.sc_tok_ids = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(M) * sizeof(int32_t)));
    if (W > 1) {
      rk.d_p2p_f16 = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
      rk.d_p2p_f32 = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(M) * Hy4Constants::kMoeLatentDim * sizeof(float)));
      if (W == 2) {
        const size_t ar2_slot_bytes = static_cast<size_t>(16) * static_cast<size_t>(D) * sizeof(float);
        rk.d_ar2_stage = rk.gpu_alloc(8 * ar2_slot_bytes);
        rk.d_ar2_flags = static_cast<uint32_t*>(rk.gpu_alloc(8 * sizeof(uint32_t)));
        rk.d_ar2_seq = static_cast<uint32_t*>(rk.gpu_alloc(16 * sizeof(uint32_t)));
        if (rk.d_ar2_stage) {
          kern::launch_nvlink_ar2_init_sentinel(rk.d_ar2_stage, 8 * ar2_slot_bytes, rk.stream);
          cudaStreamSynchronize(rk.stream);
        }
        if (rk.d_ar2_flags) cudaMemset(rk.d_ar2_flags, 0, 8 * sizeof(uint32_t));
        if (rk.d_ar2_seq) cudaMemset(rk.d_ar2_seq, 0, 16 * sizeof(uint32_t));
      }
    }
    rk.sc_shexp_out = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_final_h = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(M) * D * sizeof(__half)));
    rk.sc_pos = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(M) * sizeof(int32_t)));
    if (r == 0) {
      const int max_ver = std::max(16, cfg.max_rows);
      rk.sc_logits = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * vocab_size_ * sizeof(float)));
      rk.sc_argmax_ids = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * sizeof(int32_t)));
      rk.sc_argmax_vals = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * sizeof(float)));
      rk.sc_verify_pair = static_cast<int32_t*>(rk.gpu_alloc(2 * sizeof(int32_t)));
      rk.sc_draft_toks = static_cast<int32_t*>(rk.gpu_alloc(16 * sizeof(int32_t)));
      last_h_t_dev_ = static_cast<__half*>(rk.gpu_alloc(static_cast<size_t>(D) * sizeof(__half)));
      for (int i = 0; i < 5; ++i) {
        verify_sel_groups_[i] = static_cast<int32_t*>(
            rk.gpu_alloc(static_cast<size_t>(max_ver) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t)));
      }
    } else if (r == 1 && rk.output_bf16 && rk.output_v_rows > 0) {
      const int max_ver = std::max(16, cfg.max_rows);
      rk.sc_logits = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * rk.output_v_rows * sizeof(float)));
      rk.sc_argmax_ids = static_cast<int32_t*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * sizeof(int32_t)));
      rk.sc_argmax_vals = static_cast<float*>(rk.gpu_alloc(static_cast<size_t>(max_ver) * sizeof(float)));
      if (!rk.sc_logits || !rk.sc_argmax_ids || !rk.sc_argmax_vals) {
        rk.output_bf16 = nullptr;
        rk.output_v_rows = 0;
      }
    }
    if (!rk.sc_pos || !rk.sc_exp_mid || !rk.sc_mid_act128 || (r == 0 && (!rk.sc_logits || !rk.sc_argmax_ids || !last_h_t_dev_))) {
      if (err_out) *err_out = "hy4: OOM allocating scratch buffers";
      unload();
      return false;
    }
  }

  // 6) Load optional DFly2.1 5-layer drafter on rank 0 BEFORE sizing remaining VRAM for experts!
  if (cfg.enable_dfly && cfg.dfly_draft_depth > 0) {
    const auto dfly_p = discover_dfly_path(mf, cfg);
    if (!dfly_p.empty()) {
      std::string derr;
      if (dfly_.load(dfly_p.string(), ranks_[0]->device, ranks_[0]->cc, &derr)) {
        std::fprintf(stderr, "[hy4] DFly2.1 loaded on GPU %d (schema v%d, block=%d, fuse012=%d, lc_rank=%d)\n",
                     ranks_[0]->device, dfly_.config().schema_version, dfly_.config().block_size,
                     dfly_.config().fuse012 ? 1 : 0, dfly_.config().logit_correction_rank);
      } else {
        std::fprintf(stderr, "[hy4] Warning: DFly2.1 load failed (%s); running raw target\n", derr.c_str());
      }
    }
  }

  // 7) 2-Tier Asymmetric Multi-GPU GpuExpertPool + Host RAM Cold Experts!
  const int n_moe_layers = n_layers_ - 1;
  const int E = Hy4Constants::kNumExperts;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  experts_.assign(n_layers_, std::vector<ExpertPlacement>(E));

  // Probe expert type & per-expert VRAM slab size from layer 1
  const auto* t_g1 = mf.tensor("blk.1.ffn_gate_exps.weight");
  if (!t_g1) {
    if (err_out) *err_out = "hy4: missing blk.1.ffn_gate_exps.weight";
    unload();
    return false;
  }
  const uint32_t exp_type = t_g1->type;
  const bool is_vtq_exp = quant::vtq::is_vtq(static_cast<int>(exp_type));
  const bool is_q4k_exp = (static_cast<GgmlType>(exp_type) == GgmlType::Q4_K);
  size_t mat_bytes_gpu = 0;
  size_t q8_i8_mat = 0, q8_s_mat = 0;
  if (is_vtq_exp) {
    const int tb = quant::vtq::tile_bytes(static_cast<int>(exp_type));
    mat_bytes_gpu = static_cast<size_t>(eff / 8) * static_cast<size_t>(lat / 128) * tb;
  } else if (is_q4k_exp) {
    mat_bytes_gpu = static_cast<size_t>(eff) * static_cast<size_t>(lat / 256) * 144;
  } else {
    q8_i8_mat = static_cast<size_t>(eff) * lat;
    q8_s_mat = static_cast<size_t>(eff) * (lat / 32) * sizeof(__half);
    mat_bytes_gpu = q8_i8_mat + q8_s_mat;
  }
  const size_t exp_slab_bytes = 3 * mat_bytes_gpu;

  // Query real free VRAM on EACH GPU to assign asymmetric expert quotas!
  std::vector<int> per_rank_per_layer(W, 0);
  const size_t margin_b = static_cast<size_t>(std::max(0.3, cfg.vram_margin_gb) * 1024.0 * 1024.0 * 1024.0);
  std::vector<size_t> rank_budget(W, 0);
  size_t total_budget = 0;
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    rank_budget[r] = (free_b > margin_b) ? (free_b - margin_b) : 0;
    total_budget += rank_budget[r];
  }
  if (cfg.expert_vram_gb >= 0.0) {
    const size_t cap = static_cast<size_t>(cfg.expert_vram_gb * 1024.0 * 1024.0 * 1024.0);
    if (cap < total_budget && total_budget > 0) {
      for (int r = 0; r < W; ++r) {
        rank_budget[r] = static_cast<size_t>((static_cast<double>(rank_budget[r]) / total_budget) * cap);
      }
    }
  }
  // Distribute E experts proportionally across all GPUs by free VRAM capacity (50/50 on 2x A100!).
  std::vector<int> cap_per_layer(W, 0);
  int total_cap = 0;
  for (int r = 0; r < W; ++r) {
    const int tot_e = (exp_slab_bytes > 0) ? static_cast<int>(rank_budget[r] / exp_slab_bytes) : 0;
    cap_per_layer[r] = tot_e / std::max(1, n_moe_layers);
    total_cap += cap_per_layer[r];
  }
  const int target_e = std::min(E, total_cap);
  int sum_per_layer = 0;
  if (total_cap > 0 && target_e > 0) {
    for (int r = 0; r < W; ++r) {
      const int share = static_cast<int>((static_cast<int64_t>(target_e) * cap_per_layer[r]) / total_cap);
      per_rank_per_layer[r] = std::min(cap_per_layer[r], share);
      sum_per_layer += per_rank_per_layer[r];
    }
    while (sum_per_layer < target_e) {
      bool added = false;
      for (int r = 0; r < W && sum_per_layer < target_e; ++r) {
        if (per_rank_per_layer[r] < cap_per_layer[r]) {
          ++per_rank_per_layer[r];
          ++sum_per_layer;
          added = true;
        }
      }
      if (!added) break;
    }
  }
  if (W > 1) {
    std::fprintf(stderr, "[hy4] Proportional expert split per layer (%d/%d VRAM):", sum_per_layer, E);
    for (int r = 0; r < W; ++r) std::fprintf(stderr, " r%d=%d", r, per_rank_per_layer[r]);
    std::fprintf(stderr, "\n");
  }

  const bool pack_cold_vtq = is_vtq_exp && ([]() {
    const char* s = std::getenv("VX_HY4_COLD_DIRECT_MMAP");
    return !(s && std::atoi(s) != 0);
  }());

  const size_t src_row_b = quant::row_bytes(exp_type, lat);
  const size_t src_mat_b = static_cast<size_t>(eff) * src_row_b;
  std::vector<int> rank_e0(W, 0);
  {
    int acc_e = 0;
    for (int r = 0; r < W; ++r) {
      rank_e0[r] = acc_e;
      acc_e += per_rank_per_layer[r];
    }
  }
  const int n_pack_threads = std::min(32, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
  std::vector<uint8_t> layer_vtq_pack(is_vtq_exp ? static_cast<size_t>(sum_per_layer) * exp_slab_bytes : 0);
  std::vector<uint8_t> tmp_slab(is_q4k_exp ? exp_slab_bytes : 0);
  std::vector<int8_t> tmp_q8_i8(!is_vtq_exp && !is_q4k_exp ? 3 * q8_i8_mat : 0);
  std::vector<uint16_t> tmp_q8_s(!is_vtq_exp && !is_q4k_exp ? 3 * (q8_s_mat / 2) : 0);
  std::vector<float> tmp_f32(!is_vtq_exp && !is_q4k_exp ? lat : 0);

  for (int l = 1; l < n_layers_; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const auto* tg = mf.tensor(p + "ffn_gate_exps.weight");
    const auto* tu = mf.tensor(p + "ffn_up_exps.weight");
    const auto* td = mf.tensor(p + "ffn_down_exps.weight");
    if (!tg || !tu || !td) {
      if (err_out) *err_out = "hy4: missing routed expert tensors at layer " + std::to_string(l);
      unload();
      return false;
    }
    const uint8_t* raw_g = mf.tensor_data(*tg);
    const uint8_t* raw_u = mf.tensor_data(*tu);
    const uint8_t* raw_d = mf.tensor_data(*td);

    // Allocate one contiguous GPU expert pool per rank for layer l
    std::vector<uint8_t*> rank_pool_slab(W, nullptr);
    std::vector<int8_t*> rank_pool_i8(W, nullptr);
    std::vector<__half*> rank_pool_s(W, nullptr);
    for (int r = 0; r < W; ++r) {
      const int cnt = per_rank_per_layer[r];
      if (cnt <= 0) continue;
      cudaSetDevice(ranks_[r]->device);
      if (is_vtq_exp || is_q4k_exp) {
        rank_pool_slab[r] = static_cast<uint8_t*>(ranks_[r]->gpu_alloc(static_cast<size_t>(cnt) * exp_slab_bytes));
        ranks_[r]->layers[l].exp_slab_base = rank_pool_slab[r];
        ranks_[r]->layers[l].exp_e0 = rank_e0[r];
        ranks_[r]->layers[l].exp_cnt = cnt;
        ranks_[r]->layers[l].exp_slab_bytes = exp_slab_bytes;
        ranks_[r]->layers[l].exp_type = exp_type;
      } else {
        rank_pool_i8[r] = static_cast<int8_t*>(ranks_[r]->gpu_alloc(static_cast<size_t>(cnt) * 3 * q8_i8_mat));
        rank_pool_s[r] = static_cast<__half*>(ranks_[r]->gpu_alloc(static_cast<size_t>(cnt) * 3 * q8_s_mat));
      }
    }

    if (is_vtq_exp && sum_per_layer > 0) {
      // Multi-threaded parallel VTQ packing + single bulk H2D per rank (6x faster model load!)
      const int n_thr = std::min(n_pack_threads, sum_per_layer);
      std::vector<std::thread> workers;
      workers.reserve(n_thr);
      for (int t = 0; t < n_thr; ++t) {
        const int eb = (t * sum_per_layer) / n_thr;
        const int ee = ((t + 1) * sum_per_layer) / n_thr;
        workers.emplace_back([&, eb, ee]() {
          for (int e = eb; e < ee; ++e) {
            uint8_t* dst = layer_vtq_pack.data() + static_cast<size_t>(e) * exp_slab_bytes;
            const uint8_t* eg = raw_g + static_cast<size_t>(e) * src_mat_b;
            const uint8_t* eu = raw_u + static_cast<size_t>(e) * src_mat_b;
            const uint8_t* ed = raw_d + static_cast<size_t>(e) * src_mat_b;
            quant::vtq::pack_vtq_matrix_qp(static_cast<int>(exp_type), eg, src_row_b, dst, eff, lat / 128);
            quant::vtq::pack_vtq_matrix_qp(static_cast<int>(exp_type), eu, src_row_b, dst + mat_bytes_gpu, eff, lat / 128);
            quant::vtq::pack_vtq_matrix_qp(static_cast<int>(exp_type), ed, src_row_b, dst + 2 * mat_bytes_gpu, eff, lat / 128);
          }
        });
      }
      for (auto& th : workers) th.join();

      for (int r = 0; r < W; ++r) {
        const int cnt = per_rank_per_layer[r];
        if (cnt <= 0 || !rank_pool_slab[r]) continue;
        cudaSetDevice(ranks_[r]->device);
        cudaMemcpy(rank_pool_slab[r],
                   layer_vtq_pack.data() + static_cast<size_t>(rank_e0[r]) * exp_slab_bytes,
                   static_cast<size_t>(cnt) * exp_slab_bytes,
                   cudaMemcpyHostToDevice);
      }
    }

    int cur_r = 0;
    int cur_slot = 0;
    while (cur_r < W && per_rank_per_layer[cur_r] == 0) ++cur_r;

    for (int e = 0; e < E; ++e) {
      auto& ep = experts_[l][e];
      ep.ggml_type = exp_type;
      const uint8_t* eg = raw_g + static_cast<size_t>(e) * src_mat_b;
      const uint8_t* eu = raw_u + static_cast<size_t>(e) * src_mat_b;
      const uint8_t* ed = raw_d + static_cast<size_t>(e) * src_mat_b;
      ep.host_gate = eg;
      ep.host_up = eu;
      ep.host_down = ed;
      ++stats_.total_experts;

      if (cur_r < W && (rank_pool_slab[cur_r] || rank_pool_i8[cur_r])) {
        ep.owner_rank = cur_r;
        if (is_vtq_exp) {
          ep.gpu_slab = rank_pool_slab[cur_r] + static_cast<size_t>(cur_slot) * exp_slab_bytes;
        } else if (is_q4k_exp) {
          cudaSetDevice(ranks_[cur_r]->device);
          std::memcpy(tmp_slab.data(), eg, mat_bytes_gpu);
          std::memcpy(tmp_slab.data() + mat_bytes_gpu, eu, mat_bytes_gpu);
          std::memcpy(tmp_slab.data() + 2 * mat_bytes_gpu, ed, mat_bytes_gpu);
          ep.gpu_slab = rank_pool_slab[cur_r] + static_cast<size_t>(cur_slot) * exp_slab_bytes;
          cudaMemcpy(ep.gpu_slab, tmp_slab.data(), exp_slab_bytes, cudaMemcpyHostToDevice);
        } else {
          cudaSetDevice(ranks_[cur_r]->device);
          const uint8_t* mats[3] = {eg, eu, ed};
          for (int k = 0; k < 3; ++k) {
            for (int r = 0; r < eff; ++r) {
              quant::dequant_row(exp_type, mats[k] + static_cast<size_t>(r) * src_row_b, tmp_f32.data(), lat);
              quant_row_f32_to_q8p(tmp_f32.data(), lat,
                                   tmp_q8_i8.data() + k * q8_i8_mat + static_cast<size_t>(r) * lat,
                                   tmp_q8_s.data() + k * (q8_s_mat / 2) + static_cast<size_t>(r) * (lat / 32));
            }
          }
          ep.gpu_q8_i8 = rank_pool_i8[cur_r] + static_cast<size_t>(cur_slot) * 3 * q8_i8_mat;
          ep.gpu_q8_s = rank_pool_s[cur_r] + static_cast<size_t>(cur_slot) * 3 * (q8_s_mat / sizeof(__half));
          cudaMemcpy(ep.gpu_q8_i8, tmp_q8_i8.data(), tmp_q8_i8.size(), cudaMemcpyHostToDevice);
          cudaMemcpy(ep.gpu_q8_s, tmp_q8_s.data(), tmp_q8_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
        ++stats_.gpu_hot_experts;
        if (++cur_slot >= per_rank_per_layer[cur_r]) {
          ++cur_r;
          cur_slot = 0;
          while (cur_r < W && per_rank_per_layer[cur_r] == 0) ++cur_r;
        }
      } else {
        ep.owner_rank = -1;
        if (pack_cold_vtq) {
          // ds41::run_cold_experts_mixed_vtq_cpu_avx2 consumes CANONICAL row-major VTQ [W1, W3, W2]!
          std::vector<uint8_t> slab(3 * src_mat_b);
          std::memcpy(slab.data(), eg, src_mat_b);
          std::memcpy(slab.data() + src_mat_b, eu, src_mat_b);
          std::memcpy(slab.data() + 2 * src_mat_b, ed, src_mat_b);
          cold_vtq_slabs_.push_back(std::move(slab));
          ep.gpu_slab = cold_vtq_slabs_.back().data();  // canonical host VTQ slab when owner_rank == -1!
        }
        ++stats_.cpu_cold_experts;
      }
    }
  }
  all_experts_vtq_resident_ = is_vtq_exp && (stats_.cpu_cold_experts == 0) && (stats_.gpu_hot_experts == stats_.total_experts);

  // Optional GPU-resident FP16 token_embd table (~708 MiB/GPU) when >= 2.5 GiB VRAM remains free after all experts!
  {
    bool all_have_headroom = true;
    const size_t emb_bytes = static_cast<size_t>(vocab_size_) * D * sizeof(__half);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      size_t free_b = 0, tot_b = 0;
      cudaMemGetInfo(&free_b, &tot_b);
      if (free_b < emb_bytes + (2ull << 30)) {
        all_have_headroom = false;
        break;
      }
    }
    if (all_have_headroom) {
      std::vector<uint16_t> h_emb_all(static_cast<size_t>(vocab_size_) * D);
      const int n_thr = std::min(32, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
      std::vector<std::thread> workers;
      workers.reserve(n_thr);
      for (int t = 0; t < n_thr; ++t) {
        const int vb = (t * vocab_size_) / n_thr;
        const int ve = ((t + 1) * vocab_size_) / n_thr;
        workers.emplace_back([&, vb, ve]() {
          std::vector<float> frow(D);
          for (int v = vb; v < ve; ++v) {
            quant::dequant_row(tok_emb_type_, tok_emb_raw_ + static_cast<size_t>(v) * tok_emb_row_bytes_, frow.data(), D);
            uint16_t* dst = h_emb_all.data() + static_cast<size_t>(v) * D;
            for (int d = 0; d < D; ++d) dst[d] = f32_to_f16_u16(frow[d]);
          }
        });
      }
      for (auto& th : workers) th.join();
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        ranks_[r]->tok_emb_f16 = static_cast<__half*>(ranks_[r]->gpu_alloc(emb_bytes));
        if (ranks_[r]->tok_emb_f16) {
          cudaMemcpy(ranks_[r]->tok_emb_f16, h_emb_all.data(), emb_bytes, cudaMemcpyHostToDevice);
        }
      }
      std::fprintf(stderr, "[hy4] GPU-resident FP16 tok_emb loaded (%.0f MiB/GPU)\n",
                   static_cast<double>(emb_bytes) / (1024.0 * 1024.0));
    }
  }

  // Pinned host staging buffers for zero-stall overlapped Engram H2D
  if (engram_.initialized) {
    for (int i = 0; i < 4; ++i) {
      (void)cudaHostAlloc(&h_eng_raw_pinned_[i],
                          static_cast<size_t>(max_batch_) * Hy4Constants::kEngramRowDim * sizeof(float),
                          cudaHostAllocDefault);
    }
    (void)cudaHostAlloc(&h_eng_valid_pinned_, static_cast<size_t>(max_batch_) * sizeof(float), cudaHostAllocDefault);
  }

  // Host staging buffers
  h_allreduce_buf_.resize(static_cast<size_t>(max_batch_) * D * W);
  h_ar_f16_.resize(static_cast<size_t>(max_batch_) * D * W);
  h_pos_.resize(static_cast<size_t>(max_batch_));
  h_emb_stage_.resize(static_cast<size_t>(max_batch_) * D);
  h_topk_idx_.resize(static_cast<size_t>(max_batch_) * Hy4Constants::kTopK);
  h_topk_w_.resize(static_cast<size_t>(max_batch_) * Hy4Constants::kTopK);
  h_lat_in_.resize(static_cast<size_t>(max_batch_) * lat);
  h_lat_in16_.resize(static_cast<size_t>(max_batch_) * lat);
  h_lat_cold_out_.resize(static_cast<size_t>(max_batch_) * lat);
  h_eng_ids_.resize(static_cast<size_t>(4) * max_batch_ * Hy4Constants::kEngramHashCols);
  h_eng_raw_.resize(static_cast<size_t>(max_batch_) * Hy4Constants::kEngramRowDim);
  h_eng_valid_.resize(static_cast<size_t>(max_batch_));
  h_flat_exp_toks_.resize(static_cast<size_t>(W) * max_batch_ * Hy4Constants::kTopK);
  h_flat_exp_wts_.resize(static_cast<size_t>(W) * max_batch_ * Hy4Constants::kTopK);

  slot_positions_.assign(max_slots_, 0);
  slot_in_use_.assign(max_slots_, false);
  loaded_ = true;

  std::fprintf(stderr, "[hy4] Loaded %dL Hy4.1-flash on %d GPU(s): experts=%llu/%llu VRAM (%.1f%%), %llu CPU-AVX2\n",
               n_layers_, W,
               static_cast<unsigned long long>(stats_.gpu_hot_experts),
               static_cast<unsigned long long>(stats_.total_experts),
               100.0 * stats_.expert_residency(),
               static_cast<unsigned long long>(stats_.cpu_cold_experts));
  return true;
}

int Hy4Engine::open_slot() {
  for (int i = 0; i < max_slots_; ++i) {
    if (!slot_in_use_[i]) {
      slot_in_use_[i] = true;
      reset_slot(i);
      return i;
    }
  }
  return -1;
}

void Hy4Engine::close_slot(int slot) {
  if (slot >= 0 && slot < max_slots_) {
    slot_in_use_[slot] = false;
    reset_slot(slot);
  }
}

void Hy4Engine::reset_slot(int slot) {
  if (slot < 0 || slot >= max_slots_) return;
  slot_positions_[slot] = 0;
  if (engram_.initialized) engram_.reset_slot(slot);
  for (auto& rk : ranks_) {
    for (int l = 0; l < n_layers_; ++l) {
      rk->slot_kv[slot][l].pooled_groups = 0;
      rk->slot_kv[slot][l].last_n_sel = 0;
    }
  }
}

int Hy4Engine::slot_pos(int slot) const {
  return (slot >= 0 && slot < max_slots_) ? slot_positions_[slot] : 0;
}

void Hy4Engine::rollback_slot(int slot, int new_pos) {
  if (slot < 0 || slot >= max_slots_) return;
  const int p = std::max(0, std::min(new_pos, slot_positions_[slot]));
  slot_positions_[slot] = p;
  if (engram_.initialized) engram_.rollback_slot_to(slot, p);
  const int g = p / 4;
  for (auto& rk : ranks_) {
    for (int l = 0; l < n_layers_; ++l) {
      rk->slot_kv[slot][l].pooled_groups = std::min(rk->slot_kv[slot][l].pooled_groups, g);
    }
  }
}

void Hy4Engine::fetch_token_emb_f16(int32_t tok_id, __half* dst_f16) const {
  const int id = std::max(0, std::min(tok_id, vocab_size_ - 1));
  std::vector<float> frow(hidden_size_);
  quant::dequant_row(tok_emb_type_, tok_emb_raw_ + static_cast<size_t>(id) * tok_emb_row_bytes_,
                     frow.data(), hidden_size_);
  for (int d = 0; d < hidden_size_; ++d) {
    const uint16_t h = f32_to_f16_u16(frow[d]);
    std::memcpy(static_cast<void*>(&dst_f16[d]), &h, 2);
  }
}

void Hy4Engine::select_verify_row(int slot, int row_idx, int row_pos) {
  if (ranks_.empty() || slot < 0 || slot >= max_slots_ || row_idx < 0) return;
  auto& rk0 = *ranks_[0];
  cudaSetDevice(rk0.device);
  cudaMemcpyAsync(last_h_t_dev_, rk0.sc_final_h + static_cast<size_t>(row_idx) * hidden_size_,
                  static_cast<size_t>(hidden_size_) * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);
  const auto& dc = dfly_.config();
  for (int i = 0; i < 5; ++i) {
    const int tl = dc.target_kv_layers[i];
    if (tl >= 0 && tl < n_layers_ && verify_sel_groups_[i] && rk0.slot_kv[slot][tl].last_sel_groups) {
      cudaMemcpyAsync(rk0.slot_kv[slot][tl].last_sel_groups,
                      verify_sel_groups_[i] + static_cast<size_t>(row_idx) * Hy4Constants::kIdxPriorGroupTopK,
                      Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk0.stream);
      rk0.slot_kv[slot][tl].last_n_sel = std::min(row_pos / 4, Hy4Constants::kIdxPriorGroupTopK);
    }
  }
}

DflyTargetHandles Hy4Engine::make_dfly_handles(int slot) const {
  DflyTargetHandles h{};
  if (ranks_.empty() || slot < 0 || slot >= max_slots_) return h;
  h.target_output_bf16 = ranks_[0]->output_bf16;
  h.target_tok_emb_f16 = ranks_[0]->tok_emb_f16;
  h.vocab_size = vocab_size_;
  h.fetch_token_emb_f16 = &fetch_emb_trampoline;
  h.fetch_ctx = const_cast<Hy4Engine*>(this);
  h.target_prev_pos = slot_positions_[slot] - 1;
  const auto& dc = dfly_.config();
  for (int i = 0; i < 5; ++i) {
    const int tl = dc.target_kv_layers[i];
    if (tl >= 0 && tl < n_layers_) {
      h.target_kv_caches[i] = ranks_[0]->slot_kv[slot][tl].kv_cache;
      h.target_sel_groups[i] = ranks_[0]->slot_kv[slot][tl].last_sel_groups;
      h.target_n_sel[i] = ranks_[0]->slot_kv[slot][tl].last_n_sel;
    }
  }
  return h;
}

void Hy4Engine::allreduce_f16_inplace(std::vector<__half*>& rank_bufs, int elems) {
  const int W = static_cast<int>(ranks_.size());
  if (W <= 1 || elems <= 0) return;

  // Fast GPU-direct P2P / NVLink path: ZERO host bounce, ZERO CPU sync, 100% race-free!
  if (p2p_enabled_ && elems <= max_batch_ * hidden_size_ && ranks_[0]->d_p2p_f16) {
    static const bool no_ar2 = []() {
      const char* s = std::getenv("VX_HY4_NO_NVLINK_AR2");
      return (s && s[0] == '1');
    }();
    static const bool use_lamport_ar = []() {
      const char* s = std::getenv("VX_HY4_NO_LAMPORT");
      return !(s && s[0] == '1');
    }();
    const int ar2_stride_f16 = 16 * hidden_size_ * 2;
    if (!no_ar2 && W == 2 && elems <= 16 * hidden_size_ && ranks_[0]->d_ar2_stage && ranks_[1]->d_ar2_stage) {
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      if (use_lamport_ar && (elems & 7) == 0) {
        cudaSetDevice(rk0.device);
        kern::launch_nvlink_ar2_lamport_f16(rank_bufs[0], static_cast<__half*>(rk1.d_ar2_stage),
                                            static_cast<__half*>(rk0.d_ar2_stage),
                                            rk0.d_ar2_seq, ar2_stride_f16, elems, rk0.stream);
        cudaSetDevice(rk1.device);
        kern::launch_nvlink_ar2_lamport_f16(rank_bufs[1], static_cast<__half*>(rk0.d_ar2_stage),
                                            static_cast<__half*>(rk1.d_ar2_stage),
                                            rk1.d_ar2_seq, ar2_stride_f16, elems, rk1.stream);
      } else {
        cudaSetDevice(rk0.device);
        kern::launch_nvlink_ar2_f16(rank_bufs[0], static_cast<__half*>(rk1.d_ar2_stage),
                                    static_cast<const __half*>(rk0.d_ar2_stage),
                                    rk0.d_ar2_seq, rk0.d_ar2_flags, rk1.d_ar2_flags,
                                    ar2_stride_f16, elems, rk0.stream);
        cudaSetDevice(rk1.device);
        kern::launch_nvlink_ar2_f16(rank_bufs[1], static_cast<__half*>(rk0.d_ar2_stage),
                                    static_cast<const __half*>(rk1.d_ar2_stage),
                                    rk1.d_ar2_seq, rk1.d_ar2_flags, rk0.d_ar2_flags,
                                    ar2_stride_f16, elems, rk1.stream);
      }
      return;
    }
    const size_t bytes = static_cast<size_t>(elems) * sizeof(__half);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      cudaEventRecord(ranks_[r]->ev_ar, ranks_[r]->stream);
    }
    if (W == 2) {
      // Direct NVLink peer-read sum kernel + local D2D copy: ZERO cudaMemcpyPeerAsync, 100% multi-GPU CUDA Graph safe!
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f16(rk0.d_p2p_f16, rank_bufs[0], rank_bufs[1], elems, rk0.stream);
      cudaEventRecord(rk0.ev_ar2, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f16(rk1.d_p2p_f16, rank_bufs[1], rank_bufs[0], elems, rk1.stream);
      cudaEventRecord(rk1.ev_ar2, rk1.stream);

      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[0], rk0.d_p2p_f16, bytes, cudaMemcpyDeviceToDevice, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[1], rk1.d_p2p_f16, bytes, cudaMemcpyDeviceToDevice, rk1.stream);
    } else {
      auto& rk0 = *ranks_[0];
      cudaSetDevice(rk0.device);
      for (int r = 1; r < W; ++r) {
        cudaStreamWaitEvent(rk0.stream, ranks_[r]->ev_ar, 0);
        cudaMemcpyPeerAsync(rk0.d_p2p_f16, rk0.device, rank_bufs[r], ranks_[r]->device, bytes, rk0.stream);
        kern::launch_p2p_add_f16(rank_bufs[0], rk0.d_p2p_f16, elems, rk0.stream);
      }
      cudaEventRecord(rk0.ev_ar2, rk0.stream);
      for (int r = 1; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamWaitEvent(ranks_[r]->stream, rk0.ev_ar2, 0);
        cudaMemcpyPeerAsync(rank_bufs[r], ranks_[r]->device, rank_bufs[0], rk0.device, bytes, ranks_[r]->stream);
      }
    }
    return;
  }

  if (h_ar_f16_.size() < static_cast<size_t>(elems) * W) {
    h_ar_f16_.resize(static_cast<size_t>(elems) * W);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(h_ar_f16_.data() + static_cast<size_t>(r) * elems, rank_bufs[r],
                    static_cast<size_t>(elems) * sizeof(uint16_t), cudaMemcpyDeviceToHost, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
  for (int i = 0; i < elems; ++i) {
    float s = 0.0f;
    for (int r = 0; r < W; ++r) s += f16_u16_to_f32(h_ar_f16_[static_cast<size_t>(r) * elems + i]);
    h_ar_f16_[i] = f32_to_f16_u16(s);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(rank_bufs[r], h_ar_f16_.data(), static_cast<size_t>(elems) * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
}

void Hy4Engine::allreduce_f32_inplace(std::vector<float*>& rank_bufs, int elems) {
  const int W = static_cast<int>(ranks_.size());
  if (W <= 1 || elems <= 0) return;

  // Fast GPU-direct P2P / NVLink path: ZERO host bounce, ZERO CPU sync, 100% race-free!
  if (p2p_enabled_ && elems <= max_batch_ * Hy4Constants::kMoeLatentDim && ranks_[0]->d_p2p_f32) {
    static const bool no_ar2 = []() {
      const char* s = std::getenv("VX_HY4_NO_NVLINK_AR2");
      return (s && s[0] == '1');
    }();
    const int ar2_stride_f32 = 16 * hidden_size_;
    if (!no_ar2 && W == 2 && elems <= 16 * Hy4Constants::kMoeLatentDim && ranks_[0]->d_ar2_stage && ranks_[1]->d_ar2_stage) {
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      cudaSetDevice(rk0.device);
      kern::launch_nvlink_ar2_f32(rank_bufs[0], static_cast<float*>(rk1.d_ar2_stage),
                                  static_cast<const float*>(rk0.d_ar2_stage),
                                  rk0.d_ar2_seq, rk0.d_ar2_flags, rk1.d_ar2_flags,
                                  ar2_stride_f32, elems, rk0.stream);
      cudaSetDevice(rk1.device);
      kern::launch_nvlink_ar2_f32(rank_bufs[1], static_cast<float*>(rk0.d_ar2_stage),
                                  static_cast<const float*>(rk1.d_ar2_stage),
                                  rk1.d_ar2_seq, rk1.d_ar2_flags, rk0.d_ar2_flags,
                                  ar2_stride_f32, elems, rk1.stream);
      return;
    }
    const size_t bytes = static_cast<size_t>(elems) * sizeof(float);
    for (int r = 0; r < W; ++r) {
      cudaSetDevice(ranks_[r]->device);
      cudaEventRecord(ranks_[r]->ev_ar, ranks_[r]->stream);
    }
    if (W == 2) {
      // Direct NVLink peer-read sum kernel + local D2D copy: ZERO cudaMemcpyPeerAsync, 100% multi-GPU CUDA Graph safe!
      auto& rk0 = *ranks_[0];
      auto& rk1 = *ranks_[1];
      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f32(rk0.d_p2p_f32, rank_bufs[0], rank_bufs[1], elems, rk0.stream);
      cudaEventRecord(rk0.ev_ar2, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar, 0);
      kern::launch_p2p_sum_to_buf_f32(rk1.d_p2p_f32, rank_bufs[1], rank_bufs[0], elems, rk1.stream);
      cudaEventRecord(rk1.ev_ar2, rk1.stream);

      cudaSetDevice(rk0.device);
      cudaStreamWaitEvent(rk0.stream, rk1.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[0], rk0.d_p2p_f32, bytes, cudaMemcpyDeviceToDevice, rk0.stream);

      cudaSetDevice(rk1.device);
      cudaStreamWaitEvent(rk1.stream, rk0.ev_ar2, 0);
      cudaMemcpyAsync(rank_bufs[1], rk1.d_p2p_f32, bytes, cudaMemcpyDeviceToDevice, rk1.stream);
    } else {
      auto& rk0 = *ranks_[0];
      cudaSetDevice(rk0.device);
      for (int r = 1; r < W; ++r) {
        cudaStreamWaitEvent(rk0.stream, ranks_[r]->ev_ar, 0);
        cudaMemcpyPeerAsync(rk0.d_p2p_f32, rk0.device, rank_bufs[r], ranks_[r]->device, bytes, rk0.stream);
        kern::launch_p2p_add_f32(rank_bufs[0], rk0.d_p2p_f32, elems, rk0.stream);
      }
      cudaEventRecord(rk0.ev_ar2, rk0.stream);
      for (int r = 1; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamWaitEvent(ranks_[r]->stream, rk0.ev_ar2, 0);
        cudaMemcpyPeerAsync(rank_bufs[r], ranks_[r]->device, rank_bufs[0], rk0.device, bytes, ranks_[r]->stream);
      }
    }
    return;
  }

  if (h_allreduce_buf_.size() < static_cast<size_t>(elems) * W) {
    h_allreduce_buf_.resize(static_cast<size_t>(elems) * W);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(h_allreduce_buf_.data() + static_cast<size_t>(r) * elems, rank_bufs[r],
                    static_cast<size_t>(elems) * sizeof(float), cudaMemcpyDeviceToHost, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
  for (int i = 0; i < elems; ++i) {
    float s = 0.0f;
    for (int r = 0; r < W; ++r) s += h_allreduce_buf_[static_cast<size_t>(r) * elems + i];
    h_allreduce_buf_[i] = s;
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaMemcpyAsync(rank_bufs[r], h_allreduce_buf_.data(), static_cast<size_t>(elems) * sizeof(float),
                    cudaMemcpyHostToDevice, ranks_[r]->stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    cudaStreamSynchronize(ranks_[r]->stream);
  }
}

bool Hy4Engine::forward(int slot,
                        const std::vector<int32_t>& tokens,
                        std::vector<float>* out_logits_host,
                        bool all_row_logits,
                        std::string* err_out) {
  if (!loaded_ || slot < 0 || slot >= max_slots_ || tokens.empty()) {
    if (err_out) *err_out = "hy4: invalid forward arguments";
    return false;
  }
  const int total_n = static_cast<int>(tokens.size());
  if (slot_positions_[slot] + total_n > max_ctx_) {
    if (err_out) *err_out = "hy4: context length exceeded";
    return false;
  }

  int offset = 0;
  while (offset < total_n) {
    const int chunk = std::min(max_batch_, total_n - offset);
    const bool is_last = (offset + chunk == total_n);
    const bool need_logits = is_last || all_row_logits;
    if (!forward_chunk(slot, tokens.data() + offset, chunk, slot_positions_[slot],
                       need_logits, all_row_logits && is_last, out_logits_host)) {
      if (err_out) *err_out = "hy4: forward_chunk failed";
      return false;
    }
    slot_positions_[slot] += chunk;
    offset += chunk;
  }
  if (total_n > 1 && !all_row_logits) stats_.prefill_tokens += total_n;
  else stats_.decode_tokens += total_n;
  return true;
}

bool Hy4Engine::forward_greedy(int slot,
                               const std::vector<int32_t>& tokens,
                               std::vector<int32_t>* out_argmax_ids,
                               bool all_row_logits,
                               std::string* err_out) {
  if (!loaded_ || slot < 0 || slot >= max_slots_ || tokens.empty() || !out_argmax_ids) {
    if (err_out) *err_out = "hy4: invalid forward_greedy arguments";
    return false;
  }
  const int total_n = static_cast<int>(tokens.size());
  if (slot_positions_[slot] + total_n > max_ctx_) {
    if (err_out) *err_out = "hy4: context length exceeded";
    return false;
  }
  int offset = 0;
  while (offset < total_n) {
    const int chunk = std::min(max_batch_, total_n - offset);
    const bool is_last = (offset + chunk == total_n);
    const bool need_logits = is_last || all_row_logits;
    if (!forward_chunk(slot, tokens.data() + offset, chunk, slot_positions_[slot],
                       need_logits, all_row_logits && is_last, nullptr,
                       is_last ? out_argmax_ids : nullptr)) {
      if (err_out) *err_out = "hy4: forward_chunk failed";
      return false;
    }
    slot_positions_[slot] += chunk;
    offset += chunk;
  }
  if (total_n > 1 && !all_row_logits) stats_.prefill_tokens += total_n;
  else stats_.decode_tokens += total_n;
  return true;
}

bool Hy4Engine::forward_verify_temp(int slot,
                                    const std::vector<int32_t>& tokens,
                                    const float* draft_logits_dev,
                                    const int32_t* draft_toks,
                                    int K,
                                    float temperature, float top_p, float min_p, int top_k,
                                    uint64_t seed, int32_t start_pos,
                                    int& out_n_acc, int32_t& out_bonus, bool& out_need_host_fallback,
                                    std::string* err_out) {
  out_n_acc = 0;
  out_bonus = -1;
  out_need_host_fallback = false;
  if (!loaded_ || slot < 0 || slot >= max_slots_ || tokens.empty() || K < 0 || K > 15 ||
      !ranks_[0]->sc_verify_pair || !ranks_[0]->sc_draft_toks) {
    if (err_out) *err_out = "hy4: invalid forward_verify_temp arguments";
    return false;
  }
  const int M = static_cast<int>(tokens.size());
  if (M > max_batch_ || slot_positions_[slot] + M > max_ctx_) {
    if (err_out) *err_out = "hy4: context length exceeded";
    return false;
  }
  if (!forward_chunk(slot, tokens.data(), M, slot_positions_[slot],
                     /*compute_logits=*/true, /*all_row_logits=*/(K > 0),
                     /*out_logits_host=*/nullptr, /*out_argmax_host=*/nullptr)) {
    if (err_out) *err_out = "hy4: forward_chunk failed";
    return false;
  }
  slot_positions_[slot] += M;
  stats_.decode_tokens += M;

  auto& rk0 = *ranks_[0];
  cudaSetDevice(rk0.device);
  if (K > 0 && draft_toks) {
    cudaMemcpyAsync(rk0.sc_draft_toks, draft_toks, static_cast<size_t>(K) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, rk0.stream);
  }
  kern::launch_verify_spec_temp_gpu(rk0.sc_logits, draft_logits_dev, rk0.sc_draft_toks,
                                    K, vocab_size_, temperature, top_p, min_p, top_k,
                                    seed, start_pos, rk0.sc_verify_pair, rk0.stream);
  int32_t h_pair[2] = {-1, -1};
  cudaMemcpyAsync(h_pair, rk0.sc_verify_pair, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, rk0.stream);
  cudaStreamSynchronize(rk0.stream);
  if (h_pair[0] < 0) {
    out_need_host_fallback = true;
    return true;
  }
  out_n_acc = h_pair[0];
  out_bonus = h_pair[1];
  return true;
}

void Hy4Engine::emit_model_body_gpu(int slot, int M, int idx_max_groups, bool use_pos_pool,
                                    int start_pos, bool compute_logits, bool all_row_logits,
                                    bool greedy_argmax, bool use_preloaded_eng4, int only_rank) {
  (void)use_pos_pool;
  (void)start_pos;
  (void)use_preloaded_eng4;
  const int W = static_cast<int>(ranks_.size());
  const int r_beg = (only_rank >= 0) ? only_rank : 0;
  const int r_end = (only_rank >= 0) ? (only_rank + 1) : W;
  const int D = hidden_size_;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  const float eps = Hy4Constants::kRmsEps;
  const int ar2_stride_f16 = 16 * D * 2;

  for (int r = r_beg; r < r_end; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);
    kern::launch_gather_emb_f16(rk.tok_emb_f16, rk.sc_tok_ids, rk.sc_emb, M, D, vocab_size_, rk.stream);
    kern::launch_ihc_broadcast(rk.sc_emb, rk.sc_h4, M, D, rk.stream);
  }

  std::vector<__half*> ar_f16(W);
  static const bool use_lamport_ar = []() {
    const char* s = std::getenv("VX_HY4_NO_LAMPORT");
    return !(s && s[0] == '1');
  }();

  auto emit_ar_f16_rmsnorm = [&](int elems, const float* norm_w_layer_ptr) {
    if (W <= 1) {
      auto& rk = *ranks_[0];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, norm_w_layer_ptr, M, D, eps, rk.stream);
      return;
    }
    if (only_rank >= 0 && W == 2) {
      auto& rk = *ranks_[only_rank];
      auto& peer = *ranks_[only_rank ^ 1];
      cudaSetDevice(rk.device);
      if (use_lamport_ar && (elems & 7) == 0) {
        kern::launch_nvlink_ar2_lamport_rmsnorm_f16(rk.sc_sub, static_cast<__half*>(peer.d_ar2_stage),
                                                    static_cast<__half*>(rk.d_ar2_stage),
                                                    rk.d_ar2_seq, norm_w_layer_ptr,
                                                    ar2_stride_f16, M, D, eps, rk.stream);
      } else {
        kern::launch_nvlink_ar2_f16(rk.sc_sub, static_cast<__half*>(peer.d_ar2_stage),
                                    static_cast<const __half*>(rk.d_ar2_stage),
                                    rk.d_ar2_seq, rk.d_ar2_flags, peer.d_ar2_flags,
                                    ar2_stride_f16, elems, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_sub, norm_w_layer_ptr, M, D, eps, rk.stream);
      }
      return;
    }
    for (int r = 0; r < W; ++r) ar_f16[r] = ranks_[r]->sc_sub;
    allreduce_f16_inplace(ar_f16, elems);
    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, norm_w_layer_ptr, M, D, eps, rk.stream);
    }
  };

  for (int l = 0; l < n_layers_; ++l) {
    const int e_idx = Hy4Constants::engram_layer_index(l);
    if (e_idx >= 0 && engram_.initialized && ranks_[0]->layers[l].has_engram) {
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_engram_lookup_norm(rk.sc_eng_raw_4[e_idx], lw.engram_lookup_norm, rk.sc_eng_valid,
                                        rk.sc_eng_r, M, rk.stream);
        dense_linear(lw.engram_kv, rk.sc_eng_r, rk.sc_eng_kv, M, rk.cc, rk.stream);
        kern::launch_engram_gate_delta(rk.sc_h4, rk.sc_eng_kv, lw.engram_kv_b, lw.engram_gate,
                                       lw.engram_pre_gamma, lw.engram_hc_scale, rk.sc_eng_valid,
                                       M, D, rk.stream);
      }
    }

    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      auto& kv = rk.slot_kv[slot][l];
      cudaSetDevice(rk.device);

      if (M == 1) {
        kern::launch_ihc_pre_rmsnorm_q8p(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                         lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
      } else {
        kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                     lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
        kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
      }
      if (M <= 16 && lw.wq_a.q8_i8 && lw.wkv_a_mqa.q8_i8 && lw.wqkv_gate.q8_i8 &&
          (!lw.has_indexer || lw.idx_k.q8_i8)) {
        kern::Q8PMultiTarget mt[4] = {
            {lw.wq_a.q8_i8, lw.wq_a.q8_s, rk.sc_qr, lw.wq_a.rows},
            {lw.wkv_a_mqa.q8_i8, lw.wkv_a_mqa.q8_s, rk.sc_kv_raw, lw.wkv_a_mqa.rows},
            {lw.wqkv_gate.q8_i8, lw.wqkv_gate.q8_s, rk.sc_gate, lw.wqkv_gate.rows},
            {lw.has_indexer ? lw.idx_k.q8_i8 : nullptr, lw.has_indexer ? lw.idx_k.q8_s : nullptr,
             rk.sc_idx_k, lw.has_indexer ? lw.idx_k.rows : 0},
        };
        kern::launch_linear_q8p_multi(rk.sc_x, mt, lw.has_indexer ? 4 : 3, M, D, rk.cc, rk.stream);
      } else {
        dense_linear_prequant(lw.wq_a, rk.sc_x, rk.sc_qr, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.wkv_a_mqa, rk.sc_x, rk.sc_kv_raw, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.wqkv_gate, rk.sc_x, rk.sc_gate, M, rk.cc, rk.stream);
        if (lw.has_indexer) {
          dense_linear_prequant(lw.idx_k, rk.sc_x, rk.sc_idx_k, M, rk.cc, rk.stream);
        }
      }

      if (M == 1) {
        kern::launch_rmsnorm_f16_inplace_q8p(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
      } else {
        kern::launch_rmsnorm_f16_inplace(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
        kern::launch_quant_act_q8p(rk.sc_qr, M, Hy4Constants::kQLoraRank, rk.stream);
      }
      if (M <= 16 && lw.has_indexer && lw.wq_b.q8_i8 && lw.idx_q_b.q8_i8) {
        kern::Q8PMultiTarget mt2[2] = {
            {lw.wq_b.q8_i8, lw.wq_b.q8_s, rk.sc_q, lw.wq_b.rows},
            {lw.idx_q_b.q8_i8, lw.idx_q_b.q8_s, rk.sc_idx_q, lw.idx_q_b.rows},
        };
        kern::launch_linear_q8p_multi(rk.sc_qr, mt2, 2, M, Hy4Constants::kQLoraRank, rk.cc, rk.stream);
      } else {
        dense_linear_prequant(lw.wq_b, rk.sc_qr, rk.sc_q, M, rk.cc, rk.stream);
        if (lw.has_indexer) {
          dense_linear_prequant(lw.idx_q_b, rk.sc_qr, rk.sc_idx_q, M, rk.cc, rk.stream);
        }
      }

      kern::launch_split_q_nope_pe(rk.sc_q, rk.sc_q_nope, rk.sc_q_pe, M, lw.h_local,
                                   Hy4Constants::kQkNopeDim, Hy4Constants::kQkRopeDim, rk.stream);
      const float theta = lw.is_swa ? Hy4Constants::kRopeThetaSwa : Hy4Constants::kRopeThetaDsa;
      kern::launch_rope_trailing64_f16(rk.sc_q_pe, rk.sc_pos, M, lw.h_local,
                                       Hy4Constants::kQkRopeDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_q_nope, lw.wk_b.q8_i8, lw.wk_b.q8_s,
                                    rk.sc_q_abs, M, lw.h_local, Hy4Constants::kKvLoraRank,
                                    Hy4Constants::kQkNopeDim, rk.cc, rk.stream);

      kern::launch_rmsnorm_kv_split(rk.sc_kv_raw, lw.attn_kv_a_norm, rk.sc_kv,
                                    M, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim, eps, rk.stream);
      kern::launch_rope_trailing64_f16(rk.sc_kv, rk.sc_pos, M, 1,
                                       Hy4Constants::kKvCacheDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_kv_cache_write(rk.sc_kv, kv.kv_cache, rk.sc_pos, M, Hy4Constants::kKvCacheDim,
                                  lw.is_swa ? swa_ring_cap_ : 0, rk.stream);

      if (lw.has_indexer) {
        kern::launch_rope_trailing64_f16(rk.sc_idx_q, rk.sc_pos, M, Hy4Constants::kIdxHeads,
                                         Hy4Constants::kIdxDim, Hy4Constants::kIdxRopeDim,
                                         Hy4Constants::kRopeThetaDsa, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_idx_k, lw.idx_k_norm, M, Hy4Constants::kIdxDim, eps, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_v, rk.sc_idx_iv, M, 128, 128, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_g, rk.sc_idx_ig, M, 128, 128, rk.stream);
        kern::launch_scatter_idx_iv_ig(rk.sc_idx_iv, rk.sc_idx_ig, kv.idx_iv_ring, kv.idx_ig_ring,
                                       rk.sc_pos, M, 0, rk.stream);
        kern::launch_indexer_pool_groups_from_pos(kv.idx_iv_ring, kv.idx_ig_ring, lw.idx_comp_ape, lw.idx_comp_norm,
                                                  kv.idx_pooled_k, rk.sc_pos, M, 0,
                                                  eps, Hy4Constants::kRopeThetaDsa, rk.stream);
        kern::launch_linear_f32(rk.sc_x, lw.idx_proj, rk.sc_idx_w, M, Hy4Constants::kIdxHeads, D, rk.stream);
        kern::launch_scale_f32(rk.sc_idx_w, 1.0f / std::sqrt(2048.0f), M * Hy4Constants::kIdxHeads, rk.stream);
        kern::launch_indexer_score_topk(rk.sc_idx_q, rk.sc_idx_w, kv.idx_pooled_k, rk.sc_pos,
                                        rk.sc_idx_scores, idx_max_groups,
                                        rk.sc_sel_groups, rk.sc_n_sel, M, rk.stream);
        if (r == 0 && kv.last_sel_groups) {
          cudaMemcpyAsync(kv.last_sel_groups,
                          rk.sc_sel_groups + static_cast<size_t>(M - 1) * Hy4Constants::kIdxPriorGroupTopK,
                          Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk.stream);
          if (all_row_logits) {
            const auto& dc = dfly_.config();
            for (int di = 0; di < 5; ++di) {
              if (dc.target_kv_layers[di] == l && verify_sel_groups_[di]) {
                cudaMemcpyAsync(verify_sel_groups_[di], rk.sc_sel_groups,
                                static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, rk.stream);
              }
            }
          }
        }
      }

      kern::launch_absorbed_mla_attn(rk.sc_q_abs, rk.sc_q_pe, kv.kv_cache, lw.attn_sinks,
                                     rk.sc_pos,
                                     lw.has_indexer ? rk.sc_sel_groups : nullptr,
                                     lw.has_indexer ? rk.sc_n_sel : nullptr,
                                     rk.sc_o_lat, M <= 8 ? rk.sc_split_attn : nullptr,
                                     M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim,
                                     Hy4Constants::kAttnScale, lw.is_swa, Hy4Constants::kSwaWindow,
                                     lw.is_swa ? swa_ring_cap_ : 0, rk.device, rk.cc, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_o_lat, lw.wv_b.q8_i8, lw.wv_b.q8_s,
                                    rk.sc_o, M, lw.h_local, Hy4Constants::kVHeadDim,
                                    Hy4Constants::kKvLoraRank, rk.cc, rk.stream);
      kern::launch_apply_sigmoid_gate_f16(rk.sc_o, rk.sc_gate, M * lw.h_local * Hy4Constants::kVHeadDim, rk.stream);
      dense_linear(lw.wo, rk.sc_o, rk.sc_sub, M, rk.cc, rk.stream);
    }

    if (only_rank >= 0) {
      emit_ar_f16_rmsnorm(M * D, ranks_[only_rank]->layers[l].attn_post_norm);
    } else {
      for (int r = 0; r < W; ++r) ar_f16[r] = ranks_[r]->sc_sub;
      allreduce_f16_inplace(ar_f16, M * D);
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        kern::launch_rmsnorm_f16_inplace(rk.sc_sub, rk.layers[l].attn_post_norm, M, D, eps, rk.stream);
      }
    }
    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
      if (M == 1) {
        kern::launch_ihc_pre_rmsnorm_q8p(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                         lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
      } else {
        kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                     lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
      }
    }

    if (ranks_[0]->layers[l].is_dense_mlp) {
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        if (M != 1) kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        if (M <= 16 && lw.dense_gate.q8_i8 && lw.dense_up.q8_i8) {
          kern::Q8PMultiTarget mt[2] = {
              {lw.dense_gate.q8_i8, lw.dense_gate.q8_s, rk.sc_ffn_g, lw.dense_gate.rows},
              {lw.dense_up.q8_i8, lw.dense_up.q8_s, rk.sc_ffn_u, lw.dense_up.rows},
          };
          kern::launch_linear_q8p_multi(rk.sc_x, mt, 2, M, D, rk.cc, rk.stream);
        } else {
          dense_linear_prequant(lw.dense_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
          dense_linear_prequant(lw.dense_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        }
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.dense_down, rk.sc_ffn_g, rk.sc_sub, M, rk.cc, rk.stream);
      }
    } else {
      // Exact Linearity Fusion: routed_up(lat0+lat1) + (shexp0+shexp1) == (routed_up(lat0)+shexp0) + (routed_up(lat1)+shexp1)
      // Eliminates ALL 41 allreduce_f32 calls (-33% NVLink barriers!) with zero extra memory!
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        if (M != 1) kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        if (M <= 16 && lw.routed_down.q8_i8 && lw.shexp_gate.q8_i8 && lw.shexp_up.q8_i8) {
          kern::Q8PMultiTarget mt[3] = {
              {lw.routed_down.q8_i8, lw.routed_down.q8_s, rk.sc_lat_in, lw.routed_down.rows},
              {lw.shexp_gate.q8_i8, lw.shexp_gate.q8_s, rk.sc_ffn_g, lw.shexp_gate.rows},
              {lw.shexp_up.q8_i8, lw.shexp_up.q8_s, rk.sc_ffn_u, lw.shexp_up.rows},
          };
          kern::launch_linear_q8p_multi(rk.sc_x, mt, 3, M, D, rk.cc, rk.stream);
        } else {
          dense_linear_prequant(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
          dense_linear_prequant(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
          dense_linear_prequant(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        }
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
        if (M > 16) {
          cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        }
        kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                M, Hy4Constants::kNumExperts, D, rk.stream);
        kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                       rk.sc_topk_idx, rk.sc_topk_w,
                                       M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                       Hy4Constants::kRoutedScale, true, rk.stream);
        if (lw.exp_cnt > 0 && lw.exp_slab_base) {
          kern::launch_hy4_vtq_moe_grouped(rk.sc_lat_in, rk.sc_topk_idx, rk.sc_topk_w,
                                           M, Hy4Constants::kTopK,
                                           lw.exp_slab_base, lw.exp_e0, lw.exp_cnt,
                                           lw.exp_slab_bytes, lw.exp_type,
                                           rk.sc_lat_out, rk.sc_exp_mid,
                                           rk.sc_lat_act128, rk.sc_mid_act128,
                                           rk.sc_exp_counts, rk.sc_exp_offsets,
                                           rk.sc_exp_toks, rk.sc_exp_wts,
                                           lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
        } else if (M <= 16) {
          cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        }
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
      }
    }

    if (only_rank >= 0) {
      emit_ar_f16_rmsnorm(M * D, ranks_[only_rank]->layers[l].ffn_post_norm);
    } else {
      for (int r = 0; r < W; ++r) ar_f16[r] = ranks_[r]->sc_sub;
      allreduce_f16_inplace(ar_f16, M * D);
      for (int r = r_beg; r < r_end; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        kern::launch_rmsnorm_f16_inplace(rk.sc_sub, rk.layers[l].ffn_post_norm, M, D, eps, rk.stream);
      }
    }
    for (int r = r_beg; r < r_end; ++r) {
      auto& rk = *ranks_[r];
      cudaSetDevice(rk.device);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
    }
  }

  const bool tp2_lm = (compute_logits && greedy_argmax && W == 2 && only_rank >= 0 &&
                       ranks_[1]->output_bf16 != nullptr && ranks_[1]->output_v_rows > 0 &&
                       ranks_[0]->sc_argmax_vals != nullptr && ranks_[1]->sc_argmax_vals != nullptr);
  if (tp2_lm) {
    auto& rk = *ranks_[only_rank];
    cudaSetDevice(rk.device);
    kern::launch_ihc_final_head(rk.sc_h4, rk.hc_head_fn, rk.hc_head_base, rk.hc_head_scale,
                                rk.output_norm, rk.sc_final_h, rk.sc_pre, M, D, eps, rk.stream);
    if (only_rank == 0) {
      cudaMemcpyAsync(last_h_t_dev_, rk.sc_final_h + static_cast<size_t>(M - 1) * D,
                      D * sizeof(__half), cudaMemcpyDeviceToDevice, rk.stream);
    }
    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk.sc_final_h : (rk.sc_final_h + static_cast<size_t>(M - 1) * D);
    const int v_rows = (only_rank == 0) ? ranks_[1]->output_v_offset : rk.output_v_rows;
    const int v_off = (only_rank == 0) ? 0 : rk.output_v_offset;
    kern::launch_linear_bf16_to_f32(h_in, rk.output_bf16, rk.sc_logits, n_out, v_rows, D, rk.stream);
    kern::launch_argmax_rows_val_idx_f32(rk.sc_logits, rk.sc_argmax_vals, rk.sc_argmax_ids,
                                         n_out, v_rows, v_off, rk.stream);
  } else if (compute_logits && (only_rank < 0 || only_rank == 0)) {
    auto& rk0 = *ranks_[0];
    cudaSetDevice(rk0.device);
    kern::launch_ihc_final_head(rk0.sc_h4, rk0.hc_head_fn, rk0.hc_head_base, rk0.hc_head_scale,
                                rk0.output_norm, rk0.sc_final_h, rk0.sc_pre, M, D, eps, rk0.stream);
    cudaMemcpyAsync(last_h_t_dev_, rk0.sc_final_h + static_cast<size_t>(M - 1) * D,
                    D * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);
    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk0.sc_final_h : (rk0.sc_final_h + static_cast<size_t>(M - 1) * D);
    kern::launch_linear_bf16_to_f32(h_in, rk0.output_bf16, rk0.sc_logits, n_out, vocab_size_, D, rk0.stream);
    if (greedy_argmax) {
      kern::launch_argmax_rows_f32(rk0.sc_logits, rk0.sc_argmax_ids, n_out, vocab_size_, rk0.stream);
    }
  }
}

bool Hy4Engine::forward_chunk(int slot, const int32_t* toks, int M, int start_pos,
                              bool compute_logits, bool all_row_logits, std::vector<float>* out_logits_host,
                              std::vector<int32_t>* out_argmax_host) {
  const int W = static_cast<int>(ranks_.size());
  const int D = hidden_size_;
  const int lat = Hy4Constants::kMoeLatentDim;
  const int eff = Hy4Constants::kExpertFf;
  const float eps = Hy4Constants::kRmsEps;
  const bool use_gpu_emb = (ranks_[0]->tok_emb_f16 != nullptr);

  // Full-model Single-GPU & Multi-GPU (NVLink P2P) CUDA Graph fast path for M <= 16 decode/verify!
  const bool can_graph = cuda_graphs_enabled_ && all_experts_vtq_resident_ && use_gpu_emb &&
                         (M <= 16) && (W == 1 || (W == 2 && p2p_enabled_)) &&
                         (ranks_[0]->sc_eng_raw_4[0] != nullptr);
  if (can_graph) {
    for (int m = 0; m < M; ++m) h_pos_[m] = start_pos + m;
    if (engram_.initialized) {
      float* valid_dst = h_eng_valid_pinned_ ? h_eng_valid_pinned_ : h_eng_valid_.data();
      engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                  h_eng_ids_.data(), valid_dst, /*preview_only=*/false);
      for (int ei = 0; ei < Hy4Constants::kNumEngramLayers; ++ei) {
        float* dst_b = h_eng_raw_pinned_[ei] ? h_eng_raw_pinned_[ei] : h_eng_raw_.data();
        engram_.gather_dequant_f32(ei, h_eng_ids_.data(), M, dst_b);
        for (int r = 0; r < W; ++r) {
          cudaSetDevice(ranks_[r]->device);
          cudaMemcpyAsync(ranks_[r]->sc_eng_raw_4[ei], dst_b,
                          static_cast<size_t>(M) * Hy4Constants::kEngramRowDim * sizeof(float),
                          cudaMemcpyHostToDevice, ranks_[r]->stream);
        }
      }
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaMemcpyAsync(ranks_[r]->sc_eng_valid, valid_dst, M * sizeof(float),
                        cudaMemcpyHostToDevice, ranks_[r]->stream);
      }
    }
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      cudaSetDevice(rk.device);
      cudaMemcpyAsync(rk.sc_pos, h_pos_.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
      cudaMemcpyAsync(rk.sc_tok_ids, toks, M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
    }
    static const bool no_ar2 = []() {
      const char* s = std::getenv("VX_HY4_NO_NVLINK_AR2");
      return (s && s[0] == '1');
    }();
    const bool use_dual_native = (W == 2 && p2p_enabled_ && !no_ar2 &&
                                  ranks_[0]->d_ar2_stage != nullptr && ranks_[1]->d_ar2_stage != nullptr);
    if (W == 2 && !use_dual_native) {
      cudaSetDevice(ranks_[1]->device);
      cudaEventRecord(ranks_[1]->ev_pre, ranks_[1]->stream);
      cudaSetDevice(ranks_[0]->device);
      cudaStreamWaitEvent(ranks_[0]->stream, ranks_[1]->ev_pre, 0);
    }

    const int max_groups = (max_ctx_ + 3) / 4;
    const int need_groups = (start_pos + M) / 4 + 1;
    int idx_bucket = 256;
    while (idx_bucket < need_groups && idx_bucket < max_groups) idx_bucket <<= 1;
    if (idx_bucket > max_groups) idx_bucket = max_groups;

    const bool greedy = (out_argmax_host != nullptr);
    const GraphKey key{slot, M, idx_bucket, compute_logits, all_row_logits, greedy};
    auto it = graph_cache_.find(key);
    GraphExecPair gep = (it != graph_cache_.end()) ? it->second : GraphExecPair{};

    if (!gep.exec[0]) {
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaStreamSynchronize(ranks_[r]->stream);
      }
      cudaError_t cap_err = cudaSuccess;
      if (use_dual_native) {
        // Capture 2 INDEPENDENT native single-GPU CUDA graphs (ZERO cross-GPU event skew, pure NVLink AR2 sync!)
        bool ok_both = true;
        for (int r = 0; r < 2; ++r) {
          auto& rk = *ranks_[r];
          cudaSetDevice(rk.device);
          cap_err = cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeRelaxed);
          if (cap_err != cudaSuccess) { ok_both = false; break; }
          emit_model_body_gpu(slot, M, idx_bucket, true, start_pos, compute_logits, all_row_logits, greedy, true, r);
          cudaSetDevice(rk.device);
          cudaGraph_t g = nullptr;
          cap_err = cudaStreamEndCapture(rk.stream, &g);
          if (cap_err == cudaSuccess && g != nullptr) {
            cap_err = cudaGraphInstantiate(&gep.exec[r], g, 0);
            (void)cudaGraphDestroy(g);
          }
          if (cap_err != cudaSuccess || !gep.exec[r]) { ok_both = false; break; }
        }
        if (ok_both) {
          gep.dual = true;
          graph_cache_[key] = gep;
        } else {
          for (int r = 0; r < 2; ++r) {
            if (gep.exec[r]) {
              cudaSetDevice(ranks_[r]->device);
              (void)cudaGraphExecDestroy(gep.exec[r]);
              gep.exec[r] = nullptr;
            }
          }
        }
      } else {
        auto& rk0 = *ranks_[0];
        cudaSetDevice(rk0.device);
        cap_err = cudaStreamBeginCapture(rk0.stream, cudaStreamCaptureModeRelaxed);
        if (cap_err == cudaSuccess) {
          if (W == 2) {
            cudaEventRecord(rk0.ev_fork, rk0.stream);
            cudaSetDevice(ranks_[1]->device);
            cudaStreamWaitEvent(ranks_[1]->stream, rk0.ev_fork, 0);
          }
          emit_model_body_gpu(slot, M, idx_bucket, true, start_pos, compute_logits, all_row_logits, greedy, true, -1);
          if (W == 2) {
            cudaSetDevice(ranks_[1]->device);
            cudaEventRecord(ranks_[1]->ev_join, ranks_[1]->stream);
            cudaSetDevice(rk0.device);
            cudaStreamWaitEvent(rk0.stream, ranks_[1]->ev_join, 0);
          }
          cudaSetDevice(rk0.device);
          cudaGraph_t g = nullptr;
          cap_err = cudaStreamEndCapture(rk0.stream, &g);
          if (cap_err == cudaSuccess && g != nullptr) {
            cap_err = cudaGraphInstantiate(&gep.exec[0], g, 0);
            (void)cudaGraphDestroy(g);
            if (cap_err == cudaSuccess && gep.exec[0] != nullptr) {
              gep.dual = false;
              graph_cache_[key] = gep;
            } else {
              gep.exec[0] = nullptr;
            }
          }
        }
      }
      if (!gep.exec[0]) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[hy4] CUDA Graph capture unavailable (%s); falling back to eager\n",
                     cudaGetErrorString(cap_err));
        cuda_graphs_enabled_ = false;
        emit_model_body_gpu(slot, M, idx_bucket, true, start_pos, compute_logits, all_row_logits, greedy, true, -1);
      }
    }

    auto& rk0 = *ranks_[0];
    if (gep.exec[0]) {
      if (gep.dual && W == 2) {
        // Launch BOTH independent native graphs immediately -> hardware NVLink rendezvous with zero skew!
        cudaSetDevice(rk0.device);
        cudaGraphLaunch(gep.exec[0], rk0.stream);
        cudaSetDevice(ranks_[1]->device);
        cudaGraphLaunch(gep.exec[1], ranks_[1]->stream);
        cudaSetDevice(rk0.device);
      } else {
        cudaSetDevice(rk0.device);
        cudaGraphLaunch(gep.exec[0], rk0.stream);
      }
    }

    // Keep host-side DSA indexer metadata in sync for DFly2.1 & rollback_slot
    const int new_g_end = (start_pos + M) / 4;
    const int new_last_sel = std::min((start_pos + M - 1) / 4, Hy4Constants::kIdxPriorGroupTopK);
    for (int r = 0; r < W; ++r) {
      for (int l = 0; l < n_layers_; ++l) {
        if (ranks_[r]->layers[l].has_indexer) {
          auto& kv = ranks_[r]->slot_kv[slot][l];
          if (new_g_end > kv.pooled_groups) kv.pooled_groups = new_g_end;
          if (r == 0 && kv.last_sel_groups) kv.last_n_sel = new_last_sel;
        }
      }
    }

    const bool tp2_lm_merge = (compute_logits && out_argmax_host && gep.dual && W == 2 &&
                               ranks_[1]->output_bf16 != nullptr && ranks_[1]->output_v_rows > 0 &&
                               rk0.sc_argmax_vals != nullptr && ranks_[1]->sc_argmax_vals != nullptr);
    float h_v0[16] = {}, h_v1[16] = {};
    int32_t h_i0[16] = {}, h_i1[16] = {};
    if (compute_logits) {
      const int n_out = all_row_logits ? M : 1;
      if (tp2_lm_merge) {
        cudaSetDevice(rk0.device);
        cudaMemcpyAsync(h_v0, rk0.sc_argmax_vals, static_cast<size_t>(n_out) * sizeof(float),
                        cudaMemcpyDeviceToHost, rk0.stream);
        cudaMemcpyAsync(h_i0, rk0.sc_argmax_ids, static_cast<size_t>(n_out) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, rk0.stream);
        auto& rk1 = *ranks_[1];
        cudaSetDevice(rk1.device);
        cudaMemcpyAsync(h_v1, rk1.sc_argmax_vals, static_cast<size_t>(n_out) * sizeof(float),
                        cudaMemcpyDeviceToHost, rk1.stream);
        cudaMemcpyAsync(h_i1, rk1.sc_argmax_ids, static_cast<size_t>(n_out) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, rk1.stream);
        cudaSetDevice(rk0.device);
      } else if (out_argmax_host) {
        out_argmax_host->resize(static_cast<size_t>(n_out));
        cudaMemcpyAsync(out_argmax_host->data(), rk0.sc_argmax_ids,
                        static_cast<size_t>(n_out) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, rk0.stream);
      } else if (out_logits_host) {
        out_logits_host->resize(static_cast<size_t>(n_out) * vocab_size_);
        cudaMemcpyAsync(out_logits_host->data(), rk0.sc_logits,
                        static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                        cudaMemcpyDeviceToHost, rk0.stream);
      }
    }
    cudaStreamSynchronize(rk0.stream);
    if (gep.dual && W == 2) {
      cudaSetDevice(ranks_[1]->device);
      cudaStreamSynchronize(ranks_[1]->stream);
      cudaSetDevice(rk0.device);
    }
    if (tp2_lm_merge) {
      const int n_out = all_row_logits ? M : 1;
      out_argmax_host->resize(static_cast<size_t>(n_out));
      for (int m = 0; m < n_out; ++m) {
        (*out_argmax_host)[m] = (h_v1[m] > h_v0[m]) ? h_i1[m] : h_i0[m];
      }
    }
    const cudaError_t cerr = cudaGetLastError();
    if (cerr != cudaSuccess) {
      std::fprintf(stderr, "[hy4] CUDA Graph error: %s\n", cudaGetErrorString(cerr));
      return false;
    }
    return true;
  }

  // 1) Positions + GPU-resident FP16 embedding gather (or host fallback) & broadcast to 4 iHC streams!
  for (int m = 0; m < M; ++m) h_pos_[m] = start_pos + m;
  if (!use_gpu_emb) {
    for (int m = 0; m < M; ++m) {
      fetch_token_emb_f16(toks[m], h_emb_stage_.data() + static_cast<size_t>(m) * D);
    }
  }
  for (int r = 0; r < W; ++r) {
    auto& rk = *ranks_[r];
    cudaSetDevice(rk.device);
    cudaMemcpyAsync(rk.sc_pos, h_pos_.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
    if (use_gpu_emb && rk.tok_emb_f16) {
      cudaMemcpyAsync(rk.sc_tok_ids, toks, M * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
      kern::launch_gather_emb_f16(rk.tok_emb_f16, rk.sc_tok_ids, rk.sc_emb, M, D, vocab_size_, rk.stream);
    } else {
      cudaMemcpyAsync(rk.sc_emb, h_emb_stage_.data(), static_cast<size_t>(M) * D * sizeof(__half),
                      cudaMemcpyHostToDevice, rk.stream);
    }
    kern::launch_ihc_broadcast(rk.sc_emb, rk.sc_h4, M, D, rk.stream);
  }

  // 2) 42 Transformer Layers (Engram CPU hash+4-layer gather is overlapped with GPU Layer 0!)
  std::vector<__half*> ar_f16(W);
  std::vector<float*> ar_f32(W);
  bool engram_gathered = false;

  for (int l = 0; l < n_layers_; ++l) {
    // 2A) 0-VRAM Engram (layers 1, 11, 21, 31 — runs BEFORE hc_attn.pre!)
    const int e_idx = Hy4Constants::engram_layer_index(l);
    if (e_idx >= 0 && engram_.initialized && ranks_[0]->layers[l].has_engram) {
      const float* raw_src = nullptr;
      if (engram_gathered && h_eng_raw_pinned_[e_idx]) {
        raw_src = h_eng_raw_pinned_[e_idx];
      } else {
        if (!engram_gathered) {
          float* valid_dst = h_eng_valid_pinned_ ? h_eng_valid_pinned_ : h_eng_valid_.data();
          engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                      h_eng_ids_.data(), valid_dst, /*preview_only=*/false);
          for (int r = 0; r < W; ++r) {
            cudaSetDevice(ranks_[r]->device);
            cudaMemcpyAsync(ranks_[r]->sc_eng_valid, valid_dst, M * sizeof(float),
                            cudaMemcpyHostToDevice, ranks_[r]->stream);
          }
          engram_gathered = true;
        }
        float* dst_buf = h_eng_raw_pinned_[e_idx] ? h_eng_raw_pinned_[e_idx] : h_eng_raw_.data();
        engram_.gather_dequant_f32(e_idx, h_eng_ids_.data(), M, dst_buf);
        raw_src = dst_buf;
      }
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        cudaMemcpyAsync(rk.sc_eng_raw, raw_src,
                        static_cast<size_t>(M) * Hy4Constants::kEngramRowDim * sizeof(float),
                        cudaMemcpyHostToDevice, rk.stream);
        kern::launch_engram_lookup_norm(rk.sc_eng_raw, lw.engram_lookup_norm, rk.sc_eng_valid,
                                        rk.sc_eng_r, M, rk.stream);
        dense_linear(lw.engram_kv, rk.sc_eng_r, rk.sc_eng_kv, M, rk.cc, rk.stream);
        kern::launch_engram_gate_delta(rk.sc_h4, rk.sc_eng_kv, lw.engram_kv_b, lw.engram_gate,
                                       lw.engram_pre_gamma, lw.engram_hc_scale, rk.sc_eng_valid,
                                       M, D, rk.stream);
      }
    }

    // 2B) iHC Attn Pre + RMSNorm + Hybrid Gated-MLA + Compressed Indexer
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      auto& kv = rk.slot_kv[slot][l];
      cudaSetDevice(rk.device);

      kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale,
                                   lw.attn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);

      // Share ONE sc_x quantization across wq_a, wkv_a_mqa, wqkv_gate, and idx_k (saves 3 quants/layer!)
      kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
      dense_linear_prequant(lw.wq_a, rk.sc_x, rk.sc_qr, M, rk.cc, rk.stream);
      dense_linear_prequant(lw.wkv_a_mqa, rk.sc_x, rk.sc_kv_raw, M, rk.cc, rk.stream);
      dense_linear_prequant(lw.wqkv_gate, rk.sc_x, rk.sc_gate, M, rk.cc, rk.stream);
      if (lw.has_indexer) {
        dense_linear_prequant(lw.idx_k, rk.sc_x, rk.sc_idx_k, M, rk.cc, rk.stream);
      }

      kern::launch_rmsnorm_f16_inplace(rk.sc_qr, lw.attn_q_a_norm, M, Hy4Constants::kQLoraRank, eps, rk.stream);
      kern::launch_quant_act_q8p(rk.sc_qr, M, Hy4Constants::kQLoraRank, rk.stream);
      dense_linear_prequant(lw.wq_b, rk.sc_qr, rk.sc_q, M, rk.cc, rk.stream);
      if (lw.has_indexer) {
        dense_linear_prequant(lw.idx_q_b, rk.sc_qr, rk.sc_idx_q, M, rk.cc, rk.stream);
      }

      kern::launch_split_q_nope_pe(rk.sc_q, rk.sc_q_nope, rk.sc_q_pe, M, lw.h_local,
                                   Hy4Constants::kQkNopeDim, Hy4Constants::kQkRopeDim, rk.stream);
      const float theta = lw.is_swa ? Hy4Constants::kRopeThetaSwa : Hy4Constants::kRopeThetaDsa;
      kern::launch_rope_trailing64_f16(rk.sc_q_pe, rk.sc_pos, M, lw.h_local,
                                       Hy4Constants::kQkRopeDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_batched_head_q8p(rk.sc_q_nope, lw.wk_b.q8_i8, lw.wk_b.q8_s,
                                    rk.sc_q_abs, M, lw.h_local, Hy4Constants::kKvLoraRank,
                                    Hy4Constants::kQkNopeDim, rk.cc, rk.stream);

      // Compressed KV path (576 = 512 latent + 64 RoPE)
      kern::launch_rmsnorm_kv_split(rk.sc_kv_raw, lw.attn_kv_a_norm, rk.sc_kv,
                                    M, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim, eps, rk.stream);
      kern::launch_rope_trailing64_f16(rk.sc_kv, rk.sc_pos, M, 1,
                                       Hy4Constants::kKvCacheDim, Hy4Constants::kQkRopeDim, theta, rk.stream);
      kern::launch_kv_cache_write(rk.sc_kv, kv.kv_cache, rk.sc_pos, M, Hy4Constants::kKvCacheDim,
                                  lw.is_swa ? swa_ring_cap_ : 0, rk.stream);

      // Compressed DSA Indexer (12 DSA layers)
      if (lw.has_indexer) {
        kern::launch_rope_trailing64_f16(rk.sc_idx_q, rk.sc_pos, M, Hy4Constants::kIdxHeads,
                                         Hy4Constants::kIdxDim, Hy4Constants::kIdxRopeDim,
                                         Hy4Constants::kRopeThetaDsa, rk.stream);
        kern::launch_rmsnorm_f16_inplace(rk.sc_idx_k, lw.idx_k_norm, M, Hy4Constants::kIdxDim, eps, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_v, rk.sc_idx_iv, M, 128, 128, rk.stream);
        kern::launch_linear_f32(rk.sc_idx_k, lw.idx_comp_g, rk.sc_idx_ig, M, 128, 128, rk.stream);
        kern::launch_scatter_idx_iv_ig(rk.sc_idx_iv, rk.sc_idx_ig, kv.idx_iv_ring, kv.idx_ig_ring,
                                       rk.sc_pos, M, 0, rk.stream);
        const int g_end = (start_pos + M) / 4;
        if (g_end > kv.pooled_groups) {
          kern::launch_indexer_pool_groups(kv.idx_iv_ring, kv.idx_ig_ring, lw.idx_comp_ape, lw.idx_comp_norm,
                                           kv.idx_pooled_k, kv.pooled_groups, g_end, 0,
                                           eps, Hy4Constants::kRopeThetaDsa, rk.stream);
          kv.pooled_groups = g_end;
        }
        kern::launch_linear_f32(rk.sc_x, lw.idx_proj, rk.sc_idx_w, M, Hy4Constants::kIdxHeads, D, rk.stream);
        kern::launch_scale_f32(rk.sc_idx_w, 1.0f / std::sqrt(2048.0f), M * Hy4Constants::kIdxHeads, rk.stream);
        kern::launch_indexer_score_topk(rk.sc_idx_q, rk.sc_idx_w, kv.idx_pooled_k, rk.sc_pos,
                                        rk.sc_idx_scores, kv.pooled_groups,
                                        rk.sc_sel_groups, rk.sc_n_sel, M, rk.stream);
        if (r == 0 && kv.last_sel_groups) {
          cudaMemcpyAsync(kv.last_sel_groups,
                          rk.sc_sel_groups + static_cast<size_t>(M - 1) * Hy4Constants::kIdxPriorGroupTopK,
                          Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, rk.stream);
          kv.last_n_sel = std::min((start_pos + M - 1) / 4, Hy4Constants::kIdxPriorGroupTopK);
          if (all_row_logits) {
            const auto& dc = dfly_.config();
            for (int di = 0; di < 5; ++di) {
              if (dc.target_kv_layers[di] == l && verify_sel_groups_[di]) {
                cudaMemcpyAsync(verify_sel_groups_[di], rk.sc_sel_groups,
                                static_cast<size_t>(M) * Hy4Constants::kIdxPriorGroupTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, rk.stream);
              }
            }
          }
        }
      }

      // Absorbed Split-K FlashMLA + Raw-Logit Learnable Sink (Ada L2 pinning on SWA!)
      kern::launch_absorbed_mla_attn(rk.sc_q_abs, rk.sc_q_pe, kv.kv_cache, lw.attn_sinks,
                                     rk.sc_pos,
                                     lw.has_indexer ? rk.sc_sel_groups : nullptr,
                                     lw.has_indexer ? rk.sc_n_sel : nullptr,
                                     rk.sc_o_lat, M <= 8 ? rk.sc_split_attn : nullptr,
                                     M, lw.h_local, Hy4Constants::kKvLoraRank, Hy4Constants::kQkRopeDim,
                                     Hy4Constants::kAttnScale, lw.is_swa, Hy4Constants::kSwaWindow,
                                     lw.is_swa ? swa_ring_cap_ : 0, rk.device, rk.cc, rk.stream);

      // Expand V + Elementwise Sigmoid Gate + O_proj (TP partial)
      kern::launch_batched_head_q8p(rk.sc_o_lat, lw.wv_b.q8_i8, lw.wv_b.q8_s,
                                    rk.sc_o, M, lw.h_local, Hy4Constants::kVHeadDim,
                                    Hy4Constants::kKvLoraRank, rk.cc, rk.stream);
      kern::launch_apply_sigmoid_gate_f16(rk.sc_o, rk.sc_gate, M * lw.h_local * Hy4Constants::kVHeadDim, rk.stream);
      dense_linear(lw.wo, rk.sc_o, rk.sc_sub, M, rk.cc, rk.stream);
      ar_f16[r] = rk.sc_sub;
    }

    // AllReduce attention partial across TP ranks -> Sandwich post_attention_norm + vec4 iHC post add
    allreduce_f16_inplace(ar_f16, M * D);
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, lw.attn_post_norm, M, D, eps, rk.stream);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
    }

    // 2C) iHC FFN Pre + RMSNorm + L0 Dense SwiGLU OR L1..L41 LatentMoE + Shared Expert
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_ihc_pre_rmsnorm(rk.sc_h4, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale,
                                   lw.ffn_norm, rk.sc_x, rk.sc_post, rk.sc_pre, M, D, eps, rk.stream);
    }

    if (ranks_[0]->layers[l].is_dense_mlp) {
      // L0 Dense SwiGLU (13824, UNCLAMPED!)
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        dense_linear_prequant(lw.dense_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.dense_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.dense_down, rk.sc_ffn_g, rk.sc_sub, M, rk.cc, rk.stream);
        ar_f16[r] = rk.sc_sub;
      }
      allreduce_f16_inplace(ar_f16, M * D);
    } else if (all_experts_vtq_resident_) {
      // FAST PATH: 100% GPU-resident VTQ experts -> ZERO host sync, ZERO router D2H, shared sc_x quant!
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_quant_act_q8p(rk.sc_x, M, D, rk.stream);
        dense_linear_prequant(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear_prequant(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
        cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                M, Hy4Constants::kNumExperts, D, rk.stream);
        kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                       rk.sc_topk_idx, rk.sc_topk_w,
                                       M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                       Hy4Constants::kRoutedScale, true, rk.stream);
        if (lw.exp_cnt > 0 && lw.exp_slab_base) {
          kern::launch_hy4_vtq_moe_grouped(rk.sc_lat_in, rk.sc_topk_idx, rk.sc_topk_w,
                                           M, Hy4Constants::kTopK,
                                           lw.exp_slab_base, lw.exp_e0, lw.exp_cnt,
                                           lw.exp_slab_bytes, lw.exp_type,
                                           rk.sc_lat_out, rk.sc_exp_mid,
                                           rk.sc_lat_act128, rk.sc_mid_act128,
                                           rk.sc_exp_counts, rk.sc_exp_offsets,
                                           rk.sc_exp_toks, rk.sc_exp_wts,
                                           lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
        }
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
        ar_f16[r] = rk.sc_sub;
      }
      allreduce_f16_inplace(ar_f16, M * D);
    } else {
      // L1..L41 LatentMoE (3072->1536->512E Top-16 clamped 10.0->1536->3072) + Unclamped Shared Expert!
      // Step 1: Router on rank 0 + Latent down projection + Shared expert TP slice on all ranks!
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        dense_linear(lw.routed_down, rk.sc_x, rk.sc_lat_in, M, rk.cc, rk.stream);
        cudaMemsetAsync(rk.sc_lat_out, 0, static_cast<size_t>(M) * lat * sizeof(float), rk.stream);
        if (r == 0) {
          kern::launch_linear_f32(rk.sc_x, lw.moe_router, rk.sc_router_logits,
                                  M, Hy4Constants::kNumExperts, D, rk.stream);
          kern::launch_latent_moe_router(rk.sc_router_logits, lw.moe_bias,
                                         rk.sc_topk_idx, rk.sc_topk_w,
                                         M, Hy4Constants::kNumExperts, Hy4Constants::kTopK,
                                         Hy4Constants::kRoutedScale, true, rk.stream);
          cudaMemcpyAsync(h_topk_idx_.data(), rk.sc_topk_idx,
                          static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, rk.stream);
          cudaMemcpyAsync(h_topk_w_.data(), rk.sc_topk_w,
                          static_cast<size_t>(M) * Hy4Constants::kTopK * sizeof(float),
                          cudaMemcpyDeviceToHost, rk.stream);
        }
        // Overlap shared expert (unclamped!) while router D2H finishes
        dense_linear(lw.shexp_gate, rk.sc_x, rk.sc_ffn_g, M, rk.cc, rk.stream);
        dense_linear(lw.shexp_up, rk.sc_x, rk.sc_ffn_u, M, rk.cc, rk.stream);
        kern::launch_swiglu_f16(rk.sc_ffn_g, rk.sc_ffn_u, rk.sc_ffn_g, M * lw.ff_local, 0.0f, rk.stream);
        dense_linear(lw.shexp_down, rk.sc_ffn_g, rk.sc_shexp_out, M, rk.cc, rk.stream);
      }

      cudaSetDevice(ranks_[0]->device);
      cudaStreamSynchronize(ranks_[0]->stream);

      // Group routed (token, weight) pairs by expert_id
      std::vector<std::vector<int32_t>> exp_toks(Hy4Constants::kNumExperts);
      std::vector<std::vector<float>> exp_wts(Hy4Constants::kNumExperts);
      std::vector<int> active_exps;
      active_exps.reserve(M * Hy4Constants::kTopK);
      bool any_cold = false;
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < Hy4Constants::kTopK; ++k) {
          const int e = h_topk_idx_[m * Hy4Constants::kTopK + k];
          const float wt = h_topk_w_[m * Hy4Constants::kTopK + k];
          if (e < 0 || e >= Hy4Constants::kNumExperts) continue;
          if (exp_toks[e].empty()) active_exps.push_back(e);
          exp_toks[e].push_back(m);
          exp_wts[e].push_back(wt);
          if (experts_[l][e].owner_rank < 0) any_cold = true;
        }
      }

      // If any cold experts triggered, pull sc_lat_in [M, 1536] FP16 to host ONCE and launch CPU AVX2 asynchronously!
      std::future<void> cold_fut;
      if (any_cold) {
        cudaSetDevice(ranks_[0]->device);
        cudaMemcpyAsync(h_lat_in16_.data(), ranks_[0]->sc_lat_in,
                        static_cast<size_t>(M) * lat * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, ranks_[0]->stream);
        cudaStreamSynchronize(ranks_[0]->stream);
        for (int i = 0; i < M * lat; ++i) h_lat_in_[i] = f16_u16_to_f32(h_lat_in16_[i]);

        std::vector<Hy4CpuExpertJob> cold_jobs;
        cold_jobs.reserve(active_exps.size());
        for (int e : active_exps) {
          const auto& ep = experts_[l][e];
          if (ep.owner_rank >= 0) continue;
          Hy4CpuExpertJob jb{};
          jb.w_gate = ep.host_gate;
          jb.w_up = ep.host_up;
          jb.w_down = ep.host_down;
          jb.gate_type = ep.ggml_type;
          jb.up_type = ep.ggml_type;
          jb.down_type = ep.ggml_type;
          jb.toks = exp_toks[e].data();
          jb.wts = exp_wts[e].data();
          jb.n_tok = static_cast<int>(exp_toks[e].size());
          jb.packed_vtq_slab = ep.gpu_slab;  // pre-swizzled host VTQ slab if packed
          cold_jobs.push_back(jb);
        }
        cold_fut = std::async(std::launch::async, [this, M, lat, eff, jobs = std::move(cold_jobs)]() {
          run_hy4_cold_experts_cpu(h_lat_in_.data(), h_lat_in16_.data(), M,
                                   jobs.data(), static_cast<int>(jobs.size()),
                                   lat, eff, Hy4Constants::kSwigluLimit,
                                   h_lat_cold_out_.data(), /*accumulate=*/false, cfg_.cpu_moe_threads);
        });
      }

      // Launch GPU-resident hot experts across all ranks in parallel WITH CPU cold experts!
      // Flatten per-rank (tok_id, wt) arrays into per-rank disjoint host slices so async H2D never races across ranks.
      const size_t rank_flat_stride = static_cast<size_t>(max_batch_) * Hy4Constants::kTopK;
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        cudaSetDevice(rk.device);
        int32_t* r_toks = h_flat_exp_toks_.data() + static_cast<size_t>(r) * rank_flat_stride;
        float* r_wts = h_flat_exp_wts_.data() + static_cast<size_t>(r) * rank_flat_stride;
        int flat_n = 0;
        std::vector<std::pair<int, int>> rank_jobs;  // (expert_id, flat_offset)
        for (int e : active_exps) {
          if (experts_[l][e].owner_rank != r) continue;
          const int nt = static_cast<int>(exp_toks[e].size());
          rank_jobs.push_back({e, flat_n});
          std::memcpy(r_toks + flat_n, exp_toks[e].data(), nt * sizeof(int32_t));
          std::memcpy(r_wts + flat_n, exp_wts[e].data(), nt * sizeof(float));
          flat_n += nt;
        }
        if (flat_n > 0) {
          cudaMemcpyAsync(rk.sc_exp_toks, r_toks, flat_n * sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream);
          cudaMemcpyAsync(rk.sc_exp_wts, r_wts, flat_n * sizeof(float), cudaMemcpyHostToDevice, rk.stream);
          for (const auto& [e, off] : rank_jobs) {
            const auto& ep = experts_[l][e];
            const int nt = static_cast<int>(exp_toks[e].size());
            if (quant::vtq::is_vtq(static_cast<int>(ep.ggml_type))) {
              kern::launch_hy4_vtq_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                ep.gpu_slab, ep.ggml_type,
                                                rk.sc_lat_out, rk.sc_exp_mid,
                                                lat, eff, Hy4Constants::kSwigluLimit, rk.cc, rk.stream);
            } else if (static_cast<GgmlType>(ep.ggml_type) == GgmlType::Q4_K) {
              const size_t mb = static_cast<size_t>(eff) * static_cast<size_t>(lat / 256) * 144;
              kern::launch_hy4_q4k_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                ep.gpu_slab, ep.gpu_slab + mb, ep.gpu_slab + 2 * mb,
                                                rk.sc_lat_out, rk.sc_exp_mid,
                                                lat, eff, Hy4Constants::kSwigluLimit, rk.stream);
            } else {
              const size_t mi = static_cast<size_t>(eff) * lat;
              const size_t ms = static_cast<size_t>(eff) * (lat / 32);
              kern::launch_hy4_q8p_expert_accum(rk.sc_lat_in, rk.sc_exp_toks + off, rk.sc_exp_wts + off, nt,
                                                ep.gpu_q8_i8, ep.gpu_q8_s,
                                                ep.gpu_q8_i8 + mi, ep.gpu_q8_s + ms,
                                                ep.gpu_q8_i8 + 2 * mi, ep.gpu_q8_s + 2 * ms,
                                                rk.sc_lat_out, rk.sc_exp_mid,
                                                lat, eff, Hy4Constants::kSwigluLimit, rk.cc, rk.stream);
            }
          }
        }
        ar_f32[r] = rk.sc_lat_out;
      }

      // Join CPU cold experts and add onto rank 0 before AllReduce of 1536-dim latent output!
      if (any_cold) {
        cold_fut.wait();
        cudaSetDevice(ranks_[0]->device);
        // Copy cold output to rank 0 scratch (reuse sc_eng_raw which is >= M * 1536 floats!)
        cudaMemcpyAsync(ranks_[0]->sc_eng_raw, h_lat_cold_out_.data(),
                        static_cast<size_t>(M) * lat * sizeof(float),
                        cudaMemcpyHostToDevice, ranks_[0]->stream);
        kern::launch_add_f32_inplace(ranks_[0]->sc_lat_out, ranks_[0]->sc_eng_raw, M * lat, ranks_[0]->stream);
        if (W == 1) cudaStreamSynchronize(ranks_[0]->stream);
      }

      allreduce_f32_inplace(ar_f32, M * lat);

      // Project latent_out [M, 1536] -> routed_up [M, 3072] + AllReduce shared expert -> sum!
      for (int r = 0; r < W; ++r) {
        ar_f16[r] = ranks_[r]->sc_shexp_out;
      }
      allreduce_f16_inplace(ar_f16, M * D);
      for (int r = 0; r < W; ++r) {
        auto& rk = *ranks_[r];
        const auto& lw = rk.layers[l];
        cudaSetDevice(rk.device);
        kern::launch_f32_to_f16(rk.sc_lat_out, rk.sc_lat_out16, M * lat, rk.stream);
        dense_linear(lw.routed_up, rk.sc_lat_out16, rk.sc_sub, M, rk.cc, rk.stream);
        kern::launch_add_f16(rk.sc_sub, rk.sc_sub, rk.sc_shexp_out, M * D, rk.stream);
      }
    }

    // Sandwich post_ffw_norm + vec4 iHC FFN post add
    for (int r = 0; r < W; ++r) {
      auto& rk = *ranks_[r];
      const auto& lw = rk.layers[l];
      cudaSetDevice(rk.device);
      kern::launch_rmsnorm_f16_inplace(rk.sc_sub, lw.ffn_post_norm, M, D, eps, rk.stream);
      kern::launch_ihc_post_add_f16(rk.sc_h4, rk.sc_sub, rk.sc_post, M, D, rk.stream);
    }

    // Overlap CPU Engram hash + 4-layer gather into pinned RAM WHILE GPUs execute Layer 0!
    if (l == 0 && engram_.initialized && !engram_gathered) {
      float* valid_dst = h_eng_valid_pinned_ ? h_eng_valid_pinned_ : h_eng_valid_.data();
      engram_.compute_hashes_slot(slot, toks, M, start_pos, nullptr,
                                  h_eng_ids_.data(), valid_dst, /*preview_only=*/false);
      for (int r = 0; r < W; ++r) {
        cudaSetDevice(ranks_[r]->device);
        cudaMemcpyAsync(ranks_[r]->sc_eng_valid, valid_dst, M * sizeof(float),
                        cudaMemcpyHostToDevice, ranks_[r]->stream);
      }
      if (h_eng_raw_pinned_[0] && h_eng_raw_pinned_[1] && h_eng_raw_pinned_[2] && h_eng_raw_pinned_[3]) {
        for (int ei = 0; ei < Hy4Constants::kNumEngramLayers; ++ei) {
          engram_.gather_dequant_f32(ei, h_eng_ids_.data(), M, h_eng_raw_pinned_[ei]);
        }
      }
      engram_gathered = true;
    }
  }

  // 3) Final iHC Head Collapse + output_norm + BF16 lm_head -> FP32 logits (on rank 0!)
  if (compute_logits) {
    auto& rk0 = *ranks_[0];
    cudaSetDevice(rk0.device);
    kern::launch_ihc_final_head(rk0.sc_h4, rk0.hc_head_fn, rk0.hc_head_base, rk0.hc_head_scale,
                                rk0.output_norm, rk0.sc_final_h, rk0.sc_pre, M, D, eps, rk0.stream);
    // Capture last token's post-output_norm hidden state for DFly2.1!
    cudaMemcpyAsync(last_h_t_dev_, rk0.sc_final_h + static_cast<size_t>(M - 1) * D,
                    D * sizeof(__half), cudaMemcpyDeviceToDevice, rk0.stream);

    const int n_out = all_row_logits ? M : 1;
    const __half* h_in = all_row_logits ? rk0.sc_final_h : (rk0.sc_final_h + static_cast<size_t>(M - 1) * D);
    kern::launch_linear_bf16_to_f32(h_in, rk0.output_bf16, rk0.sc_logits, n_out, vocab_size_, D, rk0.stream);

    if (out_argmax_host) {
      out_argmax_host->resize(static_cast<size_t>(n_out));
      kern::launch_argmax_rows_f32(rk0.sc_logits, rk0.sc_argmax_ids, n_out, vocab_size_, rk0.stream);
      cudaMemcpyAsync(out_argmax_host->data(), rk0.sc_argmax_ids,
                      static_cast<size_t>(n_out) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost, rk0.stream);
    } else if (out_logits_host) {
      out_logits_host->resize(static_cast<size_t>(n_out) * vocab_size_);
      cudaMemcpyAsync(out_logits_host->data(), rk0.sc_logits,
                      static_cast<size_t>(n_out) * vocab_size_ * sizeof(float),
                      cudaMemcpyDeviceToHost, rk0.stream);
    }
    cudaStreamSynchronize(rk0.stream);
  }
  for (int r = 0; r < W; ++r) {
    cudaSetDevice(ranks_[r]->device);
    if (!compute_logits) cudaStreamSynchronize(ranks_[r]->stream);
    const cudaError_t cerr = cudaGetLastError();
    if (cerr != cudaSuccess) {
      std::fprintf(stderr, "[hy4] CUDA error on rank %d (dev %d): %s\n",
                   r, ranks_[r]->device, cudaGetErrorString(cerr));
      return false;
    }
  }
  return true;
}

}  // namespace vx::hy4
