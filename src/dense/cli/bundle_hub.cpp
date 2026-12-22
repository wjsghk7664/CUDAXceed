#include "cli/bundle_hub.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "fitq/fitq_file.h"
#include "platform/platform.h"
#include "server/openai_server.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace axd::cli {

namespace fs = std::filesystem;

namespace {

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
  if (s.size() < suffix.size()) return false;
  return ascii_lower(s.substr(s.size() - suffix.size())) == ascii_lower(suffix);
}

bool contains_ci(std::string_view s, std::string_view needle) {
  if (needle.empty()) return true;
  return ascii_lower(s).find(ascii_lower(needle)) != std::string::npos;
}

// Parse split GGUF suffix `-00001-of-00004.gguf` -> (shard_idx=1, shard_total=4, prefix).
bool parse_split_gguf_name(std::string_view filename,
                           int& out_shard_idx,
                           int& out_shard_total,
                           std::string& out_prefix) {
  if (!ends_with_ci(filename, ".gguf")) return false;
  const std::string_view stem = filename.substr(0, filename.size() - 5);
  // Expect `-DDDDD-of-DDDDD` (15 chars)
  if (stem.size() < 16) return false;
  const std::string_view tail = stem.substr(stem.size() - 15);
  if (tail[0] != '-' || tail.substr(6, 4) != "-of-") return false;
  for (size_t i : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5},
                   size_t{10}, size_t{11}, size_t{12}, size_t{13}, size_t{14}}) {
    if (!std::isdigit(static_cast<unsigned char>(tail[i]))) return false;
  }
  out_shard_idx = std::stoi(std::string(tail.substr(1, 5)));
  out_shard_total = std::stoi(std::string(tail.substr(10, 5)));
  if (out_shard_idx < 1 || out_shard_total < 2 || out_shard_idx > out_shard_total) return false;
  out_prefix = std::string(stem.substr(0, stem.size() - 15));
  return true;
}

bool is_mmproj_filename(std::string_view name) {
  const std::string low = ascii_lower(name);
  return low.find("mmproj") != std::string::npos ||
         (low.find("vision") != std::string::npos && ends_with_ci(low, ".gguf"));
}

bool is_drafter_filename(std::string_view name) {
  const std::string low = ascii_lower(name);
  if (ends_with_ci(low, ".vxd")) return true;
  return low.find("dflash") != std::string::npos ||
         low.find("drafter") != std::string::npos ||
         low.find("draft_") != std::string::npos ||
         low.find("-draft") != std::string::npos ||
         low.find("_mtp") != std::string::npos ||
         low.find("-mtp") != std::string::npos;
}

bool is_dflash_safetensors_dir(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  const fs::path cfg = dir / "config.json";
  const fs::path st = dir / "model.safetensors";
  if (!fs::is_regular_file(cfg, ec) || !fs::is_regular_file(st, ec)) return false;
  const std::string name = vx::platform::path_to_utf8(dir.filename());
  if (is_drafter_filename(name)) return true;
  std::ifstream in(cfg);
  if (!in) return false;
  std::string head(4096, '\0');
  in.read(head.data(), static_cast<std::streamsize>(head.size()));
  head.resize(static_cast<size_t>(in.gcount()));
  return contains_ci(head, "dflash") || contains_ci(head, "draft") || contains_ci(head, "target_layer_ids");
}

std::string infer_quant_tag(std::string_view filename) {
  const std::string upper = [&]() {
    std::string s(filename);
    for (char& c : s) {
      if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return s;
  }();
  static const char* kTags[] = {
      "FITQ_T4", "FITQ_T3P5", "FITQ_T3", "FITQ_T2P5", "FITQ_T2", "FITQ_T5",
      "VTQ_T4", "VTQ_T3P5", "VTQ_T3", "VTQ_T2P5", "VTQ_T2",
      "FITQ", "VTQ", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0",
      "Q3_K_M", "Q3_K_L", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_XXS", "BF16", "F16", "FP16"
  };
  for (const char* t : kTags) {
    if (upper.find(t) != std::string::npos) return t;
  }
  return {};
}

std::string clean_model_id_from_path(const fs::path& model_path) {
  std::string name = vx::platform::path_to_utf8(model_path.filename());
  int sidx = 0, stot = 0;
  std::string prefix;
  if (parse_split_gguf_name(name, sidx, stot, prefix)) {
    name = prefix;
  } else if (ends_with_ci(name, ".gguf") || ends_with_ci(name, ".fitq")) {
    name = name.substr(0, name.size() - 5);
  }
  // If generic filename like "model.fitq", use parent folder name
  const std::string low = ascii_lower(name);
  if ((low == "model" || low == "weights" || low.empty()) && model_path.has_parent_path()) {
    const std::string parent = vx::platform::path_to_utf8(model_path.parent_path().filename());
    if (!parent.empty()) name = parent;
  }
  return name.empty() ? "model" : name;
}

uint64_t compute_model_total_bytes(const fs::path& primary_path, int& out_shard_count) {
  out_shard_count = 1;
  std::error_code ec;
  if (!fs::is_regular_file(primary_path, ec)) return 0;
  const std::string fname = vx::platform::path_to_utf8(primary_path.filename());
  int sidx = 0, stot = 0;
  std::string prefix;
  if (parse_split_gguf_name(fname, sidx, stot, prefix)) {
    const fs::path dir = primary_path.parent_path();
    uint64_t sum = 0;
    int found = 0;
    for (int i = 1; i <= stot; ++i) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, stot);
      const fs::path shard = dir / vx::platform::utf8_path(prefix + buf);
      if (fs::is_regular_file(shard, ec)) {
        sum += fs::file_size(shard, ec);
        ++found;
      }
    }
    out_shard_count = std::max(1, found);
    return sum;
  }
  return fs::file_size(primary_path, ec);
}

void populate_siblings_in_dir(const fs::path& dir,
                              const fs::path& primary_model,
                              bool disable_drafter,
                              bool disable_vision,
                              DiscoveredBundle& out) {
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return;

  fs::path best_mmproj;
  uint64_t best_mmproj_sz = 0;
  fs::path best_drafter;
  int best_drafter_prio = -1;

  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    const fs::path p = entry.path();
    if (p == primary_model) continue;
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    if (ends_with_ci(fname, ".part") || ends_with_ci(fname, ".tmp")) continue;

    if (entry.is_regular_file(ec)) {
      if (!disable_vision && is_mmproj_filename(fname)) {
        const uint64_t sz = fs::file_size(p, ec);
        if (sz > best_mmproj_sz) {
          best_mmproj_sz = sz;
          best_mmproj = p;
        }
      } else if (!disable_drafter && is_drafter_filename(fname) &&
                 (ends_with_ci(fname, ".gguf") || ends_with_ci(fname, ".fitq") || ends_with_ci(fname, ".vxd"))) {
        const int prio = contains_ci(fname, "dflash") ? 3 : (ends_with_ci(fname, ".vxd") ? 2 : 1);
        if (prio > best_drafter_prio) {
          best_drafter_prio = prio;
          best_drafter = p;
        }
      }
    } else if (entry.is_directory(ec) && !disable_drafter) {
      if (is_dflash_safetensors_dir(p)) {
        const int prio = 4;  // Prefer HF DFlash directory when present
        if (prio > best_drafter_prio) {
          best_drafter_prio = prio;
          best_drafter = p;
        }
      }
    }
  }

  if (!disable_vision && out.vision_path.empty() && !best_mmproj.empty()) {
    out.vision_path = best_mmproj;
  }
  if (!disable_drafter && out.drafter_path.empty() && !best_drafter.empty()) {
    out.drafter_path = best_drafter;
  }
}

// Standalone SHA-256 (FIPS 180-4)
struct Sha256Ctx {
  uint32_t h[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  uint64_t total_bits = 0;
  uint8_t buf[64]{};
  size_t buf_len = 0;

  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t block[64]) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffaU, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const uint8_t* data, size_t len) {
    total_bits += static_cast<uint64_t>(len) * 8ull;
    while (len > 0) {
      const size_t take = std::min(len, size_t{64} - buf_len);
      std::memcpy(buf + buf_len, data, take);
      buf_len += take;
      data += take;
      len -= take;
      if (buf_len == 64) {
        compress(buf);
        buf_len = 0;
      }
    }
  }

  std::string finalize_hex() {
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      while (buf_len < 64) buf[buf_len++] = 0;
      compress(buf);
      buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf[56 + (7 - i)] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
    }
    compress(buf);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
      for (int shift = 28; shift >= 0; shift -= 4) {
        out.push_back(kHex[(h[i] >> shift) & 0xFu]);
      }
    }
    return out;
  }
};

// Safe subprocess runner (argv-based, zero shell interpolation!)
struct ProcResult {
  int exit_code = -1;
  std::string stdout_text;
};

#if defined(_WIN32)
std::wstring utf8_to_wide(std::string_view s) {
  if (s.empty()) return {};
  const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) return {};
  std::wstring ws(static_cast<size_t>(n), L'\0');
  ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), ws.data(), n);
  return ws;
}

void append_win_arg(std::wstring& cmd, const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
    cmd += arg;
    return;
  }
  cmd.push_back(L'"');
  for (size_t i = 0;;) {
    size_t n_bs = 0;
    while (i < arg.size() && arg[i] == L'\\') { ++i; ++n_bs; }
    if (i == arg.size()) {
      cmd.append(n_bs * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      cmd.append(n_bs * 2 + 1, L'\\');
      cmd.push_back(L'"');
    } else {
      cmd.append(n_bs, L'\\');
      cmd.push_back(arg[i]);
    }
    ++i;
  }
  cmd.push_back(L'"');
}
#endif

ProcResult run_curl_process(const std::vector<std::string>& args, bool capture_stdout, bool inherit_stderr) {
  ProcResult res;
#if defined(_WIN32)
  std::wstring wcmd = L"curl.exe";
  for (const auto& a : args) {
    wcmd.push_back(L' ');
    append_win_arg(wcmd, utf8_to_wide(a));
  }
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;

  HANDLE h_rd = nullptr;
  HANDLE h_wr = nullptr;
  HANDLE h_nul = INVALID_HANDLE_VALUE;
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  BOOL inherit_handles = FALSE;

  if (capture_stdout) {
    if (!::CreatePipe(&h_rd, &h_wr, &sa, 0)) return res;
    ::SetHandleInformation(h_rd, HANDLE_FLAG_INHERIT, 0);
    si.dwFlags |= STARTF_USESTDHANDLES;
    si.hStdOutput = h_wr;
    si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
    inherit_handles = TRUE;
  }
  if (!inherit_stderr) {
    h_nul = ::CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_nul != INVALID_HANDLE_VALUE) {
      si.dwFlags |= STARTF_USESTDHANDLES;
      si.hStdError = h_nul;
      if (!capture_stdout) {
        si.hStdOutput = ::GetStdHandle(STD_OUTPUT_HANDLE);
        si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
      }
      inherit_handles = TRUE;
    }
  } else if (capture_stdout) {
    si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);
  }

  PROCESS_INFORMATION pi{};
  const BOOL ok = ::CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, inherit_handles, 0, nullptr, nullptr, &si, &pi);
  if (h_wr) ::CloseHandle(h_wr);
  if (h_nul != INVALID_HANDLE_VALUE) ::CloseHandle(h_nul);
  if (!ok) {
    if (h_rd) ::CloseHandle(h_rd);
    return res;
  }
  if (capture_stdout && h_rd) {
    char buf[4096];
    DWORD got = 0;
    while (::ReadFile(h_rd, buf, sizeof(buf), &got, nullptr) && got > 0) {
      res.stdout_text.append(buf, got);
    }
    ::CloseHandle(h_rd);
  }
  ::WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD ec = 1;
  ::GetExitCodeProcess(pi.hProcess, &ec);
  res.exit_code = static_cast<int>(ec);
  ::CloseHandle(pi.hThread);
  ::CloseHandle(pi.hProcess);
#else
  int pipefd[2] = {-1, -1};
  if (capture_stdout && ::pipe(pipefd) != 0) return res;
  const pid_t pid = ::fork();
  if (pid < 0) {
    if (capture_stdout) { ::close(pipefd[0]); ::close(pipefd[1]); }
    return res;
  }
  if (pid == 0) {
    if (capture_stdout) {
      ::close(pipefd[0]);
      ::dup2(pipefd[1], STDOUT_FILENO);
      ::close(pipefd[1]);
    }
    if (!inherit_stderr) {
      const int devnull = ::open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        ::dup2(devnull, STDERR_FILENO);
        ::close(devnull);
      }
    }
    std::vector<char*> argv_c;
    argv_c.reserve(args.size() + 2);
    std::string prog = "curl";
    argv_c.push_back(prog.data());
    std::vector<std::string> owned = args;
    for (auto& a : owned) argv_c.push_back(a.data());
    argv_c.push_back(nullptr);
    ::execvp("curl", argv_c.data());
    _exit(127);
  }
  if (capture_stdout) {
    ::close(pipefd[1]);
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
      res.stdout_text.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
#endif
  return res;
}

std::string normalize_config_key(std::string_view key) {
  std::string out;
  out.reserve(key.size());
  for (char c : key) {
    if (c == '_') out.push_back('-');
    else if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
    else out.push_back(c);
  }
  return out;
}

std::string sanitize_repo_dir_name(std::string_view repo) {
  std::string out;
  out.reserve(repo.size());
  for (char c : repo) {
    if (c == '/' || c == '\\' || c == ':') out.push_back('_');
    else out.push_back(c);
  }
  return out;
}

}  // namespace

fs::path resolve_cache_dir(const fs::path& override_dir) {
  if (!override_dir.empty()) return override_dir;
  if (const auto env_vx = vx::platform::env_utf8("VX_CACHE_DIR"); env_vx && !env_vx->empty()) {
    return vx::platform::utf8_path(*env_vx);
  }
  if (const auto env_axd = vx::platform::env_utf8("AXD_CACHE_DIR"); env_axd && !env_axd->empty()) {
    return vx::platform::utf8_path(*env_axd);
  }
  if (const auto env_bxd = vx::platform::env_utf8("BXD_CACHE_DIR"); env_bxd && !env_bxd->empty()) {
    return vx::platform::utf8_path(*env_bxd);
  }
#if defined(_WIN32)
  if (const auto appdata = vx::platform::env_utf8("LOCALAPPDATA"); appdata && !appdata->empty()) {
    return vx::platform::utf8_path(*appdata) / "CUDAXceed" / "models";
  }
  if (const auto profile = vx::platform::env_utf8("USERPROFILE"); profile && !profile->empty()) {
    return vx::platform::utf8_path(*profile) / ".cache" / "cudaxceed" / "models";
  }
  return fs::path("models");
#else
  if (const auto xdg = vx::platform::env_utf8("XDG_CACHE_HOME"); xdg && !xdg->empty()) {
    return vx::platform::utf8_path(*xdg) / "cudaxceed" / "models";
  }
  if (const auto home = vx::platform::env_utf8("HOME"); home && !home->empty()) {
    return vx::platform::utf8_path(*home) / ".cache" / "cudaxceed" / "models";
  }
  return fs::path("models");
#endif
}

HfSpec parse_hf_spec(std::string_view raw) {
  HfSpec out;
  raw = trim_sv(raw);
  if (raw.empty()) return out;

  const bool explicit_hf = (raw.size() >= 3 && ascii_lower(raw.substr(0, 3)) == "hf:");
  if (explicit_hf) {
    raw.remove_prefix(3);
  } else {
    // Reject obvious local paths (absolute, relative ./, Windows drive C:\, .gguf/.fitq suffix)
    if (raw.front() == '/' || raw.front() == '.' || raw.find('\\') != std::string_view::npos) return out;
    if (raw.size() >= 2 && std::isalpha(static_cast<unsigned char>(raw[0])) && raw[1] == ':') return out;
    if (ends_with_ci(raw, ".gguf") || ends_with_ci(raw, ".fitq") || ends_with_ci(raw, ".json") || ends_with_ci(raw, ".toml")) {
      return out;
    }
    std::error_code ec;
    if (fs::exists(vx::platform::utf8_path(raw), ec)) return out;
  }

  // Optional @revision and :quant
  std::string_view repo_part = raw;
  if (const size_t colon = repo_part.find(':'); colon != std::string_view::npos) {
    out.quant_filter = std::string(repo_part.substr(colon + 1));
    repo_part = repo_part.substr(0, colon);
  }
  if (const size_t at = repo_part.find('@'); at != std::string_view::npos) {
    out.revision = std::string(repo_part.substr(at + 1));
    repo_part = repo_part.substr(0, at);
  }
  const size_t slash = repo_part.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= repo_part.size()) return out;
  if (repo_part.find('/', slash + 1) != std::string_view::npos) return out;

  for (char c : repo_part) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '/' || c == '-' || c == '_' || c == '.')) {
      return out;
    }
  }
  if (repo_part.find("..") != std::string_view::npos) return out;
  out.repo = std::string(repo_part);
  if (out.revision.empty()) out.revision = "main";
  out.valid = true;
  return out;
}

DiscoveredBundle discover_local_bundle(const fs::path& input_path,
                                       bool disable_drafter,
                                       bool disable_vision,
                                       const fs::path& cache_dir) {
  DiscoveredBundle out;
  std::error_code ec;
  fs::path p = input_path;

  // If not directly found on disk, check inside cache_dir
  if (!p.empty() && !fs::exists(p, ec)) {
    const fs::path croot = resolve_cache_dir(cache_dir);
    const std::string raw_s = vx::platform::path_to_utf8(p);
    const fs::path c1 = croot / p;
    const fs::path c2 = croot / vx::platform::utf8_path(sanitize_repo_dir_name(raw_s));
    if (fs::exists(c1, ec)) {
      p = c1;
    } else if (fs::exists(c2, ec)) {
      p = c2;
    } else {
      const auto cached = list_cached_bundles(croot);
      for (const auto& cb : cached) {
        if (ascii_lower(cb.id) == ascii_lower(raw_s) ||
            ascii_lower(cb.bundle.model_id) == ascii_lower(raw_s)) {
          p = cb.bundle.model_path;
          break;
        }
      }
    }
  }

  if (fs::is_regular_file(p, ec)) {
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    int sidx = 0, stot = 0;
    std::string prefix;
    if (parse_split_gguf_name(fname, sidx, stot, prefix) && sidx != 1) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "-00001-of-%05d.gguf", stot);
      const fs::path s1 = p.parent_path() / vx::platform::utf8_path(prefix + buf);
      if (fs::is_regular_file(s1, ec)) p = s1;
    }
    out.model_path = p;
    out.is_fitq = ends_with_ci(fname, ".fitq") || vx::fitq::FitqFile::is_fitq_path(p);
    out.model_id = clean_model_id_from_path(p);
    out.quant_tag = infer_quant_tag(fname);
    if (out.quant_tag.empty() && out.is_fitq) out.quant_tag = "FITQ";
    out.total_bytes = compute_model_total_bytes(p, out.shard_count);
    populate_siblings_in_dir(p.parent_path(), p, disable_drafter, disable_vision, out);
    return out;
  }

  if (fs::is_directory(p, ec)) {
    // Collect candidate primary model files (.gguf and .fitq) in this directory
    struct Cand {
      fs::path path;
      uint64_t total_bytes = 0;
      int shards = 1;
      bool is_fitq = false;
    };
    std::vector<Cand> cands;
    std::unordered_set<std::string> seen_split_prefix;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
      if (!entry.is_regular_file(ec)) continue;
      const fs::path ep = entry.path();
      const std::string fname = vx::platform::path_to_utf8(ep.filename());
      if (ends_with_ci(fname, ".part") || ends_with_ci(fname, ".tmp")) continue;
      if (is_mmproj_filename(fname) || is_drafter_filename(fname)) continue;
      if (ends_with_ci(fname, ".gguf")) {
        int sidx = 0, stot = 0;
        std::string prefix;
        fs::path use_path = ep;
        if (parse_split_gguf_name(fname, sidx, stot, prefix)) {
          if (!seen_split_prefix.insert(ascii_lower(prefix)).second) continue;
          if (sidx != 1) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "-00001-of-%05d.gguf", stot);
            const fs::path s1 = p / vx::platform::utf8_path(prefix + buf);
            if (fs::is_regular_file(s1, ec)) use_path = s1;
          }
        }
        int sc = 1;
        const uint64_t sz = compute_model_total_bytes(use_path, sc);
        cands.push_back({use_path, sz, sc, false});
      } else if (ends_with_ci(fname, ".fitq")) {
        const uint64_t sz = fs::file_size(ep, ec);
        cands.push_back({ep, sz, 1, true});
      }
    }
    if (!cands.empty()) {
      std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
        return a.path < b.path;
      });
      const Cand& best = cands.front();
      out.model_path = best.path;
      out.total_bytes = best.total_bytes;
      out.shard_count = best.shards;
      out.is_fitq = best.is_fitq;
      out.model_id = clean_model_id_from_path(best.path);
      out.quant_tag = infer_quant_tag(vx::platform::path_to_utf8(best.path.filename()));
      if (out.quant_tag.empty() && out.is_fitq) out.quant_tag = "FITQ";
      populate_siblings_in_dir(p, best.path, disable_drafter, disable_vision, out);
    }
  }
  return out;
}

std::vector<DiscoveredBundle> scan_models_dir(const fs::path& dir,
                                              bool disable_drafter,
                                              bool disable_vision) {
  std::vector<DiscoveredBundle> out;
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return out;

  std::unordered_set<std::string> seen_paths;
  std::unordered_set<std::string> seen_ids;

  auto add_bundle = [&](DiscoveredBundle b) {
    if (b.model_path.empty()) return;
    const std::string key = ascii_lower(vx::platform::path_to_utf8(fs::weakly_canonical(b.model_path, ec)));
    if (!seen_paths.insert(key).second) return;
    std::string base_id = b.model_id.empty() ? "model" : b.model_id;
    std::string uid = base_id;
    int suffix = 2;
    while (!seen_ids.insert(ascii_lower(uid)).second) {
      uid = base_id + "-" + std::to_string(suffix++);
    }
    b.model_id = std::move(uid);
    out.push_back(std::move(b));
  };

  auto scan_flat_files = [&](const fs::path& d) {
    std::unordered_set<std::string> seen_split;
    for (const auto& entry : fs::directory_iterator(d, ec)) {
      if (!entry.is_regular_file(ec)) continue;
      const fs::path ep = entry.path();
      const std::string fname = vx::platform::path_to_utf8(ep.filename());
      if (ends_with_ci(fname, ".part") || ends_with_ci(fname, ".tmp")) continue;
      if (is_mmproj_filename(fname) || is_drafter_filename(fname)) continue;
      if (ends_with_ci(fname, ".gguf")) {
        int sidx = 0, stot = 0;
        std::string prefix;
        if (parse_split_gguf_name(fname, sidx, stot, prefix)) {
          if (!seen_split.insert(ascii_lower(prefix)).second) continue;
        }
        add_bundle(discover_local_bundle(ep, disable_drafter, disable_vision));
      } else if (ends_with_ci(fname, ".fitq")) {
        add_bundle(discover_local_bundle(ep, disable_drafter, disable_vision));
      }
    }
  };

  scan_flat_files(dir);
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_directory(ec)) continue;
    if (is_dflash_safetensors_dir(entry.path())) continue;
    scan_flat_files(entry.path());
    // Also support 2nd nesting level (e.g. models/org/repo/*.gguf)
    for (const auto& sub : fs::directory_iterator(entry.path(), ec)) {
      if (!sub.is_directory(ec)) continue;
      if (is_dflash_safetensors_dir(sub.path())) continue;
      scan_flat_files(sub.path());
    }
  }

  std::sort(out.begin(), out.end(), [](const DiscoveredBundle& a, const DiscoveredBundle& b) {
    return ascii_lower(a.model_id) < ascii_lower(b.model_id);
  });
  return out;
}

std::vector<CachedBundleInfo> list_cached_bundles(const fs::path& cache_dir) {
  std::vector<CachedBundleInfo> out;
  std::error_code ec;
  const fs::path root = resolve_cache_dir(cache_dir);
  if (!fs::is_directory(root, ec)) return out;

  auto file_mtime_unix = [](const fs::path& p) -> int64_t {
    std::error_code tec;
    const auto ft = fs::last_write_time(p, tec);
    if (tec) return 0;
    const auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
    return std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count();
  };

  // Top-level files inside cache_dir
  std::unordered_set<std::string> seen_split;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    const fs::path ep = entry.path();
    if (entry.is_directory(ec)) {
      if (is_dflash_safetensors_dir(ep)) continue;
      const auto b = discover_local_bundle(ep, false, false, root);
      if (!b.model_path.empty()) {
        CachedBundleInfo info;
        info.id = vx::platform::path_to_utf8(ep.filename());
        info.dir = ep;
        info.bundle = b;
        info.modified_unix = file_mtime_unix(b.model_path);
        out.push_back(std::move(info));
      }
    } else if (entry.is_regular_file(ec)) {
      const std::string fname = vx::platform::path_to_utf8(ep.filename());
      if (ends_with_ci(fname, ".part") || ends_with_ci(fname, ".tmp")) continue;
      if (is_mmproj_filename(fname) || is_drafter_filename(fname)) continue;
      if (ends_with_ci(fname, ".gguf") || ends_with_ci(fname, ".fitq")) {
        int sidx = 0, stot = 0;
        std::string prefix;
        if (parse_split_gguf_name(fname, sidx, stot, prefix)) {
          if (!seen_split.insert(ascii_lower(prefix)).second) continue;
        }
        const auto b = discover_local_bundle(ep, false, false, root);
        if (!b.model_path.empty()) {
          CachedBundleInfo info;
          info.id = b.model_id;
          info.dir = ep;
          info.bundle = b;
          info.modified_unix = file_mtime_unix(b.model_path);
          out.push_back(std::move(info));
        }
      }
    }
  }

  std::sort(out.begin(), out.end(), [](const CachedBundleInfo& a, const CachedBundleInfo& b) {
    if (a.modified_unix != b.modified_unix) return a.modified_unix > b.modified_unix;
    return ascii_lower(a.id) < ascii_lower(b.id);
  });
  return out;
}

bool remove_cached_bundle(std::string_view query,
                          std::string& removed_id_out,
                          std::string& err_out,
                          const fs::path& cache_dir) {
  removed_id_out.clear();
  err_out.clear();
  query = trim_sv(query);
  if (query.empty()) {
    err_out = "model name is required";
    return false;
  }
  const fs::path root = resolve_cache_dir(cache_dir);
  const auto items = list_cached_bundles(root);
  if (items.empty()) {
    err_out = "no cached models found in " + vx::platform::path_to_utf8(root);
    return false;
  }
  const std::string qlow = ascii_lower(query);
  const std::string qsan = ascii_lower(sanitize_repo_dir_name(query));

  std::vector<const CachedBundleInfo*> matches;
  for (const auto& item : items) {
    if (ascii_lower(item.id) == qlow || ascii_lower(item.id) == qsan ||
        ascii_lower(item.bundle.model_id) == qlow) {
      matches = {&item};
      break;
    }
    if (contains_ci(item.id, query) || contains_ci(item.bundle.model_id, query)) {
      matches.push_back(&item);
    }
  }
  if (matches.empty()) {
    err_out = "cached model not found: " + std::string(query);
    return false;
  }
  if (matches.size() > 1) {
    std::string amb = "ambiguous model name '" + std::string(query) + "' matches:";
    for (const auto* m : matches) amb += " " + m->id;
    err_out = std::move(amb);
    return false;
  }

  const CachedBundleInfo& target = *matches[0];
  std::error_code ec;
  const fs::path canon_root = fs::weakly_canonical(root, ec);
  const fs::path canon_tgt = fs::weakly_canonical(target.dir, ec);
  auto [ri, ti] = std::mismatch(canon_root.begin(), canon_root.end(), canon_tgt.begin(), canon_tgt.end());
  if (ri != canon_root.end() || canon_tgt == canon_root) {
    err_out = "refusing to delete path outside cache directory";
    return false;
  }
  fs::remove_all(target.dir, ec);
  if (ec) {
    err_out = "failed to remove '" + target.id + "': " + ec.message();
    return false;
  }
  removed_id_out = target.id;
  return true;
}

std::string sha256_file_hex(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  Sha256Ctx ctx;
  std::vector<uint8_t> buf(1u << 20);
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const std::streamsize n = in.gcount();
    if (n > 0) ctx.update(buf.data(), static_cast<size_t>(n));
  }
  return ctx.finalize_hex();
}

PullResult pull_hf_model(std::string_view spec_raw, const PullOptions& opts) {
  PullResult res;
  const HfSpec spec = parse_hf_spec(spec_raw);
  if (!spec.valid) {
    res.error = "invalid Hugging Face model spec (expected hf:org/repo[:quant]): " + std::string(spec_raw);
    return res;
  }

  std::string token = opts.hf_token;
  if (token.empty()) {
    if (const auto t1 = vx::platform::env_utf8("HF_TOKEN"); t1 && !t1->empty()) token = *t1;
    else if (const auto t2 = vx::platform::env_utf8("HUGGING_FACE_HUB_TOKEN"); t2 && !t2->empty()) token = *t2;
  }

  std::string base = opts.api_base;
  while (!base.empty() && base.back() == '/') base.pop_back();
  const std::string tree_url = base + "/api/models/" + spec.repo + "/tree/" + spec.revision + "?recursive=1";

  std::vector<std::string> tree_args = {"-fsSL", "--retry", "3", "--retry-delay", "2"};
  if (!token.empty()) {
    tree_args.push_back("-H");
    tree_args.push_back("Authorization: Bearer " + token);
  }
  tree_args.push_back(tree_url);

  if (!opts.quiet) {
    std::fprintf(stderr, "[vx] Querying Hugging Face tree: %s (rev=%s)\n", spec.repo.c_str(), spec.revision.c_str());
  }
  const ProcResult tree_proc = run_curl_process(tree_args, /*capture_stdout=*/true, /*inherit_stderr=*/!opts.quiet);
  if (tree_proc.exit_code != 0 || tree_proc.stdout_text.empty()) {
    res.error = "failed to query Hugging Face API for " + spec.repo +
                " (curl exit=" + std::to_string(tree_proc.exit_code) + ")";
    return res;
  }

  axd::server::JsonValue tree;
  try {
    tree = axd::server::JsonValue::parse(tree_proc.stdout_text);
  } catch (const std::exception& e) {
    res.error = std::string("failed to parse Hugging Face tree JSON: ") + e.what();
    return res;
  }
  if (!tree.is_array()) {
    res.error = "unexpected Hugging Face tree response (expected JSON array)";
    return res;
  }

  struct RemoteFile {
    std::string path;
    uint64_t size = 0;
    std::string sha256;
  };
  std::vector<RemoteFile> all_files;
  for (const auto& entry : tree.arr) {
    if (!entry.is_object()) continue;
    const auto* tp = entry.find("type");
    if (!tp || !tp->is_string() || tp->str != "file") continue;
    const auto* pp = entry.find("path");
    if (!pp || !pp->is_string() || pp->str.empty()) continue;
    if (pp->str.find("..") != std::string::npos || pp->str.front() == '/') continue;
    RemoteFile rf;
    rf.path = pp->str;
    if (const auto* szp = entry.find("size"); szp && szp->is_number()) {
      rf.size = static_cast<uint64_t>(std::max<int64_t>(0, szp->as_int64(0)));
    }
    if (const auto* lfs = entry.find("lfs"); lfs && lfs->is_object()) {
      if (const auto* oid = lfs->find("oid"); oid && oid->is_string() && oid->str.size() == 64) {
        rf.sha256 = ascii_lower(oid->str);
      }
      if (const auto* lsz = lfs->find("size"); lsz && lsz->is_number()) {
        rf.size = static_cast<uint64_t>(std::max<int64_t>(0, lsz->as_int64(0)));
      }
    }
    all_files.push_back(std::move(rf));
  }

  // Filter downloadable files: matching GGUF / FITQ weights + sibling mmproj/drafter + config/tokenizer JSONs for FITQ
  std::vector<RemoteFile> main_cands;
  std::vector<RemoteFile> aux_files;
  bool has_fitq = false;
  for (const auto& rf : all_files) {
    const std::string fname = fs::path(vx::platform::utf8_path(rf.path)).filename().string();
    if (ends_with_ci(fname, ".fitq")) {
      has_fitq = true;
      if (spec.quant_filter.empty() || contains_ci(rf.path, spec.quant_filter)) {
        main_cands.push_back(rf);
      }
    } else if (ends_with_ci(fname, ".gguf")) {
      if (is_mmproj_filename(fname) || is_drafter_filename(fname)) {
        aux_files.push_back(rf);
      } else if (spec.quant_filter.empty() || contains_ci(rf.path, spec.quant_filter)) {
        main_cands.push_back(rf);
      }
    } else if (ends_with_ci(fname, ".vxd") ||
               (contains_ci(rf.path, "dflash") && (ends_with_ci(fname, ".safetensors") || ends_with_ci(fname, ".json")))) {
      aux_files.push_back(rf);
    }
  }
  if (has_fitq) {
    for (const auto& rf : all_files) {
      const std::string low = ascii_lower(fs::path(vx::platform::utf8_path(rf.path)).filename().string());
      if (low == "config.json" || low == "params.json" || low == "tokenizer.json" ||
          low == "tokenizer_config.json" || low == "tekken.json" || low == "chat_template.jinja") {
        aux_files.push_back(rf);
      }
    }
  }

  if (main_cands.empty()) {
    res.error = "no matching .gguf or .fitq model files found in " + spec.repo +
                (spec.quant_filter.empty() ? "" : (" for filter :" + spec.quant_filter));
    return res;
  }

  // If multiple distinct non-split GGUF quant variants exist and no quant filter was specified, prefer Q4_K_M / FITQ / first
  std::vector<RemoteFile> selected;
  if (!spec.quant_filter.empty() || main_cands.size() == 1 || has_fitq) {
    selected = main_cands;
  } else {
    // Check if all main_cands are shards of one split GGUF
    std::string split_prefix;
    bool all_same_split = true;
    for (const auto& rf : main_cands) {
      int si = 0, st = 0;
      std::string pfx;
      if (!parse_split_gguf_name(fs::path(vx::platform::utf8_path(rf.path)).filename().string(), si, st, pfx)) {
        all_same_split = false;
        break;
      }
      if (split_prefix.empty()) split_prefix = pfx;
      else if (ascii_lower(split_prefix) != ascii_lower(pfx)) {
        all_same_split = false;
        break;
      }
    }
    if (all_same_split) {
      selected = main_cands;
    } else {
      static const char* kPref[] = {"FITQ_T3P5", "FITQ_T4", "VTQ_T3P5", "Q4_K_M", "Q4_K_S", "IQ4_XS", "Q8_0"};
      const RemoteFile* pick = &main_cands.front();
      for (const char* pref : kPref) {
        for (const auto& rf : main_cands) {
          if (contains_ci(rf.path, pref)) {
            pick = &rf;
            break;
          }
        }
        if (pick != &main_cands.front() || contains_ci(pick->path, pref)) break;
      }
      int si = 0, st = 0;
      std::string pfx;
      if (parse_split_gguf_name(fs::path(vx::platform::utf8_path(pick->path)).filename().string(), si, st, pfx)) {
        for (const auto& rf : main_cands) {
          int si2 = 0, st2 = 0;
          std::string pfx2;
          if (parse_split_gguf_name(fs::path(vx::platform::utf8_path(rf.path)).filename().string(), si2, st2, pfx2) &&
              ascii_lower(pfx2) == ascii_lower(pfx)) {
            selected.push_back(rf);
          }
        }
      } else {
        selected.push_back(*pick);
      }
    }
  }
  for (const auto& af : aux_files) selected.push_back(af);

  const fs::path cache_root = resolve_cache_dir(opts.cache_dir);
  std::string dir_name = sanitize_repo_dir_name(spec.repo);
  if (!spec.quant_filter.empty()) dir_name += "_" + sanitize_repo_dir_name(spec.quant_filter);
  const fs::path bundle_dir = cache_root / vx::platform::utf8_path(dir_name);
  std::error_code ec;
  fs::create_directories(bundle_dir, ec);
  if (ec) {
    res.error = "failed to create cache directory: " + ec.message();
    return res;
  }

  for (const auto& rf : selected) {
    const fs::path dest = bundle_dir / vx::platform::utf8_path(rf.path);
    fs::create_directories(dest.parent_path(), ec);
    if (!opts.force_redownload && fs::is_regular_file(dest, ec)) {
      const uint64_t cur_sz = fs::file_size(dest, ec);
      if (rf.size == 0 || cur_sz == rf.size) {
        if (!opts.verify_sha256 || rf.sha256.empty() || sha256_file_hex(dest) == rf.sha256) {
          res.skipped_files.push_back(rf.path);
          if (!opts.quiet) {
            std::fprintf(stderr, "  [cached] %s (%s)\n", rf.path.c_str(), format_bytes(cur_sz).c_str());
          }
          continue;
        }
      }
    }

    const fs::path part = vx::platform::utf8_path(vx::platform::path_to_utf8(dest) + ".part");
    const std::string dl_url = base + "/" + spec.repo + "/resolve/" + spec.revision + "/" + rf.path;
    std::vector<std::string> dl_args = {"-fL", "-C", "-", "--retry", "4", "--retry-delay", "2"};
    if (!opts.quiet) dl_args.push_back("-#");
    else dl_args.push_back("-sS");
    if (!token.empty()) {
      dl_args.push_back("-H");
      dl_args.push_back("Authorization: Bearer " + token);
    }
    dl_args.push_back("-o");
    dl_args.push_back(vx::platform::path_to_utf8(part));
    dl_args.push_back(dl_url);

    if (!opts.quiet) {
      std::fprintf(stderr, "  [pull]   %s (%s)\n", rf.path.c_str(), format_bytes(rf.size).c_str());
    }
    const ProcResult dl = run_curl_process(dl_args, /*capture_stdout=*/false, /*inherit_stderr=*/!opts.quiet);
    if (dl.exit_code != 0) {
      res.error = "download failed for " + rf.path + " (curl exit=" + std::to_string(dl.exit_code) + ")";
      return res;
    }
    if (opts.verify_sha256 && !rf.sha256.empty()) {
      const std::string got = sha256_file_hex(part);
      if (got != rf.sha256) {
        fs::remove(part, ec);
        res.error = "SHA-256 mismatch for " + rf.path + " (expected " + rf.sha256 + ", got " + got + ")";
        return res;
      }
    }
    fs::rename(part, dest, ec);
    if (ec) {
      fs::remove(dest, ec);
      ec.clear();
      fs::rename(part, dest, ec);
      if (ec) {
        res.error = "failed to finalize downloaded file " + rf.path + ": " + ec.message();
        return res;
      }
    }
    res.downloaded_files.push_back(rf.path);
  }

  res.bundle_dir = bundle_dir;
  res.bundle = discover_local_bundle(bundle_dir, false, false, cache_root);
  if (res.bundle.model_path.empty()) {
    res.error = "downloaded files did not produce a runnable model bundle in " + vx::platform::path_to_utf8(bundle_dir);
    return res;
  }
  res.ok = true;
  return res;
}

bool load_config_file(const fs::path& path,
                      std::map<std::string, std::string>& out_kv,
                      std::string& err_out) {
  err_out.clear();
  std::ifstream in(path);
  if (!in) {
    err_out = "cannot open config file: " + vx::platform::path_to_utf8(path);
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  const std::string fname = vx::platform::path_to_utf8(path.filename());
  const std::string_view trimmed = trim_sv(raw);
  const bool is_json = ends_with_ci(fname, ".json") || (!trimmed.empty() && trimmed.front() == '{');

  if (is_json) {
    try {
      const auto dom = axd::server::JsonValue::parse(raw);
      if (!dom.is_object()) {
        err_out = "JSON config root must be an object";
        return false;
      }
      auto ingest_obj = [&](const axd::server::JsonValue& obj, auto& self_ref) -> void {
        for (const auto& [k, v] : obj.obj) {
          if (v.is_object()) {
            self_ref(v, self_ref);
            continue;
          }
          const std::string nk = normalize_config_key(k);
          if (v.is_string()) {
            out_kv[nk] = v.str;
          } else if (v.is_bool()) {
            out_kv[nk] = v.b ? "true" : "false";
          } else if (v.is_number()) {
            out_kv[nk] = v.is_int ? std::to_string(v.i64) : std::to_string(v.num);
          } else if (v.is_array()) {
            std::string joined;
            for (size_t i = 0; i < v.arr.size(); ++i) {
              if (i > 0) joined.push_back(',');
              const auto& el = v.arr[i];
              if (el.is_string()) joined += el.str;
              else if (el.is_number()) joined += el.is_int ? std::to_string(el.i64) : std::to_string(el.num);
              else if (el.is_bool()) joined += el.b ? "true" : "false";
            }
            out_kv[nk] = std::move(joined);
          }
        }
      };
      ingest_obj(dom, ingest_obj);
      return true;
    } catch (const std::exception& e) {
      err_out = std::string("invalid JSON config: ") + e.what();
      return false;
    }
  }

  // Lightweight TOML parser (flat keys + [table] sections, comments, quoted strings, arrays, numbers, bools)
  std::istringstream ls(raw);
  std::string line;
  int line_no = 0;
  while (std::getline(ls, line)) {
    ++line_no;
    // Strip unquoted '#' comments
    bool in_dq = false, in_sq = false;
    for (size_t i = 0; i < line.size(); ++i) {
      const char c = line[i];
      if (c == '"' && !in_sq && (i == 0 || line[i - 1] != '\\')) in_dq = !in_dq;
      else if (c == '\'' && !in_dq) in_sq = !in_sq;
      else if (c == '#' && !in_dq && !in_sq) {
        line.resize(i);
        break;
      }
    }
    const std::string_view sv = trim_sv(line);
    if (sv.empty()) continue;
    if (sv.front() == '[' && sv.back() == ']') continue;  // Section header like [server]
    const size_t eq = sv.find('=');
    if (eq == std::string_view::npos) {
      err_out = "TOML parse error at line " + std::to_string(line_no) + ": expected key = value";
      return false;
    }
    const std::string_view k_raw = trim_sv(sv.substr(0, eq));
    std::string_view v_raw = trim_sv(sv.substr(eq + 1));
    if (k_raw.empty()) {
      err_out = "TOML parse error at line " + std::to_string(line_no) + ": empty key";
      return false;
    }
    std::string val;
    if (v_raw.size() >= 2 && v_raw.front() == '"' && v_raw.back() == '"') {
      const std::string_view inner = v_raw.substr(1, v_raw.size() - 2);
      for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '\\' && i + 1 < inner.size()) {
          const char nx = inner[++i];
          if (nx == 'n') val.push_back('\n');
          else if (nx == 't') val.push_back('\t');
          else if (nx == 'r') val.push_back('\r');
          else val.push_back(nx);
        } else {
          val.push_back(inner[i]);
        }
      }
    } else if (v_raw.size() >= 2 && v_raw.front() == '\'' && v_raw.back() == '\'') {
      val = std::string(v_raw.substr(1, v_raw.size() - 2));
    } else if (v_raw.size() >= 2 && v_raw.front() == '[' && v_raw.back() == ']') {
      // Flat array -> comma-separated values
      const std::string_view inner = trim_sv(v_raw.substr(1, v_raw.size() - 2));
      size_t p = 0;
      while (p < inner.size()) {
        size_t q = p;
        bool qd = false, qs = false;
        while (q < inner.size()) {
          if (inner[q] == '"' && !qs) qd = !qd;
          else if (inner[q] == '\'' && !qd) qs = !qs;
          else if (inner[q] == ',' && !qd && !qs) break;
          ++q;
        }
        std::string_view item = trim_sv(inner.substr(p, q - p));
        if (item.size() >= 2 && ((item.front() == '"' && item.back() == '"') ||
                                 (item.front() == '\'' && item.back() == '\''))) {
          item = item.substr(1, item.size() - 2);
        }
        if (!item.empty()) {
          if (!val.empty()) val.push_back(',');
          val.append(item);
        }
        p = (q < inner.size()) ? (q + 1) : inner.size();
      }
    } else {
      val = std::string(v_raw);
    }
    out_kv[normalize_config_key(k_raw)] = std::move(val);
  }
  return true;
}

int parse_strict_int_flag(std::string_view raw, const char* flag_name) {
  raw = trim_sv(raw);
  if (raw.empty()) throw std::runtime_error(std::string(flag_name) + ": missing integer value");
  const std::string s(raw);
  errno = 0;
  char* endp = nullptr;
  const long long v = std::strtoll(s.c_str(), &endp, 10);
  if (errno != 0 || !endp || *endp != '\0' || v < INT32_MIN || v > INT32_MAX) {
    throw std::runtime_error(std::string(flag_name) + ": invalid integer '" + s + "'");
  }
  return static_cast<int>(v);
}

double parse_strict_double_flag(std::string_view raw, const char* flag_name) {
  raw = trim_sv(raw);
  if (raw.empty()) throw std::runtime_error(std::string(flag_name) + ": missing numeric value");
  const std::string s(raw);
  errno = 0;
  char* endp = nullptr;
  const double v = std::strtod(s.c_str(), &endp);
  if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(v)) {
    throw std::runtime_error(std::string(flag_name) + ": invalid number '" + s + "'");
  }
  return v;
}

bool parse_ctx_flag(std::string_view raw, int& out_ctx, bool& out_auto, std::string& err_out) {
  raw = trim_sv(raw);
  out_auto = false;
  err_out.clear();
  if (ascii_lower(raw) == "auto") {
    out_auto = true;
    out_ctx = 0;
    return true;
  }
  try {
    const int v = parse_strict_int_flag(raw, "--ctx");
    if (v < 64) {
      err_out = "--ctx must be 'auto' or an integer >= 64 (got " + std::string(raw) + ")";
      return false;
    }
    out_ctx = v;
    return true;
  } catch (const std::exception& e) {
    err_out = e.what();
    return false;
  }
}

bool parse_tensor_split_flag(std::string_view raw,
                             std::vector<double>& out_weights,
                             bool& out_auto,
                             std::string& err_out) {
  out_weights.clear();
  out_auto = false;
  err_out.clear();
  raw = trim_sv(raw);
  if (raw.empty() || ascii_lower(raw) == "auto") {
    out_auto = true;
    return true;
  }
  size_t p = 0;
  double sum = 0.0;
  while (p < raw.size()) {
    size_t q = p;
    while (q < raw.size() && raw[q] != ',' && raw[q] != ':') ++q;
    const std::string_view tok = trim_sv(raw.substr(p, q - p));
    if (tok.empty()) {
      err_out = "empty weight in --tensor-split / --gpu-share: '" + std::string(raw) + "'";
      return false;
    }
    try {
      const double w = parse_strict_double_flag(tok, "--tensor-split");
      if (!(w > 0.0)) {
        err_out = "all weights in --tensor-split / --gpu-share must be > 0 (got '" + std::string(tok) + "')";
        return false;
      }
      out_weights.push_back(w);
      sum += w;
    } catch (const std::exception& e) {
      err_out = e.what();
      return false;
    }
    p = (q < raw.size()) ? (q + 1) : raw.size();
  }
  if (out_weights.empty() || !(sum > 0.0)) {
    err_out = "invalid --tensor-split / --gpu-share specification";
    return false;
  }
  for (double& w : out_weights) w /= sum;
  return true;
}

size_t levenshtein_distance(std::string_view a, std::string_view b) {
  const size_t m = a.size();
  const size_t n = b.size();
  if (m == 0) return n;
  if (n == 0) return m;
  std::vector<size_t> prev2(n + 1, 0), prev(n + 1, 0), cur(n + 1, 0);
  for (size_t j = 0; j <= n; ++j) prev[j] = j;
  for (size_t i = 1; i <= m; ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= n; ++j) {
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0u : 1u;
      size_t best = std::min({prev[j] + 1u, cur[j - 1] + 1u, prev[j - 1] + cost});
      if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
        best = std::min(best, prev2[j - 2] + 1u);
      }
      cur[j] = best;
    }
    prev2.swap(prev);
    prev.swap(cur);
  }
  return prev[n];
}

std::string suggest_closest_flag(std::string_view unknown,
                                 const std::vector<std::string>& known,
                                 size_t max_dist) {
  if (unknown.empty() || known.empty()) return {};
  const std::string ul = ascii_lower(unknown);
  size_t best_d = max_dist + 1;
  std::string best;
  for (const auto& cand : known) {
    const size_t d = levenshtein_distance(ul, ascii_lower(cand));
    if (d < best_d) {
      best_d = d;
      best = cand;
    }
  }
  return (best_d <= max_dist) ? best : std::string{};
}

std::string format_bytes(uint64_t bytes) {
  char buf[64];
  if (bytes >= (1ull << 30)) {
    std::snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(bytes) / static_cast<double>(1ull << 30));
  } else if (bytes >= (1ull << 20)) {
    std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(bytes) / static_cast<double>(1ull << 20));
  } else if (bytes >= (1ull << 10)) {
    std::snprintf(buf, sizeof(buf), "%.1f KB", static_cast<double>(bytes) / static_cast<double>(1ull << 10));
  } else {
    std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
  }
  return buf;
}

}  // namespace axd::cli
