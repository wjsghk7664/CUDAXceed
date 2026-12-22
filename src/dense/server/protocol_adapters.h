#pragma once
// Protocol Adapters for CUDAXceed Dense OpenAIServer:
//   1. Anthropic Messages API (/v1/messages, /v1/messages/count_tokens, SSE)
//   2. OpenAI Responses API (/v1/responses, GET/DELETE /v1/responses/{id}, previous_response_id LRU, SSE)
//   3. Ollama Compatibility API (/api/version, /api/tags, /api/ps, /api/show, /api/chat, /api/generate)

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "server/openai_server.h"

namespace axd::server {

struct CanonicalChatRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  std::vector<ToolDef> tools;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;
  std::string json_schema_str;
  std::vector<std::string> stop_sequences;
  bool stream = false;
  bool raw_prompt = false;
  std::string raw_prompt_text;
  bool has_temperature = false;
  float temperature = 0.7f;
  bool has_top_p = false;
  float top_p = 0.95f;
  bool has_top_k = false;
  int top_k = 40;
  bool has_min_p = false;
  float min_p = 0.05f;
  bool has_repeat_penalty = false;
  float repeat_penalty = 1.0f;
  bool has_max_tokens = false;
  int max_tokens = 2048;
  bool has_seed = false;
  uint64_t seed = 0;
  bool has_enable_thinking = false;
  bool enable_thinking = true;
  std::string reasoning_effort = "low";
  std::string previous_response_id;
  bool store_response = true;
};

struct CanonicalChatResult {
  std::string content;
  std::string reasoning;
  std::vector<ToolCall> tool_calls;
  std::string finish_reason = "stop";  // "stop", "length", "tool_calls"
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int64_t total_duration_ns = 0;
  int64_t prompt_eval_duration_ns = 0;
  int64_t eval_duration_ns = 0;
};

// Bounded thread-safe LRU store for OpenAI Responses API `previous_response_id` + GET/DELETE.
struct StoredResponse {
  std::string id;
  std::string model;
  int64_t created_at = 0;
  std::string response_json;
  std::vector<ChatMessage> history;
};

class ResponseStateStore {
 public:
  explicit ResponseStateStore(size_t max_entries = 256);
  void put(StoredResponse rec);
  std::optional<StoredResponse> get(std::string_view id) const;
  bool erase(std::string_view id);
  size_t size() const;

 private:
  size_t max_entries_ = 256;
  mutable std::mutex mu_;
  std::unordered_map<std::string, StoredResponse> map_;
  std::deque<std::string> order_;
};

// ---- 1. Anthropic Messages API ----
bool parse_anthropic_messages_request(const JsonValue& body,
                                      CanonicalChatRequest& out,
                                      std::string& err_out);
std::string format_anthropic_messages_response(const std::string& msg_id,
                                               const std::string& model,
                                               const CanonicalChatResult& res);
std::string format_anthropic_error(std::string_view err_type, std::string_view message);
std::string format_anthropic_sse_event(std::string_view event_name, std::string_view json_data);

// ---- 2. OpenAI Responses API ----
bool parse_openai_responses_request(const JsonValue& body,
                                    const ResponseStateStore* store,
                                    CanonicalChatRequest& out,
                                    std::string& err_out);
std::string format_openai_responses_object(const std::string& resp_id,
                                           const std::string& model,
                                           int64_t created_at,
                                           const CanonicalChatResult& res,
                                           std::string_view status_override = "");
std::string format_openai_responses_sse_event(std::string_view event_name, std::string_view json_data);

// Stateful SSE event builder for OpenAI Responses API (`/v1/responses`, `stream: true`).
// Uses independent `next_tool_call_idx_` so streamed `function_call` `item_id`s (`fc_<resp_id>_0`, ...)
// match `format_openai_responses_object(...)` 1:1 even after reasoning and message output items!
class ResponsesSseFormatter {
 public:
  ResponsesSseFormatter(std::string resp_id, std::string model, int64_t created_at);

  std::string emit_created();
  std::string emit_reasoning_delta(std::string_view delta);
  std::string emit_text_delta(std::string_view delta);
  std::string emit_tool_call(const ToolCall& tc);
  std::string emit_completed(const CanonicalChatResult& res, std::string_view prebuilt_response_json = "");

 private:
  std::string close_reasoning_if_open();
  std::string close_text_if_open();

  std::string resp_id_;
  std::string model_;
  int64_t created_at_ = 0;
  int next_output_idx_ = 0;
  int next_tool_call_idx_ = 0;
  int reasoning_out_idx_ = -1;
  int message_out_idx_ = -1;
  std::string reasoning_acc_;
  std::string text_acc_;
  bool created_emitted_ = false;
};

// ---- 3. Ollama Compatibility API ----
bool parse_ollama_chat_request(const JsonValue& body,
                               CanonicalChatRequest& out,
                               std::string& err_out);
bool parse_ollama_generate_request(const JsonValue& body,
                                   CanonicalChatRequest& out,
                                   std::string& err_out);
std::string format_ollama_version();
std::string format_ollama_tags(const std::vector<ModelCatalogInfo>& catalog,
                               const std::string& active_model_id,
                               uint64_t active_size_bytes,
                               const std::string& active_quant,
                               const std::string& active_family);
std::string format_ollama_ps(const std::string& active_model_id,
                             bool loaded,
                             uint64_t vram_bytes,
                             int context_length,
                             const std::string& quant,
                             const std::string& family);
std::string format_ollama_show(const std::string& model_id,
                               const std::string& family,
                               const std::string& quant,
                               int n_layer,
                               int n_embd,
                               int context_length,
                               bool has_vision);
std::string format_ollama_chat_response(const std::string& model,
                                        const CanonicalChatResult& res);
std::string format_ollama_generate_response(const std::string& model,
                                            const CanonicalChatResult& res);
std::string format_ollama_chat_stream_chunk(const std::string& model,
                                            std::string_view content_delta,
                                            std::string_view thinking_delta,
                                            bool done,
                                            const CanonicalChatResult* final_res = nullptr);
std::string format_ollama_generate_stream_chunk(const std::string& model,
                                                std::string_view response_delta,
                                                std::string_view thinking_delta,
                                                bool done,
                                                const CanonicalChatResult* final_res = nullptr);

std::string iso8601_utc_now();

}  // namespace axd::server
