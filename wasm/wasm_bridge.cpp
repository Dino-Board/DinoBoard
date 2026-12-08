// DinoBoard WebAssembly C++ bridge.
//
// Compiles the C++17 game engine (core + search + all web-enabled games) into
// a browser-local WASM module. Neural network inference (policy/value +
// belief) delegates back into the hosting Web Worker's ONNX Runtime Web
// session via Emscripten Asyncify (EM_ASYNC_JS), so the full C++ rules,
// encoders, belief trackers, ISMCTS/Gumbel/ExactBag search, tail solver,
// visibility probes, and StateSerializer run identically in the user's browser
// with zero backend server.

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include "../engine/core/belief_evaluator.h"
#include "../engine/core/belief_tracker.h"
#include "../engine/core/feature_encoder.h"
#include "../engine/core/game_interfaces.h"
#include "../engine/core/game_registry.h"
#include "../engine/core/heuristic.h"
#include "../engine/core/masked_state.h"
#include "../engine/core/rng_salt.h"
#include "../engine/core/viewer_state.h"
#include "../engine/search/net_mcts.h"
#include "../engine/search/temperature_schedule.h"

using namespace board_ai;

namespace {

// ============================================================================
// 1. Minimal zero-dependency JSON value / serializer / parser
// ============================================================================

struct JsonVal {
  enum class Type { Null, Bool, Int, Double, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  std::int64_t i = 0;
  double d = 0.0;
  std::string s;
  std::vector<JsonVal> arr;
  std::map<std::string, JsonVal> obj;

  static JsonVal make_null() { return JsonVal{}; }
  static JsonVal make_bool(bool v) {
    JsonVal j; j.type = Type::Bool; j.b = v; return j;
  }
  static JsonVal make_int(std::int64_t v) {
    JsonVal j; j.type = Type::Int; j.i = v; return j;
  }
  static JsonVal make_double(double v) {
    JsonVal j; j.type = Type::Double; j.d = v; return j;
  }
  static JsonVal make_string(std::string v) {
    JsonVal j; j.type = Type::String; j.s = std::move(v); return j;
  }
  static JsonVal make_array() {
    JsonVal j; j.type = Type::Array; return j;
  }
  static JsonVal make_object() {
    JsonVal j; j.type = Type::Object; return j;
  }
};

static bool json_equal(const JsonVal& a, const JsonVal& b) {
  if (a.type != b.type) {
    // Allow int == double comparison? Keep strict type parity with Python `a.get_type().is(b.get_type())`.
    return false;
  }
  switch (a.type) {
    case JsonVal::Type::Null:   return true;
    case JsonVal::Type::Bool:   return a.b == b.b;
    case JsonVal::Type::Int:    return a.i == b.i;
    case JsonVal::Type::Double: return a.d == b.d;
    case JsonVal::Type::String: return a.s == b.s;
    case JsonVal::Type::Array:
      if (a.arr.size() != b.arr.size()) return false;
      for (size_t k = 0; k < a.arr.size(); ++k) {
        if (!json_equal(a.arr[k], b.arr[k])) return false;
      }
      return true;
    case JsonVal::Type::Object:
      if (a.obj.size() != b.obj.size()) return false;
      for (const auto& [k, v] : a.obj) {
        auto it = b.obj.find(k);
        if (it == b.obj.end() || !json_equal(v, it->second)) return false;
      }
      return true;
  }
  return false;
}

// Mirrors py_session.cpp::keep_agreeing_leaves exactly.
static JsonVal keep_agreeing_leaves(const JsonVal& a, const JsonVal& b) {
  if (a.type == JsonVal::Type::Object && b.type == JsonVal::Type::Object) {
    JsonVal out = JsonVal::make_object();
    for (const auto& [k, v] : a.obj) {
      auto it = b.obj.find(k);
      out.obj[k] = (it != b.obj.end()) ? keep_agreeing_leaves(v, it->second) : JsonVal::make_null();
    }
    for (const auto& [k, _] : b.obj) {
      if (a.obj.find(k) == a.obj.end()) out.obj[k] = JsonVal::make_null();
    }
    return out;
  }
  if (a.type == JsonVal::Type::Array && b.type == JsonVal::Type::Array) {
    if (a.arr.size() != b.arr.size()) return JsonVal::make_null();
    JsonVal out = JsonVal::make_array();
    out.arr.reserve(a.arr.size());
    for (size_t k = 0; k < a.arr.size(); ++k) {
      out.arr.push_back(keep_agreeing_leaves(a.arr[k], b.arr[k]));
    }
    return out;
  }
  if (json_equal(a, b)) return a;
  return JsonVal::make_null();
}

static JsonVal any_to_json(const std::any& val);

static JsonVal any_map_to_json(const AnyMap& m) {
  JsonVal out = JsonVal::make_object();
  for (const auto& [k, v] : m) {
    out.obj[k] = any_to_json(v);
  }
  return out;
}

static JsonVal any_to_json(const std::any& val) {
  if (!val.has_value()) return JsonVal::make_null();
  if (val.type() == typeid(int)) return JsonVal::make_int(std::any_cast<int>(val));
  if (val.type() == typeid(std::int64_t)) return JsonVal::make_int(std::any_cast<std::int64_t>(val));
  if (val.type() == typeid(std::uint32_t)) return JsonVal::make_int(static_cast<std::int64_t>(std::any_cast<std::uint32_t>(val)));
  if (val.type() == typeid(std::uint64_t)) return JsonVal::make_int(static_cast<std::int64_t>(std::any_cast<std::uint64_t>(val)));
  if (val.type() == typeid(float)) return JsonVal::make_double(static_cast<double>(std::any_cast<float>(val)));
  if (val.type() == typeid(double)) return JsonVal::make_double(std::any_cast<double>(val));
  if (val.type() == typeid(bool)) return JsonVal::make_bool(std::any_cast<bool>(val));
  if (val.type() == typeid(std::string)) return JsonVal::make_string(std::any_cast<std::string>(val));
  if (val.type() == typeid(std::vector<int>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<int>&>(val);
    arr.arr.reserve(vec.size());
    for (int x : vec) arr.arr.push_back(JsonVal::make_int(x));
    return arr;
  }
  if (val.type() == typeid(std::vector<float>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<float>&>(val);
    arr.arr.reserve(vec.size());
    for (float x : vec) arr.arr.push_back(JsonVal::make_double(static_cast<double>(x)));
    return arr;
  }
  if (val.type() == typeid(std::vector<double>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<double>&>(val);
    arr.arr.reserve(vec.size());
    for (double x : vec) arr.arr.push_back(JsonVal::make_double(x));
    return arr;
  }
  if (val.type() == typeid(std::vector<std::string>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<std::string>&>(val);
    arr.arr.reserve(vec.size());
    for (const auto& s : vec) arr.arr.push_back(JsonVal::make_string(s));
    return arr;
  }
  if (val.type() == typeid(std::vector<std::vector<int>>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<std::vector<int>>&>(val);
    arr.arr.reserve(vec.size());
    for (const auto& inner : vec) {
      JsonVal sub = JsonVal::make_array();
      sub.arr.reserve(inner.size());
      for (int x : inner) sub.arr.push_back(JsonVal::make_int(x));
      arr.arr.push_back(std::move(sub));
    }
    return arr;
  }
  if (val.type() == typeid(std::vector<std::any>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<std::any>&>(val);
    arr.arr.reserve(vec.size());
    for (const auto& item : vec) arr.arr.push_back(any_to_json(item));
    return arr;
  }
  if (val.type() == typeid(std::vector<AnyMap>)) {
    JsonVal arr = JsonVal::make_array();
    const auto& vec = std::any_cast<const std::vector<AnyMap>&>(val);
    arr.arr.reserve(vec.size());
    for (const auto& item : vec) arr.arr.push_back(any_map_to_json(item));
    return arr;
  }
  if (val.type() == typeid(AnyMap)) {
    return any_map_to_json(std::any_cast<const AnyMap&>(val));
  }
  throw std::runtime_error(std::string("any_to_json: unsupported type: ") + val.type().name());
}

static void json_escape_into(const std::string& s, std::string& out) {
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
}

static void json_stringify_into(const JsonVal& v, std::string& out) {
  switch (v.type) {
    case JsonVal::Type::Null:
      out += "null";
      return;
    case JsonVal::Type::Bool:
      out += (v.b ? "true" : "false");
      return;
    case JsonVal::Type::Int:
      out += std::to_string(v.i);
      return;
    case JsonVal::Type::Double: {
      if (!std::isfinite(v.d)) {
        out += "null";
      } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.10g", v.d);
        out += buf;
      }
      return;
    }
    case JsonVal::Type::String:
      json_escape_into(v.s, out);
      return;
    case JsonVal::Type::Array:
      out.push_back('[');
      for (size_t k = 0; k < v.arr.size(); ++k) {
        if (k > 0) out.push_back(',');
        json_stringify_into(v.arr[k], out);
      }
      out.push_back(']');
      return;
    case JsonVal::Type::Object:
      out.push_back('{');
      bool first = true;
      for (const auto& [k, val] : v.obj) {
        if (!first) out.push_back(',');
        first = false;
        json_escape_into(k, out);
        out.push_back(':');
        json_stringify_into(val, out);
      }
      out.push_back('}');
      return;
  }
}

static std::string json_stringify(const JsonVal& v) {
  std::string out;
  out.reserve(512);
  json_stringify_into(v, out);
  return out;
}

static char* dup_cstr(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (!p) return nullptr;
  std::memcpy(p, s.data(), s.size() + 1);
  return p;
}

// Minimal recursive-descent JSON parser for MCTS config objects.
struct JsonParser {
  const char* p;
  void skip_ws() {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
  }
  JsonVal parse() {
    skip_ws();
    if (!*p) return JsonVal::make_null();
    if (*p == '{') return parse_obj();
    if (*p == '[') return parse_arr();
    if (*p == '"') return JsonVal::make_string(parse_str());
    if (*p == 't' && std::strncmp(p, "true", 4) == 0) { p += 4; return JsonVal::make_bool(true); }
    if (*p == 'f' && std::strncmp(p, "false", 5) == 0) { p += 5; return JsonVal::make_bool(false); }
    if (*p == 'n' && std::strncmp(p, "null", 4) == 0) { p += 4; return JsonVal::make_null(); }
    return parse_num();
  }
  std::string parse_str() {
    ++p; // '"'
    std::string out;
    while (*p && *p != '"') {
      if (*p == '\\' && p[1]) {
        ++p;
        switch (*p) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(*p); break;
        }
        ++p;
      } else {
        out.push_back(*p++);
      }
    }
    if (*p == '"') ++p;
    return out;
  }
  JsonVal parse_num() {
    const char* start = p;
    if (*p == '-') ++p;
    while (*p >= '0' && *p <= '9') ++p;
    bool is_float = false;
    if (*p == '.') { is_float = true; ++p; while (*p >= '0' && *p <= '9') ++p; }
    if (*p == 'e' || *p == 'E') {
      is_float = true; ++p;
      if (*p == '+' || *p == '-') ++p;
      while (*p >= '0' && *p <= '9') ++p;
    }
    std::string tok(start, p);
    if (is_float) return JsonVal::make_double(std::strtod(tok.c_str(), nullptr));
    return JsonVal::make_int(std::strtoll(tok.c_str(), nullptr, 10));
  }
  JsonVal parse_arr() {
    ++p;
    JsonVal out = JsonVal::make_array();
    skip_ws();
    if (*p == ']') { ++p; return out; }
    while (*p) {
      out.arr.push_back(parse());
      skip_ws();
      if (*p == ',') { ++p; continue; }
      if (*p == ']') { ++p; break; }
      break;
    }
    return out;
  }
  JsonVal parse_obj() {
    ++p;
    JsonVal out = JsonVal::make_object();
    skip_ws();
    if (*p == '}') { ++p; return out; }
    while (*p) {
      skip_ws();
      if (*p != '"') break;
      std::string k = parse_str();
      skip_ws();
      if (*p == ':') ++p;
      out.obj[std::move(k)] = parse();
      skip_ws();
      if (*p == ',') { ++p; continue; }
      if (*p == '}') { ++p; break; }
      break;
    }
    return out;
  }
};

static JsonVal json_parse(const char* s) {
  if (!s) return JsonVal::make_object();
  JsonParser parser{s};
  return parser.parse();
}

static bool json_as_bool(const JsonVal& obj, const char* key, bool def) {
  auto it = obj.obj.find(key);
  if (it == obj.obj.end()) return def;
  if (it->second.type == JsonVal::Type::Bool) return it->second.b;
  if (it->second.type == JsonVal::Type::Int) return it->second.i != 0;
  return def;
}

static int json_as_int(const JsonVal& obj, const char* key, int def) {
  auto it = obj.obj.find(key);
  if (it == obj.obj.end()) return def;
  if (it->second.type == JsonVal::Type::Int) return static_cast<int>(it->second.i);
  if (it->second.type == JsonVal::Type::Double) return static_cast<int>(it->second.d);
  return def;
}

static double json_as_double(const JsonVal& obj, const char* key, double def) {
  auto it = obj.obj.find(key);
  if (it == obj.obj.end()) return def;
  if (it->second.type == JsonVal::Type::Double) return it->second.d;
  if (it->second.type == JsonVal::Type::Int) return static_cast<double>(it->second.i);
  return def;
}

static std::string json_as_string(const JsonVal& obj, const char* key, const char* def) {
  auto it = obj.obj.find(key);
  if (it == obj.obj.end() || it->second.type != JsonVal::Type::String) return def;
  return it->second.s;
}

// ============================================================================
// 2. JS Asyncify / Native ONNX Bridge Hooks
// ============================================================================

#ifdef __EMSCRIPTEN__

EM_ASYNC_JS(int, wasm_eval_policy_value, (
    int session_handle,
    const float* feat_ptr,
    int feat_len,
    float* out_logits,
    int logits_cap,
    float* out_values,
    int values_cap), {
  if (typeof globalThis.__dinoEvalPolicyValue !== 'function') {
    throw new Error('__dinoEvalPolicyValue hook not registered in worker');
  }
  return await globalThis.__dinoEvalPolicyValue(
      session_handle, feat_ptr, feat_len, out_logits, logits_cap, out_values, values_cap);
});

EM_ASYNC_JS(int, wasm_eval_belief, (
    int session_handle,
    const float* feat_ptr,
    int feat_len,
    const float* prefix_ptr,
    int prefix_len,
    int rows,
    float* out_logits,
    int logits_cap), {
  if (typeof globalThis.__dinoEvalBelief !== 'function') {
    throw new Error('__dinoEvalBelief hook not registered in worker');
  }
  return await globalThis.__dinoEvalBelief(
      session_handle, feat_ptr, feat_len, prefix_ptr, prefix_len, rows, out_logits, logits_cap);
});

#else

using NativePVHook = int (*)(int, const float*, int, float*, int, float*, int);
using NativeBeliefHook = int (*)(int, const float*, int, const float*, int, int, float*, int);
static NativePVHook g_native_pv_hook = nullptr;
static NativeBeliefHook g_native_belief_hook = nullptr;

static int wasm_eval_policy_value(
    int session_handle, const float* feat_ptr, int feat_len,
    float* out_logits, int logits_cap, float* out_values, int values_cap) {
  if (!g_native_pv_hook) throw std::runtime_error("native PV hook not set");
  return g_native_pv_hook(session_handle, feat_ptr, feat_len, out_logits, logits_cap, out_values, values_cap);
}

static int wasm_eval_belief(
    int session_handle, const float* feat_ptr, int feat_len,
    const float* prefix_ptr, int prefix_len, int rows,
    float* out_logits, int logits_cap) {
  if (!g_native_belief_hook) throw std::runtime_error("native belief hook not set");
  return g_native_belief_hook(session_handle, feat_ptr, feat_len, prefix_ptr, prefix_len, rows, out_logits, logits_cap);
}

#endif

// ============================================================================
// 3. WasmPolicyValueEvaluator & WasmBeliefEvaluator
// ============================================================================

static void masked_softmax(
    const std::vector<float>& logits,
    const std::vector<float>& mask,
    const std::vector<ActionId>& legal_actions,
    std::vector<float>* out) {
  out->assign(legal_actions.size(), 0.0f);
  if (legal_actions.empty()) throw std::runtime_error("masked_softmax: empty legal_actions");
  float max_logit = -std::numeric_limits<float>::infinity();
  for (ActionId a : legal_actions) {
    const int idx = static_cast<int>(a);
    if (idx < 0 || idx >= static_cast<int>(logits.size()) || idx >= static_cast<int>(mask.size())) {
      throw std::runtime_error("masked_softmax: action out of bounds");
    }
    if (mask[idx] <= 0.0f || !std::isfinite(logits[idx])) {
      throw std::runtime_error("masked_softmax: masked or non-finite legal action");
    }
    max_logit = std::max(max_logit, logits[idx]);
  }
  float z = 0.0f;
  for (size_t i = 0; i < legal_actions.size(); ++i) {
    const float e = std::exp(logits[static_cast<size_t>(legal_actions[i])] - max_logit);
    (*out)[i] = e;
    z += e;
  }
  if (!std::isfinite(z) || z <= 1e-9f) {
    throw std::runtime_error("masked_softmax: zero softmax mass");
  }
  for (float& x : *out) x /= z;
}

class WasmPolicyValueEvaluator final : public search::IPolicyValueEvaluator {
 public:
  WasmPolicyValueEvaluator(int session_handle, const IFeatureEncoder* encoder)
      : session_handle_(session_handle), encoder_(encoder) {}

  bool evaluate(
      const IGameState& masked_state,
      int perspective_player,
      const IBeliefTracker* tracker,
      const std::vector<ActionId>& legal_actions,
      std::vector<float>* priors,
      std::vector<float>* values) const override {
    std::vector<float> features;
    std::vector<float> legal_mask;
    if (!encoder_->encode_with_masked(masked_state, perspective_player, tracker,
                                      legal_actions, &features, &legal_mask)) {
      throw std::runtime_error("WasmPolicyValueEvaluator: encode_with_masked failed");
    }
    return evaluate_with_features(features, masked_state.num_players(),
                                  perspective_player, legal_actions, legal_mask,
                                  priors, values);
  }

  bool evaluate_with_features(
      const std::vector<float>& features,
      int num_players,
      int perspective_player,
      const std::vector<ActionId>& legal_actions,
      const std::vector<float>& legal_mask,
      std::vector<float>* priors,
      std::vector<float>* values) const override {
    if (!encoder_->valid_feature_length(features.size())) {
      throw std::runtime_error("WasmPolicyValueEvaluator: invalid feature length");
    }
    std::vector<float> padded;
    const std::vector<float>* input_features = &features;
    if (encoder_->variable_tokens()) {
      const auto token_dim = static_cast<std::size_t>(encoder_->token_layout()->token_dim);
      const int tokens = padded_token_count(static_cast<int>(features.size() / token_dim));
      padded.assign(static_cast<std::size_t>(tokens) * token_dim, 0.0f);
      std::copy(features.begin(), features.end(), padded.begin());
      input_features = &padded;
    }

    const int logits_cap = std::max<int>(static_cast<int>(legal_mask.size()), 4096);
    std::vector<float> logits(static_cast<size_t>(logits_cap), 0.0f);
    std::vector<float> raw_values(static_cast<size_t>(std::max(num_players, 8)), 0.0f);

    const int policy_len = wasm_eval_policy_value(
        session_handle_,
        input_features->data(),
        static_cast<int>(input_features->size()),
        logits.data(),
        logits_cap,
        raw_values.data(),
        static_cast<int>(raw_values.size()));
    if (policy_len <= 0) {
      throw std::runtime_error("WasmPolicyValueEvaluator: JS ONNX evaluation failed");
    }
    logits.resize(static_cast<size_t>(policy_len));

    values->assign(static_cast<size_t>(num_players), 0.0f);
    for (int i = 0; i < num_players; ++i) {
      if (!std::isfinite(raw_values[static_cast<size_t>(i)])) {
        throw std::runtime_error("WasmPolicyValueEvaluator: non-finite value");
      }
      const int abs_player = (perspective_player + i) % num_players;
      (*values)[static_cast<size_t>(abs_player)] = raw_values[static_cast<size_t>(i)];
    }

    masked_softmax(logits, legal_mask, legal_actions, priors);
    return true;
  }

 private:
  int session_handle_;
  const IFeatureEncoder* encoder_;
};

class WasmBeliefEvaluator final : public IBeliefEvaluator {
 public:
  explicit WasmBeliefEvaluator(int session_handle) : session_handle_(session_handle) {}

  bool evaluate(const std::vector<float>& features, std::vector<float>* logits) const override {
    run(features, nullptr, 1, logits);
    return true;
  }

  void evaluate_steps(
      const std::vector<float>& features,
      const std::vector<float>& prefixes,
      int rows,
      std::vector<float>* logits) const override {
    if (rows <= 0 || prefixes.empty() || prefixes.size() % static_cast<size_t>(rows) != 0) {
      throw std::runtime_error("WasmBeliefEvaluator: invalid prefixes/rows");
    }
    run(features, &prefixes, rows, logits);
  }

 private:
  void run(const std::vector<float>& features,
           const std::vector<float>* prefixes,
           int rows,
           std::vector<float>* logits) const {
    const int cap = std::max(rows * 512, 4096);
    logits->assign(static_cast<size_t>(cap), 0.0f);
    const int out_n = wasm_eval_belief(
        session_handle_,
        features.data(),
        static_cast<int>(features.size()),
        prefixes ? prefixes->data() : nullptr,
        prefixes ? static_cast<int>(prefixes->size()) : 0,
        rows,
        logits->data(),
        cap);
    if (out_n <= 0) {
      throw std::runtime_error("WasmBeliefEvaluator: JS belief evaluation failed");
    }
    logits->resize(static_cast<size_t>(out_n));
  }

  int session_handle_;
};

// ============================================================================
// 4. WasmGameSession (mirrors bindings/py_session.cpp::GameSessionWrapper)
// ============================================================================

struct WasmGameSession {
  int handle = 0;
  std::string game_id;
  std::uint64_t seed = 0;
  std::mt19937_64 step_rng;
  std::uint64_t ply_count = 0;

  std::unique_ptr<GameBundle> bundle;
  std::vector<std::unique_ptr<IGameState>> ai_views;
  std::vector<std::unique_ptr<IBeliefTracker>> ai_trackers;
  std::vector<std::unique_ptr<IFeatureEncoder>> ai_encoders;
  std::vector<std::unique_ptr<WasmPolicyValueEvaluator>> ai_evaluators;
  std::unique_ptr<WasmBeliefEvaluator> belief_evaluator;

  bool has_policy_model = false;
  bool has_belief_model = false;

  bool ts_enabled = false;
  int ts_depth_limit = 10;
  std::int64_t ts_node_budget = 200000;
  float ts_auxiliary_weight = 0.0f;

  WasmGameSession(int h, std::string gid, std::uint64_t s, bool has_pv, bool has_bel)
      : handle(h), game_id(std::move(gid)), seed(s),
        step_rng(board_ai::rng::derive_subseed(s, "session.step", 0)),
        has_policy_model(has_pv), has_belief_model(has_bel) {
    bundle = std::make_unique<GameBundle>(GameRegistry::instance().create_game(game_id, seed));
    if (has_belief_model && bundle->belief_feature_extractor) {
      belief_evaluator = std::make_unique<WasmBeliefEvaluator>(handle);
    }
    const int n = bundle->state->num_players();
    ai_views.resize(static_cast<size_t>(n));
    ai_trackers.resize(static_cast<size_t>(n));
    ai_encoders.resize(static_cast<size_t>(n));
    ai_evaluators.resize(static_cast<size_t>(n));
    for (int p = 0; p < n; ++p) {
      auto extra = GameRegistry::instance().create_game(game_id, seed);
      ai_trackers[p] = std::move(extra.belief_tracker);
      ai_encoders[p] = std::move(extra.encoder);
      ai_views[p] = make_masked_state(*bundle->state, bundle->state->schema_ref(), p);
      if (ai_trackers[p]) {
        ai_trackers[p]->init(*ai_views[p], p, AnyMap{});
      }
      if (has_policy_model && ai_encoders[p]) {
        ai_evaluators[p] = std::make_unique<WasmPolicyValueEvaluator>(handle, ai_encoders[p].get());
      }
    }
  }

  void advance_ai_view(int p, const IGameState& truth_before, ActionId action) {
    if (p < 0 || p >= static_cast<int>(ai_views.size()) || !ai_views[p]) return;
    const int actor = truth_before.current_player();
    const ActionId observed = bundle->rules->public_action(truth_before, action);
    if (!bundle->public_event_extractor) {
      const std::uint64_t view_step_seed = board_ai::rng::derive_subseed(
          seed, "session.view_step",
          ply_count * 17ULL + static_cast<std::uint64_t>(p));
      std::mt19937_64 view_rng(view_step_seed);
      bundle->rules->do_action_fast(*ai_views[p], action, view_rng);
      if (ai_trackers[p]) ai_trackers[p]->observe_public_event(actor, observed, {});
      return;
    }
    PublicEventTrace trace = bundle->public_event_extractor(
        truth_before, action, *bundle->state, p);
    ai_views[p]->begin_step_for_session_observe();
    if (bundle->public_state_applier && !trace.public_snapshot.empty()) {
      bundle->public_state_applier(*ai_views[p], trace.public_snapshot, p);
    }
    if (ai_trackers[p]) ai_trackers[p]->observe_public_event(actor, observed, trace.events);
  }

  JsonVal serialize_full_state() const {
    return any_map_to_json(bundle->state_serializer(*bundle->state));
  }

  JsonVal serialize_public_state(int viewer) const {
    viz::ViewerProbes probes = viz::make_viewer_probes(*bundle->state, viewer);
    JsonVal ja = any_map_to_json(bundle->state_serializer(*probes.a));
    JsonVal jb = any_map_to_json(bundle->state_serializer(*probes.b));
    JsonVal out = JsonVal::make_object();
    for (const auto& [k, v] : ja.obj) {
      if (!k.empty() && k[0] == '_') continue;
      auto it = jb.obj.find(k);
      out.obj[k] = (it != jb.obj.end()) ? keep_agreeing_leaves(v, it->second) : JsonVal::make_null();
    }
    for (const auto& [k, _] : jb.obj) {
      if (!k.empty() && k[0] == '_') continue;
      if (ja.obj.find(k) == ja.obj.end()) out.obj[k] = JsonVal::make_null();
    }
    if (out.obj.count("current_player")) out.obj["current_player"] = JsonVal::make_int(bundle->state->current_player());
    if (out.obj.count("is_terminal")) out.obj["is_terminal"] = JsonVal::make_bool(bundle->state->is_terminal());
    if (out.obj.count("winner")) out.obj["winner"] = JsonVal::make_int(bundle->state->winner());
    return out;
  }

  static bool covers(const JsonVal& mine, const JsonVal& theirs) {
    if (theirs.type == JsonVal::Type::Object) {
      if (mine.type != JsonVal::Type::Object) return false;
      for (const auto& [k, tv] : theirs.obj) {
        auto it = mine.obj.find(k);
        if (it == mine.obj.end() || !covers(it->second, tv)) return false;
      }
      return true;
    }
    if (theirs.type == JsonVal::Type::Array) {
      if (mine.type != JsonVal::Type::Array || mine.arr.size() != theirs.arr.size()) return false;
      for (size_t i = 0; i < theirs.arr.size(); ++i) {
        if (!covers(mine.arr[i], theirs.arr[i])) return false;
      }
      return true;
    }
    return theirs.type == JsonVal::Type::Null || json_equal(mine, theirs);
  }

  bool actor_is_opaque(int viewer) const {
    if (bundle->state->is_terminal()) return false;
    const int actor = bundle->state->current_player();
    if (actor < 0 || actor == viewer || !viz::seat_sees_more_than(*bundle->state, actor, viewer)) {
      return false;
    }
    // Splendor fully serializes private slots, matching platform/game_service/visibility.py.
    if (game_id.rfind("splendor", 0) == 0) {
      return !covers(serialize_public_state(viewer), serialize_public_state(actor));
    }
    return true;
  }

  JsonVal action_info_json(ActionId a) const {
    if (!bundle->action_descriptor) {
      JsonVal d = JsonVal::make_object();
      d.obj["action_id"] = JsonVal::make_int(a);
      return d;
    }
    return any_map_to_json(bundle->action_descriptor(a));
  }

  JsonVal snapshot_json(int viewer) const {
    JsonVal out = JsonVal::make_object();
    const bool term = bundle->state->is_terminal();
    const bool opaque = actor_is_opaque(viewer);
    out.obj["current_player"] = JsonVal::make_int(bundle->state->current_player());
    out.obj["is_terminal"] = JsonVal::make_bool(term);
    out.obj["is_turn_start"] = JsonVal::make_bool(bundle->state->is_turn_start());
    out.obj["winner"] = JsonVal::make_int(bundle->state->winner());
    out.obj["num_players"] = JsonVal::make_int(bundle->state->num_players());
    out.obj["state"] = term ? serialize_full_state() : serialize_public_state(viewer);

    JsonVal winners = JsonVal::make_array();
    JsonVal losers = JsonVal::make_array();
    if (term) {
      for (int w : bundle->state->winners()) winners.arr.push_back(JsonVal::make_int(w));
      for (int l : bundle->state->losers()) losers.arr.push_back(JsonVal::make_int(l));
    }
    out.obj["winners"] = std::move(winners);
    out.obj["losers"] = std::move(losers);

    JsonVal legal = JsonVal::make_array();
    if (!opaque && !term) {
      for (ActionId a : bundle->rules->legal_actions(*bundle->state)) {
        legal.arr.push_back(JsonVal::make_int(a));
      }
    }
    out.obj["legal_actions"] = std::move(legal);
    out.obj["legal_actions_hidden"] = JsonVal::make_bool(opaque);
    out.obj["opaque"] = JsonVal::make_bool(opaque);
    return out;
  }

  JsonVal apply_action_with_trace(ActionId action, int viewer) {
    const int actor = bundle->state->current_player();
    auto state_before = bundle->state->clone_state();
    const ActionId pub_action = bundle->rules->public_action(*state_before, action);
    bundle->rules->do_action_fast(*bundle->state, action, step_rng);

    JsonVal events_json = JsonVal::make_array();
    if (bundle->public_event_extractor) {
      PublicEventTrace trace = bundle->public_event_extractor(
          *state_before, action, *bundle->state, viewer);
      for (const auto& [kind, payload] : trace.events) {
        JsonVal ev = JsonVal::make_object();
        ev.obj["kind"] = JsonVal::make_string(kind);
        ev.obj["payload"] = any_map_to_json(payload);
        events_json.arr.push_back(std::move(ev));
      }
    }
    if (bundle->belief_tracker) {
      PublicEventTrace tr;
      if (bundle->public_event_extractor) {
        tr = bundle->public_event_extractor(*state_before, action, *bundle->state, actor);
      }
      bundle->belief_tracker->observe_public_event(actor, pub_action, tr.events);
    }
    for (int p = 0; p < static_cast<int>(ai_views.size()); ++p) {
      advance_ai_view(p, *state_before, action);
    }
    ++ply_count;

    JsonVal out = JsonVal::make_object();
    out.obj["public_action"] = JsonVal::make_int(pub_action);
    out.obj["public_action_info"] = action_info_json(pub_action);
    out.obj["events"] = std::move(events_json);
    out.obj["snapshot"] = snapshot_json(viewer);
    return out;
  }

  JsonVal run_mcts(const JsonVal& cfg) {
    const int cp = bundle->state->current_player();
    const IGameRules& rules = *bundle->rules;
    const IGameState* search_state = ai_views[static_cast<size_t>(cp)].get();
    const search::IPolicyValueEvaluator* eval_ptr = ai_evaluators[static_cast<size_t>(cp)].get();
    IBeliefTracker* search_bt = ai_trackers[static_cast<size_t>(cp)].get();

    const auto legal = rules.legal_actions(*search_state);
    if (legal.empty()) return JsonVal::make_object();
    if (!eval_ptr) throw std::runtime_error("run_mcts: no policy model loaded");

    search::NetMctsConfig mcts_cfg{};
    mcts_cfg.simulations = json_as_int(cfg, "simulations", 100);
    mcts_cfg.world_cap = json_as_int(cfg, "world_cap", 0);
    mcts_cfg.c_puct = static_cast<float>(json_as_double(cfg, "c_puct", 1.4));
    mcts_cfg.cover_root_edges = json_as_bool(cfg, "cover_root_edges", false);
    mcts_cfg.top_k = json_as_int(cfg, "top_k", 0);
    mcts_cfg.leaf_batch_size = 1;
    if (cfg.obj.count("fpu_reduction") && cfg.obj.at("fpu_reduction").type != JsonVal::Type::Null) {
      mcts_cfg.fpu_reduction = static_cast<float>(json_as_double(cfg, "fpu_reduction", 0.0));
    }
    const std::string opp_sel = json_as_string(cfg, "opponent_selection", "puct");
    mcts_cfg.opponent_selection = (opp_sel == "prior" || opp_sel == "frozen_prior")
        ? search::OpponentSelection::kFrozenPrior
        : search::OpponentSelection::kPuct;

    if (cfg.obj.count("search") && cfg.obj.at("search").type == JsonVal::Type::Object) {
      const auto& sObj = cfg.obj.at("search");
      mcts_cfg.search_spec.algorithm = json_as_string(sObj, "algorithm", "puct");
      JsonVal paramsObj = JsonVal::make_object();
      for (const auto& [k, v] : sObj.obj) {
        if (k == "algorithm") continue;
        paramsObj.obj[k] = v;
      }
      if (!paramsObj.obj.empty()) {
        mcts_cfg.search_spec.params_json = json_stringify(paramsObj);
      }
    }

    if (search_bt) mcts_cfg.root_belief_tracker = search_bt;
    if (bundle->belief_feature_extractor && belief_evaluator) {
      mcts_cfg.belief_extractor = bundle->belief_feature_extractor.get();
      mcts_cfg.belief_evaluator = belief_evaluator.get();
    }
    if (bundle->events_only_extractor) {
      mcts_cfg.events_only_extractor = bundle->events_only_extractor;
    }

    if (ts_enabled && bundle->tail_solver) {
      bool try_ts = bundle->tail_solve_trigger
          ? bundle->tail_solve_trigger(*search_state, static_cast<int>(ply_count))
          : true;
      if (try_ts) {
        mcts_cfg.tail_solve_enabled = true;
        mcts_cfg.tail_solve_config.depth_limit = ts_depth_limit;
        mcts_cfg.tail_solve_config.node_budget = ts_node_budget;
        mcts_cfg.tail_solve_config.auxiliary_weight = ts_auxiliary_weight;
        mcts_cfg.tail_solver = bundle->tail_solver.get();
      }
    }

    const double temperature = json_as_double(cfg, "temperature", 0.0);
    search::NetMcts mcts(mcts_cfg);
    search::NetMctsStats stats{};
    const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(seed, "session.mcts", ply_count);
    mcts.search_root(*search_state, rules, *bundle->value_model, *eval_ptr, &stats, mcts_seed);

    const std::uint64_t action_seed = mcts_seed ^ 0xBF58476D1CE4E5B9ULL;
    const ActionId chosen = search::choose_root_action(
        stats, temperature, action_seed, mcts_cfg.top_k, legal[0]);

    JsonVal out = JsonVal::make_object();
    out.obj["action"] = JsonVal::make_int(chosen);
    out.obj["action_info"] = action_info_json(chosen);

    JsonVal st = JsonVal::make_object();
    st.obj["simulations"] = JsonVal::make_int(stats.simulations_done);
    st.obj["best_value"] = JsonVal::make_double(stats.best_action_value);
    st.obj["tail_solved"] = JsonVal::make_bool(stats.tail_solved);
    const char* ts_outcome_str = "unknown";
    if (stats.tail_solve_outcome == search::TailSolveOutcome::kProvenWin) ts_outcome_str = "win";
    else if (stats.tail_solve_outcome == search::TailSolveOutcome::kProvenLoss) ts_outcome_str = "loss";
    else if (stats.tail_solve_outcome == search::TailSolveOutcome::kProvenDraw) ts_outcome_str = "draw";
    st.obj["tail_solve_outcome"] = JsonVal::make_string(ts_outcome_str);

    JsonVal rv = JsonVal::make_array();
    for (double v : stats.root_values) rv.arr.push_back(JsonVal::make_double(v));
    st.obj["root_values"] = std::move(rv);

    JsonVal av = JsonVal::make_object();
    JsonVal ra = JsonVal::make_array();
    JsonVal rav = JsonVal::make_array();
    for (size_t ei = 0; ei < stats.root_actions.size(); ++ei) {
      ra.arr.push_back(JsonVal::make_int(stats.root_actions[ei]));
      if (ei < stats.root_action_visits.size()) {
        rav.arr.push_back(JsonVal::make_int(stats.root_action_visits[ei]));
      }
      if (ei < stats.root_edge_values.size()) {
        JsonVal vals = JsonVal::make_array();
        for (double v : stats.root_edge_values[ei]) vals.arr.push_back(JsonVal::make_double(v));
        av.obj[std::to_string(static_cast<int>(stats.root_actions[ei]))] = std::move(vals);
      }
    }
    st.obj["action_values"] = std::move(av);
    st.obj["root_actions"] = std::move(ra);
    st.obj["root_action_visits"] = std::move(rav);
    out.obj["stats"] = std::move(st);
    return out;
  }

  JsonVal run_heuristic(const std::string& selector_name, double temperature) {
    const int cp = bundle->state->current_player();
    const IGameRules& rules = *bundle->rules;
    const IGameState* view = ai_views[static_cast<size_t>(cp)].get();
    const IBeliefTracker* tracker = ai_trackers[static_cast<size_t>(cp)].get();
    const auto legal = rules.legal_actions(*view);
    if (legal.empty()) return JsonVal::make_object();

    const std::uint64_t h_seed = board_ai::rng::derive_subseed(seed, "session.heur", ply_count);
    ActionId chosen = legal[0];

    if (bundle->heuristics.has(selector_name)) {
      const IHeuristic& heur = bundle->heuristics.get(selector_name);
      auto masked = make_masked_state(*view, view->schema_ref(), cp);
      HeuristicResult res = heur.pick(*masked, tracker, rules, h_seed);
      if (!res.actions.empty() && res.actions.size() == res.scores.size()) {
        std::mt19937_64 rng(h_seed ^ 0x9E3779B97F4A7C15ULL);
        if (temperature <= 1e-9) {
          double best = -std::numeric_limits<double>::infinity();
          std::vector<size_t> ties;
          for (size_t i = 0; i < res.scores.size(); ++i) {
            if (res.scores[i] > best + 1e-12) { best = res.scores[i]; ties = {i}; }
            else if (res.scores[i] >= best - 1e-12) { ties.push_back(i); }
          }
          chosen = res.actions[ties[rng() % ties.size()]];
        } else {
          double max_s = *std::max_element(res.scores.begin(), res.scores.end());
          std::vector<double> w(res.scores.size(), 0.0);
          double sum = 0.0;
          for (size_t i = 0; i < res.scores.size(); ++i) {
            w[i] = std::exp((res.scores[i] - max_s) / temperature);
            sum += w[i];
          }
          std::uniform_real_distribution<double> dist(0.0, sum);
          double r = dist(rng);
          size_t pick = w.size() - 1;
          for (size_t i = 0; i < w.size(); ++i) {
            r -= w[i];
            if (r <= 0.0) { pick = i; break; }
          }
          chosen = res.actions[pick];
        }
      }
    } else {
      std::mt19937_64 rng(h_seed);
      chosen = legal[rng() % legal.size()];
    }

    JsonVal out = JsonVal::make_object();
    out.obj["action"] = JsonVal::make_int(chosen);
    out.obj["action_info"] = action_info_json(chosen);
    return out;
  }
};

static int g_next_handle = 1;
static std::unordered_map<int, std::unique_ptr<WasmGameSession>> g_sessions;

static WasmGameSession& require_session(int sid) {
  auto it = g_sessions.find(sid);
  if (it == g_sessions.end()) throw std::runtime_error("unknown session handle");
  return *it->second;
}

static char* wrap_error(const std::exception& e) {
  JsonVal err = JsonVal::make_object();
  err.obj["__error__"] = JsonVal::make_string(e.what());
  return dup_cstr(json_stringify(err));
}

}  // namespace

// ============================================================================
// 5. Exported C API (Emscripten / Native)
// ============================================================================

#ifdef __EMSCRIPTEN__
#define DINO_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define DINO_EXPORT extern "C"
#endif

DINO_EXPORT char* dino_available_games() {
  try {
    JsonVal arr = JsonVal::make_array();
    for (const auto& name : GameRegistry::instance().game_ids()) {
      arr.arr.push_back(JsonVal::make_string(name));
    }
    return dup_cstr(json_stringify(arr));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT int dino_create_session(
    const char* game_id, std::uint32_t seed_lo, std::uint32_t seed_hi,
    int has_policy_model, int has_belief_model) {
  try {
    const std::uint64_t seed = (static_cast<std::uint64_t>(seed_hi) << 32) | seed_lo;
    const int sid = g_next_handle++;
    g_sessions[sid] = std::make_unique<WasmGameSession>(
        sid, std::string(game_id ? game_id : ""), seed,
        has_policy_model != 0, has_belief_model != 0);
    return sid;
  } catch (...) {
    return -1;
  }
}

DINO_EXPORT void dino_destroy_session(int sid) {
  g_sessions.erase(sid);
}

DINO_EXPORT void dino_configure_tail_solve(
    int sid, int enabled, int depth_limit, int node_budget, float aux_weight) {
  auto it = g_sessions.find(sid);
  if (it == g_sessions.end()) return;
  it->second->ts_enabled = (enabled != 0);
  it->second->ts_depth_limit = depth_limit;
  it->second->ts_node_budget = static_cast<std::int64_t>(node_budget);
  it->second->ts_auxiliary_weight = aux_weight;
}

DINO_EXPORT char* dino_get_snapshot(int sid, int viewer) {
  try {
    return dup_cstr(json_stringify(require_session(sid).snapshot_json(viewer)));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT char* dino_get_full_state(int sid) {
  try {
    return dup_cstr(json_stringify(require_session(sid).serialize_full_state()));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT char* dino_get_action_info(int sid, int action_id) {
  try {
    return dup_cstr(json_stringify(require_session(sid).action_info_json(action_id)));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT char* dino_apply_action(int sid, int action_id, int viewer) {
  try {
    return dup_cstr(json_stringify(require_session(sid).apply_action_with_trace(action_id, viewer)));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT char* dino_run_mcts(int sid, const char* cfg_json) {
  try {
    JsonVal cfg = json_parse(cfg_json);
    return dup_cstr(json_stringify(require_session(sid).run_mcts(cfg)));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT char* dino_run_heuristic(int sid, const char* selector_name, double temperature) {
  try {
    return dup_cstr(json_stringify(require_session(sid).run_heuristic(
        selector_name ? std::string(selector_name) : std::string("rule_v1"), temperature)));
  } catch (const std::exception& e) {
    return wrap_error(e);
  }
}

DINO_EXPORT void dino_free_string(char* ptr) {
  std::free(ptr);
}

#ifndef __EMSCRIPTEN__
DINO_EXPORT void dino_set_native_eval_hooks(NativePVHook pv, NativeBeliefHook bel) {
  g_native_pv_hook = pv;
  g_native_belief_hook = bel;
}
#endif
