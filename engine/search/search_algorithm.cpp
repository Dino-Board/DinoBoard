#include "search_algorithm.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "net_mcts.h"

namespace board_ai::search {

namespace {

std::mutex& registry_mutex() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<std::string, std::shared_ptr<const ISearchAlgorithm>>& registry_map() {
  static std::unordered_map<std::string, std::shared_ptr<const ISearchAlgorithm>> m;
  return m;
}

void ensure_builtins_registered() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    detail::register_builtin_tree_searches();
    detail::register_exact_bag_search();
    detail::register_rollout_search();
    detail::register_turn_beam_search();
  });
}

void skip_ws(const std::string& s, size_t& i) {
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

std::string parse_json_string(const std::string& s, size_t& i) {
  if (i >= s.size() || s[i] != '"') {
    throw std::invalid_argument("search params_json: expected string");
  }
  ++i;
  std::string out;
  while (i < s.size()) {
    char c = s[i++];
    if (c == '"') return out;
    if (c == '\\') {
      if (i >= s.size()) throw std::invalid_argument("search params_json: unterminated escape");
      char e = s[i++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'n': out.push_back('\n'); break;
        case 't': out.push_back('\t'); break;
        case 'r': out.push_back('\r'); break;
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  throw std::invalid_argument("search params_json: unterminated string");
}

SearchParamValue parse_json_primitive(const std::string& s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size()) throw std::invalid_argument("search params_json: unexpected end of value");
  if (s[i] == '"') return parse_json_string(s, i);
  if (s.compare(i, 4, "true") == 0) {
    i += 4;
    return true;
  }
  if (s.compare(i, 5, "false") == 0) {
    i += 5;
    return false;
  }
  const size_t start = i;
  if (s[i] == '-' || s[i] == '+') ++i;
  bool is_float = false;
  while (i < s.size()) {
    char c = s[i];
    if (std::isdigit(static_cast<unsigned char>(c))) {
      ++i;
    } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
      is_float = true;
      ++i;
    } else {
      break;
    }
  }
  if (i == start) {
    throw std::invalid_argument(
        std::string("search params_json: unexpected token at '") + s.substr(start, 16) + "'");
  }
  const std::string tok = s.substr(start, i - start);
  char* endp = nullptr;
  if (!is_float) {
    long long v = std::strtoll(tok.c_str(), &endp, 10);
    if (endp != tok.c_str() + tok.size()) {
      throw std::invalid_argument("search params_json: invalid int '" + tok + "'");
    }
    if (v >= std::numeric_limits<int>::min() && v <= std::numeric_limits<int>::max()) {
      return static_cast<int>(v);
    }
    return static_cast<double>(v);
  }
  double dv = std::strtod(tok.c_str(), &endp);
  if (endp != tok.c_str() + tok.size() || !std::isfinite(dv)) {
    throw std::invalid_argument("search params_json: invalid number '" + tok + "'");
  }
  return dv;
}

}  // namespace

SearchParamMap parse_search_params_json(const std::string& json_str) {
  SearchParamMap out;
  size_t i = 0;
  skip_ws(json_str, i);
  if (i == json_str.size()) return out;
  if (json_str[i] != '{') {
    throw std::invalid_argument("search params_json: must be a JSON object");
  }
  ++i;
  skip_ws(json_str, i);
  if (i < json_str.size() && json_str[i] == '}') {
    ++i;
    skip_ws(json_str, i);
    if (i != json_str.size()) {
      throw std::invalid_argument("search params_json: trailing characters after '}'");
    }
    return out;
  }
  while (true) {
    skip_ws(json_str, i);
    std::string key = parse_json_string(json_str, i);
    skip_ws(json_str, i);
    if (i >= json_str.size() || json_str[i] != ':') {
      throw std::invalid_argument("search params_json: expected ':' after key '" + key + "'");
    }
    ++i;
    out[std::move(key)] = parse_json_primitive(json_str, i);
    skip_ws(json_str, i);
    if (i >= json_str.size()) {
      throw std::invalid_argument("search params_json: expected ',' or '}'");
    }
    if (json_str[i] == '}') {
      ++i;
      break;
    }
    if (json_str[i] != ',') {
      throw std::invalid_argument("search params_json: expected ',' or '}'");
    }
    ++i;
  }
  skip_ws(json_str, i);
  if (i != json_str.size()) {
    throw std::invalid_argument("search params_json: trailing characters after '}'");
  }
  return out;
}

SearchParamMap SearchAlgorithmSpec::resolved_params() const {
  if (params_json.empty()) return params;
  SearchParamMap merged = parse_search_params_json(params_json);
  for (const auto& [k, v] : params) {
    merged[k] = v;
  }
  return merged;
}

void register_search_algorithm(std::shared_ptr<const ISearchAlgorithm> algo) {
  if (!algo) throw std::invalid_argument("register_search_algorithm: null algorithm");
  const std::string nm = algo->name();
  if (nm.empty()) throw std::invalid_argument("register_search_algorithm: empty name");
  std::lock_guard<std::mutex> lock(registry_mutex());
  registry_map()[nm] = std::move(algo);
}

const ISearchAlgorithm* find_search_algorithm(const std::string& name) {
  ensure_builtins_registered();
  std::lock_guard<std::mutex> lock(registry_mutex());
  auto it = registry_map().find(name);
  return it == registry_map().end() ? nullptr : it->second.get();
}

const ISearchAlgorithm& get_search_algorithm(const std::string& name) {
  const ISearchAlgorithm* ptr = find_search_algorithm(name);
  if (!ptr) {
    throw std::invalid_argument(
        "algorithm: unknown value '" + name + "' (expected a registered search algorithm)");
  }
  return *ptr;
}

std::vector<std::string> list_search_algorithms() {
  ensure_builtins_registered();
  std::lock_guard<std::mutex> lock(registry_mutex());
  std::vector<std::string> names;
  names.reserve(registry_map().size());
  for (const auto& [k, _] : registry_map()) names.push_back(k);
  std::sort(names.begin(), names.end());
  return names;
}

void validate_allowed_search_keys(
    const SearchParamMap& params,
    const std::unordered_set<std::string>& allowed,
    const std::string& algo_name) {
  for (const auto& [k, _] : params) {
    if (!allowed.count(k)) {
      throw std::invalid_argument(
          "search algorithm '" + algo_name + "': unknown parameter '" + k + "'");
    }
  }
}

int get_search_int(const SearchParamMap& params, const std::string& key, int default_val) {
  auto it = params.find(key);
  if (it == params.end()) return default_val;
  if (const auto* iv = std::get_if<int>(&it->second)) return *iv;
  throw std::invalid_argument("search param '" + key + "' must be int");
}

float get_search_float(const SearchParamMap& params, const std::string& key, float default_val) {
  auto it = params.find(key);
  if (it == params.end()) return default_val;
  if (const auto* dv = std::get_if<double>(&it->second)) return static_cast<float>(*dv);
  if (const auto* iv = std::get_if<int>(&it->second)) return static_cast<float>(*iv);
  throw std::invalid_argument("search param '" + key + "' must be float");
}

bool get_search_bool(const SearchParamMap& params, const std::string& key, bool default_val) {
  auto it = params.find(key);
  if (it == params.end()) return default_val;
  if (const auto* bv = std::get_if<bool>(&it->second)) return *bv;
  throw std::invalid_argument("search param '" + key + "' must be bool");
}

std::string get_search_string(const SearchParamMap& params, const std::string& key,
                              const std::string& default_val) {
  auto it = params.find(key);
  if (it == params.end()) return default_val;
  if (const auto* sv = std::get_if<std::string>(&it->second)) return *sv;
  throw std::invalid_argument("search param '" + key + "' must be string");
}

namespace detail {

float clip_value(float v, float lim) {
  const float cap = std::max(0.0f, lim);
  return std::max(-cap, std::min(cap, v));
}

double safe_log(double p) {
  return std::log(std::max(p, 1e-12));
}

double softmax_into(const std::vector<double>& z, std::vector<float>* out) {
  double max_z = -std::numeric_limits<double>::infinity();
  for (double v : z) max_z = std::max(max_z, v);
  double sum = 0.0;
  out->assign(z.size(), 0.0f);
  for (size_t i = 0; i < z.size(); ++i) {
    if (!std::isfinite(z[i])) continue;
    const double w = std::exp(z[i] - max_z);
    (*out)[i] = static_cast<float>(w);
    sum += w;
  }
  for (float& v : *out) v = static_cast<float>(v / sum);
  return sum;
}

void validate_leaf_values(const std::vector<float>& vals, int num_players, const char* context) {
  if (static_cast<int>(vals.size()) != num_players) {
    throw std::runtime_error(
        std::string("MCTS (") + context + "): value size " + std::to_string(vals.size()) +
        " != num_players " + std::to_string(num_players));
  }
  for (int p = 0; p < num_players; ++p) {
    if (!std::isfinite(vals[static_cast<size_t>(p)])) {
      throw std::runtime_error(
          std::string("MCTS (") + context + "): non-finite value for player " + std::to_string(p));
    }
  }
}

void eval_batch_chunked(
    const IPolicyValueEvaluator& evaluator,
    const std::vector<std::pair<const IGameState*, int>>& states,
    const std::vector<const IBeliefTracker*>& trackers,
    const std::vector<const std::vector<ActionId>*>& legals,
    const std::vector<std::vector<float>*>& priors_out,
    const std::vector<std::vector<float>*>& values_out,
    int max_chunk) {
  const size_t total = states.size();
  if (total == 0) return;
  const size_t chunk = static_cast<size_t>(std::max(1, max_chunk));
  std::vector<IPolicyValueEvaluator::BatchItem> items;
  items.reserve(std::min(total, chunk));
  for (size_t off = 0; off < total; off += chunk) {
    const size_t len = std::min(chunk, total - off);
    items.clear();
    for (size_t k = 0; k < len; ++k) {
      const size_t idx = off + k;
      items.push_back({
          states[idx].first,
          states[idx].second,
          trackers[idx],
          legals[idx],
          priors_out[idx],
          values_out[idx],
      });
    }
    evaluator.evaluate_batch(items);
  }
}

std::vector<double> normalize_zero_sum_vec(const std::vector<float>& vals, int np, double clip) {
  std::vector<double> out(static_cast<size_t>(np), 0.0);
  double mean = 0.0;
  for (int p = 0; p < np; ++p) {
    double v = static_cast<double>(vals[static_cast<size_t>(p)]);
    v = std::max(-clip, std::min(clip, v));
    out[static_cast<size_t>(p)] = v;
    mean += v;
  }
  if (np > 0) mean /= static_cast<double>(np);
  for (int p = 0; p < np; ++p) {
    out[static_cast<size_t>(p)] =
        std::max(-clip, std::min(clip, out[static_cast<size_t>(p)] - mean));
  }
  return out;
}

}  // namespace detail

}  // namespace board_ai::search
