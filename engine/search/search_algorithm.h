#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "../core/belief_tracker.h"
#include "../core/game_interfaces.h"

namespace board_ai::search {

struct NetMctsConfig;
struct NetMctsStats;
class IPolicyValueEvaluator;

// Opaque parameter value carried across runners and pybind without any
// algorithm-specific struct fields in intermediate layers.
using SearchParamValue = std::variant<bool, int, double, std::string>;
using SearchParamMap = std::unordered_map<std::string, SearchParamValue>;

// Unified search specification used by training (selfplay), evaluation/arena,
// and inference (web/REST/session). Intermediate layers forward this opaquely;
// each ISearchAlgorithm parses and validates its own keys.
struct SearchAlgorithmSpec {
  std::string algorithm = "puct";
  SearchParamMap params{};
  // Optional flat JSON object string (e.g. "{\"exact_bag_tile_k\": 12}").
  // Parsed and merged before `params` by the target search algorithm.
  std::string params_json{};
  // Runtime context flags set by runners (e.g. playout-cap full vs fast ply).
  bool explore_noise = false;
  bool allow_deep = true;

  // Merges `params_json` (if non-empty) and `params` (`params` wins on overlap).
  SearchParamMap resolved_params() const;
};

// Lightweight view of the expanded root node passed to pluggable searches.
struct RootEdgeView {
  ActionId action = -1;
  float prior = 0.0f;
};

struct RootNodeView {
  int to_play = 0;
  float raw_value = 0.0f;
  std::vector<RootEdgeView> edges{};
};

// Shared read/write context handed to ISearchAlgorithm::search().
struct SearchContext {
  const IGameState& root;
  const IGameRules& rules;
  const IStateValueModel& value_model;
  const IPolicyValueEvaluator& evaluator;
  const NetMctsConfig& cfg;
  const RootNodeView& root_node;
  std::uint64_t parent_seed = 0;
  std::chrono::steady_clock::time_point t0{};
  NetMctsStats* stats = nullptr;
};

// Uniform interface for all search algorithms (both training and inference).
class ISearchAlgorithm {
 public:
  virtual ~ISearchAlgorithm() = default;
  virtual std::string name() const = 0;
  virtual bool supports_selfplay() const = 0;
  virtual void validate(const NetMctsConfig& cfg, const SearchAlgorithmSpec& spec) const = 0;
  virtual ActionId search(const SearchContext& ctx) const = 0;
};

// Global registry of search algorithms.
void register_search_algorithm(std::shared_ptr<const ISearchAlgorithm> algo);
const ISearchAlgorithm& get_search_algorithm(const std::string& name);
const ISearchAlgorithm* find_search_algorithm(const std::string& name);
std::vector<std::string> list_search_algorithms();

// Strict flat JSON object parser into SearchParamMap (bool / int / double / string).
SearchParamMap parse_search_params_json(const std::string& json_str);

// Typed parameter extraction helpers for ISearchAlgorithm implementations.
void validate_allowed_search_keys(
    const SearchParamMap& params,
    const std::unordered_set<std::string>& allowed,
    const std::string& algo_name);
int get_search_int(const SearchParamMap& params, const std::string& key, int default_val);
float get_search_float(const SearchParamMap& params, const std::string& key, float default_val);
bool get_search_bool(const SearchParamMap& params, const std::string& key, bool default_val);
std::string get_search_string(const SearchParamMap& params, const std::string& key,
                              const std::string& default_val);

// Shared math & batching utilities used across search algorithm files.
namespace detail {

float clip_value(float v, float lim);
double safe_log(double p);
double softmax_into(const std::vector<double>& z, std::vector<float>* out);
void validate_leaf_values(const std::vector<float>& vals, int num_players, const char* context);
void eval_batch_chunked(
    const IPolicyValueEvaluator& evaluator,
    const std::vector<std::pair<const IGameState*, int>>& states,
    const std::vector<const IBeliefTracker*>& trackers,
    const std::vector<const std::vector<ActionId>*>& legals,
    const std::vector<std::vector<float>*>& priors_out,
    const std::vector<std::vector<float>*>& values_out,
    int max_chunk);
std::vector<double> normalize_zero_sum_vec(const std::vector<float>& vals, int np, double clip);

// Built-in search algorithm registration hooks (called once via std::call_once).
void register_builtin_tree_searches();
void register_exact_bag_search();
void register_rollout_search();
void register_turn_beam_search();

}  // namespace detail

}  // namespace board_ai::search
