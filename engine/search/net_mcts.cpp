#include "net_mcts.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "../core/rng_salt.h"
#include "../core/schema_hash.h"
#include "../core/snapshot_io.h"

namespace board_ai::search {

namespace {

class SplitMix64Engine {
 public:
  using result_type = std::uint64_t;

  explicit SplitMix64Engine(std::uint64_t seed) : state_(seed) {}

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }

  result_type operator()() {
    return splitmix64(state_);
  }

 private:
  std::uint64_t state_;
};

struct Edge {
  ActionId action = -1;
  float prior = 0.0f;
  float log_prior = 0.0f;   // cached safe_log(prior) to avoid repeated std::log in Gumbel
  int child = -1;           // index into `nodes` vector; -1 if not yet traversed
  int visit_count = 0;
  float value_sum = 0.0f;
  // In-flight descents through this edge awaiting leaf evaluation. Each
  // counts as one extra visit with value -1 during selection only; never
  // touches visit_count / value_sum, so it reverts exactly.
  int virtual_loss = 0;
  // Turn-aware Expecti-Softmax-Max fields (only used by algorithm="turn_gumbel").
  float turn_q_sum = 0.0f;
  float turn_q = 0.0f;
  bool has_turn_q = false;
  int first_child = -1;
  bool det_same_player = false;
  bool det_single_child = true;
  int terminal_visits = 0;
  int terminal_win_visits = 0;
  int terminal_loss_visits = 0;
};

struct Node {
  int to_play = 0;
  bool expanded = false;
  int visit_count = 0;
  float value_sum = 0.0f;
  std::vector<Edge> edges{};
  int virtual_loss = 0;
  // Network value of the node for `to_play`, set at expansion (Gumbel's
  // mixed-value completion of unvisited edges reads it).
  float raw_value = 0.0f;
  // Turn-aware Softmax-Max value (only used by algorithm="turn_gumbel").
  float turn_value = 0.0f;
  bool has_turn_value = false;
};

// One (edge, outcome) pair: the traversals of `edge` of node `parent` that
// ended in node `child`. An edge has several outcomes when the action's
// result differs between simulations (visible chance, or the next player's
// private state in the sampled world), so these counts — not the edge's own —
// say how often a path reached `child` through that edge (UCT2 parent count,
// see NetMctsConfig::uct2_arrival_visits).
struct ArrivalKey {
  int parent = -1;
  int edge = -1;
  int child = -1;
  bool operator==(const ArrivalKey& o) const {
    return parent == o.parent && edge == o.edge && child == o.child;
  }
};

struct ArrivalKeyHash {
  std::size_t operator()(const ArrivalKey& k) const noexcept {
    const std::uint64_t a =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.parent)) << 32) |
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.edge));
    return static_cast<std::size_t>(wymix64(
        a ^ Hasher::kS0,
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.child)) ^ Hasher::kS1));
  }
};

// Same bookkeeping as Edge::visit_count / Edge::virtual_loss, per outcome.
struct ArrivalCount {
  int visit_count = 0;
  int virtual_loss = 0;
};

// Open-addressing power-of-two flat map for StateHash64 -> node_idx (>= 0).
// Eliminates per-node heap allocations and pointer chasing of std::unordered_map.
// Uses `val == -1` as the empty sentinel so any 64-bit hash (including 0) is valid.
class FlatNodeMap {
 public:
  struct Slot {
    StateHash64 key = 0;
    int val = -1;
  };

  void reserve(std::size_t expected) {
    std::size_t cap = 64;
    const std::size_t need = std::min<std::size_t>(expected * 2, std::size_t{1} << 26);
    while (cap < need) cap <<= 1;
    if (cap > slots_.size()) rehash(cap);
  }

  int find(StateHash64 key) const noexcept {
    if (slots_.empty()) return -1;
    std::size_t idx = static_cast<std::size_t>(key) & mask_;
    while (true) {
      const Slot& s = slots_[idx];
      if (s.val < 0) return -1;
      if (s.key == key) return s.val;
      idx = (idx + 1) & mask_;
    }
  }

  void insert(StateHash64 key, int val) {
    if ((size_ + 1) * 10 >= slots_.size() * 7) {
      rehash(slots_.empty() ? 64 : slots_.size() * 2);
    }
    std::size_t idx = static_cast<std::size_t>(key) & mask_;
    while (true) {
      Slot& s = slots_[idx];
      if (s.val < 0) {
        s.key = key;
        s.val = val;
        ++size_;
        return;
      }
      if (s.key == key) {
        s.val = val;
        return;
      }
      idx = (idx + 1) & mask_;
    }
  }

 private:
  void rehash(std::size_t new_cap) {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(new_cap, Slot{});
    mask_ = new_cap - 1;
    size_ = 0;
    for (const Slot& s : old) {
      if (s.val >= 0) {
        std::size_t idx = static_cast<std::size_t>(s.key) & mask_;
        while (slots_[idx].val >= 0) idx = (idx + 1) & mask_;
        slots_[idx] = s;
        ++size_;
      }
    }
  }

  std::vector<Slot> slots_;
  std::size_t mask_ = 0;
  std::size_t size_ = 0;
};

// Open-addressing power-of-two flat map for ArrivalKey -> ArrivalCount.
// Uses `key.parent < 0` as the empty sentinel (all node indices are >= 0).
class FlatArrivalMap {
 public:
  struct Slot {
    ArrivalKey key{};
    ArrivalCount val{};
  };

  void reserve(std::size_t expected) {
    std::size_t cap = 64;
    const std::size_t need = std::min<std::size_t>(expected * 2, std::size_t{1} << 26);
    while (cap < need) cap <<= 1;
    if (cap > slots_.size()) rehash(cap);
  }

  const ArrivalCount* find(const ArrivalKey& key) const noexcept {
    if (slots_.empty()) return nullptr;
    std::size_t idx = ArrivalKeyHash{}(key) & mask_;
    while (true) {
      const Slot& s = slots_[idx];
      if (s.key.parent < 0) return nullptr;
      if (s.key == key) return &s.val;
      idx = (idx + 1) & mask_;
    }
  }

  ArrivalCount& operator[](const ArrivalKey& key) {
    if ((size_ + 1) * 10 >= slots_.size() * 7) {
      rehash(slots_.empty() ? 64 : slots_.size() * 2);
    }
    std::size_t idx = ArrivalKeyHash{}(key) & mask_;
    while (true) {
      Slot& s = slots_[idx];
      if (s.key.parent < 0) {
        s.key = key;
        s.val = ArrivalCount{};
        ++size_;
        return s.val;
      }
      if (s.key == key) return s.val;
      idx = (idx + 1) & mask_;
    }
  }

 private:
  void rehash(std::size_t new_cap) {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(new_cap, Slot{});
    mask_ = new_cap - 1;
    size_ = 0;
    for (const Slot& s : old) {
      if (s.key.parent >= 0) {
        std::size_t idx = ArrivalKeyHash{}(s.key) & mask_;
        while (slots_[idx].key.parent >= 0) idx = (idx + 1) & mask_;
        slots_[idx] = s;
        ++size_;
      }
    }
  }

  std::vector<Slot> slots_;
  std::size_t mask_ = 0;
  std::size_t size_ = 0;
};

static float clip_value(float v, float lim) {
  const float cap = std::max(0.0f, lim);
  return std::max(-cap, std::min(cap, v));
}

static float safe_log(float p) {
  return std::log(std::max(p, std::numeric_limits<float>::min()));
}

static void refresh_edge_log_priors(Node& node) {
  for (Edge& e : node.edges) e.log_prior = safe_log(e.prior);
}

// Root priors p -> p^(1/T), renormalised (NetMctsConfig::root_policy_temperature).
// Computed relative to the largest prior so the powers stay in range.
static void apply_root_policy_temperature(Node& root, float temperature) {
  if (temperature == 1.0f || root.edges.size() < 2) return;
  float max_p = 0.0f;
  for (const Edge& e : root.edges) max_p = std::max(max_p, e.prior);
  if (max_p <= 0.0f) return;
  const double inv_t = 1.0 / static_cast<double>(temperature);
  std::vector<double> w(root.edges.size(), 0.0);
  double sum = 0.0;
  for (size_t i = 0; i < root.edges.size(); ++i) {
    const double rel = static_cast<double>(std::max(0.0f, root.edges[i].prior)) /
                       static_cast<double>(max_p);
    w[i] = rel > 0.0 ? std::pow(rel, inv_t) : 0.0;
    sum += w[i];
  }
  for (size_t i = 0; i < root.edges.size(); ++i) {
    root.edges[i].prior = static_cast<float>(w[i] / sum);
  }
}

// `total_alpha` > 0: per-action concentration sums to `total_alpha`
// (NetMctsConfig::root_dirichlet_total_alpha), either uniformly (`total_alpha / n`)
// or KataGo-shaped (`shaped == true`: half uniform, half proportional to excess
// log-prior above mean capped at max(0.01, 1/n)). Otherwise fixed `alpha`.
static void apply_root_dirichlet_noise(Node& root, float alpha, float total_alpha,
                                       bool shaped, float epsilon, std::uint64_t seed) {
  if (root.edges.empty()) return;
  if (shaped) {
    const std::size_t n = root.edges.size();
    const double eps = std::max(0.0, std::min(1.0, static_cast<double>(epsilon)));
    if (total_alpha <= 1e-8f || eps <= 1e-8) return;
    const double uniform_prob = 1.0 / static_cast<double>(n);
    const double cap = std::max(0.01, uniform_prob);
    std::vector<double> alpha_prop(n, 0.0);
    double log_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double p = std::max(0.0, static_cast<double>(root.edges[i].prior));
      alpha_prop[i] = std::log(std::min(cap, p) + 1e-20);
      log_sum += alpha_prop[i];
    }
    const double log_mean = log_sum / static_cast<double>(n);
    double prop_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      alpha_prop[i] = std::max(0.0, alpha_prop[i] - log_mean);
      prop_sum += alpha_prop[i];
    }
    if (prop_sum <= 1e-12) {
      for (std::size_t i = 0; i < n; ++i) alpha_prop[i] = uniform_prob;
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        alpha_prop[i] = 0.5 * (alpha_prop[i] / prop_sum + uniform_prob);
      }
    }
    SplitMix64Engine rng(seed);
    std::vector<double> noise(n, 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double ai = alpha_prop[i] * static_cast<double>(total_alpha);
      if (ai <= 1e-12) continue;
      std::gamma_distribution<double> gamma(ai, 1.0);
      const double g = std::max(0.0, gamma(rng));
      if (std::isfinite(g)) {
        noise[i] = g;
        sum += g;
      }
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return;
    for (std::size_t i = 0; i < n; ++i) {
      const double nd = noise[i] / sum;
      const double p = std::max(0.0, static_cast<double>(root.edges[i].prior));
      root.edges[i].prior = static_cast<float>((1.0 - eps) * p + eps * nd);
    }
    return;
  }

  const float a = total_alpha > 0.0f
      ? total_alpha / static_cast<float>(root.edges.size())
      : std::max(0.0f, alpha);
  const float eps = std::max(0.0f, std::min(1.0f, epsilon));
  if (a <= 1e-8f || eps <= 1e-8f) return;
  SplitMix64Engine rng(seed);
  std::gamma_distribution<float> gamma(a, 1.0f);
  std::vector<float> noise(root.edges.size(), 0.0f);
  float sum = 0.0f;
  for (size_t i = 0; i < root.edges.size(); ++i) {
    const float g = std::max(0.0f, gamma(rng));
    noise[i] = g;
    sum += g;
  }
  if (sum <= 1e-12f) return;
  for (size_t i = 0; i < root.edges.size(); ++i) {
    const float n = noise[i] / sum;
    const float p = std::max(0.0f, root.edges[i].prior);
    root.edges[i].prior = (1.0f - eps) * p + eps * n;
  }
}

// Multinomial sample from edge priors. Used by kFrozenPrior on opponent
// nodes — descent picks an edge proportional to the prior set at expand
// time. Priors have already been validated finite/non-negative and
// re-normalized to sum to 1.0 in expand_node, so accumulation is stable.
// Falls back to argmax-of-prior if numeric drift makes the cumulative
// sum non-positive (defensive — shouldn't happen given expand_node's
// rejection of zero-mass priors).
static int sample_index_by_prior(
    const std::vector<Edge>& edges, std::mt19937_64& rng) {
  float total = 0.0f;
  for (const auto& e : edges) total += std::max(0.0f, e.prior);
  if (!std::isfinite(total) || total <= 0.0f) {
    int best = 0;
    float best_p = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < edges.size(); ++i) {
      const float p = edges[i].prior;
      if (p > best_p) { best_p = p; best = static_cast<int>(i); }
    }
    return best;
  }
  std::uniform_real_distribution<float> u01(0.0f, total);
  const float r = u01(rng);
  float acc = 0.0f;
  for (size_t i = 0; i < edges.size(); ++i) {
    acc += std::max(0.0f, edges[i].prior);
    if (r <= acc) return static_cast<int>(i);
  }
  return static_cast<int>(edges.size()) - 1;
}

static void validate_leaf_values(
    const std::vector<float>& values,
    int num_players,
    const char* context) {
  if (static_cast<int>(values.size()) < num_players) {
    throw std::runtime_error(
        std::string("MCTS: ") + context + " returned " +
        std::to_string(values.size()) + " values for " +
        std::to_string(num_players) + " players");
  }
  for (int p = 0; p < num_players; ++p) {
    if (!std::isfinite(values[static_cast<size_t>(p)])) {
      throw std::runtime_error(
          std::string("MCTS: ") + context +
          " returned non-finite value for player " + std::to_string(p));
    }
  }
}

struct GumbelParams {
  int num_considered = 16;
  float c_visit = 50.0f;
  float c_scale = 1.0f;
  bool noise = false;
  // Turn-aware / batching extensions. `turn_batch_slices` is also exposed on
  // plain "gumbel" via `gumbel_batch_slices` (default false for compatibility).
  float turn_max_tau = 0.0f;
  float turn_max_mix = 1.0f;
  float turn_max_shrink = 0.0f;
  bool turn_batch_slices = false;
  bool turn_dag_share = false;
};

struct TurnPuctParams {
  bool turn_dag_share = true;
  float turn_max_tau = 0.0f;
  float turn_max_mix = 0.0f;
  float turn_max_shrink = 0.0f;
  float turn_c_puct = 0.0f;
  bool turn_crn_worlds = false;
  bool turn_collision_flush = false;
  float turn_dag_dedup = 0.0f;
  int turn_root_warmstart_k = 0;
  int turn_root_warmstart_visits = 1;
  std::string turn_root_select = "visits";
  float turn_lcb_z = 1.0f;
  float turn_q_filter_alpha = 0.25f;

  static TurnPuctParams disabled() {
    TurnPuctParams p;
    p.turn_dag_share = false;
    return p;
  }
};

static const std::unordered_set<std::string>& gumbel_allowed_keys() {
  static const std::unordered_set<std::string> k = {
      "gumbel_num_considered",
      "gumbel_c_visit",
      "gumbel_c_scale",
      "gumbel_noise",
      "gumbel_batch_slices",
  };
  return k;
}

static const std::unordered_set<std::string>& turn_gumbel_allowed_keys() {
  static const std::unordered_set<std::string> k = {
      "gumbel_num_considered",
      "gumbel_c_visit",
      "gumbel_c_scale",
      "gumbel_noise",
      "turn_max_tau",
      "turn_max_mix",
      "turn_max_shrink",
      "turn_batch_slices",
      "turn_dag_share",
  };
  return k;
}

static const std::unordered_set<std::string>& turn_puct_allowed_keys() {
  static const std::unordered_set<std::string> k = {
      "turn_dag_share",
      "turn_max_tau",
      "turn_max_mix",
      "turn_max_shrink",
      "turn_c_puct",
      "turn_crn_worlds",
      "turn_collision_flush",
      "turn_dag_dedup",
      "turn_root_warmstart_k",
      "turn_root_warmstart_visits",
      "turn_root_select",
      "turn_lcb_z",
      "turn_q_filter_alpha",
  };
  return k;
}

static GumbelParams parse_gumbel_params(const SearchAlgorithmSpec& spec, bool allow_turn = false) {
  const SearchParamMap params = spec.resolved_params();
  validate_allowed_search_keys(
      params,
      allow_turn ? turn_gumbel_allowed_keys() : gumbel_allowed_keys(),
      allow_turn ? "turn_gumbel" : "gumbel");
  GumbelParams g;
  g.num_considered = get_search_int(params, "gumbel_num_considered", g.num_considered);
  g.c_visit = get_search_float(params, "gumbel_c_visit", g.c_visit);
  g.c_scale = get_search_float(params, "gumbel_c_scale", g.c_scale);
  g.noise = spec.explore_noise || get_search_bool(params, "gumbel_noise", g.noise);
  if (allow_turn) {
    g.turn_max_tau = get_search_float(params, "turn_max_tau", g.turn_max_tau);
    g.turn_max_mix = get_search_float(params, "turn_max_mix", g.turn_max_mix);
    g.turn_max_shrink = get_search_float(params, "turn_max_shrink", g.turn_max_shrink);
    g.turn_batch_slices = get_search_bool(params, "turn_batch_slices", g.turn_batch_slices);
    g.turn_dag_share = get_search_bool(params, "turn_dag_share", g.turn_dag_share);
  } else {
    g.turn_batch_slices = get_search_bool(params, "gumbel_batch_slices", g.turn_batch_slices);
  }
  return g;
}

static TurnPuctParams parse_turn_puct_params(const SearchAlgorithmSpec& spec) {
  const SearchParamMap params = spec.resolved_params();
  validate_allowed_search_keys(params, turn_puct_allowed_keys(), "turn_puct");
  TurnPuctParams p;
  p.turn_dag_share = get_search_bool(params, "turn_dag_share", p.turn_dag_share);
  p.turn_max_tau = get_search_float(params, "turn_max_tau", p.turn_max_tau);
  p.turn_max_mix = get_search_float(params, "turn_max_mix", p.turn_max_mix);
  p.turn_max_shrink = get_search_float(params, "turn_max_shrink", p.turn_max_shrink);
  p.turn_c_puct = get_search_float(params, "turn_c_puct", p.turn_c_puct);
  p.turn_crn_worlds = get_search_bool(params, "turn_crn_worlds", p.turn_crn_worlds);
  p.turn_collision_flush = get_search_bool(params, "turn_collision_flush", p.turn_collision_flush);
  p.turn_dag_dedup = get_search_float(params, "turn_dag_dedup", p.turn_dag_dedup);
  p.turn_root_warmstart_k = get_search_int(params, "turn_root_warmstart_k", p.turn_root_warmstart_k);
  p.turn_root_warmstart_visits = get_search_int(params, "turn_root_warmstart_visits", p.turn_root_warmstart_visits);
  auto it = params.find("turn_root_select");
  if (it != params.end()) {
    if (const auto* s = std::get_if<std::string>(&it->second)) {
      p.turn_root_select = *s;
    } else {
      throw std::invalid_argument("NetMctsConfig.turn_puct: turn_root_select must be a string");
    }
  }
  p.turn_lcb_z = get_search_float(params, "turn_lcb_z", p.turn_lcb_z);
  p.turn_q_filter_alpha = get_search_float(params, "turn_q_filter_alpha", p.turn_q_filter_alpha);
  return p;
}

static inline double resolve_live_edge_q(const std::vector<Node>& nodes,
                                         const Edge& e,
                                         bool use_dag_share,
                                         bool use_live_q,
                                         int parent_to_play,
                                         int np) {
  if (use_dag_share && e.first_child >= 0) {
    const Node& child = nodes[static_cast<size_t>(e.first_child)];
    if (e.det_same_player) {
      if (child.visit_count > 0) {
        return (use_live_q && child.has_turn_value)
            ? static_cast<double>(child.turn_value)
            : static_cast<double>(child.value_sum) / child.visit_count;
      }
    } else if (use_live_q && e.det_single_child && np == 2 &&
               child.to_play != parent_to_play && child.has_turn_value &&
               child.visit_count > 0) {
      return -static_cast<double>(child.turn_value);
    }
  }
  if (use_live_q && e.has_turn_q) {
    return static_cast<double>(e.turn_q);
  }
  return static_cast<double>(e.value_sum) / e.visit_count;
}

// sigma(completedQ) for every edge of `node` (mctx
// qtransform_completed_by_mix_value): visited edges keep their mean value,
// unvisited ones take the mixed value
//   (raw_value + sum_N * sum_{visited} p*q / sum_{visited} p) / (sum_N + 1),
// completed values are scaled by (c_visit + max N) * c_scale / (2 * value_clip). Q reads backed-up visits only; `count_inflight`
// adds in-flight descents to the max-N scale, matching the counts the caller
// selects with. Uses caller-owned `completed_buf` to avoid per-call heap allocs.
static void gumbel_sigma_q(const std::vector<Node>& nodes,
                           const Node& node, const GumbelParams& g,
                           double value_clip, bool count_inflight,
                           bool use_mmd_opp, int np,
                           std::vector<float>* out,
                           std::vector<double>* completed_buf) {
  const size_t n = node.edges.size();
  out->resize(n);
  completed_buf->resize(n);
  double sum_n = 0.0;
  double visited_prior = 0.0;
  double weighted_q = 0.0;
  int max_n = 0;
  const bool use_dag_share = g.turn_dag_share || use_mmd_opp;
  const bool use_turn_max = (g.turn_max_tau > 0.0f && g.turn_max_mix > 0.0f);
  const bool use_live_q = use_turn_max || use_mmd_opp;
  for (size_t i = 0; i < n; ++i) {
    const Edge& e = node.edges[i];
    max_n = std::max(max_n, e.visit_count + (count_inflight ? e.virtual_loss : 0));
    if (e.visit_count > 0) {
      const double q = resolve_live_edge_q(
          nodes, e, use_dag_share, use_live_q, node.to_play, np);
      (*completed_buf)[i] = q;
      sum_n += e.visit_count;
      visited_prior += e.prior;
      weighted_q += static_cast<double>(e.prior) * q;
    }
  }
  const double v_mix = (sum_n > 0.0 && visited_prior > 0.0)
      ? (static_cast<double>(node.raw_value) + sum_n * (weighted_q / visited_prior)) / (sum_n + 1.0)
      : static_cast<double>(node.raw_value);
  double lo = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (node.edges[i].visit_count <= 0) {
      (*completed_buf)[i] = v_mix;
    }
    const double ci = (*completed_buf)[i];
    if (ci < lo) lo = ci;
  }
  const double scale = (static_cast<double>(g.c_visit) + max_n) * g.c_scale;
  const double span = std::max(2.0 * value_clip, 1e-6);
  const double factor = scale / span;
  for (size_t i = 0; i < n; ++i) {
    (*out)[i] = static_cast<float>(factor * ((*completed_buf)[i] - lo));
  }
}

// Gumbel interior selection: argmax pi'(a) - N(a) / (1 + sum N),
// pi' = softmax(logits + sigma(completedQ)).
static int gumbel_interior_edge(const std::vector<Node>& nodes,
                                const Node& node, const GumbelParams& g,
                                double value_clip,
                                bool use_mmd_opp, int np,
                                std::vector<float>& scratch,
                                std::vector<double>& completed_buf) {
  gumbel_sigma_q(nodes, node, g, value_clip, true, use_mmd_opp, np,
                 &scratch, &completed_buf);
  const size_t n = node.edges.size();
  double max_z = -std::numeric_limits<double>::infinity();
  int total_n = 0;
  for (size_t i = 0; i < n; ++i) {
    const double z = static_cast<double>(node.edges[i].log_prior) + scratch[i];
    completed_buf[i] = z;
    if (z > max_z) max_z = z;
    total_n += node.edges[i].visit_count + node.edges[i].virtual_loss;
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double w = std::exp(completed_buf[i] - max_z);
    completed_buf[i] = w;
    sum += w;
  }
  const double inv_sum = 1.0 / sum;
  const double inv_total = 1.0 / (1.0 + static_cast<double>(total_n));
  int best = -1;
  double best_score = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    const Edge& e = node.edges[i];
    const double score = completed_buf[i] * inv_sum -
        static_cast<double>(e.visit_count + e.virtual_loss) * inv_total;
    if (score > best_score) {
      best_score = score;
      best = static_cast<int>(i);
    }
  }
  return best;
}

}  // namespace

std::vector<int> gumbel_considered_visit_sequence(int num_considered,
                                                  int num_simulations) {
  std::vector<int> seq;
  if (num_simulations <= 0) return seq;
  seq.reserve(static_cast<size_t>(num_simulations));
  if (num_considered <= 1) {
    for (int i = 0; i < num_simulations; ++i) seq.push_back(i);
    return seq;
  }
  const int log2max = static_cast<int>(std::ceil(std::log2(static_cast<double>(num_considered))));
  std::vector<int> visits(static_cast<size_t>(num_considered), 0);
  int considered = num_considered;
  while (static_cast<int>(seq.size()) < num_simulations) {
    const int extra = std::max(1, num_simulations / (log2max * considered));
    for (int k = 0; k < extra; ++k) {
      seq.insert(seq.end(), visits.begin(), visits.begin() + considered);
      for (int i = 0; i < considered; ++i) visits[static_cast<size_t>(i)] += 1;
    }
    considered = std::max(2, considered / 2);
  }
  seq.resize(static_cast<size_t>(num_simulations));
  return seq;
}

ActionId choose_root_action(
    const NetMctsStats& stats,
    double temperature,
    std::uint64_t rng_seed,
    int top_k,
    ActionId fallback_action) {
  if (stats.selected_action >= 0) return stats.selected_action;
  return select_action_from_visits(stats.root_actions, stats.root_action_visits,
                                   temperature, rng_seed, top_k, fallback_action);
}

void populate_root_completed_q(
    NetMctsStats* stats,
    int root_player,
    std::optional<float> fpu_reduction,
    std::optional<float> root_raw_value) {
  if (!stats) return;
  const size_t n = stats->root_actions.size();
  stats->root_completed_q.assign(n, 0.0f);
  if (n == 0) return;

  constexpr double kDefaultCompletedQFpu = 0.20;
  const double eff_fpu =
      (fpu_reduction && std::isfinite(*fpu_reduction) && *fpu_reduction > 0.0f)
          ? static_cast<double>(*fpu_reduction)
          : kDefaultCompletedQFpu;

  const bool has_visits = (stats->root_action_visits.size() == n);
  const bool has_edges = (stats->root_edge_values.size() == n);
  const bool has_priors = (stats->root_priors.size() == n);
  const double uniform_p = 1.0 / static_cast<double>(n);

  double sum_visits = 0.0;
  double weighted_q = 0.0;
  double visited_prior = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const int vc = has_visits ? stats->root_action_visits[i] : 0;
    if (vc > 0 && has_edges && root_player >= 0 &&
        static_cast<size_t>(root_player) < stats->root_edge_values[i].size()) {
      const double qi = std::clamp(
          stats->root_edge_values[i][static_cast<size_t>(root_player)], -1.0, 1.0);
      stats->root_completed_q[i] = static_cast<float>(qi);
      sum_visits += static_cast<double>(vc);
      weighted_q += static_cast<double>(vc) * qi;
      visited_prior += has_priors ? static_cast<double>(stats->root_priors[i]) : uniform_p;
    }
  }

  double v_node = 0.0;
  if (stats->tail_solved) {
    v_node = std::clamp(stats->best_action_value, -1.0, 1.0);
  } else if (sum_visits > 0.0) {
    v_node = std::clamp(weighted_q / sum_visits, -1.0, 1.0);
  } else if (root_raw_value && std::isfinite(*root_raw_value)) {
    v_node = std::clamp(static_cast<double>(*root_raw_value), -1.0, 1.0);
  }

  visited_prior = std::clamp(visited_prior, 0.0, 1.0);
  const double unvisited_q =
      std::clamp(v_node - eff_fpu * std::sqrt(visited_prior), -1.0, 1.0);
  for (size_t i = 0; i < n; ++i) {
    const int vc = has_visits ? stats->root_action_visits[i] : 0;
    if (vc <= 0) {
      stats->root_completed_q[i] = static_cast<float>(unvisited_q);
    }
  }
}

NetMcts::NetMcts(NetMctsConfig cfg) : cfg_(cfg) {
  if (cfg_.fpu_reduction &&
      !(std::isfinite(*cfg_.fpu_reduction) && *cfg_.fpu_reduction >= 0.0f)) {
    throw std::invalid_argument(
        "NetMctsConfig.fpu_reduction must be a finite value >= 0, got " +
        std::to_string(*cfg_.fpu_reduction));
  }
  if (!(std::isfinite(cfg_.root_policy_temperature) &&
        cfg_.root_policy_temperature > 0.0f)) {
    throw std::invalid_argument(
        "NetMctsConfig.root_policy_temperature must be a finite value > 0, got " +
        std::to_string(cfg_.root_policy_temperature));
  }
  if (!(std::isfinite(cfg_.root_dirichlet_total_alpha) &&
        cfg_.root_dirichlet_total_alpha >= 0.0f)) {
    throw std::invalid_argument(
        "NetMctsConfig.root_dirichlet_total_alpha must be a finite value >= 0, got " +
        std::to_string(cfg_.root_dirichlet_total_alpha));
  }
  if (cfg_.root_dirichlet_total_alpha > 0.0f && cfg_.root_dirichlet_alpha > 0.0f) {
    throw std::invalid_argument(
        "NetMctsConfig: root_dirichlet_alpha and root_dirichlet_total_alpha are "
        "two ways to size the same noise; set only one of them");
  }
  if (cfg_.root_dirichlet_shaped && cfg_.root_dirichlet_total_alpha <= 0.0f) {
    throw std::invalid_argument(
        "NetMctsConfig: root_dirichlet_shaped requires root_dirichlet_total_alpha > 0");
  }
  if (!(std::isfinite(cfg_.opponent_mmd_tau) && cfg_.opponent_mmd_tau > 0.0f)) {
    throw std::invalid_argument(
        "NetMctsConfig.opponent_mmd_tau must be a finite value > 0, got " +
        std::to_string(cfg_.opponent_mmd_tau));
  }
  if (!(std::isfinite(cfg_.opponent_mmd_shrink) && cfg_.opponent_mmd_shrink >= 0.0f)) {
    throw std::invalid_argument(
        "NetMctsConfig.opponent_mmd_shrink must be a finite value >= 0, got " +
        std::to_string(cfg_.opponent_mmd_shrink));
  }
  const ISearchAlgorithm& algo = get_search_algorithm(cfg_.search_spec.algorithm);
  algo.validate(cfg_, cfg_.search_spec);
}

ActionId select_action_from_visits(
    const std::vector<ActionId>& actions,
    const std::vector<int>& visits,
    double temperature,
    std::uint64_t rng_seed,
    int top_k,
    ActionId fallback_action) {
  (void)fallback_action;
  if (actions.empty()) {
    throw std::invalid_argument("select_action_from_visits: actions is empty");
  }
  if (actions.size() != visits.size()) {
    throw std::invalid_argument(
        "select_action_from_visits: actions/visits size mismatch (" +
        std::to_string(actions.size()) + " vs " +
        std::to_string(visits.size()) + ")");
  }
  if (temperature <= 1e-6) {
    int best_visit = std::numeric_limits<int>::min();
    std::vector<size_t> best_indices;
    best_indices.reserve(actions.size());
    for (size_t i = 0; i < visits.size(); ++i) {
      if (visits[i] < 0) {
        throw std::invalid_argument(
            "select_action_from_visits: negative visit count for action " +
            std::to_string(actions[i]));
      }
      if (visits[i] > best_visit) {
        best_visit = visits[i];
        best_indices.clear();
        best_indices.push_back(i);
      } else if (visits[i] == best_visit) {
        best_indices.push_back(i);
      }
    }
    if (best_indices.empty() || best_visit <= 0) {
      throw std::runtime_error("select_action_from_visits: no visited action to select");
    }
    if (best_indices.size() == 1) return actions[best_indices.front()];
    SplitMix64Engine rng(rng_seed);
    std::uniform_int_distribution<size_t> pick(0, best_indices.size() - 1);
    return actions[best_indices[pick(rng)]];
  }

  // top_k filtering: only the k actions with the most visits participate
  // in the temperature-weighted sample. 0 = no limit, 1 = argmax (handled
  // above by temperature <= 1e-6 path when caller sets temperature ~0).
  std::vector<bool> in_topk(actions.size(), true);
  if (top_k > 0 && top_k < static_cast<int>(actions.size())) {
    // Find the k-th largest visit count.
    std::vector<int> sorted_visits(visits.begin(), visits.end());
    std::nth_element(sorted_visits.begin(),
                     sorted_visits.begin() + (sorted_visits.size() - static_cast<size_t>(top_k)),
                     sorted_visits.end());
    const int threshold = sorted_visits[sorted_visits.size() - static_cast<size_t>(top_k)];
    int count = 0;
    for (size_t i = 0; i < visits.size(); ++i) {
      if (visits[i] > threshold) {
        count++;
      } else if (visits[i] == threshold && count < top_k) {
        count++;
      } else {
        in_topk[i] = false;
      }
    }
  }

  const double inv_t = 1.0 / std::max(1e-6, temperature);
  std::vector<double> weights(actions.size(), 0.0);
  double sum_w = 0.0;
  for (size_t i = 0; i < visits.size(); ++i) {
    if (visits[i] < 0) {
      throw std::invalid_argument(
          "select_action_from_visits: negative visit count for action " +
          std::to_string(actions[i]));
    }
    if (!in_topk[i]) continue;
    const double base = static_cast<double>(visits[i]);
    const double w = (base > 0.0) ? std::pow(base, inv_t) : 0.0;
    if (!std::isfinite(w)) {
      throw std::runtime_error(
          "select_action_from_visits: non-finite sampling weight for action " +
          std::to_string(actions[i]));
    }
    weights[i] = w;
    sum_w += weights[i];
  }
  if (!std::isfinite(sum_w) || sum_w <= 1e-12) {
    throw std::runtime_error("select_action_from_visits: all visit sampling weights are zero");
  }

  SplitMix64Engine rng(rng_seed);
  std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
  return actions[dist(rng)];
}

// ISMCTS search.
//
// Algorithm (single simulation):
//   1. Clone root. If belief_tracker set, call randomize_unseen to sample
//      a belief-consistent hidden world (root determinization). Descent is
//      now deterministic within this sampled world.
//   2. Descend from root, using UCT2 for edge selection:
//        score = Q + c_puct * prior * sqrt(arrivals) / (1 + edge.visits)
//      where `arrivals` counts the traversals of the edge we came through
//      that ended in the current node (see NetMctsConfig::uct2_arrival_visits;
//      the edge's own visit count when the edge has a single outcome).
//      At root it is root_node.visit_count (equals sim count so far).
//   3. At each node, compute the current state's hash using
//      state.state_hash_for_perspective(state.current_player()). Look up
//      in global `node_index` table. If found, reuse (DAG share). If not,
//      create new node.
//   4. On reaching an unexpanded (leaf) node, call evaluator.evaluate(
//      sim_state, current_player, legal_actions) to get priors + values.
//      Store priors on edges (one per legal action).
//   5. Backup leaf_values up the path: node.visit++, edge.visit++ per step.
//
// Invariants:
//   - DAG is acyclic (guaranteed by state.step_count monotonicity in hash).
//   - Nodes at the same (public, acting-player-private, step) are shared,
//     giving info-set statistics aggregation across sampled worlds.
//   - No chance node machinery: physical randomness resolves at root sampling.
ActionId NetMcts::search_root(
    const IGameState& root,
    const IGameRules& rules,
    const IStateValueModel& value_model,
    const IPolicyValueEvaluator& evaluator,
    NetMctsStats* stats,
    std::uint64_t seed) const {
  const auto legal_root = rules.legal_actions(root);
  if (legal_root.empty()) {
    if (stats) *stats = {};
    return -1;
  }

  const int root_player = root.current_player();
  const std::uint64_t parent_seed = (seed != 0)
      ? seed
      : static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());

  // Per-decision belief-net hook. Run once before the tail solver and any
  // sim — both sample worlds through the tracker, which reads the cached
  // pi posterior. const_cast is safe: the tracker pointer is `const` for
  // the read-only sim path (clone()/randomize_unseen) but
  // `prepare_for_root` is the one intended write site, gated on this
  // caller-owned per-decision flow.
  if (cfg_.root_belief_tracker && cfg_.belief_extractor &&
      cfg_.belief_evaluator) {
    auto* mutable_tracker =
        const_cast<IBeliefTracker*>(cfg_.root_belief_tracker);
    mutable_tracker->prepare_for_root(
        root, root_player, cfg_.belief_extractor, cfg_.belief_evaluator);
  }

  if (cfg_.tail_solve_enabled && cfg_.tail_solver) {
    const IBeliefTracker* tracker = cfg_.root_belief_tracker;
    auto sample_world = [&](std::uint64_t k) {
      std::unique_ptr<IGameState> world = root.clone_state();
      if (tracker) {
        std::mt19937_64 world_rng(board_ai::rng::derive_subseed(
            parent_seed, "mcts.tail_solve.world", k));
        tracker->clone()->randomize_unseen(*world, root_player, world_rng);
      }
      return world;
    };

    auto solve_state = sample_world(0);
    TailSolveResult ts = cfg_.tail_solver->solve(
        *solve_state, rules, value_model, root_player, cfg_.tail_solve_config);
    double solve_elapsed_ms = ts.elapsed_ms;
    bool solve_completed = !ts.budget_exceeded;
    bool proven = ts.outcome == TailSolveOutcome::kProvenWin &&
                  ts.value >= 1.0f && ts.best_action >= 0;

    if (proven && tracker) {
      TailSolveConfig verify_cfg = cfg_.tail_solve_config;
      verify_cfg.depth_limit = cfg_.tail_solve_config.depth_limit - 1;
      for (int k = 1; proven && k < cfg_.tail_solve_config.belief_worlds; ++k) {
        auto world = sample_world(static_cast<std::uint64_t>(k));
        if (!rules.validate_action(*world, ts.best_action)) {
          proven = false;
          break;
        }
        rules.do_action_deterministic(*world, ts.best_action);
        if (world->is_terminal()) {
          proven = value_model.terminal_value_for_player(*world, root_player) >= 1.0f;
          continue;
        }
        const TailSolveResult v = cfg_.tail_solver->solve(
            *world, rules, value_model, root_player, verify_cfg);
        solve_elapsed_ms += v.elapsed_ms;
        solve_completed = solve_completed && !v.budget_exceeded;
        proven = v.outcome == TailSolveOutcome::kProvenWin && v.value >= 1.0f;
      }
    }

    if (stats) {
      stats->tail_solve_attempted = true;
      stats->tail_solve_completed = solve_completed;
      stats->tail_solve_elapsed_ms = solve_elapsed_ms;
    }
    if (proven) {
      if (stats) {
        stats->tail_solved = true;
        stats->tail_solve_outcome = ts.outcome;
        stats->tail_solve_value = ts.value;
        stats->simulations_done = 0;
        stats->root_actions = legal_root;
        stats->root_action_visits.assign(legal_root.size(), 0);
        size_t best_idx = 0;
        for (size_t i = 0; i < legal_root.size(); ++i) {
          if (legal_root[i] == ts.best_action) {
            stats->root_action_visits[i] = 1;
            best_idx = i;
            break;
          }
        }
        stats->best_action_value = static_cast<double>(ts.value);
        // Populate root_values / root_edge_values so downstream consumers
        // (analysis path: _human_wr_from_stats / _human_wr_for_action; web
        // pipeline reading root_values[human_player]) get well-formed data.
        // ProvenWin convention: acting player at root scores +1, opponents
        // share -1 evenly so the vector is zero-sum. Without this the
        // analysis worker crashes with IndexError on empty root_values and
        // the expert-mode web pipeline hangs (BUG: Azul end-game freeze).
        const int np = root.num_players();
        const int actor = root.current_player();
        std::vector<double> rv(static_cast<size_t>(np), 0.0);
        if (np >= 2) {
          const double opp = -1.0 / static_cast<double>(np - 1);
          for (int p = 0; p < np; ++p) {
            rv[static_cast<size_t>(p)] = (p == actor) ? 1.0 : opp;
          }
        }
        stats->root_values = rv;
        stats->root_edge_values.assign(legal_root.size(),
                                       std::vector<double>(static_cast<size_t>(np), 0.0));
        if (best_idx < stats->root_edge_values.size()) {
          stats->root_edge_values[best_idx] = rv;
        }
        populate_root_completed_q(stats, actor, cfg_.fpu_reduction);
      }
      return ts.best_action;
    }
  }

  const auto t0 = std::chrono::steady_clock::now();

  auto materialize_masked = [](const IGameState& s) -> std::unique_ptr<IGameState> {
    return make_masked_state(s, s.schema_ref(), s.current_player());
  };

  auto root_masked = materialize_masked(root);
  Node root_node{root_player, false, 0, 0.0f, {}};

  // Leaf expansion for the root node.
  auto install_priors = [&](Node& node, const std::vector<ActionId>& legal,
                            std::vector<float>& priors) {
    if (priors.size() != legal.size()) {
      throw std::runtime_error("MCTS: evaluator returned " + std::to_string(priors.size()) +
          " priors but " + std::to_string(legal.size()) + " actions");
    }

    float sum = 0.0f;
    for (size_t i = 0; i < priors.size(); ++i) {
      const float p = priors[i];
      if (!std::isfinite(p)) {
        throw std::runtime_error(
            "MCTS: evaluator returned non-finite prior for action " +
            std::to_string(legal[i]));
      }
      if (p < 0.0f) {
        throw std::runtime_error(
            "MCTS: evaluator returned negative prior for action " +
            std::to_string(legal[i]));
      }
      sum += p;
    }
    if (!std::isfinite(sum) || sum <= 1e-8f) {
      throw std::runtime_error("MCTS: evaluator returned zero prior mass over legal actions");
    }
    for (float& p : priors) {
      p /= sum;
    }

    node.edges.clear();
    node.edges.reserve(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) {
      Edge edge{};
      edge.action = legal[i];
      edge.prior = priors[i];
      edge.log_prior = safe_log(priors[i]);
      node.edges.push_back(std::move(edge));
    }
    node.expanded = true;
  };

  auto expand_node = [&](Node& node, const IGameState& state,
                         const IGameState& masked,
                         const IBeliefTracker* tracker) -> std::vector<float> {
    const auto legal = rules.legal_actions(state);
    if (legal.empty()) {
      if (!state.is_terminal()) {
        throw std::runtime_error(
            "MCTS: legal_actions returned empty for non-terminal state");
      }
      node.expanded = true;
      node.edges.clear();
      return value_model.terminal_values(state);
    }

    std::vector<float> priors;
    std::vector<float> values;
    const bool ok = evaluator.evaluate(masked, node.to_play, tracker, legal, &priors, &values);
    if (!ok) {
      throw std::runtime_error("MCTS: evaluator.evaluate() failed — model not loaded or inference error");
    }
    install_priors(node, legal, priors);
    return values;
  };

  // Root expansion uses the session-shared tracker directly — no sim is
  // active yet, so there's nothing to clone.
  const std::vector<float> root_net_values =
      expand_node(root_node, root, *root_masked, cfg_.root_belief_tracker);
  if (!root_node.edges.empty()) {
    validate_leaf_values(root_net_values, root.num_players(), "root evaluation");
    root_node.raw_value = clip_value(
        root_net_values[static_cast<size_t>(root_player)], cfg_.value_clip);
  }

  // The evaluator's own prior, kept for NetMctsStats::root_priors before any
  // search algorithm reshapes the edges.
  std::vector<float> raw_root_priors;
  if (stats) {
    raw_root_priors.reserve(root_node.edges.size());
    for (const Edge& e : root_node.edges) raw_root_priors.push_back(e.prior);
  }

  // Forced move: with exactly one legal action every simulation would pass
  // through the same root edge, so the visit distribution is one-hot on it
  // whatever the budget. Return it without simulating. The belief hook and
  // the tail solver above ran as usual (their stats are unchanged); the value
  // read-out is the network's evaluation of the root, the only estimate
  // available without search. Analysis mode (cover_root_edges) keeps
  // searching: its purpose is the searched value, not the action.
  if (root_node.edges.size() == 1 && !cfg_.cover_root_edges) {
    const int n_players = root.num_players();
    validate_leaf_values(root_net_values, n_players, "root evaluation");
    if (stats) {
      std::vector<double> rv(static_cast<size_t>(n_players), 0.0);
      for (int p = 0; p < n_players; ++p) {
        rv[static_cast<size_t>(p)] = static_cast<double>(clip_value(
            root_net_values[static_cast<size_t>(p)], cfg_.value_clip));
      }
      stats->simulations_done = 0;
      stats->expanded_nodes = 1;
      stats->root_actions = {root_node.edges[0].action};
      stats->root_action_visits = {1};
      stats->root_priors = raw_root_priors;
      stats->best_action_value = rv[static_cast<size_t>(root_player)];
      stats->root_values = rv;
      stats->root_edge_values = {rv};
      stats->network_evaluations = 1;
      populate_root_completed_q(stats, root_player, cfg_.fpu_reduction, root_node.raw_value);
    }
    return root_node.edges[0].action;
  }

  RootNodeView root_view;
  root_view.to_play = root_node.to_play;
  root_view.raw_value = root_node.raw_value;
  root_view.edges.reserve(root_node.edges.size());
  for (const Edge& e : root_node.edges) {
    root_view.edges.push_back(RootEdgeView{e.action, e.prior});
  }
  if (stats) stats->root_priors = std::move(raw_root_priors);
  SearchContext ctx{root, rules, value_model, evaluator, cfg_, root_view, parent_seed, t0, stats};
  const ActionId chosen = get_search_algorithm(cfg_.search_spec.algorithm).search(ctx);
  if (stats) {
    populate_root_completed_q(stats, root_player, cfg_.fpu_reduction, root_node.raw_value);
  }
  return chosen;
}

namespace {

static ActionId run_tree_search(
    const SearchContext& ctx,
    bool gumbel,
    const GumbelParams& gumbel_cfg,
    const TurnPuctParams& turn_puct_cfg = TurnPuctParams::disabled()) {
  const IGameState& root = ctx.root;
  const IGameRules& rules = ctx.rules;
  const IStateValueModel& value_model = ctx.value_model;
  const IPolicyValueEvaluator& evaluator = ctx.evaluator;
  const NetMctsConfig& cfg_ = ctx.cfg;
  const std::uint64_t parent_seed = ctx.parent_seed;
  const auto t0 = ctx.t0;
  NetMctsStats* stats = ctx.stats;

  const int root_player = root.current_player();
  const bool timed = cfg_.time_limit_ms > 0.0;
  const auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double, std::milli>(timed ? cfg_.time_limit_ms : 0.0));
  const size_t reserve_hint = static_cast<size_t>(std::max(512, 2 * (timed
      ? std::min(cfg_.simulations, 1 << 16) : std::min(cfg_.simulations, 1 << 29))));

  std::vector<Node> nodes;
  nodes.reserve(reserve_hint);
  FlatNodeMap node_index;
  node_index.reserve(reserve_hint);

  auto materialize_masked = [](const IGameState& s) -> std::unique_ptr<IGameState> {
    return make_masked_state(s, s.schema_ref(), s.current_player());
  };
  auto hash_masked = [](const IGameState& m) -> StateHash64 {
    return m.state_hash_for_perspective(m.current_player());
  };

  auto root_masked = materialize_masked(root);
  const StateHash64 root_hash = hash_masked(*root_masked);
  Node init_root{ctx.root_node.to_play, true, 0, ctx.root_node.raw_value, {}};
  init_root.edges.reserve(ctx.root_node.edges.size());
  std::vector<float> raw_root_priors;
  if (stats) raw_root_priors.reserve(ctx.root_node.edges.size());
  for (const RootEdgeView& re : ctx.root_node.edges) {
    Edge edge{};
    edge.action = re.action;
    edge.prior = re.prior;
    edge.log_prior = safe_log(re.prior);
    init_root.edges.push_back(std::move(edge));
    if (stats) raw_root_priors.push_back(re.prior);
  }
  nodes.push_back(std::move(init_root));
  node_index.insert(root_hash, 0);

  auto install_priors = [&](Node& node, const std::vector<ActionId>& legal,
                            std::vector<float>& priors) {
    if (priors.size() != legal.size()) {
      throw std::runtime_error("MCTS: evaluator returned " + std::to_string(priors.size()) +
          " priors but " + std::to_string(legal.size()) + " actions");
    }
    float sum = 0.0f;
    for (size_t i = 0; i < priors.size(); ++i) {
      const float p = priors[i];
      if (!std::isfinite(p)) {
        throw std::runtime_error(
            "MCTS: evaluator returned non-finite prior for action " +
            std::to_string(legal[i]));
      }
      if (p < 0.0f) {
        throw std::runtime_error(
            "MCTS: evaluator returned negative prior for action " +
            std::to_string(legal[i]));
      }
      sum += p;
    }
    if (!std::isfinite(sum) || sum <= 1e-8f) {
      throw std::runtime_error("MCTS: evaluator returned zero prior mass over legal actions");
    }
    for (float& p : priors) p /= sum;
    node.edges.clear();
    node.edges.reserve(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) {
      Edge edge{};
      edge.action = legal[i];
      edge.prior = priors[i];
      edge.log_prior = safe_log(priors[i]);
      node.edges.push_back(std::move(edge));
    }
    node.expanded = true;
  };

  auto expand_node = [&](Node& node, const IGameState& state,
                         const IGameState& masked,
                         const IBeliefTracker* tracker) -> std::vector<float> {
    const auto legal = rules.legal_actions(state);
    if (legal.empty()) {
      if (!state.is_terminal()) {
        throw std::runtime_error(
            "MCTS: legal_actions returned empty for non-terminal state");
      }
      node.expanded = true;
      node.edges.clear();
      return value_model.terminal_values(state);
    }
    std::vector<float> priors;
    std::vector<float> values;
    const bool ok = evaluator.evaluate(masked, node.to_play, tracker, legal, &priors, &values);
    if (!ok) {
      throw std::runtime_error("MCTS: evaluator.evaluate() failed — model not loaded or inference error");
    }
    install_priors(node, legal, priors);
    return values;
  };
  std::int64_t network_evaluations = 1;

  const std::uint64_t dirichlet_seed = board_ai::rng::derive_subseed(
      parent_seed, "mcts.dirichlet",
      static_cast<std::uint64_t>(root.current_player()));
  apply_root_policy_temperature(nodes[0], cfg_.root_policy_temperature);
  apply_root_dirichlet_noise(
      nodes[0],
      cfg_.root_dirichlet_alpha,
      cfg_.root_dirichlet_total_alpha,
      cfg_.root_dirichlet_shaped,
      cfg_.root_dirichlet_epsilon,
      dirichlet_seed);
  refresh_edge_log_priors(nodes[0]);

  const int np = root.num_players();
  std::vector<std::vector<double>> root_edge_values(
      nodes[0].edges.size(), std::vector<double>(static_cast<size_t>(np), 0.0));

  const int simulations = std::max(1, cfg_.simulations);

  // Gumbel root state: logits of the raw prior, the Gumbel draw per root
  // action, and the Sequential Halving schedule (one entry per simulation).
  const bool use_mmd_opp = (cfg_.opponent_selection == OpponentSelection::kMmd);
  const bool use_dag_share =
      (gumbel ? gumbel_cfg.turn_dag_share : turn_puct_cfg.turn_dag_share) || use_mmd_opp;
  const float eff_turn_max_tau = gumbel ? gumbel_cfg.turn_max_tau : turn_puct_cfg.turn_max_tau;
  const float eff_turn_max_mix = gumbel ? gumbel_cfg.turn_max_mix : turn_puct_cfg.turn_max_mix;
  const float eff_turn_max_shrink = gumbel ? gumbel_cfg.turn_max_shrink : turn_puct_cfg.turn_max_shrink;
  const bool use_turn_max = (eff_turn_max_tau > 0.0f && eff_turn_max_mix > 0.0f);
  const bool use_live_q = use_turn_max || use_mmd_opp;
  const bool turn_aware = use_dag_share || use_live_q;
  const bool use_crn_worlds = (!gumbel && turn_puct_cfg.turn_crn_worlds);
  const bool use_collision_flush = (gumbel || turn_puct_cfg.turn_collision_flush);
  const bool track_root_welford = (!gumbel && turn_puct_cfg.turn_root_select == "var_lcb");

  std::vector<double> root_welford_mean;
  std::vector<double> root_welford_m2;
  if (track_root_welford) {
    root_welford_mean.assign(nodes[0].edges.size(), 0.0);
    root_welford_m2.assign(nodes[0].edges.size(), 0.0);
  }

  std::vector<int> warmstart_edges;
  int warmstart_total_sims = 0;
  if (!gumbel && turn_puct_cfg.turn_root_warmstart_k > 0 && !nodes[0].edges.empty()) {
    const int k_ws = std::min(turn_puct_cfg.turn_root_warmstart_k,
                              static_cast<int>(nodes[0].edges.size()));
    warmstart_edges.resize(nodes[0].edges.size());
    for (size_t i = 0; i < warmstart_edges.size(); ++i) warmstart_edges[i] = static_cast<int>(i);
    std::stable_sort(warmstart_edges.begin(), warmstart_edges.end(), [&](int a, int b) {
      return nodes[0].edges[static_cast<size_t>(a)].prior >
             nodes[0].edges[static_cast<size_t>(b)].prior;
    });
    warmstart_edges.resize(static_cast<size_t>(k_ws));
    warmstart_total_sims = k_ws * std::max(1, turn_puct_cfg.turn_root_warmstart_visits);
  }

  std::vector<double> gumbel_logits;
  std::vector<double> gumbel_noise;
  std::vector<int> gumbel_schedule;
  std::vector<float> gumbel_scratch;
  std::vector<double> gumbel_completed_buf;
  if (gumbel) {
    const size_t n_root = nodes[0].edges.size();
    gumbel_logits.resize(n_root);
    gumbel_noise.assign(n_root, 0.0);
    for (size_t i = 0; i < n_root; ++i) {
      gumbel_logits[i] = static_cast<double>(nodes[0].edges[i].log_prior);
    }
    if (gumbel_cfg.noise) {
      SplitMix64Engine grng(board_ai::rng::derive_subseed(parent_seed, "mcts.gumbel"));
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      for (size_t i = 0; i < n_root; ++i) {
        const double u = std::max(u01(grng), 1e-300);
        gumbel_noise[i] = -std::log(-std::log(u));
      }
    }
    const int m = std::min(gumbel_cfg.num_considered, static_cast<int>(n_root));
    gumbel_schedule = gumbel_considered_visit_sequence(m, simulations);
  }
  // Root action of simulation `sim_index`: among the root edges whose visit
  // count (in-flight included) equals the schedule entry, the best
  // gumbel + logit + sigma(completedQ). The first m simulations visit the
  // Gumbel-Top-m; later entries implicitly halve that set.
  auto gumbel_root_edge = [&](int sim_index) -> int {
    const int target = gumbel_schedule[static_cast<size_t>(sim_index)];
    gumbel_sigma_q(nodes, nodes[0], gumbel_cfg, cfg_.value_clip, true,
                   use_mmd_opp, np, &gumbel_scratch, &gumbel_completed_buf);
    int best = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < nodes[0].edges.size(); ++i) {
      const Edge& e = nodes[0].edges[i];
      if (e.visit_count + e.virtual_loss != target) continue;
      const double score = gumbel_noise[i] + gumbel_logits[i] + gumbel_scratch[i];
      if (score > best_score) {
        best_score = score;
        best = static_cast<int>(i);
      }
    }
    if (best < 0) {
      throw std::runtime_error(
          "MCTS gumbel: no root action has the scheduled visit count " +
          std::to_string(target) + " at simulation " + std::to_string(sim_index));
    }
    return best;
  };


  std::int64_t dag_reuse_hits = 0;
  std::int64_t depth_out_hits = 0;
  int max_depth_reached_local = 0;

  // Per-(edge, outcome) counts, updated in lockstep with the edge's own
  // visit_count / virtual_loss in backup / add_virtual_loss below. Only
  // maintained when selection reads them.
  FlatArrivalMap arrivals;
  if (cfg_.uct2_arrival_visits) {
    arrivals.reserve(reserve_hint);
  }

  // Backup. Standard path-walk; in a DAG each node's visit_count tracks
  // total visits across all parent paths. When `use_dag_share` is enabled
  // without `use_turn_max`, selection reads live `nodes[e.first_child]` mean
  // directly — zero extra backup work and zero stale cross-path Q.
  std::vector<double> turn_max_q_buf;
  std::vector<double> mmd_lw_buf;
  auto backup = [&](const std::vector<int>& path_nodes,
                    const std::vector<int>& path_edges,
                    const std::vector<float>& leaf_values,
                    bool is_terminal_leaf = false) {
    for (int i = static_cast<int>(path_nodes.size()) - 1; i >= 0; --i) {
      const int node_idx = path_nodes[static_cast<size_t>(i)];
      Node& n = nodes[node_idx];
      const size_t tp = static_cast<size_t>(n.to_play);
      const float v = clip_value(leaf_values[tp], cfg_.value_clip);
      n.visit_count += 1;
      n.value_sum += v;

      const float mean_v = n.value_sum / static_cast<float>(n.visit_count);
      const bool node_use_mmd = use_mmd_opp && (n.to_play != root_player);
      const bool node_use_turn_max =
          use_turn_max &&
          !(cfg_.opponent_selection == OpponentSelection::kFrozenPrior &&
            n.to_play != root_player) &&
          !node_use_mmd;
      if (node_use_mmd) {
        if (!n.edges.empty()) {
          const double v_opp = static_cast<double>(mean_v);
          const double m0 = static_cast<double>(cfg_.opponent_mmd_shrink);
          const double inv_tau = 1.0 / static_cast<double>(cfg_.opponent_mmd_tau);
          const size_t ne = n.edges.size();
          turn_max_q_buf.resize(ne);
          mmd_lw_buf.resize(ne);
          double max_lw = -std::numeric_limits<double>::infinity();
          for (size_t ei = 0; ei < ne; ++ei) {
            const Edge& e = n.edges[ei];
            const double ni = static_cast<double>(e.visit_count);
            const double q_hat = (e.visit_count > 0)
                ? resolve_live_edge_q(nodes, e, use_dag_share, use_live_q, n.to_play, np)
                : v_opp;
            const double denom = ni + m0;
            const double q_tilde = (denom > 0.0)
                ? (ni * q_hat + m0 * v_opp) / denom
                : v_opp;
            turn_max_q_buf[ei] = q_tilde;
            const double lw = std::log(std::max(static_cast<double>(e.prior), 1e-12)) +
                              (q_tilde - v_opp) * inv_tau;
            mmd_lw_buf[ei] = lw;
            if (lw > max_lw) max_lw = lw;
          }
          double w_sum = 0.0;
          double wq_sum = 0.0;
          for (size_t ei = 0; ei < ne; ++ei) {
            const double w = std::exp(mmd_lw_buf[ei] - max_lw);
            w_sum += w;
            wq_sum += w * turn_max_q_buf[ei];
          }
          n.turn_value = (w_sum > 0.0) ? static_cast<float>(wq_sum / w_sum) : mean_v;
          n.has_turn_value = true;
        }
      } else if (node_use_turn_max) {
        bool any_visited_edge = false;
        double max_q = -std::numeric_limits<double>::infinity();
        const double m0 = static_cast<double>(eff_turn_max_shrink);
        const size_t ne = n.edges.size();
        turn_max_q_buf.resize(ne);
        for (size_t ei = 0; ei < ne; ++ei) {
          const Edge& e = n.edges[ei];
          if (e.visit_count > 0) {
            any_visited_edge = true;
            double qe = resolve_live_edge_q(
                nodes, e, use_dag_share, use_live_q, n.to_play, np);
            if (m0 > 0.0) {
              qe = (static_cast<double>(e.visit_count) * qe + m0 * static_cast<double>(mean_v)) /
                   (static_cast<double>(e.visit_count) + m0);
            }
            turn_max_q_buf[ei] = qe;
            if (qe > max_q) max_q = qe;
          }
        }
        if (any_visited_edge) {
          double w_sum = 0.0;
          double wq_sum = 0.0;
          const double tau = static_cast<double>(eff_turn_max_tau);
          for (size_t ei = 0; ei < ne; ++ei) {
            const Edge& e = n.edges[ei];
            if (e.visit_count <= 0) continue;
            const double qe = turn_max_q_buf[ei];
            const double w = static_cast<double>(e.visit_count) * std::exp(tau * (qe - max_q));
            w_sum += w;
            wq_sum += w * qe;
          }
          const float sm_v = (w_sum > 0.0) ? static_cast<float>(wq_sum / w_sum) : mean_v;
          const float mix = std::clamp(eff_turn_max_mix, 0.0f, 1.0f);
          n.turn_value = (1.0f - mix) * mean_v + mix * sm_v;
        } else {
          n.turn_value = mean_v;
        }
        n.has_turn_value = true;
      } else if (use_mmd_opp && n.to_play == root_player) {
        double vc_sum = 0.0;
        double vq_sum = 0.0;
        for (const Edge& e : n.edges) {
          if (e.visit_count <= 0) continue;
          const double qe = resolve_live_edge_q(
              nodes, e, use_dag_share, use_live_q, n.to_play, np);
          vc_sum += static_cast<double>(e.visit_count);
          vq_sum += static_cast<double>(e.visit_count) * qe;
        }
        if (vc_sum > 0.0) {
          n.turn_value = static_cast<float>(vq_sum / vc_sum);
          n.has_turn_value = true;
        }
      }

      if (i > 0) {
        const int parent_idx = path_nodes[static_cast<size_t>(i - 1)];
        const int parent_edge_idx = path_edges[static_cast<size_t>(i - 1)];
        const size_t parent_tp = static_cast<size_t>(nodes[parent_idx].to_play);
        const float pv = clip_value(leaf_values[parent_tp], cfg_.value_clip);
        Edge& parent_edge = nodes[parent_idx].edges[parent_edge_idx];
        parent_edge.visit_count += 1;
        parent_edge.value_sum += pv;
        if (is_terminal_leaf) {
          parent_edge.terminal_visits += 1;
          if (pv >= 0.85f) {
            parent_edge.terminal_win_visits += 1;
          } else if (pv <= -0.85f) {
            parent_edge.terminal_loss_visits += 1;
          }
        }
        if (use_live_q) {
          if (parent_edge.det_same_player && n.has_turn_value) {
            parent_edge.turn_q_sum += pv;
            parent_edge.turn_q = n.turn_value;
            parent_edge.has_turn_q = true;
          } else {
            const float backed_pv =
                (np == 2 && n.to_play != nodes[parent_idx].to_play && n.has_turn_value)
                ? -n.turn_value
                : pv;
            parent_edge.turn_q_sum += backed_pv;
            parent_edge.turn_q = parent_edge.turn_q_sum / static_cast<float>(parent_edge.visit_count);
            parent_edge.has_turn_q = true;
          }
        }
        if (cfg_.uct2_arrival_visits) {
          arrivals[ArrivalKey{parent_idx, parent_edge_idx, node_idx}]
              .visit_count += 1;
        }
        if (parent_idx == 0) {
          const size_t rei = static_cast<size_t>(parent_edge_idx);
          auto& rev = root_edge_values[rei];
          for (int p = 0; p < np; ++p) {
            const double cv = static_cast<double>(
                clip_value(leaf_values[static_cast<size_t>(p)], cfg_.value_clip));
            rev[static_cast<size_t>(p)] += cv;
          }
          if (track_root_welford) {
            const double delta = static_cast<double>(pv) - root_welford_mean[rei];
            root_welford_mean[rei] += delta / static_cast<double>(parent_edge.visit_count);
            const double delta2 = static_cast<double>(pv) - root_welford_mean[rei];
            root_welford_m2[rei] += delta * delta2;
          }
        }
      }
    }
  };

  auto add_virtual_loss = [&](const std::vector<int>& path_nodes,
                              const std::vector<int>& path_edges, int delta) {
    for (size_t i = 0; i < path_nodes.size(); ++i) {
      Node& n = nodes[static_cast<size_t>(path_nodes[i])];
      n.virtual_loss += delta;
      if (i < path_edges.size()) {
        n.edges[static_cast<size_t>(path_edges[i])].virtual_loss += delta;
        if (cfg_.uct2_arrival_visits) {
          arrivals[ArrivalKey{path_nodes[i], path_edges[i], path_nodes[i + 1]}]
              .virtual_loss += delta;
        }
      }
    }
  };

  // Leaves waiting for evaluation. Descents that reach a leaf already in
  // flight attach their path to it instead of evaluating it twice.
  struct PendingLeaf {
    int node_idx = -1;
    std::vector<std::pair<std::vector<int>, std::vector<int>>> paths;
    std::unique_ptr<IGameState> masked;
    std::unique_ptr<IBeliefTracker> sim_tracker;
    const IBeliefTracker* encoder_tracker = nullptr;
    std::vector<ActionId> legal;
    std::vector<float> priors;
    std::vector<float> values;
  };
  const int leaf_batch = std::max(1, cfg_.leaf_batch_size);
  std::vector<PendingLeaf> pending;
  std::unordered_map<int, size_t> pending_by_node;
  int inflight_sims = 0;

  // Double-buffered async GPU batch: while `inflight_token` executes on the
  // evaluator's GPU thread, the main search thread descends the next batch
  // into `pending` under virtual loss. Deterministic: drained only at fixed
  // sim/batch boundaries, stage boundaries, or cross-batch node hits.
  std::vector<PendingLeaf> inflight_pending;
  std::unordered_map<int, size_t> inflight_by_node;
  std::unique_ptr<IPolicyValueEvaluator::AsyncBatchToken> inflight_token;

  auto build_batch_items = [&](std::vector<PendingLeaf>& buf) {
    std::vector<IPolicyValueEvaluator::BatchItem> items;
    items.reserve(buf.size());
    for (auto& p : buf) {
      IPolicyValueEvaluator::BatchItem item;
      item.masked_state = p.masked.get();
      item.perspective_player = nodes[static_cast<size_t>(p.node_idx)].to_play;
      item.tracker = p.encoder_tracker;
      item.legal_actions = &p.legal;
      item.priors = &p.priors;
      item.values = &p.values;
      items.push_back(item);
    }
    return items;
  };

  auto apply_evaluated_leaves = [&](std::vector<PendingLeaf>& buf) {
    for (auto& p : buf) {
      Node& leaf_node = nodes[static_cast<size_t>(p.node_idx)];
      install_priors(leaf_node, p.legal, p.priors);
      validate_leaf_values(p.values, np, "leaf evaluation");
      leaf_node.raw_value = clip_value(
          p.values[static_cast<size_t>(leaf_node.to_play)], cfg_.value_clip);
      for (const auto& [pn, pe] : p.paths) {
        add_virtual_loss(pn, pe, -1);
        backup(pn, pe, p.values);
      }
    }
    buf.clear();
  };

  auto drain_inflight = [&]() {
    if (!inflight_token) return;
    auto tok = std::move(inflight_token);
    tok->wait();
    apply_evaluated_leaves(inflight_pending);
    inflight_by_node.clear();
  };

  auto flush_pending = [&](bool sync_drain) {
    if (pending.empty()) {
      if (sync_drain) drain_inflight();
      return;
    }
    drain_inflight();
    network_evaluations += static_cast<std::int64_t>(pending.size());
    if (!sync_drain && leaf_batch >= 2) {
      inflight_pending = std::move(pending);
      inflight_by_node = std::move(pending_by_node);
      pending.clear();
      pending_by_node.clear();
      inflight_sims = 0;
      auto items = build_batch_items(inflight_pending);
      inflight_token = evaluator.start_evaluate_batch(std::move(items));
      if (inflight_token) return;
      // Evaluator does not support async overlap; run synchronously.
      auto sync_items = build_batch_items(inflight_pending);
      evaluator.evaluate_batch(sync_items);
      apply_evaluated_leaves(inflight_pending);
      inflight_by_node.clear();
      return;
    }
    auto items = build_batch_items(pending);
    evaluator.evaluate_batch(items);
    apply_evaluated_leaves(pending);
    pending_by_node.clear();
    inflight_sims = 0;
  };

  // Gumbel: each Sequential Halving visit-count slice (a run of equal schedule
  // entries of length m_active) visits every surviving root action at most
  // once. Flushing at every slice boundary yields the maximum collision-free
  // batch size min(leaf_batch_size, m_active) — e.g. 16 -> 8 -> 4 -> 2 —
  // avoiding virtual-loss corruption inside surviving subtrees while still
  // amortizing GPU launches and guaranteeing every halving sees all backups.
  std::vector<char> gumbel_slice_end;
  std::vector<char> gumbel_stage_end;
  std::vector<int> gumbel_slice_idx;
  int gumbel_num_slices = 0;
  if (gumbel) {
    const size_t n = gumbel_schedule.size();
    gumbel_slice_end.assign(n, 0);
    gumbel_stage_end.assign(n, 0);
    gumbel_slice_idx.assign(n, 0);
    std::vector<std::pair<size_t, size_t>> slice_spans;
    int s = 0;
    size_t span_start = 0;
    for (size_t i = 0; i < n; ++i) {
      gumbel_slice_idx[i] = s;
      if (i + 1 == n || gumbel_schedule[i + 1] != gumbel_schedule[i]) {
        gumbel_slice_end[i] = 1;
        slice_spans.emplace_back(span_start, i - span_start + 1);
        span_start = i + 1;
        ++s;
      }
    }
    // Halving stage ends when the next slice shrinks (e.g. m=16->8->4->2) or at end.
    for (size_t si = 0; si < slice_spans.size(); ++si) {
      const size_t end_i = slice_spans[si].first + slice_spans[si].second - 1;
      if (si + 1 == slice_spans.size() ||
          slice_spans[si + 1].second < slice_spans[si].second) {
        gumbel_stage_end[end_i] = 1;
      }
    }
    gumbel_num_slices = std::max(1, s);
  }
  auto gumbel_round_ends = [&](int sim_index) {
    if (!gumbel) return false;
    return gumbel_cfg.turn_batch_slices
        ? (gumbel_stage_end[static_cast<size_t>(sim_index)] != 0)
        : (gumbel_slice_end[static_cast<size_t>(sim_index)] != 0);
  };

  // World scheduling (see NetMctsConfig::world_cap):
  // - Gumbel: slice-aligned worlds. All surviving root actions evaluated in
  //   the same Sequential Halving slice share the exact same world `wk`
  //   (Common Random Numbers paired comparison; prevents action-to-world
  //   aliasing from gcd(m_active, K)). Across slices, `wk = slice % K` cycles
  //   evenly through all K worlds so every halving stage (including the final
  //   2-action duel) covers the full world pool instead of only the last K/4
  //   worlds. With `world_cap == 0`, K = gumbel_num_slices so each slice draws
  //   a fresh world (every visit to any root action still sees an independent
  //   world).
  // - PUCT (timed & untimed): round-robin `wk = sim % K` across K cached
  //   worlds when `world_cap > 0` (so early, mid, and late simulations sample
  //   all K worlds evenly and timed/untimed share identical scheduling), or a
  //   fresh world per sim (`wk = sim`) when `world_cap == 0`.
  const int num_world_slots = gumbel ? gumbel_num_slices : simulations;
  const int K = (cfg_.world_cap > 0)
      ? std::clamp(cfg_.world_cap, 1, num_world_slots)
      : num_world_slots;
  const bool keep_worlds = (cfg_.world_cap > 0) && (K < num_world_slots);

  struct WorldTemplate {
    std::mt19937_64 rng;
    std::unique_ptr<IGameState> state;
    std::unique_ptr<IBeliefTracker> tracker;
    bool ready = false;
  };
  std::vector<WorldTemplate> kept_worlds;
  if (keep_worlds) kept_worlds.resize(static_cast<size_t>(K));
  WorldTemplate fresh_world;
  int fresh_world_wk = -1;

  auto make_world = [&](int wk, WorldTemplate* dst) {
    // Per-world subseed: every sim assigned to world `wk` starts descent from
    // the same RNG state so randomize_unseen's sampled hidden world (and
    // descent-time do_action_fast draws) are shared byte-equal across visits
    // to that world. Run randomize_unseen ONCE per distinct world so belief
    // sampling cost stays bounded by K.
    const std::uint64_t world_seed = board_ai::rng::derive_subseed(
        parent_seed, "mcts.world", static_cast<std::uint64_t>(wk));
    dst->rng.seed(world_seed);
    dst->state = root.clone_state();
    if (cfg_.root_belief_tracker != nullptr) {
      dst->tracker = cfg_.root_belief_tracker->clone();
      dst->tracker->randomize_unseen(*dst->state, root.current_player(),
                                     dst->rng);
    } else {
      dst->tracker.reset();
    }
    dst->ready = true;
  };

  // For Root-Edge-Aligned CRN (turn_puct with turn_crn_worlds=true):
  // each root edge advances through worlds 0, 1, 2, ... in lockstep so every
  // root action is compared on the exact same ordered world sequence.
  std::vector<int> root_edge_dispatched;
  std::vector<WorldTemplate> crn_early_worlds;
  if (use_crn_worlds) {
    root_edge_dispatched.assign(nodes[0].edges.size(), 0);
    if (!keep_worlds) {
      crn_early_worlds.resize(static_cast<size_t>(std::min(simulations, 64)));
    }
  }

  auto select_puct_edge = [&](int node_idx, int parent_visits, bool node_in_root_turn) -> int {
    const Node& node = nodes[static_cast<size_t>(node_idx)];
    const float sqrt_parent = std::sqrt(
        static_cast<float>(std::max(1, parent_visits)));
    float unvisited_q = 0.0f;
    if (cfg_.fpu_reduction) {
      float visited_prior = 0.0f;
      for (const Edge& e : node.edges) {
        if (e.visit_count + e.virtual_loss > 0) visited_prior += e.prior;
      }
      const float node_q = node.visit_count > 0
          ? node.value_sum / static_cast<float>(node.visit_count) : 0.0f;
      unvisited_q = node_q - *cfg_.fpu_reduction * std::sqrt(visited_prior);
    }
    const float eff_c_puct =
        (!gumbel && node_in_root_turn && turn_puct_cfg.turn_c_puct > 0.0f)
            ? turn_puct_cfg.turn_c_puct
            : cfg_.c_puct;
    const bool apply_dedup =
        (!gumbel && node_idx != 0 && node_in_root_turn &&
         turn_puct_cfg.turn_dag_dedup > 0.0f);
    const bool node_vl_aware = (!gumbel && turn_puct_cfg.turn_collision_flush);
    int best_ei = -1;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int ei = 0; ei < static_cast<int>(node.edges.size()); ++ei) {
      const Edge& e = node.edges[static_cast<size_t>(ei)];
      int eff_vl = e.virtual_loss;
      if (node_vl_aware && e.det_same_player && e.first_child >= 0) {
        eff_vl = std::max(eff_vl, nodes[static_cast<size_t>(e.first_child)].virtual_loss);
      }
      const int n_eff = e.visit_count + eff_vl;
      float q = unvisited_q;
      if (n_eff > 0) {
        if (turn_aware && e.visit_count > 0) {
          const float live_q = static_cast<float>(
              resolve_live_edge_q(nodes, e, use_dag_share, use_live_q, node.to_play, np));
          q = (live_q * static_cast<float>(e.visit_count) - static_cast<float>(eff_vl)) /
              static_cast<float>(n_eff);
        } else {
          q = (e.value_sum - static_cast<float>(eff_vl)) /
              static_cast<float>(n_eff);
        }
      }
      float n_u = static_cast<float>(n_eff);
      if (apply_dedup && e.det_same_player && e.first_child >= 0) {
        const float child_n = turn_puct_cfg.turn_dag_dedup *
            static_cast<float>(nodes[static_cast<size_t>(e.first_child)].visit_count);
        n_u = std::max(static_cast<float>(e.visit_count), child_n) +
              static_cast<float>(eff_vl);
      }
      const float u = eff_c_puct * e.prior * sqrt_parent / (1.0f + n_u);
      const float score = q + u;
      if (score > best_score) {
        best_score = score;
        best_ei = ei;
      }
    }
    return best_ei;
  };

  auto select_non_gumbel_root_edge = [&](int sim_index, int root_visits) -> int {
    if (cfg_.cover_root_edges) {
      for (int ei = 0; ei < static_cast<int>(nodes[0].edges.size()); ++ei) {
        const Edge& ce = nodes[0].edges[static_cast<size_t>(ei)];
        if (ce.visit_count + ce.virtual_loss == 0) return ei;
      }
    }
    if (sim_index < warmstart_total_sims && !warmstart_edges.empty()) {
      const int k_ws = static_cast<int>(warmstart_edges.size());
      const int candidate = warmstart_edges[static_cast<size_t>(sim_index % k_ws)];
      const Edge& ce = nodes[0].edges[static_cast<size_t>(candidate)];
      if (ce.visit_count + ce.virtual_loss < turn_puct_cfg.turn_root_warmstart_visits) {
        return candidate;
      }
    }
    return select_puct_edge(0, root_visits, true);
  };

  const bool has_events_only = static_cast<bool>(cfg_.events_only_extractor);
  const bool events_need_clone =
      has_events_only && !viz::is_no_events_extractor(cfg_.events_only_extractor);

  int sim = 0;
  auto out_of_time = [&]() {
    return timed && sim > 0 && std::chrono::steady_clock::now() >= deadline;
  };

  for (; sim < simulations && !out_of_time(); ++sim) {
    int preselected_root_edge = -1;
    int slot = gumbel ? gumbel_slice_idx[static_cast<size_t>(sim)] : sim;
    if (use_crn_worlds) {
      const int root_v = nodes[0].visit_count + nodes[0].virtual_loss;
      preselected_root_edge = select_non_gumbel_root_edge(sim, root_v);
      slot = root_edge_dispatched[static_cast<size_t>(preselected_root_edge)]++;
    }
    const int wk = (cfg_.world_cap > 0) ? (slot % K) : slot;
    WorldTemplate* world = nullptr;
    if (keep_worlds) {
      WorldTemplate& cached = kept_worlds[static_cast<size_t>(wk)];
      if (!cached.ready) make_world(wk, &cached);
      world = &cached;
    } else if (use_crn_worlds && wk < static_cast<int>(crn_early_worlds.size())) {
      WorldTemplate& cached = crn_early_worlds[static_cast<size_t>(wk)];
      if (!cached.ready) make_world(wk, &cached);
      world = &cached;
    } else {
      if (!fresh_world.ready || fresh_world_wk != wk) {
        make_world(wk, &fresh_world);
        fresh_world_wk = wk;
      }
      world = &fresh_world;
    }
    const std::mt19937_64& world_rng = world->rng;
    const std::unique_ptr<IGameState>& world_state = world->state;
    const std::unique_ptr<IBeliefTracker>& world_tracker = world->tracker;
    std::unique_ptr<IGameState> sim_state = world_state->clone_state();

    // Single per-sim RNG drives descent's do_action_fast draws. Initialized
    // from a copy of `world_rng` post-randomize so descent sees the same
    // RNG state the legacy code did (legacy: re-seed + re-run randomize per
    // sim; new: re-use the post-randomize state captured once per world).
    std::mt19937_64 sim_rng(world_rng);
    // Dedicated opponent-prior sampling stream for kFrozenPrior, seeded by
    // `slot` (gumbel_slice_idx[sim] in Gumbel, root_edge_dispatched in CRN
    // turn_puct, or sim in PUCT): shares Common Random Numbers across sibling
    // root candidates within the same slice while drawing fresh independent
    // samples across slices even when `wk = slot % K` wraps around world_cap.
    std::mt19937_64 prior_rng;
    if (cfg_.opponent_selection == OpponentSelection::kFrozenPrior || use_mmd_opp) {
      prior_rng.seed(board_ai::rng::derive_subseed(
          parent_seed, "mcts.prior", static_cast<std::uint64_t>(slot)));
    }
    std::vector<double> mmd_weights_buf;

    // Clone tracker so descent-time observe_public_event (below, after
    // each do_action_fast) doesn't pollute the world-shared template.
    // The clone is a sim-local stack variable; it dies with the sim and
    // the next sim re-clones from the same world template.
    std::unique_ptr<IBeliefTracker> sim_tracker;
    if (world_tracker) {
      sim_tracker = world_tracker->clone();
    }
    auto& sim_step_rng = sim_rng;

    // Path records for backup. For UCT2 we also track which edge we came
    // through INTO each node on the path; the sqrt() in UCB uses that edge's
    // visit_count, not the node's global visit_count (which in a DAG mixes
    // visits from multiple incoming paths).
    std::vector<int> path_nodes;
    std::vector<int> path_edges;     // edge index within path_nodes[i]
    path_nodes.reserve(static_cast<size_t>(cfg_.max_depth + 2));
    path_edges.reserve(static_cast<size_t>(cfg_.max_depth + 2));

    int cur_idx = 0;
    path_nodes.push_back(cur_idx);

    std::vector<float> leaf_values;
    bool leaf_pending = false;
    int depth = 0;

    // At root, there's no incoming edge; use root's node visit_count as the
    // sqrt argument (equals sim count so far, in-flight sims included).
    int incoming_edge_visits = nodes[0].visit_count + nodes[0].virtual_loss;

    // Masked clone of the current sim_state. §5.2: one mask per step,
    // shared by the DAG hash lookup and (if the node turns out
    // unexpanded) the encoder. Materialized lazily because the very
    // first iteration of each sim sits on the root, which was already
    // hashed + expanded above before this loop began.
    std::unique_ptr<IGameState> step_masked;
    bool in_root_turn = true;

    while (depth < cfg_.max_depth) {
      if (sim_state->is_terminal()) {
        leaf_values = value_model.terminal_values(*sim_state);
        break;
      }
      if (!nodes[cur_idx].expanded) {
        if (inflight_token && inflight_by_node.find(cur_idx) != inflight_by_node.end()) {
          // Cross-batch hit on a leaf currently finishing on the GPU: drain the
          // in-flight batch so this node is immediately expanded, then continue
          // descending with zero wasted collision.
          drain_inflight();
          continue;
        }
        auto pit = pending_by_node.find(cur_idx);
        if (pit != pending_by_node.end()) {
          // With a large leaf_batch, hitting an already-pending leaf repeatedly
          // wastes simulations and duplicates its single value backup. Flush
          // once duplicate waste is material or collision ratio exceeds 50%,
          // scaling with leaf_batch so large GPU batches are not fragmented by
          // a single isolated collision.
          const int min_coll_batch = std::min(leaf_batch, 8);
          const int min_waste_batch = std::max(min_coll_batch, leaf_batch / 2);
          const int dup_sims = inflight_sims - static_cast<int>(pending.size());
          if (use_collision_flush &&
              ((static_cast<int>(pending.size()) >= min_waste_batch &&
                dup_sims >= std::max(4, leaf_batch / 8)) ||
               (static_cast<int>(pending.size()) >= min_coll_batch &&
                inflight_sims >= static_cast<int>(pending.size()) * 2))) {
            flush_pending(/*sync_drain=*/true);
            continue;
          }
          pending[pit->second].paths.emplace_back(path_nodes, path_edges);
        } else {
          if (!step_masked) step_masked = materialize_masked(*sim_state);
          // Sim-local tracker (clone of root + descent-time
          // observe_public_event updates) is what the encoder reads, so it
          // sees tracker state matching the sim's actual depth. Falls back
          // to the session-shared tracker if the game registers none.
          PendingLeaf leaf;
          leaf.node_idx = cur_idx;
          leaf.paths.emplace_back(path_nodes, path_edges);
          leaf.legal = rules.legal_actions(*sim_state);
          if (leaf.legal.empty()) {
            throw std::runtime_error(
                "MCTS: legal_actions returned empty for non-terminal state");
          }
          leaf.encoder_tracker = sim_tracker
              ? sim_tracker.get() : cfg_.root_belief_tracker;
          leaf.masked = std::move(step_masked);
          leaf.sim_tracker = std::move(sim_tracker);
          pending_by_node.emplace(cur_idx, pending.size());
          pending.push_back(std::move(leaf));
        }
        add_virtual_loss(path_nodes, path_edges, +1);
        ++inflight_sims;
        leaf_pending = true;
        break;
      }
      if (nodes[cur_idx].edges.empty()) {
        throw std::runtime_error(
            "MCTS: expanded non-terminal node has no legal edges");
      }

      // UCT2 edge selection. sqrt() argument is how often the edge we just
      // came through led here (incoming_edge_visits), NOT the node's global
      // visit_count. Avoids over-exploration bias from DAG's multiple
      // parents (Childs et al. 2008).
      int best_edge = -1;

      // Frozen-prior on opponent nodes (Smooth-UCT-style): applies uniformly
      // to both PUCT and Gumbel. Root (cur_idx == 0) and root_player's own
      // interior continuation/future nodes always use the active search
      // algorithm. See OpponentSelection comment in net_mcts.h.
      const bool use_frozen_prior =
          cur_idx != 0 &&
          cfg_.opponent_selection == OpponentSelection::kFrozenPrior &&
          nodes[cur_idx].to_play != root_player;
      const bool use_mmd_select =
          cur_idx != 0 &&
          use_mmd_opp &&
          nodes[cur_idx].to_play != root_player;
      if (use_frozen_prior) {
        best_edge = sample_index_by_prior(nodes[cur_idx].edges, prior_rng);
      } else if (use_mmd_select) {
        const Node& on = nodes[cur_idx];
        const size_t ne = on.edges.size();
        const double v_opp = (on.visit_count > 0)
            ? static_cast<double>(on.value_sum) / static_cast<double>(on.visit_count)
            : 0.0;
        const double m0 = static_cast<double>(cfg_.opponent_mmd_shrink);
        const double inv_tau = 1.0 / static_cast<double>(cfg_.opponent_mmd_tau);
        mmd_weights_buf.resize(ne);
        double max_log_w = -std::numeric_limits<double>::infinity();
        for (size_t ei = 0; ei < ne; ++ei) {
          const Edge& e_i = on.edges[ei];
          const double ni = static_cast<double>(e_i.visit_count);
          const double vl = static_cast<double>(e_i.virtual_loss);
          const double q_hat = (e_i.visit_count > 0)
              ? resolve_live_edge_q(nodes, e_i, use_dag_share, use_live_q, on.to_play, np)
              : v_opp;
          const double denom = ni + vl + m0;
          const double q_tilde = (denom > 0.0)
              ? (ni * q_hat - vl * 1.0 + m0 * v_opp) / denom
              : v_opp;
          const double lw = std::log(std::max(static_cast<double>(e_i.prior), 1e-12)) +
                            (q_tilde - v_opp) * inv_tau;
          mmd_weights_buf[ei] = lw;
          if (lw > max_log_w) max_log_w = lw;
        }
        double sum_w = 0.0;
        for (size_t ei = 0; ei < ne; ++ei) {
          const double w = std::exp(mmd_weights_buf[ei] - max_log_w);
          mmd_weights_buf[ei] = w;
          sum_w += w;
        }
        if (!std::isfinite(sum_w) || sum_w <= 0.0) {
          best_edge = sample_index_by_prior(on.edges, prior_rng);
        } else {
          std::uniform_real_distribution<double> u01(0.0, sum_w);
          const double r = u01(prior_rng);
          double acc = 0.0;
          best_edge = static_cast<int>(ne) - 1;
          for (size_t ei = 0; ei < ne; ++ei) {
            acc += mmd_weights_buf[ei];
            if (r <= acc) {
              best_edge = static_cast<int>(ei);
              break;
            }
          }
        }
      } else if (gumbel) {
        best_edge = cur_idx == 0
            ? gumbel_root_edge(sim)
            : gumbel_interior_edge(nodes, nodes[cur_idx], gumbel_cfg,
                                   cfg_.value_clip, use_mmd_opp, np,
                                   gumbel_scratch, gumbel_completed_buf);
      } else if (cur_idx == 0) {
        best_edge = (preselected_root_edge >= 0)
            ? preselected_root_edge
            : select_non_gumbel_root_edge(sim, incoming_edge_visits);
        preselected_root_edge = -1;
      } else {
        best_edge = select_puct_edge(cur_idx, incoming_edge_visits, in_root_turn);
      }
      if (best_edge < 0) {
        throw std::runtime_error("MCTS: failed to select an edge from expanded node");
      }

      const ActionId chosen_action = nodes[cur_idx].edges[best_edge].action;
      // Hash scope must fully determine the legal action set at an expanded
      // DAG node. If a reused node offers an action illegal in the current
      // sampled world, the game hash/encoder scope is broken and must fail
      // loudly rather than silently truncating the simulation.
      if (cfg_.safe_mode) {
        if (!rules.validate_action(*sim_state, chosen_action)) {
          auto current_legal = rules.legal_actions(*sim_state);
          std::string edges_str;
          for (const auto& e : nodes[cur_idx].edges) {
            if (!edges_str.empty()) edges_str += ",";
            edges_str += std::to_string(e.action);
          }
          std::string legal_str;
          for (auto a : current_legal) {
            if (!legal_str.empty()) legal_str += ",";
            legal_str += std::to_string(a);
          }
          // Dump state_hash to correlate with independent debugging.
          // Error path — ok to mask one more time for the dump.
          const auto h_pub = hash_masked(*materialize_masked(*sim_state));
          const auto h_full = sim_state->state_hash();
          throw std::runtime_error(
              "MCTS: DAG node legal-action mismatch; selected action " +
              std::to_string(chosen_action) + " is not legal in current state. "
              "node_edges=[" + edges_str + "] (size=" +
              std::to_string(nodes[cur_idx].edges.size()) + ") "
              "current_legal=[" + legal_str + "] (size=" +
              std::to_string(current_legal.size()) + ") "
              "current_player=" + std::to_string(sim_state->current_player()) +
              " node_to_play=" + std::to_string(nodes[cur_idx].to_play) +
              " step_count=" + std::to_string(sim_state->step_count()) +
              " depth=" + std::to_string(depth) +
              " hash_pub=" + std::to_string(h_pub) +
              " hash_full=" + std::to_string(h_full));
        }
      }
      const ActionId final_action = nodes[cur_idx].edges[best_edge].action;

      // Snapshot the actor + public_action (+ state-before ONLY when the game's
      // events_only_extractor actually computes a state diff; no_events_extractor
      // games skip the per-step clone completely while still feeding
      // observe_public_event with the public action).
      const int actor_for_event = sim_state->current_player();
      ActionId observed_for_event = final_action;
      std::unique_ptr<IGameState> state_before;
      if (sim_tracker && has_events_only) {
        observed_for_event = rules.public_action(*sim_state, final_action);
        if (events_need_clone) {
          state_before = sim_state->clone_state();
        }
      }

      rules.do_action_fast(*sim_state, final_action, sim_step_rng);

      // Sim-local tracker maintenance: feed the cloned sim_tracker the
      // events from this descent step so the next iteration's encoder
      // (and any subsequent observe_public_event) sees up-to-date
      // public-derived state. Perspective is the root acting player —
      // tracker content is perspective-agnostic by contract
      // (test_tracker_perspective_invariance). This sim_tracker is
      // discarded when the sim ends; cfg_.root_belief_tracker is never
      // written.
      if (sim_tracker && has_events_only) {
        if (state_before) {
          std::vector<PublicEvent> events = cfg_.events_only_extractor(
              *state_before, final_action, *sim_state, root_player);
          sim_tracker->observe_public_event(
              actor_for_event, observed_for_event, events);
        } else {
          sim_tracker->observe_public_event(
              actor_for_event, observed_for_event, {});
        }
      }

      if (cfg_.on_sim_step) {
        cfg_.on_sim_step(sim, depth, *sim_state, sim_tracker.get());
      }

      // After do_action: hash the live sim_state to look up the DAG.
      // state_hash_for_perspective on the live state is bit-equal to
      // hashing the masked clone (viz=0 slots use kHiddenHashSentinel in
      // both paths). This lets us skip the expensive materialize_masked
      // (clone + mask) on DAG hits — only materialize on cache miss when
      // the encoder actually needs the masked clone for expansion.
      const StateHash64 next_hash =
          sim_state->state_hash_for_perspective(sim_state->current_player());
      int next_idx = node_index.find(next_hash);
      if (next_idx >= 0) {
        ++dag_reuse_hits;
        // DAG hit — skip materialize_masked entirely.
        step_masked.reset();
      } else {
        // Cache miss — materialize for the encoder in the next iteration's
        // expand_node call.
        step_masked = materialize_masked(*sim_state);
        nodes.push_back(Node{sim_state->current_player(), false, 0, 0.0f, {}});
        next_idx = static_cast<int>(nodes.size()) - 1;
        node_index.insert(next_hash, next_idx);
      }

      // Update this edge's `child` field to the resolved target. Since the
      // DAG may have this edge point to different children on different
      // paths (e.g. if the rules-apply leads to different worlds), we always
      // overwrite — but for correctness we expect the same (edge, sim world)
      // to produce the same hash, so this is typically stable.
      Edge& traversed_edge = nodes[cur_idx].edges[best_edge];
      const bool track_det = turn_aware || (!gumbel && (turn_puct_cfg.turn_c_puct > 0.0f ||
                                                        turn_puct_cfg.turn_dag_dedup > 0.0f ||
                                                        turn_puct_cfg.turn_collision_flush));
      if (track_det) {
        if (traversed_edge.first_child < 0) {
          traversed_edge.first_child = next_idx;
          traversed_edge.det_same_player =
              (nodes[next_idx].to_play == nodes[cur_idx].to_play);
        } else if (traversed_edge.first_child != next_idx) {
          traversed_edge.det_same_player = false;
          traversed_edge.det_single_child = false;
        }
      }
      if (in_root_turn) {
        if (nodes[next_idx].to_play != root_player ||
            (track_det && !traversed_edge.det_same_player)) {
          in_root_turn = false;
        }
      }
      traversed_edge.child = next_idx;

      path_edges.push_back(best_edge);
      const int parent_idx = cur_idx;
      cur_idx = next_idx;
      path_nodes.push_back(cur_idx);
      // For next iteration's UCT2: the "incoming edge" is the one we just
      // traversed. Count only its traversals that arrived at this node
      // (in-flight ones included, like every other count used by selection);
      // the edge's own count also covers its other outcomes.
      if (cfg_.uct2_arrival_visits) {
        const ArrivalCount* ac =
            arrivals.find(ArrivalKey{parent_idx, best_edge, cur_idx});
        incoming_edge_visits = ac == nullptr
            ? 0 : ac->visit_count + ac->virtual_loss;
      } else {
        const Edge& traversed = nodes[parent_idx].edges[best_edge];
        incoming_edge_visits = traversed.visit_count + traversed.virtual_loss;
      }
      if (cfg_.on_descent_edge) {
        cfg_.on_descent_edge(sim, depth, parent_idx, best_edge, cur_idx,
                             incoming_edge_visits);
      }
      depth += 1;
    }
    if (depth > max_depth_reached_local) max_depth_reached_local = depth;

    if (leaf_pending) {
      if (gumbel_round_ends(sim)) {
        flush_pending(/*sync_drain=*/true);
      } else if (inflight_sims >= leaf_batch) {
        flush_pending(/*sync_drain=*/false);
      }
      continue;
    }

    // Depth-out fallback: sim ran out of max_depth without hitting a
    // terminal or unexpanded leaf — the descent looped through expanded
    // nodes for the full budget. Treat as a draw-equivalent leaf (zero
    // value to every player) and back up. The state is policy-collapse
    // pathology (e.g. Coup mutual block-deadlock) that the player will
    // need to learn to break, not an evaluator failure — silently
    // throwing here masks the diagnostic. See KNOWN_ISSUES.
    const bool hit_exact_terminal = !leaf_values.empty();
    if (!hit_exact_terminal) {
      leaf_values.assign(static_cast<size_t>(np), 0.0f);
      ++depth_out_hits;
    }
    validate_leaf_values(leaf_values, np, "leaf evaluation");
    backup(path_nodes, path_edges, leaf_values, hit_exact_terminal);
    if (gumbel_round_ends(sim)) flush_pending(/*sync_drain=*/true);
  }  // simulation loop
  flush_pending(/*sync_drain=*/true);

  const Node& root_node = nodes[0];
  // Tie-break random selection when multiple edges share max visit count.
  int best_edge = 0;
  int best_visit = -1;
  std::vector<int> tied_edges;
  for (int ei = 0; ei < static_cast<int>(root_node.edges.size()); ++ei) {
    const int vc = root_node.edges[ei].visit_count;
    if (vc > best_visit) {
      best_visit = vc;
      tied_edges.clear();
      tied_edges.push_back(ei);
    } else if (vc == best_visit) {
      tied_edges.push_back(ei);
    }
  }
  if (tied_edges.size() == 1) {
    best_edge = tied_edges.front();
  } else if (!tied_edges.empty()) {
    SplitMix64Engine tiebreak_rng(
        board_ai::rng::derive_subseed(parent_seed, "mcts.tiebreak"));
    std::uniform_int_distribution<size_t> pick(0, tied_edges.size() - 1);
    best_edge = tied_edges[pick(tiebreak_rng)];
  }

  // Gumbel decision: among the most-visited root actions (the survivors of
  // Sequential Halving) the best gumbel + logit + sigma(completedQ); the
  // training target is softmax(logit + sigma(completedQ)) over every root action.
  std::vector<float> gumbel_target;
  bool custom_root_select = false;
  if (gumbel) {
    gumbel_sigma_q(nodes, root_node, gumbel_cfg, cfg_.value_clip, false,
                   use_mmd_opp, np, &gumbel_scratch, &gumbel_completed_buf);
    double best_score = -std::numeric_limits<double>::infinity();
    std::vector<double> z(root_node.edges.size());
    for (size_t i = 0; i < root_node.edges.size(); ++i) {
      z[i] = gumbel_logits[i] + gumbel_scratch[i];
      if (root_node.edges[i].visit_count != best_visit) continue;
      const double score = gumbel_noise[i] + z[i];
      if (score > best_score) {
        best_score = score;
        best_edge = static_cast<int>(i);
      }
    }
    detail::softmax_into(z, &gumbel_target);
  } else if (turn_puct_cfg.turn_root_select != "visits") {
    custom_root_select = true;
    const std::string& mode = turn_puct_cfg.turn_root_select;
    double best_score = -std::numeric_limits<double>::infinity();
    int best_vc_tie = -1;
    const int min_q_visits = (mode == "q_filtered")
        ? std::max(1, static_cast<int>(std::ceil(
              static_cast<double>(turn_puct_cfg.turn_q_filter_alpha) *
              static_cast<double>(std::max(1, best_visit)))))
        : 1;
    for (size_t i = 0; i < root_node.edges.size(); ++i) {
      const Edge& e = root_node.edges[i];
      if (e.visit_count < min_q_visits) continue;
      const double q_i = resolve_live_edge_q(
          nodes, e, use_dag_share, use_live_q, root_node.to_play, np);
      double sc = q_i;
      if (mode == "lcb") {
        sc = q_i - static_cast<double>(turn_puct_cfg.turn_lcb_z) /
                   std::sqrt(static_cast<double>(e.visit_count));
      } else if (mode == "var_lcb") {
        const double sample_var = (e.visit_count > 1)
            ? std::max(0.0, root_welford_m2[i] / static_cast<double>(e.visit_count - 1))
            : 1.0;
        sc = q_i - static_cast<double>(turn_puct_cfg.turn_lcb_z) *
                   std::sqrt((sample_var + 1e-4) / static_cast<double>(e.visit_count));
      }
      if (sc > best_score || (sc == best_score && e.visit_count > best_vc_tie)) {
        best_score = sc;
        best_vc_tie = e.visit_count;
        best_edge = static_cast<int>(i);
      }
    }
  }

  // Exact terminal-margin tiebreak (only changes best_edge when terminal leaf
  // values carry distinct score-margin perturbations via strictly greater Q;
  // exact no-op when terminal values are flat +-1.0):
  // - Among 100%-terminal-win root moves, pick highest backed-up margin Q.
  // - When every visited root move is a 100%-terminal-loss, pick least-negative Q.
  if (best_visit >= 8 && !root_node.edges.empty()) {
    const int min_tv = std::max(
        8, std::min(best_visit / 2, std::max(cfg_.world_cap, best_visit / 64)));
    auto edge_q = [&](const Edge& e) -> double {
      return turn_aware
          ? resolve_live_edge_q(nodes, e, use_dag_share, use_live_q, root_node.to_play, np)
          : (static_cast<double>(e.value_sum) / static_cast<double>(e.visit_count));
    };
    const Edge& cur = root_node.edges[static_cast<size_t>(best_edge)];
    if (cur.visit_count > 0 &&
        cur.terminal_visits == cur.visit_count &&
        cur.terminal_win_visits == cur.visit_count) {
      double best_q = edge_q(cur);
      for (size_t i = 0; i < root_node.edges.size(); ++i) {
        const Edge& e = root_node.edges[i];
        if (e.visit_count < min_tv) continue;
        if (e.terminal_visits != e.visit_count ||
            e.terminal_win_visits != e.visit_count) {
          continue;
        }
        const double qi = edge_q(e);
        if (qi > best_q + 1e-6) {
          best_q = qi;
          best_edge = static_cast<int>(i);
          custom_root_select = true;
        }
      }
    } else {
      bool all_visited_terminal_losses = true;
      bool any_visited = false;
      bool any_meets_min_tv = false;
      for (const Edge& e : root_node.edges) {
        if (e.visit_count <= 0) continue;
        any_visited = true;
        if (e.visit_count >= min_tv) any_meets_min_tv = true;
        if (e.terminal_visits != e.visit_count ||
            e.terminal_loss_visits != e.visit_count) {
          all_visited_terminal_losses = false;
          break;
        }
      }
      if (any_visited && all_visited_terminal_losses && cur.visit_count > 0) {
        const int req_v = any_meets_min_tv ? min_tv : 1;
        double best_q = (cur.visit_count >= req_v)
            ? edge_q(cur)
            : -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < root_node.edges.size(); ++i) {
          const Edge& e = root_node.edges[i];
          if (e.visit_count < req_v) continue;
          const double qi = edge_q(e);
          if (qi > best_q + 1e-6) {
            best_q = qi;
            best_edge = static_cast<int>(i);
            custom_root_select = true;
          }
        }
      }
    }
  }

  if (stats) {
    stats->network_evaluations = network_evaluations;
    if (gumbel) {
      stats->selected_action = root_node.edges[best_edge].action;
      stats->root_policy_target = std::move(gumbel_target);
    } else if (custom_root_select) {
      stats->selected_action = root_node.edges[best_edge].action;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());
    stats->simulations_done = sim;
    stats->expanded_nodes = static_cast<std::int64_t>(nodes.size());
    stats->nodes_per_sec = static_cast<double>(nodes.size()) / sec;
    stats->dag_reuse_hits = dag_reuse_hits;
    stats->depth_out_hits = depth_out_hits;
    stats->max_depth_reached = max_depth_reached_local;
    stats->root_actions.clear();
    stats->root_action_visits.clear();
    stats->root_actions.reserve(root_node.edges.size());
    stats->root_action_visits.reserve(root_node.edges.size());
    for (const Edge& e : root_node.edges) {
      stats->root_actions.push_back(e.action);
      stats->root_action_visits.push_back(e.visit_count);
    }
    stats->root_priors = std::move(raw_root_priors);
    const Edge& best = root_node.edges[best_edge];
    float q = 0.0f;
    if (best.visit_count > 0) {
      q = turn_aware
          ? static_cast<float>(resolve_live_edge_q(
                nodes, best, use_dag_share, use_live_q, root_node.to_play, np))
          : (best.value_sum / static_cast<float>(best.visit_count));
    }
    stats->best_action_value = static_cast<double>(clip_value(q, cfg_.value_clip));
    stats->root_edge_values.resize(root_node.edges.size());
    for (size_t ei = 0; ei < root_node.edges.size(); ++ei) {
      auto& out = stats->root_edge_values[ei];
      out.resize(static_cast<size_t>(np), 0.0);
      const int vc = root_node.edges[ei].visit_count;
      if (vc > 0) {
        const auto& rev = root_edge_values[ei];
        for (int p = 0; p < np; ++p) {
          out[static_cast<size_t>(p)] = rev[static_cast<size_t>(p)] / vc;
        }
        if (use_mmd_opp && np == 2) {
          const double live_q = std::clamp(
              resolve_live_edge_q(nodes, root_node.edges[ei], use_dag_share,
                                  use_live_q, root_node.to_play, np),
              -static_cast<double>(cfg_.value_clip),
              static_cast<double>(cfg_.value_clip));
          out[static_cast<size_t>(root_player)] = live_q;
          out[static_cast<size_t>(1 - root_player)] = -live_q;
        }
      }
    }
    stats->root_values.assign(static_cast<size_t>(np), 0.0);
    if (best.visit_count > 0) {
      stats->root_values = stats->root_edge_values[static_cast<size_t>(best_edge)];
    }
    const int child_idx = root_node.edges[static_cast<size_t>(best_edge)].child;
    if (child_idx >= 0 && child_idx < static_cast<int>(nodes.size()) &&
        nodes[static_cast<size_t>(child_idx)].expanded &&
        !nodes[static_cast<size_t>(child_idx)].edges.empty()) {
      const Node& child_node = nodes[static_cast<size_t>(child_idx)];
      stats->best_child_to_play = child_node.to_play;
      stats->best_child_visits = child_node.visit_count;
      stats->best_child_actions.clear();
      stats->best_child_action_visits.clear();
      stats->best_child_actions.reserve(child_node.edges.size());
      stats->best_child_action_visits.reserve(child_node.edges.size());
      for (const Edge& ce : child_node.edges) {
        stats->best_child_actions.push_back(ce.action);
        stats->best_child_action_visits.push_back(ce.visit_count);
      }
      int best_ce = 0;
      const bool child_uses_frozen_prior =
          cfg_.opponent_selection == OpponentSelection::kFrozenPrior &&
          child_node.to_play != root_player;
      if (gumbel && !child_uses_frozen_prior) {
        std::vector<float> child_sigma;
        gumbel_sigma_q(nodes, child_node, gumbel_cfg, cfg_.value_clip, false,
                       use_mmd_opp, np, &child_sigma, &gumbel_completed_buf);
        double best_cscore = -std::numeric_limits<double>::infinity();
        bool any_visited = false;
        for (const Edge& ce : child_node.edges) {
          if (ce.visit_count > 0) { any_visited = true; break; }
        }
        for (size_t i = 0; i < child_node.edges.size(); ++i) {
          if (any_visited && child_node.edges[i].visit_count <= 0) continue;
          const double sc = static_cast<double>(child_node.edges[i].log_prior) + child_sigma[i];
          if (sc > best_cscore) {
            best_cscore = sc;
            best_ce = static_cast<int>(i);
          }
        }
      } else {
        int max_cv = -1;
        for (size_t i = 0; i < child_node.edges.size(); ++i) {
          if (child_node.edges[i].visit_count > max_cv) {
            max_cv = child_node.edges[i].visit_count;
            best_ce = static_cast<int>(i);
          }
        }
      }
      stats->best_child_action = child_node.edges[static_cast<size_t>(best_ce)].action;
    }
  }
  return root_node.edges[best_edge].action;
}

class PuctSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "puct"; }
  bool supports_selfplay() const override { return true; }

  void validate(const NetMctsConfig& /*cfg*/, const SearchAlgorithmSpec& spec) const override {
    static const std::unordered_set<std::string> kEmpty;
    const SearchParamMap params = spec.resolved_params();
    validate_allowed_search_keys(params, kEmpty, "puct");
  }

  ActionId search(const SearchContext& ctx) const override {
    return run_tree_search(ctx, false, GumbelParams{});
  }
};

class GumbelSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "gumbel"; }
  bool supports_selfplay() const override { return true; }

  void validate(const NetMctsConfig& cfg, const SearchAlgorithmSpec& spec) const override {
    if (cfg.root_dirichlet_alpha > 0.0f || cfg.root_dirichlet_total_alpha > 0.0f ||
        cfg.root_dirichlet_shaped || cfg.root_dirichlet_epsilon > 0.0f ||
        cfg.root_policy_temperature != 1.0f) {
      throw std::invalid_argument(
          "NetMctsConfig: root Dirichlet noise and root policy temperature are "
          "PUCT exploration knobs; algorithm=gumbel does not use them");
    }
    if (cfg.cover_root_edges) {
      throw std::invalid_argument(
          "NetMctsConfig: cover_root_edges is PUCT-only (algorithm=gumbel)");
    }
    if (cfg.time_limit_ms > 0.0) {
      throw std::invalid_argument(
          "NetMctsConfig: algorithm=gumbel needs a fixed simulation budget "
          "(Sequential Halving schedules it up front); time_limit_ms must be 0");
    }
    if (cfg.opponent_selection != OpponentSelection::kPuct &&
        cfg.opponent_selection != OpponentSelection::kFrozenPrior &&
        cfg.opponent_selection != OpponentSelection::kMmd) {
      throw std::invalid_argument(
          "NetMctsConfig: invalid opponent_selection for algorithm=gumbel");
    }
    const GumbelParams g = parse_gumbel_params(spec);
    if (g.num_considered < 1 || !(std::isfinite(g.c_visit) && g.c_visit >= 0.0f) ||
        !(std::isfinite(g.c_scale) && g.c_scale > 0.0f)) {
      throw std::invalid_argument(
          "NetMctsConfig.gumbel: need num_considered >= 1, c_visit >= 0, c_scale > 0");
    }
  }

  ActionId search(const SearchContext& ctx) const override {
    const GumbelParams g = parse_gumbel_params(ctx.cfg.search_spec);
    return run_tree_search(ctx, true, g);
  }
};

class TurnGumbelSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "turn_gumbel"; }
  bool supports_selfplay() const override { return true; }

  void validate(const NetMctsConfig& cfg, const SearchAlgorithmSpec& spec) const override {
    if (cfg.root_dirichlet_alpha > 0.0f || cfg.root_dirichlet_total_alpha > 0.0f ||
        cfg.root_dirichlet_shaped || cfg.root_dirichlet_epsilon > 0.0f ||
        cfg.root_policy_temperature != 1.0f) {
      throw std::invalid_argument(
          "NetMctsConfig: root Dirichlet noise and root policy temperature are "
          "PUCT exploration knobs; algorithm=turn_gumbel does not use them");
    }
    if (cfg.cover_root_edges) {
      throw std::invalid_argument(
          "NetMctsConfig: cover_root_edges is PUCT-only (algorithm=turn_gumbel)");
    }
    if (cfg.time_limit_ms > 0.0) {
      throw std::invalid_argument(
          "NetMctsConfig: algorithm=turn_gumbel needs a fixed simulation budget; time_limit_ms must be 0");
    }
    if (cfg.opponent_selection != OpponentSelection::kPuct &&
        cfg.opponent_selection != OpponentSelection::kFrozenPrior &&
        cfg.opponent_selection != OpponentSelection::kMmd) {
      throw std::invalid_argument(
          "NetMctsConfig: invalid opponent_selection for algorithm=turn_gumbel");
    }
    const GumbelParams g = parse_gumbel_params(spec, true);
    if (g.num_considered < 1 || !(std::isfinite(g.c_visit) && g.c_visit >= 0.0f) ||
        !(std::isfinite(g.c_scale) && g.c_scale > 0.0f) ||
        !(std::isfinite(g.turn_max_tau) && g.turn_max_tau >= 0.0f) ||
        !(std::isfinite(g.turn_max_mix) && g.turn_max_mix >= 0.0f && g.turn_max_mix <= 1.0f) ||
        !(std::isfinite(g.turn_max_shrink) && g.turn_max_shrink >= 0.0f)) {
      throw std::invalid_argument(
          "NetMctsConfig.turn_gumbel: invalid parameter range");
    }
  }

  ActionId search(const SearchContext& ctx) const override {
    const GumbelParams g = parse_gumbel_params(ctx.cfg.search_spec, true);
    return run_tree_search(ctx, true, g);
  }
};

class TurnPuctSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "turn_puct"; }
  bool supports_selfplay() const override { return true; }

  void validate(const NetMctsConfig& /*cfg*/, const SearchAlgorithmSpec& spec) const override {
    const TurnPuctParams p = parse_turn_puct_params(spec);
    if (!(std::isfinite(p.turn_max_tau) && p.turn_max_tau >= 0.0f) ||
        !(std::isfinite(p.turn_max_mix) && p.turn_max_mix >= 0.0f && p.turn_max_mix <= 1.0f) ||
        !(std::isfinite(p.turn_max_shrink) && p.turn_max_shrink >= 0.0f) ||
        !(std::isfinite(p.turn_c_puct) && p.turn_c_puct >= 0.0f) ||
        !(std::isfinite(p.turn_dag_dedup) && p.turn_dag_dedup >= 0.0f && p.turn_dag_dedup <= 1.0f) ||
        p.turn_root_warmstart_k < 0 ||
        p.turn_root_warmstart_visits < 1 ||
        !(std::isfinite(p.turn_lcb_z) && p.turn_lcb_z >= 0.0f) ||
        !(std::isfinite(p.turn_q_filter_alpha) && p.turn_q_filter_alpha > 0.0f &&
          p.turn_q_filter_alpha <= 1.0f)) {
      throw std::invalid_argument(
          "NetMctsConfig.turn_puct: invalid parameter range");
    }
    if (p.turn_root_select != "visits" &&
        p.turn_root_select != "lcb" &&
        p.turn_root_select != "var_lcb" &&
        p.turn_root_select != "q_filtered") {
      throw std::invalid_argument(
          "NetMctsConfig.turn_puct: turn_root_select must be one of "
          "['visits', 'lcb', 'var_lcb', 'q_filtered'], got '" +
          p.turn_root_select + "'");
    }
  }

  ActionId search(const SearchContext& ctx) const override {
    const TurnPuctParams p = parse_turn_puct_params(ctx.cfg.search_spec);
    return run_tree_search(ctx, false, GumbelParams{}, p);
  }
};

}  // namespace

namespace detail {

void register_builtin_tree_searches() {
  register_search_algorithm(std::make_shared<PuctSearchAlgorithm>());
  register_search_algorithm(std::make_shared<GumbelSearchAlgorithm>());
  register_search_algorithm(std::make_shared<TurnGumbelSearchAlgorithm>());
  register_search_algorithm(std::make_shared<TurnPuctSearchAlgorithm>());
}

}  // namespace detail

}  // namespace board_ai::search
