#include "search_algorithm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../core/rng_salt.h"
#include "net_mcts.h"

namespace board_ai::search {

namespace {

class SplitMix64Engine {
 public:
  using result_type = std::uint64_t;
  explicit SplitMix64Engine(std::uint64_t seed) : state_(seed) {}
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return UINT64_MAX; }
  result_type operator()() { return splitmix64(state_); }
 private:
  std::uint64_t state_;
};

struct ExactBagParams {
  int tile_k = 12;
  int bag_k = 6;
  int meeple_k = 3;
  int fast_bag_k = 0;
  int fast_meeple_k = 0;
  int deep_k = 0;
  int reply_k = 3;
  float c_visit = 16.0f;
  float c_scale = 1.0f;
  bool rescale_values = false;
  bool noise = false;
  bool enable_deep = true;
};

const std::unordered_set<std::string>& exact_bag_allowed_keys() {
  static const std::unordered_set<std::string> k = {
      "exact_bag_tile_k", "exact_bag_bag_k", "exact_bag_meeple_k",
      "exact_bag_fast_bag_k", "exact_bag_fast_meeple_k",
      "exact_bag_deep_k", "exact_bag_reply_k",
      "exact_bag_c_visit", "exact_bag_c_scale", "exact_bag_rescale_values",
  };
  return k;
}

ExactBagParams parse_exact_bag_params(const SearchAlgorithmSpec& spec) {
  const SearchParamMap p = spec.resolved_params();
  validate_allowed_search_keys(p, exact_bag_allowed_keys(), "exact_bag");
  ExactBagParams eb{};
  eb.tile_k = get_search_int(p, "exact_bag_tile_k", eb.tile_k);
  eb.bag_k = get_search_int(p, "exact_bag_bag_k", eb.bag_k);
  eb.meeple_k = get_search_int(p, "exact_bag_meeple_k", eb.meeple_k);
  eb.fast_bag_k = get_search_int(p, "exact_bag_fast_bag_k", eb.fast_bag_k);
  eb.fast_meeple_k = get_search_int(p, "exact_bag_fast_meeple_k", eb.fast_meeple_k);
  eb.deep_k = get_search_int(p, "exact_bag_deep_k", eb.deep_k);
  eb.reply_k = get_search_int(p, "exact_bag_reply_k", eb.reply_k);
  eb.c_visit = get_search_float(p, "exact_bag_c_visit", eb.c_visit);
  eb.c_scale = get_search_float(p, "exact_bag_c_scale", eb.c_scale);
  eb.rescale_values = get_search_bool(p, "exact_bag_rescale_values", eb.rescale_values);
  eb.noise = spec.explore_noise;
  eb.enable_deep = spec.allow_deep;
  return eb;
}

void eval_items_chunked(
    const IPolicyValueEvaluator& evaluator,
    const std::vector<IPolicyValueEvaluator::BatchItem>& items,
    int max_chunk) {
  if (items.empty()) return;
  const size_t chunk = static_cast<size_t>(std::max(1, max_chunk));
  if (items.size() <= chunk) {
    evaluator.evaluate_batch(items);
    return;
  }
  std::vector<IPolicyValueEvaluator::BatchItem> sub;
  sub.reserve(chunk);
  for (size_t off = 0; off < items.size(); off += chunk) {
    const size_t len = std::min(chunk, items.size() - off);
    sub.assign(items.begin() + static_cast<std::ptrdiff_t>(off),
               items.begin() + static_cast<std::ptrdiff_t>(off + len));
    evaluator.evaluate_batch(sub);
  }
}

void compute_exact_bag_sigma(
    const RootNodeView& root_node,
    const std::vector<bool>& evaluated,
    const std::vector<double>& q_vals,
    const std::vector<double>& weights,
    const ExactBagParams& eb,
    double value_clip,
    std::vector<double>* sigma_out) {
  const size_t n = root_node.edges.size();
  sigma_out->assign(n, 0.0);
  double sum_w = 0.0;
  double visited_prior = 0.0;
  double weighted_q = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!evaluated[i]) continue;
    sum_w += weights[i];
    visited_prior += static_cast<double>(root_node.edges[i].prior);
    weighted_q += static_cast<double>(root_node.edges[i].prior) * q_vals[i];
  }
  const double v_mix = (sum_w > 0.0 && visited_prior > 0.0)
      ? (static_cast<double>(root_node.raw_value) + sum_w * (weighted_q / visited_prior)) /
            (sum_w + 1.0)
      : static_cast<double>(root_node.raw_value);
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
  std::vector<double> completed(n);
  for (size_t i = 0; i < n; ++i) {
    completed[i] = evaluated[i] ? q_vals[i] : v_mix;
    lo = std::min(lo, completed[i]);
    hi = std::max(hi, completed[i]);
  }
  const double scale = static_cast<double>(eb.c_visit) * static_cast<double>(eb.c_scale);
  const double span = eb.rescale_values
      ? std::max(hi - lo, 1e-8)
      : std::max(2.0 * value_clip, 1e-6);
  for (size_t i = 0; i < n; ++i) {
    (*sigma_out)[i] = scale * (completed[i] - lo) / span;
  }
}

class ExactBagSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "exact_bag"; }
  bool supports_selfplay() const override { return true; }

  void validate(const NetMctsConfig& cfg, const SearchAlgorithmSpec& spec) const override {
    if (cfg.root_dirichlet_alpha > 0.0f || cfg.root_dirichlet_total_alpha > 0.0f ||
        cfg.root_dirichlet_shaped || cfg.root_dirichlet_epsilon > 0.0f ||
        cfg.root_policy_temperature != 1.0f) {
      throw std::invalid_argument(
          "NetMctsConfig: root Dirichlet noise and root policy temperature are "
          "PUCT exploration knobs; algorithm=exact_bag does not use them");
    }
    if (cfg.cover_root_edges) {
      throw std::invalid_argument(
          "NetMctsConfig: cover_root_edges is PUCT-only (algorithm=exact_bag)");
    }
    const ExactBagParams eb = parse_exact_bag_params(spec);
    if (eb.tile_k < 1 || eb.bag_k < 1 || eb.meeple_k < 1 ||
        eb.fast_bag_k < 0 || eb.fast_meeple_k < 0 ||
        eb.deep_k < 0 || eb.reply_k < 0 ||
        !(std::isfinite(eb.c_visit) && eb.c_visit >= 0.0f) ||
        !(std::isfinite(eb.c_scale) && eb.c_scale > 0.0f)) {
      throw std::invalid_argument(
          "NetMctsConfig.exact_bag: need tile_k/bag_k/meeple_k >= 1, "
          "fast_bag_k/fast_meeple_k/deep_k/reply_k >= 0, c_visit >= 0, c_scale > 0");
    }
  }

  ActionId search(const SearchContext& ctx) const override {
    const ExactBagParams eb = parse_exact_bag_params(ctx.cfg.search_spec);
    const IGameState& root = ctx.root;
    const IGameRules& rules = ctx.rules;
    const IStateValueModel& value_model = ctx.value_model;
    const IPolicyValueEvaluator& evaluator = ctx.evaluator;
    const NetMctsConfig& cfg = ctx.cfg;
    const RootNodeView& root_node = ctx.root_node;
    NetMctsStats* stats = ctx.stats;

    const int root_player = root.current_player();
    const int np = root.num_players();
    const size_t n_edges = root_node.edges.size();
    const double clip = cfg.value_clip;

    const int eff_bag_k = (!eb.enable_deep && eb.fast_bag_k > 0) ? eb.fast_bag_k : eb.bag_k;
    const int eff_meeple_k = (!eb.enable_deep && eb.fast_meeple_k > 0) ? eb.fast_meeple_k : eb.meeple_k;

    std::vector<double> logits(n_edges);
    std::vector<double> g_noise(n_edges, 0.0);
    for (size_t i = 0; i < n_edges; ++i) {
      logits[i] = detail::safe_log(root_node.edges[i].prior);
    }
    if (eb.noise) {
      SplitMix64Engine grng(board_ai::rng::derive_subseed(ctx.parent_seed, "mcts.exact_bag"));
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      for (size_t i = 0; i < n_edges; ++i) {
        const double u = std::max(1e-12, std::min(1.0 - 1e-12, u01(grng)));
        g_noise[i] = -std::log(-std::log(u));
      }
    }

    // Stage 1: select top-tile_k root candidates by (g_noise + logits).
    std::vector<size_t> order(n_edges);
    std::iota(order.begin(), order.end(), 0);
    const size_t k1 = std::min(n_edges, static_cast<size_t>(std::max(1, eb.tile_k)));
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k1), order.end(),
                      [&](size_t a, size_t b) {
                        const double sa = g_noise[a] + logits[a];
                        const double sb = g_noise[b] + logits[b];
                        if (sa != sb) return sa > sb;
                        return a < b;
                      });
    order.resize(k1);

    struct EvaluatedOutcome {
      std::unique_ptr<IGameState> state;
      float prob = 1.0f;
      bool terminal = false;
      std::vector<ActionId> legal;
      std::vector<float> priors;
      std::vector<float> raw_values;
      std::vector<double> norm_values;
    };

    struct Stage1Entry {
      size_t root_edge = 0;
      std::vector<EvaluatedOutcome> outcomes;
    };

    std::vector<Stage1Entry> s1(k1);
    std::vector<std::pair<size_t, size_t>> s1_eval_refs;
    for (size_t ci = 0; ci < k1; ++ci) {
      s1[ci].root_edge = order[ci];
      auto outs = rules.enumerate_after_action(root, root_node.edges[order[ci]].action);
      if (outs.empty()) {
        throw std::runtime_error(
            "NetMcts: algorithm=exact_bag requires IGameRules::enumerate_after_action");
      }
      s1[ci].outcomes.reserve(outs.size());
      for (size_t oi = 0; oi < outs.size(); ++oi) {
        EvaluatedOutcome eo;
        eo.state = std::move(outs[oi].state);
        eo.prob = outs[oi].prob;
        eo.terminal = eo.state->is_terminal();
        if (eo.terminal) {
          auto tv = value_model.terminal_values(*eo.state);
          eo.norm_values = detail::normalize_zero_sum_vec(tv, np, clip);
        } else {
          eo.legal = rules.legal_actions(*eo.state);
          s1_eval_refs.emplace_back(ci, oi);
        }
        s1[ci].outcomes.push_back(std::move(eo));
      }
    }

    std::int64_t net_evals = 1;  // root expansion
    if (!s1_eval_refs.empty()) {
      std::vector<IPolicyValueEvaluator::BatchItem> items;
      items.reserve(s1_eval_refs.size());
      for (const auto& [ci, oi] : s1_eval_refs) {
        EvaluatedOutcome& eo = s1[ci].outcomes[oi];
        items.push_back({eo.state.get(), eo.state->current_player(), nullptr,
                         &eo.legal, &eo.priors, &eo.raw_values});
      }
      eval_items_chunked(evaluator, items, cfg.leaf_batch_size);
      net_evals += static_cast<std::int64_t>(items.size());
      for (const auto& [ci, oi] : s1_eval_refs) {
        EvaluatedOutcome& eo = s1[ci].outcomes[oi];
        detail::validate_leaf_values(eo.raw_values, np, "exact_bag stage1");
        eo.norm_values = detail::normalize_zero_sum_vec(eo.raw_values, np, clip);
      }
    }

    std::vector<bool> evaluated(n_edges, false);
    std::vector<bool> refined(n_edges, false);
    std::vector<bool> deep_refined(n_edges, false);
    std::vector<double> q_vals(n_edges, 0.0);
    std::vector<double> weights(n_edges, 0.0);
    std::vector<std::vector<double>> edge_vals(n_edges, std::vector<double>(static_cast<size_t>(np), 0.0));

    bool has_same_player_substep = false;
    for (size_t ci = 0; ci < k1; ++ci) {
      const size_t eidx = s1[ci].root_edge;
      std::vector<double> avg(static_cast<size_t>(np), 0.0);
      double psum = 0.0;
      for (const auto& eo : s1[ci].outcomes) {
        psum += static_cast<double>(eo.prob);
        for (int p = 0; p < np; ++p) {
          avg[static_cast<size_t>(p)] += static_cast<double>(eo.prob) * eo.norm_values[static_cast<size_t>(p)];
        }
      }
      if (psum > 0.0) {
        for (int p = 0; p < np; ++p) avg[static_cast<size_t>(p)] /= psum;
      }
      evaluated[eidx] = true;
      edge_vals[eidx] = std::move(avg);
      q_vals[eidx] = edge_vals[eidx][static_cast<size_t>(root_player)];
      weights[eidx] = 1.0;
      if (s1[ci].outcomes.size() == 1 && !s1[ci].outcomes[0].terminal &&
          s1[ci].outcomes[0].state->current_player() == root_player) {
        has_same_player_substep = true;
      }
    }

    std::vector<std::vector<EvaluatedOutcome>> bag_outcomes_by_edge(n_edges);

    if (has_same_player_substep) {
      std::vector<double> sigma1;
      compute_exact_bag_sigma(root_node, evaluated, q_vals, weights, eb, clip, &sigma1);
      std::vector<size_t> s1_idx(k1);
      std::iota(s1_idx.begin(), s1_idx.end(), 0);
      const size_t k2 = std::min(k1, static_cast<size_t>(std::max(1, eff_bag_k)));
      std::partial_sort(s1_idx.begin(), s1_idx.begin() + static_cast<std::ptrdiff_t>(k2), s1_idx.end(),
                        [&](size_t a, size_t b) {
                          const size_t ea = s1[a].root_edge;
                          const size_t eb_idx = s1[b].root_edge;
                          const double sa = g_noise[ea] + logits[ea] + sigma1[ea];
                          const double sb = g_noise[eb_idx] + logits[eb_idx] + sigma1[eb_idx];
                          if (sa != sb) return sa > sb;
                          return ea < eb_idx;
                        });
      s1_idx.resize(k2);

      struct SubstepBag {
        size_t root_edge = 0;
        std::vector<EvaluatedOutcome> outcomes;
      };
      std::vector<SubstepBag> s2_bags;
      std::vector<std::pair<size_t, size_t>> s2_eval_refs;

      for (size_t ci : s1_idx) {
        const size_t eidx = s1[ci].root_edge;
        if (s1[ci].outcomes.size() != 1 || s1[ci].outcomes[0].terminal ||
            s1[ci].outcomes[0].state->current_player() != root_player) {
          refined[eidx] = true;
          weights[eidx] = 10.0;
          bag_outcomes_by_edge[eidx] = std::move(s1[ci].outcomes);
          continue;
        }
        const EvaluatedOutcome& mid = s1[ci].outcomes[0];
        const size_t n_sub = mid.legal.size();
        if (n_sub == 0) continue;
        std::vector<size_t> sub_order(n_sub);
        std::iota(sub_order.begin(), sub_order.end(), 0);
        std::sort(sub_order.begin(), sub_order.end(), [&](size_t a, size_t b) {
          const float pa = a < mid.priors.size() ? mid.priors[a] : 0.0f;
          const float pb = b < mid.priors.size() ? mid.priors[b] : 0.0f;
          if (pa != pb) return pa > pb;
          return a < b;
        });
        const size_t km = std::min(n_sub, static_cast<size_t>(std::max(1, eff_meeple_k)));
        sub_order.resize(km);
        if (km >= 2 && std::find(sub_order.begin(), sub_order.end(), 0) == sub_order.end()) {
          sub_order.back() = 0;
        }
        for (size_t mi : sub_order) {
          auto outs = rules.enumerate_after_action(*mid.state, mid.legal[mi]);
          if (outs.empty()) continue;
          const size_t bag_idx = s2_bags.size();
          SubstepBag bag;
          bag.root_edge = eidx;
          bag.outcomes.reserve(outs.size());
          for (size_t oi = 0; oi < outs.size(); ++oi) {
            EvaluatedOutcome eo;
            eo.state = std::move(outs[oi].state);
            eo.prob = outs[oi].prob;
            eo.terminal = eo.state->is_terminal();
            if (eo.terminal) {
              auto tv = value_model.terminal_values(*eo.state);
              eo.norm_values = detail::normalize_zero_sum_vec(tv, np, clip);
            } else {
              eo.legal = rules.legal_actions(*eo.state);
              s2_eval_refs.emplace_back(bag_idx, oi);
            }
            bag.outcomes.push_back(std::move(eo));
          }
          s2_bags.push_back(std::move(bag));
        }
      }

      if (!s2_eval_refs.empty()) {
        std::vector<IPolicyValueEvaluator::BatchItem> items;
        items.reserve(s2_eval_refs.size());
        for (const auto& [bi, oi] : s2_eval_refs) {
          EvaluatedOutcome& eo = s2_bags[bi].outcomes[oi];
          items.push_back({eo.state.get(), eo.state->current_player(), nullptr,
                           &eo.legal, &eo.priors, &eo.raw_values});
        }
        eval_items_chunked(evaluator, items, cfg.leaf_batch_size);
        net_evals += static_cast<std::int64_t>(items.size());
        for (const auto& [bi, oi] : s2_eval_refs) {
          EvaluatedOutcome& eo = s2_bags[bi].outcomes[oi];
          detail::validate_leaf_values(eo.raw_values, np, "exact_bag stage2");
          eo.norm_values = detail::normalize_zero_sum_vec(eo.raw_values, np, clip);
        }
      }

      for (size_t bi = 0; bi < s2_bags.size(); ++bi) {
        const size_t eidx = s2_bags[bi].root_edge;
        std::vector<double> avg(static_cast<size_t>(np), 0.0);
        double psum = 0.0;
        for (const auto& eo : s2_bags[bi].outcomes) {
          psum += static_cast<double>(eo.prob);
          for (int p = 0; p < np; ++p) {
            avg[static_cast<size_t>(p)] += static_cast<double>(eo.prob) * eo.norm_values[static_cast<size_t>(p)];
          }
        }
        if (psum > 0.0) {
          for (int p = 0; p < np; ++p) avg[static_cast<size_t>(p)] /= psum;
        }
        const double q_me = avg[static_cast<size_t>(root_player)];
        if (!refined[eidx] || q_me > q_vals[eidx]) {
          refined[eidx] = true;
          q_vals[eidx] = q_me;
          edge_vals[eidx] = std::move(avg);
          weights[eidx] = 10.0;
          bag_outcomes_by_edge[eidx] = std::move(s2_bags[bi].outcomes);
        }
      }
    } else {
      for (size_t ci = 0; ci < k1; ++ci) {
        const size_t eidx = s1[ci].root_edge;
        refined[eidx] = true;
        weights[eidx] = 10.0;
        bag_outcomes_by_edge[eidx] = std::move(s1[ci].outcomes);
      }
    }

    // Stage 3 (optional 2-ply opponent reply exact-bag lookahead).
    if (eb.enable_deep && eb.deep_k > 0 && eb.reply_k > 0) {
      std::vector<size_t> ref_edges;
      for (size_t i = 0; i < n_edges; ++i) {
        if (refined[i]) ref_edges.push_back(i);
      }
      if (!ref_edges.empty()) {
        std::vector<double> sigma2;
        compute_exact_bag_sigma(root_node, evaluated, q_vals, weights, eb, clip, &sigma2);
        const size_t kd = std::min(ref_edges.size(), static_cast<size_t>(eb.deep_k));
        std::partial_sort(ref_edges.begin(), ref_edges.begin() + static_cast<std::ptrdiff_t>(kd), ref_edges.end(),
                          [&](size_t a, size_t b) {
                            const double sa = eb.noise ? (g_noise[a] + logits[a] + sigma2[a]) : q_vals[a];
                            const double sb = eb.noise ? (g_noise[b] + logits[b] + sigma2[b]) : q_vals[b];
                            if (sa != sb) return sa > sb;
                            return a < b;
                          });
        ref_edges.resize(kd);

        struct ReplyGroup {
          size_t root_edge = 0;
          size_t chance_idx = 0;
          int opp_player = 0;
          std::vector<EvaluatedOutcome> outcomes;
        };
        std::vector<ReplyGroup> groups;
        std::vector<std::pair<size_t, size_t>> s3_eval_refs;

        for (size_t eidx : ref_edges) {
          const auto& bag = bag_outcomes_by_edge[eidx];
          for (size_t oi = 0; oi < bag.size(); ++oi) {
            const EvaluatedOutcome& chance = bag[oi];
            if (chance.terminal || chance.legal.empty()) continue;
            const int opp = chance.state->current_player();
            if (opp == root_player) continue;
            const size_t n_opp = chance.legal.size();
            std::vector<size_t> opp_order(n_opp);
            std::iota(opp_order.begin(), opp_order.end(), 0);
            const size_t kr = std::min(n_opp, static_cast<size_t>(eb.reply_k));
            std::partial_sort(opp_order.begin(), opp_order.begin() + static_cast<std::ptrdiff_t>(kr), opp_order.end(),
                              [&](size_t a, size_t b) {
                                const float pa = a < chance.priors.size() ? chance.priors[a] : 0.0f;
                                const float pb = b < chance.priors.size() ? chance.priors[b] : 0.0f;
                                if (pa != pb) return pa > pb;
                                return a < b;
                              });
            opp_order.resize(kr);
            for (size_t ri : opp_order) {
              auto outs = rules.enumerate_after_action(*chance.state, chance.legal[ri]);
              if (outs.empty()) continue;
              const size_t gi = groups.size();
              ReplyGroup rg;
              rg.root_edge = eidx;
              rg.chance_idx = oi;
              rg.opp_player = opp;
              rg.outcomes.reserve(outs.size());
              for (size_t k = 0; k < outs.size(); ++k) {
                EvaluatedOutcome eo;
                eo.state = std::move(outs[k].state);
                eo.prob = outs[k].prob;
                eo.terminal = eo.state->is_terminal();
                if (eo.terminal) {
                  auto tv = value_model.terminal_values(*eo.state);
                  eo.norm_values = detail::normalize_zero_sum_vec(tv, np, clip);
                } else {
                  eo.legal = rules.legal_actions(*eo.state);
                  s3_eval_refs.emplace_back(gi, k);
                }
                rg.outcomes.push_back(std::move(eo));
              }
              groups.push_back(std::move(rg));
            }
          }
        }

        if (!s3_eval_refs.empty()) {
          std::vector<IPolicyValueEvaluator::BatchItem> items;
          items.reserve(s3_eval_refs.size());
          for (const auto& [gi, ki] : s3_eval_refs) {
            EvaluatedOutcome& eo = groups[gi].outcomes[ki];
            items.push_back({eo.state.get(), eo.state->current_player(), nullptr,
                             &eo.legal, &eo.priors, &eo.raw_values});
          }
          eval_items_chunked(evaluator, items, cfg.leaf_batch_size);
          net_evals += static_cast<std::int64_t>(items.size());
          for (const auto& [gi, ki] : s3_eval_refs) {
            EvaluatedOutcome& eo = groups[gi].outcomes[ki];
            detail::validate_leaf_values(eo.raw_values, np, "exact_bag stage3");
            eo.norm_values = detail::normalize_zero_sum_vec(eo.raw_values, np, clip);
          }
        }

        std::unordered_map<size_t, std::vector<std::pair<bool, std::vector<double>>>> best_per_chance;
        for (size_t eidx : ref_edges) {
          best_per_chance[eidx].assign(bag_outcomes_by_edge[eidx].size(), {false, {}});
        }
        for (const auto& rg : groups) {
          std::vector<double> avg(static_cast<size_t>(np), 0.0);
          double psum = 0.0;
          for (const auto& eo : rg.outcomes) {
            psum += static_cast<double>(eo.prob);
            for (int p = 0; p < np; ++p) {
              avg[static_cast<size_t>(p)] += static_cast<double>(eo.prob) * eo.norm_values[static_cast<size_t>(p)];
            }
          }
          if (psum > 0.0) {
            for (int p = 0; p < np; ++p) avg[static_cast<size_t>(p)] /= psum;
          }
          auto& slot = best_per_chance[rg.root_edge][rg.chance_idx];
          if (!slot.first ||
              avg[static_cast<size_t>(rg.opp_player)] > slot.second[static_cast<size_t>(rg.opp_player)]) {
            slot.first = true;
            slot.second = std::move(avg);
          }
        }

        for (size_t eidx : ref_edges) {
          const auto& bag = bag_outcomes_by_edge[eidx];
          const auto& per_c = best_per_chance[eidx];
          std::vector<double> avg(static_cast<size_t>(np), 0.0);
          double psum = 0.0;
          for (size_t oi = 0; oi < bag.size(); ++oi) {
            const auto& v = per_c[oi].first ? per_c[oi].second : bag[oi].norm_values;
            psum += static_cast<double>(bag[oi].prob);
            for (int p = 0; p < np; ++p) {
              avg[static_cast<size_t>(p)] += static_cast<double>(bag[oi].prob) * v[static_cast<size_t>(p)];
            }
          }
          if (psum > 0.0) {
            for (int p = 0; p < np; ++p) avg[static_cast<size_t>(p)] /= psum;
          }
          edge_vals[eidx] = std::move(avg);
          q_vals[eidx] = edge_vals[eidx][static_cast<size_t>(root_player)];
          weights[eidx] = 20.0;
          deep_refined[eidx] = true;
        }
      }
    }

    // Stage 4: Completed-Q improved policy, move selection, and greedy root value.
    std::vector<double> sigma_final;
    compute_exact_bag_sigma(root_node, evaluated, q_vals, weights, eb, clip, &sigma_final);
    std::vector<double> imp_logits(n_edges);
    for (size_t i = 0; i < n_edges; ++i) {
      imp_logits[i] = logits[i] + sigma_final[i];
    }
    std::vector<float> pi_target;
    detail::softmax_into(imp_logits, &pi_target);

    bool any_deep = false;
    for (bool d : deep_refined) { if (d) { any_deep = true; break; } }

    size_t chosen_idx = order[0];
    double best_score = -std::numeric_limits<double>::infinity();
    size_t greedy_idx = order[0];
    double best_q = -std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < n_edges; ++i) {
      if (!refined[i]) continue;
      if (q_vals[i] > best_q) {
        best_q = q_vals[i];
        greedy_idx = i;
      }
      if (eb.noise) {
        const double sc = g_noise[i] + logits[i] + sigma_final[i];
        if (sc > best_score) {
          best_score = sc;
          chosen_idx = i;
        }
      } else {
        if (any_deep && !deep_refined[i]) continue;
        if (q_vals[i] > best_score) {
          best_score = q_vals[i];
          chosen_idx = i;
        }
      }
    }

    const ActionId chosen_action = root_node.edges[chosen_idx].action;
    if (stats) {
      const double elapsed_sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - ctx.t0).count();
      stats->simulations_done = static_cast<int>(net_evals);
      stats->expanded_nodes = net_evals;
      stats->network_evaluations = net_evals;
      stats->nodes_per_sec = elapsed_sec > 1e-9 ? static_cast<double>(net_evals) / elapsed_sec : 0.0;
      stats->selected_action = chosen_action;
      stats->root_policy_target = pi_target;
      stats->root_values = edge_vals[greedy_idx];
      stats->best_action_value = edge_vals[greedy_idx][static_cast<size_t>(root_player)];
      stats->root_actions.resize(n_edges);
      stats->root_action_visits.resize(n_edges);
      stats->root_edge_values.resize(n_edges);
      for (size_t i = 0; i < n_edges; ++i) {
        stats->root_actions[i] = root_node.edges[i].action;
        stats->root_action_visits[i] = static_cast<int>(
            std::lround(static_cast<double>(pi_target[i]) * 1e6));
        stats->root_edge_values[i] = evaluated[i] ? edge_vals[i] : edge_vals[greedy_idx];
      }
    }
    return chosen_action;
  }
};

}  // namespace

namespace detail {

void register_exact_bag_search() {
  register_search_algorithm(std::make_shared<ExactBagSearchAlgorithm>());
}

}  // namespace detail

}  // namespace board_ai::search
