#include "search_algorithm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "../core/masked_state.h"
#include "../core/rng_salt.h"
#include "net_mcts.h"

namespace board_ai::search {

namespace {

struct RolloutParams {
  int depth = 8;
  int rollouts_per_action = 16;
  int max_candidates = 0;
  float mmd_eta = 10.0f;
  float mmd_alpha = 0.0f;
  float policy_temperature = 1.0f;
  bool sample_action = false;
};

const std::unordered_set<std::string>& rollout_allowed_keys() {
  static const std::unordered_set<std::string> k = {
      "rollout_depth", "rollout_rollouts_per_action", "rollout_max_candidates",
      "rollout_mmd_eta", "rollout_mmd_alpha", "rollout_policy_temperature",
      "rollout_sample_action",
  };
  return k;
}

RolloutParams parse_rollout_params(const SearchAlgorithmSpec& spec) {
  const SearchParamMap p = spec.resolved_params();
  validate_allowed_search_keys(p, rollout_allowed_keys(), "rollout");
  RolloutParams r{};
  r.depth = get_search_int(p, "rollout_depth", r.depth);
  r.rollouts_per_action = get_search_int(p, "rollout_rollouts_per_action", r.rollouts_per_action);
  r.max_candidates = get_search_int(p, "rollout_max_candidates", r.max_candidates);
  r.mmd_eta = get_search_float(p, "rollout_mmd_eta", r.mmd_eta);
  r.mmd_alpha = get_search_float(p, "rollout_mmd_alpha", r.mmd_alpha);
  r.policy_temperature = get_search_float(p, "rollout_policy_temperature", r.policy_temperature);
  r.sample_action = get_search_bool(p, "rollout_sample_action", r.sample_action);
  return r;
}

class RolloutSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "rollout"; }
  bool supports_selfplay() const override { return false; }

  void validate(const NetMctsConfig& cfg, const SearchAlgorithmSpec& spec) const override {
    if (cfg.root_dirichlet_alpha > 0.0f || cfg.root_dirichlet_total_alpha > 0.0f ||
        cfg.root_dirichlet_shaped || cfg.root_dirichlet_epsilon > 0.0f ||
        cfg.root_policy_temperature != 1.0f) {
      throw std::invalid_argument(
          "NetMctsConfig: root Dirichlet noise and root policy temperature are "
          "PUCT exploration knobs; algorithm=rollout does not use them");
    }
    if (cfg.cover_root_edges) {
      throw std::invalid_argument(
          "NetMctsConfig: cover_root_edges is PUCT-only (algorithm=rollout)");
    }
    const RolloutParams r = parse_rollout_params(spec);
    if (r.depth < 0 || r.rollouts_per_action < 1 || r.max_candidates < 0 ||
        !(std::isfinite(r.mmd_eta) && r.mmd_eta > 0.0f) ||
        !(std::isfinite(r.mmd_alpha) && r.mmd_alpha >= 0.0f) ||
        !(std::isfinite(r.policy_temperature) && r.policy_temperature > 0.0f)) {
      throw std::invalid_argument(
          "NetMctsConfig.rollout: need depth >= 0, rollouts_per_action >= 1, "
          "max_candidates >= 0, mmd_eta > 0, mmd_alpha >= 0, policy_temperature > 0");
    }
  }

  ActionId search(const SearchContext& ctx) const override {
    const RolloutParams rc = parse_rollout_params(ctx.cfg.search_spec);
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

    std::vector<size_t> candidates(n_edges);
    for (size_t i = 0; i < n_edges; ++i) candidates[i] = i;
    if (rc.max_candidates > 0 && static_cast<size_t>(rc.max_candidates) < n_edges) {
      std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
        return root_node.edges[a].prior > root_node.edges[b].prior;
      });
      candidates.resize(static_cast<size_t>(rc.max_candidates));
    }
    const size_t n_cand = candidates.size();

    const bool timed = cfg.time_limit_ms > 0.0;
    const auto deadline = ctx.t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double, std::milli>(cfg.time_limit_ms));
    const size_t chunk = static_cast<size_t>(std::max(1, cfg.leaf_batch_size));
    const int worlds_per_wave = std::max(1, static_cast<int>(chunk / n_cand));
    const double inv_temp = 1.0 / static_cast<double>(rc.policy_temperature);

    struct Rollout {
      size_t cand = 0;
      std::unique_ptr<IGameState> state;
      std::unique_ptr<IBeliefTracker> tracker;
      std::mt19937_64 rng;
      int plies_left = 0;
      bool done = false;
      std::vector<float> value;
      std::unique_ptr<IGameState> masked;
      std::vector<ActionId> legal;
      std::vector<float> priors;
    };

    auto step = [&](Rollout& ro, ActionId action) {
      const int actor = ro.state->current_player();
      std::unique_ptr<IGameState> before;
      if (ro.tracker && cfg.events_only_extractor) before = ro.state->clone_state();
      rules.do_action_fast(*ro.state, action, ro.rng);
      if (before) {
        std::vector<PublicEvent> events = cfg.events_only_extractor(
            *before, action, *ro.state, root_player);
        ro.tracker->observe_public_event(
            actor, rules.public_action(*before, action), events);
      }
    };

    std::vector<std::vector<double>> value_sums(n_edges, std::vector<double>(static_cast<size_t>(np), 0.0));
    std::vector<int> counts(n_edges, 0);
    std::int64_t evaluations = 0;
    int rollouts_done = 0;
    int max_plies = 0;

    std::chrono::steady_clock::duration last_wave{};
    for (int r0 = 0; r0 < rc.rollouts_per_action; r0 += worlds_per_wave) {
      const auto wave_t0 = std::chrono::steady_clock::now();
      if (timed && r0 > 0 && wave_t0 + last_wave > deadline) break;
      const int r1 = std::min(rc.rollouts_per_action, r0 + worlds_per_wave);
      std::vector<Rollout> wave;
      wave.reserve(static_cast<size_t>(r1 - r0) * n_cand);
      for (int r = r0; r < r1; ++r) {
        std::mt19937_64 world_rng(board_ai::rng::derive_subseed(
            ctx.parent_seed, "rollout.world", static_cast<std::uint64_t>(r)));
        std::unique_ptr<IGameState> world = root.clone_state();
        std::unique_ptr<IBeliefTracker> world_tracker;
        if (cfg.root_belief_tracker) {
          world_tracker = cfg.root_belief_tracker->clone();
          world_tracker->randomize_unseen(*world, root_player, world_rng);
        }
        for (size_t c : candidates) {
          Rollout ro;
          ro.cand = c;
          ro.state = world->clone_state();
          if (world_tracker) ro.tracker = world_tracker->clone();
          ro.rng = world_rng;
          ro.plies_left = rc.depth;
          step(ro, root_node.edges[c].action);
          wave.push_back(std::move(ro));
        }
      }

      int plies = 0;
      while (true) {
        std::vector<Rollout*> need_eval;
        for (Rollout& ro : wave) {
          if (ro.done) continue;
          if (ro.state->is_terminal()) {
            ro.value = value_model.terminal_values(*ro.state);
            ro.done = true;
            continue;
          }
          ro.legal = rules.legal_actions(*ro.state);
          if (ro.legal.empty()) {
            throw std::runtime_error(
                "rollout search: legal_actions returned empty for non-terminal state");
          }
          ro.masked = make_masked_state(*ro.state, ro.state->schema_ref(),
                                        ro.state->current_player());
          need_eval.push_back(&ro);
        }
        if (need_eval.empty()) break;
        for (size_t b0 = 0; b0 < need_eval.size(); b0 += chunk) {
          const size_t b1 = std::min(need_eval.size(), b0 + chunk);
          std::vector<IPolicyValueEvaluator::BatchItem> items;
          items.reserve(b1 - b0);
          for (size_t b = b0; b < b1; ++b) {
            Rollout& ro = *need_eval[b];
            IPolicyValueEvaluator::BatchItem item;
            item.masked_state = ro.masked.get();
            item.perspective_player = ro.state->current_player();
            item.tracker = ro.tracker ? ro.tracker.get() : cfg.root_belief_tracker;
            item.legal_actions = &ro.legal;
            item.priors = &ro.priors;
            item.values = &ro.value;
            items.push_back(item);
          }
          evaluator.evaluate_batch(items);
          evaluations += static_cast<std::int64_t>(items.size());
        }
        for (Rollout* rp : need_eval) {
          Rollout& ro = *rp;
          detail::validate_leaf_values(ro.value, np, "rollout evaluation");
          ro.masked.reset();
          if (ro.plies_left <= 0) {
            ro.done = true;
            continue;
          }
          if (ro.priors.size() != ro.legal.size()) {
            throw std::runtime_error(
                "rollout search: evaluator returned " + std::to_string(ro.priors.size()) +
                " priors for " + std::to_string(ro.legal.size()) + " actions");
          }
          std::vector<double> w(ro.priors.size());
          for (size_t i = 0; i < w.size(); ++i) {
            const double p = std::max(0.0, static_cast<double>(ro.priors[i]));
            w[i] = inv_temp == 1.0 ? p : std::pow(p, inv_temp);
          }
          std::discrete_distribution<size_t> pick(w.begin(), w.end());
          const ActionId a = ro.legal[pick(ro.rng)];
          ro.value.clear();
          step(ro, a);
          ro.plies_left -= 1;
        }
        ++plies;
      }
      max_plies = std::max(max_plies, plies);

      for (Rollout& ro : wave) {
        auto& sum = value_sums[ro.cand];
        for (int p = 0; p < np; ++p) {
          sum[static_cast<size_t>(p)] += detail::clip_value(ro.value[static_cast<size_t>(p)], cfg.value_clip);
        }
        counts[ro.cand] += 1;
        ++rollouts_done;
      }
      last_wave = std::chrono::steady_clock::now() - wave_t0;
    }

    std::vector<double> z(n_edges, -std::numeric_limits<double>::infinity());
    const double denom = 1.0 + static_cast<double>(rc.mmd_alpha) * rc.mmd_eta;
    for (size_t c : candidates) {
      const double q = value_sums[c][static_cast<size_t>(root_player)] / counts[c];
      z[c] = (detail::safe_log(root_node.edges[c].prior) + rc.mmd_eta * q) / denom;
    }
    std::vector<float> target;
    detail::softmax_into(z, &target);

    size_t chosen = candidates.front();
    if (rc.sample_action) {
      std::mt19937_64 pick_rng(board_ai::rng::derive_subseed(ctx.parent_seed, "rollout.pick"));
      std::discrete_distribution<size_t> pick(target.begin(), target.end());
      chosen = pick(pick_rng);
    } else {
      for (size_t c : candidates) {
        if (target[c] > target[chosen]) chosen = c;
      }
    }

    if (stats) {
      const double sec = std::max(1e-9, std::chrono::duration<double>(
          std::chrono::steady_clock::now() - ctx.t0).count());
      stats->simulations_done = rollouts_done;
      stats->expanded_nodes = 1;
      stats->nodes_per_sec = static_cast<double>(evaluations) / sec;
      stats->max_depth_reached = max_plies;
      stats->network_evaluations = evaluations + 1;
      stats->root_actions.clear();
      stats->root_action_visits.clear();
      stats->root_edge_values.assign(n_edges, std::vector<double>(static_cast<size_t>(np), 0.0));
      for (size_t i = 0; i < n_edges; ++i) {
        stats->root_actions.push_back(root_node.edges[i].action);
        stats->root_action_visits.push_back(counts[i]);
        if (counts[i] > 0) {
          for (int p = 0; p < np; ++p) {
            stats->root_edge_values[i][static_cast<size_t>(p)] =
                value_sums[i][static_cast<size_t>(p)] / counts[i];
          }
        }
      }
      stats->root_values = stats->root_edge_values[chosen];
      stats->best_action_value = stats->root_values[static_cast<size_t>(root_player)];
      stats->root_policy_target = std::move(target);
      stats->selected_action = root_node.edges[chosen].action;
    }
    return root_node.edges[chosen].action;
  }
};

}  // namespace

namespace detail {

void register_rollout_search() {
  register_search_algorithm(std::make_shared<RolloutSearchAlgorithm>());
}

}  // namespace detail

}  // namespace board_ai::search
