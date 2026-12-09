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

#include "../core/masked_state.h"
#include "../core/rng_salt.h"
#include "net_mcts.h"

namespace board_ai::search {

namespace {

struct TurnBeamParams {
  int root_k = 16;             // 0 = all legal root actions
  int width = 32;              // active same-player beam width per ply
  int branch_k = 6;            // top prior children expanded per active beam node
  int min_per_root = 2;        // per-root-action diversity quota per ply
  int max_plies = 10;          // max same-player plies in Phase A
  float prior_weight = 0.05f;  // small avg log-prior weight in Phase A ranking
  int rerank_k = 16;           // top completed turns re-evaluated under CRN worlds
  int worlds = 8;              // CRN worlds shared across rerank_k candidates
  int opp_plies = 0;           // 0 = direct eval after turn end; >0 = opponent reply beam plies
  int opp_width = 2;           // opponent reply beam width per (cand, world)
  int opp_branch_k = 3;        // opponent children expanded per beam node
  float opp_prior_weight = 0.03f;
  bool dedup = true;           // state_hash() transposition deduplication
  float root_prior_bonus = 0.0f;  // optional log-prior tiebreak at final root selection
};

const std::unordered_set<std::string>& turn_beam_allowed_keys() {
  static const std::unordered_set<std::string> k = {
      "turn_beam_root_k",
      "turn_beam_width",
      "turn_beam_branch_k",
      "turn_beam_min_per_root",
      "turn_beam_max_plies",
      "turn_beam_prior_weight",
      "turn_beam_rerank_k",
      "turn_beam_worlds",
      "turn_beam_opp_plies",
      "turn_beam_opp_width",
      "turn_beam_opp_branch_k",
      "turn_beam_opp_prior_weight",
      "turn_beam_dedup",
      "turn_beam_root_prior_bonus",
  };
  return k;
}

TurnBeamParams parse_turn_beam_params(const SearchAlgorithmSpec& spec) {
  const SearchParamMap p = spec.resolved_params();
  validate_allowed_search_keys(p, turn_beam_allowed_keys(), "turn_beam");
  TurnBeamParams tb{};
  tb.root_k = get_search_int(p, "turn_beam_root_k", tb.root_k);
  tb.width = get_search_int(p, "turn_beam_width", tb.width);
  tb.branch_k = get_search_int(p, "turn_beam_branch_k", tb.branch_k);
  tb.min_per_root = get_search_int(p, "turn_beam_min_per_root", tb.min_per_root);
  tb.max_plies = get_search_int(p, "turn_beam_max_plies", tb.max_plies);
  tb.prior_weight = get_search_float(p, "turn_beam_prior_weight", tb.prior_weight);
  tb.rerank_k = get_search_int(p, "turn_beam_rerank_k", tb.rerank_k);
  tb.worlds = get_search_int(p, "turn_beam_worlds", tb.worlds);
  tb.opp_plies = get_search_int(p, "turn_beam_opp_plies", tb.opp_plies);
  tb.opp_width = get_search_int(p, "turn_beam_opp_width", tb.opp_width);
  tb.opp_branch_k = get_search_int(p, "turn_beam_opp_branch_k", tb.opp_branch_k);
  tb.opp_prior_weight = get_search_float(p, "turn_beam_opp_prior_weight", tb.opp_prior_weight);
  tb.dedup = get_search_bool(p, "turn_beam_dedup", tb.dedup);
  tb.root_prior_bonus = get_search_float(p, "turn_beam_root_prior_bonus", tb.root_prior_bonus);
  return tb;
}

void merge_root_edges(std::vector<int>& dst, const std::vector<int>& src) {
  for (int r : src) {
    if (std::find(dst.begin(), dst.end(), r) == dst.end()) {
      dst.push_back(r);
    }
  }
}

void apply_with_tracker(
    const IGameRules& rules,
    const NetMctsConfig& cfg,
    IGameState& state,
    IBeliefTracker* tracker,
    int root_player,
    ActionId act,
    std::mt19937_64& rng) {
  const int actor = state.current_player();
  std::unique_ptr<IGameState> before;
  if (tracker && cfg.events_only_extractor) {
    before = state.clone_state();
  }
  rules.do_action_fast(state, act, rng);
  if (before && tracker) {
    std::vector<PublicEvent> events = cfg.events_only_extractor(*before, act, state, root_player);
    tracker->observe_public_event(actor, rules.public_action(*before, act), events);
  }
}

struct PreEndKey {
  StateHash64 pre_hash = 0;
  ActionId end_action = -1;
  bool operator==(const PreEndKey& o) const {
    return pre_hash == o.pre_hash && end_action == o.end_action;
  }
};

struct PreEndKeyHash {
  size_t operator()(const PreEndKey& k) const {
    return static_cast<size_t>(k.pre_hash ^ (static_cast<std::uint64_t>(k.end_action) * 0x9e3779b97f4a7c15ULL));
  }
};

class TurnBeamSearchAlgorithm final : public ISearchAlgorithm {
 public:
  std::string name() const override { return "turn_beam"; }
  bool supports_selfplay() const override { return false; }

  void validate(const NetMctsConfig& cfg, const SearchAlgorithmSpec& spec) const override {
    if (cfg.root_dirichlet_alpha > 0.0f || cfg.root_dirichlet_total_alpha > 0.0f ||
        cfg.root_dirichlet_shaped || cfg.root_dirichlet_epsilon > 0.0f ||
        cfg.root_policy_temperature != 1.0f) {
      throw std::invalid_argument(
          "NetMctsConfig: root Dirichlet noise and root policy temperature are "
          "PUCT exploration knobs; algorithm=turn_beam does not use them");
    }
    if (cfg.cover_root_edges) {
      throw std::invalid_argument(
          "NetMctsConfig: cover_root_edges is PUCT-only (algorithm=turn_beam)");
    }
    const TurnBeamParams tb = parse_turn_beam_params(spec);
    if (tb.root_k < 0 || tb.width < 1 || tb.branch_k < 1 || tb.min_per_root < 0 ||
        tb.max_plies < 1 || tb.rerank_k < 0 || tb.worlds < 1 ||
        tb.opp_plies < 0 || tb.opp_width < 1 || tb.opp_branch_k < 1 ||
        !std::isfinite(tb.prior_weight) || !std::isfinite(tb.opp_prior_weight) ||
        !std::isfinite(tb.root_prior_bonus)) {
      throw std::invalid_argument(
          "NetMctsConfig.turn_beam: invalid parameter range");
    }
  }

  ActionId search(const SearchContext& ctx) const override {
    const TurnBeamParams tb = parse_turn_beam_params(ctx.cfg.search_spec);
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
    const int eval_chunk = std::max(64, cfg.leaf_batch_size);
    int net_evals = 1;  // root already evaluated by NetMcts::search_root

    auto materialize_masked = [&](const IGameState& s) -> std::unique_ptr<IGameState> {
      return make_masked_state(s, s.schema_ref(), s.current_player());
    };

    // Helper: evaluate a batch of (state, tracker, legal) -> priors, values.
    auto eval_nodes = [&](const std::vector<const IGameState*>& states,
                          const std::vector<const IBeliefTracker*>& trackers,
                          const std::vector<std::vector<ActionId>>& legals,
                          std::vector<std::vector<float>>& priors_out,
                          std::vector<std::vector<float>>& values_out) {
      const size_t m = states.size();
      priors_out.assign(m, {});
      values_out.assign(m, {});
      if (m == 0) return;
      std::vector<std::unique_ptr<IGameState>> masked(m);
      std::vector<std::pair<const IGameState*, int>> items(m);
      std::vector<const std::vector<ActionId>*> legal_ptrs(m);
      std::vector<std::vector<float>*> p_ptrs(m);
      std::vector<std::vector<float>*> v_ptrs(m);
      for (size_t i = 0; i < m; ++i) {
        masked[i] = materialize_masked(*states[i]);
        items[i] = {masked[i].get(), states[i]->current_player()};
        legal_ptrs[i] = &legals[i];
        p_ptrs[i] = &priors_out[i];
        v_ptrs[i] = &values_out[i];
      }
      detail::eval_batch_chunked(
          evaluator, items, trackers, legal_ptrs, p_ptrs, v_ptrs, eval_chunk);
      net_evals += static_cast<int>(m);
      for (size_t i = 0; i < m; ++i) {
        detail::validate_leaf_values(values_out[i], np, "turn_beam");
      }
    };

    // World 0 for Phase A deterministic turn expansion (with belief sample if any).
    std::mt19937_64 screen_rng(board_ai::rng::derive_subseed(ctx.parent_seed, "turn_beam.screen"));
    std::unique_ptr<IGameState> base_state = root.clone_state();
    std::unique_ptr<IBeliefTracker> base_tracker;
    if (cfg.root_belief_tracker != nullptr) {
      base_tracker = cfg.root_belief_tracker->clone();
      base_tracker->randomize_unseen(*base_state, root_player, screen_rng);
    }

    // Select root candidates sorted by prior descending.
    std::vector<int> root_cands(n_edges);
    std::iota(root_cands.begin(), root_cands.end(), 0);
    if (tb.root_k > 0 && static_cast<size_t>(tb.root_k) < n_edges) {
      std::stable_sort(root_cands.begin(), root_cands.end(), [&](int a, int b) {
        return root_node.edges[static_cast<size_t>(a)].prior >
               root_node.edges[static_cast<size_t>(b)].prior;
      });
      root_cands.resize(static_cast<size_t>(tb.root_k));
    }

    struct BeamNode {
      std::unique_ptr<IGameState> state;
      std::unique_ptr<IBeliefTracker> tracker;
      std::vector<int> root_edges;
      std::vector<ActionId> legal;
      std::vector<float> priors;
      float val_root = 0.0f;
      double log_prior_sum = 0.0;
      int depth = 0;
    };

    struct CompletedTurn {
      std::unique_ptr<IGameState> pre_end_state;
      std::unique_ptr<IBeliefTracker> pre_end_tracker;
      ActionId end_action = -1;
      std::unique_ptr<IGameState> post_state;  // 1-world post-transition state for screening
      std::vector<int> root_edges;
      float screen_val = 0.0f;
      double log_prior_sum = 0.0;
      int depth = 0;
      bool terminal = false;
    };

    std::vector<BeamNode> beam;
    std::vector<CompletedTurn> completed;
    std::unordered_map<PreEndKey, size_t, PreEndKeyHash> completed_index;

    // Track best fallback value per root edge (in case a root action never finishes turn within max_plies).
    std::vector<bool> root_has_val(n_edges, false);
    std::vector<double> root_best_val(n_edges, -std::numeric_limits<double>::infinity());

    // ---- Depth 0: expand selected root actions ----
    {
      std::vector<BeamNode> next_beam;
      std::unordered_map<StateHash64, size_t> next_idx;
      std::vector<size_t> new_comp_indices;

      const StateHash64 root_h = base_state->state_hash_for_perspective(root_player);
      for (int ei : root_cands) {
        const ActionId act = root_node.edges[static_cast<size_t>(ei)].action;
        const double lp = detail::safe_log(root_node.edges[static_cast<size_t>(ei)].prior);
        std::unique_ptr<IGameState> st = base_state->clone_state();
        std::unique_ptr<IBeliefTracker> tr = base_tracker ? base_tracker->clone() : nullptr;
        std::mt19937_64 step_rng(screen_rng());
        apply_with_tracker(rules, cfg, *st, tr.get(), root_player, act, step_rng);

        if (st->is_terminal() || st->current_player() != root_player) {
          PreEndKey pk{root_h, act};
          auto cit = completed_index.find(pk);
          if (tb.dedup && cit != completed_index.end()) {
            CompletedTurn& ct = completed[cit->second];
            merge_root_edges(ct.root_edges, {ei});
            ct.log_prior_sum = std::max(ct.log_prior_sum, lp);
          } else {
            CompletedTurn ct;
            ct.pre_end_state = base_state->clone_state();
            ct.pre_end_tracker = base_tracker ? base_tracker->clone() : nullptr;
            ct.end_action = act;
            ct.terminal = st->is_terminal();
            if (ct.terminal) {
              const auto tv = value_model.terminal_values(*st);
              ct.screen_val = detail::clip_value(tv[static_cast<size_t>(root_player)], cfg.value_clip);
            }
            ct.post_state = std::move(st);
            ct.root_edges = {ei};
            ct.log_prior_sum = lp;
            ct.depth = 1;
            const size_t idx = completed.size();
            completed.push_back(std::move(ct));
            completed_index.emplace(pk, idx);
            if (!completed[idx].terminal) new_comp_indices.push_back(idx);
          }
        } else {
          const StateHash64 h = st->state_hash_for_perspective(root_player);
          auto it = next_idx.find(h);
          if (tb.dedup && it != next_idx.end()) {
            BeamNode& bn = next_beam[it->second];
            merge_root_edges(bn.root_edges, {ei});
            bn.log_prior_sum = std::max(bn.log_prior_sum, lp);
          } else {
            BeamNode bn;
            bn.state = std::move(st);
            bn.tracker = std::move(tr);
            bn.root_edges = {ei};
            bn.log_prior_sum = lp;
            bn.depth = 1;
            const size_t idx = next_beam.size();
            next_beam.push_back(std::move(bn));
            next_idx.emplace(h, idx);
          }
        }
      }

      // Single giant GPU batch for all depth-1 states (both continuing and newly completed non-terminal).
      const size_t n_cont = next_beam.size();
      const size_t n_comp = new_comp_indices.size();
      std::vector<const IGameState*> eval_states;
      std::vector<const IBeliefTracker*> eval_trackers;
      std::vector<std::vector<ActionId>> eval_legals;
      eval_states.reserve(n_cont + n_comp);
      eval_trackers.reserve(n_cont + n_comp);
      eval_legals.reserve(n_cont + n_comp);
      for (size_t i = 0; i < n_cont; ++i) {
        eval_states.push_back(next_beam[i].state.get());
        eval_trackers.push_back(next_beam[i].tracker ? next_beam[i].tracker.get() : cfg.root_belief_tracker);
        eval_legals.push_back(rules.legal_actions(*next_beam[i].state));
      }
      for (size_t idx : new_comp_indices) {
        eval_states.push_back(completed[idx].post_state.get());
        eval_trackers.push_back(cfg.root_belief_tracker);
        eval_legals.push_back(rules.legal_actions(*completed[idx].post_state));
      }
      std::vector<std::vector<float>> priors_out, vals_out;
      eval_nodes(eval_states, eval_trackers, eval_legals, priors_out, vals_out);
      for (size_t i = 0; i < n_cont; ++i) {
        next_beam[i].legal = std::move(eval_legals[i]);
        next_beam[i].priors = std::move(priors_out[i]);
        next_beam[i].val_root = detail::clip_value(vals_out[i][static_cast<size_t>(root_player)], cfg.value_clip);
      }
      for (size_t j = 0; j < n_comp; ++j) {
        CompletedTurn& ct = completed[new_comp_indices[j]];
        ct.screen_val = detail::clip_value(vals_out[n_cont + j][static_cast<size_t>(root_player)], cfg.value_clip);
      }
      beam = std::move(next_beam);
    }

    auto beam_score = [&](const BeamNode& bn) -> double {
      const double avg_lp = bn.depth > 0 ? (bn.log_prior_sum / static_cast<double>(bn.depth)) : 0.0;
      return static_cast<double>(bn.val_root) + static_cast<double>(tb.prior_weight) * avg_lp;
    };

    // Prune active beam to width while enforcing per-root-action diversity quota.
    auto prune_beam = [&](std::vector<BeamNode>& cur) {
      if (static_cast<int>(cur.size()) <= tb.width) return;
      std::vector<size_t> order(cur.size());
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return beam_score(cur[a]) > beam_score(cur[b]);
      });

      std::vector<char> chosen(cur.size(), 0);
      std::vector<size_t> kept;
      kept.reserve(static_cast<size_t>(tb.width));

      if (tb.min_per_root > 0) {
        std::vector<int> root_counts(n_edges, 0);
        for (size_t idx : order) {
          if (static_cast<int>(kept.size()) >= tb.width) break;
          bool needed = false;
          for (int r : cur[idx].root_edges) {
            if (root_counts[static_cast<size_t>(r)] < tb.min_per_root) {
              needed = true;
              break;
            }
          }
          if (needed) {
            chosen[idx] = 1;
            kept.push_back(idx);
            for (int r : cur[idx].root_edges) {
              ++root_counts[static_cast<size_t>(r)];
            }
          }
        }
      }
      for (size_t idx : order) {
        if (static_cast<int>(kept.size()) >= tb.width) break;
        if (!chosen[idx]) {
          chosen[idx] = 1;
          kept.push_back(idx);
        }
      }
      std::vector<BeamNode> next;
      next.reserve(kept.size());
      for (size_t idx : kept) next.push_back(std::move(cur[idx]));
      cur = std::move(next);
    };

    // ---- Phase A: Iterative same-player deterministic beam expansion ----
    for (int d = 1; d < tb.max_plies && !beam.empty(); ++d) {
      prune_beam(beam);

      std::vector<BeamNode> next_beam;
      std::unordered_map<StateHash64, size_t> next_idx;
      std::vector<size_t> new_comp_indices;

      for (size_t bi = 0; bi < beam.size(); ++bi) {
        BeamNode& parent = beam[bi];
        const size_t n_leg = parent.legal.size();
        if (n_leg == 0) continue;

        // Top branch_k children by policy prior.
        std::vector<size_t> child_ord(n_leg);
        std::iota(child_ord.begin(), child_ord.end(), 0);
        const size_t k_exp = std::min(n_leg, static_cast<size_t>(tb.branch_k));
        if (k_exp < n_leg) {
          std::partial_sort(
              child_ord.begin(), child_ord.begin() + static_cast<std::ptrdiff_t>(k_exp),
              child_ord.end(), [&](size_t a, size_t b) {
                return parent.priors[a] > parent.priors[b];
              });
          child_ord.resize(k_exp);
        }

        const StateHash64 pre_h = parent.state->state_hash_for_perspective(root_player);
        for (size_t ci : child_ord) {
          const ActionId act = parent.legal[ci];
          const double lp = parent.log_prior_sum + detail::safe_log(parent.priors[ci]);
          std::unique_ptr<IGameState> st = parent.state->clone_state();
          std::unique_ptr<IBeliefTracker> tr = parent.tracker ? parent.tracker->clone() : nullptr;
          std::mt19937_64 step_rng(screen_rng());
          apply_with_tracker(rules, cfg, *st, tr.get(), root_player, act, step_rng);

          if (st->is_terminal() || st->current_player() != root_player) {
            PreEndKey pk{pre_h, act};
            auto cit = completed_index.find(pk);
            if (tb.dedup && cit != completed_index.end()) {
              CompletedTurn& ct = completed[cit->second];
              merge_root_edges(ct.root_edges, parent.root_edges);
              ct.log_prior_sum = std::max(ct.log_prior_sum, lp);
            } else {
              CompletedTurn ct;
              ct.pre_end_state = parent.state->clone_state();
              ct.pre_end_tracker = parent.tracker ? parent.tracker->clone() : nullptr;
              ct.end_action = act;
              ct.terminal = st->is_terminal();
              if (ct.terminal) {
                const auto tv = value_model.terminal_values(*st);
                ct.screen_val = detail::clip_value(tv[static_cast<size_t>(root_player)], cfg.value_clip);
              }
              ct.post_state = std::move(st);
              ct.root_edges = parent.root_edges;
              ct.log_prior_sum = lp;
              ct.depth = d + 1;
              const size_t idx = completed.size();
              completed.push_back(std::move(ct));
              completed_index.emplace(pk, idx);
              if (!completed[idx].terminal) new_comp_indices.push_back(idx);
            }
          } else {
            const StateHash64 h = st->state_hash_for_perspective(root_player);
            auto it = next_idx.find(h);
            if (tb.dedup && it != next_idx.end()) {
              BeamNode& bn = next_beam[it->second];
              merge_root_edges(bn.root_edges, parent.root_edges);
              bn.log_prior_sum = std::max(bn.log_prior_sum, lp);
            } else {
              BeamNode bn;
              bn.state = std::move(st);
              bn.tracker = std::move(tr);
              bn.root_edges = parent.root_edges;
              bn.log_prior_sum = lp;
              bn.depth = d + 1;
              const size_t idx = next_beam.size();
              next_beam.push_back(std::move(bn));
              next_idx.emplace(h, idx);
            }
          }
        }
      }

      const size_t n_cont = next_beam.size();
      const size_t n_comp = new_comp_indices.size();
      if (n_cont + n_comp == 0) {
        beam.clear();
        break;
      }

      std::vector<const IGameState*> eval_states;
      std::vector<const IBeliefTracker*> eval_trackers;
      std::vector<std::vector<ActionId>> eval_legals;
      eval_states.reserve(n_cont + n_comp);
      eval_trackers.reserve(n_cont + n_comp);
      eval_legals.reserve(n_cont + n_comp);
      for (size_t i = 0; i < n_cont; ++i) {
        eval_states.push_back(next_beam[i].state.get());
        eval_trackers.push_back(next_beam[i].tracker ? next_beam[i].tracker.get() : cfg.root_belief_tracker);
        eval_legals.push_back(rules.legal_actions(*next_beam[i].state));
      }
      for (size_t idx : new_comp_indices) {
        eval_states.push_back(completed[idx].post_state.get());
        eval_trackers.push_back(cfg.root_belief_tracker);
        eval_legals.push_back(rules.legal_actions(*completed[idx].post_state));
      }
      std::vector<std::vector<float>> priors_out, vals_out;
      eval_nodes(eval_states, eval_trackers, eval_legals, priors_out, vals_out);
      for (size_t i = 0; i < n_cont; ++i) {
        next_beam[i].legal = std::move(eval_legals[i]);
        next_beam[i].priors = std::move(priors_out[i]);
        next_beam[i].val_root = detail::clip_value(vals_out[i][static_cast<size_t>(root_player)], cfg.value_clip);
      }
      for (size_t j = 0; j < n_comp; ++j) {
        CompletedTurn& ct = completed[new_comp_indices[j]];
        ct.screen_val = detail::clip_value(vals_out[n_cont + j][static_cast<size_t>(root_player)], cfg.value_clip);
      }
      beam = std::move(next_beam);
    }

    // Record fallback values from any remaining active beam nodes.
    for (const BeamNode& bn : beam) {
      for (int r : bn.root_edges) {
        const size_t ur = static_cast<size_t>(r);
        if (!root_has_val[ur] || static_cast<double>(bn.val_root) > root_best_val[ur]) {
          root_has_val[ur] = true;
          root_best_val[ur] = static_cast<double>(bn.val_root);
        }
      }
    }

    // ---- Phase B: CRN Multi-World Re-Ranking + Lockstep Opponent Reply Beam ----
    if (!completed.empty()) {
      if (tb.rerank_k == 0 || (tb.worlds <= 1 && tb.opp_plies == 0)) {
        // Direct Phase A screen values (fast 1-world mode).
        for (const CompletedTurn& ct : completed) {
          for (int r : ct.root_edges) {
            const size_t ur = static_cast<size_t>(r);
            if (!root_has_val[ur] || static_cast<double>(ct.screen_val) > root_best_val[ur]) {
              root_has_val[ur] = true;
              root_best_val[ur] = static_cast<double>(ct.screen_val);
            }
          }
        }
      } else {
        // Select top rerank_k completed turns, guaranteeing best representative per root action.
        std::vector<size_t> comp_ord(completed.size());
        std::iota(comp_ord.begin(), comp_ord.end(), 0);
        std::stable_sort(comp_ord.begin(), comp_ord.end(), [&](size_t a, size_t b) {
          return completed[a].screen_val > completed[b].screen_val;
        });

        const size_t max_sel = std::min(completed.size(), static_cast<size_t>(tb.rerank_k));
        std::vector<char> sel_flag(completed.size(), 0);
        std::vector<size_t> selected;
        selected.reserve(max_sel);

        // First: guarantee at least 1 representative per root action that completed a turn.
        std::vector<char> root_covered(n_edges, 0);
        for (size_t idx : comp_ord) {
          if (selected.size() >= max_sel) break;
          bool covers_new = false;
          for (int r : completed[idx].root_edges) {
            if (!root_covered[static_cast<size_t>(r)]) {
              covers_new = true;
              break;
            }
          }
          if (covers_new) {
            sel_flag[idx] = 1;
            selected.push_back(idx);
            for (int r : completed[idx].root_edges) {
              root_covered[static_cast<size_t>(r)] = 1;
            }
          }
        }
        // Second: fill remaining slots with globally highest screen_val candidates.
        for (size_t idx : comp_ord) {
          if (selected.size() >= max_sel) break;
          if (!sel_flag[idx]) {
            sel_flag[idx] = 1;
            selected.push_back(idx);
          }
        }

        const size_t n_sel = selected.size();
        const int W = tb.worlds;
        const size_t M = n_sel * static_cast<size_t>(W);

        // Shared CRN world seeds: every candidate c sees the EXACT same RNG stream for world w.
        std::vector<std::uint64_t> world_seeds(static_cast<size_t>(W));
        for (int w = 0; w < W; ++w) {
          world_seeds[static_cast<size_t>(w)] = board_ai::rng::derive_subseed(
              ctx.parent_seed, "turn_beam.world", static_cast<std::uint64_t>(w));
        }

        struct OppNode {
          std::unique_ptr<IGameState> state;
          std::unique_ptr<IBeliefTracker> tracker;
          std::vector<ActionId> legal;
          std::vector<float> priors;
          float val_root = 0.0f;
          double log_prior_sum = 0.0;
          int depth = 0;
          bool done = false;
        };

        // Per (cand, world) opponent beam and best opponent reply value (min val_root).
        std::vector<std::vector<OppNode>> opp_beams(M);
        std::vector<double> slot_best_opp(M, std::numeric_limits<double>::infinity());
        std::vector<bool> slot_has_done(M, false);

        // Initial post-end-turn states across all M = n_sel * W slots.
        std::vector<size_t> init_eval_slots;
        std::vector<const IGameState*> init_states;
        std::vector<const IBeliefTracker*> init_trackers;
        std::vector<std::vector<ActionId>> init_legals;
        init_eval_slots.reserve(M);
        init_states.reserve(M);
        init_trackers.reserve(M);
        init_legals.reserve(M);

        for (size_t ci = 0; ci < n_sel; ++ci) {
          const CompletedTurn& ct = completed[selected[ci]];
          for (int w = 0; w < W; ++w) {
            const size_t slot = ci * static_cast<size_t>(W) + static_cast<size_t>(w);
            std::mt19937_64 wrng(world_seeds[static_cast<size_t>(w)]);
            std::unique_ptr<IGameState> st = ct.pre_end_state->clone_state();
            std::unique_ptr<IBeliefTracker> tr = ct.pre_end_tracker ? ct.pre_end_tracker->clone() : nullptr;
            apply_with_tracker(rules, cfg, *st, tr.get(), root_player, ct.end_action, wrng);

            OppNode on;
            if (st->is_terminal()) {
              const auto tv = value_model.terminal_values(*st);
              on.val_root = detail::clip_value(tv[static_cast<size_t>(root_player)], cfg.value_clip);
              on.done = true;
              slot_has_done[slot] = true;
              slot_best_opp[slot] = static_cast<double>(on.val_root);
              on.state = std::move(st);
              on.tracker = std::move(tr);
              opp_beams[slot].push_back(std::move(on));
            } else {
              on.state = std::move(st);
              on.tracker = std::move(tr);
              on.done = (tb.opp_plies == 0) || (on.state->current_player() == root_player);
              init_eval_slots.push_back(slot);
              init_states.push_back(on.state.get());
              init_trackers.push_back(on.tracker ? on.tracker.get() : cfg.root_belief_tracker);
              init_legals.push_back(rules.legal_actions(*on.state));
              opp_beams[slot].push_back(std::move(on));
            }
          }
        }

        if (!init_eval_slots.empty()) {
          std::vector<std::vector<float>> priors_out, vals_out;
          eval_nodes(init_states, init_trackers, init_legals, priors_out, vals_out);
          for (size_t i = 0; i < init_eval_slots.size(); ++i) {
            const size_t slot = init_eval_slots[i];
            OppNode& on = opp_beams[slot][0];
            on.legal = std::move(init_legals[i]);
            on.priors = std::move(priors_out[i]);
            on.val_root = detail::clip_value(vals_out[i][static_cast<size_t>(root_player)], cfg.value_clip);
            if (on.done) {
              slot_has_done[slot] = true;
              slot_best_opp[slot] = static_cast<double>(on.val_root);
            }
          }
        }

        // Optional Lockstep Opponent Reply Beam (minimizes val_root across opponent's full turn).
        for (int od = 0; od < tb.opp_plies; ++od) {
          struct PendingOppChild {
            size_t slot = 0;
            OppNode node;
          };
          std::vector<PendingOppChild> pending;
          std::vector<const IGameState*> eval_st;
          std::vector<const IBeliefTracker*> eval_tr;
          std::vector<std::vector<ActionId>> eval_lg;
          std::vector<size_t> eval_pending_idx;

          for (size_t slot = 0; slot < M; ++slot) {
            auto& ob = opp_beams[slot];
            if (ob.empty()) continue;

            // Prune opponent beam to opp_width (opponent minimizes val_root).
            if (static_cast<int>(ob.size()) > tb.opp_width) {
              auto opp_score = [&](const OppNode& x) {
                const double avg_lp = x.depth > 0 ? (x.log_prior_sum / static_cast<double>(x.depth)) : 0.0;
                return -static_cast<double>(x.val_root) + static_cast<double>(tb.opp_prior_weight) * avg_lp;
              };
              std::stable_sort(ob.begin(), ob.end(), [&](const OppNode& a, const OppNode& b) {
                return opp_score(a) > opp_score(b);
              });
              ob.resize(static_cast<size_t>(tb.opp_width));
            }

            std::unordered_set<StateHash64> seen_slot;
            const int w = static_cast<int>(slot % static_cast<size_t>(W));
            std::mt19937_64 orng(board_ai::rng::derive_subseed(
                world_seeds[static_cast<size_t>(w)], "turn_beam.opp", static_cast<std::uint64_t>(od)));

            for (OppNode& parent : ob) {
              if (parent.done || parent.legal.empty()) continue;
              const size_t n_leg = parent.legal.size();
              std::vector<size_t> ord(n_leg);
              std::iota(ord.begin(), ord.end(), 0);
              const size_t k_exp = std::min(n_leg, static_cast<size_t>(tb.opp_branch_k));
              if (k_exp < n_leg) {
                std::partial_sort(
                    ord.begin(), ord.begin() + static_cast<std::ptrdiff_t>(k_exp),
                    ord.end(), [&](size_t a, size_t b) {
                      return parent.priors[a] > parent.priors[b];
                    });
                ord.resize(k_exp);
              }
              for (size_t idx : ord) {
                std::unique_ptr<IGameState> st = parent.state->clone_state();
                std::unique_ptr<IBeliefTracker> tr = parent.tracker ? parent.tracker->clone() : nullptr;
                std::mt19937_64 step_rng(orng());
                apply_with_tracker(rules, cfg, *st, tr.get(), root_player, parent.legal[idx], step_rng);

                if (tb.dedup && !st->is_terminal()) {
                  const StateHash64 h = st->state_hash_for_perspective(st->current_player());
                  if (!seen_slot.insert(h).second) continue;
                }
                OppNode child;
                child.log_prior_sum = parent.log_prior_sum + detail::safe_log(parent.priors[idx]);
                child.depth = parent.depth + 1;
                if (st->is_terminal()) {
                  const auto tv = value_model.terminal_values(*st);
                  child.val_root = detail::clip_value(tv[static_cast<size_t>(root_player)], cfg.value_clip);
                  child.done = true;
                  slot_has_done[slot] = true;
                  slot_best_opp[slot] = std::min(slot_best_opp[slot], static_cast<double>(child.val_root));
                } else {
                  child.done = (st->current_player() == root_player) || (od + 1 == tb.opp_plies);
                  child.state = std::move(st);
                  child.tracker = std::move(tr);
                  const size_t p_idx = pending.size();
                  pending.push_back(PendingOppChild{slot, std::move(child)});
                  eval_pending_idx.push_back(p_idx);
                  eval_st.push_back(pending.back().node.state.get());
                  eval_tr.push_back(pending.back().node.tracker
                      ? pending.back().node.tracker.get() : cfg.root_belief_tracker);
                  eval_lg.push_back(rules.legal_actions(*pending.back().node.state));
                }
              }
            }
            ob.clear();
          }

          if (eval_st.empty()) break;
          std::vector<std::vector<float>> priors_out, vals_out;
          eval_nodes(eval_st, eval_tr, eval_lg, priors_out, vals_out);
          for (size_t i = 0; i < eval_pending_idx.size(); ++i) {
            PendingOppChild& pc = pending[eval_pending_idx[i]];
            pc.node.legal = std::move(eval_lg[i]);
            pc.node.priors = std::move(priors_out[i]);
            pc.node.val_root = detail::clip_value(vals_out[i][static_cast<size_t>(root_player)], cfg.value_clip);
            if (pc.node.done) {
              slot_has_done[pc.slot] = true;
              slot_best_opp[pc.slot] = std::min(
                  slot_best_opp[pc.slot], static_cast<double>(pc.node.val_root));
            } else {
              opp_beams[pc.slot].push_back(std::move(pc.node));
            }
          }
        }

        // Aggregate CRN worlds per candidate and propagate Turn-Max to all reachable root edges.
        for (size_t ci = 0; ci < n_sel; ++ci) {
          double sum_v = 0.0;
          int cnt = 0;
          for (int w = 0; w < W; ++w) {
            const size_t slot = ci * static_cast<size_t>(W) + static_cast<size_t>(w);
            if (slot_has_done[slot]) {
              sum_v += slot_best_opp[slot];
              ++cnt;
            } else if (!opp_beams[slot].empty()) {
              double min_v = std::numeric_limits<double>::infinity();
              for (const OppNode& on : opp_beams[slot]) {
                min_v = std::min(min_v, static_cast<double>(on.val_root));
              }
              sum_v += min_v;
              ++cnt;
            }
          }
          const double cand_val = cnt > 0 ? (sum_v / static_cast<double>(cnt))
                                          : static_cast<double>(completed[selected[ci]].screen_val);
          for (int r : completed[selected[ci]].root_edges) {
            const size_t ur = static_cast<size_t>(r);
            if (!root_has_val[ur] || cand_val > root_best_val[ur]) {
              root_has_val[ur] = true;
              root_best_val[ur] = cand_val;
            }
          }
        }
      }
    }

    // ---- Final root action selection ----
    int best_edge = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n_edges; ++i) {
      if (!root_has_val[i]) continue;
      const double sc = root_best_val[i] +
          static_cast<double>(tb.root_prior_bonus) * detail::safe_log(root_node.edges[i].prior);
      if (sc > best_score) {
        best_score = sc;
        best_edge = static_cast<int>(i);
      }
    }
    if (best_score == -std::numeric_limits<double>::infinity()) {
      // Degenerate fallback: pick highest prior edge.
      float best_p = -1.0f;
      for (size_t i = 0; i < n_edges; ++i) {
        if (root_node.edges[i].prior > best_p) {
          best_p = root_node.edges[i].prior;
          best_edge = static_cast<int>(i);
        }
      }
    }

    if (stats) {
      const double sec = std::max(1e-9, std::chrono::duration<double>(
          std::chrono::steady_clock::now() - ctx.t0).count());
      stats->simulations_done = net_evals;
      stats->expanded_nodes = net_evals;
      stats->nodes_per_sec = static_cast<double>(net_evals) / sec;
      stats->max_depth_reached = tb.max_plies + tb.opp_plies;
      stats->network_evaluations = net_evals;
      stats->root_actions.clear();
      stats->root_action_visits.clear();
      stats->root_edge_values.assign(n_edges, std::vector<double>(static_cast<size_t>(np), 0.0));
      for (size_t i = 0; i < n_edges; ++i) {
        stats->root_actions.push_back(root_node.edges[i].action);
        stats->root_action_visits.push_back(
            root_has_val[i] ? ((static_cast<int>(i) == best_edge) ? net_evals : 1) : 0);
        if (root_has_val[i]) {
          stats->root_edge_values[i][static_cast<size_t>(root_player)] = root_best_val[i];
          if (np == 2) {
            stats->root_edge_values[i][static_cast<size_t>(1 - root_player)] = -root_best_val[i];
          }
        }
      }
      const double bv = root_has_val[static_cast<size_t>(best_edge)]
          ? root_best_val[static_cast<size_t>(best_edge)]
          : static_cast<double>(root_node.raw_value);
      stats->root_values.assign(static_cast<size_t>(np), 0.0);
      stats->root_values[static_cast<size_t>(root_player)] = bv;
      if (np == 2) {
        stats->root_values[static_cast<size_t>(1 - root_player)] = -bv;
      }
      stats->best_action_value = bv;
      stats->selected_action = root_node.edges[static_cast<size_t>(best_edge)].action;
    }

    return root_node.edges[static_cast<size_t>(best_edge)].action;
  }
};

}  // namespace

namespace detail {

void register_turn_beam_search() {
  register_search_algorithm(std::make_shared<TurnBeamSearchAlgorithm>());
}

}  // namespace detail

}  // namespace board_ai::search
