#pragma once

#include <cstdint>
#include <vector>

#include <functional>
#include <optional>

#include "../core/belief_evaluator.h"
#include "../core/belief_feature_extractor.h"
#include "../core/belief_tracker.h"
#include "../core/game_interfaces.h"
#include "../core/masked_state.h"
#include "search_algorithm.h"
#include "tail_solver.h"

namespace board_ai::search {

// Opponent-node selection mode (Smooth-UCT-style toggle).
//
// kPuct (default): every node — root and opponents — uses the active search
// algorithm's interior selection policy (UCT2 + PUCT for puct/turn_puct, or
// deterministic completed-Q policy improvement for gumbel/turn_gumbel).
//
// kFrozenPrior: descent on opponent nodes (cur_idx != 0 AND
// to_play != root acting player) bypasses bandit / completed-Q optimization
// and samples directly from the policy head's prior, which was set at the
// node's expansion and never updated. Mitigates ISMCTS strategy fusion /
// opponent omniscience: with bandit or completed-Q selection on opponent
// nodes, repeated visits inside a determinized world optimize opponent Q
// toward "best response to this sim's sampled truth" — leaking the
// root-player certainty fixed by determinization. Frozen-prior turns opponent
// moves into a fixed stochastic transition policy across descent visits, with
// no per-sim feedback to exploit.
//
// Root (cur_idx == 0) and root-player interior continuation/future nodes
// (to_play == root acting player) ALWAYS use the active search algorithm
// (PUCT or Gumbel Sequential Halving / completed-Q interior selection).
// Backup, DAG sharing, hash, encoder, tracker, dirichlet, cover_root_edges
// are unaffected (and turn_max softmax-max backup is automatically suppressed
// on frozen-prior opponent nodes since they sample from prior rather than
// maximizing).
// kMmd: KL-regularized Mirror Descent / MMD opponent selection (with visit
// shrinkage toward V_opp). Keeps low-prior noisy traps near prior while
// swiftly escalating multi-step opponent combos and backing up MMD value.
enum class OpponentSelection {
  kPuct = 0,
  kFrozenPrior = 1,
  kMmd = 2,
};

// Search algorithms are registered behind ISearchAlgorithm (search_algorithm.h)
// and selected via NetMctsConfig::search_spec.algorithm ("puct", "gumbel",
// "rollout", "exact_bag", or any custom registered algorithm). All algorithms
// share the belief hook, tail solver, root expansion, and forced-move shortcut,
// and work uniformly across training (selfplay) and inference (eval/arena/web).

// ISMCTS MCTS config. The hidden-info machinery is driven entirely by
// root_belief_tracker:
//   - If non-null, each sampled world clones the root state and calls
//     `tracker->randomize_unseen(*world_state, rng)` once at world entry, to
//     sample a belief-consistent hidden world. Inner sims clone that world
//     template; descent is deterministic within the sampled world except for
//     caller-owned do_action_fast RNG draws.
//   - Tree nodes are keyed by `state.state_hash_for_perspective(current_player)`,
//     which combines public fields + acting player's private fields +
//     step_count (DAG acyclicity). Different paths that reach the same
//     (public, acting-player-private, step_count) triple share a node via
//     a global hash→node_index table — the tree is a DAG, not a pure tree.
//   - No chance node machinery: physical randomness resolves at root-sampling time.
struct NetMctsConfig {
  int simulations = 200;
  // Wall-clock budget for the whole search, in milliseconds (measured from
  // the start of the tree build, so root expansion counts against it).
  //   0 (default): run exactly `simulations`.
  //   > 0: stop at the first sim boundary past the deadline, with
  //        `simulations` as a ceiling; at least one sim always runs.
  //        When world_cap > 0 the K worlds are visited round-robin, one sim
  //        per visit, so a search cut short still spreads its sims over
  //        every sampled world instead of exhausting the first few.
  // stats.simulations_done reports how many sims actually ran.
  double time_limit_ms = 0.0;
  // Bound on distinct ISMCTS root determinizations (cached worlds) per search.
  // At each world's first use, randomize_unseen runs once to build a
  // world_state/world_tracker template; subsequent sims assigned to that world
  // clone the template so descent's do_action_fast draws fan out consistently
  // inside the shared determinization and deepen subtrees in the hash→node DAG.
  //
  // - PUCT (timed & untimed):
  //     world_cap == 0 (default): uncapped — one fresh world per sim (`wk = sim`).
  //     world_cap > 0: K = clamp(world_cap, 1, simulations) cached worlds,
  //     visited round-robin (`wk = sim % K`) so early, mid, and late sims
  //     cover all K worlds evenly.
  // - Gumbel (Sequential Halving):
  //     Slice-aligned worlds — every surviving root action evaluated in the
  //     same halving slice shares the exact same world `wk` (Common Random
  //     Numbers paired comparison; avoids gcd(m_active, K) action-to-world
  //     aliasing), while across slices `wk = slice % K` cycles evenly through
  //     all K worlds (with `world_cap == 0`, K = num_slices so each slice
  //     draws a fresh world and every visit to a root action sees an
  //     independent world).
  // Recommended for hidden-info games with wide action spaces (e.g. 6 nimmt!)
  // where re-sampling a fresh world every sim starves depth inside subtrees.
  int world_cap = 0;
  float c_puct = 1.4f;
  // First-play urgency for unvisited edges in PUCT. Unset: Q = 0 (legacy).
  // Set to r >= 0: Q = Q(node) - r * sqrt(sum of priors of visited edges)
  // (Leela / KataGo FPU reduction), so unexplored moves are judged relative
  // to how the position is going instead of as an even game.
  std::optional<float> fpu_reduction{};
  // UCT2 parent count: the sqrt() numerator of a non-root node's exploration
  // term. There are no chance nodes, so one edge can lead to several nodes
  // (a visible chance outcome, or the next player's hand in the sampled
  // world).
  //   true  (default): traversals of the incoming edge that arrived at THIS
  //          node. Equals the edge's visit count when the edge has a single
  //          outcome, and the node's own visit count when the node has a
  //          single incoming edge (plain PUCT).
  //   false: the incoming edge's visit count over all its outcomes (the
  //          behavior before this field existed), which overstates the
  //          count at an outcome of probability p by a factor 1/p.
  //          Kept for A/B comparison.
  bool uct2_arrival_visits = true;
  int max_depth = 128;
  float value_clip = 1.0f;
  float root_dirichlet_alpha = 0.0f;
  float root_dirichlet_epsilon = 0.0f;
  // Root noise sized by the number of root actions (AlphaZero / KataGo
  // convention): per-action alpha = root_dirichlet_total_alpha / N, so the
  // noise keeps the same total concentration whether the root has 5 legal
  // actions or 500. With the fixed root_dirichlet_alpha the total grows with
  // N and the noise turns into a near-uniform smear on wide roots. 0 = off;
  // > 0 replaces root_dirichlet_alpha (setting both is rejected).
  float root_dirichlet_total_alpha = 0.0f;
  // KataGo shaped Dirichlet noise (requires root_dirichlet_total_alpha > 0 when
  // true): half of total_alpha is distributed uniformly (1 / N) across legal
  // root actions, and the other half is concentrated on plausible / blind-spot
  // actions whose log-prior (capped at max(0.01, 1 / N) so the top move does
  // not hog the shaped share) exceeds the mean log-prior.
  bool root_dirichlet_shaped = false;
  // Root policy softmax temperature (KataGo / SAI). Root priors become
  // p^(1/T), renormalised, before the noise is mixed in. PUCT sharpens the
  // visit distribution even among moves of equal value, and the policy is
  // trained on those visits, so a slight preference feeds itself until one
  // of several equally good moves holds all the prior. T > 1 pushes back at
  // the root: once a move holds most of the prior it is searched somewhat
  // less than the prior says, the others somewhat more. 1 = off. Only the
  // root is touched; noise, selection and backup are unchanged.
  float root_policy_temperature = 1.0f;

  // Enables ISMCTS root-sampling. When non-null, each sampled world clones
  // root and calls tracker->randomize_unseen(world_state, rng) before any
  // inner sim descends from that world template.
  // When null, search runs on root directly (fully-public games like
  // TicTacToe / Quoridor / Azul, where there are no viz=0 slots to fill).
  //
  // NOTE: caller-supplied root tracker is `const` for sim cloning, but
  // search_root needs to call `prepare_for_root` on it once (which mutates
  // the cached pi posterior) when belief net is installed. The
  // implementation const_casts internally for that single call;
  // randomization remains read-only via clone(). See net_mcts.cpp.
  const IBeliefTracker* root_belief_tracker = nullptr;

  // Belief network plumbing (Coup belief net plan). When BOTH non-null,
  // `search_root` calls `root_belief_tracker->prepare_for_root(root,
  // root.current_player(), belief_extractor, belief_evaluator)` once per
  // decision, before any simulation. The tracker caches the resulting
  // pi posterior; subsequent clones into sim_trackers inherit the
  // cached pi and use it inside `randomize_unseen`. Sampling shape is
  // per-game (Coup: multiset categorical over the alive-count branch;
  // LiarsDice: categorical over enumerated Σ=K outcomes). When either
  // is null, the tracker falls back to its default uniform /
  // multiset-derived sampling (default `prepare_for_root` is a no-op).
  const IBeliefFeatureExtractor* belief_extractor = nullptr;
  const IBeliefEvaluator* belief_evaluator = nullptr;

  // Sim-only events extractor — returns just the events vector, skipping
  // the wholesale `viz::serialize_public_snapshot` walk that the ply
  // path's full PublicEventExtractor performs. The sim doesn't need the
  // public_snapshot half (sim_state is itself a GT-equivalent advanced
  // by do_action_fast; node-player masking is done via make_masked_state
  // directly off sim_state.viz). Skipping the snapshot pays back ~50-80%
  // of per-step extractor cost on hidden-info games.
  //
  // When non-null AND root_belief_tracker is non-null, sim descent feeds
  // the cloned sim_tracker via observe_public_event after each
  // do_action_fast — keeping the sim-local tracker in sync with descent
  // so deep-node encoder reads see the up-to-date public-derived state.
  // When null, the sim_tracker stays frozen at the root-cloned state for
  // the duration of the sim. Fully-public games leave this null (they do
  // not register a tracker either).
  // Perspective passed to the extractor is the root acting player — by
  // contract (`test_tracker_perspective_invariance`) tracker content is
  // perspective-agnostic, so any perspective produces the same events.
  using EventsOnlyExtractorFn = std::function<std::vector<PublicEvent>(
      const IGameState& state_before,
      ActionId action,
      const IGameState& state_after,
      int perspective_player)>;
  EventsOnlyExtractorFn events_only_extractor;

  // Sim-step callback (debug/test only; production paths leave null).
  // Invoked once per descent step inside a simulation, AFTER do_action_fast
  // and AFTER the sim_tracker has been updated by observe_public_event
  // (when applicable). Used by `test_sim_tracker_descent_maintained` to
  // observe sim-local tracker state without exposing the sim's stack
  // frame. Production: nullptr → zero overhead.
  using OnSimStepFn = std::function<void(
      int sim_index,
      int step_index,
      const IGameState& sim_state_after,
      const IBeliefTracker* sim_tracker)>;
  OnSimStepFn on_sim_step;

  // Descent-edge callback (debug/test only; production paths leave null).
  // Invoked once per descent step, after the child node is resolved, with
  // the DAG indices of the step (`edge_index` is the position within the
  // parent's edge list) and the UCT2 parent count that selection at the
  // child will use. test_uct2_arrival_visits recounts that quantity from
  // the recorded paths.
  using OnDescentEdgeFn = std::function<void(
      int sim_index,
      int step_index,
      int parent_node,
      int edge_index,
      int child_node,
      int uct2_parent_visits)>;
  OnDescentEdgeFn on_descent_edge;

  bool tail_solve_enabled = false;
  TailSolveConfig tail_solve_config{};
  const ITailSolver* tail_solver = nullptr;

  // Analysis-only: ensure every root legal edge gets at least one visit
  // before PUCT takes over. With this off, low-prior edges can end the
  // search at visit_count == 0, which makes their action_values (q=0)
  // collapse to a 50% win-rate readout — fine for argmax decisions but
  // poison for drop-score analysis. The web AI path leaves this off; the
  // analysis-pipeline path turns it on so action_values is dense over
  // the full legal set.
  bool cover_root_edges = false;

  // See OpponentSelection comment above. Default kPuct.
  OpponentSelection opponent_selection = OpponentSelection::kPuct;
  // KL-regularization temperature (> 0) and visit shrinkage (>= 0) for kMmd.
  float opponent_mmd_tau = 0.20f;
  float opponent_mmd_shrink = 4.0f;

  // Top-k action selection: after MCTS, only the k actions with the most
  // visits participate in the temperature-weighted sample. 0 = no limit
  // (all actions). 1 = argmax. Default 0 — matches Python
  // mcts_profile._BASE_DICT["top_k"]; per-game/per-profile configs
  // (web.json::web_expert etc.) override via the binding layer.
  int top_k = 0;

  // When true, validate_action is called at every descent step to verify
  // DAG node edges are legal in the current sampled world. Catches
  // hash/schema bugs but costs a full legal_actions() per step.
  // Default false (performance mode). Enable via CLI --safe-mode.
  bool safe_mode = false;

  // Leaf batching: descend up to this many sims (virtual loss steering later
  // descents away from in-flight paths), then evaluate all their leaves with
  // one evaluate_batch call before backing them up. 1 = one leaf at a time,
  // bit-identical to the unbatched search. Larger values trade a little
  // search sharpness for far fewer evaluator round-trips — the dominant
  // cost when a shared BatchedPolicyValueEvaluator serves many threads.
  // kGumbel: a batch is also flushed at the end of every Sequential Halving
  // phase (before the surviving set halves), so the eliminations always see
  // fully backed-up Q values; within a phase leaf_batch_size trades batch
  // throughput against search sharpness as it does for PUCT.
  // kRollout: the most positions one evaluate_batch call carries (rollouts
  // advance in lockstep, so a wave holds up to this many rollouts).
  int leaf_batch_size = 1;

  // Unified opaque search algorithm specification (see search_algorithm.h).
  // Default algorithm = "puct". Algorithm-specific parameters live in
  // search_spec.params / search_spec.params_json and are parsed by the
  // registered ISearchAlgorithm itself.
  SearchAlgorithmSpec search_spec{};
};

struct NetMctsStats {
  int simulations_done = 0;
  std::int64_t expanded_nodes = 0;
  double nodes_per_sec = 0.0;
  double best_action_value = 0.0;
  std::vector<double> root_values{};
  std::vector<std::vector<double>> root_edge_values{};
  std::vector<ActionId> root_actions{};
  std::vector<int> root_action_visits{};
  // The network's prior over root_actions exactly as the evaluator returned
  // it (normalised; before root_policy_temperature and root noise). Empty
  // when the tail solver decided the move. Selfplay compares it with the
  // visit distribution for the search-diversity read-out.
  std::vector<float> root_priors{};
  // Per-root-action Completed-Q values in [-1, 1] from the acting root player's
  // perspective, aligned 1-to-1 with `root_actions`: visited edges carry their
  // backed-up MCTS action value Q(s, a), while unvisited edges carry the
  // pessimistic FPU baseline clip(V_root - r_fpu * sqrt(sum_{visited} P), -1, 1).
  std::vector<float> root_completed_q{};
  bool tail_solve_attempted = false;
  bool tail_solve_completed = false;
  bool tail_solved = false;
  TailSolveOutcome tail_solve_outcome = TailSolveOutcome::kUnknown;
  float tail_solve_value = 0.0f;
  double tail_solve_elapsed_ms = 0.0;
  // DAG-specific stats: number of times a descend hit an existing hash→node
  // and reused it instead of creating. Useful for observing how much DAG
  // sharing saves relative to the total descent steps.
  std::int64_t dag_reuse_hits = 0;
  // Number of sims that ran to max_depth without finding a terminal or
  // unexpanded leaf — the descent looped through expanded nodes only.
  // Treated as a zero-value leaf (draw equivalent) so the sim still backs
  // up. Non-zero values usually indicate policy-collapse / mutual-block
  // deadlock (e.g. Coup steal-block stalemate); see KNOWN_ISSUES.
  std::int64_t depth_out_hits = 0;
  // Maximum descent depth reached across all sims this search. Used by
  // world_cap regression tests: K determinizations × M sims-per-world
  // means each world's later sims dive deeper than the first because the
  // tree under a fixed world has accumulated visits — so a higher
  // max_depth at fixed total simulations is evidence the K×M reuse is
  // working.
  int max_depth_reached = 0;
  // kGumbel / kRollout: the action the search decided on (-1 when the caller
  // picks from root_action_visits: kPuct, forced moves, tail-solved roots).
  ActionId selected_action = -1;
  // kGumbel / kRollout: the improved root policy over root_actions (sums to
  // 1); the selfplay training target. Empty otherwise.
  std::vector<float> root_policy_target{};
  // Network evaluations the search requested (leaves for the tree searches,
  // rollout positions for kRollout). Root expansion included.
  std::int64_t network_evaluations = 0;
  // Best child node immediately under root's winning edge when expanded.
  // Allows multi-stage turns (e.g. Carcassonne tile + meeple) to share a
  // single unified search budget without splitting into two trees.
  int best_child_to_play = -1;
  ActionId best_child_action = -1;
  int best_child_visits = 0;
  std::vector<ActionId> best_child_actions{};
  std::vector<int> best_child_action_visits{};
};

ActionId select_action_from_visits(
    const std::vector<ActionId>& actions,
    const std::vector<int>& visits,
    double temperature,
    std::uint64_t rng_seed,
    int top_k,
    ActionId fallback_action);

// The move to play after search_root: the search's own choice when it made
// one (stats.selected_action), otherwise select_action_from_visits.
ActionId choose_root_action(
    const NetMctsStats& stats,
    double temperature,
    std::uint64_t rng_seed,
    int top_k,
    ActionId fallback_action);

// Populate `stats->root_completed_q` from `root_actions`, `root_action_visits`,
// `root_edge_values`, and `root_priors` for `root_player`. Unvisited root edges
// use `fpu_reduction` when positive, otherwise a conservative default (0.20f)
// so MctsPVHeuristic teachers without explicit fpu_reduction never assign 0.0
// to unvisited blunder moves in disadvantageous states.
void populate_root_completed_q(
    NetMctsStats* stats,
    int root_player,
    std::optional<float> fpu_reduction = std::nullopt,
    std::optional<float> root_raw_value = std::nullopt);

// Mctx's Sequential Halving schedule: entry i is the visit count the root
// action chosen by simulation i must already have. Public for tests.
std::vector<int> gumbel_considered_visit_sequence(int num_considered,
                                                  int num_simulations);

class IPolicyValueEvaluator {
 public:
  virtual ~IPolicyValueEvaluator() = default;
  // Mask-then-evaluate. Caller (NetMcts descent, externally-driven
  // pipelines) materializes a perspective-masked state once via
  // make_masked_state and hands it to both the hash and the evaluator —
  // single walker pass per descent step (golden standard §2.5).
  //
  // `tracker` carries public-derived statistics the encoder may consume
  // alongside the masked state (ALGORITHM_OVERVIEW §6 input surface).
  // Pass null when the game has no tracker, or when the caller is on a
  // path that doesn't track belief (e.g. analysis tooling that drives
  // the evaluator directly off a state). The evaluator forwards the
  // pointer to its underlying encoder unchanged.
  virtual bool evaluate(
      const IGameState& masked_state,
      int perspective_player,
      const IBeliefTracker* tracker,
      const std::vector<ActionId>& legal_actions,
      std::vector<float>* priors,
      std::vector<float>* values) const = 0;

  // Bypass-encoder evaluation. The caller hand-builds the feature vector
  // (matching the encoder's layout) and the legal_mask (sized to
  // action_space), then runs the network directly. Used by
  // SplitPolicyValueEvaluator (arena latest-vs-opponent split) to forward
  // a single feature vector to two underlying ONNX networks without
  // re-encoding from state.
  //
  // num_players is needed to rotate value output back to absolute seat
  // ordering (see OnnxPolicyValueEvaluator::evaluate). Default impl
  // throws — only ONNX-backed evaluators currently support this path.
  // Whether `evaluate_with_features()` is supported without throwing.
  // Callers (e.g. policy_sampling selfplay) use this to encode once and reuse
  // the feature vector for both inference and sample storage.
  virtual bool supports_evaluate_with_features() const { return false; }

  virtual bool evaluate_with_features(
      const std::vector<float>& features,
      int num_players,
      int perspective_player,
      const std::vector<ActionId>& legal_actions,
      const std::vector<float>& legal_mask,
      std::vector<float>* priors,
      std::vector<float>* values) const {
    (void)features; (void)num_players; (void)perspective_player;
    (void)legal_actions; (void)legal_mask; (void)priors; (void)values;
    throw std::runtime_error(
        "IPolicyValueEvaluator::evaluate_with_features: not implemented "
        "by this evaluator");
  }

  // One leaf of an evaluate_batch call. Pointers are borrowed for the
  // duration of the call; outputs are written in place.
  struct BatchItem {
    const IGameState* masked_state = nullptr;
    int perspective_player = 0;
    const IBeliefTracker* tracker = nullptr;
    const std::vector<ActionId>* legal_actions = nullptr;
    std::vector<float>* priors = nullptr;
    std::vector<float>* values = nullptr;
  };

  // Evaluate several leaves at once. Default: sequential evaluate().
  // Queue-backed evaluators override this to submit every item before
  // waiting, so one caller round-trip covers the whole group.
  virtual void evaluate_batch(const std::vector<BatchItem>& items) const {
    for (const auto& it : items) {
      if (!evaluate(*it.masked_state, it.perspective_player, it.tracker,
                    *it.legal_actions, it.priors, it.values)) {
        throw std::runtime_error(
            "IPolicyValueEvaluator::evaluate_batch: evaluate() failed");
      }
    }
  }

  // Optional non-blocking batch handle for CPU-GPU double-buffered pipelining.
  // Evaluators that support async execution override `start_evaluate_batch` to
  // encode and enqueue `items` without blocking; `wait()` blocks until results
  // are written into the borrowed `priors`/`values` pointers. Default returns
  // nullptr (caller falls back to synchronous `evaluate_batch`).
  struct AsyncBatchToken {
    virtual ~AsyncBatchToken() = default;
    virtual void wait() = 0;
  };
  virtual std::unique_ptr<AsyncBatchToken> start_evaluate_batch(
      std::vector<BatchItem> items) const {
    (void)items;
    return nullptr;
  }
};

class NetMcts {
 public:
  explicit NetMcts(NetMctsConfig cfg = {});

  ActionId search_root(
      const IGameState& root,
      const IGameRules& rules,
      const IStateValueModel& value_model,
      const IPolicyValueEvaluator& evaluator,
      NetMctsStats* stats = nullptr,
      std::uint64_t seed = 0) const;

 private:
  NetMctsConfig cfg_{};
};

}  // namespace board_ai::search
