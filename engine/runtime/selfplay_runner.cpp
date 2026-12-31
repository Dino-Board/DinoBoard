#include "selfplay_runner.h"

#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../core/masked_state.h"
#include "../core/rng_salt.h"
#include "../core/snapshot_io.h"
#include "heuristic_runner.h"

namespace board_ai::runtime {

namespace {

void validate_exploration_config(const SelfplayConfig& config) {
  auto positive = [](double v) { return std::isfinite(v) && v > 0.0; };
  if (!positive(config.root_policy_temperature_initial) ||
      !positive(config.root_policy_temperature_final)) {
    throw std::invalid_argument(
        "selfplay: root_policy_temperature must be a finite value > 0, got initial=" +
        std::to_string(config.root_policy_temperature_initial) + ", final=" +
        std::to_string(config.root_policy_temperature_final));
  }
  if (!(std::isfinite(config.root_policy_temperature_halflife_plies) &&
        config.root_policy_temperature_halflife_plies >= 0.0)) {
    throw std::invalid_argument(
        "selfplay: root_policy_temperature halflife_plies must be a finite value >= 0, got " +
        std::to_string(config.root_policy_temperature_halflife_plies));
  }
  if (config.root_policy_temperature_initial != config.root_policy_temperature_final &&
      config.root_policy_temperature_halflife_plies <= 0.0) {
    throw std::invalid_argument(
        "selfplay: root_policy_temperature halflife_plies must be > 0 when initial != final");
  }
  if (config.temperature_schedule.enabled &&
      !(std::isfinite(config.temperature_schedule.halflife_plies) &&
        config.temperature_schedule.halflife_plies >= 0.0)) {
    throw std::invalid_argument(
        "selfplay: temperature_schedule halflife_plies must be a finite value >= 0, got " +
        std::to_string(config.temperature_schedule.halflife_plies));
  }
  if (!(std::isfinite(config.dirichlet_total_alpha) && config.dirichlet_total_alpha >= 0.0)) {
    throw std::invalid_argument(
        "selfplay: dirichlet_total_alpha must be a finite value >= 0, got " +
        std::to_string(config.dirichlet_total_alpha));
  }
  if (config.dirichlet_total_alpha > 0.0 && config.dirichlet_alpha > 0.0) {
    throw std::invalid_argument(
        "selfplay: dirichlet_alpha and dirichlet_total_alpha are two ways to size "
        "the same root noise; set only one of them");
  }
  if (config.dirichlet_shaped && config.dirichlet_total_alpha <= 0.0) {
    throw std::invalid_argument(
        "selfplay: dirichlet_shaped requires dirichlet_total_alpha > 0");
  }
  const OpeningExploration& oe = config.opening_exploration;
  if (!(std::isfinite(oe.episode_ratio) && oe.episode_ratio >= 0.0 && oe.episode_ratio <= 1.0)) {
    throw std::invalid_argument(
        "selfplay: opening_exploration.episode_ratio must be in [0, 1], got " +
        std::to_string(oe.episode_ratio));
  }
  if (oe.episode_ratio > 0.0) {
    if (!(oe.min_plies >= 1 && oe.max_plies >= oe.min_plies)) {
      throw std::invalid_argument(
          "selfplay: opening_exploration needs 1 <= min_plies <= max_plies, got " +
          std::to_string(oe.min_plies) + ", " + std::to_string(oe.max_plies));
    }
    if (!positive(oe.temperature)) {
      throw std::invalid_argument(
          "selfplay: opening_exploration.temperature must be a finite value > 0, got " +
          std::to_string(oe.temperature));
    }
    if (!(std::isfinite(oe.uniform_mix) && oe.uniform_mix >= 0.0 && oe.uniform_mix <= 1.0)) {
      throw std::invalid_argument(
          "selfplay: opening_exploration.uniform_mix must be in [0, 1], got " +
          std::to_string(oe.uniform_mix));
    }
  }
  const MidgameStart& ms = config.midgame_start;
  if (!(std::isfinite(ms.episode_ratio) && ms.episode_ratio >= 0.0 && ms.episode_ratio <= 1.0)) {
    throw std::invalid_argument(
        "selfplay: midgame_start.episode_ratio must be in [0, 1], got " +
        std::to_string(ms.episode_ratio));
  }
  if (oe.episode_ratio + ms.episode_ratio > 1.0 + 1e-12) {
    throw std::invalid_argument(
        "selfplay: opening_exploration.episode_ratio + midgame_start.episode_ratio "
        "must be <= 1.0, got " + std::to_string(oe.episode_ratio + ms.episode_ratio));
  }
  if (ms.episode_ratio > 0.0) {
    if (!(ms.min_plies >= 1 && ms.max_plies >= ms.min_plies)) {
      throw std::invalid_argument(
          "selfplay: midgame_start needs 1 <= min_plies <= max_plies, got " +
          std::to_string(ms.min_plies) + ", " + std::to_string(ms.max_plies));
    }
    if (!positive(ms.temperature)) {
      throw std::invalid_argument(
          "selfplay: midgame_start.temperature must be a finite value > 0, got " +
          std::to_string(ms.temperature));
    }
    const bool fork_off = (ms.fork_min_choices == 0 && ms.fork_max_choices == 0);
    const bool fork_on = (ms.fork_min_choices >= 1 && ms.fork_max_choices >= ms.fork_min_choices);
    if (!fork_off && !fork_on) {
      throw std::invalid_argument(
          "selfplay: midgame_start fork_min_choices / fork_max_choices must both be 0 "
          "or satisfy 1 <= fork_min_choices <= fork_max_choices, got " +
          std::to_string(ms.fork_min_choices) + ", " + std::to_string(ms.fork_max_choices));
    }
  }
}

// Index drawn from (1 - uniform_mix) * P^(1/temperature) / Z + uniform_mix / n,
// P being the evaluator's prior over the legal actions.
std::size_t sample_opening_action(const std::vector<float>& priors,
                                  const OpeningExploration& oe,
                                  std::uint64_t seed) {
  const std::size_t n = priors.size();
  double max_p = 0.0;
  for (const float p : priors) {
    if (!std::isfinite(p) || p < 0.0f) {
      throw std::runtime_error(
          "selfplay opening exploration: evaluator returned a non-finite or negative prior");
    }
    max_p = std::max(max_p, static_cast<double>(p));
  }
  if (max_p <= 0.0) {
    throw std::runtime_error(
        "selfplay opening exploration: evaluator returned zero prior mass over legal actions");
  }
  const double inv_t = 1.0 / oe.temperature;
  std::vector<double> weights(n, 0.0);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double rel = static_cast<double>(priors[i]) / max_p;
    weights[i] = rel > 0.0 ? std::pow(rel, inv_t) : 0.0;
    sum += weights[i];
  }
  const double uniform = oe.uniform_mix / static_cast<double>(n);
  for (double& w : weights) w = (1.0 - oe.uniform_mix) * w / sum + uniform;

  std::mt19937_64 rng(seed);
  const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
  double cumulative = 0.0;
  std::size_t last_possible = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (weights[i] <= 0.0) continue;
    cumulative += weights[i];
    last_possible = i;
    if (r < cumulative) return i;
  }
  return last_possible;  // r landed in the rounding gap just below 1
}

// KataGo tournament fork move: draw k = uniform{fork_min_choices..fork_max_choices}
// (clamped to [1, n - 1] so a >=2-move root always has genuine probability of
// skipping the habitual top-1 move) distinct legal indices uniformly without
// replacement, and pick the candidate with the highest raw policy prior (ties
// broken uniformly at random via the random draw order).
std::size_t sample_midgame_fork_action(const std::vector<float>& priors,
                                       int fork_min_choices,
                                       int fork_max_choices,
                                       std::uint64_t seed) {
  const std::size_t n = priors.size();
  if (n <= 1) return 0;
  double max_p = 0.0;
  for (const float p : priors) {
    if (!std::isfinite(p) || p < 0.0f) {
      throw std::runtime_error(
          "selfplay midgame start: evaluator returned a non-finite or negative prior");
    }
    max_p = std::max(max_p, static_cast<double>(p));
  }
  if (max_p <= 0.0) {
    throw std::runtime_error(
        "selfplay midgame start: evaluator returned zero prior mass over legal actions");
  }
  std::mt19937_64 rng(seed);
  const int k_draw = std::uniform_int_distribution<int>(
      fork_min_choices, fork_max_choices)(rng);
  const std::size_t k_eff = std::max<std::size_t>(
      1, std::min<std::size_t>(static_cast<std::size_t>(k_draw), n - 1));

  std::vector<std::size_t> indices(n);
  std::iota(indices.begin(), indices.end(), 0);
  std::size_t best_idx = 0;
  float best_prior = -1.0f;
  for (std::size_t j = 0; j < k_eff; ++j) {
    const std::size_t pick = std::uniform_int_distribution<std::size_t>(j, n - 1)(rng);
    std::swap(indices[j], indices[pick]);
    const std::size_t cand = indices[j];
    if (priors[cand] > best_prior) {
      best_prior = priors[cand];
      best_idx = cand;
    }
  }
  return best_idx;
}

// SelfplaySample search-diversity read-out from the root's raw prior and
// visit counts (same order, >= 2 actions).
void fill_policy_stats(const std::vector<float>& priors,
                       const std::vector<int>& visits,
                       SelfplaySample* sample) {
  double total = 0.0;
  for (const int v : visits) total += static_cast<double>(std::max(0, v));
  if (total <= 0.0) return;
  double prior_entropy = 0.0;
  double visit_entropy = 0.0;
  double kl = 0.0;
  double top1 = 0.0;
  for (std::size_t i = 0; i < priors.size(); ++i) {
    const double p = static_cast<double>(priors[i]);
    if (p > 0.0) prior_entropy -= p * std::log(p);
    top1 = std::max(top1, p);
    const double pi = static_cast<double>(std::max(0, visits[i])) / total;
    if (pi > 0.0) {
      visit_entropy -= pi * std::log(pi);
      kl += pi * std::log(pi / std::max(p, 1e-9));
    }
  }
  sample->has_policy_stats = true;
  sample->prior_entropy = static_cast<float>(prior_entropy);
  sample->prior_top1 = static_cast<float>(top1);
  sample->visit_entropy = static_cast<float>(visit_entropy);
  sample->policy_kl = static_cast<float>(std::max(0.0, kl));
}

}  // namespace

SelfplayEpisodeResult run_selfplay_episode(
    IGameState& initial_state,
    const IGameRules& rules,
    const IStateValueModel& value_model,
    PolicyEvaluatorFactory evaluator_for_player,
    const SelfplayConfig& config,
    std::uint64_t episode_seed,
    std::vector<IBeliefTracker*> per_perspective_trackers,
    std::vector<IGameState*> per_seat_states,
    PublicStateApplier public_state_applier,
    const IFeatureEncoder* encoder,
    const search::ITailSolver* tail_solver,
    GameAdjudicator adjudicator,
    AuxiliaryScorer auxiliary_scorer,
    const IHeuristic* heuristic,
    TrainingActionFilter training_action_filter,
    TailSolveTrigger tail_solve_trigger,
    EpisodeStatsExtractor episode_stats_extractor,
    int trace_perspective,
    IBeliefTracker* trace_belief_tracker,
    PublicEventExtractor public_event_extractor,
    EventsOnlyExtractor events_only_extractor,
    const IBeliefFeatureExtractor* belief_extractor,
    std::vector<const IBeliefEvaluator*> per_seat_belief_evaluators,
    const IBeliefLabelExtractor* belief_label_extractor) {
  SelfplayEpisodeResult result{};
  if (belief_label_extractor) {
    result.belief_label_class_count =
        belief_label_extractor->label_class_count();
  }

  if (config.tail_solve_enabled && (!tail_solver || !tail_solve_trigger)) {
    throw std::invalid_argument(
        "run_selfplay_episode: tail_solve_enabled=true requires both a "
        "registered ITailSolver and a TailSolveTrigger; one or both are missing.");
  }

  // events_only_extractor non-null requires public_event_extractor non-null:
  // the sim-tracker descent (events_only) is meaningful only if the seat
  // advance path (public_event) is also wired. The other direction is
  // permitted (Azul registers public_event_extractor + public_state_applier
  // directly, no tracker, no events_only).
  if (events_only_extractor && !public_event_extractor) {
    throw std::invalid_argument(
        "run_selfplay_episode: events_only_extractor is registered but "
        "public_event_extractor is null. The hidden-info advance path "
        "needs both; this combination is a binding bug.");
  }

  // Tracing works on any game with a public_event_extractor. Tracker
  // is optional: for games without one (Azul: fully-public counts +
  // snapshot, no tracker registered) the trace still records actions /
  // events / public_snapshot for round-trip / replay tests, only
  // belief_snapshot_after is left empty. Tracker bootstrap and
  // observe_public_event below are guarded individually.
  const bool tracing =
      trace_perspective >= 0 && public_event_extractor;
  if (tracing) {
    result.trace_enabled = true;
    result.trace_perspective = trace_perspective;
  }

  std::unique_ptr<FilteredRulesWrapper> filtered_rules_ptr;
  if (training_action_filter) {
    filtered_rules_ptr = std::make_unique<FilteredRulesWrapper>(rules, training_action_filter);
  }

  auto state = initial_state.clone_state();
  // Snapshot of initial truth for episode_stats_extractor. Some stats
  // (e.g. coup's "did first player actually have Duke when they Tax'd")
  // need to inspect ground-truth hidden fields at game start, which
  // `state` no longer holds after the play loop advances it. Cloning is
  // cheap (one IGameState alloc per episode) compared to the play loop.
  auto initial_truth = initial_state.clone_state();
  int ply = 0;

  // Per-seat session state is mandatory: MCTS / encoder / heuristic /
  // legal-action queries on the AI path read from that seat's session
  // state, never from truth. The session state is advanced via the
  // public-event protocol every ply (mirrors py_engine::advance_ai_view_).
  const int num_players = state->num_players();
  if (static_cast<int>(per_seat_states.size()) != num_players) {
    throw std::runtime_error(
        "run_selfplay_episode: per_seat_states size != num_players");
  }
  for (int p = 0; p < num_players; ++p) {
    if (per_seat_states[p] == nullptr) {
      throw std::runtime_error(
          "run_selfplay_episode: per_seat_states[p] must not be null");
    }
  }
  auto ai_view_for = [&](int seat) -> IGameState& {
    return *per_seat_states[seat];
  };

  // Init each seat's tracker once at episode start. Every public event is
  // fed to every tracker in the main loop below; each tracker's belief
  // accumulates monotonically until game over.
  const bool use_per_perspective = !per_perspective_trackers.empty();
  if (use_per_perspective) {
    const int num_players = state->num_players();
    if (static_cast<int>(per_perspective_trackers.size()) != num_players) {
      throw std::runtime_error(
          "run_selfplay_episode: per_perspective_trackers size != num_players");
    }
    for (int p = 0; p < num_players; ++p) {
      if (per_perspective_trackers[p]) {
        // selfplay path: per-seat session state was reset_with_seed at
        // game start, identical to truth. payload is empty — the
        // tracker's init only seeds its own public memory by reading
        // public slots from state. The session API path constructs a
        // non-empty payload via pack_init_payload to bootstrap
        // perspective-private slots when the session was seeded
        // independently of GT.
        IGameState& seat = *per_seat_states[p];
        per_perspective_trackers[p]->init(seat, p, AnyMap{});
      }
    }
  }

  // No episode-start freshen of per-seat states. Decision-side reads
  // (encoder via masked-state placeholder, hash via kHiddenHashSentinel,
  // MCTS sims via sim_tracker->randomize_unseen at sim entry) are
  // perspective-aware by construction; truth values that linger in
  // per_seat_states' viz=0 slots are structurally unreachable. A future
  // direct-field read of opp-private would be a bug to catch in tests,
  // not silently paper over with a session-side resample.

  // Tracing uses its own separate tracker instance so trace output stays
  // reproducible across refactors of MCTS tracker routing. Initial
  // observation is the snapshot-path's opening twin:
  //   { "public_snapshot": <walker viz::serialize_public_snapshot(state, perspective)>,
  //     "tracker_init":    <tracker.pack_init_payload(state, p)> }
  // Wire shape mirrors per-ply public_snapshot: the public part is
  // produced by exactly the same walker, and `tracker_init` plays the
  // role per-ply `events` plays for `tracker.observe_public_event`.
  if (tracing) {
    AnyMap pub;
    viz::serialize_public_snapshot(
        *state, state->schema_ref(), trace_perspective, pub);
    AnyMap tracker_init_payload;
    if (trace_belief_tracker) {
      tracker_init_payload = trace_belief_tracker->pack_init_payload(
          *state, trace_perspective);
      // Trace's own tracker bootstrap: per_seat_states[trace_perspective]
      // already mirrors truth, so the payload is redundant on selfplay's
      // own state — but feeding the same payload here guarantees the
      // trace tracker's init is exercised on the same path API uses.
      trace_belief_tracker->init(
          *per_seat_states[trace_perspective], trace_perspective,
          tracker_init_payload);
      result.initial_belief_snapshot = trace_belief_tracker->serialize();
    }
    result.initial_observation["public_snapshot"] = std::any(std::move(pub));
    result.initial_observation["tracker_init"] =
        std::any(std::move(tracker_init_payload));
  }

  std::mt19937_64 heuristic_rng(
      board_ai::rng::derive_subseed(episode_seed, "selfplay.heuristic_pick"));
  std::uniform_real_distribution<double> heuristic_dist(0.0, 1.0);
  int heuristic_moves = 0;

  const bool playout_cap = config.fast_simulations > 0;
  if (playout_cap) {
    if (config.fast_simulations >= config.simulations) {
      throw std::invalid_argument(
          "selfplay: fast_simulations (" + std::to_string(config.fast_simulations) +
          ") must be < simulations (" + std::to_string(config.simulations) + ")");
    }
    if (!(config.full_search_prob > 0.0 && config.full_search_prob < 1.0)) {
      throw std::invalid_argument(
          "selfplay: full_search_prob must be in (0, 1) when fast_simulations > 0, got " +
          std::to_string(config.full_search_prob));
    }
  }
  std::mt19937_64 playout_cap_rng(
      board_ai::rng::derive_subseed(episode_seed, "selfplay.playout_cap"));

  if (!config.policy_sampling) {
    const auto& algo = search::get_search_algorithm(config.search_spec.algorithm);
    if (!algo.supports_selfplay()) {
      throw std::invalid_argument(
          "selfplay: algorithm='" + config.search_spec.algorithm +
          "' is a test-time-only search and does not support selfplay");
    }
  }
  if (config.policy_sampling) {
    if (playout_cap || config.tail_solve_enabled) {
      throw std::invalid_argument(
          "selfplay: policy_sampling does not search, so playout cap "
          "(fast_simulations) and the tail solver must be off");
    }
    if (!(std::isfinite(config.policy_sampling_temperature) &&
          config.policy_sampling_temperature > 0.0)) {
      throw std::invalid_argument(
          "selfplay: policy_sampling_temperature must be a finite value > 0");
    }
  }

  // Exploration knobs (all off by default). `opening_plies` is the length of
  // this episode's opening-exploration prefix, 0 for a normal episode.
  validate_exploration_config(config);
  const OpeningExploration& opening = config.opening_exploration;
  const MidgameStart& midgame = config.midgame_start;
  int opening_plies = 0;
  int midgame_plies = 0;
  if (opening.episode_ratio > 0.0 || midgame.episode_ratio > 0.0) {
    std::mt19937_64 start_rng(board_ai::rng::derive_subseed(
        episode_seed, "selfplay.opening_exploration"));
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(start_rng);
    if (u < opening.episode_ratio) {
      opening_plies = std::uniform_int_distribution<int>(
          opening.min_plies, opening.max_plies)(start_rng);
    } else if (u < opening.episode_ratio + midgame.episode_ratio) {
      std::mt19937_64 mid_rng(board_ai::rng::derive_subseed(
          episode_seed, "selfplay.midgame_start"));
      midgame_plies = std::uniform_int_distribution<int>(
          midgame.min_plies, midgame.max_plies)(mid_rng);
    }
  }
  auto root_policy_temperature_at = [&](int ply_index) -> float {
    const double hl = config.root_policy_temperature_halflife_plies;
    const double t1 = config.root_policy_temperature_final;
    const double t0 = config.root_policy_temperature_initial;
    if (!(hl > 0.0) || t0 == t1) return static_cast<float>(t1);
    const double clipped_ply = static_cast<double>(std::max(0, ply_index));
    return static_cast<float>(t1 + (t0 - t1) * std::pow(0.5, clipped_ply / hl));
  };
  auto tracker_for = [&](int seat) -> IBeliefTracker* {
    return (use_per_perspective && seat >= 0 &&
            seat < static_cast<int>(per_perspective_trackers.size()))
        ? per_perspective_trackers[seat]
        : nullptr;
  };

  // GT step rng for do_action_fast on truth state. Seeded directly from
  // episode_seed (no subseed derivation) so that any other GT runner —
  // notably the API session's `step_rng_` in py_engine.cpp — receiving
  // the same episode seed advances truth through identical draws. The
  // round-trip test `test_public_snapshot_round_trip` depends on this
  // equivalence (it replays selfplay's trace via GameSession.apply_action
  // and asserts public state matches the trace's snapshot).
  std::mt19937_64 step_rng(episode_seed);

  // Per-seat session-state advance (inlined inside `commit_action` below so
  // each seat's `public_event_extractor` runs only once per ply):
  //   - hidden-info game (public_event_extractor registered): public_snapshot
  //     overwrites the seat's public fields. Per DEC-003, viz=0 hidden slots
  //     are NOT freshened; MCTS samples worlds on a cloned sim_tracker.
  //   - fully-public game (no extractor): each seat replays do_action_fast
  //     deterministically.

  // Belief-net training-sample emit (Plan §2.2). Active when both the
  // feature extractor (AI side) and label extractor (GT side) are
  // present. Independent of belief_evaluator: emit can run with no
  // installed belief.onnx (early training).
  const bool emit_belief_samples =
      belief_extractor != nullptr && belief_label_extractor != nullptr;
  auto emit_belief_for_ply = [&]() {
    if (!emit_belief_samples) return;
    for (int observer = 0; observer < num_players; ++observer) {
      IBeliefTracker* obs_tracker =
          (use_per_perspective &&
           observer < static_cast<int>(per_perspective_trackers.size()))
              ? per_perspective_trackers[observer]
              : nullptr;
      BeliefSample bs{};
      bs.ply = ply;
      bs.observer = observer;
      // Feature side: per-seat session + that seat's tracker. No truth.
      if (!belief_extractor->extract_from_state(
              *per_seat_states[observer], observer, obs_tracker,
              &bs.features)) {
        throw std::runtime_error(
            "run_selfplay_episode: belief feature extractor returned wrong size");
      }
      // Label side: read from truth.
      belief_label_extractor->extract(
          *state, observer, &bs.hand_counts, &bs.remaining, &bs.alive_per_opp);
      result.belief_samples.push_back(std::move(bs));
    }
  };

  // Play `chosen` (picked by `player`) on truth with `step_rules`, then bring
  // every observer up to date: per-seat trackers, per-seat session states,
  // the trace. Advances `ply`.
  //
  // Single-pass extraction: when `public_event_extractor` is registered, each
  // seat's PublicEventTrace (events + public_snapshot) is extracted ONCE and
  // shared across that seat's tracker, session state applier, and optional
  // trace recorder (halving extractor / snapshot-serialization CPU cost).
  auto commit_action = [&](const IGameRules& step_rules, ActionId chosen, int player) {
    const ActionId observed = rules.public_action(*state, chosen);
    const bool fast_in_process_sync =
        public_event_extractor && !tracing &&
        (!use_per_perspective || static_cast<bool>(events_only_extractor));
    const bool need_state_before =
        tracing ||
        (public_event_extractor &&
         !(fast_in_process_sync &&
           (!use_per_perspective || viz::is_no_events_extractor(events_only_extractor))));
    std::unique_ptr<IGameState> state_before;
    if (need_state_before) {
      state_before = state->clone_state();
    }
    step_rules.do_action_fast(*state, chosen, step_rng);
    const int num_trackers =
        use_per_perspective ? static_cast<int>(per_perspective_trackers.size()) : 0;

    PublicEventTrace trace_evt{};
    bool has_trace_evt = false;

    if (!public_event_extractor) {
      for (int p = 0; p < num_trackers; ++p) {
        if (!per_perspective_trackers[p]) continue;
        per_perspective_trackers[p]->observe_public_event(player, observed, {});
      }
      for (int p = 0; p < num_players; ++p) {
        IGameState& seat = *per_seat_states[p];
        const std::uint64_t view_step_seed = board_ai::rng::derive_subseed(
            episode_seed, "selfplay.view_step",
            static_cast<std::uint64_t>(ply) * 17ULL +
                static_cast<std::uint64_t>(p));
        std::mt19937_64 view_step_rng(view_step_seed);
        rules.do_action_fast(seat, chosen, view_step_rng);
      }
    } else if (fast_in_process_sync) {
      // Zero-serialization in-process seat sync: avoids per-ply AnyMap /
      // std::any / string-map snapshot round-trips while preserving exact
      // hidden-info isolation (non-receiver viz columns preserved; hidden
      // slots forced to kPlaceholder via mask_all_hidden_slots).
      const auto& schema = state->schema_ref();
      for (int p = 0; p < num_players; ++p) {
        if (p < num_trackers && per_perspective_trackers[p]) {
          if (state_before) {
            std::vector<PublicEvent> events =
                events_only_extractor(*state_before, chosen, *state, p);
            per_perspective_trackers[p]->observe_public_event(
                player, observed, events);
          } else {
            per_perspective_trackers[p]->observe_public_event(
                player, observed, {});
          }
        }
        IGameState& seat = *per_seat_states[p];
        if (public_state_applier) {
          viz::sync_seat_from_truth(seat, *state, schema, p);
        } else {
          seat.begin_step_for_session_observe();
        }
      }
    } else {
      for (int p = 0; p < num_players; ++p) {
        PublicEventTrace evt_p = public_event_extractor(*state_before, chosen, *state, p);
        if (p < num_trackers && per_perspective_trackers[p]) {
          per_perspective_trackers[p]->observe_public_event(
              player, observed, evt_p.events);
        }
        IGameState& seat = *per_seat_states[p];
        seat.begin_step_for_session_observe();
        if (public_state_applier && !evt_p.public_snapshot.empty()) {
          public_state_applier(seat, evt_p.public_snapshot, p);
        }
        if (tracing && p == trace_perspective) {
          trace_evt = std::move(evt_p);
          has_trace_evt = true;
        }
      }
    }
    if (tracing) {
      SelfplayObservationTrace t{};
      t.ply = ply;
      t.actor = player;
      t.action = observed;
      if (!has_trace_evt) {
        trace_evt = public_event_extractor(
            *state_before, chosen, *state, trace_perspective);
      }
      t.events = std::move(trace_evt.events);
      t.public_snapshot = std::move(trace_evt.public_snapshot);
      if (trace_belief_tracker) {
        trace_belief_tracker->observe_public_event(
            player, observed, t.events);
        t.belief_snapshot_after = trace_belief_tracker->serialize();
      }
      result.observation_trace.push_back(std::move(t));
    }
    ply += 1;
  };

  while (!state->is_terminal() && ply < config.max_game_plies) {
    const int player = state->current_player();

    // Belief-sample emit at the START of each ply: features describe the
    // observer's pre-action belief state, labels read truth for the same
    // moment. One sample per observer.
    emit_belief_for_ply();

    const bool use_filter = filtered_rules_ptr &&
        config.training_filter_ratio > 0.0 &&
        heuristic_dist(heuristic_rng) < config.training_filter_ratio;
    const IGameRules& effective_rules = use_filter ? *filtered_rules_ptr : rules;

    // AI-path reads come from the acting seat's session state (truth-free).
    IGameState& ai_view = ai_view_for(player);

    const auto legal = effective_rules.legal_actions(ai_view);
    if (legal.empty()) break;
    const std::vector<ActionId> full_legal_storage =
        use_filter ? rules.legal_actions(ai_view) : std::vector<ActionId>{};
    const std::vector<ActionId>& full_legal =
        use_filter ? full_legal_storage : legal;

    // Opening-exploration prefix: no search and no heuristic, the move is
    // sampled from the acting seat's raw policy (see OpeningExploration).
    // The evaluator gets what a search root would get: the seat's session
    // state masked for that seat, plus its tracker.
    if (ply < opening_plies) {
      ActionId chosen = legal[0];
      if (legal.size() > 1) {
        auto masked = make_masked_state(ai_view, ai_view.schema_ref(), player);
        std::vector<float> priors;
        std::vector<float> values;
        if (!evaluator_for_player(player).evaluate(
                *masked, player, tracker_for(player), legal, &priors, &values)) {
          throw std::runtime_error(
              "selfplay opening exploration: evaluator.evaluate() failed");
        }
        if (priors.size() != legal.size()) {
          throw std::runtime_error(
              "selfplay opening exploration: evaluator returned " +
              std::to_string(priors.size()) + " priors for " +
              std::to_string(legal.size()) + " actions");
        }
        chosen = legal[sample_opening_action(
            priors, opening,
            board_ai::rng::derive_subseed(
                episode_seed, "selfplay.opening_exploration.pick",
                static_cast<std::uint64_t>(ply)))];
      }

      SelfplaySample sample{};
      sample.ply = ply;
      sample.player = player;
      sample.action_id = chosen;
      sample.full_search = false;
      sample.opening_exploration = true;
      if (encoder && config.encode_fast_samples) {
        encoder->encode(ai_view, player, tracker_for(player), full_legal,
                        &sample.features, &sample.legal_mask);
      }
      result.samples.push_back(std::move(sample));

      commit_action(effective_rules, chosen, player);
      result.opening_exploration_plies += 1;
      continue;
    }

    // Midgame-start prefix: fast-forward along a low-temperature policy
    // trajectory, then optionally take a KataGo tournament fork move on the
    // final prefix ply (`ply == midgame_plies - 1`). Dropped from training.
    if (ply < midgame_plies) {
      ActionId chosen = legal[0];
      if (legal.size() > 1) {
        auto masked = make_masked_state(ai_view, ai_view.schema_ref(), player);
        std::vector<float> priors;
        std::vector<float> values;
        if (!evaluator_for_player(player).evaluate(
                *masked, player, tracker_for(player), legal, &priors, &values)) {
          throw std::runtime_error(
              "selfplay midgame start: evaluator.evaluate() failed");
        }
        if (priors.size() != legal.size()) {
          throw std::runtime_error(
              "selfplay midgame start: evaluator returned " +
              std::to_string(priors.size()) + " priors for " +
              std::to_string(legal.size()) + " actions");
        }
        const std::uint64_t pick_seed = board_ai::rng::derive_subseed(
            episode_seed, "selfplay.midgame_start.pick",
            static_cast<std::uint64_t>(ply));
        if (ply == midgame_plies - 1 && midgame.fork_max_choices > 0) {
          chosen = legal[sample_midgame_fork_action(
              priors, midgame.fork_min_choices, midgame.fork_max_choices, pick_seed)];
        } else {
          const OpeningExploration fast_forward{1.0, 1, 1, midgame.temperature, 0.0};
          chosen = legal[sample_opening_action(priors, fast_forward, pick_seed)];
        }
      }

      SelfplaySample sample{};
      sample.ply = ply;
      sample.player = player;
      sample.action_id = chosen;
      sample.full_search = false;
      sample.midgame_start = true;
      if (encoder && config.encode_fast_samples) {
        encoder->encode(ai_view, player, tracker_for(player), full_legal,
                        &sample.features, &sample.legal_mask);
      }
      result.samples.push_back(std::move(sample));

      commit_action(effective_rules, chosen, player);
      result.midgame_start_plies += 1;
      continue;
    }

    const bool use_heuristic = heuristic &&
        config.heuristic_guidance_ratio > 0.0 &&
        heuristic_dist(heuristic_rng) < config.heuristic_guidance_ratio;

    if (use_heuristic) {
      const std::uint64_t hr_seed = board_ai::rng::derive_subseed(
          episode_seed, "selfplay.heuristic", static_cast<std::uint64_t>(ply));
      // Mask the seat's view from its own perspective so the heuristic's
      // viz=0 reads land on placeholder, not truth. Hidden-info paths set
      // ai_view to the seat's session state (already truth-free), but the
      // session may still hold last-ply leftovers in viz=0 slots; masking
      // again before heuristic dispatch is the structural guard.
      auto masked = make_masked_state(ai_view, ai_view.schema_ref(), player);
      const IBeliefTracker* hr_tracker =
          (use_per_perspective && player >= 0 &&
           player < static_cast<int>(per_perspective_trackers.size()))
              ? per_perspective_trackers[player]
              : nullptr;
      auto hr = heuristic->pick(*masked, hr_tracker, effective_rules, hr_seed);
      if (hr.actions.empty() || hr.scores.size() != hr.actions.size()) {
        throw std::runtime_error(
            "selfplay heuristic guidance: invalid HeuristicResult at ply " +
            std::to_string(ply));
      }

      const std::uint64_t sample_seed = board_ai::rng::derive_subseed(
          hr_seed, "selfplay.heuristic_sample");
      ActionId chosen = hr.actions[0];
      std::vector<int> target_visits;

      if (!hr.action_visits.empty()) {
        if (hr.action_visits.size() != hr.actions.size()) {
          throw std::runtime_error(
              "selfplay heuristic guidance: action_visits/actions size mismatch at ply " +
              std::to_string(ply));
        }
        // PV+MCTS teacher: pick the move from root visit counts (argmax with
        // uniform tie-break at T=0, visits^(1/T) at T>0, matching training
        // MCTS) and supervise the teacher's full post-search visit distribution
        // as the policy target p.
        chosen = search::select_action_from_visits(
            hr.actions, hr.action_visits, config.heuristic_temperature,
            sample_seed, 0, hr.actions[0]);
        target_visits = std::move(hr.action_visits);
      } else {
        // Rule-based teacher: pick the move from rule scores (uniform tie-break
        // over argmax at T=0, softmax(scores/T) at T>0), then supervise a
        // strict one-hot policy target p on the chosen action.
        const double r = static_cast<double>(sample_seed & 0xFFFFFFFF) / 4294967296.0;
        const std::size_t chosen_idx =
            sample_heuristic_index(hr.scores, config.heuristic_temperature, r);
        chosen = hr.actions[chosen_idx];
        target_visits.assign(hr.actions.size(), 0);
        target_visits[chosen_idx] = 1;
      }

      SelfplaySample sample{};
      sample.ply = ply;
      sample.player = player;
      sample.action_id = chosen;
      sample.policy_action_ids = std::move(hr.actions);
      if (encoder) {
        const IBeliefTracker* enc_tracker =
            (use_per_perspective && player >= 0 &&
             player < static_cast<int>(per_perspective_trackers.size()))
                ? per_perspective_trackers[player]
                : nullptr;
        encoder->encode(ai_view, player, enc_tracker, full_legal, &sample.features, &sample.legal_mask);
      }
      sample.policy_action_visits = std::move(target_visits);
      if (hr.action_q_values.size() == sample.policy_action_ids.size()) {
        sample.policy_action_q_values = std::move(hr.action_q_values);
      }
      sample.heuristic_simulations = hr.simulations;
      sample.heuristic_guided = true;
      result.samples.push_back(std::move(sample));

      commit_action(effective_rules, chosen, player);
      heuristic_moves += 1;
      continue;
    }

    if (config.policy_sampling) {
      auto masked = make_masked_state(ai_view, ai_view.schema_ref(), player);
      const IBeliefTracker* seat_tracker = tracker_for(player);
      const search::IPolicyValueEvaluator& seat_eval = evaluator_for_player(player);
      std::vector<float> priors;
      std::vector<float> values;
      SelfplaySample sample{};
      sample.ply = ply;
      sample.player = player;
      bool encoded_sample = false;
      if (encoder && !use_filter && seat_eval.supports_evaluate_with_features()) {
        // Encode once from the already-masked state and pass features directly
        // to the evaluator — avoids a second make_masked_state + encode_features
        // pass on every on-policy ply (PPO / KLENT / CPO).
        if (!encoder->encode_with_masked(
                *masked, player, seat_tracker, full_legal,
                &sample.features, &sample.legal_mask)) {
          throw std::runtime_error("selfplay policy_sampling: encoder.encode_with_masked() failed");
        }
        encoded_sample = true;
        if (!seat_eval.evaluate_with_features(
                sample.features, num_players, player, legal, sample.legal_mask,
                &priors, &values)) {
          throw std::runtime_error("selfplay policy_sampling: evaluator.evaluate_with_features() failed");
        }
      } else {
        if (!seat_eval.evaluate(
                *masked, player, seat_tracker, legal, &priors, &values)) {
          throw std::runtime_error("selfplay policy_sampling: evaluator.evaluate() failed");
        }
      }
      if (priors.size() != legal.size() ||
          static_cast<int>(values.size()) < num_players) {
        throw std::runtime_error(
            "selfplay policy_sampling: evaluator returned " + std::to_string(priors.size()) +
            " priors / " + std::to_string(values.size()) + " values for " +
            std::to_string(legal.size()) + " actions / " + std::to_string(num_players) +
            " players");
      }
      const double inv_t = 1.0 / config.policy_sampling_temperature;
      std::vector<double> w(legal.size());
      double w_sum = 0.0;
      for (size_t i = 0; i < legal.size(); ++i) {
        const double p = std::max(0.0, static_cast<double>(priors[i]));
        w[i] = inv_t == 1.0 ? p : std::pow(p, inv_t);
        w_sum += w[i];
      }
      if (!(std::isfinite(w_sum) && w_sum > 0.0)) {
        throw std::runtime_error("selfplay policy_sampling: zero policy mass over legal actions");
      }
      std::mt19937_64 pick_rng(board_ai::rng::derive_subseed(
          episode_seed, "selfplay.policy_sample", static_cast<std::uint64_t>(ply)));
      std::discrete_distribution<size_t> pick(w.begin(), w.end());
      const size_t idx = pick(pick_rng);
      const ActionId chosen = legal[idx];

      sample.action_id = chosen;
      sample.policy_action_ids = legal;
      sample.policy_action_visits.assign(legal.size(), 0);
      sample.policy_action_visits[idx] = 1;
      sample.policy_sampled = true;
      sample.behavior_logp = static_cast<float>(std::log(w[idx] / w_sum));
      sample.behavior_value = values[static_cast<size_t>(player)];
      if (encoder && !encoded_sample) {
        encoder->encode_with_masked(*masked, player, seat_tracker, full_legal,
                                    &sample.features, &sample.legal_mask);
      }
      result.samples.push_back(std::move(sample));
      commit_action(effective_rules, chosen, player);
      continue;
    }

    // MCTS root uses the acting player's per-perspective tracker — it has
    // accumulated the full observation history for that seat since game
    // start, giving ISMCTS an accurate belief to sample from.
    IBeliefTracker* mcts_tracker = nullptr;
    if (use_per_perspective && player >= 0 &&
        player < static_cast<int>(per_perspective_trackers.size())) {
      mcts_tracker = per_perspective_trackers[player];
    }

    const bool full_search = !playout_cap ||
        std::uniform_real_distribution<double>(0.0, 1.0)(playout_cap_rng) < config.full_search_prob;
    const auto noise = search::resolve_root_dirichlet_noise(
        config.dirichlet_alpha, config.dirichlet_epsilon,
        config.dirichlet_on_first_n_plies, ply,
        config.dirichlet_total_alpha, config.dirichlet_shaped);

    const bool try_tail_solve = config.tail_solve_enabled && tail_solver &&
        tail_solve_trigger && tail_solve_trigger(ai_view, ply);

    search::NetMctsConfig mcts_cfg{};
    mcts_cfg.simulations = full_search ? config.simulations : config.fast_simulations;
    mcts_cfg.world_cap = config.world_cap;
    mcts_cfg.c_puct = config.c_puct;
    mcts_cfg.fpu_reduction = config.fpu_reduction;
    mcts_cfg.uct2_arrival_visits = config.uct2_arrival_visits;
    mcts_cfg.max_depth = config.max_depth;
    mcts_cfg.value_clip = config.value_clip;
    mcts_cfg.root_dirichlet_alpha = full_search ? noise.alpha : 0.0;
    mcts_cfg.root_dirichlet_epsilon = full_search ? noise.epsilon : 0.0;
    mcts_cfg.root_dirichlet_total_alpha = full_search ? noise.total_alpha : 0.0f;
    mcts_cfg.root_dirichlet_shaped = full_search ? noise.shaped : false;
    mcts_cfg.root_policy_temperature =
        full_search ? root_policy_temperature_at(ply) : 1.0f;
    mcts_cfg.opponent_selection = config.opponent_selection;
    mcts_cfg.opponent_mmd_tau = config.opponent_mmd_tau;
    mcts_cfg.opponent_mmd_shrink = config.opponent_mmd_shrink;
    mcts_cfg.safe_mode = config.safe_mode;
    mcts_cfg.leaf_batch_size = config.leaf_batch_size;
    mcts_cfg.search_spec = config.search_spec;
    mcts_cfg.search_spec.explore_noise = full_search;
    mcts_cfg.search_spec.allow_deep = full_search;
    // ISMCTS: root-sampling hidden info + DAG per-acting-player keying.
    // MCTS uses the per-sim sampled world's rules.legal_actions at each node.
    if (mcts_tracker) {
      mcts_cfg.root_belief_tracker = mcts_tracker;
    }
    // Sim-tracker descent maintenance (SIM_TRACKER_DESCENT_PLAN). Uses
    // the events-only extractor (sim path doesn't need the wholesale
    // public_snapshot the ply-protocol extractor produces — sim_state
    // is itself a GT-equivalent advanced by do_action_fast).
    if (events_only_extractor) {
      mcts_cfg.events_only_extractor = events_only_extractor;
    }
    {
      const IBeliefEvaluator* seat_belief_eval =
          (!per_seat_belief_evaluators.empty() &&
           player >= 0 &&
           player < static_cast<int>(per_seat_belief_evaluators.size()))
              ? per_seat_belief_evaluators[player]
              : nullptr;
      if (belief_extractor && seat_belief_eval) {
        mcts_cfg.belief_extractor = belief_extractor;
        mcts_cfg.belief_evaluator = seat_belief_eval;
      }
    }

    if (try_tail_solve) {
      mcts_cfg.tail_solve_enabled = true;
      mcts_cfg.tail_solve_config = config.tail_solve_config;
      // auxiliary_scorer is the game's score-margin function. Tail solver
      // uses it as a tiebreak among proven wins (terminal value >= 1.0).
      if (auxiliary_scorer && !config.tail_solve_config.margin_scorer) {
        mcts_cfg.tail_solve_config.margin_scorer = auxiliary_scorer;
      }
      mcts_cfg.tail_solver = tail_solver;
    }

    search::NetMcts mcts(mcts_cfg);
    search::NetMctsStats stats{};
    const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
        episode_seed, "selfplay.mcts", static_cast<std::uint64_t>(ply));
    const search::IPolicyValueEvaluator& seat_evaluator =
        evaluator_for_player(player);
    mcts.search_root(ai_view, effective_rules, value_model, seat_evaluator,
                     &stats, mcts_seed);

    if (stats.tail_solve_attempted) {
      result.tail_solve_attempts += 1;
      result.tail_solve_total_ms += stats.tail_solve_elapsed_ms;
      if (stats.tail_solve_completed) {
        result.tail_solve_completed += 1;
      }
      if (stats.tail_solved) {
        result.tail_solve_successes += 1;
      }
    }

    SelfplaySample sample{};
    sample.ply = ply;
    sample.player = player;
    sample.policy_action_ids = stats.root_actions;
    if (stats.root_policy_target.empty()) {
      sample.policy_action_visits = stats.root_action_visits;
    } else {
      // Improved-policy target as integer weights (the trainer normalizes).
      sample.policy_action_visits.resize(stats.root_policy_target.size());
      for (size_t i = 0; i < stats.root_policy_target.size(); ++i) {
        sample.policy_action_visits[i] = static_cast<int>(
            std::lround(static_cast<double>(stats.root_policy_target[i]) * 1e6));
      }
    }
    if (stats.root_completed_q.size() == sample.policy_action_ids.size()) {
      sample.policy_action_q_values = std::move(stats.root_completed_q);
    }
    sample.tail_solved = stats.tail_solved;
    sample.full_search = full_search;
    sample.simulations = stats.simulations_done;
    if (!stats.tail_solved && stats.root_priors.size() >= 2 &&
        stats.root_priors.size() == sample.policy_action_visits.size()) {
      fill_policy_stats(stats.root_priors, sample.policy_action_visits, &sample);
    }
    if (encoder && (full_search || config.encode_fast_samples)) {
      const IBeliefTracker* enc_tracker =
          (use_per_perspective && player >= 0 &&
           player < static_cast<int>(per_perspective_trackers.size()))
              ? per_perspective_trackers[player]
              : nullptr;
      encoder->encode(ai_view, player, enc_tracker, full_legal, &sample.features, &sample.legal_mask);
    }

    const double temperature = stats.tail_solved ? 0.0 :
        search::resolve_exponential_temperature(config.temperature_schedule, config.temperature, ply);
    const std::uint64_t action_seed = board_ai::rng::derive_subseed(
        episode_seed, "selfplay.action_pick", static_cast<std::uint64_t>(ply));
    const ActionId chosen = search::choose_root_action(
        stats, temperature, action_seed, config.top_k, legal[0]);

    sample.action_id = chosen;
    result.samples.push_back(std::move(sample));

    commit_action(effective_rules, chosen, player);
  }

  result.total_plies = ply;
  result.final_state = state->clone_state();

  if (state->is_terminal()) {
    const int num_players = state->num_players();
    float best_val = -2.0f;
    int best_player = -1;
    bool is_draw = true;
    for (int p = 0; p < num_players; ++p) {
      const float v = value_model.terminal_value_for_player(*state, p);
      if (v > best_val) {
        best_val = v;
        best_player = p;
      }
    }
    for (int p = 0; p < num_players; ++p) {
      const float v = value_model.terminal_value_for_player(*state, p);
      if (std::abs(v - best_val) > 1e-6f) {
        is_draw = false;
        break;
      }
    }
    if (is_draw) {
      result.draw = true;
      result.winner = -1;
    } else {
      result.draw = false;
      result.winner = best_player;
    }

    const auto terminal_vals = value_model.terminal_values(*state);
    assert(std::abs(std::accumulate(terminal_vals.begin(), terminal_vals.end(), 0.0f)) < 1e-4f);
    result.terminal_z_values = terminal_vals;
    // DO NOT introduce TD(lambda) or bootstrapped V_search value targets here!
    // Every episodic board game in DinoBoard (60-150+ plies) MUST train its
    // value head on pure terminal outcomes `z`. Bootstrapping with TD(lambda) < 1
    // starves opening/midgame plies of terminal signal (e.g. lambda=0.85 over
    // 140 plies gives <1e-10 terminal weight at ply 0) and causes severe
    // bootstrap value collapse (training v_loss drops while real held-out
    // value MSE & correlation degrade).
    for (auto& s : result.samples) {
      s.z_values = terminal_vals;
      if (result.draw) {
        s.z = 0.0f;
      } else {
        s.z = (s.player == result.winner) ? 1.0f : -1.0f;
      }
    }
  } else if (adjudicator) {
    const int adj_winner = adjudicator(*state);
    if (adj_winner < 0) {
      result.draw = true;
      result.winner = -1;
    } else {
      result.draw = false;
      result.winner = adj_winner;
    }
    const int num_players = state->num_players();
    // Non-terminal adjudication is a timeout/anti-stalling fallback. Until a
    // game supplies richer custom adjudication values, penalize every seat.
    std::vector<float> adj_vals(num_players, -1.0f);
    result.terminal_z_values = adj_vals;
    for (auto& s : result.samples) {
      s.z_values = adj_vals;
      s.z = -1.0f;
    }
  } else {
    // Game didn't finish and no adjudicator — treat as draw (all zeros).
    const int np = state->num_players();
    std::vector<float> zero_vals(np, 0.0f);
    result.terminal_z_values = zero_vals;
    for (auto& s : result.samples) {
      s.z_values = zero_vals;
      s.z = 0.0f;
    }
    result.draw = true;
    result.winner = -1;
  }

  if (episode_stats_extractor) {
    std::vector<SelfplaySampleView> views;
    views.reserve(result.samples.size());
    for (const auto& s : result.samples) {
      views.push_back({s.ply, s.player, s.action_id, s.features.empty() ? nullptr : &s.features});
    }
    result.custom_stats = episode_stats_extractor(*state, *initial_truth, views);
  }

  return result;
}

}  // namespace board_ai::runtime
