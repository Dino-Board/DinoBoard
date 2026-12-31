#include "arena_runner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

#include "../core/masked_state.h"
#include "../core/rng_salt.h"
#include "../core/snapshot_io.h"

namespace board_ai::runtime {

ArenaMatchResult run_arena_match(
    IGameState& initial_state,
    const IGameRules& rules,
    const IStateValueModel& value_model,
    PolicyEvaluatorFactory evaluator_for_player,
    const std::vector<ArenaPlayerConfig>& player_configs,
    int max_game_plies,
    std::uint64_t match_seed,
    IBeliefTracker* belief_tracker,
    GameAdjudicator adjudicator,
    PublicEventExtractor public_event_extractor,
    std::vector<IBeliefTracker*> per_perspective_trackers,
    std::vector<IGameState*> per_seat_states,
    PublicStateApplier public_state_applier,
    EventsOnlyExtractor events_only_extractor,
    const IBeliefFeatureExtractor* belief_extractor,
    std::vector<const IBeliefEvaluator*> per_seat_belief_evaluators,
    std::vector<const IBeliefFeatureExtractor*> per_seat_belief_extractors) {
  ArenaMatchResult result{};
  auto state = initial_state.clone_state();
  int ply = 0;

  // GT step rng for do_action_fast on truth state. Seeded directly from
  // match_seed so all GT runners (selfplay/arena/heuristic + API session)
  // sharing the same episode seed produce identical truth draws.
  std::mt19937_64 step_rng(match_seed);

  // Per-seat session state is mandatory (mirrors selfplay_runner).
  const int num_players = state->num_players();
  if (static_cast<int>(per_seat_states.size()) != num_players) {
    throw std::runtime_error(
        "run_arena_match: per_seat_states size != num_players");
  }
  for (int p = 0; p < num_players; ++p) {
    if (per_seat_states[p] == nullptr) {
      throw std::runtime_error(
          "run_arena_match: per_seat_states[p] must not be null");
    }
  }

  auto ai_view_for = [&](int seat) -> IGameState& {
    return *per_seat_states[seat];
  };

  // Init each seat's tracker once at match start. Every public event is
  // fed to every tracker in the main loop below.
  const bool use_per_perspective = !per_perspective_trackers.empty();
  if (use_per_perspective) {
    if (static_cast<int>(per_perspective_trackers.size()) != num_players) {
      throw std::runtime_error(
          "run_arena_match: per_perspective_trackers size != num_players");
    }
    for (int p = 0; p < num_players; ++p) {
      if (per_perspective_trackers[p]) {
        per_perspective_trackers[p]->init(*per_seat_states[p], p, AnyMap{});
      }
    }
  }

  // No episode-start freshen — see selfplay_runner.cpp for rationale.

  // Per-seat session-state advance is fused with tracker updates inside the
  // main loop below so `public_event_extractor` runs only once per seat per ply.

  while (!state->is_terminal() && ply < max_game_plies) {
    const int player = state->current_player();
    IGameState& ai_view = ai_view_for(player);
    const auto legal = rules.legal_actions(ai_view);
    if (legal.empty()) break;

    const size_t cfg_idx = player_configs.empty()
        ? 0 : static_cast<size_t>(player) % player_configs.size();
    const ArenaPlayerConfig& pcfg = player_configs.empty()
        ? ArenaPlayerConfig{} : player_configs[cfg_idx];
    const search::IPolicyValueEvaluator& eval = evaluator_for_player(player);

    // MCTS tracker source: per-seat trackers when supplied; otherwise the
    // optional singular tracker (re-init each ply for callers that didn't
    // pre-allocate per-seat).
    IBeliefTracker* mcts_tracker = nullptr;
    if (use_per_perspective && player >= 0 &&
        player < static_cast<int>(per_perspective_trackers.size())) {
      mcts_tracker = per_perspective_trackers[player];
    } else if (belief_tracker) {
      belief_tracker->init(ai_view, player, AnyMap{});
      mcts_tracker = belief_tracker;
    }

    search::NetMctsConfig mcts_cfg{};
    mcts_cfg.simulations = pcfg.simulations;
    mcts_cfg.world_cap = pcfg.world_cap;
    mcts_cfg.c_puct = pcfg.c_puct;
    mcts_cfg.fpu_reduction = pcfg.fpu_reduction;
    mcts_cfg.uct2_arrival_visits = pcfg.uct2_arrival_visits;
    mcts_cfg.max_depth = pcfg.max_depth;
    mcts_cfg.value_clip = pcfg.value_clip;
    mcts_cfg.opponent_selection = pcfg.opponent_selection;
    mcts_cfg.opponent_mmd_tau = pcfg.opponent_mmd_tau;
    mcts_cfg.opponent_mmd_shrink = pcfg.opponent_mmd_shrink;
    mcts_cfg.safe_mode = pcfg.safe_mode;
    mcts_cfg.leaf_batch_size = pcfg.leaf_batch_size;
    mcts_cfg.time_limit_ms = pcfg.time_limit_ms;
    mcts_cfg.search_spec = pcfg.search_spec;
    if (mcts_tracker) {
      mcts_cfg.root_belief_tracker = mcts_tracker;
    }
    // Sim-tracker descent maintenance (SIM_TRACKER_DESCENT_PLAN). Uses
    // events-only extractor — see selfplay_runner.cpp for rationale.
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
      const IBeliefFeatureExtractor* seat_belief_ext =
          (!per_seat_belief_extractors.empty() &&
           player >= 0 &&
           player < static_cast<int>(per_seat_belief_extractors.size()) &&
           per_seat_belief_extractors[player] != nullptr)
              ? per_seat_belief_extractors[player]
              : belief_extractor;
      if (seat_belief_ext && seat_belief_eval) {
        mcts_cfg.belief_extractor = seat_belief_ext;
        mcts_cfg.belief_evaluator = seat_belief_eval;
      }
    }

    if (pcfg.tail_solve_enabled) {
      if (!pcfg.tail_solver || !pcfg.tail_solve_trigger) {
        throw std::invalid_argument(
            "run_arena_match: tail_solve_enabled=true requires both a "
            "registered ITailSolver and a TailSolveTrigger.");
      }
      if (pcfg.tail_solve_trigger(ai_view, ply)) {
        mcts_cfg.tail_solve_enabled = true;
        mcts_cfg.tail_solve_config = pcfg.tail_solve_config;
        mcts_cfg.tail_solver = pcfg.tail_solver;
      }
    }

    search::NetMcts mcts(mcts_cfg);
    search::NetMctsStats stats{};
    const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
        match_seed, "arena.mcts", static_cast<std::uint64_t>(ply));
    const auto search_t0 = std::chrono::steady_clock::now();
    mcts.search_root(ai_view, rules, value_model, eval, &stats, mcts_seed);
    const double search_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - search_t0).count();

    const std::uint64_t action_seed = board_ai::rng::derive_subseed(
        match_seed, "arena.action_pick", static_cast<std::uint64_t>(ply));
    const ActionId chosen = search::choose_root_action(
        stats, pcfg.temperature, action_seed, pcfg.top_k, legal[0]);

    result.action_history.push_back(chosen);
    result.ply_stats.push_back({stats.tail_solved, stats.tail_solve_value,
                                stats.simulations_done, stats.network_evaluations,
                                search_ms});
    const ActionId observed = rules.public_action(*state, chosen);
    const bool has_trackers = use_per_perspective || belief_tracker != nullptr;
    const bool fast_in_process_sync =
        public_event_extractor &&
        (!has_trackers || static_cast<bool>(events_only_extractor));
    const bool need_state_before =
        public_event_extractor &&
        !(fast_in_process_sync &&
          (!has_trackers || viz::is_no_events_extractor(events_only_extractor)));
    std::unique_ptr<IGameState> state_before;
    if (need_state_before) {
      state_before = state->clone_state();
    }
    rules.do_action_fast(*state, chosen, step_rng);
    const int num_trackers =
        use_per_perspective ? static_cast<int>(per_perspective_trackers.size()) : 0;
    if (!public_event_extractor) {
      if (use_per_perspective) {
        for (int p = 0; p < num_trackers; ++p) {
          if (!per_perspective_trackers[p]) continue;
          per_perspective_trackers[p]->observe_public_event(player, observed, {});
        }
      } else if (belief_tracker) {
        belief_tracker->observe_public_event(player, observed, {});
      }
      for (int p = 0; p < num_players; ++p) {
        IGameState& seat = *per_seat_states[p];
        const std::uint64_t view_step_seed = board_ai::rng::derive_subseed(
            match_seed, "arena.view_step",
            static_cast<std::uint64_t>(ply) * 17ULL +
                static_cast<std::uint64_t>(p));
        std::mt19937_64 view_step_rng(view_step_seed);
        rules.do_action_fast(seat, chosen, view_step_rng);
      }
    } else if (fast_in_process_sync) {
      const auto& schema = state->schema_ref();
      for (int p = 0; p < num_players; ++p) {
        if (use_per_perspective) {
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
        } else if (belief_tracker && p == player) {
          if (state_before) {
            std::vector<PublicEvent> events =
                events_only_extractor(*state_before, chosen, *state, p);
            belief_tracker->observe_public_event(player, observed, events);
          } else {
            belief_tracker->observe_public_event(player, observed, {});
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
        PublicEventTrace evt_p = public_event_extractor(
            *state_before, chosen, *state, p);
        if (use_per_perspective) {
          if (p < num_trackers && per_perspective_trackers[p]) {
            per_perspective_trackers[p]->observe_public_event(
                player, observed, evt_p.events);
          }
        } else if (belief_tracker && p == player) {
          belief_tracker->observe_public_event(player, observed, evt_p.events);
        }
        IGameState& seat = *per_seat_states[p];
        seat.begin_step_for_session_observe();
        if (public_state_applier && !evt_p.public_snapshot.empty()) {
          public_state_applier(seat, evt_p.public_snapshot, p);
        }
      }
    }
    ply += 1;
  }

  result.total_plies = ply;

  if (!state->is_terminal() && adjudicator) {
    const int adj_winner = adjudicator(*state);
    if (adj_winner < 0) {
      result.draw = true;
      result.winner = -1;
    } else {
      result.draw = false;
      result.winner = adj_winner;
    }
    result.terminal_z_values.assign(
        static_cast<size_t>(state->num_players()), -1.0f);
    return result;
  }

  if (state->is_terminal()) {
    const int num_players = state->num_players();
    result.terminal_z_values = value_model.terminal_values(*state);
    float best_val = -2.0f;
    int best_player = -1;
    for (int p = 0; p < num_players; ++p) {
      const float v = result.terminal_z_values[static_cast<size_t>(p)];
      if (v > best_val) {
        best_val = v;
        best_player = p;
      }
    }
    bool is_draw = true;
    for (int p = 0; p < num_players; ++p) {
      const float v = result.terminal_z_values[static_cast<size_t>(p)];
      if (std::abs(v - best_val) > 1e-6f) {
        is_draw = false;
        break;
      }
    }
    result.draw = is_draw;
    result.winner = is_draw ? -1 : best_player;
  } else {
    result.draw = true;
    result.winner = -1;
  }

  return result;
}

}  // namespace board_ai::runtime
