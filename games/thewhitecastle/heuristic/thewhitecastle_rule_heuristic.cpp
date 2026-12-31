#include "thewhitecastle_rule_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

#include "../thewhitecastle_rules.h"

namespace board_ai::thewhitecastle {
namespace {

constexpr int remaining_die_turns(const TheWhiteCastleState& state) noexcept {
  if (state.terminal_ || state.phase == Phase::kPhaseGameOver) {
    return 0;
  }
  if (state.phase == Phase::kPhaseDraft) {
    return 9;
  }
  if (state.phase == Phase::kPhaseEndOfRound) {
    return std::max(0, (3 - static_cast<int>(state.round)) * 3);
  }
  const int rem_rounds = std::max(0, 3 - static_cast<int>(state.round));
  const int rem_in_round = std::max(0, 3 - state.dice_round());
  return rem_rounds * 3 + rem_in_round;
}

double compute_player_potential(const TheWhiteCastleState& state, int p) noexcept {
  const PlayerState& ps = state.players[p];

  if (state.terminal_ || state.phase == Phase::kPhaseGameOver) {
    const double tiebreak =
        0.01 * static_cast<double>(ps.passage_pos) +
        1e-5 * static_cast<double>(ps.passage_prio);
    return static_cast<double>(state.final_vp[p]) + tiebreak;
  }

  const int rem_turns = remaining_die_turns(state);
  const double gamma_turn = static_cast<double>(rem_turns) / 9.0;

  // 1. Current total score (only reads public scoring categories).
  const double cur_vp = static_cast<double>(state.compute_total_score(p));

  // 2. Warrior x inner-castle courtier synergy potential.
  const int inner_courtiers = state.inner_castle_courtiers(p);
  const int warriors = state.weighted_training_warriors(p);
  const int deployed_courtiers =
      std::max(0, kMaxClanSupply - static_cast<int>(ps.courtiers_supply));
  const int gate_courtiers = std::max(0, deployed_courtiers - inner_courtiers);
  const double synergy_val =
      gamma_turn * (0.40 * static_cast<double>(std::min(inner_courtiers, warriors)) +
                    0.25 * static_cast<double>(gate_courtiers) +
                    0.22 * static_cast<double>(inner_courtiers) +
                    0.22 * static_cast<double>(warriors));

  // 3. Single-trigger lantern engine value scaled by remaining die turns.
  static constexpr std::array<double, 7> kLanternWeights{{
      0.55,  // food
      0.55,  // iron
      0.60,  // pearl
      0.35,  // coin
      0.50,  // seal
      1.00,  // vp
      0.40,  // time
  }};
  double single_lantern_val = 0.0;
  int known_lantern_icons = 0;
  for (std::size_t i = 0; i < ps.lantern_counts.size() && i < kLanternWeights.size(); ++i) {
    const int cnt = static_cast<int>(ps.lantern_counts[i]);
    known_lantern_icons += cnt;
    single_lantern_val += static_cast<double>(cnt) * kLanternWeights[i];
  }
  if (known_lantern_icons == 0 && ps.lantern_card_count > 0) {
    single_lantern_val = 0.55 * static_cast<double>(ps.lantern_card_count);
  }
  const double expected_triggers = 0.45 * static_cast<double>(rem_turns);
  const double lantern_val = single_lantern_val * expected_triggers;

  // 4. R1/R2 bridge-remaining garden re-trigger potential.
  double garden_eor_val = 0.0;
  if (state.round <= 2) {
    const std::uint8_t player_bit = static_cast<std::uint8_t>(1u << p);
    const int num_gardens = static_cast<int>(state.garden_occupants.size());
    for (int g = 0; g < num_gardens; ++g) {
      if ((state.garden_occupants[g] & player_bit) == 0) {
        continue;
      }
      const int bridge = g / 2;
      const bool is_plant = (g % 2) == 1;
      const bool bridge_has_dice =
          (bridge >= 0 && bridge < static_cast<int>(state.bridge_count.size()) &&
           state.bridge_count[bridge] > 0);
      if (bridge_has_dice) {
        if (is_plant) {
          garden_eor_val += (ps.coins >= 2) ? 1.50 : 0.70;
        } else {
          garden_eor_val += 1.80;
        }
      }
      if (state.round == 1) {
        garden_eor_val += is_plant ? 0.65 : 0.85;
      }
    }
  }

  // 5. Liquid resources, coins, and seals conversion potential.
  const double res_total = static_cast<double>(ps.food + ps.iron + ps.pearl);
  const double res_val = gamma_turn * (0.45 * std::min(res_total, 12.0) +
                                       0.28 * std::min(static_cast<double>(ps.coins), 15.0) +
                                       0.55 * static_cast<double>(ps.seals));

  // 6. Passage of time & turn-order tempo.
  int order_bonus_rank = 0;
  const int n = state.num_players();
  for (int i = 0; i < n; ++i) {
    if (state.turn_order[i] == p) {
      order_bonus_rank = n - 1 - i;
      break;
    }
  }
  const double tempo_val =
      (0.18 + 0.25 * gamma_turn) * static_cast<double>(ps.passage_pos) +
      0.20 * gamma_turn * static_cast<double>(order_bonus_rank) +
      1e-3 * static_cast<double>(ps.passage_prio);

  // 7. Personal domain dice readiness & 3F daimyo presence.
  double board_presence = 0.0;
  for (std::int8_t d : ps.domain_dice) {
    if (d != kEmptyDie) {
      board_presence += 0.15 * gamma_turn;
    }
  }
  for (std::int8_t owner : state.daimyo_slot_owner) {
    if (owner == p) {
      board_presence += 0.45 * gamma_turn;
    }
  }

  return cur_vp + synergy_val + lantern_val + garden_eor_val + res_val +
         tempo_val + board_presence;
}

constexpr int kRolloutMaxSteps = 12;
constexpr int kRolloutLookaheadDepth = 3;
constexpr double kSealExchangeFriction = 0.002;
constexpr double kEndSealToCoinPenalty = 0.005;
constexpr double kClanSkipFriction = 0.005;

constexpr bool is_seal_exchange_action(ActionId action) noexcept {
  return action >= kActSealExchangeBase && action <= kActSealsToPearl;
}

constexpr bool is_clan_skip_action(PendingKind pk, ActionId action) noexcept {
  return action == kActConfirmEndSealPhase &&
         (pk == PendingKind::kPendActCourtier ||
          pk == PendingKind::kPendActGardener ||
          pk == PendingKind::kPendActWarrior);
}

constexpr bool is_deferred_reward_pending(PendingKind pk) noexcept {
  switch (pk) {
    case PendingKind::kPendTurnPreSeal:
    case PendingKind::kPendMainPlaceDie:
    case PendingKind::kPendChooseMatchingRow:
    case PendingKind::kPendConfirmSealAction:
    case PendingKind::kPendChooseClanAction:
    case PendingKind::kPendActCourtier:
    case PendingKind::kPendActGardener:
    case PendingKind::kPendActWarrior:
    case PendingKind::kPendChooseYardTileOrder:
    case PendingKind::kPendOptPlantGarden:
    case PendingKind::kPendEorChooseGarden:
      return true;
    default:
      return false;
  }
}

void rollout_own_turn_impl(TheWhiteCastleState& sim_state,
                           const IGameRules& rules,
                           int seat,
                           int max_steps,
                           int lookahead_depth,
                           std::int8_t start_round,
                           std::int8_t start_turns_taken,
                           Phase start_phase) {
  for (int step = 0; step < max_steps; ++step) {
    if (sim_state.is_terminal() || sim_state.pending_len <= 0 ||
        sim_state.current_player() != seat) {
      break;
    }
    if (sim_state.round != start_round) {
      break;
    }
    if (start_phase == Phase::kPhaseDraft &&
        sim_state.phase != Phase::kPhaseDraft) {
      break;
    }
    if (start_phase == Phase::kPhaseMainTurn &&
        sim_state.phase == Phase::kPhaseMainTurn &&
        sim_state.turns_taken_in_round != start_turns_taken) {
      break;
    }

    const PendingFrame& pf = sim_state.top_pending();
    const auto pk = static_cast<PendingKind>(pf.kind);

    // Exit end-of-turn seal prompt cleanly during rollout so terminal outcome
    // vs non-terminal state scores are compared on equal footing.
    if (pk == PendingKind::kPendTurnEndSeal) {
      sim_state.apply_action(kActConfirmEndSealPhase);
      continue;
    }

    // After a root pre-die seal exchange (144..147), proceed to die placement
    // so we evaluate the best main die placement enabled by the exchange.
    if (pk == PendingKind::kPendTurnPreSeal && pf.params[0] == 1) {
      sim_state.apply_action(kActConfirmEndSealPhase);
      continue;
    }

    std::vector<ActionId> sub_actions = rules.legal_actions(sim_state);
    if (sub_actions.empty()) {
      break;
    }
    if (pk != PendingKind::kPendTurnPreSeal && pk != PendingKind::kPendTurnEndSeal) {
      const bool allow_rollout_seal =
          (step == 0 && sim_state.players[seat].seals_exchanged_this_turn < 2);
      std::vector<ActionId> filtered;
      filtered.reserve(sub_actions.size());
      for (ActionId sub : sub_actions) {
        if (!is_seal_exchange_action(sub) || allow_rollout_seal) {
          filtered.push_back(sub);
        }
      }
      if (!filtered.empty()) {
        sub_actions.swap(filtered);
      }
    }
    if (sub_actions.size() == 1) {
      sim_state.apply_action(sub_actions.front());
      continue;
    }

    if (lookahead_depth > 0 && is_deferred_reward_pending(pk)) {
      TheWhiteCastleState best_state(sim_state);
      double best_score = -std::numeric_limits<double>::infinity();
      bool found = false;
      for (ActionId sub : sub_actions) {
        TheWhiteCastleState cand(sim_state);
        cand.apply_action(sub);
        rollout_own_turn_impl(cand, rules, seat, max_steps - step - 1,
                              lookahead_depth - 1, start_round,
                              start_turns_taken, start_phase);
        double score =
            static_cast<double>(evaluate_thewhitecastle_position(cand, seat));
        if (is_seal_exchange_action(sub)) {
          score -= kSealExchangeFriction;
        } else if (is_clan_skip_action(pk, sub)) {
          score -= kClanSkipFriction;
        }
        if (!found || score > best_score) {
          found = true;
          best_score = score;
          best_state = cand;
        }
      }
      if (found) {
        sim_state = best_state;
      }
      break;
    }

    ActionId best_sub = sub_actions.front();
    double best_score = -std::numeric_limits<double>::infinity();
    bool found = false;
    for (ActionId sub : sub_actions) {
      TheWhiteCastleState cand(sim_state);
      cand.apply_action(sub);
      double score =
          static_cast<double>(evaluate_thewhitecastle_position(cand, seat));
      if (is_seal_exchange_action(sub)) {
        score -= kSealExchangeFriction;
      } else if (is_clan_skip_action(pk, sub)) {
        score -= kClanSkipFriction;
      }
      if (!found || score > best_score) {
        found = true;
        best_score = score;
        best_sub = sub;
      }
    }
    if (!found) {
      break;
    }
    sim_state.apply_action(best_sub);
  }
}

void rollout_own_turn(TheWhiteCastleState& sim_state,
                      const IGameRules& rules,
                      int seat,
                      std::int8_t start_round,
                      std::int8_t start_turns_taken,
                      Phase start_phase) {
  rollout_own_turn_impl(sim_state, rules, seat, kRolloutMaxSteps,
                        kRolloutLookaheadDepth, start_round,
                        start_turns_taken, start_phase);
}

}  // namespace

float evaluate_thewhitecastle_position(const TheWhiteCastleState& state,
                                       int seat) {
  const int n = state.num_players();
  if (seat < 0 || seat >= n || n <= 1) {
    return 0.0f;
  }

  const double seat_val = compute_player_potential(state, seat);
  double max_opp_val = -std::numeric_limits<double>::infinity();
  double sum_opp_val = 0.0;
  int opp_count = 0;

  for (int p = 0; p < n; ++p) {
    if (p == seat) {
      continue;
    }
    const double opp_val = compute_player_potential(state, p);
    max_opp_val = std::max(max_opp_val, opp_val);
    sum_opp_val += opp_val;
    ++opp_count;
  }

  const double mean_opp_val =
      (opp_count > 0) ? (sum_opp_val / static_cast<double>(opp_count)) : 0.0;
  const double ref_opp_val = 0.70 * max_opp_val + 0.30 * mean_opp_val;
  const double margin = seat_val - ref_opp_val;

  if (state.terminal_ || state.phase == Phase::kPhaseGameOver) {
    const std::uint8_t seat_bit = static_cast<std::uint8_t>(1u << seat);
    const bool is_winner = (state.winner_mask & seat_bit) != 0 ||
                           state.winner_ == seat;
    const double outcome_bias = is_winner ? 0.50 : -0.50;
    const double normalized =
        outcome_bias + 0.50 * std::tanh(margin / 16.0);
    return static_cast<float>(std::clamp(normalized, -1.0, 1.0));
  }

  const double normalized = std::tanh(margin / 16.0);
  return static_cast<float>(std::clamp(normalized, -1.0, 1.0));
}

HeuristicResult TheWhiteCastleRuleHeuristic::pick(
    IGameState& masked_state,
    const IBeliefTracker* tracker,
    const IGameRules& rules,
    std::uint64_t rng_seed) const {
  HeuristicResult result;
  const auto* twc_state = dynamic_cast<const TheWhiteCastleState*>(&masked_state);
  if (twc_state == nullptr) {
    return result;
  }

  const int acting_seat = twc_state->current_player();
  std::mt19937_64 rng(rng_seed);

  TheWhiteCastleState determinized_state(*twc_state);
  if (tracker != nullptr) {
    tracker->randomize_unseen(determinized_state, acting_seat, rng);
  } else {
    determinized_state.randomize_unseen(acting_seat, rng);
  }

  result.actions = rules.legal_actions(determinized_state);
  result.scores.reserve(result.actions.size());

  std::uniform_real_distribution<double> tie_jitter(-1e-4, 1e-4);
  const std::uint64_t action_roll_seed = rng_seed ^ 0x9E3779B97F4A7C15ULL;
  const PendingKind root_pk =
      (determinized_state.pending_len > 0)
          ? static_cast<PendingKind>(determinized_state.top_pending().kind)
          : PendingKind::kPendNone;
  const std::int8_t start_round = determinized_state.round;
  const std::int8_t start_turns_taken = determinized_state.turns_taken_in_round;
  const Phase start_phase = determinized_state.phase;

  for (ActionId action : result.actions) {
    TheWhiteCastleState next_state(determinized_state);
    std::mt19937_64 action_rng(action_roll_seed);
    next_state.apply_action(action, action_rng);

    rollout_own_turn(next_state, rules, acting_seat, start_round,
                     start_turns_taken, start_phase);

    double eval = static_cast<double>(
        evaluate_thewhitecastle_position(next_state, acting_seat));
    if (is_seal_exchange_action(action)) {
      if (root_pk == PendingKind::kPendTurnEndSeal &&
          action == kActSealToCoin) {
        eval -= kEndSealToCoinPenalty;
      } else {
        eval -= kSealExchangeFriction;
      }
    } else if (is_clan_skip_action(root_pk, action)) {
      eval -= kClanSkipFriction;
    }
    result.scores.push_back(eval + tie_jitter(rng));
  }

  return result;
}

}  // namespace board_ai::thewhitecastle
