#include "splendor_v2_rule_heuristic.h"

#include <algorithm>

#include "../splendor_v2_state.h"

namespace board_ai::splendor_v2 {

namespace {

template <int NPlayers>
int deficit_for_card(const SplendorV2Data<NPlayers>& d, int player, const SplendorCard& card) {
  int total_short = 0;
  int gold = d.player_gems[player][5];
  for (int c = 0; c < kColorCount; ++c) {
    const int raw = card.cost[static_cast<size_t>(c)];
    const int bonus = d.player_bonuses[player][c];
    const int have = d.player_gems[player][c];
    const int need = std::max(0, raw - bonus);
    int short_c = std::max(0, need - have);
    const int gold_use = std::min(short_c, gold);
    short_c -= gold_use;
    gold -= gold_use;
    total_short += short_c;
  }
  return total_short;
}

template <int NPlayers>
int nearest_noble_missing(const SplendorV2Data<NPlayers>& d, int player) {
  const auto& nobles = splendor_nobles();
  int best = 99;
  for (int i = 0; i < d.nobles_size; ++i) {
    const int nid = d.nobles[static_cast<size_t>(i)];
    if (nid < 0 || nid >= static_cast<int>(nobles.size())) continue;
    int missing = 0;
    for (int c = 0; c < kColorCount; ++c) {
      missing += std::max(
          0, static_cast<int>(nobles[static_cast<size_t>(nid)][static_cast<size_t>(c)]) -
                 d.player_bonuses[player][c]);
    }
    best = std::min(best, missing);
  }
  return best;
}

template <int NPlayers>
void project_pending_payment(SplendorV2Data<NPlayers>& d) {
  const auto& cards = splendor_card_pool();
  const int buyer = d.current_player;
  const int cid = d.pending_buy_cid;
  if (buyer < 0 || buyer >= NPlayers || cid < 0 || cid >= static_cast<int>(cards.size())) {
    return;
  }
  const SplendorCard& card = cards[static_cast<size_t>(cid)];
  int mandatory_gold = 0;
  for (int c = 0; c < kColorCount; ++c) {
    const int need = std::max(0, static_cast<int>(card.cost[static_cast<size_t>(c)]) -
                                     static_cast<int>(d.player_bonuses[buyer][c]));
    const int spend_c = std::min(need, static_cast<int>(d.player_gems[buyer][c]));
    d.player_gems[buyer][c] -= static_cast<std::int8_t>(spend_c);
    d.bank[static_cast<size_t>(c)] += static_cast<std::int8_t>(spend_c);
    mandatory_gold += (need - spend_c);
  }
  const int spend_gold = std::min<int>(d.player_gems[buyer][5], mandatory_gold);
  d.player_gems[buyer][5] -= static_cast<std::int8_t>(spend_gold);
  d.bank[5] += static_cast<std::int8_t>(spend_gold);

  const int src = d.pending_buy_source;
  if (src >= 0 && src < 12) {
    const int tier = src / 4;
    const int slot = src % 4;
    if (slot < d.tableau_size[static_cast<size_t>(tier)]) {
      for (int i = slot + 1; i < d.tableau_size[static_cast<size_t>(tier)]; ++i) {
        d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(i - 1)] =
            d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(i)];
      }
      d.tableau_size[static_cast<size_t>(tier)] -= 1;
    }
  } else if (src >= 12 && src < 15) {
    const int idx = src - 12;
    if (idx < d.reserved_size[static_cast<size_t>(buyer)]) {
      for (int i = idx + 1; i < d.reserved_size[static_cast<size_t>(buyer)]; ++i) {
        d.reserved[static_cast<size_t>(buyer)][static_cast<size_t>(i - 1)] =
            d.reserved[static_cast<size_t>(buyer)][static_cast<size_t>(i)];
        d.reserved_visible[static_cast<size_t>(buyer)][static_cast<size_t>(i - 1)] =
            d.reserved_visible[static_cast<size_t>(buyer)][static_cast<size_t>(i)];
      }
      d.reserved_size[static_cast<size_t>(buyer)] -= 1;
    }
  }

  d.player_bonuses[buyer][static_cast<size_t>(card.bonus)] += 1;
  d.player_points[buyer] += card.points;
  d.player_cards_count[buyer] += 1;

  // Credit an immediately earned noble if requirements are now satisfied.
  const auto& nobles = splendor_nobles();
  for (int i = 0; i < d.nobles_size; ++i) {
    const int nid = d.nobles[static_cast<size_t>(i)];
    if (nid < 0 || nid >= static_cast<int>(nobles.size())) continue;
    bool met = true;
    for (int c = 0; c < kColorCount; ++c) {
      if (d.player_bonuses[buyer][c] <
          nobles[static_cast<size_t>(nid)][static_cast<size_t>(c)]) {
        met = false;
        break;
      }
    }
    if (met) {
      d.player_points[buyer] += 3;
      d.player_nobles_count[buyer] += 1;
      for (int j = i + 1; j < d.nobles_size; ++j) {
        d.nobles[static_cast<size_t>(j - 1)] = d.nobles[static_cast<size_t>(j)];
      }
      d.nobles_size -= 1;
      break;
    }
  }
}

template <int NPlayers, bool Team2v2 = false>
double eval_position_raw(const SplendorV2Data<NPlayers>& d, int player) {
  if constexpr (NPlayers == 4) {
    if (Team2v2 || d.team_2v2) {
      const int ally = (player + 2) % 4;
      const int opp1 = (player + 1) % 4;
      const int opp2 = (player + 3) % 4;
      if (d.terminal) {
        int best_pts = -1;
        int best_cards = kMaxPlies;
        for (int p = 0; p < 4; ++p) {
          const int pts = d.player_points[p];
          const int cards = d.player_cards_count[p];
          if (pts > best_pts || (pts == best_pts && cards < best_cards)) {
            best_pts = pts;
            best_cards = cards;
          }
        }
        bool my_team_top = false;
        bool opp_team_top = false;
        for (int p = 0; p < 4; ++p) {
          if (d.player_points[p] == best_pts && d.player_cards_count[p] == best_cards) {
            if ((p & 1) == (player & 1)) {
              my_team_top = true;
            } else {
              opp_team_top = true;
            }
          }
        }
        if (my_team_top && !opp_team_top) return 1000.0;
        if (opp_team_top && !my_team_top) return -1000.0;
        return 0.0;
      }

      auto race_pts = [&](int p) -> double {
        return static_cast<double>(d.player_points[p]) -
               0.02 * static_cast<double>(d.player_cards_count[p]);
      };
      const double my_race = race_pts(player);
      const double ally_race = race_pts(ally);
      const double opp1_race = race_pts(opp1);
      const double opp2_race = race_pts(opp2);

      const double our_lead = std::max(my_race, ally_race);
      const double our_trail = std::min(my_race, ally_race);
      const double opp_lead = std::max(opp1_race, opp2_race);
      const double opp_trail = std::min(opp1_race, opp2_race);

      double score = (our_lead - opp_lead) * 8.0 +
                     (our_trail - opp_trail) * 2.0 +
                     static_cast<double>(d.player_points[player]) * 1.5;

      auto bonus_sum = [&](int p) -> int {
        int total = 0;
        for (int c = 0; c < kColorCount; ++c) total += d.player_bonuses[p][c];
        return total;
      };
      score += static_cast<double>(bonus_sum(player)) * 0.8 +
               static_cast<double>(bonus_sum(ally)) * 0.5 -
               static_cast<double>(bonus_sum(opp1) + bonus_sum(opp2)) * 0.65;

      const int my_missing = nearest_noble_missing(d, player);
      const int ally_missing = nearest_noble_missing(d, ally);
      const int opp_missing =
          std::min(nearest_noble_missing(d, opp1), nearest_noble_missing(d, opp2));
      score -= static_cast<double>(std::min(my_missing, 5)) * 0.6;
      score -= static_cast<double>(std::min(ally_missing, 5)) * 0.25;
      score += static_cast<double>(std::min(opp_missing, 5)) * 0.4;

      const auto& cards = splendor_card_pool();
      for (int tier = 0; tier < 3; ++tier) {
        for (int slot = 0; slot < d.tableau_size[tier]; ++slot) {
          const int cid = d.tableau[tier][slot];
          if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
          const auto& card = cards[static_cast<size_t>(cid)];
          const int deficit = deficit_for_card(d, player, card);
          if (deficit == 0) {
            score += 0.8 + static_cast<double>(card.points) * 0.4;
          } else if (deficit <= 2) {
            score += 0.25;
          }
          if (card.points >= 2 && deficit_for_card(d, ally, card) == 0) {
            score += (d.player_points[ally] + card.points >= kTargetPoints) ? 4.0 : 0.35;
          }
          for (int opp : {opp1, opp2}) {
            if (card.points >= 2 && deficit_for_card(d, opp, card) == 0) {
              if (d.player_points[opp] + card.points >= kTargetPoints) {
                score -= 6.0;
              } else if (card.points >= 3) {
                score -= 0.6;
              }
            }
          }
        }
      }

      for (int slot = 0; slot < d.reserved_size[player]; ++slot) {
        const int cid = d.reserved[player][slot];
        if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
        const int deficit = deficit_for_card(d, player, cards[static_cast<size_t>(cid)]);
        score += static_cast<double>(cards[static_cast<size_t>(cid)].points) * 0.6;
        score -= static_cast<double>(deficit) * 0.35;
      }

      // Teammate's reserved cards are synergistic assets, never penalized (blind slots stay masked).
      for (int slot = 0; slot < d.reserved_size[ally]; ++slot) {
        const bool visible = d.reserved_visible[ally][slot] != 0;
        if (visible) {
          const int cid = d.reserved[ally][slot];
          if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
          const auto& card = cards[static_cast<size_t>(cid)];
          score += static_cast<double>(card.points) * 0.35;
          if (deficit_for_card(d, ally, card) == 0) score += 0.35;
        } else {
          score += 0.10;
        }
      }

      // Enemy team's reserved cards are threats.
      for (int opp : {opp1, opp2}) {
        for (int slot = 0; slot < d.reserved_size[opp]; ++slot) {
          const bool visible = d.reserved_visible[opp][slot] != 0;
          if (visible) {
            const int cid = d.reserved[opp][slot];
            if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
            const auto& card = cards[static_cast<size_t>(cid)];
            score -= static_cast<double>(card.points) * 0.5;
            if (deficit_for_card(d, opp, card) == 0) {
              score -= (d.player_points[opp] + card.points >= kTargetPoints) ? 4.0 : 0.5;
            }
          } else {
            score -= 0.15;
          }
        }
      }

      int my_gems = 0;
      for (int c = 0; c < kColorCount; ++c) {
        const int have = d.player_gems[player][c];
        my_gems += have;
        const double scarcity_bonus = (d.bank[static_cast<size_t>(c)] == 0) ? 0.03 : 0.0;
        score += static_cast<double>(have) * (0.08 + scarcity_bonus);
      }
      const int my_gold = d.player_gems[player][5];
      my_gems += my_gold;
      score += static_cast<double>(my_gold) * 0.16;
      if (my_gems > 10) score -= static_cast<double>(my_gems - 10) * 0.8;
      return score;
    }
  }
  if (d.terminal) {
    if (d.winner < 0) return 0.0;
    return d.winner == player ? 1000.0 : -1000.0;
  }
  double score = 0.0;
  for (int p = 0; p < NPlayers; ++p) {
    const double sign = (p == player) ? 1.0 : -1.0 / std::max(1, NPlayers - 1);
    score += sign * static_cast<double>(d.player_points[p]) * 8.0;
  }
  for (int p = 0; p < NPlayers; ++p) {
    const double sign = (p == player) ? 1.0 : -0.5 / std::max(1, NPlayers - 1);
    int bonus_total = 0;
    for (int c = 0; c < kColorCount; ++c) bonus_total += d.player_bonuses[p][c];
    score += sign * static_cast<double>(bonus_total) * 0.8;
  }
  const int my_missing = nearest_noble_missing(d, player);
  score -= static_cast<double>(std::min(my_missing, 5)) * 0.6;
  const auto& cards = splendor_card_pool();
  for (int tier = 0; tier < 3; ++tier) {
    for (int slot = 0; slot < d.tableau_size[tier]; ++slot) {
      const int cid = d.tableau[tier][slot];
      if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
      const int deficit = deficit_for_card(d, player, cards[static_cast<size_t>(cid)]);
      if (deficit == 0) {
        score += 0.8 + static_cast<double>(cards[static_cast<size_t>(cid)].points) * 0.4;
      } else if (deficit <= 2) {
        score += 0.25;
      }
    }
  }
  for (int slot = 0; slot < d.reserved_size[player]; ++slot) {
    const int cid = d.reserved[player][slot];
    if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
    const int deficit = deficit_for_card(d, player, cards[static_cast<size_t>(cid)]);
    score += static_cast<double>(cards[static_cast<size_t>(cid)].points) * 0.6;
    score -= static_cast<double>(deficit) * 0.35;
  }
  for (int p = 0; p < NPlayers; ++p) {
    if (p == player) continue;
    for (int slot = 0; slot < d.reserved_size[p]; ++slot) {
      const bool visible = d.reserved_visible[p][slot] != 0;
      if (visible) {
        const int cid = d.reserved[p][slot];
        if (cid < 0 || cid >= static_cast<int>(cards.size())) continue;
        score -= static_cast<double>(cards[static_cast<size_t>(cid)].points) * 0.5;
        const int op_def = deficit_for_card(d, p, cards[static_cast<size_t>(cid)]);
        if (op_def == 0) score -= 0.5;
      } else {
        score -= 0.15;
      }
    }
  }
  // Smooth token holding evaluation: values gold wildcard savings vs scarce colored gems.
  int my_gems = 0;
  for (int c = 0; c < kColorCount; ++c) {
    const int have = d.player_gems[player][c];
    my_gems += have;
    const double scarcity_bonus = (d.bank[static_cast<size_t>(c)] == 0) ? 0.03 : 0.0;
    score += static_cast<double>(have) * (0.08 + scarcity_bonus);
  }
  const int my_gold = d.player_gems[player][5];
  my_gems += my_gold;
  score += static_cast<double>(my_gold) * 0.16;
  if (my_gems > 10) score -= static_cast<double>(my_gems - 10) * 0.8;
  return score;
}

template <int NPlayers, bool Team2v2 = false>
double eval_position(const SplendorV2Data<NPlayers>& d, int player) {
  const auto stage = static_cast<SplendorV2TurnStage>(d.stage);
  if (!d.terminal && stage == SplendorV2TurnStage::kChoosePayment) {
    SplendorV2Data<NPlayers> projected = d;
    project_pending_payment<NPlayers>(projected);
    bool same_side = (d.current_player == player);
    if constexpr (NPlayers == 4) {
      if (Team2v2 || d.team_2v2) {
        same_side = ((d.current_player & 1) == (player & 1));
      }
    }
    const double sign = same_side ? 1.0 : -1.0;
    return eval_position_raw<NPlayers, Team2v2>(projected, player) + 0.05 * sign;
  }
  return eval_position_raw<NPlayers, Team2v2>(d, player);
}

}  // namespace

template <int NPlayers, bool Team2v2>
HeuristicResult SplendorV2RuleHeuristic<NPlayers, Team2v2>::pick(
    IGameState& masked_state,
    const IBeliefTracker* /*tracker*/,
    const IGameRules& rules,
    std::uint64_t /*rng_seed*/) const {
  auto& s = checked_cast<SplendorV2State<NPlayers>>(masked_state);
  auto legal = rules.legal_actions(masked_state);
  const int player = s.current_player();

  HeuristicResult result;
  result.actions = legal;
  result.scores.reserve(legal.size());

  for (ActionId a : legal) {
    auto tok = rules.do_action_deterministic(masked_state, a);
    const double s_val = eval_position<NPlayers, Team2v2>(s.persistent.data(), player);
    rules.undo_action(masked_state, tok);
    result.scores.push_back(s_val);
  }
  return result;
}

template class SplendorV2RuleHeuristic<2, false>;
template class SplendorV2RuleHeuristic<3, false>;
template class SplendorV2RuleHeuristic<4, false>;
template class SplendorV2RuleHeuristic<4, true>;

}  // namespace board_ai::splendor_v2
