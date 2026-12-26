#include "splendor_v2_rules.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::splendor_v2 {

namespace {

constexpr std::array<std::array<int, 3>, 10> kTakeThreeCombos{{
    {{0, 1, 2}}, {{0, 1, 3}}, {{0, 1, 4}}, {{0, 2, 3}}, {{0, 2, 4}},
    {{0, 3, 4}}, {{1, 2, 3}}, {{1, 2, 4}}, {{1, 3, 4}}, {{2, 3, 4}},
}};

constexpr std::array<std::array<int, 2>, 10> kTakeTwoDifferentCombos{{
    {{0, 1}}, {{0, 2}}, {{0, 3}}, {{0, 4}}, {{1, 2}},
    {{1, 3}}, {{1, 4}}, {{2, 3}}, {{2, 4}}, {{3, 4}},
}};

constexpr std::array<int, 5> kTakeOneColors{{0, 1, 2, 3, 4}};

template <int NPlayers>
std::int16_t draw_random_from_deck(SplendorV2Data<NPlayers>& d, int tier_index,
                                   std::mt19937_64& rng) {
  auto& deck = d.decks[static_cast<size_t>(tier_index)];
  if (deck.empty()) return -1;

  if (d.forced_draw_override == -2) {
    return -1;
  }

  if (d.forced_draw_override >= 0) {
    const std::int16_t target = d.forced_draw_override;
    d.forced_draw_override = -1;
    for (size_t i = 0; i < deck.size(); ++i) {
      if (deck[i] == target) {
        if (i + 1 < deck.size()) deck[i] = deck.back();
        deck.pop_back();
        if (d.deck_sizes[static_cast<size_t>(tier_index)] > 0) {
          d.deck_sizes[static_cast<size_t>(tier_index)] = static_cast<std::int16_t>(
              d.deck_sizes[static_cast<size_t>(tier_index)] - 1);
        }
        return target;
      }
    }
  }

  const size_t idx = static_cast<size_t>(rng() % deck.size());
  const std::int16_t picked = deck[idx];
  if (idx + 1 < deck.size()) {
    deck[idx] = deck.back();
  }
  deck.pop_back();
  if (d.deck_sizes[static_cast<size_t>(tier_index)] > 0) {
    d.deck_sizes[static_cast<size_t>(tier_index)] = static_cast<std::int16_t>(
        d.deck_sizes[static_cast<size_t>(tier_index)] - 1);
  }
  return picked;
}

template <int NPlayers>
SplendorV2TurnStage stage_of(const SplendorV2Data<NPlayers>& d) {
  return static_cast<SplendorV2TurnStage>(d.stage);
}

template <int NPlayers>
void set_stage(SplendorV2Data<NPlayers>& d, SplendorV2TurnStage stage) {
  d.stage = static_cast<std::int8_t>(stage);
}

template <int NPlayers>
void clear_pending_nobles(SplendorV2Data<NPlayers>& d) {
  d.pending_noble_slots.fill(-1);
  d.pending_nobles_size = 0;
}

template <int NPlayers>
void clear_pending_buy(SplendorV2Data<NPlayers>& d) {
  d.pending_buy_source = -1;
  d.pending_buy_cid = -1;
}

template <int NPlayers>
bool can_afford(const SplendorV2Data<NPlayers>& d, int player, const SplendorCard& card) {
  int need_gold = 0;
  for (int c = 0; c < kColorCount; ++c) {
    const int remaining =
        std::max(0, static_cast<int>(card.cost[static_cast<size_t>(c)]) -
                        static_cast<int>(d.player_bonuses[player][c]) -
                        static_cast<int>(d.player_gems[player][c]));
    need_gold += remaining;
  }
  return need_gold <= static_cast<int>(d.player_gems[player][5]);
}

struct PaymentBreakdown {
  std::array<int, kColorCount> use_gem{};
  int mandatory_gold = 0;
  int spare_gold = 0;
};

template <int NPlayers>
PaymentBreakdown compute_payment_breakdown(
    const SplendorV2Data<NPlayers>& d, int player, const SplendorCard& card) {
  PaymentBreakdown pb{};
  for (int c = 0; c < kColorCount; ++c) {
    const int need = std::max(0, static_cast<int>(card.cost[static_cast<size_t>(c)]) -
                                     static_cast<int>(d.player_bonuses[player][c]));
    pb.use_gem[static_cast<size_t>(c)] =
        std::min(need, static_cast<int>(d.player_gems[player][c]));
    pb.mandatory_gold += need - pb.use_gem[static_cast<size_t>(c)];
  }
  pb.spare_gold = static_cast<int>(d.player_gems[player][5]) - pb.mandatory_gold;
  return pb;
}

template <int NPlayers>
void pay_for_card_with_mode(SplendorV2Data<NPlayers>& d, int player,
                            const SplendorCard& card, int pay_mode) {
  const PaymentBreakdown pb = compute_payment_breakdown(d, player, card);
  int replace_color = -1;
  if (pay_mode >= 1 && pay_mode <= kColorCount) {
    const int cand = pay_mode - 1;
    if (pb.spare_gold >= 1 && pb.use_gem[static_cast<size_t>(cand)] >= 1) {
      replace_color = cand;
    }
  }
  for (int c = 0; c < kColorCount; ++c) {
    const int spend_c =
        pb.use_gem[static_cast<size_t>(c)] - (c == replace_color ? 1 : 0);
    if (spend_c > 0) {
      d.player_gems[player][c] -= static_cast<std::int8_t>(spend_c);
      d.bank[static_cast<size_t>(c)] += static_cast<std::int8_t>(spend_c);
    }
  }
  const int spend_gold =
      std::min<int>(d.player_gems[player][5],
                    pb.mandatory_gold + (replace_color >= 0 ? 1 : 0));
  if (spend_gold > 0) {
    d.player_gems[player][5] -= static_cast<std::int8_t>(spend_gold);
    d.bank[5] += static_cast<std::int8_t>(spend_gold);
  }
}

template <int NPlayers>
bool noble_requirements_met(const SplendorV2Data<NPlayers>& d, int player, int noble_slot) {
  if (noble_slot < 0 || noble_slot >= d.nobles_size) return false;
  const auto& nobles = splendor_nobles();
  const int nid = d.nobles[static_cast<size_t>(noble_slot)];
  if (nid < 0 || nid >= static_cast<int>(nobles.size())) return false;
  for (int c = 0; c < kColorCount; ++c) {
    if (d.player_bonuses[player][c] < nobles[static_cast<size_t>(nid)][static_cast<size_t>(c)]) {
      return false;
    }
  }
  return true;
}

template <int NPlayers>
bool pending_noble_slot_enabled(const SplendorV2Data<NPlayers>& d, int noble_slot) {
  for (int i = 0; i < d.pending_nobles_size; ++i) {
    if (d.pending_noble_slots[static_cast<size_t>(i)] == noble_slot) return true;
  }
  return false;
}

template <int NPlayers>
bool populate_pending_nobles(SplendorV2Data<NPlayers>& d, int player) {
  using Cfg = SplendorV2Config<NPlayers>;
  clear_pending_nobles(d);
  for (int slot = 0; slot < d.nobles_size && slot < Cfg::kNobleCount; ++slot) {
    if (!noble_requirements_met(d, player, slot)) continue;
    d.pending_noble_slots[static_cast<size_t>(d.pending_nobles_size)] =
        static_cast<std::int8_t>(slot);
    d.pending_nobles_size += 1;
  }
  if (d.pending_nobles_size > 0) {
    set_stage(d, SplendorV2TurnStage::kChooseNoble);
    return true;
  }
  return false;
}

template <int NPlayers>
void claim_noble_at_slot(SplendorV2Data<NPlayers>& d, int player, int noble_slot) {
  if (noble_slot < 0 || noble_slot >= d.nobles_size) return;
  if (!noble_requirements_met(d, player, noble_slot)) return;
  for (int j = noble_slot + 1; j < d.nobles_size; ++j) {
    d.nobles[static_cast<size_t>(j - 1)] = d.nobles[static_cast<size_t>(j)];
  }
  d.nobles[static_cast<size_t>(d.nobles_size - 1)] = -1;
  d.nobles_size -= 1;
  d.player_points[player] += 3;
  d.player_nobles_count[player] += 1;
  clear_pending_nobles(d);
}

template <int NPlayers>
int total_tokens_of_player(const SplendorV2Data<NPlayers>& d, int player) {
  int total = 0;
  for (int i = 0; i < kTokenTypes; ++i) total += d.player_gems[player][static_cast<size_t>(i)];
  return total;
}

template <int NPlayers>
void update_pending_returns_state(SplendorV2Data<NPlayers>& d, int player) {
  d.pending_returns = std::max(0, total_tokens_of_player(d, player) - 10);
  if (d.pending_returns > 0) {
    clear_pending_nobles(d);
    set_stage(d, SplendorV2TurnStage::kReturnTokens);
  } else if (stage_of(d) == SplendorV2TurnStage::kReturnTokens) {
    set_stage(d, SplendorV2TurnStage::kNormal);
  }
}

template <int NPlayers>
void draw_tableau(SplendorV2Data<NPlayers>& d, int tier_index, std::mt19937_64& rng) {
  while (d.tableau_size[static_cast<size_t>(tier_index)] < 4 &&
         !d.decks[static_cast<size_t>(tier_index)].empty()) {
    const auto id = draw_random_from_deck(d, tier_index, rng);
    d.tableau[static_cast<size_t>(tier_index)]
             [static_cast<size_t>(d.tableau_size[static_cast<size_t>(tier_index)])] = id;
    d.tableau_size[static_cast<size_t>(tier_index)] += 1;
  }
}

template <int NPlayers>
void erase_tableau_slot(SplendorV2Data<NPlayers>& d, int tier_index, int slot) {
  auto& row = d.tableau[static_cast<size_t>(tier_index)];
  const int n = d.tableau_size[static_cast<size_t>(tier_index)];
  for (int i = slot + 1; i < n; ++i) {
    row[static_cast<size_t>(i - 1)] = row[static_cast<size_t>(i)];
  }
  row[static_cast<size_t>(n - 1)] = -1;
  d.tableau_size[static_cast<size_t>(tier_index)] -= 1;
}

template <int NPlayers>
void remove_reserved_at(SplendorV2Data<NPlayers>& d, int player, int idx) {
  auto& r = d.reserved[static_cast<size_t>(player)];
  auto& v = d.reserved_visible[static_cast<size_t>(player)];
  auto& tier = d.reserved_tier[static_cast<size_t>(player)];
  const int n = d.reserved_size[static_cast<size_t>(player)];
  for (int i = idx + 1; i < n; ++i) {
    r[static_cast<size_t>(i - 1)] = r[static_cast<size_t>(i)];
    v[static_cast<size_t>(i - 1)] = v[static_cast<size_t>(i)];
    tier[static_cast<size_t>(i - 1)] = tier[static_cast<size_t>(i)];
  }
  r[static_cast<size_t>(n - 1)] = -1;
  v[static_cast<size_t>(n - 1)] = 0;
  tier[static_cast<size_t>(n - 1)] = -1;
  d.reserved_size[static_cast<size_t>(player)] -= 1;
}

template <int NPlayers, bool Team2v2 = false>
void update_terminal(SplendorV2Data<NPlayers>& d, int actor) {
  using Cfg = SplendorV2Config<NPlayers>;
  if constexpr (NPlayers == 4 && Team2v2) {
    d.team_2v2 = true;
  }
  if (d.final_round_remaining < 0 && d.player_points[actor] >= kTargetPoints) {
    const int fp = static_cast<int>(d.first_player);
    d.final_round_remaining = (fp + Cfg::kPlayers - 1 - actor) % Cfg::kPlayers;
  } else if (d.final_round_remaining >= 0) {
    d.final_round_remaining -= 1;
  }
  if (d.plies >= kMaxPlies || d.final_round_remaining == 0) {
    d.terminal = true;
    if constexpr (NPlayers == 4) {
      if (Team2v2 || d.team_2v2) {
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
        bool team0_top = false;
        bool team1_top = false;
        for (int p = 0; p < 4; ++p) {
          if (d.player_points[p] == best_pts && d.player_cards_count[p] == best_cards) {
            if ((p & 1) == 0) {
              team0_top = true;
            } else {
              team1_top = true;
            }
          }
        }
        d.winner = -1;
        d.scores.fill(0);
        if (team0_top && !team1_top) {
          d.shared_victory = true;
          d.scores = {1, -1, 1, -1};
        } else if (team1_top && !team0_top) {
          d.shared_victory = true;
          d.scores = {-1, 1, -1, 1};
        } else {
          d.shared_victory = false;
        }
        return;
      }
    }
    int best_pts = -1;
    int best_cards = kMaxPlies;
    int winner = -1;
    bool tied = false;
    for (int p = 0; p < Cfg::kPlayers; ++p) {
      const int pts = d.player_points[p];
      const int cards = d.player_cards_count[p];
      if (pts > best_pts || (pts == best_pts && cards < best_cards)) {
        best_pts = pts;
        best_cards = cards;
        winner = p;
        tied = false;
      } else if (pts == best_pts && cards == best_cards) {
        tied = true;
      }
    }
    d.winner = tied ? -1 : winner;
    d.shared_victory = tied;
    d.scores.fill(0);
    if (!tied && winner >= 0) {
      for (int p = 0; p < Cfg::kPlayers; ++p) {
        d.scores[static_cast<size_t>(p)] = (p == winner) ? 1 : -1;
      }
    }
  } else {
    d.terminal = false;
    d.winner = -1;
    d.shared_victory = false;
    d.scores.fill(0);
  }
}

template <int NPlayers, bool Team2v2 = false>
void finalize_turn(SplendorV2Data<NPlayers>& d, int actor) {
  using Cfg = SplendorV2Config<NPlayers>;
  set_stage(d, SplendorV2TurnStage::kNormal);
  d.pending_returns = 0;
  clear_pending_nobles(d);
  clear_pending_buy(d);
  update_terminal<NPlayers, Team2v2>(d, actor);
  d.current_player = (actor + 1) % Cfg::kPlayers;
}

}  // namespace

template <int NPlayers, bool Team2v2>
bool SplendorV2Rules<NPlayers, Team2v2>::is_terminal_data(const SplendorV2Data<NPlayers>& data) {
  return data.terminal;
}

template <int NPlayers, bool Team2v2>
std::vector<ActionId> SplendorV2Rules<NPlayers, Team2v2>::legal_actions_data(
    const SplendorV2Data<NPlayers>& d) {
  std::vector<ActionId> out;
  if (d.terminal) return out;
  const int player = d.current_player;
  const auto& cards = splendor_card_pool();

  if (stage_of(d) == SplendorV2TurnStage::kChoosePayment) {
    if (d.pending_buy_cid >= 0 && d.pending_buy_cid < static_cast<int>(cards.size())) {
      const auto& card = cards[static_cast<size_t>(d.pending_buy_cid)];
      const PaymentBreakdown pb = compute_payment_breakdown(d, player, card);
      if (pb.spare_gold >= 0) {
        out.push_back(Cfg::kPayOffset + 0);
      }
      for (int r = 0; r < kColorCount; ++r) {
        if (pb.spare_gold >= 1 && pb.use_gem[static_cast<size_t>(r)] >= 1) {
          out.push_back(Cfg::kPayOffset + 1 + r);
        }
      }
    }
    if (out.empty()) out.push_back(Cfg::kPassAction);
    return out;
  }

  if (stage_of(d) == SplendorV2TurnStage::kReturnTokens || d.pending_returns > 0) {
    const int k = std::min(3, d.pending_returns);
    if (k == 1) {
      for (int t = 0; t < kTokenTypes; ++t) {
        if (d.player_gems[player][static_cast<size_t>(t)] >= 1) {
          out.push_back(Cfg::kReturn1Offset + t);
        }
      }
    } else if (k == 2) {
      const auto& combos = return_two_combos();
      for (int idx = 0; idx < Cfg::kReturn2Count; ++idx) {
        std::array<int, kTokenTypes> cnt{};
        cnt[static_cast<size_t>(combos[static_cast<size_t>(idx)][0])] += 1;
        cnt[static_cast<size_t>(combos[static_cast<size_t>(idx)][1])] += 1;
        bool ok = true;
        for (int t = 0; t < kTokenTypes; ++t) {
          if (d.player_gems[player][static_cast<size_t>(t)] < cnt[static_cast<size_t>(t)]) {
            ok = false;
            break;
          }
        }
        if (ok) out.push_back(Cfg::kReturn2Offset + idx);
      }
    } else if (k == 3) {
      const auto& combos = return_three_combos();
      for (int idx = 0; idx < Cfg::kReturn3Count; ++idx) {
        std::array<int, kTokenTypes> cnt{};
        cnt[static_cast<size_t>(combos[static_cast<size_t>(idx)][0])] += 1;
        cnt[static_cast<size_t>(combos[static_cast<size_t>(idx)][1])] += 1;
        cnt[static_cast<size_t>(combos[static_cast<size_t>(idx)][2])] += 1;
        bool ok = true;
        for (int t = 0; t < kTokenTypes; ++t) {
          if (d.player_gems[player][static_cast<size_t>(t)] < cnt[static_cast<size_t>(t)]) {
            ok = false;
            break;
          }
        }
        if (ok) out.push_back(Cfg::kReturn3Offset + idx);
      }
    }
    if (out.empty()) out.push_back(Cfg::kPassAction);
    return out;
  }

  if (stage_of(d) == SplendorV2TurnStage::kChooseNoble) {
    for (int slot = 0; slot < Cfg::kChooseNobleCount; ++slot) {
      if (slot < d.nobles_size && pending_noble_slot_enabled(d, slot)) {
        out.push_back(Cfg::kChooseNobleOffset + slot);
      }
    }
    if (out.empty()) out.push_back(Cfg::kPassAction);
    return out;
  }

  for (int tier = 0; tier < 3; ++tier) {
    for (int slot = 0; slot < d.tableau_size[static_cast<size_t>(tier)]; ++slot) {
      const int id = d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)];
      if (id < 0 || id >= static_cast<int>(cards.size())) continue;
      if (can_afford(d, player, cards[static_cast<size_t>(id)])) {
        out.push_back(Cfg::kBuyFaceupOffset + tier * 4 + slot);
      }
    }
  }
  for (int i = 0; i < d.reserved_size[static_cast<size_t>(player)] && i < Cfg::kBuyReservedCount;
       ++i) {
    const int id = d.reserved[static_cast<size_t>(player)][static_cast<size_t>(i)];
    if (id < 0 || id >= static_cast<int>(cards.size())) continue;
    if (can_afford(d, player, cards[static_cast<size_t>(id)])) {
      out.push_back(Cfg::kBuyReservedOffset + i);
    }
  }
  if (d.reserved_size[static_cast<size_t>(player)] < 3) {
    for (int tier = 0; tier < 3; ++tier) {
      for (int slot = 0; slot < d.tableau_size[static_cast<size_t>(tier)] && slot < 4; ++slot) {
        out.push_back(Cfg::kReserveFaceupOffset + tier * 4 + slot);
      }
    }
    for (int tier = 0; tier < 3; ++tier) {
      if (!d.decks[static_cast<size_t>(tier)].empty()) {
        out.push_back(Cfg::kReserveDeckOffset + tier);
      }
    }
  }
  int available_token_colors = 0;
  for (int c = 0; c < kColorCount; ++c) {
    if (d.bank[static_cast<size_t>(c)] > 0) available_token_colors += 1;
  }
  for (int i = 0; i < Cfg::kTakeThreeCount; ++i) {
    const auto& comb = kTakeThreeCombos[static_cast<size_t>(i)];
    if (d.bank[static_cast<size_t>(comb[0])] > 0 && d.bank[static_cast<size_t>(comb[1])] > 0 &&
        d.bank[static_cast<size_t>(comb[2])] > 0) {
      out.push_back(Cfg::kTakeThreeOffset + i);
    }
  }
  if (available_token_colors < 3) {
    for (int i = 0; i < Cfg::kTakeTwoDifferentCount; ++i) {
      const auto& comb = kTakeTwoDifferentCombos[static_cast<size_t>(i)];
      if (d.bank[static_cast<size_t>(comb[0])] > 0 && d.bank[static_cast<size_t>(comb[1])] > 0) {
        out.push_back(Cfg::kTakeTwoDifferentOffset + i);
      }
    }
    for (int i = 0; i < Cfg::kTakeOneCount; ++i) {
      const int c = kTakeOneColors[static_cast<size_t>(i)];
      if (d.bank[static_cast<size_t>(c)] > 0) out.push_back(Cfg::kTakeOneOffset + i);
    }
  }
  for (int c = 0; c < Cfg::kTakeTwoSameCount; ++c) {
    if (d.bank[static_cast<size_t>(c)] >= 4) out.push_back(Cfg::kTakeTwoSameOffset + c);
  }
  if (out.empty()) out.push_back(Cfg::kPassAction);
  return out;
}

template <int NPlayers, bool Team2v2>
SplendorV2Data<NPlayers> SplendorV2Rules<NPlayers, Team2v2>::apply_action_copy(
    const SplendorV2Data<NPlayers>& src, ActionId action, std::mt19937_64& rng) {
  SplendorV2Data<NPlayers> d = src;
  if constexpr (NPlayers == 4 && Team2v2) {
    d.team_2v2 = true;
  }
  if (d.terminal) return d;

  const auto& cards = splendor_card_pool();
  const int player = d.current_player;

  if (stage_of(d) == SplendorV2TurnStage::kChoosePayment) {
    int pay_mode = 0;
    if (action >= Cfg::kPayOffset && action < Cfg::kPayOffset + Cfg::kPayCount) {
      pay_mode = action - Cfg::kPayOffset;
    }
    bool bought_card = false;
    const int src_slot = d.pending_buy_source;
    int cid = d.pending_buy_cid;
    if (src_slot >= 0 && src_slot < 12) {
      const int tier = src_slot / 4;
      const int slot = src_slot % 4;
      if (slot < d.tableau_size[static_cast<size_t>(tier)]) {
        if (cid < 0 || cid >= static_cast<int>(cards.size())) {
          cid = d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)];
        }
        if (cid >= 0 && cid < static_cast<int>(cards.size())) {
          const auto& card = cards[static_cast<size_t>(cid)];
          pay_for_card_with_mode(d, player, card, pay_mode);
          erase_tableau_slot(d, tier, slot);
          d.player_bonuses[player][static_cast<size_t>(card.bonus)] += 1;
          d.player_points[player] += card.points;
          d.player_cards_count[player] += 1;
          bought_card = true;
          draw_tableau(d, tier, rng);
        }
      }
    } else if (src_slot >= 12 && src_slot < 15) {
      const int idx = src_slot - 12;
      if (idx < d.reserved_size[static_cast<size_t>(player)]) {
        if (cid < 0 || cid >= static_cast<int>(cards.size())) {
          cid = d.reserved[static_cast<size_t>(player)][static_cast<size_t>(idx)];
        }
        if (cid >= 0 && cid < static_cast<int>(cards.size())) {
          const auto& card = cards[static_cast<size_t>(cid)];
          pay_for_card_with_mode(d, player, card, pay_mode);
          remove_reserved_at(d, player, idx);
          d.player_bonuses[player][static_cast<size_t>(card.bonus)] += 1;
          d.player_points[player] += card.points;
          d.player_cards_count[player] += 1;
          bought_card = true;
        }
      }
    }
    clear_pending_buy(d);
    set_stage(d, SplendorV2TurnStage::kNormal);
    d.plies += 1;
    update_pending_returns_state(d, player);
    if (d.pending_returns > 0) return d;
    if (bought_card && populate_pending_nobles(d, player)) return d;
    finalize_turn<NPlayers, Team2v2>(d, player);
    return d;
  }

  if (stage_of(d) == SplendorV2TurnStage::kReturnTokens || d.pending_returns > 0) {
    std::array<int, kTokenTypes> cnt{};
    int sum = 0;
    bool valid = false;
    if (action >= Cfg::kReturn1Offset && action < Cfg::kReturn1Offset + Cfg::kReturn1Count) {
      const int t = action - Cfg::kReturn1Offset;
      cnt[static_cast<size_t>(t)] = 1;
      sum = 1;
      valid = true;
    } else if (action >= Cfg::kReturn2Offset && action < Cfg::kReturn2Offset + Cfg::kReturn2Count) {
      const auto& comb = return_two_combos()[static_cast<size_t>(action - Cfg::kReturn2Offset)];
      cnt[static_cast<size_t>(comb[0])] += 1;
      cnt[static_cast<size_t>(comb[1])] += 1;
      sum = 2;
      valid = true;
    } else if (action >= Cfg::kReturn3Offset && action < Cfg::kReturn3Offset + Cfg::kReturn3Count) {
      const auto& comb = return_three_combos()[static_cast<size_t>(action - Cfg::kReturn3Offset)];
      cnt[static_cast<size_t>(comb[0])] += 1;
      cnt[static_cast<size_t>(comb[1])] += 1;
      cnt[static_cast<size_t>(comb[2])] += 1;
      sum = 3;
      valid = true;
    }
    if (valid) {
      const int expected_k = std::min(3, d.pending_returns);
      if (sum != expected_k || sum > d.pending_returns) {
        valid = false;
      } else {
        for (int t = 0; t < kTokenTypes; ++t) {
          if (d.player_gems[player][static_cast<size_t>(t)] < cnt[static_cast<size_t>(t)]) {
            valid = false;
            break;
          }
        }
      }
    }
    if (valid) {
      for (int t = 0; t < kTokenTypes; ++t) {
        if (cnt[static_cast<size_t>(t)] > 0) {
          d.player_gems[player][static_cast<size_t>(t)] -=
              static_cast<std::int8_t>(cnt[static_cast<size_t>(t)]);
          d.bank[static_cast<size_t>(t)] +=
              static_cast<std::int8_t>(cnt[static_cast<size_t>(t)]);
        }
      }
      d.pending_returns -= sum;
    } else {
      const int to_return = std::min(3, std::max(1, d.pending_returns));
      int returned = 0;
      for (int step = 0; step < to_return; ++step) {
        int pick = 0;
        int best = -1;
        for (int c = 0; c < kTokenTypes; ++c) {
          if (d.player_gems[player][static_cast<size_t>(c)] > best) {
            best = d.player_gems[player][static_cast<size_t>(c)];
            pick = c;
          }
        }
        if (best > 0) {
          d.player_gems[player][static_cast<size_t>(pick)] -= 1;
          d.bank[static_cast<size_t>(pick)] += 1;
          d.pending_returns -= 1;
          returned += 1;
        } else {
          break;
        }
      }
      if (returned == 0) {
        d.pending_returns = 0;
      }
    }
    d.plies += 1;
    if (d.pending_returns <= 0) {
      d.pending_returns = 0;
      set_stage(d, SplendorV2TurnStage::kNormal);
      finalize_turn<NPlayers, Team2v2>(d, player);
    }
    return d;
  }

  if (stage_of(d) == SplendorV2TurnStage::kChooseNoble) {
    int chosen_slot = -1;
    if (action >= Cfg::kChooseNobleOffset &&
        action < Cfg::kChooseNobleOffset + Cfg::kChooseNobleCount) {
      const int slot = action - Cfg::kChooseNobleOffset;
      if (pending_noble_slot_enabled(d, slot)) chosen_slot = slot;
    }
    if (chosen_slot < 0 && d.pending_nobles_size > 0) {
      chosen_slot = d.pending_noble_slots[0];
    }
    if (chosen_slot >= 0) {
      claim_noble_at_slot(d, player, chosen_slot);
    } else {
      clear_pending_nobles(d);
    }
    d.plies += 1;
    finalize_turn<NPlayers, Team2v2>(d, player);
    return d;
  }

  // Stage kNormal: buying a card enters Step 2 (kChoosePayment) without paying or flipping yet.
  if (action >= Cfg::kBuyFaceupOffset && action < Cfg::kBuyFaceupOffset + Cfg::kBuyFaceupCount) {
    const int local = action - Cfg::kBuyFaceupOffset;
    const int tier = local / 4;
    const int slot = local % 4;
    if (slot < d.tableau_size[static_cast<size_t>(tier)]) {
      const int cid = d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)];
      if (cid >= 0 && cid < static_cast<int>(cards.size()) &&
          can_afford(d, player, cards[static_cast<size_t>(cid)])) {
        d.pending_buy_source = static_cast<std::int8_t>(local);
        d.pending_buy_cid = static_cast<std::int16_t>(cid);
        set_stage(d, SplendorV2TurnStage::kChoosePayment);
        d.plies += 1;
        return d;
      }
    }
  } else if (action >= Cfg::kBuyReservedOffset &&
             action < Cfg::kBuyReservedOffset + Cfg::kBuyReservedCount) {
    const int idx = action - Cfg::kBuyReservedOffset;
    if (idx < d.reserved_size[static_cast<size_t>(player)]) {
      const int cid = d.reserved[static_cast<size_t>(player)][static_cast<size_t>(idx)];
      if (cid >= 0 && cid < static_cast<int>(cards.size()) &&
          can_afford(d, player, cards[static_cast<size_t>(cid)])) {
        d.reserved_visible[static_cast<size_t>(player)][static_cast<size_t>(idx)] = 1;
        d.pending_buy_source = static_cast<std::int8_t>(12 + idx);
        d.pending_buy_cid = static_cast<std::int16_t>(cid);
        set_stage(d, SplendorV2TurnStage::kChoosePayment);
        d.plies += 1;
        return d;
      }
    }
  } else if (action >= Cfg::kReserveFaceupOffset &&
             action < Cfg::kReserveFaceupOffset + Cfg::kReserveFaceupCount) {
    const int local = action - Cfg::kReserveFaceupOffset;
    const int tier = local / 4;
    const int slot = local % 4;
    if (d.reserved_size[static_cast<size_t>(player)] < 3 &&
        slot < d.tableau_size[static_cast<size_t>(tier)]) {
      const int cid = d.tableau[static_cast<size_t>(tier)][static_cast<size_t>(slot)];
      erase_tableau_slot(d, tier, slot);
      const int idx = d.reserved_size[static_cast<size_t>(player)];
      d.reserved[static_cast<size_t>(player)][static_cast<size_t>(idx)] =
          static_cast<std::int16_t>(cid);
      d.reserved_visible[static_cast<size_t>(player)][static_cast<size_t>(idx)] = 1;
      d.reserved_tier[static_cast<size_t>(player)][static_cast<size_t>(idx)] =
          static_cast<std::int8_t>(tier);
      d.reserved_size[static_cast<size_t>(player)] += 1;
      draw_tableau(d, tier, rng);
      if (d.bank[5] > 0) {
        d.bank[5] -= 1;
        d.player_gems[player][5] += 1;
      }
    }
  } else if (action >= Cfg::kReserveDeckOffset &&
             action < Cfg::kReserveDeckOffset + Cfg::kReserveDeckCount) {
    const int tier = action - Cfg::kReserveDeckOffset;
    if (d.reserved_size[static_cast<size_t>(player)] < 3 &&
        !d.decks[static_cast<size_t>(tier)].empty()) {
      const int cid = draw_random_from_deck(d, tier, rng);
      const int idx = d.reserved_size[static_cast<size_t>(player)];
      d.reserved[static_cast<size_t>(player)][static_cast<size_t>(idx)] =
          static_cast<std::int16_t>(cid);
      d.reserved_visible[static_cast<size_t>(player)][static_cast<size_t>(idx)] = 0;
      d.reserved_tier[static_cast<size_t>(player)][static_cast<size_t>(idx)] =
          static_cast<std::int8_t>(tier);
      d.reserved_size[static_cast<size_t>(player)] += 1;
      if (d.bank[5] > 0) {
        d.bank[5] -= 1;
        d.player_gems[player][5] += 1;
      }
    }
  } else if (action >= Cfg::kTakeThreeOffset &&
             action < Cfg::kTakeThreeOffset + Cfg::kTakeThreeCount) {
    const int idx = action - Cfg::kTakeThreeOffset;
    const auto& comb = kTakeThreeCombos[static_cast<size_t>(idx)];
    if (d.bank[static_cast<size_t>(comb[0])] > 0 && d.bank[static_cast<size_t>(comb[1])] > 0 &&
        d.bank[static_cast<size_t>(comb[2])] > 0) {
      for (int j = 0; j < 3; ++j) {
        const int c = comb[static_cast<size_t>(j)];
        d.bank[static_cast<size_t>(c)] -= 1;
        d.player_gems[player][static_cast<size_t>(c)] += 1;
      }
    }
  } else if (action >= Cfg::kTakeTwoDifferentOffset &&
             action < Cfg::kTakeTwoDifferentOffset + Cfg::kTakeTwoDifferentCount) {
    const int idx = action - Cfg::kTakeTwoDifferentOffset;
    const auto& comb = kTakeTwoDifferentCombos[static_cast<size_t>(idx)];
    if (d.bank[static_cast<size_t>(comb[0])] > 0 && d.bank[static_cast<size_t>(comb[1])] > 0) {
      for (int j = 0; j < 2; ++j) {
        const int c = comb[static_cast<size_t>(j)];
        d.bank[static_cast<size_t>(c)] -= 1;
        d.player_gems[player][static_cast<size_t>(c)] += 1;
      }
    }
  } else if (action >= Cfg::kTakeOneOffset && action < Cfg::kTakeOneOffset + Cfg::kTakeOneCount) {
    const int c = kTakeOneColors[static_cast<size_t>(action - Cfg::kTakeOneOffset)];
    if (d.bank[static_cast<size_t>(c)] > 0) {
      d.bank[static_cast<size_t>(c)] -= 1;
      d.player_gems[player][static_cast<size_t>(c)] += 1;
    }
  } else if (action >= Cfg::kTakeTwoSameOffset &&
             action < Cfg::kTakeTwoSameOffset + Cfg::kTakeTwoSameCount) {
    const int c = action - Cfg::kTakeTwoSameOffset;
    if (d.bank[static_cast<size_t>(c)] >= 4) {
      d.bank[static_cast<size_t>(c)] -= 2;
      d.player_gems[player][static_cast<size_t>(c)] += 2;
    }
  }

  d.plies += 1;
  update_pending_returns_state(d, player);
  if (d.pending_returns > 0) return d;
  finalize_turn<NPlayers, Team2v2>(d, player);
  return d;
}

template <int NPlayers, bool Team2v2>
bool SplendorV2Rules<NPlayers, Team2v2>::validate_action(const IGameState& state, ActionId action) const {
  const auto* s = &checked_cast<SplendorV2State<NPlayers>>(state);
  const auto legal = legal_actions_data(s->persistent.data());
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

template <int NPlayers, bool Team2v2>
std::vector<ActionId> SplendorV2Rules<NPlayers, Team2v2>::legal_actions(const IGameState& state) const {
  const auto* s = &checked_cast<SplendorV2State<NPlayers>>(state);
  return legal_actions_data(s->persistent.data());
}

template <int NPlayers>
static void apply_splendor_v2_viz_transition(
    IGameState& state,
    ActionId action,
    int player,
    SplendorV2TurnStage stage_before,
    int reserved_size_before,
    int pending_buy_source_before,
    const SplendorV2Data<NPlayers>& d_after) {
  using Cfg = SplendorV2Config<NPlayers>;
  if (stage_before == SplendorV2TurnStage::kNormal) {
    if (action >= Cfg::kReserveFaceupOffset &&
        action < Cfg::kReserveFaceupOffset + Cfg::kReserveFaceupCount) {
      if (reserved_size_before < 3) {
        viz::reveal_slot(state, "reserved", {player, reserved_size_before});
      }
    } else if (action >= Cfg::kBuyReservedOffset &&
               action < Cfg::kBuyReservedOffset + Cfg::kBuyReservedCount) {
      const int idx = action - Cfg::kBuyReservedOffset;
      if (idx >= 0 && idx < reserved_size_before) {
        viz::reveal_slot(state, "reserved", {player, idx});
      }
    }
  } else if (stage_before == SplendorV2TurnStage::kChoosePayment &&
             pending_buy_source_before >= 12 && pending_buy_source_before < 15) {
    for (int i = 0; i < 3; ++i) {
      viz::reset_to_base(state, "reserved",
                         SplendorV2State<NPlayers>::schema(),
                         {player, i});
    }
    for (int i = 0; i < d_after.reserved_size[player]; ++i) {
      if (d_after.reserved_visible[player][i] != 0) {
        viz::reveal_slot(state, "reserved", {player, i});
      }
    }
  }
}

template <int NPlayers, bool Team2v2>
void SplendorV2Rules<NPlayers, Team2v2>::do_action_fast_impl(
    IGameState& state, ActionId action, std::mt19937_64& rng) const {
  auto* s = &checked_cast<SplendorV2State<NPlayers>>(state);
  if (validate_action(*s, action)) {
    const auto& d_before = s->persistent.data();
    const int player = d_before.current_player;
    const SplendorV2TurnStage stage_before = stage_of(d_before);
    const int reserved_size_before = d_before.reserved_size[player];
    const int pending_buy_source_before = d_before.pending_buy_source;
    s->persistent = s->persistent.advance(action, rng);
    apply_splendor_v2_viz_transition<NPlayers>(
        state, action, player, stage_before, reserved_size_before,
        pending_buy_source_before, s->persistent.data());
  }
}

template <int NPlayers, bool Team2v2>
UndoToken SplendorV2Rules<NPlayers, Team2v2>::do_action_deterministic_impl(
    IGameState& state, ActionId action) const {
  auto* s = &checked_cast<SplendorV2State<NPlayers>>(state);
  UndoToken t{};
  t.undo_depth = static_cast<std::uint32_t>(s->undo_stack.size());
  SplendorV2UndoFrame<NPlayers> frame;
  frame.persistent = s->persistent;
  frame.viz_snapshot = s->viz_;
  s->undo_stack.push_back(std::move(frame));
  if (validate_action(*s, action)) {
    auto data_copy = s->persistent.data();
    const int player = data_copy.current_player;
    const SplendorV2TurnStage stage_before = stage_of(data_copy);
    const int reserved_size_before = data_copy.reserved_size[player];
    const int pending_buy_source_before = data_copy.pending_buy_source;
    data_copy.forced_draw_override = -2;
    std::mt19937_64 unused_rng(0);
    auto applied = apply_action_copy(data_copy, action, unused_rng);
    applied.forced_draw_override = -1;
    auto node = std::make_shared<SplendorV2PersistentNode<NPlayers>>();
    node->action_from_parent = action;
    node->materialized = std::make_shared<const SplendorV2Data<NPlayers>>(std::move(applied));
    s->persistent = SplendorV2PersistentState<NPlayers>(std::move(node));
    apply_splendor_v2_viz_transition<NPlayers>(
        state, action, player, stage_before, reserved_size_before,
        pending_buy_source_before, s->persistent.data());
  }
  return t;
}

template <int NPlayers, bool Team2v2>
void SplendorV2Rules<NPlayers, Team2v2>::undo_action_impl(
    IGameState& state, const UndoToken& token) const {
  auto* s = &checked_cast<SplendorV2State<NPlayers>>(state);
  if (s->undo_stack.empty()) return;
  auto frame = std::move(s->undo_stack.back());
  s->undo_stack.pop_back();
  s->persistent = std::move(frame.persistent);
  s->viz_ = std::move(frame.viz_snapshot);
  (void)token;
}

template class SplendorV2Rules<2, false>;
template class SplendorV2Rules<3, false>;
template class SplendorV2Rules<4, false>;
template class SplendorV2Rules<4, true>;

}  // namespace board_ai::splendor_v2
