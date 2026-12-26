#include "tm_rules.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline bool is_mars_terraformed(const TMStateData& d) noexcept {
  return d.temp >= kMaxTemp && d.oxy >= kMaxOxy && d.oceans >= kMaxOceans;
}

inline int available_mc_or_heat(const TMStateData& d, int player) noexcept {
  int avail = static_cast<int>(d.res[at(player)][kStdMC]);
  if (d.corp_of[at(player)] == 3) {
    avail += static_cast<int>(d.res[at(player)][kStdHeat]);
  }
  return avail;
}

inline int pay_heat_reserve(const TMState& st) noexcept {
  return (st.has_pending_op() && st.top_op().kind == PendingOpKind::kPlayCard &&
          st.top_op().card_id == 189)
             ? 5
             : 0;
}

bool can_pay_from_min(const TMStateData& d, int player, int min_res, int rem_after,
                      int steel_used, int ti_used, int heat_used,
                      int microbe_used, int reserve_heat = 0) noexcept {
  int avail = static_cast<int>(d.res[at(player)][kStdMC]);
  if (min_res <= 0 && d.pay_allow_steel) {
    avail += (static_cast<int>(d.res[at(player)][kStdSteel]) - steel_used) *
             steel_value(d, player);
  }
  if (min_res <= 1 && d.pay_allow_titanium) {
    avail += (static_cast<int>(d.res[at(player)][kStdTitanium]) - ti_used) *
             titanium_value(d, player);
  }
  if (min_res <= 2 && d.pay_allow_heat) {
    avail += std::max(0, static_cast<int>(d.res[at(player)][kStdHeat]) - reserve_heat) - heat_used;
  }
  if (min_res <= 3 && d.pay_allow_microbe && is_card_in_play(d, player, 211)) {
    avail += (static_cast<int>(d.card_res[211]) - microbe_used) * 2;
  }
  return avail >= rem_after;
}

void clear_payment(TMStateData& d) noexcept {
  d.pay_rem = 0;
  d.pay_min_res = 0;
  d.pay_allow_steel = 0;
  d.pay_allow_titanium = 0;
  d.pay_allow_heat = 0;
  d.pay_allow_microbe = 0;
  d.pay_steel_used = 0;
  d.pay_titanium_used = 0;
  d.pay_heat_used = 0;
  d.pay_microbe_used = 0;
}

bool has_mandatory_first_action(const TMStateData& d, int player) {
  if (d.action_step != 0) return false;
  const int corp = d.corp_of[at(player)];
  if (corp < 0 || corp >= kNumCorporations) return false;
  if (!kCorps[corp].has_first_action || d.corp_active[at(corp)] != 0) return false;
  if (corp == 10) return has_legal_city_hex(d, player, CityPlaceMode::kNormal);
  if (corp == 16) return d.prelude_deck_size > 0;
  if (corp == 17) return d.awards_funded_count < kMaxAwardsFunded;
  return true;
}

bool has_unplayed_prelude(const TMStateData& d, int player) noexcept {
  if (player < 0 || player >= d.num_players) return false;
  for (int i = 0; i < kMaxPreludeHand; ++i) {
    if (d.prelude_hand[at(player)][at(i)] >= 0) return true;
  }
  return false;
}

TMPhase phase_for_op(const PendingOp& op) noexcept {
  switch (op.kind) {
    case PendingOpKind::kPlaceOcean:
    case PendingOpKind::kPlaceGreenery:
    case PendingOpKind::kPlaceCity:
    case PendingOpKind::kPlaceSpecialTile:
    case PendingOpKind::kLandClaim:
      return kPhaseSelectHex;
    case PendingOpKind::kOppDeltaProd:
    case PendingOpKind::kOppDeltaRes:
    case PendingOpKind::kStealRes:
    case PendingOpKind::kFloodingPenalty:
    case PendingOpKind::kCopyBuildingProd:
      return kPhaseSelectPlayer;
    case PendingOpKind::kAddCardRes:
    case PendingOpKind::kRemoveCardRes:
    case PendingOpKind::kBuyOrKeepPeek:
    case PendingOpKind::kValleyTrustPick:
    case PendingOpKind::kPlayPrelude:
      return kPhaseSelectCardRes;
    case PendingOpKind::kDiscardHand:
      return kPhaseDiscardHand;
    case PendingOpKind::kSellPatents:
      return kPhaseSellPatents;
    case PendingOpKind::kChooseBranch:
      if (op.card_id == -1 && op.param0 == 14) return kPhaseSelectLowestProd;
      return kPhaseChooseBranch;
    case PendingOpKind::kViralEnhancersTrigger:
    case PendingOpKind::kOlympusConfTrigger:
      return kPhaseChooseBranch;
    case PendingOpKind::kSelectAmount:
      return kPhaseSelectAmount;
    default:
      return kPhaseMain;
  }
}

void clear_setup_player(TMState& st, int p) {
  auto& d = st.data;
  for (int i = 0; i < kMaxSetupCorps; ++i) {
    d.setup_corps[at(p)][at(i)] = -1;
    tm_viz_reset_to_base(st, "setup_corps", {p, i});
  }
  for (int i = 0; i < kMaxSetupDeal; ++i) {
    d.setup_deal[at(p)][at(i)] = -1;
    d.setup_kept[at(p)][at(i)] = -1;
    tm_viz_reset_to_base(st, "setup_deal", {p, i});
    tm_viz_reset_to_base(st, "setup_kept", {p, i});
  }
  d.setup_corp_choice[at(p)] = -1;
  d.setup_kept_count[at(p)] = 0;
  tm_viz_reset_to_base(st, "setup_corp_choice", {p});
  tm_viz_reset_to_base(st, "setup_kept_count", {p});
  for (int i = 0; i < kMaxPreludeDeal; ++i) {
    d.prelude_deal[at(p)][at(i)] = -1;
    tm_viz_reset_to_base(st, "prelude_deal", {p, i});
  }
}

void finish_setup(TMState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  for (int p = 0; p < d.num_players; ++p) {
    const int corp = d.setup_corp_choice[at(p)];
    d.corp_of[at(p)] = static_cast<std::int8_t>(corp);
    const int kept_n = static_cast<int>(d.setup_kept_count[at(p)]);
    const int card_cost = (corp == 0) ? 0 : 3;
    const int mc = std::max(0, static_cast<int>(kCorps[corp].starting_mc) - kept_n * card_cost);
    d.res[at(p)][kStdMC] = static_cast<std::int16_t>(mc);
    for (int r = 0; r < kNumStdRes; ++r) {
      if (kCorps[corp].starting_prod[at(r)] != 0) {
        add_prod(st, p, r, kCorps[corp].starting_prod[at(r)]);
      }
      if (r != kStdMC && kCorps[corp].starting_res[at(r)] != 0) {
        add_res(st, p, r, kCorps[corp].starting_res[at(r)]);
      }
    }
    for (int t = 0; t < kNumTags; ++t) {
      d.tags[at(p)][at(t)] =
          static_cast<std::int16_t>(d.tags[at(p)][at(t)] + kCorps[corp].tag_counts[at(t)]);
    }
    std::array<bool, kNumProjectCards> is_kept{};
    for (int i = 0; i < kept_n; ++i) {
      const int cid = d.setup_kept[at(p)][at(i)];
      if (cid >= 0 && cid < kNumProjectCards) {
        is_kept[at(cid)] = true;
        add_card_to_hand(st, p, cid);
      }
    }
    for (int i = 0; i < kMaxSetupDeal; ++i) {
      const int cid = d.setup_deal[at(p)][at(i)];
      if (cid >= 0 && cid < kNumProjectCards && !is_kept[at(cid)]) {
        discard_card(st, cid);
      }
    }
    if (corp == 13) {  // Point Luna: Earth tag on corp draws 1 card.
      draw_cards_to_hand(st, p, 1, rng);
    }
    clear_setup_player(st, p);
  }
  for (int p = 0; p < d.num_players; ++p) {
    const int jovian = static_cast<int>(kCorps[d.corp_of[at(p)]].tag_counts[kTagJovian]);
    if (jovian > 0) {
      for (int q = 0; q < d.num_players; ++q) {
        if (d.corp_of[at(q)] == 7) add_prod(st, q, kStdMC, jovian);  // Saturn Systems
      }
    }
  }
  if (d.opt_prelude != 0 && d.opt_beginner_corp == 0 &&
      (has_unplayed_prelude(d, 0) || has_unplayed_prelude(d, 1))) {
    d.phase = kPhasePlayPrelude;
  } else {
    d.phase = kPhaseMain;
  }
  d.current_player = d.first_player;
  d.action_step = 0;
}

void advance_after_buy_cards(TMState& st) {
  auto& d = st.data;
  const int p = d.current_player;
  const int opp = 1 - p;
  if (d.draft_done[at(opp)] == 0) {
    d.current_player = static_cast<std::int8_t>(opp);
    d.phase = kPhaseBuyCards;
  } else {
    d.phase = kPhaseMain;
    d.current_player = d.first_player;
    d.action_step = 0;
  }
}

void enter_buy_cards(TMState& st) {
  auto& d = st.data;
  for (int q = 0; q < d.num_players; ++q) {
    std::array<int, kMaxDraftCards> buf{};
    int n = 0;
    for (int i = 0; i < kMaxDraftCards; ++i) {
      if (d.draft_kept[at(q)][at(i)] >= 0) buf[at(n++)] = d.draft_kept[at(q)][at(i)];
    }
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        if (buf[at(j)] < buf[at(i)]) std::swap(buf[at(i)], buf[at(j)]);
      }
    }
    for (int i = 0; i < kMaxDraftCards; ++i) {
      d.draft_kept[at(q)][at(i)] = (i < n) ? static_cast<std::int16_t>(buf[at(i)]) : -1;
      tm_viz_reset_to_base(st, "draft_kept", {q, i});
      if (i < n) tm_viz_reveal_slot_to(st, "draft_kept", {q, i}, q);
    }
    d.draft_done[at(q)] = (n == 0) ? 1 : 0;
  }
  if (d.draft_done[0] != 0 && d.draft_done[1] != 0) {
    d.phase = kPhaseMain;
    d.current_player = d.first_player;
    d.action_step = 0;
    return;
  }
  d.phase = kPhaseBuyCards;
  d.current_player = (d.draft_done[at(d.first_player)] == 0)
                         ? d.first_player
                         : static_cast<std::int8_t>(1 - d.first_player);
}

void start_research_phase(TMState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  std::array<std::array<int, kMaxDraftCards>, kNumPlayers> dealt{};
  std::array<int, kNumPlayers> cnt{};
  for (int p = 0; p < d.num_players; ++p) {
    for (int i = 0; i < kMaxDraftCards; ++i) {
      const int cid = draw_raw_card(st, rng);
      if (cid < 0) break;
      dealt[at(p)][at(cnt[at(p)]++)] = cid;
    }
    for (int i = 0; i < cnt[at(p)]; ++i) {
      for (int j = i + 1; j < cnt[at(p)]; ++j) {
        if (dealt[at(p)][at(j)] < dealt[at(p)][at(i)]) {
          std::swap(dealt[at(p)][at(i)], dealt[at(p)][at(j)]);
        }
      }
    }
  }
  if (cnt[0] == 0 && cnt[1] == 0) {
    d.phase = kPhaseMain;
    d.current_player = d.first_player;
    d.action_step = 0;
    return;
  }
  for (int q = 0; q < d.num_players; ++q) {
    for (int i = 0; i < kMaxDraftCards; ++i) {
      d.draft_pool[at(q)][at(i)] = -1;
      d.draft_kept[at(q)][at(i)] = -1;
      tm_viz_reset_to_base(st, "draft_pool", {q, i});
      tm_viz_reset_to_base(st, "draft_kept", {q, i});
    }
  }
  if (d.opt_draft != 0 && cnt[0] > 1 && cnt[1] > 1 && cnt[0] == cnt[1]) {
    for (int q = 0; q < d.num_players; ++q) {
      for (int i = 0; i < cnt[at(q)]; ++i) {
        d.draft_pool[at(q)][at(i)] = static_cast<std::int16_t>(dealt[at(q)][at(i)]);
        tm_viz_reveal_slot_to(st, "draft_pool", {q, i}, q);
      }
    }
    d.draft_round = 0;
    d.draft_dir = (d.gen % 2 == 0) ? 1 : -1;
    d.draft_done.fill(0);
    d.phase = kPhaseDraftPick;
    d.current_player = d.first_player;
  } else {
    for (int q = 0; q < d.num_players; ++q) {
      for (int i = 0; i < cnt[at(q)]; ++i) {
        d.draft_kept[at(q)][at(i)] = static_cast<std::int16_t>(dealt[at(q)][at(i)]);
      }
    }
    enter_buy_cards(st);
  }
}

void finish_game(TMState& st) {
  st.data.phase = kPhaseGameOver;
  st.data.game_over = 1;
  st.sync_winner();
}

void advance_last_forest(TMState& st) {
  auto& d = st.data;
  const std::array<int, 2> order{d.current_player, 1 - d.current_player};
  for (int q : order) {
    if (d.last_forest_done[at(q)] != 0) continue;
    const bool can_plant = d.res[at(q)][kStdPlant] >= st.greenery_plant_cost(q) &&
                           has_legal_greenery_hex(d, q, GreeneryPlaceMode::kNormal);
    if (can_plant) {
      d.phase = kPhaseLastForest;
      d.current_player = static_cast<std::int8_t>(q);
      return;
    }
    d.last_forest_done[at(q)] = 1;
  }
  finish_game(st);
}

void on_both_passed(TMState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  for (int p = 0; p < d.num_players; ++p) {
    d.res[at(p)][kStdHeat] =
        static_cast<std::int16_t>(d.res[at(p)][kStdHeat] + d.res[at(p)][kStdEnergy]);
    d.res[at(p)][kStdEnergy] = 0;
    add_res(st, p, kStdMC, static_cast<int>(d.tr[at(p)]) + static_cast<int>(d.prod[at(p)][kStdMC]));
    for (int r = 1; r < kNumStdRes; ++r) {
      if (d.prod[at(p)][at(r)] != 0) {
        add_res(st, p, r, static_cast<int>(d.prod[at(p)][at(r)]));
      }
    }
  }
  if (is_mars_terraformed(d)) {
    d.last_forest_done.fill(0);
    d.current_player = d.first_player;
    advance_last_forest(st);
    return;
  }
  ++d.gen;
  d.first_player = static_cast<std::int8_t>(1 - d.first_player);
  d.action_step = 0;
  d.passed.fill(0);
  d.terraformed_this_gen.fill(0);
  d.indentured_discount.fill(0);
  d.req_leeway_next.fill(0);
  d.active_used.fill(0);
  for (int c = 0; c < kNumCorporations; ++c) {
    if (kCorps[c].has_active_action) d.corp_active[at(c)] = 0;
  }
  start_research_phase(st, rng);
}

void finish_main_action(TMState& st) {
  auto& d = st.data;
  const int p = d.current_player;
  d.phase = kPhaseMain;
  if (d.action_step == 0) {
    d.action_step = 1;
    d.current_player = static_cast<std::int8_t>(p);
  } else {
    d.action_step = 0;
    d.current_player = static_cast<std::int8_t>(d.passed[at(1 - p)] == 0 ? (1 - p) : p);
  }
}

void execute_play_card(TMState& st, int player, int card_id, std::mt19937_64& rng) {
  auto& d = st.data;
  if (card_id < 0 || card_id >= kNumProjectCards) return;
  if (d.hand[at(player)][at(card_id)] != 0) {
    d.hand[at(player)][at(card_id)] = 0;
    --d.hand_count[at(player)];
    tm_viz_reset_to_base(st, "hand", {player, card_id});
  }
  d.played_by[at(card_id)] = static_cast<std::int8_t>(player);
  d.indentured_discount[at(player)] = 0;
  d.req_leeway_next[at(player)] = 0;
  d.free_card_play_flag = 0;
  const auto& card = kCards[card_id];
  if (card.type == TMCardType::kEvent) {
    ++d.event_count[at(player)];
  } else {
    for (int t = 0; t < kNumTags; ++t) {
      if (t == kTagEvent) continue;
      d.tags[at(player)][at(t)] =
          static_cast<std::int16_t>(d.tags[at(player)][at(t)] + card.tag_counts[at(t)]);
    }
  }
  const int base_top = st.data.op_top;
  play_card_effect(st, player, card_id, rng);
  on_card_played_triggers(st, player, card_id, rng);
  // In OSS Priority order: Olympus Conference runs before DrawCards (kBuyOrKeepPeek),
  // which runs before Mars University (kDiscardHand). Keep kDiscardHand below kBuyOrKeepPeek.
  for (int i = base_top; i < st.data.op_top; ++i) {
    if (d.op_kind[at(i)] == static_cast<std::int8_t>(PendingOpKind::kBuyOrKeepPeek)) {
      int j = i + 1;
      while (j < st.data.op_top &&
             d.op_kind[at(j)] == static_cast<std::int8_t>(PendingOpKind::kDiscardHand)) {
        std::swap(d.op_kind[at(j - 1)], d.op_kind[at(j)]);
        std::swap(d.op_player[at(j - 1)], d.op_player[at(j)]);
        std::swap(d.op_card_id[at(j - 1)], d.op_card_id[at(j)]);
        std::swap(d.op_param0[at(j - 1)], d.op_param0[at(j)]);
        std::swap(d.op_param1[at(j - 1)], d.op_param1[at(j)]);
        std::swap(d.op_flags[at(j - 1)], d.op_flags[at(j)]);
        ++j;
      }
      break;
    }
  }
}

bool can_play_prelude(const TMStateData& d, int player, int prelude_id) noexcept {
  if (prelude_id < 0 || prelude_id >= kNumPreludes) return false;
  switch (prelude_id) {
    case 1: {  // P02 Aquifer Turbines: place ocean then pay 3 MC
      if (d.oceans >= kMaxOceans) return can_afford_mc_or_heat(d, player, 3);
      const int avail = available_mc_or_heat(d, player);
      const int mid = (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
      const auto& m = kMaps[at(mid)];
      for (int h : legal_hexes_for_ocean(d, player)) {
        int adj_oceans = 0;
        for (int adj : m[at(h)].neighbors) {
          if (adj >= 0 && is_ocean_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) {
            ++adj_oceans;
          }
        }
        if (avail + 2 * adj_oceans >= 3) return true;
      }
      return false;
    }
    case 5:   // P06 Business Empire: pay 6 MC
      return can_afford_mc_or_heat(d, player, 6);
    case 8:   // P09 Early Settlement
    case 28:  // P29 Self-Sufficient Settlement
      return has_legal_city_hex(d, player, CityPlaceMode::kNormal);
    case 12:  // P13 Galilean Mining: pay 5 MC
    case 14:  // P15 Huge Asteroid: pay 5 MC
      return can_afford_mc_or_heat(d, player, 5);
    default:
      return true;
  }
}

bool has_playable_hand_card(const TMState& st, int player) noexcept {
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (st.data.hand[at(player)][at(c)] != 0 && check_card_req(st.data, player, c) &&
        can_afford_card(st, player, c)) {
      return true;
    }
  }
  return false;
}

void execute_play_prelude(TMState& st, int player, int prelude_id, std::mt19937_64& rng) {
  auto& d = st.data;
  if (player < 0 || player >= d.num_players || prelude_id < 0 || prelude_id >= kNumPreludes) {
    return;
  }
  if (!can_play_prelude(d, player, prelude_id)) {
    add_res(st, player, kStdMC, 15);  // Prelude fizzles -> +15 MC
    return;
  }
  const auto p8 = static_cast<std::int8_t>(player);
  if (prelude_id == 9 || prelude_id == 10) {  // P10 Ecology Experts / P11 Eccentric Sponsor
    d.free_card_play_flag = static_cast<std::int8_t>(prelude_id == 9 ? 1 : 2);
    if (prelude_id == 9) d.prod[at(player)][kStdPlant] += 1;
    const auto saved_cur = d.current_player;
    d.current_player = p8;
    const bool has_card = has_playable_hand_card(st, player);
    d.current_player = saved_cur;
    if (prelude_id == 9) d.prod[at(player)][kStdPlant] -= 1;
    if (!has_card) {
      d.free_card_play_flag = 0;
      add_res(st, player, kStdMC, 15);  // Fizzles -> +15 MC, not in played_preludes
      return;
    }
  }
  if (d.played_prelude_count[at(player)] < kMaxPreludeHand) {
    d.played_preludes[at(player)][at(d.played_prelude_count[at(player)]++)] =
        static_cast<std::int8_t>(prelude_id);
  }
  const auto& pre = kPreludes[prelude_id];
  for (int t = 0; t < kNumTags; ++t) {
    if (t == kTagEvent) continue;
    d.tags[at(player)][at(t)] =
        static_cast<std::int16_t>(d.tags[at(player)][at(t)] + pre.tag_counts[at(t)]);
  }
  for (int r = 0; r < kNumStdRes; ++r) {
    if (pre.delta_prod[at(r)] != 0) add_prod(st, player, r, pre.delta_prod[at(r)]);
    if (pre.delta_res[at(r)] > 0) add_res(st, player, r, pre.delta_res[at(r)]);
  }
  if (pre.delta_tr > 0) gain_tr(st, player, pre.delta_tr);
  if (pre.delta_temp > 0) increase_temp(st, player, pre.delta_temp);
  if (pre.delta_oxy > 0) increase_oxy(st, player, pre.delta_oxy);

  if (prelude_id == 1) {  // P02 Aquifer Turbines: ocean FIRST, then pay 3 MC
    if (d.oceans < kMaxOceans) {
      st.push_op(PendingOp{PendingOpKind::kPlayPrelude, p8, 1, 1, 0, 0});
      const int avail = available_mc_or_heat(d, player);
      st.push_op(PendingOp{PendingOpKind::kPlaceOcean, p8, -1, 0,
                           static_cast<std::int16_t>(avail < 3 ? 3 : 0), 0});
    } else {
      start_payment(st, player, 3, false, false, PendingOp{PendingOpKind::kNone, p8, -1, 0, 0, 0});
    }
  } else {
    for (int i = 0; i < pre.delta_ocean; ++i) {
      st.push_op(PendingOp{PendingOpKind::kPlaceOcean, p8, -1, 0, 0, 0});
    }
  }

  if (prelude_id == 11) {  // P12 Experimental Forest
    reveal_draw_by_tag(st, player, kTagPlant, 2, rng);
    st.push_op(PendingOp{PendingOpKind::kPlaceGreenery, p8, -1,
                         static_cast<std::int16_t>(GreeneryPlaceMode::kNormal), 0, 0});
  } else if (prelude_id == 34) {  // P35 Acquired Space Agency
    reveal_draw_by_tag(st, player, kTagSpace, 2, rng);
  } else if (pre.draw_cards > 0) {
    draw_cards_to_hand(st, player, pre.draw_cards, rng);
  }

  if (prelude_id == 5) {  // P06 Business Empire
    start_payment(st, player, 6, false, false, PendingOp{PendingOpKind::kNone, p8, -1, 0, 0, 0});
  } else if (prelude_id == 12 || prelude_id == 14) {  // P13 / P15
    start_payment(st, player, 5, false, false, PendingOp{PendingOpKind::kNone, p8, -1, 0, 0, 0});
  } else if (prelude_id == 8 || prelude_id == 28) {  // P09 / P29
    st.push_op(PendingOp{PendingOpKind::kPlaceCity, p8, -1,
                         static_cast<std::int16_t>(CityPlaceMode::kNormal), 0, 0});
  } else if (prelude_id == 9 || prelude_id == 10) {  // P10 Ecology Experts / P11 Eccentric Sponsor
    d.free_card_play_flag = static_cast<std::int8_t>(prelude_id == 9 ? 1 : 2);
    const auto saved_cur = d.current_player;
    d.current_player = p8;
    const bool has_card = has_playable_hand_card(st, player);
    d.current_player = saved_cur;
    if (has_card) {
      st.push_op(PendingOp{PendingOpKind::kPlayPrelude, p8, static_cast<std::int16_t>(prelude_id),
                           2, 0, op_flag::kMandatory});
    } else {
      d.free_card_play_flag = 0;
    }
  }
  trigger_on_prelude_played(st, player, prelude_id, rng);
}

void resolve_pending_stack(TMState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  std::vector<ActionId> probe;
  while (st.has_pending_op()) {
    const PendingOp op = st.top_op();
    switch (op.kind) {
      case PendingOpKind::kNone:
        st.pop_op();
        if (op.flags & op_flag::kResearchAfterPay) {
          advance_after_buy_cards(st);
          return;
        }
        break;
      case PendingOpKind::kDeferredGainMC:
        st.pop_op();
        add_res(st, op.player, kStdMC, op.param0);
        break;
      case PendingOpKind::kBonusTemp:
        st.pop_op();
        if (op.param1 == 0) {
          start_payment(st, op.player, op.param0, false, false,
                        PendingOp{PendingOpKind::kBonusTemp, op.player, -1, 0, 1, 0});
          if (d.phase == kPhasePay) return;
        } else {
          increase_temp(st, op.player, 1);
        }
        break;
      case PendingOpKind::kBonusOcean:
        st.pop_op();
        if (op.param1 == 0) {
          start_payment(st, op.player, op.param0, false, false,
                        PendingOp{PendingOpKind::kBonusOcean, op.player, -1, 0, 1, 0});
          if (d.phase == kPhasePay) return;
        } else if (d.oceans < kMaxOceans && has_legal_ocean_hex(d, op.player)) {
          st.push_op(PendingOp{PendingOpKind::kPlaceOcean, op.player, -1, 0, 0, 0});
        }
        break;
      case PendingOpKind::kPlayCard:
        st.pop_op();
        execute_play_card(st, op.player, op.card_id, rng);
        break;
      case PendingOpKind::kPlayPrelude:
        if (op.param0 == 0) {
          st.pop_op();
          execute_play_prelude(st, op.player, op.card_id, rng);
          if (d.phase == kPhasePay) return;
          break;
        }
        if (op.param0 == 1) {  // P02 post-ocean 3 MC payment
          st.pop_op();
          if (can_afford_mc_or_heat(d, op.player, 3)) {
            start_payment(st, op.player, 3, false, false,
                          PendingOp{PendingOpKind::kNone, op.player, -1, 0, 0, 0});
            if (d.phase == kPhasePay) return;
          } else {
            add_res(st, op.player, kStdMC, -3);
          }
          break;
        }
        probe.clear();
        d.current_player = op.player;
        legal_actions_pending(st, op, probe);
        if (probe.empty()) {
          d.free_card_play_flag = 0;
          st.pop_op();
          break;
        }
        d.phase = phase_for_op(op);
        d.current_player = op.player;
        return;
      case PendingOpKind::kActivateCard:
        if (op.kind == PendingOpKind::kActivateCard) {
          st.pop_op();
          if (op.param0 == 0) d.active_used[at(op.card_id)] = 1;
          activate_card(st, op.player, op.card_id, rng);
          if (d.phase == kPhasePay) return;
          break;
        }
        [[fallthrough]];
      case PendingOpKind::kStanProj:
        st.pop_op();
        apply_standard_project_effect(st, op.player, static_cast<ActionId>(op.param0), rng);
        break;
      case PendingOpKind::kFirstActionTharsis:
        st.pop_op();
        st.push_op(PendingOp{PendingOpKind::kPlaceCity, op.player, -1,
                             static_cast<std::int16_t>(CityPlaceMode::kNormal), 0, 0});
        break;
      case PendingOpKind::kFirstActionInventrix:
        st.pop_op();
        draw_cards_to_hand(st, op.player, 3, rng);
        break;
      case PendingOpKind::kPlaceOcean:
      case PendingOpKind::kPlaceGreenery:
      case PendingOpKind::kPlaceCity:
      case PendingOpKind::kPlaceSpecialTile:
      case PendingOpKind::kLandClaim: {
        const int mode = (op.kind == PendingOpKind::kPlaceSpecialTile) ? op.param1 : op.param0;
        if (compute_valid_hex_mask(d, op.player, op.kind, mode) == 0ULL) {
          st.pop_op();
          break;
        }
        d.phase = kPhaseSelectHex;
        d.current_player = op.player;
        return;
      }
      case PendingOpKind::kSellPatents:
        if (d.hand_count[at(op.player)] == 0) {
          st.pop_op();
          break;
        }
        d.phase = kPhaseSellPatents;
        d.current_player = op.player;
        return;
      case PendingOpKind::kDiscardHand:
        if (d.hand_count[at(op.player)] == 0 || op.param0 <= 0) {
          st.pop_op();
          break;
        }
        d.phase = kPhaseDiscardHand;
        d.current_player = op.player;
        return;
      case PendingOpKind::kBuyOrKeepPeek:
        if (op.param1 == 0 && d.draw_peek_count[at(op.player)] == 0) {
          const int draw_cnt = (op.card_id >= 0 && op.card_id < kNumProjectCards)
                                   ? static_cast<int>(kCards[op.card_id].draw_cards)
                                   : 0;
          if (reveal_draw_peek(st, op.player, draw_cnt, rng) <= 0) {
            st.pop_op();
            break;
          }
        }
        [[fallthrough]];
      default:
        probe.clear();
        d.current_player = op.player;
        legal_actions_pending(st, op, probe);
        if (probe.empty()) {
          if (op.kind == PendingOpKind::kPlayPrelude && op.param0 == 2) {
            d.free_card_play_flag = 0;
          }
          st.pop_op();
          break;
        }
        if (op.kind == PendingOpKind::kChooseBranch && op.card_id == -1 && op.param0 == 14 &&
            probe.size() == 1) {
          apply_pending_action(st, op, probe[0], rng);
          break;
        }
        if (op.kind == PendingOpKind::kOppDeltaProd && probe.size() == 1 &&
            probe[0] != kActTargetPlayerBase + op.player) {
          apply_pending_action(st, op, probe[0], rng);
          break;
        }
        if (op.kind == PendingOpKind::kAddCardRes && probe.size() == 1) {
          apply_pending_action(st, op, probe[0], rng);
          break;
        }
        if (op.kind == PendingOpKind::kOlympusConfTrigger && d.card_res[184] == 0) {
          apply_pending_action(st, op, kActBranchBase + 0, rng);
          break;
        }
        if (op.kind == PendingOpKind::kRemoveCardRes && (op.flags & op_flag::kMandatory) &&
            probe.size() == 1) {
          apply_pending_action(st, op, probe[0], rng);
          break;
        }
        d.phase = phase_for_op(op);
        d.current_player = op.player;
        return;
    }
  }
  if (d.passed[0] != 0 && d.passed[1] != 0) {
    advance_last_forest(st);
  } else if (d.action_step == 2) {
    if (has_unplayed_prelude(d, d.current_player)) {
      d.phase = kPhasePlayPrelude;
    } else if (has_unplayed_prelude(d, 1 - d.current_player)) {
      d.phase = kPhasePlayPrelude;
      d.current_player = static_cast<std::int8_t>(1 - d.current_player);
    } else {
      d.phase = kPhaseMain;
      d.current_player = d.first_player;
    }
    d.action_step = 0;
  } else {
    finish_main_action(st);
  }
}

void append_main_actions(const TMState& st, std::vector<ActionId>& out) {
  const auto& d = st.data;
  const int p = d.current_player;
  if (has_mandatory_first_action(d, p)) {
    out.push_back(kActActivateCorpBase + d.corp_of[at(p)]);
    out.push_back(kActPass);
    return;
  }
  out.push_back(kActPass);
  if (d.action_step == 1 && d.passed[at(1 - p)] == 0) {
    out.push_back(kActSkipSecond);
  }
  if (d.res[at(p)][kStdHeat] >= 8) {
    out.push_back(kActHeatToTemp);
  }
  if (d.res[at(p)][kStdPlant] >= st.greenery_plant_cost(p) &&
      has_legal_greenery_hex(d, p, GreeneryPlaceMode::kNormal)) {
    out.push_back(kActPlantToGreenery);
  }
  for (ActionId a = kActStanSellPatents; a <= kActStanCity; ++a) {
    if (can_play_standard_project(d, p, a)) out.push_back(a);
  }
  for (int m = 0; m < kMilestonesCount; ++m) {
    if (can_claim_milestone(d, p, m)) out.push_back(kActMilestoneBase + m);
  }
  for (int aw = 0; aw < kAwardsCount; ++aw) {
    if (can_fund_award(d, p, aw)) out.push_back(kActAwardBase + aw);
  }
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.hand[at(p)][at(c)] != 0 && check_card_req(d, p, c) && can_afford_card(st, p, c)) {
      out.push_back(kActPlayCardBase + c);
    }
  }
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.played_by[at(c)] == p && kCards[c].has_action && d.active_used[at(c)] == 0 &&
        can_activate_card(d, p, c)) {
      out.push_back(kActActivateCardBase + c);
    }
  }
  if (d.corp_of[at(p)] == 12 && d.corp_active[12] == 0 &&
      d.terraformed_this_gen[at(p)] != 0 && can_afford_mc_or_heat(d, p, 3)) {
    out.push_back(kActActivateCorpBase + 12);
  }
  if (d.corp_of[at(p)] == 14 && d.corp_active[14] == 0 && can_afford_mc_or_heat(d, p, 4)) {
    out.push_back(kActActivateCorpBase + 14);
  }
}

void append_pay_actions(const TMState& st, std::vector<ActionId>& out) {
  const auto& d = st.data;
  const int p = d.current_player;
  const int reserve_heat = pay_heat_reserve(st);
  if (d.pay_rem > 0) {
    if (d.pay_min_res <= 0 && d.pay_allow_steel && d.pay_steel_used < d.res[at(p)][kStdSteel]) {
      const int rem2 = std::max(0, static_cast<int>(d.pay_rem) - steel_value(d, p));
      if (can_pay_from_min(d, p, 0, rem2, d.pay_steel_used + 1,
                           d.pay_titanium_used, d.pay_heat_used, d.pay_microbe_used,
                           reserve_heat)) {
        out.push_back(kActPaySteel);
      }
    }
    if (d.pay_min_res <= 1 && d.pay_allow_titanium &&
        d.pay_titanium_used < d.res[at(p)][kStdTitanium]) {
      const int rem2 = std::max(0, static_cast<int>(d.pay_rem) - titanium_value(d, p));
      if (can_pay_from_min(d, p, 1, rem2, d.pay_steel_used,
                           d.pay_titanium_used + 1, d.pay_heat_used, d.pay_microbe_used,
                           reserve_heat)) {
        out.push_back(kActPayTitanium);
      }
    }
    if (d.pay_min_res <= 2 && d.pay_allow_heat &&
        d.pay_heat_used < std::max(0, static_cast<int>(d.res[at(p)][kStdHeat]) - reserve_heat)) {
      const int rem2 = std::max(0, static_cast<int>(d.pay_rem) - 1);
      if (can_pay_from_min(d, p, 2, rem2, d.pay_steel_used,
                           d.pay_titanium_used, d.pay_heat_used + 1, d.pay_microbe_used,
                           reserve_heat)) {
        out.push_back(kActPayHeat);
      }
    }
    if (d.pay_min_res <= 3 && d.pay_allow_microbe &&
        is_card_in_play(d, p, 211) && d.pay_microbe_used < d.card_res[211]) {
      const int rem2 = std::max(0, static_cast<int>(d.pay_rem) - 2);
      if (can_pay_from_min(d, p, 3, rem2, d.pay_steel_used,
                           d.pay_titanium_used, d.pay_heat_used, d.pay_microbe_used + 1,
                           reserve_heat)) {
        out.push_back(kActPayMicrobe);
      }
    }
  }
  if (d.pay_rem <= d.res[at(p)][kStdMC]) {
    out.push_back(kActPayConfirmMC);
  }
}

}  // namespace

std::vector<ActionId> TMRules::legal_actions(const IGameState& state) const {
  const auto& st = checked_cast<TMState>(state);
  std::vector<ActionId> out;
  if (st.is_terminal()) return out;

  const auto& d = st.data;
  const int p = d.current_player;
  switch (d.phase) {
    case kPhaseSetupCorp:
      for (int i = 0; i < kMaxSetupCorps; ++i) {
        if (d.setup_corps[at(p)][at(i)] >= 0) out.push_back(kActCorpBase + d.setup_corps[at(p)][at(i)]);
      }
      break;
    case kPhaseSetupPrelude: {
      int picked_n = 0;
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        if (d.prelude_hand[at(p)][at(i)] >= 0) ++picked_n;
      }
      if (picked_n == 0) {
        for (int i = 0; i < kMaxPreludeDeal; ++i) {
          const int pid = d.prelude_deal[at(p)][at(i)];
          if (pid < 0) continue;
          bool has_larger = false;
          for (int j = 0; j < kMaxPreludeDeal; ++j) {
            if (d.prelude_deal[at(p)][at(j)] > pid) {
              has_larger = true;
              break;
            }
          }
          if (has_larger) out.push_back(kActPreludeBase + pid);
        }
      } else if (picked_n == 1) {
        const int first_pid = d.prelude_hand[at(p)][0];
        for (int i = 0; i < kMaxPreludeDeal; ++i) {
          const int pid = d.prelude_deal[at(p)][at(i)];
          if (pid > first_pid) out.push_back(kActPreludeBase + pid);
        }
      }
      break;
    }
    case kPhasePlayPrelude:
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        if (d.prelude_hand[at(p)][at(i)] >= 0) {
          out.push_back(kActPreludeBase + d.prelude_hand[at(p)][at(i)]);
        }
      }
      break;
    case kPhaseSetupKeep: {
      out.push_back(kActDone);
      const int corp = d.setup_corp_choice[at(p)];
      const int card_cost = (corp == 0) ? 0 : 3;
      const int kept_n = static_cast<int>(d.setup_kept_count[at(p)]);
      const int min_cid = (kept_n > 0) ? (static_cast<int>(d.setup_kept[at(p)][at(kept_n - 1)]) + 1) : 0;
      if (corp >= 0 && corp < kNumCorporations &&
          (kept_n + 1) * card_cost <= static_cast<int>(kCorps[corp].starting_mc)) {
        for (int i = 0; i < kMaxSetupDeal; ++i) {
          const int cid = d.setup_deal[at(p)][at(i)];
          if (cid >= min_cid) out.push_back(kActAcquireCardBase + cid);
        }
      }
      break;
    }
    case kPhaseDraftPick:
      for (int i = 0; i < kMaxDraftCards; ++i) {
        if (d.draft_pool[at(p)][at(i)] >= 0) out.push_back(kActAcquireCardBase + d.draft_pool[at(p)][at(i)]);
      }
      break;
    case kPhaseBuyCards: {
      out.push_back(kActDone);
      int bought_cnt = 0;
      int max_bought = -1;
      for (int i = 0; i < kMaxDraftCards; ++i) {
        const int cid = d.draft_kept[at(p)][at(i)];
        if (cid >= 0 && d.hand[at(p)][at(cid)] != 0) {
          ++bought_cnt;
          max_bought = std::max(max_bought, cid);
        }
      }
      if ((bought_cnt + 1) * 3 <= available_mc_or_heat(d, p)) {
        for (int i = 0; i < kMaxDraftCards; ++i) {
          const int cid = d.draft_kept[at(p)][at(i)];
          if (cid > max_bought && d.hand[at(p)][at(cid)] == 0) out.push_back(kActAcquireCardBase + cid);
        }
      }
      break;
    }
    case kPhaseMain:
      append_main_actions(st, out);
      break;
    case kPhasePay:
      append_pay_actions(st, out);
      break;
    case kPhaseSelectHex: {
      const PendingOp op = st.top_op();
      const int mode = (op.kind == PendingOpKind::kPlaceSpecialTile) ? op.param1 : op.param0;
      std::uint64_t mask = compute_valid_hex_mask(d, op.player, op.kind, mode);
      if (op.kind == PendingOpKind::kPlaceOcean && op.param1 > 0) {
        const int avail = available_mc_or_heat(d, op.player);
        const int mid = (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
        const auto& m = kMaps[at(mid)];
        std::uint64_t filt = 0;
        for (int h = 0; h < kNumPlanetHexes; ++h) {
          if (!((mask >> h) & 1ULL)) continue;
          int adj_oceans = 0;
          for (int adj : m[at(h)].neighbors) {
            if (adj >= 0 && is_ocean_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) {
              ++adj_oceans;
            }
          }
          if (avail + 2 * adj_oceans >= op.param1) filt |= (std::uint64_t{1} << h);
        }
        if (filt != 0) mask = filt;
      }
      for (int h = 0; h < kNumTharsisHexes; ++h) {
        if ((mask >> h) & 1ULL) out.push_back(kActHexBase + h);
      }
      break;
    }
    case kPhaseSellPatents: {
      const PendingOp op = st.top_op();
      if (op.param0 > 0) out.push_back(kActDone);
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.hand[at(op.player)][at(c)] != 0) out.push_back(kActDiscardCardBase + c);
      }
      break;
    }
    case kPhaseDiscardHand: {
      const PendingOp op = st.top_op();
      legal_actions_pending(st, op, out);
      if (out.empty()) {
        if (!(op.flags & op_flag::kMandatory)) out.push_back(kActDone);
        for (int c = 0; c < kNumProjectCards; ++c) {
          if (d.hand[at(op.player)][at(c)] != 0) out.push_back(kActDiscardCardBase + c);
        }
      }
      break;
    }
    case kPhaseChooseBranch:
    case kPhaseSelectPlayer:
    case kPhaseSelectCardRes:
    case kPhaseSelectAmount:
    case kPhaseSelectLowestProd:
      if (st.has_pending_op()) legal_actions_pending(st, st.top_op(), out);
      break;
    case kPhaseLastForest:
      out.push_back(kActPass);
      if (d.res[at(p)][kStdPlant] >= st.greenery_plant_cost(p) &&
          has_legal_greenery_hex(d, p, GreeneryPlaceMode::kNormal)) {
        out.push_back(kActPlantToGreenery);
      }
      break;
    default:
      break;
  }
  return out;
}

bool TMRules::validate_action(const IGameState& state, ActionId action) const {
  if (action < 0 || action >= kNumActions) return false;
  const auto actions = legal_actions(state);
  return std::find(actions.begin(), actions.end(), action) != actions.end();
}

ActionId TMRules::public_action(const IGameState& state_before, ActionId action) const {
  const auto& st = checked_cast<TMState>(state_before);
  switch (st.data.phase) {
    case kPhaseSetupCorp:
    case kPhaseSetupPrelude:
    case kPhaseSetupKeep:
    case kPhaseDraftPick:
    case kPhaseBuyCards:
      if (action == kActDone || action == kActDecline) return action;
      return kActHiddenPick;
    case kPhaseSellPatents:
    case kPhaseDiscardHand:
      if (action == kActDone || action == kActDecline) return action;
      return kActHiddenDiscard;
    case kPhaseSelectCardRes:
      if (st.has_pending_op() && st.top_op().kind == PendingOpKind::kValleyTrustPick) {
        return kActHiddenPick;
      }
      if (action >= kActAcquireCardBase && action < kActPlayCardBase) return kActHiddenPick;
      if (action >= kActDiscardCardBase && action < kActTargetCardBase) return kActHiddenDiscard;
      return action;
    default:
      return action;
  }
}

namespace {

void apply_draft_pick(TMState& st, int p, int cid) {
  auto& d = st.data;
  int rem_n = 0;
  std::array<std::int16_t, kMaxDraftCards> compacted{-1, -1, -1, -1};
  bool removed = false;
  for (int i = 0; i < kMaxDraftCards; ++i) {
    const int x = d.draft_pool[at(p)][at(i)];
    if (x >= 0) {
      if (!removed && x == cid) {
        removed = true;
      } else {
        compacted[at(rem_n++)] = static_cast<std::int16_t>(x);
      }
    }
  }
  d.draft_pool[at(p)] = compacted;
  for (int i = 0; i < kMaxDraftCards; ++i) {
    tm_viz_reset_to_base(st, "draft_pool", {p, i});
    if (compacted[at(i)] >= 0) tm_viz_reveal_slot_to(st, "draft_pool", {p, i}, p);
  }
  for (int i = 0; i < kMaxDraftCards; ++i) {
    if (d.draft_kept[at(p)][at(i)] < 0) {
      d.draft_kept[at(p)][at(i)] = static_cast<std::int16_t>(cid);
      tm_viz_reset_to_base(st, "draft_kept", {p, i});
      tm_viz_reveal_slot_to(st, "draft_kept", {p, i}, p);
      break;
    }
  }
  d.draft_done[at(p)] = 1;
  if (d.draft_done[at(1 - p)] == 0) {
    d.current_player = static_cast<std::int8_t>(1 - p);
    return;
  }
  std::swap(d.draft_pool[0], d.draft_pool[1]);
  int pool_rem = 0;
  for (int i = 0; i < kMaxDraftCards; ++i) {
    if (d.draft_pool[0][at(i)] >= 0) ++pool_rem;
  }
  if (pool_rem > 1) {
    for (int q = 0; q < d.num_players; ++q) {
      for (int i = 0; i < kMaxDraftCards; ++i) {
        tm_viz_reset_to_base(st, "draft_pool", {q, i});
        if (d.draft_pool[at(q)][at(i)] >= 0) tm_viz_reveal_slot_to(st, "draft_pool", {q, i}, q);
      }
    }
    ++d.draft_round;
    d.draft_done.fill(0);
    d.current_player = d.first_player;
    return;
  }
  for (int q = 0; q < d.num_players; ++q) {
    for (int i = 0; i < kMaxDraftCards; ++i) {
      const int last_cid = d.draft_pool[at(q)][at(i)];
      if (last_cid >= 0) {
        for (int k = 0; k < kMaxDraftCards; ++k) {
          if (d.draft_kept[at(q)][at(k)] < 0) {
            d.draft_kept[at(q)][at(k)] = static_cast<std::int16_t>(last_cid);
            break;
          }
        }
      }
      d.draft_pool[at(q)][at(i)] = -1;
      tm_viz_reset_to_base(st, "draft_pool", {q, i});
    }
  }
  enter_buy_cards(st);
}

void apply_main_action(TMState& st, int p, ActionId action, std::mt19937_64& rng) {
  auto& d = st.data;
  if (action == kActPass) {
    d.passed[at(p)] = 1;
    d.action_step = 0;
    d.indentured_discount[at(p)] = 0;
    d.req_leeway_next[at(p)] = 0;
    if (d.passed[at(1 - p)] != 0) {
      on_both_passed(st, rng);
    } else {
      d.current_player = static_cast<std::int8_t>(1 - p);
    }
  } else if (action == kActSkipSecond) {
    d.action_step = 0;
    d.current_player = static_cast<std::int8_t>(1 - p);
  } else if (action == kActHeatToTemp) {
    add_res(st, p, kStdHeat, -8);
    increase_temp(st, p, 1);
    resolve_pending_stack(st, rng);
  } else if (action == kActPlantToGreenery) {
    add_res(st, p, kStdPlant, -st.greenery_plant_cost(p));
    st.push_op(PendingOp{PendingOpKind::kPlaceGreenery, static_cast<std::int8_t>(p), -1,
                         static_cast<std::int16_t>(GreeneryPlaceMode::kNormal), 0, 0});
    resolve_pending_stack(st, rng);
  } else if (action >= kActStanSellPatents && action <= kActStanCity) {
    const int cost = standard_project_cost(d, p, action);
    const PendingOp op{PendingOpKind::kStanProj, static_cast<std::int8_t>(p), -1,
                       static_cast<std::int16_t>(action), 0, 0};
    if (cost > 0) {
      start_payment(st, p, cost, false, false, op);
      if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
    } else {
      st.push_op(op);
      resolve_pending_stack(st, rng);
    }
  } else if (action >= kActMilestoneBase && action < kActAwardBase) {
    const int m = action - kActMilestoneBase;
    const int cost = milestone_cost(d);
    claim_milestone(st, p, m);
    start_payment(st, p, cost, false, false, PendingOp{PendingOpKind::kNone, static_cast<std::int8_t>(p), -1, 0, 0, 0});
    if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
  } else if (action >= kActAwardBase && action < kActBranchBase) {
    const int aw = action - kActAwardBase;
    const int cost = award_cost(d);
    fund_award(st, p, aw);
    start_payment(st, p, cost, false, false, PendingOp{PendingOpKind::kNone, static_cast<std::int8_t>(p), -1, 0, 0, 0});
    if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
  } else if (action >= kActPlayCardBase && action < kActDiscardCardBase) {
    const int cid = action - kActPlayCardBase;
    const int net = std::max(0, static_cast<int>(kCards[cid].cost) - compute_card_discount(d, p, cid));
    const bool allow_microbe = kCards[cid].tag_counts[kTagPlant] > 0 &&
                               is_card_in_play(d, p, 211) && d.card_res[211] > 0;
    const PendingOp op{PendingOpKind::kPlayCard, static_cast<std::int8_t>(p), static_cast<std::int16_t>(cid), 0, 0, 0};
    start_payment(st, p, net, kCards[cid].tag_counts[kTagBuilding] > 0,
                  kCards[cid].tag_counts[kTagSpace] > 0, op, allow_microbe,
                  cid == 189 ? 5 : 0);
    if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
  } else if (action >= kActActivateCardBase && action < kActActivateCorpBase) {
    const int cid = action - kActActivateCardBase;
    d.active_used[at(cid)] = 1;
    activate_card(st, p, cid, rng);
    if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
  } else if (action >= kActActivateCorpBase && action < kNumActions) {
    const int corp = action - kActActivateCorpBase;
    d.corp_active[at(corp)] = 1;
    if (corp == 5) {
      draw_cards_to_hand(st, p, 3, rng);
      finish_main_action(st);
    } else if (corp == 10) {
      st.push_op(PendingOp{PendingOpKind::kPlaceCity, static_cast<std::int8_t>(p), -1,
                           static_cast<std::int16_t>(CityPlaceMode::kNormal), 0, 0});
      resolve_pending_stack(st, rng);
    } else if (corp == 12) {
      add_res(st, p, kStdMC, -3);
      gain_tr(st, p, 1);
      finish_main_action(st);
    } else if (corp == 14) {  // Robinson Industries
      start_payment(st, p, 4, false, false,
                    PendingOp{PendingOpKind::kChooseBranch, static_cast<std::int8_t>(p), -1, 14, 0,
                              op_flag::kMandatory});
      if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
    } else if (corp == 16) {  // Valley Trust
      d.prelude_peek[at(p)].fill(-1);
      int cnt = 0;
      for (int i = 0; i < kMaxPreludePeek && d.prelude_deck_size > 0; ++i) {
        const int idx = --d.prelude_deck_size;
        const int pid = static_cast<int>(d.prelude_deck[at(idx)]);
        d.prelude_deck[at(idx)] = -1;
        tm_viz_reset_to_base(st, "prelude_deck", {idx});
        d.prelude_peek[at(p)][at(cnt)] = static_cast<std::int8_t>(pid);
        tm_viz_reset_to_base(st, "prelude_peek", {p, cnt});
        tm_viz_reveal_slot_to(st, "prelude_peek", {p, cnt}, p);
        ++cnt;
      }
      if (cnt > 0) {
        st.push_op(PendingOp{PendingOpKind::kValleyTrustPick, static_cast<std::int8_t>(p), -1, 0,
                             0, op_flag::kMandatory});
        resolve_pending_stack(st, rng);
      } else {
        finish_main_action(st);
      }
    } else if (corp == 17) {  // Vitor
      if (d.awards_funded_count < kMaxAwardsFunded) {
        st.push_op(PendingOp{PendingOpKind::kChooseBranch, static_cast<std::int8_t>(p), -1, 17, 0,
                             op_flag::kMandatory});
        resolve_pending_stack(st, rng);
      } else {
        finish_main_action(st);
      }
    }
  }
}

void apply_select_hex(TMState& st, ActionId action, std::mt19937_64& rng) {
  const PendingOp op = st.pop_op();
  const int hex_id = action - kActHexBase;
  switch (op.kind) {
    case PendingOpKind::kPlaceOcean:
      place_tile(st, op.player, hex_id, kTileOcean, rng);
      break;
    case PendingOpKind::kPlaceGreenery:
      place_tile(st, op.player, hex_id, kTileGreenery, rng);
      break;
    case PendingOpKind::kPlaceCity:
      place_tile(st, op.player, hex_id,
                 static_cast<CityPlaceMode>(op.param0) == CityPlaceMode::kCapital ? kTileCapital : kTileCity,
                 rng);
      if (op.card_id == 199) {  // #200 Immigrant City: lose production after city placement triggers.
        add_prod(st, op.player, kStdEnergy, -1);
        add_prod(st, op.player, kStdMC, -2);
      }
      break;
    case PendingOpKind::kPlaceSpecialTile:
      place_tile(st, op.player, hex_id, static_cast<TMTileType>(op.param0), rng);
      break;
    case PendingOpKind::kLandClaim:
      st.data.land_claim[at(hex_id)] = op.player;
      break;
    default:
      break;
  }
  if (st.data.phase != kPhasePay) resolve_pending_stack(st, rng);
}

}  // namespace

void TMRules::do_action_fast_impl(IGameState& state, ActionId action,
                                  std::mt19937_64& rng) const {
  auto& st = checked_cast<TMState>(state);
  if (st.is_terminal()) {
    throw std::invalid_argument("TMRules::do_action_fast_impl: game already over");
  }
  auto& d = st.data;
  const int p = d.current_player;
  switch (d.phase) {
    case kPhaseSetupCorp: {
      const int corp = action - kActCorpBase;
      if (corp < 0 || corp >= kNumCorporations) {
        throw std::invalid_argument("TMRules: invalid corp action");
      }
      d.setup_corp_choice[at(p)] = static_cast<std::int8_t>(corp);
      tm_viz_reset_to_base(st, "setup_corp_choice", {p});
      tm_viz_reveal_slot_to(st, "setup_corp_choice", {p}, p);
      d.phase = kPhaseSetupKeep;
      d.pick_min_card = 0;
      d.pick_count = 0;
      break;
    }
    case kPhaseSetupKeep:
      if (action == kActDone) {
        d.pick_min_card = 0;
        d.pick_count = 0;
        if (d.opt_prelude != 0) {
          d.phase = kPhaseSetupPrelude;
        } else {
          d.setup_done[at(p)] = 1;
          if (d.setup_done[at(1 - p)] == 0) {
            d.current_player = static_cast<std::int8_t>(1 - p);
            d.phase = kPhaseSetupCorp;
          } else {
            finish_setup(st, rng);
          }
        }
      } else {
        const int cid = action - kActAcquireCardBase;
        if (cid < 0 || cid >= kNumProjectCards || d.setup_kept_count[at(p)] >= kMaxSetupDeal) {
          throw std::invalid_argument("TMRules: invalid setup keep card");
        }
        const int idx = d.setup_kept_count[at(p)]++;
        d.setup_kept[at(p)][at(idx)] = static_cast<std::int16_t>(cid);
        tm_viz_reset_to_base(st, "setup_kept", {p, idx});
        tm_viz_reveal_slot_to(st, "setup_kept", {p, idx}, p);
      }
      break;
    case kPhaseSetupPrelude: {
      const int pid = action - kActPreludeBase;
      if (pid < 0 || pid >= kNumPreludes) {
        throw std::invalid_argument("TMRules: invalid setup prelude");
      }
      int picked_n = 0;
      while (picked_n < kMaxPreludeHand && d.prelude_hand[at(p)][at(picked_n)] >= 0) {
        ++picked_n;
      }
      if (picked_n >= 2) {
        throw std::invalid_argument("TMRules: prelude hand already full");
      }
      d.prelude_hand[at(p)][at(picked_n)] = static_cast<std::int8_t>(pid);
      tm_viz_reset_to_base(st, "prelude_hand", {p, picked_n});
      tm_viz_reveal_slot_to(st, "prelude_hand", {p, picked_n}, p);
      if (picked_n + 1 >= 2) {
        d.setup_done[at(p)] = 1;
        d.pick_min_card = 0;
        d.pick_count = 0;
        if (d.setup_done[at(1 - p)] == 0) {
          d.current_player = static_cast<std::int8_t>(1 - p);
          d.phase = kPhaseSetupCorp;
        } else {
          finish_setup(st, rng);
        }
      }
      break;
    }
    case kPhasePlayPrelude: {
      const int pid = action - kActPreludeBase;
      std::array<std::int8_t, kMaxPreludeHand> rem{-1, -1, -1};
      int n = 0;
      bool removed = false;
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        const int x = d.prelude_hand[at(p)][at(i)];
        if (x >= 0) {
          if (!removed && x == pid) {
            removed = true;
          } else {
            rem[at(n++)] = static_cast<std::int8_t>(x);
          }
        }
      }
      if (!removed) {
        throw std::invalid_argument("TMRules: prelude not in hand");
      }
      d.prelude_hand[at(p)] = rem;
      for (int i = 0; i < kMaxPreludeHand; ++i) {
        tm_viz_reset_to_base(st, "prelude_hand", {p, i});
        if (rem[at(i)] >= 0) tm_viz_reveal_slot_to(st, "prelude_hand", {p, i}, p);
      }
      d.action_step = 2;
      st.push_op(PendingOp{PendingOpKind::kPlayPrelude, static_cast<std::int8_t>(p),
                           static_cast<std::int16_t>(pid), 0, 0, 0});
      resolve_pending_stack(st, rng);
      break;
    }
    case kPhaseDraftPick: {
      const int cid = action - kActAcquireCardBase;
      if (cid < 0 || cid >= kNumProjectCards) {
        throw std::invalid_argument("TMRules: invalid draft pick card");
      }
      apply_draft_pick(st, p, cid);
      break;
    }
    case kPhaseBuyCards:
      if (action == kActDone) {
        int bought_cnt = 0;
        for (int i = 0; i < kMaxDraftCards; ++i) {
          const int cid = d.draft_kept[at(p)][at(i)];
          if (cid >= 0) {
            if (d.hand[at(p)][at(cid)] != 0) {
              ++bought_cnt;
            } else {
              discard_card(st, cid);
            }
          }
          d.draft_kept[at(p)][at(i)] = -1;
          tm_viz_reset_to_base(st, "draft_kept", {p, i});
        }
        d.draft_done[at(p)] = 1;
        if (bought_cnt > 0) {
          const PendingOp op{PendingOpKind::kNone, static_cast<std::int8_t>(p), -1, 0, 0,
                             op_flag::kResearchAfterPay};
          start_payment(st, p, 3 * bought_cnt, false, false, op);
          if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
        } else {
          advance_after_buy_cards(st);
        }
      } else {
        const int cid = action - kActAcquireCardBase;
        if (cid < 0 || cid >= kNumProjectCards) {
          throw std::invalid_argument("TMRules: invalid buy card");
        }
        add_card_to_hand(st, p, cid);
      }
      break;
    case kPhaseMain:
      apply_main_action(st, p, action, rng);
      break;
    case kPhasePay:
      if (action == kActPaySteel) {
        ++d.pay_steel_used;
        d.pay_min_res = 0;
        d.pay_rem = static_cast<std::int16_t>(std::max(0, static_cast<int>(d.pay_rem) - steel_value(d, p)));
      } else if (action == kActPayTitanium) {
        ++d.pay_titanium_used;
        d.pay_min_res = 1;
        d.pay_rem = static_cast<std::int16_t>(std::max(0, static_cast<int>(d.pay_rem) - titanium_value(d, p)));
      } else if (action == kActPayHeat) {
        ++d.pay_heat_used;
        d.pay_min_res = 2;
        d.pay_rem = static_cast<std::int16_t>(std::max(0, static_cast<int>(d.pay_rem) - 1));
      } else if (action == kActPayMicrobe) {
        ++d.pay_microbe_used;
        d.pay_min_res = 3;
        d.pay_rem = static_cast<std::int16_t>(std::max(0, static_cast<int>(d.pay_rem) - 2));
      } else if (action == kActPayConfirmMC) {
        add_res(st, p, kStdSteel, -d.pay_steel_used);
        add_res(st, p, kStdTitanium, -d.pay_titanium_used);
        add_res(st, p, kStdHeat, -d.pay_heat_used);
        if (d.pay_microbe_used > 0) {
          d.card_res[211] = static_cast<std::int16_t>(
              std::max(0, static_cast<int>(d.card_res[211]) - static_cast<int>(d.pay_microbe_used)));
        }
        add_res(st, p, kStdMC, -d.pay_rem);
        clear_payment(d);
        d.phase = kPhaseMain;
        resolve_pending_stack(st, rng);
      } else {
        throw std::invalid_argument("TMRules: invalid payment action");
      }
      break;
    case kPhaseSelectHex:
      apply_select_hex(st, action, rng);
      break;
    case kPhaseSellPatents: {
      if (action == kActDone) {
        st.pop_op();
      } else {
        const int cid = action - kActDiscardCardBase;
        const int op_player = st.top_op().player;
        discard_from_hand(st, op_player, cid);
        add_res(st, op_player, kStdMC, 1);
        ++d.op_param0[at(d.op_top - 1)];
        if (d.hand_count[at(op_player)] == 0) st.pop_op();
      }
      resolve_pending_stack(st, rng);
      break;
    }
    case kPhaseDiscardHand: {
      const PendingOp op = st.top_op();
      if (!apply_pending_action(st, op, action, rng)) {
        st.pop_op();
        if (action != kActDone && action != kActDecline) {
          const int cid = action - kActDiscardCardBase;
          discard_from_hand(st, op.player, cid);
          if (op.param1 > 0) draw_cards_to_hand(st, op.player, op.param1, rng);
        }
      }
      resolve_pending_stack(st, rng);
      break;
    }
    case kPhaseChooseBranch:
    case kPhaseSelectPlayer:
    case kPhaseSelectCardRes:
    case kPhaseSelectAmount:
    case kPhaseSelectLowestProd: {
      const PendingOp op = st.top_op();
      if (!apply_pending_action(st, op, action, rng)) st.pop_op();
      if (d.phase != kPhasePay) resolve_pending_stack(st, rng);
      break;
    }
    case kPhaseLastForest:
      if (action == kActPass) {
        d.last_forest_done[at(p)] = 1;
        d.current_player = static_cast<std::int8_t>(1 - p);
        advance_last_forest(st);
      } else if (action == kActPlantToGreenery) {
        add_res(st, p, kStdPlant, -st.greenery_plant_cost(p));
        st.push_op(PendingOp{PendingOpKind::kPlaceGreenery, static_cast<std::int8_t>(p), -1,
                             static_cast<std::int16_t>(GreeneryPlaceMode::kNormal), 0,
                             op_flag::kLastForest});
        resolve_pending_stack(st, rng);
      } else {
        throw std::invalid_argument("TMRules: invalid last forest action");
      }
      break;
    default:
      throw std::invalid_argument("TMRules: invalid phase");
  }
}

UndoToken TMRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  std::mt19937_64 det_rng(0x544D3250ULL);
  do_action_fast_impl(state, action, det_rng);
  return UndoToken{};
}

void TMRules::undo_action_impl(IGameState& /*state*/, const UndoToken& /*token*/) const {
  throw std::logic_error("TMRules::undo_action_impl is not supported; use clone_state()");
}

}  // namespace board_ai::terraformingmars
