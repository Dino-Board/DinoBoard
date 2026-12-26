#include "brasslancashire_rules.h"

#include <algorithm>

namespace board_ai::brasslancashire {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline std::uint32_t link_ends_mask(int link_idx) {
  return (1u << kLinks[at(link_idx)].a) | (1u << kLinks[at(link_idx)].b);
}

}  // namespace

template <int NPlayers>
std::array<std::int8_t, kNumLocations> distances_from(const BrassLancashireData<NPlayers>& d,
                                                      std::uint32_t origins_mask,
                                                      int extra_link,
                                                      int extra_link2) {
  std::array<std::int8_t, kNumLocations> dist{};
  dist.fill(-1);
  std::array<int, kNumLocations> queue{};
  int head = 0;
  int tail = 0;
  for (int loc = 0; loc < kNumLocations; ++loc) {
    if ((origins_mask & (1u << loc)) != 0) {
      dist[at(loc)] = 0;
      queue[at(tail++)] = loc;
    }
  }
  while (head < tail) {
    const int u = queue[at(head++)];
    const std::int8_t next_d = static_cast<std::int8_t>(dist[at(u)] + 1);
    for (int i = 0; i < kNumLinks; ++i) {
      if (d.link_owner[at(i)] < 0 && i != extra_link && i != extra_link2) continue;
      const auto& lk = kLinks[at(i)];
      int v = -1;
      if (lk.a == u) v = lk.b;
      else if (lk.b == u) v = lk.a;
      if (v >= 0 && dist[at(v)] < 0) {
        dist[at(v)] = next_d;
        queue[at(tail++)] = v;
      }
    }
    if (d.virtual_link_enabled) {
      int v = -1;
      if (u == kLocLiverpool) v = kLocBirkenhead;
      else if (u == kLocBirkenhead) v = kLocLiverpool;
      if (v >= 0 && dist[at(v)] < 0) {
        dist[at(v)] = next_d;
        queue[at(tail++)] = v;
      }
    }
  }
  return dist;
}

template <int NPlayers>
std::uint32_t connected_mask(const BrassLancashireData<NPlayers>& d,
                             std::uint32_t origins_mask,
                             int extra_link,
                             int extra_link2) {
  const auto dist = distances_from(d, origins_mask, extra_link, extra_link2);
  std::uint32_t mask = 0;
  for (int loc = 0; loc < kNumLocations; ++loc) {
    if (dist[at(loc)] >= 0) mask |= (1u << loc);
  }
  return mask;
}

template <int NPlayers>
bool is_trade_location(const BrassLancashireData<NPlayers>& d, int loc) {
  if (loc < 0 || loc >= kNumLocations) return false;
  if ((kExternalTradeLocsMask & (1u << loc)) != 0) return true;
  if (!is_city_loc(loc)) return false;
  const auto& lspec = kLocations[at(loc)];
  for (int s = lspec.slot_start; s < lspec.slot_start + lspec.slot_count; ++s) {
    if (d.slot_industry[at(s)] == kIndPort) return true;
  }
  return false;
}

template <int NPlayers>
bool is_trade_connected(const BrassLancashireData<NPlayers>& d,
                        std::uint32_t origins_mask,
                        int extra_link,
                        int extra_link2) {
  const std::uint32_t reach = connected_mask(d, origins_mask, extra_link, extra_link2);
  for (int loc = 0; loc < kNumLocations; ++loc) {
    if ((reach & (1u << loc)) != 0 && is_trade_location(d, loc)) return true;
  }
  return false;
}

template <int NPlayers>
std::uint32_t player_network_mask(const BrassLancashireData<NPlayers>& d, int p) {
  std::uint32_t mask = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] == p) mask |= (1u << kBoardSlots[at(s)].city);
  }
  for (int l = 0; l < kNumLinks; ++l) {
    if (d.link_owner[at(l)] == p) mask |= link_ends_mask(l);
  }
  return mask;
}

template <int NPlayers>
int link_icons_at(const BrassLancashireData<NPlayers>& d, int loc, bool include_unflipped) {
  if (loc < 0 || loc >= kNumLocations) return 0;
  if (is_external_loc(loc)) return kLocations[at(loc)].printed_link_vp;
  const auto& lspec = kLocations[at(loc)];
  int icons = 0;
  for (int s = lspec.slot_start; s < lspec.slot_start + lspec.slot_count; ++s) {
    if (d.slot_owner[at(s)] >= 0 && (include_unflipped || d.slot_flipped[at(s)] != 0)) {
      icons += tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).link_dots;
    }
  }
  return icons;
}

template <int NPlayers>
bool loans_allowed(const BrassLancashireData<NPlayers>& d) {
  if (d.era == kEraCanal) return true;
  return d.deck_at_round_start >= BrassLancashireConfig<NPlayers>::kRailRothschildCount;
}

template <int NPlayers>
int cubes_everywhere(const BrassLancashireData<NPlayers>& d, int ind) {
  int total = (ind == kIndCoalMine) ? d.coal_market : d.iron_market;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_industry[at(s)] == ind) total += d.slot_cubes[at(s)];
  }
  return total;
}

template <int NPlayers>
std::uint64_t closest_coal_mines_mask(const BrassLancashireData<NPlayers>& d,
                                      std::uint32_t origins_mask,
                                      int extra_link,
                                      int extra_link2) {
  const auto dist = distances_from(d, origins_mask, extra_link, extra_link2);
  int best = 127;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_industry[at(s)] == kIndCoalMine && d.slot_flipped[at(s)] == 0 && d.slot_cubes[at(s)] > 0) {
      const int dv = dist[at(kBoardSlots[at(s)].city)];
      if (dv >= 0 && dv < best) best = dv;
    }
  }
  if (best == 127) return 0;
  std::uint64_t mask = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_industry[at(s)] == kIndCoalMine && d.slot_flipped[at(s)] == 0 && d.slot_cubes[at(s)] > 0) {
      if (dist[at(kBoardSlots[at(s)].city)] == best) mask |= (1ULL << s);
    }
  }
  return mask;
}

template <int NPlayers>
std::uint64_t available_iron_works_mask(const BrassLancashireData<NPlayers>& d) {
  std::uint64_t mask = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_industry[at(s)] == kIndIronWorks && d.slot_flipped[at(s)] == 0 && d.slot_cubes[at(s)] > 0) {
      mask |= (1ULL << s);
    }
  }
  return mask;
}

template <int NPlayers>
int min_coal_cost(const BrassLancashireData<NPlayers>& d,
                  std::uint32_t origins_mask,
                  int need,
                  int extra_link,
                  int extra_link2) {
  if (need <= 0) return 0;
  const auto dist = distances_from(d, origins_mask, extra_link, extra_link2);
  int board_coal = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_industry[at(s)] == kIndCoalMine && d.slot_flipped[at(s)] == 0 && d.slot_cubes[at(s)] > 0) {
      if (dist[at(kBoardSlots[at(s)].city)] >= 0) board_coal += d.slot_cubes[at(s)];
    }
  }
  if (board_coal >= need) return 0;
  bool has_trade = false;
  for (int loc = 0; loc < kNumLocations; ++loc) {
    if (dist[at(loc)] >= 0 && is_trade_location(d, loc)) {
      has_trade = true;
      break;
    }
  }
  if (!has_trade) return -1;
  const int missing = need - board_coal;
  return market_buy_cost(d.coal_market, missing, kCoalMarketCap, kCoalMarketPrices, kCoalEmptyPrice);
}

template <int NPlayers>
int min_iron_cost(const BrassLancashireData<NPlayers>& d, int need) {
  if (need <= 0) return 0;
  int board_iron = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_industry[at(s)] == kIndIronWorks && d.slot_flipped[at(s)] == 0 && d.slot_cubes[at(s)] > 0) {
      board_iron += d.slot_cubes[at(s)];
    }
  }
  if (board_iron >= need) return 0;
  return market_buy_cost(d.iron_market, need - board_iron, kIronMarketCap, kIronMarketPrices, kIronEmptyPrice);
}

template <int NPlayers>
int canonical_empty_slot_for(const BrassLancashireData<NPlayers>& d, int city, int ind) {
  if (!is_city_loc(city) || ind < 0 || ind >= kNumIndustries) return -1;
  const auto& lspec = kLocations[at(city)];
  const std::uint8_t bit = ind_bit(ind);
  for (int pass = 0; pass < 2; ++pass) {
    for (int s = lspec.slot_start; s < lspec.slot_start + lspec.slot_count; ++s) {
      if (d.slot_owner[at(s)] >= 0) continue;
      if ((kBoardSlots[at(s)].allowed_mask & bit) == 0) continue;
      if (pass == 0 && !kBoardSlots[at(s)].is_single) continue;
      return s;
    }
  }
  return -1;
}

template <int NPlayers>
int build_cost_total(const BrassLancashireData<NPlayers>& d, int p, int slot, int ind) {
  if (slot < 0 || slot >= kNumBoardSlots || ind < 0 || ind >= kNumIndustries) return -1;
  const int lv = d.lowest_level(p, ind);
  if (lv < 0) return -1;
  const TileSpec& sp = tile_spec(ind, lv);
  if (!tile_buildable_in(sp, d.era)) return -1;
  const int coal = min_coal_cost(d, 1u << kBoardSlots[at(slot)].city, sp.coal_req);
  if (coal < 0) return -1;
  const int iron = min_iron_cost(d, sp.iron_req);
  return sp.cost + coal + iron;
}

template <int NPlayers>
bool can_build_slot_ind(const BrassLancashireData<NPlayers>& d,
                        int p,
                        int card_type,
                        int slot,
                        int ind,
                        bool is_double,
                        bool card_already_discarded) {
  if (slot < 0 || slot >= kNumBoardSlots || ind < 0 || ind >= kNumIndustries) return false;
  const auto& bspec = kBoardSlots[at(slot)];
  if ((bspec.allowed_mask & ind_bit(ind)) == 0) return false;
  const int lv = d.lowest_level(p, ind);
  if (lv < 0 || !tile_buildable_in(tile_spec(ind, lv), d.era)) return false;

  const std::uint32_t net = player_network_mask(d, p);
  if (!is_double) {
    if (card_type < 0 || card_type >= kNumCardTypes) return false;
    if (!card_already_discarded && d.count_card_type_in_hand(p, card_type) <= 0) return false;
    if (is_location_card_type(card_type)) {
      if (card_type_city(card_type) != bspec.city) return false;
    } else if (is_industry_card_type(card_type)) {
      if (card_type_industry(card_type) != ind) return false;
      if (net != 0 && (net & (1u << bspec.city)) == 0) return false;
    } else {
      return false;
    }
  }

  bool already_here = false;
  if (d.era == kEraCanal) {
    const auto& lspec = kLocations[at(bspec.city)];
    for (int s2 = lspec.slot_start; s2 < lspec.slot_start + lspec.slot_count; ++s2) {
      if (d.slot_owner[at(s2)] == p) {
        already_here = true;
        break;
      }
    }
  }
  if (d.slot_owner[at(slot)] < 0) {
    if (already_here) return false;
    if (canonical_empty_slot_for(d, bspec.city, ind) != slot) return false;
  } else {
    if (d.slot_industry[at(slot)] != ind || d.slot_level[at(slot)] >= lv) return false;
    if (d.slot_owner[at(slot)] != p) {
      if (!is_resource_industry(ind) || cubes_everywhere(d, ind) != 0 || already_here) return false;
    }
  }
  const int cost = build_cost_total(d, p, slot, ind);
  return cost >= 0 && cost <= d.money[at(p)];
}

template <int NPlayers>
bool can_build_with_card(const BrassLancashireData<NPlayers>& d,
                         int p,
                         int card_type,
                         bool card_already_discarded) {
  if (card_type < 0 || card_type >= kNumCardTypes) return false;
  if (!card_already_discarded && d.count_card_type_in_hand(p, card_type) <= 0) return false;
  if (is_location_card_type(card_type)) {
    const auto& lspec = kLocations[at(card_type_city(card_type))];
    for (int s = lspec.slot_start; s < lspec.slot_start + lspec.slot_count; ++s) {
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (can_build_slot_ind(d, p, card_type, s, ind, false, true)) return true;
      }
    }
    return false;
  }
  const int ind = card_type_industry(card_type);
  if (ind < 0) return false;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (can_build_slot_ind(d, p, card_type, s, ind, false, true)) return true;
  }
  return false;
}

template <int NPlayers>
bool can_double_build(const BrassLancashireData<NPlayers>& d, int p) {
  if (d.actions_left != 2 || d.hand_size[at(p)] < 2) return false;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      if (can_build_slot_ind(d, p, -1, s, ind, true, true)) return true;
    }
  }
  return false;
}

template <int NPlayers>
std::uint64_t buildable_links_mask(const BrassLancashireData<NPlayers>& d, int p) {
  if (d.links_left[at(p)] <= 0) return 0;
  const std::uint32_t net = player_network_mask(d, p);
  if (net == 0) return 0;
  std::uint64_t mask = 0;
  if (d.era == kEraCanal) {
    if (d.money[at(p)] < kCanalLinkCost) return 0;
    for (int i = 0; i < kNumLinks; ++i) {
      if (kLinks[at(i)].canal && d.link_owner[at(i)] < 0 && (link_ends_mask(i) & net) != 0) {
        mask |= (1ULL << i);
      }
    }
    return mask;
  }
  if (d.money[at(p)] < kRailLinkCost) return 0;
  for (int i = 0; i < kNumLinks; ++i) {
    if (!kLinks[at(i)].rail || d.link_owner[at(i)] >= 0) continue;
    const std::uint32_t ends = link_ends_mask(i);
    if ((ends & net) == 0) continue;
    const int coal = min_coal_cost(d, ends, 1, i);
    if (coal >= 0 && kRailLinkCost + coal <= d.money[at(p)]) mask |= (1ULL << i);
  }
  return mask;
}

template <int NPlayers>
std::uint64_t buildable_second_rail_links_mask(const BrassLancashireData<NPlayers>& d, int p) {
  if (d.era != kEraRail || d.links_left[at(p)] <= 0 || d.money[at(p)] < kRailSecondLinkExtraCost) return 0;
  const std::uint32_t net = player_network_mask(d, p);
  if (net == 0) return 0;
  std::uint64_t mask = 0;
  for (int i = 0; i < kNumLinks; ++i) {
    if (!kLinks[at(i)].rail || d.link_owner[at(i)] >= 0) continue;
    const std::uint32_t ends = link_ends_mask(i);
    if ((ends & net) == 0) continue;
    const int coal = min_coal_cost(d, ends, 1, i);
    if (coal >= 0 && kRailSecondLinkExtraCost + coal <= d.money[at(p)]) mask |= (1ULL << i);
  }
  return mask;
}

template <int NPlayers>
bool can_develop_any(const BrassLancashireData<NPlayers>& d, int p) {
  if (min_iron_cost(d, 1) > d.money[at(p)]) return false;
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    if (d.lowest_level(p, ind) >= 0) return true;
  }
  return false;
}

template <int NPlayers>
bool can_sell_mill_to_port(const BrassLancashireData<NPlayers>& d, int p, int mill_slot, int port_slot) {
  if (mill_slot < 0 || mill_slot >= kNumBoardSlots || port_slot < 0 || port_slot >= kNumBoardSlots) return false;
  if (d.slot_owner[at(mill_slot)] != p || d.slot_industry[at(mill_slot)] != kIndCottonMill ||
      d.slot_flipped[at(mill_slot)] != 0) {
    return false;
  }
  if (d.slot_owner[at(port_slot)] < 0 || d.slot_industry[at(port_slot)] != kIndPort ||
      d.slot_flipped[at(port_slot)] != 0) {
    return false;
  }
  const std::uint32_t reach = connected_mask(d, 1u << kBoardSlots[at(mill_slot)].city);
  return (reach & (1u << kBoardSlots[at(port_slot)].city)) != 0;
}

template <int NPlayers>
bool can_sell_mill_to_dcm(const BrassLancashireData<NPlayers>& d, int p, int mill_slot) {
  if (mill_slot < 0 || mill_slot >= kNumBoardSlots) return false;
  if (d.slot_owner[at(mill_slot)] != p || d.slot_industry[at(mill_slot)] != kIndCottonMill ||
      d.slot_flipped[at(mill_slot)] != 0) {
    return false;
  }
  if (d.distant_market_pos >= kDcmClosedPos || d.distant_deck_size <= 0) return false;
  return is_trade_connected(d, 1u << kBoardSlots[at(mill_slot)].city);
}

template <int NPlayers>
bool can_sell_mill(const BrassLancashireData<NPlayers>& d, int p, int mill_slot) {
  if (can_sell_mill_to_dcm(d, p, mill_slot)) return true;
  for (int port = 0; port < kNumBoardSlots; ++port) {
    if (d.slot_industry[at(port)] == kIndPort && d.slot_flipped[at(port)] == 0) {
      if (can_sell_mill_to_port(d, p, mill_slot, port)) return true;
    }
  }
  return false;
}

template <int NPlayers>
bool can_sell_any(const BrassLancashireData<NPlayers>& d, int p) {
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (can_sell_mill(d, p, s)) return true;
  }
  return false;
}

template <int NPlayers>
void BrassLancashireRules<NPlayers>::legal_actions_into(const IGameState& state,
                                                      std::vector<ActionId>* out_actions) const {
  out_actions->clear();
  const auto& st = checked_cast<const BrassLancashireState<NPlayers>>(state);
  const auto& d = st.data;
  if (d.game_over) return;
  const int p = d.current_player;
  if (p < 0 || p >= NPlayers) return;

  switch (d.phase) {
    case kPhaseChooseAction: {
      if (d.hand_size[at(p)] <= 0) return;
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (can_build_with_card(d, p, ct, false)) {
          out_actions->push_back(kActBuild);
          break;
        }
      }
      if (can_double_build(d, p)) out_actions->push_back(kActDoubleBuild);
      if (buildable_links_mask(d, p) != 0) out_actions->push_back(kActNetwork);
      if (can_develop_any(d, p)) out_actions->push_back(kActDevelop);
      if (can_sell_any(d, p)) out_actions->push_back(kActSell);
      if (loans_allowed(d)) {
        const int inc_lv = income_level(d.income_space[at(p)]);
        for (int act = kActLoan10; act <= kActLoan30; ++act) {
          if (inc_lv - loan_action_levels(act) >= kMinIncomeLevel) {
            out_actions->push_back(act);
          }
        }
      }
      out_actions->push_back(kActPass);
      break;
    }
    case kPhaseBuildPickCard: {
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (can_build_with_card(d, p, ct, false)) out_actions->push_back(kActCardBase + ct);
      }
      break;
    }
    case kPhaseDoubleBuildPickCard1: {
      if (!can_double_build(d, p)) break;
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (d.count_card_type_in_hand(p, ct) > 0) out_actions->push_back(kActCardBase + ct);
      }
      break;
    }
    case kPhaseDoubleBuildPickCard2: {
      if (d.actions_left != 2 || d.hand_size[at(p)] < 1) break;
      bool any_target = false;
      for (int s = 0; s < kNumBoardSlots && !any_target; ++s) {
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          if (can_build_slot_ind(d, p, -1, s, ind, true, true)) {
            any_target = true;
            break;
          }
        }
      }
      if (!any_target) break;
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (d.count_card_type_in_hand(p, ct) > 0) out_actions->push_back(kActCardBase + ct);
      }
      break;
    }
    case kPhaseBuildPickSlot: {
      const bool is_double = (d.pending_action == kActDoubleBuild);
      for (int s = 0; s < kNumBoardSlots; ++s) {
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          if (can_build_slot_ind(d, p, d.pending_card1, s, ind, is_double, true)) {
            out_actions->push_back(kActSlotBase + s);
            break;
          }
        }
      }
      break;
    }
    case kPhaseBuildPickIndustry: {
      const bool is_double = (d.pending_action == kActDoubleBuild);
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (can_build_slot_ind(d, p, d.pending_card1, d.pending_slot, ind, is_double, true)) {
          out_actions->push_back(kActIndBase + ind);
        }
      }
      break;
    }
    case kPhaseDiscardFuelCard: {
      for (int ct = 0; ct < kNumCardTypes; ++ct) {
        if (d.count_card_type_in_hand(p, ct) > 0) out_actions->push_back(kActCardBase + ct);
      }
      break;
    }
    case kPhaseNetworkPickLink1: {
      const std::uint64_t mask = buildable_links_mask(d, p);
      for (int i = 0; i < kNumLinks; ++i) {
        if ((mask & (1ULL << i)) != 0) out_actions->push_back(kActLinkBase + i);
      }
      break;
    }
    case kPhaseNetworkPickLink2: {
      out_actions->push_back(kActFinishSubAction);
      const std::uint64_t mask = buildable_second_rail_links_mask(d, p);
      for (int i = 0; i < kNumLinks; ++i) {
        if ((mask & (1ULL << i)) != 0) out_actions->push_back(kActLinkBase + i);
      }
      break;
    }
    case kPhaseDevelopPick1: {
      if (min_iron_cost(d, 1) > d.money[at(p)]) break;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (d.lowest_level(p, ind) >= 0) out_actions->push_back(kActIndBase + ind);
      }
      break;
    }
    case kPhaseDevelopPick2: {
      out_actions->push_back(kActFinishSubAction);
      if (min_iron_cost(d, 1) > d.money[at(p)]) break;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if (d.lowest_level(p, ind) >= 0) out_actions->push_back(kActIndBase + ind);
      }
      break;
    }
    case kPhaseSellPickMill: {
      if (d.pending_sell_count > 0) out_actions->push_back(kActFinishSubAction);
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (can_sell_mill(d, p, s)) out_actions->push_back(kActSlotBase + s);
      }
      break;
    }
    case kPhaseSellPickTarget: {
      if (can_sell_mill_to_dcm(d, p, d.pending_slot)) {
        out_actions->push_back(kActSellToDistantMarket);
      }
      for (int port = 0; port < kNumBoardSlots; ++port) {
        if (can_sell_mill_to_port(d, p, d.pending_slot, port)) {
          out_actions->push_back(kActSlotBase + port);
        }
      }
      break;
    }
    case kPhasePickCoalSource: {
      std::uint32_t origins = 0;
      int extra_link = -1;
      if (d.resume_kind == kResumeBuild && d.pending_slot >= 0 && d.pending_slot < kNumBoardSlots) {
        origins = 1u << kBoardSlots[at(d.pending_slot)].city;
      } else if (d.resume_kind == kResumeNetworkLink1 && d.pending_link1 >= 0 && d.pending_link1 < kNumLinks) {
        origins = link_ends_mask(d.pending_link1);
        extra_link = d.pending_link1;
      } else if (d.resume_kind == kResumeNetworkLink2 && d.pending_link2 >= 0 && d.pending_link2 < kNumLinks) {
        origins = link_ends_mask(d.pending_link2);
        extra_link = d.pending_link2;
      }
      if (origins == 0) break;
      const std::uint64_t mask = closest_coal_mines_mask(d, origins, extra_link);
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if ((mask & (1ULL << s)) != 0) out_actions->push_back(kActSlotBase + s);
      }
      break;
    }
    case kPhasePickIronSource: {
      const std::uint64_t mask = available_iron_works_mask(d);
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if ((mask & (1ULL << s)) != 0) out_actions->push_back(kActSlotBase + s);
      }
      break;
    }
    case kPhaseShortfallSell: {
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.slot_owner[at(s)] == p) out_actions->push_back(kActSlotBase + s);
      }
      break;
    }
    default:
      break;
  }
}

template <int NPlayers>
std::vector<ActionId> BrassLancashireRules<NPlayers>::legal_actions(const IGameState& state) const {
  std::vector<ActionId> actions;
  actions.reserve(48);
  legal_actions_into(state, &actions);
  return actions;
}

template <int NPlayers>
bool BrassLancashireRules<NPlayers>::validate_action(const IGameState& state, ActionId action) const {
  if (action < 0 || action >= kActionSpace) return false;
  std::vector<ActionId> actions;
  actions.reserve(48);
  legal_actions_into(state, &actions);
  return std::find(actions.begin(), actions.end(), action) != actions.end();
}

#define BL_INSTANTIATE_RULES_CORE(N)                                                                 \
  template std::array<std::int8_t, kNumLocations> distances_from<N>(                                 \
      const BrassLancashireData<N>&, std::uint32_t, int, int);                                       \
  template std::uint32_t connected_mask<N>(const BrassLancashireData<N>&, std::uint32_t, int, int);  \
  template bool is_trade_location<N>(const BrassLancashireData<N>&, int);                            \
  template bool is_trade_connected<N>(const BrassLancashireData<N>&, std::uint32_t, int, int);       \
  template std::uint32_t player_network_mask<N>(const BrassLancashireData<N>&, int);                 \
  template int link_icons_at<N>(const BrassLancashireData<N>&, int, bool);                           \
  template bool loans_allowed<N>(const BrassLancashireData<N>&);                                     \
  template int cubes_everywhere<N>(const BrassLancashireData<N>&, int);                              \
  template std::uint64_t closest_coal_mines_mask<N>(                                                 \
      const BrassLancashireData<N>&, std::uint32_t, int, int);                                       \
  template std::uint64_t available_iron_works_mask<N>(const BrassLancashireData<N>&);                \
  template int min_coal_cost<N>(const BrassLancashireData<N>&, std::uint32_t, int, int, int);        \
  template int min_iron_cost<N>(const BrassLancashireData<N>&, int);                                 \
  template int canonical_empty_slot_for<N>(const BrassLancashireData<N>&, int, int);                 \
  template int build_cost_total<N>(const BrassLancashireData<N>&, int, int, int);                    \
  template bool can_build_slot_ind<N>(                                                               \
      const BrassLancashireData<N>&, int, int, int, int, bool, bool);                                \
  template bool can_build_with_card<N>(const BrassLancashireData<N>&, int, int, bool);               \
  template bool can_double_build<N>(const BrassLancashireData<N>&, int);                             \
  template std::uint64_t buildable_links_mask<N>(const BrassLancashireData<N>&, int);                \
  template std::uint64_t buildable_second_rail_links_mask<N>(const BrassLancashireData<N>&, int);    \
  template bool can_develop_any<N>(const BrassLancashireData<N>&, int);                              \
  template bool can_sell_mill_to_port<N>(const BrassLancashireData<N>&, int, int, int);              \
  template bool can_sell_mill_to_dcm<N>(const BrassLancashireData<N>&, int, int);                    \
  template bool can_sell_mill<N>(const BrassLancashireData<N>&, int, int);                           \
  template bool can_sell_any<N>(const BrassLancashireData<N>&, int);                                 \
  template class BrassLancashireRules<N>

BL_INSTANTIATE_RULES_CORE(2);
BL_INSTANTIATE_RULES_CORE(3);
BL_INSTANTIATE_RULES_CORE(4);

#undef BL_INSTANTIATE_RULES_CORE

}  // namespace board_ai::brasslancashire
