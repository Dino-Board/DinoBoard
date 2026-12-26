#include "brasslancashire_rule_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "../brasslancashire_rules.h"

namespace board_ai::brasslancashire {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline int popcount_u32(std::uint32_t m) {
  int c = 0;
  while (m != 0u) {
    m &= (m - 1u);
    ++c;
  }
  return c;
}

template <int NPlayers>
bool has_shipyard_build_potential(const BrassLancashireData<NPlayers>& d, int seat) {
  static constexpr std::array<int, 3> kShipSlots = {0, 39, 41};  // Barrow, Liverpool, Birkenhead
  std::uint32_t empty_ship_cities = 0;
  for (int s : kShipSlots) {
    if (d.slot_owner[at(s)] < 0) {
      empty_ship_cities |= (1u << kBoardSlots[at(s)].city);
    }
  }
  if (empty_ship_cities == 0) return false;
  for (int c = 0; c < kNumCities; ++c) {
    if ((empty_ship_cities & (1u << c)) != 0 && d.count_card_type_in_hand(seat, c) > 0) {
      return true;
    }
  }
  if (d.count_card_type_in_hand(seat, kCardTypeIndBase + kIndShipyard) > 0) {
    const std::uint32_t net_mask = player_network_mask(d, seat);
    if ((net_mask & empty_ship_cities) != 0 || net_mask == 0) {
      return true;
    }
  }
  return false;
}

template <int NPlayers>
int count_developed_non_ship_lv1(const BrassLancashireData<NPlayers>& d, int seat) {
  if (d.era != kEraCanal) return 0;
  std::array<int, kNumIndustries> board_lv1{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] == seat && d.slot_level[at(s)] == 1) {
      const int ind = d.slot_industry[at(s)];
      if (ind >= 0 && ind < kNumIndustries) board_lv1[at(ind)] += 1;
    }
  }
  int dev = 0;
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    if (ind == kIndShipyard) continue;
    const int init_lv1 = kTileSpecs[at(ind)][1].count;
    const int on_mat = d.mat_counts[at(seat)][at(ind)][1];
    const int missing = init_lv1 - on_mat - board_lv1[at(ind)];
    if (missing > 0) dev += missing;
  }
  return dev;
}

template <int NPlayers>
float develop_step_bonus(const BrassLancashireData<NPlayers>& d, int seat, int ind, bool is_pick2) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  const int lv = d.lowest_level(seat, ind);
  if (lv < 0) return -20.0f;
  const int rounds_this_era = std::max(0, Cfg::kRoundsPerEra - static_cast<int>(d.round));

  // Strictly forbid developing Lv3 / Lv4 of any industry.
  if (lv >= 3) return -40.0f;

  if (ind == kIndShipyard) {
    if (lv == 0) {
      if (d.era == kEraCanal) {
        if (rounds_this_era >= 4 && d.iron_market >= 4 &&
            d.mat_counts[at(seat)][kIndCottonMill][1] == 0 &&
            has_shipyard_build_potential(d, seat)) {
          return is_pick2 ? 0.3f : -0.2f;
        }
        return -6.5f;
      }
      if (d.mat_counts[at(seat)][kIndShipyard][2] > 0 && rounds_this_era >= 3 &&
          has_shipyard_build_potential(d, seat)) {
        return is_pick2 ? 0.7f : 0.4f;
      }
      return -20.0f;
    }
    if (lv == 1) {
      if (d.era == kEraRail &&
          d.mat_counts[at(seat)][kIndShipyard][1] <= 2 &&
          d.mat_counts[at(seat)][kIndShipyard][2] > 0 &&
          rounds_this_era >= 3 &&
          (d.money[at(seat)] >= 18 || (loans_allowed(d) && d.income_space[at(seat)] >= 8)) &&
          has_shipyard_build_potential(d, seat)) {
        return is_pick2 ? 1.3f : 0.9f;
      }
      return -35.0f;
    }
    return -35.0f;
  }

  // Allow developing Lv2 Cotton Mill in Rail (unlocks 9x2=18 VP Lv3 Cotton),
  // but in Canal throttle Lv2 Cotton Develop once Lv1 Cotton/Port are cleared so actions go to Build+Sell.
  if (lv == 2) {
    if (ind == kIndCottonMill) {
      if (d.era == kEraRail && rounds_this_era >= 3) {
        return is_pick2 ? 2.1f : 1.6f;
      }
      if (d.era == kEraCanal) {
        const bool lv1_done =
            (d.mat_counts[at(seat)][kIndCottonMill][1] == 0 && d.mat_counts[at(seat)][kIndPort][1] == 0) ||
            count_developed_non_ship_lv1(d, seat) >= 4;
        if (!lv1_done && rounds_this_era >= 3) {
          return is_pick2 ? 1.8f : 1.3f;
        }
        if (rounds_this_era >= 5 && d.iron_market >= 3) {
          return is_pick2 ? 0.9f : 0.3f;
        }
        return -2.5f;
      }
    }
    return -35.0f;
  }

  // Rail Era Lv1 tile: clear remaining Lv1 Cotton Mill (early/mid Rail) or Lv1 Port (early Rail).
  if (d.era == kEraRail) {
    if (ind == kIndCottonMill && rounds_this_era >= 3 && d.iron_market >= 1) {
      return is_pick2 ? 1.8f : 1.4f;
    }
    if (ind == kIndPort && rounds_this_era >= 4 && d.iron_market >= 2) {
      return is_pick2 ? 0.8f : 0.4f;
    }
    return is_pick2 ? -2.5f : -6.0f;
  }

  // Canal Era Lv1 tile: prioritize Cotton Lv1 + Port Lv1 to unlock Lv2 Cotton & Lv2 Port quickly.
  if (rounds_this_era <= 1) return -6.0f;
  if (ind == kIndCottonMill) {
    if (rounds_this_era >= 2 && d.iron_market >= 1) {
      return is_pick2 ? 2.4f : 2.0f;
    }
    return -2.5f;
  }
  if (ind == kIndPort) {
    if (rounds_this_era >= 2 && d.iron_market >= 1) {
      return is_pick2 ? 1.7f : 1.3f;
    }
    return -3.0f;
  }
  if (ind == kIndCoalMine) return -6.0f;
  // Iron Works Lv1
  if (is_pick2 && d.iron_market >= 4 && rounds_this_era >= 5) return 0.0f;
  return -4.5f;
}

template <int NPlayers>
float player_value(const BrassLancashireData<NPlayers>& d, int seat,
                   std::uint32_t port_reach, std::uint32_t own_port_reach,
                   std::uint32_t trade_reach, bool any_unflipped_mill) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  const int rounds_this_era = std::max(0, Cfg::kRoundsPerEra - static_cast<int>(d.round));
  const int inc_rounds_this = (d.era == kEraCanal) ? (rounds_this_era + 1) : rounds_this_era;
  const int rem_inc_rounds = inc_rounds_this + (d.era == kEraCanal ? (Cfg::kRoundsPerEra - 1) : 0);
  const int inc_space = static_cast<int>(d.income_space[at(seat)]);
  const int inc = income_level(inc_space);
  const bool dcm_low_risk = (d.distant_market_pos <= 5 && d.distant_deck_size > 0);
  const bool rail_no_loans_soon = (d.era == kEraRail && d.deck_size <= 2 * NPlayers);

  float value = static_cast<float>(d.vp[at(seat)]);
  value += static_cast<float>(inc * rem_inc_rounds) * 0.13f;
  if (d.score_breakdown[at(seat)][at(kScoreMoneyMinusShortfall)] < 0) {
    value += static_cast<float>(d.score_breakdown[at(seat)][at(kScoreMoneyMinusShortfall)]) * 20.0f;
  }
  if (inc < 0) {
    value += static_cast<float>(inc * inc_rounds_this) * ((d.era == kEraRail) ? 0.22f : 0.14f);
    if ((!loans_allowed(d) || rail_no_loans_soon) && inc_rounds_this > 0) {
      // Negative income once loans lock out drains unrecoverable cash across remaining rounds!
      value += static_cast<float>(inc * inc_rounds_this) * 0.90f;
      if (d.money[at(seat)] < (-inc) * inc_rounds_this) {
        const int deficit = (-inc) * inc_rounds_this - std::max(0, d.money[at(seat)]);
        value -= 220.0f + 18.0f * static_cast<float>(deficit);
      }
    }
    // Exact end-of-round shortfall check: if seat has no more actions this round (current_player != seat
    // or actions_left == 0) and money < -inc before income/upkeep fires, ShortfallSell is guaranteed!
    if (d.round <= Cfg::kRoundsPerEra && inc_rounds_this > 0) {
      const int upkeep = -inc;
      const bool no_action_left_this_round = (d.current_player != seat || d.actions_left == 0);
      if (d.money[at(seat)] < upkeep) {
        const int deficit = upkeep - std::max(0, d.money[at(seat)]);
        if (no_action_left_this_round) {
          value -= 260.0f + 15.0f * static_cast<float>(deficit);
        } else {
          const bool safe_loan30 = loans_allowed(d) && inc_space >= 7;
          const bool risky_loan = loans_allowed(d) && inc_space >= 5;
          if (!risky_loan) {
            value -= 140.0f + 15.0f * static_cast<float>(deficit);
          } else if (!safe_loan30) {
            value -= 50.0f + 12.0f * static_cast<float>(deficit);
          } else {
            value -= 11.0f * static_cast<float>(deficit);
          }
        }
      } else if (rounds_this_era >= 1 && inc_space <= 6) {
        // Check cash left AFTER paying this round's upkeep so we don't enter next round unable to pay upkeep!
        const int post_upkeep = d.money[at(seat)] - upkeep;
        if (post_upkeep < upkeep) {
          const int next_def = upkeep - post_upkeep;
          if (no_action_left_this_round) {
            if (inc_space <= 4 || !loans_allowed(d)) {
              value -= 85.0f + 12.0f * static_cast<float>(next_def);
            } else {
              value -= 25.0f + 6.5f * static_cast<float>(next_def);
            }
          } else {
            if (inc_space <= 4 || !loans_allowed(d)) {
              value -= 45.0f + 8.0f * static_cast<float>(next_def);
            } else {
              value -= 12.0f + 3.5f * static_cast<float>(next_def);
            }
          }
        }
      }
    }
  }
  // Smooth convex debt penalty on income_space < 10 (no step cliff so Loan20 never beats Loan30).
  if (inc_space < 10) {
    const float debt = static_cast<float>(10 - inc_space);
    value -= 0.45f * debt + 0.30f * debt * debt;
  }
  if (inc_space <= 3 && (!loans_allowed(d) || rail_no_loans_soon || (d.era == kEraCanal && rounds_this_era <= 2))) {
    value -= 28.0f * static_cast<float>(4 - inc_space);
  }
  if (d.era == kEraCanal && rounds_this_era <= 2 && inc < 0) {
    const int need_with_rail_buf = (-inc) * (inc_rounds_this + 2);
    if (d.money[at(seat)] < need_with_rail_buf) {
      value -= 4.5f * static_cast<float>(need_with_rail_buf - std::max(0, d.money[at(seat)]));
    }
  }
  if (inc_space == 0) value -= 50.0f;

  const float eff_cash = static_cast<float>(std::max(0, d.money[at(seat)]));
  if (d.era == kEraCanal) {
    value += static_cast<float>(d.money[at(seat)]) * 0.04f;
    if (loans_allowed(d) && rounds_this_era >= 2) {
      value += 0.22f * std::min(eff_cash, 14.0f) +
               0.06f * std::max(0.0f, std::min(eff_cash, 24.0f) - 14.0f) +
               5.0f * (1.0f - std::exp(-eff_cash / 9.0f));
    } else {
      value += 2.8f * (1.0f - std::exp(-eff_cash / 9.0f));
    }
  } else {
    if (d.round <= Cfg::kLastRailLoanRound) {
      value += 0.05f * eff_cash +
               0.22f * std::min(eff_cash, 14.0f) +
               0.06f * std::max(0.0f, std::min(eff_cash, 24.0f) - 14.0f) +
               5.5f * (1.0f - std::exp(-eff_cash / 14.0f));
    } else {
      const float late_rail = 1.0f - std::min(1.0f, static_cast<float>(rounds_this_era) / 5.0f);
      value += (0.045f + 0.055f * late_rail) * eff_cash;
      value += 2.5f * (1.0f - std::exp(-eff_cash / 8.0f));
    }
    if (d.deck_size == 0 && rounds_this_era >= 2) {
      // Keep working cash reserve once Rail Era draw deck is empty so we don't starve & Pass.
      value += 3.5f * (1.0f - std::exp(-eff_cash / 10.0f)) + 0.16f * std::min(eff_cash, 16.0f);
    }
    if (d.money[at(seat)] < 0) value += static_cast<float>(d.money[at(seat)]) * 0.40f;
  }

  int own_board_tiles = 0;
  int own_flipped_tiles = 0;
  int own_unflipped_ports = 0;
  int own_unflipped_cottons = 0;
  int own_unflipped_coals = 0;
  std::uint32_t own_unflipped_mill_locs = 0;
  std::uint32_t own_any_mill_locs = 0;
  std::uint32_t own_any_port_locs = 0;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] != seat) continue;
    ++own_board_tiles;
    const int ind = d.slot_industry[at(s)];
    const std::uint32_t cbit = 1u << kBoardSlots[at(s)].city;
    if (ind == kIndCottonMill) own_any_mill_locs |= cbit;
    else if (ind == kIndPort) own_any_port_locs |= cbit;
    if (d.slot_flipped[at(s)] != 0) {
      ++own_flipped_tiles;
    } else {
      if (ind == kIndPort) ++own_unflipped_ports;
      else if (ind == kIndCottonMill) {
        ++own_unflipped_cottons;
        own_unflipped_mill_locs |= cbit;
      } else if (ind == kIndCoalMine) {
        ++own_unflipped_coals;
      }
    }
  }
  const std::uint32_t own_mill_reach =
      own_unflipped_mill_locs ? connected_mask(d, own_unflipped_mill_locs) : 0u;
  int credited_unflipped_ports = 0;
  const float era_rem_factor =
      (d.round > Cfg::kRoundsPerEra)
          ? 0.02f
          : ((rounds_this_era == 0) ? ((d.actions_left > 0) ? 0.25f : 0.02f)
                                    : ((rounds_this_era == 1) ? 0.55f : 1.0f));
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] != seat) continue;
    const int ind = d.slot_industry[at(s)];
    const int lv = d.slot_level[at(s)];
    const TileSpec& sp = tile_spec(ind, lv);
    if (d.slot_flipped[at(s)] != 0) {
      const float mult = (d.era == kEraCanal && lv >= 2) ? 2.0f : 1.0f;
      const float flip_bonus =
          (lv == 1) ? ((ind == kIndPort) ? 1.5f : 1.0f) : ((ind == kIndPort) ? 5.5f : 4.2f);
      value += static_cast<float>(sp.vp) * mult + flip_bonus;
      continue;
    }
    const float mult = (d.era == kEraCanal && lv >= 2)
                           ? (1.0f + 0.85f * std::min(1.0f, static_cast<float>(rounds_this_era) / 2.0f))
                           : 1.0f;
    const int inc_gain =
        income_level(std::min(kMaxIncomeSpace, inc_space + sp.income)) - inc;
    const float promise = static_cast<float>(sp.vp) * mult + static_cast<float>(inc_gain * rem_inc_rounds) * 0.13f;
    const std::uint32_t cbit = 1u << kBoardSlots[at(s)].city;
    if (ind == kIndCottonMill) {
      float w = (lv >= 2 && rounds_this_era >= 2) ? 0.44f : ((rounds_this_era >= 4) ? 0.30f : 0.08f);
      float bridge_bonus = 0.0f;
      if ((own_port_reach & cbit) != 0) {
        w = (lv >= 2) ? 0.78f : 0.66f;
        bridge_bonus = (lv >= 2) ? 3.5f : 2.2f;
      } else if ((port_reach & cbit) != 0 || ((trade_reach & cbit) != 0 && d.distant_market_pos <= 5)) {
        w = (lv >= 2) ? 0.72f : 0.62f;
        bridge_bonus = (lv >= 2) ? 2.2f : 1.5f;
      } else if ((trade_reach & cbit) != 0 && dcm_low_risk) {
        w = (lv >= 2) ? 0.60f : 0.54f;
      }
      if (d.era == kEraCanal && lv == 1) {
        w *= 0.30f;
        bridge_bonus *= 0.30f;
      } else if (lv >= 2) {
        bridge_bonus += (lv >= 3) ? 4.5f : 2.8f;
      }
      const float lv1_decay = (d.era == kEraCanal && lv == 1 && rounds_this_era == 0 && d.actions_left == 0) ? 0.02f : era_rem_factor;
      value += (promise * w + bridge_bonus) * lv1_decay;
    } else if (ind == kIndPort) {
      float w = 0.02f;
      float excess_pen = 0.0f;
      const bool allow_first_lv2_port = (own_unflipped_cottons == 0 && lv >= 2 && rounds_this_era >= 4);
      if (credited_unflipped_ports < own_unflipped_cottons ||
          (credited_unflipped_ports == 0 && allow_first_lv2_port)) {
        if ((own_mill_reach & cbit) != 0) {
          w = (d.era == kEraCanal && lv == 1) ? 0.25f : 0.72f;
          ++credited_unflipped_ports;
        } else if (allow_first_lv2_port) {
          w = 0.28f;
          ++credited_unflipped_ports;
        } else if (own_unflipped_cottons > 0 && rounds_this_era >= 2) {
          w = (d.era == kEraCanal && lv == 1) ? 0.08f : 0.34f;
          ++credited_unflipped_ports;
        }
      } else {
        excess_pen = (d.era == kEraCanal && lv == 1) ? -6.5f : -5.0f;
      }
      if (lv >= 2 && w > 0.05f) value += 2.6f * era_rem_factor;
      const float port_decay = (rounds_this_era == 0 && (own_mill_reach & cbit) == 0) ? 0.05f : era_rem_factor;
      value += promise * w * port_decay + excess_pen;
    } else {
      const float sold_frac =
          (sp.cubes > 0) ? (1.0f - static_cast<float>(d.slot_cubes[at(s)]) / static_cast<float>(sp.cubes)) : 1.0f;
      float cube_util = 0.0f;
      if (ind == kIndCoalMine && d.coal_market <= 2 && rounds_this_era >= 1) {
        cube_util = 0.35f * static_cast<float>(d.slot_cubes[at(s)]);
      } else if (ind == kIndIronWorks && d.iron_market <= 3 && rounds_this_era >= 1) {
        cube_util = 0.45f * static_cast<float>(d.slot_cubes[at(s)]);
      }
      float mine_w = 0.22f + 0.58f * sold_frac;
      if (ind == kIndIronWorks) mine_w = std::max(mine_w, 0.42f + 0.45f * sold_frac);
      if (sold_frac == 0.0f) {
        if (rounds_this_era <= 2) {
          mine_w = (ind == kIndIronWorks) ? 0.28f : 0.04f;
        } else if (d.era == kEraCanal && ind == kIndCoalMine) {
          if (lv == 1) mine_w = 0.02f;
          else if (d.coal_market >= 5 || own_unflipped_coals >= 2) mine_w = 0.06f;
          else mine_w = 0.14f;
        } else if (d.era == kEraCanal && ind == kIndIronWorks && d.iron_market >= 6) {
          mine_w = 0.22f;
        }
      }
      value += promise * mine_w * ((rounds_this_era == 0 && d.era == kEraRail) ? 0.25f : 1.0f) + cube_util;
    }
  }
  if (own_any_mill_locs != 0 && own_any_port_locs != 0) {
    if ((connected_mask(d, own_any_mill_locs) & own_any_port_locs) != 0) {
      value += 4.5f;
    }
  }
  if (own_board_tiles >= 1) value += 5.0f;
  value += 0.25f * static_cast<float>(own_flipped_tiles) + 0.10f * static_cast<float>(own_board_tiles);

  const float unflipped_link_odds =
      (rounds_this_era == 0) ? ((d.era == kEraCanal) ? 0.03f : 0.10f)
                             : ((d.era == kEraCanal) ? 0.15f : 0.85f);
  const float link_era_scale = (d.era == kEraCanal) ? 0.36f : 1.0f;
  for (int l = 0; l < kNumLinks; ++l) {
    if (d.link_owner[at(l)] != seat) continue;
    const int fl = link_icons_at(d, kLinks[at(l)].a, false) + link_icons_at(d, kLinks[at(l)].b, false);
    const int all = link_icons_at(d, kLinks[at(l)].a, true) + link_icons_at(d, kLinks[at(l)].b, true);
    value += link_era_scale * (static_cast<float>(fl) + static_cast<float>(all - fl) * unflipped_link_odds);
  }
  const std::uint32_t net_mask = player_network_mask(d, seat);
  value += ((d.era == kEraCanal) ? 0.04f : 0.24f) * static_cast<float>(popcount_u32(net_mask));
  if (rounds_this_era >= 2 &&
      ((d.era == kEraCanal && d.mat_counts[at(seat)][kIndShipyard][1] > 0) ||
       (d.era == kEraRail && d.mat_counts[at(seat)][kIndShipyard][1] == 0 && d.mat_counts[at(seat)][kIndShipyard][2] > 0))) {
    if ((net_mask & ((1u << kLocLiverpool) | (1u << kLocBirkenhead) | (1u << kLocBarrowInFurness))) != 0) {
      value += 1.2f;
    }
  }

  if (d.era == kEraCanal) {
    value -= 0.4f * static_cast<float>(d.mat_counts[at(seat)][kIndShipyard][0]);
    if (rounds_this_era >= 3) {
      value -= 0.65f * static_cast<float>(d.mat_counts[at(seat)][kIndCottonMill][1]);
      value -= 0.45f * static_cast<float>(d.mat_counts[at(seat)][kIndPort][1]);
      if (d.mat_counts[at(seat)][kIndCottonMill][1] == 0) value += 1.6f;
      if (d.mat_counts[at(seat)][kIndPort][1] == 0) value += 1.2f;
    }
  } else {
    if (d.mat_counts[at(seat)][kIndShipyard][1] == 0 && d.mat_counts[at(seat)][kIndShipyard][2] > 0 &&
        rounds_this_era >= 2) {
      value += 1.8f;  // Lv2 Shipyard (18 VP) unlocked!
    }
    if (rounds_this_era >= 3) {
      if (d.mat_counts[at(seat)][kIndCottonMill][1] == 0) value += 1.0f;
      if (d.mat_counts[at(seat)][kIndCottonMill][2] == 0) value += 0.9f;
    }
  }
  value += static_cast<float>(d.links_left[at(seat)]) * ((d.era == kEraCanal) ? 0.14f : 0.06f);
  return value;
}

template <int NPlayers>
bool industry_card_usable(const BrassLancashireData<NPlayers>& d, int p, int ind,
                          bool* out_future_ship = nullptr) {
  const int lv = d.lowest_level(p, ind);
  if (lv >= 0 && tile_buildable_in(tile_spec(ind, lv), d.era)) {
    if (out_future_ship) *out_future_ship = false;
    return true;
  }
  // Shipyard Lv0 is locked (can_build=false) and unlocked via Develop to Lv1/Lv2.
  const bool future_ship =
      (ind == kIndShipyard && lv == 0 &&
       ((d.era == kEraCanal && d.mat_counts[at(p)][kIndShipyard][1] > 0) ||
        (d.era == kEraRail && d.mat_counts[at(p)][kIndShipyard][2] > 0)));
  if (out_future_ship) *out_future_ship = future_ship;
  return future_ship;
}

template <int NPlayers>
float card_discard_score(const BrassLancashireData<NPlayers>& d, int p, int ct) {
  const int cnt = d.count_card_type_in_hand(p, ct);
  float score = static_cast<float>(cnt - 1) * 14.0f;
  if (is_location_card_type(ct)) {
    const int start = kLocations[at(ct)].slot_start;
    const int scnt = kLocations[at(ct)].slot_count;
    int empty = 0, own_here = 0;
    for (int i = 0; i < scnt; ++i) {
      const int ow = d.slot_owner[at(start + i)];
      if (ow < 0) ++empty;
      else if (ow == p) ++own_here;
    }
    if (empty == 0) score += 22.0f;
    if (d.era == kEraCanal && own_here > 0) score += 12.0f;
    if (ct == kLocManchester || ct == kLocLiverpool || ct == kLocBirkenhead ||
        ct == kLocBarrowInFurness || ct == kLocEllesmerePort) {
      score -= (ct == kLocLiverpool || ct == kLocBirkenhead || ct == kLocBarrowInFurness) ? 10.0f : 6.0f;
    }
  } else {
    const int ind = card_type_industry(ct);
    if (!industry_card_usable(d, p, ind)) score += 20.0f;
    if (ind == kIndShipyard) score -= 12.0f;
    else if (ind == kIndPort) score -= 5.0f;
  }
  return score;
}

struct HandSnapshot {
  std::array<int, kNumCardTypes> init_counts{};
  int init_discard_count = 0;
  int start_era = kEraCanal;
};

template <int NPlayers>
float hand_retention_value(const BrassLancashireData<NPlayers>& d, int p,
                           const std::array<int, kNumCardTypes>& rem_counts) {
  const std::uint32_t net_mask = player_network_mask(d, p);
  float total = 0.0f;
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    const int cnt = rem_counts[at(ct)];
    if (cnt <= 0) continue;
    float first_v = 0.50f;
    float dup_v = 0.12f;
    if (is_location_card_type(ct)) {
      const int start = kLocations[at(ct)].slot_start;
      const int scnt = kLocations[at(ct)].slot_count;
      int empty = 0, own_here = 0;
      for (int i = 0; i < scnt; ++i) {
        const int ow = d.slot_owner[at(start + i)];
        if (ow < 0) ++empty;
        else if (ow == p) ++own_here;
      }
      const bool dead_loc = (empty == 0) || (d.era == kEraCanal && own_here > 0);
      if (dead_loc) {
        first_v = 0.06f;
        dup_v = 0.03f;
      } else {
        first_v = 0.55f;
        const bool port_or_ship_city =
            (ct == kLocManchester || ct == kLocLiverpool || ct == kLocBirkenhead ||
             ct == kLocBarrowInFurness || ct == kLocEllesmerePort);
        if ((net_mask & (1u << ct)) == 0) first_v += (port_or_ship_city ? 0.25f : 0.12f);
        if (port_or_ship_city) first_v += 0.25f;
        dup_v = (d.era == kEraCanal) ? 0.10f : 0.18f;
      }
    } else {
      const int ind = card_type_industry(ct);
      bool future_ship = false;
      if (!industry_card_usable(d, p, ind, &future_ship)) {
        first_v = 0.06f;
        dup_v = 0.03f;
      } else {
        first_v = 0.54f;
        if (ind == kIndShipyard) {
          first_v += 0.60f;
          if (future_ship) first_v -= 0.04f * static_cast<float>(d.mat_counts[at(p)][kIndShipyard][0]);
        } else if (ind == kIndPort) {
          first_v += 0.28f;
        } else if (ind == kIndCottonMill) {
          first_v += 0.30f;
        }
        dup_v = 0.16f;
      }
    }
    total += first_v + static_cast<float>(cnt - 1) * dup_v;
  }
  return total;
}

template <int NPlayers>
float eval_leaf(const BrassLancashireData<NPlayers>& d, int me, const HandSnapshot& hsnap, float dev_bonus) {
  std::array<int, kNumCardTypes> rem_counts{};
  if (!d.game_over && d.era == hsnap.start_era) {
    rem_counts = hsnap.init_counts;
    const int cur_disc = static_cast<int>(d.public_discard_count[at(me)]);
    for (int i = hsnap.init_discard_count; i < cur_disc; ++i) {
      const int ct = static_cast<int>(d.public_discard[at(me)][at(i)]);
      if (ct >= 0 && ct < kNumCardTypes && rem_counts[at(ct)] > 0) {
        rem_counts[at(ct)] -= 1;
      }
    }
  }
  return evaluate_brasslancashire_position(d, me) + hand_retention_value(d, me, rem_counts) + dev_bonus;
}

template <int NPlayers>
float eval_branch(BrassLancashireState<NPlayers>& st, const BrassLancashireRules<NPlayers>& rules,
                  int me, int start_era, int start_round, int start_acts, int depth, int dcm_budget,
                  const HandSnapshot& hsnap, float dev_bonus);

template <int NPlayers>
float eval_dcm_sell_expectation(const BrassLancashireData<NPlayers>& d,
                                const BrassLancashireRules<NPlayers>& rules,
                                int me, int start_era, int start_round, int start_acts,
                                int depth, int dcm_budget, const HandSnapshot& hsnap, float dev_bonus) {
  if (d.distant_market_pos >= kDcmClosedPos || d.distant_deck_size <= 0 || d.pending_slot < 0) {
    return eval_leaf(d, me, hsnap, dev_bonus);
  }
  std::array<int, 5> rem{};  // counts for tile values 0, -1, -2, -3, -4 (index = -val)
  for (std::int8_t tv : initial_dcm_tiles<NPlayers>()) rem[at(-tv)] += 1;
  for (int i = 0; i < d.distant_discard_count; ++i) {
    const int tv = d.distant_discards[at(i)];
    if (tv <= 0 && tv >= -4 && rem[at(-tv)] > 0) rem[at(-tv)] -= 1;
  }
  int total = 0;
  for (int k : rem) total += k;
  if (total <= 0) return eval_leaf(d, me, hsnap, dev_bonus);

  const int mill_slot = d.pending_slot;
  const int lv = d.slot_level[at(mill_slot)];
  const int mill_inc = tile_spec(kIndCottonMill, lv).income;
  float acc = 0.0f;
  for (int neg = 0; neg < 5; ++neg) {
    if (rem[at(neg)] == 0) continue;
    BrassLancashireState<NPlayers> sim_st;
    sim_st.data = d;
    auto& sim = sim_st.data;
    sim.pending_slot = -1;
    const int new_pos = std::min<int>(kDcmClosedPos, static_cast<int>(sim.distant_market_pos) + neg);
    sim.distant_market_pos = static_cast<std::int8_t>(new_pos);
    sim.distant_deck_size = static_cast<std::int8_t>(std::max(0, static_cast<int>(sim.distant_deck_size) - 1));
    if (new_pos < kDcmClosedPos) {
      const int add_sp = mill_inc + kDcmTrack[at(new_pos)];
      sim.income_space[at(me)] =
          static_cast<std::int8_t>(std::min(kMaxIncomeSpace, sim.income_space[at(me)] + add_sp));
      sim.slot_flipped[at(mill_slot)] = 1;
      sim.pending_sell_count += 1;
      if (can_sell_any(sim, me)) {
        sim.phase = kPhaseSellPickMill;
      } else {
        sim.phase = kPhaseDiscardFuelCard;
      }
      acc += static_cast<float>(rem[at(neg)]) *
             eval_branch(sim_st, rules, me, start_era, start_round, start_acts, depth + 1, dcm_budget - 1, hsnap, dev_bonus);
    } else {
      sim.phase = kPhaseDiscardFuelCard;
      acc += static_cast<float>(rem[at(neg)]) *
             eval_branch(sim_st, rules, me, start_era, start_round, start_acts, depth + 1, 0, hsnap, dev_bonus);
    }
  }
  return acc / static_cast<float>(total);
}

template <int NPlayers>
void cap_candidates(std::vector<std::pair<float, ActionId>>& cands, std::size_t cap) {
  if (cands.size() <= cap) return;
  std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(cap), cands.end(),
                    [](const auto& x, const auto& y) { return x.first > y.first; });
  cands.resize(cap);
}

template <int NPlayers>
float eval_branch(BrassLancashireState<NPlayers>& st, const BrassLancashireRules<NPlayers>& rules,
                  int me, int start_era, int start_round, int start_acts, int depth, int dcm_budget,
                  const HandSnapshot& hsnap, float dev_bonus) {
  const auto& d = st.data;
  if (d.phase == kPhaseShortfallSell && d.current_player == me) {
    return -300.0f + eval_leaf(d, me, hsnap, dev_bonus);
  }
  if (d.game_over || depth >= 24 ||
      (d.phase == kPhaseChooseAction &&
       (d.current_player != me || d.era != start_era || d.round != start_round || d.actions_left != start_acts))) {
    return eval_leaf(d, me, hsnap, dev_bonus);
  }
  std::vector<ActionId> leg;
  rules.legal_actions_into(st, &leg);
  if (leg.empty()) return eval_leaf(d, me, hsnap, dev_bonus);

  if (d.phase == kPhaseDiscardFuelCard || d.phase == kPhaseDoubleBuildPickCard1 ||
      d.phase == kPhaseDoubleBuildPickCard2) {
    ActionId best_a = leg[0];
    float best_sc = -1e9f;
    for (ActionId a : leg) {
      const float sc = card_discard_score(d, d.current_player, a - kActCardBase);
      if (sc > best_sc) { best_sc = sc; best_a = a; }
    }
    UndoToken tok = rules.do_action_deterministic(st, best_a);
    const float v = eval_branch(st, rules, me, start_era, start_round, start_acts, depth + 1, dcm_budget, hsnap, dev_bonus);
    rules.undo_action(st, tok);
    return v;
  }

  if (d.phase == kPhasePickCoalSource || d.phase == kPhasePickIronSource) {
    ActionId best_a = leg[0];
    float best_sc = -1e9f;
    for (ActionId a : leg) {
      const int s = a - kActSlotBase;
      float sc = (d.slot_owner[at(s)] == me) ? 10.0f : -5.0f;
      if (d.slot_cubes[at(s)] == 1) sc += (d.slot_owner[at(s)] == me) ? 3.0f : -3.0f;
      if (sc > best_sc) { best_sc = sc; best_a = a; }
    }
    UndoToken tok = rules.do_action_deterministic(st, best_a);
    const float v = eval_branch(st, rules, me, start_era, start_round, start_acts, depth + 1, dcm_budget, hsnap, dev_bonus);
    rules.undo_action(st, tok);
    return v;
  }

  if (d.phase == kPhaseShortfallSell && d.current_player != me) {
    ActionId worst_a = leg[0];
    int min_cost = 1000000;
    for (ActionId a : leg) {
      const int s = a - kActSlotBase;
      const int cost = (s >= 0 && s < kNumBoardSlots && d.slot_owner[at(s)] >= 0)
                           ? tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).cost
                           : 0;
      if (cost < min_cost) { min_cost = cost; worst_a = a; }
    }
    UndoToken tok = rules.do_action_deterministic(st, worst_a);
    const float v = eval_branch(st, rules, me, start_era, start_round, start_acts, depth + 1, dcm_budget, hsnap, dev_bonus);
    rules.undo_action(st, tok);
    return v;
  }

  std::uint32_t trade_reach = 0;
  if (d.phase == kPhaseBuildPickSlot || d.phase == kPhaseNetworkPickLink1) {
    trade_reach = connected_mask(d, kExternalTradeLocsMask);
  }

  std::vector<std::pair<float, ActionId>> cands;
  cands.reserve(leg.size());
  for (ActionId a : leg) {
    float h = 0.0f;
    if (a == kActFinishSubAction) {
      h = (d.phase == kPhaseSellPickMill) ? -10.0f : 500.0f;
    } else if (a == kActSellToDistantMarket) {
      h = 10.0f;
    } else if (d.phase == kPhaseBuildPickCard) {
      h = -card_discard_score(d, me, a - kActCardBase);
    } else if (a >= kActSlotBase && a < kActSlotBase + kNumBoardSlots) {
      const int s = a - kActSlotBase;
      const int city = kBoardSlots[at(s)].city;
      h = static_cast<float>(d.slot_owner[at(s)] == me ? 12 : (d.slot_owner[at(s)] >= 0 ? -4 : 0));
      if (kBoardSlots[at(s)].is_single) h += 3.0f;
      if ((kBoardSlots[at(s)].allowed_mask & kMShip) != 0) h += 4.0f;
      if ((trade_reach & (1u << city)) != 0) h += 4.0f;
      h += 0.8f * static_cast<float>(link_icons_at(d, city, true));
      h += 0.5f * static_cast<float>(kLocations[at(city)].slot_count);
      if (d.phase == kPhaseSellPickMill) h += static_cast<float>(tile_spec(kIndCottonMill, d.slot_level[at(s)]).vp);
      if (d.phase == kPhaseShortfallSell && d.slot_owner[at(s)] >= 0) {
        h -= static_cast<float>(tile_spec(d.slot_industry[at(s)], d.slot_level[at(s)]).cost);
      }
    } else if (a >= kActLinkBase && a < kActLinkBase + kNumLinks) {
      const auto& lk = kLinks[at(a - kActLinkBase)];
      h = static_cast<float>(link_icons_at(d, lk.a, true) + link_icons_at(d, lk.b, true));
      if (is_external_loc(lk.a) || is_external_loc(lk.b)) h += 3.0f;
      if (lk.a == kLocLiverpool || lk.b == kLocLiverpool || lk.a == kLocBirkenhead ||
          lk.b == kLocBirkenhead || lk.a == kLocBarrowInFurness || lk.b == kLocBarrowInFurness) {
        h += 2.5f;
      }
    }
    cands.emplace_back(h, a);
  }
  // Never prune kPhaseBuildPickCard or kPhaseBuildPickSlot (<=43 slots).
  if (d.phase == kPhaseNetworkPickLink1) cap_candidates<NPlayers>(cands, 24);
  else if (d.phase == kPhaseNetworkPickLink2) cap_candidates<NPlayers>(cands, 12);
  else if (d.phase == kPhaseSellPickMill || d.phase == kPhaseSellPickTarget) cap_candidates<NPlayers>(cands, 8);
  else if (d.phase == kPhaseShortfallSell) cap_candidates<NPlayers>(cands, 4);

  const bool is_dev_pick = (d.phase == kPhaseDevelopPick1 || d.phase == kPhaseDevelopPick2);
  const bool is_dev_pick2 = (d.phase == kPhaseDevelopPick2);
  float best = -std::numeric_limits<float>::infinity();
  for (const auto& [_, a] : cands) {
    if (d.phase == kPhaseSellPickTarget && a == kActSellToDistantMarket && dcm_budget > 0) {
      const float v = eval_dcm_sell_expectation(
          d, rules, me, start_era, start_round, start_acts, depth, dcm_budget, hsnap, dev_bonus);
      if (v > best) best = v;
      continue;
    }
    float next_dev_bonus = dev_bonus;
    if (is_dev_pick && a >= kActIndBase && a < kActIndBase + kNumIndustries) {
      next_dev_bonus += develop_step_bonus(d, d.current_player, a - kActIndBase, is_dev_pick2);
    }
    UndoToken tok = rules.do_action_deterministic(st, a);
    const float v = eval_branch(st, rules, me, start_era, start_round, start_acts, depth + 1, dcm_budget, hsnap, next_dev_bonus);
    rules.undo_action(st, tok);
    if (v > best) best = v;
  }
  return best;
}

}  // namespace

template <int NPlayers>
float evaluate_brasslancashire_position(const BrassLancashireData<NPlayers>& d, int seat) {
  if (d.game_over) {
    int best_other = -100000;
    for (int p = 0; p < NPlayers; ++p) {
      if (p != seat) best_other = std::max(best_other, d.vp[at(p)]);
    }
    const float margin = static_cast<float>(d.vp[at(seat)] - best_other);
    if (d.winner == seat) return 1000.0f + margin;
    if (d.winner >= 0) return -1000.0f + margin;
    return margin;
  }

  std::uint32_t all_port_locs = 0;
  std::uint32_t own_port_locs = 0;
  bool any_unflipped_mill = false;
  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (d.slot_owner[at(s)] < 0 || d.slot_flipped[at(s)] != 0) continue;
    if (d.slot_industry[at(s)] == kIndPort) {
      all_port_locs |= (1u << kBoardSlots[at(s)].city);
      if (d.slot_owner[at(s)] == seat) own_port_locs |= (1u << kBoardSlots[at(s)].city);
    } else if (d.slot_industry[at(s)] == kIndCottonMill && d.slot_owner[at(s)] == seat) {
      any_unflipped_mill = true;
    }
  }
  const std::uint32_t port_reach = all_port_locs ? connected_mask(d, all_port_locs) : 0u;
  const std::uint32_t own_port_reach = own_port_locs ? connected_mask(d, own_port_locs) : 0u;
  const std::uint32_t trade_reach =
      (d.distant_market_pos < kDcmClosedPos && d.distant_deck_size > 0)
          ? connected_mask(d, kExternalTradeLocsMask)
          : 0u;

  const float my_v = player_value(d, seat, port_reach, own_port_reach, trade_reach, any_unflipped_mill);
  float max_opp = -std::numeric_limits<float>::infinity();
  float sum_opp = 0.0f;
  for (int p = 0; p < NPlayers; ++p) {
    if (p == seat) continue;
    const float ov = player_value(d, p, port_reach, 0u, trade_reach, false);
    if (ov > max_opp) max_opp = ov;
    sum_opp += ov;
  }
  const float avg_opp = sum_opp / static_cast<float>(NPlayers - 1);
  return my_v - (0.25f * max_opp + 0.10f * avg_opp);
}

template <int NPlayers>
HeuristicResult BrassLancashireRuleHeuristic<NPlayers>::pick(IGameState& masked_state,
                                                             const IBeliefTracker* /*tracker*/,
                                                             const IGameRules& rules,
                                                             std::uint64_t rng_seed) const {
  auto& st = checked_cast<BrassLancashireState<NPlayers>>(masked_state);
  const auto& br = dynamic_cast<const BrassLancashireRules<NPlayers>&>(rules);
  std::vector<ActionId> leg;
  br.legal_actions_into(st, &leg);
  HeuristicResult res;
  if (leg.empty()) return res;
  res.actions = leg;
  res.scores.assign(leg.size(), 0.0);
  if (leg.size() == 1) {
    res.scores[0] = 1.0;
    return res;
  }

  const int me = st.data.current_player;
  const int start_era = st.data.era;
  const int start_round = st.data.round;
  const int start_acts = st.data.actions_left;
  std::mt19937_64 rng(rng_seed ^ 0x9e3779b97f4a7c15ULL);
  std::uniform_real_distribution<double> tiny(0.0, 1e-4);

  if (st.data.phase == kPhaseDiscardFuelCard) {
    for (std::size_t i = 0; i < leg.size(); ++i) {
      res.scores[i] = static_cast<double>(card_discard_score(st.data, me, leg[i] - kActCardBase)) + tiny(rng);
    }
    return res;
  }

  HandSnapshot hsnap;
  hsnap.start_era = start_era;
  hsnap.init_discard_count = static_cast<int>(st.data.public_discard_count[at(me)]);
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    const int cnt = kCardTypeCounts<NPlayers>[at(ct)];
    const int first = kCardTypeFirstId<NPlayers>[at(ct)];
    if (cnt <= 0 || first < 0) continue;
    int held = 0;
    for (int i = 0; i < cnt; ++i) {
      if (st.data.hand_cards[at(me)][at(first + i)] > 0) ++held;
    }
    hsnap.init_counts[at(ct)] = held;
  }

  const bool root_dev_pick = (st.data.phase == kPhaseDevelopPick1 || st.data.phase == kPhaseDevelopPick2);
  const bool root_dev_pick2 = (st.data.phase == kPhaseDevelopPick2);
  const int cur_inc = income_level(st.data.income_space[at(me)]);
  using Cfg = BrassLancashireConfig<NPlayers>;
  const bool cash_ok =
      (st.data.era == kEraCanal) ? (st.data.money[at(me)] >= 14) : (st.data.money[at(me)] >= 18);

  for (std::size_t i = 0; i < leg.size(); ++i) {
    const ActionId a = leg[i];
    float val = 0.0f;
    float root_dev_bonus = 0.0f;
    if (root_dev_pick && a >= kActIndBase && a < kActIndBase + kNumIndustries) {
      root_dev_bonus = develop_step_bonus(st.data, me, a - kActIndBase, root_dev_pick2);
    }
    if (st.data.phase == kPhaseSellPickTarget && a == kActSellToDistantMarket) {
      val = eval_dcm_sell_expectation(st.data, br, me, start_era, start_round, start_acts, 0, 2, hsnap, 0.0f);
    } else {
      UndoToken tok = br.do_action_deterministic(st, a);
      val = eval_branch(st, br, me, start_era, start_round, start_acts, 0, 2, hsnap, root_dev_bonus);
      br.undo_action(st, tok);
    }
    if (st.data.phase == kPhaseChooseAction) {
      if (a == kActBuild) val += 1.4f;
      else if (a == kActDoubleBuild) {
        if (st.data.deck_size <= 6 || (start_era == kEraRail && st.data.deck_size == 0)) {
          val -= 30.0f;
        } else {
          val -= 16.0f;
        }
      } else if (a == kActNetwork) {
        val += (start_era == kEraCanal) ? -2.4f : 0.8f;
      }
      else if (a == kActSell) val += (start_era == kEraCanal) ? 4.2f : 3.8f;
      else if (a == kActPass) val -= 16.0f;
      else if (is_loan_action(a)) {
        const int before_sp = static_cast<int>(st.data.income_space[at(me)]);
        const int after_sp = loan_target_income_space(before_sp, loan_action_levels(a));
        const int upkeep = (cur_inc < 0) ? -cur_inc : 0;
        const bool emergency_shortfall = (st.data.money[at(me)] < upkeep);
        const bool hard_voluntary_debt_guard = (before_sp <= 6 && !emergency_shortfall);
        const bool debt_ceiling = (after_sp < 5 && !emergency_shortfall);
        const bool canal_late_no_need =
            (start_era == kEraCanal && start_round >= Cfg::kRoundsPerEra - 1 &&
             st.data.money[at(me)] >= std::max(6, upkeep + 2));
        const bool rail_before_lockout =
            (start_era == kEraRail && st.data.deck_size > 0 && st.data.deck_size <= 2 * NPlayers);
        const bool deep_debt_pen = (cur_inc <= -3 && st.data.money[at(me)] >= std::max(6, upkeep + 2));
        const float loan_pen = deep_debt_pen ? 6.0f : 0.0f;
        const bool loan30_legal = (cur_inc >= -7);
        const int l30_after_sp = loan30_legal ? loan_target_income_space(before_sp, 3) : 0;
        const float l20_gap = (loan30_legal && l30_after_sp >= 4) ? 16.5f : (loan30_legal ? 10.0f : 0.0f);
        const float l10_gap = (loan30_legal && l30_after_sp >= 4) ? 25.0f : (loan30_legal ? 18.0f : 12.0f);
        const bool low_cash_healthy =
            (st.data.money[at(me)] < 14 && before_sp >= 7 && loans_allowed(st.data));
        if (hard_voluntary_debt_guard) {
          val -= 300.0f;
        } else if (debt_ceiling) {
          if (a == kActLoan30) val -= 250.0f;
          else if (a == kActLoan20) val -= (250.0f + l20_gap);
          else if (a == kActLoan10) val -= (250.0f + l10_gap);
        } else if (canal_late_no_need) {
          val -= 25.0f;
        } else if (rail_before_lockout && st.data.money[at(me)] < 18 && cur_inc >= -2) {
          if (a == kActLoan30) val += 1.0f;
          else if (a == kActLoan20) val -= (1.5f + l20_gap);
          else if (a == kActLoan10) val -= (3.0f + l10_gap);
        } else if (low_cash_healthy) {
          if (a == kActLoan30) val += 2.0f;
          else if (a == kActLoan20) val -= (2.0f + l20_gap);
          else if (a == kActLoan10) val -= (4.0f + l10_gap);
        } else if (cash_ok) {
          if (a == kActLoan30) val -= (10.0f + loan_pen);
          else if (a == kActLoan20) val -= (11.5f + l20_gap + loan_pen);
          else if (a == kActLoan10) val -= (13.0f + l10_gap + loan_pen);
        } else {
          const float urgent = (st.data.money[at(me)] < std::max(6, upkeep + 1)) ? 2.5f : 0.0f;
          if (a == kActLoan30) val += (-1.5f + urgent - loan_pen);
          else if (a == kActLoan20) val -= (3.0f + l20_gap + loan_pen);
          else if (a == kActLoan10) val -= (4.5f + l10_gap + loan_pen);
        }
      }
    } else if (st.data.phase == kPhaseDoubleBuildPickCard1 || st.data.phase == kPhaseDoubleBuildPickCard2) {
      // Deterministic preference to spend higher-discard-score (dead/duplicate) card first on ties.
      val += 0.002f * card_discard_score(st.data, me, a - kActCardBase);
    } else if (st.data.phase == kPhasePickCoalSource || st.data.phase == kPhasePickIronSource) {
      const int s = a - kActSlotBase;
      if (s >= 0 && s < kNumBoardSlots && st.data.slot_owner[at(s)] == me) {
        val += (st.data.slot_cubes[at(s)] == 1) ? 1.5f : 0.6f;
      }
    }
    res.scores[i] = static_cast<double>(val) + tiny(rng);
  }
  return res;
}

template float evaluate_brasslancashire_position<2>(const BrassLancashireData<2>&, int);
template float evaluate_brasslancashire_position<3>(const BrassLancashireData<3>&, int);
template float evaluate_brasslancashire_position<4>(const BrassLancashireData<4>&, int);

template class BrassLancashireRuleHeuristic<2>;
template class BrassLancashireRuleHeuristic<3>;
template class BrassLancashireRuleHeuristic<4>;

}  // namespace board_ai::brasslancashire
