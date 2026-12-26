#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "ttr_belief.h"
#include "ttr_data.h"
#include "ttr_rules.h"
#include "ttr_state.h"

namespace board_ai::tickettoride {

namespace v2_detail {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

inline bool is_effective_open(const TicketToRideData& d, int r, int assumed_owned_route) {
  if (r == assumed_owned_route) return false;
  if (assumed_owned_route >= 0 && kRoutes[at(assumed_owned_route)].twin_route == r) return false;
  return is_route_open(d, r);
}

inline int min_card_deficit_hand(const std::array<int, kNumCardTypes>& hand, int r) {
  const auto& rd = kRoutes[at(r)];
  const int L = rd.length;
  const int wilds = hand[kColorWild];
  if (rd.color != kColorGray) {
    return std::max(0, L - (hand[at(rd.color)] + wilds));
  }
  int best_have = 0;
  for (int c = 0; c < kNumColors; ++c) {
    best_have = std::max(best_have, hand[at(c)]);
  }
  return std::max(0, L - (best_have + wilds));
}

inline int min_wilds_hand(const std::array<int, kNumCardTypes>& hand, int r) {
  const auto& rd = kRoutes[at(r)];
  const int L = rd.length;
  const int wilds = hand[kColorWild];
  if (rd.color != kColorGray) {
    const int have = hand[at(rd.color)];
    return (have + wilds < L) ? -1 : std::max(0, L - have);
  }
  int best_have = 0;
  for (int c = 0; c < kNumColors; ++c) {
    best_have = std::max(best_have, hand[at(c)]);
  }
  if (best_have <= 0 && wilds < L) return -1;
  if (best_have + wilds < L) return -1;
  return std::max(0, L - best_have);
}

inline const std::array<std::array<float, kNumColors + 1>, kNumTickets>& base_ticket_colors() {
  static const std::array<std::array<float, kNumColors + 1>, kNumTickets> table = []() {
    std::array<std::array<float, kNumColors + 1>, kNumTickets> out{};
    const auto& topo = map_topology();
    for (int t = 0; t < kNumTickets; ++t) {
      const auto& td = kTickets[at(t)];
      const int bd = topo.base_dist[at(td.city_a)][at(td.city_b)];
      if (bd <= 0 || bd >= 999) continue;
      float total = 0.0f;
      for (int r = 0; r < kNumRoutes; ++r) {
        const auto& rd = kRoutes[at(r)];
        const int best_with = std::min(
            topo.base_dist[at(td.city_a)][at(rd.city_a)] + rd.length +
                topo.base_dist[at(td.city_b)][at(rd.city_b)],
            topo.base_dist[at(td.city_a)][at(rd.city_b)] + rd.length +
                topo.base_dist[at(td.city_b)][at(rd.city_a)]);
        if (best_with <= bd) {
          const float w = (rd.twin_route >= 0) ? 0.5f : 1.0f;
          const float contrib = w * static_cast<float>(rd.length);
          const int cidx = (rd.color < kNumColors) ? rd.color : kNumColors;
          out[at(t)][at(cidx)] += contrib;
          total += contrib;
        }
      }
      if (total > 1e-6f) {
        for (int c = 0; c <= kNumColors; ++c) out[at(t)][at(c)] /= total;
      }
    }
    return out;
  }();
  return table;
}

}  // namespace v2_detail

// ---------------------------------------------------------------------------
// Module 0 & 1: Budget-Aware Shortest Paths & Assumed-Owned ChoosePayment
// ---------------------------------------------------------------------------

// Single-source shortest remaining train distance for player p respecting:
//   - train_budget >= rd.length on every open route traversed,
//   - assumed_owned_route (e.g., d.pending_route in kPhaseChoosePayment) treated as cost 0
//     and locking its 2p twin,
//   - forbidden_route (plus its 2p twin) excluded for bottleneck corridor cut evaluation.
inline std::array<int, kNumCities> budget_shortest_dists_from(const TicketToRideData& d, int p,
                                                              int start_city, int train_budget,
                                                              int assumed_owned_route = -1,
                                                              int forbidden_route = -1) {
  using v2_detail::at;
  constexpr int kInf = 999;
  std::array<int, kNumCities> dist{};
  dist.fill(kInf);
  if (start_city < 0 || start_city >= kNumCities) return dist;
  const auto& topo = map_topology();
  std::array<bool, kNumCities> used{};
  dist[at(start_city)] = 0;

  for (int step = 0; step < kNumCities; ++step) {
    int u = -1;
    int best = kInf;
    for (int c = 0; c < kNumCities; ++c) {
      if (!used[at(c)] && dist[at(c)] < best) {
        best = dist[at(c)];
        u = c;
      }
    }
    if (u < 0) break;
    used[at(u)] = true;
    for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
      const int r = topo.adj_routes[at(u)][at(i)];
      const auto& rd = kRoutes[at(r)];
      int cost = -1;
      if (d.route_owner[at(r)] == p || r == assumed_owned_route) {
        cost = 0;
      } else if (r != forbidden_route &&
                 v2_detail::is_effective_open(d, r, assumed_owned_route) &&
                 train_budget >= rd.length) {
        if (forbidden_route >= 0 && rd.twin_route == forbidden_route) continue;
        cost = rd.length;
      }
      if (cost < 0) continue;
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) dist[at(v)] = nd;
    }
  }
  return dist;
}

// Connected component IDs treating assumed_owned_route (if >= 0) as owned by p.
inline std::array<int, kNumCities> player_components_with_assumed(const TicketToRideData& d, int p,
                                                                  int assumed_owned_route = -1) {
  using v2_detail::at;
  std::array<int, kNumCities> comp{};
  comp.fill(-1);
  const auto& topo = map_topology();
  std::array<int, kNumCities> q{};
  int next_id = 0;
  for (int start = 0; start < kNumCities; ++start) {
    if (comp[at(start)] != -1) continue;
    int head = 0, tail = 0;
    comp[at(start)] = next_id;
    q[at(tail++)] = start;
    while (head < tail) {
      const int u = q[at(head++)];
      for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
        const int r = topo.adj_routes[at(u)][at(i)];
        if (d.route_owner[at(r)] != p && r != assumed_owned_route) continue;
        const auto& rd = kRoutes[at(r)];
        const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
        if (comp[at(v)] == -1) {
          comp[at(v)] = next_id;
          q[at(tail++)] = v;
        }
      }
    }
    ++next_id;
  }
  return comp;
}

// Opponent intent shortest distances ignoring `me`'s routes (only `opp`-owned routes cost 0;
// `me`-owned / twin-locked routes remain traversable at rd.length so blocked intent stays visible).
inline std::array<int, kNumCities> opp_unblocked_dists_from(const TicketToRideData& d, int opp,
                                                            int start_city) {
  using v2_detail::at;
  constexpr int kInf = 999;
  std::array<int, kNumCities> dist{};
  dist.fill(kInf);
  if (start_city < 0 || start_city >= kNumCities) return dist;
  const auto& topo = map_topology();
  std::array<bool, kNumCities> used{};
  dist[at(start_city)] = 0;
  for (int step = 0; step < kNumCities; ++step) {
    int u = -1;
    int best = kInf;
    for (int c = 0; c < kNumCities; ++c) {
      if (!used[at(c)] && dist[at(c)] < best) {
        best = dist[at(c)];
        u = c;
      }
    }
    if (u < 0) break;
    used[at(u)] = true;
    for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
      const int r = topo.adj_routes[at(u)][at(i)];
      const auto& rd = kRoutes[at(r)];
      const int cost = (d.route_owner[at(r)] == opp) ? 0 : rd.length;
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) dist[at(v)] = nd;
    }
  }
  return dist;
}

inline std::array<int, kNumCities> opp_pre_post_dists_from(
    const TicketToRideData& d, int opp, const std::array<std::int8_t, kNumRoutes>& post_routes,
    int start_city) {
  using v2_detail::at;
  constexpr int kInf = 999;
  std::array<int, kNumCities> dist{};
  dist.fill(kInf);
  if (start_city < 0 || start_city >= kNumCities) return dist;
  const auto& topo = map_topology();
  std::array<bool, kNumCities> used{};
  dist[at(start_city)] = 0;
  for (int step = 0; step < kNumCities; ++step) {
    int u = -1;
    int best = kInf;
    for (int c = 0; c < kNumCities; ++c) {
      if (!used[at(c)] && dist[at(c)] < best) {
        best = dist[at(c)];
        u = c;
      }
    }
    if (u < 0) break;
    used[at(u)] = true;
    for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
      const int r = topo.adj_routes[at(u)][at(i)];
      const auto& rd = kRoutes[at(r)];
      const int cost = (d.route_owner[at(r)] == opp && post_routes[at(r)] == 0) ? 0 : rd.length;
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) dist[at(v)] = nd;
    }
  }
  return dist;
}

// ---------------------------------------------------------------------------
// Sequential Card Deficit (Zero Double-Counting Across Routes)
// ---------------------------------------------------------------------------

struct SequentialDeficitResult {
  int true_total_card_deficit = 0;
  std::array<int, kNumColors> dedup_color_need{};   // Total colored route trains needed per color
  std::array<int, kNumColors> color_shortfall{};    // Net color cards short before wilds
  std::array<int, kNumColors> idle_after_colored{}; // Hand cards left per color for gray routes
  int gray_train_need = 0;
  int gray_shortfall = 0;
  int wild_need = 0;          // Minimum wilds required to cover colored + gray shortfalls
  int wild_used_from_hand = 0;
};

// Evaluates sequential non-overlapping card consumption across `chosen_routes_mask`:
//   1. Colored routes consume their matching color from `hand_counts` first.
//   2. Gray routes (sorted longest first) greedily consume the largest remaining idle color stack.
//   3. `hand_counts[kColorWild]` covers remaining colored + gray shortfalls without double-counting.
inline SequentialDeficitResult compute_sequential_card_deficit(
    const std::array<int, kNumCardTypes>& hand_counts,
    const std::array<std::int8_t, kNumRoutes>& chosen_routes_mask) {
  using v2_detail::at;
  SequentialDeficitResult out{};
  std::array<int, 24> gray_lens{};
  int gray_cnt = 0;

  for (int r = 0; r < kNumRoutes; ++r) {
    if (!chosen_routes_mask[at(r)]) continue;
    const auto& rd = kRoutes[at(r)];
    if (rd.color < kNumColors) {
      out.dedup_color_need[at(rd.color)] += rd.length;
    } else {
      out.gray_train_need += rd.length;
      if (gray_cnt < 24) gray_lens[at(gray_cnt++)] = rd.length;
    }
  }

  std::array<int, kNumColors> rem_hand{};
  int total_shortfall = 0;
  for (int c = 0; c < kNumColors; ++c) {
    const int have = std::max(0, hand_counts[at(c)]);
    const int need = out.dedup_color_need[at(c)];
    if (have >= need) {
      rem_hand[at(c)] = have - need;
    } else {
      out.color_shortfall[at(c)] = need - have;
      total_shortfall += need - have;
    }
  }
  out.idle_after_colored = rem_hand;

  // Assign longest gray routes first to largest remaining idle color stacks.
  std::sort(gray_lens.begin(), gray_lens.begin() + gray_cnt, std::greater<int>());
  for (int i = 0; i < gray_cnt; ++i) {
    const int len = gray_lens[at(i)];
    int best_c = 0;
    for (int c = 1; c < kNumColors; ++c) {
      if (rem_hand[at(c)] > rem_hand[at(best_c)]) best_c = c;
    }
    const int take = std::min(len, rem_hand[at(best_c)]);
    rem_hand[at(best_c)] -= take;
    const int miss = len - take;
    out.gray_shortfall += miss;
    total_shortfall += miss;
  }

  const int wilds = std::max(0, hand_counts[kColorWild]);
  out.wild_need = total_shortfall;
  out.wild_used_from_hand = std::min(wilds, total_shortfall);
  out.true_total_card_deficit = std::max(0, total_shortfall - wilds);
  return out;
}

struct EndgameActionCaps {
  std::array<int, kNumPlayers> rem_claims{};
  std::array<int, kNumPlayers> rem_additional_claims{};
  std::array<int, kNumPlayers> rem_draw_then_claim{};
};

// Exact endgame remaining action upper-bound state machine aligned with ttr_rules.cpp:148-180.
inline EndgameActionCaps compute_endgame_action_caps(const TicketToRideData& d,
                                                     int current_player, int me) {
  using v2_detail::at;
  EndgameActionCaps out{};
  if (d.terminal != 0) return out;

  const bool in_choose_pay =
      (d.phase == kPhaseChoosePayment && current_player >= 0 && current_player < kNumPlayers &&
       d.pending_route >= 0 && d.pending_route < kNumRoutes);
  const int assumed_r = in_choose_pay ? static_cast<int>(d.pending_route) : -1;

  std::array<int, kNumPlayers> eff_trains{};
  std::array<bool, kNumPlayers> has_open_fit{};
  for (int p = 0; p < kNumPlayers; ++p) {
    eff_trains[at(p)] = (in_choose_pay && p == current_player)
                            ? std::max(0, static_cast<int>(d.trains_left[at(p)]) -
                                              kRoutes[at(assumed_r)].length)
                            : std::max(0, static_cast<int>(d.trains_left[at(p)]));
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!v2_detail::is_effective_open(d, r, assumed_r)) continue;
      if (kRoutes[at(r)].length <= eff_trains[at(p)]) {
        has_open_fit[at(p)] = true;
        break;
      }
    }
  }

  if (d.final_turns_left >= 0) {
    // Once final_turns_left >= 0, drawing consumes the player's final turn (never draw-then-claim).
    out.rem_draw_then_claim.fill(0);
    const int cur = current_player;
    const int oth = 1 - cur;
    if (d.final_turns_left >= 2) {
      if (d.phase == kPhaseMainTurn) {
        out.rem_claims[at(cur)] = has_open_fit[at(cur)] ? 1 : 0;
        out.rem_additional_claims[at(cur)] = out.rem_claims[at(cur)];
      } else if (d.phase == kPhaseChoosePayment) {
        out.rem_claims[at(cur)] = 1;
        out.rem_additional_claims[at(cur)] = 0;
      } else {
        out.rem_claims[at(cur)] = 0;
        out.rem_additional_claims[at(cur)] = 0;
      }
      out.rem_claims[at(oth)] = has_open_fit[at(oth)] ? 1 : 0;
      out.rem_additional_claims[at(oth)] = out.rem_claims[at(oth)];
    } else if (d.final_turns_left == 1) {
      if (d.phase == kPhaseMainTurn) {
        out.rem_claims[at(cur)] = has_open_fit[at(cur)] ? 1 : 0;
        out.rem_additional_claims[at(cur)] = out.rem_claims[at(cur)];
      } else if (d.phase == kPhaseChoosePayment) {
        out.rem_claims[at(cur)] = 1;
        out.rem_additional_claims[at(cur)] = 0;
      } else {
        out.rem_claims[at(cur)] = 0;
        out.rem_additional_claims[at(cur)] = 0;
      }
      out.rem_claims[at(oth)] = 0;
      out.rem_additional_claims[at(oth)] = 0;
    }
    return out;
  }

  for (int p = 0; p < kNumPlayers; ++p) {
    if (in_choose_pay && p == current_player) {
      if (eff_trains[at(p)] <= kEndTriggerTrains) {
        // Paying pending_route triggers final_turns_left = 2 -> at most 1 future claim, 0 draw-then-claim.
        out.rem_additional_claims[at(p)] = has_open_fit[at(p)] ? 1 : 0;
        out.rem_claims[at(p)] = 1 + out.rem_additional_claims[at(p)];
        out.rem_draw_then_claim[at(p)] = 0;
      } else {
        out.rem_additional_claims[at(p)] = has_open_fit[at(p)] ? 99 : 0;
        out.rem_claims[at(p)] = 1 + out.rem_additional_claims[at(p)];
        out.rem_draw_then_claim[at(p)] = has_open_fit[at(p)] ? 1 : 0;
      }
    } else {
      out.rem_claims[at(p)] = has_open_fit[at(p)] ? 99 : 0;
      out.rem_additional_claims[at(p)] = out.rem_claims[at(p)];
      out.rem_draw_then_claim[at(p)] = has_open_fit[at(p)] ? 1 : 0;
    }
  }
  (void)me;
  return out;
}

struct CoalescedPlanV2 {
  int union_trains = 0;
  int open_segments = 0;
  bool any_impossible = false;
  std::array<std::int8_t, kNumRoutes> chosen_routes{};
  SequentialDeficitResult seq_deficit{};
};

// Budget-aware Steiner-greedy ticket coalescing with sequential deficit evaluation.
inline CoalescedPlanV2 evaluate_coalesced_tickets_v2(
    const TicketToRideData& d, int me, const std::vector<int>& ticket_ids, int train_budget,
    int assumed_owned_route = -1,
    const std::array<int, kNumCardTypes>* hand_override = nullptr,
    bool immediate_pay_only = false) {
  using v2_detail::at;
  CoalescedPlanV2 out{};
  std::array<int, kNumCardTypes> hand{};
  if (hand_override) {
    hand = *hand_override;
  } else {
    for (int c = 0; c < kNumCardTypes; ++c) {
      hand[at(c)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
    }
  }
  if (ticket_ids.empty()) return out;

  const auto& topo = map_topology();
  std::vector<int> sorted_t = ticket_ids;
  std::sort(sorted_t.begin(), sorted_t.end(), [&](int ta, int tb) {
    const int da = topo.base_dist[at(kTickets[at(ta)].city_a)][at(kTickets[at(ta)].city_b)];
    const int db = topo.base_dist[at(kTickets[at(tb)].city_a)][at(kTickets[at(tb)].city_b)];
    if (da != db) return da > db;
    return ta < tb;
  });

  constexpr int kInf = 1000000;
  for (int tid : sorted_t) {
    const auto& td = kTickets[at(tid)];
    std::array<int, kNumCities> dist{};
    dist.fill(kInf);
    std::array<int, kNumCities> prev_c{};
    prev_c.fill(-1);
    std::array<int, kNumCities> prev_r{};
    prev_r.fill(-1);
    std::array<bool, kNumCities> used{};
    dist[at(td.city_a)] = 0;

    for (int step = 0; step < kNumCities; ++step) {
      int u = -1;
      int best = kInf;
      for (int c = 0; c < kNumCities; ++c) {
        if (!used[at(c)] && dist[at(c)] < best) {
          best = dist[at(c)];
          u = c;
        }
      }
      if (u < 0 || u == td.city_b) break;
      used[at(u)] = true;
      for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
        const int r = topo.adj_routes[at(u)][at(i)];
        const auto& rd = kRoutes[at(r)];
        int cost = -1;
        if (d.route_owner[at(r)] == me || r == assumed_owned_route || out.chosen_routes[at(r)]) {
          cost = 0;
        } else if (v2_detail::is_effective_open(d, r, assumed_owned_route) &&
                   train_budget >= rd.length) {
          if (immediate_pay_only && v2_detail::min_wilds_hand(hand, r) < 0) continue;
          cost = rd.length * 16 + v2_detail::min_card_deficit_hand(hand, r);
        }
        if (cost < 0) continue;
        const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
        const int nd = best + cost;
        if (nd < dist[at(v)]) {
          dist[at(v)] = nd;
          prev_c[at(v)] = u;
          prev_r[at(v)] = r;
        }
      }
    }
    if (dist[at(td.city_b)] >= kInf) {
      out.any_impossible = true;
      continue;
    }
    int cur = td.city_b;
    while (cur != td.city_a && cur >= 0) {
      const int r = prev_r[at(cur)];
      if (r >= 0 && d.route_owner[at(r)] != me && r != assumed_owned_route &&
          !out.chosen_routes[at(r)]) {
        out.chosen_routes[at(r)] = 1;
        out.union_trains += kRoutes[at(r)].length;
        out.open_segments += 1;
      }
      cur = prev_c[at(cur)];
    }
  }
  out.seq_deficit = compute_sequential_card_deficit(hand, out.chosen_routes);
  return out;
}

// ---------------------------------------------------------------------------
// Module 5A: Card Supply Conservation, Deck Reshuffle & 3-Wild Wipe Physics
// ---------------------------------------------------------------------------

struct CardSupplyAndDeckPhysics {
  TtrCardSupplySummary sup{};
  std::array<float, kNumCardTypes> expected_opp_cards{};
  std::array<float, kNumCardTypes> p_blind_deck{};
  std::array<float, kNumCardTypes> p_reshuffle_disc{};
  // Exact physical upper bound on opponent holding (c + wild) and max of color c alone.
  std::array<int, kNumColors> opp_phys_max_col_only{};
  std::array<int, kNumColors> opp_phys_max_cw{};
  int opp_phys_max_wild = 0;

  // True public + deck non-wild count bounds (never inflates with opp_unknown_hand!).
  int avail_non_wild_min = 0;
  int avail_non_wild_max = 0;
  float avail_non_wild_expected = 0.0f;

  // Three-locomotive market wipe risk (both face_up_wild==2 single flip & ==1 two-draw cascade).
  float p_three_wild_wipe = 0.0f;
  float p_one_wild_double_flip_wipe = 0.0f;
  bool deck_empty = false;
  bool reshuffle_imminent_2 = false;
  bool reshuffle_imminent_5 = false;
  float p_no_reshuffle_before_end = 0.0f;
};

inline CardSupplyAndDeckPhysics compute_card_supply_and_deck_physics(
    const TicketToRideData& d, int me, const TtrBeliefMemory* mem, int est_rem_turns = 12) {
  using v2_detail::at;
  using v2_detail::clampf;
  const int opp = 1 - me;
  CardSupplyAndDeckPhysics out{};
  out.sup = compute_card_supply_summary(d, me, mem);

  const int disc_tot = d.discard_total();
  const int deck_sz = static_cast<int>(d.train_deck_size);

  int forced_extra_sum = 0;
  std::array<int, kNumCardTypes> flex_unknown{};
  int total_flex = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int forced = std::max(0, out.sup.unknown_cards[at(c)] - out.sup.effective_deck_cap[at(c)]);
    forced_extra_sum += forced;
    flex_unknown[at(c)] = out.sup.effective_deck_cap[at(c)];
    total_flex += flex_unknown[at(c)];
  }
  const int opp_flex_hand = std::max(
      0, static_cast<int>(d.hand_count[at(opp)]) - out.sup.known_opp_sum - forced_extra_sum);
  const float opp_unknown_share =
      (total_flex > 0)
          ? clampf(static_cast<float>(opp_flex_hand) / static_cast<float>(total_flex), 0.0f, 1.0f)
          : 0.0f;

  int pub_non_wild = 0;
  int unknown_non_wild = 0;
  float expected_opp_unknown_non_wild = 0.0f;
  int total_deck_cap_non_wild = 0;

  for (int c = 0; c < kNumCardTypes; ++c) {
    out.expected_opp_cards[at(c)] =
        static_cast<float>(out.sup.guaranteed_opp_cards[at(c)]) +
        opp_unknown_share * static_cast<float>(flex_unknown[at(c)]);
    out.p_reshuffle_disc[at(c)] =
        (disc_tot > 0) ? (static_cast<float>(d.discard_counts[at(c)]) / static_cast<float>(disc_tot))
                       : 0.0f;
    if (deck_sz > 0 && out.sup.total_unknown_cards > 0) {
      // Weight blind-deck draw probability by effective_deck_cap vs total_unknown_cards.
      const float expected_in_deck =
          std::max(0.0f, static_cast<float>(out.sup.unseen_cards[at(c)]) - out.expected_opp_cards[at(c)]);
      out.p_blind_deck[at(c)] = clampf(expected_in_deck / static_cast<float>(deck_sz), 0.0f, 1.0f);
    } else {
      out.p_blind_deck[at(c)] = out.p_reshuffle_disc[at(c)];
    }

    if (c < kNumColors) {
      pub_non_wild += static_cast<int>(d.face_up_counts[at(c)]) +
                      static_cast<int>(d.discard_counts[at(c)]);
      unknown_non_wild += out.sup.unknown_cards[at(c)];
      total_deck_cap_non_wild += out.sup.effective_deck_cap[at(c)];
      const int known_opp_c = mem ? static_cast<int>(mem->min_known_hand[at(opp)][at(c)]) : 0;
      expected_opp_unknown_non_wild += std::max(0.0f, out.expected_opp_cards[at(c)] - known_opp_c);
    }
  }

  // Re-normalize p_blind_deck so sum == 1.0 when deck_sz > 0.
  if (deck_sz > 0) {
    float psum = 0.0f;
    for (int c = 0; c < kNumCardTypes; ++c) psum += out.p_blind_deck[at(c)];
    if (psum > 1e-6f) {
      for (int c = 0; c < kNumCardTypes; ++c) out.p_blind_deck[at(c)] /= psum;
    }
  }

  // Physical upper bounds on opponent hand composition.
  const int opp_hand = std::max(0, static_cast<int>(d.hand_count[at(opp)]));
  const int known_wild = mem ? static_cast<int>(mem->min_known_hand[at(opp)][kColorWild]) : 0;
  const int other_known_for_wild = std::max(0, out.sup.known_opp_sum - known_wild);
  out.opp_phys_max_wild = std::min(std::max(0, opp_hand - other_known_for_wild),
                                   out.sup.unseen_cards[kColorWild]);
  for (int c = 0; c < kNumColors; ++c) {
    const int known_c = mem ? static_cast<int>(mem->min_known_hand[at(opp)][at(c)]) : 0;
    const int other_known_c = std::max(0, out.sup.known_opp_sum - known_c);
    out.opp_phys_max_col_only[at(c)] =
        std::min(std::max(0, opp_hand - other_known_c), out.sup.unseen_cards[at(c)]);
    const int other_known_cw = std::max(0, out.sup.known_opp_sum - known_c - known_wild);
    out.opp_phys_max_cw[at(c)] =
        std::min(std::max(0, opp_hand - other_known_cw),
                 out.sup.unseen_cards[at(c)] + out.sup.unseen_cards[kColorWild]);
  }

  // Exact non-wild availability for 3-wild wipe immunity (excluding opp unknown hand).
  const int min_deck_non_wild =
      std::max(0, deck_sz - out.sup.effective_deck_cap[kColorWild]);
  const int max_deck_non_wild = std::min(deck_sz, std::min(unknown_non_wild, total_deck_cap_non_wild));
  const float exp_deck_non_wild = clampf(
      static_cast<float>(unknown_non_wild) - expected_opp_unknown_non_wild,
      static_cast<float>(min_deck_non_wild), static_cast<float>(max_deck_non_wild));
  out.avail_non_wild_min = pub_non_wild + min_deck_non_wild;
  out.avail_non_wild_max = pub_non_wild + max_deck_non_wild;
  out.avail_non_wild_expected = static_cast<float>(pub_non_wild) + exp_deck_non_wild;

  // 3-Wild market wipe risk (face_up_wild == 2 or face_up_wild == 1 double-flip).
  const bool wipe_possible =
      (out.avail_non_wild_max >= 3) && (deck_sz > 0 || disc_tot > 0);
  const float wipe_weight =
      (out.avail_non_wild_min >= 3)
          ? 1.0f
          : (wipe_possible ? clampf(out.avail_non_wild_expected / 3.0f, 0.0f, 1.0f) : 0.0f);
  const int fu_wild = static_cast<int>(d.face_up_counts[kColorWild]);
  if (wipe_possible) {
    if (fu_wild == 2) {
      out.p_three_wild_wipe = wipe_weight * out.p_blind_deck[kColorWild];
    } else if (fu_wild == 1) {
      // Two consecutive non-wild face-up draws flipping 2 wilds (across deck/reshuffle if deck_sz<=1).
      const float p1 = out.p_blind_deck[kColorWild];
      float p2 = 0.0f;
      if (deck_sz >= 2) {
        const float exp_deck_w = std::max(
            0.0f, static_cast<float>(out.sup.unseen_cards[kColorWild]) -
                      out.expected_opp_cards[kColorWild]);
        p2 = clampf((exp_deck_w - p1) / static_cast<float>(std::max(1, deck_sz - 1)), 0.0f, 1.0f);
      } else {
        p2 = out.p_reshuffle_disc[kColorWild];
      }
      out.p_one_wild_double_flip_wipe = wipe_weight * clampf(p1 * p2, 0.0f, 1.0f);
      out.p_three_wild_wipe = out.p_one_wild_double_flip_wipe;
    }
  }

  out.deck_empty = (deck_sz == 0);
  out.reshuffle_imminent_2 = (deck_sz > 0 && deck_sz <= 2);
  out.reshuffle_imminent_5 = (deck_sz > 0 && deck_sz <= 5);
  const float expected_draws_left = 2.4f * static_cast<float>(std::max(0, est_rem_turns));
  out.p_no_reshuffle_before_end =
      (deck_sz >= 6)
          ? clampf((static_cast<float>(deck_sz) - expected_draws_left) / 14.0f, 0.0f, 1.0f)
          : 0.0f;
  return out;
}

// ---------------------------------------------------------------------------
// Module 4A: Realistic Open-Corridor Rush Clock & Free-Train Conversion Rate
// ---------------------------------------------------------------------------

// Estimates minimum turns for player p to reduce trains_left[p] <= kEndTriggerTrains (2):
//   - Scans descending open physical corridor lengths (deduping 2p double-tracks)
//   - Accumulates claim turns until remaining trains <= 2
//   - Adds draw deficit turns plus color-set dispersion correction when hand is fragmented
inline int estimate_realistic_min_turns_to_end(
    const TicketToRideData& d, int p, const CardSupplyAndDeckPhysics* phys = nullptr,
    int* out_max_playable_len_hint = nullptr) {
  using v2_detail::at;
  const int trains = static_cast<int>(d.trains_left[at(p)]);
  const int need_drop = trains - kEndTriggerTrains;
  if (need_drop <= 0) {
    if (out_max_playable_len_hint) *out_max_playable_len_hint = 0;
    return 0;
  }

  std::array<int, kNumRoutes> open_lens{};
  int open_cnt = 0;
  int max_len = 0;
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!is_route_open(d, r)) continue;
    const auto& rd = kRoutes[at(r)];
    // Deduplicate 2p double-track corridor (only 1 of twin pair can ever be claimed).
    if (rd.twin_route >= 0 && rd.twin_route < r) continue;
    if (rd.length <= trains) {
      open_lens[at(open_cnt++)] = rd.length;
      max_len = std::max(max_len, rd.length);
    }
  }
  if (out_max_playable_len_hint) *out_max_playable_len_hint = max_len;
  std::sort(open_lens.begin(), open_lens.begin() + open_cnt, std::greater<int>());

  int rem_trains = trains;
  int claim_turns = 0;
  int cards_needed = 0;
  int first_len = 0;
  for (int i = 0; i < open_cnt && rem_trains > kEndTriggerTrains; ++i) {
    const int L = open_lens[at(i)];
    if (L <= rem_trains) {
      if (claim_turns == 0) first_len = L;
      rem_trains -= L;
      cards_needed += L;
      ++claim_turns;
    }
  }
  if (rem_trains > kEndTriggerTrains) {
    const int fallback_rem = rem_trains - kEndTriggerTrains;
    claim_turns += (fallback_rem + 2) / 3;
    cards_needed += fallback_rem;
  }

  const int hand_cnt = std::max(0, static_cast<int>(d.hand_count[at(p)]));
  const int card_deficit = std::max(0, cards_needed - hand_cnt);
  int draw_turns = (card_deficit + 1) / 2;

  // Color-set constraint correction: having total cards >= first_len doesn't mean a single
  // color + wilds can immediately pay for the top corridor!
  if (claim_turns > 0 && first_len > 0) {
    int max_set = 0;
    if (d.hand_counts[at(p)][0] >= 0) {
      const int w = std::max(0, static_cast<int>(d.hand_counts[at(p)][kColorWild]));
      for (int c = 0; c < kNumColors; ++c) {
        max_set = std::max(max_set, static_cast<int>(d.hand_counts[at(p)][at(c)]) + w);
      }
    } else if (phys) {
      float best_exp = 0.0f;
      for (int c = 0; c < kNumColors; ++c) {
        best_exp = std::max(best_exp, phys->expected_opp_cards[at(c)]);
      }
      max_set = static_cast<int>(std::ceil(best_exp + phys->expected_opp_cards[kColorWild]));
    } else {
      max_set = hand_cnt;
    }
    const int set_short = std::max(0, first_len - max_set);
    if (set_short > 0) {
      // At least ceil(set_short / 2) draws needed if hand is rainbow-spread even when total cards >= first_len.
      draw_turns = std::max(draw_turns, (set_short + 1) / 2);
    }
  }

  return claim_turns + draw_turns;
}

// Estimates expected route points per free train from open 4..6 length corridors on board.
inline float estimate_pts_per_free_train(const TicketToRideData& d, int opp_min_turns) {
  using v2_detail::at;
  using v2_detail::clampf;
  float weighted_pts = 0.0f;
  float weighted_len = 0.0f;
  int big_corridor_trains = 0;
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!is_route_open(d, r)) continue;
    const auto& rd = kRoutes[at(r)];
    if (rd.twin_route >= 0 && rd.twin_route < r) continue;
    if (rd.length >= 4) {
      big_corridor_trains += rd.length;
      weighted_pts += static_cast<float>(kRoutePoints[at(rd.length)]);
      weighted_len += static_cast<float>(rd.length);
    } else if (rd.length == 3) {
      weighted_pts += 0.35f * static_cast<float>(kRoutePoints[at(rd.length)]);
      weighted_len += 0.35f * static_cast<float>(rd.length);
    }
  }
  const float base_rate =
      (weighted_len > 1e-6f) ? clampf(weighted_pts / weighted_len, 1.0f, 2.35f) : 1.0f;
  // Discount slightly if few big corridors remain or opponent can close immediately.
  const float tempo_factor =
      (opp_min_turns <= 1) ? 0.35f : ((opp_min_turns <= 3) ? 0.65f : 0.85f);
  const float density_factor = (big_corridor_trains >= 18) ? 1.0f : 0.82f;
  return base_rate * tempo_factor * density_factor;
}

// ---------------------------------------------------------------------------
// Module 3: Opponent Unblocked Intent, -3 Lock & Undiluted Block Score
// ---------------------------------------------------------------------------

struct OppTicketPosteriorResult {
  std::array<std::array<int, kNumCities>, kNumCities> opp_dists{};
  std::array<std::array<int, kNumCities>, kNumCities> opp_unblocked_dists{};
  std::array<float, kNumTickets> w_intent{};
  std::array<float, kNumTickets> p_opp_holds{};
  std::array<float, kNumTickets> p_done{};
  std::array<float, kNumRoutes> opp_block_score{};
  int locked_cnt = 0;
  float opp_expected_pos_vp = 0.0f;
  float opp_expected_neg_vp = 0.0f;
  float opp_expected_done_cnt = 0.0f;
  float opp_expected_unfin_cnt = 0.0f;
  float opp_stand_pat_pos_vp = 0.0f;
  float opp_stand_pat_neg_vp = 0.0f;
  float opp_est_rem_ticket_trains = 0.0f;
};

inline OppTicketPosteriorResult compute_opp_ticket_posterior(
    const TicketToRideData& d, int current_player, int me, const TtrBeliefMemory* mem,
    const CardSupplyAndDeckPhysics& phys, int my_min_turns_to_end, int opp_min_turns_to_end,
    const EndgameActionCaps& caps) {
  using v2_detail::at;
  using v2_detail::clampf;
  const int opp = 1 - me;
  OppTicketPosteriorResult out{};
  const auto& topo = map_topology();
  const auto& base_col = v2_detail::base_ticket_colors();

  std::array<int, kNumCities> opp_deg{};
  int opp_post_cnt = 0;
  for (int r = 0; r < kNumRoutes; ++r) {
    if (d.route_owner[at(r)] == opp) {
      const auto& rd = kRoutes[at(r)];
      opp_deg[at(rd.city_a)] += 1;
      opp_deg[at(rd.city_b)] += 1;
      if (mem && mem->post_ticket_route[at(opp)][at(r)] != 0) ++opp_post_cnt;
    }
  }

  for (int c = 0; c < kNumCities; ++c) {
    out.opp_dists[at(c)] = shortest_dists_from(d, opp, c);
    out.opp_unblocked_dists[at(c)] = opp_unblocked_dists_from(d, opp, c);
  }
  std::array<std::array<int, kNumCities>, kNumCities> opp_pre_post{};
  if (mem && opp_post_cnt > 0) {
    for (int c = 0; c < kNumCities; ++c) {
      opp_pre_post[at(c)] =
          opp_pre_post_dists_from(d, opp, mem->post_ticket_route[at(opp)], c);
    }
  } else {
    opp_pre_post = out.opp_unblocked_dists;
  }

  const int opp_first_r = mem ? static_cast<int>(mem->first_route[at(opp)]) : -1;
  const int opp_second_r = mem ? static_cast<int>(mem->second_route[at(opp)]) : -1;
  const auto unavail = compute_unavailable_for_opp(d, me);

  std::array<bool, kNumTickets> is_unlocked_cand{};
  float min_unlocked_w = 1e9f;

  for (int t = 0; t < kNumTickets; ++t) {
    if (unavail[at(t)]) continue;
    const auto& td = kTickets[at(t)];
    const int ca = td.city_a;
    const int cb = td.city_b;
    const int ba = d.buried_above[at(me)][at(t)];
    if (ba == -3) {
      out.p_opp_holds[at(t)] = 1.0f;
      out.w_intent[at(t)] = 10.0f;
      ++out.locked_cnt;
      continue;
    }

    is_unlocked_cand[at(t)] = true;
    const int unb_rem = out.opp_unblocked_dists[at(ca)][at(cb)];
    const int opp_rem = out.opp_dists[at(ca)][at(cb)];
    const int pre_post_rem = opp_pre_post[at(ca)][at(cb)];
    const int base_d = std::max(1, topo.base_dist[at(ca)][at(cb)]);

    const float unblocked_progress =
        (unb_rem >= 999) ? 0.0f
                         : clampf(1.0f - static_cast<float>(unb_rem) / static_cast<float>(base_d),
                                  0.0f, 1.0f);
    const int touches = (opp_deg[at(ca)] > 0 ? 1 : 0) + (opp_deg[at(cb)] > 0 ? 1 : 0);
    const int loose_touches = (opp_deg[at(ca)] == 1 ? 1 : 0) + (opp_deg[at(cb)] == 1 ? 1 : 0);

    // Never collapse blocked tickets to 0.08! Use unblocked_progress + historical cues.
    float w = 0.12f + 2.4f * unblocked_progress + 0.35f * static_cast<float>(touches) +
              0.55f * static_cast<float>(loose_touches);
    if (unb_rem == 0) {
      w += 1.6f + 0.05f * static_cast<float>(td.points);
    }

    auto route_on_unblocked_path = [&](int r) -> bool {
      if (r < 0 || r >= kNumRoutes) return false;
      const auto& rd = kRoutes[at(r)];
      const int cost_in = (d.route_owner[at(r)] == opp) ? 0 : rd.length;
      const int best_with = std::min(
          out.opp_unblocked_dists[at(ca)][at(rd.city_a)] + cost_in +
              out.opp_unblocked_dists[at(cb)][at(rd.city_b)],
          out.opp_unblocked_dists[at(ca)][at(rd.city_b)] + cost_in +
              out.opp_unblocked_dists[at(cb)][at(rd.city_a)]);
      return best_with <= unb_rem;
    };
    if (route_on_unblocked_path(opp_first_r)) w += 0.65f;
    if (route_on_unblocked_path(opp_second_r)) w += 0.45f;

    // Post-ticket pivot route distance reduction gain.
    const int pivot_gain =
        (pre_post_rem < 999 && unb_rem < 999) ? std::max(0, pre_post_rem - unb_rem) : 0;
    if (pivot_gain > 0) {
      w += clampf(0.25f * static_cast<float>(pivot_gain), 0.0f, 1.5f);
    }

    // Midgame ticket draw rejection / free_mask inference.
    if (mem && mem->ticket_draws[at(opp)] > 0) {
      const bool in_free =
          ((mem->first_mid_ticket_free_mask[at(opp)] & (1 << t)) != 0) ||
          ((mem->last_mid_ticket_free_mask[at(opp)] & (1 << t)) != 0);
      if (ba == -4) {
        if (in_free) {
          w += 1.8f;  // Dealt when already free & opp kept >=1: almost certainly kept!
        } else {
          // Dealt & opp rejected at least 1 ticket; if far/unfinishable at draw time, strongly penalize.
          const int draw_tl = (mem->last_ticket_draw_trains[at(opp)] >= 0)
                                  ? static_cast<int>(mem->last_ticket_draw_trains[at(opp)])
                                  : static_cast<int>(d.trains_left[at(opp)]);
          if (unb_rem > draw_tl || (mem->last_tickets_kept[at(opp)] == 1 && unb_rem >= 10)) {
            w *= 0.20f;
          } else {
            w *= 0.65f;
          }
        }
      } else if (in_free && mem->last_tickets_kept[at(opp)] == 1 && unb_rem == 0) {
        w += 0.25f;
      }
    }

    // Remaining open-route color affinity using compute_card_supply_summary expected hand.
    if (opp_rem > 0 && opp_rem < 999) {
      float match_num = 0.0f;
      float match_den = 0.0f;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        if (rd.color >= kNumColors) continue;
        const int best_with = std::min(
            out.opp_dists[at(ca)][at(rd.city_a)] + rd.length +
                out.opp_dists[at(cb)][at(rd.city_b)],
            out.opp_dists[at(ca)][at(rd.city_b)] + rd.length +
                out.opp_dists[at(cb)][at(rd.city_a)]);
        if (best_with <= opp_rem) {
          match_num += std::min(static_cast<float>(rd.length), phys.expected_opp_cards[at(rd.color)]);
          match_den += static_cast<float>(rd.length);
        }
      }
      if (match_den > 1e-6f) {
        const float color_affinity = clampf(match_num / match_den, 0.0f, 1.0f);
        w += 0.65f * color_affinity;
      }
    }
    if (mem) {
      float pass_pen = 0.0f;
      for (int c = 0; c < kNumColors; ++c) {
        pass_pen += base_col[at(t)][at(c)] *
                    static_cast<float>(mem->faceup_passed_strong[at(opp)][at(c)]);
      }
      w = std::max(0.02f, w - 0.12f * pass_pen);
    }

    out.w_intent[at(t)] = w;
    min_unlocked_w = std::min(min_unlocked_w, w);
  }

  // Subtract background noise floor and normalize to remaining unknown opponent tickets via water-filling.
  const int rem_opp_tickets =
      std::max(0, static_cast<int>(d.ticket_count[at(opp)]) - out.locked_cnt);
  if (rem_opp_tickets > 0) {
    const float floor_val = (min_unlocked_w < 1e8f) ? (0.80f * min_unlocked_w) : 0.0f;
    std::array<float, kNumTickets> excess{};
    for (int t = 0; t < kNumTickets; ++t) {
      if (is_unlocked_cand[at(t)]) {
        excess[at(t)] = std::max(0.005f, out.w_intent[at(t)] - floor_val);
      }
    }
    float rem_mass = static_cast<float>(rem_opp_tickets);
    std::array<bool, kNumTickets> capped{};
    for (int iter = 0; iter < 4; ++iter) {
      float sum_free = 0.0f;
      for (int t = 0; t < kNumTickets; ++t) {
        if (is_unlocked_cand[at(t)] && !capped[at(t)]) sum_free += excess[at(t)];
      }
      if (sum_free <= 1e-6f || rem_mass <= 1e-6f) break;
      bool any_capped = false;
      for (int t = 0; t < kNumTickets; ++t) {
        if (!is_unlocked_cand[at(t)] || capped[at(t)]) continue;
        const float p = rem_mass * (excess[at(t)] / sum_free);
        if (p >= 1.0f) {
          out.p_opp_holds[at(t)] = 1.0f;
          capped[at(t)] = true;
          rem_mass -= 1.0f;
          any_capped = true;
        } else {
          out.p_opp_holds[at(t)] = p;
        }
      }
      if (!any_capped) break;
    }
  }

  // Evaluate completion probability p_done[t], symmetric stand-pat VP, and undiluted block scores.
  const int opp_trains = static_cast<int>(d.trains_left[at(opp)]);
  const bool opp_zero_turns = (caps.rem_claims[at(opp)] <= 0);
  (void)current_player;
  for (int t = 0; t < kNumTickets; ++t) {
    const float p_hold = out.p_opp_holds[at(t)];
    if (p_hold <= 1e-6f) continue;
    const auto& td = kTickets[at(t)];
    const int opp_rem = out.opp_dists[at(td.city_a)][at(td.city_b)];
    const int base_d = std::max(1, topo.base_dist[at(td.city_a)][at(td.city_b)]);

    if (opp_rem == 0) {
      out.p_done[at(t)] = 1.0f;
      out.opp_expected_pos_vp += p_hold * static_cast<float>(td.points);
      out.opp_expected_done_cnt += p_hold;
      out.opp_stand_pat_pos_vp += p_hold * static_cast<float>(td.points);
      continue;
    }

    out.opp_stand_pat_neg_vp += p_hold * static_cast<float>(td.points);

    if (opp_rem >= 999 || opp_rem > opp_trains || opp_zero_turns) {
      out.p_done[at(t)] = 0.0f;
      out.opp_expected_neg_vp += p_hold * static_cast<float>(td.points);
      continue;
    }

    const float blocked_prog =
        clampf(1.0f - static_cast<float>(opp_rem) / static_cast<float>(base_d), 0.0f, 1.0f);
    float p_fin = clampf(0.25f + 0.65f * blocked_prog, 0.15f, 0.90f);
    if (d.final_turns_left >= 0) {
      // Only 1 turn left for opp: check if opp has a 1-route bridge (open and <= opp_trains).
      const auto opp_comps = player_components(d, opp);
      bool one_bridge = false;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        if (opp_trains < rd.length) continue;
        if ((opp_comps[at(td.city_a)] == opp_comps[at(rd.city_a)] &&
             opp_comps[at(td.city_b)] == opp_comps[at(rd.city_b)]) ||
            (opp_comps[at(td.city_a)] == opp_comps[at(rd.city_b)] &&
             opp_comps[at(td.city_b)] == opp_comps[at(rd.city_a)])) {
          one_bridge = true;
          break;
        }
      }
      if (!one_bridge) p_fin = 0.0f;
    } else if (my_min_turns_to_end <= 1 && opp_rem > 6) {
      p_fin *= 0.30f;
    } else if (opp_min_turns_to_end < 0) {
      p_fin *= 1.0f;
    }
    out.p_done[at(t)] = p_fin;
    out.opp_expected_pos_vp += p_hold * p_fin * static_cast<float>(td.points);
    out.opp_expected_neg_vp += p_hold * (1.0f - p_fin) * static_cast<float>(td.points);
    out.opp_expected_done_cnt += p_hold * p_fin;
    out.opp_est_rem_ticket_trains += p_hold * static_cast<float>(opp_rem) * 0.78f;

    // Undiluted corridor blocking impact (only unfinished tickets accumulate!).
    if (p_hold > 0.015f) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        const int best_with = std::min(
            out.opp_dists[at(td.city_a)][at(rd.city_a)] + rd.length +
                out.opp_dists[at(td.city_b)][at(rd.city_b)],
            out.opp_dists[at(td.city_a)][at(rd.city_b)] + rd.length +
                out.opp_dists[at(td.city_b)][at(rd.city_a)]);
        if (best_with > opp_rem) continue;
        const int alt = shortest_dists_from(d, opp, td.city_a, r)[at(td.city_b)];
        const int detour = (alt >= 999) ? 20 : std::min(20, std::max(0, alt - opp_rem));
        if (detour > 0) {
          const float kill_bonus =
              (alt >= 999 || alt > opp_trains) ? (0.9f * static_cast<float>(td.points)) : 0.0f;
          out.opp_block_score[at(r)] += p_hold * (static_cast<float>(detour) + kill_bonus);
        }
      }
    }
  }
  out.opp_expected_unfin_cnt =
      std::max(0.0f, static_cast<float>(d.ticket_count[at(opp)]) - out.opp_expected_done_cnt);
  return out;
}

// ---------------------------------------------------------------------------
// Module 1B: Optimal Feasible Ticket Subset (Stop-Loss) & KeepMask V2
// ---------------------------------------------------------------------------

struct OptimalSubsetPlan {
  int eff_trains_left = 0;
  int assumed_owned_route = -1;
  std::array<std::array<int, kNumCities>, kNumCities> me_dists{};
  std::array<int, kNumCities> my_comps{};

  std::vector<int> candidate_ids;
  std::uint32_t optimal_subset_mask = 0;
  std::array<bool, kNumTickets> in_optimal_subset{};
  std::array<bool, kNumTickets> should_abandon{};

  CoalescedPlanV2 plan{};
  int completed_cnt = 0;
  int completed_vp = 0;
  int unfinished_cnt = 0;
  int kept_vp = 0;
  int abandoned_vp = 0;
  int free_rem_trains = 0;
  float usable_free_trains = 0.0f;
  float est_pts_per_free_train = 0.0f;
  float best_objective = 0.0f;

  // Deduplicated active demand and VP-weighted route importance (only from optimal_subset!).
  std::array<float, kNumColors + 1> plan_color_need{};
  std::array<float, kNumRoutes> active_ticket_weight_sum{};
  std::array<int, kNumRoutes> route_bottleneck_delta{};

  // Per-slot (0..2) independent offered-ticket shortest-path route masks & KeepMask 1..7 scores.
  std::array<std::array<std::int8_t, kNumRoutes>, 3> offered_slot_opt_routes{};
  std::array<float, 7> keep_mask_scores_v2{};
  int best_keep_mask = 0;
  std::array<bool, 3> best_keep_feasible_offered{};
};

inline bool can_finish_in_final_countdown_v2(
    const TicketToRideData& d, int current_player, int me, int ca, int cb,
    const std::array<std::array<int, kNumCities>, kNumCities>& me_dists,
    const std::array<int, kNumCities>& my_comps, int eff_trains_left,
    int assumed_owned_route) {
  using v2_detail::at;
  if (me_dists[at(ca)][at(cb)] == 0) return true;
  if (me_dists[at(ca)][at(cb)] >= 999 || me_dists[at(ca)][at(cb)] > eff_trains_left) {
    return false;
  }
  const bool no_more_draws =
      (d.final_turns_left >= 0) ||
      (assumed_owned_route >= 0 && eff_trains_left <= kEndTriggerTrains);
  if (!no_more_draws) return true;
  const int my_rem_turns =
      (d.final_turns_left < 0)
          ? 1
          : ((d.final_turns_left >= 2) ? 1 : ((current_player == me) ? 1 : 0));
  if (my_rem_turns <= 0) return false;
  if (d.final_turns_left >= 0 && current_player == me) {
    if (d.phase == kPhaseDrawSecond || d.phase == kPhaseKeepTickets ||
        d.phase == kPhaseChoosePayment) {
      // In ChoosePayment, pending_route is already assumed owned in me_dists; no 2nd route allowed.
      return false;
    }
  }
  // 1 turn remaining: must bridge my_comps[ca] and my_comps[cb] in 1 currently-affordable route.
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!v2_detail::is_effective_open(d, r, assumed_owned_route)) continue;
    if (kRoutes[at(r)].length > eff_trains_left) continue;
    if (min_wilds_to_claim(d, me, r) < 0) continue;
    const auto& rd = kRoutes[at(r)];
    if ((my_comps[at(ca)] == my_comps[at(rd.city_a)] &&
         my_comps[at(cb)] == my_comps[at(rd.city_b)]) ||
        (my_comps[at(ca)] == my_comps[at(rd.city_b)] &&
         my_comps[at(cb)] == my_comps[at(rd.city_a)])) {
      return true;
    }
  }
  return false;
}

inline float evaluate_subset_objective(
    const TicketToRideData& d, int eff_trains_left, int opp_realistic_min_turns,
    float est_pts_per_free_train, int my_rem_turns, bool immediate_pay_only,
    int sum_kept_pts, int sum_dropped_pts,
    const CoalescedPlanV2& sub_plan, bool* out_feasible) {
  if (sub_plan.any_impossible || sub_plan.union_trains > eff_trains_left) {
    if (out_feasible) *out_feasible = false;
    return -1e9f;
  }
  if (d.final_turns_left >= 0 && sub_plan.open_segments > my_rem_turns) {
    if (out_feasible) *out_feasible = false;
    return -1e9f;
  }
  if (immediate_pay_only && sub_plan.seq_deficit.true_total_card_deficit > 0) {
    if (out_feasible) *out_feasible = false;
    return -1e9f;
  }
  if (out_feasible) *out_feasible = true;

  const int def = sub_plan.seq_deficit.true_total_card_deficit;
  const int my_turns_needed = sub_plan.open_segments + (def + 1) / 2;
  float tempo_overrun_penalty = 0.0f;
  if (d.final_turns_left < 0 && my_turns_needed > opp_realistic_min_turns) {
    const int overrun = my_turns_needed - opp_realistic_min_turns;
    const float risk = v2_detail::clampf(
        static_cast<float>(overrun) / std::max(2.0f, static_cast<float>(my_turns_needed)),
        0.0f, 1.0f);
    tempo_overrun_penalty =
        0.70f * risk * static_cast<float>(sum_kept_pts) + 1.5f * static_cast<float>(overrun);
  }

  const int free_rem = std::max(0, eff_trains_left - sub_plan.union_trains);
  const float turn_cap_trains =
      (d.final_turns_left >= 0)
          ? static_cast<float>(std::max(0, my_rem_turns - sub_plan.open_segments) * 6)
          : (static_cast<float>(std::max(0, opp_realistic_min_turns - my_turns_needed + 1)) * 4.5f);
  const float usable_free = std::min(static_cast<float>(free_rem), turn_cap_trains);

  return static_cast<float>(sum_kept_pts) - static_cast<float>(sum_dropped_pts) +
         usable_free * est_pts_per_free_train - 0.55f * static_cast<float>(def) -
         0.20f * static_cast<float>(sub_plan.union_trains) - tempo_overrun_penalty;
}

inline OptimalSubsetPlan solve_optimal_ticket_subset(
    const TicketToRideData& d, int current_player, int me, int opp_realistic_min_turns,
    const EndgameActionCaps& caps) {
  using v2_detail::at;
  using v2_detail::clampf;
  OptimalSubsetPlan out{};

  const bool in_choose_pay =
      (d.phase == kPhaseChoosePayment && current_player == me &&
       d.pending_route >= 0 && d.pending_route < kNumRoutes);
  out.assumed_owned_route = in_choose_pay ? static_cast<int>(d.pending_route) : -1;
  out.eff_trains_left = in_choose_pay
                            ? std::max(0, static_cast<int>(d.trains_left[at(me)]) -
                                              kRoutes[at(d.pending_route)].length)
                            : std::max(0, static_cast<int>(d.trains_left[at(me)]));
  out.est_pts_per_free_train = estimate_pts_per_free_train(d, opp_realistic_min_turns);

  for (int c = 0; c < kNumCities; ++c) {
    out.me_dists[at(c)] = budget_shortest_dists_from(
        d, me, c, out.eff_trains_left, out.assumed_owned_route);
  }
  out.my_comps = player_components_with_assumed(d, me, out.assumed_owned_route);

  const int my_rem_turns = caps.rem_additional_claims[at(me)];
  const bool immediate_pay_only = (d.final_turns_left >= 0);

  int dead_vp_sum = 0;
  int total_cand_vp = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    const auto& td = kTickets[at(t)];
    const int rem = out.me_dists[at(td.city_a)][at(td.city_b)];
    if (rem == 0) {
      ++out.completed_cnt;
      out.completed_vp += td.points;
    } else {
      ++out.unfinished_cnt;
      if (can_finish_in_final_countdown_v2(d, current_player, me, td.city_a, td.city_b,
                                           out.me_dists, out.my_comps, out.eff_trains_left,
                                           out.assumed_owned_route)) {
        out.candidate_ids.push_back(t);
        total_cand_vp += td.points;
      } else {
        out.should_abandon[at(t)] = true;
        dead_vp_sum += td.points;
      }
    }
  }

  // Sort candidates by single-ticket net efficiency descending so k > 7 greedy fallback keeps best.
  std::array<int, kNumCardTypes> hand{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    hand[at(c)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
  }
  std::sort(out.candidate_ids.begin(), out.candidate_ids.end(), [&](int ta, int tb) {
    const auto& a = kTickets[at(ta)];
    const auto& b = kTickets[at(tb)];
    const float ea = static_cast<float>(a.points) -
                     0.75f * static_cast<float>(out.me_dists[at(a.city_a)][at(a.city_b)]);
    const float eb = static_cast<float>(b.points) -
                     0.75f * static_cast<float>(out.me_dists[at(b.city_a)][at(b.city_b)]);
    if (std::abs(ea - eb) > 1e-4f) return ea > eb;
    return ta < tb;
  });

  const int k_all = static_cast<int>(out.candidate_ids.size());
  const int k_exact = std::min(k_all, 7);
  float best_obj = -1e9f;
  std::uint32_t best_mask = 0;
  CoalescedPlanV2 best_plan{};
  int best_kept_vp = 0;

  const int num_subsets = 1 << k_exact;
  std::vector<int> sub_ids;
  std::vector<int> sorted_sub;
  sub_ids.reserve(static_cast<std::size_t>(k_all));
  sorted_sub.reserve(static_cast<std::size_t>(k_all));
  for (int mask = 0; mask < num_subsets; ++mask) {
    sub_ids.clear();
    int kept_vp = 0;
    for (int i = 0; i < k_exact; ++i) {
      const int tid = out.candidate_ids[at(i)];
      if (mask & (1 << i)) {
        sub_ids.push_back(tid);
        kept_vp += kTickets[at(tid)].points;
      }
    }
    sorted_sub = sub_ids;
    std::sort(sorted_sub.begin(), sorted_sub.end());
    const int dropped_vp = (total_cand_vp - kept_vp) + dead_vp_sum;
    const CoalescedPlanV2 cp = evaluate_coalesced_tickets_v2(
        d, me, sorted_sub, out.eff_trains_left, out.assumed_owned_route, &hand,
        immediate_pay_only);
    bool feasible = false;
    const float obj = evaluate_subset_objective(
        d, out.eff_trains_left, opp_realistic_min_turns, out.est_pts_per_free_train,
        my_rem_turns, immediate_pay_only, kept_vp, dropped_vp, cp, &feasible);
    if (feasible && obj > best_obj) {
      best_obj = obj;
      best_mask = static_cast<std::uint32_t>(mask);
      best_plan = cp;
      best_kept_vp = kept_vp;
    }
  }

  // Greedy extension for rare cases with > 7 unfinished feasible tickets.
  if (k_all > k_exact) {
    sub_ids.clear();
    for (int i = 0; i < k_exact; ++i) {
      if (best_mask & (1U << i)) sub_ids.push_back(out.candidate_ids[at(i)]);
    }
    for (int i = k_exact; i < k_all; ++i) {
      const int tid = out.candidate_ids[at(i)];
      sub_ids.push_back(tid);
      sorted_sub = sub_ids;
      std::sort(sorted_sub.begin(), sorted_sub.end());
      const int trial_kept = best_kept_vp + kTickets[at(tid)].points;
      const int trial_dropped = (total_cand_vp - trial_kept) + dead_vp_sum;
      const CoalescedPlanV2 cp = evaluate_coalesced_tickets_v2(
          d, me, sorted_sub, out.eff_trains_left, out.assumed_owned_route, &hand,
          immediate_pay_only);
      bool feasible = false;
      const float obj = evaluate_subset_objective(
          d, out.eff_trains_left, opp_realistic_min_turns, out.est_pts_per_free_train,
          my_rem_turns, immediate_pay_only, trial_kept, trial_dropped, cp, &feasible);
      if (feasible && obj > best_obj) {
        best_obj = obj;
        best_mask |= (1U << i);
        best_plan = cp;
        best_kept_vp = trial_kept;
      } else {
        sub_ids.pop_back();
      }
    }
  }

  out.optimal_subset_mask = best_mask;
  out.plan = best_plan;
  out.kept_vp = best_kept_vp;
  out.abandoned_vp = (total_cand_vp - best_kept_vp) + dead_vp_sum;
  out.best_objective = best_obj;
  out.free_rem_trains = std::max(0, out.eff_trains_left - out.plan.union_trains);
  const int my_turns_needed =
      out.plan.open_segments + (out.plan.seq_deficit.true_total_card_deficit + 1) / 2;
  const float turn_cap_trains =
      (d.final_turns_left >= 0)
          ? static_cast<float>(std::max(0, my_rem_turns - out.plan.open_segments) * 6)
          : (static_cast<float>(std::max(0, opp_realistic_min_turns - my_turns_needed + 1)) * 4.5f);
  out.usable_free_trains = std::min(static_cast<float>(out.free_rem_trains), turn_cap_trains);

  for (int i = 0; i < k_all; ++i) {
    const int tid = out.candidate_ids[at(i)];
    if (best_mask & (1U << i)) {
      out.in_optimal_subset[at(tid)] = true;
    } else {
      out.should_abandon[at(tid)] = true;
    }
  }

  // Deduplicated plan_color_need[0..8] exclusively from optimal_subset!
  for (int c = 0; c < kNumColors; ++c) {
    out.plan_color_need[at(c)] = static_cast<float>(out.plan.seq_deficit.dedup_color_need[at(c)]);
  }
  out.plan_color_need[kNumColors] = static_cast<float>(out.plan.seq_deficit.gray_train_need);

  // Route importance weighted by ticket points, strictly from optimal_subset tickets!
  for (int i = 0; i < k_all; ++i) {
    if (!(best_mask & (1U << i))) continue;
    const int tid = out.candidate_ids[at(i)];
    const auto& td = kTickets[at(tid)];
    const int rem = out.me_dists[at(td.city_a)][at(td.city_b)];
    if (rem >= 999) continue;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!v2_detail::is_effective_open(d, r, out.assumed_owned_route)) continue;
      const auto& rd = kRoutes[at(r)];
      if (out.eff_trains_left < rd.length) continue;
      const int best_with = std::min(
          out.me_dists[at(td.city_a)][at(rd.city_a)] + rd.length +
              out.me_dists[at(td.city_b)][at(rd.city_b)],
          out.me_dists[at(td.city_a)][at(rd.city_b)] + rd.length +
              out.me_dists[at(td.city_b)][at(rd.city_a)]);
      if (best_with <= rem) {
        out.active_ticket_weight_sum[at(r)] += static_cast<float>(td.points);
        const int alt = budget_shortest_dists_from(
            d, me, td.city_a, out.eff_trains_left, out.assumed_owned_route, r)[at(td.city_b)];
        const int delta = (alt >= 999) ? 25 : std::max(0, alt - rem);
        out.route_bottleneck_delta[at(r)] = std::max(out.route_bottleneck_delta[at(r)], delta);
      }
    }
  }

  // Per-slot offered ticket shortest-path route masks + KeepMask 1..7 V2 evaluation.
  const int offered_cnt = d.offered_count(me);
  for (int slot = 0; slot < offered_cnt; ++slot) {
    const int tid = d.offered_tickets[at(me)][at(slot)];
    if (tid < 0 || tid >= kNumTickets) continue;
    const auto& td = kTickets[at(tid)];
    const int rem = out.me_dists[at(td.city_a)][at(td.city_b)];
    if (rem <= 0 || rem >= 999) continue;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!v2_detail::is_effective_open(d, r, out.assumed_owned_route)) continue;
      const auto& rd = kRoutes[at(r)];
      if (out.eff_trains_left < rd.length) continue;
      const int best_with = std::min(
          out.me_dists[at(td.city_a)][at(rd.city_a)] + rd.length +
              out.me_dists[at(td.city_b)][at(rd.city_b)],
          out.me_dists[at(td.city_a)][at(rd.city_b)] + rd.length +
              out.me_dists[at(td.city_b)][at(rd.city_a)]);
      if (best_with <= rem) {
        out.offered_slot_opt_routes[at(slot)][at(r)] = 1;
      }
    }
  }

  if ((d.phase == kPhaseInitTickets || d.phase == kPhaseKeepTickets) && offered_cnt > 0) {
    const int min_keep =
        (d.phase == kPhaseInitTickets) ? kInitialTicketsMinKeep : kMidgameTicketsMinKeep;
    std::vector<int> held_active;
    for (int i = 0; i < k_all; ++i) {
      if (out.optimal_subset_mask & (1U << i)) held_active.push_back(out.candidate_ids[at(i)]);
    }
    float best_km_gain = -1e9f;
    std::vector<int> best_km_tids;
    for (int mask = 1; mask <= 7; ++mask) {
      int kcnt = 0;
      bool valid_bits = true;
      int free_off_vp = 0;
      int dead_off_vp = 0;
      std::vector<int> cand_off;
      std::vector<int> mask_kept_tids;
      for (int slot = 0; slot < 3; ++slot) {
        if (!(mask & (1 << slot))) continue;
        if (slot >= offered_cnt) {
          valid_bits = false;
          break;
        }
        ++kcnt;
        const int tid = d.offered_tickets[at(me)][at(slot)];
        mask_kept_tids.push_back(tid);
        const auto& td = kTickets[at(tid)];
        const int rem = out.me_dists[at(td.city_a)][at(td.city_b)];
        if (rem == 0) {
          free_off_vp += td.points;
        } else if (!can_finish_in_final_countdown_v2(
                       d, current_player, me, td.city_a, td.city_b, out.me_dists, out.my_comps,
                       out.eff_trains_left, out.assumed_owned_route)) {
          dead_off_vp += td.points;
        } else {
          cand_off.push_back(tid);
        }
      }
      if (!valid_bits || kcnt < min_keep) {
        out.keep_mask_scores_v2[at(mask - 1)] = -1.5f;
        continue;
      }
      std::sort(mask_kept_tids.begin(), mask_kept_tids.end());

      // Joint optimal-subset evaluation on held_active + cand_off, canonicalized by ascending ticket_id
      // so offered_tickets slot permutations never alter subset evaluation or tie-breaking.
      std::vector<int> pool = held_active;
      pool.insert(pool.end(), cand_off.begin(), cand_off.end());
      std::sort(pool.begin(), pool.end());
      const int kp = static_cast<int>(pool.size());
      const int kp_exact = std::min(kp, 7);
      int pool_vp = 0;
      for (int tid : pool) pool_vp += kTickets[at(tid)].points;

      float mask_best = -1e9f;
      std::uint32_t mask_best_sm = 0;
      int mask_best_sk_vp = 0;
      std::vector<int> best_sub_tids;
      std::vector<int> sub;
      sub.reserve(static_cast<std::size_t>(kp));
      for (int sm = 0; sm < (1 << kp_exact); ++sm) {
        sub.clear();
        int sk_vp = 0;
        for (int i = 0; i < kp_exact; ++i) {
          if (sm & (1 << i)) {
            sub.push_back(pool[at(i)]);
            sk_vp += kTickets[at(pool[at(i)])].points;
          }
        }
        const int sd_vp = (pool_vp - sk_vp) + dead_off_vp;
        const CoalescedPlanV2 cp = evaluate_coalesced_tickets_v2(
            d, me, sub, out.eff_trains_left, out.assumed_owned_route, &hand,
            immediate_pay_only);
        bool feas = false;
        const float obj = evaluate_subset_objective(
            d, out.eff_trains_left, opp_realistic_min_turns, out.est_pts_per_free_train,
            my_rem_turns, immediate_pay_only, sk_vp, sd_vp, cp, &feas);
        if (feas && obj > mask_best) {
          mask_best = obj;
          mask_best_sm = static_cast<std::uint32_t>(sm);
          mask_best_sk_vp = sk_vp;
          best_sub_tids = sub;
        }
      }
      if (kp > kp_exact) {
        sub = best_sub_tids;
        int cur_sk_vp = mask_best_sk_vp;
        for (int i = kp_exact; i < kp; ++i) {
          const int tid = pool[at(i)];
          sub.push_back(tid);
          std::vector<int> sorted_trial = sub;
          std::sort(sorted_trial.begin(), sorted_trial.end());
          const int trial_sk = cur_sk_vp + kTickets[at(tid)].points;
          const int trial_sd = (pool_vp - trial_sk) + dead_off_vp;
          const CoalescedPlanV2 cp = evaluate_coalesced_tickets_v2(
              d, me, sorted_trial, out.eff_trains_left, out.assumed_owned_route, &hand,
              immediate_pay_only);
          bool feas = false;
          const float obj = evaluate_subset_objective(
              d, out.eff_trains_left, opp_realistic_min_turns, out.est_pts_per_free_train,
              my_rem_turns, immediate_pay_only, trial_sk, trial_sd, cp, &feas);
          if (feas && obj > mask_best) {
            mask_best = obj;
            cur_sk_vp = trial_sk;
            best_sub_tids = sorted_trial;
          } else {
            sub.pop_back();
          }
        }
        (void)mask_best_sm;
      }

      const float baseline =
          (d.phase == kPhaseInitTickets)
              ? (static_cast<float>(out.eff_trains_left) * out.est_pts_per_free_train * 0.65f)
              : out.best_objective;
      const float net_gain =
          (mask_best - baseline) + 1.25f * static_cast<float>(free_off_vp) -
          0.35f * static_cast<float>(dead_off_vp);
      out.keep_mask_scores_v2[at(mask - 1)] = clampf(net_gain / 30.0f, -1.5f, 1.5f);

      const bool better_km =
          (net_gain > best_km_gain + 1e-5f) ||
          (std::abs(net_gain - best_km_gain) <= 1e-5f &&
           (best_km_tids.empty() || mask_kept_tids < best_km_tids));
      if (better_km) {
        best_km_gain = net_gain;
        best_km_tids = mask_kept_tids;
        out.best_keep_mask = mask;
        out.best_keep_feasible_offered.fill(false);
        for (int slot = 0; slot < 3; ++slot) {
          if (!(mask & (1 << slot)) || slot >= offered_cnt) continue;
          const int tid = d.offered_tickets[at(me)][at(slot)];
          const auto& td = kTickets[at(tid)];
          if (out.me_dists[at(td.city_a)][at(td.city_b)] == 0) {
            out.best_keep_feasible_offered[at(slot)] = true;
          } else {
            for (int stid : best_sub_tids) {
              if (stid == tid) {
                out.best_keep_feasible_offered[at(slot)] = true;
                break;
              }
            }
          }
        }
      }
    }
  }

  return out;
}

// ---------------------------------------------------------------------------
// Module 2: Midgame Draw Tickets FIFO-Top Expected Valuation
// ---------------------------------------------------------------------------

struct DrawTicketsEVResult {
  int draw_k = 0;
  int known_top_cnt = 0;
  float draw_tickets_free_prob = 0.0f;
  float draw_tickets_near_prob = 0.0f;
  float draw_tickets_expected_free_vp = 0.0f;
  float draw_tickets_net_ev = 0.0f;
  float buried_dead_top_frac = 0.0f;
};

inline DrawTicketsEVResult compute_draw_tickets_ev(
    const TicketToRideData& d, int current_player, int me, const OptimalSubsetPlan& opt,
    const std::array<float, kNumTickets>& p_opp_holds, int opp_realistic_min_turns,
    const EndgameActionCaps& caps) {
  using v2_detail::at;
  using v2_detail::clampf;
  DrawTicketsEVResult out{};
  const int deck_sz = static_cast<int>(d.ticket_deck_size);
  if (deck_sz <= 0) return out;
  out.draw_k = std::min(kMidgameTicketsDealt, deck_sz);

  std::array<bool, kNumTickets> me_offered{};
  for (int i = 0; i < 3; ++i) {
    const int ot = d.offered_tickets[at(me)][at(i)];
    if (ot >= 0 && ot < kNumTickets) me_offered[at(ot)] = true;
  }

  struct Cand {
    int tid = -1;
    bool known_top = false;
    bool is_free = false;
    bool is_near = false;
    float weight = 0.0f;
    float p_drawn = 0.0f;
    float net_val = 0.0f;
    float points = 0.0f;
  };
  std::vector<Cand> cands;
  cands.reserve(kNumTickets);

  float w_unknown_tot = 0.0f;
  float w_unknown_free = 0.0f;
  float w_unknown_near = 0.0f;
  bool any_known_free = false;
  bool any_known_near = false;
  float best_known_val = -1e9f;
  int known_dead_cnt = 0;

  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] == 1 || me_offered[at(t)]) continue;
    const int ba = d.buried_above[at(me)][at(t)];
    if (ba == -2 || ba == -3) continue;       // Held or offered to opp
    if (ba >= out.draw_k) continue;           // Deterministically buried deeper than draw_k

    const auto& td = kTickets[at(t)];
    const int rem = opt.me_dists[at(td.city_a)][at(td.city_b)];
    const bool is_free = (rem == 0);
    const bool can_draw_then_claim = (caps.rem_draw_then_claim[at(me)] > 0);
    const bool finishable =
        is_free ||
        (can_draw_then_claim && rem <= opt.free_rem_trains &&
         can_finish_in_final_countdown_v2(d, current_player, me, td.city_a, td.city_b,
                                          opt.me_dists, opt.my_comps, opt.eff_trains_left,
                                          opt.assumed_owned_route));
    const bool is_near = (!is_free && finishable && rem <= 3 && opp_realistic_min_turns >= 2);
    (void)current_player;

    float net_v = -static_cast<float>(td.points);
    if (is_free) {
      net_v = static_cast<float>(td.points);
    } else if (finishable) {
      const int turns_est = std::max(1, (rem + 2) / 3);
      const float overrun_pen =
          (d.final_turns_left < 0 && turns_est + 1 > opp_realistic_min_turns)
              ? (0.55f * static_cast<float>(td.points))
              : 0.0f;
      net_v = static_cast<float>(td.points) - 0.85f * static_cast<float>(rem) -
              0.35f * static_cast<float>(turns_est) - overrun_pen;
    }

    Cand c;
    c.tid = t;
    c.is_free = is_free;
    c.is_near = (is_free || is_near);
    c.net_val = net_v;
    c.points = static_cast<float>(td.points);
    if (ba >= 0 && ba < out.draw_k) {
      c.known_top = true;
      c.p_drawn = 1.0f;
      ++out.known_top_cnt;
      if (is_free) any_known_free = true;
      if (c.is_near) any_known_near = true;
      if (net_v < 0.0f) ++known_dead_cnt;
      best_known_val = std::max(best_known_val, net_v);
    } else {
      // Unknown slot weight: -4 means opp rejected (buried at bottom if not in opp hand).
      float w = clampf(1.0f - p_opp_holds[at(t)], 0.02f, 1.0f);
      if (ba == -4 && deck_sz > out.draw_k + 2) w *= 0.35f;
      c.weight = w;
      w_unknown_tot += w;
      if (is_free) w_unknown_free += w;
      if (c.is_near) w_unknown_near += w;
    }
    cands.push_back(c);
  }

  out.buried_dead_top_frac =
      static_cast<float>(known_dead_cnt) / static_cast<float>(std::max(1, out.draw_k));

  const int unknown_slots = std::max(0, out.draw_k - out.known_top_cnt);
  if (unknown_slots > 0 && w_unknown_tot > 1e-6f) {
    for (auto& c : cands) {
      if (!c.known_top) {
        c.p_drawn = clampf(static_cast<float>(unknown_slots) * (c.weight / w_unknown_tot),
                           0.0f, 1.0f);
      }
    }
  }

  auto hypergeom_hit_prob = [&](float w_hit) -> float {
    if (unknown_slots <= 0 || w_unknown_tot <= 1e-6f || w_hit <= 1e-6f) return 0.0f;
    float miss = 1.0f;
    for (int s = 0; s < unknown_slots; ++s) {
      const float rem_w = std::max(1.0f, w_unknown_tot - static_cast<float>(s));
      miss *= clampf(1.0f - w_hit / rem_w, 0.0f, 1.0f);
    }
    return clampf(1.0f - miss, 0.0f, 1.0f);
  };

  out.draw_tickets_free_prob = any_known_free ? 1.0f : hypergeom_hit_prob(w_unknown_free);
  out.draw_tickets_near_prob = any_known_near ? 1.0f : hypergeom_hit_prob(w_unknown_near);

  for (const auto& c : cands) {
    if (c.is_free) out.draw_tickets_expected_free_vp += c.p_drawn * c.points;
  }

  // Exact order-statistic EV for keeping >= 1 of draw_k tickets (best + all positive extras).
  float sum_pos_ev = 0.0f;
  for (const auto& c : cands) {
    sum_pos_ev += c.p_drawn * std::max(0.0f, c.net_val);
  }
  float e_max1 = 0.0f;
  float e_pos_max1 = 0.0f;
  if (unknown_slots <= 0 || w_unknown_tot <= 1e-6f) {
    if (out.known_top_cnt > 0) {
      e_max1 = best_known_val;
      e_pos_max1 = std::max(0.0f, best_known_val);
    }
  } else {
    std::vector<const Cand*> unk;
    for (const auto& c : cands) {
      if (!c.known_top && c.weight > 0.0f) unk.push_back(&c);
    }
    std::sort(unk.begin(), unk.end(),
              [](const Cand* a, const Cand* b) { return a->net_val > b->net_val; });
    auto miss_prefix = [&](float cum_w) -> float {
      float m = 1.0f;
      for (int s = 0; s < unknown_slots; ++s) {
        const float rem_w = std::max(1.0f, w_unknown_tot - static_cast<float>(s));
        m *= clampf(1.0f - cum_w / rem_w, 0.0f, 1.0f);
      }
      return m;
    };
    float cum_w = 0.0f;
    float prev_hit = 0.0f;
    for (const Cand* c : unk) {
      cum_w += c->weight;
      const float hit = 1.0f - miss_prefix(cum_w);
      const float p_is_max = std::max(0.0f, hit - prev_hit);
      prev_hit = hit;
      const float v_max = (out.known_top_cnt > 0) ? std::max(best_known_val, c->net_val) : c->net_val;
      e_max1 += p_is_max * v_max;
      e_pos_max1 += p_is_max * std::max(0.0f, v_max);
    }
  }

  const float turn_cost = (opp_realistic_min_turns <= 2) ? 2.5f : 1.0f;
  out.draw_tickets_net_ev = e_max1 + (sum_pos_ev - e_pos_max1) - turn_cost;
  return out;
}

// ---------------------------------------------------------------------------
// Module 5B: Subphase Precision Features (ChoosePayment, DrawSecond, Gray, Snipe)
// ---------------------------------------------------------------------------

struct ChoosePaymentAnalysis {
  bool active = false;
  int pending_route = -1;
  int base_rem_deficit = 0;

  // Per primary color c = 0..7 (min-wild choice for that primary color):
  std::array<bool, kNumColors> color_can_pay{};
  std::array<int, kNumColors> min_wilds_for_color{};
  std::array<int, kNumColors> post_pay_deficit_delta{};
  std::array<bool, kNumColors> breaks_ready_route{};
  std::array<bool, kNumColors> extra_wild_saves_color_need{};
  std::array<int, kNumColors> post_pay_wild_surplus{};
  // Exact (c, w) deficit delta across all 6 pointer heads (w = 0..5); 99 if illegal.
  std::array<std::array<int, 6>, kNumColors> per_cw_deficit_delta{};

  // PayAllWild (action 149):
  bool can_pay_all_wild = false;
  int all_wild_deficit_delta = 0;
  int all_wild_wild_surplus = 0;
};

inline ChoosePaymentAnalysis compute_choose_payment_analysis(
    const TicketToRideData& d, int current_player, int me, const OptimalSubsetPlan& opt) {
  using v2_detail::at;
  ChoosePaymentAnalysis out{};
  for (int c = 0; c < kNumColors; ++c) {
    out.min_wilds_for_color[at(c)] = -1;
    out.per_cw_deficit_delta[at(c)].fill(99);
  }
  if (d.phase != kPhaseChoosePayment || current_player != me ||
      d.pending_route < 0 || d.pending_route >= kNumRoutes) {
    return out;
  }

  out.active = true;
  out.pending_route = static_cast<int>(d.pending_route);
  const auto& prd = kRoutes[at(out.pending_route)];
  const int L = prd.length;

  std::array<int, kNumCardTypes> hand{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    hand[at(c)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
  }
  const int wilds = hand[kColorWild];
  out.base_rem_deficit = opt.plan.seq_deficit.true_total_card_deficit;

  // Identify routes currently ready (min_card_deficit == 0) before paying pending_route.
  std::array<bool, kNumRoutes> was_ready{};
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!v2_detail::is_effective_open(d, r, out.pending_route)) continue;
    if (opt.eff_trains_left < kRoutes[at(r)].length) continue;
    if (v2_detail::min_card_deficit_hand(hand, r) == 0) {
      was_ready[at(r)] = true;
    }
  }

  for (int c = 0; c < kNumColors; ++c) {
    if (prd.color != kColorGray && prd.color != c) continue;
    const int have = hand[at(c)];
    if (prd.color == kColorGray && have <= 0) continue;
    if (have + wilds < L) continue;

    const int min_w = std::max(0, L - have);
    const int max_w = std::min((prd.color == kColorGray) ? (L - 1) : L, wilds);
    if (min_w > max_w) continue;

    out.color_can_pay[at(c)] = true;
    out.min_wilds_for_color[at(c)] = min_w;

    // Evaluate all legal (c, w) pairs for heads 1..6.
    for (int w = min_w; w <= std::min(5, max_w); ++w) {
      if (w == L) continue;  // Covered by kActPayAllWild
      const int col_spent = L - w;
      if (have < col_spent || wilds < w) continue;
      std::array<int, kNumCardTypes> post_hand = hand;
      post_hand[at(c)] -= col_spent;
      post_hand[kColorWild] -= w;
      const SequentialDeficitResult post_seq =
          compute_sequential_card_deficit(post_hand, opt.plan.chosen_routes);
      out.per_cw_deficit_delta[at(c)][at(w)] =
          post_seq.true_total_card_deficit - out.base_rem_deficit;

      if (w == min_w) {
        out.post_pay_deficit_delta[at(c)] = out.per_cw_deficit_delta[at(c)][at(w)];
        out.post_pay_wild_surplus[at(c)] = post_hand[kColorWild] - post_seq.wild_need;

        bool broke = false;
        for (int r = 0; r < kNumRoutes; ++r) {
          if (!was_ready[at(r)]) continue;
          const bool important =
              (opt.plan.chosen_routes[at(r)] != 0) ||
              (opt.active_ticket_weight_sum[at(r)] > 0.0f) ||
              (kRoutes[at(r)].length >= 4);
          if (important && v2_detail::min_card_deficit_hand(post_hand, r) > 0) {
            broke = true;
            break;
          }
        }
        out.breaks_ready_route[at(c)] = broke;

        // Check if paying min_w + 1 wild preserves a needed color card in remaining plan.
        if (min_w + 1 <= max_w && w + 1 <= 5 && have >= (L - (min_w + 1)) &&
            post_hand[at(c)] < opt.plan.seq_deficit.dedup_color_need[at(c)]) {
          out.extra_wild_saves_color_need[at(c)] = true;
        }
      }
    }
  }

  if (wilds >= L) {
    out.can_pay_all_wild = true;
    std::array<int, kNumCardTypes> post_hand = hand;
    post_hand[kColorWild] -= L;
    const SequentialDeficitResult post_seq =
        compute_sequential_card_deficit(post_hand, opt.plan.chosen_routes);
    out.all_wild_deficit_delta = post_seq.true_total_card_deficit - out.base_rem_deficit;
    out.all_wild_wild_surplus = post_hand[kColorWild] - post_seq.wild_need;
  }
  return out;
}

struct OneCardCompletionFlags {
  std::array<bool, kNumCardTypes> completes_any_route{};
  std::array<bool, kNumCardTypes> completes_ticket_route{};
  std::array<bool, kNumCardTypes> completes_long_route{};
  std::array<bool, kNumCardTypes> completes_final_bridge{};
  std::array<bool, kNumCardTypes> completes_endgame_trigger{};
  std::array<float, kNumCardTypes> best_completed_route_value{};
};

inline OneCardCompletionFlags compute_one_card_completion(
    const TicketToRideData& d, int me, const OptimalSubsetPlan& opt) {
  using v2_detail::at;
  OneCardCompletionFlags out{};
  std::array<int, kNumCardTypes> hand{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    hand[at(c)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
  }

  // Precompute whether route r bridges an unfinished ticket component or lies on an
  // individually reachable held ticket's shortest path (Layer-1 objective fact).
  std::array<bool, kNumRoutes> is_bridge_for_unfinished{};
  std::array<bool, kNumRoutes> on_obj_held_ticket_path{};
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    const auto& td = kTickets[at(t)];
    const int rem = opt.me_dists[at(td.city_a)][at(td.city_b)];
    if (rem <= 0 || rem >= 999 || rem > opt.eff_trains_left) continue;
    if (opt.my_comps[at(td.city_a)] != opt.my_comps[at(td.city_b)]) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) continue;
        const auto& rd = kRoutes[at(r)];
        if ((opt.my_comps[at(td.city_a)] == opt.my_comps[at(rd.city_a)] &&
             opt.my_comps[at(td.city_b)] == opt.my_comps[at(rd.city_b)]) ||
            (opt.my_comps[at(td.city_a)] == opt.my_comps[at(rd.city_b)] &&
             opt.my_comps[at(td.city_b)] == opt.my_comps[at(rd.city_a)])) {
          is_bridge_for_unfinished[at(r)] = true;
        }
      }
    }
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) continue;
      const auto& rd = kRoutes[at(r)];
      if (opt.eff_trains_left < rd.length) continue;
      const int best_with = std::min(
          opt.me_dists[at(td.city_a)][at(rd.city_a)] + rd.length +
              opt.me_dists[at(td.city_b)][at(rd.city_b)],
          opt.me_dists[at(td.city_a)][at(rd.city_b)] + rd.length +
              opt.me_dists[at(td.city_b)][at(rd.city_a)]);
      if (best_with <= rem) on_obj_held_ticket_path[at(r)] = true;
    }
  }

  for (int c = 0; c < kNumCardTypes; ++c) {
    std::array<int, kNumCardTypes> hand_p1 = hand;
    hand_p1[at(c)] += 1;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) continue;
      const auto& rd = kRoutes[at(r)];
      if (opt.eff_trains_left < rd.length) continue;
      const int d0 = v2_detail::min_card_deficit_hand(hand, r);
      if (d0 != 1) continue;
      const int d1 = v2_detail::min_card_deficit_hand(hand_p1, r);
      if (d1 != 0) continue;

      out.completes_any_route[at(c)] = true;
      const bool on_ticket = on_obj_held_ticket_path[at(r)] ||
                             (opt.plan.chosen_routes[at(r)] != 0) ||
                             (opt.active_ticket_weight_sum[at(r)] > 0.0f);
      if (on_ticket) out.completes_ticket_route[at(c)] = true;
      if (rd.length >= 5) out.completes_long_route[at(c)] = true;
      if (is_bridge_for_unfinished[at(r)]) out.completes_final_bridge[at(c)] = true;
      if (opt.eff_trains_left - rd.length <= kEndTriggerTrains) {
        out.completes_endgame_trigger[at(c)] = true;
      }
      const float r_val = static_cast<float>(kRoutePoints[at(rd.length)]) +
                          0.6f * opt.active_ticket_weight_sum[at(r)];
      out.best_completed_route_value[at(c)] =
          std::max(out.best_completed_route_value[at(c)], r_val);
    }
  }
  return out;
}

struct GrayRouteCleanAnalysis {
  std::array<int, kNumColors> my_hand_surplus{};
  int clean_wild_surplus = 0;
  std::array<int, kNumRoutes> clean_deficit{};
  std::array<int, kNumRoutes> clean_min_wilds{};
  std::array<int, kNumRoutes> best_surplus_color{};
  std::array<bool, kNumRoutes> opportunity_conflict{};
};

inline GrayRouteCleanAnalysis compute_gray_route_clean_analysis(
    const TicketToRideData& d, int me, const OptimalSubsetPlan& opt) {
  using v2_detail::at;
  GrayRouteCleanAnalysis out{};
  out.clean_min_wilds.fill(-1);
  out.best_surplus_color.fill(-1);

  std::array<int, kNumCardTypes> hand{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    hand[at(c)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
  }
  int colored_shortfall = 0;
  int raw_best_c = 0;
  for (int c = 0; c < kNumColors; ++c) {
    if (hand[at(c)] > hand[at(raw_best_c)]) raw_best_c = c;
    const int need = static_cast<int>(std::round(opt.plan_color_need[at(c)]));
    out.my_hand_surplus[at(c)] = std::max(0, hand[at(c)] - need);
    colored_shortfall += std::max(0, need - hand[at(c)]);
  }
  out.clean_wild_surplus = std::max(0, hand[kColorWild] - colored_shortfall);

  int best_surp_c = 0;
  for (int c = 1; c < kNumColors; ++c) {
    if (out.my_hand_surplus[at(c)] > out.my_hand_surplus[at(best_surp_c)]) best_surp_c = c;
  }
  const int best_surp_have = out.my_hand_surplus[at(best_surp_c)];

  for (int r = 0; r < kNumRoutes; ++r) {
    const auto& rd = kRoutes[at(r)];
    if (rd.color != kColorGray) continue;
    if (!v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) continue;

    out.best_surplus_color[at(r)] = (best_surp_have > 0) ? best_surp_c : -1;
    out.clean_deficit[at(r)] =
        std::max(0, rd.length - (best_surp_have + out.clean_wild_surplus));
    if (best_surp_have + out.clean_wild_surplus >= rd.length &&
        (best_surp_have > 0 || out.clean_wild_surplus >= rd.length)) {
      out.clean_min_wilds[at(r)] = std::max(0, rd.length - best_surp_have);
    }
    const int raw_def = v2_detail::min_card_deficit_hand(hand, r);
    if (hand[at(raw_best_c)] > out.my_hand_surplus[at(raw_best_c)] &&
        out.clean_deficit[at(r)] > raw_def) {
      out.opportunity_conflict[at(r)] = true;
    }
  }
  return out;
}

struct OppSnipeAnalysis {
  std::array<int, kNumRoutes> opp_phys_max_for_route{};
  std::array<bool, kNumRoutes> opp_can_snipe{};
  std::array<bool, kNumRoutes> opp_twin_can_snipe{};
  std::array<float, kNumRoutes> opp_twin_lock_threat{};
};

inline OppSnipeAnalysis compute_opp_snipe_analysis(
    const TicketToRideData& d, int me, const CardSupplyAndDeckPhysics& phys,
    const std::array<int, kNumCities>& opp_deg) {
  using v2_detail::at;
  using v2_detail::clampf;
  const int opp = 1 - me;
  OppSnipeAnalysis out{};
  const int opp_trains = static_cast<int>(d.trains_left[at(opp)]);
  const int opp_hand = static_cast<int>(d.hand_count[at(opp)]);

  auto route_snipe_stats = [&](int r, int* out_phys_max, float* out_exp, int* out_guar) {
    const auto& rd = kRoutes[at(r)];
    if (rd.color < kNumColors) {
      *out_phys_max = phys.opp_phys_max_cw[at(rd.color)];
      *out_exp = phys.expected_opp_cards[at(rd.color)] + phys.expected_opp_cards[kColorWild];
      *out_guar = phys.sup.guaranteed_opp_cards[at(rd.color)] +
                  phys.sup.guaranteed_opp_cards[kColorWild];
    } else {
      int best_pm = 0;
      float best_exp = 0.0f;
      int best_guar = 0;
      for (int c = 0; c < kNumColors; ++c) {
        best_pm = std::max(best_pm, phys.opp_phys_max_cw[at(c)]);
        best_exp = std::max(best_exp, phys.expected_opp_cards[at(c)]);
        best_guar = std::max(best_guar, phys.sup.guaranteed_opp_cards[at(c)]);
      }
      *out_phys_max = best_pm;
      *out_exp = best_exp + phys.expected_opp_cards[kColorWild];
      *out_guar = best_guar + phys.sup.guaranteed_opp_cards[kColorWild];
    }
  };

  for (int r = 0; r < kNumRoutes; ++r) {
    if (!is_route_open(d, r)) continue;
    const auto& rd = kRoutes[at(r)];
    int phys_max = 0;
    float exp_col = 0.0f;
    int guar_col = 0;
    route_snipe_stats(r, &phys_max, &exp_col, &guar_col);
    out.opp_phys_max_for_route[at(r)] = phys_max;

    const bool opp_adj = (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0);
    // Strict physical conservation gate: if opp_trains < length or opp_phys_max < length, MUST be false!
    if (opp_trains >= rd.length && opp_hand >= rd.length && phys_max >= rd.length) {
      out.opp_can_snipe[at(r)] =
          (guar_col >= rd.length) ||
          (exp_col >= static_cast<float>(rd.length) - 0.75f) ||
          (opp_adj && exp_col >= 0.65f * static_cast<float>(rd.length));
    }

    if (rd.twin_route >= 0) {
      int tw_pm = 0;
      float tw_exp = 0.0f;
      int tw_guar = 0;
      route_snipe_stats(rd.twin_route, &tw_pm, &tw_exp, &tw_guar);
      if (opp_trains >= rd.length && opp_hand >= rd.length && tw_pm >= rd.length) {
        out.opp_twin_can_snipe[at(r)] =
            (tw_guar >= rd.length) ||
            (tw_exp >= static_cast<float>(rd.length) - 0.75f) ||
            (opp_adj && tw_exp >= 0.65f * static_cast<float>(rd.length));
        out.opp_twin_lock_threat[at(r)] =
            clampf(tw_exp / static_cast<float>(rd.length), 0.0f, 1.0f);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Module 6: Longest Trail Active Tips, 2-Hop Welding & Tip Choke
// ---------------------------------------------------------------------------

struct LongestTrailAnalysis {
  std::array<int, kNumPlayers> longest_path{};
  std::array<std::array<bool, kNumCities>, kNumPlayers> is_longest_tip{};
  std::array<std::array<int, kNumCities>, kNumPlayers> comp_trains{};
  std::array<std::array<int, kNumCities>, kNumPlayers> tip_open_extension_cap{};
  std::array<std::array<int, kNumRoutes>, kNumPlayers> single_longest_delta{};
  std::array<std::array<int, kNumRoutes>, kNumPlayers> two_hop_weld_gain{};
  std::array<float, kNumRoutes> opp_tip_choke_value{};
};

namespace v2_detail {

inline void dfs_mark_longest_tips(
    int orig_start, int u, std::uint64_t used_mask, int cur_len, int rem_weight, int target_len,
    const std::vector<std::vector<std::pair<int, int>>>& adj, const std::vector<int>& edge_w,
    const std::vector<int>& rev_city, std::array<bool, kNumCities>* out_tips) {
  if (cur_len == target_len) {
    (*out_tips)[at(orig_start)] = true;
    (*out_tips)[at(rev_city[at(u)])] = true;
  }
  if (cur_len + rem_weight < target_len) return;
  for (const auto& [nxt, ei] : adj[at(u)]) {
    const std::uint64_t bit = 1ULL << ei;
    if (used_mask & bit) continue;
    const int w = edge_w[at(ei)];
    dfs_mark_longest_tips(orig_start, nxt, used_mask | bit, cur_len + w, rem_weight - w,
                          target_len, adj, edge_w, rev_city, out_tips);
  }
}

inline int city_open_ext_cap(const TicketToRideData& d, int city, int budget,
                             int forbidden_r = -1) {
  const auto& topo = map_topology();
  const int forbid_twin =
      (forbidden_r >= 0 && forbidden_r < kNumRoutes) ? kRoutes[at(forbidden_r)].twin_route : -1;
  int best_cap = 0;
  for (int i = 0; i < topo.adj_count[at(city)]; ++i) {
    const int r1 = topo.adj_routes[at(city)][at(i)];
    if (r1 == forbidden_r || r1 == forbid_twin || !is_route_open(d, r1)) continue;
    const auto& rd1 = kRoutes[at(r1)];
    if (rd1.length > budget) continue;
    best_cap = std::max(best_cap, rd1.length);
    const int v = (rd1.city_a == city) ? rd1.city_b : rd1.city_a;
    for (int j = 0; j < topo.adj_count[at(v)]; ++j) {
      const int r2 = topo.adj_routes[at(v)][at(j)];
      if (r2 == r1 || r2 == rd1.twin_route || r2 == forbidden_r || r2 == forbid_twin) continue;
      if (!is_route_open(d, r2)) continue;
      const auto& rd2 = kRoutes[at(r2)];
      const int w = (rd2.city_a == v) ? rd2.city_b : rd2.city_a;
      if (w == city) continue;
      if (rd1.length + rd2.length <= budget) {
        best_cap = std::max(best_cap, rd1.length + rd2.length);
      }
    }
  }
  return best_cap;
}

}  // namespace v2_detail

inline LongestTrailAnalysis compute_longest_trail_analysis(const TicketToRideData& d, int me) {
  using v2_detail::at;
  const int opp = 1 - me;
  const auto& topo = map_topology();
  LongestTrailAnalysis out{};

  for (int p = 0; p < kNumPlayers; ++p) {
    const int budget = static_cast<int>(d.trains_left[at(p)]);
    out.longest_path[at(p)] = compute_longest_path(d, p);
    const auto comps = player_components(d, p);
    std::array<int, kNumCities> comp_w{};
    std::array<int, kNumCities> deg{};
    std::array<std::vector<int>, kNumCities> comp_routes;
    int claimed_cnt = 0;

    for (int r = 0; r < kNumRoutes; ++r) {
      if (d.route_owner[at(r)] != p) continue;
      ++claimed_cnt;
      const auto& rd = kRoutes[at(r)];
      deg[at(rd.city_a)] += 1;
      deg[at(rd.city_b)] += 1;
      const int cid = comps[at(rd.city_a)];
      comp_w[at(cid)] += rd.length;
      comp_routes[at(cid)].push_back(r);
    }
    for (int c = 0; c < kNumCities; ++c) {
      out.comp_trains[at(p)][at(c)] = (deg[at(c)] > 0) ? comp_w[at(comps[at(c)])] : 0;
      out.tip_open_extension_cap[at(p)][at(c)] = v2_detail::city_open_ext_cap(d, c, budget);
    }

    // Mark exact active longest-trail tips.
    const int target = out.longest_path[at(p)];
    if (target > 0) {
      for (int cid = 0; cid < kNumCities; ++cid) {
        if (comp_w[at(cid)] < target || comp_routes[at(cid)].empty()) continue;
        std::array<int, kNumCities> vmap{};
        vmap.fill(-1);
        std::vector<int> rev_city;
        int V = 0;
        for (int r : comp_routes[at(cid)]) {
          const auto& rd = kRoutes[at(r)];
          if (vmap[at(rd.city_a)] < 0) {
            vmap[at(rd.city_a)] = V++;
            rev_city.push_back(rd.city_a);
          }
          if (vmap[at(rd.city_b)] < 0) {
            vmap[at(rd.city_b)] = V++;
            rev_city.push_back(rd.city_b);
          }
        }
        const int E = static_cast<int>(comp_routes[at(cid)].size());
        std::vector<std::vector<std::pair<int, int>>> adj(static_cast<std::size_t>(V));
        std::vector<int> edge_w(static_cast<std::size_t>(E));
        for (int i = 0; i < E; ++i) {
          const auto& rd = kRoutes[at(comp_routes[at(cid)][at(i)])];
          const int u = vmap[at(rd.city_a)];
          const int v = vmap[at(rd.city_b)];
          adj[at(u)].push_back({v, i});
          adj[at(v)].push_back({u, i});
          edge_w[at(i)] = rd.length;
        }
        int odd_cnt = 0;
        for (int u = 0; u < V; ++u) {
          if (adj[at(u)].size() % 2 == 1) ++odd_cnt;
        }
        if (odd_cnt == 0 && comp_w[at(cid)] == target) {
          for (int u = 0; u < V; ++u) out.is_longest_tip[at(p)][at(rev_city[at(u)])] = true;
        } else if (odd_cnt == 2 && comp_w[at(cid)] == target) {
          for (int u = 0; u < V; ++u) {
            if (adj[at(u)].size() % 2 == 1) {
              out.is_longest_tip[at(p)][at(rev_city[at(u)])] = true;
            }
          }
        } else {
          for (int u = 0; u < V; ++u) {
            v2_detail::dfs_mark_longest_tips(rev_city[at(u)], u, 0ULL, 0, comp_w[at(cid)], target,
                                             adj, edge_w, rev_city, &out.is_longest_tip[at(p)]);
          }
        }
      }
    }

    // 1-hop delta and 2-hop welding gain for player p.
    TicketToRideData d_tmp = d;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!is_route_open(d, r)) continue;
      const auto& rd = kRoutes[at(r)];
      if (budget < rd.length) continue;
      if (claimed_cnt == 0) {
        out.single_longest_delta[at(p)][at(r)] = rd.length;
      } else if (deg[at(rd.city_a)] > 0 || deg[at(rd.city_b)] > 0) {
        d_tmp.route_owner[at(r)] = static_cast<std::int8_t>(p);
        const int next_lp = compute_longest_path(d_tmp, p);
        d_tmp.route_owner[at(r)] = -1;
        out.single_longest_delta[at(p)][at(r)] = std::max(0, next_lp - target);
      } else if (rd.length > target) {
        out.single_longest_delta[at(p)][at(r)] = rd.length - target;
      }

      // 2-hop welding: open edge r1 + open edge r2 connecting through a bridge city.
      auto try_two_hop_from = [&](int pivot_city, int anchor_city) {
        for (int j = 0; j < topo.adj_count[at(pivot_city)]; ++j) {
          const int r2 = topo.adj_routes[at(pivot_city)][at(j)];
          if (r2 == r || r2 == rd.twin_route || !is_route_open(d, r2)) continue;
          const auto& rd2 = kRoutes[at(r2)];
          if (rd.length + rd2.length > budget) continue;
          const int far_city = (rd2.city_a == pivot_city) ? rd2.city_b : rd2.city_a;
          if (far_city == anchor_city) continue;
          // Only prune-check exact longest path when welding to another component or large loop!
          const bool touches_net = (deg[at(anchor_city)] > 0 || deg[at(far_city)] > 0);
          if (!touches_net) continue;
          const int base_w = out.comp_trains[at(p)][at(anchor_city)];
          const int far_w = (deg[at(far_city)] > 0 &&
                             (deg[at(anchor_city)] == 0 ||
                              comps[at(far_city)] != comps[at(anchor_city)]))
                                ? out.comp_trains[at(p)][at(far_city)]
                                : 0;
          const int upper = base_w + far_w + rd.length + rd2.length;
          const int single_best = target + out.single_longest_delta[at(p)][at(r)];
          if (upper <= single_best + rd2.length) continue;

          d_tmp.route_owner[at(r)] = static_cast<std::int8_t>(p);
          d_tmp.route_owner[at(r2)] = static_cast<std::int8_t>(p);
          const int lp2 = compute_longest_path(d_tmp, p);
          d_tmp.route_owner[at(r)] = -1;
          d_tmp.route_owner[at(r2)] = -1;
          const int excess = std::max(0, lp2 - target - out.single_longest_delta[at(p)][at(r)] -
                                             rd2.length);
          const int weld_jump = std::max(excess, std::max(0, lp2 - single_best) - rd2.length);
          if (weld_jump > out.two_hop_weld_gain[at(p)][at(r)]) {
            out.two_hop_weld_gain[at(p)][at(r)] = weld_jump;
          }
        }
      };
      try_two_hop_from(rd.city_a, rd.city_b);
      try_two_hop_from(rd.city_b, rd.city_a);
    }
  }

  // Opponent active longest-trail tip choke value for every open route r.
  const int opp_budget = static_cast<int>(d.trains_left[at(opp)]);
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!is_route_open(d, r)) continue;
    const auto& rd = kRoutes[at(r)];
    float choke = 0.0f;
    for (int endp : {rd.city_a, rd.city_b}) {
      if (!out.is_longest_tip[at(opp)][at(endp)]) continue;
      const int cap_before = out.tip_open_extension_cap[at(opp)][at(endp)];
      const int cap_after = v2_detail::city_open_ext_cap(d, endp, opp_budget, r);
      const int drop = std::max(0, cap_before - cap_after);
      if (drop > 0) {
        choke += static_cast<float>(drop) + ((cap_after == 0) ? 3.0f : 0.0f);
      }
    }
    out.opp_tip_choke_value[at(r)] = choke;
  }

  return out;
}

struct GreedyBudgetedRealizability {
  EndgameActionCaps caps{};

  std::array<bool, kNumRoutes> me_realizable_now{};
  std::array<bool, kNumRoutes> me_realizable_future{};
  std::array<bool, kNumRoutes> me_gray_clean_realizable_now{};

  OneCardCompletionFlags dedup_occ{};

  float me_budgeted_free_trains = 0.0f;
  float me_budgeted_free_vp = 0.0f;
  float me_exact_one_claim_free_vp = 0.0f;
  int me_exact_one_claim_free_len = 0;

  std::array<bool, kNumRoutes> opp_budget_routes{};
  float opp_budgeted_free_trains = 0.0f;
  float opp_budgeted_free_vp = 0.0f;
};

inline GreedyBudgetedRealizability compute_greedy_budgeted_realizability(
    const TicketToRideData& d, int current_player, int me, const EndgameActionCaps& caps,
    const OptimalSubsetPlan& opt, const CardSupplyAndDeckPhysics& phys,
    const LongestTrailAnalysis& ltrail, const OppTicketPosteriorResult& opost,
    const OppSnipeAnalysis& osnipe, const GrayRouteCleanAnalysis& gclean,
    int my_realistic_min_turns, int opp_realistic_min_turns) {
  using v2_detail::at;
  const int opp = 1 - me;
  GreedyBudgetedRealizability out{};
  out.caps = caps;

  // ---- 1. Me Virtual Resource Pool ----
  std::array<int, kNumCardTypes> virt_hand{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    virt_hand[at(c)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
  }
  std::array<bool, kNumRoutes> corridor_locked{};
  std::array<int, kNumColors> plan_colored_need{};
  for (int r = 0; r < kNumRoutes; ++r) {
    if (opt.plan.chosen_routes[at(r)] != 0 && kRoutes[at(r)].color < kNumColors) {
      plan_colored_need[at(kRoutes[at(r)].color)] += kRoutes[at(r)].length;
    }
  }

  // Reserve & deduct optimal payment for pending_route in ChoosePayment.
  if (opt.assumed_owned_route >= 0 && opt.assumed_owned_route < kNumRoutes) {
    const int pr = opt.assumed_owned_route;
    const auto& prd = kRoutes[at(pr)];
    corridor_locked[at(pr)] = true;
    if (prd.twin_route >= 0) corridor_locked[at(prd.twin_route)] = true;

    const int L = prd.length;
    if (prd.color < kNumColors) {
      const int use_c = std::min(virt_hand[at(prd.color)], L);
      const int use_w = std::min(virt_hand[kColorWild], L - use_c);
      virt_hand[at(prd.color)] -= use_c;
      virt_hand[kColorWild] -= use_w;
    } else {
      int best_c = -1;
      int best_surp = -1000;
      int best_w_spent = 99;
      for (int c = 0; c < kNumColors; ++c) {
        if (virt_hand[at(c)] <= 0 || virt_hand[at(c)] + virt_hand[kColorWild] < L) continue;
        const int surp = virt_hand[at(c)] - plan_colored_need[at(c)];
        const int w_spent = std::max(0, L - virt_hand[at(c)]);
        if (best_c < 0 || surp > best_surp || (surp == best_surp && w_spent < best_w_spent)) {
          best_c = c;
          best_surp = surp;
          best_w_spent = w_spent;
        }
      }
      if (best_c >= 0) {
        const int use_c = std::min(virt_hand[at(best_c)], L);
        const int use_w = L - use_c;
        virt_hand[at(best_c)] -= use_c;
        virt_hand[kColorWild] -= use_w;
      } else {
        virt_hand[kColorWild] = std::max(0, virt_hand[kColorWild] - L);
      }
    }
  }

  int virt_trains = opt.eff_trains_left;
  int virt_claim_slots = 0;
  if (caps.rem_additional_claims[at(me)] > 0) {
    if (d.final_turns_left >= 0) {
      virt_claim_slots = caps.rem_additional_claims[at(me)];
    } else if (opt.assumed_owned_route >= 0 && virt_trains <= kEndTriggerTrains) {
      virt_claim_slots = 1;
    } else {
      virt_claim_slots = std::min(virt_trains, std::max(1, opp_realistic_min_turns + 1));
    }
  }

  // Exact single-claim free VP cap (when caps.rem_additional_claims[me] == 1).
  if (caps.rem_additional_claims[at(me)] == 1 && opt.plan.open_segments == 0 && virt_trains > 0) {
    float best_pts = 0.0f;
    int best_len = 0;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (corridor_locked[at(r)] || !v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) {
        continue;
      }
      const auto& rd = kRoutes[at(r)];
      if (rd.length > virt_trains || v2_detail::min_wilds_hand(virt_hand, r) < 0) continue;
      const float pts = static_cast<float>(kRoutePoints[at(rd.length)]);
      if (pts > best_pts || (pts == best_pts && rd.length > best_len)) {
        best_pts = pts;
        best_len = rd.length;
      }
    }
    out.me_exact_one_claim_free_vp = best_pts;
    out.me_exact_one_claim_free_len = best_len;
  }

  auto deduct_virt_pay = [&](int r) {
    const auto& rd = kRoutes[at(r)];
    const int L = rd.length;
    if (rd.color < kNumColors) {
      const int use_c = std::min(virt_hand[at(rd.color)], L);
      const int use_w = std::min(virt_hand[kColorWild], L - use_c);
      virt_hand[at(rd.color)] -= use_c;
      virt_hand[kColorWild] -= use_w;
      if (opt.plan.chosen_routes[at(r)] != 0) {
        plan_colored_need[at(rd.color)] = std::max(0, plan_colored_need[at(rd.color)] - L);
      }
    } else {
      int best_c = -1;
      int best_surp = -1000;
      int best_w_spent = 99;
      int best_have = -1;
      for (int c = 0; c < kNumColors; ++c) {
        if (virt_hand[at(c)] <= 0 || virt_hand[at(c)] + virt_hand[kColorWild] < L) continue;
        const int surp = virt_hand[at(c)] - std::min(virt_hand[at(c)], plan_colored_need[at(c)]);
        const int w_spent = std::max(0, L - virt_hand[at(c)]);
        if (best_c < 0 || surp > best_surp ||
            (surp == best_surp && (w_spent < best_w_spent ||
                                   (w_spent == best_w_spent && virt_hand[at(c)] > best_have)))) {
          best_c = c;
          best_surp = surp;
          best_w_spent = w_spent;
          best_have = virt_hand[at(c)];
        }
      }
      if (best_c >= 0) {
        const int use_c = std::min(virt_hand[at(best_c)], L);
        const int use_w = L - use_c;
        virt_hand[at(best_c)] -= use_c;
        virt_hand[kColorWild] -= use_w;
      } else {
        virt_hand[kColorWild] = std::max(0, virt_hand[kColorWild] - L);
      }
    }
  };

  const auto init_hand = virt_hand;
  const int init_trains = virt_trains;
  const int init_slots = virt_claim_slots;
  const auto init_locked = corridor_locked;

  // ---- 2. Pass 1: Immediate Hand Realizable Allocation ----
  while (virt_claim_slots > 0 && virt_trains > 0) {
    int best_r = -1;
    float best_score = -1e9f;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (corridor_locked[at(r)] || !v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) {
        continue;
      }
      const auto& rd = kRoutes[at(r)];
      if (rd.length > virt_trains || v2_detail::min_wilds_hand(virt_hand, r) < 0) continue;

      float sc = 0.0f;
      if (opt.plan.chosen_routes[at(r)] != 0) {
        sc += 1000.0f + 10.0f * opt.active_ticket_weight_sum[at(r)];
      } else if (opt.active_ticket_weight_sum[at(r)] > 0.0f) {
        sc += 500.0f + 10.0f * opt.active_ticket_weight_sum[at(r)];
      }
      const float vp_gain = static_cast<float>(kRoutePoints[at(rd.length)]) +
                            0.5f * static_cast<float>(ltrail.single_longest_delta[at(me)][at(r)]);
      sc += (virt_claim_slots == 1) ? vp_gain : (vp_gain / static_cast<float>(rd.length) + 0.05f * vp_gain);
      if (best_r < 0 || sc > best_score + 1e-6f ||
          (std::abs(sc - best_score) <= 1e-6f && r < best_r)) {
        best_score = sc;
        best_r = r;
      }
    }
    if (best_r < 0) break;

    const auto& rd = kRoutes[at(best_r)];
    deduct_virt_pay(best_r);
    const bool was_above_2 = (virt_trains > kEndTriggerTrains);
    virt_trains -= rd.length;
    virt_claim_slots -= 1;
    if (was_above_2 && virt_trains <= kEndTriggerTrains) {
      virt_claim_slots = std::min(virt_claim_slots, 1);
    }
    corridor_locked[at(best_r)] = true;
    if (rd.twin_route >= 0) corridor_locked[at(rd.twin_route)] = true;

    out.me_realizable_now[at(best_r)] = true;
    if (rd.color == kColorGray && gclean.clean_min_wilds[at(best_r)] >= 0) {
      out.me_gray_clean_realizable_now[at(best_r)] = true;
    }
    if (opt.plan.chosen_routes[at(best_r)] == 0 && opt.active_ticket_weight_sum[at(best_r)] <= 0.0f) {
      out.me_budgeted_free_trains += static_cast<float>(rd.length);
      out.me_budgeted_free_vp += static_cast<float>(kRoutePoints[at(rd.length)]);
    }
  }

  // ---- 3. Pass 2: Deduplicated 1-Card Completion + Future Draw-Then-Claim Allocation ----
  if (caps.rem_draw_then_claim[at(me)] > 0 && virt_trains > 0 && virt_claim_slots > 0) {
    // 3a. Bridge mask for unfinished tickets.
    std::array<bool, kNumRoutes> is_bridge_for_unfinished{};
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.player_tickets[at(me)][at(t)] != 1) continue;
      const auto& td = kTickets[at(t)];
      if (opt.my_comps[at(td.city_a)] == opt.my_comps[at(td.city_b)]) continue;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) continue;
        const auto& rd = kRoutes[at(r)];
        if ((opt.my_comps[at(td.city_a)] == opt.my_comps[at(rd.city_a)] &&
             opt.my_comps[at(td.city_b)] == opt.my_comps[at(rd.city_b)]) ||
            (opt.my_comps[at(td.city_a)] == opt.my_comps[at(rd.city_b)] &&
             opt.my_comps[at(td.city_b)] == opt.my_comps[at(rd.city_a)])) {
          is_bridge_for_unfinished[at(r)] = true;
        }
      }
    }

    // 3b. Deduplicated 1-card completion (max 1 color per corridor, bounded by remaining budget).
    struct OccCand {
      int r = -1;
      int best_c = -1;
      float score = 0.0f;
      float r_val = 0.0f;
    };
    std::vector<OccCand> occ_cands;
    occ_cands.reserve(32);
    for (int r = 0; r < kNumRoutes; ++r) {
      if (init_locked[at(r)] || !v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) {
        continue;
      }
      const auto& rd = kRoutes[at(r)];
      if (rd.length > init_trains) continue;
      if (v2_detail::min_card_deficit_hand(init_hand, r) != 1) continue;

      int best_c = -1;
      if (rd.color < kNumColors) {
        best_c = rd.color;
      } else {
        int best_surp = -1000;
        int best_have = -1;
        for (int c = 0; c < kNumColors; ++c) {
          if (init_hand[at(c)] + init_hand[kColorWild] != rd.length - 1) continue;
          const int surp = init_hand[at(c)] - std::min(init_hand[at(c)], plan_colored_need[at(c)]);
          if (best_c < 0 || surp > best_surp ||
              (surp == best_surp && init_hand[at(c)] > best_have)) {
            best_c = c;
            best_surp = surp;
            best_have = init_hand[at(c)];
          }
        }
        if (best_c < 0) best_c = kColorWild;
      }
      const bool on_ticket =
          (opt.plan.chosen_routes[at(r)] != 0) || (opt.active_ticket_weight_sum[at(r)] > 0.0f);
      const float r_val = static_cast<float>(kRoutePoints[at(rd.length)]) +
                          0.6f * opt.active_ticket_weight_sum[at(r)];
      const float sc = (on_ticket ? 1000.0f : 0.0f) + r_val;
      occ_cands.push_back({r, best_c, sc, r_val});
    }
    std::sort(occ_cands.begin(), occ_cands.end(),
              [](const OccCand& a, const OccCand& b) {
                if (std::abs(a.score - b.score) > 1e-6f) return a.score > b.score;
                return a.r < b.r;
              });
    int occ_trains = init_trains;
    int occ_slots = init_slots;
    auto occ_locked = init_locked;
    for (const auto& oc : occ_cands) {
      if (occ_slots <= 0 || occ_trains <= 0) break;
      const auto& rd = kRoutes[at(oc.r)];
      if (occ_locked[at(oc.r)] || rd.length > occ_trains) continue;
      const int c = oc.best_c;
      out.dedup_occ.completes_any_route[at(c)] = true;
      if (opt.plan.chosen_routes[at(oc.r)] != 0 || opt.active_ticket_weight_sum[at(oc.r)] > 0.0f) {
        out.dedup_occ.completes_ticket_route[at(c)] = true;
      }
      if (rd.length >= 5) out.dedup_occ.completes_long_route[at(c)] = true;
      if (is_bridge_for_unfinished[at(oc.r)]) out.dedup_occ.completes_final_bridge[at(c)] = true;
      if (occ_trains - rd.length <= kEndTriggerTrains) {
        out.dedup_occ.completes_endgame_trigger[at(c)] = true;
      }
      out.dedup_occ.best_completed_route_value[at(c)] =
          std::max(out.dedup_occ.best_completed_route_value[at(c)], oc.r_val);

      const bool was_above_2 = (occ_trains > kEndTriggerTrains);
      occ_trains -= rd.length;
      occ_slots -= 1;
      if (was_above_2 && occ_trains <= kEndTriggerTrains) {
        occ_slots = std::min(occ_slots, 1);
      }
      occ_locked[at(oc.r)] = true;
      if (rd.twin_route >= 0) occ_locked[at(rd.twin_route)] = true;
    }

    // 3c. Future draw-then-claim realizability within remaining turns & trains.
    int max_draw_cards = std::max(0, 2 * std::max(1, opp_realistic_min_turns));
    int claims_taken = 0;
    int cum_draw_cards = 0;
    const int turn_limit = std::max(1, opp_realistic_min_turns + 1);
    while (virt_claim_slots > 0 && virt_trains > 0) {
      int best_r = -1;
      float best_score = -1e9f;
      int best_def = 0;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (corridor_locked[at(r)] || !v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) {
          continue;
        }
        const auto& rd = kRoutes[at(r)];
        if (rd.length > virt_trains) continue;
        const int def = v2_detail::min_card_deficit_hand(virt_hand, r);
        if (def <= 0 || def > max_draw_cards) continue;
        if (claims_taken + 1 + (cum_draw_cards + def + 1) / 2 > turn_limit) continue;

        float sc = 0.0f;
        if (opt.plan.chosen_routes[at(r)] != 0) {
          sc += 1000.0f + 10.0f * opt.active_ticket_weight_sum[at(r)];
        } else if (opt.active_ticket_weight_sum[at(r)] > 0.0f) {
          sc += 500.0f + 10.0f * opt.active_ticket_weight_sum[at(r)];
        }
        const float vp_gain = static_cast<float>(kRoutePoints[at(rd.length)]) +
                              0.5f * static_cast<float>(ltrail.single_longest_delta[at(me)][at(r)]);
        sc += vp_gain / static_cast<float>(rd.length) - 0.35f * static_cast<float>(def);
        if (sc > best_score) {
          best_score = sc;
          best_r = r;
          best_def = def;
        }
      }
      if (best_r < 0) break;

      const auto& rd = kRoutes[at(best_r)];
      deduct_virt_pay(best_r);  // consumes available matching cards from virt_hand (clamped >= 0)
      max_draw_cards -= best_def;
      cum_draw_cards += best_def;
      claims_taken += 1;
      const bool was_above_2 = (virt_trains > kEndTriggerTrains);
      virt_trains -= rd.length;
      virt_claim_slots -= 1;
      if (was_above_2 && virt_trains <= kEndTriggerTrains) {
        virt_claim_slots = std::min(virt_claim_slots, 1);
      }
      corridor_locked[at(best_r)] = true;
      if (rd.twin_route >= 0) corridor_locked[at(rd.twin_route)] = true;

      out.me_realizable_future[at(best_r)] = true;
      if (opt.plan.chosen_routes[at(best_r)] == 0 && opt.active_ticket_weight_sum[at(best_r)] <= 0.0f) {
        out.me_budgeted_free_trains += static_cast<float>(rd.length);
        out.me_budgeted_free_vp += 0.80f * static_cast<float>(kRoutePoints[at(rd.length)]);
      }
    }
  }

  // ---- 4. Opponent Virtual Greedy Allocation ----
  if (caps.rem_claims[at(opp)] > 0) {
    int v_opp_trains = std::max(0, static_cast<int>(d.trains_left[at(opp)]));
    int v_opp_claims = (d.final_turns_left >= 0)
                           ? caps.rem_claims[at(opp)]
                           : std::min(v_opp_trains, std::max(1, my_realistic_min_turns + 1));
    std::array<float, kNumCardTypes> v_opp_cards = phys.expected_opp_cards;
    float v_opp_draw = (caps.rem_draw_then_claim[at(opp)] > 0)
                           ? static_cast<float>(std::max(0, 2 * std::max(1, my_realistic_min_turns)))
                           : 0.0f;
    std::array<bool, kNumRoutes> opp_locked{};

    while (v_opp_claims > 0 && v_opp_trains > 0) {
      int best_r = -1;
      float best_sc = -1e9f;
      int best_c_used = -1;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (opp_locked[at(r)] || !is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        if (rd.length > v_opp_trains) continue;
        if (osnipe.opp_phys_max_for_route[at(r)] < rd.length) continue;

        int chosen_c = rd.color;
        float avail = 0.0f;
        if (rd.color < kNumColors) {
          avail = v_opp_cards[at(rd.color)] + v_opp_cards[kColorWild];
        } else {
          chosen_c = 0;
          float best_col_amt = -1.0f;
          for (int c = 0; c < kNumColors; ++c) {
            if (v_opp_cards[at(c)] > best_col_amt) {
              best_col_amt = v_opp_cards[at(c)];
              chosen_c = c;
            }
          }
          avail = best_col_amt + v_opp_cards[kColorWild];
        }

        const float req = static_cast<float>(rd.length);
        const bool now_ok =
            osnipe.opp_can_snipe[at(r)] || (avail >= req - 0.75f);
        if (caps.rem_draw_then_claim[at(opp)] == 0) {
          if (!now_ok) continue;
        } else {
          if (!now_ok && avail + v_opp_draw < req) continue;
        }

        const float def = std::max(0.0f, req - avail);
        float sc = (now_ok ? (100.0f + 0.35f * opost.opp_block_score[at(r)]) : 0.0f) +
                   static_cast<float>(kRoutePoints[at(rd.length)]) / req +
                   0.15f * static_cast<float>(kRoutePoints[at(rd.length)]) +
                   0.35f * static_cast<float>(ltrail.single_longest_delta[at(opp)][at(r)]) +
                   ((rd.twin_route >= 0) ? 0.1f : 0.0f) - 0.5f * def;
        if (sc > best_sc) {
          best_sc = sc;
          best_r = r;
          best_c_used = chosen_c;
        }
      }
      if (best_r < 0) break;

      const auto& rd = kRoutes[at(best_r)];
      const float req = static_cast<float>(rd.length);
      const float take_c = std::min(v_opp_cards[at(best_c_used)], req);
      v_opp_cards[at(best_c_used)] -= take_c;
      const float rem_after_c = req - take_c;
      const float take_w = std::min(v_opp_cards[kColorWild], rem_after_c);
      v_opp_cards[kColorWild] -= take_w;
      const float draw_spent = std::max(0.0f, rem_after_c - take_w);
      v_opp_draw = std::max(0.0f, v_opp_draw - draw_spent);

      const bool was_above_2 = (v_opp_trains > kEndTriggerTrains);
      v_opp_trains -= rd.length;
      v_opp_claims -= 1;
      if (was_above_2 && v_opp_trains <= kEndTriggerTrains) {
        v_opp_claims = std::min(v_opp_claims, 1);
      }
      opp_locked[at(best_r)] = true;
      if (rd.twin_route >= 0) opp_locked[at(rd.twin_route)] = true;

      out.opp_budget_routes[at(best_r)] = true;
      out.opp_budgeted_free_trains += req;
      out.opp_budgeted_free_vp +=
          (draw_spent <= 0.75f ? 1.0f : 0.80f) * static_cast<float>(kRoutePoints[at(rd.length)]);
    }
  }

  (void)current_player;
  return out;
}

// ---------------------------------------------------------------------------
// Module 4B & Unified Precomputation Entry Point
// ---------------------------------------------------------------------------

struct TtrV2PrecompResult {
  EndgameActionCaps caps{};
  CardSupplyAndDeckPhysics deck_phys{};
  int my_realistic_min_turns_to_end = 0;
  int opp_realistic_min_turns_to_end = 0;
  int my_max_playable_len_hint = 0;
  int opp_max_playable_len_hint = 0;

  OppTicketPosteriorResult opp_posterior{};
  OptimalSubsetPlan optimal_subset{};
  DrawTicketsEVResult draw_tickets_ev{};
  ChoosePaymentAnalysis choose_payment{};
  OneCardCompletionFlags one_card_completion{};
  GrayRouteCleanAnalysis gray_clean{};
  OppSnipeAnalysis opp_snipe{};
  LongestTrailAnalysis longest_trail{};
  GreedyBudgetedRealizability greedy_budget{};

  // Symmetric Stand-Pat, Projected VP & Bear Trap / Tie-Break metrics.
  float opp_usable_free_trains = 0.0f;
  float my_longest_bonus = 0.0f;
  float opp_longest_bonus = 0.0f;
  float my_stand_pat_vp = 0.0f;
  float opp_stand_pat_vp = 0.0f;
  float pure_stand_pat_vp_diff = 0.0f;
  float my_projected_vp = 0.0f;
  float opp_projected_vp = 0.0f;
  float my_rush_vs_opp_finish_margin = 0.0f;
  float completed_cnt_diff = 0.0f;
};

inline TtrV2PrecompResult compute_ttr_v2_precomp(
    const TicketToRideData& d, int current_player, int me,
    const TicketToRideBeliefTracker* tr = nullptr) {
  using v2_detail::at;
  using v2_detail::clampf;
  const int opp = 1 - me;
  const TtrBeliefMemory* mem = tr ? &tr->memory() : nullptr;

  TtrV2PrecompResult res{};
  res.caps = compute_endgame_action_caps(d, current_player, me);
  // First pass supply physics to support color-set correction in realistic rush clock.
  res.deck_phys = compute_card_supply_and_deck_physics(d, me, mem, 12);
  res.my_realistic_min_turns_to_end = estimate_realistic_min_turns_to_end(
      d, me, &res.deck_phys, &res.my_max_playable_len_hint);
  res.opp_realistic_min_turns_to_end = estimate_realistic_min_turns_to_end(
      d, opp, &res.deck_phys, &res.opp_max_playable_len_hint);
  // Refine p_no_reshuffle_before_end with realistic minimum remaining turns.
  const int est_rem = std::min(res.my_realistic_min_turns_to_end,
                               res.opp_realistic_min_turns_to_end);
  res.deck_phys = compute_card_supply_and_deck_physics(d, me, mem, est_rem);

  res.opp_posterior = compute_opp_ticket_posterior(
      d, current_player, me, mem, res.deck_phys,
      res.my_realistic_min_turns_to_end, res.opp_realistic_min_turns_to_end, res.caps);

  res.optimal_subset = solve_optimal_ticket_subset(
      d, current_player, me, res.opp_realistic_min_turns_to_end, res.caps);

  res.draw_tickets_ev = compute_draw_tickets_ev(
      d, current_player, me, res.optimal_subset, res.opp_posterior.p_opp_holds,
      res.opp_realistic_min_turns_to_end, res.caps);

  res.choose_payment = compute_choose_payment_analysis(d, current_player, me, res.optimal_subset);
  res.one_card_completion = compute_one_card_completion(d, me, res.optimal_subset);
  res.gray_clean = compute_gray_route_clean_analysis(d, me, res.optimal_subset);

  std::array<int, kNumCities> opp_deg{};
  for (int r = 0; r < kNumRoutes; ++r) {
    if (d.route_owner[at(r)] == opp) {
      opp_deg[at(kRoutes[at(r)].city_a)] += 1;
      opp_deg[at(kRoutes[at(r)].city_b)] += 1;
    }
  }
  res.opp_snipe = compute_opp_snipe_analysis(d, me, res.deck_phys, opp_deg);
  res.longest_trail = compute_longest_trail_analysis(d, me);
  res.greedy_budget = compute_greedy_budgeted_realizability(
      d, current_player, me, res.caps, res.optimal_subset, res.deck_phys,
      res.longest_trail, res.opp_posterior, res.opp_snipe, res.gray_clean,
      res.my_realistic_min_turns_to_end, res.opp_realistic_min_turns_to_end);

  // Module 4B: Symmetric Stand-Pat, Projected VP (budgeted free-train conversion), & Bear Trap margin.
  const int lp_me = res.longest_trail.longest_path[at(me)];
  const int lp_opp = res.longest_trail.longest_path[at(opp)];
  res.my_longest_bonus = (lp_me >= lp_opp && lp_me > 0) ? 10.0f : 0.0f;
  res.opp_longest_bonus = (lp_opp >= lp_me && lp_opp > 0) ? 10.0f : 0.0f;

  const int my_uncomp_vp = res.optimal_subset.kept_vp + res.optimal_subset.abandoned_vp;
  res.my_stand_pat_vp = static_cast<float>(d.route_vp[at(me)]) + res.my_longest_bonus +
                        static_cast<float>(res.optimal_subset.completed_vp - my_uncomp_vp);
  res.opp_stand_pat_vp = static_cast<float>(d.route_vp[at(opp)]) + res.opp_longest_bonus +
                         res.opp_posterior.opp_stand_pat_pos_vp -
                         res.opp_posterior.opp_stand_pat_neg_vp;
  res.pure_stand_pat_vp_diff = res.my_stand_pat_vp - res.opp_stand_pat_vp;

  const float my_turns_needed = static_cast<float>(
      res.optimal_subset.plan.open_segments +
      (res.optimal_subset.plan.seq_deficit.true_total_card_deficit + 1) / 2);
  const float tempo_discount =
      (d.final_turns_left >= 0)
          ? 0.90f
          : clampf(1.0f - 0.12f * std::max(0.0f, my_turns_needed -
                                                     static_cast<float>(res.opp_realistic_min_turns_to_end)),
                   0.30f, 0.92f);
  float my_free_vp = 0.0f;
  if (res.caps.rem_additional_claims[at(me)] <= 0) {
    res.optimal_subset.usable_free_trains = 0.0f;
    my_free_vp = 0.0f;
  } else if (res.caps.rem_additional_claims[at(me)] == 1) {
    if (res.optimal_subset.plan.open_segments >= 1) {
      res.optimal_subset.usable_free_trains = 0.0f;
      my_free_vp = 0.0f;
    } else {
      res.optimal_subset.usable_free_trains =
          static_cast<float>(res.greedy_budget.me_exact_one_claim_free_len);
      my_free_vp = res.greedy_budget.me_exact_one_claim_free_vp;
    }
  } else {
    res.optimal_subset.usable_free_trains = std::min(
        res.optimal_subset.usable_free_trains, res.greedy_budget.me_budgeted_free_trains);
    const float raw_free_vp =
        res.optimal_subset.usable_free_trains * res.optimal_subset.est_pts_per_free_train;
    my_free_vp = std::min(raw_free_vp, res.greedy_budget.me_budgeted_free_vp);
  }
  res.my_projected_vp =
      static_cast<float>(d.route_vp[at(me)]) + res.my_longest_bonus +
      static_cast<float>(res.optimal_subset.completed_vp) +
      tempo_discount * static_cast<float>(res.optimal_subset.kept_vp) -
      static_cast<float>(res.optimal_subset.abandoned_vp) + my_free_vp;

  const float opp_free_trains = std::max(
      0.0f, static_cast<float>(d.trains_left[at(opp)]) -
                res.opp_posterior.opp_est_rem_ticket_trains);
  float opp_usable_free = 0.0f;
  float opp_free_vp = 0.0f;
  if (res.caps.rem_claims[at(opp)] > 0 && res.greedy_budget.opp_budgeted_free_trains > 0.0f) {
    opp_usable_free = std::min(opp_free_trains, res.greedy_budget.opp_budgeted_free_trains);
    const float opp_est_rate = estimate_pts_per_free_train(d, res.my_realistic_min_turns_to_end);
    const float opp_ratio_vp = res.greedy_budget.opp_budgeted_free_vp *
                               (opp_usable_free / res.greedy_budget.opp_budgeted_free_trains);
    opp_free_vp = std::min(opp_usable_free * opp_est_rate, opp_ratio_vp);
  }
  res.opp_usable_free_trains = opp_usable_free;
  res.opp_projected_vp =
      static_cast<float>(d.route_vp[at(opp)]) + res.opp_longest_bonus +
      (res.opp_posterior.opp_expected_pos_vp - res.opp_posterior.opp_expected_neg_vp) +
      opp_free_vp;

  const float opp_est_finish_turns =
      res.opp_posterior.opp_est_rem_ticket_trains / 3.2f +
      std::max(0.0f, res.opp_posterior.opp_est_rem_ticket_trains -
                         static_cast<float>(d.hand_count[at(opp)])) *
          0.5f;
  res.my_rush_vs_opp_finish_margin =
      opp_est_finish_turns - static_cast<float>(res.my_realistic_min_turns_to_end);
  res.completed_cnt_diff =
      static_cast<float>(res.optimal_subset.completed_cnt) -
      res.opp_posterior.opp_expected_done_cnt;

  return res;
}

}  // namespace board_ai::tickettoride
