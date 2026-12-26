#include "ttr_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../engine/core/belief_sequence.h"
#include "ttr_rules.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

int get_int(const AnyMap& m, const char* key) {
  const auto it = m.find(key);
  if (it == m.end()) {
    throw std::invalid_argument(std::string("tickettoride belief event missing key: ") + key);
  }
  return std::any_cast<int>(it->second);
}

int get_int_or(const AnyMap& m, const char* key, int fallback) {
  const auto it = m.find(key);
  if (it == m.end()) return fallback;
  return std::any_cast<int>(it->second);
}

int popcount9(int mask) {
  int cnt = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    if (mask & (1 << c)) ++cnt;
  }
  return cnt;
}

int popcount30(int mask) {
  int cnt = 0;
  for (int i = 0; i < kNumTickets; ++i) {
    if (mask & (1 << i)) ++cnt;
  }
  return cnt;
}

int available_passed_faceup_mask(const TicketToRideData& db, int chosen_color) {
  const int max_c = (db.phase == kPhaseDrawSecond) ? kNumColors : kNumCardTypes;
  int mask = 0;
  for (int c = 0; c < max_c; ++c) {
    if (c == chosen_color) continue;
    if (db.face_up_counts[at(c)] > 0) {
      mask |= (1 << c);
    }
  }
  return mask;
}

int opp_offered_count_public(const TicketToRideData& d, int opp) {
  if (d.phase == kPhaseInitTickets) return kInitialTicketsDealt;
  if (d.phase == kPhaseKeepTickets && d.current_player == opp) return d.pending_ticket_count;
  return 0;
}

void attach_supply_payload(AnyMap& pl, const TicketToRideData& db, const TicketToRideData& da,
                           const std::array<int, kNumCardTypes>& paid,
                           const std::array<int, kNumCardTypes>& taken) {
  std::vector<int> pub_delta(kNumCardTypes, 0);
  std::vector<int> pub_supply(kNumCardTypes, 0);
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int before_pub = static_cast<int>(db.face_up_counts[at(c)]) +
                           static_cast<int>(db.discard_counts[at(c)]) + paid[at(c)] - taken[at(c)];
    const int after_pub =
        static_cast<int>(da.face_up_counts[at(c)]) + static_cast<int>(da.discard_counts[at(c)]);
    pub_delta[at(c)] = before_pub - after_pub;
    pub_supply[at(c)] = after_pub;
  }
  pl["pub_delta"] = std::any(std::move(pub_delta));
  pl["pub_supply"] = std::any(std::move(pub_supply));
  pl["train_deck_size"] = std::any(static_cast<int>(da.train_deck_size));
}

// Shortest remaining trains for `opp` ignoring `observer`'s claimed routes (unpolluted by
// observer blocks, preserving opp's historical route intent across the board).
std::array<int, kNumCities> opp_intent_dists_from(const TicketToRideData& d, int opp,
                                                  int start_city) {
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
      if (nd < dist[at(v)]) {
        dist[at(v)] = nd;
      }
    }
  }
  return dist;
}

// Shortest remaining trains for `opp` ignoring `observer`'s routes AND excluding `opp`'s
// post_ticket_route claims (used to measure distance reduction from post-ticket pivot routes).
std::array<int, kNumCities> opp_pre_post_intent_dists_from(
    const TicketToRideData& d, int opp, const std::array<std::int8_t, kNumRoutes>& post_routes,
    int start_city) {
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
      if (nd < dist[at(v)]) {
        dist[at(v)] = nd;
      }
    }
  }
  return dist;
}

// Single-pair unblocked opponent shortest distance when `forbidden_r` (and its twin) are removed.
int opp_intent_dist_without_route(const TicketToRideData& d, int opp, int city_a, int city_b,
                                  int forbidden_r) {
  constexpr int kInf = 999;
  if (city_a == city_b) return 0;
  const auto& topo = map_topology();
  const int twin = (forbidden_r >= 0 && forbidden_r < kNumRoutes) ? kRoutes[at(forbidden_r)].twin_route : -1;
  std::array<int, kNumCities> dist{};
  dist.fill(kInf);
  std::array<bool, kNumCities> used{};
  dist[at(city_a)] = 0;
  for (int step = 0; step < kNumCities; ++step) {
    int u = -1;
    int best = kInf;
    for (int c = 0; c < kNumCities; ++c) {
      if (!used[at(c)] && dist[at(c)] < best) {
        best = dist[at(c)];
        u = c;
      }
    }
    if (u < 0 || u == city_b) break;
    used[at(u)] = true;
    for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
      const int r = topo.adj_routes[at(u)][at(i)];
      if (r == forbidden_r || r == twin) continue;
      const auto& rd = kRoutes[at(r)];
      const int cost = (d.route_owner[at(r)] == opp) ? 0 : rd.length;
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) {
        dist[at(v)] = nd;
      }
    }
  }
  return dist[at(city_b)];
}

// Precomputed shortest-path base color proportions (8 colors + gray) per ticket on empty map.
const std::array<std::array<float, kNumColors + 1>, kNumTickets>& base_ticket_color_dist() {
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
            topo.base_dist[at(td.city_a)][at(rd.city_a)] + rd.length + topo.base_dist[at(td.city_b)][at(rd.city_b)],
            topo.base_dist[at(td.city_a)][at(rd.city_b)] + rd.length + topo.base_dist[at(td.city_b)][at(rd.city_a)]);
        if (best_with <= bd) {
          const float w = (rd.twin_route >= 0) ? 0.5f : 1.0f;
          const float contrib = w * static_cast<float>(rd.length);
          const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
          out[at(t)][at(cidx)] += contrib;
          total += contrib;
        }
      }
      if (total > 1e-6f) {
        for (int c = 0; c <= kNumColors; ++c) {
          out[at(t)][at(c)] /= total;
        }
      }
    }
    return out;
  }();
  return table;
}

}  // namespace

TtrCardSupplySummary compute_card_supply_summary(const TicketToRideData& d, int observer,
                                                 const TtrBeliefMemory* mem) {
  TtrCardSupplySummary out{};
  const int opp = (observer >= 0 && observer < kNumPlayers) ? (1 - observer) : -1;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int my_c = (observer >= 0 && observer < kNumPlayers)
                         ? std::max(0, static_cast<int>(d.hand_counts[at(observer)][at(c)]))
                         : 0;
    const int fu = static_cast<int>(d.face_up_counts[at(c)]);
    const int dc = static_cast<int>(d.discard_counts[at(c)]);
    const int unseen = std::max(0, kTotalCardsPerType[at(c)] - my_c - fu - dc);
    const int known_opp =
        (mem && opp >= 0) ? static_cast<int>(mem->min_known_hand[at(opp)][at(c)]) : 0;
    const int unk = std::max(0, unseen - known_opp);
    const int mem_cap =
        mem ? static_cast<int>(mem->deck_supply_cap[at(c)]) : static_cast<int>(d.train_deck_size);
    const int eff_cap = std::min({unk, static_cast<int>(d.train_deck_size), mem_cap});
    const int guar = known_opp + std::max(0, unk - eff_cap);

    out.my_hand[at(c)] = my_c;
    out.unseen_cards[at(c)] = unseen;
    out.unknown_cards[at(c)] = unk;
    out.effective_deck_cap[at(c)] = eff_cap;
    out.guaranteed_opp_cards[at(c)] = guar;
    out.total_unknown_cards += unk;
    out.known_opp_sum += known_opp;
  }
  return out;
}

std::array<bool, kNumTickets> compute_unavailable_for_opp(const TicketToRideData& d, int observer) {
  std::array<bool, kNumTickets> unavail{};
  if (observer < 0 || observer >= kNumPlayers) return unavail;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(observer)][at(t)] == 1) unavail[at(t)] = true;
    const int ba = d.buried_above[at(observer)][at(t)];
    if (ba >= 0 || ba == -2) unavail[at(t)] = true;
  }
  for (int i = 0; i < 3; ++i) {
    const int tid = d.offered_tickets[at(observer)][at(i)];
    if (tid >= 0 && tid < kNumTickets) unavail[at(tid)] = true;
  }
  return unavail;
}

std::vector<PublicEvent> extract_events_ttr(const IGameState& before, ActionId action,
                                            const IGameState& after, int /*perspective*/) {
  const auto& sb = checked_cast<TicketToRideState>(before);
  const auto& sa = checked_cast<TicketToRideState>(after);
  const auto& db = sb.data;
  const auto& da = sa.data;
  const int actor = sb.current_player();

  std::vector<PublicEvent> events;

  // 0a. Simultaneous initial ticket selection sealed (both players' kept counts become public).
  if (db.phase == kPhaseInitTickets && da.phase == kPhaseMainTurn) {
    for (int p = 0; p < kNumPlayers; ++p) {
      AnyMap pl;
      pl["actor"] = std::any(p);
      pl["init"] = std::any(1);
      pl["dealt"] = std::any(kInitialTicketsDealt);
      pl["kept"] = std::any(static_cast<int>(da.ticket_count[at(p)]));
      pl["trains_left"] = std::any(static_cast<int>(da.trains_left[at(p)]));
      pl["ply"] = std::any(da.ply);
      events.push_back({"tickets_kept", std::move(pl)});
    }
    return events;
  }

  // 0b. Mid-game ticket keep committed (kept count vs rejected count is public).
  if (db.phase == kPhaseKeepTickets) {
    const int kept = static_cast<int>(da.ticket_count[at(actor)]) -
                     static_cast<int>(db.ticket_count[at(actor)]);
    AnyMap pl;
    pl["actor"] = std::any(actor);
    pl["init"] = std::any(0);
    pl["dealt"] = std::any(static_cast<int>(db.pending_ticket_count));
    pl["kept"] = std::any(kept);
    pl["trains_left"] = std::any(static_cast<int>(db.trains_left[at(actor)]));
    pl["ply"] = std::any(da.ply);
    events.push_back({"tickets_kept", std::move(pl)});
    return events;
  }

  // 1. Face-up train card draw (in MainTurn or DrawSecond).
  if ((db.phase == kPhaseMainTurn || db.phase == kPhaseDrawSecond) &&
      action >= kActDrawFaceUpBase && action < kActDrawFaceUpBase + kNumCardTypes) {
    const int c = action - kActDrawFaceUpBase;
    std::array<int, kNumCardTypes> paid{};
    std::array<int, kNumCardTypes> taken{};
    taken[at(c)] = 1;
    AnyMap p;
    p["actor"] = std::any(actor);
    p["color"] = std::any(c);
    p["passed_mask"] = std::any(available_passed_faceup_mask(db, c));
    p["ply"] = std::any(da.ply);
    attach_supply_payload(p, db, da, paid, taken);
    events.push_back({"faceup_draw", std::move(p)});
    return events;
  }

  // 2. Blind train card draw.
  if ((db.phase == kPhaseMainTurn || db.phase == kPhaseDrawSecond) && action == kActDrawBlind) {
    std::array<int, kNumCardTypes> paid{};
    std::array<int, kNumCardTypes> taken{};
    AnyMap p;
    p["actor"] = std::any(actor);
    p["passed_mask"] = std::any(available_passed_faceup_mask(db, -1));
    p["ply"] = std::any(da.ply);
    attach_supply_payload(p, db, da, paid, taken);
    events.push_back({"blind_draw", std::move(p)});
    return events;
  }

  // 3. Mid-game draw destination tickets.
  if (db.phase == kPhaseMainTurn && action == kActDrawTickets) {
    int free_mask = 0;
    for (int t = 0; t < kNumTickets; ++t) {
      const auto& td = kTickets[at(t)];
      if (are_cities_connected(db, actor, td.city_a, td.city_b)) {
        free_mask |= (1 << t);
      }
    }
    AnyMap p;
    p["actor"] = std::any(actor);
    p["count"] = std::any(static_cast<int>(da.pending_ticket_count));
    p["trains_left"] = std::any(static_cast<int>(db.trains_left[at(actor)]));
    p["free_mask"] = std::any(free_mask);
    p["ply"] = std::any(da.ply);
    events.push_back({"tickets_drawn", std::move(p)});
    return events;
  }

  // 4. Route claim completed (either single-step ClaimRoute or ChoosePayment).
  int claimed_route = -1;
  if (db.phase == kPhaseChoosePayment) {
    claimed_route = db.pending_route;
  } else if (db.phase == kPhaseMainTurn && action >= kActClaimRouteBase &&
             action < kActClaimRouteBase + kNumRoutes && da.phase != kPhaseChoosePayment) {
    claimed_route = action - kActClaimRouteBase;
  }
  if (claimed_route >= 0 && da.route_owner[at(claimed_route)] == actor) {
    int pay_color = kColorWild;
    int color_cards = 0;
    int wilds = 0;
    const int L = kRoutes[at(claimed_route)].length;

    if (db.phase == kPhaseChoosePayment) {
      if (action == kActPayAllWild) {
        pay_color = kColorWild;
        color_cards = 0;
        wilds = L;
      } else {
        const int off = action - kActPayColorWildBase;
        pay_color = off / 6;
        wilds = off % 6;
        color_cards = L - wilds;
      }
    } else {
      // Single-step claim: extract the public cards spent (delta in actor's hand).
      for (int c = 0; c < kNumColors; ++c) {
        const int delta = db.hand_counts[at(actor)][at(c)] - da.hand_counts[at(actor)][at(c)];
        if (delta > 0) {
          pay_color = c;
          color_cards = delta;
        }
      }
      wilds = db.hand_counts[at(actor)][kColorWild] - da.hand_counts[at(actor)][kColorWild];
      if (color_cards + wilds != L) {
        throw std::logic_error("tickettoride extract_events: spent cards != route length");
      }
    }

    std::array<int, kNumCardTypes> paid{};
    std::array<int, kNumCardTypes> taken{};
    if (color_cards > 0 && pay_color >= 0 && pay_color < kNumColors) {
      paid[at(pay_color)] = color_cards;
    }
    if (wilds > 0) {
      paid[kColorWild] = wilds;
    }
    AnyMap p;
    p["actor"] = std::any(actor);
    p["route"] = std::any(claimed_route);
    p["pay_color"] = std::any(pay_color);
    p["color_cards"] = std::any(color_cards);
    p["wilds"] = std::any(wilds);
    p["ply"] = std::any(da.ply);
    attach_supply_payload(p, db, da, paid, taken);
    events.push_back({"route_claimed", std::move(p)});
    return events;
  }

  return events;
}

void TicketToRideBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  mem_ = TtrBeliefMemory{};
  for (int p = 0; p < kNumPlayers; ++p) {
    mem_.last_claim_ply[at(p)].fill(-1);
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (perspective < 0 || perspective >= kNumPlayers) return;
  auto* s = dynamic_cast<TicketToRideState*>(&state);
  if (!s) return;

  auto extract_1d_opt = [&](const char* key, std::vector<int>* out) -> bool {
    const auto it = payload.find(key);
    if (it == payload.end()) return false;
    if (it->second.type() == typeid(std::vector<int>)) {
      *out = std::any_cast<const std::vector<int>&>(it->second);
      return true;
    }
    if (it->second.type() == typeid(std::vector<std::any>)) {
      out->clear();
      for (const auto& el : std::any_cast<const std::vector<std::any>&>(it->second)) {
        out->push_back(std::any_cast<int>(el));
      }
      return true;
    }
    return false;
  };
  auto extract_2d_opt = [&](const char* key, std::vector<std::vector<int>>* out) -> bool {
    const auto it = payload.find(key);
    if (it == payload.end()) return false;
    if (it->second.type() == typeid(std::vector<std::vector<int>>)) {
      *out = std::any_cast<const std::vector<std::vector<int>>&>(it->second);
      return true;
    }
    if (it->second.type() == typeid(std::vector<std::any>)) {
      out->clear();
      for (const auto& row_any : std::any_cast<const std::vector<std::any>&>(it->second)) {
        std::vector<int> row;
        if (row_any.type() == typeid(std::vector<int>)) {
          row = std::any_cast<const std::vector<int>&>(row_any);
        } else if (row_any.type() == typeid(std::vector<std::any>)) {
          for (const auto& el : std::any_cast<const std::vector<std::any>&>(row_any)) {
            row.push_back(std::any_cast<int>(el));
          }
        }
        out->push_back(std::move(row));
      }
      return true;
    }
    return false;
  };

  std::vector<int> v1;
  std::vector<std::vector<int>> v2;
  auto restore_p_arr = [&](const char* key, auto& arr) {
    if (extract_1d_opt(key, &v1) && static_cast<int>(v1.size()) == kNumPlayers) {
      for (int p = 0; p < kNumPlayers; ++p) {
        using Elem = std::decay_t<decltype(arr[0])>;
        arr[at(p)] = static_cast<Elem>(v1[at(p)]);
      }
    }
  };
  auto restore_2d_arr = [&](const char* key, auto& arr, int cols) {
    if (extract_2d_opt(key, &v2) && static_cast<int>(v2.size()) == kNumPlayers) {
      for (int p = 0; p < kNumPlayers; ++p) {
        if (static_cast<int>(v2[at(p)].size()) != cols) continue;
        for (int c = 0; c < cols; ++c) {
          using Elem = std::decay_t<decltype(arr[0][0])>;
          arr[at(p)][at(c)] = static_cast<Elem>(v2[at(p)][at(c)]);
        }
      }
    }
  };

  restore_2d_arr("min_known_hand", mem_.min_known_hand, kNumCardTypes);
  restore_2d_arr("faceup_taken", mem_.faceup_taken, kNumCardTypes);
  restore_2d_arr("faceup_passed", mem_.faceup_passed, kNumCardTypes);
  restore_2d_arr("faceup_passed_weak", mem_.faceup_passed_weak, kNumCardTypes);
  restore_2d_arr("faceup_passed_strong", mem_.faceup_passed_strong, kNumCardTypes);
  restore_2d_arr("color_played", mem_.color_played, kNumCardTypes);
  restore_2d_arr("gray_color_dumped", mem_.gray_color_dumped, kNumColors);
  restore_2d_arr("has_wild_exhaust", mem_.has_wild_exhaust, kNumColors);
  restore_2d_arr("draws_since_wild_exhaust", mem_.draws_since_wild_exhaust, kNumColors);
  restore_2d_arr("post_ticket_route", mem_.post_ticket_route, kNumRoutes);
  restore_2d_arr("last_claim_ply", mem_.last_claim_ply, kNumCities);

  restore_p_arr("has_gray_wild_cap", mem_.has_gray_wild_cap);
  restore_p_arr("gray_wild_max_col", mem_.gray_wild_max_col);
  restore_p_arr("draws_since_gray_wild", mem_.draws_since_gray_wild);
  restore_p_arr("blind_draws", mem_.blind_draws);
  restore_p_arr("ticket_draws", mem_.ticket_draws);
  restore_p_arr("hoard_draws", mem_.hoard_draws);
  restore_p_arr("init_tickets_kept", mem_.init_tickets_kept);
  restore_p_arr("mid_tickets_kept", mem_.mid_tickets_kept);
  restore_p_arr("mid_tickets_rejected", mem_.mid_tickets_rejected);
  restore_p_arr("last_tickets_kept", mem_.last_tickets_kept);
  restore_p_arr("first_route", mem_.first_route);
  restore_p_arr("first_route_ply", mem_.first_route_ply);
  restore_p_arr("first_route_pay_col", mem_.first_route_pay_col);
  restore_p_arr("first_route_wilds", mem_.first_route_wilds);
  restore_p_arr("first_route_is_gray", mem_.first_route_is_gray);
  restore_p_arr("second_route", mem_.second_route);
  restore_p_arr("second_route_ply", mem_.second_route_ply);
  restore_p_arr("second_route_pay_col", mem_.second_route_pay_col);
  restore_p_arr("second_route_wilds", mem_.second_route_wilds);
  restore_p_arr("second_route_is_gray", mem_.second_route_is_gray);
  restore_p_arr("first_mid_ticket_draw_trains", mem_.first_mid_ticket_draw_trains);
  restore_p_arr("first_mid_ticket_ply", mem_.first_mid_ticket_ply);
  restore_p_arr("first_mid_ticket_kept", mem_.first_mid_ticket_kept);
  restore_p_arr("first_mid_ticket_dealt", mem_.first_mid_ticket_dealt);
  restore_p_arr("first_mid_ticket_free_mask", mem_.first_mid_ticket_free_mask);
  restore_p_arr("last_ticket_draw_trains", mem_.last_ticket_draw_trains);
  restore_p_arr("last_mid_ticket_ply", mem_.last_mid_ticket_ply);
  restore_p_arr("last_mid_ticket_kept", mem_.last_mid_ticket_kept);
  restore_p_arr("last_mid_ticket_dealt", mem_.last_mid_ticket_dealt);
  restore_p_arr("last_mid_ticket_free_mask", mem_.last_mid_ticket_free_mask);

  if (extract_2d_opt("opp_history", &v2)) {
    mem_.opp_history_len = {0, 0};
    for (const auto& row : v2) {
      if (row.size() != 9) continue;
      const int p = row[0];
      if (p < 0 || p >= kNumPlayers) continue;
      auto& len = mem_.opp_history_len[at(p)];
      if (len < kBeliefPlayerHistLen) {
        mem_.opp_history[at(p)][at(len++)] = TtrEventRecord{
            static_cast<std::int8_t>(row[0]), static_cast<std::int8_t>(row[1]),
            static_cast<std::int8_t>(row[2]), static_cast<std::int8_t>(row[3]),
            static_cast<std::int8_t>(row[4]), static_cast<std::int8_t>(row[5]),
            static_cast<std::int8_t>(row[6]), static_cast<std::int16_t>(row[7]),
            static_cast<std::int16_t>(row[8])};
      }
    }
  }
  if (extract_2d_opt("history", &v2)) {
    mem_.history.clear();
    for (const auto& row : v2) {
      if (row.size() != 9) continue;
      mem_.history.push_back(TtrEventRecord{
          static_cast<std::int8_t>(row[0]), static_cast<std::int8_t>(row[1]),
          static_cast<std::int8_t>(row[2]), static_cast<std::int8_t>(row[3]),
          static_cast<std::int8_t>(row[4]), static_cast<std::int8_t>(row[5]),
          static_cast<std::int8_t>(row[6]), static_cast<std::int16_t>(row[7]),
          static_cast<std::int16_t>(row[8])});
    }
  }

  if (extract_1d_opt("own_hand", &v1) && static_cast<int>(v1.size()) == kNumCardTypes) {
    for (int c = 0; c < kNumCardTypes; ++c) {
      s->data.hand_counts[at(perspective)][at(c)] = static_cast<std::int8_t>(v1[at(c)]);
    }
  }
  if (extract_1d_opt("own_offered", &v1) && v1.size() == 3) {
    for (int i = 0; i < 3; ++i) {
      s->data.offered_tickets[at(perspective)][at(i)] = static_cast<std::int8_t>(v1[at(i)]);
    }
  }
  if (extract_1d_opt("own_buried", &v1) && static_cast<int>(v1.size()) == kNumTickets) {
    for (int t = 0; t < kNumTickets; ++t) {
      s->data.buried_above[at(perspective)][at(t)] = static_cast<std::int8_t>(v1[at(t)]);
    }
  }
  if (extract_1d_opt("deck_supply_cap", &v1) && static_cast<int>(v1.size()) == kNumCardTypes) {
    for (int c = 0; c < kNumCardTypes; ++c) {
      mem_.deck_supply_cap[at(c)] = static_cast<std::int8_t>(std::max(0, v1[at(c)]));
    }
    return;
  }
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int cap = kTotalCardsPerType[at(c)] - static_cast<int>(s->data.face_up_counts[at(c)]) -
                    static_cast<int>(s->data.discard_counts[at(c)]);
    mem_.deck_supply_cap[at(c)] = static_cast<std::int8_t>(
        std::max(0, std::min(cap, static_cast<int>(s->data.train_deck_size))));
  }
}

AnyMap TicketToRideBeliefTracker::pack_init_payload(const IGameState& gt_state,
                                                    int perspective) const {
  AnyMap out;
  if (perspective < 0 || perspective >= kNumPlayers) return out;
  out = serialize();
  std::vector<std::vector<int>> full_hist;
  full_hist.reserve(mem_.history.size());
  for (const auto& rec : mem_.history) {
    full_hist.push_back({static_cast<int>(rec.actor), static_cast<int>(rec.kind),
                         static_cast<int>(rec.color), static_cast<int>(rec.route),
                         static_cast<int>(rec.aux), static_cast<int>(rec.wilds_spent),
                         static_cast<int>(rec.is_gray), static_cast<int>(rec.mask),
                         static_cast<int>(rec.ply)});
  }
  out["history"] = std::any(std::move(full_hist));

  const auto& s = checked_cast<TicketToRideState>(gt_state);
  std::vector<int> own_hand(kNumCardTypes, 0);
  for (int c = 0; c < kNumCardTypes; ++c) {
    own_hand[at(c)] = static_cast<int>(s.data.hand_counts[at(perspective)][at(c)]);
  }
  std::vector<int> own_offered(3, -1);
  for (int i = 0; i < 3; ++i) {
    own_offered[at(i)] = static_cast<int>(s.data.offered_tickets[at(perspective)][at(i)]);
  }
  std::vector<int> own_buried(kNumTickets, -1);
  for (int t = 0; t < kNumTickets; ++t) {
    own_buried[at(t)] = static_cast<int>(s.data.buried_above[at(perspective)][at(t)]);
  }
  std::vector<int> deck_cap(kNumCardTypes, 0);
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int cap = kTotalCardsPerType[at(c)] - static_cast<int>(s.data.face_up_counts[at(c)]) -
                    static_cast<int>(s.data.discard_counts[at(c)]);
    const int mem_c = static_cast<int>(mem_.deck_supply_cap[at(c)]);
    deck_cap[at(c)] = std::max(0, std::min({mem_c, cap, static_cast<int>(s.data.train_deck_size)}));
  }
  out["own_hand"] = std::any(std::move(own_hand));
  out["own_offered"] = std::any(std::move(own_offered));
  out["own_buried"] = std::any(std::move(own_buried));
  out["deck_supply_cap"] = std::any(std::move(deck_cap));
  return out;
}

void TicketToRideBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                                     const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto push_hist = [&](const TtrEventRecord& rec) {
    mem_.history.push_back(rec);
    if (static_cast<int>(mem_.history.size()) > kBeliefHistLen) {
      mem_.history.erase(mem_.history.begin());
    }
    if (rec.actor >= 0 && rec.actor < kNumPlayers && rec.kind != 4) {
      auto& bucket = mem_.opp_history[at(rec.actor)];
      auto& len = mem_.opp_history_len[at(rec.actor)];
      if (len < kBeliefPlayerHistLen) {
        bucket[at(len++)] = rec;
      } else {
        for (int i = 1; i < kBeliefPlayerHistLen; ++i) {
          bucket[at(i - 1)] = bucket[at(i)];
        }
        bucket[at(kBeliefPlayerHistLen - 1)] = rec;
      }
    }
  };

  auto update_supply_cap = [&](const AnyMap& pl) {
    const auto it_d = pl.find("pub_delta");
    const auto it_s = pl.find("pub_supply");
    const auto it_td = pl.find("train_deck_size");
    if (it_d == pl.end() || it_s == pl.end() || it_td == pl.end()) return;
    const auto& pub_delta = std::any_cast<const std::vector<int>&>(it_d->second);
    const auto& pub_supply = std::any_cast<const std::vector<int>&>(it_s->second);
    const int deck_sz = std::any_cast<int>(it_td->second);
    for (int k = 0; k < kNumCardTypes; ++k) {
      const int raw = static_cast<int>(mem_.deck_supply_cap[at(k)]) + pub_delta[at(k)];
      const int max_rem = std::min(deck_sz, kTotalCardsPerType[at(k)] - pub_supply[at(k)]);
      mem_.deck_supply_cap[at(k)] = static_cast<std::int8_t>(std::max(0, std::min(raw, max_rem)));
    }
  };

  for (const auto& [kind, payload] : events) {
    const int ev_ply = get_int_or(payload, "ply", 0);
    if (kind == "faceup_draw") {
      const int p = get_int(payload, "actor");
      const int c = get_int(payload, "color");
      const auto it_pm = payload.find("passed_mask");
      const int pm = (it_pm != payload.end()) ? std::any_cast<int>(it_pm->second) : 0;
      if (p < 0 || p >= kNumPlayers || c < 0 || c >= kNumCardTypes) {
        throw std::logic_error("tickettoride tracker: invalid faceup_draw payload");
      }
      update_supply_cap(payload);
      mem_.min_known_hand[at(p)][at(c)] += 1;
      if (mem_.faceup_taken[at(p)][at(c)] < 100) mem_.faceup_taken[at(p)][at(c)] += 1;
      mem_.faceup_passed[at(p)][at(c)] = 0;
      mem_.faceup_passed_weak[at(p)][at(c)] = 0;
      mem_.faceup_passed_strong[at(p)][at(c)] = 0;
      if (c < kNumColors) {
        mem_.has_wild_exhaust[at(p)][at(c)] = 0;
        mem_.draws_since_wild_exhaust[at(p)][at(c)] = 0;
      }
      for (int k = 0; k < kNumCardTypes; ++k) {
        if (pm & (1 << k)) {
          if (mem_.faceup_passed[at(p)][at(k)] < 30) mem_.faceup_passed[at(p)][at(k)] += 1;
          if (mem_.faceup_passed_weak[at(p)][at(k)] < 30) {
            mem_.faceup_passed_weak[at(p)][at(k)] += 1;
          }
        }
      }
      if (mem_.hoard_draws[at(p)] < 100) mem_.hoard_draws[at(p)] += 1;
      push_hist({static_cast<std::int8_t>(p), 1, static_cast<std::int8_t>(c), -1, 1, 0, 0,
                 static_cast<std::int16_t>(pm), static_cast<std::int16_t>(ev_ply)});
    } else if (kind == "blind_draw") {
      const int p = get_int(payload, "actor");
      const auto it_pm = payload.find("passed_mask");
      const int pm = (it_pm != payload.end()) ? std::any_cast<int>(it_pm->second) : 0;
      if (p < 0 || p >= kNumPlayers) {
        throw std::logic_error("tickettoride tracker: invalid blind_draw payload");
      }
      update_supply_cap(payload);
      if (mem_.blind_draws[at(p)] < 120) mem_.blind_draws[at(p)] += 1;
      for (int k = 0; k < kNumCardTypes; ++k) {
        if (pm & (1 << k)) {
          if (mem_.faceup_passed[at(p)][at(k)] < 30) mem_.faceup_passed[at(p)][at(k)] += 1;
          if (mem_.faceup_passed_strong[at(p)][at(k)] < 30) {
            mem_.faceup_passed_strong[at(p)][at(k)] += 1;
          }
        }
      }
      for (int k = 0; k < kNumColors; ++k) {
        if (mem_.has_wild_exhaust[at(p)][at(k)] && mem_.draws_since_wild_exhaust[at(p)][at(k)] < 100) {
          mem_.draws_since_wild_exhaust[at(p)][at(k)] += 1;
        }
      }
      if (mem_.has_gray_wild_cap[at(p)] && mem_.draws_since_gray_wild[at(p)] < 100) {
        mem_.draws_since_gray_wild[at(p)] += 1;
      }
      if (mem_.hoard_draws[at(p)] < 100) mem_.hoard_draws[at(p)] += 1;
      push_hist({static_cast<std::int8_t>(p), 2, -1, -1, 1, 0, 0,
                 static_cast<std::int16_t>(pm), static_cast<std::int16_t>(ev_ply)});
    } else if (kind == "route_claimed") {
      const int p = get_int(payload, "actor");
      const int r = get_int(payload, "route");
      const int pay_c = get_int(payload, "pay_color");
      const int cc = get_int(payload, "color_cards");
      const int w = get_int(payload, "wilds");
      if (p < 0 || p >= kNumPlayers || r < 0 || r >= kNumRoutes) {
        throw std::logic_error("tickettoride tracker: invalid route_claimed payload");
      }
      update_supply_cap(payload);
      const int rc = kRoutes[at(r)].color;
      const bool is_gray = (rc == kColorGray);
      if (cc > 0 && pay_c >= 0 && pay_c < kNumColors) {
        mem_.min_known_hand[at(p)][at(pay_c)] = static_cast<std::int8_t>(
            std::max(0, static_cast<int>(mem_.min_known_hand[at(p)][at(pay_c)]) - cc));
        if (!is_gray) {
          // Colored-route claim reflects genuine demand; clear negative pass tells for pay_c.
          mem_.color_played[at(p)][at(pay_c)] = static_cast<std::int8_t>(
              std::min(100, static_cast<int>(mem_.color_played[at(p)][at(pay_c)]) + cc));
          mem_.faceup_passed[at(p)][at(pay_c)] = 0;
          mem_.faceup_passed_weak[at(p)][at(pay_c)] = 0;
          mem_.faceup_passed_strong[at(p)][at(pay_c)] = 0;
        } else {
          // Gray-route dump does not indicate colored-route demand and does not clear passed tells.
          mem_.gray_color_dumped[at(p)][at(pay_c)] = static_cast<std::int8_t>(
              std::min(100, static_cast<int>(mem_.gray_color_dumped[at(p)][at(pay_c)]) + cc));
        }
      }
      if (w > 0) {
        mem_.min_known_hand[at(p)][kColorWild] = static_cast<std::int8_t>(
            std::max(0, static_cast<int>(mem_.min_known_hand[at(p)][kColorWild]) - w));
        mem_.color_played[at(p)][kColorWild] = static_cast<std::int8_t>(
            std::min(100, static_cast<int>(mem_.color_played[at(p)][kColorWild]) + w));
        mem_.faceup_passed[at(p)][kColorWild] = 0;
        mem_.faceup_passed_weak[at(p)][kColorWild] = 0;
        mem_.faceup_passed_strong[at(p)][kColorWild] = 0;
        if (!is_gray && rc >= 0 && rc < kNumColors) {
          mem_.has_wild_exhaust[at(p)][at(rc)] = 1;
          mem_.draws_since_wild_exhaust[at(p)][at(rc)] = 0;
        } else if (is_gray) {
          mem_.has_gray_wild_cap[at(p)] = 1;
          mem_.gray_wild_max_col[at(p)] = static_cast<std::int8_t>(cc);
          mem_.draws_since_gray_wild[at(p)] = 0;
        }
      }
      if (mem_.first_route[at(p)] < 0) {
        mem_.first_route[at(p)] = static_cast<std::int8_t>(r);
        mem_.first_route_ply[at(p)] = static_cast<std::int16_t>(ev_ply);
        mem_.first_route_pay_col[at(p)] = static_cast<std::int8_t>(pay_c);
        mem_.first_route_wilds[at(p)] = static_cast<std::int8_t>(w);
        mem_.first_route_is_gray[at(p)] = static_cast<std::int8_t>(is_gray ? 1 : 0);
      } else if (mem_.second_route[at(p)] < 0) {
        mem_.second_route[at(p)] = static_cast<std::int8_t>(r);
        mem_.second_route_ply[at(p)] = static_cast<std::int16_t>(ev_ply);
        mem_.second_route_pay_col[at(p)] = static_cast<std::int8_t>(pay_c);
        mem_.second_route_wilds[at(p)] = static_cast<std::int8_t>(w);
        mem_.second_route_is_gray[at(p)] = static_cast<std::int8_t>(is_gray ? 1 : 0);
      }
      if (mem_.ticket_draws[at(p)] > 0) {
        mem_.post_ticket_route[at(p)][at(r)] = 1;
      }
      mem_.last_claim_ply[at(p)][at(kRoutes[at(r)].city_a)] = static_cast<std::int16_t>(ev_ply);
      mem_.last_claim_ply[at(p)][at(kRoutes[at(r)].city_b)] = static_cast<std::int16_t>(ev_ply);
      mem_.hoard_draws[at(p)] = 0;
      push_hist({static_cast<std::int8_t>(p), 3, static_cast<std::int8_t>(pay_c),
                 static_cast<std::int8_t>(r), static_cast<std::int8_t>(cc + w),
                 static_cast<std::int8_t>(w), static_cast<std::int8_t>(is_gray ? 1 : 0), 0,
                 static_cast<std::int16_t>(ev_ply)});
    } else if (kind == "tickets_drawn") {
      const int p = get_int(payload, "actor");
      const int cnt = get_int(payload, "count");
      if (p < 0 || p >= kNumPlayers) {
        throw std::logic_error("tickettoride tracker: invalid tickets_drawn payload");
      }
      if (mem_.ticket_draws[at(p)] < 50) mem_.ticket_draws[at(p)] += 1;
      const auto it_tl = payload.find("trains_left");
      const int tl = (it_tl != payload.end()) ? std::any_cast<int>(it_tl->second) : -1;
      const auto it_fm = payload.find("free_mask");
      const int fm = (it_fm != payload.end()) ? std::any_cast<int>(it_fm->second) : 0;
      if (tl >= 0) {
        mem_.last_ticket_draw_trains[at(p)] = static_cast<std::int8_t>(tl);
        if (mem_.first_mid_ticket_draw_trains[at(p)] < 0) {
          mem_.first_mid_ticket_draw_trains[at(p)] = static_cast<std::int8_t>(tl);
          mem_.first_mid_ticket_free_mask[at(p)] = fm;
          mem_.first_mid_ticket_ply[at(p)] = static_cast<std::int16_t>(ev_ply);
        }
      }
      mem_.last_mid_ticket_free_mask[at(p)] = fm;
      mem_.last_mid_ticket_ply[at(p)] = static_cast<std::int16_t>(ev_ply);
      push_hist({static_cast<std::int8_t>(p), 4, -1, -1, static_cast<std::int8_t>(cnt), 0, 0, 0,
                 static_cast<std::int16_t>(ev_ply)});
    } else if (kind == "tickets_kept") {
      const int p = get_int(payload, "actor");
      const int is_init = get_int(payload, "init");
      const int dealt = get_int(payload, "dealt");
      const int kept = get_int(payload, "kept");
      const auto it_tl = payload.find("trains_left");
      const int tl = (it_tl != payload.end()) ? std::any_cast<int>(it_tl->second) : kInitialTrains;
      if (p < 0 || p >= kNumPlayers) {
        throw std::logic_error("tickettoride tracker: invalid tickets_kept payload");
      }
      const int rej = std::max(0, dealt - kept);
      if (is_init) {
        mem_.init_tickets_kept[at(p)] = static_cast<std::int8_t>(kept);
      } else {
        mem_.mid_tickets_kept[at(p)] = static_cast<std::int8_t>(
            std::min(30, static_cast<int>(mem_.mid_tickets_kept[at(p)]) + kept));
        mem_.mid_tickets_rejected[at(p)] = static_cast<std::int8_t>(
            std::min(30, static_cast<int>(mem_.mid_tickets_rejected[at(p)]) + rej));
        if (mem_.first_mid_ticket_dealt[at(p)] == 0) {
          mem_.first_mid_ticket_kept[at(p)] = static_cast<std::int8_t>(kept);
          mem_.first_mid_ticket_dealt[at(p)] = static_cast<std::int8_t>(dealt);
          mem_.first_mid_ticket_ply[at(p)] = static_cast<std::int16_t>(ev_ply);
        }
        mem_.last_mid_ticket_kept[at(p)] = static_cast<std::int8_t>(kept);
        mem_.last_mid_ticket_dealt[at(p)] = static_cast<std::int8_t>(dealt);
        mem_.last_mid_ticket_ply[at(p)] = static_cast<std::int16_t>(ev_ply);
      }
      mem_.last_tickets_kept[at(p)] = static_cast<std::int8_t>(kept);
      push_hist({static_cast<std::int8_t>(p), 5, static_cast<std::int8_t>(kept), -1,
                 static_cast<std::int8_t>(dealt), 0, 0, static_cast<std::int16_t>(tl),
                 static_cast<std::int16_t>(ev_ply)});
    }
  }
}

void TicketToRideBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                                 const IBeliefFeatureExtractor* extractor,
                                                 const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumTickets || layout.segments != 1) {
    throw std::logic_error("tickettoride tracker: belief sequence layout mismatch");
  }
  const auto& s = checked_cast<TicketToRideState>(root_state);
  const auto& d = s.data;
  if (d.terminal) return;

  const int opp = 1 - root_player;
  const int opp_held = d.ticket_count[at(opp)];
  if (opp_held <= 0) return;

  const auto unavail = compute_unavailable_for_opp(d, root_player);
  belief_sequence::Problem problem;
  problem.pool.assign(kNumTickets, 0);
  int locked_opp_held = 0;
  int eligible_cnt = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(root_player)][at(t)] == -3) {
      ++locked_opp_held;
      continue;
    }
    problem.pool[at(t)] = unavail[at(t)] ? 0 : 1;
    eligible_cnt += problem.pool[at(t)];
  }
  const int rem_opp_held = opp_held - locked_opp_held;
  if (rem_opp_held < 0 || eligible_cnt < rem_opp_held) {
    throw std::logic_error("tickettoride tracker: eligible ticket pool smaller than opp rem_held");
  }
  if (rem_opp_held == 0) return;
  problem.sizes = {rem_opp_held};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("tickettoride tracker: belief feature extraction size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x5454525553413250ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void TicketToRideBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                                 std::mt19937_64& rng) const {
  auto* s = dynamic_cast<TicketToRideState*>(&state);
  if (!s || observer < 0 || observer >= kNumPlayers) return;
  auto& d = s->data;
  if (d.terminal) return;

  const int opp = 1 - observer;
  const StateHash64 obs_hash_before = s->state_hash_for_perspective(observer);

  // ---- 1. Resample unseen destination tickets FIRST (so train cards can condition on them!) ----
  const auto unavail = compute_unavailable_for_opp(d, observer);
  std::vector<int> ticket_pool;
  ticket_pool.reserve(kNumTickets);
  int my_buried_cnt = 0;
  int locked_opp_off = 0;
  int locked_opp_held = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    const int ba = d.buried_above[at(observer)][at(t)];
    if (ba >= 0) ++my_buried_cnt;
    if (ba == -2) ++locked_opp_off;
    if (ba == -3) {
      ++locked_opp_held;
      continue;
    }
    if (!unavail[at(t)]) ticket_pool.push_back(t);
  }

  const int opp_held = d.ticket_count[at(opp)];
  const int opp_off = opp_offered_count_public(d, opp);
  const int rem_opp_held = opp_held - locked_opp_held;
  const int rem_opp_off = opp_off - locked_opp_off;
  const int rem_deck_sz = static_cast<int>(d.ticket_deck_size) - my_buried_cnt;
  const int expected_eligible = rem_opp_held + rem_opp_off + rem_deck_sz;
  if (rem_opp_held < 0 || rem_opp_off < 0 || rem_deck_sz < 0 ||
      static_cast<int>(ticket_pool.size()) != expected_eligible) {
    throw std::logic_error("tickettoride randomize_unseen: eligible ticket pool " +
                           std::to_string(ticket_pool.size()) + " != expected " +
                           std::to_string(expected_eligible));
  }

  d.player_tickets[at(opp)].fill(0);
  d.offered_tickets[at(opp)].fill(-1);
  d.ticket_deck.fill(-1);
  d.buried_above[at(opp)].fill(-1);

  const bool use_learned = samples_observer_ == observer && samples_ && !samples_->empty() &&
                           obs_hash_before == samples_state_;

  std::array<bool, kNumTickets> assigned_opp{};
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(observer)][at(t)] == -3) {
      d.player_tickets[at(opp)][at(t)] = 1;
      assigned_opp[at(t)] = true;
    }
  }

  std::vector<int> rest_tickets;
  rest_tickets.reserve(ticket_pool.size());

  if (use_learned && rem_opp_held > 0) {
    const auto& chosen =
        (*samples_)[std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng)];
    const auto& opp_t = chosen[0];
    if (static_cast<int>(opp_t.size()) != rem_opp_held) {
      throw std::logic_error("tickettoride randomize_unseen: belief sample ticket count mismatch");
    }
    for (int tid : opp_t) {
      if (tid < 0 || tid >= kNumTickets || unavail[at(tid)] ||
          d.buried_above[at(observer)][at(tid)] == -3 || assigned_opp[at(tid)]) {
        throw std::logic_error("tickettoride randomize_unseen: invalid sampled ticket id");
      }
      d.player_tickets[at(opp)][at(tid)] = 1;
      assigned_opp[at(tid)] = true;
    }
    for (int tid : ticket_pool) {
      if (!assigned_opp[at(tid)]) rest_tickets.push_back(tid);
    }
    std::shuffle(rest_tickets.begin(), rest_tickets.end(), rng);
  } else if (rem_opp_held > 0) {
    // Unpolluted opponent historical ticket intent weights (immune to observer blocking!).
    const auto& topo = map_topology();
    int opp_claimed_cnt = 0;
    std::array<int, kNumCities> opp_deg{};
    for (int r = 0; r < kNumRoutes; ++r) {
      if (d.route_owner[at(r)] == opp) {
        ++opp_claimed_cnt;
        opp_deg[at(kRoutes[at(r)].city_a)] += 1;
        opp_deg[at(kRoutes[at(r)].city_b)] += 1;
      }
    }
    std::array<std::array<int, kNumCities>, kNumCities> intent_dists{};
    if (opp_claimed_cnt > 0) {
      for (int c = 0; c < kNumCities; ++c) {
        intent_dists[at(c)] = opp_intent_dists_from(d, opp, c);
      }
    }
    int r1_a = -1, r1_b = -1, r2_a = -1, r2_b = -1;
    if (mem_.first_route[at(opp)] >= 0 && mem_.first_route[at(opp)] < kNumRoutes) {
      r1_a = kRoutes[at(mem_.first_route[at(opp)])].city_a;
      r1_b = kRoutes[at(mem_.first_route[at(opp)])].city_b;
    }
    if (mem_.second_route[at(opp)] >= 0 && mem_.second_route[at(opp)] < kNumRoutes) {
      r2_a = kRoutes[at(mem_.second_route[at(opp)])].city_a;
      r2_b = kRoutes[at(mem_.second_route[at(opp)])].city_b;
    }
    const int free_mask_union =
        mem_.first_mid_ticket_free_mask[at(opp)] | mem_.last_mid_ticket_free_mask[at(opp)];

    std::uniform_real_distribution<double> udist(1e-12, 1.0);
    std::vector<std::pair<double, int>> keyed_t;
    keyed_t.reserve(ticket_pool.size());
    for (int tid : ticket_pool) {
      const auto& td = kTickets[at(tid)];
      double w = 1.0;
      if (opp_claimed_cnt > 0) {
        const int hist_rem = intent_dists[at(td.city_a)][at(td.city_b)];
        const int base_d = std::max(1, topo.base_dist[at(td.city_a)][at(td.city_b)]);
        const double prog = clampf(1.0f - static_cast<float>(hist_rem) / static_cast<float>(base_d),
                                   0.0f, 1.0f);
        const int touches = (opp_deg[at(td.city_a)] > 0 ? 1 : 0) +
                            (opp_deg[at(td.city_b)] > 0 ? 1 : 0);
        w *= (0.45 + 1.40 * prog + 0.35 * static_cast<double>(touches));
        if (r1_a >= 0 && (td.city_a == r1_a || td.city_a == r1_b ||
                          td.city_b == r1_a || td.city_b == r1_b)) {
          w *= 1.35;
        }
        if (r2_a >= 0 && (td.city_a == r2_a || td.city_a == r2_b ||
                          td.city_b == r2_a || td.city_b == r2_b)) {
          w *= 1.20;
        }
        if (mem_.mid_tickets_kept[at(opp)] > 0 && (free_mask_union & (1 << tid))) {
          w *= 2.0;
        }
      }
      if (d.buried_above[at(observer)][at(tid)] == -4) {
        w *= 1.40;
      }
      w = std::max(0.25, std::min(4.0, w));
      keyed_t.push_back({-std::log(udist(rng)) / w, tid});
    }
    std::nth_element(keyed_t.begin(), keyed_t.begin() + rem_opp_held, keyed_t.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int i = 0; i < rem_opp_held; ++i) {
      d.player_tickets[at(opp)][at(keyed_t[at(i)].second)] = 1;
    }
    for (int i = rem_opp_held; i < static_cast<int>(keyed_t.size()); ++i) {
      rest_tickets.push_back(keyed_t[at(i)].second);
    }
    std::shuffle(rest_tickets.begin(), rest_tickets.end(), rng);
  } else {
    rest_tickets = ticket_pool;
    std::shuffle(rest_tickets.begin(), rest_tickets.end(), rng);
  }

  int off_cursor = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(observer)][at(t)] == -2) {
      d.offered_tickets[at(opp)][at(off_cursor++)] = static_cast<std::int8_t>(t);
    }
  }
  int cursor = 0;
  for (int i = 0; i < rem_opp_off; ++i) {
    d.offered_tickets[at(opp)][at(off_cursor++)] = static_cast<std::int8_t>(rest_tickets[at(cursor++)]);
  }
  if (opp_off > 1) {
    std::sort(d.offered_tickets[at(opp)].begin(), d.offered_tickets[at(opp)].begin() + opp_off);
  }

  // Place observer's known FIFO-buried tickets at their exact depth in d.ticket_deck!
  for (int t = 0; t < kNumTickets; ++t) {
    const int above = d.buried_above[at(observer)][at(t)];
    if (above < 0) continue;
    const int pos = (static_cast<int>(d.ticket_deck_size) - 1) - above;
    if (pos < 0 || pos >= d.ticket_deck_size || d.ticket_deck[at(pos)] != -1) {
      throw std::logic_error("tickettoride randomize_unseen: invalid buried_above slot");
    }
    d.ticket_deck[at(pos)] = static_cast<std::int8_t>(t);
  }
  // Place -4 (possibly rejected to deck bottom) tickets toward bottom open slots of d.ticket_deck.
  std::vector<int> bottom_m4;
  std::vector<int> normal_rest;
  for (int i = cursor; i < static_cast<int>(rest_tickets.size()); ++i) {
    const int tid = rest_tickets[at(i)];
    if (d.buried_above[at(observer)][at(tid)] == -4) {
      bottom_m4.push_back(tid);
    } else {
      normal_rest.push_back(tid);
    }
  }
  std::size_t b_cur = 0;
  std::size_t n_cur = 0;
  for (int i = 0; i < d.ticket_deck_size; ++i) {
    if (d.ticket_deck[at(i)] == -1) {
      if (b_cur < bottom_m4.size()) {
        d.ticket_deck[at(i)] = static_cast<std::int8_t>(bottom_m4[b_cur++]);
      } else {
        d.ticket_deck[at(i)] = static_cast<std::int8_t>(normal_rest[n_cur++]);
      }
    }
  }

  // ---- 2. Resample unseen train car cards (deck_supply_cap + cluster/set sampler) ----
  for (int c = 0; c < kNumCardTypes; ++c) {
    if (d.hand_counts[at(observer)][at(c)] < 0) {
      throw std::logic_error("tickettoride randomize_unseen: observer own hand contains placeholder");
    }
  }
  const TtrCardSupplySummary sup = compute_card_supply_summary(d, observer, &mem_);
  int unseen_train_total = 0;
  int deck_cap_sum = 0;
  std::array<int, kNumCardTypes> forced_extra{};
  int forced_extra_sum = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int rem = sup.unseen_cards[at(c)];
    const int known = mem_.min_known_hand[at(opp)][at(c)];
    if (rem < known || known < 0) {
      throw std::logic_error("tickettoride randomize_unseen: train card pool conservation violated");
    }
    unseen_train_total += rem;
    deck_cap_sum += sup.effective_deck_cap[at(c)];
    forced_extra[at(c)] = std::max(0, sup.unknown_cards[at(c)] - sup.effective_deck_cap[at(c)]);
    forced_extra_sum += forced_extra[at(c)];
  }

  const int opp_hand_sz = d.hand_count[at(opp)];
  const int expected_train_unseen = opp_hand_sz + static_cast<int>(d.train_deck_size);
  if (unseen_train_total != expected_train_unseen) {
    throw std::logic_error("tickettoride randomize_unseen: unseen train cards " +
                           std::to_string(unseen_train_total) + " != expected " +
                           std::to_string(expected_train_unseen));
  }
  if (sup.known_opp_sum > opp_hand_sz) {
    throw std::logic_error("tickettoride randomize_unseen: min_known_hand exceeds opp hand_count");
  }
  if (deck_cap_sum < static_cast<int>(d.train_deck_size)) {
    throw std::logic_error("tickettoride randomize_unseen: deck_supply_cap sum < train_deck_size");
  }

  const int rem_opp_cards = opp_hand_sz - sup.known_opp_sum;
  if (forced_extra_sum > rem_opp_cards) {
    throw std::logic_error("tickettoride randomize_unseen: forced_extra exceeds rem_opp_cards");
  }

  std::array<int, kNumCardTypes> pool_rem{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    d.hand_counts[at(opp)][at(c)] =
        static_cast<std::int8_t>(mem_.min_known_hand[at(opp)][at(c)] + forced_extra[at(c)]);
    pool_rem[at(c)] = sup.effective_deck_cap[at(c)];
  }
  const int need_opp = rem_opp_cards - forced_extra_sum;

  if (need_opp > 0 && d.train_deck_size > 0) {
    // Base color weights from sampled opp tickets, tiered faceup_passed, wild-exhaust decay,
    // and gray-route hoarding / multi-wild bursts.
    std::array<double, kNumColors> col_demand{};
    bool has_long_gray_need = false;
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.player_tickets[at(opp)][at(t)] != 1) continue;
      const auto& td = kTickets[at(t)];
      const auto dist_a = shortest_dists_from(d, opp, td.city_a);
      const int opt = dist_a[at(td.city_b)];
      if (opt <= 0 || opt >= 999) continue;
      const auto dist_b = shortest_dists_from(d, opp, td.city_b);
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        const int best_with = std::min(dist_a[at(rd.city_a)] + rd.length + dist_b[at(rd.city_b)],
                                       dist_a[at(rd.city_b)] + rd.length + dist_b[at(rd.city_a)]);
        if (best_with <= opt) {
          if (rd.color < kNumColors) {
            const double w_twin = (rd.twin_route >= 0 && is_route_open(d, rd.twin_route)) ? 0.5 : 1.0;
            col_demand[at(rd.color)] += w_twin * static_cast<double>(rd.length);
          } else if (rd.length >= 4) {
            has_long_gray_need = true;
          }
        }
      }
    }

    const int hoard = std::min(10, static_cast<int>(mem_.hoard_draws[at(opp)]));
    const double hoard_scale = 1.0 + 0.06 * static_cast<double>(hoard);
    std::array<double, kNumCardTypes> base_w{};
    for (int c = 0; c < kNumColors; ++c) {
      const int strong_p = std::min(6, static_cast<int>(mem_.faceup_passed_strong[at(opp)][at(c)]));
      const int weak_p = std::min(6, static_cast<int>(mem_.faceup_passed_weak[at(opp)][at(c)]));
      const double pass_pen =
          (1.0 / (1.0 + 0.45 * static_cast<double>(strong_p))) *
          (1.0 / (1.0 + 0.12 * static_cast<double>(weak_p)));
      double exhaust_mult = 1.0;
      if (mem_.has_wild_exhaust[at(opp)][at(c)]) {
        const int dr = std::min(5, static_cast<int>(mem_.draws_since_wild_exhaust[at(opp)][at(c)]));
        exhaust_mult = clampf(0.08f + 0.14f * static_cast<float>(dr), 0.08f, 0.78f);
      }
      const double dem_boost = 1.0 + std::min(1.25, 0.09 * hoard_scale * col_demand[at(c)]);
      base_w[at(c)] = std::max(0.05, std::min(2.60, pass_pen * exhaust_mult * dem_boost));
    }
    const int w_strong = std::min(6, static_cast<int>(mem_.faceup_passed_strong[at(opp)][kColorWild]));
    const int w_weak = std::min(6, static_cast<int>(mem_.faceup_passed_weak[at(opp)][kColorWild]));
    const double wild_pass_pen =
        (1.0 / (1.0 + 0.40 * static_cast<double>(w_strong))) *
        (1.0 / (1.0 + 0.10 * static_cast<double>(w_weak)));
    const int wild_hoard = std::min(10, std::max(hoard, opp_hand_sz - 5));
    const double gray_wild_boost = has_long_gray_need ? 1.15 : 1.0;
    base_w[kColorWild] = std::max(
        0.15, std::min(2.50, wild_pass_pen * gray_wild_boost *
                                 (1.0 + 0.07 * static_cast<double>(std::max(0, wild_hoard)))));

    // Sequential Polya-Urn set-clustering sampler: eliminates flat "rainbow hand" bias while
    // strictly honoring pool_rem[c] <= effective_deck_cap[c].
    const double cluster_strength =
        (0.22 + 0.07 * static_cast<double>(hoard)) * (has_long_gray_need || hoard >= 4 ? 1.30 : 1.0);
    const bool apply_gray_cap =
        (mem_.has_gray_wild_cap[at(opp)] != 0 && mem_.draws_since_gray_wild[at(opp)] <= 4);
    const int gray_cap_lim =
        static_cast<int>(mem_.gray_wild_max_col[at(opp)]) +
        static_cast<int>(mem_.draws_since_gray_wild[at(opp)]);

    for (int step = 0; step < need_opp; ++step) {
      std::array<double, kNumCardTypes> scores{};
      double total_score = 0.0;
      for (int c = 0; c < kNumCardTypes; ++c) {
        if (pool_rem[at(c)] <= 0) continue;
        double w = base_w[at(c)];
        const int cur_cnt = static_cast<int>(d.hand_counts[at(opp)][at(c)]);
        if (c < kNumColors) {
          if (cur_cnt > 0 && cur_cnt < 6) {
            const double affinity =
                (mem_.faceup_passed_strong[at(opp)][at(c)] == 0 && !mem_.has_wild_exhaust[at(opp)][at(c)])
                    ? cluster_strength
                    : (0.25 * cluster_strength);
            w *= (1.0 + affinity * static_cast<double>(std::min(4, cur_cnt)));
          } else if (cur_cnt >= 6) {
            w *= 0.35;
          }
          if (apply_gray_cap && cur_cnt >= gray_cap_lim) {
            w *= 0.20;
          }
        } else {
          // Multi-wild burst when hoarding without strong wild rejections.
          if (cur_cnt > 0 && cur_cnt < 4 && w_strong == 0 && (hoard >= 3 || opp_hand_sz >= 7)) {
            w *= (1.0 + 0.18 * static_cast<double>(std::min(3, cur_cnt)));
          }
        }
        const double sc = static_cast<double>(pool_rem[at(c)]) * std::max(0.02, w);
        scores[at(c)] = sc;
        total_score += sc;
      }
      int chosen_c = -1;
      if (total_score > 0.0) {
        double rval = std::uniform_real_distribution<double>(0.0, total_score)(rng);
        for (int c = 0; c < kNumCardTypes; ++c) {
          if (scores[at(c)] <= 0.0) continue;
          rval -= scores[at(c)];
          if (rval <= 0.0) {
            chosen_c = c;
            break;
          }
        }
      }
      if (chosen_c < 0) {
        for (int c = 0; c < kNumCardTypes; ++c) {
          if (pool_rem[at(c)] > 0) {
            chosen_c = c;
            break;
          }
        }
      }
      d.hand_counts[at(opp)][at(chosen_c)] += 1;
      pool_rem[at(chosen_c)] -= 1;
    }
  } else if (need_opp > 0) {
    // train_deck_size == 0 -> all remaining pool_rem goes to opp's hand.
    for (int c = 0; c < kNumCardTypes; ++c) {
      d.hand_counts[at(opp)][at(c)] += static_cast<std::int8_t>(pool_rem[at(c)]);
      pool_rem[at(c)] = 0;
    }
  }

  std::vector<std::int8_t> deck_rem;
  deck_rem.reserve(static_cast<std::size_t>(d.train_deck_size));
  for (int c = 0; c < kNumCardTypes; ++c) {
    for (int k = 0; k < pool_rem[at(c)]; ++k) {
      deck_rem.push_back(static_cast<std::int8_t>(c));
    }
  }
  if (static_cast<int>(deck_rem.size()) != static_cast<int>(d.train_deck_size)) {
    throw std::logic_error("tickettoride randomize_unseen: deck_rem size != train_deck_size");
  }
  std::shuffle(deck_rem.begin(), deck_rem.end(), rng);
  d.train_deck.fill(-1);
  for (int i = 0; i < d.train_deck_size; ++i) {
    d.train_deck[at(i)] = deck_rem[at(i)];
  }
}

AnyMap TicketToRideBeliefTracker::serialize() const {
  AnyMap m;
  std::vector<std::vector<int>> known(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> taken(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> passed(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> passed_weak(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> passed_strong(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> played(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> gray_dumped(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> wild_exhaust(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> draws_exhaust(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> post_route(kNumPlayers, std::vector<int>(kNumRoutes, 0));
  std::vector<std::vector<int>> claim_ply(kNumPlayers, std::vector<int>(kNumCities, -1));
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumCardTypes; ++c) {
      known[at(p)][at(c)] = static_cast<int>(mem_.min_known_hand[at(p)][at(c)]);
      taken[at(p)][at(c)] = static_cast<int>(mem_.faceup_taken[at(p)][at(c)]);
      passed[at(p)][at(c)] = static_cast<int>(mem_.faceup_passed[at(p)][at(c)]);
      passed_weak[at(p)][at(c)] = static_cast<int>(mem_.faceup_passed_weak[at(p)][at(c)]);
      passed_strong[at(p)][at(c)] = static_cast<int>(mem_.faceup_passed_strong[at(p)][at(c)]);
      played[at(p)][at(c)] = static_cast<int>(mem_.color_played[at(p)][at(c)]);
    }
    for (int c = 0; c < kNumColors; ++c) {
      gray_dumped[at(p)][at(c)] = static_cast<int>(mem_.gray_color_dumped[at(p)][at(c)]);
      wild_exhaust[at(p)][at(c)] = static_cast<int>(mem_.has_wild_exhaust[at(p)][at(c)]);
      draws_exhaust[at(p)][at(c)] = static_cast<int>(mem_.draws_since_wild_exhaust[at(p)][at(c)]);
    }
    for (int r = 0; r < kNumRoutes; ++r) {
      post_route[at(p)][at(r)] = static_cast<int>(mem_.post_ticket_route[at(p)][at(r)]);
    }
    for (int c = 0; c < kNumCities; ++c) {
      claim_ply[at(p)][at(c)] = static_cast<int>(mem_.last_claim_ply[at(p)][at(c)]);
    }
  }
  std::vector<int> deck_cap(kNumCardTypes, 0);
  for (int c = 0; c < kNumCardTypes; ++c) {
    deck_cap[at(c)] = static_cast<int>(mem_.deck_supply_cap[at(c)]);
  }
  std::vector<std::vector<int>> hist_rows;
  hist_rows.reserve(static_cast<std::size_t>(mem_.opp_history_len[0] + mem_.opp_history_len[1]));
  for (int p = 0; p < kNumPlayers; ++p) {
    const int len = std::min(kBeliefPlayerHistLen, static_cast<int>(mem_.opp_history_len[at(p)]));
    for (int i = 0; i < len; ++i) {
      const auto& rec = mem_.opp_history[at(p)][at(i)];
      hist_rows.push_back({static_cast<int>(rec.actor), static_cast<int>(rec.kind),
                           static_cast<int>(rec.color), static_cast<int>(rec.route),
                           static_cast<int>(rec.aux), static_cast<int>(rec.wilds_spent),
                           static_cast<int>(rec.is_gray), static_cast<int>(rec.mask),
                           static_cast<int>(rec.ply)});
    }
  }
  m["min_known_hand"] = std::any(std::move(known));
  m["faceup_taken"] = std::any(std::move(taken));
  m["faceup_passed"] = std::any(std::move(passed));
  m["faceup_passed_weak"] = std::any(std::move(passed_weak));
  m["faceup_passed_strong"] = std::any(std::move(passed_strong));
  m["color_played"] = std::any(std::move(played));
  m["gray_color_dumped"] = std::any(std::move(gray_dumped));
  m["deck_supply_cap"] = std::any(std::move(deck_cap));
  m["has_wild_exhaust"] = std::any(std::move(wild_exhaust));
  m["draws_since_wild_exhaust"] = std::any(std::move(draws_exhaust));
  m["has_gray_wild_cap"] =
      std::any(std::vector<int>{mem_.has_gray_wild_cap[0], mem_.has_gray_wild_cap[1]});
  m["gray_wild_max_col"] =
      std::any(std::vector<int>{mem_.gray_wild_max_col[0], mem_.gray_wild_max_col[1]});
  m["draws_since_gray_wild"] =
      std::any(std::vector<int>{mem_.draws_since_gray_wild[0], mem_.draws_since_gray_wild[1]});
  m["blind_draws"] = std::any(std::vector<int>{mem_.blind_draws[0], mem_.blind_draws[1]});
  m["ticket_draws"] = std::any(std::vector<int>{mem_.ticket_draws[0], mem_.ticket_draws[1]});
  m["hoard_draws"] = std::any(std::vector<int>{mem_.hoard_draws[0], mem_.hoard_draws[1]});
  m["init_tickets_kept"] =
      std::any(std::vector<int>{mem_.init_tickets_kept[0], mem_.init_tickets_kept[1]});
  m["mid_tickets_kept"] =
      std::any(std::vector<int>{mem_.mid_tickets_kept[0], mem_.mid_tickets_kept[1]});
  m["mid_tickets_rejected"] =
      std::any(std::vector<int>{mem_.mid_tickets_rejected[0], mem_.mid_tickets_rejected[1]});
  m["last_tickets_kept"] =
      std::any(std::vector<int>{mem_.last_tickets_kept[0], mem_.last_tickets_kept[1]});
  m["first_route"] = std::any(std::vector<int>{mem_.first_route[0], mem_.first_route[1]});
  m["first_route_ply"] =
      std::any(std::vector<int>{mem_.first_route_ply[0], mem_.first_route_ply[1]});
  m["first_route_pay_col"] =
      std::any(std::vector<int>{mem_.first_route_pay_col[0], mem_.first_route_pay_col[1]});
  m["first_route_wilds"] =
      std::any(std::vector<int>{mem_.first_route_wilds[0], mem_.first_route_wilds[1]});
  m["first_route_is_gray"] =
      std::any(std::vector<int>{mem_.first_route_is_gray[0], mem_.first_route_is_gray[1]});
  m["second_route"] = std::any(std::vector<int>{mem_.second_route[0], mem_.second_route[1]});
  m["second_route_ply"] =
      std::any(std::vector<int>{mem_.second_route_ply[0], mem_.second_route_ply[1]});
  m["second_route_pay_col"] =
      std::any(std::vector<int>{mem_.second_route_pay_col[0], mem_.second_route_pay_col[1]});
  m["second_route_wilds"] =
      std::any(std::vector<int>{mem_.second_route_wilds[0], mem_.second_route_wilds[1]});
  m["second_route_is_gray"] =
      std::any(std::vector<int>{mem_.second_route_is_gray[0], mem_.second_route_is_gray[1]});
  m["first_mid_ticket_draw_trains"] = std::any(
      std::vector<int>{mem_.first_mid_ticket_draw_trains[0], mem_.first_mid_ticket_draw_trains[1]});
  m["first_mid_ticket_ply"] =
      std::any(std::vector<int>{mem_.first_mid_ticket_ply[0], mem_.first_mid_ticket_ply[1]});
  m["first_mid_ticket_kept"] =
      std::any(std::vector<int>{mem_.first_mid_ticket_kept[0], mem_.first_mid_ticket_kept[1]});
  m["first_mid_ticket_dealt"] =
      std::any(std::vector<int>{mem_.first_mid_ticket_dealt[0], mem_.first_mid_ticket_dealt[1]});
  m["first_mid_ticket_free_mask"] = std::any(
      std::vector<int>{mem_.first_mid_ticket_free_mask[0], mem_.first_mid_ticket_free_mask[1]});
  m["last_ticket_draw_trains"] =
      std::any(std::vector<int>{mem_.last_ticket_draw_trains[0], mem_.last_ticket_draw_trains[1]});
  m["last_mid_ticket_ply"] =
      std::any(std::vector<int>{mem_.last_mid_ticket_ply[0], mem_.last_mid_ticket_ply[1]});
  m["last_mid_ticket_kept"] =
      std::any(std::vector<int>{mem_.last_mid_ticket_kept[0], mem_.last_mid_ticket_kept[1]});
  m["last_mid_ticket_dealt"] =
      std::any(std::vector<int>{mem_.last_mid_ticket_dealt[0], mem_.last_mid_ticket_dealt[1]});
  m["last_mid_ticket_free_mask"] = std::any(
      std::vector<int>{mem_.last_mid_ticket_free_mask[0], mem_.last_mid_ticket_free_mask[1]});
  m["post_ticket_route"] = std::any(std::move(post_route));
  m["last_claim_ply"] = std::any(std::move(claim_ply));
  m["opp_history_len"] =
      std::any(std::vector<int>{mem_.opp_history_len[0], mem_.opp_history_len[1]});
  m["opp_history"] = std::any(std::move(hist_rows));
  return m;
}

void TicketToRideBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                                 int perspective_player,
                                                 const IBeliefTracker* tracker,
                                                 std::vector<float>* out) const {
  if (perspective_player < 0 || perspective_player >= kNumPlayers) {
    throw std::invalid_argument("tickettoride belief extractor: invalid perspective_player");
  }
  const auto& st = checked_cast<TicketToRideState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* tr = dynamic_cast<const TicketToRideBeliefTracker*>(tracker);
  const auto& topo = map_topology();

  out->assign(static_cast<std::size_t>(kBeliefFeatureDim), 0.0f);
  auto tok = [&](int token_idx) -> float* {
    return out->data() +
           static_cast<std::size_t>(token_idx) * static_cast<std::size_t>(kBeliefTokenDim);
  };

  // Precompute city degrees, open connections, color supply & claimed spaces.
  std::array<int, kNumCities> opp_deg{};
  std::array<int, kNumCities> me_deg{};
  std::array<int, kNumCities> open_deg{};
  std::array<int, kNumCities> opp_city_train_sum{};
  std::array<int, kNumCities> opp_city_post_deg{};
  std::array<int, kNumColors + 1> open_color_spaces{};
  std::array<int, kNumColors + 1> opp_claimed_color_spaces{};
  std::array<int, kNumColors + 1> me_claimed_color_spaces{};
  std::array<int, kNumColors + 1> opp_loose_color_len{};
  int opp_claimed_routes_cnt = 0;
  int me_claimed_routes_cnt = 0;
  int opp_post_ticket_route_cnt = 0;

  for (int r = 0; r < kNumRoutes; ++r) {
    const auto& rd = kRoutes[at(r)];
    const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
    const int owner = d.route_owner[at(r)];
    if (owner == opp) {
      ++opp_claimed_routes_cnt;
      opp_deg[at(rd.city_a)] += 1;
      opp_deg[at(rd.city_b)] += 1;
      opp_city_train_sum[at(rd.city_a)] += rd.length;
      opp_city_train_sum[at(rd.city_b)] += rd.length;
      opp_claimed_color_spaces[at(cidx)] += rd.length;
      if (tr && tr->memory().post_ticket_route[at(opp)][at(r)] != 0) {
        ++opp_post_ticket_route_cnt;
        opp_city_post_deg[at(rd.city_a)] += 1;
        opp_city_post_deg[at(rd.city_b)] += 1;
      }
    } else if (owner == me) {
      ++me_claimed_routes_cnt;
      me_deg[at(rd.city_a)] += 1;
      me_deg[at(rd.city_b)] += 1;
      me_claimed_color_spaces[at(cidx)] += rd.length;
    } else if (is_route_open(d, r)) {
      open_deg[at(rd.city_a)] += 1;
      open_deg[at(rd.city_b)] += 1;
      open_color_spaces[at(cidx)] += rd.length;
    }
  }

  int opp_loose_end_cnt = 0;
  for (int c = 0; c < kNumCities; ++c) {
    if (opp_deg[at(c)] == 1) ++opp_loose_end_cnt;
  }
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!is_route_open(d, r)) continue;
    const auto& rd = kRoutes[at(r)];
    if (opp_deg[at(rd.city_a)] == 1 || opp_deg[at(rd.city_b)] == 1) {
      const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
      opp_loose_color_len[at(cidx)] += rd.length;
    }
  }

  const auto opp_comps = player_components(d, opp);
  std::array<int, kNumCities> opp_comp_size{};
  int opp_num_components = 0;
  for (int c = 0; c < kNumCities; ++c) {
    if (opp_deg[at(c)] > 0) {
      const int cid = opp_comps[at(c)];
      if (cid >= 0 && cid < kNumCities) {
        if (opp_comp_size[at(cid)] == 0) ++opp_num_components;
        opp_comp_size[at(cid)] += 1;
      }
    }
  }

  // Exact card-counting hypergeometric expected opponent hand counts (respecting deck_supply_cap!).
  const TtrCardSupplySummary sup =
      compute_card_supply_summary(d, me, tr ? &tr->memory() : nullptr);
  int forced_extra_sum = 0;
  std::array<int, kNumCardTypes> flex_unknown{};
  int total_flex = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int forced = std::max(0, sup.unknown_cards[at(c)] - sup.effective_deck_cap[at(c)]);
    forced_extra_sum += forced;
    flex_unknown[at(c)] = sup.effective_deck_cap[at(c)];
    total_flex += flex_unknown[at(c)];
  }
  const int opp_flex_hand =
      std::max(0, static_cast<int>(d.hand_count[at(opp)]) - sup.known_opp_sum - forced_extra_sum);
  const float opp_unknown_share =
      (total_flex > 0)
          ? clampf(static_cast<float>(opp_flex_hand) / static_cast<float>(total_flex), 0.0f, 1.0f)
          : 0.0f;
  std::array<float, kNumCardTypes> expected_opp_cards{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    expected_opp_cards[at(c)] =
        static_cast<float>(sup.guaranteed_opp_cards[at(c)]) +
        opp_unknown_share * static_cast<float>(flex_unknown[at(c)]);
  }

  int opp_first_route = -1;
  int opp_first_city_a = -1, opp_first_city_b = -1;
  int opp_second_route = -1;
  int opp_second_city_a = -1, opp_second_city_b = -1;
  if (tr) {
    const auto& mem = tr->memory();
    if (mem.first_route[at(opp)] >= 0 && mem.first_route[at(opp)] < kNumRoutes) {
      opp_first_route = mem.first_route[at(opp)];
      opp_first_city_a = kRoutes[at(opp_first_route)].city_a;
      opp_first_city_b = kRoutes[at(opp_first_route)].city_b;
    }
    if (mem.second_route[at(opp)] >= 0 && mem.second_route[at(opp)] < kNumRoutes) {
      opp_second_route = mem.second_route[at(opp)];
      opp_second_city_a = kRoutes[at(opp_second_route)].city_a;
      opp_second_city_b = kRoutes[at(opp_second_route)].city_b;
    }
  }

  // All-pairs shortest distances for opponent: blocked-aware (`opp_dists`), intent (`opp_intent`),
  // and pre-post-ticket intent (`opp_pre_post_intent` when opponent claimed post-ticket routes).
  std::array<std::array<int, kNumCities>, kNumCities> opp_dists{};
  std::array<std::array<int, kNumCities>, kNumCities> opp_intent{};
  for (int c = 0; c < kNumCities; ++c) {
    opp_dists[at(c)] = shortest_dists_from(d, opp, c);
    opp_intent[at(c)] = opp_intent_dists_from(d, opp, c);
  }
  std::array<std::array<int, kNumCities>, kNumCities> opp_pre_post_intent{};
  if (tr && opp_post_ticket_route_cnt > 0) {
    const auto& post_routes = tr->memory().post_ticket_route[at(opp)];
    for (int c = 0; c < kNumCities; ++c) {
      opp_pre_post_intent[at(c)] = opp_pre_post_intent_dists_from(d, opp, post_routes, c);
    }
  } else {
    opp_pre_post_intent = opp_intent;
  }

  const auto unavail = compute_unavailable_for_opp(d, me);
  const auto& base_col = base_ticket_color_dist();
  int count_unavail = 0;
  int count_locked_opp = 0;
  std::array<int, kNumCities> city_unavail_ticket_cnt{};
  std::array<int, kNumCities> city_avail_ticket_cnt{};
  std::array<int, kNumCities> city_avail_ticket_pts{};

  // =========================================================================
  // Tokens 0..29: 30 Destination Ticket Card Tokens (dim 48 each)
  // =========================================================================
  for (int t = 0; t < kNumTickets; ++t) {
    const auto& td = kTickets[at(t)];
    const int ca = td.city_a;
    const int cb = td.city_b;
    const int ba = d.buried_above[at(me)][at(t)];
    if (unavail[at(t)]) {
      ++count_unavail;
      city_unavail_ticket_cnt[at(ca)] += 1;
      city_unavail_ticket_cnt[at(cb)] += 1;
    } else {
      city_avail_ticket_cnt[at(ca)] += 1;
      city_avail_ticket_cnt[at(cb)] += 1;
      city_avail_ticket_pts[at(ca)] += td.points;
      city_avail_ticket_pts[at(cb)] += td.points;
    }
    if (ba == -3) ++count_locked_opp;

    const int rem = opp_dists[at(ca)][at(cb)];
    const int intent_rem = opp_intent[at(ca)][at(cb)];
    const int pre_post_rem = opp_pre_post_intent[at(ca)][at(cb)];
    const int base_d = std::max(1, topo.base_dist[at(ca)][at(cb)]);
    const bool done = (rem == 0);
    const bool blocked_or_over = (rem >= 999 || rem > d.trains_left[at(opp)]);
    const int touches = (opp_deg[at(ca)] > 0 ? 1 : 0) + (opp_deg[at(cb)] > 0 ? 1 : 0);
    const int loose_touches = (opp_deg[at(ca)] == 1 ? 1 : 0) + (opp_deg[at(cb)] == 1 ? 1 : 0);
    const float progress =
        (rem >= 999) ? 0.0f
                     : clampf(1.0f - static_cast<float>(rem) / static_cast<float>(base_d), 0.0f, 1.0f);
    const float intent_progress =
        (intent_rem >= 999)
            ? 0.0f
            : clampf(1.0f - static_cast<float>(intent_rem) / static_cast<float>(base_d), 0.0f, 1.0f);
    const float pivot_reduction =
        (pre_post_rem < 999 && intent_rem < 999 && pre_post_rem > intent_rem)
            ? clampf(static_cast<float>(pre_post_rem - intent_rem) / static_cast<float>(base_d), 0.0f, 1.0f)
            : 0.0f;
    const float first_match =
        (opp_first_city_a >= 0 &&
         (ca == opp_first_city_a || ca == opp_first_city_b || cb == opp_first_city_a || cb == opp_first_city_b))
            ? 1.0f
            : 0.0f;
    const float second_match =
        (opp_second_city_a >= 0 &&
         (ca == opp_second_city_a || ca == opp_second_city_b || cb == opp_second_city_a || cb == opp_second_city_b))
            ? 1.0f
            : 0.0f;

    float first_on_shortest = 0.0f;
    if (opp_first_route >= 0 && intent_rem < 999) {
      const auto& rd = kRoutes[at(opp_first_route)];
      const int best_with = std::min(opp_intent[at(ca)][at(rd.city_a)] + opp_intent[at(cb)][at(rd.city_b)],
                                     opp_intent[at(ca)][at(rd.city_b)] + opp_intent[at(cb)][at(rd.city_a)]);
      if (best_with <= intent_rem) first_on_shortest = 1.0f;
    }
    float second_on_shortest = 0.0f;
    if (opp_second_route >= 0 && intent_rem < 999) {
      const auto& rd = kRoutes[at(opp_second_route)];
      const int best_with = std::min(opp_intent[at(ca)][at(rd.city_a)] + opp_intent[at(cb)][at(rd.city_b)],
                                     opp_intent[at(ca)][at(rd.city_b)] + opp_intent[at(cb)][at(rd.city_a)]);
      if (best_with <= intent_rem) second_on_shortest = 1.0f;
    }

    // Alignment between open colored routes on shortest paths of ticket t and opp's expected cards.
    float color_affinity = 0.0f;
    if (rem > 0 && rem < 999) {
      float match_num = 0.0f;
      float match_den = 0.0f;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        if (rd.color >= kNumColors) continue;
        const int best_with =
            std::min(opp_dists[at(ca)][at(rd.city_a)] + rd.length + opp_dists[at(cb)][at(rd.city_b)],
                     opp_dists[at(ca)][at(rd.city_b)] + rd.length + opp_dists[at(cb)][at(rd.city_a)]);
        if (best_with <= rem) {
          match_num += std::min(static_cast<float>(rd.length), expected_opp_cards[at(rd.color)]);
          match_den += static_cast<float>(rd.length);
        }
      }
      if (match_den > 1e-6f) {
        color_affinity = clampf(match_num / match_den, 0.0f, 1.0f);
      }
    }

    float passed_corridor_penalty = 0.0f;
    if (tr) {
      const auto& mem = tr->memory();
      float psum = 0.0f;
      float wsum = 0.0f;
      for (int c = 0; c < kNumColors; ++c) {
        const float w = base_col[at(t)][at(c)];
        if (w > 0.0f) {
          psum += w * static_cast<float>(mem.faceup_passed[at(opp)][at(c)]);
          wsum += w;
        }
      }
      if (wsum > 1e-6f) {
        passed_corridor_penalty = clampf((psum / wsum) / 6.0f, 0.0f, 1.5f);
      }
    }

    const float blocked_detour =
        (rem < 999 && intent_rem < 999)
            ? clampf(static_cast<float>(std::max(0, rem - intent_rem)) / 15.0f, 0.0f, 1.0f)
            : ((rem >= 999 && intent_rem < 999) ? 1.0f : 0.0f);

    float* f = tok(t);
    f[0] = kCities[at(ca)].x;
    f[1] = kCities[at(ca)].y;
    f[2] = kCities[at(cb)].x;
    f[3] = kCities[at(cb)].y;
    f[4] = 0.5f * (kCities[at(ca)].x + kCities[at(cb)].x);
    f[5] = 0.5f * (kCities[at(ca)].y + kCities[at(cb)].y);
    f[6] = static_cast<float>(td.points) / 22.0f;
    f[7] = static_cast<float>(base_d) / 25.0f;

    f[8] = unavail[at(t)] ? 1.0f : 0.0f;
    f[9] = (d.player_tickets[at(me)][at(t)] == 1) ? 1.0f : 0.0f;
    f[10] = (ba >= 0) ? 1.0f : 0.0f;
    f[11] = (ba >= 0) ? clampf(static_cast<float>(ba) / 25.0f, 0.0f, 1.0f) : 0.0f;
    f[12] = (ba == -3) ? 1.0f : 0.0f;
    f[13] = (ba == -4) ? 1.0f : 0.0f;

    f[14] = done ? 1.0f : 0.0f;
    f[15] = (rem >= 999) ? 1.0f : clampf(static_cast<float>(rem) / 25.0f, 0.0f, 1.0f);
    f[16] = blocked_or_over ? 1.0f : 0.0f;
    f[17] = progress;
    f[18] = (intent_rem == 0) ? 1.0f : 0.0f;
    f[19] = intent_progress;
    f[20] = pivot_reduction;
    f[21] = static_cast<float>(touches) * 0.5f;
    f[22] = static_cast<float>(loose_touches) * 0.5f;
    f[23] = (opp_deg[at(ca)] > 0 && opp_deg[at(cb)] > 0 && opp_comps[at(ca)] != opp_comps[at(cb)]) ? 1.0f : 0.0f;
    f[24] = 0.5f * ((me_deg[at(ca)] > 0 ? 1.0f : 0.0f) + (me_deg[at(cb)] > 0 ? 1.0f : 0.0f));

    f[25] = first_match;
    f[26] = second_match;
    f[27] = first_on_shortest;
    f[28] = second_on_shortest;
    if (tr) {
      const auto& mem = tr->memory();
      f[29] = (mem.last_claim_ply[at(opp)][at(ca)] >= 0)
                  ? clampf(1.0f - static_cast<float>(std::max(0, d.ply - mem.last_claim_ply[at(opp)][at(ca)])) / 40.0f,
                           0.0f, 1.0f)
                  : 0.0f;
      f[30] = (mem.last_claim_ply[at(opp)][at(cb)] >= 0)
                  ? clampf(1.0f - static_cast<float>(std::max(0, d.ply - mem.last_claim_ply[at(opp)][at(cb)])) / 40.0f,
                           0.0f, 1.0f)
                  : 0.0f;
      f[31] = (mem.first_mid_ticket_free_mask[at(opp)] & (1 << t)) ? 1.0f : 0.0f;
      f[32] = (mem.last_mid_ticket_free_mask[at(opp)] & (1 << t)) ? 1.0f : 0.0f;
    }
    f[33] = color_affinity;
    for (int c = 0; c <= kNumColors; ++c) {
      f[34 + c] = base_col[at(t)][at(c)];
    }
    f[43] = blocked_detour;
    f[44] = passed_corridor_penalty;
    f[45] = clampf(0.55f * progress + 0.20f * intent_progress + 0.10f * first_match + 0.15f * color_affinity,
                   0.0f, 1.2f);
    f[46] = (rem > 0 && rem <= d.trains_left[at(opp)] && rem <= 6) ? 1.0f : 0.0f;
    f[47] = (opp_city_post_deg[at(ca)] > 0 || opp_city_post_deg[at(cb)] > 0) ? 1.0f : 0.0f;
  }

  // =========================================================================
  // Token 30: Global Context Token
  // =========================================================================
  {
    float* g = tok(30);
    g[0] = static_cast<float>(d.trains_left[at(opp)]) / static_cast<float>(kInitialTrains);
    g[1] = static_cast<float>(d.trains_left[at(me)]) / static_cast<float>(kInitialTrains);
    g[2] = clampf(static_cast<float>(d.route_vp[at(opp)]) / 120.0f, 0.0f, 1.5f);
    g[3] = clampf(static_cast<float>(d.route_vp[at(me)]) / 120.0f, 0.0f, 1.5f);
    g[4] = clampf(static_cast<float>(d.ticket_count[at(opp)]) / 10.0f, 0.0f, 1.5f);
    g[5] = clampf(static_cast<float>(d.ticket_count[at(me)]) / 10.0f, 0.0f, 1.5f);
    g[6] = clampf(static_cast<float>(d.hand_count[at(opp)]) / 25.0f, 0.0f, 1.5f);
    g[7] = clampf(static_cast<float>(d.hand_count[at(me)]) / 25.0f, 0.0f, 1.5f);
    g[8] = static_cast<float>(d.ticket_deck_size) / static_cast<float>(kNumTickets);
    g[9] = static_cast<float>(d.train_deck_size) / static_cast<float>(kTrainDeckSize);
    g[10] = (d.first_player == opp) ? 1.0f : 0.0f;
    g[11] = (d.first_player == me) ? 1.0f : 0.0f;
    g[12] = (d.final_turns_left >= 0) ? 1.0f : 0.0f;
    g[13] = (d.final_turns_left >= 0) ? clampf(static_cast<float>(d.final_turns_left) / 2.0f, 0.0f, 1.0f) : 0.0f;
    g[14] = clampf(static_cast<float>(d.ply) / 160.0f, 0.0f, 1.5f);
    g[15] = static_cast<float>(compute_longest_path(d, opp)) / 45.0f;
    g[16] = static_cast<float>(compute_longest_path(d, me)) / 45.0f;
    g[17] = clampf(static_cast<float>(opp_num_components) / 5.0f, 0.0f, 1.5f);
    g[18] = clampf(static_cast<float>(opp_loose_end_cnt) / 8.0f, 0.0f, 1.5f);
    g[19] = clampf(static_cast<float>(sup.known_opp_sum) / 15.0f, 0.0f, 1.5f);
    g[20] = clampf(static_cast<float>(sup.total_unknown_cards) / 80.0f, 0.0f, 1.5f);
    g[21] = opp_unknown_share;
    g[22] = static_cast<float>(d.phase) / 4.0f;
    g[23] = (d.current_player == opp) ? 1.0f : 0.0f;
    g[24] = static_cast<float>(count_unavail) / static_cast<float>(kNumTickets);
    g[25] = clampf(static_cast<float>(count_locked_opp) / 6.0f, 0.0f, 1.0f);
    g[26] = clampf(static_cast<float>(opp_claimed_routes_cnt) / 25.0f, 0.0f, 1.5f);
    g[27] = clampf(static_cast<float>(me_claimed_routes_cnt) / 25.0f, 0.0f, 1.5f);
    if (tr) {
      const auto& mem = tr->memory();
      g[28] = clampf(static_cast<float>(mem.ticket_draws[at(opp)]) / 5.0f, 0.0f, 1.5f);
      g[29] = clampf(static_cast<float>(mem.ticket_draws[at(me)]) / 5.0f, 0.0f, 1.5f);
      g[30] = clampf(static_cast<float>(mem.blind_draws[at(opp)]) / 30.0f, 0.0f, 1.5f);
      g[31] = clampf(static_cast<float>(mem.hoard_draws[at(opp)]) / 12.0f, 0.0f, 1.5f);
      g[32] = (mem.init_tickets_kept[at(opp)] == 3) ? 1.0f : 0.0f;
      g[33] = clampf(static_cast<float>(mem.init_tickets_kept[at(opp)]) / 3.0f, 0.0f, 1.0f);
      g[34] = clampf(static_cast<float>(mem.mid_tickets_kept[at(opp)]) / 6.0f, 0.0f, 1.5f);
      g[35] = clampf(static_cast<float>(mem.mid_tickets_rejected[at(opp)]) / 6.0f, 0.0f, 1.5f);
      g[36] = clampf(static_cast<float>(mem.last_tickets_kept[at(opp)]) / 3.0f, 0.0f, 1.0f);
      g[37] = (mem.last_ticket_draw_trains[at(opp)] >= 0)
                  ? static_cast<float>(mem.last_ticket_draw_trains[at(opp)]) /
                        static_cast<float>(kInitialTrains)
                  : 0.0f;
      g[38] = clampf(static_cast<float>(opp_post_ticket_route_cnt) / 10.0f, 0.0f, 1.5f);
    }
    g[39] = static_cast<float>(d.discard_total()) / static_cast<float>(kTrainDeckSize);
    g[40] = static_cast<float>(d.face_up_total()) / static_cast<float>(kNumFaceUp);
  }

  // =========================================================================
  // Tokens 31..39: 9 Color Tokens (0..7 train colors, 8 = wild/gray)
  // =========================================================================
  for (int c = 0; c < kNumCardTypes; ++c) {
    float* cf = tok(31 + c);
    cf[c] = 1.0f;
    cf[9] = clampf(expected_opp_cards[at(c)] / 6.0f, 0.0f, 1.5f);
    cf[10] = clampf(static_cast<float>(sup.guaranteed_opp_cards[at(c)]) / 6.0f, 0.0f, 1.5f);
    cf[11] = clampf(static_cast<float>(sup.my_hand[at(c)]) / 6.0f, 0.0f, 1.5f);
    cf[12] = static_cast<float>(d.face_up_counts[at(c)]) / static_cast<float>(kNumFaceUp);
    cf[13] = clampf(static_cast<float>(d.discard_counts[at(c)]) / 12.0f, 0.0f, 1.5f);
    cf[14] = clampf(static_cast<float>(sup.effective_deck_cap[at(c)]) / 12.0f, 0.0f, 1.5f);
    const float loose_norm = (c < kNumColors)
                                 ? (static_cast<float>(opp_loose_color_len[at(c)]) / 12.0f)
                                 : (static_cast<float>(opp_loose_color_len[kNumColors]) / 18.0f);
    cf[15] = clampf(loose_norm, 0.0f, 1.5f);
    cf[16] = clampf(static_cast<float>(open_color_spaces[at(c)]) / 25.0f, 0.0f, 1.5f);
    cf[17] = clampf(static_cast<float>(opp_claimed_color_spaces[at(c)]) / 18.0f, 0.0f, 1.5f);
    cf[18] = clampf(static_cast<float>(me_claimed_color_spaces[at(c)]) / 18.0f, 0.0f, 1.5f);
    if (tr) {
      const auto& mem = tr->memory();
      cf[19] = clampf(static_cast<float>(mem.faceup_taken[at(opp)][at(c)]) / 8.0f, 0.0f, 1.5f);
      cf[20] = clampf(static_cast<float>(mem.faceup_passed[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
      cf[21] = clampf(static_cast<float>(mem.faceup_passed_weak[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
      cf[22] = clampf(static_cast<float>(mem.faceup_passed_strong[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
      cf[23] = clampf(static_cast<float>(mem.color_played[at(opp)][at(c)]) / 10.0f, 0.0f, 1.5f);
      if (c < kNumColors) {
        cf[24] = clampf(static_cast<float>(mem.gray_color_dumped[at(opp)][at(c)]) / 8.0f, 0.0f, 1.5f);
        cf[25] = mem.has_wild_exhaust[at(opp)][at(c)] ? 1.0f : 0.0f;
        cf[26] = mem.has_wild_exhaust[at(opp)][at(c)]
                     ? clampf(static_cast<float>(mem.draws_since_wild_exhaust[at(opp)][at(c)]) / 10.0f, 0.0f, 1.5f)
                     : 0.0f;
      } else {
        cf[25] = mem.has_gray_wild_cap[at(opp)] ? 1.0f : 0.0f;
        cf[26] = mem.has_gray_wild_cap[at(opp)]
                     ? clampf(static_cast<float>(mem.draws_since_gray_wild[at(opp)]) / 10.0f, 0.0f, 1.5f)
                     : 0.0f;
        cf[27] = mem.has_gray_wild_cap[at(opp)]
                     ? clampf(static_cast<float>(mem.gray_wild_max_col[at(opp)]) / 6.0f, 0.0f, 1.0f)
                     : 0.0f;
      }
    }
  }

  // =========================================================================
  // Tokens 40..75: 36 City Tokens
  // =========================================================================
  for (int u = 0; u < kNumCities; ++u) {
    float* uf = tok(40 + u);
    uf[0] = kCities[at(u)].x;
    uf[1] = kCities[at(u)].y;
    uf[2] = (opp_deg[at(u)] > 0) ? 1.0f : 0.0f;
    uf[3] = clampf(static_cast<float>(opp_deg[at(u)]) / 4.0f, 0.0f, 1.0f);
    uf[4] = (opp_deg[at(u)] == 1) ? 1.0f : 0.0f;
    uf[5] = (opp_deg[at(u)] >= 2) ? 1.0f : 0.0f;
    uf[6] = (me_deg[at(u)] > 0) ? 1.0f : 0.0f;
    uf[7] = clampf(static_cast<float>(me_deg[at(u)]) / 4.0f, 0.0f, 1.0f);
    uf[8] = static_cast<float>(topo.total_city_degree[at(u)]) / 8.0f;
    uf[9] = (topo.total_city_degree[at(u)] > 0)
                ? clampf(static_cast<float>(open_deg[at(u)]) /
                             static_cast<float>(topo.total_city_degree[at(u)]),
                         0.0f, 1.0f)
                : 0.0f;
    uf[10] = clampf(static_cast<float>(opp_city_train_sum[at(u)]) / 16.0f, 0.0f, 1.5f);
    uf[11] = clampf(static_cast<float>(opp_city_post_deg[at(u)]) / 3.0f, 0.0f, 1.0f);
    uf[12] = (u == opp_first_city_a || u == opp_first_city_b) ? 1.0f : 0.0f;
    uf[13] = (u == opp_second_city_a || u == opp_second_city_b) ? 1.0f : 0.0f;
    if (tr && tr->memory().last_claim_ply[at(opp)][at(u)] >= 0) {
      uf[14] = 1.0f;
      uf[15] = clampf(1.0f - static_cast<float>(std::max(0, d.ply - tr->memory().last_claim_ply[at(opp)][at(u)])) /
                                 40.0f,
                      0.0f, 1.0f);
    }
    uf[16] = clampf(static_cast<float>(city_unavail_ticket_cnt[at(u)]) / 6.0f, 0.0f, 1.0f);
    uf[17] = clampf(static_cast<float>(city_avail_ticket_cnt[at(u)]) / 6.0f, 0.0f, 1.0f);
    uf[18] = clampf(static_cast<float>(city_avail_ticket_pts[at(u)]) / 60.0f, 0.0f, 1.5f);
    const int cid = opp_comps[at(u)];
    if (opp_deg[at(u)] > 0 && cid >= 0 && cid < kNumCities) {
      uf[19] = clampf(static_cast<float>(opp_comp_size[at(cid)]) / 12.0f, 0.0f, 1.0f);
    }
    uf[20] = (open_deg[at(u)] == 0) ? 1.0f : 0.0f;
  }

  // =========================================================================
  // Tokens 76..79: 4 Permanent Opponent Milestone Tokens
  // =========================================================================
  for (int m = 0; m < 4; ++m) {
    tok(76 + m)[m] = 1.0f;
  }
  if (tr) {
    const auto& mem = tr->memory();
    auto fill_route_milestone = [&](float* mf, int r, int rply, int payc, int wilds, int isg) {
      if (r < 0 || r >= kNumRoutes) return;
      const auto& rd = kRoutes[at(r)];
      mf[4] = 1.0f;
      mf[5] = kCities[at(rd.city_a)].x;
      mf[6] = kCities[at(rd.city_a)].y;
      mf[7] = kCities[at(rd.city_b)].x;
      mf[8] = kCities[at(rd.city_b)].y;
      mf[9] = static_cast<float>(rd.length) / 6.0f;
      mf[10] = clampf(static_cast<float>(rply) / 160.0f, 0.0f, 1.5f);
      mf[11] = (isg != 0) ? 1.0f : 0.0f;
      mf[12] = clampf(static_cast<float>(wilds) / 6.0f, 0.0f, 1.0f);
      if (payc >= 0 && payc < kNumCardTypes) {
        mf[13 + payc] = 1.0f;
      }
      mf[22] = (opp_deg[at(rd.city_a)] == 1 || opp_deg[at(rd.city_b)] == 1) ? 1.0f : 0.0f;
      mf[23] = (rply >= 0)
                   ? clampf(1.0f - static_cast<float>(std::max(0, d.ply - rply)) / 60.0f, 0.0f, 1.0f)
                   : 0.0f;
    };
    fill_route_milestone(tok(76), mem.first_route[at(opp)], mem.first_route_ply[at(opp)],
                         mem.first_route_pay_col[at(opp)], mem.first_route_wilds[at(opp)],
                         mem.first_route_is_gray[at(opp)]);
    fill_route_milestone(tok(77), mem.second_route[at(opp)], mem.second_route_ply[at(opp)],
                         mem.second_route_pay_col[at(opp)], mem.second_route_wilds[at(opp)],
                         mem.second_route_is_gray[at(opp)]);

    auto fill_ticket_milestone = [&](float* mf, int tl, int mply, int kept, int dealt, int fmask) {
      if (dealt <= 0 && tl < 0) return;
      mf[4] = 1.0f;
      mf[5] = (tl >= 0) ? clampf(static_cast<float>(tl) / static_cast<float>(kInitialTrains), 0.0f, 1.0f) : 0.0f;
      mf[6] = (mply >= 0) ? clampf(static_cast<float>(mply) / 160.0f, 0.0f, 1.5f) : 0.0f;
      mf[7] = clampf(static_cast<float>(kept) / 3.0f, 0.0f, 1.0f);
      mf[8] = clampf(static_cast<float>(dealt) / 3.0f, 0.0f, 1.0f);
      mf[9] = (dealt > 0) ? clampf(static_cast<float>(kept) / static_cast<float>(dealt), 0.0f, 1.0f) : 0.0f;
      mf[10] = static_cast<float>(popcount30(fmask)) / static_cast<float>(kNumTickets);
      mf[11] = (mply >= 0)
                   ? clampf(1.0f - static_cast<float>(std::max(0, d.ply - mply)) / 60.0f, 0.0f, 1.0f)
                   : 0.0f;
    };
    fill_ticket_milestone(tok(78), mem.first_mid_ticket_draw_trains[at(opp)],
                          mem.first_mid_ticket_ply[at(opp)], mem.first_mid_ticket_kept[at(opp)],
                          mem.first_mid_ticket_dealt[at(opp)], mem.first_mid_ticket_free_mask[at(opp)]);
    fill_ticket_milestone(tok(79), mem.last_ticket_draw_trains[at(opp)],
                          mem.last_mid_ticket_ply[at(opp)], mem.last_mid_ticket_kept[at(opp)],
                          mem.last_mid_ticket_dealt[at(opp)], mem.last_mid_ticket_free_mask[at(opp)]);
  }

  // =========================================================================
  // Tokens 80..95: 16 Recent Opponent Action Events (most-recent-first)
  // =========================================================================
  if (tr) {
    const auto& mem = tr->memory();
    const int hist_len =
        std::min(kBeliefPlayerHistLen, std::max(0, static_cast<int>(mem.opp_history_len[at(opp)])));
    const auto& bucket = mem.opp_history[at(opp)];
    for (int e = 0; e < hist_len; ++e) {
      const auto& ev = bucket[at(hist_len - 1 - e)];
      float* ef = tok(80 + e);
      ef[0] = 1.0f;
      ef[1] = (ev.kind == 1) ? 1.0f : 0.0f;  // faceup_draw
      ef[2] = (ev.kind == 2) ? 1.0f : 0.0f;  // blind_draw
      ef[3] = (ev.kind == 3) ? 1.0f : 0.0f;  // route_claimed
      ef[4] = (ev.kind == 5) ? 1.0f : 0.0f;  // tickets_kept
      ef[5] = clampf(static_cast<float>(ev.ply) / 160.0f, 0.0f, 1.5f);
      ef[6] = clampf(1.0f - static_cast<float>(std::max(0, d.ply - static_cast<int>(ev.ply))) / 60.0f,
                     0.0f, 1.0f);
      ef[7] = static_cast<float>(e) / 15.0f;
      if (ev.kind == 1 || ev.kind == 2) {
        if (ev.kind == 1 && ev.color >= 0 && ev.color < kNumCardTypes) {
          ef[8 + ev.color] = 1.0f;
        }
        for (int c = 0; c < kNumCardTypes; ++c) {
          if (ev.mask & (1 << c)) ef[17 + c] = 1.0f;
        }
        ef[26] = static_cast<float>(popcount9(ev.mask)) / static_cast<float>(kNumFaceUp);
      } else if (ev.kind == 3 && ev.route >= 0 && ev.route < kNumRoutes) {
        const auto& rd = kRoutes[at(ev.route)];
        if (ev.color >= 0 && ev.color < kNumCardTypes) {
          ef[8 + ev.color] = 1.0f;
        }
        ef[27] = kCities[at(rd.city_a)].x;
        ef[28] = kCities[at(rd.city_a)].y;
        ef[29] = kCities[at(rd.city_b)].x;
        ef[30] = kCities[at(rd.city_b)].y;
        ef[31] = 0.5f * (kCities[at(rd.city_a)].x + kCities[at(rd.city_b)].x);
        ef[32] = 0.5f * (kCities[at(rd.city_a)].y + kCities[at(rd.city_b)].y);
        ef[33] = static_cast<float>(rd.length) / 6.0f;
        ef[34] = clampf(static_cast<float>(ev.wilds_spent) / 6.0f, 0.0f, 1.0f);
        ef[35] = (ev.is_gray != 0) ? 1.0f : 0.0f;
        ef[36] = (mem.post_ticket_route[at(opp)][at(ev.route)] != 0) ? 1.0f : 0.0f;
      } else if (ev.kind == 5) {
        ef[37] = clampf(static_cast<float>(ev.color) / 3.0f, 0.0f, 1.0f);  // kept
        ef[38] = clampf(static_cast<float>(ev.aux) / 3.0f, 0.0f, 1.0f);    // dealt
        ef[39] = (ev.aux > 0) ? clampf(static_cast<float>(ev.color) / static_cast<float>(ev.aux), 0.0f, 1.0f)
                              : 0.0f;
        ef[40] = clampf(static_cast<float>(ev.mask) / static_cast<float>(kInitialTrains), 0.0f, 1.5f);
      }
    }
  }
}

void TicketToRideBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                               std::vector<std::vector<int>>* out_hand_counts,
                                               std::vector<int>* out_remaining,
                                               std::vector<int>* out_alive) const {
  const auto& d = checked_cast<TicketToRideState>(truth_state).data;
  const int opp = 1 - observer;
  const auto unavail = compute_unavailable_for_opp(d, observer);

  out_hand_counts->assign(1, std::vector<int>(kNumTickets, 0));
  out_remaining->assign(kNumTickets, 0);
  out_alive->assign(1, 0);

  if (d.terminal || d.ticket_count[at(opp)] <= 0) return;

  int held = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(observer)][at(t)] == -3) {
      if (d.player_tickets[at(opp)][at(t)] != 1) {
        throw std::logic_error("tickettoride belief label: -3 ticket not in opp hand");
      }
      continue;
    }
    const int in_pool = unavail[at(t)] ? 0 : 1;
    (*out_remaining)[at(t)] = in_pool;
    if (d.player_tickets[at(opp)][at(t)] == 1) {
      if (!in_pool) {
        throw std::logic_error("tickettoride belief label: opp holds ticket marked unavailable");
      }
      (*out_hand_counts)[0][at(t)] = 1;
      ++held;
    }
  }
  (*out_alive)[0] = (held > 0) ? 1 : 0;
}

}  // namespace board_ai::tickettoride
