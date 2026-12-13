#include "ttr_encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>

#include "ttr_belief.h"
#include "ttr_rules.h"
#include "ttr_state.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

// Estimate minimum turns for player p to drop trains_left[p] <= 2 given public trains_left & hand_count.
int estimate_min_turns_to_end(const TicketToRideData& d, int p) {
  const int need_drop = static_cast<int>(d.trains_left[at(p)]) - kEndTriggerTrains;
  if (need_drop <= 0) return 0;
  // Best case: claim up to 6 trains per claim turn, spending 1 card per train, drawing 2 cards/turn.
  const int claim_turns = (need_drop + 5) / 6;
  const int card_deficit = std::max(0, need_drop - static_cast<int>(d.hand_count[at(p)]));
  const int draw_turns = (card_deficit + 1) / 2;
  return claim_turns + draw_turns;
}

struct CoalescedPlan {
  int union_trains = 0;
  int open_segments = 0;
  int total_card_deficit = 0;
  bool any_impossible = false;
  std::array<std::int8_t, kNumRoutes> chosen_routes{};
};

// Coalesced Steiner-greedy union over a list of tickets (sorted longest baseline first so shorter
// tickets share the main trunk instead of double-counting parallel routes or twin double-tracks).
CoalescedPlan evaluate_coalesced_tickets(const TicketToRideData& d, int me,
                                         const std::vector<int>& ticket_ids) {
  CoalescedPlan out{};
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
        int cost = -1;
        if (d.route_owner[at(r)] == me || out.chosen_routes[at(r)]) {
          cost = 0;
        } else if (is_route_open(d, r)) {
          // Primary weight: marginal trains (x16); secondary tie-break: card deficit (0..6)!
          cost = kRoutes[at(r)].length * 16 + min_card_deficit(d, me, r);
        }
        if (cost < 0) continue;
        const auto& rd = kRoutes[at(r)];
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
      if (r >= 0 && d.route_owner[at(r)] != me && !out.chosen_routes[at(r)]) {
        out.chosen_routes[at(r)] = 1;
        out.union_trains += kRoutes[at(r)].length;
        out.open_segments += 1;
        out.total_card_deficit += min_card_deficit(d, me, r);
      }
      cur = prev_c[at(cur)];
    }
  }
  return out;
}

}  // namespace

TicketToRideTokenEncoder::TicketToRideTokenEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = false;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_pointer_heads = kNumPointerHeads;
  layout_.action_token.assign(at(kActionSpace), -1);
  layout_.action_head.assign(at(kActionSpace), -1);
  layout_.num_anchor_ids = kNumAnchors;
  layout_.anchor_action.assign(at(kNumAnchors * kNumPointerHeads), -1);
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  // ~142 tokens -> full dense self-attention + soft RelationBias (no Route<->Route blind spot!).
  layout_.graph_sparse_mask = false;
  layout_.global_token_types = 0;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  // Global anchor (0): Blind, DrawTickets, Pass, KeepMask 1..7
  bind(kAnchorGlobal, 0, kActDrawBlind);
  bind(kAnchorGlobal, 1, kActDrawTickets);
  bind(kAnchorGlobal, 2, kActPass);
  for (int m = 1; m <= 7; ++m) {
    bind(kAnchorGlobal, 2 + m, make_keep_mask_action(m));
  }

  // Color anchors (1..9): DrawFaceUp c + Pay(c, w) / PayAllWild
  for (int c = 0; c < kNumColors; ++c) {
    bind(kAnchorColorBase + c, 0, kActDrawFaceUpBase + c);
    for (int w = 0; w < kMaxRouteLen; ++w) {
      bind(kAnchorColorBase + c, 1 + w, make_pay_action(c, w));
    }
  }
  bind(kAnchorColorBase + kColorWild, 0, kActDrawFaceUpBase + kColorWild);
  bind(kAnchorColorBase + kColorWild, 1, kActPayAllWild);

  // Route anchors (10..99): ClaimRoute r
  for (int r = 0; r < kNumRoutes; ++r) {
    bind(kAnchorRouteBase + r, 0, kActClaimRouteBase + r);
  }
}

std::string TicketToRideTokenEncoder::layout_json() {
  return "{\"token_dim\":48,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":10,\"relation_key_column\":44,\"relation_link_column\":45,"
         "\"relation_link_count\":3,\"relation_max_id\":45,"
         "\"graph_sparse_mask\":false,\"global_token_types\":0,"
         "\"types\":[\"global\",\"player\",\"color\",\"ticket\",\"city\",\"route\"]}";
}

void TicketToRideTokenEncoder::encode_features(const IGameState& masked_state,
                                               int perspective_player,
                                               const IBeliefTracker* tracker,
                                               std::vector<float>* out) const {
  const auto& st = checked_cast<TicketToRideState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* tr = dynamic_cast<const TicketToRideBeliefTracker*>(tracker);
  const auto& topo = map_topology();

  out->clear();
  out->reserve(152 * kTokenDim);

  auto push_token = [&](int entity_id, int anchor_1based, int type_id, int rel_key, int link0,
                        int link1, int link2) -> float* {
    const std::size_t off = out->size();
    out->resize(off + kTokenDim, 0.0f);
    float* t = out->data() + off;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity_id);
    t[2] = static_cast<float>(anchor_1based);
    t[3] = static_cast<float>(type_id);
    t[kRelKeyCol] = static_cast<float>(rel_key);
    t[kRelLinkCol + 0] = static_cast<float>(link0);
    t[kRelLinkCol + 1] = static_cast<float>(link1);
    t[kRelLinkCol + 2] = static_cast<float>(link2);
    return t + kHeader;
  };

  // ---- 1. Exact Card Counting, Deck Exhaustion & Blind-Draw Probabilities ----
  std::array<int, kNumCardTypes> my_hand{};
  std::array<int, kNumCardTypes> unseen_cards{};
  std::array<int, kNumCardTypes> unknown_cards{};
  std::array<int, kNumCardTypes> guaranteed_opp_cards{};
  std::array<float, kNumCardTypes> expected_opp_cards{};
  std::array<float, kNumCardTypes> p_blind_deck{};
  std::array<float, kNumCardTypes> p_reshuffle_disc{};

  int total_unknown_cards = 0;
  int known_opp_sum = 0;
  const int disc_tot = d.discard_total();
  int avail_non_wild = 0;

  for (int c = 0; c < kNumCardTypes; ++c) {
    const int v = d.hand_counts[at(me)][at(c)];
    my_hand[at(c)] = (v >= 0) ? v : 0;
    const int fu = d.face_up_counts[at(c)];
    const int dc = d.discard_counts[at(c)];
    unseen_cards[at(c)] = std::max(0, kTotalCardsPerType[at(c)] - my_hand[at(c)] - fu - dc);
    const int known_opp = tr ? static_cast<int>(tr->memory().min_known_hand[at(opp)][at(c)]) : 0;
    unknown_cards[at(c)] = std::max(0, unseen_cards[at(c)] - known_opp);
    total_unknown_cards += unknown_cards[at(c)];
    known_opp_sum += known_opp;
    guaranteed_opp_cards[at(c)] =
        known_opp + std::max(0, unknown_cards[at(c)] - static_cast<int>(d.train_deck_size));
    if (c < kNumColors) {
      avail_non_wild += fu + dc + unknown_cards[at(c)];
    }
  }
  const int opp_unknown_hand = std::max(0, static_cast<int>(d.hand_count[at(opp)]) - known_opp_sum);
  const float opp_unknown_share =
      (total_unknown_cards > 0)
          ? clampf(static_cast<float>(opp_unknown_hand) / static_cast<float>(total_unknown_cards),
                   0.0f, 1.0f)
          : 0.0f;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int known_opp = tr ? static_cast<int>(tr->memory().min_known_hand[at(opp)][at(c)]) : 0;
    expected_opp_cards[at(c)] =
        static_cast<float>(known_opp) + opp_unknown_share * static_cast<float>(unknown_cards[at(c)]);
    p_reshuffle_disc[at(c)] =
        (disc_tot > 0) ? (static_cast<float>(d.discard_counts[at(c)]) / static_cast<float>(disc_tot))
                       : 0.0f;
    if (d.train_deck_size > 0 && total_unknown_cards > 0) {
      p_blind_deck[at(c)] =
          static_cast<float>(unknown_cards[at(c)]) / static_cast<float>(total_unknown_cards);
    } else {
      p_blind_deck[at(c)] = p_reshuffle_disc[at(c)];
    }
  }
  const float p_three_wild_wipe =
      (d.face_up_counts[kColorWild] == 2 && avail_non_wild >= 3 &&
       (d.train_deck_size > 0 || disc_tot > 0))
          ? p_blind_deck[kColorWild]
          : 0.0f;

  // ---- 2. Board Topology, Degrees, Components & Longest Continuous Paths ----
  std::array<int, kNumPlayers> longest_path{compute_longest_path(d, 0), compute_longest_path(d, 1)};
  std::array<int, kNumPlayers> claimed_routes{0, 0};
  std::array<int, kNumCities> my_deg{}, opp_deg{}, open_deg{};
  std::array<int, kNumColors + 1> open_color_spaces{};

  for (int r = 0; r < kNumRoutes; ++r) {
    const auto& rd = kRoutes[at(r)];
    const int ow = d.route_owner[at(r)];
    if (ow == me) {
      claimed_routes[at(me)] += 1;
      my_deg[at(rd.city_a)] += 1;
      my_deg[at(rd.city_b)] += 1;
    } else if (ow == opp) {
      claimed_routes[at(opp)] += 1;
      opp_deg[at(rd.city_a)] += 1;
      opp_deg[at(rd.city_b)] += 1;
    } else if (is_route_open(d, r)) {
      open_deg[at(rd.city_a)] += 1;
      open_deg[at(rd.city_b)] += 1;
      const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
      open_color_spaces[at(cidx)] += rd.length;
    }
  }
  const auto my_comps = player_components(d, me);
  const auto opp_comps = player_components(d, opp);

  auto count_components_and_tips = [&](const std::array<int, kNumCities>& deg,
                                       const std::array<int, kNumCities>& comps,
                                       int* out_comps, int* out_tips) {
    std::array<bool, kNumCities> seen_c{};
    int nc = 0, tips = 0;
    for (int c = 0; c < kNumCities; ++c) {
      if (deg[at(c)] > 0) {
        if (!seen_c[at(comps[at(c)])]) {
          seen_c[at(comps[at(c)])] = true;
          ++nc;
        }
        if (deg[at(c)] == 1) ++tips;
      }
    }
    *out_comps = nc;
    *out_tips = tips;
  };
  std::array<int, kNumPlayers> num_components{}, loose_end_cnt{};
  count_components_and_tips(my_deg, my_comps, &num_components[at(me)], &loose_end_cnt[at(me)]);
  count_components_and_tips(opp_deg, opp_comps, &num_components[at(opp)], &loose_end_cnt[at(opp)]);

  std::array<int, kNumCities> opp_recent_city{};
  int opp_first_city_a = -1, opp_first_city_b = -1;
  if (tr) {
    const auto& mem = tr->memory();
    if (mem.first_route[at(opp)] >= 0 && mem.first_route[at(opp)] < kNumRoutes) {
      opp_first_city_a = kRoutes[at(mem.first_route[at(opp)])].city_a;
      opp_first_city_b = kRoutes[at(mem.first_route[at(opp)])].city_b;
    }
    int seen_ev = 0;
    for (int i = static_cast<int>(mem.history.size()) - 1; i >= 0 && seen_ev < 12; --i) {
      const auto& ev = mem.history[at(i)];
      if (ev.actor != opp) continue;
      ++seen_ev;
      if (ev.kind == 3 && ev.route >= 0 && ev.route < kNumRoutes) {
        opp_recent_city[at(kRoutes[at(ev.route)].city_a)] += 1;
        opp_recent_city[at(kRoutes[at(ev.route)].city_b)] += 1;
      }
    }
  }

  // Precompute all-pairs shortest distances for me & opp + turn-deficit distances for me.
  std::array<std::array<int, kNumCities>, kNumCities> me_dists{};
  std::array<std::array<int, kNumCities>, kNumCities> opp_dists{};
  std::array<std::array<int, kNumCities>, kNumCities> me_turn_dists{};
  for (int c = 0; c < kNumCities; ++c) {
    me_dists[at(c)] = shortest_dists_from(d, me, c);
    opp_dists[at(c)] = shortest_dists_from(d, opp, c);
    me_turn_dists[at(c)] = min_turn_deficit_dists_from(d, me, c);
  }

  // Exact remaining turns for `me` when endgame countdown has triggered.
  const int my_rem_turns =
      (d.final_turns_left < 0)
          ? 99
          : ((d.final_turns_left >= 2) ? 1 : ((st.current_player() == me) ? 1 : 0));
  const bool can_claim_this_turn =
      (d.phase == kPhaseMainTurn && st.current_player() == me) ||
      (d.phase == kPhaseChoosePayment && st.current_player() == me);

  // Helper: can `me` still complete an unfinished ticket (ca, cb) before final_turns_left expires?
  auto can_finish_in_final_countdown = [&](int ca, int cb) -> bool {
    if (me_dists[at(ca)][at(cb)] == 0) return true;
    if (me_dists[at(ca)][at(cb)] >= 999 || me_dists[at(ca)][at(cb)] > d.trains_left[at(me)]) {
      return false;
    }
    if (d.final_turns_left < 0) return true;
    if (my_rem_turns <= 0) return false;
    // my_rem_turns == 1: at most 1 route can be claimed on `me`'s single final turn!
    if (st.current_player() == me) {
      if (d.phase == kPhaseDrawSecond || d.phase == kPhaseKeepTickets) {
        return false;  // final turn already committed to drawing cards/tickets!
      }
      if (d.phase == kPhaseChoosePayment && d.pending_route >= 0) {
        const auto& prd = kRoutes[at(d.pending_route)];
        return (my_comps[at(ca)] == my_comps[at(prd.city_a)] &&
                my_comps[at(cb)] == my_comps[at(prd.city_b)]) ||
               (my_comps[at(ca)] == my_comps[at(prd.city_b)] &&
                my_comps[at(cb)] == my_comps[at(prd.city_a)]);
      }
      // kPhaseMainTurn on final turn: must bridge my_comps[ca] and my_comps[cb] in 1 affordable route!
      for (int r = 0; r < kNumRoutes; ++r) {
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
    // Opponent is currently acting with final_turns_left == 2; `me` gets 1 turn next (either claim 1
    // currently-affordable route, so check if 1 open route bridges my_comps[ca] & my_comps[cb]).
    for (int r = 0; r < kNumRoutes; ++r) {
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
  };

  // ---- 3. Analyze Own Held + Offered Tickets (Symmetric All-Shortest Slack & Coalesced Union) ----
  struct MyTicketInfo {
    int tid = -1;
    bool is_offered = false;
    int offered_slot = -1;
    int rem_trains = 0;
    int turn_units = 0;
    int max_cut_delta = 0;
    bool completed = false;
    bool impossible = false;
    bool finishable = false;
    std::array<std::int8_t, kNumRoutes> opt_routes{};
  };
  std::vector<MyTicketInfo> my_tickets;
  my_tickets.reserve(16);
  std::vector<int> held_unfinished_ids;
  held_unfinished_ids.reserve(12);

  int my_completed_cnt = 0;
  int my_completed_vp = 0;
  int my_uncompleted_vp = 0;
  int my_feasible_unfinished_vp = 0;
  int my_unfeasible_vp = 0;
  int my_unfinished_cnt = 0;

  std::array<int, kNumRoutes> route_on_held_path{};
  std::array<int, kNumRoutes> route_near_held_path{};
  std::array<int, kNumRoutes> route_on_card_opt_path{};
  std::array<int, kNumRoutes> route_on_offered_path{};
  std::array<int, kNumRoutes> route_bottleneck_delta{};
  std::array<int, kNumCities> city_held_endpoint{};
  std::array<int, kNumCities> city_offered_endpoint{};
  std::array<int, kNumCities> city_on_held_path{};
  std::array<float, kNumColors + 1> my_plan_color_need{};

  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    const auto& td = kTickets[at(t)];
    MyTicketInfo info;
    info.tid = t;
    info.rem_trains = me_dists[at(td.city_a)][at(td.city_b)];
    info.turn_units = me_turn_dists[at(td.city_a)][at(td.city_b)];
    info.completed = (info.rem_trains == 0);
    info.impossible = (info.rem_trains >= 999);
    info.finishable = can_finish_in_final_countdown(td.city_a, td.city_b);

    if (info.completed) {
      ++my_completed_cnt;
      my_completed_vp += td.points;
    } else {
      ++my_unfinished_cnt;
      my_uncompleted_vp += td.points;
      if (info.finishable) {
        my_feasible_unfinished_vp += td.points;
        held_unfinished_ids.push_back(t);
      } else {
        my_unfeasible_vp += td.points;
      }
      city_held_endpoint[at(td.city_a)] += 1;
      city_held_endpoint[at(td.city_b)] += 1;

      if (!info.impossible) {
        for (int r = 0; r < kNumRoutes; ++r) {
          if (!is_route_open(d, r)) continue;
          const auto& rd = kRoutes[at(r)];
          const int best_with =
              std::min(me_dists[at(td.city_a)][at(rd.city_a)] + rd.length + me_dists[at(td.city_b)][at(rd.city_b)],
                       me_dists[at(td.city_a)][at(rd.city_b)] + rd.length + me_dists[at(td.city_b)][at(rd.city_a)]);
          const int slack = best_with - info.rem_trains;
          if (slack <= 0) {
            info.opt_routes[at(r)] = 1;
            route_on_held_path[at(r)] += 1;
            city_on_held_path[at(rd.city_a)] += 1;
            city_on_held_path[at(rd.city_b)] += 1;

            // Symmetric corridor cut detour (forbids both r and its 2p twin!).
            const int alt = shortest_dists_from(d, me, td.city_a, r)[at(td.city_b)];
            const int delta = (alt >= 999) ? 25 : std::max(0, alt - info.rem_trains);
            route_bottleneck_delta[at(r)] = std::max(route_bottleneck_delta[at(r)], delta);
            info.max_cut_delta = std::max(info.max_cut_delta, delta);

            // Card-aligned color demand (no arbitrary route-ID bias on colored double-tracks!).
            if (rd.color == kColorGray) {
              my_plan_color_need[kNumColors] += static_cast<float>(rd.length);
            } else if (rd.twin_route >= 0 && is_route_open(d, rd.twin_route)) {
              const int def_me = min_card_deficit(d, me, r);
              const int def_tw = min_card_deficit(d, me, rd.twin_route);
              const float share = (def_me < def_tw) ? 1.0f : ((def_me > def_tw) ? 0.0f : 0.5f);
              my_plan_color_need[at(rd.color)] += share * static_cast<float>(rd.length);
            } else {
              my_plan_color_need[at(rd.color)] += static_cast<float>(rd.length);
            }
          } else if (slack <= 2) {
            route_near_held_path[at(r)] += 1;
          }

          if (info.turn_units < 999 && d.trains_left[at(me)] >= rd.length) {
            const int tcost = 2 + min_card_deficit(d, me, r);
            const int tbest = std::min(
                me_turn_dists[at(td.city_a)][at(rd.city_a)] + tcost + me_turn_dists[at(td.city_b)][at(rd.city_b)],
                me_turn_dists[at(td.city_a)][at(rd.city_b)] + tcost + me_turn_dists[at(td.city_b)][at(rd.city_a)]);
            if (tbest <= info.turn_units) {
              route_on_card_opt_path[at(r)] = 1;
            }
          }
        }
      }
    }
    my_tickets.push_back(info);
  }

  std::array<int, 3> offered_tids{-1, -1, -1};
  int offered_cnt = 0;
  for (int i = 0; i < 3; ++i) {
    const int tid = d.offered_tickets[at(me)][at(i)];
    if (tid < 0 || tid >= kNumTickets) continue;
    offered_tids[at(i)] = tid;
    ++offered_cnt;
    const auto& td = kTickets[at(tid)];
    MyTicketInfo info;
    info.tid = tid;
    info.is_offered = true;
    info.offered_slot = i;
    info.rem_trains = me_dists[at(td.city_a)][at(td.city_b)];
    info.turn_units = me_turn_dists[at(td.city_a)][at(td.city_b)];
    info.completed = (info.rem_trains == 0);
    info.impossible = (info.rem_trains >= 999);
    info.finishable = can_finish_in_final_countdown(td.city_a, td.city_b);
    city_offered_endpoint[at(td.city_a)] += 1;
    city_offered_endpoint[at(td.city_b)] += 1;
    if (!info.completed && !info.impossible) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        const int best_with =
            std::min(me_dists[at(td.city_a)][at(rd.city_a)] + rd.length + me_dists[at(td.city_b)][at(rd.city_b)],
                     me_dists[at(td.city_a)][at(rd.city_b)] + rd.length + me_dists[at(td.city_b)][at(rd.city_a)]);
        if (best_with <= info.rem_trains) {
          info.opt_routes[at(r)] = 1;
          route_on_offered_path[at(r)] += 1;
          const int alt = shortest_dists_from(d, me, td.city_a, r)[at(td.city_b)];
          const int delta = (alt >= 999) ? 25 : std::max(0, alt - info.rem_trains);
          info.max_cut_delta = std::max(info.max_cut_delta, delta);
        }
      }
    }
    my_tickets.push_back(info);
  }

  // Coalesced joint train demand & exact turn tempo for currently held unfinished tickets.
  const CoalescedPlan held_plan = evaluate_coalesced_tickets(d, me, held_unfinished_ids);
  const int union_held_trains = held_plan.union_trains;
  const int my_min_turns_to_finish =
      held_plan.open_segments + (held_plan.total_card_deficit + 1) / 2;
  const int my_min_turns_to_end = estimate_min_turns_to_end(d, me);
  const int opp_min_turns_to_end = estimate_min_turns_to_end(d, opp);

  // Direct KeepMask 1..7 subset valuation (aligned 1-to-1 with Global heads 3..9!).
  std::array<float, 7> keep_mask_scores{};
  if ((d.phase == kPhaseInitTickets || d.phase == kPhaseKeepTickets) && offered_cnt > 0) {
    const int min_keep = (d.phase == kPhaseInitTickets) ? kInitialTicketsMinKeep : 1;
    const int max_mask = (1 << offered_cnt) - 1;
    for (int mask = 1; mask <= max_mask; ++mask) {
      int kcnt = 0;
      int free_vp = 0;
      int active_vp = 0;
      int doomed_vp = 0;
      std::vector<int> comb_ids = held_unfinished_ids;
      for (int i = 0; i < offered_cnt; ++i) {
        if ((mask & (1 << i)) == 0) continue;
        const int tid = offered_tids[at(i)];
        if (tid < 0) continue;
        ++kcnt;
        const auto& td = kTickets[at(tid)];
        const int rem = me_dists[at(td.city_a)][at(td.city_b)];
        if (rem == 0) {
          free_vp += td.points;
        } else if (!can_finish_in_final_countdown(td.city_a, td.city_b)) {
          doomed_vp += td.points;
        } else {
          active_vp += td.points;
          comb_ids.push_back(tid);
        }
      }
      if (kcnt < min_keep) {
        keep_mask_scores[at(mask - 1)] = -1.5f;
        continue;
      }
      const CoalescedPlan cp = evaluate_coalesced_tickets(d, me, comb_ids);
      const int added_trains = std::max(0, cp.union_trains - union_held_trains);
      const int over_budget = std::max(0, cp.union_trains - static_cast<int>(d.trains_left[at(me)]));
      float val = static_cast<float>(free_vp) * 1.3f +
                  static_cast<float>(active_vp) - 0.80f * static_cast<float>(added_trains) -
                  1.5f * static_cast<float>(doomed_vp) -
                  2.5f * static_cast<float>(over_budget);
      if (cp.any_impossible) val -= 25.0f;
      keep_mask_scores[at(mask - 1)] = clampf(val / 35.0f, -1.5f, 1.5f);
    }
  }

  // ---- 4. FIFO-Aware Opponent Unrealized Ticket VP & Symmetric Corridor Blocking ----
  const auto unavail_for_opp = compute_unavailable_for_opp(d, me);
  std::array<float, kNumRoutes> opp_block_score{};
  std::array<int, kNumCities> unseen_ticket_endpoint_cnt{};
  float opp_w_sum = 0.0f;
  float opp_w_pos_vp = 0.0f;
  float opp_w_neg_vp = 0.0f;
  float opp_w_done_cnt = 0.0f;

  for (int t = 0; t < kNumTickets; ++t) {
    if (unavail_for_opp[at(t)]) continue;
    const auto& td = kTickets[at(t)];
    unseen_ticket_endpoint_cnt[at(td.city_a)] += 1;
    unseen_ticket_endpoint_cnt[at(td.city_b)] += 1;

    const int opp_rem = opp_dists[at(td.city_a)][at(td.city_b)];
    const int base_d = std::max(1, topo.base_dist[at(td.city_a)][at(td.city_b)]);
    const int touches =
        (opp_deg[at(td.city_a)] > 0 ? 1 : 0) + (opp_deg[at(td.city_b)] > 0 ? 1 : 0);
    const int loose_touches =
        (opp_deg[at(td.city_a)] == 1 ? 1 : 0) + (opp_deg[at(td.city_b)] == 1 ? 1 : 0);
    const float progress =
        (opp_rem >= 999)
            ? 0.0f
            : clampf(1.0f - static_cast<float>(opp_rem) / static_cast<float>(base_d), 0.0f, 1.0f);
    float w = 0.12f;
    if (opp_rem == 0) {
      w = 3.2f + 0.08f * static_cast<float>(td.points);
    } else if (opp_rem <= d.trains_left[at(opp)]) {
      // Loose ends (deg == 1) are much stronger destination cues than interior cities (deg >= 2)!
      w = 0.20f + 2.4f * progress + 0.35f * static_cast<float>(touches) +
          0.55f * static_cast<float>(loose_touches);
      if (opp_first_city_a >= 0 &&
          (td.city_a == opp_first_city_a || td.city_a == opp_first_city_b ||
           td.city_b == opp_first_city_a || td.city_b == opp_first_city_b)) {
        w += 0.55f;
      }
    } else {
      w = 0.08f;
    }
    opp_w_sum += w;
    if (opp_rem == 0) {
      opp_w_pos_vp += w * static_cast<float>(td.points);
      opp_w_done_cnt += w;
    } else if (opp_rem <= d.trains_left[at(opp)]) {
      const float p_done =
          (d.final_turns_left == 1 && st.current_player() == me)
              ? 0.0f
              : clampf(0.25f + 0.65f * progress, 0.15f, 0.90f);
      opp_w_pos_vp += w * p_done * static_cast<float>(td.points);
      opp_w_neg_vp += w * (1.0f - p_done) * static_cast<float>(td.points);
      opp_w_done_cnt += w * p_done;

      // Accumulate blocking detour value symmetrically across ALL shortest-path routes & twins!
      if (d.ticket_count[at(opp)] > 0 && (progress > 0.15f || touches > 0)) {
        for (int r = 0; r < kNumRoutes; ++r) {
          if (!is_route_open(d, r)) continue;
          const auto& rd = kRoutes[at(r)];
          const int best_with = std::min(
              opp_dists[at(td.city_a)][at(rd.city_a)] + rd.length + opp_dists[at(td.city_b)][at(rd.city_b)],
              opp_dists[at(td.city_a)][at(rd.city_b)] + rd.length + opp_dists[at(td.city_b)][at(rd.city_a)]);
          if (best_with > opp_rem) continue;
          const int alt = shortest_dists_from(d, opp, td.city_a, r)[at(td.city_b)];
          const int detour = (alt >= 999) ? 20 : std::min(20, std::max(0, alt - opp_rem));
          if (detour > 0) {
            opp_block_score[at(r)] += w * static_cast<float>(detour);
          }
        }
      }
    } else {
      opp_w_neg_vp += w * static_cast<float>(td.points);
    }
  }
  const float opp_scale =
      (opp_w_sum > 1e-6f && d.ticket_count[at(opp)] > 0)
          ? static_cast<float>(d.ticket_count[at(opp)]) / opp_w_sum
          : 0.0f;
  const float opp_expected_pos_vp = opp_w_pos_vp * opp_scale;
  const float opp_expected_neg_vp = opp_w_neg_vp * opp_scale;
  const float opp_expected_net_ticket_vp = opp_expected_pos_vp - opp_expected_neg_vp;
  const float opp_expected_done_cnt = opp_w_done_cnt * opp_scale;
  const float opp_expected_unfin_cnt =
      std::max(0.0f, static_cast<float>(d.ticket_count[at(opp)]) - opp_expected_done_cnt);
  for (int r = 0; r < kNumRoutes; ++r) {
    opp_block_score[at(r)] *= opp_scale;
  }

  // Realistic joint-budget-capped unrealized VP + exact Stand-Pat immediate final VP!
  const float my_longest_bonus =
      (longest_path[at(me)] >= longest_path[at(opp)] && longest_path[at(me)] > 0) ? 10.0f : 0.0f;
  const float opp_longest_bonus =
      (longest_path[at(opp)] >= longest_path[at(me)] && longest_path[at(opp)] > 0) ? 10.0f : 0.0f;

  float joint_budget_ratio = 1.0f;
  if (union_held_trains > d.trains_left[at(me)] && union_held_trains > 0) {
    joint_budget_ratio =
        clampf(static_cast<float>(d.trains_left[at(me)]) / static_cast<float>(union_held_trains),
               0.0f, 1.0f);
  }
  const float eff_feasible_vp = joint_budget_ratio * static_cast<float>(my_feasible_unfinished_vp);
  const float eff_overbudget_pen =
      (1.0f - joint_budget_ratio) * static_cast<float>(my_feasible_unfinished_vp) +
      static_cast<float>(my_unfeasible_vp);

  const float my_stand_pat_vp = static_cast<float>(d.route_vp[at(me)]) + my_longest_bonus +
                                static_cast<float>(my_completed_vp - my_uncompleted_vp);
  const float my_projected_vp = static_cast<float>(d.route_vp[at(me)]) + my_longest_bonus +
                                static_cast<float>(my_completed_vp) + 0.55f * eff_feasible_vp -
                                eff_overbudget_pen;
  const float opp_projected_vp = static_cast<float>(d.route_vp[at(opp)]) + opp_longest_bonus +
                                 opp_expected_net_ticket_vp;

  // Exact longest-path increment Δ for BOTH `me` and `opp` (longest-trail extension & denial!).
  std::array<int, kNumRoutes> my_longest_delta{};
  std::array<int, kNumRoutes> opp_longest_delta{};
  {
    TicketToRideData d_tmp = d;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!is_route_open(d, r)) continue;
      const auto& rd = kRoutes[at(r)];
      if (d.trains_left[at(me)] >= rd.length) {
        if (claimed_routes[at(me)] == 0) {
          my_longest_delta[at(r)] = rd.length;
        } else if (my_deg[at(rd.city_a)] > 0 || my_deg[at(rd.city_b)] > 0) {
          d_tmp.route_owner[at(r)] = static_cast<std::int8_t>(me);
          const int next_lp = compute_longest_path(d_tmp, me);
          d_tmp.route_owner[at(r)] = -1;
          my_longest_delta[at(r)] = std::max(0, next_lp - longest_path[at(me)]);
        } else if (rd.length > longest_path[at(me)]) {
          my_longest_delta[at(r)] = rd.length - longest_path[at(me)];
        }
      }
      if (d.trains_left[at(opp)] >= rd.length) {
        if (claimed_routes[at(opp)] == 0) {
          opp_longest_delta[at(r)] = rd.length;
        } else if (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) {
          d_tmp.route_owner[at(r)] = static_cast<std::int8_t>(opp);
          const int next_lp = compute_longest_path(d_tmp, opp);
          d_tmp.route_owner[at(r)] = -1;
          opp_longest_delta[at(r)] = std::max(0, next_lp - longest_path[at(opp)]);
        } else if (rd.length > longest_path[at(opp)]) {
          opp_longest_delta[at(r)] = rd.length - longest_path[at(opp)];
        }
      }
    }
  }

  (void)can_claim_this_turn;

  int my_buried_cnt = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(me)][at(t)] >= 0) ++my_buried_cnt;
  }

  // ---- Token 0: Global Token (1 token, Anchor 1) ----
  {
    float* f = push_token(kEntGlobal, 1 + kAnchorGlobal, kTypeGlobal, 0, 0, 0, 0);
    if (d.phase >= 0 && d.phase <= 4) f[d.phase] = 1.0f;
    f[5] = (st.current_player() == me) ? 1.0f : 0.0f;
    f[6] = p_three_wild_wipe;  // Exact 3-locomotive market-wipe risk on face-up non-wild draw!
    f[7] = (d.first_player == me) ? 1.0f : 0.0f;
    f[8] = (d.first_player == opp) ? 1.0f : 0.0f;
    f[9] = (d.final_turns_left > 0) ? 1.0f : 0.0f;
    f[10] = (d.final_turns_left > 0) ? static_cast<float>(d.final_turns_left) / 2.0f : 0.0f;
    f[11] = static_cast<float>(d.train_deck_size) / static_cast<float>(kTrainDeckSize);
    f[12] = static_cast<float>(disc_tot) / static_cast<float>(kTrainDeckSize);
    f[13] = static_cast<float>(d.ticket_deck_size) / static_cast<float>(kNumTickets);
    f[14] = static_cast<float>(d.face_up_total()) / static_cast<float>(kNumFaceUp);
    f[15] = static_cast<float>(d.face_up_counts[kColorWild]) / 2.0f;
    f[16] = clampf(static_cast<float>(d.ply) / 160.0f, 0.0f, 1.5f);
    f[17] = static_cast<float>(d.pending_ticket_count) / 3.0f;
    if (d.pending_route >= 0 && d.pending_route < kNumRoutes) {
      const auto& prd = kRoutes[at(d.pending_route)];
      f[18] = 1.0f;
      f[19] = static_cast<float>(prd.length) / 6.0f;
      f[20] = (prd.color == kColorGray) ? 1.0f : 0.0f;
    }
    f[21] = clampf(static_cast<float>(d.trains_left[at(me)] - d.trains_left[at(opp)]) / 45.0f,
                   -1.0f, 1.0f);
    f[22] = clampf(static_cast<float>(d.route_vp[at(me)] - d.route_vp[at(opp)]) / 80.0f,
                   -1.0f, 1.0f);
    f[23] = clampf(static_cast<float>(d.hand_count[at(me)] - d.hand_count[at(opp)]) / 20.0f,
                   -1.0f, 1.0f);
    f[24] = clampf(static_cast<float>(longest_path[at(me)] - longest_path[at(opp)]) / 30.0f,
                   -1.0f, 1.0f);
    f[25] = clampf((my_stand_pat_vp - opp_projected_vp) / 80.0f, -1.5f, 1.5f);
    f[26] = (my_unfinished_cnt == 0 && d.phase != kPhaseInitTickets) ? 1.0f : 0.0f;
    f[27] = static_cast<float>(std::min(d.trains_left[0], d.trains_left[1])) /
            static_cast<float>(kInitialTrains);
    f[28] = clampf(static_cast<float>(opp_min_turns_to_end - my_min_turns_to_finish) / 10.0f,
                   -1.5f, 1.5f);
    f[29] = (d.ticket_deck_size > 0) ? 1.0f : 0.0f;
    f[30] = clampf((my_projected_vp - opp_projected_vp) / 80.0f, -1.5f, 1.5f);
    f[31] = clampf(static_cast<float>(union_held_trains) / 45.0f, 0.0f, 1.5f);
    f[32] = clampf(static_cast<float>(d.trains_left[at(me)] - union_held_trains) / 45.0f,
                   -1.0f, 1.0f);
    // f[33..39]: 1-to-1 KeepMask 1..7 coalesced subset scores (aligns with Global heads 3..9!).
    for (int m = 0; m < 7; ++m) {
      f[33 + m] = keep_mask_scores[at(m)];
    }
  }

  // ---- Token 1: Player Tokens (2 tokens: self then opp, 100% column-symmetric!) ----
  for (int rel = 0; rel < kNumPlayers; ++rel) {
    const int p = (rel == 0) ? me : opp;
    float* f = push_token(rel == 0 ? kEntSelf : kEntOpp, 0, kTypePlayer, 0, 0, 0, 0);
    f[0] = (rel == 0) ? 1.0f : 0.0f;
    f[1] = (st.current_player() == p) ? 1.0f : 0.0f;
    f[2] = (d.first_player == p) ? 1.0f : 0.0f;
    f[3] = static_cast<float>(d.trains_left[at(p)]) / static_cast<float>(kInitialTrains);
    f[4] = (d.trains_left[at(p)] <= 6) ? 1.0f : 0.0f;
    f[5] = (d.trains_left[at(p)] <= 15) ? 1.0f : 0.0f;  // BGG 15-train endgame shift rule!
    f[6] = clampf(static_cast<float>(d.route_vp[at(p)]) / 120.0f, 0.0f, 1.5f);
    f[7] = clampf(static_cast<float>(d.hand_count[at(p)]) / 25.0f, 0.0f, 1.5f);
    f[8] = clampf(static_cast<float>(d.ticket_count[at(p)]) / 10.0f, 0.0f, 1.5f);
    f[9] = clampf(static_cast<float>(claimed_routes[at(p)]) / 20.0f, 0.0f, 1.5f);
    f[10] = clampf(static_cast<float>(longest_path[at(p)]) / 45.0f, 0.0f, 1.0f);
    f[11] = (longest_path[at(p)] > longest_path[at(1 - p)]) ? 1.0f : 0.0f;
    f[12] = (longest_path[at(p)] == longest_path[at(1 - p)] && longest_path[at(p)] > 0) ? 1.0f
                                                                                         : 0.0f;
    // Symmetric ticket counts, positive/negative ticket VP, wilds, stand-pat & projected VP!
    if (rel == 0) {
      f[13] = clampf(static_cast<float>(my_completed_cnt) / 8.0f, 0.0f, 1.5f);
      f[14] = clampf(static_cast<float>(my_unfinished_cnt) / 8.0f, 0.0f, 1.5f);
      f[15] = clampf((static_cast<float>(my_completed_vp) + 0.55f * eff_feasible_vp) / 80.0f,
                     0.0f, 1.5f);
      f[16] = clampf((0.45f * eff_feasible_vp + eff_overbudget_pen) / 80.0f, 0.0f, 1.5f);
      f[17] = clampf(static_cast<float>(my_hand[kColorWild]) / 6.0f, 0.0f, 1.5f);
      f[21] = my_longest_bonus / 10.0f;
      f[22] = clampf(my_stand_pat_vp / 150.0f, -0.5f, 1.5f);
      f[23] = clampf(static_cast<float>(my_min_turns_to_end) / 15.0f, 0.0f, 1.5f);
      f[24] = clampf(my_projected_vp / 150.0f, -0.5f, 1.5f);
      f[32] = clampf(static_cast<float>(my_buried_cnt) / 6.0f, 0.0f, 1.5f);
    } else {
      f[13] = clampf(opp_expected_done_cnt / 8.0f, 0.0f, 1.5f);
      f[14] = clampf(opp_expected_unfin_cnt / 8.0f, 0.0f, 1.5f);
      f[15] = clampf(opp_expected_pos_vp / 80.0f, 0.0f, 1.5f);
      f[16] = clampf(opp_expected_neg_vp / 80.0f, 0.0f, 1.5f);
      f[17] = clampf(expected_opp_cards[kColorWild] / 6.0f, 0.0f, 1.5f);
      f[21] = opp_longest_bonus / 10.0f;
      f[22] = clampf(opp_projected_vp / 150.0f, -0.5f, 1.5f);
      f[23] = clampf(static_cast<float>(opp_min_turns_to_end) / 15.0f, 0.0f, 1.5f);
      f[24] = clampf(opp_projected_vp / 150.0f, -0.5f, 1.5f);
    }
    if (tr) {
      const auto& mem = tr->memory();
      int known_sum = 0;
      for (int c = 0; c < kNumCardTypes; ++c) known_sum += mem.min_known_hand[at(p)][at(c)];
      f[18] = clampf(static_cast<float>(known_sum) / 10.0f, 0.0f, 1.5f);
      f[19] = clampf(static_cast<float>(mem.blind_draws[at(p)]) / 30.0f, 0.0f, 1.5f);
      f[20] = clampf(static_cast<float>(mem.ticket_draws[at(p)]) / 5.0f, 0.0f, 1.5f);
      f[27] = clampf(static_cast<float>(mem.hoard_draws[at(p)]) / 12.0f, 0.0f, 1.5f);
      f[28] = (mem.init_tickets_kept[at(p)] == 3) ? 1.0f : 0.0f;
      f[29] = clampf(static_cast<float>(mem.mid_tickets_kept[at(p)]) / 6.0f, 0.0f, 1.5f);
      f[30] = clampf(static_cast<float>(mem.mid_tickets_rejected[at(p)]) / 6.0f, 0.0f, 1.5f);
    }
    f[25] = clampf(static_cast<float>(num_components[at(p)]) / 5.0f, 0.0f, 1.5f);
    f[26] = clampf(static_cast<float>(loose_end_cnt[at(p)]) / 8.0f, 0.0f, 1.5f);
    f[31] = (d.trains_left[at(p)] <= kEndTriggerTrains) ? 1.0f : 0.0f;
  }

  // ---- Token 2: Color Tokens (9 tokens: 8 colors + wild, Anchors 2..10, rel_key = 37..45) ----
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int rel_key = 1 + kNumCities + c;  // 37..45
    float* f = push_token(kEntColorBase + c, 1 + kAnchorColorBase + c, kTypeColor, rel_key, 0, 0, 0);
    f[c] = 1.0f;
    const int my_c = my_hand[at(c)];
    const int fu_c = d.face_up_counts[at(c)];
    const int disc_c = d.discard_counts[at(c)];
    const float denom = static_cast<float>(kTotalCardsPerType[at(c)]);

    f[9] = static_cast<float>(my_c) / denom;
    f[10] = (d.hand_count[at(me)] > 0)
                ? static_cast<float>(my_c) / static_cast<float>(d.hand_count[at(me)])
                : 0.0f;
    f[11] = static_cast<float>(fu_c) / static_cast<float>(kNumFaceUp);
    f[12] = (fu_c > 0) ? 1.0f : 0.0f;
    f[13] = static_cast<float>(disc_c) / denom;
    f[14] = static_cast<float>(unseen_cards[at(c)]) / denom;
    f[15] = (fu_c > 0 && (d.phase == kPhaseMainTurn ||
                          (d.phase == kPhaseDrawSecond && c != kColorWild)))
                ? 1.0f
                : 0.0f;

    if (c < kNumColors) {
      f[16] = static_cast<float>(open_color_spaces[at(c)]) / 27.0f;
      f[17] = clampf(my_plan_color_need[at(c)] / 12.0f, 0.0f, 1.5f);
      f[18] = (my_plan_color_need[at(c)] > static_cast<float>(my_c))
                  ? clampf((my_plan_color_need[at(c)] - static_cast<float>(my_c)) / 8.0f, 0.0f, 1.0f)
                  : 0.0f;
    } else {
      f[16] = static_cast<float>(open_color_spaces[kNumColors]) / 93.0f;
      f[17] = clampf(my_plan_color_need[kNumColors] / 18.0f, 0.0f, 1.5f);
    }

    if (tr) {
      const auto& mem = tr->memory();
      f[19] = clampf(static_cast<float>(mem.min_known_hand[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
      f[20] = clampf(static_cast<float>(mem.faceup_taken[at(opp)][at(c)]) / 8.0f, 0.0f, 1.5f);
      f[21] = clampf(static_cast<float>(mem.color_played[at(opp)][at(c)]) / 12.0f, 0.0f, 1.5f);
      f[22] = clampf(static_cast<float>(mem.min_known_hand[at(me)][at(c)]) / 6.0f, 0.0f, 1.5f);
      f[29] = clampf(static_cast<float>(mem.faceup_passed[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
    }

    if (d.phase == kPhaseChoosePayment && d.pending_route >= 0) {
      const auto& prd = kRoutes[at(d.pending_route)];
      const int L = prd.length;
      const int wilds = my_hand[kColorWild];
      if (c < kNumColors) {
        const bool match_col = (prd.color == kColorGray || prd.color == c);
        if (match_col && my_c > 0 && my_c + wilds >= L) {
          f[23] = 1.0f;
          const int min_w = std::max(0, L - my_c);
          f[24] = static_cast<float>(min_w) / 6.0f;
        }
      } else if (wilds >= L) {
        f[23] = 1.0f;
        f[24] = static_cast<float>(L) / 6.0f;
      }
    }

    // Exact deck-exhaustion lower bound, card-counted expected opp cards, and blind/reshuffle probs!
    f[25] = clampf(static_cast<float>(guaranteed_opp_cards[at(c)]) / 6.0f, 0.0f, 1.5f);
    f[26] = clampf(expected_opp_cards[at(c)] / 6.0f, 0.0f, 1.5f);
    f[27] = p_blind_deck[at(c)];
    f[28] = p_reshuffle_disc[at(c)];
  }

  // ---- Token 3: MyTicket & OfferedTicket Tokens (0..30, rel_links -> [city_a, city_b, 0]) ----
  for (const auto& mt : my_tickets) {
    const auto& td = kTickets[at(mt.tid)];
    float* f = push_token(kEntTicketBase + mt.tid, 0, kTypeTicket, 0, 1 + td.city_a,
                          1 + td.city_b, 0);
    f[0] = mt.is_offered ? 0.0f : 1.0f;
    f[1] = mt.is_offered ? 1.0f : 0.0f;
    if (mt.is_offered && mt.offered_slot >= 0 && mt.offered_slot < 3) {
      f[2 + mt.offered_slot] = 1.0f;
    }
    f[5] = static_cast<float>(td.points) / 22.0f;
    f[6] = mt.completed ? 1.0f : 0.0f;
    f[7] = mt.impossible ? 1.0f : 0.0f;
    f[8] = mt.impossible ? 1.0f : clampf(static_cast<float>(mt.rem_trains) / 25.0f, 0.0f, 1.0f);
    f[9] = mt.finishable ? 1.0f : 0.0f;
    f[10] = clampf(static_cast<float>(d.trains_left[at(me)] - mt.rem_trains) / 45.0f, -1.0f, 1.0f);
    f[11] = mt.completed ? 1.0f
                         : (mt.impossible
                                ? 0.0f
                                : clampf(static_cast<float>(td.points) /
                                             static_cast<float>(std::max(1, mt.rem_trains)) / 3.0f,
                                         0.0f, 1.5f));
    f[12] = static_cast<float>(topo.base_dist[at(td.city_a)][at(td.city_b)]) / 22.0f;

    int overlap_trains = 0;
    int overlap_with_held = 0;
    int marginal_extra = 0;
    int path_open_cnt = 0;
    int path_opp_adj_cnt = 0;
    if (!mt.completed && !mt.impossible) {
      if (mt.is_offered) {
        std::vector<int> with_one = held_unfinished_ids;
        with_one.push_back(mt.tid);
        const CoalescedPlan cp_one = evaluate_coalesced_tickets(d, me, with_one);
        marginal_extra = std::max(0, cp_one.union_trains - union_held_trains);
        overlap_with_held = std::max(0, mt.rem_trains - marginal_extra);
      }
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!mt.opt_routes[at(r)]) continue;
        const auto& rd = kRoutes[at(r)];
        // Avoid double-counting parallel double-tracks in scalar overlap summaries.
        if (rd.twin_route >= 0 && rd.twin_route < r && mt.opt_routes[at(rd.twin_route)]) continue;
        ++path_open_cnt;
        if (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) ++path_opp_adj_cnt;
        const int total_uses = route_on_held_path[at(r)] + route_on_offered_path[at(r)];
        if (total_uses > 1) overlap_trains += rd.length;
        if (!mt.is_offered && route_on_held_path[at(r)] > 1) {
          overlap_with_held += rd.length;
        }
      }
    }
    f[13] = clampf(static_cast<float>(overlap_trains) / 15.0f, 0.0f, 1.5f);
    f[14] = (my_deg[at(td.city_a)] > 0) ? 1.0f : 0.0f;
    f[15] = (my_deg[at(td.city_b)] > 0) ? 1.0f : 0.0f;
    f[16] = (opp_deg[at(td.city_a)] > 0) ? 1.0f : 0.0f;
    f[17] = (opp_deg[at(td.city_b)] > 0) ? 1.0f : 0.0f;
    f[18] = clampf(static_cast<float>(overlap_with_held) / 15.0f, 0.0f, 1.5f);
    f[19] = mt.impossible ? 1.0f : clampf(static_cast<float>(marginal_extra) / 25.0f, 0.0f, 1.0f);
    f[20] = (mt.finishable && union_held_trains + marginal_extra <= d.trains_left[at(me)]) ? 1.0f
                                                                                           : 0.0f;
    f[21] = (td.points >= 16) ? 1.0f : 0.0f;
    f[22] = (path_open_cnt > 0)
                ? static_cast<float>(path_opp_adj_cnt) / static_cast<float>(path_open_cnt)
                : 0.0f;
    f[23] = (mt.turn_units >= 999) ? 1.0f : clampf(static_cast<float>(mt.turn_units) / 24.0f, 0.0f, 1.0f);
    f[24] = mt.finishable ? 1.0f : 0.0f;
    f[25] = clampf(static_cast<float>(mt.max_cut_delta) / 25.0f, 0.0f, 1.0f);
    f[26] = static_cast<float>((my_deg[at(td.city_a)] == 1 ? 1 : 0) +
                               (my_deg[at(td.city_b)] == 1 ? 1 : 0)) *
            0.5f;
  }

  // ---- Token 4: City Tokens (36 tokens, rel_key = 1 + city) ----
  for (int c = 0; c < kNumCities; ++c) {
    const auto& cd = kCities[at(c)];
    float* f = push_token(kEntCityBase + c, 0, kTypeCity, 1 + c, 0, 0, 0);
    f[0] = cd.x;
    f[1] = cd.y;
    f[2] = static_cast<float>(topo.total_city_degree[at(c)]) / 8.0f;
    f[3] = static_cast<float>(open_deg[at(c)]) / 8.0f;
    f[4] = static_cast<float>(my_deg[at(c)]) / 6.0f;
    f[5] = static_cast<float>(opp_deg[at(c)]) / 6.0f;
    f[6] = (my_deg[at(c)] > 0) ? 1.0f : 0.0f;
    f[7] = (my_deg[at(c)] % 2 == 1) ? 1.0f : 0.0f;
    f[8] = (opp_deg[at(c)] > 0) ? 1.0f : 0.0f;
    f[9] = (open_deg[at(c)] == 1) ? 1.0f : 0.0f;
    f[10] = clampf(static_cast<float>(city_held_endpoint[at(c)]) / 3.0f, 0.0f, 1.0f);
    f[11] = clampf(static_cast<float>(city_offered_endpoint[at(c)]) / 3.0f, 0.0f, 1.0f);
    f[12] = clampf(static_cast<float>(city_on_held_path[at(c)]) / 4.0f, 0.0f, 1.0f);
    f[13] = (opp_deg[at(c)] == 1) ? 1.0f : 0.0f;
    f[14] = clampf(static_cast<float>(opp_recent_city[at(c)]) / 3.0f, 0.0f, 1.0f);
    f[15] = clampf(static_cast<float>(unseen_ticket_endpoint_cnt[at(c)]) / 4.0f, 0.0f, 1.5f);
    f[16] = (topo.total_city_degree[at(c)] <= 3) ? 1.0f : 0.0f;
    f[17] = (c == opp_first_city_a || c == opp_first_city_b) ? 1.0f : 0.0f;
    f[18] = (open_deg[at(c)] == 0 && my_deg[at(c)] == 0 &&
             (city_held_endpoint[at(c)] > 0 || city_offered_endpoint[at(c)] > 0))
                ? 1.0f
                : 0.0f;
  }

  // ---- Token 5: Route Tokens (90 tokens, Anchors 11..100, rel_links -> [a, b, specific_col_or_0]) ----
  for (int r = 0; r < kNumRoutes; ++r) {
    const auto& rd = kRoutes[at(r)];
    // P0 Fix: gray routes get col_link = 0 (never falsely biased toward kColorWild!).
    const int col_link = (rd.color < kNumColors) ? (1 + kNumCities + rd.color) : 0;
    float* f = push_token(kEntRouteBase + r, 1 + kAnchorRouteBase + r, kTypeRoute, 0,
                          1 + rd.city_a, 1 + rd.city_b, col_link);

    const int ow = d.route_owner[at(r)];
    const bool open = is_route_open(d, r);
    const bool twin_locked = (ow == -1 && !open);

    f[rd.color < kNumColors ? rd.color : 8] = 1.0f;
    f[9] = static_cast<float>(rd.length) / 6.0f;
    f[10] = static_cast<float>(kRoutePoints[at(rd.length)]) / 15.0f;
    f[11] = static_cast<float>(opp_longest_delta[at(r)]) / 6.0f;  // Opponent longest-path denial Δ!
    f[12] = (rd.twin_route >= 0) ? 1.0f : 0.0f;
    f[13] = rd.is_double_gray ? 1.0f : 0.0f;

    f[14] = open ? 1.0f : 0.0f;
    f[15] = (ow == me) ? 1.0f : 0.0f;
    f[16] = (ow == opp) ? 1.0f : 0.0f;
    f[17] = twin_locked ? 1.0f : 0.0f;

    if (open) {
      const int min_w = min_wilds_to_claim(d, me, r);
      const int def = min_card_deficit(d, me, r);
      f[18] = (min_w >= 0) ? 1.0f : 0.0f;
      f[19] = (min_w >= 0) ? static_cast<float>(min_w) / 6.0f : 1.0f;
      f[20] = static_cast<float>(def) / 6.0f;
      f[21] = (d.trains_left[at(me)] >= rd.length) ? 1.0f : 0.0f;
      f[22] = (d.trains_left[at(me)] >= rd.length &&
               d.trains_left[at(me)] - rd.length <= kEndTriggerTrains)
                  ? 1.0f
                  : 0.0f;
    }

    f[23] = clampf(static_cast<float>(route_on_held_path[at(r)]) / 3.0f, 0.0f, 1.0f);
    f[24] = clampf(static_cast<float>(route_on_offered_path[at(r)]) / 3.0f, 0.0f, 1.0f);
    f[25] = clampf(static_cast<float>(route_bottleneck_delta[at(r)]) / 25.0f, 0.0f, 1.0f);
    f[26] = (route_bottleneck_delta[at(r)] >= 20) ? 1.0f : 0.0f;
    f[27] = (my_deg[at(rd.city_a)] > 0 || my_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[28] = (open && my_deg[at(rd.city_a)] > 0 && my_deg[at(rd.city_b)] > 0 &&
             my_comps[at(rd.city_a)] != my_comps[at(rd.city_b)])
                ? 1.0f
                : 0.0f;
    f[29] = (open && (my_deg[at(rd.city_a)] == 1 || my_deg[at(rd.city_b)] == 1)) ? 1.0f : 0.0f;
    f[30] = (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[31] = (route_on_card_opt_path[at(r)] != 0)
                ? 1.0f
                : ((route_near_held_path[at(r)] > 0) ? 0.5f : 0.0f);
    f[32] = 0.5f * (kCities[at(rd.city_a)].x + kCities[at(rd.city_b)].x);
    f[33] = 0.5f * (kCities[at(rd.city_a)].y + kCities[at(rd.city_b)].y);
    f[34] = (d.pending_route == r) ? 1.0f : 0.0f;
    f[35] = static_cast<float>(my_longest_delta[at(r)]) / 6.0f;

    if (open) {
      float exp_opp_col = 0.0f;
      int guar_opp_col = 0;
      if (rd.color < kNumColors) {
        exp_opp_col = expected_opp_cards[at(rd.color)] + expected_opp_cards[kColorWild];
        guar_opp_col = guaranteed_opp_cards[at(rd.color)] + guaranteed_opp_cards[kColorWild];
      } else {
        float best_exp = 0.0f;
        int best_guar = 0;
        for (int c = 0; c < kNumColors; ++c) {
          best_exp = std::max(best_exp, expected_opp_cards[at(c)]);
          best_guar = std::max(best_guar, guaranteed_opp_cards[at(c)]);
        }
        exp_opp_col = best_exp + expected_opp_cards[kColorWild];
        guar_opp_col = best_guar + guaranteed_opp_cards[kColorWild];
      }
      const bool opp_adj = (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0);
      const bool opp_can_snipe =
          (d.trains_left[at(opp)] >= rd.length && d.hand_count[at(opp)] >= rd.length) &&
          (guar_opp_col >= rd.length || exp_opp_col >= static_cast<float>(rd.length) - 0.75f ||
           opp_adj);
      f[36] = (route_on_held_path[at(r)] > 0 && opp_can_snipe) ? 1.0f : 0.0f;
      f[37] = clampf(opp_block_score[at(r)] / 12.0f, 0.0f, 1.5f);
      f[38] = (opp_deg[at(rd.city_a)] > 0 && opp_deg[at(rd.city_b)] > 0 &&
               opp_comps[at(rd.city_a)] != opp_comps[at(rd.city_b)])
                  ? 1.0f
                  : 0.0f;
      f[39] = clampf(exp_opp_col / static_cast<float>(rd.length), 0.0f, 1.0f);
    }
  }
}

}  // namespace board_ai::tickettoride
