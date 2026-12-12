#include "ttr_encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>

#include "ttr_belief.h"
#include "ttr_rules.h"
#include "ttr_state.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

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
  layout_.graph_sparse_mask = true;
  layout_.global_token_types = kGlobalTokenTypes;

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
         "\"graph_sparse_mask\":true,\"global_token_types\":4,"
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

  // ---- Shared public + self-private precomputations (ZERO opponent hidden access!) ----
  std::array<int, kNumCardTypes> my_hand{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int v = d.hand_counts[at(me)][at(c)];
    my_hand[at(c)] = (v >= 0) ? v : 0;
  }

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

  // Extract recent opponent activity from tracker public history (face-up colors & recent cities).
  std::array<int, kNumCardTypes> opp_recent_fu{};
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
      if (ev.kind == 1 && ev.color >= 0 && ev.color < kNumCardTypes) {
        opp_recent_fu[at(ev.color)] += 1;
      } else if (ev.kind == 3 && ev.route >= 0 && ev.route < kNumRoutes) {
        opp_recent_city[at(kRoutes[at(ev.route)].city_a)] += 1;
        opp_recent_city[at(kRoutes[at(ev.route)].city_b)] += 1;
      }
    }
  }

  // Analyze my own held tickets + my offered tickets (strictly perspective_player's viz=1 slots).
  struct MyTicketInfo {
    int tid = -1;
    bool is_offered = false;
    int offered_slot = -1;
    int rem_trains = 0;
    bool completed = false;
    bool impossible = false;
    std::array<std::int8_t, kNumRoutes> path_routes{};
  };
  std::vector<MyTicketInfo> my_tickets;
  my_tickets.reserve(16);

  std::array<bool, kNumTickets> seen_by_me{};
  int my_completed_cnt = 0;
  int my_completed_vp = 0;
  int my_uncompleted_vp = 0;
  int my_feasible_unfinished_vp = 0;
  int my_unfeasible_vp = 0;
  int my_unfinished_cnt = 0;
  std::array<int, kNumRoutes> route_on_held_path{};
  std::array<int, kNumRoutes> route_on_offered_path{};
  std::array<int, kNumRoutes> route_bottleneck_delta{};
  std::array<int, kNumCities> city_held_endpoint{};
  std::array<int, kNumCities> city_offered_endpoint{};
  std::array<int, kNumCities> city_on_held_path{};
  std::array<int, kNumColors + 1> my_plan_color_need{};

  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    seen_by_me[at(t)] = true;
    MyTicketInfo info;
    info.tid = t;
    const auto& td = kTickets[at(t)];
    info.rem_trains = shortest_remaining_trains(d, me, td.city_a, td.city_b, &info.path_routes);
    info.completed = (info.rem_trains == 0);
    info.impossible = (info.rem_trains >= 999);
    if (info.completed) {
      ++my_completed_cnt;
      my_completed_vp += td.points;
    } else {
      ++my_unfinished_cnt;
      my_uncompleted_vp += td.points;
      if (!info.impossible && info.rem_trains <= d.trains_left[at(me)]) {
        my_feasible_unfinished_vp += td.points;
      } else {
        my_unfeasible_vp += td.points;
      }
      city_held_endpoint[at(td.city_a)] += 1;
      city_held_endpoint[at(td.city_b)] += 1;
      if (!info.impossible) {
        for (int r = 0; r < kNumRoutes; ++r) {
          if (!info.path_routes[at(r)]) continue;
          route_on_held_path[at(r)] += 1;
          const auto& rd = kRoutes[at(r)];
          city_on_held_path[at(rd.city_a)] += 1;
          city_on_held_path[at(rd.city_b)] += 1;
          const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
          my_plan_color_need[at(cidx)] += rd.length;
          const int alt = shortest_remaining_trains(d, me, td.city_a, td.city_b, nullptr, r);
          const int delta = (alt >= 999) ? 25 : std::max(0, alt - info.rem_trains);
          route_bottleneck_delta[at(r)] = std::max(route_bottleneck_delta[at(r)], delta);
        }
      }
    }
    my_tickets.push_back(info);
  }

  std::array<const MyTicketInfo*, 3> offered_ptrs{nullptr, nullptr, nullptr};
  for (int i = 0; i < 3; ++i) {
    const int tid = d.offered_tickets[at(me)][at(i)];
    if (tid < 0 || tid >= kNumTickets) continue;
    seen_by_me[at(tid)] = true;
    MyTicketInfo info;
    info.tid = tid;
    info.is_offered = true;
    info.offered_slot = i;
    const auto& td = kTickets[at(tid)];
    info.rem_trains = shortest_remaining_trains(d, me, td.city_a, td.city_b, &info.path_routes);
    info.completed = (info.rem_trains == 0);
    info.impossible = (info.rem_trains >= 999);
    city_offered_endpoint[at(td.city_a)] += 1;
    city_offered_endpoint[at(td.city_b)] += 1;
    if (!info.completed && !info.impossible) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (info.path_routes[at(r)]) route_on_offered_path[at(r)] += 1;
      }
    }
    my_tickets.push_back(info);
  }
  for (const auto& mt : my_tickets) {
    if (mt.is_offered && mt.offered_slot >= 0 && mt.offered_slot < 3) {
      offered_ptrs[at(mt.offered_slot)] = &mt;
    }
  }

  // Multi-ticket combined train demand (deduplicated union of shortest-path open routes).
  int union_held_trains = 0;
  int union_all_offered_trains = 0;
  for (int r = 0; r < kNumRoutes; ++r) {
    if (route_on_held_path[at(r)] > 0) {
      union_held_trains += kRoutes[at(r)].length;
      union_all_offered_trains += kRoutes[at(r)].length;
    } else if (route_on_offered_path[at(r)] > 0) {
      union_all_offered_trains += kRoutes[at(r)].length;
    }
  }

  // Pairwise offered-ticket overlap synergy for pairs (0,1), (0,2), (1,2).
  std::array<float, 3> offered_pair_synergy{};
  constexpr int kPairA[3] = {0, 0, 1};
  constexpr int kPairB[3] = {1, 2, 2};
  for (int k = 0; k < 3; ++k) {
    const MyTicketInfo* a = offered_ptrs[at(kPairA[k])];
    const MyTicketInfo* b = offered_ptrs[at(kPairB[k])];
    if (!a || !b) continue;
    int shared = 0;
    if (!a->impossible && !b->impossible) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (a->path_routes[at(r)] && b->path_routes[at(r)]) shared += kRoutes[at(r)].length;
      }
    }
    const auto& tda = kTickets[at(a->tid)];
    const auto& tdb = kTickets[at(b->tid)];
    if (tda.city_a == tdb.city_a || tda.city_a == tdb.city_b ||
        tda.city_b == tdb.city_a || tda.city_b == tdb.city_b) {
      shared += 3;
    }
    offered_pair_synergy[at(k)] = clampf(static_cast<float>(shared) / 15.0f, 0.0f, 1.5f);
  }

  // ---- Leak-free Opponent Unrealized Ticket Score & Blocking Detour Value ----
  // Computed strictly from public routes + unseen ticket pool (!seen_by_me) — ZERO hidden reads!
  std::array<float, kNumRoutes> opp_block_score{};
  std::array<int, kNumCities> unseen_ticket_endpoint_cnt{};
  float opp_w_sum = 0.0f;
  float opp_w_pos_vp = 0.0f;
  float opp_w_neg_vp = 0.0f;
  for (int t = 0; t < kNumTickets; ++t) {
    if (seen_by_me[at(t)]) continue;
    const auto& td = kTickets[at(t)];
    unseen_ticket_endpoint_cnt[at(td.city_a)] += 1;
    unseen_ticket_endpoint_cnt[at(td.city_b)] += 1;

    std::array<std::int8_t, kNumRoutes> opp_path{};
    const int opp_rem = shortest_remaining_trains(d, opp, td.city_a, td.city_b, &opp_path);
    const int base_d = std::max(1, topo.base_dist[at(td.city_a)][at(td.city_b)]);
    const int touches =
        (opp_deg[at(td.city_a)] > 0 ? 1 : 0) + (opp_deg[at(td.city_b)] > 0 ? 1 : 0);
    const float progress =
        (opp_rem >= 999)
            ? 0.0f
            : clampf(1.0f - static_cast<float>(opp_rem) / static_cast<float>(base_d), 0.0f, 1.0f);
    float w = 0.15f;
    if (opp_rem == 0) {
      w = 3.5f + 0.08f * static_cast<float>(td.points);
    } else if (opp_rem <= d.trains_left[at(opp)]) {
      w = 0.25f + 2.5f * progress + 0.55f * static_cast<float>(touches);
      if (opp_first_city_a >= 0 &&
          (td.city_a == opp_first_city_a || td.city_a == opp_first_city_b ||
           td.city_b == opp_first_city_a || td.city_b == opp_first_city_b)) {
        w += 0.6f;
      }
    } else {
      w = 0.08f;
    }
    opp_w_sum += w;
    if (opp_rem == 0) {
      opp_w_pos_vp += w * static_cast<float>(td.points);
    } else if (opp_rem <= d.trains_left[at(opp)]) {
      // Partial completion expectation scaled by progress & remaining train slack
      const float p_done = clampf(0.25f + 0.65f * progress, 0.15f, 0.90f);
      opp_w_pos_vp += w * p_done * static_cast<float>(td.points);
      opp_w_neg_vp += w * (1.0f - p_done) * static_cast<float>(td.points);
      // Accumulate blocking detour value on open routes along opponent's likely shortest path!
      if (d.ticket_count[at(opp)] > 0 && (progress > 0.15f || touches > 0)) {
        for (int r = 0; r < kNumRoutes; ++r) {
          if (!opp_path[at(r)]) continue;
          const int alt = shortest_remaining_trains(d, opp, td.city_a, td.city_b, nullptr, r);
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
  for (int r = 0; r < kNumRoutes; ++r) {
    opp_block_score[at(r)] *= opp_scale;
  }

  const float my_longest_bonus =
      (longest_path[at(me)] >= longest_path[at(opp)] && longest_path[at(me)] > 0) ? 10.0f : 0.0f;
  const float opp_longest_bonus =
      (longest_path[at(opp)] >= longest_path[at(me)] && longest_path[at(opp)] > 0) ? 10.0f : 0.0f;
  const float my_projected_vp = static_cast<float>(d.route_vp[at(me)]) + my_longest_bonus +
                                static_cast<float>(my_completed_vp) +
                                0.5f * static_cast<float>(my_feasible_unfinished_vp) -
                                static_cast<float>(my_unfeasible_vp);
  const float opp_projected_vp = static_cast<float>(d.route_vp[at(opp)]) + opp_longest_bonus +
                                 opp_expected_net_ticket_vp;

  // Exact longest-path increment Δ if `me` claims each open route adjacent to own network.
  std::array<int, kNumRoutes> my_longest_delta{};
  {
    TicketToRideData d_tmp = d;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!is_route_open(d, r)) continue;
      const auto& rd = kRoutes[at(r)];
      if (d.trains_left[at(me)] < rd.length) continue;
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
  }

  // ---- 0. Global Token (1 token, Star-Global Hub, Anchor 1) ----
  {
    float* f = push_token(kEntGlobal, 1 + kAnchorGlobal, kTypeGlobal, 0, 0, 0, 0);
    if (d.phase >= 0 && d.phase <= 4) f[d.phase] = 1.0f;
    f[5] = (st.current_player() == me) ? 1.0f : 0.0f;
    f[6] = (d.first_player >= 0) ? 1.0f : 0.0f;
    f[7] = (d.first_player == me) ? 1.0f : 0.0f;
    f[8] = (d.first_player == opp) ? 1.0f : 0.0f;
    f[9] = (d.final_turns_left > 0) ? 1.0f : 0.0f;
    f[10] = (d.final_turns_left > 0) ? static_cast<float>(d.final_turns_left) / 2.0f : 0.0f;
    f[11] = static_cast<float>(d.train_deck_size) / static_cast<float>(kTrainDeckSize);
    f[12] = static_cast<float>(d.discard_total()) / static_cast<float>(kTrainDeckSize);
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
    f[25] = clampf(static_cast<float>(my_completed_vp - my_uncompleted_vp) / 60.0f, -1.0f, 1.0f);
    f[26] = (my_unfinished_cnt == 0 && d.phase != kPhaseInitTickets) ? 1.0f : 0.0f;
    f[27] = static_cast<float>(std::min(d.trains_left[0], d.trains_left[1])) /
            static_cast<float>(kInitialTrains);
    f[28] = (d.train_deck_size > 0 || d.discard_total() > 0) ? 1.0f : 0.0f;
    f[29] = (d.ticket_deck_size > 0) ? 1.0f : 0.0f;
    // Summary of offered ticket pairwise synergies, combined train demand & projected VP diff.
    int offered_cnt = 0;
    for (const auto& mt : my_tickets) {
      if (mt.is_offered) ++offered_cnt;
    }
    f[30] = static_cast<float>(offered_cnt) / 3.0f;
    f[31] = clampf((my_projected_vp - opp_projected_vp) / 80.0f, -1.5f, 1.5f);
    f[32] = clampf(static_cast<float>(union_held_trains) / 45.0f, 0.0f, 1.5f);
    f[33] = clampf(static_cast<float>(d.trains_left[at(me)] - union_held_trains) / 45.0f,
                   -1.0f, 1.0f);
    f[34] = offered_pair_synergy[0];  // pair (0, 1)
    f[35] = offered_pair_synergy[1];  // pair (0, 2)
    f[36] = offered_pair_synergy[2];  // pair (1, 2)
    f[37] = clampf(static_cast<float>(union_all_offered_trains) / 45.0f, 0.0f, 1.5f);
    f[38] = clampf(opp_expected_net_ticket_vp / 60.0f, -1.0f, 1.5f);
    f[39] = clampf(opp_projected_vp / 150.0f, 0.0f, 1.5f);
  }

  // ---- 1. Player Tokens (2 tokens: self then opp, Star-Global Hubs) ----
  for (int rel = 0; rel < kNumPlayers; ++rel) {
    const int p = (rel == 0) ? me : opp;
    float* f = push_token(rel == 0 ? kEntSelf : kEntOpp, 0, kTypePlayer, 0, 0, 0, 0);
    f[0] = (rel == 0) ? 1.0f : 0.0f;
    f[1] = (st.current_player() == p) ? 1.0f : 0.0f;
    f[2] = (d.first_player == p) ? 1.0f : 0.0f;
    f[3] = static_cast<float>(d.trains_left[at(p)]) / static_cast<float>(kInitialTrains);
    f[4] = (d.trains_left[at(p)] <= 6) ? 1.0f : 0.0f;
    f[5] = (d.trains_left[at(p)] <= 12) ? 1.0f : 0.0f;
    f[6] = clampf(static_cast<float>(d.route_vp[at(p)]) / 120.0f, 0.0f, 1.5f);
    f[7] = clampf(static_cast<float>(d.hand_count[at(p)]) / 25.0f, 0.0f, 1.5f);
    f[8] = clampf(static_cast<float>(d.ticket_count[at(p)]) / 10.0f, 0.0f, 1.5f);
    f[9] = clampf(static_cast<float>(claimed_routes[at(p)]) / 20.0f, 0.0f, 1.5f);
    f[10] = clampf(static_cast<float>(longest_path[at(p)]) / 45.0f, 0.0f, 1.0f);
    f[11] = (longest_path[at(p)] > longest_path[at(1 - p)]) ? 1.0f : 0.0f;
    f[12] = (longest_path[at(p)] == longest_path[at(1 - p)] && longest_path[at(p)] > 0) ? 1.0f
                                                                                         : 0.0f;
    if (rel == 0) {
      f[13] = clampf(static_cast<float>(my_completed_cnt) / 8.0f, 0.0f, 1.5f);
      f[14] = clampf(static_cast<float>(my_unfinished_cnt) / 8.0f, 0.0f, 1.5f);
      f[15] = clampf(static_cast<float>(my_completed_vp) / 80.0f, 0.0f, 1.5f);
      f[16] = clampf(static_cast<float>(my_uncompleted_vp) / 80.0f, 0.0f, 1.5f);
      f[17] = clampf(static_cast<float>(my_hand[kColorWild]) / 6.0f, 0.0f, 1.5f);
    }
    if (tr) {
      const auto& mem = tr->memory();
      int known_sum = 0;
      for (int c = 0; c < kNumCardTypes; ++c) known_sum += mem.min_known_hand[at(p)][at(c)];
      f[18] = clampf(static_cast<float>(known_sum) / 10.0f, 0.0f, 1.5f);
      f[19] = clampf(static_cast<float>(mem.blind_draws[at(p)]) / 30.0f, 0.0f, 1.5f);
      f[20] = clampf(static_cast<float>(mem.ticket_draws[at(p)]) / 5.0f, 0.0f, 1.5f);
    }
    // Unrealized endgame score & network geometry for BOTH self and opponent (leak-free!)
    if (rel == 0) {
      f[21] = my_longest_bonus / 10.0f;
      f[22] = clampf(static_cast<float>(my_completed_vp + my_feasible_unfinished_vp) / 80.0f,
                     0.0f, 1.5f);
      f[23] = clampf(static_cast<float>(my_unfeasible_vp) / 80.0f, 0.0f, 1.5f);
      f[24] = clampf(my_projected_vp / 150.0f, 0.0f, 1.5f);
    } else {
      f[21] = opp_longest_bonus / 10.0f;
      f[22] = clampf(opp_expected_pos_vp / 80.0f, 0.0f, 1.5f);
      f[23] = clampf(opp_expected_neg_vp / 80.0f, 0.0f, 1.5f);
      f[24] = clampf(opp_projected_vp / 150.0f, 0.0f, 1.5f);
    }
    f[25] = clampf(static_cast<float>(num_components[at(p)]) / 5.0f, 0.0f, 1.5f);
    f[26] = clampf(static_cast<float>(loose_end_cnt[at(p)]) / 8.0f, 0.0f, 1.5f);
  }

  // ---- 2. Color Tokens (9 tokens: 8 colors + wild, Star-Global Hubs, Anchors 2..10) ----
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int rel_key = 1 + kNumCities + c;  // 37..45
    float* f = push_token(kEntColorBase + c, 1 + kAnchorColorBase + c, kTypeColor, rel_key, 0, 0, 0);
    f[c] = 1.0f;  // Color one-hot [0..8]
    const int my_c = my_hand[at(c)];
    const int fu_c = d.face_up_counts[at(c)];
    const int disc_c = d.discard_counts[at(c)];
    const int unseen_c = std::max(0, kTotalCardsPerType[at(c)] - my_c - fu_c - disc_c);
    const float denom = static_cast<float>(kTotalCardsPerType[at(c)]);

    f[9] = static_cast<float>(my_c) / denom;
    f[10] = (d.hand_count[at(me)] > 0)
                ? static_cast<float>(my_c) / static_cast<float>(d.hand_count[at(me)])
                : 0.0f;
    f[11] = static_cast<float>(fu_c) / static_cast<float>(kNumFaceUp);
    f[12] = (fu_c > 0) ? 1.0f : 0.0f;
    f[13] = static_cast<float>(disc_c) / denom;
    f[14] = static_cast<float>(unseen_c) / denom;
    f[15] = (fu_c > 0 && (d.phase == kPhaseMainTurn ||
                          (d.phase == kPhaseDrawSecond && c != kColorWild)))
                ? 1.0f
                : 0.0f;

    if (c < kNumColors) {
      f[16] = static_cast<float>(open_color_spaces[at(c)]) / 27.0f;
      f[17] = clampf(static_cast<float>(my_plan_color_need[at(c)]) / 12.0f, 0.0f, 1.5f);
      f[18] = (my_plan_color_need[at(c)] > my_c)
                  ? clampf(static_cast<float>(my_plan_color_need[at(c)] - my_c) / 8.0f, 0.0f, 1.0f)
                  : 0.0f;
    } else {
      f[16] = static_cast<float>(open_color_spaces[kNumColors]) / 93.0f;
      f[17] = clampf(static_cast<float>(my_plan_color_need[kNumColors]) / 18.0f, 0.0f, 1.5f);
    }

    if (tr) {
      const auto& mem = tr->memory();
      f[19] = clampf(static_cast<float>(mem.min_known_hand[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
      f[20] = clampf(static_cast<float>(mem.faceup_taken[at(opp)][at(c)]) / 8.0f, 0.0f, 1.5f);
      f[21] = clampf(static_cast<float>(mem.color_played[at(opp)][at(c)]) / 12.0f, 0.0f, 1.5f);
      f[22] = clampf(static_cast<float>(mem.min_known_hand[at(me)][at(c)]) / 6.0f, 0.0f, 1.5f);
    }

    // Payment context during kPhaseChoosePayment.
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
  }

  // ---- 3. MyTicket & OfferedTicket Tokens (0..30, Star-Global Hubs, rel_links -> 2 cities) ----
  for (const auto& mt : my_tickets) {
    const auto& td = kTickets[at(mt.tid)];
    float* f = push_token(kEntTicketBase + mt.tid, 0, kTypeTicket, 0, 1 + td.city_a,
                          1 + td.city_b, 0);
    f[0] = mt.is_offered ? 0.0f : 1.0f;
    f[1] = mt.is_offered ? 1.0f : 0.0f;
    if (mt.is_offered && mt.offered_slot >= 0 && mt.offered_slot < 3) {
      f[2 + mt.offered_slot] = 1.0f;  // bit position in KeepMask!
    }
    f[5] = static_cast<float>(td.points) / 22.0f;
    f[6] = mt.completed ? 1.0f : 0.0f;
    f[7] = mt.impossible ? 1.0f : 0.0f;
    f[8] = mt.impossible ? 1.0f : clampf(static_cast<float>(mt.rem_trains) / 25.0f, 0.0f, 1.0f);
    f[9] = (!mt.impossible && mt.rem_trains <= d.trains_left[at(me)]) ? 1.0f : 0.0f;
    f[10] = clampf(static_cast<float>(d.trains_left[at(me)] - mt.rem_trains) / 45.0f, -1.0f, 1.0f);
    f[11] = mt.completed ? 1.0f
                         : (mt.impossible
                                ? 0.0f
                                : clampf(static_cast<float>(td.points) /
                                             static_cast<float>(std::max(1, mt.rem_trains)) / 3.0f,
                                         0.0f, 1.5f));
    f[12] = static_cast<float>(topo.base_dist[at(td.city_a)][at(td.city_b)]) / 22.0f;
    // Overlap / synergy with other visible my_tickets (shared open routes on shortest path).
    int overlap_trains = 0;
    int overlap_with_held = 0;
    int marginal_extra = 0;
    int path_open_cnt = 0;
    int path_opp_adj_cnt = 0;
    if (!mt.completed && !mt.impossible) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!mt.path_routes[at(r)]) continue;
        ++path_open_cnt;
        const auto& rd = kRoutes[at(r)];
        if (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) ++path_opp_adj_cnt;
        const int total_uses = route_on_held_path[at(r)] + route_on_offered_path[at(r)];
        if (total_uses > 1) overlap_trains += rd.length;
        const int held_other = route_on_held_path[at(r)] - (mt.is_offered ? 0 : 1);
        if (held_other > 0) {
          overlap_with_held += rd.length;
        } else if (mt.is_offered) {
          marginal_extra += rd.length;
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
    f[20] = (!mt.impossible && union_held_trains + marginal_extra <= d.trains_left[at(me)])
                ? 1.0f
                : 0.0f;
    f[21] = (td.points >= 16) ? 1.0f : 0.0f;
    f[22] = (path_open_cnt > 0)
                ? static_cast<float>(path_opp_adj_cnt) / static_cast<float>(path_open_cnt)
                : 0.0f;
  }

  // ---- 4. City Tokens (36 tokens, Graph Nodes, rel_key = 1 + city) ----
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
    f[7] = (my_deg[at(c)] % 2 == 1) ? 1.0f : 0.0f;  // odd-degree endpoint (longest-path tip!)
    f[8] = (opp_deg[at(c)] > 0) ? 1.0f : 0.0f;
    f[9] = (open_deg[at(c)] == 1) ? 1.0f : 0.0f;  // single remaining exit (choke alert!)
    f[10] = clampf(static_cast<float>(city_held_endpoint[at(c)]) / 3.0f, 0.0f, 1.0f);
    f[11] = clampf(static_cast<float>(city_offered_endpoint[at(c)]) / 3.0f, 0.0f, 1.0f);
    f[12] = clampf(static_cast<float>(city_on_held_path[at(c)]) / 4.0f, 0.0f, 1.0f);
    f[13] = (opp_deg[at(c)] == 1) ? 1.0f : 0.0f;  // opponent loose end!
    f[14] = clampf(static_cast<float>(opp_recent_city[at(c)]) / 3.0f, 0.0f, 1.0f);
    f[15] = clampf(static_cast<float>(unseen_ticket_endpoint_cnt[at(c)]) / 4.0f, 0.0f, 1.5f);
    f[16] = (topo.total_city_degree[at(c)] <= 3) ? 1.0f : 0.0f;  // scarce edge-city chokepoint
  }

  // ---- 5. Route Tokens (90 tokens, Graph Edges, Anchors 11..100, rel_links -> [a, b, color]) ----
  for (int r = 0; r < kNumRoutes; ++r) {
    const auto& rd = kRoutes[at(r)];
    const int col_link = 1 + kNumCities + (rd.color < kNumColors ? rd.color : kColorWild);
    float* f = push_token(kEntRouteBase + r, 1 + kAnchorRouteBase + r, kTypeRoute, 0,
                          1 + rd.city_a, 1 + rd.city_b, col_link);

    const int ow = d.route_owner[at(r)];
    const bool open = is_route_open(d, r);
    const bool twin_locked = (ow == -1 && !open);

    // Route color one-hot [0..8]: 0..7 colors, 8 = gray
    f[rd.color < kNumColors ? rd.color : 8] = 1.0f;
    f[9] = static_cast<float>(rd.length) / 6.0f;
    f[10] = static_cast<float>(kRoutePoints[at(rd.length)]) / 15.0f;
    f[11] = (static_cast<float>(kRoutePoints[at(rd.length)]) / static_cast<float>(rd.length)) / 2.5f;
    f[12] = (rd.twin_route >= 0) ? 1.0f : 0.0f;
    f[13] = rd.is_double_gray ? 1.0f : 0.0f;

    // Ownership / status one-hot [14..17]
    f[14] = open ? 1.0f : 0.0f;
    f[15] = (ow == me) ? 1.0f : 0.0f;
    f[16] = (ow == opp) ? 1.0f : 0.0f;
    f[17] = twin_locked ? 1.0f : 0.0f;

    // Immediate affordance & cost preview [18..22]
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

    // Strategic value & topology previews [23..33]
    f[23] = clampf(static_cast<float>(route_on_held_path[at(r)]) / 3.0f, 0.0f, 1.0f);
    f[24] = clampf(static_cast<float>(route_on_offered_path[at(r)]) / 3.0f, 0.0f, 1.0f);
    f[25] = clampf(static_cast<float>(route_bottleneck_delta[at(r)]) / 25.0f, 0.0f, 1.0f);
    f[26] = (route_bottleneck_delta[at(r)] >= 20) ? 1.0f : 0.0f;  // critical cut-edge!
    f[27] = (my_deg[at(rd.city_a)] > 0 || my_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[28] = (open && my_deg[at(rd.city_a)] > 0 && my_deg[at(rd.city_b)] > 0 &&
             my_comps[at(rd.city_a)] != my_comps[at(rd.city_b)])
                ? 1.0f
                : 0.0f;  // merges two of my components!
    f[29] = (open && (my_deg[at(rd.city_a)] == 1 || my_deg[at(rd.city_b)] == 1)) ? 1.0f : 0.0f;
    f[30] = (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[31] = (opp_deg[at(rd.city_a)] > 0 && opp_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[32] = 0.5f * (kCities[at(rd.city_a)].x + kCities[at(rd.city_b)].x);
    f[33] = 0.5f * (kCities[at(rd.city_a)].y + kCities[at(rd.city_b)].y);
    f[34] = (d.pending_route == r) ? 1.0f : 0.0f;

    // P1 competitive route features [35..39]: exact longest-path Δ, opp snipe threat,
    // public blocking detour value, opp component-merge cue, and opp card color affinity.
    f[35] = static_cast<float>(my_longest_delta[at(r)]) / 6.0f;
    if (open) {
      float opp_color_cards = 0.0f;
      if (tr) {
        const auto& mem = tr->memory();
        const float opp_w = static_cast<float>(mem.min_known_hand[at(opp)][kColorWild]) +
                            0.5f * static_cast<float>(opp_recent_fu[kColorWild]);
        if (rd.color < kNumColors) {
          opp_color_cards = static_cast<float>(mem.min_known_hand[at(opp)][at(rd.color)]) +
                            0.5f * static_cast<float>(opp_recent_fu[at(rd.color)]) + opp_w;
        } else {
          float best_c = 0.0f;
          for (int c = 0; c < kNumColors; ++c) {
            best_c = std::max(best_c, static_cast<float>(mem.min_known_hand[at(opp)][at(c)]) +
                                          0.5f * static_cast<float>(opp_recent_fu[at(c)]));
          }
          opp_color_cards = best_c + opp_w;
        }
      }
      const bool opp_adj = (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0);
      const bool opp_can_snipe =
          (d.trains_left[at(opp)] >= rd.length && d.hand_count[at(opp)] >= rd.length) &&
          (opp_color_cards >= static_cast<float>(rd.length) - 0.5f || opp_adj);
      f[36] = (route_on_held_path[at(r)] > 0 && opp_can_snipe) ? 1.0f : 0.0f;
      f[37] = clampf(opp_block_score[at(r)] / 12.0f, 0.0f, 1.5f);
      f[38] = (opp_deg[at(rd.city_a)] > 0 && opp_deg[at(rd.city_b)] > 0 &&
               opp_comps[at(rd.city_a)] != opp_comps[at(rd.city_b)])
                  ? 1.0f
                  : 0.0f;
      f[39] = clampf(opp_color_cards / static_cast<float>(rd.length), 0.0f, 1.0f);
    }
  }
}

}  // namespace board_ai::tickettoride
