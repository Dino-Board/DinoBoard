#include "ttr_encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ttr_belief.h"
#include "ttr_encoder_v2_calc.h"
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
  return "{\"token_dim\":64,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":10,\"relation_key_column\":60,\"relation_link_column\":61,"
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
  const int cur_p = st.current_player();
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

  // ---- 1. Unified V2 Precomputation (Supply Physics, Optimal Subset, Opp Posterior, Longest Trail) ----
  const TtrV2PrecompResult v2 = compute_ttr_v2_precomp(d, cur_p, me, tr);
  const auto& caps = v2.caps;
  const auto& phys = v2.deck_phys;
  const auto& sup = phys.sup;
  const auto& opt = v2.optimal_subset;
  const auto& dtev = v2.draw_tickets_ev;
  const auto& cpay = v2.choose_payment;
  const auto& gbud = v2.greedy_budget;
  const auto& occ = gbud.dedup_occ;
  const auto& occ_fact = v2.one_card_completion;
  const auto& gclean = v2.gray_clean;
  const auto& osnipe = v2.opp_snipe;
  const auto& ltrail = v2.longest_trail;
  const auto& opost = v2.opp_posterior;

  const int disc_tot = d.discard_total();
  const auto& my_hand = sup.my_hand;

  // ---- 2. Board Topology, Degrees, Components & Tracker Cues ----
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
  const auto& my_comps = opt.my_comps;
  const auto opp_comps = player_components(d, opp);

  auto count_components_and_tips = [&](const std::array<int, kNumCities>& deg,
                                       const std::array<int, kNumCities>& comps,
                                       const std::array<bool, kNumCities>& is_tip,
                                       const std::array<int, kNumRoutes>& two_hop,
                                       int* out_comps, int* out_tips, int* out_lp_tips,
                                       int* out_max_weld) {
    std::array<bool, kNumCities> seen_c{};
    int nc = 0, tips = 0, lp_tips = 0, max_weld = 0;
    for (int c = 0; c < kNumCities; ++c) {
      if (deg[at(c)] > 0) {
        if (!seen_c[at(comps[at(c)])]) {
          seen_c[at(comps[at(c)])] = true;
          ++nc;
        }
        if (deg[at(c)] == 1) ++tips;
      }
      if (is_tip[at(c)]) ++lp_tips;
    }
    for (int r = 0; r < kNumRoutes; ++r) {
      max_weld = std::max(max_weld, two_hop[at(r)]);
    }
    *out_comps = nc;
    *out_tips = tips;
    *out_lp_tips = lp_tips;
    *out_max_weld = max_weld;
  };
  std::array<int, kNumPlayers> num_components{}, loose_end_cnt{}, lp_tip_cnt{}, max_weld_gain{};
  count_components_and_tips(my_deg, my_comps, ltrail.is_longest_tip[at(me)],
                            ltrail.two_hop_weld_gain[at(me)], &num_components[at(me)],
                            &loose_end_cnt[at(me)], &lp_tip_cnt[at(me)], &max_weld_gain[at(me)]);
  count_components_and_tips(opp_deg, opp_comps, ltrail.is_longest_tip[at(opp)],
                            ltrail.two_hop_weld_gain[at(opp)], &num_components[at(opp)],
                            &loose_end_cnt[at(opp)], &lp_tip_cnt[at(opp)], &max_weld_gain[at(opp)]);

  std::array<int, kNumCities> opp_recent_city{};
  int opp_first_city_a = -1, opp_first_city_b = -1;
  int opp_second_city_a = -1, opp_second_city_b = -1;
  if (tr) {
    const auto& mem = tr->memory();
    if (mem.first_route[at(opp)] >= 0 && mem.first_route[at(opp)] < kNumRoutes) {
      opp_first_city_a = kRoutes[at(mem.first_route[at(opp)])].city_a;
      opp_first_city_b = kRoutes[at(mem.first_route[at(opp)])].city_b;
    }
    if (mem.second_route[at(opp)] >= 0 && mem.second_route[at(opp)] < kNumRoutes) {
      opp_second_city_a = kRoutes[at(mem.second_route[at(opp)])].city_a;
      opp_second_city_b = kRoutes[at(mem.second_route[at(opp)])].city_b;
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

  // ---- 3. Ticket & City Aggregates (Symmetric via opt.me_dists & opost) ----
  struct MyTicketInfo {
    int tid = -1;
    bool is_offered = false;
    int offered_slot = -1;
    int rem_trains = 0;
    int turn_units = 0;
    int max_cut_delta = 0;
    bool completed = false;
    bool impossible = false;
    bool can_finish_alone = false;
    bool in_opt_subset = false;
    bool abandon = false;
    std::array<std::int8_t, kNumRoutes> opt_routes{};
  };
  std::vector<MyTicketInfo> my_tickets;
  my_tickets.reserve(16);
  std::vector<int> held_unfinished_ids;
  held_unfinished_ids.reserve(12);

  std::array<std::array<int, kNumCities>, kNumCities> me_turn_dists{};
  for (int c = 0; c < kNumCities; ++c) {
    me_turn_dists[at(c)] = min_turn_deficit_dists_from(d, me, c);
  }

  std::array<int, kNumRoutes> route_on_held_path{};
  std::array<int, kNumRoutes> route_near_held_path{};
  std::array<int, kNumRoutes> route_on_card_opt_path{};
  std::array<int, kNumRoutes> route_on_offered_path{};
  std::array<float, kNumRoutes> obj_held_ticket_weight_sum{};
  std::array<int, kNumRoutes> obj_route_bottleneck_delta{};
  std::array<int, kNumCities> city_held_endpoint{};
  std::array<int, kNumCities> city_offered_endpoint{};
  std::array<int, kNumCities> city_on_held_path{};
  std::array<float, kNumCities> city_active_ticket_weight{};

  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    const auto& td = kTickets[at(t)];
    MyTicketInfo info;
    info.tid = t;
    info.rem_trains = opt.me_dists[at(td.city_a)][at(td.city_b)];
    info.turn_units = me_turn_dists[at(td.city_a)][at(td.city_b)];
    info.completed = (info.rem_trains == 0);
    info.impossible = (info.rem_trains >= 999);
    info.in_opt_subset = opt.in_optimal_subset[at(t)];
    info.abandon = opt.should_abandon[at(t)];
    info.can_finish_alone = can_finish_in_final_countdown_v2(
        d, cur_p, me, td.city_a, td.city_b, opt.me_dists, opt.my_comps,
        opt.eff_trains_left, opt.assumed_owned_route);

    if (!info.completed) {
      if (info.can_finish_alone) held_unfinished_ids.push_back(t);
      city_held_endpoint[at(td.city_a)] += 1;
      city_held_endpoint[at(td.city_b)] += 1;
      if (info.can_finish_alone && caps.rem_additional_claims[at(me)] > 0) {
        city_active_ticket_weight[at(td.city_a)] += static_cast<float>(td.points);
        city_active_ticket_weight[at(td.city_b)] += static_cast<float>(td.points);
      }

      // Layer-1 objective path/bottleneck/cut cues for all individually reachable held tickets.
      if (!info.impossible && info.rem_trains <= opt.eff_trains_left) {
        const bool route_fact_active =
            (info.can_finish_alone && caps.rem_additional_claims[at(me)] > 0);
        for (int r = 0; r < kNumRoutes; ++r) {
          if (!v2_detail::is_effective_open(d, r, opt.assumed_owned_route)) continue;
          const auto& rd = kRoutes[at(r)];
          if (opt.eff_trains_left < rd.length) continue;
          const int best_with = std::min(
              opt.me_dists[at(td.city_a)][at(rd.city_a)] + rd.length +
                  opt.me_dists[at(td.city_b)][at(rd.city_b)],
              opt.me_dists[at(td.city_a)][at(rd.city_b)] + rd.length +
                  opt.me_dists[at(td.city_b)][at(rd.city_a)]);
          const int slack = best_with - info.rem_trains;
          if (slack <= 0) {
            info.opt_routes[at(r)] = 1;
            const int alt = budget_shortest_dists_from(
                d, me, td.city_a, opt.eff_trains_left, opt.assumed_owned_route, r)[at(td.city_b)];
            const int delta = (alt >= 999) ? 25 : std::max(0, alt - info.rem_trains);
            info.max_cut_delta = std::max(info.max_cut_delta, delta);
            if (route_fact_active) {
              route_on_held_path[at(r)] += 1;
              city_on_held_path[at(rd.city_a)] += 1;
              city_on_held_path[at(rd.city_b)] += 1;
              obj_held_ticket_weight_sum[at(r)] += static_cast<float>(td.points);
              obj_route_bottleneck_delta[at(r)] =
                  std::max(obj_route_bottleneck_delta[at(r)], delta);
            }
          } else if (route_fact_active && slack <= 2) {
            route_near_held_path[at(r)] += 1;
          }

          if (route_fact_active && info.turn_units < 999) {
            const int tcost = 2 + v2_detail::min_card_deficit_hand(my_hand, r);
            const int tbest = std::min(
                me_turn_dists[at(td.city_a)][at(rd.city_a)] + tcost +
                    me_turn_dists[at(td.city_b)][at(rd.city_b)],
                me_turn_dists[at(td.city_a)][at(rd.city_b)] + tcost +
                    me_turn_dists[at(td.city_b)][at(rd.city_a)]);
            if (tbest <= info.turn_units) {
              route_on_card_opt_path[at(r)] = 1;
            }
          }
        }
      }
    }
    my_tickets.push_back(info);
  }
  const CoalescedPlanV2 cp_held_obj = evaluate_coalesced_tickets_v2(
      d, me, held_unfinished_ids, opt.eff_trains_left, opt.assumed_owned_route, &my_hand);

  for (int i = 0; i < 3; ++i) {
    const int tid = d.offered_tickets[at(me)][at(i)];
    if (tid < 0 || tid >= kNumTickets) continue;
    const auto& td = kTickets[at(tid)];
    MyTicketInfo info;
    info.tid = tid;
    info.is_offered = true;
    info.offered_slot = i;
    info.rem_trains = opt.me_dists[at(td.city_a)][at(td.city_b)];
    info.turn_units = me_turn_dists[at(td.city_a)][at(td.city_b)];
    info.completed = (info.rem_trains == 0);
    info.impossible = (info.rem_trains >= 999);
    info.can_finish_alone = can_finish_in_final_countdown_v2(
        d, cur_p, me, td.city_a, td.city_b, opt.me_dists, opt.my_comps,
        opt.eff_trains_left, opt.assumed_owned_route);
    city_offered_endpoint[at(td.city_a)] += 1;
    city_offered_endpoint[at(td.city_b)] += 1;
    if (!info.completed && !info.impossible && info.rem_trains <= opt.eff_trains_left) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (opt.offered_slot_opt_routes[at(i)][at(r)]) {
          info.opt_routes[at(r)] = 1;
          if (caps.rem_additional_claims[at(me)] > 0) {
            route_on_offered_path[at(r)] += 1;
          }
          const int alt = budget_shortest_dists_from(
              d, me, td.city_a, opt.eff_trains_left, opt.assumed_owned_route, r)[at(td.city_b)];
          const int delta = (alt >= 999) ? 25 : std::max(0, alt - info.rem_trains);
          info.max_cut_delta = std::max(info.max_cut_delta, delta);
        }
      }
    }
    my_tickets.push_back(info);
  }

  std::array<int, kNumCities> unseen_ticket_endpoint_cnt{};
  const auto unavail_for_opp = compute_unavailable_for_opp(d, me);
  for (int t = 0; t < kNumTickets; ++t) {
    if (unavail_for_opp[at(t)]) continue;
    unseen_ticket_endpoint_cnt[at(kTickets[at(t)].city_a)] += 1;
    unseen_ticket_endpoint_cnt[at(kTickets[at(t)].city_b)] += 1;
  }

  int my_buried_cnt = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(me)][at(t)] >= 0) ++my_buried_cnt;
  }

  // ---- Token 0: Global Token (1 token, Anchor 1, f[0..55]) ----
  {
    float* f = push_token(kEntGlobal, 1 + kAnchorGlobal, kTypeGlobal, 0, 0, 0, 0);
    if (d.phase >= 0 && d.phase <= 4) f[d.phase] = 1.0f;
    f[5] = (cur_p == me) ? 1.0f : 0.0f;
    f[6] = phys.p_three_wild_wipe;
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
    f[24] = clampf(static_cast<float>(ltrail.longest_path[at(me)] -
                                      ltrail.longest_path[at(opp)]) / 30.0f,
                   -1.0f, 1.0f);
    f[25] = clampf((v2.my_stand_pat_vp - v2.opp_projected_vp) / 80.0f, -1.5f, 1.5f);
    f[26] = (opt.unfinished_cnt == 0 && d.phase != kPhaseInitTickets) ? 1.0f : 0.0f;
    f[27] = static_cast<float>(std::min(d.trains_left[0], d.trains_left[1])) /
            static_cast<float>(kInitialTrains);
    f[28] = clampf(v2.my_rush_vs_opp_finish_margin / 10.0f, -1.5f, 1.5f);
    f[29] = (d.ticket_deck_size > 0) ? 1.0f : 0.0f;
    f[30] = clampf((v2.my_projected_vp - v2.opp_projected_vp) / 80.0f, -1.5f, 1.5f);
    f[31] = clampf(static_cast<float>(opt.plan.union_trains) / 45.0f, 0.0f, 1.5f);
    f[32] = clampf(static_cast<float>(d.trains_left[at(me)] - opt.plan.union_trains) / 45.0f,
                   -1.0f, 1.0f);
    for (int m = 0; m < 7; ++m) {
      f[33 + m] = opt.keep_mask_scores_v2[at(m)];
    }
    // V2 Global Slots f[40..55]:
    const bool draw_tk_ok =
        (caps.rem_claims[at(me)] > 0) && !(cur_p == me && d.phase != kPhaseMainTurn);
    f[40] = draw_tk_ok ? dtev.draw_tickets_free_prob : 0.0f;
    f[41] = draw_tk_ok ? dtev.draw_tickets_near_prob : 0.0f;
    f[42] = draw_tk_ok ? clampf(dtev.draw_tickets_expected_free_vp / 20.0f, 0.0f, 1.5f) : 0.0f;
    f[43] = draw_tk_ok ? clampf(dtev.draw_tickets_net_ev / 20.0f, -1.5f, 1.5f) : 0.0f;
    f[44] = dtev.buried_dead_top_frac;
    f[45] = static_cast<float>(dtev.known_top_cnt) / 3.0f;
    f[46] = clampf(v2.pure_stand_pat_vp_diff / 80.0f, -1.5f, 1.5f);
    f[47] = clampf((v2.my_stand_pat_vp - v2.my_projected_vp) / 40.0f, -1.5f, 1.5f);
    f[48] = phys.p_one_wild_double_flip_wipe;
    f[49] = phys.deck_empty ? 1.0f : 0.0f;
    f[50] = phys.reshuffle_imminent_2 ? 1.0f : 0.0f;
    f[51] = phys.reshuffle_imminent_5 ? 1.0f : 0.0f;
    f[52] = phys.p_no_reshuffle_before_end;
    f[53] = clampf(static_cast<float>(opt.plan.seq_deficit.true_total_card_deficit) / 18.0f,
                   0.0f, 1.5f);
    f[54] = clampf(opt.usable_free_trains / 25.0f, 0.0f, 1.5f);
    f[55] = clampf(v2.completed_cnt_diff / 5.0f, -1.5f, 1.5f);
  }

  // ---- Token 1: Player Tokens (2 tokens: self then opp, 100% column-symmetric, f[0..55]) ----
  for (int rel = 0; rel < kNumPlayers; ++rel) {
    const int p = (rel == 0) ? me : opp;
    float* f = push_token(rel == 0 ? kEntSelf : kEntOpp, 0, kTypePlayer, 0, 0, 0, 0);
    f[0] = (rel == 0) ? 1.0f : 0.0f;
    f[1] = (cur_p == p) ? 1.0f : 0.0f;
    f[2] = (d.first_player == p) ? 1.0f : 0.0f;
    f[3] = static_cast<float>(d.trains_left[at(p)]) / static_cast<float>(kInitialTrains);
    f[4] = (d.trains_left[at(p)] <= 6) ? 1.0f : 0.0f;
    f[5] = (d.trains_left[at(p)] <= 15) ? 1.0f : 0.0f;
    f[6] = clampf(static_cast<float>(d.route_vp[at(p)]) / 120.0f, 0.0f, 1.5f);
    f[7] = clampf(static_cast<float>(d.hand_count[at(p)]) / 25.0f, 0.0f, 1.5f);
    f[8] = clampf(static_cast<float>(d.ticket_count[at(p)]) / 10.0f, 0.0f, 1.5f);
    f[9] = clampf(static_cast<float>(claimed_routes[at(p)]) / 20.0f, 0.0f, 1.5f);
    f[10] = clampf(static_cast<float>(ltrail.longest_path[at(p)]) / 45.0f, 0.0f, 1.0f);
    f[11] = (ltrail.longest_path[at(p)] > ltrail.longest_path[at(1 - p)]) ? 1.0f : 0.0f;
    f[12] = (ltrail.longest_path[at(p)] == ltrail.longest_path[at(1 - p)] &&
             ltrail.longest_path[at(p)] > 0)
                ? 1.0f
                : 0.0f;
    if (rel == 0) {
      f[13] = clampf(static_cast<float>(opt.completed_cnt) / 8.0f, 0.0f, 1.5f);
      f[14] = clampf(static_cast<float>(opt.unfinished_cnt) / 8.0f, 0.0f, 1.5f);
      f[15] = clampf((static_cast<float>(opt.completed_vp) + 0.65f * static_cast<float>(opt.kept_vp)) /
                         80.0f,
                     0.0f, 1.5f);
      f[16] = clampf((0.35f * static_cast<float>(opt.kept_vp) +
                      static_cast<float>(opt.abandoned_vp)) /
                         80.0f,
                     0.0f, 1.5f);
      f[17] = clampf(static_cast<float>(my_hand[kColorWild]) / 6.0f, 0.0f, 1.5f);
      f[21] = v2.my_longest_bonus / 10.0f;
      f[22] = clampf(v2.my_stand_pat_vp / 150.0f, -0.5f, 1.5f);
      f[23] = clampf(static_cast<float>(v2.my_realistic_min_turns_to_end) / 15.0f, 0.0f, 1.5f);
      f[24] = clampf(v2.my_projected_vp / 150.0f, -0.5f, 1.5f);
      f[32] = clampf(static_cast<float>(my_buried_cnt) / 6.0f, 0.0f, 1.5f);
      f[33] = (caps.rem_additional_claims[at(me)] > 0)
                  ? static_cast<float>(v2.my_max_playable_len_hint) / 6.0f
                  : 0.0f;
      f[34] = clampf(static_cast<float>(opt.plan.union_trains) / 45.0f, 0.0f, 1.5f);
      f[35] = clampf(opt.usable_free_trains / 45.0f, 0.0f, 1.5f);
      f[36] = clampf(static_cast<float>(opt.plan.seq_deficit.true_total_card_deficit) / 18.0f,
                     0.0f, 1.5f);
      f[37] = clampf(static_cast<float>(my_hand[kColorWild]) / 6.0f, 0.0f, 1.5f);
      f[41] = clampf(static_cast<float>(opt.abandoned_vp) / 40.0f, 0.0f, 1.5f);
    } else {
      f[13] = clampf(opost.opp_expected_done_cnt / 8.0f, 0.0f, 1.5f);
      f[14] = clampf(opost.opp_expected_unfin_cnt / 8.0f, 0.0f, 1.5f);
      f[15] = clampf(opost.opp_expected_pos_vp / 80.0f, 0.0f, 1.5f);
      f[16] = clampf(opost.opp_expected_neg_vp / 80.0f, 0.0f, 1.5f);
      f[17] = clampf(phys.expected_opp_cards[kColorWild] / 6.0f, 0.0f, 1.5f);
      f[21] = v2.opp_longest_bonus / 10.0f;
      f[22] = clampf(v2.opp_stand_pat_vp / 150.0f, -0.5f, 1.5f);
      f[23] = clampf(static_cast<float>(v2.opp_realistic_min_turns_to_end) / 15.0f, 0.0f, 1.5f);
      f[24] = clampf(v2.opp_projected_vp / 150.0f, -0.5f, 1.5f);
      f[32] = clampf(static_cast<float>(opost.locked_cnt) / 6.0f, 0.0f, 1.5f);
      f[33] = (caps.rem_claims[at(opp)] > 0)
                  ? static_cast<float>(v2.opp_max_playable_len_hint) / 6.0f
                  : 0.0f;
      f[34] = clampf(opost.opp_est_rem_ticket_trains / 45.0f, 0.0f, 1.5f);
      f[35] = clampf(v2.opp_usable_free_trains / 45.0f, 0.0f, 1.5f);
      const float opp_def =
          (caps.rem_claims[at(opp)] > 0)
              ? std::max(0.0f, opost.opp_est_rem_ticket_trains -
                                   static_cast<float>(d.hand_count[at(opp)]))
              : 0.0f;
      f[36] = clampf(opp_def / 18.0f, 0.0f, 1.5f);
      f[37] = clampf(static_cast<float>(phys.opp_phys_max_wild) / 6.0f, 0.0f, 1.5f);
      f[41] = 0.0f;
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
      f[40] = (mem.has_gray_wild_cap[at(p)] != 0) ? 1.0f : 0.0f;
    }
    f[25] = clampf(static_cast<float>(num_components[at(p)]) / 5.0f, 0.0f, 1.5f);
    f[26] = clampf(static_cast<float>(loose_end_cnt[at(p)]) / 8.0f, 0.0f, 1.5f);
    f[31] = (d.trains_left[at(p)] <= kEndTriggerTrains) ? 1.0f : 0.0f;
    f[38] = clampf(static_cast<float>(lp_tip_cnt[at(p)]) / 8.0f, 0.0f, 1.5f);
    const int p_rem_claims =
        (rel == 0) ? caps.rem_additional_claims[at(me)] : caps.rem_claims[at(opp)];
    f[39] = (p_rem_claims >= 2 && caps.rem_draw_then_claim[at(p)] > 0)
                ? clampf(static_cast<float>(max_weld_gain[at(p)]) / 15.0f, 0.0f, 1.5f)
                : 0.0f;
  }

  // ---- Token 2: Color Tokens (9 tokens: 8 colors + wild, Anchors 2..10, rel_key = 37..45, f[0..55]) ----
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
    const bool me_can_act_routes = (caps.rem_additional_claims[at(me)] > 0 && opt.eff_trains_left > 0);
    const bool me_can_draw_then_claim = (caps.rem_draw_then_claim[at(me)] > 0);
    // Layer 3 (Color): deduplicated 1-card completion yield (non-zero ONLY when in_draw_budget_plan == 1).
    f[12] = (me_can_act_routes && me_can_draw_then_claim && occ.completes_any_route[at(c)])
                ? clampf(occ.best_completed_route_value[at(c)] / 20.0f, 0.0f, 1.5f)
                : 0.0f;
    f[13] = static_cast<float>(disc_c) / denom;
    f[14] = static_cast<float>(sup.unseen_cards[at(c)]) / denom;
    f[15] = (fu_c > 0 && (d.phase == kPhaseMainTurn ||
                          (d.phase == kPhaseDrawSecond && c != kColorWild)))
                ? 1.0f
                : 0.0f;
    if (c < kNumColors) {
      f[16] = static_cast<float>(open_color_spaces[at(c)]) / 27.0f;
      f[17] = me_can_act_routes ? clampf(opt.plan_color_need[at(c)] / 12.0f, 0.0f, 1.5f) : 0.0f;
      f[18] = (me_can_act_routes && me_can_draw_then_claim)
                  ? clampf(static_cast<float>(opt.plan.seq_deficit.color_shortfall[at(c)]) / 8.0f,
                           0.0f, 1.0f)
                  : 0.0f;
    } else {
      f[16] = static_cast<float>(open_color_spaces[kNumColors]) / 93.0f;
      f[17] = me_can_act_routes ? clampf(opt.plan_color_need[kNumColors] / 18.0f, 0.0f, 1.5f) : 0.0f;
      f[18] = (me_can_act_routes && me_can_draw_then_claim)
                  ? clampf(static_cast<float>(opt.plan.seq_deficit.wild_need) / 6.0f, 0.0f, 1.5f)
                  : 0.0f;
    }

    if (tr) {
      const auto& mem = tr->memory();
      f[19] = clampf(static_cast<float>(mem.min_known_hand[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
      f[20] = clampf(static_cast<float>(mem.faceup_taken[at(opp)][at(c)]) / 8.0f, 0.0f, 1.5f);
      f[21] = clampf(static_cast<float>(mem.color_played[at(opp)][at(c)]) / 12.0f, 0.0f, 1.5f);
      f[22] = clampf(static_cast<float>(mem.min_known_hand[at(me)][at(c)]) / 6.0f, 0.0f, 1.5f);
      f[29] = clampf(static_cast<float>(mem.faceup_passed[at(opp)][at(c)]) / 6.0f, 0.0f, 1.5f);
    }

    if (cpay.active) {
      if (c < kNumColors && cpay.color_can_pay[at(c)]) {
        f[23] = 1.0f;
        f[24] = static_cast<float>(cpay.min_wilds_for_color[at(c)]) / 6.0f;
        f[40] = clampf(static_cast<float>(cpay.post_pay_deficit_delta[at(c)]) / 6.0f, -1.0f, 1.0f);
        f[41] = cpay.breaks_ready_route[at(c)] ? 1.0f : 0.0f;
        f[42] = cpay.extra_wild_saves_color_need[at(c)] ? 1.0f : 0.0f;
        f[43] = clampf(static_cast<float>(cpay.post_pay_wild_surplus[at(c)]) / 6.0f, -1.0f, 1.0f);
        for (int w = 0; w < 6; ++w) {
          const int delta = cpay.per_cw_deficit_delta[at(c)][at(w)];
          if (delta < 90) {
            f[44 + w] = clampf(static_cast<float>(delta) / 6.0f, -1.0f, 1.0f);
            f[50 + w] = 1.0f;
          }
        }
      } else if (c == kColorWild && cpay.can_pay_all_wild) {
        const int L = kRoutes[at(cpay.pending_route)].length;
        f[23] = 1.0f;
        f[24] = static_cast<float>(L) / 6.0f;
        f[40] = clampf(static_cast<float>(cpay.all_wild_deficit_delta) / 6.0f, -1.0f, 1.0f);
        f[43] = clampf(static_cast<float>(cpay.all_wild_wild_surplus) / 6.0f, -1.0f, 1.0f);
        f[50] = 1.0f;
      }
    }

    f[25] = clampf(static_cast<float>(sup.guaranteed_opp_cards[at(c)]) / 6.0f, 0.0f, 1.5f);
    f[26] = clampf(phys.expected_opp_cards[at(c)] / 6.0f, 0.0f, 1.5f);
    f[27] = phys.p_blind_deck[at(c)];
    f[28] = phys.p_reshuffle_disc[at(c)];

    // V2 Color Slots f[30..39]: deck cap, physical opp max, 1-card DrawSecond completion, clean surplus.
    f[30] = static_cast<float>(sup.effective_deck_cap[at(c)]) / denom;
    f[31] = clampf(static_cast<float>(c < kNumColors ? phys.opp_phys_max_col_only[at(c)]
                                                     : phys.opp_phys_max_wild) /
                       6.0f,
                   0.0f, 1.5f);
    f[32] = clampf(static_cast<float>(c < kNumColors ? phys.opp_phys_max_cw[at(c)]
                                                     : phys.opp_phys_max_wild) /
                       8.0f,
                   0.0f, 1.5f);
    // Layer 1 (Color): faithful per-color 1-card completion facts (never suppressed by greedy budget).
    f[33] = (me_can_act_routes && me_can_draw_then_claim && occ_fact.completes_any_route[at(c)]) ? 1.0f : 0.0f;
    f[34] = (me_can_act_routes && me_can_draw_then_claim && occ_fact.completes_ticket_route[at(c)]) ? 1.0f : 0.0f;
    f[35] = (me_can_act_routes && me_can_draw_then_claim && occ_fact.completes_long_route[at(c)]) ? 1.0f : 0.0f;
    f[36] = (me_can_act_routes && me_can_draw_then_claim && occ_fact.completes_final_bridge[at(c)]) ? 1.0f : 0.0f;
    f[37] = (me_can_act_routes && me_can_draw_then_claim && occ_fact.completes_endgame_trigger[at(c)]) ? 1.0f : 0.0f;
    // Layer 2 (Color): deduplicated primary draw-completion plan flag (max 1 primary color per route).
    f[38] = (me_can_act_routes && me_can_draw_then_claim && occ.completes_any_route[at(c)]) ? 1.0f : 0.0f;
    f[39] = me_can_act_routes
                ? clampf(static_cast<float>(c < kNumColors ? gclean.my_hand_surplus[at(c)]
                                                           : gclean.clean_wild_surplus) /
                             6.0f,
                         0.0f, 1.5f)
                : 0.0f;
  }

  // ---- Token 3: MyTicket & OfferedTicket Tokens (0..30, rel_links -> [city_a, city_b, 0], f[0..55]) ----
  const auto& base_t_cols = v2_detail::base_ticket_colors();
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
    f[9] = mt.can_finish_alone ? 1.0f : 0.0f;
    f[10] = clampf(static_cast<float>(opt.eff_trains_left - mt.rem_trains) / 45.0f, -1.0f, 1.0f);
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
    bool can_coalesce_alone = mt.can_finish_alone;
    if (!mt.completed && !mt.impossible) {
      if (mt.is_offered) {
        std::vector<int> with_one = held_unfinished_ids;
        with_one.push_back(mt.tid);
        std::sort(with_one.begin(), with_one.end());
        const CoalescedPlanV2 cp_one = evaluate_coalesced_tickets_v2(
            d, me, with_one, opt.eff_trains_left, opt.assumed_owned_route, &my_hand);
        marginal_extra = std::max(0, cp_one.union_trains - cp_held_obj.union_trains);
        overlap_with_held = std::max(0, mt.rem_trains - marginal_extra);
        can_coalesce_alone = (mt.can_finish_alone && !cp_one.any_impossible &&
                              cp_one.union_trains <= opt.eff_trains_left);
      }
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!mt.opt_routes[at(r)]) continue;
        const auto& rd = kRoutes[at(r)];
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
    f[20] = can_coalesce_alone ? 1.0f : 0.0f;
    f[21] = (td.points >= 16) ? 1.0f : 0.0f;
    f[22] = (path_open_cnt > 0)
                ? static_cast<float>(path_opp_adj_cnt) / static_cast<float>(path_open_cnt)
                : 0.0f;
    f[23] = (mt.turn_units >= 999) ? 1.0f : clampf(static_cast<float>(mt.turn_units) / 24.0f, 0.0f, 1.0f);
    f[24] = mt.can_finish_alone ? 1.0f : 0.0f;
    f[25] = clampf(static_cast<float>(mt.max_cut_delta) / 25.0f, 0.0f, 1.0f);
    f[26] = static_cast<float>((my_deg[at(td.city_a)] == 1 ? 1 : 0) +
                               (my_deg[at(td.city_b)] == 1 ? 1 : 0)) *
            0.5f;
    // Layer 2 (Ticket): shared-budget plan membership & stop-loss flag (never wipes Layer 1 f[8..26]).
    const bool in_budget_plan =
        mt.is_offered
            ? (mt.offered_slot >= 0 && mt.offered_slot < 3 &&
               opt.best_keep_feasible_offered[at(mt.offered_slot)] &&
               (mt.completed || caps.rem_additional_claims[at(me)] > 0))
            : (!mt.completed && mt.in_opt_subset && caps.rem_additional_claims[at(me)] > 0);
    f[27] = in_budget_plan ? 1.0f : 0.0f;
    f[28] = (!mt.completed && !mt.is_offered && !in_budget_plan) ? 1.0f : 0.0f;
    for (int c = 0; c <= kNumColors; ++c) {
      f[29 + c] = base_t_cols[at(mt.tid)][at(c)];
    }
    f[38] = (opp_comps[at(td.city_a)] == opp_comps[at(td.city_b)]) ? 1.0f : 0.0f;
    const int opp_rem_t = opost.opp_dists[at(td.city_a)][at(td.city_b)];
    f[39] = (opp_rem_t >= 999) ? 1.0f : clampf(static_cast<float>(opp_rem_t) / 25.0f, 0.0f, 1.0f);
    // Layer 3 (Ticket): deduplicated planned VP yield (strictly 0.0 when excluded by budget!).
    f[40] = (mt.completed || in_budget_plan) ? (static_cast<float>(td.points) / 22.0f) : 0.0f;
    f[41] = (!mt.completed && !mt.is_offered && !in_budget_plan)
                ? (static_cast<float>(td.points) / 22.0f)
                : 0.0f;
  }

  // ---- Token 4: City Tokens (36 tokens, rel_key = 1 + city, f[0..55]) ----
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
    // V2 City Slots f[19..27]:
    f[19] = ltrail.is_longest_tip[at(me)][at(c)] ? 1.0f : 0.0f;
    f[20] = ltrail.is_longest_tip[at(opp)][at(c)] ? 1.0f : 0.0f;
    f[21] = clampf(static_cast<float>(ltrail.comp_trains[at(me)][at(c)]) / 35.0f, 0.0f, 1.5f);
    f[22] = clampf(static_cast<float>(ltrail.comp_trains[at(opp)][at(c)]) / 35.0f, 0.0f, 1.5f);
    f[23] = (caps.rem_additional_claims[at(me)] > 0)
                ? clampf(static_cast<float>(ltrail.tip_open_extension_cap[at(me)][at(c)]) / 12.0f,
                         0.0f, 1.0f)
                : 0.0f;
    f[24] = (caps.rem_claims[at(opp)] > 0)
                ? clampf(static_cast<float>(ltrail.tip_open_extension_cap[at(opp)][at(c)]) / 12.0f,
                         0.0f, 1.0f)
                : 0.0f;
    f[25] = clampf(city_active_ticket_weight[at(c)] / 30.0f, 0.0f, 1.5f);
    if (tr && tr->memory().last_claim_ply[at(opp)][at(c)] >= 0) {
      const int age = std::max(0, d.ply - static_cast<int>(tr->memory().last_claim_ply[at(opp)][at(c)]));
      f[26] = clampf(1.0f - static_cast<float>(age) / 20.0f, 0.0f, 1.0f);
    }
    f[27] = (c == opp_second_city_a || c == opp_second_city_b) ? 1.0f : 0.0f;
  }

  // ---- Token 5: Route Tokens (90 tokens, Anchors 11..100, rel_links -> [a, b, col_or_0], f[0..55]) ----
  for (int r = 0; r < kNumRoutes; ++r) {
    const auto& rd = kRoutes[at(r)];
    const int col_link = (rd.color < kNumColors) ? (1 + kNumCities + rd.color) : 0;
    float* f = push_token(kEntRouteBase + r, 1 + kAnchorRouteBase + r, kTypeRoute, 0,
                          1 + rd.city_a, 1 + rd.city_b, col_link);

    const int ow = d.route_owner[at(r)];
    const bool open = is_route_open(d, r);
    const bool twin_locked = (ow == -1 && !open);
    const bool both_twin_open =
        (open && rd.twin_route >= 0 && is_route_open(d, rd.twin_route));
    const float twin_scale = both_twin_open ? 0.5f : 1.0f;
    const bool me_can_act = (caps.rem_additional_claims[at(me)] > 0 && opt.eff_trains_left >= rd.length);
    const bool me_now = (open && me_can_act && gbud.me_realizable_now[at(r)]);
    const bool opp_can_act =
        (open && caps.rem_claims[at(opp)] > 0 && d.trains_left[at(opp)] >= rd.length);

    f[rd.color < kNumColors ? rd.color : 8] = 1.0f;
    f[9] = static_cast<float>(rd.length) / 6.0f;
    f[10] = static_cast<float>(kRoutePoints[at(rd.length)]) / 15.0f;
    f[11] = opp_can_act
                ? static_cast<float>(ltrail.single_longest_delta[at(opp)][at(r)]) / 6.0f
                : 0.0f;
    f[12] = (rd.twin_route >= 0) ? 1.0f : 0.0f;
    // Layer 3 (Route): deduplicated 2-hop weld yield (non-zero ONLY when in_immediate_budget_plan == 1
    // and >= 2 claims remain with draw-then-claim possible).
    f[13] = (me_now && caps.rem_additional_claims[at(me)] >= 2 && caps.rem_draw_then_claim[at(me)] > 0)
                ? clampf(static_cast<float>(ltrail.two_hop_weld_gain[at(me)][at(r)]) / 12.0f,
                         0.0f, 1.5f)
                : 0.0f;

    f[14] = open ? 1.0f : 0.0f;
    f[15] = (ow == me) ? 1.0f : 0.0f;
    f[16] = (ow == opp) ? 1.0f : 0.0f;
    f[17] = twin_locked ? 1.0f : 0.0f;

    // Layer 1 (Route): independent per-route objective facts (never wiped by greedy budget).
    if (open && me_can_act) {
      const int min_w = v2_detail::min_wilds_hand(my_hand, r);
      const bool can_claim_fact = (min_w >= 0);
      f[18] = can_claim_fact ? 1.0f : 0.0f;
      f[19] = can_claim_fact ? static_cast<float>(min_w) / 6.0f : 0.0f;
      f[20] = static_cast<float>(v2_detail::min_card_deficit_hand(my_hand, r)) / 6.0f;
      f[21] = (opt.eff_trains_left - rd.length <= kEndTriggerTrains) ? 1.0f : 0.0f;
      f[22] = clampf(static_cast<float>(kRoutePoints[at(rd.length)]) /
                         (static_cast<float>(rd.length) * 2.5f),
                     0.0f, 1.0f);
      f[23] = twin_scale * clampf(static_cast<float>(route_on_held_path[at(r)]) / 3.0f, 0.0f, 1.0f);
      f[24] = twin_scale * clampf(static_cast<float>(route_on_offered_path[at(r)]) / 3.0f, 0.0f, 1.0f);
      f[25] = twin_scale * clampf(static_cast<float>(obj_route_bottleneck_delta[at(r)]) / 25.0f, 0.0f, 1.0f);
      f[26] = (obj_route_bottleneck_delta[at(r)] >= 20) ? twin_scale : 0.0f;
    }
    f[27] = (my_deg[at(rd.city_a)] > 0 || my_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[28] = (open && me_can_act && my_deg[at(rd.city_a)] > 0 && my_deg[at(rd.city_b)] > 0 &&
             my_comps[at(rd.city_a)] != my_comps[at(rd.city_b)])
                ? 1.0f
                : 0.0f;
    f[29] = (open && me_can_act && (my_deg[at(rd.city_a)] == 1 || my_deg[at(rd.city_b)] == 1))
                ? 1.0f
                : 0.0f;
    f[30] = (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) ? 1.0f : 0.0f;
    f[31] = (open && me_can_act)
                ? ((route_on_card_opt_path[at(r)] != 0)
                       ? 1.0f
                       : ((route_near_held_path[at(r)] > 0) ? 0.5f : 0.0f))
                : 0.0f;
    f[32] = 0.5f * (kCities[at(rd.city_a)].x + kCities[at(rd.city_b)].x);
    f[33] = 0.5f * (kCities[at(rd.city_a)].y + kCities[at(rd.city_b)].y);
    f[34] = (d.pending_route == r) ? 1.0f : 0.0f;
    f[35] = (open && me_can_act)
                ? static_cast<float>(ltrail.single_longest_delta[at(me)][at(r)]) / 6.0f
                : 0.0f;

    if (open) {
      if (opp_can_act) {
        float exp_opp_col = 0.0f;
        if (rd.color < kNumColors) {
          exp_opp_col = phys.expected_opp_cards[at(rd.color)] + phys.expected_opp_cards[kColorWild];
        } else {
          float best_exp = 0.0f;
          for (int c = 0; c < kNumColors; ++c) {
            best_exp = std::max(best_exp, phys.expected_opp_cards[at(c)]);
          }
          exp_opp_col = best_exp + phys.expected_opp_cards[kColorWild];
        }
        f[36] = (me_can_act && route_on_held_path[at(r)] > 0 && osnipe.opp_can_snipe[at(r)]) ? 1.0f : 0.0f;
        f[37] = twin_scale * clampf(opost.opp_block_score[at(r)] / 12.0f, 0.0f, 1.5f);
        f[38] = (opp_deg[at(rd.city_a)] > 0 && opp_deg[at(rd.city_b)] > 0 &&
                 opp_comps[at(rd.city_a)] != opp_comps[at(rd.city_b)])
                    ? 1.0f
                    : 0.0f;
        f[39] = clampf(exp_opp_col / static_cast<float>(rd.length), 0.0f, 1.0f);
        f[41] = osnipe.opp_can_snipe[at(r)] ? 1.0f : 0.0f;
        f[42] = (rd.twin_route >= 0 && osnipe.opp_twin_can_snipe[at(r)]) ? 1.0f : 0.0f;
        f[43] = (rd.twin_route >= 0) ? osnipe.opp_twin_lock_threat[at(r)] : 0.0f;
        f[44] = clampf(static_cast<float>(osnipe.opp_phys_max_for_route[at(r)]) /
                           static_cast<float>(rd.length),
                       0.0f, 1.5f);
        f[49] = (caps.rem_claims[at(opp)] >= 2 && caps.rem_draw_then_claim[at(opp)] > 0)
                    ? twin_scale * clampf(static_cast<float>(ltrail.two_hop_weld_gain[at(opp)][at(r)]) /
                                              12.0f,
                                          0.0f, 1.5f)
                    : 0.0f;
        f[50] = clampf(ltrail.opp_tip_choke_value[at(r)] / 10.0f, 0.0f, 1.5f);
      }

      // Layer 1 Me Route Slots:
      f[40] = me_can_act ? clampf(obj_held_ticket_weight_sum[at(r)] / 30.0f, 0.0f, 1.5f) : 0.0f;
      if (rd.color == kColorGray && me_can_act) {
        const bool clean_affordable_fact = (gclean.clean_min_wilds[at(r)] >= 0);
        f[45] = clampf(static_cast<float>(gclean.clean_deficit[at(r)]) / 6.0f, 0.0f, 1.0f);
        f[46] = clean_affordable_fact ? 1.0f : 0.0f;
        f[47] = gclean.opportunity_conflict[at(r)] ? 1.0f : 0.0f;
        f[55] = clean_affordable_fact ? static_cast<float>(gclean.clean_min_wilds[at(r)]) / 6.0f : 0.0f;
      }
      f[48] = (me_can_act && caps.rem_additional_claims[at(me)] >= 2 &&
               caps.rem_draw_then_claim[at(me)] > 0)
                  ? twin_scale *
                        clampf(static_cast<float>(ltrail.two_hop_weld_gain[at(me)][at(r)]) / 12.0f,
                               0.0f, 1.5f)
                  : 0.0f;

      // Layer 2 (Route): shared-budget plan membership flags.
      f[52] = me_now ? 1.0f : 0.0f;
      f[53] = (me_can_act && opt.plan.chosen_routes[at(r)] != 0) ? 1.0f : 0.0f;

      // Layer 3 (Route): deduplicated planned VP yield (strictly 0.0 when in_immediate_budget_plan == 0).
      if (me_now) {
        const float ticket_rescue =
            (opt.plan.chosen_routes[at(r)] != 0) ? (0.25f * opt.active_ticket_weight_sum[at(r)]) : 0.0f;
        const float raw_yield = static_cast<float>(kRoutePoints[at(rd.length)]) +
                                0.5f * static_cast<float>(ltrail.single_longest_delta[at(me)][at(r)]) +
                                ticket_rescue;
        f[54] = clampf(raw_yield / 25.0f, 0.0f, 1.5f);
      }
    }
    if (tr) {
      f[51] = (tr->memory().post_ticket_route[at(opp)][at(r)] != 0) ? 1.0f : 0.0f;
    }
  }
}

}  // namespace board_ai::tickettoride
