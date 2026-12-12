#include "ttr_rule_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "../ttr_rules.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

struct PlanSummary {
  int unfinished_tickets = 0;
  int total_needed_trains = 0;
  std::array<int, kNumRoutes> on_path_count{};
  std::array<int, kNumRoutes> bottleneck_delta{};
  std::array<float, kNumColors> color_demand{};
  float gray_demand = 0.0f;
};

PlanSummary analyze_my_plan(const TicketToRideData& d, int me) {
  PlanSummary ps{};
  std::array<std::int8_t, kNumRoutes> union_routes{};

  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    const auto& td = kTickets[at(t)];
    std::array<std::int8_t, kNumRoutes> path_r{};
    const int rem = shortest_remaining_trains(d, me, td.city_a, td.city_b, &path_r);
    if (rem <= 0) continue;
    ps.unfinished_tickets += 1;
    if (rem >= 999) continue;

    for (int r = 0; r < kNumRoutes; ++r) {
      if (!path_r[at(r)]) continue;
      ps.on_path_count[at(r)] += 1;
      if (!union_routes[at(r)]) {
        union_routes[at(r)] = 1;
        ps.total_needed_trains += kRoutes[at(r)].length;
      }
      // Compute bottleneck criticality: how much harder does this ticket get if r is lost?
      const int alt = shortest_remaining_trains(d, me, td.city_a, td.city_b, nullptr, r);
      const int delta = (alt >= 999) ? 25 : std::max(0, alt - rem);
      ps.bottleneck_delta[at(r)] += delta;
    }
  }

  for (int r = 0; r < kNumRoutes; ++r) {
    if (!union_routes[at(r)]) continue;
    const auto& rd = kRoutes[at(r)];
    const float urgency = 1.0f + 0.25f * static_cast<float>(ps.on_path_count[at(r)]) +
                          0.12f * static_cast<float>(std::min(20, ps.bottleneck_delta[at(r)]));
    if (rd.color != kColorGray) {
      const int deficit = std::max(0, rd.length - static_cast<int>(d.hand_counts[at(me)][at(rd.color)]));
      if (deficit > 0) {
        ps.color_demand[at(rd.color)] += urgency * static_cast<float>(deficit + rd.length) * 0.5f;
      }
    } else {
      ps.gray_demand += urgency * static_cast<float>(rd.length) * 0.35f;
    }
  }

  // If no unfinished tickets, demand favors colors that match available high-value 5/6-train routes.
  if (ps.unfinished_tickets == 0) {
    for (int r = 0; r < kNumRoutes; ++r) {
      if (!is_route_open(d, r)) continue;
      const auto& rd = kRoutes[at(r)];
      if (rd.length > d.trains_left[at(me)]) continue;
      if (rd.length < 4) continue;
      if (rd.color != kColorGray) {
        const int have = d.hand_counts[at(me)][at(rd.color)];
        if (have >= 1) {
          ps.color_demand[at(rd.color)] +=
              static_cast<float>(kRoutePoints[at(rd.length)]) * (0.15f + 0.12f * have);
        } else {
          ps.color_demand[at(rd.color)] += static_cast<float>(kRoutePoints[at(rd.length)]) * 0.05f;
        }
      }
    }
  }

  return ps;
}

float score_ticket_subset(const TicketToRideData& d, int me, int mask, int offered_cnt) {
  std::array<std::int8_t, kNumRoutes> union_routes{};
  int existing_trains = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(me)][at(t)] != 1) continue;
    const auto& td = kTickets[at(t)];
    std::array<std::int8_t, kNumRoutes> pr{};
    const int rem = shortest_remaining_trains(d, me, td.city_a, td.city_b, &pr);
    if (rem > 0 && rem < 999) {
      for (int r = 0; r < kNumRoutes; ++r) {
        if (pr[at(r)] && !union_routes[at(r)]) {
          union_routes[at(r)] = 1;
          existing_trains += kRoutes[at(r)].length;
        }
      }
    }
  }

  float score = 0.0f;
  int added_trains = 0;
  int kept_cnt = 0;
  for (int i = 0; i < offered_cnt; ++i) {
    if ((mask & (1 << i)) == 0) continue;
    ++kept_cnt;
    const int tid = d.offered_tickets[at(me)][at(i)];
    const auto& td = kTickets[at(tid)];
    std::array<std::int8_t, kNumRoutes> pr{};
    const int rem = shortest_remaining_trains(d, me, td.city_a, td.city_b, &pr);
    if (rem == 0) {
      // Already completed! Huge free points!
      score += static_cast<float>(td.points) * 1.6f + 4.0f;
      continue;
    }
    if (rem >= 999) {
      // Impossible to complete -> heavy penalty.
      score -= static_cast<float>(td.points) * 2.5f + 30.0f;
      continue;
    }
    int marginal = 0;
    for (int r = 0; r < kNumRoutes; ++r) {
      if (pr[at(r)] && !union_routes[at(r)]) {
        union_routes[at(r)] = 1;
        marginal += kRoutes[at(r)].length;
      }
    }
    added_trains += marginal;
    // Reward synergy: high points for few marginal trains!
    score += static_cast<float>(td.points) - 0.85f * static_cast<float>(marginal);
  }

  const int total_needed = existing_trains + added_trains;
  const int budget = d.trains_left[at(me)];
  // Leave a small safety margin of trains below budget.
  if (total_needed > budget) {
    score -= 4.5f * static_cast<float>(total_needed - budget) + 20.0f;
  } else if (total_needed > budget - 4 && d.phase != kPhaseInitTickets) {
    score -= 1.8f * static_cast<float>(total_needed - (budget - 4));
  }
  // In initial selection, keeping 3 synergistic tickets can be strong if total_needed <= 30.
  if (d.phase == kPhaseInitTickets && kept_cnt == 3 && total_needed > 30) {
    score -= 1.5f * static_cast<float>(total_needed - 30);
  }
  return score;
}

}  // namespace

float evaluate_ttr_position(const TicketToRideData& d, int seat) {
  const int opp = 1 - seat;
  if (d.terminal) {
    if (d.winner == seat) return 1.0f;
    if (d.winner == opp) return -1.0f;
    return 0.0f;
  }
  const int lp_me = compute_longest_path(d, seat);
  const int lp_opp = compute_longest_path(d, opp);
  const float lp_term = (lp_me > lp_opp) ? 8.0f : ((lp_me < lp_opp) ? -8.0f : 0.0f);
  const float vp_diff = static_cast<float>(d.route_vp[at(seat)] - d.route_vp[at(opp)]) + lp_term +
                        0.4f * static_cast<float>(d.hand_count[at(seat)] - d.hand_count[at(opp)]);
  return std::tanh(vp_diff / 40.0f);
}

HeuristicResult TicketToRideRuleHeuristic::pick(IGameState& masked_state,
                                                const IBeliefTracker* /*tracker*/,
                                                const IGameRules& rules,
                                                std::uint64_t rng_seed) const {
  const auto& st = checked_cast<TicketToRideState>(masked_state);
  const auto& d = st.data;
  const int me = st.current_player();
  const int opp = 1 - me;

  const auto legal = rules.legal_actions(masked_state);
  if (legal.empty()) {
    throw std::logic_error("TicketToRideRuleHeuristic: no legal actions");
  }
  HeuristicResult res;
  res.actions = legal;
  res.scores.reserve(legal.size());
  if (legal.size() == 1) {
    res.scores.push_back(0.0);
    return res;
  }

  std::mt19937_64 rng(rng_seed);
  std::uniform_real_distribution<double> jitter(0.0, 1e-3);

  // ---- Ticket selection phases (initial & mid-game) ----
  if (d.phase == kPhaseInitTickets || d.phase == kPhaseKeepTickets) {
    const int k = (d.phase == kPhaseInitTickets) ? kInitialTicketsDealt
                                                 : static_cast<int>(d.pending_ticket_count);
    for (ActionId a : legal) {
      const int mask = (a - kActKeepMaskBase) + 1;
      res.scores.push_back(static_cast<double>(score_ticket_subset(d, me, mask, k)) + jitter(rng));
    }
    return res;
  }

  const PlanSummary plan = analyze_my_plan(d, me);

  // ---- Payment choice phase ----
  if (d.phase == kPhaseChoosePayment) {
    const int r = d.pending_route;
    const int L = kRoutes[at(r)].length;
    for (ActionId a : legal) {
      int pay_c = kColorWild;
      int wilds = L;
      if (a != kActPayAllWild) {
        const int off = a - kActPayColorWildBase;
        pay_c = off / 6;
        wilds = off % 6;
      }
      // Strongly prefer spending fewer wilds; for gray routes, spend least-needed color.
      float sc = -12.0f * static_cast<float>(wilds);
      if (pay_c >= 0 && pay_c < kNumColors) {
        sc -= 2.0f * plan.color_demand[at(pay_c)];
        // Slightly prefer keeping large mono-color stacks intact for future long routes.
        const int rem_stack = d.hand_counts[at(me)][at(pay_c)] - (L - wilds);
        if (rem_stack >= 3) sc += 0.5f;
      }
      res.scores.push_back(static_cast<double>(sc) + jitter(rng));
    }
    return res;
  }

  // ---- Helper: evaluate drawing a train card ----
  auto score_draw_action = [&](ActionId a, bool is_second_draw) -> float {
    if (a == kActDrawBlind) {
      // Blind draw hides intent and has ~14/110 chance of a wild!
      float sc = 4.6f;
      if (plan.unfinished_tickets == 0 && d.hand_count[at(me)] >= 10) sc -= 1.2f;
      return sc;
    }
    const int c = a - kActDrawFaceUpBase;
    if (c == kColorWild) {
      // Taking a face-up wild forfeits the 2nd draw -> only take if strongly helpful.
      float max_need = 0.0f;
      for (int k = 0; k < kNumColors; ++k) max_need = std::max(max_need, plan.color_demand[at(k)]);
      const int my_wilds = d.hand_counts[at(me)][kColorWild];
      float sc = 5.0f + (my_wilds < 2 ? 1.8f : 0.0f) + 0.15f * std::min(15.0f, max_need);
      // Avoid face-up wild early when many good colors are available.
      if (d.hand_count[at(me)] <= 6 && my_wilds >= 1) sc -= 1.5f;
      return sc;
    }
    // Colored face-up card.
    const float demand = plan.color_demand[at(c)];
    const int have = d.hand_counts[at(me)][at(c)];
    float sc = 3.8f + 1.4f * std::min(12.0f, demand) + 0.55f * static_cast<float>(std::min(5, have));
    if (plan.gray_demand > 0.5f && have >= 2) sc += 1.2f;
    // Slight bonus for 2nd draw matching our color stack.
    if (is_second_draw && demand > 0.5f) sc += 0.8f;
    return sc;
  };

  if (d.phase == kPhaseDrawSecond) {
    for (ActionId a : legal) {
      res.scores.push_back(static_cast<double>(score_draw_action(a, true)) + jitter(rng));
    }
    return res;
  }

  // ---- Main turn: compare Claim Route vs Draw Cards vs Draw Tickets ----
  const auto comps = player_components(d, me);
  std::array<int, kNumCities> my_deg{};
  std::array<int, kNumCities> opp_deg{};
  for (int r = 0; r < kNumRoutes; ++r) {
    if (d.route_owner[at(r)] == me) {
      my_deg[at(kRoutes[at(r)].city_a)] += 1;
      my_deg[at(kRoutes[at(r)].city_b)] += 1;
    } else if (d.route_owner[at(r)] == opp) {
      opp_deg[at(kRoutes[at(r)].city_a)] += 1;
      opp_deg[at(kRoutes[at(r)].city_b)] += 1;
    }
  }

  const bool endgame_rush = (d.final_turns_left > 0 || d.trains_left[at(opp)] <= 10 ||
                             d.trains_left[at(me)] <= 10);

  for (ActionId a : legal) {
    float sc = -100.0f;
    if (a == kActPass) {
      sc = -1000.0f;
    } else if (a == kActDrawTickets) {
      // Draw new destination tickets only when current tickets are done and plenty of trains remain.
      if (plan.unfinished_tickets == 0 && d.trains_left[at(me)] >= 18 &&
          d.trains_left[at(opp)] >= 14) {
        sc = 15.0f;
      } else if (plan.unfinished_tickets == 0 && d.trains_left[at(me)] >= 13 &&
                 d.trains_left[at(opp)] >= 10) {
        sc = 7.5f;
      } else {
        sc = -15.0f;
      }
    } else if (a == kActDrawBlind || (a >= kActDrawFaceUpBase && a < kActDrawFaceUpBase + kNumCardTypes)) {
      sc = score_draw_action(a, false);
      // Scale draw score up slightly when hand is small so we build card sets for long routes.
      if (d.hand_count[at(me)] <= 5 && !endgame_rush) sc += 2.2f;
      if (d.hand_count[at(me)] >= 14) sc -= 2.5f;
      if (endgame_rush) sc -= 3.5f;
    } else if (a >= kActClaimRouteBase && a < kActClaimRouteBase + kNumRoutes) {
      const int r = a - kActClaimRouteBase;
      const auto& rd = kRoutes[at(r)];
      const int min_w = min_wilds_to_claim(d, me, r);
      const float vp = static_cast<float>(kRoutePoints[at(rd.length)]);
      const float vp_per_train = vp / static_cast<float>(rd.length);

      sc = 2.0f + vp * 1.05f + vp_per_train * 1.5f;

      if (plan.on_path_count[at(r)] > 0) {
        // Huge priority for routes along our unfinished destination tickets!
        sc += 11.0f + 4.5f * static_cast<float>(plan.on_path_count[at(r)]);
        sc += 1.2f * static_cast<float>(std::min(25, plan.bottleneck_delta[at(r)]));
        // Extra urgency if opponent is adjacent to this route (blocking risk!).
        if (opp_deg[at(rd.city_a)] > 0 || opp_deg[at(rd.city_b)] > 0) {
          sc += 4.0f;
        }
        if (rd.twin_route >= 0 || rd.is_double_gray) {
          sc += 1.5f;  // 2p double-route lockout value
        }
      } else if (plan.unfinished_tickets > 0) {
        // Off-plan route while we still have unfinished tickets: only worth claiming if
        // we have spare train budget and it's a very high-value 5/6-train route or endgame.
        const int spare = d.trains_left[at(me)] - plan.total_needed_trains;
        if (spare < rd.length + 2) {
          sc -= 18.0f;
        } else if (rd.length >= 5) {
          sc += 2.5f;
        } else {
          sc -= 6.0f;
        }
      } else {
        // All tickets done: focus on high-efficiency long routes + longest path extension!
        if (rd.length >= 5) sc += 6.0f;
        if (rd.length == 4) sc += 2.5f;
        if (my_deg[at(rd.city_a)] == 1 || my_deg[at(rd.city_b)] == 1) sc += 3.0f;
        if (comps[at(rd.city_a)] != comps[at(rd.city_b)] &&
            (my_deg[at(rd.city_a)] > 0 && my_deg[at(rd.city_b)] > 0)) {
          sc += 4.5f;
        }
      }

      // Wild conservation penalty (unless urgent bottleneck or endgame).
      if (min_w > 0 && !endgame_rush && plan.bottleneck_delta[at(r)] < 6) {
        sc -= 2.2f * static_cast<float>(min_w);
      }

      // Endgame boost: spend trains for points before game ends!
      if (endgame_rush) {
        sc += vp * 0.9f;
      }
    }

    res.scores.push_back(static_cast<double>(sc) + jitter(rng));
  }

  return res;
}

}  // namespace board_ai::tickettoride
