#include "ttr_rules.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

int popcount3(int mask) {
  return ((mask & 1) != 0) + ((mask & 2) != 0) + ((mask & 4) != 0);
}

void push_ticket_to_bottom(TicketToRideData& d, int tid, int rejecting_player = -1) {
  if (d.ticket_deck_size >= kNumTickets) {
    throw std::logic_error("tickettoride: ticket_deck overflow");
  }
  const int above = d.ticket_deck_size;
  for (int i = d.ticket_deck_size; i > 0; --i) {
    d.ticket_deck[at(i)] = d.ticket_deck[at(i - 1)];
  }
  d.ticket_deck[0] = static_cast<std::int8_t>(tid);
  d.ticket_deck_size += 1;
  if (rejecting_player >= 0 && rejecting_player < kNumPlayers &&
      tid >= 0 && tid < kNumTickets) {
    d.buried_above[at(rejecting_player)][at(tid)] = static_cast<std::int8_t>(above);
  }
}

int pop_ticket_from_top(TicketToRideData& d, int actor) {
  if (d.ticket_deck_size <= 0) {
    throw std::logic_error("tickettoride: pop from empty ticket_deck");
  }
  const int idx = --d.ticket_deck_size;
  const int tid = d.ticket_deck[at(idx)];
  d.ticket_deck[at(idx)] = -1;
  const int obs = 1 - actor;
  const bool obs_saw_top =
      (tid >= 0 && tid < kNumTickets && d.buried_above[at(obs)][at(tid)] == 0);
  for (int q = 0; q < kNumPlayers; ++q) {
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.buried_above[at(q)][at(t)] >= 0) {
        d.buried_above[at(q)][at(t)] -= 1;
      }
    }
  }
  if (tid >= 0 && tid < kNumTickets) {
    d.buried_above[at(actor)][at(tid)] = -1;
    if (obs_saw_top) {
      d.buried_above[at(obs)][at(tid)] = -2;
    }
  }
  return tid;
}

bool has_second_draw_option(const TicketToRideData& d) {
  if (d.train_deck_size > 0 || d.discard_total() > 0) return true;
  for (int c = 0; c < kNumColors; ++c) {
    if (d.face_up_counts[at(c)] > 0) return true;
  }
  return false;
}

void decode_payment_action(ActionId action, int route_len, int* out_color, int* out_color_cards,
                           int* out_wilds) {
  if (action == kActPayAllWild) {
    *out_color = kColorWild;
    *out_color_cards = 0;
    *out_wilds = route_len;
    return;
  }
  if (action < kActPayColorWildBase || action >= kActPayAllWild) {
    throw std::invalid_argument("tickettoride: invalid payment action " + std::to_string(action));
  }
  const int off = action - kActPayColorWildBase;
  const int c = off / 6;
  const int w = off % 6;
  *out_color = c;
  *out_wilds = w;
  *out_color_cards = route_len - w;
}

void finalize_game(TicketToRideState& st) {
  auto& d = st.data;
  std::array<int, kNumPlayers> completed_cnt{0, 0};
  std::array<int, kNumPlayers> longest_len{0, 0};

  for (int p = 0; p < kNumPlayers; ++p) {
    int tvp = 0;
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.player_tickets[at(p)][at(t)] == 1) {
        const auto& td = kTickets[at(t)];
        if (are_cities_connected(d, p, td.city_a, td.city_b)) {
          tvp += td.points;
          completed_cnt[at(p)] += 1;
        } else {
          tvp -= td.points;
        }
      }
    }
    d.ticket_vp[at(p)] = tvp;
    longest_len[at(p)] = compute_longest_path(d, p);
  }

  const int max_longest = std::max(longest_len[0], longest_len[1]);
  for (int p = 0; p < kNumPlayers; ++p) {
    d.longest_bonus_vp[at(p)] =
        (max_longest > 0 && longest_len[at(p)] == max_longest) ? kLongestPathBonus : 0;
    d.final_vp[at(p)] = d.route_vp[at(p)] + d.ticket_vp[at(p)] + d.longest_bonus_vp[at(p)];
  }

  // Official tie-breaker hierarchy:
  //   1. Total VP
  //   2. Most completed destination tickets
  //   3. Longest continuous path bonus holder
  if (d.final_vp[0] != d.final_vp[1]) {
    d.winner = (d.final_vp[0] > d.final_vp[1]) ? 0 : 1;
  } else if (completed_cnt[0] != completed_cnt[1]) {
    d.winner = (completed_cnt[0] > completed_cnt[1]) ? 0 : 1;
  } else if (d.longest_bonus_vp[0] != d.longest_bonus_vp[1]) {
    d.winner = (d.longest_bonus_vp[0] > d.longest_bonus_vp[1]) ? 0 : 1;
  } else {
    d.winner = -1;
  }

  d.terminal = 1;
  d.acts_mask = {0, 0};
  d.pending_route = -1;
  d.pending_ticket_count = 0;

  // Reveal all players' destination tickets at game end.
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int t = 0; t < kNumTickets; ++t) {
      viz::reveal_slot(st, "player_tickets", {p, t});
    }
  }
}

void finish_turn(TicketToRideState& st, int actor, bool was_pass) {
  auto& d = st.data;
  d.pending_route = -1;
  d.pending_ticket_count = 0;

  if (was_pass) {
    d.consecutive_passes += 1;
    if (d.consecutive_passes >= kNumPlayers) {
      finalize_game(st);
      return;
    }
  } else {
    d.consecutive_passes = 0;
  }

  // Check game-end trigger and countdown.
  if (d.final_turns_left > 0) {
    d.final_turns_left -= 1;
    if (d.final_turns_left == 0) {
      finalize_game(st);
      return;
    }
  } else if (d.trains_left[at(actor)] <= kEndTriggerTrains) {
    // Each player (including triggerer) gets one final turn -> 2 turns remaining in 2p.
    d.final_turns_left = kNumPlayers;
  }

  const int next = 1 - actor;
  d.phase = kPhaseMainTurn;
  d.current_player = next;
  d.acts_mask = {static_cast<std::int8_t>(next == 0 ? 1 : 0),
                 static_cast<std::int8_t>(next == 1 ? 1 : 0)};
}

void apply_claim_payment(TicketToRideState& st, int actor, int r, ActionId pay_action,
                         std::mt19937_64& rng) {
  auto& d = st.data;
  const auto& rd = kRoutes[at(r)];
  int pay_color = 0, color_cards = 0, wilds = 0;
  decode_payment_action(pay_action, rd.length, &pay_color, &color_cards, &wilds);

  if (color_cards > 0) {
    if (pay_color < 0 || pay_color >= kNumColors ||
        d.hand_counts[at(actor)][at(pay_color)] < color_cards) {
      throw std::invalid_argument("tickettoride: insufficient color cards for payment");
    }
    d.hand_counts[at(actor)][at(pay_color)] -= static_cast<std::int8_t>(color_cards);
    d.discard_counts[at(pay_color)] += static_cast<std::int8_t>(color_cards);
  }
  if (wilds > 0) {
    if (d.hand_counts[at(actor)][kColorWild] < wilds) {
      throw std::invalid_argument("tickettoride: insufficient wild cards for payment");
    }
    d.hand_counts[at(actor)][kColorWild] -= static_cast<std::int8_t>(wilds);
    d.discard_counts[kColorWild] += static_cast<std::int8_t>(wilds);
  }
  d.hand_count[at(actor)] -= static_cast<std::int8_t>(rd.length);
  d.trains_left[at(actor)] -= static_cast<std::int8_t>(rd.length);
  d.route_owner[at(r)] = static_cast<std::int8_t>(actor);
  d.route_vp[at(actor)] += kRoutePoints[at(rd.length)];
  d.final_vp[at(actor)] = d.route_vp[at(actor)];

  // Official FAQ / BGA rule: if face-up display had fewer than 5 cards due to deck exhaustion,
  // replenish it immediately now that cards entered the discard pile.
  if (d.face_up_total() < kNumFaceUp && (d.train_deck_size > 0 || d.discard_total() > 0)) {
    refill_face_up(d, rng);
  }

  finish_turn(st, actor, false);
}

// Helper for exact Longest Trail DFS inside one connected component.
struct LocalEdge {
  int u;
  int v;
  int w;
};

void dfs_longest_trail(int u, std::uint64_t used_mask, int cur_len, int rem_weight,
                       const std::vector<std::vector<std::pair<int, int>>>& adj,
                       const std::vector<int>& edge_w, int* best) {
  if (cur_len > *best) *best = cur_len;
  if (cur_len + rem_weight <= *best) return;
  for (const auto& [nxt, ei] : adj[static_cast<std::size_t>(u)]) {
    const std::uint64_t bit = 1ULL << ei;
    if (used_mask & bit) continue;
    const int w = edge_w[static_cast<std::size_t>(ei)];
    dfs_longest_trail(nxt, used_mask | bit, cur_len + w, rem_weight - w, adj, edge_w, best);
  }
}

}  // namespace

bool is_route_open(const TicketToRideData& d, int r) {
  if (d.route_owner[at(r)] != -1) return false;
  const int twin = kRoutes[at(r)].twin_route;
  if (twin >= 0 && d.route_owner[at(twin)] != -1) return false;
  return true;
}

std::vector<ActionId> legal_payment_actions(const TicketToRideData& d, int p, int r) {
  std::vector<ActionId> out;
  const auto& rd = kRoutes[at(r)];
  if (!is_route_open(d, r)) return out;
  if (d.trains_left[at(p)] < rd.length) return out;

  const int L = rd.length;
  const int wilds = d.hand_counts[at(p)][kColorWild];

  if (rd.color != kColorGray) {
    const int c = rd.color;
    const int have = d.hand_counts[at(p)][at(c)];
    if (have + wilds < L) return out;
    const int min_w = std::max(0, L - have);
    const int max_w = std::min(L, wilds);
    for (int w = min_w; w <= max_w; ++w) {
      if (w == L) {
        out.push_back(kActPayAllWild);
      } else {
        out.push_back(make_pay_action(c, w));
      }
    }
    return out;
  }

  // Gray route: any color c with >= 1 card of color c, plus canonical AllWild if wilds >= L.
  for (int c = 0; c < kNumColors; ++c) {
    const int have = d.hand_counts[at(p)][at(c)];
    if (have <= 0 || have + wilds < L) continue;
    const int min_w = std::max(0, L - have);
    const int max_w = std::min(L - 1, wilds);
    for (int w = min_w; w <= max_w; ++w) {
      out.push_back(make_pay_action(c, w));
    }
  }
  if (wilds >= L) {
    out.push_back(kActPayAllWild);
  }
  return out;
}

int min_wilds_to_claim(const TicketToRideData& d, int p, int r) {
  const auto& rd = kRoutes[at(r)];
  if (!is_route_open(d, r) || d.trains_left[at(p)] < rd.length) return -1;
  const int L = rd.length;
  const int wilds = d.hand_counts[at(p)][kColorWild];
  if (rd.color != kColorGray) {
    const int have = d.hand_counts[at(p)][at(rd.color)];
    if (have + wilds < L) return -1;
    return std::max(0, L - have);
  }
  int best_have = 0;
  for (int c = 0; c < kNumColors; ++c) {
    best_have = std::max(best_have, static_cast<int>(d.hand_counts[at(p)][at(c)]));
  }
  if (best_have + wilds < L) return -1;
  return std::max(0, L - best_have);
}

int min_card_deficit(const TicketToRideData& d, int p, int r) {
  const auto& rd = kRoutes[at(r)];
  const int L = rd.length;
  const int wilds = d.hand_counts[at(p)][kColorWild];
  if (rd.color != kColorGray) {
    const int have = d.hand_counts[at(p)][at(rd.color)] + wilds;
    return std::max(0, L - have);
  }
  int best_have = 0;
  for (int c = 0; c < kNumColors; ++c) {
    best_have = std::max(best_have, static_cast<int>(d.hand_counts[at(p)][at(c)]));
  }
  return std::max(0, L - (best_have + wilds));
}

bool are_cities_connected(const TicketToRideData& d, int p, int city_a, int city_b) {
  if (city_a == city_b) return true;
  const auto& topo = map_topology();
  std::array<bool, kNumCities> vis{};
  std::array<int, kNumCities> q{};
  int head = 0, tail = 0;
  vis[at(city_a)] = true;
  q[at(tail++)] = city_a;
  while (head < tail) {
    const int u = q[at(head++)];
    for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
      const int r = topo.adj_routes[at(u)][at(i)];
      if (d.route_owner[at(r)] != p) continue;
      const auto& rd = kRoutes[at(r)];
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      if (v == city_b) return true;
      if (!vis[at(v)]) {
        vis[at(v)] = true;
        q[at(tail++)] = v;
      }
    }
  }
  return false;
}

std::array<int, kNumCities> player_components(const TicketToRideData& d, int p) {
  const auto& topo = map_topology();
  std::array<int, kNumCities> comp{};
  comp.fill(-1);
  int next_id = 0;
  std::array<int, kNumCities> q{};
  for (int start = 0; start < kNumCities; ++start) {
    if (comp[at(start)] != -1) continue;
    int head = 0, tail = 0;
    comp[at(start)] = next_id;
    q[at(tail++)] = start;
    while (head < tail) {
      const int u = q[at(head++)];
      for (int i = 0; i < topo.adj_count[at(u)]; ++i) {
        const int r = topo.adj_routes[at(u)][at(i)];
        if (d.route_owner[at(r)] != p) continue;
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

int compute_longest_path(const TicketToRideData& d, int p) {
  std::vector<LocalEdge> all_edges;
  all_edges.reserve(32);
  for (int r = 0; r < kNumRoutes; ++r) {
    if (d.route_owner[at(r)] == p) {
      const auto& rd = kRoutes[at(r)];
      all_edges.push_back({rd.city_a, rd.city_b, rd.length});
    }
  }
  if (all_edges.empty()) return 0;

  // Split into connected components of player's graph.
  const auto comp = player_components(d, p);
  std::array<std::vector<LocalEdge>, kNumCities> comp_edges;
  for (const auto& e : all_edges) {
    comp_edges[at(comp[at(e.u)])].push_back(e);
  }

  // Sort components by total weight descending for stronger upper-bound pruning.
  std::vector<int> comp_ids;
  for (int c = 0; c < kNumCities; ++c) {
    if (!comp_edges[at(c)].empty()) comp_ids.push_back(c);
  }
  auto comp_weight = [&](int cid) {
    int s = 0;
    for (const auto& e : comp_edges[at(cid)]) s += e.w;
    return s;
  };
  std::sort(comp_ids.begin(), comp_ids.end(),
            [&](int a, int b) { return comp_weight(a) > comp_weight(b); });

  int best = 0;
  for (int cid : comp_ids) {
    const auto& edges = comp_edges[at(cid)];
    const int total_w = comp_weight(cid);
    if (total_w <= best) break;

    // Remap vertices in this component to compact 0..V-1.
    std::array<int, kNumCities> vmap{};
    vmap.fill(-1);
    int V = 0;
    for (const auto& e : edges) {
      if (vmap[at(e.u)] < 0) vmap[at(e.u)] = V++;
      if (vmap[at(e.v)] < 0) vmap[at(e.v)] = V++;
    }
    const int E = static_cast<int>(edges.size());
    std::vector<std::vector<std::pair<int, int>>> adj(static_cast<std::size_t>(V));
    std::vector<int> edge_w(static_cast<std::size_t>(E));
    for (int i = 0; i < E; ++i) {
      const int u = vmap[at(edges[at(i)].u)];
      const int v = vmap[at(edges[at(i)].v)];
      const int w = edges[at(i)].w;
      adj[at(u)].push_back({v, i});
      adj[at(v)].push_back({u, i});
      edge_w[at(i)] = w;
    }

    // Fast Eulerian check: if <= 2 odd-degree vertices, entire component is a single trail!
    int odd_cnt = 0;
    for (int u = 0; u < V; ++u) {
      if (adj[at(u)].size() % 2 == 1) ++odd_cnt;
    }
    if (odd_cnt <= 2) {
      best = std::max(best, total_w);
      continue;
    }

    // Exact DFS over all start vertices (prefer odd-degree / degree-1 vertices first to raise best fast).
    std::vector<int> starts(static_cast<std::size_t>(V));
    for (int u = 0; u < V; ++u) starts[at(u)] = u;
    std::sort(starts.begin(), starts.end(), [&](int a, int b) {
      const bool oa = (adj[at(a)].size() % 2 == 1);
      const bool ob = (adj[at(b)].size() % 2 == 1);
      if (oa != ob) return oa;
      return adj[at(a)].size() < adj[at(b)].size();
    });

    for (int u : starts) {
      if (best == total_w) break;
      dfs_longest_trail(u, 0ULL, 0, total_w, adj, edge_w, &best);
    }
  }
  return best;
}

std::array<int, kNumCities> shortest_dists_from(const TicketToRideData& d, int p, int start_city,
                                                int forbidden_route) {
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
      int cost = -1;
      if (d.route_owner[at(r)] == p) {
        cost = 0;
      } else if (r != forbidden_route && is_route_open(d, r)) {
        const int twin = kRoutes[at(r)].twin_route;
        if (forbidden_route >= 0 && twin == forbidden_route) continue;
        cost = kRoutes[at(r)].length;
      }
      if (cost < 0) continue;
      const auto& rd = kRoutes[at(r)];
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) {
        dist[at(v)] = nd;
      }
    }
  }
  return dist;
}

std::array<int, kNumCities> min_turn_deficit_dists_from(const TicketToRideData& d, int p,
                                                        int start_city) {
  constexpr int kInf = 999;
  std::array<int, kNumCities> dist{};
  dist.fill(kInf);
  if (start_city < 0 || start_city >= kNumCities) return dist;
  const auto& topo = map_topology();
  std::array<bool, kNumCities> used{};
  dist[at(start_city)] = 0;
  const bool hand_visible = (d.hand_counts[at(p)][0] >= 0);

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
      if (d.route_owner[at(r)] == p) {
        cost = 0;
      } else if (is_route_open(d, r) && d.trains_left[at(p)] >= rd.length) {
        const int def = hand_visible ? min_card_deficit(d, p, r) : rd.length;
        cost = 2 + def;
      }
      if (cost < 0) continue;
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) {
        dist[at(v)] = nd;
      }
    }
  }
  return dist;
}

int shortest_remaining_trains(const TicketToRideData& d, int p, int city_a, int city_b,
                              std::array<std::int8_t, kNumRoutes>* out_route_on_path,
                              int forbidden_route) {
  constexpr int kInf = 999;
  if (city_a == city_b) return 0;
  if (!out_route_on_path) {
    return shortest_dists_from(d, p, city_a, forbidden_route)[at(city_b)];
  }
  const auto& topo = map_topology();
  std::array<int, kNumCities> dist{};
  dist.fill(kInf);
  std::array<int, kNumCities> prev_city{};
  prev_city.fill(-1);
  std::array<int, kNumCities> prev_route{};
  prev_route.fill(-1);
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
      int cost = -1;
      if (d.route_owner[at(r)] == p) {
        cost = 0;
      } else if (r != forbidden_route && is_route_open(d, r)) {
        const int twin = kRoutes[at(r)].twin_route;
        if (forbidden_route >= 0 && twin == forbidden_route) continue;
        cost = kRoutes[at(r)].length;
      }
      if (cost < 0) continue;
      const auto& rd = kRoutes[at(r)];
      const int v = (rd.city_a == u) ? rd.city_b : rd.city_a;
      const int nd = best + cost;
      if (nd < dist[at(v)]) {
        dist[at(v)] = nd;
        prev_city[at(v)] = u;
        prev_route[at(v)] = r;
      }
    }
  }

  if (dist[at(city_b)] < kInf) {
    int cur = city_b;
    while (cur != city_a && cur >= 0) {
      const int r = prev_route[at(cur)];
      if (r >= 0 && d.route_owner[at(r)] == -1) {
        (*out_route_on_path)[at(r)] = 1;
      }
      cur = prev_city[at(cur)];
    }
  }
  return dist[at(city_b)];
}

std::vector<ActionId> TicketToRideRules::legal_actions(const IGameState& state) const {
  const auto& st = checked_cast<TicketToRideState>(state);
  const auto& d = st.data;
  if (d.terminal) return {};

  const int actor = st.current_player();
  std::vector<ActionId> out;

  if (d.phase == kPhaseInitTickets) {
    // Must keep at least 2 of the 3 offered initial destination tickets: masks 3, 5, 6, 7.
    out.push_back(make_keep_mask_action(3));
    out.push_back(make_keep_mask_action(5));
    out.push_back(make_keep_mask_action(6));
    out.push_back(make_keep_mask_action(7));
    return out;
  }

  if (d.phase == kPhaseKeepTickets) {
    const int k = d.pending_ticket_count;
    const int max_mask = (1 << k) - 1;
    for (int m = 1; m <= max_mask; ++m) {
      out.push_back(make_keep_mask_action(m));
    }
    return out;
  }

  if (d.phase == kPhaseChoosePayment) {
    return legal_payment_actions(d, actor, d.pending_route);
  }

  if (d.phase == kPhaseDrawSecond) {
    // Can take any non-wild face-up color, or draw blind from deck/discard.
    for (int c = 0; c < kNumColors; ++c) {
      if (d.face_up_counts[at(c)] > 0) out.push_back(kActDrawFaceUpBase + c);
    }
    if (d.train_deck_size > 0 || d.discard_total() > 0) {
      out.push_back(kActDrawBlind);
    }
    return out;
  }

  // kPhaseMainTurn:
  // 1. Draw train cards (face-up colors including wild, or blind from deck).
  for (int c = 0; c < kNumCardTypes; ++c) {
    if (d.face_up_counts[at(c)] > 0) out.push_back(kActDrawFaceUpBase + c);
  }
  if (d.train_deck_size > 0 || d.discard_total() > 0) {
    out.push_back(kActDrawBlind);
  }

  // 2. Draw destination tickets (if ticket deck is non-empty).
  if (d.ticket_deck_size > 0) {
    out.push_back(kActDrawTickets);
  }

  // 3. Claim any open route the player has enough trains & cards for.
  for (int r = 0; r < kNumRoutes; ++r) {
    if (min_wilds_to_claim(d, actor, r) >= 0) {
      out.push_back(kActClaimRouteBase + r);
    }
  }

  // Degenerate deadlock safeguard: if no action is legal, allow Pass.
  if (out.empty()) {
    out.push_back(kActPass);
  }
  return out;
}

bool TicketToRideRules::validate_action(const IGameState& state, ActionId action) const {
  const auto actions = legal_actions(state);
  return std::find(actions.begin(), actions.end(), action) != actions.end();
}

ActionId TicketToRideRules::public_action(const IGameState& state_before, ActionId action) const {
  const auto& d = checked_cast<TicketToRideState>(state_before).data;
  if (d.phase == kPhaseInitTickets || d.phase == kPhaseKeepTickets) {
    return kHiddenCommitAction;
  }
  return action;
}

void TicketToRideRules::do_action_fast_impl(IGameState& state, ActionId action,
                                            std::mt19937_64& rng) const {
  auto& st = checked_cast<TicketToRideState>(state);
  auto& d = st.data;
  if (d.terminal) {
    throw std::invalid_argument("tickettoride: action on terminal state");
  }
  if (!validate_action(state, action)) {
    throw std::invalid_argument("tickettoride: illegal action " + std::to_string(action) +
                                " in phase " + std::to_string(d.phase));
  }

  const int actor = st.current_player();
  d.ply += 1;

  // ---- Phase 0: Simultaneous secret initial ticket selection (BGA turn order after) ----
  if (d.phase == kPhaseInitTickets) {
    const int mask = (action - kActKeepMaskBase) + 1;
    if (popcount3(mask) < kInitialTicketsMinKeep) {
      throw std::invalid_argument("tickettoride: must keep >= 2 initial tickets");
    }
    d.pending_commits[at(actor)] = static_cast<std::int8_t>(mask);

    // Check if any player still hasn't committed.
    const int other = 1 - actor;
    if (d.pending_commits[at(other)] == 0) {
      d.current_player = other;
      return;
    }

    // Both players committed -> Seal!
    for (int p = 0; p < kNumPlayers; ++p) {
      const int m = d.pending_commits[at(p)];
      int kept = 0;
      for (int i = 0; i < kInitialTicketsDealt; ++i) {
        const int tid = d.offered_tickets[at(p)][at(i)];
        if (tid < 0 || tid >= kNumTickets) {
          throw std::logic_error("tickettoride: missing offered initial ticket");
        }
        if (m & (1 << i)) {
          d.player_tickets[at(p)][at(tid)] = 1;
          d.buried_above[at(p)][at(tid)] = -1;
          ++kept;
        } else {
          push_ticket_to_bottom(d, tid, p);
        }
        d.offered_tickets[at(p)][at(i)] = -1;
      }
      d.ticket_count[at(p)] = static_cast<std::int8_t>(kept);
      d.pending_commits[at(p)] = 0;
    }

    // BGA rule: determine starting player AFTER both players have selected initial tickets!
    const int fp = (d.forced_first_player >= 0) ? static_cast<int>(d.forced_first_player)
                                                : static_cast<int>(rng() & 1ULL);
    d.first_player = static_cast<std::int8_t>(fp);
    d.phase = kPhaseMainTurn;
    d.current_player = fp;
    d.acts_mask = {static_cast<std::int8_t>(fp == 0 ? 1 : 0),
                   static_cast<std::int8_t>(fp == 1 ? 1 : 0)};
    return;
  }

  // ---- Phase 4: Keep drawn mid-game destination tickets ----
  if (d.phase == kPhaseKeepTickets) {
    const int mask = (action - kActKeepMaskBase) + 1;
    const int k = d.pending_ticket_count;
    int kept = 0;
    for (int i = 0; i < k; ++i) {
      const int tid = d.offered_tickets[at(actor)][at(i)];
      if (tid < 0 || tid >= kNumTickets) {
        throw std::logic_error("tickettoride: missing offered mid-game ticket");
      }
      if (mask & (1 << i)) {
        d.player_tickets[at(actor)][at(tid)] = 1;
        d.buried_above[at(actor)][at(tid)] = -1;
        ++kept;
      } else {
        push_ticket_to_bottom(d, tid, actor);
      }
      d.offered_tickets[at(actor)][at(i)] = -1;
    }
    d.ticket_count[at(actor)] += static_cast<std::int8_t>(kept);
    const int obs = 1 - actor;
    const std::int8_t new_status = (kept == k) ? -3 : -4;
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.buried_above[at(obs)][at(t)] == -2) {
        d.buried_above[at(obs)][at(t)] = new_status;
      }
    }
    finish_turn(st, actor, false);
    return;
  }

  // ---- Phase 3: Choose payment combination for pending_route ----
  if (d.phase == kPhaseChoosePayment) {
    const int r = d.pending_route;
    apply_claim_payment(st, actor, r, action, rng);
    return;
  }

  // ---- Phase 2: Draw second train card ----
  if (d.phase == kPhaseDrawSecond) {
    if (action >= kActDrawFaceUpBase && action < kActDrawFaceUpBase + kNumColors) {
      const int c = action - kActDrawFaceUpBase;
      d.face_up_counts[at(c)] -= 1;
      d.hand_counts[at(actor)][at(c)] += 1;
      d.hand_count[at(actor)] += 1;
      refill_face_up(d, rng);
    } else if (action == kActDrawBlind) {
      const int c = draw_one_train_card(d, rng);
      if (c < 0) throw std::logic_error("tickettoride: draw blind on empty deck+discard");
      d.hand_counts[at(actor)][at(c)] += 1;
      d.hand_count[at(actor)] += 1;
    } else {
      throw std::invalid_argument("tickettoride: invalid second-draw action");
    }
    finish_turn(st, actor, false);
    return;
  }

  // ---- Phase 1: Main turn ----
  if (action == kActPass) {
    finish_turn(st, actor, true);
    return;
  }

  if (action >= kActDrawFaceUpBase && action < kActDrawFaceUpBase + kNumCardTypes) {
    const int c = action - kActDrawFaceUpBase;
    d.face_up_counts[at(c)] -= 1;
    d.hand_counts[at(actor)][at(c)] += 1;
    d.hand_count[at(actor)] += 1;
    refill_face_up(d, rng);
    if (c == kColorWild || !has_second_draw_option(d)) {
      finish_turn(st, actor, false);
    } else {
      d.phase = kPhaseDrawSecond;
    }
    return;
  }

  if (action == kActDrawBlind) {
    const int c = draw_one_train_card(d, rng);
    if (c < 0) throw std::logic_error("tickettoride: draw blind on empty deck+discard");
    d.hand_counts[at(actor)][at(c)] += 1;
    d.hand_count[at(actor)] += 1;
    if (!has_second_draw_option(d)) {
      finish_turn(st, actor, false);
    } else {
      d.phase = kPhaseDrawSecond;
    }
    return;
  }

  if (action == kActDrawTickets) {
    const int k = std::min(kMidgameTicketsDealt, static_cast<int>(d.ticket_deck_size));
    if (k <= 0) throw std::invalid_argument("tickettoride: ticket deck empty");
    d.offered_tickets[at(actor)].fill(-1);
    for (int i = 0; i < k; ++i) {
      const int tid = pop_ticket_from_top(d, actor);
      d.offered_tickets[at(actor)][at(i)] = static_cast<std::int8_t>(tid);
    }
    // Sort offered tickets ascending so mask bits match canonical card order.
    std::sort(d.offered_tickets[at(actor)].begin(), d.offered_tickets[at(actor)].begin() + k);
    d.pending_ticket_count = static_cast<std::int8_t>(k);
    d.phase = kPhaseKeepTickets;
    return;
  }

  if (action >= kActClaimRouteBase && action < kActClaimRouteBase + kNumRoutes) {
    const int r = action - kActClaimRouteBase;
    const auto payments = legal_payment_actions(d, actor, r);
    if (payments.empty()) {
      throw std::invalid_argument("tickettoride: cannot claim route " + std::to_string(r));
    }
    if (payments.size() == 1) {
      apply_claim_payment(st, actor, r, payments[0], rng);
    } else {
      d.pending_route = static_cast<std::int8_t>(r);
      d.phase = kPhaseChoosePayment;
    }
    return;
  }

  throw std::invalid_argument("tickettoride: unhandled action " + std::to_string(action));
}

void TicketToRideRules::undo_action_impl(IGameState& /*state*/, const UndoToken& /*token*/) const {
  throw std::logic_error("tickettoride does not support deterministic undo");
}

}  // namespace board_ai::tickettoride
