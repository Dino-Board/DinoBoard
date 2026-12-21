#include "burgundy_rule_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>

#include "../burgundy_rules.h"

namespace board_ai::burgundy {

namespace {

inline size_t at(int i) { return static_cast<size_t>(i); }

// Evaluate starting castle placement on ANY of the 10 BGA boards during kPendChooseStartCastle.
// Considers:
//   - geometric hubness (interior 6-neighbor castles open far more branches than corners)
//   - adjacent distinct regions & 1-2 hex fast-scoring areas (Phase A 10 VP bonus!)
//   - adjacent mines (5-phase income), ships (turn order), castles (tempo), and large pastures
//   - synergy with visible Phase A regular/black depot tiles
float eval_start_castle_hex(const BurgundyData& d, int seat, int hex) {
  const auto& topo = board_topology(d.board_for(seat));
  const int ncnt = topo.neighbor_count[at(hex)];
  float score = 0.75f * static_cast<float>(ncnt);

  // Count Phase A depot availability per color
  std::array<int, kNumColors> avail{};
  for (int s = 0; s < kTotalDepotSlots; ++s) {
    int tid = d.depot_tiles[at(s)];
    if (tid >= 0) avail[at(tile_color(tid))] += 1;
  }
  for (int s = 0; s < kBlackSlots2P; ++s) {
    int tid = d.black_tiles[at(s)];
    if (tid >= 0) avail[at(tile_color(tid))] += 1;
  }

  uint32_t seen_regs = 0;
  for (int i = 0; i < ncnt; ++i) {
    int nh = topo.neighbors[at(hex)][at(i)];
    const auto& nhd = topo.hexes[at(nh)];
    int rsz = topo.region_size[at(nhd.region)];
    bool new_reg = ((seen_regs & (uint32_t{1} << nhd.region)) == 0);
    seen_regs |= (uint32_t{1} << nhd.region);

    if (new_reg) {
      score += 0.65f;
      // Fast Phase A/B region completion potential!
      if (rsz == 1) score += 2.6f;
      else if (rsz == 2) score += 1.45f;
      else if (rsz == 3) score += 0.65f;
    }

    // High-tempo early tile colors next to starting castle
    if (nhd.color == kColMine && avail[kColMine] > 0) score += 1.35f;
    else if (nhd.color == kColCastle && avail[kColCastle] > 0) score += 1.55f;
    else if (nhd.color == kColShip && avail[kColShip] > 0) score += 1.10f;
    else if (nhd.color == kColKnowledge && avail[kColKnowledge] > 0) score += 0.75f;
    else if (nhd.color == kColBuilding && avail[kColBuilding] > 0) score += 0.65f;
    else if (nhd.color == kColLivestock && avail[kColLivestock] > 0) {
      score += (rsz >= 4) ? 0.95f : 0.55f;
    }

    // 2-step reachability bonus (neighbors of neighbors that are 1-hex mines/castles)
    int n2cnt = topo.neighbor_count[at(nh)];
    for (int j = 0; j < n2cnt; ++j) {
      int n2h = topo.neighbors[at(nh)][at(j)];
      if (n2h == hex) continue;
      const auto& n2hd = topo.hexes[at(n2h)];
      if (topo.region_size[at(n2hd.region)] == 1) score += 0.20f;
      if (n2hd.color == kColMine) score += 0.15f;
    }
  }

  // Slight preference if starting castle itself is part of a 2-3 hex castle region (reduces remaining needed!)
  int own_rsz = topo.region_size[at(topo.hexes[at(hex)].region)];
  if (own_rsz == 2) score += 1.25f;
  else if (own_rsz == 3) score += 0.80f;

  (void)seat;
  return score;
}

float eval_stored_tile_value(const BurgundyData& d, int seat, int tid) {
  if (tid < 0) return 0.0f;
  const auto& ps = d.players[at(seat)];
  const auto& topo = board_topology(d.board_for(seat));
  const int col = tile_color(tid);
  const float rem_phases = static_cast<float>(kNumPhases - d.phase);  // 5..1
  const float rem_rounds = static_cast<float>((kNumPhases - d.phase) * kNumRounds - d.round);

  uint64_t cmask = topo.color_mask[at(col)];
  int rem_color_hexes = kColorTotalHexes[at(col)] - __builtin_popcountll(ps.filled_mask & cmask);
  if (rem_color_hexes <= 0) return -3.5f;

  bool on_frontier = false;
  bool any_valid_ever = false;
  bool closes_region = false;
  for (int h = 0; h < kNumHexes; ++h) {
    if (ps.duchy[at(h)] >= 0 || topo.hexes[at(h)].color != col) continue;
    bool dup = false;
    if (col == kColBuilding && !ps.has_k(1)) {
      uint64_t rmask = topo.region_mask[at(topo.hexes[at(h)].region)] & ps.filled_mask;
      while (rmask) {
        int oh = __builtin_ctzll(rmask);
        rmask &= (rmask - 1);
        if (ps.duchy[at(oh)] == tid) { dup = true; break; }
      }
    }
    if (dup) continue;
    any_valid_ever = true;
    if (BurgundyRules::can_place_tile_on_hex(ps, d.board_for(seat), tid, h)) {
      on_frontier = true;
      int reg = topo.hexes[at(h)].region;
      int filled = __builtin_popcountll(ps.filled_mask & topo.region_mask[at(reg)]);
      if (filled + 1 == topo.region_size[at(reg)]) closes_region = true;
    }
  }
  if (!any_valid_ever) return -3.5f;

  float val = 2.4f;
  if (col == kColCastle) {
    val = 5.4f + 0.25f * rem_phases;
  } else if (col == kColShip) {
    val = 3.8f + 0.30f * rem_phases;
  } else if (col == kColMine) {
    val = (0.75f + (ps.has_k(2) ? 0.35f : 0.0f)) * rem_phases + 1.8f;
  } else if (col == kColLivestock) {
    int anim = tile_animal(tid);
    int cnt = tile_animal_count(tid);
    int best_existing_same = 0;
    for (int r = 0; r < topo.num_regions; ++r) {
      if (topo.region_color[at(r)] != kColLivestock) continue;
      uint64_t rmask = topo.region_mask[at(r)];
      if ((ps.filled_mask & rmask) == rmask) continue;  // full pasture
      uint64_t filled_in_r = rmask & ps.filled_mask;
      int same = 0;
      while (filled_in_r) {
        int oh = __builtin_ctzll(filled_in_r);
        filled_in_r &= (filled_in_r - 1);
        if (tile_animal(ps.duchy[at(oh)]) == anim) same += tile_animal_count(ps.duchy[at(oh)]);
      }
      if (same > best_existing_same) best_existing_same = same;
    }
    val = 1.6f + 0.50f * static_cast<float>(cnt + best_existing_same);
    if (ps.has_k(7)) val += 0.7f;
    if (ps.has_k(24) && best_existing_same == 0) val += 1.4f;
  } else if (col == kColBuilding) {
    int b = tile_building(tid);
    switch (b) {
      case kBldTownHall:      val = 4.4f; break;
      case kBldBoardingHouse: val = 4.0f; break;
      case kBldChurch:        val = 3.7f; break;
      case kBldCarpenter:     val = 3.6f; break;
      case kBldMarket:        val = 3.5f; break;
      case kBldBank:          val = 3.6f; break;
      case kBldWarehouse:     val = 3.2f + 0.45f * static_cast<float>(ps.goods_color_count()); break;
      case kBldWatchtower:    val = 4.1f; break;
      default: break;
    }
    for (int i = 0; i < 8; ++i) {
      if (kKnowledge16To23Building[at(i)] == b && ps.has_k(16 + i)) val += 1.5f;
    }
  } else if (col == kColKnowledge) {
    int k = tile_knowledge(tid);
    if (k <= 14) {
      float mult = std::max(0.20f, rem_rounds / 25.0f);
      float base_k = 3.8f;
      if (k == 8 || k == 12) base_k = 5.6f;
      else if (k == 3 || k == 1) base_k = 4.6f;
      else if (k == 6) base_k = d.is_1st_edition ? 3.2f : 4.6f;
      else if (k == 2) base_k = 2.8f + 1.2f * ps.mines_count;
      val = 1.8f + base_k * mult;
    } else {
      PlayerState tmp = ps;
      tmp.knowledge_mask = (uint32_t{1} << (k - 1));
      float cur_vp = static_cast<float>(BurgundyRules::compute_endgame_knowledge_vp(tmp, d.is_1st_edition));
      val = 2.0f + 0.40f * cur_vp + 0.35f * rem_phases;
    }
  }

  int col_filled = __builtin_popcountll(ps.filled_mask & cmask);
  int col_rem = kColorTotalHexes[at(col)] - col_filled;
  if (col_rem == 1 && d.color_bonus_claimed[at(col)] == 0) val += 0.9f;
  if (on_frontier) {
    val += closes_region ? 0.85f : 0.35f;
  } else {
    val *= 0.68f;
  }
  val *= 0.78f;

  if (rem_rounds <= 1.0f) {
    val *= (d.current_player == seat && (d.dice[at(seat)][0] > 0 || d.dice[at(seat)][1] > 0 || d.free_actions > 0)) ? 0.55f : 0.0f;
  } else if (rem_rounds <= 2.0f) {
    val *= 0.65f;
  }
  return val;
}

float evaluate_single_player(const BurgundyData& d, int seat) {
  const auto& ps = d.players[at(seat)];
  const auto& opp = d.players[at(1 - seat)];
  const auto& topo = board_topology(d.board_for(seat));

  if (d.terminal) {
    float v = static_cast<float>(ps.vp);
    // BGA / German original tie-breaker: MORE empty spaces wins!
    v += 0.01f * static_cast<float>(ps.empty_hex_count());
    v -= 0.0001f * static_cast<float>(ps.bridge_pos * 10 + ps.bridge_prio);
    return v;
  }

  const float rem_phases = static_cast<float>(kNumPhases - d.phase);
  const float rem_rounds = static_cast<float>((kNumPhases - d.phase) * kNumRounds - d.round);
  const float progress = 1.0f - (rem_rounds / 25.0f);

  float score = static_cast<float>(ps.vp);
  score += static_cast<float>(BurgundyRules::compute_endgame_knowledge_vp(ps, d.is_1st_edition));

  float silver_val = 1.0f + 0.20f * (rem_rounds / 25.0f);
  float worker_val = 0.5f + 0.38f * (rem_rounds / 25.0f) * (ps.has_k(8) ? 1.30f : 1.0f);
  float eff_silver = (ps.silver <= 2) ? static_cast<float>(ps.silver) * silver_val
                                      : 2.0f * silver_val + static_cast<float>(ps.silver - 2) * 1.02f;
  float eff_workers = (ps.workers <= 4) ? static_cast<float>(ps.workers) * worker_val
                                        : 4.0f * worker_val + static_cast<float>(ps.workers - 4) * 0.52f;
  score += eff_silver + eff_workers;

  for (int c = 0; c < kNumGoodsColors; ++c) {
    int cnt = ps.goods[at(c)];
    if (cnt > 0) {
      float per_tile = (rem_rounds > 1.0f) ? (1.35f + (ps.has_k(25) ? 0.45f : 0.0f)) : 1.0f;
      score += static_cast<float>(cnt) * per_tile;
      if (cnt >= 2 && rem_rounds > 1.0f) score += 0.25f * static_cast<float>(cnt - 1);
      if (ps.has_k(15) && ps.sold_goods[at(c)] == 0 && rem_rounds > 1.0f) score += (d.is_1st_edition ? 1.05f : 0.7f);
    }
  }

  float mine_income_per_phase = silver_val + (ps.has_k(2) ? worker_val : 0.0f);
  score += static_cast<float>(ps.mines_count) * rem_phases * mine_income_per_phase * 0.95f;

  bool ahead = (ps.bridge_pos > opp.bridge_pos) ||
               (ps.bridge_pos == opp.bridge_pos && ps.bridge_prio > opp.bridge_prio);
  float bridge_diff = static_cast<float>(ps.bridge_pos - opp.bridge_pos);
  score += (ahead ? 1.5f : 0.0f) * (rem_rounds / 25.0f) + 0.65f * bridge_diff * (rem_rounds / 25.0f);

  float k_mult = std::max(0.0f, (rem_rounds - 1.0f) / 25.0f);
  if (ps.has_k(1))  score += 5.0f * k_mult;
  if (ps.has_k(3))  score += 7.0f * k_mult;
  if (ps.has_k(4))  score += 6.0f * k_mult;
  if (ps.has_k(5))  score += 5.5f * k_mult;
  if (ps.has_k(6))  score += (d.is_1st_edition ? 4.5f : 7.5f) * k_mult;
  if (ps.has_k(7))  score += 6.0f * k_mult;
  if (ps.has_k(8))  score += 10.5f * k_mult;
  if (ps.has_k(9))  score += 6.0f * k_mult;
  if (ps.has_k(10)) score += 5.5f * k_mult;
  if (ps.has_k(11)) score += 6.0f * k_mult;
  if (ps.has_k(12)) score += 9.0f * k_mult;
  if (ps.has_k(13)) score += 3.5f * k_mult;
  if (ps.has_k(14)) score += 4.5f * k_mult;

  int filled_total = std::max(0, static_cast<int>(__builtin_popcountll(ps.filled_mask)) - 1);
  score += static_cast<float>(filled_total) * (4.5f - 0.5f * progress);

  for (int reg = 0; reg < topo.num_regions; ++reg) {
    int sz = topo.region_size[at(reg)];
    int filled = __builtin_popcountll(ps.filled_mask & topo.region_mask[at(reg)]);
    if (filled == 0 || filled == sz) continue;
    int rem = sz - filled;
    float exp_phase_bonus = std::max(2.0f, static_cast<float>(kPhaseBonus[at(d.phase)]) - 1.35f * static_cast<float>(rem - 1));
    float target_vp = static_cast<float>(kAreaPoints[at(sz)]) + exp_phase_bonus;
    float frac = static_cast<float>(filled) / static_cast<float>(sz);
    float completion_prob = std::min(1.0f, rem_rounds / (1.5f * static_cast<float>(rem) + 0.3f));
    score += target_vp * std::pow(frac, 1.45f) * completion_prob * 0.85f;
  }

  for (int col = 0; col < kNumColors; ++col) {
    if (d.color_bonus_claimed[at(col)] >= 2) continue;
    uint64_t cmask = topo.color_mask[at(col)];
    int tot = kColorTotalHexes[at(col)];
    int my_filled = __builtin_popcountll(ps.filled_mask & cmask);
    int my_rem = tot - my_filled;
    if (my_rem <= 0) continue;
    int opp_filled = __builtin_popcountll(opp.filled_mask & cmask);
    int opp_rem = tot - opp_filled;
    float reward = (d.color_bonus_claimed[at(col)] == 0) ? 5.0f : 2.0f;
    if (ps.has_k(26)) reward += (d.is_1st_edition ? 2.0f : 3.0f);
    float frac = static_cast<float>(my_filled) / static_cast<float>(tot);
    float race_factor = (my_rem < opp_rem) ? 1.25f : (my_rem == opp_rem ? 0.95f : 0.60f);
    if (static_cast<float>(my_rem) * 1.5f <= rem_rounds + 2.0f) {
      score += reward * std::pow(frac, 1.55f) * race_factor * 0.80f;
    }
  }

  int st_cnt = 0;
  for (int s = 0; s < kStorageCap; ++s) {
    if (ps.storage[at(s)] >= 0) {
      ++st_cnt;
      score += eval_stored_tile_value(d, seat, ps.storage[at(s)]);
    }
  }
  if (st_cnt == 3) score -= 0.75f;

  if (d.current_player == seat) {
    int rem_dice = (d.dice[at(seat)][0] > 0 ? 1 : 0) + (d.dice[at(seat)][1] > 0 ? 1 : 0);
    score += static_cast<float>(rem_dice) * 2.50f + static_cast<float>(d.free_actions) * 5.8f;
  }

  uint64_t frontier_mask = 0;
  uint64_t fm = ps.filled_mask;
  while (fm) {
    int h = __builtin_ctzll(fm);
    fm &= (fm - 1);
    frontier_mask |= topo.neighbor_mask[at(h)];
  }
  frontier_mask &= ~ps.filled_mask;
  int frontier_cnt = __builtin_popcountll(frontier_mask);
  score += static_cast<float>(frontier_cnt) * 0.25f * (1.0f - progress);

  return score;
}

float eval_after_action(BurgundyState& st, const IGameRules& rules, int root_seat, int depth_left) {
  if (st.data.terminal || depth_left <= 0 || st.data.current_player != root_seat || st.data.pending_len == 0) {
    return evaluate_burgundy_position(st.data, root_seat);
  }
  auto legals = rules.legal_actions(st);
  if (legals.empty()) return evaluate_burgundy_position(st.data, root_seat);

  float best = -std::numeric_limits<float>::infinity();
  for (ActionId a : legals) {
    UndoToken tok = rules.do_action_deterministic(st, a);
    float v = eval_after_action(st, rules, root_seat, depth_left - 1);
    rules.undo_action(st, tok);
    if (v > best) best = v;
  }
  return best;
}

}  // namespace

float evaluate_burgundy_position(const BurgundyData& d, int seat) {
  if (d.terminal) {
    if (d.winner == seat) return 1000.0f + static_cast<float>(d.players[at(seat)].vp - d.players[at(1 - seat)].vp);
    return -1000.0f + static_cast<float>(d.players[at(seat)].vp - d.players[at(1 - seat)].vp);
  }
  float my_v = evaluate_single_player(d, seat);
  float opp_v = evaluate_single_player(d, 1 - seat);
  return my_v - 0.88f * opp_v;
}

HeuristicResult BurgundyRuleHeuristic::pick(
    IGameState& state, const IBeliefTracker* /*belief*/,
    const IGameRules& rules, uint64_t seed) const {
  auto& st = static_cast<BurgundyState&>(state);
  const auto& d = st.data;
  const int me = d.current_player;
  std::vector<ActionId> legals = rules.legal_actions(state);
  HeuristicResult res;
  if (legals.empty()) return res;
  if (legals.size() == 1) {
    res.actions.push_back(legals[0]);
    res.scores.push_back(1.0);
    return res;
  }

  std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
  std::uniform_real_distribution<double> jitter(-0.02, 0.02);

  const int n = static_cast<int>(legals.size());
  res.actions = legals;
  res.scores.resize(at(n), 0.0);

  // Dedicated starting castle placement heuristic across all 10 boards!
  if (d.top_pending().kind == kPendChooseStartCastle) {
    for (int i = 0; i < n; ++i) {
      int h = legals[at(i)] - kActPlaceHexBase;
      res.scores[at(i)] = static_cast<double>(eval_start_castle_hex(d, me, h)) + jitter(rng);
    }
    return res;
  }

  BurgundyState sim = st;
  sim.undo_stack.clear();

  for (int i = 0; i < n; ++i) {
    const ActionId a = legals[at(i)];
    sim.data = d;
    sim.undo_stack.clear();
    rules.do_action_deterministic(sim, a);
    double val = eval_after_action(sim, rules, me, /*depth=*/4);

    if (!sim.data.terminal && sim.data.current_player == me && sim.data.pending_len == 0 && sim.data.free_actions > 0) {
      auto fl = rules.legal_actions(sim);
      double best_f = -1e9;
      for (ActionId fa : fl) {
        UndoToken tok = rules.do_action_deterministic(sim, fa);
        double fv = eval_after_action(sim, rules, me, 2);
        rules.undo_action(sim, tok);
        if (fv > best_f) best_f = fv;
      }
      if (best_f > -1e8) val = best_f;
    }

    if (a == kActSkipOrEnd) {
      val -= 0.15;
    } else if (a >= kActDiscardStorageBase && a < kActDiscardStorageBase + kStorageCap) {
      val -= 0.45;
    }

    res.scores[at(i)] = val + jitter(rng);
  }
  return res;
}

}  // namespace board_ai::burgundy
