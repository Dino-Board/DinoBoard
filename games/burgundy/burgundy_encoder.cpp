#include "burgundy_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <stdexcept>

#include "burgundy_rules.h"
#include "burgundy_state.h"

namespace board_ai::burgundy {

namespace {

inline size_t at(int i) { return static_cast<size_t>(i); }
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline int worker_dist(int a, int b) { int d = std::abs(a - b); return std::min(d, 6 - d); }

// Inverse map: building 0..7 -> 1-based knowledge id 16..23
inline int building_to_knowledge_1based(int bld) {
  for (int i = 0; i < 8; ++i) {
    if (kKnowledge16To23Building[at(i)] == bld) return 16 + i;
  }
  return 0;
}

// Compute frontier bitmask (empty hexes adjacent to at least one filled hex) in O(popcount)
inline uint64_t compute_frontier_mask(const PlayerState& ps, const BoardTopology& topo) {
  uint64_t m = ps.filled_mask;
  uint64_t adj = 0;
  while (m) {
    int h = __builtin_ctzll(m);
    m &= (m - 1);
    adj |= topo.neighbor_mask[at(h)];
  }
  return adj & (~ps.filled_mask);
}

// Precomputed per-player board aggregates (single O(37) pass)
struct PlayerBoardSummary {
  uint64_t frontier_mask = 0;
  std::array<int, kNumBuildings> bld_count{};
  std::array<int, kNumAnimals> anim_heads{};
  std::array<uint8_t, kMaxRegions> reg_bld_mask{};
  std::array<std::array<int, kNumAnimals>, kMaxRegions> reg_anim_heads{};
  std::array<std::array<int, kNumAnimals>, kMaxRegions> reg_anim_tiles{};
  int done_regs = 0;
};

PlayerBoardSummary summarize_player_board(const PlayerState& ps, const BoardTopology& topo) {
  PlayerBoardSummary s;
  s.frontier_mask = compute_frontier_mask(ps, topo);
  uint64_t m = ps.filled_mask;
  while (m) {
    int h = __builtin_ctzll(m);
    m &= (m - 1);
    int tid = ps.duchy[at(h)];
    if (tid < 0) continue;
    int col = tile_color(tid);
    int reg = topo.hexes[at(h)].region;
    if (col == kColBuilding) {
      int b = tile_building(tid);
      if (b >= 0 && b < kNumBuildings) {
        ++s.bld_count[at(b)];
        s.reg_bld_mask[at(reg)] |= static_cast<uint8_t>(1u << b);
      }
    } else if (col == kColLivestock) {
      int a = tile_animal(tid);
      int cnt = tile_animal_count(tid);
      if (a >= 0 && a < kNumAnimals) {
        s.anim_heads[at(a)] += cnt;
        s.reg_anim_heads[at(reg)][at(a)] += cnt;
        ++s.reg_anim_tiles[at(reg)][at(a)];
      }
    }
  }
  for (int r = 0; r < topo.num_regions; ++r) {
    uint64_t rm = topo.region_mask[at(r)];
    if ((ps.filled_mask & rm) == rm) ++s.done_regs;
  }
  return s;
}

// Compute how many die faces 1..6 a player can match with 0 workers (from storage placements or goods sales)
float compute_dice_coverage(const PlayerState& ps, int board_id, uint64_t frontier_mask) {
  const auto& topo = board_topology(board_id);
  int covered = 0;
  for (int die = 1; die <= 6; ++die) {
    bool ok = (ps.goods[at(die - 1)] > 0);
    if (!ok) {
      for (int s = 0; s < kStorageCap && !ok; ++s) {
        int tid = ps.storage[at(s)];
        if (tid < 0) continue;
        uint64_t cand = frontier_mask & topo.color_mask[at(tile_color(tid))];
        while (cand) {
          int h = __builtin_ctzll(cand);
          cand &= (cand - 1);
          if (BurgundyRules::can_place_tile_on_hex(ps, board_id, tid, h) &&
              BurgundyRules::placement_workers_needed(ps, tid, h, die, false) == 0) {
            ok = true;
            break;
          }
        }
      }
    }
    if (ok) ++covered;
  }
  return static_cast<float>(covered) / 6.0f;
}

// Compute current / potential value of a knowledge tile for a given player (normalized ~0..1)
float estimate_knowledge_value(const PlayerState& ps, int k_1based, int phase,
                               bool is_1st_edition = false) {
  if (k_1based < 1 || k_1based > kNumKnowledge) return 0.0f;
  float rem_phases = static_cast<float>(kNumPhases - phase);  // 5..1
  if (k_1based <= 14) {
    float base = 0.0f;
    switch (k_1based) {
      case 1: base = 0.14f; break;
      case 2: base = 0.12f * (1.0f + 0.5f * ps.mines_count); break;
      case 3: base = 0.16f; break;
      case 4: base = 0.14f; break;
      case 5: base = 0.14f; break;
      case 6: base = is_1st_edition ? 0.10f : 0.16f; break;
      case 7: base = 0.14f; break;
      case 8: base = 0.20f; break;
      case 9: base = 0.13f; break;
      case 10: base = 0.12f; break;
      case 11: base = 0.13f; break;
      case 12: base = 0.18f; break;
      case 13: base = 0.08f; break;
      case 14: base = 0.11f; break;
      default: break;
    }
    return clampf(base * rem_phases, 0.0f, 1.0f);
  }
  PlayerState tmp = ps;
  tmp.knowledge_mask = (uint32_t{1} << (k_1based - 1));
  float cur_vp = static_cast<float>(BurgundyRules::compute_endgame_knowledge_vp(tmp, is_1st_edition));
  return clampf((cur_vp + 0.8f * rem_phases) / 20.0f, 0.0f, 1.0f);
}

// Edition-sensitive delta in [-1, 1] for knowledge #6, #15, #26 (0 for all other tiles)
inline float compute_tile_edition_vp_delta(int tid, const PlayerState& ps, int phase,
                                           bool is_1st_edition) {
  if (tid < 0 || tile_color(tid) != kColKnowledge) return 0.0f;
  const int k = tile_knowledge(tid);
  const float rem = static_cast<float>(kNumPhases - phase);
  if (k == 6) return is_1st_edition ? -0.5f : 0.5f;
  if (k == 15) {
    int sold_types = 0;
    for (int c = 0; c < kNumGoodsColors; ++c) {
      if (ps.sold_goods[at(c)] > 0) ++sold_types;
    }
    float scale = clampf((static_cast<float>(sold_types) + 0.5f * rem) / 6.0f, 0.0f, 1.0f);
    return (is_1st_edition ? 1.0f : -1.0f) * scale;
  }
  if (k == 26) {
    float scale = clampf((static_cast<float>(ps.bonus_tiles_count) + 0.3f * rem) / 4.0f, 0.0f, 1.0f);
    return (is_1st_edition ? -1.0f : 1.0f) * scale;
  }
  return 0.0f;
}

inline bool is_edition_sensitive_tile(int tid) {
  if (tid < 0 || tile_color(tid) != kColKnowledge) return false;
  int k = tile_knowledge(tid);
  return k == 6 || k == 15 || k == 26;
}

// Fast bitmask-accelerated tile fit & immediate VP preview
struct TileEvalResult {
  int legal_hexes = 0;
  int best_vp = 0;
  bool completes_area = false;
  bool completes_color_bonus = false;
  int best_place_w_for_die = 99;  // if die > 0 passed
};

TileEvalResult eval_tile_fast(const BurgundyData& d, int seat, int tid,
                              uint64_t frontier_mask, int place_die = 0) {
  TileEvalResult res;
  if (tid < 0) return res;
  const auto& ps = d.players[at(seat)];
  const int p_bid = d.board_for(seat);
  const auto& topo = board_topology(p_bid);
  const int col = tile_color(tid);
  uint64_t cand = frontier_mask & topo.color_mask[at(col)];
  uint64_t col_mask = topo.color_mask[at(col)];
  while (cand) {
    int h = __builtin_ctzll(cand);
    cand &= (cand - 1);
    if (!BurgundyRules::can_place_tile_on_hex(ps, p_bid, tid, h)) continue;
    ++res.legal_hexes;
    int vp = BurgundyRules::preview_placement_immediate_vp(d, seat, tid, h);
    if (vp > res.best_vp) res.best_vp = vp;
    uint64_t new_mask = ps.filled_mask | (uint64_t{1} << h);
    uint64_t reg_mask = topo.region_mask[at(topo.hexes[at(h)].region)];
    if ((new_mask & reg_mask) == reg_mask) res.completes_area = true;
    if ((new_mask & col_mask) == col_mask && d.color_bonus_claimed[at(col)] < 2) {
      res.completes_color_bonus = true;
    }
    if (place_die > 0) {
      int w = BurgundyRules::placement_workers_needed(ps, tid, h, place_die, false);
      if (w < res.best_place_w_for_die) res.best_place_w_for_die = w;
    }
  }
  return res;
}

// V1 20-dim tile identity helper (preserved verbatim for BurgundyTokenEncoderV1)
void write_tile_identity_v1(float* f, int off, int tid, const PlayerState& me_ps, int phase,
                            bool is_1st_edition = false) {
  if (tid < 0) return;
  int col = tile_color(tid);
  if (col >= 0 && col < kNumColors) f[off + col] = 1.0f;
  if (col == kColBuilding) {
    int b = tile_building(tid);
    if (b >= 0 && b < kNumBuildings) f[off + 6 + b] = 1.0f;
  } else if (col == kColLivestock) {
    int a = tile_animal(tid);
    if (a >= 0 && a < kNumAnimals) f[off + 14 + a] = 1.0f;
    f[off + 18] = static_cast<float>(tile_animal_count(tid)) / 4.0f;
  } else if (col == kColKnowledge) {
    int k = tile_knowledge(tid);
    f[off + 18] = (k <= 14) ? 1.0f : 0.0f;
    f[off + 19] = estimate_knowledge_value(me_ps, k, phase, is_1st_edition);
  } else {
    f[off + 19] = 1.0f;
  }
}

// V2 34-dim lossless tile identity helper [off .. off+33]:
//   [0..5]   color one-hot
//   [6..31]  26-dim union subtype:
//              - Knowledge: EXACT K1..K26 one-hot (ZERO knowledge blindness!)
//              - Building:  [6..13] building one-hot, [14] me has K16..23 (+4 VP),
//                           [15] opp has K16..23, [16] me bld_cnt/4, [17] opp bld_cnt/4
//              - Livestock: [6..9] animal one-hot, [10] count/4, [11] me has K7,
//                           [12] me anim_heads/12, [13] opp anim_heads/12
//   [32]     me knowledge/synergy value (0..1)
//   [33]     opp knowledge/synergy value (0..1)
void write_tile_identity_v2(float* f, int off, int tid,
                            const PlayerState& me_ps, const PlayerState& opp_ps,
                            const PlayerBoardSummary& me_sum, const PlayerBoardSummary& opp_sum,
                            int phase, bool is_1st_edition = false) {
  if (tid < 0) return;
  int col = tile_color(tid);
  if (col >= 0 && col < kNumColors) f[off + col] = 1.0f;
  if (col == kColBuilding) {
    int b = tile_building(tid);
    if (b >= 0 && b < kNumBuildings) {
      f[off + 6 + b] = 1.0f;
      int kid = building_to_knowledge_1based(b);
      if (kid > 0) {
        f[off + 14] = me_ps.has_k(kid) ? 1.0f : 0.0f;
        f[off + 15] = opp_ps.has_k(kid) ? 1.0f : 0.0f;
      }
      f[off + 16] = clampf(static_cast<float>(me_sum.bld_count[at(b)]) / 4.0f, 0.0f, 1.5f);
      f[off + 17] = clampf(static_cast<float>(opp_sum.bld_count[at(b)]) / 4.0f, 0.0f, 1.5f);
    }
  } else if (col == kColLivestock) {
    int a = tile_animal(tid);
    if (a >= 0 && a < kNumAnimals) {
      f[off + 6 + a] = 1.0f;
      f[off + 10] = static_cast<float>(tile_animal_count(tid)) / 4.0f;
      f[off + 11] = me_ps.has_k(7) ? 1.0f : 0.0f;
      f[off + 12] = clampf(static_cast<float>(me_sum.anim_heads[at(a)]) / 12.0f, 0.0f, 1.5f);
      f[off + 13] = clampf(static_cast<float>(opp_sum.anim_heads[at(a)]) / 12.0f, 0.0f, 1.5f);
    }
  } else if (col == kColKnowledge) {
    int k = tile_knowledge(tid);
    if (k >= 1 && k <= kNumKnowledge) {
      f[off + 6 + (k - 1)] = 1.0f;
      f[off + 32] = estimate_knowledge_value(me_ps, k, phase, is_1st_edition);
      f[off + 33] = estimate_knowledge_value(opp_ps, k, phase, is_1st_edition);
    }
  } else {
    // Ship / Mine / Castle
    f[off + 32] = 1.0f;
    f[off + 33] = 1.0f;
  }
}

void bind_burgundy_anchors(TokenLayout& layout, int num_pointer_heads) {
  auto bind = [&](int anchor_idx, int head, int action) {
    layout.anchor_action[at(anchor_idx * num_pointer_heads + head)] = action;
  };
  bind(BurgundyTokenEncoder::kAnchorGlobal, 0, kActWorkersD0);
  bind(BurgundyTokenEncoder::kAnchorGlobal, 1, kActWorkersD1);
  bind(BurgundyTokenEncoder::kAnchorGlobal, 2, kActSkipOrEnd);

  for (int d = 0; d < kNumDepots; ++d) {
    bind(BurgundyTokenEncoder::kAnchorDepotGoodsBase + d, 0, kActSellD0Base + d);
    bind(BurgundyTokenEncoder::kAnchorDepotGoodsBase + d, 1, kActSellD1Base + d);
    bind(BurgundyTokenEncoder::kAnchorDepotGoodsBase + d, 2, kActShipDepotBase + d);
    bind(BurgundyTokenEncoder::kAnchorDepotGoodsBase + d, 3, kActShipPairBase + d);
    bind(BurgundyTokenEncoder::kAnchorDepotGoodsBase + d, 4, kActShipKeepColorBase + d);
  }
  for (int s = 0; s < kTotalDepotSlots; ++s) {
    bind(BurgundyTokenEncoder::kAnchorDepotTileBase + s, 0, kActTakeD0Base + s);
    bind(BurgundyTokenEncoder::kAnchorDepotTileBase + s, 1, kActTakeD1Base + s);
    bind(BurgundyTokenEncoder::kAnchorDepotTileBase + s, 2, kActBuyDepotSilverBase + s);
    bind(BurgundyTokenEncoder::kAnchorDepotTileBase + s, 3, kActBuyAnyWorkersBase + s);
  }
  for (int b = 0; b < kBlackSlots2P; ++b) {
    bind(BurgundyTokenEncoder::kAnchorBlackTileBase + b, 0, kActBuyBlackSilverBase + b);
    bind(BurgundyTokenEncoder::kAnchorBlackTileBase + b, 1, kActBuyAnyWorkersBase + kTotalDepotSlots + b);
  }
  for (int s = 0; s < kStorageCap; ++s) {
    bind(BurgundyTokenEncoder::kAnchorStorageBase + s, 0, kActPlaceSlotD0Base + s);
    bind(BurgundyTokenEncoder::kAnchorStorageBase + s, 1, kActPlaceSlotD1Base + s);
    bind(BurgundyTokenEncoder::kAnchorStorageBase + s, 2, kActDiscardStorageBase + s);
  }
  for (int h = 0; h < kNumHexes; ++h) {
    bind(BurgundyTokenEncoder::kAnchorOwnHexBase + h, 0, kActPlaceHexBase + h);
  }
}

inline void extract_active_dice(const BurgundyData& d, int seat, int* out_d0, int* out_d1) {
  int a = d.dice[at(seat)][0], b = d.dice[at(seat)][1];
  *out_d0 = 0;
  *out_d1 = 0;
  if (a > 0 && b > 0) {
    *out_d0 = a;
    if (a != b) *out_d1 = b;
  } else if (a > 0) {
    *out_d0 = a;
  } else if (b > 0) {
    *out_d0 = b;
  }
}

inline bool is_chain_placer_tid(int tid) {
  return tid >= 0 && (tile_color(tid) == kColCastle ||
                      (tile_color(tid) == kColBuilding && tile_building(tid) == kBldTownHall));
}

struct V3StoragePlan {
  int cur_round_dice = 0;
  int rem_total_game_dice = 0;
  int in_flight_placements = 0;
  int max_placements_left = 0;
  int non_chain_assigned = 0;
  int dead_storage_count = 0;
  int realizable_storage_vp = 0;
  int sellable_goods_net_vp = 0;
  int full_proj_vp = 0;
  std::array<bool, kStorageCap> assigned{{false, false, false}};
  std::array<int, kStorageCap> assigned_total_vp{{0, 0, 0}};
  std::array<BurgundyData, kStorageCap> pre_d{};
  std::array<uint64_t, kStorageCap> pre_frontier{};
  std::array<PlayerBoardSummary, kStorageCap> pre_sum{};
  PlayerState final_vps{};
};

void v3_marginal_tile_vp(const BurgundyData& cur_d, int seat, int tid, int h,
                         int* out_real_vp, int* out_order_score, bool* out_completes_color) {
  const auto& cur_ps = cur_d.players[at(seat)];
  const auto& topo = board_topology(cur_d.board_for(seat));
  // preview_placement_immediate_vp already includes color-completion bonus (5/2)
  const int imm_vp = BurgundyRules::preview_placement_immediate_vp(cur_d, seat, tid, h);
  PlayerState after_ps = cur_ps;
  after_ps.duchy[at(h)] = static_cast<int8_t>(tid);
  after_ps.filled_mask |= (uint64_t{1} << h);
  const int col = tile_color(tid);
  const uint64_t col_mask = topo.color_mask[at(col)];
  const bool completes_color = ((after_ps.filled_mask & col_mask) == col_mask) &&
                               (cur_d.color_bonus_claimed[at(col)] < 2);
  if (completes_color) after_ps.bonus_tiles_count += 1;
  if (col == kColKnowledge) {
    const int k = tile_knowledge(tid);
    if (k >= 1 && k <= kNumKnowledge) after_ps.knowledge_mask |= (uint32_t{1} << (k - 1));
  }
  const int k_delta =
      BurgundyRules::compute_endgame_knowledge_vp(after_ps, cur_d.is_1st_edition) -
      BurgundyRules::compute_endgame_knowledge_vp(cur_ps, cur_d.is_1st_edition);
  const int real_vp = imm_vp + k_delta;
  int active_k_bonus = 0;
  if (col == kColKnowledge) {
    const int k = tile_knowledge(tid);
    if (k >= 1 && k <= 14) {
      active_k_bonus = static_cast<int>(
          std::lround(12.0f * estimate_knowledge_value(cur_ps, k, cur_d.phase, cur_d.is_1st_edition)));
    }
  }
  *out_real_vp = real_vp;
  *out_order_score = real_vp + active_k_bonus;
  *out_completes_color = completes_color;
}

void v3_apply_virtual_place(BurgundyData& vd, int seat, int tid, int h, bool completes_color) {
  auto& vps = vd.players[at(seat)];
  vps.duchy[at(h)] = static_cast<int8_t>(tid);
  vps.filled_mask |= (uint64_t{1} << h);
  const int col = tile_color(tid);
  if (completes_color && col >= 0 && col < kNumColors) {
    vps.bonus_tiles_count += 1;
    vd.color_bonus_claimed[at(col)] += 1;
  }
  if (col == kColKnowledge) {
    const int k = tile_knowledge(tid);
    if (k >= 1 && k <= kNumKnowledge) vps.knowledge_mask |= (uint32_t{1} << (k - 1));
  }
}

V3StoragePlan compute_v3_storage_plan(const BurgundyData& d, int seat) {
  V3StoragePlan plan;
  const auto& ps = d.players[at(seat)];
  const int sbid = d.board_for(seat);
  const auto& stopo = board_topology(sbid);

  if (d.current_player == seat) {
    plan.cur_round_dice = (d.dice[at(seat)][0] > 0 ? 1 : 0) + (d.dice[at(seat)][1] > 0 ? 1 : 0);
  } else if (d.turn_in_round == 0 && d.round_order[1] == seat) {
    plan.cur_round_dice = 2;
  }
  const int future_rounds = std::max(0, (4 - d.phase) * 5 + (4 - d.round));
  plan.rem_total_game_dice = std::max(0, 2 * future_rounds + plan.cur_round_dice);

  int in_flight_pending_placements = 0;
  int in_flight_warehouse = 0;
  if (d.current_player == seat) {
    for (int p = 0; p < d.pending_len; ++p) {
      const int kind = d.pending[at(p)].kind;
      if (kind == kPendPlaceHex || kind == kPendTownHall) ++in_flight_pending_placements;
      else if (kind == kPendWarehouse) ++in_flight_warehouse;
    }
    plan.in_flight_placements = std::max(0, static_cast<int>(d.free_actions)) + in_flight_pending_placements;
  }
  plan.max_placements_left =
      (d.phase < 4) ? 99 : (2 * std::max(0, 4 - d.round) + plan.cur_round_dice + plan.in_flight_placements);

  BurgundyData vd = d;
  PlayerState& vps = vd.players[at(seat)];
  int rem_budget = plan.max_placements_left;
  int assigned_warehouses = 0;

  // 1) Prioritize active kPendPlaceHex slot for current_player
  const PendingFrame& top_pf = d.top_pending();
  if (d.current_player == seat && top_pf.kind == kPendPlaceHex &&
      top_pf.param0 >= 0 && top_pf.param0 < kStorageCap &&
      ps.storage[at(top_pf.param0)] >= 0 && rem_budget >= 1) {
    const int s = top_pf.param0;
    const int stid = ps.storage[at(s)];
    const int scol = tile_color(stid);
    const uint64_t v_frontier = compute_frontier_mask(vps, stopo);
    uint64_t cand = v_frontier & stopo.color_mask[at(scol)];
    int best_h = -1, best_order = -1000000, best_real = 0;
    bool best_comp_col = false;
    while (cand) {
      const int h = __builtin_ctzll(cand);
      cand &= (cand - 1);
      if (!BurgundyRules::can_place_tile_on_hex(vps, sbid, stid, h)) continue;
      int rvp = 0, osc = 0;
      bool ccol = false;
      v3_marginal_tile_vp(vd, seat, stid, h, &rvp, &osc, &ccol);
      if (best_h < 0 || osc > best_order) {
        best_h = h;
        best_order = osc;
        best_real = rvp;
        best_comp_col = ccol;
      }
    }
    if (best_h >= 0) {
      plan.pre_d[at(s)] = vd;
      plan.pre_frontier[at(s)] = v_frontier;
      plan.pre_sum[at(s)] = summarize_player_board(vps, stopo);
      plan.assigned[at(s)] = true;
      plan.assigned_total_vp[at(s)] = best_real;
      plan.realizable_storage_vp += best_real;
      v3_apply_virtual_place(vd, seat, stid, best_h, best_comp_col);
      if (scol == kColBuilding && tile_building(stid) == kBldWarehouse) ++assigned_warehouses;
      if (!is_chain_placer_tid(stid)) {
        --rem_budget;
        ++plan.non_chain_assigned;
      }
    }
  }

  // 2) Multi-pass greedy virtual placement over remaining storage slots
  for (int pass = 0; pass < kStorageCap && rem_budget >= 1; ++pass) {
    const uint64_t v_frontier = compute_frontier_mask(vps, stopo);
    int best_s = -1, best_h = -1, best_score = -1000000, best_real = 0;
    bool best_comp_col = false;
    for (int s = 0; s < kStorageCap; ++s) {
      const int stid = ps.storage[at(s)];
      if (stid < 0 || plan.assigned[at(s)]) continue;
      const int scol = tile_color(stid);
      const int chain_bonus = is_chain_placer_tid(stid) ? 1000 : 0;
      uint64_t cand = v_frontier & stopo.color_mask[at(scol)];
      while (cand) {
        const int h = __builtin_ctzll(cand);
        cand &= (cand - 1);
        if (!BurgundyRules::can_place_tile_on_hex(vps, sbid, stid, h)) continue;
        int rvp = 0, osc = 0;
        bool ccol = false;
        v3_marginal_tile_vp(vd, seat, stid, h, &rvp, &osc, &ccol);
        const int sc = chain_bonus + osc;
        if (best_s < 0 || sc > best_score) {
          best_s = s;
          best_h = h;
          best_score = sc;
          best_real = rvp;
          best_comp_col = ccol;
        }
      }
    }
    if (best_s < 0) break;
    const int stid = ps.storage[at(best_s)];
    plan.pre_d[at(best_s)] = vd;
    plan.pre_frontier[at(best_s)] = v_frontier;
    plan.pre_sum[at(best_s)] = summarize_player_board(vps, stopo);
    plan.assigned[at(best_s)] = true;
    plan.assigned_total_vp[at(best_s)] = best_real;
    plan.realizable_storage_vp += best_real;
    v3_apply_virtual_place(vd, seat, stid, best_h, best_comp_col);
    if (tile_color(stid) == kColBuilding && tile_building(stid) == kBldWarehouse) ++assigned_warehouses;
    if (!is_chain_placer_tid(stid)) {
      --rem_budget;
      ++plan.non_chain_assigned;
    }
  }

  for (int s = 0; s < kStorageCap; ++s) {
    if (ps.storage[at(s)] >= 0 && !plan.assigned[at(s)]) ++plan.dead_storage_count;
  }
  plan.final_vps = vps;

  // 3) Remaining sellable goods net VP within remaining action budget
  const int total_actions_for_place_or_sell =
      plan.rem_total_game_dice +
      (d.current_player == seat ? std::max(0, static_cast<int>(d.free_actions)) : 0) +
      in_flight_pending_placements;
  const int rem_dice_for_goods =
      std::max(0, total_actions_for_place_or_sell - plan.non_chain_assigned) +
      in_flight_warehouse + assigned_warehouses;
  std::array<int, kNumGoodsColors> gains{};
  int ng = 0;
  for (int c = 0; c < kNumGoodsColors; ++c) {
    const int cnt = ps.goods[at(c)];
    if (cnt <= 0) continue;
    const int k25_gain = ps.has_k(25) ? cnt : 0;
    const int k15_gain = (ps.has_k(15) && ps.sold_goods[at(c)] == 0) ? (d.is_1st_edition ? 3 : 2) : 0;
    const int net_gain = cnt + 1 + k25_gain + k15_gain;
    if (net_gain > 0) gains[at(ng++)] = net_gain;
  }
  std::sort(gains.begin(), gains.begin() + ng, std::greater<int>());
  const int take_k = std::min(ng, std::min(6, rem_dice_for_goods));
  for (int i = 0; i < take_k; ++i) plan.sellable_goods_net_vp += gains[at(i)];

  int unsold = 0;
  for (int c = 0; c < kNumGoodsColors; ++c) unsold += ps.goods[at(c)];
  const int eg_k_vp = BurgundyRules::compute_endgame_knowledge_vp(ps, d.is_1st_edition);
  const int proj_vp = ps.vp + unsold + ps.silver + (ps.workers / 2) + eg_k_vp;
  plan.full_proj_vp = proj_vp + plan.realizable_storage_vp + plan.sellable_goods_net_vp;
  return plan;
}

}  // namespace

// ============================================================================
// BurgundyTokenEncoderV1 (56-dim, preserved verbatim for V1 ONNX teacher!)
// ============================================================================

BurgundyTokenEncoderV1::BurgundyTokenEncoderV1() {
  layout_.variable_tokens = true;
  layout_.token_positions = true;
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
  layout_.graph_sparse_hex_radius = 2;
  layout_.global_token_types = kGlobalTokenTypes;
  bind_burgundy_anchors(layout_, kNumPointerHeads);
}

std::string BurgundyTokenEncoderV1::layout_json() {
  return "{\"token_dim\":56,\"header\":7,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"grp\",\"q\",\"r\"],"
         "\"num_heads\":5,\"relation_key_column\":52,\"relation_link_column\":53,"
         "\"relation_link_count\":3,\"relation_max_id\":40,"
         "\"token_positions\":true,\"graph_sparse_mask\":true,\"graph_sparse_hex_radius\":2,"
         "\"global_token_types\":3,"
         "\"types\":[\"global\",\"player\",\"depot_goods\",\"depot_tile\","
         "\"black_tile\",\"storage_tile\",\"own_hex\",\"opp_hex\"]}";
}

void BurgundyTokenEncoderV1::encode_features(const IGameState& masked_state, int perspective_player,
                                             const IBeliefTracker* /*tracker*/,
                                             std::vector<float>* out) const {
  const auto& st = checked_cast<BurgundyState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto& me_ps = d.players[at(me)];
  const auto& opp_ps = d.players[at(opp)];
  const auto& me_topo = board_topology(d.board_for(me));
  const auto& opp_topo = board_topology(d.board_for(opp));
  const PendingFrame& pf = d.top_pending();
  const uint64_t me_front = compute_frontier_mask(me_ps, me_topo);
  const uint64_t opp_front = compute_frontier_mask(opp_ps, opp_topo);

  out->clear();
  out->reserve(105 * kTokenDim);

  auto push_token = [&](int entity_id, int anchor_1based, int type_id,
                        int pos_grp, int pos_q, int pos_r,
                        int rel_key, int link0, int link1, int link2) -> float* {
    const size_t off = out->size();
    out->resize(off + kTokenDim, 0.0f);
    float* row = out->data() + off;
    row[0] = 1.0f;
    row[1] = static_cast<float>(entity_id);
    row[2] = static_cast<float>(anchor_1based);
    row[3] = static_cast<float>(type_id);
    row[4] = static_cast<float>(pos_grp);
    row[5] = static_cast<float>(pos_q);
    row[6] = static_cast<float>(pos_r);
    row[kRelKeyCol] = static_cast<float>(rel_key);
    row[kRelLinkCol] = static_cast<float>(link0);
    row[kRelLinkCol + 1] = static_cast<float>(link1);
    row[kRelLinkCol + 2] = static_cast<float>(link2);
    return row + kHeader;
  };

  int me_d0 = 0, me_d1 = 0;
  extract_active_dice(d, me, &me_d0, &me_d1);
  bool me_free = (d.current_player == me && d.free_actions > 0);

  // 1. Global
  {
    float* f = push_token(kEntGlobal, kAnchorGlobal + 1, kTypeGlobal, 0, 0, 0, 0, 0, 0, 0);
    f[0] = static_cast<float>(d.phase) / 4.0f;
    f[1] = static_cast<float>(d.round) / 4.0f;
    f[2] = static_cast<float>(d.phase * kNumRounds + d.round) / 24.0f;
    f[3] = static_cast<float>(kPhaseBonus[at(d.phase)]) / 10.0f;
    f[4] = static_cast<float>(d.turn_in_round);
    f[5] = (d.current_player == me) ? 1.0f : 0.0f;
    f[6] = static_cast<float>(d.white_die) / 6.0f;
    f[7] = static_cast<float>(d.free_actions) / 3.0f;
    f[8] = static_cast<float>(d.bought_this_turn);
    if (pf.kind >= 0 && pf.kind < 9) f[9 + pf.kind] = 1.0f;
    std::array<int, kNumColors> reg_col{};
    for (int tid = 0; tid < kNumTileKinds; ++tid) {
      int c = tile_color(tid);
      if (c >= 0) reg_col[at(c)] += d.regular_bag[at(tid)];
    }
    static constexpr float kRegMax[6] = {40.f, 20.f, 20.f, 12.f, 10.f, 20.f};
    for (int c = 0; c < kNumColors; ++c) f[18 + c] = static_cast<float>(reg_col[at(c)]) / kRegMax[c];
    std::array<int, kNumColors> blk_col{};
    for (int tid = 0; tid < kNumTileKinds; ++tid) {
      int c = tile_color(tid);
      if (c >= 0) blk_col[at(c)] += d.black_bag[at(tid)];
    }
    static constexpr float kBlkMax[6] = {16.f, 8.f, 6.f, 2.f, 2.f, 6.f};
    for (int c = 0; c < kNumColors; ++c) f[24 + c] = static_cast<float>(blk_col[at(c)]) / kBlkMax[c];
    for (int r = 0; r < kNumRounds; ++r) {
      int g = d.phase_round_goods[at(r)];
      if (g >= 0 && g < kNumGoodsColors) f[30 + g] += 0.25f;
    }
    if (pf.kind == kPendPlaceHex) {
      f[36] = static_cast<float>(pf.param0 + 1) / 3.0f;
      f[37] = static_cast<float>(pf.param1) / 2.0f;
    } else if (pf.kind == kPendDiscardForTile && pf.param0 >= 0) {
      f[36] = static_cast<float>(tile_color(pf.param0) + 1) / 6.0f;
    } else if (pf.kind == kPendBldTake) {
      f[36] = static_cast<float>(pf.param0) / 64.0f;
    }
    f[38] = clampf(static_cast<float>(me_ps.vp - opp_ps.vp) / 60.0f, -1.0f, 1.0f);
    f[39] = (d.round_order[0] == me) ? 1.0f : 0.0f;
    f[40] = static_cast<float>(me_topo.size_hist[0]) / 10.0f;
    f[41] = static_cast<float>(me_topo.size_hist[1]) / 10.0f;
    f[42] = static_cast<float>(me_topo.size_hist[2]) / 10.0f;
    f[43] = static_cast<float>(me_topo.size_hist[3]) / 6.0f;
    f[44] = static_cast<float>(me_topo.size_hist[4]) / 4.0f;
  }

  // 2. Player
  for (int idx = 0; idx < 2; ++idx) {
    int seat = (idx == 0) ? me : opp;
    const auto& ps = d.players[at(seat)];
    const auto& other = d.players[at(1 - seat)];
    uint64_t fr = (idx == 0) ? me_front : opp_front;
    float* f = push_token(idx == 0 ? kEntSelf : kEntOpp, 0, kTypePlayer, 0, 0, 0, 0, 0, 0, 0);
    f[0] = (idx == 0) ? 1.0f : 0.0f;
    f[1] = (d.current_player == seat) ? 1.0f : 0.0f;
    f[2] = clampf(static_cast<float>(ps.vp) / 200.0f, 0.0f, 1.5f);
    f[3] = clampf(static_cast<float>(ps.vp - other.vp) / 60.0f, -1.0f, 1.0f);
    f[4] = clampf(static_cast<float>(ps.silver) / 10.0f, 0.0f, 1.5f);
    f[5] = clampf(static_cast<float>(ps.workers) / 10.0f, 0.0f, 1.5f);
    f[6] = static_cast<float>(ps.bridge_pos) / 6.0f;
    bool ahead = (ps.bridge_pos > other.bridge_pos) ||
                 (ps.bridge_pos == other.bridge_pos && ps.bridge_prio > other.bridge_prio);
    f[7] = ahead ? 1.0f : 0.0f;
    f[8] = static_cast<float>(ps.mines_count) / 3.0f;
    f[9] = static_cast<float>(ps.bonus_tiles_count) / 6.0f;
    f[10] = static_cast<float>(ps.empty_hex_count()) / 37.0f;
    f[11] = static_cast<float>(ps.storage_count()) / 3.0f;
    f[12] = static_cast<float>(ps.goods_color_count()) / 3.0f;
    int unsold = 0, sold = 0, sold_types = 0;
    for (int c = 0; c < kNumGoodsColors; ++c) {
      unsold += ps.goods[at(c)];
      sold += ps.sold_goods[at(c)];
      if (ps.sold_goods[at(c)] > 0) ++sold_types;
    }
    f[13] = clampf(static_cast<float>(unsold) / 10.0f, 0.0f, 1.5f);
    f[14] = clampf(static_cast<float>(sold) / 15.0f, 0.0f, 1.5f);
    f[15] = static_cast<float>(sold_types) / 6.0f;
    f[16] = static_cast<float>(d.dice[at(seat)][0]) / 6.0f;
    f[17] = static_cast<float>(d.dice[at(seat)][1]) / 6.0f;
    const auto& stopo = (idx == 0) ? me_topo : opp_topo;
    f[18] = compute_dice_coverage(ps, d.board_for(seat), fr);
    f[19] = clampf(static_cast<float>(BurgundyRules::compute_endgame_knowledge_vp(ps, d.is_1st_edition)) / 40.0f, 0.0f, 1.5f);
    for (int k = 1; k <= 14; ++k) f[19 + k] = ps.has_k(k) ? 1.0f : 0.0f;
    f[34] = ps.has_k(15) ? 1.0f : 0.0f;
    f[35] = ps.has_k(24) ? 1.0f : 0.0f;
    f[36] = ps.has_k(25) ? 1.0f : 0.0f;
    f[37] = ps.has_k(26) ? 1.0f : 0.0f;
    int bscore_k = 0;
    for (int k = 16; k <= 23; ++k) if (ps.has_k(k)) ++bscore_k;
    f[38] = static_cast<float>(bscore_k) / 4.0f;
    f[39] = clampf(static_cast<float>(ps.score_cat[0]) / 80.0f, 0.0f, 1.5f);
    int done_regs = 0;
    for (int r = 0; r < stopo.num_regions; ++r) {
      uint64_t rm = stopo.region_mask[at(r)];
      if ((ps.filled_mask & rm) == rm) ++done_regs;
    }
    f[40] = static_cast<float>(done_regs) / static_cast<float>(std::max(1, stopo.num_regions));
    f[41] = static_cast<float>(stopo.num_regions) / 24.0f;
  }

  // 3. DepotGoods
  for (int dep = 0; dep < kNumDepots; ++dep) {
    float* f = push_token(kEntDepotGoodsBase + dep, kAnchorDepotGoodsBase + dep + 1,
                          kTypeDepotGoods, 0, 0, 0, 1 + dep, 7 + dep, 0, 0);
    f[dep] = 1.0f;
    int total_g = 0, takeable_me = 0;
    int free_slots_me = kGoodsStorageCap - me_ps.goods_color_count();
    for (int c = 0; c < kNumGoodsColors; ++c) {
      int cnt = d.depot_goods[at(dep)][at(c)];
      f[6 + c] = clampf(static_cast<float>(cnt) / 4.0f, 0.0f, 1.5f);
      total_g += cnt;
      if (cnt > 0 && (me_ps.goods[at(c)] > 0 || free_slots_me > 0)) takeable_me += cnt;
    }
    f[12] = clampf(static_cast<float>(total_g) / 6.0f, 0.0f, 1.5f);
    f[13] = clampf(static_cast<float>(takeable_me) / 6.0f, 0.0f, 1.5f);
    f[14] = clampf(static_cast<float>(me_ps.goods[at(dep)]) / 5.0f, 0.0f, 1.5f);
    f[15] = (me_ps.goods[at(dep)] > 0) ? 1.0f : 0.0f;
    f[16] = (me_ps.sold_goods[at(dep)] > 0) ? 1.0f : 0.0f;
    f[17] = clampf(static_cast<float>(me_ps.sold_goods[at(dep)]) / 5.0f, 0.0f, 1.5f);
    f[18] = clampf(static_cast<float>(opp_ps.goods[at(dep)]) / 5.0f, 0.0f, 1.5f);
    f[19] = (opp_ps.sold_goods[at(dep)] > 0) ? 1.0f : 0.0f;
    if (me_ps.goods[at(dep)] > 0) {
      if (me_free) f[20] = 1.0f;
      else if (me_d0 > 0) {
        int w = BurgundyRules::sell_workers_needed(me_ps, dep, me_d0, false);
        f[20] = (w <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w)) : 0.0f;
      }
      if (!me_free && me_d1 > 0) {
        int w = BurgundyRules::sell_workers_needed(me_ps, dep, me_d1, false);
        f[21] = (w <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w)) : 0.0f;
      }
    }
    f[22] = static_cast<float>(d.goods_bag[at(dep)]) / 7.0f;
    int total_c = kColorTotalHexes[at(dep)];
    int me_filled = __builtin_popcountll(me_ps.filled_mask & me_topo.color_mask[at(dep)]);
    int opp_filled = __builtin_popcountll(opp_ps.filled_mask & opp_topo.color_mask[at(dep)]);
    f[23] = static_cast<float>(me_filled) / static_cast<float>(total_c);
    f[24] = static_cast<float>(total_c - me_filled) / 12.0f;
    f[25] = static_cast<float>(opp_filled) / static_cast<float>(total_c);
    f[26] = static_cast<float>(total_c - opp_filled) / 12.0f;
    f[27] = (d.color_bonus_claimed[at(dep)] == 0) ? 1.0f : 0.0f;
    f[28] = (d.color_bonus_claimed[at(dep)] == 1) ? 1.0f : 0.0f;
    f[29] = (d.color_bonus_first_seat[at(dep)] == me) ? 1.0f : 0.0f;
    f[30] = (d.color_bonus_first_seat[at(dep)] == opp) ? 1.0f : 0.0f;
    int next_dep = (dep + 1) % kNumDepots;
    int pair_g = total_g;
    for (int c = 0; c < kNumGoodsColors; ++c) pair_g += d.depot_goods[at(next_dep)][at(c)];
    f[31] = clampf(static_cast<float>(pair_g) / 8.0f, 0.0f, 1.5f);
  }

  // 4. DepotTile
  for (int slot = 0; slot < kTotalDepotSlots; ++slot) {
    int dep = slot / kDepotSlots2P;
    int tid = d.depot_tiles[at(slot)];
    int col = (tid >= 0) ? tile_color(tid) : kDepot2PColors[at(dep)][at(slot % kDepotSlots2P)];
    float* f = push_token(kEntDepotTileBase + slot, kAnchorDepotTileBase + slot + 1,
                          kTypeDepotTile, 0, 0, 0, 0, 1 + dep, 7 + col, 0);
    f[0] = (tid >= 0) ? 1.0f : 0.0f;
    f[1] = static_cast<float>(dep + 1) / 6.0f;
    if (tid >= 0) {
      write_tile_identity_v1(f, 2, tid, me_ps, d.phase, d.is_1st_edition);
      if (me_free) f[22] = 1.0f;
      else if (me_d0 > 0) {
        int w = BurgundyRules::take_workers_needed(me_ps, dep, me_d0, false);
        f[22] = (w <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w)) : 0.0f;
      }
      if (!me_free && me_d1 > 0) {
        int w = BurgundyRules::take_workers_needed(me_ps, dep, me_d1, false);
        f[23] = (w <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w)) : 0.0f;
      }
      auto mr = eval_tile_fast(d, me, tid, me_front);
      auto orr = eval_tile_fast(d, opp, tid, opp_front);
      f[24] = clampf(static_cast<float>(mr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[25] = clampf(static_cast<float>(mr.best_vp) / 25.0f, 0.0f, 1.0f);
      f[26] = clampf(static_cast<float>(orr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[27] = clampf(static_cast<float>(orr.best_vp) / 25.0f, 0.0f, 1.0f);
      f[28] = (!d.bought_this_turn && (!d.is_1st_edition || (d.pending_len == 0 && d.free_actions == 0)) && me_ps.has_k(6) && me_ps.silver >= 2) ? 1.0f : 0.0f;
      f[29] = (!d.is_1st_edition && !d.bought_this_turn && me_ps.has_k(6) && me_ps.workers >= 2) ? 1.0f : 0.0f;
      if (pf.kind == kPendBldTake && ((pf.param0 >> col) & 1)) f[30] = 1.0f;
      int tot = kColorTotalHexes[at(col)];
      f[31] = static_cast<float>(tot - __builtin_popcountll(me_ps.filled_mask & me_topo.color_mask[at(col)])) / 12.0f;
      f[32] = static_cast<float>(tot - __builtin_popcountll(opp_ps.filled_mask & opp_topo.color_mask[at(col)])) / 12.0f;
    }
  }

  // 5. BlackTile
  for (int bs = 0; bs < kBlackSlots2P; ++bs) {
    int tid = d.black_tiles[at(bs)];
    int col = (tid >= 0) ? tile_color(tid) : -1;
    float* f = push_token(kEntBlackTileBase + bs, kAnchorBlackTileBase + bs + 1,
                          kTypeBlackTile, 0, 0, 0, 0, 0, col >= 0 ? (7 + col) : 0, 0);
    f[0] = (tid >= 0) ? 1.0f : 0.0f;
    if (tid >= 0) {
      write_tile_identity_v1(f, 2, tid, me_ps, d.phase, d.is_1st_edition);
      auto mr = eval_tile_fast(d, me, tid, me_front);
      auto orr = eval_tile_fast(d, opp, tid, opp_front);
      f[24] = clampf(static_cast<float>(mr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[25] = clampf(static_cast<float>(mr.best_vp) / 25.0f, 0.0f, 1.0f);
      f[26] = clampf(static_cast<float>(orr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[27] = clampf(static_cast<float>(orr.best_vp) / 25.0f, 0.0f, 1.0f);
      f[28] = (!d.bought_this_turn && (!d.is_1st_edition || (d.pending_len == 0 && d.free_actions == 0)) && me_ps.silver >= 2) ? 1.0f : 0.0f;
      f[29] = (!d.is_1st_edition && !d.bought_this_turn && me_ps.has_k(6) && me_ps.workers >= 2) ? 1.0f : 0.0f;
      int tot = kColorTotalHexes[at(col)];
      f[31] = static_cast<float>(tot - __builtin_popcountll(me_ps.filled_mask & me_topo.color_mask[at(col)])) / 12.0f;
      f[32] = static_cast<float>(tot - __builtin_popcountll(opp_ps.filled_mask & opp_topo.color_mask[at(col)])) / 12.0f;
    }
  }

  // 6. StorageTile
  for (int side = 0; side < 2; ++side) {
    int seat = (side == 0) ? me : opp;
    const auto& ps = d.players[at(seat)];
    uint64_t fr = (side == 0) ? me_front : opp_front;
    for (int s = 0; s < kStorageCap; ++s) {
      int tid = ps.storage[at(s)];
      int col = (tid >= 0) ? tile_color(tid) : -1;
      int anc = (side == 0) ? (kAnchorStorageBase + s + 1) : 0;
      float* f = push_token(kEntStorageBase + side * 3 + s, anc, kTypeStorage,
                            0, 0, 0, 0, 0, col >= 0 ? (7 + col) : 0, 0);
      f[0] = (tid >= 0) ? 1.0f : 0.0f;
      f[1] = (side == 0) ? 1.0f : 0.0f;
      if (tid >= 0) {
        write_tile_identity_v1(f, 2, tid, ps, d.phase, d.is_1st_edition);
        auto r = eval_tile_fast(d, seat, tid, fr);
        f[22] = clampf(static_cast<float>(r.legal_hexes) / 4.0f, 0.0f, 1.0f);
        f[23] = clampf(static_cast<float>(r.best_vp) / 25.0f, 0.0f, 1.0f);
        if (side == 0) {
          int min_w0 = 99, min_w1 = 99;
          uint64_t cand = fr & me_topo.color_mask[at(col)];
          while (cand) {
            int h = __builtin_ctzll(cand);
            cand &= (cand - 1);
            if (!BurgundyRules::can_place_tile_on_hex(ps, d.board_for(me), tid, h)) continue;
            if (me_free) min_w0 = 0;
            else if (me_d0 > 0) min_w0 = std::min(min_w0, BurgundyRules::placement_workers_needed(ps, tid, h, me_d0, false));
            if (!me_free && me_d1 > 0) min_w1 = std::min(min_w1, BurgundyRules::placement_workers_needed(ps, tid, h, me_d1, false));
          }
          if (min_w0 <= ps.workers) f[24] = 1.0f - 0.25f * static_cast<float>(min_w0);
          if (min_w1 <= ps.workers) f[25] = 1.0f - 0.25f * static_cast<float>(min_w1);
          if (pf.kind == kPendPlaceHex && pf.param0 == s) f[26] = 1.0f;
          if (pf.kind == kPendDiscardForTile) f[27] = 1.0f;
        }
      }
    }
  }

  // 7 & 8. OwnHex + OppHex
  const int pending_slot = (pf.kind == kPendPlaceHex && d.current_player == me) ? pf.param0 : -1;
  const int pending_tid = (pending_slot >= 0) ? me_ps.storage[at(pending_slot)] : -1;
  const int pending_die_mode = (pf.kind == kPendPlaceHex) ? pf.param1 : -1;
  const int pending_die_val = (pending_die_mode == 0) ? me_d0 : (pending_die_mode == 1 ? me_d1 : 0);
  const bool pending_is_free = (pending_die_mode == 2);

  for (int side = 0; side < 2; ++side) {
    int seat = (side == 0) ? me : opp;
    const auto& ps = d.players[at(seat)];
    const int pos_grp = (side == 0) ? 1 : 2;
    const auto& stopo = (side == 0) ? me_topo : opp_topo;
    const int sbid = d.board_for(seat);
    for (int h = 0; h < kNumHexes; ++h) {
      const auto& hd = stopo.hexes[at(h)];
      int anc = (side == 0) ? (kAnchorOwnHexBase + h + 1) : 0;
      int typ = (side == 0) ? kTypeOwnHex : kTypeOppHex;
      float* f = push_token(0, anc, typ, pos_grp, hd.q, hd.r,
                            0, 1 + (hd.die - 1), 7 + hd.color, 13 + hd.region);

      bool filled = ((ps.filled_mask & (uint64_t{1} << h)) != 0);
      bool frontier = (!filled && ((ps.filled_mask & stopo.neighbor_mask[at(h)]) != 0));
      f[0] = filled ? 1.0f : 0.0f;
      f[1] = frontier ? 1.0f : 0.0f;
      int ncnt = stopo.neighbor_count[at(h)];
      int filled_nb = __builtin_popcountll(ps.filled_mask & stopo.neighbor_mask[at(h)]);
      int empty_nb = ncnt - filled_nb;
      uint32_t adj_unfilled_regs = 0;
      int same_reg_nb = 0;
      float small_reg_nb_score = 0.0f;
      for (int ni = 0; ni < ncnt; ++ni) {
        int nh = stopo.neighbors[at(h)][at(ni)];
        const auto& nhd = stopo.hexes[at(nh)];
        if (nhd.region == hd.region) ++same_reg_nb;
        if ((ps.filled_mask & (uint64_t{1} << nh)) == 0) {
          adj_unfilled_regs |= (uint32_t{1} << nhd.region);
          int nrsz = stopo.region_size[at(nhd.region)];
          if (nrsz == 1) small_reg_nb_score += 1.0f;
          else if (nrsz == 2) small_reg_nb_score += 0.55f;
          else if (nrsz == 3) small_reg_nb_score += 0.25f;
        }
      }
      f[2] = static_cast<float>(empty_nb) / 6.0f;
      f[3] = clampf(static_cast<float>(__builtin_popcount(adj_unfilled_regs)) / 5.0f, 0.0f, 1.0f);
      f[4 + hd.color] = 1.0f;
      f[10 + (hd.die - 1)] = 1.0f;
      int reg = hd.region;
      int rsize = stopo.region_size[at(reg)];
      int rfilled = __builtin_popcountll(ps.filled_mask & stopo.region_mask[at(reg)]);
      int rrem = rsize - rfilled;
      f[16] = static_cast<float>(rsize) / 8.0f;
      f[17] = static_cast<float>(rfilled) / static_cast<float>(std::max(1, rsize));
      f[18] = (rrem == 1 && !filled) ? 1.0f : 0.0f;
      f[19] = (rrem > 0) ? (1.0f / static_cast<float>(rrem)) : 0.0f;
      f[20] = static_cast<float>(kAreaPoints[at(rsize)] + kPhaseBonus[at(d.phase)]) / 46.0f;

      if (filled) {
        int tid = ps.duchy[at(h)];
        int b = tile_building(tid);
        if (b >= 0) f[21 + b] = 1.0f;
        int a = tile_animal(tid);
        if (a >= 0) {
          f[29 + a] = 1.0f;
          f[33] = static_cast<float>(tile_animal_count(tid)) / 4.0f;
        }
      } else if (side == 0) {
        if (frontier) {
          bool any_st = false;
          for (int s = 0; s < kStorageCap; ++s) {
            if (BurgundyRules::can_place_tile_on_hex(ps, sbid, ps.storage[at(s)], h)) {
              any_st = true;
              break;
            }
          }
          f[34] = any_st ? 1.0f : 0.0f;
        }
        if (pending_tid >= 0 && BurgundyRules::can_place_tile_on_hex(ps, sbid, pending_tid, h)) {
          int w = BurgundyRules::placement_workers_needed(ps, pending_tid, h, pending_die_val, pending_is_free);
          if (w <= ps.workers) {
            f[35] = 1.0f;
            f[36] = 1.0f - 0.25f * static_cast<float>(w);
            f[37] = clampf(static_cast<float>(BurgundyRules::preview_placement_immediate_vp(d, me, pending_tid, h)) / 25.0f, 0.0f, 1.5f);
          }
        }
      }
      f[38] = (side == 0 && pf.kind == kPendChooseStartCastle && hd.color == kColCastle) ? 1.0f : 0.0f;
      f[39] = clampf(small_reg_nb_score / 4.0f, 0.0f, 1.0f);
      f[40] = static_cast<float>(ncnt) / 6.0f;
      f[41] = static_cast<float>(same_reg_nb) / 6.0f;
      f[42] = static_cast<float>(filled_nb) / 6.0f;
    }
  }
}

// ============================================================================
// BurgundyTokenEncoder (V2 — 80-dim Full-Dense + rel_pos=6 + Wired RelationBias)
// ============================================================================

BurgundyTokenEncoder::BurgundyTokenEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = true;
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
  layout_.graph_sparse_mask = false;  // Full Dense Attention (like harmonies_tok_v2)!
  bind_burgundy_anchors(layout_, kNumPointerHeads);
}

std::string BurgundyTokenEncoder::layout_json() {
  return "{\"token_dim\":80,\"header\":7,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"grp\",\"q\",\"r\"],"
         "\"num_heads\":5,\"relation_key_column\":76,\"relation_link_column\":77,"
         "\"relation_link_count\":3,\"relation_max_id\":64,"
         "\"token_positions\":true,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"depot_goods\",\"depot_tile\","
         "\"black_tile\",\"storage_tile\",\"own_hex\",\"opp_hex\"]}";
}

void BurgundyTokenEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                           const IBeliefTracker* /*tracker*/,
                                           std::vector<float>* out) const {
  encode_features_impl(masked_state, perspective_player, out, EncoderMode::kV2);
}

void BurgundyTokenEncoderV2Surgical::encode_features(const IGameState& masked_state,
                                                     int perspective_player,
                                                     const IBeliefTracker* /*tracker*/,
                                                     std::vector<float>* out) const {
  encode_features_impl(masked_state, perspective_player, out, EncoderMode::kV2Surgical);
}

BurgundyTokenEncoderV3::BurgundyTokenEncoderV3() {
  layout_v3_ = *BurgundyTokenEncoder::token_layout();
  layout_v3_.token_dim = kTokenDim;
  layout_v3_.relation_key_column = kRelKeyCol;
  layout_v3_.relation_link_column = kRelLinkCol;
}

std::string BurgundyTokenEncoderV3::layout_json() {
  return "{\"token_dim\":88,\"header\":7,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"grp\",\"q\",\"r\"],"
         "\"num_heads\":5,\"relation_key_column\":84,\"relation_link_column\":85,"
         "\"relation_link_count\":3,\"relation_max_id\":64,"
         "\"token_positions\":true,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"depot_goods\",\"depot_tile\","
         "\"black_tile\",\"storage_tile\",\"own_hex\",\"opp_hex\"]}";
}

void BurgundyTokenEncoderV3::encode_features(const IGameState& masked_state, int perspective_player,
                                             const IBeliefTracker* /*tracker*/,
                                             std::vector<float>* out) const {
  encode_features_impl(masked_state, perspective_player, out, EncoderMode::kV3);
}

void BurgundyTokenEncoder::encode_features_impl(const IGameState& masked_state, int perspective_player,
                                                std::vector<float>* out, EncoderMode mode) {
  const bool v3_mode = (mode == EncoderMode::kV3);
  const bool surgical_v2_mode = (mode == EncoderMode::kV2Surgical);
  const auto& st = checked_cast<BurgundyState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto& me_ps = d.players[at(me)];
  const auto& opp_ps = d.players[at(opp)];
  const auto& me_topo = board_topology(d.board_for(me));
  const auto& opp_topo = board_topology(d.board_for(opp));
  const PendingFrame& pf = d.top_pending();

  // Single O(37) pass board summaries for both players
  const PlayerBoardSummary me_sum = summarize_player_board(me_ps, me_topo);
  const PlayerBoardSummary opp_sum = summarize_player_board(opp_ps, opp_topo);

  V3StoragePlan me_plan, opp_plan;
  uint64_t me_final_frontier = 0;
  std::array<std::array<bool, kStorageCap>, 2> suppress_frontier_dup{{
      {{false, false, false}},
      {{false, false, false}},
  }};
  if (v3_mode || surgical_v2_mode) {
    me_plan = compute_v3_storage_plan(d, me);
    opp_plan = compute_v3_storage_plan(d, opp);
    if (v3_mode) {
      me_final_frontier = compute_frontier_mask(me_plan.final_vps, me_topo);
    }
    if (surgical_v2_mode) {
      for (int side = 0; side < 2; ++side) {
        const int seat = (side == 0) ? me : opp;
        const auto& ps = d.players[at(seat)];
        const auto& psum = (side == 0) ? me_sum : opp_sum;
        const auto& splan = (side == 0) ? me_plan : opp_plan;
        for (int s = 0; s < kStorageCap; ++s) {
          const int tid = ps.storage[at(s)];
          if (tid >= 0 &&
              eval_tile_fast(d, seat, tid, psum.frontier_mask).legal_hexes > 0 &&
              !splan.assigned[at(s)]) {
            suppress_frontier_dup[at(side)][at(s)] = true;
          }
        }
      }
    }
  }
  auto can_place_on_me_final = [&](int tid_check) -> bool {
    if (tid_check < 0) return false;
    const int c = tile_color(tid_check);
    uint64_t cand = me_final_frontier & me_topo.color_mask[at(c)];
    while (cand) {
      const int h = __builtin_ctzll(cand);
      cand &= (cand - 1);
      if (BurgundyRules::can_place_tile_on_hex(me_plan.final_vps, d.board_for(me), tid_check, h)) {
        return true;
      }
    }
    return false;
  };

  const int tok_dim = v3_mode ? BurgundyTokenEncoderV3::kTokenDim : kTokenDim;
  const int rel_key_col = v3_mode ? BurgundyTokenEncoderV3::kRelKeyCol : kRelKeyCol;
  const int rel_link_col = v3_mode ? BurgundyTokenEncoderV3::kRelLinkCol : kRelLinkCol;

  out->clear();
  out->reserve(105 * static_cast<size_t>(tok_dim));

  auto push_token = [&](int entity_id, int anchor_1based, int type_id,
                        int pos_grp, int pos_q, int pos_r,
                        int rel_key, int link0, int link1, int link2) -> float* {
    const size_t off = out->size();
    out->resize(off + static_cast<size_t>(tok_dim), 0.0f);
    float* row = out->data() + off;
    row[0] = 1.0f;
    row[1] = static_cast<float>(entity_id);
    row[2] = static_cast<float>(anchor_1based);
    row[3] = static_cast<float>(type_id);
    row[4] = static_cast<float>(pos_grp);
    row[5] = static_cast<float>(pos_q);
    row[6] = static_cast<float>(pos_r);
    row[rel_key_col] = static_cast<float>(rel_key);
    row[rel_link_col] = static_cast<float>(link0);
    row[rel_link_col + 1] = static_cast<float>(link1);
    row[rel_link_col + 2] = static_cast<float>(link2);
    return row + kHeader;  // 69 floats [0..68] in V2, 77 floats [0..76] in V3
  };

  int me_d0 = 0, me_d1 = 0, opp_d0 = 0, opp_d1 = 0;
  extract_active_dice(d, me, &me_d0, &me_d1);
  extract_active_dice(d, opp, &opp_d0, &opp_d1);
  const bool me_free = (d.current_player == me && d.free_actions > 0);
  const int me_dice_left = (d.dice[at(me)][0] > 0 ? 1 : 0) + (d.dice[at(me)][1] > 0 ? 1 : 0);
  const int opp_dice_left = (d.dice[at(opp)][0] > 0 ? 1 : 0) + (d.dice[at(opp)][1] > 0 ? 1 : 0);
  const bool opp_can_buy_black = (opp_ps.silver >= 2) &&
                                 (d.current_player != opp || !d.bought_this_turn) &&
                                 (opp_dice_left > 0 || d.current_player == opp);
  const bool opp_can_buy_k6 = opp_ps.has_k(6) &&
                              (opp_ps.silver >= 2 || (!d.is_1st_edition && opp_ps.workers >= 2)) &&
                              (d.current_player != opp || !d.bought_this_turn) &&
                              (opp_dice_left > 0 || d.current_player == opp);
  const float is_1st_f = d.is_1st_edition ? 1.0f : 0.0f;
  const bool can_me_buy_now = BurgundyRules::can_buy_tile_now(d, me) &&
                              BurgundyRules::can_buy_anything(d, me);
  const int me_eg_k_vp_all = BurgundyRules::compute_endgame_knowledge_vp(me_ps, d.is_1st_edition);
  const int opp_eg_k_vp_all = BurgundyRules::compute_endgame_knowledge_vp(opp_ps, d.is_1st_edition);

  // Track which colors / buildings `me` already holds in storage
  uint8_t me_storage_color_mask = 0;
  uint8_t me_storage_bld_mask = 0;
  for (int s = 0; s < kStorageCap; ++s) {
    int stid = me_ps.storage[at(s)];
    if (stid < 0) continue;
    int sc = tile_color(stid);
    me_storage_color_mask |= static_cast<uint8_t>(1u << sc);
    if (sc == kColBuilding) me_storage_bld_mask |= static_cast<uint8_t>(1u << tile_building(stid));
  }

  // Track future unrevealed goods in current phase
  std::array<int, kNumGoodsColors> future_goods{};
  for (int r = 0; r < kNumRounds; ++r) {
    int g = d.phase_round_goods[at(r)];
    if (g >= 0 && g < kNumGoodsColors) ++future_goods[at(g)];
  }

  // ---- 1. Global token (type 0, anchor 0) ----
  {
    float* f = push_token(kEntGlobal, kAnchorGlobal + 1, kTypeGlobal, 0, 0, 0, 0, 0, 0, 0);
    f[0] = static_cast<float>(d.phase) / 4.0f;
    f[1] = static_cast<float>(d.round) / 4.0f;
    f[2] = static_cast<float>(d.phase * kNumRounds + d.round) / 24.0f;
    f[3] = static_cast<float>(kPhaseBonus[at(d.phase)]) / 10.0f;
    f[4] = static_cast<float>(d.turn_in_round);
    f[5] = (d.current_player == me) ? 1.0f : 0.0f;
    f[6] = static_cast<float>(d.white_die) / 6.0f;
    f[7] = static_cast<float>(d.free_actions) / 3.0f;
    f[8] = static_cast<float>(d.bought_this_turn);
    if (pf.kind >= 0 && pf.kind < 9) f[9 + pf.kind] = 1.0f;

    std::array<int, kNumColors> reg_col{};
    std::array<int, kNumColors> blk_col{};
    for (int tid = 0; tid < kNumTileKinds; ++tid) {
      int c = tile_color(tid);
      if (c >= 0) {
        reg_col[at(c)] += d.regular_bag[at(tid)];
        blk_col[at(c)] += d.black_bag[at(tid)];
      }
    }
    static constexpr float kRegMax[6] = {40.f, 20.f, 20.f, 12.f, 10.f, 20.f};
    static constexpr float kBlkMax[6] = {16.f, 8.f, 6.f, 2.f, 2.f, 6.f};
    for (int c = 0; c < kNumColors; ++c) {
      f[18 + c] = static_cast<float>(reg_col[at(c)]) / kRegMax[c];
      f[24 + c] = static_cast<float>(blk_col[at(c)]) / kBlkMax[c];
    }
    for (int c = 0; c < kNumGoodsColors; ++c) f[30 + c] = 0.25f * static_cast<float>(future_goods[at(c)]);

    if (pf.kind == kPendPlaceHex) {
      f[36] = static_cast<float>(pf.param0 + 1) / 3.0f;
      f[37] = static_cast<float>(pf.param1) / 2.0f;
    } else if (pf.kind == kPendDiscardForTile && pf.param0 >= 0) {
      int itid = pf.param0;
      int icol = tile_color(itid);
      f[36] = static_cast<float>(icol + 1) / 6.0f;
      // Full incoming-tile details [45..66] so discard choice is never blind!
      if (icol >= 0 && icol < kNumColors) f[45 + icol] = 1.0f;
      if (icol == kColBuilding) {
        int b = tile_building(itid);
        if (b >= 0 && b < kNumBuildings) f[51 + b] = 1.0f;
      } else if (icol == kColLivestock) {
        int a = tile_animal(itid);
        if (a >= 0 && a < kNumAnimals) f[51 + a] = 1.0f;
        f[55] = static_cast<float>(tile_animal_count(itid)) / 4.0f;
      } else if (icol == kColKnowledge) {
        int k = tile_knowledge(itid);
        f[51] = static_cast<float>(k) / 26.0f;
        f[52] = (k <= 14) ? 1.0f : 0.0f;
        f[53] = estimate_knowledge_value(me_ps, k, d.phase, d.is_1st_edition);
      }
      auto ir = eval_tile_fast(d, me, itid, me_sum.frontier_mask);
      f[65] = clampf(static_cast<float>(ir.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[66] = clampf(static_cast<float>(ir.best_vp) / 25.0f, 0.0f, 1.0f);
    } else if (pf.kind == kPendBldTake) {
      f[36] = static_cast<float>(pf.param0) / 64.0f;
    }
    f[38] = clampf(static_cast<float>(me_ps.vp - opp_ps.vp) / 60.0f, -1.0f, 1.0f);
    f[39] = (d.round_order[0] == me) ? 1.0f : 0.0f;
    f[40] = static_cast<float>(me_topo.size_hist[0]) / 10.0f;
    f[41] = static_cast<float>(me_topo.size_hist[1]) / 10.0f;
    f[42] = static_cast<float>(me_topo.size_hist[2]) / 10.0f;
    f[43] = static_cast<float>(me_topo.size_hist[3]) / 6.0f;
    f[44] = static_cast<float>(me_topo.size_hist[4]) / 4.0f;
    // Dual-edition global conditioning [59..64] (previously always 0)
    f[59] = is_1st_f;
    f[60] = d.is_1st_edition ? 0.0f : 1.0f;
    f[61] = can_me_buy_now ? 1.0f : 0.0f;
    f[62] = d.is_1st_edition ? 1.0f : (2.0f / 3.0f);
    f[63] = d.is_1st_edition ? (2.0f / 3.0f) : 1.0f;
    f[64] = clampf(static_cast<float>(me_eg_k_vp_all - opp_eg_k_vp_all) / 30.0f, -1.0f, 1.0f);
    f[67] = static_cast<float>(me_dice_left) / 2.0f;
    f[68] = static_cast<float>(opp_dice_left) / 2.0f;
  }

  // ---- 2. Player tokens (type 1, 2 tokens: self first, opp second) ----
  for (int idx = 0; idx < 2; ++idx) {
    int seat = (idx == 0) ? me : opp;
    const auto& ps = d.players[at(seat)];
    const auto& other = d.players[at(1 - seat)];
    const auto& psum = (idx == 0) ? me_sum : opp_sum;
    float* f = push_token(idx == 0 ? kEntSelf : kEntOpp, 0, kTypePlayer, 0, 0, 0, 0, 0, 0, 0);
    f[0] = (idx == 0) ? 1.0f : 0.0f;
    f[1] = (d.current_player == seat) ? 1.0f : 0.0f;
    f[2] = clampf(static_cast<float>(ps.vp) / 200.0f, 0.0f, 1.5f);
    f[3] = clampf(static_cast<float>(ps.vp - other.vp) / 60.0f, -1.0f, 1.0f);
    f[4] = clampf(static_cast<float>(ps.silver) / 10.0f, 0.0f, 1.5f);
    f[5] = clampf(static_cast<float>(ps.workers) / 10.0f, 0.0f, 1.5f);
    f[6] = static_cast<float>(ps.bridge_pos) / 6.0f;
    bool ahead = (ps.bridge_pos > other.bridge_pos) ||
                 (ps.bridge_pos == other.bridge_pos && ps.bridge_prio > other.bridge_prio);
    f[7] = ahead ? 1.0f : 0.0f;
    f[8] = static_cast<float>(ps.mines_count) / 3.0f;
    f[9] = static_cast<float>(ps.bonus_tiles_count) / 6.0f;
    f[10] = static_cast<float>(ps.empty_hex_count()) / 37.0f;
    f[11] = static_cast<float>(ps.storage_count()) / 3.0f;
    f[12] = static_cast<float>(ps.goods_color_count()) / 3.0f;
    int unsold = 0, sold = 0, sold_types = 0;
    for (int c = 0; c < kNumGoodsColors; ++c) {
      unsold += ps.goods[at(c)];
      sold += ps.sold_goods[at(c)];
      if (ps.sold_goods[at(c)] > 0) ++sold_types;
    }
    f[13] = clampf(static_cast<float>(unsold) / 10.0f, 0.0f, 1.5f);
    f[14] = clampf(static_cast<float>(sold) / 15.0f, 0.0f, 1.5f);
    f[15] = static_cast<float>(sold_types) / 6.0f;
    f[16] = static_cast<float>(d.dice[at(seat)][0]) / 6.0f;
    f[17] = static_cast<float>(d.dice[at(seat)][1]) / 6.0f;
    const auto& stopo = (idx == 0) ? me_topo : opp_topo;
    f[18] = compute_dice_coverage(ps, d.board_for(seat), psum.frontier_mask);
    int eg_k_vp = BurgundyRules::compute_endgame_knowledge_vp(ps, d.is_1st_edition);
    f[19] = clampf(static_cast<float>(eg_k_vp) / 40.0f, 0.0f, 1.5f);
    for (int k = 1; k <= 14; ++k) f[19 + k] = ps.has_k(k) ? 1.0f : 0.0f;
    f[34] = ps.has_k(15) ? 1.0f : 0.0f;
    f[35] = ps.has_k(24) ? 1.0f : 0.0f;
    f[36] = ps.has_k(25) ? 1.0f : 0.0f;
    f[37] = ps.has_k(26) ? 1.0f : 0.0f;
    // Exact K16..K23 building-scoring knowledge one-hot [38..45]
    for (int i = 0; i < 8; ++i) f[38 + i] = ps.has_k(16 + i) ? 1.0f : 0.0f;
    // Built building counts [46..53]
    for (int b = 0; b < kNumBuildings; ++b) {
      f[46 + b] = clampf(static_cast<float>(psum.bld_count[at(b)]) / 4.0f, 0.0f, 1.5f);
    }
    // Animal total heads per species [54..57]
    for (int a = 0; a < kNumAnimals; ++a) {
      f[54 + a] = clampf(static_cast<float>(psum.anim_heads[at(a)]) / 12.0f, 0.0f, 1.5f);
    }
    // Per-category current score breakdown [58..63]
    static constexpr float kCatScale[6] = {80.f, 20.f, 30.f, 40.f, 20.f, 40.f};
    for (int c = 0; c < 6; ++c) {
      f[58 + c] = clampf(static_cast<float>(ps.score_cat[at(c)]) / kCatScale[c], 0.0f, 1.5f);
    }
    f[64] = static_cast<float>(psum.done_regs) / static_cast<float>(std::max(1, stopo.num_regions));
    f[65] = static_cast<float>(stopo.num_regions) / 24.0f;
    f[66] = static_cast<float>((d.dice[at(seat)][0] > 0 ? 1 : 0) + (d.dice[at(seat)][1] > 0 ? 1 : 0)) / 2.0f;
    f[67] = (ps.silver >= 2 && (d.current_player != seat || !d.bought_this_turn)) ? 1.0f : 0.0f;
    int proj_vp = ps.vp + unsold + ps.silver + (ps.workers / 2) + eg_k_vp;
    f[68] = clampf(static_cast<float>(proj_vp) / 220.0f, 0.0f, 1.5f);
    if (v3_mode) {
      const auto& plan = (idx == 0) ? me_plan : opp_plan;
      const auto& other_plan = (idx == 0) ? opp_plan : me_plan;
      f[69] = clampf(static_cast<float>(plan.rem_total_game_dice) / 20.0f, 0.0f, 1.5f);
      f[70] = static_cast<float>(plan.dead_storage_count) / 3.0f;
      f[71] = clampf(static_cast<float>(plan.realizable_storage_vp) / 40.0f, 0.0f, 1.5f);
      f[72] = clampf(static_cast<float>(plan.sellable_goods_net_vp) / 25.0f, 0.0f, 1.5f);
      f[73] = clampf(static_cast<float>(plan.full_proj_vp) / 220.0f, 0.0f, 1.5f);
      f[74] = clampf(static_cast<float>(plan.full_proj_vp - other_plan.full_proj_vp) / 60.0f, -1.0f, 1.0f);
    }
  }

  // ---- 3. DepotGoods / ColorHub tokens (type 2, 6 tokens, rel_key = 1+dep, link0 = 7+dep) ----
  for (int dep = 0; dep < kNumDepots; ++dep) {
    float* f = push_token(kEntDepotGoodsBase + dep, kAnchorDepotGoodsBase + dep + 1,
                          kTypeDepotGoods, 0, 0, 0,
                          /*rel_key=*/1 + dep, /*link0=*/7 + dep, 0, 0);
    f[dep] = 1.0f;
    int total_g = 0, takeable_me = 0, takeable_opp = 0;
    int free_slots_me = kGoodsStorageCap - me_ps.goods_color_count();
    int free_slots_opp = kGoodsStorageCap - opp_ps.goods_color_count();
    for (int c = 0; c < kNumGoodsColors; ++c) {
      int cnt = d.depot_goods[at(dep)][at(c)];
      f[6 + c] = clampf(static_cast<float>(cnt) / 4.0f, 0.0f, 1.5f);
      total_g += cnt;
      if (cnt > 0 && (me_ps.goods[at(c)] > 0 || free_slots_me > 0)) takeable_me += cnt;
      if (cnt > 0 && (opp_ps.goods[at(c)] > 0 || free_slots_opp > 0)) takeable_opp += cnt;
    }
    f[12] = clampf(static_cast<float>(total_g) / 6.0f, 0.0f, 1.5f);
    f[13] = clampf(static_cast<float>(takeable_me) / 6.0f, 0.0f, 1.5f);
    f[14] = clampf(static_cast<float>(me_ps.goods[at(dep)]) / 5.0f, 0.0f, 1.5f);
    f[15] = (me_ps.goods[at(dep)] > 0) ? 1.0f : 0.0f;
    f[16] = (me_ps.sold_goods[at(dep)] > 0) ? 1.0f : 0.0f;
    f[17] = clampf(static_cast<float>(me_ps.sold_goods[at(dep)]) / 5.0f, 0.0f, 1.5f);
    f[18] = clampf(static_cast<float>(opp_ps.goods[at(dep)]) / 5.0f, 0.0f, 1.5f);
    f[19] = (opp_ps.sold_goods[at(dep)] > 0) ? 1.0f : 0.0f;
    if (me_ps.goods[at(dep)] > 0) {
      if (me_free) f[20] = 1.0f;
      else if (me_d0 > 0) {
        int w = BurgundyRules::sell_workers_needed(me_ps, dep, me_d0, false);
        f[20] = (w <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w)) : 0.0f;
      }
      if (!me_free && me_d1 > 0) {
        int w = BurgundyRules::sell_workers_needed(me_ps, dep, me_d1, false);
        f[21] = (w <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w)) : 0.0f;
      }
    }
    f[22] = static_cast<float>(d.goods_bag[at(dep)]) / 7.0f;
    int total_c = kColorTotalHexes[at(dep)];
    int me_filled = __builtin_popcountll(me_ps.filled_mask & me_topo.color_mask[at(dep)]);
    int opp_filled = __builtin_popcountll(opp_ps.filled_mask & opp_topo.color_mask[at(dep)]);
    int me_rem = total_c - me_filled;
    int opp_rem = total_c - opp_filled;
    f[23] = static_cast<float>(me_filled) / static_cast<float>(total_c);
    f[24] = static_cast<float>(me_rem) / 12.0f;
    f[25] = static_cast<float>(opp_filled) / static_cast<float>(total_c);
    f[26] = static_cast<float>(opp_rem) / 12.0f;
    f[27] = (d.color_bonus_claimed[at(dep)] == 0) ? 1.0f : 0.0f;
    f[28] = (d.color_bonus_claimed[at(dep)] == 1) ? 1.0f : 0.0f;
    f[29] = (d.color_bonus_first_seat[at(dep)] == me) ? 1.0f : 0.0f;
    f[30] = (d.color_bonus_first_seat[at(dep)] == opp) ? 1.0f : 0.0f;
    int next_dep = (dep + 1) % kNumDepots;
    int pair_g = total_g;
    for (int c = 0; c < kNumGoodsColors; ++c) pair_g += d.depot_goods[at(next_dep)][at(c)];
    f[31] = clampf(static_cast<float>(pair_g) / 8.0f, 0.0f, 1.5f);

    // V2 additions [32..37]
    f[32] = clampf(static_cast<float>(takeable_opp) / 6.0f, 0.0f, 1.5f);
    if (opp_ps.goods[at(dep)] > 0 && opp_dice_left > 0) {
      int ow = 99;
      if (opp_d0 > 0) ow = std::min(ow, BurgundyRules::sell_workers_needed(opp_ps, dep, opp_d0, false));
      if (opp_d1 > 0) ow = std::min(ow, BurgundyRules::sell_workers_needed(opp_ps, dep, opp_d1, false));
      f[33] = (ow <= opp_ps.workers) ? (1.0f - 0.25f * static_cast<float>(ow)) : 0.0f;
    }
    if (me_ps.goods[at(dep)] > 0) {
      int svp = me_ps.goods[at(dep)] * (2 + (me_ps.has_k(3) ? 1 : 0)) + (me_ps.has_k(4) ? 2 : 1);
      f[34] = clampf(static_cast<float>(svp) / 15.0f, 0.0f, 1.5f);
    }
    f[35] = (future_goods[at(dep)] > 0) ? 1.0f : 0.0f;
    f[36] = (me_rem == 1 && d.color_bonus_claimed[at(dep)] < 2) ? 1.0f : 0.0f;
    f[37] = (opp_rem == 1 && d.color_bonus_claimed[at(dep)] < 2) ? 1.0f : 0.0f;
    // Dual-edition goods/#15 marginal signals [65..67] (previously always 0)
    f[65] = is_1st_f;
    f[66] = (me_ps.sold_goods[at(dep)] == 0 && me_ps.has_k(15))
                ? (d.is_1st_edition ? 1.0f : (2.0f / 3.0f))
                : 0.0f;
    f[67] = (opp_ps.sold_goods[at(dep)] == 0 && opp_ps.has_k(15))
                ? (d.is_1st_edition ? 1.0f : (2.0f / 3.0f))
                : 0.0f;
  }

  // ---- 4. DepotTile tokens (type 3, 12 tokens, rel_key = 7+col, link0 = 1+dep) ----
  for (int slot = 0; slot < kTotalDepotSlots; ++slot) {
    int dep = slot / kDepotSlots2P;
    int tid = d.depot_tiles[at(slot)];
    int col = (tid >= 0) ? tile_color(tid) : kDepot2PColors[at(dep)][at(slot % kDepotSlots2P)];
    float* f = push_token(kEntDepotTileBase + slot, kAnchorDepotTileBase + slot + 1,
                          kTypeDepotTile, 0, 0, 0,
                          /*rel_key=*/7 + col, /*link0=*/1 + dep, 0, 0);
    f[0] = (tid >= 0) ? 1.0f : 0.0f;
    f[1] = static_cast<float>(dep + 1) / 6.0f;
    if (tid >= 0) {
      write_tile_identity_v2(f, 2, tid, me_ps, opp_ps, me_sum, opp_sum, d.phase, d.is_1st_edition);
      int w0 = 99, w1 = 99;
      if (me_free) {
        f[36] = 1.0f;
        w0 = 0;
      } else if (me_d0 > 0) {
        w0 = BurgundyRules::take_workers_needed(me_ps, dep, me_d0, false);
        f[36] = (w0 <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w0)) : 0.0f;
      }
      if (!me_free && me_d1 > 0) {
        w1 = BurgundyRules::take_workers_needed(me_ps, dep, me_d1, false);
        f[37] = (w1 <= me_ps.workers) ? (1.0f - 0.25f * static_cast<float>(w1)) : 0.0f;
      }
      // Best placement die if we take with d0/d1 (other remaining die)
      int other_die = (me_d0 > 0 && me_d1 > 0) ? ((w0 <= w1) ? me_d1 : me_d0) : 0;
      auto mr = eval_tile_fast(d, me, tid, me_sum.frontier_mask, other_die);
      auto orr = eval_tile_fast(d, opp, tid, opp_sum.frontier_mask);
      f[38] = clampf(static_cast<float>(mr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[39] = clampf(static_cast<float>(mr.best_vp) / 25.0f, 0.0f, 1.5f);
      f[40] = clampf(static_cast<float>(orr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[41] = clampf(static_cast<float>(orr.best_vp) / 25.0f, 0.0f, 1.5f);
      f[42] = (!d.bought_this_turn && (!d.is_1st_edition || (d.pending_len == 0 && d.free_actions == 0)) && me_ps.has_k(6) && me_ps.silver >= 2) ? 1.0f : 0.0f;
      f[43] = (!d.is_1st_edition && !d.bought_this_turn && me_ps.has_k(6) && me_ps.workers >= 2) ? 1.0f : 0.0f;
      if (pf.kind == kPendBldTake && ((pf.param0 >> col) & 1)) f[44] = 1.0f;
      int tot = kColorTotalHexes[at(col)];
      f[45] = static_cast<float>(tot - __builtin_popcountll(me_ps.filled_mask & me_topo.color_mask[at(col)])) / 12.0f;
      f[46] = static_cast<float>(tot - __builtin_popcountll(opp_ps.filled_mask & opp_topo.color_mask[at(col)])) / 12.0f;

      // V2 2p opponent snatch threat & tempo [47..53]
      if (opp_dice_left > 0) {
        int ow = 99;
        if (opp_d0 > 0) ow = std::min(ow, BurgundyRules::take_workers_needed(opp_ps, dep, opp_d0, false));
        if (opp_d1 > 0) ow = std::min(ow, BurgundyRules::take_workers_needed(opp_ps, dep, opp_d1, false));
        if (ow <= opp_ps.workers) {
          f[47] = 1.0f - 0.25f * static_cast<float>(ow);
          if (ow == 0) f[48] = 1.0f;
        }
      }
      f[49] = opp_can_buy_k6 ? 1.0f : 0.0f;
      if (other_die > 0 && mr.best_place_w_for_die <= me_ps.workers) {
        f[50] = 1.0f - 0.25f * static_cast<float>(mr.best_place_w_for_die);
      }
      f[51] = mr.completes_area ? 1.0f : 0.0f;
      f[52] = orr.completes_area ? 1.0f : 0.0f;
      bool dup_st = (col == kColBuilding) ? ((me_storage_bld_mask & (1u << tile_building(tid))) != 0)
                                          : ((me_storage_color_mask & (1u << col)) != 0);
      f[53] = dup_st ? 1.0f : 0.0f;
      // Dual-edition depot-tile features [54..57] (previously always 0)
      f[54] = is_1st_f;
      f[55] = is_edition_sensitive_tile(tid) ? 1.0f : 0.0f;
      f[56] = compute_tile_edition_vp_delta(tid, me_ps, d.phase, d.is_1st_edition);
      const bool can_buy_dep_now = !d.is_1st_edition && pf.kind == kPendTownHall &&
                                   BurgundyRules::can_buy_tile_now(d, me) &&
                                   me_ps.has_k(6) && (me_ps.silver >= 2 || me_ps.workers >= 2);
      f[57] = (can_buy_dep_now && mr.legal_hexes > 0) ? 1.0f : 0.0f;
      if (v3_mode) {
        const bool dead_take =
            !can_place_on_me_final(tid) ||
            (!is_chain_placer_tid(tid) && (me_plan.rem_total_game_dice + me_plan.in_flight_placements < 2));
        f[58] = dead_take ? 1.0f : 0.0f;
      }
    }
  }

  // ---- 5. BlackTile tokens (type 4, 4 tokens, rel_key = 7+col) ----
  for (int bs = 0; bs < kBlackSlots2P; ++bs) {
    int tid = d.black_tiles[at(bs)];
    int col = (tid >= 0) ? tile_color(tid) : -1;
    float* f = push_token(kEntBlackTileBase + bs, kAnchorBlackTileBase + bs + 1,
                          kTypeBlackTile, 0, 0, 0,
                          /*rel_key=*/col >= 0 ? (7 + col) : 0, 0, 0, 0);
    f[0] = (tid >= 0) ? 1.0f : 0.0f;
    if (tid >= 0) {
      write_tile_identity_v2(f, 2, tid, me_ps, opp_ps, me_sum, opp_sum, d.phase, d.is_1st_edition);
      auto mr = eval_tile_fast(d, me, tid, me_sum.frontier_mask, me_d0);
      auto orr = eval_tile_fast(d, opp, tid, opp_sum.frontier_mask);
      f[38] = clampf(static_cast<float>(mr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[39] = clampf(static_cast<float>(mr.best_vp) / 25.0f, 0.0f, 1.5f);
      f[40] = clampf(static_cast<float>(orr.legal_hexes) / 4.0f, 0.0f, 1.0f);
      f[41] = clampf(static_cast<float>(orr.best_vp) / 25.0f, 0.0f, 1.5f);
      f[42] = (!d.bought_this_turn && (!d.is_1st_edition || (d.pending_len == 0 && d.free_actions == 0)) && me_ps.silver >= 2) ? 1.0f : 0.0f;
      f[43] = (!d.is_1st_edition && !d.bought_this_turn && me_ps.has_k(6) && me_ps.workers >= 2) ? 1.0f : 0.0f;
      int tot = kColorTotalHexes[at(col)];
      f[45] = static_cast<float>(tot - __builtin_popcountll(me_ps.filled_mask & me_topo.color_mask[at(col)])) / 12.0f;
      f[46] = static_cast<float>(tot - __builtin_popcountll(opp_ps.filled_mask & opp_topo.color_mask[at(col)])) / 12.0f;
      f[49] = opp_can_buy_black ? 1.0f : 0.0f;
      if (me_d0 > 0 && mr.best_place_w_for_die <= me_ps.workers) {
        f[50] = 1.0f - 0.25f * static_cast<float>(mr.best_place_w_for_die);
      }
      f[51] = mr.completes_area ? 1.0f : 0.0f;
      f[52] = orr.completes_area ? 1.0f : 0.0f;
      bool dup_st = (col == kColBuilding) ? ((me_storage_bld_mask & (1u << tile_building(tid))) != 0)
                                          : ((me_storage_color_mask & (1u << col)) != 0);
      f[53] = dup_st ? 1.0f : 0.0f;
      // Dual-edition black-tile features [54..57] (previously always 0)
      f[54] = is_1st_f;
      f[55] = is_edition_sensitive_tile(tid) ? 1.0f : 0.0f;
      f[56] = compute_tile_edition_vp_delta(tid, me_ps, d.phase, d.is_1st_edition);
      const bool can_buy_blk_now = !d.is_1st_edition && pf.kind == kPendTownHall &&
                                   BurgundyRules::can_buy_tile_now(d, me) &&
                                   (me_ps.silver >= 2 || (me_ps.has_k(6) && me_ps.workers >= 2));
      f[57] = (can_buy_blk_now && mr.legal_hexes > 0) ? 1.0f : 0.0f;
      if (v3_mode) {
        const bool dead_take =
            !can_place_on_me_final(tid) ||
            (!is_chain_placer_tid(tid) && (me_plan.rem_total_game_dice + me_plan.in_flight_placements < 1));
        f[58] = dead_take ? 1.0f : 0.0f;
      }
    }
  }

  // ---- 6. StorageTile tokens (type 5, 6 tokens, rel_key = 7+col) ----
  for (int side = 0; side < 2; ++side) {
    int seat = (side == 0) ? me : opp;
    const auto& ps = d.players[at(seat)];
    const auto& other_ps = d.players[at(1 - seat)];
    const auto& psum = (side == 0) ? me_sum : opp_sum;
    const auto& osum = (side == 0) ? opp_sum : me_sum;
    for (int s = 0; s < kStorageCap; ++s) {
      int tid = ps.storage[at(s)];
      int col = (tid >= 0) ? tile_color(tid) : -1;
      int anc = (side == 0) ? (kAnchorStorageBase + s + 1) : 0;
      float* f = push_token(kEntStorageBase + side * 3 + s, anc, kTypeStorage,
                            0, 0, 0,
                            /*rel_key=*/col >= 0 ? (7 + col) : 0, 0, 0, 0);
      f[0] = (tid >= 0) ? 1.0f : 0.0f;
      f[1] = (side == 0) ? 1.0f : 0.0f;
      f[65] = is_1st_f;
      if (tid >= 0) {
        if (!v3_mode) {
          if (surgical_v2_mode && suppress_frontier_dup[at(side)][at(s)]) {
            write_tile_identity_v2(f, 2, tid, ps, other_ps, psum, osum, d.phase, d.is_1st_edition);
            if (col == kColBuilding) {
              f[2 + 14] = 0.0f;
              f[2 + 15] = 0.0f;
            } else if (col == kColLivestock) {
              f[2 + 11] = 0.0f;
            } else if (col == kColKnowledge) {
              f[2 + 32] = 0.0f;
              f[2 + 33] = 0.0f;
              f[66] = 0.0f;
            }
            f[36] = f[37] = f[38] = f[39] = 0.0f;
            f[42] = f[43] = f[44] = 0.0f;
            if (side == 0 && pf.kind == kPendDiscardForTile) f[41] = 1.0f;
          } else {
            write_tile_identity_v2(f, 2, tid, ps, other_ps, psum, osum, d.phase, d.is_1st_edition);
            f[66] = compute_tile_edition_vp_delta(tid, ps, d.phase, d.is_1st_edition);
            auto r = eval_tile_fast(d, seat, tid, psum.frontier_mask);
            f[36] = clampf(static_cast<float>(r.legal_hexes) / 4.0f, 0.0f, 1.0f);
            f[37] = clampf(static_cast<float>(r.best_vp) / 25.0f, 0.0f, 1.5f);
            f[42] = r.completes_area ? 1.0f : 0.0f;
            f[43] = r.completes_color_bonus ? 1.0f : 0.0f;
            f[44] = clampf(static_cast<float>(r.legal_hexes) / 6.0f, 0.0f, 1.0f);
            if (side == 0) {
              int min_w0 = 99, min_w1 = 99;
              uint64_t cand = psum.frontier_mask & me_topo.color_mask[at(col)];
              while (cand) {
                int h = __builtin_ctzll(cand);
                cand &= (cand - 1);
                if (!BurgundyRules::can_place_tile_on_hex(ps, d.board_for(me), tid, h)) continue;
                if (me_free) min_w0 = 0;
                else if (me_d0 > 0) min_w0 = std::min(min_w0, BurgundyRules::placement_workers_needed(ps, tid, h, me_d0, false));
                if (!me_free && me_d1 > 0) min_w1 = std::min(min_w1, BurgundyRules::placement_workers_needed(ps, tid, h, me_d1, false));
              }
              if (min_w0 <= ps.workers) f[38] = 1.0f - 0.25f * static_cast<float>(min_w0);
              if (min_w1 <= ps.workers) f[39] = 1.0f - 0.25f * static_cast<float>(min_w1);
              if (pf.kind == kPendPlaceHex && pf.param0 == s) f[40] = 1.0f;
              if (pf.kind == kPendDiscardForTile) f[41] = 1.0f;
            }
          }
        } else {
          const auto& splan = (side == 0) ? me_plan : opp_plan;
          if (!splan.assigned[at(s)]) {
            write_tile_identity_v2(f, 2, tid, ps, other_ps, psum, osum, d.phase, d.is_1st_edition);
            const uint64_t all_empty = (~ps.filled_mask) & ((uint64_t{1} << kNumHexes) - 1);
            const bool phase_ad_nonfrontier_live =
                (d.phase < 4) &&
                (eval_tile_fast(d, seat, tid, psum.frontier_mask).legal_hexes == 0) &&
                (eval_tile_fast(d, seat, tid, all_empty).legal_hexes > 0);
            if (phase_ad_nonfrontier_live) {
              f[66] = compute_tile_edition_vp_delta(tid, ps, d.phase, d.is_1st_edition);
              if (side == 0 && pf.kind == kPendDiscardForTile) f[41] = 1.0f;
            } else {
              // Zero out synergy/value fields for dead/excess storage tiles
              f[2 + 14] = 0.0f;
              f[2 + 15] = 0.0f;
              f[2 + 11] = 0.0f;
              if (col == kColKnowledge) {
                f[2 + 32] = 0.0f;
                f[2 + 33] = 0.0f;
                f[66] = 0.0f;
              }
              if (side == 0 && pf.kind == kPendDiscardForTile) f[41] = 1.0f;
              f[45] = 1.0f;  // is_dead_or_excess
            }
          } else {
            const auto& pre_d = splan.pre_d[at(s)];
            const auto& pre_vps = pre_d.players[at(seat)];
            const auto& pre_psum = splan.pre_sum[at(s)];
            const uint64_t pre_front = splan.pre_frontier[at(s)];
            write_tile_identity_v2(f, 2, tid, pre_vps, other_ps, pre_psum, osum, d.phase, d.is_1st_edition);
            f[66] = compute_tile_edition_vp_delta(tid, pre_vps, d.phase, d.is_1st_edition);
            auto r = eval_tile_fast(pre_d, seat, tid, pre_front);
            f[36] = clampf(static_cast<float>(r.legal_hexes) / 4.0f, 0.0f, 1.0f);
            f[37] = clampf(static_cast<float>(r.best_vp) / 25.0f, 0.0f, 1.5f);
            f[42] = r.completes_area ? 1.0f : 0.0f;
            f[43] = r.completes_color_bonus ? 1.0f : 0.0f;
            f[44] = clampf(static_cast<float>(r.legal_hexes) / 6.0f, 0.0f, 1.0f);
            if (side == 0) {
              int min_w0 = 99, min_w1 = 99;
              uint64_t cand = pre_front & me_topo.color_mask[at(col)];
              while (cand) {
                int h = __builtin_ctzll(cand);
                cand &= (cand - 1);
                if (!BurgundyRules::can_place_tile_on_hex(pre_vps, d.board_for(me), tid, h)) continue;
                if (me_free) min_w0 = 0;
                else if (me_d0 > 0) min_w0 = std::min(min_w0, BurgundyRules::placement_workers_needed(pre_vps, tid, h, me_d0, false));
                if (!me_free && me_d1 > 0) min_w1 = std::min(min_w1, BurgundyRules::placement_workers_needed(pre_vps, tid, h, me_d1, false));
              }
              if (min_w0 <= pre_vps.workers) f[38] = 1.0f - 0.25f * static_cast<float>(min_w0);
              if (min_w1 <= pre_vps.workers) f[39] = 1.0f - 0.25f * static_cast<float>(min_w1);
              if (pf.kind == kPendPlaceHex && pf.param0 == s) f[40] = 1.0f;
              if (pf.kind == kPendDiscardForTile) f[41] = 1.0f;
            }
            f[46] = clampf(static_cast<float>(splan.assigned_total_vp[at(s)]) / 30.0f, 0.0f, 1.5f);
          }
        }
      }
    }
  }

  // ---- 7 & 8. OwnHex (37, grp=1, rel_key=13+reg) + OppHex (37, grp=2, rel_key=37+reg) ----
  const int pending_slot = (pf.kind == kPendPlaceHex && d.current_player == me) ? pf.param0 : -1;
  const int pending_tid = (pending_slot >= 0) ? me_ps.storage[at(pending_slot)] : -1;
  const int pending_die_mode = (pf.kind == kPendPlaceHex) ? pf.param1 : -1;
  const int pending_die_val = (pending_die_mode == 0) ? me_d0 : (pending_die_mode == 1 ? me_d1 : 0);
  const bool pending_is_free = (pending_die_mode == 2);

  for (int side = 0; side < 2; ++side) {
    int seat = (side == 0) ? me : opp;
    const auto& ps = d.players[at(seat)];
    const auto& other_ps = d.players[at(1 - seat)];
    const auto& psum = (side == 0) ? me_sum : opp_sum;
    const int pos_grp = (side == 0) ? 1 : 2;
    const int reg_rel_base = (side == 0) ? 13 : 37;
    const int sd0 = (side == 0) ? me_d0 : opp_d0;
    const int sd1 = (side == 0) ? me_d1 : opp_d1;
    const bool sfree = (side == 0) ? me_free : false;
    const auto& stopo = (side == 0) ? me_topo : opp_topo;
    const int sbid = d.board_for(seat);

    for (int h = 0; h < kNumHexes; ++h) {
      const auto& hd = stopo.hexes[at(h)];
      int anc = (side == 0) ? (kAnchorOwnHexBase + h + 1) : 0;
      int typ = (side == 0) ? kTypeOwnHex : kTypeOppHex;
      int reg_rel_id = reg_rel_base + hd.region;
      float* f = push_token(/*entity_id=*/0, anc, typ,
                            pos_grp, hd.q, hd.r,
                            /*rel_key=*/reg_rel_id,
                            /*link0=*/1 + (hd.die - 1),
                            /*link1=*/7 + hd.color,
                            /*link2=*/reg_rel_id);

      bool filled = ((ps.filled_mask & (uint64_t{1} << h)) != 0);
      bool frontier = (!filled && ((psum.frontier_mask & (uint64_t{1} << h)) != 0));
      f[0] = filled ? 1.0f : 0.0f;
      f[1] = frontier ? 1.0f : 0.0f;

      int ncnt = stopo.neighbor_count[at(h)];
      int filled_nb = __builtin_popcountll(ps.filled_mask & stopo.neighbor_mask[at(h)]);
      int empty_nb = ncnt - filled_nb;
      uint32_t adj_unfilled_regs = 0;
      int same_reg_nb = 0;
      float small_reg_nb_score = 0.0f;
      for (int ni = 0; ni < ncnt; ++ni) {
        int nh = stopo.neighbors[at(h)][at(ni)];
        const auto& nhd = stopo.hexes[at(nh)];
        if (nhd.region == hd.region) ++same_reg_nb;
        if ((ps.filled_mask & (uint64_t{1} << nh)) == 0) {
          adj_unfilled_regs |= (uint32_t{1} << nhd.region);
          int nrsz = stopo.region_size[at(nhd.region)];
          if (nrsz == 1) small_reg_nb_score += 1.0f;
          else if (nrsz == 2) small_reg_nb_score += 0.55f;
          else if (nrsz == 3) small_reg_nb_score += 0.25f;
        }
      }
      f[2] = static_cast<float>(empty_nb) / 6.0f;
      f[3] = clampf(static_cast<float>(__builtin_popcount(adj_unfilled_regs)) / 5.0f, 0.0f, 1.0f);
      f[4 + hd.color] = 1.0f;
      f[10 + (hd.die - 1)] = 1.0f;

      int reg = hd.region;
      int rsize = stopo.region_size[at(reg)];
      int rfilled = __builtin_popcountll(ps.filled_mask & stopo.region_mask[at(reg)]);
      int rrem = rsize - rfilled;
      f[16] = static_cast<float>(rsize) / 8.0f;
      f[17] = static_cast<float>(rfilled) / static_cast<float>(std::max(1, rsize));
      f[18] = (rrem == 1 && !filled) ? 1.0f : 0.0f;
      f[19] = (rrem > 0) ? (1.0f / static_cast<float>(rrem)) : 0.0f;
      f[20] = static_cast<float>(kAreaPoints[at(rsize)] + kPhaseBonus[at(d.phase)]) / 46.0f;

      if (filled) {
        int tid = ps.duchy[at(h)];
        int b = tile_building(tid);
        if (b >= 0) f[21 + b] = 1.0f;
        int a = tile_animal(tid);
        if (a >= 0) {
          f[29 + a] = 1.0f;
          f[33] = static_cast<float>(tile_animal_count(tid)) / 4.0f;
        }
      } else {
        // Per-slot storage placement preview [43..51] for BOTH OwnHex & OppHex!
        if (!v3_mode) {
          if (frontier) {
            bool any_st = false;
            for (int s = 0; s < kStorageCap; ++s) {
              if (surgical_v2_mode && suppress_frontier_dup[at(side)][at(s)]) continue;
              int stid = ps.storage[at(s)];
              if (stid < 0) continue;
              if (BurgundyRules::can_place_tile_on_hex(ps, sbid, stid, h)) {
                any_st = true;
                f[43 + s * 3 + 0] = 1.0f;
                int mw = 99;
                if (sfree) mw = 0;
                else {
                  if (sd0 > 0) mw = std::min(mw, BurgundyRules::placement_workers_needed(ps, stid, h, sd0, false));
                  if (sd1 > 0) mw = std::min(mw, BurgundyRules::placement_workers_needed(ps, stid, h, sd1, false));
                }
                if (mw <= ps.workers) f[43 + s * 3 + 1] = 1.0f - 0.25f * static_cast<float>(mw);
                int ivp = BurgundyRules::preview_placement_immediate_vp(d, seat, stid, h);
                f[43 + s * 3 + 2] = clampf(static_cast<float>(ivp) / 25.0f, 0.0f, 1.5f);
              }
            }
            if (side == 0) f[34] = any_st ? 1.0f : 0.0f;
          }
        } else {
          const auto& splan = (side == 0) ? me_plan : opp_plan;
          bool any_st = false;
          for (int s = 0; s < kStorageCap; ++s) {
            if (!splan.assigned[at(s)]) continue;
            if ((splan.pre_frontier[at(s)] & (uint64_t{1} << h)) == 0) continue;
            int stid = ps.storage[at(s)];
            if (stid < 0) continue;
            const auto& pre_d = splan.pre_d[at(s)];
            const auto& pre_vps = pre_d.players[at(seat)];
            if (BurgundyRules::can_place_tile_on_hex(pre_vps, sbid, stid, h)) {
              any_st = true;
              f[43 + s * 3 + 0] = 1.0f;
              int mw = 99;
              if (sfree) mw = 0;
              else {
                if (sd0 > 0) mw = std::min(mw, BurgundyRules::placement_workers_needed(pre_vps, stid, h, sd0, false));
                if (sd1 > 0) mw = std::min(mw, BurgundyRules::placement_workers_needed(pre_vps, stid, h, sd1, false));
              }
              if (mw <= pre_vps.workers) f[43 + s * 3 + 1] = 1.0f - 0.25f * static_cast<float>(mw);
              int ivp = BurgundyRules::preview_placement_immediate_vp(pre_d, seat, stid, h);
              f[43 + s * 3 + 2] = clampf(static_cast<float>(ivp) / 25.0f, 0.0f, 1.5f);
            }
          }
          if (side == 0) f[34] = any_st ? 1.0f : 0.0f;
        }
        if (side == 0 && pending_tid >= 0 &&
            BurgundyRules::can_place_tile_on_hex(ps, sbid, pending_tid, h)) {
          int w = BurgundyRules::placement_workers_needed(ps, pending_tid, h, pending_die_val, pending_is_free);
          if (w <= ps.workers) {
            f[35] = 1.0f;
            f[36] = 1.0f - 0.25f * static_cast<float>(w);
            f[37] = clampf(static_cast<float>(BurgundyRules::preview_placement_immediate_vp(d, me, pending_tid, h)) / 25.0f, 0.0f, 1.5f);
          }
        }
      }

      f[38] = (side == 0 && pf.kind == kPendChooseStartCastle && hd.color == kColCastle) ? 1.0f : 0.0f;
      f[39] = clampf(small_reg_nb_score / 4.0f, 0.0f, 1.0f);
      f[40] = static_cast<float>(ncnt) / 6.0f;
      f[41] = static_cast<float>(same_reg_nb) / 6.0f;
      f[42] = static_cast<float>(filled_nb) / 6.0f;

      // Region-level building bitmask / pasture animal aggregates [52..59]
      if (hd.color == kColBuilding) {
        uint8_t bm = psum.reg_bld_mask[at(reg)];
        for (int b = 0; b < kNumBuildings; ++b) {
          if ((bm >> b) & 1u) f[52 + b] = 1.0f;
        }
      } else if (hd.color == kColLivestock) {
        for (int a = 0; a < kNumAnimals; ++a) {
          f[52 + a] = clampf(static_cast<float>(psum.reg_anim_heads[at(reg)][at(a)]) / 12.0f, 0.0f, 1.5f);
          f[56 + a] = clampf(static_cast<float>(psum.reg_anim_tiles[at(reg)][at(a)]) / 4.0f, 0.0f, 1.0f);
        }
      }

      // Strategic tempo & bonus indicators [60..64]
      if (!filled) {
        uint64_t cmask = stopo.color_mask[at(hd.color)];
        uint64_t new_mask = ps.filled_mask | (uint64_t{1} << h);
        if ((new_mask & cmask) == cmask && d.color_bonus_claimed[at(hd.color)] < 2) {
          f[60] = 1.0f;
        }
        if (frontier) {
          int mw = 99;
          if (sfree) mw = 0;
          else {
            if (sd0 > 0) mw = std::min(mw, worker_dist(sd0, hd.die));
            if (sd1 > 0) mw = std::min(mw, worker_dist(sd1, hd.die));
          }
          if (mw == 0) f[61] = 1.0f;
          if (mw <= ps.workers) f[62] = 1.0f - 0.25f * static_cast<float>(mw);
        }
      }
      f[63] = (side == 0) ? 1.0f : 0.0f;
      f[64] = (d.board_for(0) == d.board_for(1) && ((other_ps.filled_mask & (uint64_t{1} << h)) != 0)) ? 1.0f : 0.0f;
      // Dual-edition hex features [65..66] (previously always 0)
      f[65] = is_1st_f;
      f[66] = (f[60] > 0.5f && ps.has_k(26)) ? (d.is_1st_edition ? (2.0f / 3.0f) : 1.0f) : 0.0f;
    }
  }
}


std::vector<EncoderSymmetry> BurgundyTokenEncoder::symmetries() const {
  // Centered radius-3 universal hex grid (37 hexes: |q|<=3, |r|<=3, |q+r|<=3)
  // is closed under all 12 D6 axial symmetries (6 rotations x 2 reflections):
  //   q' = a*q + b*r,  r' = c*q + d*r  (e = f = 0).
  // All hex token features and relation IDs are isotropic, entity_id=0 on hexes,
  // and anchor_embedding=false, so even asymmetric printed boards gain exact
  // 12x virtual-orientation data augmentation at zero replay-buffer cost.
  static constexpr int kD6[12][4] = {
      { 1,  0,  0,  1},  // 0: identity
      { 0, -1,  1,  1},  // 1: rot 60
      {-1, -1,  1,  0},  // 2: rot 120
      {-1,  0,  0, -1},  // 3: rot 180
      { 0,  1, -1, -1},  // 4: rot 240
      { 1,  1, -1,  0},  // 5: rot 300
      { 0,  1,  1,  0},  // 6: reflect (swap q, r)
      { 1,  1,  0, -1},  // 7: reflect + rot 60
      { 1,  0, -1, -1},  // 8: reflect + rot 120
      { 0, -1, -1,  0},  // 9: reflect + rot 180
      {-1, -1,  0,  1},  // 10: reflect + rot 240
      {-1,  0,  1,  1},  // 11: reflect + rot 300
  };

  auto find_hex = [](int q, int r) -> int {
    for (int h = 0; h < kNumHexes; ++h) {
      if (kUniversalHexQ[at(h)] == q && kUniversalHexR[at(h)] == r) return h;
    }
    throw std::runtime_error("BurgundyTokenEncoder::symmetries: mapped hex out of 37-hex grid");
  };

  std::vector<EncoderSymmetry> out;
  out.reserve(12);
  for (int g = 0; g < 12; ++g) {
    const int a = kD6[g][0];
    const int b = kD6[g][1];
    const int c = kD6[g][2];
    const int d = kD6[g][3];

    EncoderSymmetry sym;
    sym.position_affine = {a, b, c, d, 0, 0};

    sym.anchor_map.resize(static_cast<size_t>(kNumAnchors + 1));
    std::iota(sym.anchor_map.begin(), sym.anchor_map.end(), 0);

    sym.action_map.resize(static_cast<size_t>(kActionSpace));
    std::iota(sym.action_map.begin(), sym.action_map.end(), 0);

    for (int h = 0; h < kNumHexes; ++h) {
      const int q = kUniversalHexQ[at(h)];
      const int r = kUniversalHexR[at(h)];
      const int gh = find_hex(a * q + b * r, c * q + d * r);
      sym.anchor_map[static_cast<size_t>(1 + kAnchorOwnHexBase + h)] = 1 + kAnchorOwnHexBase + gh;
      sym.action_map[static_cast<size_t>(kActPlaceHexBase + h)] = kActPlaceHexBase + gh;
    }
    out.push_back(std::move(sym));
  }
  return out;
}

}  // namespace board_ai::burgundy
