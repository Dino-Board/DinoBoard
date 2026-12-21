#include "burgundy_rules.h"

#include <algorithm>
#include <stdexcept>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::burgundy {

namespace {

inline size_t at(int i) { return static_cast<size_t>(i); }

// Returns (die_val_for_d0, die_val_for_d1, is_free_mode, d0_idx, d1_idx)
// - If free_actions > 0: d0_val = 0, d1_val = 0, is_free = true (only D0 actions used).
// - Else if both dice > 0 and d0 != d1: d0_val = dice[0], d1_val = dice[1], d0_idx=0, d1_idx=1.
// - Else if only one die > 0 (or both equal): d0_val = that die, d1_val = 0 (only D0 actions used).
struct ActiveDice {
  bool is_free = false;
  int d0_val = 0;   // 1..6 if available (or 0 if free/none)
  int d0_idx = -1;  // 0 or 1 in d.dice[seat]
  int d1_val = 0;   // 1..6 only when two DISTINCT dice are available
  int d1_idx = -1;  // 1 in d.dice[seat]
  bool has_any_action_die() const { return is_free || d0_val > 0; }
};

ActiveDice get_active_dice(const BurgundyData& d, int seat) {
  ActiveDice ad;
  if (d.free_actions > 0) {
    ad.is_free = true;
    return ad;
  }
  int a = d.dice[at(seat)][0];
  int b = d.dice[at(seat)][1];
  if (a > 0 && b > 0) {
    ad.d0_val = a;
    ad.d0_idx = 0;
    if (a != b) {
      ad.d1_val = b;
      ad.d1_idx = 1;
    }
  } else if (a > 0) {
    ad.d0_val = a;
    ad.d0_idx = 0;
  } else if (b > 0) {
    ad.d0_val = b;
    ad.d0_idx = 1;
  }
  return ad;
}

bool has_place_free_pm1(const PlayerState& ps, int color) {
  switch (color) {
    case kColBuilding:  return ps.has_k(9);
    case kColShip:
    case kColLivestock: return ps.has_k(10);
    case kColCastle:
    case kColMine:
    case kColKnowledge: return ps.has_k(11);
    default: return false;
  }
}

bool depot_has_takeable_goods(const BurgundyData& d, const PlayerState& ps, int dep) {
  const int free_slots = kGoodsStorageCap - ps.goods_color_count();
  for (int c = 0; c < kNumGoodsColors; ++c) {
    if (d.depot_goods[at(dep)][at(c)] > 0) {
      if (ps.goods[at(c)] > 0 || free_slots > 0) return true;
    }
  }
  return false;
}

bool any_hex_legal_for_storage_slot(const PlayerState& ps, int board_id, int slot, int die_val, bool is_free) {
  int tid = ps.storage[at(slot)];
  if (tid < 0) return false;
  for (int h = 0; h < kNumHexes; ++h) {
    if (!BurgundyRules::can_place_tile_on_hex(ps, board_id, tid, h)) continue;
    int w = BurgundyRules::placement_workers_needed(ps, tid, h, die_val, is_free);
    if (w <= ps.workers) return true;
  }
  return false;
}

bool has_affordable_buy_tile(const BurgundyData& d, int seat) {
  if (d.bought_this_turn) return false;
  const auto& ps = d.players[at(seat)];
  bool has_black = false;
  for (int s = 0; s < kBlackSlots2P; ++s) {
    if (d.black_tiles[at(s)] >= 0) { has_black = true; break; }
  }
  if (ps.silver >= 2 && has_black) return true;
  if (ps.has_k(6)) {
    bool has_depot = false;
    for (int s = 0; s < kTotalDepotSlots; ++s) {
      if (d.depot_tiles[at(s)] >= 0) { has_depot = true; break; }
    }
    if (ps.silver >= 2 && (has_black || has_depot)) return true;
    if (!d.is_1st_edition && ps.workers >= 2 && (has_black || has_depot)) return true;
  }
  return false;
}

void append_legal_buy_actions(const BurgundyData& d, int seat, std::vector<ActionId>& out) {
  if (!BurgundyRules::can_buy_tile_now(d, seat)) return;
  const auto& ps = d.players[at(seat)];
  if (ps.silver >= 2) {
    for (int s = 0; s < kBlackSlots2P; ++s) {
      if (d.black_tiles[at(s)] >= 0) out.push_back(kActBuyBlackSilverBase + s);
    }
    if (ps.has_k(6)) {
      for (int s = 0; s < kTotalDepotSlots; ++s) {
        if (d.depot_tiles[at(s)] >= 0) out.push_back(kActBuyDepotSilverBase + s);
      }
    }
  }
  if (!d.is_1st_edition && ps.has_k(6) && ps.workers >= 2) {
    for (int s = 0; s < kTotalDepotSlots; ++s) {
      if (d.depot_tiles[at(s)] >= 0) out.push_back(kActBuyAnyWorkersBase + s);
    }
    for (int s = 0; s < kBlackSlots2P; ++s) {
      if (d.black_tiles[at(s)] >= 0) out.push_back(kActBuyAnyWorkersBase + kTotalDepotSlots + s);
    }
  }
}

bool is_buy_action_id(ActionId action) {
  return action >= kActBuyBlackSilverBase &&
         action < kActBuyAnyWorkersBase + kTotalDepotSlots + kBlackSlots2P;
}

int take_bought_tile_and_pay(BurgundyData& d, int seat, ActionId action) {
  auto& ps = d.players[at(seat)];
  d.bought_this_turn = 1;
  if (action >= kActBuyBlackSilverBase && action < kActBuyBlackSilverBase + kBlackSlots2P) {
    int slot = action - kActBuyBlackSilverBase;
    ps.silver -= 2;
    int tid = d.black_tiles[at(slot)];
    d.black_tiles[at(slot)] = -1;
    return tid;
  }
  if (action >= kActBuyDepotSilverBase && action < kActBuyDepotSilverBase + kTotalDepotSlots) {
    int slot = action - kActBuyDepotSilverBase;
    ps.silver -= 2;
    int tid = d.depot_tiles[at(slot)];
    d.depot_tiles[at(slot)] = -1;
    return tid;
  }
  int idx = action - kActBuyAnyWorkersBase;
  ps.workers -= 2;
  if (idx < kTotalDepotSlots) {
    int tid = d.depot_tiles[at(idx)];
    d.depot_tiles[at(idx)] = -1;
    return tid;
  }
  int bs = idx - kTotalDepotSlots;
  int tid = d.black_tiles[at(bs)];
  d.black_tiles[at(bs)] = -1;
  return tid;
}

}  // namespace

bool BurgundyRules::can_place_tile_on_hex(const PlayerState& ps, int board_id, int tile_id, int hex) {
  if (tile_id < 0 || hex < 0 || hex >= kNumHexes) return false;
  if ((ps.filled_mask & (uint64_t{1} << hex)) != 0) return false;
  const auto& topo = board_topology(board_id);
  int col = tile_color(tile_id);
  if (topo.hexes[at(hex)].color != col) return false;
  // Must be adjacent to at least one already-placed tile
  if ((ps.filled_mask & topo.neighbor_mask[at(hex)]) == 0) return false;
  // Building uniqueness per town unless player has knowledge #1
  if (col == kColBuilding && !ps.has_k(1)) {
    int btype = tile_building(tile_id);
    int reg = topo.hexes[at(hex)].region;
    uint64_t mask = topo.region_mask[at(reg)] & ps.filled_mask;
    while (mask) {
      int oh = __builtin_ctzll(mask);
      mask &= (mask - 1);
      if (tile_building(ps.duchy[at(oh)]) == btype) return false;
    }
  }
  return true;
}

int BurgundyRules::placement_workers_needed(const PlayerState& ps, int tile_id, int hex,
                                            int die_val, bool is_free) {
  if (is_free) return 0;
  int col = tile_color(tile_id);
  return min_workers_needed(die_val, kUniversalHexDie[at(hex)], ps.has_k(8), has_place_free_pm1(ps, col));
}

int BurgundyRules::take_workers_needed(const PlayerState& ps, int depot, int die_val, bool is_free) {
  if (is_free) return 0;
  return min_workers_needed(die_val, depot + 1, ps.has_k(8), ps.has_k(12));
}

int BurgundyRules::sell_workers_needed(const PlayerState& ps, int goods_color, int die_val, bool is_free) {
  if (is_free) return 0;
  // Note: Knowledge #9-#12 do NOT apply to selling goods (verified in 2019 official rulebook).
  return min_workers_needed(die_val, goods_color + 1, ps.has_k(8), false);
}

int BurgundyRules::preview_placement_immediate_vp(const BurgundyData& d, int seat, int tile_id, int hex) {
  const auto& ps = d.players[at(seat)];
  const auto& topo = board_topology(d.board_for(seat));
  int vp = 0;
  int col = tile_color(tile_id);
  int reg = topo.hexes[at(hex)].region;
  uint64_t reg_mask = topo.region_mask[at(reg)];

  // Livestock scoring
  if (col == kColLivestock) {
    int anim = tile_animal(tile_id);
    int cnt = tile_animal_count(tile_id);
    uint64_t mask = reg_mask & ps.filled_mask;
    int scoring_tiles = 1;
    vp += cnt;
    while (mask) {
      int oh = __builtin_ctzll(mask);
      mask &= (mask - 1);
      if (tile_animal(ps.duchy[at(oh)]) == anim) {
        vp += tile_animal_count(ps.duchy[at(oh)]);
        ++scoring_tiles;
      }
    }
    if (ps.has_k(7)) vp += scoring_tiles;
  } else if (col == kColBuilding && tile_building(tile_id) == kBldWatchtower) {
    vp += 4;
  }

  // Check area completion
  uint64_t new_mask = ps.filled_mask | (uint64_t{1} << hex);
  if ((new_mask & reg_mask) == reg_mask) {
    vp += kAreaPoints[at(topo.region_size[at(reg)])] + kPhaseBonus[at(d.phase)];
  }

  // Check full color completion bonus
  uint64_t col_mask = topo.color_mask[at(col)];
  if ((new_mask & col_mask) == col_mask && d.color_bonus_claimed[at(col)] < 2) {
    vp += (d.color_bonus_claimed[at(col)] == 0) ? kBonusLarge2P : kBonusSmall2P;
  }
  return vp;
}

int BurgundyRules::compute_endgame_knowledge_vp(const PlayerState& ps, bool is_1st_edition) {
  int vp = 0;
  // #15: 3 VP (2011 1st ed) or 2 VP (2019 ed) per different goods type sold at least once
  if (ps.has_k(15)) {
    int types = 0;
    for (int c = 0; c < kNumGoodsColors; ++c) {
      if (ps.sold_goods[at(c)] > 0) ++types;
    }
    vp += (is_1st_edition ? 3 : 2) * types;
  }
  // #16..#23: 4 VP per matching building in duchy
  std::array<int, kNumBuildings> bcounts{};
  uint64_t mask = ps.filled_mask;
  std::array<bool, kNumAnimals> anim_seen{};
  while (mask) {
    int h = __builtin_ctzll(mask);
    mask &= (mask - 1);
    int tid = ps.duchy[at(h)];
    int b = tile_building(tid);
    if (b >= 0) bcounts[at(b)] += 1;
    int a = tile_animal(tid);
    if (a >= 0) anim_seen[at(a)] = true;
  }
  for (int i = 0; i < 8; ++i) {
    if (ps.has_k(16 + i)) {
      vp += 4 * bcounts[at(kKnowledge16To23Building[at(i)])];
    }
  }
  // #24: 4 VP per different livestock type in duchy
  if (ps.has_k(24)) {
    int atypes = 0;
    for (int a = 0; a < kNumAnimals; ++a) {
      if (anim_seen[at(a)]) ++atypes;
    }
    vp += 4 * atypes;
  }
  // #25: 1 VP per goods tile sold
  if (ps.has_k(25)) {
    int total_sold = 0;
    for (int c = 0; c < kNumGoodsColors; ++c) total_sold += ps.sold_goods[at(c)];
    vp += total_sold;
  }
  // #26: 2 VP (2011 1st ed) or 3 VP (2019 ed) per bonus tile owned
  if (ps.has_k(26)) {
    vp += (is_1st_edition ? 2 : 3) * ps.bonus_tiles_count;
  }
  return vp;
}

bool BurgundyRules::can_buy_tile_now(const BurgundyData& d, int seat) {
  if (d.terminal || d.current_player != seat || d.bought_this_turn) return false;
  const auto& ps = d.players[at(seat)];
  if (d.is_1st_edition) {
    // BGA 1st edition: buying is only allowed before/between/after dice actions
    // (playerAction / confirmTurn), forbidden during castleAdvAction or advPlaceTile.
    return d.pending_len == 0 && d.free_actions == 0;
  }
  // BGA 2019 edition: allowed in playerAction/confirmTurn (storage <= 3),
  // castleAdvAction (free_actions > 0, storage < 3), and advPlaceTile (kPendTownHall, storage < 3).
  if (d.pending_len == 0) {
    return d.free_actions == 0 || ps.storage_count() < kStorageCap;
  }
  return d.top_pending().kind == kPendTownHall && ps.storage_count() < kStorageCap;
}

bool BurgundyRules::can_buy_anything(const BurgundyData& d, int seat) {
  return can_buy_tile_now(d, seat) && has_affordable_buy_tile(d, seat);
}

std::vector<ActionId> BurgundyRules::legal_actions(const IGameState& state) const {
  const auto& st = checked_cast<BurgundyState>(state);
  const auto& d = st.data;
  std::vector<ActionId> out;
  if (d.terminal) return out;

  const int seat = d.current_player;
  const auto& ps = d.players[at(seat)];
  const PendingFrame& pf = d.top_pending();

  // 1. Resolve pending sub-decisions first
  if (pf.kind == kPendChooseStartCastle) {
    const auto& topo = board_topology(d.board_for(seat));
    for (int i = 0; i < 4; ++i) {
      int h = topo.castle_hexes[at(i)];
      if (h >= 0) out.push_back(kActPlaceHexBase + h);
    }
    return out;
  }

  if (pf.kind == kPendPlaceHex) {
    const int slot = pf.param0;
    const int die_mode = pf.param1;  // 0=d0, 1=d1, 2=free/townhall
    const ActiveDice ad = get_active_dice(d, seat);
    const bool is_free = (die_mode == 2);
    const int die_val = (die_mode == 0) ? ad.d0_val : (die_mode == 1 ? ad.d1_val : 0);
    const int tid = ps.storage[at(slot)];
    for (int h = 0; h < kNumHexes; ++h) {
      if (!can_place_tile_on_hex(ps, d.board_for(seat), tid, h)) continue;
      if (placement_workers_needed(ps, tid, h, die_val, is_free) <= ps.workers) {
        out.push_back(kActPlaceHexBase + h);
      }
    }
    return out;
  }

  if (pf.kind == kPendDiscardForTile) {
    for (int s = 0; s < kStorageCap; ++s) {
      if (ps.storage[at(s)] >= 0) out.push_back(kActDiscardStorageBase + s);
    }
    return out;
  }

  if (pf.kind == kPendTownHall) {
    for (int s = 0; s < kStorageCap; ++s) {
      if (any_hex_legal_for_storage_slot(ps, d.board_for(seat), s, 0, true)) {
        out.push_back(kActPlaceSlotD0Base + s);
      }
    }
    append_legal_buy_actions(d, seat, out);
    out.push_back(kActSkipOrEnd);
    return out;
  }

  if (pf.kind == kPendWarehouse) {
    for (int c = 0; c < kNumGoodsColors; ++c) {
      if (ps.goods[at(c)] > 0) out.push_back(kActSellD0Base + c);
    }
    out.push_back(kActSkipOrEnd);
    return out;
  }

  if (pf.kind == kPendBldTake) {
    const int allowed_mask = pf.param0;
    for (int slot = 0; slot < kTotalDepotSlots; ++slot) {
      int tid = d.depot_tiles[at(slot)];
      if (tid >= 0 && ((allowed_mask >> tile_color(tid)) & 1)) {
        out.push_back(kActTakeD0Base + slot);
      }
    }
    out.push_back(kActSkipOrEnd);
    return out;
  }

  if (pf.kind == kPendShipDepot) {
    for (int dep = 0; dep < kNumDepots; ++dep) {
      if (depot_has_takeable_goods(d, ps, dep)) {
        out.push_back(kActShipDepotBase + dep);
      }
    }
    if (ps.has_k(5)) {
      for (int dep = 0; dep < kNumDepots; ++dep) {
        int dep2 = (dep + 1) % kNumDepots;
        if (depot_has_takeable_goods(d, ps, dep) && depot_has_takeable_goods(d, ps, dep2)) {
          out.push_back(kActShipPairBase + dep);
        }
      }
    }
    if (out.empty()) out.push_back(kActSkipOrEnd);
    return out;
  }

  if (pf.kind == kPendShipKeepColor) {
    int dep0 = pf.param0;
    int dep1 = pf.param1;
    for (int c = 0; c < kNumGoodsColors; ++c) {
      if (ps.goods[at(c)] > 0) continue;  // already owned colors are auto-taken before this state
      int cnt = d.depot_goods[at(dep0)][at(c)] + (dep1 >= 0 ? d.depot_goods[at(dep1)][at(c)] : 0);
      if (cnt > 0) out.push_back(kActShipKeepColorBase + c);
    }
    if (out.empty()) out.push_back(kActSkipOrEnd);
    return out;
  }

  // 2. Normal turn state (kPendNone)
  const ActiveDice ad = get_active_dice(d, seat);

  if (ad.has_any_action_die()) {
    // D0 (or Free action)
    for (int slot = 0; slot < kTotalDepotSlots; ++slot) {
      if (d.depot_tiles[at(slot)] < 0) continue;
      int dep = slot / kDepotSlots2P;
      if (take_workers_needed(ps, dep, ad.d0_val, ad.is_free) <= ps.workers) {
        out.push_back(kActTakeD0Base + slot);
      }
    }
    for (int c = 0; c < kNumGoodsColors; ++c) {
      if (ps.goods[at(c)] == 0) continue;
      if (sell_workers_needed(ps, c, ad.d0_val, ad.is_free) <= ps.workers) {
        out.push_back(kActSellD0Base + c);
      }
    }
    out.push_back(kActWorkersD0);
    for (int s = 0; s < kStorageCap; ++s) {
      if (any_hex_legal_for_storage_slot(ps, d.board_for(seat), s, ad.d0_val, ad.is_free)) {
        out.push_back(kActPlaceSlotD0Base + s);
      }
    }

    // D1 (only when 2 distinct regular dice available & no pending free action)
    if (!ad.is_free && ad.d1_val > 0) {
      for (int slot = 0; slot < kTotalDepotSlots; ++slot) {
        if (d.depot_tiles[at(slot)] < 0) continue;
        int dep = slot / kDepotSlots2P;
        if (take_workers_needed(ps, dep, ad.d1_val, false) <= ps.workers) {
          out.push_back(kActTakeD1Base + slot);
        }
      }
      for (int c = 0; c < kNumGoodsColors; ++c) {
        if (ps.goods[at(c)] == 0) continue;
        if (sell_workers_needed(ps, c, ad.d1_val, false) <= ps.workers) {
          out.push_back(kActSellD1Base + c);
        }
      }
      out.push_back(kActWorkersD1);
      for (int s = 0; s < kStorageCap; ++s) {
        if (any_hex_legal_for_storage_slot(ps, d.board_for(seat), s, ad.d1_val, false)) {
          out.push_back(kActPlaceSlotD1Base + s);
        }
      }
    }
  }

  // Optional 1/turn black-market buy (extended by #6; gated by BGA edition buy timing)
  append_legal_buy_actions(d, seat, out);

  // EndTurn is legal once both dice and all free actions are spent
  if (!ad.has_any_action_die()) {
    out.push_back(kActSkipOrEnd);
  }
  return out;
}

bool BurgundyRules::validate_action(const IGameState& state, ActionId action) const {
  if (action < 0 || action >= kActionSpace) return false;
  auto legals = legal_actions(state);
  return std::find(legals.begin(), legals.end(), action) != legals.end();
}

void BurgundyRules::give_tile_to_storage(BurgundyData& d, int seat, int tile_id) {
  auto& ps = d.players[at(seat)];
  for (int s = 0; s < kStorageCap; ++s) {
    if (ps.storage[at(s)] < 0) {
      ps.storage[at(s)] = static_cast<int8_t>(tile_id);
      return;
    }
  }
  // Storage full (3 tiles): player must choose which stored tile to discard
  d.push_pending(kPendDiscardForTile, static_cast<int8_t>(tile_id), -1);
}

void BurgundyRules::execute_sell_goods(BurgundyData& d, int seat, int color) {
  auto& ps = d.players[at(seat)];
  int cnt = ps.goods[at(color)];
  if (cnt <= 0) return;
  ps.goods[at(color)] = 0;
  ps.sold_goods[at(color)] += static_cast<uint8_t>(cnt);
  int gained_vp = cnt * kGoodsSellVP2P;
  ps.vp += static_cast<int16_t>(gained_vp);
  ps.score_cat[3] += static_cast<int16_t>(gained_vp);
  ps.silver += ps.has_k(3) ? 2 : 1;
  if (ps.has_k(4)) ps.workers += 1;
}

void BurgundyRules::finish_ship_bridge(BurgundyData& d, int seat) {
  auto& ps = d.players[at(seat)];
  ps.bridge_pos += 1;
  ps.bridge_prio = static_cast<int8_t>(std::min<int>(127, d.next_bridge_prio++));
}

void BurgundyRules::resolve_ship_depot_pick(BurgundyData& d, int seat, int dep0, int dep1) {
  auto& ps = d.players[at(seat)];
  auto take_color_all = [&](int c) {
    int total = d.depot_goods[at(dep0)][at(c)];
    d.depot_goods[at(dep0)][at(c)] = 0;
    if (dep1 >= 0) {
      total += d.depot_goods[at(dep1)][at(c)];
      d.depot_goods[at(dep1)][at(c)] = 0;
    }
    ps.goods[at(c)] += static_cast<uint8_t>(total);
  };

  // Step 1: Auto-take all goods matching colors already in player's goods storage (0 slot cost!)
  for (int c = 0; c < kNumGoodsColors; ++c) {
    if (ps.goods[at(c)] > 0) {
      int cnt = d.depot_goods[at(dep0)][at(c)] + (dep1 >= 0 ? d.depot_goods[at(dep1)][at(c)] : 0);
      if (cnt > 0) take_color_all(c);
    }
  }

  // Step 2: Check remaining distinct new colors in selected depot(s)
  int new_colors = 0;
  for (int c = 0; c < kNumGoodsColors; ++c) {
    if (ps.goods[at(c)] > 0) continue;
    int cnt = d.depot_goods[at(dep0)][at(c)] + (dep1 >= 0 ? d.depot_goods[at(dep1)][at(c)] : 0);
    if (cnt > 0) ++new_colors;
  }
  int free_slots = kGoodsStorageCap - ps.goods_color_count();
  if (new_colors == 0 || free_slots <= 0) {
    finish_ship_bridge(d, seat);
    return;
  }
  if (new_colors <= free_slots) {
    for (int c = 0; c < kNumGoodsColors; ++c) {
      if (ps.goods[at(c)] > 0) continue;
      int cnt = d.depot_goods[at(dep0)][at(c)] + (dep1 >= 0 ? d.depot_goods[at(dep1)][at(c)] : 0);
      if (cnt > 0) take_color_all(c);
    }
    finish_ship_bridge(d, seat);
    return;
  }
  // More new colors than empty goods slots: let player pick which color(s) to take
  d.push_pending(kPendShipKeepColor, static_cast<int8_t>(dep0), static_cast<int8_t>(dep1));
}

void BurgundyRules::execute_place_tile(BurgundyData& d, int seat, int tile_id, int hex) {
  auto& ps = d.players[at(seat)];
  ps.duchy[at(hex)] = static_cast<int8_t>(tile_id);
  ps.filled_mask |= (uint64_t{1} << hex);

  const int col = tile_color(tile_id);

  const auto& topo = board_topology(d.board_for(seat));

  // 1. Area completion scoring
  const int reg = topo.hexes[at(hex)].region;
  const uint64_t reg_mask = topo.region_mask[at(reg)];
  if ((ps.filled_mask & reg_mask) == reg_mask) {
    int avp = kAreaPoints[at(topo.region_size[at(reg)])] + kPhaseBonus[at(d.phase)];
    ps.vp += static_cast<int16_t>(avp);
    ps.score_cat[0] += static_cast<int16_t>(avp);
  }

  // 2. Full color completion bonus tile (5 / 2 in 2p)
  const uint64_t col_mask = topo.color_mask[at(col)];
  if ((ps.filled_mask & col_mask) == col_mask && d.color_bonus_claimed[at(col)] < 2) {
    int bvp = (d.color_bonus_claimed[at(col)] == 0) ? kBonusLarge2P : kBonusSmall2P;
    if (d.color_bonus_claimed[at(col)] == 0) d.color_bonus_first_seat[at(col)] = static_cast<int8_t>(seat);
    else d.color_bonus_second_seat[at(col)] = static_cast<int8_t>(seat);
    d.color_bonus_claimed[at(col)] += 1;
    ps.bonus_tiles_count += 1;
    ps.vp += static_cast<int16_t>(bvp);
    ps.score_cat[1] += static_cast<int16_t>(bvp);
  }

  // 3. Tile-specific immediate effect
  if (col == kColCastle) {
    d.free_actions += 1;
  } else if (col == kColMine) {
    ps.mines_count += 1;
  } else if (col == kColKnowledge) {
    int k = tile_knowledge(tile_id);
    if (k >= 1 && k <= kNumKnowledge) {
      ps.knowledge_mask |= (uint32_t{1} << (k - 1));
    }
  } else if (col == kColLivestock) {
    int anim = tile_animal(tile_id);
    int cnt = tile_animal_count(tile_id);
    int lvp = cnt;
    int scoring_tiles = 1;
    uint64_t mask = (reg_mask & ps.filled_mask) & ~(uint64_t{1} << hex);
    while (mask) {
      int oh = __builtin_ctzll(mask);
      mask &= (mask - 1);
      if (tile_animal(ps.duchy[at(oh)]) == anim) {
        lvp += tile_animal_count(ps.duchy[at(oh)]);
        ++scoring_tiles;
      }
    }
    if (ps.has_k(7)) lvp += scoring_tiles;
    ps.vp += static_cast<int16_t>(lvp);
    ps.score_cat[2] += static_cast<int16_t>(lvp);
  } else if (col == kColShip) {
    bool any_takeable = false;
    for (int dep = 0; dep < kNumDepots; ++dep) {
      if (depot_has_takeable_goods(d, ps, dep)) { any_takeable = true; break; }
    }
    if (any_takeable) {
      d.push_pending(kPendShipDepot, -1, -1);
    } else {
      finish_ship_bridge(d, seat);
    }
  } else if (col == kColBuilding) {
    int b = tile_building(tile_id);
    switch (b) {
      case kBldBoardingHouse:
        ps.workers += 4;
        break;
      case kBldBank:
        ps.silver += 2;
        break;
      case kBldWatchtower:
        ps.vp += 4;
        ps.score_cat[4] += 4;
        break;
      case kBldWarehouse: {
        bool has_goods = false;
        for (int c = 0; c < kNumGoodsColors; ++c) {
          if (ps.goods[at(c)] > 0) { has_goods = true; break; }
        }
        if (has_goods) d.push_pending(kPendWarehouse, -1, -1);
        break;
      }
      case kBldTownHall: {
        bool can_place_any = false;
        for (int s = 0; s < kStorageCap; ++s) {
          if (any_hex_legal_for_storage_slot(ps, d.board_for(seat), s, 0, true)) { can_place_any = true; break; }
        }
        const bool can_buy_in_th = !d.is_1st_edition && ps.storage_count() < kStorageCap && has_affordable_buy_tile(d, seat);
        if (can_place_any || can_buy_in_th) d.push_pending(kPendTownHall, -1, -1);
        break;
      }
      case kBldMarket:
      case kBldCarpenter:
      case kBldChurch: {
        int mask = 0;
        if (b == kBldMarket) mask = (1 << kColShip) | (1 << kColLivestock);
        else if (b == kBldCarpenter) mask = (1 << kColBuilding);
        else mask = (1 << kColMine) | (1 << kColKnowledge) | (1 << kColCastle);
        bool has_any = false;
        for (int slot = 0; slot < kTotalDepotSlots; ++slot) {
          int dt = d.depot_tiles[at(slot)];
          if (dt >= 0 && ((mask >> tile_color(dt)) & 1)) { has_any = true; break; }
        }
        if (has_any) d.push_pending(kPendBldTake, static_cast<int8_t>(mask), -1);
        break;
      }
      default: break;
    }
  }
}

void BurgundyRules::finalize_game(BurgundyData& d) {
  for (int p = 0; p < kNumPlayers; ++p) {
    auto& ps = d.players[at(p)];
    int unsold = 0;
    for (int c = 0; c < kNumGoodsColors; ++c) unsold += ps.goods[at(c)];
    int res_vp = unsold + ps.silver + (ps.workers / 2);
    int k_vp = compute_endgame_knowledge_vp(ps, d.is_1st_edition);
    ps.vp += static_cast<int16_t>(res_vp + k_vp);
    ps.score_cat[4] += static_cast<int16_t>(res_vp);
    ps.score_cat[5] += static_cast<int16_t>(k_vp);
  }

  // Official BGA / German original errata tie-breakers (English rulebook inverted this):
  //   1) Higher total VP
  //   2) MORE unused (empty) duchy hex spaces (rewards higher VP efficiency!)
  //   3) FARTHEST BEHIND on the turn-order bridge (lower bridge_pos, then lower bridge_prio)
  const auto& p0 = d.players[0];
  const auto& p1 = d.players[1];
  int e0 = p0.empty_hex_count();
  int e1 = p1.empty_hex_count();

  if (p0.vp != p1.vp) {
    d.winner = (p0.vp > p1.vp) ? 0 : 1;
  } else if (e0 != e1) {
    d.winner = (e0 > e1) ? 0 : 1;
  } else if (p0.bridge_pos != p1.bridge_pos) {
    d.winner = (p0.bridge_pos < p1.bridge_pos) ? 0 : 1;
  } else {
    d.winner = (p0.bridge_prio < p1.bridge_prio) ? 0 : 1;
  }
  d.terminal = true;
}

void BurgundyRules::advance_turn_or_round(BurgundyData& d, std::mt19937_64& rng) {
  d.free_actions = 0;
  d.bought_this_turn = 0;
  d.pending_len = 0;

  if (d.turn_in_round + 1 < kNumPlayers) {
    d.turn_in_round += 1;
    d.current_player = d.round_order[at(d.turn_in_round)];
    return;
  }

  // End of round
  if (d.round + 1 < kNumRounds) {
    d.round += 1;
    BurgundyState::setup_round(d, rng);
    return;
  }

  // End of phase: mine income (+1 silver per mine; +1 worker per mine if knowledge #2)
  for (int p = 0; p < kNumPlayers; ++p) {
    auto& ps = d.players[at(p)];
    if (ps.mines_count > 0) {
      ps.silver += ps.mines_count;
      if (ps.has_k(2)) ps.workers += ps.mines_count;
    }
  }

  if (d.phase + 1 < kNumPhases) {
    d.phase += 1;
    d.round = 0;
    BurgundyState::setup_phase(d, rng);
    BurgundyState::setup_round(d, rng);
    return;
  }

  // End of Phase E -> Game Over!
  finalize_game(d);
}

void BurgundyRules::maybe_auto_end_turn(BurgundyData& d, std::mt19937_64& rng) {
  if (d.terminal || d.pending_len > 0) return;
  const int seat = d.current_player;
  const ActiveDice ad = get_active_dice(d, seat);
  if (!ad.has_any_action_die() && !can_buy_anything(d, seat)) {
    advance_turn_or_round(d, rng);
  }
}

void BurgundyRules::apply_action(BurgundyData& d, ActionId action, std::mt19937_64& rng) {
  const int seat = d.current_player;
  auto& ps = d.players[at(seat)];
  const PendingFrame pf = d.top_pending();

  // ---- Pending state handlers ----
  if (pf.kind == kPendChooseStartCastle) {
    int hex = action - kActPlaceHexBase;
    // Official setup rule: placing starting castle gives NO free action and NO region completion VP.
    ps.duchy[at(hex)] = kTileCastle;
    ps.filled_mask |= (uint64_t{1} << hex);
    if (pf.param0 == 0) {
      d.pending[at(d.pending_len - 1)].param0 = 1;
      d.current_player = 1;
    } else {
      d.pop_pending();
      BurgundyState::setup_round(d, rng);
    }
    return;
  }

  if (pf.kind == kPendPlaceHex) {
    int slot = pf.param0;
    int die_mode = pf.param1;
    int hex = action - kActPlaceHexBase;
    int tid = ps.storage[at(slot)];
    const ActiveDice ad = get_active_dice(d, seat);
    bool is_free = (die_mode == 2);
    int die_val = (die_mode == 0) ? ad.d0_val : (die_mode == 1 ? ad.d1_val : 0);
    int w = placement_workers_needed(ps, tid, hex, die_val, is_free);
    ps.workers -= static_cast<int16_t>(w);
    if (die_mode == 0) d.dice[at(seat)][at(ad.d0_idx)] = 0;
    else if (die_mode == 1) d.dice[at(seat)][at(ad.d1_idx)] = 0;
    // Note: if die_mode == 2 (from free_action or TownHall), cost was already paid on entering kPendPlaceHex
    ps.storage[at(slot)] = -1;
    d.pop_pending();
    execute_place_tile(d, seat, tid, hex);
    maybe_auto_end_turn(d, rng);
    return;
  }

  if (pf.kind == kPendDiscardForTile) {
    int slot = action - kActDiscardStorageBase;
    int new_tid = pf.param0;
    ps.storage[at(slot)] = static_cast<int8_t>(new_tid);
    d.pop_pending();
    maybe_auto_end_turn(d, rng);
    return;
  }

  if (pf.kind == kPendTownHall) {
    if (is_buy_action_id(action)) {
      int tid = take_bought_tile_and_pay(d, seat, action);
      give_tile_to_storage(d, seat, tid);
      return;
    }
    d.pop_pending();
    if (action == kActSkipOrEnd) {
      maybe_auto_end_turn(d, rng);
      return;
    }
    int slot = action - kActPlaceSlotD0Base;
    d.push_pending(kPendPlaceHex, static_cast<int8_t>(slot), 2);
    return;
  }

  if (pf.kind == kPendWarehouse) {
    d.pop_pending();
    if (action != kActSkipOrEnd) {
      int color = action - kActSellD0Base;
      execute_sell_goods(d, seat, color);
    }
    maybe_auto_end_turn(d, rng);
    return;
  }

  if (pf.kind == kPendBldTake) {
    d.pop_pending();
    if (action != kActSkipOrEnd) {
      int slot = action - kActTakeD0Base;
      int tid = d.depot_tiles[at(slot)];
      d.depot_tiles[at(slot)] = -1;
      give_tile_to_storage(d, seat, tid);
    }
    maybe_auto_end_turn(d, rng);
    return;
  }

  if (pf.kind == kPendShipDepot) {
    d.pop_pending();
    if (action == kActSkipOrEnd) {
      finish_ship_bridge(d, seat);
    } else if (action >= kActShipDepotBase && action < kActShipDepotBase + kNumDepots) {
      int dep = action - kActShipDepotBase;
      resolve_ship_depot_pick(d, seat, dep, -1);
    } else {
      int dep = action - kActShipPairBase;
      resolve_ship_depot_pick(d, seat, dep, (dep + 1) % kNumDepots);
    }
    maybe_auto_end_turn(d, rng);
    return;
  }

  if (pf.kind == kPendShipKeepColor) {
    int dep0 = pf.param0;
    int dep1 = pf.param1;
    d.pop_pending();
    if (action != kActSkipOrEnd) {
      int c = action - kActShipKeepColorBase;
      int total = d.depot_goods[at(dep0)][at(c)];
      d.depot_goods[at(dep0)][at(c)] = 0;
      if (dep1 >= 0) {
        total += d.depot_goods[at(dep1)][at(c)];
        d.depot_goods[at(dep1)][at(c)] = 0;
      }
      ps.goods[at(c)] += static_cast<uint8_t>(total);
      // Re-run resolver in case another empty goods slot still needs choosing
      resolve_ship_depot_pick(d, seat, dep0, dep1);
    } else {
      finish_ship_bridge(d, seat);
    }
    maybe_auto_end_turn(d, rng);
    return;
  }

  // ---- Main turn actions (kPendNone) ----
  const ActiveDice ad = get_active_dice(d, seat);

  // TakeDepotTile (D0/Free or D1)
  if ((action >= kActTakeD0Base && action < kActTakeD0Base + kTotalDepotSlots) ||
      (action >= kActTakeD1Base && action < kActTakeD1Base + kTotalDepotSlots)) {
    bool is_d1 = (action >= kActTakeD1Base);
    int slot = is_d1 ? (action - kActTakeD1Base) : (action - kActTakeD0Base);
    int dep = slot / kDepotSlots2P;
    bool is_free = (!is_d1 && ad.is_free);
    int die_val = is_d1 ? ad.d1_val : ad.d0_val;
    int w = take_workers_needed(ps, dep, die_val, is_free);
    ps.workers -= static_cast<int16_t>(w);
    if (is_free) d.free_actions -= 1;
    else d.dice[at(seat)][at(is_d1 ? ad.d1_idx : ad.d0_idx)] = 0;

    int tid = d.depot_tiles[at(slot)];
    d.depot_tiles[at(slot)] = -1;
    give_tile_to_storage(d, seat, tid);
    maybe_auto_end_turn(d, rng);
    return;
  }

  // SellGoods (D0/Free or D1)
  if ((action >= kActSellD0Base && action < kActSellD0Base + kNumGoodsColors) ||
      (action >= kActSellD1Base && action < kActSellD1Base + kNumGoodsColors)) {
    bool is_d1 = (action >= kActSellD1Base);
    int color = is_d1 ? (action - kActSellD1Base) : (action - kActSellD0Base);
    bool is_free = (!is_d1 && ad.is_free);
    int die_val = is_d1 ? ad.d1_val : ad.d0_val;
    int w = sell_workers_needed(ps, color, die_val, is_free);
    ps.workers -= static_cast<int16_t>(w);
    if (is_free) d.free_actions -= 1;
    else d.dice[at(seat)][at(is_d1 ? ad.d1_idx : ad.d0_idx)] = 0;

    execute_sell_goods(d, seat, color);
    maybe_auto_end_turn(d, rng);
    return;
  }

  // TakeWorkers (D0/Free or D1)
  if (action == kActWorkersD0 || action == kActWorkersD1) {
    bool is_d1 = (action == kActWorkersD1);
    bool is_free = (!is_d1 && ad.is_free);
    if (is_free) d.free_actions -= 1;
    else d.dice[at(seat)][at(is_d1 ? ad.d1_idx : ad.d0_idx)] = 0;

    ps.workers += ps.has_k(14) ? 4 : 2;
    if (ps.has_k(13)) ps.silver += 1;
    maybe_auto_end_turn(d, rng);
    return;
  }

  // SelectStorageToPlace (D0/Free or D1)
  if ((action >= kActPlaceSlotD0Base && action < kActPlaceSlotD0Base + kStorageCap) ||
      (action >= kActPlaceSlotD1Base && action < kActPlaceSlotD1Base + kStorageCap)) {
    bool is_d1 = (action >= kActPlaceSlotD1Base);
    int slot = is_d1 ? (action - kActPlaceSlotD1Base) : (action - kActPlaceSlotD0Base);
    bool is_free = (!is_d1 && ad.is_free);
    int8_t die_mode = is_free ? 2 : (is_d1 ? 1 : 0);
    if (is_free) d.free_actions -= 1;  // reserve the free action immediately
    d.push_pending(kPendPlaceHex, static_cast<int8_t>(slot), die_mode);
    return;
  }

  // BuyBlackSilver / BuyDepotSilver (#6) / BuyAnyWorkers (2019 #6)
  if (is_buy_action_id(action)) {
    int tid = take_bought_tile_and_pay(d, seat, action);
    give_tile_to_storage(d, seat, tid);
    maybe_auto_end_turn(d, rng);
    return;
  }

  // EndTurn
  if (action == kActSkipOrEnd) {
    advance_turn_or_round(d, rng);
    return;
  }

  throw std::invalid_argument("BurgundyRules::apply_action illegal action id");
}

void BurgundyRules::do_action_fast_impl(IGameState& state, ActionId action,
                                        std::mt19937_64& rng) const {
  auto& st = checked_cast<BurgundyState>(state);
  apply_action(st.data, action, rng);
}

UndoToken BurgundyRules::do_action_deterministic_impl(IGameState& state, ActionId action) const {
  auto& st = checked_cast<BurgundyState>(state);
  st.undo_stack.push_back(st.data);
  const std::uint64_t det_seed =
      static_cast<std::uint64_t>(st.state_hash()) ^ (static_cast<std::uint64_t>(action) * 0x9E3779B97F4A7C15ULL);
  std::mt19937_64 det_rng(det_seed);
  apply_action(st.data, action, det_rng);
  UndoToken tok;
  tok.undo_depth = static_cast<std::uint32_t>(st.undo_stack.size());
  return tok;
}

void BurgundyRules::undo_action_impl(IGameState& state, const UndoToken& token) const {
  auto& st = checked_cast<BurgundyState>(state);
  if (st.undo_stack.empty() || token.undo_depth != static_cast<std::uint32_t>(st.undo_stack.size())) {
    throw std::runtime_error("BurgundyRules::undo_action_impl mismatched undo stack");
  }
  st.data = st.undo_stack.back();
  st.undo_stack.pop_back();
}

}  // namespace board_ai::burgundy
