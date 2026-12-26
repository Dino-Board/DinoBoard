#include "castlecombo_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "castlecombo_rules.h"

namespace board_ai::castlecombo {

namespace {

constexpr int kF = CastleComboEncoder::kHeader;  // 7

inline float clampf(float v, float lo, float hi) noexcept {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline float* push_token(std::vector<float>& out, int entity_id, int anchor_idx,
                         int token_type, int grp, int px, int py, int rel_key,
                         const std::array<int, CastleComboEncoder::kRelLinkCount>& links) {
  const std::size_t off = out.size();
  out.resize(off + static_cast<std::size_t>(CastleComboEncoder::kTokenDim), 0.0f);
  float* t = out.data() + off;
  t[0] = 1.0f;
  t[1] = static_cast<float>(entity_id);
  t[2] = (anchor_idx >= 0) ? static_cast<float>(anchor_idx + 1) : 0.0f;
  t[3] = static_cast<float>(token_type);
  t[4] = static_cast<float>(grp);
  t[5] = static_cast<float>(px);
  t[6] = static_cast<float>(py);
  t[CastleComboEncoder::kRelKeyCol] = static_cast<float>(rel_key);
  for (int i = 0; i < CastleComboEncoder::kRelLinkCount; ++i) {
    t[CastleComboEncoder::kRelLinkCol + i] =
        static_cast<float>(links[static_cast<std::size_t>(i)]);
  }
  return t;
}

// Writes 36-dim full card attributes into dst[0..35].
void encode_card_desc(float* dst, const CardDef& def) noexcept {
  dst[0] = (def.deck == DeckType::kCastle) ? 1.0f : 0.0f;
  dst[1] = (def.deck == DeckType::kVillage) ? 1.0f : 0.0f;
  dst[2] = def.is_expansion ? 1.0f : 0.0f;
  dst[3] = static_cast<float>(def.cost) / 10.0f;
  dst[4] = (def.cost == 0) ? 1.0f : 0.0f;
  for (int s = 0; s < kNumShields; ++s) {
    dst[5 + s] = static_cast<float>(def.count_shield(static_cast<ShieldColor>(s))) / 2.0f;
  }
  dst[11] = static_cast<float>(def.num_shields) / 3.0f;
  dst[12] = def.moves_messenger ? 1.0f : 0.0f;
  dst[13] = def.has_padlock ? 1.0f : 0.0f;
  dst[14 + static_cast<int>(def.ability_kind)] = 1.0f;  // [14..16] Immediate/Discount/Lock
  dst[17] = static_cast<float>(def.discount_castle);
  dst[18] = static_cast<float>(def.discount_village);
  dst[19] = (def.resolve_mode == ResolveMode::kResolveChooseOne) ? 1.0f : 0.0f;
  dst[20] = def.is_purse() ? 1.0f : 0.0f;
  dst[21] = static_cast<float>(def.purse_capacity) / 7.0f;
  dst[22] = static_cast<float>(def.purse_vp_per_gold) / 2.0f;
  dst[23 + static_cast<int>(def.score_cat)] = 1.0f;          // [23..27] 5 score categories
  dst[28 + static_cast<int>(def.scoring_rule.type)] = 1.0f;  // [28..33] 6 scoring types
  dst[34] = static_cast<float>(def.scoring_rule.points) / 15.0f;
  dst[35] = (def.scoring_rule.area != AreaScope::kAreaTableau ||
             def.scoring_rule.type == ScoringType::kScorePosition)
                ? 1.0f
                : 0.0f;
}

// Populates Market card relation links (all IDs strictly in 1..8 = Shield & Banner anchors).
void fill_market_card_links(const CardDef& def,
                            std::array<int, CastleComboEncoder::kRelLinkCount>& links) noexcept {
  links.fill(0);
  int pos = 0;
  auto push_link = [&](int id) {
    if (id > 0 && pos < CastleComboEncoder::kRelLinkCount) {
      links[static_cast<std::size_t>(pos++)] = id;
    }
  };
  for (int i = 0; i < def.num_shields; ++i) {
    const int s = static_cast<int>(def.shields[static_cast<std::size_t>(i)]);
    if (s >= 0 && s < kNumShields) push_link(CastleComboEncoder::kRelShieldBase + s);
  }
  push_link(CastleComboEncoder::kRelBannerBase + static_cast<int>(def.deck));

  auto add_cond_links = [&](const ConditionSpec& c) {
    if ((c.kind == ConditionKind::kCondShield ||
         c.kind == ConditionKind::kCondNeighborShields) &&
        c.shield != ShieldColor::kNoShield) {
      push_link(CastleComboEncoder::kRelShieldBase + static_cast<int>(c.shield));
    } else if (c.kind == ConditionKind::kCondShieldSets) {
      for (int i = 0; i < c.set_size && i < 3; ++i) {
        if (c.set_shields[static_cast<std::size_t>(i)] != ShieldColor::kNoShield) {
          push_link(CastleComboEncoder::kRelShieldBase +
                    static_cast<int>(c.set_shields[static_cast<std::size_t>(i)]));
        }
      }
    } else if (c.kind == ConditionKind::kCondBanners ||
               c.kind == ConditionKind::kCondNeighborBanners) {
      push_link(CastleComboEncoder::kRelBannerBase + static_cast<int>(c.target_deck));
    }
  };
  add_cond_links(def.scoring_rule.cond);
  for (int i = 0; i < def.num_effects; ++i) {
    add_cond_links(def.immediate_effects[static_cast<std::size_t>(i)].cond);
  }
}

struct DeckFloatStats {
  float count = 0.0f;
  std::array<float, kNumShields> with_shield{};
  float cost_sum = 0.0f;
  float zero_cost = 0.0f;
  float high_cost = 0.0f;
  float purses = 0.0f;
  float discounts = 0.0f;
  float locks = 0.0f;
  float moves_msg = 0.0f;
};

struct UnseenPoolStats {
  std::array<DeckFloatStats, 2> draw{};
  std::array<DeckFloatStats, 2> discard{};
  std::array<int, kNumShields> discard_with_shield{};
  std::array<float, 2> discard_dead{};
  std::array<float, 2> reshuffle_reach{};
  float total_unseen = 0.0f;
};

void accum_weighted_card(DeckFloatStats& ds, const CardDef& d, float w) noexcept {
  if (w <= 0.0f) return;
  ds.count += w;
  ds.cost_sum += w * static_cast<float>(d.cost);
  if (d.cost == 0) ds.zero_cost += w;
  if (d.cost >= 5) ds.high_cost += w;
  if (d.is_purse()) ds.purses += w;
  if (d.is_discount()) ds.discounts += w;
  if (d.is_lock()) ds.locks += w;
  if (d.moves_messenger) ds.moves_msg += w;
  for (int s = 0; s < kNumShields; ++s) {
    if (d.has_shield(static_cast<ShieldColor>(s))) {
      ds.with_shield[static_cast<std::size_t>(s)] += w;
    }
  }
}

// Strictly computes unseen draw-deck & discard distributions from public state only.
// NEVER inspects st.castle_deck or st.village_deck!
UnseenPoolStats compute_unseen_stats(const CastleComboState& st) noexcept {
  std::array<bool, kNumTotalCards> seen{};
  auto mark = [&](int cid) {
    if (cid >= 0 && cid < kNumTotalCards) seen[static_cast<std::size_t>(cid)] = true;
  };
  for (int i = 0; i < st.castle_river_len; ++i) mark(st.castle_river[static_cast<std::size_t>(i)]);
  for (int i = 0; i < st.village_river_len; ++i) mark(st.village_river[static_cast<std::size_t>(i)]);

  UnseenPoolStats out{};
  for (int i = 0; i < st.castle_discard_len; ++i) {
    const int cid = st.castle_discard[static_cast<std::size_t>(i)];
    mark(cid);
    if (cid >= 0 && cid < kNumTotalCards) {
      const CardDef& d = card_def(cid);
      accum_weighted_card(out.discard[0], d, 1.0f);
      for (int s = 0; s < kNumShields; ++s) {
        if (d.has_shield(static_cast<ShieldColor>(s))) ++out.discard_with_shield[static_cast<std::size_t>(s)];
      }
    }
  }
  for (int i = 0; i < st.village_discard_len; ++i) {
    const int cid = st.village_discard[static_cast<std::size_t>(i)];
    mark(cid);
    if (cid >= 0 && cid < kNumTotalCards) {
      const CardDef& d = card_def(cid);
      accum_weighted_card(out.discard[1], d, 1.0f);
      for (int s = 0; s < kNumShields; ++s) {
        if (d.has_shield(static_cast<ShieldColor>(s))) ++out.discard_with_shield[static_cast<std::size_t>(s)];
      }
    }
  }

  int rem_buys = 0;
  int total_all_keys = 0;
  int total_armed_refresh_locks = 0;
  for (int p = 0; p < st.num_players(); ++p) {
    const auto pu = static_cast<std::size_t>(p);
    rem_buys += std::max(0, kGridCells - static_cast<int>(st.tableau_count[pu]));
    total_all_keys += std::max(0, st.keys[pu]);
    for (int c = 0; c < kGridCells; ++c) {
      const auto cu = static_cast<std::size_t>(c);
      if (st.grid_state[pu][cu] != static_cast<std::int8_t>(CellState::kCellEmpty)) {
        mark(st.grid_card[pu][cu]);
      }
      const int fcid = st.face_up_card(p, c);
      if (fcid >= 0 && st.grid_lock_key[pu][cu] > 0) {
        const CardDef& fd = card_def(fcid);
        for (int ei = 0; ei < fd.num_effects; ++ei) {
          if (fd.immediate_effects[static_cast<std::size_t>(ei)].type ==
              EffectType::kEffRefreshMarketRow) {
            ++total_armed_refresh_locks;
            break;
          }
        }
      }
    }
  }

  const int blen = std::clamp(st.known_buried_len, 0, CastleComboState::kMaxFaceDownCards);
  for (int i = 0; i < blen; ++i) {
    mark(st.known_buried_cards[static_cast<std::size_t>(i)]);
  }

  const int active_hi = st.is_expansion() ? kNumTotalCards : kNumBaseCards;
  std::array<int, 2> unseen_cand{};
  for (int cid = 0; cid < active_hi; ++cid) {
    if (!seen[static_cast<std::size_t>(cid)]) {
      ++unseen_cand[static_cast<std::size_t>(card_def(cid).deck)];
    }
  }

  std::array<float, 2> p_draw{};
  for (int d = 0; d < 2; ++d) {
    const auto du = static_cast<std::size_t>(d);
    const DeckType dk = static_cast<DeckType>(d);
    const int dlen = std::max(0, st.deck_len(dk));
    const int clen = std::max(0, st.discard_len(dk));
    p_draw[du] = (dlen > 0 && unseen_cand[du] > 0)
                     ? std::min(1.0f, static_cast<float>(dlen) /
                                          static_cast<float>(unseen_cand[du]))
                     : 0.0f;
    const int max_draws = rem_buys + 3 * total_all_keys + 3 * total_armed_refresh_locks;
    const float exp_draws = 0.55f * static_cast<float>(rem_buys) +
                            1.1f * static_cast<float>(total_all_keys) +
                            1.5f * static_cast<float>(total_armed_refresh_locks);
    out.discard_dead[du] = (dlen >= max_draws) ? 1.0f : 0.0f;
    out.reshuffle_reach[du] =
        (dlen == 0 && clen > 0)
            ? 1.0f
            : clampf((exp_draws - static_cast<float>(dlen)) / 6.0f, 0.0f, 1.0f);
  }

  for (int cid = 0; cid < active_hi; ++cid) {
    if (seen[static_cast<std::size_t>(cid)]) continue;
    const CardDef& d = card_def(cid);
    const auto du = static_cast<std::size_t>(d.deck);
    accum_weighted_card(out.draw[du], d, p_draw[du]);
    out.total_unseen += p_draw[du];
  }
  return out;
}

inline bool cell_in_area(int src_cell, int dst_cell, AreaScope area) noexcept {
  switch (area) {
    case AreaScope::kAreaTableau: return true;
    case AreaScope::kAreaRow: return (src_cell / kGridCols) == (dst_cell / kGridCols);
    case AreaScope::kAreaColumn: return (src_cell % kGridCols) == (dst_cell % kGridCols);
    case AreaScope::kAreaRowAndColumn:
      return (src_cell / kGridCols) == (dst_cell / kGridCols) ||
             (src_cell % kGridCols) == (dst_cell % kGridCols);
  }
  return true;
}

bool is_valid_adj_target_cell(const CastleComboState& st, int player,
                              int src_cell, int dst_cell) noexcept {
  if (src_cell < 0 || src_cell >= kGridCells || dst_cell < 0 || dst_cell >= kGridCells) {
    return false;
  }
  const int sr = src_cell / kGridCols, sc = src_cell % kGridCols;
  const int dr = dst_cell / kGridCols, dc = dst_cell % kGridCols;
  if (std::abs(sr - dr) + std::abs(sc - dc) != 1) return false;
  const int cid = st.face_up_card(player, dst_cell);
  if (cid < 0) return false;
  const CardDef& d = card_def(cid);
  if (d.ability_kind == AbilityKind::kDiscount) return false;
  for (int i = 0; i < d.num_effects; ++i) {
    if (d.immediate_effects[static_cast<std::size_t>(i)].type == EffectType::kEffActivateAdjacent) {
      return false;
    }
  }
  return d.num_effects > 0;
}

int compute_static_pos_vp(const CastleComboState& st, int p) noexcept {
  int sum = 0;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(p, cell);
    if (cid < 0) continue;
    const ScoringRule& sr = card_def(cid).scoring_rule;
    if (sr.type == ScoringType::kScorePosition &&
        ((sr.pos_mask >> static_cast<unsigned>(cell)) & 1u) != 0u) {
      sum += sr.points;
    }
  }
  return sum;
}

int max_river_refresh_bonus_keys(const CastleComboState& st, const ImmediateEffect& ef) noexcept {
  if (ef.amount <= 0 || ef.resource != ResourceType::kResKeys) return 0;
  int best_k = 0;
  for (int loc = 0; loc < 2; ++loc) {
    const DeckType dk = static_cast<DeckType>(loc);
    const int rlen = st.river_len(dk);
    if (rlen <= 0) continue;
    int k = 0;
    for (int i = 0; i < rlen; ++i) {
      k += ef.amount * count_refresh_bonus_on_card(st.river_card(dk, i), ef.cond);
    }
    best_k = std::max(best_k, k);
  }
  return best_k;
}

int compute_joint_pos_vp_with_rem(
    const CastleComboState& st, int p, int rem_buys,
    std::array<int, kGridCells>* per_cell_best = nullptr,
    std::array<int, kGridCells>* per_cell_min_shifts = nullptr) noexcept {
  if (rem_buys > 0 && !st.is_terminal()) {
    return compute_best_joint_pos_vp(st, p, per_cell_best, per_cell_min_shifts);
  }
  if (per_cell_best != nullptr) per_cell_best->fill(0);
  if (per_cell_min_shifts != nullptr) per_cell_min_shifts->fill(0);
  int sum_vp = 0;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(p, cell);
    if (cid < 0) continue;
    const ScoringRule& srule = card_def(cid).scoring_rule;
    if (srule.type != ScoringType::kScorePosition || srule.points <= 0) continue;
    const bool hits = ((srule.pos_mask >> static_cast<unsigned>(cell)) & 1u) != 0u;
    if (hits) sum_vp += srule.points;
    if (per_cell_best != nullptr) {
      (*per_cell_best)[static_cast<std::size_t>(cell)] =
          hits ? static_cast<int>(srule.points) : 0;
    }
    if (per_cell_min_shifts != nullptr) {
      (*per_cell_min_shifts)[static_cast<std::size_t>(cell)] = hits ? 0 : 4;
    }
  }
  return sum_vp;
}

int compute_rem_lock_windows(const CastleComboState& st, int p) noexcept {
  if (st.is_terminal() || !st.is_expansion()) return 0;
  const auto pu = static_cast<std::size_t>(p);
  const int tc = static_cast<int>(st.tableau_count[pu]);
  if (p == st.current_player()) {
    const int cur_rem = std::max(0, 1 - static_cast<int>(st.lock_used_this_turn));
    if (st.phase == Phase::kPhaseTurn) {
      return cur_rem + std::max(0, 8 - tc);
    }
    return cur_rem + std::max(0, 9 - tc);
  }
  return std::max(0, 9 - tc);
}

struct PlayerDerivedSummary {
  int rem_buys = 0;
  int rem_lock_windows = 0;
  int allocated_lock_purse_fills = 0;
  int castle_discount = 0;
  int village_discount = 0;
  std::array<int, kNumShields> shields{};
  int distinct_shields = 0;
  int missing_shields = kNumShields;
  std::array<int, 2> banners{};
  int face_down_count = 0;
  int discount_cards = 0;
  int purse_cards = 0;
  int lock_cards = 0;
  int armed_locks = 0;
  int activatable_locks = 0;
  int key_vp_multipliers = 0;
  int banker_count = 0;

  int eff_vp_per_key = 1;
  int eff_vp_per_purse_gold = 2;
  float eff_vp_per_wallet_gold = 0.15f;
  bool has_key_granting_windowA_lock = false;
  bool can_move_messenger_step1 = false;

  int total_purse_cap = 0;
  int cur_purse_gold = 0;
  int rem_purse_room = 0;
  int capped_unfunded_purse_room = 0;
  int proj_stored_gold = 0;
  int unrealized_purse_vp_max = 0;
  int unfunded_purse_vp_headroom = 0;

  int fragile_if_missing_vp = 0;
  int complete_6sets = 0;
  int needed_for_next_6set = kNumShields;
  int active_6set_scorers = 0;
  int retained_key_lock_vp = 0;
  int best_unlock_gold = 0;
  int best_unlock_keys = 0;
  float best_unlock_net_vp = 0.0f;

  int static_pos_vp = 0;
  int best_joint_pos_vp = 0;
  int shift_reachable_pos_vp = 0;
  int projected_total_vp = 0;

  std::array<int, kNumShields> vp_per_shield{};
  std::array<int, kNumShields> if_present_pending_vp{};
  std::array<int, kNumShields> if_missing_penalty_vp{};
  std::array<int, kNumShields> neighbor_shield_mul{};
  std::array<int, 2> vp_per_banner{};

  std::array<int, kGridCells> eff_purse{};
  std::array<int, kGridCells> cell_rem_open_room{};
  std::array<int, kGridCells> cell_live_vp{};
  std::array<int, kGridCells> cell_reachable_pos_vp{};
  std::array<int, kGridCells> cell_min_shifts_needed{};
  std::array<bool, kGridCells> cell_realizable_unlockable{};
  std::array<float, kGridCells> unlock_net_vp_delta{};
  std::array<float, kGridCells> forger_copy_vp_value{};
  std::array<float, kGridCells> best_adj_copyable_neighbor_vp{};
  ScoreBreakdown breakdown{};
  int live_total_vp = 0;
};

PlayerDerivedSummary summarize_player(const CastleComboState& st, int p) {
  PlayerDerivedSummary s{};
  const auto pu = static_cast<std::size_t>(p);
  s.rem_buys = st.is_terminal()
                   ? 0
                   : std::max(0, kGridCells - static_cast<int>(st.tableau_count[pu]));
  s.rem_lock_windows = compute_rem_lock_windows(st, p);
  s.castle_discount = st.recruitment_discount(p, DeckType::kCastle);
  s.village_discount = st.recruitment_discount(p, DeckType::kVillage);
  s.breakdown = st.compute_score_breakdown(p);
  for (int v : s.breakdown) s.live_total_vp += v;

  struct OpenPurse { int cell; int room; int deck; };
  std::array<OpenPurse, kGridCells> open_purses{};
  int num_open = 0;

  for (int c = 0; c < kGridCells; ++c) {
    const auto cu = static_cast<std::size_t>(c);
    const CellState cs = st.cell_state_enum(p, c);
    if (cs == CellState::kCellFaceDown) {
      ++s.face_down_count;
      continue;
    }
    if (cs != CellState::kCellFaceUp) continue;
    const int cid = st.face_up_card(p, c);
    if (cid < 0) continue;
    const CardDef& d = card_def(cid);
    ++s.banners[static_cast<std::size_t>(d.deck)];
    for (int i = 0; i < d.num_shields; ++i) {
      const int sh = static_cast<int>(d.shields[static_cast<std::size_t>(i)]);
      if (sh >= 0 && sh < kNumShields) ++s.shields[static_cast<std::size_t>(sh)];
    }
    if (d.is_discount()) ++s.discount_cards;
    if (d.is_purse()) {
      ++s.purse_cards;
      const int pg = st.grid_purse_gold[pu][cu];
      const int room = std::max(0, static_cast<int>(d.purse_capacity) - pg);
      s.total_purse_cap += d.purse_capacity;
      s.cur_purse_gold += pg;
      s.rem_purse_room += room;
      s.eff_purse[cu] = pg;
      if (room > 0) open_purses[static_cast<std::size_t>(num_open++)] = {c, room, static_cast<int>(d.deck)};
    }
    if (d.is_lock()) {
      ++s.lock_cards;
      if (st.grid_lock_key[pu][cu] > 0) {
        ++s.armed_locks;
      }
    }
    const ScoringRule& sr = d.scoring_rule;
    if (sr.type == ScoringType::kScorePer && sr.cond.kind == ConditionKind::kCondKeys) {
      s.key_vp_multipliers += sr.points;
    }
    if (sr.type == ScoringType::kScorePer && sr.cond.kind == ConditionKind::kCondStoredGold) {
      s.banker_count += sr.points;
    }
  }

  std::sort(open_purses.begin(), open_purses.begin() + num_open,
            [](const OpenPurse& a, const OpenPurse& b) {
              if (a.room != b.room) return a.room > b.room;
              if (a.deck != b.deck) return a.deck > b.deck;
              return a.cell < b.cell;
            });
  int rem_gold = st.gold[pu];
  for (int i = 0; i < num_open && rem_gold > 0; ++i) {
    const int add = std::min(rem_gold, open_purses[static_cast<std::size_t>(i)].room);
    s.eff_purse[static_cast<std::size_t>(open_purses[static_cast<std::size_t>(i)].cell)] += add;
    rem_gold -= add;
  }
  for (int g : s.eff_purse) s.proj_stored_gold += g;
  s.unrealized_purse_vp_max += s.rem_purse_room * s.banker_count;
  const int unfunded_room = std::max(0, s.total_purse_cap - s.proj_stored_gold);
  s.unfunded_purse_vp_headroom = unfunded_room * (2 + s.banker_count);

  s.distinct_shields = 0;
  int min_sh = 99;
  for (int sh = 0; sh < kNumShields; ++sh) {
    const int cnt = s.shields[static_cast<std::size_t>(sh)];
    if (cnt > 0) ++s.distinct_shields;
    min_sh = std::min(min_sh, cnt);
  }
  s.missing_shields = kNumShields - s.distinct_shields;
  s.complete_6sets = (min_sh == 99) ? 0 : min_sh;
  s.needed_for_next_6set = 0;
  for (int sh = 0; sh < kNumShields; ++sh) {
    if (s.shields[static_cast<std::size_t>(sh)] <= s.complete_6sets) ++s.needed_for_next_6set;
  }
  const int total_keys = st.keys[pu] + s.armed_locks;
  s.eff_vp_per_key = 1 + s.key_vp_multipliers;
  s.eff_vp_per_purse_gold = 2 + s.banker_count;
  s.eff_vp_per_wallet_gold =
      (st.gold[pu] < s.rem_purse_room) ? static_cast<float>(2 + s.banker_count) : 0.15f;
  s.retained_key_lock_vp = total_keys * s.eff_vp_per_key;
  s.static_pos_vp = compute_static_pos_vp(st, p);
  s.best_joint_pos_vp = compute_joint_pos_vp_with_rem(
      st, p, s.rem_buys, &s.cell_reachable_pos_vp, &s.cell_min_shifts_needed);
  s.shift_reachable_pos_vp = std::max(0, s.best_joint_pos_vp - s.static_pos_vp);
  s.projected_total_vp = s.live_total_vp + s.shift_reachable_pos_vp;
  s.can_move_messenger_step1 = (st.keys[pu] > 0);
  return s;
}

void populate_player_synergies(const CastleComboState& st, int p, PlayerDerivedSummary& s) {
  const auto pu = static_cast<std::size_t>(p);
  const int total_keys = st.keys[pu] + s.armed_locks;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(p, cell);
    if (cid < 0) continue;
    const CardDef& d = card_def(cid);
    const ScoringRule& sr = d.scoring_rule;
    int vp = 0;
    switch (sr.type) {
      case ScoringType::kScorePurse:
        vp = d.purse_vp_per_gold * s.eff_purse[static_cast<std::size_t>(cell)];
        break;
      case ScoringType::kScorePer:
        vp = sr.points * eval_condition(st, p, cell, sr.cond, total_keys, s.proj_stored_gold);
        break;
      case ScoringType::kScoreIfPresent:
        vp = eval_condition(st, p, cell, sr.cond, total_keys, s.proj_stored_gold) > 0
                 ? static_cast<int>(sr.points)
                 : 0;
        break;
      case ScoringType::kScoreIfMissing:
        vp = eval_condition(st, p, cell, sr.cond, total_keys, s.proj_stored_gold) == 0
                 ? static_cast<int>(sr.points)
                 : 0;
        break;
      case ScoringType::kScorePosition:
        vp = ((sr.pos_mask >> static_cast<unsigned>(cell)) & 1u) != 0u
                 ? static_cast<int>(sr.points)
                 : 0;
        break;
      case ScoringType::kScoreSumPrintedCosts: {
        int sum_c = 0;
        for (int oc = 0; oc < kGridCells; ++oc) {
          if (cell_in_area(cell, oc, sr.area)) {
            const int ocid = st.face_up_card(p, oc);
            if (ocid >= 0) sum_c += card_def(ocid).cost;
          }
        }
        vp = sr.points * sum_c;
        break;
      }
    }
    s.cell_live_vp[static_cast<std::size_t>(cell)] = vp;

    if (sr.type == ScoringType::kScoreIfMissing) {
      s.fragile_if_missing_vp += vp;
      if (sr.cond.kind == ConditionKind::kCondShield &&
          sr.cond.shield != ShieldColor::kNoShield && vp > 0) {
        s.if_missing_penalty_vp[static_cast<std::size_t>(sr.cond.shield)] += sr.points;
      }
    } else if (sr.type == ScoringType::kScoreIfPresent) {
      if (s.rem_buys > 0 && sr.cond.kind == ConditionKind::kCondShield &&
          sr.cond.shield != ShieldColor::kNoShield && vp == 0) {
        s.if_present_pending_vp[static_cast<std::size_t>(sr.cond.shield)] += sr.points;
      }
    } else if (sr.type == ScoringType::kScorePer) {
      if (sr.cond.kind == ConditionKind::kCondShield &&
          sr.cond.shield != ShieldColor::kNoShield) {
        s.vp_per_shield[static_cast<std::size_t>(sr.cond.shield)] += sr.points;
      } else if (sr.cond.kind == ConditionKind::kCondDifferentShields) {
        if (s.rem_buys > 0) {
          for (int sh = 0; sh < kNumShields; ++sh) {
            if (s.shields[static_cast<std::size_t>(sh)] == 0) {
              s.if_present_pending_vp[static_cast<std::size_t>(sh)] += sr.points;
            }
          }
        }
      } else if (sr.cond.kind == ConditionKind::kCondMissingShieldTypes) {
        s.fragile_if_missing_vp += vp;
        if (s.rem_buys > 0) {
          for (int sh = 0; sh < kNumShields; ++sh) {
            if (s.shields[static_cast<std::size_t>(sh)] == 0) {
              s.if_missing_penalty_vp[static_cast<std::size_t>(sh)] += sr.points;
            }
          }
        }
      } else if (sr.cond.kind == ConditionKind::kCondShieldSets) {
        if (sr.cond.set_size == kNumShields) ++s.active_6set_scorers;
        for (int i = 0; i < sr.cond.set_size && i < 3; ++i) {
          if (sr.cond.set_shields[static_cast<std::size_t>(i)] != ShieldColor::kNoShield) {
            s.vp_per_shield[static_cast<std::size_t>(sr.cond.set_shields[static_cast<std::size_t>(i)])] +=
                std::max(1, static_cast<int>(sr.points) / std::max(1, static_cast<int>(sr.cond.set_size)));
          }
        }
      } else if (sr.cond.kind == ConditionKind::kCondNeighborShields &&
                 sr.cond.shield != ShieldColor::kNoShield) {
        s.neighbor_shield_mul[static_cast<std::size_t>(sr.cond.shield)] += sr.points;
      } else if (sr.cond.kind == ConditionKind::kCondBanners) {
        s.vp_per_banner[static_cast<std::size_t>(sr.cond.target_deck)] += sr.points;
      } else if (sr.cond.kind == ConditionKind::kCondBannerSets) {
        const int denom = std::max(1, sr.cond.req_castle_banners + sr.cond.req_village_banners);
        if (sr.cond.req_castle_banners > 0) s.vp_per_banner[0] += std::max(1, sr.points / denom);
        if (sr.cond.req_village_banners > 0) s.vp_per_banner[1] += std::max(1, sr.points / denom);
      }
    }
  }
}

void populate_player_trigger_values(const CastleComboState& st, int p,
                                    PlayerDerivedSummary& ps,
                                    const PlayerDerivedSummary* opp_ps) {
  const auto pu = static_cast<std::size_t>(p);
  std::array<int, kGridCells> init_virt_room{};
  int open_unfunded = 0;
  for (int c = 0; c < kGridCells; ++c) {
    const int cid = st.face_up_card(p, c);
    if (cid >= 0 && card_def(cid).is_purse()) {
      const auto cu = static_cast<std::size_t>(c);
      const int room = std::max(0, static_cast<int>(card_def(cid).purse_capacity) - ps.eff_purse[cu]);
      init_virt_room[cu] = room;
      open_unfunded += room;
    }
  }

  auto gold_vp_with_cap = [&](int amt, float wallet_rate, int& rem_open,
                              int& out_purse_used) -> float {
    if (amt <= 0) return 0.0f;
    const int into_p = std::min(amt, rem_open);
    rem_open -= into_p;
    out_purse_used += into_p;
    return static_cast<float>(into_p * ps.eff_vp_per_purse_gold) +
           static_cast<float>(amt - into_p) * wallet_rate;
  };

  auto eval_ef_basic = [&](int src_cell, const ImmediateEffect& ef,
                           int& rem_open, const std::array<int, kGridCells>& virt_room,
                           int& out_g, int& out_k, int& out_purse_used) -> float {
    switch (ef.type) {
      case EffectType::kEffNone:
        return 0.0f;
      case EffectType::kEffGain:
      case EffectType::kEffGainPer: {
        const int amt = (ef.type == EffectType::kEffGain)
                            ? static_cast<int>(ef.amount)
                            : (ef.amount * eval_condition(st, p, src_cell, ef.cond));
        float vp = 0.0f;
        if (ef.recipient != RecipientType::kRecipOpponents) {
          if (ef.resource == ResourceType::kResGold) {
            out_g += amt;
            vp += gold_vp_with_cap(amt, 0.45f, rem_open, out_purse_used);
          } else if (ef.resource == ResourceType::kResKeys) {
            out_k += amt;
            vp += static_cast<float>(amt * ps.eff_vp_per_key);
          }
        }
        if (opp_ps != nullptr &&
            (ef.recipient == RecipientType::kRecipOpponents ||
             ef.recipient == RecipientType::kRecipEveryone)) {
          if (ef.resource == ResourceType::kResGold) {
            vp -= static_cast<float>(amt) * opp_ps->eff_vp_per_wallet_gold;
          } else if (ef.resource == ResourceType::kResKeys) {
            vp -= static_cast<float>(amt) *
                  (static_cast<float>(opp_ps->eff_vp_per_key) +
                   (!opp_ps->can_move_messenger_step1 ? 2.0f : 0.0f));
          }
        }
        return vp;
      }
      case EffectType::kEffDiscardMarketCard: {
        int best_c = 0;
        const int rlen = st.river_len(ef.target_deck);
        for (int s = 0; s < rlen; ++s) {
          const int rcid = st.river_card(ef.target_deck, s);
          if (rcid >= 0) best_c = std::max(best_c, static_cast<int>(card_def(rcid).cost));
        }
        if (ef.resource == ResourceType::kResGold) {
          out_g += best_c;
          return gold_vp_with_cap(best_c, 0.45f, rem_open, out_purse_used);
        }
        if (ef.resource == ResourceType::kResKeys) {
          out_k += best_c;
          return static_cast<float>(best_c * ps.eff_vp_per_key);
        }
        return 0.0f;
      }
      case EffectType::kEffAddGoldToEachPurse: {
        int total_add = 0;
        for (int c = 0; c < kGridCells; ++c) {
          total_add += std::min<int>(ef.amount, virt_room[static_cast<std::size_t>(c)]);
        }
        return gold_vp_with_cap(total_add, 0.65f, rem_open, out_purse_used);
      }
      case EffectType::kEffFillTwoPurses: {
        int top1 = 0, top2 = 0;
        for (int c = 0; c < kGridCells; ++c) {
          const int room = virt_room[static_cast<std::size_t>(c)];
          if (room >= top1) {
            top2 = top1;
            top1 = room;
          } else if (room > top2) {
            top2 = room;
          }
        }
        return gold_vp_with_cap(top1 + top2, 0.65f, rem_open, out_purse_used);
      }
      case EffectType::kEffRefreshMarketRow: {
        if (st.castle_river_len <= 0 && st.village_river_len <= 0) return 0.0f;
        const int bk = max_river_refresh_bonus_keys(st, ef);
        out_k += bk;
        return 0.6f + static_cast<float>(bk * ps.eff_vp_per_key);
      }
      case EffectType::kEffActivateAdjacent:
        return 0.0f;
    }
    return 0.0f;
  };

  auto eval_card_trig_basic = [&](int cell, const CardDef& d,
                                  int& rem_open, const std::array<int, kGridCells>& virt_room,
                                  int& out_g, int& out_k, int& out_purse_used) -> float {
    out_g = 0;
    out_k = 0;
    out_purse_used = 0;
    if (d.resolve_mode == ResolveMode::kResolveChooseOne && d.num_effects >= 2) {
      int g0 = 0, k0 = 0, p0 = 0, r0 = rem_open;
      int g1 = 0, k1 = 0, p1 = 0, r1 = rem_open;
      const float v0 = eval_ef_basic(cell, d.immediate_effects[0], r0, virt_room, g0, k0, p0);
      const float v1 = eval_ef_basic(cell, d.immediate_effects[1], r1, virt_room, g1, k1, p1);
      if (v0 >= v1) {
        out_g = g0; out_k = k0; out_purse_used = p0; rem_open = r0; return v0;
      }
      out_g = g1; out_k = k1; out_purse_used = p1; rem_open = r1; return v1;
    }
    float sum = 0.0f;
    for (int i = 0; i < d.num_effects; ++i) {
      sum += eval_ef_basic(cell, d.immediate_effects[static_cast<std::size_t>(i)],
                           rem_open, virt_room, out_g, out_k, out_purse_used);
    }
    return sum;
  };

  auto eval_card_trig = [&](int cell, const CardDef& d, bool allow_adj,
                            int rem_open, const std::array<int, kGridCells>& virt_room,
                            int& out_g, int& out_k, int& out_purse_used) -> float {
    out_g = 0;
    out_k = 0;
    out_purse_used = 0;
    bool has_act_adj = false;
    for (int i = 0; i < d.num_effects; ++i) {
      if (d.immediate_effects[static_cast<std::size_t>(i)].type == EffectType::kEffActivateAdjacent) {
        has_act_adj = true;
      }
    }
    if (!has_act_adj) {
      return eval_card_trig_basic(cell, d, rem_open, virt_room, out_g, out_k, out_purse_used);
    }
    if (!allow_adj) return 0.0f;
    float best_nb = 0.0f;
    for (int nb = 0; nb < kGridCells; ++nb) {
      if (is_valid_adj_target_cell(st, p, cell, nb)) {
        int nbg = 0, nbk = 0, nbpu = 0, nb_rem = rem_open;
        const float v = eval_card_trig_basic(
            nb, card_def(st.face_up_card(p, nb)), nb_rem, virt_room, nbg, nbk, nbpu);
        if (v > best_nb) {
          best_nb = v;
          out_g = nbg;
          out_k = nbk;
          out_purse_used = nbpu;
        }
      }
    }
    return best_nb;
  };

  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(p, cell);
    if (cid < 0) continue;
    const CardDef& d = card_def(cid);
    if (d.ability_kind == AbilityKind::kDiscount || d.num_effects <= 0) continue;
    bool has_act_adj = false;
    for (int i = 0; i < d.num_effects; ++i) {
      if (d.immediate_effects[static_cast<std::size_t>(i)].type == EffectType::kEffActivateAdjacent) {
        has_act_adj = true;
      }
    }
    if (!has_act_adj) {
      int dg = 0, dk = 0, dp = 0;
      ps.forger_copy_vp_value[static_cast<std::size_t>(cell)] =
          eval_card_trig(cell, d, false, open_unfunded, init_virt_room, dg, dk, dp);
    }
  }

  constexpr int kDr[4] = {-1, 1, 0, 0};
  constexpr int kDc[4] = {0, 0, -1, 1};
  struct LockCand { int cell; float net_vp; };
  std::array<LockCand, kGridCells> lock_cands{};
  int num_lock_cands = 0;

  for (int cell = 0; cell < kGridCells; ++cell) {
    const auto cu = static_cast<std::size_t>(cell);
    const int r = cell / kGridCols, c = cell % kGridCols;
    float best_nb = 0.0f;
    for (int di = 0; di < 4; ++di) {
      const int nr = r + kDr[di], nc = c + kDc[di];
      if (nr >= 0 && nr < kGridRows && nc >= 0 && nc < kGridCols) {
        const int nb = nr * kGridCols + nc;
        if (st.face_up_card(p, nb) >= 0) {
          best_nb = std::max(best_nb, ps.forger_copy_vp_value[static_cast<std::size_t>(nb)]);
        }
      }
    }
    ps.best_adj_copyable_neighbor_vp[cu] = best_nb;

    if (st.grid_lock_key[pu][cu] > 0 && st.has_effective_lock_move(p, cell)) {
      const CardDef& d = card_def(st.face_up_card(p, cell));
      int ug = 0, uk = 0, upu = 0;
      const float trig = eval_card_trig(cell, d, true, open_unfunded, init_virt_room, ug, uk, upu);
      const float net_vp = trig - static_cast<float>(ps.eff_vp_per_key);
      lock_cands[static_cast<std::size_t>(num_lock_cands++)] = {cell, net_vp};
    }
  }

  std::sort(lock_cands.begin(), lock_cands.begin() + num_lock_cands,
            [](const LockCand& a, const LockCand& b) {
              if (a.net_vp != b.net_vp) return a.net_vp > b.net_vp;
              return a.cell < b.cell;
            });

  ps.activatable_locks = 0;
  ps.best_unlock_gold = 0;
  ps.best_unlock_keys = 0;
  ps.best_unlock_net_vp = 0.0f;
  ps.has_key_granting_windowA_lock = false;
  ps.allocated_lock_purse_fills = 0;
  ps.unlock_net_vp_delta.fill(0.0f);
  ps.cell_realizable_unlockable.fill(false);

  int virt_open = open_unfunded;
  std::array<int, kGridCells> virt_room = init_virt_room;
  std::array<bool, kGridCells> cand_used{};
  const int max_alloc = std::min(ps.rem_lock_windows, num_lock_cands);
  const bool windowA_avail =
      (p != st.current_player()) ||
      (st.phase == Phase::kPhaseTurn && st.lock_used_this_turn == 0);

  for (int step = 0; step < max_alloc; ++step) {
    int best_idx = -1;
    float best_net = 0.0f;
    int best_ug = 0, best_uk = 0, best_pu = 0;
    for (int i = 0; i < num_lock_cands; ++i) {
      if (cand_used[static_cast<std::size_t>(i)]) continue;
      const int c = lock_cands[static_cast<std::size_t>(i)].cell;
      const CardDef& d = card_def(st.face_up_card(p, c));
      int ug = 0, uk = 0, upu = 0;
      const float trig = eval_card_trig(c, d, true, virt_open, virt_room, ug, uk, upu);
      const float net_vp = trig - static_cast<float>(ps.eff_vp_per_key);
      if (net_vp > best_net) {
        best_net = net_vp;
        best_idx = i;
        best_ug = ug;
        best_uk = uk;
        best_pu = upu;
      }
    }
    if (best_idx < 0 || best_net <= 0.0f) break;
    cand_used[static_cast<std::size_t>(best_idx)] = true;
    const int c = lock_cands[static_cast<std::size_t>(best_idx)].cell;
    const auto cu = static_cast<std::size_t>(c);
    ++ps.activatable_locks;
    ps.cell_realizable_unlockable[cu] = true;
    ps.unlock_net_vp_delta[cu] = best_net;
    ps.best_unlock_net_vp = std::max(ps.best_unlock_net_vp, best_net);
    ps.best_unlock_gold = std::max(ps.best_unlock_gold, best_ug);
    ps.best_unlock_keys = std::max(ps.best_unlock_keys, best_uk);
    if (best_uk > 0 && windowA_avail) ps.has_key_granting_windowA_lock = true;

    int ded = std::min(best_pu, virt_open);
    virt_open -= ded;
    ps.allocated_lock_purse_fills += ded;
    while (ded > 0) {
      int top_c = -1, top_r = 0;
      for (int pc = 0; pc < kGridCells; ++pc) {
        if (virt_room[static_cast<std::size_t>(pc)] > top_r) {
          top_r = virt_room[static_cast<std::size_t>(pc)];
          top_c = pc;
        }
      }
      if (top_c < 0) break;
      const int take = std::min(ded, top_r);
      virt_room[static_cast<std::size_t>(top_c)] -= take;
      ded -= take;
    }
  }
  ps.can_move_messenger_step1 = (st.keys[pu] > 0) || ps.has_key_granting_windowA_lock;

  ps.cell_rem_open_room.fill(0);
  ps.capped_unfunded_purse_room = 0;
  ps.unfunded_purse_vp_headroom = 0;
  int wallet_vp_gain = 0;
  struct OpenUnfundedPurse { int cell; int room; int vp_per_g; int deck; };
  std::array<OpenUnfundedPurse, kGridCells> rem_purses{};
  int n_rem_p = 0;
  for (int c = 0; c < kGridCells; ++c) {
    const int cid = st.face_up_card(p, c);
    if (cid < 0) continue;
    const CardDef& d = card_def(cid);
    if (!d.is_purse()) continue;
    const auto cu = static_cast<std::size_t>(c);
    const int pg = st.grid_purse_gold[pu][cu];
    wallet_vp_gain += (ps.eff_purse[cu] - pg) * (d.purse_vp_per_gold + ps.banker_count);
    const int unf = std::max(0, static_cast<int>(d.purse_capacity) - ps.eff_purse[cu]);
    if (unf > 0) {
      rem_purses[static_cast<std::size_t>(n_rem_p++)] = {
          c, unf, static_cast<int>(d.purse_vp_per_gold), static_cast<int>(d.deck)};
    }
  }
  std::sort(rem_purses.begin(), rem_purses.begin() + n_rem_p,
            [](const OpenUnfundedPurse& a, const OpenUnfundedPurse& b) {
              if (a.vp_per_g != b.vp_per_g) return a.vp_per_g > b.vp_per_g;
              if (a.room != b.room) return a.room > b.room;
              if (a.deck != b.deck) return a.deck > b.deck;
              return a.cell < b.cell;
            });
  int fill_budget = (ps.rem_buys == 0 && ps.allocated_lock_purse_fills == 0)
                        ? 0
                        : (4 * ps.rem_buys + ps.allocated_lock_purse_fills);
  for (int i = 0; i < n_rem_p && fill_budget > 0; ++i) {
    const auto& rp = rem_purses[static_cast<std::size_t>(i)];
    const int take = std::min(fill_budget, rp.room);
    ps.cell_rem_open_room[static_cast<std::size_t>(rp.cell)] = take;
    ps.capped_unfunded_purse_room += take;
    ps.unfunded_purse_vp_headroom += take * (rp.vp_per_g + ps.banker_count);
    fill_budget -= take;
  }
  ps.unrealized_purse_vp_max = wallet_vp_gain + ps.unfunded_purse_vp_headroom;
}

struct MarketCardEval {
  int net_cost = 0;
  bool can_afford = false;
  int best_slot = -1;
  int best_vp_delta = 0;
  int worst_vp_delta = 0;
  float mean_vp_delta = 0.0f;
  int best_imm_gold_gain = 0;
  int best_imm_key_gain = 0;
  int best_imm_purse_add = 0;
  float best_opp_gift_vp_tax = 0.0f;
  int pos_mask_legal_hits = 0;
  int reachable_pos_hits = 0;
  std::array<int, kNumPosSlots> slot_vp_delta{};
};

void apply_deterministic_effect_preview(CastleComboState& tmp, int p, int cell,
                                        const ImmediateEffect& ef,
                                        int& gold_gain, int& key_gain, int& purse_add,
                                        int& opp_gold_gift, int& opp_key_gift,
                                        bool allow_adj_recurse = true) {
  const auto pu = static_cast<std::size_t>(p);
  switch (ef.type) {
    case EffectType::kEffNone:
      break;
    case EffectType::kEffRefreshMarketRow: {
      const int bk = max_river_refresh_bonus_keys(tmp, ef);
      if (bk > 0) {
        tmp.keys[pu] += bk;
        key_gain += bk;
      }
      break;
    }
    case EffectType::kEffActivateAdjacent: {
      if (!allow_adj_recurse) break;
      int best_nb = -1;
      int best_score = -9999;
      for (int nb = 0; nb < kGridCells; ++nb) {
        if (!is_valid_adj_target_cell(tmp, p, cell, nb)) continue;
        CastleComboState sub = tmp;
        const CardDef& nd = card_def(sub.face_up_card(p, nb));
        int sg = 0, sk = 0, spa = 0, sog = 0, sok = 0;
        const int eff_cnt = (nd.resolve_mode == ResolveMode::kResolveChooseOne && nd.num_effects >= 1)
                                ? 1
                                : static_cast<int>(nd.num_effects);
        for (int i = 0; i < eff_cnt; ++i) {
          apply_deterministic_effect_preview(
              sub, p, nb, nd.immediate_effects[static_cast<std::size_t>(i)],
              sg, sk, spa, sog, sok, false);
        }
        int svp = 0;
        for (int v : sub.compute_score_breakdown(p)) svp += v;
        if (svp > best_score) {
          best_score = svp;
          best_nb = nb;
        }
      }
      if (best_nb >= 0) {
        const CardDef& nd = card_def(tmp.face_up_card(p, best_nb));
        if (nd.resolve_mode == ResolveMode::kResolveChooseOne && nd.num_effects >= 2) {
          CastleComboState s0 = tmp, s1 = tmp;
          int g0 = 0, k0 = 0, p0 = 0, og0 = 0, ok0 = 0;
          int g1 = 0, k1 = 0, p1 = 0, og1 = 0, ok1 = 0;
          apply_deterministic_effect_preview(s0, p, best_nb, nd.immediate_effects[0], g0, k0, p0, og0, ok0, false);
          apply_deterministic_effect_preview(s1, p, best_nb, nd.immediate_effects[1], g1, k1, p1, og1, ok1, false);
          int v0 = 0, v1 = 0;
          for (int v : s0.compute_score_breakdown(p)) v0 += v;
          for (int v : s1.compute_score_breakdown(p)) v1 += v;
          if (v0 >= v1) {
            tmp = s0; gold_gain += g0; key_gain += k0; purse_add += p0; opp_gold_gift += og0; opp_key_gift += ok0;
          } else {
            tmp = s1; gold_gain += g1; key_gain += k1; purse_add += p1; opp_gold_gift += og1; opp_key_gift += ok1;
          }
        } else {
          for (int i = 0; i < nd.num_effects; ++i) {
            apply_deterministic_effect_preview(
                tmp, p, best_nb, nd.immediate_effects[static_cast<std::size_t>(i)],
                gold_gain, key_gain, purse_add, opp_gold_gift, opp_key_gift, false);
          }
        }
      }
      break;
    }
    case EffectType::kEffGain:
      if (ef.recipient != RecipientType::kRecipOpponents) {
        if (ef.resource == ResourceType::kResGold) {
          tmp.gold[pu] += ef.amount;
          gold_gain += ef.amount;
        } else if (ef.resource == ResourceType::kResKeys) {
          tmp.keys[pu] += ef.amount;
          key_gain += ef.amount;
        }
      }
      if (ef.recipient == RecipientType::kRecipOpponents ||
          ef.recipient == RecipientType::kRecipEveryone) {
        if (ef.resource == ResourceType::kResGold) opp_gold_gift += ef.amount;
        if (ef.resource == ResourceType::kResKeys) opp_key_gift += ef.amount;
      }
      break;
    case EffectType::kEffGainPer: {
      const int g = ef.amount * eval_condition(tmp, p, cell, ef.cond);
      if (ef.recipient != RecipientType::kRecipOpponents) {
        if (ef.resource == ResourceType::kResGold) {
          tmp.gold[pu] += g;
          gold_gain += g;
        } else if (ef.resource == ResourceType::kResKeys) {
          tmp.keys[pu] += g;
          key_gain += g;
        }
      }
      if (ef.recipient == RecipientType::kRecipOpponents ||
          ef.recipient == RecipientType::kRecipEveryone) {
        if (ef.resource == ResourceType::kResGold) opp_gold_gift += g;
        if (ef.resource == ResourceType::kResKeys) opp_key_gift += g;
      }
      break;
    }
    case EffectType::kEffDiscardMarketCard: {
      int best_c = 0;
      const int rlen = tmp.river_len(ef.target_deck);
      for (int s = 0; s < rlen; ++s) {
        const int rcid = tmp.river_card(ef.target_deck, s);
        if (rcid >= 0) best_c = std::max(best_c, static_cast<int>(card_def(rcid).cost));
      }
      if (ef.resource == ResourceType::kResGold) {
        tmp.gold[pu] += best_c;
        gold_gain += best_c;
      } else if (ef.resource == ResourceType::kResKeys) {
        tmp.keys[pu] += best_c;
        key_gain += best_c;
      }
      break;
    }
    case EffectType::kEffAddGoldToEachPurse:
      for (int c = 0; c < kGridCells; ++c) {
        const int ocid = tmp.face_up_card(p, c);
        if (ocid >= 0 && card_def(ocid).is_purse()) {
          const auto cu = static_cast<std::size_t>(c);
          const int room = std::max(0, static_cast<int>(card_def(ocid).purse_capacity) -
                                           static_cast<int>(tmp.grid_purse_gold[pu][cu]));
          const int add = std::min(static_cast<int>(ef.amount), room);
          tmp.grid_purse_gold[pu][cu] = static_cast<std::int8_t>(tmp.grid_purse_gold[pu][cu] + add);
          purse_add += add;
        }
      }
      break;
    case EffectType::kEffFillTwoPurses: {
      for (int k = 0; k < 2; ++k) {
        int best_cell = -1, best_room = 0;
        for (int c = 0; c < kGridCells; ++c) {
          const int ocid = tmp.face_up_card(p, c);
          if (ocid >= 0 && card_def(ocid).is_purse()) {
            const int room = std::max(
                0, static_cast<int>(card_def(ocid).purse_capacity) -
                       static_cast<int>(tmp.grid_purse_gold[pu][static_cast<std::size_t>(c)]));
            if (room > best_room) {
              best_room = room;
              best_cell = c;
            }
          }
        }
        if (best_cell < 0) break;
        const auto bcu = static_cast<std::size_t>(best_cell);
        tmp.grid_purse_gold[pu][bcu] =
            static_cast<std::int8_t>(tmp.grid_purse_gold[pu][bcu] + best_room);
        purse_add += best_room;
      }
      break;
    }
  }
}

MarketCardEval evaluate_card_on_player(const CastleComboState& st, int p,
                                       const PlayerDerivedSummary& ps,
                                       const PlayerDerivedSummary* opp_ps,
                                       int cid) {
  MarketCardEval ev{};
  if (cid < 0 || cid >= kNumTotalCards || p < 0 || p >= st.num_players()) return ev;
  const auto pu = static_cast<std::size_t>(p);
  const CardDef& d = card_def(cid);
  ev.net_cost = st.discounted_cost(p, cid);
  if (st.is_terminal() || ps.rem_buys <= 0 || st.tableau_count[pu] >= kGridCells) {
    return ev;
  }
  ev.can_afford = (st.gold[pu] >= ev.net_cost);

  bool any = false;
  int sum_delta = 0;
  int count_legal = 0;
  for (int ps_slot = 0; ps_slot < kNumPosSlots; ++ps_slot) {
    if (!st.is_pos_slot_legal(p, ps_slot)) continue;
    ++count_legal;

    auto sim_branch = [&](int choose_idx, int& out_g, int& out_k, int& out_pa,
                          float& out_opp_tax) -> int {
      CastleComboState tmp = st;
      tmp.gold[pu] = std::max(0, tmp.gold[pu] - ev.net_cost);
      const int placed = tmp.place_card_on_grid(p, ps_slot, cid, CellState::kCellFaceUp);
      if (d.scoring_rule.type == ScoringType::kScorePosition && choose_idx <= 0) {
        if (((d.scoring_rule.pos_mask >> static_cast<unsigned>(placed)) & 1u) != 0u) {
          ++ev.pos_mask_legal_hits;
        }
        const int rem_t = tmp.is_terminal()
                              ? 0
                              : std::max(0, kGridCells - static_cast<int>(tmp.tableau_count[pu]));
        const int max_sr = std::max(0, kGridRows - static_cast<int>(tmp.grid_h[pu]));
        const int max_sc = std::max(0, kGridCols - static_cast<int>(tmp.grid_w[pu]));
        const int pr = placed / kGridCols, pc = placed % kGridCols;
        bool can_reach = false;
        for (int sr = 0; sr <= max_sr && !can_reach; ++sr) {
          for (int sc = 0; sc <= max_sc; ++sc) {
            if (sr + sc <= rem_t && pr + sr < kGridRows && pc + sc < kGridCols) {
              const int dst = (pr + sr) * kGridCols + (pc + sc);
              if (((d.scoring_rule.pos_mask >> static_cast<unsigned>(dst)) & 1u) != 0u) {
                can_reach = true;
                break;
              }
            }
          }
        }
        if (can_reach) ++ev.reachable_pos_hits;
      }
      out_g = 0;
      out_k = 0;
      out_pa = 0;
      int out_og = 0;
      int out_ok = 0;
      if (d.is_lock()) {
        tmp.grid_lock_key[pu][static_cast<std::size_t>(placed)] = 1;
      } else if (d.ability_kind == AbilityKind::kImmediate) {
        if (d.resolve_mode == ResolveMode::kResolveChooseOne && choose_idx >= 0 &&
            choose_idx < d.num_effects) {
          apply_deterministic_effect_preview(
              tmp, p, placed, d.immediate_effects[static_cast<std::size_t>(choose_idx)],
              out_g, out_k, out_pa, out_og, out_ok);
        } else {
          for (int i = 0; i < d.num_effects; ++i) {
            apply_deterministic_effect_preview(
                tmp, p, placed, d.immediate_effects[static_cast<std::size_t>(i)],
                out_g, out_k, out_pa, out_og, out_ok);
          }
        }
      }
      out_opp_tax = 0.0f;
      if (opp_ps != nullptr && (out_og > 0 || out_ok > 0)) {
        out_opp_tax =
            static_cast<float>(out_og) * opp_ps->eff_vp_per_wallet_gold +
            static_cast<float>(out_ok) *
                (static_cast<float>(opp_ps->eff_vp_per_key) +
                 (!opp_ps->can_move_messenger_step1 ? 2.0f : 0.0f));
      }
      const ScoreBreakdown nbd = tmp.compute_score_breakdown(p);
      int nvp = 0;
      for (int v : nbd) nvp += v;
      const int n_static_pos = compute_static_pos_vp(tmp, p);
      const int n_rem = tmp.is_terminal()
                            ? 0
                            : std::max(0, kGridCells - static_cast<int>(tmp.tableau_count[pu]));
      const int n_joint_pos = compute_joint_pos_vp_with_rem(tmp, p, n_rem);
      nvp += std::max(0, n_joint_pos - n_static_pos);
      return nvp - ps.projected_total_vp - static_cast<int>(std::lround(out_opp_tax));
    };

    int delta = 0, gg = 0, kg = 0, pa = 0;
    float opp_tax = 0.0f;
    if (d.ability_kind == AbilityKind::kImmediate &&
        d.resolve_mode == ResolveMode::kResolveChooseOne && d.num_effects >= 2) {
      int g0 = 0, k0 = 0, p0 = 0, g1 = 0, k1 = 0, p1 = 0;
      float t0 = 0.0f, t1 = 0.0f;
      const int d0 = sim_branch(0, g0, k0, p0, t0);
      const int d1 = sim_branch(1, g1, k1, p1, t1);
      if (d0 >= d1) {
        delta = d0; gg = g0; kg = k0; pa = p0; opp_tax = t0;
      } else {
        delta = d1; gg = g1; kg = k1; pa = p1; opp_tax = t1;
      }
    } else {
      delta = sim_branch(-1, gg, kg, pa, opp_tax);
    }

    ev.slot_vp_delta[static_cast<std::size_t>(ps_slot)] = delta;
    sum_delta += delta;
    if (!any || delta > ev.best_vp_delta) {
      ev.best_vp_delta = delta;
      ev.best_slot = ps_slot;
      ev.best_imm_gold_gain = gg;
      ev.best_imm_key_gain = kg;
      ev.best_imm_purse_add = pa;
      ev.best_opp_gift_vp_tax = opp_tax;
    }
    if (!any || delta < ev.worst_vp_delta) {
      ev.worst_vp_delta = delta;
    }
    any = true;
  }
  if (count_legal > 0) {
    ev.mean_vp_delta = static_cast<float>(sum_delta) / static_cast<float>(count_legal);
  }
  return ev;
}

struct MarketAllocResult {
  std::array<bool, 2 * kRiverSize> allocated{};
  std::array<float, 2 * kRiverSize> alloc_scale{};
  std::array<int, 2 * kRiverSize> alloc_key_needed{};
  std::array<int, 2 * kRiverSize> alloc_rem_gold{};
  std::array<int, 2 * kRiverSize> alloc_slot{};
  int win_step0_card = -1;
  int win_step0_slot = -1;
  std::array<int, 2> row_alloc_count{};
  std::array<int, 2> row_best_aff_vp{};
  std::array<bool, 2> row_forced_facedown{};
  int total_alloc_count = 0;
  float total_alloc_vp = 0.0f;
};

// Shared-budget greedy market pre-allocation + endgame T_rem truncation for player p.
MarketAllocResult allocate_market_budget(
    const CastleComboState& st, int p, const PlayerDerivedSummary& ps,
    const std::array<std::array<MarketCardEval, kRiverSize>, 2>& evals) {
  MarketAllocResult res{};
  res.alloc_slot.fill(-1);
  if (p < 0 || p >= st.num_players()) return res;
  const auto pu = static_cast<std::size_t>(p);
  const int v_buys =
      (st.is_terminal() || st.tableau_count[pu] >= kGridCells) ? 0 : ps.rem_buys;
  if (v_buys <= 0) return res;

  for (int loc = 0; loc < 2; ++loc) {
    const auto lu = static_cast<std::size_t>(loc);
    const DeckType dk = static_cast<DeckType>(loc);
    const int rlen = st.river_len(dk);
    bool any_aff = false;
    int best_vp = 0;
    for (int s = 0; s < rlen; ++s) {
      const auto su = static_cast<std::size_t>(s);
      if (st.river_card(dk, s) >= 0 && evals[lu][su].can_afford) {
        if (!any_aff || evals[lu][su].best_vp_delta > best_vp) {
          best_vp = evals[lu][su].best_vp_delta;
        }
        any_aff = true;
      }
    }
    res.row_best_aff_vp[lu] = any_aff ? best_vp : 0;
    res.row_forced_facedown[lu] = (rlen > 0 && !any_aff);
  }

  int v_gold = st.gold[pu];
  int v_keys = st.keys[pu];
  DeckType v_msgr = st.messenger;
  const int v_key_spent =
      (p == st.current_player()) ? static_cast<int>(st.key_spent_this_turn) : 0;
  unsigned used_cells = 0u;

  for (int step_k = 0; step_k < v_buys; ++step_k) {
    int best_m = -1;
    int best_key_needed = 0;
    int best_chosen_slot = -1;
    int best_slot_delta = 0;
    float best_net_gain = -1e9f;

    for (int m = 0; m < 2 * kRiverSize; ++m) {
      const auto mu = static_cast<std::size_t>(m);
      if (res.allocated[mu]) continue;
      const int loc = m / kRiverSize;
      const int s = m % kRiverSize;
      const DeckType dk = static_cast<DeckType>(loc);
      if (s >= st.river_len(dk)) continue;
      const int cid = st.river_card(dk, s);
      if (cid < 0) continue;

      const int key_needed = (dk == v_msgr) ? 0 : 1;
      if (key_needed == 1 && !(v_keys >= 1 && (step_k > 0 || v_key_spent == 0))) continue;

      const auto& ev = evals[static_cast<std::size_t>(loc)][static_cast<std::size_t>(s)];
      if (v_gold < ev.net_cost || ev.best_slot < 0) continue;

      int chosen_slot = -1;
      int slot_delta = ev.best_vp_delta;
      if (ev.best_slot >= kGridCells ||
          (used_cells & (1u << static_cast<unsigned>(ev.best_slot))) == 0u) {
        chosen_slot = ev.best_slot;
      } else {
        for (int ps_slot = 0; ps_slot < kNumPosSlots; ++ps_slot) {
          if (!st.is_pos_slot_legal(p, ps_slot)) continue;
          if (ps_slot < kGridCells &&
              (used_cells & (1u << static_cast<unsigned>(ps_slot))) != 0u) {
            continue;
          }
          const int d = ev.slot_vp_delta[static_cast<std::size_t>(ps_slot)];
          if (chosen_slot < 0 || d > slot_delta) {
            chosen_slot = ps_slot;
            slot_delta = d;
          }
        }
      }
      if (chosen_slot < 0) continue;

      const float resource_equiv =
          0.45f * static_cast<float>(ev.best_imm_gold_gain) +
          0.25f * static_cast<float>(ev.best_imm_key_gain);
      const float net_gain =
          static_cast<float>(slot_delta) + resource_equiv -
          static_cast<float>(key_needed * ps.eff_vp_per_key);
      if (best_m < 0 || net_gain > best_net_gain ||
          (net_gain == best_net_gain && key_needed < best_key_needed)) {
        best_m = m;
        best_key_needed = key_needed;
        best_chosen_slot = chosen_slot;
        best_slot_delta = slot_delta;
        best_net_gain = net_gain;
      }
    }

    if (best_m < 0 || (step_k >= 1 && best_net_gain <= 0.0f)) break;

    const auto bmu = static_cast<std::size_t>(best_m);
    const int loc = best_m / kRiverSize;
    const int s = best_m % kRiverSize;
    const DeckType dk = static_cast<DeckType>(loc);
    const int cid = st.river_card(dk, s);
    const auto& ev = evals[static_cast<std::size_t>(loc)][static_cast<std::size_t>(s)];
    const int post_g = std::max(0, v_gold - ev.net_cost);
    const float sc = (step_k == 0) ? 1.0f : 0.5f;

    res.allocated[bmu] = true;
    res.alloc_scale[bmu] = sc;
    res.alloc_key_needed[bmu] = best_key_needed;
    res.alloc_rem_gold[bmu] = post_g;
    res.alloc_slot[bmu] = best_chosen_slot;
    ++res.row_alloc_count[static_cast<std::size_t>(loc)];
    ++res.total_alloc_count;
    res.total_alloc_vp += sc * static_cast<float>(best_slot_delta);
    if (step_k == 0) {
      res.win_step0_card = best_m;
      res.win_step0_slot = best_chosen_slot;
    }

    v_gold = post_g + ev.best_imm_gold_gain;
    v_keys = v_keys - best_key_needed + ev.best_imm_key_gain;
    if (card_def(cid).moves_messenger) v_msgr = opposite_deck(v_msgr);
    if (best_chosen_slot < kGridCells) {
      used_cells |= (1u << static_cast<unsigned>(best_chosen_slot));
    } else if (best_chosen_slot < kPosPushLeftBase) {
      const int dc = best_chosen_slot - kPosPushTopBase;
      used_cells = ((used_cells << kGridCols) & 0x1FFu) | (1u << static_cast<unsigned>(dc));
    } else {
      const int dr = best_chosen_slot - kPosPushLeftBase;
      unsigned shifted = 0u;
      for (int rr = 0; rr < kGridRows; ++rr) {
        for (int cc = 0; cc < kGridCols - 1; ++cc) {
          if ((used_cells >> static_cast<unsigned>(rr * kGridCols + cc)) & 1u) {
            shifted |= (1u << static_cast<unsigned>(rr * kGridCols + cc + 1));
          }
        }
      }
      used_cells = shifted | (1u << static_cast<unsigned>(dr * kGridCols));
    }
  }
  return res;
}

DeckType active_target_market_deck(const CastleComboState& st) noexcept {
  if (st.phase == Phase::kPhaseDiscardFromRow &&
      st.active_source_card >= 0 && st.active_source_card < kNumTotalCards) {
    const CardDef& d = card_def(st.active_source_card);
    for (int i = 0; i < d.num_effects; ++i) {
      if (d.immediate_effects[static_cast<std::size_t>(i)].type ==
          EffectType::kEffDiscardMarketCard) {
        return d.immediate_effects[static_cast<std::size_t>(i)].target_deck;
      }
    }
  }
  return st.messenger;
}

}  // namespace

CastleComboEncoder::CastleComboEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = true;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_pointer_heads = kNumPointerHeads;
  layout_.num_anchor_ids = kNumAnchors;
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = false;

  layout_.action_token.assign(static_cast<std::size_t>(kActionSpace), -1);
  layout_.action_head.assign(static_cast<std::size_t>(kActionSpace), -1);
  layout_.anchor_action.assign(static_cast<std::size_t>(kNumAnchors * kNumPointerHeads), -1);

  auto bind = [&](int anchor_idx, int head, ActionId act) {
    layout_.anchor_action[static_cast<std::size_t>(anchor_idx * kNumPointerHeads + head)] = act;
  };
  bind(kAnchorGlobal, 0, kActMoveMessenger);
  bind(kAnchorGlobal, 1, kActRefreshRow);
  bind(kAnchorGlobal, 2, kActPassEndLock);
  bind(kAnchorGlobal, 3, kActChooseOptionA);
  bind(kAnchorGlobal, 4, kActChooseOptionB);
  bind(kAnchorBannerBase + 0, 0, kActRefreshCastle);
  bind(kAnchorBannerBase + 1, 0, kActRefreshVillage);
  for (int s = 0; s < kRiverSize; ++s) {
    bind(kAnchorActiveMarketBase + s, 0, kActDiscardFromRowBase + s);
  }
  for (int cell = 0; cell < kGridCells; ++cell) {
    for (int s = 0; s < kRiverSize; ++s) {
      bind(kAnchorOwnCellBase + cell, s, kActRecruitFaceUpBase + s * kNumPosSlots + cell);
      bind(kAnchorOwnCellBase + cell, 3 + s, kActRecruitFaceDownBase + s * kNumPosSlots + cell);
    }
    bind(kAnchorOwnCellBase + cell, 6, kActUnlockBase + cell);
    bind(kAnchorOwnCellBase + cell, 7, kActActivateAdjacentBase + cell);
  }
  for (int dc = 0; dc < kGridCols; ++dc) {
    for (int s = 0; s < kRiverSize; ++s) {
      bind(kAnchorOwnCellBase + dc, 8 + s,
           kActRecruitFaceUpBase + s * kNumPosSlots + (kPosPushTopBase + dc));
      bind(kAnchorOwnCellBase + dc, 11 + s,
           kActRecruitFaceDownBase + s * kNumPosSlots + (kPosPushTopBase + dc));
    }
  }
  for (int dr = 0; dr < kGridRows; ++dr) {
    for (int s = 0; s < kRiverSize; ++s) {
      bind(kAnchorOwnCellBase + dr * kGridCols, 14 + s,
           kActRecruitFaceUpBase + s * kNumPosSlots + (kPosPushLeftBase + dr));
      bind(kAnchorOwnCellBase + dr * kGridCols, 17 + s,
           kActRecruitFaceDownBase + s * kNumPosSlots + (kPosPushLeftBase + dr));
    }
  }
}

std::string CastleComboEncoder::layout_json() {
  return "{\"token_dim\":88,\"header\":7,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"grp\",\"px\",\"py\"],"
         "\"num_heads\":20,\"relation_key_column\":79,\"relation_link_column\":80,"
         "\"relation_link_count\":8,\"relation_max_id\":53,"
         "\"token_positions\":true,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"shield\",\"banner\",\"market\",\"own_cell\",\"opp_cell\"]}";
}

void CastleComboEncoder::encode_features(const IGameState& masked_state,
                                         int perspective_player,
                                         const IBeliefTracker* /*tracker*/,
                                         std::vector<float>* out) const {
  const auto& st = checked_cast<CastleComboState>(masked_state);
  const int n_players = st.num_players();
  if (perspective_player < 0 || perspective_player >= n_players) {
    throw std::out_of_range("CastleComboEncoder::encode_features: bad perspective_player");
  }

  out->clear();
  out->reserve(static_cast<std::size_t>((15 + 10 * n_players) * kTokenDim));

  const UnseenPoolStats unseen = compute_unseen_stats(st);
  std::array<PlayerDerivedSummary, kMaxPlayers> psum{};
  for (int rel_p = 0; rel_p < n_players; ++rel_p) {
    const int p = (perspective_player + rel_p) % n_players;
    psum[static_cast<std::size_t>(p)] = summarize_player(st, p);
    populate_player_synergies(st, p, psum[static_cast<std::size_t>(p)]);
  }
  for (int rel_p = n_players - 1; rel_p >= 0; --rel_p) {
    const int p = (perspective_player + rel_p) % n_players;
    const PlayerDerivedSummary* opp_ptr =
        (n_players >= 2) ? &psum[static_cast<std::size_t>((p + 1) % n_players)] : nullptr;
    populate_player_trigger_values(st, p, psum[static_cast<std::size_t>(p)], opp_ptr);
  }

  const int me = perspective_player;
  const int opp1 = (perspective_player + 1) % n_players;
  const auto& me_s = psum[static_cast<std::size_t>(me)];
  const auto& opp1_s = psum[static_cast<std::size_t>(opp1)];
  const DeckType target_mkt_deck = active_target_market_deck(st);
  const std::array<int, kRelLinkCount> kZeroLinks{};

  // Pre-evaluate all 6 market cards for observer (`me`) and primary opponent (`opp1`).
  std::array<std::array<MarketCardEval, kRiverSize>, 2> me_mkt_eval{};
  std::array<std::array<MarketCardEval, kRiverSize>, 2> opp_mkt_eval{};
  for (int loc = 0; loc < 2; ++loc) {
    const auto lu = static_cast<std::size_t>(loc);
    const DeckType dk = static_cast<DeckType>(loc);
    const int rlen = st.river_len(dk);
    for (int s = 0; s < rlen; ++s) {
      const auto su = static_cast<std::size_t>(s);
      const int cid = st.river_card(dk, s);
      if (cid >= 0) {
        me_mkt_eval[lu][su] = evaluate_card_on_player(
            st, me, me_s, (n_players >= 2) ? &opp1_s : nullptr, cid);
        opp_mkt_eval[lu][su] = evaluate_card_on_player(
            st, opp1, opp1_s, (n_players >= 2) ? &me_s : nullptr, cid);
      }
    }
  }
  const MarketAllocResult me_alloc = allocate_market_budget(st, me, me_s, me_mkt_eval);
  const MarketAllocResult opp_alloc =
      (n_players >= 2) ? allocate_market_budget(st, opp1, opp1_s, opp_mkt_eval)
                       : MarketAllocResult{};

  // ---- 1. Global / Phase / Turn / Expansion / Unseen-Pool Token ----
  {
    float* t = push_token(*out, kEntGlobal, kAnchorGlobal, kTokGlobal, 0, 0, 0, 0, kZeroLinks);
    float* f = t + kF;
    int min_tab = kGridCells, max_tab = 0, sum_tab = 0;
    for (int p = 0; p < n_players; ++p) {
      const int tc = st.tableau_count[static_cast<std::size_t>(p)];
      min_tab = std::min(min_tab, tc);
      max_tab = std::max(max_tab, tc);
      sum_tab += tc;
    }
    const int obs_tc = st.tableau_count[static_cast<std::size_t>(me)];
    f[0] = st.is_expansion() ? 1.0f : 0.0f;
    f[1] = static_cast<float>(n_players) / 5.0f;
    f[2] = (st.current_player() == me) ? 1.0f : 0.0f;
    f[3] = (st.first_player() == me) ? 1.0f : 0.0f;
    f[4] = st.is_terminal() ? 1.0f : 0.0f;
    f[5] = static_cast<float>(min_tab) / 9.0f;
    f[6] = static_cast<float>(max_tab) / 9.0f;
    f[7] = static_cast<float>(sum_tab) / static_cast<float>(9 * n_players);
    f[8] = static_cast<float>(kGridCells - obs_tc) / 9.0f;
    f[9 + static_cast<int>(st.phase)] = 1.0f;               // [9..15]
    f[16 + static_cast<int>(st.messenger)] = 1.0f;          // [16..17]
    f[18] = (st.key_spent_this_turn != 0) ? 1.0f : 0.0f;
    f[19] = (st.lock_used_this_turn != 0) ? 1.0f : 0.0f;
    f[20] = (st.active_source_card >= 0) ? 1.0f : 0.0f;
    f[21] = (st.active_source_card >= 0 &&
             card_def(st.active_source_card).resolve_mode == ResolveMode::kResolveChooseOne)
                ? 1.0f
                : 0.0f;
    if (st.active_cell >= 0 && st.active_cell < kGridCells) {
      f[22] = 1.0f;
      f[23] = static_cast<float>(st.active_cell / kGridCols) / 2.0f;
      f[24] = static_cast<float>(st.active_cell % kGridCols) / 2.0f;
    }
    if (st.bought_cell >= 0 && st.bought_cell < kGridCells) {
      f[25] = 1.0f;
      f[26] = static_cast<float>(st.bought_cell / kGridCols) / 2.0f;
      f[27] = static_cast<float>(st.bought_cell % kGridCols) / 2.0f;
    }
    f[28 + static_cast<int>(st.return_step)] = 1.0f;        // [28..30]
    f[31] = static_cast<float>(st.castle_river_len) / 3.0f;
    f[32] = static_cast<float>(st.village_river_len) / 3.0f;
    f[33] = static_cast<float>(st.castle_deck_len) / 45.0f;
    f[34] = static_cast<float>(st.village_deck_len) / 45.0f;
    f[35] = static_cast<float>(st.castle_discard_len) / 45.0f;
    f[36] = static_cast<float>(st.village_discard_len) / 45.0f;
    f[37] = (st.castle_river_len + st.castle_deck_len + st.castle_discard_len == 0) ? 1.0f : 0.0f;
    f[38] = (st.village_river_len + st.village_deck_len + st.village_discard_len == 0) ? 1.0f : 0.0f;

    const float cap = static_cast<float>(st.active_deck_capacity());
    const float inv_unseen = 1.0f / std::max(1.0f, unseen.total_unseen);
    f[39] = unseen.draw[0].count / cap;
    f[40] = unseen.draw[1].count / cap;
    for (int sh = 0; sh < kNumShields; ++sh) {
      const auto shu = static_cast<std::size_t>(sh);
      f[41 + sh] = (unseen.draw[0].with_shield[shu] + unseen.draw[1].with_shield[shu]) * inv_unseen;
    }
    f[47] = unseen.draw[0].count * inv_unseen;
    f[48] = unseen.draw[1].count * inv_unseen;
    f[49] = (unseen.draw[0].cost_sum + unseen.draw[1].cost_sum) * inv_unseen / 10.0f;
    f[50] = (unseen.draw[0].zero_cost + unseen.draw[1].zero_cost) * inv_unseen;
    f[51] = (unseen.draw[0].high_cost + unseen.draw[1].high_cost) * inv_unseen;
    f[52] = (unseen.draw[0].purses + unseen.draw[1].purses) * inv_unseen;
    f[53] = (unseen.draw[0].discounts + unseen.draw[1].discounts) * inv_unseen;
    f[54] = (unseen.draw[0].locks + unseen.draw[1].locks) * inv_unseen;
    f[55] = (unseen.draw[0].moves_msg + unseen.draw[1].moves_msg) * inv_unseen;

    if (st.active_source_card >= 0 && st.active_source_card < kNumTotalCards) {
      const CardDef& ad = card_def(st.active_source_card);
      f[56] = (ad.deck == DeckType::kVillage) ? 1.0f : 0.0f;
      f[57] = static_cast<float>(ad.cost) / 10.0f;
      const int act_p = st.current_player();
      const int act_cell = (st.active_cell >= 0 && st.active_cell < kGridCells) ? st.active_cell : 0;
      for (int ei = 0; ei < std::min<int>(2, ad.num_effects); ++ei) {
        const ImmediateEffect& ef = ad.immediate_effects[static_cast<std::size_t>(ei)];
        int val = (ef.type == EffectType::kEffGain)
                      ? static_cast<int>(ef.amount)
                      : (ef.type == EffectType::kEffGainPer
                             ? ef.amount * eval_condition(st, act_p, act_cell, ef.cond)
                             : 0);
        if (ef.resource == ResourceType::kResGold) f[58 + 2 * ei] = static_cast<float>(val) / 10.0f;
        if (ef.resource == ResourceType::kResKeys) f[59 + 2 * ei] = static_cast<float>(val) / 6.0f;
      }
    }
    f[62] = unseen.discard_dead[0];
    f[63] = unseen.discard_dead[1];
    f[64] = unseen.reshuffle_reach[0];
    f[65] = unseen.reshuffle_reach[1];
    f[66] = static_cast<float>(me_alloc.total_alloc_count) / 6.0f;
    f[67] = clampf(me_alloc.total_alloc_vp / 40.0f, -1.5f, 2.0f);
    f[68] = static_cast<float>(opp_alloc.total_alloc_count) / 6.0f;
    f[69] = clampf(opp_alloc.total_alloc_vp / 40.0f, -1.5f, 2.0f);
  }

  // ---- 2. Per-Player Summary & Live/Unrealized Potential VP Tokens (rel_p = 0..N-1) ----
  for (int rel_p = 0; rel_p < n_players; ++rel_p) {
    const int p = (perspective_player + rel_p) % n_players;
    const auto pu = static_cast<std::size_t>(p);
    const auto& ps = psum[pu];
    int best_other_vp = -9999;
    for (int q = 0; q < n_players; ++q) {
      if (q != p) best_other_vp = std::max(best_other_vp, psum[static_cast<std::size_t>(q)].live_total_vp);
    }
    if (best_other_vp == -9999) best_other_vp = ps.live_total_vp;

    float* t = push_token(*out, kEntPlayerBase + rel_p, -1, kTokPlayer, 0, 0, 0, 0, kZeroLinks);
    float* f = t + kF;
    f[rel_p] = 1.0f;  // [0..4] rel_seat one-hot
    f[5] = (st.current_player() == p) ? 1.0f : 0.0f;
    f[6] = (st.first_player() == p) ? 1.0f : 0.0f;
    f[7] = static_cast<float>(ps.rem_buys) / 9.0f;
    f[8] = static_cast<float>(st.gold[pu]) / 25.0f;
    f[9] = static_cast<float>(std::min(10, st.gold[pu])) / 10.0f;
    f[10] = static_cast<float>(st.keys[pu]) / 10.0f;
    f[11] = (st.keys[pu] >= 1) ? 1.0f : 0.0f;
    f[12] = static_cast<float>(st.tableau_count[pu]) / 9.0f;
    f[13] = static_cast<float>(ps.rem_buys) / 9.0f;
    f[14] = static_cast<float>(st.grid_h[pu]) / 3.0f;
    f[15] = static_cast<float>(st.grid_w[pu]) / 3.0f;
    f[16] = static_cast<float>(ps.castle_discount) / 4.0f;
    f[17] = static_cast<float>(ps.village_discount) / 4.0f;
    for (int sh = 0; sh < kNumShields; ++sh) {
      f[18 + sh] = static_cast<float>(ps.shields[static_cast<std::size_t>(sh)]) / 8.0f;
    }
    f[24] = static_cast<float>(ps.distinct_shields) / 6.0f;
    f[25] = static_cast<float>(ps.missing_shields) / 6.0f;
    f[26] = static_cast<float>(ps.banners[0]) / 9.0f;
    f[27] = static_cast<float>(ps.banners[1]) / 9.0f;
    f[28] = static_cast<float>(ps.face_down_count) / 9.0f;
    f[29] = static_cast<float>(ps.discount_cards) / 5.0f;
    f[30] = static_cast<float>(ps.purse_cards) / 5.0f;
    f[31] = static_cast<float>(ps.lock_cards) / 5.0f;
    f[32] = static_cast<float>(ps.armed_locks) / 5.0f;
    f[33] = static_cast<float>(ps.activatable_locks) / 5.0f;
    for (int cat = 0; cat < kNumScoreCategories; ++cat) {
      f[34 + cat] = static_cast<float>(ps.breakdown[static_cast<std::size_t>(cat)]) / 40.0f;
    }
    f[39] = static_cast<float>(ps.live_total_vp) / 80.0f;
    f[40] = clampf(static_cast<float>(ps.live_total_vp - best_other_vp) / 40.0f, -1.5f, 1.5f);
    f[41] = static_cast<float>(ps.total_purse_cap) / 15.0f;
    f[42] = static_cast<float>(ps.cur_purse_gold) / 15.0f;
    f[43] = static_cast<float>((ps.proj_stored_gold - ps.cur_purse_gold) +
                               ps.capped_unfunded_purse_room) /
            15.0f;
    f[44] = static_cast<float>(ps.proj_stored_gold) / 15.0f;
    f[45] = static_cast<float>(ps.unrealized_purse_vp_max) / 30.0f;
    f[46] = static_cast<float>(ps.unfunded_purse_vp_headroom) / 30.0f;
    f[47] = static_cast<float>(ps.fragile_if_missing_vp) / 25.0f;
    f[48] = static_cast<float>(ps.complete_6sets) / 2.0f;
    f[49] = static_cast<float>(ps.needed_for_next_6set) / 6.0f;
    f[50] = static_cast<float>(ps.active_6set_scorers) / 3.0f;
    f[51] = static_cast<float>(ps.armed_locks) / 5.0f;
    f[52] = static_cast<float>(ps.retained_key_lock_vp) / 15.0f;
    f[53] = static_cast<float>(ps.best_unlock_gold) / 10.0f;
    f[54] = static_cast<float>(ps.best_unlock_keys) / 6.0f;
    f[55] = static_cast<float>(ps.key_vp_multipliers) / 2.0f;
    f[56] = static_cast<float>(ps.banker_count) / 2.0f;
    f[57] = static_cast<float>(ps.eff_vp_per_key) / 3.0f;
    f[58] = static_cast<float>(ps.eff_vp_per_purse_gold) / 3.0f;
    f[59] = ps.eff_vp_per_wallet_gold / 3.0f;
    f[60] = ps.can_move_messenger_step1 ? 1.0f : 0.0f;
    f[61] = static_cast<float>(ps.shift_reachable_pos_vp) / 20.0f;
    f[62] = static_cast<float>(ps.projected_total_vp) / 80.0f;
    f[63] = clampf(ps.best_unlock_net_vp / 15.0f, -0.5f, 1.5f);
    if (p == me) {
      f[64] = static_cast<float>(me_alloc.total_alloc_count) / 6.0f;
      f[65] = clampf(me_alloc.total_alloc_vp / 40.0f, -1.5f, 2.0f);
    } else if (n_players >= 2 && p == opp1) {
      f[64] = static_cast<float>(opp_alloc.total_alloc_count) / 6.0f;
      f[65] = clampf(opp_alloc.total_alloc_vp / 40.0f, -1.5f, 2.0f);
    }
  }

  // ---- 3. Six Shield Synergy / Color Anchor Tokens (rel_key = 1..6) ----
  const int me_left = st.left_neighbor(me);
  const int me_right = st.right_neighbor(me);
  for (int sh = 0; sh < kNumShields; ++sh) {
    const auto shu = static_cast<std::size_t>(sh);
    float* t = push_token(*out, kEntShieldBase + sh, -1, kTokShield, 0, 0, 0,
                          kRelShieldBase + sh, kZeroLinks);
    float* f = t + kF;
    f[sh] = 1.0f;
    const int own_c = me_s.shields[shu];
    const int opp1_c = opp1_s.shields[shu];
    int max_opp_c = 0;
    for (int rel_p = 1; rel_p < n_players; ++rel_p) {
      const int qp = (perspective_player + rel_p) % n_players;
      max_opp_c = std::max(max_opp_c, psum[static_cast<std::size_t>(qp)].shields[shu]);
    }
    const int nb_max = std::max(psum[static_cast<std::size_t>(me_left)].shields[shu],
                                psum[static_cast<std::size_t>(me_right)].shields[shu]);
    int act_riv_c = 0, oth_riv_c = 0;
    const DeckType oth_dk = opposite_deck(st.messenger);
    for (int s = 0; s < st.river_len(st.messenger); ++s) {
      const int cid = st.river_card(st.messenger, s);
      if (cid >= 0) act_riv_c += card_def(cid).count_shield(static_cast<ShieldColor>(sh));
    }
    for (int s = 0; s < st.river_len(oth_dk); ++s) {
      const int cid = st.river_card(oth_dk, s);
      if (cid >= 0) oth_riv_c += card_def(cid).count_shield(static_cast<ShieldColor>(sh));
    }
    f[6] = static_cast<float>(own_c) / 6.0f;
    f[7] = (own_c > 0) ? 1.0f : 0.0f;
    f[8] = static_cast<float>(own_c % 3) / 3.0f;
    f[9] = static_cast<float>(opp1_c) / 6.0f;
    f[10] = (opp1_c > 0) ? 1.0f : 0.0f;
    f[11] = static_cast<float>(max_opp_c) / 6.0f;
    f[12] = static_cast<float>(nb_max) / 6.0f;
    f[13] = static_cast<float>(act_riv_c) / 3.0f;
    f[14] = static_cast<float>(oth_riv_c) / 3.0f;
    f[15] = static_cast<float>(unseen.discard_with_shield[shu]) / 15.0f;
    f[16] = (unseen.draw[0].with_shield[shu] + unseen.draw[1].with_shield[shu]) / 18.0f;
    f[17] = unseen.draw[0].with_shield[shu] / std::max(1.0f, unseen.draw[0].count);
    f[18] = unseen.draw[1].with_shield[shu] / std::max(1.0f, unseen.draw[1].count);
    f[19] = static_cast<float>(me_s.vp_per_shield[shu]) / 10.0f;
    f[20] = static_cast<float>(me_s.if_present_pending_vp[shu]) / 10.0f;
    f[21] = static_cast<float>(me_s.if_missing_penalty_vp[shu]) / 15.0f;
    f[22] = static_cast<float>(me_s.neighbor_shield_mul[shu]) / 6.0f;
    f[23] = static_cast<float>(opp1_s.vp_per_shield[shu]) / 10.0f;
    f[24] = static_cast<float>(opp1_s.if_present_pending_vp[shu]) / 10.0f;
    f[25] = static_cast<float>(opp1_s.if_missing_penalty_vp[shu]) / 15.0f;
  }

  // ---- 4. Two Location / Banner Anchor Tokens (rel_key = 7..8) ----
  for (int loc = 0; loc < 2; ++loc) {
    const auto lu = static_cast<std::size_t>(loc);
    const DeckType dk = static_cast<DeckType>(loc);
    float* t = push_token(*out, kEntBannerBase + loc, kAnchorBannerBase + loc,
                          kTokBanner, 0, 0, 0, kRelBannerBase + loc, kZeroLinks);
    float* f = t + kF;
    const int rlen = st.river_len(dk), dlen = st.deck_len(dk), clen = st.discard_len(dk);
    const auto& du = unseen.draw[lu];
    const auto& cu_disc = unseen.discard[lu];
    const float inv_du = 1.0f / std::max(1.0f, du.count);
    const float inv_disc = 1.0f / std::max(1.0f, cu_disc.count);
    const float draw_w =
        (clen > 0) ? std::min(1.0f, static_cast<float>(dlen) / 3.0f) : 1.0f;
    auto mix_deck = [&](float draw_v, float disc_v) -> float {
      return draw_w * (draw_v * inv_du) + (1.0f - draw_w) * (disc_v * inv_disc);
    };
    int zero_cost_riv = 0;
    for (int s = 0; s < rlen; ++s) {
      const int cid = st.river_card(dk, s);
      if (cid >= 0 && card_def(cid).cost == 0) ++zero_cost_riv;
    }
    const int own_aff = me_alloc.row_alloc_count[lu];
    const int opp_aff = opp_alloc.row_alloc_count[lu];
    f[loc] = 1.0f;
    f[2] = (st.messenger == dk) ? 1.0f : 0.0f;
    f[3] = (rlen + dlen + clen == 0) ? 1.0f : 0.0f;
    f[4] = static_cast<float>(rlen) / 3.0f;
    f[5] = static_cast<float>(dlen) / 45.0f;
    f[6] = static_cast<float>(clen) / 45.0f;
    f[7] = static_cast<float>(dlen + clen) / 45.0f;
    f[8] = static_cast<float>(me_s.banners[lu]) / 9.0f;
    f[9] = static_cast<float>(loc == 0 ? me_s.castle_discount : me_s.village_discount) / 4.0f;
    f[10] = static_cast<float>(opp1_s.banners[lu]) / 9.0f;
    f[11] = static_cast<float>(loc == 0 ? opp1_s.castle_discount : opp1_s.village_discount) / 4.0f;
    f[12] = static_cast<float>(std::max(psum[static_cast<std::size_t>(me_left)].banners[lu],
                                        psum[static_cast<std::size_t>(me_right)].banners[lu])) / 9.0f;
    for (int sh = 0; sh < kNumShields; ++sh) {
      const auto shu = static_cast<std::size_t>(sh);
      f[13 + sh] = mix_deck(du.with_shield[shu], cu_disc.with_shield[shu]);
    }
    f[19] = mix_deck(du.cost_sum, cu_disc.cost_sum) / 10.0f;
    f[20] = mix_deck(du.purses, cu_disc.purses);
    f[21] = mix_deck(du.discounts, cu_disc.discounts);
    f[22] = mix_deck(du.locks, cu_disc.locks);
    f[23] = mix_deck(du.moves_msg, cu_disc.moves_msg);
    f[24] = static_cast<float>(me_s.vp_per_banner[lu]) / 10.0f;
    f[25] = static_cast<float>(opp1_s.vp_per_banner[lu]) / 10.0f;
    f[26] = static_cast<float>(own_aff) / 3.0f;
    f[27] = static_cast<float>(opp_aff) / 3.0f;
    f[28] = static_cast<float>(zero_cost_riv) / 3.0f;
    f[29] = unseen.discard_dead[lu];
    f[30] = unseen.reshuffle_reach[lu];
    f[31] = clampf(static_cast<float>(opp_alloc.row_best_aff_vp[lu]) / 20.0f, -0.5f, 1.5f);
    f[32] = opp_alloc.row_forced_facedown[lu] ? 1.0f : 0.0f;
    f[33] = (!opp1_s.can_move_messenger_step1) ? 1.0f : 0.0f;
  }

  // ---- 5. Six Market River Card Tokens (Castle 0..2, Village 0..2) ----
  for (int loc = 0; loc < 2; ++loc) {
    const auto lu = static_cast<std::size_t>(loc);
    const DeckType dk = static_cast<DeckType>(loc);
    const int rlen = st.river_len(dk);
    for (int s = 0; s < kRiverSize; ++s) {
      const auto su = static_cast<std::size_t>(s);
      const auto m_idx = static_cast<std::size_t>(loc * kRiverSize + s);
      const bool occ = (s < rlen && st.river_card(dk, s) >= 0);
      const int cid = occ ? st.river_card(dk, s) : kEmptyCard;
      const int ent = occ ? (kEntCardBase + cid) : 0;
      const int anc = (dk == target_mkt_deck) ? (kAnchorActiveMarketBase + s) : -1;
      std::array<int, kRelLinkCount> links{};
      if (occ) fill_market_card_links(card_def(cid), links);

      float* t = push_token(*out, ent, anc, kTokMarket, 0, 0, 0, 0, links);
      float* f = t + kF;
      f[0] = occ ? 1.0f : 0.0f;
      f[1 + loc] = 1.0f;
      f[3 + s] = 1.0f;
      f[6] = (st.messenger == dk) ? 1.0f : 0.0f;
      f[7] = (target_mkt_deck == dk) ? 1.0f : 0.0f;
      if (occ) {
        const CardDef& d = card_def(cid);
        encode_card_desc(f + 8, d);
        const auto& mev = me_mkt_eval[lu][su];
        const auto& oev = opp_mkt_eval[lu][su];
        const bool me_ok = (me_s.rem_buys > 0) && me_alloc.allocated[m_idx];
        const bool opp_ok = (n_players >= 2 && opp1_s.rem_buys > 0) && opp_alloc.allocated[m_idx];
        const float me_sc = me_ok ? me_alloc.alloc_scale[m_idx] : 0.0f;
        const float opp_sc = opp_ok ? opp_alloc.alloc_scale[m_idx] : 0.0f;

        f[44] = static_cast<float>(mev.net_cost) / 10.0f;
        f[45] = me_ok ? 1.0f : 0.0f;
        f[46] = me_ok ? (static_cast<float>(me_alloc.alloc_rem_gold[m_idx]) / 20.0f) : 0.0f;
        f[47] = (me_ok && me_alloc.alloc_key_needed[m_idx] > 0) ? 1.0f : 0.0f;
        f[48] = static_cast<float>(oev.net_cost) / 10.0f;
        f[49] = opp_ok ? 1.0f : 0.0f;
        f[50] = opp_ok ? (static_cast<float>(opp_alloc.alloc_rem_gold[m_idx]) / 20.0f) : 0.0f;
        f[51] = static_cast<float>(d.cost) / 10.0f;
        f[52] = me_ok ? clampf(me_sc * static_cast<float>(mev.best_vp_delta) / 20.0f, -1.5f, 2.0f) : 0.0f;
        f[53] = me_ok ? clampf(me_sc * mev.mean_vp_delta / 20.0f, -1.5f, 2.0f) : 0.0f;
        f[54] = me_ok ? clampf(me_sc * static_cast<float>(mev.worst_vp_delta) / 20.0f, -1.5f, 2.0f) : 0.0f;
        f[55] = me_ok
                    ? clampf(me_sc * static_cast<float>(mev.best_vp_delta - mev.net_cost) / 20.0f,
                             -1.5f, 2.0f)
                    : 0.0f;
        f[56] = me_ok ? (me_sc * static_cast<float>(mev.best_imm_gold_gain) / 10.0f) : 0.0f;
        f[57] = me_ok
                    ? clampf(me_sc * static_cast<float>(mev.best_imm_gold_gain - mev.net_cost) / 10.0f,
                             -1.5f, 1.5f)
                    : 0.0f;
        f[58] = me_ok ? (me_sc * static_cast<float>(mev.best_imm_key_gain) / 5.0f) : 0.0f;
        f[59] = me_ok ? (me_sc * static_cast<float>(mev.best_imm_purse_add) / 6.0f) : 0.0f;
        f[60] = opp_ok ? clampf(opp_sc * static_cast<float>(oev.best_vp_delta) / 20.0f, -1.5f, 2.0f) : 0.0f;
        f[61] = (me_ok && mev.best_vp_delta != mev.worst_vp_delta) ? 1.0f : 0.0f;
        f[62] = me_ok ? (me_sc * static_cast<float>(mev.pos_mask_legal_hits) / 6.0f) : 0.0f;
        f[63] = (me_ok && me_alloc.alloc_key_needed[m_idx] == 0) ? 1.0f : 0.0f;
        const bool opp_trapped = !opp1_s.can_move_messenger_step1;
        const DeckType post_msg_dk =
            d.moves_messenger ? opposite_deck(st.messenger) : st.messenger;
        f[64] = (post_msg_dk == DeckType::kVillage) ? 1.0f : 0.0f;
        f[65] = (me_ok && opp_trapped && opp1_s.rem_buys > 0)
                    ? clampf(me_sc * static_cast<float>(
                                 opp_alloc.row_best_aff_vp[static_cast<std::size_t>(st.messenger)] -
                                 opp_alloc.row_best_aff_vp[static_cast<std::size_t>(post_msg_dk)]) /
                                 20.0f,
                             -1.5f, 1.5f)
                    : 0.0f;
        f[66] = me_ok ? clampf(me_sc * mev.best_opp_gift_vp_tax / 15.0f, 0.0f, 1.5f) : 0.0f;
        f[67] = opp_ok ? (opp_sc * static_cast<float>(oev.best_imm_gold_gain) / 10.0f) : 0.0f;
        f[68] = opp_ok ? (opp_sc * static_cast<float>(oev.best_imm_key_gain) / 5.0f) : 0.0f;
        f[69] = opp_ok ? (opp_sc * static_cast<float>(oev.best_imm_purse_add) / 6.0f) : 0.0f;
        f[70] = opp_ok ? (opp_sc * static_cast<float>(oev.reachable_pos_hits) / 6.0f) : 0.0f;
        f[71] = opp_ok ? clampf(opp_sc * static_cast<float>(oev.best_vp_delta) / 20.0f, -1.5f, 2.0f) : 0.0f;
      }
    }
  }

  // ---- 6. N x 9 Tableau Cell Tokens (grp = 1 + rel_p, px = col, py = row) ----
  const auto msg_lu = static_cast<std::size_t>(st.messenger);
  const int msg_rlen = st.river_len(st.messenger);
  for (int rel_p = 0; rel_p < n_players; ++rel_p) {
    const int p = (perspective_player + rel_p) % n_players;
    const auto pu = static_cast<std::size_t>(p);
    const auto& ps = psum[pu];
    const int tok_type = (rel_p == 0) ? kTokOwnCell : kTokOppCell;
    const int grp = 1 + rel_p;

    for (int cell = 0; cell < kGridCells; ++cell) {
      const auto cu = static_cast<std::size_t>(cell);
      const int r = cell / kGridCols;
      const int c = cell % kGridCols;
      const CellState cs = st.cell_state_enum(p, cell);
      const int cid = (cs == CellState::kCellFaceUp) ? st.face_up_card(p, cell) : kEmptyCard;
      const int ent = (cid >= 0) ? (kEntCardBase + cid) : 0;
      const int anc = (rel_p == 0) ? (kAnchorOwnCellBase + cell) : -1;
      const int rel_key = kRelCellBase + rel_p * kGridCells + cell;

      std::array<int, kRelLinkCount> links{};
      if (cid >= 0) {
        const CardDef& d = card_def(cid);
        for (int i = 0; i < d.num_shields && i < 3; ++i) {
          const int sh = static_cast<int>(d.shields[static_cast<std::size_t>(i)]);
          if (sh >= 0 && sh < kNumShields) links[static_cast<std::size_t>(i)] = kRelShieldBase + sh;
        }
        links[3] = kRelBannerBase + static_cast<int>(d.deck);
      }
      int adj_pos = 4;
      constexpr int kDr[4] = {-1, 1, 0, 0};
      constexpr int kDc[4] = {0, 0, -1, 1};
      for (int d_idx = 0; d_idx < 4; ++d_idx) {
        const int nr = r + kDr[d_idx], nc = c + kDc[d_idx];
        if (nr >= 0 && nr < kGridRows && nc >= 0 && nc < kGridCols) {
          links[static_cast<std::size_t>(adj_pos++)] =
              kRelCellBase + rel_p * kGridCells + (nr * kGridCols + nc);
        }
      }

      float* t = push_token(*out, ent, anc, tok_type, grp, c, r, rel_key, links);
      float* f = t + kF;
      f[static_cast<int>(cs)] = 1.0f;  // [0..2] Empty / FaceUp / FaceDown
      f[3 + rel_p] = 1.0f;             // [3..7] rel_p one-hot
      f[8] = (r < st.grid_h[pu] && c < st.grid_w[pu]) ? 1.0f : 0.0f;
      const bool leg_inbox = st.is_pos_slot_legal(p, cell);
      const bool leg_ptop = (r == 0 && st.is_pos_slot_legal(p, kPosPushTopBase + c));
      const bool leg_pleft = (c == 0 && st.is_pos_slot_legal(p, kPosPushLeftBase + r));
      f[9] = leg_inbox ? 1.0f : 0.0f;
      f[10] = leg_ptop ? 1.0f : 0.0f;
      f[11] = leg_pleft ? 1.0f : 0.0f;
      f[12] = (cs != CellState::kCellEmpty)
                  ? static_cast<float>(st.grid_order[pu][cu] + 1) / 9.0f
                  : 0.0f;
      const int pg = (cid >= 0 && card_def(cid).is_purse())
                         ? static_cast<int>(st.grid_purse_gold[pu][cu])
                         : 0;
      f[13] = static_cast<float>(pg) / 7.0f;
      f[14] = static_cast<float>(ps.cell_rem_open_room[cu]) / 7.0f;
      f[15] = static_cast<float>(ps.eff_purse[cu]) / 7.0f;
      f[16] = (cid >= 0 && st.grid_lock_key[pu][cu] > 0) ? 1.0f : 0.0f;
      f[17] = ps.cell_realizable_unlockable[cu] ? 1.0f : 0.0f;
      f[18] = (st.phase == Phase::kPhaseActivateAdjacent && p == st.current_player() &&
               is_valid_adj_target_cell(st, p, st.active_cell, cell))
                  ? 1.0f
                  : 0.0f;
      f[19] = (p == st.current_player() && st.active_cell == cell) ? 1.0f : 0.0f;
      f[20] = (p == st.current_player() && st.bought_cell == cell) ? 1.0f : 0.0f;
      f[21] = static_cast<float>(ps.cell_live_vp[cu]) / 20.0f;

      if (rel_p == 0 && me_s.rem_buys > 0 && me_alloc.win_step0_card >= 0) {
        const int m0 = me_alloc.win_step0_card;
        const int loc0 = m0 / kRiverSize;
        const int s0 = m0 % kRiverSize;
        const int win_slot0 = me_alloc.win_step0_slot;
        if (loc0 == static_cast<int>(st.messenger) && s0 < msg_rlen) {
          const auto& mev = me_mkt_eval[msg_lu][static_cast<std::size_t>(s0)];
          if (leg_inbox && win_slot0 == cell && mev.slot_vp_delta[cu] > 0) {
            f[22 + s0] = clampf(static_cast<float>(mev.slot_vp_delta[cu]) / 20.0f, 0.0f, 2.0f);
          }
          if (leg_ptop && win_slot0 == (kPosPushTopBase + c) &&
              mev.slot_vp_delta[static_cast<std::size_t>(kPosPushTopBase + c)] > 0) {
            f[25 + s0] = clampf(
                static_cast<float>(mev.slot_vp_delta[static_cast<std::size_t>(kPosPushTopBase + c)]) /
                    20.0f,
                0.0f, 2.0f);
          }
          if (leg_pleft && win_slot0 == (kPosPushLeftBase + r) &&
              mev.slot_vp_delta[static_cast<std::size_t>(kPosPushLeftBase + r)] > 0) {
            f[28 + s0] = clampf(
                static_cast<float>(mev.slot_vp_delta[static_cast<std::size_t>(kPosPushLeftBase + r)]) /
                    20.0f,
                0.0f, 2.0f);
          }
        }
      }
      f[31] = static_cast<float>(ps.cell_reachable_pos_vp[cu]) / 15.0f;
      f[32] = static_cast<float>(ps.cell_min_shifts_needed[cu]) / 4.0f;
      f[33] = clampf(ps.unlock_net_vp_delta[cu] / 15.0f, -0.5f, 1.5f);
      f[34] = clampf(ps.forger_copy_vp_value[cu] / 15.0f, -0.5f, 1.5f);
      f[35] = (cs == CellState::kCellEmpty && ps.rem_buys == 0)
                  ? 0.0f
                  : clampf(ps.best_adj_copyable_neighbor_vp[cu] / 15.0f, -0.5f, 1.5f);
      if (cid >= 0) {
        encode_card_desc(f + 36, card_def(cid));
      }
    }
  }
}

}  // namespace board_ai::castlecombo
