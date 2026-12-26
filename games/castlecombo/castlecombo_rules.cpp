#include "castlecombo_rules.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/rng_salt.h"

namespace board_ai::castlecombo {

namespace {

constexpr bool in_area(int src_cell, int cell, AreaScope area) noexcept {
  if (area == AreaScope::kAreaTableau) return true;
  if (src_cell < 0) return false;
  const int sr = src_cell / kGridCols;
  const int sc = src_cell % kGridCols;
  const int r = cell / kGridCols;
  const int c = cell % kGridCols;
  switch (area) {
    case AreaScope::kAreaRow:
      return r == sr;
    case AreaScope::kAreaColumn:
      return c == sc;
    case AreaScope::kAreaRowAndColumn:
      return r == sr || c == sc;
    case AreaScope::kAreaTableau:
      return true;
  }
  return false;
}

int popcount32(std::uint32_t x) noexcept {
  int cnt = 0;
  while (x != 0u) {
    x &= (x - 1u);
    ++cnt;
  }
  return cnt;
}

struct OpenPurse {
  int cell = 0;
  int room = 0;
  bool is_village = false;
};

std::vector<OpenPurse> collect_sorted_open_purses(const CastleComboState& st,
                                                  int player) {
  std::vector<OpenPurse> out;
  const auto pu = static_cast<std::size_t>(player);
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(player, cell);
    if (cid < 0) continue;
    const CardDef& def = card_def(cid);
    if (!def.is_purse()) continue;
    const int cur = st.grid_purse_gold[pu][static_cast<std::size_t>(cell)];
    const int room = static_cast<int>(def.purse_capacity) - cur;
    if (room > 0) {
      out.push_back(OpenPurse{cell, room, def.deck == DeckType::kVillage});
    }
  }
  std::sort(out.begin(), out.end(), [](const OpenPurse& a, const OpenPurse& b) {
    if (a.room != b.room) return a.room > b.room;
    if (a.is_village != b.is_village) return a.is_village > b.is_village;
    return a.cell < b.cell;
  });
  return out;
}

void project_endgame_player(const CastleComboState& st, int player,
                            std::array<int, kGridCells>& eff_purse_gold,
                            int& eff_total_keys, int& eff_leftover_gold) {
  const auto pu = static_cast<std::size_t>(player);
  eff_purse_gold.fill(0);
  eff_total_keys = st.keys[pu];
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = st.face_up_card(player, cell);
    if (cid < 0) continue;
    const auto cu = static_cast<std::size_t>(cell);
    if (card_def(cid).is_purse()) {
      eff_purse_gold[cu] = st.grid_purse_gold[pu][cu];
    }
    eff_total_keys += st.grid_lock_key[pu][cu];
  }
  int rem_gold = st.gold[pu];
  for (const OpenPurse& op : collect_sorted_open_purses(st, player)) {
    if (rem_gold <= 0) break;
    const int add = std::min(op.room, rem_gold);
    eff_purse_gold[static_cast<std::size_t>(op.cell)] += add;
    rem_gold -= add;
  }
  eff_leftover_gold = rem_gold;
}

}  // namespace

int eval_condition(const CastleComboState& st, int player, int src_cell,
                   const ConditionSpec& cond, int total_keys_override,
                   int stored_gold_override) {
  const auto pu = static_cast<std::size_t>(player);
  switch (cond.kind) {
    case ConditionKind::kCondNone:
      return 0;
    case ConditionKind::kCondShield: {
      int sum = 0;
      for (int c = 0; c < kGridCells; ++c) {
        if (!in_area(src_cell, c, cond.area)) continue;
        const int cid = st.face_up_card(player, c);
        if (cid >= 0) sum += card_def(cid).count_shield(cond.shield);
      }
      return sum;
    }
    case ConditionKind::kCondDifferentShields: {
      std::uint32_t mask = 0u;
      for (int c = 0; c < kGridCells; ++c) {
        if (!in_area(src_cell, c, cond.area)) continue;
        const int cid = st.face_up_card(player, c);
        if (cid < 0) continue;
        const CardDef& def = card_def(cid);
        for (int i = 0; i < def.num_shields; ++i) {
          const int s = static_cast<int>(def.shields[static_cast<std::size_t>(i)]);
          if (s >= 0) mask |= (1u << static_cast<unsigned>(s));
        }
      }
      return popcount32(mask);
    }
    case ConditionKind::kCondMissingShieldTypes: {
      ConditionSpec all_sh = cond;
      all_sh.kind = ConditionKind::kCondDifferentShields;
      all_sh.area = AreaScope::kAreaTableau;
      return kNumShields - eval_condition(st, player, src_cell, all_sh);
    }
    case ConditionKind::kCondShieldSets: {
      std::array<int, kNumShields> cnt{};
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid < 0) continue;
        const CardDef& def = card_def(cid);
        for (int i = 0; i < def.num_shields; ++i) {
          const int s = static_cast<int>(def.shields[static_cast<std::size_t>(i)]);
          if (s >= 0) ++cnt[static_cast<std::size_t>(s)];
        }
      }
      if (cond.set_size <= 0) return 0;
      std::array<int, kNumShields> req{};
      for (int i = 0; i < cond.set_size; ++i) {
        const int s = static_cast<int>(cond.set_shields[static_cast<std::size_t>(i)]);
        if (s >= 0) ++req[static_cast<std::size_t>(s)];
      }
      int best = 99;
      for (int s = 0; s < kNumShields; ++s) {
        if (req[static_cast<std::size_t>(s)] > 0) {
          best = std::min(best, cnt[static_cast<std::size_t>(s)] /
                                    req[static_cast<std::size_t>(s)]);
        }
      }
      return best == 99 ? 0 : best;
    }
    case ConditionKind::kCondIdenticalShieldTriples: {
      std::array<int, kNumShields> cnt{};
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid < 0) continue;
        const CardDef& def = card_def(cid);
        for (int i = 0; i < def.num_shields; ++i) {
          const int s = static_cast<int>(def.shields[static_cast<std::size_t>(i)]);
          if (s >= 0) ++cnt[static_cast<std::size_t>(s)];
        }
      }
      int triples = 0;
      for (int v : cnt) triples += v / 3;
      return triples;
    }
    case ConditionKind::kCondKeys:
      return total_keys_override >= 0 ? total_keys_override : st.keys[pu];
    case ConditionKind::kCondBanners: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).deck == cond.target_deck) ++cnt;
      }
      return cnt;
    }
    case ConditionKind::kCondBannerSets: {
      int c_cnt = 0;
      int v_cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid < 0) continue;
        if (card_def(cid).deck == DeckType::kCastle) {
          ++c_cnt;
        } else {
          ++v_cnt;
        }
      }
      int best = 99;
      if (cond.req_castle_banners > 0) best = std::min(best, c_cnt / cond.req_castle_banners);
      if (cond.req_village_banners > 0) best = std::min(best, v_cnt / cond.req_village_banners);
      return best == 99 ? 0 : best;
    }
    case ConditionKind::kCondCardsWithShieldCount: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).num_shields == cond.target_count) ++cnt;
      }
      return cnt;
    }
    case ConditionKind::kCondCardsWithCost: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid < 0) continue;
        const int cost = card_def(cid).cost;
        if (cond.cost_cmp == CostComparison::kCmpExact ? (cost == cond.target_cost)
                                                       : (cost >= cond.target_cost)) {
          ++cnt;
        }
      }
      return cnt;
    }
    case ConditionKind::kCondDiscountCards: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).is_discount()) ++cnt;
      }
      return cnt;
    }
    case ConditionKind::kCondFaceDownCards: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        if (st.cell_state_enum(player, c) == CellState::kCellFaceDown) ++cnt;
      }
      return cnt;
    }
    case ConditionKind::kCondPurses: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).is_purse()) ++cnt;
      }
      return cnt;
    }
    case ConditionKind::kCondStoredGold: {
      if (stored_gold_override >= 0) return stored_gold_override;
      int sum = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).is_purse()) {
          sum += st.grid_purse_gold[pu][static_cast<std::size_t>(c)];
        }
      }
      return sum;
    }
    case ConditionKind::kCondOccupiedSpaces:
      return st.tableau_count[pu];
    case ConditionKind::kCondEmptySpaces:
      return kGridCells - st.tableau_count[pu];
    case ConditionKind::kCondNeighborShields: {
      ConditionSpec sub{};
      sub.kind = ConditionKind::kCondShield;
      sub.shield = cond.shield;
      sub.area = AreaScope::kAreaTableau;
      return std::max(eval_condition(st, st.left_neighbor(player), -1, sub),
                      eval_condition(st, st.right_neighbor(player), -1, sub));
    }
    case ConditionKind::kCondNeighborBanners: {
      ConditionSpec sub{};
      sub.kind = ConditionKind::kCondBanners;
      sub.target_deck = cond.target_deck;
      return std::max(eval_condition(st, st.left_neighbor(player), -1, sub),
                      eval_condition(st, st.right_neighbor(player), -1, sub));
    }
    case ConditionKind::kCondDifferentCosts: {
      std::uint32_t mask = 0u;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0) mask |= (1u << static_cast<unsigned>(card_def(cid).cost));
      }
      return popcount32(mask);
    }
    case ConditionKind::kCondLockCards: {
      int cnt = 0;
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).is_lock()) ++cnt;
      }
      return cnt;
    }
  }
  return 0;
}

ScoreBreakdown CastleComboState::compute_score_breakdown(int player) const {
  if (player < 0 || player >= num_players_) {
    throw std::out_of_range("CastleComboState::compute_score_breakdown: bad player");
  }
  std::array<int, kGridCells> eff_purse{};
  int total_keys = 0;
  int leftover = 0;
  project_endgame_player(*this, player, eff_purse, total_keys, leftover);
  int total_stored = 0;
  for (int g : eff_purse) total_stored += g;

  ScoreBreakdown bd{};
  bd[static_cast<std::size_t>(ScoreCategory::kCatKeys)] += total_keys;
  for (int cell = 0; cell < kGridCells; ++cell) {
    const int cid = face_up_card(player, cell);
    if (cid < 0) continue;
    const CardDef& def = card_def(cid);
    const ScoringRule& sr = def.scoring_rule;
    int vp = 0;
    switch (sr.type) {
      case ScoringType::kScorePurse:
        vp = def.purse_vp_per_gold * eff_purse[static_cast<std::size_t>(cell)];
        break;
      case ScoringType::kScorePer:
        vp = sr.points * eval_condition(*this, player, cell, sr.cond, total_keys, total_stored);
        break;
      case ScoringType::kScoreIfPresent:
        vp = eval_condition(*this, player, cell, sr.cond, total_keys, total_stored) > 0
                 ? static_cast<int>(sr.points) : 0;
        break;
      case ScoringType::kScoreIfMissing:
        vp = eval_condition(*this, player, cell, sr.cond, total_keys, total_stored) == 0
                 ? static_cast<int>(sr.points) : 0;
        break;
      case ScoringType::kScorePosition:
        vp = ((sr.pos_mask >> static_cast<unsigned>(cell)) & 1u) != 0u
                 ? static_cast<int>(sr.points) : 0;
        break;
      case ScoringType::kScoreSumPrintedCosts: {
        int sum_cost = 0;
        for (int oc = 0; oc < kGridCells; ++oc) {
          if (!in_area(cell, oc, sr.area)) continue;
          const int ocid = face_up_card(player, oc);
          if (ocid >= 0) sum_cost += card_def(ocid).cost;
        }
        vp = sr.points * sum_cost;
        break;
      }
    }
    bd[static_cast<std::size_t>(def.score_cat)] += vp;
  }
  return bd;
}
std::array<int, kMaxPlayers> CastleComboState::compute_final_scores() const {
  std::array<int, kMaxPlayers> out{};
  for (int p = 0; p < num_players_; ++p) {
    const ScoreBreakdown bd = compute_score_breakdown(p);
    int sum = 0;
    for (int v : bd) sum += v;
    out[static_cast<std::size_t>(p)] = sum;
  }
  return out;
}

int compute_best_joint_pos_vp(
    const CastleComboState& st, int player,
    std::array<int, kGridCells>* per_cell_best,
    std::array<int, kGridCells>* per_cell_min_shifts) {
  if (per_cell_best != nullptr) per_cell_best->fill(0);
  if (per_cell_min_shifts != nullptr) per_cell_min_shifts->fill(0);
  if (player < 0 || player >= st.num_players()) return 0;

  const auto pu = static_cast<std::size_t>(player);
  const int rem_turns = std::max(0, kGridCells - static_cast<int>(st.tableau_count[pu]));
  const int gh = st.grid_h[pu];
  const int gw = st.grid_w[pu];
  const int max_sr = (gh > 0) ? std::max(0, kGridRows - gh) : 0;
  const int max_sc = (gw > 0) ? std::max(0, kGridCols - gw) : 0;

  int best_vp = -1;
  int best_shifts = 99;
  int best_sr = 0;
  int best_sc = 0;

  for (int sr = 0; sr <= max_sr; ++sr) {
    for (int sc = 0; sc <= max_sc; ++sc) {
      if (sr + sc > rem_turns) continue;
      int sum_vp = 0;
      for (int cell = 0; cell < kGridCells; ++cell) {
        const int cid = st.face_up_card(player, cell);
        if (cid < 0) continue;
        const ScoringRule& srule = card_def(cid).scoring_rule;
        if (srule.type != ScoringType::kScorePosition || srule.points <= 0) continue;
        const int nr = (cell / kGridCols) + sr;
        const int nc = (cell % kGridCols) + sc;
        if (nr < kGridRows && nc < kGridCols) {
          const int dst = nr * kGridCols + nc;
          if (((srule.pos_mask >> static_cast<unsigned>(dst)) & 1u) != 0u) {
            sum_vp += srule.points;
          }
        }
      }
      if (sum_vp > best_vp || (sum_vp == best_vp && (sr + sc) < best_shifts)) {
        best_vp = sum_vp;
        best_shifts = sr + sc;
        best_sr = sr;
        best_sc = sc;
      }
    }
  }

  if (best_vp < 0) return 0;

  if (per_cell_best != nullptr || per_cell_min_shifts != nullptr) {
    for (int cell = 0; cell < kGridCells; ++cell) {
      const int cid = st.face_up_card(player, cell);
      if (cid < 0) continue;
      const ScoringRule& srule = card_def(cid).scoring_rule;
      if (srule.type != ScoringType::kScorePosition || srule.points <= 0) continue;
      const auto cu = static_cast<std::size_t>(cell);
      const int r0 = cell / kGridCols;
      const int c0 = cell % kGridCols;
      const int nr = r0 + best_sr;
      const int nc = c0 + best_sc;
      const bool hits =
          (nr < kGridRows && nc < kGridCols &&
           ((srule.pos_mask >> static_cast<unsigned>(nr * kGridCols + nc)) & 1u) != 0u);
      if (per_cell_best != nullptr) {
        (*per_cell_best)[cu] = hits ? static_cast<int>(srule.points) : 0;
      }
      if (per_cell_min_shifts != nullptr) {
        if (!hits) {
          (*per_cell_min_shifts)[cu] = 4;
        } else {
          int msh = best_sr + best_sc;
          for (int tr = 0; tr <= best_sr; ++tr) {
            for (int tc = 0; tc <= best_sc; ++tc) {
              if (r0 + tr < kGridRows && c0 + tc < kGridCols &&
                  ((srule.pos_mask >>
                    static_cast<unsigned>((r0 + tr) * kGridCols + (c0 + tc))) &
                   1u) != 0u) {
                msh = std::min(msh, tr + tc);
              }
            }
          }
          (*per_cell_min_shifts)[cu] = msh;
        }
      }
    }
  }
  return best_vp;
}

namespace {

bool is_valid_adjacent_target(const CastleComboState& st, int player,
                              int src_cell, int dst_cell) {
  if (src_cell < 0 || src_cell >= kGridCells ||
      dst_cell < 0 || dst_cell >= kGridCells) {
    return false;
  }
  const int sr = src_cell / kGridCols;
  const int sc = src_cell % kGridCols;
  const int dr = dst_cell / kGridCols;
  const int dc = dst_cell % kGridCols;
  if (std::abs(sr - dr) + std::abs(sc - dc) != 1) return false;

  const int cid = st.face_up_card(player, dst_cell);
  if (cid < 0) return false;
  const CardDef& def = card_def(cid);
  if (def.ability_kind == AbilityKind::kDiscount) return false;
  for (int i = 0; i < def.num_effects; ++i) {
    if (def.immediate_effects[static_cast<std::size_t>(i)].type ==
        EffectType::kEffActivateAdjacent) {
      return false;
    }
  }
  return def.num_effects > 0;
}

const ImmediateEffect& find_card_effect(int cid, EffectType et) {
  const CardDef& def = card_def(cid);
  for (int i = 0; i < def.num_effects; ++i) {
    if (def.immediate_effects[static_cast<std::size_t>(i)].type == et) {
      return def.immediate_effects[static_cast<std::size_t>(i)];
    }
  }
  throw std::logic_error("castlecombo: expected effect not found on card " +
                         std::to_string(cid));
}

}  // namespace

bool CastleComboState::has_effective_lock_move(int player, int cell) const {
  if (!is_expansion() || player < 0 || player >= num_players_ ||
      cell < 0 || cell >= kGridCells) {
    return false;
  }
  const int cid = face_up_card(player, cell);
  if (cid < 0) return false;
  const CardDef& def = card_def(cid);
  if (!def.is_lock()) return false;
  if (grid_lock_key[static_cast<std::size_t>(player)][static_cast<std::size_t>(cell)] <= 0) {
    return false;
  }
  if (def.resolve_mode == ResolveMode::kResolveChooseOne) return true;

  for (int i = 0; i < def.num_effects; ++i) {
    const ImmediateEffect& ef = def.immediate_effects[static_cast<std::size_t>(i)];
    switch (ef.type) {
      case EffectType::kEffNone:
        break;
      case EffectType::kEffGain:
        if (ef.amount > 0 &&
            (ef.recipient != RecipientType::kRecipOpponents || num_players_ > 1)) {
          return true;
        }
        break;
      case EffectType::kEffGainPer:
        if (ef.amount * eval_condition(*this, player, cell, ef.cond) > 0) {
          return true;
        }
        break;
      case EffectType::kEffAddGoldToEachPurse:
      case EffectType::kEffFillTwoPurses:
        if (!collect_sorted_open_purses(*this, player).empty()) return true;
        break;
      case EffectType::kEffDiscardMarketCard:
      case EffectType::kEffRefreshMarketRow:
      case EffectType::kEffActivateAdjacent:
        // Matches GamePark LockHelper.hasEffectiveMoves: complex rules are always
        // unlockable (0-target ActivateAdjacent skips immediately after unlock).
        return true;
    }
  }
  return false;
}

bool CastleComboState::has_any_activatable_lock(int player) const {
  if (!is_expansion() || player < 0 || player >= num_players_) return false;
  for (int cell = 0; cell < kGridCells; ++cell) {
    if (has_effective_lock_move(player, cell)) return true;
  }
  return false;
}

std::vector<ActionId> CastleComboState::legal_actions() const {
  std::vector<ActionId> actions;
  if (terminal_ || phase == Phase::kPhaseGameOver) return actions;

  const int p = current_player_;
  const auto pu = static_cast<std::size_t>(p);

  switch (phase) {
    case Phase::kPhaseTurn: {
      const int r_len = river_len(messenger);
      std::array<bool, kNumPosSlots> legal_pos{};
      for (int pos = 0; pos < kNumPosSlots; ++pos) {
        legal_pos[static_cast<std::size_t>(pos)] = is_pos_slot_legal(p, pos);
      }
      for (int s = 0; s < r_len; ++s) {
        const int cid = river_card(messenger, s);
        if (gold[pu] >= discounted_cost(p, cid)) {
          for (int pos = 0; pos < kNumPosSlots; ++pos) {
            if (legal_pos[static_cast<std::size_t>(pos)]) {
              actions.push_back(kActRecruitFaceUpBase + s * kNumPosSlots + pos);
            }
          }
        }
      }
      for (int s = 0; s < r_len; ++s) {
        for (int pos = 0; pos < kNumPosSlots; ++pos) {
          if (legal_pos[static_cast<std::size_t>(pos)]) {
            actions.push_back(kActRecruitFaceDownBase + s * kNumPosSlots + pos);
          }
        }
      }
      if (key_spent_this_turn == 0 && keys[pu] >= 1) {
        if (river_len(opposite_deck(messenger)) > 0) {
          actions.push_back(kActMoveMessenger);
        }
        if (r_len > 0) {
          actions.push_back(kActRefreshRow);
        }
      }
      if (is_expansion() && lock_used_this_turn == 0) {
        for (int cell = 0; cell < kGridCells; ++cell) {
          if (has_effective_lock_move(p, cell)) {
            actions.push_back(kActUnlockBase + cell);
          }
        }
      }
      return actions;
    }
    case Phase::kPhaseChooseOption:
      actions.push_back(kActChooseOptionA);
      actions.push_back(kActChooseOptionB);
      return actions;
    case Phase::kPhaseDiscardFromRow: {
      const ImmediateEffect& ef =
          find_card_effect(active_source_card, EffectType::kEffDiscardMarketCard);
      const int r_len = river_len(ef.target_deck);
      for (int s = 0; s < r_len; ++s) {
        actions.push_back(kActDiscardFromRowBase + s);
      }
      return actions;
    }
    case Phase::kPhaseRefreshRowChoice:
      if (castle_river_len > 0) actions.push_back(kActRefreshCastle);
      if (village_river_len > 0) actions.push_back(kActRefreshVillage);
      return actions;
    case Phase::kPhaseActivateAdjacent:
      for (int cell = 0; cell < kGridCells; ++cell) {
        if (is_valid_adjacent_target(*this, p, active_cell, cell)) {
          actions.push_back(kActActivateAdjacentBase + cell);
        }
      }
      return actions;
    case Phase::kPhaseEndTurnLock:
      for (int cell = 0; cell < kGridCells; ++cell) {
        if (has_effective_lock_move(p, cell)) {
          actions.push_back(kActUnlockBase + cell);
        }
      }
      actions.push_back(kActPassEndLock);
      return actions;
    case Phase::kPhaseGameOver:
      return actions;
  }
  return actions;
}
namespace {

void grant_resource(CastleComboState& st, int actor, ResourceType res,
                    RecipientType recip, int total_amount) {
  if (total_amount <= 0 || res == ResourceType::kResNone) return;
  auto give = [&](int p) {
    const auto pu = static_cast<std::size_t>(p);
    if (res == ResourceType::kResGold) {
      st.gold[pu] += total_amount;
    } else if (res == ResourceType::kResKeys) {
      st.keys[pu] += total_amount;
    }
  };
  switch (recip) {
    case RecipientType::kRecipSelf:
      give(actor);
      break;
    case RecipientType::kRecipOpponents:
      for (int p = 0; p < st.num_players(); ++p) {
        if (p != actor) give(p);
      }
      break;
    case RecipientType::kRecipEveryone:
      for (int p = 0; p < st.num_players(); ++p) give(p);
      break;
  }
}

}  // namespace

int count_refresh_bonus_on_card(int cid, const ConditionSpec& cond) {
  if (cid < 0 || cid >= kNumTotalCards) return 0;
  const CardDef& def = card_def(cid);
  switch (cond.kind) {
    case ConditionKind::kCondShield:
      return def.count_shield(cond.shield);
    case ConditionKind::kCondDiscountCards:
      return def.is_discount() ? 1 : 0;
    case ConditionKind::kCondPurses:
      return def.is_purse() ? 1 : 0;
    default:
      return 0;
  }
}

namespace {

void execute_refresh_row(CastleComboState& st, int player, DeckType loc,
                         const ImmediateEffect& ef, std::mt19937_64* rng) {
  int bonus_keys = 0;
  if (ef.amount > 0 && ef.resource == ResourceType::kResKeys) {
    const int r_len = st.river_len(loc);
    for (int i = 0; i < r_len; ++i) {
      bonus_keys += ef.amount *
                    count_refresh_bonus_on_card(st.river_card(loc, i), ef.cond);
    }
  }
  st.discard_entire_river(loc);
  if (bonus_keys > 0) {
    st.keys[static_cast<std::size_t>(player)] += bonus_keys;
  }
  st.refill_river(loc, rng);
}

void finish_turn(CastleComboState& st) {
  st.key_spent_this_turn = 0;
  st.lock_used_this_turn = 0;
  st.active_source_card = kEmptyCard;
  st.active_cell = -1;
  st.bought_cell = -1;
  st.return_step = ReturnStep::kRetToTurn;

  st.current_player_ = (st.current_player_ + 1) % st.num_players();

  bool all_full = true;
  for (int p = 0; p < st.num_players(); ++p) {
    if (st.tableau_count[static_cast<std::size_t>(p)] < kGridCells) {
      all_full = false;
      break;
    }
  }
  if (!all_full) {
    st.phase = Phase::kPhaseTurn;
    return;
  }

  for (int p = 0; p < st.num_players(); ++p) {
    const auto pu = static_cast<std::size_t>(p);
    for (const OpenPurse& op : collect_sorted_open_purses(st, p)) {
      if (st.gold[pu] <= 0) break;
      const int add = std::min(op.room, st.gold[pu]);
      st.grid_purse_gold[pu][static_cast<std::size_t>(op.cell)] =
          static_cast<std::int8_t>(
              st.grid_purse_gold[pu][static_cast<std::size_t>(op.cell)] + add);
      st.gold[pu] -= add;
    }
    st.leftover_gold[pu] = st.gold[pu];
  }

  const auto scores = st.compute_final_scores();
  for (int p = 0; p < st.num_players(); ++p) {
    st.final_vp[static_cast<std::size_t>(p)] = scores[static_cast<std::size_t>(p)];
  }
  st.terminal_ = true;
  st.phase = Phase::kPhaseGameOver;
  const std::vector<int> fp = st.first_place();
  st.winner_ = (fp.size() == 1u) ? fp[0] : -1;
}

void resume_after_ability(CastleComboState& st, std::mt19937_64* rng) {
  const int p = st.current_player_;
  st.active_source_card = kEmptyCard;
  st.active_cell = -1;

  switch (st.return_step) {
    case ReturnStep::kRetToTurn:
      st.phase = Phase::kPhaseTurn;
      return;
    case ReturnStep::kRetToStep4: {
      if (st.bought_cell >= 0 && st.bought_cell < kGridCells) {
        const int bcid = st.face_up_card(p, st.bought_cell);
        if (bcid >= 0) {
          const CardDef& bdef = card_def(bcid);
          const DeckType other = opposite_deck(bdef.deck);
          if (bdef.moves_messenger && st.river_len(other) > 0) {
            st.messenger = other;
          }
        }
      }
      st.refill_river(DeckType::kCastle, rng);
      st.refill_river(DeckType::kVillage, rng);
      if (st.is_expansion() && st.lock_used_this_turn == 0 &&
          st.has_any_activatable_lock(p)) {
        st.phase = Phase::kPhaseEndTurnLock;
      } else {
        finish_turn(st);
      }
      return;
    }
    case ReturnStep::kRetToEndTurn:
      st.refill_river(DeckType::kCastle, rng);
      st.refill_river(DeckType::kVillage, rng);
      finish_turn(st);
      return;
  }
}
bool execute_single_effect(CastleComboState& st, int player, int src_cid,
                           int src_cell, const ImmediateEffect& ef,
                           std::mt19937_64* rng) {
  const auto pu = static_cast<std::size_t>(player);
  switch (ef.type) {
    case EffectType::kEffNone:
      return false;
    case EffectType::kEffGain:
      grant_resource(st, player, ef.resource, ef.recipient, ef.amount);
      return false;
    case EffectType::kEffGainPer: {
      const int cnt = eval_condition(st, player, src_cell, ef.cond);
      grant_resource(st, player, ef.resource, ef.recipient, ef.amount * cnt);
      return false;
    }
    case EffectType::kEffAddGoldToEachPurse:
      for (int c = 0; c < kGridCells; ++c) {
        const int cid = st.face_up_card(player, c);
        if (cid >= 0 && card_def(cid).is_purse()) {
          const int cap = card_def(cid).purse_capacity;
          const auto cu = static_cast<std::size_t>(c);
          st.grid_purse_gold[pu][cu] = static_cast<std::int8_t>(
              std::min<int>(cap, st.grid_purse_gold[pu][cu] + ef.amount));
        }
      }
      return false;
    case EffectType::kEffFillTwoPurses: {
      const auto open = collect_sorted_open_purses(st, player);
      const int lim = std::min<int>(2, static_cast<int>(open.size()));
      for (int i = 0; i < lim; ++i) {
        const int c = open[static_cast<std::size_t>(i)].cell;
        const int cid = st.face_up_card(player, c);
        st.grid_purse_gold[pu][static_cast<std::size_t>(c)] =
            card_def(cid).purse_capacity;
      }
      return false;
    }
    case EffectType::kEffDiscardMarketCard:
      if (st.river_len(ef.target_deck) == 0) return false;
      st.active_source_card = static_cast<std::int8_t>(src_cid);
      st.active_cell = static_cast<std::int8_t>(src_cell);
      st.phase = Phase::kPhaseDiscardFromRow;
      return true;
    case EffectType::kEffRefreshMarketRow: {
      const bool has_c = st.castle_river_len > 0;
      const bool has_v = st.village_river_len > 0;
      if (!has_c && !has_v) return false;
      if (has_c && !has_v) {
        execute_refresh_row(st, player, DeckType::kCastle, ef, rng);
        return false;
      }
      if (!has_c && has_v) {
        execute_refresh_row(st, player, DeckType::kVillage, ef, rng);
        return false;
      }
      st.active_source_card = static_cast<std::int8_t>(src_cid);
      st.active_cell = static_cast<std::int8_t>(src_cell);
      st.phase = Phase::kPhaseRefreshRowChoice;
      return true;
    }
    case EffectType::kEffActivateAdjacent: {
      bool any_adj = false;
      for (int c = 0; c < kGridCells; ++c) {
        if (is_valid_adjacent_target(st, player, src_cell, c)) {
          any_adj = true;
          break;
        }
      }
      if (!any_adj) return false;
      st.active_source_card = static_cast<std::int8_t>(src_cid);
      st.active_cell = static_cast<std::int8_t>(src_cell);
      st.phase = Phase::kPhaseActivateAdjacent;
      return true;
    }
  }
  return false;
}

void resolve_card_ability(CastleComboState& st, int player, int cid, int cell,
                          std::mt19937_64* rng) {
  const CardDef& def = card_def(cid);
  if (def.resolve_mode == ResolveMode::kResolveNone || def.num_effects <= 0) {
    resume_after_ability(st, rng);
    return;
  }
  if (def.resolve_mode == ResolveMode::kResolveChooseOne) {
    st.active_source_card = static_cast<std::int8_t>(cid);
    st.active_cell = static_cast<std::int8_t>(cell);
    st.phase = Phase::kPhaseChooseOption;
    return;
  }
  for (int i = 0; i < def.num_effects; ++i) {
    const ImmediateEffect& ef = def.immediate_effects[static_cast<std::size_t>(i)];
    if (execute_single_effect(st, player, cid, cell, ef, rng)) return;
  }
  resume_after_ability(st, rng);
}

void apply_action_impl(CastleComboState& st, ActionId action,
                       std::mt19937_64* rng) {
  if (st.is_terminal() || st.phase == Phase::kPhaseGameOver) {
    throw std::runtime_error("castlecombo::apply_action: game is terminal");
  }
  if (action < 0 || action >= kActionSpace) {
    throw std::invalid_argument("castlecombo::apply_action: action out of range: " +
                                std::to_string(action));
  }
  const auto leg = st.legal_actions();
  if (std::find(leg.begin(), leg.end(), action) == leg.end()) {
    throw std::invalid_argument(
        "castlecombo::apply_action: illegal action " + std::to_string(action) +
        " in phase " + phase_name(st.phase));
  }

  const int p = st.current_player_;
  const auto pu = static_cast<std::size_t>(p);

  switch (st.phase) {
    case Phase::kPhaseTurn: {
      if (action == kActMoveMessenger) {
        --st.keys[pu];
        st.key_spent_this_turn = 1;
        st.messenger = opposite_deck(st.messenger);
        return;
      }
      if (action == kActRefreshRow) {
        --st.keys[pu];
        st.key_spent_this_turn = 1;
        st.discard_entire_river(st.messenger);
        st.refill_river(st.messenger, rng);
        return;
      }
      if (action >= kActUnlockBase && action < kActUnlockBase + kActUnlockCount) {
        const int cell = action - kActUnlockBase;
        const int cid = st.face_up_card(p, cell);
        st.grid_lock_key[pu][static_cast<std::size_t>(cell)] = 0;
        st.lock_used_this_turn = 1;
        st.return_step = ReturnStep::kRetToTurn;
        resolve_card_ability(st, p, cid, cell, rng);
        return;
      }
      if (action >= kActRecruitFaceUpBase &&
          action < kActRecruitFaceUpBase + kActRecruitFaceUpCount) {
        const int rel = action - kActRecruitFaceUpBase;
        const int slot = rel / kNumPosSlots;
        const int pos = rel % kNumPosSlots;
        const int cid = st.river_card(st.messenger, slot);
        st.gold[pu] -= st.discounted_cost(p, cid);
        st.remove_river_slot(st.messenger, slot);
        const int placed_cell =
            st.place_card_on_grid(p, pos, cid, CellState::kCellFaceUp);
        st.bought_cell = static_cast<std::int8_t>(placed_cell);
        st.return_step = ReturnStep::kRetToStep4;
        const CardDef& def = card_def(cid);
        if (def.ability_kind == AbilityKind::kLock) {
          st.grid_lock_key[pu][static_cast<std::size_t>(placed_cell)] = 1;
          resume_after_ability(st, rng);
        } else if (def.ability_kind == AbilityKind::kImmediate) {
          resolve_card_ability(st, p, cid, placed_cell, rng);
        } else {
          resume_after_ability(st, rng);
        }
        return;
      }
      const int rel = action - kActRecruitFaceDownBase;
      const int slot = rel / kNumPosSlots;
      const int pos = rel % kNumPosSlots;
      const int cid = st.remove_river_slot(st.messenger, slot);
      const int placed_cell =
          st.place_card_on_grid(p, pos, cid, CellState::kCellFaceDown);
      st.bought_cell = static_cast<std::int8_t>(placed_cell);
      st.gold[pu] += kFaceDownGold;
      st.keys[pu] += kFaceDownKeys;
      st.return_step = ReturnStep::kRetToStep4;
      resume_after_ability(st, rng);
      return;
    }
    case Phase::kPhaseChooseOption: {
      const int opt = action - kActChooseOptionBase;
      const int src_cid = st.active_source_card;
      const int src_cell = st.active_cell;
      const ImmediateEffect& ef =
          card_def(src_cid).immediate_effects[static_cast<std::size_t>(opt)];
      if (!execute_single_effect(st, p, src_cid, src_cell, ef, rng)) {
        resume_after_ability(st, rng);
      }
      return;
    }
    case Phase::kPhaseDiscardFromRow: {
      const int slot = action - kActDiscardFromRowBase;
      const ImmediateEffect& ef =
          find_card_effect(st.active_source_card, EffectType::kEffDiscardMarketCard);
      const int disc_cid = st.remove_river_slot(ef.target_deck, slot);
      st.push_discard(ef.target_deck, disc_cid);
      grant_resource(st, p, ef.resource, RecipientType::kRecipSelf,
                     card_def(disc_cid).cost);
      resume_after_ability(st, rng);
      return;
    }
    case Phase::kPhaseRefreshRowChoice: {
      const DeckType loc =
          (action == kActRefreshCastle) ? DeckType::kCastle : DeckType::kVillage;
      const ImmediateEffect& ef =
          find_card_effect(st.active_source_card, EffectType::kEffRefreshMarketRow);
      execute_refresh_row(st, p, loc, ef, rng);
      resume_after_ability(st, rng);
      return;
    }
    case Phase::kPhaseActivateAdjacent: {
      const int target_cell = action - kActActivateAdjacentBase;
      const int target_cid = st.face_up_card(p, target_cell);
      resolve_card_ability(st, p, target_cid, target_cell, rng);
      return;
    }
    case Phase::kPhaseEndTurnLock: {
      if (action == kActPassEndLock) {
        finish_turn(st);
        return;
      }
      const int cell = action - kActUnlockBase;
      const int cid = st.face_up_card(p, cell);
      st.grid_lock_key[pu][static_cast<std::size_t>(cell)] = 0;
      st.lock_used_this_turn = 1;
      st.return_step = ReturnStep::kRetToEndTurn;
      resolve_card_ability(st, p, cid, cell, rng);
      return;
    }
    case Phase::kPhaseGameOver:
      throw std::runtime_error("castlecombo::apply_action: game is over");
  }
}

}  // namespace
void CastleComboState::apply_action(ActionId action, std::mt19937_64& rng) {
  apply_action_impl(*this, action, &rng);
}

void CastleComboState::apply_action(ActionId action) {
  const std::uint64_t subseed = board_ai::rng::derive_subseed(
      state_hash(), "castlecombo.apply_action",
      (static_cast<std::uint64_t>(step_count()) << 8) ^
          static_cast<std::uint64_t>(action));
  std::mt19937_64 step_rng;
  step_rng.seed(subseed);
  apply_action_impl(*this, action, &step_rng);
}

bool CastleComboRules::validate_action(const IGameState& state,
                                       ActionId action) const {
  const auto& st = checked_cast<CastleComboState>(state);
  const auto leg = st.legal_actions();
  return std::find(leg.begin(), leg.end(), action) != leg.end();
}

std::vector<ActionId> CastleComboRules::legal_actions(
    const IGameState& state) const {
  return checked_cast<CastleComboState>(state).legal_actions();
}

void CastleComboRules::apply_action(IGameState& state, ActionId action) const {
  checked_cast<CastleComboState>(state).apply_action(action);
}

void CastleComboRules::do_action_fast_impl(IGameState& state, ActionId action,
                                           std::mt19937_64& rng) const {
  checked_cast<CastleComboState>(state).apply_action(action, rng);
}

UndoToken CastleComboRules::do_action_deterministic_impl(
    IGameState& state, ActionId action) const {
  auto& st = checked_cast<CastleComboState>(state);
  st.push_undo();
  UndoToken tok{};
  tok.undo_depth = static_cast<std::uint32_t>(st.undo_stack.size());
  apply_action_impl(st, action, nullptr);
  return tok;
}

void CastleComboRules::undo_action_impl(IGameState& state,
                                        const UndoToken& /*token*/) const {
  checked_cast<CastleComboState>(state).pop_undo();
}

}  // namespace board_ai::castlecombo
