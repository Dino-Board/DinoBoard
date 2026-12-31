#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "forestshuffle_rules.h"

namespace board_ai::forestshuffle {

inline std::size_t r_at(int i) noexcept { return static_cast<std::size_t>(i); }

inline int v2_effect_draws(int sp, const PlayerSummary& me) noexcept {
  switch (sp) {
    case kSpBeech: case kSpBirch: case kSpPinusCembra: case kSpBeechMarten:
    case kSpCorvusCorax: case kSpGreatSpottedWoodpecker: case kSpLeontopodiumNivale:
    case kSpPondTurtle: case kSpTawnyOwl: case kSpTreeFerns:
      return 1;
    case kSpRedFox: return me.hares_total;
    case kSpWolf: return me.tag_counts[r_at(kTagIdxDeer)];
    default: return 0;
  }
}

inline int v2_bonus_draws(int sp) noexcept {
  switch (sp) {
    case kSpFallowDeer: case kSpTawnyOwl: return 2;
    case kSpBrownBear: case kSpHedgehog: case kSpRoeDeer:
    case kSpPinusCembra: case kSpLeontopodiumNivale: return 1;
    default: return 0;
  }
}

inline bool v2_effect_extra_turn(int sp, const PlayerSummary& me) noexcept {
  if (sp == kSpEurasianJay || sp == kSpCapraIbex || sp == kSpEuropeanBison) return true;
  if (sp == kSpBarnOwl) return me.tag_counts[r_at(kTagIdxBat)] > 0;
  return false;
}

inline bool v2_bonus_extra_turn(int sp) noexcept {
  return sp == kSpDouglasFir || sp == kSpOak || sp == kSpWolf || sp == kSpCommonNightingale ||
         sp == kSpEuropeanPolecat || sp == kSpEuropeanWaterVole || sp == kSpBrownBear;
}

inline int v2_species_free_args(int sp, bool bonus_ok, std::array<int, 2>* args) noexcept {
  int n = 0;
  auto add = [&](int a) { if (n < 2) (*args)[r_at(n++)] = a; };
  switch (sp) {
    case kSpGnat: case kSpMosquito: add(kTagIdxBat); break;
    case kSpEuropeanWaterVole: add(kFreeArgSapling); break;
    case kSpGentiana: add(kTagIdxButterfly); break;
    case kSpGreatGreenBushCricket: add(kTagIdxBird); break;
    case kSpTetraoUrogallus: add(kTagIdxPlant); break;
    case kSpVacciniummyrtillus: add(kTagIdxAmphibian); break;
    default: break;
  }
  if (bonus_ok && species_has_tree_bonus(sp)) {
    switch (sp) {
      case kSpSilverFir: case kSpEuropeanBadger: case kSpFireSalamander: add(kTagIdxPaw); break;
      case kSpLarixDecidua: add(kTagIdxMountain); break;
      case kSpBlackthorn: add(kTagIdxButterfly); break;
      case kSpCommonHazel: add(kTagIdxBat); break;
      case kSpSambucus: add(kTagIdxPlant); break;
      case kSpRedDeer: add(kTagIdxDeer); break;
      case kSpStagBeetle: add(kTagIdxBird); break;
      case kSpWildBoarFemale: add(kFreeArgSqueaker); break;
      case kSpIchthyosauraAlpestris: add(kTagIdxMountain); add(kTagIdxInsect); break;
      default: break;
    }
  }
  return n;
}

inline bool v2_matches_free_arg(int sp, int free_arg) noexcept {
  if (free_arg < 0) return false;
  if (free_arg == kFreeArgSapling) return true;
  if (free_arg == kFreeArgSqueaker) return is_squeaker_species(sp);
  if (free_arg < kNumTags) return species_has_tag(sp, static_cast<std::uint16_t>(1u << free_arg));
  return false;
}

inline bool v2_kind_vole_allowed(const ForestShuffleData& d, int persp, int kind) noexcept {
  if (persp < 0 || persp >= kNumPlayers || kind < 0 || kind >= kNumCardKinds) return false;
  for (int cid = 0; cid < kNumCards; ++cid) {
    if (d.hand_cards[r_at(persp)][r_at(cid)] == 1 &&
        kPhysicalCards[r_at(cid)].kind == kind &&
        d.vole_allowed[r_at(persp)][r_at(cid)] != 0) {
      return true;
    }
  }
  return false;
}

inline int estimate_round_deck_burn(const ForestShuffleData& d) noexcept {
  int burn = 3;
  for (int pl = 0; pl < kNumPlayers; ++pl) {
    int passive_engines = 0;
    const int tc = std::min<int>(kMaxTreesPerPlayer, d.tree_count[r_at(pl)]);
    for (int t = 0; t < tc; ++t) {
      const int tsp = d.tree_species[r_at(pl)][r_at(t)];
      if (is_shrub_species(tsp)) passive_engines++;
      const int bc = std::min<int>(kMaxToadsPerSlot, d.slot_bot_count[r_at(pl)][r_at(t)]);
      for (int i = 0; i < bc; ++i) {
        const int cid = d.slot_bot_cards[r_at(pl)][r_at(t)][r_at(i)];
        if (cid < 0 || cid >= kNumCards) continue;
        const int k = kPhysicalCards[r_at(cid)].kind;
        if (k < 0 || k >= kNumCardKinds) continue;
        if (is_mushroom_species(kCardKindSpecs[r_at(k)].species[1])) passive_engines++;
      }
    }
    if (passive_engines >= 1) burn += 1;
    if (passive_engines >= 2) burn += 1;
    if (passive_engines >= 4) burn += 1;
  }
  return std::clamp(burn, 3, 9);
}

struct TurnBudget {
  int cur_plays = 0, future_plays = 0, rem_turns = 0, safe_deck_draws_left = 0, pending_play_agains = 0;
  bool mole_active = false;
};

inline TurnBudget compute_turn_budget(const ForestShuffleData& d, int p) noexcept {
  TurnBudget tb{};
  const int w1_idx = d.winter1_deck_idx();
  int q_pa = 0;
  bool q_mole = false;
  for (int i = 0; i < d.pending_q_len; ++i) {
    if (d.pending_q_type[r_at(i)] == kPendPlayAgain) q_pa++;
    if (d.pending_q_type[r_at(i)] == kPendMole) q_mole = true;
  }
  const int active_round_burn = estimate_round_deck_burn(d);
  const int eff_ds = std::min<int>(d.deck_size, w1_idx + 1);
  if (d.terminal || d.winter_revealed >= 3) {
    tb.future_plays = 0;
    tb.safe_deck_draws_left = 0;
  } else if (d.winter_revealed == 2) {
    tb.future_plays = (eff_ds <= 0) ? 0
                      : ((eff_ds == 1) ? ((d.current_player == p) ? 0 : ((d.clearing_count > 0 && q_pa == 0) ? 1 : 0))
                                       : std::min<int>(kHandLimit, (eff_ds + active_round_burn - 2) / active_round_burn));
    tb.safe_deck_draws_left = (d.deck_size <= 2) ? 0 : std::max(0, (eff_ds - 1) / active_round_burn);
  } else {
    const int top_safe = std::max(0, static_cast<int>(d.deck_size) - (w1_idx + 1));
    const int wz = std::min<int>(d.deck_size, w1_idx + 1);
    const int rem_w = 3 - static_cast<int>(d.winter_revealed);
    const int exp_nw = top_safe + ((wz > rem_w) ? ((wz - rem_w) * rem_w) / (rem_w + 1) : 0);
    tb.future_plays = std::clamp((exp_nw + active_round_burn - 1) / active_round_burn, 1, kHandLimit);
    tb.safe_deck_draws_left = std::min<int>(kHandLimit, top_safe + std::max(0, wz - rem_w) / active_round_burn);
  }
  if (!d.terminal && d.winter_revealed < 3 && d.current_player == p) {
    tb.mole_active = (d.phase == kPhaseMole || d.pending_play_mode == kPlayMole || q_mole);
    tb.pending_play_agains = tb.mole_active ? kHandLimit : q_pa;
    const int base = tb.mole_active ? kHandLimit : ((d.phase == kPhaseMain) ? 1 : 0);
    tb.cur_plays = std::min<int>(kHandLimit, base + tb.pending_play_agains);
  }
  tb.rem_turns = std::min<int>(kHandLimit, tb.cur_plays + tb.future_plays);
  return tb;
}

struct VirtualForest {
  struct VTree {
    int tsp = kSpTreeSapling, tc = 0, bc = 0, lc = 0, rc = 0;
    bool top_non_bfly = false, bot_urtica = false, bot_all_toads = true;
    bool left_all_hares = true, right_all_hares = true;
    bool has_bat = false, has_dormouse = false, has_polecat = false, modified = false;
  };
  PlayerSummary s{};
  int tree_count = 0;
  std::array<VTree, kMaxTreesPerPlayer> trees{};

  void init(const ForestShuffleData& d, int p, const PlayerSummary& base_s) noexcept {
    s = base_s;
    tree_count = std::min<int>(kMaxTreesPerPlayer, d.tree_count[r_at(p)]);
    for (int t = 0; t < tree_count; ++t) {
      auto& vt = trees[r_at(t)] = VTree{};
      vt.tsp = d.tree_species[r_at(p)][r_at(t)];
      vt.tc = d.slot_top_count[r_at(p)][r_at(t)];
      vt.bc = d.slot_bot_count[r_at(p)][r_at(t)];
      vt.lc = d.slot_left_count[r_at(p)][r_at(t)];
      vt.rc = d.slot_right_count[r_at(p)][r_at(t)];
      for (int i = 0; i < vt.tc; ++i) {
        const int sp = kCardKindSpecs[r_at(kPhysicalCards[r_at(d.slot_top_cards[r_at(p)][r_at(t)][r_at(i)])].kind)].species[0];
        if (!species_has_tag(sp, kTagButterfly)) vt.top_non_bfly = true;
      }
      for (int i = 0; i < vt.bc; ++i) {
        const int sp = kCardKindSpecs[r_at(kPhysicalCards[r_at(d.slot_bot_cards[r_at(p)][r_at(t)][r_at(i)])].kind)].species[1];
        if (sp == kSpUrtica) vt.bot_urtica = true;
        if (sp != kSpCommonToad) vt.bot_all_toads = false;
      }
      for (int i = 0; i < vt.lc; ++i) {
        const int sp = kCardKindSpecs[r_at(kPhysicalCards[r_at(d.slot_left_cards[r_at(p)][r_at(t)][r_at(i)])].kind)].species[0];
        if (sp != kSpEuropeanHare) vt.left_all_hares = false;
        if (species_has_tag(sp, kTagBat)) vt.has_bat = true;
        if (sp == kSpEuropeanFatDormouse) vt.has_dormouse = true;
        if (sp == kSpEuropeanPolecat) vt.has_polecat = true;
      }
      for (int i = 0; i < vt.rc; ++i) {
        const int sp = kCardKindSpecs[r_at(kPhysicalCards[r_at(d.slot_right_cards[r_at(p)][r_at(t)][r_at(i)])].kind)].species[1];
        if (sp != kSpEuropeanHare) vt.right_all_hares = false;
        if (species_has_tag(sp, kTagBat)) vt.has_bat = true;
        if (sp == kSpEuropeanFatDormouse) vt.has_dormouse = true;
        if (sp == kSpEuropeanPolecat) vt.has_polecat = true;
      }
    }
  }

  bool can_place(int t, int sp, SlotPos slot) const noexcept {
    if (t < 0 || t >= tree_count) return false;
    const auto& vt = trees[r_at(t)];
    if (slot == kSlotTop) return vt.tc == 0 || (species_has_tag(sp, kTagButterfly) && vt.bot_urtica && !vt.top_non_bfly && vt.tc < kMaxTopStack);
    if (slot == kSlotBottom) return vt.bc == 0 || (sp == kSpCommonToad && vt.bc == 1 && vt.bot_all_toads);
    if (slot == kSlotLeft) return vt.lc == 0 || (sp == kSpEuropeanHare && vt.lc < kMaxHaresPerSlot && vt.left_all_hares);
    if (slot == kSlotRight) return vt.rc == 0 || (sp == kSpEuropeanHare && vt.rc < kMaxHaresPerSlot && vt.right_all_hares);
    return false;
  }

  int find_best_tree(const ForestShuffleData& d, int p, const PlayerSummary& other_s,
                     int sp, int sym, SlotPos slot, float* out_vp = nullptr) const noexcept {
    int best_t = -1;
    float best_rank = -1e9f, best_vp = 0.0f;
    for (int t = 0; t < tree_count; ++t) {
      if (!can_place(t, sp, slot)) continue;
      const auto& vt = trees[r_at(t)];
      const int f_idx = (t < d.tree_count[r_at(p)] && !vt.modified) ? t : -1;
      const float vp = bidirectional_marginal_vp(d, p, s, other_s, sp, sym, f_idx, slot);
      const int att = vt.tc + vt.bc + vt.lc + vt.rc;
      float rank = vp + ((vt.has_polecat && att == 1) ? -0.05f : 0.0f) + ((sp == kSpEuropeanPolecat && att == 0) ? 0.05f : 0.0f);
      if ((sp == kSpChaffinch && vt.tsp == kSpBeech) || (sp == kSpRedSquirrel && vt.tsp == kSpOak) ||
          (sp == kSpCommonNightingale && is_shrub_species(vt.tsp))) rank += 0.05f;
      if (rank > best_rank) { best_rank = rank; best_vp = vp; best_t = t; }
    }
    if (out_vp) *out_vp = best_vp;
    return best_t;
  }

  void apply_play(int sp, int sym, SlotPos slot, int t) noexcept {
    if (sp < 0 || sp >= kNumSpecies) return;
    const bool new_sp = (s.species_counts[r_at(sp)] == 0);
    s.species_counts[r_at(sp)]++;
    const std::uint16_t tm = kSpeciesSpecs[r_at(sp)].tags;
    for (int tg = 0; tg < kNumTags; ++tg) if (tm & (1u << tg)) s.tag_counts[r_at(tg)]++;
    if (new_sp) {
      if (tm & kTagButterfly) s.distinct_butterflies++;
      if (tm & kTagBat) s.distinct_bats++;
      if (tm & kTagPlant) s.distinct_plants++;
      if (tm & kTagBird) s.distinct_birds++;
      if (sp < kNumRealTrees) { s.distinct_real_trees++; s.real_tree_mask |= static_cast<std::uint16_t>(1u << sp); }
    }
    if (sym >= 0 && sym < kNumTreeSyms && slot != kSlotSapling) s.tree_sym_counts[r_at(sym)]++;
    if (is_hare_species(sp)) s.hares_total++;
    if (is_squeaker_species(sp)) s.squeakers_total++;
    if (is_mushroom_species(sp)) { s.active_mushrooms++; s.active_draw_engines++; }
    if (is_shrub_species(sp)) s.active_draw_engines++;

    if (slot == kSlotTree || slot == kSlotSapling) {
      if (is_shrub_species(sp)) s.shrub_total++;
      else { s.tree_total++; s.effective_trees++; if (sp < kNumRealTrees) s.eff_tree_species[r_at(sp)]++; }
      if (tree_count < kMaxTreesPerPlayer) {
        auto& vt = trees[r_at(tree_count++)] = VTree{};
        vt.tsp = (slot == kSlotSapling) ? kSpTreeSapling : sp;
        vt.modified = true;
        s.empty_trees++;
        s.open_top++; s.open_bot++; s.open_left++; s.open_right++;
        s.safe_open_top++; s.safe_open_bot++; s.safe_open_left++; s.safe_open_right++;
        s.safe_open_tb += 2; s.safe_open_lr += 2;
      }
      return;
    }
    if (t < 0 || t >= tree_count) return;
    auto& vt = trees[r_at(t)];
    const bool real_tr = is_real_tree_species(vt.tsp);
    const int att_before = vt.tc + vt.bc + vt.lc + vt.rc;
    const bool full4_before = (real_tr && vt.tc > 0 && vt.bc > 0 && vt.lc > 0 && vt.rc > 0);
    const bool solo_pol_before = (vt.has_polecat && att_before == 1);
    vt.modified = true;
    if (att_before == 0) s.empty_trees = std::max(0, s.empty_trees - 1);
    if (solo_pol_before) s.polecat_solo_trees = std::max(0, s.polecat_solo_trees - 1);
    if (slot == kSlotTop) {
      if (vt.tc == 0) { s.open_top = std::max(0, s.open_top - 1); s.safe_open_top = std::max(0, s.safe_open_top - 1); s.safe_open_tb = std::max(0, s.safe_open_tb - 1); }
      vt.tc++;
      if (!species_has_tag(sp, kTagButterfly)) vt.top_non_bfly = true;
    } else if (slot == kSlotBottom) {
      if (vt.bc == 0) { s.open_bot = std::max(0, s.open_bot - 1); s.safe_open_bot = std::max(0, s.safe_open_bot - 1); s.safe_open_tb = std::max(0, s.safe_open_tb - 1); }
      vt.bc++;
      if (real_tr) s.bottom_on_real_trees++;
      if (sp == kSpUrtica) vt.bot_urtica = true;
      if (sp != kSpCommonToad) vt.bot_all_toads = false;
    } else if (slot == kSlotLeft) {
      if (vt.lc == 0) { s.open_left = std::max(0, s.open_left - 1); s.safe_open_left = std::max(0, s.safe_open_left - 1); s.safe_open_lr = std::max(0, s.safe_open_lr - 1); }
      vt.lc++;
      if (sp != kSpEuropeanHare) vt.left_all_hares = false;
    } else if (slot == kSlotRight) {
      if (vt.rc == 0) { s.open_right = std::max(0, s.open_right - 1); s.safe_open_right = std::max(0, s.safe_open_right - 1); s.safe_open_lr = std::max(0, s.safe_open_lr - 1); }
      vt.rc++;
      if (sp != kSpEuropeanHare) vt.right_all_hares = false;
    }
    if (slot == kSlotLeft || slot == kSlotRight) {
      if (tm & kTagBat) vt.has_bat = true;
      if (sp == kSpEuropeanFatDormouse) vt.has_dormouse = true;
      if (sp == kSpEuropeanPolecat) vt.has_polecat = true;
      if (sp == kSpVioletCarpenterBee && real_tr) { s.effective_trees++; if (vt.tsp < kNumRealTrees) s.eff_tree_species[r_at(vt.tsp)]++; }
    }
    if (vt.has_polecat && att_before == 0) s.polecat_solo_trees++;
    if (real_tr && !full4_before && vt.tc > 0 && vt.bc > 0 && vt.lc > 0 && vt.rc > 0) s.full_4side_real_trees++;
  }
};

inline bool is_clearing_wiped(const ForestShuffleData& d, bool queue_clearing_wipe) noexcept {
  if (queue_clearing_wipe) return true;
  const bool has_pending_card = (d.pending_card_id >= 0 && d.pending_card_kind >= 0 && d.pending_side >= 0);
  if (!has_pending_card) return false;
  const auto& pks = kCardKindSpecs[r_at(d.pending_card_kind)];
  const int psp = pks.species[d.pending_side];
  const bool pend_is_real_tree = (psp >= 0 && psp < kNumRealTrees);
  return psp == kSpBrownBear || psp == kSpWildBoarFemale ||
         (d.clearing_count + d.pending_pay_left + (pend_is_real_tree ? 1 : 0) >= kClearingLimit);
}

struct HandRealizabilityPlan {
  static constexpr int kMaxHandBuf = 32;

  std::array<std::array<bool, 2>, kNumCardKinds> allocated{};
  std::array<std::array<bool, 2>, kNumCardKinds> bonus_reach{};
  std::array<std::array<float, 2>, kNumCardKinds> side_vp{};
  std::array<std::array<int, 2>, kNumCardKinds> side_draws{};
  std::array<std::array<float, 2>, kNumCardKinds> side_extra_turn{};
  std::array<std::array<bool, 2>, kNumCardKinds> side_free_target{};
  std::array<std::array<bool, 2>, kNumCardKinds> side_new_species{};
  std::array<std::array<bool, 2>, kNumCardKinds> side_free_playable{};
  std::array<float, kNumCardKinds> kind_best_vp{};
  float total_allocated_vp = 0.0f;
  TurnBudget tb{};
  VirtualForest vf{};

  static HandRealizabilityPlan build(const ForestShuffleData& d, int p,
                                     const PlayerSummary& me, const PlayerSummary& opp) noexcept {
    HandRealizabilityPlan plan{};
    plan.tb = compute_turn_budget(d, p);
    plan.vf.init(d, p, me);

    std::array<int, kMaxHandBuf> hand_cids{};
    std::array<int, kMaxHandBuf> hand_kinds{};
    std::array<float, kMaxHandBuf> standalone_vp{};
    std::array<bool, kMaxHandBuf> consumed{};
    int n_hand = 0;

    for (int c = 0; c < kNumCards && n_hand < kMaxHandBuf; ++c) {
      if (d.hand_cards[r_at(p)][r_at(c)] != 1) continue;
      const int k = kPhysicalCards[r_at(c)].kind;
      if (k < 0) continue;
      hand_cids[r_at(n_hand)] = c;
      hand_kinds[r_at(n_hand)] = k;
      const auto& ks = kCardKindSpecs[r_at(k)];
      float sv = bidirectional_marginal_vp(d, p, me, opp, ks.species[0], ks.tree_sym[0],
                                           -1, card_side_slot(ks.type, 0));
      if (ks.type != kCardTree) {
        sv = std::max(sv, bidirectional_marginal_vp(d, p, me, opp, ks.species[1], ks.tree_sym[1],
                                                    -1, card_side_slot(ks.type, 1)));
      }
      standalone_vp[r_at(n_hand)] = std::max(0.0f, sv);
      n_hand++;
    }

    int rem_turns = plan.tb.rem_turns;
    int rem_safe_draws = plan.tb.safe_deck_draws_left;
    int virtual_safe_fodder = 0;
    bool mole_active = plan.tb.mole_active;
    if (d.current_player == p && (d.phase == kPhaseRaccoon || d.phase == kPhaseMole)) {
      const int pending_draws = std::max<int>(0, d.pending_raccoon_placed + d.pending_mole_draws);
      const int g_pending = std::min(pending_draws, rem_safe_draws);
      virtual_safe_fodder += g_pending;
      rem_safe_draws -= g_pending;
    }

    struct FreeVoucher {
      int arg = -1;
      bool unlimited = false;
      bool used = false;
    };
    std::array<FreeVoucher, 16> vouchers{};
    int n_vouchers = 0;
    auto add_voucher = [&](int arg, bool unlim) {
      if (arg >= 0 && n_vouchers < 16) vouchers[r_at(n_vouchers++)] = {arg, unlim, false};
    };
    if (d.current_player == p) {
      if (d.phase == kPhaseFreePlay) add_voucher(d.pending_free_arg, false);
      else if (d.phase == kPhaseFreePlayAll) add_voucher(d.pending_free_arg, true);
      for (int i = 0; i < d.pending_q_len; ++i) {
        const int qt = d.pending_q_type[r_at(i)];
        if (qt == kPendFreePlay) add_voucher(d.pending_q_arg[r_at(i)], false);
        else if (qt == kPendFreePlayAll) add_voucher(d.pending_q_arg[r_at(i)], true);
      }
    }

    const bool has_pending_card =
        (d.current_player == p && d.pending_card_id >= 0 && d.pending_card_kind >= 0 && d.pending_side >= 0);
    if (has_pending_card) {
      const auto& pks = kCardKindSpecs[r_at(d.pending_card_kind)];
      const int psp = pks.species[d.pending_side];
      const int psym = pks.tree_sym[d.pending_side];
      const SlotPos pslot = card_side_slot(pks.type, d.pending_side);
      if (pslot == kSlotTree) {
        plan.vf.apply_play(psp, psym, kSlotTree, -1);
      } else if (d.pending_tree_idx >= 0) {
        plan.vf.apply_play(psp, psym, pslot, d.pending_tree_idx);
      } else {
        const int bt = plan.vf.find_best_tree(d, p, opp, psp, psym, pslot);
        if (bt >= 0) plan.vf.apply_play(psp, psym, pslot, bt);
      }
      if (d.phase == kPhasePickTree || d.phase == kPhasePay) {
        const int pay_min_k = (d.phase == kPhasePay) ? static_cast<int>(d.pending_pay_min_kind) : 0;
        const bool pend_has_bonus = species_has_tree_bonus(psp);
        int to_reserve = std::min<int>(n_hand, std::max<int>(0, d.pending_pay_left));
        bool bonus_achieved = (pend_has_bonus && d.pending_bonus_ok == 1);
        if (to_reserve > 0) {
          int sym_elig = 0;
          if (bonus_achieved && psym >= 0 && psym < kNumTreeSyms) {
            for (int i = 0; i < n_hand; ++i) {
              if (!consumed[r_at(i)] && hand_kinds[r_at(i)] >= pay_min_k &&
                  card_has_tree_sym(hand_cids[r_at(i)], psym)) {
                sym_elig++;
              }
            }
          }
          const bool keep_sym = bonus_achieved && (sym_elig >= to_reserve);
          bonus_achieved = keep_sym;
          while (to_reserve > 0) {
            int pick = -1;
            float best_sv = 1e9f;
            for (int i = 0; i < n_hand; ++i) {
              if (consumed[r_at(i)]) continue;
              if (hand_kinds[r_at(i)] < pay_min_k) continue;
              if (keep_sym && !card_has_tree_sym(hand_cids[r_at(i)], psym)) continue;
              if (standalone_vp[r_at(i)] < best_sv) {
                best_sv = standalone_vp[r_at(i)];
                pick = i;
              }
            }
            if (pick < 0) break;
            consumed[r_at(pick)] = true;
            to_reserve--;
          }
        }
        if (!d.terminal && d.winter_revealed < 3) {
          if (v2_effect_extra_turn(psp, plan.vf.s) ||
              (bonus_achieved && v2_bonus_extra_turn(psp))) {
            rem_turns = std::min<int>(kHandLimit, rem_turns + 1);
          }
          if (psp == kSpMole) {
            mole_active = true;
            rem_turns = kHandLimit;
          }
          std::array<int, 2> pfargs{};
          const int pnf = v2_species_free_args(psp, bonus_achieved, &pfargs);
          const bool punlim = (psp == kSpGnat || psp == kSpMosquito || psp == kSpEuropeanWaterVole);
          for (int q = 0; q < pnf; ++q) add_voucher(pfargs[r_at(q)], punlim);
        }
      }
    }

    auto avail_count = [&]() noexcept -> int {
      int cnt = 0;
      for (int i = 0; i < n_hand; ++i) if (!consumed[r_at(i)]) cnt++;
      return cnt;
    };
    auto find_voucher = [&](int sp) noexcept -> int {
      for (int v = 0; v < n_vouchers; ++v) {
        if (!vouchers[r_at(v)].used && v2_matches_free_arg(sp, vouchers[r_at(v)].arg)) return v;
      }
      return -1;
    };
    auto count_avail_sym = [&](int sym, int excl) noexcept -> int {
      if (sym < 0 || sym >= kNumTreeSyms) return 0;
      int cnt = 0;
      for (int i = 0; i < n_hand; ++i) {
        if (i != excl && !consumed[r_at(i)] && card_has_tree_sym(hand_cids[r_at(i)], sym)) cnt++;
      }
      return cnt;
    };
    auto spend_fodder = [&](int excl, int need, int sym, bool prefer_sym) noexcept {
      if (prefer_sym && sym >= 0 && sym < kNumTreeSyms) {
        while (need > 0) {
          int pick = -1;
          float low_sv = 1e9f;
          for (int i = 0; i < n_hand; ++i) {
            if (i == excl || consumed[r_at(i)]) continue;
            if (!card_has_tree_sym(hand_cids[r_at(i)], sym)) continue;
            if (standalone_vp[r_at(i)] < low_sv) { low_sv = standalone_vp[r_at(i)]; pick = i; }
          }
          if (pick < 0) break;
          consumed[r_at(pick)] = true;
          need--;
        }
      }
      while (need > 0) {
        int pick = -1;
        float low_sv = 1e9f;
        for (int i = 0; i < n_hand; ++i) {
          if (i == excl || consumed[r_at(i)]) continue;
          if (standalone_vp[r_at(i)] < low_sv) { low_sv = standalone_vp[r_at(i)]; pick = i; }
        }
        if (pick < 0) break;
        consumed[r_at(pick)] = true;
        need--;
      }
      if (need > 0) {
        const int take_v = std::min(need, virtual_safe_fodder);
        virtual_safe_fodder -= take_v;
      }
    };

    for (int step = 0; step < n_hand; ++step) {
      const int avail = avail_count();
      if (avail <= 0) break;

      int best_i = -1, best_side = -1, best_t = -1, best_v = -1;
      int best_draws = 0, best_need = 0;
      bool best_free = false, best_bonus = false, best_new = false;
      float best_vp = 0.0f, best_eff = -1e9f, best_et_val = 0.0f;
      std::array<int, 2> best_fargs{};
      int best_nf = 0;

      for (int i = 0; i < n_hand; ++i) {
        if (consumed[r_at(i)]) continue;
        const int k = hand_kinds[r_at(i)];
        const auto& ks = kCardKindSpecs[r_at(k)];
        const int nsides = (ks.type == kCardTree) ? 1 : 2;

        for (int s = 0; s < nsides; ++s) {
          const int sp = ks.species[s];
          const int sym = ks.tree_sym[s];
          if (sp < 0) continue;
          const SlotPos slot = card_side_slot(ks.type, s);

          int tr_idx = -1;
          float vp = 0.0f;
          if (slot == kSlotTree) {
            if (plan.vf.tree_count >= kMaxTreesPerPlayer) continue;
            vp = bidirectional_marginal_vp(d, p, plan.vf.s, opp, sp, sym, -1, kSlotTree);
          } else {
            tr_idx = plan.vf.find_best_tree(d, p, opp, sp, sym, slot, &vp);
            if (tr_idx < 0) continue;
          }

          const int v_idx = find_voucher(sp);
          const bool used_free = (v_idx >= 0);
          const int cost = kSpeciesSpecs[r_at(sp)].cost;
          const int need = used_free ? 0 : cost;
          if (!used_free) {
            if (!mole_active && rem_turns <= 0) continue;
            if (avail - 1 + virtual_safe_fodder < need) continue;
          }

          const bool has_bonus = species_has_tree_bonus(sp);
          const bool can_bonus = (!used_free && has_bonus && cost > 0 && count_avail_sym(sym, i) >= cost);
          const bool on_real = (slot == kSlotTree) ? is_real_tree_species(sp)
                                                   : is_real_tree_species(plan.vf.trees[r_at(tr_idx)].tsp);
          const int draws = count_passive_engine_draws(plan.vf.s, sp, slot, sym, on_real) +
                            v2_effect_draws(sp, plan.vf.s) + (can_bonus ? v2_bonus_draws(sp) : 0);
          const bool eff_et = v2_effect_extra_turn(sp, plan.vf.s);
          const bool extra_t = eff_et || (can_bonus && v2_bonus_extra_turn(sp));
          std::array<int, 2> fargs{};
          const int nf = v2_species_free_args(sp, can_bonus, &fargs);
          const bool is_new = (plan.vf.s.species_counts[r_at(sp)] == 0);

          float tempo_w = (rem_turns > 1 ? 0.5f * static_cast<float>(std::min(draws, rem_safe_draws)) : 0.0f) +
                          (extra_t ? 1.5f : 0.0f) + (nf > 0 ? 1.5f : 0.0f);
          if (is_shrub_species(sp) && rem_turns > 2) tempo_w += 1.5f;
          if (sp == kSpMole && avail >= 4 && rem_turns >= 1) tempo_w += 1.0f;

          const float rank_val = vp + tempo_w;
          if (rank_val <= 0.0f && !(used_free && vp >= 0.0f)) continue;
          const float eff = ((rank_val > 0.0f) ? rank_val : 1e-3f) / static_cast<float>(1 + need);

          if (eff > best_eff + 1e-6f || (std::fabs(eff - best_eff) <= 1e-6f && vp > best_vp)) {
            best_i = i;
            best_side = s;
            best_t = tr_idx;
            best_v = v_idx;
            best_draws = draws;
            best_need = need;
            best_free = used_free;
            best_bonus = can_bonus;
            best_new = is_new;
            best_vp = vp;
            best_eff = eff;
            best_et_val = eff_et ? 1.0f : ((has_bonus && v2_bonus_extra_turn(sp) && !used_free) ? (can_bonus ? 1.0f : 0.3f) : 0.0f);
            best_fargs = fargs;
            best_nf = nf;
          }
        }
      }

      if (best_i < 0) break;

      const int k = hand_kinds[r_at(best_i)];
      const auto& ks = kCardKindSpecs[r_at(k)];
      const int sp = ks.species[best_side];
      const int sym = ks.tree_sym[best_side];
      const SlotPos slot = card_side_slot(ks.type, best_side);

      consumed[r_at(best_i)] = true;
      if (best_free) {
        if (!vouchers[r_at(best_v)].unlimited) vouchers[r_at(best_v)].used = true;
      } else {
        spend_fodder(best_i, best_need, sym, best_bonus);
        const bool extra_t = (best_et_val >= 0.99f);
        if (!mole_active && !extra_t && sp != kSpMole) rem_turns = std::max(0, rem_turns - 1);
        if (sp == kSpMole) { mole_active = true; rem_turns = kHandLimit; }
      }

      const bool unlim_fp = (sp == kSpGnat || sp == kSpMosquito || sp == kSpEuropeanWaterVole);
      for (int q = 0; q < best_nf; ++q) add_voucher(best_fargs[r_at(q)], unlim_fp);

      const int g_draws = std::min(best_draws, rem_safe_draws);
      virtual_safe_fodder += g_draws;
      rem_safe_draws -= g_draws;

      plan.vf.apply_play(sp, sym, slot, best_t);

      bool fp_target = false;
      for (int q = 0; q < best_nf && !fp_target; ++q) {
        const int fa = best_fargs[r_at(q)];
        if (fa == kFreeArgSapling) {
          if (plan.vf.tree_count < kMaxTreesPerPlayer && avail_count() > 0) fp_target = true;
        } else {
          for (int j = 0; j < n_hand && !fp_target; ++j) {
            if (consumed[r_at(j)]) continue;
            const auto& jks = kCardKindSpecs[r_at(hand_kinds[r_at(j)])];
            const int jns = (jks.type == kCardTree) ? 1 : 2;
            for (int js = 0; js < jns; ++js) {
              const int jsp = jks.species[js];
              if (!v2_matches_free_arg(jsp, fa)) continue;
              if (jks.type == kCardTree) {
                if (plan.vf.tree_count < kMaxTreesPerPlayer) { fp_target = true; break; }
              } else if (plan.vf.find_best_tree(d, p, opp, jsp, jks.tree_sym[js],
                                                card_side_slot(jks.type, js)) >= 0) {
                fp_target = true;
                break;
              }
            }
          }
        }
      }

      if (!plan.allocated[r_at(k)][r_at(best_side)]) {
        plan.allocated[r_at(k)][r_at(best_side)] = true;
        plan.bonus_reach[r_at(k)][r_at(best_side)] = best_bonus;
        plan.side_vp[r_at(k)][r_at(best_side)] = best_vp;
        plan.side_draws[r_at(k)][r_at(best_side)] = best_draws;
        plan.side_extra_turn[r_at(k)][r_at(best_side)] = best_et_val;
        plan.side_free_target[r_at(k)][r_at(best_side)] = fp_target;
        plan.side_new_species[r_at(k)][r_at(best_side)] = best_new;
        plan.side_free_playable[r_at(k)][r_at(best_side)] = best_free;
      }
      const float pos_vp = std::max(0.0f, best_vp);
      plan.total_allocated_vp += pos_vp;
      plan.kind_best_vp[r_at(k)] = std::max(plan.kind_best_vp[r_at(k)], pos_vp);
    }

    return plan;
  }
};

struct ClearingRealizabilityPlan {
  int k_clr_me = 0;
  int k_clr_opp = 0;
  bool opp_can_draft_and_play = false;
  std::array<bool, kNumCardKinds> me_allowed{};
  std::array<bool, kNumCardKinds> opp_allowed{};
  std::array<std::array<bool, 2>, kNumCardKinds> me_side_playable{};
  std::array<std::array<bool, 2>, kNumCardKinds> me_side_ok{};
  std::array<std::array<float, 2>, kNumCardKinds> me_side_vp{};
  std::array<float, kNumCardKinds> me_kind_vp{};
  std::array<float, kNumCardKinds> opp_kind_vp{};
  float my_top1_vp = 0.0f, my_top2_vp = 0.0f;
  float opp_top1_vp = 0.0f, opp_top2_vp = 0.0f;

  static ClearingRealizabilityPlan build(const ForestShuffleData& d, int me_p,
                                         const PlayerSummary& me, const PlayerSummary& op,
                                         const HandRealizabilityPlan& me_plan,
                                         const TurnBudget& opp_tb,
                                         bool effective_pending_clearing_wipe) noexcept {
    ClearingRealizabilityPlan cp{};
    const int opp = 1 - me_p;

    int matching_clr = 0;
    for (int c = 0; c < kNumCards; ++c) {
      if (d.clearing[r_at(c)] == 1 && card_matches_take_filter(c, d.pending_take_filter)) {
        matching_clr++;
      }
    }
    const bool in_take_clr = (d.phase == kPhaseTakeClearing);
    const int act_p = d.current_player;
    const int act_take_cap = (d.pending_take_left > 0)
                                 ? std::min<int>(d.pending_take_left, matching_clr)
                                 : matching_clr;
    const int act_will_take =
        in_take_clr
            ? ((d.pending_take_dest == 1)
                   ? act_take_cap
                   : std::min<int>(act_take_cap, std::max<int>(0, kHandLimit - d.hand_count[r_at(act_p)])))
            : 0;
    const bool clr_emptied_by_take =
        in_take_clr && (act_will_take >= d.clearing_count ||
                        (d.pending_take_dest == 1 && d.pending_take_left >= d.clearing_count));

    auto eff_hand_count = [&](int q) noexcept -> int {
      const int pending_draws =
          (d.current_player == q && (d.phase == kPhaseRaccoon || d.phase == kPhaseMole))
              ? std::max<int>(0, d.pending_raccoon_placed + d.pending_mole_draws)
              : 0;
      return static_cast<int>(d.hand_count[r_at(q)]) + pending_draws;
    };

    auto calc_k_clr = [&](int q, const TurnBudget& tb) noexcept -> int {
      if (d.terminal || d.winter_revealed >= 3) return 0;
      const int hc = eff_hand_count(q);
      if (in_take_clr && act_p == q) {
        if (d.pending_take_dest == 1) return std::max(0, act_take_cap);
        if (d.pending_take_dest != 0 || hc >= kHandLimit || tb.rem_turns < 1) return 0;
        return std::min({2, kHandLimit - hc, act_take_cap});
      }
      if (clr_emptied_by_take || effective_pending_clearing_wipe || hc >= kHandLimit) return 0;
      if (d.current_player == q && d.phase == kPhaseDrawSecond) return (tb.rem_turns >= 1) ? 1 : 0;
      return (tb.rem_turns >= 2) ? std::min(2, kHandLimit - hc) : 0;
    };

    cp.k_clr_me = calc_k_clr(me_p, me_plan.tb);
    cp.k_clr_opp = calc_k_clr(opp, opp_tb);
    cp.opp_can_draft_and_play = (opp_tb.rem_turns >= 2) && (eff_hand_count(opp) < kHandLimit);

    std::array<int, kNumCardKinds> first_cid{};
    first_cid.fill(-1);
    for (int c = 0; c < kNumCards; ++c) {
      if (d.clearing[r_at(c)] != 1) continue;
      const int k = kPhysicalCards[r_at(c)].kind;
      if (k >= 0 && first_cid[r_at(k)] < 0) first_cid[r_at(k)] = c;
    }

    struct RankItem {
      int k = -1;
      float val = 0.0f;
    };
    std::array<RankItem, kClearingLimit + 4> me_rank{}, opp_rank{};
    int n_me = 0, n_opp = 0;
    const bool me_cave_sweep = (in_take_clr && act_p == me_p && d.pending_take_dest == 1);
    const bool opp_cave_sweep = (in_take_clr && act_p == opp && d.pending_take_dest == 1);
    const bool opp_has_tree_room = (d.tree_count[r_at(opp)] < kMaxTreesPerPlayer);
    const bool opp_can_plant_tree =
        opp_has_tree_room && (d.hand_count[r_at(opp)] >= 2 || opp_tb.rem_turns >= 3);

    for (int k = 0; k < kNumCardKinds; ++k) {
      const int cid = first_cid[r_at(k)];
      if (cid < 0) continue;
      const auto& ks = kCardKindSpecs[r_at(k)];
      const int nsides = (ks.type == kCardTree) ? 1 : 2;

      if (cp.k_clr_me > 0) {
        const bool filt_ok = !(in_take_clr && act_p == me_p &&
                               !card_matches_take_filter(cid, d.pending_take_filter));
        if (filt_ok) {
          if (me_cave_sweep) {
            cp.me_side_playable[r_at(k)][0] = true;
            cp.me_side_vp[r_at(k)][0] = 1.0f;
            cp.me_kind_vp[r_at(k)] = 1.0f;
            if (n_me < static_cast<int>(me_rank.size())) {
              me_rank[r_at(n_me++)] = {k, 1.0f};
            }
          } else {
            float best_kv = 0.0f;
            bool any_slot = false;
            for (int s = 0; s < nsides; ++s) {
              const int sp = ks.species[s];
              const int sym = ks.tree_sym[s];
              const SlotPos slot = card_side_slot(ks.type, s);
              const bool has_slot = (ks.type == kCardTree)
                                        ? (me_plan.vf.tree_count < kMaxTreesPerPlayer)
                                        : (me_plan.vf.find_best_tree(d, me_p, op, sp, sym, slot) >= 0);
              const float vp = bidirectional_marginal_vp(d, me_p, me, op, sp, sym, -1, slot);
              cp.me_side_playable[r_at(k)][r_at(s)] = has_slot;
              cp.me_side_vp[r_at(k)][r_at(s)] = vp;
              if (has_slot) {
                any_slot = true;
                best_kv = std::max(best_kv, std::max(0.0f, vp));
              }
            }
            cp.me_kind_vp[r_at(k)] = best_kv;
            if (any_slot && n_me < static_cast<int>(me_rank.size())) {
              me_rank[r_at(n_me++)] = {k, best_kv};
            }
          }
        }
      }

      if (cp.k_clr_opp > 0) {
        const bool filt_ok = !(in_take_clr && act_p == opp &&
                               !card_matches_take_filter(cid, d.pending_take_filter));
        if (filt_ok) {
          if (opp_cave_sweep) {
            cp.opp_kind_vp[r_at(k)] = 1.0f;
            if (n_opp < static_cast<int>(opp_rank.size())) {
              opp_rank[r_at(n_opp++)] = {k, 1.0f};
            }
          } else {
            float best_ov = 0.0f;
            bool any_opp_slot = false;
            for (int s = 0; s < nsides; ++s) {
              const int sp = ks.species[s];
              const SlotPos slot = card_side_slot(ks.type, s);
              const bool has_slot = (ks.type == kCardTree)
                                        ? opp_has_tree_room
                                        : (has_eligible_tree(d, opp, sp, slot) || opp_can_plant_tree);
              if (!has_slot) continue;
              any_opp_slot = true;
              const float vp = bidirectional_marginal_vp(d, opp, op, me, sp, ks.tree_sym[s], -1, slot);
              best_ov = std::max(best_ov, std::max(0.0f, vp));
            }
            cp.opp_kind_vp[r_at(k)] = best_ov;
            if (any_opp_slot && n_opp < static_cast<int>(opp_rank.size())) {
              opp_rank[r_at(n_opp++)] = {k, best_ov};
            }
          }
        }
      }
    }

    auto desc_cmp = [](const RankItem& a, const RankItem& b) { return a.val > b.val; };
    std::sort(me_rank.begin(), me_rank.begin() + n_me, desc_cmp);
    std::sort(opp_rank.begin(), opp_rank.begin() + n_opp, desc_cmp);

    for (int i = 0; i < std::min(cp.k_clr_me, n_me); ++i) {
      const int mk = me_rank[r_at(i)].k;
      cp.me_allowed[r_at(mk)] = true;
      cp.me_side_ok[r_at(mk)][0] = cp.me_side_playable[r_at(mk)][0];
      cp.me_side_ok[r_at(mk)][1] = cp.me_side_playable[r_at(mk)][1];
      if (i == 0) cp.my_top1_vp = me_rank[0].val;
      else if (i == 1) cp.my_top2_vp = me_rank[1].val;
    }
    for (int i = 0; i < std::min(cp.k_clr_opp, n_opp); ++i) {
      cp.opp_allowed[r_at(opp_rank[r_at(i)].k)] = true;
      if (i == 0) cp.opp_top1_vp = opp_rank[0].val;
      else if (i == 1) cp.opp_top2_vp = opp_rank[1].val;
    }
    return cp;
  }
};

}  // namespace board_ai::forestshuffle
