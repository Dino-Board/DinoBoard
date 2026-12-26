#include "forestshuffle_rule_heuristic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "../forestshuffle_rules.h"
#include "../forestshuffle_state.h"

namespace board_ai::forestshuffle {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

float effect_bonus_value(int sp, bool bonus_ok, int clearing_count) {
  float v = 0.0f;
  switch (sp) {
    case kSpBeech: case kSpBirch: case kSpPinusCembra: case kSpBeechMarten:
    case kSpCorvusCorax: case kSpGreatSpottedWoodpecker: case kSpLeontopodiumNivale:
    case kSpPondTurtle: case kSpTawnyOwl: case kSpTreeFerns:
      v += 3.5f; break;
    case kSpEurasianJay: case kSpCapraIbex: case kSpEuropeanBison: case kSpBarnOwl:
      v += 6.5f; break;
    case kSpBrownBear: v += static_cast<float>(clearing_count) * 1.1f; break;
    case kSpGnat: case kSpMosquito: v += 5.0f; break;
    case kSpGentiana: case kSpGreatGreenBushCricket: case kSpTetraoUrogallus:
    case kSpVacciniummyrtillus:
      v += 5.0f; break;
    case kSpGypaetusBarbatus: case kSpEurasianMagpie: case kSpEuropeanWildcat: case kSpBeehive:
      v += static_cast<float>(std::min(clearing_count, 3)) * 2.0f; break;
    case kSpEuropeanWaterVole: v += 4.0f; break;
    case kSpWildBoarFemale: v += 2.0f; break;
    case kSpMole: v += 5.0f; break;
    case kSpRaccoon: v += 2.5f; break;
    case kSpRedFox: v += 5.0f; break;
    case kSpWolf: v += 6.0f; break;
    case kSpChanterelle: case kSpFlyAgaric: case kSpParasolMushroom:
    case kSpPennyBun: case kSpCraterellusCornucopiodes:
      v += 8.0f; break;
    case kSpBlackthorn: case kSpCommonHazel: case kSpSambucus:
      v += 6.0f; break;
    case kSpUrtica: v += 3.0f; break;
    default: break;
  }
  if (bonus_ok) {
    switch (sp) {
      case kSpDouglasFir: case kSpOak: case kSpWolf: case kSpBrownBear:
      case kSpCommonNightingale: case kSpEuropeanPolecat: case kSpEuropeanWaterVole:
        v += 8.0f; break;
      case kSpSilverFir: case kSpEuropeanBadger: case kSpFireSalamander:
      case kSpRedDeer: case kSpStagBeetle: case kSpLarixDecidua:
      case kSpBlackthorn: case kSpCommonHazel: case kSpSambucus:
      case kSpWildBoarFemale:
        v += 6.5f; break;
      case kSpIchthyosauraAlpestris: v += 9.5f; break;
      case kSpFallowDeer: case kSpTawnyOwl: v += 6.0f; break;
      case kSpHedgehog: case kSpRoeDeer: case kSpPinusCembra: case kSpLeontopodiumNivale:
        v += 3.5f; break;
      case kSpEurasianMagpie: case kSpMosquito:
        v += static_cast<float>(std::min(clearing_count, 3)) * 2.0f; break;
      default: break;
    }
  }
  return v;
}

// O(1) marginal VP estimator using precomputed PlayerSummary (100x faster than cloning state!).
float fast_marginal_vp(const ForestShuffleData& d, int p,
                       const PlayerSummary& me, const PlayerSummary& opp,
                       int sp, int sym, int parent_tsp = -1, bool parent_has_bat = false,
                       int parent_attached = 0) {
  float v = 0.0f;
  switch (sp) {
    case kSpBeech: {
      const int n = me.eff_tree_species[at(kSpBeech)];
      v = (n == 3) ? 20.0f : (n >= 4 ? 5.0f : 3.0f);
      break;
    }
    case kSpBirch: v = 1.0f; break;
    case kSpDouglasFir: v = 5.0f; break;
    case kSpHorseChestnut: {
      const int eff = me.eff_tree_species[at(kSpHorseChestnut)];
      if (eff >= 7) {
        v = 0.0f;
      } else {
        const int old_pts = (me.species_counts[at(kSpHorseChestnut)] > 0) ? (eff * eff) : 0;
        const int n = eff + 1;
        v = static_cast<float>(n * n - old_pts);
      }
      break;
    }
    case kSpLinden:
      v = (me.eff_tree_species[at(kSpLinden)] + 1 >= opp.eff_tree_species[at(kSpLinden)]) ? 4.0f : 1.0f;
      break;
    case kSpOak: v = (me.distinct_real_trees >= 7) ? 10.0f : 3.0f; break;
    case kSpSilverFir: v = 4.0f; break;
    case kSpSycamore: v = static_cast<float>(me.tag_counts[at(kTagIdxTree)] + 1 + me.species_counts[at(kSpSycamore)]); break;
    case kSpLarixDecidua: v = 3.0f; break;
    case kSpPinusCembra: v = static_cast<float>(me.tag_counts[at(kTagIdxMountain)] + 1); break;
    case kSpCamberwellBeauty: case kSpLargeTortoiseshell: case kSpPeacockButterfly:
    case kSpPurpleEmperor: case kSpSilverWashedFritillary:
    case kSpParnassiusPhoebus: case kSpMapButterfly: {
      const bool is_new = (me.species_counts[at(sp)] == 0);
      v = is_new ? (3.0f + 4.0f * static_cast<float>(me.distinct_butterflies)) : 3.0f;
      v += 3.0f * static_cast<float>(me.species_counts[at(kSpGentiana)]) +
           2.0f * static_cast<float>(me.species_counts[at(kSpHedgehog)] + me.species_counts[at(kSpUrtica)]);
      break;
    }
    case kSpBullfinch: v = 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxInsect)]); break;
    case kSpChaffinch: v = (parent_tsp == kSpBeech || (parent_tsp < 0 && me.eff_tree_species[at(kSpBeech)] > 0)) ? 5.0f : 0.0f; break;
    case kSpCommonNightingale: v = (is_shrub_species(parent_tsp) || (parent_tsp < 0 && me.shrub_total > 0)) ? 5.0f : 0.0f; break;
    case kSpCorvusCorax: v = 5.0f; break;
    case kSpEurasianJay: case kSpEurasianMagpie: v = 3.0f; break;
    case kSpGoshawk: v = 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxBird)] + 1); break;
    case kSpGreatSpottedWoodpecker: v = (me.effective_trees >= opp.effective_trees) ? 10.0f : 1.0f; break;
    case kSpGypaetusBarbatus: v = static_cast<float>(d.cave_count[at(p)] + 2); break;
    case kSpAquilaChrysaetos: v = static_cast<float>(me.tag_counts[at(kTagIdxAmphibian)] + me.tag_counts[at(kTagIdxPaw)]); break;
    case kSpBarnOwl: v = 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxBat)]); break;
    case kSpRedSquirrel: v = (parent_tsp == kSpOak || (parent_tsp < 0 && me.eff_tree_species[at(kSpOak)] > 0)) ? 5.0f : 0.0f; break;
    case kSpTawnyOwl: case kSpPondTurtle: v = 5.0f; break;
    case kSpBlackberries: v = 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxPlant)] + 1); break;
    case kSpCommonToad: v = 2.5f; break;
    case kSpDigitalis: v = static_cast<float>(std::min(5, me.distinct_plants + 1) * 3); break;
    case kSpFireSalamander: v = (me.species_counts[at(kSpFireSalamander)] < 3) ? 9.0f : 0.0f; break;
    case kSpFireflies: v = (me.species_counts[at(kSpFireflies)] < 4) ? 6.0f : 0.0f; break;
    case kSpGentiana: v = 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxButterfly)]); break;
    case kSpHedgehog: case kSpUrtica: v = 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxButterfly)]); break;
    case kSpIchthyosauraAlpestris: v = 2.0f * static_cast<float>(me.tag_counts[at(kTagIdxInsect)]); break;
    case kSpLeontopodiumNivale: v = 3.0f; break;
    case kSpMoss: v = (me.effective_trees >= 9) ? 10.0f : 1.5f; break;
    case kSpStagBeetle: v = static_cast<float>(me.tag_counts[at(kTagIdxPaw)]); break;
    case kSpTreeFerns: v = 6.0f * static_cast<float>(me.tag_counts[at(kTagIdxAmphibian)]); break;
    case kSpTreeFrog: v = 5.0f * static_cast<float>(me.species_counts[at(kSpGnat)]); break;
    case kSpVacciniummyrtillus: v = 2.0f * static_cast<float>(me.distinct_birds); break;
    case kSpWildStrawberries: v = (me.distinct_real_trees >= 7) ? 10.0f : 1.5f; break;
    case kSpWoodAnt: v = 2.0f * static_cast<float>(me.bottom_on_real_trees + 1); break;
    case kSpBarbastelleBat: case kSpBechstein: case kSpBrownLongEaredBat:
    case kSpGreaterHorseshoeBat: case kSpHypsugoSavii: case kSpCommonPipistrelle:
      v = (me.distinct_bats >= 2) ? 7.0f : 3.0f;
      v += 3.0f * static_cast<float>(me.species_counts[at(kSpBarnOwl)]);
      break;
    case kSpBeechMarten: v = 5.0f * static_cast<float>(me.full_4side_real_trees); break;
    case kSpBeehive: case kSpTetraoUrogallus: v = static_cast<float>(me.tag_counts[at(kTagIdxPlant)]); break;
    case kSpCapraIbex: v = 10.0f; break;
    case kSpEuropeanBadger: v = 2.0f; break;
    case kSpEuropeanBison: v = 2.0f * static_cast<float>(me.tree_sym_counts[at(kSymOak)] + me.tree_sym_counts[at(kSymBeech)]); break;
    case kSpEuropeanFatDormouse:
      v = ((parent_tsp >= 0 && is_real_tree_species(parent_tsp) && parent_has_bat) ||
           (parent_tsp < 0 && me.tag_counts[at(kTagIdxBat)] > 0)) ? 15.0f : 1.0f;
      break;
    case kSpEuropeanHare: case kSpLepusTimidus:
      v = static_cast<float>(2 * me.hares_total + 1 + 2 * me.species_counts[at(kSpRedFox)]);
      break;
    case kSpEuropeanPolecat:
      v = (parent_tsp >= 0 ? (parent_attached == 0 ? 10.0f : 0.0f) : 8.0f);
      break;
    case kSpEuropeanWildcat: v = static_cast<float>(me.tag_counts[at(kTagIdxWoodland)] + 1); break;
    case kSpFallowDeer: v = 3.0f * static_cast<float>(me.tag_counts[at(kTagIdxCloven)] + 1); break;
    case kSpGnat: case kSpMosquito: v = static_cast<float>(me.tag_counts[at(kTagIdxBat)]); break;
    case kSpGreatGreenBushCricket: v = static_cast<float>(me.tag_counts[at(kTagIdxInsect)] + 1); break;
    case kSpLynx: v = (me.species_counts[at(kSpRoeDeer)] > 0) ? 10.0f : 1.5f; break;
    case kSpMarmotaMarmota: v = 3.0f * static_cast<float>(me.distinct_plants); break;
    case kSpRedDeer: v = static_cast<float>(me.tag_counts[at(kTagIdxTree)] + me.tag_counts[at(kTagIdxPlant)]); break;
    case kSpRedFox: v = 2.0f * static_cast<float>(me.hares_total); break;
    case kSpRoeDeer: case kSpRupicapraRupicapra:
      v = (sym >= 0 && sym < kNumTreeSyms) ? 3.0f * static_cast<float>(me.tree_sym_counts[at(sym)] + 1) : 3.0f;
      break;
    case kSpSqueaker: case kSpSqueakerEdge:
      v = 1.0f + 10.0f * static_cast<float>(me.species_counts[at(kSpWildBoarFemale)]);
      if (me.squeakers_total == 0) v += 10.0f * static_cast<float>(me.species_counts[at(kSpWildBoar)]);
      break;
    case kSpWildBoar: v = (me.squeakers_total > 0) ? 10.0f : 1.0f; break;
    case kSpWildBoarFemale: v = 10.0f * static_cast<float>(me.squeakers_total); break;
    case kSpWolf: v = 5.0f * static_cast<float>(me.tag_counts[at(kTagIdxDeer)]); break;
    case kSpVioletCarpenterBee: v = 4.0f; break;
    default: break;
  }

  // Synergistic bonus from already-played multipliers on table
  const std::uint16_t tm = kSpeciesSpecs[at(sp)].tags;
  if (tm & kTagDeer) v += 5.0f * static_cast<float>(me.species_counts[at(kSpWolf)]);
  if (tm & kTagCloven) v += 3.0f * static_cast<float>(me.species_counts[at(kSpFallowDeer)]);
  if (tm & kTagBird) v += 3.0f * static_cast<float>(me.species_counts[at(kSpGoshawk)]);
  if (tm & kTagPlant) v += 2.0f * static_cast<float>(me.species_counts[at(kSpBlackberries)]) +
                           static_cast<float>(me.species_counts[at(kSpRedDeer)] + me.species_counts[at(kSpBeehive)]);
  if (tm & kTagAmphibian) v += 6.0f * static_cast<float>(me.species_counts[at(kSpTreeFerns)]);
  if (tm & kTagInsect) v += 2.0f * static_cast<float>(me.species_counts[at(kSpBullfinch)] + me.species_counts[at(kSpIchthyosauraAlpestris)]);
  if (tm & kTagMountain) v += static_cast<float>(me.species_counts[at(kSpPinusCembra)]);
  if (tm & kTagWoodland) v += static_cast<float>(me.species_counts[at(kSpEuropeanWildcat)]);
  if (tm & kTagTree) v += static_cast<float>(me.species_counts[at(kSpSycamore)] + me.species_counts[at(kSpRedDeer)]);
  if (sym >= 0 && sym < kNumTreeSyms) {
    // Boost matching RoeDeer/Rupicapra/Bison tree symbols
    if (sym == kSymOak || sym == kSymBeech) v += 2.0f * static_cast<float>(me.species_counts[at(kSpEuropeanBison)]);
  }
  return v;
}

float card_keep_value(const ForestShuffleData& d, int p,
                      const PlayerSummary& me, const PlayerSummary& opp, int cid) {
  const int k = kPhysicalCards[at(cid)].kind;
  if (k < 0) return 0.0f;
  const auto& ks = kCardKindSpecs[at(k)];
  float best = 0.0f;
  const int nsides = (ks.type == kCardTree) ? 1 : 2;
  for (int side = 0; side < nsides; ++side) {
    const int sp = ks.species[side];
    const int sym = ks.tree_sym[side];
    const float mvp = fast_marginal_vp(d, p, me, opp, sp, sym);
    const float cost_pen = static_cast<float>(kSpeciesSpecs[at(sp)].cost) * 1.4f;
    const float v = mvp + effect_bonus_value(sp, false, d.clearing_count) * 0.5f - cost_pen;
    if (v > best) best = v;
  }
  return best;
}

}  // namespace

HeuristicResult ForestShuffleRuleHeuristic::pick(IGameState& masked_state,
                                                 const IBeliefTracker* /*tracker*/,
                                                 const IGameRules& rules,
                                                 std::uint64_t /*rng_seed*/) const {
  const auto& d = checked_cast<ForestShuffleState>(masked_state).data;
  const auto legal = rules.legal_actions(masked_state);
  HeuristicResult res;
  if (legal.empty()) return res;

  const int p = d.current_player;
  const auto me = summarize_player(d, p);
  const auto opp = summarize_player(d, 1 - p);
  const bool late_game = (d.winter_revealed >= 2) || (d.deck_size <= d.winter1_deck_idx());

  // Precompute hand symbol counts once for O(1) bonus availability checks!
  std::array<int, kNumTreeSyms> hand_sym_cnt{};
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(p)][at(c)] != 1) continue;
    for (int s = 0; s < kNumTreeSyms; ++s) {
      if (card_has_tree_sym(c, s)) hand_sym_cnt[at(s)]++;
    }
  }

  res.actions = legal;
  res.scores.reserve(legal.size());

  for (const ActionId a : legal) {
    float sc = 0.0f;

    if (d.phase == kPhasePay) {
      const int k = a - kActHandSide0Base;
      const int cid = find_lowest_hand_card_of_kind(d, p, k);
      const int target_sym = kCardKindSpecs[at(d.pending_card_kind)].tree_sym[d.pending_side];
      const bool match = (cid >= 0) && card_has_tree_sym(cid, target_sym);
      if (d.pending_bonus_ok == 1 && match) sc += 10.0f;
      if (cid >= 0) sc -= card_keep_value(d, p, me, opp, cid) * 0.6f;
    } else if (d.phase == kPhasePickTree) {
      const int t = a - kActPickTreeBase;
      const auto& ks = kCardKindSpecs[at(d.pending_card_kind)];
      const int sp = ks.species[d.pending_side];
      const int sym = ks.tree_sym[d.pending_side];
      const int tsp = d.tree_species[at(p)][at(t)];
      const int att = d.slot_top_count[at(p)][at(t)] + d.slot_bot_count[at(p)][at(t)] +
                      d.slot_left_count[at(p)][at(t)] + d.slot_right_count[at(p)][at(t)];
      bool has_bat = false;
      for (int i = 0; i < d.slot_left_count[at(p)][at(t)]; ++i) {
        if (species_has_tag(kCardKindSpecs[at(kPhysicalCards[at(d.slot_left_cards[at(p)][at(t)][at(i)])].kind)].species[0], kTagBat)) has_bat = true;
      }
      for (int i = 0; i < d.slot_right_count[at(p)][at(t)]; ++i) {
        if (species_has_tag(kCardKindSpecs[at(kPhysicalCards[at(d.slot_right_cards[at(p)][at(t)][at(i)])].kind)].species[1], kTagBat)) has_bat = true;
      }
      sc = fast_marginal_vp(d, p, me, opp, sp, sym, tsp, has_bat, att) * 1.5f;
      if (tsp == kSpSilverFir) sc += 3.0f;
      if (sp == kSpChaffinch && tsp == kSpBeech) sc += 6.0f;
      if (sp == kSpRedSquirrel && tsp == kSpOak) sc += 6.0f;
      if (sp == kSpCommonNightingale && is_shrub_species(tsp)) sc += 6.0f;
      if (sp == kSpEuropeanPolecat && att == 0) sc += 10.0f;
      if (sp == kSpCommonToad && d.slot_bot_count[at(p)][at(t)] == 1) sc += 7.0f;
      if (me.species_counts[at(kSpBeechMarten)] > 0 && is_real_tree_species(tsp)) {
        const int filled = (d.slot_top_count[at(p)][at(t)] > 0) + (d.slot_bot_count[at(p)][at(t)] > 0) +
                           (d.slot_left_count[at(p)][at(t)] > 0) + (d.slot_right_count[at(p)][at(t)] > 0);
        if (filled == 3) sc += 5.0f;
      }
    } else if (d.phase == kPhaseRaccoon) {
      if (a == kActDone) {
        sc = (d.pending_raccoon_placed > 0) ? 2.5f : 0.0f;
      } else {
        const int k = a - kActHandSide0Base;
        const int cid = find_lowest_hand_card_of_kind(d, p, k);
        const float kv = (cid >= 0) ? card_keep_value(d, p, me, opp, cid) : 5.0f;
        sc = 4.0f - kv * 0.7f;
      }
    } else if (d.phase == kPhaseTakeClearing) {
      if (a == kActDone) {
        sc = -4.0f;
      } else {
        const int k = a - kActClearingBase;
        const int cid = find_lowest_clearing_card_of_kind(d, k);
        sc = (d.pending_take_dest == 1) ? 4.0f : (3.0f + ((cid >= 0) ? card_keep_value(d, p, me, opp, cid) * 0.7f : 0.0f));
      }
    } else if (a == kActDone) {
      sc = (d.phase == kPhaseFreePlay || d.phase == kPhaseFreePlayAll) ? -6.0f : 1.5f;
    } else if (a == kActDrawDeck) {
      sc = (d.hand_count[at(p)] <= 4) ? 7.0f : (d.hand_count[at(p)] <= 7 ? 4.0f : 1.0f);
      if (late_game && d.scores[at(p)] > d.scores[at(1 - p)] + 8) sc += 2.5f;
    } else if (a >= kActClearingBase && a < kActClearingBase + kNumCardKinds) {
      const int k = a - kActClearingBase;
      const int cid = find_lowest_clearing_card_of_kind(d, k);
      const float kv = (cid >= 0) ? card_keep_value(d, p, me, opp, cid) : 0.0f;
      sc = kv * 0.85f + ((d.hand_count[at(p)] <= 5) ? 4.0f : 1.5f);
    } else if (a >= kActHandSaplingBase && a < kActHandSaplingBase + kNumCardKinds) {
      const int k = a - kActHandSaplingBase;
      const int cid = find_lowest_hand_card_of_kind(d, p, k);
      const float kv = (cid >= 0) ? card_keep_value(d, p, me, opp, cid) : 4.0f;
      const bool need_tree = (d.tree_count[at(p)] == 0) ||
                             (me.open_top + me.open_bot + me.open_left + me.open_right <= 2);
      sc = (need_tree ? 5.5f : 0.5f) - kv * 0.5f;
      if (d.phase == kPhaseFreePlayAll && d.pending_free_arg == kFreeArgSapling) sc += 4.0f;
    } else {
      const bool is_s1 = (a >= kActHandSide1Base && a < kActHandSide1Base + kNumCardKinds);
      const int k = is_s1 ? (a - kActHandSide1Base) : (a - kActHandSide0Base);
      const int side = is_s1 ? 1 : 0;
      const auto& ks = kCardKindSpecs[at(k)];
      const int sp = ks.species[side];
      const int sym = ks.tree_sym[side];
      const SlotPos slot = card_side_slot(ks.type, side);
      const bool is_free = (d.phase == kPhaseFreePlay || d.phase == kPhaseFreePlayAll);
      const int cost = is_free ? 0 : kSpeciesSpecs[at(sp)].cost;

      const int self_has = (sym >= 0 && sym < kNumTreeSyms && (ks.tree_sym[0] == sym || ks.tree_sym[1] == sym)) ? 1 : 0;
      const int match_cnt = (sym >= 0 && sym < kNumTreeSyms) ? (hand_sym_cnt[at(sym)] - self_has) : 0;
      const bool bonus_ok = (!is_free && cost > 0 && match_cnt >= cost);

      const float mvp = fast_marginal_vp(d, p, me, opp, sp, sym);
      const float eff = is_free ? 0.0f : effect_bonus_value(sp, bonus_ok, d.clearing_count);
      const float cost_pen = static_cast<float>(cost) * (late_game ? 1.5f : 2.2f);
      sc = mvp * 1.15f + eff - cost_pen + (is_free ? 6.0f : 0.0f);
      if (slot == kSlotTree && d.tree_count[at(p)] < 4) sc += 3.0f;
    }
    res.scores.push_back(static_cast<double>(sc));
  }

  return res;
}

}  // namespace board_ai::forestshuffle
