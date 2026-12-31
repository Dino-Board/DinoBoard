#include "forestshuffle_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "forestshuffle_belief.h"
#include "forestshuffle_realizability.h"
#include "forestshuffle_rules.h"

namespace board_ai::forestshuffle {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline int primary_tag_index(std::uint16_t mask) {
  for (int i = 0; i < kNumTags; ++i) {
    if (mask & (1u << i)) return i;
  }
  return -1;
}

inline int secondary_tag_index(std::uint16_t mask, int skip) {
  for (int i = 0; i < kNumTags; ++i) {
    if (i != skip && (mask & (1u << i))) return i;
  }
  return -1;
}

inline float rel_tree_sym(int sym) {
  return (sym >= 0 && sym < kNumTreeSyms) ? static_cast<float>(1 + sym) : 0.0f;
}

inline float rel_tag(int tag_idx) {
  return (tag_idx >= 0 && tag_idx < kNumTags) ? static_cast<float>(1 + kNumTreeSyms + tag_idx) : 0.0f;
}

float fast_species_value(const PlayerSummary& me, const PlayerSummary& opp, const ForestShuffleData& d,
                         int p, int sp, int sym, int parent_tsp = -1) {
  switch (sp) {
    case kSpBeech: return me.eff_tree_species[at(kSpBeech)] >= 3 ? 8.0f : 2.5f;
    case kSpBirch: return 3.0f;
    case kSpDouglasFir: return 5.0f;
    case kSpHorseChestnut: {
      const int n = std::min(7, me.eff_tree_species[at(kSpHorseChestnut)] + 1);
      return static_cast<float>(n * n - (n - 1) * (n - 1));
    }
    case kSpLinden: return (me.eff_tree_species[at(kSpLinden)] + 1 >= opp.eff_tree_species[at(kSpLinden)]) ? 4.0f : 1.0f;
    case kSpOak: return me.distinct_real_trees >= 6 ? 10.0f : 3.0f;
    case kSpSilverFir: return 5.0f;
    case kSpSycamore: return static_cast<float>(me.tree_total + 1);
    case kSpLarixDecidua: return 4.5f;
    case kSpPinusCembra: return static_cast<float>(me.tag_counts[11] + 3);
    case kSpBlackthorn: return 3.0f + 1.5f * static_cast<float>(me.tag_counts[2]);
    case kSpCommonHazel: return 3.0f + 1.5f * static_cast<float>(me.tag_counts[7]);
    case kSpSambucus: return 3.0f + 1.5f * static_cast<float>(me.tag_counts[4]);
    case kSpCamberwellBeauty: case kSpLargeTortoiseshell: case kSpPeacockButterfly:
    case kSpPurpleEmperor: case kSpSilverWashedFritillary:
    case kSpParnassiusPhoebus: case kSpMapButterfly:
      return 3.0f + 2.5f * static_cast<float>(me.distinct_butterflies);
    case kSpBullfinch: return 2.0f * static_cast<float>(me.tag_counts[3]);
    case kSpChaffinch: return (parent_tsp == kSpBeech || me.eff_tree_species[at(kSpBeech)] > 0) ? 5.0f : 0.0f;
    case kSpCommonNightingale: return (is_shrub_species(parent_tsp) || me.shrub_total > 0) ? 5.0f : 0.0f;
    case kSpCorvusCorax: return 6.5f;
    case kSpEurasianJay: return 5.0f;
    case kSpEurasianMagpie: return 5.0f;
    case kSpGoshawk: return 3.0f * static_cast<float>(me.tag_counts[1] + 1);
    case kSpGreatSpottedWoodpecker: return (me.effective_trees >= opp.effective_trees) ? 10.0f : 2.0f;
    case kSpGypaetusBarbatus: return static_cast<float>(d.cave_count[at(p)] + 2);
    case kSpAquilaChrysaetos: return static_cast<float>(me.tag_counts[6] + me.tag_counts[5]);
    case kSpBarnOwl: return 3.0f * static_cast<float>(me.tag_counts[7]) + (me.tag_counts[7] > 0 ? 3.0f : 0.0f);
    case kSpRedSquirrel: return (parent_tsp == kSpOak || me.eff_tree_species[at(kSpOak)] > 0) ? 5.0f : 0.0f;
    case kSpTawnyOwl: return 6.0f;
    case kSpBlackberries: return 2.0f * static_cast<float>(me.tag_counts[4] + 1);
    case kSpCommonToad: return 2.5f;
    case kSpDigitalis: return static_cast<float>(std::min(5, me.distinct_plants + 1) * 3);
    case kSpFireSalamander: return 7.0f;
    case kSpFireflies: return 5.0f;
    case kSpGentiana: return 3.0f * static_cast<float>(me.tag_counts[2]) + 2.0f;
    case kSpHedgehog: return 2.0f * static_cast<float>(me.tag_counts[2]);
    case kSpIchthyosauraAlpestris: return 2.0f * static_cast<float>(me.tag_counts[3]) + 2.0f;
    case kSpLeontopodiumNivale: return 5.0f;
    case kSpMoss: return me.effective_trees >= 8 ? 10.0f : 2.0f;
    case kSpPondTurtle: return 6.0f;
    case kSpStagBeetle: return static_cast<float>(me.tag_counts[6]);
    case kSpTreeFerns: return 6.0f * static_cast<float>(me.tag_counts[5]) + 1.5f;
    case kSpTreeFrog: return 5.0f * static_cast<float>(me.species_counts[at(kSpGnat)]);
    case kSpUrtica: return 2.0f * static_cast<float>(me.tag_counts[2]) + 1.5f;
    case kSpVacciniummyrtillus: return 2.0f * static_cast<float>(me.distinct_birds) + 2.0f;
    case kSpWildStrawberries: return me.distinct_real_trees >= 6 ? 10.0f : 2.0f;
    case kSpWoodAnt: return 2.0f * static_cast<float>(me.bottom_on_real_trees + 1);
    case kSpChanterelle: case kSpFlyAgaric: case kSpParasolMushroom: case kSpPennyBun:
    case kSpCraterellusCornucopiodes:
      return 6.0f;
    case kSpEuropeanWaterVole: return 4.0f;
    case kSpBarbastelleBat: case kSpBechstein: case kSpBrownLongEaredBat:
    case kSpGreaterHorseshoeBat: case kSpHypsugoSavii: case kSpCommonPipistrelle:
      return me.distinct_bats >= 2 ? 7.0f : 3.0f;
    case kSpBeechMarten: return 5.0f * static_cast<float>(me.full_4side_real_trees) + 1.5f;
    case kSpBeehive: return static_cast<float>(me.tag_counts[4]) + 3.0f;
    case kSpBrownBear: return static_cast<float>(d.clearing_count) + 3.0f;
    case kSpCapraIbex: return 13.0f;
    case kSpEuropeanBadger: return 3.5f;
    case kSpEuropeanBison: return 2.0f * static_cast<float>(me.tree_sym_counts[at(kSymOak)] + me.tree_sym_counts[at(kSymBeech)]) + 3.0f;
    case kSpEuropeanFatDormouse: return me.tag_counts[7] > 0 ? 12.0f : 2.0f;
    case kSpEuropeanHare: case kSpLepusTimidus: return static_cast<float>(2 * me.hares_total + 1);
    case kSpEuropeanPolecat: return 10.0f;
    case kSpEuropeanWildcat: return static_cast<float>(me.tag_counts[12] + 2);
    case kSpFallowDeer: return 3.0f * static_cast<float>(me.tag_counts[8] + 1);
    case kSpGnat: case kSpMosquito: return static_cast<float>(me.tag_counts[7]) + 2.0f;
    case kSpGreatGreenBushCricket: return static_cast<float>(me.tag_counts[3] + 2);
    case kSpLynx: return me.species_counts[at(kSpRoeDeer)] > 0 ? 10.0f : 2.0f;
    case kSpMarmotaMarmota: return 3.0f * static_cast<float>(me.distinct_plants);
    case kSpRedDeer: return static_cast<float>(me.tag_counts[0] + me.tag_counts[4]);
    case kSpRedFox: return 2.5f * static_cast<float>(me.hares_total);
    case kSpRoeDeer: case kSpRupicapraRupicapra:
      return (sym >= 0 && sym < kNumTreeSyms) ? 3.0f * static_cast<float>(me.tree_sym_counts[at(sym)] + 1) : 3.0f;
    case kSpSqueaker: case kSpSqueakerEdge:
      return 1.0f + 10.0f * static_cast<float>(me.species_counts[at(kSpWildBoarFemale)]);
    case kSpTetraoUrogallus: return static_cast<float>(me.tag_counts[4] + 2);
    case kSpWildBoar: return me.squeakers_total > 0 ? 10.0f : 1.0f;
    case kSpWildBoarFemale: return 10.0f * static_cast<float>(me.squeakers_total) + 2.0f;
    case kSpWolf: return 6.0f * static_cast<float>(me.tag_counts[9]);
    case kSpMole: return 5.0f;
    case kSpRaccoon: return 3.0f;
    case kSpVioletCarpenterBee: return 5.0f;
    default: return 0.0f;
  }
}

inline bool is_play_again_species(int sp) {
  switch (sp) {
    case kSpEurasianJay:
    case kSpCapraIbex:
    case kSpEuropeanBison:
    case kSpBarnOwl:
    case kSpDouglasFir:
    case kSpOak:
    case kSpWolf:
    case kSpCommonNightingale:
    case kSpEuropeanPolecat:
    case kSpEuropeanWaterVole:
    case kSpBrownBear:
      return true;
    default:
      return false;
  }
}

void write_card_features(float* f, const ForestShuffleData& d, int persp,
                         const PlayerSummary& me, const PlayerSummary& opp,
                         const HandRealizabilityPlan& me_plan,
                         const ClearingRealizabilityPlan& clr_plan,
                         int cid, bool in_hand, bool pending_clearing_wipe) {
  const int k = kPhysicalCards[at(cid)].kind;
  if (k < 0) return;
  const auto& ks = kCardKindSpecs[at(k)];

  f[ks.type] = 1.0f;
  for (int side = 0; side < 2; ++side) {
    const int sym = ks.tree_sym[side];
    if (sym >= 0 && sym < kNumTreeSyms) f[3 + sym] = 1.0f;
  }
  std::uint16_t tags = kSpeciesSpecs[at(ks.species[0])].tags;
  if (ks.type != kCardTree) tags |= kSpeciesSpecs[at(ks.species[1])].tags;
  for (int i = 0; i < kNumTags; ++i) {
    if (tags & (1u << i)) f[13 + i] = 1.0f;
  }

  const int sp0 = ks.species[0];
  f[27] = static_cast<float>(kSpeciesSpecs[at(sp0)].cost) / 3.0f;
  const bool s0_ok = in_hand ? me_plan.allocated[at(k)][0] : clr_plan.me_allowed[at(k)];
  f[28] = s0_ok ? std::clamp(fast_species_value(me, opp, d, persp, sp0, ks.tree_sym[0]) / 20.0f, -1.0f, 2.0f) : 0.0f;
  if (in_hand) {
    f[29] = me_plan.allocated[at(k)][0] ? 1.0f : 0.0f;
  } else {
    f[29] = (clr_plan.me_allowed[at(k)] && clr_plan.me_side_playable[at(k)][0]) ? 1.0f : 0.0f;
  }
  f[30] = is_shrub_species(sp0) ? 1.0f : 0.0f;

  if (ks.type != kCardTree) {
    const int sp1 = ks.species[1];
    f[31] = static_cast<float>(kSpeciesSpecs[at(sp1)].cost) / 3.0f;
    const bool s1_ok = in_hand ? me_plan.allocated[at(k)][1] : clr_plan.me_allowed[at(k)];
    f[32] = s1_ok ? std::clamp(fast_species_value(me, opp, d, persp, sp1, ks.tree_sym[1]) / 20.0f, -1.0f, 2.0f) : 0.0f;
    if (in_hand) {
      f[33] = me_plan.allocated[at(k)][1] ? 1.0f : 0.0f;
    } else {
      f[33] = (clr_plan.me_allowed[at(k)] && clr_plan.me_side_playable[at(k)][1]) ? 1.0f : 0.0f;
    }
    f[34] = (sp1 == kSpUrtica) ? 1.0f : 0.0f;
  }

  f[35] = static_cast<float>(sp0) / static_cast<float>(kNumSpecies);
  f[36] = (ks.type != kCardTree) ? static_cast<float>(ks.species[1]) / static_cast<float>(kNumSpecies) : 0.0f;

  if (d.phase == kPhasePay && d.pending_card_kind >= 0 && d.pending_side >= 0) {
    const int target_sym = kCardKindSpecs[at(d.pending_card_kind)].tree_sym[d.pending_side];
    f[37] = card_has_tree_sym(cid, target_sym) ? 1.0f : 0.0f;
  }
  if ((d.phase == kPhaseFreePlay || d.phase == kPhaseFreePlayAll) && d.pending_free_arg >= 0) {
    bool match = false;
    if (d.pending_free_arg == kFreeArgSapling) {
      match = (d.vole_allowed[at(persp)][at(cid)] == 1);
    } else if (d.pending_free_arg == kFreeArgSqueaker) {
      match = is_squeaker_species(sp0) || (ks.type != kCardTree && is_squeaker_species(ks.species[1]));
    } else if (d.pending_free_arg < kNumTags) {
      match = (tags & (1u << d.pending_free_arg)) != 0;
    }
    f[38] = match ? 1.0f : 0.0f;
  }
  if (d.phase == kPhaseTakeClearing && !in_hand) {
    f[39] = card_matches_take_filter(cid, d.pending_take_filter) ? 1.0f : 0.0f;
  }
  if (in_hand) {
    f[40] = (d.hand_known_public[at(persp)][at(cid)] == 1) ? 1.0f : 0.0f;
  }
  if (in_hand) {
    f[41] = (me_plan.allocated[at(k)][0] && me_plan.bonus_reach[at(k)][0]) ? 1.0f : 0.0f;
    if (ks.type != kCardTree) {
      f[42] = (me_plan.allocated[at(k)][1] && me_plan.bonus_reach[at(k)][1]) ? 1.0f : 0.0f;
    }
  }
  int copies = 0;
  for (int c = 0; c < kNumCards; ++c) {
    if (kPhysicalCards[at(c)].kind == k) {
      if (in_hand && d.hand_cards[at(persp)][at(c)] == 1) copies++;
      if (!in_hand && d.clearing[at(c)] == 1) copies++;
    }
  }
  f[43] = static_cast<float>(copies) / 4.0f;
  f[44] = (tags & kTagMountain) ? 1.0f : ((tags & kTagWoodland) ? -1.0f : 0.0f);

  // Opponent-value & clearing-feed threat features (zero-loss fill in f[45..47])
  const int opp_p = 1 - persp;
  const float ov0 = std::clamp(
      fast_species_value(opp, me, d, opp_p, sp0, ks.tree_sym[0]) / 20.0f, -1.0f, 2.0f);
  float ov1 = 0.0f;
  if (ks.type != kCardTree) {
    const int sp1 = ks.species[1];
    ov1 = std::clamp(
        fast_species_value(opp, me, d, opp_p, sp1, ks.tree_sym[1]) / 20.0f, -1.0f, 2.0f);
  }
  const float opp_max = std::max(ov0, ov1);
  if (in_hand) {
    const bool clearing_will_survive =
        !pending_clearing_wipe && (d.clearing_count + d.pending_pay_left < kClearingLimit);
    if (d.current_player == persp && d.phase == kPhasePay && k >= d.pending_pay_min_kind &&
        clearing_will_survive && clr_plan.opp_can_draft_and_play) {
      const float hand_cap_discount = (d.hand_count[at(opp_p)] >= 9) ? 0.35f : 1.0f;
      f[45] = ov0;
      f[46] = ov1;
      f[47] = opp_max * hand_cap_discount;
    } else {
      f[45] = 0.0f;
      f[46] = 0.0f;
      f[47] = 0.0f;
    }
  } else if (clr_plan.opp_allowed[at(k)]) {
    f[45] = ov0;
    f[46] = ov1;
    f[47] = opp_max;
  } else {
    f[45] = 0.0f;
    f[46] = 0.0f;
    f[47] = 0.0f;
  }
}

}  // namespace

ForestShuffleEncoderV1::ForestShuffleEncoderV1() {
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
  layout_.graph_sparse_mask = false;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  bind(kAnchorGlobal, 0, kActDrawDeck);
  bind(kAnchorGlobal, 1, kActDone);
  for (int k = 0; k < kNumCardKinds; ++k) {
    bind(kAnchorClearingBase + k, 0, kActClearingBase + k);
    bind(kAnchorHandBase + k, 0, kActHandSide0Base + k);
    bind(kAnchorHandBase + k, 1, kActHandSide1Base + k);
    bind(kAnchorHandBase + k, 2, kActHandSaplingBase + k);
  }
  for (int t = 0; t < kMaxTreesPerPlayer; ++t) {
    bind(kAnchorTreeBase + t, 0, kActPickTreeBase + t);
  }
}

std::string ForestShuffleEncoderV1::layout_json() {
  return "{\"token_dim\":56,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":3,\"relation_key_column\":52,\"relation_link_column\":53,"
         "\"relation_link_count\":3,\"relation_max_id\":24,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"belief\",\"hand_card\",\"clearing_card\",\"forest_tree\",\"forest_dweller\"]}";
}

void ForestShuffleEncoderV1::encode_features(const IGameState& masked_state, int perspective_player,
                                             const IBeliefTracker* tracker, std::vector<float>* out) const {
  out->clear();
  const auto& d = checked_cast<ForestShuffleState>(masked_state).data;
  const int me_p = perspective_player;
  const int opp = 1 - me_p;

  const auto me = summarize_player(d, me_p);
  const auto op = summarize_player(d, opp);

  ForestShuffleBeliefTracker tmp_tr;
  const auto* tr = dynamic_cast<const ForestShuffleBeliefTracker*>(tracker);
  const auto belief = (tr ? tr : &tmp_tr)->summarize(d, me_p);

  // Precompute pending queue flags & realizability-capped unrealized hand VP for BOTH self and opponent.
  bool has_pending_play_again = false;
  bool queue_clearing_wipe = false;
  for (int i = 0; i < d.pending_q_len; ++i) {
    if (d.pending_q_type[at(i)] == kPendPlayAgain) has_pending_play_again = true;
    if (d.pending_q_type[at(i)] == kPendBear || d.pending_q_type[at(i)] == kPendDiscardClearing) {
      queue_clearing_wipe = true;
    }
  }
  const bool has_pending_clearing_wipe = is_clearing_wiped(d, queue_clearing_wipe);
  const auto me_plan = HandRealizabilityPlan::build(d, me_p, me, op);
  const auto opp_tb = compute_turn_budget(d, opp);
  const auto clr_plan = ClearingRealizabilityPlan::build(d, me_p, me, op, me_plan, opp_tb, has_pending_clearing_wipe);

  const bool has_pending_card = (d.pending_card_id >= 0 && d.pending_card_kind >= 0 && d.pending_side >= 0);
  float pending_card_vp = 0.0f;
  if (has_pending_card) {
    const auto& pks = kCardKindSpecs[at(d.pending_card_kind)];
    const int psp = pks.species[d.pending_side];
    const int psym = pks.tree_sym[d.pending_side];
    const SlotPos pslot = card_side_slot(pks.type, d.pending_side);
    const int act_p = d.current_player;
    const auto& act_s = (act_p == me_p) ? me : op;
    const auto& oth_s = (act_p == me_p) ? op : me;
    pending_card_vp = std::max(0.0f, bidirectional_marginal_vp(d, act_p, act_s, oth_s, psp, psym, d.pending_tree_idx, pslot));
  }

  auto best_kind_val = [&](const PlayerSummary& self_s, const PlayerSummary& other_s, int p, int k) {
    const auto& ks = kCardKindSpecs[at(k)];
    float v = fast_species_value(self_s, other_s, d, p, ks.species[0], ks.tree_sym[0]);
    if (ks.type != kCardTree) {
      v = std::max(v, fast_species_value(self_s, other_s, d, p, ks.species[1], ks.tree_sym[1]));
    }
    return std::max(0.0f, v);
  };

  const float my_hand_unrealized_vp = me_plan.total_allocated_vp;
  float opp_known_unrealized_vp = 0.0f;
  float opp_known_extra_turn_threat = 0.0f;
  float opp_known_bear_threat = 0.0f;
  std::array<int, kNumCardKinds> opp_known_kind_cnt{};
  for (int c = 0; c < kNumCards; ++c) {
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    if (d.hand_known_public[at(opp)][at(c)] == 1) {
      opp_known_kind_cnt[at(k)]++;
      opp_known_unrealized_vp += best_kind_val(op, me, opp, k);
      const auto& ks = kCardKindSpecs[at(k)];
      const int ns = (ks.type == kCardTree) ? 1 : 2;
      for (int s = 0; s < ns; ++s) {
        if (is_play_again_species(ks.species[s])) opp_known_extra_turn_threat = 1.0f;
        if (ks.species[s] == kSpBrownBear) opp_known_bear_threat = 1.0f;
      }
    }
  }
  float opp_unknown_expected_vp = 0.0f;
  for (int k = 0; k < kNumCardKinds; ++k) {
    const float unk_exp = std::max(0.0f, belief.opp_kind_expected[at(k)] -
                                             static_cast<float>(opp_known_kind_cnt[at(k)]));
    if (unk_exp > 1e-6f) {
      opp_unknown_expected_vp += unk_exp * best_kind_val(op, me, opp, k);
    }
  }
  if (opp_tb.rem_turns <= 0) {
    opp_known_unrealized_vp = 0.0f;
    opp_unknown_expected_vp = 0.0f;
    opp_known_extra_turn_threat = 0.0f;
    opp_known_bear_threat = 0.0f;
  } else if (d.hand_count[at(opp)] > opp_tb.rem_turns) {
    const float opp_turn_scale = static_cast<float>(opp_tb.rem_turns) / static_cast<float>(d.hand_count[at(opp)]);
    opp_known_unrealized_vp *= opp_turn_scale;
    opp_unknown_expected_vp *= opp_turn_scale;
  }
  const float my_total_projected_vp =
      static_cast<float>(d.scores[at(me_p)]) +
      0.5f * (my_hand_unrealized_vp + ((d.current_player == me_p && has_pending_card) ? pending_card_vp : 0.0f));
  const float opp_total_projected_vp =
      static_cast<float>(d.scores[at(opp)]) + opp_known_unrealized_vp + 0.5f * opp_unknown_expected_vp +
      ((d.current_player == opp && has_pending_card) ? 0.5f * pending_card_vp : 0.0f);

  out->reserve(96 * static_cast<std::size_t>(kTokenDim));

  auto push_tok = [&](int tok_type, int entity_id, int anchor_id_1based) -> float* {
    const std::size_t start = out->size();
    out->resize(start + static_cast<std::size_t>(kTokenDim), 0.0f);
    float* t = out->data() + start;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity_id);
    t[2] = static_cast<float>(anchor_id_1based);
    t[3] = static_cast<float>(tok_type);
    return t;
  };

  // --- Global token (anchor = 1 + kAnchorGlobal) ---
  {
    float* t = push_tok(kTokGlobal, 0, 1 + kAnchorGlobal);
    float* f = t + kHeaderDim;
    f[0] = static_cast<float>(d.turn_number) / 60.0f;
    f[1] = static_cast<float>(d.deck_size) / 143.0f;
    f[2] = static_cast<float>(d.winter_revealed) / 3.0f;
    f[3] = belief.prob_next_winter;
    const int w1_idx = d.winter1_deck_idx();
    f[4] = static_cast<float>(d.clearing_count) / 10.0f;
    f[5] = (d.clearing_count >= 8) ? 1.0f : 0.0f;
    f[6] = (d.deck_size <= w1_idx + 1) ? 1.0f : 0.0f;
    f[7] = static_cast<float>(std::max(0, d.deck_size - w1_idx - 1)) / 95.0f;
    if (d.phase >= 0 && d.phase < 9) f[8 + d.phase] = 1.0f;
    f[17] = static_cast<float>(d.pending_pay_left) / 3.0f;
    f[18] = static_cast<float>(d.pending_bonus_ok);
    f[19] = static_cast<float>(d.pending_q_len) / 6.0f;
    f[20] = static_cast<float>(d.pending_raccoon_placed) / 5.0f;
    f[21] = static_cast<float>(d.pending_mole_draws) / 5.0f;
    f[22] = static_cast<float>(d.pending_take_left) / 3.0f;
    f[23] = static_cast<float>(d.pending_take_dest);
    f[24] = static_cast<float>(d.pending_take_filter) / 2.0f;
    if (d.pending_card_kind >= 0 && d.pending_side >= 0) {
      const int sym = kCardKindSpecs[at(d.pending_card_kind)].tree_sym[d.pending_side];
      if (sym >= 0 && sym < kNumTreeSyms) f[25 + sym] = 1.0f;
      t[kRelKeyCol] = rel_tree_sym(sym);
    }
    f[35] = static_cast<float>(d.scores[at(me_p)] - d.scores[at(opp)]) / 100.0f;
    f[36] = static_cast<float>(d.score_tree[at(me_p)] - d.score_tree[at(opp)]) / 50.0f;
    f[37] = static_cast<float>(d.score_top_bot[at(me_p)] - d.score_top_bot[at(opp)]) / 50.0f;
    f[38] = static_cast<float>(d.score_left_right[at(me_p)] - d.score_left_right[at(opp)]) / 50.0f;
    f[39] = static_cast<float>(d.score_cave[at(me_p)] - d.score_cave[at(opp)]) / 20.0f;
    f[40] = (d.pending_free_arg == kFreeArgSapling) ? 1.0f : 0.0f;
    f[41] = (d.pending_free_arg == kFreeArgSqueaker) ? 1.0f : 0.0f;
    f[42] = (d.current_player == me_p) ? 1.0f : -1.0f;
    if (d.pending_free_arg >= 0 && d.pending_free_arg < kNumTags) {
      f[43] = static_cast<float>(d.pending_free_arg + 1) / static_cast<float>(kNumTags);
      t[kRelLinkCol + 0] = rel_tag(d.pending_free_arg);
    }
    f[44] = has_pending_play_again ? 1.0f : 0.0f;
    f[45] = has_pending_clearing_wipe ? 1.0f : 0.0f;
    f[46] = std::clamp((my_total_projected_vp - opp_total_projected_vp) / 100.0f, -2.0f, 2.0f);
    f[47] = std::clamp((opp_known_unrealized_vp + 0.5f * opp_unknown_expected_vp) / 60.0f, 0.0f, 2.0f);
  }

  // --- Player Summary tokens (Me, Opp) ---
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me_p : opp;
    const auto& s = (idx == 0) ? me : op;
    float* t = push_tok(kTokPlayer, 0, 0);
    float* f = t + kHeaderDim;
    f[0] = static_cast<float>(d.hand_count[at(p)]) / 10.0f;
    f[1] = static_cast<float>(d.cave_count[at(p)]) / 15.0f;
    f[2] = static_cast<float>(d.tree_count[at(p)]) / 15.0f;
    f[3] = static_cast<float>(s.effective_trees) / 15.0f;
    f[4] = static_cast<float>(s.distinct_real_trees) / 10.0f;
    f[5] = static_cast<float>(s.shrub_total) / 6.0f;
    f[6] = static_cast<float>(s.distinct_bats) / 6.0f;
    f[7] = static_cast<float>(s.distinct_butterflies) / 7.0f;
    f[8] = static_cast<float>(s.distinct_plants) / 8.0f;
    f[9] = static_cast<float>(s.distinct_birds) / 10.0f;
    f[10] = static_cast<float>(s.full_4side_real_trees) / 6.0f;
    f[11] = static_cast<float>(s.open_top) / 10.0f;
    f[12] = static_cast<float>(s.open_bot) / 10.0f;
    f[13] = static_cast<float>(s.open_left) / 10.0f;
    f[14] = static_cast<float>(s.open_right) / 10.0f;
    f[15] = static_cast<float>(d.scores[at(p)]) / 250.0f;
    f[16] = static_cast<float>(d.score_tree[at(p)]) / 100.0f;
    f[17] = static_cast<float>(d.score_top_bot[at(p)]) / 100.0f;
    f[18] = static_cast<float>(d.score_left_right[at(p)]) / 100.0f;
    f[19] = static_cast<float>(s.hares_total) / 8.0f;
    f[20] = static_cast<float>(s.squeakers_total) / 6.0f;
    for (int i = 0; i < kNumTags; ++i) f[21 + i] = static_cast<float>(s.tag_counts[at(i)]) / 10.0f;
    for (int i = 0; i < kNumTreeSyms; ++i) f[35 + i] = static_cast<float>(s.tree_sym_counts[at(i)]) / 10.0f;
    f[45] = static_cast<float>(d.sapling_count[at(p)]) / 5.0f;
    f[46] = static_cast<float>(s.bottom_on_real_trees) / 10.0f;
    f[47] = (idx == 0) ? 1.0f : -1.0f;
  }

  // --- Belief Summary token ---
  {
    float* t = push_tok(kTokBelief, 0, 0);
    float* f = t + kHeaderDim;
    f[0] = static_cast<float>(belief.known_opp_count) / 10.0f;
    f[1] = static_cast<float>(belief.unknown_opp_count) / 10.0f;
    f[2] = static_cast<float>(belief.unseen_non_winter) / 230.0f;
    f[3] = belief.prob_next_winter;
    std::array<float, kNumTreeSyms> exp_opp_sym{};
    std::array<float, kNumTags> exp_opp_tag{};
    std::array<float, kNumTags> exp_deck_tag{};
    for (int k = 0; k < kNumCardKinds; ++k) {
      const float eo = belief.opp_kind_expected[at(k)];
      const float ed = belief.deck_kind_expected[at(k)];
      if (eo <= 0.0f && ed <= 0.0f) continue;
      const auto& ks = kCardKindSpecs[at(k)];
      for (int s = 0; s < (ks.type == kCardTree ? 1 : 2); ++s) {
        const int sym = ks.tree_sym[s];
        if (sym >= 0 && sym < kNumTreeSyms) exp_opp_sym[at(sym)] += eo;
        const std::uint16_t tm = kSpeciesSpecs[at(ks.species[s])].tags;
        for (int tg = 0; tg < kNumTags; ++tg) {
          if (tm & (1u << tg)) {
            exp_opp_tag[at(tg)] += eo;
            exp_deck_tag[at(tg)] += ed;
          }
        }
      }
    }
    for (int i = 0; i < kNumTreeSyms; ++i) f[4 + i] = exp_opp_sym[at(i)] / 4.0f;
    for (int i = 0; i < kNumTags; ++i) f[14 + i] = exp_opp_tag[at(i)] / 4.0f;
    for (int i = 0; i < kNumTags; ++i) f[28 + i] = exp_deck_tag[at(i)] / 30.0f;
    // Unrealized hand VP threats & mushroom draw-engine tempo [42..47]
    f[42] = std::clamp(opp_known_unrealized_vp / 40.0f, 0.0f, 2.0f);
    f[43] = std::clamp(opp_unknown_expected_vp / 60.0f, 0.0f, 2.0f);
    f[44] = std::clamp(my_hand_unrealized_vp / 60.0f, 0.0f, 2.0f);
    f[45] = opp_known_extra_turn_threat;
    f[46] = opp_known_bear_threat;
    f[47] = std::clamp(static_cast<float>(op.active_mushrooms - me.active_mushrooms) / 4.0f, -1.0f, 1.0f);
  }

  // --- Hand Card tokens (1 per distinct kind, anchor = 1 + kAnchorHandBase + k) ---
  {
    std::array<int, kNumCardKinds> first_cid;
    first_cid.fill(-1);
    for (int c = 0; c < kNumCards; ++c) {
      if (d.hand_cards[at(me_p)][at(c)] == 1) {
        const int k = kPhysicalCards[at(c)].kind;
        if (k >= 0 && first_cid[at(k)] < 0) first_cid[at(k)] = c;
      }
    }
    for (int k = 0; k < kNumCardKinds; ++k) {
      const int cid = first_cid[at(k)];
      if (cid < 0) continue;
      float* t = push_tok(kTokHandCard, 1 + k, 1 + kAnchorHandBase + k);
      write_card_features(t + kHeaderDim, d, me_p, me, op, me_plan, clr_plan, cid, true, has_pending_clearing_wipe);
      const auto& ks = kCardKindSpecs[at(k)];
      const int tg0 = primary_tag_index(kSpeciesSpecs[at(ks.species[0])].tags);
      const int tg1 = (ks.type != kCardTree) ? primary_tag_index(kSpeciesSpecs[at(ks.species[1])].tags)
                                             : secondary_tag_index(kSpeciesSpecs[at(ks.species[0])].tags, tg0);
      t[kRelKeyCol] = rel_tree_sym(ks.tree_sym[0]);
      t[kRelLinkCol + 0] = rel_tag(tg0);
      t[kRelLinkCol + 1] = (ks.type != kCardTree) ? rel_tree_sym(ks.tree_sym[1]) : 0.0f;
      t[kRelLinkCol + 2] = rel_tag(tg1);
    }
  }

  // --- Clearing Card tokens (1 per distinct kind, anchor = 1 + kAnchorClearingBase + k) ---
  {
    std::array<int, kNumCardKinds> first_cid;
    first_cid.fill(-1);
    for (int c = 0; c < kNumCards; ++c) {
      if (d.clearing[at(c)] == 1) {
        const int k = kPhysicalCards[at(c)].kind;
        if (k >= 0 && first_cid[at(k)] < 0) first_cid[at(k)] = c;
      }
    }
    for (int k = 0; k < kNumCardKinds; ++k) {
      const int cid = first_cid[at(k)];
      if (cid < 0) continue;
      float* t = push_tok(kTokClearingCard, 1 + k, 1 + kAnchorClearingBase + k);
      write_card_features(t + kHeaderDim, d, me_p, me, op, me_plan, clr_plan, cid, false, has_pending_clearing_wipe);
      const auto& ks = kCardKindSpecs[at(k)];
      const int tg0 = primary_tag_index(kSpeciesSpecs[at(ks.species[0])].tags);
      const int tg1 = (ks.type != kCardTree) ? primary_tag_index(kSpeciesSpecs[at(ks.species[1])].tags)
                                             : secondary_tag_index(kSpeciesSpecs[at(ks.species[0])].tags, tg0);
      t[kRelKeyCol] = rel_tree_sym(ks.tree_sym[0]);
      t[kRelLinkCol + 0] = rel_tag(tg0);
      t[kRelLinkCol + 1] = (ks.type != kCardTree) ? rel_tree_sym(ks.tree_sym[1]) : 0.0f;
      t[kRelLinkCol + 2] = rel_tag(tg1);
    }
  }

  // --- Played Forest Tree / Shrub tokens ---
  int v1_pick_eligible = 0;
  if (d.current_player == me_p && d.phase == kPhasePickTree &&
      d.pending_card_kind >= 0 && d.pending_side >= 0) {
    const auto& pks = kCardKindSpecs[at(d.pending_card_kind)];
    const int psp = pks.species[d.pending_side];
    const SlotPos pslot = card_side_slot(pks.type, d.pending_side);
    for (int tr_i = 0; tr_i < d.tree_count[at(me_p)]; ++tr_i) {
      if (can_place_on_tree(d, me_p, tr_i, psp, pslot)) v1_pick_eligible++;
    }
  }
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me_p : opp;
    for (int tr_i = 0; tr_i < d.tree_count[at(p)]; ++tr_i) {
      const int tsp = d.tree_species[at(p)][at(tr_i)];
      const int anchor = (idx == 0) ? (1 + kAnchorTreeBase + tr_i) : 0;
      float* t = push_tok(kTokForestTree, 1 + kNumCardKinds + tsp, anchor);
      float* f = t + kHeaderDim;
      const int tc = d.slot_top_count[at(p)][at(tr_i)];
      const int bc = d.slot_bot_count[at(p)][at(tr_i)];
      const int lc = d.slot_left_count[at(p)][at(tr_i)];
      const int rc = d.slot_right_count[at(p)][at(tr_i)];
      int tsym = -1;
      if (tsp >= 0 && tsp < kNumRealTrees) {
        f[tsp] = 1.0f;
        tsym = tsp;
      } else if (is_shrub_species(tsp)) {
        f[10 + (tsp - kSpBlackthorn)] = 1.0f;
        const int cid = d.tree_faceup_card[at(p)][at(tr_i)];
        if (cid >= 0) tsym = kCardKindSpecs[at(kPhysicalCards[at(cid)].kind)].tree_sym[0];
      } else {
        f[13] = 1.0f;
      }
      f[14] = static_cast<float>(tc) / 4.0f;
      f[15] = static_cast<float>(bc) / 2.0f;
      f[16] = static_cast<float>(lc) / 4.0f;
      f[17] = static_cast<float>(rc) / 4.0f;
      f[18] = static_cast<float>(tc + bc + lc + rc) / 6.0f;
      f[19] = (tc == 0) ? 1.0f : 0.0f;
      f[20] = (bc == 0) ? 1.0f : 0.0f;
      f[21] = (lc == 0) ? 1.0f : 0.0f;
      f[22] = (rc == 0) ? 1.0f : 0.0f;

      bool has_bat = false, has_toad = false, has_hare = false, has_urtica = false;
      for (int i = 0; i < lc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_left_cards[at(p)][at(tr_i)][at(i)])].kind)].species[0];
        if (species_has_tag(sp, kTagBat)) has_bat = true;
        if (sp == kSpEuropeanHare) has_hare = true;
      }
      for (int i = 0; i < rc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_right_cards[at(p)][at(tr_i)][at(i)])].kind)].species[1];
        if (species_has_tag(sp, kTagBat)) has_bat = true;
        if (sp == kSpEuropeanHare) has_hare = true;
      }
      for (int i = 0; i < bc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_bot_cards[at(p)][at(tr_i)][at(i)])].kind)].species[1];
        if (sp == kSpCommonToad) has_toad = true;
        if (sp == kSpUrtica) has_urtica = true;
      }
      f[23] = has_bat ? 1.0f : 0.0f;
      f[24] = has_toad ? 1.0f : 0.0f;
      f[25] = has_hare ? 1.0f : 0.0f;
      f[26] = has_urtica ? 1.0f : 0.0f;
      f[27] = is_real_tree_species(tsp) ? 1.0f : 0.0f;
      f[28] = is_shrub_species(tsp) ? 1.0f : 0.0f;
      f[29] = (tc + bc + lc + rc == 0) ? 1.0f : 0.0f;
      f[37] = (idx == 0) ? 1.0f : -1.0f;
      f[38] = (is_real_tree_species(tsp) && tc > 0 && bc > 0 && lc > 0 && rc > 0) ? 1.0f : 0.0f;
      f[39] = (tsp == kSpTreeSapling) ? 1.0f : 0.0f;
      f[41] = static_cast<float>((tc == 0) + (bc == 0) + (lc == 0) + (rc == 0)) / 4.0f;

      if (idx == 0 && d.current_player == me_p && d.phase == kPhasePickTree &&
          d.pending_card_kind >= 0 && d.pending_side >= 0) {
        const auto& ks = kCardKindSpecs[at(d.pending_card_kind)];
        const int psp = ks.species[d.pending_side];
        const int psym = ks.tree_sym[d.pending_side];
        const SlotPos pslot = card_side_slot(ks.type, d.pending_side);
        const bool can_place = can_place_on_tree(d, p, tr_i, psp, pslot);
        f[30] = can_place ? 1.0f : 0.0f;
        f[31] = (psp == kSpChaffinch && tsp == kSpBeech) ? 1.0f : 0.0f;
        f[32] = (psp == kSpRedSquirrel && tsp == kSpOak) ? 1.0f : 0.0f;
        f[33] = (psp == kSpCommonNightingale && is_shrub_species(tsp)) ? 1.0f : 0.0f;
        f[34] = (psp == kSpEuropeanFatDormouse && is_real_tree_species(tsp) && has_bat) ? 1.0f : 0.0f;
        f[35] = (psp == kSpEuropeanPolecat && tc + bc + lc + rc == 0) ? 1.0f : 0.0f;
        f[36] = (tsp == kSpSilverFir) ? 1.0f : 0.0f;
        if (can_place) {
          const float inv_m = 1.0f / static_cast<float>(std::max(1, v1_pick_eligible));
          f[40] = inv_m * std::clamp(
              static_cast<float>(estimate_marginal_vp(d, p, psp, psym, pslot, tr_i)) / 20.0f,
              -1.0f, 2.0f);
        }
      }
      t[kRelKeyCol] = rel_tree_sym(tsym);
      t[kRelLinkCol + 0] = rel_tag(is_shrub_species(tsp) ? 13 : 0);
    }
  }

  // --- Played Forest Dweller tokens ---
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me_p : opp;
    const auto& s_self = (idx == 0) ? me : op;
    const auto& s_other = (idx == 0) ? op : me;
    for (int tr_i = 0; tr_i < d.tree_count[at(p)]; ++tr_i) {
      const int tsp = d.tree_species[at(p)][at(tr_i)];
      auto emit_dweller = [&](int cid, int side, SlotPos slot) {
        const int k = kPhysicalCards[at(cid)].kind;
        const int sp = kCardKindSpecs[at(k)].species[side];
        const int sym = kCardKindSpecs[at(k)].tree_sym[side];
        float* t = push_tok(kTokForestDweller, 1 + kNumCardKinds + sp, 0);
        float* f = t + kHeaderDim;
        f[0] = static_cast<float>(slot) / 5.0f;
        if (sym >= 0 && sym < kNumTreeSyms) f[1 + sym] = 1.0f;
        const std::uint16_t tm = kSpeciesSpecs[at(sp)].tags;
        for (int i = 0; i < kNumTags; ++i) {
          if (tm & (1u << i)) f[11 + i] = 1.0f;
        }
        f[25] = static_cast<float>(sp) / static_cast<float>(kNumSpecies);
        f[26] = static_cast<float>(tsp) / static_cast<float>(kNumSpecies);
        f[27] = std::clamp(fast_species_value(s_self, s_other, d, p, sp, sym, tsp) / 20.0f, -1.0f, 2.0f);
        f[28] = (sp == kSpChanterelle || sp == kSpFlyAgaric || sp == kSpParasolMushroom ||
                 sp == kSpPennyBun || sp == kSpCraterellusCornucopiodes) ? 1.0f : 0.0f;
        f[29] = (sp == kSpUrtica) ? 1.0f : 0.0f;
        f[30] = (idx == 0) ? 1.0f : -1.0f;
        const int tg0 = primary_tag_index(tm);
        const int tg1 = secondary_tag_index(tm, tg0);
        t[kRelKeyCol] = rel_tag(tg0);
        t[kRelLinkCol + 0] = rel_tree_sym(sym);
        t[kRelLinkCol + 1] = rel_tag(tg1);
        t[kRelLinkCol + 2] = rel_tree_sym(tsp < kNumRealTrees ? tsp : -1);
      };

      for (int i = 0; i < d.slot_top_count[at(p)][at(tr_i)]; ++i)
        emit_dweller(d.slot_top_cards[at(p)][at(tr_i)][at(i)], 0, kSlotTop);
      for (int i = 0; i < d.slot_bot_count[at(p)][at(tr_i)]; ++i)
        emit_dweller(d.slot_bot_cards[at(p)][at(tr_i)][at(i)], 1, kSlotBottom);
      for (int i = 0; i < d.slot_left_count[at(p)][at(tr_i)]; ++i)
        emit_dweller(d.slot_left_cards[at(p)][at(tr_i)][at(i)], 0, kSlotLeft);
      for (int i = 0; i < d.slot_right_count[at(p)][at(tr_i)]; ++i)
        emit_dweller(d.slot_right_cards[at(p)][at(tr_i)][at(i)], 1, kSlotRight);
    }
  }
}

ForestShuffleEncoder::ForestShuffleEncoder() {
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
  layout_.graph_sparse_mask = false;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[at(anchor_idx * kNumPointerHeads + head)] = action;
  };

  bind(kAnchorGlobal, 0, kActDrawDeck);
  bind(kAnchorGlobal, 1, kActDone);
  for (int k = 0; k < kNumCardKinds; ++k) {
    bind(kAnchorClearingBase + k, 0, kActClearingBase + k);
    bind(kAnchorHandBase + k, 0, kActHandSide0Base + k);
    bind(kAnchorHandBase + k, 1, kActHandSide1Base + k);
    bind(kAnchorHandBase + k, 2, kActHandSaplingBase + k);
  }
  for (int t = 0; t < kMaxTreesPerPlayer; ++t) {
    bind(kAnchorTreeBase + t, 0, kActPickTreeBase + t);
  }
}

std::string ForestShuffleEncoder::layout_json() {
  return "{\"token_dim\":72,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":3,\"relation_key_column\":66,\"relation_link_column\":67,"
         "\"relation_link_count\":5,\"relation_max_id\":128,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"belief\",\"hand_card\",\"clearing_card\",\"forest_tree\",\"forest_dweller\"]}";
}

namespace {

inline float v2_rel_sym(bool is_me, int sym) noexcept {
  return (sym >= 0 && sym < kNumTreeSyms) ? static_cast<float>((is_me ? 1 : 25) + sym) : 0.0f;
}
inline float v2_rel_tag(bool is_me, int tg) noexcept {
  return (tg >= 0 && tg < kNumTags) ? static_cast<float>((is_me ? 11 : 35) + tg) : 0.0f;
}
inline float v2_rel_slot(bool is_me, int tr_i) noexcept {
  return (tr_i >= 0 && tr_i < kMaxTreesPerPlayer) ? static_cast<float>((is_me ? 49 : 89) + tr_i) : 0.0f;
}

inline float v2_future_synergy_upside(int sp, const PlayerSummary& self_s) noexcept {
  switch (sp) {
    case kSpWildBoarFemale: return 10.0f;
    case kSpTreeFerns: return 6.0f;
    case kSpWolf: case kSpTreeFrog: case kSpBeechMarten: return 5.0f;
    case kSpBarnOwl: case kSpGoshawk: case kSpGentiana: case kSpFallowDeer:
    case kSpMarmotaMarmota: case kSpRoeDeer: case kSpRupicapraRupicapra: return 3.0f;
    case kSpBullfinch: case kSpBlackberries: case kSpHedgehog: case kSpIchthyosauraAlpestris:
    case kSpUrtica: case kSpVacciniummyrtillus: case kSpWoodAnt:
    case kSpEuropeanBison: case kSpRedFox: return 2.0f;
    case kSpAquilaChrysaetos: case kSpGypaetusBarbatus: case kSpStagBeetle:
    case kSpBeehive: case kSpEuropeanHare: case kSpLepusTimidus: case kSpEuropeanWildcat:
    case kSpGnat: case kSpMosquito: case kSpGreatGreenBushCricket:
    case kSpRedDeer: case kSpTetraoUrogallus: return 1.0f;
    case kSpWildBoar: return (self_s.squeakers_total == 0) ? 10.0f : 0.0f;
    case kSpLynx: return (self_s.species_counts[at(kSpRoeDeer)] == 0) ? 10.0f : 0.0f;
    default: return 0.0f;
  }
}

inline int v2_count_live_partners(int sp, int sym, const PlayerSummary& self_s,
                                  const std::array<int, kNumCardKinds>& live_counts,
                                  const std::array<int, kNumCardKinds>& hc_counts,
                                  int* out_hc) noexcept {
  if (sp == kSpBeechMarten && self_s.tree_total <= 0) {
    if (out_hc) *out_hc = 0;
    return 0;
  }
  int total = 0, hc = 0;
  auto kind_matches = [&](int k) noexcept -> bool {
    const auto& ks = kCardKindSpecs[at(k)];
    const int ns = (ks.type == kCardTree) ? 1 : 2;
    auto any_tag = [&](std::uint16_t mask) noexcept {
      for (int s = 0; s < ns; ++s) {
        if (ks.species[s] >= 0 && (kSpeciesSpecs[at(ks.species[s])].tags & mask)) return true;
      }
      return false;
    };
    switch (sp) {
      case kSpWildBoarFemale: case kSpWildBoar:
        for (int s = 0; s < ns; ++s) if (is_squeaker_species(ks.species[s])) return true;
        return false;
      case kSpLynx:
        for (int s = 0; s < ns; ++s) if (ks.species[s] == kSpRoeDeer) return true;
        return false;
      case kSpTreeFrog:
        for (int s = 0; s < ns; ++s) if (ks.species[s] == kSpGnat) return true;
        return false;
      case kSpTreeFerns: return any_tag(kTagAmphibian);
      case kSpWolf: return any_tag(kTagDeer);
      case kSpBarnOwl: case kSpGnat: case kSpMosquito: return any_tag(kTagBat);
      case kSpGoshawk: case kSpVacciniummyrtillus: return any_tag(kTagBird);
      case kSpGentiana: case kSpHedgehog: case kSpUrtica: return any_tag(kTagButterfly);
      case kSpFallowDeer: return any_tag(kTagCloven);
      case kSpMarmotaMarmota: case kSpBlackberries: case kSpBeehive: case kSpTetraoUrogallus:
        return any_tag(kTagPlant);
      case kSpBullfinch: case kSpIchthyosauraAlpestris: case kSpGreatGreenBushCricket:
        return any_tag(kTagInsect);
      case kSpStagBeetle: return any_tag(kTagPaw);
      case kSpAquilaChrysaetos: return any_tag(kTagPaw | kTagAmphibian);
      case kSpRedDeer: return any_tag(kTagTree | kTagPlant);
      case kSpEuropeanWildcat: return any_tag(kTagWoodland);
      case kSpRedFox: case kSpEuropeanHare: case kSpLepusTimidus:
        for (int s = 0; s < ns; ++s) if (is_hare_species(ks.species[s])) return true;
        return false;
      case kSpRoeDeer: case kSpRupicapraRupicapra:
        return (sym >= 0 && sym < kNumTreeSyms) &&
               (ks.tree_sym[0] == sym || (ns > 1 && ks.tree_sym[1] == sym));
      case kSpEuropeanBison:
        return ks.tree_sym[0] == kSymOak || ks.tree_sym[0] == kSymBeech ||
               (ns > 1 && (ks.tree_sym[1] == kSymOak || ks.tree_sym[1] == kSymBeech));
      case kSpWoodAnt: return ks.type == kCardVertical;
      case kSpBeechMarten: return ks.type == kCardHorizontal || ks.type == kCardVertical;
      case kSpGypaetusBarbatus: return true;
      default: return false;
    }
  };
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int lc = live_counts[at(k)];
    if (lc <= 0 && hc_counts[at(k)] <= 0) continue;
    if (kind_matches(k)) {
      total += lc;
      hc += hc_counts[at(k)];
    }
  }
  if (out_hc) *out_hc = hc;
  return total;
}

inline bool v2_has_other_free_target(const ForestShuffleData& d, int p, int exclude_cid,
                                     int free_arg) noexcept {
  if (free_arg == kFreeArgSapling) {
    return d.tree_count[at(p)] < kMaxTreesPerPlayer && (d.hand_count[at(p)] - (exclude_cid >= 0 ? 1 : 0)) > 0;
  }
  for (int c = 0; c < kNumCards; ++c) {
    if (c == exclude_cid || d.hand_cards[at(p)][at(c)] != 1) continue;
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    const int ns = (ks.type == kCardTree) ? 1 : 2;
    for (int s = 0; s < ns; ++s) {
      const int sp = ks.species[s];
      if (!v2_matches_free_arg(sp, free_arg)) continue;
      if (ks.type == kCardTree) {
        if (d.tree_count[at(p)] < kMaxTreesPerPlayer) return true;
      } else if (has_eligible_tree(d, p, sp, card_side_slot(ks.type, s))) {
        return true;
      }
    }
  }
  return false;
}

void v2_write_card_side(float* sb, const ForestShuffleData& d, int me_p,
                        const PlayerSummary& me, const PlayerSummary& op,
                        const HandRealizabilityPlan& me_plan,
                        const ClearingRealizabilityPlan& clr_plan,
                        int cid, CardType ctype, int side, bool in_hand,
                        bool clearing_will_survive) noexcept {
  const int opp_p = 1 - me_p;
  const int k = kPhysicalCards[at(cid)].kind;
  const auto& ks = kCardKindSpecs[at(k)];
  const int sp = ks.species[side];
  const int sym = ks.tree_sym[side];
  if (sp < 0) return;
  const SlotPos slot = card_side_slot(ctype, side);
  const int cost = kSpeciesSpecs[at(sp)].cost;
  if (sym >= 0 && sym < kNumTreeSyms) sb[sym] = 1.0f;
  sb[10] = static_cast<float>(cost) / 3.0f;
  const bool free_phase = (d.phase == kPhaseFreePlay || d.phase == kPhaseFreePlayAll);
  const int real_tree_flip = (sp >= 0 && sp < kNumRealTrees) ? 1 : 0;

  if (in_hand) {
    const bool has_slot = (ctype == kCardTree)
                              ? (d.tree_count[at(me_p)] < kMaxTreesPerPlayer)
                              : has_eligible_tree(d, me_p, sp, slot);
    const bool free_match =
        free_phase && (d.current_player == me_p) && v2_matches_free_arg(sp, d.pending_free_arg);
    const bool affordable = free_match || (static_cast<int>(d.hand_count[at(me_p)]) - 1 >= cost);
    const bool ind_playable = has_slot && affordable;
    int other_sym_cnt = 0;
    for (int c = 0; c < kNumCards; ++c) {
      if (c != cid && d.hand_cards[at(me_p)][at(c)] == 1 && card_has_tree_sym(c, sym)) other_sym_cnt++;
    }
    const bool has_bonus = species_has_tree_bonus(sp);
    const bool bonus_reach = (!free_match) && has_bonus && cost > 0 && other_sym_cnt >= cost;
    const int eff_cost = free_match ? 0 : cost;
    const bool on_real = (slot == kSlotTree) ? is_real_tree_species(sp) : true;
    const int total_draws = count_passive_engine_draws(me, sp, slot, sym, on_real) +
                            v2_effect_draws(sp, me) + (bonus_reach ? v2_bonus_draws(sp) : 0);
    std::array<int, 2> fargs{};
    const int nf = v2_species_free_args(sp, bonus_reach, &fargs);
    bool fp_target = false;
    for (int i = 0; i < nf; ++i) {
      if (v2_has_other_free_target(d, me_p, cid, fargs[at(i)])) {
        fp_target = true;
        break;
      }
    }
    const bool side_in_plan = me_plan.allocated[at(k)][at(side)];
    const bool feed_risk =
        (d.current_player == me_p) && clr_plan.opp_can_draft_and_play &&
        ((d.phase == kPhasePay) ? (k >= d.pending_pay_min_kind && clearing_will_survive) : (d.clearing_count < 9));
    const float opp_hand9_scale = (d.hand_count[at(opp_p)] == 9) ? 0.35f : 1.0f;
    const bool vole_ok =
        (d.phase != kPhaseFreePlayAll || d.pending_free_arg != kFreeArgSapling || v2_kind_vole_allowed(d, me_p, k));

    sb[11] = ind_playable ? 1.0f : 0.0f;
    sb[12] = bonus_reach ? 1.0f : 0.0f;
    sb[13] = (sp == kSpBrownBear || sp == kSpWildBoarFemale ||
              (d.clearing_count + eff_cost + real_tree_flip >= kClearingLimit))
                 ? 1.0f
                 : 0.0f;
    sb[14] = static_cast<float>(total_draws) / 5.0f;
    sb[15] = v2_effect_extra_turn(sp, me)
                 ? 1.0f
                 : ((has_bonus && v2_bonus_extra_turn(sp) && !free_match) ? (bonus_reach ? 1.0f : 0.3f) : 0.0f);
    sb[16] = fp_target ? 1.0f : 0.0f;
    sb[17] = (me.species_counts[at(sp)] == 0) ? 1.0f : 0.0f;
    sb[18] = (op.species_counts[at(sp)] == 0) ? 1.0f : 0.0f;
    sb[19] = side_in_plan ? std::clamp(me_plan.side_vp[at(k)][at(side)] / 20.0f, -1.0f, 2.0f) : 0.0f;
    sb[20] = feed_risk
                 ? (opp_hand9_scale *
                    std::clamp(std::max(0.0f, bidirectional_marginal_vp(d, opp_p, op, me, sp, sym, -1, slot)) / 20.0f,
                               0.0f, 2.0f))
                 : 0.0f;
    sb[21] = (has_slot && free_match && vole_ok) ? 1.0f : 0.0f;
    return;
  }

  const bool in_take_clr = (d.current_player == me_p && d.phase == kPhaseTakeClearing);
  const bool cave_sweep = in_take_clr && (d.pending_take_dest == 1);
  const bool filt_ok = !in_take_clr || card_matches_take_filter(cid, d.pending_take_filter);
  const bool has_slot = (ctype == kCardTree)
                            ? (d.tree_count[at(me_p)] < kMaxTreesPerPlayer)
                            : has_eligible_tree(d, me_p, sp, slot);
  const bool ind_playable = cave_sweep ? (side == 0 && filt_ok)
                                       : (has_slot && filt_ok && d.hand_count[at(me_p)] < kHandLimit);
  const int clr_after_take = std::max(0, static_cast<int>(d.clearing_count) - 1);
  const bool side_in_plan = clr_plan.me_side_ok[at(k)][at(side)];
  const bool opp_ok = clr_plan.opp_allowed[at(k)];

  sb[11] = ind_playable ? 1.0f : 0.0f;
  sb[17] = (me.species_counts[at(sp)] == 0) ? 1.0f : 0.0f;
  sb[18] = (op.species_counts[at(sp)] == 0) ? 1.0f : 0.0f;
  if (cave_sweep) {
    sb[12] = 0.0f;
    sb[13] = 0.0f;
    sb[14] = 0.0f;
    sb[15] = 0.0f;
    sb[16] = 0.0f;
  } else {
    int other_sym_cnt = 0;
    for (int c = 0; c < kNumCards; ++c) {
      if (c != cid && d.hand_cards[at(me_p)][at(c)] == 1 && card_has_tree_sym(c, sym)) other_sym_cnt++;
    }
    const bool has_bonus = species_has_tree_bonus(sp);
    const bool bonus_reach = has_bonus && cost > 0 && other_sym_cnt >= cost;
    const bool on_real = (slot == kSlotTree) ? is_real_tree_species(sp) : true;
    const int total_draws = count_passive_engine_draws(me, sp, slot, sym, on_real) +
                            v2_effect_draws(sp, me) + (bonus_reach ? v2_bonus_draws(sp) : 0);
    std::array<int, 2> fargs{};
    const int nf = v2_species_free_args(sp, bonus_reach, &fargs);
    bool fp_target = false;
    for (int i = 0; i < nf; ++i) {
      if (v2_has_other_free_target(d, me_p, -1, fargs[at(i)])) {
        fp_target = true;
        break;
      }
    }
    sb[12] = bonus_reach ? 1.0f : 0.0f;
    sb[13] = (sp == kSpBrownBear || sp == kSpWildBoarFemale ||
              (clr_after_take + cost + real_tree_flip >= kClearingLimit))
                 ? 1.0f
                 : 0.0f;
    sb[14] = static_cast<float>(total_draws) / 5.0f;
    sb[15] = v2_effect_extra_turn(sp, me) ? 1.0f
             : (has_bonus && v2_bonus_extra_turn(sp) ? (bonus_reach ? 1.0f : 0.3f) : 0.0f);
    sb[16] = fp_target ? 1.0f : 0.0f;
  }
  sb[19] = side_in_plan ? std::clamp(clr_plan.me_side_vp[at(k)][at(side)] / 20.0f, -1.0f, 2.0f) : 0.0f;
  sb[20] = opp_ok ? std::clamp(bidirectional_marginal_vp(d, opp_p, op, me, sp, sym, -1, slot) / 20.0f, -1.0f, 2.0f)
                  : 0.0f;
  sb[21] = 0.0f;
}

}  // namespace

void ForestShuffleEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                           const IBeliefTracker* tracker, std::vector<float>* out) const {
  out->clear();
  const auto& d = checked_cast<ForestShuffleState>(masked_state).data;
  const int me_p = perspective_player;
  const int opp = 1 - me_p;
  const auto me = summarize_player(d, me_p);
  const auto op = summarize_player(d, opp);

  ForestShuffleBeliefTracker tmp_tr;
  const auto* tr = dynamic_cast<const ForestShuffleBeliefTracker*>(tracker);
  const auto* tr_eff = tr ? tr : &tmp_tr;
  const auto belief = tr_eff->summarize(d, me_p);

  bool has_pending_play_again = false;
  bool queue_clearing_wipe = false;
  for (int i = 0; i < d.pending_q_len; ++i) {
    if (d.pending_q_type[at(i)] == kPendPlayAgain) has_pending_play_again = true;
    if (d.pending_q_type[at(i)] == kPendBear || d.pending_q_type[at(i)] == kPendDiscardClearing) {
      queue_clearing_wipe = true;
    }
  }

  const bool has_pending_card = (d.pending_card_id >= 0 && d.pending_card_kind >= 0 && d.pending_side >= 0);
  int psp = -1, psym = -1;
  SlotPos pslot = kSlotTree;
  if (has_pending_card) {
    const auto& pks = kCardKindSpecs[at(d.pending_card_kind)];
    psp = pks.species[d.pending_side];
    psym = pks.tree_sym[d.pending_side];
    pslot = card_side_slot(pks.type, d.pending_side);
  }
  const bool pend_has_bonus = (psp >= 0 && species_has_tree_bonus(psp));
  const bool effective_pending_clearing_wipe = is_clearing_wiped(d, queue_clearing_wipe);
  const bool clearing_will_survive = !effective_pending_clearing_wipe;
  const auto me_plan = HandRealizabilityPlan::build(d, me_p, me, op);
  const auto opp_tb = compute_turn_budget(d, opp);
  const auto clr_plan = ClearingRealizabilityPlan::build(d, me_p, me, op, me_plan, opp_tb, effective_pending_clearing_wipe);

  float pending_card_marginal_vp = 0.0f;
  int pick_eligible_trees = 0;
  if (has_pending_card && psp >= 0) {
    const int act_p = d.current_player;
    const auto& act_s = (act_p == me_p) ? me : op;
    const auto& oth_s = (act_p == me_p) ? op : me;
    if (d.phase == kPhasePickTree && d.pending_tree_idx < 0) {
      float best_pick_vp = -1e9f;
      for (int tr_i = 0; tr_i < d.tree_count[at(act_p)]; ++tr_i) {
        if (!can_place_on_tree(d, act_p, tr_i, psp, pslot)) continue;
        if (act_p == me_p) pick_eligible_trees++;
        const float vp = bidirectional_marginal_vp(d, act_p, act_s, oth_s, psp, psym, tr_i, pslot);
        if (vp > best_pick_vp) best_pick_vp = vp;
      }
      pending_card_marginal_vp =
          (best_pick_vp > -1e8f)
              ? best_pick_vp
              : bidirectional_marginal_vp(d, act_p, act_s, oth_s, psp, psym, -1, pslot);
    } else {
      pending_card_marginal_vp =
          bidirectional_marginal_vp(d, act_p, act_s, oth_s, psp, psym, d.pending_tree_idx, pslot);
    }
  }

  auto best_kind_bidir_vp = [&](int p, const PlayerSummary& self_s, const PlayerSummary& other_s, int k) {
    const auto& ks = kCardKindSpecs[at(k)];
    float v = bidirectional_marginal_vp(d, p, self_s, other_s, ks.species[0], ks.tree_sym[0], -1,
                                        card_side_slot(ks.type, 0));
    if (ks.type != kCardTree) {
      v = std::max(v, bidirectional_marginal_vp(d, p, self_s, other_s, ks.species[1], ks.tree_sym[1], -1,
                                                card_side_slot(ks.type, 1)));
    }
    return std::max(0.0f, v);
  };

  std::array<int, kNumCardKinds> opp_known_cnt{};
  float opp_known_plus_maybe_vp = 0.0f, opp_unknown_belief_vp = 0.0f;
  float opp_extra_turn_prob = 0.0f, opp_wipe_prob = 0.0f;
  for (int c = 0; c < kNumCards; ++c) {
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    if (d.hand_known_public[at(opp)][at(c)] == 1) opp_known_cnt[at(k)]++;
    const float w = (d.hand_known_public[at(opp)][at(c)] == 1)
                        ? 1.0f
                        : ((d.hand_maybe_facedown[at(opp)][at(c)] == 1) ? belief.maybe_alive_prob : 0.0f);
    if (w <= 0.0f) continue;
    opp_known_plus_maybe_vp += w * best_kind_bidir_vp(opp, op, me, k);
    const auto& ks = kCardKindSpecs[at(k)];
    const int ns = (ks.type == kCardTree) ? 1 : 2;
    for (int s = 0; s < ns; ++s) {
      const int sp = ks.species[s];
      if (v2_effect_extra_turn(sp, op) || (species_has_tree_bonus(sp) && v2_bonus_extra_turn(sp))) {
        opp_extra_turn_prob = std::min(1.0f, opp_extra_turn_prob + w);
      }
      if (sp == kSpBrownBear || sp == kSpWildBoarFemale) {
        opp_wipe_prob = std::min(1.0f, opp_wipe_prob + w);
      }
    }
  }
  for (int k = 0; k < kNumCardKinds; ++k) {
    const float unk_e = belief.pure_unknown_opp_kind_expected[at(k)];
    if (unk_e > 1e-6f) opp_unknown_belief_vp += unk_e * best_kind_bidir_vp(opp, op, me, k);
  }
  const int opp_pay_reserve =
      (d.current_player == opp && (d.phase == kPhasePay || d.phase == kPhasePickTree))
          ? std::max<int>(0, d.pending_pay_left)
          : 0;
  const int opp_avail_hand = std::max(0, static_cast<int>(d.hand_count[at(opp)]) - opp_pay_reserve);
  const int opp_playable_cards = std::min<int>(opp_avail_hand, opp_tb.rem_turns);
  if (opp_tb.rem_turns <= 0 || opp_avail_hand <= 0) {
    opp_known_plus_maybe_vp = 0.0f;
    opp_unknown_belief_vp = 0.0f;
    if (opp_tb.rem_turns <= 0) {
      opp_extra_turn_prob = 0.0f;
      opp_wipe_prob = 0.0f;
    }
  } else if (d.hand_count[at(opp)] > opp_playable_cards) {
    const float opp_turn_scale = static_cast<float>(opp_playable_cards) / static_cast<float>(d.hand_count[at(opp)]);
    opp_known_plus_maybe_vp *= opp_turn_scale;
    opp_unknown_belief_vp *= opp_turn_scale;
  }
  const float my_budget_hand_vp = me_plan.total_allocated_vp;
  const float opp_raw_hand_vp = opp_known_plus_maybe_vp + opp_unknown_belief_vp;
  const float opp_budget_cap = static_cast<float>(opp_playable_cards) * 6.0f;
  const float opp_budget_hand_vp = std::min(opp_raw_hand_vp * 0.65f, opp_budget_cap);
  const float my_projected_vp = static_cast<float>(d.scores[at(me_p)]) + my_budget_hand_vp +
                                ((d.current_player == me_p) ? pending_card_marginal_vp : 0.0f);
  const float opp_projected_vp = static_cast<float>(d.scores[at(opp)]) + opp_budget_hand_vp +
                                 ((d.current_player == opp) ? pending_card_marginal_vp : 0.0f);

  const float clr_opp1 = clr_plan.opp_top1_vp, clr_opp2 = clr_plan.opp_top2_vp;
  const float clr_my1 = clr_plan.my_top1_vp, clr_my2 = clr_plan.my_top2_vp;

  int eligible_pay_ge_min = 0;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(me_p)][at(c)] == 1 && kPhysicalCards[at(c)].kind >= d.pending_pay_min_kind) {
      eligible_pay_ge_min++;
    }
  }

  const float a_flag = (d.has_alpine != 0) ? 1.0f : 0.0f;
  const float w_flag = (d.has_woodland != 0) ? 1.0f : 0.0f;
  const int playable_pool = d.playable_pool_size();
  const int rem_at_setup = d.removed_at_setup();
  const float in_game_prob =
      static_cast<float>(playable_pool - rem_at_setup) / static_cast<float>(playable_pool);
  const int w1_idx = d.winter1_deck_idx();

  out->reserve(96 * static_cast<std::size_t>(kTokenDim));
  auto push_tok = [&](int tok_type, int entity_id, int anchor_id_1based) -> float* {
    const std::size_t start = out->size();
    out->resize(start + static_cast<std::size_t>(kTokenDim), 0.0f);
    float* t = out->data() + start;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity_id);
    t[2] = static_cast<float>(anchor_id_1based);
    t[3] = static_cast<float>(tok_type);
    return t;
  };

  // --- 1. Global Token ---
  {
    const int g_ent = (psp >= 0) ? (1 + kNumCardKinds + psp) : 0;
    float* t = push_tok(kTokGlobal, g_ent, 1 + kAnchorGlobal);
    float* f = t + kHeaderDim;
    f[0] = static_cast<float>(d.turn_number) / 60.0f;
    f[1] = static_cast<float>(d.deck_size) / 143.0f;
    f[2] = static_cast<float>(d.winter_revealed) / 3.0f;
    f[3] = (d.winter_revealed == 2) ? 1.0f : 0.0f;
    f[4] = static_cast<float>(std::min<int>(d.deck_size, w1_idx)) / static_cast<float>(w1_idx);
    const int burn = estimate_round_deck_burn(d);
    f[5] = hypergeom_winter_end_prob(d.deck_size, d.winter_revealed, burn, w1_idx);
    f[6] = hypergeom_winter_end_prob(d.deck_size, d.winter_revealed, 2 * burn, w1_idx);
    f[7] = hypergeom_winter_end_prob(d.deck_size, d.winter_revealed, 4 * burn, w1_idx);
    if (d.phase >= 0 && d.phase < 9) f[8 + d.phase] = 1.0f;
    f[17] = static_cast<float>(d.pending_pay_left) / 3.0f;
    f[18] = (d.phase == kPhasePay) ? static_cast<float>(d.pending_bonus_ok) : 0.0f;
    f[19] = has_pending_play_again ? 1.0f : 0.0f;
    f[20] = static_cast<float>(d.pending_raccoon_placed + d.pending_mole_draws) / 5.0f;
    f[21] = (d.phase == kPhasePay) ? (static_cast<float>(eligible_pay_ge_min) / 10.0f) : 0.0f;
    f[22] = static_cast<float>(d.pending_take_left) / 3.0f;
    f[23] = (d.pending_take_dest == 0) ? 1.0f : 0.0f;
    f[24] = (d.pending_free_arg == kFreeArgSapling)
                ? 1.0f
                : ((d.pending_free_arg == kFreeArgSqueaker) ? -1.0f : 0.0f);
    if (has_pending_card) {
      if (psym >= 0 && psym < kNumTreeSyms) f[25 + psym] = 1.0f;
      f[35] = 1.0f;
      f[36] = pend_has_bonus ? 1.0f : 0.0f;
      f[37] = (pend_has_bonus && v2_bonus_extra_turn(psp)) ? 1.0f : 0.0f;
      std::array<int, 2> bf{};
      const bool has_bfp = pend_has_bonus && (v2_species_free_args(psp, true, &bf) > v2_species_free_args(psp, false, &bf));
      f[38] = has_bfp ? 1.0f : 0.0f;
      f[39] = pend_has_bonus ? (static_cast<float>(v2_bonus_draws(psp)) / 4.0f) : 0.0f;
      f[40] = std::clamp(pending_card_marginal_vp / 20.0f, -1.0f, 2.0f);
    }
    f[41] = static_cast<float>(d.clearing_count) / 10.0f;
    f[42] = (d.clearing_count >= 8) ? 1.0f : 0.0f;
    f[43] = effective_pending_clearing_wipe ? 1.0f : 0.0f;
    f[44] = std::clamp((clr_opp1 + clr_opp2) / 30.0f, 0.0f, 2.0f);
    f[45] = std::clamp((clr_my1 + clr_my2) / 30.0f, 0.0f, 2.0f);
    f[46] = (d.current_player == me_p) ? 1.0f : -1.0f;
    f[47] = static_cast<float>(d.scores[at(me_p)] - d.scores[at(opp)]) / 100.0f;
    f[48] = static_cast<float>(d.score_tree[at(me_p)] - d.score_tree[at(opp)]) / 50.0f;
    f[49] = static_cast<float>(d.score_top_bot[at(me_p)] - d.score_top_bot[at(opp)]) / 50.0f;
    f[50] = static_cast<float>(d.score_left_right[at(me_p)] - d.score_left_right[at(opp)]) / 50.0f;
    f[51] = static_cast<float>(d.score_cave[at(me_p)] - d.score_cave[at(opp)]) / 20.0f;
    f[52] = std::clamp((my_projected_vp - opp_projected_vp) / 100.0f, -2.0f, 2.0f);
    f[53] = std::clamp(opp_raw_hand_vp / 60.0f, 0.0f, 2.0f);
    f[54] = a_flag;
    f[55] = w_flag;
    f[56] = (!d.has_alpine && !d.has_woodland) ? 1.0f : 0.0f;
    f[57] = (d.has_alpine && !d.has_woodland) ? 1.0f : 0.0f;
    f[58] = (!d.has_alpine && d.has_woodland) ? 1.0f : 0.0f;
    f[59] = (d.has_alpine && d.has_woodland) ? 1.0f : 0.0f;
    f[60] = static_cast<float>(rem_at_setup) / 90.0f;
    f[61] = in_game_prob;

    const int ptg0 = (psp >= 0) ? primary_tag_index(kSpeciesSpecs[at(psp)].tags) : -1;
    if (d.phase == kPhasePay || d.phase == kPhasePickTree) {
      const bool my_act = (d.current_player == me_p);
      const int target_sym = (d.phase == kPhasePay && !pend_has_bonus) ? -1 : psym;
      t[kRelKeyCol] = v2_rel_sym(my_act, target_sym);
      t[kRelLinkCol + 0] = v2_rel_sym(my_act, target_sym);
      if (d.phase == kPhasePickTree) t[kRelLinkCol + 1] = v2_rel_tag(my_act, ptg0);
      t[kRelLinkCol + 2] = v2_rel_tag(my_act, ptg0);
    } else if (d.phase == kPhaseFreePlay || d.phase == kPhaseFreePlayAll) {
      const bool my_act = (d.current_player == me_p);
      const int ftg = (d.pending_free_arg >= 0 && d.pending_free_arg < kNumTags)
                          ? static_cast<int>(d.pending_free_arg)
                          : ((d.pending_free_arg == kFreeArgSqueaker) ? kTagIdxCloven : -1);
      t[kRelKeyCol] = v2_rel_tag(my_act, ftg);
      t[kRelLinkCol + 1] = v2_rel_tag(my_act, ftg);
    }
  }

  // --- 2. Player Tokens ([Me, Opp]) ---
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me_p : opp;
    const auto& s = (idx == 0) ? me : op;
    const auto& other = (idx == 0) ? op : me;
    float* t = push_tok(kTokPlayer, 0, 0);
    float* f = t + kHeaderDim;
    f[0] = static_cast<float>(d.hand_count[at(p)]) / 10.0f;
    f[1] = (d.hand_count[at(p)] == 9) ? 1.0f : 0.0f;
    f[2] = (d.hand_count[at(p)] >= kHandLimit) ? 1.0f : 0.0f;
    f[3] = std::clamp(((idx == 0) ? my_budget_hand_vp : opp_budget_hand_vp) / 60.0f, 0.0f, 2.0f);
    f[4] = static_cast<float>(d.scores[at(p)]) / 250.0f;
    f[5] = static_cast<float>(d.cave_count[at(p)]) / 15.0f;
    f[6] = static_cast<float>(s.effective_trees - other.effective_trees) / 10.0f;
    f[7] = static_cast<float>(s.eff_tree_species[at(kSpLinden)] - other.eff_tree_species[at(kSpLinden)]) / 5.0f;
    f[8] = static_cast<float>(s.distinct_real_trees) / 8.0f;
    f[9] = static_cast<float>(s.distinct_butterflies) / 7.0f;
    f[10] = static_cast<float>(s.safe_open_tb + s.safe_open_lr) / 20.0f;
    f[11] = (idx == 0) ? 1.0f : -1.0f;
    std::array<int, kNumTreeSyms> sym_counts{};
    for (int i = 0; i < kNumRealTrees; ++i) sym_counts[at(i)] = s.eff_tree_species[at(i)];
    for (int tr_i = 0; tr_i < d.tree_count[at(p)]; ++tr_i) {
      if (!is_shrub_species(d.tree_species[at(p)][at(tr_i)])) continue;
      const int fcid = d.tree_faceup_card[at(p)][at(tr_i)];
      if (fcid < 0) continue;
      const int tsym = kCardKindSpecs[at(kPhysicalCards[at(fcid)].kind)].tree_sym[0];
      if (tsym >= 0 && tsym < kNumTreeSyms) sym_counts[at(tsym)]++;
    }
    for (int i = 0; i < kNumRealTrees; ++i) {
      f[12 + i] = static_cast<float>(sym_counts[at(i)]) / 5.0f;
      f[22 + i] = (s.species_counts[at(i)] > 0) ? 1.0f : 0.0f;
    }
    for (int i = 0; i < 8; ++i) f[32 + i] = static_cast<float>(s.draw_engines[at(i)]) / 2.0f;
    for (int tg = kTagIdxTree; tg <= kTagIdxShrub; ++tg) {
      f[40 + tg] = static_cast<float>(s.tag_counts[at(tg)]) / 10.0f;
    }
    f[54] = a_flag;
    f[55] = w_flag;
    f[56] = in_game_prob;
  }

  std::array<int, kNumTreeSyms> my_first_tree_of_sym;
  my_first_tree_of_sym.fill(-1);
  std::array<int, kNumTreeSyms> opp_first_tree_of_sym;
  opp_first_tree_of_sym.fill(-1);
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me_p : opp;
    auto& first_arr = (idx == 0) ? my_first_tree_of_sym : opp_first_tree_of_sym;
    for (int tr_i = 0; tr_i < d.tree_count[at(p)]; ++tr_i) {
      const int tsp = d.tree_species[at(p)][at(tr_i)];
      int tsym = (tsp >= 0 && tsp < kNumRealTrees) ? tsp : -1;
      if (is_shrub_species(tsp)) {
        const int fcid = d.tree_faceup_card[at(p)][at(tr_i)];
        if (fcid >= 0) tsym = kCardKindSpecs[at(kPhysicalCards[at(fcid)].kind)].tree_sym[0];
      }
      if (tsym >= 0 && tsym < kNumTreeSyms && first_arr[at(tsym)] < 0) {
        first_arr[at(tsym)] = tr_i;
      }
    }
  }

  // --- 3. Belief Token ---
  {
    float* t = push_tok(kTokBelief, 0, 0);
    float* f = t + kHeaderDim;
    f[0] = static_cast<float>(belief.known_opp_count) / 10.0f;
    f[1] = static_cast<float>(belief.maybe_facedown_opp_count) / 10.0f;
    f[2] = static_cast<float>(belief.pure_unknown_opp_count) / 10.0f;
    f[3] = static_cast<float>(belief.unseen_non_winter) / 230.0f;
    f[4] = std::clamp(opp_known_plus_maybe_vp / 50.0f, 0.0f, 2.0f);
    f[5] = std::clamp(opp_unknown_belief_vp / 50.0f, 0.0f, 2.0f);

    std::array<float, kNumTreeSyms> exp_opp_sym{};
    std::array<float, kNumTags> exp_opp_tag{};
    std::array<float, kNumTags> exp_deck_tag{};
    int unseen_squeakers = 0, unseen_wolves = 0, unseen_deer = 0;
    int unseen_alpine = 0, unseen_woodland = 0;
    for (int k = 0; k < kNumCardKinds; ++k) {
      const auto& ks = kCardKindSpecs[at(k)];
      const float ok_e = belief.used_neural_posterior
                             ? belief.opp_kind_expected[at(k)]
                             : (belief.maybe_opp_kind_expected[at(k)] + belief.pure_unknown_opp_kind_expected[at(k)] +
                                std::max(0.0f, belief.opp_kind_expected[at(k)] - belief.maybe_opp_kind_expected[at(k)] -
                                                   belief.pure_unknown_opp_kind_expected[at(k)]));
      const float dk_e = belief.deck_kind_expected[at(k)];
      const int uk_c = belief.unseen_kind_count[at(k)];
      if (is_alpine_kind(k)) unseen_alpine += uk_c;
      if (is_woodland_kind(k)) unseen_woodland += uk_c;
      const int ns = (ks.type == kCardTree) ? 1 : 2;
      const float w = (ns == 1) ? 1.0f : 0.5f;
      bool has_sq = false, has_wf = false, has_dr = false;
      for (int s = 0; s < ns; ++s) {
        const int sp = ks.species[s];
        const int sym = ks.tree_sym[s];
        if (sym >= 0 && sym < kNumTreeSyms) exp_opp_sym[at(sym)] += w * ok_e;
        const std::uint16_t tm = kSpeciesSpecs[at(sp)].tags;
        for (int tg = kTagIdxTree; tg <= kTagIdxShrub; ++tg) {
          if (tm & (1u << tg)) {
            exp_opp_tag[at(tg)] += w * ok_e;
            exp_deck_tag[at(tg)] += w * dk_e;
          }
        }
        if (is_squeaker_species(sp)) has_sq = true;
        if (sp == kSpWolf) has_wf = true;
        if (tm & kTagDeer) has_dr = true;
      }
      if (has_sq) unseen_squeakers += uk_c;
      if (has_wf) unseen_wolves += uk_c;
      if (has_dr) unseen_deer += uk_c;
    }
    for (int i = 0; i < kNumTreeSyms; ++i) f[6 + i] = exp_opp_sym[at(i)] / 4.0f;
    for (int tg = kTagIdxTree; tg <= kTagIdxShrub; ++tg) {
      f[16 + tg] = exp_opp_tag[at(tg)] / 4.0f;
      f[30 + tg] = exp_deck_tag[at(tg)] / 25.0f;
    }
    const auto& opp_tk_tags = tr_eff->taken_tags()[at(opp)];
    const auto& opp_pd_tags = tr_eff->paid_tags()[at(opp)];
    const auto& opp_pd_syms = tr_eff->paid_syms()[at(opp)];
    int tk1 = 0, tk2 = 0, pd_s1 = 0, pd_s2 = 0, pd_t1 = 0;
    for (int tg = kTagIdxTree; tg <= kTagIdxShrub; ++tg) {
      const int v = opp_tk_tags[at(tg)];
      if (v > tk1) { tk2 = tk1; tk1 = v; } else if (v > tk2) tk2 = v;
      if (opp_pd_tags[at(tg)] > pd_t1) pd_t1 = opp_pd_tags[at(tg)];
    }
    for (int s = 0; s < kNumTreeSyms; ++s) {
      const int v = opp_pd_syms[at(s)];
      if (v > pd_s1) { pd_s2 = pd_s1; pd_s1 = v; } else if (v > pd_s2) pd_s2 = v;
    }
    const float tk_den = static_cast<float>(std::max(1, tr_eff->clearing_takes()[at(opp)]));
    const float pd_den = static_cast<float>(std::max(1, tr_eff->paid_cards()[at(opp)]));
    f[44] = std::min(1.0f, static_cast<float>(tk1) / tk_den);
    f[45] = std::min(1.0f, static_cast<float>(tk2) / tk_den);
    f[46] = std::min(1.0f, static_cast<float>(pd_s1) / pd_den);
    f[47] = std::min(1.0f, static_cast<float>( std::max(pd_s2, pd_t1 / 2) ) / pd_den);
    f[48] = opp_extra_turn_prob;
    f[49] = opp_wipe_prob;
    f[50] = static_cast<float>(op.active_draw_engines - me.active_draw_engines) / 5.0f;
    f[51] = static_cast<float>(unseen_squeakers) / 4.0f;
    f[52] = static_cast<float>(unseen_wolves) / 4.0f;
    f[53] = static_cast<float>(unseen_deer) / 12.0f;
    f[54] = a_flag;
    f[55] = w_flag;
    f[56] = in_game_prob;
    f[57] = static_cast<float>(unseen_alpine) / 36.0f;
    f[58] = static_cast<float>(unseen_woodland) / 36.0f;
    f[59] = static_cast<float>(belief.unseen_non_winter) / static_cast<float>(playable_pool);

    int top_tg0 = -1, top_tg1 = -1, top_sym = -1;
    float best_t0 = 0.05f, best_t1 = 0.05f, best_s0 = 0.05f;
    for (int tg = kTagIdxTree; tg <= kTagIdxShrub; ++tg) {
      if (exp_opp_tag[at(tg)] > best_t0) {
        best_t1 = best_t0; top_tg1 = top_tg0;
        best_t0 = exp_opp_tag[at(tg)]; top_tg0 = tg;
      } else if (exp_opp_tag[at(tg)] > best_t1) {
        best_t1 = exp_opp_tag[at(tg)]; top_tg1 = tg;
      }
    }
    for (int s = 0; s < kNumTreeSyms; ++s) {
      if (exp_opp_sym[at(s)] > best_s0) { best_s0 = exp_opp_sym[at(s)]; top_sym = s; }
    }
    t[kRelKeyCol] = v2_rel_sym(false, top_sym);
    t[kRelLinkCol + 0] = v2_rel_tag(false, top_tg0);
    t[kRelLinkCol + 1] = v2_rel_tag(false, top_tg1);
    t[kRelLinkCol + 2] = v2_rel_sym(false, top_sym);
    const int opp_top_slot = (top_sym >= 0) ? opp_first_tree_of_sym[at(top_sym)] : -1;
    if (opp_top_slot >= 0) {
      t[kRelLinkCol + 3] = v2_rel_slot(false, opp_top_slot);
    } else if (d.tree_count[at(opp)] > 0) {
      t[kRelLinkCol + 3] = v2_rel_slot(false, 0);
    }
  }

  std::array<int, kNumCardKinds> hand_suffix_ge{};
  auto emit_card_tok = [&](bool in_hand, int k, int cid, int copies, float pub_or_filter_flag) {
    const auto& ks = kCardKindSpecs[at(k)];
    float* t = push_tok(in_hand ? kTokHandCard : kTokClearingCard, 1 + k,
                        1 + (in_hand ? kAnchorHandBase : kAnchorClearingBase) + k);
    float* f = t + kHeaderDim;
    if (ks.type == kCardTree) f[0] = 1.0f;
    else if (ks.type == kCardVertical) f[1] = 1.0f;
    else if (ks.type == kCardHorizontal) f[2] = 1.0f;
    f[3] = static_cast<float>(copies) / 4.0f;
    f[4] = pub_or_filter_flag;
    if (in_hand) {
      const bool free_phase_me =
          (d.current_player == me_p) && (d.phase == kPhaseFreePlay || d.phase == kPhaseFreePlayAll);
      const auto side_eff_cost = [&](int s) -> int {
        const int sp = ks.species[s];
        if (sp < 0) return 99;
        const bool fm = free_phase_me && v2_matches_free_arg(sp, d.pending_free_arg) &&
                        (d.phase != kPhaseFreePlayAll || d.pending_free_arg != kFreeArgSapling ||
                         v2_kind_vole_allowed(d, me_p, k));
        return fm ? 0 : kSpeciesSpecs[at(sp)].cost;
      };
      const int min_eff_cost =
          (ks.type == kCardTree) ? side_eff_cost(0) : std::min(side_eff_cost(0), side_eff_cost(1));
      const int real_tree_flip = (ks.type == kCardTree && ks.species[0] >= 0 && ks.species[0] < kNumRealTrees) ? 1 : 0;
      f[5] = (d.clearing_count + min_eff_cost + real_tree_flip >= kClearingLimit) ? 1.0f : 0.0f;
    } else {
      f[5] = (d.clearing_count + 1 >= kClearingLimit) ? 1.0f : 0.0f;
    }

    v2_write_card_side(f + 6, d, me_p, me, op, me_plan, clr_plan, cid, ks.type, 0, in_hand,
                       clearing_will_survive);
    if (ks.type != kCardTree) {
      v2_write_card_side(f + 28, d, me_p, me, op, me_plan, clr_plan, cid, ks.type, 1, in_hand,
                         clearing_will_survive);
    }

    const SlotPos sl0 = card_side_slot(ks.type, 0);
    float op_vp = bidirectional_marginal_vp(d, opp, op, me, ks.species[0], ks.tree_sym[0], -1, sl0);
    if (ks.type != kCardTree) {
      const SlotPos sl1 = card_side_slot(ks.type, 1);
      op_vp = std::max(op_vp, bidirectional_marginal_vp(d, opp, op, me, ks.species[1], ks.tree_sym[1], -1, sl1));
    }
    const bool pay_phase = (in_hand && d.current_player == me_p && d.phase == kPhasePay);
    const bool raccoon_phase = (in_hand && d.current_player == me_p && d.phase == kPhaseRaccoon);
    const bool pay_legal =
        (pay_phase && k >= d.pending_pay_min_kind && hand_suffix_ge[at(k)] >= d.pending_pay_left) ||
        (raccoon_phase && k >= d.raccoon_min_kind[at(me_p)]);
    const bool side0_plan = in_hand ? me_plan.allocated[at(k)][0] : clr_plan.me_side_ok[at(k)][0];
    const bool side1_plan = (ks.type != kCardTree) &&
                            (in_hand ? me_plan.allocated[at(k)][1] : clr_plan.me_side_ok[at(k)][1]);
    const bool in_budget_plan = side0_plan || side1_plan;

    f[50] = (pay_phase && pay_legal && pend_has_bonus && d.pending_bonus_ok == 1 && card_has_tree_sym(cid, psym))
                ? 1.0f
                : 0.0f;
    f[51] = pay_legal ? 1.0f : 0.0f;
    if (in_hand) {
      f[52] = in_budget_plan ? std::clamp(std::max(0.0f, me_plan.kind_best_vp[at(k)]) / 25.0f, 0.0f, 2.5f) : 0.0f;
      const bool hand_feed_risk =
          (d.current_player == me_p) && clr_plan.opp_can_draft_and_play &&
          ((d.phase == kPhasePay) ? (k >= d.pending_pay_min_kind && clearing_will_survive) : (d.clearing_count < 9));
      const float opp_hand9_scale = (d.hand_count[at(opp)] == 9) ? 0.35f : 1.0f;
      f[53] = hand_feed_risk ? (opp_hand9_scale * std::clamp(std::max(0.0f, op_vp) / 20.0f, 0.0f, 2.0f)) : 0.0f;
    } else {
      const float real_clr_my_vp = in_budget_plan ? std::max(0.0f, clr_plan.me_kind_vp[at(k)]) : 0.0f;
      const float real_clr_op_vp = clr_plan.opp_allowed[at(k)] ? std::max(0.0f, clr_plan.opp_kind_vp[at(k)]) : 0.0f;
      f[52] = std::clamp((real_clr_my_vp + real_clr_op_vp) / 25.0f, 0.0f, 2.5f);
      f[53] = clr_plan.opp_allowed[at(k)] ? std::clamp(real_clr_op_vp / 20.0f, 0.0f, 2.0f) : 0.0f;
    }
    f[54] = (!is_alpine_kind(k) && !is_woodland_kind(k)) ? 1.0f : 0.0f;
    f[55] = is_alpine_kind(k) ? 1.0f : 0.0f;
    f[56] = is_woodland_kind(k) ? 1.0f : 0.0f;
    f[57] = side0_plan ? 1.0f : 0.0f;
    f[58] = side1_plan ? 1.0f : 0.0f;
    f[59] = in_budget_plan ? 1.0f : 0.0f;
    f[60] = (!in_hand && clr_plan.opp_allowed[at(k)]) ? 1.0f : 0.0f;

    const int sp0 = ks.species[0];
    const int sp1 = (ks.type != kCardTree) ? ks.species[1] : -1;
    const int tg0 = primary_tag_index(kSpeciesSpecs[at(sp0)].tags);
    const int tg1 = (sp1 >= 0) ? primary_tag_index(kSpeciesSpecs[at(sp1)].tags)
                               : secondary_tag_index(kSpeciesSpecs[at(sp0)].tags, tg0);
    t[kRelKeyCol] = v2_rel_sym(true, ks.tree_sym[0]);
    t[kRelLinkCol + 0] = v2_rel_sym(true, (sp1 >= 0) ? ks.tree_sym[1] : ks.tree_sym[0]);
    if (in_hand) {
      const int syn0 = species_synergy_target_tag(sp0);
      const int syn1 = (sp1 >= 0) ? species_synergy_target_tag(sp1) : -1;
      const int sym1_slot = (sp1 >= 0 && ks.tree_sym[1] >= 0 && ks.tree_sym[1] != ks.tree_sym[0])
                                ? my_first_tree_of_sym[at(ks.tree_sym[1])]
                                : -1;
      const std::array<float, 5> cands = {
          v2_rel_tag(true, tg0),
          v2_rel_tag(true, tg1),
          v2_rel_tag(true, syn0),
          v2_rel_tag(true, syn1),
          v2_rel_slot(true, sym1_slot),
      };
      int nlink = 1;
      for (float v : cands) {
        if (v <= 0.0f) continue;
        bool dup = false;
        for (int j = 1; j < nlink; ++j) {
          if (t[kRelLinkCol + j] == v) {
            dup = true;
            break;
          }
        }
        if (!dup && nlink < kRelLinkCount) {
          t[kRelLinkCol + nlink++] = v;
        }
      }
    } else {
      t[kRelLinkCol + 1] = v2_rel_tag(true, tg0);
      t[kRelLinkCol + 2] = v2_rel_tag(true, tg1);
      int opp_slot = (ks.tree_sym[0] >= 0 && ks.tree_sym[0] < kNumTreeSyms)
                         ? opp_first_tree_of_sym[at(ks.tree_sym[0])]
                         : -1;
      if (opp_slot < 0 && sp1 >= 0 && ks.tree_sym[1] >= 0 && ks.tree_sym[1] < kNumTreeSyms) {
        opp_slot = opp_first_tree_of_sym[at(ks.tree_sym[1])];
      }
      t[kRelLinkCol + 3] = (opp_slot >= 0) ? v2_rel_slot(false, opp_slot)
                                           : v2_rel_sym(false, ks.tree_sym[0]);
      t[kRelLinkCol + 4] = v2_rel_tag(false, tg0);
    }
  };

  // --- 4. HandCard & 5. ClearingCard Tokens ---
  std::array<int, kNumTreeSyms> side1_partner_sym0;
  side1_partner_sym0.fill(-1);
  std::array<int, kNumCardKinds> hand_copies{}, clr_copies{};
  {
    std::array<int, kNumCardKinds> first_cid;
    std::array<float, kNumCardKinds> pub_flag;
    first_cid.fill(-1);
    pub_flag.fill(0.0f);
    for (int c = 0; c < kNumCards; ++c) {
      if (d.hand_cards[at(me_p)][at(c)] != 1) continue;
      const int k = kPhysicalCards[at(c)].kind;
      if (k < 0) continue;
      if (first_cid[at(k)] < 0) first_cid[at(k)] = c;
      hand_copies[at(k)]++;
      if (d.hand_known_public[at(me_p)][at(c)] == 1) pub_flag[at(k)] = 1.0f;
      else if (d.hand_maybe_facedown[at(me_p)][at(c)] == 1 && pub_flag[at(k)] < 0.5f) pub_flag[at(k)] = 0.5f;
      const auto& ks = kCardKindSpecs[at(k)];
      if (ks.type != kCardTree && ks.tree_sym[1] >= 0 && ks.tree_sym[1] != ks.tree_sym[0] &&
          ks.tree_sym[0] >= 0 && side1_partner_sym0[at(ks.tree_sym[1])] < 0) {
        side1_partner_sym0[at(ks.tree_sym[1])] = ks.tree_sym[0];
      }
    }
    int suf_run = 0;
    for (int k = kNumCardKinds - 1; k >= 0; --k) {
      suf_run += hand_copies[at(k)];
      hand_suffix_ge[at(k)] = suf_run;
    }
    for (int k = 0; k < kNumCardKinds; ++k) {
      if (first_cid[at(k)] >= 0) emit_card_tok(true, k, first_cid[at(k)], hand_copies[at(k)], pub_flag[at(k)]);
    }
  }
  {
    std::array<int, kNumCardKinds> first_cid;
    first_cid.fill(-1);
    for (int c = 0; c < kNumCards; ++c) {
      if (d.clearing[at(c)] != 1) continue;
      const int k = kPhysicalCards[at(c)].kind;
      if (k < 0) continue;
      if (first_cid[at(k)] < 0) first_cid[at(k)] = c;
      clr_copies[at(k)]++;
    }
    for (int k = 0; k < kNumCardKinds; ++k) {
      if (first_cid[at(k)] < 0) continue;
      const float filt = card_matches_take_filter(first_cid[at(k)], d.pending_take_filter) ? 1.0f : 0.0f;
      emit_card_tok(false, k, first_cid[at(k)], clr_copies[at(k)], filt);
    }
  }

  // --- 6. ForestTree Tokens ---
  for (int idx = 0; idx < 2; ++idx) {
    const bool is_me = (idx == 0);
    const int p = is_me ? me_p : opp;
    const auto& s_self = is_me ? me : op;
    const auto& s_other = is_me ? op : me;
    for (int tr_i = 0; tr_i < d.tree_count[at(p)]; ++tr_i) {
      const int tsp = d.tree_species[at(p)][at(tr_i)];
      const bool real_tree = is_real_tree_species(tsp);
      float* t = push_tok(kTokForestTree, 1 + kNumCardKinds + tsp, is_me ? (1 + kAnchorTreeBase + tr_i) : 0);
      float* f = t + kHeaderDim;
      const int tc = d.slot_top_count[at(p)][at(tr_i)];
      const int bc = d.slot_bot_count[at(p)][at(tr_i)];
      const int lc = d.slot_left_count[at(p)][at(tr_i)];
      const int rc = d.slot_right_count[at(p)][at(tr_i)];
      const int attached = tc + bc + lc + rc;
      int tsym = -1;
      if (tsp >= 0 && tsp < kNumRealTrees) {
        f[tsp] = 1.0f;
        tsym = tsp;
      } else if (is_shrub_species(tsp)) {
        f[10 + (tsp - kSpBlackthorn)] = 1.0f;
        const int fcid = d.tree_faceup_card[at(p)][at(tr_i)];
        if (fcid >= 0) tsym = kCardKindSpecs[at(kPhysicalCards[at(fcid)].kind)].tree_sym[0];
        if (tsym >= 0 && tsym < kNumTreeSyms) f[tsym] = 1.0f;
      } else {
        f[13] = 1.0f;
      }
      f[14] = static_cast<float>(tc) / 4.0f;
      f[15] = static_cast<float>(bc) / 2.0f;
      f[16] = static_cast<float>(lc) / 4.0f;
      f[17] = static_cast<float>(rc) / 4.0f;
      f[18] = (tc == 0) ? 1.0f : 0.0f;
      f[19] = (bc == 0) ? 1.0f : 0.0f;
      f[20] = (lc == 0) ? 1.0f : 0.0f;
      f[21] = (rc == 0) ? 1.0f : 0.0f;

      bool has_polecat = false, has_dormouse = false, has_bat = false, top_bfly = false;
      bool has_urtica = false, has_toad = false, has_hare = false;
      int bee_cnt = 0;
      for (int i = 0; i < tc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_top_cards[at(p)][at(tr_i)][at(i)])].kind)].species[0];
        if (species_has_tag(sp, kTagButterfly)) top_bfly = true;
      }
      for (int i = 0; i < bc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_bot_cards[at(p)][at(tr_i)][at(i)])].kind)].species[1];
        if (sp == kSpCommonToad) has_toad = true;
        if (sp == kSpUrtica) has_urtica = true;
      }
      for (int i = 0; i < lc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_left_cards[at(p)][at(tr_i)][at(i)])].kind)].species[0];
        if (sp == kSpEuropeanPolecat) has_polecat = true;
        if (sp == kSpEuropeanFatDormouse) has_dormouse = true;
        if (species_has_tag(sp, kTagBat)) has_bat = true;
        if (sp == kSpVioletCarpenterBee) bee_cnt++;
        if (sp == kSpEuropeanHare) has_hare = true;
      }
      for (int i = 0; i < rc; ++i) {
        const int sp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_right_cards[at(p)][at(tr_i)][at(i)])].kind)].species[1];
        if (sp == kSpEuropeanPolecat) has_polecat = true;
        if (sp == kSpEuropeanFatDormouse) has_dormouse = true;
        if (species_has_tag(sp, kTagBat)) has_bat = true;
        if (sp == kSpVioletCarpenterBee) bee_cnt++;
        if (sp == kSpEuropeanHare) has_hare = true;
      }
      const bool full_4 = (real_tree && tc > 0 && bc > 0 && lc > 0 && rc > 0);
      f[22] = has_polecat ? 1.0f : 0.0f;
      f[23] = has_dormouse ? 1.0f : 0.0f;
      f[24] = has_bat ? 1.0f : 0.0f;
      f[25] = top_bfly ? 1.0f : 0.0f;
      f[26] = (tc > 0 && !top_bfly) ? 1.0f : 0.0f;
      f[27] = has_urtica ? 1.0f : 0.0f;
      f[28] = (bee_cnt > 0) ? 1.0f : 0.0f;
      f[29] = has_toad ? 1.0f : 0.0f;
      f[30] = has_hare ? 1.0f : 0.0f;
      f[31] = (attached == 0) ? 1.0f : 0.0f;
      f[32] = full_4 ? 1.0f : 0.0f;
      f[33] = static_cast<float>(1 + (real_tree ? bee_cnt : 0)) / 3.0f;
      f[34] = static_cast<float>(attached) / 8.0f;
      f[35] = static_cast<float>(realized_tree_card_on_board_vp(d, p, s_self, s_other, tr_i)) / 20.0f;
      f[36] = is_me ? 1.0f : -1.0f;

      bool pick_can_place = false;
      if (is_me && d.current_player == me_p && d.phase == kPhasePickTree && has_pending_card) {
        pick_can_place = can_place_on_tree(d, p, tr_i, psp, pslot);
        f[37] = pick_can_place ? 1.0f : 0.0f;
        if (pick_can_place) {
          const float inv_m = 1.0f / static_cast<float>(std::max(1, pick_eligible_trees));
          f[38] = inv_m * std::clamp(bidirectional_marginal_vp(d, p, me, op, psp, psym, tr_i, pslot) / 20.0f, -1.0f, 2.0f);
          f[39] = (has_polecat && attached == 1) ? 1.0f : 0.0f;
          const int ntc = tc + (pslot == kSlotTop ? 1 : 0);
          const int nbc = bc + (pslot == kSlotBottom ? 1 : 0);
          const int nlc = lc + (pslot == kSlotLeft ? 1 : 0);
          const int nrc = rc + (pslot == kSlotRight ? 1 : 0);
          f[40] = (real_tree && !full_4 && ntc > 0 && nbc > 0 && nlc > 0 && nrc > 0) ? 1.0f : 0.0f;
        }
        f[41] = (psp == kSpChaffinch && tsp == kSpBeech) ? 1.0f : 0.0f;
        f[42] = (psp == kSpRedSquirrel && tsp == kSpOak) ? 1.0f : 0.0f;
        f[43] = (psp == kSpCommonNightingale && is_shrub_species(tsp)) ? 1.0f : 0.0f;
        f[44] = (real_tree && ((psp == kSpEuropeanFatDormouse && has_bat) ||
                               (species_has_tag(psp, kTagBat) && has_dormouse))) ? 1.0f : 0.0f;
        f[45] = (psp == kSpEuropeanPolecat && attached == 0) ? 1.0f : 0.0f;
      }

      t[kRelKeyCol] = v2_rel_slot(is_me, tr_i);
      t[kRelLinkCol + 0] = v2_rel_sym(is_me, tsym);
      t[kRelLinkCol + 1] = v2_rel_tag(is_me, is_shrub_species(tsp) ? kTagIdxShrub : kTagIdxTree);
      t[kRelLinkCol + 2] = (is_me && d.phase == kPhasePickTree && pick_can_place) ? v2_rel_sym(true, psym) : 0.0f;
      t[kRelLinkCol + 3] = has_bat ? v2_rel_tag(is_me, kTagIdxBat) : 0.0f;
      t[kRelLinkCol + 4] = (is_me && tsym >= 0 && side1_partner_sym0[at(tsym)] >= 0)
                               ? v2_rel_sym(true, side1_partner_sym0[at(tsym)])
                               : 0.0f;
    }
  }

  // --- 7. ForestDweller Tokens ---
  std::array<int, kNumCardKinds> hand_clr_me_counts{}, live_me_counts{};
  std::array<int, kNumCardKinds> clr_opp_known_counts{}, live_opp_counts{};
  for (int k = 0; k < kNumCardKinds; ++k) {
    hand_clr_me_counts[at(k)] = hand_copies[at(k)] + clr_copies[at(k)];
    live_me_counts[at(k)] = hand_clr_me_counts[at(k)] + belief.unseen_kind_count[at(k)];
    clr_opp_known_counts[at(k)] = clr_copies[at(k)] + opp_known_cnt[at(k)];
    live_opp_counts[at(k)] = clr_opp_known_counts[at(k)] + belief.unseen_kind_count[at(k)];
  }
  for (int idx = 0; idx < 2; ++idx) {
    const bool is_me = (idx == 0);
    const int p = is_me ? me_p : opp;
    const auto& s_self = is_me ? me : op;
    const auto& s_other = is_me ? op : me;
    for (int tr_i = 0; tr_i < d.tree_count[at(p)]; ++tr_i) {
      const int tsp = d.tree_species[at(p)][at(tr_i)];
      const int tc = d.slot_top_count[at(p)][at(tr_i)];
      const int bc = d.slot_bot_count[at(p)][at(tr_i)];
      const int lc = d.slot_left_count[at(p)][at(tr_i)];
      const int rc = d.slot_right_count[at(p)][at(tr_i)];
      const bool p_full4 = (is_real_tree_species(tsp) && tc > 0 && bc > 0 && lc > 0 && rc > 0);
      bool p_bat = false, p_polecat = false;
      for (int i = 0; i < lc; ++i) {
        const int lsp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_left_cards[at(p)][at(tr_i)][at(i)])].kind)].species[0];
        if (species_has_tag(lsp, kTagBat)) p_bat = true;
        if (lsp == kSpEuropeanPolecat) p_polecat = true;
      }
      for (int i = 0; i < rc; ++i) {
        const int rsp = kCardKindSpecs[at(kPhysicalCards[at(d.slot_right_cards[at(p)][at(tr_i)][at(i)])].kind)].species[1];
        if (species_has_tag(rsp, kTagBat)) p_bat = true;
        if (rsp == kSpEuropeanPolecat) p_polecat = true;
      }

      auto emit_dweller = [&](int cid, int side, SlotPos slot) {
        const int k = kPhysicalCards[at(cid)].kind;
        const int sp = kCardKindSpecs[at(k)].species[side];
        const int sym = kCardKindSpecs[at(k)].tree_sym[side];
        float* t = push_tok(kTokForestDweller, 1 + kNumCardKinds + sp, 0);
        float* f = t + kHeaderDim;
        if (slot >= kSlotTop && slot <= kSlotRight) f[static_cast<int>(slot)] = 1.0f;
        if (tsp >= 0 && tsp < kNumRealTrees) f[4] = 1.0f;
        else if (is_shrub_species(tsp)) f[5] = 1.0f;
        else f[6] = 1.0f;
        if (sym >= 0 && sym < kNumTreeSyms) f[7 + sym] = 1.0f;
        const std::uint16_t tm = kSpeciesSpecs[at(sp)].tags;
        for (int tg = kTagIdxTree; tg <= kTagIdxShrub; ++tg) {
          if (tm & (1u << tg)) f[17 + tg] = 1.0f;
        }
        if (sp == kSpChanterelle) f[31] = 1.0f;
        else if (sp == kSpPennyBun) f[32] = 1.0f;
        else if (sp == kSpFlyAgaric) f[33] = 1.0f;
        else if (sp == kSpParasolMushroom) f[34] = 1.0f;
        else if (sp == kSpCraterellusCornucopiodes) f[35] = 1.0f;
        else if (sp == kSpSambucus) f[36] = 1.0f;
        else if (sp == kSpCommonHazel) f[37] = 1.0f;
        else if (sp == kSpBlackthorn) f[38] = 1.0f;

        f[39] = std::clamp(actual_dweller_on_board_vp(d, p, s_self, s_other, tr_i, sp, sym) / 20.0f, 0.0f, 2.0f);
        const float syn_decay = std::clamp(static_cast<float>(is_me ? me_plan.tb.rem_turns : opp_tb.rem_turns) / 4.0f,
                                           0.0f, 1.0f);
        const float base_up = v2_future_synergy_upside(sp, s_self);
        float eff_up = 0.0f;
        if (base_up > 0.0f) {
          int hc_partners = 0;
          const int total_partners = v2_count_live_partners(
              sp, sym, s_self, is_me ? live_me_counts : live_opp_counts,
              is_me ? hand_clr_me_counts : clr_opp_known_counts, &hc_partners);
          if (total_partners > 0) {
            const int unseen_partners = std::max(0, total_partners - hc_partners);
            const float avail_factor =
                std::min(1.0f, static_cast<float>(hc_partners) + 0.5f * static_cast<float>(unseen_partners));
            const int dup_copies = std::max(1, s_self.species_counts[at(sp)]);
            eff_up = (base_up * avail_factor) / static_cast<float>(dup_copies);
          }
        }
        f[40] = syn_decay * (eff_up / 15.0f);
        f[41] = (sp == kSpUrtica) ? 1.0f : 0.0f;
        f[42] = (sp == kSpVioletCarpenterBee) ? 1.0f : 0.0f;
        f[43] = p_full4 ? 1.0f : 0.0f;
        f[44] = p_bat ? 1.0f : 0.0f;
        f[45] = p_polecat ? 1.0f : 0.0f;
        f[46] = is_me ? 1.0f : -1.0f;
        if (tsp >= 0 && tsp < kNumRealTrees) f[47 + tsp] = 1.0f;
        f[57] = is_shrub_species(tsp) ? 1.0f : 0.0f;

        const int tg0 = primary_tag_index(tm);
        const int tg1 = secondary_tag_index(tm, tg0);
        t[kRelKeyCol] = v2_rel_tag(is_me, tg0);
        t[kRelLinkCol + 0] = v2_rel_slot(is_me, tr_i);
        t[kRelLinkCol + 1] = v2_rel_sym(is_me, sym);
        t[kRelLinkCol + 2] = v2_rel_tag(is_me, tg1);
        t[kRelLinkCol + 3] = v2_rel_tag(is_me, species_synergy_target_tag(sp));
      };

      for (int i = 0; i < tc; ++i) emit_dweller(d.slot_top_cards[at(p)][at(tr_i)][at(i)], 0, kSlotTop);
      for (int i = 0; i < bc; ++i) emit_dweller(d.slot_bot_cards[at(p)][at(tr_i)][at(i)], 1, kSlotBottom);
      for (int i = 0; i < lc; ++i) emit_dweller(d.slot_left_cards[at(p)][at(tr_i)][at(i)], 0, kSlotLeft);
      for (int i = 0; i < rc; ++i) emit_dweller(d.slot_right_cards[at(p)][at(tr_i)][at(i)], 1, kSlotRight);
    }
  }
}

}  // namespace board_ai::forestshuffle
