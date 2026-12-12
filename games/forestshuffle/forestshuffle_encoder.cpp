#include "forestshuffle_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "forestshuffle_belief.h"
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
  f[28] = std::clamp(fast_species_value(me, opp, d, persp, sp0, ks.tree_sym[0]) / 20.0f, -1.0f, 2.0f);
  if (ks.type == kCardTree) {
    f[29] = (d.tree_count[at(persp)] < kMaxTreesPerPlayer &&
             (!in_hand || d.hand_count[at(persp)] - 1 >= kSpeciesSpecs[at(sp0)].cost)) ? 1.0f : 0.0f;
  } else {
    f[29] = has_eligible_tree(d, persp, sp0, card_side_slot(ks.type, 0)) ? 1.0f : 0.0f;
  }
  f[30] = is_shrub_species(sp0) ? 1.0f : 0.0f;

  if (ks.type != kCardTree) {
    const int sp1 = ks.species[1];
    f[31] = static_cast<float>(kSpeciesSpecs[at(sp1)].cost) / 3.0f;
    f[32] = std::clamp(fast_species_value(me, opp, d, persp, sp1, ks.tree_sym[1]) / 20.0f, -1.0f, 2.0f);
    f[33] = has_eligible_tree(d, persp, sp1, card_side_slot(ks.type, 1)) ? 1.0f : 0.0f;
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
  if (in_hand && d.hand_count[at(persp)] > 1) {
    auto count_sym_other = [&](int sym) {
      int cnt = 0;
      for (int c = 0; c < kNumCards; ++c) {
        if (c != cid && d.hand_cards[at(persp)][at(c)] == 1 && card_has_tree_sym(c, sym)) cnt++;
      }
      return cnt;
    };
    const int c0 = kSpeciesSpecs[at(sp0)].cost;
    f[41] = (c0 > 0 && count_sym_other(ks.tree_sym[0]) >= c0) ? 1.0f : 0.0f;
    if (ks.type != kCardTree) {
      const int c1 = kSpeciesSpecs[at(ks.species[1])].cost;
      f[42] = (c1 > 0 && count_sym_other(ks.tree_sym[1]) >= c1) ? 1.0f : 0.0f;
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
  f[45] = ov0;
  float ov1 = 0.0f;
  if (ks.type != kCardTree) {
    const int sp1 = ks.species[1];
    ov1 = std::clamp(
        fast_species_value(opp, me, d, opp_p, sp1, ks.tree_sym[1]) / 20.0f, -1.0f, 2.0f);
  }
  f[46] = ov1;
  const float opp_max = std::max(ov0, ov1);
  if (in_hand) {
    const bool clearing_will_survive =
        !pending_clearing_wipe && (d.clearing_count + d.pending_pay_left < kClearingLimit);
    const float hand_cap_discount = (d.hand_count[at(opp_p)] >= 9) ? 0.35f : 1.0f;
    f[47] = (d.phase == kPhasePay && clearing_will_survive) ? (opp_max * hand_cap_discount) : 0.0f;
  } else {
    f[47] = opp_max;
  }
}

}  // namespace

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
  return "{\"token_dim\":56,\"header\":4,"
         "\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"],"
         "\"num_heads\":3,\"relation_key_column\":52,\"relation_link_column\":53,"
         "\"relation_link_count\":3,\"relation_max_id\":24,"
         "\"token_positions\":false,\"graph_sparse_mask\":false,"
         "\"types\":[\"global\",\"player\",\"belief\",\"hand_card\",\"clearing_card\",\"forest_tree\",\"forest_dweller\"]}";
}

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
  const auto belief = (tr ? tr : &tmp_tr)->summarize(d, me_p);

  // Precompute pending queue flags & leak-free unrealized hand VP for BOTH self and opponent.
  bool has_pending_play_again = false;
  bool has_pending_clearing_wipe = false;
  for (int i = 0; i < d.pending_q_len; ++i) {
    if (d.pending_q_type[at(i)] == kPendPlayAgain) has_pending_play_again = true;
    if (d.pending_q_type[at(i)] == kPendBear || d.pending_q_type[at(i)] == kPendDiscardClearing) {
      has_pending_clearing_wipe = true;
    }
  }

  auto best_kind_val = [&](const PlayerSummary& self_s, const PlayerSummary& other_s, int p, int k) {
    const auto& ks = kCardKindSpecs[at(k)];
    float v = fast_species_value(self_s, other_s, d, p, ks.species[0], ks.tree_sym[0]);
    if (ks.type != kCardTree) {
      v = std::max(v, fast_species_value(self_s, other_s, d, p, ks.species[1], ks.tree_sym[1]));
    }
    return std::max(0.0f, v);
  };

  float my_hand_unrealized_vp = 0.0f;
  float opp_known_unrealized_vp = 0.0f;
  float opp_known_extra_turn_threat = 0.0f;
  float opp_known_bear_threat = 0.0f;
  std::array<int, kNumCardKinds> opp_known_kind_cnt{};
  for (int c = 0; c < kNumCards; ++c) {
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    if (d.hand_cards[at(me_p)][at(c)] == 1) {
      my_hand_unrealized_vp += best_kind_val(me, op, me_p, k);
    }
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
  const float my_total_projected_vp =
      static_cast<float>(d.scores[at(me_p)]) + 0.5f * my_hand_unrealized_vp;
  const float opp_total_projected_vp = static_cast<float>(d.scores[at(opp)]) +
                                       opp_known_unrealized_vp + 0.5f * opp_unknown_expected_vp;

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
    f[4] = static_cast<float>(d.clearing_count) / 10.0f;
    f[5] = (d.clearing_count >= 8) ? 1.0f : 0.0f;
    f[6] = (d.deck_size <= kWinter1DeckIdx + 1) ? 1.0f : 0.0f;
    f[7] = static_cast<float>(std::max(0, d.deck_size - kWinter1DeckIdx - 1)) / 95.0f;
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
      write_card_features(t + kHeaderDim, d, me_p, me, op, cid, true, has_pending_clearing_wipe);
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
      write_card_features(t + kHeaderDim, d, me_p, me, op, cid, false, has_pending_clearing_wipe);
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

      if (idx == 0 && d.phase == kPhasePickTree && d.pending_card_kind >= 0 && d.pending_side >= 0) {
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
          f[40] = std::clamp(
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

}  // namespace board_ai::forestshuffle
