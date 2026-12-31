#include "games/arnak/arnak_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "games/arnak/arnak_belief.h"
#include "games/arnak/arnak_budget.h"
#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_rules.h"
#include "games/arnak/arnak_state.h"

namespace board_ai::arnak {

namespace {

inline float clamp_finite(float v) noexcept { return std::isfinite(v) ? v : 0.0f; }

inline void set_feat(float* tok, int offset, float val) noexcept {
  tok[kEncoderFeatOffset + offset] = clamp_finite(val);
}

inline void add_rel_link(float* tok, int rel_id) noexcept {
  if (rel_id <= kRelNone || rel_id > kEncoderRelMaxId) return;
  for (int i = 0; i < kEncoderRelLinkCount; ++i) {
    const int cur = static_cast<int>(tok[kEncoderRelLinkCol + i]);
    if (cur == rel_id) return;
    if (cur == kRelNone) {
      tok[kEncoderRelLinkCol + i] = static_cast<float>(rel_id);
      return;
    }
  }
}

// kRelSpecialCapBase (61..68): 8 special capability channels.
constexpr int kRelSpecItemDisc = kRelSpecialCapBase + 0;  // 61
constexpr int kRelSpecArtDisc = kRelSpecialCapBase + 1;   // 62
constexpr int kRelSpecExile = kRelSpecialCapBase + 2;     // 63
constexpr int kRelSpecSiteAct = kRelSpecialCapBase + 3;   // 64
constexpr int kRelSpecGuard = kRelSpecialCapBase + 4;     // 65
constexpr int kRelSpecIdol = kRelSpecialCapBase + 5;      // 66
constexpr int kRelSpecResearch = kRelSpecialCapBase + 6;  // 67
constexpr int kRelSpecAsst = kRelSpecialCapBase + 7;      // 68

// 12-dim effect profile shared by market_feat::kEffectProfile & card_feat::kEffectProfile:
// [0..4]=res_gain(Coin,Comp,Tab,Arr,Jew), [5]=draw, [6]=exile, [7]=upgrade,
// [8]=site, [9]=guard, [10]=research, [11]=asst.
void fill_card_effect_profile(int design_id, float* out12) noexcept {
  std::fill_n(out12, 12, 0.0f);
  switch (design_id) {
    case 0:
    case 1:
      out12[0] = 1.0f;
      break;
    case 2:
    case 3:
      out12[1] = 1.0f;
      break;
    case 5:
      out12[2] = 1.0f;
      out12[3] = 1.0f;
      break;
    case 6:
    case 11:
    case 16:
      out12[1] = 1.0f;
      break;
    case 7:
    case 14:
      out12[0] = 1.0f;
      out12[1] = 1.0f;
      break;
    case 8:
    case 20:
    case 71:
      out12[4] = 1.0f;
      break;
    case 9:
    case 21:
      out12[0] = 1.0f;
      break;
    case 10:
    case 15:
    case 41:
      out12[1] = (design_id == 10) ? 1.0f : 0.0f;
      out12[8] = 1.0f;
      break;
    case 12:
      out12[1] = 1.0f;
      out12[8] = 1.0f;
      break;
    case 13:
    case 23:
    case 39:
    case 42:
    case 62:
    case 63:
      break;
    case 17:
    case 65:
      out12[2] = 1.0f;
      break;
    case 18:
      out12[2] = 1.0f;
      out12[6] = 1.0f;
      break;
    case 19:
    case 28:
      out12[1] = 1.0f;
      out12[6] = 1.0f;
      break;
    case 22:
      out12[0] = 1.0f;
      out12[1] = 1.0f;
      out12[5] = 1.0f;
      break;
    case 24:
    case 29:
    case 34:
    case 45:
    case 46:
    case 47:
    case 48:
    case 50:
    case 53:
    case 61:
    case 74:
      out12[8] = 1.0f;
      break;
    case 25:
    case 31:
    case 40:
    case 79:
      out12[5] = 1.0f;
      break;
    case 26:
    case 27:
    case 30:
      out12[1] = 1.0f;
      break;
    case 32:
    case 33:
      out12[5] = 1.0f;
      out12[8] = 1.0f;
      break;
    case 35:
    case 72:
      out12[0] = 1.0f;
      out12[5] = 1.0f;
      break;
    case 36:
      out12[0] = 1.0f;
      out12[1] = 1.0f;
      out12[2] = 1.0f;
      out12[6] = 1.0f;
      break;
    case 37:
    case 43:
    case 49:
      out12[9] = 1.0f;
      break;
    case 38:
    case 67:
      out12[5] = 1.0f;
      out12[6] = 1.0f;
      break;
    case 44:
    case 52:
    case 64:
      out12[10] = 1.0f;
      break;
    case 51:
      out12[3] = 1.0f;
      break;
    case 54:
      out12[6] = 1.0f;
      out12[8] = 1.0f;
      break;
    case 55:
      out12[3] = 1.0f;
      out12[6] = 1.0f;
      break;
    case 56:
    case 68:
      out12[0] = 1.0f;
      out12[7] = 1.0f;
      break;
    case 57:
    case 58:
      out12[0] = 1.0f;
      out12[11] = 1.0f;
      break;
    case 59:
    case 70:
    case 75:
      out12[11] = 1.0f;
      break;
    case 60:
      out12[0] = 1.0f;
      out12[2] = 1.0f;
      break;
    case 66:
      out12[0] = 1.0f;
      out12[6] = 1.0f;
      break;
    case 69:
      break;
    case 73:
      out12[3] = 1.0f;
      break;
    case 76:
      out12[0] = 1.0f;
      break;
    case 77:
    case 78:
      out12[5] = 1.0f;
      break;
    default:
      break;
  }
}

void add_card_capability_links(float* tok, int design_id) noexcept {
  float prof[12]{};
  fill_card_effect_profile(design_id, prof);
  for (int r = 0; r < kNumResources; ++r) {
    if (prof[r] > 0.0f) add_rel_link(tok, kRelResCapBase + r);
  }
  if (prof[6] > 0.0f) add_rel_link(tok, kRelSpecExile);
  if (prof[8] > 0.0f) add_rel_link(tok, kRelSpecSiteAct);
  if (prof[9] > 0.0f) add_rel_link(tok, kRelSpecGuard);
  if (prof[10] > 0.0f) add_rel_link(tok, kRelSpecResearch);
  if (prof[11] > 0.0f) add_rel_link(tok, kRelSpecAsst);
  if (design_id == 13 || design_id == 39 || design_id == 62 || design_id == 63) {
    add_rel_link(tok, kRelSpecItemDisc);
  }
  if (design_id == 23 || design_id == 42) {
    add_rel_link(tok, kRelSpecArtDisc);
  }
  if (design_id == 11 || design_id == 69) {
    add_rel_link(tok, kRelSpecIdol);
  }
}

// 19-dim AssistantSideSpec: [0..7]=effect one-hot, [8..12]=res_gain, [13..16]=travel_alt,
// [17]=coin_cost, [18]=buy_discount.
void fill_assistant_side_spec(const AssistantSideSpec& side, float* out19) noexcept {
  std::fill_n(out19, 19, 0.0f);
  const int eff = static_cast<int>(side.effect);
  if (eff >= 0 && eff < 8) out19[eff] = 1.0f;
  for (int r = 0; r < kNumResources; ++r) {
    out19[8 + r] = static_cast<float>(side.res_gain[static_cast<std::size_t>(r)]) / 3.0f;
  }
  for (int t = 0; t < kNumTravelIcons; ++t) {
    out19[13 + t] = static_cast<float>(side.travel_alt[static_cast<std::size_t>(t)]) / 2.0f;
  }
  out19[17] = static_cast<float>(side.coin_cost);
  out19[18] = static_cast<float>(side.buy_discount) / 2.0f;
}

void add_assistant_links(float* tok, const AssistantSideSpec& side) noexcept {
  add_rel_link(tok, kRelSpecAsst);
  for (int r = 0; r < kNumResources; ++r) {
    if (side.res_gain[static_cast<std::size_t>(r)] > 0) add_rel_link(tok, kRelResCapBase + r);
  }
  for (int t = 0; t < kNumTravelIcons; ++t) {
    if (side.travel_alt[static_cast<std::size_t>(t)] > 0) add_rel_link(tok, kRelTravelCapBase + t);
  }
  if (side.effect == AssistantEffect::kExileCard) add_rel_link(tok, kRelSpecExile);
  if (side.effect == AssistantEffect::kBuyDiscount) {
    add_rel_link(tok, kRelSpecItemDisc);
    add_rel_link(tok, kRelSpecArtDisc);
  }
}

int pending_mode_group(PendingMode m) noexcept {
  switch (m) {
    case kPendNone:
      return 0;
    case kTravelDigSite:
    case kTravelDiscoverSite:
    case kTravelGuardianCost:
    case kTravelAssistantBoot:
    case kTravelCardCost:
      return 1;
    case kMarketNormalBuy:
    case kMarketFreeArtifact:
    case kMarketItemDiscount:
    case kMarketArtifactDiscount:
    case kMarketWhip:
      return 2;
    case kMarketFishingRod:
    case kMarketPrecisionCompass:
    case kMarketAirdrop:
    case kMarketMonkeyMedallion:
      return 3;
    case kAsstRecruitSilver:
    case kAsstUpgradeOwned:
    case kAsstRefreshOwned:
    case kAsstSnakeRescue:
      return 4;
    case kAsstSupplySilverUse:
    case kAsstSupplyGoldUse:
    case kAsstHornPickOwned:
    case kAsstHornPickSupply:
      return 5;
    case kSiteActivateCampsite:
    case kSiteStarChartsFirst:
    case kSiteStarChartsSecond:
    case kSiteActivateL1:
    case kSiteActivateOccupied:
      return 6;
    case kSitePlaceWorkerFree:
    case kSiteCrownPickSource:
    case kSiteCrownPickDest:
    case kSiteOcarinaRecall:
    case kSiteRelocatePickSource:
    case kSiteRelocatePickDest:
      return 7;
    case kSiteBearTrap:
    case kSiteFreeOvercomeGuardian:
      return 8;
    default:
      return 9;
  }
}

ScoreBreakdown compute_public_score_breakdown(const ArnakStateData& s, int p, int me,
                                              const ArnakBeliefTracker* tracker) {
  ScoreBreakdown bd{};
  const auto& track = temple_track(static_cast<TempleId>(s.temple_id));
  int mag_vp = 0;
  const int lt_rank = s.lost_temple_rank[p];
  const int mn = s.mag_node[p];
  if (lt_rank >= 1 && lt_rank <= 4) {
    mag_vp = track.lost_temple_rank_vp[static_cast<std::size_t>(lt_rank - 1)];
  } else if (mn >= 0 && mn < track.num_nodes) {
    mag_vp = track.nodes[static_cast<std::size_t>(mn)].mag_vp;
  }
  const int nn = s.note_node[p];
  const int note_vp =
      (nn >= 0 && nn < track.num_nodes) ? track.nodes[static_cast<std::size_t>(nn)].note_vp : 0;
  bd.research_vp = mag_vp + note_vp;

  bd.temple_tiles_vp = 2 * static_cast<int>(s.player_temple_tiles[p][0]) +
                       6 * static_cast<int>(s.player_temple_tiles[p][1]) +
                       11 * static_cast<int>(s.player_temple_tiles[p][2]);

  static constexpr std::array<int, 5> kUncoveredIdolSlotVp = {10, 9, 7, 4, 0};
  const int slots_used = std::clamp<int>(s.idol_slots_used[p], 0, kIdolSlotsPerPlayer);
  const int total_idols = std::max<int>(0, s.supply_idols[p]) + slots_used;
  bd.idols_vp = total_idols * kIdolBaseVp + kUncoveredIdolSlotVp[static_cast<std::size_t>(slots_used)];
  bd.guardians_vp = std::max<int>(0, s.player_guardian_count[p]) * kGuardianVp;

  std::array<bool, kNumCardInstances> seen{};
  auto tally_cid = [&](int cid) {
    if (cid < 0 || cid >= kNumCardInstances || seen[static_cast<std::size_t>(cid)]) return;
    seen[static_cast<std::size_t>(cid)] = true;
    const int vp = card_instance_spec(cid).vp;
    if (vp > 0) bd.items_artifacts_vp += vp;
    else if (vp < 0) bd.fear_penalty_vp += vp;
  };
  for (int i = 0; i < s.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
    tally_cid(s.play_area[p][i]);
  }
  if (p == me) {
    for (int i = 0; i < s.hand_count[p] && i < kMaxHandSize; ++i) {
      tally_cid(s.hand[p][i]);
    }
    for (int i = 0; i < kMaxPendingPrivate; ++i) {
      tally_cid(s.pending_private_cards[p][i]);
    }
  }
  if (tracker != nullptr) {
    const auto& acc = tracker->player_accounting(p);
    for (int cid = 0; cid < kNumCardInstances; ++cid) {
      if (acc.owned_known[static_cast<std::size_t>(cid)] != 0) tally_cid(cid);
    }
    bd.fear_penalty_vp += static_cast<int>(acc.unidentified_fear_count) * kFearCardVp;
  }
  bd.fear_penalty_vp += std::max<int>(0, s.fear_tiles[p]) * kFearTileVp;
  bd.total_vp = bd.research_vp + bd.temple_tiles_vp + bd.idols_vp + bd.guardians_vp +
                bd.items_artifacts_vp + bd.fear_penalty_vp;
  return bd;
}

int compute_travel_deficit(const TravelVec& avail, const TravelVec& req) noexcept {
  // Greedily cover Plane, then Boat, Car, Boot with available travel.
  int av[4] = {avail[0], avail[1], avail[2], avail[3]};
  int need[4] = {req[0], req[1], req[2], req[3]};
  auto spend = [&](int prov, int target) {
    const int use = std::min(av[prov], need[target]);
    av[prov] -= use;
    need[target] -= use;
  };
  // Exact matches first.
  for (int i = 0; i < 4; ++i) spend(i, i);
  // Car/Boat -> Boot.
  spend(1, 0);
  spend(2, 0);
  // Plane -> Boat, Car, Boot.
  spend(3, 2);
  spend(3, 1);
  spend(3, 0);
  return need[0] + need[1] + need[2] + need[3];
}

int card_rel_key(int design_id, const CardDesignSpec& spec) noexcept {
  for (int t = kNumTravelIcons - 1; t >= 0; --t) {
    if (spec.travel[static_cast<std::size_t>(t)] > 0) return kRelTravelCapBase + t;
  }
  float prof[12]{};
  fill_card_effect_profile(design_id, prof);
  if (prof[9] > 0.0f) return kRelSpecGuard;
  if (prof[8] > 0.0f) return kRelSpecSiteAct;
  if (prof[10] > 0.0f) return kRelSpecResearch;
  if (prof[11] > 0.0f) return kRelSpecAsst;
  if (prof[6] > 0.0f) return kRelSpecExile;
  for (int r = kNumResources - 1; r >= 0; --r) {
    if (prof[r] > 0.0f) return kRelResCapBase + r;
  }
  return kRelNone;
}

struct TokenEmitter {
  std::vector<float>* out = nullptr;
  int count = 0;
  std::array<bool, kEncoderNumAnchorIds + 1> used_anchors{};

  float* push(int entity_id, int anchor_id, int token_type, int pos_grp = kPosNone,
              int pos_x = 0, int pos_y = 0) {
    if (count >= kEncoderMaxTokens) return nullptr;
    if (anchor_id > 0) {
      if (anchor_id > kEncoderNumAnchorIds || used_anchors[static_cast<std::size_t>(anchor_id)]) {
        anchor_id = kAnchorNone;
      } else {
        used_anchors[static_cast<std::size_t>(anchor_id)] = true;
      }
    }
    const std::size_t old_sz = out->size();
    out->resize(old_sz + static_cast<std::size_t>(kEncoderTokenDim), 0.0f);
    float* tok = out->data() + old_sz;
    tok[0] = 1.0f;
    tok[1] = static_cast<float>(
        (entity_id >= 0 && entity_id < kEncoderNumEntityIds) ? entity_id : kEntNone);
    tok[2] = static_cast<float>(anchor_id);
    tok[3] = static_cast<float>(token_type);
    tok[4] = static_cast<float>(pos_grp);
    tok[5] = static_cast<float>(pos_x);
    tok[6] = static_cast<float>(pos_y);
    ++count;
    return tok;
  }
};

}  // namespace

TokenLayout build_arnak_token_layout() {
  TokenLayout layout;
  layout.num_tokens = 0;
  layout.token_dim = kEncoderTokenDim;
  layout.num_token_types = kNumTokenTypes;
  layout.num_entity_ids = kEncoderNumEntityIds;
  layout.num_pointer_heads = kEncoderNumPointerHeads;
  layout.action_token.assign(kActionSpace, -1);
  layout.action_head.assign(kActionSpace, -1);
  layout.num_anchor_ids = kEncoderNumAnchorIds;
  layout.anchor_action.assign(
      static_cast<std::size_t>(kEncoderNumAnchorIds) * kEncoderNumPointerHeads, -1);
  layout.variable_tokens = true;
  layout.token_positions = true;
  layout.relation_key_column = kEncoderRelKeyCol;
  layout.relation_link_column = kEncoderRelLinkCol;
  layout.relation_link_count = kEncoderRelLinkCount;
  layout.relation_max_id = kEncoderRelMaxId;

  auto bind = [&](int anchor_id, int head, int action_id) {
    const std::size_t idx =
        static_cast<std::size_t>(anchor_id - 1) * kEncoderNumPointerHeads +
        static_cast<std::size_t>(head);
    layout.anchor_action[idx] = action_id;
  };
  for (int i = 0; i < kNumCardInstances; ++i) {
    bind(kAnchorCardBase + i, 0, kActCardPrimaryBase + i);
    bind(kAnchorCardBase + i, 1, kActCardSecondaryBase + i);
  }
  for (int i = 0; i < kMarketSlotsWithDeckTop; ++i) {
    bind(kAnchorMarketBase + i, 0, kActMarketBase + i);
  }
  for (int i = 0; i < kNumBoardSites; ++i) {
    bind(kAnchorSiteBase + i, 0, kActSitePrimaryBase + i);
    bind(kAnchorSiteBase + i, 1, kActSiteSecondaryBase + i);
  }
  for (int i = 0; i < kMaxResearchNodes; ++i) {
    bind(kAnchorResearchBase + i, 0, kActResearchMagBase + i);
    bind(kAnchorResearchBase + i, 1, kActResearchNoteBase + i);
  }
  for (int i = 0; i < kNumTempleStacks; ++i) {
    bind(kAnchorTempleStackBase + i, 0, kActTempleTileBase + i);
  }
  for (int i = 0; i < kNumAssistants; ++i) {
    bind(kAnchorAssistantBase + i, 0, kActAssistantPrimaryBase + i);
    bind(kAnchorAssistantBase + i, 1, kActAssistantSecondaryBase + i);
  }
  for (int i = 0; i < kNumGuardians; ++i) {
    bind(kAnchorGuardianBoonBase + i, 0, kActGuardianBoonBase + i);
  }
  return layout;
}

ArnakEncoder::ArnakEncoder() : layout_(build_arnak_token_layout()) {}

std::string ArnakEncoder::layout_json() {
  std::ostringstream os;
  os << "{"
     << "\"game\":\"arnak\","
     << "\"action_space\":" << kActionSpace << ","
     << "\"token_dim\":" << kEncoderTokenDim << ","
     << "\"variable_tokens\":true,"
     << "\"token_positions\":true,"
     << "\"num_token_types\":" << kNumTokenTypes << ","
     << "\"num_entity_ids\":" << kEncoderNumEntityIds << ","
     << "\"num_anchor_ids\":" << kEncoderNumAnchorIds << ","
     << "\"num_pointer_heads\":" << kEncoderNumPointerHeads << ","
     << "\"relation_key_column\":" << kEncoderRelKeyCol << ","
     << "\"relation_link_column\":" << kEncoderRelLinkCol << ","
     << "\"relation_link_count\":" << kEncoderRelLinkCount << ","
     << "\"relation_max_id\":" << kEncoderRelMaxId << ","
     << "\"max_tokens\":" << kEncoderMaxTokens
     << "}";
  return os.str();
}

void ArnakEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                   const IBeliefTracker* tracker, std::vector<float>* out) const {
  if (out == nullptr) return;
  out->clear();

  const auto* st_ptr = dynamic_cast<const ArnakState*>(&masked_state);
  if (st_ptr == nullptr) {
    throw std::invalid_argument("ArnakEncoder::encode_features: unexpected IGameState type");
  }
  const ArnakState& st = *st_ptr;
  const ArnakStateData& s = st.data();
  const int me = perspective_player;
  if (me < 0 || me >= kNumPlayers) {
    throw std::out_of_range("ArnakEncoder::encode_features: perspective_player out of range");
  }
  const int opp = 1 - me;
  const auto* arnak_tracker = dynamic_cast<const ArnakBeliefTracker*>(tracker);

  std::array<bool, kActionSpace> is_legal{};
  if (s.game_over == 0 && s.current_player == me) {
    const ArnakRules rules;
    const std::vector<ActionId> legal = rules.legal_actions(masked_state);
    for (ActionId a : legal) {
      if (a >= 0 && a < kActionSpace) is_legal[static_cast<std::size_t>(a)] = true;
    }
  }

  const auto temple_id = static_cast<TempleId>(s.temple_id);
  const auto& track = temple_track(temple_id);
  const int lost_temple_node = track.num_nodes - 1;
  const std::uint8_t active_res_disc =
      (s.sub_phase == kSelectResearchBonus && s.pending_source == -2) ? s.pending_flags : 0U;

  const ArnakBudgetedRealizability budget_me =
      compute_budgeted_realizability(s, me, arnak_tracker);
  const ArnakBudgetedRealizability budget_opp =
      compute_budgeted_realizability(s, opp, arnak_tracker);
  const ScoreBreakdown bd_me = compute_public_score_breakdown(s, me, me, arnak_tracker);
  const ScoreBreakdown bd_opp = compute_public_score_breakdown(s, opp, me, arnak_tracker);
  const int pot_me = budget_me.budgeted_unrealized_potential_vp;
  const int pot_opp = budget_opp.budgeted_unrealized_potential_vp;

  const TravelVec avail_travel_me = rules_internal::total_available_travel(s, me);
  TravelVec avail_travel_opp = rules_internal::total_available_travel(s, opp);
  if (arnak_tracker != nullptr && s.hand_count[opp] > 0) {
    float exp_travel[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int cid = 0; cid < kNumCardInstances; ++cid) {
      const float pr = arnak_tracker->card_in_opp_hand_prior(me, cid);
      if (pr <= 0.0f) continue;
      const auto& tv = card_instance_spec(cid).travel;
      for (int t = 0; t < kNumTravelIcons; ++t) exp_travel[t] += pr * static_cast<float>(tv[t]);
    }
    for (int t = 0; t < kNumTravelIcons; ++t) {
      avail_travel_opp[static_cast<std::size_t>(t)] = static_cast<std::int8_t>(
          avail_travel_opp[static_cast<std::size_t>(t)] + static_cast<int>(std::lround(exp_travel[t])));
    }
  }

  TokenEmitter em;
  em.out = out;
  out->reserve(static_cast<std::size_t>(96) * kEncoderTokenDim);

  // 1. kTokGlobal (1 token)
  {
    float* tok = em.push(kEntGlobal, kAnchorNone, kTokGlobal);
    if (tok != nullptr) {
      set_feat(tok, global_feat::kTempleIsSnake, s.temple_id == 1 ? 1.0f : 0.0f);
      const int rnd = std::clamp<int>(s.round, 0, kNumRounds - 1);
      set_feat(tok, global_feat::kRoundOneHot + rnd, 1.0f);
      set_feat(tok, global_feat::kRoundsRemaining,
               s.game_over ? 0.0f : static_cast<float>(kNumRounds - rnd) / 5.0f);
      set_feat(tok, global_feat::kMoonStaffSplitNorm, static_cast<float>(s.moon_staff_split) / 6.0f);
      const int msplit_idx = std::clamp<int>(s.moon_staff_split - 1, 0, 4);
      set_feat(tok, global_feat::kMoonStaffOneHot + msplit_idx, 1.0f);
      const int sp = std::clamp<int>(s.sub_phase, 0, 14);
      set_feat(tok, global_feat::kSubPhaseOneHot + sp, 1.0f);
      set_feat(tok, global_feat::kMainActionDone, s.main_action_done ? 1.0f : 0.0f);
      set_feat(tok,
               global_feat::kPendingModeGroup +
                   pending_mode_group(static_cast<PendingMode>(s.pending_mode)),
               1.0f);
      for (int t = 0; t < kNumTravelIcons; ++t) {
        set_feat(tok, global_feat::kPendingTravelReq + t,
                 static_cast<float>(s.pending_travel_req[t]) / 2.0f);
      }
      set_feat(tok, global_feat::kPendingDiscount, static_cast<float>(s.pending_discount) / 4.0f);
      set_feat(tok, global_feat::kPendingOptional, s.pending_optional ? 1.0f : 0.0f);
      set_feat(tok, global_feat::kPendingCount, static_cast<float>(s.pending_count) / 4.0f);
      set_feat(tok, global_feat::kQueuedCount, static_cast<float>(s.queued_count) / 6.0f);
      set_feat(tok, global_feat::kDeckCounts + 0, static_cast<float>(s.item_deck_count) / 40.0f);
      set_feat(tok, global_feat::kDeckCounts + 1, static_cast<float>(s.artifact_deck_count) / 35.0f);
      set_feat(tok, global_feat::kDeckCounts + 2, static_cast<float>(s.fear_deck_count) / 19.0f);
      set_feat(tok, global_feat::kDeckCounts + 3, static_cast<float>(s.l1_site_deck_count) / 10.0f);
      set_feat(tok, global_feat::kDeckCounts + 4, static_cast<float>(s.l2_site_deck_count) / 6.0f);
      set_feat(tok, global_feat::kDeckCounts + 5, static_cast<float>(s.guardian_deck_count) / 15.0f);
      set_feat(tok, global_feat::kDeckCounts + 6,
               static_cast<float>(s.lost_temple_bonus_count) / 4.0f);
      set_feat(tok, global_feat::kDeckCounts + 7, static_cast<float>(s.exile_count) / 20.0f);
      set_feat(tok, global_feat::kFirstPlayerIsMe, s.first_player == me ? 1.0f : 0.0f);
      set_feat(tok, global_feat::kTurnOwnerIsMe, s.turn_owner == me ? 1.0f : 0.0f);
      set_feat(tok, global_feat::kPassedMe, s.passed[me] ? 1.0f : 0.0f);
      set_feat(tok, global_feat::kPassedOpp, s.passed[opp] ? 1.0f : 0.0f);
      for (int i = 0; i < kNumL1SiteTiles; ++i) {
        set_feat(tok, global_feat::kUnrevealedL1Tiles + i, 1.0f);
      }
      for (int site = kL1SiteFirst; site < kL2SiteFirst; ++site) {
        if (s.site_discovered[site] != 0 && s.site_tile[site] >= 0 &&
            s.site_tile[site] < kNumL1SiteTiles) {
          set_feat(tok, global_feat::kUnrevealedL1Tiles + s.site_tile[site], 0.0f);
        }
      }
      for (int i = 0; i < kNumL2SiteTiles; ++i) {
        set_feat(tok, global_feat::kUnrevealedL2Tiles + i, 1.0f);
      }
      for (int site = kL2SiteFirst; site < kNumBoardSites; ++site) {
        if (s.site_discovered[site] != 0 && s.site_tile[site] >= 0 &&
            s.site_tile[site] < kNumL2SiteTiles) {
          set_feat(tok, global_feat::kUnrevealedL2Tiles + s.site_tile[site], 0.0f);
        }
      }

      if (s.turn_owner == me) add_rel_link(tok, kRelPlayerMe);
      else add_rel_link(tok, kRelPlayerOpp);
      if ((s.sub_phase == kPayTravel || s.sub_phase == kSelectSite || s.sub_phase == kDiscardCard) &&
          s.pending_target >= 0 && s.pending_target < kNumBoardSites) {
        add_rel_link(tok, kRelSiteBase + s.pending_target);
      }
    }
  }

  // 2. kTokPlayer (2 tokens: me, opp)
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me : opp;
    const bool is_me = (p == me);
    float* tok = em.push(is_me ? kEntSelf : kEntOpp, kAnchorNone, kTokPlayer);
    if (tok == nullptr) continue;

    const auto& bud = is_me ? budget_me : budget_opp;
    const auto& bd = is_me ? bd_me : bd_opp;
    const auto& other_bd = is_me ? bd_opp : bd_me;
    const int my_pot = is_me ? pot_me : pot_opp;
    const int other_pot = is_me ? pot_opp : pot_me;
    const TravelVec& trav = is_me ? avail_travel_me : avail_travel_opp;

    set_feat(tok, player_feat::kIsMe, is_me ? 1.0f : 0.0f);
    set_feat(tok, player_feat::kIsFirstPlayer, s.first_player == p ? 1.0f : 0.0f);
    set_feat(tok, player_feat::kIsTurnOwner, s.turn_owner == p ? 1.0f : 0.0f);
    set_feat(tok, player_feat::kHasPassed, s.passed[p] ? 1.0f : 0.0f);
    for (int r = 0; r < kNumResources; ++r) {
      set_feat(tok, player_feat::kResources + r, static_cast<float>(s.resources[p][r]) / 10.0f);
    }
    for (int t = 0; t < kNumTravelIcons; ++t) {
      set_feat(tok, player_feat::kEffectiveTravelReach + t, static_cast<float>(trav[t]) / 4.0f);
    }
    set_feat(tok, player_feat::kFreeArchaeologists,
             static_cast<float>(s.free_archaeologists[p]) / 2.0f);
    set_feat(tok, player_feat::kSupplyIdols, static_cast<float>(s.supply_idols[p]) / 4.0f);
    const int used_idols = std::clamp<int>(s.idol_slots_used[p], 0, kIdolSlotsPerPlayer);
    set_feat(tok, player_feat::kIdolSlotsUsed, static_cast<float>(used_idols) / 4.0f);
    set_feat(tok, player_feat::kIdolSlotsFree,
             static_cast<float>(kIdolSlotsPerPlayer - used_idols) / 4.0f);

    const int mn = std::clamp<int>(s.mag_node[p], 0, track.num_nodes - 1);
    const int nn = std::clamp<int>(s.note_node[p], 0, track.num_nodes - 1);
    const int mag_row = track.nodes[static_cast<std::size_t>(mn)].row;
    const int note_row = track.nodes[static_cast<std::size_t>(nn)].row;
    bool snake_r4_budgeted = false;
    if (temple_id == TempleId::kSnake) {
      for (int e_idx = 0; e_idx < track.num_edges; ++e_idx) {
        const auto& e = track.edges[static_cast<std::size_t>(e_idx)];
        if (e.sacrifice_supply_idol &&
            (bud.research_mag_realizable[e.to_node] > 0.5f ||
             bud.research_note_realizable[e.to_node] > 0.5f)) {
          snake_r4_budgeted = true;
          break;
        }
      }
    }
    const bool snake_r4_ready =
        (temple_id == TempleId::kSnake &&
         (bud.remaining_virtual_supply_idols > 0 || snake_r4_budgeted) &&
         (mag_row < 4 || note_row < 4));
    set_feat(tok, player_feat::kSnakeRow4IdolReady, snake_r4_ready ? 1.0f : 0.0f);
    set_feat(tok, player_feat::kFearTiles, static_cast<float>(s.fear_tiles[p]) / 10.0f);
    set_feat(tok, player_feat::kWarMaskActive, s.war_mask_active[p] ? 1.0f : 0.0f);
    set_feat(tok, player_feat::kOcarinaActive, s.ocarina_active[p] ? 1.0f : 0.0f);

    const int known_bot_cnt =
        (arnak_tracker != nullptr) ? static_cast<int>(arnak_tracker->known_deck_bottom_cards(p).size()) : 0;
    const int unk_top = std::max(0, static_cast<int>(s.deck_count[p]) - known_bot_cnt);
    set_feat(tok, player_feat::kDeckCycleStats + 0, static_cast<float>(s.hand_count[p]) / 10.0f);
    set_feat(tok, player_feat::kDeckCycleStats + 1, static_cast<float>(unk_top) / 10.0f);
    set_feat(tok, player_feat::kDeckCycleStats + 2, static_cast<float>(known_bot_cnt) / 10.0f);
    set_feat(tok, player_feat::kDeckCycleStats + 3, static_cast<float>(s.play_area_count[p]) / 15.0f);
    if (arnak_tracker != nullptr) {
      const auto& acc = arnak_tracker->player_accounting(p);
      set_feat(tok, player_feat::kDeckCycleStats + 4,
               static_cast<float>(acc.last_kept_hand_count) / 10.0f);
      set_feat(tok, player_feat::kDeckCycleStats + 5,
               static_cast<float>(acc.unidentified_fear_count) / 5.0f);
      set_feat(tok, player_feat::kDeckCycleStats + 6,
               static_cast<float>(acc.unidentified_item_count) / 5.0f);
      set_feat(tok, player_feat::kDeckCycleStats + 7,
               static_cast<float>(acc.unidentified_artifact_count) / 5.0f);
    }

    set_feat(tok, player_feat::kResearchProgress + 0, static_cast<float>(mag_row) / 8.0f);
    set_feat(tok, player_feat::kResearchProgress + 1, static_cast<float>(note_row) / 8.0f);
    set_feat(tok, player_feat::kResearchProgress + 2,
             static_cast<float>(s.lost_temple_rank[p]) / 4.0f);
    const int tot_temple_tiles =
        s.player_temple_tiles[p][0] + s.player_temple_tiles[p][1] + s.player_temple_tiles[p][2];
    set_feat(tok, player_feat::kResearchProgress + 3, static_cast<float>(tot_temple_tiles) / 6.0f);
    set_feat(tok, player_feat::kTempleTileTiers + 0,
             static_cast<float>(s.player_temple_tiles[p][0]) / 4.0f);
    set_feat(tok, player_feat::kTempleTileTiers + 1,
             static_cast<float>(s.player_temple_tiles[p][1]) / 4.0f);
    set_feat(tok, player_feat::kTempleTileTiers + 2,
             static_cast<float>(s.player_temple_tiles[p][2]) / 2.0f);

    set_feat(tok, player_feat::kLockedVpBreakdown + 0, static_cast<float>(bd.research_vp) / 30.0f);
    set_feat(tok, player_feat::kLockedVpBreakdown + 1,
             static_cast<float>(bd.temple_tiles_vp) / 30.0f);
    set_feat(tok, player_feat::kLockedVpBreakdown + 2, static_cast<float>(bd.idols_vp) / 30.0f);
    set_feat(tok, player_feat::kLockedVpBreakdown + 3, static_cast<float>(bd.guardians_vp) / 30.0f);
    set_feat(tok, player_feat::kLockedVpBreakdown + 4,
             static_cast<float>(bd.items_artifacts_vp) / 30.0f);
    set_feat(tok, player_feat::kLockedVpBreakdown + 5,
             static_cast<float>(bd.fear_penalty_vp) / 10.0f);
    set_feat(tok, player_feat::kLockedVpBreakdown + 6, static_cast<float>(bd.total_vp) / 50.0f);

    int occ_guard = 0;
    float guard_swing = 0.0f;
    for (int site = 0; site < kNumBoardSites; ++site) {
      if (s.site_occupant[site] != p || s.site_guardian[site] < 0) continue;
      ++occ_guard;
      if (s.passed[p] == 0 && bud.site_overcome_realizable[site] > 0.5f) {
        guard_swing += (s.war_mask_active[p] != 0) ? 5.0f : 6.0f;
      } else if (s.war_mask_active[p] == 0) {
        guard_swing += static_cast<float>(kFearCardVp);
      }
    }
    set_feat(tok, player_feat::kOccupiedUnovercomeGuardians, static_cast<float>(occ_guard) / 2.0f);
    set_feat(tok, player_feat::kGuardianFearSwingVp, guard_swing / 12.0f);

    const int other_p = 1 - p;
    auto proj_lt_vp = [&](int seat) -> int {
      const int rk = s.lost_temple_rank[seat];
      if (rk >= 1 && rk <= 4) return track.lost_temple_rank_vp[static_cast<std::size_t>(rk - 1)];
      const int ork = s.lost_temple_rank[1 - seat];
      return (ork > 0) ? 21 : 23;
    };
    int lt_delta = proj_lt_vp(p) - proj_lt_vp(other_p);
    if (s.lost_temple_rank[p] == 0 && s.lost_temple_rank[other_p] == 0) {
      const int other_mn = std::clamp<int>(s.mag_node[other_p], 0, track.num_nodes - 1);
      const int other_mag_row = track.nodes[static_cast<std::size_t>(other_mn)].row;
      if (mag_row > other_mag_row) lt_delta = 2;
      else if (mag_row < other_mag_row) lt_delta = -2;
    }
    set_feat(tok, player_feat::kLostTempleRaceDeltaVp, static_cast<float>(lt_delta) / 10.0f);

    int ready_pot = (s.passed[p] == 0) ? std::max<int>(0, bud.remaining_virtual_archaeologists) : 0;
    for (int site = 0; site < kNumBoardSites; ++site) {
      if (bud.site_dig_realizable[site] > 0.5f || bud.site_discover_realizable[site] > 0.5f) {
        ++ready_pot;
      }
    }
    for (int i = 0; i < s.player_assistant_count[p] && i < kMaxOwnedAssistants; ++i) {
      const int aid = s.player_assistants[p][i];
      if (aid >= 0 && aid < kNumAssistants &&
          (bud.owned_assistant_realizable[aid] > 0.5f ||
           bud.owned_assistant_secondary_realizable[aid] > 0.5f)) {
        ready_pot += s.player_assistant_gold[p][i] ? 2 : 1;
      }
    }
    for (int i = 0; i < s.player_guardian_count[p] && i < kNumGuardians; ++i) {
      const int gid = s.player_guardians[p][i];
      if (gid >= 0 && gid < kNumGuardians && bud.guardian_boon_realizable[gid] > 0.5f) {
        ++ready_pot;
      }
    }
    set_feat(tok, player_feat::kReadyFreeActionPotential, static_cast<float>(ready_pot) / 8.0f);
    set_feat(tok, player_feat::kUnrealizedPotentialVp, static_cast<float>(my_pot) / 20.0f);
    set_feat(tok, player_feat::kLiveVpMargin, static_cast<float>(bd.total_vp - other_bd.total_vp) / 30.0f);
    set_feat(tok, player_feat::kPotentialVpMargin,
             static_cast<float>((bd.total_vp + my_pot) - (other_bd.total_vp + other_pot)) / 30.0f);

    float tie_lead = 0.0f;
    const int p_lt_pri = (s.lost_temple_rank[p] > 0) ? (5 - s.lost_temple_rank[p]) : 0;
    const int o_lt_pri = (s.lost_temple_rank[other_p] > 0) ? (5 - s.lost_temple_rank[other_p]) : 0;
    if (p_lt_pri != o_lt_pri) tie_lead = (p_lt_pri > o_lt_pri) ? 1.0f : -1.0f;
    else if (bd.research_vp != other_bd.research_vp) {
      tie_lead = std::clamp(static_cast<float>(bd.research_vp - other_bd.research_vp) / 10.0f, -1.0f, 1.0f);
    }
    set_feat(tok, player_feat::kTiebreakerLead, tie_lead);
    const float next_idol_cost =
        (s.supply_idols[p] > 0 && used_idols < kIdolSlotsPerPlayer)
            ? static_cast<float>(kIdolSlotsPerPlayer - used_idols) / 4.0f
            : 0.0f;
    set_feat(tok, player_feat::kNextIdolSlotVpCost, next_idol_cost);
    if (is_me) {
      for (int i = 0; i < kNumGuardians; ++i) {
        set_feat(tok, player_feat::kUnrevealedGuardians + i, 1.0f);
      }
      for (int site = 0; site < kNumBoardSites; ++site) {
        const int g = s.site_guardian[site];
        if (g >= 0 && g < kNumGuardians) {
          set_feat(tok, player_feat::kUnrevealedGuardians + g, 0.0f);
        }
      }
      for (int pl = 0; pl < kNumPlayers; ++pl) {
        const int gcnt = std::clamp<int>(s.player_guardian_count[pl], 0, kNumGuardians);
        for (int i = 0; i < gcnt; ++i) {
          const int g = s.player_guardians[pl][i];
          if (g >= 0 && g < kNumGuardians) {
            set_feat(tok, player_feat::kUnrevealedGuardians + g, 0.0f);
          }
        }
      }
    }

    tok[kEncoderRelKeyCol] = static_cast<float>(is_me ? kRelPlayerMe : kRelPlayerOpp);
    add_rel_link(tok, kRelResearchBase + mn);
    add_rel_link(tok, kRelResearchBase + nn);
    for (int site = 0; site < kNumBoardSites; ++site) {
      if (s.site_occupant[site] == p) add_rel_link(tok, kRelSiteBase + site);
    }
  }

  // 3. kTokBoardSite (17 tokens)
  const auto& site_slots = board_site_slots();
  const auto& camp_specs = campsite_specs();
  const auto& l1_specs = l1_site_tiles();
  const auto& l2_specs = l2_site_tiles();
  const auto& g_specs = guardians();
  const int l1_bot_cnt = (arnak_tracker != nullptr) ? static_cast<int>(arnak_tracker->known_site_bottom_tiles(1).size()) : 0;
  const int l2_bot_cnt = (arnak_tracker != nullptr) ? static_cast<int>(arnak_tracker->known_site_bottom_tiles(2).size()) : 0;

  for (int site = 0; site < kNumBoardSites; ++site) {
    const auto& slot = site_slots[static_cast<std::size_t>(site)];
    const bool disc = (s.site_discovered[site] != 0);
    const int tid = s.site_tile[site];
    int ent = kEntNone;
    const SiteTileSpec* tile_spec = nullptr;
    if (disc && tid >= 0) {
      if (slot.tier == 0 && tid < kNumCampsites) {
        ent = kEntCampsiteTileBase + tid;
        tile_spec = &camp_specs[static_cast<std::size_t>(tid)];
      } else if (slot.tier == 1 && tid < kNumL1SiteTiles) {
        ent = kEntL1SiteTileBase + tid;
        tile_spec = &l1_specs[static_cast<std::size_t>(tid)];
      } else if (slot.tier == 2 && tid < kNumL2SiteTiles) {
        ent = kEntL2SiteTileBase + tid;
        tile_spec = &l2_specs[static_cast<std::size_t>(tid)];
      }
    }
    float* tok = em.push(ent, kAnchorSiteBase + site, kTokBoardSite, kPosBoardSite,
                         slot.pos_x[static_cast<std::size_t>(temple_id)],
                         slot.pos_y[static_cast<std::size_t>(temple_id)]);
    if (tok == nullptr) continue;

    set_feat(tok, site_feat::kTierOneHot + slot.tier, 1.0f);
    set_feat(tok, site_feat::kIsDiscovered, disc ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kDiscoverCompassCost,
             disc ? 0.0f : static_cast<float>(slot.discover_compass_cost) / 6.0f);
    const TravelVec& req = slot.travel_cost[static_cast<std::size_t>(temple_id)];
    for (int t = 0; t < kNumTravelIcons; ++t) {
      set_feat(tok, site_feat::kTravelCost + t, static_cast<float>(req[t]) / 2.0f);
    }
    if (tile_spec != nullptr) {
      for (int r = 0; r < kNumResources; ++r) {
        set_feat(tok, site_feat::kTileResGain + r,
                 static_cast<float>(tile_spec->res_gain[r]) / 2.0f);
      }
      set_feat(tok, site_feat::kTileDrawFearFlags + 0, static_cast<float>(tile_spec->draw_cards));
      set_feat(tok, site_feat::kTileDrawFearFlags + 1, static_cast<float>(tile_spec->gain_fear));
      set_feat(tok, site_feat::kTileDrawFearFlags + 2, tile_spec->pay_card_for_jewel ? 1.0f : 0.0f);
      set_feat(tok, site_feat::kTileDrawFearFlags + 3, tile_spec->or_buy_item_disc1 ? 1.0f : 0.0f);
    }
    const int fu_idol = s.site_faceup_idol[site];
    set_feat(tok, site_feat::kFaceupIdolOneHot + ((fu_idol >= 0 && fu_idol < kNumIdolBonusKinds) ? (1 + fu_idol) : 0), 1.0f);
    set_feat(tok, site_feat::kHasFacedownIdol, s.site_has_facedown_idol[site] ? 1.0f : 0.0f);

    const int occ = s.site_occupant[site];
    set_feat(tok, site_feat::kOccupantOneHot + (occ == -1 ? 0 : (occ == me ? 1 : 2)), 1.0f);

    const int gid = s.site_guardian[site];
    if (gid >= 0 && gid < kNumGuardians) {
      const auto& gs = g_specs[static_cast<std::size_t>(gid)];
      set_feat(tok, site_feat::kHasGuardian, 1.0f);
      for (int r = 0; r < kNumResources; ++r) {
        set_feat(tok, site_feat::kGuardianResCost + r, static_cast<float>(gs.res_cost[r]) / 4.0f);
      }
      for (int t = 0; t < kNumTravelIcons; ++t) {
        set_feat(tok, site_feat::kGuardianTravelCost + t,
                 static_cast<float>(gs.travel_cost[t]) / 2.0f);
      }
      set_feat(tok, site_feat::kGuardianPayCard, gs.pay_card ? 1.0f : 0.0f);
      set_feat(tok, site_feat::kGuardianBoonOneHot + static_cast<int>(gs.boon), 1.0f);
    }

    if (!disc && slot.tier == 1 && s.l1_site_deck_count > 0) {
      set_feat(tok, site_feat::kKnownBottomDeckMatchProb,
               std::min(1.0f, static_cast<float>(l1_bot_cnt) / static_cast<float>(s.l1_site_deck_count)));
    } else if (!disc && slot.tier == 2 && s.l2_site_deck_count > 0) {
      set_feat(tok, site_feat::kKnownBottomDeckMatchProb,
               std::min(1.0f, static_cast<float>(l2_bot_cnt) / static_cast<float>(s.l2_site_deck_count)));
    }

    const bool pri_legal = is_legal[static_cast<std::size_t>(encode_site_primary(site))];
    const bool sec_legal = is_legal[static_cast<std::size_t>(encode_site_secondary(site))];
    set_feat(tok, site_feat::kCanDigNow, (disc && pri_legal) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kCanDiscoverNow, (!disc && pri_legal) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kCanOvercomeNow, sec_legal ? 1.0f : 0.0f);
    const bool site_plan_sel = (budget_me.site_dig_realizable[site] > 0.5f) ||
                               (budget_me.site_discover_realizable[site] > 0.5f) ||
                               (budget_me.site_overcome_realizable[site] > 0.5f);
    set_feat(tok, site_feat::kPlanDigSelected,
             (budget_me.site_dig_realizable[site] > 0.5f) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kPlanDiscoverSelected,
             (budget_me.site_discover_realizable[site] > 0.5f) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kPlanOvercomeSelected,
             (budget_me.site_overcome_realizable[site] > 0.5f) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kPlannedYieldVp,
             site_plan_sel ? std::clamp(budget_me.site_planned_yield[site] / 15.0f, 0.0f, 1.0f)
                           : 0.0f);
    set_feat(tok, site_feat::kTravelDeficit,
             static_cast<float>(compute_travel_deficit(avail_travel_me, req)) / 4.0f);
    const bool is_pend = ((s.sub_phase == kPayTravel || s.sub_phase == kSelectSite ||
                           s.sub_phase == kDiscardCard) &&
                          (s.pending_target == site || s.pending_source == site));
    set_feat(tok, site_feat::kIsPendingTargetOrSource, is_pend ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kOvercomeAvoidsRound5Fear,
             (s.round == kNumRounds - 1 && occ == me && gid >= 0) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kDiscoverIsStochastic, (!disc) ? 1.0f : 0.0f);
    set_feat(tok, site_feat::kActionEndsTurn, (s.sub_phase == kTurnAction) ? 1.0f : 0.0f);

    tok[kEncoderRelKeyCol] = static_cast<float>(kRelSiteBase + site);
    if (occ == me) add_rel_link(tok, kRelPlayerMe);
    else if (occ == opp) add_rel_link(tok, kRelPlayerOpp);
    for (int t = 0; t < kNumTravelIcons; ++t) {
      if (req[t] > 0) add_rel_link(tok, kRelTravelCapBase + t);
    }
    if (!disc) add_rel_link(tok, kRelResCapBase + 1);
    if (gid >= 0 && gid < kNumGuardians) {
      add_rel_link(tok, kRelSpecGuard);
      for (int t = 0; t < kNumTravelIcons; ++t) {
        if (g_specs[static_cast<std::size_t>(gid)].travel_cost[t] > 0) {
          add_rel_link(tok, kRelTravelCapBase + t);
        }
      }
    }
    if (fu_idol >= 0) add_rel_link(tok, kRelSpecIdol);
  }

  // 4. kTokResearchNode (15 Bird or 17 Snake)
  const int node_ent_base = (temple_id == TempleId::kSnake) ? kEntSnakeNodeBase : kEntBirdNodeBase;
  const int cur_mag_vp =
      (s.lost_temple_rank[me] >= 1 && s.lost_temple_rank[me] <= 4)
          ? track.lost_temple_rank_vp[static_cast<std::size_t>(s.lost_temple_rank[me] - 1)]
          : track.nodes[static_cast<std::size_t>(
                std::clamp<int>(s.mag_node[me], 0, track.num_nodes - 1))]
                .mag_vp;
  const int cur_note_vp =
      track.nodes[static_cast<std::size_t>(
          std::clamp<int>(s.note_node[me], 0, track.num_nodes - 1))]
          .note_vp;
  for (int n = 0; n < track.num_nodes; ++n) {
    const auto& node = track.nodes[static_cast<std::size_t>(n)];
    float* tok = em.push(node_ent_base + n, kAnchorResearchBase + n, kTokResearchNode,
                         kPosResearchTrack, node.col_x, node.row);
    if (tok == nullptr) continue;

    set_feat(tok, research_feat::kRowNorm, static_cast<float>(node.row) / 8.0f);
    set_feat(tok, research_feat::kIsLostTemple, (node.row == 8) ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kAllowNotebook, node.allow_notebook ? 1.0f : 0.0f);

    int in_cnt = 0;
    bool any_idol = false;
    int max_fear = 0;
    ResourceVec min_cost = {99, 99, 99, 99, 99};
    bool mag_me_next = false, note_me_next = false, mag_opp_next = false, note_opp_next = false;
    int min_mag_def = 99, min_note_def = 99;
    float mag_delta_vp = 0.0f, note_delta_vp = 0.0f;

    for (int e_idx = 0; e_idx < track.num_edges; ++e_idx) {
      const auto& e = track.edges[static_cast<std::size_t>(e_idx)];
      if (e.to_node != n) continue;
      ++in_cnt;
      if (e.sacrifice_supply_idol) any_idol = true;
      max_fear = std::max<int>(max_fear, e.gain_fear);
      for (int r = 0; r < kNumResources; ++r) {
        min_cost[static_cast<std::size_t>(r)] =
            std::min(min_cost[static_cast<std::size_t>(r)], e.res_cost[static_cast<std::size_t>(r)]);
      }
      if (e.from_node == s.mag_node[me]) {
        mag_me_next = true;
        const ResourceVec dc = rules_internal::discounted_research_cost(e.res_cost, active_res_disc);
        int def = 0;
        for (int r = 0; r < kNumResources; ++r) def += std::max(0, dc[r] - s.resources[me][r]);
        if (e.sacrifice_supply_idol && s.supply_idols[me] <= 0) def += 3;
        min_mag_def = std::min(min_mag_def, def);
        const int nxt_vp =
            (n == lost_temple_node)
                ? ((s.lost_temple_rank[opp] > 0) ? track.lost_temple_rank_vp[1]
                                                 : track.lost_temple_rank_vp[0])
                : static_cast<int>(node.mag_vp);
        mag_delta_vp = std::clamp(
            static_cast<float>(nxt_vp - cur_mag_vp - e.gain_fear) / 15.0f, -1.0f, 1.0f);
      }
      if (e.from_node == s.note_node[me]) {
        note_me_next = true;
        const ResourceVec dc = rules_internal::discounted_research_cost(e.res_cost, active_res_disc);
        int def = 0;
        for (int r = 0; r < kNumResources; ++r) def += std::max(0, dc[r] - s.resources[me][r]);
        if (e.sacrifice_supply_idol && s.supply_idols[me] <= 0) def += 3;
        min_note_def = std::min(min_note_def, def);
        if (node.allow_notebook) {
          note_delta_vp = std::clamp(
              static_cast<float>(static_cast<int>(node.note_vp) - cur_note_vp - e.gain_fear) /
                  15.0f,
              -1.0f, 1.0f);
        }
      }
      if (e.from_node == s.mag_node[opp]) mag_opp_next = true;
      if (e.from_node == s.note_node[opp]) note_opp_next = true;
    }
    if (in_cnt == 0) min_cost = {0, 0, 0, 0, 0};

    set_feat(tok, research_feat::kInEdgeCount, static_cast<float>(in_cnt) / 3.0f);
    for (int r = 0; r < kNumResources; ++r) {
      set_feat(tok, research_feat::kMinInEdgeResCost + r, static_cast<float>(min_cost[r]) / 3.0f);
    }
    set_feat(tok, research_feat::kAnyInEdgeSacrificeIdol, any_idol ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kInEdgeFear, static_cast<float>(max_fear));
    set_feat(tok, research_feat::kMagVp, static_cast<float>(node.mag_vp) / 23.0f);
    set_feat(tok, research_feat::kMagEffectOneHot + static_cast<int>(node.mag_effect), 1.0f);
    for (int r = 0; r < kNumResources; ++r) {
      set_feat(tok, research_feat::kMagResGain + r,
               static_cast<float>(node.mag_res_gain[r]) / 3.0f);
    }
    set_feat(tok, research_feat::kNoteVp, static_cast<float>(node.note_vp) / 15.0f);
    set_feat(tok, research_feat::kNoteEffectOneHot + static_cast<int>(node.note_effect), 1.0f);
    for (int r = 0; r < kNumResources; ++r) {
      set_feat(tok, research_feat::kNoteResGain + r,
               static_cast<float>(node.note_res_gain[r]) / 3.0f);
    }
    for (int i = 0; i < s.node_bonus_count[n] && i < kMaxNodeBonuses; ++i) {
      const int b = s.node_bonus_tiles[n][i];
      if (b >= 0 && b < kNumResearchBonusKinds) {
        tok[kEncoderFeatOffset + research_feat::kBonusTileCounts + b] += 0.5f;
      }
    }
    set_feat(tok, research_feat::kSharedRowBonus, node.shared_row_bonus_choice ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kLostTempleBonusCount,
             (node.row == 8) ? static_cast<float>(s.lost_temple_bonus_count) / 4.0f : 0.0f);
    set_feat(tok, research_feat::kPresenceFlags + 0, s.mag_node[me] == n ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kPresenceFlags + 1, s.note_node[me] == n ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kPresenceFlags + 2, s.mag_node[opp] == n ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kPresenceFlags + 3, s.note_node[opp] == n ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kNextStepFromCurrent + 0, mag_me_next ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kNextStepFromCurrent + 1, note_me_next ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kNextStepFromCurrent + 2, mag_opp_next ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kNextStepFromCurrent + 3, note_opp_next ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kMeMagCanAdvanceNow,
             is_legal[static_cast<std::size_t>(encode_research_mag(n))] ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kMeNoteCanAdvanceNow,
             is_legal[static_cast<std::size_t>(encode_research_note(n))] ? 1.0f : 0.0f);
    const bool res_plan_sel = (budget_me.research_mag_realizable[n] > 0.5f) ||
                              (budget_me.research_note_realizable[n] > 0.5f);
    set_feat(tok, research_feat::kPlanMagSelected,
             (budget_me.research_mag_realizable[n] > 0.5f) ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kPlanNoteSelected,
             (budget_me.research_note_realizable[n] > 0.5f) ? 1.0f : 0.0f);
    set_feat(tok, research_feat::kPlannedYieldVp,
             res_plan_sel ? std::clamp(budget_me.research_planned_yield[n] / 15.0f, 0.0f, 1.0f)
                          : 0.0f);
    set_feat(tok, research_feat::kMeMagResDeficit,
             mag_me_next ? static_cast<float>(min_mag_def) / 6.0f : 1.0f);
    set_feat(tok, research_feat::kMeNoteResDeficit,
             (note_me_next && node.allow_notebook) ? static_cast<float>(min_note_def) / 6.0f : 1.0f);
    set_feat(tok, research_feat::kMeMagImmediateDeltaVp, mag_delta_vp);
    set_feat(tok, research_feat::kMeNoteImmediateDeltaVp, note_delta_vp);
    set_feat(tok, research_feat::kAdvanceEndsTurn, (s.sub_phase == kTurnAction) ? 1.0f : 0.0f);

    tok[kEncoderRelKeyCol] = static_cast<float>(kRelResearchBase + n);
    for (int e_idx = 0; e_idx < track.num_edges; ++e_idx) {
      const auto& e = track.edges[static_cast<std::size_t>(e_idx)];
      if (e.from_node == n) add_rel_link(tok, kRelResearchBase + e.to_node);
    }
    if (s.mag_node[me] == n || s.note_node[me] == n) add_rel_link(tok, kRelPlayerMe);
    if (s.mag_node[opp] == n || s.note_node[opp] == n) add_rel_link(tok, kRelPlayerOpp);
    if (any_idol) add_rel_link(tok, kRelSpecIdol);
  }

  // 5. kTokTempleStack (6 tokens)
  const int temple_ent_base =
      (temple_id == TempleId::kSnake) ? kEntSnakeTempleStackBase : kEntBirdTempleStackBase;
  for (int st_idx = 0; st_idx < kNumTempleStacks; ++st_idx) {
    float* tok = em.push(temple_ent_base + st_idx, kAnchorTempleStackBase + st_idx, kTokTempleStack);
    if (tok == nullptr) continue;

    const ResourceVec cost =
        rules_internal::discounted_research_cost(temple_stack_cost(temple_id, st_idx), active_res_disc);
    set_feat(tok, temple_feat::kStackOneHot + st_idx, 1.0f);
    set_feat(tok, temple_feat::kVpNorm,
             static_cast<float>(track.temple_stacks[static_cast<std::size_t>(st_idx)].vp) / 11.0f);
    set_feat(tok, temple_feat::kRemainingCount,
             static_cast<float>(s.temple_stack_counts[st_idx]) / 2.0f);
    int def = 0;
    for (int r = 0; r < kNumResources; ++r) {
      set_feat(tok, temple_feat::kResCost + r, static_cast<float>(cost[r]) / 4.0f);
      def += std::max(0, cost[r] - s.resources[me][r]);
    }
    set_feat(tok, temple_feat::kMeAtLostTemple, s.lost_temple_rank[me] > 0 ? 1.0f : 0.0f);
    set_feat(tok, temple_feat::kOppAtLostTemple, s.lost_temple_rank[opp] > 0 ? 1.0f : 0.0f);
    set_feat(tok, temple_feat::kMeCanAffordNow,
             is_legal[static_cast<std::size_t>(encode_temple_tile(st_idx))] ? 1.0f : 0.0f);
    const bool temple_plan_sel = (budget_me.temple_stack_realizable[st_idx] > 0.5f);
    set_feat(tok, temple_feat::kPlanBuySelected, temple_plan_sel ? 1.0f : 0.0f);
    set_feat(tok, temple_feat::kPlannedYieldVp,
             temple_plan_sel
                 ? std::clamp(budget_me.temple_planned_yield[st_idx] / 15.0f, 0.0f, 1.0f)
                 : 0.0f);
    set_feat(tok, temple_feat::kMeResDeficit, static_cast<float>(def) / 6.0f);

    tok[kEncoderRelKeyCol] = static_cast<float>(kRelTempleStackBase + st_idx);
    add_rel_link(tok, kRelResearchBase + lost_temple_node);
    for (int r = 0; r < kNumResources; ++r) {
      if (cost[r] > 0) add_rel_link(tok, kRelResCapBase + r);
    }
  }

  // 6. kTokMarketSlot (8 tokens: 0..5 row, 6=ItemTop, 7=ArtTop)
  const auto& asst_specs = assistants();
  std::array<bool, kNumCardInstances> in_market_row{};
  const auto m_mode = static_cast<PendingMode>(s.pending_mode);
  for (int slot = 0; slot < kMarketSlotsWithDeckTop; ++slot) {
    int cid = kEmptyCard;
    if (slot < kMarketRowSize) {
      cid = s.card_row[slot];
      if (cid >= 0 && cid < kNumCardInstances) in_market_row[static_cast<std::size_t>(cid)] = true;
    } else if (slot == 6 && s.sub_phase == kSelectMarketCard && m_mode == kMarketFishingRod) {
      cid = (s.current_player == me && s.pending_private_cards[me][0] >= 0)
                ? s.pending_private_cards[me][0]
                : s.pending_target;
    } else if (slot == 7 && s.sub_phase == kSelectMarketCard && m_mode == kMarketPrecisionCompass) {
      cid = (s.current_player == me && s.pending_private_cards[me][0] >= 0)
                ? s.pending_private_cards[me][0]
                : s.pending_target;
    }
    const bool valid_cid = (cid >= 0 && cid < kNumCardInstances);
    const int did = valid_cid ? instance_to_design(cid) : -1;
    const int ent = (did >= 0) ? (kEntCardDesignBase + did) : kEntNone;
    float* tok = em.push(ent, kAnchorMarketBase + slot, kTokMarketSlot);
    if (tok == nullptr) continue;

    const bool is_art = rules_internal::is_artifact_market_slot(s, slot);
    set_feat(tok, market_feat::kSlotOneHot + slot, 1.0f);
    set_feat(tok, market_feat::kIsDeckTop, slot >= kMarketRowSize ? 1.0f : 0.0f);
    set_feat(tok, market_feat::kIsOccupied, valid_cid ? 1.0f : 0.0f);
    set_feat(tok, market_feat::kIsArtifact, is_art ? 1.0f : 0.0f);

    const bool imminent = (slot < kMarketRowSize) &&
                          (slot == s.moon_staff_split - 1 || slot == s.moon_staff_split);
    set_feat(tok, market_feat::kMoonStaffExileImminent, imminent ? 1.0f : 0.0f);

    const bool me_can_buy = is_legal[static_cast<std::size_t>(encode_market_slot(slot))];
    const bool market_plan_sel = (budget_me.market_slot_realizable[slot] > 0.5f);
    set_feat(tok, market_feat::kMeCanBuyNow, me_can_buy ? 1.0f : 0.0f);
    set_feat(tok, market_feat::kPlanBuySelected, market_plan_sel ? 1.0f : 0.0f);
    set_feat(tok, market_feat::kPlannedYieldVp,
             market_plan_sel
                 ? std::clamp(budget_me.market_planned_yield[slot] / 15.0f, 0.0f, 1.0f)
                 : 0.0f);

    if (valid_cid) {
      const auto& spec = card_design(did);
      const float m_scale = budget_me.market_effect_realizable_scale[slot];
      int eff_cost = spec.buy_cost;
      if (s.sub_phase == kSelectMarketCard) {
        if (m_mode == kMarketFreeArtifact || m_mode == kMarketAirdrop ||
            m_mode == kMarketMonkeyMedallion) {
          eff_cost = 0;
        } else {
          eff_cost = std::max(0, static_cast<int>(spec.buy_cost) - std::max<int>(0, s.pending_discount));
        }
      }
      set_feat(tok, market_feat::kBaseBuyCost, static_cast<float>(spec.buy_cost) / 4.0f);
      set_feat(tok, market_feat::kEffectiveBuyCost, static_cast<float>(eff_cost) / 4.0f);
      set_feat(tok, market_feat::kVp, static_cast<float>(spec.vp) / 3.0f);
      for (int t = 0; t < kNumTravelIcons; ++t) {
        set_feat(tok, market_feat::kTravel + t, static_cast<float>(spec.travel[t]) / 2.0f);
      }
      set_feat(tok, market_feat::kEffectFlags + 0, spec.has_free_effect ? 1.0f : 0.0f);
      set_feat(tok, market_feat::kEffectFlags + 1, spec.has_main_effect ? 1.0f : 0.0f);
      set_feat(tok, market_feat::kEffectFlags + 2, spec.has_pass_alt_effect ? 1.0f : 0.0f);
      set_feat(tok, market_feat::kEffectFlags + 3, spec.exiles_self_on_play ? 1.0f : 0.0f);
      fill_card_effect_profile(did, tok + kEncoderFeatOffset + market_feat::kEffectProfile);
      set_feat(tok, market_feat::kPlanEffectRealizableScale, m_scale);

      const int res_idx = static_cast<int>(is_art ? Resource::kCompass : Resource::kCoin);
      bool can_buy_via_asst = false;
      if (slot < kMarketRowSize && s.passed[me] == 0 && s.sub_phase != kRoundEndKeep &&
          (s.current_player != me || (s.sub_phase == kTurnAction && s.main_action_done == 0))) {
        const int acnt = std::clamp<int>(s.player_assistant_count[me], 0, kMaxOwnedAssistants);
        for (int i = 0; i < acnt; ++i) {
          if (s.player_assistant_exhausted[me][i] != 0) continue;
          const int aid = s.player_assistants[me][i];
          if (aid < 0 || aid >= kNumAssistants) continue;
          const auto& aspec = asst_specs[static_cast<std::size_t>(aid)];
          if (!aspec.is_main_action) continue;
          const auto& side = (s.player_assistant_gold[me][i] != 0) ? aspec.gold : aspec.silver;
          if (side.buy_discount > 0 &&
              s.resources[me][res_idx] >=
                  std::max(0, static_cast<int>(spec.buy_cost) - side.buy_discount)) {
            can_buy_via_asst = true;
            break;
          }
        }
      }
      set_feat(tok, market_feat::kMeCanBuyViaAssistant, can_buy_via_asst ? 1.0f : 0.0f);

      bool opp_can = false;
      if (slot < kMarketRowSize && s.passed[opp] == 0) {
        if (s.current_player == opp && s.sub_phase == kSelectMarketCard) {
          const bool mode_ok =
              (m_mode == kMarketNormalBuy) ||
              (is_art && (m_mode == kMarketFreeArtifact || m_mode == kMarketArtifactDiscount ||
                          m_mode == kMarketPrecisionCompass || m_mode == kMarketWhip)) ||
              (!is_art && (m_mode == kMarketItemDiscount || m_mode == kMarketFishingRod ||
                           m_mode == kMarketAirdrop || m_mode == kMarketMonkeyMedallion));
          opp_can = mode_ok && (s.resources[opp][res_idx] >= eff_cost);
        } else {
          opp_can = (s.resources[opp][res_idx] >= spec.buy_cost);
        }
      }
      set_feat(tok, market_feat::kOppCanBuyNow, opp_can ? 1.0f : 0.0f);
      set_feat(tok, market_feat::kCostDeficit,
               static_cast<float>(std::max(0, eff_cost - s.resources[me][res_idx])) / 4.0f);

      tok[kEncoderRelKeyCol] = static_cast<float>(kRelMarketBase + slot);
      add_rel_link(tok, kRelResCapBase + res_idx);
      for (int t = 0; t < kNumTravelIcons; ++t) {
        if (spec.travel[t] > 0) add_rel_link(tok, kRelTravelCapBase + t);
      }
      add_card_capability_links(tok, did);
    } else {
      tok[kEncoderRelKeyCol] = static_cast<float>(kRelMarketBase + slot);
      add_rel_link(tok, kRelResCapBase + (is_art ? 1 : 0));
    }
  }

  // 7. kTokSupplyAssistant (3 supply stacks + snake_rescue_top + private_peek)
  auto emit_supply_asst = [&](int aid, int source_zone, int depth) {
    if (aid < 0 || aid >= kNumAssistants) return;
    float* tok = em.push(kEntAssistantBase + aid, kAnchorAssistantBase + aid, kTokSupplyAssistant);
    if (tok == nullptr) return;
    const auto& spec = asst_specs[static_cast<std::size_t>(aid)];
    set_feat(tok, supply_asst_feat::kSourceZoneOneHot + source_zone, 1.0f);
    set_feat(tok, supply_asst_feat::kStackDepth, static_cast<float>(depth) / 4.0f);
    set_feat(tok, supply_asst_feat::kIsMainAction, spec.is_main_action ? 1.0f : 0.0f);
    fill_assistant_side_spec(spec.silver, tok + kEncoderFeatOffset + supply_asst_feat::kSilverSpec);
    fill_assistant_side_spec(spec.gold, tok + kEncoderFeatOffset + supply_asst_feat::kGoldSpec);
    const bool act_now =
        (s.sub_phase == kSelectAssistant) &&
        (is_legal[static_cast<std::size_t>(encode_assistant_primary(aid))] ||
         is_legal[static_cast<std::size_t>(encode_assistant_secondary(aid))]);
    set_feat(tok, supply_asst_feat::kActionableNow, act_now ? 1.0f : 0.0f);
    set_feat(tok, supply_asst_feat::kPlanSelected,
             (budget_me.supply_assistant_realizable[aid] > 0.5f) ? 1.0f : 0.0f);

    tok[kEncoderRelKeyCol] = static_cast<float>(kRelSpecAsst);
    add_assistant_links(tok, spec.silver);
    add_assistant_links(tok, spec.gold);
  };

  for (int st_idx = 0; st_idx < kSupplyAssistants2P; ++st_idx) {
    if (s.supply_assistant_count[st_idx] > 0 && s.supply_assistant_top[st_idx] >= 0) {
      emit_supply_asst(s.supply_assistant_top[st_idx], st_idx, s.supply_assistant_count[st_idx]);
    }
  }
  if (s.snake_rescue_count > 0 && s.snake_rescue_top >= 0) {
    emit_supply_asst(s.snake_rescue_top, 3, s.snake_rescue_count);
  }
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    const int aid = s.pending_private_assistants[me][i];
    if (aid >= 0 && aid < kNumAssistants && aid != s.snake_rescue_top &&
        !em.used_anchors[static_cast<std::size_t>(kAnchorAssistantBase + aid)]) {
      emit_supply_asst(aid, 4, s.snake_rescue_count);
    }
  }

  // Helper to emit kTokOwnedAssistant for a seat
  auto emit_owned_assistants = [&](int p) {
    const bool is_me = (p == me);
    for (int i = 0; i < s.player_assistant_count[p] && i < kMaxOwnedAssistants; ++i) {
      const int aid = s.player_assistants[p][i];
      if (aid < 0 || aid >= kNumAssistants) continue;
      const int anchor = is_me ? (kAnchorAssistantBase + aid) : kAnchorNone;
      float* tok = em.push(kEntAssistantBase + aid, anchor, kTokOwnedAssistant);
      if (tok == nullptr) return;

      const auto& spec = asst_specs[static_cast<std::size_t>(aid)];
      const bool gold = (s.player_assistant_gold[p][i] != 0);
      const bool ready = (s.player_assistant_exhausted[p][i] == 0);
      const auto& active = gold ? spec.gold : spec.silver;

      set_feat(tok, owned_asst_feat::kIsMe, is_me ? 1.0f : 0.0f);
      set_feat(tok, owned_asst_feat::kIsGold, gold ? 1.0f : 0.0f);
      set_feat(tok, owned_asst_feat::kIsReady, ready ? 1.0f : 0.0f);
      set_feat(tok, owned_asst_feat::kIsMainAction, spec.is_main_action ? 1.0f : 0.0f);
      fill_assistant_side_spec(active, tok + kEncoderFeatOffset + owned_asst_feat::kActiveSpec);
      if (!gold) {
        for (int r = 0; r < kNumResources; ++r) {
          set_feat(tok, owned_asst_feat::kUpgradeDeltaSpec + r,
                   static_cast<float>(spec.gold.res_gain[r] - spec.silver.res_gain[r]) / 2.0f);
        }
        for (int t = 0; t < kNumTravelIcons; ++t) {
          set_feat(tok, owned_asst_feat::kUpgradeDeltaSpec + 5 + t,
                   static_cast<float>(spec.gold.travel_alt[t] - spec.silver.travel_alt[t]) / 2.0f);
        }
        set_feat(tok, owned_asst_feat::kUpgradeDeltaSpec + 9,
                 static_cast<float>(spec.gold.buy_discount - spec.silver.buy_discount) / 2.0f);
      }
      set_feat(tok, owned_asst_feat::kUsablePrimaryNow,
               (is_me && is_legal[static_cast<std::size_t>(encode_assistant_primary(aid))])
                   ? 1.0f
                   : 0.0f);
      set_feat(tok, owned_asst_feat::kUsableSecondaryNow,
               (is_me && is_legal[static_cast<std::size_t>(encode_assistant_secondary(aid))])
                   ? 1.0f
                   : 0.0f);
      set_feat(tok, owned_asst_feat::kPlanPrimarySelected,
               (is_me && budget_me.owned_assistant_realizable[aid] > 0.5f) ? 1.0f : 0.0f);
      set_feat(tok, owned_asst_feat::kPlanSecondarySelected,
               (is_me && budget_me.owned_assistant_secondary_realizable[aid] > 0.5f) ? 1.0f : 0.0f);

      int key = kRelSpecAsst;
      for (int t = kNumTravelIcons - 1; t >= 0; --t) {
        if (active.travel_alt[t] > 0) {
          key = kRelTravelCapBase + t;
          break;
        }
      }
      if (key == kRelSpecAsst) {
        for (int r = kNumResources - 1; r >= 0; --r) {
          if (active.res_gain[r] > 0) {
            key = kRelResCapBase + r;
            break;
          }
        }
      }
      tok[kEncoderRelKeyCol] = static_cast<float>(key);
      add_rel_link(tok, is_me ? kRelPlayerMe : kRelPlayerOpp);
      add_assistant_links(tok, active);
    }
  };

  // Helper to emit kTokOwnedGuardianBoon for a seat
  auto emit_owned_boons = [&](int p) {
    const bool is_me = (p == me);
    for (int i = 0; i < s.player_guardian_count[p] && i < kNumGuardians; ++i) {
      const int gid = s.player_guardians[p][i];
      if (gid < 0 || gid >= kNumGuardians) continue;
      const int anchor = is_me ? (kAnchorGuardianBoonBase + gid) : kAnchorNone;
      float* tok = em.push(kEntGuardianBase + gid, anchor, kTokOwnedGuardianBoon);
      if (tok == nullptr) return;

      const auto boon = g_specs[static_cast<std::size_t>(gid)].boon;
      const bool unused = (s.player_guardian_boon_used[p][i] == 0);
      set_feat(tok, boon_feat::kIsMe, is_me ? 1.0f : 0.0f);
      set_feat(tok, boon_feat::kIsUnused, unused ? 1.0f : 0.0f);
      set_feat(tok, boon_feat::kBoonOneHot + static_cast<int>(boon), 1.0f);
      set_feat(tok, boon_feat::kUsableNow,
               (is_me && is_legal[static_cast<std::size_t>(encode_guardian_boon(gid))]) ? 1.0f : 0.0f);
      set_feat(tok, boon_feat::kPlanSelected,
               (is_me && budget_me.guardian_boon_realizable[gid] > 0.5f) ? 1.0f : 0.0f);

      int key = kRelSpecGuard;
      if (boon == GuardianBoon::kTravelPlane) key = kRelTravelCapBase + 3;
      else if (boon == GuardianBoon::kTravelBoat) key = kRelTravelCapBase + 2;
      else if (boon == GuardianBoon::kTravelCar) key = kRelTravelCapBase + 1;
      else if (boon == GuardianBoon::kFreeExile) key = kRelSpecExile;
      tok[kEncoderRelKeyCol] = static_cast<float>(key);
      add_rel_link(tok, is_me ? kRelPlayerMe : kRelPlayerOpp);
      add_rel_link(tok, kRelSpecGuard);
      if (key >= kRelTravelCapBase && key < kRelTravelCapBase + 4) add_rel_link(tok, key);
    }
  };

  // 8 & 9 (me first: all anchored entities before unanchored opp/context tokens!)
  emit_owned_assistants(me);
  emit_owned_boons(me);

  // 10. kTokCard (anchored me cards first, then unanchored opp/deck/belief within max token budget)
  std::array<bool, kNumCardInstances> emitted_card{};
  auto emit_card = [&](int cid, int zone, int owner_cat, float dist_norm, bool exact_cohort,
                       bool draw_next, float belief_prob, bool allow_anchor) {
    if (cid < 0 || cid >= kNumCardInstances) return;
    const int did = instance_to_design(cid);
    const auto& spec = card_design(did);
    const int anchor = allow_anchor ? (kAnchorCardBase + cid) : kAnchorNone;
    float* tok = em.push(kEntCardDesignBase + did, anchor, kTokCard);
    if (tok == nullptr) return;
    emitted_card[static_cast<std::size_t>(cid)] = true;

    set_feat(tok, card_feat::kZoneOneHot + zone, 1.0f);
    set_feat(tok, card_feat::kOwnerOneHot + owner_cat, 1.0f);
    set_feat(tok, card_feat::kKindOneHot + static_cast<int>(spec.kind), 1.0f);
    set_feat(tok, card_feat::kBuyCost, static_cast<float>(spec.buy_cost) / 4.0f);
    set_feat(tok, card_feat::kVp, static_cast<float>(spec.vp) / 3.0f);
    for (int t = 0; t < kNumTravelIcons; ++t) {
      set_feat(tok, card_feat::kTravel + t, static_cast<float>(spec.travel[t]) / 2.0f);
    }
    float card_scale = 0.0f;
    if (zone == 0 || zone == 1 || zone == 4) {
      card_scale = budget_me.card_realizable_scale[cid];
    } else if (zone == 2 || zone == 3) {
      card_scale = 0.0f;
    } else if (zone == 5) {
      const auto& d_bud = (owner_cat == 0) ? budget_me : budget_opp;
      const int d_cnt = std::max<int>(1, s.deck_count[(owner_cat == 0) ? me : opp]);
      const int dist_est = static_cast<int>(std::lround(dist_norm * static_cast<float>(d_cnt)));
      if (s.round == kNumRounds - 1) {
        card_scale = (dist_est < d_bud.remaining_draws_cap) ? 0.75f : 0.0f;
      } else {
        card_scale = (dist_est < d_bud.remaining_draws_cap) ? 0.85f : 0.5f;
      }
    } else if (zone == 6) {
      if (s.passed[opp] != 0) {
        card_scale = (s.round == kNumRounds - 1) ? 0.0f : 0.5f;
      } else {
        card_scale = 1.0f;
      }
    }

    set_feat(tok, card_feat::kEffectFlags + 0, spec.has_free_effect ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kEffectFlags + 1, spec.has_main_effect ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kEffectFlags + 2, spec.has_pass_alt_effect ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kEffectFlags + 3, spec.exiles_self_on_play ? 1.0f : 0.0f);
    fill_card_effect_profile(did, tok + kEncoderFeatOffset + card_feat::kEffectProfile);

    set_feat(tok, card_feat::kDeckDistFromTopNorm, dist_norm);
    set_feat(tok, card_feat::kIsExactKnownCohort, exact_cohort ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kWillDrawNextRound, draw_next ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kOppHandBeliefProb, belief_prob);
    set_feat(tok, card_feat::kPlayablePrimaryNow,
             (allow_anchor && is_legal[static_cast<std::size_t>(encode_card_primary(cid))]) ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kUsableSecondaryNow,
             (allow_anchor && is_legal[static_cast<std::size_t>(encode_card_secondary(cid))]) ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kNeedTabletInHand,
             (zone == 0 && spec.kind == CardKind::kArtifact && s.resources[me][2] < 1) ? 1.0f : 0.0f);
    const bool card_plan_sel = (allow_anchor && budget_me.card_play_realizable[cid] > 0.5f);
    set_feat(tok, card_feat::kPlanPlaySelected, card_plan_sel ? 1.0f : 0.0f);
    set_feat(tok, card_feat::kPlanRealizableScale, card_scale);
    set_feat(tok, card_feat::kPlannedYieldVp,
             card_plan_sel ? std::clamp(budget_me.card_planned_yield[cid] / 15.0f, 0.0f, 1.0f)
                           : 0.0f);

    tok[kEncoderRelKeyCol] = static_cast<float>(card_rel_key(did, spec));
    if (owner_cat == 0) add_rel_link(tok, kRelPlayerMe);
    else if (owner_cat == 1) add_rel_link(tok, kRelPlayerOpp);
    for (int t = 0; t < kNumTravelIcons; ++t) {
      if (spec.travel[t] > 0) add_rel_link(tok, kRelTravelCapBase + t);
    }
    add_card_capability_links(tok, did);
    if (zone == 0) {
      if (did == 44 || did == 52 || did == 64) {
        add_rel_link(tok, kRelResearchBase + std::clamp<int>(s.mag_node[me], 0, track.num_nodes - 1));
        add_rel_link(tok, kRelResearchBase + std::clamp<int>(s.note_node[me], 0, track.num_nodes - 1));
      }
      if (did == 29) {
        for (int site = kL1SiteFirst; site < kL2SiteFirst; ++site) {
          if (s.site_discovered[site] != 0) {
            add_rel_link(tok, kRelSiteBase + site);
            break;
          }
        }
      }
    }
  };

  // Anchored me cards: zone 0=me_hand, 1=me_priv, 2=me_play, 4=exile_item
  std::array<int, kMaxHandSize> sorted_hand{};
  const int me_hcnt = std::clamp<int>(s.hand_count[me], 0, kMaxHandSize);
  for (int i = 0; i < me_hcnt; ++i) {
    sorted_hand[static_cast<std::size_t>(i)] = s.hand[me][i];
  }
  std::sort(sorted_hand.begin(), sorted_hand.begin() + me_hcnt);
  for (int i = 0; i < me_hcnt; ++i) {
    emit_card(sorted_hand[static_cast<std::size_t>(i)], 0, 0, 0.0f, true, false, 0.0f, true);
  }
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    emit_card(s.pending_private_cards[me][i], 1, 0, 0.0f, true, false, 0.0f, true);
  }
  auto emit_me_play = [&]() {
    for (int i = 0; i < s.play_area_count[me] && i < kMaxPlayAreaSize; ++i) {
      emit_card(s.play_area[me][i], 2, 0, 0.0f, true, false, 0.0f, true);
    }
  };
  auto emit_exile_items = [&]() {
    for (int i = 0; i < s.exile_count && i < kNumCardInstances; ++i) {
      const int cid = s.exile_cards[i];
      if (cid >= 0 && cid < kNumCardInstances && card_instance_spec(cid).kind == CardKind::kItem) {
        emit_card(cid, 4, 2, 0.0f, true, false, 0.0f, true);
      }
    }
  };
  if (s.sub_phase == kSelectExiledItem) {
    emit_exile_items();
    emit_me_play();
  } else {
    emit_me_play();
    emit_exile_items();
  }

  // 11. Unanchored opponent & belief context tokens (bounded by kEncoderMaxTokens = 127)
  if (em.count < kEncoderMaxTokens) emit_owned_assistants(opp);
  if (em.count < kEncoderMaxTokens) emit_owned_boons(opp);

  for (int i = 0; i < s.play_area_count[opp] && i < kMaxPlayAreaSize && em.count < kEncoderMaxTokens; ++i) {
    emit_card(s.play_area[opp][i], 3, 1, 0.0f, true, false, 0.0f, false);
  }

  if (arnak_tracker != nullptr && em.count < kEncoderMaxTokens) {
    auto emit_known_deck_for = [&](int p, int owner_cat) {
      const int d_cnt = std::max<int>(1, s.deck_count[p]);
      int pos = 0;
      for (const auto& coh : arnak_tracker->deck_cohorts(p)) {
        if (coh.exact_known) {
          for (std::size_t k = 0; k < coh.known_cards.size() && em.count < kEncoderMaxTokens; ++k) {
            const int cid = coh.known_cards[k];
            if (cid < 0 || cid >= kNumCardInstances || emitted_card[static_cast<std::size_t>(cid)]) {
              continue;
            }
            const int dist = pos + static_cast<int>(k);
            const float dist_norm = std::clamp(static_cast<float>(dist) / static_cast<float>(d_cnt), 0.0f, 1.0f);
            emit_card(cid, 5, owner_cat, dist_norm, true, dist < 5,
                      owner_cat == 1 ? arnak_tracker->card_in_opp_hand_prior(me, cid) : 0.0f, false);
          }
        }
        pos += std::max<int>(0, coh.remaining_slots);
      }
    };
    emit_known_deck_for(me, 0);
    emit_known_deck_for(opp, 1);
  }

  if (arnak_tracker != nullptr && em.count < kEncoderMaxTokens && s.hand_count[opp] > 0) {
    struct BeliefCand {
      int cid;
      float prior;
    };
    std::vector<BeliefCand> cands;
    cands.reserve(32);
    for (int cid = 0; cid < kNumCardInstances; ++cid) {
      if (emitted_card[static_cast<std::size_t>(cid)] || in_market_row[static_cast<std::size_t>(cid)]) {
        continue;
      }
      const float pr = arnak_tracker->card_in_opp_hand_prior(me, cid);
      if (pr > 1e-4f) cands.push_back({cid, pr});
    }
    std::sort(cands.begin(), cands.end(), [](const BeliefCand& a, const BeliefCand& b) {
      if (a.prior != b.prior) return a.prior > b.prior;
      return a.cid < b.cid;
    });
    const int lim = std::min<int>({kMaxOppBeliefCardTokens, static_cast<int>(cands.size()),
                                   kEncoderMaxTokens - em.count});
    for (int i = 0; i < lim; ++i) {
      emit_card(cands[static_cast<std::size_t>(i)].cid, 6, 1, 0.0f, false, false,
                cands[static_cast<std::size_t>(i)].prior, false);
    }
  }
}

}  // namespace board_ai::arnak
