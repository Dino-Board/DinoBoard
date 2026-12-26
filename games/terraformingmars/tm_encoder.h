#pragma once

// Variable-length Token Transformer encoder for Terraforming Mars (Base + Corporate Era +
// Prelude: 215 project cards, 35 preludes, 18 corporations, 4 64-hex maps, 1360-action space).
//
// Reads ONLY perspective-masked TMState fields and optional public-derived TMBeliefTracker
// summaries (never touches hidden slots or mutates visibility).

#include <initializer_list>
#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "tm_data.h"
#include "tm_state.h"

namespace board_ai::terraformingmars {

#define TM_GLOBAL_FEATURES(X)                                                                      \
  X(gen, 1) X(temp, 1) X(oxy, 1) X(oceans, 1)                                                      \
  X(temp_steps_left, 1) X(oxy_steps_left, 1) X(ocean_left, 1) X(total_params_left, 1)              \
  X(sum_heat_rate, 1) X(sum_plant_rate, 1) X(est_gens_left, 1) X(can_close_this_gen, 1)            \
  X(phase, 18) X(my_turn, 1) X(me_is_first, 1) X(opt_corporate_era, 1) X(opt_draft, 1)             \
  X(map_id, 4) X(opt_prelude, 1) X(prelude_deck_size, 1)                                           \
  X(milestones_claimed, 1) X(awards_funded, 1) X(next_award_cost, 1)                               \
  X(deck_size, 1) X(discard_size, 1) X(unseen_total_size, 1) X(unseen_deck_size, 1)                \
  X(known_discard_size, 1) X(unseen_tag_density, kNumTags) X(unseen_card_types, 3)               \
  X(unseen_special_counts, 6) X(reshuffle_count, 1) X(draft_round, 1) X(draft_dir, 1)              \
  X(vp_diff_est, 1)

#define TM_DECISION_FEATURES(X)                                                                    \
  X(to_move_me, 1) X(to_move_opp, 1) X(action_step, 1) X(phase, 17)                                \
  X(pay_rem, 1) X(pay_min_res, 4) X(pay_allow, 4) X(pay_used, 4)                                   \
  X(pick_min_card, 1) X(pick_count, 1) X(op_top, 1) X(top_op_kind, 30)                             \
  X(top_op_me, 1) X(top_op_opp, 1) X(top_op_card_cost, 1) X(top_op_param0, 1)                      \
  X(top_op_param1, 1) X(top_op_mandatory, 1) X(pending_below, 30) X(branch_avail, 6)               \
  X(stan_proj_avail, 6) X(can_heat_temp, 1) X(can_plant_greenery, 1)

// 3-Layer Feature Separation (feature-local indices 0..115; header occupies [0..6],
// RelationBias occupies [123..127]):
// - kTokPlayer (pf::*, 96 cols):
//   Layer 1 [0..74, 79..95]: accrued board facts + raw playable/affordable hand fact counts [94..95]
//   Layer 3 [75..78]: hand_summary[4] summed strictly over in_budget_plan == 1 (for me_)
#define TM_PLAYER_FEATURES(X)                                                                      \
  X(is_me, 1) X(is_opp, 1) X(is_to_move, 1) X(is_first, 1) X(passed, 1) X(tr, 1)                   \
  X(res, kNumStdRes) X(prod, kNumStdRes) X(steel_val, 1) X(ti_val, 1) X(greenery_cost, 1)          \
  X(tags, kNumTags) X(hand_count, 1) X(played_count, 1) X(event_count, 1)                          \
  X(corp_id, kNumCorporations) X(discounts, 6) X(indentured_discount, 1) X(req_leeway, 1)          \
  X(protected_habitats, 1) X(terraformed_this_gen, 1)                                              \
  X(vp_tr, 1) X(vp_milestones, 1) X(vp_awards, 1) X(vp_greeneries, 1) X(vp_cities, 1)              \
  X(vp_static_cards, 1) X(vp_dynamic_cards, 1) X(vp_potential_greeneries, 1) X(vp_tiebreak_mc, 1)  \
  X(projected_total_vp, 1) X(unfunded_award_lead, 1) X(hand_summary, 4) X(opp_behavior, 12)        \
  X(has_tracker, 1) X(played_prelude_count, 1) X(unplayed_prelude_count, 1)                        \
  X(playable_now_hand_fact_count, 1) X(affordable_hand_fact_count, 1)

// - kTokCard & kTokPrelude (cf::*, 88 cols; is_prelude_token = 0 vs 1):
//   Layer 1 [0..82]: per-candidate independent facts (NEVER zeroed by greedy budget!)
//   Layer 2 [83]:    in_budget_plan (1.0f if selected by canonical-ID greedy budget pass)
//   Layer 3 [84..87]: planned_immediate_vp, planned_endgame_vp, planned_prod_npv, planned_net_ev
#define TM_CARD_FEATURES(X)                                                                        \
  X(loc, 4) X(card_type, 3) X(base_cost, 1) X(effective_mc_cost, 1) X(discount_amt, 1)             \
  X(affordable_fact, 1) X(playable_now_fact, 1) X(tags, kNumTags)                                  \
  X(has_req, 1) X(req_ok_fact, 1) X(req_steps_away, 1) X(req_is_min, 1) X(req_is_max, 1)           \
  X(has_action, 1) X(active_ready_fact, 1) X(active_used, 1) X(holds_res, 6) X(card_res, 1)        \
  X(delta_prod, kNumStdRes) X(delta_res, kNumStdRes)                                               \
  X(delta_tr, 1) X(delta_temp, 1) X(delta_oxy, 1) X(delta_ocean, 1)                                \
  X(draw_cards, 1) X(draw_keep, 1) X(places_city, 1) X(places_greenery, 1) X(places_special, 1)    \
  X(grants_discounts, 6) X(opp_prod_attack, 1) X(opp_res_attack, 1)                                \
  X(static_vp, 1) X(tableau_dynamic_vp, 1) X(immediate_rebate_fact, 1)                             \
  X(is_rw_target, 1) X(chosen_setup_or_buy, 1) X(opp_can_play_if_peek, 1) X(is_corporate_era, 1)   \
  X(is_prelude_card, 1) X(is_prelude_token, 1)                                                     \
  X(has_place_fact, 1) X(target_ok_fact, 1) X(synergy_fact, 4)                                     \
  X(in_budget_plan, 1)                                                                             \
  X(planned_immediate_vp, 1) X(planned_endgame_vp, 1) X(planned_prod_npv, 1) X(planned_net_ev, 1)

#define TM_SUSPECT_FEATURES(X)                                                                     \
  X(prob, 1) X(known_exact, 1) X(age_gens, 1) X(req_met_now, 1) X(req_steps_away, 1)               \
  X(opp_can_play_now, 1) X(opp_effective_mc_cost, 1) X(threats, 5)                                 \
  X(card_type, 3) X(base_cost, 1) X(tags, kNumTags) X(delta_prod, kNumStdRes) X(delta_params, 4)   \
  X(places_tile, 3) X(static_vp, 1) X(opp_prod_npv, 1)

#define TM_CORP_FEATURES(X)                                                                        \
  X(role, 3) X(corp_id, kNumCorporations) X(starting_mc, 1)                                        \
  X(starting_prod, kNumStdRes) X(starting_res, kNumStdRes) X(tags, kNumTags)                       \
  X(has_first_action, 1) X(has_active_action, 1) X(corp_active, 1) X(is_prelude_corp, 1)           \
  X(mechanics, 6) X(triggers, 10)

// - kTokMilestoneAward (mf::*, 43 cols):
//   Layer 1 [0..39]: independent progress, lead, claimable_now_fact, funded_award_vp_diff
//   Layer 2 [40]:    in_budget_plan
//   Layer 3 [41..42]: planned_vp, planned_net_vp (0.0f when in_budget_plan == 0)
#define TM_MA_FEATURES(X)                                                                          \
  X(kind, 2) X(index, 5) X(semantic_kind, 20) X(status, 4) X(cost, 1)                              \
  X(my_progress, 1) X(opp_progress, 1) X(lead_diff, 1)                                             \
  X(claimable_now_fact, 1) X(opp_claimable_now_fact, 1)                                            \
  X(me_target_gap, 1) X(opp_target_gap, 1) X(funded_award_vp_diff, 1)                              \
  X(in_budget_plan, 1) X(planned_vp, 1) X(planned_net_vp, 1)

// - kTokHexCell (hf::*, 50 cols):
//   Layer 1 [0..48]: terrain, tile, bonuses, adjacency, can_place_{ocean,greenery,city}_fact
//   Layer 3 [49]:    planned_reserved_hex (1.0f iff reserved by an in_budget_plan == 1 card/prelude)
#define TM_HEX_FEATURES(X)                                                                         \
  X(terrain, 5) X(tile_type, 15) X(tile_cat, 4) X(owner, 3) X(land_claim, 3) X(bonuses, 7)         \
  X(place_cost_mc, 1) X(adj_oceans, 1) X(adj_my_cities, 1) X(adj_opp_cities, 1)                    \
  X(adj_my_greeneries, 1) X(adj_opp_greeneries, 1) X(adj_any_tile, 1)                              \
  X(is_legal_hex, 1) X(has_adj_own, 1)                                                             \
  X(can_place_ocean_fact, 1) X(can_place_greenery_fact, 1) X(can_place_city_fact, 1)               \
  X(planned_reserved_hex, 1)

#define TM_FEATURE_ENUM(name, width) name, name##_last = name + (width) - 1,
namespace gf { enum : int { TM_GLOBAL_FEATURES(TM_FEATURE_ENUM) kCount }; }
namespace df { enum : int { TM_DECISION_FEATURES(TM_FEATURE_ENUM) kCount }; }
namespace pf { enum : int { TM_PLAYER_FEATURES(TM_FEATURE_ENUM) kCount }; }
namespace cf {
enum : int { TM_CARD_FEATURES(TM_FEATURE_ENUM) kCount };
inline constexpr int can_afford_now = affordable_fact;
inline constexpr int can_play_now = playable_now_fact;
inline constexpr int req_ok = req_ok_fact;
inline constexpr int active_ready = active_ready_fact;
inline constexpr int dynamic_vp = tableau_dynamic_vp;
inline constexpr int immediate_rebate = immediate_rebate_fact;
inline constexpr int prod_npv = planned_prod_npv;
}  // namespace cf
namespace sf { enum : int { TM_SUSPECT_FEATURES(TM_FEATURE_ENUM) kCount }; }
namespace rf { enum : int { TM_CORP_FEATURES(TM_FEATURE_ENUM) kCount }; }
namespace mf {
enum : int { TM_MA_FEATURES(TM_FEATURE_ENUM) kCount };
inline constexpr int can_me_act = claimable_now_fact;
inline constexpr int can_opp_act = opp_claimable_now_fact;
inline constexpr int award_vp_diff = funded_award_vp_diff;
}  // namespace mf
namespace hf { enum : int { TM_HEX_FEATURES(TM_FEATURE_ENUM) kCount }; }
#undef TM_FEATURE_ENUM

constexpr int max_feature_width(std::initializer_list<int> widths) {
  int out = 0;
  for (int w : widths) out = w > out ? w : out;
  return out;
}

/// Variable-length Token Transformer encoder for Terraforming Mars.
class TMTokenEncoder final : public IFeatureEncoder {
 public:
  enum TokenType : int {
    kTokGlobal = 0,
    kTokDecision = 1,
    kTokPlayer = 2,
    kTokCard = 3,
    kTokOppSuspectCard = 4,
    kTokCorp = 5,
    kTokMilestoneAward = 6,
    kTokHexCell = 7,
    kTokenTypeCount = 8,
  };

  // Token header: [valid, entity_id, anchor_id, token_type, board_group, q, r].
  static constexpr int kHeader = 7;
  static constexpr int kFeatures = 116;
  static constexpr int kRelKeyCol = kHeader + kFeatures;  // 123
  static constexpr int kRelLinkCol = kRelKeyCol + 1;      // 124
  static constexpr int kRelLinkCount = 4;
  static constexpr int kRelCols = 1 + kRelLinkCount;      // 5
  static constexpr int kRelMaxId = 80;
  static constexpr int kTokenDim = kHeader + kFeatures + kRelCols;  // 128
  static constexpr int kMaxTokens = 384;

  static_assert(kTokenDim % 8 == 0, "kTokenDim must be 8-aligned for FP16 Tensor Cores");
  static_assert(max_feature_width({gf::kCount, df::kCount, pf::kCount, cf::kCount,
                                   sf::kCount, rf::kCount, mf::kCount, hf::kCount}) <= kFeatures,
                "Feature block exceeds kFeatures");

  // Entity IDs: 0 = none, 1..215 = ProjectCard, 216..233 = Corp, 234..268 = Prelude, 269 = HiddenCard.
  static constexpr int kEntityCard = 1;
  static constexpr int kEntityCorp = kEntityCard + kNumProjectCards;        // 216
  static constexpr int kEntityPrelude = kEntityCorp + kNumCorporations;     // 234
  static constexpr int kEntityHiddenCard = kEntityPrelude + kNumPreludes;   // 269
  static constexpr int kNumEntities = kEntityHiddenCard + 1;                // 270

  // Pointer heads.
  static constexpr int kHeadPrimary = 0;   // Play / Acquire / Corp / Prelude / Milestone / Award / Hex
  static constexpr int kHeadActivate = 1;  // ActivateCard / ActivateCorp
  static constexpr int kHeadDiscard = 2;   // DiscardCard (Sell Patents / DiscardHand)
  static constexpr int kHeadTarget = 3;    // TargetCard / TargetPlayer
  static constexpr int kNumHeads = 4;

  // 0-based anchor indices; header column [2] emits (anchor_idx + 1), 0 = unbound.
  static constexpr int kAnchorHand = 0;                                   // 0..214
  static constexpr int kAnchorPeek = kAnchorHand + kNumProjectCards;      // 215..429
  static constexpr int kAnchorTableau = kAnchorPeek + kNumProjectCards;   // 430..644
  static constexpr int kAnchorCorp = kAnchorTableau + kNumProjectCards;   // 645..662
  static constexpr int kAnchorPrelude = kAnchorCorp + kNumCorporations;   // 663..697
  static constexpr int kAnchorMilestone = kAnchorPrelude + kNumPreludes;  // 698..702
  static constexpr int kAnchorAward = kAnchorMilestone + kMilestonesCount;// 703..707
  static constexpr int kAnchorHex = kAnchorAward + kAwardsCount;          // 708..771
  static constexpr int kAnchorPlayer = kAnchorHex + kNumMapHexes;         // 772..776
  static constexpr int kNumAnchors = kAnchorPlayer + kMaxPlayers;         // 777

  TMTokenEncoder();

  int action_space() const override { return kNumActions; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state,
                       int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::terraformingmars
