#pragma once

#include <cstdint>
#include <initializer_list>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "tm_data.h"
#include "tm_state.h"

namespace board_ai::terraformingmars {

// Flags stored in PendingOp::flags.
namespace op_flag {
inline constexpr std::uint8_t kLastForest = 1u << 0;
inline constexpr std::uint8_t kResearchPhase = 1u << 1;
inline constexpr std::uint8_t kResearchAfterPay = 1u << 2;
inline constexpr std::uint8_t kMandatory = 1u << 3;
}  // namespace op_flag

// Placement modes for PendingOpKind::kPlaceCity (stored in PendingOp::param0).
enum class CityPlaceMode : std::int16_t {
  kNormal = 0,     // Standard land space not adjacent to any city
  kIsolated = 1,   // Land space next to no other tile (Research Outpost #020)
  kUrbanized = 2,  // Land space adjacent to >= 2 cities (Urbanized Area #120)
  kNoctis = 3,     // Noctis City reserved space (Tharsis hex.is_noctis)
  kCapital = 4,    // Standard city rules, places kTileCapital (#008)
  kLavaTube = 5,   // Empty volcanic land space ignoring adj cities; normal city fallback if no volcanic hexes (#P37)
};

// Placement modes for PendingOpKind::kPlaceSpecialTile (param0 = TMTileType, param1 = TilePlaceMode).
enum class TilePlaceMode : std::int16_t {
  kLand = 0,           // Any available non-reserved land space
  kOceanReserved = 1,  // Empty ocean-reserved space (Mohole Area #142)
  kVolcanic = 2,       // Empty volcanic land space (Lava Flows #140)
  kIsolated = 3,       // Empty land space next to no other tile (Natural Preserve #044)
  kAdjGreenery = 4,    // Empty land space adjacent to any greenery (Ecological Zone #128)
  kAdjCity = 5,        // Empty land space adjacent to any city (Industrial Center #123)
  kMiningArea = 6,     // Empty land space with steel/ti bonus adj to own tile (Mining Area #064)
  kMiningRights = 7,   // Empty land space with steel/ti bonus (Mining Rights #067)
};

// Placement modes for PendingOpKind::kPlaceGreenery (stored in PendingOp::param0).
enum class GreeneryPlaceMode : std::int16_t {
  kNormal = 0,         // Land space (adj to own tile if possible)
  kOceanReserved = 1,  // Ocean-reserved space (Mangrove #059, Protected Valley #174)
};

class TMRules final : public IGameRules {
 public:
  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  ActionId public_action(const IGameState& state_before, ActionId action) const override;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state,
                                         ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

// ========== Board, Global Tracks, Deck/Viz, Triggers, Milestones, Awards & Standard Projects (implemented in tm_rules_board.cpp) ==========

// Visibility mutations (implemented in tm_rules.cpp to enforce sole viz_ writer).
void tm_viz_reset_to_base(TMState& st, const char* field, std::initializer_list<int> idx);
void tm_viz_reveal_slot_to(TMState& st, const char* field, std::initializer_list<int> idx,
                           int player);

// Deck, hand, discard & viz_ maintenance
void push_pending_op(TMState& st, const PendingOp& op);
PendingOp pop_pending_op(TMState& st);
void add_card_to_hand(TMState& st, int player, int card_id);
int draw_raw_card(TMState& st, std::mt19937_64& rng);
int draw_cards_to_hand(TMState& st, int player, int count, std::mt19937_64& rng);
void discard_card(TMState& st, int card_id);
void discard_from_hand(TMState& st, int player, int card_id);
int reveal_draw_peek(TMState& st, int player, int count, std::mt19937_64& rng);
int reveal_draw_by_tag(TMState& st, int player, TMTag tag, int count,
                       std::mt19937_64& rng);

// Player resources, production, TR & global tracks
void gain_tr(TMState& st, int player, int steps);
void add_tr(TMState& st, int player, int delta);
bool can_reduce_prod(const TMStateData& d, int player, int res_type, int amount) noexcept;
void add_prod(TMState& st, int player, int res_type, int delta);
void add_res(TMState& st, int player, int res_type, int delta);
void increase_temp(TMState& st, int player, int steps);
void increase_oxy(TMState& st, int player, int steps);
void raise_temperature(TMState& st, int player, int steps);
void raise_oxygen(TMState& st, int player, int steps);
void place_tile(TMState& st, int player, int hex_id, TMTileType tile,
                std::mt19937_64& rng, bool grant_bonuses = true);

// Board & tableau queries
std::vector<int> legal_hexes_for_ocean(const TMStateData& d, int player,
                                       int available_mc_after_cost = -1);
std::vector<int> legal_hexes_for_greenery(const TMStateData& d, int player,
                                          GreeneryPlaceMode mode = GreeneryPlaceMode::kNormal,
                                          int available_mc_after_cost = -1);
std::vector<int> legal_hexes_for_city(const TMStateData& d, int player, CityPlaceMode mode,
                                      int available_mc_after_cost = -1);
std::vector<int> legal_hexes_for_special(const TMStateData& d, int player, TilePlaceMode mode,
                                         int available_mc_after_cost = -1);
std::vector<int> legal_hexes_for_land_claim(const TMStateData& d);
std::uint64_t compute_valid_hex_mask(const TMStateData& d, int player,
                                     PendingOpKind op_kind, int mode = 0,
                                     int available_mc_after_cost = -1) noexcept;

bool has_legal_ocean_hex(const TMStateData& d, int player,
                         int available_mc_after_cost = -1);
bool has_legal_greenery_hex(const TMStateData& d, int player,
                            GreeneryPlaceMode mode = GreeneryPlaceMode::kNormal,
                            int available_mc_after_cost = -1);
bool has_legal_city_hex(const TMStateData& d, int player,
                        CityPlaceMode mode = CityPlaceMode::kNormal,
                        int available_mc_after_cost = -1);
bool has_legal_special_hex(const TMStateData& d, int player, TilePlaceMode mode,
                           int available_mc_after_cost = -1);

int count_player_cities(const TMStateData& d, int player) noexcept;
int count_player_greeneries(const TMStateData& d, int player) noexcept;
int count_all_cities(const TMStateData& d) noexcept;
int count_all_greeneries(const TMStateData& d) noexcept;
int effective_tag_count(const TMStateData& d, int player, int tag,
                        bool include_wild = true) noexcept;
bool has_all_tags_with_wild(const TMStateData& d, int player,
                            std::initializer_list<TMTag> required) noexcept;
bool is_card_in_play(const TMStateData& d, int player, int card_id) noexcept;
bool has_protected_habitats(const TMStateData& d, int player) noexcept;

// Payment, discounts & affordability
int steel_value(const TMStateData& d, int player) noexcept;
int titanium_value(const TMStateData& d, int player) noexcept;
int compute_card_discount(const TMStateData& d, int player, int card_id) noexcept;
bool can_afford_mc_or_heat(const TMStateData& d, int player, int mc_cost) noexcept;
int max_payable_for_card(const TMStateData& d, int player,
                         bool allow_steel, bool allow_titanium,
                         bool allow_microbe = false) noexcept;
bool can_afford_cost(const TMStateData& d, int player, int cost,
                     bool allow_steel, bool allow_titanium,
                     bool allow_microbe = false) noexcept;
bool can_afford_card(const TMState& st, int player, int card_id) noexcept;
void start_payment(TMState& st, int player, int cost, bool allow_steel,
                   bool allow_titanium, const PendingOp& next_op,
                   bool allow_microbe = false, int reserve_heat = 0);

// Milestones, awards & standard projects
int milestone_cost(const TMStateData& d) noexcept;
int milestone_progress(const TMStateData& d, int player, int milestone_id) noexcept;
bool can_claim_milestone(const TMStateData& d, int player, int milestone_id) noexcept;
void claim_milestone(TMState& st, int player, int milestone_id);

int award_cost(const TMStateData& d) noexcept;
bool can_fund_award(const TMStateData& d, int player, int award_id) noexcept;
void fund_award(TMState& st, int player, int award_id);
void fund_award_free(TMState& st, int player, int award_id);

int standard_project_cost(const TMStateData& d, int player, ActionId stan_proj_action) noexcept;
bool can_play_standard_project(const TMStateData& d, int player, ActionId stan_proj_action) noexcept;
void apply_standard_project_effect(TMState& st, int player, ActionId stan_proj_action,
                                   std::mt19937_64& rng);

// Triggers & standard card effect dispatch
void trigger_on_card_played(TMState& st, int player, int card_id);
void on_card_played_triggers(TMState& st, int player, int card_id, std::mt19937_64& rng);
void trigger_on_prelude_played(TMState& st, int player, int prelude_id, std::mt19937_64& rng);
void push_opp_attack_ops(TMState& st, int player, int card_id);
void push_standard_card_effects(TMState& st, int player, int card_id,
                                std::mt19937_64& rng);

// ========== Card Play Interface (implemented in tm_rules_cards.cpp) ==========
// check_card_req checks global/tag/prod/resource requirements as well as
// card-specific pre-conditions (e.g. mandatory own-production decrease,
// mandatory board placement availability).
bool check_card_req(const TMStateData& d, int player, int card_id) noexcept;
void play_card_effect(TMState& st, int player, int card_id, std::mt19937_64& rng);
// Robotic Workforce (#086) helpers (target Building/Wild production box query & copy).
bool is_robotic_workforce_target(const TMStateData& d, int player, int target_card_id) noexcept;
void apply_robotic_workforce_copy(TMState& st, int player, int target_card_id);
bool is_robotic_workforce_prelude_target(const TMStateData& d, int player,
                                         int target_prelude_id) noexcept;
void apply_robotic_workforce_copy_prelude(TMState& st, int player, int target_prelude_id);

// PendingOp payload conventions pushed by tm_rules_cards.cpp:
// - kAddCardRes: card_id = source card, param0 = TMResType (or 0 = any with card_res>=1),
//                param1 = qty, flags = op_flag::kMandatory if target required (#149).
// - kStealRes: card_id = 123 (#124 Hired Raiders: steal <=2 steel or <=3 MC, or skip).
// - kFloodingPenalty: card_id = 187 (#188 Flooding), param0 = 4 (MC penalty to adj opp or skip).
// - kChooseBranch: card_id = 18/49/114/120/142/189 (card-specific OrOptions).
// - kSelectAmount: card_id = 151 (#152 Insulation), param0 = 1, param1 = heat_prod.
// - kCopyBuildingProd: card_id = 85 (#086 Robotic Workforce), flags = op_flag::kMandatory.

// ========== Active Cards & Pending Ops (implemented in tm_rules_actions.cpp) ==========
bool can_activate_card(const TMStateData& d, int player, int card_id) noexcept;
void activate_card(TMState& st, int player, int card_id, std::mt19937_64& rng);
void legal_actions_pending(const TMState& st, const PendingOp& op,
                           std::vector<ActionId>& out);
// Returns true if op was handled by tm_rules_actions.cpp, false for core ops.
bool apply_pending_action(TMState& st, const PendingOp& op, ActionId action,
                          std::mt19937_64& rng);

}  // namespace board_ai::terraformingmars
