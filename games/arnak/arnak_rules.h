#ifndef BOARD_AI_GAMES_ARNAK_ARNAK_RULES_H_
#define BOARD_AI_GAMES_ARNAK_ARNAK_RULES_H_

#include <cstdint>
#include <initializer_list>
#include <random>
#include <vector>

#include "engine/core/game_interfaces.h"
#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_state.h"

namespace board_ai::arnak {

// ---- Public Event Protocol Tags (for ArnakBeliefTracker deck-queue & action encoding) ----------
enum ArnakEventKind : std::int32_t {
  kEvNone = 0,
  kEvDrawTop = 1,                  // a=count
  kEvDrawBottom = 2,               // a=count
  kEvItemToDeckBottom = 3,         // a=card_instance
  kEvCardToDeckTop = 4,            // a=card_instance (-1 if hidden), b=known_public_flag (0/1)
  kEvCardToHandPublic = 5,         // a=card_instance (e.g., Airdrop, Hammer, Medallion, Whip)
  kEvCardPlayed = 6,               // a=card_instance
  kEvCardExiled = 7,               // a=card_instance (-1 if hidden from hand), b=from_hand_flag
  kEvRoundEndShuffleToBottom = 8,  // a=kept_hand_count, b=discarded_from_hand, c=play_area_count
  kEvSiteTileToBottom = 9,         // a=tier (1 or 2), b=site_tile_id (Guiding Skull / Stone)
  kEvActionSummary = 10,           // a=ArnakActionCategory, b=target_id, c=aux_id
};

enum ArnakActionCategory : std::int32_t {
  kCatPlayCard = 1,
  kCatBuyMarket = 2,
  kCatDigSite = 3,
  kCatDiscoverSite = 4,
  kCatOvercomeGuardian = 5,
  kCatResearchMag = 6,
  kCatResearchNote = 7,
  kCatBuyTempleTile = 8,
  kCatUseAssistant = 9,
  kCatPlaceIdol = 10,
  kCatGuardianBoon = 11,
  kCatPassRound = 12,
};

struct ArnakEventRecord {
  ArnakEventKind kind = kEvNone;
  std::int32_t player = -1;
  std::int32_t a = 0;
  std::int32_t b = 0;
  std::int32_t c = 0;
};

enum ArnakChanceDomain : std::uint32_t {
  kChanceDrawDeckTop = 1,
  kChanceDrawDeckBottom = 2,
  kChanceMarketRefill = 3,
  kChanceRevealL1Site = 4,
  kChanceRevealL2Site = 5,
  kChanceRevealGuardian = 6,
  kChanceRevealFacedownIdol = 7,
  kChanceRevealLostTempleBonus = 8,
  kChanceRevealAssistantStack = 9,
  kChanceRevealSnakeRescue = 10,
  kChanceRoundEndShuffle = 11,
};

struct ArnakExecTrace {
  std::uint64_t chance_hash = 0;
  std::vector<ArnakEventRecord> events{};
};

void mix_chance_hash(std::uint64_t* h, std::uint32_t domain, int value) noexcept;
void mix_chance_token(ArnakExecTrace* trace, std::uint32_t domain, int value) noexcept;
void record_event(ArnakExecTrace* trace, ArnakEventKind kind, int player,
                  int a = 0, int b = 0, int c = 0);
PublicEvent to_public_event(const ArnakEventRecord& ev, int perspective_player);

// ---- Callback hook implemented in arnak_rules.cpp (80-card effect dispatcher) ------------------
namespace rules_internal {

// Implemented in arnak_rules.cpp (Phase P2b-2). Invoked when playing a card from hand OR when
// buying/gaining an Artifact into play_area (`from_artifact_buy = true` executes its effect free).
void resolve_card_effect(ArnakStateData& s, int p, int design_id, bool from_artifact_buy,
                         std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);
bool can_play_card_effect(const ArnakStateData& s, int p, int card_inst, bool is_pass_alt);

// ---- Hand, Deck, PlayArea, Exile & Fear Helpers ------------------------------------------------
bool hand_contains(const ArnakStateData& s, int p, int card_inst) noexcept;
void add_card_to_hand(ArnakStateData& s, int p, int card_inst);
bool remove_card_from_hand(ArnakStateData& s, int p, int card_inst);
void add_card_to_play_area(ArnakStateData& s, int p, int card_inst);
bool remove_card_from_play_area(ArnakStateData& s, int p, int card_inst);
void add_card_to_exile(ArnakStateData& s, int card_inst);
bool remove_card_from_exile(ArnakStateData& s, int card_inst);

void put_card_to_deck_bottom(ArnakStateData& s, int p, int card_inst, bool emit_item_ev = false,
                             ArnakExecTrace* trace = nullptr);
void put_card_to_deck_top(ArnakStateData& s, int p, int card_inst, bool known_public,
                          ArnakExecTrace* trace = nullptr);
int draw_from_deck_top(ArnakStateData& s, int p, int count, ArnakExecTrace* trace = nullptr);
int draw_from_deck_bottom(ArnakStateData& s, int p, int count, ArnakExecTrace* trace = nullptr);
void gain_fear_card(ArnakStateData& s, int p, int count = 1, ArnakExecTrace* trace = nullptr);
void push_site_tile_to_bottom(ArnakStateData& s, int tier, int tile_id,
                              ArnakExecTrace* trace = nullptr);

// ---- Continuation Queue & Turn Lifecycle -------------------------------------------------------
void clear_pending_registers(ArnakStateData& s) noexcept;
void clear_pending_private(ArnakStateData& s, int p) noexcept;
bool push_continuation(ArnakStateData& s, SubPhase phase, PendingMode mode, int arg = -1) noexcept;
bool push_continuation_front(ArnakStateData& s, SubPhase phase, PendingMode mode,
                             int arg = -1) noexcept;
void advance_continuation(ArnakStateData& s, std::mt19937_64& rng,
                          ArnakExecTrace* trace = nullptr);
void finish_main_or_free_step(ArnakStateData& s, bool was_main_action, std::mt19937_64& rng,
                              ArnakExecTrace* trace = nullptr);
void end_player_turn(ArnakStateData& s, std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);
void pass_player_for_round(ArnakStateData& s, int p, std::mt19937_64& rng,
                           ArnakExecTrace* trace = nullptr);

// ---- Travel Feasibility & Micro-Step Payment Solver --------------------------------------------
bool hall_travel_covers(const TravelVec& avail, const TravelVec& req) noexcept;
TravelVec card_travel_value(const ArnakStateData& s, int p, int card_inst) noexcept;
TravelVec total_available_travel(const ArnakStateData& s, int p, int exclude_card_inst = -1,
                                 int reserved_coins = 0, int exclude_asst_id = -1,
                                 int exclude_guardian_id = -1) noexcept;
TravelVec apply_travel_discount(const TravelVec& raw_req, const TravelVec& avail_after,
                                const TravelVec& discount) noexcept;
bool can_pay_travel(const ArnakStateData& s, int p, const TravelVec& req,
                    int exclude_card_inst = -1, int reserved_coins = 0) noexcept;
bool travel_req_satisfied(const ArnakStateData& s) noexcept;
void begin_travel_payment(ArnakStateData& s, int p, const TravelVec& req, PendingMode mode,
                          int target, int discount = 0, std::mt19937_64* rng = nullptr,
                          ArnakExecTrace* trace = nullptr);
void legal_pay_travel_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_pay_travel_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                             ArnakExecTrace* trace = nullptr);

// ---- Market Row & Buying / Gaining Cards -------------------------------------------------------
bool is_artifact_market_slot(const ArnakStateData& s, int slot) noexcept;
void refill_market_slot(ArnakStateData& s, int slot, ArnakExecTrace* trace = nullptr);
int effective_market_card_cost(const ArnakStateData& s, int card_inst, PendingMode mode,
                               int discount) noexcept;
bool can_acquire_market_slot(const ArnakStateData& s, int p, int slot, PendingMode mode,
                             int discount) noexcept;
bool has_any_acquirable_market_slot(const ArnakStateData& s, int p, PendingMode mode,
                                    int discount) noexcept;
void legal_select_market_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void buy_market_card(ArnakStateData& s, int p, int slot, PendingMode mode, int discount,
                     std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);

// ---- Sites (Dig / Discover / Effects) & Guardians (Overcome / Boons) ---------------------------
inline int effective_site_tile(const ArnakStateData& s, int site_id) noexcept {
  if (site_id < 0 || site_id >= kNumBoardSites) return -1;
  const int tid = s.site_tile[site_id];
  if (site_id < kNumCampsites) {
    return (tid >= 0 && tid < kNumCampsites) ? tid : site_id;
  }
  return tid;
}
bool can_activate_site_effect(const ArnakStateData& s, int p, int tier, int tile_id) noexcept;
void resolve_site_tile_effect(ArnakStateData& s, int p, int tier, int tile_id,
                              std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);
void resolve_idol_bonus(ArnakStateData& s, int p, IdolBonus bonus, std::mt19937_64& rng,
                        ArnakExecTrace* trace = nullptr);
bool can_dig_site(const ArnakStateData& s, int p, int site_id,
                  const TravelVec& travel_disc = {0, 0, 0, 0}) noexcept;
void start_dig_site(ArnakStateData& s, int p, int site_id, const TravelVec& travel_disc,
                    std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);
bool can_discover_site(const ArnakStateData& s, int p, int site_id, int compass_disc = 0,
                       const TravelVec& travel_disc = {0, 0, 0, 0}) noexcept;
void start_discover_site(ArnakStateData& s, int p, int site_id, int compass_disc,
                         const TravelVec& travel_disc, std::mt19937_64& rng,
                         ArnakExecTrace* trace = nullptr);
void complete_site_travel(ArnakStateData& s, std::mt19937_64& rng,
                          ArnakExecTrace* trace = nullptr);

bool can_overcome_guardian_at_site(const ArnakStateData& s, int p, int site_id,
                                   bool free_cost = false) noexcept;
void start_overcome_guardian(ArnakStateData& s, int p, int site_id, bool free_cost,
                             std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);
void complete_overcome_guardian(ArnakStateData& s, int p, int site_id, std::mt19937_64& rng,
                                ArnakExecTrace* trace = nullptr);
bool can_use_guardian_boon(const ArnakStateData& s, int p, int guardian_id) noexcept;
void use_guardian_boon(ArnakStateData& s, int p, int guardian_id, std::mt19937_64& rng,
                       ArnakExecTrace* trace = nullptr);

// ---- Research Track & Temple Tiles -------------------------------------------------------------
// discount_flags bitmask: 0=normal, 1=free (Journal), 2=Ara-Anu (-1 Jewel),
//                         4=Inscribed Blade (-1 Arrowhead), 8=Inscribed Blade (-2 Tablets).
ResourceVec discounted_research_cost(const ResourceVec& base, std::uint8_t discount_flags) noexcept;
bool can_advance_research(const ArnakStateData& s, int p, bool is_notebook, int to_node,
                          std::uint8_t discount_flags = 0) noexcept;
void advance_research(ArnakStateData& s, int p, bool is_notebook, int to_node,
                      std::uint8_t discount_flags, std::mt19937_64& rng,
                      ArnakExecTrace* trace = nullptr);
void resolve_research_bonus(ArnakStateData& s, int p, ResearchBonus bonus, std::mt19937_64& rng,
                            ArnakExecTrace* trace = nullptr);
void legal_select_research_bonus_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_select_research_bonus_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                        ArnakExecTrace* trace = nullptr);
bool can_buy_temple_tile(const ArnakStateData& s, int p, int stack_id,
                         std::uint8_t discount_flags = 0) noexcept;
void buy_temple_tile(ArnakStateData& s, int p, int stack_id, std::uint8_t discount_flags,
                     std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);

// ---- Idol Slots & Assistants (Use / Recruit / Upgrade / Refresh / Rescue / Swap) ---------------
bool can_place_idol_slot(const ArnakStateData& s, int p, int effect_idx) noexcept;
void place_idol_slot(ArnakStateData& s, int p, int effect_idx, std::mt19937_64& rng,
                     ArnakExecTrace* trace = nullptr);
int find_owned_assistant_slot(const ArnakStateData& s, int p, int asst_id) noexcept;
bool can_use_owned_assistant(const ArnakStateData& s, int p, int asst_id,
                             bool secondary_mode) noexcept;
void use_owned_assistant(ArnakStateData& s, int p, int asst_id, bool secondary_mode,
                         std::mt19937_64& rng, ArnakExecTrace* trace = nullptr);
void execute_assistant_side_effect(ArnakStateData& s, int p, int asst_id, bool is_gold,
                                   bool secondary_mode, std::mt19937_64& rng,
                                   ArnakExecTrace* trace = nullptr);
void enter_or_queue_subphase(ArnakStateData& s, SubPhase phase, PendingMode mode,
                             int arg = -1, bool optional_skip = true,
                             ArnakExecTrace* trace = nullptr);
void legal_select_assistant_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_select_assistant_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                   ArnakExecTrace* trace = nullptr);

// ---- Generic Core Micro-Phases (Exile, Discard, Upgrade, Binary, RoundEndKeep) -----------------
bool has_exilable_card_or_tile(const ArnakStateData& s, int p, bool allow_play_area = true,
                               bool allow_fear_tile = false) noexcept;
void legal_exile_card_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_exile_card_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                             ArnakExecTrace* trace = nullptr);
void legal_discard_card_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_discard_card_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                               ArnakExecTrace* trace = nullptr);
void legal_resource_upgrade_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_resource_upgrade_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                   ArnakExecTrace* trace = nullptr);
void legal_core_binary_choice_actions(const ArnakStateData& s, std::vector<ActionId>* out);
bool apply_core_binary_choice_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                     ArnakExecTrace* trace = nullptr);

// ---- Round-End Cleanup Sequence (Official 4-Step Order) ----------------------------------------
void begin_round_end_cleanup(ArnakStateData& s, std::mt19937_64& rng,
                             ArnakExecTrace* trace = nullptr);
void legal_round_end_keep_actions(const ArnakStateData& s, std::vector<ActionId>* out);
void apply_round_end_keep_action(ArnakStateData& s, ActionId action, std::mt19937_64& rng,
                                 ArnakExecTrace* trace = nullptr);
void arnak_viz_reveal_slot_to(IGameState& state, const char* field,
                              std::initializer_list<int> idx, int player);

}  // namespace rules_internal

// ---- ArnakRules (IGameRules implementation: top-level dispatch in arnak_rules.cpp) -------------
class ArnakRules final : public IGameRules {
 public:
  ArnakRules() = default;
  ~ArnakRules() override = default;

  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  std::vector<ChanceOutcome> enumerate_after_action(const IGameState& state,
                                                    ActionId action) const override;
  ActionId public_action(const IGameState& state_before, ActionId action) const override;

  void apply_action_with_trace(ArnakState& state, ActionId action, std::mt19937_64& rng,
                               ArnakExecTrace* trace) const;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_ARNAK_RULES_H_
