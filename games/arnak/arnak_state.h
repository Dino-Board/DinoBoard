#ifndef BOARD_AI_GAMES_ARNAK_ARNAK_STATE_H_
#define BOARD_AI_GAMES_ARNAK_ARNAK_STATE_H_

#include <array>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include "engine/core/game_interfaces.h"
#include "engine/core/types.h"
#include "engine/core/visibility_schema.h"
#include "games/arnak/arnak_data.h"

namespace board_ai::arnak {

// ---- SubPhase & Pending Micro-Action Contexts (100% aligned with 348-dim action space) ----------
enum SubPhase : int {
  // main_action_done == 0: 1 main action, free actions, kActPassRound (327), or pass-alt (102+id).
  // main_action_done == 1: free actions, or kActConfirmOrSkip (328) to end turn to opponent.
  kTurnAction = 0,
  kPayTravel = 1,            // Satisfy pending_travel_req[4] via card_secondary / asst / boon / 329
  kExileCard = 2,            // Exile from hand or play_area (card_secondary), fear tile (330), or 328
  kDiscardCard = 3,          // Discard card from hand to play_area as cost (card_secondary)
  kSelectMarketCard = 4,     // Gain/buy card from row 0..5 or deck top 6..7 (204..211) or skip (328)
  kSelectExiledItem = 5,     // Ornate Hammer: gain exiled item (kActCardPrimaryBase + id) or 328
  kResourceUpgrade = 6,      // Upgrade Tab->Arr (336), Arr->Jew (337), or skip (328)
  kSelectAssistant = 7,      // Recruit/upgrade/refresh/rescue/peek-use/swap assistant (288..311)/328
  kSelectSite = 8,           // Multi-step site/guardian/worker selection (212..245) or skip (328)
  kArmyKnife = 9,            // Pick 2 distinct options out of 4 (338..341) via pending_mask
  kSelectResearchBonus = 10, // Snake Row 6 public choice or Row 8 Lost Temple dark stack (342..347)
  kEarringKeep = 11,         // Crystal/Obsidian Earring step 1: keep 1 inspected card into hand
  kEarringTop = 12,          // Crystal/Obsidian Earring step 2: topdeck 2nd card or skip/exile (328)
  kRoundEndKeep = 13,        // Round-end cleanup: discard unwanted hand cards (102+id) or finish (328)
  kBinaryChoice = 14,        // 2-way choice via kActBinaryChoiceBase + 0/1 (L1-6, Asst #8, cards)
};

enum PendingMode : std::int8_t {
  kPendNone = 0,
  kTravelDigSite = 1, kTravelDiscoverSite = 2, kTravelGuardianCost = 3, kTravelAssistantBoot = 4,
  kTravelCardCost = 5,
  kMarketNormalBuy = 10, kMarketFreeArtifact = 11, kMarketItemDiscount = 12, kMarketArtifactDiscount = 13,
  kMarketFishingRod = 14, kMarketPrecisionCompass = 15, kMarketAirdrop = 16, kMarketMonkeyMedallion = 17,
  kMarketWhip = 18,
  kAsstRecruitSilver = 30, kAsstUpgradeOwned = 31, kAsstRefreshOwned = 32, kAsstSnakeRescue = 33,
  kAsstSupplySilverUse = 34, kAsstSupplyGoldUse = 35, kAsstHornPickOwned = 36, kAsstHornPickSupply = 37,
  kSiteActivateCampsite = 50, kSiteStarChartsFirst = 51, kSiteStarChartsSecond = 52,
  kSiteActivateL1 = 53, kSiteActivateOccupied = 54, kSitePlaceWorkerFree = 55,
  kSiteCrownPickSource = 56, kSiteCrownPickDest = 57, kSiteOcarinaRecall = 58,
  kSiteRelocatePickSource = 59, kSiteRelocatePickDest = 60, kSiteBearTrap = 61,
  kSiteFreeOvercomeGuardian = 62,
  kDiscardForJewel = 80, kDiscardForGuardian = 81, kDiscardForCardEffect = 82, kDiscardArtifactTablet = 83,
  kBinarySiteL1_6 = 90, kBinaryAssistantLootDraw = 91, kBinaryTradersCoins = 92, kBinaryOstrichFeather = 93,
};

constexpr int kMaxHandSize = 32, kMaxPlayAreaSize = 40, kMaxPlayerDeckSize = 48;
constexpr int kMaxOwnedAssistants = 4, kMaxUnderAssistants = 4, kMaxNodeBonuses = 3;
constexpr int kMaxLostTempleBonuses = 4, kMaxPendingPrivate = 4, kMaxQueuedEffects = 6;

// ---- Trivially Copyable Game State Data (O(1) clone + direct VisibilitySchema layout) -----------
struct ArnakStateData {
  // 1. ALL_PUBLIC fields
  std::int8_t temple_id = 0;            // 0 = Bird, 1 = Snake
  std::int8_t round = 0;                // 0..4 (Rounds I..V)
  std::int8_t first_player = 0;         // Round starting player (0 or 1)
  std::int8_t current_player = 0;       // Active decision maker (0 or 1)
  std::int8_t turn_owner = 0;           // Turn owner while resolving sub-phases
  std::int8_t sub_phase = kTurnAction;  // SubPhase enum
  std::int8_t main_action_done = 0;     // 0 or 1 within current turn
  std::int8_t passed[kNumPlayers]{};    // 1 if player passed for current round
  std::int8_t game_over = 0;            // 1 after Round V cleanup completes
  std::int8_t moon_staff_split = 1;     // Divider index 1..5 between Item left & Artifact right
  std::int32_t step_count = 0;          // Public action step counter

  std::int8_t resources[kNumPlayers][kNumResources]{};
  std::int8_t free_archaeologists[kNumPlayers]{};
  std::int8_t supply_idols[kNumPlayers]{};       // Idols on board available for idol slots
  std::int8_t idol_slots_used[kNumPlayers]{};    // Number of filled idol bonus slots (0..4)
  std::int8_t fear_tiles[kNumPlayers]{};         // Snake Temple fear tiles (-2 VP each)
  std::int8_t war_mask_active[kNumPlayers]{};    // Ignores guardian round-end fear this round
  std::int8_t ocarina_active[kNumPlayers]{};     // Guardian's Ocarina active flag
  std::int8_t mag_node[kNumPlayers]{};           // Magnifying Glass research node index
  std::int8_t note_node[kNumPlayers]{};          // Notebook research node index
  std::int8_t lost_temple_rank[kNumPlayers]{};   // 0=not reached, 1..4=arrival rank (23/21/20/19 VP)
  std::int8_t temple_stack_counts[kNumTempleStacks]{};
  std::int8_t player_temple_tiles[kNumPlayers][3]{};  // Counts of [0]=2VP, [1]=6VP, [2]=11VP tiles

  std::int8_t card_row[kMarketRowSize]{};
  std::int8_t exile_cards[kNumCardInstances]{};
  std::int8_t exile_count = 0;

  std::int8_t site_discovered[kNumBoardSites]{};
  std::int8_t site_tile[kNumBoardSites]{};              // Campsite 0..4, L1 0..9, L2 0..5, -1 none
  std::int8_t site_occupant[kNumBoardSites]{};          // -1 = empty, 0 = P0, 1 = P1
  std::int8_t site_guardian[kNumBoardSites]{};          // -1 = none, 0..14 = Guardian id
  std::int8_t site_faceup_idol[kNumBoardSites]{};       // -1 = none, 0..5 = IdolBonus enum
  std::int8_t site_has_facedown_idol[kNumBoardSites]{}; // 0 or 1 (L2 sites before discovery)

  std::int8_t node_bonus_tiles[kMaxResearchNodes][kMaxNodeBonuses]{};
  std::int8_t node_bonus_count[kMaxResearchNodes]{};

  std::int8_t supply_assistant_top[kSupplyAssistants2P]{};
  std::int8_t supply_assistant_count[kSupplyAssistants2P]{};
  std::int8_t snake_rescue_top = -1;
  std::int8_t snake_rescue_count = 0;

  std::int8_t player_assistants[kNumPlayers][kMaxOwnedAssistants]{};
  std::int8_t player_assistant_count[kNumPlayers]{};
  std::int8_t player_assistant_gold[kNumPlayers][kMaxOwnedAssistants]{};
  std::int8_t player_assistant_exhausted[kNumPlayers][kMaxOwnedAssistants]{};

  std::int8_t player_guardians[kNumPlayers][kNumGuardians]{};
  std::int8_t player_guardian_count[kNumPlayers]{};
  std::int8_t player_guardian_boon_used[kNumPlayers][kNumGuardians]{};

  std::int8_t play_area[kNumPlayers][kMaxPlayAreaSize]{};
  std::int8_t play_area_count[kNumPlayers]{};
  std::int8_t hand_count[kNumPlayers]{};
  std::int8_t deck_count[kNumPlayers]{};

  std::int8_t item_deck_count = 0, artifact_deck_count = 0, fear_deck_count = 0;
  std::int8_t l1_site_deck_count = 0, l2_site_deck_count = 0, guardian_deck_count = 0;
  std::int8_t lost_temple_bonus_count = 0;

  // Public pending micro-action registers & deterministic continuation queue
  std::int8_t pending_mode = kPendNone, pending_target = -1, pending_source = -1;
  std::int8_t pending_discount = 0, pending_optional = 0, pending_count = 0;
  std::uint8_t pending_flags = 0, pending_mask = 0;
  std::int8_t pending_travel_req[kNumTravelIcons]{};
  std::int8_t queued_phase[kMaxQueuedEffects]{};
  std::int8_t queued_mode[kMaxQueuedEffects]{};
  std::int8_t queued_arg[kMaxQueuedEffects]{};
  std::int8_t queued_count = 0;

  // 2. OWNER_ONLY_FIRST_AXIS fields (axis 0 = player seat 0..1)
  std::int8_t hand[kNumPlayers][kMaxHandSize]{};
  std::int8_t pending_private_cards[kNumPlayers][kMaxPendingPrivate]{};
  std::int8_t pending_private_assistants[kNumPlayers][kMaxPendingPrivate]{};
  std::int8_t pending_private_bonuses[kNumPlayers][kMaxPendingPrivate]{};

  // 3. ALL_HIDDEN fields
  std::int8_t deck[kNumPlayers][kMaxPlayerDeckSize]{};
  std::int8_t item_deck[kNumItems]{};
  std::int8_t artifact_deck[kNumArtifacts]{};
  std::int8_t fear_deck[kNumFearCards]{};
  std::int8_t l1_site_deck[kNumL1SiteTiles]{};
  std::int8_t l2_site_deck[kNumL2SiteTiles]{};
  std::int8_t guardian_deck[kNumGuardians]{};
  std::int8_t site_facedown_idol[kNumBoardSites]{};
  std::int8_t lost_temple_bonus_stack[kMaxLostTempleBonuses]{};
  std::int8_t supply_assistant_under[kSupplyAssistants2P][kMaxUnderAssistants]{};
  std::int8_t snake_rescue_under[3]{};
};
static_assert(std::is_trivially_copyable_v<ArnakStateData>);

constexpr int kNumScoreCategories = 6;
struct ScoreBreakdown {
  int research_vp = 0, temple_tiles_vp = 0, idols_vp = 0, guardians_vp = 0;
  int items_artifacts_vp = 0, fear_penalty_vp = 0, total_vp = 0;
};

const viz::VisibilitySchema& arnak_visibility_schema();

// ---- ArnakState, ValueModel, Serializer & ActionDescriptor -------------------------------------
class ArnakState final : public CloneableState<ArnakState> {
 public:
  explicit ArnakState(TempleMode mode = TempleMode::kMixBoth, std::uint64_t seed = 0);

  TempleMode temple_mode() const noexcept { return mode_; }
  void set_temple_mode(TempleMode mode) noexcept { mode_ = mode; }
  const ArnakStateData& data() const noexcept { return data_; }
  ArnakStateData& mutable_data() noexcept { return data_; }
  std::mt19937_64& rng() noexcept { return rng_; }

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  void mask_field_bulk(viz::FieldId fid, const viz::VizTensor& v, int perspective) override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  const viz::VisibilitySchema& schema_ref() const override { return arnak_visibility_schema(); }

  int current_player() const override { return data_.current_player; }
  int first_player() const override { return data_.first_player; }
  bool is_terminal() const override { return data_.game_over != 0; }
  int num_players() const override { return kNumPlayers; }
  int winner() const override;
  std::vector<int> winners() const override;
  bool is_turn_start() const override;
  void reset_with_seed(std::uint64_t seed) override;

  ScoreBreakdown compute_score_breakdown(int player) const;
  int compute_total_score(int player) const;
  int compute_unrealized_potential_vp(int player) const;

  void push_undo_snapshot() { undo_stack_.push_back(data_); }
  std::uint32_t undo_depth() const noexcept { return static_cast<std::uint32_t>(undo_stack_.size()); }
  void pop_undo_snapshot(std::uint32_t expected_depth);

 private:
  TempleMode mode_ = TempleMode::kMixBoth;
  ArnakStateData data_{};
  std::mt19937_64 rng_{};  // Non-schema RNG: excluded from public/perspective hashes
  std::vector<ArnakStateData> undo_stack_{};
};

class ArnakValueModel final : public IStateValueModel {
 public:
  float terminal_value_for_player(const IGameState& state, int player) const override;
};

struct ArnakStateSerializer { AnyMap operator()(const IGameState& state) const; };
struct ArnakActionDescriptor { AnyMap operator()(ActionId action) const; };

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_ARNAK_STATE_H_
