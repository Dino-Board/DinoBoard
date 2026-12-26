#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "tm_data.h"

namespace board_ai::terraformingmars {

inline constexpr int kNumPlayers = 2;
inline constexpr int kMaxPlayers = 5;
inline constexpr int kMaxPendingOps = 16;
inline constexpr int kMilestonesCount = 5;
inline constexpr int kAwardsCount = 5;
inline constexpr int kMaxMilestonesClaimed = 3;
inline constexpr int kMaxAwardsFunded = 3;
inline constexpr int kMaxSetupCorps = 2;
inline constexpr int kMaxSetupDeal = 10;
inline constexpr int kMaxPreludeDeal = 4;
inline constexpr int kMaxPreludeHand = 3;
inline constexpr int kMaxPreludePeek = 3;
inline constexpr int kMaxDraftCards = 4;
inline constexpr int kMaxPeekCards = 4;

inline constexpr int kMinTemp = -30;
inline constexpr int kMaxTemp = 8;
inline constexpr int kTempStep = 2;
inline constexpr int kMinOxy = 0;
inline constexpr int kMaxOxy = 14;
inline constexpr int kMaxOceans = 9;

// Compact unified atomic action space (kNumActions = 1360).
inline constexpr int kNumActions = 1360;

inline constexpr ActionId kActPass = 0;
inline constexpr ActionId kActSkipSecond = 1;
inline constexpr ActionId kActDone = 2;
inline constexpr ActionId kActDecline = 3;
inline constexpr ActionId kActNone = 3;
inline constexpr ActionId kActHeatToTemp = 4;
inline constexpr ActionId kActPlantToGreenery = 5;

inline constexpr ActionId kActStanProjBase = 6;
inline constexpr int kNumStanProj = 8;
inline constexpr ActionId kActStanSellPatents = 6;
inline constexpr ActionId kActStanPowerPlant = 7;
inline constexpr ActionId kActStanAsteroid = 8;
inline constexpr ActionId kActStanAquifer = 9;
inline constexpr ActionId kActStanGreenery = 10;
inline constexpr ActionId kActStanCity = 11;
inline constexpr ActionId kActStanBufferGas = 12;
inline constexpr ActionId kActStanBuildColony = 13;

inline constexpr ActionId kActPaySteel = 14;
inline constexpr ActionId kActPayTitanium = 15;
inline constexpr ActionId kActPayHeat = 16;
inline constexpr ActionId kActPayMicrobe = 17;  // #P39 Psychrophiles (2 MC per microbe on Plant cards)
inline constexpr ActionId kActPayConfirmMC = 18;

inline constexpr ActionId kActHiddenPick = 19;
inline constexpr ActionId kActHiddenDiscard = 20;

inline constexpr ActionId kActMilestoneBase = 21;      // 21..25
inline constexpr ActionId kActAwardBase = 26;          // 26..30
inline constexpr ActionId kActBranchBase = 31;         // 31..36 (6 branches, supports Robinson Industries)
inline constexpr int kNumBranches = 6;
inline constexpr ActionId kActTargetPlayerBase = kActBranchBase + kNumBranches;          // 37..41
inline constexpr ActionId kActSelectAmountBase = kActTargetPlayerBase + kMaxPlayers;     // 42..72
inline constexpr int kMaxSelectAmount = 30;
inline constexpr ActionId kActHexBase = kActSelectAmountBase + kMaxSelectAmount + 1;     // 73..136 (64 hexes)
inline constexpr ActionId kActCorpBase = kActHexBase + kNumMapHexes;                     // 137..154 (18 corps)
inline constexpr ActionId kActPreludeBase = kActCorpBase + kNumCorps;                    // 155..189 (35 preludes)
inline constexpr ActionId kActAcquireCardBase = kActPreludeBase + kNumPreludes;          // 190..404 (215 project cards)
inline constexpr ActionId kActPlayCardBase = kActAcquireCardBase + kNumProjectCards;     // 405..619 (215 project cards)
inline constexpr ActionId kActDiscardCardBase = kActPlayCardBase + kNumProjectCards;     // 620..834 (215 project cards)
inline constexpr ActionId kActTargetCardBase = kActDiscardCardBase + kNumProjectCards;   // 835..1049 (215 project cards)
inline constexpr ActionId kActActivateCardBase = kActTargetCardBase + kNumProjectCards;  // 1050..1264 (215 project cards)
inline constexpr ActionId kActActivateCorpBase = kActActivateCardBase + kNumProjectCards;// 1265..1282 (18 corps)

static_assert(kActActivateCorpBase + kNumCorporations <= kNumActions);

enum TMPhase : std::int8_t {
  kPhaseSetupCorp = 0,
  kPhaseSetupPrelude = 1,
  kPhaseSetupKeep = 2,
  kPhasePlayPrelude = 3,
  kPhaseDraftPick = 4,
  kPhaseBuyCards = 5,
  kPhaseMain = 6,
  kPhasePay = 7,
  kPhaseChooseBranch = 8,
  kPhaseSelectHex = 9,
  kPhaseSelectPlayer = 10,
  kPhaseSelectCardRes = 11,
  kPhaseDiscardHand = 12,
  kPhaseSellPatents = 13,
  kPhaseSelectAmount = 14,
  kPhaseSelectLowestProd = 15,
  kPhaseLastForest = 16,
  kPhaseGameOver = 17,
};

enum TMMilestone : std::uint8_t {
  kMilestoneTerraformer = 0,
  kMilestoneMayor = 1,
  kMilestoneGardener = 2,
  kMilestoneBuilder = 3,
  kMilestonePlanner = 4,
};

enum TMAward : std::uint8_t {
  kAwardLandlord = 0,
  kAwardBanker = 1,
  kAwardScientist = 2,
  kAwardThermalist = 3,
  kAwardMiner = 4,
};

enum TMTileType : std::int8_t {
  kTileEmpty = 0,
  kTileOcean = 1,
  kTileGreenery = 2,
  kTileCity = 3,
  kTileCapital = 4,             // #008 Capital (City + 1 VP per adj Ocean)
  kTileCommercialDistrict = 5,  // #085 Commercial District (non-City, 1 VP per adj City)
  kTileEcologicalZone = 6,      // #128 Ecological Zone
  kTileIndustrialCenter = 7,    // #123 Industrial Center
  kTileLavaFlows = 8,           // #140 Lava Flows
  kTileMiningArea = 9,          // #064 Mining Area
  kTileMiningRights = 10,       // #067 Mining Rights
  kTileMoholeArea = 11,         // #142 Mohole Area
  kTileNaturalPreserve = 12,    // #044 Natural Preserve
  kTileNuclearZone = 13,        // #097 Nuclear Zone
  kTileRestrictedArea = 14,     // #199 Restricted Area
};

constexpr bool is_real_tile(TMTileType t) noexcept {
  return t != kTileEmpty;
}
constexpr bool is_city_tile(TMTileType t) noexcept {
  return t == kTileCity || t == kTileCapital;
}
constexpr bool is_greenery_tile(TMTileType t) noexcept {
  return t == kTileGreenery;
}
constexpr bool is_ocean_tile(TMTileType t) noexcept {
  return t == kTileOcean;
}

enum class PendingOpKind : std::uint8_t {
  kNone = 0,
  kPlayCard = 1,
  kActivateCard = 2,
  kStanProj = 3,
  kPlaceOcean = 4,
  kPlaceGreenery = 5,
  kPlaceCity = 6,
  kPlaceSpecialTile = 7,
  kLandClaim = 8,
  kOppDeltaProd = 9,
  kOppDeltaRes = 10,
  kStealRes = 11,
  kFloodingPenalty = 12,
  kAddCardRes = 13,
  kRemoveCardRes = 14,
  kDiscardHand = 15,
  kSellPatents = 16,
  kBuyOrKeepPeek = 17,
  kChooseBranch = 18,
  kSelectAmount = 19,
  kCopyBuildingProd = 20,
  kFirstActionTharsis = 21,
  kFirstActionInventrix = 22,
  kViralEnhancersTrigger = 23,
  kOlympusConfTrigger = 24,
  kPlayPrelude = 25,
  kValleyTrustPick = 26,
  kDeferredGainMC = 27,
  kBonusOcean = 28,
  kBonusTemp = 29,
};

struct PendingOp {
  PendingOpKind kind = PendingOpKind::kNone;
  std::int8_t player = -1;
  std::int16_t card_id = -1;
  std::int16_t param0 = 0;
  std::int16_t param1 = 0;
  std::uint8_t flags = 0;
};

struct TMConfig {
  int num_players = kNumPlayers;
  int map_id = -1;  // 0..3 for fixed standard map, -1 for uniform random from seed
  bool corporate_era = true;
  bool draft = true;
  bool beginner_corp = false;
  bool prelude = true;
  int mix_prelude_prob_pct = 100;  // 0..100 probability of enabling prelude when prelude==true
};

struct VPBreakdown {
  int tr = 0;
  int milestones = 0;
  int awards = 0;
  int greeneries = 0;
  int cities = 0;
  int static_cards = 0;
  int dynamic_cards = 0;
  int potential_greeneries = 0;
  int tiebreak_mc = 0;

  constexpr int total() const noexcept {
    return tr + milestones + awards + greeneries + cities + static_cards + dynamic_cards;
  }
};

struct TMStateData {
  // Public config & turn/phase state
  std::int8_t num_players = kNumPlayers;
  std::int8_t map_id = 0;  // 0..3 (Tharsis, Elysium, Hellas, Vastitas)
  std::int8_t opt_corporate_era = 1;
  std::int8_t opt_draft = 1;
  std::int8_t opt_beginner_corp = 0;
  std::int8_t opt_prelude = 1;

  std::int16_t gen = 1;
  std::int8_t temp = kMinTemp;
  std::int8_t oxy = kMinOxy;
  std::int8_t oceans = 0;
  std::int8_t phase = kPhaseSetupCorp;
  std::int8_t game_over = 0;
  std::int8_t winner = -1;
  std::int8_t current_player = 0;
  std::int8_t first_player = 0;
  std::int8_t action_step = 0;
  std::int8_t draft_round = 0;
  std::int8_t draft_dir = 1;
  std::int16_t deck_size = 0;
  std::int16_t discard_size = 0;
  std::int8_t prelude_deck_size = 0;
  std::int8_t milestones_claimed_count = 0;
  std::int8_t awards_funded_count = 0;
  std::int8_t free_card_play_flag = 0;  // 1 = P10 Ecology Experts (ignore req), 2 = P11 Eccentric Sponsor (-25 MC)

  // Public payment & selection cursors
  std::int16_t pay_rem = 0;
  std::int8_t pay_min_res = 0;
  std::int8_t pay_allow_steel = 0;
  std::int8_t pay_allow_titanium = 0;
  std::int8_t pay_allow_heat = 0;
  std::int8_t pay_allow_microbe = 0;
  std::int16_t pay_steel_used = 0;
  std::int16_t pay_titanium_used = 0;
  std::int16_t pay_heat_used = 0;
  std::int16_t pay_microbe_used = 0;
  std::int16_t pick_min_card = 0;
  std::int8_t pick_count = 0;

  // Public PendingOp stack
  std::int8_t op_top = 0;
  std::array<std::int8_t, kMaxPendingOps> op_kind{};
  std::array<std::int8_t, kMaxPendingOps> op_player{};
  std::array<std::int16_t, kMaxPendingOps> op_card_id{};
  std::array<std::int16_t, kMaxPendingOps> op_param0{};
  std::array<std::int16_t, kMaxPendingOps> op_param1{};
  std::array<std::uint8_t, kMaxPendingOps> op_flags{};

  // Public board, milestones & awards
  std::array<std::int8_t, kNumTharsisHexes> hex_tile{};
  std::array<std::int8_t, kNumTharsisHexes> hex_owner{};
  std::array<std::int8_t, kNumTharsisHexes> land_claim{};
  std::array<std::int8_t, kMilestonesCount> milestone_owner{};
  std::array<std::int8_t, kAwardsCount> award_funded_by{};

  // Public per-player & per-card state
  std::array<std::int8_t, kNumPlayers> passed{};
  std::array<std::int8_t, kNumPlayers> setup_done{};
  std::array<std::int8_t, kNumPlayers> draft_done{};
  std::array<std::int8_t, kNumPlayers> last_forest_done{};
  std::array<std::int8_t, kNumPlayers> corp_of{};
  std::array<std::int16_t, kNumPlayers> tr{};
  std::array<std::array<std::int16_t, kNumStdRes>, kNumPlayers> res{};
  std::array<std::array<std::int16_t, kNumStdRes>, kNumPlayers> prod{};
  std::array<std::array<std::int16_t, kNumTags>, kNumPlayers> tags{};
  std::array<std::int16_t, kNumPlayers> hand_count{};
  std::array<std::int16_t, kNumPlayers> event_count{};
  std::array<std::int8_t, kNumPlayers> draw_peek_count{};
  std::array<std::int8_t, kNumPlayers> indentured_discount{};
  std::array<std::int8_t, kNumPlayers> req_leeway_next{};
  std::array<std::int8_t, kNumPlayers> terraformed_this_gen{};

  std::array<std::int8_t, kNumProjectCards> played_by{};
  std::array<std::int16_t, kNumProjectCards> card_res{};
  std::array<std::int8_t, kNumProjectCards> active_used{};
  std::array<std::int8_t, kNumCorporations> corp_active{};
  std::array<std::array<std::int8_t, kMaxPreludeHand>, kNumPlayers> played_preludes{};
  std::array<std::int8_t, kNumPlayers> played_prelude_count{};

  // Owner-only private fields (masked for opponent)
  std::array<std::array<std::int8_t, kNumProjectCards>, kNumPlayers> hand{};
  std::array<std::array<std::int16_t, kMaxSetupCorps>, kNumPlayers> setup_corps{};
  std::array<std::array<std::int16_t, kMaxSetupDeal>, kNumPlayers> setup_deal{};
  std::array<std::array<std::int16_t, kMaxSetupDeal>, kNumPlayers> setup_kept{};
  std::array<std::int8_t, kNumPlayers> setup_corp_choice{};
  std::array<std::int8_t, kNumPlayers> setup_kept_count{};
  std::array<std::array<std::int8_t, kMaxPreludeDeal>, kNumPlayers> prelude_deal{};
  std::array<std::array<std::int8_t, kMaxPreludeHand>, kNumPlayers> prelude_hand{};
  std::array<std::array<std::int8_t, kMaxPreludePeek>, kNumPlayers> prelude_peek{};
  std::array<std::array<std::int16_t, kMaxDraftCards>, kNumPlayers> draft_pool{};
  std::array<std::array<std::int16_t, kMaxDraftCards>, kNumPlayers> draft_kept{};
  std::array<std::array<std::int16_t, kMaxPeekCards>, kNumPlayers> draw_peek{};

  // All-hidden fields (masked for all players)
  std::array<std::int8_t, kNumProjectCards> discard{};
  std::array<std::int16_t, kNumProjectCards> deck{};
  std::array<std::int8_t, kNumPreludes> prelude_deck{};
};

struct TMState final : public CloneableState<TMState> {
  static constexpr std::int8_t kPlaceholderInt8 = std::numeric_limits<std::int8_t>::min();
  static constexpr std::int16_t kPlaceholderInt16 = std::numeric_limits<std::int16_t>::min();

  TMStateData data{};
  TMConfig config_{};

  explicit TMState(TMConfig cfg = TMConfig{});

  const TMConfig& config() const noexcept { return config_; }
  void set_config(const TMConfig& cfg) noexcept { config_ = cfg; }

  static const viz::VisibilitySchema& schema();
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  void reset_with_seed(std::uint64_t seed) override;

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;

  int current_player() const override { return data.current_player; }
  int first_player() const override { return data.first_player; }
  int num_players() const override { return data.num_players; }
  bool is_terminal() const override { return data.game_over != 0 || data.phase == kPhaseGameOver; }
  bool is_turn_start() const override {
    return data.phase == kPhaseMain && data.action_step == 0 && data.op_top == 0;
  }

  int winner() const override;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;

  // PendingOp stack helpers
  bool has_pending_op() const noexcept { return data.op_top > 0; }
  PendingOp top_op() const noexcept;
  void push_op(const PendingOp& op);
  PendingOp pop_op();

  // Rules & scoring helpers
  int greenery_plant_cost(int player) const noexcept;
  int compute_award_score(int award_id, int player) const noexcept;
  VPBreakdown compute_vp_breakdown(int player) const noexcept;
  int compute_final_vp(int player) const noexcept;
  void sync_winner() noexcept;
};

}  // namespace board_ai::terraformingmars
