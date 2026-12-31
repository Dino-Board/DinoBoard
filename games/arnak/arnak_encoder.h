#ifndef BOARD_AI_GAMES_ARNAK_ARNAK_ENCODER_H_
#define BOARD_AI_GAMES_ARNAK_ARNAK_ENCODER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/belief_tracker.h"
#include "engine/core/feature_encoder.h"
#include "engine/core/game_interfaces.h"
#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_state.h"

namespace board_ai::arnak {

// ---- Variable-Length TokenTransformerPVNet Geometry (8-aligned for FP16 / fused MHA) ------------
// Per-token [0..95]: [0]=valid(1), [1]=entity_id, [2]=anchor_id, [3]=token_type, [4]=pos_grp,
// [5]=pos_x, [6]=pos_y, [7..87]=81 features, [88]=relation_key, [89..95]=7 relation_links.
// Max tokens <= 127 so padded_token_count(n) + 1 <= 128 (8-aligned for ONNX "fused" attention).
constexpr int kEncoderTokenDim = 96, kEncoderHeaderCols = 7, kEncoderFeatOffset = 7;
constexpr int kEncoderFeatureCols = 81;  // Columns 7..87
constexpr int kEncoderRelKeyCol = 88, kEncoderRelLinkCol = 89, kEncoderRelLinkCount = 7;
constexpr int kEncoderRelMaxId = 96, kEncoderMaxTokens = 127, kEncoderNumPointerHeads = 2;
constexpr int kMaxOppBeliefCardTokens = 10;

enum ArnakTokenType : int {
  kTokGlobal = 0,             // 1 global temple/clock/moon-staff/subphase/pending-register token
  kTokPlayer = 1,             // 2 player tokens (me, opp): resources, reach, locked & potential VP
  kTokBoardSite = 2,          // 17 board sites (pos_grp=1, x, y)
  kTokResearchNode = 3,       // 15 (Bird) or 15 (Snake) DAG nodes (pos_grp=2, x=col_x, y=row)
  kTokTempleStack = 4,        // 6 temple tile stacks (2/2/2/6/6/11 VP)
  kTokMarketSlot = 5,         // 8 slots: row 0..5 + 6=ItemDeckTop + 7=ArtifactDeckTop
  kTokSupplyAssistant = 6,    // 3 board supply stacks + Snake Row 4 rescue stack + private peek
  kTokCard = 7,               // Hand, private, play areas, exiled items, deck bottom, opp belief
  kTokOwnedAssistant = 8,     // Owned assistants (me & opp, silver/gold, ready/exhausted)
  kTokOwnedGuardianBoon = 9,  // Overcome guardians & unused one-shot boons (me & opp)
  kNumTokenTypes = 10,
};
enum ArnakPosGroup : int { kPosNone = 0, kPosBoardSite = 1, kPosResearchTrack = 2 };

// ---- 1-Based Entity IDs (0 = none/hidden; 1..175 < kEncoderNumEntityIds = 176, 8-aligned) -------
constexpr int kEntNone = 0, kEntGlobal = 1, kEntSelf = 2, kEntOpp = 3, kEntCardDesignBase = 4;
constexpr int kEntCampsiteTileBase = 84, kEntL1SiteTileBase = 89, kEntL2SiteTileBase = 99;
constexpr int kEntGuardianBase = 105, kEntAssistantBase = 120;
constexpr int kEntBirdNodeBase = 132, kEntSnakeNodeBase = 147;
constexpr int kEntBirdTempleStackBase = 164, kEntSnakeTempleStackBase = 170;
constexpr int kEncoderNumEntityIds = 176;

// ---- 1-Based Anchor IDs (0 = unanchored; 1..178 -> actions 0..326; global_head -> 327..347) -----
// Uniqueness invariant: each anchor_id >= 1 appears on AT MOST ONE valid token per state, and MUST
// exist whenever its bound action(s) are legal. Opponent-only cards/assistants/boons and belief or
// deck-order tokens carry anchor_id = 0 so they never collide with actionable me/board entities.
constexpr int kAnchorNone = 0, kAnchorCardBase = 1;            // 1..102   (102): h0=0..101,   h1=102..203
constexpr int kAnchorMarketBase = 103;                         // 103..110 (8):   h0=204..211, h1=-1
constexpr int kAnchorSiteBase = 111;                           // 111..127 (17):  h0=212..228, h1=229..245
constexpr int kAnchorResearchBase = 128;                       // 128..145 (18):  h0=246..263, h1=264..281
constexpr int kAnchorTempleStackBase = 146;                    // 146..151 (6):   h0=282..287, h1=-1
constexpr int kAnchorAssistantBase = 152;                      // 152..163 (12):  h0=288..299, h1=300..311
constexpr int kAnchorGuardianBoonBase = 164;                   // 164..178 (15):  h0=312..326, h1=-1
constexpr int kEncoderNumAnchorIds = 178;                      // 327..347 (21 globals) -> global_head(g)

// ---- 2D RelationBias Key/Link IDs (1..96; symmetric count = links @ key^T + key @ links^T) ------
// Edges: (1) Player <-> occupied BoardSites & current Mag/Note ResearchNodes; (2) ResearchNode(u)
// <-> next-row outgoing DAG ResearchNodes(v) (Bird/Snake DAG); (3) BoardSite <-> occupant, Guardian
// & pending target; (4) Hand Cards / Assistants / Boons <-> matching Sites, Nodes, & MarketSlots.
constexpr int kRelNone = 0, kRelPlayerMe = 1, kRelPlayerOpp = 2;
constexpr int kRelSiteBase = 3, kRelResearchBase = 20, kRelTempleStackBase = 38, kRelMarketBase = 44;
constexpr int kRelTravelCapBase = 52;   // 52..55: Boot / Car / Boat / Plane provider key
constexpr int kRelResCapBase = 56;      // 56..60: Coin / Compass / Tablet / Arrowhead / Jewel key
constexpr int kRelSpecialCapBase = 61;  // 61..68: ItemDisc/ArtDisc/Exile/SiteAct/Guard/Idol/Res

// ---- Type-Specific Feature Offsets (local 0..80 => token col = kEncoderFeatOffset + idx) --------
namespace global_feat { enum : int {
  kTempleIsSnake = 0, kRoundOneHot = 1, kRoundsRemaining = 6, kMoonStaffSplitNorm = 7,
  kMoonStaffOneHot = 8, kSubPhaseOneHot = 13, kMainActionDone = 28, kPendingModeGroup = 29,
  kPendingTravelReq = 39, kPendingDiscount = 43, kPendingOptional = 44, kPendingCount = 45,
  kQueuedCount = 46, kDeckCounts = 47, /* item,art,fear,l1,l2,guard,lost_bonus,exile (8) */
  kFirstPlayerIsMe = 55, kTurnOwnerIsMe = 56, kPassedMe = 57, kPassedOpp = 58,
  kUnrevealedL1Tiles = 59, kUnrevealedL2Tiles = 69, kDim = 75
}; }  // namespace global_feat

namespace player_feat { enum : int {
  kIsMe = 0, kIsFirstPlayer = 1, kIsTurnOwner = 2, kHasPassed = 3,
  kResources = 4,             // 4..8:   Coin, Compass, Tablet, Arrowhead, Jewel
  kEffectiveTravelReach = 9,  // 9..12:  Boot, Car, Boat, Plane (2-coins->plane, Ocarina, asst/boon)
  kFreeArchaeologists = 13, kSupplyIdols = 14, kIdolSlotsUsed = 15, kIdolSlotsFree = 16,
  kSnakeRow4IdolReady = 17,   // Explicit Snake Temple Row 4 sacrifice-idol readiness flag
  kFearTiles = 18, kWarMaskActive = 19, kOcarinaActive = 20,
  kDeckCycleStats = 21,       // 21..28: hand, unk_top, known_bot, play, last_kept, unid_fear/item/art
  kResearchProgress = 29,     // 29..32: mag_row, note_row, lost_temple_rank, temple_tiles_total
  kTempleTileTiers = 33,      // 33..35: 2VP, 6VP, 11VP tile counts
  kLockedVpBreakdown = 36,    // 36..42: research, temple, idols, guardians, cards, fear_pen, total (7)
  kOccupiedUnovercomeGuardians = 43, kGuardianFearSwingVp = 44, /* +5 vs -1 swing (War Mask aware) */
  kLostTempleRaceDeltaVp = 45, /* 23/21/20/19 race delta */ kReadyFreeActionPotential = 46,
  kUnrealizedPotentialVp = 47, kLiveVpMargin = 48, kPotentialVpMargin = 49, kTiebreakerLead = 50,
  kNextIdolSlotVpCost = 51, kUnrevealedGuardians = 52, kDim = 67
}; }  // namespace player_feat

namespace site_feat { enum : int {
  kTierOneHot = 0, kIsDiscovered = 3, kDiscoverCompassCost = 4, kTravelCost = 5, /* 5..8 */
  kTileResGain = 9, kTileDrawFearFlags = 14, /* draw, fear, pay_card_jewel, or_buy_disc1 (4) */
  kFaceupIdolOneHot = 18, /* none + 6 IdolBonus (7) */ kHasFacedownIdol = 25,
  kOccupantOneHot = 26, /* empty, me, opp (3) */ kHasGuardian = 29,
  kGuardianResCost = 30, kGuardianTravelCost = 35, kGuardianPayCard = 39,
  kGuardianBoonOneHot = 40, /* 6 boons */ kKnownBottomDeckMatchProb = 46,
  kCanDigNow = 47, kCanDiscoverNow = 48, kCanOvercomeNow = 49,
  kTravelDeficit = 50, kIsPendingTargetOrSource = 51,
  kPlanDigSelected = 52, kPlanDiscoverSelected = 53, kPlanOvercomeSelected = 54,
  kPlannedYieldVp = 55, kOvercomeAvoidsRound5Fear = 56, kDiscoverIsStochastic = 57,
  kActionEndsTurn = 58, kDim = 59
}; }  // namespace site_feat

namespace research_feat { enum : int {
  kRowNorm = 0, kIsLostTemple = 1, kAllowNotebook = 2, kInEdgeCount = 3,
  kMinInEdgeResCost = 4, kAnyInEdgeSacrificeIdol = 9, kInEdgeFear = 10,
  kMagVp = 11, kMagEffectOneHot = 12, /* 12 effects */ kMagResGain = 24,
  kNoteVp = 29, kNoteEffectOneHot = 30, /* 12 effects */ kNoteResGain = 42,
  kBonusTileCounts = 47, /* 6 kinds */ kSharedRowBonus = 53, kLostTempleBonusCount = 54,
  kPresenceFlags = 55, /* me_mag, me_note, opp_mag, opp_note (4) */
  kNextStepFromCurrent = 59, /* me_mag, me_note, opp_mag, opp_note (4) */
  kMeMagCanAdvanceNow = 63, kMeNoteCanAdvanceNow = 64,
  kMeMagResDeficit = 65, kMeNoteResDeficit = 66,
  kPlanMagSelected = 67, kPlanNoteSelected = 68, kPlannedYieldVp = 69,
  kMeMagImmediateDeltaVp = 70, kMeNoteImmediateDeltaVp = 71, kAdvanceEndsTurn = 72, kDim = 73
}; }  // namespace research_feat

namespace temple_feat { enum : int {
  kStackOneHot = 0, kVpNorm = 6, kRemainingCount = 7, kResCost = 8, /* 8..12 */
  kMeAtLostTemple = 13, kOppAtLostTemple = 14, kMeCanAffordNow = 15, kMeResDeficit = 16,
  kPlanBuySelected = 17, kPlannedYieldVp = 18, kDim = 19
}; }  // namespace temple_feat

namespace market_feat { enum : int {
  kSlotOneHot = 0, /* 0..7 */ kIsDeckTop = 8, kIsOccupied = 9, kIsArtifact = 10,
  kBaseBuyCost = 11, kEffectiveBuyCost = 12, kVp = 13, kTravel = 14, /* 14..17 */
  kEffectFlags = 18, /* free, main, pass_alt, exiles_self (4) */
  kEffectProfile = 22, /* res_gain[5], draw, exile, upgrade, site, guard, research, asst (12) */
  kMoonStaffExileImminent = 34, /* 1.0 on the 2 slots flanking moon_staff_split */
  kMeCanBuyNow = 35, kOppCanBuyNow = 36, kCostDeficit = 37,
  kPlanBuySelected = 38, kPlanEffectRealizableScale = 39,
  kMeCanBuyViaAssistant = 40, kPlannedYieldVp = 41, kDim = 42
}; }  // namespace market_feat

namespace supply_asst_feat { enum : int {
  kSourceZoneOneHot = 0, /* supply_0..2, snake_rescue, private_peek (5) */ kStackDepth = 5,
  kIsMainAction = 6, kSilverSpec = 7, /* 7..25 */ kGoldSpec = 26, /* 26..44 */
  kActionableNow = 45, kPlanSelected = 46, kDim = 47
}; }  // namespace supply_asst_feat
namespace card_feat { enum : int {
  kZoneOneHot = 0,  /* me_hand, me_priv, me_play, opp_play, exile_item, known_deck, opp_belief (7) */
  kOwnerOneHot = 7, /* me, opp, neutral (3) */ kKindOneHot = 10, /* Basic, Fear, Item, Artifact (4) */
  kBuyCost = 14, kVp = 15, kTravel = 16, kEffectFlags = 20, kEffectProfile = 24, /* 24..35 (12) */
  kDeckDistFromTopNorm = 36, kIsExactKnownCohort = 37, kWillDrawNextRound = 38,
  kOppHandBeliefProb = 39, /* Strictly masked_state + ArnakBeliefTracker posterior/prior */
  kPlayablePrimaryNow = 40, kUsableSecondaryNow = 41, kNeedTabletInHand = 42,
  kPlanPlaySelected = 43, kPlanRealizableScale = 44, kPlannedYieldVp = 45, kDim = 46
}; }  // namespace card_feat
namespace owned_asst_feat { enum : int {
  kIsMe = 0, kIsGold = 1, kIsReady = 2, kIsMainAction = 3, kActiveSpec = 4, /* 4..22 (19) */
  kUpgradeDeltaSpec = 23, /* 23..32 (10) */ kUsablePrimaryNow = 33, kUsableSecondaryNow = 34,
  kPlanPrimarySelected = 35, kPlanSecondarySelected = 36, kDim = 37
}; }  // namespace owned_asst_feat
namespace boon_feat { enum : int {
  kIsMe = 0, kIsUnused = 1, kBoonOneHot = 2, /* 6 boons */ kUsableNow = 8,
  kPlanSelected = 9, kDim = 10
}; }  // namespace boon_feat

static_assert(global_feat::kDim <= kEncoderFeatureCols && player_feat::kDim <= kEncoderFeatureCols &&
              site_feat::kDim <= kEncoderFeatureCols && research_feat::kDim <= kEncoderFeatureCols &&
              temple_feat::kDim <= kEncoderFeatureCols && market_feat::kDim <= kEncoderFeatureCols &&
              supply_asst_feat::kDim <= kEncoderFeatureCols && card_feat::kDim <= kEncoderFeatureCols &&
              owned_asst_feat::kDim <= kEncoderFeatureCols && boon_feat::kDim <= kEncoderFeatureCols);

TokenLayout build_arnak_token_layout();

class ArnakEncoder final : public IFeatureEncoder {
 public:
  ArnakEncoder();
  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }
  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;
  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_ARNAK_ENCODER_H_
