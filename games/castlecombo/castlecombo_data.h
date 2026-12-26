#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace board_ai::castlecombo {

// Core card & player counts.
constexpr int kNumBaseCards = 78;       // 0..38 Castle (39) + 39..77 Village (39)
constexpr int kNumExpansionCards = 12;  // 78..83 Castle Lock (6) + 84..89 Village Lock (6)
constexpr int kNumTotalCards = 90;      // 0..89
constexpr int kNumCards = kNumTotalCards;

constexpr int kBaseCastleFirst = 0;
constexpr int kBaseCastleLast = 38;
constexpr int kBaseVillageFirst = 39;
constexpr int kBaseVillageLast = 77;
constexpr int kExpCastleFirst = 78;
constexpr int kExpCastleLast = 83;
constexpr int kExpVillageFirst = 84;
constexpr int kExpVillageLast = 89;

constexpr int kBaseDeckSize = 39;
constexpr int kMaxDeckSize = 45;
constexpr int kRiverSize = 3;

constexpr int kMinPlayers = 2;
constexpr int kMaxPlayers = 5;
constexpr int kDefaultPlayers = 2;

// Starting & face-down recruitment resources.
constexpr int kStartGold = 15;
constexpr int kStartKeys = 2;
constexpr int kFaceDownGold = 6;
constexpr int kFaceDownKeys = 2;

// Grid & placement geometry (3x3 shifting bounding box -> 15 relative placement slots).
constexpr int kGridRows = 3;
constexpr int kGridCols = 3;
constexpr int kGridCells = 9;
constexpr int kNumPosSlots = 15;        // 0..8 in-box (3*dr+dc), 9..11 push-top, 12..14 push-left
constexpr int kPosPushTopBase = 9;      // 9 + dc (dr = -1, dc in 0..2)
constexpr int kPosPushLeftBase = 12;    // 12 + dr (dr in 0..2, dc = -1)

// Card slot sentinels.
constexpr std::int8_t kEmptyCard = -1;
constexpr std::int8_t kFaceDownCard = -2;
constexpr std::int8_t kFaceDownCastle = -2;
constexpr std::int8_t kFaceDownVillage = -3;
constexpr std::int8_t kFaceDownUnknownDeck = -4;

// Shield, effect & score-category limits.
constexpr int kNumShields = 6;
constexpr int kMaxCardShields = 3;
constexpr int kMaxCardEffects = 2;
constexpr int kNumScoreCategories = 5;
constexpr int kMaxGamePlies = 200;

// Flat action space (0..117).
constexpr int kActionSpace = 118;
constexpr int kActRecruitFaceUpBase = 0;       // 0..44: river_slot * 15 + pos_slot
constexpr int kActRecruitFaceUpCount = 45;
constexpr int kActRecruitFaceDownBase = 45;    // 45..89: 45 + river_slot * 15 + pos_slot
constexpr int kActRecruitFaceDownCount = 45;
constexpr int kActMoveMessenger = 90;          // Spend 1 personal Key: move Messenger
constexpr int kActRefreshRow = 91;             // Spend 1 personal Key: discard & refill active row
constexpr int kActUnlockBase = 92;             // 92..100: unlock Padlock at grid cell 0..8 (Win A/B/C)
constexpr int kActUnlockCount = 9;
constexpr int kActPassEndLock = 101;           // Decline Window C end-of-turn Padlock unlock
constexpr int kActChooseOptionBase = 102;      // 102..103: ChooseOne Option A (0) / Option B (1)
constexpr int kActChooseOptionA = 102;
constexpr int kActChooseOptionB = 103;
constexpr int kActDiscardFromRowBase = 104;    // 104..106: discard slot 0..2 from target river
constexpr int kActDiscardFromRowCount = 3;
constexpr int kActRefreshRowChoiceBase = 107;  // 107..108: Lock refresh Castle (0) / Village (1)
constexpr int kActRefreshCastle = 107;
constexpr int kActRefreshVillage = 108;
constexpr int kActActivateAdjacentBase = 109;  // 109..117: Art Forger / Fortune Teller target cell 0..8
constexpr int kActActivateAdjacentCount = 9;

// Runtime variant mix mode.
enum class MixMode : std::uint8_t {
  kMixAll = 0,     // 50% Base / 50% Out of the Oubliette! sampled via derive_subseed
  kFixedBase = 1,  // Base game only (78 cards, no Padlocks)
  kFixedExp = 2,   // Base + Out of the Oubliette! (90 cards, Padlocks enabled)
};

// Deck / banner / messenger location.
enum class DeckType : std::uint8_t {
  kCastle = 0,   // Gray banner
  kVillage = 1,  // Brown banner
};
using Banner = DeckType;
using Location = DeckType;

// Six shield colors + kNoShield sentinel for unused shield slots.
enum class ShieldColor : std::int8_t {
  kNoShield = -1,
  kNobility = 0,       // Blue
  kFaith = 1,          // Purple
  kScholarship = 2,    // Green
  kMilitary = 3,       // Red
  kCraftsmanship = 4,  // Orange
  kPeasantry = 5,      // Yellow
};
using Shield = ShieldColor;

// Turn phase state machine (0..6).
enum class Phase : std::uint8_t {
  kPhaseTurn = 0,              // Unified Window A/B Lock + Step 1 Key + Step 2 Recruit
  kPhaseChooseOption = 1,      // ChooseOne effect A/B (102..103)
  kPhaseDiscardFromRow = 2,    // Gravedigger / Guildmaster / Executioner (104..106)
  kPhaseRefreshRowChoice = 3,  // Lock refresh Castle / Village (107..108)
  kPhaseActivateAdjacent = 4,  // Art Forger / Fortune Teller target cell (109..117)
  kPhaseEndTurnLock = 5,       // Window C end-of-turn Padlock unlock or pass (92..101)
  kPhaseGameOver = 6,          // Terminal
};

// Continuation point after interactive sub-phase resolution.
enum class ReturnStep : std::uint8_t {
  kRetToTurn = 0,     // Window A / Window B Lock finished -> stay in kPhaseTurn
  kRetToStep4 = 1,    // Step 3 recruited card ability finished -> Step 4 Messenger + refill
  kRetToEndTurn = 2,  // Window C Lock finished -> refill any <3 row & advance turn
};

// Per-cell occupancy state on a player's 3x3 tableau.
enum class CellState : std::uint8_t {
  kCellEmpty = 0,
  kCellFaceUp = 1,
  kCellFaceDown = 2,
};

// Primary top-band ability classification.
enum class AbilityKind : std::uint8_t {
  kImmediate = 0,
  kDiscount = 1,
  kLock = 2,
};

// Passive recruitment discount type (bit 0 = Castle, bit 1 = Village).
enum class DiscountType : std::uint8_t {
  kNoDiscount = 0,
  kDiscountCastle = 1,
  kDiscountVillage = 2,
  kDiscountBoth = 3,
};

// Multi-effect resolution policy for immediate / lock abilities.
enum class ResolveMode : std::uint8_t {
  kResolveNone = 0,       // Passive discount card (0 immediate effects)
  kResolveAll = 1,        // Execute immediate_effects[0 .. num_effects - 1] sequentially
  kResolveChooseOne = 2,  // Prompt kPhaseChooseOption between immediate_effects[0] and [1]
};

// Gained / awarded resource type.
enum class ResourceType : std::uint8_t {
  kResNone = 0,
  kResGold = 1,
  kResKeys = 2,
};

// Target player(s) receiving flat resource gain.
enum class RecipientType : std::uint8_t {
  kRecipSelf = 0,
  kRecipOpponents = 1,
  kRecipEveryone = 2,
};

// Spatial scope for shield / cost counting on a player's 3x3 grid.
enum class AreaScope : std::uint8_t {
  kAreaTableau = 0,
  kAreaRow = 1,
  kAreaColumn = 2,
  kAreaRowAndColumn = 3,
};

// Cost comparison mode for kCondCardsWithCost.
enum class CostComparison : std::uint8_t {
  kCmpExact = 0,
  kCmpAtLeast = 1,
};

// Unified condition / counting predicate shared by gainPer, refreshMarketRow bonus, and scoring.
enum class ConditionKind : std::uint8_t {
  kCondNone = 0,
  kCondShield = 1,                  // Count of `shield` in `area`
  kCondDifferentShields = 2,        // Number of distinct shield colors present in `area`
  kCondMissingShieldTypes = 3,      // Number of shield colors (out of 6) absent from tableau
  kCondShieldSets = 4,              // Complete sets of `set_shields[0 .. set_size - 1]` in tableau
  kCondIdenticalShieldTriples = 5,  // Sum over 6 shield colors of floor(count(s) / 3)
  kCondKeys = 6,                    // Player's final total Keys (including unspent Lock keys)
  kCondBanners = 7,                 // Face-up cards of `target_deck` banner in tableau
  kCondBannerSets = 8,              // Complete sets of (req_castle_banners, req_village_banners)
  kCondCardsWithShieldCount = 9,    // Face-up cards carrying exactly `target_count` shields
  kCondCardsWithCost = 10,          // Face-up cards whose printed cost matches (cost_cmp, target_cost)
  kCondDiscountCards = 11,          // Face-up cards with ability_kind == kDiscount
  kCondFaceDownCards = 12,          // Face-down cards in tableau
  kCondPurses = 13,                 // Face-up Purse cards (purse_capacity > 0)
  kCondStoredGold = 14,             // Total Gold stored across all face-up Purses in tableau
  kCondOccupiedSpaces = 15,         // Occupied cells in tableau (face-up + face-down)
  kCondEmptySpaces = 16,            // Empty cells in 3x3 tableau (9 - occupied)
  kCondNeighborShields = 17,        // max(left_neighbor, right_neighbor) count of `shield`
  kCondNeighborBanners = 18,        // max(left_neighbor, right_neighbor) count of `target_deck`
  kCondDifferentCosts = 19,         // Distinct printed Gold costs among face-up cards in tableau
  kCondLockCards = 20,              // Face-up Lock cards (has_padlock) in tableau
};

// Atomic immediate / lock effect type.
enum class EffectType : std::uint8_t {
  kEffNone = 0,
  kEffGain = 1,                 // Gain flat `amount` of `resource` for `recipient`
  kEffGainPer = 2,              // Gain `amount` of `resource` per `cond` count
  kEffDiscardMarketCard = 3,    // Discard 1 card from `target_deck` river; gain `resource` = printed cost
  kEffAddGoldToEachPurse = 4,   // Add up to `amount` Gold from supply onto each face-up Purse
  kEffFillTwoPurses = 5,        // Fill up to 2 face-up Purses from supply (largest remaining room first)
  kEffRefreshMarketRow = 6,     // Lock: choose row, discard & refill to 3 (+ `amount` Keys per `cond` on discarded)
  kEffActivateAdjacent = 7,     // Lock: activate orthogonally adjacent face-up non-Discount/non-ActivateAdjacent card
};

// Endgame scroll scoring rule archetype.
enum class ScoringType : std::uint8_t {
  kScorePurse = 0,            // purse_vp_per_gold (2) * Gold stored on this Purse (max purse_capacity)
  kScorePer = 1,              // points * eval(cond)
  kScoreIfPresent = 2,        // eval(cond) > 0 ? points : 0
  kScoreIfMissing = 3,        // eval(cond) == 0 ? points : 0
  kScorePosition = 4,         // ((pos_mask >> cell) & 1) ? points : 0
  kScoreSumPrintedCosts = 5,  // Sum of printed Gold costs of face-up cards in `area` (row or column)
};

// 5-category score breakdown bucket (sums identically to final_vp[p]).
enum class ScoreCategory : std::uint8_t {
  kCatPurse = 0,        // Purse cards (2 VP * stored gold) + Banker (1 VP * total stored gold)
  kCatKeys = 1,         // Baseline 1 VP/Key + Templar (+1 VP/Key) + Locksmith (+1 VP/Key)
  kCatShields = 2,      // Shield counts, distinct/missing shields, triples, sets, shield ifPresent/ifMissing
  kCatGridBanners = 3,  // Position masks, banner counts/sets, occupied/empty spaces, face-down cards
  kCatCostSpecial = 4,  // Cost counts/distinct/row-col sum, shield-count cards, discount/purse/lock counts
};

struct ConditionSpec {
  ConditionKind kind = ConditionKind::kCondNone;
  ShieldColor shield = ShieldColor::kNoShield;
  AreaScope area = AreaScope::kAreaTableau;
  DeckType target_deck = DeckType::kCastle;
  CostComparison cost_cmp = CostComparison::kCmpExact;
  std::int8_t target_cost = 0;
  std::int8_t target_count = 0;
  std::int8_t set_size = 0;
  std::array<ShieldColor, 3> set_shields = {
      ShieldColor::kNoShield, ShieldColor::kNoShield, ShieldColor::kNoShield};
  std::int8_t req_castle_banners = 0;
  std::int8_t req_village_banners = 0;
};

struct ImmediateEffect {
  EffectType type = EffectType::kEffNone;
  ResourceType resource = ResourceType::kResNone;
  RecipientType recipient = RecipientType::kRecipSelf;
  std::int8_t amount = 0;
  DeckType target_deck = DeckType::kCastle;
  ConditionSpec cond{};
};
using EffectDef = ImmediateEffect;

struct ScoringRule {
  ScoringType type = ScoringType::kScorePer;
  std::int8_t points = 0;
  AreaScope area = AreaScope::kAreaTableau;
  std::uint16_t pos_mask = 0;  // Bit `cell` (0..8, row-major 3*r+c) = 1 iff cell is highlighted on scroll
  ConditionSpec cond{};
};

struct CardDef {
  int id = 0;               // Canonical ID 0..89
  int gamepark_id = 0;      // GamePark Card enum ID (1..39, 50..55, 100..138, 150..155)
  int hullqin_id = 0;       // HullQin cbjnh ID (1..90)
  const char* name = "";    // Official English name
  const char* enum_name = "";
  DeckType deck = DeckType::kCastle;
  bool is_expansion = false;
  std::int8_t cost = 0;
  std::int8_t num_shields = 1;  // 1..3
  std::array<ShieldColor, kMaxCardShields> shields = {
      ShieldColor::kNoShield, ShieldColor::kNoShield, ShieldColor::kNoShield};
  bool moves_messenger = false;
  bool has_padlock = false;
  AbilityKind ability_kind = AbilityKind::kImmediate;
  DiscountType discount = DiscountType::kNoDiscount;
  std::int8_t discount_castle = 0;
  std::int8_t discount_village = 0;
  ResolveMode resolve_mode = ResolveMode::kResolveAll;
  std::int8_t num_effects = 0;
  std::array<ImmediateEffect, kMaxCardEffects> immediate_effects{};
  std::int8_t purse_capacity = 0;
  std::int8_t purse_vp_per_gold = 0;
  ScoreCategory score_cat = ScoreCategory::kCatCostSpecial;
  ScoringRule scoring_rule{};

  constexpr bool is_purse() const noexcept { return purse_capacity > 0; }
  constexpr bool is_discount() const noexcept { return ability_kind == AbilityKind::kDiscount; }
  constexpr bool is_lock() const noexcept { return has_padlock; }

  constexpr int count_shield(ShieldColor target) const noexcept {
    int cnt = 0;
    for (int i = 0; i < num_shields; ++i) {
      if (shields[static_cast<std::size_t>(i)] == target) {
        ++cnt;
      }
    }
    return cnt;
  }

  constexpr bool has_shield(ShieldColor target) const noexcept {
    return count_shield(target) > 0;
  }
};

// Static card tables defined in castlecombo_data.cpp (generated from cards_90_cross_platform.json).
extern const std::array<CardDef, kNumTotalCards> kCards;
extern const std::array<int, 156> kGameParkToCanonical;
extern const std::array<int, 91> kHullQinToCanonical;

inline const CardDef& card_def(int id) {
  if (id < 0 || id >= kNumTotalCards) {
    throw std::out_of_range("castlecombo::card_def: canonical card id out of range [0, 89]: " +
                            std::to_string(id));
  }
  return kCards[static_cast<std::size_t>(id)];
}

inline int card_id_from_gamepark(int gp_id) {
  if (gp_id < 0 || gp_id >= static_cast<int>(kGameParkToCanonical.size())) {
    throw std::out_of_range("castlecombo::card_id_from_gamepark: GamePark id out of range: " +
                            std::to_string(gp_id));
  }
  const int cid = kGameParkToCanonical[static_cast<std::size_t>(gp_id)];
  if (cid < 0) {
    throw std::invalid_argument("castlecombo::card_id_from_gamepark: invalid GamePark card id: " +
                                std::to_string(gp_id));
  }
  return cid;
}

inline int card_id_from_hullqin(int hq_id) {
  if (hq_id < 1 || hq_id >= static_cast<int>(kHullQinToCanonical.size())) {
    throw std::out_of_range("castlecombo::card_id_from_hullqin: HullQin id out of range [1, 90]: " +
                            std::to_string(hq_id));
  }
  const int cid = kHullQinToCanonical[static_cast<std::size_t>(hq_id)];
  if (cid < 0) {
    throw std::invalid_argument("castlecombo::card_id_from_hullqin: unmapped HullQin card id: " +
                                std::to_string(hq_id));
  }
  return cid;
}

inline int card_id_to_gamepark(int id) {
  return card_def(id).gamepark_id;
}

inline int card_id_to_hullqin(int id) {
  return card_def(id).hullqin_id;
}

constexpr const char* deck_name(DeckType d) noexcept {
  return d == DeckType::kCastle ? "castle" : "village";
}

constexpr const char* shield_name(ShieldColor s) noexcept {
  switch (s) {
    case ShieldColor::kNobility:
      return "nobility";
    case ShieldColor::kFaith:
      return "faith";
    case ShieldColor::kScholarship:
      return "scholarship";
    case ShieldColor::kMilitary:
      return "military";
    case ShieldColor::kCraftsmanship:
      return "craftsmanship";
    case ShieldColor::kPeasantry:
      return "peasantry";
    case ShieldColor::kNoShield:
      return "none";
  }
  return "none";
}

constexpr const char* phase_name(Phase p) noexcept {
  switch (p) {
    case Phase::kPhaseTurn:
      return "turn";
    case Phase::kPhaseChooseOption:
      return "choose_option";
    case Phase::kPhaseDiscardFromRow:
      return "discard_from_row";
    case Phase::kPhaseRefreshRowChoice:
      return "refresh_row_choice";
    case Phase::kPhaseActivateAdjacent:
      return "activate_adjacent";
    case Phase::kPhaseEndTurnLock:
      return "end_turn_lock";
    case Phase::kPhaseGameOver:
      return "game_over";
  }
  return "unknown";
}

}  // namespace board_ai::castlecombo
