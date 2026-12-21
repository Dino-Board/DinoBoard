#pragma once

#include <array>
#include <cstdint>
#include <utility>

namespace board_ai::wingspan {

constexpr int kNumPlayers = 2;
constexpr int kNumRounds = 4;
constexpr std::array<int, kNumRounds> kTurnsPerRound = {8, 7, 6, 5};
constexpr int kTotalTurnsPerPlayer = 26;

constexpr int kNumBirds = 180;          // 0..169 Base, 170..179 Swift Start
constexpr int kNumBaseBirds = 170;
constexpr int kSwiftStartFirstId = 170;
constexpr int kNumSwiftStartBirds = 10;
constexpr int kNumBonuses = 26;         // 0..25
constexpr int kNumGoals = 16;           // 0..15
constexpr int kNumGoalTiles = 8;        // 8 physical double-sided tiles (g & 7, pair = g ^ 8)
constexpr int kNumFoods = 5;            // 0=Inv, 1=Seed, 2=Fish, 3=Fruit, 4=Rodent
constexpr int kNumDieFaces = 6;         // 0..4 single foods + 5=InvOrSeed choice face
constexpr int kNumFeederDice = 5;
constexpr int kTraySize = 3;
constexpr int kStartDealBirds = 5;
constexpr int kStartDealBonuses = 2;
constexpr int kStartKeepResourcesTotal = 5;

constexpr int kNumHabitats = 3;
constexpr int kMaxHabitatSlots = 5;
constexpr int kNumBoardCols = 6;        // col 0..5 = current number of birds in row

// BGA Arena banned card IDs.
constexpr int kBannedChihuahuanRaven = 53;
constexpr int kBannedCommonRaven = 62;
constexpr int kBannedFranklinsGull = 76;
constexpr int kBannedKilldeer = 96;
constexpr int kBannedWoodDuck = 163;

// BGA language-dependent bonus card IDs removed when include_lang_bonuses == 0 ("Exclude").
constexpr int kLangBonusAnatomist = 0;
constexpr int kLangBonusCartographer = 5;
constexpr int kLangBonusHistorian = 12;
constexpr int kLangBonusPhotographer = 18;

enum GoalBoardType : std::int8_t {
  kGoalBoardGreen = 0,  // Competitive majority board (1st/2nd/3rd place by round)
  kGoalBoardBlue = 1,   // Less-competitive board: 1 VP per qualifying item, max 5 VP
};

enum PowerfulBirdsMode : std::int8_t {
  kPowerfulIncludeAll = 0,      // Keep all Base birds
  kPowerfulRemoveBig4 = 1,      // Remove 53, 62, 76, 96
  kPowerfulRemovePlusDuck = 2,  // Remove 53, 62, 76, 96, 163 (BGA default)
};

enum FoodType : std::int8_t {
  kFoodNone = -1,
  kFoodInvertebrate = 0,
  kFoodSeed = 1,
  kFoodFish = 2,
  kFoodFruit = 3,
  kFoodRodent = 4,
};

enum DieFace : std::int8_t {
  kDieInvertebrate = 0,
  kDieSeed = 1,
  kDieFish = 2,
  kDieFruit = 3,
  kDieRodent = 4,
  kDieInvOrSeed = 5,
};

enum Habitat : std::int8_t {
  kHabNone = -1,
  kHabForest = 0,
  kHabGrassland = 1,
  kHabWetland = 2,
};

constexpr std::uint8_t kHabMaskForest = 1u << 0;
constexpr std::uint8_t kHabMaskGrassland = 1u << 1;
constexpr std::uint8_t kHabMaskWetland = 1u << 2;

enum NestType : std::int8_t {
  kNestBowl = 0,
  kNestCavity = 1,
  kNestGround = 2,
  kNestPlatform = 3,
  kNestWild = 4,
  kNestNone = 5,
};

constexpr bool NestMatches(NestType bird_nest, NestType target_nest) {
  if (target_nest == kNestNone || bird_nest == kNestNone) return false;
  return bird_nest == kNestWild || bird_nest == target_nest;
}

enum PowerColor : std::int8_t {
  kColorNone = 0,
  kColorBrown = 1,
  kColorPink = 2,
  kColorWhite = 3,
};

enum DeckMode : std::uint8_t {
  kDeckBgaArenaModern = 0,  // 175 birds: 0..179 excluding 53, 62, 76, 96, 163
  kDeckBgaBaseNoBig4 = 1,   // 166 birds: 0..169 excluding 53, 62, 76, 96
  kDeckFull180 = 2,         // 180 birds: all 0..179 (for 100% differential testing)
  kNumDeckModes = 3,
};

enum PowerKind : std::uint8_t {
  kPowerNone = 0,
  kPowerGainFoodSupply = 1,
  kPowerGainFoodFeeder = 2,
  kPowerGainFoodFeederChoice = 3,
  kPowerGainFoodFeederMayCache = 4,
  kPowerGainDieAny = 5,
  kPowerCacheFoodSupply = 6,
  kPowerRollNotInFeederCache = 7,
  kPowerPredatorHunt = 8,
  kPowerLayEggOnThis = 9,
  kPowerLayEggAny = 10,
  kPowerAllPlayersLayEggOnNest = 11,
  kPowerDrawCards = 12,
  kPowerDrawCardsThenDiscardEot = 13,
  kPowerAllPlayersDraw = 14,
  kPowerAllPlayersGainFood = 15,
  kPowerEachPlayerGainsDieChooseOrder = 16,
  kPowerFewestForestGainsDie = 17,
  kPowerFewestWetlandDrawsCard = 18,
  kPowerDiscardEggForWild = 19,
  kPowerDiscardEggForCards = 20,
  kPowerTradeWildFood = 21,
  kPowerTuckFromDeckPaid = 22,
  kPowerTuckFromHandThenDraw = 23,
  kPowerTuckFromHandThenLayOnThis = 24,
  kPowerTuckFromHandThenLayAny = 25,
  kPowerTuckFromHandThenGainFoodSupply = 26,
  kPowerTuckFromHandThenGainFoodChoice = 27,
  kPowerMoveBirdIfRightmost = 28,
  kPowerRepeatBrownPower = 29,
  kPowerRepeatPredatorPower = 30,
  kPowerPinkLayEggOnNest = 31,
  kPowerPinkPredatorFeeder = 32,
  kPowerPinkPlayBirdGainFood = 33,
  kPowerPinkPlayBirdTuck = 34,
  kPowerPinkGainFoodCache = 35,
  kPowerDrawBonusKeep = 36,
  kPowerDrawFromTrayAll = 37,
  kPowerDrawNPlusOneDraft = 38,
  kPowerGainAllFoodFeeder = 39,
  kPowerLayEggAllNest = 40,
  kPowerPlayAdditionalBird = 41,
  kPowerPlayAdditionalBirdHere = 42,
  kNumPowerKinds = 43,
};

enum BonusKind : std::uint8_t {
  kBonusBirdMask = 0,
  kBonusBirdsWith4PlusEggs = 1,
  kBonusMinHabitatBirds = 2,
  kBonusBirdsWith1PlusEggs = 3,
  kBonusHandSizeAtEnd = 4,
};

enum GoalKind : std::uint8_t {
  kGoalEggsInNest = 0,
  kGoalBirdsInHabitat = 1,
  kGoalTotalBirds = 2,
  kGoalNestBirdsWithEggs = 3,
  kGoalEggsInHabitat = 4,
  kGoalSetsOfEggs3Habitats = 5,
};
// Printed player-mat egg costs & action yield/trade tracks (col = 0..5 birds in row).
constexpr std::array<std::int8_t, kMaxHabitatSlots> kPlayBirdEggCost = {0, 1, 1, 2, 2};
constexpr std::array<std::int8_t, kNumBoardCols> kForestFoodGain = {1, 1, 2, 2, 3, 3};
constexpr std::array<std::int8_t, kNumBoardCols> kForestCardToFoodTrade = {0, 1, 0, 1, 0, 1};
constexpr std::array<std::int8_t, kNumBoardCols> kGrasslandEggLay = {2, 2, 3, 3, 4, 4};
constexpr std::array<std::int8_t, kNumBoardCols> kGrasslandFoodToEggTrade = {0, 1, 0, 1, 0, 1};
constexpr std::array<std::int8_t, kNumBoardCols> kWetlandCardDraw = {1, 1, 2, 2, 3, 3};
constexpr std::array<std::int8_t, kNumBoardCols> kWetlandEggToCardTrade = {0, 1, 0, 1, 0, 1};

constexpr std::array<std::array<std::int8_t, kNumBoardCols>, kNumHabitats> kHabitatBaseYield = {{
    {1, 1, 2, 2, 3, 3},
    {2, 2, 3, 3, 4, 4},
    {1, 1, 2, 2, 3, 3},
}};
constexpr std::array<std::array<std::int8_t, kNumBoardCols>, kNumHabitats> kHabitatCanTrade = {{
    {0, 1, 0, 1, 0, 1},
    {0, 1, 0, 1, 0, 1},
    {0, 1, 0, 1, 0, 1},
}};

// Competitive Green Goal Board payouts by round (0..3).
constexpr std::array<int, kNumRounds> kGreenGoal1stVp = {4, 5, 6, 7};
constexpr std::array<int, kNumRounds> kGreenGoal2ndVp = {1, 2, 3, 4};
constexpr std::array<int, kNumRounds> kGreenGoal3rdVp = {0, 1, 2, 3};

constexpr std::pair<int, int> ScoreGreenGoal2P(int round_idx, int val_p0, int val_p1) {
  const int p1 = kGreenGoal1stVp[round_idx];
  const int p2 = kGreenGoal2ndVp[round_idx];
  if (val_p0 <= 0 && val_p1 <= 0) return {0, 0};
  if (val_p0 == val_p1) {
    const int tie_vp = (p1 + p2) / 2;
    return {tie_vp, tie_vp};
  }
  if (val_p0 > val_p1) return {p1, val_p1 > 0 ? p2 : 0};
  return {val_p0 > 0 ? p2 : 0, p1};
}

// Blue Goal Board ("One point per targeted item", 5-4-3-2-1-0 track):
// All 16 Core/Base goals award min(5, max(0, count)) independently to each player.
constexpr std::pair<int, int> ScoreBlueGoal2P(int goal_id, int val_p0, int val_p1) {
  (void)goal_id;
  const int s0 = val_p0 <= 0 ? 0 : (val_p0 >= 5 ? 5 : val_p0);
  const int s1 = val_p1 <= 0 ? 0 : (val_p1 >= 5 ? 5 : val_p1);
  return {s0, s1};
}

constexpr std::pair<int, int> ScoreGoal2P(int goal_board_type, int round_idx, int goal_id,
                                          int val_p0, int val_p1) {
  if (goal_board_type == kGoalBoardBlue) {
    return ScoreBlueGoal2P(goal_id, val_p0, val_p1);
  }
  return ScoreGreenGoal2P(round_idx, val_p0, val_p1);
}

constexpr bool IsBirdEnabledByOptions(int bird_id, int powerful_birds_mode, int include_swift_start) {
  if (bird_id < 0 || bird_id >= kNumBirds) return false;
  if (include_swift_start == 0 && bird_id >= kSwiftStartFirstId) return false;
  if (powerful_birds_mode >= kPowerfulRemoveBig4) {
    if (bird_id == kBannedChihuahuanRaven || bird_id == kBannedCommonRaven ||
        bird_id == kBannedFranklinsGull || bird_id == kBannedKilldeer) {
      return false;
    }
    if (powerful_birds_mode >= kPowerfulRemovePlusDuck && bird_id == kBannedWoodDuck) {
      return false;
    }
  }
  return true;
}

constexpr bool IsBonusEnabledByOptions(int bonus_id, int include_lang_bonuses) {
  if (bonus_id < 0 || bonus_id >= kNumBonuses) return false;
  if (include_lang_bonuses == 0) {
    if (bonus_id == kLangBonusAnatomist || bonus_id == kLangBonusCartographer ||
        bonus_id == kLangBonusHistorian || bonus_id == kLangBonusPhotographer) {
      return false;
    }
  }
  return true;
}

constexpr DeckMode LegacyDeckModeForOptions(int powerful_birds_mode, int include_swift_start) {
  if (powerful_birds_mode == kPowerfulIncludeAll && include_swift_start != 0) return kDeckFull180;
  if (powerful_birds_mode == kPowerfulRemoveBig4 && include_swift_start == 0) return kDeckBgaBaseNoBig4;
  return kDeckBgaArenaModern;
}

struct BirdSpec {
  std::int16_t id;
  const char* name;
  std::int8_t vp;
  NestType nest;
  std::int8_t egg_limit;
  std::int16_t wingspan_cm;
  std::uint8_t habitat_mask;
  std::array<std::int8_t, kNumFoods> food_cost;
  std::int8_t wild_food_cost;
  std::int8_t total_food_cost;
  bool is_or_cost;
  bool is_flocking;
  bool is_predator;
  bool is_swift_start;
  PowerColor power_color;
  PowerKind power_kind;
  std::int8_t power_amount;
  std::int8_t power_keep_or_extra;
  FoodType power_food_a;
  FoodType power_food_b;
  Habitat power_habitat;
  NestType power_nest;
  std::int16_t power_wingspan_cm;
  bool power_exclude_self;
  std::uint32_t bonus_mask;

  constexpr bool CanLiveIn(Habitat h) const {
    return h >= kHabForest && h <= kHabWetland && ((habitat_mask & (1u << static_cast<int>(h))) != 0);
  }
};

struct BonusSpec {
  std::int8_t id;
  const char* name;
  BonusKind kind;
  std::int8_t per_bird_vp;
  std::int8_t tier1_min;
  std::int8_t tier1_vp;
  std::int8_t tier2_min;
  std::int8_t tier2_vp;
  std::int16_t eligible_deck_count;
  std::array<std::uint64_t, 3> bird_mask;

  constexpr bool MatchesBird(int bird_id) const {
    return bird_id >= 0 && bird_id < kNumBirds &&
           ((bird_mask[bird_id >> 6] & (1ULL << (bird_id & 63))) != 0ULL);
  }
  constexpr int ScoreCount(int qualifying_count) const {
    if (per_bird_vp > 0) return qualifying_count * static_cast<int>(per_bird_vp);
    if (tier2_min > 0 && qualifying_count >= tier2_min) return tier2_vp;
    if (tier1_min > 0 && qualifying_count >= tier1_min) return tier1_vp;
    return 0;
  }
};

struct GoalSpec {
  std::int8_t id;
  const char* name;
  std::int8_t tile_id;
  std::int8_t pair_goal_id;
  GoalKind kind;
  Habitat target_habitat;
  NestType target_nest;
};

extern const std::array<BirdSpec, kNumBirds> kBirdSpecs;
extern const std::array<BonusSpec, kNumBonuses> kBonusSpecs;
extern const std::array<GoalSpec, kNumGoals> kGoalSpecs;
extern const std::array<std::int8_t, kNumGoals> kGoalTileId;
extern const std::array<std::int8_t, kNumGoals> kGoalTilePair;
extern const std::array<std::array<std::uint64_t, 3>, kNumDeckModes> kDeckBirdMasks;

// 11,172-game GM (min_elo >= 400) empirical priors from BGA 2P Arena corpus.
extern const std::array<std::array<float, kNumRounds>, kNumBirds> kBirdGmPriorVp;
extern const std::array<std::array<float, kNumRounds>, kNumBirds> kBirdGmMargin;
extern const std::array<float, kNumBonuses> kBonusGmExpectedVp;

constexpr int DeckSizeForMode(DeckMode mode) {
  switch (mode) {
    case kDeckBgaArenaModern: return 175;
    case kDeckBgaBaseNoBig4: return 166;
    case kDeckFull180: return 180;
    default: return 175;
  }
}

bool IsBirdInDeckMode(int bird_id, DeckMode mode);

}  // namespace board_ai::wingspan
