#pragma once

#include <array>
#include <cstdint>

namespace board_ai::forestshuffle {

constexpr int kNumPlayers = 2;
constexpr int kNumCards = 233;          // 0..232 (Base 158 + 3 Winter + Alpine 36 + Woodland Edge 36)
constexpr int kNumPlayableCards = 230;  // non-winter cards
constexpr int kNumWinterCards = 3;
constexpr int kWinterCardFirst = 66;
constexpr int kWinterCardLast = 68;
constexpr int kRemovedAtSetup = 90;     // BGA CARD_TO_REMOVE[2 expansions][2 players] = 90 (max capacity)
constexpr int kDeckInitSize = 143;      // (230 - 90) + 3 = 143 max capacity; bottom 46 + 2 winter = 48, 3rd winter at idx 48, top 94
constexpr int kWinter1DeckIdx = 48;     // Dual/single-exp 0-based index from bottom where 1st winter card sits (44 in Base)

// Expansion bitmask flags & runtime mix mode.
constexpr std::uint8_t kExpNone = 0x00;
constexpr std::uint8_t kExpAlpine = 0x01;
constexpr std::uint8_t kExpWoodland = 0x02;
constexpr std::uint8_t kExpBoth = 0x03;

enum class ForestShuffleMixMode : std::uint8_t {
  kFixedBoth = 0,
  kFixedBase = 1,
  kFixedAlpine = 2,
  kFixedWoodland = 3,
  kMixAll = 4,
};
constexpr int kStartHandSize = 6;
constexpr int kHandLimit = 10;
constexpr int kClearingLimit = 10;
constexpr int kNumTreeSyms = 10;        // 8 base trees + Larix + Pinus
constexpr int kNumRealTrees = 10;       // species 0..9
constexpr int kNumSpecies = 94;         // 0..9 real trees, 10..12 shrubs, 13..92 dwellers, 93 sapling
constexpr int kNumCardKinds = 160;      // distinct (type, species, tree_symbols) templates
constexpr int kMaxTreesPerPlayer = 40;
constexpr int kMaxTopStack = 12;        // Urtica allows stacking butterflies on top
constexpr int kMaxHaresPerSlot = 12;
constexpr int kMaxToadsPerSlot = 2;
constexpr int kMaxPendingActions = 28;

// Action space (all actions bind 1-to-1 to semantic token pointer heads; stand-in = kActionSpace).
constexpr int kActDrawDeck = 0;
constexpr int kActDone = 1;
constexpr int kActClearingBase = 2;
constexpr int kActHandSide0Base = kActClearingBase + kNumCardKinds;
constexpr int kActHandSide1Base = kActHandSide0Base + kNumCardKinds;
constexpr int kActHandSaplingBase = kActHandSide1Base + kNumCardKinds;
constexpr int kActPickTreeBase = kActHandSaplingBase + kNumCardKinds;
constexpr int kActionSpace = kActPickTreeBase + kMaxTreesPerPlayer;
constexpr int kActHiddenStandIn = kActionSpace;  // outside policy head for face-down plays

enum CardType : std::int8_t {
  kCardTree = 0,       // real trees AND shrubs (played as a root plant in forest)
  kCardHorizontal = 1,
  kCardVertical = 2,
  kCardWinter = 3,
};

enum TreeSym : std::int8_t {
  kSymBeech = 0,
  kSymBirch = 1,
  kSymDouglasFir = 2,
  kSymHorseChestnut = 3,
  kSymLinden = 4,
  kSymOak = 5,
  kSymSilverFir = 6,
  kSymSycamore = 7,
  kSymLarix = 8,
  kSymPinus = 9,
  kSymNone = 10,
};

enum SlotPos : std::int8_t {
  kSlotTop = 0,
  kSlotBottom = 1,
  kSlotLeft = 2,
  kSlotRight = 3,
  kSlotTree = 4,
  kSlotSapling = 5,
};

enum TagMask : std::uint16_t {
  kTagNone      = 0,
  kTagTree      = 1u << 0,
  kTagBird      = 1u << 1,
  kTagButterfly = 1u << 2,
  kTagInsect    = 1u << 3,
  kTagPlant     = 1u << 4,
  kTagMushroom  = 1u << 5,
  kTagAmphibian = 1u << 6,
  kTagPaw       = 1u << 7,
  kTagBat       = 1u << 8,
  kTagCloven    = 1u << 9,
  kTagDeer      = 1u << 10,
  kTagMountain  = 1u << 11,
  kTagWoodland  = 1u << 12,
  kTagShrub     = 1u << 13,
};
constexpr int kNumTags = 14;

// Named bit indices into PlayerSummary::tag_counts (guarded against off-by-1 shifts).
enum TagBitIndex : int {
  kTagIdxTree      = 0,
  kTagIdxBird      = 1,
  kTagIdxButterfly = 2,
  kTagIdxInsect    = 3,
  kTagIdxPlant     = 4,
  kTagIdxMushroom  = 5,
  kTagIdxAmphibian = 6,
  kTagIdxPaw       = 7,
  kTagIdxBat       = 8,
  kTagIdxCloven    = 9,
  kTagIdxDeer      = 10,
  kTagIdxMountain  = 11,
  kTagIdxWoodland  = 12,
  kTagIdxShrub     = 13,
};
static_assert((1u << kTagIdxTree) == kTagTree);
static_assert((1u << kTagIdxMushroom) == kTagMushroom);
static_assert((1u << kTagIdxAmphibian) == kTagAmphibian);
static_assert((1u << kTagIdxPaw) == kTagPaw);
static_assert((1u << kTagIdxBat) == kTagBat);
static_assert((1u << kTagIdxCloven) == kTagCloven);
static_assert((1u << kTagIdxDeer) == kTagDeer);
static_assert((1u << kTagIdxMountain) == kTagMountain);
static_assert((1u << kTagIdxWoodland) == kTagWoodland);
static_assert((1u << kTagIdxShrub) == kTagShrub);

// Special free-play filter args (>= kNumTags) for species-name or sapling free plays.
constexpr int kFreeArgSqueaker = 100;
constexpr int kFreeArgSapling = 101;

enum SpeciesId : std::int8_t {
  kSpBeech = 0,
  kSpBirch = 1,
  kSpDouglasFir = 2,
  kSpHorseChestnut = 3,
  kSpLinden = 4,
  kSpOak = 5,
  kSpSilverFir = 6,
  kSpSycamore = 7,
  kSpLarixDecidua = 8,
  kSpPinusCembra = 9,
  kSpBlackthorn = 10,
  kSpCommonHazel = 11,
  kSpSambucus = 12,
  kSpAquilaChrysaetos = 13,
  kSpBarbastelleBat = 14,
  kSpBarnOwl = 15,
  kSpBechstein = 16,
  kSpBeechMarten = 17,
  kSpBeehive = 18,
  kSpBlackberries = 19,
  kSpBrownBear = 20,
  kSpBrownLongEaredBat = 21,
  kSpBullfinch = 22,
  kSpCamberwellBeauty = 23,
  kSpCapraIbex = 24,
  kSpChaffinch = 25,
  kSpChanterelle = 26,
  kSpCommonNightingale = 27,
  kSpCommonPipistrelle = 28,
  kSpCommonToad = 29,
  kSpCorvusCorax = 30,
  kSpCraterellusCornucopiodes = 31,
  kSpDigitalis = 32,
  kSpEurasianJay = 33,
  kSpEurasianMagpie = 34,
  kSpEuropeanBadger = 35,
  kSpEuropeanBison = 36,
  kSpEuropeanFatDormouse = 37,
  kSpEuropeanHare = 38,
  kSpEuropeanPolecat = 39,
  kSpEuropeanWaterVole = 40,
  kSpEuropeanWildcat = 41,
  kSpFallowDeer = 42,
  kSpFireSalamander = 43,
  kSpFireflies = 44,
  kSpFlyAgaric = 45,
  kSpGentiana = 46,
  kSpGnat = 47,
  kSpGoshawk = 48,
  kSpGreatGreenBushCricket = 49,
  kSpGreatSpottedWoodpecker = 50,
  kSpGreaterHorseshoeBat = 51,
  kSpGypaetusBarbatus = 52,
  kSpHedgehog = 53,
  kSpHypsugoSavii = 54,
  kSpIchthyosauraAlpestris = 55,
  kSpLargeTortoiseshell = 56,
  kSpLeontopodiumNivale = 57,
  kSpLepusTimidus = 58,
  kSpLynx = 59,
  kSpMapButterfly = 60,
  kSpMarmotaMarmota = 61,
  kSpMole = 62,
  kSpMosquito = 63,
  kSpMoss = 64,
  kSpParasolMushroom = 65,
  kSpParnassiusPhoebus = 66,
  kSpPeacockButterfly = 67,
  kSpPennyBun = 68,
  kSpPondTurtle = 69,
  kSpPurpleEmperor = 70,
  kSpRaccoon = 71,
  kSpRedDeer = 72,
  kSpRedFox = 73,
  kSpRedSquirrel = 74,
  kSpRoeDeer = 75,
  kSpRupicapraRupicapra = 76,
  kSpSilverWashedFritillary = 77,
  kSpSqueaker = 78,
  kSpSqueakerEdge = 79,
  kSpStagBeetle = 80,
  kSpTawnyOwl = 81,
  kSpTetraoUrogallus = 82,
  kSpTreeFerns = 83,
  kSpTreeFrog = 84,
  kSpUrtica = 85,
  kSpVacciniummyrtillus = 86,
  kSpVioletCarpenterBee = 87,
  kSpWildBoar = 88,
  kSpWildBoarFemale = 89,
  kSpWildStrawberries = 90,
  kSpWolf = 91,
  kSpWoodAnt = 92,
  kSpTreeSapling = 93,
};

struct SpeciesSpec {
  const char* name;
  std::int8_t cost;
  std::uint16_t tags;
};

struct CardKindSpec {
  const char* name;
  CardType type;
  std::int8_t species[2];   // [0]=Tree/Shrub/Left/Top, [1]=-1/Right/Bottom
  std::int8_t tree_sym[2];  // [0]=Tree/Shrub/Left/Top sym, [1]=-1/Right/Bottom sym
  std::int8_t copies;       // total copies in 230-card dual-expansion deck
};

struct PhysicalCardSpec {
  std::int16_t kind;  // 0..kNumCardKinds-1, or -1 for winter cards
  CardType type;
};

extern const std::array<SpeciesSpec, kNumSpecies> kSpeciesSpecs;
extern const std::array<CardKindSpec, kNumCardKinds> kCardKindSpecs;
extern const std::array<PhysicalCardSpec, kNumCards> kPhysicalCards;

inline bool is_winter_card(int cid) {
  return cid >= kWinterCardFirst && cid <= kWinterCardLast;
}

constexpr bool is_alpine_card(int cid) noexcept {
  return cid >= 161 && cid <= 196;
}

constexpr bool is_woodland_card(int cid) noexcept {
  return cid >= 197 && cid <= 232;
}

constexpr bool is_card_active_in_mode(int cid, bool has_alpine, bool has_woodland) noexcept {
  if (cid < 0 || cid >= kNumCards) return false;
  if (is_alpine_card(cid)) return has_alpine;
  if (is_woodland_card(cid)) return has_woodland;
  return true;
}

constexpr bool is_alpine_kind(int kind) noexcept {
  return kind == 8 || kind == 9 || (kind >= 102 && kind <= 123);
}

constexpr bool is_woodland_kind(int kind) noexcept {
  return kind >= 124 && kind <= 159;
}

constexpr bool is_kind_active_in_mode(int kind, bool has_alpine, bool has_woodland) noexcept {
  if (kind < 0 || kind >= kNumCardKinds) return false;
  if (is_alpine_kind(kind)) return has_alpine;
  if (is_woodland_kind(kind)) return has_woodland;
  return true;
}

// Exact BGA / official 2P deck setup math across all 4 expansion modes.
constexpr int playable_pool_for_mode(bool has_alpine, bool has_woodland) noexcept {
  return 158 + (has_alpine ? 36 : 0) + (has_woodland ? 36 : 0);
}

constexpr int removed_at_setup_for_mode(bool has_alpine, bool has_woodland) noexcept {
  return (!has_alpine && !has_woodland) ? 30 : ((has_alpine && has_woodland) ? 90 : 55);
}

constexpr int remaining_non_winter_for_mode(bool has_alpine, bool has_woodland) noexcept {
  return playable_pool_for_mode(has_alpine, has_woodland) -
         removed_at_setup_for_mode(has_alpine, has_woodland);
}

constexpr int bottom_non_winter_for_mode(bool has_alpine, bool has_woodland) noexcept {
  return remaining_non_winter_for_mode(has_alpine, has_woodland) / 3;
}

constexpr int winter1_deck_idx_for_mode(bool has_alpine, bool has_woodland) noexcept {
  return bottom_non_winter_for_mode(has_alpine, has_woodland) + 2;
}

constexpr int deck_init_size_for_mode(bool has_alpine, bool has_woodland) noexcept {
  return remaining_non_winter_for_mode(has_alpine, has_woodland) + kNumWinterCards;
}

static_assert(playable_pool_for_mode(false, false) == 158);
static_assert(playable_pool_for_mode(true, false) == 194);
static_assert(playable_pool_for_mode(false, true) == 194);
static_assert(playable_pool_for_mode(true, true) == kNumPlayableCards);
static_assert(removed_at_setup_for_mode(false, false) == 30);
static_assert(removed_at_setup_for_mode(true, false) == 55);
static_assert(removed_at_setup_for_mode(false, true) == 55);
static_assert(removed_at_setup_for_mode(true, true) == kRemovedAtSetup);
static_assert(remaining_non_winter_for_mode(false, false) == 128);
static_assert(remaining_non_winter_for_mode(true, false) == 139);
static_assert(remaining_non_winter_for_mode(false, true) == 139);
static_assert(remaining_non_winter_for_mode(true, true) == 140);
static_assert(bottom_non_winter_for_mode(false, false) == 42);
static_assert(bottom_non_winter_for_mode(true, false) == 46);
static_assert(bottom_non_winter_for_mode(false, true) == 46);
static_assert(bottom_non_winter_for_mode(true, true) == 46);
static_assert(winter1_deck_idx_for_mode(false, false) == 44);
static_assert(winter1_deck_idx_for_mode(true, false) == 48);
static_assert(winter1_deck_idx_for_mode(false, true) == 48);
static_assert(winter1_deck_idx_for_mode(true, true) == kWinter1DeckIdx);
static_assert(deck_init_size_for_mode(false, false) == 131);
static_assert(deck_init_size_for_mode(true, false) == 142);
static_assert(deck_init_size_for_mode(false, true) == 142);
static_assert(deck_init_size_for_mode(true, true) == kDeckInitSize);

inline bool is_shrub_species(int sp) {
  return sp == kSpBlackthorn || sp == kSpCommonHazel || sp == kSpSambucus;
}

inline bool is_real_tree_species(int sp) {
  return (sp >= 0 && sp < kNumRealTrees) || sp == kSpTreeSapling;
}

inline bool is_squeaker_species(int sp) {
  return sp == kSpSqueaker || sp == kSpSqueakerEdge;
}

inline bool is_hare_species(int sp) {
  return sp == kSpEuropeanHare || sp == kSpLepusTimidus;
}

inline bool species_has_tag(int sp, std::uint16_t tag) {
  return sp >= 0 && sp < kNumSpecies && (kSpeciesSpecs[static_cast<std::size_t>(sp)].tags & tag) != 0;
}

inline bool card_has_tree_sym(int cid, int sym) {
  if (cid < 0 || cid >= kNumCards) return false;
  const int k = kPhysicalCards[static_cast<std::size_t>(cid)].kind;
  if (k < 0) return false;
  const auto& ks = kCardKindSpecs[static_cast<std::size_t>(k)];
  return ks.tree_sym[0] == sym || ks.tree_sym[1] == sym;
}

inline bool card_has_any_tag(int cid, std::uint16_t mask) {
  if (cid < 0 || cid >= kNumCards) return false;
  const int k = kPhysicalCards[static_cast<std::size_t>(cid)].kind;
  if (k < 0) return false;
  const auto& ks = kCardKindSpecs[static_cast<std::size_t>(k)];
  if (ks.species[0] >= 0 && (kSpeciesSpecs[static_cast<std::size_t>(ks.species[0])].tags & mask)) return true;
  if (ks.species[1] >= 0 && (kSpeciesSpecs[static_cast<std::size_t>(ks.species[1])].tags & mask)) return true;
  return false;
}

inline SlotPos card_side_slot(CardType type, int side) {
  if (type == kCardTree) return kSlotTree;
  if (type == kCardHorizontal) return side == 0 ? kSlotLeft : kSlotRight;
  if (type == kCardVertical) return side == 0 ? kSlotTop : kSlotBottom;
  return kSlotTree;
}

inline bool kind_has_tree_sym(int kind, int sym) {
  if (kind < 0 || kind >= kNumCardKinds || sym < 0 || sym >= kNumTreeSyms) return false;
  const auto& ks = kCardKindSpecs[static_cast<std::size_t>(kind)];
  return ks.tree_sym[0] == sym || ks.tree_sym[1] == sym;
}

inline bool species_has_tree_bonus(int sp) {
  switch (sp) {
    case kSpDouglasFir:
    case kSpOak:
    case kSpWolf:
    case kSpCommonNightingale:
    case kSpEuropeanPolecat:
    case kSpEuropeanWaterVole:
    case kSpBrownBear:
    case kSpSilverFir:
    case kSpEuropeanBadger:
    case kSpFireSalamander:
    case kSpLarixDecidua:
    case kSpBlackthorn:
    case kSpCommonHazel:
    case kSpSambucus:
    case kSpRedDeer:
    case kSpStagBeetle:
    case kSpWildBoarFemale:
    case kSpIchthyosauraAlpestris:
    case kSpEurasianMagpie:
    case kSpMosquito:
    case kSpFallowDeer:
    case kSpTawnyOwl:
    case kSpHedgehog:
    case kSpRoeDeer:
    case kSpPinusCembra:
    case kSpLeontopodiumNivale:
      return true;
    default:
      return false;
  }
}

inline bool is_mushroom_species(int sp) {
  return sp == kSpChanterelle || sp == kSpFlyAgaric || sp == kSpParasolMushroom ||
         sp == kSpPennyBun || sp == kSpCraterellusCornucopiodes;
}

}  // namespace board_ai::forestshuffle
