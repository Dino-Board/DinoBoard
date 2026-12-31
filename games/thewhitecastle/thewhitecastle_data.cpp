#include "thewhitecastle_data.h"

#include <stdexcept>
#include <string>

namespace board_ai::thewhitecastle {

namespace {

constexpr EffectAtom E(EffectKind k, std::int8_t amt = 1) noexcept {
  return EffectAtom{k, amt};
}

constexpr CardActionBlock Light(EffectAtom a0, EffectAtom a1 = {}) noexcept {
  return CardActionBlock{false, 0, {a0, a1}};
}

constexpr CardActionBlock Dark(ClanKind clan, std::int8_t seal_cost) noexcept {
  EffectKind ek = clan == kClanCourtier
                      ? EffectKind::kCourtier
                      : (clan == kClanGardener ? EffectKind::kGardener : EffectKind::kWarrior);
  return CardActionBlock{true, seal_cost, {EffectAtom{ek, 1}, EffectAtom{}}};
}

constexpr std::array<StartingResourceCardDef, kNumStartingResourceCards> kStartingResourceCards = {{
    // #1: 2 Food, 1 Iron, 2 Coins, 1 Seal + Coin Decree | Back: 1 Pearl
    {1, false, {{E(EffectKind::kFood, 2), E(EffectKind::kIron, 1), E(EffectKind::kCoin, 2), E(EffectKind::kSeal, 1), {}}}, kDecreeCoin, kLanternPearl},
    // #2: 2 AnyResource, 4 Coins, 2 Seals | Back: 1 Pearl
    {2, false, {{E(EffectKind::kAnyResource, 2), E(EffectKind::kCoin, 4), E(EffectKind::kSeal, 2), {}, {}}}, kDecreeNone, kLanternPearl},
    // #3: 2 Iron, 1 Pearl, 5 Coins, 1 Seal | Back: 1 Pearl
    {3, false, {{E(EffectKind::kIron, 2), E(EffectKind::kPearl, 1), E(EffectKind::kCoin, 5), E(EffectKind::kSeal, 1), {}}}, kDecreeNone, kLanternPearl},
    // #4: 2 Pearl, 1 Iron, 4 Coins + Seal Decree | Back: 1 Iron (RESTRICTED REMOVED)
    {4, true, {{E(EffectKind::kPearl, 2), E(EffectKind::kIron, 1), E(EffectKind::kCoin, 4), {}, {}}}, kDecreeSeal, kLanternIron},
    // #5: 3 AnyResource, 4 Coins, 1 Seal | Back: 1 Iron
    {5, false, {{E(EffectKind::kAnyResource, 3), E(EffectKind::kCoin, 4), E(EffectKind::kSeal, 1), {}, {}}}, kDecreeNone, kLanternIron},
    // #6: 1 Food, 2 Iron, 1 Pearl, 3 Coins, 1 Seal | Back: 1 Iron
    {6, false, {{E(EffectKind::kFood, 1), E(EffectKind::kIron, 2), E(EffectKind::kPearl, 1), E(EffectKind::kCoin, 3), E(EffectKind::kSeal, 1)}}, kDecreeNone, kLanternIron},
    // #7: 1 AnyResource, 2 Coins, 2 Seals + VP Decree | Back: 1 Food
    {7, false, {{E(EffectKind::kAnyResource, 1), E(EffectKind::kCoin, 2), E(EffectKind::kSeal, 2), {}, {}}}, kDecreeVp, kLanternFood},
    // #8: 2 Food, 2 Iron, 1 Pearl, 4 Coins, 1 Seal | Back: 1 Food
    {8, false, {{E(EffectKind::kFood, 2), E(EffectKind::kIron, 2), E(EffectKind::kPearl, 1), E(EffectKind::kCoin, 4), E(EffectKind::kSeal, 1)}}, kDecreeNone, kLanternFood},
    // #9: 4 Food, 2 Iron, 3 Coins, 2 Seals | Back: 1 Food
    {9, false, {{E(EffectKind::kFood, 4), E(EffectKind::kIron, 2), E(EffectKind::kCoin, 3), E(EffectKind::kSeal, 2), {}}}, kDecreeNone, kLanternFood},
}};

constexpr std::array<DecreeCardDef, kNumDecreeCards> kDecreeCards = {{
    {kDecreeCoin, kLanternCoin},
    {kDecreeSeal, kLanternSeal},
    {kDecreeVp, kLanternVp},
}};

constexpr std::array<StartingActionCardDef, kNumStartingActionKinds> kStartingActionCards = {{
    {1, 2, kClanCourtier, E(EffectKind::kCourtier, 1), kLanternTime},
    {2, 2, kClanWarrior, E(EffectKind::kWarrior, 1), kLanternTime},
    {3, 2, kClanGardener, E(EffectKind::kGardener, 1), kLanternTime},
}};

constexpr std::array<StewardCardDef, kNumStewardCards> kStewardCards = {{
    // #1 (♦): [Dark] 1 Seal->Courtier | [Light] 1 Seal + 1 VP | [Light] 1 Food + Lantern
    {1, true, kClanCourtier, 0, {{Dark(kClanCourtier, 1), Light(E(EffectKind::kSeal, 1), E(EffectKind::kVp, 1)), Light(E(EffectKind::kFood, 1), E(EffectKind::kLantern, 1))}}, kLanternCoin},
    // #2: [Dark] 1 Seal->Courtier | [Light] 1 Time | [Light] 2 Iron
    {2, false, kClanCourtier, 0, {{Dark(kClanCourtier, 1), Light(E(EffectKind::kTime, 1)), Light(E(EffectKind::kIron, 2))}}, kLanternCoin},
    // #3 (♦): [Dark] 1 Seal->Courtier | [Light] Lantern | [Light] 2 VP
    {3, true, kClanCourtier, 0, {{Dark(kClanCourtier, 1), Light(E(EffectKind::kLantern, 1)), Light(E(EffectKind::kVp, 2))}}, kLanternCoin},
    // #4: [Dark] 1 Seal->Warrior | [Light] 1 Coin + Well | [Light] Lantern
    {4, false, kClanWarrior, 0, {{Dark(kClanWarrior, 1), Light(E(EffectKind::kCoin, 1), E(EffectKind::kWell, 1)), Light(E(EffectKind::kLantern, 1))}}, kLanternCoin},
    // #5: [Dark] 1 Seal->Warrior | [Light] 1 Food + 1 Pearl | [Light] 1 Iron + Lantern
    {5, false, kClanWarrior, 0, {{Dark(kClanWarrior, 1), Light(E(EffectKind::kFood, 1), E(EffectKind::kPearl, 1)), Light(E(EffectKind::kIron, 1), E(EffectKind::kLantern, 1))}}, kLanternCoin},
    // #6 (♦): [Light] 1 Iron + Lantern | [Dark] 1 Seal->Gardener | [Light] 2 AnyResource
    {6, true, kClanGardener, 1, {{Light(E(EffectKind::kIron, 1), E(EffectKind::kLantern, 1)), Dark(kClanGardener, 1), Light(E(EffectKind::kAnyResource, 2))}}, kLanternCoin},
    // #7: [Light] 1 Time | [Dark] 1 Seal->Gardener | [Light] 2 Food
    {7, false, kClanGardener, 1, {{Light(E(EffectKind::kTime, 1)), Dark(kClanGardener, 1), Light(E(EffectKind::kFood, 2))}}, kLanternCoin},
    // #8 (♦): [Light] 1 Coin + Well | [Dark] 1 Seal->Gardener | [Light] 1 Time
    {8, true, kClanGardener, 1, {{Light(E(EffectKind::kCoin, 1), E(EffectKind::kWell, 1)), Dark(kClanGardener, 1), Light(E(EffectKind::kTime, 1))}}, kLanternCoin},
    // #9: [Light] 1 Coin + Well | [Dark] 1 Seal->Courtier | [Light] 2 Food
    {9, false, kClanCourtier, 1, {{Light(E(EffectKind::kCoin, 1), E(EffectKind::kWell, 1)), Dark(kClanCourtier, 1), Light(E(EffectKind::kFood, 2))}}, kLanternCoin},
    // #10: [Light] 1 Seal + 1 AnyResource | [Dark] 1 Seal->Courtier | [Light] 1 Iron + 1 Food
    {10, false, kClanCourtier, 1, {{Light(E(EffectKind::kSeal, 1), E(EffectKind::kAnyResource, 1)), Dark(kClanCourtier, 1), Light(E(EffectKind::kIron, 1), E(EffectKind::kFood, 1))}}, kLanternCoin},
    // #11 (♦): [Light] 2 AnyResource | [Light] 1 Pearl + Lantern | [Dark] 1 Seal->Warrior
    {11, true, kClanWarrior, 2, {{Light(E(EffectKind::kAnyResource, 2)), Light(E(EffectKind::kPearl, 1), E(EffectKind::kLantern, 1)), Dark(kClanWarrior, 1)}}, kLanternCoin},
    // #12: [Light] 2 Pearl | [Light] 1 Seal + 1 VP | [Dark] 1 Seal->Gardener
    {12, false, kClanGardener, 2, {{Light(E(EffectKind::kPearl, 2)), Light(E(EffectKind::kSeal, 1), E(EffectKind::kVp, 1)), Dark(kClanGardener, 1)}}, kLanternCoin},
    // #13: [Light] 2 Iron | [Light] Lantern | [Dark] 1 Seal->Gardener
    {13, false, kClanGardener, 2, {{Light(E(EffectKind::kIron, 2)), Light(E(EffectKind::kLantern, 1)), Dark(kClanGardener, 1)}}, kLanternCoin},
    // #14 (♦): [Light] 2 VP | [Light] 1 Seal + 1 AnyResource | [Dark] 1 Seal->Warrior
    {14, true, kClanWarrior, 2, {{Light(E(EffectKind::kVp, 2)), Light(E(EffectKind::kSeal, 1), E(EffectKind::kAnyResource, 1)), Dark(kClanWarrior, 1)}}, kLanternCoin},
    // #15: [Light] 1 Time | [Light] 2 Pearl | [Dark] 1 Seal->Warrior
    {15, false, kClanWarrior, 2, {{Light(E(EffectKind::kTime, 1)), Light(E(EffectKind::kPearl, 2)), Dark(kClanWarrior, 1)}}, kLanternCoin},
}};

constexpr std::array<DiplomatCardDef, kNumDiplomatCards> kDiplomatCards = {{
    // #1 (♦): [Dark] Courtier ["top"] | [Light] 3 AnyResource ["middle","bottom"]
    {1, true, kClanCourtier, 0, {{0, 1, 1}}, {{Dark(kClanCourtier, 0), Light(E(EffectKind::kAnyResource, 3))}}, kLanternVp},
    // #2: [Dark] Courtier ["top"] | [Light] 2 Time ["middle","bottom"]
    {2, false, kClanCourtier, 0, {{0, 1, 1}}, {{Dark(kClanCourtier, 0), Light(E(EffectKind::kTime, 2))}}, kLanternVp},
    // #3: [Dark] Courtier ["top"] | [Light] 2 VP + Well ["middle","bottom"]
    {3, false, kClanCourtier, 0, {{0, 1, 1}}, {{Dark(kClanCourtier, 0), Light(E(EffectKind::kVp, 2), E(EffectKind::kWell, 1))}}, kLanternVp},
    // #4: [Dark] Courtier ["top"] | [Light] 1 Seal + Lantern ["middle","bottom"]
    {4, false, kClanCourtier, 0, {{0, 1, 1}}, {{Dark(kClanCourtier, 0), Light(E(EffectKind::kSeal, 1), E(EffectKind::kLantern, 1))}}, kLanternVp},
    // #5: [Dark] Warrior ["top"] | [Light] 3 AnyResource ["middle","bottom"]
    {5, false, kClanWarrior, 0, {{0, 1, 1}}, {{Dark(kClanWarrior, 0), Light(E(EffectKind::kAnyResource, 3))}}, kLanternVp},
    // #6: [Dark] Warrior ["top"] | [Light] 2 Time ["middle","bottom"]
    {6, false, kClanWarrior, 0, {{0, 1, 1}}, {{Dark(kClanWarrior, 0), Light(E(EffectKind::kTime, 2))}}, kLanternVp},
    // #7: [Light] 2 Time ["top"] | [Dark] Gardener ["middle","bottom"]
    {7, false, kClanGardener, 1, {{0, 1, 1}}, {{Light(E(EffectKind::kTime, 2)), Dark(kClanGardener, 0)}}, kLanternVp},
    // #8: [Light] 2 VP + Well ["top"] | [Dark] Gardener ["middle","bottom"]
    {8, false, kClanGardener, 1, {{0, 1, 1}}, {{Light(E(EffectKind::kVp, 2), E(EffectKind::kWell, 1)), Dark(kClanGardener, 0)}}, kLanternVp},
    // #9 (♦): [Light] 2 VP + Well ["top","middle"] | [Dark] Warrior ["bottom"]
    {9, true, kClanWarrior, 1, {{0, 0, 1}}, {{Light(E(EffectKind::kVp, 2), E(EffectKind::kWell, 1)), Dark(kClanWarrior, 0)}}, kLanternVp},
    // #10: [Light] 2 Coins + Lantern ["top","middle"] | [Dark] Warrior ["bottom"]
    {10, false, kClanWarrior, 1, {{0, 0, 1}}, {{Light(E(EffectKind::kCoin, 2), E(EffectKind::kLantern, 1)), Dark(kClanWarrior, 0)}}, kLanternVp},
    // #11: [Light] 1 Time + Lantern ["top","middle"] | [Dark] Gardener ["bottom"]
    {11, false, kClanGardener, 1, {{0, 0, 1}}, {{Light(E(EffectKind::kTime, 1), E(EffectKind::kLantern, 1)), Dark(kClanGardener, 0)}}, kLanternVp},
    // #12 (♦): [Light] 3 AnyResource ["top","middle"] | [Dark] Gardener ["bottom"]
    {12, true, kClanGardener, 1, {{0, 0, 1}}, {{Light(E(EffectKind::kAnyResource, 3)), Dark(kClanGardener, 0)}}, kLanternVp},
}};

constexpr std::array<DaimyoCardDef, kNumDaimyoCards> kDaimyoCards = {{
    {1, {{E(EffectKind::kLantern, 1), E(EffectKind::kIron, 2), E(EffectKind::kSeal, 2)}}},
    {2, {{E(EffectKind::kLantern, 1), E(EffectKind::kFood, 2), E(EffectKind::kVp, 2)}}},
    {3, {{E(EffectKind::kWell, 1), E(EffectKind::kFood, 2), E(EffectKind::kTime, 2)}}},
    {4, {{E(EffectKind::kWell, 1), E(EffectKind::kVp, 2), E(EffectKind::kSeal, 2)}}},
    {5, {{E(EffectKind::kAnyLightBlock, 1), E(EffectKind::kPearl, 2), E(EffectKind::kVp, 2)}}},
    {6, {{E(EffectKind::kAnyLightBlock, 1), E(EffectKind::kTime, 2), E(EffectKind::kSeal, 2)}}},
    {7, {{E(EffectKind::kLantern, 1), E(EffectKind::kTime, 2), E(EffectKind::kCoin, 3)}}},
    {8, {{E(EffectKind::kAnyLightBlock, 1), E(EffectKind::kIron, 2), E(EffectKind::kCoin, 3)}}},
    {9, {{E(EffectKind::kWell, 1), E(EffectKind::kPearl, 2), E(EffectKind::kCoin, 3)}}},
}};

constexpr std::array<GardenCardDef, kNumGardenCards> kGardenCards = {{
    // Plant Gardens (#1..#5)
    {1, GardenKind::kPlant, 5, 9, 4, E(EffectKind::kCastleDieTileAny, 1)},
    {2, GardenKind::kPlant, 4, 7, 3, E(EffectKind::kGardener, 1)},
    {3, GardenKind::kPlant, 4, 7, 3, E(EffectKind::kCourtier, 1)},
    {4, GardenKind::kPlant, 4, 7, 3, E(EffectKind::kWarrior, 1)},
    {5, GardenKind::kPlant, 3, 5, 4, E(EffectKind::kPersonalDomain, 1)},
    // Rock Gardens (#6..#10)
    {6, GardenKind::kRock, 1, 1, 0, E(EffectKind::kAnyResource, 2)},
    {7, GardenKind::kRock, 1, 1, 0, E(EffectKind::kCoin, 3)},
    {8, GardenKind::kRock, 2, 3, 0, E(EffectKind::kSeal, 2)},
    {9, GardenKind::kRock, 2, 3, 0, E(EffectKind::kAnyLightBlock, 1)},
    {10, GardenKind::kRock, 3, 5, 0, E(EffectKind::kWell, 1)},
}};

constexpr std::array<YardTileDef, kNumYardTiles> kYardTiles = {{
    {1, E(EffectKind::kCourtier, 1), E(EffectKind::kPearl, 3)},
    {2, E(EffectKind::kWarrior, 1), E(EffectKind::kTime, 2)},
    {3, E(EffectKind::kGardener, 1), E(EffectKind::kFood, 3)},
    {4, E(EffectKind::kCastleDieTileRed, 1), E(EffectKind::kWell, 1)},
    {5, E(EffectKind::kCastleDieTileWhite, 1), E(EffectKind::kSeal, 2)},
    {6, E(EffectKind::kCastleDieTileBlack, 1), E(EffectKind::kCoin, 5)},
    {7, E(EffectKind::kCastleDieTileAny, 1), E(EffectKind::kAnyLightBlock, 1)},
    {8, E(EffectKind::kPersonalDomain, 1), E(EffectKind::kVp, 2)},
}};

constexpr std::array<TrainingYardDef, kNumTrainingYards> kTrainingYards = {{
    {0, 1, 5, 2, 2, {0, 1}, {TileSide::kFront, TileSide::kBack}},   // BGA Yard 1: 5 iron, 2x, Blue(slot0)+Yellow(slot1)
    {1, 2, 3, 1, 1, {2, -1}, {TileSide::kFront, TileSide::kFront}}, // BGA Yard 2: 3 iron, 1x, Blue(slot2)
    {2, 3, 1, 1, 1, {3, -1}, {TileSide::kBack, TileSide::kBack}},   // BGA Yard 3: 1 iron, 1x, Yellow(slot3)
}};

constexpr std::array<DieTileDef, kNumDieTiles> kDieTiles = {{
    // Red (1..5)
    {1, kColorRed, E(EffectKind::kCoin, 1)},
    {2, kColorRed, E(EffectKind::kAnyResource, 1)},
    {3, kColorRed, E(EffectKind::kFood, 1)},
    {4, kColorRed, E(EffectKind::kPearl, 1)},
    {5, kColorRed, E(EffectKind::kIron, 1)},
    // Black (6..10)
    {6, kColorBlack, E(EffectKind::kCoin, 1)},
    {7, kColorBlack, E(EffectKind::kAnyResource, 1)},
    {8, kColorBlack, E(EffectKind::kFood, 1)},
    {9, kColorBlack, E(EffectKind::kPearl, 1)},
    {10, kColorBlack, E(EffectKind::kIron, 1)},
    // White (11..15)
    {11, kColorWhite, E(EffectKind::kCoin, 1)},
    {12, kColorWhite, E(EffectKind::kAnyResource, 1)},
    {13, kColorWhite, E(EffectKind::kFood, 1)},
    {14, kColorWhite, E(EffectKind::kPearl, 1)},
    {15, kColorWhite, E(EffectKind::kIron, 1)},
}};

constexpr std::array<DieTileSlotDef, kNumDieTiles> kDieTileSlots = {{
    // 1F diamond top slots (-3, -2, -1) -> card row 0
    {0, -3, kRoomSteward0, 0, true, false},
    {1, -2, kRoomSteward1, 0, true, false},
    {2, -1, kRoomSteward2, 0, true, false},
    // BGA slots 1..2: 2F top row -> block 0
    {3, 1, kRoomDiplomat0, 0, false, false},
    {4, 2, kRoomDiplomat1, 0, false, false},
    // BGA slots 3..5: 1F middle row -> row 1
    {5, 3, kRoomSteward0, 1, false, false},
    {6, 4, kRoomSteward1, 1, false, false},
    {7, 5, kRoomSteward2, 1, false, false},
    // BGA slots 6..7: 2F bottom row -> block 1
    {8, 6, kRoomDiplomat0, 1, false, false},
    {9, 7, kRoomDiplomat1, 1, false, false},
    // BGA slots 8..10: 1F bottom row -> row 2
    {10, 8, kRoomSteward0, 2, false, false},
    {11, 9, kRoomSteward1, 2, false, false},
    {12, 10, kRoomSteward2, 2, false, false},
    // BGA slots 11..12: Well back-up reward tiles
    {13, 11, kRoomGate, -1, false, true},
    {14, 12, kRoomGate, -1, false, true},
}};

constexpr std::array<PassageSpaceDef, kMaxPassagePos + 1> kPassageTrack = {{
    {0, 0, 0, 0},
    {1, 1, 0, 0},   {2, 1, 0, 0},   {3, 1, 0, 0},   {4, 1, 0, 0},   {5, 1, 0, 0},
    {6, 2, 1, 3},   {7, 2, 0, 3},   {8, 2, 0, 3},   {9, 2, 0, 3},   {10, 2, 0, 3},
    {11, 3, 2, 6},  {12, 3, 0, 6},  {13, 3, 0, 6},  {14, 3, 0, 6},
    {15, 4, 3, 10}, {16, 4, 0, 11}, {17, 4, 0, 12}, {18, 4, 0, 13}, {19, 4, 0, 14}, {20, 4, 0, 15},
}};

constexpr std::array<PersonalDomainRowDef, kNumColors> kPersonalDomainRows = {{
    // Row 0: Red / Courtiers
    {0, kColorRed, 6, kClanCourtier, E(EffectKind::kFood, 1),
     {{E(EffectKind::kFood, 1), E(EffectKind::kFood, 1), E(EffectKind::kCoin, 2), E(EffectKind::kFood, 1), E(EffectKind::kSeal, 1)}}},
    // Row 1: Black / Gardeners
    {1, kColorBlack, 6, kClanGardener, E(EffectKind::kIron, 1),
     {{E(EffectKind::kIron, 1), E(EffectKind::kIron, 1), E(EffectKind::kLantern, 1), E(EffectKind::kIron, 1), E(EffectKind::kCoin, 2)}}},
    // Row 2: White / Warriors
    {2, kColorWhite, 6, kClanWarrior, E(EffectKind::kPearl, 1),
     {{E(EffectKind::kPearl, 1), E(EffectKind::kPearl, 1), E(EffectKind::kSeal, 1), E(EffectKind::kPearl, 1), E(EffectKind::kLantern, 1)}}},
}};

constexpr std::array<CourtierMoveDef, kNumCourtierMoves> kCourtierMoves = {{
    {82, static_cast<CastleRoomId>(-1), kRoomGate, 0, 2, 0},
    {83, kRoomGate, kRoomSteward0, 1, 0, 2},
    {84, kRoomGate, kRoomSteward1, 1, 0, 2},
    {85, kRoomGate, kRoomSteward2, 1, 0, 2},
    {86, kRoomGate, kRoomDiplomat0, 2, 0, 5},
    {87, kRoomGate, kRoomDiplomat1, 2, 0, 5},
    {88, kRoomSteward0, kRoomDiplomat0, 1, 0, 2},
    {89, kRoomSteward0, kRoomDiplomat1, 1, 0, 2},
    {90, kRoomSteward0, kRoomDaimyo, 2, 0, 5},
    {91, kRoomSteward1, kRoomDiplomat0, 1, 0, 2},
    {92, kRoomSteward1, kRoomDiplomat1, 1, 0, 2},
    {93, kRoomSteward1, kRoomDaimyo, 2, 0, 5},
    {94, kRoomSteward2, kRoomDiplomat0, 1, 0, 2},
    {95, kRoomSteward2, kRoomDiplomat1, 1, 0, 2},
    {96, kRoomSteward2, kRoomDaimyo, 2, 0, 5},
    {97, kRoomDiplomat0, kRoomDaimyo, 1, 0, 2},
    {98, kRoomDiplomat1, kRoomDaimyo, 1, 0, 2},
}};

template <typename Arr>
const auto& at_1based(const Arr& arr, int id_1based, const char* name) {
  if (id_1based < 1 || id_1based > static_cast<int>(arr.size())) {
    throw std::out_of_range(std::string(name) + " id out of range: " + std::to_string(id_1based));
  }
  return arr[static_cast<std::size_t>(id_1based - 1)];
}

}  // namespace

const std::array<StartingResourceCardDef, kNumStartingResourceCards>& starting_resource_cards() noexcept { return kStartingResourceCards; }
const StartingResourceCardDef& starting_resource_card(int id_1based) { return at_1based(kStartingResourceCards, id_1based, "starting_resource_card"); }
const std::array<DecreeCardDef, kNumDecreeCards>& decree_cards() noexcept { return kDecreeCards; }
const DecreeCardDef& decree_card(int id_1based) { return at_1based(kDecreeCards, id_1based, "decree_card"); }
const std::array<StartingActionCardDef, kNumStartingActionKinds>& starting_action_cards() noexcept { return kStartingActionCards; }
const StartingActionCardDef& starting_action_card(int id_1based) { return at_1based(kStartingActionCards, id_1based, "starting_action_card"); }
const std::array<StewardCardDef, kNumStewardCards>& steward_cards() noexcept { return kStewardCards; }
const StewardCardDef& steward_card(int id_1based) { return at_1based(kStewardCards, id_1based, "steward_card"); }
const std::array<DiplomatCardDef, kNumDiplomatCards>& diplomat_cards() noexcept { return kDiplomatCards; }
const DiplomatCardDef& diplomat_card(int id_1based) { return at_1based(kDiplomatCards, id_1based, "diplomat_card"); }
const std::array<DaimyoCardDef, kNumDaimyoCards>& daimyo_cards() noexcept { return kDaimyoCards; }
const DaimyoCardDef& daimyo_card(int id_1based) { return at_1based(kDaimyoCards, id_1based, "daimyo_card"); }
const std::array<GardenCardDef, kNumGardenCards>& garden_cards() noexcept { return kGardenCards; }
const GardenCardDef& garden_card(int id_1based) { return at_1based(kGardenCards, id_1based, "garden_card"); }
const std::array<YardTileDef, kNumYardTiles>& yard_tiles() noexcept { return kYardTiles; }
const YardTileDef& yard_tile(int id_1based) { return at_1based(kYardTiles, id_1based, "yard_tile"); }
const std::array<TrainingYardDef, kNumTrainingYards>& training_yards() noexcept { return kTrainingYards; }
const std::array<DieTileDef, kNumDieTiles>& die_tiles() noexcept { return kDieTiles; }
const DieTileDef& die_tile(int id_1based) { return at_1based(kDieTiles, id_1based, "die_tile"); }
int find_die_tile_id(DieColor front_color, EffectKind back_reward) noexcept {
  for (const auto& dt : kDieTiles) {
    if (dt.front_color == front_color && dt.back_reward.kind == back_reward) return dt.id;
  }
  return -1;
}
const std::array<DieTileSlotDef, kNumDieTiles>& die_tile_slots() noexcept { return kDieTileSlots; }
const std::array<PassageSpaceDef, kMaxPassagePos + 1>& passage_track() noexcept { return kPassageTrack; }
const std::array<PersonalDomainRowDef, kNumColors>& personal_domain_rows() noexcept { return kPersonalDomainRows; }
const std::array<CourtierMoveDef, kNumCourtierMoves>& courtier_moves() noexcept { return kCourtierMoves; }

int card_to_belief_class(ActionCardKind kind, int card_id) noexcept {
  switch (kind) {
    case ActionCardKind::kSteward:
      return (card_id >= 1 && card_id <= 15) ? (card_id - 1) : -1;
    case ActionCardKind::kDiplomat:
      return (card_id >= 1 && card_id <= 12) ? (15 + card_id - 1) : -1;
    case ActionCardKind::kStartingResource:
      if (card_id >= 1 && card_id <= 3) return 27 + (card_id - 1);
      if (card_id >= 5 && card_id <= 6) return 30 + (card_id - 5);
      if (card_id >= 7 && card_id <= 9) return 32 + (card_id - 7);
      return -1;  // #4 is removed in Restricted
    case ActionCardKind::kStartingAction:
      return (card_id >= 1 && card_id <= 3) ? (35 + card_id - 1) : -1;
    default:
      return -1;
  }
}

void belief_class_to_card(int cls, ActionCardKind& out_kind, int& out_card_id) noexcept {
  if (cls >= 0 && cls < 15) {
    out_kind = ActionCardKind::kSteward;
    out_card_id = cls + 1;
  } else if (cls >= 15 && cls < 27) {
    out_kind = ActionCardKind::kDiplomat;
    out_card_id = cls - 15 + 1;
  } else if (cls >= 27 && cls < 30) {
    out_kind = ActionCardKind::kStartingResource;
    out_card_id = cls - 27 + 1;
  } else if (cls >= 30 && cls < 32) {
    out_kind = ActionCardKind::kStartingResource;
    out_card_id = cls - 30 + 5;
  } else if (cls >= 32 && cls < 35) {
    out_kind = ActionCardKind::kStartingResource;
    out_card_id = cls - 32 + 7;
  } else if (cls >= 35 && cls < 38) {
    out_kind = ActionCardKind::kStartingAction;
    out_card_id = cls - 35 + 1;
  } else {
    out_kind = ActionCardKind::kNone;
    out_card_id = 0;
  }
}

BeliefCardGroup belief_class_group(int cls) noexcept {
  if (cls < 15) return kBeliefGroupStewardCoin;
  if (cls < 27) return kBeliefGroupDiplomatVp;
  if (cls < 30) return kBeliefGroupStartResPearl;
  if (cls < 32) return kBeliefGroupStartResIron;
  if (cls < 35) return kBeliefGroupStartResFood;
  return kBeliefGroupStartActTime;
}

LanternRewardIdx belief_group_lantern_reward(BeliefCardGroup grp) noexcept {
  switch (grp) {
    case kBeliefGroupStewardCoin:   return kLanternCoin;
    case kBeliefGroupDiplomatVp:    return kLanternVp;
    case kBeliefGroupStartResPearl: return kLanternPearl;
    case kBeliefGroupStartResIron:  return kLanternIron;
    case kBeliefGroupStartResFood:  return kLanternFood;
    case kBeliefGroupStartActTime:  return kLanternTime;
  }
  return kLanternCoin;
}

int belief_class_pool_copies(int cls, int num_players) noexcept {
  if (cls < 0 || cls >= kNumBeliefCardClasses) return 0;
  if (cls < 15) {
    return (num_players == 2 && kStewardCards[static_cast<std::size_t>(cls)].remove_in_2p) ? 0 : 1;
  }
  if (cls < 27) {
    return (num_players == 2 && kDiplomatCards[static_cast<std::size_t>(cls - 15)].remove_in_2p) ? 0 : 1;
  }
  if (cls < 35) return 1;
  return 2;  // Starting Action cards #1..#3 each have 2 physical copies
}

void decode_any_light_block_slot(int choice_idx_0_to_7,
                                 const std::array<std::int8_t, 3>& steward_room_cards,
                                 const std::array<std::int8_t, 2>& diplomat_room_cards,
                                 CastleRoomId& out_room,
                                 int& out_block_idx) noexcept {
  if (choice_idx_0_to_7 >= 0 && choice_idx_0_to_7 < 6) {
    const int s_idx = choice_idx_0_to_7 / 2;
    const int light_ord = choice_idx_0_to_7 % 2;
    out_room = static_cast<CastleRoomId>(kRoomSteward0 + s_idx);
    const int cid = steward_room_cards[static_cast<std::size_t>(s_idx)];
    int seen = 0;
    out_block_idx = light_ord;
    if (cid >= 1 && cid <= kNumStewardCards) {
      const auto& def = kStewardCards[static_cast<std::size_t>(cid - 1)];
      for (int r = 0; r < 3; ++r) {
        if (!def.rows[static_cast<std::size_t>(r)].is_dark) {
          if (seen == light_ord) {
            out_block_idx = r;
            return;
          }
          ++seen;
        }
      }
    }
    return;
  }
  if (choice_idx_0_to_7 >= 6 && choice_idx_0_to_7 < 8) {
    const int d_idx = choice_idx_0_to_7 - 6;
    out_room = static_cast<CastleRoomId>(kRoomDiplomat0 + d_idx);
    const int cid = diplomat_room_cards[static_cast<std::size_t>(d_idx)];
    out_block_idx = (cid >= 1 && cid <= kNumDiplomatCards &&
                     kDiplomatCards[static_cast<std::size_t>(cid - 1)].dark_row == 0)
                        ? 1
                        : 0;
    return;
  }
  out_room = kRoomGate;
  out_block_idx = -1;
}

}  // namespace board_ai::thewhitecastle
