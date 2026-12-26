#include "games/arnak/arnak_data.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <string_view>

namespace board_ai::arnak {

namespace {

const std::array<CardDesignSpec, kNumCardDesigns> kCardDesigns = {{
    {0, CardKind::kBasic, 0, 0, {0, 1, 0, 0}, true, false, false, false, "Funding (Car)"},
    {1, CardKind::kBasic, 0, 0, {0, 0, 1, 0}, true, false, false, false, "Funding (Boat)"},
    {2, CardKind::kBasic, 0, 0, {0, 1, 0, 0}, true, false, false, false, "Exploration (Car)"},
    {3, CardKind::kBasic, 0, 0, {0, 0, 1, 0}, true, false, false, false, "Exploration (Boat)"},
    {4, CardKind::kFear, 0, -1, {1, 0, 0, 0}, false, false, false, false, "Fear"},
    {5, CardKind::kItem, 1, 1, {0, 1, 0, 0}, false, true, false, false, "Pickaxe"},
    {6, CardKind::kItem, 2, 2, {0, 1, 0, 0}, false, true, false, false, "Bow and Arrows"},
    {7, CardKind::kItem, 1, 1, {0, 0, 1, 0}, true, false, false, false, "Hat"},
    {8, CardKind::kItem, 1, 1, {0, 1, 0, 0}, false, true, false, false, "Trowel"},
    {9, CardKind::kItem, 1, 1, {0, 0, 2, 0}, true, false, false, false, "Gold Pan"},
    {10, CardKind::kItem, 1, 1, {0, 2, 0, 0}, false, true, false, false, "Sturdy Boots"},
    {11, CardKind::kItem, 3, 3, {0, 1, 0, 0}, false, true, false, false, "Brush"},
    {12, CardKind::kItem, 3, 1, {0, 1, 0, 0}, false, true, false, false, "Dog"},
    {13, CardKind::kItem, 2, 2, {0, 0, 1, 0}, false, true, false, false, "Fishing Rod"},
    {14, CardKind::kItem, 3, 2, {0, 0, 2, 0}, true, false, true, false, "Chronometer"},
    {15, CardKind::kItem, 4, 3, {0, 0, 0, 2}, false, true, false, false, "Aeroplane"},
    {16, CardKind::kItem, 3, 1, {0, 0, 1, 0}, false, true, false, false, "Theodolite"},
    {17, CardKind::kItem, 2, 1, {0, 0, 1, 0}, true, false, false, false, "Carrier Pigeon"},
    {18, CardKind::kItem, 2, 2, {0, 0, 1, 0}, false, true, false, false, "Torch"},
    {19, CardKind::kItem, 2, 2, {0, 0, 1, 0}, false, true, false, false, "Axe"},
    {20, CardKind::kItem, 2, 2, {0, 0, 1, 0}, false, true, false, false, "Parrot"},
    {21, CardKind::kItem, 1, 1, {0, 0, 1, 0}, true, false, true, false, "Watch"},
    {22, CardKind::kItem, 4, 1, {0, 2, 0, 0}, false, true, false, false, "Horse"},
    {23, CardKind::kItem, 4, 1, {0, 0, 1, 0}, false, true, false, false, "Precision Compass"},
    {24, CardKind::kItem, 4, 2, {0, 1, 0, 0}, false, true, false, false, "Tent"},
    {25, CardKind::kItem, 2, 1, {0, 0, 1, 0}, false, true, false, false, "Rope"},
    {26, CardKind::kItem, 3, 3, {0, 2, 0, 0}, true, false, false, false, "Automobile"},
    {27, CardKind::kItem, 3, 3, {0, 0, 2, 0}, true, false, false, false, "Steam Boat"},
    {28, CardKind::kItem, 4, 1, {0, 1, 0, 0}, false, true, false, false, "Machete"},
    {29, CardKind::kItem, 4, 1, {0, 0, 1, 0}, false, true, false, false, "Binoculars"},
    {30, CardKind::kItem, 1, 1, {0, 0, 1, 0}, false, true, false, true, "Rough Map"},
    {31, CardKind::kItem, 4, 1, {0, 2, 0, 0}, false, true, false, false, "Pack Donkey"},
    {32, CardKind::kItem, 3, 1, {0, 2, 0, 0}, false, true, false, false, "Ostrich"},
    {33, CardKind::kItem, 3, 1, {0, 0, 2, 0}, false, true, false, false, "Sea Turtle"},
    {34, CardKind::kItem, 3, 2, {0, 1, 0, 0}, false, true, false, false, "Lantern"},
    {35, CardKind::kItem, 3, 1, {0, 1, 0, 0}, false, true, false, false, "Large Backpack"},
    {36, CardKind::kItem, 3, 1, {0, 1, 1, 0}, false, true, false, false, "Army Knife"},
    {37, CardKind::kItem, 4, 1, {0, 0, 2, 0}, false, true, false, false, "Revolver"},
    {38, CardKind::kItem, 2, 2, {0, 1, 0, 0}, false, true, false, false, "Grappling Hook"},
    {39, CardKind::kItem, 2, 1, {0, 0, 0, 1}, false, true, false, true, "Airdrop"},
    {40, CardKind::kItem, 2, 1, {0, 0, 1, 0}, false, true, false, true, "Flask"},
    {41, CardKind::kItem, 2, 1, {0, 0, 0, 1}, false, true, false, true, "Hot Air Balloon"},
    {42, CardKind::kItem, 2, 1, {0, 1, 0, 0}, false, true, false, true, "Whip"},
    {43, CardKind::kItem, 2, 1, {0, 1, 0, 0}, false, true, false, true, "Bear Trap"},
    {44, CardKind::kItem, 3, 1, {0, 1, 1, 0}, false, true, false, true, "Journal"},
    {45, CardKind::kArtifact, 4, 1, {0, 0, 0, 1}, false, true, false, false, "Guiding Skull"},
    {46, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Guardian's Crown"},
    {47, CardKind::kArtifact, 4, 2, {0, 0, 0, 2}, false, true, false, false, "Guardian's Ocarina"},
    {48, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Star Charts"},
    {49, CardKind::kArtifact, 4, 1, {0, 0, 0, 1}, false, true, false, false, "War Club"},
    {50, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Guiding Stone"},
    {51, CardKind::kArtifact, 4, 1, {0, 0, 0, 1}, false, true, false, false, "Hunting Arrows"},
    {52, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Idol of Ara-Anu"},
    {53, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Passage Shell"},
    {54, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Tigerclaw Hairpin"},
    {55, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Ritual Dagger"},
    {56, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Trader's Scales"},
    {57, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Ancient Wine"},
    {58, CardKind::kArtifact, 3, 2, {0, 0, 0, 1}, false, true, false, false, "Coconut Flask"},
    {59, CardKind::kArtifact, 4, 1, {0, 0, 0, 1}, false, true, false, false, "Sacred Drum"},
    {60, CardKind::kArtifact, 4, 1, {0, 0, 0, 1}, false, true, false, false, "Runes of the Dead"},
    {61, CardKind::kArtifact, 4, 1, {0, 0, 0, 1}, false, true, false, false, "Pathfinder's Staff"},
    {62, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Monkey Medallion"},
    {63, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Ornate Hammer"},
    {64, CardKind::kArtifact, 2, 1, {0, 0, 0, 1}, false, true, false, false, "Inscribed Blade"},
    {65, CardKind::kArtifact, 2, 1, {0, 0, 0, 1}, false, true, true, false, "Sundial"},
    {66, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Mortar"},
    {67, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Cleansing Cauldron"},
    {68, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Trader's Coins"},
    {69, CardKind::kArtifact, 3, 2, {0, 0, 0, 1}, false, true, false, false, "Stone Key"},
    {70, CardKind::kArtifact, 2, 1, {0, 0, 0, 1}, false, true, false, false, "Decorated Horn"},
    {71, CardKind::kArtifact, 2, 1, {0, 0, 0, 1}, false, true, false, false, "Serpent Idol"},
    {72, CardKind::kArtifact, 4, 3, {0, 0, 0, 1}, false, true, false, false, "Treasure Chest"},
    {73, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "War Mask"},
    {74, CardKind::kArtifact, 3, 1, {0, 0, 0, 1}, false, true, false, false, "Pathfinder's Sandals"},
    {75, CardKind::kArtifact, 3, 2, {0, 0, 0, 1}, false, true, false, false, "Ceremonial Rattle"},
    {76, CardKind::kArtifact, 3, 2, {0, 0, 0, 1}, false, true, false, false, "Serpent's Gold"},
    {77, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Crystal Earring"},
    {78, CardKind::kArtifact, 4, 2, {0, 0, 0, 1}, false, true, false, false, "Obsidian Earring"},
    {79, CardKind::kArtifact, 2, 1, {0, 0, 0, 1}, false, true, false, false, "Stone Jar"},
}};

const std::array<GuardianSpec, kNumGuardians> kGuardians = {{
    {0, {0, 0, 3, 0, 0}, {0, 0, 0, 0}, false, GuardianBoon::kTravelPlane, "Guardian 1 (Owl)"},
    {1, {0, 0, 0, 1, 0}, {0, 0, 0, 1}, false, GuardianBoon::kFreeExile, "Guardian 2 (Griffin)"},
    {2, {0, 1, 0, 1, 0}, {0, 0, 0, 0}, true, GuardianBoon::kFreeDraw, "Guardian 3 (Scorpion)"},
    {3, {1, 1, 0, 1, 0}, {0, 0, 0, 0}, false, GuardianBoon::kTravelBoat, "Guardian 4 (Winged Serpent)"},
    {4, {0, 0, 0, 1, 0}, {0, 0, 1, 0}, false, GuardianBoon::kTravelCar, "Guardian 5 (Horned Beast)"},
    {5, {4, 0, 0, 0, 0}, {0, 0, 0, 0}, false, GuardianBoon::kFreeUpgrade, "Guardian 6 (Baboon)"},
    {6, {0, 0, 0, 1, 0}, {0, 1, 0, 0}, false, GuardianBoon::kTravelBoat, "Guardian 7 (Giant Toad)"},
    {7, {0, 1, 0, 0, 0}, {2, 0, 0, 0}, false, GuardianBoon::kFreeExile, "Guardian 8 (Giant Ant)"},
    {8, {0, 0, 0, 0, 1}, {1, 0, 0, 0}, false, GuardianBoon::kTravelPlane, "Guardian 9 (Red Bird)"},
    {9, {0, 0, 0, 1, 0}, {0, 0, 0, 1}, false, GuardianBoon::kFreeExile, "Guardian 10 (Giant Bat)"},
    {10, {0, 2, 0, 1, 0}, {0, 0, 0, 0}, false, GuardianBoon::kTravelBoat, "Guardian 11 (Red Jaguar)"},
    {11, {1, 0, 0, 1, 0}, {0, 0, 0, 0}, true, GuardianBoon::kFreeExile, "Guardian 12 (Giant Spider)"},
    {12, {1, 0, 0, 1, 0}, {1, 0, 0, 0}, false, GuardianBoon::kTravelCar, "Guardian 13 (Boar)"},
    {13, {2, 0, 0, 1, 0}, {0, 0, 0, 0}, false, GuardianBoon::kTravelCar, "Guardian 14 (Giant Beetle)"},
    {14, {0, 0, 1, 1, 0}, {1, 0, 0, 0}, false, GuardianBoon::kFreeExile, "Guardian 15 (Spined Lizard)"},
}};

const std::array<AssistantSpec, kNumAssistants> kAssistants = {{
    {0, false, {AssistantEffect::kUpgradeResource, {0, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, {AssistantEffect::kUpgradeResource, {0, 1, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 1 (Parrot Handler)"},
    {1, false, {AssistantEffect::kGainResources, {0, 1, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, {AssistantEffect::kGainResources, {0, 2, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 2 (Explorer)"},
    {2, false, {AssistantEffect::kGainResources, {2, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, {AssistantEffect::kGainResources, {3, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 3 (Prospector)"},
    {3, false, {AssistantEffect::kGainResources, {0, 0, 1, 0, 0}, {0, 0, 0, 0}, 0, 0}, {AssistantEffect::kGainResources, {1, 0, 1, 0, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 4 (Scholar)"},
    {4, false, {AssistantEffect::kBootToArrowhead, {0, 0, 0, 1, 0}, {1, 0, 0, 0}, 0, 0}, {AssistantEffect::kGainResources, {0, 0, 0, 1, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 5 (Archaeologist)"},
    {5, false, {AssistantEffect::kGainResources, {0, 0, 0, 1, 0}, {0, 0, 0, 0}, 1, 0}, {AssistantEffect::kCoinToArrowOrJewel, {0, 0, 0, 1, 1}, {0, 0, 0, 0}, 1, 0}, "Assistant 6 (Merchant)"},
    {6, false, {AssistantEffect::kExileCard, {0, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, {AssistantEffect::kExileCard, {0, 1, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 7 (Dog Handler)"},
    {7, false, {AssistantEffect::kLootOrDraw, {0, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, {AssistantEffect::kLootOrDraw, {0, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 0}, "Assistant 8 (Quartermaster)"},
    {8, false, {AssistantEffect::kResOrTravel, {1, 0, 0, 0, 0}, {0, 0, 0, 1}, 0, 0}, {AssistantEffect::kResOrTravel, {2, 0, 0, 0, 0}, {0, 0, 0, 2}, 0, 0}, "Assistant 9 (Pilot)"},
    {9, false, {AssistantEffect::kResOrTravel, {0, 1, 0, 0, 0}, {0, 1, 0, 0}, 0, 0}, {AssistantEffect::kResOrTravel, {1, 1, 0, 0, 0}, {0, 2, 0, 0}, 0, 0}, "Assistant 10 (Driver)"},
    {10, false, {AssistantEffect::kResOrTravel, {0, 1, 0, 0, 0}, {0, 0, 1, 0}, 0, 0}, {AssistantEffect::kResOrTravel, {1, 1, 0, 0, 0}, {0, 0, 2, 0}, 0, 0}, "Assistant 11 (Sea Captain)"},
    {11, true, {AssistantEffect::kBuyDiscount, {0, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 1}, {AssistantEffect::kBuyDiscount, {0, 0, 0, 0, 0}, {0, 0, 0, 0}, 0, 2}, "Assistant 12 (Outfitter)"},
}};

const std::array<SiteTileSpec, kNumCampsites> kCampsites = {{
    {0, 0, {2, 0, 0, 0, 0}, 0, 0, false, false},
    {1, 0, {0, 2, 0, 0, 0}, 0, 0, false, false},
    {2, 0, {0, 0, 2, 0, 0}, 0, 0, false, false},
    {3, 0, {0, 0, 0, 1, 0}, 0, 0, false, false},
    {4, 0, {0, 0, 0, 0, 1}, 0, 0, true, false},
}};

const std::array<SiteTileSpec, kNumL1SiteTiles> kL1SiteTiles = {{
    {0, 1, {0, 0, 1, 1, 0}, 0, 0, false, false},
    {1, 1, {0, 0, 0, 1, 0}, 1, 0, false, false},
    {2, 1, {0, 0, 1, 0, 1}, 0, 1, false, false},
    {3, 1, {0, 1, 0, 0, 1}, 0, 1, false, false},
    {4, 1, {0, 0, 0, 0, 1}, 0, 0, false, false},
    {5, 1, {0, 2, 0, 0, 0}, 0, 0, false, true},
    {6, 1, {1, 0, 2, 0, 0}, 0, 0, false, false},
    {7, 1, {0, 1, 0, 1, 0}, 0, 0, false, false},
    {8, 1, {1, 0, 1, 0, 0}, 1, 0, false, false},
    {9, 1, {1, 0, 0, 1, 0}, 0, 0, false, false},
}};

const std::array<SiteTileSpec, kNumL2SiteTiles> kL2SiteTiles = {{
    {0, 2, {1, 1, 1, 1, 0}, 0, 0, false, false},
    {1, 2, {0, 0, 0, 1, 1}, 0, 0, false, false},
    {2, 2, {0, 0, 1, 0, 1}, 1, 0, false, false},
    {3, 2, {0, 2, 0, 0, 1}, 0, 0, false, false},
    {4, 2, {0, 0, 2, 0, 1}, 0, 0, false, false},
    {5, 2, {0, 0, 2, 2, 0}, 0, 1, false, false},
}};

const std::array<BoardSiteSlotSpec, kNumBoardSites> kBoardSiteSlots = {{
    {0, 0, 0, 0, {{{1, 0, 0, 0}, {1, 0, 0, 0}}}, {0, 0}, {0, 0}},
    {1, 0, 0, 0, {{{1, 0, 0, 0}, {1, 0, 0, 0}}}, {2, 2}, {0, 0}},
    {2, 0, 0, 0, {{{1, 0, 0, 0}, {1, 0, 0, 0}}}, {4, 4}, {0, 0}},
    {3, 0, 0, 0, {{{1, 0, 0, 0}, {1, 0, 0, 0}}}, {6, 6}, {0, 0}},
    {4, 0, 0, 0, {{{1, 0, 0, 0}, {1, 0, 0, 0}}}, {8, 8}, {0, 0}},
    {5, 1, 3, 1, {{{0, 1, 0, 0}, {0, 1, 0, 0}}}, {1, 1}, {1, 1}},
    {6, 1, 3, 1, {{{0, 1, 0, 0}, {0, 1, 0, 0}}}, {3, 3}, {1, 1}},
    {7, 1, 3, 1, {{{0, 0, 1, 0}, {0, 0, 1, 0}}}, {5, 5}, {1, 1}},
    {8, 1, 3, 1, {{{0, 0, 1, 0}, {0, 0, 1, 0}}}, {7, 7}, {1, 1}},
    {9, 1, 3, 1, {{{0, 1, 0, 0}, {0, 1, 0, 0}}}, {1, 1}, {2, 2}},
    {10, 1, 3, 1, {{{0, 1, 0, 0}, {2, 0, 0, 0}}}, {3, 3}, {2, 2}},
    {11, 1, 3, 1, {{{0, 0, 1, 0}, {0, 0, 0, 1}}}, {5, 5}, {2, 2}},
    {12, 1, 3, 1, {{{0, 0, 1, 0}, {0, 0, 1, 0}}}, {7, 7}, {2, 2}},
    {13, 2, 6, 2, {{{0, 2, 0, 0}, {0, 2, 0, 0}}}, {1, 1}, {3, 3}},
    {14, 2, 6, 2, {{{0, 2, 0, 0}, {1, 0, 0, 1}}}, {3, 3}, {3, 3}},
    {15, 2, 6, 2, {{{0, 0, 2, 0}, {0, 1, 1, 0}}}, {5, 5}, {3, 3}},
    {16, 2, 6, 2, {{{0, 0, 2, 0}, {0, 0, 2, 0}}}, {7, 7}, {3, 3}},
}};

const std::array<IdolBonus, kNumIdolTiles> kInitialIdolPool = {
    IdolBonus::kCompass, IdolBonus::kCompass, IdolBonus::kCompass,
    IdolBonus::kCoin, IdolBonus::kCoin, IdolBonus::kCoin,
    IdolBonus::kTablet, IdolBonus::kTablet, IdolBonus::kTablet,
    IdolBonus::kExileCard, IdolBonus::kExileCard, IdolBonus::kExileCard,
    IdolBonus::kRefreshAssistant, IdolBonus::kRefreshAssistant,
    IdolBonus::kUpgradeResource, IdolBonus::kUpgradeResource,
};

const std::array<ResearchBonus, kNumResearchBonusTiles> kInitialResearchBonusPool = {
    ResearchBonus::kCompass, ResearchBonus::kCompass, ResearchBonus::kCompass,
    ResearchBonus::kCoin, ResearchBonus::kCoin, ResearchBonus::kCoin,
    ResearchBonus::kTablet, ResearchBonus::kTablet, ResearchBonus::kTablet,
    ResearchBonus::kUpgradeResource, ResearchBonus::kUpgradeResource, ResearchBonus::kUpgradeResource,
    ResearchBonus::kExileCard, ResearchBonus::kExileCard, ResearchBonus::kExileCard,
    ResearchBonus::kDrawCard, ResearchBonus::kDrawCard, ResearchBonus::kDrawCard,
};

const TempleTrackSpec kBirdTempleTrack = {
    TempleId::kBird,
    15,
    {{
        {0, 0, 2, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, true, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {1, 1, 1, {3, 0}, false, 1, ResearchNodeEffect::kGainResources, {1, 0, 0, 0, 0}, true, 0, ResearchNodeEffect::kRecruitSilverAssistant, {0, 0, 0, 0, 0}},
        {2, 1, 3, {3, 0}, false, 1, ResearchNodeEffect::kGainResources, {1, 0, 0, 0, 0}, true, 0, ResearchNodeEffect::kRecruitSilverAssistant, {0, 0, 0, 0, 0}},
        {3, 2, 1, {2, 0}, false, 2, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 1, ResearchNodeEffect::kRecruitSilverAssistant, {0, 0, 0, 0, 0}},
        {4, 2, 3, {2, 0}, false, 2, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 1, ResearchNodeEffect::kRecruitSilverAssistant, {0, 0, 0, 0, 0}},
        {5, 3, 2, {4, 0}, false, 4, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 2, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}},
        {6, 4, 0, {2, 0}, false, 6, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 4, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}},
        {7, 4, 2, {2, 0}, false, 6, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 4, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}},
        {8, 4, 4, {2, 0}, false, 6, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 4, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}},
        {9, 5, 2, {4, 0}, false, 9, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 6, ResearchNodeEffect::kGainResources, {0, 3, 0, 0, 0}},
        {10, 6, 1, {2, 0}, false, 12, ResearchNodeEffect::kDrawCard, {0, 0, 0, 0, 0}, true, 8, ResearchNodeEffect::kFreeArtifact, {0, 0, 0, 0, 0}},
        {11, 6, 3, {2, 0}, false, 12, ResearchNodeEffect::kDrawCard, {0, 0, 0, 0, 0}, true, 8, ResearchNodeEffect::kFreeArtifact, {0, 0, 0, 0, 0}},
        {12, 7, 1, {3, 0}, false, 16, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 10, ResearchNodeEffect::kFreeOvercomeGuardian, {0, 0, 0, 0, 0}},
        {13, 7, 3, {3, 0}, false, 16, ResearchNodeEffect::kGainResources, {0, 1, 0, 0, 0}, true, 10, ResearchNodeEffect::kFreeOvercomeGuardian, {0, 0, 0, 0, 0}},
        {14, 8, 2, {0, 0}, false, 23, ResearchNodeEffect::kLostTempleBonusStack, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {-1, -1, 0, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {-1, -1, 0, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {-1, -1, 0, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
    }},
    20,
    {{
        {0, 1, {0, 1, 0, 1, 0}, false, 0},
        {0, 2, {0, 0, 0, 0, 1}, false, 0},
        {1, 3, {0, 0, 0, 0, 1}, false, 0},
        {1, 4, {0, 0, 1, 1, 0}, false, 0},
        {2, 4, {0, 0, 1, 1, 0}, false, 0},
        {3, 5, {0, 0, 2, 1, 0}, false, 0},
        {4, 5, {0, 0, 2, 1, 0}, false, 0},
        {5, 6, {1, 0, 1, 1, 0}, false, 0},
        {5, 7, {0, 0, 1, 0, 1}, false, 0},
        {5, 8, {0, 0, 0, 2, 0}, false, 0},
        {6, 9, {1, 0, 0, 0, 1}, false, 0},
        {7, 9, {1, 0, 0, 0, 1}, false, 0},
        {8, 9, {1, 0, 0, 0, 1}, false, 0},
        {9, 10, {0, 1, 0, 0, 1}, false, 0},
        {9, 11, {0, 0, 2, 1, 0}, false, 0},
        {10, 12, {1, 0, 1, 1, 0}, false, 0},
        {11, 12, {1, 0, 1, 1, 0}, false, 0},
        {11, 13, {0, 0, 1, 0, 1}, false, 0},
        {12, 14, {1, 1, 0, 0, 1}, false, 0},
        {13, 14, {1, 1, 0, 0, 1}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
    }},
    {{{1, 0, 2, 0, 0}, {0, 0, 0, 0, 1}, {0, 1, 0, 1, 0}}},
    {{{0, 2, 0b001}, {1, 2, 0b010}, {2, 2, 0b100}, {3, 6, 0b011}, {4, 6, 0b110}, {5, 11, 0b111}}},
    {23, 21, 20, 19},
};

const TempleTrackSpec kSnakeTempleTrack = {
    TempleId::kSnake,
    15,
    {{
        {0, 0, 2, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, true, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {1, 1, 1, {3, 0}, false, 1, ResearchNodeEffect::kGainResources, {1, 0, 0, 0, 0}, true, 0, ResearchNodeEffect::kRecruitSilverAssistant, {0, 0, 0, 0, 0}},
        {2, 1, 3, {3, 0}, false, 1, ResearchNodeEffect::kGainResources, {1, 0, 0, 0, 0}, true, 0, ResearchNodeEffect::kRecruitSilverAssistant, {0, 0, 0, 0, 0}},
        {3, 2, 0, {2, 0}, false, 2, ResearchNodeEffect::kGainResources, {2, 0, 0, 0, 0}, true, 3, ResearchNodeEffect::kExileCard, {0, 0, 0, 0, 0}},
        {4, 2, 2, {3, 0}, false, 2, ResearchNodeEffect::kGainResources, {2, 0, 0, 0, 0}, true, 3, ResearchNodeEffect::kExileCard, {0, 0, 0, 0, 0}},
        {5, 2, 4, {2, 0}, false, 2, ResearchNodeEffect::kGainResources, {2, 0, 0, 0, 0}, true, 3, ResearchNodeEffect::kExileCard, {0, 0, 0, 0, 0}},
        {6, 3, 1, {2, 0}, false, 3, ResearchNodeEffect::kDrawCard, {0, 0, 0, 0, 0}, true, 4, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}},
        {7, 3, 3, {2, 0}, false, 3, ResearchNodeEffect::kDrawCard, {0, 0, 0, 0, 0}, true, 4, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}},
        {8, 4, 2, {0, 0}, false, 4, ResearchNodeEffect::kRescueAssistant, {0, 0, 0, 0, 0}, true, 5, ResearchNodeEffect::kFreeArtifact, {0, 0, 0, 0, 0}},
        {9, 5, 1, {4, 0}, false, 5, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}, true, 8, ResearchNodeEffect::kRefreshAssistant, {0, 0, 0, 0, 0}},
        {10, 5, 3, {4, 0}, false, 5, ResearchNodeEffect::kUpgradeAssistant, {0, 0, 0, 0, 0}, true, 8, ResearchNodeEffect::kRefreshAssistant, {0, 0, 0, 0, 0}},
        {11, 6, 1, {2, 0}, false, 10, ResearchNodeEffect::kGainFearCard, {0, 0, 0, 0, 0}, true, 12, ResearchNodeEffect::kDrawCard, {0, 0, 0, 0, 0}},
        {12, 6, 3, {2, 0}, false, 10, ResearchNodeEffect::kGainFearCard, {0, 0, 0, 0, 0}, true, 12, ResearchNodeEffect::kDrawCard, {0, 0, 0, 0, 0}},
        {13, 7, 2, {2, 2}, true, 15, ResearchNodeEffect::kGainFearCard, {0, 0, 0, 0, 0}, true, 15, ResearchNodeEffect::kGainResources, {0, 0, 0, 0, 1}},
        {14, 8, 2, {0, 0}, false, 23, ResearchNodeEffect::kLostTempleBonusStack, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {-1, -1, 0, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {-1, -1, 0, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
        {-1, -1, 0, {0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}, false, 0, ResearchNodeEffect::kNone, {0, 0, 0, 0, 0}},
    }},
    20,
    {{
        {0, 1, {0, 1, 2, 0, 0}, false, 0},
        {0, 2, {0, 0, 0, 0, 1}, false, 0},
        {1, 3, {1, 1, 0, 1, 0}, false, 0},
        {1, 4, {0, 0, 1, 0, 1}, false, 0},
        {2, 4, {0, 0, 1, 0, 1}, false, 0},
        {2, 5, {0, 0, 0, 2, 0}, false, 0},
        {3, 6, {0, 0, 2, 1, 0}, false, 0},
        {4, 6, {0, 0, 2, 1, 0}, false, 0},
        {4, 7, {1, 0, 0, 0, 1}, false, 0},
        {5, 7, {1, 0, 0, 0, 1}, false, 0},
        {6, 8, {0, 0, 0, 0, 0}, true, 0},
        {7, 8, {0, 0, 0, 0, 0}, true, 0},
        {8, 9, {0, 0, 0, 2, 0}, false, 0},
        {8, 10, {0, 0, 1, 0, 1}, false, 0},
        {9, 11, {0, 0, 1, 0, 1}, false, 0},
        {9, 12, {0, 1, 3, 0, 0}, false, 0},
        {10, 12, {0, 1, 3, 0, 0}, false, 0},
        {11, 13, {1, 0, 1, 1, 0}, false, 0},
        {12, 13, {1, 0, 1, 1, 0}, false, 0},
        {13, 14, {0, 1, 0, 1, 1}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
        {-1, -1, {0, 0, 0, 0, 0}, false, 0},
    }},
    {{{0, 1, 2, 0, 0}, {0, 0, 0, 0, 1}, {1, 0, 0, 1, 0}}},
    {{{0, 2, 0b001}, {1, 2, 0b010}, {2, 2, 0b100}, {3, 6, 0b011}, {4, 6, 0b110}, {5, 11, 0b111}}},
    {23, 21, 20, 19},
};

std::string normalize_slug(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    if (std::isalnum(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

std::string format_card_inst(int inst_id) {
  const auto& spec = card_instance_spec(inst_id);
  if (inst_id < kP1BasicInstFirst) {
    return std::string("P0:") + spec.name + "#" + std::to_string(inst_id);
  }
  if (inst_id < kFearInstFirst) {
    return std::string("P1:") + spec.name + "#" + std::to_string(inst_id);
  }
  if (inst_id < kItemInstFirst) {
    return "Fear#" + std::to_string(inst_id - kFearInstFirst);
  }
  return std::string(spec.name) + "#" + std::to_string(inst_id);
}

}  // namespace

const std::array<CardDesignSpec, kNumCardDesigns>& card_designs() { return kCardDesigns; }

const CardDesignSpec& card_design(int design_id) {
  assert(design_id >= 0 && design_id < kNumCardDesigns);
  return kCardDesigns[static_cast<std::size_t>(design_id)];
}

const CardDesignSpec& card_instance_spec(int inst_id) {
  assert(inst_id >= 0 && inst_id < kNumCardInstances);
  return kCardDesigns[instance_to_design(inst_id)];
}

const std::array<GuardianSpec, kNumGuardians>& guardians() { return kGuardians; }
const std::array<AssistantSpec, kNumAssistants>& assistants() { return kAssistants; }
const std::array<SiteTileSpec, kNumCampsites>& campsite_specs() { return kCampsites; }
const std::array<SiteTileSpec, kNumL1SiteTiles>& l1_site_tiles() { return kL1SiteTiles; }
const std::array<SiteTileSpec, kNumL2SiteTiles>& l2_site_tiles() { return kL2SiteTiles; }
const std::array<BoardSiteSlotSpec, kNumBoardSites>& board_site_slots() { return kBoardSiteSlots; }
const std::array<IdolBonus, kNumIdolTiles>& initial_idol_pool() { return kInitialIdolPool; }
const std::array<ResearchBonus, kNumResearchBonusTiles>& initial_research_bonus_pool() {
  return kInitialResearchBonusPool;
}

const TempleTrackSpec& temple_track(TempleId temple) {
  return temple == TempleId::kSnake ? kSnakeTempleTrack : kBirdTempleTrack;
}

ResourceVec temple_stack_cost(TempleId temple, int stack_id) {
  assert(stack_id >= 0 && stack_id < kNumTempleStacks);
  const auto& track = temple_track(temple);
  const std::uint8_t mask = track.temple_stacks[static_cast<std::size_t>(stack_id)].base_mask;
  ResourceVec total = {0, 0, 0, 0, 0};
  for (int b = 0; b < kNumTempleBaseCosts; ++b) {
    if ((mask >> b) & 1U) {
      for (int r = 0; r < kNumResources; ++r) {
        total[static_cast<std::size_t>(r)] = static_cast<std::int8_t>(
            total[static_cast<std::size_t>(r)] +
            track.temple_base_costs[static_cast<std::size_t>(b)][static_cast<std::size_t>(r)]);
      }
    }
  }
  return total;
}

int find_card_design_by_name(std::string_view query) {
  const std::string target = normalize_slug(query);
  if (target.empty()) return -1;
  if (target == "carrierpidgeon") return 17;  // BGA master sheet spelling alias
  if (target == "idolofaraana") return 52;    // BGA master sheet spelling alias
  for (const auto& c : kCardDesigns) {
    if (normalize_slug(c.name) == target) return static_cast<int>(c.design_id);
  }
  return -1;
}

std::string describe_action(int action_id) {
  if (int idx = decode_card_primary(action_id); idx >= 0) {
    return "card_primary(" + format_card_inst(idx) + ")";
  }
  if (int idx = decode_card_secondary(action_id); idx >= 0) {
    return "card_secondary(" + format_card_inst(idx) + ")";
  }
  if (int idx = decode_market_slot(action_id); idx >= 0) {
    if (idx < kMarketRowSize) return "market_row(" + std::to_string(idx) + ")";
    return idx == 6 ? "market_deck(item_top)" : "market_deck(artifact_top)";
  }
  if (int idx = decode_site_primary(action_id); idx >= 0) {
    const char* tier = idx < kL1SiteFirst ? "camp" : (idx < kL2SiteFirst ? "L1" : "L2");
    return std::string("site_primary(") + tier + "#" + std::to_string(idx) + ")";
  }
  if (int idx = decode_site_secondary(action_id); idx >= 0) {
    const char* tier = idx < kL1SiteFirst ? "camp" : (idx < kL2SiteFirst ? "L1" : "L2");
    return std::string("site_secondary(") + tier + "#" + std::to_string(idx) + ")";
  }
  if (int idx = decode_research_mag(action_id); idx >= 0) {
    return "research_mag(node#" + std::to_string(idx) + ")";
  }
  if (int idx = decode_research_note(action_id); idx >= 0) {
    return "research_note(node#" + std::to_string(idx) + ")";
  }
  if (int idx = decode_temple_tile(action_id); idx >= 0) {
    static constexpr std::array<const char*, kNumTempleStacks> kNames = {
        "bronze_L_2vp", "bronze_M_2vp", "bronze_R_2vp", "silver_L_6vp", "silver_R_6vp", "gold_11vp"};
    return std::string("buy_temple_tile(") + kNames[static_cast<std::size_t>(idx)] + ")";
  }
  if (int idx = decode_assistant_primary(action_id); idx >= 0) {
    return std::string("assistant_primary(") + kAssistants[static_cast<std::size_t>(idx)].name + ")";
  }
  if (int idx = decode_assistant_secondary(action_id); idx >= 0) {
    return std::string("assistant_secondary(") + kAssistants[static_cast<std::size_t>(idx)].name + ")";
  }
  if (int idx = decode_guardian_boon(action_id); idx >= 0) {
    return std::string("guardian_boon(") + kGuardians[static_cast<std::size_t>(idx)].name + ")";
  }
  if (action_id == kActPassRound) return "pass_round";
  if (action_id == kActConfirmOrSkip) return "confirm_or_skip";
  if (action_id == kActPayCoinsForPlane) return "pay_2coins_for_plane";
  if (action_id == kActExileFearTile) return "exile_fear_tile";
  if (int idx = decode_place_idol_slot(action_id); idx >= 0) {
    static constexpr std::array<const char*, kNumIdolBoardEffects> kIdolSlotNames = {
        "coin_to_jewel", "gain_arrowhead", "gain_tablet", "gain_coin_compass", "draw_card"};
    return std::string("place_idol_slot(") + kIdolSlotNames[static_cast<std::size_t>(idx)] + ")";
  }
  if (int idx = decode_binary_choice(action_id); idx >= 0) {
    return idx == 0 ? "binary_choice(0:tab_to_arr_or_A)" : "binary_choice(1:arr_to_jew_or_B)";
  }
  if (int idx = decode_army_knife_option(action_id); idx >= 0) {
    static constexpr std::array<const char*, 4> kKnifeOpts = {
        "exile_card", "gain_coin", "gain_compass", "gain_tablet"};
    return std::string("army_knife_option(") + kKnifeOpts[static_cast<std::size_t>(idx)] + ")";
  }
  if (int idx = decode_research_bonus_choice(action_id); idx >= 0) {
    static constexpr std::array<const char*, kNumResearchBonusKinds> kBonusOpts = {
        "compass", "coin", "tablet", "upgrade_resource", "exile_card", "draw_card"};
    return std::string("choose_research_bonus(") + kBonusOpts[static_cast<std::size_t>(idx)] + ")";
  }
  return "invalid_action(" + std::to_string(action_id) + ")";
}

}  // namespace board_ai::arnak
