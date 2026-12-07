#include "forestshuffle_data.h"

namespace board_ai::forestshuffle {

const std::array<SpeciesSpec, kNumSpecies> kSpeciesSpecs = {{
    {"Beech", 1, static_cast<std::uint16_t>(kTagTree)},  // 0
    {"Birch", 0, static_cast<std::uint16_t>(kTagTree)},  // 1
    {"Douglas Fir", 2, static_cast<std::uint16_t>(kTagTree)},  // 2
    {"Horse Chestnut", 1, static_cast<std::uint16_t>(kTagTree)},  // 3
    {"Linden", 1, static_cast<std::uint16_t>(kTagTree)},  // 4
    {"Oak", 2, static_cast<std::uint16_t>(kTagTree)},  // 5
    {"Silver Fir", 2, static_cast<std::uint16_t>(kTagTree)},  // 6
    {"Sycamore", 2, static_cast<std::uint16_t>(kTagTree)},  // 7
    {"Larix Decidua", 1, static_cast<std::uint16_t>(kTagTree | kTagMountain)},  // 8
    {"Pinus Cembra", 2, static_cast<std::uint16_t>(kTagTree | kTagMountain)},  // 9
    {"Blackthorn", 2, static_cast<std::uint16_t>(kTagWoodland | kTagShrub)},  // 10
    {"Common Hazel", 2, static_cast<std::uint16_t>(kTagWoodland | kTagShrub)},  // 11
    {"Sambucus", 2, static_cast<std::uint16_t>(kTagWoodland | kTagShrub)},  // 12
    {"Aquila Chrysaetos", 1, static_cast<std::uint16_t>(kTagBird | kTagMountain)},  // 13
    {"Barbastelle Bat", 1, static_cast<std::uint16_t>(kTagBat)},  // 14
    {"Barn Owl", 2, static_cast<std::uint16_t>(kTagWoodland | kTagBird)},  // 15
    {"Bechstein", 1, static_cast<std::uint16_t>(kTagBat)},  // 16
    {"Beech Marten", 1, static_cast<std::uint16_t>(kTagPaw)},  // 17
    {"Beehive", 1, static_cast<std::uint16_t>(kTagWoodland | kTagInsect)},  // 18
    {"Blackberries", 0, static_cast<std::uint16_t>(kTagPlant)},  // 19
    {"Brown Bear", 3, static_cast<std::uint16_t>(kTagPaw)},  // 20
    {"Brown Long-Eared Bat", 1, static_cast<std::uint16_t>(kTagBat)},  // 21
    {"Bullfinch", 1, static_cast<std::uint16_t>(kTagBird)},  // 22
    {"Camberwell Beauty", 0, static_cast<std::uint16_t>(kTagInsect | kTagButterfly)},  // 23
    {"Capra Ibex", 3, static_cast<std::uint16_t>(kTagCloven | kTagMountain)},  // 24
    {"Chaffinch", 1, static_cast<std::uint16_t>(kTagBird)},  // 25
    {"Chanterelle", 2, static_cast<std::uint16_t>(kTagMushroom)},  // 26
    {"Common Nightingale", 1, static_cast<std::uint16_t>(kTagWoodland | kTagBird)},  // 27
    {"Common Pipistrelle", 1, static_cast<std::uint16_t>(kTagWoodland | kTagBat)},  // 28
    {"Common Toad", 0, static_cast<std::uint16_t>(kTagAmphibian)},  // 29
    {"Corvus Corax", 1, static_cast<std::uint16_t>(kTagBird | kTagMountain)},  // 30
    {"Craterellus Cornucopiodes", 2, static_cast<std::uint16_t>(kTagMushroom | kTagMountain)},  // 31
    {"Digitalis", 0, static_cast<std::uint16_t>(kTagWoodland | kTagPlant)},  // 32
    {"Eurasian Jay", 1, static_cast<std::uint16_t>(kTagBird)},  // 33
    {"Eurasian Magpie", 1, static_cast<std::uint16_t>(kTagWoodland | kTagBird)},  // 34
    {"European Badger", 1, static_cast<std::uint16_t>(kTagPaw)},  // 35
    {"European Bison", 3, static_cast<std::uint16_t>(kTagWoodland | kTagCloven)},  // 36
    {"European Fat Dormouse", 1, static_cast<std::uint16_t>(kTagPaw)},  // 37
    {"European Hare", 0, static_cast<std::uint16_t>(kTagPaw)},  // 38
    {"European Polecat", 2, static_cast<std::uint16_t>(kTagWoodland | kTagPaw)},  // 39
    {"European Water Vole", 2, static_cast<std::uint16_t>(kTagWoodland | kTagPaw)},  // 40
    {"European Wildcat", 1, static_cast<std::uint16_t>(kTagWoodland | kTagPaw)},  // 41
    {"Fallow Deer", 2, static_cast<std::uint16_t>(kTagCloven | kTagDeer)},  // 42
    {"Fire Salamander", 1, static_cast<std::uint16_t>(kTagAmphibian)},  // 43
    {"Fireflies", 0, static_cast<std::uint16_t>(kTagInsect)},  // 44
    {"Fly Agaric", 2, static_cast<std::uint16_t>(kTagMushroom)},  // 45
    {"Gentiana", 0, static_cast<std::uint16_t>(kTagPlant | kTagMountain)},  // 46
    {"Gnat", 0, static_cast<std::uint16_t>(kTagInsect)},  // 47
    {"Goshawk", 2, static_cast<std::uint16_t>(kTagBird)},  // 48
    {"Great Green Bush-Cricket", 1, static_cast<std::uint16_t>(kTagWoodland | kTagInsect)},  // 49
    {"Great Spotted Woodpecker", 1, static_cast<std::uint16_t>(kTagBird)},  // 50
    {"Greater Horseshoe Bat", 1, static_cast<std::uint16_t>(kTagBat)},  // 51
    {"Gypaetus Barbatus", 1, static_cast<std::uint16_t>(kTagBird | kTagMountain)},  // 52
    {"Hedgehog", 1, static_cast<std::uint16_t>(kTagPaw)},  // 53
    {"Hypsugo Savii", 1, static_cast<std::uint16_t>(kTagBat | kTagMountain)},  // 54
    {"Ichthyosaura Alpestris", 1, static_cast<std::uint16_t>(kTagAmphibian | kTagMountain)},  // 55
    {"Large Tortoiseshell", 0, static_cast<std::uint16_t>(kTagInsect | kTagButterfly)},  // 56
    {"Leontopodium Nivale", 1, static_cast<std::uint16_t>(kTagPlant | kTagMountain)},  // 57
    {"Lepus Timidus", 0, static_cast<std::uint16_t>(kTagPaw | kTagMountain)},  // 58
    {"Lynx", 1, static_cast<std::uint16_t>(kTagPaw)},  // 59
    {"Map Butterfly", 0, static_cast<std::uint16_t>(kTagWoodland | kTagInsect | kTagButterfly)},  // 60
    {"Marmota Marmota", 1, static_cast<std::uint16_t>(kTagPaw | kTagMountain)},  // 61
    {"Mole", 2, static_cast<std::uint16_t>(kTagPaw)},  // 62
    {"Mosquito", 1, static_cast<std::uint16_t>(kTagWoodland | kTagInsect)},  // 63
    {"Moss", 0, static_cast<std::uint16_t>(kTagPlant)},  // 64
    {"Parasol Mushroom", 2, static_cast<std::uint16_t>(kTagMushroom)},  // 65
    {"Parnassius Phoebus", 0, static_cast<std::uint16_t>(kTagButterfly | kTagInsect | kTagMountain)},  // 66
    {"Peacock Butterfly", 0, static_cast<std::uint16_t>(kTagInsect | kTagButterfly)},  // 67
    {"Penny Bun", 2, static_cast<std::uint16_t>(kTagMushroom)},  // 68
    {"Pond Turtle", 2, static_cast<std::uint16_t>(kTagAmphibian)},  // 69
    {"Purple Emperor", 0, static_cast<std::uint16_t>(kTagInsect | kTagButterfly)},  // 70
    {"Raccoon", 1, static_cast<std::uint16_t>(kTagPaw)},  // 71
    {"Red Deer", 2, static_cast<std::uint16_t>(kTagCloven | kTagDeer)},  // 72
    {"Red Fox", 2, static_cast<std::uint16_t>(kTagPaw)},  // 73
    {"Red Squirrel", 0, static_cast<std::uint16_t>(kTagPaw)},  // 74
    {"Roe Deer", 2, static_cast<std::uint16_t>(kTagCloven | kTagDeer)},  // 75
    {"Rupicapra Rupicapra", 1, static_cast<std::uint16_t>(kTagCloven | kTagMountain)},  // 76
    {"Silver-Washed Fritillary", 0, static_cast<std::uint16_t>(kTagInsect | kTagButterfly)},  // 77
    {"Squeaker", 0, static_cast<std::uint16_t>(kTagCloven)},  // 78
    {"Squeaker Edge", 0, static_cast<std::uint16_t>(kTagCloven | kTagWoodland)},  // 79
    {"Stag Beetle", 2, static_cast<std::uint16_t>(kTagInsect)},  // 80
    {"Tawny Owl", 2, static_cast<std::uint16_t>(kTagBird)},  // 81
    {"Tetrao Urogallus", 1, static_cast<std::uint16_t>(kTagBird | kTagMountain)},  // 82
    {"Tree Ferns", 1, static_cast<std::uint16_t>(kTagPlant)},  // 83
    {"Tree Frog", 0, static_cast<std::uint16_t>(kTagAmphibian)},  // 84
    {"Urtica", 0, static_cast<std::uint16_t>(kTagWoodland | kTagPlant)},  // 85
    {"VacciniumMyrtillus", 1, static_cast<std::uint16_t>(kTagPlant | kTagMountain)},  // 86
    {"Violet Carpenter Bee", 1, static_cast<std::uint16_t>(kTagInsect)},  // 87
    {"Wild Boar", 2, static_cast<std::uint16_t>(kTagCloven)},  // 88
    {"Wild Boar Female", 2, static_cast<std::uint16_t>(kTagWoodland | kTagCloven)},  // 89
    {"Wild Strawberries", 0, static_cast<std::uint16_t>(kTagPlant)},  // 90
    {"Wolf", 3, static_cast<std::uint16_t>(kTagPaw)},  // 91
    {"Wood Ant", 1, static_cast<std::uint16_t>(kTagInsect)},  // 92
    {"Tree Sapling", 0, static_cast<std::uint16_t>(kTagTree)},  // 93
}};

const std::array<CardKindSpec, kNumCardKinds> kCardKindSpecs = {{
    {"Beech", kCardTree, {0, -1}, {0, -1}, 10},  // 0
    {"Birch", kCardTree, {1, -1}, {1, -1}, 10},  // 1
    {"Douglas Fir", kCardTree, {2, -1}, {2, -1}, 7},  // 2
    {"Horse Chestnut", kCardTree, {3, -1}, {3, -1}, 11},  // 3
    {"Linden", kCardTree, {4, -1}, {4, -1}, 9},  // 4
    {"Oak", kCardTree, {5, -1}, {5, -1}, 7},  // 5
    {"Silver Fir", kCardTree, {6, -1}, {6, -1}, 6},  // 6
    {"Sycamore", kCardTree, {7, -1}, {7, -1}, 6},  // 7
    {"Larix Decidua", kCardTree, {8, -1}, {8, -1}, 7},  // 8
    {"Pinus Cembra", kCardTree, {9, -1}, {9, -1}, 7},  // 9
    {"European Hare / European Badger", kCardHorizontal, {38, 35}, {4, 2}, 1},  // 10
    {"European Hare / Greater Horseshoe Bat", kCardHorizontal, {38, 51}, {5, 4}, 1},  // 11
    {"European Hare / Red Fox", kCardHorizontal, {38, 73}, {6, 5}, 1},  // 12
    {"Raccoon / European Hare", kCardHorizontal, {71, 38}, {2, 7}, 1},  // 13
    {"Wild Boar / European Hare", kCardHorizontal, {88, 38}, {7, 6}, 1},  // 14
    {"Brown Long-Eared Bat / European Hare", kCardHorizontal, {21, 38}, {7, 4}, 1},  // 15
    {"Raccoon / Roe Deer", kCardHorizontal, {71, 75}, {6, 0}, 1},  // 16
    {"Brown Long-Eared Bat / European Badger", kCardHorizontal, {21, 35}, {7, 2}, 1},  // 17
    {"Barbastelle Bat / Wild Boar", kCardHorizontal, {14, 88}, {3, 5}, 1},  // 18
    {"Brown Bear / Raccoon", kCardHorizontal, {20, 71}, {4, 6}, 1},  // 19
    {"Beech Marten / Brown Bear", kCardHorizontal, {17, 20}, {7, 3}, 1},  // 20
    {"Red Deer / Brown Bear", kCardHorizontal, {72, 20}, {4, 0}, 1},  // 21
    {"Barbastelle Bat / Beech Marten", kCardHorizontal, {14, 17}, {6, 3}, 1},  // 22
    {"Lynx / European Hare", kCardHorizontal, {59, 38}, {2, 1}, 1},  // 23
    {"Wild Boar / Beech Marten", kCardHorizontal, {88, 17}, {1, 5}, 1},  // 24
    {"European Badger / Gnat", kCardHorizontal, {35, 47}, {3, 5}, 1},  // 25
    {"Red Fox / Violet Carpenter Bee", kCardHorizontal, {73, 87}, {4, 2}, 1},  // 26
    {"Wild Boar / Roe Deer", kCardHorizontal, {88, 75}, {7, 3}, 1},  // 27
    {"Fallow Deer / Wild Boar", kCardHorizontal, {42, 88}, {4, 2}, 1},  // 28
    {"Fallow Deer / Roe Deer", kCardHorizontal, {42, 75}, {4, 1}, 1},  // 29
    {"Red Deer / Fallow Deer", kCardHorizontal, {72, 42}, {6, 7}, 1},  // 30
    {"Violet Carpenter Bee / Lynx", kCardHorizontal, {87, 59}, {2, 0}, 1},  // 31
    {"European Fat Dormouse / Barbastelle Bat", kCardHorizontal, {37, 14}, {0, 5}, 1},  // 32
    {"Greater Horseshoe Bat / European Fat Dormouse", kCardHorizontal, {51, 37}, {0, 2}, 1},  // 33
    {"Red Fox / Wolf", kCardHorizontal, {73, 91}, {4, 6}, 1},  // 34
    {"European Fat Dormouse / Brown Long-Eared Bat", kCardHorizontal, {37, 21}, {6, 0}, 1},  // 35
    {"Bechstein / European Fat Dormouse", kCardHorizontal, {16, 37}, {0, 5}, 1},  // 36
    {"Gnat / Violet Carpenter Bee", kCardHorizontal, {47, 87}, {1, 2}, 1},  // 37
    {"Wolf / Gnat", kCardHorizontal, {91, 47}, {2, 3}, 1},  // 38
    {"Roe Deer / Squeaker", kCardHorizontal, {75, 78}, {4, 7}, 1},  // 39
    {"Bechstein / Wolf", kCardHorizontal, {16, 91}, {5, 6}, 1},  // 40
    {"Roe Deer / Lynx", kCardHorizontal, {75, 59}, {6, 4}, 1},  // 41
    {"Beech Marten / Bechstein", kCardHorizontal, {17, 16}, {0, 1}, 1},  // 42
    {"European Hare / Red Deer", kCardHorizontal, {38, 72}, {0, 3}, 1},  // 43
    {"Wolf / Greater Horseshoe Bat", kCardHorizontal, {91, 51}, {7, 4}, 1},  // 44
    {"Squeaker / Red Deer", kCardHorizontal, {78, 72}, {3, 5}, 1},  // 45
    {"Red Fox / Squeaker", kCardHorizontal, {73, 78}, {0, 5}, 1},  // 46
    {"Lynx / Raccoon", kCardHorizontal, {59, 71}, {2, 1}, 1},  // 47
    {"Squeaker / Lynx", kCardHorizontal, {78, 59}, {5, 6}, 1},  // 48
    {"European Hare / Beech Marten", kCardHorizontal, {38, 17}, {1, 3}, 1},  // 49
    {"Lynx / Red Fox", kCardHorizontal, {59, 73}, {3, 2}, 1},  // 50
    {"European Hare / Red Deer", kCardHorizontal, {38, 72}, {1, 3}, 1},  // 51
    {"Violet Carpenter Bee / European Hare", kCardHorizontal, {87, 38}, {6, 7}, 1},  // 52
    {"European Badger / Fallow Deer", kCardHorizontal, {35, 42}, {3, 1}, 1},  // 53
    {"Goshawk / Moss", kCardVertical, {48, 64}, {2, 4}, 1},  // 54
    {"Great Spotted Woodpecker / Wood Ant", kCardVertical, {50, 92}, {4, 1}, 1},  // 55
    {"Chaffinch / Wood Ant", kCardVertical, {25, 92}, {1, 0}, 1},  // 56
    {"Tawny Owl / Stag Beetle", kCardVertical, {81, 80}, {0, 7}, 1},  // 57
    {"Silver-Washed Fritillary / Fire Salamander", kCardVertical, {77, 43}, {5, 3}, 1},  // 58
    {"Purple Emperor / Pond Turtle", kCardVertical, {70, 69}, {3, 7}, 1},  // 59
    {"Camberwell Beauty / Pond Turtle", kCardVertical, {23, 69}, {7, 1}, 1},  // 60
    {"Large Tortoiseshell / Fire Salamander", kCardVertical, {56, 43}, {6, 2}, 1},  // 61
    {"Bullfinch / Tree Frog", kCardVertical, {22, 84}, {2, 4}, 1},  // 62
    {"Chaffinch / Stag Beetle", kCardVertical, {25, 80}, {7, 1}, 1},  // 63
    {"Goshawk / Wood Ant", kCardVertical, {48, 92}, {6, 0}, 1},  // 64
    {"Great Spotted Woodpecker / Common Toad", kCardVertical, {50, 29}, {4, 5}, 1},  // 65
    {"Eurasian Jay / Tree Ferns", kCardVertical, {33, 83}, {1, 3}, 1},  // 66
    {"Tawny Owl / Wild Strawberries", kCardVertical, {81, 90}, {0, 7}, 1},  // 67
    {"Silver-Washed Fritillary / Blackberries", kCardVertical, {77, 19}, {5, 6}, 1},  // 68
    {"Purple Emperor / Moss", kCardVertical, {70, 64}, {3, 2}, 1},  // 69
    {"Camberwell Beauty / Fireflies", kCardVertical, {23, 44}, {7, 4}, 1},  // 70
    {"Large Tortoiseshell / Blackberries", kCardVertical, {56, 19}, {6, 1}, 1},  // 71
    {"Bullfinch / Hedgehog", kCardVertical, {22, 53}, {2, 0}, 1},  // 72
    {"Peacock Butterfly / Hedgehog", kCardVertical, {67, 53}, {6, 5}, 1},  // 73
    {"Red Squirrel / Common Toad", kCardVertical, {74, 29}, {2, 3}, 1},  // 74
    {"Red Squirrel / Fireflies", kCardVertical, {74, 44}, {3, 7}, 1},  // 75
    {"Chaffinch / Common Toad", kCardVertical, {25, 29}, {0, 6}, 1},  // 76
    {"Eurasian Jay / Fireflies", kCardVertical, {33, 44}, {1, 2}, 1},  // 77
    {"Silver-Washed Fritillary / Moss", kCardVertical, {77, 64}, {0, 4}, 1},  // 78
    {"Peacock Butterfly / Chanterelle", kCardVertical, {67, 26}, {5, 6}, 1},  // 79
    {"Peacock Butterfly / Fireflies", kCardVertical, {67, 44}, {3, 0}, 1},  // 80
    {"Large Tortoiseshell / Mole", kCardVertical, {56, 62}, {7, 5}, 1},  // 81
    {"Goshawk / Hedgehog", kCardVertical, {48, 53}, {6, 3}, 1},  // 82
    {"Great Spotted Woodpecker / Wild Strawberries", kCardVertical, {50, 90}, {2, 7}, 1},  // 83
    {"Eurasian Jay / Fly Agaric", kCardVertical, {33, 45}, {7, 6}, 1},  // 84
    {"Tawny Owl / Penny Bun", kCardVertical, {81, 68}, {1, 2}, 1},  // 85
    {"Red Squirrel / Fire Salamander", kCardVertical, {74, 43}, {0, 4}, 1},  // 86
    {"Purple Emperor / Tree Frog", kCardVertical, {70, 84}, {1, 5}, 1},  // 87
    {"Peacock Butterfly / Common Toad", kCardVertical, {67, 29}, {4, 0}, 1},  // 88
    {"Camberwell Beauty / Tree Frog", kCardVertical, {23, 84}, {1, 5}, 1},  // 89
    {"Bullfinch / Parasol Mushroom", kCardVertical, {22, 65}, {2, 3}, 1},  // 90
    {"Goshawk / Common Toad", kCardVertical, {48, 29}, {5, 7}, 1},  // 91
    {"Eurasian Jay / Tree Ferns", kCardVertical, {33, 83}, {3, 6}, 1},  // 92
    {"Tawny Owl / Common Toad", kCardVertical, {81, 29}, {7, 2}, 1},  // 93
    {"Bullfinch / Tree Ferns", kCardVertical, {22, 83}, {6, 4}, 1},  // 94
    {"Red Squirrel / Wild Strawberries", kCardVertical, {74, 90}, {5, 1}, 1},  // 95
    {"Silver-Washed Fritillary / Blackberries", kCardVertical, {77, 19}, {5, 0}, 1},  // 96
    {"Purple Emperor / Fly Agaric", kCardVertical, {70, 45}, {4, 5}, 1},  // 97
    {"Camberwell Beauty / Chanterelle", kCardVertical, {23, 26}, {3, 1}, 1},  // 98
    {"Large Tortoiseshell / Mole", kCardVertical, {56, 62}, {0, 7}, 1},  // 99
    {"Chaffinch / Parasol Mushroom", kCardVertical, {25, 65}, {7, 6}, 1},  // 100
    {"Great Spotted Woodpecker / Penny Bun", kCardVertical, {50, 68}, {4, 2}, 1},  // 101
    {"Marmota Marmota / Rupicapra Rupicapra", kCardHorizontal, {61, 76}, {0, 9}, 1},  // 102
    {"Marmota Marmota / Tetrao Urogallus", kCardHorizontal, {61, 82}, {8, 2}, 1},  // 103
    {"Lepus Timidus / Marmota Marmota", kCardHorizontal, {58, 61}, {6, 9}, 1},  // 104
    {"Capra Ibex / Marmota Marmota", kCardHorizontal, {24, 61}, {8, 1}, 1},  // 105
    {"Rupicapra Rupicapra / Tetrao Urogallus", kCardHorizontal, {76, 82}, {8, 0}, 1},  // 106
    {"Lepus Timidus / Rupicapra Rupicapra", kCardHorizontal, {58, 76}, {8, 2}, 1},  // 107
    {"Hypsugo Savii / Capra Ibex", kCardHorizontal, {54, 24}, {6, 9}, 1},  // 108
    {"Tetrao Urogallus / Hypsugo Savii", kCardHorizontal, {82, 54}, {8, 9}, 1},  // 109
    {"Tetrao Urogallus / Capra Ibex", kCardHorizontal, {82, 24}, {9, 2}, 1},  // 110
    {"Parnassius Phoebus / Craterellus Cornucopiodes", kCardVertical, {66, 31}, {9, 8}, 1},  // 111
    {"Parnassius Phoebus / Leontopodium Nivale", kCardVertical, {66, 57}, {2, 9}, 1},  // 112
    {"Parnassius Phoebus / VacciniumMyrtillus", kCardVertical, {66, 86}, {8, 1}, 1},  // 113
    {"Parnassius Phoebus / Ichthyosaura Alpestris", kCardVertical, {66, 55}, {6, 9}, 1},  // 114
    {"Aquila Chrysaetos / Craterellus Cornucopiodes", kCardVertical, {13, 31}, {0, 9}, 1},  // 115
    {"Gypaetus Barbatus / Gentiana", kCardVertical, {52, 46}, {6, 8}, 1},  // 116
    {"Aquila Chrysaetos / Ichthyosaura Alpestris", kCardVertical, {13, 55}, {8, 2}, 1},  // 117
    {"Corvus Corax / Gentiana", kCardVertical, {30, 46}, {8, 0}, 1},  // 118
    {"Corvus Corax / VacciniumMyrtillus", kCardVertical, {30, 86}, {2, 9}, 1},  // 119
    {"Gypaetus Barbatus / Ichthyosaura Alpestris", kCardVertical, {52, 55}, {8, 6}, 1},  // 120
    {"Gypaetus Barbatus / Leontopodium Nivale", kCardVertical, {52, 57}, {9, 8}, 1},  // 121
    {"Aquila Chrysaetos / Gentiana", kCardVertical, {13, 46}, {6, 9}, 1},  // 122
    {"Hypsugo Savii / Lepus Timidus", kCardHorizontal, {54, 58}, {8, 9}, 1},  // 123
    {"Sambucus", kCardTree, {12, -1}, {4, -1}, 1},  // 124
    {"Sambucus", kCardTree, {12, -1}, {7, -1}, 1},  // 125
    {"Sambucus", kCardTree, {12, -1}, {1, -1}, 1},  // 126
    {"Sambucus", kCardTree, {12, -1}, {5, -1}, 1},  // 127
    {"Common Hazel", kCardTree, {11, -1}, {3, -1}, 1},  // 128
    {"Common Hazel", kCardTree, {11, -1}, {5, -1}, 1},  // 129
    {"Common Hazel", kCardTree, {11, -1}, {0, -1}, 1},  // 130
    {"Common Hazel", kCardTree, {11, -1}, {1, -1}, 1},  // 131
    {"Blackthorn", kCardTree, {10, -1}, {2, -1}, 1},  // 132
    {"Blackthorn", kCardTree, {10, -1}, {1, -1}, 1},  // 133
    {"Blackthorn", kCardTree, {10, -1}, {6, -1}, 1},  // 134
    {"Blackthorn", kCardTree, {10, -1}, {7, -1}, 1},  // 135
    {"Map Butterfly / Digitalis", kCardVertical, {60, 32}, {4, 2}, 1},  // 136
    {"Map Butterfly / Urtica", kCardVertical, {60, 85}, {7, 1}, 1},  // 137
    {"Map Butterfly / Great Green Bush-Cricket", kCardVertical, {60, 49}, {5, 6}, 1},  // 138
    {"Map Butterfly / European Water Vole", kCardVertical, {60, 40}, {6, 7}, 1},  // 139
    {"Eurasian Magpie / Digitalis", kCardVertical, {34, 32}, {0, 1}, 1},  // 140
    {"Eurasian Magpie / Urtica", kCardVertical, {34, 85}, {6, 3}, 1},  // 141
    {"Eurasian Magpie / Great Green Bush-Cricket", kCardVertical, {34, 49}, {1, 0}, 1},  // 142
    {"Common Nightingale / Digitalis", kCardVertical, {27, 32}, {0, 7}, 1},  // 143
    {"Common Nightingale / Urtica", kCardVertical, {27, 85}, {5, 7}, 1},  // 144
    {"Common Nightingale / European Water Vole", kCardVertical, {27, 40}, {3, 0}, 1},  // 145
    {"Barn Owl / Digitalis", kCardVertical, {15, 32}, {1, 5}, 1},  // 146
    {"Barn Owl / Great Green Bush-Cricket", kCardVertical, {15, 49}, {7, 5}, 1},  // 147
    {"Wild Boar Female / Beehive", kCardHorizontal, {89, 18}, {1, 7}, 1},  // 148
    {"European Bison / Wild Boar Female", kCardHorizontal, {36, 89}, {5, 7}, 1},  // 149
    {"Wild Boar Female / European Wildcat", kCardHorizontal, {89, 41}, {6, 3}, 1},  // 150
    {"Common Pipistrelle / Squeaker Edge", kCardHorizontal, {28, 79}, {4, 6}, 1},  // 151
    {"Squeaker Edge / Mosquito", kCardHorizontal, {79, 63}, {3, 0}, 1},  // 152
    {"European Polecat / Squeaker Edge", kCardHorizontal, {39, 79}, {6, 2}, 1},  // 153
    {"Beehive / Common Pipistrelle", kCardHorizontal, {18, 28}, {0, 7}, 1},  // 154
    {"European Wildcat / Beehive", kCardHorizontal, {41, 18}, {5, 1}, 1},  // 155
    {"Common Pipistrelle / European Bison", kCardHorizontal, {28, 36}, {1, 0}, 1},  // 156
    {"European Bison / European Polecat", kCardHorizontal, {36, 39}, {0, 7}, 1},  // 157
    {"Mosquito / European Polecat", kCardHorizontal, {63, 39}, {1, 5}, 1},  // 158
    {"European Wildcat / Mosquito", kCardHorizontal, {41, 63}, {7, 5}, 1},  // 159
}};

const std::array<PhysicalCardSpec, kNumCards> kPhysicalCards = {{
    {4, kCardTree},  // 0 (BGA 1)
    {4, kCardTree},  // 1 (BGA 2)
    {4, kCardTree},  // 2 (BGA 3)
    {4, kCardTree},  // 3 (BGA 4)
    {4, kCardTree},  // 4 (BGA 5)
    {4, kCardTree},  // 5 (BGA 6)
    {4, kCardTree},  // 6 (BGA 7)
    {4, kCardTree},  // 7 (BGA 8)
    {4, kCardTree},  // 8 (BGA 9)
    {5, kCardTree},  // 9 (BGA 10)
    {5, kCardTree},  // 10 (BGA 11)
    {5, kCardTree},  // 11 (BGA 12)
    {5, kCardTree},  // 12 (BGA 13)
    {5, kCardTree},  // 13 (BGA 14)
    {5, kCardTree},  // 14 (BGA 15)
    {5, kCardTree},  // 15 (BGA 16)
    {6, kCardTree},  // 16 (BGA 17)
    {6, kCardTree},  // 17 (BGA 18)
    {6, kCardTree},  // 18 (BGA 19)
    {6, kCardTree},  // 19 (BGA 20)
    {6, kCardTree},  // 20 (BGA 21)
    {6, kCardTree},  // 21 (BGA 22)
    {1, kCardTree},  // 22 (BGA 23)
    {1, kCardTree},  // 23 (BGA 24)
    {1, kCardTree},  // 24 (BGA 25)
    {1, kCardTree},  // 25 (BGA 26)
    {1, kCardTree},  // 26 (BGA 27)
    {1, kCardTree},  // 27 (BGA 28)
    {1, kCardTree},  // 28 (BGA 29)
    {1, kCardTree},  // 29 (BGA 30)
    {1, kCardTree},  // 30 (BGA 31)
    {1, kCardTree},  // 31 (BGA 32)
    {0, kCardTree},  // 32 (BGA 33)
    {0, kCardTree},  // 33 (BGA 34)
    {0, kCardTree},  // 34 (BGA 35)
    {0, kCardTree},  // 35 (BGA 36)
    {0, kCardTree},  // 36 (BGA 37)
    {0, kCardTree},  // 37 (BGA 38)
    {0, kCardTree},  // 38 (BGA 39)
    {0, kCardTree},  // 39 (BGA 40)
    {0, kCardTree},  // 40 (BGA 41)
    {0, kCardTree},  // 41 (BGA 42)
    {7, kCardTree},  // 42 (BGA 43)
    {7, kCardTree},  // 43 (BGA 44)
    {7, kCardTree},  // 44 (BGA 45)
    {7, kCardTree},  // 45 (BGA 46)
    {7, kCardTree},  // 46 (BGA 47)
    {7, kCardTree},  // 47 (BGA 48)
    {2, kCardTree},  // 48 (BGA 49)
    {2, kCardTree},  // 49 (BGA 50)
    {2, kCardTree},  // 50 (BGA 51)
    {2, kCardTree},  // 51 (BGA 52)
    {2, kCardTree},  // 52 (BGA 53)
    {2, kCardTree},  // 53 (BGA 54)
    {2, kCardTree},  // 54 (BGA 55)
    {3, kCardTree},  // 55 (BGA 56)
    {3, kCardTree},  // 56 (BGA 57)
    {3, kCardTree},  // 57 (BGA 58)
    {3, kCardTree},  // 58 (BGA 59)
    {3, kCardTree},  // 59 (BGA 60)
    {3, kCardTree},  // 60 (BGA 61)
    {3, kCardTree},  // 61 (BGA 62)
    {3, kCardTree},  // 62 (BGA 63)
    {3, kCardTree},  // 63 (BGA 64)
    {3, kCardTree},  // 64 (BGA 65)
    {3, kCardTree},  // 65 (BGA 66)
    {-1, kCardWinter},  // 66 (BGA 67)
    {-1, kCardWinter},  // 67 (BGA 68)
    {-1, kCardWinter},  // 68 (BGA 69)
    {10, kCardHorizontal},  // 69 (BGA 70)
    {11, kCardHorizontal},  // 70 (BGA 71)
    {12, kCardHorizontal},  // 71 (BGA 72)
    {13, kCardHorizontal},  // 72 (BGA 73)
    {14, kCardHorizontal},  // 73 (BGA 74)
    {15, kCardHorizontal},  // 74 (BGA 75)
    {16, kCardHorizontal},  // 75 (BGA 76)
    {17, kCardHorizontal},  // 76 (BGA 77)
    {18, kCardHorizontal},  // 77 (BGA 78)
    {19, kCardHorizontal},  // 78 (BGA 79)
    {20, kCardHorizontal},  // 79 (BGA 80)
    {21, kCardHorizontal},  // 80 (BGA 81)
    {22, kCardHorizontal},  // 81 (BGA 82)
    {23, kCardHorizontal},  // 82 (BGA 83)
    {24, kCardHorizontal},  // 83 (BGA 84)
    {25, kCardHorizontal},  // 84 (BGA 85)
    {26, kCardHorizontal},  // 85 (BGA 86)
    {27, kCardHorizontal},  // 86 (BGA 87)
    {28, kCardHorizontal},  // 87 (BGA 88)
    {29, kCardHorizontal},  // 88 (BGA 89)
    {30, kCardHorizontal},  // 89 (BGA 90)
    {31, kCardHorizontal},  // 90 (BGA 91)
    {32, kCardHorizontal},  // 91 (BGA 92)
    {33, kCardHorizontal},  // 92 (BGA 93)
    {34, kCardHorizontal},  // 93 (BGA 94)
    {35, kCardHorizontal},  // 94 (BGA 95)
    {36, kCardHorizontal},  // 95 (BGA 96)
    {37, kCardHorizontal},  // 96 (BGA 97)
    {38, kCardHorizontal},  // 97 (BGA 98)
    {39, kCardHorizontal},  // 98 (BGA 99)
    {40, kCardHorizontal},  // 99 (BGA 100)
    {41, kCardHorizontal},  // 100 (BGA 101)
    {42, kCardHorizontal},  // 101 (BGA 102)
    {43, kCardHorizontal},  // 102 (BGA 103)
    {44, kCardHorizontal},  // 103 (BGA 104)
    {45, kCardHorizontal},  // 104 (BGA 105)
    {46, kCardHorizontal},  // 105 (BGA 106)
    {47, kCardHorizontal},  // 106 (BGA 107)
    {48, kCardHorizontal},  // 107 (BGA 108)
    {49, kCardHorizontal},  // 108 (BGA 109)
    {50, kCardHorizontal},  // 109 (BGA 110)
    {51, kCardHorizontal},  // 110 (BGA 111)
    {52, kCardHorizontal},  // 111 (BGA 112)
    {53, kCardHorizontal},  // 112 (BGA 113)
    {54, kCardVertical},  // 113 (BGA 114)
    {55, kCardVertical},  // 114 (BGA 115)
    {56, kCardVertical},  // 115 (BGA 116)
    {57, kCardVertical},  // 116 (BGA 117)
    {58, kCardVertical},  // 117 (BGA 118)
    {59, kCardVertical},  // 118 (BGA 119)
    {60, kCardVertical},  // 119 (BGA 120)
    {61, kCardVertical},  // 120 (BGA 121)
    {62, kCardVertical},  // 121 (BGA 122)
    {63, kCardVertical},  // 122 (BGA 123)
    {64, kCardVertical},  // 123 (BGA 124)
    {65, kCardVertical},  // 124 (BGA 125)
    {66, kCardVertical},  // 125 (BGA 126)
    {67, kCardVertical},  // 126 (BGA 127)
    {68, kCardVertical},  // 127 (BGA 128)
    {69, kCardVertical},  // 128 (BGA 129)
    {70, kCardVertical},  // 129 (BGA 130)
    {71, kCardVertical},  // 130 (BGA 131)
    {72, kCardVertical},  // 131 (BGA 132)
    {73, kCardVertical},  // 132 (BGA 133)
    {74, kCardVertical},  // 133 (BGA 134)
    {75, kCardVertical},  // 134 (BGA 135)
    {76, kCardVertical},  // 135 (BGA 136)
    {77, kCardVertical},  // 136 (BGA 137)
    {78, kCardVertical},  // 137 (BGA 138)
    {79, kCardVertical},  // 138 (BGA 139)
    {80, kCardVertical},  // 139 (BGA 140)
    {81, kCardVertical},  // 140 (BGA 141)
    {82, kCardVertical},  // 141 (BGA 142)
    {83, kCardVertical},  // 142 (BGA 143)
    {84, kCardVertical},  // 143 (BGA 144)
    {85, kCardVertical},  // 144 (BGA 145)
    {86, kCardVertical},  // 145 (BGA 146)
    {87, kCardVertical},  // 146 (BGA 147)
    {88, kCardVertical},  // 147 (BGA 148)
    {89, kCardVertical},  // 148 (BGA 149)
    {90, kCardVertical},  // 149 (BGA 150)
    {91, kCardVertical},  // 150 (BGA 151)
    {92, kCardVertical},  // 151 (BGA 152)
    {93, kCardVertical},  // 152 (BGA 153)
    {94, kCardVertical},  // 153 (BGA 154)
    {95, kCardVertical},  // 154 (BGA 155)
    {96, kCardVertical},  // 155 (BGA 156)
    {97, kCardVertical},  // 156 (BGA 157)
    {98, kCardVertical},  // 157 (BGA 158)
    {99, kCardVertical},  // 158 (BGA 159)
    {100, kCardVertical},  // 159 (BGA 160)
    {101, kCardVertical},  // 160 (BGA 161)
    {8, kCardTree},  // 161 (BGA 162)
    {8, kCardTree},  // 162 (BGA 163)
    {8, kCardTree},  // 163 (BGA 164)
    {8, kCardTree},  // 164 (BGA 165)
    {8, kCardTree},  // 165 (BGA 166)
    {8, kCardTree},  // 166 (BGA 167)
    {8, kCardTree},  // 167 (BGA 168)
    {9, kCardTree},  // 168 (BGA 169)
    {9, kCardTree},  // 169 (BGA 170)
    {9, kCardTree},  // 170 (BGA 171)
    {9, kCardTree},  // 171 (BGA 172)
    {9, kCardTree},  // 172 (BGA 173)
    {9, kCardTree},  // 173 (BGA 174)
    {9, kCardTree},  // 174 (BGA 175)
    {102, kCardHorizontal},  // 175 (BGA 176)
    {103, kCardHorizontal},  // 176 (BGA 177)
    {104, kCardHorizontal},  // 177 (BGA 178)
    {105, kCardHorizontal},  // 178 (BGA 179)
    {106, kCardHorizontal},  // 179 (BGA 180)
    {107, kCardHorizontal},  // 180 (BGA 181)
    {108, kCardHorizontal},  // 181 (BGA 182)
    {109, kCardHorizontal},  // 182 (BGA 183)
    {110, kCardHorizontal},  // 183 (BGA 184)
    {111, kCardVertical},  // 184 (BGA 185)
    {112, kCardVertical},  // 185 (BGA 186)
    {113, kCardVertical},  // 186 (BGA 187)
    {114, kCardVertical},  // 187 (BGA 188)
    {115, kCardVertical},  // 188 (BGA 189)
    {116, kCardVertical},  // 189 (BGA 190)
    {117, kCardVertical},  // 190 (BGA 191)
    {118, kCardVertical},  // 191 (BGA 192)
    {119, kCardVertical},  // 192 (BGA 193)
    {120, kCardVertical},  // 193 (BGA 194)
    {121, kCardVertical},  // 194 (BGA 195)
    {122, kCardVertical},  // 195 (BGA 196)
    {123, kCardHorizontal},  // 196 (BGA 197)
    {124, kCardTree},  // 197 (BGA 198)
    {125, kCardTree},  // 198 (BGA 199)
    {126, kCardTree},  // 199 (BGA 200)
    {127, kCardTree},  // 200 (BGA 201)
    {128, kCardTree},  // 201 (BGA 202)
    {129, kCardTree},  // 202 (BGA 203)
    {130, kCardTree},  // 203 (BGA 204)
    {131, kCardTree},  // 204 (BGA 205)
    {132, kCardTree},  // 205 (BGA 206)
    {133, kCardTree},  // 206 (BGA 207)
    {134, kCardTree},  // 207 (BGA 208)
    {135, kCardTree},  // 208 (BGA 209)
    {136, kCardVertical},  // 209 (BGA 210)
    {137, kCardVertical},  // 210 (BGA 211)
    {138, kCardVertical},  // 211 (BGA 212)
    {139, kCardVertical},  // 212 (BGA 213)
    {140, kCardVertical},  // 213 (BGA 214)
    {141, kCardVertical},  // 214 (BGA 215)
    {142, kCardVertical},  // 215 (BGA 216)
    {143, kCardVertical},  // 216 (BGA 217)
    {144, kCardVertical},  // 217 (BGA 218)
    {145, kCardVertical},  // 218 (BGA 219)
    {146, kCardVertical},  // 219 (BGA 220)
    {147, kCardVertical},  // 220 (BGA 221)
    {148, kCardHorizontal},  // 221 (BGA 222)
    {149, kCardHorizontal},  // 222 (BGA 223)
    {150, kCardHorizontal},  // 223 (BGA 224)
    {151, kCardHorizontal},  // 224 (BGA 225)
    {152, kCardHorizontal},  // 225 (BGA 226)
    {153, kCardHorizontal},  // 226 (BGA 227)
    {154, kCardHorizontal},  // 227 (BGA 228)
    {155, kCardHorizontal},  // 228 (BGA 229)
    {156, kCardHorizontal},  // 229 (BGA 230)
    {157, kCardHorizontal},  // 230 (BGA 231)
    {158, kCardHorizontal},  // 231 (BGA 232)
    {159, kCardHorizontal},  // 232 (BGA 233)
}};

}  // namespace board_ai::forestshuffle
