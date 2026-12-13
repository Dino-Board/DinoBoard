#include "seasalt_data.h"

#include <algorithm>
#include <stdexcept>

namespace board_ai::seasalt {

const std::array<const char*, kNumColors> kColorNames = {{
    "white", "dark_blue", "light_blue", "black", "yellow", "light_green",
    "purple", "light_grey", "light_orange", "light_pink", "orange",
}};

const std::array<CardArchetypeInfo, kNumArchetypes> kArchetypes = {{
    {0, kKindMermaid, 0, 4, "mermaid_white"},
    {1, kKindCrab, 1, 2, "crab_dark_blue"},
    {2, kKindCrab, 2, 2, "crab_light_blue"},
    {3, kKindCrab, 3, 1, "crab_black"},
    {4, kKindCrab, 4, 2, "crab_yellow"},
    {5, kKindCrab, 5, 1, "crab_light_green"},
    {6, kKindCrab, 7, 1, "crab_light_grey"},
    {7, kKindBoat, 1, 2, "boat_dark_blue"},
    {8, kKindBoat, 2, 2, "boat_light_blue"},
    {9, kKindBoat, 3, 2, "boat_black"},
    {10, kKindBoat, 4, 2, "boat_yellow"},
    {11, kKindFish, 1, 2, "fish_dark_blue"},
    {12, kKindFish, 2, 1, "fish_light_blue"},
    {13, kKindFish, 3, 2, "fish_black"},
    {14, kKindFish, 4, 1, "fish_yellow"},
    {15, kKindFish, 5, 1, "fish_light_green"},
    {16, kKindSwimmer, 1, 1, "swimmer_dark_blue"},
    {17, kKindSwimmer, 2, 1, "swimmer_light_blue"},
    {18, kKindSwimmer, 3, 1, "swimmer_black"},
    {19, kKindSwimmer, 4, 1, "swimmer_yellow"},
    {20, kKindSwimmer, 8, 1, "swimmer_light_orange"},
    {21, kKindShark, 1, 1, "shark_dark_blue"},
    {22, kKindShark, 2, 1, "shark_light_blue"},
    {23, kKindShark, 3, 1, "shark_black"},
    {24, kKindShark, 5, 1, "shark_light_green"},
    {25, kKindShark, 6, 1, "shark_purple"},
    {26, kKindShell, 1, 1, "shell_dark_blue"},
    {27, kKindShell, 2, 1, "shell_light_blue"},
    {28, kKindShell, 3, 1, "shell_black"},
    {29, kKindShell, 4, 1, "shell_yellow"},
    {30, kKindShell, 5, 1, "shell_light_green"},
    {31, kKindShell, 7, 1, "shell_light_grey"},
    {32, kKindOctopus, 2, 1, "octopus_light_blue"},
    {33, kKindOctopus, 4, 1, "octopus_yellow"},
    {34, kKindOctopus, 5, 1, "octopus_light_green"},
    {35, kKindOctopus, 6, 1, "octopus_purple"},
    {36, kKindOctopus, 7, 1, "octopus_light_grey"},
    {37, kKindPenguin, 6, 1, "penguin_purple"},
    {38, kKindPenguin, 8, 1, "penguin_light_orange"},
    {39, kKindPenguin, 9, 1, "penguin_light_pink"},
    {40, kKindSailor, 9, 1, "sailor_light_pink"},
    {41, kKindSailor, 10, 1, "sailor_orange"},
    {42, kKindLighthouse, 6, 1, "lighthouse_purple"},
    {43, kKindShoalFish, 7, 1, "shoal_fish_light_grey"},
    {44, kKindPenguinColony, 5, 1, "penguin_colony_light_green"},
    {45, kKindCaptain, 8, 1, "captain_light_orange"},
    {46, kKindJellyfish, 6, 1, "jellyfish_purple"},
    {47, kKindJellyfish, 9, 1, "jellyfish_light_pink"},
    {48, kKindLobster, 3, 1, "lobster_black"},
    {49, kKindCastCrabs, 5, 1, "cast_crabs_light_green"},
    {50, kKindStarfish, 1, 1, "starfish_dark_blue"},
    {51, kKindStarfish, 2, 1, "starfish_light_blue"},
    {52, kKindStarfish, 4, 1, "starfish_yellow"},
    {53, kKindSeahorse, 0, 1, "seahorse_white"},
}};

const std::array<std::int8_t, kNumCards> kCardIdToArch = {{
    0,  0,  0,  0,  1,  1,  2,  2,  3,  4,  4,  5,  6,  7,  7,  8,  8,
    9,  9,  10, 10, 11, 11, 12, 13, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
}};

const std::array<EventInfo, kNumEvents + 1> kEvents = {{
    {0, false, "none"},
    {1, false, "hermit_crab"},
    {2, false, "sunfish"},
    {3, false, "water_rodeo"},
    {4, false, "dance_of_shells"},
    {5, true, "kraken"},
    {6, true, "tornado"},
    {7, false, "dance_of_mermaids"},
    {8, true, "treasure_chest"},
    {9, true, "diodon_fish"},
    {10, false, "angelfish"},
    {11, false, "dolphins"},
    {12, false, "coral_reef"},
}};

namespace {

struct DuoTableBundle {
  std::array<DuoInfo, kNumDuos> duos{};
  std::array<std::array<int, kNumArchetypes>, kNumArchetypes> lookup{};
};

const DuoTableBundle& duo_bundle() {
  static const DuoTableBundle b = []() {
    DuoTableBundle res;
    for (auto& row : res.lookup) row.fill(-1);
    int idx = 0;
    for (int i = 0; i < kNumArchetypes; ++i) {
      for (int j = i; j < kNumArchetypes; ++j) {
        if (i == j && kArchetypes[static_cast<std::size_t>(i)].copies < 2) continue;
        int k1 = kArchetypes[static_cast<std::size_t>(i)].kind;
        int k2 = kArchetypes[static_cast<std::size_t>(j)].kind;
        if (k1 > k2) std::swap(k1, k2);
        const bool base_ok = (k1 == kKindCrab && k2 == kKindCrab) ||
                             (k1 == kKindBoat && k2 == kKindBoat) ||
                             (k1 == kKindFish && k2 == kKindFish) ||
                             (k1 == kKindSwimmer && k2 == kKindShark) ||
                             (k1 == kKindSwimmer && k2 == kKindJellyfish) ||
                             (k1 == kKindCrab && k2 == kKindLobster);
        const bool rodeo_ok = (k1 == kKindSwimmer && k2 == kKindSwimmer) ||
                              (k1 == kKindShark && k2 == kKindShark);
        if (!base_ok && !rodeo_ok) continue;
        res.duos[static_cast<std::size_t>(idx)] = {
            idx, static_cast<std::int8_t>(i), static_cast<std::int8_t>(j), rodeo_ok};
        res.lookup[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = idx;
        res.lookup[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = idx;
        ++idx;
      }
    }
    if (idx != kNumDuos) {
      throw std::logic_error("seasalt: unexpected duo count");
    }
    return res;
  }();
  return b;
}

}  // namespace

const std::array<DuoInfo, kNumDuos>& all_duos() { return duo_bundle().duos; }

int find_duo_id(int arch1, int arch2) {
  if (arch1 < 0 || arch1 >= kNumArchetypes || arch2 < 0 || arch2 >= kNumArchetypes) {
    return -1;
  }
  return duo_bundle().lookup[static_cast<std::size_t>(arch1)][static_cast<std::size_t>(arch2)];
}

int find_archetype(int kind, int color) {
  for (int i = 0; i < kNumArchetypes; ++i) {
    if (kArchetypes[static_cast<std::size_t>(i)].kind == kind &&
        kArchetypes[static_cast<std::size_t>(i)].color == color) {
      return i;
    }
  }
  return -1;
}

int kind_to_rel_id(int kind) {
  switch (kind) {
    case kKindMermaid: return 1;
    case kKindCrab: return 2;
    case kKindBoat: return 3;
    case kKindFish: return 4;
    case kKindSwimmer: return 5;
    case kKindShark: return 6;
    case kKindJellyfish: return 7;
    case kKindLobster: return 8;
    case kKindShell: return 9;
    case kKindOctopus: return 10;
    case kKindPenguin: return 11;
    case kKindSailor: return 12;
    case kKindLighthouse: return 13;
    case kKindShoalFish: return 14;
    case kKindPenguinColony: return 15;
    case kKindCaptain: return 16;
    case kKindCastCrabs: return 17;
    case kKindStarfish: return 18;
    case kKindSeahorse: return 19;
    default: return 0;
  }
}

bool is_collector_for_dolphins(int arch) {
  if (arch < 0 || arch >= kNumArchetypes) return false;
  const int k = kArchetypes[static_cast<std::size_t>(arch)].kind;
  return k == kKindShell || k == kKindOctopus || k == kKindPenguin ||
         k == kKindSailor || k == kKindSeahorse;
}

}  // namespace board_ai::seasalt
