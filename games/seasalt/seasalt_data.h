#pragma once

#include <array>
#include <cstdint>

namespace board_ai::seasalt {

constexpr int kNumPlayers = 2;
constexpr int kTargetScore = 40;
constexpr int kMaxPlies = 400;

constexpr int kNumCards = 66;
constexpr int kNumBaseCards = 58;       // 0..57
constexpr int kNumColors = 11;
constexpr int kNumCardKinds = 19;
constexpr int kNumArchetypes = 54;
constexpr int kNumBaseArchetypes = 46;  // 0..45; Extra Salt archs are 46..53
constexpr int kNumEvents = 12;
constexpr int kNumDuos = 101;

// Card kinds (exact BGA category*10 + family == HullQin kind).
constexpr int kKindMermaid = 10;
constexpr int kKindCrab = 21;
constexpr int kKindBoat = 22;
constexpr int kKindFish = 23;
constexpr int kKindSwimmer = 24;
constexpr int kKindShark = 25;
constexpr int kKindJellyfish = 26;
constexpr int kKindLobster = 27;
constexpr int kKindShell = 31;
constexpr int kKindOctopus = 32;
constexpr int kKindPenguin = 33;
constexpr int kKindSailor = 34;
constexpr int kKindLighthouse = 41;
constexpr int kKindShoalFish = 42;
constexpr int kKindPenguinColony = 43;
constexpr int kKindCaptain = 44;
constexpr int kKindCastCrabs = 45;
constexpr int kKindStarfish = 51;
constexpr int kKindSeahorse = 52;

// Archetype offsets for special subgroups.
constexpr int kMermaidArch = 0;
constexpr int kFirstShellArch = 26;  // 26..31 (6 Shells)
constexpr int kNumShellArchs = 6;
constexpr int kFirstStarfishArch = 50;  // 50..52 (3 Starfish)
constexpr int kNumStarfishArchs = 3;
constexpr int kSeahorseArch = 53;

// Extra Pepper Event IDs (1..12).
constexpr int kEventHermitCrab = 1;
constexpr int kEventSunfish = 2;
constexpr int kEventWaterRodeo = 3;
constexpr int kEventDanceShells = 4;
constexpr int kEventKraken = 5;
constexpr int kEventTornado = 6;
constexpr int kEventDanceMermaids = 7;
constexpr int kEventTreasureChest = 8;
constexpr int kEventDiodonFish = 9;
constexpr int kEventAngelfish = 10;
constexpr int kEventDolphins = 11;
constexpr int kEventCoralReef = 12;

enum SeaSaltPhase : std::int8_t {
  kPhaseDraw = 0,
  kPhaseKeepDrawn = 1,
  kPhaseDiscardDrawn = 2,
  kPhasePlay = 3,
  kPhaseTrioDuo = 4,
  kPhaseCrabPile = 5,
  kPhaseCrabCard = 6,
  kPhaseSwapTake = 7,
  kPhaseSwapGive = 8,
  kPhaseStealPair = 9,
  kPhaseAngelfish = 10,
  kPhaseMermaids = 11,
  kPhaseKeepEvent = 12,
};

enum PendingEffect : std::int8_t {
  kEffNone = 0,
  kEffDraw = 1,
  kEffLobster = 2,
  kEffCrab = 3,
  kEffHermit = 4,
};

enum EndAction : std::int8_t {
  kEndTurn = 0,
  kEndBoat = 1,
  kEndStop = 2,
  kEndLastChance = 3,
  kEndBgaResumePlay = 4,  // Supports BGA post-draw Angelfish snapshot
};

enum Announcement : std::int8_t {
  kAnnNone = 0,
  kAnnStop = 1,
  kAnnLastChance = 2,
  kAnnEmpty = 3,
  kAnnMermaids = 4,
};

// Action Space (554 non-overlapping phase-specific actions).
constexpr int kActDrawDeck = 0;
constexpr int kActTakeDiscard0 = 1;
constexpr int kActTakeDiscard1 = 2;
constexpr int kActKeepDrawnBase = 3;          // 3..56   (54)
constexpr int kActDiscardPile0 = 57;
constexpr int kActDiscardPile1 = 58;
constexpr int kActPlayDuoBase = 59;           // 59..159 (101)
constexpr int kActStartTrioBase = 160;        // 160..162 (3: arch 50..52)
constexpr int kActPlaceShieldBase = 163;      // 163..168 (6: arch 26..31)
constexpr int kActEndTurn = 169;
constexpr int kActCallStop = 170;
constexpr int kActCallLastChance = 171;
constexpr int kActWinMermaids = 172;
constexpr int kActPlayTrioDuoBase = 173;      // 173..273 (101)
constexpr int kActCrabPile0 = 274;
constexpr int kActCrabPile1 = 275;
constexpr int kActCrabTakeArchBase = 276;     // 276..329 (54)
constexpr int kActSwapPass = 330;
constexpr int kActSwapTakeArchBase = 331;     // 331..384 (54)
constexpr int kActSwapGiveArchBase = 385;     // 385..438 (54)
constexpr int kActStealDuoBase = 439;         // 439..539 (101)
constexpr int kActAngelfishPile0 = 540;
constexpr int kActAngelfishPile1 = 541;
constexpr int kActKeepEventBase = 542;        // 542..553 (12: event 1..12)
constexpr int kActionSpace = 554;

struct CardArchetypeInfo {
  int arch_id;
  int kind;
  int color;
  int copies;
  const char* name;
};

struct DuoInfo {
  int duo_id;
  std::int8_t arch1;
  std::int8_t arch2;
  bool requires_water_rodeo;
};

struct EventInfo {
  int event_id;
  bool award_high;  // true = '+' / 'top' / 'high'; false = '-' / 'bottom' / 'low'
  const char* name;
};

extern const std::array<CardArchetypeInfo, kNumArchetypes> kArchetypes;
extern const std::array<std::int8_t, kNumCards> kCardIdToArch;  // HQ id 0..65 -> arch 0..53
extern const std::array<const char*, kNumColors> kColorNames;
extern const std::array<EventInfo, kNumEvents + 1> kEvents;     // 1-indexed 1..12

inline bool is_extra_salt_arch(int arch) { return arch >= kNumBaseArchetypes; }
inline bool is_extra_salt_card(int cid) { return cid >= kNumBaseCards; }
inline int active_num_cards(bool extra_salt) { return extra_salt ? kNumCards : kNumBaseCards; }
inline int active_arch_copies(int arch, bool extra_salt) {
  if (arch < 0 || arch >= kNumArchetypes) return 0;
  if (!extra_salt && arch >= kNumBaseArchetypes) return 0;
  return kArchetypes[static_cast<std::size_t>(arch)].copies;
}
inline bool is_extra_salt_kind(int kind) {
  return kind == kKindJellyfish || kind == kKindLobster || kind == kKindCastCrabs ||
         kind == kKindStarfish || kind == kKindSeahorse;
}

const std::array<DuoInfo, kNumDuos>& all_duos();
int find_duo_id(int arch1, int arch2);
int find_archetype(int kind, int color);
int kind_to_rel_id(int kind);
bool is_collector_for_dolphins(int arch);

}  // namespace board_ai::seasalt
