#pragma once

#include <array>
#include <cstdint>

namespace board_ai::tickettoride {

constexpr int kNumPlayers = 2;
constexpr int kNumCities = 36;
constexpr int kNumRoutes = 90;       // 56 single + 10 double-gray (merged in 2p) + 12*2 distinct-color doubles
constexpr int kNumTickets = 30;      // Base USA edition destination tickets
constexpr int kNumColors = 8;        // 0..7 standard colors
constexpr int kColorWild = 8;        // Locomotive (wild)
constexpr int kColorGray = 9;        // Gray route (any single color + wilds)
constexpr int kNumCardTypes = 9;     // 0..7 colors + 8 wild
constexpr int kNumFaceUp = 5;
constexpr int kTrainDeckSize = 110;  // 8 * 12 + 14 wilds
constexpr int kInitialTrains = 45;
constexpr int kInitialHandSize = 4;
constexpr int kInitialTicketsDealt = 3;
constexpr int kInitialTicketsMinKeep = 2;
constexpr int kMidgameTicketsDealt = 3;
constexpr int kMidgameTicketsMinKeep = 1;
constexpr int kEndTriggerTrains = 2;
constexpr int kLongestPathBonus = 10;
constexpr int kMaxRouteLen = 6;

// Color IDs (match official USA train car cards).
constexpr int kColPink = 0;
constexpr int kColWhite = 1;
constexpr int kColBlue = 2;
constexpr int kColYellow = 3;
constexpr int kColOrange = 4;
constexpr int kColBlack = 5;
constexpr int kColRed = 6;
constexpr int kColGreen = 7;

constexpr std::array<int, kNumCardTypes> kTotalCardsPerType = {
    12, 12, 12, 12, 12, 12, 12, 12, 14,
};

constexpr std::array<int, kMaxRouteLen + 1> kRoutePoints = {0, 1, 2, 4, 7, 10, 15};

constexpr std::array<const char*, kNumCardTypes + 1> kColorNames = {
    "pink", "white", "blue", "yellow", "orange", "black", "red", "green", "wild", "gray",
};

// Game phases.
constexpr std::int8_t kPhaseInitTickets = 0;    // Simultaneous secret initial ticket selection (before turn order!)
constexpr std::int8_t kPhaseMainTurn = 1;       // Normal turn start: draw card / claim route / draw tickets
constexpr std::int8_t kPhaseDrawSecond = 2;     // Drawing 2nd train card (no face-up wild allowed)
constexpr std::int8_t kPhaseChoosePayment = 3;  // Choosing (color, wilds) payment for pending_route
constexpr std::int8_t kPhaseKeepTickets = 4;    // Choosing >=1 of drawn mid-game destination tickets

// Action space (158 actions total):
//   [0, 8]     Draw face-up train card of color c (0..7 color, 8 wild)
//   [9]        Draw blind train card from deck
//   [10]       Draw destination tickets (up to 3)
//   [11, 100]  Claim route r = action - 11  (r in 0..89)
//   [101, 148] Pay with primary color c in 0..7 and w in 0..5 wilds: action = 101 + c * 6 + w
//   [149]      Pay with all wilds (0 primary color cards + len(r) wilds)
//   [150, 156] Keep destination tickets subset mask = (action - 150) + 1  (mask in 1..7)
//   [157]      Pass (legal only in degenerate case where no other action is legal)
constexpr int kActDrawFaceUpBase = 0;
constexpr int kActDrawBlind = 9;
constexpr int kActDrawTickets = 10;
constexpr int kActClaimRouteBase = 11;
constexpr int kActPayColorWildBase = 101;
constexpr int kActPayAllWild = 149;
constexpr int kActKeepMaskBase = 150;
constexpr int kActPass = 157;
constexpr int kActionSpace = 158;

// Public action sentinel for hidden ticket-keep choices (outside action space).
constexpr int kHiddenCommitAction = kActionSpace;

inline constexpr int make_pay_action(int color, int wilds) {
  return (color == kColorWild) ? kActPayAllWild : (kActPayColorWildBase + color * 6 + wilds);
}

inline constexpr int make_keep_mask_action(int mask) { return kActKeepMaskBase + (mask - 1); }

struct CityDef {
  int id;
  const char* name;
  float x;  // Normalized map x in [0, 1] (west -> east)
  float y;  // Normalized map y in [0, 1] (south -> north)
};

struct RouteDef {
  int id;
  int city_a;
  int city_b;
  int length;
  int color;          // 0..7 specific color, 9 gray
  int twin_route;     // -1 if single or merged double-gray; else partner route id in 0..89
  bool is_double_gray;  // True for the 10 double-gray pairs (1 usable in 2p)
};

struct TicketDef {
  int id;
  int city_a;
  int city_b;
  int points;
};

extern const std::array<CityDef, kNumCities> kCities;
extern const std::array<RouteDef, kNumRoutes> kRoutes;
extern const std::array<TicketDef, kNumTickets> kTickets;

// Precomputed unweighted/weighted adjacency and all-pairs shortest distances (in trains).
struct MapTopology {
  std::array<std::array<int, 16>, kNumCities> adj_routes{};
  std::array<int, kNumCities> adj_count{};
  std::array<std::array<int, kNumCities>, kNumCities> base_dist{};
  std::array<int, kNumColors + 1> total_color_spaces{};  // 0..7 colors, 8 = gray
  std::array<int, kNumCities> total_city_degree{};       // Unique physical connections per city
};

const MapTopology& map_topology();

}  // namespace board_ai::tickettoride
