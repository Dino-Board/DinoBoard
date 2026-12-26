#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace board_ai::brasslancashire {

// ---- Core Roxley 2018 Brass: Lancashire constants --------------------------------------------
constexpr int kMinPlayers = 2;
constexpr int kMaxPlayers = 4;
constexpr int kMaxDeckSize = 64;          // 4p full Roxley 2018 deck (66 minus 2 '[!]' alt-2p cards)
constexpr int kNumCardTypes = 24;         // 0..18 location cards (19 cities), 19..23 industry cards (5)
constexpr int kHandSize = 8;
constexpr int kLinksPerPlayer = 14;
constexpr int kInitialMoney = 30;
constexpr int kInitialIncomeSpace = 10;   // space 10 -> income level 0
constexpr int kMaxIncomeSpace = 99;
constexpr int kMinIncomeLevel = -10;
constexpr int kMaxIncomeLevel = 30;
constexpr int kCanalLinkCost = 3;
constexpr int kRailLinkCost = 5;
constexpr int kRailDoubleLinkCost = 15;
constexpr int kRailSecondLinkExtraCost = 10;  // 15 - 5

// ---- Player-count-dependent compile-time configuration (2p / 3p / 4p) ------------------------
template <int NPlayers>
struct BrassLancashireConfig {
  static_assert(NPlayers >= kMinPlayers && NPlayers <= kMaxPlayers,
                "Brass: Lancashire supports 2 to 4 players.");
  static constexpr int kPlayers = NPlayers;
  static constexpr int kDeckSize = (NPlayers == 2 ? 40 : (NPlayers == 3 ? 54 : 64));
  static constexpr int kRoundsPerEra = (NPlayers == 2 ? 10 : (NPlayers == 3 ? 9 : 8));
  // Canal Era: 1 card per player under Stephenson's Rocket Deck tile (unused in Canal Era).
  static constexpr int kCanalUnderDeckCount = NPlayers;
  // Rail Era: Nathan Rothschild Deck tile sits above the bottom 2*NPlayers cards of the draw deck.
  // Loans are allowed in Rail Era while deck_at_round_start >= 2*NPlayers (i.e. rounds 1..kRoundsPerEra-4).
  static constexpr int kRailRothschildCount = 2 * NPlayers;
  static constexpr int kLastRailLoanRound = kRoundsPerEra - 4;  // 2p: 6, 3p: 5, 4p: 4
  static constexpr int kNumDcmTiles = (NPlayers == 2 ? 8 : (NPlayers == 3 ? 10 : 12));
};

// ---- Eras ------------------------------------------------------------------------------------
enum Era : std::int8_t {
  kEraCanal = 0,
  kEraRail = 1,
};

// ---- Industries (5 total, order matches brass-bot data.py INDUSTRIES) ------------------------
enum Industry : std::int8_t {
  kIndCottonMill = 0,
  kIndPort = 1,
  kIndShipyard = 2,
  kIndIronWorks = 3,
  kIndCoalMine = 4,
  kNumIndustries = 5,
};

constexpr int kNumTileLevelSlots = 5;  // Direct level index 0..4 (Shipyard uses 0..2; others 1..4)

constexpr std::uint8_t ind_bit(int ind) { return static_cast<std::uint8_t>(1u << ind); }
constexpr bool is_resource_industry(int ind) {
  return ind == kIndIronWorks || ind == kIndCoalMine;
}

// ---- Locations (25 total: 0..18 buildable cities, 19..24 external locations) -----------------
// Exact order matches brass-bot MAPS['full'].all_locations = [*locations, *external].
enum LocationId : std::int8_t {
  // 19 Cities (0..18)
  kLocBarrowInFurness = 0,
  kLocLancaster = 1,
  kLocFleetwood = 2,
  kLocPreston = 3,
  kLocBlackburn = 4,
  kLocBurnley = 5,
  kLocColne = 6,
  kLocBury = 7,
  kLocRochdale = 8,
  kLocOldham = 9,
  kLocWigan = 10,
  kLocBolton = 11,
  kLocManchester = 12,
  kLocStockport = 13,
  kLocMacclesfield = 14,
  kLocWarrington = 15,      // Display: "Warrington & Runcorn"; brass-bot key: "Warrington"
  kLocLiverpool = 16,
  kLocBirkenhead = 17,
  kLocEllesmerePort = 18,
  // 6 External locations (19..24)
  kLocScotland = 19,
  kLocYorkshire = 20,
  kLocBlackpool = 21,
  kLocSouthport = 22,
  kLocNorthwich = 23,
  kLocTheMidlands = 24,
  kNumLocations = 25,
};

constexpr int kNumCities = 19;          // 0..18
constexpr int kFirstExternalLoc = 19;
constexpr int kNumExternalLocs = 6;     // 19..24
constexpr int kNumBoardSlots = 43;      // Exact sum of building spaces across all 19 cities on Full Map
constexpr int kNumLinks = 36;           // 1 canal-only + 13 rail-only + 22 canal+rail

constexpr bool is_city_loc(int loc) { return loc >= 0 && loc < kNumCities; }
constexpr bool is_external_loc(int loc) { return loc >= kFirstExternalLoc && loc < kNumLocations; }

struct LocationSpec {
  std::int8_t id;
  const char* name;          // Exact brass-bot key (e.g. "Warrington")
  const char* display_name;  // Full printed board name (e.g. "Warrington & Runcorn")
  bool is_city;
  bool is_external_market;   // Printed '<->' trade icon (Scotland, Yorkshire, The Midlands)
  std::int8_t printed_link_vp;
  std::int8_t slot_start;    // Start index in kBoardSlots [0..42], or -1 for external
  std::int8_t slot_count;    // Number of building slots in city (0 for external)
};

constexpr std::array<LocationSpec, kNumLocations> kLocations = {{
    {kLocBarrowInFurness, "Barrow-in-Furness", "Barrow-in-Furness",    true,  false, 0,  0, 2},
    {kLocLancaster,       "Lancaster",         "Lancaster",            true,  false, 0,  2, 2},
    {kLocFleetwood,       "Fleetwood",         "Fleetwood",            true,  false, 0,  4, 1},
    {kLocPreston,         "Preston",           "Preston",              true,  false, 0,  5, 3},
    {kLocBlackburn,       "Blackburn",         "Blackburn",            true,  false, 0,  8, 3},
    {kLocBurnley,         "Burnley",           "Burnley",              true,  false, 0, 11, 2},
    {kLocColne,           "Colne",             "Colne",                true,  false, 0, 13, 2},
    {kLocBury,            "Bury",              "Bury",                 true,  false, 0, 15, 2},
    {kLocRochdale,        "Rochdale",          "Rochdale",             true,  false, 0, 17, 3},
    {kLocOldham,          "Oldham",            "Oldham",               true,  false, 0, 20, 2},
    {kLocWigan,           "Wigan",             "Wigan",                true,  false, 0, 22, 2},
    {kLocBolton,          "Bolton",            "Bolton",               true,  false, 0, 24, 3},
    {kLocManchester,      "Manchester",        "Manchester",           true,  false, 0, 27, 4},
    {kLocStockport,       "Stockport",         "Stockport",            true,  false, 0, 31, 2},
    {kLocMacclesfield,    "Macclesfield",      "Macclesfield",         true,  false, 0, 33, 2},
    {kLocWarrington,      "Warrington",        "Warrington & Runcorn", true,  false, 0, 35, 2},
    {kLocLiverpool,       "Liverpool",         "Liverpool",            true,  false, 0, 37, 4},
    {kLocBirkenhead,      "Birkenhead",        "Birkenhead",           true,  false, 0, 41, 1},
    {kLocEllesmerePort,   "Ellesmere Port",    "Ellesmere Port",       true,  false, 0, 42, 1},
    // External locations (printed 2 Link VP each; Scotland, Yorkshire, The Midlands have trade '<->')
    {kLocScotland,        "Scotland",          "Scotland",             false, true,  2, -1, 0},
    {kLocYorkshire,       "Yorkshire",         "Yorkshire",            false, true,  2, -1, 0},
    {kLocBlackpool,       "Blackpool",         "Blackpool",            false, false, 2, -1, 0},
    {kLocSouthport,       "Southport",         "Southport",            false, false, 2, -1, 0},
    {kLocNorthwich,       "Northwich",         "Northwich",            false, false, 2, -1, 0},
    {kLocTheMidlands,     "The Midlands",      "The Midlands",         false, true,  2, -1, 0},
}};

constexpr std::uint32_t kExternalTradeLocsMask =
    (1u << kLocScotland) | (1u << kLocYorkshire) | (1u << kLocTheMidlands);

// ---- Multi-step Orthogonal Atomic Action Space (128 actions, 8-aligned, zero ID overlap) -----
//   [0..11]    Macro & sub-action controls (12 slots):
//                0 = Build (single-card build, 1 action)
//                1 = DoubleBuild (2-card wild location build anywhere, 2 actions)
//                2 = Network (1 canal or 1..2 rails)
//                3 = Develop (1..2 tiles from mat)
//                4 = Sell (sell >=1 unflipped cotton mills)
//                5 = Loan10 (£10, -1 income level)
//                6 = Loan20 (£20, -2 income levels)
//                7 = Loan30 (£30, -3 income levels)
//                8 = Pass (discard 1 card, skip 1 action)
//                9 = SellToDistantMarket (target Distant Cotton Market for selected cotton mill)
//               10 = FinishSubAction (stop optional 2nd rail link, 2nd develop, or additional mill sales)
//               11 = Reserved control slot (unused)
//   [12..35]   CardType choice (0..23): Build card, DoubleBuild card 1 & 2, fuel card discard
//   [36..78]   BoardSlot choice (0..42): Build slot, Sell mill slot, Sell Port slot,
//                                        equidistant Coal Mine slot, Iron Works slot, Shortfall sell slot
//   [79..114]  Link choice (0..35): Network 1st link (canal/rail) or 2nd rail link
//   [115..119] Industry choice (0..4): Build industry on multi-industry slot, Develop 1st & 2nd industry
//   [120..127] Alignment padding (unused, pads kActionSpace to 128)
constexpr int kActBuild = 0;
constexpr int kActDoubleBuild = 1;
constexpr int kActNetwork = 2;
constexpr int kActDevelop = 3;
constexpr int kActSell = 4;
constexpr int kActLoan10 = 5;
constexpr int kActLoan20 = 6;
constexpr int kActLoan30 = 7;
constexpr int kActPass = 8;
constexpr int kActSellToDistantMarket = 9;
constexpr int kActFinishSubAction = 10;
constexpr int kActReservedCtrl = 11;

constexpr int kActCardBase = 12;              // 12..35 (24 CardTypes)
constexpr int kActSlotBase = 36;              // 36..78 (43 BoardSlots)
constexpr int kActLinkBase = 79;              // 79..114 (36 Links)
constexpr int kActIndBase = 115;              // 115..119 (5 Industries)
constexpr int kActPadBase = 120;              // 120..127 (8 padding slots)
constexpr int kActionSpace = 128;

static_assert(kActCardBase + kNumCardTypes == kActSlotBase);
static_assert(kActSlotBase + kNumBoardSlots == kActLinkBase);
static_assert(kActLinkBase + kNumLinks == kActIndBase);
static_assert(kActIndBase + kNumIndustries == kActPadBase);
static_assert(kActionSpace % 8 == 0);

constexpr bool is_loan_action(int act) {
  return act >= kActLoan10 && act <= kActLoan30;
}
constexpr int loan_action_levels(int act) {
  return (act - kActLoan10) + 1;  // 1, 2, or 3
}
constexpr int loan_action_amount(int act) {
  return loan_action_levels(act) * 10;  // 10, 20, or 30
}

// ---- Income Track (spaces 0..99 -> income level -10..+30) ------------------------------------
constexpr int income_level(int space) {
  if (space <= 10) return space - 10;
  if (space <= 30) return 1 + (space - 11) / 2;
  if (space <= 60) return 11 + (space - 31) / 3;
  const int lv = 21 + (space - 61) / 4;
  return lv < kMaxIncomeLevel ? lv : kMaxIncomeLevel;
}

constexpr int highest_space_of_level(int level) {
  if (level <= kMinIncomeLevel) return 0;
  if (level <= 0) return level + 10;
  if (level <= 10) return 10 + 2 * level;
  if (level <= 20) return 30 + 3 * (level - 10);
  if (level <= 29) return 60 + 4 * (level - 20);
  return kMaxIncomeSpace;
}

constexpr int loan_target_income_space(int current_space, int levels_dropped) {
  return highest_space_of_level(income_level(current_space) - levels_dropped);
}

constexpr int spaces_to_next_income_level(int space) {
  const int lv = income_level(space);
  if (lv >= kMaxIncomeLevel) return 0;
  return highest_space_of_level(lv) + 1 - space;
}

// Exact hypergeometric probability P(at least 1 opponent holds >=1 copy of a card type),
// given `total_unseen` (U), `unseen_type` (u), and total opponent hand cards `opp_hands` (H_opp).
// When deck_size + under_deck_size == 0 (U == H_opp), smoothly collapses to exact 0.0 or 1.0!
inline float prob_any_opp_holds(int total_unseen, int unseen_type, int opp_hands) {
  if (total_unseen <= 0 || unseen_type <= 0 || opp_hands <= 0) return 0.0f;
  if (opp_hands > total_unseen - unseen_type) return 1.0f;
  double prob_none = 1.0;
  for (int i = 0; i < unseen_type; ++i) {
    prob_none *= static_cast<double>(total_unseen - opp_hands - i) /
                 static_cast<double>(total_unseen - i);
  }
  const double p = 1.0 - prob_none;
  return static_cast<float>(p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p));
}

// ---- Coal & Iron Markets (each 8 spaces [1,1,2,2,3,3,4,4], initial 8 full, empty £5) ---------
constexpr int kMarketCap = 8;
constexpr int kCoalMarketCap = kMarketCap;
constexpr int kCoalMarketInit = 8;
constexpr int kCoalEmptyPrice = 5;
constexpr std::array<int, kCoalMarketCap> kCoalMarketPrices = {1, 1, 2, 2, 3, 3, 4, 4};

constexpr int kIronMarketCap = kMarketCap;
constexpr int kIronMarketInit = 8;
constexpr int kIronEmptyPrice = 5;
constexpr std::array<int, kIronMarketCap> kIronMarketPrices = {1, 1, 2, 2, 3, 3, 4, 4};

constexpr int coal_buy_price(int held) {
  return held > 0 ? kCoalMarketPrices[static_cast<std::size_t>(kCoalMarketCap - held)]
                  : kCoalEmptyPrice;
}
constexpr int iron_buy_price(int held) {
  return held > 0 ? kIronMarketPrices[static_cast<std::size_t>(kIronMarketCap - held)]
                  : kIronEmptyPrice;
}
constexpr int market_buy_cost(int held, int count, int cap,
                              const std::array<int, kMarketCap>& prices, int empty_price) {
  int total = 0;
  const int first = cap - held;
  for (int k = 0; k < count; ++k) {
    total += (first + k < cap) ? prices[static_cast<std::size_t>(first + k)] : empty_price;
  }
  return total;
}
inline int coal_sell_revenue(int held, int cubes, int* out_placed) {
  int rev = 0, placed = 0;
  while (placed < cubes && held < kCoalMarketCap) {
    rev += kCoalMarketPrices[static_cast<std::size_t>(kCoalMarketCap - 1 - held)];
    ++held;
    ++placed;
  }
  if (out_placed) *out_placed = placed;
  return rev;
}
inline int iron_sell_revenue(int held, int cubes, int* out_placed) {
  int rev = 0, placed = 0;
  while (placed < cubes && held < kIronMarketCap) {
    rev += kIronMarketPrices[static_cast<std::size_t>(kIronMarketCap - 1 - held)];
    ++held;
    ++placed;
  }
  if (out_placed) *out_placed = placed;
  return rev;
}

// ---- Distant Cotton Market (track [3,3,2,2,1,1,0,0,-1], 8/10/12 tiles) ----------------------
constexpr int kDcmTrackSize = 9;    // 0..7 active income spaces, 8 = 'X' closed
constexpr int kDcmClosedPos = 8;
constexpr int kDcmMaxTiles = 12;
constexpr std::int8_t kDcmEmptySlot = 1;  // valid tiles are <= 0 (0, -1, -2, -3, -4)
constexpr std::array<int, kDcmTrackSize> kDcmTrack = {3, 3, 2, 2, 1, 1, 0, 0, -1};

constexpr std::array<std::int8_t, 8> kDcmTiles2p = {-1, -2, -2, -2, -3, -3, -3, -4};
constexpr std::array<std::int8_t, 10> kDcmTiles3p = {-1, -2, -2, -2, -3, -3, -3, -4, 0, -2};
constexpr std::array<std::int8_t, 12> kDcmTiles4p = {-1, -2, -2, -2, -3, -3, -3, -4, 0, -2, 0, -1};

template <int NPlayers>
constexpr std::array<std::int8_t, BrassLancashireConfig<NPlayers>::kNumDcmTiles> initial_dcm_tiles() {
  if constexpr (NPlayers == 2) return kDcmTiles2p;
  else if constexpr (NPlayers == 3) return kDcmTiles3p;
  else return kDcmTiles4p;
}

// ---- Industry Tile Specs (5 industries x direct level index 0..4, 37 tiles/player) -----------
struct TileSpec {
  std::int8_t level;
  std::int8_t count;
  bool can_build;
  bool canal_era;
  bool rail_era;
  std::int8_t cost;
  std::int8_t coal_req;
  std::int8_t iron_req;
  std::int8_t cubes;
  std::int8_t income;
  std::int8_t vp;
  std::int8_t link_dots;
  bool flip_on_build;
};

constexpr int kTilesPerPlayer = 37;
constexpr std::array<int, kNumIndustries> kIndustryMinLevel = {1, 1, 0, 1, 1};
constexpr std::array<int, kNumIndustries> kIndustryMaxLevel = {4, 4, 2, 4, 4};

constexpr std::array<std::array<TileSpec, kNumTileLevelSlots>, kNumIndustries> kTileSpecs = {{
    // 0: Cotton Mill (Lv1..4, 12 tiles)
    {{
        {0, 0, false, false, false,  0, 0, 0, 0, 0,  0, 0, false},
        {1, 3, true,  true,  false, 12, 0, 0, 0, 5,  5, 1, false},
        {2, 3, true,  true,  true,  14, 1, 0, 0, 4,  5, 1, false},
        {3, 3, true,  true,  true,  16, 1, 1, 0, 3,  9, 1, false},
        {4, 3, true,  true,  true,  18, 1, 1, 0, 2, 12, 1, false},
    }},
    // 1: Port (Lv1..4, 8 tiles)
    {{
        {0, 0, false, false, false, 0, 0, 0, 0, 0, 0, 0, false},
        {1, 2, true,  true,  false, 6, 0, 0, 0, 3, 2, 1, false},
        {2, 2, true,  true,  true,  7, 0, 0, 0, 3, 4, 1, false},
        {3, 2, true,  true,  true,  8, 0, 0, 0, 4, 6, 1, false},
        {4, 2, true,  true,  true,  9, 0, 0, 0, 4, 9, 1, false},
    }},
    // 2: Shipyard (Lv0 locked x2, Lv1 canal-only x2 flip-on-build, Lv2 rail-only x2 flip-on-build)
    {{
        {0, 2, false, false, false,  0, 0, 0, 0, 0,  0, 0, false},
        {1, 2, true,  true,  false, 16, 1, 1, 0, 2, 10, 1, true},
        {2, 2, true,  false, true,  25, 1, 1, 0, 1, 18, 1, true},
        {3, 0, false, false, false,  0, 0, 0, 0, 0,  0, 0, false},
        {4, 0, false, false, false,  0, 0, 0, 0, 0,  0, 0, false},
    }},
    // 3: Iron Works (Lv1..4, 4 tiles)
    {{
        {0, 0, false, false, false,  0, 0, 0, 0, 0, 0, 0, false},
        {1, 1, true,  true,  false,  5, 1, 0, 4, 3, 3, 1, false},
        {2, 1, true,  true,  true,   7, 1, 0, 4, 3, 5, 1, false},
        {3, 1, true,  true,  true,   9, 1, 0, 5, 2, 7, 1, false},
        {4, 1, true,  true,  true,  12, 1, 0, 6, 1, 9, 1, false},
    }},
    // 4: Coal Mine (Lv1..4, 7 tiles)
    {{
        {0, 0, false, false, false,  0, 0, 0, 0, 0, 0, 0, false},
        {1, 1, true,  true,  false,  5, 0, 0, 2, 4, 1, 1, false},
        {2, 2, true,  true,  true,   7, 0, 0, 3, 7, 2, 1, false},
        {3, 2, true,  true,  true,   8, 0, 1, 4, 6, 3, 1, false},
        {4, 2, true,  true,  true,  10, 0, 1, 5, 5, 4, 1, false},
    }},
}};

constexpr const TileSpec& tile_spec(int ind, int level) {
  return kTileSpecs[static_cast<std::size_t>(ind)][static_cast<std::size_t>(level)];
}
constexpr bool tile_buildable_in(const TileSpec& sp, int era) {
  if (!sp.can_build) return false;
  return era == kEraCanal ? sp.canal_era : sp.rail_era;
}

// ---- Board Slots (43 slots across 19 cities, matching brass-bot MAPS['full'].locations) ------
struct BoardSlotSpec {
  std::int8_t city;
  std::int8_t local_idx;
  std::uint8_t allowed_mask;
  bool is_single;
  std::int8_t ind0;
  std::int8_t ind1;
};

constexpr std::uint8_t kMCot  = ind_bit(kIndCottonMill);
constexpr std::uint8_t kMPort = ind_bit(kIndPort);
constexpr std::uint8_t kMShip = ind_bit(kIndShipyard);
constexpr std::uint8_t kMIron = ind_bit(kIndIronWorks);
constexpr std::uint8_t kMCoal = ind_bit(kIndCoalMine);

constexpr std::array<BoardSlotSpec, kNumBoardSlots> kBoardSlots = {{
    // 0..1: Barrow-in-Furness (2)
    {kLocBarrowInFurness, 0, kMShip,          true,  kIndShipyard,   -1},
    {kLocBarrowInFurness, 1, kMIron,          true,  kIndIronWorks,  -1},
    // 2..3: Lancaster (2)
    {kLocLancaster,       0, kMPort,          true,  kIndPort,       -1},
    {kLocLancaster,       1, kMCot | kMPort,  false, kIndCottonMill, kIndPort},
    // 4: Fleetwood (1)
    {kLocFleetwood,       0, kMPort,          true,  kIndPort,       -1},
    // 5..7: Preston (3)
    {kLocPreston,         0, kMCot | kMPort,  false, kIndCottonMill, kIndPort},
    {kLocPreston,         1, kMIron,          true,  kIndIronWorks,  -1},
    {kLocPreston,         2, kMPort,          true,  kIndPort,       -1},
    // 8..10: Blackburn (3)
    {kLocBlackburn,       0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocBlackburn,       1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocBlackburn,       2, kMIron,          true,  kIndIronWorks,  -1},
    // 11..12: Burnley (2)
    {kLocBurnley,         0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocBurnley,         1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    // 13..14: Colne (2)
    {kLocColne,           0, kMCot,           true,  kIndCottonMill, -1},
    {kLocColne,           1, kMCot,           true,  kIndCottonMill, -1},
    // 15..16: Bury (2)
    {kLocBury,            0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocBury,            1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    // 17..19: Rochdale (3)
    {kLocRochdale,        0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocRochdale,        1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocRochdale,        2, kMIron,          true,  kIndIronWorks,  -1},
    // 20..21: Oldham (2)
    {kLocOldham,          0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocOldham,          1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    // 22..23: Wigan (2)
    {kLocWigan,           0, kMCoal,          true,  kIndCoalMine,   -1},
    {kLocWigan,           1, kMCoal,          true,  kIndCoalMine,   -1},
    // 24..26: Bolton (3)
    {kLocBolton,          0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocBolton,          1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocBolton,          2, kMIron,          true,  kIndIronWorks,  -1},
    // 27..30: Manchester (4)
    {kLocManchester,      0, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocManchester,      1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocManchester,      2, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    {kLocManchester,      3, kMIron,          true,  kIndIronWorks,  -1},
    // 31..32: Stockport (2)
    {kLocStockport,       0, kMCot,           true,  kIndCottonMill, -1},
    {kLocStockport,       1, kMCot,           true,  kIndCottonMill, -1},
    // 33..34: Macclesfield (2)
    {kLocMacclesfield,    0, kMCot,           true,  kIndCottonMill, -1},
    {kLocMacclesfield,    1, kMCot,           true,  kIndCottonMill, -1},
    // 35..36: Warrington (2)
    {kLocWarrington,      0, kMPort,          true,  kIndPort,       -1},
    {kLocWarrington,      1, kMCot | kMCoal,  false, kIndCottonMill, kIndCoalMine},
    // 37..40: Liverpool (4)
    {kLocLiverpool,       0, kMPort,          true,  kIndPort,       -1},
    {kLocLiverpool,       1, kMPort,          true,  kIndPort,       -1},
    {kLocLiverpool,       2, kMShip,          true,  kIndShipyard,   -1},
    {kLocLiverpool,       3, kMPort,          true,  kIndPort,       -1},
    // 41: Birkenhead (1)
    {kLocBirkenhead,      0, kMShip,          true,  kIndShipyard,   -1},
    // 42: Ellesmere Port (1)
    {kLocEllesmerePort,   0, kMPort,          true,  kIndPort,       -1},
}};

// ---- Links (36 total: 1 canal-only, 13 rail-only, 22 canal+rail) ----------------------------
struct LinkSpec {
  std::int8_t a;
  std::int8_t b;
  bool canal;
  bool rail;
};

constexpr std::array<LinkSpec, kNumLinks> kLinks = {{
    {kLocBarrowInFurness, kLocLancaster,     false, true},   // 0
    {kLocScotland,        kLocLancaster,     false, true},   // 1
    {kLocLancaster,       kLocPreston,       true,  true},   // 2
    {kLocFleetwood,       kLocPreston,       true,  true},   // 3
    {kLocBlackpool,       kLocPreston,       false, true},   // 4
    {kLocPreston,         kLocSouthport,     false, true},   // 5
    {kLocPreston,         kLocWigan,         true,  true},   // 6
    {kLocPreston,         kLocBlackburn,     false, true},   // 7
    {kLocSouthport,       kLocWigan,         false, true},   // 8
    {kLocSouthport,       kLocLiverpool,     false, true},   // 9
    {kLocWigan,           kLocLiverpool,     true,  true},   // 10
    {kLocWigan,           kLocBlackburn,     true,  true},   // 11
    {kLocWigan,           kLocBolton,        false, true},   // 12
    {kLocWigan,           kLocWarrington,    true,  true},   // 13
    {kLocBlackburn,       kLocBurnley,       true,  true},   // 14
    {kLocBlackburn,       kLocBolton,        false, true},   // 15
    {kLocBurnley,         kLocColne,         true,  true},   // 16
    {kLocColne,           kLocYorkshire,     true,  true},   // 17
    {kLocBurnley,         kLocBury,          false, true},   // 18
    {kLocBolton,          kLocBury,          true,  true},   // 19
    {kLocBolton,          kLocManchester,    true,  true},   // 20
    {kLocBury,            kLocManchester,    true,  true},   // 21
    {kLocBury,            kLocRochdale,      false, true},   // 22
    {kLocRochdale,        kLocYorkshire,     true,  true},   // 23
    {kLocRochdale,        kLocOldham,        true,  true},   // 24
    {kLocOldham,          kLocManchester,    true,  true},   // 25
    {kLocManchester,      kLocStockport,     true,  true},   // 26
    {kLocStockport,       kLocMacclesfield,  true,  true},   // 27
    {kLocMacclesfield,    kLocTheMidlands,   true,  true},   // 28
    {kLocNorthwich,       kLocTheMidlands,   true,  true},   // 29
    {kLocEllesmerePort,   kLocNorthwich,     true,  true},   // 30
    {kLocEllesmerePort,   kLocBirkenhead,    false, true},   // 31
    {kLocLiverpool,       kLocEllesmerePort, true,  false},  // 32 (canal-only)
    {kLocEllesmerePort,   kLocWarrington,    true,  true},   // 33
    {kLocLiverpool,       kLocWarrington,    false, true},   // 34
    {kLocWarrington,      kLocManchester,    true,  true},   // 35
}};

// ---- Card Types (24: 0..18 cities, 19..23 industries) & 2p(40)/3p(54)/4p(64) Decks ------------
constexpr int kCardTypeIndBase = 19;

constexpr bool is_location_card_type(int ct) { return ct >= 0 && ct < kCardTypeIndBase; }
constexpr bool is_industry_card_type(int ct) { return ct >= kCardTypeIndBase && ct < kNumCardTypes; }
constexpr int card_type_city(int ct) { return is_location_card_type(ct) ? ct : -1; }
constexpr int card_type_industry(int ct) {
  return is_industry_card_type(ct) ? (ct - kCardTypeIndBase) : -1;
}

template <int NPlayers>
constexpr std::array<int, kNumCardTypes> kCardTypeCounts =
    (NPlayers == 2)
        ? std::array<int, kNumCardTypes>{0, 0, 0, 3, 0, 0, 0, 1, 2, 2, 2, 2, 4, 2, 2, 2, 3, 2, 1, 0, 3, 3, 3, 3}
    : (NPlayers == 3)
        ? std::array<int, kNumCardTypes>{2, 2, 1, 3, 2, 0, 0, 1, 2, 2, 2, 2, 4, 2, 2, 2, 3, 2, 1, 5, 4, 3, 3, 4}
        : std::array<int, kNumCardTypes>{2, 3, 1, 3, 2, 2, 2, 1, 2, 2, 2, 2, 4, 2, 2, 2, 4, 2, 1, 8, 5, 3, 3, 4};

namespace detail {
template <int NPlayers>
constexpr std::array<int, kNumCardTypes> make_first_ids() {
  std::array<int, kNumCardTypes> first{};
  int cur = 0;
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    const int cnt = kCardTypeCounts<NPlayers>[static_cast<std::size_t>(ct)];
    first[static_cast<std::size_t>(ct)] = (cnt > 0) ? cur : -1;
    cur += cnt;
  }
  return first;
}

template <int NPlayers>
constexpr std::array<std::int8_t, BrassLancashireConfig<NPlayers>::kDeckSize> make_id_to_type() {
  std::array<std::int8_t, BrassLancashireConfig<NPlayers>::kDeckSize> map{};
  int cur = 0;
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    const int cnt = kCardTypeCounts<NPlayers>[static_cast<std::size_t>(ct)];
    for (int k = 0; k < cnt; ++k) {
      map[static_cast<std::size_t>(cur++)] = static_cast<std::int8_t>(ct);
    }
  }
  return map;
}

template <int NPlayers>
constexpr int sum_card_counts() {
  int sum = 0;
  for (int c : kCardTypeCounts<NPlayers>) sum += c;
  return sum;
}
}  // namespace detail

static_assert(detail::sum_card_counts<2>() == BrassLancashireConfig<2>::kDeckSize);
static_assert(detail::sum_card_counts<3>() == BrassLancashireConfig<3>::kDeckSize);
static_assert(detail::sum_card_counts<4>() == BrassLancashireConfig<4>::kDeckSize);

template <int NPlayers>
constexpr std::array<int, kNumCardTypes> kCardTypeFirstId = detail::make_first_ids<NPlayers>();

template <int NPlayers>
constexpr std::array<std::int8_t, BrassLancashireConfig<NPlayers>::kDeckSize> kCardIdToType =
    detail::make_id_to_type<NPlayers>();

constexpr std::array<const char*, kNumIndustries> kIndustryNames = {
    "cotton", "port", "shipyard", "iron", "coal",
};

constexpr std::array<const char*, kNumCardTypes> kCardTypeNames = {
    "Barrow-in-Furness", "Lancaster", "Fleetwood", "Preston", "Blackburn",
    "Burnley", "Colne", "Bury", "Rochdale", "Oldham",
    "Wigan", "Bolton", "Manchester", "Stockport", "Macclesfield",
    "Warrington", "Liverpool", "Birkenhead", "Ellesmere Port",
    "cotton", "port", "shipyard", "iron", "coal",
};

}  // namespace board_ai::brasslancashire
