#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace board_ai::brass {

// ---- Core 2-player Brass: Birmingham constants -----------------------------------------------
constexpr int kNumPlayers = 2;
constexpr int kDeckSize = 40;         // 2p draw deck: 27 location + 13 industry cards
constexpr int kNumCardKinds = 20;     // 0..13 locations, 14..17 industries, 18=WildLoc, 19=WildInd
constexpr int kCardKindWildLoc = 18;
constexpr int kCardKindWildInd = 19;
constexpr int kWildPoolInit = 4;      // 4 Wild Location + 4 Wild Industry in common area
constexpr int kHandSize = 8;
constexpr int kRoundsPerEra = 10;     // 2p: exactly 10 rounds per era (Canal R1 = 1 action)
constexpr int kLinksPerPlayer = 14;
constexpr int kInitialMoney = 17;
constexpr int kInitialIncomeSpace = 10;
constexpr int kMaxIncomeSpace = 99;
constexpr int kMinIncomeLevel = -10;
constexpr int kMaxIncomeLevel = 30;
constexpr int kLoanAmount = 30;
constexpr int kLoanIncomePenalty = 3;
constexpr int kCanalLinkCost = 3;
constexpr int kRailLinkCost = 5;
constexpr int kRailDoubleLinkCost = 15;
constexpr int kRailSecondLinkExtraCost = 10;  // 15 - 5

// ---- Industries ------------------------------------------------------------------------------
enum Industry : std::int8_t {
  kIndCoalMine = 0,
  kIndIronWorks = 1,
  kIndBrewery = 2,
  kIndCottonMill = 3,
  kIndManufacturer = 4,
  kIndPottery = 5,
  kNumIndustries = 6,
};

constexpr bool is_sellable_industry(int ind) {
  return ind == kIndCottonMill || ind == kIndManufacturer || ind == kIndPottery;
}
constexpr bool is_resource_industry(int ind) {
  return ind == kIndCoalMine || ind == kIndIronWorks || ind == kIndBrewery;
}
constexpr std::uint8_t ind_bit(int ind) { return static_cast<std::uint8_t>(1u << ind); }

// ---- Eras ------------------------------------------------------------------------------------
enum Era : std::int8_t {
  kEraCanal = 0,
  kEraRail = 1,
};

// ---- Locations (27 total: 0..19 towns, 20..21 farm breweries, 22..26 merchants) --------------
enum LocationId : std::int8_t {
  kLocBelper = 0,
  kLocBirmingham = 1,
  kLocBurtonOnTrent = 2,
  kLocCannock = 3,
  kLocCoalbrookdale = 4,
  kLocCoventry = 5,
  kLocDerby = 6,
  kLocDudley = 7,
  kLocKidderminster = 8,
  kLocLeek = 9,
  kLocNuneaton = 10,
  kLocRedditch = 11,
  kLocStafford = 12,
  kLocStokeOnTrent = 13,
  kLocStone = 14,
  kLocTamworth = 15,
  kLocUttoxeter = 16,
  kLocWalsall = 17,
  kLocWolverhampton = 18,
  kLocWorcester = 19,
  kLocFarmNorthern = 20,
  kLocFarmSouthern = 21,
  kLocShrewsbury = 22,
  kLocGloucester = 23,
  kLocOxford = 24,
  kLocWarrington = 25,
  kLocNottingham = 26,
  kNumLocations = 27,
};
constexpr int kNumTowns = 22;  // 0..21 (20 towns + 2 farm breweries)
constexpr int kFirstMerchantLoc = 22;
constexpr int kNumMerchantLocs = 5;
constexpr int kNumMerchantSlots = 5;  // 2p active merchant slots: Shrewsbury(1), Gloucester(2), Oxford(2)
constexpr int kNumBoardSlots = 49;    // Exact sum of build spaces across all 22 towns/farms
constexpr int kNumLinks = 39;

constexpr bool is_farm_brewery(int loc) { return loc == kLocFarmNorthern || loc == kLocFarmSouthern; }
constexpr bool is_merchant_loc(int loc) { return loc >= kFirstMerchantLoc && loc < kNumLocations; }

// ---- Merchant tile kinds & bonus types -------------------------------------------------------
enum MerchantTileKind : std::int8_t {
  kMerchBlank = 0,
  kMerchAny = 1,
  kMerchCotton = 2,
  kMerchManufacturer = 3,
  kMerchPottery = 4,
};

enum MerchantBonusType : std::int8_t {
  kBonusNone = 0,
  kBonusVp4 = 1,       // Shrewsbury: +4 VP
  kBonusDevelop1 = 2,  // Gloucester: free develop 1 tile
  kBonusIncome2 = 3,   // Oxford: +2 income spaces
};

inline bool merchant_accepts(int kind, int ind) {
  if (kind == kMerchAny) return is_sellable_industry(ind);
  if (kind == kMerchCotton) return ind == kIndCottonMill;
  if (kind == kMerchManufacturer) return ind == kIndManufacturer;
  if (kind == kMerchPottery) return ind == kIndPottery;
  return false;
}

// ---- Multi-step atomic action space (128 actions) --------------------------------------------
//   [0..6]     Top-level action: Build, Network, Develop, Sell, Loan, Scout, Pass
//   [7..26]    Pick card kind (0..19) for Build / fuel discard / Scout
//   [27..75]   Pick board slot (0..48) for Build / Sell tile / Coal / Iron / Beer / Shortfall sell
//   [76..81]   Pick industry (0..5) for Build (dual slot) / Develop / Gloucester free Develop
//   [82..120]  Pick link (0..38) for Network (1st or 2nd link)
//   [121..125] Pick merchant slot (0..4) for Sell
//   [126]      Consume merchant beer (during Sell beer selection)
//   [127]      Done / Stop (stop after 1st rail link, 1st develop, or current sell batch)
constexpr int kActBuild = 0;
constexpr int kActNetwork = 1;
constexpr int kActDevelop = 2;
constexpr int kActSell = 3;
constexpr int kActLoan = 4;
constexpr int kActScout = 5;
constexpr int kActPass = 6;
constexpr int kActCardBase = 7;
constexpr int kActSlotBase = 27;
constexpr int kActIndBase = 76;
constexpr int kActLinkBase = 82;
constexpr int kActMerchBase = 121;
constexpr int kActUseMerchantBeer = 126;
constexpr int kActDone = 127;
constexpr int kActionSpace = 128;

// ---- Income track ----------------------------------------------------------------------------
constexpr int income_level(int space) {
  if (space <= 10) return space - 10;
  if (space <= 30) return (space - 10 + 1) / 2;
  if (space <= 60) return 10 + (space - 30 + 2) / 3;
  if (space <= 96) return 20 + (space - 60 + 3) / 4;
  return 30;
}

constexpr int highest_space_of_level(int level) {
  if (level <= 0) return std::max(0, level + 10);
  if (level <= 10) return 10 + 2 * level;
  if (level <= 20) return 30 + 3 * (level - 10);
  if (level <= 29) return 60 + 4 * (level - 20);
  return kMaxIncomeSpace;
}

// ---- Coal & Iron Markets ---------------------------------------------------------------------
constexpr int kCoalMarketCap = 14;
constexpr int kCoalMarketInit = 13;
constexpr int kCoalEmptyPrice = 8;
constexpr std::array<int, kCoalMarketCap> kCoalMarketPrices = {
    1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};

constexpr int kIronMarketCap = 10;
constexpr int kIronMarketInit = 8;
constexpr int kIronEmptyPrice = 6;
constexpr std::array<int, kIronMarketCap> kIronMarketPrices = {
    1, 1, 2, 2, 3, 3, 4, 4, 5, 5};

inline int coal_buy_price(int held) {
  return held > 0 ? kCoalMarketPrices[static_cast<std::size_t>(kCoalMarketCap - held)] : kCoalEmptyPrice;
}
inline int iron_buy_price(int held) {
  return held > 0 ? kIronMarketPrices[static_cast<std::size_t>(kIronMarketCap - held)] : kIronEmptyPrice;
}
inline int coal_sell_revenue(int held, int cubes, int* out_placed) {
  int rev = 0, placed = 0;
  while (placed < cubes && held < kCoalMarketCap) {
    rev += kCoalMarketPrices[static_cast<std::size_t>(kCoalMarketCap - held - 1)];
    ++held;
    ++placed;
  }
  if (out_placed) *out_placed = placed;
  return rev;
}
inline int iron_sell_revenue(int held, int cubes, int* out_placed) {
  int rev = 0, placed = 0;
  while (placed < cubes && held < kIronMarketCap) {
    rev += kIronMarketPrices[static_cast<std::size_t>(kIronMarketCap - held - 1)];
    ++held;
    ++placed;
  }
  if (out_placed) *out_placed = placed;
  return rev;
}

// ---- Industry Tile Specs (verified 3-way: Rulebook, BrassBot, KDC-Solo) ----------------------
struct TileSpec {
  std::int8_t level;
  std::int8_t count;
  bool canal_era;
  bool rail_era;
  std::int8_t cost;
  std::int8_t coal_cost;
  std::int8_t iron_cost;
  std::int8_t vp;
  std::int8_t income_spaces;
  std::int8_t link_vp;
  bool can_develop;
  std::int8_t beer_to_sell;       // 0 for non-sellable or 0-beer sellables
  std::int8_t resource_produced;  // coal/iron cubes; breweries depend on era (1 canal, 2 rail)
};

constexpr std::array<int, kNumIndustries> kIndustryMaxLevel = {4, 4, 4, 4, 8, 5};

constexpr std::array<std::array<TileSpec, 8>, kNumIndustries> kTileSpecs = {{
    // 0: Coal Mine (levels 1..4)
    {{
        {1, 1, true,  false,  5, 0, 0,  1, 4, 2, true,  0, 2},
        {2, 2, true,  true,   7, 0, 0,  2, 7, 1, true,  0, 3},
        {3, 2, true,  true,   8, 0, 1,  3, 6, 1, true,  0, 4},
        {4, 2, true,  true,  10, 0, 1,  4, 5, 1, true,  0, 5},
        {}, {}, {}, {},
    }},
    // 1: Iron Works (levels 1..4)
    {{
        {1, 1, true,  false,  5, 1, 0,  3, 3, 1, true,  0, 4},
        {2, 1, true,  true,   7, 1, 0,  5, 3, 1, true,  0, 4},
        {3, 1, true,  true,   9, 1, 0,  7, 2, 1, true,  0, 5},
        {4, 1, true,  true,  12, 1, 0,  9, 1, 1, true,  0, 6},
        {}, {}, {}, {},
    }},
    // 2: Brewery (levels 1..4) — beer produced is 1 in Canal Era, 2 in Rail Era
    {{
        {1, 2, true,  false,  5, 0, 1,  4, 4, 2, true,  0, 0},
        {2, 2, true,  true,   7, 0, 1,  5, 5, 2, true,  0, 0},
        {3, 2, true,  true,   9, 0, 1,  7, 5, 2, true,  0, 0},
        {4, 1, false, true,   9, 0, 1, 10, 5, 2, true,  0, 0},
        {}, {}, {}, {},
    }},
    // 3: Cotton Mill (levels 1..4)
    {{
        {1, 3, true,  false, 12, 0, 0,  5, 5, 1, true,  1, 0},
        {2, 2, true,  true,  14, 1, 0,  5, 4, 2, true,  1, 0},
        {3, 3, true,  true,  16, 1, 1,  9, 3, 1, true,  1, 0},
        {4, 3, true,  true,  18, 1, 1, 12, 2, 1, true,  1, 0},
        {}, {}, {}, {},
    }},
    // 4: Manufacturer (levels 1..8)
    {{
        {1, 1, true,  false,  8, 1, 0,  3, 5, 2, true,  1, 0},
        {2, 2, true,  true,  10, 0, 1,  5, 1, 1, true,  1, 0},
        {3, 1, true,  true,  12, 2, 0,  4, 4, 0, true,  0, 0},
        {4, 1, true,  true,   8, 0, 1,  3, 6, 1, true,  1, 0},
        {5, 2, true,  true,  16, 1, 0,  8, 2, 2, true,  2, 0},
        {6, 1, true,  true,  20, 0, 0,  7, 6, 1, true,  1, 0},
        {7, 1, true,  true,  16, 1, 1,  9, 4, 0, true,  0, 0},
        {8, 2, true,  true,  20, 0, 2, 11, 1, 1, true,  1, 0},
    }},
    // 5: Pottery (levels 1..5)
    {{
        {1, 1, true,  true,  17, 0, 1, 10, 5, 1, false, 1, 0},
        {2, 1, true,  true,   0, 1, 0,  1, 1, 1, true,  1, 0},
        {3, 1, true,  true,  22, 2, 0, 11, 5, 1, false, 2, 0},
        {4, 1, true,  true,   0, 1, 0,  1, 1, 1, true,  1, 0},
        {5, 1, false, true,  24, 2, 0, 20, 5, 1, true,  2, 0},
        {}, {}, {},
    }},
}};

inline const TileSpec& tile_spec(int ind, int level) {
  return kTileSpecs[static_cast<std::size_t>(ind)][static_cast<std::size_t>(level - 1)];
}
inline bool tile_buildable_in(const TileSpec& sp, int era) {
  return era == kEraCanal ? sp.canal_era : sp.rail_era;
}
inline int tile_resources_on_build(int ind, int level, int era) {
  if (ind == kIndBrewery) return era == kEraCanal ? 1 : 2;
  return tile_spec(ind, level).resource_produced;
}

// ---- Board Slots (49 slots across 22 towns/farms, local_idx matches BrassBot per-town order) -
struct BoardSlotSpec {
  std::int8_t town;
  std::int8_t local_idx;
  std::uint8_t allowed_mask;
  bool is_single;
  std::int8_t ind0;  // first allowed industry
  std::int8_t ind1;  // second allowed industry (-1 if single)
};

constexpr std::uint8_t kMCoal = ind_bit(kIndCoalMine);
constexpr std::uint8_t kMIron = ind_bit(kIndIronWorks);
constexpr std::uint8_t kMBrew = ind_bit(kIndBrewery);
constexpr std::uint8_t kMCot  = ind_bit(kIndCottonMill);
constexpr std::uint8_t kMMan  = ind_bit(kIndManufacturer);
constexpr std::uint8_t kMPot  = ind_bit(kIndPottery);

constexpr std::array<BoardSlotSpec, kNumBoardSlots> kBoardSlots = {{
    // 0..2: Belper (3)
    {kLocBelper,        0, kMCot | kMMan,   false, kIndCottonMill,   kIndManufacturer},
    {kLocBelper,        1, kMCoal,          true,  kIndCoalMine,     -1},
    {kLocBelper,        2, kMPot,           true,  kIndPottery,      -1},
    // 3..6: Birmingham (4)
    {kLocBirmingham,    0, kMCot | kMMan,   false, kIndCottonMill,   kIndManufacturer},
    {kLocBirmingham,    1, kMMan,           true,  kIndManufacturer, -1},
    {kLocBirmingham,    2, kMIron,          true,  kIndIronWorks,    -1},
    {kLocBirmingham,    3, kMMan,           true,  kIndManufacturer, -1},
    // 7..8: Burton-on-Trent (2)
    {kLocBurtonOnTrent, 0, kMCoal | kMMan,  false, kIndCoalMine,     kIndManufacturer},
    {kLocBurtonOnTrent, 1, kMBrew,          true,  kIndBrewery,      -1},
    // 9..10: Cannock (2)
    {kLocCannock,       0, kMCoal | kMMan,  false, kIndCoalMine,     kIndManufacturer},
    {kLocCannock,       1, kMCoal,          true,  kIndCoalMine,     -1},
    // 11..13: Coalbrookdale (3)
    {kLocCoalbrookdale, 0, kMBrew | kMIron, false, kIndIronWorks,    kIndBrewery},
    {kLocCoalbrookdale, 1, kMIron,          true,  kIndIronWorks,    -1},
    {kLocCoalbrookdale, 2, kMCoal,          true,  kIndCoalMine,     -1},
    // 14..16: Coventry (3)
    {kLocCoventry,      0, kMPot,           true,  kIndPottery,      -1},
    {kLocCoventry,      1, kMCoal | kMMan,  false, kIndCoalMine,     kIndManufacturer},
    {kLocCoventry,      2, kMIron | kMMan,  false, kIndIronWorks,    kIndManufacturer},
    // 17..19: Derby (3)
    {kLocDerby,         0, kMBrew | kMCot,  false, kIndBrewery,      kIndCottonMill},
    {kLocDerby,         1, kMCot | kMMan,   false, kIndCottonMill,   kIndManufacturer},
    {kLocDerby,         2, kMIron,          true,  kIndIronWorks,    -1},
    // 20..21: Dudley (2)
    {kLocDudley,        0, kMCoal,          true,  kIndCoalMine,     -1},
    {kLocDudley,        1, kMIron,          true,  kIndIronWorks,    -1},
    // 22..23: Kidderminster (2)
    {kLocKidderminster, 0, kMCoal | kMCot,  false, kIndCoalMine,     kIndCottonMill},
    {kLocKidderminster, 1, kMCot,           true,  kIndCottonMill,   -1},
    // 24..25: Leek (2)
    {kLocLeek,          0, kMCot | kMMan,   false, kIndCottonMill,   kIndManufacturer},
    {kLocLeek,          1, kMCoal | kMCot,  false, kIndCoalMine,     kIndCottonMill},
    // 26..27: Nuneaton (2)
    {kLocNuneaton,      0, kMBrew | kMMan,  false, kIndBrewery,      kIndManufacturer},
    {kLocNuneaton,      1, kMCoal | kMCot,  false, kIndCoalMine,     kIndCottonMill},
    // 28..29: Redditch (2)
    {kLocRedditch,      0, kMCoal | kMMan,  false, kIndCoalMine,     kIndManufacturer},
    {kLocRedditch,      1, kMIron,          true,  kIndIronWorks,    -1},
    // 30..31: Stafford (2)
    {kLocStafford,      0, kMBrew | kMMan,  false, kIndBrewery,      kIndManufacturer},
    {kLocStafford,      1, kMPot,           true,  kIndPottery,      -1},
    // 32..34: Stoke-on-Trent (3)
    {kLocStokeOnTrent,  0, kMCot | kMMan,   false, kIndCottonMill,   kIndManufacturer},
    {kLocStokeOnTrent,  1, kMIron | kMPot,  false, kIndIronWorks,    kIndPottery},
    {kLocStokeOnTrent,  2, kMMan,           true,  kIndManufacturer, -1},
    // 35..36: Stone (2)
    {kLocStone,         0, kMBrew | kMCot,  false, kIndBrewery,      kIndCottonMill},
    {kLocStone,         1, kMCoal | kMMan,  false, kIndCoalMine,     kIndManufacturer},
    // 37..38: Tamworth (2)
    {kLocTamworth,      0, kMCoal | kMCot,  false, kIndCoalMine,     kIndCottonMill},
    {kLocTamworth,      1, kMCoal | kMCot,  false, kIndCoalMine,     kIndCottonMill},
    // 39..40: Uttoxeter (2)
    {kLocUttoxeter,     0, kMBrew | kMMan,  false, kIndBrewery,      kIndManufacturer},
    {kLocUttoxeter,     1, kMBrew | kMCot,  false, kIndBrewery,      kIndCottonMill},
    // 41..42: Walsall (2)
    {kLocWalsall,       0, kMIron | kMMan,  false, kIndIronWorks,    kIndManufacturer},
    {kLocWalsall,       1, kMBrew | kMMan,  false, kIndBrewery,      kIndManufacturer},
    // 43..44: Wolverhampton (2)
    {kLocWolverhampton, 0, kMMan,           true,  kIndManufacturer, -1},
    {kLocWolverhampton, 1, kMCoal | kMMan,  false, kIndCoalMine,     kIndManufacturer},
    // 45..46: Worcester (2)
    {kLocWorcester,     0, kMCot,           true,  kIndCottonMill,   -1},
    {kLocWorcester,     1, kMCot,           true,  kIndCottonMill,   -1},
    // 47: Farm Brewery Northern (1)
    {kLocFarmNorthern,  0, kMBrew,          true,  kIndBrewery,      -1},
    // 48: Farm Brewery Southern (1)
    {kLocFarmSouthern,  0, kMBrew,          true,  kIndBrewery,      -1},
}};

// Per-town [start, count] in kBoardSlots (contiguous!).
constexpr std::array<std::int8_t, kNumTowns> kTownSlotStart = {
    0, 3, 7, 9, 11, 14, 17, 20, 22, 24, 26, 28, 30, 32, 35, 37, 39, 41, 43, 45, 47, 48};
constexpr std::array<std::int8_t, kNumTowns> kTownSlotCount = {
    3, 4, 2, 2, 3, 3, 3, 2, 2, 2, 2, 2, 2, 3, 2, 2, 2, 2, 2, 2, 1, 1};

// ---- Links (39 total, order matches BrassBot brass.json) -------------------------------------
struct LinkSpec {
  const char* id;
  std::int8_t num_ends;
  std::array<std::int8_t, 3> ends;  // unused entry = -1
  bool canal;
  bool rail;
};

constexpr std::array<LinkSpec, kNumLinks> kLinks = {{
    {"belper-derby",                2, {kLocBelper,        kLocDerby,         -1}, true,  true},
    {"belper-leek",                 2, {kLocBelper,        kLocLeek,          -1}, false, true},
    {"birmingham-coventry",         2, {kLocBirmingham,    kLocCoventry,      -1}, true,  true},
    {"birmingham-dudley",           2, {kLocBirmingham,    kLocDudley,        -1}, true,  true},
    {"birmingham-nuneaton",         2, {kLocBirmingham,    kLocNuneaton,      -1}, false, true},
    {"birmingham-oxford",           2, {kLocBirmingham,    kLocOxford,        -1}, true,  true},
    {"birmingham-redditch",         2, {kLocBirmingham,    kLocRedditch,      -1}, false, true},
    {"birmingham-tamworth",         2, {kLocBirmingham,    kLocTamworth,      -1}, true,  true},
    {"birmingham-walsall",          2, {kLocBirmingham,    kLocWalsall,       -1}, true,  true},
    {"birmingham-worcester",        2, {kLocBirmingham,    kLocWorcester,     -1}, true,  true},
    {"burtonOnTrent-cannock",       2, {kLocBurtonOnTrent, kLocCannock,       -1}, false, true},
    {"burtonOnTrent-derby",         2, {kLocBurtonOnTrent, kLocDerby,         -1}, true,  true},
    {"burtonOnTrent-stone",         2, {kLocBurtonOnTrent, kLocStone,         -1}, true,  true},
    {"burtonOnTrent-tamworth",      2, {kLocBurtonOnTrent, kLocTamworth,      -1}, true,  true},
    {"burtonOnTrent-walsall",       2, {kLocBurtonOnTrent, kLocWalsall,       -1}, true,  false},
    {"cannock-stafford",            2, {kLocCannock,       kLocStafford,      -1}, true,  true},
    {"cannock-northern",            2, {kLocCannock,       kLocFarmNorthern,  -1}, true,  true},
    {"cannock-walsall",             2, {kLocCannock,       kLocWalsall,       -1}, true,  true},
    {"cannock-wolverhampton",       2, {kLocCannock,       kLocWolverhampton, -1}, true,  true},
    {"coalbrookdale-kidderminster", 2, {kLocCoalbrookdale, kLocKidderminster, -1}, true,  true},
    {"coalbrookdale-shrewsbury",    2, {kLocCoalbrookdale, kLocShrewsbury,    -1}, true,  true},
    {"coalbrookdale-wolverhampton", 2, {kLocCoalbrookdale, kLocWolverhampton, -1}, true,  true},
    {"coventry-nuneaton",           2, {kLocCoventry,      kLocNuneaton,      -1}, false, true},
    {"derby-nottingham",            2, {kLocDerby,         kLocNottingham,    -1}, true,  true},
    {"derby-uttoxeter",             2, {kLocDerby,         kLocUttoxeter,     -1}, false, true},
    {"dudley-kidderminster",        2, {kLocDudley,        kLocKidderminster, -1}, true,  true},
    {"dudley-wolverhampton",        2, {kLocDudley,        kLocWolverhampton, -1}, true,  true},
    {"gloucester-redditch",         2, {kLocGloucester,    kLocRedditch,      -1}, true,  true},
    {"gloucester-worcester",        2, {kLocGloucester,    kLocWorcester,     -1}, true,  true},
    {"kidderminster-worcester",     3, {kLocKidderminster, kLocWorcester, kLocFarmSouthern}, true, true},
    {"leek-stokeOnTrent",           2, {kLocLeek,          kLocStokeOnTrent,  -1}, true,  true},
    {"nuneaton-tamworth",           2, {kLocNuneaton,      kLocTamworth,      -1}, true,  true},
    {"redditch-oxford",             2, {kLocRedditch,      kLocOxford,        -1}, true,  true},
    {"stafford-stone",              2, {kLocStafford,      kLocStone,         -1}, true,  true},
    {"stokeOnTrent-stone",          2, {kLocStokeOnTrent,  kLocStone,         -1}, true,  true},
    {"stokeOnTrent-warrington",     2, {kLocStokeOnTrent,  kLocWarrington,    -1}, true,  true},
    {"stone-uttoxeter",             2, {kLocStone,         kLocUttoxeter,     -1}, false, true},
    {"tamworth-walsall",            2, {kLocTamworth,      kLocWalsall,       -1}, false, true},
    {"walsall-wolverhampton",       2, {kLocWalsall,       kLocWolverhampton, -1}, true,  true},
}};

// ---- 2p Active Merchant Slots (5 total) ------------------------------------------------------
struct MerchantSlotSpec {
  std::int8_t merchant_loc;
  std::int8_t local_idx;
  MerchantBonusType bonus;
};

constexpr std::array<MerchantSlotSpec, kNumMerchantSlots> kMerchantSlotSpecs = {{
    {kLocShrewsbury, 0, kBonusVp4},
    {kLocGloucester, 0, kBonusDevelop1},
    {kLocGloucester, 1, kBonusDevelop1},
    {kLocOxford,     0, kBonusIncome2},
    {kLocOxford,     1, kBonusIncome2},
}};

// Initial 2p merchant tile mix (shuffled into the 5 slots).
constexpr std::array<MerchantTileKind, kNumMerchantSlots> kInitialMerchantTileMix2p = {
    kMerchBlank, kMerchBlank, kMerchAny, kMerchCotton, kMerchManufacturer};

// ---- 2p Card Kinds (20 kinds) & 40 Physical Cards (ids 0..39) --------------------------------
// Kinds 0..13: Location cards (total 27 physical cards)
// Kinds 14..17: Industry cards (total 13 physical cards: Iron x4, Coal x2, Pottery x2, Brewery x5)
// Kind 18: Wild Location (common pool x4, not in 40-card deck)
// Kind 19: Wild Industry (common pool x4, not in 40-card deck)
struct CardKindSpec {
  bool is_location;
  bool is_industry;
  bool is_wild;
  std::int8_t town;      // valid if is_location && !is_wild, else -1
  std::int8_t industry;  // valid if is_industry && !is_wild, else -1
  std::int8_t deck_count;
  std::int8_t first_card_id;  // start index in [0..39], or -1 for wild
};

constexpr std::array<CardKindSpec, kNumCardKinds> kCardKindSpecs = {{
    // 0..13: Location cards (27 total)
    {true,  false, false, kLocStafford,      -1, 2,  0},
    {true,  false, false, kLocBurtonOnTrent, -1, 2,  2},
    {true,  false, false, kLocCannock,       -1, 2,  4},
    {true,  false, false, kLocTamworth,      -1, 1,  6},
    {true,  false, false, kLocWalsall,       -1, 1,  7},
    {true,  false, false, kLocCoalbrookdale, -1, 3,  8},
    {true,  false, false, kLocDudley,        -1, 2, 11},
    {true,  false, false, kLocKidderminster, -1, 2, 13},
    {true,  false, false, kLocWolverhampton, -1, 2, 15},
    {true,  false, false, kLocWorcester,     -1, 2, 17},
    {true,  false, false, kLocBirmingham,    -1, 3, 19},
    {true,  false, false, kLocCoventry,      -1, 3, 22},
    {true,  false, false, kLocNuneaton,      -1, 1, 25},
    {true,  false, false, kLocRedditch,      -1, 1, 26},
    // 14..17: Industry cards (13 total)
    {false, true,  false, -1, kIndIronWorks, 4, 27},
    {false, true,  false, -1, kIndCoalMine,  2, 31},
    {false, true,  false, -1, kIndPottery,   2, 33},
    {false, true,  false, -1, kIndBrewery,   5, 35},
    // 18..19: Wild cards (common area, not in 40-card deck)
    {true,  false, true,  -1, -1, 0, -1},
    {false, true,  true,  -1, -1, 0, -1},
}};

// Map physical card id [0..39] -> card kind [0..17].
constexpr std::array<std::int8_t, kDeckSize> kCardIdToKind = {
     0,  0,           // Stafford (0..1)
     1,  1,           // BurtonOnTrent (2..3)
     2,  2,           // Cannock (4..5)
     3,               // Tamworth (6)
     4,               // Walsall (7)
     5,  5,  5,       // Coalbrookdale (8..10)
     6,  6,           // Dudley (11..12)
     7,  7,           // Kidderminster (13..14)
     8,  8,           // Wolverhampton (15..16)
     9,  9,           // Worcester (17..18)
    10, 10, 10,       // Birmingham (19..21)
    11, 11, 11,       // Coventry (22..24)
    12,               // Nuneaton (25)
    13,               // Redditch (26)
    14, 14, 14, 14,   // IronWorks (27..30)
    15, 15,           // CoalMine (31..32)
    16, 16,           // Pottery (33..34)
    17, 17, 17, 17, 17 // Brewery (35..39)
};

// Map town [0..21] -> location card kind [0..13], or -1 if no location card in 2p.
constexpr std::array<std::int8_t, kNumTowns> kTownToCardKind = {
    -1,  // Belper (4p)
    10,  // Birmingham
     1,  // BurtonOnTrent
     2,  // Cannock
     5,  // Coalbrookdale
    11,  // Coventry
    -1,  // Derby (4p)
     6,  // Dudley
     7,  // Kidderminster
    -1,  // Leek (3p)
    12,  // Nuneaton
    13,  // Redditch
     0,  // Stafford
    -1,  // StokeOnTrent (3p)
    -1,  // Stone (3p)
     3,  // Tamworth
    -1,  // Uttoxeter (3p)
     4,  // Walsall
     8,  // Wolverhampton
     9,  // Worcester
    -1,  // FarmNorthern
    -1,  // FarmSouthern
};

// Map industry [0..5] -> industry card kind [14..17], or -1 (cotton/manufacturer absent in 2p).
constexpr std::array<std::int8_t, kNumIndustries> kIndToCardKind = {
    15,  // CoalMine
    14,  // IronWorks
    17,  // Brewery
    -1,  // CottonMill
    -1,  // Manufacturer
    16,  // Pottery
};

// Names matching BrassBot for serialization & differential testing.
constexpr std::array<const char*, kNumLocations> kLocationNames = {
    "belper", "birmingham", "burton_on_trent", "cannock", "coalbrookdale",
    "coventry", "derby", "dudley", "kidderminster", "leek",
    "nuneaton", "redditch", "stafford", "stoke_on_trent", "stone",
    "tamworth", "uttoxeter", "walsall", "wolverhampton", "worcester",
    "farm_northern", "farm_southern",
    "shrewsbury", "gloucester", "oxford", "warrington", "nottingham",
};

constexpr std::array<const char*, kNumIndustries> kIndustryNames = {
    "coal_mine", "iron_works", "brewery", "cotton_mill", "manufacturer", "pottery",
};

constexpr std::array<const char*, kNumCardKinds> kCardKindNames = {
    "stafford", "burton_on_trent", "cannock", "tamworth", "walsall",
    "coalbrookdale", "dudley", "kidderminster", "wolverhampton", "worcester",
    "birmingham", "coventry", "nuneaton", "redditch",
    "iron_works", "coal_mine", "pottery", "brewery",
    "wild_location", "wild_industry",
};

}  // namespace board_ai::brass
