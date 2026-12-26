#ifndef BOARD_AI_GAMES_ARNAK_ARNAK_DATA_H_
#define BOARD_AI_GAMES_ARNAK_ARNAK_DATA_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace board_ai::arnak {

// ---- Core game & scoring constants -------------------------------------------------------------
constexpr int kNumPlayers = 2, kNumRounds = 5, kArchaeologistsPerPlayer = 2;
constexpr int kMarketRowSize = 6, kMarketSlotsWithDeckTop = 8;  // 0..5 row, 6=ItemTop, 7=ArtTop
constexpr int kSupplyAssistants2P = 3, kIdolSlotsPerPlayer = 4;
constexpr std::array<int, kIdolSlotsPerPlayer> kEmptyIdolSlotVp = {1, 2, 3, 4};
constexpr int kIdolBaseVp = 3, kGuardianVp = 5, kFearCardVp = -1, kFearTileVp = -2, kMaxFearTiles = 10;

// ---- Board / Temple variants, Resources & Travel hierarchy -------------------------------------
enum class TempleId : std::uint8_t { kBird = 0, kSnake = 1 };
constexpr int kNumTemples = 2;
enum class TempleMode : std::uint8_t { kMixBoth = 0, kFixedBird = 1, kFixedSnake = 2 };

enum class Resource : std::uint8_t { kCoin = 0, kCompass = 1, kTablet = 2, kArrowhead = 3, kJewel = 4 };
constexpr int kNumResources = 5;
using ResourceVec = std::array<std::int8_t, kNumResources>;

enum class TravelIcon : std::uint8_t { kBoot = 0, kCar = 1, kBoat = 2, kPlane = 3 };
constexpr int kNumTravelIcons = 4;
using TravelVec = std::array<std::int8_t, kNumTravelIcons>;

constexpr bool travel_icon_covers(TravelIcon provided, TravelIcon required) {
  return provided == TravelIcon::kPlane || provided == required ||
         (required == TravelIcon::kBoot && (provided == TravelIcon::kCar || provided == TravelIcon::kBoat));
}

// ---- 80 Canonical Card Designs (0..79) & 102 2P Physical Card Instances (0..101) ---------------
enum class CardKind : std::uint8_t { kBasic = 0, kFear = 1, kItem = 2, kArtifact = 3 };
enum CardDesign : std::uint8_t {
  kCardFundingCar = 0, kCardFundingBoat = 1, kCardExplorationCar = 2, kCardExplorationBoat = 3,
  kCardFear = 4,
  kCardItemFirst = 5, kCardItemLast = 44,           // 40 Items: Pickaxe (5) .. Journal (44)
  kCardArtifactFirst = 45, kCardArtifactLast = 79,  // 35 Artifacts: Guiding Skull (45) .. Stone Jar (79)
};
constexpr int kNumCardDesigns = 80, kNumItems = 40, kNumArtifacts = 35, kNumFearCards = 19;
constexpr int kP0BasicInstFirst = 0, kP1BasicInstFirst = 4, kFearInstFirst = 8;
constexpr int kItemInstFirst = 27, kArtifactInstFirst = 67, kNumCardInstances = 102;
constexpr std::int8_t kEmptyCard = -1, kUnknownCard = -2;

struct CardDesignSpec {
  std::uint8_t design_id;
  CardKind kind;
  std::int8_t buy_cost;      // Coins for Items, Compasses for Artifacts, 0 for Basic/Fear
  std::int8_t vp;            // End-game VP (-1 Fear, 0 Basic, 1..3 Items/Artifacts)
  TravelVec travel;          // Top-left travel icons
  bool has_free_effect;      // Lightning bolt free action
  bool has_main_effect;      // Main action play (Artifacts require 1 Tablet from hand)
  bool has_pass_alt_effect;  // Chronometer (#10), Watch (#17), Sundial (Art #21)
  bool exiles_self_on_play;  // Rough Map, Airdrop, Flask, Hot Air Balloon, Whip, Bear Trap, Journal
  const char* name;
};

constexpr std::uint8_t instance_to_design(int inst_id) {
  if (inst_id < 4) return static_cast<std::uint8_t>(inst_id);
  if (inst_id < 8) return static_cast<std::uint8_t>(inst_id - 4);
  if (inst_id < kItemInstFirst) return kCardFear;
  if (inst_id < kArtifactInstFirst) return static_cast<std::uint8_t>(kCardItemFirst + inst_id - kItemInstFirst);
  return static_cast<std::uint8_t>(kCardArtifactFirst + inst_id - kArtifactInstFirst);
}
constexpr int design_to_unique_instance(int d) {
  if (d >= kCardItemFirst && d <= kCardItemLast) return kItemInstFirst + (d - kCardItemFirst);
  if (d >= kCardArtifactFirst && d <= kCardArtifactLast) return kArtifactInstFirst + (d - kCardArtifactFirst);
  return -1;
}

// ---- 15 Guardians, 12 Assistants, 17 Sites (5+10 L1+6 L2), 16 Idols, 18 Research Bonuses -------
constexpr int kNumGuardians = 15;
enum class GuardianBoon : std::uint8_t {
  kTravelPlane = 0, kTravelCar = 1, kTravelBoat = 2, kFreeExile = 3, kFreeDraw = 4, kFreeUpgrade = 5
};
struct GuardianSpec {
  std::uint8_t id;
  ResourceVec res_cost;
  TravelVec travel_cost;
  bool pay_card;
  GuardianBoon boon;
  const char* name;
};

constexpr int kNumAssistants = 12;
enum class AssistantEffect : std::uint8_t {
  kUpgradeResource = 0, kGainResources = 1, kBootToArrowhead = 2, kCoinToArrowOrJewel = 3,
  kExileCard = 4, kLootOrDraw = 5, kResOrTravel = 6, kBuyDiscount = 7
};
struct AssistantSideSpec {
  AssistantEffect effect;
  ResourceVec res_gain;
  TravelVec travel_alt;   // Travel value (#9/#10/#11) or boot cost (#5 Silver)
  std::int8_t coin_cost;
  std::int8_t buy_discount;
};
struct AssistantSpec {
  std::uint8_t id;
  bool is_main_action;    // Only #11 (Outfitter) is true; 0..10 are free actions
  AssistantSideSpec silver;
  AssistantSideSpec gold;
  const char* name;
};

constexpr int kNumCampsites = 5, kNumL1SiteTiles = 10, kNumL2SiteTiles = 6, kNumBoardSites = 17;
constexpr int kL1SiteFirst = 5, kL2SiteFirst = 13;  // 0..4 Campsites, 5..12 L1 (8), 13..16 L2 (4)

struct SiteTileSpec {
  std::uint8_t id;
  std::uint8_t tier;        // 0=Campsite, 1=Level I, 2=Level II
  ResourceVec res_gain;
  std::int8_t draw_cards;
  std::int8_t gain_fear;
  bool pay_card_for_jewel;  // Campsite 5
  bool or_buy_item_disc1;   // L1-6 (index 5): 2 Compasses OR Free Item (0 Coins)
};
struct BoardSiteSlotSpec {
  std::uint8_t site_id;     // 0..16
  std::uint8_t tier;        // 0=Campsite, 1=Level I (3 Compasses), 2=Level II (6 Compasses)
  std::int8_t discover_compass_cost;
  std::int8_t idol_slots;   // 0=Campsite, 1=L1 (face-up), 2=L2 (1 face-up + 1 face-down)
  std::array<TravelVec, kNumTemples> travel_cost;
  std::array<std::int8_t, kNumTemples> pos_x;
  std::array<std::int8_t, kNumTemples> pos_y;
};

enum class IdolBonus : std::uint8_t {
  kCompass = 0, kCoin = 1, kTablet = 2, kExileCard = 3, kRefreshAssistant = 4, kUpgradeResource = 5
};
constexpr int kNumIdolBonusKinds = 6;
constexpr int kNumIdolTiles = 16;        // 3xComp, 3xCoin, 3xTab, 3xExile, 2xRefresh, 2xUpgrade
constexpr int kNumIdolBoardEffects = 5;  // Slot actions: Coin->Jewel, +Arr, +Tab, +Coin+Comp, Draw

enum class ResearchBonus : std::uint8_t {
  kCompass = 0, kCoin = 1, kTablet = 2, kUpgradeResource = 3, kExileCard = 4, kDrawCard = 5
};
constexpr int kNumResearchBonusKinds = 6;
constexpr int kNumResearchBonusTiles = 18;  // 3 of each of the 6 kinds

// ---- Research Track Topology & Temple Tile Specs (Bird = 15 nodes, Snake = 15 nodes) -----------
constexpr int kBirdResearchNodes = 15, kSnakeResearchNodes = 15, kMaxResearchNodes = 18;
constexpr int kMaxResearchEdges = 28, kNumTempleBaseCosts = 3, kNumTempleStacks = 6;

enum class ResearchNodeEffect : std::uint8_t {
  kNone = 0, kGainResources = 1, kDrawCard = 2, kExileCard = 3, kRecruitSilverAssistant = 4,
  kUpgradeAssistant = 5, kRefreshAssistant = 6, kRescueAssistant = 7, kFreeArtifact = 8,
  kFreeOvercomeGuardian = 9, kGainFearCard = 10, kLostTempleBonusStack = 11
};
struct ResearchEdgeSpec {
  std::int8_t from_node;
  std::int8_t to_node;
  ResourceVec res_cost;
  bool sacrifice_supply_idol;  // Snake Row 3 -> Row 4 node 8 rescue bridge
  std::int8_t gain_fear;       // Explicit edge fear modifier (node fear on ResearchNodeSpec)
};
struct ResearchNodeSpec {
  std::int8_t node_id, row, col_x;                    // row 0..8 (0=Start, 8=Lost Temple)
  std::array<std::int8_t, 2> bonus_slot_min_players;  // 0=none, else min player count (2/3/4)
  bool shared_row_bonus_choice;                       // Snake Row 7 (node 13) shared 2-tile choice
  std::int8_t mag_vp;
  ResearchNodeEffect mag_effect;
  ResourceVec mag_res_gain;
  bool allow_notebook;
  std::int8_t note_vp;
  ResearchNodeEffect note_effect;
  ResourceVec note_res_gain;
};
struct TempleTileStackSpec {
  std::uint8_t stack_id;  // 0..5
  std::int8_t vp;         // 2, 2, 2, 6, 6, 11
  std::uint8_t base_mask; // Bitmask over 3 base costs: 0b001,0b010,0b100,0b011,0b110,0b111
};
struct TempleTrackSpec {
  TempleId temple_id;
  int num_nodes;
  std::array<ResearchNodeSpec, kMaxResearchNodes> nodes;
  int num_edges;
  std::array<ResearchEdgeSpec, kMaxResearchEdges> edges;
  std::array<ResourceVec, kNumTempleBaseCosts> temple_base_costs;
  std::array<TempleTileStackSpec, kNumTempleStacks> temple_stacks;
  std::array<std::int8_t, 4> lost_temple_rank_vp;  // {23, 21, 20, 19}
};

// ---- Unified Discrete Action Space (0..347, 2-head anchor-aligned + CLS globals) ---------------
constexpr int kActCardPrimaryBase = 0;           // 0..101: Play card effect / gain exiled item
constexpr int kActCardSecondaryBase = 102;       // 102..203: Travel / pay / exile / keep / pass-alt
constexpr int kActMarketBase = 204;              // 204..211: Buy/gain slot 0..5, 6=ItemTop, 7=ArtTop
constexpr int kActSitePrimaryBase = 212;         // 212..228: Dig / Discover / activate / dest 0..16
constexpr int kActSiteSecondaryBase = 229;       // 229..245: Overcome guardian / source site 0..16
constexpr int kActResearchMagBase = 246;         // 246..263: Advance Magnifying Glass to node 0..17
constexpr int kActResearchNoteBase = 264;        // 264..281: Advance Notebook to node 0..17
constexpr int kActTempleTileBase = 282;          // 282..287: Buy Temple tile stack 0..5
constexpr int kActAssistantPrimaryBase = 288;    // 288..299: Use/recruit/upgrade/refresh/rescue 0..11
constexpr int kActAssistantSecondaryBase = 300;  // 300..311: Travel-alt / Art-disc / swap / gold 0..11
constexpr int kActGuardianBoonBase = 312;        // 312..326: Spend overcome guardian boon 0..14
constexpr int kActPassRound = 327, kActConfirmOrSkip = 328, kActPayCoinsForPlane = 329, kActExileFearTile = 330;
constexpr int kActPlaceIdolSlotBase = 331;       // 331..335: Free action Idol slot bonus 0..4
constexpr int kActBinaryChoiceBase = 336;        // 336..337: Upgrade (Tab->Arr / Arr->Jew) or A/B
constexpr int kActArmyKnifeOptionBase = 338;     // 338..341: Army Knife options 0..3
constexpr int kActChooseResearchBonusBase = 342; // 342..347: Pick ResearchBonus kind 0..5
constexpr int kActionSpace = 348;

constexpr int decode_range(int a, int base, int n) { return (a >= base && a < base + n) ? a - base : -1; }
#define ARNAK_ACTION_CODEC(name, base, count) \
  constexpr int encode_##name(int idx) { return (base) + idx; } \
  constexpr int decode_##name(int act) { return decode_range(act, (base), (count)); }
ARNAK_ACTION_CODEC(card_primary, kActCardPrimaryBase, kNumCardInstances)
ARNAK_ACTION_CODEC(card_secondary, kActCardSecondaryBase, kNumCardInstances)
ARNAK_ACTION_CODEC(market_slot, kActMarketBase, kMarketSlotsWithDeckTop)
ARNAK_ACTION_CODEC(site_primary, kActSitePrimaryBase, kNumBoardSites)
ARNAK_ACTION_CODEC(site_secondary, kActSiteSecondaryBase, kNumBoardSites)
ARNAK_ACTION_CODEC(research_mag, kActResearchMagBase, kMaxResearchNodes)
ARNAK_ACTION_CODEC(research_note, kActResearchNoteBase, kMaxResearchNodes)
ARNAK_ACTION_CODEC(temple_tile, kActTempleTileBase, kNumTempleStacks)
ARNAK_ACTION_CODEC(assistant_primary, kActAssistantPrimaryBase, kNumAssistants)
ARNAK_ACTION_CODEC(assistant_secondary, kActAssistantSecondaryBase, kNumAssistants)
ARNAK_ACTION_CODEC(guardian_boon, kActGuardianBoonBase, kNumGuardians)
ARNAK_ACTION_CODEC(place_idol_slot, kActPlaceIdolSlotBase, kNumIdolBoardEffects)
ARNAK_ACTION_CODEC(binary_choice, kActBinaryChoiceBase, 2)
ARNAK_ACTION_CODEC(army_knife_option, kActArmyKnifeOptionBase, 4)
ARNAK_ACTION_CODEC(research_bonus_choice, kActChooseResearchBonusBase, kNumResearchBonusKinds)
#undef ARNAK_ACTION_CODEC

// ---- Static database accessors (defined in arnak_data.cpp) -------------------------------------
const std::array<CardDesignSpec, kNumCardDesigns>& card_designs();
const CardDesignSpec& card_design(int design_id);
const CardDesignSpec& card_instance_spec(int inst_id);
const std::array<GuardianSpec, kNumGuardians>& guardians();
const std::array<AssistantSpec, kNumAssistants>& assistants();
const std::array<SiteTileSpec, kNumCampsites>& campsite_specs();
const std::array<SiteTileSpec, kNumL1SiteTiles>& l1_site_tiles();
const std::array<SiteTileSpec, kNumL2SiteTiles>& l2_site_tiles();
const std::array<BoardSiteSlotSpec, kNumBoardSites>& board_site_slots();
const std::array<IdolBonus, kNumIdolTiles>& initial_idol_pool();
const std::array<ResearchBonus, kNumResearchBonusTiles>& initial_research_bonus_pool();
const TempleTrackSpec& temple_track(TempleId temple);
ResourceVec temple_stack_cost(TempleId temple, int stack_id);
std::string describe_action(int action_id);

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_ARNAK_DATA_H_
