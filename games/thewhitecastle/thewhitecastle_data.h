#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace board_ai::thewhitecastle {

// ---- Game & player capacity constants ----
inline constexpr int kMinPlayers = 2;
inline constexpr int kMaxPlayers = 4;
inline constexpr int kDefaultPlayers = 2;

inline constexpr int kNumRounds = 3;
inline constexpr int kTurnsPerRound = 3;
inline constexpr int kTotalPlayerTurns = kNumRounds * kTurnsPerRound;  // 9

inline constexpr int kNumColors = 3;
inline constexpr int kNumBridges = 3;
inline constexpr int kMaxDicePerBridge = 5;     // N + 1 (3 in 2P, 4 in 3P, 5 in 4P)
inline constexpr int kMaxTotalBridgeDice = 15;  // 3 * (N + 1)
inline constexpr int kMaxDraftPairs = 5;        // N + 1

inline constexpr int kMaxBasicResource = 7;     // Food, Iron, Mother-of-Pearl cap
inline constexpr int kMaxSeals = 5;             // Daimyo Seals cap (coins unbounded)
inline constexpr int kMaxClanSupply = 5;        // 5 Courtiers, 5 Gardeners, 5 Warriors per player
inline constexpr int kMaxPassagePos = 20;       // Passage of Time track: 0..20 (21 spaces)

constexpr int dice_per_bridge(int num_players) noexcept { return num_players + 1; }
constexpr int draft_pair_count(int num_players) noexcept { return num_players + 1; }
constexpr int regular_space_die_cap(int num_players) noexcept { return num_players == 2 ? 1 : 2; }

// ---- Die / bridge / row colors ----
enum DieColor : std::int8_t {
  kColorAny = -1,
  kColorRed = 0,    // Coral / Red (top personal row -> Courtiers)
  kColorBlack = 1,  // Black (middle personal row -> Gardeners)
  kColorWhite = 2,  // White (bottom personal row -> Warriors)
};

// ---- Three clans (aligned with Personal Domain rows 0=Red, 1=Black, 2=White) ----
enum ClanKind : std::int8_t {
  kClanNone = -1,
  kClanCourtier = 0,
  kClanGardener = 1,
  kClanWarrior = 2,
};

// ---- Lantern 7-reward summary indices ----
enum LanternRewardIdx : std::int8_t {
  kLanternFood = 0,
  kLanternIron = 1,
  kLanternPearl = 2,
  kLanternCoin = 3,
  kLanternSeal = 4,
  kLanternVp = 5,
  kLanternTime = 6,
  kNumLanternTypes = 7,
};

// ---- 6 Score Breakdown Categories (matches GameBundle & score_breakdown_head) ----
enum ScoreCategory : std::int8_t {
  kScoreInstantAndLantern = 0,  // In-game & lantern VP
  kScoreCourtiers = 1,          // Gate(1) + 1F(3) + 2F(6) + 3F(10)
  kScoreGardeners = 2,          // Sum of occupied garden card end-game VP
  kScoreWarriorsMult = 3,       // InnerCourtiers * (2*Yard0 + 1*Yard1 + 1*Yard2)
  kScoreTimeTrack = 4,          // Passage of Time track end-game VP (0/3/6/10..15)
  kScoreLeftoverResources = 5,  // floor((coins+seals)/5) + food/iron/pearl (3..6->1, 7->2)
  kNumScoreCategories = 6,
};

inline constexpr std::array<std::string_view, kNumScoreCategories> kScoreCategoryNames = {
    "instant_and_lantern",
    "courtiers",
    "gardeners",
    "warriors_mult",
    "time_track",
    "leftover_resources",
};

// ---- Atomic effect / reward types ----
enum class EffectKind : std::uint8_t {
  kNone = 0,
  kFood = 1,
  kIron = 2,
  kPearl = 3,
  kCoin = 4,
  kSeal = 5,
  kVp = 6,
  kTime = 7,
  kAnyResource = 8,
  kLantern = 9,
  kWell = 10,
  kCourtier = 11,
  kGardener = 12,
  kWarrior = 13,
  kPersonalDomain = 14,
  kCastleDieTileRed = 15,
  kCastleDieTileBlack = 16,
  kCastleDieTileWhite = 17,
  kCastleDieTileAny = 18,
  kAnyLightBlock = 19,
};

struct EffectAtom {
  EffectKind kind = EffectKind::kNone;
  std::int8_t amount = 0;
};

struct CardActionBlock {
  bool is_dark = false;         // true = dark principal-action banner; false = light reward banner
  std::int8_t seal_cost = 0;    // 1 on 1F Steward dark banners; 0 on 2F Diplomat dark banners
  std::array<EffectAtom, 2> effects{};
};

// ---- Card & tile static table counts ----
inline constexpr int kNumStartingResourceCards = 9;  // 1-based #1..#9 (#4 removed in Restricted)
inline constexpr int kRestrictedRemovedResourceCardId = 4;
inline constexpr int kNumDecreeCards = 3;            // 1=coin, 2=seal, 3=vp
inline constexpr int kNumStartingActionKinds = 3;    // 1=Courtier, 2=Warrior, 3=Gardener (2 copies each = 6 cards)
inline constexpr int kNumStartingActionCardsTotal = 6;
inline constexpr int kNumStewardCards = 15;          // 1-based #1..#15 (6 removed in 2P -> 9 kept)
inline constexpr int kNumDiplomatCards = 12;         // 1-based #1..#12 (3 removed in 2P -> 9 kept)
inline constexpr int kNumDaimyoCards = 9;            // 1-based #1..#9 (1 drawn per game)
inline constexpr int kNumGardenCards = 10;           // 1-based #1..#5 plant, #6..#10 rock
inline constexpr int kNumYardTiles = 8;              // 1-based #1..#8 (front=blue, back=yellow)
inline constexpr int kNumTrainingYards = 3;          // Yard 0 (BGA 1: 5 iron, 2x), Yard 1 (BGA 2: 3 iron, 1x), Yard 2 (BGA 3: 1 iron, 1x)
inline constexpr int kNumYardTileSlots = 4;          // Slot 0..1 in Yard 0 (Y/B), Slot 2 in Yard 1 (B), Slot 3 in Yard 2 (Y)
inline constexpr int kNumDieTiles = 15;              // 3 colors x 5 back rewards
inline constexpr int kNumCastleDieSlots = 13;        // 3 top diamond (-3,-2,-1) + 10 regular (1..10)
inline constexpr int kNumWellDieTileSlots = 2;       // Slots 11 & 12 (indices 13, 14 in 15-slot layout)

// ---- Castle Rooms (0..6) ----
enum CastleRoomId : std::int8_t {
  kRoomGate = 0,
  kRoomSteward0 = 1,   // 1F Left   (BGA main-board-steward-1)
  kRoomSteward1 = 2,   // 1F Middle (BGA main-board-steward-2)
  kRoomSteward2 = 3,   // 1F Right  (BGA main-board-steward-3)
  kRoomDiplomat0 = 4,  // 2F Left   (BGA main-board-diplomat-1)
  kRoomDiplomat1 = 5,  // 2F Right  (BGA main-board-diplomat-2)
  kRoomDaimyo = 6,     // 3F Top    (BGA main-board-daimyo)
  kNumCastleRooms = 7,
};

// ---- 11 Die Placement Action Spaces (0..10) ----
enum ActionSpaceId : std::int8_t {
  kSpaceSteward0 = 0,     // base 3, matches room die tiles
  kSpaceSteward1 = 1,     // base 3, matches room die tiles
  kSpaceSteward2 = 2,     // base 3, matches room die tiles
  kSpaceDiplomat0 = 3,    // base 4, matches room die tiles
  kSpaceDiplomat1 = 4,    // base 4, matches room die tiles
  kSpaceOutside0 = 5,     // base 5, any color -> Gardener OR Courtier
  kSpaceOutside1 = 6,     // base 5, any color -> Courtier OR Warrior
  kSpaceWell = 7,         // base 1, any color, unlimited -> +1 Seal + Well tiles 11 & 12
  kSpaceDomainRed = 8,    // base 6, Red only, limit 1
  kSpaceDomainBlack = 9,  // base 6, Black only, limit 1
  kSpaceDomainWhite = 10, // base 6, White only, limit 1
  kNumActionSpaces = 11,
};

inline constexpr int kNumMainBoardRegularSpaces = 7;  // spaces 0..6 (cap 1 in 2P, 2 in 3/4P)
inline constexpr int kNumMainBoardSpaces = 8;         // spaces 0..7 (7 = Well, unlimited)

// ---- 6 Garden Board Slots (3 bridges x [Rock, Plant]) ----
enum GardenSlotId : std::int8_t {
  kGardenRedRock = 0,
  kGardenRedPlant = 1,
  kGardenBlackRock = 2,
  kGardenBlackPlant = 3,
  kGardenWhiteRock = 4,
  kGardenWhitePlant = 5,
  kNumGardenSlots = 6,
};

// ---- Card Kind held in a player's Personal Action Card slot or Lantern history ----
enum class ActionCardKind : std::int8_t {
  kNone = 0,
  kStartingAction = 1,    // id 1..3
  kSteward = 2,           // id 1..15
  kDiplomat = 3,          // id 1..12
  kStartingResource = 4,  // id 1..9 (only in lantern history)
  kDecree = 5,            // id 1..3 (only in lantern history: 1=coin, 2=seal, 3=vp)
};

// ---- Decree IDs (1-based) ----
enum DecreeId : std::int8_t {
  kDecreeNone = 0,
  kDecreeCoin = 1,  // from Starting Resource #1 -> +1 Coin on lantern
  kDecreeSeal = 2,  // from Starting Resource #4 (restricted removed) -> +1 Seal on lantern
  kDecreeVp = 3,    // from Starting Resource #7 -> +1 VP on lantern
};

// ---- Static Component Definitions ----
struct StartingResourceCardDef {
  std::int8_t id = 0;               // 1..9 (BGA typeArg)
  bool restricted_removed = false;  // true for #4
  std::array<EffectAtom, 5> front_gains{};
  std::int8_t decree_id = kDecreeNone;
  LanternRewardIdx back_lantern = kLanternFood;
};

struct DecreeCardDef {
  std::int8_t id = 0;  // 1..3 (coin, seal, vp)
  LanternRewardIdx lantern_reward = kLanternCoin;
};

struct StartingActionCardDef {
  std::int8_t id = 0;        // 1=Courtier, 2=Warrior, 3=Gardener (2 physical copies each)
  std::int8_t copies = 2;
  ClanKind clan = kClanCourtier;
  EffectAtom front_action{};
  LanternRewardIdx back_lantern = kLanternTime;
};

struct StewardCardDef {
  std::int8_t id = 0;            // 1..15
  bool remove_in_2p = false;     // ♦ mark (#1,#3,#6,#8,#11,#14)
  ClanKind dark_clan = kClanCourtier;
  std::int8_t dark_row = 0;      // 0=Top, 1=Middle, 2=Bottom
  std::array<CardActionBlock, 3> rows{};  // Top, Middle, Bottom
  LanternRewardIdx back_lantern = kLanternCoin;
};

struct DiplomatCardDef {
  std::int8_t id = 0;            // 1..12
  bool remove_in_2p = false;     // ♦ mark (#1,#9,#12)
  ClanKind dark_clan = kClanCourtier;
  std::int8_t dark_row = 0;      // 0=Top (slot 1/2), 1=Bottom (slot 6/7)
  std::array<std::int8_t, kNumColors> domain_row_to_block{};  // domain row 0..2 -> blocks[0/1]
  std::array<CardActionBlock, 2> blocks{};  // Top, Bottom
  LanternRewardIdx back_lantern = kLanternVp;
};

struct DaimyoCardDef {
  std::int8_t id = 0;            // 1..9
  std::array<EffectAtom, 3> slots{};  // Left (1), Middle (2), Right (3)
};

enum class GardenKind : std::int8_t {
  kPlant = 0,  // #1..#5 (optional coin payment to trigger action)
  kRock = 1,   // #6..#10 (free immediate reward/action)
};

struct GardenCardDef {
  std::int8_t id = 0;            // 1..10
  GardenKind kind = GardenKind::kPlant;
  std::int8_t food_cost = 0;     // 1..5 food to place Gardener
  std::int8_t endgame_vp = 0;    // 1..9 VP
  std::int8_t trigger_coin_cost = 0;  // 3 or 4 coins on Plant cards; 0 on Rock cards
  EffectAtom effect{};
};

enum class TileSide : std::int8_t {
  kFront = 0,  // YardTile: Blue; DieTile: Color face
  kBack = 1,   // YardTile: Yellow; DieTile: Well reward face
};

struct YardTileDef {
  std::int8_t id = 0;            // 1..8
  EffectAtom blue_front{};       // Front (Blue)
  EffectAtom yellow_back{};      // Back (Yellow)
};

struct TrainingYardDef {
  std::int8_t yard_idx = 0;      // 0..2 (BGA 1..3)
  std::int8_t bga_id = 1;        // 1..3
  std::int8_t iron_cost = 0;     // 5, 3, 1
  std::int8_t warrior_weight = 1;// 2, 1, 1 (multiplied by inner-castle courtiers)
  std::int8_t num_tile_slots = 1;// 2 for Yard 0, 1 for Yard 1 & Yard 2
  std::array<std::int8_t, 2> tile_slots{{-1, -1}};
  std::array<TileSide, 2> slot_sides{{TileSide::kBack, TileSide::kFront}};
};

struct DieTileDef {
  std::int8_t id = 0;            // 1..15
  DieColor front_color = kColorRed;
  EffectAtom back_reward{};      // Coin, AnyResource, Food, Pearl, Iron
};

struct DieTileSlotDef {
  std::int8_t slot_idx = 0;      // 0..14 (0..2 = BGA -3..-1; 3..12 = BGA 1..10; 13..14 = BGA 11..12)
  std::int8_t bga_slot_id = 0;   // -3..-1, 1..12
  CastleRoomId room = kRoomGate; // kRoomSteward0..2 or kRoomDiplomat0..1 (kRoomGate for Well 11..12)
  std::int8_t card_row = -1;     // 0..2 for 1F; 0..1 for 2F; -1 for Well
  bool is_diamond_top = false;   // true for -3, -2, -1
  bool is_well = false;          // true for 11, 12
};

struct PassageSpaceDef {
  std::int8_t pos = 0;              // 0..20
  std::int8_t season = 0;           // 0=Start(0), 1=Season1(1..5), 2=Season2(6..10), 3=Season3(11..14), 4=Season4(15..20)
  std::int8_t entry_seal_cost = 0;  // Seals required to step onto this space from pos-1 (1 at 6, 2 at 11, 3 at 15)
  std::int8_t endgame_vp = 0;       // 0..5->0, 6..10->3, 11..14->6, 15..20->10..15
};

struct PersonalDomainRowDef {
  std::int8_t row_idx = 0;          // 0=Top(Red/Courtiers), 1=Middle(Black/Gardeners), 2=Bottom(White/Warriors)
  DieColor die_color = kColorRed;
  std::int8_t printed_base_val = 6;
  ClanKind clan = kClanCourtier;
  EffectAtom permanent_output{};
  std::array<EffectAtom, kMaxClanSupply> slot_outputs{};  // Slots 0..4 (left-to-right, revealed as clan members deploy)
};

// ---- Belief Network 38 Card Classes & 6 Card-Back Groups ----
inline constexpr int kNumBeliefCardClasses = 38;
inline constexpr int kNumBeliefCardGroups = 6;

enum BeliefCardGroup : std::int8_t {
  kBeliefGroupStewardCoin = 0,       // Classes 0..14  (1F Stewards #1..#15, +1 Coin back)
  kBeliefGroupDiplomatVp = 1,        // Classes 15..26 (2F Diplomats #1..#12, +1 VP back)
  kBeliefGroupStartResPearl = 2,     // Classes 27..29 (Starting Resource #1..#3, +1 Pearl back)
  kBeliefGroupStartResIron = 3,      // Classes 30..31 (Starting Resource #5..#6, +1 Iron back; #4 removed)
  kBeliefGroupStartResFood = 4,      // Classes 32..34 (Starting Resource #7..#9, +1 Food back)
  kBeliefGroupStartActTime = 5,      // Classes 35..37 (Starting Action #1..#3, +1 Time back, 2 copies each)
};

int card_to_belief_class(ActionCardKind kind, int card_id) noexcept;
void belief_class_to_card(int cls, ActionCardKind& out_kind, int& out_card_id) noexcept;
BeliefCardGroup belief_class_group(int cls) noexcept;
LanternRewardIdx belief_group_lantern_reward(BeliefCardGroup grp) noexcept;
int belief_class_pool_copies(int cls, int num_players) noexcept;

// ---- Flat Action Space (kActionSpace = kNumActions = 256; active IDs 0..150) ----
inline constexpr int kActionSpace = 256;
inline constexpr int kNumActions = 256;
inline constexpr int kMaxActiveActionId = 150;

// [0..4] Draft starting pair (k in 0..4)
inline constexpr int kActDraftPickBase = 0;
inline constexpr int kActDraftPickCount = 5;

// [5..7] Gain 1 chosen basic resource (0=Food, 1=Iron, 2=Pearl)
inline constexpr int kActGainResourceBase = 5;
inline constexpr int kActGainFood = 5;
inline constexpr int kActGainIron = 6;
inline constexpr int kActGainPearl = 7;

// [8..73] Place bridge-end die: 8 + ((bridge*2 + end)*11 + space)
inline constexpr int kActPlaceDieBase = 8;
inline constexpr int kActPlaceDieCount = 66;  // 3 bridges * 2 ends * 11 spaces

// [74..76] Choose matching color row in 1F/2F room (row in 0..2)
inline constexpr int kActChooseMatchingRowBase = 74;
inline constexpr int kActChooseMatchingRowCount = 3;

// [77..79] Choose principal clan action (Outside the Walls): 77=Courtier, 78=Warrior, 79=Gardener
inline constexpr int kActChooseClanActionBase = 77;
inline constexpr int kActChooseCourtier = 77;
inline constexpr int kActChooseWarrior = 78;
inline constexpr int kActChooseGardener = 79;

// [80..81] 5-Iron Training Yard dual-tile execution order
inline constexpr int kActYardOrderLeftFirst = 80;
inline constexpr int kActYardOrderRightFirst = 81;

// [82..98] Courtier actions (82=enter Gate; 83..98=16 social-climbing transitions)
inline constexpr int kActCourtierMoveBase = 82;
inline constexpr int kActCourtierEnterGate = 82;
inline constexpr int kActCourtierClimbBase = 83;
inline constexpr int kNumCourtierMoves = 17;

struct CourtierMoveDef {
  int action_id = 0;          // 82..98
  CastleRoomId from_room = kRoomGate;  // -1 (cast) for supply -> Gate on 82
  CastleRoomId to_room = kRoomGate;
  std::int8_t floors_climbed = 0;
  std::int8_t coin_cost = 0;
  std::int8_t pearl_cost = 0;
};

// [99..101] Choose light-background block on newly acquired card (block_idx in 0..2)
inline constexpr int kActChooseLightBlockBase = 99;
inline constexpr int kActChooseLightBlockCount = 3;

// [102..104] Choose empty 3F Daimyo card bonus slot (slot in 0..2)
inline constexpr int kActChooseDaimyoSlotBase = 102;
inline constexpr int kActChooseDaimyoSlotCount = 3;

// [105..107] Assign Warrior to Training Yard (yard in 0..2: 5/3/1 iron)
inline constexpr int kActAssignWarriorBase = 105;
inline constexpr int kActAssignWarriorCount = 3;

// [108..113] Assign Gardener to Garden slot (0..5: RedRock, RedPlant, BlackRock, BlackPlant, WhiteRock, WhitePlant)
inline constexpr int kActAssignGardenerBase = 108;
inline constexpr int kActAssignGardenerCount = 6;

// [114..115] Optional Plant Garden coin payment trigger
inline constexpr int kActPlantGardenPay = 114;
inline constexpr int kActPlantGardenSkip = 115;

// [116..118] Bonus action: activate Personal Domain row (row in 0..2)
inline constexpr int kActBonusPersonalDomainBase = 116;
inline constexpr int kActBonusPersonalDomainCount = 3;

// [119..131] Bonus action: activate Castle die tile slot (slot_idx in 0..12: -3..-1, 1..10)
inline constexpr int kActChooseCastleDieTileBase = 119;
inline constexpr int kActChooseCastleDieTileCount = 13;

// [132..139] Bonus action: activate any light block in Castle (0..5 = 1F 3 cards x 2 light; 6..7 = 2F 2 cards x 1 light)
inline constexpr int kActChooseAnyLightBlockBase = 132;
inline constexpr int kActChooseAnyLightBlockCount = 8;

// [140..143] Passage of Time season checkpoint payment choice
inline constexpr int kActPassageStop = 140;
inline constexpr int kActPassagePay1Seal = 141;
inline constexpr int kActPassagePay2Seals = 142;
inline constexpr int kActPassagePay3Seals = 143;

// [144..148] Free Daimyo Seal exchanges & phase confirmation
inline constexpr int kActSealExchangeBase = 144;
inline constexpr int kActSealToCoin = 144;
inline constexpr int kActSealsToFood = 145;
inline constexpr int kActSealsToIron = 146;
inline constexpr int kActSealsToPearl = 147;
inline constexpr int kActConfirmEndSealPhase = 148;

// [149..150] Steward dark action 1-seal payment confirmation
inline constexpr int kActSkipSealAction = 149;
inline constexpr int kActPaySealAction = 150;

// ---- Action Encoding / Decoding Helpers ----
constexpr int encode_place_die_action(int bridge, int end_right, int space) noexcept {
  return kActPlaceDieBase + ((bridge * 2 + end_right) * kNumActionSpaces + space);
}
constexpr void decode_place_die_action(int action, int& bridge, int& end_right, int& space) noexcept {
  const int rel = action - kActPlaceDieBase;
  space = rel % kNumActionSpaces;
  const int be = rel / kNumActionSpaces;
  end_right = be & 1;
  bridge = be >> 1;
}
constexpr int encode_choose_clan_action(ClanKind clan) noexcept {
  return clan == kClanCourtier ? kActChooseCourtier
                               : (clan == kClanWarrior ? kActChooseWarrior : kActChooseGardener);
}
constexpr ClanKind decode_choose_clan_action(int action) noexcept {
  return action == kActChooseCourtier
             ? kClanCourtier
             : (action == kActChooseWarrior ? kClanWarrior
                                            : (action == kActChooseGardener ? kClanGardener : kClanNone));
}

// ---- Static Table Accessors (1-based IDs for BGA cards/tiles, 0-based for board arrays) ----
inline constexpr std::array<std::int8_t, kNumActionSpaces> kActionSpaceBaseValues = {
    3, 3, 3, 4, 4, 5, 5, 1, 6, 6, 6};
inline constexpr std::array<std::int8_t, kNumCastleRooms> kCastleRoomFloors = {0, 1, 1, 1, 2, 2, 3};
inline constexpr std::array<std::int8_t, kNumCastleRooms> kCastleRoomEndgameVp = {1, 3, 3, 3, 6, 6, 10};

const std::array<StartingResourceCardDef, kNumStartingResourceCards>& starting_resource_cards() noexcept;
const StartingResourceCardDef& starting_resource_card(int id_1based);
const std::array<DecreeCardDef, kNumDecreeCards>& decree_cards() noexcept;
const DecreeCardDef& decree_card(int id_1based);
const std::array<StartingActionCardDef, kNumStartingActionKinds>& starting_action_cards() noexcept;
const StartingActionCardDef& starting_action_card(int id_1based);
const std::array<StewardCardDef, kNumStewardCards>& steward_cards() noexcept;
const StewardCardDef& steward_card(int id_1based);
const std::array<DiplomatCardDef, kNumDiplomatCards>& diplomat_cards() noexcept;
const DiplomatCardDef& diplomat_card(int id_1based);
const std::array<DaimyoCardDef, kNumDaimyoCards>& daimyo_cards() noexcept;
const DaimyoCardDef& daimyo_card(int id_1based);
const std::array<GardenCardDef, kNumGardenCards>& garden_cards() noexcept;
const GardenCardDef& garden_card(int id_1based);
const std::array<YardTileDef, kNumYardTiles>& yard_tiles() noexcept;
const YardTileDef& yard_tile(int id_1based);
const std::array<TrainingYardDef, kNumTrainingYards>& training_yards() noexcept;
const std::array<DieTileDef, kNumDieTiles>& die_tiles() noexcept;
const DieTileDef& die_tile(int id_1based);
int find_die_tile_id(DieColor front_color, EffectKind back_reward) noexcept;
const std::array<DieTileSlotDef, kNumDieTiles>& die_tile_slots() noexcept;
const std::array<PassageSpaceDef, kMaxPassagePos + 1>& passage_track() noexcept;
const std::array<PersonalDomainRowDef, kNumColors>& personal_domain_rows() noexcept;
const std::array<CourtierMoveDef, kNumCourtierMoves>& courtier_moves() noexcept;
void decode_any_light_block_slot(int choice_idx_0_to_7,
                                 const std::array<std::int8_t, 3>& steward_room_cards,
                                 const std::array<std::int8_t, 2>& diplomat_room_cards,
                                 CastleRoomId& out_room,
                                 int& out_block_idx) noexcept;

constexpr int resource_endgame_vp(int count) noexcept {
  return count >= 7 ? 2 : (count >= 3 ? 1 : 0);
}
constexpr int passage_endgame_vp(int pos) noexcept {
  if (pos <= 5) return 0;
  if (pos <= 10) return 3;
  if (pos <= 14) return 6;
  return 10 + (pos - 15);
}

}  // namespace board_ai::thewhitecastle
