#pragma once

// Hex geometry, the zoo maps and per-player zoo state (ark-nova-ai arknova/hexmap.py, maps.py).
// Every map has the same 58-space grid; cells are indexed 0..kMapCells-1 in sorted axial (q, r)
// order, so "sorted(cells)" in the Python engine is ascending cell index here. A set of cells is a
// CellMask (58 cells fit in 64 bits). What a cell is (terrain, placement bonus, Build II space)
// depends on the map: MapDef.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "arknova_cards.h"

namespace board_ai::arknova {

constexpr int kMapCells = 58;
using CellMask = std::uint64_t;

enum class Terrain : std::uint8_t { kPlain, kWater, kRock };

// The grid: position and neighbours, the same on every map.
struct MapCell {
  std::int8_t q = 0, r = 0;
  bool border = false;
  std::int8_t nbr[6] = {-1, -1, -1, -1, -1, -1};  // cell index or -1 (off the map)
};

const MapCell& map_cell(int i);
int cell_index(int q, int r);  // -1 when (q, r) is not on the map
CellMask neighbor_mask(CellMask cells);  // map cells adjacent to `cells`, excluding `cells`
int hex_distance(int a, int b);
inline int popcount(CellMask m) { return __builtin_popcountll(m); }

enum class BuildingKind : std::uint8_t {
  kEnclosure, kKiosk, kPavilion, kPettingZoo, kReptileHouse, kAviary, kUnique,
  kSmallAquarium, kLargeAquarium, kNumKinds
};
constexpr const char* kBuildingKindNames[] = {"enclosure", "kiosk", "pavilion", "petting_zoo",
                                              "reptile_house", "aviary", "unique",
                                              "small_aquarium", "large_aquarium"};
inline bool is_special(BuildingKind k) {
  return k == BuildingKind::kPettingZoo || k == BuildingKind::kReptileHouse || k == BuildingKind::kAviary ||
         k == BuildingKind::kSmallAquarium || k == BuildingKind::kLargeAquarium;
}
inline bool is_aquarium_kind(BuildingKind k) {
  return k == BuildingKind::kSmallAquarium || k == BuildingKind::kLargeAquarium;
}

// ---- zoo maps (map_rules.py: the special rule of each map reads its rule_cells) -------------

enum class MapRule : std::uint8_t {
  kNone,
  kObservationTower,   // +2 appeal when an empty standard enclosure next to a rule cell gets an animal
  kOutdoorArea,        // a standard enclosure next to a rule cell holds 2 more spaces
  kHarbor,             // once a rule cell is covered: once per turn, discard a hand card for 3 money
  kParkRestaurant,     // break income: 1 money per covered space next to a rule cell
  kResearchInstitute,  // once a rule cell is covered: ignore 1 condition when playing an animal
  kIceCream,           // all rule cells covered: break income of 1 money per kiosk
  kHollywood,          // covering a rule cell reveals cards until a sponsor (to the hand); all covered:
                       // sponsors cost 1 level less
  // The Zoo Map Packs (maps 9-14); `areas` holds the cells their rules read.
  kGeographical,   // a matching animal housed in a continent area takes that area's marker for a bonus
  kRescue,         // the rescue placement bonus may slide a discarded animal under the map (3 slots)
  kCaves,          // up to 3 stored cards, 2 money each at a break
  kAI,             // strength bonuses conceal the action card slots 1, 2, 4, 5
  kDrawingBoard,   // each of the 4 areas, once covered: its bonus now and at every break; no full-cover appeal
  kLagoon,         // every new association worker (the first one too) finds a person sponsor
  kTournament,     // Tournament 1, once its first left-edge token is taken: once per turn, discard a
                   // hand card for +1 strength on an action
};
// Geographical Zoo: a removed continent marker gives one of these (reputation 1, 4 money, Clever,
// 2 appeal, a free kiosk or pavilion); the last one also gives 1 conservation point.
enum GeoBonus : std::uint8_t { kGeoReputation, kGeoMoney, kGeoClever, kGeoAppeal, kGeoKioskPavilion, kNumGeoBonuses };
constexpr const char* kGeoBonusNames[] = {"reputation", "money", "clever", "appeal", "kiosk_or_pavilion"};
// Drawing Board: the 4 areas clockwise from the top give 3 money, 2 appeal, 1 reputation, Hunter 4.
constexpr int kDrawingBoardAreas = 4;
constexpr int kObservationAppeal = 2;
constexpr int kOutdoorExtraSize = 2;
constexpr int kHarborMoney = 3;

struct MapTerrain {
  Terrain terrain = Terrain::kPlain;
  PlacementBonus bonus = kPBNone;
  bool build2_only = false;
};
struct MapToken {
  Effect effect;  // amount 0: nothing
  bool repeats;   // paid again in every break once taken
  // A token whose reward is an animal ability (Snapping, Determination, Pouch) resolves that instead;
  // `effect` then only describes it to the encoder.
  Keyword ability = Keyword::kNone;
  std::int8_t ability_value = -1;
};
struct Prebuilt {
  BuildingKind kind;
  std::int8_t size;
  CellMask cells;
};
constexpr int kMaxMapAreas = 5;   // Geographical Zoo: one per continent; Drawing Board: 4 quarters
constexpr int kMaxLinkedSlots = 3;
// Slot bonuses are indexed by the slot being filled (0-based); an entry with amount 0 is "nothing".
// worker_slots[i]: hiring the (i+1)-th association worker (the first one is there from the start).
// linked_slots[i]: once a player has both i+1 partner zoos and i+1 universities (Zoo Map Pack 2).
struct MapDef {
  const char* key = "";   // the Python map name: "map0", "plan1" ... "plan8", "plana", "plan9" ...
  const char* name = "";
  std::array<MapTerrain, kMapCells> cells{};
  CellMask buildable = 0;  // plain cells
  MapRule rule = MapRule::kNone;
  CellMask rule_cells = 0;
  Effect partner_zoo_slots[kMaxPartnerZoos];
  Effect university_slots[kNumUniversities];
  Effect worker_slots[kMaxWorkers];
  Effect linked_slots[kMaxLinkedSlots];
  MapToken tokens[kNumMapTokens];
  std::int8_t n_prebuilt = 0;  // printed buildings every zoo starts with (Map A, Drawing Board)
  Prebuilt prebuilt[2];
  std::int8_t n_areas = 0;
  CellMask areas[kMaxMapAreas] = {};
  bool bga = false;  // one of Board Game Arena's maps
};
int num_maps();
// The maps a self-play game is dealt one of: every map marked for self-play, or (the arknova_bga
// variant) only those Board Game Arena deals.
const std::vector<int>& selfplay_maps(bool bga_only);
const MapDef& map_def(int m);
int map_by_key(const std::string& key);  // -1 when unknown

// A building shape as axial offsets. Shapes are identified by their sorted offset list.
struct Shape {
  std::int8_t n = 0;
  std::int8_t cells[kMaxShape][2] = {};
};
// SHAPES[(kind, size)]; throws for a pair with no standard shape.
const Shape& standard_shape(BuildingKind kind, int size);
bool has_standard_shape(BuildingKind kind, int size);
Shape card_shape(CardIdx sponsor);

// One distinct position of a shape on map `map` (hexmap._shape_positions).
struct ShapePosition {
  CellMask cells = 0;
  bool plain = false;
  bool all_water = false;
  std::int8_t non_plain = 0;  // rock + water cells covered by this position
  bool has_build2 = false;
  std::int8_t on_border = 0;
  std::int8_t rock = 0;   // rock cells adjacent to the position
  std::int8_t water = 0;  // water cells adjacent to the position
};
const std::vector<ShapePosition>& shape_positions(const Shape& base, int map);
// Shapes turn but are never mirrored, so a shape has at most this many distinct orientations.
constexpr int kMaxOrientations = 6;
// Which distinct rotation of `base` the placement `cells` is (0 <= index < kMaxOrientations).
// Together with the lowest covered cell it identifies the placement. Throws when the cells are
// not a rotation of the shape.
int placement_orientation(const Shape& base, CellMask cells);

constexpr int kMaxBuildings = kMapCells;  // every building covers at least one cell
constexpr std::int8_t kNoBuilding = -1;

struct Building {
  BuildingKind kind = BuildingKind::kEnclosure;
  std::int8_t size = 0;
  CellMask cells = 0;
  bool occupied = false;
  std::int8_t used = 0;
  CardIdx name = kNoCard;  // the sponsor card of a unique building
  std::int8_t extra_size = 0;
  int capacity() const { return size + extra_size; }
};

struct PlacementQuery {
  BuildingKind kind = BuildingKind::kEnclosure;
  int size = 0;
  bool build2 = false;
  const Shape* shape = nullptr;  // nullptr = the standard shape of (kind, size)
  int need_rock = 0, need_water = 0, min_border = 0;
  bool adjacent = true;
  bool any_terrain = false;
  bool water_only = false;          // Underwater Tunnel: must cover water spaces only
  bool allow_one_terrain = false;   // Build 4: may cover up to 1 rock or water space
  bool ignore_unique_limit = false; // Reconstruction: allow placing back an existing special building
};
inline bool is_aquarium(BuildingKind k) { return is_aquarium_kind(k); }
inline bool is_aquarium(const Building& b) {
  return is_aquarium_kind(b.kind) || (b.kind == BuildingKind::kUnique && b.name != kNoCard && card(b.name).id == 279);
}

struct Zoo {
  std::int8_t map = 0;  // map_def index
  std::int8_t n_buildings = 0;
  Building buildings[kMaxBuildings];
  std::int8_t cell_owner[kMapCells];

  Zoo();
  const MapDef& def() const { return map_def(map); }
  const MapTerrain& cell(int c) const { return def().cells[c]; }
  CellMask covered() const;
  // Legal positions sorted like the Python engine (by sorted cell list).
  std::vector<CellMask> legal_placements(const PlacementQuery& q) const;
  // Places a building and returns its id; `bonuses` receives the placement bonuses of the covered
  // cells in ascending cell order.
  int place(BuildingKind kind, int size, CellMask cells, CardIdx name, std::vector<PlacementBonus>* bonuses);
  // Takes building `id` off the map; the later buildings' ids drop by 1 (callers fix references).
  void remove(int id);
  int adjacent_terrain(CellMask cells, Terrain t) const;
  // Ids of buildings adjacent to building b, ascending.
  std::vector<int> adjacent_buildings(int b) const;
  int kiosk_income() const;
  // Break income of kiosk k alone: the buildings next to it that pay (see kiosk_income).
  int kiosk_income_of(int k) const;
  bool is_fully_covered() const;
  int count(BuildingKind kind) const;
};

// Sort key of a cell set: the ascending cell list, compared lexicographically.
bool cells_less(CellMask a, CellMask b);

}  // namespace board_ai::arknova
