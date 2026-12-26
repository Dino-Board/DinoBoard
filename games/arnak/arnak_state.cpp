#include "games/arnak/arnak_state.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/core/rng_salt.h"
#include "engine/core/schema_hash.h"
#include "engine/core/viz_runtime.h"
#include "games/arnak/arnak_budget.h"

namespace board_ai::arnak {
namespace {

template <typename It>
void shuffle_range(It first, It last, std::mt19937_64& rng) {
  const auto n = std::distance(first, last);
  for (auto i = n - 1; i > 0; --i) {
    std::uniform_int_distribution<decltype(i)> dist(0, i);
    std::iter_swap(first + i, first + dist(rng));
  }
}

static_assert(std::is_standard_layout_v<ArnakStateData>,
              "ArnakStateData must remain standard-layout for offset table.");

enum class ElemKind : std::uint8_t { kI8 = 0, kU8 = 1, kI32 = 2 };
enum class VisKind : std::uint8_t { kPublic = 0, kOwnerAxis0 = 1, kHidden = 2 };

struct FieldDesc {
  const char* name;
  std::size_t offset;
  ElemKind elem;
  VisKind vis;
  std::uint8_t rank;
  int d0;
  int d1;
  int total_slots;
};

constexpr FieldDesc pub_s(const char* name, std::size_t off, ElemKind e = ElemKind::kI8) {
  return {name, off, e, VisKind::kPublic, 0, 1, 1, 1};
}
constexpr FieldDesc pub_1d(const char* name, std::size_t off, int d0, ElemKind e = ElemKind::kI8) {
  return {name, off, e, VisKind::kPublic, 1, d0, 1, d0};
}
constexpr FieldDesc pub_2d(const char* name, std::size_t off, int d0, int d1) {
  return {name, off, ElemKind::kI8, VisKind::kPublic, 2, d0, d1, d0 * d1};
}
constexpr FieldDesc own_2d(const char* name, std::size_t off, int d0, int d1) {
  return {name, off, ElemKind::kI8, VisKind::kOwnerAxis0, 2, d0, d1, d0 * d1};
}
constexpr FieldDesc hid_1d(const char* name, std::size_t off, int d0) {
  return {name, off, ElemKind::kI8, VisKind::kHidden, 1, d0, 1, d0};
}
constexpr FieldDesc hid_2d(const char* name, std::size_t off, int d0, int d1) {
  return {name, off, ElemKind::kI8, VisKind::kHidden, 2, d0, d1, d0 * d1};
}

constexpr std::size_t elem_bytes(ElemKind e) {
  return e == ElemKind::kI32 ? sizeof(std::int32_t) : sizeof(std::int8_t);
}

constexpr std::array<FieldDesc, 84> kFields = {{
    // 1. ALL_PUBLIC fields (0..68)
    pub_s("temple_id", offsetof(ArnakStateData, temple_id)),
    pub_s("round", offsetof(ArnakStateData, round)),
    pub_s("first_player", offsetof(ArnakStateData, first_player)),
    pub_s("current_player", offsetof(ArnakStateData, current_player)),
    pub_s("turn_owner", offsetof(ArnakStateData, turn_owner)),
    pub_s("sub_phase", offsetof(ArnakStateData, sub_phase)),
    pub_s("main_action_done", offsetof(ArnakStateData, main_action_done)),
    pub_1d("passed", offsetof(ArnakStateData, passed), kNumPlayers),
    pub_s("game_over", offsetof(ArnakStateData, game_over)),
    pub_s("moon_staff_split", offsetof(ArnakStateData, moon_staff_split)),
    pub_s("step_count", offsetof(ArnakStateData, step_count), ElemKind::kI32),

    pub_2d("resources", offsetof(ArnakStateData, resources), kNumPlayers, kNumResources),
    pub_1d("free_archaeologists", offsetof(ArnakStateData, free_archaeologists), kNumPlayers),
    pub_1d("supply_idols", offsetof(ArnakStateData, supply_idols), kNumPlayers),
    pub_1d("idol_slots_used", offsetof(ArnakStateData, idol_slots_used), kNumPlayers),
    pub_1d("fear_tiles", offsetof(ArnakStateData, fear_tiles), kNumPlayers),
    pub_1d("war_mask_active", offsetof(ArnakStateData, war_mask_active), kNumPlayers),
    pub_1d("ocarina_active", offsetof(ArnakStateData, ocarina_active), kNumPlayers),
    pub_1d("mag_node", offsetof(ArnakStateData, mag_node), kNumPlayers),
    pub_1d("note_node", offsetof(ArnakStateData, note_node), kNumPlayers),
    pub_1d("lost_temple_rank", offsetof(ArnakStateData, lost_temple_rank), kNumPlayers),
    pub_1d("temple_stack_counts", offsetof(ArnakStateData, temple_stack_counts), kNumTempleStacks),
    pub_2d("player_temple_tiles", offsetof(ArnakStateData, player_temple_tiles), kNumPlayers, 3),

    pub_1d("card_row", offsetof(ArnakStateData, card_row), kMarketRowSize),
    pub_1d("exile_cards", offsetof(ArnakStateData, exile_cards), kNumCardInstances),
    pub_s("exile_count", offsetof(ArnakStateData, exile_count)),

    pub_1d("site_discovered", offsetof(ArnakStateData, site_discovered), kNumBoardSites),
    pub_1d("site_tile", offsetof(ArnakStateData, site_tile), kNumBoardSites),
    pub_1d("site_occupant", offsetof(ArnakStateData, site_occupant), kNumBoardSites),
    pub_1d("site_guardian", offsetof(ArnakStateData, site_guardian), kNumBoardSites),
    pub_1d("site_faceup_idol", offsetof(ArnakStateData, site_faceup_idol), kNumBoardSites),
    pub_1d("site_has_facedown_idol", offsetof(ArnakStateData, site_has_facedown_idol), kNumBoardSites),

    pub_2d("node_bonus_tiles", offsetof(ArnakStateData, node_bonus_tiles), kMaxResearchNodes, kMaxNodeBonuses),
    pub_1d("node_bonus_count", offsetof(ArnakStateData, node_bonus_count), kMaxResearchNodes),

    pub_1d("supply_assistant_top", offsetof(ArnakStateData, supply_assistant_top), kSupplyAssistants2P),
    pub_1d("supply_assistant_count", offsetof(ArnakStateData, supply_assistant_count), kSupplyAssistants2P),
    pub_s("snake_rescue_top", offsetof(ArnakStateData, snake_rescue_top)),
    pub_s("snake_rescue_count", offsetof(ArnakStateData, snake_rescue_count)),

    pub_2d("player_assistants", offsetof(ArnakStateData, player_assistants), kNumPlayers, kMaxOwnedAssistants),
    pub_1d("player_assistant_count", offsetof(ArnakStateData, player_assistant_count), kNumPlayers),
    pub_2d("player_assistant_gold", offsetof(ArnakStateData, player_assistant_gold), kNumPlayers, kMaxOwnedAssistants),
    pub_2d("player_assistant_exhausted", offsetof(ArnakStateData, player_assistant_exhausted), kNumPlayers, kMaxOwnedAssistants),

    pub_2d("player_guardians", offsetof(ArnakStateData, player_guardians), kNumPlayers, kNumGuardians),
    pub_1d("player_guardian_count", offsetof(ArnakStateData, player_guardian_count), kNumPlayers),
    pub_2d("player_guardian_boon_used", offsetof(ArnakStateData, player_guardian_boon_used), kNumPlayers, kNumGuardians),

    pub_2d("play_area", offsetof(ArnakStateData, play_area), kNumPlayers, kMaxPlayAreaSize),
    pub_1d("play_area_count", offsetof(ArnakStateData, play_area_count), kNumPlayers),
    pub_1d("hand_count", offsetof(ArnakStateData, hand_count), kNumPlayers),
    pub_1d("deck_count", offsetof(ArnakStateData, deck_count), kNumPlayers),

    pub_s("item_deck_count", offsetof(ArnakStateData, item_deck_count)),
    pub_s("artifact_deck_count", offsetof(ArnakStateData, artifact_deck_count)),
    pub_s("fear_deck_count", offsetof(ArnakStateData, fear_deck_count)),
    pub_s("l1_site_deck_count", offsetof(ArnakStateData, l1_site_deck_count)),
    pub_s("l2_site_deck_count", offsetof(ArnakStateData, l2_site_deck_count)),
    pub_s("guardian_deck_count", offsetof(ArnakStateData, guardian_deck_count)),
    pub_s("lost_temple_bonus_count", offsetof(ArnakStateData, lost_temple_bonus_count)),

    pub_s("pending_mode", offsetof(ArnakStateData, pending_mode)),
    pub_s("pending_target", offsetof(ArnakStateData, pending_target)),
    pub_s("pending_source", offsetof(ArnakStateData, pending_source)),
    pub_s("pending_discount", offsetof(ArnakStateData, pending_discount)),
    pub_s("pending_optional", offsetof(ArnakStateData, pending_optional)),
    pub_s("pending_count", offsetof(ArnakStateData, pending_count)),
    pub_s("pending_flags", offsetof(ArnakStateData, pending_flags), ElemKind::kU8),
    pub_s("pending_mask", offsetof(ArnakStateData, pending_mask), ElemKind::kU8),
    pub_1d("pending_travel_req", offsetof(ArnakStateData, pending_travel_req), kNumTravelIcons),
    pub_1d("queued_phase", offsetof(ArnakStateData, queued_phase), kMaxQueuedEffects),
    pub_1d("queued_mode", offsetof(ArnakStateData, queued_mode), kMaxQueuedEffects),
    pub_1d("queued_arg", offsetof(ArnakStateData, queued_arg), kMaxQueuedEffects),
    pub_s("queued_count", offsetof(ArnakStateData, queued_count)),

    // 2. OWNER_ONLY_FIRST_AXIS fields (69..72)
    own_2d("hand", offsetof(ArnakStateData, hand), kNumPlayers, kMaxHandSize),
    own_2d("pending_private_cards", offsetof(ArnakStateData, pending_private_cards), kNumPlayers, kMaxPendingPrivate),
    own_2d("pending_private_assistants", offsetof(ArnakStateData, pending_private_assistants), kNumPlayers, kMaxPendingPrivate),
    own_2d("pending_private_bonuses", offsetof(ArnakStateData, pending_private_bonuses), kNumPlayers, kMaxPendingPrivate),

    // 3. ALL_HIDDEN fields (73..83)
    hid_2d("deck", offsetof(ArnakStateData, deck), kNumPlayers, kMaxPlayerDeckSize),
    hid_1d("item_deck", offsetof(ArnakStateData, item_deck), kNumItems),
    hid_1d("artifact_deck", offsetof(ArnakStateData, artifact_deck), kNumArtifacts),
    hid_1d("fear_deck", offsetof(ArnakStateData, fear_deck), kNumFearCards),
    hid_1d("l1_site_deck", offsetof(ArnakStateData, l1_site_deck), kNumL1SiteTiles),
    hid_1d("l2_site_deck", offsetof(ArnakStateData, l2_site_deck), kNumL2SiteTiles),
    hid_1d("guardian_deck", offsetof(ArnakStateData, guardian_deck), kNumGuardians),
    hid_1d("site_facedown_idol", offsetof(ArnakStateData, site_facedown_idol), kNumBoardSites),
    hid_1d("lost_temple_bonus_stack", offsetof(ArnakStateData, lost_temple_bonus_stack), kMaxLostTempleBonuses),
    hid_2d("supply_assistant_under", offsetof(ArnakStateData, supply_assistant_under), kSupplyAssistants2P, kMaxUnderAssistants),
    hid_1d("snake_rescue_under", offsetof(ArnakStateData, snake_rescue_under), 3),
}};

constexpr bool verify_full_struct_coverage() {
  if (kFields[0].offset != 0) return false;
  for (std::size_t i = 1; i < kFields.size(); ++i) {
    const std::size_t prev_end =
        kFields[i - 1].offset + static_cast<std::size_t>(kFields[i - 1].total_slots) * elem_bytes(kFields[i - 1].elem);
    if (kFields[i].offset < prev_end) return false;
    const std::size_t gap = kFields[i].offset - prev_end;
    const std::size_t max_pad = kFields[i].elem == ElemKind::kI32 ? 3 : 0;
    if (gap > max_pad) return false;
  }
  const auto& last = kFields.back();
  const std::size_t end_off = last.offset + static_cast<std::size_t>(last.total_slots) * elem_bytes(last.elem);
  return end_off <= sizeof(ArnakStateData) && (sizeof(ArnakStateData) - end_off) < alignof(ArnakStateData);
}
static_assert(verify_full_struct_coverage(), "kFields must cover 100% of ArnakStateData without gaps.");

inline int linear_slot_index(const FieldDesc& f, const std::vector<int>& idx) {
  if (f.rank == 0) return 0;
  if (f.rank == 1) return idx[0];
  return idx[0] * f.d1 + idx[1];
}

inline int read_slot_int(const ArnakStateData& d, const FieldDesc& f, int k) {
  const auto* base = reinterpret_cast<const unsigned char*>(&d) + f.offset;
  if (f.elem == ElemKind::kI8) return static_cast<int>(reinterpret_cast<const std::int8_t*>(base)[k]);
  if (f.elem == ElemKind::kU8) return static_cast<int>(reinterpret_cast<const std::uint8_t*>(base)[k]);
  std::int32_t v = 0;
  std::memcpy(&v, base + static_cast<std::size_t>(k) * sizeof(std::int32_t), sizeof(std::int32_t));
  return static_cast<int>(v);
}

inline void write_slot_int(ArnakStateData& d, const FieldDesc& f, int k, int v) {
  auto* base = reinterpret_cast<unsigned char*>(&d) + f.offset;
  if (f.elem == ElemKind::kI8) {
    reinterpret_cast<std::int8_t*>(base)[k] = static_cast<std::int8_t>(v);
  } else if (f.elem == ElemKind::kU8) {
    reinterpret_cast<std::uint8_t*>(base)[k] = static_cast<std::uint8_t>(v);
  } else {
    const auto v32 = static_cast<std::int32_t>(v);
    std::memcpy(base + static_cast<std::size_t>(k) * sizeof(std::int32_t), &v32, sizeof(std::int32_t));
  }
}

inline int any_to_scalar_int(const std::any& value) {
  if (value.type() == typeid(int)) return std::any_cast<int>(value);
  if (value.type() == typeid(std::int8_t)) return static_cast<int>(std::any_cast<std::int8_t>(value));
  if (value.type() == typeid(std::uint8_t)) return static_cast<int>(std::any_cast<std::uint8_t>(value));
  if (value.type() == typeid(std::int64_t)) return static_cast<int>(std::any_cast<std::int64_t>(value));
  throw std::invalid_argument("ArnakState::write_field_slot: unsupported std::any value type");
}

}  // namespace

const viz::VisibilitySchema& arnak_visibility_schema() {
  static const viz::VisibilitySchema kSchema = []() {
    viz::VisibilitySchema s;
    s.n_players = kNumPlayers;
    s.fields.reserve(kFields.size());
    for (const auto& f : kFields) {
      std::vector<int> shape;
      if (f.rank == 1) shape = {f.d0};
      else if (f.rank == 2) shape = {f.d0, f.d1};
      viz::VizTensor vt;
      if (f.vis == VisKind::kPublic) vt = viz::all_public(shape, kNumPlayers);
      else if (f.vis == VisKind::kOwnerAxis0) vt = viz::owner_only_first_axis(shape, kNumPlayers);
      else vt = viz::all_hidden(shape, kNumPlayers);
      viz::declare_field(s, f.name, std::move(vt));
    }
    return s;
  }();
  return kSchema;
}

ArnakState::ArnakState(TempleMode mode, std::uint64_t seed) : mode_(mode) {
  reset_with_seed(seed);
}

StateHash64 ArnakState::state_hash() const {
  Hasher h;
  for (const auto& f : kFields) {
    const auto* ptr = reinterpret_cast<const unsigned char*>(&data_) + f.offset;
    h.combine_bytes(ptr, static_cast<std::size_t>(f.total_slots) * elem_bytes(f.elem));
  }
  h.add(step_count());
  return h.finalize();
}

void ArnakState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& f = kFields[static_cast<std::size_t>(fid)];
  h.add(read_slot_int(data_, f, linear_slot_index(f, idx)));
}

void ArnakState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const {
  const auto& f = kFields[static_cast<std::size_t>(fid)];
  const std::uint64_t fid_hi = static_cast<std::uint64_t>(fid) << 32;
  const int n = f.total_slots;
  if (v.is_all_visible_for(perspective)) {
    for (int k = 0; k < n; ++k) {
      h.combine(fid_hi | static_cast<std::uint64_t>(k));
      h.add(read_slot_int(data_, f, k));
    }
    return;
  }
  if (v.is_all_hidden_for(perspective)) {
    for (int k = 0; k < n; ++k) {
      h.combine(fid_hi | static_cast<std::uint64_t>(k));
      h.combine(kHiddenHashSentinel);
    }
    return;
  }
  const std::size_t stride = static_cast<std::size_t>(v.viewer_count());
  const std::uint8_t* vdata = v.data.data() + static_cast<std::size_t>(perspective);
  for (int k = 0; k < n; ++k) {
    h.combine(fid_hi | static_cast<std::uint64_t>(k));
    if (vdata[static_cast<std::size_t>(k) * stride]) {
      h.add(read_slot_int(data_, f, k));
    } else {
      h.combine(kHiddenHashSentinel);
    }
  }
}

void ArnakState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  const auto& f = kFields[static_cast<std::size_t>(fid)];
  write_slot_int(data_, f, linear_slot_index(f, idx), -1);
}

void ArnakState::mask_field_bulk(viz::FieldId fid, const viz::VizTensor& v, int perspective) {
  if (v.is_all_visible_for(perspective)) return;
  const auto& f = kFields[static_cast<std::size_t>(fid)];
  if (v.is_all_hidden_for(perspective) && f.elem == ElemKind::kI8) {
    std::memset(reinterpret_cast<unsigned char*>(&data_) + f.offset, -1,
                static_cast<std::size_t>(f.total_slots));
    return;
  }
  const int n = f.total_slots;
  const std::size_t stride = static_cast<std::size_t>(v.viewer_count());
  const std::uint8_t* vdata = v.data.data() + static_cast<std::size_t>(perspective);
  for (int k = 0; k < n; ++k) {
    if (vdata[static_cast<std::size_t>(k) * stride] == 0) {
      write_slot_int(data_, f, k, -1);
    }
  }
}

std::any ArnakState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& f = kFields[static_cast<std::size_t>(fid)];
  return std::any(read_slot_int(data_, f, linear_slot_index(f, idx)));
}

void ArnakState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  const auto& f = kFields[static_cast<std::size_t>(fid)];
  write_slot_int(data_, f, linear_slot_index(f, idx), any_to_scalar_int(value));
}

bool ArnakState::is_turn_start() const {
  return data_.sub_phase == kTurnAction && data_.main_action_done == 0 && data_.queued_count == 0;
}

void ArnakState::pop_undo_snapshot(std::uint32_t expected_depth) {
  if (undo_stack_.empty() || (expected_depth != 0 && undo_stack_.size() != expected_depth)) {
    throw std::logic_error("ArnakState::pop_undo_snapshot: undo stack depth mismatch");
  }
  data_ = undo_stack_.back();
  undo_stack_.pop_back();
}

void ArnakState::reset_with_seed(std::uint64_t seed) {
  reset_step_count_base();
  undo_stack_.clear();
  data_ = ArnakStateData{};
  viz::init_viz(*this, arnak_visibility_schema());

  // Initialize all ID/card/tile slots that treat -1 as empty.
  std::fill_n(data_.card_row, kMarketRowSize, kEmptyCard);
  std::fill_n(data_.exile_cards, kNumCardInstances, kEmptyCard);
  std::fill_n(data_.site_tile, kNumBoardSites, static_cast<std::int8_t>(-1));
  std::fill_n(data_.site_occupant, kNumBoardSites, static_cast<std::int8_t>(-1));
  std::fill_n(data_.site_guardian, kNumBoardSites, static_cast<std::int8_t>(-1));
  std::fill_n(data_.site_faceup_idol, kNumBoardSites, static_cast<std::int8_t>(-1));
  std::fill_n(data_.site_facedown_idol, kNumBoardSites, static_cast<std::int8_t>(-1));
  std::memset(data_.node_bonus_tiles, -1, sizeof(data_.node_bonus_tiles));
  std::fill_n(data_.supply_assistant_top, kSupplyAssistants2P, static_cast<std::int8_t>(-1));
  std::memset(data_.supply_assistant_under, -1, sizeof(data_.supply_assistant_under));
  data_.snake_rescue_top = -1;
  std::fill_n(data_.snake_rescue_under, 3, static_cast<std::int8_t>(-1));
  std::memset(data_.player_assistants, -1, sizeof(data_.player_assistants));
  std::memset(data_.player_guardians, -1, sizeof(data_.player_guardians));
  std::memset(data_.play_area, -1, sizeof(data_.play_area));
  std::memset(data_.hand, -1, sizeof(data_.hand));
  std::memset(data_.pending_private_cards, -1, sizeof(data_.pending_private_cards));
  std::memset(data_.pending_private_assistants, -1, sizeof(data_.pending_private_assistants));
  std::memset(data_.pending_private_bonuses, -1, sizeof(data_.pending_private_bonuses));
  std::memset(data_.deck, -1, sizeof(data_.deck));
  std::fill_n(data_.item_deck, kNumItems, kEmptyCard);
  std::fill_n(data_.artifact_deck, kNumArtifacts, kEmptyCard);
  std::fill_n(data_.fear_deck, kNumFearCards, kEmptyCard);
  std::fill_n(data_.l1_site_deck, kNumL1SiteTiles, static_cast<std::int8_t>(-1));
  std::fill_n(data_.l2_site_deck, kNumL2SiteTiles, static_cast<std::int8_t>(-1));
  std::fill_n(data_.guardian_deck, kNumGuardians, static_cast<std::int8_t>(-1));
  std::fill_n(data_.lost_temple_bonus_stack, kMaxLostTempleBonuses, static_cast<std::int8_t>(-1));
  data_.pending_mode = kPendNone;
  data_.pending_target = -1;
  data_.pending_source = -1;

  // Temple selection.
  if (mode_ == TempleMode::kFixedBird) {
    data_.temple_id = static_cast<std::int8_t>(TempleId::kBird);
  } else if (mode_ == TempleMode::kFixedSnake) {
    data_.temple_id = static_cast<std::int8_t>(TempleId::kSnake);
  } else {
    data_.temple_id = static_cast<std::int8_t>(rng::derive_subseed(seed, "arnak.temple") & 1ULL);
  }

  std::mt19937_64 setup_rng(rng::derive_subseed(seed, "arnak.setup"));
  rng_.seed(rng::derive_subseed(seed, "arnak.runtime"));

  // Official 2P starting resources & workers.
  data_.sub_phase = kTurnAction;
  data_.moon_staff_split = 1;
  data_.resources[0][static_cast<int>(Resource::kCoin)] = 2;
  data_.resources[1][static_cast<int>(Resource::kCoin)] = 1;
  data_.resources[1][static_cast<int>(Resource::kCompass)] = 1;
  for (int p = 0; p < kNumPlayers; ++p) {
    data_.free_archaeologists[p] = kArchaeologistsPerPlayer;
  }

  // Starting 6-card decks for P0 {0,1,2,3, 8,9} and P1 {4,5,6,7, 10,11}.
  const std::array<std::array<std::int8_t, 6>, kNumPlayers> start_cards = {{
      {0, 1, 2, 3, 8, 9},
      {4, 5, 6, 7, 10, 11},
  }};
  for (int p = 0; p < kNumPlayers; ++p) {
    auto cards = start_cards[static_cast<std::size_t>(p)];
    shuffle_range(cards.begin(), cards.end(), setup_rng);
    for (int i = 0; i < 5; ++i) data_.hand[p][i] = cards[static_cast<std::size_t>(i)];
    std::sort(data_.hand[p], data_.hand[p] + 5);
    data_.hand_count[p] = 5;
    data_.deck[p][0] = cards[5];
    data_.deck_count[p] = 1;
  }

  // Public Fear supply: instances 12..26 (15 cards).
  for (int i = 0; i < 15; ++i) {
    data_.fear_deck[i] = static_cast<std::int8_t>(12 + i);
  }
  data_.fear_deck_count = 15;

  // 40 Items (27..66) -> 5 in card_row[1..5], 35 in item_deck.
  std::array<std::int8_t, kNumItems> items{};
  for (int i = 0; i < kNumItems; ++i) items[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(kItemInstFirst + i);
  shuffle_range(items.begin(), items.end(), setup_rng);
  for (int i = 0; i < 5; ++i) data_.card_row[1 + i] = items[static_cast<std::size_t>(i)];
  for (int i = 0; i < kNumItems - 5; ++i) data_.item_deck[i] = items[static_cast<std::size_t>(5 + i)];
  data_.item_deck_count = static_cast<std::int8_t>(kNumItems - 5);

  // 35 Artifacts (67..101) -> 1 in card_row[0], 34 in artifact_deck.
  std::array<std::int8_t, kNumArtifacts> arts{};
  for (int i = 0; i < kNumArtifacts; ++i) {
    arts[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(kArtifactInstFirst + i);
  }
  shuffle_range(arts.begin(), arts.end(), setup_rng);
  data_.card_row[0] = arts[0];
  for (int i = 0; i < kNumArtifacts - 1; ++i) data_.artifact_deck[i] = arts[static_cast<std::size_t>(1 + i)];
  data_.artifact_deck_count = static_cast<std::int8_t>(kNumArtifacts - 1);

  // 5 Campsites discovered + 16 shuffled Idols distributed onto 8 L1 (1 face-up) & 4 L2 (1 face-up + 1 face-down).
  for (int s = 0; s < kNumCampsites; ++s) {
    data_.site_discovered[s] = 1;
    data_.site_tile[s] = static_cast<std::int8_t>(s);
  }
  auto idols = initial_idol_pool();
  shuffle_range(idols.begin(), idols.end(), setup_rng);
  int idol_idx = 0;
  for (int s = kL1SiteFirst; s < kL2SiteFirst; ++s) {
    data_.site_faceup_idol[s] = static_cast<std::int8_t>(idols[static_cast<std::size_t>(idol_idx++)]);
  }
  for (int s = kL2SiteFirst; s < kNumBoardSites; ++s) {
    data_.site_faceup_idol[s] = static_cast<std::int8_t>(idols[static_cast<std::size_t>(idol_idx++)]);
    data_.site_facedown_idol[s] = static_cast<std::int8_t>(idols[static_cast<std::size_t>(idol_idx++)]);
    data_.site_has_facedown_idol[s] = 1;
  }

  // L1 Sites (10), L2 Sites (6), Guardians (15) shuffled.
  for (int i = 0; i < kNumL1SiteTiles; ++i) data_.l1_site_deck[i] = static_cast<std::int8_t>(i);
  shuffle_range(data_.l1_site_deck, data_.l1_site_deck + kNumL1SiteTiles, setup_rng);
  data_.l1_site_deck_count = kNumL1SiteTiles;

  for (int i = 0; i < kNumL2SiteTiles; ++i) data_.l2_site_deck[i] = static_cast<std::int8_t>(i);
  shuffle_range(data_.l2_site_deck, data_.l2_site_deck + kNumL2SiteTiles, setup_rng);
  data_.l2_site_deck_count = kNumL2SiteTiles;

  for (int i = 0; i < kNumGuardians; ++i) data_.guardian_deck[i] = static_cast<std::int8_t>(i);
  shuffle_range(data_.guardian_deck, data_.guardian_deck + kNumGuardians, setup_rng);
  data_.guardian_deck_count = kNumGuardians;

  // 18 Research Bonus Tiles: 2 face-down on Lost Temple, remainder on 2P bonus slots.
  auto bonuses = initial_research_bonus_pool();
  shuffle_range(bonuses.begin(), bonuses.end(), setup_rng);
  int bonus_idx = 0;
  data_.lost_temple_bonus_count = kNumPlayers;
  for (int i = 0; i < kNumPlayers; ++i) {
    data_.lost_temple_bonus_stack[i] = static_cast<std::int8_t>(bonuses[static_cast<std::size_t>(bonus_idx++)]);
  }
  const auto& track = temple_track(static_cast<TempleId>(data_.temple_id));
  for (int n = 0; n < track.num_nodes; ++n) {
    const auto& node = track.nodes[static_cast<std::size_t>(n)];
    int cnt = 0;
    for (int s = 0; s < 2; ++s) {
      const int min_p = node.bonus_slot_min_players[static_cast<std::size_t>(s)];
      if (min_p > 0 && min_p <= kNumPlayers) {
        data_.node_bonus_tiles[n][cnt++] = static_cast<std::int8_t>(bonuses[static_cast<std::size_t>(bonus_idx++)]);
      }
    }
    data_.node_bonus_count[n] = static_cast<std::int8_t>(cnt);
  }

  // 12 Assistants: Bird -> (4, 4, 4); Snake -> 2 rescue + (4, 3, 3).
  std::array<std::int8_t, kNumAssistants> assts{};
  for (int i = 0; i < kNumAssistants; ++i) assts[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(i);
  shuffle_range(assts.begin(), assts.end(), setup_rng);
  int asst_idx = 0;
  std::array<int, kSupplyAssistants2P> stack_sizes = {4, 4, 4};
  if (static_cast<TempleId>(data_.temple_id) == TempleId::kSnake) {
    data_.snake_rescue_top = assts[static_cast<std::size_t>(asst_idx++)];
    data_.snake_rescue_under[0] = assts[static_cast<std::size_t>(asst_idx++)];
    data_.snake_rescue_count = 2;
    stack_sizes = {4, 3, 3};
  }
  for (int s = 0; s < kSupplyAssistants2P; ++s) {
    const int sz = stack_sizes[static_cast<std::size_t>(s)];
    data_.supply_assistant_count[s] = static_cast<std::int8_t>(sz);
    data_.supply_assistant_top[s] = assts[static_cast<std::size_t>(asst_idx++)];
    for (int u = 0; u < sz - 1; ++u) {
      data_.supply_assistant_under[s][u] = assts[static_cast<std::size_t>(asst_idx++)];
    }
  }

  // 6 Temple Tile stacks: 2 tiles each in 2P.
  std::fill_n(data_.temple_stack_counts, kNumTempleStacks, static_cast<std::int8_t>(2));
}

ScoreBreakdown ArnakState::compute_score_breakdown(int player) const {
  ScoreBreakdown bd{};
  if (player < 0 || player >= kNumPlayers) return bd;

  const auto& track = temple_track(static_cast<TempleId>(data_.temple_id));
  int mag_vp = 0;
  const int lt_rank = data_.lost_temple_rank[player];
  const int mn = data_.mag_node[player];
  if (lt_rank >= 1 && lt_rank <= 4) {
    mag_vp = track.lost_temple_rank_vp[static_cast<std::size_t>(lt_rank - 1)];
  } else if (mn >= 0 && mn < track.num_nodes) {
    mag_vp = track.nodes[static_cast<std::size_t>(mn)].mag_vp;
  }
  const int nn = data_.note_node[player];
  const int note_vp = (nn >= 0 && nn < track.num_nodes)
                          ? static_cast<int>(track.nodes[static_cast<std::size_t>(nn)].note_vp)
                          : 0;
  bd.research_vp = mag_vp + note_vp;

  bd.temple_tiles_vp = 2 * static_cast<int>(data_.player_temple_tiles[player][0]) +
                       6 * static_cast<int>(data_.player_temple_tiles[player][1]) +
                       11 * static_cast<int>(data_.player_temple_tiles[player][2]);

  static constexpr std::array<int, 5> kUncoveredIdolSlotVp = {10, 9, 7, 4, 0};
  const int slots_used = std::clamp<int>(data_.idol_slots_used[player], 0, kIdolSlotsPerPlayer);
  const int total_idols = std::max<int>(0, data_.supply_idols[player]) + slots_used;
  bd.idols_vp = total_idols * kIdolBaseVp + kUncoveredIdolSlotVp[static_cast<std::size_t>(slots_used)];

  bd.guardians_vp = std::max<int>(0, data_.player_guardian_count[player]) * kGuardianVp;

  std::array<bool, kNumCardInstances> seen{};
  auto tally_card = [&](int cid) {
    if (cid < 0 || cid >= kNumCardInstances || seen[static_cast<std::size_t>(cid)]) return;
    seen[static_cast<std::size_t>(cid)] = true;
    const int vp = card_instance_spec(cid).vp;
    if (vp > 0) bd.items_artifacts_vp += vp;
    else if (vp < 0) bd.fear_penalty_vp += vp;
  };
  for (int i = 0; i < data_.hand_count[player] && i < kMaxHandSize; ++i) {
    tally_card(data_.hand[player][i]);
  }
  for (int i = 0; i < data_.play_area_count[player] && i < kMaxPlayAreaSize; ++i) {
    tally_card(data_.play_area[player][i]);
  }
  for (int i = 0; i < data_.deck_count[player] && i < kMaxPlayerDeckSize; ++i) {
    tally_card(data_.deck[player][i]);
  }
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    tally_card(data_.pending_private_cards[player][i]);
  }

  bd.fear_penalty_vp += std::max<int>(0, data_.fear_tiles[player]) * kFearTileVp;
  bd.total_vp = bd.research_vp + bd.temple_tiles_vp + bd.idols_vp + bd.guardians_vp +
                bd.items_artifacts_vp + bd.fear_penalty_vp;
  return bd;
}

int ArnakState::compute_total_score(int player) const {
  return compute_score_breakdown(player).total_vp;
}

int ArnakState::compute_unrealized_potential_vp(int player) const {
  return compute_budgeted_realizability(data_, player, nullptr).budgeted_unrealized_potential_vp;
}

namespace {

// Returns 0 if P0 wins, 1 if P1 wins, -1 on official tie (shared victory / draw).
int resolve_terminal_winner_2p(const ArnakState& st) {
  if (!st.is_terminal()) return -1;
  const ScoreBreakdown b0 = st.compute_score_breakdown(0);
  const ScoreBreakdown b1 = st.compute_score_breakdown(1);
  if (b0.total_vp != b1.total_vp) return (b0.total_vp > b1.total_vp) ? 0 : 1;

  auto lt_priority = [](int rank) { return (rank > 0) ? (5 - rank) : 0; };
  const int p0_lt = lt_priority(st.data().lost_temple_rank[0]);
  const int p1_lt = lt_priority(st.data().lost_temple_rank[1]);
  if (p0_lt != p1_lt) return (p0_lt > p1_lt) ? 0 : 1;

  if (b0.research_vp != b1.research_vp) return (b0.research_vp > b1.research_vp) ? 0 : 1;
  return -1;
}

const char* classify_action_kind(int a) {
  if (decode_card_primary(a) >= 0) return "card_primary";
  if (decode_card_secondary(a) >= 0) return "card_secondary";
  if (decode_market_slot(a) >= 0) return "market_slot";
  if (decode_site_primary(a) >= 0) return "site_primary";
  if (decode_site_secondary(a) >= 0) return "site_secondary";
  if (decode_research_mag(a) >= 0) return "research_mag";
  if (decode_research_note(a) >= 0) return "research_note";
  if (decode_temple_tile(a) >= 0) return "temple_tile";
  if (decode_assistant_primary(a) >= 0) return "assistant_primary";
  if (decode_assistant_secondary(a) >= 0) return "assistant_secondary";
  if (decode_guardian_boon(a) >= 0) return "guardian_boon";
  if (a == kActPassRound) return "pass_round";
  if (a == kActConfirmOrSkip) return "confirm_or_skip";
  if (a == kActPayCoinsForPlane) return "pay_coins_for_plane";
  if (a == kActExileFearTile) return "exile_fear_tile";
  if (decode_place_idol_slot(a) >= 0) return "place_idol_slot";
  if (decode_binary_choice(a) >= 0) return "binary_choice";
  if (decode_army_knife_option(a) >= 0) return "army_knife_option";
  if (decode_research_bonus_choice(a) >= 0) return "research_bonus_choice";
  return "unknown";
}

}  // namespace

int ArnakState::winner() const {
  return resolve_terminal_winner_2p(*this);
}

std::vector<int> ArnakState::winners() const {
  if (!is_terminal()) return {};
  const int w = resolve_terminal_winner_2p(*this);
  if (w >= 0) return {w};
  return {0, 1};
}

float ArnakValueModel::terminal_value_for_player(const IGameState& state, int player) const {
  const auto& st = checked_cast<ArnakState>(state);
  if (!st.is_terminal() || player < 0 || player >= kNumPlayers) return 0.0f;
  const int w = resolve_terminal_winner_2p(st);
  if (w < 0) return 0.0f;
  return (w == player) ? 1.0f : -1.0f;
}

AnyMap ArnakStateSerializer::operator()(const IGameState& state) const {
  const auto& st = checked_cast<ArnakState>(state);
  const auto& d = st.data();
  AnyMap out;
  out["temple_id"] = static_cast<int>(d.temple_id);
  out["temple_name"] = std::string(static_cast<TempleId>(d.temple_id) == TempleId::kSnake ? "Snake" : "Bird");
  out["round"] = static_cast<int>(d.round);
  out["first_player"] = static_cast<int>(d.first_player);
  out["current_player"] = static_cast<int>(d.current_player);
  out["turn_owner"] = static_cast<int>(d.turn_owner);
  out["sub_phase"] = static_cast<int>(d.sub_phase);
  out["main_action_done"] = static_cast<int>(d.main_action_done);
  out["game_over"] = static_cast<bool>(d.game_over != 0);
  out["is_terminal"] = st.is_terminal();
  out["moon_staff_split"] = static_cast<int>(d.moon_staff_split);
  out["step_count"] = static_cast<int>(d.step_count);
  out["winner"] = st.winner();

  std::vector<int> row(kMarketRowSize);
  for (int i = 0; i < kMarketRowSize; ++i) row[static_cast<std::size_t>(i)] = d.card_row[i];
  out["card_row"] = std::move(row);

  std::vector<int> tstacks(kNumTempleStacks);
  for (int i = 0; i < kNumTempleStacks; ++i) tstacks[static_cast<std::size_t>(i)] = d.temple_stack_counts[i];
  out["temple_stack_counts"] = std::move(tstacks);

  out["item_deck_count"] = static_cast<int>(d.item_deck_count);
  out["artifact_deck_count"] = static_cast<int>(d.artifact_deck_count);
  out["fear_deck_count"] = static_cast<int>(d.fear_deck_count);
  out["l1_site_deck_count"] = static_cast<int>(d.l1_site_deck_count);
  out["l2_site_deck_count"] = static_cast<int>(d.l2_site_deck_count);
  out["guardian_deck_count"] = static_cast<int>(d.guardian_deck_count);
  out["lost_temple_bonus_count"] = static_cast<int>(d.lost_temple_bonus_count);
  out["snake_rescue_top"] = static_cast<int>(d.snake_rescue_top);
  out["snake_rescue_count"] = static_cast<int>(d.snake_rescue_count);

  std::vector<std::any> players;
  players.reserve(kNumPlayers);
  for (int p = 0; p < kNumPlayers; ++p) {
    AnyMap pm;
    const ScoreBreakdown bd = st.compute_score_breakdown(p);
    pm["passed"] = static_cast<bool>(d.passed[p] != 0);
    pm["free_archaeologists"] = static_cast<int>(d.free_archaeologists[p]);
    pm["supply_idols"] = static_cast<int>(d.supply_idols[p]);
    pm["idol_slots_used"] = static_cast<int>(d.idol_slots_used[p]);
    pm["fear_tiles"] = static_cast<int>(d.fear_tiles[p]);
    pm["mag_node"] = static_cast<int>(d.mag_node[p]);
    pm["note_node"] = static_cast<int>(d.note_node[p]);
    pm["lost_temple_rank"] = static_cast<int>(d.lost_temple_rank[p]);
    pm["hand_count"] = static_cast<int>(d.hand_count[p]);
    pm["deck_count"] = static_cast<int>(d.deck_count[p]);
    pm["play_area_count"] = static_cast<int>(d.play_area_count[p]);
    pm["total_vp"] = bd.total_vp;
    pm["research_vp"] = bd.research_vp;
    pm["temple_tiles_vp"] = bd.temple_tiles_vp;
    pm["idols_vp"] = bd.idols_vp;
    pm["guardians_vp"] = bd.guardians_vp;
    pm["items_artifacts_vp"] = bd.items_artifacts_vp;
    pm["fear_penalty_vp"] = bd.fear_penalty_vp;
    pm["unrealized_potential_vp"] = st.compute_unrealized_potential_vp(p);

    std::vector<int> res(kNumResources);
    for (int r = 0; r < kNumResources; ++r) res[static_cast<std::size_t>(r)] = d.resources[p][r];
    pm["resources"] = std::move(res);

    std::vector<int> hand;
    for (int i = 0; i < d.hand_count[p] && i < kMaxHandSize; ++i) hand.push_back(d.hand[p][i]);
    pm["hand"] = std::move(hand);

    players.push_back(std::any(std::move(pm)));
  }
  out["players"] = std::move(players);
  return out;
}

AnyMap ArnakActionDescriptor::operator()(ActionId action) const {
  AnyMap out;
  const int a = static_cast<int>(action);
  out["id"] = a;
  out["kind"] = std::string(classify_action_kind(a));
  out["label"] = describe_action(a);
  return out;
}

}  // namespace board_ai::arnak
