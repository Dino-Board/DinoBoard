#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "core/swd_core.h"
#include "swd_actions.h"

namespace board_ai::sevenwondersduel {

constexpr int kPlayers = 2;
constexpr int kMaterialCount = static_cast<int>(core::generated::kMaterialCount);  // 183
constexpr std::int32_t kNoPrivateSlot = 0;
constexpr std::int32_t kHiddenPrivateSlot = std::numeric_limits<std::int32_t>::min();

// Schema field ids, in declaration order.
enum SwdField : viz::FieldId {
  kFieldPublic = 0,
  kFieldPrivate = 1,
};

// Material group (kind, subtype) matching physical card backs / ruleset pools.
struct MaterialGroupKey {
  core::MaterialKind kind = core::MaterialKind::kWonder;
  int subtype = 0;
  friend constexpr bool operator==(const MaterialGroupKey& a, const MaterialGroupKey& b) { return a.kind == b.kind && a.subtype == b.subtype; }
  friend constexpr bool operator!=(const MaterialGroupKey& a, const MaterialGroupKey& b) { return !(a == b); }
  friend constexpr bool operator<(const MaterialGroupKey& a, const MaterialGroupKey& b) {
    if (a.kind != b.kind) return a.kind < b.kind;
    return a.subtype < b.subtype;
  }
};

MaterialGroupKey material_group_key(core::MaterialIndex m);

// Anonymous hidden material slot stored in public state (no material id).
struct AnonSlot {
  std::uint8_t kind = 0;
  std::int8_t subtype = 0;
  std::uint8_t zone = 0;
  std::int16_t position = 0;
  std::int8_t owner = -1;
  std::uint16_t public_flags = 0;
  std::uint8_t known_to = 0;

  friend constexpr bool operator==(const AnonSlot& a, const AnonSlot& b) {
    return a.kind == b.kind && a.subtype == b.subtype && a.zone == b.zone &&
           a.position == b.position && a.owner == b.owner &&
           a.public_flags == b.public_flags && a.known_to == b.known_to;
  }
  friend constexpr bool operator!=(const AnonSlot& a, const AnonSlot& b) { return !(a == b); }
  friend constexpr bool operator<(const AnonSlot& a, const AnonSlot& b) {
    if (a.kind != b.kind) return a.kind < b.kind;
    if (a.subtype != b.subtype) return a.subtype < b.subtype;
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.owner != b.owner) return a.owner < b.owner;
    if (a.position != b.position) return a.position < b.position;
    if (a.public_flags != b.public_flags) return a.public_flags < b.public_flags;
    return a.known_to < b.known_to;
  }
};

// Pack/unpack a private_mat[p][m] slot value.
// Bit layout (all non-zero when present):
//   bit 0: present (1)
//   bits 1..4: zone (0..11; Zone::kExcluded == 11 is always public kKnownToBoth)
//   bits 5..6: owner + 1 (0..2)
//   bits 7..12: flags (6 bits, including kLocked)
//   bits 13..28: position + 32768 (16 bits)
inline std::int32_t pack_private_placement(const core::MaterialPlacement& pl) {
  std::uint32_t v = 1u;
  v |= (static_cast<std::uint32_t>(pl.zone) & 0xFu) << 1;
  v |= (static_cast<std::uint32_t>(pl.owner + 1) & 0x3u) << 5;
  v |= (static_cast<std::uint32_t>(pl.flags) & 0x3Fu) << 7;
  v |= (static_cast<std::uint32_t>(static_cast<std::int32_t>(pl.position) + 32768) & 0xFFFFu) << 13;
  return static_cast<std::int32_t>(v);
}

inline core::MaterialPlacement unpack_private_placement(std::int32_t packed, std::uint8_t known_to) {
  const std::uint32_t v = static_cast<std::uint32_t>(packed);
  core::MaterialPlacement pl;
  pl.zone = static_cast<core::Zone>((v >> 1) & 0xFu);
  pl.owner = static_cast<std::int8_t>(static_cast<int>((v >> 5) & 0x3u) - 1);
  pl.flags = static_cast<core::MaterialFlags>((v >> 7) & 0x3Fu);
  pl.position = static_cast<std::int16_t>(static_cast<int>((v >> 13) & 0xFFFFu) - 32768);
  pl.known_to = known_to;
  return pl;
}

enum class SwdMixMode : std::uint8_t {
  kFixedPA = 0,        // expansion_mask = 0x03 (legacy default)
  kFixedBase = 1,      // expansion_mask = 0x00
  kFixedPantheon = 2,  // expansion_mask = 0x01
  kFixedAgora = 3,     // expansion_mask = 0x02
  kMixAll = 4,         // uniform 4-way mix from reset_with_seed(seed)
};

class SevenWondersDuelState final : public CloneableState<SevenWondersDuelState> {
 public:
  SevenWondersDuelState();
  explicit SevenWondersDuelState(SwdMixMode mode);

  SwdMixMode mix_mode() const { return mix_mode_; }
  std::uint8_t expansion_mask() const { return core.Data().expansion_mask; }
  bool has_pantheon() const { return core.Data().has_pantheon(); }
  bool has_agora() const { return core.Data().has_agora(); }

  static const viz::VisibilitySchema& schema();
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  void reset_with_seed(std::uint64_t seed) override;
  int current_player() const override;
  bool is_terminal() const override { return core.IsTerminal(); }
  int num_players() const override { return kPlayers; }
  int winner() const override;
  std::vector<int> winners() const override;
  std::vector<int> losers() const override;
  bool is_turn_start() const override;

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v, int perspective) const override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  void mask_all_hidden_slots(const viz::VisibilitySchema& schema, int perspective) override;

  // Refresh private_mat[][] and cached public packet from core.
  void absorb_core();
  // Synchronize core from public packet + private_mat[][] if stale (deterministic fill for unseen).
  core::DuelState& synced_core() const;
  void mark_core_stale() { core_stale_ = true; }

  // Public state vector serialization (strictly excludes any hidden material IDs).
  void pack_public(std::vector<int>& out) const;
  void unpack_public(const std::vector<int>& in);

  // Fill unknown material slots in `data` given observer visibility (deterministic if rng==nullptr, random otherwise).
  static void fill_unseen_materials(core::DuelStateData& data,
                                    const std::vector<AnonSlot>& anon_slots,
                                    int observer,
                                    const std::array<std::array<std::int32_t, kMaterialCount>, kPlayers>& priv,
                                    std::mt19937_64* rng);

  mutable core::DuelState core;
  std::array<std::array<std::int32_t, kMaterialCount>, kPlayers> private_mat{};
  std::vector<ActionId> prefix;
  // Saved public anonymous slots (populated by unpack_public / absorb_core).
  mutable std::vector<AnonSlot> cached_anon_slots;
  mutable std::vector<int> cached_public_vec;
  mutable bool public_dirty_ = true;
  mutable bool core_stale_ = false;
  mutable bool snapshot_stale_ = false;
  bool masked_ = false;
  int masked_perspective_ = -1;
  SwdMixMode mix_mode_ = SwdMixMode::kFixedPA;
};

}  // namespace board_ai::sevenwondersduel
