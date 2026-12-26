#include "swd_state.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>

#include "../../engine/core/rng_salt.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/core/viz_runtime.h"
#include "core/swd_core_rules.h"
#include "swd_rules.h"

namespace board_ai::sevenwondersduel {

namespace {

constexpr int kLegacyPackVersionV2 = 0x7D02;
constexpr int kLegacyPackVersionV3 = 0x7D03;
constexpr int kPackVersion = 0x7D04;

constexpr std::uint8_t initial_expansion_mask(SwdMixMode mode) {
  switch (mode) {
    case SwdMixMode::kFixedBase:
      return core::kExpNone;
    case SwdMixMode::kFixedPantheon:
      return core::kExpPantheon;
    case SwdMixMode::kFixedAgora:
      return core::kExpAgora;
    case SwdMixMode::kFixedPA:
    case SwdMixMode::kMixAll:
      return core::kExpBoth;
  }
  return core::kExpBoth;
}

std::uint8_t expansion_mask_for_seed(SwdMixMode mode, std::uint64_t seed) {
  if (mode == SwdMixMode::kMixAll) {
    return static_cast<std::uint8_t>(
        rng::derive_subseed(seed, "swd.expansion_mask") & 0x3ULL);
  }
  return initial_expansion_mask(mode);
}

bool is_material_enabled_for_mask(std::uint8_t expansion_mask,
                                  core::MaterialIndex m) {
  const bool has_pantheon = (expansion_mask & core::kExpPantheon) != 0;
  const bool has_agora = (expansion_mask & core::kExpAgora) != 0;
  const auto ref = core::ToMaterialRef(m);
  if (!ref) return false;
  switch (ref->kind) {
    case core::MaterialKind::kWonder:
      if (ref->id >= 13 && ref->id <= 14) return has_agora;
      if (ref->id >= 15 && ref->id <= 16) return has_pantheon;
      return true;
    case core::MaterialKind::kBuilding: {
      const int age = core::generated::kBuildings[ref->id - 1].age;
      if (age <= 3) return true;
      if (age == 4) return !has_pantheon;
      if (age == 5) return has_agora;
      if (age == 6) return has_pantheon;
      return false;
    }
    case core::MaterialKind::kProgress:
      if (ref->id >= 11 && ref->id <= 12) return has_agora;
      if (ref->id >= 13 && ref->id <= 15) return has_pantheon;
      return true;
    case core::MaterialKind::kDivinity:
    case core::MaterialKind::kMythology:
    case core::MaterialKind::kOffering:
      return has_pantheon;
    case core::MaterialKind::kConspiracy:
    case core::MaterialKind::kDecree:
      return has_agora;
    case core::MaterialKind::kCount:
      break;
  }
  return false;
}

class Reader {
 public:
  explicit Reader(const std::vector<int>& v) : v_(v) {}
  int next() {
    if (i_ >= v_.size()) throw std::runtime_error("swd: packed public state truncated");
    return v_[i_++];
  }
  void finish() const {
    if (i_ != v_.size()) throw std::runtime_error("swd: packed public state trailing data");
  }

 private:
  const std::vector<int>& v_;
  std::size_t i_ = 0;
};

// Scrub private material sources (if any) from a NodeFrame before publishing.
core::NodeFrame public_node_frame(const core::DuelStateData& data, const core::NodeFrame& f) {
  core::NodeFrame out = f;
  if (auto m = core::DecodeMaterialNodeSource(f.source)) {
    if (data.materials[*m].known_to != core::kKnownToBoth) {
      out.source = core::kNoNodeSource;
    }
  }
  return out;
}

// Collect the minimal public history events needed by rules (kChoosePaymentPlan / Neptune military tokens).
std::vector<core::VisibleEvent> collect_required_public_events(const core::DuelStateData& data) {
  std::vector<core::VisibleEvent> out;
  const auto& h0 = data.visible_history[0];
  const auto& h1 = data.visible_history[1];
  if (data.current.kind == core::NodeKind::kChoosePaymentPlan) {
    if (!h0.empty() && !h1.empty() && h0.back() == h1.back() &&
        h0.back().kind == core::VisibleEventKind::kObservedAction) {
      out.push_back(h0.back());
    }
  }
  if (data.current.kind == core::NodeKind::kDiscardMilitaryToken ||
      data.current.kind == core::NodeKind::kApplyMilitaryToken) {
    // Preserve any recent ApplyMilitaryToken / DiscardMilitaryToken public events (up to last 4)
    std::vector<core::VisibleEvent> rev;
    for (std::size_t i = h0.size(); i > 0 && rev.size() < 4; --i) {
      const auto& ev = h0[i - 1];
      if (ev.kind != core::VisibleEventKind::kObservedAction) continue;
      const auto* ca = core::generated::DecodeAction(static_cast<core::generated::ActionId>(ev.action));
      if (!ca) continue;
      if (ca->kind == core::generated::ActionKind::kApplyMilitaryToken ||
          ca->kind == core::generated::ActionKind::kDiscardMilitaryToken) {
        rev.push_back(ev);
      }
    }
    std::reverse(rev.begin(), rev.end());
    for (const auto& ev : rev) out.push_back(ev);
  }
  return out;
}

}  // namespace

MaterialGroupKey material_group_key(core::MaterialIndex m) {
  auto ref = core::ToMaterialRef(m);
  if (!ref) throw std::logic_error("swd: invalid material index");
  int subtype = 0;
  if (ref->kind == core::MaterialKind::kBuilding) {
    subtype = core::generated::kBuildings[ref->id - 1].age;
  } else if (ref->kind == core::MaterialKind::kDivinity) {
    subtype = core::generated::kDivinities[ref->id - 1].type;
  } else if (ref->kind == core::MaterialKind::kMythology) {
    subtype = core::generated::kMythologyTokens[ref->id - 1].type;
  }
  return {ref->kind, subtype};
}

const viz::VisibilitySchema& SevenWondersDuelState::schema() {
  static const viz::VisibilitySchema s = [] {
    viz::VisibilitySchema schema;
    schema.n_players = kPlayers;
    viz::declare_field(schema, "public", viz::all_public({}, kPlayers));
    viz::declare_field(schema, "private", viz::owner_only_first_axis({kPlayers, kMaterialCount}, kPlayers));
    return schema;
  }();
  return s;
}

SevenWondersDuelState::SevenWondersDuelState()
    : SevenWondersDuelState(SwdMixMode::kFixedPA) {}

SevenWondersDuelState::SevenWondersDuelState(SwdMixMode mode)
    : core(initial_expansion_mask(mode)), mix_mode_(mode) {
  for (auto& row : private_mat) row.fill(kNoPrivateSlot);
}

void SevenWondersDuelState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  const SwdMixMode saved_mode = mix_mode_;
  *this = SevenWondersDuelState(saved_mode);
  IGameState::reset_step_count_base();
  const std::uint8_t mask = expansion_mask_for_seed(saved_mode, seed);
  std::mt19937_64 rng(seed);
  core.ResetToInitial(mask);
  resolve_chance_nodes(core, rng);
  viz::init_viz(*this, schema());
  absorb_core();
  advance_forced(*this, rng);
}

int SevenWondersDuelState::current_player() const {
  if (core.IsTerminal()) return 0;
  const int p = core.CurrentPlayer();
  return (p == 0 || p == 1) ? p : 0;
}

int SevenWondersDuelState::winner() const {
  if (!core.IsTerminal()) return -1;
  const int w = core.Terminal().winner;
  return (w == 0 || w == 1) ? w : -1;
}

std::vector<int> SevenWondersDuelState::winners() const {
  if (!core.IsTerminal()) return {};
  const int w = core.Terminal().winner;
  if (w == 0 || w == 1) return {w};
  return {0, 1};
}

std::vector<int> SevenWondersDuelState::losers() const {
  if (!core.IsTerminal()) return {};
  const int w = core.Terminal().winner;
  if (w == 0) return {1};
  if (w == 1) return {0};
  return {};
}

bool SevenWondersDuelState::is_turn_start() const {
  return !core.IsTerminal() &&
         core.CurrentNodeKind() == core::NodeKind::kPlayerTurn &&
         prefix.empty();
}

void SevenWondersDuelState::absorb_core() {
  for (auto& row : private_mat) row.fill(kNoPrivateSlot);
  const auto& data = core.Data();
  for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
    const auto& pl = data.materials[m];
    if (pl.known_to == core::kKnownToBoth) {
      // If locked flag is hidden, store in owner's private_mat if needed;
      // otherwise fully public.
      continue;
    }
    for (int p = 0; p < kPlayers; ++p) {
      if ((pl.known_to & core::KnownToPlayer(p)) != 0) {
        private_mat[static_cast<std::size_t>(p)][m] = pack_private_placement(pl);
      }
    }
  }
  core_stale_ = false;
  snapshot_stale_ = false;
  public_dirty_ = true;
}

void SevenWondersDuelState::pack_public(std::vector<int>& out) const {
  if (!public_dirty_ && !cached_public_vec.empty()) {
    out = cached_public_vec;
    return;
  }
  out.clear();
  out.reserve(1280);
  const auto& data = core.Data();
  out.push_back(kPackVersion);
  out.push_back(static_cast<int>(data.expansion_mask));

  const auto cur = public_node_frame(data, data.current);
  out.push_back(static_cast<int>(cur.kind));
  out.push_back(cur.actor);
  out.push_back(static_cast<int>(cur.source));

  out.push_back(static_cast<int>(data.pending.size()));
  for (const auto& nf : data.pending) {
    const auto pf = public_node_frame(data, nf);
    out.push_back(static_cast<int>(pf.kind));
    out.push_back(pf.actor);
    out.push_back(static_cast<int>(pf.source));
  }

  for (int p = 0; p < kPlayers; ++p) {
    out.push_back(data.players[p].coins);
    out.push_back(data.players[p].astarte_coins);
    out.push_back(static_cast<int>(data.senate_reserve[p]));
    for (int c = 0; c < 6; ++c) out.push_back(static_cast<int>(data.senate_influence[p][c]));
  }

  out.push_back(static_cast<int>(data.tracks.age));
  out.push_back(data.tracks.game_start_player);
  out.push_back(data.tracks.age_start_player);
  out.push_back(static_cast<int>(data.tracks.conflict_position));
  out.push_back(data.tracks.minerva_position ? static_cast<int>(*data.tracks.minerva_position) : -99);
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<int>(data.tracks.military_tokens[i]));

  out.push_back(static_cast<int>(data.terminal.reason));
  out.push_back(data.terminal.winner);

  out.push_back(data.pending_turn ? 1 : 0);
  out.push_back(data.pending_turn ? data.pending_turn->actor : core::kInvalidPlayer);
  out.push_back(data.pending_turn ? (data.pending_turn->extra_turn ? 1 : 0) : 0);

  out.push_back(data.may_trigger_prepared_conspiracy ? 1 : 0);
  out.push_back(static_cast<int>(data.pending_opponent_building_type));

  // Public factored prefix
  out.push_back(static_cast<int>(prefix.size()));
  for (ActionId a : prefix) out.push_back(static_cast<int>(a));

  // Required public history events (0..4 items)
  auto req_evs = collect_required_public_events(data);
  out.push_back(static_cast<int>(req_evs.size()));
  for (const auto& ev : req_evs) {
    out.push_back(static_cast<int>(ev.kind));
    out.push_back(ev.actor);
    out.push_back(static_cast<int>(ev.action));
  }

  // Materials: split into public (known_to == kKnownToBoth) and anonymous hidden slots
  std::vector<int> pub_mats;
  pub_mats.reserve(kMaterialCount * 5);
  int pub_count = 0;
  cached_anon_slots.clear();
  cached_anon_slots.reserve(kMaterialCount);

  for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
    const auto& pl = data.materials[m];
    if (pl.known_to == core::kKnownToBoth) {
      ++pub_count;
      pub_mats.push_back(static_cast<int>(m));
      pub_mats.push_back(static_cast<int>(pl.zone));
      pub_mats.push_back(static_cast<int>(pl.position));
      pub_mats.push_back(static_cast<int>(pl.owner));
      pub_mats.push_back(static_cast<int>(pl.flags & core::kAllMaterialFlags));
    } else {
      const auto grp = material_group_key(m);
      AnonSlot slot;
      slot.kind = static_cast<std::uint8_t>(grp.kind);
      slot.subtype = static_cast<std::int8_t>(grp.subtype);
      slot.zone = static_cast<std::uint8_t>(pl.zone);
      slot.position = pl.position;
      slot.owner = pl.owner;
      slot.public_flags = static_cast<std::uint16_t>(pl.flags & core::kPublicMaterialFlags);
      slot.known_to = pl.known_to;
      cached_anon_slots.push_back(slot);
    }
  }
  std::sort(cached_anon_slots.begin(), cached_anon_slots.end());

  out.push_back(pub_count);
  out.insert(out.end(), pub_mats.begin(), pub_mats.end());

  out.push_back(static_cast<int>(cached_anon_slots.size()));
  for (const auto& s : cached_anon_slots) {
    out.push_back(static_cast<int>(s.kind));
    out.push_back(static_cast<int>(s.subtype));
    out.push_back(static_cast<int>(s.zone));
    out.push_back(static_cast<int>(s.position));
    out.push_back(static_cast<int>(s.owner));
    out.push_back(static_cast<int>(s.public_flags));
    out.push_back(static_cast<int>(s.known_to));
  }

  cached_public_vec = out;
  public_dirty_ = false;
}

void SevenWondersDuelState::fill_unseen_materials(
    core::DuelStateData& data,
    const std::vector<AnonSlot>& anon_slots,
    int observer,
    const std::array<std::array<std::int32_t, kMaterialCount>, kPlayers>& priv,
    std::mt19937_64* rng) {
  std::array<bool, kMaterialCount> assigned{};
  for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
    if (data.materials[m].known_to == core::kKnownToBoth) {
      assigned[m] = true;
    }
  }

  // Remaining anonymous slots to fill (initially all anon_slots)
  std::vector<bool> slot_used(anon_slots.size(), false);

  // Place materials visible via non-masked private_mat[p][m]
  const int p_begin = (observer == 0 || observer == 1) ? observer : 0;
  const int p_end = (observer == 0 || observer == 1) ? observer + 1 : kPlayers;
  for (int p = p_begin; p < p_end; ++p) {
    for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
      const std::int32_t packed = priv[static_cast<std::size_t>(p)][m];
      if (packed == kNoPrivateSlot || packed == kHiddenPrivateSlot) continue;
      if (assigned[m]) continue;
      const auto pl = unpack_private_placement(packed, core::KnownToPlayer(p));
      const auto grp = material_group_key(m);
      // Match and consume one corresponding AnonSlot
      int match_idx = -1;
      for (std::size_t si = 0; si < anon_slots.size(); ++si) {
        if (slot_used[si]) continue;
        const auto& s = anon_slots[si];
        if (s.kind == static_cast<std::uint8_t>(grp.kind) &&
            s.subtype == static_cast<std::int8_t>(grp.subtype) &&
            s.zone == static_cast<std::uint8_t>(pl.zone) &&
            s.position == pl.position &&
            s.owner == pl.owner &&
            s.public_flags == static_cast<std::uint16_t>(pl.flags & core::kPublicMaterialFlags) &&
            (s.known_to & core::KnownToPlayer(p)) != 0) {
          match_idx = static_cast<int>(si);
          break;
        }
      }
      if (match_idx >= 0) {
        slot_used[static_cast<std::size_t>(match_idx)] = true;
        auto full_pl = pl;
        full_pl.known_to = anon_slots[static_cast<std::size_t>(match_idx)].known_to;
        data.materials[m] = full_pl;
        assigned[m] = true;
      } else {
        // Unmatched entry (e.g. synthetic tamper value): do not corrupt group counts.
        continue;
      }
    }
  }

  // Group remaining unassigned materials and remaining unused anon_slots by MaterialGroupKey
  std::map<MaterialGroupKey, std::vector<core::MaterialIndex>> rem_mats;
  std::map<MaterialGroupKey, std::vector<AnonSlot>> rem_slots;
  for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
    if (!assigned[m]) {
      rem_mats[material_group_key(m)].push_back(m);
    }
  }
  for (std::size_t si = 0; si < anon_slots.size(); ++si) {
    if (!slot_used[si]) {
      const auto& s = anon_slots[si];
      MaterialGroupKey key{static_cast<core::MaterialKind>(s.kind), static_cast<int>(s.subtype)};
      rem_slots[key].push_back(s);
    }
  }

  for (auto& [key, mats] : rem_mats) {
    auto it = rem_slots.find(key);
    if (it == rem_slots.end() || it->second.size() != mats.size()) {
      throw std::runtime_error("swd: unseen material/slot group mismatch during reconstruction");
    }
    auto& slots = it->second;
    if (rng && slots.size() > 1) {
      for (std::size_t i = slots.size() - 1; i > 0; --i) {
        const std::size_t j = static_cast<std::size_t>((*rng)() % (i + 1));
        std::swap(slots[i], slots[j]);
      }
    }
    for (std::size_t i = 0; i < mats.size(); ++i) {
      const auto& s = slots[i];
      core::MaterialPlacement pl;
      pl.zone = static_cast<core::Zone>(s.zone);
      pl.position = s.position;
      pl.owner = s.owner;
      pl.flags = s.public_flags;
      pl.known_to = s.known_to;
      data.materials[mats[i]] = pl;
    }
  }
}

void SevenWondersDuelState::unpack_public(const std::vector<int>& in) {
  Reader r(in);
  const int ver = r.next();
  const bool is_legacy_ver =
      (ver == kLegacyPackVersionV2 || ver == kLegacyPackVersionV3);
  if (ver != kPackVersion && !is_legacy_ver) {
    throw std::runtime_error("swd: packed public version mismatch");
  }

  core::DuelStateData data;
  if (ver == kPackVersion) {
    const int mask = r.next();
    if (mask < 0 || mask > static_cast<int>(core::kExpBoth)) {
      throw std::runtime_error("swd: invalid expansion_mask in packed public state");
    }
    data.expansion_mask = static_cast<std::uint8_t>(mask);
  } else {
    data.expansion_mask = core::kExpBoth;
  }
  for (std::size_t sc = 0; sc < core::kSetupChanceScopeCount; ++sc) {
    data.chance_invocation_counters[sc] = 1;
  }

  data.current.kind = static_cast<core::NodeKind>(r.next());
  data.current.actor = r.next();
  data.current.source = static_cast<core::NodeSource>(r.next());

  const int pend_n = r.next();
  data.pending.resize(static_cast<std::size_t>(pend_n));
  for (int i = 0; i < pend_n; ++i) {
    data.pending[static_cast<std::size_t>(i)].kind = static_cast<core::NodeKind>(r.next());
    data.pending[static_cast<std::size_t>(i)].actor = r.next();
    data.pending[static_cast<std::size_t>(i)].source = static_cast<core::NodeSource>(r.next());
  }

  for (int p = 0; p < kPlayers; ++p) {
    data.players[p].coins = r.next();
    data.players[p].astarte_coins = r.next();
    data.senate_reserve[p] = static_cast<std::uint8_t>(r.next());
    for (int c = 0; c < 6; ++c) data.senate_influence[p][c] = static_cast<std::uint8_t>(r.next());
  }

  data.tracks.age = static_cast<std::int8_t>(r.next());
  data.tracks.game_start_player = r.next();
  data.tracks.age_start_player = r.next();
  data.tracks.conflict_position = static_cast<std::int8_t>(r.next());
  const int mp = r.next();
  data.tracks.minerva_position = (mp == -99) ? std::nullopt : std::optional<std::int8_t>(static_cast<std::int8_t>(mp));
  for (int i = 0; i < 4; ++i) {
    data.tracks.military_tokens[i] = static_cast<core::MilitaryTokenState>(r.next());
  }

  data.terminal.reason = static_cast<core::TerminalReason>(r.next());
  data.terminal.winner = r.next();

  const int has_pt = r.next();
  const int pt_actor = r.next();
  const int pt_extra = r.next();
  if (has_pt) {
    data.pending_turn = core::PendingTurn{pt_actor, pt_extra != 0};
  }

  data.may_trigger_prepared_conspiracy = (r.next() != 0);
  data.pending_opponent_building_type = static_cast<core::generated::BuildingType>(r.next());

  const int pfx_n = r.next();
  prefix.resize(static_cast<std::size_t>(pfx_n));
  for (int i = 0; i < pfx_n; ++i) prefix[static_cast<std::size_t>(i)] = r.next();

  const int ev_n = r.next();
  for (int i = 0; i < ev_n; ++i) {
    core::VisibleEvent ev;
    ev.kind = static_cast<core::VisibleEventKind>(r.next());
    ev.actor = r.next();
    ev.action = r.next();
    data.visible_history[0].push_back(ev);
    data.visible_history[1].push_back(ev);
  }

  // Initialize enabled materials to kBox (known_to=0) and disabled materials to kExcluded (known_to=kKnownToBoth).
  std::map<MaterialGroupKey, int> disabled_not_in_pub;
  for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
    if (is_material_enabled_for_mask(data.expansion_mask, m)) {
      data.materials[m] = core::MaterialPlacement{};
    } else {
      data.materials[m] = {core::Zone::kExcluded, 0, -1, core::kKnownToBoth, 0};
      ++disabled_not_in_pub[material_group_key(m)];
    }
  }

  const int pub_count = r.next();
  for (int i = 0; i < pub_count; ++i) {
    const auto m = static_cast<core::MaterialIndex>(r.next());
    core::MaterialPlacement pl;
    pl.zone = static_cast<core::Zone>(r.next());
    pl.position = static_cast<std::int16_t>(r.next());
    pl.owner = static_cast<std::int8_t>(r.next());
    pl.flags = static_cast<core::MaterialFlags>(r.next());
    pl.known_to = core::kKnownToBoth;
    if (m >= kMaterialCount) {
      throw std::runtime_error("swd: invalid material index in packed public state");
    }
    if (!is_material_enabled_for_mask(data.expansion_mask, m)) {
      data.materials[m] = {core::Zone::kExcluded, 0, -1, core::kKnownToBoth, 0};
      auto it = disabled_not_in_pub.find(material_group_key(m));
      if (it != disabled_not_in_pub.end() && it->second > 0) --it->second;
    } else {
      data.materials[m] = pl;
    }
  }

  const int anon_count = r.next();
  cached_anon_slots.clear();
  cached_anon_slots.reserve(static_cast<std::size_t>(anon_count));
  for (int i = 0; i < anon_count; ++i) {
    AnonSlot s;
    s.kind = static_cast<std::uint8_t>(r.next());
    s.subtype = static_cast<std::int8_t>(r.next());
    s.zone = static_cast<std::uint8_t>(r.next());
    s.position = static_cast<std::int16_t>(r.next());
    s.owner = static_cast<std::int8_t>(r.next());
    s.public_flags = static_cast<std::uint16_t>(r.next());
    s.known_to = static_cast<std::uint8_t>(r.next());
    if (is_legacy_ver &&
        s.zone == static_cast<std::uint8_t>(core::Zone::kBox) &&
        s.known_to == core::kKnownToNone) {
      MaterialGroupKey key{static_cast<core::MaterialKind>(s.kind),
                           static_cast<int>(s.subtype)};
      auto it = disabled_not_in_pub.find(key);
      if (it != disabled_not_in_pub.end() && it->second > 0) {
        --it->second;
        continue;
      }
    }
    cached_anon_slots.push_back(s);
  }
  r.finish();

  fill_unseen_materials(data, cached_anon_slots, -1, private_mat, nullptr);
  core = core::DuelState(std::move(data), /*validate=*/false);
  if (is_legacy_ver) {
    cached_public_vec.clear();
    public_dirty_ = true;
  } else {
    cached_public_vec = in;
    public_dirty_ = false;
  }
  core_stale_ = true;
  snapshot_stale_ = true;
}

core::DuelState& SevenWondersDuelState::synced_core() const {
  if (!core_stale_ && !snapshot_stale_) return core;
  if (!snapshot_stale_) {
    // Only private_mat was modified (e.g., visibility tamper/undo or mask_field_slot) without
    // replacing public state. Never wipe kKnownToNone face-down pyramid/deck cards!
    // Apply only valid single-player placement swaps within the same MaterialGroupKey.
    core::DuelStateData data = core.Data();
    bool changed = false;
    for (int p = 0; p < kPlayers; ++p) {
      const std::uint8_t pbit = core::KnownToPlayer(p);
      for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
        const auto& cur_pl = data.materials[m];
        if (cur_pl.known_to == core::kKnownToBoth) continue;
        const bool cur_priv = (cur_pl.known_to & pbit) != 0;
        const std::int32_t expected = cur_priv ? pack_private_placement(cur_pl) : kNoPrivateSlot;
        const std::int32_t target = private_mat[static_cast<std::size_t>(p)][m];
        if (target == expected || target == kNoPrivateSlot || target == kHiddenPrivateSlot) continue;
        // Find another material in the same group that currently holds this exact private placement
        const auto target_pl = unpack_private_placement(target, pbit);
        const auto grp = material_group_key(m);
        for (core::MaterialIndex m2 = 0; m2 < kMaterialCount; ++m2) {
          if (m2 == m || material_group_key(m2) != grp) continue;
          const auto& p2 = data.materials[m2];
          if (p2.known_to != core::kKnownToBoth && (p2.known_to & pbit) != 0 &&
              p2.zone == target_pl.zone && p2.position == target_pl.position &&
              p2.owner == target_pl.owner &&
              (p2.flags & core::kPublicMaterialFlags) == (target_pl.flags & core::kPublicMaterialFlags)) {
            std::swap(data.materials[m], data.materials[m2]);
            changed = true;
            break;
          }
        }
      }
    }
    if (changed) {
      core = core::DuelState(std::move(data), /*validate=*/false);
    }
    core_stale_ = false;
    return core;
  }
  std::vector<int> pub;
  pack_public(pub);
  // Rebuild unseen slots using current private_mat (deterministic fill).
  core::DuelStateData data = core.Data();
  for (auto& pl : data.materials) {
    if (pl.known_to != core::kKnownToBoth) pl = core::MaterialPlacement{};
  }
  fill_unseen_materials(data, cached_anon_slots, masked_ ? masked_perspective_ : -1, private_mat, nullptr);
  core = core::DuelState(std::move(data), /*validate=*/false);
  core_stale_ = false;
  snapshot_stale_ = false;
  return core;
}

StateHash64 SevenWondersDuelState::state_hash() const {
  Hasher h;
  std::vector<int> pub;
  pack_public(pub);
  h.add(pub.size());
  for (int x : pub) h.add(static_cast<std::uint32_t>(x));
  // Full truth hash includes all 183 material placements (including unseen slots).
  const auto& data = core.Data();
  for (core::MaterialIndex m = 0; m < kMaterialCount; ++m) {
    const auto& pl = data.materials[m];
    h.add(static_cast<std::uint32_t>(pl.zone));
    h.add(static_cast<std::uint32_t>(pl.position + 32768));
    h.add(static_cast<std::uint32_t>(pl.owner + 2));
    h.add(static_cast<std::uint32_t>(pl.known_to));
    h.add(static_cast<std::uint32_t>(pl.flags));
  }
  return h.finalize();
}

void SevenWondersDuelState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  switch (static_cast<SwdField>(fid)) {
    case kFieldPublic: {
      if (public_dirty_ || cached_public_vec.empty()) {
        thread_local std::vector<int> pub_scratch;
        pack_public(pub_scratch);
      }
      h.add_pod_array(cached_public_vec.data(), cached_public_vec.size());
      return;
    }
    case kFieldPrivate:
      h.add(static_cast<std::uint32_t>(private_mat[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
      return;
  }
  throw std::logic_error("swd: unknown field id in hash_field_slot");
}

void SevenWondersDuelState::hash_field_bulk(Hasher& h, viz::FieldId fid,
                                            const viz::VizTensor& v,
                                            int perspective) const {
  const std::size_t p_off = static_cast<std::size_t>(perspective);
  switch (static_cast<SwdField>(fid)) {
    case kFieldPublic: {
      h.add(static_cast<std::uint64_t>(fid));
      if (v.data[p_off]) {
        if (public_dirty_ || cached_public_vec.empty()) {
          thread_local std::vector<int> pub_scratch;
          pack_public(pub_scratch);
        }
        h.add_pod_array(cached_public_vec.data(), cached_public_vec.size());
      } else {
        h.combine(kHiddenHashSentinel);
      }
      return;
    }
    case kFieldPrivate: {
      h.add(static_cast<std::uint64_t>(fid));
      constexpr std::size_t kTotal =
          static_cast<std::size_t>(kPlayers) * static_cast<std::size_t>(kMaterialCount);
      std::int32_t tmp[kTotal];
      const std::size_t np = static_cast<std::size_t>(v.viewer_count());
      const std::uint8_t* vdata = v.data.data() + p_off;
      std::size_t k = 0;
      for (int p = 0; p < kPlayers; ++p) {
        const auto& row = private_mat[static_cast<std::size_t>(p)];
        for (int m = 0; m < kMaterialCount; ++m, ++k) {
          tmp[k] = vdata[k * np] ? row[static_cast<std::size_t>(m)] : kHiddenPrivateSlot;
        }
      }
      h.add_pod_array(tmp, kTotal);
      return;
    }
  }
  IGameState::hash_field_bulk(h, fid, v, perspective);
}

std::any SevenWondersDuelState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  switch (static_cast<SwdField>(fid)) {
    case kFieldPublic: {
      std::vector<int> pub;
      pack_public(pub);
      return std::any(std::move(pub));
    }
    case kFieldPrivate:
      return std::any(static_cast<int>(private_mat[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])]));
  }
  throw std::logic_error("swd: unknown field id in read_field_slot");
}

void SevenWondersDuelState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  switch (static_cast<SwdField>(fid)) {
    case kFieldPublic:
      unpack_public(viz::detail::any_to_int_vec(value, "swd public"));
      return;
    case kFieldPrivate:
      private_mat[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] =
          static_cast<std::int32_t>(std::any_cast<int>(value));
      core_stale_ = true;
      return;
  }
  throw std::logic_error("swd: unknown field id in write_field_slot");
}

void SevenWondersDuelState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  if (static_cast<SwdField>(fid) == kFieldPrivate) {
    private_mat[static_cast<std::size_t>(idx[0])][static_cast<std::size_t>(idx[1])] = kHiddenPrivateSlot;
    core_stale_ = true;
  }
}

void SevenWondersDuelState::mask_all_hidden_slots(const viz::VisibilitySchema& /*schema*/, int perspective) {
  // 1. Ensure public packet & cached_anon_slots are materialized before scrubbing core
  std::vector<int> pub;
  pack_public(pub);

  // 2. Mask opponent's private_mat row
  const int opp = 1 - perspective;
  if (opp >= 0 && opp < kPlayers) {
    private_mat[static_cast<std::size_t>(opp)].fill(kHiddenPrivateSlot);
  }
  masked_ = true;
  masked_perspective_ = perspective;

  // 3. Scrub core so NO hidden material identity (neither opponent private nor unseen decks/board) can leak
  core::DuelStateData data = core.Data();
  // Scrub visible_history down to required public events only
  auto req_evs = collect_required_public_events(data);
  data.visible_history[0] = req_evs;
  data.visible_history[1] = req_evs;
  for (std::size_t sc = 0; sc < core::kChanceScopeCount; ++sc) {
    data.chance_invocation_counters[sc] = (sc < core::kSetupChanceScopeCount) ? 1 : 0;
  }
  // Reset all non-public materials and fill deterministically from (public + private_mat[perspective])
  for (auto& pl : data.materials) {
    if (pl.known_to != core::kKnownToBoth) pl = core::MaterialPlacement{};
  }
  fill_unseen_materials(data, cached_anon_slots, perspective, private_mat, nullptr);
  core = core::DuelState(std::move(data), /*validate=*/false);
  core_stale_ = false;
}

}  // namespace board_ai::sevenwondersduel
