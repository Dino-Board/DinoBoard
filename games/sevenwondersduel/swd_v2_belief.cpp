#include "swd_v2_belief.h"

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../engine/core/belief_sequence.h"
#include "core/swd_core_rules.h"
#include "swd_actions.h"
#include "swd_rules.h"

namespace board_ai::sevenwondersduel {

namespace {

using namespace core;
using namespace core::generated;

constexpr MaterialIndex kWonderOffset =
    static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kWonder)]);
constexpr MaterialIndex kBuildingOffset =
    static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
constexpr MaterialIndex kProgressOffset =
    static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kProgress)]);
constexpr MaterialIndex kDivinityOffset =
    static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kDivinity)]);
constexpr MaterialIndex kConspOffset =
    static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kConspiracy)]);

constexpr int kEventRecordInts = 7;

inline float clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

inline MaterialIndex mat_idx(MaterialKind kind, std::int16_t id) {
  return static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(kind)] + (id - 1));
}

inline bool is_owned_by(const DuelStateData& d, MaterialIndex m, Player p) {
  return d.materials[m].zone == Zone::kPlayerArea && d.materials[m].owner == p;
}

inline bool is_constructed_wonder(const DuelStateData& d, MaterialIndex m, Player p) {
  return is_owned_by(d, m, p) &&
         (d.materials[m].flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
}

inline int spendable_coins(const DuelStateData& d, int p) {
  return d.players[static_cast<std::size_t>(p)].coins +
         d.players[static_cast<std::size_t>(p)].astarte_coins;
}

inline int pantheon_base_cost(const DuelStateData& d, int space, int player) {
  return (player == d.tracks.game_start_player) ? (9 - space) : (space + 2);
}

inline int player_offering_discount(const DuelStateData& d, Player player) {
  if (!d.has_pantheon()) return 0;
  int disc = 0;
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kOfferingTokens.size()); ++id) {
    if (is_owned_by(d, mat_idx(MaterialKind::kOffering, id), player)) {
      disc += kOfferingTokens[static_cast<std::size_t>(id - 1)].discount;
    }
  }
  return disc;
}

inline int military_vp(const DuelStateData& d, Player p) {
  const int c = d.tracks.conflict_position;
  if (c == 0) return 0;
  const Player ben = c > 0 ? d.tracks.game_start_player : 1 - d.tracks.game_start_player;
  if (p != ben) return 0;
  const int dist = std::abs(c);
  return dist >= 6 ? 10 : dist >= 3 ? 5 : 2;
}

std::vector<int> any_to_int_vec_local(const std::any& v) {
  if (const auto* p = std::any_cast<std::vector<int>>(&v)) return *p;
  if (const auto* p = std::any_cast<std::vector<std::int64_t>>(&v)) {
    std::vector<int> r;
    r.reserve(p->size());
    for (auto x : *p) r.push_back(static_cast<int>(x));
    return r;
  }
  return {};
}

bool prefix_consistent(const core::DuelState& cs, const std::vector<ActionId>& prefix) {
  if (prefix.empty() || cs.IsTerminal()) return true;
  Decision d = current_decision(cs);
  for (const auto& seq : d.atoms) {
    if (atom_prefix_matches(seq, prefix)) return true;
  }
  return false;
}

// Live 10-category unrealized score breakdown across all 4 expansion modes.
std::array<int, 10> compute_live_score_categories(const DuelStateData& data, Player player) {
  std::array<int, 10> scores{};
  constexpr std::size_t kBTCount = static_cast<std::size_t>(BuildingType::kSenator) + 1;
  std::array<int, 2> wonder_counts{};
  std::array<std::array<int, kBTCount>, 2> building_counts{};
  int grand_temple_count = 0;

  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kWonders.size()); ++id) {
    const MaterialIndex m = mat_idx(MaterialKind::kWonder, id);
    if (data.materials[m].zone == Zone::kExcluded) continue;
    for (Player city = 0; city < 2; ++city) {
      if (is_constructed_wonder(data, m, city)) {
        ++wonder_counts[static_cast<std::size_t>(city)];
        if (city == player) scores[5] += kWonders[static_cast<std::size_t>(id - 1)].item.victory_points;
      }
    }
  }
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kBuildings.size()); ++id) {
    const BuildingData& b = kBuildings[static_cast<std::size_t>(id - 1)];
    const MaterialIndex m = mat_idx(MaterialKind::kBuilding, id);
    if (data.materials[m].zone == Zone::kExcluded) continue;
    for (Player city = 0; city < 2; ++city) {
      if (is_owned_by(data, m, city)) {
        ++building_counts[static_cast<std::size_t>(city)][static_cast<std::size_t>(b.type)];
        if (city == player) {
          if (b.age == 6) ++grand_temple_count;
          switch (b.type) {
            case BuildingType::kBlue: scores[0] += b.item.victory_points; break;
            case BuildingType::kGreen: scores[1] += b.item.victory_points; break;
            case BuildingType::kYellow: scores[2] += b.item.victory_points; break;
            case BuildingType::kPurple: scores[3] += b.item.victory_points; break;
            default: break;
          }
        }
      }
    }
  }
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kBuildings.size()); ++id) {
    const MaterialIndex m = mat_idx(MaterialKind::kBuilding, id);
    if (data.materials[m].zone == Zone::kExcluded || !is_owned_by(data, m, player)) continue;
    const BuildingData& b = kBuildings[static_cast<std::size_t>(id - 1)];
    if (b.guild_reward_wonders) {
      scores[3] += 2 * std::max(wonder_counts[0], wonder_counts[1]);
    }
    if (b.guild_reward_coin_triplets) {
      scores[3] += std::max(data.players[0].coins / 3, data.players[1].coins / 3);
    }
    if (b.guild_reward_building_types_mask != 0) {
      int c0 = 0, c1 = 0;
      for (std::size_t t = 0; t < kBTCount; ++t) {
        if ((b.guild_reward_building_types_mask & (1U << t)) != 0) {
          c0 += building_counts[0][t];
          c1 += building_counts[1][t];
        }
      }
      scores[3] += std::max(c0, c1);
    }
  }
  if (data.has_pantheon()) {
    scores[3] += grand_temple_count >= 3 ? 21 : grand_temple_count == 2 ? 12 : grand_temple_count == 1 ? 5 : 0;
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kDivinities.size()); ++id) {
      const MaterialIndex m = mat_idx(MaterialKind::kDivinity, id);
      if (data.materials[m].zone != Zone::kExcluded && is_owned_by(data, m, player)) {
        scores[4] += kDivinities[static_cast<std::size_t>(id - 1)].item.victory_points;
      }
    }
    scores[4] += data.players[static_cast<std::size_t>(player)].astarte_coins;
  }

  int progress_count = 0;
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kProgressTokens.size()); ++id) {
    const MaterialIndex m = mat_idx(MaterialKind::kProgress, id);
    if (data.materials[m].zone != Zone::kExcluded && is_owned_by(data, m, player)) {
      ++progress_count;
      scores[6] += kProgressTokens[static_cast<std::size_t>(id - 1)].victory_points;
    }
  }
  if (is_owned_by(data, mat_idx(MaterialKind::kProgress, 6), player)) {
    scores[6] += 3 * progress_count;
  }
  if (data.has_pantheon() && is_owned_by(data, mat_idx(MaterialKind::kProgress, 13), player)) {
    int tok = 0;
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kMythologyTokens.size()); ++id) {
      if (is_owned_by(data, mat_idx(MaterialKind::kMythology, id), player)) ++tok;
    }
    for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kOfferingTokens.size()); ++id) {
      if (is_owned_by(data, mat_idx(MaterialKind::kOffering, id), player)) ++tok;
    }
    scores[6] += 2 * tok;
  }
  scores[7] = data.players[static_cast<std::size_t>(player)].coins / 3;
  scores[8] = military_vp(data, player);
  if (data.has_agora()) {
    constexpr std::array<int, 6> chamber_points{{1, 2, 3, 3, 2, 1}};
    for (std::size_t c = 0; c < 6; ++c) {
      if (data.senate_influence[static_cast<std::size_t>(player)][c] >
          data.senate_influence[static_cast<std::size_t>(1 - player)][c]) {
        scores[9] += chamber_points[c];
      }
    }
  }
  return scores;
}

std::vector<int> pack_event_history(
    const std::array<std::deque<SwdV2EventRecord>, kPlayers>& hist) {
  std::vector<int> out;
  for (int p = 0; p < kPlayers; ++p) {
    const auto& dq = hist[static_cast<std::size_t>(p)];
    out.push_back(static_cast<int>(dq.size()));
    for (const auto& r : dq) {
      out.push_back(r.step);
      out.push_back(r.actor);
      out.push_back(r.kind);
      out.push_back(r.slot_or_bucket);
      out.push_back(r.revealed_id);
      out.push_back(r.actor_slot_cost);
      out.push_back(r.opp_slot_cost);
    }
  }
  return out;
}

void unpack_event_history(
    const std::vector<int>& flat,
    std::array<std::deque<SwdV2EventRecord>, kPlayers>& hist) {
  std::size_t at = 0;
  for (int p = 0; p < kPlayers; ++p) {
    auto& dq = hist[static_cast<std::size_t>(p)];
    dq.clear();
    if (at >= flat.size()) return;
    const int cnt = flat[at++];
    if (cnt < 0 || cnt > kSwdV2MaxEventHistory ||
        at + static_cast<std::size_t>(cnt * kEventRecordInts) > flat.size()) {
      return;
    }
    for (int i = 0; i < cnt; ++i) {
      SwdV2EventRecord r;
      r.step = flat[at++];
      r.actor = flat[at++];
      r.kind = flat[at++];
      r.slot_or_bucket = flat[at++];
      r.revealed_id = flat[at++];
      r.actor_slot_cost = flat[at++];
      r.opp_slot_cost = flat[at++];
      dq.push_back(r);
    }
  }
}

struct V2HiddenPools {
  std::array<int, kSwdV2BeliefClasses> pool{};
  std::array<int, kSwdV2BeliefSegments> sizes{};
  std::array<int, 6> pantheon_anon_idx{{-1, -1, -1, -1, -1, -1}};
  std::array<int, 6> pantheon_subtype{{0, 0, 0, 0, 0, 0}};
  std::vector<int> opp_consp_anon_indices;
  int hidden_pantheon_count = 0;
  int opp_hidden_consp_count = 0;
  int total_hidden_targets = 0;
};

// Inspect ONLY observer-visible information (safe on both truth and masked states).
V2HiddenPools analyze_v2_hidden_pools(const SevenWondersDuelState& st, int observer) {
  V2HiddenPools out;
  const int opp = 1 - observer;
  const DuelStateData& d = st.synced_core().Data();
  const std::uint8_t obs_bit = KnownToPlayer(observer);

  if (d.has_pantheon()) {
    for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
      const auto& pl = d.materials[kDivinityOffset + di];
      if (pl.zone == Zone::kExcluded) continue;
      const int dt = kDivinities[static_cast<std::size_t>(di)].type;
      if ((pl.known_to & obs_bit) == 0 && dt >= 1 && dt <= 5) {
        out.pool[static_cast<std::size_t>(di)] = 1;
      }
    }
  }

  if (d.has_agora()) {
    for (int ci = 0; ci < kSwdV2ConspiracyClasses; ++ci) {
      const auto& pl = d.materials[kConspOffset + ci];
      if (pl.zone == Zone::kExcluded) continue;
      if ((pl.known_to & obs_bit) == 0) {
        out.pool[static_cast<std::size_t>(kSwdV2DivinityClasses + ci)] = 1;
      }
    }
  }

  std::vector<int> pub;
  st.pack_public(pub);
  for (std::size_t si = 0; si < st.cached_anon_slots.size(); ++si) {
    const auto& s = st.cached_anon_slots[si];
    if ((s.known_to & obs_bit) != 0) continue;
    if (d.has_pantheon() &&
        s.kind == static_cast<std::uint8_t>(MaterialKind::kDivinity) &&
        s.zone == static_cast<std::uint8_t>(Zone::kPantheon) &&
        s.position >= 1 && s.position <= 6 &&
        s.subtype >= 1 && s.subtype <= 5) {
      const auto seg = static_cast<std::size_t>(s.position - 1);
      if (out.pantheon_anon_idx[seg] < 0) {
        out.pantheon_anon_idx[seg] = static_cast<int>(si);
        out.pantheon_subtype[seg] = static_cast<int>(s.subtype);
        out.sizes[seg] = 1;
        ++out.hidden_pantheon_count;
      }
    } else if (d.has_agora() &&
               s.kind == static_cast<std::uint8_t>(MaterialKind::kConspiracy) &&
               s.zone == static_cast<std::uint8_t>(Zone::kPlayerArea) &&
               s.owner == opp &&
               (s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kTriggered)) == 0) {
      out.opp_consp_anon_indices.push_back(static_cast<int>(si));
    }
  }
  out.opp_hidden_consp_count = static_cast<int>(out.opp_consp_anon_indices.size());
  out.sizes[kSwdV2PantheonSegments] = out.opp_hidden_consp_count;
  out.total_hidden_targets = out.hidden_pantheon_count + out.opp_hidden_consp_count;
  return out;
}

class SwdV2DisjointPoolEvaluator final : public IBeliefEvaluator {
 public:
  SwdV2DisjointPoolEvaluator(const IBeliefEvaluator& inner,
                             const BeliefSequenceLayout& layout,
                             const V2HiddenPools& hp)
      : inner_(inner),
        classes_(layout.classes),
        segments_(layout.segments),
        pdim_(belief_sequence::prefix_dim(layout)),
        sizes_(hp.sizes) {
    for (int s = 0; s < kSwdV2PantheonSegments; ++s) {
      auto& mask = in_seg_[static_cast<std::size_t>(s)];
      mask.fill(0);
      const int dt = hp.pantheon_subtype[static_cast<std::size_t>(s)];
      if (hp.sizes[static_cast<std::size_t>(s)] > 0 && dt >= 1 && dt <= 5) {
        for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
          if (hp.pool[static_cast<std::size_t>(di)] != 0 &&
              kDivinities[static_cast<std::size_t>(di)].type == dt) {
            mask[static_cast<std::size_t>(di)] = 1;
          }
        }
      }
    }
    auto& consp_mask = in_seg_[kSwdV2PantheonSegments];
    consp_mask.fill(0);
    for (int ci = 0; ci < kSwdV2ConspiracyClasses; ++ci) {
      const std::size_t cls = static_cast<std::size_t>(kSwdV2DivinityClasses + ci);
      if (hp.pool[cls] != 0) consp_mask[cls] = 1;
    }
  }

  bool evaluate(const std::vector<float>& features,
                std::vector<float>* logits) const override {
    return inner_.evaluate(features, logits);
  }

  void evaluate_steps(const std::vector<float>& features,
                      const std::vector<float>& prefixes,
                      int rows,
                      std::vector<float>* logits) const override {
    inner_.evaluate_steps(features, prefixes, rows, logits);
    if (static_cast<int>(logits->size()) != rows * classes_) return;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < rows; ++r) {
      const float* pref = prefixes.data() + static_cast<std::size_t>(r) * pdim_;
      int seg = segments_ - 1;
      for (int s = 0; s < segments_; ++s) {
        if (pref[segments_ * classes_ + s] > 0.5f) {
          seg = s;
          break;
        }
      }
      std::array<std::uint8_t, kSwdV2BeliefClasses> used_any{};
      for (int s = 0; s < segments_; ++s) {
        const float* sc = pref + s * classes_;
        for (int c = 0; c < classes_; ++c) {
          if (sc[c] > 0.5f) used_any[static_cast<std::size_t>(c)] = 1;
        }
      }
      const float* seg_chosen = pref + seg * classes_;
      int chosen_in_seg = 0;
      int last = -1;
      for (int c = 0; c < classes_; ++c) {
        if (seg_chosen[c] > 0.5f) {
          ++chosen_in_seg;
          last = c;
        }
      }
      const int rem_need = sizes_[static_cast<std::size_t>(seg)] - chosen_in_seg;
      const auto& pool_mask = in_seg_[static_cast<std::size_t>(seg)];
      float* z = logits->data() + static_cast<std::size_t>(r) * classes_;
      int above = 0;
      for (int c = classes_ - 1; c >= 0; --c) {
        const bool avail = pool_mask[static_cast<std::size_t>(c)] != 0 &&
                           used_any[static_cast<std::size_t>(c)] == 0;
        if (c <= last || !avail || above < rem_need - 1) z[c] = kNegInf;
        if (avail) ++above;
      }
    }
  }

 private:
  const IBeliefEvaluator& inner_;
  int classes_;
  int segments_;
  int pdim_;
  std::array<std::array<std::uint8_t, kSwdV2BeliefClasses>, kSwdV2BeliefSegments> in_seg_{};
  std::array<int, kSwdV2BeliefSegments> sizes_{};
};

}  // namespace

AnyMap SevenWondersDuelV2BeliefTracker::pack_init_payload(
    const IGameState& gt_state, int perspective) const {
  AnyMap out = serialize();
  if (perspective >= 0 && perspective < kPlayers) {
    const auto& st = checked_cast<SevenWondersDuelState>(gt_state);
    std::vector<int> priv(sevenwondersduel::kMaterialCount, 0);
    for (int m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
      priv[static_cast<std::size_t>(m)] =
          static_cast<int>(st.private_mat[static_cast<std::size_t>(perspective)][static_cast<std::size_t>(m)]);
    }
    out["own_private_mat"] = std::any(std::move(priv));
  }
  return out;
}

void SevenWondersDuelV2BeliefTracker::init(
    IGameState& state, int perspective, const AnyMap& payload) {
  public_event_count_ = 0;
  conspire_counts_.fill(0);
  prepare_counts_.fill(0);
  myth_place_counts_.fill(0);
  private_action_counts_.fill(0);
  trigger_counts_.fill(0);
  remnant_top_counts_.fill(0);
  remnant_bot_counts_.fill(0);
  self_topdeck_pickups_.fill(0);
  drew_opp_topdeck_counts_.fill(0);
  passed_trigger_turns_.fill(0);
  box_pick_counts_.fill(0);
  obscurantism_lock_counts_.fill(0);
  private_box_pick_counts_.fill(0);
  active_prepared_est_.fill(0);
  just_prepared_step_ = {-1, -1};
  for (auto& a : prepare_by_age_) a.fill(0);
  last_prepare_step_ = {-1, -1};
  last_conspire_step_ = {-1, -1};
  topdeck_pending_owner_ = -1;
  curia_draft_seen_ = false;
  prev_was_wonder_sac_ = false;
  prev_was_consp_sac_ = false;
  pending_sac_building_id_ = -1;
  pending_progress_context_ = kCtxNone;
  in_bonus_build_ = false;
  in_curia_trigger_ = false;
  last_actor_ = -1;
  pantheon_placer_.fill(0);
  pantheon_place_step_ = {-1, -1, -1, -1, -1, -1};
  for (auto& dq : prepared_steps_) dq.clear();
  for (auto& dq : event_history_) dq.clear();
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto load2 = [&](const char* key, std::array<int, kPlayers>& dst) {
    if (auto it = payload.find(key); it != payload.end()) {
      auto v = any_to_int_vec_local(it->second);
      for (int p = 0; p < kPlayers && p < static_cast<int>(v.size()); ++p) {
        dst[static_cast<std::size_t>(p)] = v[static_cast<std::size_t>(p)];
      }
    }
  };
  auto load_int = [&](const char* key, int& dst) {
    if (auto it = payload.find(key); it != payload.end()) {
      if (const auto* p = std::any_cast<int>(&it->second)) dst = *p;
      else if (const auto* p64 = std::any_cast<std::int64_t>(&it->second)) dst = static_cast<int>(*p64);
    }
  };
  load_int("public_event_count", public_event_count_);
  load2("conspire_counts", conspire_counts_);
  load2("prepare_counts", prepare_counts_);
  load2("myth_place_counts", myth_place_counts_);
  load2("private_action_counts", private_action_counts_);
  load2("trigger_counts", trigger_counts_);
  load2("remnant_top_counts", remnant_top_counts_);
  load2("remnant_bot_counts", remnant_bot_counts_);
  load2("self_topdeck_pickups", self_topdeck_pickups_);
  load2("drew_opp_topdeck_counts", drew_opp_topdeck_counts_);
  load2("passed_trigger_turns", passed_trigger_turns_);
  load2("box_pick_counts", box_pick_counts_);
  load2("obscurantism_lock_counts", obscurantism_lock_counts_);
  load2("private_box_pick_counts", private_box_pick_counts_);
  load2("active_prepared_est", active_prepared_est_);
  load2("just_prepared_step", just_prepared_step_);
  load2("last_prepare_step", last_prepare_step_);
  load2("last_conspire_step", last_conspire_step_);
  load_int("topdeck_pending_owner", topdeck_pending_owner_);
  load_int("pending_sac_building_id", pending_sac_building_id_);
  load_int("pending_progress_context", pending_progress_context_);
  load_int("last_actor", last_actor_);
  int tmp_flag = 0;
  load_int("curia_draft_seen", tmp_flag);
  curia_draft_seen_ = (tmp_flag != 0);
  tmp_flag = 0;
  load_int("prev_was_wonder_sac", tmp_flag);
  prev_was_wonder_sac_ = (tmp_flag != 0);
  tmp_flag = 0;
  load_int("prev_was_consp_sac", tmp_flag);
  prev_was_consp_sac_ = (tmp_flag != 0);
  tmp_flag = 0;
  load_int("in_bonus_build", tmp_flag);
  in_bonus_build_ = (tmp_flag != 0);
  tmp_flag = 0;
  load_int("in_curia_trigger", tmp_flag);
  in_curia_trigger_ = (tmp_flag != 0);
  for (int p = 0; p < kPlayers; ++p) {
    const char* key = (p == 0) ? "prepared_steps_0" : "prepared_steps_1";
    if (auto it = payload.find(key); it != payload.end()) {
      auto v = any_to_int_vec_local(it->second);
      prepared_steps_[static_cast<std::size_t>(p)].assign(v.begin(), v.end());
    }
  }

  if (auto it = payload.find("prepare_by_age"); it != payload.end()) {
    auto v = any_to_int_vec_local(it->second);
    if (v.size() >= 6) {
      for (int p = 0; p < kPlayers; ++p) {
        for (int a = 0; a < 3; ++a) {
          prepare_by_age_[static_cast<std::size_t>(p)][static_cast<std::size_t>(a)] =
              v[static_cast<std::size_t>(p * 3 + a)];
        }
      }
    }
  }
  if (auto it = payload.find("pantheon_placer"); it != payload.end()) {
    auto v = any_to_int_vec_local(it->second);
    for (int s = 0; s < 6 && s < static_cast<int>(v.size()); ++s) {
      pantheon_placer_[static_cast<std::size_t>(s)] = v[static_cast<std::size_t>(s)];
    }
  }
  if (auto it = payload.find("pantheon_place_step"); it != payload.end()) {
    auto v = any_to_int_vec_local(it->second);
    for (int s = 0; s < 6 && s < static_cast<int>(v.size()); ++s) {
      pantheon_place_step_[static_cast<std::size_t>(s)] = v[static_cast<std::size_t>(s)];
    }
  }
  if (auto it = payload.find("event_history"); it != payload.end()) {
    unpack_event_history(any_to_int_vec_local(it->second), event_history_);
  }

  if (perspective >= 0 && perspective < kPlayers) {
    if (auto* st = dynamic_cast<SevenWondersDuelState*>(&state)) {
      if (auto it = payload.find("own_private_mat"); it != payload.end()) {
        auto v = any_to_int_vec_local(it->second);
        if (static_cast<int>(v.size()) == sevenwondersduel::kMaterialCount) {
          for (int m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
            st->private_mat[static_cast<std::size_t>(perspective)][static_cast<std::size_t>(m)] =
                static_cast<std::int32_t>(v[static_cast<std::size_t>(m)]);
          }
          st->mark_core_stale();
        }
      }
    }
  }
}

void SevenWondersDuelV2BeliefTracker::observe_public_event(
    int actor, ActionId action, const std::vector<PublicEvent>& /*events*/) {
  ++public_event_count_;
  if (actor >= 0 && actor < kPlayers) {
    const auto p = static_cast<std::size_t>(actor);
    constexpr int kWonOff = static_cast<int>(kWonderOffset);
    constexpr int kBldOff = static_cast<int>(kBuildingOffset);
    constexpr int kProgOff = static_cast<int>(kProgressOffset);
    constexpr int kDivOff = static_cast<int>(kDivinityOffset);
    constexpr int kCoOff = static_cast<int>(kConspOffset);
    constexpr int kOffOff =
        static_cast<int>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kOffering)]);
    constexpr ActionId kCuriaJuliaAtom = atom::kEntityBase + kWonOff + 12;  // Wonder #13 Curia Julia

    if (last_actor_ != -1 && last_actor_ != actor) {
      prev_was_wonder_sac_ = false;
      prev_was_consp_sac_ = false;
      pending_sac_building_id_ = -1;
      pending_progress_context_ = kCtxNone;
      in_bonus_build_ = false;
      in_curia_trigger_ = false;
    }
    last_actor_ = actor;

    auto push_ev = [&](SwdV2PublicEventKind kind, int slot_or_bucket = -1, int revealed_id = -1) {
      auto& dq = event_history_[p];
      if (static_cast<int>(dq.size()) >= kSwdV2MaxEventHistory) dq.pop_front();
      SwdV2EventRecord rec;
      rec.step = public_event_count_;
      rec.actor = actor;
      rec.kind = static_cast<int>(kind);
      rec.slot_or_bucket = slot_or_bucket;
      rec.revealed_id = revealed_id;
      dq.push_back(rec);
    };

    const bool is_payment =
        (action >= atom::kPaymentBase && action < atom::kPaymentBase + 6);
    const bool is_offering =
        (action >= atom::kEntityBase + kOffOff && action < atom::kEntityBase + atom::kMaterialCount);
    const bool is_wonder_sac =
        (action >= atom::kWonderMatBase && action < atom::kWonderMatBase + atom::kBuildingCount);
    const bool is_consp_sac =
        (action >= atom::kConspMatBase && action < atom::kConspMatBase + atom::kBuildingCount);
    const bool is_discard =
        (action >= atom::kDiscardBase && action < atom::kDiscardBase + atom::kBuildingCount);
    const bool is_pantheon_slot =
        (action >= atom::kPantheonSlotBase && action < atom::kPantheonSlotBase + 6);
    const bool is_building_pick =
        (!prev_was_wonder_sac_ &&
         action >= atom::kEntityBase + kBldOff &&
         action < atom::kEntityBase + kBldOff + atom::kBuildingCount);

    const bool is_regular_turn_action =
        ((is_building_pick && !in_bonus_build_) ||
         is_discard || is_wonder_sac || is_consp_sac || is_pantheon_slot);
    if (is_regular_turn_action &&
        !prepared_steps_[p].empty() &&
        public_event_count_ > just_prepared_step_[p] + 1) {
      ++passed_trigger_turns_[p];
      push_ev(SwdV2PublicEventKind::kPassTriggerTurn);
    }

    const bool is_progress_entity =
        (action >= atom::kEntityBase + kProgOff && action < atom::kEntityBase + kProgOff + 15);
    const bool is_consp_entity =
        (action >= atom::kEntityBase + kCoOff &&
         action < atom::kEntityBase + kCoOff + kSwdV2ConspiracyClasses);
    if (!is_payment && action != atom::kHidden && !is_progress_entity) {
      pending_progress_context_ = kCtxNone;
    }
    if (!is_payment && !is_offering && action != atom::kConfirm && !is_building_pick) {
      in_bonus_build_ = false;
    }
    if (!is_payment && action != atom::kConfirm && !is_consp_entity) {
      in_curia_trigger_ = false;
    }

    const bool is_curia_draft =
        (!curia_draft_seen_ && !prev_was_wonder_sac_ && action == kCuriaJuliaAtom);
    if (is_curia_draft) curia_draft_seen_ = true;

    if (action == atom::kConspire || is_curia_draft) {
      ++conspire_counts_[p];
      last_conspire_step_[p] = public_event_count_;
      if (topdeck_pending_owner_ == actor) {
        ++self_topdeck_pickups_[p];
      } else if (topdeck_pending_owner_ == (1 - actor)) {
        ++drew_opp_topdeck_counts_[p];
      }
      topdeck_pending_owner_ = -1;
      push_ev(is_curia_draft ? SwdV2PublicEventKind::kCuriaConspire
                             : SwdV2PublicEventKind::kConspire);
    } else if (is_consp_sac) {
      prev_was_consp_sac_ = true;
      pending_sac_building_id_ = (action - atom::kConspMatBase) + 1;
    } else if (is_consp_entity) {
      const int cid = (action - (atom::kEntityBase + kCoOff)) + 1;
      ++trigger_counts_[p];
      if (in_curia_trigger_) {
        in_curia_trigger_ = false;
      } else if (!prepared_steps_[p].empty()) {
        prepared_steps_[p].pop_front();
        active_prepared_est_[p] = static_cast<int>(prepared_steps_[p].size());
        if (prepared_steps_[p].empty()) {
          passed_trigger_turns_[p] = 0;
        } else {
          passed_trigger_turns_[p] =
              std::max(0, (public_event_count_ - prepared_steps_[p].front()) / 3);
        }
      }
      push_ev(SwdV2PublicEventKind::kTriggerConspiracy, -1, cid);
      if (cid == 5) {
        pending_progress_context_ = kCtxObscurantism;
      } else if (cid == 10) {
        pending_progress_context_ = kCtxPrivateBoxPick;
      } else if (cid == 7 || cid == 8) {
        in_bonus_build_ = true;
      }
    } else if (action == atom::kRemnantBase + 0) {
      ++remnant_bot_counts_[p];
      push_ev(SwdV2PublicEventKind::kRemnantBottom);
    } else if (action == atom::kRemnantBase + 1) {
      ++remnant_top_counts_[p];
      topdeck_pending_owner_ = actor;
      push_ev(SwdV2PublicEventKind::kRemnantTop);
    } else if (is_pantheon_slot) {
      const int s = action - atom::kPantheonSlotBase;
      ++myth_place_counts_[p];
      pantheon_placer_[static_cast<std::size_t>(s)] = actor + 1;
      pantheon_place_step_[static_cast<std::size_t>(s)] = public_event_count_;
      push_ev(SwdV2PublicEventKind::kPlacePantheonSlot, s);
    } else if (action >= atom::kEntityBase + kDivOff &&
               action < atom::kEntityBase + kDivOff + 16) {
      const int did = (action - (atom::kEntityBase + kDivOff)) + 1;
      if (did == 8) in_bonus_build_ = true;
      push_ev(SwdV2PublicEventKind::kActivateDivinity, -1, did);
    } else if (action >= atom::kDivDeckBase && action < atom::kDivDeckBase + 5) {
      const int dt = (action - atom::kDivDeckBase);
      push_ev(SwdV2PublicEventKind::kDeckDivinityPick, dt, dt + 1);
    } else if (is_progress_entity) {
      const int pid = (action - (atom::kEntityBase + kProgOff)) + 1;
      if (pending_progress_context_ == kCtxObscurantism) {
        ++obscurantism_lock_counts_[p];
        pending_progress_context_ = kCtxNone;
        push_ev(SwdV2PublicEventKind::kObscurantismLock, -1, pid);
      } else {
        ++box_pick_counts_[p];
        pending_progress_context_ = kCtxNone;
        push_ev(SwdV2PublicEventKind::kBoxTokenPick, -1, pid);
      }
    } else if (prev_was_wonder_sac_ &&
               action >= atom::kEntityBase + kWonOff &&
               action < atom::kEntityBase + kWonOff + 16) {
      const int wid = (action - (atom::kEntityBase + kWonOff)) + 1;
      if (wid == 5) in_bonus_build_ = true;
      else if (wid == 6) pending_progress_context_ = kCtxPrivateBoxPick;
      else if (wid == 13) in_curia_trigger_ = true;
    } else if (is_building_pick) {
      if (in_bonus_build_) in_bonus_build_ = false;
    } else if (action == atom::kConfirm) {
      if (in_curia_trigger_) in_curia_trigger_ = false;
    } else if (action == atom::kHidden) {
      ++private_action_counts_[p];
      if (prev_was_consp_sac_) {
        const int sac_id = pending_sac_building_id_;
        prev_was_consp_sac_ = false;
        pending_sac_building_id_ = -1;
        ++prepare_counts_[p];
        last_prepare_step_[p] = public_event_count_;
        prepared_steps_[p].push_back(public_event_count_);
        active_prepared_est_[p] = static_cast<int>(prepared_steps_[p].size());
        just_prepared_step_[p] = public_event_count_;
        int bucket = 2;
        if (sac_id >= 1 && sac_id <= atom::kBuildingCount) {
          const int card_age = kBuildings[static_cast<std::size_t>(sac_id - 1)].age;
          bucket = (card_age == 1) ? 0 : (card_age == 2 ? 1 : 2);
          ++prepare_by_age_[p][static_cast<std::size_t>(bucket)];
        }
        push_ev(SwdV2PublicEventKind::kPrepareConspiracy, bucket, sac_id);
      } else if (pending_progress_context_ == kCtxObscurantism) {
        ++obscurantism_lock_counts_[p];
        pending_progress_context_ = kCtxNone;
        push_ev(SwdV2PublicEventKind::kObscurantismLock);
      } else if (pending_progress_context_ == kCtxPrivateBoxPick) {
        ++private_box_pick_counts_[p];
        pending_progress_context_ = kCtxNone;
        push_ev(SwdV2PublicEventKind::kBoxTokenPick);
      }
    }

    if (!is_payment) {
      prev_was_wonder_sac_ = is_wonder_sac;
      if (!is_consp_sac) {
        prev_was_consp_sac_ = false;
        pending_sac_building_id_ = -1;
      }
    }
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
}

AnyMap SevenWondersDuelV2BeliefTracker::serialize() const {
  AnyMap out;
  out["public_event_count"] = std::any(public_event_count_);
  out["conspire_counts"] = std::any(std::vector<int>{conspire_counts_[0], conspire_counts_[1]});
  out["prepare_counts"] = std::any(std::vector<int>{prepare_counts_[0], prepare_counts_[1]});
  out["myth_place_counts"] = std::any(std::vector<int>{myth_place_counts_[0], myth_place_counts_[1]});
  out["private_action_counts"] = std::any(std::vector<int>{private_action_counts_[0], private_action_counts_[1]});
  out["trigger_counts"] = std::any(std::vector<int>{trigger_counts_[0], trigger_counts_[1]});
  out["remnant_top_counts"] = std::any(std::vector<int>{remnant_top_counts_[0], remnant_top_counts_[1]});
  out["remnant_bot_counts"] = std::any(std::vector<int>{remnant_bot_counts_[0], remnant_bot_counts_[1]});
  out["self_topdeck_pickups"] = std::any(std::vector<int>{self_topdeck_pickups_[0], self_topdeck_pickups_[1]});
  out["drew_opp_topdeck_counts"] = std::any(std::vector<int>{drew_opp_topdeck_counts_[0], drew_opp_topdeck_counts_[1]});
  out["passed_trigger_turns"] = std::any(std::vector<int>{passed_trigger_turns_[0], passed_trigger_turns_[1]});
  out["box_pick_counts"] = std::any(std::vector<int>{box_pick_counts_[0], box_pick_counts_[1]});
  out["obscurantism_lock_counts"] = std::any(std::vector<int>{obscurantism_lock_counts_[0], obscurantism_lock_counts_[1]});
  out["private_box_pick_counts"] = std::any(std::vector<int>{private_box_pick_counts_[0], private_box_pick_counts_[1]});
  out["active_prepared_est"] = std::any(std::vector<int>{active_prepared_est_[0], active_prepared_est_[1]});
  out["just_prepared_step"] = std::any(std::vector<int>{just_prepared_step_[0], just_prepared_step_[1]});
  out["last_prepare_step"] = std::any(std::vector<int>{last_prepare_step_[0], last_prepare_step_[1]});
  out["last_conspire_step"] = std::any(std::vector<int>{last_conspire_step_[0], last_conspire_step_[1]});
  out["prepare_by_age"] = std::any(std::vector<int>{
      prepare_by_age_[0][0], prepare_by_age_[0][1], prepare_by_age_[0][2],
      prepare_by_age_[1][0], prepare_by_age_[1][1], prepare_by_age_[1][2],
  });
  out["pantheon_placer"] = std::any(std::vector<int>(pantheon_placer_.begin(), pantheon_placer_.end()));
  out["pantheon_place_step"] = std::any(std::vector<int>(pantheon_place_step_.begin(), pantheon_place_step_.end()));
  out["topdeck_pending_owner"] = std::any(topdeck_pending_owner_);
  out["pending_sac_building_id"] = std::any(pending_sac_building_id_);
  out["pending_progress_context"] = std::any(pending_progress_context_);
  out["last_actor"] = std::any(last_actor_);
  out["curia_draft_seen"] = std::any(static_cast<int>(curia_draft_seen_ ? 1 : 0));
  out["prev_was_wonder_sac"] = std::any(static_cast<int>(prev_was_wonder_sac_ ? 1 : 0));
  out["prev_was_consp_sac"] = std::any(static_cast<int>(prev_was_consp_sac_ ? 1 : 0));
  out["in_bonus_build"] = std::any(static_cast<int>(in_bonus_build_ ? 1 : 0));
  out["in_curia_trigger"] = std::any(static_cast<int>(in_curia_trigger_ ? 1 : 0));
  out["prepared_steps_0"] = std::any(std::vector<int>(prepared_steps_[0].begin(), prepared_steps_[0].end()));
  out["prepared_steps_1"] = std::any(std::vector<int>(prepared_steps_[1].begin(), prepared_steps_[1].end()));
  out["event_history"] = std::any(pack_event_history(event_history_));
  return out;
}

void SevenWondersDuelV2BeliefTracker::prepare_for_root(
    const IGameState& root_state, int root_player,
    const IBeliefFeatureExtractor* extractor,
    const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kSwdV2BeliefClasses || layout.segments != kSwdV2BeliefSegments) {
    throw std::logic_error("swd_v2 tracker: unexpected belief sequence layout");
  }

  const auto& st = checked_cast<SevenWondersDuelState>(root_state);
  const V2HiddenPools hp = analyze_v2_hidden_pools(st, root_player);
  // Fast-path: 0 neural queries in pure Base mode or whenever 0 hidden targets exist.
  if (hp.total_hidden_targets <= 0) return;

  std::array<int, 6> have_div_type{};
  std::array<int, 6> need_div_type{};
  for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
    if (hp.pool[static_cast<std::size_t>(di)] != 0) {
      const int dt = kDivinities[static_cast<std::size_t>(di)].type;
      if (dt >= 1 && dt <= 5) ++have_div_type[static_cast<std::size_t>(dt)];
    }
  }
  for (int s = 0; s < kSwdV2PantheonSegments; ++s) {
    if (hp.sizes[static_cast<std::size_t>(s)] > 0) {
      const int dt = hp.pantheon_subtype[static_cast<std::size_t>(s)];
      if (dt < 1 || dt > 5) return;
      ++need_div_type[static_cast<std::size_t>(dt)];
    }
  }
  for (int dt = 1; dt <= 5; ++dt) {
    if (need_div_type[static_cast<std::size_t>(dt)] > have_div_type[static_cast<std::size_t>(dt)]) {
      return;
    }
  }
  int have_consp = 0;
  for (int ci = 0; ci < kSwdV2ConspiracyClasses; ++ci) {
    have_consp += hp.pool[static_cast<std::size_t>(kSwdV2DivinityClasses + ci)];
  }
  if (hp.opp_hidden_consp_count > have_consp) return;

  belief_sequence::Problem problem;
  problem.pool.assign(hp.pool.begin(), hp.pool.end());
  problem.sizes.assign(hp.sizes.begin(), hp.sizes.end());

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("swd_v2 tracker: belief feature size mismatch");
  }

  SwdV2DisjointPoolEvaluator disjoint_eval(*evaluator, layout, hp);
  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x3757445632424c46ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, disjoint_eval, kSwdV2BeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

bool SevenWondersDuelV2BeliefTracker::get_conspiracy_marginals(
    int perspective, std::array<float, kSwdV2ConspiracyClasses>* out) const {
  out->fill(0.0f);
  if (!samples_ || samples_->empty() || samples_observer_ != perspective) return false;
  const float inv = 1.0f / static_cast<float>(samples_->size());
  for (const auto& deal : *samples_) {
    if (static_cast<int>(deal.size()) <= kSwdV2PantheonSegments) continue;
    for (int cls : deal[kSwdV2PantheonSegments]) {
      const int ci = cls - kSwdV2DivinityClasses;
      if (ci >= 0 && ci < kSwdV2ConspiracyClasses) {
        (*out)[static_cast<std::size_t>(ci)] += inv;
      }
    }
  }
  return true;
}

bool SevenWondersDuelV2BeliefTracker::get_pantheon_slot_marginals(
    int perspective,
    std::array<std::array<float, kSwdV2DivinityClasses>, 6>* out) const {
  for (auto& row : *out) row.fill(0.0f);
  if (!samples_ || samples_->empty() || samples_observer_ != perspective) return false;
  const float inv = 1.0f / static_cast<float>(samples_->size());
  for (const auto& deal : *samples_) {
    for (int s = 0; s < kSwdV2PantheonSegments && s < static_cast<int>(deal.size()); ++s) {
      for (int cls : deal[static_cast<std::size_t>(s)]) {
        if (cls >= 0 && cls < kSwdV2DivinityClasses) {
          (*out)[static_cast<std::size_t>(s)][static_cast<std::size_t>(cls)] += inv;
        }
      }
    }
  }
  return true;
}

void SevenWondersDuelV2BeliefTracker::randomize_unseen(
    IGameState& state, int observer, std::mt19937_64& rng) const {
  auto* st = dynamic_cast<SevenWondersDuelState*>(&state);
  if (!st || observer < 0 || observer >= kPlayers) return;
  if (st->is_terminal()) return;

  std::vector<int> pub;
  st->pack_public(pub);

  const V2HiddenPools hp = analyze_v2_hidden_pools(*st, observer);
  const bool use_samples = samples_ && !samples_->empty() &&
                           samples_observer_ == observer &&
                           samples_state_ == state.state_hash_for_perspective(observer) &&
                           hp.total_hidden_targets > 0;

  const auto base_data = st->synced_core().Data();
  const int opp = 1 - observer;

  for (int attempt = 0; attempt < 64; ++attempt) {
    DuelStateData data = base_data;
    for (auto& pl : data.materials) {
      if (pl.known_to != kKnownToBoth && pl.zone != Zone::kExcluded) {
        pl = MaterialPlacement{};
      }
    }

    bool filled_with_sample = false;
    if (use_samples) {
      std::uniform_int_distribution<std::size_t> pick(0, samples_->size() - 1);
      const auto& deal = (*samples_)[pick(rng)];
      if (static_cast<int>(deal.size()) == kSwdV2BeliefSegments) {
        bool ok = true;
        std::array<bool, sevenwondersduel::kMaterialCount> used_mat{};
        std::vector<bool> remove_anon(st->cached_anon_slots.size(), false);
        std::vector<std::pair<MaterialIndex, std::uint8_t>> restore_known;
        restore_known.reserve(static_cast<std::size_t>(hp.total_hidden_targets));

        // Segments 0..5: hidden Pantheon slots 0..5
        for (int s = 0; s < kSwdV2PantheonSegments && ok; ++s) {
          const auto& seg_vec = deal[static_cast<std::size_t>(s)];
          if (static_cast<int>(seg_vec.size()) != hp.sizes[static_cast<std::size_t>(s)]) {
            ok = false;
            break;
          }
          if (seg_vec.empty()) continue;
          const int di = seg_vec[0];
          const int anon_i = hp.pantheon_anon_idx[static_cast<std::size_t>(s)];
          if (di < 0 || di >= kSwdV2DivinityClasses ||
              !hp.pool[static_cast<std::size_t>(di)] ||
              kDivinities[static_cast<std::size_t>(di)].type != hp.pantheon_subtype[static_cast<std::size_t>(s)] ||
              anon_i < 0 || anon_i >= static_cast<int>(st->cached_anon_slots.size())) {
            ok = false;
            break;
          }
          const MaterialIndex m = static_cast<MaterialIndex>(kDivinityOffset + di);
          if (used_mat[m] || base_data.materials[m].known_to == kKnownToBoth) {
            ok = false;
            break;
          }
          const auto& slot = st->cached_anon_slots[static_cast<std::size_t>(anon_i)];
          used_mat[m] = true;
          remove_anon[static_cast<std::size_t>(anon_i)] = true;
          data.materials[m] = {static_cast<Zone>(slot.zone), slot.position, slot.owner,
                               kKnownToBoth, static_cast<MaterialFlags>(slot.public_flags)};
          restore_known.emplace_back(m, slot.known_to);
        }

        // Segment 6: opponent hidden active Conspiracies
        if (ok) {
          std::vector<int> chosen_consp = deal[kSwdV2PantheonSegments];
          if (static_cast<int>(chosen_consp.size()) != hp.opp_hidden_consp_count) {
            ok = false;
          } else if (!chosen_consp.empty()) {
            std::shuffle(chosen_consp.begin(), chosen_consp.end(), rng);
            for (std::size_t i = 0; i < chosen_consp.size(); ++i) {
              const int cls = chosen_consp[i];
              const int ci = cls - kSwdV2DivinityClasses;
              const int anon_i = hp.opp_consp_anon_indices[i];
              if (ci < 0 || ci >= kSwdV2ConspiracyClasses ||
                  !hp.pool[static_cast<std::size_t>(cls)] ||
                  anon_i < 0 || anon_i >= static_cast<int>(st->cached_anon_slots.size())) {
                ok = false;
                break;
              }
              const MaterialIndex m = static_cast<MaterialIndex>(kConspOffset + ci);
              if (used_mat[m] || base_data.materials[m].known_to == kKnownToBoth) {
                ok = false;
                break;
              }
              const auto& slot = st->cached_anon_slots[static_cast<std::size_t>(anon_i)];
              used_mat[m] = true;
              remove_anon[static_cast<std::size_t>(anon_i)] = true;
              data.materials[m] = {static_cast<Zone>(slot.zone), slot.position, slot.owner,
                                   kKnownToBoth, static_cast<MaterialFlags>(slot.public_flags)};
              restore_known.emplace_back(m, slot.known_to);
            }
          }
        }

        if (ok) {
          std::vector<AnonSlot> rem_anon;
          rem_anon.reserve(st->cached_anon_slots.size() - restore_known.size());
          for (std::size_t si = 0; si < st->cached_anon_slots.size(); ++si) {
            if (!remove_anon[si]) rem_anon.push_back(st->cached_anon_slots[si]);
          }
          SevenWondersDuelState::fill_unseen_materials(
              data, rem_anon, observer, st->private_mat, &rng);
          for (const auto& [m, kt] : restore_known) {
            data.materials[m].known_to = kt;
          }
          filled_with_sample = true;
        }
      }
    }

    if (!filled_with_sample) {
      data = base_data;
      for (auto& pl : data.materials) {
        if (pl.known_to != kKnownToBoth && pl.zone != Zone::kExcluded) {
          pl = MaterialPlacement{};
        }
      }
      SevenWondersDuelState::fill_unseen_materials(
          data, st->cached_anon_slots, observer, st->private_mat, &rng);
    }

    DuelState candidate(std::move(data), /*validate=*/false);
    if (prefix_consistent(candidate, st->prefix)) {
      st->core = std::move(candidate);
      const auto& nd = st->core.Data();
      st->private_mat[static_cast<std::size_t>(opp)].fill(kNoPrivateSlot);
      for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
        const auto& pl = nd.materials[m];
        if (pl.known_to != kKnownToBoth && (pl.known_to & KnownToPlayer(opp)) != 0) {
          st->private_mat[static_cast<std::size_t>(opp)][m] = pack_private_placement(pl);
        }
      }
      st->core_stale_ = false;
      st->public_dirty_ = true;
      return;
    }
  }
}

void SevenWondersDuelV2BeliefLabelExtractor::extract(
    const IGameState& truth_state, int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining,
    std::vector<int>* out_alive) const {
  const auto& st = checked_cast<SevenWondersDuelState>(truth_state);
  const DuelStateData& d = st.synced_core().Data();
  const int opp = 1 - observer;
  const std::uint8_t obs_bit = KnownToPlayer(observer);

  out_hand_counts->assign(
      static_cast<std::size_t>(kSwdV2BeliefSegments),
      std::vector<int>(static_cast<std::size_t>(kSwdV2BeliefClasses), 0));
  out_remaining->assign(static_cast<std::size_t>(kSwdV2BeliefClasses), 0);
  int total_hidden = 0;

  if (d.has_pantheon()) {
    for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
      const auto& pl = d.materials[kDivinityOffset + di];
      if (pl.zone == Zone::kExcluded) continue;
      const int dt = kDivinities[static_cast<std::size_t>(di)].type;
      if (dt < 1 || dt > 5) continue;
      if ((pl.known_to & obs_bit) != 0) continue;
      (*out_remaining)[static_cast<std::size_t>(di)] = 1;
      if (pl.zone == Zone::kPantheon && pl.position >= 1 && pl.position <= 6) {
        (*out_hand_counts)[static_cast<std::size_t>(pl.position - 1)][static_cast<std::size_t>(di)] = 1;
        ++total_hidden;
      }
    }
  }

  if (d.has_agora()) {
    for (int ci = 0; ci < kSwdV2ConspiracyClasses; ++ci) {
      const auto& pl = d.materials[kConspOffset + ci];
      if (pl.zone == Zone::kExcluded) continue;
      if ((pl.known_to & obs_bit) != 0) continue;
      const std::size_t cls = static_cast<std::size_t>(kSwdV2DivinityClasses + ci);
      (*out_remaining)[cls] = 1;
      if (pl.zone == Zone::kPlayerArea && pl.owner == opp &&
          (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
        (*out_hand_counts)[kSwdV2PantheonSegments][cls] = 1;
        ++total_hidden;
      }
    }
  }

  out_alive->assign(1, total_hidden > 0 ? 1 : 0);
}

void SevenWondersDuelV2BeliefFeatureExtractor::extract(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  if (!out || perspective_player < 0 || perspective_player >= kPlayers) {
    throw std::invalid_argument("SevenWondersDuelV2BeliefFeatureExtractor: invalid args");
  }
  out->assign(static_cast<std::size_t>(kFeatureDim), 0.0f);
  auto tok_ptr = [&](int idx) -> float* {
    return out->data() + static_cast<std::size_t>(idx) * kTokenDim;
  };

  const auto& st = checked_cast<SevenWondersDuelState>(masked_state);
  const DuelStateData& d = st.synced_core().Data();
  const int me = perspective_player;
  const int opp = 1 - me;
  const std::uint8_t obs_bit = KnownToPlayer(me);
  const bool has_pantheon = d.has_pantheon();
  const bool has_agora = d.has_agora();
  const auto* bt = dynamic_cast<const SevenWondersDuelV2BeliefTracker*>(tracker);

  const V2HiddenPools hp = analyze_v2_hidden_pools(st, me);

  // Public & observer-visible aggregate scan (strictly invariant under unseen randomization).
  int opp_unprep = 0, opp_prep = 0, me_unprep = 0, me_prep = 0;
  int consp_deck_size = 0, max_consp_deck_pos = 1;
  int treason_box_cnt = 0, boxed_progress_cnt = 0, facedown_decrees = 0;
  std::array<int, 6> div_deck_rem{};
  std::array<int, 6> chamber_facedown_decree{};
  for (const auto& s : st.cached_anon_slots) {
    if (s.kind == static_cast<std::uint8_t>(MaterialKind::kConspiracy)) {
      if (s.zone == static_cast<std::uint8_t>(Zone::kDeck)) {
        ++consp_deck_size;
        max_consp_deck_pos = std::max(max_consp_deck_pos, static_cast<int>(s.position));
      } else if (s.zone == static_cast<std::uint8_t>(Zone::kPlayerArea) && s.owner == opp &&
                 (s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kTriggered)) == 0) {
        ((s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kPrepared)) != 0) ? ++opp_prep : ++opp_unprep;
      }
    } else if (s.kind == static_cast<std::uint8_t>(MaterialKind::kBuilding)) {
      if (s.zone == static_cast<std::uint8_t>(Zone::kBox) && s.subtype >= 1 && s.subtype <= 3) {
        ++treason_box_cnt;
      }
    } else if (s.kind == static_cast<std::uint8_t>(MaterialKind::kProgress)) {
      if (s.zone == static_cast<std::uint8_t>(Zone::kBox)) ++boxed_progress_cnt;
    } else if (s.kind == static_cast<std::uint8_t>(MaterialKind::kDecree)) {
      if (s.zone == static_cast<std::uint8_t>(Zone::kSenate)) {
        ++facedown_decrees;
        const int ch = (s.position / 10) - 1;
        if (ch >= 0 && ch < 6) chamber_facedown_decree[static_cast<std::size_t>(ch)] = 1;
      }
    } else if (s.kind == static_cast<std::uint8_t>(MaterialKind::kDivinity)) {
      if (s.zone == static_cast<std::uint8_t>(Zone::kDeck) && s.subtype >= 1 && s.subtype <= 5) {
        ++div_deck_rem[static_cast<std::size_t>(s.subtype)];
      }
    }
  }

  int board_cards_left = 0, top_row_cnt = 0, discarded_buildings = 0;
  int board_progress = 0, faceup_decrees = 0;
  bool has_row1_non_senator = false;
  std::array<int, 6> chamber_faceup_decree{};
  std::array<int, 2> built_wonders{}, unbuilt_wonders{}, progress_cnt{}, myth_cnt{}, off_disc{};
  std::array<std::array<bool, 8>, 2> sci_syms{};

  for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    const auto& pl = d.materials[m];
    if (pl.zone == Zone::kExcluded) continue;
    const auto ref = ToMaterialRef(m);
    if (!ref) continue;
    const bool vis = (pl.known_to & obs_bit) != 0;

    if (ref->kind == MaterialKind::kBuilding) {
      if (pl.zone == Zone::kBoard) {
        ++board_cards_left;
        if (auto dp = DecodeDraftPosition(pl.position, has_agora)) {
          if (dp->row == 1) {
            ++top_row_cnt;
            if (vis && kBuildings[ref->id - 1].type != BuildingType::kSenator) {
              has_row1_non_senator = true;
            }
          }
        }
      } else if (pl.zone == Zone::kDiscard) {
        ++discarded_buildings;
      } else if (pl.known_to == kKnownToBoth && pl.zone == Zone::kBox &&
                 kBuildings[ref->id - 1].age >= 1 && kBuildings[ref->id - 1].age <= 3) {
        ++treason_box_cnt;
      } else if (vis && pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        const int sym = kBuildings[ref->id - 1].item.scientific_symbol;
        if (sym >= 1 && sym <= 7) sci_syms[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(sym)] = true;
      }
    } else if (ref->kind == MaterialKind::kWonder && vis && pl.zone == Zone::kPlayerArea &&
               (pl.owner == 0 || pl.owner == 1)) {
      const bool built = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
      if (built) ++built_wonders[static_cast<std::size_t>(pl.owner)];
      else ++unbuilt_wonders[static_cast<std::size_t>(pl.owner)];
    } else if (ref->kind == MaterialKind::kProgress) {
      if (pl.zone == Zone::kBoard) ++board_progress;
      else if (pl.known_to == kKnownToBoth && pl.zone == Zone::kBox) ++boxed_progress_cnt;
      else if (vis && pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        ++progress_cnt[static_cast<std::size_t>(pl.owner)];
        const int sym = kProgressTokens[ref->id - 1].scientific_symbol;
        if (sym >= 1 && sym <= 7) sci_syms[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(sym)] = true;
      }
    } else if (ref->kind == MaterialKind::kDecree && pl.zone == Zone::kSenate && pl.known_to == kKnownToBoth) {
      ++faceup_decrees;
      const int ch = (pl.position / 10) - 1;
      if (ch >= 0 && ch < 6) chamber_faceup_decree[static_cast<std::size_t>(ch)] = 1;
    } else if (ref->kind == MaterialKind::kMythology && vis && pl.zone == Zone::kPlayerArea &&
               (pl.owner == 0 || pl.owner == 1)) {
      ++myth_cnt[static_cast<std::size_t>(pl.owner)];
    } else if (ref->kind == MaterialKind::kOffering && vis && pl.zone == Zone::kPlayerArea &&
               (pl.owner == 0 || pl.owner == 1)) {
      off_disc[static_cast<std::size_t>(pl.owner)] += kOfferingTokens[ref->id - 1].discount;
    } else if (ref->kind == MaterialKind::kDivinity) {
      if (pl.known_to == kKnownToBoth && pl.zone == Zone::kDeck && ref->id <= 15) {
        const int dt = kDivinities[ref->id - 1].type;
        if (dt >= 1 && dt <= 5) ++div_deck_rem[static_cast<std::size_t>(dt)];
      } else if (vis && pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        const int sym = kDivinities[ref->id - 1].item.scientific_symbol;
        if (sym >= 1 && sym <= 7) sci_syms[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(sym)] = true;
      }
    } else if (ref->kind == MaterialKind::kConspiracy) {
      if (pl.known_to == kKnownToBoth && pl.zone == Zone::kDeck) {
        ++consp_deck_size;
        max_consp_deck_pos = std::max(max_consp_deck_pos, static_cast<int>(pl.position));
      }
      if (vis && pl.zone == Zone::kPlayerArea && pl.owner == me &&
          (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
        ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0) ? ++me_prep : ++me_unprep;
      }
    }
  }

  const int built_wonders_total = built_wonders[0] + built_wonders[1];
  const int avail_draft_cnt = (d.tracks.age >= 1 && d.tracks.age <= 3)
                                  ? static_cast<int>(rules::AvailableDraftBuildings(d, d.tracks.age).size())
                                  : 0;
  std::array<std::array<int, 8>, 2> bld_cnt{};
  constexpr std::array<BuildingType, 8> kAllBTypes{
      BuildingType::kBrown, BuildingType::kGrey, BuildingType::kBlue, BuildingType::kGreen,
      BuildingType::kYellow, BuildingType::kRed, BuildingType::kPurple, BuildingType::kSenator};
  for (int p = 0; p < 2; ++p) {
    for (std::size_t ti = 0; ti < kAllBTypes.size(); ++ti) {
      bld_cnt[static_cast<std::size_t>(p)][ti] = rules::BuiltBuildingCount(d, p, kAllBTypes[ti]);
    }
  }
  const int me_u = me, opp_u = opp;
  const bool opp_has_blue_or_green_swap =
      (bld_cnt[me_u][2] > 0 && bld_cnt[opp_u][2] > 0) || (bld_cnt[me_u][3] > 0 && bld_cnt[opp_u][3] > 0);

  std::array<int, 6> unseen_div_by_type{};
  std::array<int, 6> hidden_slot_by_type{};
  std::array<bool, 6> opp_placed_hidden_type{};
  std::array<int, 6> min_opp_cost_for_type{{99, 99, 99, 99, 99, 99}};
  std::array<int, 6> max_me_cost_for_type{{0, 0, 0, 0, 0, 0}};
  for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
    if (hp.pool[static_cast<std::size_t>(di)] != 0) {
      const int dt = kDivinities[static_cast<std::size_t>(di)].type;
      if (dt >= 1 && dt <= 5) ++unseen_div_by_type[static_cast<std::size_t>(dt)];
    }
  }
  for (int s = 0; s < kSwdV2PantheonSegments; ++s) {
    if (hp.sizes[static_cast<std::size_t>(s)] > 0) {
      const int dt = hp.pantheon_subtype[static_cast<std::size_t>(s)];
      if (dt >= 1 && dt <= 5) {
        const auto dtu = static_cast<std::size_t>(dt);
        ++hidden_slot_by_type[dtu];
        if (bt && bt->pantheon_placer()[static_cast<std::size_t>(s)] == opp + 1) {
          opp_placed_hidden_type[dtu] = true;
        }
        min_opp_cost_for_type[dtu] =
            std::min(min_opp_cost_for_type[dtu], pantheon_base_cost(d, s + 1, opp));
        max_me_cost_for_type[dtu] =
            std::max(max_me_cost_for_type[dtu], pantheon_base_cost(d, s + 1, me));
      }
    }
  }
  int unseen_consp_sz = 0;
  for (int ci = 0; ci < kSwdV2ConspiracyClasses; ++ci) {
    unseen_consp_sz += hp.pool[static_cast<std::size_t>(kSwdV2DivinityClasses + ci)];
  }

  auto eval_div_payoff = [&](int did, int actor_p) -> std::pair<bool, float> {
    const int tgt_p = 1 - actor_p;
    const auto au = static_cast<std::size_t>(actor_p), tu = static_cast<std::size_t>(tgt_p);
    switch (did) {
      case 1: return {boxed_progress_cnt > 0 || board_progress > 0, 7.5f};  // Enki
      case 2: return {true, sci_syms[au][2] ? 10.0f : 6.5f};                // Ishtar (Law #2)
      case 3: return {bld_cnt[tu][3] > 0, bld_cnt[tu][3] > 0 ? 8.0f : 1.0f}; // Nisaba
      case 4: return {true, 7.0f};                                          // Astarte (7 coins/VP)
      case 5: return {(bld_cnt[tu][0] + bld_cnt[tu][1]) > 0,
                      (bld_cnt[tu][0] + bld_cnt[tu][1]) > 0 ? 7.5f : 1.0f}; // Baal
      case 6: return {true, 6.0f};                                          // Ma'at/Phoenician 12 coins
      case 7: return {true, 9.0f};                                          // 9 VP
      case 8: return {discarded_buildings > 0, discarded_buildings > 0 ? 8.0f : 1.5f};
      case 9: return {avail_draft_cnt > 0, avail_draft_cnt > 0 ? 6.0f : 1.5f};
      case 10: return {built_wonders[tu] > 0 || built_wonders[au] > 0,
                       built_wonders[tu] > 0 ? 8.5f : 3.0f};
      case 11: return {discarded_buildings > 0 && unbuilt_wonders[au] > 0 && built_wonders_total < 7,
                       (discarded_buildings > 0 && unbuilt_wonders[au] > 0 && built_wonders_total < 7) ? 9.5f : 1.5f};
      case 12: return {unbuilt_wonders[tu] > 0 && built_wonders_total < 7,
                       (unbuilt_wonders[tu] > 0 && built_wonders_total < 7) ? 9.0f : 1.0f};
      case 13: return {true, 7.0f};                                         // Mars (2 shields)
      case 14: return {true, 6.5f};                                         // Minerva
      case 15: return {true, 6.0f};                                         // Neptune
      default: return {true, 5.0f};
    }
  };

  // [0..14] 15 Divinity card tokens (Divinities 1..15)
  for (int di = 0; di < kSwdV2DivinityClasses; ++di) {
    float* tok = tok_ptr(di);
    const int did = di + 1;
    const auto& dd = kDivinities[static_cast<std::size_t>(di)];
    const int dt = dd.type;
    const auto& pl = d.materials[kDivinityOffset + di];
    const bool vis = has_pantheon && pl.zone != Zone::kExcluded && ((pl.known_to & obs_bit) != 0);
    const bool unseen = hp.pool[static_cast<std::size_t>(di)] != 0;
    const int match_slots = (dt >= 1 && dt <= 5) ? hidden_slot_by_type[static_cast<std::size_t>(dt)] : 0;
    const int type_pool = (dt >= 1 && dt <= 5) ? unseen_div_by_type[static_cast<std::size_t>(dt)] : 0;

    tok[0] = 1.0f;
    tok[2] = static_cast<float>(did) / 15.0f;
    tok[3] = unseen ? 1.0f : 0.0f;
    tok[4] = (unseen && match_slots > 0) ? 1.0f : 0.0f;
    tok[5] = (vis && ((pl.zone == Zone::kPlayerArea && pl.owner == me) ||
                      (pl.zone == Zone::kPantheon && pl.known_to != kKnownToBoth)))
                 ? 1.0f
                 : 0.0f;
    tok[6] = (vis && ((pl.zone == Zone::kPlayerArea && pl.known_to == kKnownToBoth) ||
                      pl.zone == Zone::kDiscard))
                 ? 1.0f
                 : 0.0f;
    tok[7] = (vis && pl.zone == Zone::kPantheon && pl.position >= 1 && pl.position <= 6)
                 ? (static_cast<float>(pl.position) / 6.0f)
                 : 0.0f;
    if (dt >= 1 && dt <= 5) tok[8 + (dt - 1)] = 1.0f;
    tok[13 + (di % 3)] = 1.0f;
    tok[16] = static_cast<float>(dd.item.victory_points) / 10.0f;
    tok[17] = static_cast<float>(did == 4 ? 7 : dd.item.coins) / 12.0f;
    tok[18] = static_cast<float>(dd.item.military) / 3.0f;
    tok[19] = (did >= 1 && did <= 3) ? 1.0f : 0.0f;
    tok[20] = (did >= 10 && did <= 12) ? 1.0f : 0.0f;
    tok[21] = (did == 5 || did == 8 || did == 9) ? 1.0f : 0.0f;
    tok[22] = static_cast<float>(match_slots) / 2.0f;
    tok[23] = static_cast<float>(type_pool) / 3.0f;

    const auto [opp_ok, opp_val] = eval_div_payoff(did, opp);
    const auto [me_ok, me_val] = eval_div_payoff(did, me);
    tok[24] = opp_ok ? 1.0f : 0.0f;
    tok[25] = me_ok ? 1.0f : 0.0f;
    tok[26] = clamp01(opp_val / 12.0f);
    tok[27] = clamp01(me_val / 12.0f);
    if (dt >= 1 && dt <= 5 && match_slots > 0) {
      const auto dtu = static_cast<std::size_t>(dt);
      tok[28] = opp_placed_hidden_type[dtu] ? 1.0f : 0.0f;
      tok[29] = (min_opp_cost_for_type[dtu] <= 8) ? (static_cast<float>(min_opp_cost_for_type[dtu]) / 8.0f) : 0.0f;
      tok[30] = static_cast<float>(max_me_cost_for_type[dtu]) / 8.0f;
      tok[31] = (unseen && type_pool > 0)
                    ? clamp01(static_cast<float>(match_slots) / static_cast<float>(type_pool))
                    : 0.0f;
    }
  }

  auto eval_consp_payoff = [&](int cid, int actor_p) -> std::pair<bool, float> {
    const int tgt_p = 1 - actor_p;
    const auto au = static_cast<std::size_t>(actor_p), tu = static_cast<std::size_t>(tgt_p);
    switch (cid) {
      case 1: {
        const bool ok = (built_wonders_total < 7) && (unbuilt_wonders[tu] > 0);
        return {ok, ok ? 9.5f : 1.0f};
      }
      case 2: {
        const int steal = (d.players[tu].coins + 1) / 2;
        return {steal > 0, std::min(12.0f, 1.5f + static_cast<float>(2 * steal) / 2.5f)};
      }
      case 3: return {bld_cnt[tu][2] > 0, bld_cnt[tu][2] > 0 ? 7.5f : 1.5f};
      case 4: return {bld_cnt[tu][4] > 0, bld_cnt[tu][4] > 0 ? 6.5f : 1.5f};
      case 5: return {boxed_progress_cnt > 0 || progress_cnt[tu] > 0, 7.0f};
      case 6: return {true, 6.5f};
      case 7: return {has_row1_non_senator, has_row1_non_senator ? 8.5f : 1.0f};
      case 8: return {treason_box_cnt > 0, treason_box_cnt > 0 ? 8.0f : 1.0f};
      case 9: return {d.senate_reserve[au] > 0 || (12 - d.senate_reserve[tu]) > 0, 7.5f};
      case 10: return {boxed_progress_cnt > 0, boxed_progress_cnt > 0 ? 8.0f : 1.0f};
      case 11: return {avail_draft_cnt > 0, avail_draft_cnt >= 2 ? 7.0f : (avail_draft_cnt == 1 ? 4.5f : 1.5f)};
      case 12: {
        const int gain = 12 - static_cast<int>(d.senate_reserve[au]);
        const int loss = std::min<int>(d.players[tu].coins, 12 - static_cast<int>(d.senate_reserve[tu]));
        return {(gain + loss) > 0, std::min(12.0f, static_cast<float>(gain + loss) / 2.0f)};
      }
      case 13: {
        const bool ok = (bld_cnt[tu][0] + bld_cnt[tu][1]) > 0;
        return {ok, ok ? 8.0f : 1.0f};
      }
      case 14: return {opp_has_blue_or_green_swap, opp_has_blue_or_green_swap ? 7.5f : 1.5f};
      case 15: return {(faceup_decrees + facedown_decrees) >= 2, 6.5f};
      case 16: return {built_wonders[tu] > 0, built_wonders[tu] > 0 ? 10.5f : 0.5f};
      default: return {true, 5.0f};
    }
  };

  const int opp_passed = bt ? bt->passed_trigger_turns()[static_cast<std::size_t>(opp)] : 0;
  const bool opp_topdeck_tell =
      bt && (bt->topdeck_pending_owner() == opp || bt->self_topdeck_pickups()[static_cast<std::size_t>(opp)] > 0);
  const float opp_prep_ratio =
      (hp.opp_hidden_consp_count > 0)
          ? clamp01(static_cast<float>(opp_prep) / static_cast<float>(hp.opp_hidden_consp_count))
          : 0.0f;

  // [15..30] 16 Conspiracy card tokens (Conspiracies 1..16)
  for (int ci = 0; ci < kSwdV2ConspiracyClasses; ++ci) {
    const int cls = kSwdV2DivinityClasses + ci;
    float* tok = tok_ptr(cls);
    const int cid = ci + 1;
    const auto& cd = kConspiracies[static_cast<std::size_t>(ci)];
    const auto& pl = d.materials[kConspOffset + ci];
    const bool vis = has_agora && pl.zone != Zone::kExcluded && ((pl.known_to & obs_bit) != 0);
    const bool unseen = hp.pool[static_cast<std::size_t>(cls)] != 0;
    const bool trig = vis && ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) != 0);

    tok[1] = 1.0f;
    tok[2] = static_cast<float>(cid) / 16.0f;
    tok[3] = unseen ? 1.0f : 0.0f;
    tok[4] = (unseen && hp.opp_hidden_consp_count > 0) ? 1.0f : 0.0f;
    tok[5] = (vis && pl.zone == Zone::kPlayerArea && pl.owner == me && !trig) ? 1.0f : 0.0f;
    tok[6] = (vis && (trig || pl.zone == Zone::kDiscard)) ? 1.0f : 0.0f;
    tok[7] = (vis && pl.zone == Zone::kDeck)
                 ? clamp01(static_cast<float>(pl.position) / static_cast<float>(max_consp_deck_pos))
                 : 0.0f;

    tok[8] = ((cid >= 1 && cid <= 4) || cid == 9 || cid == 11 || cid == 14 || cid == 15) ? 1.0f : 0.0f;
    tok[9] = (cid == 2 || cid == 4 || cid == 12 || cid == 13) ? 1.0f : 0.0f;
    tok[10] = (cid == 1 || cid == 3 || cid == 4 || cid == 13 || cid == 14 || cid == 16) ? 1.0f : 0.0f;
    tok[11] = (cid == 5 || cid == 7 || cid == 8 || cid == 10 || cid == 11) ? 1.0f : 0.0f;
    tok[12] = (cid == 6 || cid == 9 || cid == 15) ? 1.0f : 0.0f;
    tok[13] = ((ci >> 2) & 1) ? 1.0f : 0.0f;
    tok[14] = ((ci >> 1) & 1) ? 1.0f : 0.0f;
    tok[15] = (ci & 1) ? 1.0f : 0.0f;
    tok[16] = ((ci >> 3) & 1) ? 1.0f : 0.0f;
    tok[17] = static_cast<float>(cd.victory_points) / 6.0f;
    tok[18] = static_cast<float>(cd.military) / 3.0f;
    tok[19] = (cid == 5 || cid == 10 || cid == 14) ? 1.0f : 0.0f;
    tok[20] = (cid == 1 || cid == 16) ? 1.0f : 0.0f;
    tok[21] = (cid == 7 || cid == 8 || cid == 11) ? 1.0f : 0.0f;
    tok[22] = static_cast<float>(hp.opp_hidden_consp_count) / 4.0f;
    tok[23] = static_cast<float>(unseen_consp_sz) / 16.0f;

    const auto [opp_ok, opp_val] = eval_consp_payoff(cid, opp);
    const auto [me_ok, me_val] = eval_consp_payoff(cid, me);
    const float opp_norm = clamp01(opp_val / 12.0f);
    tok[24] = opp_ok ? 1.0f : 0.0f;
    tok[25] = me_ok ? 1.0f : 0.0f;
    tok[26] = opp_norm;
    tok[27] = clamp01(me_val / 12.0f);
    if (opp_passed > 0) {
      tok[28] = !opp_ok ? 1.0f : (opp_norm >= 0.5f ? -1.0f : 0.0f);
    }
    tok[29] = opp_topdeck_tell ? opp_norm : 0.0f;
    tok[30] = opp_prep_ratio;
    tok[31] = (unseen && hp.opp_hidden_consp_count > 0 && unseen_consp_sz > 0)
                  ? clamp01(static_cast<float>(hp.opp_hidden_consp_count) / static_cast<float>(unseen_consp_sz))
                  : 0.0f;
  }

  // [31] Global 4-mode & board tempo context token
  {
    float* g = tok_ptr(31);
    const float sign_me = (me == d.tracks.game_start_player) ? 1.0f : -1.0f;
    g[0] = has_pantheon ? 1.0f : 0.0f;
    g[1] = has_agora ? 1.0f : 0.0f;
    g[2] = (!has_pantheon && !has_agora) ? 1.0f : 0.0f;
    g[3] = (has_pantheon && !has_agora) ? 1.0f : 0.0f;
    g[4] = (!has_pantheon && has_agora) ? 1.0f : 0.0f;
    g[5] = (has_pantheon && has_agora) ? 1.0f : 0.0f;
    g[6] = (d.tracks.age == 1) ? 1.0f : 0.0f;
    g[7] = (d.tracks.age == 2) ? 1.0f : 0.0f;
    g[8] = (d.tracks.age == 3) ? 1.0f : 0.0f;
    g[9] = static_cast<float>(board_cards_left) / 25.0f;
    g[10] = static_cast<float>(top_row_cnt) / 7.0f;
    g[11] = static_cast<float>(avail_draft_cnt) / 10.0f;
    g[12] = static_cast<float>(discarded_buildings) / 50.0f;
    g[13] = static_cast<float>(built_wonders_total) / 7.0f;
    g[14] = (built_wonders_total >= 7) ? 1.0f : 0.0f;
    g[15] = (sign_me * static_cast<float>(d.tracks.conflict_position)) / 9.0f;
    g[16] = static_cast<float>(std::abs(d.tracks.conflict_position)) / 9.0f;
    g[17] = d.tracks.minerva_position.has_value() ? 1.0f : 0.0f;
    g[18] = d.tracks.minerva_position.has_value()
                ? ((sign_me * static_cast<float>(*d.tracks.minerva_position)) / 9.0f)
                : 0.0f;
    for (int i = 0; i < 4; ++i) {
      g[19 + i] =
          (d.tracks.military_tokens[static_cast<std::size_t>(i)] == MilitaryTokenState::kAvailable)
              ? 1.0f
              : 0.0f;
    }
    g[23] = static_cast<float>(board_progress) / 5.0f;
    g[24] = static_cast<float>(boxed_progress_cnt) / 12.0f;
    g[25] = static_cast<float>(treason_box_cnt) / 9.0f;
    g[26] = static_cast<float>(faceup_decrees) / 6.0f;
    g[27] = static_cast<float>(facedown_decrees) / 6.0f;
    g[28] = static_cast<float>(consp_deck_size) / 16.0f;
    g[29] = static_cast<float>(hp.hidden_pantheon_count) / 6.0f;
    g[30] = static_cast<float>(hp.opp_hidden_consp_count) / 5.0f;
    g[31] = (me == d.tracks.game_start_player) ? 1.0f : 0.0f;
  }

  // [32..33] 2 Player summary tokens (32 = me, 33 = opp)
  const MaterialIndex curia_m = mat_idx(MaterialKind::kWonder, 13);
  const MaterialIndex org_crime_m = mat_idx(MaterialKind::kProgress, 12);
  for (int idx = 0; idx < 2; ++idx) {
    const int p = (idx == 0) ? me : opp;
    const int op = 1 - p;
    const auto pu = static_cast<std::size_t>(p), opu = static_cast<std::size_t>(op);
    float* pt = tok_ptr(32 + idx);
    int chambers = 0;
    if (has_agora) {
      for (std::size_t c = 0; c < 6; ++c) {
        if (d.senate_influence[pu][c] > d.senate_influence[opu][c]) ++chambers;
      }
    }
    const int deployed = has_agora ? (12 - static_cast<int>(d.senate_reserve[pu])) : 0;
    const auto res = rules::ProducedResources(d, p);
    const auto cats = compute_live_score_categories(d, p);
    int total_vp = 0;
    for (int v : cats) total_vp += v;

    pt[0] = (p == me) ? 1.0f : 0.0f;
    pt[1] = static_cast<float>(d.players[pu].coins) / 25.0f;
    pt[2] = static_cast<float>(d.players[pu].astarte_coins) / 7.0f;
    pt[3] = static_cast<float>(off_disc[pu]) / 9.0f;
    pt[4] = static_cast<float>(myth_cnt[pu]) / 5.0f;
    pt[5] = has_agora ? (static_cast<float>(d.senate_reserve[pu]) / 12.0f) : 0.0f;
    pt[6] = static_cast<float>(chambers) / 6.0f;
    pt[7] = static_cast<float>(deployed) / 12.0f;
    pt[8] = static_cast<float>(built_wonders[pu]) / 6.0f;
    pt[9] = static_cast<float>(unbuilt_wonders[pu]) / 6.0f;
    pt[10] = static_cast<float>(rules::DistinctScientificSymbols(d, p)) / 6.0f;
    pt[11] = static_cast<float>(progress_cnt[pu]) / 6.0f;
    pt[12] = (has_agora && is_owned_by(d, curia_m, p) && !is_constructed_wonder(d, curia_m, p)) ? 1.0f : 0.0f;
    pt[13] = (has_agora && is_constructed_wonder(d, curia_m, p)) ? 1.0f : 0.0f;
    pt[14] = (has_agora && is_owned_by(d, org_crime_m, p)) ? 1.0f : 0.0f;
    for (int r = 0; r < 5; ++r) {
      pt[15 + r] = static_cast<float>(res[static_cast<std::size_t>(r)]) / 5.0f;
    }
    for (int b = 0; b < 6; ++b) {
      pt[20 + b] = static_cast<float>(bld_cnt[pu][static_cast<std::size_t>(b)]) / 8.0f;
    }
    pt[26] = static_cast<float>(bld_cnt[pu][6] + bld_cnt[pu][7]) / 8.0f;
    pt[27] = static_cast<float>(total_vp) / 80.0f;
    pt[28] = static_cast<float>(cats[0] + cats[1] + cats[6]) / 40.0f;
    pt[29] = static_cast<float>(cats[2] + cats[3] + cats[4] + cats[5]) / 45.0f;
    pt[30] = static_cast<float>(cats[7] + cats[8] + cats[9]) / 30.0f;
    pt[31] = static_cast<float>(p == me ? (me_unprep + me_prep) : (opp_unprep + opp_prep)) / 5.0f;
  }

  // [34..39] 6 Pantheon slot (+ paired Senate chamber) tokens
  int opp_cheap_placements = 0, opp_denial_placements = 0;
  const int cur_step = bt ? bt->public_event_count() : 0;
  for (int s = 0; s < 6; ++s) {
    float* st_tok = tok_ptr(34 + s);
    const int space = s + 1;
    if (has_pantheon) {
      bool occupied = false, is_gate = false, is_faceup = false, known_to_me = false;
      int subtype = 0, known_div_id = -1;
      for (int di = 0; di < 16; ++di) {
        const auto& pl = d.materials[kDivinityOffset + di];
        if (pl.zone == Zone::kExcluded || (pl.known_to & obs_bit) == 0) continue;
        if (pl.zone == Zone::kPantheon && pl.position == space) {
          occupied = true;
          known_to_me = true;
          known_div_id = di + 1;
          is_gate = (known_div_id == 16);
          is_faceup = (pl.known_to == kKnownToBoth) &&
                      ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0);
          subtype = kDivinities[static_cast<std::size_t>(di)].type;
          break;
        }
      }
      if (!occupied && hp.pantheon_anon_idx[static_cast<std::size_t>(s)] >= 0) {
        occupied = true;
        known_to_me = false;
        subtype = hp.pantheon_subtype[static_cast<std::size_t>(s)];
      }
      const int me_base = pantheon_base_cost(d, space, me);
      const int opp_base = pantheon_base_cost(d, space, opp);
      const int me_eff = rules::PantheonActivationCost(
          d, me, me_base, is_gate, off_disc[static_cast<std::size_t>(me)]);
      const int opp_eff = rules::PantheonActivationCost(
          d, opp, opp_base, is_gate, off_disc[static_cast<std::size_t>(opp)]);
      const int placer = bt ? bt->pantheon_placer()[static_cast<std::size_t>(s)] : 0;
      const int pstep = bt ? bt->pantheon_place_step()[static_cast<std::size_t>(s)] : -1;
      if (placer == opp + 1) {
        if (opp_base <= 4) ++opp_cheap_placements;
        if (me_base >= 7) ++opp_denial_placements;
      }

      st_tok[0] = 1.0f;
      st_tok[1] = static_cast<float>(space) / 6.0f;
      st_tok[2] = occupied ? 1.0f : 0.0f;
      st_tok[3] = is_gate ? 1.0f : 0.0f;
      st_tok[4] = is_faceup ? 1.0f : 0.0f;
      st_tok[5] = known_to_me ? 1.0f : 0.0f;
      st_tok[6] = (occupied && !known_to_me && subtype >= 1 && subtype <= 5) ? 1.0f : 0.0f;
      if (subtype >= 1 && subtype <= 5) st_tok[7 + (subtype - 1)] = 1.0f;
      st_tok[12] = (placer == me + 1) ? 1.0f : 0.0f;
      st_tok[13] = (placer == opp + 1) ? 1.0f : 0.0f;
      st_tok[14] = static_cast<float>(me_base) / 8.0f;
      st_tok[15] = static_cast<float>(opp_base) / 8.0f;
      st_tok[16] = static_cast<float>(opp_base - me_base) / 6.0f;
      st_tok[17] = static_cast<float>(me_eff) / 16.0f;
      st_tok[18] = static_cast<float>(opp_eff) / 16.0f;
      st_tok[19] = (occupied && me_eff <= spendable_coins(d, me)) ? 1.0f : 0.0f;
      st_tok[20] = (occupied && opp_eff <= spendable_coins(d, opp)) ? 1.0f : 0.0f;
      st_tok[21] = (pstep >= 0) ? clamp01(static_cast<float>(cur_step - pstep) / 40.0f) : 0.0f;
      if (subtype >= 1 && subtype <= 5) {
        st_tok[22] = static_cast<float>(unseen_div_by_type[static_cast<std::size_t>(subtype)]) / 3.0f;
        st_tok[23] = static_cast<float>(div_deck_rem[static_cast<std::size_t>(subtype)]) / 3.0f;
      }
      if (known_to_me && known_div_id >= 1 && known_div_id <= 15) {
        st_tok[24 + ((known_div_id - 1) % 3)] = 1.0f;
      }
    }
    if (has_agora) {
      const auto su = static_cast<std::size_t>(s);
      const int mi = d.senate_influence[static_cast<std::size_t>(me)][su];
      const int oi = d.senate_influence[static_cast<std::size_t>(opp)][su];
      st_tok[27] = static_cast<float>(mi) / 4.0f;
      st_tok[28] = static_cast<float>(oi) / 4.0f;
      st_tok[29] = (mi > oi) ? 1.0f : (oi > mi ? -1.0f : 0.0f);
      st_tok[30] = static_cast<float>(chamber_faceup_decree[su]);
      st_tok[31] = static_cast<float>(chamber_facedown_decree[su]);
    }
  }

  // [40] Aggregate Pantheon & Agora behavioral tells summary token
  {
    float* ag = tok_ptr(40);
    ag[0] = static_cast<float>(opp_unprep) / 4.0f;
    ag[1] = static_cast<float>(opp_prep) / 4.0f;
    ag[2] = static_cast<float>(me_unprep) / 4.0f;
    ag[3] = static_cast<float>(me_prep) / 4.0f;
    ag[4] = opp_has_blue_or_green_swap ? 1.0f : 0.0f;
    ag[5] = has_row1_non_senator ? 1.0f : 0.0f;
    ag[6] = static_cast<float>(opp_cheap_placements) / 3.0f;
    ag[7] = static_cast<float>(opp_denial_placements) / 3.0f;
    if (bt) {
      const auto mu = static_cast<std::size_t>(me), ou = static_cast<std::size_t>(opp);
      ag[8] = static_cast<float>(bt->conspire_counts()[mu]) / 5.0f;
      ag[9] = static_cast<float>(bt->conspire_counts()[ou]) / 5.0f;
      ag[10] = static_cast<float>(bt->prepare_counts()[mu]) / 5.0f;
      ag[11] = static_cast<float>(bt->prepare_counts()[ou]) / 5.0f;
      ag[12] = static_cast<float>(bt->trigger_counts()[mu]) / 5.0f;
      ag[13] = static_cast<float>(bt->trigger_counts()[ou]) / 5.0f;
      ag[14] = clamp01(static_cast<float>(bt->passed_trigger_turns()[ou]) / 12.0f);
      ag[15] = (bt->passed_trigger_turns()[ou] >= 1) ? 1.0f : 0.0f;
      ag[16] = static_cast<float>(bt->remnant_top_counts()[ou]) / 4.0f;
      ag[17] = static_cast<float>(bt->remnant_bot_counts()[ou]) / 4.0f;
      ag[18] = static_cast<float>(bt->self_topdeck_pickups()[ou]) / 3.0f;
      ag[19] = (bt->topdeck_pending_owner() == opp) ? 1.0f : 0.0f;
      ag[20] = static_cast<float>(bt->private_action_counts()[ou]) / 10.0f;
      ag[21] = static_cast<float>(bt->prepare_by_age()[ou][0]) / 3.0f;
      ag[22] = static_cast<float>(bt->prepare_by_age()[ou][1]) / 3.0f;
      ag[23] = static_cast<float>(bt->prepare_by_age()[ou][2]) / 3.0f;
      const int lp = bt->last_prepare_step()[ou];
      const int lc = bt->last_conspire_step()[ou];
      ag[24] = (lp >= 0) ? clamp01(static_cast<float>(cur_step - lp) / 40.0f) : 0.0f;
      ag[25] = (lc >= 0) ? clamp01(static_cast<float>(cur_step - lc) / 40.0f) : 0.0f;
      ag[26] = static_cast<float>(bt->myth_place_counts()[mu]) / 4.0f;
      ag[27] = static_cast<float>(bt->myth_place_counts()[ou]) / 4.0f;
      ag[28] = static_cast<float>(bt->box_pick_counts()[mu]) / 3.0f;
      ag[29] = static_cast<float>(bt->box_pick_counts()[ou]) / 3.0f;
      ag[30] = clamp01(static_cast<float>(cur_step) / 120.0f);
      ag[31] = static_cast<float>(bt->private_action_counts()[mu]) / 10.0f;
    }
  }

  auto write_event_tok = [&](const SwdV2EventRecord& rec, float* et) {
    et[0] = 1.0f;
    et[1] = clamp01(static_cast<float>(cur_step - rec.step) / 50.0f);
    et[2] = clamp01(static_cast<float>(rec.step) / 120.0f);
    if (rec.kind >= 1 && rec.kind <= 12) et[3 + (rec.kind - 1)] = 1.0f;
    if (rec.slot_or_bucket >= 0 && rec.slot_or_bucket < 6) {
      et[15 + rec.slot_or_bucket] = 1.0f;
    }
    if (rec.kind == static_cast<int>(SwdV2PublicEventKind::kPlacePantheonSlot) &&
        rec.slot_or_bucket >= 0 && rec.slot_or_bucket < 6 &&
        (rec.actor == 0 || rec.actor == 1)) {
      const int space = rec.slot_or_bucket + 1;
      const int ac = (rec.actor_slot_cost > 0) ? rec.actor_slot_cost
                                               : pantheon_base_cost(d, space, rec.actor);
      const int oc = (rec.opp_slot_cost > 0) ? rec.opp_slot_cost
                                             : pantheon_base_cost(d, space, 1 - rec.actor);
      et[21] = static_cast<float>(ac) / 8.0f;
      et[22] = static_cast<float>(oc) / 8.0f;
      et[23] = static_cast<float>(oc - ac) / 6.0f;
      et[31] = (hp.sizes[static_cast<std::size_t>(rec.slot_or_bucket)] > 0) ? 1.0f : 0.0f;
    }
    if (rec.revealed_id > 0) {
      const float denom =
          (rec.kind == static_cast<int>(SwdV2PublicEventKind::kPrepareConspiracy)) ? 91.0f
                                                                                    : 16.0f;
      et[24] = clamp01(static_cast<float>(rec.revealed_id) / denom);
    }
    if (rec.kind == static_cast<int>(SwdV2PublicEventKind::kActivateDivinity) &&
        rec.revealed_id >= 1 && rec.revealed_id <= 15) {
      const int dt = kDivinities[static_cast<std::size_t>(rec.revealed_id - 1)].type;
      if (dt >= 1 && dt <= 5) et[25 + (dt - 1)] = 1.0f;
    } else if (rec.kind == static_cast<int>(SwdV2PublicEventKind::kDeckDivinityPick) &&
               rec.revealed_id >= 1 && rec.revealed_id <= 5) {
      et[25 + (rec.revealed_id - 1)] = 1.0f;
    } else if (rec.kind == static_cast<int>(SwdV2PublicEventKind::kTriggerConspiracy) &&
               rec.revealed_id >= 1 && rec.revealed_id <= 16) {
      const int ci = rec.revealed_id - 1;
      for (int b = 0; b < 4; ++b) et[25 + b] = ((ci >> b) & 1) ? 1.0f : 0.0f;
      et[29] = 1.0f;
    }
    et[30] = (rec.actor == opp) ? 1.0f : 0.0f;
  };

  if (bt) {
    // [41..51] 11 most recent opponent tactical event tokens
    const auto& opp_dq = bt->event_history(opp);
    for (int k = 0; k < 11 && k < static_cast<int>(opp_dq.size()); ++k) {
      const auto& rec = opp_dq[opp_dq.size() - 1 - static_cast<std::size_t>(k)];
      write_event_tok(rec, tok_ptr(41 + k));
    }
    // [52..55] 4 most recent observer tactical event tokens
    const auto& me_dq = bt->event_history(me);
    for (int k = 0; k < 4 && k < static_cast<int>(me_dq.size()); ++k) {
      const auto& rec = me_dq[me_dq.size() - 1 - static_cast<std::size_t>(k)];
      write_event_tok(rec, tok_ptr(52 + k));
    }
  }
}

}  // namespace board_ai::sevenwondersduel
