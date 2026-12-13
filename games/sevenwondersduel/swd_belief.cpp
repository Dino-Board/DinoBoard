#include "swd_belief.h"

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "core/swd_core_rules.h"
#include "swd_actions.h"
#include "swd_rules.h"

namespace board_ai::sevenwondersduel {

namespace {

using namespace core;
using namespace core::generated;

constexpr MaterialIndex kConspOffset =
    static_cast<MaterialIndex>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kConspiracy)]);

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
inline int military_vp(const DuelStateData& d, Player p) {
  const int c = d.tracks.conflict_position;
  if (c == 0) return 0;
  const Player ben = c > 0 ? d.tracks.game_start_player : 1 - d.tracks.game_start_player;
  if (p != ben) return 0;
  const int dist = std::abs(c);
  return dist >= 6 ? 10 : dist >= 3 ? 5 : 2;
}

// Live 10-category unrealized score breakdown (works during non-terminal turns, unlike
// rules::ScoreCategories which returns zeros for Guild/Coin/Military/Senate before terminal).
std::array<int, 10> compute_live_score_categories(const DuelStateData& data, Player player) {
  std::array<int, 10> scores{};
  constexpr std::size_t kBTCount = static_cast<std::size_t>(BuildingType::kSenator) + 1;
  std::array<int, 2> wonder_counts{};
  std::array<std::array<int, kBTCount>, 2> building_counts{};
  int grand_temple_count = 0;

  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kWonders.size()); ++id) {
    const MaterialIndex m = mat_idx(MaterialKind::kWonder, id);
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
    if (!is_owned_by(data, m, player)) continue;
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
  scores[3] += grand_temple_count >= 3 ? 21 : grand_temple_count == 2 ? 12 : grand_temple_count == 1 ? 5 : 0;

  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kDivinities.size()); ++id) {
    if (is_owned_by(data, mat_idx(MaterialKind::kDivinity, id), player)) {
      scores[4] += kDivinities[static_cast<std::size_t>(id - 1)].item.victory_points;
    }
  }
  scores[4] += data.players[static_cast<std::size_t>(player)].astarte_coins;

  int progress_count = 0;
  for (std::int16_t id = 1; id <= static_cast<std::int16_t>(kProgressTokens.size()); ++id) {
    if (is_owned_by(data, mat_idx(MaterialKind::kProgress, id), player)) {
      ++progress_count;
      scores[6] += kProgressTokens[static_cast<std::size_t>(id - 1)].victory_points;
    }
  }
  if (is_owned_by(data, mat_idx(MaterialKind::kProgress, 6), player)) {
    scores[6] += 3 * progress_count;
  }
  if (is_owned_by(data, mat_idx(MaterialKind::kProgress, 13), player)) {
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
  constexpr std::array<int, 6> chamber_points{{1, 2, 3, 3, 2, 1}};
  for (std::size_t c = 0; c < 6; ++c) {
    if (data.senate_influence[static_cast<std::size_t>(player)][c] >
        data.senate_influence[static_cast<std::size_t>(1 - player)][c]) {
      scores[9] += chamber_points[c];
    }
  }
  return scores;
}

struct ConspPool {
  std::array<int, kNumConspiracies> pool{};
  int opp_hidden_count = 0;
  std::vector<int> opp_hidden_slot_indices;
};

// Inspect ONLY observer-visible state (safe on truth or masked state) to compute unseen conspiracy pool.
ConspPool analyze_conspiracy_pool(const SevenWondersDuelState& st, int observer) {
  ConspPool out;
  const int opp = 1 - observer;
  const DuelStateData& d = st.synced_core().Data();
  const std::uint8_t obs_bit = KnownToPlayer(observer);

  for (int c = 0; c < kNumConspiracies; ++c) {
    const MaterialIndex m = static_cast<MaterialIndex>(kConspOffset + c);
    const auto& pl = d.materials[m];
    if ((pl.known_to & obs_bit) == 0) {
      out.pool[static_cast<std::size_t>(c)] = 1;
    }
  }

  std::vector<int> pub;
  st.pack_public(pub);
  for (std::size_t si = 0; si < st.cached_anon_slots.size(); ++si) {
    const auto& s = st.cached_anon_slots[si];
    if (s.kind == static_cast<std::uint8_t>(MaterialKind::kConspiracy) &&
        s.zone == static_cast<std::uint8_t>(Zone::kPlayerArea) &&
        s.owner == opp &&
        (s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kTriggered)) == 0) {
      out.opp_hidden_slot_indices.push_back(static_cast<int>(si));
    }
  }
  out.opp_hidden_count = static_cast<int>(out.opp_hidden_slot_indices.size());
  return out;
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

}  // namespace

AnyMap SevenWondersDuelBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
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

void SevenWondersDuelBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  public_event_count_ = 0;
  conspire_counts_.fill(0);
  prepare_counts_.fill(0);
  myth_place_counts_.fill(0);
  private_action_counts_.fill(0);
  trigger_counts_.fill(0);
  remnant_top_counts_.fill(0);
  remnant_bot_counts_.fill(0);
  self_topdeck_pickups_.fill(0);
  passed_trigger_turns_.fill(0);
  active_prepared_est_.fill(0);
  just_prepared_.fill(0);
  for (auto& a : prepare_by_age_) a.fill(0);
  last_prepare_step_ = {-1, -1};
  last_conspire_step_ = {-1, -1};
  last_top_deck_step_ = {-1, -1};
  topdeck_pending_owner_ = -1;
  curia_draft_seen_ = false;
  prev_was_wonder_sac_ = false;
  pantheon_placer_.fill(0);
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
  load2("passed_trigger_turns", passed_trigger_turns_);
  load2("active_prepared_est", active_prepared_est_);
  load2("just_prepared", just_prepared_);
  load2("last_prepare_step", last_prepare_step_);
  load2("last_conspire_step", last_conspire_step_);
  load2("last_top_deck_step", last_top_deck_step_);
  load_int("topdeck_pending_owner", topdeck_pending_owner_);
  int tmp_flag = 0;
  load_int("curia_draft_seen", tmp_flag);
  curia_draft_seen_ = (tmp_flag != 0);
  tmp_flag = 0;
  load_int("prev_was_wonder_sac", tmp_flag);
  prev_was_wonder_sac_ = (tmp_flag != 0);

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

void SevenWondersDuelBeliefTracker::observe_public_event(int actor, ActionId action,
                                                         const std::vector<PublicEvent>& /*events*/) {
  ++public_event_count_;
  if (actor >= 0 && actor < kPlayers) {
    const auto p = static_cast<std::size_t>(actor);
    const auto opp_p = static_cast<std::size_t>(1 - actor);
    constexpr int kBldOff = static_cast<int>(kMaterialOffsets[static_cast<std::size_t>(MaterialKind::kBuilding)]);
    constexpr ActionId kCuriaJuliaAtom = atom::kEntityBase + 12;  // Wonder #13 Curia Julia

    // Once opponent takes an action, any newly-prepared conspiracy of opp_p is eligible on opp_p's next turn.
    just_prepared_[opp_p] = 0;

    const bool is_wonder_sac =
        (action >= atom::kWonderMatBase && action < atom::kWonderMatBase + atom::kBuildingCount);
    const bool is_consp_sac =
        (action >= atom::kConspMatBase && action < atom::kConspMatBase + atom::kBuildingCount);
    const bool is_discard =
        (action >= atom::kDiscardBase && action < atom::kDiscardBase + atom::kBuildingCount);
    const bool is_building_pick =
        (!prev_was_wonder_sac_ &&
         action >= atom::kEntityBase + kBldOff &&
         action < atom::kEntityBase + kBldOff + atom::kBuildingCount);

    // Track BGA #1 negative tell: actor had an eligible prepared conspiracy and committed a main turn action without triggering it!
    if ((is_discard || is_wonder_sac || is_consp_sac || is_building_pick) &&
        active_prepared_est_[p] > 0 && just_prepared_[p] == 0) {
      ++passed_trigger_turns_[p];
      just_prepared_[p] = 1;  // Count at most once until opponent acts
    }

    const bool is_curia_draft = (!curia_draft_seen_ && !prev_was_wonder_sac_ && action == kCuriaJuliaAtom);
    if (is_curia_draft) {
      curia_draft_seen_ = true;
    }

    if (action == atom::kConspire || is_curia_draft) {
      ++conspire_counts_[p];
      last_conspire_step_[p] = public_event_count_;
      if (topdeck_pending_owner_ == actor) {
        ++self_topdeck_pickups_[p];
      }
      topdeck_pending_owner_ = -1;
    } else if (is_consp_sac) {
      ++prepare_counts_[p];
      last_prepare_step_[p] = public_event_count_;
      ++active_prepared_est_[p];
      just_prepared_[p] = 1;
      const int b_idx = action - atom::kConspMatBase;
      const int card_age = kBuildings[static_cast<std::size_t>(b_idx)].age;
      // Map physical card-back age to bucket 0 (Age I), 1 (Age II), 2 (Age III / Guild / GrandTemple / Senator)
      const int bucket = (card_age == 1) ? 0 : (card_age == 2 ? 1 : 2);
      ++prepare_by_age_[p][static_cast<std::size_t>(bucket)];
    } else if (action >= atom::kEntityBase + kConspOffset &&
               action < atom::kEntityBase + kConspOffset + kNumConspiracies) {
      ++trigger_counts_[p];
      if (active_prepared_est_[p] > 0) {
        --active_prepared_est_[p];
      }
      if (active_prepared_est_[p] == 0) {
        passed_trigger_turns_[p] = 0;
      }
    } else if (action == atom::kRemnantBase + 0) {
      ++remnant_bot_counts_[p];
    } else if (action == atom::kRemnantBase + 1) {
      ++remnant_top_counts_[p];
      last_top_deck_step_[p] = public_event_count_;
      topdeck_pending_owner_ = actor;
    } else if (action >= atom::kPantheonSlotBase && action < atom::kPantheonSlotBase + 6) {
      ++myth_place_counts_[p];
      pantheon_placer_[static_cast<std::size_t>(action - atom::kPantheonSlotBase)] = actor + 1;
    } else if (action == atom::kHidden) {
      ++private_action_counts_[p];
    }
    prev_was_wonder_sac_ = is_wonder_sac;
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
}

void SevenWondersDuelBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                                     const IBeliefFeatureExtractor* extractor,
                                                     const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumConspiracies || layout.segments != 1) {
    throw std::logic_error("swd tracker: unexpected belief sequence layout");
  }

  const auto& st = checked_cast<SevenWondersDuelState>(root_state);
  const ConspPool cp = analyze_conspiracy_pool(st, root_player);
  int pool_sz = 0;
  for (int v : cp.pool) pool_sz += v;
  if (cp.opp_hidden_count <= 0 || cp.opp_hidden_count > pool_sz) return;

  belief_sequence::Problem problem;
  problem.pool.assign(cp.pool.begin(), cp.pool.end());
  problem.sizes = {cp.opp_hidden_count};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("swd tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x37574442454c4945ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

bool SevenWondersDuelBeliefTracker::get_marginals(int perspective,
                                                  std::array<float, kNumConspiracies>* out) const {
  out->fill(0.0f);
  if (!samples_ || samples_->empty() || samples_observer_ != perspective) return false;
  const float inv = 1.0f / static_cast<float>(samples_->size());
  for (const auto& deal : *samples_) {
    if (deal.empty()) continue;
    for (int c : deal[0]) {
      if (c >= 0 && c < kNumConspiracies) (*out)[static_cast<std::size_t>(c)] += inv;
    }
  }
  return true;
}

void SevenWondersDuelBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                                     std::mt19937_64& rng) const {
  auto* st = dynamic_cast<SevenWondersDuelState*>(&state);
  if (!st || observer < 0 || observer >= kPlayers) return;
  if (st->is_terminal()) return;

  std::vector<int> pub;
  st->pack_public(pub);

  const ConspPool cp = analyze_conspiracy_pool(*st, observer);
  const bool use_samples = samples_ && !samples_->empty() && samples_observer_ == observer &&
                           samples_state_ == state.state_hash_for_perspective(observer) &&
                           cp.opp_hidden_count > 0;

  const auto base_data = st->synced_core().Data();
  const int opp = 1 - observer;
  const std::uint8_t obs_bit = KnownToPlayer(observer);

  for (int attempt = 0; attempt < 64; ++attempt) {
    DuelStateData data = base_data;
    for (auto& pl : data.materials) {
      if (pl.known_to != kKnownToBoth) pl = MaterialPlacement{};
    }

    if (use_samples) {
      std::uniform_int_distribution<std::size_t> pick(0, samples_->size() - 1);
      const auto& sampled_consp = (*samples_)[pick(rng)][0];
      if (static_cast<int>(sampled_consp.size()) == cp.opp_hidden_count) {
        auto priv_copy = st->private_mat;
        priv_copy[static_cast<std::size_t>(opp)].fill(kNoPrivateSlot);
        std::vector<int> chosen = sampled_consp;
        std::shuffle(chosen.begin(), chosen.end(), rng);
        bool ok = true;
        for (std::size_t i = 0; i < chosen.size(); ++i) {
          const int c = chosen[i];
          if (c < 0 || c >= kNumConspiracies || !cp.pool[static_cast<std::size_t>(c)]) {
            ok = false;
            break;
          }
          const auto& slot = st->cached_anon_slots[static_cast<std::size_t>(cp.opp_hidden_slot_indices[i])];
          MaterialPlacement pl;
          pl.zone = static_cast<Zone>(slot.zone);
          pl.position = slot.position;
          pl.owner = slot.owner;
          pl.flags = slot.public_flags;
          pl.known_to = slot.known_to;
          priv_copy[static_cast<std::size_t>(opp)][static_cast<std::size_t>(kConspOffset + c)] =
              pack_private_placement(pl);
        }
        if (ok) {
          SevenWondersDuelState::fill_unseen_materials(data, st->cached_anon_slots, -1, priv_copy, &rng);
        } else {
          SevenWondersDuelState::fill_unseen_materials(data, st->cached_anon_slots, observer, st->private_mat, &rng);
        }
      } else {
        SevenWondersDuelState::fill_unseen_materials(data, st->cached_anon_slots, observer, st->private_mat, &rng);
      }
    } else {
      SevenWondersDuelState::fill_unseen_materials(data, st->cached_anon_slots, observer, st->private_mat, &rng);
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
      (void)obs_bit;
      return;
    }
  }
}

AnyMap SevenWondersDuelBeliefTracker::serialize() const {
  AnyMap out;
  out["public_event_count"] = std::any(public_event_count_);
  out["conspire_counts"] = std::any(std::vector<int>{conspire_counts_[0], conspire_counts_[1]});
  out["prepare_counts"] = std::any(std::vector<int>{prepare_counts_[0], prepare_counts_[1]});
  out["myth_place_counts"] = std::any(std::vector<int>{myth_place_counts_[0], myth_place_counts_[1]});
  out["private_action_counts"] = std::any(std::vector<int>{private_action_counts_[0], private_action_counts_[1]});
  out["trigger_counts"] = std::any(std::vector<int>{trigger_counts_[0], trigger_counts_[1]});
  out["remnant_top_counts"] = std::any(std::vector<int>{remnant_top_counts_[0], remnant_top_counts_[1]});
  out["remnant_bot_counts"] = std::any(std::vector<int>{remnant_bot_counts_[0], remnant_bot_counts_[1]});
  out["last_prepare_step"] = std::any(std::vector<int>{last_prepare_step_[0], last_prepare_step_[1]});
  out["last_conspire_step"] = std::any(std::vector<int>{last_conspire_step_[0], last_conspire_step_[1]});
  out["last_top_deck_step"] = std::any(std::vector<int>{last_top_deck_step_[0], last_top_deck_step_[1]});
  out["prepare_by_age"] = std::any(std::vector<int>{
      prepare_by_age_[0][0], prepare_by_age_[0][1], prepare_by_age_[0][2],
      prepare_by_age_[1][0], prepare_by_age_[1][1], prepare_by_age_[1][2],
  });
  out["pantheon_placer"] = std::any(std::vector<int>(pantheon_placer_.begin(), pantheon_placer_.end()));
  out["self_topdeck_pickups"] = std::any(std::vector<int>{self_topdeck_pickups_[0], self_topdeck_pickups_[1]});
  out["passed_trigger_turns"] = std::any(std::vector<int>{passed_trigger_turns_[0], passed_trigger_turns_[1]});
  out["active_prepared_est"] = std::any(std::vector<int>{active_prepared_est_[0], active_prepared_est_[1]});
  out["just_prepared"] = std::any(std::vector<int>{static_cast<int>(just_prepared_[0]), static_cast<int>(just_prepared_[1])});
  out["topdeck_pending_owner"] = std::any(static_cast<int>(topdeck_pending_owner_));
  out["curia_draft_seen"] = std::any(static_cast<int>(curia_draft_seen_ ? 1 : 0));
  out["prev_was_wonder_sac"] = std::any(static_cast<int>(prev_was_wonder_sac_ ? 1 : 0));
  return out;
}

void SevenWondersDuelBeliefFeatureExtractor::extract(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  out->assign(kFeatureDim, 0.0f);
  const auto& st = checked_cast<SevenWondersDuelState>(masked_state);
  const DuelStateData& d = st.synced_core().Data();
  const int me = perspective_player;
  const int opp = 1 - me;
  const std::uint8_t obs_bit = KnownToPlayer(me);

  std::vector<int> pub;
  st.pack_public(pub);
  int opp_unprep = 0, opp_prep = 0, consp_deck_size = 0, max_deck_pos = 1;
  for (const auto& s : st.cached_anon_slots) {
    if (s.kind != static_cast<std::uint8_t>(MaterialKind::kConspiracy)) continue;
    if (s.zone == static_cast<std::uint8_t>(Zone::kDeck)) {
      ++consp_deck_size;
      max_deck_pos = std::max(max_deck_pos, static_cast<int>(s.position));
    } else if (s.zone == static_cast<std::uint8_t>(Zone::kPlayerArea) && s.owner == opp &&
               (s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kTriggered)) == 0) {
      ((s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kPrepared)) != 0) ? ++opp_prep : ++opp_unprep;
    }
  }
  int me_unprep = 0, me_prep = 0;
  for (int c = 0; c < kNumConspiracies; ++c) {
    const auto& pl = d.materials[kConspOffset + c];
    if (pl.known_to == kKnownToBoth && pl.zone == Zone::kDeck) {
      ++consp_deck_size;
      max_deck_pos = std::max(max_deck_pos, static_cast<int>(pl.position));
    }
    if ((pl.known_to & obs_bit) == 0) continue;
    const bool trig = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) != 0;
    if (pl.zone == Zone::kPlayerArea && pl.owner == me && !trig) {
      (*out)[static_cast<std::size_t>(c)] = 1.0f;
      ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0) ? ++me_prep : ++me_unprep;
    }
    if (trig || pl.zone == Zone::kDiscard) (*out)[static_cast<std::size_t>(16 + c)] = 1.0f;
    if (pl.zone == Zone::kDeck) (*out)[static_cast<std::size_t>(32 + c)] = clamp01(static_cast<float>(pl.position) / static_cast<float>(max_deck_pos));
  }
  int board_cards_left = 0, top_row_cnt = 0, top_row_max_vp = 0, discarded_buildings = 0, treason_box_cnt = 0;
  int board_progress = 0, boxed_progress_cnt = 0, faceup_decrees = 0, facedown_decrees = 0;
  int me_best_unbuilt_wonder = 0, me_best_built_wonder = 0;
  std::array<int, 2> built_wonders{}, unbuilt_wonders{}, progress_cnt{};
  std::array<std::array<bool, 8>, 2> sci_syms{};
  for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    const auto ref = ToMaterialRef(m);
    if (!ref) continue;
    const auto& pl = d.materials[m];
    if (ref->kind == MaterialKind::kBuilding) {
      const auto& bd = kBuildings[static_cast<std::size_t>(ref->id - 1)];
      if (pl.zone == Zone::kDraftPool) {
        if (auto dp = DecodeDraftPosition(pl.position); dp && dp->age == d.tracks.age) {
          ++board_cards_left;
          if (dp->row == 1 && (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0 &&
              (pl.known_to & obs_bit) != 0 && bd.type != BuildingType::kSenator) {
            ++top_row_cnt;
            top_row_max_vp = std::max(top_row_max_vp, static_cast<int>(bd.item.victory_points));
          }
        }
      } else if (pl.zone == Zone::kDiscard) ++discarded_buildings;
      else if (pl.zone == Zone::kBox && bd.age >= 1 && bd.age <= d.tracks.age && pl.owner == -1 && pl.flags == 0) ++treason_box_cnt;
      else if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1) && bd.item.scientific_symbol >= 1 && bd.item.scientific_symbol <= 7) {
        const auto sym = static_cast<std::size_t>(bd.item.scientific_symbol);
        sci_syms[static_cast<std::size_t>(pl.owner)][sym] = true;
        if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kSnakeMarked)) != 0 &&
            is_owned_by(d, mat_idx(MaterialKind::kDivinity, 3), static_cast<Player>(1 - pl.owner))) {
          sci_syms[static_cast<std::size_t>(1 - pl.owner)][sym] = true;
        }
      }
    } else if (ref->kind == MaterialKind::kWonder && pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
      const auto& wd = kWonders[static_cast<std::size_t>(ref->id - 1)];
      const auto& wi = wd.item;
      const bool built = (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0;
      built ? ++built_wonders[static_cast<std::size_t>(pl.owner)] : ++unbuilt_wonders[static_cast<std::size_t>(pl.owner)];
      if (pl.owner == me && built) me_best_built_wonder = std::max(me_best_built_wonder, static_cast<int>(wi.victory_points) + (ref->id == 15 ? 4 : 0));
      if (pl.owner == me && !built) me_best_unbuilt_wonder = std::max(me_best_unbuilt_wonder, static_cast<int>(wi.victory_points) + (wd.extra_turn ? 5 : 0));
    } else if (ref->kind == MaterialKind::kProgress) {
      if (pl.zone == Zone::kBoard) ++board_progress;
      else if (pl.zone == Zone::kBox) ++boxed_progress_cnt;
      else if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        ++progress_cnt[static_cast<std::size_t>(pl.owner)];
        const int sym = kProgressTokens[static_cast<std::size_t>(ref->id - 1)].scientific_symbol;
        if (sym >= 1 && sym <= 7) sci_syms[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(sym)] = true;
      }
    } else if (ref->kind == MaterialKind::kDivinity && ref->id == 2 && pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
      sci_syms[static_cast<std::size_t>(pl.owner)][2] = true;
    } else if (ref->kind == MaterialKind::kDecree && pl.zone == Zone::kBoard) {
      if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0 && pl.known_to == kKnownToBoth) {
        ++faceup_decrees;
        const auto ctrl = rules::DecreeController(d, ref->id);
        (*out)[static_cast<std::size_t>(48 + (ref->id - 1))] = (ctrl == static_cast<Player>(opp)) ? 1.0f : (ctrl == static_cast<Player>(me) ? -1.0f : 0.25f);
      } else ++facedown_decrees;
    }
  }

  // [64..83]: Global tempo, economy (linear + log1p), pyramid targets
  const int conflict_sign = (me == d.tracks.game_start_player) ? 1 : -1;
  const int persp_conflict = conflict_sign * static_cast<int>(d.tracks.conflict_position);
  (*out)[64] = static_cast<float>(opp_unprep) / 3.0f;
  (*out)[65] = static_cast<float>(opp_prep) / 3.0f;
  (*out)[66] = static_cast<float>(me_unprep) / 3.0f;
  (*out)[67] = static_cast<float>(me_prep) / 3.0f;
  (*out)[68] = (d.tracks.age == 1) ? 1.0f : 0.0f;
  (*out)[69] = (d.tracks.age == 2) ? 1.0f : 0.0f;
  (*out)[70] = (d.tracks.age == 3) ? 1.0f : 0.0f;
  (*out)[71] = static_cast<float>(persp_conflict) / 9.0f;
  (*out)[72] = d.tracks.minerva_position.has_value() ? 1.0f : 0.0f;
  (*out)[73] = static_cast<float>(d.players[me].coins) / 50.0f;
  (*out)[74] = static_cast<float>(d.players[opp].coins) / 50.0f;
  (*out)[75] = std::log1p(static_cast<float>(std::max<int>(0, d.players[me].coins))) / 4.0f;
  (*out)[76] = std::log1p(static_cast<float>(std::max<int>(0, d.players[opp].coins))) / 4.0f;
  (*out)[77] = static_cast<float>(rules::DistinctScientificSymbols(d, me)) / 6.0f;
  (*out)[78] = static_cast<float>(rules::DistinctScientificSymbols(d, opp)) / 6.0f;
  (*out)[79] = static_cast<float>(board_cards_left) / 25.0f;
  const std::size_t avail_draft_cnt =
      (d.tracks.age >= 1 && d.tracks.age <= 3) ? rules::AvailableDraftBuildings(d, d.tracks.age).size() : 0;
  (*out)[80] = static_cast<float>(avail_draft_cnt) / 10.0f;
  (*out)[81] = static_cast<float>(top_row_cnt) / 7.0f;
  (*out)[82] = static_cast<float>(top_row_max_vp) / 10.0f;
  (*out)[83] = static_cast<float>(consp_deck_size) / 16.0f;

  // [84..99]: Senate chambers, chamber control & Zone::kBoard decrees
  int me_chambers = 0, opp_chambers = 0;
  for (int c = 0; c < 6; ++c) {
    const int mi = d.senate_influence[me][c];
    const int oi = d.senate_influence[opp][c];
    (*out)[static_cast<std::size_t>(84 + c)] = static_cast<float>(mi) / 6.0f;
    (*out)[static_cast<std::size_t>(90 + c)] = static_cast<float>(oi) / 6.0f;
    if (mi > oi) ++me_chambers;
    else if (oi > mi) ++opp_chambers;
  }
  (*out)[96] = static_cast<float>(me_chambers) / 6.0f;
  (*out)[97] = static_cast<float>(opp_chambers) / 6.0f;
  (*out)[98] = static_cast<float>(faceup_decrees) / 6.0f;
  (*out)[99] = static_cast<float>(facedown_decrees) / 3.0f;

  // [100..113]: 7 non-grey building types (me 7 + opp 7)
  constexpr std::array<BuildingType, 7> kNonGreyTypes{
      BuildingType::kBrown, BuildingType::kBlue, BuildingType::kGreen, BuildingType::kYellow,
      BuildingType::kRed, BuildingType::kPurple, BuildingType::kSenator};
  int coercion_swap_types = 0;
  for (std::size_t i = 0; i < kNonGreyTypes.size(); ++i) {
    const int mc = rules::BuiltBuildingCount(d, me, kNonGreyTypes[i]);
    const int oc = rules::BuiltBuildingCount(d, opp, kNonGreyTypes[i]);
    (*out)[100 + i] = static_cast<float>(mc) / 8.0f;
    (*out)[107 + i] = static_cast<float>(oc) / 8.0f;
    if ((kNonGreyTypes[i] == BuildingType::kBlue || kNonGreyTypes[i] == BuildingType::kGreen) && mc > 0 && oc > 0) {
      ++coercion_swap_types;
    }
  }

  // [114..131]: Wonders, Curia Julia #13, Organized Crime #12, Progress, Discard, Treason box, Coercion
  const MaterialIndex curia_m = mat_idx(MaterialKind::kWonder, 13);
  const MaterialIndex org_crime_m = mat_idx(MaterialKind::kProgress, 12);
  const auto opp_p = static_cast<Player>(opp), me_p = static_cast<Player>(me);
  (*out)[114] = static_cast<float>(built_wonders[static_cast<std::size_t>(me)]) / 6.0f;
  (*out)[115] = static_cast<float>(unbuilt_wonders[static_cast<std::size_t>(me)]) / 6.0f;
  (*out)[116] = static_cast<float>(built_wonders[static_cast<std::size_t>(opp)]) / 6.0f;
  (*out)[117] = static_cast<float>(unbuilt_wonders[static_cast<std::size_t>(opp)]) / 6.0f;
  (*out)[118] = (built_wonders[0] + built_wonders[1] >= 7) ? 1.0f : 0.0f;
  (*out)[119] = static_cast<float>(me_best_unbuilt_wonder) / 14.0f;
  (*out)[120] = static_cast<float>(me_best_built_wonder) / 10.0f;
  (*out)[121] = (is_owned_by(d, curia_m, opp_p) && !is_constructed_wonder(d, curia_m, opp_p)) ? 1.0f : 0.0f;
  (*out)[122] = is_constructed_wonder(d, curia_m, opp_p) ? 1.0f : 0.0f;
  (*out)[123] = is_owned_by(d, org_crime_m, opp_p) ? 1.0f : 0.0f;
  (*out)[124] = is_owned_by(d, org_crime_m, me_p) ? 1.0f : 0.0f;
  (*out)[125] = static_cast<float>(progress_cnt[static_cast<std::size_t>(me)]) / 6.0f;
  (*out)[126] = static_cast<float>(progress_cnt[static_cast<std::size_t>(opp)]) / 6.0f;
  (*out)[127] = static_cast<float>(board_progress) / 5.0f;
  (*out)[128] = static_cast<float>(boxed_progress_cnt) / 10.0f;
  (*out)[129] = static_cast<float>(discarded_buildings) / 50.0f;
  (*out)[130] = static_cast<float>(treason_box_cnt) / 9.0f;
  (*out)[131] = static_cast<float>(coercion_swap_types) / 2.0f;

  // [132..151]: Live unrealized 10-category VP breakdown for both players
  const auto me_cats = compute_live_score_categories(d, me);
  const auto opp_cats = compute_live_score_categories(d, opp);
  for (int k = 0; k < 10; ++k) {
    (*out)[static_cast<std::size_t>(132 + k)] = static_cast<float>(me_cats[static_cast<std::size_t>(k)]) / 30.0f;
    (*out)[static_cast<std::size_t>(142 + k)] = static_cast<float>(opp_cats[static_cast<std::size_t>(k)]) / 30.0f;
  }

  // [152..165]: Per-symbol science presence (7 for me, 7 for opp, including Ishtar #2 & Nisaba #3)
  for (int s = 1; s <= 7; ++s) {
    (*out)[static_cast<std::size_t>(152 + (s - 1))] = sci_syms[static_cast<std::size_t>(me)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
    (*out)[static_cast<std::size_t>(159 + (s - 1))] = sci_syms[static_cast<std::size_t>(opp)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
  }

  // [166..175]: Produced resources (5 for me, 5 for opp)
  const auto me_res = rules::ProducedResources(d, me);
  const auto opp_res = rules::ProducedResources(d, opp);
  for (int r = 0; r < 5; ++r) {
    (*out)[static_cast<std::size_t>(166 + r)] = static_cast<float>(me_res[static_cast<std::size_t>(r)]) / 5.0f;
    (*out)[static_cast<std::size_t>(171 + r)] = static_cast<float>(opp_res[static_cast<std::size_t>(r)]) / 5.0f;
  }

  // [176..191]: 16 pure Agora public-event behavioral & timing tells
  if (const auto* bt = dynamic_cast<const SevenWondersDuelBeliefTracker*>(tracker)) {
    const auto me_u = static_cast<std::size_t>(me);
    const auto opp_u = static_cast<std::size_t>(opp);
    (*out)[176] = static_cast<float>(bt->conspire_counts()[me_u]) / 5.0f;
    (*out)[177] = static_cast<float>(bt->conspire_counts()[opp_u]) / 5.0f;
    (*out)[178] = static_cast<float>(bt->prepare_counts()[me_u]) / 5.0f;
    (*out)[179] = static_cast<float>(bt->prepare_counts()[opp_u]) / 5.0f;
    (*out)[180] = static_cast<float>(bt->trigger_counts()[opp_u]) / 5.0f;
    (*out)[181] = clamp01(static_cast<float>(bt->passed_trigger_turns()[opp_u]) / 12.0f);
    (*out)[182] = (bt->passed_trigger_turns()[opp_u] >= 1) ? 1.0f : 0.0f;
    (*out)[183] = static_cast<float>(bt->remnant_top_counts()[opp_u]) / 4.0f;
    (*out)[184] = static_cast<float>(bt->remnant_bot_counts()[opp_u]) / 4.0f;
    (*out)[185] = static_cast<float>(bt->self_topdeck_pickups()[opp_u]) / 3.0f;
    (*out)[186] = (bt->topdeck_pending_owner() == opp) ? 1.0f : 0.0f;
    (*out)[187] = static_cast<float>(bt->private_action_counts()[opp_u]) / 10.0f;
    (*out)[188] = static_cast<float>(bt->prepare_by_age()[opp_u][0]) / 3.0f;
    (*out)[189] = static_cast<float>(bt->prepare_by_age()[opp_u][1]) / 3.0f;
    const int step = bt->public_event_count();
    const int lp = bt->last_prepare_step()[opp_u];
    const int lc = bt->last_conspire_step()[opp_u];
    (*out)[190] = (lp >= 0) ? clamp01(static_cast<float>(step - lp) / 40.0f) : 0.0f;
    (*out)[191] = (lc >= 0) ? clamp01(static_cast<float>(step - lc) / 40.0f) : 0.0f;
  }
}

void SevenWondersDuelBeliefLabelExtractor::extract(
    const IGameState& truth_state, int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining,
    std::vector<int>* out_alive) const {
  const auto& st = checked_cast<SevenWondersDuelState>(truth_state);
  const DuelStateData& d = st.synced_core().Data();
  const int opp = 1 - observer;
  const std::uint8_t obs_bit = KnownToPlayer(observer);

  out_hand_counts->assign(1, std::vector<int>(kNumConspiracies, 0));
  out_remaining->assign(kNumConspiracies, 0);
  int opp_hidden = 0;

  for (int c = 0; c < kNumConspiracies; ++c) {
    const auto& pl = d.materials[kConspOffset + c];
    if ((pl.known_to & obs_bit) != 0) continue;
    (*out_remaining)[static_cast<std::size_t>(c)] = 1;
    if (pl.zone == Zone::kPlayerArea && pl.owner == opp &&
        (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
      (*out_hand_counts)[0][static_cast<std::size_t>(c)] = 1;
      ++opp_hidden;
    }
  }
  out_alive->assign(1, opp_hidden > 0 ? 1 : 0);
}

}  // namespace board_ai::sevenwondersduel
