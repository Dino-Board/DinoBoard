#include "swd_belief.h"

#include <algorithm>
#include <any>
#include <array>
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
inline float clamp11(float v) { return std::max(-1.0f, std::min(1.0f, v)); }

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
  for (auto& a : prepare_by_age_) a.fill(0);
  last_prepare_step_ = {-1, -1};
  last_conspire_step_ = {-1, -1};
  last_top_deck_step_ = {-1, -1};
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
  if (auto it = payload.find("public_event_count"); it != payload.end()) {
    if (const auto* p = std::any_cast<int>(&it->second)) public_event_count_ = *p;
    else if (const auto* p64 = std::any_cast<std::int64_t>(&it->second)) public_event_count_ = static_cast<int>(*p64);
  }
  load2("conspire_counts", conspire_counts_);
  load2("prepare_counts", prepare_counts_);
  load2("myth_place_counts", myth_place_counts_);
  load2("private_action_counts", private_action_counts_);
  load2("trigger_counts", trigger_counts_);
  load2("remnant_top_counts", remnant_top_counts_);
  load2("remnant_bot_counts", remnant_bot_counts_);
  load2("last_prepare_step", last_prepare_step_);
  load2("last_conspire_step", last_conspire_step_);
  load2("last_top_deck_step", last_top_deck_step_);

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
    if (action == atom::kConspire) {
      ++conspire_counts_[p];
      last_conspire_step_[p] = public_event_count_;
    } else if (action >= atom::kConspMatBase && action < atom::kConspMatBase + atom::kBuildingCount) {
      ++prepare_counts_[p];
      last_prepare_step_[p] = public_event_count_;
      const int b_idx = action - atom::kConspMatBase;
      const int card_age = kBuildings[static_cast<std::size_t>(b_idx)].age;
      // Map physical card-back age to bucket 0 (Age I), 1 (Age II), 2 (Age III / Guild / GrandTemple / Senator)
      const int bucket = (card_age == 1) ? 0 : (card_age == 2 ? 1 : 2);
      ++prepare_by_age_[p][static_cast<std::size_t>(bucket)];
    } else if (action >= atom::kEntityBase + kConspOffset &&
               action < atom::kEntityBase + kConspOffset + kNumConspiracies) {
      ++trigger_counts_[p];
    } else if (action == atom::kRemnantBase + 0) {
      ++remnant_bot_counts_[p];
    } else if (action == atom::kRemnantBase + 1) {
      ++remnant_top_counts_[p];
      last_top_deck_step_[p] = public_event_count_;
    } else if (action >= atom::kPantheonSlotBase && action < atom::kPantheonSlotBase + 6) {
      ++myth_place_counts_[p];
      pantheon_placer_[static_cast<std::size_t>(action - atom::kPantheonSlotBase)] = actor + 1;
    } else if (action == atom::kHidden) {
      ++private_action_counts_[p];
    }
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

  // Max conspiracy deck position for normalizing top-vs-bottom deck memory tells
  int max_deck_pos = 1;
  for (int c = 0; c < kNumConspiracies; ++c) {
    const auto& pl = d.materials[kConspOffset + c];
    if (pl.zone == Zone::kDeck && pl.position > max_deck_pos) {
      max_deck_pos = pl.position;
    }
  }

  // [0..15]:  conspiracy visible/accounted mask (1 if known to me -> ruled out from opp hidden pool)
  // [16..31]: conspiracy owned by me
  // [32..47]: conspiracy already triggered or discarded
  // [48..63]: BGA #1 Deck Memory Tell: conspiracy known by me to sit in deck, scaled by proximity to top (1.0 = top)
  int me_unprep = 0, me_prep = 0;
  for (int c = 0; c < kNumConspiracies; ++c) {
    const auto& pl = d.materials[kConspOffset + c];
    if ((pl.known_to & obs_bit) != 0) {
      (*out)[static_cast<std::size_t>(0 + c)] = 1.0f;
      if (pl.zone == Zone::kPlayerArea && pl.owner == me) {
        (*out)[static_cast<std::size_t>(16 + c)] = 1.0f;
        if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) == 0) {
          if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kPrepared)) != 0) ++me_prep;
          else ++me_unprep;
        }
      }
      if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kTriggered)) != 0 || pl.zone == Zone::kDiscard) {
        (*out)[static_cast<std::size_t>(32 + c)] = 1.0f;
      }
      if (pl.zone == Zone::kDeck) {
        (*out)[static_cast<std::size_t>(48 + c)] =
            clamp01(static_cast<float>(pl.position) / static_cast<float>(max_deck_pos));
      }
    }
  }

  // Public opponent hidden conspiracy counts (unprepared vs prepared)
  int opp_unprep = 0, opp_prep = 0;
  std::vector<int> pub;
  st.pack_public(pub);
  for (const auto& s : st.cached_anon_slots) {
    if (s.kind == static_cast<std::uint8_t>(MaterialKind::kConspiracy) &&
        s.zone == static_cast<std::uint8_t>(Zone::kPlayerArea) &&
        s.owner == opp &&
        (s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kTriggered)) == 0) {
      if ((s.public_flags & static_cast<std::uint16_t>(MaterialFlag::kPrepared)) != 0) ++opp_prep;
      else ++opp_unprep;
    }
  }

  // Remaining pyramid cards in current age & discarded buildings & board progress & decrees
  int board_cards_left = 0;
  int discarded_buildings = 0;
  int board_progress = 0;
  int faceup_decrees = 0;
  std::array<int, 2> built_wonders{}, unbuilt_wonders{}, progress_cnt{}, offering_cnt{};
  std::array<std::array<bool, 8>, 2> sci_syms{};

  for (MaterialIndex m = 0; m < sevenwondersduel::kMaterialCount; ++m) {
    const auto ref = ToMaterialRef(m);
    if (!ref) continue;
    const auto& pl = d.materials[m];
    if (ref->kind == MaterialKind::kBuilding) {
      if (pl.zone == Zone::kDraftPool) {
        if (auto dp = DecodeDraftPosition(pl.position); dp && dp->age == d.tracks.age) {
          ++board_cards_left;
        }
      } else if (pl.zone == Zone::kDiscard) {
        ++discarded_buildings;
      } else if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        const int sym = kBuildings[static_cast<std::size_t>(ref->id - 1)].item.scientific_symbol;
        if (sym >= 1 && sym <= 7) sci_syms[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(sym)] = true;
      }
    } else if (ref->kind == MaterialKind::kWonder && pl.zone == Zone::kPlayerArea &&
               (pl.owner == 0 || pl.owner == 1)) {
      if ((pl.flags & static_cast<MaterialFlags>(MaterialFlag::kConstructed)) != 0) {
        ++built_wonders[static_cast<std::size_t>(pl.owner)];
      } else {
        ++unbuilt_wonders[static_cast<std::size_t>(pl.owner)];
      }
    } else if (ref->kind == MaterialKind::kProgress) {
      if (pl.zone == Zone::kBoard) ++board_progress;
      else if (pl.zone == Zone::kPlayerArea && (pl.owner == 0 || pl.owner == 1)) {
        ++progress_cnt[static_cast<std::size_t>(pl.owner)];
        const int sym = kProgressTokens[static_cast<std::size_t>(ref->id - 1)].scientific_symbol;
        if (sym >= 1 && sym <= 7) sci_syms[static_cast<std::size_t>(pl.owner)][static_cast<std::size_t>(sym)] = true;
      }
    } else if (ref->kind == MaterialKind::kOffering && pl.zone == Zone::kPlayerArea &&
               (pl.owner == 0 || pl.owner == 1)) {
      ++offering_cnt[static_cast<std::size_t>(pl.owner)];
    } else if (ref->kind == MaterialKind::kDecree && pl.zone == Zone::kSenate &&
               (pl.flags & static_cast<MaterialFlags>(MaterialFlag::kFaceUp)) != 0) {
      ++faceup_decrees;
    }
  }

  // [64..79]: Global tempo, conflict, economy, victory proximity
  const int conflict_sign = (me == d.tracks.game_start_player) ? 1 : -1;
  const int persp_conflict = conflict_sign * static_cast<int>(d.tracks.conflict_position);
  const int me_vp = rules::CivilianScore(d, me);
  const int opp_vp = rules::CivilianScore(d, opp);

  (*out)[64] = static_cast<float>(opp_unprep) / 3.0f;
  (*out)[65] = static_cast<float>(opp_prep) / 3.0f;
  (*out)[66] = static_cast<float>(me_unprep) / 3.0f;
  (*out)[67] = static_cast<float>(me_prep) / 3.0f;
  (*out)[68] = static_cast<float>(d.tracks.age) / 3.0f;
  (*out)[69] = static_cast<float>(persp_conflict) / 9.0f;
  (*out)[70] = d.tracks.minerva_position.has_value() ? 1.0f : 0.0f;
  (*out)[71] = static_cast<float>(d.players[me].coins) / 25.0f;
  (*out)[72] = static_cast<float>(d.players[opp].coins) / 25.0f;
  (*out)[73] = static_cast<float>(d.senate_reserve[me]) / 12.0f;
  (*out)[74] = static_cast<float>(d.senate_reserve[opp]) / 12.0f;
  (*out)[75] = static_cast<float>(rules::DistinctScientificSymbols(d, me)) / 6.0f;
  (*out)[76] = static_cast<float>(rules::DistinctScientificSymbols(d, opp)) / 6.0f;
  (*out)[77] = static_cast<float>(rules::BuiltWonderCount(d)) / 7.0f;
  (*out)[78] = clamp11(static_cast<float>(me_vp - opp_vp) / 40.0f);
  (*out)[79] = static_cast<float>(board_cards_left) / 25.0f;

  // [80..91]: 6 Senate chambers (my influence, opp influence)
  int me_chambers = 0, opp_chambers = 0, tied_chambers = 0;
  for (int c = 0; c < 6; ++c) {
    const int mi = d.senate_influence[me][c];
    const int oi = d.senate_influence[opp][c];
    (*out)[static_cast<std::size_t>(80 + c)] = static_cast<float>(mi) / 6.0f;
    (*out)[static_cast<std::size_t>(86 + c)] = static_cast<float>(oi) / 6.0f;
    if (mi > oi) ++me_chambers;
    else if (oi > mi) ++opp_chambers;
    else ++tied_chambers;
  }

  // [92..97]: Senate control summary & political supremacy pressure
  (*out)[92] = static_cast<float>(me_chambers) / 6.0f;
  (*out)[93] = static_cast<float>(opp_chambers) / 6.0f;
  (*out)[94] = static_cast<float>(tied_chambers) / 6.0f;
  (*out)[95] = static_cast<float>(faceup_decrees) / 6.0f;
  (*out)[96] = (me_chambers >= 4) ? 1.0f : 0.0f;
  (*out)[97] = (opp_chambers >= 4) ? 1.0f : 0.0f;

  // [98..113]: Building counts by color (8 for me, 8 for opp — target availability for steal/swap/destroy)
  for (int bt = 1; bt <= 8; ++bt) {
    (*out)[static_cast<std::size_t>(98 + (bt - 1))] =
        static_cast<float>(rules::BuiltBuildingCount(d, me, static_cast<BuildingType>(bt))) / 8.0f;
    (*out)[static_cast<std::size_t>(106 + (bt - 1))] =
        static_cast<float>(rules::BuiltBuildingCount(d, opp, static_cast<BuildingType>(bt))) / 8.0f;
  }

  // [114..123]: Wonders, Progress tokens, Discard pile, Offerings (targets for Sabotage/Treason/LockProgress)
  (*out)[114] = static_cast<float>(built_wonders[static_cast<std::size_t>(me)]) / 4.0f;
  (*out)[115] = static_cast<float>(unbuilt_wonders[static_cast<std::size_t>(me)]) / 4.0f;
  (*out)[116] = static_cast<float>(built_wonders[static_cast<std::size_t>(opp)]) / 4.0f;
  (*out)[117] = static_cast<float>(unbuilt_wonders[static_cast<std::size_t>(opp)]) / 4.0f;
  (*out)[118] = static_cast<float>(progress_cnt[static_cast<std::size_t>(me)]) / 6.0f;
  (*out)[119] = static_cast<float>(progress_cnt[static_cast<std::size_t>(opp)]) / 6.0f;
  (*out)[120] = static_cast<float>(board_progress) / 5.0f;
  (*out)[121] = static_cast<float>(discarded_buildings) / 20.0f;
  (*out)[122] = static_cast<float>(offering_cnt[static_cast<std::size_t>(me)]) / 3.0f;
  (*out)[123] = static_cast<float>(offering_cnt[static_cast<std::size_t>(opp)]) / 3.0f;

  // [124..143]: Live unrealized 10-category VP breakdown for both players (strategic specialization tells!)
  const auto me_cats = compute_live_score_categories(d, me);
  const auto opp_cats = compute_live_score_categories(d, opp);
  for (int k = 0; k < 10; ++k) {
    (*out)[static_cast<std::size_t>(124 + k)] = static_cast<float>(me_cats[static_cast<std::size_t>(k)]) / 30.0f;
    (*out)[static_cast<std::size_t>(134 + k)] = static_cast<float>(opp_cats[static_cast<std::size_t>(k)]) / 30.0f;
  }

  // [144..157]: Per-symbol science presence (7 for me, 7 for opp)
  for (int s = 1; s <= 7; ++s) {
    (*out)[static_cast<std::size_t>(144 + (s - 1))] = sci_syms[static_cast<std::size_t>(me)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
    (*out)[static_cast<std::size_t>(151 + (s - 1))] = sci_syms[static_cast<std::size_t>(opp)][static_cast<std::size_t>(s)] ? 1.0f : 0.0f;
  }

  // [158..167]: Produced resources (5 for me, 5 for opp)
  const auto me_res = rules::ProducedResources(d, me);
  const auto opp_res = rules::ProducedResources(d, opp);
  for (int r = 0; r < 5; ++r) {
    (*out)[static_cast<std::size_t>(158 + r)] = static_cast<float>(me_res[static_cast<std::size_t>(r)]) / 5.0f;
    (*out)[static_cast<std::size_t>(163 + r)] = static_cast<float>(opp_res[static_cast<std::size_t>(r)]) / 5.0f;
  }

  // [168..191]: 24 BGA public-event behavioral & timing tells (100% train/inference parity)
  if (const auto* bt = dynamic_cast<const SevenWondersDuelBeliefTracker*>(tracker)) {
    const auto me_u = static_cast<std::size_t>(me);
    const auto opp_u = static_cast<std::size_t>(opp);
    (*out)[168] = static_cast<float>(bt->conspire_counts()[me_u]) / 5.0f;
    (*out)[169] = static_cast<float>(bt->conspire_counts()[opp_u]) / 5.0f;
    (*out)[170] = static_cast<float>(bt->prepare_counts()[me_u]) / 5.0f;
    (*out)[171] = static_cast<float>(bt->prepare_counts()[opp_u]) / 5.0f;
    (*out)[172] = static_cast<float>(bt->trigger_counts()[me_u]) / 5.0f;
    (*out)[173] = static_cast<float>(bt->trigger_counts()[opp_u]) / 5.0f;
    (*out)[174] = static_cast<float>(bt->remnant_top_counts()[me_u]) / 4.0f;
    (*out)[175] = static_cast<float>(bt->remnant_top_counts()[opp_u]) / 4.0f;
    (*out)[176] = static_cast<float>(bt->remnant_bot_counts()[opp_u]) / 4.0f;
    (*out)[177] = static_cast<float>(bt->myth_place_counts()[me_u]) / 5.0f;
    (*out)[178] = static_cast<float>(bt->myth_place_counts()[opp_u]) / 5.0f;
    (*out)[179] = static_cast<float>(bt->private_action_counts()[opp_u]) / 10.0f;
    for (int a = 0; a < 3; ++a) {
      (*out)[static_cast<std::size_t>(180 + a)] =
          static_cast<float>(bt->prepare_by_age()[opp_u][static_cast<std::size_t>(a)]) / 3.0f;
    }
    const int step = bt->public_event_count();
    const int lp = bt->last_prepare_step()[opp_u];
    const int lc = bt->last_conspire_step()[opp_u];
    const int lt = bt->last_top_deck_step()[me_u];
    (*out)[183] = (lp >= 0) ? clamp01(static_cast<float>(step - lp) / 40.0f) : 0.0f;
    (*out)[184] = (lc >= 0) ? clamp01(static_cast<float>(step - lc) / 40.0f) : 0.0f;
    (*out)[185] = (lt >= 0 && lc > lt) ? 1.0f : 0.0f;
    for (int s = 0; s < 6; ++s) {
      const int plcr = bt->pantheon_placer()[static_cast<std::size_t>(s)];
      (*out)[static_cast<std::size_t>(186 + s)] =
          (plcr == me + 1) ? 1.0f : (plcr == opp + 1 ? -1.0f : 0.0f);
    }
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
