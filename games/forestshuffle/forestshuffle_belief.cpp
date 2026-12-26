#include "forestshuffle_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "forestshuffle_rules.h"

namespace board_ai::forestshuffle {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

struct UnseenPool {
  std::vector<int> known_opp_cards;
  std::vector<int> pool_non_winter;
  std::array<bool, kNumCards> in_pool{};
  std::array<int, kNumCardKinds> pool_kind_counts{};
};

// Strictly reads ONLY viz=1 slots for `persp` (safe on both truth and perspective-masked states).
UnseenPool collect_unseen_pool(const ForestShuffleData& d, int persp) {
  const int opp = 1 - persp;
  UnseenPool u;
  std::array<std::uint8_t, kNumCards> accounted{};

  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(persp)][at(c)] == 1) accounted[at(c)] = 1;
    if (d.clearing[at(c)] == 1 || d.discard_public[at(c)] == 1) accounted[at(c)] = 1;
    if (d.cave_public[0][at(c)] == 1 || d.cave_public[1][at(c)] == 1) accounted[at(c)] = 1;
    if (d.cave_secret[at(persp)][at(c)] == 1) accounted[at(c)] = 1;
  }
  if (d.pending_card_id >= 0 && d.pending_card_id < kNumCards) {
    accounted[at(d.pending_card_id)] = 1;
  }

  for (int p = 0; p < kNumPlayers; ++p) {
    const int ntrees = d.tree_count[at(p)];
    for (int t = 0; t < ntrees; ++t) {
      const int fc = d.tree_faceup_card[at(p)][at(t)];
      if (fc >= 0 && fc < kNumCards) accounted[at(fc)] = 1;
      if (p == persp) {
        const int sc = d.tree_sapling_card[at(p)][at(t)];
        if (sc >= 0 && sc < kNumCards) accounted[at(sc)] = 1;
      }
      for (int i = 0; i < d.slot_top_count[at(p)][at(t)]; ++i) accounted[at(d.slot_top_cards[at(p)][at(t)][at(i)])] = 1;
      for (int i = 0; i < d.slot_bot_count[at(p)][at(t)]; ++i) accounted[at(d.slot_bot_cards[at(p)][at(t)][at(i)])] = 1;
      for (int i = 0; i < d.slot_left_count[at(p)][at(t)]; ++i) accounted[at(d.slot_left_cards[at(p)][at(t)][at(i)])] = 1;
      for (int i = 0; i < d.slot_right_count[at(p)][at(t)]; ++i) accounted[at(d.slot_right_cards[at(p)][at(t)][at(i)])] = 1;
    }
  }

  const bool has_alpine = (d.has_alpine != 0);
  const bool has_woodland = (d.has_woodland != 0);

  for (int c = 0; c < kNumCards; ++c) {
    if (!is_card_active_in_mode(c, has_alpine, has_woodland)) continue;
    if (d.hand_known_public[at(opp)][at(c)] == 1 && accounted[at(c)] == 0) {
      accounted[at(c)] = 1;
      u.known_opp_cards.push_back(c);
    }
  }

  for (int c = 0; c < kNumCards; ++c) {
    if (!is_card_active_in_mode(c, has_alpine, has_woodland)) continue;
    if (accounted[at(c)] == 1 || is_winter_card(c)) continue;
    u.pool_non_winter.push_back(c);
    u.in_pool[at(c)] = true;
    const int k = kPhysicalCards[at(c)].kind;
    if (k >= 0) u.pool_kind_counts[at(k)]++;
  }
  return u;
}

}  // namespace

void ForestShuffleBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  clearing_takes_.fill(0);
  deck_draws_.fill(0);
  facedown_plays_.fill(0);
  paid_cards_.fill(0);
  for (int p = 0; p < kNumPlayers; ++p) {
    paid_tags_[at(p)].fill(0);
    paid_syms_[at(p)].fill(0);
    taken_tags_[at(p)].fill(0);
    taken_syms_[at(p)].fill(0);
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  samples_stamp_ = {};
  sampled_unknown_kind_exp_.fill(0.0f);

  if (auto it = payload.find("clearing_takes"); it != payload.end()) {
    const auto v = any_int_list(it->second, "forestshuffle clearing_takes");
    for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) clearing_takes_[at(p)] = v[at(p)];
  }
  if (auto it = payload.find("deck_draws"); it != payload.end()) {
    const auto v = any_int_list(it->second, "forestshuffle deck_draws");
    for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) deck_draws_[at(p)] = v[at(p)];
  }
  if (auto it = payload.find("facedown_plays"); it != payload.end()) {
    const auto v = any_int_list(it->second, "forestshuffle facedown_plays");
    for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) facedown_plays_[at(p)] = v[at(p)];
  }
  if (auto it = payload.find("paid_cards"); it != payload.end()) {
    const auto v = any_int_list(it->second, "forestshuffle paid_cards");
    for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) paid_cards_[at(p)] = v[at(p)];
  }
  auto load_2d = [&](const char* key, auto& arr, int cols) {
    if (auto it = payload.find(key); it != payload.end()) {
      const auto v = any_int_list(it->second, key);
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < cols; ++c) {
          const int idx = p * cols + c;
          if (idx < static_cast<int>(v.size())) arr[at(p)][at(c)] = v[at(idx)];
        }
      }
    }
  };
  load_2d("paid_tags", paid_tags_, kNumTags);
  load_2d("paid_syms", paid_syms_, kNumTreeSyms);
  load_2d("taken_tags", taken_tags_, kNumTags);
  load_2d("taken_syms", taken_syms_, kNumTreeSyms);

  if (perspective < 0 || perspective >= kNumPlayers) return;
  auto* s = dynamic_cast<ForestShuffleState*>(&state);
  if (!s) return;
  auto& d = s->data;

  if (auto it = payload.find("own_hand"); it != payload.end()) {
    const auto cards = any_int_list(it->second, "forestshuffle own_hand");
    d.hand_cards[at(perspective)].fill(0);
    for (int c : cards) {
      if (c >= 0 && c < kNumCards) d.hand_cards[at(perspective)][at(c)] = 1;
    }
  }
  if (auto it = payload.find("own_saplings"); it != payload.end()) {
    const auto saps = any_int_list(it->second, "forestshuffle own_saplings");
    for (int t = 0; t < kMaxTreesPerPlayer && t < static_cast<int>(saps.size()); ++t) {
      d.tree_sapling_card[at(perspective)][at(t)] = static_cast<std::int16_t>(saps[at(t)]);
    }
  }
  if (auto it = payload.find("own_secret_cave"); it != payload.end()) {
    const auto cave = any_int_list(it->second, "forestshuffle own_secret_cave");
    d.cave_secret[at(perspective)].fill(0);
    for (int c : cave) {
      if (c >= 0 && c < kNumCards) d.cave_secret[at(perspective)][at(c)] = 1;
    }
  }
  if (auto it = payload.find("own_vole_allowed"); it != payload.end()) {
    const auto vole = any_int_list(it->second, "forestshuffle own_vole_allowed");
    d.vole_allowed[at(perspective)].fill(0);
    for (int c : vole) {
      if (c >= 0 && c < kNumCards) d.vole_allowed[at(perspective)][at(c)] = 1;
    }
  }
  if (auto it = payload.find("own_raccoon_min_kind"); it != payload.end() && it->second.type() == typeid(int)) {
    d.raccoon_min_kind[at(perspective)] = static_cast<std::int16_t>(std::any_cast<int>(it->second));
  }

  // Safeguard: if an external snapshot caller omitted the 4-category score breakdown
  // while trees or cave cards are already on the board, recompute public scores at root
  // so root features never mismatch post-action rollout nodes.
  const bool breakdown_all_zero =
      d.score_tree[0] == 0 && d.score_top_bot[0] == 0 && d.score_left_right[0] == 0 && d.score_cave[0] == 0 &&
      d.score_tree[1] == 0 && d.score_top_bot[1] == 0 && d.score_left_right[1] == 0 && d.score_cave[1] == 0;
  if (breakdown_all_zero && (d.tree_count[0] + d.tree_count[1] + d.cave_count[0] + d.cave_count[1] > 0)) {
    recompute_scores(d);
  }
}

AnyMap ForestShuffleBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out;
  out["clearing_takes"] = std::any(std::vector<int>{clearing_takes_[0], clearing_takes_[1]});
  out["deck_draws"] = std::any(std::vector<int>{deck_draws_[0], deck_draws_[1]});
  out["facedown_plays"] = std::any(std::vector<int>{facedown_plays_[0], facedown_plays_[1]});
  out["paid_cards"] = std::any(std::vector<int>{paid_cards_[0], paid_cards_[1]});
  auto pack_2d = [&](const char* key, const auto& arr, int cols) {
    std::vector<int> v;
    v.reserve(static_cast<std::size_t>(kNumPlayers * cols));
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int c = 0; c < cols; ++c) v.push_back(arr[at(p)][at(c)]);
    }
    out[key] = std::any(std::move(v));
  };
  pack_2d("paid_tags", paid_tags_, kNumTags);
  pack_2d("paid_syms", paid_syms_, kNumTreeSyms);
  pack_2d("taken_tags", taken_tags_, kNumTags);
  pack_2d("taken_syms", taken_syms_, kNumTreeSyms);

  if (perspective < 0 || perspective >= kNumPlayers) return out;
  const auto& d = checked_cast<ForestShuffleState>(gt_state).data;

  std::vector<int> own_hand, own_secret_cave, own_vole, own_saplings;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(perspective)][at(c)] == 1) own_hand.push_back(c);
    if (d.cave_secret[at(perspective)][at(c)] == 1) own_secret_cave.push_back(c);
    if (d.vole_allowed[at(perspective)][at(c)] == 1) own_vole.push_back(c);
  }
  own_saplings.reserve(kMaxTreesPerPlayer);
  for (int t = 0; t < kMaxTreesPerPlayer; ++t) {
    own_saplings.push_back(d.tree_sapling_card[at(perspective)][at(t)]);
  }
  out["own_hand"] = std::any(std::move(own_hand));
  out["own_saplings"] = std::any(std::move(own_saplings));
  out["own_secret_cave"] = std::any(std::move(own_secret_cave));
  out["own_vole_allowed"] = std::any(std::move(own_vole));
  out["own_raccoon_min_kind"] = std::any(static_cast<int>(d.raccoon_min_kind[at(perspective)]));
  return out;
}

void ForestShuffleBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                                      const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  samples_stamp_ = {};
  sampled_unknown_kind_exp_.fill(0.0f);

  auto accum_kind = [](int k, std::array<int, kNumTags>& tag_arr,
                       std::array<int, kNumTreeSyms>& sym_arr) {
    if (k < 0 || k >= kNumCardKinds) return;
    const auto& ks = kCardKindSpecs[at(k)];
    const int nsides = (ks.type == kCardTree) ? 1 : 2;
    std::uint16_t tags = 0;
    for (int s = 0; s < nsides; ++s) {
      const int sp = ks.species[s];
      if (sp >= 0 && sp < kNumSpecies) tags |= kSpeciesSpecs[at(sp)].tags;
      const int sym = ks.tree_sym[s];
      if (sym >= 0 && sym < kNumTreeSyms) sym_arr[at(sym)]++;
    }
    for (int tg = 0; tg < kNumTags; ++tg) {
      if (tags & (1u << tg)) tag_arr[at(tg)]++;
    }
  };

  for (const auto& [kind, payload] : events) {
    auto it = payload.find("actor");
    if (it == payload.end() || it->second.type() != typeid(int)) continue;
    const int p = std::any_cast<int>(it->second);
    if (p < 0 || p >= kNumPlayers) continue;
    if (kind == "take_clearing") {
      clearing_takes_[at(p)]++;
      if (auto ik = payload.find("card_kind"); ik != payload.end() && ik->second.type() == typeid(int)) {
        accum_kind(std::any_cast<int>(ik->second), taken_tags_[at(p)], taken_syms_[at(p)]);
      }
    } else if (kind == "pay_card") {
      paid_cards_[at(p)]++;
      if (auto ik = payload.find("card_kind"); ik != payload.end() && ik->second.type() == typeid(int)) {
        accum_kind(std::any_cast<int>(ik->second), paid_tags_[at(p)], paid_syms_[at(p)]);
      }
    } else if (kind == "draw_deck") {
      deck_draws_[at(p)]++;
    } else if (kind == "facedown_play") {
      facedown_plays_[at(p)]++;
    }
  }
}

AnyMap ForestShuffleBeliefTracker::serialize() const {
  AnyMap m;
  m["clearing_takes"] = std::any(std::vector<int>{clearing_takes_[0], clearing_takes_[1]});
  m["deck_draws"] = std::any(std::vector<int>{deck_draws_[0], deck_draws_[1]});
  m["facedown_plays"] = std::any(std::vector<int>{facedown_plays_[0], facedown_plays_[1]});
  m["paid_cards"] = std::any(std::vector<int>{paid_cards_[0], paid_cards_[1]});
  auto ser_2d = [&](const char* key, const auto& arr, int cols) {
    std::vector<int> v;
    v.reserve(static_cast<std::size_t>(kNumPlayers * cols));
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int c = 0; c < cols; ++c) v.push_back(arr[at(p)][at(c)]);
    }
    m[key] = std::any(std::move(v));
  };
  ser_2d("paid_tags", paid_tags_, kNumTags);
  ser_2d("paid_syms", paid_syms_, kNumTreeSyms);
  ser_2d("taken_tags", taken_tags_, kNumTags);
  ser_2d("taken_syms", taken_syms_, kNumTreeSyms);
  return m;
}

ForestShuffleBeliefSummary ForestShuffleBeliefTracker::summarize(const ForestShuffleData& d,
                                                                 int perspective) const {
  const int opp = 1 - perspective;
  ForestShuffleBeliefSummary s;
  const UnseenPool u = collect_unseen_pool(d, perspective);

  s.opp_hand_count = d.hand_count[at(opp)];
  s.known_opp_count = static_cast<int>(u.known_opp_cards.size());
  s.unknown_opp_count = std::max(0, s.opp_hand_count - s.known_opp_count);
  s.unseen_non_winter = static_cast<int>(u.pool_non_winter.size());
  s.deck_size = d.deck_size;
  s.winter_revealed = d.winter_revealed;
  s.unseen_kind_count = u.pool_kind_counts;

  for (int c : u.pool_non_winter) {
    if (d.hand_maybe_facedown[at(opp)][at(c)] == 1) {
      s.maybe_facedown_opp_count++;
      const int k = kPhysicalCards[at(c)].kind;
      if (k >= 0) s.maybe_kind_count[at(k)]++;
    }
  }
  s.pure_unknown_opp_count = std::max(0, s.unknown_opp_count - s.maybe_facedown_opp_count);

  for (int c : u.known_opp_cards) {
    const int k = kPhysicalCards[at(c)].kind;
    if (k >= 0) s.opp_kind_expected[at(k)] += 1.0f;
  }

  RootSampleStamp cur_stamp;
  cur_stamp.valid = true;
  cur_stamp.ply = d.ply;
  cur_stamp.turn_number = d.turn_number;
  cur_stamp.phase = d.phase;
  cur_stamp.current_player = d.current_player;
  cur_stamp.deck_size = d.deck_size;
  cur_stamp.winter_revealed = d.winter_revealed;
  cur_stamp.clearing_count = d.clearing_count;
  cur_stamp.expansion_mask = d.expansion_mask();
  for (int p = 0; p < kNumPlayers; ++p) {
    cur_stamp.hand_count[at(p)] = d.hand_count[at(p)];
    cur_stamp.tree_count[at(p)] = d.tree_count[at(p)];
    cur_stamp.cave_count[at(p)] = d.cave_count[at(p)];
  }
  const bool stamp_match =
      samples_ && !samples_->empty() && samples_observer_ == perspective && (samples_stamp_ == cur_stamp);

  const int rem_winters = std::max(0, kNumWinterCards - d.winter_revealed);
  const int non_winter_in_deck = std::max(0, d.deck_size - rem_winters);
  std::array<float, kNumCardKinds> unknown_in_opp{};

  if (stamp_match && s.unknown_opp_count > 0 && s.unseen_non_winter > 0) {
    int valid_samples = 0;
    float maybe_hit_sum = 0.0f;
    for (const auto& entry : *samples_) {
      if (entry.empty() || static_cast<int>(entry[0].size()) != s.unknown_opp_count) continue;
      bool ok = true;
      for (int c : entry[0]) {
        if (c < 0 || c >= kNumCards || !u.in_pool[at(c)]) { ok = false; break; }
      }
      if (!ok) continue;
      ++valid_samples;
      for (int c : entry[0]) {
        const int k = kPhysicalCards[at(c)].kind;
        if (k < 0) continue;
        if (d.hand_maybe_facedown[at(opp)][at(c)] == 1) {
          s.maybe_opp_kind_expected[at(k)] += 1.0f;
          maybe_hit_sum += 1.0f;
        } else {
          s.pure_unknown_opp_kind_expected[at(k)] += 1.0f;
        }
      }
    }
    if (valid_samples > 0) {
      const float inv = 1.0f / static_cast<float>(valid_samples);
      for (int k = 0; k < kNumCardKinds; ++k) {
        s.maybe_opp_kind_expected[at(k)] *= inv;
        s.pure_unknown_opp_kind_expected[at(k)] *= inv;
        unknown_in_opp[at(k)] = s.maybe_opp_kind_expected[at(k)] + s.pure_unknown_opp_kind_expected[at(k)];
        s.opp_kind_expected[at(k)] += unknown_in_opp[at(k)];
      }
      if (s.maybe_facedown_opp_count > 0) {
        s.maybe_alive_prob = std::clamp((maybe_hit_sum * inv) / static_cast<float>(s.maybe_facedown_opp_count), 0.0f, 1.0f);
      }
      s.used_neural_posterior = true;
    }
  }

  if (!s.used_neural_posterior && s.unseen_non_winter > 0 && s.unknown_opp_count > 0) {
    const int need_u = std::min(s.unknown_opp_count, s.unseen_non_winter);
    const int facedown_cnt = std::max<int>(facedown_plays_[at(opp)],
                                           d.sapling_count[at(opp)] + d.secret_cave_count[at(opp)]);
    const float q_maybe = (s.maybe_facedown_opp_count > 0)
        ? std::clamp((static_cast<float>(s.maybe_facedown_opp_count) -
                      std::min(static_cast<float>(s.maybe_facedown_opp_count),
                               static_cast<float>(facedown_cnt) * 0.7f)) /
                         static_cast<float>(s.maybe_facedown_opp_count),
                     0.25f, 0.90f)
        : 0.0f;
    const float base_p0 = std::max(0.01f, static_cast<float>(need_u) / static_cast<float>(s.unseen_non_winter));
    const float maybe_boost = (s.maybe_facedown_opp_count > 0) ? std::max(2.5f, q_maybe / base_p0) : 1.0f;

    std::vector<float> w(u.pool_non_winter.size(), 1.0f);
    for (std::size_t i = 0; i < u.pool_non_winter.size(); ++i) {
      const int c = u.pool_non_winter[i];
      const int k = kPhysicalCards[at(c)].kind;
      float tilt = 1.0f;
      if (k >= 0) {
        const auto& ks = kCardKindSpecs[at(k)];
        const int ns = (ks.type == kCardTree) ? 1 : 2;
        int t_pos = 0, t_neg = 0;
        for (int side = 0; side < ns; ++side) {
          const int sym = ks.tree_sym[side];
          if (sym >= 0 && sym < kNumTreeSyms) {
            t_pos += taken_syms_[at(opp)][at(sym)];
            t_neg += paid_syms_[at(opp)][at(sym)];
          }
          const std::uint16_t tm = kSpeciesSpecs[at(ks.species[side])].tags;
          for (int tg = 0; tg < kNumTags; ++tg) {
            if (tm & (1u << tg)) {
              t_pos += taken_tags_[at(opp)][at(tg)];
              t_neg += paid_tags_[at(opp)][at(tg)];
            }
          }
        }
        tilt = std::clamp(1.0f + 0.04f * static_cast<float>(t_pos) - 0.03f * static_cast<float>(t_neg), 0.5f, 1.8f);
      }
      w[i] = ((d.hand_maybe_facedown[at(opp)][at(c)] == 1) ? maybe_boost : 1.0f) * tilt;
    }

    std::vector<float> p_card(w.size(), 0.0f);
    std::vector<std::uint8_t> capped(w.size(), 0);
    float rem_target = static_cast<float>(need_u);
    for (int iter = 0; iter < 4; ++iter) {
      float w_sum = 0.0f;
      for (std::size_t i = 0; i < w.size(); ++i) if (!capped[i]) w_sum += w[i];
      if (w_sum <= 1e-8f) break;
      const float scale = rem_target / w_sum;
      bool any_new_cap = false;
      for (std::size_t i = 0; i < w.size(); ++i) {
        if (capped[i]) continue;
        if (w[i] * scale >= 1.0f) {
          p_card[i] = 1.0f;
          capped[i] = 1;
          rem_target = std::max(0.0f, rem_target - 1.0f);
          any_new_cap = true;
        } else {
          p_card[i] = w[i] * scale;
        }
      }
      if (!any_new_cap) break;
    }

    float maybe_sum = 0.0f;
    for (std::size_t i = 0; i < u.pool_non_winter.size(); ++i) {
      const int c = u.pool_non_winter[i];
      const int k = kPhysicalCards[at(c)].kind;
      if (k < 0) continue;
      if (d.hand_maybe_facedown[at(opp)][at(c)] == 1) {
        s.maybe_opp_kind_expected[at(k)] += p_card[i];
        maybe_sum += p_card[i];
      } else {
        s.pure_unknown_opp_kind_expected[at(k)] += p_card[i];
      }
      unknown_in_opp[at(k)] += p_card[i];
      s.opp_kind_expected[at(k)] += p_card[i];
    }
    if (s.maybe_facedown_opp_count > 0) {
      s.maybe_alive_prob = std::clamp(maybe_sum / static_cast<float>(s.maybe_facedown_opp_count), 0.0f, 1.0f);
    }
  }

  if (s.unseen_non_winter > 0) {
    const int rem_non_opp = std::max(0, s.unseen_non_winter - std::min(s.unknown_opp_count, s.unseen_non_winter));
    const float deck_ratio = (rem_non_opp > 0)
        ? std::clamp(static_cast<float>(non_winter_in_deck) / static_cast<float>(rem_non_opp), 0.0f, 1.0f)
        : 0.0f;
    for (int k = 0; k < kNumCardKinds; ++k) {
      const float rem_k = std::max(0.0f, static_cast<float>(u.pool_kind_counts[at(k)]) - unknown_in_opp[at(k)]);
      s.deck_kind_expected[at(k)] = rem_k * deck_ratio;
    }
  }

  const int w1_idx = d.winter1_deck_idx();
  if (d.deck_size <= 0) {
    s.prob_next_winter = 0.0f;
  } else if (d.deck_size - 1 == w1_idx && d.winter_revealed == 0) {
    s.prob_next_winter = 1.0f;
  } else if (d.deck_size - 1 > w1_idx) {
    s.prob_next_winter = 0.0f;
  } else {
    const int rem_winters = std::max(0, kNumWinterCards - d.winter_revealed);
    s.prob_next_winter = std::clamp(static_cast<float>(rem_winters) / static_cast<float>(d.deck_size), 0.0f, 1.0f);
  }
  return s;
}

void ForestShuffleBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                                  const IBeliefFeatureExtractor* extractor,
                                                  const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  samples_stamp_ = {};
  sampled_unknown_kind_exp_.fill(0.0f);
  if (!extractor || !evaluator) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumCards || layout.segments != 1) {
    throw std::logic_error("forestshuffle tracker: unexpected belief sequence layout");
  }

  const auto& d = checked_cast<ForestShuffleState>(root_state).data;
  const int opp = 1 - root_player;
  const UnseenPool u = collect_unseen_pool(d, root_player);
  const int need_unknown = std::max(0, d.hand_count[at(opp)] - static_cast<int>(u.known_opp_cards.size()));
  if (need_unknown == 0 || need_unknown > static_cast<int>(u.pool_non_winter.size())) return;

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumCards), 0);
  for (int c : u.pool_non_winter) problem.pool[at(c)] = 1;
  problem.sizes = {need_unknown};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("forestshuffle tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x4653485546464c45ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
  samples_stamp_.valid = true;
  samples_stamp_.ply = d.ply;
  samples_stamp_.turn_number = d.turn_number;
  samples_stamp_.phase = d.phase;
  samples_stamp_.current_player = d.current_player;
  samples_stamp_.deck_size = d.deck_size;
  samples_stamp_.winter_revealed = d.winter_revealed;
  samples_stamp_.clearing_count = d.clearing_count;
  samples_stamp_.expansion_mask = d.expansion_mask();
  for (int p = 0; p < kNumPlayers; ++p) {
    samples_stamp_.hand_count[at(p)] = d.hand_count[at(p)];
    samples_stamp_.tree_count[at(p)] = d.tree_count[at(p)];
    samples_stamp_.cave_count[at(p)] = d.cave_count[at(p)];
  }
  sampled_unknown_kind_exp_.fill(0.0f);
  if (samples_ && !samples_->empty()) {
    const float inv_n = 1.0f / static_cast<float>(samples_->size());
    for (const auto& sample_Entry : *samples_) {
      if (sample_Entry.empty()) continue;
      for (int c : sample_Entry[0]) {
        if (c >= 0 && c < kNumCards && kPhysicalCards[at(c)].kind >= 0) {
          sampled_unknown_kind_exp_[at(kPhysicalCards[at(c)].kind)] += inv_n;
        }
      }
    }
  }
}

void ForestShuffleBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                                  std::mt19937_64& rng) const {
  auto* st = dynamic_cast<ForestShuffleState*>(&state);
  if (!st || observer < 0 || observer >= kNumPlayers) return;
  auto& d = st->data;
  const int opp = 1 - observer;
  const UnseenPool u = collect_unseen_pool(d, observer);

  const int need_opp_unknown = std::max(0, d.hand_count[at(opp)] - static_cast<int>(u.known_opp_cards.size()));
  const int need_opp_secret_cave = d.secret_cave_count[at(opp)];
  const int rem_winters = std::max(0, kNumWinterCards - d.winter_revealed);
  const int need_deck_non_winter = std::max(0, d.deck_size - rem_winters);

  std::vector<int> opp_unknown;
  const bool use_samples = samples_ && !samples_->empty() && samples_observer_ == observer &&
                           samples_state_ == state.state_hash_for_perspective(observer);
  if (use_samples && need_opp_unknown > 0) {
    std::uniform_int_distribution<std::size_t> pick(0, samples_->size() - 1);
    const auto& sampled = (*samples_)[pick(rng)][0];
    if (static_cast<int>(sampled.size()) == need_opp_unknown) {
      bool valid = true;
      for (int c : sampled) {
        if (c < 0 || c >= kNumCards || !u.in_pool[at(c)]) { valid = false; break; }
      }
      if (valid) opp_unknown = sampled;
    }
  }

  std::vector<int> rem_pool;
  if (static_cast<int>(opp_unknown.size()) == need_opp_unknown && need_opp_unknown > 0) {
    std::array<std::uint8_t, kNumCards> used{};
    for (int c : opp_unknown) used[at(c)] = 1;
    rem_pool.reserve(u.pool_non_winter.size() - opp_unknown.size());
    for (int c : u.pool_non_winter) {
      if (!used[at(c)]) rem_pool.push_back(c);
    }
    std::shuffle(rem_pool.begin(), rem_pool.end(), rng);
  } else {
    rem_pool = u.pool_non_winter;
    std::shuffle(rem_pool.begin(), rem_pool.end(), rng);
    const int take = std::min<int>(need_opp_unknown, static_cast<int>(rem_pool.size()));
    opp_unknown.assign(rem_pool.begin(), rem_pool.begin() + take);
    rem_pool.erase(rem_pool.begin(), rem_pool.begin() + take);
  }

  // 1. Rebuild opp hand
  d.hand_cards[at(opp)].fill(0);
  d.vole_allowed[at(opp)].fill(0);
  for (int c : u.known_opp_cards) d.hand_cards[at(opp)][at(c)] = 1;
  for (int c : opp_unknown) d.hand_cards[at(opp)][at(c)] = 1;
  d.hand_count[at(opp)] = static_cast<std::int8_t>(u.known_opp_cards.size() + opp_unknown.size());
  d.raccoon_min_kind[at(opp)] = 0;

  std::size_t cursor = 0;
  auto pop_one = [&]() -> int {
    return (cursor < rem_pool.size()) ? rem_pool[cursor++] : -1;
  };

  // 2. Rebuild opp saplings
  for (int t = 0; t < d.tree_count[at(opp)]; ++t) {
    if (d.tree_species[at(opp)][at(t)] == kSpTreeSapling) {
      d.tree_sapling_card[at(opp)][at(t)] = static_cast<std::int16_t>(pop_one());
    }
  }

  // 3. Rebuild opp secret cave
  d.cave_secret[at(opp)].fill(0);
  for (int i = 0; i < need_opp_secret_cave; ++i) {
    const int c = pop_one();
    if (c >= 0) d.cave_secret[at(opp)][at(c)] = 1;
  }

  // 4. Rebuild deck respecting exact BGA 2P mode-aware winter placement
  std::vector<int> deck_non_winter;
  deck_non_winter.reserve(static_cast<std::size_t>(need_deck_non_winter));
  for (int i = 0; i < need_deck_non_winter; ++i) {
    const int c = pop_one();
    if (c >= 0) deck_non_winter.push_back(c);
  }

  d.deck.fill(-1);
  if (d.deck_size > 0) {
    const int ds = d.deck_size;
    const int w1_idx = d.winter1_deck_idx();
    std::vector<int> winters;
    for (int i = 0; i < rem_winters; ++i) winters.push_back(kWinterCardFirst + i);

    if (ds > w1_idx && rem_winters == 3) {
      std::vector<int> bottom;
      bottom.reserve(static_cast<std::size_t>(w1_idx));
      const int bot_nw = std::min<int>(w1_idx - 2, static_cast<int>(deck_non_winter.size()));
      for (int i = 0; i < bot_nw; ++i) bottom.push_back(deck_non_winter[at(i)]);
      bottom.push_back(kWinterCardFirst);
      bottom.push_back(kWinterCardFirst + 1);
      std::shuffle(bottom.begin(), bottom.end(), rng);

      for (int i = 0; i < static_cast<int>(bottom.size()) && i < w1_idx; ++i) {
        d.deck[at(i)] = static_cast<std::int16_t>(bottom[at(i)]);
      }
      d.deck[at(w1_idx)] = static_cast<std::int16_t>(kWinterCardFirst + 2);
      int pos = w1_idx + 1;
      for (int i = bot_nw; i < static_cast<int>(deck_non_winter.size()) && pos < ds; ++i) {
        d.deck[at(pos++)] = static_cast<std::int16_t>(deck_non_winter[at(i)]);
      }
    } else {
      std::vector<int> all_deck = deck_non_winter;
      for (int w : winters) all_deck.push_back(w);
      std::shuffle(all_deck.begin(), all_deck.end(), rng);
      const int lim = std::min<int>(ds, static_cast<int>(all_deck.size()));
      for (int i = 0; i < lim; ++i) d.deck[at(i)] = static_cast<std::int16_t>(all_deck[at(i)]);
      d.deck_size = static_cast<std::int16_t>(lim);
    }
  }

  // 5. Remaining cards go into removed_secret bitmask
  d.initial_removed.fill(0);
  while (cursor < rem_pool.size()) {
    const int c = rem_pool[cursor++];
    if (c >= 0 && c < kNumCards) d.initial_removed[at(c)] = 1;
  }
}

void ForestShuffleBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                                  int perspective_player,
                                                  const IBeliefTracker* tracker,
                                                  std::vector<float>* out) const {
  out->assign(at(kFeatureDim), 0.0f);
  float* x = out->data();
  const auto& d = checked_cast<ForestShuffleState>(masked_state).data;
  const int opp = 1 - perspective_player;

  ForestShuffleBeliefTracker tmp_tracker;
  const auto* tr = dynamic_cast<const ForestShuffleBeliefTracker*>(tracker);
  const auto summary = (tr ? tr : &tmp_tracker)->summarize(d, perspective_player);

  for (int c = 0; c < kNumCards; ++c) {
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    if (d.hand_cards[at(perspective_player)][at(c)] == 1) x[k] += 0.25f;
    if (d.clearing[at(c)] == 1) x[kNumCardKinds + k] += 0.25f;
    if (d.hand_known_public[at(opp)][at(c)] == 1) x[2 * kNumCardKinds + k] += 0.5f;
    if (d.hand_maybe_facedown[at(opp)][at(c)] == 1) x[3 * kNumCardKinds + k] += 0.5f;
  }
  for (int k = 0; k < kNumCardKinds; ++k) {
    x[4 * kNumCardKinds + k] = static_cast<float>(summary.unseen_kind_count[at(k)]) * 0.2f;
  }

  const auto sp_me = summarize_player(d, perspective_player);
  const auto sp_op = summarize_player(d, opp);
  int off = 5 * kNumCardKinds;
  x[off++] = static_cast<float>(d.hand_count[at(perspective_player)]) / 10.0f;
  x[off++] = static_cast<float>(d.hand_count[at(opp)]) / 10.0f;
  x[off++] = static_cast<float>(summary.known_opp_count) / 10.0f;
  x[off++] = static_cast<float>(summary.unknown_opp_count) / 10.0f;
  x[off++] = static_cast<float>(d.clearing_count) / 10.0f;
  x[off++] = static_cast<float>(d.deck_size) / 143.0f;
  x[off++] = static_cast<float>(d.winter_revealed) / 3.0f;
  x[off++] = summary.prob_next_winter;
  x[off++] = static_cast<float>(d.cave_count[at(perspective_player)]) / 15.0f;
  x[off++] = static_cast<float>(d.cave_count[at(opp)]) / 15.0f;
  x[off++] = static_cast<float>(d.sapling_count[at(opp)]) / 5.0f;
  x[off++] = static_cast<float>(d.secret_cave_count[at(opp)]) / 5.0f;
  x[off++] = static_cast<float>(d.scores[at(perspective_player)] - d.scores[at(opp)]) / 100.0f;
  x[off++] = static_cast<float>(sp_me.tree_total) / 12.0f;
  x[off++] = static_cast<float>(sp_op.tree_total) / 12.0f;
  x[off++] = static_cast<float>(sp_op.shrub_total) / 6.0f;
  for (int i = 0; i < kNumTags && off < kFeatureDim; ++i) {
    x[off++] = static_cast<float>(sp_op.tag_counts[at(i)]) / 10.0f;
  }
  for (int i = 0; i < kNumTreeSyms && off < kFeatureDim; ++i) {
    x[off++] = static_cast<float>(sp_op.tree_sym_counts[at(i)]) / 8.0f;
  }

  // ---- Block 3: BGA Forest Shuffle Hand-Reading & Theme-Deduction Scalars (88 dims -> 928) ----
  // 1. Opponent open tree slot capacity, set diversity & engine state (12 dims)
  x[off++] = static_cast<float>(sp_op.open_top) / 10.0f;
  x[off++] = static_cast<float>(sp_op.open_bot) / 10.0f;
  x[off++] = static_cast<float>(sp_op.open_left) / 10.0f;
  x[off++] = static_cast<float>(sp_op.open_right) / 10.0f;
  x[off++] = static_cast<float>(sp_op.distinct_real_trees) / 10.0f;
  x[off++] = static_cast<float>(sp_op.distinct_plants) / 8.0f;
  x[off++] = static_cast<float>(sp_op.distinct_birds) / 10.0f;
  x[off++] = static_cast<float>(sp_op.distinct_bats) / 6.0f;
  x[off++] = static_cast<float>(sp_op.distinct_butterflies) / 7.0f;
  x[off++] = static_cast<float>(sp_op.full_4side_real_trees) / 6.0f;
  x[off++] = static_cast<float>(sp_op.active_mushrooms) / 4.0f;
  x[off++] = static_cast<float>(d.turn_number) / 60.0f;

  // 2. Opponent key combo-anchor species counts (16 dims — BGA theme magnets)
  x[off++] = static_cast<float>(sp_op.eff_tree_species[at(kSpBeech)]) / 6.0f;
  x[off++] = static_cast<float>(sp_op.eff_tree_species[at(kSpOak)]) / 6.0f;
  x[off++] = static_cast<float>(sp_op.eff_tree_species[at(kSpLinden)]) / 6.0f;
  x[off++] = static_cast<float>(sp_op.eff_tree_species[at(kSpHorseChestnut)]) / 6.0f;
  x[off++] = static_cast<float>(sp_op.eff_tree_species[at(kSpSilverFir)]) / 6.0f;
  x[off++] = static_cast<float>(sp_op.eff_tree_species[at(kSpSycamore)]) / 6.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpRoeDeer)]) / 5.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpRedDeer)]) / 5.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpFallowDeer)]) / 5.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpWolf)]) / 4.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpWildBoarFemale)]) / 3.0f;
  x[off++] = static_cast<float>(sp_op.squeakers_total) / 6.0f;
  x[off++] = static_cast<float>(sp_op.hares_total) / 8.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpGnat)] +
                                sp_op.species_counts[at(kSpMosquito)]) / 4.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpMole)]) / 3.0f;
  x[off++] = static_cast<float>(sp_op.species_counts[at(kSpBeechMarten)]) / 4.0f;

  // 3. Public tracker behavioral counts (8 dims)
  const auto* tr_ref = tr ? tr : &tmp_tracker;
  x[off++] = static_cast<float>(tr_ref->clearing_takes()[at(opp)]) / 20.0f;
  x[off++] = static_cast<float>(tr_ref->clearing_takes()[at(perspective_player)]) / 20.0f;
  x[off++] = static_cast<float>(tr_ref->deck_draws()[at(opp)]) / 40.0f;
  x[off++] = static_cast<float>(tr_ref->deck_draws()[at(perspective_player)]) / 40.0f;
  x[off++] = static_cast<float>(tr_ref->facedown_plays()[at(opp)]) / 6.0f;
  x[off++] = static_cast<float>(tr_ref->facedown_plays()[at(perspective_player)]) / 6.0f;
  x[off++] = static_cast<float>(tr_ref->paid_cards()[at(opp)]) / 30.0f;
  x[off++] = static_cast<float>(d.scores[at(opp)]) / 250.0f;

  // 4. Negative hand-reading tells: tags & tree syms opponent PAID away into clearing (24 dims)
  for (int i = 0; i < kNumTags; ++i) {
    x[off++] = std::min(1.5f, static_cast<float>(tr_ref->paid_tags()[at(opp)][at(i)]) / 8.0f);
  }
  for (int i = 0; i < kNumTreeSyms; ++i) {
    x[off++] = std::min(1.5f, static_cast<float>(tr_ref->paid_syms()[at(opp)][at(i)]) / 6.0f);
  }

  // 5. Positive hand-reading tells: tags & tree syms opponent DRAFTED from clearing (24 dims)
  for (int i = 0; i < kNumTags; ++i) {
    x[off++] = std::min(1.5f, static_cast<float>(tr_ref->taken_tags()[at(opp)][at(i)]) / 6.0f);
  }
  for (int i = 0; i < kNumTreeSyms; ++i) {
    x[off++] = std::min(1.5f, static_cast<float>(tr_ref->taken_syms()[at(opp)][at(i)]) / 5.0f);
  }

  // 6. Opponent known-hand unrealized VP & slot pressure summary (4 dims)
  float opp_known_vp = 0.0f;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_known_public[at(opp)][at(c)] != 1) continue;
    const int k = kPhysicalCards[at(c)].kind;
    if (k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    int best_v = estimate_marginal_vp(d, opp, ks.species[0], ks.tree_sym[0],
                                      card_side_slot(ks.type, 0));
    if (ks.type != kCardTree) {
      best_v = std::max(best_v, estimate_marginal_vp(d, opp, ks.species[1], ks.tree_sym[1],
                                                     card_side_slot(ks.type, 1)));
    }
    opp_known_vp += static_cast<float>(std::max(0, best_v));
  }
  x[off++] = std::min(2.0f, opp_known_vp / 40.0f);
  x[off++] = static_cast<float>(sp_me.open_top + sp_me.open_bot + sp_me.open_left + sp_me.open_right) / 25.0f;
  x[off++] = static_cast<float>(sp_op.open_top + sp_op.open_bot + sp_op.open_left + sp_op.open_right) / 25.0f;
  x[off++] = (d.hand_count[at(opp)] >= 8) ? 1.0f : 0.0f;

  if (off != kFeatureDim) {
    throw std::logic_error("forestshuffle belief extractor: feature dim mismatch");
  }
}

void ForestShuffleBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                                std::vector<std::vector<int>>* out_hand_counts,
                                                std::vector<int>* out_remaining,
                                                std::vector<int>* out_alive) const {
  const auto& d = checked_cast<ForestShuffleState>(truth_state).data;
  const int opp = 1 - observer;
  const UnseenPool u = collect_unseen_pool(d, observer);

  out_hand_counts->assign(1, std::vector<int>(at(kNumCards), 0));
  int held = 0;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(opp)][at(c)] == 1 && u.in_pool[at(c)]) {
      (*out_hand_counts)[0][at(c)] = 1;
      ++held;
    }
  }
  out_remaining->assign(at(kNumCards), 0);
  for (int c : u.pool_non_winter) (*out_remaining)[at(c)] = 1;
  out_alive->assign(1, held > 0 ? 1 : 0);
}

}  // namespace board_ai::forestshuffle
