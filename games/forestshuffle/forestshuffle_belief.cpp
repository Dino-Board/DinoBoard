#include "forestshuffle_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "forestshuffle_realizability.h"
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

void ForestShuffleBeliefTracker::reset() {
  clearing_takes_.fill(0);
  deck_draws_.fill(0);
  facedown_plays_.fill(0);
  paid_cards_.fill(0);
  event_clock_ = 0;
  recent_count_.fill(0);
  for (int p = 0; p < kNumPlayers; ++p) {
    paid_tags_[at(p)].fill(0);
    paid_syms_[at(p)].fill(0);
    taken_tags_[at(p)].fill(0);
    taken_syms_[at(p)].fill(0);
    kind_taken_open_[at(p)].fill(0);
    kind_last_take_ply_[at(p)].fill(-1);
    kind_paid_count_[at(p)].fill(0);
    kind_played_count_[at(p)].fill(0);
    unknown_draw_plies_[at(p)].assign(at(kStartHandSize), 0);
    recent_events_[at(p)].fill(TacticalEvent{});
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  samples_stamp_ = {};
  sampled_unknown_kind_exp_.fill(0.0f);
}

void ForestShuffleBeliefTracker::push_recent_event(int p, int evt_kind, int card_kind,
                                                   int aux_arg) noexcept {
  if (p < 0 || p >= kNumPlayers) return;
  auto& buf = recent_events_[at(p)];
  const int n = std::min(kMaxRecentEvents - 1, recent_count_[at(p)]);
  for (int i = n; i > 0; --i) {
    buf[at(i)] = buf[at(i - 1)];
  }
  buf[0] = TacticalEvent{evt_kind, event_clock_, card_kind, aux_arg};
  recent_count_[at(p)] = std::min(kMaxRecentEvents, recent_count_[at(p)] + 1);
}

void ForestShuffleBeliefTracker::consume_unknown_ledger(int p, bool oldest_first) noexcept {
  if (p < 0 || p >= kNumPlayers) return;
  auto& vec = unknown_draw_plies_[at(p)];
  if (vec.empty()) return;
  if (oldest_first) {
    vec.erase(vec.begin());
  } else {
    const std::size_t mid = vec.size() / 2;
    vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(mid));
  }
}

void ForestShuffleBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  reset();
  if (auto* s0 = dynamic_cast<ForestShuffleState*>(&state)) {
    for (int p = 0; p < kNumPlayers; ++p) {
      const int init_hc = std::clamp(static_cast<int>(s0->data.hand_count[at(p)]), 0, kMaxHeldLedger);
      unknown_draw_plies_[at(p)].assign(at(init_hc), 0);
    }
  }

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

  // V2 optional public-memory fields (gracefully tolerated if absent or truncated in V1 payloads).
  if (auto it = payload.find("event_clock"); it != payload.end()) {
    if (it->second.type() == typeid(int)) {
      event_clock_ = std::max(0, std::any_cast<int>(it->second));
    } else {
      const auto v = any_int_list(it->second, "forestshuffle event_clock");
      if (!v.empty()) event_clock_ = std::max(0, v[0]);
    }
  }
  load_2d("kind_taken_open", kind_taken_open_, kNumCardKinds);
  load_2d("kind_last_take_ply", kind_last_take_ply_, kNumCardKinds);
  load_2d("kind_paid_count", kind_paid_count_, kNumCardKinds);
  load_2d("kind_played_count", kind_played_count_, kNumCardKinds);
  for (int p = 0; p < kNumPlayers; ++p) {
    const std::string key = (p == 0) ? "unknown_draw_plies_p0" : "unknown_draw_plies_p1";
    if (auto it = payload.find(key); it != payload.end()) {
      auto v = any_int_list(it->second, key.c_str());
      if (static_cast<int>(v.size()) > kMaxHeldLedger) {
        v.erase(v.begin(), v.end() - kMaxHeldLedger);
      }
      unknown_draw_plies_[at(p)] = std::move(v);
    }
  }
  if (auto it = payload.find("recent_counts"); it != payload.end()) {
    const auto v = any_int_list(it->second, "forestshuffle recent_counts");
    for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) {
      recent_count_[at(p)] = std::clamp(v[at(p)], 0, kMaxRecentEvents);
    }
  }
  if (auto it = payload.find("recent_events"); it != payload.end()) {
    const auto v = any_int_list(it->second, "forestshuffle recent_events");
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int r = 0; r < kMaxRecentEvents; ++r) {
        const int base = (p * kMaxRecentEvents + r) * 4;
        if (base + 3 < static_cast<int>(v.size())) {
          recent_events_[at(p)][at(r)] = TacticalEvent{
              v[at(base)], v[at(base + 1)], v[at(base + 2)], v[at(base + 3)]};
        }
      }
    }
  }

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
  AnyMap out = serialize();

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
  event_clock_++;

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
    int ck = -1;
    if (auto ik = payload.find("card_kind"); ik != payload.end() && ik->second.type() == typeid(int)) {
      ck = std::any_cast<int>(ik->second);
    }

    if (kind == "take_clearing") {
      clearing_takes_[at(p)]++;
      if (ck >= 0 && ck < kNumCardKinds) {
        accum_kind(ck, taken_tags_[at(p)], taken_syms_[at(p)]);
        kind_taken_open_[at(p)][at(ck)]++;
        kind_last_take_ply_[at(p)][at(ck)] = event_clock_;
      }
      push_recent_event(p, kEvtTakeClearing, ck, -1);
    } else if (kind == "pay_card") {
      paid_cards_[at(p)]++;
      int tk = -1;
      if (auto itk = payload.find("target_kind"); itk != payload.end() && itk->second.type() == typeid(int)) {
        tk = std::any_cast<int>(itk->second);
      }
      if (ck >= 0 && ck < kNumCardKinds) {
        accum_kind(ck, paid_tags_[at(p)], paid_syms_[at(p)]);
        kind_paid_count_[at(p)][at(ck)]++;
        if (kind_taken_open_[at(p)][at(ck)] > 0) {
          kind_taken_open_[at(p)][at(ck)]--;
          if (kind_taken_open_[at(p)][at(ck)] == 0) {
            kind_last_take_ply_[at(p)][at(ck)] = -1;
          }
        } else {
          consume_unknown_ledger(p, /*oldest_first=*/false);
        }
      } else {
        consume_unknown_ledger(p, /*oldest_first=*/false);
      }
      push_recent_event(p, kEvtPayCard, ck, tk);
    } else if (kind == "play_card") {
      int side = -1;
      if (auto isd = payload.find("side"); isd != payload.end() && isd->second.type() == typeid(int)) {
        side = std::any_cast<int>(isd->second);
      }
      if (ck >= 0 && ck < kNumCardKinds) {
        kind_played_count_[at(p)][at(ck)]++;
        if (kind_taken_open_[at(p)][at(ck)] > 0) {
          kind_taken_open_[at(p)][at(ck)]--;
          if (kind_taken_open_[at(p)][at(ck)] == 0) {
            kind_last_take_ply_[at(p)][at(ck)] = -1;
          }
        } else {
          consume_unknown_ledger(p, /*oldest_first=*/true);
        }
      } else {
        consume_unknown_ledger(p, /*oldest_first=*/true);
      }
      push_recent_event(p, kEvtPlayCard, ck, side);
    } else if (kind == "draw_deck") {
      deck_draws_[at(p)]++;
      auto& vec = unknown_draw_plies_[at(p)];
      if (static_cast<int>(vec.size()) >= kMaxHeldLedger) {
        vec.erase(vec.begin());
      }
      vec.push_back(event_clock_);
      push_recent_event(p, kEvtDrawDeck, -1, -1);
    } else if (kind == "facedown_play") {
      facedown_plays_[at(p)]++;
      consume_unknown_ledger(p, /*oldest_first=*/false);
      push_recent_event(p, kEvtFacedownPlay, -1, -1);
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

  // V2 public-memory fields (all packed as std::vector<int> for uniform C++/Python AnyMap IO).
  m["event_clock"] = std::any(std::vector<int>{event_clock_});
  ser_2d("kind_taken_open", kind_taken_open_, kNumCardKinds);
  ser_2d("kind_last_take_ply", kind_last_take_ply_, kNumCardKinds);
  ser_2d("kind_paid_count", kind_paid_count_, kNumCardKinds);
  ser_2d("kind_played_count", kind_played_count_, kNumCardKinds);
  m["unknown_draw_plies_p0"] = std::any(unknown_draw_plies_[0]);
  m["unknown_draw_plies_p1"] = std::any(unknown_draw_plies_[1]);
  m["recent_counts"] = std::any(std::vector<int>{recent_count_[0], recent_count_[1]});
  std::vector<int> rec_flat;
  rec_flat.reserve(static_cast<std::size_t>(kNumPlayers * kMaxRecentEvents * 4));
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int r = 0; r < kMaxRecentEvents; ++r) {
      const auto& ev = recent_events_[at(p)][at(r)];
      rec_flat.push_back(ev.evt_kind);
      rec_flat.push_back(ev.ply);
      rec_flat.push_back(ev.card_kind);
      rec_flat.push_back(ev.aux_arg);
    }
  }
  m["recent_events"] = std::any(std::move(rec_flat));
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

void ForestShuffleBeliefFeatureExtractorV1::extract(const IGameState& masked_state,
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

namespace {

constexpr int kTokDim = ForestShuffleBeliefFeatureExtractor::kTokenDim;

inline float clamp_f(float v, float lo = -10.0f, float hi = 10.0f) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0f;
}

inline bool belief_has_play_again(int sp) noexcept {
  return sp == kSpEurasianJay || sp == kSpCapraIbex || sp == kSpEuropeanBison ||
         sp == kSpBarnOwl || sp == kSpDouglasFir || sp == kSpOak || sp == kSpWolf ||
         sp == kSpCommonNightingale || sp == kSpEuropeanPolecat ||
         sp == kSpEuropeanWaterVole || sp == kSpBrownBear;
}

inline void write_kind_syms_and_tags(float* dst_syms, float* dst_tags, const CardKindSpec& ks) noexcept {
  const int ns = (ks.type == kCardTree) ? 1 : 2;
  std::uint16_t tags = 0;
  for (int s = 0; s < ns; ++s) {
    const int sym = ks.tree_sym[s];
    if (sym >= 0 && sym < kNumTreeSyms && dst_syms) dst_syms[sym] = 1.0f;
    const int sp = ks.species[s];
    if (sp >= 0 && sp < kNumSpecies) tags |= kSpeciesSpecs[at(sp)].tags;
  }
  if (dst_tags) {
    for (int tg = 0; tg < kNumTags; ++tg) {
      if (tags & (1u << tg)) dst_tags[tg] = 1.0f;
    }
  }
}

void fill_card_belief_tokens(float* x, const ForestShuffleData& d, int persp,
                             const PlayerSummary& sp_me, const PlayerSummary& sp_op,
                             const UnseenPool& u, const ForestShuffleBeliefSummary& sum,
                             const ForestShuffleBeliefTracker* tr) {
  const int opp = 1 - persp;
  const bool has_alp = (d.has_alpine != 0), has_wdl = (d.has_woodland != 0);
  std::array<std::uint8_t, kNumCards> in_me_secret{}, on_board_pub{};
  for (int c = 0; c < kNumCards; ++c) {
    if (d.hand_cards[at(persp)][at(c)] == 1 || d.cave_secret[at(persp)][at(c)] == 1) in_me_secret[at(c)] = 1;
    if (d.cave_public[0][at(c)] == 1 || d.cave_public[1][at(c)] == 1) on_board_pub[at(c)] = 1;
  }
  if (d.pending_card_id >= 0 && d.pending_card_id < kNumCards) on_board_pub[at(d.pending_card_id)] = 1;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int t = 0; t < d.tree_count[at(p)]; ++t) {
      const int fc = d.tree_faceup_card[at(p)][at(t)];
      if (fc >= 0 && fc < kNumCards) on_board_pub[at(fc)] = 1;
      if (p == persp) {
        const int sc = d.tree_sapling_card[at(p)][at(t)];
        if (sc >= 0 && sc < kNumCards) in_me_secret[at(sc)] = 1;
      }
      for (int i = 0; i < d.slot_top_count[at(p)][at(t)]; ++i) on_board_pub[at(d.slot_top_cards[at(p)][at(t)][at(i)])] = 1;
      for (int i = 0; i < d.slot_bot_count[at(p)][at(t)]; ++i) on_board_pub[at(d.slot_bot_cards[at(p)][at(t)][at(i)])] = 1;
      for (int i = 0; i < d.slot_left_count[at(p)][at(t)]; ++i) on_board_pub[at(d.slot_left_cards[at(p)][at(t)][at(i)])] = 1;
      for (int i = 0; i < d.slot_right_count[at(p)][at(t)]; ++i) on_board_pub[at(d.slot_right_cards[at(p)][at(t)][at(i)])] = 1;
    }
  }
  std::array<float, kNumCardKinds> opp_vp{}, me_vp{}, opp_place{}, opp_afford{};
  for (int k = 0; k < kNumCardKinds; ++k) {
    const auto& ks = kCardKindSpecs[at(k)];
    const int ns = (ks.type == kCardTree) ? 1 : 2;
    float ov = -100.0f, mv = -100.0f;
    int min_cost = 99;
    bool ok = (ks.type == kCardTree);
    for (int s = 0; s < ns; ++s) {
      const int sp = ks.species[s];
      if (sp < 0) continue;
      const SlotPos sl = card_side_slot(ks.type, s);
      if (ks.type == kCardTree || has_eligible_tree(d, opp, sp, sl)) ok = true;
      min_cost = std::min(min_cost, static_cast<int>(kSpeciesSpecs[at(sp)].cost));
      ov = std::max(ov, bidirectional_marginal_vp(d, opp, sp_op, sp_me, sp, ks.tree_sym[s], -1, sl));
      mv = std::max(mv, bidirectional_marginal_vp(d, persp, sp_me, sp_op, sp, ks.tree_sym[s], -1, sl));
    }
    opp_vp[at(k)] = clamp_f(ov / 20.0f, -1.0f, 2.0f);
    me_vp[at(k)] = clamp_f(mv / 20.0f, -1.0f, 2.0f);
    opp_place[at(k)] = ok ? 1.0f : 0.0f;
    opp_afford[at(k)] = (d.hand_count[at(opp)] - 1 >= min_cost) ? 1.0f : 0.0f;
  }
  for (int c = 0; c < kNumCards; ++c) {
    float* f = x + c * kTokDim;
    const int k = kPhysicalCards[at(c)].kind;
    if (!is_card_active_in_mode(c, has_alp, has_wdl) || is_winter_card(c) || k < 0) continue;
    const auto& ks = kCardKindSpecs[at(k)];
    f[0] = 1.0f;
    f[1] = (ks.type == kCardTree) ? 1.0f : 0.0f;
    f[2] = (ks.type == kCardHorizontal) ? 1.0f : 0.0f;
    f[3] = (ks.type == kCardVertical) ? 1.0f : 0.0f;
    f[4] = is_alpine_card(c) ? 1.0f : 0.0f;
    f[5] = is_woodland_card(c) ? 1.0f : 0.0f;
    write_kind_syms_and_tags(f + 6, f + 16, ks);
    const int sp0 = ks.species[0], sp1 = ks.species[1];
    f[30] = (sp0 >= 0) ? clamp_f(static_cast<float>(kSpeciesSpecs[at(sp0)].cost) / 3.0f, 0.0f, 1.5f) : 0.0f;
    f[31] = (ks.type != kCardTree && sp1 >= 0) ? clamp_f(static_cast<float>(kSpeciesSpecs[at(sp1)].cost) / 3.0f, 0.0f, 1.5f) : 0.0f;
    f[32] = (belief_has_play_again(sp0) || belief_has_play_again(sp1)) ? 1.0f : 0.0f;
    f[33] = (is_shrub_species(sp0) || is_mushroom_species(sp0) ||
             is_shrub_species(sp1) || is_mushroom_species(sp1)) ? 1.0f : 0.0f;
    f[34] = u.in_pool[at(c)] ? 1.0f : 0.0f;
    f[35] = in_me_secret[at(c)] ? 1.0f : 0.0f;
    f[36] = (d.clearing[at(c)] == 1) ? 1.0f : 0.0f;
    f[37] = (d.discard_public[at(c)] == 1) ? 1.0f : 0.0f;
    f[38] = on_board_pub[at(c)] ? 1.0f : 0.0f;
    f[39] = (d.hand_known_public[at(opp)][at(c)] == 1) ? 1.0f : 0.0f;
    f[40] = (d.hand_maybe_facedown[at(opp)][at(c)] == 1) ? 1.0f : 0.0f;
    f[41] = opp_vp[at(k)];
    f[42] = opp_place[at(k)];
    f[43] = opp_afford[at(k)];
    f[44] = me_vp[at(k)];
    if (tr->kind_taken_open(opp, k) > 0) {
      const int age = std::max(0, tr->event_clock() - tr->kind_last_take_ply(opp, k));
      f[45] = clamp_f(1.0f / (1.0f + static_cast<float>(age)), 0.0f, 1.0f);
    }
    f[46] = clamp_f(static_cast<float>(tr->kind_paid_count(opp, k)) / 3.0f, 0.0f, 1.5f);
    f[47] = clamp_f(static_cast<float>(sum.unseen_kind_count[at(k)]) / 4.0f, 0.0f, 1.5f);
  }
}

void fill_player_ctx_token(float* t, const ForestShuffleData& d, int p, const PlayerSummary& s,
                           int known_cnt, int unknown_cnt) {
  t[0] = clamp_f(static_cast<float>(d.hand_count[at(p)]) / 10.0f);
  t[1] = clamp_f(static_cast<float>(known_cnt) / 10.0f);
  t[2] = clamp_f(static_cast<float>(unknown_cnt) / 10.0f);
  t[3] = clamp_f(static_cast<float>(d.scores[at(p)]) / 250.0f);
  t[4] = clamp_f(static_cast<float>(d.scores[at(p)] - d.scores[at(1 - p)]) / 100.0f);
  t[5] = clamp_f(static_cast<float>(d.cave_count[at(p)]) / 15.0f);
  t[6] = clamp_f(static_cast<float>(d.sapling_count[at(p)]) / 5.0f);
  t[7] = clamp_f(static_cast<float>(d.secret_cave_count[at(p)]) / 5.0f);
  t[8] = clamp_f(static_cast<float>(s.effective_trees) / 12.0f);
  t[9] = clamp_f(static_cast<float>(s.shrub_total) / 6.0f);
  t[10] = clamp_f(static_cast<float>(s.distinct_real_trees) / 10.0f);
  t[11] = clamp_f(static_cast<float>(s.distinct_plants) / 8.0f);
  t[12] = clamp_f(static_cast<float>(s.distinct_birds) / 10.0f);
  t[13] = clamp_f(static_cast<float>(s.distinct_bats) / 6.0f);
  t[14] = clamp_f(static_cast<float>(s.distinct_butterflies) / 7.0f);
  t[15] = clamp_f(static_cast<float>(s.full_4side_real_trees) / 6.0f);
  t[16] = clamp_f(static_cast<float>(s.safe_open_top) / 10.0f);
  t[17] = clamp_f(static_cast<float>(s.safe_open_bot) / 10.0f);
  t[18] = clamp_f(static_cast<float>(s.safe_open_left) / 10.0f);
  t[19] = clamp_f(static_cast<float>(s.safe_open_right) / 10.0f);
  t[20] = clamp_f(static_cast<float>(s.polecat_solo_trees) / 4.0f);
  t[21] = clamp_f(static_cast<float>(s.active_mushrooms) / 4.0f);
  t[22] = clamp_f(static_cast<float>(s.active_draw_engines) / 4.0f);
  t[23] = clamp_f(static_cast<float>(compute_turn_budget(d, p).rem_turns) / 20.0f);
  for (int i = 0; i < kNumRealTrees; ++i) t[24 + i] = clamp_f(static_cast<float>(s.eff_tree_species[at(i)]) / 5.0f);
  for (int i = 0; i < kNumTags; ++i) t[34 + i] = clamp_f(static_cast<float>(s.tag_counts[at(i)]) / 10.0f);
}

void fill_ctx_global_player_tokens(float* x, const ForestShuffleData& d, int persp,
                                   const PlayerSummary& sp_me, const PlayerSummary& sp_op,
                                   const ForestShuffleBeliefSummary& sum,
                                   const ForestShuffleBeliefTracker* tr) {
  const int opp = 1 - persp;
  float* t233 = x + 233 * kTokDim;
  const int w1_idx = d.winter1_deck_idx();
  const float pool_sz = static_cast<float>(std::max(1, d.playable_pool_size()));
  const float rem_setup = static_cast<float>(d.removed_at_setup());
  t233[0] = clamp_f(static_cast<float>(d.turn_number) / 60.0f);
  t233[1] = clamp_f(static_cast<float>(d.deck_size) / 143.0f);
  t233[2] = clamp_f(static_cast<float>(d.winter_revealed) / 3.0f);
  t233[3] = clamp_f(sum.prob_next_winter, 0.0f, 1.0f);
  t233[4] = clamp_f(hypergeom_winter_end_prob(d.deck_size, d.winter_revealed, 1, w1_idx), 0.0f, 1.0f);
  t233[5] = clamp_f(hypergeom_winter_end_prob(d.deck_size, d.winter_revealed, 2, w1_idx), 0.0f, 1.0f);
  t233[6] = clamp_f(hypergeom_winter_end_prob(d.deck_size, d.winter_revealed, 4, w1_idx), 0.0f, 1.0f);
  t233[7] = clamp_f(static_cast<float>(d.clearing_count) / 10.0f);
  t233[8] = (d.has_alpine != 0) ? 1.0f : 0.0f;
  t233[9] = (d.has_woodland != 0) ? 1.0f : 0.0f;
  t233[10] = clamp_f((pool_sz - rem_setup) / pool_sz, 0.0f, 1.0f);
  t233[11] = clamp_f(rem_setup / 90.0f);
  if (d.phase >= 0 && d.phase < 9) t233[12 + d.phase] = 1.0f;
  t233[21] = (d.current_player == opp) ? 1.0f : 0.0f;
  t233[22] = clamp_f(static_cast<float>(d.pending_pay_left) / 3.0f);
  t233[23] = clamp_f(static_cast<float>(sum.unseen_non_winter) / 230.0f);
  t233[24] = clamp_f(static_cast<float>(sum.unknown_opp_count) / 10.0f);
  t233[25] = clamp_f(static_cast<float>(sum.maybe_facedown_opp_count) / 10.0f);
  t233[26] = clamp_f(static_cast<float>(sum.pure_unknown_opp_count) / 10.0f);
  if (d.pending_card_kind >= 0 && d.pending_card_kind < kNumCardKinds) {
    t233[27] = 1.0f;
    write_kind_syms_and_tags(t233 + 28, nullptr, kCardKindSpecs[at(d.pending_card_kind)]);
    const auto& pks = kCardKindSpecs[at(d.pending_card_kind)];
    std::uint16_t ptags = 0;
    for (int s = 0; s < (pks.type == kCardTree ? 1 : 2); ++s) {
      if (pks.species[s] >= 0) ptags |= kSpeciesSpecs[at(pks.species[s])].tags;
    }
    for (int tg = 0; tg < 10; ++tg) {
      if (ptags & (1u << tg)) t233[38 + tg] = 1.0f;
    }
  }

  fill_player_ctx_token(x + 234 * kTokDim, d, opp, sp_op, sum.known_opp_count, sum.unknown_opp_count);
  fill_player_ctx_token(x + 235 * kTokDim, d, persp, sp_me, d.hand_count[at(persp)], 0);

  float* t236 = x + 236 * kTokDim;
  for (int i = 0; i < kNumTags; ++i) t236[i] = clamp_f(static_cast<float>(sp_op.tag_counts[at(i)]) / 10.0f);
  for (int i = 0; i < kNumTreeSyms; ++i) t236[14 + i] = clamp_f(static_cast<float>(sp_op.tree_sym_counts[at(i)]) / 8.0f);
  t236[24] = clamp_f(static_cast<float>(tr->clearing_takes()[at(opp)]) / 20.0f);
  t236[25] = clamp_f(static_cast<float>(tr->deck_draws()[at(opp)]) / 40.0f);
  t236[26] = clamp_f(static_cast<float>(tr->facedown_plays()[at(opp)]) / 6.0f);
  t236[27] = clamp_f(static_cast<float>(tr->paid_cards()[at(opp)]) / 30.0f);
  t236[28] = clamp_f(static_cast<float>(tr->clearing_takes()[at(persp)]) / 20.0f);
  t236[29] = clamp_f(static_cast<float>(tr->deck_draws()[at(persp)]) / 40.0f);
  t236[30] = clamp_f(static_cast<float>(tr->facedown_plays()[at(persp)]) / 6.0f);
  t236[31] = clamp_f(static_cast<float>(tr->paid_cards()[at(persp)]) / 30.0f);
  for (int i = 0; i < 8; ++i) t236[32 + i] = clamp_f(static_cast<float>(sp_op.draw_engines[at(i)]) / 2.0f);
  t236[40] = clamp_f(static_cast<float>(sp_op.open_top) / 10.0f);
  t236[41] = clamp_f(static_cast<float>(sp_op.open_bot) / 10.0f);
  t236[42] = clamp_f(static_cast<float>(sp_op.open_left) / 10.0f);
  t236[43] = clamp_f(static_cast<float>(sp_op.open_right) / 10.0f);
  t236[44] = clamp_f(static_cast<float>(sp_op.pairable_toad_slots) / 4.0f);
  t236[45] = clamp_f(static_cast<float>(sp_op.bat_real_trees_open_l) / 3.0f);
  t236[46] = clamp_f(static_cast<float>(sp_op.bat_real_trees_open_r) / 3.0f);
  t236[47] = clamp_f(static_cast<float>(sp_op.urtica_bfly_top_trees) / 3.0f);

  float* t237 = x + 237 * kTokDim;
  for (int i = 0; i < kNumTags; ++i) t237[i] = clamp_f(static_cast<float>(tr->paid_tags()[at(opp)][at(i)]) / 8.0f);
  for (int i = 0; i < kNumTreeSyms; ++i) t237[14 + i] = clamp_f(static_cast<float>(tr->paid_syms()[at(opp)][at(i)]) / 6.0f);
  for (int i = 0; i < kNumTags; ++i) t237[24 + i] = clamp_f(static_cast<float>(tr->taken_tags()[at(opp)][at(i)]) / 6.0f);
  for (int i = 0; i < kNumTreeSyms; ++i) t237[38 + i] = clamp_f(static_cast<float>(tr->taken_syms()[at(opp)][at(i)]) / 5.0f);
}

void fill_anchor_species(float* dst, const PlayerSummary& s) noexcept {
  dst[0] = clamp_f(static_cast<float>(s.eff_tree_species[at(kSpBeech)]) / 6.0f);
  dst[1] = clamp_f(static_cast<float>(s.eff_tree_species[at(kSpOak)]) / 6.0f);
  dst[2] = clamp_f(static_cast<float>(s.eff_tree_species[at(kSpLinden)]) / 6.0f);
  dst[3] = clamp_f(static_cast<float>(s.eff_tree_species[at(kSpHorseChestnut)]) / 6.0f);
  dst[4] = clamp_f(static_cast<float>(s.eff_tree_species[at(kSpSilverFir)]) / 6.0f);
  dst[5] = clamp_f(static_cast<float>(s.eff_tree_species[at(kSpSycamore)]) / 6.0f);
  dst[6] = clamp_f(static_cast<float>(s.species_counts[at(kSpRoeDeer)]) / 5.0f);
  dst[7] = clamp_f(static_cast<float>(s.species_counts[at(kSpRedDeer)]) / 5.0f);
  dst[8] = clamp_f(static_cast<float>(s.species_counts[at(kSpFallowDeer)]) / 5.0f);
  dst[9] = clamp_f(static_cast<float>(s.species_counts[at(kSpWolf)]) / 4.0f);
  dst[10] = clamp_f(static_cast<float>(s.species_counts[at(kSpWildBoarFemale)]) / 3.0f);
  dst[11] = clamp_f(static_cast<float>(s.squeakers_total) / 6.0f);
  dst[12] = clamp_f(static_cast<float>(s.hares_total) / 8.0f);
  dst[13] = clamp_f(static_cast<float>(s.species_counts[at(kSpGnat)] + s.species_counts[at(kSpMosquito)]) / 4.0f);
  dst[14] = clamp_f(static_cast<float>(s.species_counts[at(kSpMole)]) / 3.0f);
  dst[15] = clamp_f(static_cast<float>(s.species_counts[at(kSpBeechMarten)]) / 4.0f);
}

void fill_ctx_memory_tokens(float* x, int opp, const PlayerSummary& sp_me, const PlayerSummary& sp_op,
                            const ForestShuffleBeliefSummary& sum, const ForestShuffleBeliefTracker* tr) {
  float* t238 = x + 238 * kTokDim;
  const auto& ledger = tr->unknown_draw_plies(opp);
  const int n_led = static_cast<int>(ledger.size());
  int b[4] = {0, 0, 0, 0}, sum_age = 0, max_age = 0;
  for (int ply : ledger) {
    const int age = std::max(0, tr->event_clock() - ply);
    sum_age += age;
    max_age = std::max(max_age, age);
    if (age <= 2) b[0]++;
    else if (age <= 6) b[1]++;
    else if (age <= 12) b[2]++;
    else b[3]++;
  }
  const float inv_led = 1.0f / static_cast<float>(std::max(1, n_led));
  for (int i = 0; i < 4; ++i) t238[i] = clamp_f(static_cast<float>(b[i]) * inv_led, 0.0f, 1.0f);
  t238[4] = clamp_f(static_cast<float>(sum_age) * inv_led / 20.0f, 0.0f, 2.0f);
  t238[5] = clamp_f(static_cast<float>(max_age) / 30.0f, 0.0f, 2.0f);
  t238[6] = clamp_f(static_cast<float>(n_led) / static_cast<float>(std::max(1, sum.unknown_opp_count)), 0.0f, 2.0f);
  t238[7] = clamp_f(sum.maybe_alive_prob, 0.0f, 1.0f);
  fill_anchor_species(t238 + 8, sp_op);
  fill_anchor_species(t238 + 24, sp_me);
  for (int i = 0; i < 8; ++i) t238[40 + i] = clamp_f(static_cast<float>(sp_me.draw_engines[at(i)]) / 2.0f);

  for (int r = 0; r < ForestShuffleBeliefTracker::kMaxRecentEvents && r < 9; ++r) {
    const auto ev = tr->recent_event(opp, r);
    if (ev.evt_kind <= ForestShuffleBeliefTracker::kEvtNone ||
        ev.evt_kind > ForestShuffleBeliefTracker::kEvtFacedownPlay) continue;
    float* t = x + (239 + r) * kTokDim;
    t[ev.evt_kind - 1] = 1.0f;
    t[5] = clamp_f(static_cast<float>(std::max(0, tr->event_clock() - ev.ply)) / 30.0f, 0.0f, 2.0f);
    if (ev.card_kind >= 0 && ev.card_kind < kNumCardKinds) {
      const auto& ks = kCardKindSpecs[at(ev.card_kind)];
      if (ks.type >= kCardTree && ks.type <= kCardVertical) t[6 + ks.type] = 1.0f;
      write_kind_syms_and_tags(t + 9, t + 19, ks);
      const int sp0 = ks.species[0], sp1 = ks.species[1];
      int mc = (sp0 >= 0) ? kSpeciesSpecs[at(sp0)].cost : 0;
      if (ks.type != kCardTree && sp1 >= 0) mc = std::min(mc, static_cast<int>(kSpeciesSpecs[at(sp1)].cost));
      t[33] = clamp_f(static_cast<float>(mc) / 3.0f, 0.0f, 1.5f);
      t[34] = (is_shrub_species(sp0) || is_shrub_species(sp1)) ? 1.0f : 0.0f;
    }
    if (ev.evt_kind == ForestShuffleBeliefTracker::kEvtPayCard &&
        ev.aux_arg >= 0 && ev.aux_arg < kNumCardKinds) {
      const auto& tks = kCardKindSpecs[at(ev.aux_arg)];
      if (tks.type >= kCardTree && tks.type <= kCardVertical) t[35 + tks.type] = 1.0f;
      write_kind_syms_and_tags(t + 38, nullptr, tks);
    } else if (ev.evt_kind == ForestShuffleBeliefTracker::kEvtPlayCard &&
               (ev.aux_arg == 0 || ev.aux_arg == 1)) {
      t[35 + ev.aux_arg] = 1.0f;
    }
  }
}

}  // namespace

void ForestShuffleBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                                  int perspective_player,
                                                  const IBeliefTracker* tracker,
                                                  std::vector<float>* out) const {
  out->assign(at(kFeatureDim), 0.0f);
  const auto& d = checked_cast<ForestShuffleState>(masked_state).data;
  const int opp = 1 - perspective_player;
  ForestShuffleBeliefTracker tmp_tracker;
  const auto* tr = dynamic_cast<const ForestShuffleBeliefTracker*>(tracker);
  const auto* tr_ref = tr ? tr : &tmp_tracker;
  const auto sum = tr_ref->summarize(d, perspective_player);
  const UnseenPool u = collect_unseen_pool(d, perspective_player);
  const auto sp_me = summarize_player(d, perspective_player);
  const auto sp_op = summarize_player(d, opp);
  fill_card_belief_tokens(out->data(), d, perspective_player, sp_me, sp_op, u, sum, tr_ref);
  fill_ctx_global_player_tokens(out->data(), d, perspective_player, sp_me, sp_op, sum, tr_ref);
  fill_ctx_memory_tokens(out->data(), opp, sp_me, sp_op, sum, tr_ref);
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
