#include "brass_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "brass_rules.h"

namespace board_ai::brass {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

int get_int_or(const AnyMap& m, const char* key, int fallback) {
  const auto it = m.find(key);
  if (it == m.end()) return fallback;
  if (it->second.type() == typeid(int)) return std::any_cast<int>(it->second);
  return fallback;
}

}  // namespace

HiddenInfo compute_hidden_info(const BrassState& state, int observer) {
  const auto& d = state.data;
  HiddenInfo h;
  for (int c = 0; c < kDeckSize; ++c) {
    const bool in_discard = (d.public_discard[at(c)] == 1);
    const bool in_my_hand = (observer >= 0 && observer < kNumPlayers && d.hand_cards[at(observer)][at(c)] == 1);
    h.seen[at(c)] = in_discard || in_my_hand;
  }
  const int opp = 1 - observer;
  h.opp_hidden_count = d.non_wild_hand_count(opp);
  h.deck_size = d.deck_size;
  h.face_down_count = d.has_face_down_discard ? kNumPlayers : 0;
  return h;
}

void BrassBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  mem_ = EraMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (perspective < 0 || perspective >= kNumPlayers) return;
  auto* s = dynamic_cast<BrassState*>(&state);
  if (!s) return;
  const auto it = payload.find("own_hand");
  if (it == payload.end() || it->second.type() != typeid(std::vector<int>)) return;
  const auto& cards = std::any_cast<const std::vector<int>&>(it->second);
  s->data.hand_cards[at(perspective)].fill(0);
  for (int c : cards) {
    if (c >= 0 && c < kDeckSize) s->data.hand_cards[at(perspective)][at(c)] = 1;
  }
}

AnyMap BrassBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out;
  if (perspective < 0 || perspective >= kNumPlayers) return out;
  const auto& s = checked_cast<BrassState>(gt_state);
  std::vector<int> own;
  own.reserve(kHandSize);
  for (int c = 0; c < kDeckSize; ++c) {
    if (s.data.hand_cards[at(perspective)][at(c)] == 1) own.push_back(c);
  }
  out["own_hand"] = std::any(std::move(own));
  return out;
}

void BrassBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                              const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  for (const auto& ev : events) {
    if (ev.first == "era_changed") {
      mem_ = EraMemory{};
      continue;
    }
    if (ev.first == "card_action") {
      const int p = get_int_or(ev.second, "actor", -1);
      const int round = get_int_or(ev.second, "round", 0);
      const int akind = get_int_or(ev.second, "action_kind", -1);
      const int ckind = get_int_or(ev.second, "card_kind", -1);
      const int tloc = get_int_or(ev.second, "target_loc", -1);
      const int tind = get_int_or(ev.second, "target_ind", -1);
      const int in_net = get_int_or(ev.second, "in_network", 0);
      const int money_b = get_int_or(ev.second, "money_before", 0);
      const int open_mask = get_int_or(ev.second, "open_towns_mask", 0);
      if (p < 0 || p >= kNumPlayers || ckind < 0 || ckind >= kNumCardKinds) continue;

      if (akind == kActBuild) {
        if (mem_.build_played[at(p)][at(ckind)] < 100) mem_.build_played[at(p)][at(ckind)] += 1;
      } else if (akind == kActScout) {
        if (mem_.scout_discarded[at(p)][at(ckind)] < 100) mem_.scout_discarded[at(p)][at(ckind)] += 1;
      } else {
        if (mem_.fuel_discarded[at(p)][at(ckind)] < 100) mem_.fuel_discarded[at(p)][at(ckind)] += 1;
      }

      // Negative evidence: if actor had plenty of cash (>= 14) and chose Pass/Loan/Develop/Network/Scout
      // while location-card towns had open slots, mildly note missed build opportunities.
      if (akind != kActBuild && akind != kActSell && money_b >= 14) {
        for (int t = 0; t < kNumTowns; ++t) {
          if ((open_mask & (1 << t)) && mem_.missed_build_opp[at(p)][at(t)] < 50) {
            mem_.missed_build_opp[at(p)][at(t)] += 1;
          }
        }
      }

      ActionRecord rec;
      rec.actor = static_cast<std::int8_t>(p);
      rec.round = static_cast<std::int8_t>(round);
      rec.action_kind = static_cast<std::int8_t>(akind);
      rec.card_kind = static_cast<std::int8_t>(ckind);
      rec.target_loc = static_cast<std::int8_t>(tloc);
      rec.target_ind = static_cast<std::int8_t>(tind);
      rec.in_network = static_cast<std::int8_t>(in_net);
      rec.money_before = static_cast<std::int8_t>(std::clamp(money_b, 0, 120));
      mem_.history.push_back(rec);
      if (static_cast<int>(mem_.history.size()) > kBeliefHistLen) {
        mem_.history.erase(mem_.history.begin());
      }
      continue;
    }
    if (ev.first == "tile_built") {
      const int p = get_int_or(ev.second, "actor", -1);
      const int town = get_int_or(ev.second, "town", -1);
      const int in_net = get_int_or(ev.second, "in_network", 0);
      if (p >= 0 && p < kNumPlayers && town >= 0 && town < kNumTowns) {
        mem_.link_reached_unbuilt[at(p)][at(town)] = 0;
        if (!in_net && mem_.off_net_builds[at(p)][at(town)] < 50) {
          mem_.off_net_builds[at(p)][at(town)] += 1;
        }
      }
      continue;
    }
    if (ev.first == "link_built") {
      const int p = get_int_or(ev.second, "actor", -1);
      const int l = get_int_or(ev.second, "link", -1);
      if (p >= 0 && p < kNumPlayers && l >= 0 && l < kNumLinks) {
        const auto& lk = kLinks[at(l)];
        for (int i = 0; i < lk.num_ends; ++i) {
          const int end = lk.ends[at(i)];
          if (end >= 0 && end < kNumTowns) mem_.link_reached_unbuilt[at(p)][at(end)] = 1;
        }
      }
      continue;
    }
  }
}

void BrassBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                          const IBeliefFeatureExtractor* extractor,
                                          const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kDeckSize || layout.segments != 1) {
    throw std::logic_error("brass tracker: belief extractor sequence layout mismatch");
  }
  const auto& s = checked_cast<BrassState>(root_state);
  if (s.data.terminal) return;

  const HiddenInfo h = compute_hidden_info(s, root_player);
  if (h.opp_hidden_count <= 0) return;

  belief_sequence::Problem problem;
  problem.pool.assign(at(kDeckSize), 0);
  int unseen_total = 0;
  for (int c = 0; c < kDeckSize; ++c) {
    problem.pool[at(c)] = h.seen[at(c)] ? 0 : 1;
    unseen_total += problem.pool[at(c)];
  }
  if (unseen_total < h.opp_hidden_count) {
    throw std::logic_error("brass tracker: unseen pool smaller than opponent hidden hand");
  }
  problem.sizes = {h.opp_hidden_count};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("brass tracker: belief feature extraction size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x42524153533250ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void BrassBeliefTracker::randomize_unseen(IGameState& state, int observer, std::mt19937_64& rng) const {
  auto* s = dynamic_cast<BrassState*>(&state);
  if (!s || observer < 0 || observer >= kNumPlayers) return;
  auto& d = s->data;
  if (d.terminal) return;

  const HiddenInfo h = compute_hidden_info(*s, observer);
  const int opp = 1 - observer;

  std::vector<int> pool;
  pool.reserve(kDeckSize);
  for (int c = 0; c < kDeckSize; ++c) {
    if (!h.seen[at(c)]) pool.push_back(c);
  }
  const int expected_unseen = h.opp_hidden_count + h.deck_size + h.face_down_count;
  if (static_cast<int>(pool.size()) != expected_unseen) {
    throw std::logic_error("brass randomize_unseen: unseen pool size " + std::to_string(pool.size()) +
                           " != expected " + std::to_string(expected_unseen));
  }

  const bool use_learned =
      samples_observer_ == observer && samples_ && !samples_->empty() &&
      s->state_hash_for_perspective(observer) == samples_state_;

  d.hand_cards[at(opp)].fill(0);
  std::array<bool, kDeckSize> assigned_to_opp{};

  if (use_learned && h.opp_hidden_count > 0) {
    const auto& chosen_sample = (*samples_)[std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng)];
    const auto& opp_hand = chosen_sample[0];
    if (static_cast<int>(opp_hand.size()) != h.opp_hidden_count) {
      throw std::logic_error("brass randomize_unseen: sampled hand size mismatch");
    }
    for (int c : opp_hand) {
      if (c < 0 || c >= kDeckSize || h.seen[at(c)] || assigned_to_opp[at(c)]) {
        throw std::logic_error("brass randomize_unseen: sampled invalid card " + std::to_string(c));
      }
      d.hand_cards[at(opp)][at(c)] = 1;
      assigned_to_opp[at(c)] = true;
    }
    std::vector<int> rest;
    rest.reserve(pool.size() - static_cast<std::size_t>(h.opp_hidden_count));
    for (int c : pool) {
      if (!assigned_to_opp[at(c)]) rest.push_back(c);
    }
    std::shuffle(rest.begin(), rest.end(), rng);
    d.deck.fill(-1);
    for (int i = 0; i < h.deck_size; ++i) d.deck[at(i)] = static_cast<std::int8_t>(rest[at(i)]);
    if (d.has_face_down_discard) {
      d.face_down_discard[0] = static_cast<std::int8_t>(rest[at(h.deck_size)]);
      d.face_down_discard[1] = static_cast<std::int8_t>(rest[at(h.deck_size + 1)]);
    } else {
      d.face_down_discard = {-1, -1};
    }
  } else {
    std::shuffle(pool.begin(), pool.end(), rng);
    int idx = 0;
    for (int k = 0; k < h.opp_hidden_count; ++k) {
      d.hand_cards[at(opp)][at(pool[at(idx++)])] = 1;
    }
    d.deck.fill(-1);
    for (int i = 0; i < h.deck_size; ++i) {
      d.deck[at(i)] = static_cast<std::int8_t>(pool[at(idx++)]);
    }
    if (d.has_face_down_discard) {
      d.face_down_discard[0] = static_cast<std::int8_t>(pool[at(idx++)]);
      d.face_down_discard[1] = static_cast<std::int8_t>(pool[at(idx++)]);
    } else {
      d.face_down_discard = {-1, -1};
    }
  }

  d.reshuffle_seed = rng();
}

AnyMap BrassBeliefTracker::serialize() const {
  AnyMap out;
  std::vector<int> hist;
  hist.reserve(mem_.history.size() * 8);
  for (const auto& r : mem_.history) {
    hist.push_back(r.actor);
    hist.push_back(r.round);
    hist.push_back(r.action_kind);
    hist.push_back(r.card_kind);
    hist.push_back(r.target_loc);
    hist.push_back(r.target_ind);
    hist.push_back(r.in_network);
    hist.push_back(r.money_before);
  }
  out["history"] = std::any(std::move(hist));
  return out;
}

// ---- BrassBeliefFeatureExtractor (530 dims) --------------------------------------------------

void BrassBeliefFeatureExtractor::extract(const IGameState& masked_state, int perspective_player,
                                          const IBeliefTracker* tracker, std::vector<float>* out) const {
  const auto& s = checked_cast<BrassState>(masked_state);
  const auto& d = s.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const HiddenInfo h = compute_hidden_info(s, me);

  const auto* bt = dynamic_cast<const BrassBeliefTracker*>(tracker);
  static const BrassBeliefTracker::EraMemory kEmptyMem{};
  const auto& mem = bt ? bt->memory() : kEmptyMem;

  out->assign(at(kFeatureDim), 0.0f);
  float* x = out->data();

  // [0..39]: unseen pool 0/1
  for (int c = 0; c < kDeckSize; ++c) x[c] = h.seen[at(c)] ? 0.0f : 1.0f;
  x += kDeckSize;

  // [40..79]: my own hand 0/1 (strictly perspective_player only!)
  for (int c = 0; c < kDeckSize; ++c) x[c] = (d.hand_cards[at(me)][at(c)] == 1) ? 1.0f : 0.0f;
  x += kDeckSize;

  // [80..199]: 20 card kinds x 6 symmetric counting & opponent-clue features
  for (int k = 0; k < kNumCardKinds; ++k) {
    const auto& spec = kCardKindSpecs[at(k)];
    float unseen_ratio = 0.0f, my_ratio = 0.0f, disc_ratio = 0.0f;
    if (!spec.is_wild) {
      int unseen_k = 0, my_k = 0, disc_k = 0;
      for (int i = 0; i < spec.deck_count; ++i) {
        const int cid = spec.first_card_id + i;
        if (!h.seen[at(cid)]) ++unseen_k;
        if (d.hand_cards[at(me)][at(cid)] == 1) ++my_k;
        if (d.public_discard[at(cid)] == 1) ++disc_k;
      }
      const float denom = static_cast<float>(spec.deck_count);
      unseen_ratio = static_cast<float>(unseen_k) / denom;
      my_ratio = static_cast<float>(my_k) / denom;
      disc_ratio = static_cast<float>(disc_k) / denom;
    } else if (k == kCardKindWildLoc) {
      unseen_ratio = static_cast<float>(d.wild_loc_pool) / 4.0f;
      my_ratio = static_cast<float>(d.wild_loc_in_hand[at(me)]);
      disc_ratio = static_cast<float>(d.wild_loc_in_hand[at(opp)]);
    } else {
      unseen_ratio = static_cast<float>(d.wild_ind_pool) / 4.0f;
      my_ratio = static_cast<float>(d.wild_ind_in_hand[at(me)]);
      disc_ratio = static_cast<float>(d.wild_ind_in_hand[at(opp)]);
    }
    *x++ = unseen_ratio;
    *x++ = my_ratio;
    *x++ = disc_ratio;
    *x++ = std::min(1.0f, static_cast<float>(mem.fuel_discarded[at(opp)][at(k)]) / 3.0f);
    *x++ = std::min(1.0f, static_cast<float>(mem.build_played[at(opp)][at(k)]) / 3.0f);
    *x++ = std::min(1.0f, static_cast<float>(mem.scout_discarded[at(opp)][at(k)]) / 3.0f);
  }

  // [200..287]: 22 towns x 4 opponent board/strategy signals
  const std::uint32_t opp_net = player_network_mask(d, opp);
  for (int t = 0; t < kNumTowns; ++t) {
    const int start = kTownSlotStart[at(t)];
    const int cnt = kTownSlotCount[at(t)];
    int empty_cnt = 0, opp_cnt = 0;
    for (int i = 0; i < cnt; ++i) {
      const int owner = d.slot_owner[at(start + i)];
      if (owner < 0) ++empty_cnt;
      else if (owner == opp) ++opp_cnt;
    }
    *x++ = (opp_net & (1u << t)) ? 1.0f : 0.0f;
    *x++ = static_cast<float>(empty_cnt) / static_cast<float>(cnt);
    *x++ = static_cast<float>(opp_cnt) / 3.0f;
    const float reach_hint = mem.link_reached_unbuilt[at(opp)][at(t)] ? 0.5f : 0.0f;
    const float miss_pen = std::min(0.5f, static_cast<float>(mem.missed_build_opp[at(opp)][at(t)]) / 10.0f);
    *x++ = reach_hint - miss_pen;
  }

  // [288..317]: 6 industries x 5 opponent mat demand signals
  std::array<int, kNumIndustries> opp_built{}, opp_unflipped{};
  for (int sl = 0; sl < kNumBoardSlots; ++sl) {
    if (d.slot_owner[at(sl)] == opp) {
      const int ind = d.slot_industry[at(sl)];
      opp_built[at(ind)] += 1;
      if (!d.slot_flipped[at(sl)]) opp_unflipped[at(ind)] += 1;
    }
  }
  for (int ind = 0; ind < kNumIndustries; ++ind) {
    const int lv = d.lowest_level(opp, ind);
    *x++ = static_cast<float>(lv) / 8.0f;
    *x++ = lv > 0 ? static_cast<float>(tile_spec(ind, lv).cost) / 24.0f : 0.0f;
    *x++ = (lv > 0 && tile_buildable_in(tile_spec(ind, lv), d.era)) ? 1.0f : 0.0f;
    *x++ = std::min(1.0f, static_cast<float>(opp_built[at(ind)]) / 4.0f);
    *x++ = std::min(1.0f, static_cast<float>(opp_unflipped[at(ind)]) / 4.0f);
  }

  // [318..509]: 24 recent public action records x 8 features
  const int n_hist = static_cast<int>(mem.history.size());
  for (int i = 0; i < kBeliefHistLen; ++i) {
    if (i < n_hist) {
      const auto& r = mem.history[at(i)];
      *x++ = (r.actor == opp) ? 1.0f : -1.0f;
      *x++ = static_cast<float>(r.round) / static_cast<float>(kRoundsPerEra);
      *x++ = static_cast<float>(r.action_kind + 1) / 7.0f;
      *x++ = static_cast<float>(r.card_kind + 1) / static_cast<float>(kNumCardKinds);
      *x++ = static_cast<float>(r.target_loc + 1) / static_cast<float>(kNumLocations);
      *x++ = static_cast<float>(r.target_ind + 1) / static_cast<float>(kNumIndustries);
      *x++ = r.in_network ? 1.0f : 0.0f;
      *x++ = std::min(1.0f, static_cast<float>(r.money_before) / 40.0f);
    } else {
      x += kHistFeats;
    }
  }

  // [510..529]: 20 global scalars
  *x++ = (d.era == kEraRail) ? 1.0f : 0.0f;
  *x++ = static_cast<float>(d.round) / static_cast<float>(kRoundsPerEra);
  *x++ = static_cast<float>(d.deck_size) / static_cast<float>(kDeckSize);
  *x++ = static_cast<float>(h.opp_hidden_count) / static_cast<float>(kHandSize);
  *x++ = static_cast<float>(d.wild_loc_in_hand[at(opp)]);
  *x++ = static_cast<float>(d.wild_ind_in_hand[at(opp)]);
  *x++ = static_cast<float>(d.wild_loc_in_hand[at(me)]);
  *x++ = static_cast<float>(d.wild_ind_in_hand[at(me)]);
  *x++ = std::clamp(static_cast<float>(d.money[at(me)]) / 40.0f, 0.0f, 2.0f);
  *x++ = std::clamp(static_cast<float>(d.money[at(opp)]) / 40.0f, 0.0f, 2.0f);
  *x++ = static_cast<float>(income_level(d.income_space[at(me)])) / 30.0f;
  *x++ = static_cast<float>(income_level(d.income_space[at(opp)])) / 30.0f;
  *x++ = static_cast<float>(d.vp[at(me)]) / 150.0f;
  *x++ = static_cast<float>(d.vp[at(opp)]) / 150.0f;
  *x++ = static_cast<float>(d.links_left[at(me)]) / static_cast<float>(kLinksPerPlayer);
  *x++ = static_cast<float>(d.links_left[at(opp)]) / static_cast<float>(kLinksPerPlayer);
  *x++ = static_cast<float>(d.coal_market) / static_cast<float>(kCoalMarketCap);
  *x++ = static_cast<float>(d.iron_market) / static_cast<float>(kIronMarketCap);
  *x++ = d.has_face_down_discard ? 1.0f : 0.0f;
  *x++ = (d.current_player == me) ? 1.0f : 0.0f;

  if (x != out->data() + kFeatureDim) {
    throw std::logic_error("brass belief features: dimension mismatch");
  }
}

// ---- BrassBeliefLabelExtractor ---------------------------------------------------------------

void BrassBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                        std::vector<std::vector<int>>* out_hand_counts,
                                        std::vector<int>* out_remaining,
                                        std::vector<int>* out_alive) const {
  const auto& s = checked_cast<BrassState>(truth_state);
  const auto& d = s.data;
  const int opp = 1 - observer;
  const HiddenInfo h = compute_hidden_info(s, observer);

  out_hand_counts->assign(1, std::vector<int>(at(kDeckSize), 0));
  int held = 0;
  for (int c = 0; c < kDeckSize; ++c) {
    if (d.hand_cards[at(opp)][at(c)] == 1) {
      (*out_hand_counts)[0][at(c)] = 1;
      ++held;
    }
  }
  if (held != h.opp_hidden_count) {
    throw std::logic_error("brass belief labels: opp non-wild hand mismatch (" +
                           std::to_string(held) + " vs " + std::to_string(h.opp_hidden_count) + ")");
  }

  out_remaining->assign(at(kDeckSize), 0);
  for (int c = 0; c < kDeckSize; ++c) {
    (*out_remaining)[at(c)] = h.seen[at(c)] ? 0 : 1;
  }
  out_alive->assign(1, 1);
}

}  // namespace board_ai::brass
