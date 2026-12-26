#include "brasslancashire_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "brasslancashire_rules.h"

namespace board_ai::brasslancashire {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }
inline float clamp01(float v) { return std::max(0.0f, std::min(1.0f, v)); }

int get_int_or(const AnyMap& m, const char* key, int fallback) {
  const auto it = m.find(key);
  if (it == m.end()) return fallback;
  if (it->second.type() == typeid(int)) return std::any_cast<int>(it->second);
  if (it->second.type() == typeid(std::int64_t)) return static_cast<int>(std::any_cast<std::int64_t>(it->second));
  return fallback;
}

enum CardStatus : std::int8_t {
  kCardInactive = 0,
  kCardOwnHand = 1,
  kCardPublicDiscard = 2,
  kCardUnseenPool = 3,
};

struct CanonicalCardPool {
  std::array<std::int8_t, kBeliefClasses> status{};
  std::array<int, kNumCardTypes> total_ct{};
  std::array<int, kNumCardTypes> own_ct{};
  std::array<int, kNumCardTypes> disc_ct{};
  std::array<int, kNumCardTypes> unseen_ct{};
  std::array<std::vector<int>, kNumCardTypes> unseen_cids{};
  int total_unseen = 0;
};

template <int NPlayers>
CanonicalCardPool compute_canonical_pool(const BrassLancashireData<NPlayers>& d, int observer) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  CanonicalCardPool out;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    for (int i = 0; i < d.public_discard_count[at(p)]; ++i) {
      const int ct = d.public_discard[at(p)][at(i)];
      if (ct >= 0 && ct < kNumCardTypes) ++out.disc_ct[at(ct)];
    }
  }
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    const int total = kCardTypeCounts<NPlayers>[at(ct)];
    const int first = kCardTypeFirstId<NPlayers>[at(ct)];
    out.total_ct[at(ct)] = total;
    if (total <= 0 || first < 0) continue;

    for (int k = 0; k < total; ++k) {
      const int cid = first + k;
      if (observer >= 0 && observer < Cfg::kPlayers && d.hand_cards[at(observer)][at(cid)] == 1) {
        out.status[at(cid)] = kCardOwnHand;
        ++out.own_ct[at(ct)];
      }
    }
    int skipped_disc = 0;
    for (int k = 0; k < total; ++k) {
      const int cid = first + k;
      if (out.status[at(cid)] == kCardOwnHand) continue;
      if (skipped_disc < out.disc_ct[at(ct)]) {
        out.status[at(cid)] = kCardPublicDiscard;
        ++skipped_disc;
      } else {
        out.status[at(cid)] = kCardUnseenPool;
        out.unseen_cids[at(ct)].push_back(cid);
        ++out.unseen_ct[at(ct)];
        ++out.total_unseen;
      }
    }
  }
  return out;
}

template <int NPlayers>
void pack_memory(const BrassLancashireBeliefMemory<NPlayers>& mem, AnyMap& out) {
  out["era"] = std::any(mem.era);
  out["total_events"] = std::any(mem.total_events);
  auto pack_2d = [&](const char* key, const auto& arr, int cols) {
    std::vector<int> v;
    v.reserve(static_cast<std::size_t>(NPlayers * cols));
    for (int p = 0; p < NPlayers; ++p) {
      for (int c = 0; c < cols; ++c) v.push_back(static_cast<int>(arr[at(p)][at(c)]));
    }
    out[key] = std::any(std::move(v));
  };
  auto pack_1d = [&](const char* key, const auto& arr) {
    std::vector<int> v;
    v.reserve(static_cast<std::size_t>(NPlayers));
    for (int p = 0; p < NPlayers; ++p) v.push_back(static_cast<int>(arr[at(p)]));
    out[key] = std::any(std::move(v));
  };
  pack_2d("build_played", mem.build_played, kNumCardTypes);
  pack_2d("fuel_discarded", mem.fuel_discarded, kNumCardTypes);
  pack_2d("missed_build_opp", mem.missed_build_opp, kNumCities);
  pack_2d("link_reached_unbuilt", mem.link_reached_unbuilt, kNumCities);
  pack_2d("off_net_builds", mem.off_net_builds, kNumCities);
  pack_2d("high_val_fuel_discard_city", mem.high_val_fuel_discard_city, kNumCities);
  pack_2d("draws_since_db_city", mem.draws_since_db_city, kNumCities);
  pack_2d("draws_since_db_ind", mem.draws_since_db_ind, kNumIndustries);
  pack_1d("loans_taken", mem.loans_taken);
  pack_1d("passes_count", mem.passes_count);
  pack_1d("double_build_count", mem.double_build_count);
  pack_1d("develop_count", mem.develop_count);
  pack_1d("cards_played_era", mem.cards_played_era);
  pack_1d("cards_drawn_era", mem.cards_drawn_era);
  pack_1d("tracked_hand_size", mem.tracked_hand_size);
  pack_1d("est_fresh_milli", mem.est_fresh_milli);

  std::vector<int> hist;
  hist.reserve(mem.history.size() * 10);
  for (const auto& r : mem.history) {
    hist.push_back(r.step);
    hist.push_back(r.kind);
    hist.push_back(r.actor);
    hist.push_back(r.era);
    hist.push_back(r.round);
    hist.push_back(r.macro_or_ind);
    hist.push_back(r.card_or_city);
    hist.push_back(r.target_loc);
    hist.push_back(r.in_network);
    hist.push_back(r.flags);
  }
  out["history"] = std::any(std::move(hist));
}

template <int NPlayers>
void unpack_memory(const AnyMap& payload, BrassLancashireBeliefMemory<NPlayers>& mem) {
  mem.era = get_int_or(payload, "era", mem.era);
  mem.total_events = get_int_or(payload, "total_events", mem.total_events);
  auto load_2d = [&](const char* key, auto& arr, int cols) {
    const auto it = payload.find(key);
    if (it == payload.end()) return;
    const auto v = any_int_list(it->second, key);
    for (int p = 0; p < NPlayers; ++p) {
      for (int c = 0; c < cols; ++c) {
        const int idx = p * cols + c;
        if (idx < static_cast<int>(v.size())) {
          using Elem = std::decay_t<decltype(arr[0][0])>;
          arr[at(p)][at(c)] = static_cast<Elem>(v[at(idx)]);
        }
      }
    }
  };
  auto load_1d = [&](const char* key, auto& arr) {
    const auto it = payload.find(key);
    if (it == payload.end()) return;
    const auto v = any_int_list(it->second, key);
    for (int p = 0; p < NPlayers && p < static_cast<int>(v.size()); ++p) {
      using Elem = std::decay_t<decltype(arr[0])>;
      arr[at(p)] = static_cast<Elem>(v[at(p)]);
    }
  };
  load_2d("build_played", mem.build_played, kNumCardTypes);
  load_2d("fuel_discarded", mem.fuel_discarded, kNumCardTypes);
  load_2d("missed_build_opp", mem.missed_build_opp, kNumCities);
  load_2d("link_reached_unbuilt", mem.link_reached_unbuilt, kNumCities);
  load_2d("off_net_builds", mem.off_net_builds, kNumCities);
  load_2d("high_val_fuel_discard_city", mem.high_val_fuel_discard_city, kNumCities);
  load_2d("draws_since_db_city", mem.draws_since_db_city, kNumCities);
  load_2d("draws_since_db_ind", mem.draws_since_db_ind, kNumIndustries);
  load_1d("loans_taken", mem.loans_taken);
  load_1d("passes_count", mem.passes_count);
  load_1d("double_build_count", mem.double_build_count);
  load_1d("develop_count", mem.develop_count);
  load_1d("cards_played_era", mem.cards_played_era);
  load_1d("cards_drawn_era", mem.cards_drawn_era);
  load_1d("tracked_hand_size", mem.tracked_hand_size);
  load_1d("est_fresh_milli", mem.est_fresh_milli);

  if (auto it = payload.find("history"); it != payload.end()) {
    const auto v = any_int_list(it->second, "history");
    mem.history.clear();
    for (std::size_t i = 0; i + 9 < v.size(); i += 10) {
      BrassLancashireEventRecord r;
      r.step = v[i + 0];
      r.kind = static_cast<std::int8_t>(v[i + 1]);
      r.actor = static_cast<std::int8_t>(v[i + 2]);
      r.era = static_cast<std::int8_t>(v[i + 3]);
      r.round = static_cast<std::int8_t>(v[i + 4]);
      r.macro_or_ind = static_cast<std::int8_t>(v[i + 5]);
      r.card_or_city = static_cast<std::int8_t>(v[i + 6]);
      r.target_loc = static_cast<std::int8_t>(v[i + 7]);
      r.in_network = static_cast<std::int8_t>(v[i + 8]);
      r.flags = static_cast<std::int8_t>(v[i + 9]);
      mem.history.push_back(r);
    }
    while (static_cast<int>(mem.history.size()) > kBeliefMaxHistory) mem.history.pop_front();
  }
}

void push_event(std::deque<BrassLancashireEventRecord>& dq, const BrassLancashireEventRecord& rec) {
  dq.push_back(rec);
  if (static_cast<int>(dq.size()) > kBeliefMaxHistory) dq.pop_front();
}

}  // namespace

template <int NPlayers>
void BrassLancashireBeliefTracker<NPlayers>::init(IGameState& state, int perspective,
                                                  const AnyMap& payload) {
  mem_ = Memory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto* s = dynamic_cast<BrassLancashireState<NPlayers>*>(&state);
  if (s) {
    mem_.reset_for_era(s->data.era);
    for (int p = 0; p < Cfg::kPlayers; ++p) {
      mem_.tracked_hand_size[at(p)] = static_cast<std::int16_t>(s->data.hand_size[at(p)]);
    }
  } else {
    mem_.reset_for_era(kEraCanal);
  }
  unpack_memory<NPlayers>(payload, mem_);

  if (!s || perspective < 0 || perspective >= Cfg::kPlayers) return;
  const auto it = payload.find("own_hand");
  if (it == payload.end()) return;
  const auto cards = any_int_list(it->second, "brasslancashire own_hand");
  s->data.hand_cards[at(perspective)].fill(0);
  for (int c : cards) {
    if (c >= 0 && c < Cfg::kDeckSize) s->data.hand_cards[at(perspective)][at(c)] = 1;
  }
}

template <int NPlayers>
AnyMap BrassLancashireBeliefTracker<NPlayers>::pack_init_payload(const IGameState& gt_state,
                                                                 int perspective) const {
  AnyMap out;
  pack_memory<NPlayers>(mem_, out);
  if (perspective < 0 || perspective >= Cfg::kPlayers) return out;
  const auto& d = checked_cast<const BrassLancashireState<NPlayers>>(gt_state).data;
  std::vector<int> own;
  own.reserve(kHandSize);
  for (int c = 0; c < Cfg::kDeckSize; ++c) {
    if (d.hand_cards[at(perspective)][at(c)] == 1) own.push_back(c);
  }
  out["own_hand"] = std::any(std::move(own));
  return out;
}

template <int NPlayers>
void BrassLancashireBeliefTracker<NPlayers>::observe_public_event(
    int /*actor*/, ActionId /*action*/, const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  for (const auto& [kind, payload] : events) {
    if (kind == "era_changed") {
      mem_.reset_for_era(get_int_or(payload, "era", kEraRail));
      continue;
    }
    const int p = get_int_or(payload, "player", -1);
    if (p < 0 || p >= Cfg::kPlayers) continue;
    const int era = get_int_or(payload, "era", mem_.era);
    const int round = get_int_or(payload, "round", 1);

    if (kind == "card_discarded") {
      const int ct = get_int_or(payload, "card_type", -1);
      const int macro = get_int_or(payload, "macro_action", -1);
      const int tloc = get_int_or(payload, "target_loc", -1);
      const int in_net = get_int_or(payload, "in_network", 0);
      const int open_mask = get_int_or(payload, "open_cities_mask", 0);
      if (mem_.cards_played_era[at(p)] < 1000) ++mem_.cards_played_era[at(p)];
      const int cur_h = std::max(1, static_cast<int>(mem_.tracked_hand_size[at(p)]));
      mem_.est_fresh_milli[at(p)] = std::max(0, mem_.est_fresh_milli[at(p)] - mem_.est_fresh_milli[at(p)] / cur_h);
      if (mem_.tracked_hand_size[at(p)] > 0) --mem_.tracked_hand_size[at(p)];

      if (ct >= 0 && ct < kNumCardTypes) {
        if (macro == kActBuild || macro == kActDoubleBuild) {
          if (mem_.build_played[at(p)][at(ct)] < 1000) ++mem_.build_played[at(p)][at(ct)];
        } else {
          if (mem_.fuel_discarded[at(p)][at(ct)] < 1000) ++mem_.fuel_discarded[at(p)][at(ct)];
          if (is_location_card_type(ct) && (open_mask & (1 << card_type_city(ct))) != 0) {
            if (mem_.high_val_fuel_discard_city[at(p)][at(card_type_city(ct))] < 1000) {
              ++mem_.high_val_fuel_discard_city[at(p)][at(card_type_city(ct))];
            }
          }
        }
      }
      if (is_loan_action(macro) && mem_.loans_taken[at(p)] < 1000) ++mem_.loans_taken[at(p)];
      if (macro == kActPass && mem_.passes_count[at(p)] < 1000) ++mem_.passes_count[at(p)];
      if (macro == kActDevelop && mem_.develop_count[at(p)] < 1000) ++mem_.develop_count[at(p)];
      if (macro != kActBuild && macro != kActDoubleBuild && macro != kActSell && open_mask > 0) {
        for (int c = 0; c < kNumCities; ++c) {
          if ((open_mask & (1 << c)) != 0 && mem_.missed_build_opp[at(p)][at(c)] < 1000) {
            ++mem_.missed_build_opp[at(p)][at(c)];
          }
        }
      }
      ++mem_.total_events;
      push_event(mem_.history, {mem_.total_events, 1, static_cast<std::int8_t>(p),
                                static_cast<std::int8_t>(era), static_cast<std::int8_t>(round),
                                static_cast<std::int8_t>(macro), static_cast<std::int8_t>(ct),
                                static_cast<std::int8_t>(tloc), static_cast<std::int8_t>(in_net), 0});
    } else if (kind == "tile_built") {
      const int city = get_int_or(payload, "city", -1);
      const int ind = get_int_or(payload, "industry", -1);
      const int in_net = get_int_or(payload, "in_network", 0);
      const int is_double = get_int_or(payload, "is_double", 0);
      if (is_double != 0 && mem_.double_build_count[at(p)] < 1000) ++mem_.double_build_count[at(p)];
      if (city >= 0 && city < kNumCities) {
        mem_.link_reached_unbuilt[at(p)][at(city)] = 0;
        if (!in_net && mem_.off_net_builds[at(p)][at(city)] < 1000) ++mem_.off_net_builds[at(p)][at(city)];
        if (is_double != 0) mem_.draws_since_db_city[at(p)][at(city)] = 0;
      }
      if (is_double != 0 && in_net != 0 && ind >= 0 && ind < kNumIndustries) {
        mem_.draws_since_db_ind[at(p)][at(ind)] = 0;
      }
      ++mem_.total_events;
      push_event(mem_.history, {mem_.total_events, 2, static_cast<std::int8_t>(p),
                                static_cast<std::int8_t>(era), static_cast<std::int8_t>(round),
                                static_cast<std::int8_t>(ind), static_cast<std::int8_t>(city), -1,
                                static_cast<std::int8_t>(in_net),
                                static_cast<std::int8_t>(is_double != 0 ? 1 : 0)});
    } else if (kind == "link_built") {
      const int ca = get_int_or(payload, "city_a", -1);
      const int cb = get_int_or(payload, "city_b", -1);
      if (is_city_loc(ca)) mem_.link_reached_unbuilt[at(p)][at(ca)] = 1;
      if (is_city_loc(cb)) mem_.link_reached_unbuilt[at(p)][at(cb)] = 1;
      ++mem_.total_events;
      push_event(mem_.history, {mem_.total_events, 3, static_cast<std::int8_t>(p),
                                static_cast<std::int8_t>(era), static_cast<std::int8_t>(round),
                                -1, static_cast<std::int8_t>(ca), static_cast<std::int8_t>(cb), 1, 0});
    } else if (kind == "cards_drawn") {
      const int cnt = std::max(0, get_int_or(payload, "count", 0));
      const int hs_after = get_int_or(payload, "hand_size_after", -1);
      if (cnt > 0) {
        if (mem_.cards_drawn_era[at(p)] < 1000) {
          mem_.cards_drawn_era[at(p)] = static_cast<std::int16_t>(std::min<int>(1000, mem_.cards_drawn_era[at(p)] + cnt));
        }
        mem_.tracked_hand_size[at(p)] = (hs_after >= 0)
            ? static_cast<std::int16_t>(hs_after)
            : static_cast<std::int16_t>(mem_.tracked_hand_size[at(p)] + cnt);
        mem_.est_fresh_milli[at(p)] = std::min<int>(
            static_cast<int>(mem_.tracked_hand_size[at(p)]) * 1000,
            mem_.est_fresh_milli[at(p)] + cnt * 1000);
        for (int c = 0; c < kNumCities; ++c) {
          if (mem_.draws_since_db_city[at(p)][at(c)] >= 0 && mem_.draws_since_db_city[at(p)][at(c)] < 1000) {
            mem_.draws_since_db_city[at(p)][at(c)] =
                static_cast<std::int16_t>(std::min<int>(1000, mem_.draws_since_db_city[at(p)][at(c)] + cnt));
          }
        }
        for (int ind = 0; ind < kNumIndustries; ++ind) {
          if (mem_.draws_since_db_ind[at(p)][at(ind)] >= 0 && mem_.draws_since_db_ind[at(p)][at(ind)] < 1000) {
            mem_.draws_since_db_ind[at(p)][at(ind)] =
                static_cast<std::int16_t>(std::min<int>(1000, mem_.draws_since_db_ind[at(p)][at(ind)] + cnt));
          }
        }
        ++mem_.total_events;
        push_event(mem_.history, {mem_.total_events, 4, static_cast<std::int8_t>(p),
                                  static_cast<std::int8_t>(era), static_cast<std::int8_t>(round),
                                  static_cast<std::int8_t>(std::min(cnt, 127)), -1, -1, 0, 0});
      }
    }
  }
}

template <int NPlayers>
void BrassLancashireBeliefTracker<NPlayers>::prepare_for_root(
    const IGameState& root_state, int root_player,
    const IBeliefFeatureExtractor* extractor, const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= Cfg::kPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kBeliefClasses || layout.segments != NPlayers - 1) {
    throw std::logic_error("brasslancashire tracker: belief sequence layout mismatch");
  }
  const auto& s = checked_cast<const BrassLancashireState<NPlayers>>(root_state);
  const auto& d = s.data;
  if (d.game_over) return;

  const CanonicalCardPool pool = compute_canonical_pool(d, root_player);
  belief_sequence::Problem problem;
  problem.pool.assign(at(kBeliefClasses), 0);
  for (int c = 0; c < Cfg::kDeckSize; ++c) {
    problem.pool[at(c)] = (pool.status[at(c)] == kCardUnseenPool) ? 1 : 0;
  }
  problem.sizes.assign(at(NPlayers - 1), 0);
  int total_needed = 0;
  for (int seg = 0; seg < NPlayers - 1; ++seg) {
    const int opp = (root_player + 1 + seg) % Cfg::kPlayers;
    const int sz = std::max(0, static_cast<int>(d.hand_size[at(opp)]));
    problem.sizes[at(seg)] = sz;
    total_needed += sz;
  }
  if (total_needed <= 0 || pool.total_unseen < total_needed) return;

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("brasslancashire tracker: belief feature extraction size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x424C414E4342454CULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

template <int NPlayers>
void BrassLancashireBeliefTracker<NPlayers>::randomize_unseen(
    IGameState& state, int observer, std::mt19937_64& rng) const {
  auto* s = dynamic_cast<BrassLancashireState<NPlayers>*>(&state);
  if (!s || observer < 0 || observer >= Cfg::kPlayers) return;
  auto& d = s->data;
  if (d.game_over) return;

  const CanonicalCardPool pool = compute_canonical_pool(d, observer);
  int opp_hand_total = 0;
  for (int seg = 0; seg < NPlayers - 1; ++seg) {
    const int opp = (observer + 1 + seg) % Cfg::kPlayers;
    opp_hand_total += std::max(0, static_cast<int>(d.hand_size[at(opp)]));
  }
  const int expected_unseen = opp_hand_total + d.deck_size + d.under_deck_size;
  if (pool.total_unseen != expected_unseen) {
    throw std::logic_error("brasslancashire randomize_unseen: unseen pool " +
                           std::to_string(pool.total_unseen) + " != expected " +
                           std::to_string(expected_unseen));
  }

  std::vector<int> all_unseen;
  all_unseen.reserve(at(pool.total_unseen));
  for (int c = 0; c < Cfg::kDeckSize; ++c) {
    if (pool.status[at(c)] == kCardUnseenPool) all_unseen.push_back(c);
  }

  const bool has_cached = samples_observer_ == observer && samples_ && !samples_->empty() &&
                          s->state_hash_for_perspective(observer) == samples_state_;
  bool used_cached = false;
  std::array<bool, Cfg::kDeckSize> assigned{};

  if (has_cached && opp_hand_total > 0) {
    const auto& deal = (*samples_)[std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng)];
    bool ok = static_cast<int>(deal.size()) == (NPlayers - 1);
    std::array<bool, Cfg::kDeckSize> check_used{};
    for (int seg = 0; ok && seg < NPlayers - 1; ++seg) {
      const int opp = (observer + 1 + seg) % Cfg::kPlayers;
      if (static_cast<int>(deal[at(seg)].size()) != d.hand_size[at(opp)]) {
        ok = false;
        break;
      }
      for (int cid : deal[at(seg)]) {
        if (cid < 0 || cid >= Cfg::kDeckSize || pool.status[at(cid)] != kCardUnseenPool ||
            check_used[at(cid)]) {
          ok = false;
          break;
        }
        check_used[at(cid)] = true;
      }
    }
    if (ok) {
      for (int seg = 0; seg < NPlayers - 1; ++seg) {
        const int opp = (observer + 1 + seg) % Cfg::kPlayers;
        d.hand_cards[at(opp)].fill(0);
        for (int cid : deal[at(seg)]) {
          d.hand_cards[at(opp)][at(cid)] = 1;
          assigned[at(cid)] = true;
        }
      }
      used_cached = true;
    }
  }

  std::vector<int> rest;
  if (used_cached) {
    rest.reserve(at(d.deck_size + d.under_deck_size));
    for (int cid : all_unseen) {
      if (!assigned[at(cid)]) rest.push_back(cid);
    }
    std::shuffle(rest.begin(), rest.end(), rng);
  } else {
    std::shuffle(all_unseen.begin(), all_unseen.end(), rng);
    int idx = 0;
    for (int seg = 0; seg < NPlayers - 1; ++seg) {
      const int opp = (observer + 1 + seg) % Cfg::kPlayers;
      d.hand_cards[at(opp)].fill(0);
      for (int k = 0; k < d.hand_size[at(opp)]; ++k) {
        d.hand_cards[at(opp)][at(all_unseen[at(idx++)])] = 1;
      }
    }
    rest.assign(all_unseen.begin() + idx, all_unseen.end());
  }

  if (static_cast<int>(rest.size()) != d.deck_size + d.under_deck_size) {
    throw std::logic_error("brasslancashire randomize_unseen: rest deck size mismatch");
  }
  d.deck.fill(-1);
  for (int i = 0; i < d.deck_size; ++i) d.deck[at(i)] = static_cast<std::int8_t>(rest[at(i)]);
  d.under_deck.fill(-1);
  for (int i = 0; i < d.under_deck_size; ++i) {
    d.under_deck[at(i)] = static_cast<std::int8_t>(rest[at(d.deck_size + i)]);
  }

  // Randomize unrevealed Distant Cotton Market tiles.
  const auto init_dcm = initial_dcm_tiles<NPlayers>();
  std::vector<std::int8_t> dcm_rem(init_dcm.begin(), init_dcm.end());
  for (int i = 0; i < d.distant_discard_count; ++i) {
    auto it = std::find(dcm_rem.begin(), dcm_rem.end(), d.distant_discards[at(i)]);
    if (it == dcm_rem.end()) {
      throw std::logic_error("brasslancashire randomize_unseen: invalid distant_discard tile");
    }
    dcm_rem.erase(it);
  }
  if (static_cast<int>(dcm_rem.size()) != d.distant_deck_size) {
    throw std::logic_error("brasslancashire randomize_unseen: distant_deck_size mismatch");
  }
  std::shuffle(dcm_rem.begin(), dcm_rem.end(), rng);
  d.distant_deck.fill(kDcmEmptySlot);
  for (int i = 0; i < d.distant_deck_size; ++i) d.distant_deck[at(i)] = dcm_rem[at(i)];
}

template <int NPlayers>
AnyMap BrassLancashireBeliefTracker<NPlayers>::serialize() const {
  AnyMap out;
  pack_memory<NPlayers>(mem_, out);
  return out;
}

template <int NPlayers>
void BrassLancashireBeliefFeatureExtractor<NPlayers>::extract(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  using Cfg = BrassLancashireConfig<NPlayers>;
  out->assign(at(kFeatureDim), 0.0f);
  if (perspective_player < 0 || perspective_player >= Cfg::kPlayers) return;

  const auto& d = checked_cast<const BrassLancashireState<NPlayers>>(masked_state).data;
  const int me = perspective_player;
  const auto* bt = dynamic_cast<const BrassLancashireBeliefTracker<NPlayers>*>(tracker);
  static const BrassLancashireBeliefMemory<NPlayers> kEmptyMem{};
  const auto& mem = bt ? bt->memory() : kEmptyMem;

  const CanonicalCardPool pool = compute_canonical_pool(d, me);
  auto tok_ptr = [&](int t) -> float* { return out->data() + at(t * kTokenDim); };

  std::array<std::uint32_t, Cfg::kPlayers> player_nets{};
  std::array<int, Cfg::kPlayers> net_city_cnt{};
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    player_nets[at(p)] = player_network_mask(d, p);
    for (int c = 0; c < kNumCities; ++c) {
      if ((player_nets[at(p)] & (1u << c)) != 0) ++net_city_cnt[at(p)];
    }
  }

  std::array<int, kNumCities> city_empty{}, city_built{};
  std::array<std::uint8_t, kNumCities> city_allowed{}, city_open_allowed{};
  std::array<std::array<int, kNumCities>, Cfg::kPlayers> own_city_built{};
  std::array<std::array<int, kNumIndustries>, Cfg::kPlayers> built_ind{}, unflipped_ind{};
  std::array<int, Cfg::kPlayers> unsellable_mills{};
  std::array<int, kNumIndustries> empty_slots_for_ind{};
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const int city = kBoardSlots[at(s)].city;
    const std::uint8_t allow = kBoardSlots[at(s)].allowed_mask;
    city_allowed[at(city)] |= allow;
    const int owner = d.slot_owner[at(s)];
    if (owner < 0) {
      ++city_empty[at(city)];
      city_open_allowed[at(city)] |= allow;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        if ((allow & ind_bit(ind)) != 0) ++empty_slots_for_ind[at(ind)];
      }
    } else {
      ++city_built[at(city)];
      ++own_city_built[at(owner)][at(city)];
      const int ind = d.slot_industry[at(s)];
      if (ind >= 0 && ind < kNumIndustries) {
        ++built_ind[at(owner)][at(ind)];
        if (d.slot_flipped[at(s)] == 0) {
          ++unflipped_ind[at(owner)][at(ind)];
          if (ind == kIndCottonMill && !can_sell_mill(d, owner, s)) {
            ++unsellable_mills[at(owner)];
          }
        }
      }
    }
  }

  int opp_hands = 0;
  for (int rel = 1; rel < Cfg::kPlayers; ++rel) {
    opp_hands += std::max(0, static_cast<int>(d.hand_size[at((me + rel) % Cfg::kPlayers)]));
  }
  const float deck_unseen_ratio =
      (pool.total_unseen > 0)
          ? clamp01(static_cast<float>(d.deck_size + d.under_deck_size) /
                    static_cast<float>(pool.total_unseen))
          : 0.0f;
  const bool perfect_endgame = (d.deck_size + d.under_deck_size == 0);

  std::array<std::array<float, kNumIndustries>, Cfg::kPlayers> rel_mat_buildable{};
  std::array<std::array<bool, kNumIndustries>, Cfg::kPlayers> rel_net_open{};
  std::array<bool, Cfg::kPlayers> ship_unlocked_buildable{};
  for (int rel = 0; rel < Cfg::kPlayers; ++rel) {
    const int p = (me + rel) % Cfg::kPlayers;
    const int ship_lv = d.lowest_level(p, kIndShipyard);
    ship_unlocked_buildable[at(p)] =
        (d.mat_counts[at(p)][at(kIndShipyard)][0] == 0 &&
         ship_lv > 0 && tile_buildable_in(tile_spec(kIndShipyard, ship_lv), d.era));
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      const int lv = d.lowest_level(p, ind);
      if (lv >= 0 && tile_buildable_in(tile_spec(ind, lv), d.era) &&
          tile_spec(ind, lv).cost <= d.money[at(p)]) {
        rel_mat_buildable[at(rel)][at(ind)] = 1.0f;
      }
      for (int s = 0; s < kNumBoardSlots; ++s) {
        if (d.slot_owner[at(s)] < 0 && (kBoardSlots[at(s)].allowed_mask & ind_bit(ind)) != 0) {
          if (player_nets[at(p)] == 0 || (player_nets[at(p)] & (1u << kBoardSlots[at(s)].city)) != 0) {
            rel_net_open[at(rel)][at(ind)] = true;
            break;
          }
        }
      }
    }
  }

  std::array<int, Cfg::kPlayers> turn_rank{};
  for (int r = 0; r < Cfg::kPlayers; ++r) turn_rank[at(d.turn_order[at(r)])] = r;

  // [0..63] Physical card tokens (strictly symmetric across copies of the same CardType).
  for (int cid = 0; cid < Cfg::kDeckSize; ++cid) {
    float* tok = tok_ptr(cid);
    const int ct = kCardIdToType<NPlayers>[at(cid)];
    tok[0] = 1.0f;
    tok[1] = is_location_card_type(ct) ? 1.0f : 0.0f;
    tok[2] = is_industry_card_type(ct) ? 1.0f : 0.0f;
    tok[3] = (pool.status[at(cid)] == kCardOwnHand) ? 1.0f : 0.0f;
    tok[4] = (pool.status[at(cid)] == kCardPublicDiscard) ? 1.0f : 0.0f;
    tok[5] = (pool.status[at(cid)] == kCardUnseenPool) ? 1.0f : 0.0f;
    tok[6] = static_cast<float>(pool.total_ct[at(ct)]) / 8.0f;
    tok[7] = static_cast<float>(pool.own_ct[at(ct)]) / 8.0f;
    tok[8] = static_cast<float>(pool.disc_ct[at(ct)]) / 8.0f;
    tok[9] = static_cast<float>(pool.unseen_ct[at(ct)]) / 8.0f;
    tok[10] = (pool.total_unseen > 0)
                  ? clamp01(static_cast<float>(pool.unseen_ct[at(ct)]) / static_cast<float>(pool.total_unseen))
                  : 0.0f;
    tok[11] = static_cast<float>(ct + 1) / static_cast<float>(kNumCardTypes);

    if (is_location_card_type(ct)) {
      const int city = card_type_city(ct);
      tok[12] = (player_nets[at(me)] & (1u << city)) ? 1.0f : 0.0f;
      tok[13] = static_cast<float>(city_empty[at(city)]) / 4.0f;
      tok[14] = static_cast<float>(city_built[at(city)]) / 4.0f;
      int sum_build = 0;
      for (int rel = 1; rel < Cfg::kPlayers; ++rel) {
        const int opp = (me + rel) % Cfg::kPlayers;
        tok[14 + rel] = (player_nets[at(opp)] & (1u << city)) ? 1.0f : 0.0f;
        tok[17 + rel] = mem.link_reached_unbuilt[at(opp)][at(city)] ? 1.0f : 0.0f;
        tok[20 + rel] = clamp01(static_cast<float>(mem.missed_build_opp[at(opp)][at(city)]) / 6.0f);
        sum_build += mem.build_played[at(opp)][at(ct)];
      }
      tok[24] = can_build_with_card(d, me, ct, true) ? 1.0f : 0.0f;
      tok[25] = static_cast<float>(own_city_built[at(me)][at(city)]) / 4.0f;
      for (int ind = 0; ind < kNumIndustries; ++ind) {
        tok[26 + ind] = (city_allowed[at(city)] & ind_bit(ind)) ? 1.0f : 0.0f;
      }
      tok[31] = clamp01(static_cast<float>(sum_build) / 4.0f);
      for (int rel = 1; rel < Cfg::kPlayers; ++rel) {
        const int opp = (me + rel) % Cfg::kPlayers;
        const int d_db = mem.draws_since_db_city[at(opp)][at(city)];
        tok[34 + rel] = (d_db >= 0) ? std::exp(-0.35f * static_cast<float>(d_db)) : 0.0f;
        tok[37 + rel] = can_build_with_card(d, opp, ct, true) ? 1.0f : 0.0f;
        float syn = 0.0f;
        if (ship_unlocked_buildable[at(opp)] && (city_open_allowed[at(city)] & ind_bit(kIndShipyard)) != 0) {
          syn = 1.0f;
        } else if (unsellable_mills[at(opp)] > 0 && (city_open_allowed[at(city)] & ind_bit(kIndPort)) != 0) {
          syn = 0.8f;
        }
        tok[40 + rel] = syn;
        tok[43 + rel] = clamp01(static_cast<float>(mem.fuel_discarded[at(opp)][at(ct)]) / 4.0f);
      }
    } else {
      const int ind = card_type_industry(ct);
      tok[12 + ind] = 1.0f;
      for (int rel = 1; rel < Cfg::kPlayers; ++rel) {
        const int opp = (me + rel) % Cfg::kPlayers;
        tok[16 + rel] = rel_mat_buildable[at(rel)][at(ind)];
        tok[19 + rel] = rel_net_open[at(rel)][at(ind)] ? 1.0f : 0.0f;
        tok[22 + rel] = clamp01(static_cast<float>(mem.fuel_discarded[at(opp)][at(ct)]) / 4.0f);
        tok[25 + rel] = clamp01(static_cast<float>(mem.build_played[at(opp)][at(ct)]) / 4.0f);
      }
      tok[29] = rel_mat_buildable[0][at(ind)];
      tok[30] = clamp01(static_cast<float>(empty_slots_for_ind[at(ind)]) / 20.0f);
      tok[31] = can_build_with_card(d, me, ct, true) ? 1.0f : 0.0f;
      for (int rel = 1; rel < Cfg::kPlayers; ++rel) {
        const int opp = (me + rel) % Cfg::kPlayers;
        const int d_db = mem.draws_since_db_ind[at(opp)][at(ind)];
        tok[34 + rel] = (d_db >= 0) ? std::exp(-0.35f * static_cast<float>(d_db)) : 0.0f;
        tok[37 + rel] = can_build_with_card(d, opp, ct, true) ? 1.0f : 0.0f;
        float syn = 0.0f;
        if (ind == kIndShipyard && ship_unlocked_buildable[at(opp)]) syn = 1.0f;
        else if (ind == kIndPort && unsellable_mills[at(opp)] > 0) syn = 0.8f;
        tok[40 + rel] = syn;
        const int lv_opp = d.lowest_level(opp, ind);
        const bool can_with_loan =
            (lv_opp >= 0 && tile_buildable_in(tile_spec(ind, lv_opp), d.era) &&
             rel_net_open[at(rel)][at(ind)] &&
             tile_spec(ind, lv_opp).cost <= d.money[at(opp)] + (loans_allowed(d) ? 30 : 0));
        tok[43 + rel] = can_with_loan ? 1.0f : 0.0f;
      }
    }
    tok[32] = prob_any_opp_holds(pool.total_unseen, pool.unseen_ct[at(ct)], opp_hands);
    tok[33] = (perfect_endgame && pool.unseen_ct[at(ct)] > 0) ? 1.0f : 0.0f;
    tok[34] = deck_unseen_ratio;
    tok[47] = perfect_endgame ? clamp01(static_cast<float>(pool.unseen_ct[at(ct)]) / 4.0f) : 0.0f;
  }

  // [64] Global context token.
  {
    float* g = tok_ptr(kCardTokens);
    g[0] = 1.0f;
    g[1] = static_cast<float>(Cfg::kPlayers) / 4.0f;
    g[2] = (d.era == kEraRail) ? 1.0f : 0.0f;
    g[3] = static_cast<float>(d.round) / static_cast<float>(Cfg::kRoundsPerEra);
    g[4] = static_cast<float>(d.phase) / 16.0f;
    g[5] = static_cast<float>(d.deck_size) / static_cast<float>(Cfg::kDeckSize);
    g[6] = static_cast<float>(d.under_deck_size) / static_cast<float>(Cfg::kPlayers);
    g[7] = static_cast<float>(pool.total_unseen) / static_cast<float>(Cfg::kDeckSize);
    g[8] = static_cast<float>(d.coal_market) / static_cast<float>(kCoalMarketCap);
    g[9] = static_cast<float>(d.iron_market) / static_cast<float>(kIronMarketCap);
    g[10] = static_cast<float>(d.distant_market_pos) / static_cast<float>(kDcmClosedPos);
    g[11] = static_cast<float>(d.distant_deck_size) / static_cast<float>(Cfg::kNumDcmTiles);
    g[12] = loans_allowed(d) ? 1.0f : 0.0f;
    g[13] = d.virtual_link_enabled ? 1.0f : 0.0f;
    g[14] = static_cast<float>(d.actions_left) / 2.0f;
    if (d.current_player >= 0 && d.current_player < Cfg::kPlayers) {
      g[15 + ((d.current_player - me + Cfg::kPlayers) % Cfg::kPlayers)] = 1.0f;
    }
    g[19] = clamp01(static_cast<float>(mem.total_events) / 100.0f);
    g[20] = (d.pending_action >= 0) ? static_cast<float>(d.pending_action + 1) / 11.0f : 0.0f;
    g[21] = (d.pending_card1 >= 0)
                ? static_cast<float>(d.pending_card1 + 1) / static_cast<float>(kNumCardTypes)
                : 0.0f;
    g[22] = static_cast<float>(opp_hands) / static_cast<float>(3 * kHandSize);
    g[23] = perfect_endgame ? 1.0f : 0.0f;
    g[24] = static_cast<float>(d.deck_size + d.under_deck_size) / static_cast<float>(Cfg::kDeckSize);
    g[25] = (cubes_everywhere(d, kIndCoalMine) == 0) ? 1.0f : 0.0f;
    g[26] = (cubes_everywhere(d, kIndIronWorks) == 0) ? 1.0f : 0.0f;
    g[27] = static_cast<float>(std::max(0, Cfg::kRoundsPerEra - static_cast<int>(d.round))) /
            static_cast<float>(Cfg::kRoundsPerEra);
    g[28] = deck_unseen_ratio;
    g[29] = (pool.total_unseen > 0)
                ? clamp01(static_cast<float>(opp_hands) / static_cast<float>(pool.total_unseen))
                : 0.0f;
  }

  // [65..68] 4 Relative-seat player summary tokens (0 = observer, 1..NPlayers-1 = opps, padded 0).
  for (int rel = 0; rel < Cfg::kPlayers; ++rel) {
    const int p = (me + rel) % Cfg::kPlayers;
    float* pt = tok_ptr(kCardTokens + 1 + rel);
    pt[0] = 1.0f;
    pt[1] = (rel == 0) ? 1.0f : 0.0f;
    pt[2 + rel] = 1.0f;
    pt[6] = clamp01(static_cast<float>(d.money[at(p)]) / 60.0f);
    pt[7] = clamp01(static_cast<float>(income_level(d.income_space[at(p)]) + 10) / 40.0f);
    pt[8] = clamp01(static_cast<float>(d.vp[at(p)]) / 160.0f);
    pt[9] = static_cast<float>(d.links_left[at(p)]) / static_cast<float>(kLinksPerPlayer);
    pt[10] = static_cast<float>(d.hand_size[at(p)]) / static_cast<float>(kHandSize);
    pt[11] = clamp01(static_cast<float>(d.public_discard_count[at(p)]) / 16.0f);
    pt[12] = clamp01(static_cast<float>(d.round_spent[at(p)]) / 40.0f);
    pt[13] = static_cast<float>(turn_rank[at(p)]) / static_cast<float>(std::max(1, Cfg::kPlayers - 1));
    pt[14] = static_cast<float>(net_city_cnt[at(p)]) / static_cast<float>(kNumCities);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      pt[15 + ind] = clamp01(static_cast<float>(built_ind[at(p)][at(ind)]) / 6.0f);
      pt[20 + ind] = static_cast<float>(std::max(0, d.lowest_level(p, ind))) / 4.0f;
      pt[25 + ind] = clamp01(static_cast<float>(unflipped_ind[at(p)][at(ind)]) / 4.0f);
    }
    pt[30] = clamp01(static_cast<float>(mem.loans_taken[at(p)]) / 6.0f);
    pt[31] = clamp01(static_cast<float>(mem.passes_count[at(p)]) / 6.0f);
    pt[32] = clamp01(static_cast<float>(mem.cards_played_era[at(p)]) / 20.0f);
    pt[33] = clamp01(static_cast<float>(mem.cards_drawn_era[at(p)]) / 16.0f);
    pt[34] = mem.old_card_retention_ratio(p, d.hand_size[at(p)]);
    pt[35] = clamp01(static_cast<float>(mem.double_build_count[at(p)]) / 4.0f);
    pt[36] = clamp01(static_cast<float>(mem.develop_count[at(p)]) / 6.0f);
    pt[37] = (d.mat_counts[at(p)][at(kIndShipyard)][0] == 0) ? 1.0f : 0.0f;
    pt[38] = static_cast<float>(d.mat_counts[at(p)][at(kIndShipyard)][0]) / 2.0f;
    pt[39] = clamp01(static_cast<float>(unsellable_mills[at(p)]) / 4.0f);
    pt[40] = clamp01(static_cast<float>(d.money[at(p)] + income_level(d.income_space[at(p)])) / 60.0f);
  }

  // [69..87] 19 Recent public event tokens (most recent first).
  const int n_hist = static_cast<int>(mem.history.size());
  for (int k = 0; k < kBeliefMaxHistory && k < n_hist; ++k) {
    const auto& r = mem.history[at(n_hist - 1 - k)];
    float* et = tok_ptr(kCardTokens + 5 + k);
    et[0] = 1.0f;
    et[1] = clamp01(static_cast<float>(mem.total_events - r.step) / 60.0f);
    if (r.actor >= 0 && r.actor < Cfg::kPlayers) {
      et[2 + ((r.actor - me + Cfg::kPlayers) % Cfg::kPlayers)] = 1.0f;
    }
    if (r.kind >= 1 && r.kind <= 4) et[5 + r.kind] = 1.0f;
    et[28] = (r.era == kEraRail) ? 1.0f : 0.0f;
    et[29] = static_cast<float>(r.round) / static_cast<float>(Cfg::kRoundsPerEra);
    et[30] = r.in_network ? 1.0f : 0.0f;
    et[31] = (r.flags & 1) ? 1.0f : 0.0f;
    if (r.kind == 1) {
      if (r.macro_or_ind >= 0 && r.macro_or_ind <= 10) et[12 + r.macro_or_ind] = 1.0f;
      if (r.card_or_city >= 0) {
        et[23] = is_location_card_type(r.card_or_city) ? 1.0f : 0.0f;
        et[24] = is_industry_card_type(r.card_or_city) ? 1.0f : 0.0f;
        et[25] = static_cast<float>(r.card_or_city + 1) / static_cast<float>(kNumCardTypes);
      }
      if (r.target_loc >= 0) et[26] = static_cast<float>(r.target_loc + 1) / static_cast<float>(kNumLocations);
    } else if (r.kind == 2) {
      if (r.macro_or_ind >= 0 && r.macro_or_ind < kNumIndustries) et[12 + r.macro_or_ind] = 1.0f;
      if (r.card_or_city >= 0) et[26] = static_cast<float>(r.card_or_city + 1) / static_cast<float>(kNumLocations);
    } else if (r.kind == 3) {
      if (r.card_or_city >= 0) et[26] = static_cast<float>(r.card_or_city + 1) / static_cast<float>(kNumLocations);
      if (r.target_loc >= 0) et[27] = static_cast<float>(r.target_loc + 1) / static_cast<float>(kNumLocations);
    } else if (r.kind == 4) {
      et[32] = clamp01(static_cast<float>(r.macro_or_ind) / 8.0f);
    }
  }
}

template <int NPlayers>
void BrassLancashireBeliefLabelExtractor<NPlayers>::extract(
    const IGameState& truth_state, int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining, std::vector<int>* out_alive) const {
  using Cfg = BrassLancashireConfig<NPlayers>;
  out_hand_counts->assign(at(NPlayers - 1), std::vector<int>(at(kBeliefClasses), 0));
  out_remaining->assign(at(kBeliefClasses), 0);
  out_alive->assign(at(NPlayers - 1), 0);
  if (observer < 0 || observer >= Cfg::kPlayers) return;

  const auto& d = checked_cast<const BrassLancashireState<NPlayers>>(truth_state).data;
  const CanonicalCardPool pool = compute_canonical_pool(d, observer);
  for (int cid = 0; cid < Cfg::kDeckSize; ++cid) {
    if (pool.status[at(cid)] == kCardUnseenPool) (*out_remaining)[at(cid)] = 1;
  }
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    std::size_t cursor = 0;
    const auto& cids = pool.unseen_cids[at(ct)];
    for (int seg = 0; seg < NPlayers - 1; ++seg) {
      const int opp = (observer + 1 + seg) % Cfg::kPlayers;
      const int cnt = d.count_card_type_in_hand(opp, ct);
      for (int k = 0; k < cnt; ++k) {
        if (cursor >= cids.size()) {
          throw std::logic_error("brasslancashire belief labels: opp hand exceeds unseen pool");
        }
        (*out_hand_counts)[at(seg)][at(cids[cursor++])] = 1;
        (*out_alive)[at(seg)] += 1;
      }
    }
  }
}

template class BrassLancashireBeliefTracker<2>;
template class BrassLancashireBeliefTracker<3>;
template class BrassLancashireBeliefTracker<4>;
template class BrassLancashireBeliefFeatureExtractor<2>;
template class BrassLancashireBeliefFeatureExtractor<3>;
template class BrassLancashireBeliefFeatureExtractor<4>;
template class BrassLancashireBeliefLabelExtractor<2>;
template class BrassLancashireBeliefLabelExtractor<3>;
template class BrassLancashireBeliefLabelExtractor<4>;

}  // namespace board_ai::brasslancashire
