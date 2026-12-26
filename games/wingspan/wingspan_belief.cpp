#include "wingspan_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "wingspan_rules.h"

namespace board_ai::wingspan {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) noexcept {
  return v < lo ? lo : (v > hi ? hi : v);
}

double log_factorial_local(int n) {
  static const std::array<double, 256> kTable = [] {
    std::array<double, 256> t{};
    for (std::size_t i = 1; i < t.size(); ++i) {
      t[i] = t[i - 1] + std::log(static_cast<double>(i));
    }
    return t;
  }();
  if (n < 0) return -std::numeric_limits<double>::infinity();
  return n < 256 ? kTable[at(n)] : std::lgamma(static_cast<double>(n) + 1.0);
}

double log_choose_local(int n, int k) {
  if (k < 0 || k > n) return -std::numeric_limits<double>::infinity();
  return log_factorial_local(n) - log_factorial_local(k) - log_factorial_local(n - k);
}

void push_event_ring(WingspanBeliefMemory& mem, int kind, int actor, int arg0 = -1,
                     int arg1 = -1, int arg2 = 0) noexcept {
  mem.event_ring[at(mem.event_head)] = WingspanPublicEventRecord{kind, actor, arg0, arg1, arg2};
  mem.event_head = (mem.event_head + 1) % kNumBeliefEventHistory;
  if (mem.event_count < kNumBeliefEventHistory) ++mem.event_count;
}

}  // namespace

const std::vector<int>& wingspan_belief_class_groups() {
  static const std::vector<int> kGroups = [] {
    std::vector<int> g(at(kNumBeliefClasses), 1);
    for (int i = 0; i < kNumBonuses; ++i) g[at(i)] = 0;
    return g;
  }();
  return kGroups;
}

// Reads ONLY viz=1 slots for `observer` plus perspective-invariant tracker memory.
UnseenBirdInfo collect_unseen_birds(const WingspanData& d, int observer,
                                    const WingspanBeliefMemory* mem) {
  const int opp = 1 - observer;
  UnseenBirdInfo u;
  std::array<std::uint8_t, kNumBirds> accounted{};

  for (int b = 0; b < kNumBirds; ++b) {
    if (!d.is_bird_enabled(b)) {
      accounted[at(b)] = 1;
      continue;
    }
    if (d.hand_has_bird[at(observer)][at(b)] == 1) accounted[at(b)] = 1;
    if (d.bird_known_tucked[at(b)] == 1) accounted[at(b)] = 1;
    if (d.bird_known_discarded[at(b)] == 1) {
      accounted[at(b)] = 1;
      u.known_discarded_birds.push_back(b);
    }
  }
  for (int i = 0; i < kStartDealBirds; ++i) {
    const int sb = d.setup_dealt_birds[at(observer)][at(i)];
    if (sb >= 0 && sb < kNumBirds) accounted[at(sb)] = 1;
  }
  for (int i = 0; i < kTraySize; ++i) {
    const int tb = d.tray_birds[at(i)];
    if (tb >= 0 && tb < kNumBirds) accounted[at(tb)] = 1;
  }
  for (int i = 0; i < kMaxDisplayBirds; ++i) {
    const int db = d.display_birds[at(i)];
    if (db >= 0 && db < kNumBirds) accounted[at(db)] = 1;
  }
  if (d.pending_bird >= 0 && d.pending_bird < kNumBirds) {
    accounted[at(d.pending_bird)] = 1;
  }
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
        const int sb = d.slot_bird[at(p)][at(h)][at(c)];
        if (sb >= 0 && sb < kNumBirds) accounted[at(sb)] = 1;
      }
    }
  }

  if (d.phase != kPhaseSetup) {
    for (int b = 0; b < kNumBirds; ++b) {
      const bool pub_known = (d.hand_known_public[at(opp)][at(b)] == 1) ||
                             (mem && mem->known_hand[at(opp)][at(b)] == 1);
      if (pub_known && accounted[at(b)] == 0 &&
          static_cast<int>(u.known_opp_birds.size()) < d.hand_count[at(opp)]) {
        accounted[at(b)] = 1;
        u.known_opp_birds.push_back(b);
        u.in_known_opp[at(b)] = 1;
      }
    }
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_maybe_public[at(opp)][at(b)] == 1 && accounted[at(b)] == 0) {
        u.maybe_opp_birds.push_back(b);
        u.in_maybe_opp[at(b)] = 1;
      }
    }
  }

  for (int b = 0; b < kNumBirds; ++b) {
    if (accounted[at(b)] == 0) {
      u.unseen_birds.push_back(b);
      u.in_unseen[at(b)] = 1;
    }
  }
  return u;
}

namespace {

struct UnseenBonusInfo {
  std::vector<int> seen_discarded_by_me;
  std::vector<int> unseen_bonuses;
  std::array<std::uint8_t, kNumBonuses> in_unseen{};
};

// Reads ONLY viz=1 bonus slots for `observer` (own bonuses, own setup/pending choices, public/seen discards).
UnseenBonusInfo collect_unseen_bonuses(const WingspanData& d, int observer) {
  UnseenBonusInfo u;
  std::array<std::uint8_t, kNumBonuses> accounted{};
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!d.is_bonus_enabled(bn)) {
      accounted[at(bn)] = 1;
      continue;
    }
    if (d.bonus_has_card[at(observer)][at(bn)] == 1) accounted[at(bn)] = 1;
  }
  for (int i = 0; i < kStartDealBonuses; ++i) {
    const int bn = d.setup_dealt_bonuses[at(observer)][at(i)];
    if (bn >= 0 && bn < kNumBonuses) accounted[at(bn)] = 1;
  }
  for (int i = 0; i < kMaxBonusDrawChoices; ++i) {
    const int bn = d.pending_bonus_choices[at(observer)][at(i)];
    if (bn >= 0 && bn < kNumBonuses) accounted[at(bn)] = 1;
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (accounted[at(bn)] == 0 &&
        (d.bonus_known_discarded[at(bn)] == 1 ||
         d.seen_discarded_bonuses[at(observer)][at(bn)] == 1)) {
      accounted[at(bn)] = 1;
      u.seen_discarded_by_me.push_back(bn);
    }
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (accounted[at(bn)] == 0) {
      u.unseen_bonuses.push_back(bn);
      u.in_unseen[at(bn)] = 1;
    }
  }
  return u;
}

// Enforces disjoint segment pools (seg0 = 0..25 bonuses, seg1 = 26..205 birds) during
// `belief_sequence::sample` and applies exact combinatorial log-prior correction on seg0
// so zero logits match `Cursor::write_log_prior(..., class_groups, 0)` exactly.
class WingspanSegmentPoolEvaluator final : public IBeliefEvaluator {
 public:
  WingspanSegmentPoolEvaluator(const IBeliefEvaluator& inner, const BeliefSequenceLayout& layout,
                               const UnseenBonusInfo& ub, const UnseenBirdInfo& ubi,
                               int need_bonuses, int need_birds)
      : inner_(inner),
        classes_(layout.classes),
        pdim_(belief_sequence::prefix_dim(layout)),
        need_bonuses_(need_bonuses),
        need_birds_(need_birds) {
    for (int bn : ub.unseen_bonuses) {
      if (bn >= 0 && bn < kNumBonuses) in_seg0_[at(bn)] = 1;
    }
    for (int b : ubi.unseen_birds) {
      if (b >= 0 && b < kNumBirds) in_seg1_[at(kNumBonuses + b)] = 1;
    }
  }

  bool evaluate(const std::vector<float>& features, std::vector<float>* logits) const override {
    return inner_.evaluate(features, logits);
  }

  void evaluate_steps(const std::vector<float>& features, const std::vector<float>& prefixes,
                      int rows, std::vector<float>* logits) const override {
    inner_.evaluate_steps(features, prefixes, rows, logits);
    if (static_cast<int>(logits->size()) != rows * classes_) return;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    int total_seg1_pool = 0;
    for (int c = kNumBonuses; c < kNumBeliefClasses; ++c) total_seg1_pool += in_seg1_[at(c)];

    for (int r = 0; r < rows; ++r) {
      const float* pref = prefixes.data() + static_cast<std::size_t>(r * pdim_);
      const bool seg0 = pref[2 * classes_] > 0.5f;
      const float* seg_chosen = pref + (seg0 ? 0 : classes_);
      int chosen = 0, last = -1;
      for (int c = 0; c < classes_; ++c) {
        if (seg_chosen[c] > 0.5f) {
          ++chosen;
          last = c;
        }
      }
      float* z = logits->data() + static_cast<std::size_t>(r * classes_);
      if (seg0) {
        const int need0 = need_bonuses_ - chosen;
        int above_seg0 = 0;
        for (int c = classes_ - 1; c >= kNumBonuses; --c) z[c] = kNegInf;
        for (int c = kNumBonuses - 1; c >= 0; --c) {
          const bool in_pool = (in_seg0_[at(c)] != 0) && (seg_chosen[c] <= 0.5f);
          if (c <= last || !in_pool || above_seg0 < need0 - 1) {
            z[c] = kNegInf;
          } else {
            const int above_union = above_seg0 + total_seg1_pool;
            z[c] += static_cast<float>(log_choose_local(above_seg0, need0 - 1) -
                                       log_choose_local(above_union, need0 - 1));
          }
          if (in_pool) ++above_seg0;
        }
      } else {
        const int need1 = need_birds_ - chosen;
        int above_seg1 = 0;
        for (int c = classes_ - 1; c >= 0; --c) {
          const bool in_pool = (c >= kNumBonuses) && (in_seg1_[at(c)] != 0) && (seg_chosen[c] <= 0.5f);
          if (c <= last || !in_pool || above_seg1 < need1 - 1) z[c] = kNegInf;
          if (in_pool) ++above_seg1;
        }
      }
    }
  }

 private:
  const IBeliefEvaluator& inner_;
  int classes_ = 0;
  int pdim_ = 0;
  std::array<std::uint8_t, kNumBeliefClasses> in_seg0_{};
  std::array<std::uint8_t, kNumBeliefClasses> in_seg1_{};
  int need_bonuses_ = 0;
  int need_birds_ = 0;
};

int bonus_qualifying_count(const WingspanData& d, int player, int bonus_id) noexcept {
  const auto& bs = kBonusSpecs[at(bonus_id)];
  int q = 0;
  switch (bs.kind) {
    case kBonusBirdMask:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(player)][at(h)]; ++c) {
          if (bs.MatchesBird(d.slot_bird[at(player)][at(h)][at(c)])) ++q;
        }
      }
      return q;
    case kBonusBirdsWith4PlusEggs:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(player)][at(h)]; ++c) {
          if (d.slot_eggs[at(player)][at(h)][at(c)] >= 4) ++q;
        }
      }
      return q;
    case kBonusMinHabitatBirds:
      return std::min({static_cast<int>(d.hab_count[at(player)][0]),
                       static_cast<int>(d.hab_count[at(player)][1]),
                       static_cast<int>(d.hab_count[at(player)][2])});
    case kBonusBirdsWith1PlusEggs:
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[at(player)][at(h)]; ++c) {
          if (d.slot_eggs[at(player)][at(h)][at(c)] >= 1) ++q;
        }
      }
      return q;
    case kBonusHandSizeAtEnd:
      return d.hand_count[at(player)];
  }
  return 0;
}

}  // namespace

void WingspanBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  mem_ = WingspanBeliefMemory{};
  cached_samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (auto it = payload.find("setup_sealed"); it != payload.end() && it->second.type() == typeid(int)) {
    mem_.setup_sealed = std::any_cast<int>(it->second) != 0;
  }
  auto load_1d = [&](const char* key, auto& arr) {
    if (auto it = payload.find(key); it != payload.end()) {
      const auto v = any_int_list(it->second, key);
      for (int p = 0; p < kNumPlayers && p < static_cast<int>(v.size()); ++p) arr[at(p)] = v[at(p)];
    }
  };
  auto load_2d = [&](const char* key, auto& arr, int cols) {
    if (auto it = payload.find(key); it != payload.end()) {
      const auto v = any_int_list(it->second, key);
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < cols; ++c) {
          const int idx = p * cols + c;
          if (idx < static_cast<int>(v.size())) {
            arr[at(p)][at(c)] = static_cast<std::remove_reference_t<decltype(arr[0][0])>>(v[at(idx)]);
          }
        }
      }
    }
  };
  load_1d("setup_commits", mem_.setup_commits);
  load_1d("setup_kept_birds", mem_.setup_kept_birds);
  load_1d("setup_kept_food", mem_.setup_kept_food);
  load_1d("setup_kept_food_mask", mem_.setup_kept_food_mask);
  load_1d("tray_takes", mem_.tray_takes);
  load_1d("deck_draws_total", mem_.deck_draws_total);
  load_1d("deck_draws_over_tray", mem_.deck_draws_over_tray);
  load_1d("tray_pass_events", mem_.tray_pass_events);
  load_1d("tray_picked_egg4", mem_.tray_picked_egg4);
  load_1d("tray_passed_egg4", mem_.tray_passed_egg4);
  load_1d("tray_passed_affordable_egg4", mem_.tray_passed_affordable_egg4);
  load_1d("post_bonus_tray_takes", mem_.post_bonus_tray_takes);
  load_1d("post_bonus_tray_passes", mem_.post_bonus_tray_passes);
  load_1d("post_bonus_picked_egg4", mem_.post_bonus_picked_egg4);
  load_1d("post_bonus_passed_aff_egg4", mem_.post_bonus_passed_aff_egg4);
  load_1d("extra_bonuses_drawn", mem_.extra_bonuses_drawn);
  load_1d("hidden_tucks", mem_.hidden_tucks);
  load_1d("hidden_discards", mem_.hidden_discards);

  load_2d("rejected_bonuses", mem_.rejected_bonuses, kNumBonuses);
  load_2d("maybe_survival_permille", mem_.maybe_survival_permille, kNumBirds);
  load_2d("tucks_since_take", mem_.tucks_since_take, kNumBirds);
  load_2d("tray_hab_picks", mem_.tray_hab_picks, kNumHabitats);
  load_2d("tray_nest_picks", mem_.tray_nest_picks, 5);
  load_2d("tray_food_picks", mem_.tray_food_picks, kNumFoods);
  load_2d("tray_bonus_matches", mem_.tray_bonus_matches, kNumBonuses);
  load_2d("tray_passed_hab", mem_.tray_passed_hab, kNumHabitats);
  load_2d("tray_passed_nest", mem_.tray_passed_nest, 5);
  load_2d("tray_passed_bonus", mem_.tray_passed_bonus, kNumBonuses);
  load_2d("tray_passed_affordable_bonus", mem_.tray_passed_affordable_bonus, kNumBonuses);
  load_2d("post_bonus_tray_matches", mem_.post_bonus_tray_matches, kNumBonuses);
  load_2d("post_bonus_tray_passed_aff", mem_.post_bonus_tray_passed_aff, kNumBonuses);
  load_2d("post_bonus_played_matches", mem_.post_bonus_played_matches, kNumBonuses);
  load_2d("played_hab", mem_.played_hab, kNumHabitats);
  load_2d("played_nest", mem_.played_nest, 5);

  if (auto it = payload.find("setup_discarded_birds"); it != payload.end()) {
    for (int b : any_int_list(it->second, "setup_discarded_birds")) {
      if (b >= 0 && b < kNumBirds) mem_.setup_discarded_birds[at(b)] = 1;
    }
  }
  const bool has_surv_key = (payload.find("maybe_survival_permille") != payload.end());
  for (int p = 0; p < kNumPlayers; ++p) {
    const std::string sd_key = (p == 0) ? "setup_discarded_p0" : "setup_discarded_p1";
    if (auto it = payload.find(sd_key); it != payload.end()) {
      for (int b : any_int_list(it->second, sd_key.c_str())) {
        if (b >= 0 && b < kNumBirds) mem_.setup_discarded_by_seat[at(p)][at(b)] = 1;
      }
    }
    const std::string key = (p == 0) ? "known_hand_p0" : "known_hand_p1";
    if (auto it = payload.find(key); it != payload.end()) {
      for (int b : any_int_list(it->second, key.c_str())) {
        if (b >= 0 && b < kNumBirds) {
          mem_.known_hand[at(p)][at(b)] = 1;
          if (!has_surv_key) mem_.maybe_survival_permille[at(p)][at(b)] = 1000;
        }
      }
    }
  }
  if (auto it = payload.find("event_ring"); it != payload.end()) {
    const auto ev = any_int_list(it->second, "event_ring");
    if (ev.size() >= 2 + static_cast<std::size_t>(kNumBeliefEventHistory * 5)) {
      mem_.event_head = std::clamp(ev[0], 0, kNumBeliefEventHistory - 1);
      mem_.event_count = std::clamp(ev[1], 0, kNumBeliefEventHistory);
      for (int i = 0; i < kNumBeliefEventHistory; ++i) {
        const std::size_t base = 2 + static_cast<std::size_t>(i * 5);
        mem_.event_ring[at(i)] = WingspanPublicEventRecord{
            ev[base + 0], ev[base + 1], ev[base + 2], ev[base + 3], ev[base + 4]};
      }
    }
  }

  if (perspective < 0 || perspective >= kNumPlayers) return;
  auto* st = dynamic_cast<WingspanState*>(&state);
  if (!st) return;
  auto& d = st->data;

  if (auto it = payload.find("own_hand"); it != payload.end()) {
    d.hand_has_bird[at(perspective)].fill(0);
    for (int b : any_int_list(it->second, "own_hand")) {
      if (b >= 0 && b < kNumBirds) d.hand_has_bird[at(perspective)][at(b)] = 1;
    }
  }
  if (auto it = payload.find("own_bonuses"); it != payload.end()) {
    d.bonus_has_card[at(perspective)].fill(0);
    for (int bn : any_int_list(it->second, "own_bonuses")) {
      if (bn >= 0 && bn < kNumBonuses) d.bonus_has_card[at(perspective)][at(bn)] = 1;
    }
  }
  if (auto it = payload.find("own_seen_discarded_bonuses"); it != payload.end()) {
    d.seen_discarded_bonuses[at(perspective)].fill(0);
    for (int bn : any_int_list(it->second, "own_seen_discarded_bonuses")) {
      if (bn >= 0 && bn < kNumBonuses) d.seen_discarded_bonuses[at(perspective)][at(bn)] = 1;
    }
  }
  if (auto it = payload.find("own_setup_birds"); it != payload.end()) {
    const auto v = any_int_list(it->second, "own_setup_birds");
    for (int i = 0; i < kStartDealBirds && i < static_cast<int>(v.size()); ++i) {
      d.setup_dealt_birds[at(perspective)][at(i)] = static_cast<std::int16_t>(v[at(i)]);
    }
  }
  if (auto it = payload.find("own_setup_bonuses"); it != payload.end()) {
    const auto v = any_int_list(it->second, "own_setup_bonuses");
    for (int i = 0; i < kStartDealBonuses && i < static_cast<int>(v.size()); ++i) {
      d.setup_dealt_bonuses[at(perspective)][at(i)] = static_cast<std::int8_t>(v[at(i)]);
    }
  }
  if (auto it = payload.find("own_pending_commits"); it != payload.end()) {
    const auto v = any_int_list(it->second, "own_pending_commits");
    for (int i = 0; i < 3 && i < static_cast<int>(v.size()); ++i) {
      d.pending_commits[at(perspective)][at(i)] = static_cast<std::int8_t>(v[at(i)]);
    }
  }
  if (auto it = payload.find("own_pending_bonus_choices"); it != payload.end()) {
    const auto v = any_int_list(it->second, "own_pending_bonus_choices");
    for (int i = 0; i < kMaxBonusDrawChoices && i < static_cast<int>(v.size()); ++i) {
      d.pending_bonus_choices[at(perspective)][at(i)] = static_cast<std::int8_t>(v[at(i)]);
    }
  }
}

AnyMap WingspanBeliefTracker::serialize() const {
  AnyMap m;
  m["setup_sealed"] = std::any(mem_.setup_sealed ? 1 : 0);
  auto ser_1d = [&](const char* key, const auto& arr) {
    m[key] = std::any(std::vector<int>{arr[0], arr[1]});
  };
  ser_1d("setup_commits", mem_.setup_commits);
  ser_1d("setup_kept_birds", mem_.setup_kept_birds);
  ser_1d("setup_kept_food", mem_.setup_kept_food);
  ser_1d("setup_kept_food_mask", mem_.setup_kept_food_mask);
  ser_1d("tray_takes", mem_.tray_takes);
  ser_1d("deck_draws_total", mem_.deck_draws_total);
  ser_1d("deck_draws_over_tray", mem_.deck_draws_over_tray);
  ser_1d("tray_pass_events", mem_.tray_pass_events);
  ser_1d("tray_picked_egg4", mem_.tray_picked_egg4);
  ser_1d("tray_passed_egg4", mem_.tray_passed_egg4);
  ser_1d("tray_passed_affordable_egg4", mem_.tray_passed_affordable_egg4);
  ser_1d("post_bonus_tray_takes", mem_.post_bonus_tray_takes);
  ser_1d("post_bonus_tray_passes", mem_.post_bonus_tray_passes);
  ser_1d("post_bonus_picked_egg4", mem_.post_bonus_picked_egg4);
  ser_1d("post_bonus_passed_aff_egg4", mem_.post_bonus_passed_aff_egg4);
  ser_1d("extra_bonuses_drawn", mem_.extra_bonuses_drawn);
  ser_1d("hidden_tucks", mem_.hidden_tucks);
  ser_1d("hidden_discards", mem_.hidden_discards);

  std::vector<int> sdisc;
  for (int b = 0; b < kNumBirds; ++b) {
    if (mem_.setup_discarded_birds[at(b)] == 1) sdisc.push_back(b);
  }
  m["setup_discarded_birds"] = std::any(std::move(sdisc));

  for (int p = 0; p < kNumPlayers; ++p) {
    std::vector<int> sdp, kh;
    for (int b = 0; b < kNumBirds; ++b) {
      if (mem_.setup_discarded_by_seat[at(p)][at(b)] == 1) sdp.push_back(b);
      if (mem_.known_hand[at(p)][at(b)] == 1) kh.push_back(b);
    }
    m[p == 0 ? "setup_discarded_p0" : "setup_discarded_p1"] = std::any(std::move(sdp));
    m[p == 0 ? "known_hand_p0" : "known_hand_p1"] = std::any(std::move(kh));
  }

  auto ser_2d = [&](const char* key, const auto& arr, int cols) {
    std::vector<int> v;
    v.reserve(static_cast<std::size_t>(kNumPlayers * cols));
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int c = 0; c < cols; ++c) v.push_back(static_cast<int>(arr[at(p)][at(c)]));
    }
    m[key] = std::any(std::move(v));
  };
  ser_2d("rejected_bonuses", mem_.rejected_bonuses, kNumBonuses);
  ser_2d("maybe_survival_permille", mem_.maybe_survival_permille, kNumBirds);
  ser_2d("tucks_since_take", mem_.tucks_since_take, kNumBirds);
  ser_2d("tray_hab_picks", mem_.tray_hab_picks, kNumHabitats);
  ser_2d("tray_nest_picks", mem_.tray_nest_picks, 5);
  ser_2d("tray_food_picks", mem_.tray_food_picks, kNumFoods);
  ser_2d("tray_bonus_matches", mem_.tray_bonus_matches, kNumBonuses);
  ser_2d("tray_passed_hab", mem_.tray_passed_hab, kNumHabitats);
  ser_2d("tray_passed_nest", mem_.tray_passed_nest, 5);
  ser_2d("tray_passed_bonus", mem_.tray_passed_bonus, kNumBonuses);
  ser_2d("tray_passed_affordable_bonus", mem_.tray_passed_affordable_bonus, kNumBonuses);
  ser_2d("post_bonus_tray_matches", mem_.post_bonus_tray_matches, kNumBonuses);
  ser_2d("post_bonus_tray_passed_aff", mem_.post_bonus_tray_passed_aff, kNumBonuses);
  ser_2d("post_bonus_played_matches", mem_.post_bonus_played_matches, kNumBonuses);
  ser_2d("played_hab", mem_.played_hab, kNumHabitats);
  ser_2d("played_nest", mem_.played_nest, 5);

  std::vector<int> ev;
  ev.reserve(2 + kNumBeliefEventHistory * 5);
  ev.push_back(mem_.event_head);
  ev.push_back(mem_.event_count);
  for (int i = 0; i < kNumBeliefEventHistory; ++i) {
    const auto& r = mem_.event_ring[at(i)];
    ev.insert(ev.end(), {r.kind, r.actor, r.arg0, r.arg1, r.arg2});
  }
  m["event_ring"] = std::any(std::move(ev));
  return m;
}

AnyMap WingspanBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out = serialize();
  if (perspective < 0 || perspective >= kNumPlayers) return out;
  const auto& d = checked_cast<WingspanState>(gt_state).data;

  std::vector<int> own_hand, own_bonuses, own_seen_disc;
  for (int b = 0; b < kNumBirds; ++b) {
    if (d.hand_has_bird[at(perspective)][at(b)] == 1) own_hand.push_back(b);
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_has_card[at(perspective)][at(bn)] == 1) own_bonuses.push_back(bn);
    if (d.seen_discarded_bonuses[at(perspective)][at(bn)] == 1) own_seen_disc.push_back(bn);
  }
  std::vector<int> own_setup_birds(kStartDealBirds), own_setup_bonuses(kStartDealBonuses);
  for (int i = 0; i < kStartDealBirds; ++i) own_setup_birds[at(i)] = d.setup_dealt_birds[at(perspective)][at(i)];
  for (int i = 0; i < kStartDealBonuses; ++i) own_setup_bonuses[at(i)] = d.setup_dealt_bonuses[at(perspective)][at(i)];
  std::vector<int> own_commits = {d.pending_commits[at(perspective)][0],
                                  d.pending_commits[at(perspective)][1],
                                  d.pending_commits[at(perspective)][2]};
  std::vector<int> own_pbc = {d.pending_bonus_choices[at(perspective)][0],
                              d.pending_bonus_choices[at(perspective)][1]};

  out["own_hand"] = std::any(std::move(own_hand));
  out["own_bonuses"] = std::any(std::move(own_bonuses));
  out["own_seen_discarded_bonuses"] = std::any(std::move(own_seen_disc));
  out["own_setup_birds"] = std::any(std::move(own_setup_birds));
  out["own_setup_bonuses"] = std::any(std::move(own_setup_bonuses));
  out["own_pending_commits"] = std::any(std::move(own_commits));
  out["own_pending_bonus_choices"] = std::any(std::move(own_pbc));
  return out;
}

void WingspanBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                                 const std::vector<PublicEvent>& events) {
  cached_samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto get_int_opt = [](const AnyMap& pl, const char* key, int def_val = -1) -> int {
    auto it = pl.find(key);
    return (it != pl.end() && it->second.type() == typeid(int)) ? std::any_cast<int>(it->second) : def_val;
  };

  for (const auto& [kind, payload] : events) {
    if (kind == "setup_sealed") {
      mem_.setup_sealed = true;
      if (auto it = payload.find("kept_birds"); it != payload.end()) {
        const auto kb = any_int_list(it->second, "wingspan kept_birds");
        for (int p = 0; p < kNumPlayers && p < static_cast<int>(kb.size()); ++p) {
          mem_.setup_kept_birds[at(p)] = kb[at(p)];
          mem_.setup_kept_food[at(p)] = std::max(0, kStartKeepResourcesTotal - kb[at(p)]);
        }
      }
      if (auto it = payload.find("discarded_birds"); it != payload.end()) {
        for (int b : any_int_list(it->second, "wingspan discarded_birds")) {
          if (b >= 0 && b < kNumBirds) mem_.setup_discarded_birds[at(b)] = 1;
        }
      }
      for (int sp_p = 0; sp_p < kNumPlayers; ++sp_p) {
        const char* sk = (sp_p == 0) ? "discarded_birds_p0" : "discarded_birds_p1";
        if (auto it = payload.find(sk); it != payload.end()) {
          for (int b : any_int_list(it->second, sk)) {
            if (b >= 0 && b < kNumBirds) mem_.setup_discarded_by_seat[at(sp_p)][at(b)] = 1;
          }
        }
        const int fm = get_int_opt(payload, sp_p == 0 ? "kept_food_mask_p0" : "kept_food_mask_p1", 0);
        mem_.setup_kept_food_mask[at(sp_p)] = std::clamp(fm, 0, 31);
        const int dbn = get_int_opt(payload, sp_p == 0 ? "discarded_bonus_p0" : "discarded_bonus_p1", -1);
        if (dbn >= 0 && dbn < kNumBonuses) mem_.rejected_bonuses[at(sp_p)][at(dbn)] = 1;
      }
      push_event_ring(mem_, kEvSetupSealed, -1, mem_.setup_kept_birds[0], mem_.setup_kept_birds[1],
                      mem_.setup_kept_food_mask[0] | (mem_.setup_kept_food_mask[1] << 8));
      continue;
    }

    const int p = get_int_opt(payload, "actor", -1);
    if (p < 0 || p >= kNumPlayers) continue;

    if (kind == "setup_commit") {
      mem_.setup_commits[at(p)]++;
    } else if (kind == "deck_draw") {
      mem_.deck_draws_total[at(p)]++;
      push_event_ring(mem_, kEvDeckDraw, p);
    } else if (kind == "tray_pass_up") {
      mem_.tray_pass_events[at(p)]++;
      mem_.post_bonus_tray_passes[at(p)]++;
      const int drew_deck = get_int_opt(payload, "drew_deck", 0);
      if (drew_deck != 0) mem_.deck_draws_over_tray[at(p)]++;
      int passed_cnt = 0, aff_cnt = 0, rep_bird = -1;
      if (auto it_pb = payload.find("passed_birds"); it_pb != payload.end()) {
        for (int bid : any_int_list(it_pb->second, "passed_birds")) {
          if (bid < 0 || bid >= kNumBirds) continue;
          ++passed_cnt;
          if (rep_bird < 0) rep_bird = bid;
          const auto& sp = kBirdSpecs[at(bid)];
          for (int h = 0; h < kNumHabitats; ++h) {
            if (sp.CanLiveIn(static_cast<Habitat>(h))) mem_.tray_passed_hab[at(p)][at(h)]++;
          }
          if (sp.nest >= 0 && sp.nest < 5) mem_.tray_passed_nest[at(p)][at(sp.nest)]++;
          if (sp.egg_limit >= 4) mem_.tray_passed_egg4[at(p)]++;
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (kBonusSpecs[at(bn)].MatchesBird(bid)) mem_.tray_passed_bonus[at(p)][at(bn)]++;
          }
        }
      }
      if (auto it_ap = payload.find("affordable_passed"); it_ap != payload.end()) {
        for (int bid : any_int_list(it_ap->second, "affordable_passed")) {
          if (bid < 0 || bid >= kNumBirds) continue;
          if (aff_cnt == 0) rep_bird = bid;
          ++aff_cnt;
          if (kBirdSpecs[at(bid)].egg_limit >= 4) {
            mem_.tray_passed_affordable_egg4[at(p)]++;
            mem_.post_bonus_passed_aff_egg4[at(p)]++;
          }
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (kBonusSpecs[at(bn)].MatchesBird(bid)) {
              mem_.tray_passed_affordable_bonus[at(p)][at(bn)]++;
              mem_.post_bonus_tray_passed_aff[at(p)][at(bn)]++;
            }
          }
        }
      }
      push_event_ring(mem_, kEvTrayPassUp, p, rep_bird, drew_deck != 0 ? 1 : 0, passed_cnt + 16 * aff_cnt);
    } else if (kind == "gain_public_bird") {
      const int bid = get_int_opt(payload, "bird_id", -1);
      const int src = get_int_opt(payload, "source", 0);
      if (bid < 0 || bid >= kNumBirds) continue;
      mem_.known_hand[at(p)][at(bid)] = 1;
      mem_.maybe_survival_permille[at(p)][at(bid)] = 1000;
      mem_.tucks_since_take[at(p)][at(bid)] = 0;
      mem_.tray_takes[at(p)]++;
      mem_.post_bonus_tray_takes[at(p)]++;
      const auto& sp = kBirdSpecs[at(bid)];
      if (sp.egg_limit >= 4) {
        mem_.tray_picked_egg4[at(p)]++;
        mem_.post_bonus_picked_egg4[at(p)]++;
      }
      for (int h = 0; h < kNumHabitats; ++h) {
        if (sp.CanLiveIn(static_cast<Habitat>(h))) mem_.tray_hab_picks[at(p)][at(h)]++;
      }
      if (sp.nest >= 0 && sp.nest < 5) mem_.tray_nest_picks[at(p)][at(sp.nest)]++;
      for (int f = 0; f < kNumFoods; ++f) {
        if (sp.food_cost[at(f)] > 0) mem_.tray_food_picks[at(p)][at(f)]++;
      }
      for (int bn = 0; bn < kNumBonuses; ++bn) {
        if (kBonusSpecs[at(bn)].MatchesBird(bid)) {
          mem_.tray_bonus_matches[at(p)][at(bn)]++;
          mem_.post_bonus_tray_matches[at(p)][at(bn)]++;
        }
      }
      push_event_ring(mem_, kEvGainPublicBird, p, bid, src);
    } else if (kind == "start_play_bird") {
      const int bid = get_int_opt(payload, "bird_id", -1);
      if (bid >= 0 && bid < kNumBirds) {
        mem_.known_hand[at(p)][at(bid)] = 0;
        mem_.maybe_survival_permille[at(p)][at(bid)] = 0;
        mem_.tucks_since_take[at(p)][at(bid)] = 0;
      }
      push_event_ring(mem_, kEvStartPlayBird, p, bid);
    } else if (kind == "bird_placed") {
      const int bid = get_int_opt(payload, "bird_id", -1);
      const int hab = get_int_opt(payload, "habitat", -1);
      if (bid >= 0 && bid < kNumBirds) {
        mem_.known_hand[at(p)][at(bid)] = 0;
        mem_.maybe_survival_permille[at(p)][at(bid)] = 0;
        mem_.tucks_since_take[at(p)][at(bid)] = 0;
        const auto nest = kBirdSpecs[at(bid)].nest;
        if (nest >= 0 && nest < 5) mem_.played_nest[at(p)][at(nest)]++;
        for (int bn = 0; bn < kNumBonuses; ++bn) {
          if (kBonusSpecs[at(bn)].MatchesBird(bid)) mem_.post_bonus_played_matches[at(p)][at(bn)]++;
        }
      }
      if (hab >= 0 && hab < kNumHabitats) mem_.played_hab[at(p)][at(hab)]++;
      push_event_ring(mem_, kEvBirdPlaced, p, bid, hab);
    } else if (kind == "public_hand_discard") {
      const int bid = get_int_opt(payload, "bird_id", -1);
      const int src = get_int_opt(payload, "source", 0);
      if (bid >= 0 && bid < kNumBirds) {
        mem_.known_hand[at(p)][at(bid)] = 0;
        mem_.maybe_survival_permille[at(p)][at(bid)] = 0;
        mem_.tucks_since_take[at(p)][at(bid)] = 0;
      }
      push_event_ring(mem_, kEvPublicHandDiscard, p, bid, src);
    } else if (kind == "hidden_hand_remove") {
      const int is_tuck = get_int_opt(payload, "is_tuck", 0);
      const int hb = std::max(1, get_int_opt(payload, "hand_before", 1));
      for (int b = 0; b < kNumBirds; ++b) {
        if (mem_.known_hand[at(p)][at(b)] == 1 && mem_.maybe_survival_permille[at(p)][at(b)] <= 0) {
          mem_.maybe_survival_permille[at(p)][at(b)] = 1000;
        }
        if (mem_.maybe_survival_permille[at(p)][at(b)] > 0) {
          if (hb <= 1) {
            mem_.maybe_survival_permille[at(p)][at(b)] = 0;
            mem_.tucks_since_take[at(p)][at(b)] = 0;
          } else {
            mem_.maybe_survival_permille[at(p)][at(b)] =
                (mem_.maybe_survival_permille[at(p)][at(b)] * (hb - 1) + hb / 2) / hb;
            mem_.tucks_since_take[at(p)][at(b)]++;
          }
        }
      }
      mem_.known_hand[at(p)].fill(0);
      if (is_tuck != 0) mem_.hidden_tucks[at(p)]++;
      else mem_.hidden_discards[at(p)]++;
      push_event_ring(mem_, kEvHiddenHandRemove, p, hb, is_tuck != 0 ? 1 : 0);
    } else if (kind == "predator_hunt") {
      const int prey = get_int_opt(payload, "prey_id", -1);
      const int hit = get_int_opt(payload, "hit", 0);
      push_event_ring(mem_, kEvPredatorHunt, p, prey, hit);
    } else if (kind == "bonus_discarded") {
      const int bn = get_int_opt(payload, "bonus_id", -1);
      if (bn >= 0 && bn < kNumBonuses) mem_.rejected_bonuses[at(p)][at(bn)] = 1;
      push_event_ring(mem_, kEvBonusDiscarded, p, bn);
    } else if (kind == "bonus_gained") {
      const int delta = std::max(0, get_int_opt(payload, "delta", 1));
      mem_.extra_bonuses_drawn[at(p)] += delta;
      mem_.post_bonus_tray_takes[at(p)] = 0;
      mem_.post_bonus_tray_passes[at(p)] = 0;
      mem_.post_bonus_picked_egg4[at(p)] = 0;
      mem_.post_bonus_passed_aff_egg4[at(p)] = 0;
      mem_.post_bonus_tray_matches[at(p)].fill(0);
      mem_.post_bonus_tray_passed_aff[at(p)].fill(0);
      mem_.post_bonus_played_matches[at(p)].fill(0);
      push_event_ring(mem_, kEvBonusGained, p, delta);
    }
  }
}

void WingspanBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                             const IBeliefFeatureExtractor* extractor,
                                             const IBeliefEvaluator* evaluator) {
  cached_samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumBeliefClasses || layout.segments != kNumBeliefSegments) {
    throw std::logic_error("wingspan tracker: unexpected belief sequence layout");
  }

  const auto& d = checked_cast<WingspanState>(root_state).data;
  if (d.phase == kPhaseSetup) return;

  const int opp = 1 - root_player;
  const UnseenBonusInfo ub = collect_unseen_bonuses(d, root_player);
  const UnseenBirdInfo ubi = collect_unseen_birds(d, root_player, &mem_);
  const int need_opp_bonuses = std::max<int>(0, d.bonus_count[at(opp)]);
  const int need_opp_birds =
      std::max<int>(0, d.hand_count[at(opp)] - static_cast<int>(ubi.known_opp_birds.size()));
  if ((need_opp_bonuses == 0 && need_opp_birds == 0) ||
      need_opp_bonuses > static_cast<int>(ub.unseen_bonuses.size()) ||
      need_opp_birds > static_cast<int>(ubi.unseen_birds.size())) {
    return;
  }

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumBeliefClasses), 0);
  for (int bn : ub.unseen_bonuses) problem.pool[at(bn)] = 1;
  for (int b : ubi.unseen_birds) problem.pool[at(kNumBonuses + b)] = 1;
  problem.sizes = {need_opp_bonuses, need_opp_birds};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("wingspan tracker: belief feature size mismatch");
  }

  WingspanSegmentPoolEvaluator seg_eval(*evaluator, layout, ub, ubi, need_opp_bonuses, need_opp_birds);
  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x57494E47424C4654ULL);
  cached_samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, seg_eval, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void WingspanBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                             std::mt19937_64& rng) const {
  auto* st = dynamic_cast<WingspanState*>(&state);
  if (!st || observer < 0 || observer >= kNumPlayers) return;
  auto& d = st->data;
  const int opp = 1 - observer;

  const bool use_cached = (d.phase != kPhaseSetup) && cached_samples_ && !cached_samples_->empty() &&
                          samples_observer_ == observer &&
                          samples_state_ == state.state_hash_for_perspective(observer);
  const std::vector<std::vector<int>>* picked_sample = nullptr;
  if (use_cached) {
    std::uniform_int_distribution<std::size_t> pick(0, cached_samples_->size() - 1);
    picked_sample = &(*cached_samples_)[pick(rng)];
    if (picked_sample->size() != kNumBeliefSegments) picked_sample = nullptr;
  }

  // 1. Sample opponent bonus cards & hidden bonus deck/discard with exact 26-card conservation.
  const UnseenBonusInfo ub = collect_unseen_bonuses(d, observer);
  const int need_opp_bonuses = std::max<int>(0, d.bonus_count[at(opp)]);
  std::vector<int> opp_bonuses;
  if (picked_sample && need_opp_bonuses > 0) {
    const auto& sampled = (*picked_sample)[0];
    if (static_cast<int>(sampled.size()) == need_opp_bonuses) {
      std::array<std::uint8_t, kNumBonuses> seen_s{};
      bool ok = true;
      for (int bn : sampled) {
        if (bn < 0 || bn >= kNumBonuses || !ub.in_unseen[at(bn)] || seen_s[at(bn)]) {
          ok = false;
          break;
        }
        seen_s[at(bn)] = 1;
      }
      if (ok) opp_bonuses = sampled;
    }
  }

  std::vector<int> rem_bonuses;
  if (static_cast<int>(opp_bonuses.size()) == need_opp_bonuses && need_opp_bonuses > 0) {
    std::array<std::uint8_t, kNumBonuses> used{};
    for (int bn : opp_bonuses) used[at(bn)] = 1;
    for (int bn : ub.unseen_bonuses) {
      if (!used[at(bn)]) rem_bonuses.push_back(bn);
    }
    std::shuffle(rem_bonuses.begin(), rem_bonuses.end(), rng);
  } else {
    rem_bonuses = ub.unseen_bonuses;
    std::shuffle(rem_bonuses.begin(), rem_bonuses.end(), rng);
    const int take = std::min<int>(need_opp_bonuses, static_cast<int>(rem_bonuses.size()));
    opp_bonuses.assign(rem_bonuses.begin(), rem_bonuses.begin() + take);
    rem_bonuses.erase(rem_bonuses.begin(), rem_bonuses.begin() + take);
  }

  std::size_t bncur = 0;
  auto pop_bonus = [&]() -> int { return bncur < rem_bonuses.size() ? rem_bonuses[bncur++] : -1; };

  d.bonus_has_card[at(opp)].fill(0);
  for (int bn : opp_bonuses) d.bonus_has_card[at(opp)][at(bn)] = 1;
  d.setup_dealt_bonuses[at(opp)].fill(-1);
  d.pending_bonus_choices[at(opp)].fill(-1);
  d.seen_discarded_bonuses[at(opp)].fill(0);
  for (int bn : ub.seen_discarded_by_me) {
    if (bn >= 0 && bn < kNumBonuses) d.seen_discarded_bonuses[at(opp)][at(bn)] = 1;
  }

  if (d.phase == kPhaseSetup) {
    for (int i = 0; i < kStartDealBonuses; ++i) {
      d.setup_dealt_bonuses[at(opp)][at(i)] = static_cast<std::int8_t>(pop_bonus());
    }
    d.pending_commits[at(opp)] = {0, 0, 0};
  } else if (d.phase == kPhasePowerChooseBonus && d.current_player == opp) {
    for (int i = 0; i < kMaxBonusDrawChoices; ++i) {
      d.pending_bonus_choices[at(opp)][at(i)] = static_cast<std::int8_t>(pop_bonus());
    }
  }

  d.bonus_deck.fill(-1);
  for (int i = 0; i < d.bonus_deck_size; ++i) {
    d.bonus_deck[at(i)] = static_cast<std::int8_t>(pop_bonus());
  }
  d.bonus_discard.fill(-1);
  std::vector<int> bonus_disc = ub.seen_discarded_by_me;
  const int need_bdisc = std::max<int>(0, d.bonus_discard_size - static_cast<int>(bonus_disc.size()));
  for (int i = 0; i < need_bdisc; ++i) {
    const int bn = pop_bonus();
    if (bn >= 0) bonus_disc.push_back(bn);
  }
  std::shuffle(bonus_disc.begin(), bonus_disc.end(), rng);
  for (int i = 0; i < std::min<int>(d.bonus_discard_size, static_cast<int>(bonus_disc.size())); ++i) {
    d.bonus_discard[at(i)] = static_cast<std::int8_t>(bonus_disc[at(i)]);
  }

  // 2. Sample opponent bird hand (pinning known_opp_birds + sampling unknown birds from segment 1),
  //    setup deal, deck, and face-down discard (leaving tucked cards untouched).
  const UnseenBirdInfo ubi = collect_unseen_birds(d, observer, &mem_);
  const int need_opp_birds =
      std::max<int>(0, d.hand_count[at(opp)] - static_cast<int>(ubi.known_opp_birds.size()));
  std::vector<int> sampled_opp_birds;
  if (picked_sample && need_opp_birds > 0) {
    const auto& seg1 = (*picked_sample)[1];
    if (static_cast<int>(seg1.size()) == need_opp_birds) {
      std::array<std::uint8_t, kNumBirds> seen_b{};
      bool ok = true;
      for (int cls : seg1) {
        const int b = cls - kNumBonuses;
        if (b < 0 || b >= kNumBirds || !ubi.in_unseen[at(b)] || seen_b[at(b)]) {
          ok = false;
          break;
        }
        seen_b[at(b)] = 1;
      }
      if (ok) {
        sampled_opp_birds.reserve(seg1.size());
        for (int cls : seg1) sampled_opp_birds.push_back(cls - kNumBonuses);
      }
    }
  }

  std::vector<int> rem_birds;
  if (static_cast<int>(sampled_opp_birds.size()) == need_opp_birds && need_opp_birds > 0) {
    std::array<std::uint8_t, kNumBirds> used_b{};
    for (int b : sampled_opp_birds) used_b[at(b)] = 1;
    for (int b : ubi.unseen_birds) {
      if (!used_b[at(b)]) rem_birds.push_back(b);
    }
    std::shuffle(rem_birds.begin(), rem_birds.end(), rng);
  } else {
    rem_birds = ubi.unseen_birds;
    std::shuffle(rem_birds.begin(), rem_birds.end(), rng);
    if (d.phase != kPhaseSetup && need_opp_birds > 0) {
      const int take = std::min<int>(need_opp_birds, static_cast<int>(rem_birds.size()));
      sampled_opp_birds.assign(rem_birds.begin(), rem_birds.begin() + take);
      rem_birds.erase(rem_birds.begin(), rem_birds.begin() + take);
    }
  }

  std::size_t bcur = 0;
  auto pop_bird = [&]() -> int { return bcur < rem_birds.size() ? rem_birds[bcur++] : -1; };

  d.setup_dealt_birds[at(opp)].fill(-1);
  d.hand_has_bird[at(opp)].fill(0);
  if (d.phase == kPhaseSetup) {
    for (int i = 0; i < kStartDealBirds; ++i) {
      d.setup_dealt_birds[at(opp)][at(i)] = static_cast<std::int16_t>(pop_bird());
    }
    for (int i = 0; i < d.hand_count[at(opp)]; ++i) {
      const int b = pop_bird();
      if (b >= 0) d.hand_has_bird[at(opp)][at(b)] = 1;
    }
  } else {
    for (int b : ubi.known_opp_birds) d.hand_has_bird[at(opp)][at(b)] = 1;
    for (int b : sampled_opp_birds) d.hand_has_bird[at(opp)][at(b)] = 1;
  }

  d.bird_deck.fill(-1);
  for (int i = 0; i < d.bird_deck_size; ++i) {
    d.bird_deck[at(i)] = static_cast<std::int16_t>(pop_bird());
  }

  d.bird_discard.fill(-1);
  std::vector<int> bird_disc = ubi.known_discarded_birds;
  const int need_unrev_disc = std::max<int>(0, d.bird_discard_size - static_cast<int>(bird_disc.size()));
  for (int i = 0; i < need_unrev_disc; ++i) {
    const int b = pop_bird();
    if (b >= 0) bird_disc.push_back(b);
  }
  std::shuffle(bird_disc.begin(), bird_disc.end(), rng);
  for (int i = 0; i < std::min<int>(d.bird_discard_size, static_cast<int>(bird_disc.size())); ++i) {
    d.bird_discard[at(i)] = static_cast<std::int16_t>(bird_disc[at(i)]);
  }
}

void WingspanBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                             int perspective_player,
                                             const IBeliefTracker* tracker,
                                             std::vector<float>* out) const {
  out->assign(at(kBeliefFeatureDim), 0.0f);
  const auto& st = checked_cast<WingspanState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const int eff_r = std::clamp<int>(d.round, 0, kNumRounds - 1);

  static const WingspanBeliefMemory kEmptyMem{};
  const auto* tr = dynamic_cast<const WingspanBeliefTracker*>(tracker);
  const WingspanBeliefMemory& mem = tr ? tr->memory() : kEmptyMem;

  const UnseenBonusInfo ub = collect_unseen_bonuses(d, me);
  const UnseenBirdInfo ubi = collect_unseen_birds(d, me, tr ? &mem : nullptr);
  const float unseen_bn_cnt = static_cast<float>(ub.unseen_bonuses.size());
  const float unseen_bird_cnt = static_cast<float>(ubi.unseen_birds.size());
  const float inv_unseen_b = unseen_bird_cnt > 0.0f ? (1.0f / unseen_bird_cnt) : 0.0f;

  int future_rounds_turns = 0;
  for (int r = eff_r + 1; r < kNumRounds; ++r) future_rounds_turns += kTurnsPerRound[at(r)];
  const int me_rem_future = std::max(0, static_cast<int>(d.cubes_left[at(me)])) + future_rounds_turns;
  const int opp_rem_future = std::max(0, static_cast<int>(d.cubes_left[at(opp)])) + future_rounds_turns;

  int enabled_birds_tot = 0, enabled_cap1 = 0, enabled_cap4 = 0;
  std::array<int, kNumBonuses> enabled_bonus_cnt{};
  for (int bid = 0; bid < kNumBirds; ++bid) {
    if (!d.is_bird_enabled(bid)) continue;
    ++enabled_birds_tot;
    const auto& sp = kBirdSpecs[at(bid)];
    if (sp.egg_limit >= 1) ++enabled_cap1;
    if (sp.egg_limit >= 4) ++enabled_cap4;
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (kBonusSpecs[at(bn)].MatchesBird(bid)) enabled_bonus_cnt[at(bn)]++;
    }
  }

  std::array<std::int8_t, kNumBirds> bird_board_seat{};
  bird_board_seat.fill(-1);
  int opp_eggs_tot = 0, opp_birds_1egg = 0, opp_birds_4egg = 0;
  int opp_birds_3egg_cap4 = 0, opp_birds_cap1 = 0, opp_birds_cap4 = 0;
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
        const int sb = d.slot_bird[at(p)][at(h)][at(c)];
        if (sb >= 0 && sb < kNumBirds) bird_board_seat[at(sb)] = static_cast<std::int8_t>(p);
        if (p == opp) {
          const int eg = d.slot_eggs[at(p)][at(h)][at(c)];
          opp_eggs_tot += eg;
          if (eg >= 1) ++opp_birds_1egg;
          if (eg >= 4) ++opp_birds_4egg;
          if (sb >= 0 && sb < kNumBirds) {
            const auto& sp = kBirdSpecs[at(sb)];
            if (sp.egg_limit >= 1) ++opp_birds_cap1;
            if (sp.egg_limit >= 4) {
              ++opp_birds_cap4;
              if (eg == 3) ++opp_birds_3egg_cap4;
            }
          }
        }
      }
    }
  }

  const int opp_board_birds = st.total_birds_on_board(opp);
  const float base_bn_prob =
      (unseen_bn_cnt > 0.0f) ? clampf(static_cast<float>(d.bonus_count[at(opp)]) / unseen_bn_cnt, 0.0f, 1.0f) : 0.0f;
  const int need_opp_birds =
      std::max<int>(0, d.hand_count[at(opp)] - static_cast<int>(ubi.known_opp_birds.size()));
  const float base_bird_prob =
      (unseen_bird_cnt > 0.0f) ? clampf(static_cast<float>(need_opp_birds) / unseen_bird_cnt, 0.0f, 1.0f) : 0.0f;

  const bool has_seat_sdisc =
      std::any_of(mem.setup_discarded_by_seat[0].begin(), mem.setup_discarded_by_seat[0].end(),
                  [](std::int8_t v) { return v != 0; }) ||
      std::any_of(mem.setup_discarded_by_seat[1].begin(), mem.setup_discarded_by_seat[1].end(),
                  [](std::int8_t v) { return v != 0; });
  auto was_opp_setup_discarded = [&](int bid) -> bool {
    if (has_seat_sdisc) return mem.setup_discarded_by_seat[at(opp)][at(bid)] == 1;
    if (mem.setup_discarded_birds[at(bid)] != 1) return false;
    if (d.hand_has_bird[at(me)][at(bid)] == 1) return false;
    for (int i = 0; i < kStartDealBirds; ++i) {
      if (d.setup_dealt_birds[at(me)][at(i)] == bid) return false;
    }
    return true;
  };

  std::array<float, kNumBonuses> opp_bn_hint{};

  // ---- Tokens 0..25: 26 Bonus Candidate tokens (class indices 0..25) ----
  for (int b = 0; b < kNumBonuses; ++b) {
    float* tb = out->data() + b * kBeliefTokenDim;
    const auto& bs = kBonusSpecs[at(b)];
    tb[0] = 1.0f;  // Token type 0: Bonus candidate
    tb[4] = static_cast<float>(b + 1) / 26.0f;
    if (bs.kind <= kBonusHandSizeAtEnd) tb[5 + bs.kind] = 1.0f;
    tb[10] = static_cast<float>(bs.per_bird_vp) / 3.0f;
    tb[11] = static_cast<float>(bs.tier1_min) / 8.0f;
    tb[12] = static_cast<float>(bs.tier1_vp) / 8.0f;
    tb[13] = static_cast<float>(bs.tier2_min) / 8.0f;
    tb[14] = static_cast<float>(bs.tier2_vp) / 8.0f;
    tb[15] = static_cast<float>(bs.eligible_deck_count) / 60.0f;
    tb[16] = kBonusGmExpectedVp[at(b)] / 8.0f;

    const float in_pool = ub.in_unseen[at(b)] ? 1.0f : 0.0f;
    const bool pub_or_seen_disc =
        (d.bonus_known_discarded[at(b)] == 1) || (d.seen_discarded_bonuses[at(me)][at(b)] == 1);
    const bool opp_rejected = (mem.rejected_bonuses[at(opp)][at(b)] == 1);
    tb[17] = in_pool;
    tb[18] = (d.bonus_has_card[at(me)][at(b)] == 1) ? 1.0f : 0.0f;
    tb[19] = pub_or_seen_disc ? 1.0f : 0.0f;
    bool offered_me = false;
    for (int i = 0; i < kStartDealBonuses; ++i) if (d.setup_dealt_bonuses[at(me)][at(i)] == b) offered_me = true;
    for (int i = 0; i < kMaxBonusDrawChoices; ++i) if (d.pending_bonus_choices[at(me)][at(i)] == b) offered_me = true;
    tb[20] = offered_me ? 1.0f : 0.0f;

    const int opp_q = bonus_qualifying_count(d, opp, b);
    const int opp_vp = bs.ScoreCount(opp_q);
    const int me_q = bonus_qualifying_count(d, me, b);
    const int me_vp = bs.ScoreCount(me_q);

    int next_gap = 0, next_jump = 0;
    if (bs.per_bird_vp > 0) {
      next_gap = 1;
      next_jump = bs.per_bird_vp;
    } else if (bs.tier1_min > 0 && opp_q < bs.tier1_min) {
      next_gap = bs.tier1_min - opp_q;
      next_jump = bs.tier1_vp;
    } else if (bs.tier2_min > 0 && opp_q < bs.tier2_min) {
      next_gap = bs.tier2_min - opp_q;
      next_jump = bs.tier2_vp - bs.tier1_vp;
    }

    int opp_kh_q = 0, opp_maybe_q = 0, me_hand_q = 0, tray_q = 0, pub_disc_q = 0, unseen_bird_q = 0, opp_sdisc_q = 0;
    auto bird_matches_bn = [&](int bid) -> bool {
      if (bs.kind == kBonusBirdMask) return bs.MatchesBird(bid);
      if (bs.kind == kBonusBirdsWith4PlusEggs) return kBirdSpecs[at(bid)].egg_limit >= 4;
      if (bs.kind == kBonusBirdsWith1PlusEggs) return kBirdSpecs[at(bid)].egg_limit >= 1;
      return false;
    };
    for (int bid : ubi.known_opp_birds) if (bird_matches_bn(bid)) ++opp_kh_q;
    for (int bid : ubi.maybe_opp_birds) if (bird_matches_bn(bid)) ++opp_maybe_q;
    for (int bid = 0; bid < kNumBirds; ++bid) {
      if (!bird_matches_bn(bid)) continue;
      if (d.hand_has_bird[at(me)][at(bid)] == 1) ++me_hand_q;
      if (d.bird_known_discarded[at(bid)] == 1) ++pub_disc_q;
      if (ubi.in_unseen[at(bid)]) ++unseen_bird_q;
      if (was_opp_setup_discarded(bid)) ++opp_sdisc_q;
    }
    for (int i = 0; i < kTraySize; ++i) {
      if (d.tray_birds[at(i)] >= 0 && bird_matches_bn(d.tray_birds[at(i)])) ++tray_q;
    }

    const int tray_picked_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.tray_picked_egg4[at(opp)] : mem.tray_bonus_matches[at(opp)][at(b)];
    const int tray_passed_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.tray_passed_egg4[at(opp)] : mem.tray_passed_bonus[at(opp)][at(b)];
    const int tray_passed_aff_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.tray_passed_affordable_egg4[at(opp)]
                                              : mem.tray_passed_affordable_bonus[at(opp)][at(b)];
    const int post_picked_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.post_bonus_picked_egg4[at(opp)]
                                              : mem.post_bonus_tray_matches[at(opp)][at(b)];
    const int post_passed_aff_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.post_bonus_passed_aff_egg4[at(opp)]
                                              : mem.post_bonus_tray_passed_aff[at(opp)][at(b)];

    tb[21] = clampf(static_cast<float>(opp_q) / 10.0f, 0.0f, 1.5f);
    tb[22] = clampf(static_cast<float>(opp_vp) / 10.0f, 0.0f, 1.5f);
    tb[23] = (bs.tier1_min > 0 && opp_q >= bs.tier1_min) ? 1.0f : 0.0f;
    tb[24] = (bs.tier2_min > 0 && opp_q >= bs.tier2_min) ? 1.0f : 0.0f;
    tb[25] = clampf(static_cast<float>(next_gap) / 6.0f, 0.0f, 1.5f);
    tb[26] = clampf(static_cast<float>(next_jump) / 8.0f, 0.0f, 1.5f);
    tb[27] = clampf(static_cast<float>(opp_kh_q) / 4.0f, 0.0f, 1.5f);
    tb[28] = clampf(static_cast<float>(bs.ScoreCount(opp_q + opp_kh_q)) / 10.0f, 0.0f, 1.5f);
    tb[29] = clampf(static_cast<float>(tray_picked_m) / 6.0f, 0.0f, 1.5f);
    tb[30] = (mem.tray_takes[at(opp)] > 0)
                 ? clampf(static_cast<float>(tray_picked_m) / static_cast<float>(mem.tray_takes[at(opp)]), 0.0f, 1.0f)
                 : 0.0f;
    tb[31] = clampf(static_cast<float>(me_q) / 10.0f, 0.0f, 1.5f);
    tb[32] = clampf(static_cast<float>(me_vp) / 10.0f, 0.0f, 1.5f);
    tb[33] = clampf(static_cast<float>(me_hand_q) / 5.0f, 0.0f, 1.5f);
    tb[34] = static_cast<float>(tray_q) / 3.0f;
    tb[35] = clampf(static_cast<float>(pub_disc_q) / 15.0f, 0.0f, 1.5f);
    tb[36] = clampf(static_cast<float>(unseen_bird_q) / 40.0f, 0.0f, 1.5f);
    for (int h = 0; h < kNumHabitats; ++h) {
      int hq = 0;
      for (int c = 0; c < d.hab_count[at(opp)][at(h)]; ++c) {
        if (bird_matches_bn(d.slot_bird[at(opp)][at(h)][at(c)])) ++hq;
      }
      tb[37 + h] = static_cast<float>(hq) / 5.0f;
    }
    tb[40] = clampf((static_cast<float>(opp_vp) - kBonusGmExpectedVp[at(b)]) / 6.0f, -1.5f, 1.5f);
    tb[41] = (opp_board_birds > 0) ? clampf(static_cast<float>(opp_q) / static_cast<float>(opp_board_birds), 0.0f, 1.0f) : 0.0f;
    tb[42] = opp_rejected ? 1.0f : 0.0f;  // Strong explicit rejection flag (setup or draw-bonus discard)
    tb[43] = static_cast<float>(opp_sdisc_q) / 5.0f;
    tb[44] = (d.bonus_count[at(opp)] == 1) ? 1.0f : 0.0f;
    tb[45] = static_cast<float>(kNumRounds - eff_r) / 4.0f;
    tb[46] = (next_gap > 0 && next_gap <= opp_rem_future) ? 1.0f : 0.0f;  // Fixed: opp_rem_future
    tb[47] = in_pool * base_bn_prob;

    float p0_rate = 0.0f;
    float board_aff = static_cast<float>(opp_q);
    if (enabled_birds_tot > 0) {
      if (bs.kind == kBonusBirdMask) {
        p0_rate = static_cast<float>(enabled_bonus_cnt[at(b)]) / static_cast<float>(enabled_birds_tot);
      } else if (bs.kind == kBonusBirdsWith4PlusEggs) {
        p0_rate = static_cast<float>(enabled_cap4) / static_cast<float>(enabled_birds_tot);
        board_aff = static_cast<float>(opp_birds_cap4);
      } else if (bs.kind == kBonusBirdsWith1PlusEggs) {
        p0_rate = static_cast<float>(enabled_cap1) / static_cast<float>(enabled_birds_tot);
        board_aff = static_cast<float>(opp_birds_cap1);  // Fixed: compare cap1 board count vs cap1 deck rate
      } else if (bs.kind == kBonusMinHabitatBirds) {
        p0_rate = 1.0f / 3.0f;
      }
    }
    const float n_bd = static_cast<float>(opp_board_birds);
    const float exp_bd = n_bd * p0_rate;
    const float var_bd = n_bd * p0_rate * std::max(0.0f, 1.0f - p0_rate) + 0.25f;
    const float z_res = (p0_rate > 0.0f && n_bd > 0.0f)
                            ? clampf((board_aff - exp_bd) / (std::sqrt(var_bd) * 2.5f), -1.5f, 1.5f)
                            : 0.0f;
    const int opp_disc_slots = mem.setup_sealed ? std::max(1, kStartDealBirds - mem.setup_kept_birds[at(opp)]) : 5;
    const int opp_min_hab = std::min({static_cast<int>(d.hab_count[at(opp)][0]),
                                      static_cast<int>(d.hab_count[at(opp)][1]),
                                      static_cast<int>(d.hab_count[at(opp)][2])});

    tb[48] = p0_rate;
    tb[49] = clampf((board_aff - exp_bd) / 6.0f, -1.5f, 1.5f);
    tb[50] = z_res;
    tb[51] = clampf(static_cast<float>(tray_passed_m) / 8.0f, 0.0f, 1.5f);
    tb[52] = clampf(static_cast<float>(tray_passed_aff_m) / 6.0f, 0.0f, 1.5f);
    tb[53] = clampf((static_cast<float>(tray_picked_m) - 0.6f * static_cast<float>(tray_passed_aff_m)) /
                        std::max(1.0f, static_cast<float>(mem.tray_takes[at(opp)] + mem.tray_pass_events[at(opp)])),
                    -1.0f, 1.0f);
    tb[54] = clampf(static_cast<float>(opp_sdisc_q) / static_cast<float>(opp_disc_slots), 0.0f, 1.0f);
    tb[55] = static_cast<float>(unseen_bird_q) * inv_unseen_b;
    tb[56] = (bs.kind == kBonusBirdsWith1PlusEggs)
                 ? (static_cast<float>(opp_birds_1egg) / std::max(1.0f, static_cast<float>(opp_birds_cap1)))
                 : 0.0f;
    tb[57] = (bs.kind == kBonusBirdsWith1PlusEggs && opp_eggs_tot > 0)
                 ? (static_cast<float>(opp_birds_1egg) / static_cast<float>(opp_eggs_tot))
                 : 0.0f;
    tb[58] = (bs.kind == kBonusBirdsWith4PlusEggs && opp_board_birds > 0)
                 ? (static_cast<float>(opp_birds_cap4) / static_cast<float>(opp_board_birds))
                 : 0.0f;
    tb[59] = (bs.kind == kBonusBirdsWith4PlusEggs)
                 ? clampf((static_cast<float>(opp_birds_4egg) + 0.5f * static_cast<float>(opp_birds_3egg_cap4)) / 5.0f, 0.0f, 1.5f)
                 : 0.0f;
    tb[60] = (bs.kind == kBonusMinHabitatBirds) ? (static_cast<float>(opp_min_hab) / 5.0f) : 0.0f;
    tb[61] = clampf((static_cast<float>(post_picked_m) - 0.6f * static_cast<float>(post_passed_aff_m)) /
                        std::max(1.0f, static_cast<float>(mem.post_bonus_tray_takes[at(opp)] +
                                                          mem.post_bonus_tray_passes[at(opp)])),
                    -1.0f, 1.0f);
    tb[62] = clampf(static_cast<float>(mem.post_bonus_played_matches[at(opp)][at(b)] + opp_maybe_q) / 5.0f, 0.0f, 1.5f);
    tb[63] = (bs.kind == kBonusHandSizeAtEnd)
                 ? clampf(static_cast<float>(d.hand_count[at(opp)]) / 8.0f, 0.0f, 1.5f)
                 : ((bs.kind == kBonusMinHabitatBirds && opp_board_birds >= 3)
                        ? clampf(3.0f * static_cast<float>(opp_min_hab) / static_cast<float>(opp_board_birds), 0.0f, 1.0f)
                        : 0.0f);

    if (in_pool > 0.5f && !opp_rejected) {
      opp_bn_hint[at(b)] = std::max(0.0f, 0.5f * z_res + tb[53] + 0.5f * tb[61]);
    }
  }

  // ---- Tokens 26..205: 180 Bird Candidate tokens (class indices 26..205, bid = 0..179) ----
  std::array<std::uint8_t, kNumBirds> in_tray_mask{};
  for (int i = 0; i < kTraySize; ++i) {
    if (d.tray_birds[at(i)] >= 0 && d.tray_birds[at(i)] < kNumBirds) {
      in_tray_mask[at(d.tray_birds[at(i)])] = 1;
    }
  }
  const int opp_setup_fmask = mem.setup_kept_food_mask[at(opp)];
  const float inv_opp_tray_ev =
      1.0f / std::max(1.0f, static_cast<float>(mem.tray_takes[at(opp)] + mem.tray_pass_events[at(opp)]));

  int u_w50 = 0, u_w65 = 0, u_w75 = 0, u_w100 = 0, u_w0 = 0;
  std::array<int, kNumHabitats> u_hab{};
  std::array<int, 5> u_nest{};
  std::array<int, kNumFoods> u_food{};
  int u_pred = 0, u_flock = 0, u_bonus_pow = 0, u_aff_opp = 0;

  for (int bid = 0; bid < kNumBirds; ++bid) {
    float* tk = out->data() + (kNumBonuses + bid) * kBeliefTokenDim;
    const auto& sp = kBirdSpecs[at(bid)];
    const bool enabled = d.is_bird_enabled(bid);
    const bool in_unseen = (ubi.in_unseen[at(bid)] != 0);
    const bool in_known_opp = (ubi.in_known_opp[at(bid)] != 0);
    const bool in_maybe_opp = (ubi.in_maybe_opp[at(bid)] != 0);
    const bool opp_aff_food = enabled && can_afford_bird_food(d, opp, bid);
    const bool opp_can_play = opp_aff_food && can_play_bird_anywhere(st, opp, bid);

    if (in_unseen) {
      const int w = sp.wingspan_cm;
      if (w == 0) ++u_w0;
      else {
        if (w < 50) ++u_w50;
        if (w < 65) ++u_w65;
        if (w < 75) ++u_w75;
        if (w < 100) ++u_w100;
      }
      for (int h = 0; h < kNumHabitats; ++h) {
        if (sp.CanLiveIn(static_cast<Habitat>(h))) u_hab[at(h)]++;
      }
      if (sp.nest >= 0 && sp.nest < 5) u_nest[at(sp.nest)]++;
      for (int f = 0; f < kNumFoods; ++f) {
        if (sp.food_cost[at(f)] > 0) u_food[at(f)]++;
      }
      if (sp.is_predator) ++u_pred;
      if (sp.is_flocking) ++u_flock;
      if (sp.power_kind == kPowerDrawBonusKeep) ++u_bonus_pow;
      if (opp_aff_food) ++u_aff_opp;
    }

    tk[1] = 1.0f;  // Token type 1: Bird candidate
    tk[4] = static_cast<float>(bid + 1) / 180.0f;
    tk[5] = enabled ? 1.0f : 0.0f;
    tk[6] = sp.is_swift_start ? 1.0f : 0.0f;
    tk[7] = static_cast<float>(sp.vp) / 9.0f;
    tk[8] = static_cast<float>(sp.egg_limit) / 6.0f;
    tk[9] = (sp.wingspan_cm == 0) ? 1.0f : 0.0f;
    tk[10] = clampf(static_cast<float>(sp.wingspan_cm) / 150.0f, 0.0f, 1.5f);

    int hab_cnt = 0;
    for (int h = 0; h < kNumHabitats; ++h) {
      if (sp.CanLiveIn(static_cast<Habitat>(h))) {
        tk[11 + h] = 1.0f;
        ++hab_cnt;
      }
    }
    tk[14] = (hab_cnt >= 2) ? 1.0f : 0.0f;
    if (sp.nest >= 0 && sp.nest < 5) tk[15 + sp.nest] = 1.0f;

    int req_types = 0, setup_match_types = 0;
    for (int f = 0; f < kNumFoods; ++f) {
      tk[20 + f] = static_cast<float>(sp.food_cost[at(f)]) / 3.0f;
      if (sp.food_cost[at(f)] > 0) {
        ++req_types;
        if ((opp_setup_fmask & (1 << f)) != 0) ++setup_match_types;
      }
    }
    tk[25] = static_cast<float>(sp.wild_food_cost) / 3.0f;
    tk[26] = static_cast<float>(sp.total_food_cost) / 3.0f;
    tk[27] = sp.is_or_cost ? 1.0f : 0.0f;
    tk[28] = (sp.total_food_cost == 0) ? 1.0f : 0.0f;

    if (sp.power_color >= 0 && sp.power_color <= 3) tk[29 + sp.power_color] = 1.0f;
    tk[33] = sp.is_predator ? 1.0f : 0.0f;
    tk[34] = sp.is_flocking ? 1.0f : 0.0f;
    tk[35] = (sp.power_kind == kPowerDrawBonusKeep) ? 1.0f : 0.0f;
    tk[36] = (sp.power_kind >= kPowerTuckFromDeckPaid && sp.power_kind <= kPowerTuckFromHandThenGainFoodChoice) ? 1.0f : 0.0f;
    tk[37] = (sp.power_kind == kPowerLayEggOnThis || sp.power_kind == kPowerLayEggAny ||
              sp.power_kind == kPowerAllPlayersLayEggOnNest || sp.power_kind == kPowerLayEggAllNest) ? 1.0f : 0.0f;
    tk[38] = (sp.power_kind >= kPowerDrawCards && sp.power_kind <= kPowerAllPlayersDraw) ? 1.0f : 0.0f;
    tk[39] = clampf(kBirdGmPriorVp[at(bid)][at(eff_r)] / 10.0f, 0.0f, 1.5f);
    tk[40] = clampf(kBirdGmMargin[at(bid)][at(eff_r)] / 5.0f, -1.5f, 1.5f);

    // Public/observer-legal pool & survival features (0 hidden reads!).
    tk[41] = in_unseen ? 1.0f : 0.0f;
    tk[42] = in_known_opp ? 1.0f : 0.0f;
    tk[43] = in_maybe_opp ? 1.0f : 0.0f;
    float surv_prob = 0.0f;
    if (in_maybe_opp) {
      if (mem.maybe_survival_permille[at(opp)][at(bid)] > 0) {
        surv_prob = static_cast<float>(mem.maybe_survival_permille[at(opp)][at(bid)]) / 1000.0f;
      } else {
        surv_prob = 1.0f / std::max(1.0f, static_cast<float>(d.hand_count[at(opp)] + 1));
      }
    }
    tk[44] = clampf(surv_prob, 0.0f, 1.0f);
    tk[45] = in_maybe_opp ? clampf(static_cast<float>(mem.tucks_since_take[at(opp)][at(bid)]) / 4.0f, 0.0f, 1.5f) : 0.0f;
    tk[46] = (d.hand_has_bird[at(me)][at(bid)] == 1) ? 1.0f : 0.0f;
    tk[47] = in_tray_mask[at(bid)] ? 1.0f : 0.0f;
    tk[48] = (bird_board_seat[at(bid)] == opp) ? 1.0f : 0.0f;
    tk[49] = (bird_board_seat[at(bid)] == me) ? 1.0f : 0.0f;
    tk[50] = (d.bird_known_discarded[at(bid)] == 1) ? 1.0f : 0.0f;
    tk[51] = (d.bird_known_tucked[at(bid)] == 1) ? 1.0f : 0.0f;
    tk[52] = was_opp_setup_discarded(bid) ? 1.0f : 0.0f;
    tk[53] = in_unseen ? base_bird_prob : 0.0f;

    // Setup kept-food cost fit & current opponent affordability / habitat / goal / bonus synergy.
    float setup_fit = 0.0f;
    if (sp.total_food_cost == 0) {
      setup_fit = 1.0f;
    } else if (sp.is_or_cost) {
      setup_fit = (setup_match_types > 0) ? 1.0f : 0.0f;
    } else if (req_types > 0) {
      setup_fit = static_cast<float>(setup_match_types) / static_cast<float>(req_types);
    } else if (mem.setup_kept_food[at(opp)] >= sp.wild_food_cost) {
      setup_fit = 1.0f;
    }
    tk[54] = mem.setup_sealed ? setup_fit : 0.0f;
    tk[55] = opp_aff_food ? 1.0f : 0.0f;
    tk[56] = opp_can_play ? 1.0f : 0.0f;

    int open_habs = 0;
    float best_hab_space = 0.0f;
    float hab_beh = 0.0f;
    for (int h = 0; h < kNumHabitats; ++h) {
      if (!sp.CanLiveIn(static_cast<Habitat>(h))) continue;
      const int hc = d.hab_count[at(opp)][at(h)];
      if (hc < kMaxHabitatSlots) {
        ++open_habs;
        best_hab_space = std::max(best_hab_space, static_cast<float>(kMaxHabitatSlots - hc) / 5.0f);
      }
      hab_beh += static_cast<float>(mem.tray_hab_picks[at(opp)][at(h)]) -
                 0.5f * static_cast<float>(mem.tray_passed_hab[at(opp)][at(h)]);
    }
    tk[57] = static_cast<float>(open_habs) / 3.0f;
    tk[58] = best_hab_space;

    int goal_hits = 0;
    for (int r = eff_r; r < kNumRounds; ++r) {
      const int gid = d.round_goals[at(r)];
      if (gid < 0 || gid >= kNumGoals) continue;
      const auto& gs = kGoalSpecs[at(gid)];
      if (gs.kind == kGoalTotalBirds || gs.kind == kGoalSetsOfEggs3Habitats) {
        ++goal_hits;
      } else if ((gs.kind == kGoalBirdsInHabitat || gs.kind == kGoalEggsInHabitat) &&
                 sp.CanLiveIn(gs.target_habitat)) {
        ++goal_hits;
      } else if ((gs.kind == kGoalEggsInNest || gs.kind == kGoalNestBirdsWithEggs) &&
                 NestMatches(sp.nest, gs.target_nest) && sp.egg_limit > 0) {
        ++goal_hits;
      }
    }
    tk[59] = static_cast<float>(goal_hits) / 4.0f;

    float nest_beh = (sp.nest >= 0 && sp.nest < 5)
                         ? (static_cast<float>(mem.tray_nest_picks[at(opp)][at(sp.nest)]) -
                            0.5f * static_cast<float>(mem.tray_passed_nest[at(opp)][at(sp.nest)]))
                         : 0.0f;
    tk[60] = clampf(hab_beh * inv_opp_tray_ev, -1.0f, 1.0f);
    tk[61] = clampf(nest_beh * inv_opp_tray_ev, -1.0f, 1.0f);

    float bn_syn = 0.0f;
    int bn_match_unseen = 0;
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (!ub.in_unseen[at(bn)] || mem.rejected_bonuses[at(opp)][at(bn)] == 1) continue;
      const auto& bs = kBonusSpecs[at(bn)];
      const bool m = (bs.kind == kBonusBirdMask && bs.MatchesBird(bid)) ||
                     (bs.kind == kBonusBirdsWith4PlusEggs && sp.egg_limit >= 4) ||
                     (bs.kind == kBonusBirdsWith1PlusEggs && sp.egg_limit >= 1);
      if (m) {
        ++bn_match_unseen;
        bn_syn += opp_bn_hint[at(bn)];
      }
    }
    tk[62] = clampf(static_cast<float>(bn_match_unseen) / 6.0f, 0.0f, 1.5f);
    tk[63] = clampf(bn_syn / 3.0f, 0.0f, 1.5f);
  }

  // ---- Context Token 206: Global round / turn / goal / deck / feeder summary ----
  float* t0 = out->data() + kNumBeliefCardTokens * kBeliefTokenDim;
  t0[2] = 1.0f;  // Token type 2: Context
  if (d.round >= 0 && d.round < kNumRounds) t0[4 + d.round] = 1.0f;
  t0[8] = (d.goal_board_type == kGoalBoardBlue) ? 1.0f : 0.0f;
  t0[9] = clampf(static_cast<float>(d.ply) / 200.0f, 0.0f, 1.5f);
  t0[10] = static_cast<float>(d.cubes_left[0] + d.cubes_left[1]) / 16.0f;
  t0[11] = static_cast<float>(me_rem_future) / 26.0f;
  t0[12] = (d.phase == kPhaseSetup) ? 1.0f : 0.0f;
  t0[13] = (d.phase == kPhasePowerChooseBonus) ? 1.0f : 0.0f;
  t0[14] = (d.first_player == me) ? 1.0f : 0.0f;
  t0[15] = (d.turn_owner == me) ? 1.0f : 0.0f;
  t0[16] = static_cast<float>(d.bird_deck_size) / 180.0f;
  t0[17] = static_cast<float>(d.bird_discard_size) / 180.0f;
  t0[18] = static_cast<float>(d.bonus_deck_size) / 26.0f;
  t0[19] = static_cast<float>(d.bonus_discard_size) / 26.0f;
  t0[20] = unseen_bn_cnt / 26.0f;
  t0[21] = static_cast<float>(d.feeder_count) / 5.0f;
  for (int i = 0; i < d.feeder_count && i < kNumFeederDice; ++i) {
    const int face = d.feeder_dice[at(i)];
    if (face >= 0 && face < kNumDieFaces) t0[22 + face] += 0.2f;
  }
  int tray_filled = 0;
  for (int i = 0; i < kTraySize; ++i) {
    if (d.tray_birds[at(i)] >= 0) ++tray_filled;
  }
  t0[28] = static_cast<float>(tray_filled) / 3.0f;
  t0[29] = (d.include_lang_bonuses != 0) ? 1.0f : 0.0f;
  t0[30] = static_cast<float>(std::clamp<int>(d.powerful_birds_mode, 0, 2)) / 2.0f;
  t0[31] = (d.include_swift_start != 0) ? 1.0f : 0.0f;

  std::array<float, kNumPlayers> unreal_goal_vp{};
  for (int r = 0; r < kNumRounds; ++r) {
    const int gid = d.round_goals[at(r)];
    float* gf = t0 + 32 + r * 4;
    if (gid < 0 || gid >= kNumGoals) continue;
    const int p0 = st.eval_goal_progress(0, gid);
    const int p1 = st.eval_goal_progress(1, gid);
    const auto [vp0, vp1] = ScoreGoal2P(d.goal_board_type, r, gid, p0, p1);
    const int me_p = (me == 0) ? p0 : p1;
    const int op_p = (me == 0) ? p1 : p0;
    const int me_v = (me == 0) ? vp0 : vp1;
    const int op_v = (me == 0) ? vp1 : vp0;
    if (r >= d.round && !d.terminal) {
      unreal_goal_vp[at(me)] += static_cast<float>(me_v);
      unreal_goal_vp[at(opp)] += static_cast<float>(op_v);
    }
    gf[0] = (r >= d.round) ? 1.0f : 0.0f;
    gf[1] = static_cast<float>(kGoalSpecs[at(gid)].kind) / 5.0f;
    gf[2] = clampf(static_cast<float>(me_p - op_p) / 10.0f, -1.5f, 1.5f);
    gf[3] = static_cast<float>(me_v - op_v) / 7.0f;
  }
  t0[48] = static_cast<float>(enabled_birds_tot) / 180.0f;
  t0[49] = unseen_bird_cnt / 180.0f;
  t0[50] = clampf(static_cast<float>(ubi.known_opp_birds.size()) / 10.0f, 0.0f, 1.5f);
  t0[51] = static_cast<float>(std::max(0, kNumFeederDice - static_cast<int>(d.feeder_count))) / 5.0f;
  t0[52] = st.can_reroll_feeder() ? 1.0f : 0.0f;
  t0[53] = static_cast<float>(u_w50) * inv_unseen_b;
  t0[54] = static_cast<float>(u_w65) * inv_unseen_b;
  t0[55] = static_cast<float>(u_w75) * inv_unseen_b;
  t0[56] = static_cast<float>(u_w100) * inv_unseen_b;
  t0[57] = static_cast<float>(u_w0) * inv_unseen_b;
  t0[58] = static_cast<float>(opp_rem_future) / 26.0f;
  t0[59] = clampf(static_cast<float>(need_opp_birds) / 12.0f, 0.0f, 1.5f);
  t0[60] = clampf(static_cast<float>(ubi.maybe_opp_birds.size()) / 8.0f, 0.0f, 1.5f);
  t0[61] = (d.current_player == me) ? 1.0f : 0.0f;
  t0[62] = static_cast<float>(d.phase) / 25.0f;
  t0[63] = static_cast<float>(mem.event_count) / static_cast<float>(kNumBeliefEventHistory);


  // ---- Context Tokens 207..208: Relative player summary & behavioral stats (207=me, 208=opp) ----
  for (int rel = 0; rel < kNumPlayers; ++rel) {
    const int s = (rel == 0) ? me : opp;
    const int rem_fut = (rel == 0) ? me_rem_future : opp_rem_future;
    float* tp = out->data() + (kNumBeliefCardTokens + 1 + rel) * kBeliefTokenDim;
    tp[2] = 1.0f;
    tp[3] = (rel == 0) ? 1.0f : -1.0f;
    tp[4] = static_cast<float>(d.hand_count[at(s)]) / 10.0f;
    tp[5] = static_cast<float>(d.bonus_count[at(s)]) / 5.0f;
    tp[6] = static_cast<float>(d.cubes_left[at(s)]) / 8.0f;
    tp[7] = static_cast<float>(rem_fut) / 26.0f;
    tp[8] = clampf(static_cast<float>(d.public_vp[at(s)]) / 100.0f, 0.0f, 1.5f);
    tp[9] = static_cast<float>(st.total_food_supply(s)) / 10.0f;
    for (int f = 0; f < kNumFoods; ++f) {
      tp[10 + f] = static_cast<float>(d.food[at(s)][at(f)]) / 5.0f;
    }
    tp[15] = static_cast<float>(st.total_eggs_on_board(s)) / 20.0f;
    tp[16] = static_cast<float>(st.total_birds_on_board(s)) / 15.0f;
    tp[17] = mem.setup_sealed ? (static_cast<float>(mem.setup_kept_birds[at(s)]) / 5.0f) : 0.0f;
    tp[18] = mem.setup_sealed ? (static_cast<float>(mem.setup_kept_food[at(s)]) / 5.0f) : 0.0f;
    for (int f = 0; f < kNumFoods; ++f) {
      tp[19 + f] = (mem.setup_kept_food_mask[at(s)] & (1 << f)) ? 1.0f : 0.0f;
    }
    tp[24] = static_cast<float>(mem.setup_commits[at(s)]) / 3.0f;
    tp[25] = clampf(static_cast<float>(mem.tray_takes[at(s)]) / 10.0f, 0.0f, 1.5f);
    tp[26] = clampf(static_cast<float>(mem.deck_draws_total[at(s)]) / 15.0f, 0.0f, 1.5f);
    tp[27] = clampf(static_cast<float>(mem.deck_draws_over_tray[at(s)]) / 10.0f, 0.0f, 1.5f);
    tp[28] = clampf(static_cast<float>(mem.tray_pass_events[at(s)]) / 10.0f, 0.0f, 1.5f);
    tp[29] = clampf(static_cast<float>(mem.tray_picked_egg4[at(s)]) / 6.0f, 0.0f, 1.5f);
    tp[30] = clampf(static_cast<float>(mem.tray_passed_egg4[at(s)]) / 6.0f, 0.0f, 1.5f);
    tp[31] = clampf(static_cast<float>(mem.tray_passed_affordable_egg4[at(s)]) / 6.0f, 0.0f, 1.5f);
    for (int h = 0; h < kNumHabitats; ++h) {
      tp[32 + h] = clampf(static_cast<float>(mem.tray_hab_picks[at(s)][at(h)]) / 8.0f, 0.0f, 1.5f);
      tp[45 + h] = clampf(static_cast<float>(mem.tray_passed_hab[at(s)][at(h)]) / 10.0f, 0.0f, 1.5f);
      tp[53 + h] = clampf(static_cast<float>(mem.played_hab[at(s)][at(h)]) / 5.0f, 0.0f, 1.5f);
    }
    for (int n = 0; n < 5; ++n) {
      tp[35 + n] = clampf(static_cast<float>(mem.tray_nest_picks[at(s)][at(n)]) / 6.0f, 0.0f, 1.5f);
      tp[48 + n] = clampf(static_cast<float>(mem.tray_passed_nest[at(s)][at(n)]) / 8.0f, 0.0f, 1.5f);
      tp[56 + n] = clampf(static_cast<float>(mem.played_nest[at(s)][at(n)]) / 6.0f, 0.0f, 1.5f);
    }
    for (int f = 0; f < kNumFoods; ++f) {
      tp[40 + f] = clampf(static_cast<float>(mem.tray_food_picks[at(s)][at(f)]) / 8.0f, 0.0f, 1.5f);
    }
    tp[61] = clampf(static_cast<float>(mem.extra_bonuses_drawn[at(s)]) / 4.0f, 0.0f, 1.5f);
    tp[62] = clampf(static_cast<float>(mem.hidden_tucks[at(s)]) / 10.0f, 0.0f, 1.5f);
    tp[63] = clampf(static_cast<float>(mem.hidden_discards[at(s)]) / 6.0f, 0.0f, 1.5f);
  }

  // ---- Context Tokens 209..211: Opponent 3 habitat summaries ----
  for (int h = 0; h < kNumHabitats; ++h) {
    float* th = out->data() + (kNumBeliefCardTokens + 3 + h) * kBeliefTokenDim;
    const int hc = d.hab_count[at(opp)][at(h)];
    th[2] = 1.0f;
    th[3] = -1.0f;
    th[4 + h] = 1.0f;
    th[7] = static_cast<float>(hc) / 5.0f;
    th[8] = static_cast<float>(kMaxHabitatSlots - hc) / 5.0f;
    int eggs = 0, cap = 0, cached = 0, tucked = 0, vp = 0, ws = 0;
    int pred = 0, flock = 0, bpow = 0, brown = 0, pink = 0;
    for (int c = 0; c < hc; ++c) {
      const int sb = d.slot_bird[at(opp)][at(h)][at(c)];
      eggs += d.slot_eggs[at(opp)][at(h)][at(c)];
      cached += d.slot_cached[at(opp)][at(h)][at(c)];
      tucked += d.slot_tucked[at(opp)][at(h)][at(c)];
      if (sb >= 0 && sb < kNumBirds) {
        const auto& sp = kBirdSpecs[at(sb)];
        cap += sp.egg_limit;
        vp += sp.vp;
        ws += sp.wingspan_cm;
        if (sp.is_predator) ++pred;
        if (sp.is_flocking) ++flock;
        if (sp.power_kind == kPowerDrawBonusKeep) ++bpow;
        if (sp.power_color == kColorBrown) ++brown;
        if (sp.power_color == kColorPink) ++pink;
      }
    }
    th[9] = static_cast<float>(eggs) / 15.0f;
    th[10] = static_cast<float>(std::max(0, cap - eggs)) / 15.0f;
    th[11] = clampf(static_cast<float>(cached) / 10.0f, 0.0f, 1.5f);
    th[12] = clampf(static_cast<float>(tucked) / 12.0f, 0.0f, 1.5f);
    th[13] = clampf(static_cast<float>(vp) / 30.0f, 0.0f, 1.5f);
    th[14] = clampf(static_cast<float>(ws) / 400.0f, 0.0f, 1.5f);
    th[15] = static_cast<float>(pred) / 5.0f;
    th[16] = static_cast<float>(flock) / 5.0f;
    th[17] = static_cast<float>(bpow) / 3.0f;
    th[18] = static_cast<float>(brown) / 5.0f;
    th[19] = static_cast<float>(pink) / 5.0f;
    th[20] = clampf(static_cast<float>(mem.tray_hab_picks[at(opp)][at(h)]) / 8.0f, 0.0f, 1.5f);
    th[21] = clampf(static_cast<float>(mem.tray_passed_hab[at(opp)][at(h)]) / 10.0f, 0.0f, 1.5f);
  }

  // ---- Context Token 212: Unseen bird & bonus pool distribution summary ----
  {
    float* tp = out->data() + (kNumBeliefCardTokens + 6) * kBeliefTokenDim;
    tp[2] = 1.0f;
    const float inv_unseen_bn = unseen_bn_cnt > 0.0f ? (1.0f / unseen_bn_cnt) : 0.0f;
    tp[4] = unseen_bird_cnt / 180.0f;
    tp[5] = unseen_bn_cnt / 26.0f;
    tp[6] = base_bird_prob;
    tp[7] = base_bn_prob;
    for (int h = 0; h < kNumHabitats; ++h) tp[8 + h] = static_cast<float>(u_hab[at(h)]) * inv_unseen_b;
    for (int n = 0; n < 5; ++n) tp[11 + n] = static_cast<float>(u_nest[at(n)]) * inv_unseen_b;
    for (int f = 0; f < kNumFoods; ++f) tp[16 + f] = static_cast<float>(u_food[at(f)]) * inv_unseen_b;
    tp[21] = static_cast<float>(u_pred) * inv_unseen_b;
    tp[22] = static_cast<float>(u_flock) * inv_unseen_b;
    tp[23] = static_cast<float>(u_bonus_pow) * inv_unseen_b;
    tp[24] = static_cast<float>(u_aff_opp) * inv_unseen_b;
    tp[25] = static_cast<float>(u_w50) * inv_unseen_b;
    tp[26] = static_cast<float>(u_w65) * inv_unseen_b;
    tp[27] = static_cast<float>(u_w75) * inv_unseen_b;
    tp[28] = static_cast<float>(u_w100) * inv_unseen_b;
    tp[29] = static_cast<float>(u_w0) * inv_unseen_b;
    std::array<int, 5> u_bkind{};
    int u_rej = 0;
    for (int bn : ub.unseen_bonuses) {
      const auto k = kBonusSpecs[at(bn)].kind;
      if (k <= kBonusHandSizeAtEnd) u_bkind[at(k)]++;
      if (mem.rejected_bonuses[at(opp)][at(bn)] == 1) ++u_rej;
    }
    for (int k = 0; k < 5; ++k) tp[30 + k] = static_cast<float>(u_bkind[at(k)]) * inv_unseen_bn;
    tp[35] = static_cast<float>(u_rej) * inv_unseen_bn;
    tp[36] = static_cast<float>(ubi.known_discarded_birds.size()) / 30.0f;
    tp[37] = static_cast<float>(ub.seen_discarded_by_me.size()) / 10.0f;
  }

  // ---- Context Token 213: Round-goal / tempo / score comparison (me vs opp) ----
  {
    float* tc = out->data() + (kNumBeliefCardTokens + 7) * kBeliefTokenDim;
    tc[2] = 1.0f;
    tc[4] = clampf(unreal_goal_vp[at(me)] / 20.0f, 0.0f, 1.5f);
    tc[5] = clampf(unreal_goal_vp[at(opp)] / 20.0f, 0.0f, 1.5f);
    tc[6] = clampf((unreal_goal_vp[at(me)] - unreal_goal_vp[at(opp)]) / 15.0f, -1.5f, 1.5f);
    tc[7] = clampf(static_cast<float>(d.public_vp[at(me)] - d.public_vp[at(opp)]) / 40.0f, -1.5f, 1.5f);
    tc[8] = clampf(static_cast<float>(d.cubes_left[at(me)] - d.cubes_left[at(opp)]) / 8.0f, -1.0f, 1.0f);
    tc[9] = clampf(static_cast<float>(me_rem_future - opp_rem_future) / 8.0f, -1.0f, 1.0f);
    tc[10] = clampf(static_cast<float>(d.hand_count[at(me)] - d.hand_count[at(opp)]) / 8.0f, -1.5f, 1.5f);
    tc[11] = clampf(static_cast<float>(d.bonus_count[at(me)] - d.bonus_count[at(opp)]) / 4.0f, -1.0f, 1.0f);
    tc[12] = clampf(static_cast<float>(st.total_food_supply(me) - st.total_food_supply(opp)) / 8.0f, -1.5f, 1.5f);
    tc[13] = clampf(static_cast<float>(st.total_eggs_on_board(me) - st.total_eggs_on_board(opp)) / 12.0f, -1.5f, 1.5f);
    tc[14] = clampf(static_cast<float>(st.total_birds_on_board(me) - opp_board_birds) / 8.0f, -1.5f, 1.5f);
    tc[15] = static_cast<float>(std::max(0, kNumHabitats * kMaxHabitatSlots - opp_board_birds)) / 15.0f;
    tc[16] = clampf(static_cast<float>(mem.post_bonus_tray_takes[at(opp)]) / 6.0f, 0.0f, 1.5f);
    tc[17] = clampf(static_cast<float>(mem.post_bonus_tray_passes[at(opp)]) / 6.0f, 0.0f, 1.5f);
    tc[18] = clampf(static_cast<float>(mem.post_bonus_picked_egg4[at(opp)]) / 4.0f, 0.0f, 1.5f);
    tc[19] = clampf(static_cast<float>(mem.post_bonus_passed_aff_egg4[at(opp)]) / 4.0f, 0.0f, 1.5f);
  }

  // ---- Context Tokens 214..229: Chronological 16-slot public event ring buffer ----
  const int ev_cnt = std::clamp(mem.event_count, 0, kNumBeliefEventHistory);
  const int ev_start = (mem.event_head - ev_cnt + kNumBeliefEventHistory) % kNumBeliefEventHistory;
  for (int i = 0; i < ev_cnt; ++i) {
    const auto& ev = mem.event_ring[at((ev_start + i) % kNumBeliefEventHistory)];
    if (ev.kind <= kEvNone || ev.kind > kEvBonusDiscarded) continue;
    float* te = out->data() + (kNumBeliefCardTokens + 8 + i) * kBeliefTokenDim;
    te[2] = 1.0f;
    te[3] = (ev.actor < 0) ? 0.0f : (ev.actor == me ? 1.0f : -1.0f);
    te[4] = static_cast<float>(i + 1) / static_cast<float>(kNumBeliefEventHistory);
    te[5 + ev.kind] = 1.0f;

    if (ev.kind == kEvSetupSealed) {
      const int me_kept = (me == 0) ? ev.arg0 : ev.arg1;
      const int opp_kept = (me == 0) ? ev.arg1 : ev.arg0;
      const int me_fmask = (ev.arg2 >> (8 * me)) & 0x1F;
      const int opp_fmask = (ev.arg2 >> (8 * opp)) & 0x1F;
      te[17] = static_cast<float>(me_kept) / 5.0f;
      te[18] = static_cast<float>(opp_kept) / 5.0f;
      for (int f = 0; f < kNumFoods; ++f) {
        te[19 + f] = (me_fmask & (1 << f)) ? 1.0f : 0.0f;
        te[24 + f] = (opp_fmask & (1 << f)) ? 1.0f : 0.0f;
      }
    } else if (ev.kind == kEvTrayPassUp) {
      const int passed_cnt = ev.arg2 & 15;
      const int aff_cnt = (ev.arg2 >> 4) & 15;
      te[17] = ev.arg1 > 0 ? 1.0f : 0.0f;
      te[18] = static_cast<float>(passed_cnt) / 3.0f;
      te[19] = static_cast<float>(aff_cnt) / 3.0f;
      if (ev.arg0 >= 0 && ev.arg0 < kNumBirds) {
        const auto& sp = kBirdSpecs[at(ev.arg0)];
        te[20] = static_cast<float>(ev.arg0 + 1) / 180.0f;
        te[21] = static_cast<float>(sp.vp) / 9.0f;
        te[22] = static_cast<float>(sp.egg_limit) / 6.0f;
        for (int h = 0; h < kNumHabitats; ++h) {
          if (sp.CanLiveIn(static_cast<Habitat>(h))) te[23 + h] = 1.0f;
        }
      }
    } else if (ev.kind == kEvGainPublicBird || ev.kind == kEvStartPlayBird ||
               ev.kind == kEvBirdPlaced || ev.kind == kEvPublicHandDiscard ||
               ev.kind == kEvPredatorHunt) {
      if (ev.arg0 >= 0 && ev.arg0 < kNumBirds) {
        const auto& sp = kBirdSpecs[at(ev.arg0)];
        te[17] = static_cast<float>(ev.arg0 + 1) / 180.0f;
        te[18] = static_cast<float>(sp.vp) / 9.0f;
        te[19] = static_cast<float>(sp.egg_limit) / 6.0f;
        te[20] = clampf(static_cast<float>(sp.wingspan_cm) / 150.0f, 0.0f, 1.5f);
        for (int h = 0; h < kNumHabitats; ++h) {
          if (sp.CanLiveIn(static_cast<Habitat>(h))) te[21 + h] = 1.0f;
        }
        if (sp.nest >= 0 && sp.nest < 5) te[24 + sp.nest] = 1.0f;
      }
      te[29] = static_cast<float>(std::max(0, ev.arg1)) / 3.0f;
    } else if (ev.kind == kEvHiddenHandRemove) {
      te[17] = clampf(static_cast<float>(std::max(0, ev.arg0)) / 10.0f, 0.0f, 1.5f);
      te[18] = ev.arg1 > 0 ? 1.0f : 0.0f;
      te[19] = (ev.arg0 == 1) ? 1.0f : 0.0f;
    } else if (ev.kind == kEvBonusGained) {
      te[17] = static_cast<float>(std::max(0, ev.arg0)) / 3.0f;
    } else if (ev.kind == kEvBonusDiscarded) {
      if (ev.arg0 >= 0 && ev.arg0 < kNumBonuses) {
        te[17] = static_cast<float>(ev.arg0 + 1) / 26.0f;
        te[18 + static_cast<int>(kBonusSpecs[at(ev.arg0)].kind)] = 1.0f;
      }
    }
  }
}

void WingspanBeliefLabelExtractor::extract(const IGameState& truth_state,
                                           int observer,
                                           std::vector<std::vector<int>>* out_hand_counts,
                                           std::vector<int>* out_remaining,
                                           std::vector<int>* out_alive) const {
  const auto& d = checked_cast<WingspanState>(truth_state).data;
  const int opp = 1 - observer;
  const UnseenBonusInfo ub = collect_unseen_bonuses(d, observer);
  const UnseenBirdInfo ubi = collect_unseen_birds(d, observer, nullptr);

  out_remaining->assign(at(kNumBeliefClasses), 0);
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    (*out_remaining)[at(bn)] = ub.in_unseen[at(bn)] ? 1 : 0;
  }
  for (int b = 0; b < kNumBirds; ++b) {
    (*out_remaining)[at(kNumBonuses + b)] = ubi.in_unseen[at(b)] ? 1 : 0;
  }

  out_hand_counts->assign(kNumBeliefSegments, std::vector<int>(at(kNumBeliefClasses), 0));
  out_alive->assign(1, 0);
  if (d.phase == kPhaseSetup) return;

  int held0 = 0, held1 = 0;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_has_card[at(opp)][at(bn)] == 1) {
      if ((*out_remaining)[at(bn)] != 1) {
        throw std::logic_error("wingspan belief label: opp bonus not in unseen pool");
      }
      (*out_hand_counts)[0][at(bn)] = 1;
      ++held0;
    }
  }
  for (int b = 0; b < kNumBirds; ++b) {
    if (d.hand_has_bird[at(opp)][at(b)] == 1 && !ubi.in_known_opp[at(b)]) {
      if ((*out_remaining)[at(kNumBonuses + b)] != 1) {
        throw std::logic_error("wingspan belief label: opp bird not in unseen pool");
      }
      (*out_hand_counts)[1][at(kNumBonuses + b)] = 1;
      ++held1;
    }
  }
  (*out_alive)[0] = (held0 + held1 > 0) ? 1 : 0;
}

}  // namespace board_ai::wingspan
