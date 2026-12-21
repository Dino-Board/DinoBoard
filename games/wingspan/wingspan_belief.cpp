#include "wingspan_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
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

}  // namespace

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

  if (mem && d.phase != kPhaseSetup) {
    for (int b = 0; b < kNumBirds; ++b) {
      if (mem->known_hand[at(opp)][at(b)] == 1 && accounted[at(b)] == 0 &&
          static_cast<int>(u.known_opp_birds.size()) < d.hand_count[at(opp)]) {
        accounted[at(b)] = 1;
        u.known_opp_birds.push_back(b);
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

// Reads ONLY viz=1 bonus slots for `observer` (own bonuses, own setup/pending choices, own seen discards).
UnseenBonusInfo collect_unseen_bonuses(const WingspanData& d, int observer) {
  UnseenBonusInfo u;
  std::array<std::uint8_t, kNumBonuses> accounted{};
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!d.is_bonus_enabled(bn)) {
      accounted[at(bn)] = 1;
      continue;
    }
    if (d.bonus_has_card[at(observer)][at(bn)] == 1) accounted[at(bn)] = 1;
    if (d.seen_discarded_bonuses[at(observer)][at(bn)] == 1) {
      accounted[at(bn)] = 1;
      u.seen_discarded_by_me.push_back(bn);
    }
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
    if (accounted[at(bn)] == 0) {
      u.unseen_bonuses.push_back(bn);
      u.in_unseen[at(bn)] = 1;
    }
  }
  return u;
}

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
  cached_bonus_samples_.reset();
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
          if (idx < static_cast<int>(v.size())) arr[at(p)][at(c)] = v[at(idx)];
        }
      }
    }
  };
  load_1d("setup_commits", mem_.setup_commits);
  load_1d("setup_kept_birds", mem_.setup_kept_birds);
  load_1d("setup_kept_food", mem_.setup_kept_food);
  load_1d("tray_takes", mem_.tray_takes);
  load_1d("deck_draws_total", mem_.deck_draws_total);
  load_1d("deck_draws_over_tray", mem_.deck_draws_over_tray);
  load_1d("tray_pass_events", mem_.tray_pass_events);
  load_1d("tray_picked_egg4", mem_.tray_picked_egg4);
  load_1d("tray_passed_egg4", mem_.tray_passed_egg4);
  load_1d("extra_bonuses_drawn", mem_.extra_bonuses_drawn);
  load_1d("hidden_tucks", mem_.hidden_tucks);
  load_1d("hidden_discards", mem_.hidden_discards);
  load_2d("tray_hab_picks", mem_.tray_hab_picks, kNumHabitats);
  load_2d("tray_nest_picks", mem_.tray_nest_picks, 5);
  load_2d("tray_food_picks", mem_.tray_food_picks, kNumFoods);
  load_2d("tray_bonus_matches", mem_.tray_bonus_matches, kNumBonuses);
  load_2d("tray_passed_hab", mem_.tray_passed_hab, kNumHabitats);
  load_2d("tray_passed_nest", mem_.tray_passed_nest, 5);
  load_2d("tray_passed_bonus", mem_.tray_passed_bonus, kNumBonuses);
  load_2d("tray_passed_affordable_bonus", mem_.tray_passed_affordable_bonus, kNumBonuses);
  load_2d("played_hab", mem_.played_hab, kNumHabitats);
  load_2d("played_nest", mem_.played_nest, 5);

  if (auto it = payload.find("setup_discarded_birds"); it != payload.end()) {
    for (int b : any_int_list(it->second, "setup_discarded_birds")) {
      if (b >= 0 && b < kNumBirds) mem_.setup_discarded_birds[at(b)] = 1;
    }
  }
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
        if (b >= 0 && b < kNumBirds) mem_.known_hand[at(p)][at(b)] = 1;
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
  m["setup_commits"] = std::any(std::vector<int>{mem_.setup_commits[0], mem_.setup_commits[1]});
  m["setup_kept_birds"] = std::any(std::vector<int>{mem_.setup_kept_birds[0], mem_.setup_kept_birds[1]});
  m["setup_kept_food"] = std::any(std::vector<int>{mem_.setup_kept_food[0], mem_.setup_kept_food[1]});
  m["tray_takes"] = std::any(std::vector<int>{mem_.tray_takes[0], mem_.tray_takes[1]});
  m["deck_draws_total"] = std::any(std::vector<int>{mem_.deck_draws_total[0], mem_.deck_draws_total[1]});
  m["deck_draws_over_tray"] = std::any(std::vector<int>{mem_.deck_draws_over_tray[0], mem_.deck_draws_over_tray[1]});
  m["tray_pass_events"] = std::any(std::vector<int>{mem_.tray_pass_events[0], mem_.tray_pass_events[1]});
  m["tray_picked_egg4"] = std::any(std::vector<int>{mem_.tray_picked_egg4[0], mem_.tray_picked_egg4[1]});
  m["tray_passed_egg4"] = std::any(std::vector<int>{mem_.tray_passed_egg4[0], mem_.tray_passed_egg4[1]});
  m["extra_bonuses_drawn"] = std::any(std::vector<int>{mem_.extra_bonuses_drawn[0], mem_.extra_bonuses_drawn[1]});
  m["hidden_tucks"] = std::any(std::vector<int>{mem_.hidden_tucks[0], mem_.hidden_tucks[1]});
  m["hidden_discards"] = std::any(std::vector<int>{mem_.hidden_discards[0], mem_.hidden_discards[1]});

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
      for (int c = 0; c < cols; ++c) v.push_back(arr[at(p)][at(c)]);
    }
    m[key] = std::any(std::move(v));
  };
  ser_2d("tray_hab_picks", mem_.tray_hab_picks, kNumHabitats);
  ser_2d("tray_nest_picks", mem_.tray_nest_picks, 5);
  ser_2d("tray_food_picks", mem_.tray_food_picks, kNumFoods);
  ser_2d("tray_bonus_matches", mem_.tray_bonus_matches, kNumBonuses);
  ser_2d("tray_passed_hab", mem_.tray_passed_hab, kNumHabitats);
  ser_2d("tray_passed_nest", mem_.tray_passed_nest, 5);
  ser_2d("tray_passed_bonus", mem_.tray_passed_bonus, kNumBonuses);
  ser_2d("tray_passed_affordable_bonus", mem_.tray_passed_affordable_bonus, kNumBonuses);
  ser_2d("played_hab", mem_.played_hab, kNumHabitats);
  ser_2d("played_nest", mem_.played_nest, 5);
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
  cached_bonus_samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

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
      }
      continue;
    }

    auto it_p = payload.find("actor");
    if (it_p == payload.end() || it_p->second.type() != typeid(int)) continue;
    const int p = std::any_cast<int>(it_p->second);
    if (p < 0 || p >= kNumPlayers) continue;

    if (kind == "setup_commit") {
      mem_.setup_commits[at(p)]++;
    } else if (kind == "deck_draw") {
      mem_.deck_draws_total[at(p)]++;
    } else if (kind == "tray_pass_up") {
      mem_.tray_pass_events[at(p)]++;
      if (auto it_dd = payload.find("drew_deck"); it_dd != payload.end() && it_dd->second.type() == typeid(int)) {
        if (std::any_cast<int>(it_dd->second) != 0) mem_.deck_draws_over_tray[at(p)]++;
      }
      if (auto it_pb = payload.find("passed_birds"); it_pb != payload.end()) {
        for (int bid : any_int_list(it_pb->second, "passed_birds")) {
          if (bid < 0 || bid >= kNumBirds) continue;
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
          for (int bn = 0; bn < kNumBonuses; ++bn) {
            if (kBonusSpecs[at(bn)].MatchesBird(bid)) mem_.tray_passed_affordable_bonus[at(p)][at(bn)]++;
          }
        }
      }
    } else if (kind == "gain_public_bird") {
      auto it_b = payload.find("bird_id");
      if (it_b == payload.end() || it_b->second.type() != typeid(int)) continue;
      const int bid = std::any_cast<int>(it_b->second);
      if (bid < 0 || bid >= kNumBirds) continue;
      mem_.known_hand[at(p)][at(bid)] = 1;
      mem_.tray_takes[at(p)]++;
      const auto& sp = kBirdSpecs[at(bid)];
      if (sp.egg_limit >= 4) mem_.tray_picked_egg4[at(p)]++;
      for (int h = 0; h < kNumHabitats; ++h) {
        if (sp.CanLiveIn(static_cast<Habitat>(h))) mem_.tray_hab_picks[at(p)][at(h)]++;
      }
      if (sp.nest >= 0 && sp.nest < 5) mem_.tray_nest_picks[at(p)][at(sp.nest)]++;
      for (int f = 0; f < kNumFoods; ++f) {
        if (sp.food_cost[at(f)] > 0) mem_.tray_food_picks[at(p)][at(f)]++;
      }
      for (int bn = 0; bn < kNumBonuses; ++bn) {
        if (kBonusSpecs[at(bn)].MatchesBird(bid)) mem_.tray_bonus_matches[at(p)][at(bn)]++;
      }
    } else if (kind == "start_play_bird") {
      if (auto it_b = payload.find("bird_id"); it_b != payload.end() && it_b->second.type() == typeid(int)) {
        const int bid = std::any_cast<int>(it_b->second);
        if (bid >= 0 && bid < kNumBirds) mem_.known_hand[at(p)][at(bid)] = 0;
      }
    } else if (kind == "bird_placed") {
      if (auto it_b = payload.find("bird_id"); it_b != payload.end() && it_b->second.type() == typeid(int)) {
        const int bid = std::any_cast<int>(it_b->second);
        if (bid >= 0 && bid < kNumBirds) {
          mem_.known_hand[at(p)][at(bid)] = 0;
          const auto nest = kBirdSpecs[at(bid)].nest;
          if (nest >= 0 && nest < 5) mem_.played_nest[at(p)][at(nest)]++;
        }
      }
      if (auto it_h = payload.find("habitat"); it_h != payload.end() && it_h->second.type() == typeid(int)) {
        const int h = std::any_cast<int>(it_h->second);
        if (h >= 0 && h < kNumHabitats) mem_.played_hab[at(p)][at(h)]++;
      }
    } else if (kind == "hidden_hand_remove") {
      mem_.known_hand[at(p)].fill(0);
      int is_tuck = 0;
      if (auto it_t = payload.find("is_tuck"); it_t != payload.end() && it_t->second.type() == typeid(int)) {
        is_tuck = std::any_cast<int>(it_t->second);
      }
      if (is_tuck != 0) mem_.hidden_tucks[at(p)]++;
      else mem_.hidden_discards[at(p)]++;
    } else if (kind == "bonus_gained") {
      int delta = 1;
      if (auto it_d = payload.find("delta"); it_d != payload.end() && it_d->second.type() == typeid(int)) {
        delta = std::any_cast<int>(it_d->second);
      }
      mem_.extra_bonuses_drawn[at(p)] += std::max(0, delta);
    }
  }
}

void WingspanBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                             const IBeliefFeatureExtractor* extractor,
                                             const IBeliefEvaluator* evaluator) {
  cached_bonus_samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumBonuses || layout.segments != 1) {
    throw std::logic_error("wingspan tracker: unexpected belief sequence layout");
  }

  const auto& d = checked_cast<WingspanState>(root_state).data;
  const int opp = 1 - root_player;
  const int need_opp_bonuses = d.bonus_count[at(opp)];
  const UnseenBonusInfo ub = collect_unseen_bonuses(d, root_player);
  if (need_opp_bonuses <= 0 || need_opp_bonuses > static_cast<int>(ub.unseen_bonuses.size())) return;

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumBonuses), 0);
  for (int bn : ub.unseen_bonuses) problem.pool[at(bn)] = 1;
  problem.sizes = {need_opp_bonuses};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("wingspan tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x57494E47424C4654ULL);
  cached_bonus_samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void WingspanBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                             std::mt19937_64& rng) const {
  auto* st = dynamic_cast<WingspanState*>(&state);
  if (!st || observer < 0 || observer >= kNumPlayers) return;
  auto& d = st->data;
  const int opp = 1 - observer;

  // 1. Sample opponent bonus cards & hidden bonus deck/discard with exact 26-card conservation.
  const UnseenBonusInfo ub = collect_unseen_bonuses(d, observer);
  const int need_opp_bonuses = std::max<int>(0, d.bonus_count[at(opp)]);
  std::vector<int> opp_bonuses;

  const bool use_cached = cached_bonus_samples_ && !cached_bonus_samples_->empty() &&
                          samples_observer_ == observer &&
                          samples_state_ == state.state_hash_for_perspective(observer);
  if (use_cached && need_opp_bonuses > 0) {
    std::uniform_int_distribution<std::size_t> pick(0, cached_bonus_samples_->size() - 1);
    const auto& sampled = (*cached_bonus_samples_)[pick(rng)][0];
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

  // 2. Sample opponent bird hand, setup deal, deck, and face-down discard (leaving tucked cards out).
  const UnseenBirdInfo ubi = collect_unseen_birds(d, observer, &mem_);
  std::vector<int> rem_birds = ubi.unseen_birds;
  std::shuffle(rem_birds.begin(), rem_birds.end(), rng);
  std::size_t bcur = 0;
  auto pop_bird = [&]() -> int { return bcur < rem_birds.size() ? rem_birds[bcur++] : -1; };

  d.setup_dealt_birds[at(opp)].fill(-1);
  if (d.phase == kPhaseSetup) {
    for (int i = 0; i < kStartDealBirds; ++i) {
      d.setup_dealt_birds[at(opp)][at(i)] = static_cast<std::int16_t>(pop_bird());
    }
  }

  d.hand_has_bird[at(opp)].fill(0);
  for (int b : ubi.known_opp_birds) d.hand_has_bird[at(opp)][at(b)] = 1;
  const int need_opp_birds =
      std::max<int>(0, d.hand_count[at(opp)] - static_cast<int>(ubi.known_opp_birds.size()));
  for (int i = 0; i < need_opp_birds; ++i) {
    const int b = pop_bird();
    if (b >= 0) d.hand_has_bird[at(opp)][at(b)] = 1;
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

  static const WingspanBeliefMemory kEmptyMem{};
  const auto* tr = dynamic_cast<const WingspanBeliefTracker*>(tracker);
  const WingspanBeliefMemory& mem = tr ? tr->memory() : kEmptyMem;

  const UnseenBonusInfo ub = collect_unseen_bonuses(d, me);
  const UnseenBirdInfo ubi = collect_unseen_birds(d, me, tr ? &mem : nullptr);
  const float unseen_bn_cnt = static_cast<float>(ub.unseen_bonuses.size());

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
  int u_w50 = 0, u_w65 = 0, u_w75 = 0, u_w100 = 0, u_w0 = 0;
  for (int bid : ubi.unseen_birds) {
    const int w = kBirdSpecs[at(bid)].wingspan_cm;
    if (w == 0) ++u_w0;
    else {
      if (w < 50) ++u_w50;
      if (w < 65) ++u_w65;
      if (w < 75) ++u_w75;
      if (w < 100) ++u_w100;
    }
  }
  const float inv_unseen_b = ubi.unseen_birds.empty() ? 0.0f : (1.0f / static_cast<float>(ubi.unseen_birds.size()));

  // ---- Token 0: Global round / turn / goal / deck summary (64 floats) ----
  float* t0 = out->data();
  t0[0] = 1.0f;
  const int eff_r = std::clamp<int>(d.round, 0, kNumRounds - 1);
  if (d.round >= 0 && d.round < kNumRounds) t0[4 + d.round] = 1.0f;
  t0[8] = (d.goal_board_type == kGoalBoardBlue) ? 1.0f : 0.0f;
  t0[9] = clampf(static_cast<float>(d.ply) / 200.0f, 0.0f, 1.5f);
  t0[10] = static_cast<float>(d.cubes_left[0] + d.cubes_left[1]) / 16.0f;
  int rem_future = d.cubes_left[at(me)];
  for (int r = eff_r + 1; r < kNumRounds; ++r) rem_future += kTurnsPerRound[at(r)];
  t0[11] = static_cast<float>(rem_future) / 26.0f;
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
  t0[49] = static_cast<float>(ubi.unseen_birds.size()) / 180.0f;
  t0[50] = clampf(static_cast<float>(ubi.known_opp_birds.size()) / 10.0f, 0.0f, 1.5f);
  t0[51] = static_cast<float>(std::max(0, kNumFeederDice - static_cast<int>(d.feeder_count))) / 5.0f;
  t0[52] = st.can_reroll_feeder() ? 1.0f : 0.0f;
  t0[53] = static_cast<float>(u_w50) * inv_unseen_b;
  t0[54] = static_cast<float>(u_w65) * inv_unseen_b;
  t0[55] = static_cast<float>(u_w75) * inv_unseen_b;
  t0[56] = static_cast<float>(u_w100) * inv_unseen_b;
  t0[57] = static_cast<float>(u_w0) * inv_unseen_b;

  // ---- Tokens 1..2: Perspective-rotated [me, opp] player & behavioral tokens ----
  int opp_eggs_tot_saved = 0, opp_birds_1egg_saved = 0, opp_birds_4egg_saved = 0;
  int opp_birds_3egg_cap4_saved = 0, opp_birds_cap1_saved = 0, opp_birds_cap4_saved = 0;
  for (int rel = 0; rel < 2; ++rel) {
    const int p = (rel == 0) ? me : opp;
    const int other = 1 - p;
    float* tp = out->data() + (1 + rel) * kBeliefTokenDim;
    tp[1] = 1.0f;
    tp[2] = (rel == 0) ? 1.0f : 0.0f;
    tp[3] = (rel == 1) ? 1.0f : 0.0f;
    tp[4] = static_cast<float>(d.cubes_left[at(p)]) / 8.0f;
    tp[5] = clampf(static_cast<float>(d.hand_count[at(p)]) / 12.0f, 0.0f, 1.5f);
    tp[6] = clampf(static_cast<float>(d.bonus_count[at(p)]) / 5.0f, 0.0f, 1.5f);

    int birds_tot = 0, eggs_tot = 0, birds_1egg = 0, birds_4egg = 0, birds_vp = 0, ct_vp = 0;
    int birds_cap1 = 0, birds_cap4 = 0, birds_3egg_cap4 = 0;
    std::array<int, 5> nests{};
    for (int h = 0; h < kNumHabitats; ++h) {
      birds_tot += d.hab_count[at(p)][at(h)];
      for (int c = 0; c < d.hab_count[at(p)][at(h)]; ++c) {
        const int b = d.slot_bird[at(p)][at(h)][at(c)];
        const int eg = d.slot_eggs[at(p)][at(h)][at(c)];
        eggs_tot += eg;
        if (eg >= 1) ++birds_1egg;
        if (eg >= 4) ++birds_4egg;
        ct_vp += d.slot_cached[at(p)][at(h)][at(c)] + d.slot_tucked[at(p)][at(h)][at(c)];
        if (b >= 0) {
          const auto& sp = kBirdSpecs[at(b)];
          birds_vp += sp.vp;
          if (sp.egg_limit >= 1) ++birds_cap1;
          if (sp.egg_limit >= 4) {
            ++birds_cap4;
            if (eg == 3) ++birds_3egg_cap4;
          }
          if (sp.nest >= 0 && sp.nest < 5) nests[at(sp.nest)]++;
        }
      }
    }
    if (rel == 1) {
      opp_eggs_tot_saved = eggs_tot;
      opp_birds_1egg_saved = birds_1egg;
      opp_birds_4egg_saved = birds_4egg;
      opp_birds_3egg_cap4_saved = birds_3egg_cap4;
      opp_birds_cap1_saved = birds_cap1;
      opp_birds_cap4_saved = birds_cap4;
    }
    tp[7] = static_cast<float>(birds_tot) / 15.0f;
    tp[8] = clampf(static_cast<float>(eggs_tot) / 25.0f, 0.0f, 1.5f);
    tp[9] = clampf(static_cast<float>(st.total_food_supply(p)) / 12.0f, 0.0f, 1.5f);
    for (int f = 0; f < kNumFoods; ++f) tp[10 + f] = clampf(static_cast<float>(d.food[at(p)][at(f)]) / 6.0f, 0.0f, 1.5f);
    for (int h = 0; h < kNumHabitats; ++h) tp[15 + h] = static_cast<float>(d.hab_count[at(p)][at(h)]) / 5.0f;
    for (int nt = 0; nt < 5; ++nt) tp[18 + nt] = clampf(static_cast<float>(nests[at(nt)]) / 8.0f, 0.0f, 1.5f);
    tp[23] = static_cast<float>(birds_1egg) / 10.0f;
    tp[24] = static_cast<float>(birds_4egg) / 6.0f;
    tp[25] = static_cast<float>(std::min({d.hab_count[at(p)][0], d.hab_count[at(p)][1], d.hab_count[at(p)][2]})) / 5.0f;
    tp[26] = clampf(static_cast<float>(d.public_vp[at(p)]) / 100.0f, 0.0f, 1.5f);
    tp[27] = clampf(static_cast<float>(d.public_vp[at(p)] - d.public_vp[at(other)]) / 40.0f, -1.5f, 1.5f);
    tp[28] = unreal_goal_vp[at(p)] / 20.0f;
    tp[29] = clampf(static_cast<float>(birds_vp) / 60.0f, 0.0f, 1.5f);
    tp[30] = clampf(static_cast<float>(ct_vp) / 30.0f, 0.0f, 1.5f);
    tp[31] = mem.setup_sealed ? static_cast<float>(mem.setup_kept_birds[at(p)]) / 5.0f : 0.0f;
    tp[32] = mem.setup_sealed ? static_cast<float>(mem.setup_kept_food[at(p)]) / 5.0f : 0.0f;
    tp[33] = clampf(static_cast<float>(mem.extra_bonuses_drawn[at(p)]) / 4.0f, 0.0f, 1.5f);
    tp[34] = clampf(static_cast<float>(mem.tray_takes[at(p)]) / 15.0f, 0.0f, 1.5f);
    for (int h = 0; h < kNumHabitats; ++h) tp[35 + h] = clampf(static_cast<float>(mem.tray_hab_picks[at(p)][at(h)]) / 10.0f, 0.0f, 1.5f);
    for (int nt = 0; nt < 5; ++nt) tp[38 + nt] = clampf(static_cast<float>(mem.tray_nest_picks[at(p)][at(nt)]) / 8.0f, 0.0f, 1.5f);
    for (int f = 0; f < kNumFoods; ++f) tp[43 + f] = clampf(static_cast<float>(mem.tray_food_picks[at(p)][at(f)]) / 10.0f, 0.0f, 1.5f);
    tp[48] = clampf(static_cast<float>(mem.hidden_tucks[at(p)]) / 8.0f, 0.0f, 1.5f);
    tp[49] = clampf(static_cast<float>(mem.hidden_discards[at(p)]) / 8.0f, 0.0f, 1.5f);
    tp[50] = clampf(static_cast<float>(mem.deck_draws_total[at(p)]) / 15.0f, 0.0f, 1.5f);
    tp[51] = clampf(static_cast<float>(mem.deck_draws_over_tray[at(p)]) / 10.0f, 0.0f, 1.5f);
    tp[52] = clampf(static_cast<float>(mem.tray_pass_events[at(p)]) / 15.0f, 0.0f, 1.5f);
    for (int h = 0; h < kNumHabitats; ++h) tp[53 + h] = clampf(static_cast<float>(mem.tray_passed_hab[at(p)][at(h)]) / 10.0f, 0.0f, 1.5f);
    for (int nt = 0; nt < 5; ++nt) tp[56 + nt] = clampf(static_cast<float>(mem.tray_passed_nest[at(p)][at(nt)]) / 8.0f, 0.0f, 1.5f);
    tp[61] = static_cast<float>(birds_cap4) / 10.0f;
    const int min_h = std::min({static_cast<int>(d.hab_count[at(p)][0]), static_cast<int>(d.hab_count[at(p)][1]), static_cast<int>(d.hab_count[at(p)][2])});
    const int max_h = std::max({1, static_cast<int>(d.hab_count[at(p)][0]), static_cast<int>(d.hab_count[at(p)][1]), static_cast<int>(d.hab_count[at(p)][2])});
    tp[62] = static_cast<float>(min_h) / static_cast<float>(max_h);
    const int turns_so_far = std::max(1, kTotalTurnsPerPlayer - rem_future);
    tp[63] = clampf(static_cast<float>(mem.tray_takes[at(p)] + mem.deck_draws_total[at(p)]) / static_cast<float>(turns_so_far + 2), 0.0f, 1.5f);
  }

  // ---- Tokens 3..5: Opponent's 3 Habitat summary tokens ----
  for (int h = 0; h < kNumHabitats; ++h) {
    float* th = out->data() + (3 + h) * kBeliefTokenDim;
    const int n = d.hab_count[at(opp)][at(h)];
    th[2] = 1.0f;
    th[3] = static_cast<float>(h) / 2.0f;
    th[4 + h] = 1.0f;
    th[7] = static_cast<float>(n) / 5.0f;
    th[8] = static_cast<float>(kHabitatBaseYield[at(h)][at(n)]) / 4.0f;
    th[9] = static_cast<float>(kHabitatCanTrade[at(h)][at(n)]);
    int vp_s = 0, eg_s = 0, cap_s = 0, ca_s = 0, tu_s = 0, pred = 0, flock = 0, bnb = 0, sm = 0, lg = 0, sh = 0, mh = 0;
    for (int c = 0; c < n; ++c) {
      const int b = d.slot_bird[at(opp)][at(h)][at(c)];
      eg_s += d.slot_eggs[at(opp)][at(h)][at(c)];
      ca_s += d.slot_cached[at(opp)][at(h)][at(c)];
      tu_s += d.slot_tucked[at(opp)][at(h)][at(c)];
      th[38 + c] = 1.0f;
      if (b < 0) continue;
      const auto& sp = kBirdSpecs[at(b)];
      vp_s += sp.vp;
      cap_s += sp.egg_limit;
      th[43 + c] = static_cast<float>(sp.vp) / 9.0f;
      if (sp.nest >= 0 && sp.nest < 5) th[15 + sp.nest] += 0.2f;
      if (sp.power_color >= 1 && sp.power_color <= 3) th[20 + sp.power_color - 1] += 0.2f;
      if (sp.is_predator) ++pred;
      if (sp.is_flocking) ++flock;
      if (sp.power_kind == kPowerDrawBonusKeep) ++bnb;
      if (sp.wingspan_cm > 0 && sp.wingspan_cm < 30) ++sm;
      if (sp.wingspan_cm > 65) ++lg;
      for (int f = 0; f < kNumFoods; ++f) th[28 + f] += static_cast<float>(sp.food_cost[at(f)]) / 8.0f;
      if (sp.habitat_mask == (1u << h)) ++sh;
      else ++mh;
    }
    th[10] = static_cast<float>(vp_s) / 30.0f;
    th[11] = static_cast<float>(eg_s) / 15.0f;
    th[12] = static_cast<float>(cap_s) / 20.0f;
    th[13] = static_cast<float>(ca_s) / 15.0f;
    th[14] = static_cast<float>(tu_s) / 20.0f;
    th[23] = static_cast<float>(pred) / 5.0f;
    th[24] = static_cast<float>(flock) / 5.0f;
    th[25] = static_cast<float>(bnb) / 3.0f;
    th[26] = static_cast<float>(sm) / 5.0f;
    th[27] = static_cast<float>(lg) / 5.0f;
    th[33] = static_cast<float>(sh) / 5.0f;
    th[34] = static_cast<float>(mh) / 5.0f;
    th[35] = clampf(static_cast<float>(mem.played_hab[at(opp)][at(h)]) / 6.0f, 0.0f, 1.5f);
    th[36] = clampf(static_cast<float>(mem.tray_hab_picks[at(opp)][at(h)]) / 8.0f, 0.0f, 1.5f);
    int kh_hab = 0;
    for (int b : ubi.known_opp_birds) {
      if (kBirdSpecs[at(b)].CanLiveIn(static_cast<Habitat>(h))) ++kh_hab;
    }
    th[37] = static_cast<float>(kh_hab) / 5.0f;
    th[48] = clampf(static_cast<float>(mem.tray_passed_hab[at(opp)][at(h)]) / 10.0f, 0.0f, 1.5f);
    th[49] = clampf((static_cast<float>(mem.tray_hab_picks[at(opp)][at(h)]) -
                     0.5f * static_cast<float>(mem.tray_passed_hab[at(opp)][at(h)])) / 8.0f,
                    -1.0f, 1.5f);
    int r_1egg = 0, r_4egg = 0, r_cap4 = 0;
    for (int c = 0; c < n; ++c) {
      const int eg = d.slot_eggs[at(opp)][at(h)][at(c)];
      if (eg >= 1) ++r_1egg;
      if (eg >= 4) ++r_4egg;
      const int sb = d.slot_bird[at(opp)][at(h)][at(c)];
      if (sb >= 0 && kBirdSpecs[at(sb)].egg_limit >= 4) ++r_cap4;
    }
    th[50] = static_cast<float>(r_1egg) / 5.0f;
    th[51] = static_cast<float>(r_4egg) / 5.0f;
    th[52] = static_cast<float>(r_cap4) / 5.0f;
    th[53] = (n < kMaxHabitatSlots && kHabitatBaseYield[at(h)][at(n + 1)] > kHabitatBaseYield[at(h)][at(n)]) ? 1.0f : 0.0f;
    th[54] = (n < kMaxHabitatSlots && kHabitatCanTrade[at(h)][at(n + 1)] > kHabitatCanTrade[at(h)][at(n)]) ? 1.0f : 0.0f;
  }

  // ---- Tokens 6..31: 26 Bonus Candidate tokens (b = 0..25) ----
  const int opp_board_birds = st.total_birds_on_board(opp);
  const float base_prob =
      (unseen_bn_cnt > 0.0f) ? clampf(static_cast<float>(d.bonus_count[at(opp)]) / unseen_bn_cnt, 0.0f, 1.0f) : 0.0f;

  for (int b = 0; b < kNumBonuses; ++b) {
    float* tb = out->data() + (6 + b) * kBeliefTokenDim;
    const auto& bs = kBonusSpecs[at(b)];
    tb[3] = 1.0f;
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
    tb[17] = in_pool;
    tb[18] = (d.bonus_has_card[at(me)][at(b)] == 1) ? 1.0f : 0.0f;
    tb[19] = (d.seen_discarded_bonuses[at(me)][at(b)] == 1) ? 1.0f : 0.0f;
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

    int opp_kh_q = 0, me_hand_q = 0, tray_q = 0, pub_disc_q = 0, unseen_bird_q = 0, opp_sdisc_q = 0;
    const bool has_seat_sdisc =
        std::any_of(mem.setup_discarded_by_seat[0].begin(), mem.setup_discarded_by_seat[0].end(),
                    [](std::int8_t v) { return v != 0; }) ||
        std::any_of(mem.setup_discarded_by_seat[1].begin(), mem.setup_discarded_by_seat[1].end(),
                    [](std::int8_t v) { return v != 0; });
    auto bird_matches_bn = [&](int bid) -> bool {
      if (bs.kind == kBonusBirdMask) return bs.MatchesBird(bid);
      if (bs.kind == kBonusBirdsWith4PlusEggs) return kBirdSpecs[at(bid)].egg_limit >= 4;
      if (bs.kind == kBonusBirdsWith1PlusEggs) return kBirdSpecs[at(bid)].egg_limit >= 1;
      return false;
    };
    for (int bid : ubi.known_opp_birds) if (bird_matches_bn(bid)) ++opp_kh_q;
    for (int bid = 0; bid < kNumBirds; ++bid) {
      if (!bird_matches_bn(bid)) continue;
      if (d.hand_has_bird[at(me)][at(bid)] == 1) ++me_hand_q;
      if (d.bird_known_discarded[at(bid)] == 1) ++pub_disc_q;
      if (ubi.in_unseen[at(bid)]) ++unseen_bird_q;
      if (has_seat_sdisc) {
        if (mem.setup_discarded_by_seat[at(opp)][at(bid)] == 1) ++opp_sdisc_q;
      } else if (mem.setup_discarded_birds[at(bid)] == 1) {
        bool was_mine = (d.hand_has_bird[at(me)][at(bid)] == 1);
        for (int i = 0; i < kStartDealBirds; ++i) {
          if (d.setup_dealt_birds[at(me)][at(i)] == bid) was_mine = true;
        }
        if (!was_mine) ++opp_sdisc_q;
      }
    }
    for (int i = 0; i < kTraySize; ++i) {
      if (d.tray_birds[at(i)] >= 0 && bird_matches_bn(d.tray_birds[at(i)])) ++tray_q;
    }

    const int tray_picked_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.tray_picked_egg4[at(opp)] : mem.tray_bonus_matches[at(opp)][at(b)];
    const int tray_passed_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.tray_passed_egg4[at(opp)] : mem.tray_passed_bonus[at(opp)][at(b)];
    const int tray_passed_aff_m =
        (bs.kind == kBonusBirdsWith4PlusEggs) ? mem.tray_passed_egg4[at(opp)] : mem.tray_passed_affordable_bonus[at(opp)][at(b)];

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
    tb[42] = clampf(static_cast<float>(mem.tray_bonus_matches[at(me)][at(b)]) / 6.0f, 0.0f, 1.5f);
    tb[43] = static_cast<float>(opp_sdisc_q) / 5.0f;
    tb[44] = (d.bonus_count[at(opp)] == 1) ? 1.0f : 0.0f;
    tb[45] = static_cast<float>(kNumRounds - eff_r) / 4.0f;
    tb[46] = (next_gap > 0 && next_gap <= rem_future) ? 1.0f : 0.0f;
    tb[47] = in_pool * base_prob;

    float p0_rate = 0.0f;
    float board_aff = static_cast<float>(opp_q);
    if (enabled_birds_tot > 0) {
      if (bs.kind == kBonusBirdMask) {
        p0_rate = static_cast<float>(enabled_bonus_cnt[at(b)]) / static_cast<float>(enabled_birds_tot);
      } else if (bs.kind == kBonusBirdsWith4PlusEggs) {
        p0_rate = static_cast<float>(enabled_cap4) / static_cast<float>(enabled_birds_tot);
        board_aff = static_cast<float>(opp_birds_cap4_saved);
      } else if (bs.kind == kBonusBirdsWith1PlusEggs) {
        p0_rate = static_cast<float>(enabled_cap1) / static_cast<float>(enabled_birds_tot);
        board_aff = static_cast<float>(opp_birds_1egg_saved);
      } else if (bs.kind == kBonusMinHabitatBirds) {
        p0_rate = 1.0f / 3.0f;
      }
    }
    const float n_bd = static_cast<float>(opp_board_birds);
    const float exp_bd = n_bd * p0_rate;
    const float var_bd = n_bd * p0_rate * std::max(0.0f, 1.0f - p0_rate) + 0.25f;
    const int opp_disc_slots = mem.setup_sealed ? std::max(1, kStartDealBirds - mem.setup_kept_birds[at(opp)]) : 5;
    const int opp_min_hab = std::min({static_cast<int>(d.hab_count[at(opp)][0]),
                                      static_cast<int>(d.hab_count[at(opp)][1]),
                                      static_cast<int>(d.hab_count[at(opp)][2])});

    tb[48] = p0_rate;
    tb[49] = clampf((board_aff - exp_bd) / 6.0f, -1.5f, 1.5f);
    tb[50] = (p0_rate > 0.0f && n_bd > 0.0f) ? clampf((board_aff - exp_bd) / (std::sqrt(var_bd) * 2.5f), -1.5f, 1.5f) : 0.0f;
    tb[51] = clampf(static_cast<float>(tray_passed_m) / 8.0f, 0.0f, 1.5f);
    tb[52] = clampf(static_cast<float>(tray_passed_aff_m) / 6.0f, 0.0f, 1.5f);
    tb[53] = clampf((static_cast<float>(tray_picked_m) - 0.6f * static_cast<float>(tray_passed_aff_m)) /
                        std::max(1.0f, static_cast<float>(mem.tray_takes[at(opp)] + mem.tray_pass_events[at(opp)])),
                    -1.0f, 1.0f);
    tb[54] = clampf(static_cast<float>(opp_sdisc_q) / static_cast<float>(opp_disc_slots), 0.0f, 1.0f);
    tb[55] = static_cast<float>(unseen_bird_q) * inv_unseen_b;
    tb[56] = (bs.kind == kBonusBirdsWith1PlusEggs)
                 ? (static_cast<float>(opp_birds_1egg_saved) / std::max(1.0f, static_cast<float>(opp_birds_cap1_saved)))
                 : 0.0f;
    tb[57] = (bs.kind == kBonusBirdsWith1PlusEggs && opp_eggs_tot_saved > 0)
                 ? (static_cast<float>(opp_birds_1egg_saved) / static_cast<float>(opp_eggs_tot_saved))
                 : 0.0f;
    tb[58] = (bs.kind == kBonusBirdsWith4PlusEggs && opp_board_birds > 0)
                 ? (static_cast<float>(opp_birds_cap4_saved) / static_cast<float>(opp_board_birds))
                 : 0.0f;
    tb[59] = (bs.kind == kBonusBirdsWith4PlusEggs)
                 ? clampf((static_cast<float>(opp_birds_4egg_saved) + 0.5f * static_cast<float>(opp_birds_3egg_cap4_saved)) / 5.0f, 0.0f, 1.5f)
                 : 0.0f;
    tb[60] = (bs.kind == kBonusMinHabitatBirds) ? (static_cast<float>(opp_min_hab) / 5.0f) : 0.0f;
    tb[61] = (bs.kind == kBonusMinHabitatBirds && opp_board_birds >= 3)
                 ? clampf(3.0f * static_cast<float>(opp_min_hab) / static_cast<float>(opp_board_birds), 0.0f, 1.0f)
                 : 0.0f;
    tb[62] = (bs.kind == kBonusHandSizeAtEnd) ? clampf(static_cast<float>(d.hand_count[at(opp)]) / 8.0f, 0.0f, 1.5f) : 0.0f;
    tb[63] = (bs.kind == kBonusHandSizeAtEnd)
                 ? clampf(static_cast<float>(mem.tray_takes[at(opp)] + mem.deck_draws_total[at(opp)] -
                                             mem.hidden_tucks[at(opp)] - mem.hidden_discards[at(opp)]) / 12.0f,
                          -1.0f, 1.5f)
                 : 0.0f;
  }
}

void WingspanBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                           std::vector<std::vector<int>>* out_hand_counts,
                                           std::vector<int>* out_remaining,
                                           std::vector<int>* out_alive) const {
  const auto& d = checked_cast<WingspanState>(truth_state).data;
  const int opp = 1 - observer;
  const UnseenBonusInfo ub = collect_unseen_bonuses(d, observer);

  out_hand_counts->assign(1, std::vector<int>(at(kNumBonuses), 0));
  int held = 0;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (d.bonus_has_card[at(opp)][at(bn)] == 1) {
      if (!ub.in_unseen[at(bn)]) {
        throw std::logic_error("wingspan belief labels: opponent holds a bonus outside observer unseen pool");
      }
      (*out_hand_counts)[0][at(bn)] = 1;
      ++held;
    }
  }
  out_remaining->assign(at(kNumBonuses), 0);
  for (int bn : ub.unseen_bonuses) (*out_remaining)[at(bn)] = 1;
  out_alive->assign(1, held > 0 ? 1 : 0);
}

}  // namespace board_ai::wingspan
