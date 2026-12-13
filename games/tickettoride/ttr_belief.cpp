#include "ttr_belief.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../engine/core/belief_sequence.h"
#include "ttr_rules.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

int get_int(const AnyMap& m, const char* key) {
  const auto it = m.find(key);
  if (it == m.end()) {
    throw std::invalid_argument(std::string("tickettoride belief event missing key: ") + key);
  }
  return std::any_cast<int>(it->second);
}

int popcount9(int mask) {
  int cnt = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    if (mask & (1 << c)) ++cnt;
  }
  return cnt;
}

int available_passed_faceup_mask(const TicketToRideData& db, int chosen_color) {
  const int max_c = (db.phase == kPhaseDrawSecond) ? kNumColors : kNumCardTypes;
  int mask = 0;
  for (int c = 0; c < max_c; ++c) {
    if (c == chosen_color) continue;
    if (db.face_up_counts[at(c)] > 0) {
      mask |= (1 << c);
    }
  }
  return mask;
}

int opp_offered_count_public(const TicketToRideData& d, int opp) {
  if (d.phase == kPhaseInitTickets) return kInitialTicketsDealt;
  if (d.phase == kPhaseKeepTickets && d.current_player == opp) return d.pending_ticket_count;
  return 0;
}

}  // namespace

std::array<bool, kNumTickets> compute_unavailable_for_opp(const TicketToRideData& d, int observer) {
  std::array<bool, kNumTickets> unavail{};
  if (observer < 0 || observer >= kNumPlayers) return unavail;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.player_tickets[at(observer)][at(t)] == 1) unavail[at(t)] = true;
    if (d.buried_above[at(observer)][at(t)] >= 0) unavail[at(t)] = true;
  }
  for (int i = 0; i < 3; ++i) {
    const int tid = d.offered_tickets[at(observer)][at(i)];
    if (tid >= 0 && tid < kNumTickets) unavail[at(tid)] = true;
  }
  return unavail;
}

std::vector<PublicEvent> extract_events_ttr(const IGameState& before, ActionId action,
                                            const IGameState& after, int /*perspective*/) {
  const auto& sb = checked_cast<TicketToRideState>(before);
  const auto& sa = checked_cast<TicketToRideState>(after);
  const auto& db = sb.data;
  const auto& da = sa.data;
  const int actor = sb.current_player();

  std::vector<PublicEvent> events;

  // 0a. Simultaneous initial ticket selection sealed (both players' kept counts become public).
  if (db.phase == kPhaseInitTickets && da.phase == kPhaseMainTurn) {
    for (int p = 0; p < kNumPlayers; ++p) {
      AnyMap pl;
      pl["actor"] = std::any(p);
      pl["init"] = std::any(1);
      pl["dealt"] = std::any(kInitialTicketsDealt);
      pl["kept"] = std::any(static_cast<int>(da.ticket_count[at(p)]));
      pl["trains_left"] = std::any(static_cast<int>(da.trains_left[at(p)]));
      events.push_back({"tickets_kept", std::move(pl)});
    }
    return events;
  }

  // 0b. Mid-game ticket keep committed (kept count vs rejected count is public).
  if (db.phase == kPhaseKeepTickets) {
    const int kept = static_cast<int>(da.ticket_count[at(actor)]) -
                     static_cast<int>(db.ticket_count[at(actor)]);
    AnyMap pl;
    pl["actor"] = std::any(actor);
    pl["init"] = std::any(0);
    pl["dealt"] = std::any(static_cast<int>(db.pending_ticket_count));
    pl["kept"] = std::any(kept);
    pl["trains_left"] = std::any(static_cast<int>(db.trains_left[at(actor)]));
    events.push_back({"tickets_kept", std::move(pl)});
    return events;
  }

  // 1. Face-up train card draw (in MainTurn or DrawSecond).
  if ((db.phase == kPhaseMainTurn || db.phase == kPhaseDrawSecond) &&
      action >= kActDrawFaceUpBase && action < kActDrawFaceUpBase + kNumCardTypes) {
    const int c = action - kActDrawFaceUpBase;
    AnyMap p;
    p["actor"] = std::any(actor);
    p["color"] = std::any(c);
    p["passed_mask"] = std::any(available_passed_faceup_mask(db, c));
    events.push_back({"faceup_draw", std::move(p)});
    return events;
  }

  // 2. Blind train card draw.
  if ((db.phase == kPhaseMainTurn || db.phase == kPhaseDrawSecond) && action == kActDrawBlind) {
    AnyMap p;
    p["actor"] = std::any(actor);
    p["passed_mask"] = std::any(available_passed_faceup_mask(db, -1));
    events.push_back({"blind_draw", std::move(p)});
    return events;
  }

  // 3. Mid-game draw destination tickets.
  if (db.phase == kPhaseMainTurn && action == kActDrawTickets) {
    AnyMap p;
    p["actor"] = std::any(actor);
    p["count"] = std::any(static_cast<int>(da.pending_ticket_count));
    p["trains_left"] = std::any(static_cast<int>(db.trains_left[at(actor)]));
    events.push_back({"tickets_drawn", std::move(p)});
    return events;
  }

  // 4. Route claim completed (either single-step ClaimRoute or ChoosePayment).
  int claimed_route = -1;
  if (db.phase == kPhaseChoosePayment) {
    claimed_route = db.pending_route;
  } else if (db.phase == kPhaseMainTurn && action >= kActClaimRouteBase &&
             action < kActClaimRouteBase + kNumRoutes && da.phase != kPhaseChoosePayment) {
    claimed_route = action - kActClaimRouteBase;
  }
  if (claimed_route >= 0 && da.route_owner[at(claimed_route)] == actor) {
    int pay_color = kColorWild;
    int color_cards = 0;
    int wilds = 0;
    const int L = kRoutes[at(claimed_route)].length;

    if (db.phase == kPhaseChoosePayment) {
      if (action == kActPayAllWild) {
        pay_color = kColorWild;
        color_cards = 0;
        wilds = L;
      } else {
        const int off = action - kActPayColorWildBase;
        pay_color = off / 6;
        wilds = off % 6;
        color_cards = L - wilds;
      }
    } else {
      // Single-step claim: extract the public cards spent (delta in actor's hand).
      for (int c = 0; c < kNumColors; ++c) {
        const int delta = db.hand_counts[at(actor)][at(c)] - da.hand_counts[at(actor)][at(c)];
        if (delta > 0) {
          pay_color = c;
          color_cards = delta;
        }
      }
      wilds = db.hand_counts[at(actor)][kColorWild] - da.hand_counts[at(actor)][kColorWild];
      if (color_cards + wilds != L) {
        throw std::logic_error("tickettoride extract_events: spent cards != route length");
      }
    }

    AnyMap p;
    p["actor"] = std::any(actor);
    p["route"] = std::any(claimed_route);
    p["pay_color"] = std::any(pay_color);
    p["color_cards"] = std::any(color_cards);
    p["wilds"] = std::any(wilds);
    events.push_back({"route_claimed", std::move(p)});
    return events;
  }

  return events;
}

void TicketToRideBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  mem_ = TtrBeliefMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (perspective < 0 || perspective >= kNumPlayers) return;
  auto* s = dynamic_cast<TicketToRideState*>(&state);
  if (!s) return;

  const auto it_h = payload.find("own_hand");
  if (it_h != payload.end() && it_h->second.type() == typeid(std::vector<int>)) {
    const auto& hc = std::any_cast<const std::vector<int>&>(it_h->second);
    if (static_cast<int>(hc.size()) == kNumCardTypes) {
      for (int c = 0; c < kNumCardTypes; ++c) {
        s->data.hand_counts[at(perspective)][at(c)] = static_cast<std::int8_t>(hc[at(c)]);
      }
    }
  }
  const auto it_o = payload.find("own_offered");
  if (it_o != payload.end() && it_o->second.type() == typeid(std::vector<int>)) {
    const auto& ot = std::any_cast<const std::vector<int>&>(it_o->second);
    if (ot.size() == 3) {
      for (int i = 0; i < 3; ++i) {
        s->data.offered_tickets[at(perspective)][at(i)] = static_cast<std::int8_t>(ot[at(i)]);
      }
    }
  }
  const auto it_b = payload.find("own_buried");
  if (it_b != payload.end() && it_b->second.type() == typeid(std::vector<int>)) {
    const auto& ba = std::any_cast<const std::vector<int>&>(it_b->second);
    if (static_cast<int>(ba.size()) == kNumTickets) {
      for (int t = 0; t < kNumTickets; ++t) {
        s->data.buried_above[at(perspective)][at(t)] = static_cast<std::int8_t>(ba[at(t)]);
      }
    }
  }
}

AnyMap TicketToRideBeliefTracker::pack_init_payload(const IGameState& gt_state,
                                                    int perspective) const {
  AnyMap out;
  if (perspective < 0 || perspective >= kNumPlayers) return out;
  const auto& s = checked_cast<TicketToRideState>(gt_state);
  std::vector<int> own_hand(kNumCardTypes, 0);
  for (int c = 0; c < kNumCardTypes; ++c) {
    own_hand[at(c)] = static_cast<int>(s.data.hand_counts[at(perspective)][at(c)]);
  }
  std::vector<int> own_offered(3, -1);
  for (int i = 0; i < 3; ++i) {
    own_offered[at(i)] = static_cast<int>(s.data.offered_tickets[at(perspective)][at(i)]);
  }
  std::vector<int> own_buried(kNumTickets, -1);
  for (int t = 0; t < kNumTickets; ++t) {
    own_buried[at(t)] = static_cast<int>(s.data.buried_above[at(perspective)][at(t)]);
  }
  out["own_hand"] = std::any(std::move(own_hand));
  out["own_offered"] = std::any(std::move(own_offered));
  out["own_buried"] = std::any(std::move(own_buried));
  return out;
}

void TicketToRideBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                                     const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  auto push_hist = [&](const TtrEventRecord& rec) {
    mem_.history.push_back(rec);
    if (static_cast<int>(mem_.history.size()) > kBeliefHistLen) {
      mem_.history.erase(mem_.history.begin());
    }
  };

  for (const auto& [kind, payload] : events) {
    if (kind == "faceup_draw") {
      const int p = get_int(payload, "actor");
      const int c = get_int(payload, "color");
      const auto it_pm = payload.find("passed_mask");
      const int pm = (it_pm != payload.end()) ? std::any_cast<int>(it_pm->second) : 0;
      if (p < 0 || p >= kNumPlayers || c < 0 || c >= kNumCardTypes) {
        throw std::logic_error("tickettoride tracker: invalid faceup_draw payload");
      }
      mem_.min_known_hand[at(p)][at(c)] += 1;
      if (mem_.faceup_taken[at(p)][at(c)] < 100) mem_.faceup_taken[at(p)][at(c)] += 1;
      mem_.faceup_passed[at(p)][at(c)] = 0;
      for (int k = 0; k < kNumCardTypes; ++k) {
        if ((pm & (1 << k)) && mem_.faceup_passed[at(p)][at(k)] < 30) {
          mem_.faceup_passed[at(p)][at(k)] += 1;
        }
      }
      if (mem_.hoard_draws[at(p)] < 100) mem_.hoard_draws[at(p)] += 1;
      push_hist({static_cast<std::int8_t>(p), 1, static_cast<std::int8_t>(c), -1, 1,
                 static_cast<std::int16_t>(pm)});
    } else if (kind == "blind_draw") {
      const int p = get_int(payload, "actor");
      const auto it_pm = payload.find("passed_mask");
      const int pm = (it_pm != payload.end()) ? std::any_cast<int>(it_pm->second) : 0;
      if (p < 0 || p >= kNumPlayers) {
        throw std::logic_error("tickettoride tracker: invalid blind_draw payload");
      }
      if (mem_.blind_draws[at(p)] < 120) mem_.blind_draws[at(p)] += 1;
      for (int k = 0; k < kNumCardTypes; ++k) {
        if ((pm & (1 << k)) && mem_.faceup_passed[at(p)][at(k)] < 30) {
          mem_.faceup_passed[at(p)][at(k)] += 1;
        }
      }
      if (mem_.hoard_draws[at(p)] < 100) mem_.hoard_draws[at(p)] += 1;
      push_hist({static_cast<std::int8_t>(p), 2, -1, -1, 1, static_cast<std::int16_t>(pm)});
    } else if (kind == "route_claimed") {
      const int p = get_int(payload, "actor");
      const int r = get_int(payload, "route");
      const int pay_c = get_int(payload, "pay_color");
      const int cc = get_int(payload, "color_cards");
      const int w = get_int(payload, "wilds");
      if (p < 0 || p >= kNumPlayers || r < 0 || r >= kNumRoutes) {
        throw std::logic_error("tickettoride tracker: invalid route_claimed payload");
      }
      if (cc > 0 && pay_c >= 0 && pay_c < kNumColors) {
        mem_.min_known_hand[at(p)][at(pay_c)] = static_cast<std::int8_t>(
            std::max(0, static_cast<int>(mem_.min_known_hand[at(p)][at(pay_c)]) - cc));
        mem_.color_played[at(p)][at(pay_c)] = static_cast<std::int8_t>(
            std::min(100, static_cast<int>(mem_.color_played[at(p)][at(pay_c)]) + cc));
        mem_.faceup_passed[at(p)][at(pay_c)] = 0;
      }
      if (w > 0) {
        mem_.min_known_hand[at(p)][kColorWild] = static_cast<std::int8_t>(
            std::max(0, static_cast<int>(mem_.min_known_hand[at(p)][kColorWild]) - w));
        mem_.color_played[at(p)][kColorWild] = static_cast<std::int8_t>(
            std::min(100, static_cast<int>(mem_.color_played[at(p)][kColorWild]) + w));
        mem_.faceup_passed[at(p)][kColorWild] = 0;
      }
      if (mem_.first_route[at(p)] < 0) {
        mem_.first_route[at(p)] = static_cast<std::int8_t>(r);
      }
      if (mem_.ticket_draws[at(p)] > 0) {
        mem_.post_ticket_route[at(p)][at(r)] = 1;
      }
      mem_.hoard_draws[at(p)] = 0;
      push_hist({static_cast<std::int8_t>(p), 3, static_cast<std::int8_t>(pay_c),
                 static_cast<std::int8_t>(r), static_cast<std::int8_t>(cc + w), 0});
    } else if (kind == "tickets_drawn") {
      const int p = get_int(payload, "actor");
      const int cnt = get_int(payload, "count");
      if (p < 0 || p >= kNumPlayers) {
        throw std::logic_error("tickettoride tracker: invalid tickets_drawn payload");
      }
      if (mem_.ticket_draws[at(p)] < 50) mem_.ticket_draws[at(p)] += 1;
      const auto it_tl = payload.find("trains_left");
      if (it_tl != payload.end()) {
        mem_.last_ticket_draw_trains[at(p)] =
            static_cast<std::int8_t>(std::any_cast<int>(it_tl->second));
      }
      push_hist({static_cast<std::int8_t>(p), 4, -1, -1, static_cast<std::int8_t>(cnt), 0});
    } else if (kind == "tickets_kept") {
      const int p = get_int(payload, "actor");
      const int is_init = get_int(payload, "init");
      const int dealt = get_int(payload, "dealt");
      const int kept = get_int(payload, "kept");
      const auto it_tl = payload.find("trains_left");
      const int tl = (it_tl != payload.end()) ? std::any_cast<int>(it_tl->second) : kInitialTrains;
      if (p < 0 || p >= kNumPlayers) {
        throw std::logic_error("tickettoride tracker: invalid tickets_kept payload");
      }
      const int rej = std::max(0, dealt - kept);
      if (is_init) {
        mem_.init_tickets_kept[at(p)] = static_cast<std::int8_t>(kept);
      } else {
        mem_.mid_tickets_kept[at(p)] =
            static_cast<std::int8_t>(std::min(30, static_cast<int>(mem_.mid_tickets_kept[at(p)]) + kept));
        mem_.mid_tickets_rejected[at(p)] = static_cast<std::int8_t>(
            std::min(30, static_cast<int>(mem_.mid_tickets_rejected[at(p)]) + rej));
      }
      mem_.last_tickets_kept[at(p)] = static_cast<std::int8_t>(kept);
      push_hist({static_cast<std::int8_t>(p), 5, static_cast<std::int8_t>(kept), -1,
                 static_cast<std::int8_t>(dealt), static_cast<std::int16_t>(tl)});
    }
  }
}

void TicketToRideBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                                 const IBeliefFeatureExtractor* extractor,
                                                 const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumTickets || layout.segments != 1) {
    throw std::logic_error("tickettoride tracker: belief sequence layout mismatch");
  }
  const auto& s = checked_cast<TicketToRideState>(root_state);
  const auto& d = s.data;
  if (d.terminal) return;

  const int opp = 1 - root_player;
  const int opp_held = d.ticket_count[at(opp)];
  if (opp_held <= 0) return;

  const auto unavail = compute_unavailable_for_opp(d, root_player);
  belief_sequence::Problem problem;
  problem.pool.assign(kNumTickets, 0);
  int eligible_cnt = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    problem.pool[at(t)] = unavail[at(t)] ? 0 : 1;
    eligible_cnt += problem.pool[at(t)];
  }
  if (eligible_cnt < opp_held) {
    throw std::logic_error("tickettoride tracker: eligible ticket pool smaller than opp ticket_count");
  }
  problem.sizes = {opp_held};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("tickettoride tracker: belief feature extraction size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x5454525553413250ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void TicketToRideBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                                 std::mt19937_64& rng) const {
  auto* s = dynamic_cast<TicketToRideState*>(&state);
  if (!s || observer < 0 || observer >= kNumPlayers) return;
  auto& d = s->data;
  if (d.terminal) return;

  const int opp = 1 - observer;
  const StateHash64 obs_hash_before = s->state_hash_for_perspective(observer);

  // ---- 1. Resample unseen destination tickets FIRST (so train cards can condition on them!) ----
  const auto unavail = compute_unavailable_for_opp(d, observer);
  std::vector<int> ticket_pool;
  ticket_pool.reserve(kNumTickets);
  int my_buried_cnt = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    if (d.buried_above[at(observer)][at(t)] >= 0) ++my_buried_cnt;
    if (!unavail[at(t)]) ticket_pool.push_back(t);
  }

  const int opp_held = d.ticket_count[at(opp)];
  const int opp_off = opp_offered_count_public(d, opp);
  const int expected_eligible =
      opp_held + opp_off + (static_cast<int>(d.ticket_deck_size) - my_buried_cnt);
  if (static_cast<int>(ticket_pool.size()) != expected_eligible) {
    throw std::logic_error("tickettoride randomize_unseen: eligible ticket pool " +
                           std::to_string(ticket_pool.size()) + " != expected " +
                           std::to_string(expected_eligible));
  }

  d.player_tickets[at(opp)].fill(0);
  d.offered_tickets[at(opp)].fill(-1);
  d.ticket_deck.fill(-1);
  d.buried_above[at(opp)].fill(-1);

  const bool use_learned = samples_observer_ == observer && samples_ && !samples_->empty() &&
                           obs_hash_before == samples_state_;

  std::array<bool, kNumTickets> assigned_opp{};
  std::vector<int> rest_tickets;
  rest_tickets.reserve(ticket_pool.size());

  if (use_learned && opp_held > 0) {
    const auto& chosen =
        (*samples_)[std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng)];
    const auto& opp_t = chosen[0];
    if (static_cast<int>(opp_t.size()) != opp_held) {
      throw std::logic_error("tickettoride randomize_unseen: belief sample ticket count mismatch");
    }
    for (int tid : opp_t) {
      if (tid < 0 || tid >= kNumTickets || unavail[at(tid)] || assigned_opp[at(tid)]) {
        throw std::logic_error("tickettoride randomize_unseen: invalid sampled ticket id");
      }
      d.player_tickets[at(opp)][at(tid)] = 1;
      assigned_opp[at(tid)] = true;
    }
    for (int tid : ticket_pool) {
      if (!assigned_opp[at(tid)]) rest_tickets.push_back(tid);
    }
    std::shuffle(rest_tickets.begin(), rest_tickets.end(), rng);
  } else {
    std::shuffle(ticket_pool.begin(), ticket_pool.end(), rng);
    for (int i = 0; i < opp_held; ++i) {
      d.player_tickets[at(opp)][at(ticket_pool[at(i)])] = 1;
    }
    for (int i = opp_held; i < static_cast<int>(ticket_pool.size()); ++i) {
      rest_tickets.push_back(ticket_pool[at(i)]);
    }
  }

  int cursor = 0;
  for (int i = 0; i < opp_off; ++i) {
    d.offered_tickets[at(opp)][at(i)] = static_cast<std::int8_t>(rest_tickets[at(cursor++)]);
  }
  if (opp_off > 1) {
    std::sort(d.offered_tickets[at(opp)].begin(), d.offered_tickets[at(opp)].begin() + opp_off);
  }

  // Place observer's known FIFO-buried tickets at their exact depth in d.ticket_deck!
  for (int t = 0; t < kNumTickets; ++t) {
    const int above = d.buried_above[at(observer)][at(t)];
    if (above < 0) continue;
    const int pos = (static_cast<int>(d.ticket_deck_size) - 1) - above;
    if (pos < 0 || pos >= d.ticket_deck_size || d.ticket_deck[at(pos)] != -1) {
      throw std::logic_error("tickettoride randomize_unseen: invalid buried_above slot");
    }
    d.ticket_deck[at(pos)] = static_cast<std::int8_t>(t);
  }
  for (int i = 0; i < d.ticket_deck_size; ++i) {
    if (d.ticket_deck[at(i)] == -1) {
      d.ticket_deck[at(i)] = static_cast<std::int8_t>(rest_tickets[at(cursor++)]);
    }
  }

  // ---- 2. Resample unseen train car cards (belief-coupled with sampled opp tickets & hoarding) ----
  std::array<int, kNumCardTypes> unseen_train{};
  int unseen_train_total = 0;
  int known_opp_sum = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int my_c = d.hand_counts[at(observer)][at(c)];
    if (my_c < 0) {
      throw std::logic_error("tickettoride randomize_unseen: observer own hand contains placeholder");
    }
    const int rem = kTotalCardsPerType[at(c)] - d.face_up_counts[at(c)] -
                    d.discard_counts[at(c)] - my_c;
    const int known = mem_.min_known_hand[at(opp)][at(c)];
    if (rem < known || known < 0) {
      throw std::logic_error("tickettoride randomize_unseen: train card pool conservation violated");
    }
    unseen_train[at(c)] = rem - known;
    unseen_train_total += rem;
    known_opp_sum += known;
  }

  const int opp_hand_sz = d.hand_count[at(opp)];
  const int expected_train_unseen = opp_hand_sz + static_cast<int>(d.train_deck_size);
  if (unseen_train_total != expected_train_unseen) {
    throw std::logic_error("tickettoride randomize_unseen: unseen train cards " +
                           std::to_string(unseen_train_total) + " != expected " +
                           std::to_string(expected_train_unseen));
  }
  if (known_opp_sum > opp_hand_sz) {
    throw std::logic_error("tickettoride randomize_unseen: min_known_hand exceeds opp hand_count");
  }

  for (int c = 0; c < kNumCardTypes; ++c) {
    d.hand_counts[at(opp)][at(c)] = mem_.min_known_hand[at(opp)][at(c)];
  }
  const int rem_opp_cards = opp_hand_sz - known_opp_sum;
  const int pool_sz = unseen_train_total - known_opp_sum;
  std::vector<std::int8_t> train_pool;
  train_pool.reserve(static_cast<std::size_t>(pool_sz));
  for (int c = 0; c < kNumCardTypes; ++c) {
    for (int k = 0; k < unseen_train[at(c)]; ++k) {
      train_pool.push_back(static_cast<std::int8_t>(c));
    }
  }

  if (rem_opp_cards > 0 && d.train_deck_size > 0) {
    // Compute bounded posterior card-retention weights conditioned on sampled opp tickets,
    // hoarding streak, and passed-up face-up colors (eliminates "rainbow hand" blindness).
    std::array<double, kNumColors> col_demand{};
    for (int t = 0; t < kNumTickets; ++t) {
      if (d.player_tickets[at(opp)][at(t)] != 1) continue;
      const auto& td = kTickets[at(t)];
      const auto dist_a = shortest_dists_from(d, opp, td.city_a);
      const int opt = dist_a[at(td.city_b)];
      if (opt <= 0 || opt >= 999) continue;
      const auto dist_b = shortest_dists_from(d, opp, td.city_b);
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        if (rd.color >= kNumColors) continue;
        const int best_with = std::min(dist_a[at(rd.city_a)] + rd.length + dist_b[at(rd.city_b)],
                                       dist_a[at(rd.city_b)] + rd.length + dist_b[at(rd.city_a)]);
        if (best_with <= opt) {
          const double w_twin = (rd.twin_route >= 0 && is_route_open(d, rd.twin_route)) ? 0.5 : 1.0;
          col_demand[at(rd.color)] += w_twin * static_cast<double>(rd.length);
        }
      }
    }
    const int hoard = std::min(10, static_cast<int>(mem_.hoard_draws[at(opp)]));
    const double hoard_scale = 1.0 + 0.06 * static_cast<double>(hoard);
    std::array<double, kNumCardTypes> w_type{};
    for (int c = 0; c < kNumColors; ++c) {
      const double pass_pen =
          1.0 / (1.0 + 0.20 * static_cast<double>(std::min(6, static_cast<int>(mem_.faceup_passed[at(opp)][at(c)]))));
      const double dem_boost = 1.0 + std::min(1.20, 0.08 * hoard_scale * col_demand[at(c)]);
      w_type[at(c)] = std::max(0.35, std::min(2.50, pass_pen * dem_boost));
    }
    const double wild_pass_pen =
        1.0 / (1.0 + 0.15 * static_cast<double>(std::min(6, static_cast<int>(mem_.faceup_passed[at(opp)][kColorWild]))));
    const int wild_hoard = std::min(10, std::max(hoard, opp_hand_sz - 5));
    w_type[kColorWild] =
        std::max(0.45, std::min(2.20, wild_pass_pen * (1.0 + 0.05 * static_cast<double>(std::max(0, wild_hoard)))));

    std::uniform_real_distribution<double> udist(1e-12, 1.0);
    std::vector<std::pair<double, std::int8_t>> keyed;
    keyed.reserve(train_pool.size());
    for (std::int8_t c : train_pool) {
      const double key = -std::log(udist(rng)) / w_type[at(c)];
      keyed.push_back({key, c});
    }
    std::nth_element(keyed.begin(), keyed.begin() + rem_opp_cards, keyed.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int i = 0; i < rem_opp_cards; ++i) {
      d.hand_counts[at(opp)][at(keyed[at(i)].second)] += 1;
    }
    std::vector<std::int8_t> deck_rem;
    deck_rem.reserve(static_cast<std::size_t>(d.train_deck_size));
    for (int i = rem_opp_cards; i < static_cast<int>(keyed.size()); ++i) {
      deck_rem.push_back(keyed[at(i)].second);
    }
    std::shuffle(deck_rem.begin(), deck_rem.end(), rng);
    d.train_deck.fill(-1);
    for (int i = 0; i < d.train_deck_size; ++i) {
      d.train_deck[at(i)] = deck_rem[at(i)];
    }
  } else {
    std::shuffle(train_pool.begin(), train_pool.end(), rng);
    for (int i = 0; i < rem_opp_cards; ++i) {
      d.hand_counts[at(opp)][at(train_pool[at(i)])] += 1;
    }
    d.train_deck.fill(-1);
    for (int i = 0; i < d.train_deck_size; ++i) {
      d.train_deck[at(i)] = train_pool[at(rem_opp_cards + i)];
    }
  }
}

AnyMap TicketToRideBeliefTracker::serialize() const {
  AnyMap m;
  std::vector<std::vector<int>> known(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> taken(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> passed(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  std::vector<std::vector<int>> played(kNumPlayers, std::vector<int>(kNumCardTypes, 0));
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumCardTypes; ++c) {
      known[at(p)][at(c)] = static_cast<int>(mem_.min_known_hand[at(p)][at(c)]);
      taken[at(p)][at(c)] = static_cast<int>(mem_.faceup_taken[at(p)][at(c)]);
      passed[at(p)][at(c)] = static_cast<int>(mem_.faceup_passed[at(p)][at(c)]);
      played[at(p)][at(c)] = static_cast<int>(mem_.color_played[at(p)][at(c)]);
    }
  }
  m["min_known_hand"] = std::any(std::move(known));
  m["faceup_taken"] = std::any(std::move(taken));
  m["faceup_passed"] = std::any(std::move(passed));
  m["color_played"] = std::any(std::move(played));
  m["blind_draws"] = std::any(std::vector<int>{mem_.blind_draws[0], mem_.blind_draws[1]});
  m["ticket_draws"] = std::any(std::vector<int>{mem_.ticket_draws[0], mem_.ticket_draws[1]});
  m["hoard_draws"] = std::any(std::vector<int>{mem_.hoard_draws[0], mem_.hoard_draws[1]});
  m["init_tickets_kept"] =
      std::any(std::vector<int>{mem_.init_tickets_kept[0], mem_.init_tickets_kept[1]});
  m["mid_tickets_kept"] =
      std::any(std::vector<int>{mem_.mid_tickets_kept[0], mem_.mid_tickets_kept[1]});
  m["mid_tickets_rejected"] =
      std::any(std::vector<int>{mem_.mid_tickets_rejected[0], mem_.mid_tickets_rejected[1]});
  m["last_tickets_kept"] =
      std::any(std::vector<int>{mem_.last_tickets_kept[0], mem_.last_tickets_kept[1]});
  m["first_route"] = std::any(std::vector<int>{mem_.first_route[0], mem_.first_route[1]});
  m["last_ticket_draw_trains"] =
      std::any(std::vector<int>{mem_.last_ticket_draw_trains[0], mem_.last_ticket_draw_trains[1]});
  return m;
}

void TicketToRideBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                                 int perspective_player,
                                                 const IBeliefTracker* tracker,
                                                 std::vector<float>* out) const {
  const auto& st = checked_cast<TicketToRideState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* tr = dynamic_cast<const TicketToRideBeliefTracker*>(tracker);
  const auto& topo = map_topology();

  out->assign(static_cast<std::size_t>(kBeliefFeatureDim), 0.0f);
  int idx = 0;

  // 1. Opponent route ownership (90)
  for (int r = 0; r < kNumRoutes; ++r) {
    (*out)[at(idx++)] = (d.route_owner[at(r)] == opp) ? 1.0f : 0.0f;
  }
  // 2. My route ownership (90)
  for (int r = 0; r < kNumRoutes; ++r) {
    (*out)[at(idx++)] = (d.route_owner[at(r)] == me) ? 1.0f : 0.0f;
  }
  // 3. Opponent routes claimed AFTER mid-game ticket draw (pivot corridor signal) (90)
  for (int r = 0; r < kNumRoutes; ++r) {
    const bool post = tr && (tr->memory().post_ticket_route[at(opp)][at(r)] != 0);
    (*out)[at(idx++)] = post ? 1.0f : 0.0f;
  }

  // 4. Opponent city touches, degrees & loose ends (36 * 3 = 108)
  std::array<int, kNumCities> opp_deg{};
  for (int r = 0; r < kNumRoutes; ++r) {
    if (d.route_owner[at(r)] == opp) {
      opp_deg[at(kRoutes[at(r)].city_a)] += 1;
      opp_deg[at(kRoutes[at(r)].city_b)] += 1;
    }
  }
  int opp_loose_end_cnt = 0;
  for (int c = 0; c < kNumCities; ++c) {
    const bool loose = (opp_deg[at(c)] == 1);
    if (loose) ++opp_loose_end_cnt;
    (*out)[at(idx++)] = (opp_deg[at(c)] > 0) ? 1.0f : 0.0f;
    (*out)[at(idx++)] = clampf(static_cast<float>(opp_deg[at(c)]) / 4.0f, 0.0f, 1.0f);
    (*out)[at(idx++)] = loose ? 1.0f : 0.0f;
  }

  const auto opp_comps = player_components(d, opp);
  std::array<bool, kNumCities> seen_comp{};
  int opp_num_components = 0;
  for (int c = 0; c < kNumCities; ++c) {
    if (opp_deg[at(c)] > 0 && !seen_comp[at(opp_comps[at(c)])]) {
      seen_comp[at(opp_comps[at(c)])] = true;
      ++opp_num_components;
    }
  }

  // Exact card-counting hypergeometric expected opponent hand counts (no double-counting!).
  std::array<int, kNumCardTypes> unknown_c{};
  int total_unknown = 0;
  int known_opp_sum = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int my_c = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(c)]));
    const int unseen =
        std::max(0, kTotalCardsPerType[at(c)] - my_c - d.face_up_counts[at(c)] - d.discard_counts[at(c)]);
    const int known = tr ? static_cast<int>(tr->memory().min_known_hand[at(opp)][at(c)]) : 0;
    unknown_c[at(c)] = std::max(0, unseen - known);
    total_unknown += unknown_c[at(c)];
    known_opp_sum += known;
  }
  const int opp_unknown_hand = std::max(0, static_cast<int>(d.hand_count[at(opp)]) - known_opp_sum);
  const float opp_unknown_share =
      (total_unknown > 0) ? clampf(static_cast<float>(opp_unknown_hand) / static_cast<float>(total_unknown), 0.0f, 1.0f)
                          : 0.0f;
  std::array<float, kNumCardTypes> expected_opp_cards{};
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int known = tr ? static_cast<int>(tr->memory().min_known_hand[at(opp)][at(c)]) : 0;
    expected_opp_cards[at(c)] =
        static_cast<float>(known) + opp_unknown_share * static_cast<float>(unknown_c[at(c)]);
  }

  int opp_first_city_a = -1, opp_first_city_b = -1;
  if (tr) {
    const auto& mem = tr->memory();
    if (mem.first_route[at(opp)] >= 0 && mem.first_route[at(opp)] < kNumRoutes) {
      opp_first_city_a = kRoutes[at(mem.first_route[at(opp)])].city_a;
      opp_first_city_b = kRoutes[at(mem.first_route[at(opp)])].city_b;
    }
  }

  // Precompute all-pairs opponent shortest distances across the 36 cities once (allocation-free).
  std::array<std::array<int, kNumCities>, kNumCities> opp_dists{};
  for (int c = 0; c < kNumCities; ++c) {
    opp_dists[at(c)] = shortest_dists_from(d, opp, c);
  }

  // 5. Per-ticket deduction signals wrt opponent's public network & card tells (30 * 8 = 240)
  const auto unavail = compute_unavailable_for_opp(d, me);
  for (int t = 0; t < kNumTickets; ++t) {
    const auto& td = kTickets[at(t)];
    const int rem = opp_dists[at(td.city_a)][at(td.city_b)];
    const bool done = (rem == 0);
    const bool blocked_or_over = (rem >= 999 || rem > d.trains_left[at(opp)]);
    const int touches = (opp_deg[at(td.city_a)] > 0 ? 1 : 0) + (opp_deg[at(td.city_b)] > 0 ? 1 : 0);
    const int loose_touches =
        (opp_deg[at(td.city_a)] == 1 ? 1 : 0) + (opp_deg[at(td.city_b)] == 1 ? 1 : 0);
    const int base_d = std::max(1, topo.base_dist[at(td.city_a)][at(td.city_b)]);
    const float progress =
        (rem >= 999) ? 0.0f
                     : clampf(1.0f - static_cast<float>(rem) / static_cast<float>(base_d), 0.0f, 1.0f);
    const float first_match =
        (opp_first_city_a >= 0 &&
         (td.city_a == opp_first_city_a || td.city_a == opp_first_city_b ||
          td.city_b == opp_first_city_a || td.city_b == opp_first_city_b))
            ? 1.0f
            : 0.0f;

    // Alignment between open colored routes on ALL shortest paths of ticket t and opp's known/expected cards.
    float color_affinity = 0.0f;
    if (rem > 0 && rem < 999) {
      float match_num = 0.0f;
      float match_den = 0.0f;
      for (int r = 0; r < kNumRoutes; ++r) {
        if (!is_route_open(d, r)) continue;
        const auto& rd = kRoutes[at(r)];
        if (rd.color >= kNumColors) continue;
        const int best_with =
            std::min(opp_dists[at(td.city_a)][at(rd.city_a)] + rd.length + opp_dists[at(td.city_b)][at(rd.city_b)],
                     opp_dists[at(td.city_a)][at(rd.city_b)] + rd.length + opp_dists[at(td.city_b)][at(rd.city_a)]);
        if (best_with <= rem) {
          match_num += std::min(static_cast<float>(rd.length), expected_opp_cards[at(rd.color)]);
          match_den += static_cast<float>(rd.length);
        }
      }
      if (match_den > 1e-6f) {
        color_affinity = clampf(match_num / match_den, 0.0f, 1.0f);
      }
    }

    (*out)[at(idx++)] = done ? 1.0f : 0.0f;
    (*out)[at(idx++)] = (rem >= 999) ? 1.0f : clampf(static_cast<float>(rem) / 25.0f, 0.0f, 1.0f);
    (*out)[at(idx++)] = blocked_or_over ? 1.0f : 0.0f;
    (*out)[at(idx++)] = static_cast<float>(touches) * 0.5f;
    (*out)[at(idx++)] = static_cast<float>(loose_touches) * 0.5f;
    (*out)[at(idx++)] = static_cast<float>(td.points) / 22.0f;
    (*out)[at(idx++)] = unavail[at(t)] ? 1.0f : 0.0f;
    (*out)[at(idx++)] = clampf(0.70f * progress + 0.15f * first_match + 0.15f * color_affinity, 0.0f, 1.2f);
  }

  // 6. Opponent color reading: expected cards, passed-up face-up tells & loose-end route colors (9 * 3 = 27)
  // Note: slot 8's loose-end length tracks GRAY loose-end routes cleanly (never conflated with wild!).
  std::array<int, kNumColors + 1> opp_loose_color_len{};
  for (int r = 0; r < kNumRoutes; ++r) {
    if (!is_route_open(d, r)) continue;
    const auto& rd = kRoutes[at(r)];
    if (opp_deg[at(rd.city_a)] == 1 || opp_deg[at(rd.city_b)] == 1) {
      const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
      opp_loose_color_len[at(cidx)] += rd.length;
    }
  }
  for (int c = 0; c < kNumCardTypes; ++c) {
    const float passed = tr ? static_cast<float>(tr->memory().faceup_passed[at(opp)][at(c)]) : 0.0f;
    const float loose_norm =
        (c < kNumColors) ? (static_cast<float>(opp_loose_color_len[at(c)]) / 12.0f)
                         : (static_cast<float>(opp_loose_color_len[kNumColors]) / 18.0f);
    (*out)[at(idx++)] = clampf(expected_opp_cards[at(c)] / 6.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = clampf(passed / 6.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = clampf(loose_norm, 0.0f, 1.5f);
  }

  // 7. Public progress, tempo & ticket-keep behavioral tells (27)
  (*out)[at(idx++)] = static_cast<float>(d.trains_left[at(opp)]) / static_cast<float>(kInitialTrains);
  (*out)[at(idx++)] = static_cast<float>(d.trains_left[at(me)]) / static_cast<float>(kInitialTrains);
  (*out)[at(idx++)] = clampf(static_cast<float>(d.route_vp[at(opp)]) / 120.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = clampf(static_cast<float>(d.route_vp[at(me)]) / 120.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = clampf(static_cast<float>(d.ticket_count[at(opp)]) / 10.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = clampf(static_cast<float>(d.ticket_count[at(me)]) / 10.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = clampf(static_cast<float>(d.hand_count[at(opp)]) / 25.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = clampf(static_cast<float>(d.hand_count[at(me)]) / 25.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = static_cast<float>(d.ticket_deck_size) / static_cast<float>(kNumTickets);
  (*out)[at(idx++)] = static_cast<float>(d.train_deck_size) / static_cast<float>(kTrainDeckSize);
  (*out)[at(idx++)] = (d.first_player == opp) ? 1.0f : 0.0f;
  (*out)[at(idx++)] = (d.first_player == me) ? 1.0f : 0.0f;
  (*out)[at(idx++)] = (d.final_turns_left > 0) ? 1.0f : 0.0f;
  (*out)[at(idx++)] = clampf(static_cast<float>(d.ply) / 160.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = static_cast<float>(compute_longest_path(d, opp)) / 45.0f;
  (*out)[at(idx++)] = static_cast<float>(compute_longest_path(d, me)) / 45.0f;
  (*out)[at(idx++)] = clampf(static_cast<float>(opp_num_components) / 5.0f, 0.0f, 1.5f);
  (*out)[at(idx++)] = clampf(static_cast<float>(opp_loose_end_cnt) / 8.0f, 0.0f, 1.5f);
  if (tr) {
    const auto& mem = tr->memory();
    (*out)[at(idx++)] = clampf(static_cast<float>(mem.ticket_draws[at(opp)]) / 5.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = clampf(static_cast<float>(mem.ticket_draws[at(me)]) / 5.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = clampf(static_cast<float>(mem.blind_draws[at(opp)]) / 30.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = clampf(static_cast<float>(mem.hoard_draws[at(opp)]) / 12.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = (mem.init_tickets_kept[at(opp)] == 3) ? 1.0f : 0.0f;
    (*out)[at(idx++)] = clampf(static_cast<float>(mem.mid_tickets_kept[at(opp)]) / 6.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] =
        clampf(static_cast<float>(mem.mid_tickets_rejected[at(opp)]) / 6.0f, 0.0f, 1.5f);
    (*out)[at(idx++)] = clampf(static_cast<float>(mem.last_tickets_kept[at(opp)]) / 3.0f, 0.0f, 1.0f);
    (*out)[at(idx++)] = (mem.last_ticket_draw_trains[at(opp)] >= 0)
                            ? static_cast<float>(mem.last_ticket_draw_trains[at(opp)]) /
                                  static_cast<float>(kInitialTrains)
                            : 0.0f;
  } else {
    idx += 9;
  }

  // 8. Reversed chronological opponent action history chain (12 steps * 8 floats = 96)
  // Follows history-chain-encoding.md: most-recent-first, fixed-length zero-padded.
  int emitted = 0;
  if (tr) {
    const auto& hist = tr->memory().history;
    for (int i = static_cast<int>(hist.size()) - 1; i >= 0 && emitted < kBeliefOppChainLen; --i) {
      const auto& ev = hist[at(i)];
      if (ev.actor != opp || ev.kind == 4) continue;
      const int base = idx + emitted * 8;
      (*out)[at(base + 0)] = (ev.kind == 1) ? 1.0f : 0.0f;  // faceup_draw
      (*out)[at(base + 1)] = (ev.kind == 2) ? 1.0f : 0.0f;  // blind_draw
      (*out)[at(base + 2)] = (ev.kind == 3) ? 1.0f : 0.0f;  // route_claimed
      (*out)[at(base + 3)] = (ev.kind == 5) ? 1.0f : 0.0f;  // tickets_kept
      if (ev.kind == 1 || ev.kind == 2) {
        (*out)[at(base + 4)] =
            (ev.kind == 1 && ev.color >= 0) ? static_cast<float>(ev.color + 1) / 9.0f : 0.0f;
        (*out)[at(base + 7)] = static_cast<float>(popcount9(ev.mask)) / 5.0f;
      } else if (ev.kind == 3 && ev.route >= 0 && ev.route < kNumRoutes) {
        const auto& rd = kRoutes[at(ev.route)];
        (*out)[at(base + 4)] = (ev.color >= 0) ? static_cast<float>(ev.color + 1) / 9.0f : 0.0f;
        (*out)[at(base + 5)] = 0.5f * (kCities[at(rd.city_a)].x + kCities[at(rd.city_b)].x);
        (*out)[at(base + 6)] = 0.5f * (kCities[at(rd.city_a)].y + kCities[at(rd.city_b)].y);
        (*out)[at(base + 7)] = static_cast<float>(rd.length) / 6.0f;
      } else if (ev.kind == 5) {
        (*out)[at(base + 4)] = clampf(static_cast<float>(ev.color) / 3.0f, 0.0f, 1.0f);  // kept
        (*out)[at(base + 7)] = clampf(static_cast<float>(ev.mask) / 45.0f, 0.0f, 1.0f);  // trains_left
      }
      ++emitted;
    }
  }
  idx += kBeliefOppChainLen * 8;

  if (idx != kBeliefFeatureDim) {
    throw std::logic_error("tickettoride belief extractor: feature dim mismatch");
  }
}

void TicketToRideBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                               std::vector<std::vector<int>>* out_hand_counts,
                                               std::vector<int>* out_remaining,
                                               std::vector<int>* out_alive) const {
  const auto& d = checked_cast<TicketToRideState>(truth_state).data;
  const int opp = 1 - observer;
  const auto unavail = compute_unavailable_for_opp(d, observer);

  out_hand_counts->assign(1, std::vector<int>(kNumTickets, 0));
  out_remaining->assign(kNumTickets, 0);
  out_alive->assign(1, 0);

  if (d.terminal || d.ticket_count[at(opp)] <= 0) return;

  int held = 0;
  for (int t = 0; t < kNumTickets; ++t) {
    const int in_pool = unavail[at(t)] ? 0 : 1;
    (*out_remaining)[at(t)] = in_pool;
    if (d.player_tickets[at(opp)][at(t)] == 1) {
      if (!in_pool) {
        throw std::logic_error("tickettoride belief label: opp holds ticket marked unavailable");
      }
      (*out_hand_counts)[0][at(t)] = 1;
      ++held;
    }
  }
  (*out_alive)[0] = (held > 0) ? 1 : 0;
}

}  // namespace board_ai::tickettoride
