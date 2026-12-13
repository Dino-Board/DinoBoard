#include "arknova_belief.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../engine/core/belief_sequence.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/core/viz_runtime.h"
#include "arknova_actions.h"
#include "arknova_internal.h"

namespace board_ai::arknova {

namespace {

bool valid_card(int v) { return v >= 0 && v < num_cards(); }
bool valid_draft_card(int v) { return v >= 0 && v < kDraftCards; }
bool is_endgame(int c) { return card(static_cast<CardIdx>(c)).type == CardType::kEndgame; }

int opponent_of(int p) { return 1 - p; }

// Visibility of hidden card slots to the observer: from viz (tracker, truth or world states) or
// from the slot value (masked states, where hidden slots hold kHiddenCard).
class SlotView {
 public:
  SlotView(const ArknovaState& st, int observer, bool by_viz) : st_(st), observer_(observer), by_viz_(by_viz) {}
  bool visible(viz::FieldId fid, const std::vector<int>& idx, int value) const {
    if (!by_viz_) return value != kHiddenCard;
    const viz::VizTensor& v = viz::viz_get_by_id(st_, fid);
    return v.data[viz::flat_offset_data_only(v.shape, idx) + static_cast<std::size_t>(observer_)] != 0;
  }

 private:
  const ArknovaState& st_;
  int observer_;
  bool by_viz_;
};

}  // namespace

// Cards whose location the observer knows: public zones and visible hidden-field slots, and the
// BGA promos when they are not in the game.
std::vector<std::uint8_t> known_cards(const ArknovaState& st, int observer, bool by_viz) {
  const SlotView view(st, observer, by_viz);
  const State& s = st.core;
  std::vector<std::uint8_t> known(static_cast<std::size_t>(num_cards()), 0);
  auto mark = [&](int c) {
    if (valid_card(c)) known[static_cast<std::size_t>(c)] = 1;
  };
  for (int c = 0; c < num_cards(); ++c) {
    if (!mw::card_in_game(s, static_cast<CardIdx>(c))) mark(c);
  }
  for (CardIdx c : s.discard) mark(c);
  for (CardIdx c : s.display) mark(c);
  for (int i = 0; i < s.n_base_projects; ++i) mark(s.base_projects[i]);
  for (CardIdx c : s.base_project_deck) mark(c);
  for (int i = 0; i < s.n_projects; ++i) mark(s.projects[i]);
  for (const Player& pl : s.players) {
    for (int i = 0; i < pl.n_zoo_cards; ++i) mark(pl.zoo_cards[i]);
    for (int c = 0; c < num_cards(); ++c) {
      if (pl.known_tucked[c]) mark(static_cast<CardIdx>(c));
    }
  }
  for (int i = 0; i < s.stack_n; ++i) {
    const Frame& f = s.stack[i];
    if (f.kind != FrameKind::ab_hunter && f.kind != FrameKind::ab_scuba) continue;
    for (int j = 0; j < f.d[fd::cards_n]; ++j) mark(f.d[fd::cards_list + j]);
  }
  for (int p = 0; p < kPlayers; ++p) {
    for (int c = 0; c < num_cards(); ++c) {
      if (st.hand[p][c] == 1 && view.visible(kFieldHand, {p, c}, st.hand[p][c])) mark(c);
    }
    for (int i = 0; i < kMaxFinalCards; ++i) {
      if (view.visible(kFieldFinalCards, {p, i}, st.final_cards[p][i])) mark(st.final_cards[p][i]);
    }
    for (int i = 0; i < kMaxTucked; ++i) {
      if (view.visible(kFieldTucked, {p, i}, st.tucked[p][i])) mark(st.tucked[p][i]);
    }
    for (int i = 0; i < kMapPackSlots; ++i) {
      if (view.visible(kFieldStored, {p, i}, st.stored[p][i])) mark(st.stored[p][i]);
    }
    for (int k = 0; k < kPrivateFrames; ++k) {
      for (int j = 0; j < kPrivateCards; ++j) {
        if (view.visible(kFieldPrivateCards, {p, k, j}, st.private_cards[p][k][j])) mark(st.private_cards[p][k][j]);
      }
    }
    for (int i = 0; i < kFinalKnown; ++i) {
      if (view.visible(kFieldFinalKnown, {p, i}, st.final_known[p][i])) mark(st.final_known[p][i]);
    }
  }
  return known;
}

HiddenHand hidden_hand(const ArknovaState& st, int observer) {
  const State& s = st.core;
  const SlotView view(st, observer, true);
  const std::vector<std::uint8_t> known = known_cards(st, observer, true);
  const int q = opponent_of(observer);
  // Hand cards the mover already named in the (public) prefix are in its hand.
  std::vector<std::uint8_t> named(static_cast<std::size_t>(num_cards()), 0);
  if (st.current_player() == q) {
    for (ActionId a : st.prefix) {
      for (int base : {atom::kHand, atom::kHandDiscard}) {
        if (a >= base && a < base + num_cards()) named[static_cast<std::size_t>(a - base)] = 1;
      }
    }
  }
  const Player& opp = s.players[q];
  HiddenHand h;
  // Cards seen in the hand before a face-down tuck: each is in the hand or among the tucked cards.
  for (int c = 0; c < num_cards(); ++c) {
    if (opp.maybe_tucked[c] && !named[static_cast<std::size_t>(c)]) h.maybe.push_back(c);
  }
  for (int c = 0; c < num_cards(); ++c) {
    if (!known[static_cast<std::size_t>(c)] && !named[static_cast<std::size_t>(c)] && !opp.maybe_tucked[c]) {
      (is_endgame(c) ? h.endgame : h.regular).push_back(c);
    }
  }
  h.hidden = opp.hand_size;
  for (int c = 0; c < num_cards(); ++c) {
    if (view.visible(kFieldHand, {q, c}, 0)) {
      if (st.hand[q][c] == 1) --h.hidden;
    } else if (named[static_cast<std::size_t>(c)]) {
      if (known[static_cast<std::size_t>(c)]) throw std::logic_error("arknova tracker: a named hand card is elsewhere");
      h.named.push_back(c);
      --h.hidden;
    }
  }
  int known_tuck_n = 0;
  for (int c = 0; c < num_cards(); ++c) {
    if (opp.known_tucked[c]) ++known_tuck_n;
  }
  const int unknown_tucked = opp.n_tucked - known_tuck_n;
  if (unknown_tucked < 0) throw std::logic_error("arknova tracker: more known-tucked cards than tucked cards");
  if (h.hidden < 0) throw std::logic_error("arknova tracker: more visible hand cards than the hand size");
  if (static_cast<int>(h.maybe.size()) > h.hidden + unknown_tucked + opp.n_stored) {
    throw std::logic_error("arknova tracker: more maybe-tucked cards than hidden hand, tucked, and stored cards");
  }
  return h;
}

namespace {

class Pool {
 public:
  Pool(const char* name, std::vector<int> cards) : name_(name), cards_(std::move(cards)) {}
  std::size_t size() const { return cards_.size(); }
  int draw(std::mt19937_64& rng) {
    if (cards_.empty()) throw std::logic_error(std::string("arknova tracker: ") + name_ + " pool exhausted");
    std::size_t i = std::uniform_int_distribution<std::size_t>(0, cards_.size() - 1)(rng);
    return take(i);
  }
  void put_back(int c) { cards_.push_back(c); }
  void remove(int c) {
    auto it = std::find(cards_.begin(), cards_.end(), c);
    if (it == cards_.end()) {
      throw std::logic_error(std::string("arknova tracker: card ") + std::to_string(c) + " is not in the " + name_ +
                             " pool");
    }
    take(static_cast<std::size_t>(it - cards_.begin()));
  }
  std::vector<CardIdx> rest(std::size_t expected, std::mt19937_64& rng) {
    if (cards_.size() != expected) {
      throw std::logic_error(std::string("arknova tracker: ") + name_ + " pool has " + std::to_string(cards_.size()) +
                             " cards for " + std::to_string(expected) + " deck slots");
    }
    std::vector<CardIdx> out(cards_.begin(), cards_.end());
    std::shuffle(out.begin(), out.end(), rng);
    cards_.clear();
    return out;
  }

 private:
  int take(std::size_t i) {
    int c = cards_[i];
    cards_[i] = cards_.back();
    cards_.pop_back();
    return c;
  }
  const char* name_;
  std::vector<int> cards_;
};

// The maybe-tucked cards placed uniformly over the free hand, unknown tucked, and stored places.
struct MaybeSplit {
  std::vector<int> hand;
  std::vector<int> tucked;
  std::vector<int> stored;
};
MaybeSplit split_maybe(std::vector<int> maybe, int hidden, int tucked, int stored, std::mt19937_64& rng) {
  std::shuffle(maybe.begin(), maybe.end(), rng);
  MaybeSplit out;
  for (int c : maybe) {
    const int total = hidden + tucked + stored;
    if (total <= 0) throw std::logic_error("arknova tracker: no free places for maybe-tucked card");
    const int pick = std::uniform_int_distribution<int>(0, total - 1)(rng);
    if (pick < hidden) {
      out.hand.push_back(c);
      --hidden;
    } else if (pick < hidden + tucked) {
      out.tucked.push_back(c);
      --tucked;
    } else {
      out.stored.push_back(c);
      --stored;
    }
  }
  return out;
}

std::vector<int> flat_owner_slots(const ArknovaState& st, int p) {
  std::vector<int> out;
  out.insert(out.end(), st.hand[p], st.hand[p] + kCardSlots);
  out.insert(out.end(), st.final_cards[p], st.final_cards[p] + kMaxFinalCards);
  out.insert(out.end(), st.tucked[p], st.tucked[p] + kMaxTucked);
  out.insert(out.end(), &st.private_cards[p][0][0], &st.private_cards[p][0][0] + kPrivateFrames * kPrivateCards);
  out.insert(out.end(), st.final_known[p], st.final_known[p] + kFinalKnown);
  out.insert(out.end(), st.stored[p], st.stored[p] + kMapPackSlots);
  out.insert(out.end(), st.draft_pool[p], st.draft_pool[p] + kDraftSlots);
  out.insert(out.end(), st.draft_kept[p], st.draft_kept[p] + kDraftSlots);
  out.insert(out.end(), st.draft_seen[p], st.draft_seen[p] + kDraftSeenSlots);
  return out;
}

std::vector<int> flat_public_memory(const ArknovaBeliefTracker::PublicMemory& m) {
  std::vector<int> out;
  out.reserve(kPlayers * (1 + 3 + 5 + kNumIcons + 1 + 6));
  for (int p = 0; p < kPlayers; ++p) {
    out.push_back(m.active_discards[p]);
    out.insert(out.end(), m.discard_type[p].begin(), m.discard_type[p].end());
    out.insert(out.end(), m.discard_animal_size[p].begin(), m.discard_animal_size[p].end());
    out.insert(out.end(), m.discard_icons[p].begin(), m.discard_icons[p].end());
    out.push_back(m.discard_cost_sum[p]);
    out.push_back(m.fresh_blind_draws[p]);
    out.push_back(m.total_blind_draws[p]);
    out.push_back(m.display_takes[p]);
    out.push_back(m.animal_turns[p]);
    out.push_back(m.sponsor_turns[p]);
    out.push_back(m.assoc_turns[p]);
  }
  return out;
}

void unflat_public_memory(const std::vector<int>& v, ArknovaBeliefTracker::PublicMemory& m) {
  constexpr std::size_t kExpected = kPlayers * (1 + 3 + 5 + kNumIcons + 1 + 6);
  if (v.size() != kExpected) throw std::invalid_argument("arknova tracker: public_memory has the wrong size");
  std::size_t at = 0;
  for (int p = 0; p < kPlayers; ++p) {
    m.active_discards[p] = v[at++];
    for (int i = 0; i < 3; ++i) m.discard_type[p][i] = v[at++];
    for (int i = 0; i < 5; ++i) m.discard_animal_size[p][i] = v[at++];
    for (int i = 0; i < kNumIcons; ++i) m.discard_icons[p][i] = v[at++];
    m.discard_cost_sum[p] = v[at++];
    m.fresh_blind_draws[p] = v[at++];
    m.total_blind_draws[p] = v[at++];
    m.display_takes[p] = v[at++];
    m.animal_turns[p] = v[at++];
    m.sponsor_turns[p] = v[at++];
    m.assoc_turns[p] = v[at++];
  }
}

}  // namespace

// ---- tracker ----------------------------------------------------------------------------------

AnyMap ArknovaBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  const auto& st = checked_cast<ArknovaState>(gt_state);
  AnyMap out;
  out["own_slots"] = std::any(flat_owner_slots(st, perspective));
  out["public_memory"] = std::any(flat_public_memory(mem_));
  return out;
}

void ArknovaBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  mem_ = PublicMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (auto mit = payload.find("public_memory"); mit != payload.end()) {
    unflat_public_memory(viz::detail::any_to_int_vec(mit->second, "arknova public_memory"), mem_);
  }
  auto it = payload.find("own_slots");
  if (it == payload.end()) return;
  auto& st = checked_cast<ArknovaState>(state);
  std::vector<int> v = viz::detail::any_to_int_vec(it->second, "arknova own_slots");
  std::vector<int> layout = flat_owner_slots(st, perspective);
  if (v.size() != layout.size()) throw std::invalid_argument("arknova tracker: own_slots has the wrong size");
  auto put = [&](std::int16_t* first, int n, std::size_t& at) {
    for (int i = 0; i < n; ++i) first[i] = static_cast<std::int16_t>(v[at++]);
  };
  std::size_t at = 0;
  int p = perspective;
  put(st.hand[p], kCardSlots, at);
  put(st.final_cards[p], kMaxFinalCards, at);
  put(st.tucked[p], kMaxTucked, at);
  put(&st.private_cards[p][0][0], kPrivateFrames * kPrivateCards, at);
  put(st.final_known[p], kFinalKnown, at);
  put(st.stored[p], kMapPackSlots, at);
  put(st.draft_pool[p], kDraftSlots, at);
  put(st.draft_kept[p], kDraftSlots, at);
  put(st.draft_seen[p], kDraftSeenSlots, at);
  if (p == st.current_player() && !st.prefix.empty() && st.prefix[0] == atom::kHiddenHandCard &&
      valid_draft_card(st.draft_seen[p][4])) {
    st.prefix[0] = atom::kDraftCard + st.draft_seen[p][4];
  }
  st.mark_core_stale();
}

void ArknovaBeliefTracker::observe_public_event(int actor, ActionId action, const std::vector<PublicEvent>&) {
  if (actor < 0 || actor >= kPlayers) return;
  if (action >= atom::kHandDiscard && action < atom::kHandDiscard + num_cards()) {
    const CardIdx c = static_cast<CardIdx>(action - atom::kHandDiscard);
    const CardDef& cd = card(c);
    ++mem_.active_discards[actor];
    if (cd.type == CardType::kAnimal) {
      ++mem_.discard_type[actor][0];
      if (cd.size >= 1 && cd.size <= 5) ++mem_.discard_animal_size[actor][cd.size - 1];
    } else if (cd.type == CardType::kSponsor) {
      ++mem_.discard_type[actor][1];
    } else if (cd.type == CardType::kProject) {
      ++mem_.discard_type[actor][2];
    }
    const auto& ic = card_icons(c);
    for (int k = 0; k < kNumIcons; ++k) mem_.discard_icons[actor][k] += ic[k];
    mem_.discard_cost_sum[actor] += std::max<int>(0, cd.cost);
  } else if (action == atom::kDeck) {
    ++mem_.fresh_blind_draws[actor];
    ++mem_.total_blind_draws[actor];
  } else if ((action >= atom::kDisplayTake && action < atom::kDisplayTake + kDisplaySize) ||
             (action >= atom::kDisplaySnap && action < atom::kDisplaySnap + kDisplaySize)) {
    ++mem_.display_takes[actor];
  } else if (action >= atom::kAct && action < atom::kAct + kNumActions * atom::kMaxX) {
    const int act = (action - atom::kAct) / atom::kMaxX;
    if (act == kAnimals) {
      ++mem_.animal_turns[actor];
      mem_.fresh_blind_draws[actor] = 0;
    } else if (act == kSponsors) {
      ++mem_.sponsor_turns[actor];
      mem_.fresh_blind_draws[actor] = 0;
    } else if (act == kAssociation) {
      ++mem_.assoc_turns[actor];
    }
  }
}

AnyMap ArknovaBeliefTracker::serialize() const {
  AnyMap out;
  out["public_memory"] = std::any(flat_public_memory(mem_));
  return out;
}

void ArknovaBeliefTracker::randomize_unseen(IGameState& state, int observer, std::mt19937_64& rng) const {
  auto& st = checked_cast<ArknovaState>(state);
  // The belief net's hands belong to the position prepare_for_root drew them for (the observer's
  // hash covers the step count too). Any other position is sampled uniformly, e.g. a later
  // heuristic decision of the same seat, for which the cached hands are stale.
  const bool learned = samples_observer_ == observer && samples_ && !samples_->empty() &&
                       st.state_hash_for_perspective(observer) == samples_state_;
  constexpr int kMaxTries = 1000;
  for (int t = 0; t < kMaxTries; ++t) {
    const HandSample* sample = nullptr;
    if (learned) sample = &(*samples_)[std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng)];
    sample_world(st, observer, sample, rng);
    if (st.current_player() == observer || prefix_consistent(st)) return;
  }
  throw std::runtime_error("arknova tracker: no sampled world fits the mover's chosen atoms");
}

void ArknovaBeliefTracker::sample_world(ArknovaState& st, int observer, const HandSample* sample,
                                        std::mt19937_64& rng) const {
  const State& s = st.core;
  SlotView view(st, observer, true);
  const int q = opponent_of(observer);
  const Player& opp = s.players[q];
  HiddenHand h = hidden_hand(st, observer);
  Pool regular("regular", std::move(h.regular)), endgame("endgame", std::move(h.endgame));

  for (int c = 0; c < kCardSlots; ++c) {
    if (!(c < num_cards() && view.visible(kFieldHand, {q, c}, 0))) st.hand[q][c] = 0;
  }
  for (int c : h.named) st.hand[q][c] = 1;
  std::vector<int> known_tucked_cards;
  for (int c = 0; c < num_cards(); ++c) {
    if (opp.known_tucked[c]) known_tucked_cards.push_back(c);
  }
  int hidden_in_hand = h.hidden;
  int tucked_left = opp.n_tucked - static_cast<int>(known_tucked_cards.size());
  int stored_left = opp.n_stored;
  MaybeSplit split;
  if (sample) {
    split.hand = sample->maybe_in_hand;
    std::vector<int> rest_maybe;
    for (int c : h.maybe) {
      if (std::find(split.hand.begin(), split.hand.end(), c) == split.hand.end()) rest_maybe.push_back(c);
    }
    if (split.hand.size() + rest_maybe.size() != h.maybe.size()) {
      throw std::logic_error("arknova tracker: a sampled hand places a card that is not maybe-tucked");
    }
    MaybeSplit rest = split_maybe(std::move(rest_maybe), 0, tucked_left, stored_left, rng);
    split.tucked = std::move(rest.tucked);
    split.stored = std::move(rest.stored);
  } else {
    split = split_maybe(h.maybe, hidden_in_hand, tucked_left, stored_left, rng);
  }
  for (int c : split.hand) st.hand[q][c] = 1;
  hidden_in_hand -= static_cast<int>(split.hand.size());
  tucked_left -= static_cast<int>(split.tucked.size());
  stored_left -= static_cast<int>(split.stored.size());
  if (hidden_in_hand < 0 || tucked_left < 0 || stored_left < 0) {
    throw std::logic_error("arknova tracker: maybe-tucked cards overfill");
  }
  if (sample) {
    if (static_cast<int>(sample->drawn.size()) != hidden_in_hand) {
      throw std::logic_error("arknova tracker: a sampled hand has the wrong size");
    }
    for (int c : sample->drawn) {
      regular.remove(c);
      st.hand[q][c] = 1;
    }
  } else {
    for (int i = 0; i < hidden_in_hand; ++i) st.hand[q][regular.draw(rng)] = 1;
  }
  std::vector<int> tucked_cards = std::move(known_tucked_cards);
  tucked_cards.insert(tucked_cards.end(), split.tucked.begin(), split.tucked.end());
  for (int i = 0; i < tucked_left; ++i) tucked_cards.push_back(regular.draw(rng));
  std::shuffle(tucked_cards.begin(), tucked_cards.end(), rng);
  for (int i = 0; i < kMaxTucked; ++i) {
    st.tucked[q][i] = static_cast<std::int16_t>(i < opp.n_tucked ? tucked_cards[static_cast<std::size_t>(i)] : kEmptySlot);
  }
  std::vector<int> stored_cards = std::move(split.stored);
  for (int i = 0; i < stored_left; ++i) stored_cards.push_back(regular.draw(rng));
  std::shuffle(stored_cards.begin(), stored_cards.end(), rng);
  for (int i = 0; i < kMapPackSlots; ++i) {
    st.stored[q][i] = static_cast<std::int16_t>(i < opp.n_stored ? stored_cards[static_cast<std::size_t>(i)] : kEmptySlot);
  }
  bool opp_discard_final_pending = false;
  for (int i = 0; i < s.stack_n; ++i) {
    if (s.stack[i].kind == FrameKind::discard_final && s.stack[i].player == q) opp_discard_final_pending = true;
  }
  int final_start = 0;
  if (s.final_card_discarded && !opp_discard_final_pending && opp.n_final >= 1 && endgame.size() >= 2) {
    const int c1 = endgame.draw(rng);
    const int c2 = endgame.draw(rng);
    State scratch = s;
    const int y1 = has_endgame(static_cast<CardIdx>(c1)) ? endgame_yield(scratch, static_cast<CardIdx>(c1), q).second : 0;
    const int y2 = has_endgame(static_cast<CardIdx>(c2)) ? endgame_yield(scratch, static_cast<CardIdx>(c2), q).second : 0;
    const bool pick1 = y1 > y2 || (y1 == y2 && std::uniform_int_distribution<int>(0, 1)(rng) == 0);
    st.final_cards[q][0] = static_cast<std::int16_t>(pick1 ? c1 : c2);
    endgame.put_back(pick1 ? c2 : c1);
    final_start = 1;
  }
  for (int i = final_start; i < kMaxFinalCards; ++i) {
    st.final_cards[q][i] = static_cast<std::int16_t>(i < opp.n_final ? endgame.draw(rng) : kEmptySlot);
  }
  std::fill(&st.private_cards[q][0][0], &st.private_cards[q][0][0] + kPrivateFrames * kPrivateCards, kEmptySlot);
  std::vector<int> frames = private_frames_of(s, q);
  for (std::size_t k = 0; k < frames.size(); ++k) {
    const Frame& f = s.stack[frames[k]];
    int n_off, list_off;
    private_list_offsets(f.kind, &n_off, &list_off);
    Pool& pool = f.kind == FrameKind::ab_resist ? endgame : regular;
    for (int j = 0; j < f.d[n_off]; ++j) st.private_cards[q][k][j] = static_cast<std::int16_t>(pool.draw(rng));
  }
  std::fill(st.final_known[q], st.final_known[q] + kFinalKnown, kEmptySlot);
  std::fill(st.draft_pool[q], st.draft_pool[q] + kDraftSlots, kEmptySlot);
  std::fill(st.draft_kept[q], st.draft_kept[q] + kDraftSlots, kEmptySlot);
  std::fill(st.draft_seen[q], st.draft_seen[q] + kDraftSeenSlots, kEmptySlot);

  if (s.marine_worlds && (opp.n_draft_pool > 0 || opp.n_draft_kept > 0)) {
    std::array<bool, kDraftCards> seen_draft{};
    auto mark_draft = [&](int c) {
      if (valid_draft_card(c)) seen_draft[static_cast<std::size_t>(c)] = true;
    };
    for (int i = 0; i < kDraftSlots; ++i) {
      mark_draft(st.draft_pool[observer][i]);
      mark_draft(st.draft_kept[observer][i]);
    }
    for (int i = 0; i < 4; ++i) mark_draft(st.draft_seen[observer][i]);
    std::vector<int> unseen_vec;
    for (int c = 0; c < kDraftCards; ++c) {
      if (!seen_draft[static_cast<std::size_t>(c)]) unseen_vec.push_back(c);
    }
    Pool draft_unseen("draft", unseen_vec);
    const int pass0 = st.draft_seen[observer][0];
    const int pass1 = st.draft_seen[observer][1];
    const bool has_passed = valid_draft_card(pass0) && valid_draft_card(pass1);
    bool phase0_on_stack = false;
    for (int i = 0; i < s.stack_n; ++i) {
      if (s.stack[i].kind == FrameKind::setup_draft && s.stack[i].d[0] == 0) phase0_on_stack = true;
    }

    if (opp.n_draft_pool == 3 && opp.n_draft_kept == 0) {
      for (int i = 0; i < 3; ++i) st.draft_pool[q][i] = static_cast<std::int16_t>(draft_unseen.draw(rng));
    } else if (opp.n_draft_pool == 2 && opp.n_draft_kept == 1 && (phase0_on_stack || !has_passed)) {
      st.draft_kept[q][0] = static_cast<std::int16_t>(draft_unseen.draw(rng));
      st.draft_pool[q][0] = static_cast<std::int16_t>(draft_unseen.draw(rng));
      st.draft_pool[q][1] = static_cast<std::int16_t>(draft_unseen.draw(rng));
    } else if (opp.n_draft_pool == 2 && opp.n_draft_kept == 1) {
      st.draft_kept[q][0] = static_cast<std::int16_t>(draft_unseen.draw(rng));
      st.draft_pool[q][0] = static_cast<std::int16_t>(pass0);
      st.draft_pool[q][1] = static_cast<std::int16_t>(pass1);
    } else if (opp.n_draft_pool == 1 && opp.n_draft_kept == 2) {
      st.draft_kept[q][0] = static_cast<std::int16_t>(draft_unseen.draw(rng));
      int a = has_passed ? pass0 : draft_unseen.draw(rng);
      int b = has_passed ? pass1 : draft_unseen.draw(rng);
      if (std::uniform_int_distribution<int>(0, 1)(rng)) std::swap(a, b);
      st.draft_kept[q][1] = static_cast<std::int16_t>(a);
      st.draft_pool[q][0] = static_cast<std::int16_t>(b);
    } else if (opp.n_draft_pool == 0 && opp.n_draft_kept >= 1) {
      int c0 = draft_unseen.draw(rng);
      int c1 = has_passed ? pass0 : draft_unseen.draw(rng);
      int c2 = has_passed ? pass1 : draft_unseen.draw(rng);
      if (std::uniform_int_distribution<int>(0, 1)(rng)) std::swap(c1, c2);
      if ((c0 / 4) == (c1 / 4) && (c1 / 4) == (c2 / 4)) {
        std::vector<int> alt;
        for (int c : unseen_vec) {
          if (c != c0 && (c / 4) != (c0 / 4)) alt.push_back(c);
        }
        if (!alt.empty()) {
          c2 = alt[std::uniform_int_distribution<std::size_t>(0, alt.size() - 1)(rng)];
        }
      }
      if (opp.n_draft_kept == 3) {
        st.draft_kept[q][0] = static_cast<std::int16_t>(c0);
        st.draft_kept[q][1] = static_cast<std::int16_t>(c1);
        st.draft_kept[q][2] = static_cast<std::int16_t>(c2);
        if (st.current_player() == q && !st.prefix.empty() &&
            (st.prefix[0] == atom::kHiddenHandCard ||
             (st.prefix[0] >= atom::kDraftCard && st.prefix[0] < atom::kDraftCard + kDraftCards))) {
          const int trio[3] = {c0, c1, c2};
          std::vector<int> valid_first;
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              if (trio[i] < trio[j] && (trio[i] / 4) != (trio[j] / 4)) {
                valid_first.push_back(trio[i]);
                break;
              }
            }
          }
          const int picked = valid_first.empty()
                                 ? c0
                                 : valid_first[std::uniform_int_distribution<std::size_t>(0, valid_first.size() - 1)(rng)];
          st.draft_seen[q][4] = static_cast<std::int16_t>(picked);
          st.prefix[0] = atom::kDraftCard + picked;
        }
      } else {
        const int trio[3] = {c0, c1, c2};
        std::vector<std::pair<int, int>> pairs;
        for (int i = 0; i < 3; ++i) {
          for (int j = i + 1; j < 3; ++j) {
            int x = trio[i], y = trio[j];
            if ((x / 4) != (y / 4)) {
              if (x > y) std::swap(x, y);
              pairs.emplace_back(x, y);
            }
          }
        }
        if (opp.n_draft_kept == 2 && !pairs.empty()) {
          const auto [k0, k1] = pairs[std::uniform_int_distribution<std::size_t>(0, pairs.size() - 1)(rng)];
          st.draft_kept[q][0] = static_cast<std::int16_t>(k0);
          st.draft_kept[q][1] = static_cast<std::int16_t>(k1);
        } else {
          st.draft_kept[q][0] = static_cast<std::int16_t>(c0);
          if (opp.n_draft_kept >= 2) st.draft_kept[q][1] = static_cast<std::int16_t>(c1);
        }
      }
    } else {
      for (int i = 0; i < opp.n_draft_pool && i < kDraftSlots; ++i) {
        st.draft_pool[q][i] = static_cast<std::int16_t>(draft_unseen.draw(rng));
      }
      for (int i = 0; i < opp.n_draft_kept && i < kDraftSlots; ++i) {
        st.draft_kept[q][i] = static_cast<std::int16_t>(draft_unseen.draw(rng));
      }
    }
  }

  st.core.deck = regular.rest(s.deck.size(), rng);
  std::vector<CardIdx> own_returned;
  for (int i = 0; i < kFinalKnown; ++i) {
    if (valid_card(st.final_known[observer][i])) own_returned.push_back(st.final_known[observer][i]);
  }
  if (own_returned.size() > s.final_deck.size()) throw std::logic_error("arknova tracker: final deck too small");
  std::vector<CardIdx> final_deck = endgame.rest(s.final_deck.size() - own_returned.size(), rng);
  final_deck.insert(final_deck.begin(), own_returned.begin(), own_returned.end());
  st.core.final_deck = std::move(final_deck);
  st.mark_core_stale();
}

void ArknovaBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                            const IBeliefFeatureExtractor* extractor,
                                            const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  if (!extractor || !evaluator) return;
  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kBeliefClasses || layout.segments != kPlayers - 1) {
    throw std::logic_error("arknova tracker: the belief extractor's sequence layout is not this game's");
  }
  const auto& st = checked_cast<ArknovaState>(root_state);
  const HiddenHand h = hidden_hand(st, root_player);
  if (h.hidden == 0) return;
  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("arknova tracker: belief features have the wrong size");
  }
  // The same position always draws the same hands; the worlds' own seeds decide which of them
  // each world gets.
  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x61726b6e6f7661ULL);
  // The maybe-tucked cards take their places uniformly, as without the net; the net writes the
  // rest of the hand, one batch of samples per number of cards left to write.
  const Player& opp = st.core.players[opponent_of(root_player)];
  int known_tuck_n = 0;
  for (int c = 0; c < num_cards(); ++c) {
    if (opp.known_tucked[c]) ++known_tuck_n;
  }
  const int unknown_tucked = opp.n_tucked - known_tuck_n;
  auto samples = std::make_shared<std::vector<HandSample>>(static_cast<std::size_t>(kBeliefSamples));
  std::map<int, std::vector<std::size_t>> by_size;
  for (std::size_t i = 0; i < samples->size(); ++i) {
    (*samples)[i].maybe_in_hand = split_maybe(h.maybe, h.hidden, unknown_tucked, opp.n_stored, rng).hand;
    by_size[h.hidden - static_cast<int>((*samples)[i].maybe_in_hand.size())].push_back(i);
  }
  belief_sequence::Problem problem;
  problem.pool.assign(static_cast<std::size_t>(kBeliefClasses), 0);
  for (int c : h.regular) problem.pool[static_cast<std::size_t>(c)] = 1;
  for (const auto& [size, members] : by_size) {
    if (size == 0) continue;
    problem.sizes = {size};
    auto hands = belief_sequence::sample(layout, problem, features, *evaluator, static_cast<int>(members.size()), rng);
    for (std::size_t j = 0; j < members.size(); ++j) (*samples)[members[j]].drawn = std::move(hands[j][0]);
  }
  samples_ = std::move(samples);
  samples_observer_ = root_player;
  samples_state_ = hash;
}

// ---- belief net features / labels ---------------------------------------------------------------

void ArknovaBeliefFeatureExtractor::extract(const IGameState& masked_state, int perspective_player,
                                            const IBeliefTracker* tracker, std::vector<float>* out) const {
  const auto& st = checked_cast<ArknovaState>(masked_state);
  const State& s = st.core;
  int me = perspective_player, q = opponent_of(me);
  const Player& opp = s.players[q];
  const Player& mine = s.players[me];
  out->assign(static_cast<std::size_t>(kFeatureDim), 0.0f);
  float* unseen = out->data();
  float* opp_known = unseen + kBeliefClasses;
  float* opp_maybe = opp_known + kBeliefClasses;
  float* scalars = opp_maybe + kBeliefClasses;

  std::vector<std::uint8_t> known = known_cards(st, me, false);
  for (int c = 0; c < num_cards(); ++c) {
    if (opp.maybe_tucked[c]) {
      opp_maybe[c] = 1.0f;
    } else if (!known[static_cast<std::size_t>(c)] && !is_endgame(c)) {
      unseen[c] = 1.0f;
    }
  }
  int opp_known_n = 0;
  for (int c = 0; c < num_cards(); ++c) {
    if (st.hand[q][c] == 1) {
      opp_known[c] = 1.0f;
      ++opp_known_n;
    }
  }
  if (st.current_player() == q) {
    for (ActionId a : st.prefix) {
      for (int base : {atom::kHand, atom::kHandDiscard}) {
        if (a >= base && a < base + num_cards()) {
          const int c = a - base;
          unseen[c] = 0.0f;
          opp_maybe[c] = 0.0f;
          if (opp_known[c] == 0.0f) {
            opp_known[c] = 1.0f;
            ++opp_known_n;
          }
        }
      }
    }
  }
  int opp_known_tuck_n = 0;
  for (int c = 0; c < num_cards(); ++c) {
    if (opp.known_tucked[c]) ++opp_known_tuck_n;
  }

  // Core counts, tracks & upgrades (21 dims)
  float* x = scalars;
  *x++ = opp.hand_size / 20.0f;
  *x++ = (opp.hand_size - opp_known_n) / 20.0f;
  *x++ = opp.n_tucked / 10.0f;
  *x++ = opp_known_tuck_n / 10.0f;
  *x++ = opp.n_stored / 3.0f;
  *x++ = std::max(0, static_cast<int>(opp.hand_size) - opp.hand_limit()) / 5.0f;
  *x++ = mine.hand_size / 20.0f;
  *x++ = static_cast<float>(s.deck.size()) / 200.0f;
  *x++ = static_cast<float>(s.discard.size()) / 200.0f;
  *x++ = s.break_pos / static_cast<float>(kBreakTrack);
  *x++ = opp.money / 40.0f;
  *x++ = opp.appeal / 60.0f;
  *x++ = opp.conservation / 30.0f;
  *x++ = opp.reputation / 15.0f;
  *x++ = opp.xtokens / 5.0f;
  *x++ = opp.n_zoo_cards / 30.0f;
  for (int a = 0; a < kNumActions; ++a) *x++ = opp.is_upgraded(a) ? 1.0f : 0.0f;

  // 1. Active Conservation Projects (base_projects + projects): 16 plain icons + 4 non-plain categories (20 dims)
  std::array<float, 20> proj_feat{};
  auto add_open_project = [&](CardIdx pc) {
    if (!valid_card(pc)) return;
    const CardDef& pj = card(pc);
    const ProjectTokens* pt = s.tokens_of(pc);
    bool already_opp = false, any_free = false;
    const int n_slots = std::clamp<int>(pj.n_slots, 0, 3);
    for (int k = 0; k < n_slots; ++k) {
      if (pt && pt->slot[k] == q) already_opp = true;
      if (!pt || pt->slot[k] == -1) any_free = true;
    }
    const bool can_add = !already_opp || (pj.proj_category == ProjCategory::kProjRelease && sr::multi_support_release(opp));
    if (!any_free || !can_add) return;
    const int pi_idx = static_cast<int>(pj.proj_icon) - 1;
    if (pi_idx >= 0 && pi_idx < 20) proj_feat[static_cast<std::size_t>(pi_idx)] += 1.0f;
  };
  for (int i = 0; i < s.n_base_projects; ++i) add_open_project(s.base_projects[i]);
  for (int i = 0; i < s.n_projects; ++i) add_open_project(s.projects[i]);
  for (int i = 0; i < 20; ++i) *x++ = std::min(1.0f, proj_feat[static_cast<std::size_t>(i)] / 2.0f);

  // 2. Opponent Action Row strengths & tokens (25 dims)
  for (int a = 0; a < kNumActions; ++a) *x++ = opp.strength(a) / 5.0f;
  for (int a = 0; a < kNumActions; ++a) *x++ = effective_strength(s, q, a) / 5.0f;
  for (int a = 0; a < kNumActions; ++a) *x++ = has_token(s, q, a, TokenKind::kVenom) ? 1.0f : 0.0f;
  for (int a = 0; a < kNumActions; ++a) *x++ = has_token(s, q, a, TokenKind::kConstriction) ? 1.0f : 0.0f;
  for (int a = 0; a < kNumActions; ++a) *x++ = has_token(s, q, a, TokenKind::kMultiplier) ? 1.0f : 0.0f;

  // 3. Opponent Empty Enclosures (11 dims: std sizes 1..5, rock-adj, water-adj, petting/reptile/aviary/aquarium free cap)
  std::array<int, 5> empty_std{};
  bool has_rock_empty = false, has_water_empty = false;
  int pet_free = 0, rep_free = 0, avi_free = 0, aqu_free = 0;
  for (int bi = 0; bi < opp.zoo.n_buildings; ++bi) {
    const Building& b = opp.zoo.buildings[bi];
    if (b.kind == BuildingKind::kEnclosure) {
      if (!b.occupied) {
        const int sz = std::clamp(effective_capacity(opp, b), 1, 5);
        ++empty_std[static_cast<std::size_t>(sz - 1)];
        if (opp.zoo.adjacent_terrain(b.cells, Terrain::kRock) > 0) has_rock_empty = true;
        if (opp.zoo.adjacent_terrain(b.cells, Terrain::kWater) > 0) has_water_empty = true;
      }
    } else if (b.kind == BuildingKind::kPettingZoo) {
      pet_free += std::max(0, effective_capacity(opp, b) - b.used);
    } else if (b.kind == BuildingKind::kReptileHouse) {
      rep_free += std::max(0, effective_capacity(opp, b) - b.used);
    } else if (b.kind == BuildingKind::kAviary) {
      avi_free += std::max(0, effective_capacity(opp, b) - b.used);
    } else if (is_aquarium(b)) {
      aqu_free += std::max(0, effective_capacity(opp, b) - b.used);
    }
  }
  for (int sz = 0; sz < 5; ++sz) *x++ = std::min(1.0f, empty_std[static_cast<std::size_t>(sz)] / 3.0f);
  *x++ = has_rock_empty ? 1.0f : 0.0f;
  *x++ = has_water_empty ? 1.0f : 0.0f;
  *x++ = std::min(1.0f, pet_free / 3.0f);
  *x++ = std::min(1.0f, rep_free / 5.0f);
  *x++ = std::min(1.0f, avi_free / 5.0f);
  *x++ = std::min(1.0f, aqu_free / 5.0f);

  // 4. Opponent Zoo Icons (16), Partner Zoos (5), Universities (9), Types/Sizes/Levels (11) (41 dims)
  const IconCounts opp_ic = icons(opp);
  for (int i = 0; i < kNumIcons; ++i) *x++ = opp_ic[i] / 10.0f;
  for (int c = 0; c < kNumContinents; ++c) *x++ = opp.has_partner_zoo(c) ? 1.0f : 0.0f;
  for (int u = 0; u < kNumUniversities; ++u) *x++ = opp.has_university(static_cast<University>(u)) ? 1.0f : 0.0f;
  int zoo_animals = 0, zoo_sponsors = 0;
  std::array<int, 5> zoo_sizes{};
  std::array<int, 4> zoo_sp_lvl{};
  auto tally_zoo_card = [&](CardIdx zc) {
    if (!valid_card(zc)) return;
    const CardDef& cd = card(zc);
    if (cd.type == CardType::kAnimal) {
      ++zoo_animals;
      if (cd.size >= 1 && cd.size <= 5) ++zoo_sizes[static_cast<std::size_t>(cd.size - 1)];
    } else if (cd.type == CardType::kSponsor) {
      ++zoo_sponsors;
      ++zoo_sp_lvl[static_cast<std::size_t>(std::clamp<int>(cd.level, 3, 6) - 3)];
    }
  };
  for (int i = 0; i < opp.n_zoo_cards; ++i) tally_zoo_card(opp.zoo_cards[i]);
  for (int i = 0; i < opp.n_rescued; ++i) tally_zoo_card(opp.rescued[i]);
  *x++ = std::min(1.0f, zoo_animals / 20.0f);
  *x++ = std::min(1.0f, zoo_sponsors / 15.0f);
  for (int i = 0; i < 5; ++i) *x++ = std::min(1.0f, zoo_sizes[static_cast<std::size_t>(i)] / 8.0f);
  for (int i = 0; i < 4; ++i) *x++ = std::min(1.0f, zoo_sp_lvl[static_cast<std::size_t>(i)] / 6.0f);

  // 5. Display effective icons (16 dims)
  std::array<float, kNumIcons> disp_ic{};
  for (int i = 0; i < kDisplaySize; ++i) {
    if (!valid_card(s.display[i])) continue;
    const IconCounts ci = mw::effective_card_icons(s, s.display[i]);
    for (int k = 0; k < kNumIcons; ++k) disp_ic[static_cast<std::size_t>(k)] += ci[k];
  }
  for (int i = 0; i < kNumIcons; ++i) *x++ = std::min(1.0f, disp_ic[static_cast<std::size_t>(i)] / 4.0f);

  // 6. Marine Worlds & Race context (33 dims)
  for (int g = 0; g < kNumGrayTiles; ++g) *x++ = (opp.gray_tiles >> g & 1) ? 1.0f : 0.0f;
  *x++ = s.final_card_discarded ? 1.0f : 0.0f;
  *x++ = s.marine_worlds ? 1.0f : 0.0f;
  *x++ = opp.projects_supported() / 5.0f;
  *x++ = opp.donations_made / 5.0f;
  *x++ = std::clamp((mine.victory_points() - opp.victory_points()) / 30.0f, -1.0f, 1.0f);
  for (int a = 0; a < kNumActions; ++a) {
    const int var = s.marine_worlds ? std::clamp<int>(opp.action_variant[a], 0, 4) : 0;
    for (int v = 1; v <= 4; ++v) *x++ = (var == v) ? 1.0f : 0.0f;
  }
  *x++ = opp.workers / static_cast<float>(kMaxWorkers);
  *x++ = opp.active_workers() / static_cast<float>(kMaxWorkers);
  int opp_reef = 0;
  for (int i = 0; i < opp.n_zoo_cards; ++i) {
    if (card(opp.zoo_cards[i]).reef != ReefKind::kReefNone) ++opp_reef;
  }
  *x++ = std::min(1.0f, opp_reef / 6.0f);
  *x++ = mine.projects_supported() / 5.0f;

  // 7. Discard pile semantic composition: type[3], animal_size[5], icons[16], sponsor_level[4], proj_cat[5] (33 dims)
  std::array<int, 3> disc_type{};
  std::array<int, 5> disc_sizes{};
  std::array<int, kNumIcons> disc_icons{};
  std::array<int, 4> disc_sp_lvl{};
  std::array<int, 5> disc_proj_cat{};
  for (CardIdx dc : s.discard) {
    if (!valid_card(dc)) continue;
    const CardDef& cd = card(dc);
    if (cd.type == CardType::kAnimal) {
      ++disc_type[0];
      if (cd.size >= 1 && cd.size <= 5) ++disc_sizes[static_cast<std::size_t>(cd.size - 1)];
    } else if (cd.type == CardType::kSponsor) {
      ++disc_type[1];
      ++disc_sp_lvl[static_cast<std::size_t>(std::clamp<int>(cd.level, 3, 6) - 3)];
    } else if (cd.type == CardType::kProject) {
      ++disc_type[2];
      const int pc_idx = static_cast<int>(cd.proj_category) - 1;
      if (pc_idx >= 0 && pc_idx < 5) ++disc_proj_cat[static_cast<std::size_t>(pc_idx)];
    }
    const IconCounts ci = mw::effective_card_icons(s, dc);
    for (int k = 0; k < kNumIcons; ++k) disc_icons[static_cast<std::size_t>(k)] += ci[k];
  }
  *x++ = std::min(1.0f, disc_type[0] / 50.0f);
  *x++ = std::min(1.0f, disc_type[1] / 30.0f);
  *x++ = std::min(1.0f, disc_type[2] / 15.0f);
  for (int i = 0; i < 5; ++i) *x++ = std::min(1.0f, disc_sizes[static_cast<std::size_t>(i)] / 15.0f);
  for (int i = 0; i < kNumIcons; ++i) *x++ = std::min(1.0f, disc_icons[static_cast<std::size_t>(i)] / 20.0f);
  for (int i = 0; i < 4; ++i) *x++ = std::min(1.0f, disc_sp_lvl[static_cast<std::size_t>(i)] / 10.0f);
  for (int i = 0; i < 5; ++i) *x++ = std::min(1.0f, disc_proj_cat[static_cast<std::size_t>(i)] / 6.0f);

  // 8. Tracker public memory: opponent active discards (26 dims) + survivorship scalars (6 dims) = 32 dims
  if (const auto* ark_tracker = dynamic_cast<const ArknovaBeliefTracker*>(tracker)) {
    const auto& mem = ark_tracker->memory();
    const int act_disc = mem.active_discards[q];
    *x++ = std::min(1.0f, act_disc / 15.0f);
    for (int i = 0; i < 3; ++i) *x++ = std::min(1.0f, mem.discard_type[q][i] / 10.0f);
    for (int i = 0; i < 5; ++i) *x++ = std::min(1.0f, mem.discard_animal_size[q][i] / 5.0f);
    for (int i = 0; i < kNumIcons; ++i) *x++ = std::min(1.0f, mem.discard_icons[q][i] / 8.0f);
    *x++ = act_disc > 0 ? std::min(1.0f, (static_cast<float>(mem.discard_cost_sum[q]) / act_disc) / 25.0f) : 0.0f;
    *x++ = std::min(1.0f, mem.fresh_blind_draws[q] / 5.0f);
    *x++ = std::min(1.0f, mem.total_blind_draws[q] / 20.0f);
    *x++ = std::min(1.0f, mem.display_takes[q] / 15.0f);
    *x++ = std::min(1.0f, mem.animal_turns[q] / 15.0f);
    *x++ = std::min(1.0f, mem.sponsor_turns[q] / 15.0f);
    *x++ = std::min(1.0f, mem.assoc_turns[q] / 15.0f);
  } else {
    x += 32;  // already zero-initialized by out->assign(kFeatureDim, 0.0f)
  }
  if (x != out->data() + kFeatureDim) throw std::logic_error("arknova belief features: layout mismatch");
}

void ArknovaBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                          std::vector<std::vector<int>>* out_hand_counts,
                                          std::vector<int>* out_remaining, std::vector<int>* out_alive) const {
  const auto& st = checked_cast<ArknovaState>(truth_state);
  const int q = opponent_of(observer);
  const HiddenHand h = hidden_hand(st, observer);
  out_remaining->assign(static_cast<std::size_t>(kBeliefClasses), 0);
  for (int c : h.regular) (*out_remaining)[static_cast<std::size_t>(c)] = 1;
  out_hand_counts->assign(1, std::vector<int>(static_cast<std::size_t>(kBeliefClasses), 0));
  auto& hand = (*out_hand_counts)[0];
  const SlotView view(st, observer, true);
  const Player& opp = st.core.players[q];
  for (int c = 0; c < num_cards(); ++c) {
    const bool named = std::find(h.named.begin(), h.named.end(), c) != h.named.end();
    if (st.hand[q][c] != 1 || view.visible(kFieldHand, {q, c}, 1) || opp.maybe_tucked[c] || named) continue;
    if (!(*out_remaining)[static_cast<std::size_t>(c)]) {
      throw std::logic_error("arknova belief labels: a hidden hand card is outside the regular pool");
    }
    hand[static_cast<std::size_t>(c)] = 1;
  }
  out_alive->assign(1, 1);
}

}  // namespace board_ai::arknova
