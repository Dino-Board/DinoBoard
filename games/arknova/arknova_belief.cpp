#include "arknova_belief.h"

#include <algorithm>
#include <limits>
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
  const int n_disc = static_cast<int>(s.discard.size());
  for (int i = 0; i < n_disc && i < kCardSlots; ++i) {
    if (view.visible(kFieldDiscard, {i}, st.discard_slots[i])) mark(st.discard_slots[i]);
  }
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
    if (f.kind != FrameKind::ab_hunter) continue;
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
    const bool top_glide = s.stack_n > 0 && s.top().kind == FrameKind::ab_glide;
    for (ActionId a : st.prefix) {
      if (a >= atom::kHand && a < atom::kHand + num_cards()) {
        named[static_cast<std::size_t>(a - atom::kHand)] = 1;
      } else if (top_glide && a >= atom::kHandDiscard && a < atom::kHandDiscard + num_cards()) {
        named[static_cast<std::size_t>(a - atom::kHandDiscard)] = 1;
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

template <typename Mem>
std::vector<int> flat_public_memory(const Mem& m) {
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

int any_to_int(const std::any& a, const std::string& ctx) {
  if (a.type() == typeid(int)) return std::any_cast<int>(a);
  if (a.type() == typeid(std::int64_t)) return static_cast<int>(std::any_cast<std::int64_t>(a));
  throw std::invalid_argument(ctx + ": expected int");
}

template <typename Mem>
void save_public_memory_payload(AnyMap& out, const Mem& m) {
  out["public_memory"] = std::any(flat_public_memory(m));
  out["dark_discards"] = std::any(std::vector<int>(m.dark_discards.begin(), m.dark_discards.end()));
  out["last_dark_hand_before"] =
      std::any(std::vector<int>(m.last_dark_hand_before.begin(), m.last_dark_hand_before.end()));
  out["take_clock"] = std::any(m.take_clock);
  std::vector<int> epoch(static_cast<std::size_t>(kPlayers) * kCardSlots, 0);
  std::vector<int> seq(static_cast<std::size_t>(kPlayers) * kCardSlots, 0);
  for (int p = 0; p < kPlayers; ++p) {
    for (int c = 0; c < kCardSlots; ++c) {
      const std::size_t idx = static_cast<std::size_t>(p * kCardSlots + c);
      epoch[idx] = m.public_take_dark_epoch[p][c];
      seq[idx] = m.public_take_seq[p][c];
    }
  }
  out["public_take_dark_epoch"] = std::any(std::move(epoch));
  out["public_take_seq"] = std::any(std::move(seq));
}

// Restricts segment 0 to unseen endgame cards and segment 1 to unseen regular cards,
// enforcing per-segment cardinality so `belief_sequence::sample` never exhausts a pool.
class SegmentPoolEvaluator final : public IBeliefEvaluator {
 public:
  SegmentPoolEvaluator(const IBeliefEvaluator& inner, const BeliefSequenceLayout& layout,
                       const std::vector<int>& endgame, const std::vector<int>& regular,
                       int n_final, int n_regular)
      : inner_(inner), classes_(layout.classes), pdim_(belief_sequence::prefix_dim(layout)),
        in_endgame_(static_cast<std::size_t>(layout.classes), 0),
        in_regular_(static_cast<std::size_t>(layout.classes), 0),
        n_final_(n_final), n_regular_(n_regular) {
    for (int c : endgame) if (c >= 0 && c < classes_) in_endgame_[static_cast<std::size_t>(c)] = 1;
    for (int c : regular) if (c >= 0 && c < classes_) in_regular_[static_cast<std::size_t>(c)] = 1;
  }
  bool evaluate(const std::vector<float>& features, std::vector<float>* logits) const override {
    return inner_.evaluate(features, logits);
  }
  void evaluate_steps(const std::vector<float>& features, const std::vector<float>& prefixes, int rows,
                      std::vector<float>* logits) const override {
    inner_.evaluate_steps(features, prefixes, rows, logits);
    if (static_cast<int>(logits->size()) != rows * classes_) return;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < rows; ++r) {
      const float* pref = prefixes.data() + static_cast<std::size_t>(r) * pdim_;
      const bool seg0 = pref[2 * classes_] > 0.5f;
      const float* seg_chosen = pref + (seg0 ? 0 : classes_);
      const auto& pool_mask = seg0 ? in_endgame_ : in_regular_;
      int chosen = 0, last = -1;
      for (int c = 0; c < classes_; ++c) {
        if (seg_chosen[c] > 0.5f) { ++chosen; last = c; }
      }
      const int need = (seg0 ? n_final_ : n_regular_) - chosen;
      float* z = logits->data() + static_cast<std::size_t>(r) * classes_;
      int above = 0;
      for (int c = classes_ - 1; c >= 0; --c) {
        const bool in_seg = pool_mask[static_cast<std::size_t>(c)] != 0;
        if (c <= last || !in_seg || above < need - 1) z[c] = kNegInf;
        if (in_seg) ++above;
      }
    }
  }

 private:
  const IBeliefEvaluator& inner_;
  int classes_;
  int pdim_;
  std::vector<std::uint8_t> in_endgame_;
  std::vector<std::uint8_t> in_regular_;
  int n_final_;
  int n_regular_;
};

void load_public_memory_payload(const AnyMap& payload, ArknovaBeliefTracker::PublicMemory& m) {
  if (auto mit = payload.find("public_memory"); mit != payload.end()) {
    unflat_public_memory(viz::detail::any_to_int_vec(mit->second, "arknova public_memory"), m);
  }
  if (auto it = payload.find("dark_discards"); it != payload.end()) {
    const std::vector<int> v = viz::detail::any_to_int_vec(it->second, "arknova dark_discards");
    if (v.size() != kPlayers) throw std::invalid_argument("arknova tracker: dark_discards has the wrong size");
    for (int p = 0; p < kPlayers; ++p) m.dark_discards[p] = v[p];
  }
  if (auto it = payload.find("last_dark_hand_before"); it != payload.end()) {
    const std::vector<int> v = viz::detail::any_to_int_vec(it->second, "arknova last_dark_hand_before");
    if (v.size() != kPlayers) throw std::invalid_argument("arknova tracker: last_dark_hand_before has the wrong size");
    for (int p = 0; p < kPlayers; ++p) m.last_dark_hand_before[p] = v[p];
  }
  if (auto it = payload.find("take_clock"); it != payload.end()) {
    m.take_clock = any_to_int(it->second, "arknova take_clock");
  }
  if (auto it = payload.find("public_take_dark_epoch"); it != payload.end()) {
    const std::vector<int> v = viz::detail::any_to_int_vec(it->second, "arknova public_take_dark_epoch");
    if (v.size() != static_cast<std::size_t>(kPlayers) * kCardSlots) {
      throw std::invalid_argument("arknova tracker: public_take_dark_epoch has the wrong size");
    }
    for (int p = 0; p < kPlayers; ++p) {
      for (int c = 0; c < kCardSlots; ++c) m.public_take_dark_epoch[p][c] = v[static_cast<std::size_t>(p * kCardSlots + c)];
    }
  }
  if (auto it = payload.find("public_take_seq"); it != payload.end()) {
    const std::vector<int> v = viz::detail::any_to_int_vec(it->second, "arknova public_take_seq");
    if (v.size() != static_cast<std::size_t>(kPlayers) * kCardSlots) {
      throw std::invalid_argument("arknova tracker: public_take_seq has the wrong size");
    }
    for (int p = 0; p < kPlayers; ++p) {
      for (int c = 0; c < kCardSlots; ++c) m.public_take_seq[p][c] = v[static_cast<std::size_t>(p * kCardSlots + c)];
    }
  }
}

}  // namespace

// ---- tracker ----------------------------------------------------------------------------------

AnyMap ArknovaBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  const auto& st = checked_cast<ArknovaState>(gt_state);
  AnyMap out;
  out["own_slots"] = std::any(flat_owner_slots(st, perspective));
  std::vector<int> own_discard;
  const State& s = st.core;
  for (std::size_t i = 0; i < s.discard.size(); ++i) {
    const std::uint8_t vis = i < s.discard_vis.size() ? s.discard_vis[i] : kDiscardVisPublic;
    if ((vis & discard_vis_owner(perspective)) != 0 && valid_card(s.discard[i])) {
      own_discard.push_back(s.discard[i]);
    }
  }
  out["own_discard"] = std::any(std::move(own_discard));
  if (perspective == st.current_player() && !st.prefix.empty()) {
    out["own_prefix"] = std::any(std::vector<int>(st.prefix.begin(), st.prefix.end()));
  }
  if (st.external_tracker_memory) {
    save_public_memory_payload(out, *st.external_tracker_memory);
  } else {
    save_public_memory_payload(out, mem_);
  }
  return out;
}

void ArknovaBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  mem_ = PublicMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  load_public_memory_payload(payload, mem_);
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
  if (p == st.current_player()) {
    if (auto pit = payload.find("own_prefix"); pit != payload.end()) {
      const std::vector<int> pv = viz::detail::any_to_int_vec(pit->second, "arknova own_prefix");
      if (pv.size() == st.prefix.size()) {
        for (std::size_t i = 0; i < pv.size(); ++i) st.prefix[i] = pv[i];
      }
    }
  }
  st.mark_core_stale();
}

void ArknovaBeliefTracker::observe_public_event(int actor, ActionId action, const std::vector<PublicEvent>& events) {
  if (actor >= 0 && actor < kPlayers) {
    if (action == atom::kDeck) {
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
  for (const PublicEvent& ev : events) {
    if (ev.first == "public_take") {
      auto ait = ev.second.find("actor");
      auto cit = ev.second.find("card");
      if (ait == ev.second.end() || cit == ev.second.end()) continue;
      const int p = any_to_int(ait->second, "arknova public_take actor");
      const int c = any_to_int(cit->second, "arknova public_take card");
      if (p >= 0 && p < kPlayers && c >= 0 && c < kCardSlots) {
        mem_.public_take_dark_epoch[p][c] = 1 + mem_.dark_discards[p];
        mem_.public_take_seq[p][c] = ++mem_.take_clock;
      }
    } else if (ev.first == "dark_discard") {
      auto ait = ev.second.find("actor");
      auto cit = ev.second.find("count");
      auto hit = ev.second.find("hand_before");
      if (ait == ev.second.end() || cit == ev.second.end() || hit == ev.second.end()) continue;
      const int p = any_to_int(ait->second, "arknova dark_discard actor");
      const int cnt = any_to_int(cit->second, "arknova dark_discard count");
      const int hb = any_to_int(hit->second, "arknova dark_discard hand_before");
      if (p >= 0 && p < kPlayers && cnt > 0) {
        mem_.dark_discards[p] += cnt;
        mem_.active_discards[p] += cnt;
        mem_.last_dark_hand_before[p] = hb;
      }
    } else if (ev.first == "public_discard") {
      auto ait = ev.second.find("actor");
      auto cit = ev.second.find("card");
      if (ait == ev.second.end() || cit == ev.second.end()) continue;
      const int p = any_to_int(ait->second, "arknova public_discard actor");
      const int c = any_to_int(cit->second, "arknova public_discard card");
      if (p >= 0 && p < kPlayers && valid_card(c)) {
        const CardIdx ci = static_cast<CardIdx>(c);
        const CardDef& cd = card(ci);
        ++mem_.active_discards[p];
        if (cd.type == CardType::kAnimal) {
          ++mem_.discard_type[p][0];
          if (cd.size >= 1 && cd.size <= 5) ++mem_.discard_animal_size[p][cd.size - 1];
        } else if (cd.type == CardType::kSponsor) {
          ++mem_.discard_type[p][1];
        } else if (cd.type == CardType::kProject) {
          ++mem_.discard_type[p][2];
        }
        const auto& ic = card_icons(ci);
        for (int k = 0; k < kNumIcons; ++k) mem_.discard_icons[p][k] += ic[k];
        mem_.discard_cost_sum[p] += std::max<int>(0, cd.cost);
      }
    }
  }
}

AnyMap ArknovaBeliefTracker::serialize() const {
  AnyMap out;
  save_public_memory_payload(out, mem_);
  return out;
}

void ArknovaBeliefTracker::randomize_unseen(IGameState& state, int observer, std::mt19937_64& rng) const {
  auto& st = checked_cast<ArknovaState>(state);
  // The belief net's hands belong to the position prepare_for_root drew them for (the observer's
  // hash covers the step count too). Any other position is sampled uniformly, e.g. a later
  // heuristic decision of the same seat, for which the cached hands are stale.
  const bool learned = samples_observer_ == observer && samples_ && !samples_->empty() &&
                       st.state_hash_for_perspective(observer) == samples_state_;
  const std::vector<ActionId> orig_prefix = st.prefix;
  constexpr int kMaxTries = 1000;
  if (learned) {
    for (int t = 0; t < kMaxTries; ++t) {
      st.prefix = orig_prefix;
      const HandSample* sample =
          &(*samples_)[std::uniform_int_distribution<std::size_t>(0, samples_->size() - 1)(rng)];
      sample_world(st, observer, sample, rng);
      if (st.current_player() == observer || prefix_consistent(st)) return;
    }
  }
  for (int t = 0; t < kMaxTries; ++t) {
    st.prefix = orig_prefix;
    sample_world(st, observer, nullptr, rng);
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
  if (st.current_player() == q && !st.prefix.empty() &&
      !(s.stack_n > 0 && s.top().kind == FrameKind::setup_draft)) {
    bool has_hidden_disc = false;
    std::vector<std::uint8_t> already_in_prefix(static_cast<std::size_t>(num_cards()), 0);
    for (ActionId a : st.prefix) {
      if (a == atom::kHiddenHandCard) {
        has_hidden_disc = true;
      } else if (a >= atom::kHand && a < atom::kHand + num_cards()) {
        already_in_prefix[static_cast<std::size_t>(a - atom::kHand)] = 1;
      } else if (a >= atom::kHandDiscard && a < atom::kHandDiscard + num_cards()) {
        already_in_prefix[static_cast<std::size_t>(a - atom::kHandDiscard)] = 1;
      }
    }
    if (has_hidden_disc) {
      std::vector<int> cand;
      for (int c = 0; c < num_cards(); ++c) {
        if (st.hand[q][c] == 1 && !already_in_prefix[static_cast<std::size_t>(c)]) cand.push_back(c);
      }
      std::shuffle(cand.begin(), cand.end(), rng);
      std::size_t idx = 0;
      for (ActionId& a : st.prefix) {
        if (a == atom::kHiddenHandCard && idx < cand.size()) {
          a = atom::kHandDiscard + cand[idx++];
        }
      }
      canonicalize_prefix(st);
    }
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
  if (sample) {
    if (static_cast<int>(sample->endgame_drawn.size()) != opp.n_final) {
      throw std::logic_error("arknova tracker: a sampled final hand has the wrong size");
    }
    for (int i = 0; i < kMaxFinalCards; ++i) {
      if (i < opp.n_final) {
        const int c = sample->endgame_drawn[static_cast<std::size_t>(i)];
        endgame.remove(c);
        st.final_cards[q][i] = static_cast<std::int16_t>(c);
      } else {
        st.final_cards[q][i] = kEmptySlot;
      }
    }
  } else {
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
  }
  std::fill(&st.private_cards[q][0][0], &st.private_cards[q][0][0] + kPrivateFrames * kPrivateCards, kEmptySlot);
  std::vector<int> frames = private_frames_of(s, q);
  std::size_t overflow_at = frames.size() * static_cast<std::size_t>(kPrivateCards);
  for (std::size_t k = 0; k < frames.size(); ++k) {
    const Frame& f = s.stack[frames[k]];
    int n_off, list_off;
    private_list_offsets(f.kind, &n_off, &list_off);
    Pool& pool = f.kind == FrameKind::ab_resist ? endgame : regular;
    for (int j = 0; j < f.d[n_off]; ++j) {
      const auto drawn_c = static_cast<std::int16_t>(pool.draw(rng));
      if (j < kPrivateCards) {
        st.private_cards[q][k][j] = drawn_c;
      } else if (overflow_at < static_cast<std::size_t>(kPrivateFrames * kPrivateCards)) {
        (&st.private_cards[q][0][0])[overflow_at++] = drawn_c;
      }
    }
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

  const int n_disc = static_cast<int>(s.discard.size());
  for (int i = 0; i < n_disc && i < kCardSlots; ++i) {
    const std::uint8_t vis =
        i < static_cast<int>(s.discard_vis.size()) ? s.discard_vis[static_cast<std::size_t>(i)] : kDiscardVisPublic;
    if ((vis & discard_vis_owner(observer)) == 0) {
      st.discard_slots[i] = static_cast<std::int16_t>(regular.draw(rng));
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
  if (layout.classes != kBeliefClasses || layout.segments != 2) {
    throw std::logic_error("arknova tracker: the belief extractor's sequence layout is not this game's");
  }
  const auto& st = checked_cast<ArknovaState>(root_state);
  const HiddenHand h = hidden_hand(st, root_player);
  const Player& opp = st.core.players[opponent_of(root_player)];
  if (h.hidden == 0 && opp.n_final == 0) return;
  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("arknova tracker: belief features have the wrong size");
  }
  // The same position always draws the same secrets; the worlds' own seeds decide which of them
  // each world gets.
  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x61726b6e6f7661ULL);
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
  for (int c : h.endgame) problem.pool[static_cast<std::size_t>(c)] = 1;
  for (int c : h.regular) problem.pool[static_cast<std::size_t>(c)] = 1;
  for (const auto& [size, members] : by_size) {
    if (opp.n_final == 0 && size == 0) continue;
    problem.sizes = {opp.n_final, size};
    SegmentPoolEvaluator seg_eval(*evaluator, layout, h.endgame, h.regular, opp.n_final, size);
    auto hands = belief_sequence::sample(layout, problem, features, seg_eval, static_cast<int>(members.size()), rng);
    for (std::size_t j = 0; j < members.size(); ++j) {
      (*samples)[members[j]].endgame_drawn = std::move(hands[j][0]);
      (*samples)[members[j]].drawn = std::move(hands[j][1]);
    }
  }
  samples_ = std::move(samples);
  samples_observer_ = root_player;
  samples_state_ = hash;
}

// ---- belief net features / labels ---------------------------------------------------------------

namespace {

void write_player_context_token(const State& s, int p, int hidden_hand_cnt, float* tok) {
  const Player& pl = s.players[p];
  tok[0] = pl.money / 40.0f;
  tok[1] = pl.appeal / 60.0f;
  tok[2] = pl.conservation / 30.0f;
  tok[3] = pl.reputation / 15.0f;
  tok[4] = pl.xtokens / 5.0f;
  tok[5] = pl.hand_size / 20.0f;
  tok[6] = hidden_hand_cnt / 20.0f;
  tok[7] = pl.n_final / 4.0f;
  tok[8] = pl.n_tucked / 10.0f;
  tok[9] = pl.n_stored / 3.0f;
  tok[10] = pl.workers / static_cast<float>(kMaxWorkers);
  tok[11] = pl.active_workers() / static_cast<float>(kMaxWorkers);
  int empty_enc = 0, occ_enc = 0, pavilions = 0, kiosks = 0;
  for (int bi = 0; bi < pl.zoo.n_buildings; ++bi) {
    const Building& b = pl.zoo.buildings[bi];
    if (b.kind == BuildingKind::kEnclosure) {
      if (b.occupied) ++occ_enc;
      else ++empty_enc;
    } else if (b.kind == BuildingKind::kPavilion) {
      ++pavilions;
    } else if (b.kind == BuildingKind::kKiosk) {
      ++kiosks;
    }
  }
  tok[12] = empty_enc / 8.0f;
  tok[13] = occ_enc / 10.0f;
  tok[14] = pavilions / 6.0f;
  tok[15] = kiosks / 6.0f;
  const IconCounts ic = icons(pl);
  for (int k = 0; k < kNumIcons; ++k) tok[16 + k] = ic[k] / 10.0f;
  for (int a = 0; a < kNumActions; ++a) tok[32 + a] = pl.strength(a) / 5.0f;
  for (int a = 0; a < kNumActions; ++a) tok[37 + a] = pl.is_upgraded(a) ? 1.0f : 0.0f;
  for (int c = 0; c < kNumContinents; ++c) tok[42 + c] = pl.has_partner_zoo(c) ? 1.0f : 0.0f;
  for (int u = 0; u < kNumUniversities; ++u) tok[47 + u] = pl.has_university(static_cast<University>(u)) ? 1.0f : 0.0f;
  tok[56] = pl.n_zoo_cards / 30.0f;
  tok[57] = pl.projects_supported() / 5.0f;
}

void write_tracker_player_slice(const ArknovaBeliefTracker::PublicMemory& mem, int p, float* dst) {
  const int act_disc = mem.active_discards[p];
  dst[0] = std::min(1.0f, act_disc / 15.0f);
  dst[1] = std::min(1.0f, mem.dark_discards[p] / 15.0f);
  dst[2] = std::min(1.0f, mem.last_dark_hand_before[p] / 10.0f);
  dst[3] = std::min(1.0f, mem.fresh_blind_draws[p] / 8.0f);
  dst[4] = std::min(1.0f, mem.total_blind_draws[p] / 25.0f);
  dst[5] = std::min(1.0f, mem.display_takes[p] / 15.0f);
  dst[6] = std::min(1.0f, mem.animal_turns[p] / 15.0f);
  dst[7] = std::min(1.0f, mem.sponsor_turns[p] / 15.0f);
  dst[8] = std::min(1.0f, mem.assoc_turns[p] / 15.0f);
  dst[9] = std::min(1.0f, mem.take_clock / 30.0f);
  for (int i = 0; i < 3; ++i) dst[10 + i] = std::min(1.0f, mem.discard_type[p][i] / 10.0f);
  dst[13] = act_disc > 0 ? std::min(1.0f, (static_cast<float>(mem.discard_cost_sum[p]) / act_disc) / 25.0f) : 0.0f;
}

}  // namespace

void ArknovaBeliefFeatureExtractor::extract(const IGameState& masked_state, int perspective_player,
                                            const IBeliefTracker* tracker, std::vector<float>* out) const {
  const auto& st = checked_cast<ArknovaState>(masked_state);
  const State& s = st.core;
  const int me = perspective_player;
  const int q = opponent_of(me);
  const Player& opp = s.players[q];
  const Player& mine = s.players[me];
  out->assign(static_cast<std::size_t>(kFeatureDim), 0.0f);

  const std::vector<std::uint8_t> known = known_cards(st, me, false);
  std::array<std::uint8_t, kCardSlots> named_by_opp{};
  if (st.current_player() == q) {
    const bool top_glide = s.stack_n > 0 && s.top().kind == FrameKind::ab_glide;
    for (ActionId a : st.prefix) {
      if (a >= atom::kHand && a < atom::kHand + num_cards()) {
        named_by_opp[static_cast<std::size_t>(a - atom::kHand)] = 1;
      } else if (top_glide && a >= atom::kHandDiscard && a < atom::kHandDiscard + num_cards()) {
        named_by_opp[static_cast<std::size_t>(a - atom::kHandDiscard)] = 1;
      }
    }
  }

  int opp_known_n = 0;
  for (int c = 0; c < num_cards(); ++c) {
    if ((st.hand[q][c] == 1 || named_by_opp[static_cast<std::size_t>(c)]) && !opp.maybe_tucked[c]) {
      ++opp_known_n;
    }
  }

  std::array<std::uint8_t, kCardSlots> in_display{};
  for (CardIdx c : s.display) {
    if (valid_card(c)) in_display[static_cast<std::size_t>(c)] = 1;
  }

  std::array<std::uint8_t, kCardSlots> in_vis_discard{};
  const SlotView disc_view(st, me, true);
  const int n_disc = static_cast<int>(s.discard.size());
  int vis_disc_cnt = 0;
  for (int i = 0; i < n_disc && i < kCardSlots; ++i) {
    if (disc_view.visible(kFieldDiscard, {i}, st.discard_slots[i]) && valid_card(st.discard_slots[i])) {
      in_vis_discard[static_cast<std::size_t>(st.discard_slots[i])] = 1;
      ++vis_disc_cnt;
    }
  }
  const int unk_disc_cnt = std::max(0, n_disc - vis_disc_cnt);

  std::array<std::uint8_t, kCardSlots> in_opp_zoo{};
  for (int i = 0; i < opp.n_zoo_cards; ++i) {
    if (valid_card(opp.zoo_cards[i])) in_opp_zoo[static_cast<std::size_t>(opp.zoo_cards[i])] = 1;
  }
  for (int i = 0; i < opp.n_rescued; ++i) {
    if (valid_card(opp.rescued[i])) in_opp_zoo[static_cast<std::size_t>(opp.rescued[i])] = 1;
  }

  std::array<std::uint8_t, kCardSlots> in_my_zone{};
  for (int c = 0; c < num_cards(); ++c) {
    if (st.hand[me][c] == 1 || mine.known_tucked[c]) in_my_zone[static_cast<std::size_t>(c)] = 1;
  }
  for (int i = 0; i < mine.n_zoo_cards; ++i) {
    if (valid_card(mine.zoo_cards[i])) in_my_zone[static_cast<std::size_t>(mine.zoo_cards[i])] = 1;
  }
  for (int i = 0; i < mine.n_rescued; ++i) {
    if (valid_card(mine.rescued[i])) in_my_zone[static_cast<std::size_t>(mine.rescued[i])] = 1;
  }
  for (int i = 0; i < kMaxFinalCards; ++i) {
    if (valid_card(st.final_cards[me][i])) in_my_zone[static_cast<std::size_t>(st.final_cards[me][i])] = 1;
  }
  for (int i = 0; i < kMaxTucked; ++i) {
    if (valid_card(st.tucked[me][i])) in_my_zone[static_cast<std::size_t>(st.tucked[me][i])] = 1;
  }
  for (int i = 0; i < kMapPackSlots; ++i) {
    if (valid_card(st.stored[me][i])) in_my_zone[static_cast<std::size_t>(st.stored[me][i])] = 1;
  }
  for (int k = 0; k < kPrivateFrames; ++k) {
    for (int j = 0; j < kPrivateCards; ++j) {
      if (valid_card(st.private_cards[me][k][j])) in_my_zone[static_cast<std::size_t>(st.private_cards[me][k][j])] = 1;
    }
  }
  for (int i = 0; i < kFinalKnown; ++i) {
    if (valid_card(st.final_known[me][i])) in_my_zone[static_cast<std::size_t>(st.final_known[me][i])] = 1;
  }

  // Open conservation projects and icons opponent can still support.
  std::array<float, 20> open_proj_icons{};
  std::array<bool, 20> opp_open_proj{};
  auto scan_project = [&](CardIdx pc) {
    if (!valid_card(pc)) return;
    const CardDef& pj = card(pc);
    const ProjectTokens* pt = s.tokens_of(pc);
    bool already_opp = false, any_free = false;
    const int n_slots = std::clamp<int>(pj.n_slots, 0, 3);
    for (int k = 0; k < n_slots; ++k) {
      if (pt && pt->slot[k] == q) already_opp = true;
      if (!pt || pt->slot[k] == -1) any_free = true;
    }
    if (!any_free) return;
    const int pi_idx = static_cast<int>(pj.proj_icon) - 1;
    if (pi_idx >= 0 && pi_idx < 20) {
      open_proj_icons[static_cast<std::size_t>(pi_idx)] += 1.0f;
      const bool can_add = !already_opp || (pj.proj_category == ProjCategory::kProjRelease && sr::multi_support_release(opp));
      if (can_add) opp_open_proj[static_cast<std::size_t>(pi_idx)] = true;
    }
  };
  for (int i = 0; i < s.n_base_projects; ++i) scan_project(s.base_projects[i]);
  for (int i = 0; i < s.n_projects; ++i) scan_project(s.projects[i]);

  // Sanitized public-only State copy so synergy/endgame_yield reads ZERO hidden info.
  State scratch_pub = s;
  scratch_pub.deck.clear();
  scratch_pub.final_deck.clear();
  scratch_pub.discard.clear();
  scratch_pub.discard_vis.clear();
  scratch_pub.discard_next.clear();
  for (int p = 0; p < kPlayers; ++p) {
    Player& pl = scratch_pub.players[p];
    pl.hand.fill(0);
    pl.hand_known.fill(0);
    pl.maybe_tucked.fill(0);
    pl.known_tucked.fill(0);
    pl.n_final = 0;
    std::fill(pl.final_cards, pl.final_cards + kMaxFinalCards, kNoCard);
    pl.n_tucked = 0;
    std::fill(pl.tucked, pl.tucked + kMaxTucked, kNoCard);
    pl.n_stored = 0;
    std::fill(pl.stored, pl.stored + kMapPackSlots, kNoCard);
    std::fill(pl.draft_pool, pl.draft_pool + 3, std::int8_t{-1});
    std::fill(pl.draft_kept, pl.draft_kept + 3, std::int8_t{-1});
    std::fill(pl.draft_seen, pl.draft_seen + 4, std::int8_t{-1});
  }
  for (int fi = 0; fi < scratch_pub.stack_n; ++fi) {
    Frame& f = scratch_pub.stack[fi];
    if (is_private_frame(f.kind)) {
      int n_off = 0, list_off = 0;
      private_list_offsets(f.kind, &n_off, &list_off);
      for (int j = 0; j < f.d[n_off]; ++j) f.d[list_off + j] = kNull;
    }
  }

  const auto* ark_tracker = dynamic_cast<const ArknovaBeliefTracker*>(tracker);
  const ArknovaBeliefTracker::PublicMemory* mem = ark_tracker ? &ark_tracker->memory() : nullptr;

  // Tokens 0..303: per-card tokens (64 floats each)
  const int n_cards = num_cards();
  for (int c = 0; c < n_cards && c < kCardTokens; ++c) {
    float* tok = out->data() + static_cast<std::size_t>(c) * kBeliefTokenDim;
    const CardIdx ci = static_cast<CardIdx>(c);
    const CardDef& cd = card(ci);

    // [0..33] Intrinsic card attributes (34 floats)
    tok[0] = mw::card_in_game(s, ci) ? 1.0f : 0.0f;
    tok[1] = (cd.type == CardType::kAnimal) ? 1.0f : 0.0f;
    tok[2] = (cd.type == CardType::kSponsor) ? 1.0f : 0.0f;
    tok[3] = (cd.type == CardType::kProject) ? 1.0f : 0.0f;
    tok[4] = (cd.type == CardType::kEndgame) ? 1.0f : 0.0f;
    tok[5] = cd.marine_world ? 1.0f : 0.0f;
    tok[6] = static_cast<float>(cd.cost) / 40.0f;
    tok[7] = static_cast<float>(cd.size) / 5.0f;
    tok[8] = static_cast<float>(cd.enc_water) / 3.0f;
    tok[9] = static_cast<float>(cd.enc_rock) / 3.0f;
    bool can_aqu = false, can_rep = false, can_avi = false, is_pet_flag = cd.tags[kIcon_pet] > 0;
    for (int i = 0; i < cd.n_special; ++i) {
      if (cd.special[i].kind == SpecialKind::kAquarium) can_aqu = true;
      else if (cd.special[i].kind == SpecialKind::kReptileHouse) can_rep = true;
      else if (cd.special[i].kind == SpecialKind::kAviary) can_avi = true;
      else if (cd.special[i].kind == SpecialKind::kPettingZoo) is_pet_flag = true;
    }
    tok[10] = can_aqu ? 1.0f : 0.0f;
    tok[11] = can_rep ? 1.0f : 0.0f;
    tok[12] = can_avi ? 1.0f : 0.0f;
    tok[13] = is_pet_flag ? 1.0f : 0.0f;
    const auto& ci_icons = card_icons(ci);
    for (int k = 0; k < kNumIcons; ++k) {
      tok[14 + k] = static_cast<float>(ci_icons[k]) / 3.0f;
    }
    tok[30] = has_endgame(ci) ? 1.0f : 0.0f;
    tok[31] = static_cast<float>(cd.reputation) / 3.0f;
    tok[32] = static_cast<float>(cd.conservation) / 3.0f;
    tok[33] = static_cast<float>(cd.appeal) / 10.0f;

    // [34..41] Zone & pool availability (8 floats, viz-safe)
    const bool unseen_base = !known[static_cast<std::size_t>(c)] && !opp.maybe_tucked[c] &&
                             !named_by_opp[static_cast<std::size_t>(c)];
    const bool in_unseen_reg = unseen_base && cd.type != CardType::kEndgame;
    const bool in_unseen_end = unseen_base && cd.type == CardType::kEndgame;
    tok[34] = in_unseen_reg ? 1.0f : 0.0f;
    tok[35] = in_unseen_end ? 1.0f : 0.0f;
    tok[36] = ((st.hand[q][c] == 1 || named_by_opp[static_cast<std::size_t>(c)]) && !opp.maybe_tucked[c]) ? 1.0f : 0.0f;
    tok[37] = opp.maybe_tucked[c] ? 1.0f : 0.0f;
    tok[38] = in_display[static_cast<std::size_t>(c)] ? 1.0f : 0.0f;
    tok[39] = in_vis_discard[static_cast<std::size_t>(c)] ? 1.0f : 0.0f;
    tok[40] = in_opp_zoo[static_cast<std::size_t>(c)] ? 1.0f : 0.0f;
    tok[41] = in_my_zone[static_cast<std::size_t>(c)] ? 1.0f : 0.0f;

    // [42..49] Opponent board synergy & live public endgame yield (8 floats, public-only scratch_pub)
    if (has_endgame(ci)) {
      const auto opp_y = endgame_yield(scratch_pub, ci, q);
      const auto my_y = endgame_yield(scratch_pub, ci, me);
      tok[42] = static_cast<float>(opp_y.second) / 4.0f;
      tok[43] = static_cast<float>(opp_y.first) / 10.0f;
      tok[49] = static_cast<float>(my_y.second) / 4.0f;
    }
    if (cd.type == CardType::kAnimal || cd.type == CardType::kSponsor) {
      tok[44] = sr::requirements_ok(scratch_pub, q, ci) ? 1.0f : 0.0f;
      if (cd.type == CardType::kAnimal) {
        tok[45] = opp.money >= animal_cost(opp, ci) ? 1.0f : 0.0f;
        tok[46] = !housings(opp, ci).empty() ? 1.0f : 0.0f;
      } else {
        tok[45] = opp.money >= cd.cost ? 1.0f : 0.0f;
        bool has_b = false;
        const bool spot = !building_spots(scratch_pub, q, ci, &has_b).empty();
        tok[46] = (!has_b || spot) ? 1.0f : 0.0f;
      }
    }
    bool partner_match = false;
    for (int cont = 0; cont < kNumContinents; ++cont) {
      if ((cd.continents & (1u << cont)) && opp.has_partner_zoo(cont)) {
        partner_match = true;
        break;
      }
    }
    tok[47] = partner_match ? 1.0f : 0.0f;
    bool proj_match = false;
    for (int k = 0; k < kNumIcons; ++k) {
      if (ci_icons[k] > 0 && opp_open_proj[static_cast<std::size_t>(k)]) {
        proj_match = true;
        break;
      }
    }
    if (!proj_match) {
      if (cd.type == CardType::kAnimal && opp_open_proj[static_cast<std::size_t>(ProjIcon::kPIconAllAnimals) - 1]) {
        proj_match = true;
      } else if (cd.continents != 0 && opp_open_proj[static_cast<std::size_t>(ProjIcon::kPIconAllContinents) - 1]) {
        proj_match = true;
      } else if (cd.type == CardType::kAnimal && cd.size == 2 &&
                 opp_open_proj[static_cast<std::size_t>(ProjIcon::kPIconAnimalSize2) - 1]) {
        proj_match = true;
      } else if (cd.type == CardType::kAnimal && cd.size >= 4 &&
                 opp_open_proj[static_cast<std::size_t>(ProjIcon::kPIconAnimalSize4) - 1]) {
        proj_match = true;
      }
    }
    tok[48] = proj_match ? 1.0f : 0.0f;

    // [50..55] Raw Public History from PublicMemory (6 floats, tracker-null safe)
    const bool was_taken = (mem != nullptr && mem->public_take_dark_epoch[q][c] > 0 && in_unseen_reg);
    if (was_taken) {
      const int d_since = std::max(0, mem->dark_discards[q] - (mem->public_take_dark_epoch[q][c] - 1));
      const int seq_delta = std::max(0, mem->take_clock - mem->public_take_seq[q][c]);
      tok[50] = 1.0f;
      tok[51] = 1.0f / (1.0f + static_cast<float>(d_since));
      tok[52] = std::min(1.0f, static_cast<float>(d_since) / 5.0f);
      tok[53] = mem->last_dark_hand_before[q] > 0 ? 1.0f / static_cast<float>(mem->last_dark_hand_before[q]) : 0.0f;
      tok[54] = 1.0f / (1.0f + static_cast<float>(seq_delta));
      tok[55] = (d_since == 0) ? 1.0f : 0.0f;
    }

    // [56..63] Compact requirement counts (8 floats)
    int req_icon_sum = 0;
    for (int k = 0; k < kNumIcons; ++k) req_icon_sum += cd.req[k];
    tok[56] = static_cast<float>(req_icon_sum) / 5.0f;
    tok[57] = static_cast<float>(cd.req[kIcon_science]) / 5.0f;
    tok[58] = static_cast<float>(cd.req[kReqPartnerZoo]) / 3.0f;
    tok[59] = cd.req[kReqAnimalsII] ? 1.0f : 0.0f;
    tok[60] = cd.req[kReqSponsorsII] ? 1.0f : 0.0f;
    tok[61] = cd.req[kReqAppeal] ? static_cast<float>(cd.max_appeal) / 50.0f : 0.0f;
    tok[62] = cd.req[kReqReputation] ? static_cast<float>(cd.min_reputation) / static_cast<float>(kReputationMax) : 0.0f;
    tok[63] = static_cast<float>(cd.req[kReqUniversity]) / 3.0f;
  }

  // Token 304: opp_player context (64 floats)
  float* tok_opp = out->data() + static_cast<std::size_t>(kCardTokens + 0) * kBeliefTokenDim;
  write_player_context_token(s, q, std::max(0, static_cast<int>(opp.hand_size) - opp_known_n), tok_opp);

  // Token 305: me_player context (64 floats)
  float* tok_me = out->data() + static_cast<std::size_t>(kCardTokens + 1) * kBeliefTokenDim;
  write_player_context_token(s, me, 0, tok_me);

  // Token 306: table_state context (64 floats)
  float* tok_table = out->data() + static_cast<std::size_t>(kCardTokens + 2) * kBeliefTokenDim;
  tok_table[0] = s.break_pos / static_cast<float>(kBreakTrack);
  tok_table[1] = s.final_card_discarded ? 1.0f : 0.0f;
  tok_table[2] = static_cast<float>(s.deck.size()) / 200.0f;
  tok_table[3] = static_cast<float>(s.discard.size()) / 200.0f;
  tok_table[4] = static_cast<float>(vis_disc_cnt) / 200.0f;
  tok_table[5] = static_cast<float>(unk_disc_cnt) / 200.0f;
  tok_table[6] = s.marine_worlds ? 1.0f : 0.0f;
  tok_table[7] = static_cast<float>(s.final_deck.size()) / 20.0f;
  tok_table[8] = static_cast<float>(s.n_base_projects) / 4.0f;
  tok_table[9] = static_cast<float>(s.n_projects) / 6.0f;
  for (int i = 0; i < 20; ++i) tok_table[10 + i] = std::min(1.0f, open_proj_icons[static_cast<std::size_t>(i)] / 2.0f);
  std::array<float, kNumIcons> disp_ic{};
  for (int i = 0; i < kDisplaySize; ++i) {
    if (!valid_card(s.display[i])) continue;
    const IconCounts ci = mw::effective_card_icons(s, s.display[i]);
    for (int k = 0; k < kNumIcons; ++k) disp_ic[static_cast<std::size_t>(k)] += ci[k];
  }
  for (int k = 0; k < kNumIcons; ++k) tok_table[30 + k] = std::min(1.0f, disp_ic[static_cast<std::size_t>(k)] / 4.0f);

  // Token 307: tracker_history context (64 floats)
  float* tok_trk = out->data() + static_cast<std::size_t>(kCardTokens + 3) * kBeliefTokenDim;
  if (mem != nullptr) {
    write_tracker_player_slice(*mem, q, tok_trk);
    write_tracker_player_slice(*mem, me, tok_trk + 16);
    for (int k = 0; k < kNumIcons; ++k) {
      tok_trk[32 + k] = std::min(1.0f, mem->discard_icons[q][k] / 8.0f);
      tok_trk[48 + k] = std::min(1.0f, mem->discard_icons[me][k] / 8.0f);
    }
  }
}

void ArknovaBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                          std::vector<std::vector<int>>* out_hand_counts,
                                          std::vector<int>* out_remaining, std::vector<int>* out_alive) const {
  const auto& st = checked_cast<ArknovaState>(truth_state);
  const int q = opponent_of(observer);
  const HiddenHand h = hidden_hand(st, observer);
  out_remaining->assign(static_cast<std::size_t>(kBeliefClasses), 0);
  for (int c : h.endgame) (*out_remaining)[static_cast<std::size_t>(c)] = 1;
  for (int c : h.regular) (*out_remaining)[static_cast<std::size_t>(c)] = 1;

  out_hand_counts->assign(2, std::vector<int>(static_cast<std::size_t>(kBeliefClasses), 0));
  const SlotView view(st, observer, true);
  const Player& opp = st.core.players[q];

  // Segment 0: opponent's hidden Final Scoring cards
  auto& final_hand = (*out_hand_counts)[0];
  for (int i = 0; i < opp.n_final && i < kMaxFinalCards; ++i) {
    const int c = st.final_cards[q][i];
    if (!valid_card(c) || view.visible(kFieldFinalCards, {q, i}, c)) continue;
    if (!(*out_remaining)[static_cast<std::size_t>(c)]) {
      throw std::logic_error("arknova belief labels: a hidden final card is outside the endgame pool");
    }
    final_hand[static_cast<std::size_t>(c)] = 1;
  }

  // Segment 1: opponent's hidden regular hand cards (excluding viz=1, named, maybe_tucked)
  auto& reg_hand = (*out_hand_counts)[1];
  for (int c = 0; c < num_cards(); ++c) {
    const bool named = std::find(h.named.begin(), h.named.end(), c) != h.named.end();
    if (st.hand[q][c] != 1 || view.visible(kFieldHand, {q, c}, 1) || opp.maybe_tucked[c] || named) continue;
    if (!(*out_remaining)[static_cast<std::size_t>(c)]) {
      throw std::logic_error("arknova belief labels: a hidden hand card is outside the regular pool");
    }
    reg_hand[static_cast<std::size_t>(c)] = 1;
  }
  out_alive->assign(1, 1);
}

}  // namespace board_ai::arknova
