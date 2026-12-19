#include "arknova_rules.h"

#include <algorithm>
#include <stdexcept>

#include "../../engine/core/viz_runtime.h"
#include "arknova_actions.h"
#include "arknova_internal.h"

namespace board_ai::arknova {

void RngChance::shuffle(std::vector<CardIdx>& cards) {
  for (int i = static_cast<int>(cards.size()) - 1; i > 0; --i) {
    std::swap(cards[i], cards[std::uniform_int_distribution<int>(0, i)(rng_)]);
  }
}

CardIdx RngChance::pick(const std::vector<CardIdx>& candidates) {
  if (candidates.empty()) throw std::logic_error("arknova: pick from no candidates");
  return candidates[std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(rng_)];
}

thread_local bool g_hold_forced = false;

namespace {

// Extends the prefix through forced atoms; applies the option when complete. Returns whether an
// option was applied.
bool settle_prefix(ArknovaState& st, std::mt19937_64& rng) {
  Decision d = current_decision(st);
  if (g_hold_forced && st.prefix.empty() && d.options.size() == 1) return false;
  int done = factored_extend_forced(d.atoms, st.prefix);
  if (done < 0) {
    canonicalize_prefix(st);
    return false;
  }
  RngChance chance(rng);
  step(st.synced_core(), d.options[done], chance);
  st.prefix.clear();
  absorb_step(st);
  return true;
}

}  // namespace

void absorb_step(ArknovaState& st) {
  st.absorb_core();
  const viz::VizTensor& v = viz::viz_get_by_id(st, kFieldHand);
  for (int p = 0; p < kPlayers; ++p) {
    int opp = 1 - p;
    for (int c = 0; c < num_cards(); ++c) {
      bool want = st.hand[p][c] == 1 && st.core.players[p].shown_in_hand(static_cast<CardIdx>(c));
      bool now = v.data[viz::flat_offset_data_only(v.shape, {p, c}) + static_cast<std::size_t>(opp)] != 0;
      if (want == now) continue;
      if (want) {
        viz::reveal_slot_to(st, "hand", {p, c}, opp);
      } else {
        viz::reset_to_base(st, "hand", ArknovaState::schema(), {p, c});
      }
    }
  }
  const viz::VizTensor& vd = viz::viz_get_by_id(st, kFieldDiscard);
  const int n_disc = static_cast<int>(st.core.discard.size());
  for (int i = 0; i < kCardSlots; ++i) {
    const std::uint8_t vis = (i < n_disc && i < static_cast<int>(st.core.discard_vis.size()))
                                 ? st.core.discard_vis[static_cast<std::size_t>(i)]
                                 : kDiscardVisPublic;
    const std::size_t base_off = viz::flat_offset_data_only(vd.shape, {i});
    const bool want0 = (i >= n_disc) || ((vis & discard_vis_owner(0)) != 0);
    const bool want1 = (i >= n_disc) || ((vis & discard_vis_owner(1)) != 0);
    const bool now0 = vd.data[base_off] != 0;
    const bool now1 = vd.data[base_off + 1] != 0;
    if (now0 == want0 && now1 == want1) continue;
    viz::reset_to_base(st, "discard", ArknovaState::schema(), {i});
    if (want0) viz::reveal_slot_to(st, "discard", {i}, 0);
    if (want1) viz::reveal_slot_to(st, "discard", {i}, 1);
  }
}

void advance_forced(ArknovaState& st, std::mt19937_64& rng) {
  while (!st.core.over && settle_prefix(st, rng)) {
  }
}

void apply_atom(ArknovaState& st, ActionId a, std::mt19937_64& rng) {
  if (static_cast<int>(st.prefix.size()) >= kMaxPrefix) throw std::logic_error("arknova: prefix overflow");
  st.prefix.push_back(a);
  advance_forced(st, rng);
  for (int p = 0; p < kPlayers; ++p) st.draft_seen[p][4] = kEmptySlot;
  if (!st.prefix.empty() && st.prefix[0] >= atom::kDraftCard && st.prefix[0] < atom::kDraftCard + kDraftCards) {
    st.draft_seen[st.current_player()][4] = static_cast<std::int16_t>(st.prefix[0] - atom::kDraftCard);
  }
}

std::vector<ActionId> ArknovaRules::legal_actions(const IGameState& state) const {
  const auto& st = checked_cast<ArknovaState>(state);
  if (st.is_terminal()) return {};
  Decision d = current_decision(st);
  return factored_next_atoms(d.atoms, st.prefix);
}

ActionId ArknovaRules::public_action(const IGameState& state_before, ActionId action) const {
  const auto& st = checked_cast<ArknovaState>(state_before);
  const State& s = st.core;
  if (action >= atom::kDraftCard && action < atom::kDraftCard + kDraftCards && s.stack_n &&
      s.top().kind == FrameKind::setup_draft) {
    return atom::kHiddenHandCard;
  }
  // Rescue Station rescues emit atom::kHand (public); every atom::kHandDiscard is face-down.
  if (action >= atom::kHandDiscard && action < atom::kHandDiscard + kCardSlots) {
    return atom::kHiddenHandCard;
  }
  return action;
}

bool ArknovaRules::validate_action(const IGameState& state, ActionId action) const {
  std::vector<ActionId> legal = legal_actions(state);
  return std::binary_search(legal.begin(), legal.end(), action);
}

void ArknovaRules::do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& rng) const {
  auto& st = checked_cast<ArknovaState>(state);
  if (st.is_terminal()) throw std::logic_error("arknova: action on a finished game");
  apply_atom(st, action, rng);
}

UndoToken ArknovaRules::do_action_deterministic_impl(IGameState&, ActionId) const {
  throw std::logic_error("arknova: deterministic application is not supported (no tail solver)");
}

void ArknovaRules::undo_action_impl(IGameState&, const UndoToken&) const {
  throw std::logic_error("arknova: undo_action is not supported (no tail solver)");
}

}  // namespace board_ai::arknova
