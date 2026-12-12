#include "swd_rules.h"

#include <algorithm>
#include <stdexcept>

namespace board_ai::sevenwondersduel {

void resolve_chance_nodes(core::DuelState& core_state, std::mt19937_64& rng) {
  while (!core_state.IsTerminal() && core_state.IsChanceNode()) {
    const auto outcomes = core_state.ChanceOutcomes();
    if (outcomes.empty()) throw std::logic_error("swd: chance node has no outcomes");
    if (outcomes.size() == 1) {
      core_state.ApplyAction(outcomes[0].first);
    } else {
      // Uniform chance outcomes in 7WD shuffle steps
      std::uniform_int_distribution<std::size_t> dist(0, outcomes.size() - 1);
      core_state.ApplyAction(outcomes[dist(rng)].first);
    }
  }
}

namespace {

bool settle_prefix(SevenWondersDuelState& st, std::mt19937_64& rng) {
  core::DuelState& cs = st.synced_core();
  if (cs.IsTerminal()) return false;
  if (cs.IsChanceNode()) {
    resolve_chance_nodes(cs, rng);
    st.absorb_core();
    return !cs.IsTerminal();
  }
  Decision d = current_decision(cs);
  int done = factored_extend_forced(d.atoms, st.prefix);
  if (done < 0) {
    st.public_dirty_ = true;
    return false;
  }
  cs.ApplyAction(d.options[static_cast<std::size_t>(done)]);
  resolve_chance_nodes(cs, rng);
  st.prefix.clear();
  st.absorb_core();
  return true;
}

}  // namespace

void advance_forced(SevenWondersDuelState& st, std::mt19937_64& rng) {
  while (!st.is_terminal() && settle_prefix(st, rng)) {
  }
}

void apply_atom(SevenWondersDuelState& st, ActionId a, std::mt19937_64& rng) {
  if (static_cast<int>(st.prefix.size()) >= kMaxPrefix) {
    throw std::logic_error("swd: factored prefix overflow");
  }
  st.prefix.push_back(a);
  st.public_dirty_ = true;
  advance_forced(st, rng);
}

std::vector<ActionId> SevenWondersDuelRules::legal_actions(const IGameState& state) const {
  const auto& st = checked_cast<SevenWondersDuelState>(state);
  if (st.is_terminal()) return {};
  const core::DuelState& cs = st.synced_core();
  Decision d = current_decision(cs);
  return factored_next_atoms(d.atoms, st.prefix);
}

bool SevenWondersDuelRules::validate_action(const IGameState& state, ActionId action) const {
  const std::vector<ActionId> legal = legal_actions(state);
  return std::binary_search(legal.begin(), legal.end(), action);
}

ActionId SevenWondersDuelRules::public_action(const IGameState& state_before, ActionId action) const {
  const auto& st = checked_cast<SevenWondersDuelState>(state_before);
  if (is_private_atom(st.synced_core().Data(), st.prefix, action)) {
    return atom::kHidden;
  }
  return action;
}

void SevenWondersDuelRules::do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& rng) const {
  auto& st = checked_cast<SevenWondersDuelState>(state);
  if (st.is_terminal()) throw std::logic_error("swd: action on terminal state");
  apply_atom(st, action, rng);
}

UndoToken SevenWondersDuelRules::do_action_deterministic_impl(IGameState&, ActionId) const {
  throw std::logic_error("swd: deterministic do/undo is not supported (no tail solver)");
}

void SevenWondersDuelRules::undo_action_impl(IGameState&, const UndoToken&) const {
  throw std::logic_error("swd: undo_action is not supported (no tail solver)");
}

}  // namespace board_ai::sevenwondersduel
