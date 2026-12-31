#include "twilightstruggle_rules.h"

#include <cstdint>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::twilightstruggle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

// Build a perspective-safe ts::GameState for the current decider by masking any
// hidden-schema slot whose viz[..., cp] == 0. On an observer session updated via
// apply_public_snapshot(seat), opponent viz=0 slots retain stale bits from the
// observer's initial seed; masking them guarantees legal_actions / validate_action
// never depend on unobservable opponent state.
ts::GameState core_for_decider_mask(const TwilightStruggleState& s) {
  const int cp = s.current_player();
  if (cp < 0 || cp >= kNumPlayers || s.viz_.size() < kNumSchemaFields) {
    return s.data.core;
  }
  TwilightStruggleData d = s.data;
  const auto& v_hand = board_ai::viz::viz_get_by_id(s, kFidHandSecret);
  const auto& v_hl = board_ai::viz::viz_get_by_id(s, kFidHeadlineSecretCard);
  const auto& v_teh = board_ai::viz::viz_get_by_id(s, kFidTehranPeekSecret);
  const auto& v_deck = board_ai::viz::viz_get_by_id(s, kFidDeckSecret);
  for (int p = 0; p < kNumPlayers; ++p) {
    if (v_hl.data[static_cast<std::size_t>(p) * kNumPlayers + static_cast<std::size_t>(cp)] == 0) {
      d.headline_secret_card[at(p)] = board_ai::kPlaceholderInt8;
    }
    for (int idx = 0; idx < kNumCards; ++idx) {
      const std::size_t off =
          (static_cast<std::size_t>(p) * kNumCards + static_cast<std::size_t>(idx)) *
              kNumPlayers +
          static_cast<std::size_t>(cp);
      if (v_hand.data[off] == 0) d.hand_secret[at(p)][at(idx)] = board_ai::kPlaceholderInt8;
      if (v_teh.data[off] == 0) d.tehran_peek_secret[at(p)][at(idx)] = board_ai::kPlaceholderInt8;
    }
  }
  for (int idx = 0; idx < kNumCards; ++idx) {
    if (v_deck.data[static_cast<std::size_t>(idx) * kNumPlayers + static_cast<std::size_t>(cp)] == 0) {
      d.deck_secret[at(idx)] = board_ai::kPlaceholderInt8;
    }
  }
  sync_core_from_schema(d);
  return d.core;
}

}  // namespace

bool TwilightStruggleRules::validate_action(const board_ai::IGameState& state,
                                            board_ai::ActionId action) const {
  if (action < 0 || action >= kBaseActionSpace) return false;
  const auto& s = board_ai::checked_cast<TwilightStruggleState>(state);
  if (s.is_terminal()) return false;
  const ts::GameState core = core_for_decider_mask(s);
  std::uint8_t mask[ts::FLAT_ACTION_SPACE_SIZE] = {};
  ts::Engine::get_flat_action_mask(core, mask, ts::ActionView::E4);
  return mask[action] != 0;
}

std::vector<board_ai::ActionId> TwilightStruggleRules::legal_actions(
    const board_ai::IGameState& state) const {
  const auto& s = board_ai::checked_cast<TwilightStruggleState>(state);
  if (s.is_terminal()) return {};
  const ts::GameState core = core_for_decider_mask(s);
  std::uint8_t mask[ts::FLAT_ACTION_SPACE_SIZE] = {};
  ts::Engine::get_flat_action_mask(core, mask, ts::ActionView::E4);
  std::vector<board_ai::ActionId> out;
  out.reserve(24);
  for (int i = 0; i < kBaseActionSpace; ++i) {
    if (mask[i] != 0) out.push_back(static_cast<board_ai::ActionId>(i));
  }
  return out;
}

board_ai::ActionId TwilightStruggleRules::public_action(
    const board_ai::IGameState& state_before, board_ai::ActionId action) const {
  const auto& d = board_ai::checked_cast<TwilightStruggleState>(state_before).data;
  // First headline commit is face-down unless the opponent holds Space Race Box 4
  // (Man in Earth Orbit: opponent headlines first and reveals immediately).
  if (static_cast<ts::Phase>(d.current_phase) == ts::Phase::HEADLINE &&
      d.headline_stage == 0 && action >= 0 && action < kNumCards &&
      d.headline_picked[0] == 0 && d.headline_picked[1] == 0) {
    const int actor = static_cast<int>(d.current_player);
    const ts::Player opp = seat_to_ts_player(1 - actor);
    if (!ts::SpaceRace::has_man_in_earth_orbit(d.core, opp)) {
      return kActHeadlineHiddenStandIn;
    }
  }
  // Our Man in Tehran: discarding a secret peeked card reveals that card in DISCARD_PILE,
  // whereas CONFIRM_DONE (208) reveals only that remaining peeked cards returned to DRAW_DECK.
  return action;
}

void TwilightStruggleRules::do_action_fast_impl(board_ai::IGameState& state,
                                                board_ai::ActionId action,
                                                std::mt19937_64& rng) const {
  auto& s = board_ai::checked_cast<TwilightStruggleState>(state);
  if (s.is_terminal() || action < 0 || action >= kBaseActionSpace) {
    throw std::invalid_argument("TwilightStruggleRules::do_action_fast_impl illegal action");
  }
  s.data.core.rng_state = rng();
  const bool ok = ts::Engine::step_flat(
      s.data.core, static_cast<std::uint16_t>(action), /*auto_advance=*/true,
      ts::ActionView::E4);
  s.data.core.rng_state = 0;
  if (!ok) {
    throw std::invalid_argument("TwilightStruggleRules::do_action_fast_impl refused by ts::Engine");
  }
  s.data.ply += 1;
  sync_schema_from_core(s.data);
  sync_core_from_schema(s.data);
}

board_ai::UndoToken TwilightStruggleRules::do_action_deterministic_impl(
    board_ai::IGameState& state, board_ai::ActionId action) const {
  auto& s = board_ai::checked_cast<TwilightStruggleState>(state);
  const std::uint32_t idx = static_cast<std::uint32_t>(s.undo_stack.size());
  s.undo_stack.push_back(TwilightStruggleState::UndoSnapshot{s.data, s.viz_});
  std::mt19937_64 det_rng;
  det_rng.seed(0x5453444554ULL ^ static_cast<std::uint64_t>(s.data.ply) ^
               (static_cast<std::uint64_t>(static_cast<std::uint32_t>(action)) << 16));
  do_action_fast_impl(s, action, det_rng);
  return board_ai::UndoToken{idx};
}

void TwilightStruggleRules::undo_action_impl(board_ai::IGameState& state,
                                             const board_ai::UndoToken& token) const {
  auto& s = board_ai::checked_cast<TwilightStruggleState>(state);
  if (token.undo_depth >= s.undo_stack.size()) {
    throw std::out_of_range("TwilightStruggleRules::undo_action_impl invalid token");
  }
  auto snap = std::move(s.undo_stack[token.undo_depth]);
  s.undo_stack.resize(token.undo_depth);
  s.data = std::move(snap.data);
  s.viz_ = std::move(snap.viz);
}

}  // namespace board_ai::twilightstruggle
