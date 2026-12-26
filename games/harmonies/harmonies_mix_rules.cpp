#include "harmonies_mix_rules.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

#include "harmonies_card_data.h"

namespace board_ai::harmonies {

namespace {

// Apply a 2x2 D6 transform (a, b, c, d) to axial (dq, dr).
inline std::pair<int, int> apply_d6_transform(int t_idx, int dq, int dr) {
  const int a = kTransforms[t_idx][0];
  const int b = kTransforms[t_idx][1];
  const int c = kTransforms[t_idx][2];
  const int d = kTransforms[t_idx][3];
  return {a * dq + b * dr, c * dq + d * dr};
}

}  // namespace

template <int NPlayers>
int HarmoniesMixRules<NPlayers>::draw_one_token(State& s, std::mt19937_64& rng) {
  int total = 0;
  for (int c = 0; c < kColors; ++c) total += s.pouch_counts[c];
  if (total == 0) return -1;
  int pick = static_cast<int>(rng() % static_cast<std::uint64_t>(total));
  for (int c = 0; c < kColors; ++c) {
    if (pick < s.pouch_counts[c]) {
      --s.pouch_counts[c];
      return c;
    }
    pick -= s.pouch_counts[c];
  }
  return -1;
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::refill_central_board(State& s, std::mt19937_64& rng) {
  for (int slot = 0; slot < kSlots; ++slot) {
    int total_in_slot = 0;
    for (int c = 0; c < kColors; ++c) total_in_slot += s.central_board_counts[slot][c];
    if (total_in_slot > 0) continue;
    int total_pouch = 0;
    for (int c = 0; c < kColors; ++c) total_pouch += s.pouch_counts[c];
    if (total_pouch < kMaxTokensPerSlot) {
      s.end_triggered = true;
    }
    for (int t = 0; t < kMaxTokensPerSlot; ++t) {
      const int c = draw_one_token(s, rng);
      if (c < 0) break;
      ++s.central_board_counts[slot][c];
    }
  }
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::refill_animal_market(State& s, std::mt19937_64& rng) {
  const int n_cards = s.num_active_cards();
  for (int slot = 0; slot < kSlots; ++slot) {
    if (s.animal_market[slot] != 0 || s.animal_deck_count <= 0) continue;
    std::vector<int> candidates;
    candidates.reserve(s.animal_deck_count);
    for (int c = 0; c < n_cards; ++c) {
      if (s.animal_deck[c] == 1) candidates.push_back(c);
    }
    if (!candidates.empty()) {
      const int pick = static_cast<int>(rng() % static_cast<std::uint64_t>(candidates.size()));
      s.animal_market[slot] = static_cast<std::int8_t>(candidates[pick] + 1);
      s.animal_deck[candidates[pick]] = 0;
    }
    --s.animal_deck_count;
  }
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::apply_select_slot(State& s, int slot) {
  if (slot < 0 || slot >= kSlots) {
    throw std::runtime_error("harmonies_mix: SELECT_SLOT slot out of range");
  }
  for (int c = 0; c < kColors; ++c) {
    s.selected_tokens[c] = static_cast<std::int8_t>(
        s.selected_tokens[c] + s.central_board_counts[slot][c]);
    s.central_board_counts[slot][c] = 0;
  }
  s.turn_started = true;
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::apply_place_token(State& s, int hex, int color_1based) {
  if (hex < 0 || hex >= s.num_hexes()) {
    throw std::runtime_error("harmonies_mix: PLACE_TOKEN hex out of active board");
  }
  const int p = s.current_player_;
  const int tt = static_cast<int>(s.tower_type[p][hex]);
  const int col_idx = color_1based - 1;
  if (col_idx < 0 || col_idx >= kColors || s.selected_tokens[col_idx] <= 0) {
    throw std::runtime_error("harmonies_mix: PLACE_TOKEN token not in selected pool");
  }
  const int new_tt = kTowerTransition[tt][col_idx];
  if (new_tt < 0) {
    throw std::runtime_error("harmonies_mix: illegal PLACE_TOKEN transition");
  }
  s.tower_type[p][hex] = static_cast<std::int8_t>(new_tt);
  --s.selected_tokens[col_idx];
  if (tt == 0) {
    --s.space_remaining[p];
    if (s.space_remaining[p] <= 2) s.end_triggered = true;
  }
  recompute_landscape_scores(s);
}

template <int NPlayers>
bool HarmoniesMixRules<NPlayers>::card_matches_at(
    const State& s, int player, int card_id, int anchor_hex) {
  if (anchor_hex < 0 || anchor_hex >= s.num_hexes()) return false;
  if (card_id < 1 || card_id > s.num_active_cards()) return false;
  if (s.has_animal[player][anchor_hex]) return false;

  const auto& card = kCards[card_id - 1];
  const int side = s.board_side;
  const int ax_q = axial_q(side, anchor_hex);
  const int ax_r = axial_r(side, anchor_hex);
  const auto& anchor_piece = card.pieces[card.anchor_index];

  // Official Libellud rulebook: test all 12 D6 transforms (6 rotations + 6 reflected rotations).
  for (int t = 0; t < kNumTransforms; ++t) {
    const auto anchor_rot = apply_d6_transform(t, anchor_piece.dq, anchor_piece.dr);
    bool ok = true;
    for (int i = 0; i < card.pattern_size; ++i) {
      const auto& piece = card.pieces[i];
      const auto rel = apply_d6_transform(t, piece.dq, piece.dr);
      const int tq = ax_q + rel.first - anchor_rot.first;
      const int tr = ax_r + rel.second - anchor_rot.second;
      const int th = axial_to_hex(side, tq, tr);
      if (th < 0) {
        ok = false;
        break;
      }
      const int tt = static_cast<int>(s.tower_type[player][th]);
      const std::uint16_t bit = static_cast<std::uint16_t>(1u << tt);
      if ((piece.tower_mask & bit) == 0) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::apply_take_card(State& s, int card_id) {
  if (card_id < 1 || card_id > s.num_active_cards()) {
    throw std::runtime_error("harmonies_mix: TAKE_CARD card_id inactive");
  }
  const int p = s.current_player_;
  int slot = -1;
  for (int i = 0; i < kSlots; ++i) {
    if (s.animal_market[i] == card_id) {
      slot = i;
      break;
    }
  }
  if (slot < 0) throw std::runtime_error("harmonies_mix: TAKE_CARD card not in market");
  int hand_slot = -1;
  for (int i = 0; i < kHandSize; ++i) {
    if (s.held_cards[p][i] == 0) {
      hand_slot = i;
      break;
    }
  }
  if (hand_slot < 0) throw std::runtime_error("harmonies_mix: TAKE_CARD hand full");
  const auto& card = kCards[card_id - 1];
  s.held_cards[p][hand_slot] = static_cast<std::int8_t>(card_id);
  s.cube_initial[p][hand_slot] = static_cast<std::int8_t>(card.num_cubes);
  s.cube_remaining[p][hand_slot] = static_cast<std::int8_t>(card.num_cubes);
  s.animal_market[slot] = 0;
  s.took_card_this_turn = true;
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::apply_place_cube(State& s, int hex, int card_id) {
  if (hex < 0 || hex >= s.num_hexes()) {
    throw std::runtime_error("harmonies_mix: PLACE_CUBE hex out of active board");
  }
  if (card_id < 1 || card_id > s.num_active_cards()) {
    throw std::runtime_error("harmonies_mix: PLACE_CUBE card_id inactive");
  }
  const int p = s.current_player_;
  int slot = -1;
  for (int i = 0; i < kHandSize; ++i) {
    if (s.held_cards[p][i] == card_id) {
      slot = i;
      break;
    }
  }
  if (slot < 0) throw std::runtime_error("harmonies_mix: PLACE_CUBE card not held");
  if (!card_matches_at(s, p, card_id, hex)) {
    throw std::runtime_error("harmonies_mix: PLACE_CUBE no valid D6 orientation");
  }
  s.has_animal[p][hex] = 1;
  --s.cube_remaining[p][slot];
  const auto& card = kCards[card_id - 1];
  const int cubes_placed = s.cube_initial[p][slot] - s.cube_remaining[p][slot];
  const int idx = cubes_placed - 1;
  int incremental = card.scores[idx];
  if (idx > 0) incremental -= card.scores[idx - 1];
  s.animal_scores[p] += incremental;
  if (s.cube_remaining[p][slot] == 0) {
    s.held_cards[p][slot] = 0;
    s.cube_initial[p][slot] = 0;
    s.completed_cards[card_id - 1] = 1;
  }
  if (s.space_remaining[p] <= 2) s.end_triggered = true;
}

template <int NPlayers>
typename HarmoniesMixRules<NPlayers>::LandscapeBreakdown
HarmoniesMixRules<NPlayers>::landscape_breakdown(
    int board_side, const std::array<std::int8_t, kMaxHexes>& tower_type) {
  if (board_side == kSideB) {
    return HarmoniesRules<NPlayers, kSideB>::landscape_breakdown(tower_type);
  }
  std::array<std::int8_t, Board<kSideA>::kHexes> tt_a{};
  for (int h = 0; h < Board<kSideA>::kHexes; ++h) tt_a[h] = tower_type[h];
  const auto bd = HarmoniesRules<NPlayers, kSideA>::landscape_breakdown(tt_a);
  return LandscapeBreakdown{bd.trees, bd.mountains, bd.fields, bd.buildings, bd.water};
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::recompute_landscape_scores(State& s) {
  for (int p = 0; p < NPlayers; ++p) {
    s.landscape_scores[p] = landscape_breakdown(s.board_side, s.tower_type[p]).total();
  }
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::apply_end_turn(State& s, std::mt19937_64* rng) {
  recompute_landscape_scores(s);
  if (rng != nullptr) {
    refill_central_board(s, *rng);
    refill_animal_market(s, *rng);
  } else {
    // Deterministic path: do not draw hidden pouch tokens / deck cards,
    // but still trigger game end if an empty central slot cannot be filled.
    int total_pouch = 0;
    for (int c = 0; c < kColors; ++c) total_pouch += s.pouch_counts[c];
    for (int slot = 0; slot < kSlots; ++slot) {
      int total_in_slot = 0;
      for (int c = 0; c < kColors; ++c) total_in_slot += s.central_board_counts[slot][c];
      if (total_in_slot == 0 && total_pouch < kMaxTokensPerSlot) {
        s.end_triggered = true;
        break;
      }
    }
  }

  s.turn_started = false;
  s.took_card_this_turn = false;
  s.selected_tokens.fill(0);

  s.current_player_ = (s.current_player_ + 1) % NPlayers;
  if (s.end_triggered && s.current_player_ == s.game_first_player_) {
    s.terminal = true;
    const std::vector<int> first = s.first_place();
    s.winner_ = first.size() == 1 ? first[0] : -1;
  }
}

template <int NPlayers>
std::vector<ActionId> HarmoniesMixRules<NPlayers>::legal_actions(
    const IGameState& state) const {
  const auto& s = checked_cast<State>(state);
  std::vector<ActionId> out;
  if (s.terminal) return out;
  out.reserve(64);

  if (!s.turn_started) {
    for (int slot = 0; slot < kSlots; ++slot) {
      int total = 0;
      for (int c = 0; c < kColors; ++c) total += s.central_board_counts[slot][c];
      if (total > 0) {
        out.push_back(static_cast<ActionId>(kMixActSelectSlotBase + slot));
      }
    }
    return out;
  }

  const int n_hexes = s.num_hexes();
  const int n_cards = s.num_active_cards();
  const int p = s.current_player_;

  int pool_total = 0;
  for (int c = 0; c < kColors; ++c) pool_total += s.selected_tokens[c];

  int place_token_count = 0;
  if (pool_total > 0) {
    for (int hex = 0; hex < n_hexes; ++hex) {
      if (s.has_animal[p][hex]) continue;
      const int tt = static_cast<int>(s.tower_type[p][hex]);
      for (int color_idx = 0; color_idx < kColors; ++color_idx) {
        if (s.selected_tokens[color_idx] <= 0) continue;
        if (kTowerTransition[tt][color_idx] < 0) continue;
        out.push_back(static_cast<ActionId>(
            encode_mix_place_token(hex, color_idx + 1)));
        ++place_token_count;
      }
    }
  }
  if (place_token_count == 0) {
    out.push_back(static_cast<ActionId>(kMixActEndTurn));
  }

  if (!s.took_card_this_turn) {
    int free_hand = 0;
    for (int i = 0; i < kHandSize; ++i) {
      if (s.held_cards[p][i] == 0) ++free_hand;
    }
    if (free_hand > 0) {
      for (int slot = 0; slot < kSlots; ++slot) {
        const int cid = s.animal_market[slot];
        if (cid > 0 && cid <= n_cards) {
          out.push_back(static_cast<ActionId>(encode_mix_take_card(cid)));
        }
      }
    }
  }

  for (int i = 0; i < kHandSize; ++i) {
    const int cid = s.held_cards[p][i];
    if (cid <= 0 || cid > n_cards) continue;
    if (s.cube_remaining[p][i] <= 0) continue;
    for (int hex = 0; hex < n_hexes; ++hex) {
      if (s.has_animal[p][hex]) continue;
      if (card_matches_at(s, p, cid, hex)) {
        out.push_back(static_cast<ActionId>(encode_mix_place_cube(hex, cid)));
      }
    }
  }

  return out;
}

template <int NPlayers>
bool HarmoniesMixRules<NPlayers>::validate_action(
    const IGameState& state, ActionId action) const {
  if (action < 0 || action >= kMixActionSpace) return false;
  const auto legal = legal_actions(state);
  return std::find(legal.begin(), legal.end(), action) != legal.end();
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::dispatch_action(
    State& s, ActionId action, std::mt19937_64* rng) {
  if (s.terminal) return;
  const int a = static_cast<int>(action);

  if (a >= kMixActSelectSlotBase && a < kMixActTakeBaseCardBase) {
    apply_select_slot(s, a - kMixActSelectSlotBase);
    return;
  }
  if (a >= kMixActTakeBaseCardBase && a < kMixActPlaceTokenBase) {
    apply_take_card(s, a - kMixActTakeBaseCardBase + 1);
    return;
  }
  if (a >= kMixActPlaceTokenBase && a < kMixActPlaceBaseCubeBase) {
    const int rel = a - kMixActPlaceTokenBase;
    apply_place_token(s, rel / kColors, rel % kColors + 1);
    return;
  }
  if (a >= kMixActPlaceBaseCubeBase && a < kMixActEndTurn) {
    const int rel = a - kMixActPlaceBaseCubeBase;
    apply_place_cube(s, rel / kNumBaseCards, rel % kNumBaseCards + 1);
    return;
  }
  if (a == kMixActEndTurn) {
    apply_end_turn(s, rng);
    return;
  }
  if (a >= kMixActTakePulseCardBase && a < kMixActPlacePulseCubeBase) {
    if (!s.pulse_enabled) {
      throw std::runtime_error("harmonies_mix: Pulse TAKE_CARD disabled");
    }
    apply_take_card(s, kNumBaseCards + 1 + (a - kMixActTakePulseCardBase));
    return;
  }
  if (a >= kMixActPlacePulseCubeBase && a < kMixActionSpace) {
    if (!s.pulse_enabled) {
      throw std::runtime_error("harmonies_mix: Pulse PLACE_CUBE disabled");
    }
    const int rel = a - kMixActPlacePulseCubeBase;
    apply_place_cube(s, rel / kNumPulseCards,
                     kNumBaseCards + 1 + (rel % kNumPulseCards));
    return;
  }
  throw std::runtime_error("harmonies_mix: action out of range");
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::do_action_fast_impl(
    IGameState& state, ActionId action, std::mt19937_64& rng) const {
  auto& s = checked_cast<State>(state);
  dispatch_action(s, action, &rng);
}

template <int NPlayers>
UndoToken HarmoniesMixRules<NPlayers>::do_action_deterministic_impl(
    IGameState& state, ActionId action) const {
  auto& s = checked_cast<State>(state);
  typename State::UndoRecord rec;
  rec.current_player = s.current_player_;
  rec.winner = s.winner_;
  rec.terminal = s.terminal;
  rec.end_triggered = s.end_triggered;
  rec.turn_started = s.turn_started;
  rec.took_card_this_turn = s.took_card_this_turn;
  rec.selected_tokens = s.selected_tokens;
  rec.central_board_counts = s.central_board_counts;
  rec.animal_market = s.animal_market;
  rec.animal_deck = s.animal_deck;
  rec.animal_deck_count = s.animal_deck_count;
  rec.completed_cards = s.completed_cards;
  rec.pouch_counts = s.pouch_counts;
  rec.tower_type = s.tower_type;
  rec.has_animal = s.has_animal;
  rec.held_cards = s.held_cards;
  rec.cube_remaining = s.cube_remaining;
  rec.cube_initial = s.cube_initial;
  rec.space_remaining = s.space_remaining;
  rec.animal_scores = s.animal_scores;
  rec.landscape_scores = s.landscape_scores;
  s.undo_stack.push_back(rec);
  const std::uint32_t depth = static_cast<std::uint32_t>(s.undo_stack.size());

  dispatch_action(s, action, nullptr);
  return UndoToken{depth};
}

template <int NPlayers>
void HarmoniesMixRules<NPlayers>::undo_action_impl(
    IGameState& state, const UndoToken& token) const {
  auto& s = checked_cast<State>(state);
  if (s.undo_stack.empty() ||
      token.undo_depth != static_cast<std::uint32_t>(s.undo_stack.size())) {
    throw std::runtime_error("harmonies_mix: undo_action depth mismatch");
  }
  const auto rec = s.undo_stack.back();
  s.undo_stack.pop_back();
  s.current_player_ = rec.current_player;
  s.winner_ = rec.winner;
  s.terminal = rec.terminal;
  s.end_triggered = rec.end_triggered;
  s.turn_started = rec.turn_started;
  s.took_card_this_turn = rec.took_card_this_turn;
  s.selected_tokens = rec.selected_tokens;
  s.central_board_counts = rec.central_board_counts;
  s.animal_market = rec.animal_market;
  s.animal_deck = rec.animal_deck;
  s.animal_deck_count = rec.animal_deck_count;
  s.completed_cards = rec.completed_cards;
  s.pouch_counts = rec.pouch_counts;
  s.tower_type = rec.tower_type;
  s.has_animal = rec.has_animal;
  s.held_cards = rec.held_cards;
  s.cube_remaining = rec.cube_remaining;
  s.cube_initial = rec.cube_initial;
  s.space_remaining = rec.space_remaining;
  s.animal_scores = rec.animal_scores;
  s.landscape_scores = rec.landscape_scores;
}

template class HarmoniesMixRules<2>;

}  // namespace board_ai::harmonies
