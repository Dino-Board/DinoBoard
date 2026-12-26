#pragma once

#include <array>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "harmonies_mix_state.h"
#include "harmonies_rules.h"

namespace board_ai::harmonies {

template <int NPlayers = 2>
class HarmoniesMixRules final : public IGameRules {
 public:
  using State = HarmoniesMixState<NPlayers>;
  using LandscapeBreakdown =
      typename HarmoniesRules<NPlayers, kSideB>::LandscapeBreakdown;

  HarmoniesMixRules() = default;

  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state,
                                         ActionId action) const override;
  void undo_action_impl(IGameState& state,
                        const UndoToken& token) const override;

 private:
  static int draw_one_token(State& s, std::mt19937_64& rng);
  static void refill_central_board(State& s, std::mt19937_64& rng);
  static void refill_animal_market(State& s, std::mt19937_64& rng);
  static void apply_select_slot(State& s, int slot);
  static void apply_place_token(State& s, int hex, int color_1based);
  static void apply_take_card(State& s, int card_id);
  static void apply_place_cube(State& s, int hex, int card_id);
  static void apply_end_turn(State& s, std::mt19937_64* rng);
  static void dispatch_action(State& s, ActionId action, std::mt19937_64* rng);

  static bool card_matches_at(const State& s, int player, int card_id,
                              int anchor_hex);

 public:
  static int axial_q(int board_side, int hex) {
    return board_side == kSideB ? Board<kSideB>::kAxialQ[hex]
                                : Board<kSideA>::kAxialQ[hex];
  }
  static int axial_r(int board_side, int hex) {
    return board_side == kSideB ? Board<kSideB>::kAxialR[hex]
                                : Board<kSideA>::kAxialR[hex];
  }
  static int axial_to_hex(int board_side, int q, int r) {
    return board_side == kSideB ? Board<kSideB>::axial_to_hex(q, r)
                                : Board<kSideA>::axial_to_hex(q, r);
  }
  static int neighbor(int board_side, int hex, int dir) {
    return board_side == kSideB ? Board<kSideB>::neighbor(hex, dir)
                                : Board<kSideA>::neighbor(hex, dir);
  }

  static LandscapeBreakdown landscape_breakdown(
      int board_side, const std::array<std::int8_t, kMaxHexes>& tower_type);
  static void recompute_landscape_scores(State& s);
  static bool card_matches_at_pub(const State& s, int player, int card_id,
                                  int anchor_hex) {
    return card_matches_at(s, player, card_id, anchor_hex);
  }
};

extern template class HarmoniesMixRules<2>;

}  // namespace board_ai::harmonies
