#pragma once

#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "burgundy_state.h"

namespace board_ai::burgundy {

class BurgundyRules final : public IGameRules {
 public:
  BurgundyRules() = default;

  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;

  // Helpers exposed for encoder & heuristic (zero duplication of rule logic!)
  static bool can_place_tile_on_hex(const PlayerState& ps, int board_id, int tile_id, int hex);
  static int placement_workers_needed(const PlayerState& ps, int tile_id, int hex, int die_val, bool is_free);
  static int take_workers_needed(const PlayerState& ps, int depot, int die_val, bool is_free);
  static int sell_workers_needed(const PlayerState& ps, int goods_color, int die_val, bool is_free);
  static int preview_placement_immediate_vp(const BurgundyData& d, int seat, int tile_id, int hex);
  static int compute_endgame_knowledge_vp(const PlayerState& ps, bool is_1st_edition = false);
  static bool can_buy_tile_now(const BurgundyData& d, int seat);
  static bool can_buy_anything(const BurgundyData& d, int seat);

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;

 private:
  static void apply_action(BurgundyData& d, ActionId action, std::mt19937_64& rng);
  static void execute_place_tile(BurgundyData& d, int seat, int tile_id, int hex);
  static void execute_sell_goods(BurgundyData& d, int seat, int color);
  static void give_tile_to_storage(BurgundyData& d, int seat, int tile_id);
  static void resolve_ship_depot_pick(BurgundyData& d, int seat, int dep0, int dep1);
  static void finish_ship_bridge(BurgundyData& d, int seat);
  static void maybe_auto_end_turn(BurgundyData& d, std::mt19937_64& rng);
  static void advance_turn_or_round(BurgundyData& d, std::mt19937_64& rng);
  static void finalize_game(BurgundyData& d);
};

}  // namespace board_ai::burgundy
