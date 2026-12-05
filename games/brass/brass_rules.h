#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "brass_state.h"

namespace board_ai::brass {

// Fast bitmask graph helpers (27 locations fit cleanly in uint32_t).
std::uint32_t connected_mask(const BrassData& d, std::uint32_t origins_mask);
std::array<std::int8_t, kNumLocations> distances_from(const BrassData& d, std::uint32_t origins_mask);
bool is_connected_to_merchant(const BrassData& d, std::uint32_t origins_mask);
std::uint32_t player_network_mask(const BrassData& d, int p);
std::uint64_t buildable_links_mask(const BrassData& d, int p);
int link_icons_at(const BrassData& d, int loc, bool include_unflipped = false);

// Resource feasibility & minimum monetary cost helpers.
int min_coal_cost(const BrassData& d, std::uint32_t origins_mask, int need);
int min_iron_cost(const BrassData& d, int need);
bool has_beer_for_rail_link(const BrassData& d, int p, int link_id);
bool has_beer_for_sale(const BrassData& d, int p, int town, int mslot, int need);

// Slot/action legality helpers.
bool can_build_slot_ind(const BrassData& d, int p, int card_kind, int slot, int ind, bool card_already_discarded = false);
bool can_sell_tile_to_merchant(const BrassData& d, int p, int slot, int mslot);

// Public event extraction for BrassBeliefTracker (perspective-agnostic).
std::vector<PublicEvent> extract_events_brass(const IGameState& before, ActionId action,
                                              const IGameState& after, int perspective);

class BrassRules final : public IGameRules {
 public:
  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  void legal_actions_into(const IGameState& state, std::vector<ActionId>* out_actions) const;
  void apply_action(IGameState& state, ActionId action) const;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action, std::mt19937_64& rng) const override;
  UndoToken do_action_deterministic_impl(IGameState& state, ActionId action) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

}  // namespace board_ai::brass
