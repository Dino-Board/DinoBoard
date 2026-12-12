#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "ttr_state.h"

namespace board_ai::tickettoride {

// True iff route r is unclaimed and (if it is a colored double route) its twin is also unclaimed.
bool is_route_open(const TicketToRideData& d, int r);

// Enumerates all legal payment actions (in [101, 149]) for player p claiming route r.
std::vector<ActionId> legal_payment_actions(const TicketToRideData& d, int p, int r);

// Minimum wilds needed for player p to claim route r (returns -1 if player cannot afford it).
int min_wilds_to_claim(const TicketToRideData& d, int p, int r);

// Minimum additional cards needed (0 if currently affordable; else deficit in cards).
int min_card_deficit(const TicketToRideData& d, int p, int r);

// True iff city_a and city_b are connected using only player p's claimed routes.
bool are_cities_connected(const TicketToRideData& d, int p, int city_a, int city_b);

// Exact longest continuous path (Longest Trail: vertices may repeat, edges may not) for player p.
int compute_longest_path(const TicketToRideData& d, int p);

// Dijkstra shortest remaining trains for player p to connect (city_a, city_b) using own edges (cost 0)
// and open routes (cost = length). Returns >= 999 if disconnected.
// If out_route_on_path is non-null, sets bits/flags for open routes along one shortest path.
// If forbidden_route >= 0, treats that open route as unavailable (for chokepoint/bridge detection).
int shortest_remaining_trains(const TicketToRideData& d, int p, int city_a, int city_b,
                              std::array<std::int8_t, kNumRoutes>* out_route_on_path = nullptr,
                              int forbidden_route = -1);

// Connected component IDs [0..kNumCities-1] under player p's claimed routes.
std::array<int, kNumCities> player_components(const TicketToRideData& d, int p);

class TicketToRideRules final : public IGameRules {
 public:
  bool validate_action(const IGameState& state, ActionId action) const override;
  std::vector<ActionId> legal_actions(const IGameState& state) const override;
  ActionId public_action(const IGameState& state_before, ActionId action) const override;

 protected:
  void do_action_fast_impl(IGameState& state, ActionId action,
                           std::mt19937_64& rng) const override;
  void undo_action_impl(IGameState& state, const UndoToken& token) const override;
};

}  // namespace board_ai::tickettoride
