#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "brasslancashire_state.h"

namespace board_ai::brasslancashire {

// ---- Graph, connectivity, and resource helpers (25 locations fit in uint32_t) ----------------
template <int NPlayers>
std::uint32_t connected_mask(const BrassLancashireData<NPlayers>& d,
                             std::uint32_t origins_mask,
                             int extra_link = -1,
                             int extra_link2 = -1);

template <int NPlayers>
std::array<std::int8_t, kNumLocations> distances_from(const BrassLancashireData<NPlayers>& d,
                                                      std::uint32_t origins_mask,
                                                      int extra_link = -1,
                                                      int extra_link2 = -1);

template <int NPlayers>
bool is_trade_location(const BrassLancashireData<NPlayers>& d, int loc);

template <int NPlayers>
bool is_trade_connected(const BrassLancashireData<NPlayers>& d,
                        std::uint32_t origins_mask,
                        int extra_link = -1,
                        int extra_link2 = -1);

template <int NPlayers>
std::uint32_t player_network_mask(const BrassLancashireData<NPlayers>& d, int p);

template <int NPlayers>
std::uint64_t buildable_links_mask(const BrassLancashireData<NPlayers>& d, int p);

template <int NPlayers>
std::uint64_t buildable_second_rail_links_mask(const BrassLancashireData<NPlayers>& d, int p);

template <int NPlayers>
int link_icons_at(const BrassLancashireData<NPlayers>& d, int loc, bool include_unflipped = false);

template <int NPlayers>
bool loans_allowed(const BrassLancashireData<NPlayers>& d);

template <int NPlayers>
int cubes_everywhere(const BrassLancashireData<NPlayers>& d, int ind);

template <int NPlayers>
std::uint64_t closest_coal_mines_mask(const BrassLancashireData<NPlayers>& d,
                                      std::uint32_t origins_mask,
                                      int extra_link = -1,
                                      int extra_link2 = -1);

template <int NPlayers>
std::uint64_t available_iron_works_mask(const BrassLancashireData<NPlayers>& d);

// Returns minimum monetary cost to acquire `need` coal (-1 if unreachable and no trade connection).
template <int NPlayers>
int min_coal_cost(const BrassLancashireData<NPlayers>& d,
                  std::uint32_t origins_mask,
                  int need,
                  int extra_link = -1,
                  int extra_link2 = -1);

// Returns minimum monetary cost to acquire `need` iron (always >= 0).
template <int NPlayers>
int min_iron_cost(const BrassLancashireData<NPlayers>& d, int need);

// ---- Slot & action legality helpers ----------------------------------------------------------
template <int NPlayers>
int canonical_empty_slot_for(const BrassLancashireData<NPlayers>& d, int city, int ind);

template <int NPlayers>
int build_cost_total(const BrassLancashireData<NPlayers>& d, int p, int slot, int ind);

template <int NPlayers>
bool can_build_slot_ind(const BrassLancashireData<NPlayers>& d,
                        int p,
                        int card_type,
                        int slot,
                        int ind,
                        bool is_double = false,
                        bool card_already_discarded = false);

template <int NPlayers>
bool can_build_with_card(const BrassLancashireData<NPlayers>& d,
                         int p,
                         int card_type,
                         bool card_already_discarded = false);

template <int NPlayers>
bool can_double_build(const BrassLancashireData<NPlayers>& d, int p);

template <int NPlayers>
bool can_develop_any(const BrassLancashireData<NPlayers>& d, int p);

template <int NPlayers>
bool can_sell_mill_to_port(const BrassLancashireData<NPlayers>& d, int p, int mill_slot, int port_slot);

template <int NPlayers>
bool can_sell_mill_to_dcm(const BrassLancashireData<NPlayers>& d, int p, int mill_slot);

template <int NPlayers>
bool can_sell_mill(const BrassLancashireData<NPlayers>& d, int p, int mill_slot);

template <int NPlayers>
bool can_sell_any(const BrassLancashireData<NPlayers>& d, int p);

// ---- Public Event Extractor, External Loader, Serializer & Action Descriptor ----------------
template <int NPlayers>
std::vector<PublicEvent> extract_events_brasslancashire(const IGameState& before,
                                                       ActionId action,
                                                       const IGameState& after,
                                                       int perspective = -1);

template <int NPlayers>
void load_external_state_brasslancashire(IGameState& state, const std::string& payload);

template <int NPlayers>
AnyMap serialize_brasslancashire_state(const IGameState& state);

template <int NPlayers>
AnyMap serialize_brasslancashire_state_for_viewer(const IGameState& state, int viewer);

template <int NPlayers>
AnyMap describe_brasslancashire_action(ActionId action);

template <int NPlayers>
AnyMap describe_brasslancashire_action_in_state(const IGameState& state, ActionId action);

// ---- Rules Engine ----------------------------------------------------------------------------
template <int NPlayers>
class BrassLancashireRules final : public IGameRules {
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

}  // namespace board_ai::brasslancashire
