#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "ttr_data.h"

namespace board_ai::tickettoride {

struct TicketToRideData {
  // Public control & phase fields.
  int current_player = 0;
  int winner = -1;
  std::int8_t terminal = 0;
  int ply = 0;
  std::int8_t phase = kPhaseInitTickets;
  std::int8_t first_player = -1;  // -1 during kPhaseInitTickets; randomly decided after both commit!
  std::array<std::int8_t, kNumPlayers> acts_mask{1, 1};
  std::int8_t pending_route = -1;
  std::int8_t pending_ticket_count = 0;
  std::int8_t final_turns_left = -1;  // -1 = normal play; 2 -> 1 -> 0 terminal
  std::int8_t consecutive_passes = 0;

  // Public board & shared card supply.
  std::array<std::int8_t, kNumRoutes> route_owner{};      // -1 unclaimed, 0 or 1 owner
  std::array<std::int8_t, kNumCardTypes> face_up_counts{};  // multiset of face-up cards (sum <= 5)
  std::array<std::int8_t, kNumCardTypes> discard_counts{};  // public train car discard counts
  std::int8_t train_deck_size = 0;
  std::int8_t ticket_deck_size = 0;

  // Public per-player summary.
  std::array<std::int8_t, kNumPlayers> trains_left{kInitialTrains, kInitialTrains};
  std::array<int, kNumPlayers> route_vp{0, 0};
  std::array<int, kNumPlayers> final_vp{0, 0};
  std::array<int, kNumPlayers> ticket_vp{0, 0};
  std::array<int, kNumPlayers> longest_bonus_vp{0, 0};
  std::array<std::int8_t, kNumPlayers> hand_count{0, 0};
  std::array<std::int8_t, kNumPlayers> ticket_count{0, 0};

  // Owner-only private fields (masked to kPlaceholderInt8 for opponents).
  std::array<std::int8_t, kNumPlayers> pending_commits{0, 0};  // 0 = uncommitted sentinel; 3/5/6/7 in init phase
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> hand_counts{};
  std::array<std::array<std::int8_t, 3>, kNumPlayers> offered_tickets{};
  std::array<std::array<std::int8_t, kNumTickets>, kNumPlayers> player_tickets{};
  // Exact count of cards strictly above rejected ticket t in FIFO ticket_deck, or positional
  // status (-1=unknown, -2=in opp offered_tickets, -3=100% in opp hand, -4=opp hand or deck bottom).
  std::array<std::array<std::int8_t, kNumTickets>, kNumPlayers> buried_above{};

  // All-hidden physical decks (top of deck is index [size - 1]; bottom is index 0).
  std::array<std::int8_t, kTrainDeckSize> train_deck{};
  std::array<std::int8_t, kNumTickets> ticket_deck{};

  // Non-schema test-only hook (always -1 in normal play; set only by external_state_loader
  // for deterministic differential testing of BGA turn-order randomization).
  std::int8_t forced_first_player = -1;

  int face_up_total() const {
    int s = 0;
    for (int c = 0; c < kNumCardTypes; ++c) s += face_up_counts[static_cast<std::size_t>(c)];
    return s;
  }

  int discard_total() const {
    int s = 0;
    for (int c = 0; c < kNumCardTypes; ++c) s += discard_counts[static_cast<std::size_t>(c)];
    return s;
  }

  int offered_count(int p) const {
    int cnt = 0;
    for (int i = 0; i < 3; ++i) {
      if (offered_tickets[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)] >= 0) ++cnt;
    }
    return cnt;
  }
};

// Shared deck/face-up helper used by both state reset and rules.
void refill_face_up(TicketToRideData& d, std::mt19937_64& rng);
int draw_one_train_card(TicketToRideData& d, std::mt19937_64& rng);

class TicketToRideState final : public CloneableState<TicketToRideState> {
 public:
  TicketToRideData data;

  TicketToRideState();

  static const viz::VisibilitySchema& schema();

  void reset_with_seed(std::uint64_t seed) override;

  // Deterministic setup for external differential testing (exact deck orders + forced first player).
  void reset_from_setup(const std::array<std::int8_t, kTrainDeckSize>& train_deck_order,
                        const std::array<std::int8_t, kNumTickets>& ticket_deck_order,
                        int forced_first_player, std::uint64_t reshuffle_seed);

  StateHash64 state_hash() const override;
  void hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const override;
  void hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                       int perspective) const override;
  void mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) override;
  void mask_field_bulk(viz::FieldId fid, const viz::VizTensor& v, int perspective) override;
  std::any read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const override;
  void write_field_slot(viz::FieldId fid, const std::vector<int>& idx,
                        const std::any& value) override;
  const viz::VisibilitySchema& schema_ref() const override { return schema(); }

  // Simultaneous two-stage cursor scan during kPhaseInitTickets (see 6nimmit recipe).
  int current_player() const override {
    const auto& d = data;
    if (d.phase == kPhaseInitTickets) {
      const int cur = d.current_player;
      if (cur >= 0 && cur < kNumPlayers && d.acts_mask[static_cast<std::size_t>(cur)] &&
          d.pending_commits[static_cast<std::size_t>(cur)] == 0) {
        return cur;
      }
      for (int p = 0; p < kNumPlayers; ++p) {
        if (d.acts_mask[static_cast<std::size_t>(p)] &&
            d.pending_commits[static_cast<std::size_t>(p)] == 0) {
          return p;
        }
      }
    }
    return d.current_player;
  }

  bool is_terminal() const override { return data.terminal != 0; }
  int num_players() const override { return kNumPlayers; }
  int winner() const override { return data.winner; }
};

}  // namespace board_ai::tickettoride
