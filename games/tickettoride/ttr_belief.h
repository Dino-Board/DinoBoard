#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "../../engine/core/belief_evaluator.h"
#include "../../engine/core/belief_feature_extractor.h"
#include "../../engine/core/belief_label_extractor.h"
#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/game_interfaces.h"
#include "ttr_state.h"

namespace board_ai::tickettoride {

constexpr int kBeliefSamples = 64;
constexpr int kBeliefHistLen = 28;
constexpr int kBeliefOppChainLen = 12;
constexpr int kBeliefPlayerHistLen = 16;
constexpr int kBeliefNumTokens = 96;
constexpr int kBeliefTokenDim = 48;
constexpr int kBeliefFeatureDim = kBeliefNumTokens * kBeliefTokenDim;  // 4608

struct TtrEventRecord {
  std::int8_t actor = -1;
  // 1=faceup_draw, 2=blind_draw, 3=route_claimed, 4=tickets_drawn, 5=tickets_kept
  std::int8_t kind = 0;
  std::int8_t color = -1;
  std::int8_t route = -1;
  std::int8_t aux = 0;
  std::int8_t wilds_spent = 0;
  std::int8_t is_gray = 0;
  std::int16_t mask = 0;  // 9-bit passed face-up mask (draws) or trains_left (tickets_kept)
  std::int16_t ply = 0;
};

struct TtrBeliefMemory {
  // Exact lower bound on each player's held cards of each color, derived purely from public
  // face-up draws minus public cards spent on route claims. Always <= truth hand_counts[p][c].
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> min_known_hand{};
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> faceup_taken{};
  // Count of times player p passed up an available face-up color c (reset when p takes or claims colored c).
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> faceup_passed{};
  // Tiered pass signals: weak = passed while taking another face-up card; strong = blind draw over visible c.
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> faceup_passed_weak{};
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> faceup_passed_strong{};
  // Cards spent on colored routes (0..7) + wilds spent (8). Gray-route color dumps go to gray_color_dumped.
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> color_played{};
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> gray_color_dumped{};

  // Public perspective-invariant upper bound on cards of each type remaining in train_deck
  // (exact conservation across reshuffles and Three-Locomotive market wipes).
  std::array<std::int8_t, kNumCardTypes> deck_supply_cap{12, 12, 12, 12, 12, 12, 12, 12, 14};

  // Strong negative signals from wild-supplemented route claims:
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> has_wild_exhaust{};
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> draws_since_wild_exhaust{};
  std::array<std::int8_t, kNumPlayers> has_gray_wild_cap{0, 0};
  std::array<std::int8_t, kNumPlayers> gray_wild_max_col{0, 0};
  std::array<std::int8_t, kNumPlayers> draws_since_gray_wild{0, 0};

  std::array<std::int8_t, kNumPlayers> blind_draws{};
  std::array<std::int8_t, kNumPlayers> ticket_draws{};
  // Consecutive card draws since p last claimed a route (hoarding / 6-train rush tell).
  std::array<std::int8_t, kNumPlayers> hoard_draws{};

  // Permanent milestone slots (100% perspective-invariant):
  std::array<std::int8_t, kNumPlayers> init_tickets_kept{0, 0};     // 2 or 3 after init phase
  std::array<std::int8_t, kNumPlayers> mid_tickets_kept{0, 0};      // cumulative midgame kept
  std::array<std::int8_t, kNumPlayers> mid_tickets_rejected{0, 0};  // cumulative midgame rejected
  std::array<std::int8_t, kNumPlayers> last_tickets_kept{0, 0};     // 1..3 on most recent keep
  std::array<std::int8_t, kNumPlayers> first_route{-1, -1};
  std::array<std::int16_t, kNumPlayers> first_route_ply{-1, -1};
  std::array<std::int8_t, kNumPlayers> first_route_pay_col{-1, -1};
  std::array<std::int8_t, kNumPlayers> first_route_wilds{0, 0};
  std::array<std::int8_t, kNumPlayers> first_route_is_gray{0, 0};
  std::array<std::int8_t, kNumPlayers> second_route{-1, -1};
  std::array<std::int16_t, kNumPlayers> second_route_ply{-1, -1};
  std::array<std::int8_t, kNumPlayers> second_route_pay_col{-1, -1};
  std::array<std::int8_t, kNumPlayers> second_route_wilds{0, 0};
  std::array<std::int8_t, kNumPlayers> second_route_is_gray{0, 0};
  std::array<std::int8_t, kNumPlayers> first_mid_ticket_draw_trains{-1, -1};
  std::array<std::int16_t, kNumPlayers> first_mid_ticket_ply{-1, -1};
  std::array<std::int8_t, kNumPlayers> first_mid_ticket_kept{0, 0};
  std::array<std::int8_t, kNumPlayers> first_mid_ticket_dealt{0, 0};
  std::array<std::int32_t, kNumPlayers> first_mid_ticket_free_mask{0, 0};
  std::array<std::int8_t, kNumPlayers> last_ticket_draw_trains{-1, -1};
  std::array<std::int16_t, kNumPlayers> last_mid_ticket_ply{-1, -1};
  std::array<std::int8_t, kNumPlayers> last_mid_ticket_kept{0, 0};
  std::array<std::int8_t, kNumPlayers> last_mid_ticket_dealt{0, 0};
  std::array<std::int32_t, kNumPlayers> last_mid_ticket_free_mask{0, 0};
  // Routes claimed by p AFTER p has drawn mid-game tickets at least once (pivot corridor tell!).
  std::array<std::array<std::int8_t, kNumRoutes>, kNumPlayers> post_ticket_route{};
  // Last ply each player claimed a route touching city u (-1 if never).
  std::array<std::array<std::int16_t, kNumCities>, kNumPlayers> last_claim_ply{};

  // Per-player bucketed action history (up to 16 most recent draws/claims/keeps per player).
  std::array<std::array<TtrEventRecord, kBeliefPlayerHistLen>, kNumPlayers> opp_history{};
  std::array<std::int8_t, kNumPlayers> opp_history_len{0, 0};

  std::vector<TtrEventRecord> history;
};

struct TtrCardSupplySummary {
  std::array<int, kNumCardTypes> my_hand{};
  std::array<int, kNumCardTypes> unseen_cards{};
  std::array<int, kNumCardTypes> unknown_cards{};
  std::array<int, kNumCardTypes> effective_deck_cap{};
  std::array<int, kNumCardTypes> guaranteed_opp_cards{};
  int total_unknown_cards = 0;
  int known_opp_sum = 0;
};

// Shared exact card-counting helper (also used by ttr_encoder.cpp): combines observer's hand,
// public face-up/discard piles, min_known_hand, and cross-reshuffle deck_supply_cap.
TtrCardSupplySummary compute_card_supply_summary(const TicketToRideData& d, int observer,
                                                 const TtrBeliefMemory* mem);

// True for tickets known by `observer` NOT to be held in opponent's `player_tickets[opp]`:
//   - held by observer, OR currently offered to observer, OR rejected by observer and still
//     deterministically buried inside the FIFO ticket_deck (`buried_above[observer][t] >= 0`),
//     OR just popped into opponent's `offered_tickets[opp]` (`buried_above[observer][t] == -2`).
std::array<bool, kNumTickets> compute_unavailable_for_opp(const TicketToRideData& d, int observer);

// Perspective-invariant public event extractor (safe for both real moves and MCTS sim descent).
std::vector<PublicEvent> extract_events_ttr(const IGameState& before, ActionId action,
                                            const IGameState& after, int perspective);

class TicketToRideBeliefTracker final : public IBeliefTracker {
 public:
  TicketToRideBeliefTracker() {
    for (auto& row : mem_.last_claim_ply) row.fill(-1);
  }
  void init(IGameState& state, int perspective, const AnyMap& payload) override;
  AnyMap pack_init_payload(const IGameState& gt_state, int perspective) const override;
  void observe_public_event(int actor, ActionId action,
                            const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer, std::mt19937_64& rng) const override;
  void prepare_for_root(const IGameState& root_state, int root_player,
                        const IBeliefFeatureExtractor* extractor,
                        const IBeliefEvaluator* evaluator) override;
  std::unique_ptr<IBeliefTracker> clone() const override {
    return std::make_unique<TicketToRideBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  const TtrBeliefMemory& memory() const { return mem_; }

 private:
  TtrBeliefMemory mem_;
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Autoregressive belief network over opponent's held destination tickets (30 distinct tickets, 1 opp).
class TicketToRideBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  int feature_dim() const override { return kBeliefFeatureDim; }
  int output_logit_count() const override { return kNumTickets; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumTickets, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class TicketToRideBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumTickets; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::tickettoride
