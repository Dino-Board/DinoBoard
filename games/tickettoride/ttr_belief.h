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

constexpr int kBeliefSamples = 128;
constexpr int kBeliefHistLen = 24;
constexpr int kBeliefFeatureDim = 512;  // 90 + 90 + 108 + 180 + 26 + 18 = 512 (FP16 8-aligned, 0 pad)

struct TtrEventRecord {
  std::int8_t actor = -1;
  std::int8_t kind = 0;   // 1=faceup_draw, 2=blind_draw, 3=route_claimed, 4=tickets_drawn
  std::int8_t color = -1;
  std::int8_t route = -1;
  std::int8_t aux = 0;
};

struct TtrBeliefMemory {
  // Lower bound on each player's held cards of each color, derived purely from public face-up draws
  // minus public cards spent on route claims. Always <= truth hand_counts[p][c].
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> min_known_hand{};
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> faceup_taken{};
  std::array<std::array<std::int8_t, kNumCardTypes>, kNumPlayers> color_played{};
  std::array<std::int8_t, kNumPlayers> blind_draws{};
  std::array<std::int8_t, kNumPlayers> ticket_draws{};
  // Community ticket-reading public tells (100% perspective-invariant):
  // - first_route[p]: very first route claimed (often touches an initial destination city)
  // - last_ticket_draw_trains[p]: trains remaining when p last drew mid-game tickets (-1 if never)
  std::array<std::int8_t, kNumPlayers> first_route{-1, -1};
  std::array<std::int8_t, kNumPlayers> last_ticket_draw_trains{-1, -1};
  std::vector<TtrEventRecord> history;
};

// Perspective-invariant public event extractor (safe for both real moves and MCTS sim descent).
std::vector<PublicEvent> extract_events_ttr(const IGameState& before, ActionId action,
                                            const IGameState& after, int perspective);

class TicketToRideBeliefTracker final : public IBeliefTracker {
 public:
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
