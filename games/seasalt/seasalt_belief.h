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
#include "seasalt_state.h"

namespace board_ai::seasalt {

constexpr int kBeliefSamples = 64;
constexpr int kBeliefFeatureDim = 512;  // 64-aligned for FP16 Tensor Cores

struct SeaSaltBeliefMemory {
  // Strict perspective-invariant lower bound on each player's held cards of each archetype:
  // 0 <= min_known_hand[p][a] <= truth.hand_counts[p][a] at every ply.
  std::array<std::array<std::int8_t, kNumArchetypes>, kNumPlayers> min_known_hand{};
  // Historical cards discarded onto each pile this round minus cards known popped from top.
  std::array<std::array<std::int8_t, kNumArchetypes>, 2> pile_seen_counts{};
  // Public behavioral color & kind tells per player in the current round.
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> discard_color_counts{};
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> take_color_counts{};
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> pass_top_color_counts{};
  std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> take_kind_counts{};
  std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> discard_kind_counts{};
  std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> pass_top_kind_counts{};
};

std::vector<PublicEvent> extract_events_seasalt(const IGameState& before, ActionId action,
                                                const IGameState& after, int perspective);

class SeaSaltBeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<SeaSaltBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  const SeaSaltBeliefMemory& memory() const { return mem_; }

 private:
  bool try_sample_world(SeaSaltState& st, int observer, bool use_neural_samples,
                        std::mt19937_64& rng) const;

  SeaSaltBeliefMemory mem_;
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Autoregressive belief network over the 66 canonical physical cards (1 opponent segment).
class SeaSaltBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  int feature_dim() const override { return kBeliefFeatureDim; }
  int output_logit_count() const override { return kNumCards; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumCards, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class SeaSaltBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumCards; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::seasalt
