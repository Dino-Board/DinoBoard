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

constexpr int kBeliefSamples = 128;
constexpr int kV1BeliefFeatureDim = 512;  // 64-aligned for FP16 Tensor Cores
constexpr int kBeliefNumTokens = 96;
constexpr int kBeliefTokenDim = 64;
constexpr int kBeliefFeatureDim = kBeliefNumTokens * kBeliefTokenDim;  // 6144, 64-aligned for FP16 Tensor Cores
constexpr int kMaxRecentEvents = 16;

struct SeaSaltEventRecord {
  std::int8_t actor = -1;
  std::int8_t kind = 0;  // 1=draw_deck,2=take_top,3=discard_drawn,4=play_duo,5=play_trio,6=place_shield,7=crab_take,8=steal_random,9=swap_cards,10=steal_duo,11=angelfish,12=call_stop,13=call_lc
  std::int8_t arg0 = -1;
  std::int8_t arg1 = -1;
  std::int16_t ply = 0;
};

struct SeaSaltBeliefMemory {
  // Strict perspective-invariant lower bound on each player's held cards of each archetype:
  // 0 <= min_known_hand[p][a] <= truth.hand_counts[p][a] at every ply.
  std::array<std::array<std::int8_t, kNumArchetypes>, kNumPlayers> min_known_hand{};
  // Historical cards discarded onto each pile this round minus cards known popped from top.
  std::array<std::array<std::int8_t, kNumArchetypes>, 2> pile_seen_counts{};
  // Exact bottom-to-top LIFO discard stack per pile (0..53 = known archetype, -1 = unknown buried).
  std::array<std::vector<std::int8_t>, 2> pile_stack{};
  // Per-pile unresolved buried Crab deduction pool and actor tracking.
  std::array<std::array<std::int8_t, kNumArchetypes>, 2> crab_uncertain_pool{};
  std::array<std::int8_t, 2> crab_missing_count{0, 0};
  std::array<std::int8_t, 2> crab_last_actor{-1, -1};
  std::array<bool, 2> crab_actor_clean{false, false};
  // Recent public events ring buffer (oldest at index 0, newest at back, max kMaxRecentEvents).
  std::vector<SeaSaltEventRecord> recent_events;
  // Public behavioral color & kind tells per player in the current round.
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> discard_color_counts{};
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> take_color_counts{};
  std::array<std::array<std::int8_t, kNumColors>, kNumPlayers> pass_top_color_counts{};
  std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> take_kind_counts{};
  std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> discard_kind_counts{};
  std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> pass_top_kind_counts{};

  int second_from_top(int pile) const {
    if (pile < 0 || pile > 1) return -1;
    const auto& s = pile_stack[static_cast<std::size_t>(pile)];
    return (s.size() >= 2) ? static_cast<int>(s[s.size() - 2]) : -1;
  }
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

// V1 flat 512-dim belief extractor preserved for `"seasalt_v1"` compatibility.
class SeaSaltV1BeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  int feature_dim() const override { return kV1BeliefFeatureDim; }
  int output_logit_count() const override { return kNumCards; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumCards, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

// V2 TokenTransformer autoregressive belief network (96 tokens x 64 dims = 6144).
class SeaSaltBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  int feature_dim() const override { return kBeliefFeatureDim; }
  int output_logit_count() const override { return kNumCards; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumCards, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

// Viz-safe constrained analytic expectation summary for PV belief token & MCTS.
struct SeaSaltAnalyticBeliefSummary {
  std::array<float, kNumArchetypes> opp_expected_arch{};
  std::array<float, kNumArchetypes> deck_expected_arch{};
  std::array<float, kNumColors> opp_expected_color{};
};

SeaSaltAnalyticBeliefSummary compute_analytic_belief_summary(
    const SeaSaltState& masked_st, int observer, const SeaSaltBeliefMemory* mem);

std::array<int, kNumArchetypes> effective_min_opp_hand(const SeaSaltState& st, int observer,
                                                       const SeaSaltBeliefMemory* mem);

class SeaSaltBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumCards; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::seasalt
