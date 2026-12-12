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
#include "forestshuffle_state.h"

namespace board_ai::forestshuffle {

constexpr int kBeliefSamples = 128;

struct ForestShuffleBeliefSummary {
  int opp_hand_count = 0;
  int known_opp_count = 0;
  int unknown_opp_count = 0;
  int unseen_non_winter = 0;
  int deck_size = 0;
  int winter_revealed = 0;
  float prob_next_winter = 0.0f;
  std::array<float, kNumCardKinds> opp_kind_expected{};
  std::array<float, kNumCardKinds> deck_kind_expected{};
  std::array<int, kNumCardKinds> unseen_kind_count{};
};

class ForestShuffleBeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<ForestShuffleBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  ForestShuffleBeliefSummary summarize(const ForestShuffleData& d, int perspective) const;

  const std::array<int, kNumPlayers>& clearing_takes() const { return clearing_takes_; }
  const std::array<int, kNumPlayers>& deck_draws() const { return deck_draws_; }
  const std::array<int, kNumPlayers>& facedown_plays() const { return facedown_plays_; }
  const std::array<int, kNumPlayers>& paid_cards() const { return paid_cards_; }
  const std::array<std::array<int, kNumTags>, kNumPlayers>& paid_tags() const { return paid_tags_; }
  const std::array<std::array<int, kNumTreeSyms>, kNumPlayers>& paid_syms() const { return paid_syms_; }
  const std::array<std::array<int, kNumTags>, kNumPlayers>& taken_tags() const { return taken_tags_; }
  const std::array<std::array<int, kNumTreeSyms>, kNumPlayers>& taken_syms() const { return taken_syms_; }

 private:
  std::array<int, kNumPlayers> clearing_takes_{};
  std::array<int, kNumPlayers> deck_draws_{};
  std::array<int, kNumPlayers> facedown_plays_{};
  std::array<int, kNumPlayers> paid_cards_{};
  // Public perspective-invariant BGA hand-reading tells:
  // - paid_tags_/paid_syms_: negative theme signal (what opponent threw away into the clearing)
  // - taken_tags_/taken_syms_: positive theme signal (what opponent drafted from the clearing)
  std::array<std::array<int, kNumTags>, kNumPlayers> paid_tags_{};
  std::array<std::array<int, kNumTreeSyms>, kNumPlayers> paid_syms_{};
  std::array<std::array<int, kNumTags>, kNumPlayers> taken_tags_{};
  std::array<std::array<int, kNumTreeSyms>, kNumPlayers> taken_syms_{};

  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Autoregressive belief feature extractor over physical card IDs (kNumCards = 233, 1 opp).
// Winter cards (66, 67, 68) are always marked seen (pool[c] = 0).
class ForestShuffleBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kFeatureDim = 5 * kNumCardKinds + 128;  // 928 (FP16 8-aligned, 0 pad)
  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kNumCards; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumCards, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class ForestShuffleBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumCards; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::forestshuffle
