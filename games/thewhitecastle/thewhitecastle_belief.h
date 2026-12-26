#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <vector>

#include "../../engine/core/belief_evaluator.h"
#include "../../engine/core/belief_feature_extractor.h"
#include "../../engine/core/belief_label_extractor.h"
#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/game_interfaces.h"
#include "thewhitecastle_state.h"

namespace board_ai::thewhitecastle {

inline constexpr int kTwcBeliefClasses = kNumBeliefCardClasses;   // 38
inline constexpr int kTwcBeliefGroups = kNumBeliefCardGroups;     // 6
inline constexpr int kTwcBeliefSegments = 16;
inline constexpr int kTwcBeliefSamples = 128;
inline constexpr int kTwcMaxEventHistory = 8;

enum class TwcPublicEventKind : int {
  kNone = 0,
  kDraftPick = 1,
  kPlaceDieRoom = 2,
  kPlaceDieOther = 3,
  kCourtierClimb = 4,
  kLightBlock = 5,
  kAnyLightBlock = 6,
  kSealConfirm = 7,
};

struct TwcPublicEventRecord {
  int step = 0;
  int actor = -1;
  int kind = 0;
  int arg0 = -1;
  int arg1 = -1;
};

// Autoregressive Token-Transformer belief tracker for The White Castle.
// Note: thewhitecastle_state.{h,cpp} already defines a stateless final stub
// `TheWhiteCastleBeliefTracker`; this tracker adds the 8-event public ring
// buffer and 128-world root sampling cache without modifying state files.
class TheWhiteCastleV2BeliefTracker final : public IBeliefTracker {
 public:
  void init(IGameState& state, int perspective, const AnyMap& payload) override;
  AnyMap pack_init_payload(const IGameState& gt_state, int perspective) const override;
  void observe_public_event(int actor, ActionId action,
                            const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer,
                        std::mt19937_64& rng) const override;
  void prepare_for_root(const IGameState& root_state, int root_player,
                        const IBeliefFeatureExtractor* extractor,
                        const IBeliefEvaluator* evaluator) override;
  std::unique_ptr<IBeliefTracker> clone() const override;
  AnyMap serialize() const override;

  int public_event_count() const noexcept { return public_event_count_; }
  const std::deque<TwcPublicEventRecord>& event_history() const noexcept {
    return event_history_;
  }
  bool has_cached_samples(int perspective, StateHash64 perspective_hash) const noexcept {
    return samples_ && !samples_->empty() &&
           samples_observer_ == perspective &&
           samples_state_ == perspective_hash;
  }
  int cached_sample_count() const noexcept {
    return samples_ ? static_cast<int>(samples_->size()) : 0;
  }
  bool get_segment_marginals(
      int perspective, int segment,
      std::array<float, kTwcBeliefClasses>* out) const;

 private:
  int public_event_count_ = 0;
  std::deque<TwcPublicEventRecord> event_history_{};

  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_{};
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Token-Transformer autoregressive belief feature extractor:
//   56 tokens x 40 floats = 2240 floats (zero hidden-state leakage):
//     [0..37]  : 38 Card tokens (static payoffs, group, exposure, unseen pool, 2P ♦ flag)
//     [38]     : 1 Global round / deck lengths / group unseen summary token
//     [39..43] : 5 Open Castle room card tokens (3 x 1F Steward, 2 x 2F Diplomat)
//     [44..47] : 4 Relative seat player summary tokens (hand card, lantern counts, resources)
//     [48..55] : 8 Recent public swap / draft / activation event tokens
class TheWhiteCastleBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kCardTokens = kTwcBeliefClasses;  // 38
  static constexpr int kNumTokens = 56;
  static constexpr int kTokenDim = 40;
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;  // 2240

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kTwcBeliefClasses; }
  BeliefSequenceLayout sequence_layout() const override {
    std::vector<int> groups(kTwcBeliefClasses, 0);
    for (int c = 0; c < kTwcBeliefClasses; ++c) {
      groups[static_cast<std::size_t>(c)] = static_cast<int>(belief_class_group(c));
    }
    return {kTwcBeliefClasses, kTwcBeliefSegments, std::move(groups)};
  }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

// Ground-truth label extractor matching BeliefSequenceLayout(38, 16, 6) and
// belief_train.py's sequence_nll binary pool/hand contract.
class TheWhiteCastleBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kTwcBeliefClasses; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::thewhitecastle
