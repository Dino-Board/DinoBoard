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
#include "brass_state.h"

namespace board_ai::brass {

constexpr int kBeliefSamples = 128;
constexpr int kBeliefHistLen = 24;

// Publicly derived unseen pool + opponent hidden non-wild hand count for `observer`.
struct HiddenInfo {
  std::array<bool, kDeckSize> seen{};  // true if card c (0..39) is in public_discard or observer's hand
  int opp_hidden_count = 0;            // opponent's non-wild hidden hand size
  int deck_size = 0;
  int face_down_count = 0;             // 2 in Canal Era, 0 in Rail Era
};

HiddenInfo compute_hidden_info(const BrassState& state, int observer);

class BrassBeliefTracker final : public IBeliefTracker {
 public:
  struct ActionRecord {
    std::int8_t actor = -1;
    std::int8_t round = 0;
    std::int8_t action_kind = -1;
    std::int8_t card_kind = -1;
    std::int8_t target_loc = -1;
    std::int8_t target_ind = -1;
    std::int8_t in_network = 0;
    std::int8_t money_before = 0;
  };

  struct EraMemory {
    std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> fuel_discarded{};
    std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> build_played{};
    std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers> scout_discarded{};
    std::array<std::array<std::int8_t, kNumTowns>, kNumPlayers> missed_build_opp{};
    std::array<std::array<std::int8_t, kNumTowns>, kNumPlayers> link_reached_unbuilt{};
    std::array<std::array<std::int8_t, kNumTowns>, kNumPlayers> off_net_builds{};
    std::vector<ActionRecord> history;
  };

  void init(IGameState& state, int perspective, const AnyMap& payload) override;
  AnyMap pack_init_payload(const IGameState& gt_state, int perspective) const override;
  void observe_public_event(int actor, ActionId action, const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer, std::mt19937_64& rng) const override;
  void prepare_for_root(const IGameState& root_state, int root_player, const IBeliefFeatureExtractor* extractor,
                        const IBeliefEvaluator* evaluator) override;
  std::unique_ptr<IBeliefTracker> clone() const override {
    return std::make_unique<BrassBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  const EraMemory& memory() const { return mem_; }

 private:
  EraMemory mem_;
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

class BrassBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kCardKindFeats = 6;
  static constexpr int kTownFeats = 4;
  static constexpr int kIndFeats = 5;
  static constexpr int kHistFeats = 8;
  static constexpr int kGlobalScalars = 20;
  static constexpr int kFeatureDim =
      2 * kDeckSize + kNumCardKinds * kCardKindFeats + kNumTowns * kTownFeats +
      kNumIndustries * kIndFeats + kBeliefHistLen * kHistFeats + kGlobalScalars;  // 530

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kDeckSize; }
  BeliefSequenceLayout sequence_layout() const override { return {kDeckSize, 1}; }
  void extract(const IGameState& masked_state, int perspective_player, const IBeliefTracker* tracker,
               std::vector<float>* out) const override;
};

class BrassBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kDeckSize; }
  void extract(const IGameState& truth_state, int observer, std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining, std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::brass
