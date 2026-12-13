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
#include "swd_state.h"

namespace board_ai::sevenwondersduel {

constexpr int kNumConspiracies = 16;
constexpr int kBeliefSamples = 128;

class SevenWondersDuelBeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<SevenWondersDuelBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  // Fill marginal probability estimates for the 16 conspiracies being held hidden by opponent.
  bool get_marginals(int perspective, std::array<float, kNumConspiracies>* out) const;

  int public_event_count() const { return public_event_count_; }
  const std::array<int, kPlayers>& conspire_counts() const { return conspire_counts_; }
  const std::array<int, kPlayers>& prepare_counts() const { return prepare_counts_; }
  const std::array<int, kPlayers>& myth_place_counts() const { return myth_place_counts_; }
  const std::array<int, kPlayers>& private_action_counts() const { return private_action_counts_; }
  const std::array<int, kPlayers>& trigger_counts() const { return trigger_counts_; }
  const std::array<int, kPlayers>& remnant_top_counts() const { return remnant_top_counts_; }
  const std::array<int, kPlayers>& remnant_bot_counts() const { return remnant_bot_counts_; }
  const std::array<int, kPlayers>& self_topdeck_pickups() const { return self_topdeck_pickups_; }
  const std::array<int, kPlayers>& passed_trigger_turns() const { return passed_trigger_turns_; }
  const std::array<std::array<int, 3>, kPlayers>& prepare_by_age() const { return prepare_by_age_; }
  const std::array<int, kPlayers>& last_prepare_step() const { return last_prepare_step_; }
  const std::array<int, kPlayers>& last_conspire_step() const { return last_conspire_step_; }
  const std::array<int, kPlayers>& last_top_deck_step() const { return last_top_deck_step_; }
  int topdeck_pending_owner() const { return topdeck_pending_owner_; }
  // 0 = unknown/Gate, 1 = placed by P0, 2 = placed by P1 (indexed by Pantheon slot 0..5)
  const std::array<int, 6>& pantheon_placer() const { return pantheon_placer_; }

 private:
  int public_event_count_ = 0;
  std::array<int, kPlayers> conspire_counts_{};
  std::array<int, kPlayers> prepare_counts_{};
  std::array<int, kPlayers> myth_place_counts_{};
  std::array<int, kPlayers> private_action_counts_{};
  std::array<int, kPlayers> trigger_counts_{};
  std::array<int, kPlayers> remnant_top_counts_{};
  std::array<int, kPlayers> remnant_bot_counts_{};
  std::array<int, kPlayers> self_topdeck_pickups_{};
  std::array<int, kPlayers> passed_trigger_turns_{};
  std::array<int, kPlayers> active_prepared_est_{};
  std::array<int, kPlayers> just_prepared_{};
  std::array<std::array<int, 3>, kPlayers> prepare_by_age_{};
  std::array<int, kPlayers> last_prepare_step_{{-1, -1}};
  std::array<int, kPlayers> last_conspire_step_{{-1, -1}};
  std::array<int, kPlayers> last_top_deck_step_{{-1, -1}};
  int topdeck_pending_owner_ = -1;
  bool curia_draft_seen_ = false;
  bool prev_was_wonder_sac_ = false;
  std::array<int, 6> pantheon_placer_{};

  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Autoregressive belief feature extractor over the 16 Agora Conspiracy cards (1 opponent segment).
class SevenWondersDuelBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kFeatureDim = 192;
  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kNumConspiracies; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumConspiracies, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class SevenWondersDuelBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumConspiracies; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::sevenwondersduel
