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
#include "swd_state.h"

namespace board_ai::sevenwondersduel {

constexpr int kSwdV2DivinityClasses = 15;    // 0..14: Divinities 1..15 (types 1..5; Gate #16 excluded)
constexpr int kSwdV2ConspiracyClasses = 16;  // 15..30: Conspiracies 1..16
constexpr int kSwdV2BeliefClasses = kSwdV2DivinityClasses + kSwdV2ConspiracyClasses;  // 31
constexpr int kSwdV2PantheonSegments = 6;    // Segments 0..5: Pantheon slots 0..5 (singleton 0 or 1)
constexpr int kSwdV2BeliefSegments = kSwdV2PantheonSegments + 1;  // 7 (+ segment 6 = opp conspiracies)
constexpr int kSwdV2BeliefSamples = 128;
constexpr int kSwdV2MaxEventHistory = 16;

enum class SwdV2PublicEventKind : int {
  kNone = 0,
  kConspire = 1,
  kCuriaConspire = 2,
  kPrepareConspiracy = 3,
  kTriggerConspiracy = 4,
  kRemnantTop = 5,
  kRemnantBottom = 6,
  kPassTriggerTurn = 7,
  kPlacePantheonSlot = 8,
  kActivateDivinity = 9,
  kBoxTokenPick = 10,       // Great Library / Enki / Espionage progress choice
  kDeckDivinityPick = 11,   // Divine Theater / Gate choice
  kObscurantismLock = 12,
};

struct SwdV2EventRecord {
  int step = 0;
  int actor = -1;
  int kind = 0;
  int slot_or_bucket = -1;   // Pantheon slot 0..5, sacrificed card age bucket 0..2, or divinity deck 1..5
  int revealed_id = -1;      // Publicly revealed material sub-id when applicable
  int actor_slot_cost = 0;   // Actor's base Pantheon cost on placed slot (3..8)
  int opp_slot_cost = 0;     // Opponent's base Pantheon cost on placed slot (3..8)
};

class SevenWondersDuelV2BeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<SevenWondersDuelV2BeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  bool get_conspiracy_marginals(int perspective, std::array<float, kSwdV2ConspiracyClasses>* out) const;
  bool get_pantheon_slot_marginals(
      int perspective, std::array<std::array<float, kSwdV2DivinityClasses>, 6>* out) const;

  int public_event_count() const { return public_event_count_; }
  const std::array<int, kPlayers>& conspire_counts() const { return conspire_counts_; }
  const std::array<int, kPlayers>& prepare_counts() const { return prepare_counts_; }
  const std::array<int, kPlayers>& myth_place_counts() const { return myth_place_counts_; }
  const std::array<int, kPlayers>& private_action_counts() const { return private_action_counts_; }
  const std::array<int, kPlayers>& trigger_counts() const { return trigger_counts_; }
  const std::array<int, kPlayers>& remnant_top_counts() const { return remnant_top_counts_; }
  const std::array<int, kPlayers>& remnant_bot_counts() const { return remnant_bot_counts_; }
  const std::array<int, kPlayers>& self_topdeck_pickups() const { return self_topdeck_pickups_; }
  const std::array<int, kPlayers>& drew_opp_topdeck_counts() const { return drew_opp_topdeck_counts_; }
  const std::array<int, kPlayers>& passed_trigger_turns() const { return passed_trigger_turns_; }
  const std::array<int, kPlayers>& box_pick_counts() const { return box_pick_counts_; }
  const std::array<int, kPlayers>& obscurantism_lock_counts() const { return obscurantism_lock_counts_; }
  const std::array<int, kPlayers>& private_box_pick_counts() const { return private_box_pick_counts_; }
  const std::array<int, kPlayers>& active_prepared_est() const { return active_prepared_est_; }
  const std::array<std::array<int, 3>, kPlayers>& prepare_by_age() const { return prepare_by_age_; }
  const std::array<int, kPlayers>& last_prepare_step() const { return last_prepare_step_; }
  const std::array<int, kPlayers>& last_conspire_step() const { return last_conspire_step_; }
  int topdeck_pending_owner() const { return topdeck_pending_owner_; }
  const std::array<int, 6>& pantheon_placer() const { return pantheon_placer_; }
  const std::array<int, 6>& pantheon_place_step() const { return pantheon_place_step_; }
  const std::deque<SwdV2EventRecord>& event_history(int player) const {
    return event_history_[static_cast<std::size_t>(player)];
  }

 private:
  static constexpr int kCtxNone = 0;
  static constexpr int kCtxObscurantism = 1;
  static constexpr int kCtxPrivateBoxPick = 2;

  int public_event_count_ = 0;
  std::array<int, kPlayers> conspire_counts_{};
  std::array<int, kPlayers> prepare_counts_{};
  std::array<int, kPlayers> myth_place_counts_{};
  std::array<int, kPlayers> private_action_counts_{};
  std::array<int, kPlayers> trigger_counts_{};
  std::array<int, kPlayers> remnant_top_counts_{};
  std::array<int, kPlayers> remnant_bot_counts_{};
  std::array<int, kPlayers> self_topdeck_pickups_{};
  std::array<int, kPlayers> drew_opp_topdeck_counts_{};
  std::array<int, kPlayers> passed_trigger_turns_{};
  std::array<int, kPlayers> box_pick_counts_{};
  std::array<int, kPlayers> obscurantism_lock_counts_{};
  std::array<int, kPlayers> private_box_pick_counts_{};
  std::array<int, kPlayers> active_prepared_est_{};
  std::array<int, kPlayers> just_prepared_step_{{-1, -1}};
  std::array<std::array<int, 3>, kPlayers> prepare_by_age_{};
  std::array<int, kPlayers> last_prepare_step_{{-1, -1}};
  std::array<int, kPlayers> last_conspire_step_{{-1, -1}};
  int topdeck_pending_owner_ = -1;
  bool curia_draft_seen_ = false;
  bool prev_was_wonder_sac_ = false;
  bool prev_was_consp_sac_ = false;
  int pending_sac_building_id_ = -1;
  int pending_progress_context_ = kCtxNone;
  bool in_bonus_build_ = false;
  bool in_curia_trigger_ = false;
  int last_actor_ = -1;
  std::array<int, 6> pantheon_placer_{};
  std::array<int, 6> pantheon_place_step_{{-1, -1, -1, -1, -1, -1}};
  std::array<std::deque<int>, kPlayers> prepared_steps_{};
  std::array<std::deque<SwdV2EventRecord>, kPlayers> event_history_{};

  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};


// Unified 4-Mode Token-Transformer autoregressive belief feature extractor:
//   56 tokens x 40 floats = 2240 floats (matches config/belief.json):
//     [0..14]  : 15 Divinity card tokens (Divinities 1..15; Gate #16 excluded)
//     [15..30] : 16 Conspiracy card tokens (Conspiracies 1..16)
//     [31]     : 1 Global 4-mode & board tempo context token
//     [32..33] : 2 Player summary tokens (observer me, opponent opp)
//     [34..39] : 6 Pantheon slot tokens (spaces 1..6: costs, subtype, placer, visibility)
//     [40]     : 1 Aggregate Pantheon & Agora behavioral tells summary token
//     [41..51] : 11 recent opponent tactical event tokens (k=0..10 most recent)
//     [52..55] : 4 recent observer tactical event tokens (k=0..3 most recent)
class SevenWondersDuelV2BeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kCardTokens = kSwdV2BeliefClasses;  // 31
  static constexpr int kNumTokens = 56;
  static constexpr int kTokenDim = 40;
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;  // 2240

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kSwdV2BeliefClasses; }
  BeliefSequenceLayout sequence_layout() const override {
    std::vector<int> groups(kSwdV2BeliefClasses, 5);
    for (int di = 0; di < kSwdV2DivinityClasses; ++di) groups[di] = di / 3;
    return {kSwdV2BeliefClasses, kSwdV2BeliefSegments, std::move(groups)};
  }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class SevenWondersDuelV2BeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kSwdV2BeliefClasses; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::sevenwondersduel
