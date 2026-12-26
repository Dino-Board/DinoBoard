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
#include "tm_data.h"
#include "tm_state.h"

namespace board_ai::terraformingmars {

inline constexpr int kBeliefSamples = 128;
inline constexpr int kMaxHistoryGens = 8;
inline constexpr int kMaxSuspectCards = 32;

struct SuspectCardInfo {
  int card_id = -1;
  float prob = 0.0f;
  int age_gens = 0;
  bool known_exact = false;
  bool req_met_now = false;
  int req_steps_away = 0;
  bool can_play_now = false;
  bool threat_plant = false;
  bool threat_attack = false;
  bool threat_tile = false;
  bool threat_mult = false;
  bool threat_clock = false;
};

struct UnseenPoolSummary {
  int unseen_total_size = 0;
  int unseen_deck_size = 0;
  int known_discard_size = 0;
  int unseen_events = 0;
  int unseen_active = 0;
  int unseen_automated = 0;
  int unseen_temp_cards = 0;
  int unseen_oxy_cards = 0;
  int unseen_ocean_cards = 0;
  int unseen_city_cards = 0;
  int unseen_plant_attack_cards = 0;
  int unseen_high_space_cards = 0;
  std::array<int, kNumTags> unseen_tag_counts{};
  std::array<float, kNumTags> unseen_tag_density{};
};

struct GenBehaviorRecord {
  std::int16_t gen = 0;
  std::int16_t cards_bought = 0;
  std::int16_t patents_sold = 0;
  std::int16_t cards_played = 0;
  std::int16_t cards_drawn = 0;
  std::int16_t passed_mc = 0;
  std::int16_t passed_steel = 0;
  std::int16_t passed_titanium = 0;
  std::int16_t passed_plants = 0;
  std::int16_t passed_heat = 0;
  std::int16_t milestones_claimed = 0;
  std::int16_t awards_funded = 0;
  std::int16_t terraform_steps = 0;
  std::int8_t valid = 0;
};

struct TMCardCohort {
  std::int16_t gen = 1;
  std::int16_t rem_k = 0;
  std::int16_t rem_m = 0;
  std::int8_t has_blind_u = 0;
  std::int8_t unbought_in_discard = 1;
  std::array<std::uint8_t, kNumProjectCards> cards{};
};

struct TMPublicMemory {
  int reshuffle_count = 0;
  int current_gen = 1;
  int current_phase = 0;
  bool research_active = false;
  bool prelude_hand_tracked = false;
  std::array<int, kNumPlayers> preludes_used_from_hand{};
  std::array<int, kNumPlayers> research_pack_size{};
  std::array<int, kNumPlayers> research_hand_before{};
  std::array<int, kNumPlayers> setup_kept_count{};
  std::array<int, kNumPlayers> total_cards_bought{};
  std::array<int, kNumPlayers> total_patents_sold{};
  std::array<int, kNumPlayers> total_blind_draws{};
  std::array<int, kNumPlayers> total_blind_discards{};
  std::array<int, kNumPlayers> total_cards_played{};
  std::array<std::array<std::uint8_t, kNumProjectCards>, kNumPlayers> known_hand{};
  std::array<std::uint8_t, kNumProjectCards> known_discard{};
  std::array<std::vector<TMCardCohort>, kNumPlayers> cohorts{};
  std::array<std::array<GenBehaviorRecord, kMaxHistoryGens>, kNumPlayers> behavior_history{};
  std::array<int, kNumPlayers> behavior_count{};
};

// Perspective-invariant public event extractor for install_event_protocol.
std::vector<PublicEvent> extract_events_tm(const IGameState& before, ActionId action,
                                           const IGameState& after, int perspective);

class TMBeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<TMBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  // Read-only query helpers for TMTokenEncoder.
  void get_opp_suspect_cards(const TMState& masked_state, int observer,
                             std::vector<SuspectCardInfo>* out) const;
  void get_unseen_pool_summary(const TMState& masked_state, int observer,
                               UnseenPoolSummary* out) const;
  const std::array<GenBehaviorRecord, kMaxHistoryGens>& get_opp_behavior_history(int opp) const noexcept {
    return mem_.behavior_history[static_cast<std::size_t>(opp & 1)];
  }
  int get_opp_behavior_count(int opp) const noexcept {
    return mem_.behavior_count[static_cast<std::size_t>(opp & 1)];
  }
  const TMPublicMemory& memory() const noexcept { return mem_; }

 private:
  TMPublicMemory mem_{};
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Autoregressive belief feature extractor: 228 tokens x 64 floats = 14592.
// Tokens 0..214: project card slots; Tokens 215..227: global/player/behavior/prelude context.
class TMBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kCardTokens = kNumProjectCards;           // 215
  static constexpr int kContextTokens = 13;
  static constexpr int kNumTokens = kCardTokens + kContextTokens;  // 228
  static constexpr int kTokenDim = 64;
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;       // 14592
  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kNumProjectCards; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumProjectCards, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class TMBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumProjectCards; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::terraformingmars
