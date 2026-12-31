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
#include "twilightstruggle_state.h"

namespace board_ai::twilightstruggle {

constexpr int kBeliefSamples = 128;

// Static card-to-region & tactical metadata helper shared by Belief & PV encoders.
struct CardStrategicMeta {
  std::int8_t primary_region = -1;     // 0..5 (Europe..South America), 6 = SE Asia, -1 = global/multi
  std::uint8_t region_mask = 0;        // bit 0..5 = Region, bit 6 = SE Asia
  std::uint8_t num_target_countries = 0;
  std::array<std::uint8_t, 6> target_countries{};
  bool defcon_dropper = false;
  bool defcon_improver = false;
  bool hand_disruptor = false;
  bool free_coup_or_war = false;
  bool ops_or_trap_modifier = false;
};

const CardStrategicMeta& card_strategic_meta(int card_id) noexcept;

struct TwilightStruggleBeliefSummary {
  int unseen_pool_count = 0;
  int opp_unknown_count = 0;
  int draw_deck_count = 0;
  bool used_neural_posterior = false;
  // Posterior (or constrained hypergeometric) probability in [0, 1] that opponent holds card idx (0..109)
  std::array<float, kNumCards> opp_hold_prob{};
  // Per-region (0..5 + 6=SE Asia) probability opponent holds that region's Scoring Card
  std::array<float, kNumRegionTokens> opp_region_scoring_prob{};
  // Expected count of DEFCON-suicide / Wargames / 3+ Ops cards in opponent's unknown hand
  float opp_expected_high_ops = 0.0f;
  float opp_expected_scoring = 0.0f;
  float opp_wargames_prob = 0.0f;
};

std::vector<board_ai::PublicEvent> extract_events_twilightstruggle(
    const board_ai::IGameState& before, board_ai::ActionId action,
    const board_ai::IGameState& after, int perspective);

class TwilightStruggleBeliefTracker final : public board_ai::IBeliefTracker {
 public:
  static constexpr int kMaxRecentEvents = 15;

  enum EventKind : int {
    kEvtNone = 0,
    kEvtHeadlineReveal = 1,
    kEvtPlayEvent = 2,
    kEvtPlaySpace = 3,
    kEvtPlayOpsInf = 4,
    kEvtPlayOpsCoup = 5,
    kEvtPlayOpsRealign = 6,
    kEvtDiscardOrTrap = 7,
    kEvtTurnDeal = 8,
    kEvtNegativeDeduction = 9
  };

  struct PublicTacticalEvent {
    int kind = kEvtNone;
    int actor = -1;
    int turn = 1;
    int ar = 0;
    int card_id = 0;        // 1..110 or 0
    int region = -1;        // 0..6 or -1
    int aux_val = 0;        // ops cap, vp delta, or deduction code
    int defcon_after = 5;
    int subkind = 0;        // fine-grained event tag (trap/declined3op/salt/starwars/grainsales/etc.)
    int was_non_bg_target = 0;
    int was_china_choke_play = 0;
    int space_exhausted_mask = 0;   // bit 0: US space exhausted, bit 1: USSR space exhausted
    int dom_unscored_seats = 0;     // bit 0: US dominates an unscored region, bit 1: USSR
  };

  TwilightStruggleBeliefTracker() { reset(); }

  void reset();
  void init(board_ai::IGameState& state, int perspective, const board_ai::AnyMap& payload) override;
  board_ai::AnyMap pack_init_payload(const board_ai::IGameState& gt_state,
                                     int perspective) const override;
  void observe_public_event(int actor, board_ai::ActionId action,
                            const std::vector<board_ai::PublicEvent>& events) override;
  void randomize_unseen(board_ai::IGameState& state, int observer,
                        std::mt19937_64& rng) const override;
  void prepare_for_root(const board_ai::IGameState& root_state, int root_player,
                        const board_ai::IBeliefFeatureExtractor* extractor,
                        const board_ai::IBeliefEvaluator* evaluator) override;
  std::unique_ptr<board_ai::IBeliefTracker> clone() const override {
    return std::make_unique<TwilightStruggleBeliefTracker>(*this);
  }
  board_ai::AnyMap serialize() const override;

  TwilightStruggleBeliefSummary summarize(const TwilightStruggleData& d, int perspective) const;

  bool is_card_excluded_for(int seat, int card_idx) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || card_idx < 0 || card_idx >= kNumCards) return false;
    return excluded_until_draw_[seat][card_idx] != 0;
  }
  int max_ops_cap_for(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? max_ops_until_draw_[seat] : 5;
  }
  int held_over_count(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? held_over_cards_[seat] : 0;
  }
  int region_moves_this_turn(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return region_focus_turn_[seat][reg];
  }
  int space_disposals_era(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? space_disposals_[seat] : 0;
  }
  int ar1_skipped_bg_coup(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? ar1_skipped_bg_coup_[seat] : 0;
  }
  int voluntary_defcon2_drop(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? voluntary_defcon2_drop_[seat] : 0;
  }
  int space_ops_tier_count(int seat, int tier) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || tier < 0 || tier >= 3) return 0;
    return space_ops_tier_counts_[seat][tier];
  }
  int last_space_ops(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? last_space_ops_[seat] : 0;
  }
  int region_inf_this_turn(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return region_inf_turn_[seat][reg];
  }
  int region_coup_this_turn(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return region_coup_turn_[seat][reg];
  }
  int region_realign_this_turn(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return region_realign_turn_[seat][reg];
  }
  int prev_region_moves(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return prev_region_focus_[seat][reg];
  }
  int card_last_use(int card_idx) const noexcept {
    if (card_idx < 0 || card_idx >= kNumCards) return 0;
    return card_last_use_[card_idx];
  }
  int card_seen_count(int card_idx) const noexcept {
    if (card_idx < 0 || card_idx >= kNumCards) return 0;
    return card_seen_count_[static_cast<std::size_t>(card_idx)];
  }
  int card_last_turn_seen(int card_idx) const noexcept {
    if (card_idx < 0 || card_idx >= kNumCards) return 0;
    return card_last_turn_seen_[static_cast<std::size_t>(card_idx)];
  }
  int non_bg_inf_this_turn(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return non_bg_inf_turn_[static_cast<std::size_t>(seat)][static_cast<std::size_t>(reg)];
  }
  int ar_played_elsewhere_while_dominating(int seat, int reg) const noexcept {
    if (seat < 0 || seat >= kNumPlayers || reg < 0 || reg >= kNumRegionTokens) return 0;
    return ar_played_elsewhere_while_dominating_[static_cast<std::size_t>(seat)][static_cast<std::size_t>(reg)];
  }
  int china_choke_play_turn(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? china_choke_play_turn_[static_cast<std::size_t>(seat)] : 0;
  }
  int china_hoard_turns(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? china_hoard_turns_[seat] : 0;
  }
  int cards_dealt_this_turn(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? cards_dealt_this_turn_[seat] : 0;
  }
  int declined_3op_signal(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? declined_3op_until_draw_[seat] : 0;
  }
  int trap_no_2op_proven(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? trap_no_2op_until_draw_[seat] : 0;
  }
  int soft_max_ops_cap_for(int seat) const noexcept {
    return (seat >= 0 && seat < kNumPlayers) ? soft_max_ops_until_draw_[seat] : 5;
  }
  int recent_count() const noexcept { return recent_count_; }
  const PublicTacticalEvent& recent_event(int idx) const noexcept { return recent_events_[idx]; }

 private:
  void push_event(const PublicTacticalEvent& ev) noexcept;

  int event_clock_ = 0;
  int current_turn_seen_ = 1;
  int last_china_holder_ = -1;
  std::array<std::array<std::uint8_t, kNumCards>, kNumPlayers> excluded_until_draw_{};
  std::array<int, kNumPlayers> max_ops_until_draw_{{5, 5}};
  std::array<int, kNumPlayers> soft_max_ops_until_draw_{{5, 5}};
  std::array<int, kNumPlayers> declined_3op_until_draw_{{0, 0}};
  std::array<int, kNumPlayers> trap_no_2op_until_draw_{{0, 0}};
  std::array<int, kNumPlayers> held_over_cards_{{0, 0}};
  std::array<int, kNumPlayers> cards_dealt_this_turn_{{0, 0}};
  std::array<int, kNumPlayers> space_disposals_{{0, 0}};
  std::array<std::array<int, 3>, kNumPlayers> space_ops_tier_counts_{};
  std::array<int, kNumPlayers> last_space_ops_{{0, 0}};
  std::array<int, kNumPlayers> ar1_skipped_bg_coup_{{0, 0}};
  std::array<int, kNumPlayers> voluntary_defcon2_drop_{{0, 0}};
  std::array<int, kNumPlayers> china_hoard_turns_{{0, 0}};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> region_focus_turn_{};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> region_inf_turn_{};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> region_coup_turn_{};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> region_realign_turn_{};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> prev_region_focus_{};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> non_bg_inf_turn_{};
  std::array<std::array<int, kNumRegionTokens>, kNumPlayers> ar_played_elsewhere_while_dominating_{};
  std::array<int, kNumPlayers> china_choke_play_turn_{{0, 0}};
  std::array<int, kNumCards> card_last_use_{};
  std::array<int, kNumCards> card_seen_count_{};
  std::array<int, kNumCards> card_last_turn_seen_{};

  int recent_count_ = 0;
  std::array<PublicTacticalEvent, kMaxRecentEvents> recent_events_{};

  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  board_ai::StateHash64 samples_state_ = 0;
  std::array<float, kNumCards> sampled_opp_prob_{};
};

// Structured 128x96 TokenTransformerAutoregressiveBeliefNet feature extractor
// (110 physical card tokens + 18 global/player/recent-tactical-history tokens = 12,288 floats).
class TwilightStruggleBeliefFeatureExtractor final : public board_ai::IBeliefFeatureExtractor {
 public:
  static constexpr int kCardTokens = kNumCards;                    // 110
  static constexpr int kContextTokens = 18;                        // 110..127
  static constexpr int kNumTokens = kCardTokens + kContextTokens;  // 128 (exact power of 2)
  static constexpr int kTokenDim = 96;                             // 16-aligned FP16
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;       // 12,288

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kNumCards; }
  board_ai::BeliefSequenceLayout sequence_layout() const override { return {kNumCards, 1}; }
  void extract(const board_ai::IGameState& masked_state, int perspective_player,
               const board_ai::IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class TwilightStruggleBeliefLabelExtractor final : public board_ai::IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumCards; }
  void extract(const board_ai::IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::twilightstruggle
