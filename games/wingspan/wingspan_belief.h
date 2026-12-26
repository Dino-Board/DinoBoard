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
#include "wingspan_state.h"

namespace board_ai::wingspan {

constexpr int kBeliefSamples = 128;
constexpr int kNumBeliefBonusClasses = kNumBonuses;                      // 26 (0..25)
constexpr int kNumBeliefBirdClasses = kNumBirds;                         // 180 (26..205)
constexpr int kNumBeliefClasses = kNumBonuses + kNumBirds;               // 206
constexpr int kNumBeliefSegments = 2;                                    // seg0=bonuses, seg1=birds
constexpr int kNumBeliefCardTokens = kNumBeliefClasses;                  // 206
constexpr int kNumBeliefEventHistory = 16;                               // 16 chronological events
constexpr int kNumBeliefContextTokens = 8 + kNumBeliefEventHistory;      // 24 (206..229)
constexpr int kNumBeliefTokens = kNumBeliefCardTokens + kNumBeliefContextTokens;  // 230
constexpr int kBeliefTokenDim = 64;
constexpr int kBeliefFeatureDim = kNumBeliefTokens * kBeliefTokenDim;    // 14720 (% 8 == 0)

enum WingspanEventKind : int {
  kEvNone = 0,
  kEvSetupSealed = 1,
  kEvDeckDraw = 2,
  kEvGainPublicBird = 3,
  kEvTrayPassUp = 4,
  kEvStartPlayBird = 5,
  kEvBirdPlaced = 6,
  kEvPublicHandDiscard = 7,
  kEvHiddenHandRemove = 8,
  kEvPredatorHunt = 9,
  kEvBonusGained = 10,
  kEvBonusDiscarded = 11,
};

struct WingspanPublicEventRecord {
  int kind = kEvNone;
  int actor = -1;  // 0, 1, or -1 for seat-neutral events (e.g. setup_sealed)
  int arg0 = -1;   // bird_id / bonus_id / delta / kept_p0
  int arg1 = -1;   // source / habitat / hit / is_tuck / drew_deck / kept_p1
  int arg2 = 0;    // hand_before / passed_count + 16*aff_passed_count
};

struct WingspanBeliefMemory {
  // Legacy / tracker-tracked known birds in hand (intersected/unioned safely with hand_known_public).
  std::array<std::array<std::int8_t, kNumBirds>, kNumPlayers> known_hand{};

  // Public setup & behavioral aggregates (100% perspective-invariant across seats).
  bool setup_sealed = false;
  std::array<int, kNumPlayers> setup_commits{};
  std::array<int, kNumPlayers> setup_kept_birds{};
  std::array<int, kNumPlayers> setup_kept_food{};
  std::array<int, kNumPlayers> setup_kept_food_mask{};
  std::array<std::int8_t, kNumBirds> setup_discarded_birds{};
  std::array<std::array<std::int8_t, kNumBirds>, kNumPlayers> setup_discarded_by_seat{};
  std::array<std::array<std::int8_t, kNumBonuses>, kNumPlayers> rejected_bonuses{};

  // Fixed-point permille [0..1000] survival probability & hidden-tuck counter for maybe-in-hand birds.
  std::array<std::array<int, kNumBirds>, kNumPlayers> maybe_survival_permille{};
  std::array<std::array<int, kNumBirds>, kNumPlayers> tucks_since_take{};

  std::array<int, kNumPlayers> tray_takes{};
  std::array<int, kNumPlayers> deck_draws_total{};
  std::array<int, kNumPlayers> deck_draws_over_tray{};
  std::array<int, kNumPlayers> tray_pass_events{};
  std::array<int, kNumPlayers> tray_picked_egg4{};
  std::array<int, kNumPlayers> tray_passed_egg4{};
  std::array<int, kNumPlayers> tray_passed_affordable_egg4{};
  std::array<std::array<int, kNumHabitats>, kNumPlayers> tray_hab_picks{};
  std::array<std::array<int, 5>, kNumPlayers> tray_nest_picks{};
  std::array<std::array<int, kNumFoods>, kNumPlayers> tray_food_picks{};
  std::array<std::array<int, kNumBonuses>, kNumPlayers> tray_bonus_matches{};
  std::array<std::array<int, kNumHabitats>, kNumPlayers> tray_passed_hab{};
  std::array<std::array<int, 5>, kNumPlayers> tray_passed_nest{};
  std::array<std::array<int, kNumBonuses>, kNumPlayers> tray_passed_bonus{};
  std::array<std::array<int, kNumBonuses>, kNumPlayers> tray_passed_affordable_bonus{};

  // Post-bonus-draw behavioral counters (reset when seat p draws a new bonus card).
  std::array<int, kNumPlayers> post_bonus_tray_takes{};
  std::array<int, kNumPlayers> post_bonus_tray_passes{};
  std::array<int, kNumPlayers> post_bonus_picked_egg4{};
  std::array<int, kNumPlayers> post_bonus_passed_aff_egg4{};
  std::array<std::array<int, kNumBonuses>, kNumPlayers> post_bonus_tray_matches{};
  std::array<std::array<int, kNumBonuses>, kNumPlayers> post_bonus_tray_passed_aff{};
  std::array<std::array<int, kNumBonuses>, kNumPlayers> post_bonus_played_matches{};

  std::array<std::array<int, kNumHabitats>, kNumPlayers> played_hab{};
  std::array<std::array<int, 5>, kNumPlayers> played_nest{};
  std::array<int, kNumPlayers> extra_bonuses_drawn{};
  std::array<int, kNumPlayers> hidden_tucks{};
  std::array<int, kNumPlayers> hidden_discards{};

  // Chronological 16-slot public event ring buffer (stored seat-neutrally, rotated in extract()).
  std::array<WingspanPublicEventRecord, kNumBeliefEventHistory> event_ring{};
  int event_head = 0;
  int event_count = 0;
};

struct UnseenBirdInfo {
  std::vector<int> known_opp_birds;
  std::vector<int> maybe_opp_birds;
  std::vector<int> known_discarded_birds;
  std::vector<int> unseen_birds;
  std::array<std::uint8_t, kNumBirds> in_unseen{};
  std::array<std::uint8_t, kNumBirds> in_known_opp{};
  std::array<std::uint8_t, kNumBirds> in_maybe_opp{};
};

// Reads ONLY viz=1 slots for `observer` plus perspective-invariant tracker memory (null-safe).
UnseenBirdInfo collect_unseen_birds(const WingspanData& d, int observer,
                                    const WingspanBeliefMemory* mem);

const std::vector<int>& wingspan_belief_class_groups();

class WingspanBeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<WingspanBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  const WingspanBeliefMemory& memory() const noexcept { return mem_; }
  const std::array<std::int8_t, kNumBirds>& known_hand(int seat) const noexcept {
    return mem_.known_hand[static_cast<std::size_t>(seat & 1)];
  }
  const std::array<std::int8_t, kNumBirds>& setup_discarded_by_seat(int seat) const noexcept {
    return mem_.setup_discarded_by_seat[static_cast<std::size_t>(seat & 1)];
  }
  int hidden_tucks(int seat) const noexcept { return mem_.hidden_tucks[static_cast<std::size_t>(seat & 1)]; }
  int hidden_discards(int seat) const noexcept { return mem_.hidden_discards[static_cast<std::size_t>(seat & 1)]; }

 private:
  WingspanBeliefMemory mem_{};
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> cached_samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Structured 230 x 64 = 14,720-float Token belief extractor over opponent's secret Bonus & Bird cards.
class WingspanBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  int feature_dim() const override { return kBeliefFeatureDim; }
  int output_logit_count() const override { return kNumBeliefClasses; }
  BeliefSequenceLayout sequence_layout() const override {
    return {kNumBeliefClasses, kNumBeliefSegments, wingspan_belief_class_groups()};
  }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class WingspanBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kNumBeliefClasses; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::wingspan
