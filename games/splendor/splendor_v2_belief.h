#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <unordered_set>
#include <vector>

#include "../../engine/core/belief_evaluator.h"
#include "../../engine/core/belief_feature_extractor.h"
#include "../../engine/core/belief_label_extractor.h"
#include "../../engine/core/belief_tracker.h"
#include "splendor_v2_state.h"

namespace board_ai::splendor_v2 {

constexpr int kSplendorV2BeliefClasses = 90;
constexpr int kSplendorV2BeliefSegments = 3;
constexpr int kSplendorV2BeliefSamples = 128;
constexpr int kSplendorV2MaxTurnHistory = 16;

enum class SplendorV2PublicActionKind : int {
  kNone = 0,
  kTakeDiff = 1,
  kTakeTwoSame = 2,
  kReserveFaceup = 3,
  kReserveDeck = 4,
  kBuyCard = 5,
};

struct SplendorV2ReserveSlotMeta {
  int active = 0;
  int is_blind = 0;
  int tier = -1;
  int turn_reserved = -1;
  int turns_since_reserved = 0;
  std::array<int, kTokenTypes> gems_taken_after{};
  std::array<int, kTokenTypes> gems_returned_after{};
  std::array<int, kColorCount> bank_passed_after{};
  std::array<int, kColorCount> bonuses_bought_after{};
  std::array<int, kColorCount> gold_saved_color_after{};
};

struct SplendorV2TurnRecord {
  int turn_idx = -1;
  int action_kind = static_cast<int>(SplendorV2PublicActionKind::kNone);
  std::array<int, kTokenTypes> gems_taken{};
  std::array<int, kColorCount> bank_passed{};
  std::array<int, kTokenTypes> gems_returned{};
  int bought_bonus = -1;
  int tier = -1;
  int bought_from_reserve = 0;
  int voluntary_gold_saved_color = -1;
  int claimed_noble = 0;
};

// Returns color c in 0..4 iff pay_mode in 1..5 voluntarily replaced 1 colored gem c
// with 1 spare gold given the player's pre-payment public gems & bonuses; else -1.
template <int NPlayers>
int compute_voluntary_gold_saved_color(
    const SplendorV2Data<NPlayers>& db, int player, int cid, int pay_mode);

// Unseen cards for `observer`, split into Tier 1 (0..39), Tier 2 (40..69), Tier 3 (70..89),
// each sorted ascending. Identical whether computed from a perspective-masked state + tracker
// (`by_truth == false`) or directly from truth (`by_truth == true`).
template <int NPlayers>
std::array<std::vector<int>, 3> compute_unseen_by_tier(
    const SplendorV2State<NPlayers>& st,
    int observer,
    const std::unordered_set<int>* tracker_seen,
    bool by_truth);

template <int NPlayers>
class SplendorV2BeliefTracker final : public IBeliefTracker {
 public:
  static_assert(NPlayers >= 2 && NPlayers <= 4);
  using Cfg = SplendorV2Config<NPlayers>;
  static constexpr int kOtherSeats = NPlayers - 1;
  static constexpr int kBeliefSegments = kOtherSeats * 3;
  using TierSample = std::array<std::vector<int>, kBeliefSegments>;

  void init(IGameState& state, int perspective,
            const AnyMap& payload) override;
  AnyMap pack_init_payload(const IGameState& gt_state,
                           int perspective) const override;
  void observe_public_event(
      int actor,
      ActionId action,
      const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer,
                        std::mt19937_64& rng) const override;
  void prepare_for_root(
      const IGameState& root_state,
      int root_player,
      const IBeliefFeatureExtractor* extractor,
      const IBeliefEvaluator* evaluator) override;
  std::unique_ptr<IBeliefTracker> clone() const override {
    return std::make_unique<SplendorV2BeliefTracker<NPlayers>>(*this);
  }
  AnyMap serialize() const override;

  const std::unordered_set<int>& seen_cards() const { return seen_cards_; }
  const std::array<SplendorV2ReserveSlotMeta, 3>& slot_meta(int player) const {
    return slot_meta_[static_cast<std::size_t>(player)];
  }
  const std::deque<SplendorV2TurnRecord>& turn_history(int player) const {
    return turn_history_[static_cast<std::size_t>(player)];
  }
  int player_turn_count(int player) const {
    return player_turn_count_[static_cast<std::size_t>(player)];
  }

 private:
  std::unordered_set<int> seen_cards_;
  std::array<int, NPlayers> player_turn_count_{};
  std::array<std::array<SplendorV2ReserveSlotMeta, 3>, NPlayers> slot_meta_{};
  std::array<std::deque<SplendorV2TurnRecord>, NPlayers> turn_history_{};
  bool initialized_ = false;

  std::shared_ptr<const std::vector<TierSample>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Token-Transformer autoregressive belief feature extractor for `splendor_tok_v2` (2p/3p/4p):
//   NPlayers=2: 136 tokens x 32 floats = 4352 floats, 3 segments x 90 classes
//   NPlayers=3: 156 tokens x 32 floats = 4992 floats, 6 segments x 90 classes
//   NPlayers=4: 176 tokens x 32 floats = 5632 floats, 9 segments x 90 classes
//   Layout (each token 32 floats):
//     - 90 per-card tokens (tier/VP/bonus/cost, unseen availability, per-other-seat blind-tier
//       match, affordability, noble unlock, and post-reserve behavioral alignment)
//     - kBoardTokens = 17 + 5 * NPlayers (= SplendorV2TokenEncoder<NPlayers>::kNumTokens:
//       2p=27, 3p=32, 4p=37; 30 floats padded to 32)
//     - 3 * kOtherSeats other-seat reserve-slot post-reserve behavioral summary tokens
//     - 12 * kOtherSeats recent other-seat full-turn action tokens (12 per seat, rel=1..kOtherSeats)
//     - 4 recent observer (me) full-turn action tokens
template <int NPlayers = 2>
class SplendorV2BeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static_assert(NPlayers >= 2 && NPlayers <= 4);
  static constexpr int kOtherSeats = NPlayers - 1;
  static constexpr int kBeliefSegments = kOtherSeats * 3;
  static constexpr int kCardTokens = kSplendorV2BeliefClasses;  // 90
  static constexpr int kBoardTokens = 17 + 5 * NPlayers;        // 2p=27, 3p=32, 4p=37
  static constexpr int kOppReserveSummaryTokens = 3 * kOtherSeats;
  static constexpr int kOppHistoryPerSeat = 12;
  static constexpr int kOppHistoryTokens = kOppHistoryPerSeat * kOtherSeats;
  static constexpr int kMyHistoryTokens = 4;
  static constexpr int kNumTokens =
      kCardTokens + kBoardTokens + kOppReserveSummaryTokens +
      kOppHistoryTokens + kMyHistoryTokens;  // 2p=136, 3p=156, 4p=176
  static constexpr int kTokenDim = 32;
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;  // 2p=4352, 3p=4992, 4p=5632

  SplendorV2BeliefFeatureExtractor() = default;

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kSplendorV2BeliefClasses; }
  BeliefSequenceLayout sequence_layout() const override {
    return {kSplendorV2BeliefClasses, kBeliefSegments};
  }
  void extract(
      const IGameState& masked_state,
      int perspective_player,
      const IBeliefTracker* tracker,
      std::vector<float>* out) const override;
};

template <int NPlayers = 2>
class SplendorV2BeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  static_assert(NPlayers >= 2 && NPlayers <= 4);
  static constexpr int kOtherSeats = NPlayers - 1;
  static constexpr int kBeliefSegments = kOtherSeats * 3;

  SplendorV2BeliefLabelExtractor() = default;

  int label_class_count() const override { return kSplendorV2BeliefClasses; }
  void extract(
      const IGameState& truth_state,
      int observer,
      std::vector<std::vector<int>>* out_hand_counts,
      std::vector<int>* out_remaining,
      std::vector<int>* out_alive) const override;
};

extern template int compute_voluntary_gold_saved_color<2>(
    const SplendorV2Data<2>&, int, int, int);
extern template int compute_voluntary_gold_saved_color<3>(
    const SplendorV2Data<3>&, int, int, int);
extern template int compute_voluntary_gold_saved_color<4>(
    const SplendorV2Data<4>&, int, int, int);
extern template std::array<std::vector<int>, 3> compute_unseen_by_tier<2>(
    const SplendorV2State<2>&, int, const std::unordered_set<int>*, bool);
extern template std::array<std::vector<int>, 3> compute_unseen_by_tier<3>(
    const SplendorV2State<3>&, int, const std::unordered_set<int>*, bool);
extern template std::array<std::vector<int>, 3> compute_unseen_by_tier<4>(
    const SplendorV2State<4>&, int, const std::unordered_set<int>*, bool);
extern template class SplendorV2BeliefTracker<2>;
extern template class SplendorV2BeliefTracker<3>;
extern template class SplendorV2BeliefTracker<4>;
extern template class SplendorV2BeliefFeatureExtractor<2>;
extern template class SplendorV2BeliefFeatureExtractor<3>;
extern template class SplendorV2BeliefFeatureExtractor<4>;
extern template class SplendorV2BeliefLabelExtractor<2>;
extern template class SplendorV2BeliefLabelExtractor<3>;
extern template class SplendorV2BeliefLabelExtractor<4>;

}  // namespace board_ai::splendor_v2
