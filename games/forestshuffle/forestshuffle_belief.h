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
  int maybe_facedown_opp_count = 0;
  int pure_unknown_opp_count = 0;
  int unknown_opp_count = 0;
  int unseen_non_winter = 0;
  int deck_size = 0;
  int winter_revealed = 0;
  float prob_next_winter = 0.0f;
  float maybe_alive_prob = 0.0f;
  bool used_neural_posterior = false;
  std::array<float, kNumCardKinds> opp_kind_expected{};
  std::array<float, kNumCardKinds> maybe_opp_kind_expected{};
  std::array<float, kNumCardKinds> pure_unknown_opp_kind_expected{};
  std::array<float, kNumCardKinds> deck_kind_expected{};
  std::array<int, kNumCardKinds> unseen_kind_count{};
  std::array<int, kNumCardKinds> maybe_kind_count{};
};

class ForestShuffleBeliefTracker final : public IBeliefTracker {
 public:
  static constexpr int kMaxRecentEvents = 9;
  static constexpr int kMaxHeldLedger = 16;

  enum PublicEventKind : int {
    kEvtNone = 0,
    kEvtTakeClearing = 1,
    kEvtPayCard = 2,
    kEvtPlayCard = 3,
    kEvtDrawDeck = 4,
    kEvtFacedownPlay = 5,
  };

  struct TacticalEvent {
    int evt_kind = kEvtNone;
    int ply = 0;
    int card_kind = -1;
    int aux_arg = -1;  // target_kind for pay_card, side (0/1) for play_card, else -1
  };

  ForestShuffleBeliefTracker() { reset(); }

  void reset();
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

  // V1 & V2 shared cumulative getters (strictly preserved for V1 encoder/extractor compatibility).
  const std::array<int, kNumPlayers>& clearing_takes() const { return clearing_takes_; }
  const std::array<int, kNumPlayers>& deck_draws() const { return deck_draws_; }
  const std::array<int, kNumPlayers>& facedown_plays() const { return facedown_plays_; }
  const std::array<int, kNumPlayers>& paid_cards() const { return paid_cards_; }
  const std::array<std::array<int, kNumTags>, kNumPlayers>& paid_tags() const { return paid_tags_; }
  const std::array<std::array<int, kNumTreeSyms>, kNumPlayers>& paid_syms() const { return paid_syms_; }
  const std::array<std::array<int, kNumTags>, kNumPlayers>& taken_tags() const { return taken_tags_; }
  const std::array<std::array<int, kNumTreeSyms>, kNumPlayers>& taken_syms() const { return taken_syms_; }

  // V2 public-only temporal & per-kind hand-reading getters.
  int event_clock() const noexcept { return event_clock_; }
  int kind_taken_open(int p, int k) const noexcept {
    if (p < 0 || p >= kNumPlayers || k < 0 || k >= kNumCardKinds) return 0;
    return kind_taken_open_[static_cast<std::size_t>(p)][static_cast<std::size_t>(k)];
  }
  int kind_last_take_ply(int p, int k) const noexcept {
    if (p < 0 || p >= kNumPlayers || k < 0 || k >= kNumCardKinds) return -1;
    return kind_last_take_ply_[static_cast<std::size_t>(p)][static_cast<std::size_t>(k)];
  }
  int kind_paid_count(int p, int k) const noexcept {
    if (p < 0 || p >= kNumPlayers || k < 0 || k >= kNumCardKinds) return 0;
    return kind_paid_count_[static_cast<std::size_t>(p)][static_cast<std::size_t>(k)];
  }
  int kind_played_count(int p, int k) const noexcept {
    if (p < 0 || p >= kNumPlayers || k < 0 || k >= kNumCardKinds) return 0;
    return kind_played_count_[static_cast<std::size_t>(p)][static_cast<std::size_t>(k)];
  }
  const std::vector<int>& unknown_draw_plies(int p) const noexcept {
    return unknown_draw_plies_[static_cast<std::size_t>(p < 0 ? 0 : (p >= kNumPlayers ? kNumPlayers - 1 : p))];
  }
  int recent_event_count(int p) const noexcept {
    if (p < 0 || p >= kNumPlayers) return 0;
    return recent_count_[static_cast<std::size_t>(p)];
  }
  // r = 0 returns most recent event for player p, r = 1 second most recent, ..., up to kMaxRecentEvents - 1.
  TacticalEvent recent_event(int p, int r) const noexcept {
    if (p < 0 || p >= kNumPlayers || r < 0 || r >= recent_count_[static_cast<std::size_t>(p)]) {
      return TacticalEvent{};
    }
    return recent_events_[static_cast<std::size_t>(p)][static_cast<std::size_t>(r)];
  }

 private:
  void push_recent_event(int p, int evt_kind, int card_kind, int aux_arg) noexcept;
  void consume_unknown_ledger(int p, bool oldest_first) noexcept;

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

  // V2 public-only per-kind & temporal memory (strictly derived from observe_public_event).
  int event_clock_ = 0;
  std::array<std::array<int, kNumCardKinds>, kNumPlayers> kind_taken_open_{};
  std::array<std::array<int, kNumCardKinds>, kNumPlayers> kind_last_take_ply_{};
  std::array<std::array<int, kNumCardKinds>, kNumPlayers> kind_paid_count_{};
  std::array<std::array<int, kNumCardKinds>, kNumPlayers> kind_played_count_{};
  std::array<std::vector<int>, kNumPlayers> unknown_draw_plies_{};
  std::array<int, kNumPlayers> recent_count_{};
  std::array<std::array<TacticalEvent, kMaxRecentEvents>, kNumPlayers> recent_events_{};

  struct RootSampleStamp {
    bool valid = false;
    int ply = -1;
    int turn_number = -1;
    int phase = -1;
    int current_player = -1;
    int deck_size = -1;
    int winter_revealed = -1;
    int clearing_count = -1;
    std::uint8_t expansion_mask = kExpBoth;
    std::array<int, kNumPlayers> hand_count{};
    std::array<int, kNumPlayers> tree_count{};
    std::array<int, kNumPlayers> cave_count{};

    bool operator==(const RootSampleStamp& o) const noexcept {
      return valid == o.valid && ply == o.ply && turn_number == o.turn_number &&
             phase == o.phase && current_player == o.current_player &&
             deck_size == o.deck_size && winter_revealed == o.winter_revealed &&
             clearing_count == o.clearing_count && expansion_mask == o.expansion_mask &&
             hand_count == o.hand_count && tree_count == o.tree_count && cave_count == o.cave_count;
    }
    bool operator!=(const RootSampleStamp& o) const noexcept { return !(*this == o); }
  };

  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
  RootSampleStamp samples_stamp_{};
  std::array<float, kNumCardKinds> sampled_unknown_kind_exp_{};
};

// Frozen V1 928-dim MLP belief feature extractor (kept 100% unchanged for forestshuffle_v1*
// and games/forestshuffle/model/forestshuffle_belief_2p.onnx backward compatibility).
class ForestShuffleBeliefFeatureExtractorV1 final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kFeatureDim = 5 * kNumCardKinds + 128;  // 928 (FP16 8-aligned, 0 pad)
  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kNumCards; }
  BeliefSequenceLayout sequence_layout() const override { return {kNumCards, 1}; }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

// V2 structured 248x48 TokenTransformerAutoregressiveBeliefNet feature extractor
// (233 physical card tokens + 15 global/player/tactical-memory context tokens = 11,904 floats).
class ForestShuffleBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kCardTokens = kNumCards;       // 233
  static constexpr int kContextTokens = 15;           // 233..247
  static constexpr int kNumTokens = kCardTokens + kContextTokens;  // 248
  static constexpr int kTokenDim = 48;
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;       // 11,904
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
