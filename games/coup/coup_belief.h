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
#include "coup_state.h"

namespace board_ai::coup {

// Public-event belief tracker for Coup (V2 memory, spec §2.2).
//
// Holds ONLY public-derived behavioral memory, fed exclusively by the typed
// event stream of `coup_events::extract_events_only` (coup_register.cpp):
//   action_declared / challenge_declared / claim_resolved_truthful /
//   claim_refuted / claim_unchallenged / block_declared / block_passed /
//   block_resolved_truthful / block_refuted / block_unchallenged /
//   exchange_complete / card_revealed.
// Two trackers fed the same event stream from different seats hold equal
// memory (perspective invariance). Every behavioural counter is split into
// a "post" layer (evidence since the player's last reshuffle) and a "pre"
// layer (evidence carried over a reshuffle); a reshuffle (Exchange
// completed, or a challenged claim/block proven truthful → shown card goes
// back to the deck) promotes post → pre and bumps `reshuffle_epoch_[p]`.
enum class CoupHistoryKind : std::int8_t {
  kNone = 0,
  kActionDeclared = 1,
  kBlockDeclared = 2,
  kBlockPassed = 3,
  kChallengeTruthful = 4,
  kChallengeCaughtBluff = 5,
  kExchangeCompleted = 6,
  kInfluenceLost = 7,
};
constexpr int kCoupHistoryKindCount = 8;

// One bounded-history entry. Field meaning per kind:
//   ActionDeclared       actor=declarer target=target|-1 role=claimed|-1
//                        action_type=0..6 coins/lives=declarer's (before)
//   BlockDeclared        actor=blocker target=action actor role=block role
//                        action_type=blocked action lives=blocker's
//   BlockPassed          actor=passer target=action actor action_type
//                        coins/lives=passer's
//   ChallengeTruthful /  actor=claimer target=challenger role=claimed role
//   ChallengeCaughtBluff flag=1 iff the claim was a block claim
//   ExchangeCompleted    actor=exchanger
//   InfluenceLost        actor=player role=revealed role flag=slot
// epoch = reshuffle_epoch_[actor] at the time of the event.
struct CoupHistoryEntry {
  std::int8_t kind = 0;
  std::int8_t actor = -1;
  std::int8_t target = -1;
  std::int8_t role = -1;
  std::int8_t action_type = -1;
  std::int8_t coins = 0;
  std::int8_t lives = 0;
  std::int8_t flag = 0;
  std::int16_t epoch = 0;
};
constexpr int kCoupHistoryEntryInts = 9;

template <int NPlayers>
class CoupBeliefTracker final : public IBeliefTracker {
 public:
  using Cfg = CoupConfig<NPlayers>;
  static constexpr int kMaxHistoryEvents = 5;

  // Per-role (player × role) pre/post counters.
  enum RoleCounter : int {
    kRcActionClaims = 0,   // action_declared with a claimed role
    kRcBlockClaims = 1,    // block_declared
    kRcCaughtBluffs = 2,   // claim_refuted / block_refuted (by claimed role)
    kRcChallenges = 3,     // challenge_declared, by the challenger, per role
    kRoleCounterCount = 4,
  };
  // Per-player scalar pre/post counters.
  enum ScalarCounter : int {
    kScDesperationContessa = 0,     // Contessa block at 1 life
    kScPassedBlockFa = 1,           // passed a Foreign Aid block (Duke)
    kScPassedBlockSteal = 2,        // passed a steal block w/ coins > 0
    kScPassedBlockAssassinate = 3,  // passed an assassination block at 2 lives
    kScIncomeTaken = 4,             // took Income instead of Tax
    kScalarCounterCount = 5,
  };

  CoupBeliefTracker() { reset_memory(); }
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
    return std::make_unique<CoupBeliefTracker<NPlayers>>(*this);
  }
  AnyMap serialize() const override;

  static constexpr int kBeliefSampleBatch = 128;

  // ---- Pending claim / block (cleared on every resolution) ----
  int pending_claimer() const { return pending_claimer_; }
  int pending_claim_role() const { return pending_claim_role_; }
  bool pending_challenged() const { return pending_challenged_; }
  bool pending_is_block() const { return pending_is_block_; }
  int pending_challenger() const { return pending_challenger_; }

  enum class ReshuffleKind : std::int8_t {
    kNone = 0,
    kExchange = 1,
    kRevealTruthful = 2,
  };

  // ---- Generic counter access ----
  int role_counter(RoleCounter k, bool pre, int player, int role) const {
    if (!valid_player(player) || role < 0 || role >= kCharacterCount) return 0;
    return role_counters_[k][pre ? 0 : 1][player][role];
  }
  int scalar_counter(ScalarCounter k, bool pre, int player) const {
    if (!valid_player(player)) return 0;
    return scalar_counters_[k][pre ? 0 : 1][player];
  }

  // ---- Named getters (V2) ----
  int pre_action_claims(int p, int r) const { return role_counter(kRcActionClaims, true, p, r); }
  int post_action_claims(int p, int r) const { return role_counter(kRcActionClaims, false, p, r); }
  int pre_block_claims(int p, int r) const { return role_counter(kRcBlockClaims, true, p, r); }
  int post_block_claims(int p, int r) const { return role_counter(kRcBlockClaims, false, p, r); }
  int pre_caught_bluffs(int p, int r) const { return role_counter(kRcCaughtBluffs, true, p, r); }
  int post_caught_bluffs(int p, int r) const { return role_counter(kRcCaughtBluffs, false, p, r); }
  int pre_challenges(int p, int r) const { return role_counter(kRcChallenges, true, p, r); }
  int post_challenges(int p, int r) const { return role_counter(kRcChallenges, false, p, r); }
  int pre_desperation_contessa(int p) const { return scalar_counter(kScDesperationContessa, true, p); }
  int post_desperation_contessa(int p) const { return scalar_counter(kScDesperationContessa, false, p); }
  int pre_passed_block_fa(int p) const { return scalar_counter(kScPassedBlockFa, true, p); }
  int post_passed_block_fa(int p) const { return scalar_counter(kScPassedBlockFa, false, p); }
  int pre_passed_block_steal(int p) const { return scalar_counter(kScPassedBlockSteal, true, p); }
  int post_passed_block_steal(int p) const { return scalar_counter(kScPassedBlockSteal, false, p); }
  int pre_passed_block_assassinate(int p) const { return scalar_counter(kScPassedBlockAssassinate, true, p); }
  int post_passed_block_assassinate(int p) const { return scalar_counter(kScPassedBlockAssassinate, false, p); }
  int pre_income_taken(int p) const { return scalar_counter(kScIncomeTaken, true, p); }
  int post_income_taken(int p) const { return scalar_counter(kScIncomeTaken, false, p); }
  int reshuffle_epoch(int p) const { return valid_player(p) ? reshuffle_epoch_[p] : 0; }

  // ---- Back-compat getters (V1 encoder / extractor) ----
  // claim count = action claims + block claims.
  int pre_claim_count(int p, int r) const {
    return pre_action_claims(p, r) + pre_block_claims(p, r);
  }
  int post_claim_count(int p, int r) const {
    return post_action_claims(p, r) + post_block_claims(p, r);
  }
  int pre_challenge_initiated(int p, int r) const { return pre_challenges(p, r); }
  int post_challenge_initiated(int p, int r) const { return post_challenges(p, r); }

  ReshuffleKind last_reshuffle_kind(int player) const {
    return valid_player(player) ? last_reshuffle_kind_[player]
                                : ReshuffleKind::kNone;
  }
  int last_revealed_role(int player) const {
    return valid_player(player) ? last_revealed_role_[player] : -1;
  }
  int exchange_complete_count(int player) const {
    return valid_player(player) ? exchange_complete_counts_[player] : 0;
  }

  // ---- Bounded chronological history (oldest first) ----
  int history_size() const { return history_count_; }
  const CoupHistoryEntry& history_entry(int i) const {
    // i in [0, history_size()); 0 = oldest retained entry.
    return history_[static_cast<std::size_t>(
        (history_head_ + i) % kMaxHistoryEvents)];
  }

 private:
  static bool valid_player(int p) { return p >= 0 && p < NPlayers; }
  void reset_memory();
  void promote_post_to_pre(int player);
  void on_reshuffle(int player, ReshuffleKind kind, int revealed_role);
  void clear_pending();
  void push_history(const CoupHistoryEntry& e);

  int perspective_player_ = -1;

  // [counter][0=pre,1=post][player][role]
  std::array<std::array<std::array<std::array<int, kCharacterCount>, NPlayers>, 2>,
             kRoleCounterCount>
      role_counters_{};
  // [counter][0=pre,1=post][player]
  std::array<std::array<std::array<int, NPlayers>, 2>, kScalarCounterCount>
      scalar_counters_{};
  std::array<int, NPlayers> reshuffle_epoch_{};
  std::array<ReshuffleKind, NPlayers> last_reshuffle_kind_{};
  std::array<std::int8_t, NPlayers> last_revealed_role_{};
  std::array<int, NPlayers> exchange_complete_counts_{};

  // Ring buffer of the latest kMaxHistoryEvents entries.
  std::array<CoupHistoryEntry, kMaxHistoryEvents> history_{};
  int history_head_ = 0;   // index of the oldest entry
  int history_count_ = 0;

  // Root-cached autoregressive belief_sequence joint deal samples (spec §2.3).
  // Shared via shared_ptr so tracker clone() per MCTS world/sim is O(1).
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;

  // Pending claim/block lifecycle:
  //   action_declared(claim) / block_declared -> set (claimer, role)
  //   challenge_declared                      -> pending_challenged_
  //   *_unchallenged / *_resolved_truthful / *_refuted -> clear
  int pending_claimer_ = -1;
  int pending_claim_role_ = -1;
  bool pending_challenged_ = false;
  bool pending_is_block_ = false;
  int pending_challenger_ = -1;
};

// Autoregressive belief-net feature extractor (spec §2.4).
//
// Sequence layout: {classes = 15, segments = NPlayers - 1} where physical card
// id `cid = 3 * role + copy` (role in 0..4, copy in 0..2).
//
// Feature vector layout (8-multiple aligned):
//   Global block:            56
//   Per-opponent block:      88 * (NPlayers - 1)
//   Reverse-chrono history:  5 * 32 = 160
//   Total kFeatureDim = 216 + 88 * (NPlayers - 1) (304 / 392 / 480).
template <int NPlayers>
class CoupBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  using Cfg = CoupConfig<NPlayers>;
  static constexpr int kGlobalDim = 56;
  static constexpr int kPerOppDim = 88;
  static constexpr int kHistoryEventDim = 32;
  static constexpr int kHistoryDim =
      CoupBeliefTracker<NPlayers>::kMaxHistoryEvents * kHistoryEventDim;  // 160
  static constexpr int kFeatureDim =
      kGlobalDim + kHistoryDim + kPerOppDim * (NPlayers - 1);
  static constexpr int kLogitCount = kTotalCards;  // 15

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kLogitCount; }
  BeliefSequenceLayout sequence_layout() const override {
    return {kTotalCards, NPlayers - 1};
  }

  void extract(
      const IGameState& masked_state,
      int perspective_player,
      const IBeliefTracker* tracker,
      std::vector<float>* out) const override;
};

extern template class CoupBeliefTracker<2>;
extern template class CoupBeliefTracker<3>;
extern template class CoupBeliefTracker<4>;
extern template class CoupBeliefFeatureExtractor<2>;
extern template class CoupBeliefFeatureExtractor<3>;
extern template class CoupBeliefFeatureExtractor<4>;

// Autoregressive belief-net label extractor (spec §2.3, 15 physical cards).
// Computes the exact deck_known-aware opponent-eligible pool `m_pool[r]` and
// assigns copy indices {3*r .. 3*r + m_pool[r] - 1} to opponents' unrevealed
// influence cards via a deterministic permutation seeded from state_hash,
// observer, and role — yielding zero copy-index bias and exact b_gain == 0
// under uniform prior.
template <int NPlayers>
class CoupBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kTotalCards; }

  void extract(
      const IGameState& truth_state,
      int observer,
      std::vector<std::vector<int>>* out_hand_counts,
      std::vector<int>* out_remaining,
      std::vector<int>* out_alive) const override;
};

extern template class CoupBeliefLabelExtractor<2>;
extern template class CoupBeliefLabelExtractor<3>;
extern template class CoupBeliefLabelExtractor<4>;

}  // namespace board_ai::coup
