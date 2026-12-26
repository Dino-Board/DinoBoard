#ifndef BOARD_AI_GAMES_ARNAK_ARNAK_BELIEF_H_
#define BOARD_AI_GAMES_ARNAK_ARNAK_BELIEF_H_

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "engine/core/belief_evaluator.h"
#include "engine/core/belief_feature_extractor.h"
#include "engine/core/belief_label_extractor.h"
#include "engine/core/belief_sequence.h"
#include "engine/core/belief_tracker.h"
#include "engine/core/game_interfaces.h"
#include "games/arnak/arnak_data.h"
#include "games/arnak/arnak_rules.h"
#include "games/arnak/arnak_state.h"

namespace board_ai::arnak {

// ---- TokenTransformerAutoregressiveBeliefNet Layout Constants (all 8-aligned) -------------------
// 102 physical 2P card instances (0..3 P0 basics, 4..7 P1 basics, 8..26 fears, 27..66 items,
// 67..101 artifacts) give binary 0/1 membership without multiplicity ambiguity.
// Context tokens (26): 2 player accounting + 9 deck/site cohort summaries + 15 recent actions.
constexpr int kBeliefSamples = 128;
constexpr int kBeliefSegments = 1;  // 2P: predict single opponent hand[1 - observer]
constexpr int kBeliefCardClasses = kNumCardInstances;  // 102
constexpr int kBeliefCardTokens = kNumCardInstances;   // 102
constexpr int kBeliefContextTokens = 26;
constexpr int kBeliefNumTokens = kBeliefCardTokens + kBeliefContextTokens;  // 128
constexpr int kBeliefTokenDim = 64;
constexpr int kBeliefFeatureDim = kBeliefNumTokens * kBeliefTokenDim;  // 8192
constexpr int kMaxRecentPublicActions = 15;

// ---- Ordered Deck Cohort, Card Ownership Accounting & Public Action History ---------------------
enum class DeckCohortKind : std::uint8_t {
  kInitialOrUnknown = 0,
  kBoughtBottomItem = 1,
  kPlacedTopCard = 2,
  kRoundEndShuffled = 3,
};

struct DeckCohort {
  DeckCohortKind kind = DeckCohortKind::kInitialOrUnknown;
  std::int16_t remaining_slots = 0;  // Remaining physical cards in this batch
  bool exact_known = false;          // True if remaining cards equal known_cards exactly
  std::vector<std::int8_t> known_cards{};
};

struct PlayerCardAccounting {
  // 1 if card instance is publicly confirmed in player's deck+hand+play_area (minus exiles).
  std::array<std::int8_t, kNumCardInstances> owned_known{};
  // 1 if card instance is guaranteed in player's hand right now (strict subset of truth hand[p]).
  std::array<std::int8_t, kNumCardInstances> hand_known{};
  // Unidentified dark acquisitions not yet bound to a specific revealed instance ID in play/exile.
  // Keeping all unbound fear (8..26 in fear_deck) and dark-drawn items/artifacts in the candidate
  // pool guarantees truth_state.hand[opp] is 100% always a subset of Problem::pool.
  std::int8_t unidentified_fear_count = 0;
  std::int8_t unidentified_item_count = 0;
  std::int8_t unidentified_artifact_count = 0;
  std::int8_t last_kept_hand_count = 0;
};

// Bitmask flags for PublicActionRecord::travel_signals
constexpr std::uint8_t kSignalBoot = 1u << 0;
constexpr std::uint8_t kSignalCar = 1u << 1;
constexpr std::uint8_t kSignalBoat = 1u << 2;
constexpr std::uint8_t kSignalPlane = 1u << 3;
constexpr std::uint8_t kSignalPaidCoinsForPlane = 1u << 4;

struct PublicActionRecord {
  std::int8_t actor = -1;
  std::int8_t round = 0;
  std::int8_t category = 0;          // ArnakActionCategory (1..12)
  std::int8_t target_id = -1;        // Site / research node / market slot / card / temple stack
  std::int8_t aux_id = -1;           // Secondary arg (card design, assistant id, bonus kind)
  std::uint8_t travel_signals = 0;   // Spent travel icons + kSignalPaidCoinsForPlane bit
  std::int16_t step = 0;
};

struct ArnakBeliefMemory {
  int observer = 0;
  std::array<PlayerCardAccounting, kNumPlayers> players{};
  std::array<std::vector<DeckCohort>, kNumPlayers> deck_cohorts{};  // Top [0] -> Bottom [back]
  std::vector<std::int8_t> known_l1_site_bottom{};  // Guiding Stone / Skull L1 bottom queue
  std::vector<std::int8_t> known_l2_site_bottom{};  // Guiding Skull L2 bottom queue
  std::vector<PublicActionRecord> recent_public_actions{};  // Oldest -> newest (max 15)
  std::array<std::array<float, kNumCardInstances>, kNumPlayers> hand_priors{};
};

// ---- Event Protocol & Candidate Pool Builders (for GameBundle::install_event_protocol) ----------
std::vector<PublicEvent> extract_arnak_public_events(const IGameState& state_before,
                                                     ActionId action,
                                                     const IGameState& state_after,
                                                     int perspective_player);

// Builds the unseen candidate pool [102] for observer: excludes public board/play_area/exile cards,
// observer's visible hand/pending_private cards, and observer's exclusive basic starters (0..3 or
// 4..7), while retaining all possible dark fear/item/artifact draws so truth_state.hand[opp] is
// strictly a subset of out_pool in both IBeliefLabelExtractor and prepare_for_root.
std::array<int, kNumCardInstances> compute_unseen_card_pool(const ArnakState& state, int observer,
                                                            const ArnakBeliefMemory* mem = nullptr);

// ---- ArnakBeliefTracker (O(1) clone via shared_ptr root sample cache) ---------------------------
class ArnakBeliefTracker final : public IBeliefTracker {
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
    return std::make_unique<ArnakBeliefTracker>(*this);
  }
  AnyMap serialize() const override;

  // Read-only query API for ArnakEncoder (PV network) and ArnakBeliefFeatureExtractor
  const ArnakBeliefMemory& memory() const noexcept { return mem_; }
  const PlayerCardAccounting& player_accounting(int player) const noexcept {
    return mem_.players[static_cast<std::size_t>(player & 1)];
  }
  const std::vector<DeckCohort>& deck_cohorts(int player) const noexcept {
    return mem_.deck_cohorts[static_cast<std::size_t>(player & 1)];
  }
  float card_in_opp_hand_prior(int observer, int card_inst) const noexcept;
  std::vector<std::int8_t> known_deck_bottom_cards(int player) const;
  std::vector<std::int8_t> known_deck_top_cards(int player) const;
  const std::vector<std::int8_t>& known_site_bottom_tiles(int tier) const noexcept {
    return (tier == 2) ? mem_.known_l2_site_bottom : mem_.known_l1_site_bottom;
  }
  const std::vector<PublicActionRecord>& recent_actions() const noexcept {
    return mem_.recent_public_actions;
  }

 private:
  using SampleBatch = std::vector<std::vector<std::vector<int>>>;

  ArnakBeliefMemory mem_{};
  std::shared_ptr<const SampleBatch> root_samples_{};
  int samples_observer_ = -1;
  StateHash64 samples_state_hash_ = 0;
};

// ---- ArnakBeliefFeatureExtractor & ArnakBeliefLabelExtractor ------------------------------------
class ArnakBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  int feature_dim() const override { return kBeliefFeatureDim; }
  int output_logit_count() const override { return kBeliefCardClasses; }
  BeliefSequenceLayout sequence_layout() const override {
    return {kBeliefCardClasses, kBeliefSegments};
  }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

class ArnakBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kBeliefCardClasses; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts, std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

}  // namespace board_ai::arnak

#endif  // BOARD_AI_GAMES_ARNAK_ARNAK_BELIEF_H_
