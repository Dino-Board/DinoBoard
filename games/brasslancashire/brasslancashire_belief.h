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
#include "brasslancashire_state.h"

namespace board_ai::brasslancashire {

constexpr int kBeliefClasses = kMaxDeckSize;       // 64 physical card slots (2p: 40, 3p: 54, 4p: 64 active)
constexpr int kBeliefSamples = 128;
constexpr int kBeliefMaxHistory = 19;
constexpr int kBeliefCardTokens = kBeliefClasses;  // 64
constexpr int kBeliefContextTokens = 24;           // 1 global + 4 relative-seat players + 19 recent events
constexpr int kBeliefNumTokens = kBeliefCardTokens + kBeliefContextTokens;  // 88
constexpr int kBeliefTokenDim = 48;
constexpr int kBeliefFeatureDim = kBeliefNumTokens * kBeliefTokenDim;       // 4224

struct BrassLancashireEventRecord {
  std::int32_t step = 0;
  std::int8_t kind = 0;          // 1 = card_discarded, 2 = tile_built, 3 = link_built, 4 = cards_drawn
  std::int8_t actor = -1;
  std::int8_t era = 0;
  std::int8_t round = 1;
  std::int8_t macro_or_ind = -1; // macro_action for discard, industry for tile_built, drawn_count for cards_drawn
  std::int8_t card_or_city = -1; // card_type (0..23) for discard, city (0..18) for tile_built, city_a for link
  std::int8_t target_loc = -1;   // target_loc for discard, city_b for link_built, -1 otherwise
  std::int8_t in_network = 0;
  std::int8_t flags = 0;         // bit0 = is_double for tile_built
};

template <int NPlayers>
struct BrassLancashireBeliefMemory {
  int era = kEraCanal;
  int total_events = 0;
  std::array<std::array<std::int16_t, kNumCardTypes>, NPlayers> build_played{};
  std::array<std::array<std::int16_t, kNumCardTypes>, NPlayers> fuel_discarded{};
  std::array<std::array<std::int16_t, kNumCities>, NPlayers> missed_build_opp{};
  std::array<std::array<std::int8_t, kNumCities>, NPlayers> link_reached_unbuilt{};
  std::array<std::array<std::int16_t, kNumCities>, NPlayers> off_net_builds{};
  std::array<std::array<std::int16_t, kNumCities>, NPlayers> high_val_fuel_discard_city{};
  std::array<std::array<std::int16_t, kNumCities>, NPlayers> draws_since_db_city{};
  std::array<std::array<std::int16_t, kNumIndustries>, NPlayers> draws_since_db_ind{};
  std::array<std::int16_t, NPlayers> loans_taken{};
  std::array<std::int16_t, NPlayers> passes_count{};
  std::array<std::int16_t, NPlayers> double_build_count{};
  std::array<std::int16_t, NPlayers> develop_count{};
  std::array<std::int16_t, NPlayers> cards_played_era{};
  std::array<std::int16_t, NPlayers> cards_drawn_era{};
  std::array<std::int16_t, NPlayers> tracked_hand_size{};
  std::array<std::int32_t, NPlayers> est_fresh_milli{};
  std::deque<BrassLancashireEventRecord> history;

  BrassLancashireBeliefMemory() { reset_for_era(kEraCanal); }

  void reset_for_era(int new_era) {
    era = new_era;
    total_events = 0;
    for (int p = 0; p < NPlayers; ++p) {
      build_played[static_cast<std::size_t>(p)].fill(0);
      fuel_discarded[static_cast<std::size_t>(p)].fill(0);
      missed_build_opp[static_cast<std::size_t>(p)].fill(0);
      link_reached_unbuilt[static_cast<std::size_t>(p)].fill(0);
      off_net_builds[static_cast<std::size_t>(p)].fill(0);
      high_val_fuel_discard_city[static_cast<std::size_t>(p)].fill(0);
      draws_since_db_city[static_cast<std::size_t>(p)].fill(-1);
      draws_since_db_ind[static_cast<std::size_t>(p)].fill(-1);
      loans_taken[static_cast<std::size_t>(p)] = 0;
      passes_count[static_cast<std::size_t>(p)] = 0;
      double_build_count[static_cast<std::size_t>(p)] = 0;
      develop_count[static_cast<std::size_t>(p)] = 0;
      cards_played_era[static_cast<std::size_t>(p)] = 0;
      cards_drawn_era[static_cast<std::size_t>(p)] = 0;
      tracked_hand_size[static_cast<std::size_t>(p)] = kHandSize;
      est_fresh_milli[static_cast<std::size_t>(p)] = 0;
    }
    history.clear();
  }

  float old_card_retention_ratio(int p, int current_hand_size) const {
    const int h = std::max(1, current_hand_size);
    const float fresh = static_cast<float>(est_fresh_milli[static_cast<std::size_t>(p)]) / 1000.0f;
    const float frac = fresh / static_cast<float>(h);
    return 1.0f - (frac < 0.0f ? 0.0f : (frac > 1.0f ? 1.0f : frac));
  }
};

template <int NPlayers>
class BrassLancashireBeliefTracker final : public IBeliefTracker {
 public:
  using Cfg = BrassLancashireConfig<NPlayers>;
  using Memory = BrassLancashireBeliefMemory<NPlayers>;

  void init(IGameState& state, int perspective, const AnyMap& payload) override;
  AnyMap pack_init_payload(const IGameState& gt_state, int perspective) const override;
  void observe_public_event(int actor, ActionId action,
                            const std::vector<PublicEvent>& events) override;
  void randomize_unseen(IGameState& state, int observer, std::mt19937_64& rng) const override;
  void prepare_for_root(const IGameState& root_state, int root_player,
                        const IBeliefFeatureExtractor* extractor,
                        const IBeliefEvaluator* evaluator) override;
  std::unique_ptr<IBeliefTracker> clone() const override {
    return std::make_unique<BrassLancashireBeliefTracker<NPlayers>>(*this);
  }
  AnyMap serialize() const override;

  const Memory& memory() const { return mem_; }

 private:
  Memory mem_{};
  std::shared_ptr<const std::vector<std::vector<std::vector<int>>>> samples_;
  int samples_observer_ = -1;
  StateHash64 samples_state_ = 0;
};

// Token-Transformer autoregressive belief feature extractor (unified across 2p / 3p / 4p):
//   88 tokens x 48 floats = 4224 floats:
//     [0..63]  : 64 physical card tokens (active mask, card-type attributes, public discard / own hand /
//                unseen pool membership, symmetric type counts, network/slot/tell signals; zero cid noise)
//     [64]     : 1 global era/round/phase/market/deck context token
//     [65..68] : 4 relative-seat player summary tokens (0 = observer, 1..NPlayers-1 = opps, padded 0)
//     [69..87] : 19 recent public event tokens (most recent first)
template <int NPlayers>
class BrassLancashireBeliefFeatureExtractor final : public IBeliefFeatureExtractor {
 public:
  static constexpr int kCardTokens = kBeliefCardTokens;
  static constexpr int kNumTokens = kBeliefNumTokens;
  static constexpr int kTokenDim = kBeliefTokenDim;
  static constexpr int kFeatureDim = kBeliefFeatureDim;

  int feature_dim() const override { return kFeatureDim; }
  int output_logit_count() const override { return kBeliefClasses; }
  BeliefSequenceLayout sequence_layout() const override {
    return {kBeliefClasses, NPlayers - 1};
  }
  void extract(const IGameState& masked_state, int perspective_player,
               const IBeliefTracker* tracker, std::vector<float>* out) const override;
};

template <int NPlayers>
class BrassLancashireBeliefLabelExtractor final : public IBeliefLabelExtractor {
 public:
  int label_class_count() const override { return kBeliefClasses; }
  void extract(const IGameState& truth_state, int observer,
               std::vector<std::vector<int>>* out_hand_counts,
               std::vector<int>* out_remaining,
               std::vector<int>* out_alive) const override;
};

extern template class BrassLancashireBeliefTracker<2>;
extern template class BrassLancashireBeliefTracker<3>;
extern template class BrassLancashireBeliefTracker<4>;
extern template class BrassLancashireBeliefFeatureExtractor<2>;
extern template class BrassLancashireBeliefFeatureExtractor<3>;
extern template class BrassLancashireBeliefFeatureExtractor<4>;
extern template class BrassLancashireBeliefLabelExtractor<2>;
extern template class BrassLancashireBeliefLabelExtractor<3>;
extern template class BrassLancashireBeliefLabelExtractor<4>;

}  // namespace board_ai::brasslancashire
