#pragma once

#include <memory>
#include <random>
#include <unordered_set>
#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/feature_encoder.h"
#include "../../engine/core/game_interfaces.h"
#include "splendor_v2_belief.h"
#include "splendor_v2_state.h"

namespace board_ai::splendor_v2 {

template <int NPlayers>
class SplendorV2FeatureEncoder final : public IFeatureEncoder {
 public:
  using Cfg = SplendorV2Config<NPlayers>;
  int action_space() const override { return Cfg::kActionSpace; }
  int feature_dim() const override { return Cfg::kFeatureDim; }

  void encode_features(
      const IGameState& state,
      int perspective_player,
      const IBeliefTracker* tracker,
      std::vector<float>* out) const override;
};

template <int NPlayers>
class SplendorV2TokenEncoder final : public IFeatureEncoder {
 public:
  using Cfg = SplendorV2Config<NPlayers>;

  enum TokenType {
    kGlobalToken = 0,
    kPlayerToken,
    kCardToken,
    kNobleToken,
    kDeckToken,
    kTokenTypeCount
  };
  enum PointerHead {
    kBuyHead = 0,
    kReserveFaceupHead,
    kReserveDeckHead,
    kChooseNobleHead,
    kPointerHeadCount
  };

  static constexpr int kSeatSlots = 4;
  static constexpr int kGlobalFeatures = 27;
  static constexpr int kPlayerFeatures = 21;
  static constexpr int kCardFeatures = 28;
  static constexpr int kNobleFeatures = 10;
  static constexpr int kDeckFeatures = 4;
  static constexpr int kTokenDim = 2 + kCardFeatures;  // 30

  static constexpr int kPlayerBase = 1;
  static constexpr int kTableauBase = kPlayerBase + Cfg::kPlayers;
  static constexpr int kReservedBase = kTableauBase + 12;
  static constexpr int kNobleBase = kReservedBase + 3 * Cfg::kPlayers;
  static constexpr int kDeckBase = kNobleBase + Cfg::kNobleCount;
  static constexpr int kNumTokens = kDeckBase + 3;
  static constexpr int kFeatureDim = kNumTokens * kTokenDim;

  SplendorV2TokenEncoder();

  int action_space() const override { return Cfg::kActionSpace; }
  int feature_dim() const override { return kFeatureDim; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(
      const IGameState& state,
      int perspective_player,
      const IBeliefTracker* tracker,
      std::vector<float>* out) const override;

 private:
  TokenLayout layout_;
};

extern template class SplendorV2FeatureEncoder<2>;
extern template class SplendorV2FeatureEncoder<3>;
extern template class SplendorV2FeatureEncoder<4>;
extern template class SplendorV2TokenEncoder<2>;
extern template class SplendorV2TokenEncoder<3>;
extern template class SplendorV2TokenEncoder<4>;

}  // namespace board_ai::splendor_v2
