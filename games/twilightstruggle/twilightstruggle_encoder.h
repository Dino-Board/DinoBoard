#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "twilightstruggle_belief.h"
#include "twilightstruggle_state.h"

namespace board_ai::twilightstruggle {

class TwilightStruggleEncoder final : public board_ai::IFeatureEncoder {
 public:
  static constexpr int kTokenDim = 96;
  static constexpr int kHeaderDim = 4;
  static constexpr int kRelKeyCol = 87;
  static constexpr int kRelLinkCol = 88;
  static constexpr int kRelLinkCount = 8;
  static constexpr int kRelMaxId = 92;  // 1..7 = Regions 0..6, 8..91 = Countries 0..83
  static constexpr int kDomainDim = kRelKeyCol - kHeaderDim;  // 83 floats [4..86]
  static constexpr int kMaxTokens = 127;                      // T + 1 <= 128 for FP16 fused attn

  // Strict 3-layer domain indices f[0..82] (absolute token columns = kHeaderDim + f_idx):
  //   kTokGlobal (type 0):   Layer 1 facts [0..81], Layer 3 planned_vp = 82 (abs 86)
  //   kTokRegion (type 1):   Layer 1 facts [0..50], Layer 3 planned_vp = 51 (abs 55)
  //   kTokPlayer (type 2):   Layer 1 facts [0..63], Layer 2 budget_summary [64..66], Layer 3 planned_vp = 67 (abs 71)
  //   kTokCountry (type 3):  Layer 1 facts [0..56], Layer 2 in_budget = 57 (abs 61), Layer 3 planned_vp = 58 (abs 62)
  //   kTokCard (type 4/5):   Layer 1 facts [0..46], Layer 2 budget/disposal [47..50] (abs [51..54]),
  //                          Layer 3 planned_vp = 51 (abs 55)
  static constexpr int kGlobalLayer3Col = 82;
  static constexpr int kRegionLayer3Col = 51;
  static constexpr int kPlayerLayer2Base = 64;
  static constexpr int kPlayerLayer2Count = 3;
  static constexpr int kPlayerLayer3Col = 67;
  static constexpr int kCountryLayer2Col = 57;
  static constexpr int kCountryLayer3Col = 58;
  static constexpr int kCardLayer2Base = 47;   // 47:in_budget, 48:in_space, 49:must_play, 50:unmitigated_suicide
  static constexpr int kCardLayer2Count = 4;
  static constexpr int kCardLayer3Col = 51;    // 51:planned_vp_yield (0 when in_budget==0)

  // Entity ID layout [0 .. 201]:
  //   0        = none
  //   1..84    = Country c (1 + c)
  //   85..194  = Card cid 1..110 (85 + (cid - 1))
  //   195..201 = Region r 0..6 (195 + r)
  static constexpr int kEntityNone = 0;
  static constexpr int kEntityCountryBase = 1;
  static constexpr int kEntityCardBase = 85;
  static constexpr int kEntityRegionBase = 195;
  static constexpr int kNumEntityIds = 202;

  // Token types [0 .. 5]:
  enum TokenType : int {
    kTokGlobal = 0,
    kTokRegion = 1,
    kTokPlayer = 2,
    kTokCountry = 3,
    kTokHandOrActiveCard = 4,
    kTokMacroCard = 5,
    kNumTokenTypes = 6
  };

  // Anchor index layout [0 .. 199] (written as 1 + anchor_idx in col [2]):
  //   0..83    = Country c -> action 116 + c (POINT_NODE)
  //   84..193  = Card idx (cid - 1) -> action idx (SELECT_CARD)
  //   194..199 = Main Region r (0..5) -> action 214 + r (REGION for Chernobyl)
  static constexpr int kAnchorCountryBase = 0;
  static constexpr int kAnchorCardBase = 84;
  static constexpr int kAnchorRegionBase = 194;
  static constexpr int kNumAnchorIds = 200;

  TwilightStruggleEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const board_ai::TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const board_ai::IGameState& masked_state, int perspective_player,
                       const board_ai::IBeliefTracker* tracker,
                       std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  board_ai::TokenLayout layout_;
};

}  // namespace board_ai::twilightstruggle
