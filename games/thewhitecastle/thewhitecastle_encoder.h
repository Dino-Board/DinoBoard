#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "thewhitecastle_data.h"

namespace board_ai::thewhitecastle {

// Full-dense TokenTransformer + RelationBias encoder for The White Castle.
// Layout (FP16 8-aligned):
//   kHeader = 4 ([valid, entity_id, anchor_id(1-based), token_type])
//   kFeatures = 87 (cols 4..90)
//   kRelKeyCol = 91, kRelLinkCol = 92, kRelLinkCount = 4 (cols 92..95), kRelMaxId = 64
//   kTokenDim = 96
class TheWhiteCastleEncoder final : public IFeatureEncoder {
 public:
  static constexpr int kHeader = 4;
  static constexpr int kFeatures = 87;
  static constexpr int kRelKeyCol = 91;
  static constexpr int kRelLinkCol = 92;
  static constexpr int kRelLinkCount = 4;
  static constexpr int kRelMaxId = 64;
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 96

  // 10 Token Types (SelfPlayer and OppPlayer separated for type_pool isolation)
  static constexpr int kTypeGlobal = 0;
  static constexpr int kTypeSelfPlayer = 1;
  static constexpr int kTypeOppPlayer = 2;
  static constexpr int kTypeBridgeDie = 3;
  static constexpr int kTypeCastleRoom = 4;
  static constexpr int kTypeCastleDieSlot = 5;
  static constexpr int kTypeGarden = 6;
  static constexpr int kTypeYardAndBoardSpace = 7;
  static constexpr int kTypePersonalDomainRow = 8;
  static constexpr int kTypePersonalActionAndDraftPair = 9;
  static constexpr int kNumTokenTypes = 10;

  // Entity IDs (0 = pad & all homogeneous slots to prevent slot memorization)
  static constexpr int kEntGlobal = 1;
  static constexpr int kEntSelf = 2;
  static constexpr int kEntOpp = 3;
  static constexpr int kEntGate = 4;
  static constexpr int kEntDaimyo = 5;
  static constexpr int kEntOutside0 = 6;
  static constexpr int kEntOutside1 = 7;
  static constexpr int kEntWell = 8;
  static constexpr int kNumEntityIds = 16;

  // 1-based Anchor IDs (40 anchors x 11 pointer heads)
  static constexpr int kAnchorDraftPairBase = 1;     // 1..5   (5)
  static constexpr int kAnchorCastleRoomBase = 6;    // 6..12  (7: Gate, S0..S2, D0..D1, Daimyo)
  static constexpr int kAnchorCastleDieSlotBase = 13;// 13..25 (13: slots 0..12)
  static constexpr int kAnchorGardenBase = 26;       // 26..31 (6)
  static constexpr int kAnchorYardBase = 32;         // 32..34 (3)
  static constexpr int kAnchorOutsideBase = 35;      // 35..36 (2)
  static constexpr int kAnchorWell = 37;             // 37     (1)
  static constexpr int kAnchorSelfDomainBase = 38;   // 38..40 (3)
  static constexpr int kNumAnchors = 40;
  static constexpr int kNumPointerHeads = 11;

  TheWhiteCastleEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state,
                       int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::thewhitecastle
