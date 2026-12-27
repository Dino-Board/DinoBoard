#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "swd_state.h"

namespace board_ai::sevenwondersduel {

// V2 Strategy-driven variable-length Token Transformer + 2D Pyramid RelativePositionBias
// + RelationBias encoder for 7 Wonders Duel 4-Mode Mix (Base, Pantheon, Agora, Pantheon+Agora).
//
// Token layout (token_dim = 112, 8-aligned for FP16 Tensor Cores):
//   Header [0..6]:
//     [0] = 1.0f (valid)
//     [1] = entity_id  (0=none/anonymous, 1..183=material index + 1)
//     [2] = anchor_id  (0=none, 1=Global, 2..184=Material 0..182, 185..190=Chamber 0..5,
//                       191..196=PantheonSlot 0..5, 197..198=Player 0..1)
//     [3] = token_type (0..10)
//     [4] = has_pos    (1.0f for draft pyramid cards, 0.0f otherwise)
//     [5] = pos_x      (column 1..13 for draft cards)
//     [6] = pos_y      (row 1..7 for draft cards)
//   Domain features [7..106]: 100 strategy features ([0..91] + [92..99] Layer 2/3 budget channels)
//   Relations [107..111]:
//     [107]      = rel_key (0=none, 1..91=BuildingId, 92..97=Chamber 0..5,
//                           98..102=PantheonType 1..5, 103..107=Resource 0..4,
//                           108..115=GuildTarget 0..7, 116..140=DraftSlot 0..24)
//     [108..111] = 4 rel_links
//
// Disabled expansion hygiene:
//   - Omits all Zone::kExcluded materials.
//   - Omits kTokChamber tokens when !has_agora.
//   - Omits kTokPantheonSlot tokens when !has_pantheon.
class SevenWondersDuelV2TokenEncoder final : public IFeatureEncoder {
 public:
  enum TokenType {
    kTokGlobal = 0,
    kTokDecision = 1,
    kTokPlayer = 2,
    kTokChamber = 3,
    kTokPantheonSlot = 4,
    kTokDraftCard = 5,
    kTokWonder = 6,
    kTokProgress = 7,
    kTokDivinity = 8,
    kTokConspiracy = 9,
    kTokBuiltCard = 10,
    kNumTokenTypes = 11,
  };

  static constexpr int kHeaderDim = 7;
  static constexpr int kFeatureDim = 100;
  static constexpr int kRelKeyCol = kHeaderDim + kFeatureDim;    // 107
  static constexpr int kRelLinkCol = kRelKeyCol + 1;             // 108
  static constexpr int kRelLinkCount = 4;
  static constexpr int kRelMaxId = 140;
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 112 (8-aligned)

  static constexpr int kNumEntityIds = 1 + kMaterialCount;       // 184
  static constexpr int kNumPointerHeads = 4;

  // 0-indexed anchor ids (stored as 1 + idx in column [2])
  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorMaterialBase = 1;                        // 1..183
  static constexpr int kAnchorChamberBase = 1 + kMaterialCount;        // 184..189
  static constexpr int kAnchorPantheonBase = kAnchorChamberBase + 6;   // 190..195
  static constexpr int kAnchorPlayerBase = kAnchorPantheonBase + 6;    // 196..197
  static constexpr int kNumAnchors = kAnchorPlayerBase + 2;            // 198

  // Relation ID namespaces
  static constexpr int kRelBuildingBase = 1;       // 1..91
  static constexpr int kRelChamberBase = 92;       // 92..97
  static constexpr int kRelDivTypeBase = 98;       // 98..102 (types 1..5)
  static constexpr int kRelResourceBase = 103;     // 103..107 (Clay..Papyrus = res 1..5)
  static constexpr int kRelGuildTargetBase = 108;  // 108..115 (Yellow, BrownGrey, Wonders, Blue, Green, Coins, Red, GrandTemple)
  static constexpr int kRelDraftSlotBase = 116;    // 116..140 (Pyramid draft slots 0..24)

  SevenWondersDuelV2TokenEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::sevenwondersduel
