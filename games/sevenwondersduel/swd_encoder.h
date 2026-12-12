#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "swd_state.h"

namespace board_ai::sevenwondersduel {

// Strategy-driven variable-length Token Transformer + 2D Pyramid RelativePositionBias
// + RelationBias encoder for 7 Wonders Duel (Base + Pantheon + Agora).
//
// Token layout (token_dim = 80, 8-aligned for FP16 Tensor Cores):
//   Header [0..6]:
//     [0] = 1.0f (valid)
//     [1] = entity_id  (0=none/anonymous, 1..183=material index + 1)
//     [2] = anchor_id  (0=none, 1=Global, 2..184=Material 0..182, 185..190=Chamber 0..5,
//                       191..196=PantheonSlot 0..5, 197..198=Player 0..1)
//     [3] = token_type (0..10)
//     [4] = has_pos    (1.0f for draft pyramid cards, 0.0f otherwise)
//     [5] = pos_x      (column 1..13 for draft cards)
//     [6] = pos_y      (row 1..7 for draft cards)
//   Domain features [7..75]: 69 strategy features
//   Relations [76..79]:
//     [76]     = rel_key (0=none, 1..91=BuildingId, 92..97=Chamber 0..5, 98..102=PantheonType 1..5, 103..107=Resource 0..4)
//     [77..79] = 3 rel_links
//
// Pointer heads (4):
//   Global anchor (0):         head 0 = kConfirm, head 1 = kConspiratorPlace, head 2 = kConspire
//   Building anchor (1+16+b):  head 0 = Construct/Choose/Swap/Take, head 1 = Discard, head 2 = UseForWonder, head 3 = UseForConspiracy
//   Other material anchor:     head 0 = Entity action (Select/Activate/Trigger/Choose)
//   Chamber anchor (184+c):    head 0 = kChamberBase+c (Place/Remove/MoveDst/DecreeSrc), head 1 = kChamberAltBase+c (MoveSrc/DecreeDst)
//   PantheonSlot (190+s):      head 0 = kPantheonSlotBase+s (ChooseAndPlaceDivinity space)
//   Player anchor (196+p):     head 0 = kStartPlayerBase+p (SelectStartPlayer seat-equivariant pointer!)
//   Remaining 61 rare discrete atoms (Minerva, AgePos, MilToken, DivDeck, Remnant, Payment) use the global head.
class SevenWondersDuelTokenEncoder final : public IFeatureEncoder {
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
  static constexpr int kFeatureDim = 69;
  static constexpr int kRelKeyCol = kHeaderDim + kFeatureDim;    // 76
  static constexpr int kRelLinkCol = kRelKeyCol + 1;             // 77
  static constexpr int kRelLinkCount = 3;
  static constexpr int kRelMaxId = 107;  // 1..91 buildings, 92..97 chambers, 98..102 pantheon types, 103..107 resources
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 80 (8-aligned)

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
  static constexpr int kRelBuildingBase = 1;    // 1..91
  static constexpr int kRelChamberBase = 92;    // 92..97
  static constexpr int kRelDivTypeBase = 98;    // 98..102 (types 1..5)
  static constexpr int kRelResourceBase = 103;  // 103..107 (Clay..Papyrus = res 1..5)

  SevenWondersDuelTokenEncoder();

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
