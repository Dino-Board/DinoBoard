#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "wingspan_state.h"

namespace board_ai::wingspan {

// 112-dim FP16-aligned variable-length Token Transformer + RelationBias encoder for Wingspan (2P).
//
// Per-token layout (kTokenDim = 112, exact multiple of 8 for FP16 Tensor Cores):
//   [0..3]     Header (4):
//                [0] = 1.0f (valid flag)
//                [1] = entity_id  (0=none, 1..180=Bird, 181..206=Bonus, 207..222=Goal,
//                                  223..227=FoodType, 228..233=DieFace)
//                [2] = anchor_id  (0=unanchored, 1 + anchor_idx = 1-based anchor)
//                [3] = token_type (0..10)
//   [4..104]   Domain & tactical features (101 floats, perspective-rotated, zero hidden leakage,
//              including survival-aware known+maybe opp hand, exact analytical white bonus EV,
//              unseen bird/bonus pool stats, tray threat & feeder free-reroll gifting, full-game
//              projected VP, 2P green goal zero-out trap, and subphase/interrupt disambiguation)
//   [105]      rel_key        (0..64; 0 = none)
//   [106..111] rel_links[0..5] (6 relation links in 0..64; 0 = none)
//
// Relation ID namespace (kRelMaxId = 64, strictly seat-disjoint habitats):
//   1..3   = me Habitat 0..2 (Forest, Grassland, Wetland)
//   4..6   = opp Habitat 0..2 (Forest, Grassland, Wetland)
//   7..11  = FoodType 0..4
//   12..16 = NestType 0..4 (Bowl, Cavity, Ground, Platform, Wild)
//   17..42 = OwnBonusCard 0..25
//   43..46 = RoundGoal 0..3
class WingspanEncoder final : public IFeatureEncoder {
 public:
  enum TokenType : int {
    kTokGlobal = 0,
    kTokPlayer = 1,
    kTokRoundGoal = 2,
    kTokHabitatRow = 3,
    kTokFoodSupply = 4,
    kTokFeederFace = 5,
    kTokTrayOrDisplayBird = 6,
    kTokHandBird = 7,
    kTokBonusCard = 8,
    kTokBoardBird = 9,
    kTokOppKnownHandBird = 10,
    kNumTokenTypes = 11,
  };

  static constexpr int kHeaderDim = 4;
  static constexpr int kFeatureDim = 101;
  static constexpr int kRelKeyCol = kHeaderDim + kFeatureDim;    // 105
  static constexpr int kRelLinkCol = kRelKeyCol + 1;             // 106
  static constexpr int kRelLinkCount = 6;                        // [106..111]
  static constexpr int kRelMaxId = 64;
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 112 (% 8 == 0)

  // Entity ID layout
  static constexpr int kEntNone = 0;
  static constexpr int kEntBirdBase = 1;                                // 1..180
  static constexpr int kEntBonusBase = kEntBirdBase + kNumBirds;        // 181..206
  static constexpr int kEntGoalBase = kEntBonusBase + kNumBonuses;      // 207..222
  static constexpr int kEntFoodBase = kEntGoalBase + kNumGoals;         // 223..227
  static constexpr int kEntDieFaceBase = kEntFoodBase + kNumFoods;      // 228..233
  static constexpr int kNumEntityIds = kEntDieFaceBase + kNumDieFaces;  // 234

  // Pointer heads (2) & 0-indexed anchor table (tokens store 1 + anchor_idx in col [2]):
  static constexpr int kNumPointerHeads = 2;
  static constexpr int kAnchorBirdBase = 0;                                        // 0..179
  static constexpr int kAnchorTrayBase = kAnchorBirdBase + kNumBirds;              // 180..182
  static constexpr int kAnchorSlotBase = kAnchorTrayBase + kTraySize;              // 183..197
  static constexpr int kAnchorHabBase = kAnchorSlotBase + kNumBoardSlots;          // 198..200
  static constexpr int kAnchorDieFaceBase = kAnchorHabBase + kNumHabitats;         // 201..206
  static constexpr int kAnchorFoodBase = kAnchorDieFaceBase + kNumDieFaces;        // 207..211
  static constexpr int kAnchorBonusBase = kAnchorFoodBase + kNumFoods;             // 212..237
  static constexpr int kNumAnchors = kAnchorBonusBase + kNumBonuses;               // 238

  WingspanEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::wingspan
