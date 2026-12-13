#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "forestshuffle_state.h"

namespace board_ai::forestshuffle {

// Variable-length Token Transformer + RelationBias encoder for Forest Shuffle (Dual Expansion, 233 cards).
//
// Token header [0..3]:
//   [0] = 1.0f (valid flag)
//   [1] = entity_id  (0=none, 1..160=card kind, 161..254=species)
//   [2] = anchor_id  (0=none, 1..361=1-indexed anchor)
//   [3] = token_type (0=Global, 1=Player, 2=Belief, 3=HandCard, 4=ClearingCard, 5=ForestTree, 6=ForestDweller)
// Features [4..51]: 48 domain features (10 tree syms + 14 tags + species stats + synergy)
// Relations [52..55]:
//   [52]     = rel_key   (1..10=TreeSym, 11..24=PrimaryTag, 0=none)
//   [53..55] = 3 rel_links
//
// Pointer heads (3):
//   Global anchor (idx 0):      head 0 = DrawDeck (0),          head 1 = Done (681)
//   Clearing anchor (1 + k):    head 0 = TakeClearing (1 + k)
//   Hand anchor (161 + k):      head 0 = Side0/Pay/Racc (161+k), head 1 = Side1 (321+k), head 2 = Sapling (481+k)
//   OwnTree anchor (321 + t):   head 0 = PickTree (641 + t)
class ForestShuffleEncoderV1 final : public IFeatureEncoder {
 public:
  enum TokenType {
    kTokGlobal = 0,
    kTokPlayer = 1,
    kTokBelief = 2,
    kTokHandCard = 3,
    kTokClearingCard = 4,
    kTokForestTree = 5,
    kTokForestDweller = 6,
    kNumTokenTypes = 7
  };

  static constexpr int kHeaderDim = 4;
  static constexpr int kFeatureDim = 48;
  static constexpr int kRelKeyCol = kHeaderDim + kFeatureDim;  // 52
  static constexpr int kRelLinkCol = kRelKeyCol + 1;           // 53
  static constexpr int kRelLinkCount = 3;
  static constexpr int kRelMaxId = 24;                         // 1..10 TreeSym, 11..24 Tag
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 56

  static constexpr int kNumEntityIds = 1 + kNumCardKinds + kNumSpecies;  // 255
  static constexpr int kNumPointerHeads = 3;

  // 0-indexed anchor indices (tokens store 1 + anchor_idx in column [2])
  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorClearingBase = 1;
  static constexpr int kAnchorHandBase = 1 + kNumCardKinds;             // 161
  static constexpr int kAnchorTreeBase = 1 + 2 * kNumCardKinds;         // 321
  static constexpr int kNumAnchors = kAnchorTreeBase + kMaxTreesPerPlayer;  // 361

  ForestShuffleEncoderV1();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

// V2 64-dim FP16-aligned Token Transformer + Dual RelationBias encoder (kRelMaxId = 128).
class ForestShuffleEncoder final : public IFeatureEncoder {
 public:
  enum TokenType {
    kTokGlobal = 0,
    kTokPlayer = 1,
    kTokBelief = 2,
    kTokHandCard = 3,
    kTokClearingCard = 4,
    kTokForestTree = 5,
    kTokForestDweller = 6,
    kNumTokenTypes = 7
  };

  static constexpr int kHeaderDim = 4;
  static constexpr int kFeatureDim = 54;
  static constexpr int kRelKeyCol = kHeaderDim + kFeatureDim;    // 58
  static constexpr int kRelLinkCol = kRelKeyCol + 1;             // 59
  static constexpr int kRelLinkCount = 5;                        // [59..63]
  static constexpr int kRelMaxId = 128;                          // Me/Opp Sym, Tag, TreeSlot
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;  // 64

  static constexpr int kNumEntityIds = 1 + kNumCardKinds + kNumSpecies;  // 255
  static constexpr int kNumPointerHeads = 3;

  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorClearingBase = 1;
  static constexpr int kAnchorHandBase = 1 + kNumCardKinds;             // 161
  static constexpr int kAnchorTreeBase = 1 + 2 * kNumCardKinds;         // 321
  static constexpr int kNumAnchors = kAnchorTreeBase + kMaxTreesPerPlayer;  // 361

  ForestShuffleEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker, std::vector<float>* out) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::forestshuffle
