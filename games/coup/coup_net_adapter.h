#pragma once

#include <vector>

#include "../../engine/core/belief_tracker.h"
#include "../../engine/core/feature_encoder.h"
#include "../../engine/core/game_interfaces.h"
#include "coup_belief.h"
#include "coup_state.h"

namespace board_ai::coup {

// Strategy-Driven Token Transformer + RelationBias encoder V2 (spec §3).
//
// Emits variable-length structured tokens (10..15 in 2P, 11..16 in 3P,
// 12..17 in 4P):
//   - Type 0: Global          (1 token, entity=1, anchor=0)
//   - Type 1: RolePool        (5 tokens, entity=2..6, anchor=7..11, rel_key=1..5)
//   - Type 2: Player          (N tokens, entity=7/8, anchor=1+abs_seat, rel_key=6+pi)
//   - Type 3: MyInfluenceSlot (2 tokens, entity=9, anchor=5+sl, rel_key=0)
//   - Type 4: HistoryEvent    (0..5 tokens, entity=10, anchor=0, rel_key=0)
//
// Token columns (kTokenDim = 80 = 10 * 8 FP16 Tensor Core aligned):
//   [0..3]   Header: [0]=1.0f valid, [1]=entity_id, [2]=anchor_id, [3]=token_type
//   [4..73]  70 type-specific domain features
//   [74]     relation_key_column  (1..5 = Roles 0..4, 6..9 = Relative Players 0..3)
//   [75..79] relation_link_column (5 relation links, relation_max_id = 16)
template <int NPlayers>
class CoupFeatureEncoder final : public IFeatureEncoder {
 public:
  using Cfg = CoupConfig<NPlayers>;

  enum TokenType : int {
    kTokGlobal = 0,
    kTokRolePool = 1,
    kTokPlayer = 2,
    kTokMySlot = 3,
    kTokHistory = 4,
    kNumTokenTypes = 5,
  };

  static constexpr int kHeaderDim = 4;
  static constexpr int kDomainFeatDim = 70;
  static constexpr int kRelKeyCol = kHeaderDim + kDomainFeatDim;  // 74
  static constexpr int kRelLinkCol = kRelKeyCol + 1;              // 75
  static constexpr int kRelLinkCount = 5;
  static constexpr int kRelMaxId = 16;
  static constexpr int kTokenDim = kRelLinkCol + kRelLinkCount;   // 80

  // Entity IDs: 0=pad, 1=Global, 2..6=Roles 0..4, 7=SelfPlayer, 8=OppPlayer,
  // 9=MySlot, 10=HistoryEvent (size 12).
  static constexpr int kNumEntityIds = 12;
  static constexpr int kNumAnchorIds = 11;
  static constexpr int kNumPointerHeads = 7;

  // Relation keys: 1..5 = Roles 0..4; 6..9 = Relative Players pi = 0..3.
  static constexpr int kRelRoleBase = 1;
  static constexpr int kRelPlayerBase = 6;

  CoupFeatureEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(
      const IGameState& masked_state,
      int perspective_player,
      const IBeliefTracker* tracker,
      std::vector<float>* out) const override;

 private:
  TokenLayout layout_;
};

extern template class CoupFeatureEncoder<2>;
extern template class CoupFeatureEncoder<3>;
extern template class CoupFeatureEncoder<4>;

}  // namespace board_ai::coup
