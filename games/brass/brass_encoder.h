#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "brass_data.h"

namespace board_ai::brass {

// Graph-sparse Token + Relation encoder for Brass: Birmingham (2p).
//
// Token types (8 types; types 0..2 are Star-Global Hubs with global_token_types = 3):
//   0: Global         (1 token)   - era, round, phase, pending prefix, markets, deck, wild pools
//   1: Player         (2 tokens)  - perspective first, opponent second (cash, spent, income, VP, links, mat summary)
//   2: IndustryTrack  (6 tokens)  - 6 industries (anchor -> Pick Industry 76..81, rel_key = 28 + ind)
//   3: Location       (27 tokens) - 20 towns + 2 farm breweries + 5 merchants (rel_key = 1 + loc)
//   4: MerchantSlot   (5 tokens)  - active 2p merchant tiles (anchor -> Pick Merchant 121..125, rel_link -> merchant loc)
//   5: BoardSlot      (49 tokens) - all 49 build spaces (anchor -> Pick Slot 27..75, rel_link -> town + allowed inds)
//   6: Link           (32..38)    - current-era / owned links (anchor -> Pick Link 82..120, rel_link -> 2..3 ends)
//   7: HandCard       (0..8)      - distinct card kinds in perspective's hand (anchor -> Pick Card 7..26, rel_link -> town/ind)
//
// All 128 actions are bound 1-to-1 to semantic token pointer heads.
class BrassTokenEncoder final : public IFeatureEncoder {
 public:
  static constexpr int kHeader = 4;        // [valid, entity_id, anchor_id(1-based), token_type]
  static constexpr int kFeatures = 40;     // type-specific features [4..43]
  static constexpr int kRelKeyCol = 44;
  static constexpr int kRelLinkCol = 45;
  static constexpr int kRelLinkCount = 3;
  static constexpr int kRelMaxId = 34;     // 1..27 locations, 28..33 industries
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 48

  static constexpr int kTypeGlobal = 0;
  static constexpr int kTypePlayer = 1;
  static constexpr int kTypeIndustry = 2;
  static constexpr int kTypeLocation = 3;
  static constexpr int kTypeMerchantSlot = 4;
  static constexpr int kTypeBoardSlot = 5;
  static constexpr int kTypeLink = 6;
  static constexpr int kTypeHandCard = 7;
  static constexpr int kNumTokenTypes = 8;
  static constexpr int kGlobalTokenTypes = 3;

  // Entity ids (0 = pad):
  //   1..27   Locations (27)
  //   28..33  Industries (6)
  //   34..53  CardKinds (20)
  //   54..92  Links (39)
  //   93..141 BoardSlots (49)
  //   142..146 MerchantSlots (5)
  //   147     Global
  //   148     Self player
  //   149     Opponent player
  static constexpr int kEntLocBase = 1;
  static constexpr int kEntIndBase = 28;
  static constexpr int kEntCardBase = 34;
  static constexpr int kEntLinkBase = 54;
  static constexpr int kEntSlotBase = 93;
  static constexpr int kEntMerchBase = 142;
  static constexpr int kEntGlobal = 147;
  static constexpr int kEntSelf = 148;
  static constexpr int kEntOpp = 149;
  static constexpr int kNumEntityIds = 150;

  // Anchors (0-based index into anchor_action; written 1-based in header col 2):
  //   0        Global (heads 0..6 -> top actions 0..6, head 7 -> UseMerchantBeer 126, head 8 -> Done 127)
  //   1..6     IndustryTrack (head 0 -> kActIndBase + ind)
  //   7..11    MerchantSlot  (head 0 -> kActMerchBase + ms)
  //   12..60   BoardSlot     (head 0 -> kActSlotBase + s)
  //   61..99   Link          (head 0 -> kActLinkBase + l)
  //   100..119 HandCard      (head 0 -> kActCardBase + kind)
  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorIndBase = 1;
  static constexpr int kAnchorMerchBase = 7;
  static constexpr int kAnchorSlotBase = 12;
  static constexpr int kAnchorLinkBase = 61;
  static constexpr int kAnchorCardBase = 100;
  static constexpr int kNumAnchors = 120;
  static constexpr int kNumPointerHeads = 9;

  BrassTokenEncoder();

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }
  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out_features) const override;

  static std::string layout_json();

 private:
  TokenLayout layout_;
};

}  // namespace board_ai::brass
