#pragma once

#include <string>
#include <vector>

#include "../../engine/core/feature_encoder.h"
#include "brasslancashire_data.h"

namespace board_ai::brasslancashire {

// Full-dense Token + Relation encoder for Brass: Lancashire (2p / 3p / 4p).
//
// Token types (7 types; graph_sparse_mask = false for direct multi-hop rail/market/coal planning,
// paired with explicit RelationBias via relation_key / relation_links):
//   0: Global         (1 token)         - era, round, phase, markets, DCM crash risk, pending prefix
//   1: Player         (NPlayers tokens) - relative seat 0 = perspective (cash, spent, turn ranks,
//                                         standing & Canal-surviving VP, income, shortfall cushion)
//   2: IndustryTrack  (5 * NPlayers)    - per-player mat tracks (self rel=0 carries anchor -> Pick Ind 115..119;
//                                         rel_key = 26 + ind; L1 f[0..53,59..61], L2 f[54,57,58], L3 f[55,56])
//   3: Location       (25 tokens)       - 19 cities + 6 external locations (rel_key = 1 + loc;
//                                         L1 f[0..4,6..56,63..65], L2 f[57,58,61], L3 f[5,59,60,62])
//   4: BoardSlot      (43 tokens)       - all 43 build spaces (anchor -> Pick Slot 36..78;
//                                         rel_links -> [1+city, 26+ind0, 26+ind1 or 0];
//                                         L1 f[0..29,31..34,37,38,41..65,70], L2 f[30,35,39,66,71], L3 f[36,40,67..69])
//   5: Link           (36 tokens)       - all 36 canal/rail links (anchor -> Pick Link 79..114;
//                                         rel_links -> [1+loc_a, 1+loc_b, 0];
//                                         L1 f[0..10,12..15,18..32,36..39], L2 f[16,17,33], L3 f[11,34,35])
//   6: CardType       (24 tokens)       - all 24 card types (anchor -> Pick Card 12..35;
//                                         rel_links -> [loc or ind key, 0, 0];
//                                         L1 f[0..24,26..35,40..47], L2 f[25,36,37,48], L3 f[38,39])
//
// Three-layer type_pool separation (kTokenDim = 80 unchanged):
//   L1: Per-entity independent objective facts (never suppressed by greedy budget competition;
//       no unbuilt candidate preview VP in CardType L1).
//   L2: Explicit in_budget_plan selection/quota flags under shared resource & rem_actions caps.
//   L3: Deduplicated planned_yield / global unrealized summaries (non-zero only when selected).
//
// Total tokens per state: 141 (2p), 147 (3p), 153 (4p).
// All 128 actions (except unused slots 11 and 120..127) are bound 1-to-1 to semantic anchor heads.
template <int NPlayers>
class BrassLancashireTokenEncoder final : public IFeatureEncoder {
 public:
  using Cfg = BrassLancashireConfig<NPlayers>;

  static constexpr int kHeader = 4;        // [valid, entity_id, anchor_id(1-based), token_type]
  static constexpr int kFeatures = 72;     // type-specific features [4..75]
  static constexpr int kRelKeyCol = 76;
  static constexpr int kRelLinkCol = 77;   // contiguous with kRelKeyCol for fast ONNX export
  static constexpr int kRelLinkCount = 3;  // [77, 78, 79]
  static constexpr int kRelMaxId = 30;     // 1..25 locations, 26..30 industries
  static constexpr int kTokenDim = kHeader + kFeatures + 1 + kRelLinkCount;  // 80 (8-aligned)

  static constexpr int kTypeGlobal = 0;
  static constexpr int kTypePlayer = 1;
  static constexpr int kTypeIndustry = 2;
  static constexpr int kTypeLocation = 3;
  static constexpr int kTypeBoardSlot = 4;
  static constexpr int kTypeLink = 5;
  static constexpr int kTypeCardType = 6;
  static constexpr int kNumTokenTypes = 7;

  // Entity ids (0 = padding):
  //   1..25    Locations (25)
  //   26..45   IndustryTracks (4 relative seats * 5 industries = 20)
  //   46..88   BoardSlots (43)
  //   89..124  Links (36)
  //   125..148 CardTypes (24)
  //   149      Global (1)
  //   150..153 Players by relative seat (4)
  static constexpr int kEntLocBase = 1;
  static constexpr int kEntIndBase = 26;
  static constexpr int kEntSlotBase = 46;
  static constexpr int kEntLinkBase = 89;
  static constexpr int kEntCardBase = 125;
  static constexpr int kEntGlobal = 149;
  static constexpr int kEntPlayerBase = 150;
  static constexpr int kNumEntityIds = 154;

  // Anchors (0-based index into anchor_action; written 1-based in header col 2):
  //   0        Global (heads 0..10 -> macro/control actions 0..10)
  //   1..5     Self IndustryTrack (head 0 -> kActIndBase + ind)
  //   6..48    BoardSlot (head 0 -> kActSlotBase + s)
  //   49..84   Link (head 0 -> kActLinkBase + l)
  //   85..108  CardType (head 0 -> kActCardBase + ct)
  static constexpr int kAnchorGlobal = 0;
  static constexpr int kAnchorIndBase = 1;
  static constexpr int kAnchorSlotBase = 6;
  static constexpr int kAnchorLinkBase = 49;
  static constexpr int kAnchorCardBase = 85;
  static constexpr int kNumAnchors = 109;
  static constexpr int kNumPointerHeads = 11;

  BrassLancashireTokenEncoder();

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

}  // namespace board_ai::brasslancashire
