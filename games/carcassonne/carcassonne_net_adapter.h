#pragma once

#include "../../engine/core/feature_encoder.h"
#include "carcassonne_state.h"

namespace board_ai::carcassonne {

class CarcassonneFeatureEncoder final : public IFeatureEncoder {
 public:
  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return kFeatureDim; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out) const override;
};

// Token encoder for the transformer network (`carcassonne_tok`); see
// TokenLayout. Variable-length: only the tokens present, in the order
//   global | current tile | placed tiles | frontier cells
// each with its type and board position (x = column, y = row) for the
// network's relative position bias (TokenLayout::token_positions).
// Placed-tile and frontier tokens are anchored at their board cell (anchor
// id = cell + 1) and listed in cell order. The current tile is anchored at
// kBoardCells + 1 so its meeple heads bind by anchor, and positioned at the
// tile just placed during the meeple stage. Absolute coordinate features
// are zeroed: only relative positions count.
// City / road / farm connectivity is precomputed: every token that
// touches a feature carries that whole feature's size, open edges, shields
// and per-player meeple counts. In the placement stage the current-tile
// token spells out the tile's geometry and every frontier token says, per
// legal rotation, what placing the tile there would do (computed by
// CarcassonneRules::preview_placement).
// Policy: the four rotation heads on a frontier token score placing the
// current tile there (via anchor_action); the meeple heads on the
// current-tile token score the 13 meeple positions; "no meeple" is global.
// Tokens are first written into fixed slots (kNumTokens x kTokenDim, absent
// ones all-zero), then the valid ones are compacted into the output.
//
// With `regions` (`carcassonne_rtok`) the scoring units get tokens of their
// own: one per city or road not yet complete, per farm and per cloister with
// an empty neighbour, without position, anchor or entity, after the others,
// one token type per kind (kRegionToken + city / road / farm / cloister).
// The global and frontier tokens then carry kGlobalExtra / kFrontierExtra
// more features after their own (the tables in the .cpp). The last
// kRelationColumns columns are token relations (TokenLayout::relation_*):
// a region's id, and the regions a frontier cell is open to / the
// incomplete cities a farm touches.
enum class CarcassonneTokenMode { kBasic = 0, kRegions = 1, kSparseRegionsV2 = 2, kDenseConnV3 = 3 };

class CarcassonneTokenEncoder final : public IFeatureEncoder {
 public:
  enum TokenType { kGlobalToken = 0, kCurrentToken, kTileToken, kFrontierToken, kRegionToken };
  // Compact token types for kSparseRegionsV2 (no placed-tile tokens):
  //   0=Global, 1=Current, 2=Frontier, 3=City, 4=Road, 5=Farm, 6=Cloister.
  static constexpr int kV2FrontierToken = 2;
  static constexpr int kV2RegionToken = 3;
  // Token types for kDenseConnV3 (all-dense + RelativePositionBias + RelationBias):
  //   0=Global, 1=CurrentTile, 2=MeepleSlot, 3=Tile, 4=Frontier,
  //   5=CityRegion, 6=RoadRegion, 7=FarmRegion, 8=CloisterRegion.
  static constexpr int kV3MeepleSlotToken = 2;
  static constexpr int kV3TileToken = 3;
  static constexpr int kV3FrontierToken = 4;
  static constexpr int kV3RegionToken = 5;
  static constexpr int kV3NumTokenTypes = 9;
  static constexpr int kV3PointerHeadCount = 4;
  static constexpr int kV3NumAnchorIds = kBoardCells + kMeeplePositions;  // 413
  static constexpr int kV3TokenFeatures = 104;
  static constexpr int kV3RelationMaxId = 192;
  static constexpr int kV3RelationLinks = 24;
  static constexpr int kV3RelationColumns = 1 + kV3RelationLinks;         // 25
  static constexpr int kV3TokenDim = 7 + kV3TokenFeatures + kV3RelationColumns;  // 136
  static constexpr int kBoardSymmetriesV3 = 8;
  static constexpr int kRegionKinds = 4;  // region token type = kRegionToken + kind
  // Heads [0, 4): place at rotation r. Heads [4, 17): meeple position p.
  static constexpr int kMeepleHeadBase = 4;
  static constexpr int kPointerHeadCount = kMeepleHeadBase + kMeeplePositions;

  static constexpr int kMaxPlacedTiles = kDeckSlots + 1;
  // A polyomino of n cells has at most 2n + 2 empty 4-neighbours.
  static constexpr int kMaxFrontierCells = 2 * kMaxPlacedTiles + 2;

  static constexpr int kGlobalFeatures = 37;
  static constexpr int kMeepleSlotFeatures = 6;
  static constexpr int kCurrentFeatures = 9 + kMeeplePositions * kMeepleSlotFeatures;
  static constexpr int kTileFeatures = 77;
  static constexpr int kFrontierFeatures = 85;
  static constexpr int kTokenFeatures = kCurrentFeatures;
  static constexpr int kTokenDim = 3 + kTokenFeatures;

  static constexpr int kCurrentSlot = 1;
  static constexpr int kTileBase = 2;
  static constexpr int kFrontierBase = kTileBase + kMaxPlacedTiles;
  static constexpr int kNumTokens = kFrontierBase + kMaxFrontierCells;

  static constexpr int kVarHeader = 7;
  static constexpr int kVarTokenDim = kVarHeader + kTokenFeatures;
  static constexpr int kCurrentAnchor = kBoardCells + 1;

  static constexpr int kGlobalExtra = 12;
  static constexpr int kFrontierExtra = 17;
  static constexpr int kFrontierExtraV2 = 18;
  static constexpr int kRegionFeatures = 30;
  static constexpr int kRegionFeaturesV2 = 32;
  static constexpr int kRegionTokenFeatures = kFrontierFeatures + kFrontierExtra;
  static constexpr int kRegionTokenFeaturesV2 = kFrontierFeatures + kFrontierExtraV2;
  // Region ids run 1..kRelationMaxId (regions past it get none); a token
  // lists at most kRelationLinks of them.
  static constexpr int kRelationMaxId = 128;
  static constexpr int kRelationLinks = 16;
  static constexpr int kRelationColumns = 1 + kRelationLinks;

  explicit CarcassonneTokenEncoder(bool regions = false);
  explicit CarcassonneTokenEncoder(CarcassonneTokenMode mode);

  int action_space() const override { return kActionSpace; }
  int feature_dim() const override { return 0; }
  const TokenLayout* token_layout() const override { return &layout_; }

  void encode_features(const IGameState& masked_state, int perspective_player,
                       const IBeliefTracker* tracker,
                       std::vector<float>* out) const override;

  // The four quarter turns of the board (g clockwise turns of the 20x20
  // grid: cell (row, col) -> (col, 19 - row), side s -> s + g, half-edge
  // h -> h + 2g). Sample-dependent because the rules keep one form of every
  // placement: a tile's rotation is stored modulo its period and a meeple on
  // the lowest side / half-edge of its city, road or farm, so the image of a
  // rotation or meeple action depends on the tile it is about.
  static constexpr int kBoardSymmetries = 4;
  int sample_symmetry_count() const override {
    return dense_v3_ ? kBoardSymmetriesV3 : kBoardSymmetries;
  }
  void apply_sample_symmetry(int g, float* features, std::size_t feature_len,
                             float* const* action_rows, int num_action_rows) const override;

 private:
  void encode_features_v3(const IGameState& masked_state, int perspective_player,
                          std::vector<float>* out) const;
  void apply_sample_symmetry_v3(int g, float* features, std::size_t feature_len,
                                float* const* action_rows, int num_action_rows) const;
  void encode_slots(const IGameState& masked_state, int perspective_player, std::vector<float>* out) const;
  void compact(const IGameState& masked_state, const float* slots, std::vector<float>* out) const;

  int frontier_token_type() const { return sparse_v2_ ? kV2FrontierToken : kFrontierToken; }
  int region_token_base() const { return sparse_v2_ ? kV2RegionToken : kRegionToken; }

  bool regions_;
  bool sparse_v2_;
  bool dense_v3_;
  int var_dim_;  // kVarHeader + the widest token's features
  TokenLayout layout_;
};

}  // namespace board_ai::carcassonne
