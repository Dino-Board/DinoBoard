#pragma once

#include <any>
#include <cstdint>
#include <vector>

#include "../../engine/core/game_interfaces.h"
#include "../../engine/core/visibility_schema.h"
#include "twilightstruggle_data.h"

namespace board_ai::twilightstruggle {

enum FieldId : board_ai::viz::FieldId {
  kFidCurrentPlayer = 0,
  kFidTerminal = 1,
  kFidWinner = 2,
  kFidPly = 3,
  kFidVictoryPoints = 4,
  kFidDefcon = 5,
  kFidUsMilOps = 6,
  kFidUssrMilOps = 7,
  kFidUsSpaceTrack = 8,
  kFidUssrSpaceTrack = 9,
  kFidTurn = 10,
  kFidActionRound = 11,
  kFidPhasingPlayer = 12,
  kFidCurrentPhase = 13,
  kFidForcedCardPlayer = 14,
  kFidForcedCardId = 15,
  kFidDefconDroppedTo2 = 16,
  kFidChinaCardHolder = 17,
  kFidChinaCardPlayable = 18,
  kFidPersistentEffectsLo = 19,
  kFidPersistentEffectsHi = 20,
  kFidHeadlineStage = 21,
  kFidHeadlineFirstCard = 22,
  kFidHeadlineSecondCard = 23,
  kFidHeadlineFirstOwner = 24,
  kFidHeadlineSecondOwner = 25,
  kFidHeadlinePicked = 26,
  kFidHeadlinePublicCard = 27,
  kFidCountriesUs = 28,
  kFidCountriesUssr = 29,
  kFidCtxStackDepth = 30,
  kFidCtxScalars = 31,
  kFidCtxBitwords = 32,
  kFidCardPublicZone = 33,
  kFidHandCount = 34,
  kFidUnknownHandCount = 35,
  kFidDrawDeckCount = 36,
  kFidTehranPeekCount = 37,
  kFidLastPlayMeta = 38,
  kFidLastPlayOwnDelta = 39,
  kFidLastPlayOtherDelta = 40,
  kFidOpenPlayMeta = 41,
  kFidOpenPlayStart = 42,
  kFidHandSecret = 43,
  kFidHeadlineSecretCard = 44,
  kFidTehranPeekSecret = 45,
  kFidDeckSecret = 46,
  kNumSchemaFields = 47
};

class TwilightStruggleState final : public board_ai::CloneableState<TwilightStruggleState> {
 public:
  TwilightStruggleData data{};

  struct UndoSnapshot {
    TwilightStruggleData data;
    std::vector<board_ai::viz::VizTensor> viz;
  };
  std::vector<UndoSnapshot> undo_stack;

  TwilightStruggleState() = default;

  static const board_ai::viz::VisibilitySchema& schema();
  const board_ai::viz::VisibilitySchema& schema_ref() const override { return schema(); }

  void reset_with_seed(std::uint64_t seed) override;
  void reset_with_deepstruggle_seed(std::uint64_t seed);

  board_ai::StateHash64 state_hash() const override;
  void hash_field_slot(board_ai::Hasher& h, board_ai::viz::FieldId fid,
                       const std::vector<int>& idx) const override;
  void mask_field_slot(board_ai::viz::FieldId fid, const std::vector<int>& idx) override;
  std::any read_field_slot(board_ai::viz::FieldId fid,
                           const std::vector<int>& idx) const override;
  void write_field_slot(board_ai::viz::FieldId fid, const std::vector<int>& idx,
                        const std::any& value) override;

  int current_player() const override { return static_cast<int>(data.current_player); }
  int first_player() const override { return kSeatUSSR; }
  bool is_terminal() const override { return data.terminal != 0; }
  int num_players() const override { return kNumPlayers; }
  int winner() const override { return static_cast<int>(data.winner); }
  bool is_turn_start() const override {
    const auto dt = data.core.ctx().decision_type;
    return dt == ts::DecisionType::SELECT_CARD && data.core.ctx().resolving_card == 0 &&
           data.core.ctx_stack_depth == 0;
  }
};

}  // namespace board_ai::twilightstruggle
