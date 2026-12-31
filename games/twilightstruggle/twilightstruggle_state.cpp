#include "twilightstruggle_state.h"

#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::twilightstruggle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

board_ai::viz::VisibilitySchema build_ts_schema() {
  using namespace board_ai::viz;
  VisibilitySchema s;
  s.n_players = kNumPlayers;

  declare_field(s, "current_player", all_public({}, kNumPlayers));
  declare_field(s, "terminal", all_public({}, kNumPlayers));
  declare_field(s, "winner", all_public({}, kNumPlayers));
  declare_field(s, "ply", all_public({}, kNumPlayers));
  declare_field(s, "victory_points", all_public({}, kNumPlayers));
  declare_field(s, "defcon", all_public({}, kNumPlayers));
  declare_field(s, "us_mil_ops", all_public({}, kNumPlayers));
  declare_field(s, "ussr_mil_ops", all_public({}, kNumPlayers));
  declare_field(s, "us_space_track", all_public({}, kNumPlayers));
  declare_field(s, "ussr_space_track", all_public({}, kNumPlayers));
  declare_field(s, "turn", all_public({}, kNumPlayers));
  declare_field(s, "action_round", all_public({}, kNumPlayers));
  declare_field(s, "phasing_player", all_public({}, kNumPlayers));
  declare_field(s, "current_phase", all_public({}, kNumPlayers));
  declare_field(s, "forced_card_player", all_public({}, kNumPlayers));
  declare_field(s, "forced_card_id", all_public({}, kNumPlayers));
  declare_field(s, "defcon_dropped_to_2", all_public({}, kNumPlayers));
  declare_field(s, "china_card_holder", all_public({}, kNumPlayers));
  declare_field(s, "china_card_playable", all_public({}, kNumPlayers));
  declare_field(s, "persistent_effects_lo", all_public({}, kNumPlayers));
  declare_field(s, "persistent_effects_hi", all_public({}, kNumPlayers));
  declare_field(s, "headline_stage", all_public({}, kNumPlayers));
  declare_field(s, "headline_first_card", all_public({}, kNumPlayers));
  declare_field(s, "headline_second_card", all_public({}, kNumPlayers));
  declare_field(s, "headline_first_owner", all_public({}, kNumPlayers));
  declare_field(s, "headline_second_owner", all_public({}, kNumPlayers));
  declare_field(s, "headline_picked", all_public({kNumPlayers}, kNumPlayers));
  declare_field(s, "headline_public_card", all_public({kNumPlayers}, kNumPlayers));
  declare_field(s, "countries_us", all_public({kNumCountries}, kNumPlayers));
  declare_field(s, "countries_ussr", all_public({kNumCountries}, kNumPlayers));
  declare_field(s, "ctx_stack_depth", all_public({}, kNumPlayers));
  declare_field(s, "ctx_scalars", all_public({kCtxDepthMax, kCtxScalarCount}, kNumPlayers));
  declare_field(s, "ctx_bitwords", all_public({kCtxDepthMax, kCtxBitWordCount}, kNumPlayers));
  declare_field(s, "card_public_zone", all_public({kNumCards}, kNumPlayers));
  declare_field(s, "hand_count", all_public({kNumPlayers}, kNumPlayers));
  declare_field(s, "unknown_hand_count", all_public({kNumPlayers}, kNumPlayers));
  declare_field(s, "draw_deck_count", all_public({}, kNumPlayers));
  declare_field(s, "tehran_peek_count", all_public({}, kNumPlayers));
  declare_field(s, "last_play_meta", all_public({kNumPlayers, 3}, kNumPlayers));
  declare_field(s, "last_play_own_delta", all_public({kNumPlayers, kNumCountries}, kNumPlayers));
  declare_field(s, "last_play_other_delta", all_public({kNumPlayers, kNumCountries}, kNumPlayers));
  declare_field(s, "open_play_meta", all_public({6}, kNumPlayers));
  declare_field(s, "open_play_start", all_public({2, kNumCountries}, kNumPlayers));

  declare_field(s, "hand_secret", owner_only_first_axis({kNumPlayers, kNumCards}, kNumPlayers),
                VizSync::kReceiverOnly);
  declare_field(s, "headline_secret_card", owner_only_first_axis({kNumPlayers}, kNumPlayers),
                VizSync::kReceiverOnly);
  declare_field(s, "tehran_peek_secret",
                owner_only_first_axis({kNumPlayers, kNumCards}, kNumPlayers),
                VizSync::kReceiverOnly);
  declare_field(s, "deck_secret", all_hidden({kNumCards}, kNumPlayers));

  return s;
}

}  // namespace

const board_ai::viz::VisibilitySchema& TwilightStruggleState::schema() {
  static const board_ai::viz::VisibilitySchema kSchema = build_ts_schema();
  return kSchema;
}

void TwilightStruggleState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  data = TwilightStruggleData{};
  ts::Engine::init_game(data.core, seed);
  ts::Engine::auto_advance_step(data.core);
  data.core.rng_state = 0;
  sync_schema_from_core(data);
  sync_core_from_schema(data);
  undo_stack.clear();
  board_ai::viz::init_viz(*this, schema());
}

void TwilightStruggleState::reset_with_deepstruggle_seed(std::uint64_t seed) {
  reset_with_seed(seed);
}

board_ai::StateHash64 TwilightStruggleState::state_hash() const {
  board_ai::Hasher h;
  h.combine(0x5457494C53545247ULL);  // "TWILSTRG"
  h.add(step_count());
  for (int fid = 0; fid < kNumSchemaFields; ++fid) {
    const auto& shape = schema().fields[at(fid)].base_viz.shape;  // trailing axis is NPlayers
    if (shape.size() == 1) {
      hash_field_slot(h, static_cast<board_ai::viz::FieldId>(fid), {});
    } else if (shape.size() == 2) {
      for (int i = 0; i < shape[0]; ++i) {
        hash_field_slot(h, static_cast<board_ai::viz::FieldId>(fid), {i});
      }
    } else if (shape.size() == 3) {
      for (int i = 0; i < shape[0]; ++i) {
        for (int j = 0; j < shape[1]; ++j) {
          hash_field_slot(h, static_cast<board_ai::viz::FieldId>(fid), {i, j});
        }
      }
    }
  }
  return h.finalize();
}

void TwilightStruggleState::hash_field_slot(board_ai::Hasher& h, board_ai::viz::FieldId fid,
                                            const std::vector<int>& idx) const {
  const int v = std::any_cast<int>(read_field_slot(fid, idx));
  h.add(v);
}

void TwilightStruggleState::mask_field_slot(board_ai::viz::FieldId fid,
                                            const std::vector<int>& idx) {
  switch (static_cast<FieldId>(fid)) {
    case kFidHandSecret:
      data.hand_secret[at(idx[0])][at(idx[1])] = board_ai::kPlaceholderInt8;
      break;
    case kFidHeadlineSecretCard:
      data.headline_secret_card[at(idx[0])] = board_ai::kPlaceholderInt8;
      break;
    case kFidTehranPeekSecret:
      data.tehran_peek_secret[at(idx[0])][at(idx[1])] = board_ai::kPlaceholderInt8;
      break;
    case kFidDeckSecret:
      data.deck_secret[at(idx[0])] = board_ai::kPlaceholderInt8;
      break;
    default:
      break;
  }
  sync_core_from_schema(data);
}

std::any TwilightStruggleState::read_field_slot(board_ai::viz::FieldId fid,
                                                const std::vector<int>& idx) const {
  switch (static_cast<FieldId>(fid)) {
    case kFidCurrentPlayer: return std::any(static_cast<int>(data.current_player));
    case kFidTerminal: return std::any(static_cast<int>(data.terminal));
    case kFidWinner: return std::any(static_cast<int>(data.winner));
    case kFidPly: return std::any(static_cast<int>(data.ply));
    case kFidVictoryPoints: return std::any(static_cast<int>(data.victory_points));
    case kFidDefcon: return std::any(static_cast<int>(data.defcon));
    case kFidUsMilOps: return std::any(static_cast<int>(data.us_mil_ops));
    case kFidUssrMilOps: return std::any(static_cast<int>(data.ussr_mil_ops));
    case kFidUsSpaceTrack: return std::any(static_cast<int>(data.us_space_track));
    case kFidUssrSpaceTrack: return std::any(static_cast<int>(data.ussr_space_track));
    case kFidTurn: return std::any(static_cast<int>(data.turn));
    case kFidActionRound: return std::any(static_cast<int>(data.action_round));
    case kFidPhasingPlayer: return std::any(static_cast<int>(data.phasing_player));
    case kFidCurrentPhase: return std::any(static_cast<int>(data.current_phase));
    case kFidForcedCardPlayer: return std::any(static_cast<int>(data.forced_card_player));
    case kFidForcedCardId: return std::any(static_cast<int>(data.forced_card_id));
    case kFidDefconDroppedTo2: return std::any(static_cast<int>(data.defcon_dropped_to_2));
    case kFidChinaCardHolder: return std::any(static_cast<int>(data.china_card_holder));
    case kFidChinaCardPlayable: return std::any(static_cast<int>(data.china_card_playable));
    case kFidPersistentEffectsLo: return std::any(static_cast<int>(data.persistent_effects_lo));
    case kFidPersistentEffectsHi: return std::any(static_cast<int>(data.persistent_effects_hi));
    case kFidHeadlineStage: return std::any(static_cast<int>(data.headline_stage));
    case kFidHeadlineFirstCard: return std::any(static_cast<int>(data.headline_first_card));
    case kFidHeadlineSecondCard: return std::any(static_cast<int>(data.headline_second_card));
    case kFidHeadlineFirstOwner: return std::any(static_cast<int>(data.headline_first_owner));
    case kFidHeadlineSecondOwner: return std::any(static_cast<int>(data.headline_second_owner));
    case kFidHeadlinePicked: return std::any(static_cast<int>(data.headline_picked[at(idx[0])]));
    case kFidHeadlinePublicCard: return std::any(static_cast<int>(data.headline_public_card[at(idx[0])]));
    case kFidCountriesUs: return std::any(static_cast<int>(data.countries_us[at(idx[0])]));
    case kFidCountriesUssr: return std::any(static_cast<int>(data.countries_ussr[at(idx[0])]));
    case kFidCtxStackDepth: return std::any(static_cast<int>(data.ctx_stack_depth));
    case kFidCtxScalars: return std::any(static_cast<int>(data.ctx_scalars[at(idx[0])][at(idx[1])]));
    case kFidCtxBitwords: return std::any(static_cast<int>(data.ctx_bitwords[at(idx[0])][at(idx[1])]));
    case kFidCardPublicZone: return std::any(static_cast<int>(data.card_public_zone[at(idx[0])]));
    case kFidHandCount: return std::any(static_cast<int>(data.hand_count[at(idx[0])]));
    case kFidUnknownHandCount: return std::any(static_cast<int>(data.unknown_hand_count[at(idx[0])]));
    case kFidDrawDeckCount: return std::any(static_cast<int>(data.draw_deck_count));
    case kFidTehranPeekCount: return std::any(static_cast<int>(data.tehran_peek_count));
    case kFidLastPlayMeta: return std::any(static_cast<int>(data.last_play_meta[at(idx[0])][at(idx[1])]));
    case kFidLastPlayOwnDelta: return std::any(static_cast<int>(data.last_play_own_delta[at(idx[0])][at(idx[1])]));
    case kFidLastPlayOtherDelta: return std::any(static_cast<int>(data.last_play_other_delta[at(idx[0])][at(idx[1])]));
    case kFidOpenPlayMeta: return std::any(static_cast<int>(data.open_play_meta[at(idx[0])]));
    case kFidOpenPlayStart: return std::any(static_cast<int>(data.open_play_start[at(idx[0])][at(idx[1])]));
    case kFidHandSecret: return std::any(static_cast<int>(data.hand_secret[at(idx[0])][at(idx[1])]));
    case kFidHeadlineSecretCard: return std::any(static_cast<int>(data.headline_secret_card[at(idx[0])]));
    case kFidTehranPeekSecret: return std::any(static_cast<int>(data.tehran_peek_secret[at(idx[0])][at(idx[1])]));
    case kFidDeckSecret: return std::any(static_cast<int>(data.deck_secret[at(idx[0])]));
    default: throw std::out_of_range("TwilightStruggleState::read_field_slot invalid fid");
  }
}

void TwilightStruggleState::write_field_slot(board_ai::viz::FieldId fid,
                                             const std::vector<int>& idx,
                                             const std::any& value) {
  const int v = std::any_cast<int>(value);
  switch (static_cast<FieldId>(fid)) {
    case kFidCurrentPlayer: data.current_player = static_cast<std::int8_t>(v); break;
    case kFidTerminal: data.terminal = static_cast<std::int8_t>(v); break;
    case kFidWinner: data.winner = static_cast<std::int8_t>(v); break;
    case kFidPly: data.ply = static_cast<std::int32_t>(v); break;
    case kFidVictoryPoints: data.victory_points = static_cast<std::int8_t>(v); break;
    case kFidDefcon: data.defcon = static_cast<std::int8_t>(v); break;
    case kFidUsMilOps: data.us_mil_ops = static_cast<std::int8_t>(v); break;
    case kFidUssrMilOps: data.ussr_mil_ops = static_cast<std::int8_t>(v); break;
    case kFidUsSpaceTrack: data.us_space_track = static_cast<std::int8_t>(v); break;
    case kFidUssrSpaceTrack: data.ussr_space_track = static_cast<std::int8_t>(v); break;
    case kFidTurn: data.turn = static_cast<std::int8_t>(v); break;
    case kFidActionRound: data.action_round = static_cast<std::int8_t>(v); break;
    case kFidPhasingPlayer: data.phasing_player = static_cast<std::int8_t>(v); break;
    case kFidCurrentPhase: data.current_phase = static_cast<std::int8_t>(v); break;
    case kFidForcedCardPlayer: data.forced_card_player = static_cast<std::int8_t>(v); break;
    case kFidForcedCardId: data.forced_card_id = static_cast<std::int8_t>(v); break;
    case kFidDefconDroppedTo2: data.defcon_dropped_to_2 = static_cast<std::int8_t>(v); break;
    case kFidChinaCardHolder: data.china_card_holder = static_cast<std::int8_t>(v); break;
    case kFidChinaCardPlayable: data.china_card_playable = static_cast<std::int8_t>(v); break;
    case kFidPersistentEffectsLo: data.persistent_effects_lo = static_cast<std::int32_t>(v); break;
    case kFidPersistentEffectsHi: data.persistent_effects_hi = static_cast<std::int32_t>(v); break;
    case kFidHeadlineStage: data.headline_stage = static_cast<std::int8_t>(v); break;
    case kFidHeadlineFirstCard: data.headline_first_card = static_cast<std::int8_t>(v); break;
    case kFidHeadlineSecondCard: data.headline_second_card = static_cast<std::int8_t>(v); break;
    case kFidHeadlineFirstOwner: data.headline_first_owner = static_cast<std::int8_t>(v); break;
    case kFidHeadlineSecondOwner: data.headline_second_owner = static_cast<std::int8_t>(v); break;
    case kFidHeadlinePicked: data.headline_picked[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidHeadlinePublicCard: data.headline_public_card[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidCountriesUs: data.countries_us[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidCountriesUssr: data.countries_ussr[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidCtxStackDepth: data.ctx_stack_depth = static_cast<std::int8_t>(v); break;
    case kFidCtxScalars: data.ctx_scalars[at(idx[0])][at(idx[1])] = static_cast<std::int32_t>(v); break;
    case kFidCtxBitwords: data.ctx_bitwords[at(idx[0])][at(idx[1])] = static_cast<std::int32_t>(v); break;
    case kFidCardPublicZone: data.card_public_zone[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidHandCount: data.hand_count[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidUnknownHandCount: data.unknown_hand_count[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidDrawDeckCount: data.draw_deck_count = static_cast<std::int8_t>(v); break;
    case kFidTehranPeekCount: data.tehran_peek_count = static_cast<std::int8_t>(v); break;
    case kFidLastPlayMeta: data.last_play_meta[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); break;
    case kFidLastPlayOwnDelta: data.last_play_own_delta[at(idx[0])][at(idx[1])] = static_cast<std::int16_t>(v); break;
    case kFidLastPlayOtherDelta: data.last_play_other_delta[at(idx[0])][at(idx[1])] = static_cast<std::int16_t>(v); break;
    case kFidOpenPlayMeta: data.open_play_meta[at(idx[0])] = static_cast<std::int16_t>(v); break;
    case kFidOpenPlayStart: data.open_play_start[at(idx[0])][at(idx[1])] = static_cast<std::int16_t>(v); break;
    case kFidHandSecret: data.hand_secret[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); break;
    case kFidHeadlineSecretCard: data.headline_secret_card[at(idx[0])] = static_cast<std::int8_t>(v); break;
    case kFidTehranPeekSecret: data.tehran_peek_secret[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); break;
    case kFidDeckSecret: data.deck_secret[at(idx[0])] = static_cast<std::int8_t>(v); break;
    default: throw std::out_of_range("TwilightStruggleState::write_field_slot invalid fid");
  }
  sync_core_from_schema(data);
}

}  // namespace board_ai::twilightstruggle
