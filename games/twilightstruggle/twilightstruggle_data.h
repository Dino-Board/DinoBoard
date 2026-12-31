#pragma once

#include <array>
#include <cstdint>
#include <cstring>

#include "ts_core/ts/action_mask.hpp"
#include "ts_core/ts/card_data.hpp"
#include "ts_core/ts/constants.hpp"
#include "ts_core/ts/engine.hpp"
#include "ts_core/ts/game_state.hpp"
#include "ts_core/ts/map_data.hpp"
#include "ts_core/ts/ops.hpp"
#include "ts_core/ts/scoring.hpp"
#include "ts_core/ts/space_race.hpp"
#include "ts_core/ts/types.hpp"

namespace board_ai::twilightstruggle {

constexpr int kNumPlayers = 2;
constexpr int kSeatUS = 0;
constexpr int kSeatUSSR = 1;

constexpr int kNumCountries = 84;
constexpr int kNumCards = 110;          // Physical cards 1..110 mapped to 0..109
constexpr int kNumRegions = 6;          // Europe..South America
constexpr int kNumRegionTokens = 7;     // 6 Regions + Southeast Asia sub-region
constexpr int kCtxDepthMax = 6;
constexpr int kCtxScalarCount = 17;
constexpr int kCtxBitWordCount = 14;

// Base flat action space [0..219] matches DeepStruggle E4 flat_slots::BASE_SIZE (220),
// plus slot 220 as public_action stand-in when the first headline commit is face-down.
constexpr int kBaseActionSpace = static_cast<int>(ts::flat_slots::BASE_SIZE);  // 220
constexpr int kActHeadlineHiddenStandIn = 220;
constexpr int kActionSpace = 221;

enum PublicCardZone : std::int8_t {
  kPubZoneUnseenPool = 0,       // DRAW_DECK, HAND_US_UNKNOWN, HAND_USSR_UNKNOWN, or US Tehran peek
  kPubZoneUnavailable = 1,      // Future war era
  kPubZoneHandUSKnown = 2,      // Publicly revealed in US hand
  kPubZoneHandUSSRKnown = 3,    // Publicly revealed in USSR hand
  kPubZoneDiscard = 4,          // Public discard pile
  kPubZoneRemoved = 5,          // Removed from game (starred event fired)
  kPubZoneOngoing = 6,          // Active ongoing event on board (and China Card #6)
  kPubZonePeekedPublic = 7,     // Openly drawn card (e.g. Grain Sales to Soviets)
  kPubZoneHeadlineCommitted = 8 // Both headlines revealed and resolving
};

inline constexpr ts::Player seat_to_ts_player(int seat) noexcept {
  return seat == kSeatUS ? ts::Player::US : (seat == kSeatUSSR ? ts::Player::USSR : ts::Player::NONE);
}

inline constexpr int ts_player_to_seat(ts::Player p) noexcept {
  return p == ts::Player::US ? kSeatUS : (p == ts::Player::USSR ? kSeatUSSR : -1);
}

inline bool is_tehran_resolving(const ts::GameState& core) noexcept {
  for (std::uint8_t d = 0; d <= core.ctx_stack_depth && d < core.ctx_stack.size(); ++d) {
    if (core.ctx_stack[d].resolving_card == ts::card_ids::OUR_MAN_IN_TEHRAN) return true;
  }
  return false;
}

struct TwilightStruggleData {
  // Public turn/terminal metadata
  std::int8_t current_player = kSeatUSSR;
  std::int8_t terminal = 0;
  std::int8_t winner = -1;
  std::int32_t ply = 0;

  // Public global tracks & phase state
  std::int8_t victory_points = 0;
  std::int8_t defcon = 5;
  std::int8_t us_mil_ops = 0;
  std::int8_t ussr_mil_ops = 0;
  std::int8_t us_space_track = 0;
  std::int8_t ussr_space_track = 0;
  std::int8_t turn = 1;
  std::int8_t action_round = 1;
  std::int8_t phasing_player = 0;
  std::int8_t current_phase = 0;
  std::int8_t forced_card_player = 0;
  std::int8_t forced_card_id = 0;
  std::int8_t defcon_dropped_to_2 = 0;
  std::int8_t china_card_holder = -1;
  std::int8_t china_card_playable = 1;
  std::int32_t persistent_effects_lo = 0;
  std::int32_t persistent_effects_hi = 0;

  // Public headline state
  std::int8_t headline_stage = 0;
  std::int8_t headline_first_card = 0;
  std::int8_t headline_second_card = 0;
  std::int8_t headline_first_owner = 0;
  std::int8_t headline_second_owner = 0;
  std::array<std::int8_t, kNumPlayers> headline_picked{};
  std::array<std::int8_t, kNumPlayers> headline_public_card{};

  // Public board influence (84 countries)
  std::array<std::int8_t, kNumCountries> countries_us{};
  std::array<std::int8_t, kNumCountries> countries_ussr{};

  // Public re-entrant DecisionContext stack
  std::int8_t ctx_stack_depth = 0;
  std::array<std::array<std::int32_t, kCtxScalarCount>, kCtxDepthMax> ctx_scalars{};
  std::array<std::array<std::int32_t, kCtxBitWordCount>, kCtxDepthMax> ctx_bitwords{};

  // Public card zone summary & last play metadata
  std::array<std::int8_t, kNumCards> card_public_zone{};
  std::array<std::int8_t, kNumPlayers> hand_count{};
  std::array<std::int8_t, kNumPlayers> unknown_hand_count{};
  std::int8_t draw_deck_count = 0;
  std::int8_t tehran_peek_count = 0;
  std::array<std::array<std::int8_t, 3>, kNumPlayers> last_play_meta{};  // [seat][card, use, turn]
  std::array<std::array<std::int16_t, kNumCountries>, kNumPlayers> last_play_own_delta{};
  std::array<std::array<std::int16_t, kNumCountries>, kNumPlayers> last_play_other_delta{};
  std::array<std::int16_t, 6> open_play_meta{};  // [owner, card, use, turn, next_hl_card, next_hl_owner]
  std::array<std::array<std::int16_t, kNumCountries>, 2> open_play_start{};  // [0=US, 1=USSR][country]

  // Perspective-private (owner_only_first_axis) fields
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> hand_secret{};
  std::array<std::int8_t, kNumPlayers> headline_secret_card{};
  std::array<std::array<std::int8_t, kNumCards>, kNumPlayers> tehran_peek_secret{};

  // Fully hidden (all_hidden) draw deck bitmap
  std::array<std::int8_t, kNumCards> deck_secret{};

  // Synchronized zero-allocation rules core (rebuilt exclusively from schema fields above)
  ts::GameState core{};
};

void sync_schema_from_core(TwilightStruggleData& d) noexcept;
void sync_core_from_schema(TwilightStruggleData& d) noexcept;

}  // namespace board_ai::twilightstruggle
