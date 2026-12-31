#include "twilightstruggle_state.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::twilightstruggle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline std::int32_t lo32(std::uint64_t x) noexcept {
  return static_cast<std::int32_t>(static_cast<std::uint32_t>(x & 0xFFFFFFFFULL));
}
inline std::int32_t hi32(std::uint64_t x) noexcept {
  return static_cast<std::int32_t>(static_cast<std::uint32_t>((x >> 32) & 0xFFFFFFFFULL));
}
inline std::uint64_t pack64(std::int32_t lo, std::int32_t hi) noexcept {
  return static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) |
         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(hi)) << 32);
}

}  // namespace

void sync_schema_from_core(TwilightStruggleData& d) noexcept {
  const auto& c = d.core;
  const bool term = ts::Engine::is_terminal(c);
  d.terminal = term ? 1 : 0;
  if (term) {
    const float u = ts::Engine::get_terminal_utility(c);
    d.winner = (u > 0.0f) ? kSeatUS : ((u < 0.0f) ? kSeatUSSR : -1);
  } else {
    d.winner = -1;
  }

  ts::Player dec = c.ctx().decision_player;
  if (dec == ts::Player::NONE) dec = c.phasing_player;
  int cp = ts_player_to_seat(dec);
  if (cp < 0) cp = kSeatUS;
  d.current_player = static_cast<std::int8_t>(cp);

  d.victory_points = c.victory_points;
  d.defcon = static_cast<std::int8_t>(c.defcon);
  d.us_mil_ops = static_cast<std::int8_t>(c.us_mil_ops);
  d.ussr_mil_ops = static_cast<std::int8_t>(c.ussr_mil_ops);
  d.us_space_track = static_cast<std::int8_t>(c.us_space_track);
  d.ussr_space_track = static_cast<std::int8_t>(c.ussr_space_track);
  d.turn = static_cast<std::int8_t>(c.turn);
  d.action_round = static_cast<std::int8_t>(c.action_round);
  d.phasing_player = static_cast<std::int8_t>(c.phasing_player);
  d.current_phase = static_cast<std::int8_t>(c.current_phase);
  d.forced_card_player = static_cast<std::int8_t>(c.forced_card_player);
  d.forced_card_id = static_cast<std::int8_t>(c.forced_card_id);
  d.defcon_dropped_to_2 = static_cast<std::int8_t>(c.defcon_dropped_to_2);
  d.china_card_holder = static_cast<std::int8_t>(c.china_card_holder);
  d.china_card_playable = static_cast<std::int8_t>(c.china_card_playable);
  d.persistent_effects_lo = lo32(c.persistent_effects);
  d.persistent_effects_hi = hi32(c.persistent_effects);

  d.headline_stage = static_cast<std::int8_t>(c.headline_stage);
  d.headline_first_card = static_cast<std::int8_t>(c.headline_first_card);
  d.headline_second_card = static_cast<std::int8_t>(c.headline_second_card);
  d.headline_first_owner = static_cast<std::int8_t>(c.headline_first_owner);
  d.headline_second_owner = static_cast<std::int8_t>(c.headline_second_owner);

  const std::uint8_t h_cards[2] = {c.headline_us_card, c.headline_ussr_card};
  for (int s = 0; s < kNumPlayers; ++s) {
    const std::uint8_t hc = h_cards[s];
    d.headline_picked[at(s)] = (hc != 0) ? 1 : 0;
    const ts::Player opp_p = seat_to_ts_player(1 - s);
    const bool revealed_now =
        (hc != 0) &&
        ((c.current_phase != ts::Phase::HEADLINE) || (c.headline_stage >= 1) ||
         (ts::SpaceRace::revealed_headline(c, opp_p) == hc));
    d.headline_public_card[at(s)] = revealed_now ? static_cast<std::int8_t>(hc) : 0;
    d.headline_secret_card[at(s)] =
        (hc != 0 && !revealed_now) ? static_cast<std::int8_t>(hc) : 0;
  }

  for (int i = 0; i < kNumCountries; ++i) {
    d.countries_us[at(i)] = static_cast<std::int8_t>(c.countries[at(i)].us_influence);
    d.countries_ussr[at(i)] = static_cast<std::int8_t>(c.countries[at(i)].ussr_influence);
  }

  d.ctx_stack_depth = static_cast<std::int8_t>(c.ctx_stack_depth);
  for (int k = 0; k < kCtxDepthMax; ++k) {
    const auto& f = c.ctx_stack[at(k)];
    auto& sc = d.ctx_scalars[at(k)];
    sc[0] = static_cast<int>(f.decision_player);
    sc[1] = static_cast<int>(f.decision_type);
    sc[2] = static_cast<int>(f.op_mode);
    sc[3] = static_cast<int>(f.pending_op_card);
    sc[4] = static_cast<int>(f.pending_ops_value);
    sc[5] = static_cast<int>(f.remaining_steps);
    sc[6] = static_cast<int>(f.max_per_country);
    sc[7] = static_cast<int>(f.allow_early_stop);
    sc[8] = static_cast<int>(f.resolving_card);
    sc[9] = static_cast<int>(f.timing_branch);
    sc[10] = static_cast<int>(f.suppress_op_card_event);
    sc[11] = static_cast<int>(f.event_granted_ops);
    sc[12] = static_cast<int>(f.pending_roll);
    sc[13] = static_cast<int>(f.roll_target);
    sc[14] = static_cast<int>(f.roll_actor);
    sc[15] = static_cast<int>(f.event_stage);
    sc[16] = static_cast<int>(f.ops_plain);

    auto& bw = d.ctx_bitwords[at(k)];
    bw[0] = lo32(f.start_influence_nodes[0]);
    bw[1] = hi32(f.start_influence_nodes[0]);
    bw[2] = lo32(f.start_influence_nodes[1]);
    bw[3] = hi32(f.start_influence_nodes[1]);
    bw[4] = lo32(f.visited_nodes[0]);
    bw[5] = hi32(f.visited_nodes[0]);
    bw[6] = lo32(f.visited_nodes[1]);
    bw[7] = hi32(f.visited_nodes[1]);
    bw[8] = lo32(f.node_count_bits[0]);
    bw[9] = hi32(f.node_count_bits[0]);
    bw[10] = lo32(f.node_count_bits[1]);
    bw[11] = hi32(f.node_count_bits[1]);
    bw[12] = lo32(f.node_count_bits[2]);
    bw[13] = hi32(f.node_count_bits[2]);
  }

  for (int s = 0; s < kNumPlayers; ++s) {
    d.last_play_meta[at(s)][0] = static_cast<std::int8_t>(c.last_play[at(s)].card);
    d.last_play_meta[at(s)][1] = static_cast<std::int8_t>(c.last_play[at(s)].use);
    d.last_play_meta[at(s)][2] = static_cast<std::int8_t>(c.last_play[at(s)].turn);
    for (int i = 0; i < kNumCountries; ++i) {
      d.last_play_own_delta[at(s)][at(i)] = c.last_play[at(s)].own_delta[at(i)];
      d.last_play_other_delta[at(s)][at(i)] = c.last_play[at(s)].other_delta[at(i)];
    }
    d.hand_count[at(s)] = 0;
    d.unknown_hand_count[at(s)] = 0;
    d.hand_secret[at(s)].fill(0);
    d.tehran_peek_secret[at(s)].fill(0);
  }
  d.open_play_meta[0] = static_cast<std::int16_t>(c.open_play.owner);
  d.open_play_meta[1] = static_cast<std::int16_t>(c.open_play.card);
  d.open_play_meta[2] = static_cast<std::int16_t>(c.open_play.use);
  d.open_play_meta[3] = static_cast<std::int16_t>(c.open_play.turn);
  d.open_play_meta[4] = static_cast<std::int16_t>(c.open_play.next_headline_card);
  d.open_play_meta[5] = static_cast<std::int16_t>(c.open_play.next_headline_owner);
  for (int i = 0; i < kNumCountries; ++i) {
    d.open_play_start[0][at(i)] = static_cast<std::int16_t>(c.open_play.start[at(i)].us_influence);
    d.open_play_start[1][at(i)] = static_cast<std::int16_t>(c.open_play.start[at(i)].ussr_influence);
  }
  d.deck_secret.fill(0);
  d.draw_deck_count = 0;
  d.tehran_peek_count = 0;
  const bool tehran = is_tehran_resolving(c);

  for (int idx = 0; idx < kNumCards; ++idx) {
    const std::uint8_t cid = static_cast<std::uint8_t>(idx + 1);
    const ts::CardLocation loc = c.card_locations[cid];
    d.card_public_zone[at(idx)] = kPubZoneUnseenPool;
    switch (loc) {
      case ts::CardLocation::UNAVAILABLE:
        d.card_public_zone[at(idx)] = kPubZoneUnavailable;
        break;
      case ts::CardLocation::DRAW_DECK:
        d.card_public_zone[at(idx)] = kPubZoneUnseenPool;
        d.deck_secret[at(idx)] = 1;
        d.draw_deck_count++;
        break;
      case ts::CardLocation::HAND_US_UNKNOWN:
        d.card_public_zone[at(idx)] = kPubZoneUnseenPool;
        d.hand_secret[kSeatUS][at(idx)] = 1;
        d.hand_count[kSeatUS]++;
        d.unknown_hand_count[kSeatUS]++;
        break;
      case ts::CardLocation::HAND_US_KNOWN:
        d.card_public_zone[at(idx)] = kPubZoneHandUSKnown;
        d.hand_count[kSeatUS]++;
        break;
      case ts::CardLocation::HAND_USSR_UNKNOWN:
        d.card_public_zone[at(idx)] = kPubZoneUnseenPool;
        d.hand_secret[kSeatUSSR][at(idx)] = 1;
        d.hand_count[kSeatUSSR]++;
        d.unknown_hand_count[kSeatUSSR]++;
        break;
      case ts::CardLocation::HAND_USSR_KNOWN:
        d.card_public_zone[at(idx)] = kPubZoneHandUSSRKnown;
        d.hand_count[kSeatUSSR]++;
        break;
      case ts::CardLocation::DISCARD_PILE:
        d.card_public_zone[at(idx)] = kPubZoneDiscard;
        break;
      case ts::CardLocation::REMOVED_FROM_GAME:
        d.card_public_zone[at(idx)] = kPubZoneRemoved;
        break;
      case ts::CardLocation::ONGOING_EVENT:
        d.card_public_zone[at(idx)] = kPubZoneOngoing;
        break;
      case ts::CardLocation::PEEKED_TEMP:
        if (tehran) {
          d.card_public_zone[at(idx)] = kPubZoneUnseenPool;
          d.tehran_peek_secret[kSeatUS][at(idx)] = 1;
          d.tehran_peek_count++;
        } else {
          d.card_public_zone[at(idx)] = kPubZonePeekedPublic;
        }
        break;
      case ts::CardLocation::HEADLINE_COMMITTED:
        d.card_public_zone[at(idx)] = kPubZoneHeadlineCommitted;
        break;
    }
  }
}

void sync_core_from_schema(TwilightStruggleData& d) noexcept {
  ts::GameState c{};
  c.victory_points = d.victory_points;
  c.defcon = static_cast<std::uint8_t>(d.defcon);
  c.us_mil_ops = static_cast<std::uint8_t>(d.us_mil_ops);
  c.ussr_mil_ops = static_cast<std::uint8_t>(d.ussr_mil_ops);
  c.us_space_track = static_cast<std::uint8_t>(d.us_space_track);
  c.ussr_space_track = static_cast<std::uint8_t>(d.ussr_space_track);
  c.turn = static_cast<std::uint8_t>(d.turn);
  c.action_round = static_cast<std::uint8_t>(d.action_round);
  c.phasing_player = static_cast<ts::Player>(d.phasing_player);
  c.current_phase = static_cast<ts::Phase>(d.current_phase);
  c.forced_card_player = static_cast<ts::Player>(d.forced_card_player);
  c.forced_card_id = static_cast<std::uint8_t>(d.forced_card_id);
  c.defcon_dropped_to_2 = static_cast<std::uint8_t>(d.defcon_dropped_to_2);
  c.china_card_holder = static_cast<ts::Player>(d.china_card_holder);
  c.china_card_playable = static_cast<std::uint8_t>(d.china_card_playable);
  c.persistent_effects = pack64(d.persistent_effects_lo, d.persistent_effects_hi);

  c.headline_stage = static_cast<std::uint8_t>(d.headline_stage);
  c.headline_first_card = static_cast<std::uint8_t>(d.headline_first_card);
  c.headline_second_card = static_cast<std::uint8_t>(d.headline_second_card);
  c.headline_first_owner = static_cast<ts::Player>(d.headline_first_owner);
  c.headline_second_owner = static_cast<ts::Player>(d.headline_second_owner);

  auto resolve_headline_card = [&](int s) -> std::uint8_t {
    if (d.headline_picked[at(s)] == 0) return 0;
    if (d.headline_public_card[at(s)] > 0) return static_cast<std::uint8_t>(d.headline_public_card[at(s)]);
    if (d.headline_secret_card[at(s)] > 0 && d.headline_secret_card[at(s)] <= kNumCards) {
      return static_cast<std::uint8_t>(d.headline_secret_card[at(s)]);
    }
    // Unrandomized hidden first-picker slot: non-zero sentinel 1 marks "picked" until randomize_unseen fills it.
    return 1;
  };
  c.headline_us_card = resolve_headline_card(kSeatUS);
  c.headline_ussr_card = resolve_headline_card(kSeatUSSR);

  for (int i = 0; i < kNumCountries; ++i) {
    c.countries[at(i)].us_influence = static_cast<std::uint8_t>(std::max<int>(0, d.countries_us[at(i)]));
    c.countries[at(i)].ussr_influence = static_cast<std::uint8_t>(std::max<int>(0, d.countries_ussr[at(i)]));
  }

  c.ctx_stack_depth = static_cast<std::uint8_t>(std::clamp<int>(d.ctx_stack_depth, 0, kCtxDepthMax - 1));
  for (int k = 0; k < kCtxDepthMax; ++k) {
    auto& f = c.ctx_stack[at(k)];
    const auto& sc = d.ctx_scalars[at(k)];
    f.decision_player = static_cast<ts::Player>(sc[0]);
    f.decision_type = static_cast<ts::DecisionType>(sc[1]);
    f.op_mode = static_cast<ts::OpMode>(sc[2]);
    f.pending_op_card = static_cast<std::uint8_t>(sc[3]);
    f.pending_ops_value = static_cast<std::uint8_t>(sc[4]);
    f.remaining_steps = static_cast<std::uint8_t>(sc[5]);
    f.max_per_country = static_cast<std::uint8_t>(sc[6]);
    f.allow_early_stop = static_cast<std::uint8_t>(sc[7]);
    f.resolving_card = static_cast<std::uint8_t>(sc[8]);
    f.timing_branch = static_cast<std::uint8_t>(sc[9]);
    f.suppress_op_card_event = static_cast<std::uint8_t>(sc[10]);
    f.event_granted_ops = static_cast<std::uint8_t>(sc[11]);
    f.pending_roll = static_cast<ts::RollType>(sc[12]);
    f.roll_target = static_cast<std::uint8_t>(sc[13]);
    f.roll_actor = static_cast<ts::Player>(sc[14]);
    f.event_stage = static_cast<std::uint8_t>(sc[15]);
    f.ops_plain = static_cast<std::uint8_t>(sc[16]);

    const auto& bw = d.ctx_bitwords[at(k)];
    f.start_influence_nodes[0] = pack64(bw[0], bw[1]);
    f.start_influence_nodes[1] = pack64(bw[2], bw[3]);
    f.visited_nodes[0] = pack64(bw[4], bw[5]);
    f.visited_nodes[1] = pack64(bw[6], bw[7]);
    f.node_count_bits[0] = pack64(bw[8], bw[9]);
    f.node_count_bits[1] = pack64(bw[10], bw[11]);
    f.node_count_bits[2] = pack64(bw[12], bw[13]);
  }

  for (int s = 0; s < kNumPlayers; ++s) {
    c.last_play[at(s)].card = static_cast<std::uint8_t>(std::max<int>(0, d.last_play_meta[at(s)][0]));
    c.last_play[at(s)].use = static_cast<ts::PlayUse>(std::max<int>(0, d.last_play_meta[at(s)][1]));
    c.last_play[at(s)].turn = static_cast<std::uint8_t>(std::max<int>(0, d.last_play_meta[at(s)][2]));
    for (int i = 0; i < kNumCountries; ++i) {
      c.last_play[at(s)].own_delta[at(i)] = d.last_play_own_delta[at(s)][at(i)];
      c.last_play[at(s)].other_delta[at(i)] = d.last_play_other_delta[at(s)][at(i)];
    }
  }
  c.open_play.owner = static_cast<ts::Player>(d.open_play_meta[0]);
  c.open_play.card = static_cast<std::uint8_t>(std::max<int>(0, d.open_play_meta[1]));
  c.open_play.use = static_cast<ts::PlayUse>(std::max<int>(0, d.open_play_meta[2]));
  c.open_play.turn = static_cast<std::uint8_t>(std::max<int>(0, d.open_play_meta[3]));
  c.open_play.next_headline_card = static_cast<std::uint8_t>(std::max<int>(0, d.open_play_meta[4]));
  c.open_play.next_headline_owner = static_cast<ts::Player>(d.open_play_meta[5]);
  for (int i = 0; i < kNumCountries; ++i) {
    c.open_play.start[at(i)].us_influence = static_cast<std::uint8_t>(std::clamp<int>(d.open_play_start[0][at(i)], 0, 255));
    c.open_play.start[at(i)].ussr_influence = static_cast<std::uint8_t>(std::clamp<int>(d.open_play_start[1][at(i)], 0, 255));
  }

  c.card_locations[0] = ts::CardLocation::UNAVAILABLE;
  for (int idx = 0; idx < kNumCards; ++idx) {
    const std::uint8_t cid = static_cast<std::uint8_t>(idx + 1);
    switch (static_cast<PublicCardZone>(d.card_public_zone[at(idx)])) {
      case kPubZoneUnavailable:
        c.card_locations[cid] = ts::CardLocation::UNAVAILABLE;
        break;
      case kPubZoneHandUSKnown:
        c.card_locations[cid] = ts::CardLocation::HAND_US_KNOWN;
        break;
      case kPubZoneHandUSSRKnown:
        c.card_locations[cid] = ts::CardLocation::HAND_USSR_KNOWN;
        break;
      case kPubZoneDiscard:
        c.card_locations[cid] = ts::CardLocation::DISCARD_PILE;
        break;
      case kPubZoneRemoved:
        c.card_locations[cid] = ts::CardLocation::REMOVED_FROM_GAME;
        break;
      case kPubZoneOngoing:
        c.card_locations[cid] = ts::CardLocation::ONGOING_EVENT;
        break;
      case kPubZonePeekedPublic:
        c.card_locations[cid] = ts::CardLocation::PEEKED_TEMP;
        break;
      case kPubZoneHeadlineCommitted:
        c.card_locations[cid] = ts::CardLocation::HEADLINE_COMMITTED;
        break;
      case kPubZoneUnseenPool:
      default:
        if (d.hand_secret[kSeatUS][at(idx)] == 1) {
          c.card_locations[cid] = ts::CardLocation::HAND_US_UNKNOWN;
        } else if (d.hand_secret[kSeatUSSR][at(idx)] == 1) {
          c.card_locations[cid] = ts::CardLocation::HAND_USSR_UNKNOWN;
        } else if (d.tehran_peek_secret[kSeatUS][at(idx)] == 1) {
          c.card_locations[cid] = ts::CardLocation::PEEKED_TEMP;
        } else {
          c.card_locations[cid] = ts::CardLocation::DRAW_DECK;
        }
        break;
    }
  }
  c.card_locations[ts::card_ids::THE_CHINA_CARD] = ts::CardLocation::ONGOING_EVENT;
  c.rng_state = 0;
  d.core = c;
}

}  // namespace board_ai::twilightstruggle
