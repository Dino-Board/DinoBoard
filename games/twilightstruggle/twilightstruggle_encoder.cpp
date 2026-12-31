#include "twilightstruggle_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "ts_core/ts/card_handlers.hpp"
#include "ts_core/ts/war_events.hpp"

namespace board_ai::twilightstruggle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline float* append_token(std::vector<float>* out, int entity_id, int anchor_idx,
                           int token_type) {
  const std::size_t base = out->size();
  out->resize(base + TwilightStruggleEncoder::kTokenDim, 0.0f);
  float* t = out->data() + base;
  t[0] = 1.0f;
  t[1] = static_cast<float>(entity_id);
  t[2] = (anchor_idx >= 0) ? static_cast<float>(1 + anchor_idx) : 0.0f;
  t[3] = static_cast<float>(token_type);
  return t;
}

inline std::uint64_t pack64(std::int32_t lo, std::int32_t hi) noexcept {
  return static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) |
         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(hi)) << 32);
}

// Reconstructs a strict perspective-only ts::GameState view from `d`, never reading
// hand_secret[opp], headline_secret_card[opp], tehran_peek_secret[opp], or deck_secret.
ts::GameState build_perspective_view(const TwilightStruggleData& d, int me) noexcept {
  ts::GameState c{};
  c.victory_points = d.victory_points;
  c.defcon = static_cast<std::uint8_t>(std::clamp<int>(d.defcon, 1, 5));
  c.us_mil_ops = static_cast<std::uint8_t>(std::max<int>(0, d.us_mil_ops));
  c.ussr_mil_ops = static_cast<std::uint8_t>(std::max<int>(0, d.ussr_mil_ops));
  c.us_space_track = static_cast<std::uint8_t>(std::clamp<int>(d.us_space_track, 0, 8));
  c.ussr_space_track = static_cast<std::uint8_t>(std::clamp<int>(d.ussr_space_track, 0, 8));
  c.turn = static_cast<std::uint8_t>(std::clamp<int>(d.turn, 1, 10));
  c.action_round = static_cast<std::uint8_t>(std::clamp<int>(d.action_round, 0, 8));
  c.phasing_player = static_cast<ts::Player>(d.phasing_player);
  c.current_phase = static_cast<ts::Phase>(d.current_phase);
  c.forced_card_player = static_cast<ts::Player>(d.forced_card_player);
  c.forced_card_id = static_cast<std::uint8_t>(std::max<int>(0, d.forced_card_id));
  c.defcon_dropped_to_2 = static_cast<std::uint8_t>(d.defcon_dropped_to_2);
  c.china_card_holder = static_cast<ts::Player>(d.china_card_holder);
  c.china_card_playable = static_cast<std::uint8_t>(d.china_card_playable);
  c.persistent_effects = pack64(d.persistent_effects_lo, d.persistent_effects_hi);
  c.headline_stage = static_cast<std::uint8_t>(d.headline_stage);
  c.headline_first_card = static_cast<std::uint8_t>(std::max<int>(0, d.headline_first_card));
  c.headline_second_card = static_cast<std::uint8_t>(std::max<int>(0, d.headline_second_card));
  c.headline_first_owner = static_cast<ts::Player>(d.headline_first_owner);
  c.headline_second_owner = static_cast<ts::Player>(d.headline_second_owner);

  auto resolve_hl = [&](int s) -> std::uint8_t {
    if (d.headline_picked[at(s)] == 0) return 0;
    if (d.headline_public_card[at(s)] > 0) return static_cast<std::uint8_t>(d.headline_public_card[at(s)]);
    if (s == me && d.headline_secret_card[at(s)] > 0 && d.headline_secret_card[at(s)] <= kNumCards) {
      return static_cast<std::uint8_t>(d.headline_secret_card[at(s)]);
    }
    return 1;
  };
  c.headline_us_card = resolve_hl(kSeatUS);
  c.headline_ussr_card = resolve_hl(kSeatUSSR);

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
    c.open_play.start[at(i)].us_influence =
        static_cast<std::uint8_t>(std::clamp<int>(d.open_play_start[0][at(i)], 0, 255));
    c.open_play.start[at(i)].ussr_influence =
        static_cast<std::uint8_t>(std::clamp<int>(d.open_play_start[1][at(i)], 0, 255));
  }
  const bool tehran = is_tehran_resolving(c);
  for (int idx = 0; idx < kNumCards; ++idx) {
    const std::uint8_t cid = static_cast<std::uint8_t>(idx + 1);
    switch (static_cast<PublicCardZone>(d.card_public_zone[at(idx)])) {
      case kPubZoneUnavailable: c.card_locations[cid] = ts::CardLocation::UNAVAILABLE; break;
      case kPubZoneHandUSKnown: c.card_locations[cid] = ts::CardLocation::HAND_US_KNOWN; break;
      case kPubZoneHandUSSRKnown: c.card_locations[cid] = ts::CardLocation::HAND_USSR_KNOWN; break;
      case kPubZoneDiscard: c.card_locations[cid] = ts::CardLocation::DISCARD_PILE; break;
      case kPubZoneRemoved: c.card_locations[cid] = ts::CardLocation::REMOVED_FROM_GAME; break;
      case kPubZoneOngoing: c.card_locations[cid] = ts::CardLocation::ONGOING_EVENT; break;
      case kPubZonePeekedPublic: c.card_locations[cid] = ts::CardLocation::PEEKED_TEMP; break;
      case kPubZoneHeadlineCommitted: c.card_locations[cid] = ts::CardLocation::HEADLINE_COMMITTED; break;
      case kPubZoneUnseenPool:
      default:
        if (me >= 0 && me < kNumPlayers && d.hand_secret[at(me)][at(idx)] == 1) {
          c.card_locations[cid] = (me == kSeatUS) ? ts::CardLocation::HAND_US_UNKNOWN
                                                  : ts::CardLocation::HAND_USSR_UNKNOWN;
        } else if (tehran && me == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) {
          c.card_locations[cid] = ts::CardLocation::PEEKED_TEMP;
        } else {
          c.card_locations[cid] = ts::CardLocation::DRAW_DECK;
        }
        break;
    }
  }
  c.card_locations[ts::card_ids::THE_CHINA_CARD] = ts::CardLocation::ONGOING_EVENT;
  return c;
}

TwilightStruggleBeliefSummary fallback_belief_summary(const TwilightStruggleData& d, int me) noexcept {
  TwilightStruggleBeliefSummary out{};
  const int opp = 1 - me;
  out.opp_unknown_count = std::max<int>(0, d.unknown_hand_count[at(opp)]);
  out.draw_deck_count = std::max<int>(0, d.draw_deck_count);
  std::array<int, kNumCards> unseen{};
  for (int idx = 0; idx < kNumCards; ++idx) {
    if (d.card_public_zone[at(idx)] != kPubZoneUnseenPool) continue;
    if (d.hand_secret[at(me)][at(idx)] == 1) continue;
    if (me == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) continue;
    unseen[at(idx)] = 1;
    out.unseen_pool_count++;
  }
  const float p_base = (out.unseen_pool_count > 0)
      ? std::clamp(static_cast<float>(out.opp_unknown_count) / static_cast<float>(out.unseen_pool_count),
                     0.0f, 1.0f)
      : 0.0f;
  constexpr std::array<int, kNumRegionTokens> kRegScoring = {
      ts::card_ids::EUROPE_SCORING, ts::card_ids::ASIA_SCORING, ts::card_ids::MIDDLE_EAST_SCORING,
      ts::card_ids::AFRICA_SCORING, ts::card_ids::CENTRAL_AMERICA_SCORING,
      ts::card_ids::SOUTH_AMERICA_SCORING, ts::card_ids::SE_ASIA_SCORING};
  for (int idx = 0; idx < kNumCards; ++idx) {
    const int cid = idx + 1;
    const int pub = d.card_public_zone[at(idx)];
    const bool known_opp = (opp == kSeatUS && pub == kPubZoneHandUSKnown) ||
                           (opp == kSeatUSSR && pub == kPubZoneHandUSSRKnown);
    const float p = known_opp ? 1.0f : (unseen[at(idx)] ? p_base : 0.0f);
    out.opp_hold_prob[at(idx)] = p;
    if (p > 0.0f) {
      const auto& ci = ts::CardData::get_card(static_cast<std::uint8_t>(cid));
      if (ci.ops >= 3) out.opp_expected_high_ops += p;
      if (ci.is_scoring) out.opp_expected_scoring += p;
      if (cid == ts::card_ids::WARGAMES) out.opp_wargames_prob = p;
    }
  }
  for (int r = 0; r < kNumRegionTokens; ++r) {
    out.opp_region_scoring_prob[at(r)] = out.opp_hold_prob[at(kRegScoring[at(r)] - 1)];
  }
  return out;
}

bool is_defcon2_suicide(std::uint8_t cid, ts::Player me, int defcon) noexcept {
  if (defcon > 2) return false;
  using namespace ts::card_ids;
  if (cid == DUCK_AND_COVER || cid == WE_WILL_BURY_YOU ||
      cid == SOVIETS_SHOOT_DOWN_KAL_007 || cid == OLYMPIC_GAMES) {
    return true;
  }
  if (me == ts::Player::USSR && (cid == CIA_CREATED || cid == GRAIN_SALES || cid == MISSILE_ENVY)) {
    return true;
  }
  if (me == ts::Player::US &&
      (cid == LONE_GUNMAN || cid == MISSILE_ENVY || cid == FIVE_YEAR_PLAN)) {
    return true;
  }
  return false;
}

bool is_trap_discard_card(std::uint8_t cid, ts::Player me, const ts::GameState& core) noexcept {
  const auto& ci = ts::CardData::get_card(cid);
  if (ci.is_scoring || cid == ts::card_ids::THE_CHINA_CARD) return false;
  const int eff_ops = ts::Operations::get_effective_ops(core, cid, me);
  if (eff_ops >= 2) return true;
  const bool trapped = (me == ts::Player::US && core.has_flag(ts::effect_bits::QUAGMIRE_ACTIVE)) ||
                       (me == ts::Player::USSR && core.has_flag(ts::effect_bits::BEAR_TRAP_ACTIVE));
  return trapped && ci.ops >= 2;
}

int score_se_asia_delta(const ts::Player* ctrl, ts::Player me) noexcept {
  int net = 0;
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    if (!ci.in_southeast_asia) continue;
    const int pts = (c == ts::countries::THAILAND) ? 2 : 1;
    if (ctrl[c] == ts::Player::US) net += pts;
    else if (ctrl[c] == ts::Player::USSR) net -= pts;
  }
  return (me == ts::Player::US) ? net : -net;
}

int score_card_delta(const ts::GameState& core, const ts::Player* ctrl, std::uint8_t cid,
                     ts::Player me, bool is_final) noexcept {
  using namespace ts::card_ids;
  if (cid == SE_ASIA_SCORING) return is_final ? 0 : score_se_asia_delta(ctrl, me);
  ts::Region reg = ts::Region::NONE_REGION;
  if (cid == EUROPE_SCORING) reg = ts::Region::EUROPE;
  else if (cid == ASIA_SCORING) reg = ts::Region::ASIA;
  else if (cid == MIDDLE_EAST_SCORING) reg = ts::Region::MIDDLE_EAST;
  else if (cid == AFRICA_SCORING) reg = ts::Region::AFRICA;
  else if (cid == CENTRAL_AMERICA_SCORING) reg = ts::Region::CENTRAL_AMERICA;
  else if (cid == SOUTH_AMERICA_SCORING) reg = ts::Region::SOUTH_AMERICA;
  if (reg == ts::Region::NONE_REGION) return 0;
  const auto sum = ts::Scoring::evaluate_region(core, reg, is_final);
  if (reg == ts::Region::EUROPE) {
    if (sum.us_status == ts::RegionalStatus::CONTROL) {
      return (me == ts::Player::US) ? ts::effect_bits::EUROPE_CONTROL_VP : -ts::effect_bits::EUROPE_CONTROL_VP;
    }
    if (sum.ussr_status == ts::RegionalStatus::CONTROL) {
      return (me == ts::Player::USSR) ? ts::effect_bits::EUROPE_CONTROL_VP : -ts::effect_bits::EUROPE_CONTROL_VP;
    }
  }
  return (me == ts::Player::US) ? sum.net_delta : -sum.net_delta;
}

int compute_rem_ars(const TwilightStruggleData& d, const ts::GameState& core, ts::Player p) noexcept {
  const auto phase = static_cast<ts::Phase>(d.current_phase);
  if (d.turn >= 10 && phase > ts::Phase::ACTION_ROUND) return 0;
  if (phase == ts::Phase::END_TURN || phase == ts::Phase::DISCARD || phase == ts::Phase::GAME_OVER) {
    return 0;
  }
  const bool nso_ar8 = (p == ts::Player::US) && core.has_flag(ts::effect_bits::NORTH_SEA_OIL_ACTIVE);
  const int bonus_ar8 = (ts::SpaceRace::has_space_station_ar8(core, p) || nso_ar8) ? 1 : 0;
  const int base_ars = (d.turn <= 3 ? 6 : 7) + bonus_ar8;
  if (phase <= ts::Phase::HEADLINE) return base_ars;
  const int ar = std::max<int>(1, d.action_round);
  int rem = base_ars - ar + 1;
  if (p == ts::Player::USSR && static_cast<ts::Player>(d.phasing_player) == ts::Player::US) {
    rem -= 1;
  }
  return std::clamp(rem, 0, base_ars);
}

bool is_tier1_macro_threat(int cid) noexcept {
  using namespace ts::card_ids;
  switch (cid) {
    case DUCK_AND_COVER: case FIVE_YEAR_PLAN: case THE_CHINA_CARD: case CIA_CREATED:
    case DECOLONIZATION: case RED_SCARE_PURGE: case DE_STALINIZATION: case NUCLEAR_SUBS:
    case QUAGMIRE: case SALT_NEGOTIATIONS: case BEAR_TRAP: case MISSILE_ENVY:
    case WE_WILL_BURY_YOU: case BREZHNEV_DOCTRINE: case ABM_TREATY: case LONE_GUNMAN:
    case GRAIN_SALES: case THE_VOICE_OF_AMERICA: case ASK_NOT_WHAT_YOUR_COUNTRY_CAN_DO_FOR_YOU:
    case STAR_WARS: case SOVIETS_SHOOT_DOWN_KAL_007: case ORTEGA_ELECTED_IN_NICARAGUA:
    case TERRORISM: case ALDRICH_AMES: case WARGAMES: case DEFECTORS:
    case CONTAINMENT: case CUBAN_MISSILE_CRISIS: case HOW_I_LEARNED_TO_STOP_WORRYING:
    case SHUTTLE_DIPLOMACY: case CHERNOBYL: case NORAD: case BRUSH_WAR:
    case TEAR_DOWN_THIS_WALL: case MARINE_BARRACKS_BOMBING: case YURI_AND_SAMANTHA:
    case SOLIDARITY: case OUR_MAN_IN_TEHRAN: case VIETNAM_REVOLTS:
    case US_JAPAN_PACT: case FORMOSAN_RESOLUTION: case NASSER: case DE_GAULLE:
      return true;
    default: return false;
  }
}

struct WarMetrics {
  float win_prob = 0.0f;
  float expected_vp_actor = 0.0f;
};

WarMetrics compute_war_metrics(const ts::GameState& state, std::uint8_t cid, ts::Player actor,
                               const ts::Player* ctrl) noexcept {
  WarMetrics wm{};
  if (!ts::CardData::is_war_card(cid) || actor == ts::Player::NONE) return wm;
  if (!ts::CardHandlers::can_trigger_event(state, cid, actor)) return wm;
  const ts::Player opp = ts::get_opponent(actor);
  const int threshold = (cid == ts::card_ids::BRUSH_WAR) ? 3 : 4;
  const float vp_award = (cid == ts::card_ids::BRUSH_WAR) ? 1.0f : 2.0f;
  auto eval_target = [&](std::uint8_t target) -> float {
    int mod = 0;
    if (cid == ts::card_ids::ARAB_ISRAELI_WAR && ctrl[target] == opp) mod--;
    const auto& ci = ts::MapData::get_country(target);
    for (std::uint8_t i = 0; i < ci.num_neighbors; ++i) {
      if (ctrl[ci.neighbors[i]] == opp) mod--;
    }
    if (ts::MapData::is_adjacent_to_superpower(target, opp)) mod--;
    const int need_roll = threshold - mod;
    if (need_roll <= 1) return 1.0f;
    if (need_roll > 6) return 0.0f;
    return static_cast<float>(7 - need_roll) / 6.0f;
  };
  std::uint8_t fixed = 255;
  if (ts::war_helpers::has_fixed_target(cid, fixed)) {
    wm.win_prob = eval_target(fixed);
  } else {
    for (std::uint8_t c = 0; c < kNumCountries; ++c) {
      if (ts::war_helpers::is_valid_war_target(state, cid, actor, c)) {
        wm.win_prob = std::max(wm.win_prob, eval_target(c));
      }
    }
  }
  const float fp_pen = (actor == ts::Player::US &&
                        state.has_flag(ts::effect_bits::FLOWER_POWER_ACTIVE) &&
                        !state.has_flag(ts::effect_bits::EVIL_EMPIRE_PLAYED))
                           ? 2.0f
                           : 0.0f;
  wm.expected_vp_actor = wm.win_prob * vp_award - fp_pen;
  return wm;
}

float expected_remaining_scorings(int r, int turn, int pub_sc) noexcept {
  const bool live_or_held = (pub_sc != kPubZoneDiscard && pub_sc != kPubZoneRemoved &&
                             pub_sc != kPubZoneUnavailable);
  if (r == 6) {
    // SE Asia is one-time and NEVER scores in Turn 10 Final Scoring.
    return (live_or_held || pub_sc == kPubZoneUnavailable) ? 1.0f : 0.0f;
  }
  const bool is_mid_card = (r >= 3);
  const float rem_early = (turn <= 3 && !is_mid_card && live_or_held) ? 1.0f : 0.0f;
  const float rem_mid = (turn <= 3)
                            ? 1.0f
                            : ((turn <= 7 && (live_or_held || pub_sc == kPubZoneUnavailable)) ? 1.0f : 0.0f);
  const float rem_late = (turn <= 7) ? 1.0f : (live_or_held ? 1.0f : 0.0f);
  return rem_early + rem_mid + rem_late + 1.0f;  // +1 for Turn 10 Final Scoring
}

float ops_modifier_for(const ts::GameState& state, ts::Player p) noexcept {
  if (p == ts::Player::NONE) return 0.0f;
  const bool raise = state.has_flag(p == ts::Player::US ? ts::effect_bits::CONTAINMENT_ACTIVE
                                                        : ts::effect_bits::BREZHNEV_DOCTRINE_ACTIVE);
  const bool purge = state.has_flag(p == ts::Player::US ? ts::effect_bits::PURGE_US_ACTIVE
                                                        : ts::effect_bits::PURGE_USSR_ACTIVE);
  return static_cast<float>((raise ? 1 : 0) - (purge ? 1 : 0));
}

void fill_card_rel_links(float* t, int cid) noexcept {
  const auto& meta = card_strategic_meta(cid);
  int link_pos = 0;
  for (int i = 0; i < meta.num_target_countries && link_pos < 6; ++i) {
    t[TwilightStruggleEncoder::kRelLinkCol + link_pos++] =
        static_cast<float>(8 + static_cast<int>(meta.target_countries[at(i)]));
  }
  for (int r = 0; r < kNumRegionTokens && link_pos < TwilightStruggleEncoder::kRelLinkCount; ++r) {
    if (meta.region_mask & (1u << r)) {
      t[TwilightStruggleEncoder::kRelLinkCol + link_pos++] = static_cast<float>(1 + r);
    }
  }
}

struct PlannedCard {
  int idx = 0;
  int cid = 0;
  bool is_scoring = false;
  bool is_suicide = false;
  bool can_space = false;
  bool can_event = false;
  int eff_ops = 0;
  float priority = 0.0f;
  float raw_yield = 0.0f;
};

struct PlannedCountry {
  int c = 0;
  int deficit = 0;
  float swing_vp = 0.0f;
};

}  // namespace

TwilightStruggleEncoder::TwilightStruggleEncoder() {
  layout_.num_tokens = 0;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_pointer_heads = 1;
  layout_.action_token.assign(kActionSpace, -1);
  layout_.action_head.assign(kActionSpace, -1);
  layout_.num_anchor_ids = kNumAnchorIds;
  layout_.anchor_action.assign(kNumAnchorIds, -1);
  for (int c = 0; c < kNumCountries; ++c) {
    layout_.anchor_action[at(kAnchorCountryBase + c)] = 116 + c;
  }
  for (int idx = 0; idx < kNumCards; ++idx) {
    layout_.anchor_action[at(kAnchorCardBase + idx)] = idx;
  }
  for (int r = 0; r < kNumRegions; ++r) {
    layout_.anchor_action[at(kAnchorRegionBase + r)] = 214 + r;
  }
  layout_.variable_tokens = true;
  layout_.token_positions = false;
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = false;
}

void TwilightStruggleEncoder::encode_features(const board_ai::IGameState& masked_state,
                                            int perspective_player,
                                            const board_ai::IBeliefTracker* tracker,
                                            std::vector<float>* out) const {
  out->clear();
  const auto& st = board_ai::checked_cast<TwilightStruggleState>(masked_state);
  const auto& d = st.data;
  const int me = (perspective_player >= 0 && perspective_player < kNumPlayers)
                     ? perspective_player
                     : static_cast<int>(d.current_player);
  const int opp = 1 - me;
  const ts::Player me_p = seat_to_ts_player(me);
  const ts::Player opp_p = seat_to_ts_player(opp);
  const ts::GameState view = build_perspective_view(d, me);
  const auto& ctx = view.ctx();

  const auto* ts_tracker = dynamic_cast<const TwilightStruggleBeliefTracker*>(tracker);
  const TwilightStruggleBeliefSummary belief =
      ts_tracker ? ts_tracker->summarize(d, me) : fallback_belief_summary(d, me);

  // Strict perspective-only flat legal mask & coup targets (ONLY when me_p is deciding!)
  const bool me_deciding = (ctx.decision_player == me_p && ctx.decision_type != ts::DecisionType::NONE);
  std::array<std::uint8_t, ts::FLAT_ACTION_SPACE_SIZE> flat_mask{};
  std::array<std::uint8_t, kNumCountries> coup_choice_mask{};
  bool has_coup_choice_mask = false;
  if (me_deciding) {
    ts::ActionMask::generate_flat_mask_212(view, flat_mask.data());
    has_coup_choice_mask = ts::ActionMask::coup_choice_targets(view, coup_choice_mask.data());
  }

  // Country control, border counts & Geopolitical Bridge / Chokepoint scores
  std::array<ts::Player, kNumCountries> ctrl{};
  std::array<int, kNumCountries> my_nbrs{};
  std::array<int, kNumCountries> opp_nbrs{};
  std::array<int, kNumCountries> my_inf_arr{};
  std::array<int, kNumCountries> opp_inf_arr{};
  for (int c = 0; c < kNumCountries; ++c) {
    ctrl[at(c)] = ts::Scoring::get_country_control(view, static_cast<std::uint8_t>(c));
    my_inf_arr[at(c)] = std::max<int>(0, (me == kSeatUS) ? d.countries_us[at(c)] : d.countries_ussr[at(c)]);
    opp_inf_arr[at(c)] = std::max<int>(0, (me == kSeatUS) ? d.countries_ussr[at(c)] : d.countries_us[at(c)]);
  }
  std::array<int, kNumCountries> my_access_cnt{};
  std::array<int, kNumCountries> opp_access_cnt{};
  std::array<int, kNumCountries> my_sole_bridge_src{};
  std::array<int, kNumCountries> opp_sole_bridge_src{};
  my_sole_bridge_src.fill(-1);
  opp_sole_bridge_src.fill(-1);
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    for (int n = 0; n < ci.num_neighbors; ++n) {
      const int nb = static_cast<int>(ci.neighbors[at(n)]);
      if (nb >= kNumCountries) continue;
      if (ctrl[at(nb)] == me_p) my_nbrs[at(c)]++;
      else if (ctrl[at(nb)] == opp_p) opp_nbrs[at(c)]++;
      if (my_inf_arr[at(nb)] > 0) {
        my_access_cnt[at(c)]++;
        my_sole_bridge_src[at(c)] = nb;
      }
      if (opp_inf_arr[at(nb)] > 0) {
        opp_access_cnt[at(c)]++;
        opp_sole_bridge_src[at(c)] = nb;
      }
    }
  }
  std::array<int, kNumCountries> bridge_nbrs_me{};
  std::array<int, kNumCountries> bridge_bgs_me{};
  std::array<int, kNumCountries> bridge_nbrs_opp{};
  std::array<int, kNumCountries> bridge_bgs_opp{};
  for (int nb = 0; nb < kNumCountries; ++nb) {
    const auto& nbi = ts::MapData::get_country(static_cast<std::uint8_t>(nb));
    if (my_inf_arr[at(nb)] == 0 && nbi.superpower_adjacent != me_p &&
        my_access_cnt[at(nb)] == 1 && my_sole_bridge_src[at(nb)] >= 0) {
      const int src = my_sole_bridge_src[at(nb)];
      bridge_nbrs_me[at(src)]++;
      if (nbi.battleground) bridge_bgs_me[at(src)]++;
    }
    if (opp_inf_arr[at(nb)] == 0 && nbi.superpower_adjacent != opp_p &&
        opp_access_cnt[at(nb)] == 1 && opp_sole_bridge_src[at(nb)] >= 0) {
      const int src = opp_sole_bridge_src[at(nb)];
      bridge_nbrs_opp[at(src)]++;
      if (nbi.battleground) bridge_bgs_opp[at(src)]++;
    }
  }

  const auto my_place = ts::Operations::placeable_countries(view, me_p);
  const auto opp_place = ts::Operations::placeable_countries(view, opp_p);
  const auto my_coup = ts::Operations::coupable_countries(view, me_p);
  const auto opp_coup = ts::Operations::coupable_countries(view, opp_p);
  auto has_bit = [](const std::array<std::uint64_t, 2>& m, int c) {
    return ((m[c >> 6] >> (c & 63)) & 1ULL) != 0;
  };

  std::array<ts::RegionScoreSummary, kNumRegions> reg_now{};
  std::array<ts::RegionScoreSummary, kNumRegions> reg_final{};
  std::array<int, kNumRegions> reg_nonbg_me{};
  std::array<int, kNumRegions> reg_nonbg_opp{};
  float projected_final_vp = 0.0f;
  for (int r = 0; r < kNumRegions; ++r) {
    const auto tr = static_cast<ts::Region>(r);
    reg_now[at(r)] = ts::Scoring::evaluate_region(view, tr, false);
    reg_final[at(r)] = ts::Scoring::evaluate_region(view, tr, true);
    int fd = static_cast<int>(reg_final[at(r)].net_delta);
    if (r == 0) {
      if (reg_final[0].us_status == ts::RegionalStatus::CONTROL) fd = ts::effect_bits::EUROPE_CONTROL_VP;
      else if (reg_final[0].ussr_status == ts::RegionalStatus::CONTROL) fd = -ts::effect_bits::EUROPE_CONTROL_VP;
    }
    projected_final_vp += static_cast<float>((me == kSeatUS) ? fd : -fd);
  }
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    const int r = static_cast<int>(ci.region);
    if (!ci.battleground && r >= 0 && r < kNumRegions) {
      if (ctrl[at(c)] == me_p) reg_nonbg_me[at(r)]++;
      else if (ctrl[at(c)] == opp_p) reg_nonbg_opp[at(r)]++;
    }
  }

  // Compute domination-unlocking / domination-blocking non-BG anchor flags (using Shuttle Diplomacy scored counts)
  std::array<bool, kNumCountries> is_nonbg_dom_anchor{};
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    const int r = static_cast<int>(ci.region);
    if (ci.battleground || r < 0 || r >= kNumRegions) continue;
    const auto& rs = reg_now[at(r)];
    const int my_bgs = (me == kSeatUS) ? rs.us_battlegrounds : rs.ussr_battlegrounds_scored;
    const int opp_bgs = (me == kSeatUS) ? rs.ussr_battlegrounds_scored : rs.us_battlegrounds;
    const int my_cnt = (me == kSeatUS) ? rs.us_countries : rs.ussr_countries_scored;
    const int opp_cnt = (me == kSeatUS) ? rs.ussr_countries_scored : rs.us_countries;
    const int my_nbg = reg_nonbg_me[at(r)];
    const int opp_nbg = reg_nonbg_opp[at(r)];
    const bool me_needs_nonbg = (my_bgs > opp_bgs) && ((my_nbg == 0) || (my_cnt <= opp_cnt));
    const bool blocks_opp_dom = (ctrl[at(c)] == me_p) && (opp_bgs > my_bgs) &&
                                (my_nbg == 1) && (opp_cnt <= my_cnt + 1);
    const bool opp_needs_nonbg = (ctrl[at(c)] != me_p) && (opp_bgs > my_bgs) &&
                                 ((opp_nbg == 0) || (opp_cnt <= my_cnt));
    if (me_needs_nonbg || blocks_opp_dom || opp_needs_nonbg) is_nonbg_dom_anchor[at(c)] = true;
  }

  // Unseen-pool threat & composition histograms (strictly perspective-safe)
  int unseen_scoring_cnt = 0;
  int discard_scoring_cnt = 0;
  std::array<int, 4> unseen_ops_cnt{};
  int unseen_me_cnt = 0;
  int unseen_opp_cnt = 0;
  int unseen_neutral_cnt = 0;
  int unseen_defcon_dropper_cnt = 0;
  int unseen_war_cnt = 0;
  int unseen_hand_disruptor_cnt = 0;
  for (int idx = 0; idx < kNumCards; ++idx) {
    const auto cid = static_cast<std::uint8_t>(idx + 1);
    const auto& ci = ts::CardData::get_card(cid);
    const int pub = d.card_public_zone[at(idx)];
    if (ci.is_scoring && pub == kPubZoneDiscard) discard_scoring_cnt++;
    if (pub != kPubZoneUnseenPool) continue;
    if (d.hand_secret[at(me)][at(idx)] == 1) continue;
    if (me == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) continue;
    const auto& meta = card_strategic_meta(cid);
    if (ci.is_scoring) unseen_scoring_cnt++;
    if (ci.ops >= 1 && ci.ops <= 4) unseen_ops_cnt[at(ci.ops - 1)]++;
    if (ci.side == me_p) unseen_me_cnt++;
    else if (ci.side == opp_p) unseen_opp_cnt++;
    else unseen_neutral_cnt++;
    if (meta.defcon_dropper) unseen_defcon_dropper_cnt++;
    if (ci.is_war_card) unseen_war_cnt++;
    if (meta.hand_disruptor) unseen_hand_disruptor_cnt++;
  }

  // --- Canonical Shared-Budget Planner (Order-Invariant!) ---
  const int rem_ars_me = compute_rem_ars(d, view, me_p);
  const int rem_ars_opp = compute_rem_ars(d, view, opp_p);
  const int max_space = ts::SpaceRace::has_animal_in_space(view, me_p) ? 2 : 1;
  const int space_slots_rem = std::max(0, max_space - static_cast<int>(view.get_space_turns_used(me_p)));

  std::array<bool, kNumCards> my_hand_flag{};
  std::array<bool, kNumCards> opp_known_flag{};
  std::vector<PlannedCard> hand_cards;
  hand_cards.reserve(12);
  for (int idx = 0; idx < kNumCards; ++idx) {
    const int cid = idx + 1;
    const int pub = d.card_public_zone[at(idx)];
    const bool in_my = (d.hand_secret[at(me)][at(idx)] == 1) ||
                       (me == kSeatUS && pub == kPubZoneHandUSKnown) ||
                       (me == kSeatUSSR && pub == kPubZoneHandUSSRKnown);
    const bool china_playable = (cid == ts::card_ids::THE_CHINA_CARD) &&
                                (d.china_card_holder == static_cast<int>(me_p)) &&
                                (d.china_card_playable != 0);
    if (opp == kSeatUS && pub == kPubZoneHandUSKnown) opp_known_flag[at(idx)] = true;
    if (opp == kSeatUSSR && pub == kPubZoneHandUSSRKnown) opp_known_flag[at(idx)] = true;
    if (!in_my && !china_playable) continue;
    my_hand_flag[at(idx)] = true;

    const auto& ci = ts::CardData::get_card(static_cast<std::uint8_t>(cid));
    const ts::Player ev_actor = (ci.side == opp_p) ? opp_p : me_p;
    PlannedCard pc;
    pc.idx = idx;
    pc.cid = cid;
    pc.is_scoring = ci.is_scoring;
    pc.is_suicide = is_defcon2_suicide(static_cast<std::uint8_t>(cid), me_p, d.defcon);
    pc.can_space = ts::SpaceRace::can_attempt_space(view, me_p, static_cast<std::uint8_t>(cid));
    pc.can_event = ts::CardHandlers::event_has_effect(view, static_cast<std::uint8_t>(cid), ev_actor);
    pc.eff_ops = ts::Operations::get_effective_ops(view, static_cast<std::uint8_t>(cid), me_p);
    if (pc.is_scoring) {
      pc.raw_yield = static_cast<float>(score_card_delta(view, ctrl.data(), static_cast<std::uint8_t>(cid), me_p, false));
      pc.priority = 1000.0f + pc.raw_yield;
    } else {
      const float rel_side = (ci.side == me_p) ? 1.0f : ((ci.side == opp_p) ? -1.0f : 0.0f);
      pc.raw_yield = 0.7f * static_cast<float>(pc.eff_ops) +
                     ((rel_side > 0.0f && pc.can_event) ? 1.5f : 0.0f) -
                     (pc.is_suicide ? 8.0f : 0.0f);
      pc.priority = static_cast<float>(pc.eff_ops) * 2.0f + (rel_side > 0.0f ? 1.2f : 0.0f) -
                    (cid == ts::card_ids::THE_CHINA_CARD ? 0.4f : 0.0f);
    }
    hand_cards.push_back(pc);
  }

  std::array<bool, kNumCards> card_in_budget{};
  std::array<bool, kNumCards> card_in_space{};
  std::array<bool, kNumCards> card_must_play{};
  std::array<bool, kNumCards> card_unmitigated_suicide{};
  std::array<float, kNumCards> card_raw_yield{};
  std::array<float, kNumCards> card_planned_yield{};
  int ars_left = rem_ars_me;
  int spaces_left = space_slots_rem;
  int playable_ops_budget = (ctx.decision_player == me_p) ? static_cast<int>(ctx.remaining_steps) : 0;
  int mandatory_scoring_count = 0;
  int unmitigated_suicide_count = 0;
  float total_card_planned_vp = 0.0f;

  // 1) Mandatory Scoring Cards first
  std::vector<PlannedCard> scoring_list, suicide_list, normal_list;
  for (const auto& pc : hand_cards) {
    card_raw_yield[at(pc.idx)] = pc.raw_yield;
    if (pc.is_scoring) {
      scoring_list.push_back(pc);
      card_must_play[at(pc.idx)] = true;
      mandatory_scoring_count++;
    } else if (pc.is_suicide) {
      suicide_list.push_back(pc);
    } else {
      normal_list.push_back(pc);
    }
  }
  auto cmp_canon = [](const PlannedCard& a, const PlannedCard& b) {
    if (a.priority != b.priority) return a.priority > b.priority;
    return a.cid < b.cid;
  };
  std::sort(scoring_list.begin(), scoring_list.end(), cmp_canon);
  std::sort(suicide_list.begin(), suicide_list.end(), [](const PlannedCard& a, const PlannedCard& b) {
    if (a.eff_ops != b.eff_ops) return a.eff_ops > b.eff_ops;
    return a.cid < b.cid;
  });
  std::sort(normal_list.begin(), normal_list.end(), cmp_canon);

  for (const auto& pc : scoring_list) {
    if (ars_left > 0) {
      ars_left--;
      card_in_budget[at(pc.idx)] = true;
      card_planned_yield[at(pc.idx)] = pc.raw_yield;
      total_card_planned_vp += pc.raw_yield;
    }
  }
  // 2) DEFCON-2 suicide disposal via Space Race
  for (const auto& pc : suicide_list) {
    if (pc.can_space && spaces_left > 0 && ars_left > 0) {
      spaces_left--;
      ars_left--;
      card_in_space[at(pc.idx)] = true;
      card_in_budget[at(pc.idx)] = true;
      card_planned_yield[at(pc.idx)] = 1.0f;
      total_card_planned_vp += 1.0f;
    } else {
      card_unmitigated_suicide[at(pc.idx)] = true;
      unmitigated_suicide_count++;
    }
  }
  // 3) Highest tactical value remaining cards up to rem_ars
  for (const auto& pc : normal_list) {
    if (ars_left <= 0) break;
    ars_left--;
    card_in_budget[at(pc.idx)] = true;
    playable_ops_budget += pc.eff_ops;
    const auto& ci = ts::CardData::get_card(static_cast<std::uint8_t>(pc.cid));
    const float ev_vp = (ci.side == me_p && pc.can_event) ? 1.0f : ((ci.side == opp_p && pc.can_event) ? -1.0f : 0.0f);
    card_planned_yield[at(pc.idx)] = ev_vp;
    total_card_planned_vp += ev_vp;
  }

  // Greedy country Ops budget allocation (sorted by bg_swing_desc, deficit_asc, c_asc)
  std::array<int, kNumCountries> deficit_me{};
  std::array<int, kNumCountries> deficit_opp{};
  std::array<float, kNumCountries> raw_country_swing{};
  std::array<bool, kNumCountries> country_in_budget{};
  std::array<float, kNumCountries> country_planned_vp{};
  std::vector<PlannedCountry> target_countries;
  target_countries.reserve(40);

  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    const int my_inf = (me == kSeatUS) ? d.countries_us[at(c)] : d.countries_ussr[at(c)];
    const int opp_inf = (me == kSeatUS) ? d.countries_ussr[at(c)] : d.countries_us[at(c)];
    const int stab = static_cast<int>(ci.stability);
    deficit_me[at(c)] = std::max({0, stab - my_inf, opp_inf + stab - my_inf});
    deficit_opp[at(c)] = std::max({0, stab - opp_inf, my_inf + stab - opp_inf});
    if (ci.battleground) {
      const float reg_wt = (ci.region == ts::Region::EUROPE) ? 5.0f
                           : ((ci.region == ts::Region::MIDDLE_EAST || ci.region == ts::Region::ASIA) ? 4.0f : 3.0f);
      raw_country_swing[at(c)] = (ctrl[at(c)] == opp_p) ? (reg_wt * 1.3f) : reg_wt;
    } else if (is_nonbg_dom_anchor[at(c)]) {
      raw_country_swing[at(c)] = (ctrl[at(c)] == opp_p) ? 3.5f : 2.5f;
    }
    const bool eligible = (deficit_me[at(c)] > 0) &&
                          (ci.battleground || is_nonbg_dom_anchor[at(c)]) &&
                          (has_bit(my_place, c) || has_bit(my_coup, c));
    if (eligible) {
      target_countries.push_back({c, deficit_me[at(c)], raw_country_swing[at(c)]});
    }
  }
  std::sort(target_countries.begin(), target_countries.end(),
            [](const PlannedCountry& a, const PlannedCountry& b) {
              if (a.swing_vp != b.swing_vp) return a.swing_vp > b.swing_vp;
              if (a.deficit != b.deficit) return a.deficit < b.deficit;
              return a.c < b.c;
            });
  int rem_ops_budget = playable_ops_budget;
  float total_country_planned_vp = 0.0f;
  std::array<float, kNumRegionTokens> reg_planned_vp_gain{};
  for (const auto& tc : target_countries) {
    if (tc.deficit <= rem_ops_budget) {
      rem_ops_budget -= tc.deficit;
      country_in_budget[at(tc.c)] = true;
      country_planned_vp[at(tc.c)] = tc.swing_vp;
      total_country_planned_vp += tc.swing_vp;
      const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(tc.c));
      const int r = static_cast<int>(ci.region);
      if (r >= 0 && r < kNumRegions) reg_planned_vp_gain[at(r)] += tc.swing_vp;
      if (ci.in_southeast_asia) reg_planned_vp_gain[6] += tc.swing_vp;
    }
  }

  const int req_mil_ops = std::clamp<int>(d.defcon, 1, 5);
  const int my_mil = (me == kSeatUS) ? d.us_mil_ops : d.ussr_mil_ops;
  const int opp_mil = (opp == kSeatUS) ? d.us_mil_ops : d.ussr_mil_ops;
  const float milops_net_vp_me =
      static_cast<float>(std::max(0, req_mil_ops - opp_mil) - std::max(0, req_mil_ops - my_mil));
  const float china_endgame_vp =
      (d.china_card_holder == static_cast<int>(me_p)) ? 1.0f
      : ((d.china_card_holder == static_cast<int>(opp_p)) ? -1.0f : 0.0f);
  const float global_planned_vp_me =
      total_card_planned_vp + total_country_planned_vp + projected_final_vp +
      milops_net_vp_me + china_endgame_vp;

  const bool chernobyl_active = view.has_flag(ts::effect_bits::CHERNOBYL_ACTIVE);
  const int chernobyl_reg = chernobyl_active
      ? static_cast<int>((view.persistent_effects & ts::effect_bits::CHERNOBYL_REGION_MASK) >>
                         ts::effect_bits::CHERNOBYL_REGION_SHIFT)
      : -1;
  const bool europe_ctrl_me =
      (reg_now[0].us_status == ts::RegionalStatus::CONTROL && me == kSeatUS) ||
      (reg_now[0].ussr_status == ts::RegionalStatus::CONTROL && me == kSeatUSSR);
  const bool europe_ctrl_opp =
      (reg_now[0].us_status == ts::RegionalStatus::CONTROL && opp == kSeatUS) ||
      (reg_now[0].ussr_status == ts::RegionalStatus::CONTROL && opp == kSeatUSSR);

  // --- 1. Global Token (type 0, 1 token) ---
  {
    float* t = append_token(out, kEntityNone, -1, kTokGlobal);
    float* f = t + kHeaderDim;
    const float my_vp = static_cast<float>((me == kSeatUS) ? d.victory_points : -d.victory_points);
    f[0] = std::clamp(my_vp / 20.0f, -1.0f, 1.0f);
    f[1] = static_cast<float>(d.defcon) / 5.0f;
    if (d.defcon >= 1 && d.defcon <= 5) f[2 + (d.defcon - 1)] = 1.0f;
    f[7] = static_cast<float>(d.turn) / 10.0f;
    f[8] = (d.turn <= 3) ? 1.0f : 0.0f;
    f[9] = (d.turn >= 4 && d.turn <= 7) ? 1.0f : 0.0f;
    f[10] = (d.turn >= 8) ? 1.0f : 0.0f;
    f[11] = static_cast<float>(d.action_round) / 8.0f;
    const int ph = static_cast<int>(d.current_phase);
    if (ph >= 0 && ph < 7) f[12 + ph] = 1.0f;
    const int dt = static_cast<int>(ctx.decision_type);
    if (dt >= 0 && dt < 8) f[19 + dt] = 1.0f;

    // HONEST_CONTEXT: op_mode & timing_ops_first gated strictly on spending Ops
    const bool spending_ops =
        ctx.pending_op_card != 0 && ctx.resolving_card == 0 &&
        (ctx.decision_type == ts::DecisionType::POINT_NODE ||
         (ctx.decision_type == ts::DecisionType::ROLL_DIE &&
          (ctx.pending_roll == ts::RollType::COUP ||
           ctx.pending_roll == ts::RollType::REALIGNMENT)));
    const int om = static_cast<int>(ctx.op_mode);
    if (spending_ops && om >= 0 && om < 3) f[27 + om] = 1.0f;

    f[30] = static_cast<float>(rem_ars_me) / 8.0f;
    f[31] = static_cast<float>(rem_ars_opp) / 8.0f;
    f[32] = static_cast<float>(d.draw_deck_count) / 60.0f;
    f[33] = d.defcon_dropped_to_2 ? 1.0f : 0.0f;
    f[34] = china_endgame_vp;
    f[35] = d.china_card_playable ? 1.0f : 0.0f;
    f[36] = (me == kSeatUS) ? 1.0f : -1.0f;
    f[37] = (static_cast<ts::Player>(d.phasing_player) == me_p) ? 1.0f : 0.0f;
    f[38] = std::clamp(static_cast<float>(ctx.remaining_steps) / 9.0f, 0.0f, 1.0f);
    f[39] = std::clamp(static_cast<float>(ctx.pending_ops_value) / 6.0f, 0.0f, 1.0f);
    f[40] = std::clamp(static_cast<float>(ctx.max_per_country) / 5.0f, 0.0f, 1.0f);
    f[41] = (me_deciding && flat_mask[ts::flat_slots::CONFIRM_DONE] != 0) ? 1.0f : 0.0f;
    const ts::Player spender =
        (ctx.decision_player != ts::Player::NONE) ? ctx.decision_player : ctx.roll_actor;
    f[42] = (spending_ops && spender != ts::Player::NONE && !ctx.suppress_op_card_event &&
             ctx.timing_branch == 0 && ts::CardData::is_opponent_card(ctx.pending_op_card, spender))
                ? 1.0f
                : 0.0f;
    f[43] = (ctx.timing_branch == 1 && (ctx.pending_op_card != 0 || ctx.resolving_card != 0))
                ? 1.0f
                : 0.0f;
    f[44] = ctx.event_granted_ops ? 1.0f : 0.0f;
    f[45] = ctx.suppress_op_card_event ? 1.0f : 0.0f;
    f[46] = std::clamp(static_cast<float>(ctx.event_stage) / 2.0f, 0.0f, 1.0f);
    f[47] = std::clamp(static_cast<float>(ctx.ops_plain) / 6.0f, 0.0f, 1.0f);
    f[48] = std::clamp(static_cast<float>(d.ctx_stack_depth) / 5.0f, 0.0f, 1.0f);
    f[49] = (me_deciding && ctx.decision_type == ts::DecisionType::SELECT_PLAY_MODE &&
             ctx.pending_op_card != 0)
                ? static_cast<float>(ts::Operations::grant_ops_for_card(
                      view, ctx.pending_op_card, me_p)) / 6.0f
                : 0.0f;
    f[50] = ops_modifier_for(view, me_p);
    f[51] = ops_modifier_for(view, opp_p);
    f[52] = static_cast<float>(d.headline_stage) / 3.0f;
    f[53] = (static_cast<ts::Player>(d.headline_first_owner) == me_p) ? 1.0f : 0.0f;
    f[54] = (static_cast<ts::Player>(d.headline_second_owner) == me_p) ? 1.0f : 0.0f;
    f[55] = d.headline_picked[at(me)] ? 1.0f : 0.0f;
    f[56] = d.headline_picked[at(opp)] ? 1.0f : 0.0f;
    f[57] = (ctx.pending_roll != ts::RollType::NONE ||
             ctx.decision_type == ts::DecisionType::ROLL_DIE) ? 1.0f : 0.0f;
    f[58] = (ctx.roll_actor == me_p) ? 1.0f : 0.0f;
    f[59] = ts_tracker ? (belief.used_neural_posterior ? 1.0f : 0.5f) : 0.0f;
    f[60] = europe_ctrl_me ? 1.0f : (europe_ctrl_opp ? -1.0f : 0.0f);
    f[61] = std::clamp(belief.opp_expected_high_ops / 5.0f, 0.0f, 2.0f);
    f[62] = std::clamp(belief.opp_expected_scoring / 3.0f, 0.0f, 2.0f);
    f[63] = std::clamp(belief.opp_wargames_prob, 0.0f, 1.0f);
    f[64] = std::clamp(projected_final_vp / 20.0f, -5.0f, 5.0f);
    f[65] = std::clamp(milops_net_vp_me / 5.0f, -1.0f, 1.0f);
    f[66] = static_cast<float>(unseen_scoring_cnt) / 7.0f;
    f[67] = static_cast<float>(discard_scoring_cnt) / 7.0f;
    f[68] = static_cast<float>(unseen_ops_cnt[0]) / 30.0f;
    f[69] = static_cast<float>(unseen_ops_cnt[1]) / 30.0f;
    f[70] = static_cast<float>(unseen_ops_cnt[2]) / 30.0f;
    f[71] = static_cast<float>(unseen_ops_cnt[3]) / 20.0f;
    f[72] = static_cast<float>(unseen_me_cnt) / 40.0f;
    f[73] = static_cast<float>(unseen_opp_cnt) / 40.0f;
    f[74] = static_cast<float>(unseen_neutral_cnt) / 30.0f;
    f[75] = static_cast<float>(unseen_defcon_dropper_cnt) / 12.0f;
    f[76] = static_cast<float>(unseen_war_cnt) / 5.0f;
    f[77] = static_cast<float>(unseen_hand_disruptor_cnt) / 13.0f;
    f[78] = 1.0f - std::clamp(static_cast<float>(d.draw_deck_count) / 16.0f, 0.0f, 1.0f);
    f[79] = (d.turn <= 3)
                ? static_cast<float>(4 - d.turn) / 4.0f
                : ((d.turn <= 7) ? static_cast<float>(8 - d.turn) / 4.0f : 0.0f);
    f[80] = chernobyl_active ? 1.0f : 0.0f;
    f[81] = (chernobyl_active && chernobyl_reg >= 0 && chernobyl_reg < kNumRegions)
                ? static_cast<float>(chernobyl_reg + 1) / 6.0f
                : 0.0f;
    // Layer 3: Deduplicated Planned Yield
    f[82] = std::clamp(global_planned_vp_me / 20.0f, -5.0f, 5.0f);
  }

  // --- 2. Region Tokens (type 1, 7 tokens: 0..5 main + 6 SE Asia) ---
  constexpr std::array<int, kNumRegionTokens> kRegScoringCid = {
      ts::card_ids::EUROPE_SCORING, ts::card_ids::ASIA_SCORING, ts::card_ids::MIDDLE_EAST_SCORING,
      ts::card_ids::AFRICA_SCORING, ts::card_ids::CENTRAL_AMERICA_SCORING,
      ts::card_ids::SOUTH_AMERICA_SCORING, ts::card_ids::SE_ASIA_SCORING};
  constexpr std::array<float, kNumRegionTokens> kPresVp = {3.f, 3.f, 3.f, 1.f, 1.f, 2.f, 0.f};
  constexpr std::array<float, kNumRegionTokens> kDomVp  = {7.f, 7.f, 5.f, 4.f, 3.f, 5.f, 0.f};
  constexpr std::array<float, kNumRegionTokens> kCtrlVp = {0.f, 9.f, 7.f, 6.f, 5.f, 6.f, 0.f};
  std::array<int, kNumRegions> total_bgs_reg{};
  int se_asia_me_cnt = 0;
  int se_asia_opp_cnt = 0;
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    const int r = static_cast<int>(ci.region);
    const bool is_bg = ci.battleground ||
                       (c == ts::countries::TAIWAN &&
                        view.has_flag(ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE));
    if (is_bg && r >= 0 && r < kNumRegions) total_bgs_reg[at(r)]++;
    if (ci.in_southeast_asia) {
      if (ctrl[at(c)] == me_p) se_asia_me_cnt++;
      else if (ctrl[at(c)] == opp_p) se_asia_opp_cnt++;
    }
  }

  for (int r = 0; r < kNumRegionTokens; ++r) {
    const int anchor = (r < kNumRegions) ? (kAnchorRegionBase + r) : -1;
    float* t = append_token(out, kEntityRegionBase + r, anchor, kTokRegion);
    t[kRelKeyCol] = static_cast<float>(1 + r);
    float* f = t + kHeaderDim;
    f[r] = 1.0f;
    const int sc_idx = kRegScoringCid[at(r)] - 1;
    const int pub_sc = d.card_public_zone[at(sc_idx)];
    if (r < kNumRegions) {
      const auto& rs = reg_now[at(r)];
      const auto& rf = reg_final[at(r)];
      int delta_me = (me == kSeatUS) ? rs.net_delta : -rs.net_delta;
      bool eu_ctrl_now = false;
      if (r == 0) {
        if (rs.us_status == ts::RegionalStatus::CONTROL) {
          delta_me = (me == kSeatUS) ? ts::effect_bits::EUROPE_CONTROL_VP : -ts::effect_bits::EUROPE_CONTROL_VP;
          eu_ctrl_now = true;
        } else if (rs.ussr_status == ts::RegionalStatus::CONTROL) {
          delta_me = (me == kSeatUSSR) ? ts::effect_bits::EUROPE_CONTROL_VP : -ts::effect_bits::EUROPE_CONTROL_VP;
          eu_ctrl_now = true;
        }
      }
      const float live_lim = eu_ctrl_now ? 5.0f : 1.0f;
      f[7] = std::clamp(static_cast<float>(delta_me) / 20.0f, -live_lim, live_lim);
      int delta_fin_me = (me == kSeatUS) ? rf.net_delta : -rf.net_delta;
      bool eu_ctrl_fin = false;
      if (r == 0) {
        if (rf.us_status == ts::RegionalStatus::CONTROL) {
          delta_fin_me = (me == kSeatUS) ? ts::effect_bits::EUROPE_CONTROL_VP : -ts::effect_bits::EUROPE_CONTROL_VP;
          eu_ctrl_fin = true;
        } else if (rf.ussr_status == ts::RegionalStatus::CONTROL) {
          delta_fin_me = (me == kSeatUSSR) ? ts::effect_bits::EUROPE_CONTROL_VP : -ts::effect_bits::EUROPE_CONTROL_VP;
          eu_ctrl_fin = true;
        }
      }
      const float fin_lim = eu_ctrl_fin ? 5.0f : 1.0f;
      f[8] = std::clamp(static_cast<float>(delta_fin_me) / 20.0f, -fin_lim, fin_lim);

      const int st_me = static_cast<int>((me == kSeatUS) ? rs.us_status : rs.ussr_status);
      const int st_opp = static_cast<int>((opp == kSeatUS) ? rs.us_status : rs.ussr_status);
      f[9 + st_me] = 1.0f;
      f[13 + st_opp] = 1.0f;

      const int raw_my_cnt = (me == kSeatUS) ? rs.us_countries : rs.ussr_countries;
      const int raw_opp_cnt = (me == kSeatUS) ? rs.ussr_countries : rs.us_countries;
      const int raw_my_bgs = (me == kSeatUS) ? rs.us_battlegrounds : rs.ussr_battlegrounds;
      const int raw_opp_bgs = (me == kSeatUS) ? rs.ussr_battlegrounds : rs.us_battlegrounds;
      const int my_cnt = (me == kSeatUS) ? rs.us_countries : rs.ussr_countries_scored;
      const int opp_cnt = (me == kSeatUS) ? rs.ussr_countries_scored : rs.us_countries;
      const int my_bgs = (me == kSeatUS) ? rs.us_battlegrounds : rs.ussr_battlegrounds_scored;
      const int opp_bgs = (me == kSeatUS) ? rs.ussr_battlegrounds_scored : rs.us_battlegrounds;
      f[17] = static_cast<float>(my_cnt) / 10.0f;
      f[18] = static_cast<float>(opp_cnt) / 10.0f;
      f[19] = static_cast<float>(my_bgs) / 6.0f;
      f[20] = static_cast<float>(opp_bgs) / 6.0f;
      f[21] = static_cast<float>((me == kSeatUS) ? rs.us_superpower_adjacent : rs.ussr_superpower_adjacent_scored) / 4.0f;
      f[22] = static_cast<float>((opp == kSeatUS) ? rs.us_superpower_adjacent : rs.ussr_superpower_adjacent_scored) / 4.0f;
      f[28] = rs.shuttle_diplomacy_applied ? 1.0f : 0.0f;
      f[29] = (my_bgs > opp_bgs && (reg_nonbg_me[at(r)] == 0 || my_cnt <= opp_cnt)) ? 1.0f : 0.0f;
      f[30] = (opp_bgs > my_bgs && (reg_nonbg_opp[at(r)] == 0 || opp_cnt <= my_cnt)) ? 1.0f : 0.0f;
      f[31] = static_cast<float>(raw_my_cnt) / 10.0f;
      f[32] = static_cast<float>(raw_opp_cnt) / 10.0f;
      f[33] = static_cast<float>(raw_my_bgs) / 6.0f;
      f[34] = static_cast<float>(raw_opp_bgs) / 6.0f;
      f[40] = (r == 0 && st_me == static_cast<int>(ts::RegionalStatus::CONTROL)) ? 1.0f : 0.0f;
      f[41] = (r == 0 && st_opp == static_cast<int>(ts::RegionalStatus::CONTROL)) ? 1.0f : 0.0f;
      const int bg_def_dom = std::max({0, 1 - my_bgs, opp_bgs + 1 - my_bgs});
      const int cnt_def_dom = std::max(0, opp_cnt + 1 - my_cnt) +
                              ((reg_nonbg_me[at(r)] == 0 && my_cnt > opp_cnt) ? 1 : 0);
      f[42] = std::clamp(static_cast<float>(cnt_def_dom - bg_def_dom) / 6.0f, -1.5f, 1.5f);
      f[43] = static_cast<float>(reg_nonbg_me[at(r)]) / 8.0f;
      f[44] = static_cast<float>(reg_nonbg_opp[at(r)]) / 8.0f;
      f[45] = (r == 1 && view.has_flag(ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE)) ? 1.0f : 0.0f;
      f[46] = (chernobyl_active && chernobyl_reg == r) ? 1.0f : 0.0f;
      f[47] = ((r == 1 || r == 2) && view.has_flag(ts::effect_bits::SHUTTLE_DIPLOMACY_ACTIVE)) ? 1.0f : 0.0f;
      f[48] = static_cast<float>(std::max(0, total_bgs_reg[at(r)] - my_bgs)) / 5.0f;
      f[49] = static_cast<float>(std::max(0, total_bgs_reg[at(r)] - opp_bgs)) / 5.0f;
      f[50] = static_cast<float>(total_bgs_reg[at(r)]) / 7.0f;
    } else {
      const float se_delta = static_cast<float>(score_se_asia_delta(ctrl.data(), me_p));
      f[7] = std::clamp(se_delta / 10.0f, -1.0f, 1.0f);
      f[8] = 0.0f;  // SE Asia does NOT score in Turn 10 Final Scoring!
      f[17] = static_cast<float>(se_asia_me_cnt) / 7.0f;
      f[18] = static_cast<float>(se_asia_opp_cnt) / 7.0f;
      f[19] = (ctrl[ts::countries::THAILAND] == me_p) ? 1.0f : 0.0f;
      f[20] = (ctrl[ts::countries::THAILAND] == opp_p) ? 1.0f : 0.0f;
    }
    f[23] = my_hand_flag[at(sc_idx)] ? 1.0f : 0.0f;
    f[24] = opp_known_flag[at(sc_idx)] ? 1.0f : 0.0f;
    f[25] = std::clamp(belief.opp_region_scoring_prob[at(r)], 0.0f, 1.0f);
    f[26] = (pub_sc == kPubZoneDiscard) ? 1.0f : 0.0f;
    f[27] = (pub_sc == kPubZoneUnseenPool && !my_hand_flag[at(sc_idx)]) ? 1.0f : 0.0f;
    f[35] = kPresVp[at(r)] / 10.0f;
    f[36] = kDomVp[at(r)] / 10.0f;
    f[37] = kCtrlVp[at(r)] / 10.0f;
    f[38] = expected_remaining_scorings(r, d.turn, pub_sc) / 3.0f;
    f[39] = (pub_sc == kPubZoneRemoved) ? 1.0f : ((pub_sc == kPubZoneUnavailable) ? 0.5f : 0.0f);
    // Layer 3: Deduplicated Planned Yield
    f[51] = std::clamp(reg_planned_vp_gain[at(r)] / 20.0f, 0.0f, 1.0f);
  }

  // --- 3. Player Tokens (type 2, 2 tokens: me then opp) ---
  for (int rel = 0; rel < kNumPlayers; ++rel) {
    const int seat = (rel == 0) ? me : opp;
    const ts::Player p = seat_to_ts_player(seat);
    float* t = append_token(out, kEntityNone, -1, kTokPlayer);
    float* f = t + kHeaderDim;
    f[0] = (rel == 0) ? 1.0f : 0.0f;
    f[1] = (seat == kSeatUS) ? 1.0f : -1.0f;
    f[2] = (static_cast<ts::Player>(d.phasing_player) == p) ? 1.0f : 0.0f;
    f[3] = (static_cast<int>(d.current_player) == seat) ? 1.0f : 0.0f;
    f[4] = static_cast<float>(d.hand_count[at(seat)]) / 10.0f;
    f[5] = static_cast<float>(d.unknown_hand_count[at(seat)]) / 10.0f;
    const int p_mil = (seat == kSeatUS) ? d.us_mil_ops : d.ussr_mil_ops;
    const int p_sp = (seat == kSeatUS) ? d.us_space_track : d.ussr_space_track;
    const int p_sp_used = static_cast<int>(view.get_space_turns_used(p));
    const int p_sp_max = ts::SpaceRace::has_animal_in_space(view, p) ? 2 : 1;
    f[6] = static_cast<float>(p_mil) / 5.0f;
    f[7] = static_cast<float>(std::max(0, req_mil_ops - p_mil)) / 5.0f;
    f[8] = static_cast<float>(p_sp) / 8.0f;
    f[9] = static_cast<float>(p_sp_used) / 2.0f;
    f[10] = static_cast<float>(std::max(0, p_sp_max - p_sp_used)) / 2.0f;
    f[11] = (d.china_card_holder == static_cast<int>(p)) ? 1.0f : 0.0f;
    f[12] = (d.china_card_holder == static_cast<int>(p) && d.china_card_playable) ? 1.0f : 0.0f;
    f[13] = static_cast<float>((rel == 0) ? rem_ars_me : rem_ars_opp) / 8.0f;

    using namespace ts::effect_bits;
    const bool is_us = (seat == kSeatUS);
    f[14] = view.has_flag(is_us ? PURGE_US_ACTIVE : PURGE_USSR_ACTIVE) ? 1.0f : 0.0f;
    f[15] = view.has_flag(is_us ? CONTAINMENT_ACTIVE : BREZHNEV_DOCTRINE_ACTIVE) ? 1.0f : 0.0f;
    f[16] = view.has_flag(is_us ? QUAGMIRE_ACTIVE : BEAR_TRAP_ACTIVE) ? 1.0f : 0.0f;
    f[17] = view.has_flag(is_us ? CMC_ACTIVE_USSR : CMC_ACTIVE_US) ? 1.0f : 0.0f;
    f[18] = (is_us && view.has_flag(NUCLEAR_SUBS_ACTIVE)) ? 1.0f : 0.0f;
    f[19] = (is_us && view.has_flag(NORAD_ACTIVE)) ? 1.0f : 0.0f;
    f[20] = (is_us && view.has_flag(FLOWER_POWER_ACTIVE) && !view.has_flag(EVIL_EMPIRE_PLAYED)) ? 1.0f : 0.0f;
    f[21] = (!is_us && view.has_flag(SHUTTLE_DIPLOMACY_ACTIVE)) ? 1.0f : 0.0f;
    f[22] = (!is_us && view.has_flag(CHERNOBYL_ACTIVE)) ? 1.0f : 0.0f;
    f[23] = (is_us && view.has_flag(WE_WILL_BURY_YOU_PENDING)) ? 1.0f : 0.0f;
    f[24] = view.has_flag(SALT_ACTIVE) ? 1.0f : 0.0f;
    f[25] = view.has_flag(NATO_ACTIVE) ? 1.0f : 0.0f;
    f[26] = (is_us && view.has_flag(ALDRICH_AMES_ACTIVE)) ? 1.0f : 0.0f;
    f[27] = view.has_flag(is_us ? DEATH_SQUADS_US : DEATH_SQUADS_USSR) ? 1.0f : 0.0f;

    f[28] = ts::can_pay_off_cuban_missile_crisis(view, p) ? 1.0f : 0.0f;
    f[29] = (!is_us && view.has_flag(VIETNAM_REVOLTS_ACTIVE)) ? 1.0f : 0.0f;
    f[30] = (is_us && view.has_flag(FORMOSAN_RESOLUTION_ACTIVE)) ? 1.0f : 0.0f;
    f[31] = (is_us && view.has_flag(US_JAPAN_PACT_ACTIVE)) ? 1.0f : 0.0f;
    f[32] = (!is_us && view.has_flag(U2_INCIDENT_ACTIVE)) ? 1.0f : 0.0f;
    f[33] = (!is_us && view.has_flag(YURI_AND_SAMANTHA_ACTIVE)) ? 1.0f : 0.0f;
    f[34] = (is_us && view.has_flag(NORTH_SEA_OIL_ACTIVE)) ? 1.0f : 0.0f;
    f[35] = view.has_flag(NORTH_SEA_OIL_PLAYED) ? 1.0f : 0.0f;
    f[36] = (!is_us && view.has_flag(THE_REFORMER_PLAYED)) ? 1.0f : 0.0f;
    f[37] = (!is_us && view.has_flag(IRAN_CONTRA_ACTIVE)) ? 1.0f : 0.0f;
    f[38] = (!is_us && view.has_flag(EVIL_EMPIRE_PLAYED)) ? 1.0f : 0.0f;
    f[39] = (is_us && view.has_flag(JOHN_PAUL_II_PLAYED)) ? 1.0f : 0.0f;
    f[40] = (is_us && view.has_flag(CAMP_DAVID_PLAYED)) ? 1.0f : 0.0f;
    f[41] = (is_us && view.has_flag(IRON_LADY_PLAYED)) ? 1.0f : 0.0f;
    f[42] = (is_us && view.has_flag(AWACS_PLAYED)) ? 1.0f : 0.0f;
    f[43] = (is_us && view.has_flag(MARSHALL_PLAN_PLAYED)) ? 1.0f : 0.0f;
    f[44] = (!is_us && view.has_flag(WARSAW_PACT_PLAYED)) ? 1.0f : 0.0f;
    f[45] = view.has_flag(NATO_CANCELED_FRANCE) ? 1.0f : 0.0f;
    f[46] = view.has_flag(NATO_CANCELED_WEST_GERMANY) ? 1.0f : 0.0f;
    f[47] = (!is_us && view.has_flag(IRANIAN_HOSTAGE_CRISIS_PLAY)) ? 1.0f : 0.0f;
    f[48] = (!is_us && view.has_flag(WILLY_BRANDT_PLAYED) && !view.has_flag(TEAR_DOWN_THIS_WALL_PLAYED)) ? 1.0f : 0.0f;
    f[49] = (is_us && view.has_flag(TEAR_DOWN_THIS_WALL_PLAYED)) ? 1.0f : 0.0f;
    f[50] = ts::SpaceRace::has_man_in_earth_orbit(view, p) ? 1.0f : 0.0f;
    f[51] = ts::SpaceRace::has_eagle_bear_landed(view, p) ? 1.0f : 0.0f;
    f[52] = ts::SpaceRace::has_space_station_ar8(view, p) ? 1.0f : 0.0f;
    f[53] = (d.forced_card_player == static_cast<int>(p) && d.forced_card_id != 0) ? 1.0f : 0.0f;
    const int lp_cid = static_cast<int>(d.last_play_meta[at(seat)][0]);
    f[54] = (lp_cid >= 1 && lp_cid <= kNumCards)
                ? static_cast<float>(ts::CardData::get_card(static_cast<std::uint8_t>(lp_cid)).ops) / 4.0f
                : 0.0f;
    f[55] = (lp_cid >= 1 && lp_cid <= kNumCards && d.last_play_meta[at(seat)][2] == d.turn) ? 1.0f : 0.0f;
    if (ts_tracker) {
      f[56] = std::clamp(static_cast<float>(ts_tracker->max_ops_cap_for(seat)) / 5.0f, 0.0f, 1.0f);
      f[57] = std::clamp(static_cast<float>(ts_tracker->held_over_count(seat)) / 5.0f, 0.0f, 1.0f);
      f[58] = std::clamp(static_cast<float>(ts_tracker->space_disposals_era(seat)) / 4.0f, 0.0f, 1.0f);
      f[59] = (ts_tracker->ar1_skipped_bg_coup(seat) != 0) ? 1.0f : 0.0f;
      f[60] = std::clamp(static_cast<float>(ts_tracker->voluntary_defcon2_drop(seat)) / 3.0f, 0.0f, 1.0f);
      f[61] = std::clamp(static_cast<float>(ts_tracker->declined_3op_signal(seat)) / 2.0f, 0.0f, 1.0f);
      f[62] = (ts_tracker->trap_no_2op_proven(seat) != 0) ? 1.0f : 0.0f;
      f[63] = std::clamp(static_cast<float>(ts_tracker->china_hoard_turns(seat)) / 5.0f, 0.0f, 1.0f);
    } else {
      f[56] = 1.0f;
    }

    if (rel == 0) {
      // Layer 2: Budget Summary
      f[64] = static_cast<float>(playable_ops_budget) / 20.0f;
      f[65] = static_cast<float>(unmitigated_suicide_count) / 3.0f;
      f[66] = static_cast<float>(mandatory_scoring_count) / 3.0f;
      // Layer 3: Deduplicated Planned Yield
      f[67] = std::clamp(global_planned_vp_me / 20.0f, -5.0f, 5.0f);
    }
  }

  // --- 4. Country Tokens (type 3, 84 tokens: c = 0..83) ---
  const int depth_idx = std::clamp<int>(d.ctx_stack_depth, 0, kCtxDepthMax - 1);
  const auto& bw = d.ctx_bitwords[at(depth_idx)];
  const std::uint64_t vis_lo = pack64(bw[4], bw[5]);
  const std::uint64_t vis_hi = pack64(bw[6], bw[7]);
  const std::uint64_t start_lo = pack64(bw[0], bw[1]);
  const std::uint64_t start_hi = pack64(bw[2], bw[3]);
  auto bit_set = [](std::uint64_t lo, std::uint64_t hi, int c) noexcept {
    return (c < 64) ? (((lo >> c) & 1ULL) != 0) : (((hi >> (c - 64)) & 1ULL) != 0);
  };

  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    float* t = append_token(out, kEntityCountryBase + c, kAnchorCountryBase + c, kTokCountry);
    t[kRelKeyCol] = static_cast<float>(8 + c);
    for (int n = 0; n < ci.num_neighbors && n < 6; ++n) {
      const int nb = static_cast<int>(ci.neighbors[at(n)]);
      if (nb < kNumCountries) t[kRelLinkCol + n] = static_cast<float>(8 + nb);
    }
    const int reg_id = static_cast<int>(ci.region);
    if (reg_id >= 0 && reg_id < kNumRegions) t[kRelLinkCol + 6] = static_cast<float>(1 + reg_id);
    t[kRelLinkCol + 7] = ci.in_southeast_asia ? 7.0f : 0.0f;

    float* f = t + kHeaderDim;
    const int my_inf = my_inf_arr[at(c)];
    const int opp_inf = opp_inf_arr[at(c)];
    const int stab = static_cast<int>(ci.stability);
    const bool my_c = (ctrl[at(c)] == me_p);
    const bool opp_c = (ctrl[at(c)] == opp_p);
    const int over_m = my_c ? std::max(0, (my_inf - opp_inf) - stab) : 0;
    const bool can_my_coup_now = has_coup_choice_mask ? (coup_choice_mask[at(c)] != 0) : has_bit(my_coup, c);

    // Layer 1: Independent Facts (uncapped influence/deficit + log1p anti-stacking)
    f[0] = static_cast<float>(my_inf) / 10.0f;
    f[1] = static_cast<float>(opp_inf) / 10.0f;
    f[2] = static_cast<float>(stab) / 5.0f;
    f[3] = ci.battleground ? 1.0f : 0.0f;
    f[4] = my_c ? 1.0f : 0.0f;
    f[5] = opp_c ? 1.0f : 0.0f;
    f[6] = static_cast<float>(over_m) / 5.0f;
    f[7] = static_cast<float>(deficit_me[at(c)]) / 5.0f;
    f[8] = static_cast<float>(deficit_opp[at(c)]) / 5.0f;
    f[9] = has_bit(my_place, c) ? 1.0f : 0.0f;
    f[10] = has_bit(opp_place, c) ? 1.0f : 0.0f;
    f[11] = can_my_coup_now ? 1.0f : 0.0f;
    f[12] = has_bit(opp_coup, c) ? 1.0f : 0.0f;
    f[13] = (can_my_coup_now && ts::Operations::coup_loses_game(view, me_p, static_cast<std::uint8_t>(c))) ? 1.0f : 0.0f;

    // Exact 6-outcome Coup math (SALT -1, Death Squads +/-1 in CA/SA, best available Ops)
    float coup_ev = 0.0f;
    float coup_win_p = 0.0f;
    float coup_flip_p = 0.0f;
    if (opp_inf > 0 && can_my_coup_now) {
      int best_ops = 0;
      if (me_deciding && ctx.pending_op_card != 0 &&
          (ctx.op_mode == ts::OpMode::COUP || ctx.decision_type == ts::DecisionType::SELECT_OP_MODE)) {
        best_ops = static_cast<int>(ts::Operations::budget_if_spent_in(view, me_p, static_cast<std::uint8_t>(c)));
      } else if (me_deciding && ctx.resolving_card != 0 && has_coup_choice_mask) {
        best_ops = (ctx.pending_ops_value > 0) ? static_cast<int>(ctx.pending_ops_value) : 3;
      } else {
        for (const auto& pc : hand_cards) {
          if (!pc.is_scoring) {
            best_ops = std::max(best_ops, static_cast<int>(ts::Operations::get_effective_ops_in(
                view, static_cast<std::uint8_t>(pc.cid), me_p, static_cast<std::uint8_t>(c))));
          }
        }
        if (best_ops == 0) best_ops = 3;
      }
      int coup_mod = 0;
      if (ci.region == ts::Region::CENTRAL_AMERICA || ci.region == ts::Region::SOUTH_AMERICA) {
        if (view.has_flag(ts::effect_bits::DEATH_SQUADS_US)) coup_mod += (me == kSeatUS) ? 1 : -1;
        if (view.has_flag(ts::effect_bits::DEATH_SQUADS_USSR)) coup_mod += (me == kSeatUSSR) ? 1 : -1;
      }
      if (view.has_flag(ts::effect_bits::SALT_ACTIVE)) coup_mod -= 1;
      int win_cnt = 0;
      int flip_cnt = 0;
      int swing_sum = 0;
      for (int roll = 1; roll <= 6; ++roll) {
        const int margin = roll + coup_mod + best_ops - 2 * stab;
        if (margin > 0) {
          win_cnt++;
          const int rem = std::min(opp_inf, margin);
          const int add = std::max(0, margin - rem);
          swing_sum += rem + add;
          const int n_my = my_inf + add;
          const int n_opp = opp_inf - rem;
          if (!my_c && n_my >= stab && (n_my - n_opp) >= stab) flip_cnt++;
        }
      }
      coup_win_p = static_cast<float>(win_cnt) / 6.0f;
      coup_flip_p = static_cast<float>(flip_cnt) / 6.0f;
      coup_ev = static_cast<float>(swing_sum) / 6.0f;
    }
    f[14] = std::clamp(coup_ev / 6.0f, 0.0f, 2.0f);

    const int my_rmod = my_nbrs[at(c)] + ((my_inf > opp_inf) ? 1 : 0) +
                        ((ci.superpower_adjacent == me_p) ? 1 : 0) -
                        ((me == kSeatUS && view.has_flag(ts::effect_bits::IRAN_CONTRA_ACTIVE)) ? 1 : 0);
    const int opp_rmod = opp_nbrs[at(c)] + ((opp_inf > my_inf) ? 1 : 0) +
                         ((ci.superpower_adjacent == opp_p) ? 1 : 0) -
                         ((opp == kSeatUS && view.has_flag(ts::effect_bits::IRAN_CONTRA_ACTIVE)) ? 1 : 0);
    f[15] = std::clamp(static_cast<float>(my_rmod - opp_rmod) / 5.0f, -1.0f, 1.0f);
    f[16] = (ci.superpower_adjacent == me_p) ? 1.0f : 0.0f;
    f[17] = (ci.superpower_adjacent == opp_p) ? 1.0f : 0.0f;
    f[18] = ci.in_western_europe ? 1.0f : 0.0f;
    f[19] = ci.in_eastern_europe ? 1.0f : 0.0f;
    f[20] = ci.in_southeast_asia ? 1.0f : 0.0f;
    f[21] = is_nonbg_dom_anchor[at(c)] ? 1.0f : 0.0f;
    if (reg_id >= 0 && reg_id < kNumRegions) f[22 + reg_id] = 1.0f;
    f[28] = static_cast<float>(ts::Operations::get_influence_cost(view, me_p, static_cast<std::uint8_t>(c))) / 2.0f;
    f[29] = bit_set(vis_lo, vis_hi, c) ? 1.0f : 0.0f;
    f[30] = ctx.has_start_influence_snapshot() ? (bit_set(start_lo, start_hi, c) ? 1.0f : 0.0f) : 0.0f;
    f[31] = std::clamp(raw_country_swing[at(c)] / 10.0f, 0.0f, 1.0f);
    f[32] = std::log1p(static_cast<float>(my_inf)) / 4.0f;
    f[33] = std::log1p(static_cast<float>(opp_inf)) / 4.0f;
    f[34] = static_cast<float>(ctx.node_count(static_cast<std::uint8_t>(c))) / 2.0f;
    f[35] = (me_deciding && ctx.decision_type == ts::DecisionType::POINT_NODE &&
             flat_mask[ts::flat_slots::NODE + c] != 0) ? 1.0f : 0.0f;
    f[36] = static_cast<float>(d.last_play_own_delta[at(opp)][at(c)]) / 4.0f;
    f[37] = static_cast<float>(d.last_play_other_delta[at(opp)][at(c)]) / 4.0f;
    f[38] = static_cast<float>(d.last_play_own_delta[at(me)][at(c)]) / 4.0f;
    f[39] = static_cast<float>(d.last_play_other_delta[at(me)][at(c)]) / 4.0f;
    f[40] = coup_win_p;
    f[41] = coup_flip_p;

    const bool can_my_real = ts::Operations::can_realign(view, me_p, static_cast<std::uint8_t>(c));
    float real_win_p = 0.0f;
    if (can_my_real && opp_inf > 0) {
      int r_wins = 0;
      const int diff = my_rmod - opp_rmod;
      for (int r1 = 1; r1 <= 6; ++r1) {
        for (int r2 = 1; r2 <= 6; ++r2) {
          if (r1 + diff > r2) r_wins++;
        }
      }
      real_win_p = static_cast<float>(r_wins) / 36.0f;
    }
    f[42] = real_win_p;
    f[43] = can_my_real ? 1.0f : 0.0f;
    f[44] = ts::Operations::can_realign(view, opp_p, static_cast<std::uint8_t>(c)) ? 1.0f : 0.0f;
    f[45] = (can_my_coup_now && ts::free_action::coup_earns_no_military_ops(
                ctx.pending_op_card, ctx.event_granted_ops, ctx.resolving_card)) ? 1.0f : 0.0f;
    const bool nato_canceled =
        (c == ts::countries::FRANCE && view.has_flag(ts::effect_bits::NATO_CANCELED_FRANCE)) ||
        (c == ts::countries::WEST_GERMANY && view.has_flag(ts::effect_bits::NATO_CANCELED_WEST_GERMANY));
    f[46] = (view.has_flag(ts::effect_bits::NATO_ACTIVE) && ci.region == ts::Region::EUROPE &&
             ctrl[at(c)] == ts::Player::US && !nato_canceled) ? 1.0f : 0.0f;
    f[47] = (c == ts::countries::JAPAN && view.has_flag(ts::effect_bits::US_JAPAN_PACT_ACTIVE)) ? 1.0f : 0.0f;
    f[48] = (ci.region == ts::Region::EUROPE && view.has_flag(ts::effect_bits::THE_REFORMER_PLAYED)) ? 1.0f : 0.0f;
    f[49] = (chernobyl_active && reg_id == chernobyl_reg) ? 1.0f : 0.0f;
    f[50] = ((d.defcon <= 4 && ci.region == ts::Region::EUROPE) ||
             (d.defcon <= 3 && ci.region == ts::Region::ASIA) ||
             (d.defcon <= 2 && ci.region == ts::Region::MIDDLE_EAST)) ? 1.0f : 0.0f;
    f[51] = (c == ts::countries::TAIWAN && view.has_flag(ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE)) ? 1.0f : 0.0f;
    f[52] = ((me == kSeatUS && (c == ts::countries::WEST_GERMANY || c == ts::countries::TURKEY)) ||
             (me == kSeatUSSR && c == ts::countries::CUBA)) ? 1.0f : 0.0f;
    f[53] = (my_inf > 0) ? static_cast<float>(bridge_nbrs_me[at(c)]) / 6.0f : 0.0f;
    f[54] = (my_inf > 0) ? static_cast<float>(bridge_bgs_me[at(c)]) / 4.0f : 0.0f;
    f[55] = (opp_inf > 0) ? static_cast<float>(bridge_nbrs_opp[at(c)]) / 6.0f : 0.0f;
    f[56] = (opp_inf > 0) ? static_cast<float>(bridge_bgs_opp[at(c)]) / 4.0f : 0.0f;

    // Layer 2: Explicit Budget Flag
    f[kCountryLayer2Col] = country_in_budget[at(c)] ? 1.0f : 0.0f;

    // Layer 3: Deduplicated Planned Yield (0 when not in budget)
    f[kCountryLayer3Col] = country_in_budget[at(c)] ? std::clamp(country_planned_vp[at(c)] / 10.0f, 0.0f, 1.0f) : 0.0f;
  }

  const std::uint8_t my_hl_revealed_to_opp = ts::SpaceRace::revealed_headline(view, opp_p);

  // Shared card-token emitter for both HandOrActiveCard (type 4) and MacroCard (type 5)
  auto emit_card = [&](int idx, int tok_type, int anchor_idx) {
    const int cid = idx + 1;
    const auto ucid = static_cast<std::uint8_t>(cid);
    const auto& ci = ts::CardData::get_card(ucid);
    const auto& meta = card_strategic_meta(cid);
    float* t = append_token(out, kEntityCardBase + idx, anchor_idx, tok_type);
    fill_card_rel_links(t, cid);
    float* f = t + kHeaderDim;

    const int eff_ops = ts::Operations::get_effective_ops(view, ucid, me_p);
    const int eff_ops_asia = ts::Operations::get_effective_ops_in(view, ucid, me_p, ts::countries::INDIA);
    const int eff_ops_se_asia = ts::Operations::get_effective_ops_in(view, ucid, me_p, ts::countries::THAILAND);
    const float rel_side = (ci.side == me_p) ? 1.0f : ((ci.side == opp_p) ? -1.0f : 0.0f);
    const ts::Player ev_actor = (ci.side == opp_p) ? opp_p : me_p;
    const bool can_trig = ts::CardHandlers::can_trigger_event(view, ucid, ev_actor);
    const bool can_ev = ts::CardHandlers::event_has_effect(view, ucid, ev_actor);
    const bool can_sp = ts::SpaceRace::can_attempt_space(view, me_p, ucid);
    const bool suic = is_defcon2_suicide(ucid, me_p, d.defcon);
    const bool trap_d = is_trap_discard_card(ucid, me_p, view);
    float raw_y = card_raw_yield[at(idx)];
    if (!my_hand_flag[at(idx)]) {
      raw_y = ci.is_scoring
                  ? static_cast<float>(score_card_delta(view, ctrl.data(), ucid, me_p, false))
                  : (0.7f * static_cast<float>(eff_ops) * (rel_side >= 0.0f ? 1.0f : -0.5f));
    }
    const int pub = d.card_public_zone[at(idx)];
    const bool in_peek = (me == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) ||
                         (pub == kPubZonePeekedPublic);
    const bool opp_hl_rev = (d.headline_public_card[at(opp)] == cid);
    const bool my_hl_pick = (d.headline_public_card[at(me)] == cid ||
                             (d.headline_secret_card[at(me)] > 0 && d.headline_secret_card[at(me)] == cid));
    const bool in_hl = (opp_hl_rev || my_hl_pick || d.headline_first_card == cid ||
                        d.headline_second_card == cid || pub == kPubZoneHeadlineCommitted);

    float active_grade = 0.0f;
    for (int k = 0; k <= depth_idx; ++k) {
      const auto& fr = view.ctx_stack[at(k)];
      if (fr.resolving_card == cid || fr.pending_op_card == cid) {
        active_grade = (k == depth_idx) ? 1.0f : 0.6f;
        if (k == depth_idx) break;
      }
    }
    if (active_grade == 0.0f && d.headline_stage == 1 && d.headline_second_card == cid) {
      active_grade = 0.3f;
    }
    if (active_grade == 0.0f && d.headline_stage == 0 && opp_hl_rev) {
      active_grade = 0.3f;
    }
    if (active_grade == 0.0f && d.current_phase == static_cast<int>(ts::Phase::HEADLINE) &&
        d.headline_stage == 0 && my_hl_pick) {
      active_grade = 1.0f;
    }

    const bool own_known =
        (cid == ts::card_ids::THE_CHINA_CARD && d.china_card_holder == static_cast<int>(me_p)) ||
        (me == kSeatUS && pub == kPubZoneHandUSKnown) ||
        (me == kSeatUSSR && pub == kPubZoneHandUSSRKnown) ||
        (my_hl_revealed_to_opp == cid) ||
        (pub == kPubZoneHeadlineCommitted && d.headline_public_card[at(me)] == cid);

    const WarMetrics wm = compute_war_metrics(view, ucid, ev_actor, ctrl.data());
    const float war_vp_me = (ev_actor == me_p) ? wm.expected_vp_actor : -wm.expected_vp_actor;
    const bool fp_active_us =
        (me == kSeatUS && ci.is_war_card &&
         view.has_flag(ts::effect_bits::FLOWER_POWER_ACTIVE) &&
         !view.has_flag(ts::effect_bits::EVIL_EMPIRE_PLAYED));

    // Layer 1: Independent Facts [0..46]
    f[0] = static_cast<float>(ci.ops) / 4.0f;
    f[1] = static_cast<float>(eff_ops) / 5.0f;
    f[2] = rel_side;
    f[3 + static_cast<int>(ci.era)] = 1.0f;
    f[6] = ci.is_scoring ? 1.0f : 0.0f;
    f[7] = ci.one_time ? 1.0f : 0.0f;
    f[8] = can_ev ? 1.0f : 0.0f;
    f[9] = can_sp ? 1.0f : 0.0f;
    f[10] = suic ? 1.0f : 0.0f;
    f[11] = trap_d ? 1.0f : 0.0f;
    f[12] = std::clamp(raw_y / 10.0f, -5.0f, 5.0f);
    f[13] = my_hand_flag[at(idx)] ? 1.0f : 0.0f;
    f[14] = opp_known_flag[at(idx)] ? 1.0f : 0.0f;
    f[15] = (pub == kPubZoneOngoing) ? 1.0f : 0.0f;
    f[16] = (pub == kPubZoneDiscard) ? 1.0f : 0.0f;
    f[17] = (pub == kPubZoneUnseenPool && !my_hand_flag[at(idx)] && !in_peek) ? 1.0f : 0.0f;
    f[18] = (in_peek || in_hl) ? 1.0f : 0.0f;
    f[19] = active_grade;
    f[20] = (ctx.pending_op_card == cid) ? 1.0f : 0.0f;
    f[21] = (d.forced_card_id == cid) ? 1.0f : 0.0f;
    f[22] = opp_known_flag[at(idx)] ? 1.0f : (my_hand_flag[at(idx)] ? 0.0f : std::clamp(belief.opp_hold_prob[at(idx)], 0.0f, 1.0f));
    f[23] = (cid == ts::card_ids::THE_CHINA_CARD) ? 1.0f : 0.0f;
    f[24] = meta.defcon_dropper ? 1.0f : 0.0f;
    f[25] = meta.defcon_improver ? 1.0f : 0.0f;
    f[26] = meta.hand_disruptor ? 1.0f : 0.0f;
    f[27] = meta.free_coup_or_war ? 1.0f : 0.0f;
    f[28] = meta.ops_or_trap_modifier ? 1.0f : 0.0f;
    f[29] = (ts_tracker && ts_tracker->is_card_excluded_for(opp, idx)) ? 1.0f : 0.0f;
    f[30] = own_known ? 1.0f : 0.0f;
    f[31] = in_hl ? 1.0f : 0.0f;
    f[32] = static_cast<float>(eff_ops_asia) / 5.0f;
    f[33] = static_cast<float>(eff_ops_se_asia) / 5.0f;
    f[34] = can_trig ? 1.0f : 0.0f;
    f[35] = (me_deciding && ctx.decision_type == ts::DecisionType::SELECT_CARD &&
             flat_mask[ts::flat_slots::CARD + idx] != 0) ? 1.0f : 0.0f;
    f[36] = (pub == kPubZoneRemoved) ? 1.0f : 0.0f;
    f[37] = (pub == kPubZoneUnavailable) ? 1.0f : 0.0f;
    f[38] = ci.is_war_card ? 1.0f : 0.0f;
    f[39] = wm.win_prob;
    f[40] = std::clamp(war_vp_me / 5.0f, -1.0f, 1.0f);
    f[41] = fp_active_us ? 1.0f : 0.0f;
    f[42] = (my_hand_flag[at(idx)] && cid != ts::card_ids::THE_CHINA_CARD &&
             !(d.forced_card_player == static_cast<int>(me_p) && d.forced_card_id == cid)) ? 1.0f : 0.0f;
    f[43] = (!ci.is_scoring && cid != ts::card_ids::THE_CHINA_CARD && eff_ops >= 3) ? 1.0f : 0.0f;
    f[44] = (d.forced_card_player == static_cast<int>(me_p) && d.forced_card_id == cid) ? 1.0f : 0.0f;
    f[45] = (cid == ts::card_ids::UN_INTERVENTION &&
             (view.has_flag(ts::effect_bits::WE_WILL_BURY_YOU_PENDING) ||
              view.has_flag(ts::effect_bits::U2_INCIDENT_ACTIVE))) ? 1.0f : 0.0f;
    f[46] = ci.is_scoring
                ? std::clamp(static_cast<float>(score_card_delta(view, ctrl.data(), ucid, me_p, false)) / 20.0f, -5.0f, 5.0f)
                : 0.0f;

    // Layer 2: Explicit Budget & Disposal Flags [47..50]
    f[kCardLayer2Base + 0] = card_in_budget[at(idx)] ? 1.0f : 0.0f;
    f[kCardLayer2Base + 1] = card_in_space[at(idx)] ? 1.0f : 0.0f;
    f[kCardLayer2Base + 2] = card_must_play[at(idx)] ? 1.0f : 0.0f;
    f[kCardLayer2Base + 3] = card_unmitigated_suicide[at(idx)] ? 1.0f : 0.0f;

    // Layer 3: Deduplicated Planned Yield (0 when not in budget) [51]
    f[kCardLayer3Col] = card_in_budget[at(idx)] ? std::clamp(card_planned_yield[at(idx)] / 10.0f, -5.0f, 5.0f) : 0.0f;
  };

  // --- 5. Hand & Active Card Tokens (type 4, anchored 84 + idx, unique per card) ---
  std::array<bool, kNumCards> emitted_hand_active{};
  int tokens_emitted = 1 + kNumRegionTokens + kNumPlayers + kNumCountries;  // 94
  for (int idx = 0; idx < kNumCards && tokens_emitted < kMaxTokens; ++idx) {
    const int cid = idx + 1;
    const int pub = d.card_public_zone[at(idx)];
    const bool in_peek = (me == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) ||
                         (pub == kPubZonePeekedPublic);
    const bool my_hl = (d.headline_secret_card[at(me)] > 0 && d.headline_secret_card[at(me)] == cid);
    const bool is_active = (ctx.resolving_card == cid || ctx.pending_op_card == cid ||
                            d.forced_card_id == cid || d.headline_public_card[0] == cid ||
                            d.headline_public_card[1] == cid || my_hl ||
                            d.headline_first_card == cid || d.headline_second_card == cid ||
                            pub == kPubZoneHeadlineCommitted);
    if (my_hand_flag[at(idx)] || opp_known_flag[at(idx)] || in_peek || is_active) {
      emitted_hand_active[at(idx)] = true;
      emit_card(idx, kTokHandOrActiveCard, kAnchorCardBase + idx);
      tokens_emitted++;
    }
  }

  // --- 6. Macro Context Card Tokens (type 5, unanchored, filling remaining budget up to kMaxTokens) ---
  int macro_budget = kMaxTokens - tokens_emitted;
  auto emit_macro_pass = [&](int pass_kind) {
    for (int idx = 0; idx < kNumCards && macro_budget > 0; ++idx) {
      if (emitted_hand_active[at(idx)]) continue;
      const int cid = idx + 1;
      const int pub = d.card_public_zone[at(idx)];
      bool match = false;
      if (pass_kind == 0) {
        match = (pub == kPubZoneOngoing);
      } else if (pass_kind == 1) {
        match = ts::CardData::is_scoring_card(static_cast<std::uint8_t>(cid)) &&
                (pub == kPubZoneUnseenPool || pub == kPubZoneDiscard);
      } else {
        match = !ts::CardData::is_scoring_card(static_cast<std::uint8_t>(cid)) &&
                is_tier1_macro_threat(cid) &&
                (pub == kPubZoneUnseenPool || pub == kPubZoneDiscard);
      }
      if (!match) continue;
      emitted_hand_active[at(idx)] = true;
      emit_card(idx, kTokMacroCard, -1);
      macro_budget--;
      tokens_emitted++;
    }
  };
  emit_macro_pass(0);
  emit_macro_pass(1);
  emit_macro_pass(2);
}

std::string TwilightStruggleEncoder::layout_json() {
  return std::string("{") +
         "\"token_dim\":" + std::to_string(kTokenDim) +
         ",\"header\":" + std::to_string(kHeaderDim) +
         ",\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\"]" +
         ",\"domain_offset\":" + std::to_string(kHeaderDim) +
         ",\"domain_dim\":" + std::to_string(kDomainDim) +
         ",\"num_token_types\":" + std::to_string(kNumTokenTypes) +
         ",\"token_types\":[\"global\",\"region\",\"player\",\"country\",\"hand_or_active_card\",\"macro_card\"]" +
         ",\"num_entity_ids\":" + std::to_string(kNumEntityIds) +
         ",\"entities\":[{\"name\":\"country\",\"offset\":1,\"count\":84}," +
         "{\"name\":\"card\",\"offset\":85,\"count\":110}," +
         "{\"name\":\"region\",\"offset\":195,\"count\":7}]" +
         ",\"num_anchor_ids\":" + std::to_string(kNumAnchorIds) +
         ",\"anchors\":[{\"name\":\"country\",\"offset\":1,\"count\":84,\"action_base\":116}," +
         "{\"name\":\"card\",\"offset\":85,\"count\":110,\"action_base\":0}," +
         "{\"name\":\"region\",\"offset\":195,\"count\":6,\"action_base\":214}]" +
         ",\"relation_key_column\":" + std::to_string(kRelKeyCol) +
         ",\"relation_link_column\":" + std::to_string(kRelLinkCol) +
         ",\"relation_link_count\":" + std::to_string(kRelLinkCount) +
         ",\"relation_max_id\":" + std::to_string(kRelMaxId) +
         ",\"graph_sparse_mask\":false" +
         ",\"max_tokens\":" + std::to_string(kMaxTokens) +
         ",\"value_pool\":\"type_pool\"" +
         ",\"three_layer_separation\":{" +
         "\"country\":{\"layer1_facts\":[0,57],\"layer2_budget_flag\":57,\"layer3_planned_vp\":58}," +
         "\"card\":{\"layer1_facts\":[0,47],\"layer2_budget_flags\":[47,51],\"layer3_planned_vp\":51}," +
         "\"region\":{\"layer1_facts\":[0,51],\"layer3_planned_vp\":51}," +
         "\"player\":{\"layer1_facts\":[0,64],\"layer2_budget_summary\":[64,67],\"layer3_planned_vp\":67}," +
         "\"global\":{\"layer1_facts\":[0,82],\"layer3_planned_vp\":82}}" +
         "}";
}

}  // namespace board_ai::twilightstruggle
