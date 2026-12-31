#include "twilightstruggle_belief.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>

#include "../../engine/core/belief_sequence.h"
#include "ts_core/ts/card_handlers.hpp"
#include "ts_core/ts/war_events.hpp"

namespace board_ai::twilightstruggle {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

constexpr std::array<int, kNumRegionTokens> kRegionScoringCards = {
    ts::card_ids::EUROPE_SCORING,           // 0: Europe (#2)
    ts::card_ids::ASIA_SCORING,             // 1: Asia (#1)
    ts::card_ids::MIDDLE_EAST_SCORING,      // 2: Middle East (#3)
    ts::card_ids::AFRICA_SCORING,           // 3: Africa (#79)
    ts::card_ids::CENTRAL_AMERICA_SCORING,  // 4: Central America (#37)
    ts::card_ids::SOUTH_AMERICA_SCORING,    // 5: South America (#81)
    ts::card_ids::SE_ASIA_SCORING           // 6: Southeast Asia (#38)
};

struct UnseenPool {
  std::array<int, kNumCards> mask{};
  std::vector<int> unseen_cards;
  int count = 0;
};

// Strictly reads ONLY viz=1 slots for `persp`:
//   - card_public_zone[idx] == kPubZoneUnseenPool
//   - hand_secret[persp][idx] != 1
//   - !(persp == kSeatUS && tehran_peek_secret[kSeatUS][idx] == 1)
// Never checks hand_secret[1 - persp] or deck_secret!
UnseenPool collect_unseen_pool(const TwilightStruggleData& d, int persp) {
  UnseenPool out{};
  out.unseen_cards.reserve(kNumCards);
  if (persp < 0 || persp >= kNumPlayers) return out;
  for (int idx = 0; idx < kNumCards; ++idx) {
    if (d.card_public_zone[at(idx)] != kPubZoneUnseenPool) continue;
    if (d.hand_secret[at(persp)][at(idx)] == 1) continue;
    if (persp == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) continue;
    out.mask[at(idx)] = 1;
    out.unseen_cards.push_back(idx);
    out.count++;
  }
  return out;
}

inline std::uint64_t public_effects_bits(const TwilightStruggleData& d) noexcept {
  return static_cast<std::uint64_t>(static_cast<std::uint32_t>(d.persistent_effects_lo)) |
         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(d.persistent_effects_hi)) << 32);
}

// Reconstructs a public-only GameState board view from viz=1 public fields of `d`,
// guaranteeing zero reliance on `d.core.card_locations` or any hidden slot.
ts::GameState build_public_board_view(const TwilightStruggleData& d) noexcept {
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
  c.persistent_effects = public_effects_bits(d);
  for (int i = 0; i < kNumCountries; ++i) {
    c.countries[at(i)].us_influence = static_cast<std::uint8_t>(std::max<int>(0, d.countries_us[at(i)]));
    c.countries[at(i)].ussr_influence = static_cast<std::uint8_t>(std::max<int>(0, d.countries_ussr[at(i)]));
  }
  return c;
}

bool public_ctx_has_resolving(const TwilightStruggleData& d, int cid) noexcept {
  const int max_d = std::clamp<int>(d.ctx_stack_depth, 0, kCtxDepthMax - 1);
  for (int k = 0; k <= max_d; ++k) {
    if (d.ctx_scalars[at(k)][8] == cid) return true;
  }
  return false;
}

bool public_ctx_has_pending_or_resolving(const TwilightStruggleData& d, int cid) noexcept {
  const int max_d = std::clamp<int>(d.ctx_stack_depth, 0, kCtxDepthMax - 1);
  for (int k = 0; k <= max_d; ++k) {
    if (d.ctx_scalars[at(k)][8] == cid || d.ctx_scalars[at(k)][3] == cid) return true;
  }
  return false;
}

bool is_defcon2_suicide_hazard_for(int cid, int holder_seat) noexcept {
  if (holder_seat == kSeatUSSR && cid == ts::card_ids::CIA_CREATED) return true;
  if (holder_seat == kSeatUS && cid == ts::card_ids::LONE_GUNMAN) return true;
  if (cid == ts::card_ids::DUCK_AND_COVER || cid == ts::card_ids::WE_WILL_BURY_YOU ||
      cid == ts::card_ids::SOVIETS_SHOOT_DOWN_KAL_007 || cid == ts::card_ids::OLYMPIC_GAMES ||
      cid == ts::card_ids::FIVE_YEAR_PLAN || cid == ts::card_ids::GRAIN_SALES_TO_SOVIETS) {
    return true;
  }
  return false;
}

int evaluate_se_asia_us_minus_ussr(const ts::GameState& pub_board) noexcept {
  int net = 0;
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    if (!ci.in_southeast_asia) continue;
    const ts::Player ctrl = ts::Scoring::get_country_control(pub_board, static_cast<std::uint8_t>(c));
    const int pts = ci.battleground ? 2 : 1;
    if (ctrl == ts::Player::US) net += pts;
    else if (ctrl == ts::Player::USSR) net -= pts;
  }
  return net;
}

float region_net_vp_for_seat(const ts::GameState& pub_board, int reg_tok, int seat) noexcept {
  int us_minus_ussr = 0;
  if (reg_tok >= 0 && reg_tok < kNumRegions) {
    const auto sum = ts::Scoring::evaluate_region(pub_board, static_cast<ts::Region>(reg_tok), false);
    us_minus_ussr = static_cast<int>(sum.net_delta);
  } else if (reg_tok == 6) {
    us_minus_ussr = evaluate_se_asia_us_minus_ussr(pub_board);
  }
  return static_cast<float>(seat == kSeatUS ? us_minus_ussr : -us_minus_ussr);
}

int any_int_or(const board_ai::AnyMap& m, const char* key, int fallback) {
  const auto it = m.find(key);
  if (it == m.end()) return fallback;
  if (const auto* p = std::any_cast<int>(&it->second)) return *p;
  return fallback;
}

int count_public_zone(const TwilightStruggleData& d, PublicCardZone z) noexcept {
  int cnt = 0;
  for (int idx = 0; idx < kNumCards; ++idx) {
    if (d.card_public_zone[at(idx)] == z) cnt++;
  }
  return cnt;
}

int action_rounds_this_turn_pub(const ts::GameState& pub_board, int seat) noexcept {
  if (pub_board.turn <= 3) return 6;
  const ts::Player p = seat_to_ts_player(seat);
  const bool ar8 = (seat == kSeatUS)
                       ? (pub_board.has_flag(ts::effect_bits::NORTH_SEA_OIL_ACTIVE) ||
                          ts::SpaceRace::has_space_station_ar8(pub_board, ts::Player::US))
                       : ts::SpaceRace::has_space_station_ar8(pub_board, p);
  return ar8 ? 8 : 7;
}

int remaining_ars_for_seat(const TwilightStruggleData& d, const ts::GameState& pub_board, int seat) noexcept {
  const int max_ar = action_rounds_this_turn_pub(pub_board, seat);
  const auto ph = static_cast<ts::Phase>(d.current_phase);
  if (ph == ts::Phase::SETUP || ph == ts::Phase::HEADLINE) return max_ar;
  if (ph != ts::Phase::ACTION_ROUND) return 0;
  const int ar = static_cast<int>(d.action_round);
  if (ar > max_ar) return 0;
  // USSR acts first each AR; if phasing_player is already US, USSR finished this AR.
  if (seat == kSeatUSSR && d.phasing_player == static_cast<std::int8_t>(ts::Player::US)) {
    return std::max(0, max_ar - ar);
  }
  return std::max(0, max_ar - ar + 1);
}

int compute_printed_ops_cap_for_eff(const ts::GameState& pub_board, int seat, int max_eff_allowed) noexcept {
  const ts::Player sp = seat_to_ts_player(seat);
  int printed_cap = 0;
  for (int cid = 1; cid <= kNumCards; ++cid) {
    const auto ucid = static_cast<std::uint8_t>(cid);
    if (cid == ts::card_ids::THE_CHINA_CARD || ts::CardData::is_scoring_card(ucid)) continue;
    if (ts::Operations::get_effective_ops(pub_board, ucid, sp, ts::Region::NONE_REGION) <= max_eff_allowed) {
      printed_cap = std::max<int>(printed_cap, ts::CardData::get_card(ucid).ops);
    }
  }
  return printed_cap;
}

bool has_legal_bg_coup(const ts::GameState& pub_board, int seat) noexcept {
  const ts::Player sp = seat_to_ts_player(seat);
  for (int c = 0; c < kNumCountries; ++c) {
    const auto uc = static_cast<std::uint8_t>(c);
    if (!ts::MapData::get_country(uc).battleground) continue;
    if (ts::Operations::can_coup(pub_board, sp, uc)) return true;
  }
  return false;
}

float war_win_prob_for_target(const ts::GameState& pub_board, std::uint8_t cid, ts::Player actor,
                              std::uint8_t target) noexcept {
  const ts::Player opp = ts::get_opponent(actor);
  const int threshold = (cid == ts::card_ids::BRUSH_WAR) ? 3 : 4;
  int mod = 0;
  if (cid == ts::card_ids::ARAB_ISRAELI_WAR && ts::Scoring::is_controlled_by(pub_board, target, opp)) {
    mod--;
  }
  const auto& c_info = ts::MapData::get_country(target);
  for (std::uint8_t i = 0; i < c_info.num_neighbors; ++i) {
    if (ts::Scoring::is_controlled_by(pub_board, c_info.neighbors[i], opp)) mod--;
  }
  if (ts::MapData::is_adjacent_to_superpower(target, opp)) mod--;
  const int need_roll = threshold - mod;
  if (need_roll <= 1) return 1.0f;
  if (need_roll > 6) return 0.0f;
  return static_cast<float>(7 - need_roll) / 6.0f;
}

bool is_country_bg_pub(int c, std::uint64_t eff_bits) noexcept {
  return ts::MapData::get_country(static_cast<std::uint8_t>(c)).battleground ||
         (c == ts::countries::TAIWAN &&
          (eff_bits & ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE) != 0);
}

int compute_dominated_region_mask(const ts::GameState& pub_board, int seat) noexcept {
  int mask = 0;
  for (int r = 0; r < kNumRegions; ++r) {
    const auto sum = ts::Scoring::evaluate_region(pub_board, static_cast<ts::Region>(r), false);
    const auto st = (seat == kSeatUS) ? sum.us_status : sum.ussr_status;
    const int net = (seat == kSeatUS) ? static_cast<int>(sum.net_delta) : -static_cast<int>(sum.net_delta);
    if (st == ts::RegionalStatus::DOMINATION || st == ts::RegionalStatus::CONTROL || net >= 4) {
      mask |= (1 << r);
    }
  }
  const int se_net = evaluate_se_asia_us_minus_ussr(pub_board);
  const int se_s = (seat == kSeatUS) ? se_net : -se_net;
  if (se_s >= 4) mask |= (1 << 6);
  return mask;
}

int compute_space_exhausted_mask(const ts::GameState& pub_board, std::uint64_t eff_bits) noexcept {
  int mask = 0;
  for (int seat = 0; seat < kNumPlayers; ++seat) {
    const ts::Player sp = seat_to_ts_player(seat);
    const std::uint64_t sp1 =
        (seat == kSeatUS) ? ts::effect_bits::SPACE_US_ATTEMPT_1 : ts::effect_bits::SPACE_USSR_ATTEMPT_1;
    const std::uint64_t sp2 =
        (seat == kSeatUS) ? ts::effect_bits::SPACE_US_ATTEMPT_2 : ts::effect_bits::SPACE_USSR_ATTEMPT_2;
    const int used = ((eff_bits & sp1) ? 1 : 0) + ((eff_bits & sp2) ? 1 : 0);
    const int cap = ts::SpaceRace::has_animal_in_space(pub_board, sp) ? 2 : 1;
    if (used > 0 && used >= cap) mask |= (1 << seat);
  }
  return mask;
}

int compute_dom_unscored_seats(const TwilightStruggleData& d, const ts::GameState& pub_board,
                               int skip_seat, int skip_cid) noexcept {
  int seats = 0;
  for (int seat = 0; seat < kNumPlayers; ++seat) {
    const int dmask = compute_dominated_region_mask(pub_board, seat);
    for (int r = 0; r < kNumRegionTokens; ++r) {
      if ((dmask & (1 << r)) == 0) continue;
      const int sc_cid = kRegionScoringCards[at(r)];
      if (seat == skip_seat && sc_cid == skip_cid) continue;
      const auto pz = static_cast<PublicCardZone>(d.card_public_zone[at(sc_cid - 1)]);
      if (pz != kPubZoneDiscard && pz != kPubZoneUnavailable && pz != kPubZoneRemoved) {
        seats |= (1 << seat);
        break;
      }
    }
  }
  return seats;
}

float compute_live_war_win_prob(const ts::GameState& pub_board, std::uint8_t cid, ts::Player actor) noexcept {
  if (!ts::CardData::is_war_card(cid)) return 0.0f;
  if (!ts::CardHandlers::can_trigger_event(pub_board, cid, actor)) return 0.0f;
  std::uint8_t fixed = 255;
  if (ts::war_helpers::has_fixed_target(cid, fixed)) {
    return war_win_prob_for_target(pub_board, cid, actor, fixed);
  }
  float best = 0.0f;
  for (std::uint8_t c = 0; c < kNumCountries; ++c) {
    if (ts::war_helpers::is_valid_war_target(pub_board, cid, actor, c)) {
      best = std::max(best, war_win_prob_for_target(pub_board, cid, actor, c));
    }
  }
  return best;
}

}  // namespace

std::vector<board_ai::PublicEvent> extract_events_twilightstruggle(
    const board_ai::IGameState& before, board_ai::ActionId /*action*/,
    const board_ai::IGameState& after, int /*perspective*/) {
  const auto& b = static_cast<const TwilightStruggleState&>(before).data;
  const auto& a = static_cast<const TwilightStruggleState&>(after).data;
  const ts::GameState pub_b = build_public_board_view(b);
  const ts::GameState pub_a = build_public_board_view(a);
  const std::uint64_t eff_b = public_effects_bits(b);
  const std::uint64_t eff_a = public_effects_bits(a);
  const int space_exh_a = compute_space_exhausted_mask(pub_a, eff_a);
  const int dom_unscored_a = compute_dom_unscored_seats(a, pub_a, -1, 0);
  const int b_top = std::clamp<int>(b.ctx_stack_depth, 0, kCtxDepthMax - 1);
  std::vector<board_ai::PublicEvent> out;

  // 1. Mid-turn unknown hand draws (never triggered by SALT, Missile Envy, or Grain Sales known moves).
  if (a.turn == b.turn) {
    for (int s = 0; s < kNumPlayers; ++s) {
      if (a.unknown_hand_count[at(s)] > b.unknown_hand_count[at(s)]) {
        out.push_back({"hand_draw",
                       {{"seat", s}, {"turn", static_cast<int>(a.turn)}, {"ar", static_cast<int>(a.action_round)}}});
      }
    }
    if (a.draw_deck_count > b.draw_deck_count) {
      out.push_back({"deck_reshuffle",
                     {{"turn", static_cast<int>(a.turn)},
                      {"ar", static_cast<int>(a.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
    }
  }

  // 2. Headline reveal (including Box 4 Man in Earth Orbit early reveal at headline_stage == 0).
  const bool was_hl = (b.current_phase == static_cast<std::int8_t>(ts::Phase::HEADLINE));
  const bool now_hl = (a.current_phase == static_cast<std::int8_t>(ts::Phase::HEADLINE));
  int hl_us_card = 0;
  int hl_ussr_card = 0;
  if (b.headline_stage == 0 && (a.headline_stage >= 1 || (was_hl && !now_hl))) {
    hl_us_card = static_cast<int>(a.headline_public_card[kSeatUS]);
    if (hl_us_card <= 0) {
      if (a.headline_first_owner == static_cast<std::int8_t>(ts::Player::US)) {
        hl_us_card = static_cast<int>(a.headline_first_card);
      } else if (a.headline_second_owner == static_cast<std::int8_t>(ts::Player::US)) {
        hl_us_card = static_cast<int>(a.headline_second_card);
      }
    }
    hl_ussr_card = static_cast<int>(a.headline_public_card[kSeatUSSR]);
    if (hl_ussr_card <= 0) {
      if (a.headline_first_owner == static_cast<std::int8_t>(ts::Player::USSR)) {
        hl_ussr_card = static_cast<int>(a.headline_first_card);
      } else if (a.headline_second_owner == static_cast<std::int8_t>(ts::Player::USSR)) {
        hl_ussr_card = static_cast<int>(a.headline_second_card);
      }
    }
  } else if (a.headline_stage == 0) {
    if (b.headline_public_card[kSeatUS] == 0 && a.headline_public_card[kSeatUS] > 0) {
      hl_us_card = static_cast<int>(a.headline_public_card[kSeatUS]);
    }
    if (b.headline_public_card[kSeatUSSR] == 0 && a.headline_public_card[kSeatUSSR] > 0) {
      hl_ussr_card = static_cast<int>(a.headline_public_card[kSeatUSSR]);
    }
  }
  if (hl_us_card > 0 || hl_ussr_card > 0) {
    out.push_back({"headline_reveal",
                   {{"turn", static_cast<int>(b.turn)},
                    {"us_card", hl_us_card},
                    {"ussr_card", hl_ussr_card},
                    {"defcon", static_cast<int>(a.defcon)},
                    {"space_exh_mask", space_exh_a},
                    {"dom_unscored_seats", dom_unscored_a}}});
  }

  // 3. Completed public card plays (last_play_meta transition) & AR1 / DEFCON-2 tells.
  std::array<int, kNumPlayers> played_in_last_step{{0, 0}};
  std::array<int, kNumPlayers> reported_play_cid{{0, 0}};
  for (int s = 0; s < kNumPlayers; ++s) {
    if (a.last_play_meta[at(s)] != b.last_play_meta[at(s)] && a.last_play_meta[at(s)][0] > 0) {
      const int cid = static_cast<int>(a.last_play_meta[at(s)][0]);
      const int use = static_cast<int>(a.last_play_meta[at(s)][1]);
      const int play_turn = static_cast<int>(a.last_play_meta[at(s)][2]);
      if (cid != ts::card_ids::THE_CHINA_CARD) played_in_last_step[at(s)] = 1;
      reported_play_cid[at(s)] = cid;

      int dom_elsewhere_mask = 0;
      if (b.current_phase == static_cast<std::int8_t>(ts::Phase::ACTION_ROUND)) {
        const int dom_s = compute_dominated_region_mask(pub_b, s);
        for (int r = 0; r < kNumRegionTokens; ++r) {
          if ((dom_s & (1 << r)) != 0 && cid != kRegionScoringCards[at(r)]) {
            dom_elsewhere_mask |= (1 << r);
          }
        }
      }
      int non_bg_target = 0;
      for (int c = 0; c < kNumCountries; ++c) {
        if (a.last_play_own_delta[at(s)][at(c)] > 0 && !is_country_bg_pub(c, eff_b)) {
          non_bg_target = 1;
          break;
        }
      }
      int china_choke = 0;
      if (cid == ts::card_ids::THE_CHINA_CARD &&
          b.current_phase == static_cast<std::int8_t>(ts::Phase::ACTION_ROUND) &&
          b.action_round >= 1 && b.action_round <= 5) {
        std::array<int, kNumRegions> c_reg_dlt{};
        int c_tot_dlt = 0;
        for (int c = 0; c < kNumCountries; ++c) {
          const int dlt = std::abs(static_cast<int>(a.last_play_own_delta[at(s)][at(c)])) +
                          std::abs(static_cast<int>(a.last_play_other_delta[at(s)][at(c)]));
          if (dlt > 0) {
            c_tot_dlt += dlt;
            const int r = static_cast<int>(ts::MapData::get_country(static_cast<std::uint8_t>(c)).region);
            if (r >= 0 && r < kNumRegions) c_reg_dlt[at(r)] += dlt;
          }
        }
        int china_reg = -1;
        if (c_tot_dlt > 0) {
          china_reg = 0;
          for (int r = 1; r < kNumRegions; ++r) {
            if (c_reg_dlt[at(r)] > c_reg_dlt[at(china_reg)]) china_reg = r;
          }
        } else if (b.ctx_scalars[at(b_top)][1] == static_cast<int>(ts::DecisionType::ROLL_DIE)) {
          const int rt = b.ctx_scalars[at(b_top)][13];
          if (rt >= 0 && rt < kNumCountries) {
            china_reg = static_cast<int>(ts::MapData::get_country(static_cast<std::uint8_t>(rt)).region);
          }
        }
        if (china_reg >= 0 && china_reg != static_cast<int>(ts::Region::ASIA)) {
          china_choke = 1;
        }
      }
      const int dom_unscored_play = compute_dom_unscored_seats(b, pub_b, s, cid);

      out.push_back({"card_play",
                     {{"actor", s},
                      {"card_id", cid},
                      {"use", use},
                      {"turn", play_turn},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)},
                      {"vp_delta", static_cast<int>(a.victory_points) - static_cast<int>(b.victory_points)},
                      {"dom_elsewhere_mask", dom_elsewhere_mask},
                      {"non_bg_target", non_bg_target},
                      {"china_choke", china_choke},
                      {"space_exh_mask", space_exh_a},
                      {"dom_unscored_seats", dom_unscored_play}}});
      if (b.current_phase == static_cast<std::int8_t>(ts::Phase::ACTION_ROUND) &&
          b.action_round == 1 && b.defcon > 2 && b.turn == a.turn &&
          static_cast<ts::PlayUse>(use) != ts::PlayUse::COUP &&
          static_cast<ts::PlayUse>(use) != ts::PlayUse::NONE &&
          !card_strategic_meta(cid).free_coup_or_war &&
          has_legal_bg_coup(pub_b, s)) {
        out.push_back({"ar1_skipped_bg_coup",
                       {{"seat", s},
                        {"card_id", cid},
                        {"turn", static_cast<int>(b.turn)},
                        {"ar", 1},
                        {"defcon", static_cast<int>(a.defcon)},
                        {"space_exh_mask", space_exh_a},
                        {"dom_unscored_seats", dom_unscored_a}}});
      }
    }
  }
  if (a.turn == b.turn &&
      b.current_phase == static_cast<std::int8_t>(ts::Phase::ACTION_ROUND) &&
      b.defcon > 2 && a.defcon == 2) {
    const int phasing_s = ts_player_to_seat(static_cast<ts::Player>(b.phasing_player));
    if (phasing_s >= 0) {
      out.push_back({"defcon2_drop",
                     {{"seat", phasing_s},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", 2},
                      {"space_exh_mask", space_exh_a},
                      {"dom_unscored_seats", dom_unscored_a}}});
    }
  }

  // 4. Card zone transitions outside last_play_meta: SALT, Star Wars, Grain Sales, Tehran, FYP/Terrorism/Ames/Traps.
  const bool tehran_b = public_ctx_has_resolving(b, ts::card_ids::OUR_MAN_IN_TEHRAN);
  const bool star_wars_b = public_ctx_has_resolving(b, ts::card_ids::STAR_WARS);
  bool any_hand_card_exited = false;
  for (int idx = 0; idx < kNumCards; ++idx) {
    const auto bz = static_cast<PublicCardZone>(b.card_public_zone[at(idx)]);
    const auto az = static_cast<PublicCardZone>(a.card_public_zone[at(idx)]);
    const int cid = idx + 1;
    if (cid == ts::card_ids::THE_CHINA_CARD) continue;

    if (bz == kPubZoneDiscard && (az == kPubZoneHandUSKnown || az == kPubZoneHandUSSRKnown)) {
      const int taker_s = (az == kPubZoneHandUSKnown) ? kSeatUS : kSeatUSSR;
      out.push_back({"salt_retrieve",
                     {{"seat", taker_s},
                      {"card_id", cid},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
      continue;
    }
    if (star_wars_b && bz == kPubZoneDiscard &&
        (az == kPubZoneRemoved || az == kPubZoneOngoing ||
         (!public_ctx_has_resolving(b, cid) && public_ctx_has_resolving(a, cid)))) {
      out.push_back({"star_wars_replay",
                     {{"actor", kSeatUS},
                      {"card_id", cid},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
      continue;
    }
    if (bz == kPubZoneUnseenPool && az == kPubZonePeekedPublic) {
      out.push_back({"grain_sales_peek",
                     {{"seat", kSeatUSSR},
                      {"card_id", cid},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
      continue;
    }
    if (bz == kPubZonePeekedPublic && az == kPubZoneHandUSSRKnown) {
      out.push_back({"grain_sales_return",
                     {{"seat", kSeatUSSR},
                      {"card_id", cid},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
      continue;
    }

    if (az != bz && (az == kPubZoneDiscard || az == kPubZoneRemoved || az == kPubZoneOngoing) &&
        (bz == kPubZoneUnseenPool || bz == kPubZoneHandUSKnown ||
         bz == kPubZoneHandUSSRKnown || bz == kPubZonePeekedPublic)) {
      if (tehran_b && bz == kPubZoneUnseenPool && b.tehran_peek_count > a.tehran_peek_count &&
          a.hand_count[kSeatUS] == b.hand_count[kSeatUS] &&
          a.hand_count[kSeatUSSR] == b.hand_count[kSeatUSSR]) {
        out.push_back({"tehran_discard",
                       {{"actor", kSeatUS},
                        {"card_id", cid},
                        {"turn", static_cast<int>(b.turn)},
                        {"ar", static_cast<int>(b.action_round)},
                        {"defcon", static_cast<int>(a.defcon)}}});
        continue;
      }
      any_hand_card_exited = true;
      if (cid != reported_play_cid[0] && cid != reported_play_cid[1]) {
        int true_actor = static_cast<int>(b.current_player);
        if (bz == kPubZoneHandUSKnown) {
          true_actor = kSeatUS;
        } else if (bz == kPubZoneHandUSSRKnown || bz == kPubZonePeekedPublic) {
          true_actor = kSeatUSSR;
        } else if (a.unknown_hand_count[kSeatUSSR] < b.unknown_hand_count[kSeatUSSR] &&
                   a.unknown_hand_count[kSeatUS] >= b.unknown_hand_count[kSeatUS]) {
          true_actor = kSeatUSSR;
        } else if (a.unknown_hand_count[kSeatUS] < b.unknown_hand_count[kSeatUS] &&
                   a.unknown_hand_count[kSeatUSSR] >= b.unknown_hand_count[kSeatUSSR]) {
          true_actor = kSeatUS;
        }
        out.push_back({"card_discard",
                       {{"actor", true_actor},
                        {"card_id", cid},
                        {"turn", static_cast<int>(b.turn)},
                        {"ar", static_cast<int>(b.action_round)},
                        {"defcon", static_cast<int>(a.defcon)}}});
      }
    }
  }

  // 5. Country influence change -> primary region (0..5, or 6 if SE Asia) & op_kind (Inf/Coup/Realign/Event).
  std::array<int, kNumRegions> reg_delta{};
  std::array<int, kNumRegionTokens> non_bg_gain{};
  int non_bg_reg_mask = 0;
  int se_asia_delta = 0;
  int total_inf_delta = 0;
  const int bf_actor = static_cast<int>(b.current_player);
  const bool track_non_bg =
      (b.current_phase != static_cast<std::int8_t>(ts::Phase::SETUP)) &&
      (bf_actor >= 0 && bf_actor < kNumPlayers);
  for (int c = 0; c < kNumCountries; ++c) {
    const int d_us = static_cast<int>(a.countries_us[at(c)]) - static_cast<int>(b.countries_us[at(c)]);
    const int d_ussr = static_cast<int>(a.countries_ussr[at(c)]) - static_cast<int>(b.countries_ussr[at(c)]);
    const int dlt = std::abs(d_us) + std::abs(d_ussr);
    if (dlt == 0) continue;
    total_inf_delta += dlt;
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    const int r = static_cast<int>(ci.region);
    if (r >= 0 && r < kNumRegions) reg_delta[at(r)] += dlt;
    if (ci.in_southeast_asia) se_asia_delta += dlt;
    if (track_non_bg && !is_country_bg_pub(c, eff_b)) {
      const int gain = (bf_actor == kSeatUS) ? std::max(0, d_us) : std::max(0, d_ussr);
      if (gain > 0) {
        if (r >= 0 && r < kNumRegions) {
          non_bg_gain[at(r)] += gain;
          non_bg_reg_mask |= (1 << r);
        }
        if (ci.in_southeast_asia) {
          non_bg_gain[6] += gain;
          non_bg_reg_mask |= (1 << 6);
        }
      }
    }
  }
  if (total_inf_delta > 0) {
    int best_reg = 0;
    for (int r = 1; r < kNumRegions; ++r) {
      if (reg_delta[at(r)] > reg_delta[at(best_reg)]) best_reg = r;
    }
    if (best_reg == static_cast<int>(ts::Region::ASIA) && se_asia_delta > 0 &&
        se_asia_delta * 2 >= reg_delta[static_cast<std::size_t>(ts::Region::ASIA)]) {
      best_reg = 6;
    }
    int op_kind = 0;  // 0=Event, 1=Inf, 2=Coup, 3=Realign
    const int dt_b = b.ctx_scalars[at(b_top)][1];
    const int opm_b = b.ctx_scalars[at(b_top)][2];
    const int rsv_b = b.ctx_scalars[at(b_top)][8];
    const int pop_b = b.ctx_scalars[at(b_top)][3];
    const int roll_b = b.ctx_scalars[at(b_top)][12];
    if (dt_b == static_cast<int>(ts::DecisionType::POINT_NODE) && rsv_b == 0 && pop_b != 0) {
      if (opm_b == static_cast<int>(ts::OpMode::INFLUENCE)) op_kind = 1;
      else if (opm_b == static_cast<int>(ts::OpMode::COUP)) op_kind = 2;
      else if (opm_b == static_cast<int>(ts::OpMode::REALIGN)) op_kind = 3;
    } else if (dt_b == static_cast<int>(ts::DecisionType::ROLL_DIE)) {
      if (roll_b == static_cast<int>(ts::RollType::COUP)) op_kind = 2;
      else if (roll_b == static_cast<int>(ts::RollType::REALIGNMENT)) op_kind = 3;
    }
    board_ai::AnyMap bf_map{
        {"actor", bf_actor},
        {"region", best_reg},
        {"op_kind", op_kind},
        {"delta", total_inf_delta},
        {"turn", static_cast<int>(b.turn)},
        {"ar", static_cast<int>(b.action_round)},
        {"defcon", static_cast<int>(a.defcon)},
        {"non_bg_reg_mask", non_bg_reg_mask}};
    for (int r = 0; r < kNumRegionTokens; ++r) {
      if (non_bg_gain[at(r)] > 0) {
        bf_map["non_bg_r" + std::to_string(r)] = non_bg_gain[at(r)];
      }
    }
    out.push_back({"board_focus", std::move(bf_map)});
  }

  // 6. Hard & soft negative deductions:
  // 6a. The Cambridge Five (#104) in Early/Mid War (turn < 8): reveals ALL US scoring cards as HAND_US_KNOWN.
  if (b.turn < 8) {
    const bool entered_c5 = !public_ctx_has_resolving(b, ts::card_ids::THE_CAMBRIDGE_FIVE) &&
                            public_ctx_has_resolving(a, ts::card_ids::THE_CAMBRIDGE_FIVE);
    bool completed_c5_zero = false;
    if (!entered_c5 && !public_ctx_has_resolving(b, ts::card_ids::THE_CAMBRIDGE_FIVE) && a.terminal == 0) {
      for (int s = 0; s < kNumPlayers; ++s) {
        if (a.last_play_meta[at(s)] != b.last_play_meta[at(s)] &&
            a.last_play_meta[at(s)][0] == ts::card_ids::THE_CAMBRIDGE_FIVE) {
          const auto u = static_cast<ts::PlayUse>(a.last_play_meta[at(s)][1]);
          if (u == ts::PlayUse::EVENT ||
              (s == kSeatUS &&
               (u == ts::PlayUse::INFLUENCE || u == ts::PlayUse::COUP || u == ts::PlayUse::REALIGN))) {
            completed_c5_zero = true;
          }
        }
      }
    }
    if (entered_c5 || completed_c5_zero) {
      out.push_back({"cambridge_five_reveal",
                     {{"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
    }
  }

  // 6b. Missile Envy (#49) handover -> caps giver's non-scoring card Ops until giver next draws.
  if (a.turn == b.turn && b.ctx_scalars[at(b_top)][8] == ts::card_ids::MISSILE_ENVY &&
      b.ctx_scalars[at(b_top)][1] == static_cast<int>(ts::DecisionType::SELECT_CARD)) {
    const int giver = ts_player_to_seat(static_cast<ts::Player>(b.ctx_scalars[at(b_top)][0]));
    if (giver >= 0 && a.unknown_hand_count[at(giver)] <= b.unknown_hand_count[at(giver)]) {
      const int taker = 1 - giver;
      const auto giver_known = (giver == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;
      const auto taker_known = (taker == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;
      int handed_cid = 0;
      for (int idx = 0; idx < kNumCards; ++idx) {
        const int cid = idx + 1;
        if (cid == ts::card_ids::MISSILE_ENVY || cid == ts::card_ids::THE_CHINA_CARD) continue;
        const auto bz = static_cast<PublicCardZone>(b.card_public_zone[at(idx)]);
        const auto az = static_cast<PublicCardZone>(a.card_public_zone[at(idx)]);
        const bool from_giver_pool = (bz == kPubZoneUnseenPool || bz == giver_known);
        if (!from_giver_pool) continue;
        const bool moved_public =
            (az == kPubZoneDiscard || az == kPubZoneRemoved || az == kPubZoneOngoing || az == taker_known);
        const bool entered_ctx =
            !public_ctx_has_pending_or_resolving(b, cid) && public_ctx_has_pending_or_resolving(a, cid);
        const bool completed_by_taker =
            (a.last_play_meta[at(taker)] != b.last_play_meta[at(taker)] &&
             a.last_play_meta[at(taker)][0] == cid);
        if (moved_public || entered_ctx || completed_by_taker) {
          handed_cid = cid;
          break;
        }
      }
      if (handed_cid > 0) {
        const ts::Player giver_ts = seat_to_ts_player(giver);
        const std::uint8_t eff_best = ts::Operations::get_effective_ops(
            pub_b, static_cast<std::uint8_t>(handed_cid), giver_ts, ts::Region::NONE_REGION);
        const int printed_cap = compute_printed_ops_cap_for_eff(pub_b, giver, static_cast<int>(eff_best));
        out.push_back({"missile_envy_cap",
                       {{"seat", giver},
                        {"max_ops_cap", printed_cap},
                        {"handed_card", handed_cid},
                        {"turn", static_cast<int>(b.turn)},
                        {"ar", static_cast<int>(b.action_round)},
                        {"defcon", static_cast<int>(a.defcon)}}});
      }
    }
  } else if (a.turn == b.turn && !public_ctx_has_resolving(b, ts::card_ids::MISSILE_ENVY) &&
             !public_ctx_has_resolving(a, ts::card_ids::MISSILE_ENVY) &&
             b.forced_card_id != ts::card_ids::MISSILE_ENVY &&
             a.forced_card_id == ts::card_ids::MISSILE_ENVY) {
    const int giver = ts_player_to_seat(static_cast<ts::Player>(a.forced_card_player));
    if (giver >= 0 && a.unknown_hand_count[at(giver)] <= b.unknown_hand_count[at(giver)]) {
      out.push_back({"missile_envy_cap",
                     {{"seat", giver},
                      {"max_ops_cap", 0},
                      {"handed_card", 0},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
    }
  }

  // 6c. Quagmire / Bear Trap <2 effective-op proof on AR1..7.
  if (b.current_phase == static_cast<std::int8_t>(ts::Phase::ACTION_ROUND) &&
      b.action_round >= 1 && b.action_round <= 7 && b.ctx_stack_depth == 0 &&
      b.ctx_scalars[0][1] == static_cast<int>(ts::DecisionType::SELECT_CARD) &&
      b.ctx_scalars[0][8] == 0) {
    const int s = static_cast<int>(b.current_player);
    const std::uint64_t eff_bits_b = public_effects_bits(b);
    const bool trapped_b = (s == kSeatUS && (eff_bits_b & ts::effect_bits::QUAGMIRE_ACTIVE)) ||
                           (s == kSeatUSSR && (eff_bits_b & ts::effect_bits::BEAR_TRAP_ACTIVE));
    const bool wwby_blocked = (s == kSeatUS && (eff_bits_b & ts::effect_bits::WE_WILL_BURY_YOU_PENDING));
    if (trapped_b && !wwby_blocked && a.unknown_hand_count[at(s)] <= b.unknown_hand_count[at(s)]) {
      if (a.turn == b.turn && b.hand_count[at(s)] > 0 && a.hand_count[at(s)] == b.hand_count[at(s)] &&
          !any_hand_card_exited && a.last_play_meta[at(s)] == b.last_play_meta[at(s)] &&
          a.ctx_scalars[0][8] == 0 &&
          (a.phasing_player != b.phasing_player || a.action_round != b.action_round || a.terminal != 0)) {
        const int printed_cap = compute_printed_ops_cap_for_eff(pub_b, s, 1);
        out.push_back({"trap_no_2op",
                       {{"seat", s},
                        {"max_ops_cap", printed_cap},
                        {"exclude_scoring", 1},
                        {"hard", 1},
                        {"turn", static_cast<int>(b.turn)},
                        {"ar", static_cast<int>(b.action_round)},
                        {"defcon", static_cast<int>(a.defcon)}}});
      } else if (a.last_play_meta[at(s)] != b.last_play_meta[at(s)] &&
                 a.last_play_meta[at(s)][0] > 0 &&
                 ts::CardData::is_scoring_card(static_cast<std::uint8_t>(a.last_play_meta[at(s)][0]))) {
        const int rem_ars = remaining_ars_for_seat(b, pub_b, s);
        const auto s_known = (s == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;
        int max_possible_scoring = 0;
        for (int sc : kRegionScoringCards) {
          const auto pz = static_cast<PublicCardZone>(b.card_public_zone[at(sc - 1)]);
          if (pz == kPubZoneUnseenPool || pz == s_known) max_possible_scoring++;
        }
        max_possible_scoring = std::min<int>(max_possible_scoring, static_cast<int>(b.hand_count[at(s)]));
        const int printed_cap = compute_printed_ops_cap_for_eff(pub_b, s, 1);
        out.push_back({"trap_no_2op",
                       {{"seat", s},
                        {"max_ops_cap", printed_cap},
                        {"exclude_scoring", 0},
                        {"hard", (max_possible_scoring < rem_ars) ? 1 : 0},
                        {"turn", static_cast<int>(b.turn)},
                        {"ar", static_cast<int>(b.action_round)},
                        {"defcon", static_cast<int>(a.defcon)}}});
      }
    }
  }

  // 6d. Blockade (#10) & LADC (#95) <3 US effective-op behavioral tell (soft; voluntary decline is legal).
  if (a.turn == b.turn && b.ctx_scalars[at(b_top)][1] == static_cast<int>(ts::DecisionType::SELECT_CARD) &&
      a.hand_count[kSeatUS] == b.hand_count[kSeatUS]) {
    const int rsv_b = b.ctx_scalars[at(b_top)][8];
    const int a_top = std::clamp<int>(a.ctx_stack_depth, 0, kCtxDepthMax - 1);
    if (rsv_b == ts::card_ids::BLOCKADE && !public_ctx_has_resolving(a, ts::card_ids::BLOCKADE)) {
      const bool wg_lost = (b.countries_us[ts::countries::WEST_GERMANY] > 0 &&
                            a.countries_us[ts::countries::WEST_GERMANY] == 0);
      out.push_back({"declined_3op_discard",
                     {{"seat", kSeatUS},
                      {"card_id", static_cast<int>(ts::card_ids::BLOCKADE)},
                      {"wg_lost", wg_lost ? 1 : 0},
                      {"max_ops_cap", compute_printed_ops_cap_for_eff(pub_b, kSeatUS, 2)},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
    } else if (rsv_b == ts::card_ids::LATIN_AMERICAN_DEBT_CRISIS &&
               (!public_ctx_has_resolving(a, ts::card_ids::LATIN_AMERICAN_DEBT_CRISIS) ||
                a.ctx_scalars[at(a_top)][0] == static_cast<int>(ts::Player::USSR))) {
      out.push_back({"declined_3op_discard",
                     {{"seat", kSeatUS},
                      {"card_id", static_cast<int>(ts::card_ids::LATIN_AMERICAN_DEBT_CRISIS)},
                      {"wg_lost", 1},
                      {"max_ops_cap", compute_printed_ops_cap_for_eff(pub_b, kSeatUS, 2)},
                      {"turn", static_cast<int>(b.turn)},
                      {"ar", static_cast<int>(b.action_round)},
                      {"defcon", static_cast<int>(a.defcon)}}});
    }
  }

  // 7. Turn transition / new turn deal (emitted last so prior-turn end step plays are logged first).
  if (a.turn > b.turn) {
    const int held_us = std::max(0, static_cast<int>(b.hand_count[kSeatUS]) - played_in_last_step[kSeatUS]);
    const int held_ussr = std::max(0, static_cast<int>(b.hand_count[kSeatUSSR]) - played_in_last_step[kSeatUSSR]);
    out.push_back({"turn_deal",
                   {{"turn", static_cast<int>(a.turn)},
                    {"held_us", held_us},
                    {"held_ussr", held_ussr},
                    {"dealt_us", static_cast<int>(a.hand_count[kSeatUS])},
                    {"dealt_ussr", static_cast<int>(a.hand_count[kSeatUSSR])},
                    {"china_holder", ts_player_to_seat(static_cast<ts::Player>(a.china_card_holder))},
                    {"china_playable", static_cast<int>(a.china_card_playable)},
                    {"defcon", static_cast<int>(a.defcon)}}});
  }

  return out;
}

void TwilightStruggleBeliefTracker::reset() {
  event_clock_ = 0;
  current_turn_seen_ = 1;
  last_china_holder_ = -1;
  for (auto& row : excluded_until_draw_) row.fill(0);
  max_ops_until_draw_ = {5, 5};
  soft_max_ops_until_draw_ = {5, 5};
  declined_3op_until_draw_ = {0, 0};
  trap_no_2op_until_draw_ = {0, 0};
  held_over_cards_ = {0, 0};
  cards_dealt_this_turn_ = {0, 0};
  space_disposals_ = {0, 0};
  for (auto& row : space_ops_tier_counts_) row.fill(0);
  last_space_ops_ = {0, 0};
  ar1_skipped_bg_coup_ = {0, 0};
  voluntary_defcon2_drop_ = {0, 0};
  china_hoard_turns_ = {0, 0};
  for (auto& row : region_focus_turn_) row.fill(0);
  for (auto& row : region_inf_turn_) row.fill(0);
  for (auto& row : region_coup_turn_) row.fill(0);
  for (auto& row : region_realign_turn_) row.fill(0);
  for (auto& row : prev_region_focus_) row.fill(0);
  for (auto& row : non_bg_inf_turn_) row.fill(0);
  for (auto& row : ar_played_elsewhere_while_dominating_) row.fill(0);
  china_choke_play_turn_ = {0, 0};
  card_last_use_.fill(0);
  card_seen_count_.fill(0);
  card_last_turn_seen_.fill(0);
  recent_count_ = 0;
  recent_events_.fill(PublicTacticalEvent{});
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  sampled_opp_prob_.fill(0.0f);
}

void TwilightStruggleBeliefTracker::push_event(const PublicTacticalEvent& ev) noexcept {
  if (recent_count_ < kMaxRecentEvents) {
    recent_events_[at(recent_count_)] = ev;
    recent_count_++;
  } else {
    for (int i = 1; i < kMaxRecentEvents; ++i) {
      recent_events_[at(i - 1)] = recent_events_[at(i)];
    }
    recent_events_[kMaxRecentEvents - 1] = ev;
  }
}

void TwilightStruggleBeliefTracker::init(board_ai::IGameState& state, int /*perspective*/,
                                         const board_ai::AnyMap& payload) {
  reset();
  const auto& st = static_cast<const TwilightStruggleState&>(state);
  current_turn_seen_ = any_int_or(payload, "init_turn", static_cast<int>(st.data.turn));
  last_china_holder_ = any_int_or(
      payload, "init_china_holder",
      ts_player_to_seat(static_cast<ts::Player>(st.data.china_card_holder)));
  cards_dealt_this_turn_[kSeatUS] =
      any_int_or(payload, "init_hand_us", static_cast<int>(st.data.hand_count[kSeatUS]));
  cards_dealt_this_turn_[kSeatUSSR] =
      any_int_or(payload, "init_hand_ussr", static_cast<int>(st.data.hand_count[kSeatUSSR]));
}

board_ai::AnyMap TwilightStruggleBeliefTracker::pack_init_payload(const board_ai::IGameState& gt_state,
                                                                  int /*perspective*/) const {
  const auto& st = static_cast<const TwilightStruggleState&>(gt_state);
  return board_ai::AnyMap{
      {"init_turn", static_cast<int>(st.data.turn)},
      {"init_china_holder", ts_player_to_seat(static_cast<ts::Player>(st.data.china_card_holder))},
      {"init_hand_us", static_cast<int>(st.data.hand_count[kSeatUS])},
      {"init_hand_ussr", static_cast<int>(st.data.hand_count[kSeatUSSR])}};
}

void TwilightStruggleBeliefTracker::observe_public_event(
    int /*actor*/, board_ai::ActionId /*action*/, const std::vector<board_ai::PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  sampled_opp_prob_.fill(0.0f);

  auto mark_seen = [&](int cid, int turn) {
    if (cid >= 1 && cid <= kNumCards && cid != ts::card_ids::THE_CHINA_CARD) {
      card_seen_count_[at(cid - 1)]++;
      card_last_turn_seen_[at(cid - 1)] = std::max(card_last_turn_seen_[at(cid - 1)], turn);
    }
  };
  auto clear_draw_deductions = [&](int seat) {
    if (seat >= 0 && seat < kNumPlayers) {
      excluded_until_draw_[at(seat)].fill(0);
      max_ops_until_draw_[at(seat)] = 5;
      soft_max_ops_until_draw_[at(seat)] = 5;
      declined_3op_until_draw_[at(seat)] = 0;
      trap_no_2op_until_draw_[at(seat)] = 0;
    }
  };

  for (const auto& kv : events) {
    event_clock_++;
    const std::string& kind = kv.first;
    const auto& m = kv.second;
    if (kind == "hand_draw") {
      clear_draw_deductions(any_int_or(m, "seat", -1));
    } else if (kind == "deck_reshuffle") {
      push_event({kEvtTurnDeal, -1, any_int_or(m, "turn", current_turn_seen_),
                  any_int_or(m, "ar", 0), 0, -1, 0, any_int_or(m, "defcon", 5), 9});
    } else if (kind == "turn_deal") {
      const int turn = any_int_or(m, "turn", current_turn_seen_ + 1);
      if ((current_turn_seen_ < 4 && turn >= 4) || (current_turn_seen_ < 8 && turn >= 8)) {
        space_disposals_ = {0, 0};
      }
      current_turn_seen_ = turn;
      clear_draw_deductions(kSeatUS);
      clear_draw_deductions(kSeatUSSR);
      held_over_cards_[kSeatUS] = std::max(0, any_int_or(m, "held_us", 0));
      held_over_cards_[kSeatUSSR] = std::max(0, any_int_or(m, "held_ussr", 0));
      cards_dealt_this_turn_[kSeatUS] = std::max(0, any_int_or(m, "dealt_us", 0));
      cards_dealt_this_turn_[kSeatUSSR] = std::max(0, any_int_or(m, "dealt_ussr", 0));
      const int ch = any_int_or(m, "china_holder", last_china_holder_);
      const int cp = any_int_or(m, "china_playable", 1);
      if (ch >= 0 && ch < kNumPlayers && cp != 0 && ch == last_china_holder_) {
        china_hoard_turns_[at(ch)]++;
        china_hoard_turns_[at(1 - ch)] = 0;
      } else if (ch >= 0 && ch < kNumPlayers) {
        china_hoard_turns_[at(1 - ch)] = 0;
      }
      last_china_holder_ = ch;
      prev_region_focus_ = region_focus_turn_;
      for (auto& row : region_focus_turn_) row.fill(0);
      for (auto& row : region_inf_turn_) row.fill(0);
      for (auto& row : region_coup_turn_) row.fill(0);
      for (auto& row : region_realign_turn_) row.fill(0);
      for (auto& row : non_bg_inf_turn_) row.fill(0);
      for (auto& row : ar_played_elsewhere_while_dominating_) row.fill(0);
      china_choke_play_turn_ = {0, 0};
      ar1_skipped_bg_coup_ = {0, 0};
      push_event({kEvtTurnDeal, -1, turn, 0, 0, -1,
                  held_over_cards_[kSeatUS] * 10 + held_over_cards_[kSeatUSSR],
                  any_int_or(m, "defcon", 5), 0});
    } else if (kind == "headline_reveal") {
      const int turn = any_int_or(m, "turn", current_turn_seen_);
      const int us_c = any_int_or(m, "us_card", 0);
      const int ussr_c = any_int_or(m, "ussr_card", 0);
      const int defc = any_int_or(m, "defcon", 5);
      const int sp_exh = any_int_or(m, "space_exh_mask", 0);
      const int dom_unsc = any_int_or(m, "dom_unscored_seats", 0);
      if (us_c > 0) {
        mark_seen(us_c, turn);
        if (us_c <= kNumCards) card_last_use_[at(us_c - 1)] = static_cast<int>(ts::PlayUse::EVENT);
        push_event({kEvtHeadlineReveal, kSeatUS, turn, 0, us_c,
                    card_strategic_meta(us_c).primary_region, 0, defc, 0, 0, 0, sp_exh, dom_unsc});
      }
      if (ussr_c > 0) {
        mark_seen(ussr_c, turn);
        if (ussr_c <= kNumCards) card_last_use_[at(ussr_c - 1)] = static_cast<int>(ts::PlayUse::EVENT);
        push_event({kEvtHeadlineReveal, kSeatUSSR, turn, 0, ussr_c,
                    card_strategic_meta(ussr_c).primary_region, 0, defc, 0, 0, 0, sp_exh, dom_unsc});
      }
    } else if (kind == "card_play") {
      const int s = any_int_or(m, "actor", -1);
      const int cid = any_int_or(m, "card_id", 0);
      const int use = any_int_or(m, "use", 0);
      const int turn = any_int_or(m, "turn", current_turn_seen_);
      const int ar = any_int_or(m, "ar", 0);
      const int defc = any_int_or(m, "defcon", 5);
      const int vpd = any_int_or(m, "vp_delta", 0);
      const int dom_else = any_int_or(m, "dom_elsewhere_mask", 0);
      const int non_bg_tgt = any_int_or(m, "non_bg_target", 0);
      const int china_choke = any_int_or(m, "china_choke", 0);
      const int sp_exh = any_int_or(m, "space_exh_mask", 0);
      const int dom_unsc = any_int_or(m, "dom_unscored_seats", 0);
      current_turn_seen_ = std::max(current_turn_seen_, turn);
      mark_seen(cid, turn);
      if (s >= 0 && s < kNumPlayers) {
        for (int r = 0; r < kNumRegionTokens; ++r) {
          if ((dom_else & (1 << r)) != 0) {
            ar_played_elsewhere_while_dominating_[at(s)][at(r)]++;
          }
        }
        if (china_choke != 0) china_choke_play_turn_[at(s)] = 1;
      }
      if (cid == ts::card_ids::THE_CHINA_CARD) {
        china_hoard_turns_ = {0, 0};
        if (s >= 0 && s < kNumPlayers) last_china_holder_ = 1 - s;
      }
      if (cid >= 1 && cid <= kNumCards) {
        card_last_use_[at(cid - 1)] = std::clamp(use, 0, 5);
      }
      EventKind ek = kEvtPlayEvent;
      switch (static_cast<ts::PlayUse>(use)) {
        case ts::PlayUse::SPACE:
          ek = kEvtPlaySpace;
          if (s >= 0 && s < kNumPlayers) {
            space_disposals_[at(s)]++;
            if (cid >= 1 && cid <= kNumCards) {
              const int ops = static_cast<int>(ts::CardData::get_card(static_cast<std::uint8_t>(cid)).ops);
              last_space_ops_[at(s)] = ops;
              const int tier = std::clamp(ops - 2, 0, 2);
              space_ops_tier_counts_[at(s)][at(tier)]++;
            }
          }
          break;
        case ts::PlayUse::INFLUENCE:
          ek = kEvtPlayOpsInf;
          break;
        case ts::PlayUse::COUP:
          ek = kEvtPlayOpsCoup;
          break;
        case ts::PlayUse::REALIGN:
          ek = kEvtPlayOpsRealign;
          break;
        case ts::PlayUse::NONE:
          ek = kEvtDiscardOrTrap;
          break;
        default:
          ek = kEvtPlayEvent;
          break;
      }
      const int reg = (cid >= 1 && cid <= kNumCards) ? card_strategic_meta(cid).primary_region : -1;
      push_event({ek, s, turn, ar, cid, reg, vpd, defc, 0, non_bg_tgt, china_choke, sp_exh, dom_unsc});
    } else if (kind == "ar1_skipped_bg_coup") {
      const int s = any_int_or(m, "seat", -1);
      if (s >= 0 && s < kNumPlayers) ar1_skipped_bg_coup_[at(s)] = 1;
      const int cid = any_int_or(m, "card_id", 0);
      const int reg = (cid >= 1 && cid <= kNumCards) ? card_strategic_meta(cid).primary_region : -1;
      push_event({kEvtNegativeDeduction, s, any_int_or(m, "turn", current_turn_seen_),
                  1, cid, reg, 0, any_int_or(m, "defcon", 5), 6,
                  0, 0, any_int_or(m, "space_exh_mask", 0), any_int_or(m, "dom_unscored_seats", 0)});
    } else if (kind == "defcon2_drop") {
      const int s = any_int_or(m, "seat", -1);
      if (s >= 0 && s < kNumPlayers) voluntary_defcon2_drop_[at(s)]++;
      push_event({kEvtNegativeDeduction, s, any_int_or(m, "turn", current_turn_seen_),
                  any_int_or(m, "ar", 0), 0, -1, 0, 2, 7,
                  0, 0, any_int_or(m, "space_exh_mask", 0), any_int_or(m, "dom_unscored_seats", 0)});
    } else if (kind == "card_discard" || kind == "tehran_discard") {
      const int s = any_int_or(m, "actor", -1);
      const int cid = any_int_or(m, "card_id", 0);
      const int turn = any_int_or(m, "turn", current_turn_seen_);
      mark_seen(cid, turn);
      if (cid >= 1 && cid <= kNumCards) card_last_use_[at(cid - 1)] = 6;
      const int reg = (cid >= 1 && cid <= kNumCards) ? card_strategic_meta(cid).primary_region : -1;
      const int sub = (kind == "tehran_discard") ? 8 : 0;
      push_event({kEvtDiscardOrTrap, s, turn, any_int_or(m, "ar", 0), cid, reg, 0,
                  any_int_or(m, "defcon", 5), sub});
    } else if (kind == "salt_retrieve") {
      const int s = any_int_or(m, "seat", -1);
      const int cid = any_int_or(m, "card_id", 0);
      const int turn = any_int_or(m, "turn", current_turn_seen_);
      mark_seen(cid, turn);
      const int reg = (cid >= 1 && cid <= kNumCards) ? card_strategic_meta(cid).primary_region : -1;
      push_event({kEvtPlayEvent, s, turn, any_int_or(m, "ar", 0), cid, reg, 0,
                  any_int_or(m, "defcon", 5), 3});
    } else if (kind == "star_wars_replay") {
      const int s = any_int_or(m, "actor", kSeatUS);
      const int cid = any_int_or(m, "card_id", 0);
      const int turn = any_int_or(m, "turn", current_turn_seen_);
      mark_seen(cid, turn);
      if (cid >= 1 && cid <= kNumCards) card_last_use_[at(cid - 1)] = static_cast<int>(ts::PlayUse::EVENT);
      const int reg = (cid >= 1 && cid <= kNumCards) ? card_strategic_meta(cid).primary_region : -1;
      push_event({kEvtPlayEvent, s, turn, any_int_or(m, "ar", 0), cid, reg, 0,
                  any_int_or(m, "defcon", 5), 4});
    } else if (kind == "grain_sales_peek" || kind == "grain_sales_return") {
      const int s = any_int_or(m, "seat", kSeatUSSR);
      const int cid = any_int_or(m, "card_id", 0);
      const int turn = any_int_or(m, "turn", current_turn_seen_);
      mark_seen(cid, turn);
      const int reg = (cid >= 1 && cid <= kNumCards) ? card_strategic_meta(cid).primary_region : -1;
      push_event({kEvtPlayEvent, s, turn, any_int_or(m, "ar", 0), cid, reg,
                  (kind == "grain_sales_return") ? 1 : 0, any_int_or(m, "defcon", 5), 5});
    } else if (kind == "board_focus") {
      const int s = any_int_or(m, "actor", -1);
      const int reg = any_int_or(m, "region", -1);
      const int op_kind = any_int_or(m, "op_kind", 0);
      const int nbg_mask = any_int_or(m, "non_bg_reg_mask", 0);
      const int ev_turn = any_int_or(m, "turn", current_turn_seen_);
      if (s >= 0 && s < kNumPlayers && reg >= 0 && reg < kNumRegionTokens) {
        region_focus_turn_[at(s)][at(reg)]++;
        if (op_kind == 1) region_inf_turn_[at(s)][at(reg)]++;
        else if (op_kind == 2) region_coup_turn_[at(s)][at(reg)]++;
        else if (op_kind == 3) region_realign_turn_[at(s)][at(reg)]++;
      }
      if (s >= 0 && s < kNumPlayers && nbg_mask != 0) {
        for (int r = 0; r < kNumRegionTokens; ++r) {
          if ((nbg_mask & (1 << r)) != 0) {
            const std::string key = "non_bg_r" + std::to_string(r);
            non_bg_inf_turn_[at(s)][at(r)] += std::max(1, any_int_or(m, key.c_str(), 1));
          }
        }
        if (recent_count_ > 0 && recent_events_[at(recent_count_ - 1)].actor == s &&
            recent_events_[at(recent_count_ - 1)].turn == ev_turn) {
          recent_events_[at(recent_count_ - 1)].was_non_bg_target = 1;
        }
      }
      if (recent_count_ > 0 && recent_events_[at(recent_count_ - 1)].actor == s &&
          recent_events_[at(recent_count_ - 1)].region < 0 && reg >= 0) {
        recent_events_[at(recent_count_ - 1)].region = reg;
      }
    } else if (kind == "cambridge_five_reveal") {
      for (int sc : kRegionScoringCards) {
        excluded_until_draw_[kSeatUS][at(sc - 1)] = 1;
      }
      push_event({kEvtNegativeDeduction, kSeatUS, any_int_or(m, "turn", current_turn_seen_),
                  any_int_or(m, "ar", 0), ts::card_ids::THE_CAMBRIDGE_FIVE, -1, -1,
                  any_int_or(m, "defcon", 5), 0});
    } else if (kind == "missile_envy_cap") {
      const int s = any_int_or(m, "seat", -1);
      const int cap = std::clamp(any_int_or(m, "max_ops_cap", 5), 0, 5);
      const int handed = any_int_or(m, "handed_card", 0);
      if (handed > 0) mark_seen(handed, any_int_or(m, "turn", current_turn_seen_));
      if (s >= 0 && s < kNumPlayers) {
        max_ops_until_draw_[at(s)] = std::min(max_ops_until_draw_[at(s)], cap);
        soft_max_ops_until_draw_[at(s)] = std::min(soft_max_ops_until_draw_[at(s)], cap);
        for (int idx = 0; idx < kNumCards; ++idx) {
          const int cid = idx + 1;
          if (cid == ts::card_ids::THE_CHINA_CARD || ts::CardData::is_scoring_card(static_cast<std::uint8_t>(cid))) {
            continue;
          }
          if (ts::CardData::get_card(static_cast<std::uint8_t>(cid)).ops > max_ops_until_draw_[at(s)]) {
            excluded_until_draw_[at(s)][at(idx)] = 1;
          }
        }
      }
      push_event({kEvtNegativeDeduction, s, any_int_or(m, "turn", current_turn_seen_),
                  any_int_or(m, "ar", 0), ts::card_ids::MISSILE_ENVY, -1, cap,
                  any_int_or(m, "defcon", 5), 0});
    } else if (kind == "trap_no_2op") {
      const int s = any_int_or(m, "seat", -1);
      const int cap = std::clamp(any_int_or(m, "max_ops_cap", 5), 0, 5);
      const int excl_sc = any_int_or(m, "exclude_scoring", 0);
      const int hard = any_int_or(m, "hard", 0);
      if (s >= 0 && s < kNumPlayers) {
        soft_max_ops_until_draw_[at(s)] = std::min(soft_max_ops_until_draw_[at(s)], cap);
        if (hard != 0) {
          trap_no_2op_until_draw_[at(s)] = 1;
          max_ops_until_draw_[at(s)] = std::min(max_ops_until_draw_[at(s)], cap);
          for (int idx = 0; idx < kNumCards; ++idx) {
            const int cid = idx + 1;
            if (cid == ts::card_ids::THE_CHINA_CARD) continue;
            if (ts::CardData::is_scoring_card(static_cast<std::uint8_t>(cid))) {
              if (excl_sc != 0) excluded_until_draw_[at(s)][at(idx)] = 1;
            } else if (ts::CardData::get_card(static_cast<std::uint8_t>(cid)).ops > max_ops_until_draw_[at(s)]) {
              excluded_until_draw_[at(s)][at(idx)] = 1;
            }
          }
        }
      }
      push_event({kEvtNegativeDeduction, s, any_int_or(m, "turn", current_turn_seen_),
                  any_int_or(m, "ar", 0), 0, -1, cap, any_int_or(m, "defcon", 5), 1});
    } else if (kind == "declined_3op_discard") {
      const int s = any_int_or(m, "seat", kSeatUS);
      const int cid = any_int_or(m, "card_id", 0);
      const int wg_lost = any_int_or(m, "wg_lost", 0);
      const int cap = std::clamp(any_int_or(m, "max_ops_cap", 2), 0, 5);
      if (s >= 0 && s < kNumPlayers) {
        declined_3op_until_draw_[at(s)] = std::max(declined_3op_until_draw_[at(s)], wg_lost != 0 ? 2 : 1);
        if (wg_lost != 0) soft_max_ops_until_draw_[at(s)] = std::min(soft_max_ops_until_draw_[at(s)], cap);
      }
      push_event({kEvtNegativeDeduction, s, any_int_or(m, "turn", current_turn_seen_),
                  any_int_or(m, "ar", 0), cid, -1, cap, any_int_or(m, "defcon", 5), 2});
    }
  }
}

void TwilightStruggleBeliefTracker::prepare_for_root(
    const board_ai::IGameState& root_state, int root_player,
    const board_ai::IBeliefFeatureExtractor* extractor,
    const board_ai::IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  sampled_opp_prob_.fill(0.0f);

  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;
  const auto& rs = static_cast<const TwilightStruggleState&>(root_state);
  const auto& d = rs.data;
  const int opp = 1 - root_player;
  const int opp_unknown = std::max(0, static_cast<int>(d.unknown_hand_count[at(opp)]));
  const UnseenPool pool = collect_unseen_pool(d, root_player);
  if (opp_unknown <= 0 || pool.count < opp_unknown) return;

  board_ai::belief_sequence::Problem problem;
  problem.pool.assign(pool.mask.begin(), pool.mask.end());
  problem.sizes = {opp_unknown};

  std::vector<float> features;
  extractor->extract(root_state, root_player, this, &features);

  const board_ai::StateHash64 persp_hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(persp_hash) ^
                      (0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(root_player + 1)));
  auto raw = board_ai::belief_sequence::sample(
      extractor->sequence_layout(), problem, features, *evaluator, kBeliefSamples, rng);
  if (raw.empty()) return;

  const float inv_n = 1.0f / static_cast<float>(raw.size());
  for (const auto& assign : raw) {
    if (assign.empty()) continue;
    for (int idx : assign[0]) {
      if (idx >= 0 && idx < kNumCards) sampled_opp_prob_[at(idx)] += inv_n;
    }
  }
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(std::move(raw));
  samples_observer_ = root_player;
  samples_state_ = persp_hash;
}

void TwilightStruggleBeliefTracker::randomize_unseen(
    board_ai::IGameState& state, int observer, std::mt19937_64& rng) const {
  if (observer < 0 || observer >= kNumPlayers) return;
  auto& ts_state = static_cast<TwilightStruggleState&>(state);
  auto& d = ts_state.data;
  const int opp = 1 - observer;

  const UnseenPool pool = collect_unseen_pool(d, observer);
  const int opp_unknown = std::clamp<int>(d.unknown_hand_count[at(opp)], 0, pool.count);

  // Check perspective hash BEFORE mutating any viz=0 fields (perspective hash itself only reads viz=1).
  const bool can_try_samples =
      (samples_ && !samples_->empty() && samples_observer_ == observer &&
       state.state_hash_for_perspective(observer) == samples_state_);

  // Zero ONLY viz=0 slots for `observer` — never touch viz=1 slots of `observer`!
  d.hand_secret[at(opp)].fill(0);
  d.tehran_peek_secret[at(opp)].fill(0);
  d.deck_secret.fill(0);

  bool used_cached = false;
  if (can_try_samples && opp_unknown > 0) {
    std::uniform_int_distribution<std::size_t> dist(0, samples_->size() - 1);
    const auto& assign = (*samples_)[dist(rng)];
    if (!assign.empty() && static_cast<int>(assign[0].size()) == opp_unknown) {
      bool all_in_pool = true;
      for (int idx : assign[0]) {
        if (idx < 0 || idx >= kNumCards || pool.mask[at(idx)] != 1) {
          all_in_pool = false;
          break;
        }
      }
      if (all_in_pool) {
        for (int idx : assign[0]) d.hand_secret[at(opp)][at(idx)] = 1;
        used_cached = true;
      }
    }
  } else if (opp_unknown == 0) {
    used_cached = true;
  }

  if (!used_cached && opp_unknown > 0) {
    std::vector<int> preferred;
    std::vector<int> fallback_cards;
    preferred.reserve(pool.unseen_cards.size());
    fallback_cards.reserve(pool.unseen_cards.size());
    const int cap = max_ops_cap_for(opp);
    for (int idx : pool.unseen_cards) {
      const auto cid = static_cast<std::uint8_t>(idx + 1);
      const bool ops_excluded =
          (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
      if (!is_card_excluded_for(opp, idx) && !ops_excluded) {
        preferred.push_back(idx);
      } else {
        fallback_cards.push_back(idx);
      }
    }
    std::shuffle(preferred.begin(), preferred.end(), rng);
    int filled = 0;
    for (int idx : preferred) {
      if (filled >= opp_unknown) break;
      d.hand_secret[at(opp)][at(idx)] = 1;
      filled++;
    }
    if (filled < opp_unknown) {
      std::shuffle(fallback_cards.begin(), fallback_cards.end(), rng);
      for (int idx : fallback_cards) {
        if (filled >= opp_unknown) break;
        d.hand_secret[at(opp)][at(idx)] = 1;
        filled++;
      }
    }
  }

  std::vector<int> remaining_unseen;
  remaining_unseen.reserve(pool.unseen_cards.size());
  for (int idx : pool.unseen_cards) {
    if (d.hand_secret[at(opp)][at(idx)] == 0) remaining_unseen.push_back(idx);
  }

  if (observer == kSeatUSSR && d.tehran_peek_count > 0 && !remaining_unseen.empty()) {
    std::shuffle(remaining_unseen.begin(), remaining_unseen.end(), rng);
    const int peek_n = std::min<int>(d.tehran_peek_count, static_cast<int>(remaining_unseen.size()));
    for (int i = 0; i < peek_n; ++i) {
      d.tehran_peek_secret[kSeatUS][at(remaining_unseen[at(i)])] = 1;
    }
    for (int i = peek_n; i < static_cast<int>(remaining_unseen.size()); ++i) {
      d.deck_secret[at(remaining_unseen[at(i)])] = 1;
    }
  } else {
    for (int idx : remaining_unseen) {
      d.deck_secret[at(idx)] = 1;
    }
  }

  if (d.headline_picked[at(opp)] == 1 && d.headline_public_card[at(opp)] == 0) {
    const auto opp_known = (opp == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;
    const bool opp_owes_envy =
        (d.forced_card_player == static_cast<std::int8_t>(seat_to_ts_player(opp)) &&
         d.forced_card_id == ts::card_ids::MISSILE_ENVY);
    std::vector<int> strict_eligible;
    std::vector<int> relaxed_eligible;
    std::vector<int> any_hand;
    for (int idx = 0; idx < kNumCards; ++idx) {
      if (d.card_public_zone[at(idx)] != opp_known && d.hand_secret[at(opp)][at(idx)] != 1) continue;
      const int cid = idx + 1;
      any_hand.push_back(cid);
      if (cid == ts::card_ids::THE_CHINA_CARD || cid == ts::card_ids::UN_INTERVENTION) continue;
      relaxed_eligible.push_back(cid);
      if (opp_owes_envy && cid == ts::card_ids::MISSILE_ENVY) continue;
      strict_eligible.push_back(cid);
    }
    const auto& cands = !strict_eligible.empty()
                            ? strict_eligible
                            : (!relaxed_eligible.empty() ? relaxed_eligible : any_hand);
    if (!cands.empty()) {
      std::uniform_int_distribution<std::size_t> dist(0, cands.size() - 1);
      d.headline_secret_card[at(opp)] = static_cast<std::int8_t>(cands[dist(rng)]);
    } else {
      d.headline_secret_card[at(opp)] = 0;
    }
  } else {
    d.headline_secret_card[at(opp)] = 0;
  }

  sync_core_from_schema(d);
}

board_ai::AnyMap TwilightStruggleBeliefTracker::serialize() const {
  board_ai::AnyMap out;
  out["event_clock"] = event_clock_;
  out["current_turn_seen"] = current_turn_seen_;
  out["max_ops_us"] = max_ops_until_draw_[kSeatUS];
  out["max_ops_ussr"] = max_ops_until_draw_[kSeatUSSR];
  out["soft_max_ops_us"] = soft_max_ops_until_draw_[kSeatUS];
  out["soft_max_ops_ussr"] = soft_max_ops_until_draw_[kSeatUSSR];
  out["declined_3op_us"] = declined_3op_until_draw_[kSeatUS];
  out["declined_3op_ussr"] = declined_3op_until_draw_[kSeatUSSR];
  out["trap_no_2op_us"] = trap_no_2op_until_draw_[kSeatUS];
  out["trap_no_2op_ussr"] = trap_no_2op_until_draw_[kSeatUSSR];
  out["held_us"] = held_over_cards_[kSeatUS];
  out["held_ussr"] = held_over_cards_[kSeatUSSR];
  out["dealt_us"] = cards_dealt_this_turn_[kSeatUS];
  out["dealt_ussr"] = cards_dealt_this_turn_[kSeatUSSR];
  out["space_us"] = space_disposals_[kSeatUS];
  out["space_ussr"] = space_disposals_[kSeatUSSR];
  out["space_2op_us"] = space_ops_tier_counts_[kSeatUS][0];
  out["space_3op_us"] = space_ops_tier_counts_[kSeatUS][1];
  out["space_4op_us"] = space_ops_tier_counts_[kSeatUS][2];
  out["space_2op_ussr"] = space_ops_tier_counts_[kSeatUSSR][0];
  out["space_3op_ussr"] = space_ops_tier_counts_[kSeatUSSR][1];
  out["space_4op_ussr"] = space_ops_tier_counts_[kSeatUSSR][2];
  out["ar1_skip_bg_us"] = ar1_skipped_bg_coup_[kSeatUS];
  out["ar1_skip_bg_ussr"] = ar1_skipped_bg_coup_[kSeatUSSR];
  out["defcon2_drop_us"] = voluntary_defcon2_drop_[kSeatUS];
  out["defcon2_drop_ussr"] = voluntary_defcon2_drop_[kSeatUSSR];
  out["china_hoard_us"] = china_hoard_turns_[kSeatUS];
  out["china_hoard_ussr"] = china_hoard_turns_[kSeatUSSR];
  out["china_choke_us"] = china_choke_play_turn_[kSeatUS];
  out["china_choke_ussr"] = china_choke_play_turn_[kSeatUSSR];
  out["non_bg_inf_us"] = std::vector<int>(non_bg_inf_turn_[kSeatUS].begin(), non_bg_inf_turn_[kSeatUS].end());
  out["non_bg_inf_ussr"] = std::vector<int>(non_bg_inf_turn_[kSeatUSSR].begin(), non_bg_inf_turn_[kSeatUSSR].end());
  out["ar_elsewhere_dom_us"] = std::vector<int>(
      ar_played_elsewhere_while_dominating_[kSeatUS].begin(),
      ar_played_elsewhere_while_dominating_[kSeatUS].end());
  out["ar_elsewhere_dom_ussr"] = std::vector<int>(
      ar_played_elsewhere_while_dominating_[kSeatUSSR].begin(),
      ar_played_elsewhere_while_dominating_[kSeatUSSR].end());
  out["recent_count"] = recent_count_;
  int excl_us_mask = 0;
  int excl_ussr_mask = 0;
  for (int idx = 0; idx < kNumCards; ++idx) {
    if (excluded_until_draw_[kSeatUS][at(idx)]) excl_us_mask += (idx + 1);
    if (excluded_until_draw_[kSeatUSSR][at(idx)]) excl_ussr_mask += (idx + 1);
  }
  out["excl_us_checksum"] = excl_us_mask;
  out["excl_ussr_checksum"] = excl_ussr_mask;
  return out;
}

TwilightStruggleBeliefSummary TwilightStruggleBeliefTracker::summarize(
    const TwilightStruggleData& d, int perspective) const {
  TwilightStruggleBeliefSummary sum{};
  if (perspective < 0 || perspective >= kNumPlayers) return sum;
  const int opp = 1 - perspective;
  const UnseenPool pool = collect_unseen_pool(d, perspective);
  const int opp_unknown = std::clamp<int>(d.unknown_hand_count[at(opp)], 0, pool.count);
  sum.unseen_pool_count = pool.count;
  sum.opp_unknown_count = opp_unknown;
  sum.draw_deck_count = static_cast<int>(d.draw_deck_count);

  const auto opp_known = (opp == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;

  bool neural_valid = false;
  if (samples_ && !samples_->empty() && samples_observer_ == perspective && opp_unknown > 0) {
    if (!(*samples_)[0].empty() && static_cast<int>((*samples_)[0][0].size()) == opp_unknown) {
      neural_valid = true;
      for (int idx = 0; idx < kNumCards; ++idx) {
        if (sampled_opp_prob_[at(idx)] > 0.0f && pool.mask[at(idx)] != 1) {
          neural_valid = false;
          break;
        }
      }
    }
  }

  if (neural_valid) {
    sum.used_neural_posterior = true;
    for (int idx : pool.unseen_cards) {
      sum.opp_hold_prob[at(idx)] = std::clamp(sampled_opp_prob_[at(idx)], 0.0f, 1.0f);
    }
  } else if (opp_unknown > 0 && pool.count > 0) {
    const int cap = max_ops_cap_for(opp);
    int allowed_cnt = 0;
    for (int idx : pool.unseen_cards) {
      const auto cid = static_cast<std::uint8_t>(idx + 1);
      const bool ops_excl = (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
      if (!is_card_excluded_for(opp, idx) && !ops_excl) allowed_cnt++;
    }
    if (allowed_cnt >= opp_unknown) {
      const float p = static_cast<float>(opp_unknown) / static_cast<float>(allowed_cnt);
      for (int idx : pool.unseen_cards) {
        const auto cid = static_cast<std::uint8_t>(idx + 1);
        const bool ops_excl = (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
        if (!is_card_excluded_for(opp, idx) && !ops_excl) sum.opp_hold_prob[at(idx)] = p;
      }
    } else {
      for (int idx : pool.unseen_cards) {
        const auto cid = static_cast<std::uint8_t>(idx + 1);
        const bool ops_excl = (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
        if (!is_card_excluded_for(opp, idx) && !ops_excl) sum.opp_hold_prob[at(idx)] = 1.0f;
      }
      const int rem_need = opp_unknown - allowed_cnt;
      const int rem_pool = pool.count - allowed_cnt;
      if (rem_pool > 0) {
        const float p_rem = static_cast<float>(rem_need) / static_cast<float>(rem_pool);
        for (int idx : pool.unseen_cards) {
          if (sum.opp_hold_prob[at(idx)] == 0.0f) sum.opp_hold_prob[at(idx)] = p_rem;
        }
      }
    }
  }

  for (int idx = 0; idx < kNumCards; ++idx) {
    const auto cid = static_cast<std::uint8_t>(idx + 1);
    if (d.card_public_zone[at(idx)] == opp_known) {
      sum.opp_hold_prob[at(idx)] = 1.0f;
    } else if (pool.mask[at(idx)] == 1) {
      const float p = sum.opp_hold_prob[at(idx)];
      if (ts::CardData::get_card(cid).ops >= 3) sum.opp_expected_high_ops += p;
      if (ts::CardData::is_scoring_card(cid)) sum.opp_expected_scoring += p;
    }
  }
  for (int r = 0; r < kNumRegionTokens; ++r) {
    sum.opp_region_scoring_prob[at(r)] = sum.opp_hold_prob[at(kRegionScoringCards[at(r)] - 1)];
  }
  sum.opp_wargames_prob = sum.opp_hold_prob[ts::card_ids::WARGAMES - 1];
  return sum;
}

void TwilightStruggleBeliefFeatureExtractor::extract(
    const board_ai::IGameState& masked_state, int perspective_player,
    const board_ai::IBeliefTracker* tracker, std::vector<float>* out) const {
  if (!out) return;
  out->assign(kFeatureDim, 0.0f);
  if (perspective_player < 0 || perspective_player >= kNumPlayers) return;

  const auto& d = static_cast<const TwilightStruggleState&>(masked_state).data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const ts::Player me_ts = seat_to_ts_player(me);
  const ts::Player opp_ts = seat_to_ts_player(opp);
  const auto my_known = (me == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;
  const auto opp_known = (opp == kSeatUS) ? kPubZoneHandUSKnown : kPubZoneHandUSSRKnown;

  // Build public-only board view and unseen pool using ONLY viz=1 slots for `me`.
  const ts::GameState pub_board = build_public_board_view(d);
  const UnseenPool pool = collect_unseen_pool(d, me);
  const int opp_unknown = std::clamp<int>(d.unknown_hand_count[at(opp)], 0, pool.count);
  const auto* ts_tracker = dynamic_cast<const TwilightStruggleBeliefTracker*>(tracker);
  const TwilightStruggleBeliefTracker empty_tracker{};
  const TwilightStruggleBeliefTracker& trk = ts_tracker ? *ts_tracker : empty_tracker;
  const TwilightStruggleBeliefSummary bsum = trk.summarize(d, me);

  // Precompute constrained (non-neural) prior per card and regional scoring summaries.
  std::array<float, kNumCards> constrained_prior{};
  {
    const int cap = trk.max_ops_cap_for(opp);
    int allowed_cnt = 0;
    for (int idx : pool.unseen_cards) {
      const auto cid = static_cast<std::uint8_t>(idx + 1);
      const bool ops_excl = (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
      if (!trk.is_card_excluded_for(opp, idx) && !ops_excl) allowed_cnt++;
    }
    if (opp_unknown > 0 && pool.count > 0) {
      if (allowed_cnt >= opp_unknown) {
        const float p = static_cast<float>(opp_unknown) / static_cast<float>(allowed_cnt);
        for (int idx : pool.unseen_cards) {
          const auto cid = static_cast<std::uint8_t>(idx + 1);
          const bool ops_excl = (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
          if (!trk.is_card_excluded_for(opp, idx) && !ops_excl) constrained_prior[at(idx)] = p;
        }
      } else {
        const float p_rem = (pool.count > allowed_cnt)
                                ? static_cast<float>(opp_unknown - allowed_cnt) /
                                      static_cast<float>(pool.count - allowed_cnt)
                                : 0.0f;
        for (int idx : pool.unseen_cards) {
          const auto cid = static_cast<std::uint8_t>(idx + 1);
          const bool ops_excl = (!ts::CardData::is_scoring_card(cid) && ts::CardData::get_card(cid).ops > cap);
          constrained_prior[at(idx)] = (!trk.is_card_excluded_for(opp, idx) && !ops_excl) ? 1.0f : p_rem;
        }
      }
    }
    for (int idx = 0; idx < kNumCards; ++idx) {
      if (d.card_public_zone[at(idx)] == opp_known) constrained_prior[at(idx)] = 1.0f;
    }
  }

  std::array<float, kNumRegionTokens> opp_reg_vp{};
  std::array<float, kNumRegionTokens> me_reg_vp{};
  std::array<ts::RegionScoreSummary, kNumRegions> reg_sums{};
  for (int r = 0; r < kNumRegions; ++r) {
    reg_sums[at(r)] = ts::Scoring::evaluate_region(pub_board, static_cast<ts::Region>(r), false);
    opp_reg_vp[at(r)] = region_net_vp_for_seat(pub_board, r, opp);
    me_reg_vp[at(r)] = region_net_vp_for_seat(pub_board, r, me);
  }
  opp_reg_vp[6] = region_net_vp_for_seat(pub_board, 6, opp);
  me_reg_vp[6] = region_net_vp_for_seat(pub_board, 6, me);

  std::array<int, kNumCards> recent_seen_cnt{};
  std::array<int, kNumCards> recent_last_turn{};
  for (int e = 0; e < trk.recent_count(); ++e) {
    const auto& ev = trk.recent_event(e);
    if (ev.card_id >= 1 && ev.card_id <= kNumCards) {
      recent_seen_cnt[at(ev.card_id - 1)]++;
      recent_last_turn[at(ev.card_id - 1)] = std::max(recent_last_turn[at(ev.card_id - 1)], ev.turn);
    }
  }

  const float raw_base_p =
      (pool.count > 0 && opp_unknown > 0)
          ? std::clamp(static_cast<float>(opp_unknown) / static_cast<float>(pool.count), 0.0f, 1.0f)
          : 0.0f;
  const int opp_cap = trk.max_ops_cap_for(opp);
  const int my_cap = trk.max_ops_cap_for(me);
  const std::uint64_t eff_bits = public_effects_bits(d);
  const bool opp_owes_envy =
      (d.forced_card_player == static_cast<std::int8_t>(opp_ts) &&
       d.forced_card_id == ts::card_ids::MISSILE_ENVY);
  const ts::Player thai_ctrl = ts::Scoring::get_country_control(pub_board, ts::countries::THAILAND);
  const std::uint64_t opp_sp1 =
      (opp == kSeatUS) ? ts::effect_bits::SPACE_US_ATTEMPT_1 : ts::effect_bits::SPACE_USSR_ATTEMPT_1;
  const std::uint64_t opp_sp2 =
      (opp == kSeatUS) ? ts::effect_bits::SPACE_US_ATTEMPT_2 : ts::effect_bits::SPACE_USSR_ATTEMPT_2;
  const int opp_sp_used = ((eff_bits & opp_sp1) ? 1 : 0) + ((eff_bits & opp_sp2) ? 1 : 0);
  const int opp_sp_cap = ts::SpaceRace::has_animal_in_space(pub_board, opp_ts) ? 2 : 1;
  const int opp_sp_rem = std::max(0, opp_sp_cap - opp_sp_used);
  const bool opp_hand_choke =
      (trk.china_choke_play_turn(opp) != 0) ||
      (d.defcon == 2 && opp_sp_rem == 0 && opp_sp_used > 0);

  int unseen_scoring_cnt = 0;
  int discard_scoring_cnt = 0;
  int discard_high_ops_cnt = 0;
  std::array<int, 4> unseen_ops_cnt{};
  std::array<int, 4> unseen_eff_opp_cnt{};
  std::array<int, 3> unseen_era_cnt{};
  int unseen_me_cnt = 0;
  int unseen_opp_cnt = 0;
  int unseen_neutral_cnt = 0;
  int unseen_defcon_dropper_cnt = 0;
  int unseen_war_cnt = 0;
  int unseen_hand_disruptor_cnt = 0;
  int unseen_one_time_cnt = 0;

  // Tokens 0..109: 96 features per physical card 1..110.
  for (int idx = 0; idx < kNumCards; ++idx) {
    float* f = out->data() + idx * kTokenDim;
    const auto cid = static_cast<std::uint8_t>(idx + 1);
    const auto& info = ts::CardData::get_card(cid);
    const auto& meta = card_strategic_meta(cid);
    const auto pz = static_cast<PublicCardZone>(d.card_public_zone[at(idx)]);
    const int eff_opp = static_cast<int>(ts::Operations::get_effective_ops(pub_board, cid, opp_ts));
    const int eff_me = static_cast<int>(ts::Operations::get_effective_ops(pub_board, cid, me_ts));
    const int era_i = std::clamp(static_cast<int>(info.era), 0, 2);

    if (info.is_scoring) {
      if (pool.mask[at(idx)] == 1) unseen_scoring_cnt++;
      if (pz == kPubZoneDiscard) discard_scoring_cnt++;
    }
    if (pz == kPubZoneDiscard && info.ops >= 3) discard_high_ops_cnt++;
    if (pool.mask[at(idx)] == 1) {
      if (info.ops >= 1 && info.ops <= 4) unseen_ops_cnt[at(info.ops - 1)]++;
      if (!info.is_scoring && eff_opp >= 1) {
        unseen_eff_opp_cnt[at(std::clamp(eff_opp - 1, 0, 3))]++;
      }
      unseen_era_cnt[at(era_i)]++;
      if (info.side == me_ts) unseen_me_cnt++;
      else if (info.side == opp_ts) unseen_opp_cnt++;
      else unseen_neutral_cnt++;
      if (meta.defcon_dropper) unseen_defcon_dropper_cnt++;
      if (info.is_war_card) unseen_war_cnt++;
      if (meta.hand_disruptor) unseen_hand_disruptor_cnt++;
      if (info.one_time) unseen_one_time_cnt++;
    }

    // 0..10: Observer-perspective zone one-hot (strictly viz=1 checks).
    if (pz == kPubZoneUnseenPool) {
      if (d.hand_secret[at(me)][at(idx)] == 1) {
        f[1] = 1.0f;
      } else if (me == kSeatUS && d.tehran_peek_secret[kSeatUS][at(idx)] == 1) {
        f[2] = 1.0f;
      } else {
        f[0] = 1.0f;  // Unseen pool
      }
    } else if (pz == kPubZoneUnavailable) {
      f[3] = 1.0f;
    } else if (pz == my_known) {
      f[4] = 1.0f;
    } else if (pz == opp_known) {
      f[5] = 1.0f;
    } else if (pz == kPubZoneDiscard) {
      f[6] = 1.0f;
    } else if (pz == kPubZoneRemoved) {
      f[7] = 1.0f;
    } else if (pz == kPubZoneOngoing) {
      f[8] = 1.0f;
    } else if (pz == kPubZonePeekedPublic) {
      f[9] = 1.0f;
    } else if (pz == kPubZoneHeadlineCommitted) {
      f[10] = 1.0f;
    }

    f[11] = static_cast<float>(info.ops) / 4.0f;
    f[12] = static_cast<float>(eff_opp) / 4.0f;
    f[13] = static_cast<float>(eff_me) / 4.0f;
    f[14] = (info.ops >= 3) ? 1.0f : 0.0f;

    f[15 + era_i] = 1.0f;
    if (info.side == me_ts) f[18] = 1.0f;
    else if (info.side == opp_ts) f[19] = 1.0f;
    else f[20] = 1.0f;

    const bool suicide_defcon2 = is_defcon2_suicide_hazard_for(cid, opp);
    f[21] = info.is_scoring ? 1.0f : 0.0f;
    f[22] = info.one_time ? 1.0f : 0.0f;
    f[23] = info.is_war_card ? 1.0f : 0.0f;
    f[24] = meta.defcon_dropper ? 1.0f : 0.0f;
    f[25] = meta.defcon_improver ? 1.0f : 0.0f;
    f[26] = suicide_defcon2 ? 1.0f : 0.0f;
    f[27] = (d.defcon <= 2 && suicide_defcon2) ? 1.0f : 0.0f;
    f[28] = meta.hand_disruptor ? 1.0f : 0.0f;
    f[29] = meta.free_coup_or_war ? 1.0f : 0.0f;
    f[30] = meta.ops_or_trap_modifier ? 1.0f : 0.0f;
    f[31] = (cid == ts::card_ids::WARGAMES) ? 1.0f : 0.0f;
    f[32] = ts::SpaceRace::can_attempt_space(pub_board, opp_ts, cid) ? 1.0f : 0.0f;
    f[33] = ts::SpaceRace::can_attempt_space(pub_board, me_ts, cid) ? 1.0f : 0.0f;

    float opp_focus_best = 0.0f;
    float my_focus_best = 0.0f;
    float opp_prev_focus_best = 0.0f;
    float opp_inf_best = 0.0f;
    float opp_coup_best = 0.0f;
    float opp_realign_best = 0.0f;
    for (int r = 0; r < kNumRegionTokens; ++r) {
      if ((meta.region_mask & static_cast<std::uint8_t>(1u << r)) != 0) {
        f[34 + r] = 1.0f;
        opp_focus_best = std::max(opp_focus_best, static_cast<float>(trk.region_moves_this_turn(opp, r)) / 4.0f);
        my_focus_best = std::max(my_focus_best, static_cast<float>(trk.region_moves_this_turn(me, r)) / 4.0f);
        opp_prev_focus_best = std::max(opp_prev_focus_best, static_cast<float>(trk.prev_region_moves(opp, r)) / 4.0f);
        opp_inf_best = std::max(opp_inf_best, static_cast<float>(trk.region_inf_this_turn(opp, r)) / 4.0f);
        opp_coup_best = std::max(opp_coup_best, static_cast<float>(trk.region_coup_this_turn(opp, r)) / 3.0f);
        opp_realign_best = std::max(opp_realign_best, static_cast<float>(trk.region_realign_this_turn(opp, r)) / 3.0f);
      }
    }

    float live_opp_delta = 0.0f;
    float live_me_delta = 0.0f;
    if (meta.primary_region >= 0 && meta.primary_region < kNumRegionTokens) {
      live_opp_delta = opp_reg_vp[at(meta.primary_region)];
      live_me_delta = me_reg_vp[at(meta.primary_region)];
    }
    f[41] = std::clamp(live_opp_delta / 10.0f, -1.5f, 1.5f);
    f[42] = (info.is_scoring && live_opp_delta > 0.0f) ? 1.0f : 0.0f;
    f[43] = (info.is_scoring && live_opp_delta < 0.0f) ? 1.0f : 0.0f;
    const auto opp_eu = (opp == kSeatUS) ? reg_sums[0].us_status : reg_sums[0].ussr_status;
    if (cid == ts::card_ids::EUROPE_SCORING) {
      f[44] = (opp_eu == ts::RegionalStatus::CONTROL) ? 1.0f : 0.0f;
    }
    if (cid == ts::card_ids::THE_CHINA_CARD) {
      f[45] = (d.china_card_holder == static_cast<std::int8_t>(opp_ts))
                  ? 1.0f
                  : ((d.china_card_holder == static_cast<std::int8_t>(me_ts)) ? -1.0f : 0.0f);
    }
    f[46] = (cid == ts::card_ids::UN_INTERVENTION) ? 1.0f : 0.0f;
    f[47] = (cid == ts::card_ids::DEFECTORS || cid == ts::card_ids::MISSILE_ENVY ||
             cid == ts::card_ids::GRAIN_SALES_TO_SOVIETS || cid == ts::card_ids::FIVE_YEAR_PLAN ||
             cid == ts::card_ids::LONE_GUNMAN || cid == ts::card_ids::CIA_CREATED)
                ? 1.0f
                : 0.0f;

    const bool excl_opp =
        trk.is_card_excluded_for(opp, idx) || (!info.is_scoring && info.ops > opp_cap);
    const bool excl_me =
        trk.is_card_excluded_for(me, idx) || (!info.is_scoring && info.ops > my_cap);
    const int trk_seen = trk.card_seen_count(idx);
    const int seen_c = (trk_seen > 0)
                           ? std::max(trk_seen, recent_seen_cnt[at(idx)])
                           : (recent_seen_cnt[at(idx)] +
                              ((pz == kPubZoneDiscard || pz == kPubZoneRemoved || pz == kPubZoneOngoing) ? 1 : 0));
    const int last_t = std::max(trk.card_last_turn_seen(idx), recent_last_turn[at(idx)]);
    f[48] = excl_opp ? 1.0f : 0.0f;
    f[49] = excl_me ? 1.0f : 0.0f;
    f[50] = std::min(1.0f, static_cast<float>(seen_c) / 3.0f);
    f[51] = (last_t > 0) ? (static_cast<float>(last_t) / 10.0f) : 0.0f;
    f[52] = (last_t > 0) ? std::clamp(static_cast<float>(static_cast<int>(d.turn) - last_t) / 10.0f, 0.0f, 1.0f)
                         : 1.0f;
    f[53] = std::min(1.0f, opp_focus_best);
    f[54] = std::min(1.0f, my_focus_best);
    f[55] = (d.last_play_meta[at(opp)][0] == cid) ? 1.0f : 0.0f;
    f[56] = (d.last_play_meta[at(me)][0] == cid) ? 1.0f : 0.0f;
    f[57] = public_ctx_has_pending_or_resolving(d, cid) ? 1.0f : 0.0f;
    f[58] = (d.headline_public_card[at(opp)] == cid || d.headline_public_card[at(me)] == cid) ? 1.0f : 0.0f;
    f[59] = (d.forced_card_id == cid) ? 1.0f : 0.0f;
    f[60] = (pool.mask[at(idx)] == 1) ? raw_base_p : 0.0f;
    f[61] = constrained_prior[at(idx)];
    f[62] = bsum.opp_hold_prob[at(idx)];
    f[63] = 1.0f;

    // 64..95: Rich dynamic & tournament behavioral features.
    const bool can_trig_opp = ts::CardHandlers::can_trigger_event(pub_board, cid, opp_ts);
    const bool has_eff_opp = ts::CardHandlers::event_has_effect(pub_board, cid, opp_ts);
    const bool can_trig_me = ts::CardHandlers::can_trigger_event(pub_board, cid, me_ts);
    const int eff_opp_max_reg = static_cast<int>(ts::Operations::grant_ops_for_card(pub_board, cid, opp_ts));
    const int eff_me_max_reg = static_cast<int>(ts::Operations::grant_ops_for_card(pub_board, cid, me_ts));
    f[64] = (pool.mask[at(idx)] == 1 && !excl_opp) ? 1.0f : 0.0f;
    f[65] = can_trig_opp ? 1.0f : 0.0f;
    f[66] = has_eff_opp ? 1.0f : 0.0f;
    f[67] = can_trig_me ? 1.0f : 0.0f;
    f[68] = static_cast<float>(eff_opp_max_reg) / 6.0f;
    f[69] = static_cast<float>(eff_me_max_reg) / 6.0f;
    f[70] = (cid != ts::card_ids::THE_CHINA_CARD && cid != ts::card_ids::UN_INTERVENTION &&
             !(opp_owes_envy && cid == ts::card_ids::MISSILE_ENVY))
                ? 1.0f
                : 0.0f;
    f[71] = (!info.is_scoring && eff_opp >= 2) ? 1.0f : 0.0f;
    f[72] = (!info.is_scoring && eff_opp >= 3) ? 1.0f : 0.0f;
    f[73] = std::clamp(live_me_delta / 10.0f, -1.5f, 1.5f);
    f[74] = info.is_war_card ? compute_live_war_win_prob(pub_board, cid, opp_ts) : 0.0f;
    const int soft_3op = trk.declined_3op_signal(opp);
    f[75] = (soft_3op > 0 && !info.is_scoring && eff_opp >= 3 && pool.mask[at(idx)] == 1)
                ? (soft_3op >= 2 ? 1.0f : 0.5f)
                : 0.0f;
    f[76] = std::min(1.0f, opp_prev_focus_best);
    f[77] = std::min(1.0f, opp_inf_best);
    f[78] = std::min(1.0f, opp_coup_best);
    f[79] = std::min(1.0f, opp_realign_best);
    const int last_use_code = std::clamp(trk.card_last_use(idx), 0, 6);
    f[80 + last_use_code] = 1.0f;
    f[87] = info.one_time ? 1.0f : 0.0f;
    if (cid == ts::card_ids::EUROPE_SCORING) {
      f[88] = (opp_eu == ts::RegionalStatus::CONTROL)
                  ? 1.0f
                  : ((opp_eu == ts::RegionalStatus::DOMINATION) ? 0.5f : 0.0f);
    }
    f[89] = (info.is_scoring && pool.mask[at(idx)] == 1 && d.hand_count[at(opp)] > 0)
                ? std::clamp(static_cast<float>(trk.held_over_count(opp)) /
                                 static_cast<float>(d.hand_count[at(opp)]),
                             0.0f, 1.0f)
                : 0.0f;
    f[90] = (opp == kSeatUS && info.is_war_card &&
             (eff_bits & ts::effect_bits::FLOWER_POWER_ACTIVE) &&
             !(eff_bits & ts::effect_bits::EVIL_EMPIRE_PLAYED) && can_trig_opp)
                ? 1.0f
                : 0.0f;
    f[91] = (pz == my_known || d.headline_public_card[at(me)] == cid ||
             (cid == ts::card_ids::THE_CHINA_CARD &&
              d.china_card_holder == static_cast<std::int8_t>(me_ts)))
                ? 1.0f
                : 0.0f;

    // 92: Unseen Holdover / Cross-Turn Reshuffle Burial Tell.
    const bool era_live_2t =
        (info.era == ts::WarEra::EARLY && d.turn >= 3) ||
        (info.era == ts::WarEra::MID && d.turn >= 6);
    const int opp_held = trk.held_over_count(opp);
    if (pool.mask[at(idx)] == 1 && !info.is_scoring && era_live_2t && seen_c == 0 && opp_held > 0) {
      const float hold_w = std::min(1.0f, static_cast<float>(opp_held) / 2.0f);
      const float pain_w = (info.side == me_ts || suicide_defcon2) ? 1.0f : 0.4f;
      f[92] = hold_w * pain_w;
    }

    // 93: Regional Scoring Positive Tell (Non-BG Domination Unlock while holding >=1 BG).
    // 94: Regional Scoring Negative Tell (Neglected Domination Opportunity).
    float non_bg_unlock_tell = 0.0f;
    float neglected_dom_tell = 0.0f;
    auto eval_reg_tells = [&](int r) {
      if (r < 0 || r >= kNumRegionTokens) return;
      const int opp_bgs =
          (r < kNumRegions)
              ? ((opp == kSeatUS) ? reg_sums[at(r)].us_battlegrounds : reg_sums[at(r)].ussr_battlegrounds)
              : ((thai_ctrl == opp_ts) ? 1 : 0);
      const int nbg = trk.non_bg_inf_this_turn(opp, r);
      if (nbg > 0 && opp_bgs >= 1) {
        const float s = info.is_scoring ? 1.0f : (0.5f * std::min(1.0f, static_cast<float>(nbg) / 2.0f));
        non_bg_unlock_tell = std::max(non_bg_unlock_tell, s);
      }
      const int neg = trk.ar_played_elsewhere_while_dominating(opp, r);
      if (neg > 0) {
        const float raw_neg = std::min(1.0f, static_cast<float>(neg) / 3.0f);
        neglected_dom_tell = std::max(neglected_dom_tell, info.is_scoring ? raw_neg : (0.5f * raw_neg));
      }
    };
    if (info.is_scoring) {
      eval_reg_tells(meta.primary_region);
    } else {
      for (int r = 0; r < kNumRegionTokens; ++r) {
        if ((meta.region_mask & static_cast<std::uint8_t>(1u << r)) != 0) eval_reg_tells(r);
      }
    }
    f[93] = non_bg_unlock_tell;
    f[94] = neglected_dom_tell;

    // 95: Mid-Turn Non-Asia China Card / Space-Exhausted-at-DEFCON2 Hand-Choke Tell.
    f[95] = (opp_hand_choke && (suicide_defcon2 || info.side == me_ts)) ? 1.0f : 0.0f;
  }

  // Token 110: Global / deck / DEFCON / clock / reshuffle / unseen-pool histogram context.
  {
    float* g = out->data() + 110 * kTokenDim;
    const int turn = std::clamp<int>(d.turn, 1, 10);
    const int max_ars = std::max(action_rounds_this_turn_pub(pub_board, me),
                                 action_rounds_this_turn_pub(pub_board, opp));
    g[0] = static_cast<float>(turn) / 10.0f;
    g[1] = (turn <= 3) ? 1.0f : 0.0f;
    g[2] = (turn >= 4 && turn <= 7) ? 1.0f : 0.0f;
    g[3] = (turn >= 8) ? 1.0f : 0.0f;
    g[4] = static_cast<float>(d.action_round) / 8.0f;
    g[5] = static_cast<float>(std::max(0, max_ars - static_cast<int>(d.action_round))) / 8.0f;
    const int ph = std::clamp<int>(d.current_phase, 0, 6);
    g[6 + ph] = 1.0f;
    g[13] = (d.current_player == me) ? 1.0f : 0.0f;
    g[14] = (d.phasing_player == static_cast<std::int8_t>(me_ts))
                ? 1.0f
                : ((d.phasing_player == static_cast<std::int8_t>(opp_ts)) ? -1.0f : 0.0f);
    const float my_vp = static_cast<float>(me == kSeatUS ? d.victory_points : -d.victory_points);
    g[15] = std::clamp(my_vp / 20.0f, -1.0f, 1.0f);
    g[16] = static_cast<float>(std::clamp<int>(d.defcon, 1, 5) - 1) / 4.0f;
    if (d.defcon >= 2 && d.defcon <= 5) g[17 + (d.defcon - 2)] = 1.0f;
    g[21] = (d.defcon_dropped_to_2 != 0) ? 1.0f : 0.0f;
    g[22] = static_cast<float>(pool.count) / 60.0f;
    g[23] = static_cast<float>(d.draw_deck_count) / 60.0f;
    g[24] = static_cast<float>(d.hand_count[at(opp)]) / 10.0f;
    g[25] = static_cast<float>(opp_unknown) / 10.0f;
    g[26] = static_cast<float>(d.hand_count[at(me)]) / 10.0f;
    g[27] = static_cast<float>(d.unknown_hand_count[at(me)]) / 10.0f;
    g[28] = static_cast<float>(d.tehran_peek_count) / 5.0f;
    g[29] = static_cast<float>(count_public_zone(d, kPubZoneDiscard)) / 60.0f;
    g[30] = static_cast<float>(count_public_zone(d, kPubZoneRemoved)) / 60.0f;
    g[31] = static_cast<float>(count_public_zone(d, kPubZoneOngoing)) / 20.0f;
    g[32] = static_cast<float>(unseen_scoring_cnt) / 7.0f;
    g[33] = static_cast<float>(discard_scoring_cnt) / 7.0f;
    g[34] = (d.draw_deck_count < 16) ? 1.0f : 0.0f;
    g[35] = (turn == 3 || turn == 7) ? 1.0f : 0.0f;
    for (int r = 0; r < kNumRegionTokens; ++r) {
      g[36 + r] = (pool.mask[at(kRegionScoringCards[at(r)] - 1)] == 1) ? 1.0f : 0.0f;
    }
    g[43] = static_cast<float>(d.headline_stage) / 3.0f;
    g[44] = static_cast<float>(d.headline_picked[at(opp)]);
    g[45] = static_cast<float>(d.headline_picked[at(me)]);
    g[46] = (d.china_card_holder == static_cast<std::int8_t>(opp_ts))
                ? 1.0f
                : ((d.china_card_holder == static_cast<std::int8_t>(me_ts)) ? -1.0f : 0.0f);
    g[47] = static_cast<float>(d.china_card_playable);
    g[48] = (me == kSeatUS) ? 1.0f : 0.0f;
    g[49] = (me == kSeatUSSR) ? 1.0f : 0.0f;
    const int top_d = std::clamp<int>(d.ctx_stack_depth, 0, kCtxDepthMax - 1);
    g[50] = static_cast<float>(top_d) / static_cast<float>(kCtxDepthMax);
    const int dt = std::clamp<int>(d.ctx_scalars[at(top_d)][1], 0, 7);
    g[51 + dt] = 1.0f;
    g[59] = (turn >= 8 && d.defcon == 2 && std::abs(static_cast<int>(d.victory_points)) >= 7) ? 1.0f : 0.0f;
    g[60] = bsum.used_neural_posterior ? 1.0f : 0.0f;
    g[61] = std::min(1.0f, bsum.opp_expected_scoring / 3.0f);
    g[62] = std::min(1.0f, bsum.opp_expected_high_ops / 5.0f);
    g[63] = bsum.opp_wargames_prob;

    // 64..95: Unseen-pool composition histograms, reshuffle clock, and global effect_bits.
    g[64] = static_cast<float>(unseen_ops_cnt[0]) / 30.0f;
    g[65] = static_cast<float>(unseen_ops_cnt[1]) / 30.0f;
    g[66] = static_cast<float>(unseen_ops_cnt[2]) / 30.0f;
    g[67] = static_cast<float>(unseen_ops_cnt[3]) / 20.0f;
    g[68] = static_cast<float>(unseen_me_cnt) / 40.0f;
    g[69] = static_cast<float>(unseen_opp_cnt) / 40.0f;
    g[70] = static_cast<float>(unseen_neutral_cnt) / 30.0f;
    g[71] = static_cast<float>(unseen_defcon_dropper_cnt) / 12.0f;
    g[72] = static_cast<float>(unseen_war_cnt) / 5.0f;
    g[73] = static_cast<float>(unseen_hand_disruptor_cnt) / 13.0f;
    g[74] = static_cast<float>(unseen_one_time_cnt) / 60.0f;
    g[75] = static_cast<float>(unseen_era_cnt[0]) / 35.0f;
    g[76] = static_cast<float>(unseen_era_cnt[1]) / 45.0f;
    g[77] = static_cast<float>(unseen_era_cnt[2]) / 25.0f;
    g[78] = static_cast<float>(discard_high_ops_cnt) / 30.0f;
    g[79] = (turn <= 3) ? 1.0f : 0.0f;
    g[80] = (turn <= 7) ? 1.0f : 0.0f;
    g[81] = (pool.count > 0) ? (static_cast<float>(unseen_scoring_cnt) / static_cast<float>(pool.count)) : 0.0f;
    g[82] = static_cast<float>(unseen_eff_opp_cnt[0]) / 30.0f;
    g[83] = static_cast<float>(unseen_eff_opp_cnt[1]) / 30.0f;
    g[84] = static_cast<float>(unseen_eff_opp_cnt[2]) / 30.0f;
    g[85] = static_cast<float>(unseen_eff_opp_cnt[3]) / 20.0f;
    g[86] = (eff_bits & ts::effect_bits::YURI_AND_SAMANTHA_ACTIVE) ? 1.0f : 0.0f;
    g[87] = (eff_bits & ts::effect_bits::IRAN_CONTRA_ACTIVE) ? 1.0f : 0.0f;
    g[88] = (eff_bits & ts::effect_bits::U2_INCIDENT_ACTIVE) ? 1.0f : 0.0f;
    g[89] = (eff_bits & ts::effect_bits::CAMP_DAVID_PLAYED) ? 1.0f : 0.0f;
    g[90] = (eff_bits & ts::effect_bits::IRON_LADY_PLAYED) ? 1.0f : 0.0f;
    g[91] = (eff_bits & ts::effect_bits::AWACS_PLAYED) ? 1.0f : 0.0f;
    g[92] = (eff_bits & ts::effect_bits::EVIL_EMPIRE_PLAYED) ? 1.0f : 0.0f;
    g[93] = (eff_bits & ts::effect_bits::JOHN_PAUL_II_PLAYED) ? 1.0f : 0.0f;
    g[94] = ((eff_bits & ts::effect_bits::FLOWER_POWER_ACTIVE) &&
             !(eff_bits & ts::effect_bits::EVIL_EMPIRE_PLAYED))
                ? 1.0f
                : 0.0f;
    g[95] = (eff_bits & ts::effect_bits::CHERNOBYL_ACTIVE)
                ? (1.0f + static_cast<float>((eff_bits & ts::effect_bits::CHERNOBYL_REGION_MASK) >>
                                             ts::effect_bits::CHERNOBYL_REGION_SHIFT)) /
                      7.0f
                : 0.0f;
  }

  // Tokens 111..112: Opponent (111) & Observer (112) regional posture, tracks, behavioral tells, and flags.
  std::array<int, kNumRegions> total_bgs_reg{};
  int se_asia_us_cnt = 0;
  int se_asia_ussr_cnt = 0;
  for (int c = 0; c < kNumCountries; ++c) {
    const auto& ci = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    const bool is_bg = ci.battleground ||
                       (c == ts::countries::TAIWAN &&
                        (eff_bits & ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE) != 0);
    if (is_bg && static_cast<int>(ci.region) < kNumRegions) {
      total_bgs_reg[at(static_cast<int>(ci.region))]++;
    }
    if (ci.in_southeast_asia) {
      const ts::Player ctrl = ts::Scoring::get_country_control(pub_board, static_cast<std::uint8_t>(c));
      if (ctrl == ts::Player::US) se_asia_us_cnt++;
      else if (ctrl == ts::Player::USSR) se_asia_ussr_cnt++;
    }
  }
  const std::array<int, kNumPlayers> rem_ars_both = {
      remaining_ars_for_seat(d, pub_board, kSeatUS),
      remaining_ars_for_seat(d, pub_board, kSeatUSSR)};

  for (int slot = 0; slot < 2; ++slot) {
    const int seat = (slot == 0) ? opp : me;
    const ts::Player sp = seat_to_ts_player(seat);
    const auto& reg_vp = (seat == opp) ? opp_reg_vp : me_reg_vp;
    float* p = out->data() + (111 + slot) * kTokenDim;

    const int mil = (seat == kSeatUS) ? static_cast<int>(d.us_mil_ops) : static_cast<int>(d.ussr_mil_ops);
    const int sp_trk = (seat == kSeatUS) ? static_cast<int>(d.us_space_track) : static_cast<int>(d.ussr_space_track);
    const std::uint64_t sp1 = (seat == kSeatUS) ? ts::effect_bits::SPACE_US_ATTEMPT_1 : ts::effect_bits::SPACE_USSR_ATTEMPT_1;
    const std::uint64_t sp2 = (seat == kSeatUS) ? ts::effect_bits::SPACE_US_ATTEMPT_2 : ts::effect_bits::SPACE_USSR_ATTEMPT_2;
    const int sp_used = ((eff_bits & sp1) ? 1 : 0) + ((eff_bits & sp2) ? 1 : 0);
    const int sp_cap = ts::SpaceRace::has_animal_in_space(pub_board, sp) ? 2 : 1;

    p[0] = static_cast<float>(d.hand_count[at(seat)]) / 10.0f;
    p[1] = static_cast<float>(d.unknown_hand_count[at(seat)]) / 10.0f;
    p[2] = static_cast<float>(mil) / 5.0f;
    p[3] = static_cast<float>(std::max(0, static_cast<int>(d.defcon) - mil)) / 5.0f;
    p[4] = static_cast<float>(sp_trk) / 8.0f;
    p[5] = static_cast<float>(sp_used) / 2.0f;
    p[6] = static_cast<float>(std::max(0, sp_cap - sp_used)) / 2.0f;
    p[7] = ts::SpaceRace::has_man_in_earth_orbit(pub_board, sp) ? 1.0f : 0.0f;
    p[8] = ts::SpaceRace::has_eagle_bear_landed(pub_board, sp) ? 1.0f : 0.0f;
    p[9] = ts::SpaceRace::has_space_station_ar8(pub_board, sp) ? 1.0f : 0.0f;
    p[10] = std::min(1.0f, static_cast<float>(trk.held_over_count(seat)) / 4.0f);
    p[11] = static_cast<float>(trk.max_ops_cap_for(seat)) / 5.0f;
    p[12] = std::min(1.0f, static_cast<float>(trk.space_disposals_era(seat)) / 6.0f);
    p[13] = (d.forced_card_player == static_cast<std::int8_t>(sp) &&
             d.forced_card_id == ts::card_ids::MISSILE_ENVY)
                ? 1.0f
                : 0.0f;
    p[14] = ((seat == kSeatUS && (eff_bits & ts::effect_bits::QUAGMIRE_ACTIVE)) ||
             (seat == kSeatUSSR && (eff_bits & ts::effect_bits::BEAR_TRAP_ACTIVE)))
                ? 1.0f
                : 0.0f;
    p[15] = ((seat == kSeatUS && (eff_bits & ts::effect_bits::PURGE_US_ACTIVE)) ||
             (seat == kSeatUSSR && (eff_bits & ts::effect_bits::PURGE_USSR_ACTIVE)))
                ? 1.0f
                : 0.0f;
    p[16] = ((seat == kSeatUS && (eff_bits & ts::effect_bits::CONTAINMENT_ACTIVE)) ||
             (seat == kSeatUSSR && (eff_bits & ts::effect_bits::BREZHNEV_DOCTRINE_ACTIVE)))
                ? 1.0f
                : 0.0f;
    p[17] = ((seat == kSeatUS && (eff_bits & ts::effect_bits::CMC_ACTIVE_USSR)) ||
             (seat == kSeatUSSR && (eff_bits & ts::effect_bits::CMC_ACTIVE_US)))
                ? 1.0f
                : 0.0f;
    p[18] = (seat == kSeatUS && (eff_bits & ts::effect_bits::WE_WILL_BURY_YOU_PENDING)) ? 1.0f : 0.0f;
    p[19] = (seat == kSeatUS && (eff_bits & ts::effect_bits::NORTH_SEA_OIL_ACTIVE)) ? 1.0f : 0.0f;
    p[20] = (seat == kSeatUS && (eff_bits & ts::effect_bits::ALDRICH_AMES_ACTIVE)) ? 1.0f : 0.0f;
    p[21] = (seat == kSeatUSSR && (eff_bits & ts::effect_bits::CHERNOBYL_ACTIVE)) ? 1.0f : 0.0f;

    for (int r = 0; r < kNumRegionTokens; ++r) {
      p[22 + r] = std::clamp(reg_vp[at(r)] / 10.0f, -1.5f, 1.5f);
      p[43 + r] = std::min(1.0f, static_cast<float>(trk.region_moves_this_turn(seat, r)) / 4.0f);
    }
    for (int r = 0; r < kNumRegions; ++r) {
      const auto st = (seat == kSeatUS) ? reg_sums[at(r)].us_status : reg_sums[at(r)].ussr_status;
      const int bgs = (seat == kSeatUS) ? reg_sums[at(r)].us_battlegrounds : reg_sums[at(r)].ussr_battlegrounds_scored;
      p[29 + r] = static_cast<float>(static_cast<int>(st)) / 3.0f;
      p[36 + r] = (total_bgs_reg[at(r)] > 0)
                      ? (static_cast<float>(bgs) / static_cast<float>(total_bgs_reg[at(r)]))
                      : 0.0f;
    }
    p[35] = static_cast<float>(seat == kSeatUS ? se_asia_us_cnt : se_asia_ussr_cnt) / 7.0f;
    p[42] = (thai_ctrl == sp) ? 1.0f : 0.0f;

    const int lp_cid = static_cast<int>(d.last_play_meta[at(seat)][0]);
    if (lp_cid >= 1 && lp_cid <= kNumCards) {
      p[50] = static_cast<float>(ts::CardData::get_card(static_cast<std::uint8_t>(lp_cid)).ops) / 4.0f;
      const int u = std::clamp<int>(d.last_play_meta[at(seat)][1], 0, 6);
      p[51 + u] = 1.0f;
    }
    p[58] = (slot == 0) ? 1.0f : 0.0f;
    p[59] = (slot == 1) ? 1.0f : 0.0f;

    // 60..95: Tournament behavioral tells, AR parity, regional Inf/Coup/Realign posture, & ongoing flags.
    p[60] = (trk.ar1_skipped_bg_coup(seat) != 0) ? 1.0f : 0.0f;
    p[61] = std::min(1.0f, static_cast<float>(trk.voluntary_defcon2_drop(seat)) / 3.0f);
    p[62] = std::min(1.0f, static_cast<float>(trk.space_ops_tier_count(seat, 0)) / 4.0f);
    p[63] = std::min(1.0f, static_cast<float>(trk.space_ops_tier_count(seat, 1)) / 4.0f);
    p[64] = std::min(1.0f, static_cast<float>(trk.space_ops_tier_count(seat, 2)) / 4.0f);
    p[65] = static_cast<float>(trk.last_space_ops(seat)) / 4.0f;
    p[66] = std::min(1.0f, static_cast<float>(trk.china_hoard_turns(seat)) / 5.0f);
    const int rem_ars_s = rem_ars_both[at(seat)];
    const int rem_ars_o = rem_ars_both[at(1 - seat)];
    p[67] = static_cast<float>(rem_ars_s) / 8.0f;
    p[68] = std::clamp(static_cast<float>(static_cast<int>(d.hand_count[at(seat)]) - rem_ars_s) / 5.0f,
                       -1.0f, 1.0f);
    p[69] = std::min(1.0f, static_cast<float>(trk.cards_dealt_this_turn(seat)) / 9.0f);
    p[70] = (rem_ars_s > rem_ars_o) ? 1.0f : 0.0f;
    const int d3 = trk.declined_3op_signal(seat);
    p[71] = (d3 >= 2) ? 1.0f : ((d3 == 1) ? 0.5f : 0.0f);
    p[72] = (trk.trap_no_2op_proven(seat) != 0) ? 1.0f : 0.0f;
    p[73] = static_cast<float>(trk.soft_max_ops_cap_for(seat)) / 5.0f;
    int sum_inf = 0;
    int sum_coup = 0;
    int sum_real = 0;
    for (int r = 0; r < kNumRegionTokens; ++r) {
      p[74 + r] = std::min(1.0f, static_cast<float>(trk.prev_region_moves(seat, r)) / 4.0f);
      const int inf_r = trk.region_inf_this_turn(seat, r);
      const int coup_r = trk.region_coup_this_turn(seat, r);
      const int real_r = trk.region_realign_this_turn(seat, r);
      sum_inf += inf_r;
      sum_coup += coup_r;
      sum_real += real_r;
      p[81 + r] = std::clamp(static_cast<float>(inf_r - coup_r - real_r) / 4.0f, -1.0f, 1.0f);
    }
    p[88] = std::min(1.0f, static_cast<float>(sum_inf) / 8.0f);
    p[89] = std::min(1.0f, static_cast<float>(sum_coup) / 4.0f);
    p[90] = std::min(1.0f, static_cast<float>(sum_real) / 4.0f);
    p[91] = ((seat == kSeatUSSR && (eff_bits & ts::effect_bits::VIETNAM_REVOLTS_ACTIVE)) ||
             (seat == kSeatUS && (eff_bits & ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE)))
                ? 1.0f
                : 0.0f;
    p[92] = (eff_bits & ts::effect_bits::THE_REFORMER_PLAYED) ? 1.0f : 0.0f;
    p[93] = (eff_bits & ts::effect_bits::US_JAPAN_PACT_ACTIVE) ? 1.0f : 0.0f;
    p[94] = (eff_bits & ts::effect_bits::SHUTTLE_DIPLOMACY_ACTIVE) ? 1.0f : 0.0f;
    p[95] = (eff_bits & ts::effect_bits::NATO_ACTIVE) ? 1.0f : 0.0f;
  }

  // Tokens 113..127: Up to 15 recent public tactical events (newest first).
  const int n_ev = std::min(trk.recent_count(), TwilightStruggleBeliefTracker::kMaxRecentEvents);
  for (int e = 0; e < n_ev; ++e) {
    const auto& ev = trk.recent_event(n_ev - 1 - e);
    float* h = out->data() + (113 + e) * kTokenDim;
    const int k = std::clamp(ev.kind, 0, 9);
    h[k] = 1.0f;
    h[10] = (ev.actor == opp) ? 1.0f : 0.0f;
    h[11] = (ev.actor == me) ? 1.0f : 0.0f;
    h[12] = static_cast<float>(std::clamp(ev.turn, 1, 10)) / 10.0f;
    h[13] = std::clamp(static_cast<float>(static_cast<int>(d.turn) - ev.turn) / 10.0f, 0.0f, 1.0f);
    h[14] = static_cast<float>(std::clamp(ev.ar, 0, 8)) / 8.0f;
    if (ev.card_id >= 1 && ev.card_id <= kNumCards) {
      const auto cid = static_cast<std::uint8_t>(ev.card_id);
      const auto& info = ts::CardData::get_card(cid);
      const auto& meta = card_strategic_meta(cid);
      h[15] = 1.0f;
      h[16] = static_cast<float>(ev.card_id) / static_cast<float>(kNumCards);
      h[17] = static_cast<float>(info.ops) / 4.0f;
      if (info.side == me_ts) h[18] = 1.0f;
      else if (info.side == opp_ts) h[19] = 1.0f;
      else h[20] = 1.0f;
      h[21 + std::clamp(static_cast<int>(info.era), 0, 2)] = 1.0f;
      h[24] = info.is_scoring ? 1.0f : 0.0f;
      h[25] = info.one_time ? 1.0f : 0.0f;
      for (int r = 0; r < kNumRegionTokens; ++r) {
        if ((meta.region_mask & static_cast<std::uint8_t>(1u << r)) != 0) h[33 + r] = 1.0f;
      }
      h[44] = info.is_war_card ? 1.0f : 0.0f;
      h[45] = meta.defcon_dropper ? 1.0f : 0.0f;
      h[46] = meta.hand_disruptor ? 1.0f : 0.0f;
    }
    if (ev.region >= 0 && ev.region < kNumRegionTokens) h[26 + ev.region] = 1.0f;
    h[40] = std::clamp(static_cast<float>(ev.aux_val) / 10.0f, -1.5f, 1.5f);
    h[41] = static_cast<float>(std::clamp(ev.defcon_after, 1, 5) - 1) / 4.0f;
    h[42] = static_cast<float>(TwilightStruggleBeliefTracker::kMaxRecentEvents - e) /
            static_cast<float>(TwilightStruggleBeliefTracker::kMaxRecentEvents);
    h[43] = 1.0f;
    if (ev.subkind >= 1 && ev.subkind <= 9) h[46 + ev.subkind] = 1.0f;
    h[56] = (ev.was_non_bg_target != 0) ? 1.0f : 0.0f;
    h[57] = (ev.was_china_choke_play != 0) ? 1.0f : 0.0f;
    h[58] = (ev.defcon_after == 2 && (ev.space_exhausted_mask & (1 << opp)) != 0) ? 1.0f : 0.0f;
    h[59] = (ev.actor == opp && (ev.dom_unscored_seats & (1 << opp)) != 0) ? 1.0f : 0.0f;
    h[60] = (ev.actor == opp && ev.was_non_bg_target != 0) ? 1.0f : 0.0f;
    h[61] = ((ev.dom_unscored_seats & (1 << opp)) != 0) ? 1.0f : 0.0f;
  }
}

void TwilightStruggleBeliefLabelExtractor::extract(
    const board_ai::IGameState& truth_state, int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining,
    std::vector<int>* out_alive) const {
  if (out_alive) *out_alive = {1};
  if (observer < 0 || observer >= kNumPlayers) {
    if (out_remaining) out_remaining->assign(kNumCards, 0);
    if (out_hand_counts) *out_hand_counts = {std::vector<int>(kNumCards, 0)};
    return;
  }
  const auto& d = static_cast<const TwilightStruggleState&>(truth_state).data;
  const int opp = 1 - observer;
  const UnseenPool pool = collect_unseen_pool(d, observer);
  if (out_remaining) {
    out_remaining->assign(pool.mask.begin(), pool.mask.end());
  }
  if (out_hand_counts) {
    out_hand_counts->assign(1, std::vector<int>(kNumCards, 0));
    for (int idx = 0; idx < kNumCards; ++idx) {
      (*out_hand_counts)[0][at(idx)] =
          (d.hand_secret[at(opp)][at(idx)] == 1 && pool.mask[at(idx)] == 1) ? 1 : 0;
    }
  }
}

}  // namespace board_ai::twilightstruggle
