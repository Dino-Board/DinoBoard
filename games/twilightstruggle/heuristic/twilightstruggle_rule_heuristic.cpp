#include "twilightstruggle_rule_heuristic.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../twilightstruggle_state.h"

namespace board_ai::twilightstruggle {

namespace {

bool is_defcon_suicide_card(std::uint8_t cid, ts::Player me, int defcon) noexcept {
  if (defcon > 2) return false;
  using namespace ts::card_ids;
  if (cid == DUCK_AND_COVER || cid == WE_WILL_BURY_YOU || cid == SOVIETS_SHOOT_DOWN_KAL_007) {
    return true;
  }
  if (me == ts::Player::USSR &&
      (cid == CIA_CREATED || cid == GRAIN_SALES || cid == MISSILE_ENVY)) {
    return true;
  }
  if (me == ts::Player::US && (cid == LONE_GUNMAN || cid == MISSILE_ENVY)) {
    return true;
  }
  return false;
}

int region_scoring_card_delta_for(const ts::GameState& core, std::uint8_t cid,
                                  ts::Player me) noexcept {
  using namespace ts::card_ids;
  ts::Region reg = ts::Region::NONE_REGION;
  if (cid == ASIA_SCORING) reg = ts::Region::ASIA;
  else if (cid == EUROPE_SCORING) reg = ts::Region::EUROPE;
  else if (cid == MIDDLE_EAST_SCORING) reg = ts::Region::MIDDLE_EAST;
  else if (cid == CENTRAL_AMERICA_SCORING) reg = ts::Region::CENTRAL_AMERICA;
  else if (cid == SOUTH_AMERICA_SCORING) reg = ts::Region::SOUTH_AMERICA;
  else if (cid == AFRICA_SCORING) reg = ts::Region::AFRICA;
  else if (cid == SE_ASIA_SCORING) {
    int delta = 0;
    for (std::uint8_t c = 0; c < 84; ++c) {
      const auto& info = ts::MapData::get_country(c);
      if (!info.in_southeast_asia) continue;
      const ts::Player ctrl = ts::Scoring::get_country_control(core, c);
      const int pts = (c == ts::countries::THAILAND) ? 2 : 1;
      if (ctrl == ts::Player::US) delta += pts;
      else if (ctrl == ts::Player::USSR) delta -= pts;
    }
    return (me == ts::Player::US) ? delta : -delta;
  }
  if (reg == ts::Region::NONE_REGION) return 0;
  const auto sum = ts::Scoring::evaluate_region(core, reg, false);
  if (reg == ts::Region::EUROPE) {
    if (sum.us_status == ts::RegionalStatus::CONTROL) return (me == ts::Player::US) ? 100 : -100;
    if (sum.ussr_status == ts::RegionalStatus::CONTROL) return (me == ts::Player::USSR) ? 100 : -100;
  }
  return (me == ts::Player::US) ? sum.net_delta : -sum.net_delta;
}

float score_country_placement(const ts::GameState& core, ts::Player me, std::uint8_t cid) noexcept {
  if (cid >= 84) return 0.0f;
  const auto& info = ts::MapData::get_country(cid);
  const ts::Player opp = ts::get_opponent(me);
  const int my_inf = core.countries[cid].get_influence(me);
  const int opp_inf = core.countries[cid].get_influence(opp);
  const int stab = info.stability;

  if (core.current_phase == ts::Phase::SETUP) {
    if (me == ts::Player::USSR) {
      if (cid == ts::countries::EAST_GERMANY && my_inf < 4) return 40.0f;
      if (cid == ts::countries::POLAND && my_inf < 4) return 38.0f;
      if (cid == ts::countries::YUGOSLAVIA && my_inf < 1) return 30.0f;
      if (cid == ts::countries::AUSTRIA && my_inf < 1) return 24.0f;
    } else {
      if (cid == ts::countries::WEST_GERMANY && my_inf < 4) return 42.0f;
      if (cid == ts::countries::ITALY && my_inf < 4) return 40.0f;
      if (cid == ts::countries::IRAN && my_inf < 2) return 34.0f;
      if (cid == ts::countries::FRANCE && my_inf < 1) return 22.0f;
    }
    return info.battleground ? 15.0f : 4.0f;
  }

  const int deficit = std::max({0, stab - my_inf, opp_inf + stab - my_inf});
  const int opp_deficit = std::max({0, stab - opp_inf, my_inf + stab - opp_inf});
  float score = info.battleground ? 12.0f : 3.0f;
  if (info.region == ts::Region::EUROPE || info.region == ts::Region::ASIA ||
      info.region == ts::Region::MIDDLE_EAST) {
    score += 2.0f;
  }
  if (deficit == 1) {
    score += info.battleground ? 24.0f : 8.0f;  // Immediate control completion
  } else if (deficit > 1 && deficit <= static_cast<int>(core.ctx().remaining_steps)) {
    score += info.battleground ? 15.0f : 5.0f;
  } else if (deficit == 0) {
    // Already controlled: discourage runaway overcontrol stacking
    const int over = (my_inf - opp_inf) - stab;
    score -= (over >= 1) ? (8.0f + 4.0f * static_cast<float>(over)) : 1.5f;
  }
  if (opp_deficit == 0 && info.battleground) {
    // Breaking enemy battleground control costs 2 Ops/point; worthwhile only with big budget
    score += (core.ctx().remaining_steps >= 3) ? 6.0f : -3.0f;
  }
  return score;
}

}  // namespace

board_ai::HeuristicResult TwilightStruggleRuleHeuristic::pick(
    board_ai::IGameState& masked_state, const board_ai::IBeliefTracker* /*tracker*/,
    const board_ai::IGameRules& rules, std::uint64_t rng_seed) const {
  board_ai::HeuristicResult res;
  res.actions = rules.legal_actions(masked_state);
  if (res.actions.empty()) return res;

  const auto& d = board_ai::checked_cast<TwilightStruggleState>(masked_state).data;
  const auto& core = d.core;
  const int me_seat = static_cast<int>(d.current_player);
  const ts::Player me = seat_to_ts_player(me_seat);
  const ts::Player opp = ts::get_opponent(me);
  const int my_vp = (me == ts::Player::US) ? d.victory_points : -d.victory_points;
  const auto& ctx = core.ctx();

  // Count visible scoring cards in my hand for mandatory play urgency
  int my_scoring_held = 0;
  for (int idx = 0; idx < kNumCards; ++idx) {
    const std::uint8_t cid = static_cast<std::uint8_t>(idx + 1);
    const bool in_my_hand =
        (d.hand_secret[me_seat][idx] == 1) ||
        (me_seat == kSeatUS && d.card_public_zone[idx] == kPubZoneHandUSKnown) ||
        (me_seat == kSeatUSSR && d.card_public_zone[idx] == kPubZoneHandUSSRKnown);
    if (in_my_hand && ts::CardData::is_scoring_card(cid)) my_scoring_held++;
  }
  const int total_ars = (d.turn <= 3) ? 6 : 7;
  const int rem_ars = std::max(1, total_ars - static_cast<int>(d.action_round) + 1);

  std::mt19937_64 jitter_rng;
  jitter_rng.seed(rng_seed ^ 0x9E3779B97F4A7C15ULL);
  std::uniform_real_distribution<float> jitter(0.0f, 0.05f);

  res.scores.assign(res.actions.size(), 0.0f);
  for (std::size_t k = 0; k < res.actions.size(); ++k) {
    const int a = res.actions[k];
    float sc = jitter(jitter_rng);

    if (a >= 0 && a < kNumCards) {
      const std::uint8_t cid = static_cast<std::uint8_t>(a + 1);
      const auto& cinfo = ts::CardData::get_card(cid);
      const int eff_ops = ts::Operations::get_effective_ops(core, cid, me);
      const bool suicide = is_defcon_suicide_card(cid, me, d.defcon);

      if (core.current_phase == ts::Phase::HEADLINE) {
        if (suicide) sc -= 120.0f;
        if (cinfo.is_scoring) {
          const int delta = region_scoring_card_delta_for(core, cid, me);
          sc += 6.0f + 2.5f * static_cast<float>(delta);
        } else if (cinfo.side == me || cinfo.side == ts::Player::NONE) {
          sc += 8.0f + 2.0f * static_cast<float>(cinfo.ops);
          if (cid == ts::card_ids::DEFECTORS && me == ts::Player::US) sc += 18.0f;
          if (cid == ts::card_ids::DE_STALINIZATION || cid == ts::card_ids::DECOLONIZATION ||
              cid == ts::card_ids::CONTAINMENT || cid == ts::card_ids::BREZHNEV_DOCTRINE ||
              cid == ts::card_ids::RED_SCARE_PURGE) {
            sc += 16.0f;
          }
        } else {
          sc -= 15.0f;
        }
      } else {
        // Action Round card selection / discard
        if (cinfo.is_scoring) {
          const int delta = region_scoring_card_delta_for(core, cid, me);
          sc += (my_scoring_held >= rem_ars) ? 90.0f : (8.0f + 2.2f * static_cast<float>(delta));
        } else if (suicide) {
          sc += ts::SpaceRace::can_attempt_space(core, me, cid) ? 18.0f : -80.0f;
        } else {
          sc += 3.5f * static_cast<float>(eff_ops);
          if (d.action_round == 1 && d.defcon > 2 && eff_ops >= 3) sc += 10.0f;
          if (cid == ts::card_ids::THE_CHINA_CARD && d.action_round < 6) sc -= 6.0f;
        }
      }
    } else if (a >= 110 && a <= 114) {
      // Resolution / OpMode choice
      const std::uint8_t card = (ctx.pending_op_card != 0) ? ctx.pending_op_card : ctx.resolving_card;
      const auto& cinfo = ts::CardData::get_card(card);
      const bool suicide = is_defcon_suicide_card(card, me, d.defcon);
      if (a == 110) {  // EVENT
        if (card == ts::card_ids::WARGAMES && d.defcon == 2) {
          sc += (my_vp >= 7) ? 500.0f : -500.0f;
        } else if (suicide && cinfo.side == opp) {
          sc -= 120.0f;
        } else if (cinfo.side == me) {
          sc += 14.0f;
        } else {
          sc += 6.0f;
        }
      } else if (a == 111) {  // SPACE
        sc += suicide ? 60.0f : (cinfo.side == opp ? 11.0f : 2.0f);
      } else if (a == 112) {  // OPS_INFLUENCE
        sc += suicide ? -90.0f : 12.0f;
      } else if (a == 113) {  // OPS_COUP
        if (suicide) {
          sc -= 90.0f;
        } else if (d.defcon > 2) {
          sc += 24.0f;
        } else {
          const int my_mil = (me == ts::Player::US) ? d.us_mil_ops : d.ussr_mil_ops;
          sc += (my_mil < d.defcon) ? 8.0f : 1.0f;
        }
      } else if (a == 114) {  // OPS_REALIGN
        sc += suicide ? -90.0f : ((d.defcon == 2) ? 7.0f : 3.0f);
      }
    } else if (a >= 116 && a < 116 + kNumCountries) {
      const std::uint8_t cid = static_cast<std::uint8_t>(a - 116);
      const auto& info = ts::MapData::get_country(cid);
      if (ctx.op_mode == ts::OpMode::COUP) {
        if (ts::Operations::coup_loses_game(core, me, cid)) {
          sc -= 500.0f;
        } else {
          const int opp_inf = core.countries[cid].get_influence(opp);
          sc += (info.battleground ? 35.0f : 4.0f) + 2.5f * static_cast<float>(opp_inf) +
                3.0f * static_cast<float>(4 - info.stability);
        }
      } else if (ctx.op_mode == ts::OpMode::REALIGN) {
        const int opp_inf = core.countries[cid].get_influence(opp);
        const int my_inf = core.countries[cid].get_influence(me);
        sc += (info.battleground ? 16.0f : 3.0f) + 2.0f * static_cast<float>(opp_inf - my_inf);
      } else {
        sc += score_country_placement(core, me, cid);
      }
    } else if (a == 208) {
      // CONFIRM_DONE: avoid stopping early when free influence placements remain
      sc += ctx.is_ops_influence_play() ? -15.0f : 1.0f;
    }

    res.scores[k] = sc;
  }

  return res;
}

}  // namespace board_ai::twilightstruggle
