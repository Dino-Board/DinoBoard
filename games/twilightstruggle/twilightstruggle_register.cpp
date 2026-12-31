#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../heuristic/random_heuristic.h"
#include "heuristic/twilightstruggle_rule_heuristic.h"
#include "twilightstruggle_belief.h"
#include "twilightstruggle_data.h"
#include "twilightstruggle_encoder.h"
#include "twilightstruggle_rules.h"
#include "twilightstruggle_state.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::twilightstruggle;

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

AnyMap serialize_twilightstruggle(const IGameState& state) {
  const auto& st = board_ai::checked_cast<TwilightStruggleState>(state);
  const auto& d = st.data;

  AnyMap out;
  out["game"] = std::any(std::string("twilightstruggle"));
  out["current_player"] = std::any(static_cast<int>(d.current_player));
  out["terminal"] = std::any(static_cast<int>(d.terminal));
  out["is_terminal"] = std::any(st.is_terminal());
  out["winner"] = std::any(static_cast<int>(d.winner));
  out["num_players"] = std::any(kNumPlayers);
  out["ply"] = std::any(static_cast<int>(d.ply));
  out["turn"] = std::any(static_cast<int>(d.turn));
  out["action_round"] = std::any(static_cast<int>(d.action_round));
  out["current_phase"] = std::any(static_cast<int>(d.current_phase));
  out["victory_points"] = std::any(static_cast<int>(d.victory_points));
  out["defcon"] = std::any(static_cast<int>(d.defcon));
  out["us_mil_ops"] = std::any(static_cast<int>(d.us_mil_ops));
  out["ussr_mil_ops"] = std::any(static_cast<int>(d.ussr_mil_ops));
  out["us_space_track"] = std::any(static_cast<int>(d.us_space_track));
  out["ussr_space_track"] = std::any(static_cast<int>(d.ussr_space_track));
  out["china_card_holder"] = std::any(static_cast<int>(d.china_card_holder));
  out["china_card_playable"] = std::any(static_cast<int>(d.china_card_playable));
  out["hand_counts"] = std::any(std::vector<int>{
      static_cast<int>(d.hand_count[kSeatUS]),
      static_cast<int>(d.hand_count[kSeatUSSR])});
  out["unknown_hand_counts"] = std::any(std::vector<int>{
      static_cast<int>(d.unknown_hand_count[kSeatUS]),
      static_cast<int>(d.unknown_hand_count[kSeatUSSR])});
  out["draw_deck_count"] = std::any(static_cast<int>(d.draw_deck_count));

  std::vector<int> countries_us(kNumCountries);
  std::vector<int> countries_ussr(kNumCountries);
  for (int i = 0; i < kNumCountries; ++i) {
    countries_us[at(i)] = static_cast<int>(d.countries_us[at(i)]);
    countries_ussr[at(i)] = static_cast<int>(d.countries_ussr[at(i)]);
  }
  out["countries_us"] = std::any(std::move(countries_us));
  out["countries_ussr"] = std::any(std::move(countries_ussr));

  std::vector<int> card_public_zone(kNumCards);
  std::vector<int> p0_hand_visible;
  std::vector<int> p1_hand_visible;
  p0_hand_visible.reserve(12);
  p1_hand_visible.reserve(12);

  // Perspective-safe: test `== 1` on hand_secret[p] so masked slots (kPlaceholderInt8 == -1)
  // never evaluate true, alongside public reveal zones kPubZoneHand*Known.
  for (int idx = 0; idx < kNumCards; ++idx) {
    const auto zone = static_cast<PublicCardZone>(d.card_public_zone[at(idx)]);
    card_public_zone[at(idx)] = static_cast<int>(zone);
    if (d.hand_secret[kSeatUS][at(idx)] == 1 || zone == kPubZoneHandUSKnown) {
      p0_hand_visible.push_back(idx + 1);
    }
    if (d.hand_secret[kSeatUSSR][at(idx)] == 1 || zone == kPubZoneHandUSSRKnown) {
      p1_hand_visible.push_back(idx + 1);
    }
  }
  out["card_public_zone"] = std::any(std::move(card_public_zone));
  out["p0_hand_visible"] = std::any(std::move(p0_hand_visible));
  out["p1_hand_visible"] = std::any(std::move(p1_hand_visible));

  static const std::string enc_layout = TwilightStruggleEncoder::layout_json();
  out["encoder_layout"] = std::any(enc_layout);
  return out;
}

AnyMap describe_twilightstruggle(ActionId action) {
  static constexpr std::array<const char*, 5> kResolutionNames = {
      "event", "space", "ops_influence", "ops_coup", "ops_realign"};
  static constexpr std::array<const char*, 5> kResolutionLabels = {
      "Trigger Event", "Space Race", "Ops: Influence", "Ops: Coup", "Ops: Realignment"};
  static constexpr std::array<const char*, kNumRegions> kRegionNames = {
      "Europe", "Asia", "Middle East", "Africa", "Central America", "South America"};

  AnyMap out;
  const int a = static_cast<int>(action);
  out["action_id"] = std::any(a);

  if (a >= 0 && a < kNumCards) {
    const int cid = a + 1;
    const auto& ci = ts::CardData::get_card(static_cast<std::uint8_t>(cid));
    out["type"] = std::any(std::string("card"));
    out["card_id"] = std::any(cid);
    out["ops"] = std::any(static_cast<int>(ci.ops));
    out["label"] = std::any(std::string(ci.name));
  } else if (a >= 110 && a < 115) {
    const int mode = a - 110;
    out["type"] = std::any(std::string("resolution_or_op_mode"));
    out["mode"] = std::any(std::string(kResolutionNames[at(mode)]));
    out["label"] = std::any(std::string(kResolutionLabels[at(mode)]));
  } else if (a == 115) {
    out["type"] = std::any(std::string("roll_die"));
    out["label"] = std::any(std::string("Roll Die"));
  } else if (a >= 116 && a < 200) {
    const int c = a - 116;
    const auto& cn = ts::MapData::get_country(static_cast<std::uint8_t>(c));
    out["type"] = std::any(std::string("country"));
    out["country_id"] = std::any(c);
    out["label"] = std::any(std::string(cn.name));
  } else if (a >= 200 && a < 208) {
    const int b = a - 200;
    out["type"] = std::any(std::string("branch"));
    out["branch"] = std::any(b);
    out["label"] = std::any(std::string("Branch ") + std::to_string(b));
  } else if (a == 208) {
    out["type"] = std::any(std::string("confirm_done"));
    out["label"] = std::any(std::string("Confirm / Done"));
  } else if (a >= 209 && a < 214) {
    const int val = (a - 209) + 1;
    out["type"] = std::any(std::string("defcon_value"));
    out["defcon"] = std::any(val);
    out["label"] = std::any(std::string("Set DEFCON ") + std::to_string(val));
  } else if (a >= 214 && a < 220) {
    const int r = a - 214;
    out["type"] = std::any(std::string("region"));
    out["region"] = std::any(r);
    out["label"] = std::any(std::string(kRegionNames[at(r)]));
  } else if (a == kActHeadlineHiddenStandIn) {
    out["type"] = std::any(std::string("hidden_headline"));
    out["label"] = std::any(std::string("Hidden Headline"));
    out["hidden"] = std::any(true);
  } else {
    out["type"] = std::any(std::string("invalid"));
    out["label"] = std::any(std::string("Invalid Action"));
  }
  return out;
}

board_ai::GameBundle make_twilightstruggle(const std::string& game_id, std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<TwilightStruggleState>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<TwilightStruggleRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<TwilightStruggleEncoder>();
  b.belief_tracker = std::make_unique<TwilightStruggleBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<TwilightStruggleBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<TwilightStruggleBeliefLabelExtractor>();

  b.state_serializer = serialize_twilightstruggle;
  b.action_descriptor = describe_twilightstruggle;

  b.heuristics.register_named(
      "rule_v1", std::make_unique<TwilightStruggleRuleHeuristic>("rule_v1"));
  b.heuristics.register_named(
      "rule", std::make_unique<TwilightStruggleRuleHeuristic>("rule"));
  b.heuristics.register_named(
      "random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.install_event_protocol(
      extract_events_twilightstruggle,
      []() -> const board_ai::viz::VisibilitySchema& {
        return TwilightStruggleState::schema();
      });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = board_ai::checked_cast<TwilightStruggleState>(state).data;
    if (d.terminal != 0) return static_cast<int>(d.winner);
    if (d.victory_points > 0) return kSeatUS;
    if (d.victory_points < 0) return kSeatUSSR;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<TwilightStruggleState>(state).data;
    return {static_cast<float>(d.victory_points),
            static_cast<float>(-d.victory_points)};
  };

  b.episode_stats_extractor = [](const IGameState& final_state,
                                 const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = board_ai::checked_cast<TwilightStruggleState>(final_state).data;
    const bool term = d.terminal != 0;
    return {
        {"turns", static_cast<double>(d.turn)},
        {"abs_vp", static_cast<double>(std::abs(static_cast<int>(d.victory_points)))},
        {"defcon", static_cast<double>(d.defcon)},
        {"europe_control_win",
         d.core.has_flag(ts::effect_bits::EUROPE_CONTROL_WIN) ? 1.0 : 0.0},
        {"wargames_end",
         d.core.has_flag(ts::effect_bits::WARGAMES_END) ? 1.0 : 0.0},
        {"held_scoring_loss",
         d.core.has_flag(ts::effect_bits::HELD_SCORING_LOSS) ? 1.0 : 0.0},
        {"defcon_suicide", (term && d.defcon <= 1) ? 1.0 : 0.0},
    };
  };

  return b;
}

board_ai::GameRegistrar reg_twilightstruggle(
    "twilightstruggle",
    [](std::uint64_t seed) { return make_twilightstruggle("twilightstruggle", seed); });

}  // namespace
