#include <any>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../heuristic/random_heuristic.h"
#include "arknova_actions.h"
#include "arknova_belief.h"
#include "arknova_encoder.h"
#include "arknova_internal.h"
#include "arknova_json.h"
#include "arknova_rules.h"
#include "arknova_state.h"
#include "heuristic/arknova_greedy_heuristic.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using namespace board_ai::arknova;

// UI / replay payload. Runs on truth states, so hidden cards are dropped: the core JSON comes
// from a copy with every player's private cards and the deck contents scrubbed (cards the
// opponent saw enter a hand stay listed).
AnyMap serialize_arknova(const IGameState& state) {
  const auto& st = board_ai::checked_cast<ArknovaState>(state);
  State pub = st.synced_core();
  for (Player& pl : pub.players) {
    for (int c = 0; c < kCardSlots; ++c) {
      if (!pl.shown_in_hand(static_cast<CardIdx>(c))) pl.hand[c] = 0;
    }
    std::fill(pl.final_cards, pl.final_cards + kMaxFinalCards, kNoCard);
    std::fill(pl.tucked, pl.tucked + kMaxTucked, kNoCard);
    std::fill(pl.stored, pl.stored + kMapPackSlots, kNoCard);
    std::fill(pl.draft_pool, pl.draft_pool + kDraftSlots, std::int8_t{-1});
    std::fill(pl.draft_kept, pl.draft_kept + kDraftSlots, std::int8_t{-1});
    std::fill(pl.draft_seen, pl.draft_seen + 4, std::int8_t{-1});
  }
  for (int i = 0; i < pub.stack_n; ++i) {
    int n_off, list_off;
    private_list_offsets(pub.stack[i].kind, &n_off, &list_off);
    if (list_off < 0) continue;
    for (int j = 0; j < pub.stack[i].d[n_off]; ++j) pub.stack[i].d[list_off + j] = kNoCard;
  }
  std::fill(pub.deck.begin(), pub.deck.end(), kNoCard);
  std::fill(pub.final_deck.begin(), pub.final_deck.end(), kNoCard);
  for (std::size_t i = 0; i < pub.discard.size(); ++i) {
    if (i < pub.discard_vis.size() && pub.discard_vis[i] != kDiscardVisPublic) pub.discard[i] = kNoCard;
  }

  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(kPlayers);
  m["scores"] = std::any(std::vector<int>{st.core.scores[0], st.core.scores[1]});
  std::string prefix;
  const bool top_glide = st.core.stack_n > 0 && st.core.top().kind == FrameKind::ab_glide;
  for (ActionId a : st.prefix) {
    const bool draft_atom = a >= atom::kDraftCard && a < atom::kDraftCard + kDraftCards;
    const bool hidden_disc = !top_glide && a >= atom::kHandDiscard && a < atom::kHandDiscard + kCardSlots;
    const ActionId pub_a = (draft_atom || hidden_disc) ? atom::kHiddenHandCard : a;
    prefix += (prefix.empty() ? "" : " ") + atom_name(pub_a);
  }
  m["prefix"] = std::any(prefix);
  m["core_json"] = std::any(state_to_json(pub));
  // Static: the token encoder's feature layout, for tests and documentation.
  static const std::string encoder_layout = ArknovaTokenEncoder::layout_json();
  m["encoder_layout"] = std::any(encoder_layout);
  return m;
}

AnyMap describe_arknova(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  m["name"] = std::any(atom_name(action));
  for (int base : {atom::kHand, atom::kHandDiscard, atom::kZoo, atom::kZooGive}) {
    const int c = action - base;
    if (c >= 0 && c < num_cards()) m["card"] = std::any(card_id_string(static_cast<CardIdx>(c)));
  }
  return m;
}

std::vector<board_ai::PublicEvent> extract_arknova_events_only(const IGameState& state_before, ActionId action,
                                                               const IGameState& state_after,
                                                               int /*perspective_player*/) {
  const auto& before = board_ai::checked_cast<ArknovaState>(state_before);
  const auto& after = board_ai::checked_cast<ArknovaState>(state_after);
  const State& sb = before.core;
  const State& sa = after.core;
  std::vector<board_ai::PublicEvent> events;

  const int actor = before.current_player();
  const ActionId pub_act = ArknovaRules().public_action(state_before, action);
  if (pub_act == atom::kHiddenHandCard && sb.stack_n > 0) {
    const FrameKind fk = sb.top().kind;
    const bool harbor = !before.prefix.empty() && before.prefix.back() == atom::kHarbor;
    if (fk == FrameKind::ab_glide) {
      const int c = action - atom::kHandDiscard;
      if (actor >= 0 && actor < kPlayers && c >= 0 && c < num_cards()) {
        AnyMap m;
        m["actor"] = std::any(actor);
        m["card"] = std::any(c);
        events.emplace_back("public_discard", std::move(m));
      }
    } else if (harbor || (fk != FrameKind::setup_draft && fk != FrameKind::ab_pouch && fk != FrameKind::ab_store &&
                          fk != FrameKind::ab_pilfer && fk != FrameKind::ab_pilfer_pick)) {
      if (actor >= 0 && actor < kPlayers) {
        AnyMap m;
        m["actor"] = std::any(actor);
        m["count"] = std::any(1);
        m["hand_before"] = std::any(static_cast<int>(sb.players[actor].hand_size));
        events.emplace_back("dark_discard", std::move(m));
      }
    }
  } else if (actor >= 0 && actor < kPlayers && action >= atom::kDisplayDiscard &&
             action < atom::kDisplayDiscard + kDisplaySize) {
    const CardIdx disp_c = sb.display[action - atom::kDisplayDiscard];
    if (disp_c >= 0 && disp_c < num_cards()) {
      AnyMap m;
      m["actor"] = std::any(actor);
      m["card"] = std::any(static_cast<int>(disp_c));
      events.emplace_back("public_discard", std::move(m));
    }
  }

  for (int p = 0; p < kPlayers; ++p) {
    for (int c = 0; c < num_cards(); ++c) {
      const CardIdx ci = static_cast<CardIdx>(c);
      if (!sb.players[p].shown_in_hand(ci) && sa.players[p].shown_in_hand(ci)) {
        AnyMap m;
        m["actor"] = std::any(p);
        m["card"] = std::any(c);
        events.emplace_back("public_take", std::move(m));
      }
    }
  }
  return events;
}

// ark-nova-ai interop: its state as exported by games/arknova/tools/diff_test.py export_state, its
// option keys as option_to_json writes them.
void load_ark_nova_ai_state(IGameState& state, const std::string& json) {
  board_ai::checked_cast<ArknovaState>(state).reset_from_json(json);
}

std::vector<std::pair<std::string, std::vector<ActionId>>> ark_nova_ai_options(const IGameState& state) {
  const auto& st = board_ai::checked_cast<ArknovaState>(state);
  const Decision d = current_decision(st);
  const State& s = st.synced_core();
  std::vector<std::pair<std::string, std::vector<ActionId>>> out;
  for (std::size_t i = 0; i < d.options.size(); ++i) {
    if (board_ai::atom_prefix_matches(d.atoms[i], st.prefix)) out.emplace_back(option_to_json(s, d.options[i]), d.atoms[i]);
  }
  return out;
}

// ark-nova-ai's board refereed by this engine: its decisions (option keys as option_to_json writes
// them) and its state layout (state_to_json).
class ArknovaHost final : public board_ai::IExternalHost {
 public:
  ArknovaHost(std::uint64_t seed, const std::string& map_key, bool marine_worlds = false) : rng_(seed) {
    const int map = map_by_key(map_key);
    if (map < 0) throw std::runtime_error("arknova host: unknown map '" + map_key + "'");
    new_game(core_, rng_, map, marine_worlds);
  }
  std::unique_ptr<board_ai::IExternalHost> clone() const override { return std::make_unique<ArknovaHost>(*this); }
  bool is_terminal() const override { return core_.over; }
  int to_move() const override {
    if (core_.over) throw std::runtime_error("arknova host: the game is over");
    return core_.top().player;
  }
  std::vector<int> winners() const override { return board_ai::arknova::winners(core_); }
  std::vector<std::pair<std::string, std::string>> options() override {
    std::vector<std::pair<std::string, std::string>> out;
    for (const Option& o : legal_options(core_)) out.emplace_back(option_to_json(core_, o), option_label(core_, o));
    return out;
  }
  // The feed: ark-nova-ai's ledger and log lines of the move (Feed, feed_json).
  std::string step(const std::string& key) override {
    for (const Option& o : legal_options(core_)) {
      if (option_to_json(core_, o) == key) {
        RngChance chance(rng_);
        Feed feed;
        {
          FeedScope recording(feed);
          board_ai::arknova::step(core_, o, chance);
        }
        return feed_json(feed);
      }
    }
    throw std::runtime_error("arknova host: no legal option " + key);
  }
  std::string state_json() const override { return state_to_json(core_); }

 private:
  State core_;
  std::mt19937_64 rng_;
};

board_ai::GameBundle make_arknova(const std::string& game_id, std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<ArknovaState>();
  s->bga_maps_only = (game_id == "arknova_bga" || game_id == "arknova_mw");
  s->marine_worlds = (game_id == "arknova_mw");
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<ArknovaRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<ArknovaTokenEncoder>();
  b.belief_tracker = std::make_unique<ArknovaBeliefTracker>();
  b.belief_feature_extractor = std::make_unique<ArknovaBeliefFeatureExtractor>();
  b.belief_label_extractor = std::make_unique<ArknovaBeliefLabelExtractor>();
  b.state_serializer = serialize_arknova;
  b.action_descriptor = describe_arknova;
  b.heuristics.register_named("greedy", std::make_unique<ArknovaGreedyHeuristic>("greedy"));
  b.heuristics.register_named("beam_2x3", std::make_unique<ArknovaLookaheadHeuristic>(
                                              "beam_2x3", LookaheadConfig{2, 3, 6, 5}));  // depth, width, variants, follow
  b.heuristics.register_named("beam_3x8", std::make_unique<ArknovaLookaheadHeuristic>(
                                              "beam_3x8", LookaheadConfig{3, 8, 10, 8}));
  b.heuristics.register_named("mc_beam", std::make_unique<ArknovaMonteCarloHeuristic>(
                                             "mc_beam", MonteCarloConfig{{3, 8, 10, 8}, 8, 16, 2, 0.5}));
  b.heuristics.register_named("mc_beam_5s", std::make_unique<ArknovaMonteCarloHeuristic>(
                                                "mc_beam_5s", MonteCarloConfig{{3, 8, 10, 8}, 8, 64, 2, 0.5, 5.0}));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& initial_state,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const State& init_core = board_ai::checked_cast<ArknovaState>(initial_state).core;
    const bool from_game_start =
        init_core.stack_n > 0 &&
        (init_core.top().kind == FrameKind::setup_keep || init_core.top().kind == FrameKind::setup_draft);
    if (!from_game_start && init_core.main_turns == 0) return {};
    const State& core = board_ai::checked_cast<ArknovaState>(final_state).core;
    return {
        {"breaks", static_cast<double>(core.breaks)},
        {"turns", static_cast<double>(core.main_turns) / static_cast<double>(kPlayers)},
    };
  };
  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const State& core = board_ai::checked_cast<ArknovaState>(state).synced_core();
    return {static_cast<float>(core.scores[0]), static_cast<float>(core.scores[1])};
  };
  // Per seat, in track points: appeal and conservation from play, conservation from the Final
  // Scoring card, conservation and appeal from the other end-of-game cards. The end-of-game part
  // is what those effects give on the final position (final scoring has already added it).
  b.score_breakdown_categories = 5;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const State& core = board_ai::checked_cast<ArknovaState>(state).synced_core();
    State scratch = core;
    std::vector<float> out;
    for (int p = 0; p < kPlayers; ++p) {
      const Player& pl = core.players[p];
      int final_cp = 0, card_cp = 0, card_appeal = 0;
      for (int i = 0; i < pl.n_final; ++i) {
        if (has_endgame(pl.final_cards[i])) final_cp += endgame_yield(scratch, pl.final_cards[i], p).second;
      }
      for (int i = 0; i < pl.n_zoo_cards; ++i) {
        if (!has_endgame(pl.zoo_cards[i])) continue;
        const auto [appeal, conservation] = endgame_yield(scratch, pl.zoo_cards[i], p);
        card_appeal += appeal;
        card_cp += conservation;
      }
      for (int v : {pl.appeal - card_appeal, pl.conservation - final_cp - card_cp, final_cp, card_cp, card_appeal}) {
        out.push_back(static_cast<float>(v));
      }
    }
    return out;
  };
  b.install_event_protocol(extract_arknova_events_only,
                           []() -> const board_ai::viz::VisibilitySchema& { return ArknovaState::schema(); });
  auto base_extractor = std::move(b.public_event_extractor);
  auto base_applier = std::move(b.public_state_applier);
  b.public_event_extractor = [base_extractor = std::move(base_extractor)](
                                 const IGameState& before, ActionId action, const IGameState& after,
                                 int perspective) -> board_ai::PublicEventTrace {
    board_ai::PublicEventTrace out = base_extractor(before, action, after, perspective);
    const auto& ast = board_ai::checked_cast<ArknovaState>(after);
    if (perspective == ast.current_player() && !ast.prefix.empty()) {
      out.public_snapshot["mover_prefix"] = std::any(std::vector<int>(ast.prefix.begin(), ast.prefix.end()));
    }
    return out;
  };
  b.public_state_applier = [base_applier = std::move(base_applier)](
                               IGameState& state, const AnyMap& snap, int receiver_seat) {
    auto pit = snap.find("mover_prefix");
    if (pit == snap.end()) {
      base_applier(state, snap, receiver_seat);
      return;
    }
    AnyMap clean_snap = snap;
    clean_snap.erase("mover_prefix");
    base_applier(state, clean_snap, receiver_seat);
    auto& ast = board_ai::checked_cast<ArknovaState>(state);
    if (receiver_seat == ast.current_player()) {
      const std::vector<int> pv =
          board_ai::viz::detail::any_to_int_vec(pit->second, "arknova mover_prefix");
      if (pv.size() == ast.prefix.size()) {
        for (std::size_t i = 0; i < pv.size(); ++i) ast.prefix[i] = pv[i];
      }
    }
  };
  b.external_state_loader = load_ark_nova_ai_state;
  b.external_option_lister = ark_nova_ai_options;
  b.external_rules_switch = [](bool enabled) { g_upstream_rules = enabled; };
  b.forced_hold_switch = [](bool enabled) { g_hold_forced = enabled; };
  const bool is_mw = (game_id == "arknova_mw");
  b.external_host_factory = [is_mw](std::uint64_t seed, const std::string& map_key) -> std::unique_ptr<board_ai::IExternalHost> {
    return std::make_unique<ArknovaHost>(seed, map_key, is_mw);
  };
  b.external_rules_query = [](const std::string& state_json, const std::string& question_json) -> std::string {
    if (question_json.find("\"sample_opp_final\"") != std::string::npos) {
      ArknovaState st;
      st.reset_from_json(state_json);
      ArknovaBeliefTracker bt;
      bt.init(st, 0, bt.pack_init_payload(st, 0));
      std::mt19937_64 rng(777);
      std::string out = "[";
      for (int t = 0; t < 200; ++t) {
        ArknovaState world = st;
        bt.randomize_unseen(world, 0, rng);
        const CardIdx fc = world.final_cards[1][0];
        if (t > 0) out += ",";
        out += "\"" + card_id_string(fc) + "\"";
      }
      return out + "]";
    }
    return rules_answer(state_json, question_json);
  };
  return b;
}

board_ai::GameRegistrar reg_arknova("arknova", [](std::uint64_t seed) { return make_arknova("arknova", seed); });
// The same game dealt only on Board Game Arena's maps (training for play there).
board_ai::GameRegistrar reg_arknova_bga("arknova_bga", [](std::uint64_t seed) { return make_arknova("arknova_bga", seed); });
// Ark Nova with Marine Worlds expansion on Board Game Arena's maps.
board_ai::GameRegistrar reg_arknova_mw("arknova_mw", [](std::uint64_t seed) { return make_arknova("arknova_mw", seed); });

}  // namespace
