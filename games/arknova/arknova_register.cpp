#include <algorithm>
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

struct SeatTelemetry {
  int final_cp = 0;
  int card_cp = 0;
  int card_appeal = 0;
  int play_appeal = 0;
  int play_cp = 0;
  int n_animals = 0;
  int n_sponsors = 0;
  int n_large_animals = 0;
  int n_small_animals = 0;
  int sea_icons = 0;
  int bird_icons = 0;
  int reptile_icons = 0;
  int predator_icons = 0;
  int herbivore_icons = 0;
  int primate_icons = 0;
  int science_icons = 0;
  int n_projects = 0;
  int n_partner_zoos = 0;
  int n_universities = 0;
  double upg_animals = 0.0;
  double upg_build = 0.0;
  double upg_cards = 0.0;
  double upg_association = 0.0;
  double upg_sponsors = 0.0;
};

SeatTelemetry analyze_seat(const State& core, int p) {
  SeatTelemetry t;
  const Player& pl = core.players[p];
  State scratch = core;
  for (int i = 0; i < pl.n_final; ++i) {
    if (has_endgame(pl.final_cards[i])) {
      t.final_cp += endgame_yield(scratch, pl.final_cards[i], p).second;
    }
  }
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    const CardIdx c = pl.zoo_cards[i];
    if (is_animal(c)) {
      ++t.n_animals;
      if (is_large(c)) ++t.n_large_animals;
      if (is_small(c)) ++t.n_small_animals;
    } else if (is_sponsor(c)) {
      ++t.n_sponsors;
    }
    if (has_endgame(c)) {
      const auto [appeal, conservation] = endgame_yield(scratch, c, p);
      t.card_appeal += appeal;
      t.card_cp += conservation;
    }
  }
  t.play_appeal = pl.appeal - t.card_appeal;
  t.play_cp = pl.conservation - t.final_cp - t.card_cp;

  const IconCounts ic = icons(pl);
  t.sea_icons = ic[kIcon_sea_animal];
  t.bird_icons = ic[kIcon_bird];
  t.reptile_icons = ic[kIcon_reptile];
  t.predator_icons = ic[kIcon_predator];
  t.herbivore_icons = ic[kIcon_herbivore];
  t.primate_icons = ic[kIcon_primate];
  t.science_icons = ic[kIcon_science];

  t.n_projects = pl.projects_supported();
  t.n_partner_zoos = pl.n_partner_zoos;
  t.n_universities = pl.n_universities;

  t.upg_animals = pl.is_upgraded(kAnimals) ? 1.0 : 0.0;
  t.upg_build = pl.is_upgraded(kBuild) ? 1.0 : 0.0;
  t.upg_cards = pl.is_upgraded(kCards) ? 1.0 : 0.0;
  t.upg_association = pl.is_upgraded(kAssociation) ? 1.0 : 0.0;
  t.upg_sponsors = pl.is_upgraded(kSponsors) ? 1.0 : 0.0;
  return t;
}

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
    const State& core = board_ai::checked_cast<ArknovaState>(final_state).synced_core();
    const double turns = static_cast<double>(core.main_turns) / static_cast<double>(kPlayers);
    const SeatTelemetry seats[kPlayers] = {analyze_seat(core, 0), analyze_seat(core, 1)};

    double win_arch_conservation_rush = 0.0;
    double win_arch_marine_aquarium = 0.0;
    double win_arch_sponsor_engine = 0.0;
    double win_arch_big_appeal = 0.0;
    double win_arch_icon_swarm = 0.0;
    double win_arch_balanced = 0.0;
    double win_draw = 0.0;

    if (core.scores[0] == core.scores[1]) {
      win_draw = 1.0;
    } else {
      const int w = core.scores[0] > core.scores[1] ? 0 : 1;
      const Player& wpl = core.players[w];
      const SeatTelemetry& wt = seats[w];
      const double cp_share = (wpl.conservation * 2.8) /
                              std::max(1.0, static_cast<double>(wpl.appeal) + wpl.conservation * 2.8);
      const bool fast_cp_rush =
          ((turns <= 46.0 || core.breaks <= 6) && wt.upg_association > 0.5 && wt.play_cp >= 15);
      const double rush_aff =
          ((cp_share >= 0.46 && wpl.conservation >= 19) || fast_cp_rush)
              ? std::max({1.0, cp_share / 0.46,
                          fast_cp_rush ? (46.0 / std::max(28.0, turns)) * (wt.play_cp / 15.0) : 0.0})
              : 0.0;
      const double marine_aff =
          wt.sea_icons >= 4 ? static_cast<double>(wt.sea_icons) / 4.0 : 0.0;
      const double spon_cp_equiv =
          static_cast<double>(wt.card_cp) + (wt.upg_sponsors > 0.5 ? 3.0 : 0.0);
      const double sponsor_aff =
          (wt.n_sponsors >= 5 && (wt.upg_sponsors > 0.5 || wt.card_cp >= 3 || wt.n_sponsors >= 6))
              ? (static_cast<double>(wt.n_sponsors) / 5.0) * 0.60 + (spon_cp_equiv / 3.0) * 0.40
              : 0.0;
      const double big_aff =
          (wt.n_large_animals >= 2 && wt.play_appeal >= 45)
              ? (static_cast<double>(wt.n_large_animals) / 2.0) * 0.55 +
                    (static_cast<double>(wt.play_appeal) / 52.0) * 0.45
              : 0.0;
      const double swarm_aff =
          (wt.n_animals >= 9 && wt.n_small_animals >= 6 &&
           wt.n_small_animals * 5 >= wt.n_animals * 3)
              ? (static_cast<double>(wt.n_small_animals) / 6.0) * 0.65 +
                    (static_cast<double>(wt.n_animals) / 10.0) * 0.35
              : 0.0;

      const double scores_arr[5] = {rush_aff, marine_aff, sponsor_aff, big_aff, swarm_aff};
      double* const flags[5] = {&win_arch_conservation_rush, &win_arch_marine_aquarium,
                                &win_arch_sponsor_engine, &win_arch_big_appeal,
                                &win_arch_icon_swarm};
      int best_i = 0;
      for (int i = 1; i < 5; ++i) {
        if (scores_arr[i] > scores_arr[best_i]) best_i = i;
      }
      if (scores_arr[best_i] >= 1.0) {
        *flags[best_i] = 1.0;
      } else {
        win_arch_balanced = 1.0;
      }
    }

    const double inv_p = 1.0 / static_cast<double>(kPlayers);
    return {
        {"breaks", static_cast<double>(core.breaks)},
        {"turns", turns},
        {"win_arch_conservation_rush", win_arch_conservation_rush},
        {"win_arch_marine_aquarium", win_arch_marine_aquarium},
        {"win_arch_sponsor_engine", win_arch_sponsor_engine},
        {"win_arch_big_appeal", win_arch_big_appeal},
        {"win_arch_icon_swarm", win_arch_icon_swarm},
        {"win_arch_balanced", win_arch_balanced},
        {"win_draw", win_draw},
        {"upg_animals", (seats[0].upg_animals + seats[1].upg_animals) * inv_p},
        {"upg_build", (seats[0].upg_build + seats[1].upg_build) * inv_p},
        {"upg_cards", (seats[0].upg_cards + seats[1].upg_cards) * inv_p},
        {"upg_association", (seats[0].upg_association + seats[1].upg_association) * inv_p},
        {"upg_sponsors", (seats[0].upg_sponsors + seats[1].upg_sponsors) * inv_p},
        {"avg_score", (core.scores[0] + core.scores[1]) * inv_p},
        {"avg_appeal", (core.players[0].appeal + core.players[1].appeal) * inv_p},
        {"avg_conservation", (core.players[0].conservation + core.players[1].conservation) * inv_p},
        {"avg_final_cp", (seats[0].final_cp + seats[1].final_cp) * inv_p},
        {"avg_card_cp", (seats[0].card_cp + seats[1].card_cp) * inv_p},
        {"avg_animals", (seats[0].n_animals + seats[1].n_animals) * inv_p},
        {"avg_large_animals", (seats[0].n_large_animals + seats[1].n_large_animals) * inv_p},
        {"avg_small_animals", (seats[0].n_small_animals + seats[1].n_small_animals) * inv_p},
        {"avg_projects", (seats[0].n_projects + seats[1].n_projects) * inv_p},
        {"avg_sponsors", (seats[0].n_sponsors + seats[1].n_sponsors) * inv_p},
        {"avg_sea_icons", (seats[0].sea_icons + seats[1].sea_icons) * inv_p},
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
    std::vector<float> out;
    for (int p = 0; p < kPlayers; ++p) {
      const SeatTelemetry st = analyze_seat(core, p);
      for (int v : {st.play_appeal, st.play_cp, st.final_cp, st.card_cp, st.card_appeal}) {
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
