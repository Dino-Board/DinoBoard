#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../heuristic/heuristic_config.h"
#include "../../heuristic/mcts_pv_heuristic.h"
#include "../../heuristic/random_heuristic.h"
#include "forestshuffle_belief.h"
#include "forestshuffle_data.h"
#include "forestshuffle_encoder.h"
#include "forestshuffle_rules.h"
#include "forestshuffle_state.h"
#include "heuristic/forestshuffle_rule_heuristic.h"

namespace board_ai::forestshuffle {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline int reg_tag_bit_index(std::uint16_t tag_mask) {
  for (int i = 0; i < kNumTags; ++i) {
    if (tag_mask & (1u << i)) return i;
  }
  return -1;
}

inline int reg_played_species(int cid, int side) {
  const int k = kPhysicalCards[at(cid)].kind;
  return kCardKindSpecs[at(k)].species[side];
}

inline int reg_played_tree_sym(int cid, int side) {
  const int k = kPhysicalCards[at(cid)].kind;
  return kCardKindSpecs[at(k)].tree_sym[side];
}

enum ArchCluster : int {
  kArchDeerWolf = 0,
  kArchTreeShrub = 1,
  kArchCanopyBat = 2,
  kArchButterflyPlant = 3,
  kArchCavePredator = 4,
  kNumArchClusters = 5,
};

std::array<int, kNumArchClusters> compute_archetype_vp(
    const ForestShuffleData& d, int p,
    const PlayerSummary& sp_p, const PlayerSummary& sp_o) {
  std::array<int, kNumArchClusters> vp{};
  vp[kArchCavePredator] += d.cave_count[at(p)];
  vp[kArchTreeShrub] += d.score_tree[at(p)];

  const int idx_tree = reg_tag_bit_index(kTagTree);
  const int idx_bird = reg_tag_bit_index(kTagBird);
  const int idx_bfly = reg_tag_bit_index(kTagButterfly);
  const int idx_insect = reg_tag_bit_index(kTagInsect);
  const int idx_plant = reg_tag_bit_index(kTagPlant);
  const int idx_amph = reg_tag_bit_index(kTagAmphibian);
  const int idx_paw = reg_tag_bit_index(kTagPaw);
  const int idx_bat = reg_tag_bit_index(kTagBat);
  const int idx_cloven = reg_tag_bit_index(kTagCloven);
  const int idx_deer = reg_tag_bit_index(kTagDeer);
  const int idx_wood = reg_tag_bit_index(kTagWoodland);
  const bool has_most_trees = sp_p.effective_trees >= sp_o.effective_trees;

  const int ntrees = d.tree_count[at(p)];
  for (int t = 0; t < ntrees; ++t) {
    const int tsp = d.tree_species[at(p)][at(t)];
    const bool real_tree = is_real_tree_species(tsp);
    const int tc = d.slot_top_count[at(p)][at(t)];
    const int bc = d.slot_bot_count[at(p)][at(t)];
    const int lc = d.slot_left_count[at(p)][at(t)];
    const int rc = d.slot_right_count[at(p)][at(t)];
    const int attached = tc + bc + lc + rc;

    bool tree_has_bat = false;
    for (int i = 0; i < lc; ++i) {
      if (species_has_tag(reg_played_species(d.slot_left_cards[at(p)][at(t)][at(i)], 0), kTagBat))
        tree_has_bat = true;
    }
    for (int i = 0; i < rc; ++i) {
      if (species_has_tag(reg_played_species(d.slot_right_cards[at(p)][at(t)][at(i)], 1), kTagBat))
        tree_has_bat = true;
    }

    for (int i = 0; i < tc; ++i) {
      const int sp = reg_played_species(d.slot_top_cards[at(p)][at(t)][at(i)], 0);
      switch (sp) {
        case kSpAquilaChrysaetos:       vp[kArchCanopyBat] += sp_p.tag_counts[at(idx_paw)] + sp_p.tag_counts[at(idx_amph)]; break;
        case kSpBarnOwl:                vp[kArchCanopyBat] += 3 * sp_p.tag_counts[at(idx_bat)]; break;
        case kSpBullfinch:              vp[kArchCanopyBat] += 2 * sp_p.tag_counts[at(idx_insect)]; break;
        case kSpChaffinch:              if (tsp == kSpBeech) vp[kArchCanopyBat] += 5; break;
        case kSpCommonNightingale:      if (is_shrub_species(tsp)) vp[kArchCanopyBat] += 5; break;
        case kSpCorvusCorax:            vp[kArchCanopyBat] += 5; break;
        case kSpEurasianJay:            vp[kArchCanopyBat] += 3; break;
        case kSpEurasianMagpie:         vp[kArchCanopyBat] += 3; break;
        case kSpGoshawk:                vp[kArchCanopyBat] += 3 * sp_p.tag_counts[at(idx_bird)]; break;
        case kSpGreatSpottedWoodpecker: if (has_most_trees) vp[kArchCanopyBat] += 10; break;
        case kSpGypaetusBarbatus:       vp[kArchCavePredator] += d.cave_count[at(p)]; break;
        case kSpRedSquirrel:            if (tsp == kSpOak) vp[kArchTreeShrub] += 5; break;
        case kSpTawnyOwl:               vp[kArchCanopyBat] += 5; break;
        default: break;
      }
    }

    for (int i = 0; i < bc; ++i) {
      const int sp = reg_played_species(d.slot_bot_cards[at(p)][at(t)][at(i)], 1);
      switch (sp) {
        case kSpBlackberries:        vp[kArchTreeShrub] += 2 * sp_p.tag_counts[at(idx_plant)]; break;
        case kSpCommonToad:          if (bc == 2) vp[kArchButterflyPlant] += 5; break;
        case kSpDigitalis: {
          static constexpr int kDig[6] = {0, 1, 3, 6, 10, 15};
          vp[kArchButterflyPlant] += kDig[std::min(5, sp_p.distinct_plants)];
          break;
        }
        case kSpGentiana:            vp[kArchButterflyPlant] += 3 * sp_p.tag_counts[at(idx_bfly)]; break;
        case kSpHedgehog:            vp[kArchButterflyPlant] += 2 * sp_p.tag_counts[at(idx_bfly)]; break;
        case kSpIchthyosauraAlpestris: vp[kArchButterflyPlant] += 2 * sp_p.tag_counts[at(idx_insect)]; break;
        case kSpLeontopodiumNivale:  vp[kArchButterflyPlant] += 3; break;
        case kSpMoss:                if (sp_p.effective_trees >= 10) vp[kArchTreeShrub] += 10; break;
        case kSpPondTurtle:          vp[kArchButterflyPlant] += 5; break;
        case kSpStagBeetle:          vp[kArchTreeShrub] += sp_p.tag_counts[at(idx_paw)]; break;
        case kSpTreeFerns:           vp[kArchButterflyPlant] += 6 * sp_p.tag_counts[at(idx_amph)]; break;
        case kSpTreeFrog:            vp[kArchButterflyPlant] += 5 * sp_p.species_counts[at(kSpGnat)]; break;
        case kSpUrtica:              vp[kArchButterflyPlant] += 2 * sp_p.tag_counts[at(idx_bfly)]; break;
        case kSpVacciniummyrtillus:  vp[kArchButterflyPlant] += 2 * sp_p.distinct_birds; break;
        case kSpWildStrawberries:    if (sp_p.distinct_real_trees >= 8) vp[kArchDeerWolf] += 10; break;
        case kSpWoodAnt:             vp[kArchTreeShrub] += 2 * sp_p.bottom_on_real_trees; break;
        default: break;
      }
    }

    auto attr_lr_card = [&](int cid, int side) {
      const int sp = reg_played_species(cid, side);
      const int sym = reg_played_tree_sym(cid, side);
      switch (sp) {
        case kSpBarbastelleBat:
        case kSpBechstein:
        case kSpBrownLongEaredBat:
        case kSpGreaterHorseshoeBat:
        case kSpHypsugoSavii:
        case kSpCommonPipistrelle:
          if (sp_p.distinct_bats >= 3) vp[kArchCanopyBat] += 5;
          break;
        case kSpBeechMarten:         vp[kArchTreeShrub] += 5 * sp_p.full_4side_real_trees; break;
        case kSpBeehive:             vp[kArchCavePredator] += sp_p.tag_counts[at(idx_plant)]; break;
        case kSpCapraIbex:           vp[kArchDeerWolf] += 10; break;
        case kSpEuropeanBadger:      vp[kArchCavePredator] += 2; break;
        case kSpEuropeanBison:       vp[kArchDeerWolf] += 2 * (sp_p.tree_sym_counts[at(kSymOak)] + sp_p.tree_sym_counts[at(kSymBeech)]); break;
        case kSpEuropeanFatDormouse: if (real_tree && tree_has_bat) vp[kArchCanopyBat] += 15; break;
        case kSpEuropeanHare:
        case kSpLepusTimidus:        vp[kArchCavePredator] += sp_p.hares_total; break;
        case kSpEuropeanPolecat:     if (attached == 1) vp[kArchCavePredator] += 10; break;
        case kSpEuropeanWildcat:     vp[kArchCavePredator] += sp_p.tag_counts[at(idx_wood)]; break;
        case kSpFallowDeer:          vp[kArchDeerWolf] += 3 * sp_p.tag_counts[at(idx_cloven)]; break;
        case kSpGnat:
        case kSpMosquito:            vp[kArchCanopyBat] += sp_p.tag_counts[at(idx_bat)]; break;
        case kSpGreatGreenBushCricket: vp[kArchButterflyPlant] += sp_p.tag_counts[at(idx_insect)]; break;
        case kSpLynx:                if (sp_p.species_counts[at(kSpRoeDeer)] > 0) vp[kArchDeerWolf] += 10; break;
        case kSpMarmotaMarmota:      vp[kArchButterflyPlant] += 3 * sp_p.distinct_plants; break;
        case kSpRedDeer:             vp[kArchDeerWolf] += sp_p.tag_counts[at(idx_tree)] + sp_p.tag_counts[at(idx_plant)]; break;
        case kSpRedFox:              vp[kArchCavePredator] += 2 * sp_p.hares_total; break;
        case kSpRoeDeer:
        case kSpRupicapraRupicapra:  if (sym >= 0 && sym < kNumTreeSyms) vp[kArchDeerWolf] += 3 * sp_p.tree_sym_counts[at(sym)]; break;
        case kSpSqueaker:
        case kSpSqueakerEdge:        vp[kArchDeerWolf] += 1; break;
        case kSpTetraoUrogallus:     vp[kArchCanopyBat] += sp_p.tag_counts[at(idx_plant)]; break;
        case kSpWildBoar:            if (sp_p.squeakers_total > 0) vp[kArchDeerWolf] += 10; break;
        case kSpWildBoarFemale:      vp[kArchDeerWolf] += 10 * sp_p.squeakers_total; break;
        case kSpWolf:                vp[kArchDeerWolf] += 5 * sp_p.tag_counts[at(idx_deer)]; break;
        default: break;
      }
    };
    for (int i = 0; i < lc; ++i) attr_lr_card(d.slot_left_cards[at(p)][at(t)][at(i)], 0);
    for (int i = 0; i < rc; ++i) attr_lr_card(d.slot_right_cards[at(p)][at(t)][at(i)], 1);
  }

  {
    static constexpr int kBflySp[7] = {
        kSpCamberwellBeauty, kSpLargeTortoiseshell, kSpPeacockButterfly,
        kSpPurpleEmperor, kSpSilverWashedFritillary, kSpParnassiusPhoebus, kSpMapButterfly};
    static constexpr int kBflyPts[8] = {0, 0, 3, 6, 12, 20, 35, 55};
    std::array<int, 7> cnts{};
    int mx = 0;
    for (int i = 0; i < 7; ++i) {
      cnts[at(i)] = sp_p.species_counts[at(kBflySp[i])];
      if (cnts[at(i)] > mx) mx = cnts[at(i)];
    }
    for (int layer = 1; layer <= mx; ++layer) {
      int distinct = 0;
      for (int i = 0; i < 7; ++i) {
        if (cnts[at(i)] >= layer) distinct++;
      }
      vp[kArchButterflyPlant] += kBflyPts[distinct];
    }
  }
  {
    static constexpr int kSalPts[4] = {0, 5, 15, 25};
    vp[kArchButterflyPlant] += kSalPts[std::min(3, sp_p.species_counts[at(kSpFireSalamander)])];
  }
  {
    static constexpr int kFfPts[5] = {0, 0, 10, 15, 20};
    vp[kArchButterflyPlant] += kFfPts[std::min(4, sp_p.species_counts[at(kSpFireflies)])];
  }
  return vp;
}


AnyMap serialize_forestshuffle(const IGameState& state) {
  const auto& d = checked_cast<ForestShuffleState>(state).data;
  AnyMap out;
  out["game"] = std::any(std::string("forestshuffle"));
  out["current_player"] = std::any(static_cast<int>(d.current_player));
  out["terminal"] = std::any(d.terminal);
  out["is_terminal"] = std::any(d.terminal);
  out["winner"] = std::any(static_cast<int>(d.winner));
  out["num_players"] = std::any(kNumPlayers);
  out["turn_number"] = std::any(static_cast<int>(d.turn_number));
  out["ply"] = std::any(static_cast<int>(d.ply));
  out["phase"] = std::any(static_cast<int>(d.phase));
  out["deck_size"] = std::any(static_cast<int>(d.deck_size));
  out["winter_revealed"] = std::any(static_cast<int>(d.winter_revealed));
  out["clearing_count"] = std::any(static_cast<int>(d.clearing_count));
  out["expansion_mask"] = std::any(static_cast<int>(d.expansion_mask()));
  out["has_alpine"] = std::any(d.has_alpine != 0);
  out["has_woodland"] = std::any(d.has_woodland != 0);
  out["pending_card_kind"] = std::any(static_cast<int>(d.pending_card_kind));
  out["pending_side"] = std::any(static_cast<int>(d.pending_side));
  out["pending_pay_left"] = std::any(static_cast<int>(d.pending_pay_left));
  out["pending_free_arg"] = std::any(static_cast<int>(d.pending_free_arg));
  out["pending_take_left"] = std::any(static_cast<int>(d.pending_take_left));
  out["pending_take_dest"] = std::any(static_cast<int>(d.pending_take_dest));
  out["pending_take_filter"] = std::any(static_cast<int>(d.pending_take_filter));

  out["scores"] = std::any(std::vector<int>{d.scores[0], d.scores[1]});
  out["score_tree"] = std::any(std::vector<int>{d.score_tree[0], d.score_tree[1]});
  out["score_top_bot"] = std::any(std::vector<int>{d.score_top_bot[0], d.score_top_bot[1]});
  out["score_left_right"] = std::any(std::vector<int>{d.score_left_right[0], d.score_left_right[1]});
  out["score_cave"] = std::any(std::vector<int>{d.score_cave[0], d.score_cave[1]});
  out["hand_counts"] = std::any(std::vector<int>{d.hand_count[0], d.hand_count[1]});
  out["cave_counts"] = std::any(std::vector<int>{d.cave_count[0], d.cave_count[1]});
  out["tree_counts"] = std::any(std::vector<int>{d.tree_count[0], d.tree_count[1]});

  std::vector<int> clearing_cids;
  for (int c = 0; c < kNumCards; ++c) {
    if (d.clearing[at(c)] == 1) clearing_cids.push_back(c);
  }
  out["clearing"] = std::any(std::move(clearing_cids));

  for (int p = 0; p < kNumPlayers; ++p) {
    const std::string pfx = "p" + std::to_string(p) + "_";
    std::vector<int> h;
    for (int c = 0; c < kNumCards; ++c) {
      if (d.hand_cards[at(p)][at(c)] == 1) h.push_back(c);
    }
    out[pfx + "hand"] = std::any(std::move(h));

    std::vector<AnyMap> trees;
    for (int t = 0; t < d.tree_count[at(p)]; ++t) {
      AnyMap tm;
      tm["species"] = std::any(static_cast<int>(d.tree_species[at(p)][at(t)]));
      tm["faceup_card"] = std::any(static_cast<int>(d.tree_faceup_card[at(p)][at(t)]));
      std::vector<int> top, bot, left, right;
      for (int i = 0; i < d.slot_top_count[at(p)][at(t)]; ++i) top.push_back(d.slot_top_cards[at(p)][at(t)][at(i)]);
      for (int i = 0; i < d.slot_bot_count[at(p)][at(t)]; ++i) bot.push_back(d.slot_bot_cards[at(p)][at(t)][at(i)]);
      for (int i = 0; i < d.slot_left_count[at(p)][at(t)]; ++i) left.push_back(d.slot_left_cards[at(p)][at(t)][at(i)]);
      for (int i = 0; i < d.slot_right_count[at(p)][at(t)]; ++i) right.push_back(d.slot_right_cards[at(p)][at(t)][at(i)]);
      tm["top"] = std::any(std::move(top));
      tm["bot"] = std::any(std::move(bot));
      tm["left"] = std::any(std::move(left));
      tm["right"] = std::any(std::move(right));
      trees.push_back(std::move(tm));
    }
    out[pfx + "trees"] = std::any(std::move(trees));
  }
  static const std::string layout_v2 = ForestShuffleEncoder::layout_json();
  out["encoder_layout"] = std::any(layout_v2);
  return out;
}

AnyMap serialize_forestshuffle_v1(const IGameState& state) {
  AnyMap out = serialize_forestshuffle(state);
  static const std::string layout_v1 = ForestShuffleEncoderV1::layout_json();
  out["encoder_layout"] = std::any(layout_v1);
  return out;
}

AnyMap describe_forestshuffle(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  if (action == kActDrawDeck) {
    m["type"] = std::any(std::string("draw_deck"));
  } else if (action == kActDone) {
    m["type"] = std::any(std::string("done"));
  } else if (action == kActHiddenStandIn) {
    m["type"] = std::any(std::string("facedown"));
    m["hidden"] = std::any(true);
  } else if (action >= kActClearingBase && action < kActClearingBase + kNumCardKinds) {
    m["type"] = std::any(std::string("take_clearing"));
    m["card_kind"] = std::any(action - kActClearingBase);
  } else if (action >= kActHandSide0Base && action < kActHandSide0Base + kNumCardKinds) {
    m["type"] = std::any(std::string("play_side0_or_pay"));
    m["card_kind"] = std::any(action - kActHandSide0Base);
  } else if (action >= kActHandSide1Base && action < kActHandSide1Base + kNumCardKinds) {
    m["type"] = std::any(std::string("play_side1"));
    m["card_kind"] = std::any(action - kActHandSide1Base);
  } else if (action >= kActHandSaplingBase && action < kActHandSaplingBase + kNumCardKinds) {
    m["type"] = std::any(std::string("play_sapling"));
    m["card_kind"] = std::any(action - kActHandSaplingBase);
  } else if (action >= kActPickTreeBase && action < kActPickTreeBase + kMaxTreesPerPlayer) {
    m["type"] = std::any(std::string("pick_tree"));
    m["tree_idx"] = std::any(action - kActPickTreeBase);
  } else {
    m["type"] = std::any(std::string("invalid"));
  }
  return m;
}

board_ai::GameBundle make_forestshuffle(const std::string& game_id, ForestShuffleMixMode mode,
                                        std::uint64_t seed, bool use_v1_encoder = false) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<ForestShuffleState>(mode);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<ForestShuffleRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  if (use_v1_encoder) {
    b.encoder = std::make_unique<ForestShuffleEncoderV1>();
  } else {
    b.encoder = std::make_unique<ForestShuffleEncoder>();
  }
  b.belief_tracker = std::make_unique<ForestShuffleBeliefTracker>();
  if (use_v1_encoder) {
    b.belief_feature_extractor = std::make_unique<ForestShuffleBeliefFeatureExtractorV1>();
  } else {
    b.belief_feature_extractor = std::make_unique<ForestShuffleBeliefFeatureExtractor>();
  }
  b.belief_label_extractor = std::make_unique<ForestShuffleBeliefLabelExtractor>();
  b.state_serializer = use_v1_encoder ? serialize_forestshuffle_v1 : serialize_forestshuffle;
  b.action_descriptor = describe_forestshuffle;
  b.heuristics.register_named("rule_v1", std::make_unique<ForestShuffleRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  {
    static const ForestShuffleEncoderV1 v1_encoder;
    for (const char* hname : {"v1_teacher_mcts", "v1_bench"}) {
      const auto hc = board_ai::heuristic::load_mcts_pv_heuristic_config(
          "forestshuffle", hname, /*require_model_path=*/false);
      if (!hc.model_path.empty() && std::ifstream(hc.model_path).good()) {
        b.heuristics.register_named(
            hname,
            board_ai::heuristic::MctsPVHeuristic::make_from_onnx(
                hname, hc.model_path, &v1_encoder, b.value_model.get(),
                hc.simulations, hc.c_puct, hc.world_cap, hc.leaf_batch_size));
      }
    }
  }

  b.install_event_protocol(
      extract_events_forestshuffle,
      []() -> const board_ai::viz::VisibilitySchema& { return ForestShuffleState::schema(); });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = checked_cast<ForestShuffleState>(state).data;
    if (d.terminal) return d.winner;
    if (d.scores[0] > d.scores[1]) return 0;
    if (d.scores[1] > d.scores[0]) return 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = checked_cast<ForestShuffleState>(state).data;
    return {static_cast<float>(d.scores[0]), static_cast<float>(d.scores[1])};
  };

  b.score_breakdown_categories = 4;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = checked_cast<ForestShuffleState>(state).data;
    std::vector<float> out;
    out.reserve(kNumPlayers * 4);
    for (int p = 0; p < kNumPlayers; ++p) {
      out.push_back(static_cast<float>(d.score_tree[at(p)]));
      out.push_back(static_cast<float>(d.score_top_bot[at(p)]));
      out.push_back(static_cast<float>(d.score_left_right[at(p)]));
      out.push_back(static_cast<float>(d.score_cave[at(p)]));
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = checked_cast<ForestShuffleState>(final_state).data;
    const std::array<PlayerSummary, kNumPlayers> sum = {
        summarize_player(d, 0), summarize_player(d, 1)};
    const std::array<std::array<int, kNumArchClusters>, kNumPlayers> cvp = {
        compute_archetype_vp(d, 0, sum[0], sum[1]),
        compute_archetype_vp(d, 1, sum[1], sum[0])};

    std::array<double, kNumArchClusters> vp_share{};
    for (int k = 0; k < kNumArchClusters; ++k) {
      const double s0 = static_cast<double>(cvp[0][at(k)]) /
                        static_cast<double>(std::max(1, d.scores[0]));
      const double s1 = static_cast<double>(cvp[1][at(k)]) /
                        static_cast<double>(std::max(1, d.scores[1]));
      vp_share[at(k)] = 0.5 * (s0 + s1);
    }

    double win_arch[kNumArchClusters] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double win_arch_mixed = 0.0;
    double win_draw = 0.0;
    double win_top_share = 0.0;
    if (d.scores[0] == d.scores[1]) {
      win_draw = 1.0;
    } else {
      const int w = (d.scores[0] > d.scores[1]) ? 0 : 1;
      const int total = std::max(1, d.scores[w]);
      int c_max = 0;
      for (int k = 1; k < kNumArchClusters; ++k) {
        if (cvp[at(w)][at(k)] > cvp[at(w)][at(c_max)]) c_max = k;
      }
      win_top_share = static_cast<double>(cvp[at(w)][at(c_max)]) / static_cast<double>(total);
      if (win_top_share < 0.34) {
        win_arch_mixed = 1.0;
      } else {
        win_arch[c_max] = 1.0;
      }
    }

    const int idx_deer = reg_tag_bit_index(kTagDeer);
    const int idx_bird = reg_tag_bit_index(kTagBird);
    const int idx_bat = reg_tag_bit_index(kTagBat);
    const int idx_bfly = reg_tag_bit_index(kTagButterfly);
    const int idx_amph = reg_tag_bit_index(kTagAmphibian);

    return {
        {"avg_score", 0.5 * static_cast<double>(d.scores[0] + d.scores[1])},
        {"score_diff", static_cast<double>(std::abs(d.scores[0] - d.scores[1]))},
        {"turns", static_cast<double>(d.turn_number)},
        {"avg_trees", 0.5 * static_cast<double>(d.tree_count[0] + d.tree_count[1])},
        {"avg_cave", 0.5 * static_cast<double>(d.cave_count[0] + d.cave_count[1])},
        {"winters", static_cast<double>(d.winter_revealed)},
        {"expansion_mask", static_cast<double>(d.expansion_mask())},
        {"has_alpine", d.has_alpine != 0 ? 1.0 : 0.0},
        {"has_woodland", d.has_woodland != 0 ? 1.0 : 0.0},
        {"win_arch_deer_wolf", win_arch[kArchDeerWolf]},
        {"win_arch_tree_shrub", win_arch[kArchTreeShrub]},
        {"win_arch_canopy_bat", win_arch[kArchCanopyBat]},
        {"win_arch_butterfly_plant", win_arch[kArchButterflyPlant]},
        {"win_arch_cave_predator", win_arch[kArchCavePredator]},
        {"win_arch_mixed", win_arch_mixed},
        {"win_draw", win_draw},
        {"win_top_share", win_top_share},
        {"vp_deer_wolf", vp_share[kArchDeerWolf]},
        {"vp_tree_shrub", vp_share[kArchTreeShrub]},
        {"vp_canopy_bat", vp_share[kArchCanopyBat]},
        {"vp_butterfly_plant", vp_share[kArchButterflyPlant]},
        {"vp_cave_predator", vp_share[kArchCavePredator]},
        {"cnt_deer", 0.5 * static_cast<double>(sum[0].tag_counts[at(idx_deer)] + sum[1].tag_counts[at(idx_deer)])},
        {"cnt_wolf", 0.5 * static_cast<double>(sum[0].species_counts[at(kSpWolf)] + sum[1].species_counts[at(kSpWolf)])},
        {"cnt_birds", 0.5 * static_cast<double>(sum[0].tag_counts[at(idx_bird)] + sum[1].tag_counts[at(idx_bird)])},
        {"cnt_bats", 0.5 * static_cast<double>(sum[0].tag_counts[at(idx_bat)] + sum[1].tag_counts[at(idx_bat)])},
        {"cnt_butterflies", 0.5 * static_cast<double>(sum[0].tag_counts[at(idx_bfly)] + sum[1].tag_counts[at(idx_bfly)])},
        {"cnt_amphibians", 0.5 * static_cast<double>(sum[0].tag_counts[at(idx_amph)] + sum[1].tag_counts[at(idx_amph)])},
        {"cnt_shrubs", 0.5 * static_cast<double>(sum[0].shrub_total + sum[1].shrub_total)},
    };
  };

  return b;
}

board_ai::GameRegistrar g_forestshuffle_registrar(
    "forestshuffle", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle", ForestShuffleMixMode::kFixedBoth, seed,
                                /*use_v1_encoder=*/false);
    });
board_ai::GameRegistrar g_forestshuffle_both_registrar(
    "forestshuffle_both", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_both", ForestShuffleMixMode::kFixedBoth, seed,
                                /*use_v1_encoder=*/false);
    });
board_ai::GameRegistrar g_forestshuffle_base_registrar(
    "forestshuffle_base", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_base", ForestShuffleMixMode::kFixedBase, seed,
                                /*use_v1_encoder=*/false);
    });
board_ai::GameRegistrar g_forestshuffle_alpine_registrar(
    "forestshuffle_alpine", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_alpine", ForestShuffleMixMode::kFixedAlpine, seed,
                                /*use_v1_encoder=*/false);
    });
board_ai::GameRegistrar g_forestshuffle_woodland_registrar(
    "forestshuffle_woodland", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_woodland", ForestShuffleMixMode::kFixedWoodland,
                                seed, /*use_v1_encoder=*/false);
    });
board_ai::GameRegistrar g_forestshuffle_mix_registrar(
    "forestshuffle_mix", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_mix", ForestShuffleMixMode::kMixAll, seed,
                                /*use_v1_encoder=*/false);
    });

board_ai::GameRegistrar g_forestshuffle_v1_registrar(
    "forestshuffle_v1", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_v1", ForestShuffleMixMode::kFixedBoth, seed,
                                /*use_v1_encoder=*/true);
    });
board_ai::GameRegistrar g_forestshuffle_v1_both_registrar(
    "forestshuffle_v1_both", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_v1_both", ForestShuffleMixMode::kFixedBoth, seed,
                                /*use_v1_encoder=*/true);
    });
board_ai::GameRegistrar g_forestshuffle_v1_base_registrar(
    "forestshuffle_v1_base", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_v1_base", ForestShuffleMixMode::kFixedBase, seed,
                                /*use_v1_encoder=*/true);
    });
board_ai::GameRegistrar g_forestshuffle_v1_alpine_registrar(
    "forestshuffle_v1_alpine", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_v1_alpine", ForestShuffleMixMode::kFixedAlpine, seed,
                                /*use_v1_encoder=*/true);
    });
board_ai::GameRegistrar g_forestshuffle_v1_woodland_registrar(
    "forestshuffle_v1_woodland", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_v1_woodland", ForestShuffleMixMode::kFixedWoodland,
                                seed, /*use_v1_encoder=*/true);
    });
board_ai::GameRegistrar g_forestshuffle_v1_mix_registrar(
    "forestshuffle_v1_mix", [](std::uint64_t seed) {
      return make_forestshuffle("forestshuffle_v1_mix", ForestShuffleMixMode::kMixAll, seed,
                                /*use_v1_encoder=*/true);
    });

}  // namespace

}  // namespace board_ai::forestshuffle
