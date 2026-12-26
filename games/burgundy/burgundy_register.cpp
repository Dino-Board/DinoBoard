#include <algorithm>
#include <any>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fstream>
#include <regex>

#include "../../engine/core/game_registry.h"
#include "../../heuristic/heuristic_config.h"
#include "../../heuristic/mcts_pv_heuristic.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/core/viz_runtime.h"
#include "../../heuristic/random_heuristic.h"
#include "burgundy_encoder.h"
#include "burgundy_rules.h"
#include "burgundy_state.h"
#include "heuristic/burgundy_rule_heuristic.h"

namespace {

using board_ai::ActionId;
using board_ai::AnyMap;
using board_ai::IGameState;
using board_ai::PublicEventTrace;
using namespace board_ai::burgundy;

inline size_t at(int i) { return static_cast<size_t>(i); }

static const char* const kColorNames[kNumColors] = {
    "building", "livestock", "knowledge", "castle", "mine", "ship"};
static const char* const kBuildingNames[kNumBuildings] = {
    "market", "carpenter", "church", "warehouse",
    "boarding_house", "bank", "town_hall", "watchtower"};
static const char* const kAnimalNames[kNumAnimals] = {
    "sheep", "cattle", "pig", "chicken"};

[[maybe_unused]] std::string tile_name(int tid) {
  if (tid < 0) return "empty";
  int col = tile_color(tid);
  if (col == kColBuilding) return std::string("building:") + kBuildingNames[tile_building(tid)];
  if (col == kColLivestock) return std::string("livestock:") + kAnimalNames[tile_animal(tid)] + ":" + std::to_string(tile_animal_count(tid));
  if (col == kColKnowledge) return "knowledge:" + std::to_string(tile_knowledge(tid));
  if (col == kColCastle) return "castle";
  if (col == kColMine) return "mine";
  if (col == kColShip) return "ship";
  return "unknown";
}

AnyMap serialize_burgundy(const IGameState& state) {
  const auto& d = board_ai::checked_cast<BurgundyState>(state).data;
  AnyMap m;
  m["board_id"] = std::any(static_cast<int>(d.board_id));
  m["board_number"] = std::any(static_cast<int>(d.board_id + 1));
  m["player_board_id"] = std::any(std::vector<int>{d.player_board_id[0], d.player_board_id[1]});
  m["is_1st_edition"] = std::any(d.is_1st_edition ? 1 : 0);
  m["current_player"] = std::any(static_cast<int>(d.current_player));
  m["is_terminal"] = std::any(d.terminal);
  m["winner"] = std::any(static_cast<int>(d.winner));
  m["num_players"] = std::any(kNumPlayers);
  m["phase"] = std::any(static_cast<int>(d.phase));
  m["round"] = std::any(static_cast<int>(d.round));
  m["turn_in_round"] = std::any(static_cast<int>(d.turn_in_round));
  m["white_die"] = std::any(static_cast<int>(d.white_die));
  m["free_actions"] = std::any(static_cast<int>(d.free_actions));
  m["bought_this_turn"] = std::any(static_cast<int>(d.bought_this_turn));
  m["pending_len"] = std::any(static_cast<int>(d.pending_len));
  m["pending_kind"] = std::any(static_cast<int>(d.top_pending().kind));
  m["pending_param0"] = std::any(static_cast<int>(d.top_pending().param0));
  m["pending_param1"] = std::any(static_cast<int>(d.top_pending().param1));

  std::vector<int> scores = {static_cast<int>(d.players[0].vp), static_cast<int>(d.players[1].vp)};
  m["scores"] = std::any(scores);

  std::vector<int> round_order = {static_cast<int>(d.round_order[0]), static_cast<int>(d.round_order[1])};
  m["round_order"] = std::any(round_order);

  std::vector<int> depots(kTotalDepotSlots);
  for (int i = 0; i < kTotalDepotSlots; ++i) depots[at(i)] = d.depot_tiles[at(i)];
  m["depot_tiles"] = std::any(depots);

  std::vector<int> black(kBlackSlots2P);
  for (int i = 0; i < kBlackSlots2P; ++i) black[at(i)] = d.black_tiles[at(i)];
  m["black_tiles"] = std::any(black);

  std::vector<std::any> dep_goods;
  for (int dep = 0; dep < kNumDepots; ++dep) {
    std::vector<int> g(kNumGoodsColors);
    for (int c = 0; c < kNumGoodsColors; ++c) g[at(c)] = d.depot_goods[at(dep)][at(c)];
    dep_goods.push_back(std::any(std::move(g)));
  }
  m["depot_goods"] = std::any(dep_goods);

  std::vector<int> prg(kNumRounds);
  for (int r = 0; r < kNumRounds; ++r) prg[at(r)] = d.phase_round_goods[at(r)];
  m["phase_round_goods"] = std::any(prg);

  std::vector<int> cbc(kNumColors);
  for (int c = 0; c < kNumColors; ++c) cbc[at(c)] = d.color_bonus_claimed[at(c)];
  m["color_bonus_claimed"] = std::any(cbc);

  std::vector<int> rbag(kNumTileKinds), bbag(kNumTileKinds), gbag(kNumGoodsColors);
  for (int i = 0; i < kNumTileKinds; ++i) {
    rbag[at(i)] = d.regular_bag[at(i)];
    bbag[at(i)] = d.black_bag[at(i)];
  }
  for (int c = 0; c < kNumGoodsColors; ++c) gbag[at(c)] = d.goods_bag[at(c)];
  m["regular_bag"] = std::any(rbag);
  m["black_bag"] = std::any(bbag);
  m["goods_bag"] = std::any(gbag);

  std::vector<AnyMap> players;
  for (int p = 0; p < kNumPlayers; ++p) {
    const auto& ps = d.players[at(p)];
    AnyMap pm;
    pm["vp"] = std::any(static_cast<int>(ps.vp));
    pm["silver"] = std::any(static_cast<int>(ps.silver));
    pm["workers"] = std::any(static_cast<int>(ps.workers));
    pm["bridge_pos"] = std::any(static_cast<int>(ps.bridge_pos));
    pm["bridge_prio"] = std::any(static_cast<int>(ps.bridge_prio));
    pm["bonus_tiles_count"] = std::any(static_cast<int>(ps.bonus_tiles_count));
    pm["mines_count"] = std::any(static_cast<int>(ps.mines_count));
    pm["empty_hex_count"] = std::any(ps.empty_hex_count());
    pm["knowledge_mask"] = std::any(static_cast<int>(ps.knowledge_mask));
    pm["dice"] = std::any(std::vector<int>{d.dice[at(p)][0], d.dice[at(p)][1]});

    std::vector<int> duchy(kNumHexes);
    for (int h = 0; h < kNumHexes; ++h) duchy[at(h)] = ps.duchy[at(h)];
    pm["duchy"] = std::any(duchy);

    std::vector<int> storage(kStorageCap);
    for (int s = 0; s < kStorageCap; ++s) storage[at(s)] = ps.storage[at(s)];
    pm["storage"] = std::any(storage);

    std::vector<int> goods(kNumGoodsColors), sold(kNumGoodsColors);
    for (int c = 0; c < kNumGoodsColors; ++c) {
      goods[at(c)] = ps.goods[at(c)];
      sold[at(c)] = ps.sold_goods[at(c)];
    }
    pm["goods"] = std::any(goods);
    pm["sold_goods"] = std::any(sold);

    std::vector<int> scat(6);
    for (int i = 0; i < 6; ++i) scat[at(i)] = ps.score_cat[at(i)];
    pm["score_cat"] = std::any(scat);
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(players);
  return m;
}

AnyMap describe_burgundy(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  if (action >= kActTakeD0Base && action < kActTakeD0Base + kTotalDepotSlots) {
    int s = action - kActTakeD0Base;
    m["type"] = std::any(std::string("take_tile_d0"));
    m["depot"] = std::any(s / kDepotSlots2P + 1);
    m["slot"] = std::any(s % kDepotSlots2P);
    m["label"] = std::any("Take D" + std::to_string(s / 2 + 1) + "[" + std::to_string(s % 2) + "] (d0)");
  } else if (action >= kActTakeD1Base && action < kActTakeD1Base + kTotalDepotSlots) {
    int s = action - kActTakeD1Base;
    m["type"] = std::any(std::string("take_tile_d1"));
    m["depot"] = std::any(s / kDepotSlots2P + 1);
    m["slot"] = std::any(s % kDepotSlots2P);
    m["label"] = std::any("Take D" + std::to_string(s / 2 + 1) + "[" + std::to_string(s % 2) + "] (d1)");
  } else if (action >= kActSellD0Base && action < kActSellD0Base + kNumGoodsColors) {
    int c = action - kActSellD0Base;
    m["type"] = std::any(std::string("sell_goods_d0"));
    m["goods_color"] = std::any(c + 1);
    m["label"] = std::any("Sell goods #" + std::to_string(c + 1) + " (d0)");
  } else if (action >= kActSellD1Base && action < kActSellD1Base + kNumGoodsColors) {
    int c = action - kActSellD1Base;
    m["type"] = std::any(std::string("sell_goods_d1"));
    m["goods_color"] = std::any(c + 1);
    m["label"] = std::any("Sell goods #" + std::to_string(c + 1) + " (d1)");
  } else if (action == kActWorkersD0 || action == kActWorkersD1) {
    m["type"] = std::any(std::string(action == kActWorkersD0 ? "take_workers_d0" : "take_workers_d1"));
    m["label"] = std::any(std::string(action == kActWorkersD0 ? "Take workers (d0)" : "Take workers (d1)"));
  } else if (action >= kActPlaceSlotD0Base && action < kActPlaceSlotD0Base + kStorageCap) {
    int s = action - kActPlaceSlotD0Base;
    m["type"] = std::any(std::string("place_slot_d0"));
    m["storage_slot"] = std::any(s);
    m["label"] = std::any("Place storage[" + std::to_string(s) + "] (d0)");
  } else if (action >= kActPlaceSlotD1Base && action < kActPlaceSlotD1Base + kStorageCap) {
    int s = action - kActPlaceSlotD1Base;
    m["type"] = std::any(std::string("place_slot_d1"));
    m["storage_slot"] = std::any(s);
    m["label"] = std::any("Place storage[" + std::to_string(s) + "] (d1)");
  } else if (action >= kActPlaceHexBase && action < kActPlaceHexBase + kNumHexes) {
    int h = action - kActPlaceHexBase;
    m["type"] = std::any(std::string("place_hex"));
    m["hex"] = std::any(h);
    m["die"] = std::any(static_cast<int>(kUniversalHexDie[at(h)]));
    m["label"] = std::any("Place at hex #" + std::to_string(h) + " (die " + std::to_string(kUniversalHexDie[at(h)]) + ")");
  } else if (action >= kActBuyBlackSilverBase && action < kActBuyBlackSilverBase + kBlackSlots2P) {
    int s = action - kActBuyBlackSilverBase;
    m["type"] = std::any(std::string("buy_black_silver"));
    m["black_slot"] = std::any(s);
    m["label"] = std::any("Buy black[" + std::to_string(s) + "] (2 silver)");
  } else if (action >= kActBuyDepotSilverBase && action < kActBuyDepotSilverBase + kTotalDepotSlots) {
    int s = action - kActBuyDepotSilverBase;
    m["type"] = std::any(std::string("buy_depot_silver"));
    m["depot_slot"] = std::any(s);
    m["label"] = std::any("Buy depot[" + std::to_string(s) + "] (2 silver)");
  } else if (action >= kActBuyAnyWorkersBase && action < kActBuyAnyWorkersBase + kTotalDepotSlots + kBlackSlots2P) {
    int s = action - kActBuyAnyWorkersBase;
    m["type"] = std::any(std::string("buy_any_workers"));
    m["slot"] = std::any(s);
    m["label"] = std::any("Buy slot[" + std::to_string(s) + "] (2 workers)");
  } else if (action >= kActDiscardStorageBase && action < kActDiscardStorageBase + kStorageCap) {
    int s = action - kActDiscardStorageBase;
    m["type"] = std::any(std::string("discard_storage"));
    m["storage_slot"] = std::any(s);
    m["label"] = std::any("Discard storage[" + std::to_string(s) + "]");
  } else if (action >= kActShipDepotBase && action < kActShipDepotBase + kNumDepots) {
    int dep = action - kActShipDepotBase;
    m["type"] = std::any(std::string("ship_depot"));
    m["depot"] = std::any(dep + 1);
    m["label"] = std::any("Ship take goods D" + std::to_string(dep + 1));
  } else if (action >= kActShipPairBase && action < kActShipPairBase + kNumDepots) {
    int dep = action - kActShipPairBase;
    m["type"] = std::any(std::string("ship_depot_pair"));
    m["depot"] = std::any(dep + 1);
    m["label"] = std::any("Ship take goods D" + std::to_string(dep + 1) + "+D" + std::to_string((dep + 1) % 6 + 1));
  } else if (action >= kActShipKeepColorBase && action < kActShipKeepColorBase + kNumGoodsColors) {
    int c = action - kActShipKeepColorBase;
    m["type"] = std::any(std::string("ship_keep_color"));
    m["goods_color"] = std::any(c + 1);
    m["label"] = std::any("Ship keep goods #" + std::to_string(c + 1));
  } else if (action == kActSkipOrEnd) {
    m["type"] = std::any(std::string("skip_or_end"));
    m["label"] = std::any(std::string("Skip / End turn"));
  } else {
    m["type"] = std::any(std::string("unknown"));
    m["label"] = std::any("Unknown(" + std::to_string(action) + ")");
  }
  return m;
}

std::vector<std::pair<std::string, std::map<std::string, std::any>>>
extract_events_burgundy(const IGameState& before_ig, ActionId action,
                        const IGameState& after_ig, int /*perspective*/) {
  std::vector<std::pair<std::string, std::map<std::string, std::any>>> events;
  const auto& sb = static_cast<const BurgundyState&>(before_ig);
  const auto& sa = static_cast<const BurgundyState&>(after_ig);
  std::map<std::string, std::any> ev;
  ev["actor"] = sb.current_player();
  ev["action"] = action;
  ev["phase"] = static_cast<int>(sa.data.phase);
  ev["round"] = static_cast<int>(sa.data.round);
  events.emplace_back("action", std::move(ev));
  return events;
}

// External state injector for exact differential testing:
//   "set_edition <0|1|2019|1st>"
//   "set_board <12 depot_tiles> <4 black_tiles> <white_die> <p0_d0> <p0_d1> <p1_d0> <p1_d1>"
//   "set_round_dice <white_die> <p0_d0> <p0_d1> <p1_d0> <p1_d1>"
//   "set_start_goods <p0_g0> <p0_g1> <p0_g2> <p1_g0> <p1_g1> <p1_g2>"
//   "set_phase_goods <g0> <g1> <g2> <g3> <g4>"
void load_burgundy_external(IGameState& state, const std::string& spec) {
  auto& st = board_ai::checked_cast<BurgundyState>(state);
  auto& d = st.data;
  std::istringstream iss(spec);
  std::string cmd;
  iss >> cmd;
  if (cmd == "set_edition") {
    std::string val;
    iss >> val;
    if (val == "1" || val == "1st" || val == "true" || val == "2011" || val == "first") {
      d.is_1st_edition = true;
    } else if (val == "0" || val == "2019" || val == "false" || val == "2nd") {
      d.is_1st_edition = false;
    } else {
      throw std::invalid_argument("burgundy external_state_loader: invalid set_edition value '" + val + "'");
    }
    return;
  }
  if (cmd == "set_duchy_and_start") {
    int bid = 0, h0 = kStartCastleHex, h1 = kStartCastleHex;
    iss >> bid >> h0 >> h1;
    d.board_id = static_cast<int8_t>(std::max(0, std::min(kNumBoards - 1, bid)));
    d.player_board_id = {d.board_id, d.board_id};
    int hs[2] = {h0, h1};
    for (int p = 0; p < kNumPlayers; ++p) {
      d.players[at(p)].duchy.fill(-1);
      d.players[at(p)].duchy[at(hs[p])] = kTileCastle;
      d.players[at(p)].filled_mask = (uint64_t{1} << hs[p]);
    }
    d.pending_len = 0;
    d.current_player = 0;
    return;
  }
  if (cmd == "set_board") {
    for (int i = 0; i < kTotalDepotSlots; ++i) { int v = -1; iss >> v; d.depot_tiles[at(i)] = static_cast<int8_t>(v); }
    for (int i = 0; i < kBlackSlots2P; ++i) { int v = -1; iss >> v; d.black_tiles[at(i)] = static_cast<int8_t>(v); }
    int wd = 1, a0 = 1, b0 = 1, a1 = 1, b1 = 1;
    iss >> wd >> a0 >> b0 >> a1 >> b1;
    if (a0 > b0) std::swap(a0, b0);
    if (a1 > b1) std::swap(a1, b1);
    d.white_die = static_cast<int8_t>(wd);
    d.dice[0] = {static_cast<int8_t>(a0), static_cast<int8_t>(b0)};
    d.dice[1] = {static_cast<int8_t>(a1), static_cast<int8_t>(b1)};
    return;
  }
  if (cmd == "set_round_dice") {
    int wd = 1, a0 = 1, b0 = 1, a1 = 1, b1 = 1;
    iss >> wd >> a0 >> b0 >> a1 >> b1;
    if (a0 > b0) std::swap(a0, b0);
    if (a1 > b1) std::swap(a1, b1);
    d.white_die = static_cast<int8_t>(wd);
    d.dice[0] = {static_cast<int8_t>(a0), static_cast<int8_t>(b0)};
    d.dice[1] = {static_cast<int8_t>(a1), static_cast<int8_t>(b1)};
    return;
  }
  if (cmd == "set_start_goods") {
    for (int p = 0; p < kNumPlayers; ++p) {
      d.players[at(p)].goods.fill(0);
      for (int i = 0; i < 3; ++i) {
        int g = 0; iss >> g;
        if (g >= 0 && g < kNumGoodsColors) d.players[at(p)].goods[at(g)] += 1;
      }
    }
    return;
  }
  if (cmd == "set_phase_goods") {
    for (int r = 0; r < kNumRounds; ++r) { int g = -1; iss >> g; d.phase_round_goods[at(r)] = static_cast<int8_t>(g); }
    return;
  }
  throw std::invalid_argument("burgundy external_state_loader: unknown command '" + cmd + "'");
}

enum class EncoderChoice { kDefault = 0, kV2Surgical = 1, kV3 = 2 };

EncoderChoice game_config_encoder_choice() {
  static const EncoderChoice kChoice = []() {
    for (const char* p : {"games/burgundy/config/game.json", "../games/burgundy/config/game.json"}) {
      std::ifstream ifs(p);
      if (!ifs.good()) continue;
      std::ostringstream oss;
      oss << ifs.rdbuf();
      const std::string text = oss.str();
      static const std::regex re_v3(R"re("encoder_version"\s*:\s*3(?![0-9]))re");
      static const std::regex re_v2_fix_num(R"re("encoder_version"\s*:\s*21(?![0-9]))re");
      static const std::regex re_v2_fix_str(R"re("encoder_version"\s*:\s*"(?:2_fix|v2_fix)")re");
      if (std::regex_search(text, re_v3)) return EncoderChoice::kV3;
      if (std::regex_search(text, re_v2_fix_num) || std::regex_search(text, re_v2_fix_str)) {
        return EncoderChoice::kV2Surgical;
      }
      return EncoderChoice::kDefault;
    }
    return EncoderChoice::kDefault;
  }();
  return kChoice;
}

board_ai::GameBundle make_burgundy(
    const std::string& game_id,
    std::uint64_t seed,
    BurgundyState::EditionMode mode = BurgundyState::EditionMode::k2019,
    EncoderChoice forced_encoder = EncoderChoice::kDefault) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<BurgundyState>(mode);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<BurgundyRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  const EncoderChoice enc_choice =
      (forced_encoder != EncoderChoice::kDefault) ? forced_encoder : game_config_encoder_choice();
  if (enc_choice == EncoderChoice::kV3) {
    b.encoder = std::make_unique<BurgundyTokenEncoderV3>();
  } else if (enc_choice == EncoderChoice::kV2Surgical) {
    b.encoder = std::make_unique<BurgundyTokenEncoderV2Surgical>();
  } else {
    b.encoder = std::make_unique<BurgundyTokenEncoder>();
  }
  b.state_serializer = serialize_burgundy;
  b.action_descriptor = describe_burgundy;
  b.heuristics.register_named("rule_v1", std::make_unique<BurgundyRuleHeuristic>("rule_v1"));
  b.heuristics.register_named("random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  // Optional V1 ONNX MCTS teacher (uses V1 56-dim encoder so V2 can bootstrap lightly from V1 & eval against V1!)
  {
    const auto hc_v1 = board_ai::heuristic::load_mcts_pv_heuristic_config(
        "burgundy", "v1_teacher_mcts", /*require_model_path=*/true);
    if (std::ifstream(hc_v1.model_path).good()) {
      static const BurgundyTokenEncoderV1 v1_tok_encoder;
      b.heuristics.register_named(
          "v1_teacher_mcts",
          board_ai::heuristic::MctsPVHeuristic::make_from_onnx(
              "v1_teacher_mcts", hc_v1.model_path, &v1_tok_encoder, b.value_model.get(),
              hc_v1.simulations, hc_v1.c_puct, hc_v1.world_cap, hc_v1.leaf_batch_size));
    }
  }

  b.install_event_protocol(
      extract_events_burgundy,
      []() -> const board_ai::viz::VisibilitySchema& { return BurgundyState::schema(); });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& d = board_ai::checked_cast<BurgundyState>(state).data;
    if (d.terminal) return d.winner;
    const float v0 = evaluate_burgundy_position(d, 0);
    if (v0 > 1e-4f) return 0;
    if (v0 < -1e-4f) return 1;
    return -1;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<BurgundyState>(state).data;
    return {static_cast<float>(d.players[0].vp), static_cast<float>(d.players[1].vp)};
  };

  // 6-category score breakdown per seat: Area, ColorBonus, Livestock, SoldGoods, Watchtower+Res, KnowledgeEndgame
  b.score_breakdown_categories = 6;
  b.final_score_breakdown_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& d = board_ai::checked_cast<BurgundyState>(state).data;
    std::vector<float> out;
    out.reserve(kNumPlayers * 6);
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int c = 0; c < 6; ++c) {
        out.push_back(static_cast<float>(d.players[at(p)].score_cat[at(c)]));
      }
    }
    return out;
  };

  b.episode_stats_extractor = [](const IGameState& final_state, const IGameState& /*initial_state*/,
                                 const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& d = board_ai::checked_cast<BurgundyState>(final_state).data;
    const auto& p0 = d.players[0];
    const auto& p1 = d.players[1];
    std::array<std::array<int, kNumBuildings>, kNumPlayers> bld{};
    std::array<int, kNumPlayers> bld_tot{0, 0};
    for (int s = 0; s < kNumPlayers; ++s) {
      const auto& ps = d.players[at(s)];
      uint64_t m = ps.filled_mask;
      while (m != 0) {
        const int h = __builtin_ctzll(m);
        m &= (m - 1);
        const int b_id = tile_building(ps.duchy[at(h)]);
        if (b_id >= 0 && b_id < kNumBuildings) {
          ++bld[at(s)][at(b_id)];
          ++bld_tot[at(s)];
        }
      }
    }
    std::map<std::string, double> stats = {
        {"max_vp", static_cast<double>(std::max(p0.vp, p1.vp))},
        {"min_vp", static_cast<double>(std::min(p0.vp, p1.vp))},
        {"mean_vp", 0.5 * static_cast<double>(p0.vp + p1.vp)},
        {"area_vp", 0.5 * static_cast<double>(p0.score_cat[0] + p1.score_cat[0])},
        {"bonus_vp", 0.5 * static_cast<double>(p0.score_cat[1] + p1.score_cat[1])},
        {"livestock_vp", 0.5 * static_cast<double>(p0.score_cat[2] + p1.score_cat[2])},
        {"goods_vp", 0.5 * static_cast<double>(p0.score_cat[3] + p1.score_cat[3])},
        {"knowledge_vp", 0.5 * static_cast<double>(p0.score_cat[5] + p1.score_cat[5])},
        {"filled_hexes", 0.5 * static_cast<double>((kNumHexes - p0.empty_hex_count()) +
                                                    (kNumHexes - p1.empty_hex_count()))},
        {"bldg_placed", 0.5 * static_cast<double>(bld_tot[0] + bld_tot[1])},
    };
    for (int b_id = 0; b_id < kNumBuildings; ++b_id) {
      const std::string suf = std::to_string(b_id);
      stats["_s0_bld_" + suf] = static_cast<double>(bld[0][at(b_id)]);
      stats["_s1_bld_" + suf] = static_cast<double>(bld[1][at(b_id)]);
    }
    return stats;
  };

  b.external_state_loader = load_burgundy_external;
  return b;
}

board_ai::GameRegistrar reg_burgundy("burgundy", [](std::uint64_t seed) {
  return make_burgundy("burgundy", seed, BurgundyState::EditionMode::k2019);
});
board_ai::GameRegistrar reg_burgundy_1st("burgundy_1st", [](std::uint64_t seed) {
  return make_burgundy("burgundy_1st", seed, BurgundyState::EditionMode::kFirst);
});
board_ai::GameRegistrar reg_burgundy_mix("burgundy_mix", [](std::uint64_t seed) {
  return make_burgundy("burgundy_mix", seed, BurgundyState::EditionMode::kMixed50);
});
board_ai::GameRegistrar reg_burgundy_v3("burgundy_v3", [](std::uint64_t seed) {
  return make_burgundy("burgundy_v3", seed, BurgundyState::EditionMode::k2019, EncoderChoice::kV3);
});
board_ai::GameRegistrar reg_burgundy_1st_v3("burgundy_1st_v3", [](std::uint64_t seed) {
  return make_burgundy("burgundy_1st_v3", seed, BurgundyState::EditionMode::kFirst, EncoderChoice::kV3);
});
board_ai::GameRegistrar reg_burgundy_mix_v3("burgundy_mix_v3", [](std::uint64_t seed) {
  return make_burgundy("burgundy_mix_v3", seed, BurgundyState::EditionMode::kMixed50, EncoderChoice::kV3);
});
board_ai::GameRegistrar reg_burgundy_v2_fix("burgundy_v2_fix", [](std::uint64_t seed) {
  return make_burgundy("burgundy_v2_fix", seed, BurgundyState::EditionMode::k2019, EncoderChoice::kV2Surgical);
});
board_ai::GameRegistrar reg_burgundy_1st_v2_fix("burgundy_1st_v2_fix", [](std::uint64_t seed) {
  return make_burgundy("burgundy_1st_v2_fix", seed, BurgundyState::EditionMode::kFirst, EncoderChoice::kV2Surgical);
});
board_ai::GameRegistrar reg_burgundy_mix_v2_fix("burgundy_mix_v2_fix", [](std::uint64_t seed) {
  return make_burgundy("burgundy_mix_v2_fix", seed, BurgundyState::EditionMode::kMixed50, EncoderChoice::kV2Surgical);
});

}  // namespace
