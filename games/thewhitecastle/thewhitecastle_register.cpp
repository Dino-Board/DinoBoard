#include <algorithm>
#include <any>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/snapshot_io.h"
#include "../../engine/core/viz_runtime.h"
#include "../../heuristic/random_heuristic.h"
#include "heuristic/thewhitecastle_rule_heuristic.h"
#include "thewhitecastle_belief.h"
#include "thewhitecastle_data.h"
#include "thewhitecastle_encoder.h"
#include "thewhitecastle_rules.h"
#include "thewhitecastle_state.h"

namespace board_ai::thewhitecastle {

namespace {

inline std::size_t uz(int i) noexcept { return static_cast<std::size_t>(i); }

std::string color_label(DieColor c) {
  switch (c) {
    case kColorRed:
      return "red";
    case kColorBlack:
      return "black";
    case kColorWhite:
      return "white";
    default:
      return "any";
  }
}

std::string space_label(int space) {
  switch (space) {
    case kSpaceSteward0:
      return "steward0";
    case kSpaceSteward1:
      return "steward1";
    case kSpaceSteward2:
      return "steward2";
    case kSpaceDiplomat0:
      return "diplomat0";
    case kSpaceDiplomat1:
      return "diplomat1";
    case kSpaceOutside0:
      return "outside0";
    case kSpaceOutside1:
      return "outside1";
    case kSpaceWell:
      return "well";
    case kSpaceDomainRed:
      return "domain_red";
    case kSpaceDomainBlack:
      return "domain_black";
    case kSpaceDomainWhite:
      return "domain_white";
    default:
      return "space_" + std::to_string(space);
  }
}

std::string phase_label(Phase p) {
  switch (p) {
    case Phase::kPhaseDraft:
      return "draft";
    case Phase::kPhaseMainTurn:
      return "main_turn";
    case Phase::kPhaseEndOfRound:
      return "end_of_round";
    case Phase::kPhaseGameOver:
      return "game_over";
  }
  return "unknown";
}

// ---- Minimal self-contained JSON parser for snapshot external_state_loader ----
struct JsonVal {
  enum class Kind { kNull, kBool, kNum, kStr, kArr, kObj };
  Kind kind = Kind::kNull;
  bool b = false;
  double num = 0.0;
  std::int64_t i64 = 0;
  std::string str;
  std::vector<JsonVal> arr;
  std::map<std::string, JsonVal> obj;

  const JsonVal* get(const std::string& key) const noexcept {
    if (kind != Kind::kObj) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
  int as_int(int def = 0) const noexcept {
    if (kind == Kind::kNum) return static_cast<int>(i64);
    if (kind == Kind::kBool) return b ? 1 : 0;
    return def;
  }
  std::int64_t as_i64(std::int64_t def = 0) const noexcept {
    if (kind == Kind::kNum) return i64;
    if (kind == Kind::kBool) return b ? 1 : 0;
    return def;
  }
  bool as_bool(bool def = false) const noexcept {
    if (kind == Kind::kBool) return b;
    if (kind == Kind::kNum) return i64 != 0;
    return def;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(const std::string& src) : s_(src) {}

  JsonVal parse() {
    skip_ws();
    JsonVal v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::invalid_argument("thewhitecastle snapshot json: trailing characters");
    }
    return v;
  }

 private:
  const std::string& s_;
  std::size_t pos_ = 0;

  void skip_ws() noexcept {
    while (pos_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) {
      throw std::invalid_argument("thewhitecastle snapshot json: unexpected EOF");
    }
    return s_[pos_];
  }

  char next() {
    char c = peek();
    ++pos_;
    return c;
  }

  void expect(char ch) {
    if (next() != ch) {
      throw std::invalid_argument(
          std::string("thewhitecastle snapshot json: expected '") + ch + "'");
    }
  }

  JsonVal parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_obj();
    if (c == '[') return parse_arr();
    if (c == '"') {
      JsonVal v;
      v.kind = JsonVal::Kind::kStr;
      v.str = parse_string();
      return v;
    }
    if (c == 't') {
      match_lit("true");
      JsonVal v;
      v.kind = JsonVal::Kind::kBool;
      v.b = true;
      return v;
    }
    if (c == 'f') {
      match_lit("false");
      JsonVal v;
      v.kind = JsonVal::Kind::kBool;
      v.b = false;
      return v;
    }
    if (c == 'n') {
      match_lit("null");
      return JsonVal{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    throw std::invalid_argument("thewhitecastle snapshot json: unexpected token");
  }

  void match_lit(const char* lit) {
    for (const char* p = lit; *p != '\0'; ++p) {
      expect(*p);
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      char c = next();
      if (c == '"') break;
      if (c == '\\') {
        char esc = next();
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return out;
  }

  JsonVal parse_number() {
    const std::size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() &&
           std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
    const std::string tok = s_.substr(start, pos_ - start);
    JsonVal v;
    v.kind = JsonVal::Kind::kNum;
    if (is_float) {
      v.num = std::strtod(tok.c_str(), nullptr);
      v.i64 = static_cast<std::int64_t>(v.num);
    } else {
      v.i64 = std::strtoll(tok.c_str(), nullptr, 10);
      v.num = static_cast<double>(v.i64);
    }
    return v;
  }

  JsonVal parse_arr() {
    expect('[');
    JsonVal v;
    v.kind = JsonVal::Kind::kArr;
    skip_ws();
    if (peek() == ']') {
      next();
      return v;
    }
    while (true) {
      v.arr.push_back(parse_value());
      skip_ws();
      char c = next();
      if (c == ']') break;
      if (c != ',') {
        throw std::invalid_argument("thewhitecastle snapshot json: expected ',' or ']'");
      }
    }
    return v;
  }

  JsonVal parse_obj() {
    expect('{');
    JsonVal v;
    v.kind = JsonVal::Kind::kObj;
    skip_ws();
    if (peek() == '}') {
      next();
      return v;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      v.obj.emplace(std::move(key), parse_value());
      skip_ws();
      char c = next();
      if (c == '}') break;
      if (c != ',') {
        throw std::invalid_argument("thewhitecastle snapshot json: expected ',' or '}'");
      }
    }
    return v;
  }
};

template <typename Arr>
void fill_int_array(const JsonVal* node, Arr& dst) {
  if (!node || node->kind != JsonVal::Kind::kArr) return;
  const std::size_t n = std::min(dst.size(), node->arr.size());
  for (std::size_t i = 0; i < n; ++i) {
    using Elem = typename Arr::value_type;
    dst[i] = static_cast<Elem>(node->arr[i].as_int());
  }
}

void fill_int_vec(const JsonVal* node, std::vector<int>& dst) {
  if (!node || node->kind != JsonVal::Kind::kArr) return;
  dst.clear();
  dst.reserve(node->arr.size());
  for (const auto& item : node->arr) {
    dst.push_back(item.as_int());
  }
}

void load_thewhitecastle_external(IGameState& state, const std::string& json) {
  auto& st = checked_cast<TheWhiteCastleState>(state);
  const JsonVal root = MiniJsonParser(json).parse();
  if (root.kind != JsonVal::Kind::kObj) {
    throw std::invalid_argument("thewhitecastle external_state_loader: expected JSON object");
  }

  TheWhiteCastleSnapshot snap = st.export_snapshot();
  if (const auto* v = root.get("num_players")) snap.num_players = v->as_int(snap.num_players);
  if (const auto* v = root.get("restrict_res4")) snap.restrict_res4 = v->as_bool(snap.restrict_res4);
  if (const auto* v = root.get("phase")) snap.phase = static_cast<Phase>(v->as_int());
  if (const auto* v = root.get("round")) snap.round = v->as_int(snap.round);
  if (const auto* v = root.get("turns_taken_in_round")) snap.turns_taken_in_round = v->as_int();
  if (const auto* v = root.get("current_player")) snap.current_player = v->as_int();
  if (const auto* v = root.get("game_first_player")) snap.game_first_player = v->as_int();
  if (const auto* v = root.get("terminal")) snap.terminal = v->as_bool();

  fill_int_array(root.get("turn_order"), snap.turn_order);

  if (const auto* dp = root.get("draft_pairs"); dp && dp->kind == JsonVal::Kind::kArr) {
    const std::size_t n = std::min(snap.draft_pairs.size(), dp->arr.size());
    for (std::size_t i = 0; i < n; ++i) {
      const auto& item = dp->arr[i];
      if (item.kind == JsonVal::Kind::kObj) {
        if (const auto* x = item.get("res_card_id")) snap.draft_pairs[i].res_card_id = static_cast<std::int8_t>(x->as_int());
        if (const auto* x = item.get("act_card_id")) snap.draft_pairs[i].act_card_id = static_cast<std::int8_t>(x->as_int());
        if (const auto* x = item.get("taken_by")) snap.draft_pairs[i].taken_by = static_cast<std::int8_t>(x->as_int(-1));
      }
    }
  }
  if (const auto* v = root.get("draft_step")) snap.draft_step = v->as_int();

  if (const auto* bd = root.get("bridge_dice"); bd && bd->kind == JsonVal::Kind::kArr) {
    for (std::size_t b = 0; b < std::min<std::size_t>(kNumBridges, bd->arr.size()); ++b) {
      fill_int_vec(&bd->arr[b], snap.bridge_dice[b]);
    }
  }
  if (const auto* v = root.get("bridge_single_right_mask")) {
    snap.bridge_single_right_mask = static_cast<std::uint8_t>(v->as_int(0));
  }
  if (const auto* ad = root.get("action_space_dice"); ad && ad->kind == JsonVal::Kind::kArr) {
    for (std::size_t s = 0; s < std::min<std::size_t>(kNumMainBoardRegularSpaces, ad->arr.size()); ++s) {
      fill_int_vec(&ad->arr[s], snap.action_space_dice[s]);
    }
  }
  fill_int_vec(root.get("well_dice"), snap.well_dice);

  fill_int_array(root.get("steward_slots"), snap.steward_slots);
  if (const auto* v = root.get("steward_deck_len")) snap.steward_deck_len = v->as_int(-1);
  fill_int_vec(root.get("steward_deck"), snap.steward_deck);

  fill_int_array(root.get("diplomat_slots"), snap.diplomat_slots);
  if (const auto* v = root.get("diplomat_deck_len")) snap.diplomat_deck_len = v->as_int(-1);
  fill_int_vec(root.get("diplomat_deck"), snap.diplomat_deck);

  if (const auto* v = root.get("daimyo_card_id")) snap.daimyo_card_id = v->as_int(1);
  fill_int_array(root.get("daimyo_slot_owner"), snap.daimyo_slot_owner);

  if (const auto* cr = root.get("courtiers_in_room"); cr && cr->kind == JsonVal::Kind::kArr) {
    for (std::size_t r = 0; r < std::min<std::size_t>(kNumCastleRooms, cr->arr.size()); ++r) {
      fill_int_array(&cr->arr[r], snap.courtiers_in_room[r]);
    }
  }

  fill_int_array(root.get("die_tile_ids"), snap.die_tile_ids);
  fill_int_array(root.get("yard_tile_ids"), snap.yard_tile_ids);
  fill_int_array(root.get("yard_tile_sides"), snap.yard_tile_sides);
  if (const auto* yw = root.get("yard_warriors"); yw && yw->kind == JsonVal::Kind::kArr) {
    for (std::size_t y = 0; y < std::min<std::size_t>(kNumTrainingYards, yw->arr.size()); ++y) {
      fill_int_array(&yw->arr[y], snap.yard_warriors[y]);
    }
  }

  fill_int_array(root.get("garden_card_ids"), snap.garden_card_ids);
  fill_int_array(root.get("garden_occupants"), snap.garden_occupants);

  if (const auto* ps = root.get("players"); ps && ps->kind == JsonVal::Kind::kArr) {
    const std::size_t np = std::min<std::size_t>(kMaxPlayers, ps->arr.size());
    for (std::size_t p = 0; p < np; ++p) {
      const auto& po = ps->arr[p];
      if (po.kind != JsonVal::Kind::kObj) continue;
      auto& dst = snap.players[p];
      if (const auto* x = po.get("food")) dst.food = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("iron")) dst.iron = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("pearl")) dst.pearl = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("seals")) dst.seals = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("coins")) dst.coins = static_cast<std::int16_t>(x->as_int());
      if (const auto* x = po.get("vp_during_game")) dst.vp_during_game = static_cast<std::int16_t>(x->as_int());
      if (const auto* x = po.get("courtiers_supply")) dst.courtiers_supply = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("gardeners_supply")) dst.gardeners_supply = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("warriors_supply")) dst.warriors_supply = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("action_card_kind")) dst.action_card_kind = static_cast<ActionCardKind>(x->as_int());
      if (const auto* x = po.get("action_card_id")) dst.action_card_id = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("decree_mask")) dst.decree_mask = static_cast<std::uint8_t>(x->as_int());
      fill_int_array(po.get("lantern_counts"), dst.lantern_counts);
      if (const auto* x = po.get("lantern_card_count")) dst.lantern_card_count = static_cast<std::uint8_t>(x->as_int());
      fill_int_array(po.get("unknown_lantern_by_group"), dst.unknown_lantern_by_group);
      fill_int_array(po.get("lantern_public_cards"), dst.lantern_public_cards);
      fill_int_array(po.get("domain_dice"), dst.domain_dice);
      fill_int_array(po.get("domain_row_used_die"), dst.domain_row_used_die);
      fill_int_array(po.get("domain_row_used_bonus"), dst.domain_row_used_bonus);
      if (const auto* x = po.get("passage_pos")) dst.passage_pos = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = po.get("passage_prio")) dst.passage_prio = static_cast<std::int16_t>(x->as_int());
      if (const auto* x = po.get("seal_exchange_flags")) dst.seal_exchange_flags = static_cast<std::uint8_t>(x->as_int());
      if (const auto* x = po.get("seals_exchanged_this_turn")) dst.seals_exchanged_this_turn = static_cast<std::uint8_t>(x->as_int());
    }
  }

  if (const auto* pend = root.get("pending"); pend && pend->kind == JsonVal::Kind::kArr) {
    snap.pending.clear();
    for (const auto& item : pend->arr) {
      if (item.kind != JsonVal::Kind::kObj) continue;
      PendingFrame pf;
      if (const auto* x = item.get("kind")) pf.kind = static_cast<std::int8_t>(x->as_int());
      if (const auto* x = item.get("player")) pf.player = static_cast<std::int8_t>(x->as_int());
      fill_int_array(item.get("params"), pf.params);
      snap.pending.push_back(pf);
    }
  }
  if (const auto* v = root.get("eor_bridge_idx")) snap.eor_bridge_idx = v->as_int();
  if (const auto* v = root.get("eor_garden_sub")) snap.eor_garden_sub = v->as_int();
  if (const auto* v = root.get("eor_turn_idx")) snap.eor_turn_idx = v->as_int();

  std::uint64_t seed = 0x5EED1234ULL;
  if (const auto* v = root.get("hidden_fill_seed")) {
    seed = static_cast<std::uint64_t>(v->as_i64(static_cast<std::int64_t>(seed)));
  }
  st.apply_snapshot(snap, seed);
}

std::string action_to_string(ActionId action) {
  if (action >= kActDraftPickBase && action < kActDraftPickBase + kActDraftPickCount) {
    return "DraftPick[pair=" + std::to_string(action - kActDraftPickBase) + "]";
  }
  if (action == kActGainFood) return "GainResource[food]";
  if (action == kActGainIron) return "GainResource[iron]";
  if (action == kActGainPearl) return "GainResource[pearl]";
  if (action >= kActPlaceDieBase && action < kActPlaceDieBase + kActPlaceDieCount) {
    int bridge = 0, end_right = 0, space = 0;
    decode_place_die_action(action, bridge, end_right, space);
    return "PlaceDie[bridge=" + color_label(static_cast<DieColor>(bridge)) +
           ", end=" + std::string(end_right ? "R" : "L") +
           ", space=" + space_label(space) + "]";
  }
  if (action >= kActChooseMatchingRowBase &&
      action < kActChooseMatchingRowBase + kActChooseMatchingRowCount) {
    return "ChooseMatchingRow[row=" +
           std::to_string(action - kActChooseMatchingRowBase) + "]";
  }
  if (action == kActChooseCourtier) return "ChooseClanAction[courtier]";
  if (action == kActChooseWarrior) return "ChooseClanAction[warrior]";
  if (action == kActChooseGardener) return "ChooseClanAction[gardener]";
  if (action == kActYardOrderLeftFirst) return "YardOrder[left_first]";
  if (action == kActYardOrderRightFirst) return "YardOrder[right_first]";
  if (action == kActCourtierEnterGate) return "Courtier[enter_gate]";
  if (action >= kActCourtierClimbBase &&
      action < kActCourtierMoveBase + kNumCourtierMoves) {
    const auto& mv = courtier_moves()[uz(action - kActCourtierMoveBase)];
    return "Courtier[climb " + std::to_string(static_cast<int>(mv.from_room)) +
           "->" + std::to_string(static_cast<int>(mv.to_room)) + "]";
  }
  if (action >= kActChooseLightBlockBase &&
      action < kActChooseLightBlockBase + kActChooseLightBlockCount) {
    return "ChooseLightBlock[idx=" +
           std::to_string(action - kActChooseLightBlockBase) + "]";
  }
  if (action >= kActChooseDaimyoSlotBase &&
      action < kActChooseDaimyoSlotBase + kActChooseDaimyoSlotCount) {
    return "ChooseDaimyoSlot[slot=" +
           std::to_string(action - kActChooseDaimyoSlotBase) + "]";
  }
  if (action >= kActAssignWarriorBase &&
      action < kActAssignWarriorBase + kActAssignWarriorCount) {
    return "AssignWarrior[yard=" +
           std::to_string(action - kActAssignWarriorBase) + "]";
  }
  if (action >= kActAssignGardenerBase &&
      action < kActAssignGardenerBase + kActAssignGardenerCount) {
    return "AssignGardener[slot=" +
           std::to_string(action - kActAssignGardenerBase) + "]";
  }
  if (action == kActPlantGardenPay) return "PlantGarden[pay]";
  if (action == kActPlantGardenSkip) return "PlantGarden[skip]";
  if (action >= kActBonusPersonalDomainBase &&
      action < kActBonusPersonalDomainBase + kActBonusPersonalDomainCount) {
    return "BonusPersonalDomain[row=" +
           std::to_string(action - kActBonusPersonalDomainBase) + "]";
  }
  if (action >= kActChooseCastleDieTileBase &&
      action < kActChooseCastleDieTileBase + kActChooseCastleDieTileCount) {
    return "ChooseCastleDieTile[slot=" +
           std::to_string(action - kActChooseCastleDieTileBase) + "]";
  }
  if (action >= kActChooseAnyLightBlockBase &&
      action < kActChooseAnyLightBlockBase + kActChooseAnyLightBlockCount) {
    return "ChooseAnyLightBlock[slot=" +
           std::to_string(action - kActChooseAnyLightBlockBase) + "]";
  }
  if (action == kActPassageStop) return "Passage[stop]";
  if (action == kActPassagePay1Seal) return "Passage[pay_1_seal]";
  if (action == kActPassagePay2Seals) return "Passage[pay_2_seals]";
  if (action == kActPassagePay3Seals) return "Passage[pay_3_seals]";
  if (action == kActSealToCoin) return "SealExchange[to_coin]";
  if (action == kActSealsToFood) return "SealExchange[to_food]";
  if (action == kActSealsToIron) return "SealExchange[to_iron]";
  if (action == kActSealsToPearl) return "SealExchange[to_pearl]";
  if (action == kActConfirmEndSealPhase) return "ConfirmEndSealPhase";
  if (action == kActSkipSealAction) return "StewardDarkAction[skip]";
  if (action == kActPaySealAction) return "StewardDarkAction[pay_seal]";
  return "UnknownAction(" + std::to_string(action) + ")";
}

AnyMap describe_thewhitecastle_action(ActionId action) {
  AnyMap m;
  const std::string label = action_to_string(action);
  m["action_id"] = std::any(static_cast<int>(action));
  m["name"] = std::any(label);
  m["label"] = std::any(label);

  if (action >= kActDraftPickBase && action < kActDraftPickBase + kActDraftPickCount) {
    m["type"] = std::any(std::string("draft_pick"));
    m["pair_idx"] = std::any(static_cast<int>(action - kActDraftPickBase));
  } else if (action >= kActGainResourceBase && action <= kActGainPearl) {
    m["type"] = std::any(std::string("gain_resource"));
    m["resource"] = std::any(static_cast<int>(action - kActGainResourceBase));
  } else if (action >= kActPlaceDieBase && action < kActPlaceDieBase + kActPlaceDieCount) {
    int bridge = 0, end_right = 0, space = 0;
    decode_place_die_action(action, bridge, end_right, space);
    m["type"] = std::any(std::string("place_die"));
    m["bridge"] = std::any(bridge);
    m["end_right"] = std::any(end_right);
    m["space"] = std::any(space);
  } else if (action >= kActChooseMatchingRowBase &&
             action < kActChooseMatchingRowBase + kActChooseMatchingRowCount) {
    m["type"] = std::any(std::string("choose_matching_row"));
    m["row"] = std::any(static_cast<int>(action - kActChooseMatchingRowBase));
  } else if (action >= kActChooseClanActionBase && action <= kActChooseGardener) {
    m["type"] = std::any(std::string("choose_clan_action"));
    m["clan"] = std::any(static_cast<int>(action - kActChooseClanActionBase));
  } else if (action == kActYardOrderLeftFirst || action == kActYardOrderRightFirst) {
    m["type"] = std::any(std::string("yard_order"));
    m["right_first"] = std::any(action == kActYardOrderRightFirst);
  } else if (action >= kActCourtierMoveBase &&
             action < kActCourtierMoveBase + kNumCourtierMoves) {
    m["type"] = std::any(std::string("courtier_move"));
    m["move_idx"] = std::any(static_cast<int>(action - kActCourtierMoveBase));
  } else if (action >= kActChooseLightBlockBase &&
             action < kActChooseLightBlockBase + kActChooseLightBlockCount) {
    m["type"] = std::any(std::string("choose_light_block"));
    m["block_idx"] = std::any(static_cast<int>(action - kActChooseLightBlockBase));
  } else if (action >= kActChooseDaimyoSlotBase &&
             action < kActChooseDaimyoSlotBase + kActChooseDaimyoSlotCount) {
    m["type"] = std::any(std::string("choose_daimyo_slot"));
    m["slot"] = std::any(static_cast<int>(action - kActChooseDaimyoSlotBase));
  } else if (action >= kActAssignWarriorBase &&
             action < kActAssignWarriorBase + kActAssignWarriorCount) {
    m["type"] = std::any(std::string("assign_warrior"));
    m["yard"] = std::any(static_cast<int>(action - kActAssignWarriorBase));
  } else if (action >= kActAssignGardenerBase &&
             action < kActAssignGardenerBase + kActAssignGardenerCount) {
    m["type"] = std::any(std::string("assign_gardener"));
    m["slot"] = std::any(static_cast<int>(action - kActAssignGardenerBase));
  } else if (action == kActPlantGardenPay || action == kActPlantGardenSkip) {
    m["type"] = std::any(std::string("plant_garden_trigger"));
    m["pay"] = std::any(action == kActPlantGardenPay);
  } else if (action >= kActBonusPersonalDomainBase &&
             action < kActBonusPersonalDomainBase + kActBonusPersonalDomainCount) {
    m["type"] = std::any(std::string("bonus_personal_domain"));
    m["row"] = std::any(static_cast<int>(action - kActBonusPersonalDomainBase));
  } else if (action >= kActChooseCastleDieTileBase &&
             action < kActChooseCastleDieTileBase + kActChooseCastleDieTileCount) {
    m["type"] = std::any(std::string("choose_castle_die_tile"));
    m["slot"] = std::any(static_cast<int>(action - kActChooseCastleDieTileBase));
  } else if (action >= kActChooseAnyLightBlockBase &&
             action < kActChooseAnyLightBlockBase + kActChooseAnyLightBlockCount) {
    m["type"] = std::any(std::string("choose_any_light_block"));
    m["slot"] = std::any(static_cast<int>(action - kActChooseAnyLightBlockBase));
  } else if (action >= kActPassageStop && action <= kActPassagePay3Seals) {
    m["type"] = std::any(std::string("passage_checkpoint"));
    m["seals"] = std::any(static_cast<int>(action - kActPassageStop));
  } else if (action >= kActSealExchangeBase && action <= kActConfirmEndSealPhase) {
    m["type"] = std::any(std::string("seal_exchange"));
    m["choice"] = std::any(static_cast<int>(action - kActSealExchangeBase));
  } else if (action == kActSkipSealAction || action == kActPaySealAction) {
    m["type"] = std::any(std::string("confirm_seal_action"));
    m["pay"] = std::any(action == kActPaySealAction);
  } else {
    m["type"] = std::any(std::string("unknown"));
  }
  return m;
}

AnyMap serialize_thewhitecastle_state(const IGameState& state) {
  const auto& s = checked_cast<TheWhiteCastleState>(state);
  static const std::string kLayoutJson = TheWhiteCastleEncoder::layout_json();
  const int n = s.num_players();

  AnyMap m;
  m["current_player"] = std::any(s.current_player());
  m["first_player"] = std::any(s.first_player());
  m["game_first_player"] = std::any(s.first_player());
  m["is_terminal"] = std::any(s.is_terminal());
  m["terminal"] = std::any(s.is_terminal());
  m["winner"] = std::any(s.winner());
  m["num_players"] = std::any(n);
  m["restrict_res4"] = std::any(static_cast<int>(s.restrict_res4));
  m["phase"] = std::any(static_cast<int>(s.phase));
  m["phase_name"] = std::any(phase_label(s.phase));
  m["round"] = std::any(static_cast<int>(s.round));
  m["turns_taken_in_round"] = std::any(static_cast<int>(s.turns_taken_in_round));
  m["draft_step"] = std::any(static_cast<int>(s.draft_step));
  m["daimyo_card_id"] = std::any(static_cast<int>(s.daimyo_card_id));
  m["steward_deck_len"] = std::any(static_cast<int>(s.steward_deck_len));
  m["diplomat_deck_len"] = std::any(static_cast<int>(s.diplomat_deck_len));
  m["pending_len"] = std::any(static_cast<int>(s.pending_len));
  m["eor_bridge_idx"] = std::any(static_cast<int>(s.eor_bridge_idx));
  m["eor_garden_sub"] = std::any(static_cast<int>(s.eor_garden_sub));
  m["eor_turn_idx"] = std::any(static_cast<int>(s.eor_turn_idx));

  std::vector<AnyMap> draft_pairs;
  draft_pairs.reserve(kMaxDraftPairs);
  for (int i = 0; i < kMaxDraftPairs; ++i) {
    AnyMap dp;
    dp["res_card_id"] = std::any(static_cast<int>(s.draft_pairs[uz(i)].res_card_id));
    dp["act_card_id"] = std::any(static_cast<int>(s.draft_pairs[uz(i)].act_card_id));
    dp["taken_by"] = std::any(static_cast<int>(s.draft_pairs[uz(i)].taken_by));
    draft_pairs.push_back(std::move(dp));
  }
  m["draft_pairs"] = std::any(std::move(draft_pairs));

  std::vector<int> die_tiles(kNumDieTiles);
  for (int i = 0; i < kNumDieTiles; ++i) die_tiles[uz(i)] = s.die_tile_ids[uz(i)];
  m["die_tile_ids"] = std::any(std::move(die_tiles));

  std::vector<int> y_ids(kNumYardTileSlots), y_sides(kNumYardTileSlots);
  for (int i = 0; i < kNumYardTileSlots; ++i) {
    y_ids[uz(i)] = s.yard_tile_ids[uz(i)];
    y_sides[uz(i)] = s.yard_tile_sides[uz(i)];
  }
  m["yard_tile_ids"] = std::any(std::move(y_ids));
  m["yard_tile_sides"] = std::any(std::move(y_sides));

  std::vector<std::vector<int>> courtiers(kNumCastleRooms, std::vector<int>(uz(n), 0));
  for (int r = 0; r < kNumCastleRooms; ++r) {
    for (int p = 0; p < n; ++p) courtiers[uz(r)][uz(p)] = s.courtiers_in_room[uz(r)][uz(p)];
  }
  m["courtiers_in_room"] = std::any(std::move(courtiers));

  std::vector<std::vector<int>> y_warriors(kNumTrainingYards, std::vector<int>(uz(n), 0));
  for (int y = 0; y < kNumTrainingYards; ++y) {
    for (int p = 0; p < n; ++p) y_warriors[uz(y)][uz(p)] = s.yard_warriors[uz(y)][uz(p)];
  }
  m["yard_warriors"] = std::any(std::move(y_warriors));

  std::vector<AnyMap> pend_vec;
  pend_vec.reserve(uz(std::max<int>(0, s.pending_len)));
  for (int i = 0; i < s.pending_len && i < kMaxPendingFrames; ++i) {
    AnyMap pf;
    pf["kind"] = std::any(static_cast<int>(s.pending[uz(i)].kind));
    pf["player"] = std::any(static_cast<int>(s.pending[uz(i)].player));
    std::vector<int> prm(3);
    for (int j = 0; j < 3; ++j) prm[uz(j)] = s.pending[uz(i)].params[uz(j)];
    pf["params"] = std::any(std::move(prm));
    pend_vec.push_back(std::move(pf));
  }
  m["pending"] = std::any(std::move(pend_vec));

  std::vector<int> turn_order(uz(n));
  for (int i = 0; i < n; ++i) turn_order[uz(i)] = s.turn_order[uz(i)];
  m["turn_order"] = std::any(std::move(turn_order));

  std::vector<std::vector<int>> bridges(kNumBridges);
  for (int b = 0; b < kNumBridges; ++b) {
    const int cnt = std::clamp<int>(s.bridge_count[uz(b)], 0, kMaxDicePerBridge);
    bridges[uz(b)].resize(uz(cnt));
    for (int i = 0; i < cnt; ++i) {
      bridges[uz(b)][uz(i)] = s.bridge_dice[uz(b)][uz(i)];
    }
  }
  m["bridge_dice"] = std::any(std::move(bridges));
  m["bridge_single_right_mask"] = std::any(static_cast<int>(s.bridge_single_right_mask));

  std::vector<std::vector<int>> spaces(kNumMainBoardRegularSpaces);
  for (int sp = 0; sp < kNumMainBoardRegularSpaces; ++sp) {
    const int cnt = std::clamp<int>(s.action_space_count[uz(sp)], 0, kMaxActionSpaceStack);
    spaces[uz(sp)].resize(uz(cnt));
    for (int i = 0; i < cnt; ++i) {
      spaces[uz(sp)][uz(i)] = s.action_space_dice[uz(sp)][uz(i)];
    }
  }
  m["action_space_dice"] = std::any(std::move(spaces));

  const int wcnt = std::clamp<int>(s.well_dice_count, 0, kMaxWellDice);
  std::vector<int> well(uz(wcnt));
  for (int i = 0; i < wcnt; ++i) well[uz(i)] = s.well_dice[uz(i)];
  m["well_dice"] = std::any(std::move(well));

  std::vector<int> st_slots(3), dip_slots(2), dai_owners(3);
  for (int i = 0; i < 3; ++i) {
    st_slots[uz(i)] = s.steward_slots[uz(i)];
    dai_owners[uz(i)] = s.daimyo_slot_owner[uz(i)];
  }
  for (int i = 0; i < 2; ++i) dip_slots[uz(i)] = s.diplomat_slots[uz(i)];
  m["steward_slots"] = std::any(std::move(st_slots));
  m["diplomat_slots"] = std::any(std::move(dip_slots));
  m["daimyo_slot_owner"] = std::any(std::move(dai_owners));

  std::vector<int> g_cards(kNumGardenSlots), g_occ(kNumGardenSlots);
  for (int i = 0; i < kNumGardenSlots; ++i) {
    g_cards[uz(i)] = s.garden_card_ids[uz(i)];
    g_occ[uz(i)] = static_cast<int>(s.garden_occupants[uz(i)]);
  }
  m["garden_card_ids"] = std::any(std::move(g_cards));
  m["garden_occupants"] = std::any(std::move(g_occ));

  std::vector<std::any> cats;
  cats.reserve(kNumScoreCategories);
  for (const auto sv : kScoreCategoryNames) {
    cats.emplace_back(std::string(sv));
  }
  m["score_breakdown_categories"] = std::any(std::move(cats));
  m["encoder_layout"] = std::any(kLayoutJson);

  std::vector<AnyMap> players;
  players.reserve(uz(n));
  const auto scores = s.compute_final_scores();
  for (int p = 0; p < n; ++p) {
    const auto& ps = s.players[uz(p)];
    AnyMap pm;
    pm["food"] = std::any(static_cast<int>(ps.food));
    pm["iron"] = std::any(static_cast<int>(ps.iron));
    pm["pearl"] = std::any(static_cast<int>(ps.pearl));
    pm["seals"] = std::any(static_cast<int>(ps.seals));
    pm["coins"] = std::any(static_cast<int>(ps.coins));
    pm["vp_during_game"] = std::any(static_cast<int>(ps.vp_during_game));
    pm["total_score"] = std::any(s.is_terminal() ? s.final_vp[uz(p)] : scores[uz(p)]);
    pm["courtiers_supply"] = std::any(static_cast<int>(ps.courtiers_supply));
    pm["gardeners_supply"] = std::any(static_cast<int>(ps.gardeners_supply));
    pm["warriors_supply"] = std::any(static_cast<int>(ps.warriors_supply));
    pm["action_card_kind"] = std::any(static_cast<int>(ps.action_card_kind));
    pm["action_card_id"] = std::any(static_cast<int>(ps.action_card_id));
    pm["decree_mask"] = std::any(static_cast<int>(ps.decree_mask));
    pm["passage_pos"] = std::any(static_cast<int>(ps.passage_pos));
    pm["passage_prio"] = std::any(static_cast<int>(ps.passage_prio));
    pm["seal_exchange_flags"] = std::any(static_cast<int>(ps.seal_exchange_flags));
    pm["seals_exchanged_this_turn"] = std::any(static_cast<int>(ps.seals_exchanged_this_turn));
    pm["lantern_card_count"] = std::any(static_cast<int>(ps.lantern_card_count));

    std::vector<int> unk_grp(kNumBeliefCardGroups);
    for (int g = 0; g < kNumBeliefCardGroups; ++g) unk_grp[uz(g)] = ps.unknown_lantern_by_group[uz(g)];
    pm["unknown_lantern_by_group"] = std::any(std::move(unk_grp));

    std::vector<int> lpub(kMaxLanternCards);
    for (int k = 0; k < kMaxLanternCards; ++k) lpub[uz(k)] = ps.lantern_public_cards[uz(k)];
    pm["lantern_public_cards"] = std::any(std::move(lpub));

    std::vector<int> row_die(kNumColors), row_bon(kNumColors);
    for (int c = 0; c < kNumColors; ++c) {
      row_die[uz(c)] = ps.domain_row_used_die[uz(c)];
      row_bon[uz(c)] = ps.domain_row_used_bonus[uz(c)];
    }
    pm["domain_row_used_die"] = std::any(std::move(row_die));
    pm["domain_row_used_bonus"] = std::any(std::move(row_bon));

    std::vector<int> lcnt(kNumLanternTypes);
    for (int i = 0; i < kNumLanternTypes; ++i) lcnt[uz(i)] = ps.lantern_counts[uz(i)];
    pm["lantern_counts"] = std::any(std::move(lcnt));

    std::vector<int> dd(kNumColors);
    for (int c = 0; c < kNumColors; ++c) dd[uz(c)] = ps.domain_dice[uz(c)];
    pm["domain_dice"] = std::any(std::move(dd));

    const ScoreBreakdown bd = s.compute_score_breakdown(p);
    std::vector<int> bd_vec(kNumScoreCategories);
    for (int c = 0; c < kNumScoreCategories; ++c) bd_vec[uz(c)] = bd[uz(c)];
    pm["score_breakdown"] = std::any(std::move(bd_vec));

    players.push_back(std::move(pm));
  }
  m["players"] = std::any(std::move(players));

  // Truth-only inspection keys (stripped automatically by get_public_state_dict).
  std::vector<int> test_deck_ids;
  for (int i = 0; i < s.steward_deck_len; ++i) {
    test_deck_ids.push_back(card_to_belief_class(ActionCardKind::kSteward, s.steward_deck[uz(i)]));
  }
  for (int i = 0; i < s.diplomat_deck_len; ++i) {
    test_deck_ids.push_back(card_to_belief_class(ActionCardKind::kDiplomat, s.diplomat_deck[uz(i)]));
  }
  m["_test_all_deck_ids"] = std::any(std::move(test_deck_ids));
  return m;
}

board_ai::GameBundle make_thewhitecastle(const std::string& game_id,
                                         int num_players,
                                         std::uint64_t seed) {
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<TheWhiteCastleState>(num_players, true);
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<TheWhiteCastleRules>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<TheWhiteCastleEncoder>();

  // Bind V2 belief tracker (128-world sampler + 8-event ring buffer).
  b.belief_tracker = std::make_unique<TheWhiteCastleV2BeliefTracker>();
  b.belief_feature_extractor =
      std::make_unique<TheWhiteCastleBeliefFeatureExtractor>();
  b.belief_label_extractor =
      std::make_unique<TheWhiteCastleBeliefLabelExtractor>();

  b.state_serializer = serialize_thewhitecastle_state;
  b.action_descriptor = describe_thewhitecastle_action;
  b.external_state_loader = load_thewhitecastle_external;

  b.heuristics.register_named(
      "rule_v1", std::make_unique<TheWhiteCastleRuleHeuristic>("rule_v1"));
  b.heuristics.register_named(
      "random",
      std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));

  b.install_event_protocol(
      extract_events_thewhitecastle,
      [num_players]() -> const board_ai::viz::VisibilitySchema& {
        return TheWhiteCastleState::schema_for_players(num_players);
      });

  b.adjudicator = [](const IGameState& state) -> int {
    const auto& st = checked_cast<TheWhiteCastleState>(state);
    if (st.is_terminal()) return st.winner();
    const int n = st.num_players();
    int best_seat = -1;
    float best_val = -1e9f;
    bool tie = false;
    for (int p = 0; p < n; ++p) {
      const float v = evaluate_thewhitecastle_position(st, p);
      if (v > best_val + 1e-4f) {
        best_val = v;
        best_seat = p;
        tie = false;
      } else if (std::abs(v - best_val) <= 1e-4f) {
        tie = true;
      }
    }
    return tie ? -1 : best_seat;
  };

  b.final_score_extractor = [](const IGameState& state) -> std::vector<float> {
    const auto& st = checked_cast<TheWhiteCastleState>(state);
    const int n = st.num_players();
    std::vector<float> out(uz(n), 0.0f);
    const auto computed = st.compute_final_scores();
    for (int p = 0; p < n; ++p) {
      const int vp = st.is_terminal() ? st.final_vp[uz(p)] : computed[uz(p)];
      out[uz(p)] = static_cast<float>(vp);
    }
    return out;
  };

  b.score_breakdown_categories = kNumScoreCategories;
  b.final_score_breakdown_extractor =
      [](const IGameState& state) -> std::vector<float> {
    const auto& st = checked_cast<TheWhiteCastleState>(state);
    const int n = st.num_players();
    std::vector<float> out;
    out.reserve(uz(n * kNumScoreCategories));
    for (int p = 0; p < n; ++p) {
      const ScoreBreakdown bd = st.compute_score_breakdown(p);
      for (int c = 0; c < kNumScoreCategories; ++c) {
        out.push_back(static_cast<float>(bd[uz(c)]));
      }
    }
    return out;
  };

  b.episode_stats_extractor =
      [](const IGameState& final_state, const IGameState& /*initial_state*/,
         const std::vector<board_ai::SelfplaySampleView>& /*samples*/)
      -> std::map<std::string, double> {
    const auto& st = checked_cast<TheWhiteCastleState>(final_state);
    const int n = st.num_players();
    const double inv_n = 1.0 / static_cast<double>(std::max(1, n));
    double sum_vp = 0.0;
    int max_vp = -999999;
    int min_vp = 999999;
    std::array<double, kNumScoreCategories> cat_sum{};
    std::array<ScoreBreakdown, kMaxPlayers> p_bd{};
    std::array<int, kMaxPlayers> p_vp{};
    const auto computed = st.compute_final_scores();
    for (int p = 0; p < n; ++p) {
      const int vp = st.is_terminal() ? st.final_vp[uz(p)] : computed[uz(p)];
      p_vp[uz(p)] = vp;
      sum_vp += static_cast<double>(vp);
      max_vp = std::max(max_vp, vp);
      min_vp = std::min(min_vp, vp);
      p_bd[uz(p)] = st.compute_score_breakdown(p);
      for (int c = 0; c < kNumScoreCategories; ++c) {
        cat_sum[uz(c)] += static_cast<double>(p_bd[uz(p)][uz(c)]);
      }
    }

    int w = st.is_terminal() ? st.winner() : -1;
    if (!st.is_terminal()) {
      int cnt_max = 0;
      for (int p = 0; p < n; ++p) {
        if (p_vp[uz(p)] == max_vp) {
          w = p;
          ++cnt_max;
        }
      }
      if (cnt_max != 1) w = -1;
    }

    double win_arch_warrior_castle = 0.0;
    double win_arch_courtier_daimyo = 0.0;
    double win_arch_gardener_engine = 0.0;
    double win_arch_lantern_time = 0.0;
    double win_arch_balanced = 0.0;
    double win_draw = 0.0;
    if (w < 0 || w >= n) {
      win_draw = 1.0;
    } else {
      const auto& wbd = p_bd[uz(w)];
      const double tot = std::max(1.0, static_cast<double>(p_vp[uz(w)]));
      const double vp_war = static_cast<double>(wbd[kScoreWarriorsMult]);
      const double vp_crt = static_cast<double>(wbd[kScoreCourtiers]);
      const double vp_gar = static_cast<double>(wbd[kScoreGardeners]);
      const double vp_lt =
          static_cast<double>(wbd[kScoreInstantAndLantern] + wbd[kScoreTimeTrack]);
      const double aff_war =
          (vp_war >= 14.0 && vp_war / tot >= 0.30) ? (vp_war / tot) / 0.30 : 0.0;
      const double aff_crt =
          (vp_crt >= 18.0 && vp_crt / tot >= 0.35) ? (vp_crt / tot) / 0.35 : 0.0;
      const double aff_gar =
          (vp_gar >= 18.0 && vp_gar / tot >= 0.35) ? (vp_gar / tot) / 0.35 : 0.0;
      const double aff_lt =
          (vp_lt >= 16.0 && vp_lt / tot >= 0.33) ? (vp_lt / tot) / 0.33 : 0.0;
      const double affs[4] = {aff_war, aff_crt, aff_gar, aff_lt};
      double* const flags[4] = {&win_arch_warrior_castle, &win_arch_courtier_daimyo,
                                &win_arch_gardener_engine, &win_arch_lantern_time};
      int best_i = 0;
      for (int i = 1; i < 4; ++i) {
        if (affs[i] > affs[best_i]) best_i = i;
      }
      if (affs[best_i] >= 1.0) {
        *flags[best_i] = 1.0;
      } else {
        win_arch_balanced = 1.0;
      }
    }

    return {
        {"max_vp", static_cast<double>(max_vp)},
        {"min_vp", static_cast<double>(min_vp)},
        {"mean_vp", sum_vp * inv_n},
        {"instant_and_lantern_vp", cat_sum[kScoreInstantAndLantern] * inv_n},
        {"courtiers_vp", cat_sum[kScoreCourtiers] * inv_n},
        {"gardeners_vp", cat_sum[kScoreGardeners] * inv_n},
        {"warriors_mult_vp", cat_sum[kScoreWarriorsMult] * inv_n},
        {"time_track_vp", cat_sum[kScoreTimeTrack] * inv_n},
        {"leftover_resources_vp", cat_sum[kScoreLeftoverResources] * inv_n},
        {"round", static_cast<double>(st.round)},
        {"win_arch_warrior_castle", win_arch_warrior_castle},
        {"win_arch_courtier_daimyo", win_arch_courtier_daimyo},
        {"win_arch_gardener_engine", win_arch_gardener_engine},
        {"win_arch_lantern_time", win_arch_lantern_time},
        {"win_arch_balanced", win_arch_balanced},
        {"win_draw", win_draw},
    };
  };

  return b;
}

board_ai::GameRegistrar reg_thewhitecastle(
    "thewhitecastle", [](std::uint64_t seed) {
      return make_thewhitecastle("thewhitecastle", 2, seed);
    });

board_ai::GameRegistrar reg_thewhitecastle_2p(
    "thewhitecastle_2p", [](std::uint64_t seed) {
      return make_thewhitecastle("thewhitecastle_2p", 2, seed);
    });

board_ai::GameRegistrar reg_thewhitecastle_3p(
    "thewhitecastle_3p", [](std::uint64_t seed) {
      return make_thewhitecastle("thewhitecastle_3p", 3, seed);
    });

board_ai::GameRegistrar reg_thewhitecastle_4p(
    "thewhitecastle_4p", [](std::uint64_t seed) {
      return make_thewhitecastle("thewhitecastle_4p", 4, seed);
    });

}  // namespace

}  // namespace board_ai::thewhitecastle
