// Lockstep differential test worker for Terraforming Mars (stdin/stdout JSON-lines).
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/core/viz_runtime.h"
#include "games/terraformingmars/tm_data.h"
#include "games/terraformingmars/tm_rules.h"
#include "games/terraformingmars/tm_state.h"

namespace board_ai::terraformingmars {
void tm_diff_clear_reshuffles();
void tm_diff_push_reshuffle(std::vector<int> deck_order);
}  // namespace board_ai::terraformingmars

namespace {

using namespace board_ai;
using namespace board_ai::terraformingmars;

struct JVal {
  enum Kind { kNull, kBool, kInt, kStr, kArr, kObj } kind = kNull;
  bool b = false;
  long long i = 0;
  std::string s;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  bool has(const std::string& k) const { return kind == kObj && obj.count(k) > 0; }
  const JVal& get(const std::string& k) const {
    static const JVal kEmpty;
    if (kind != kObj) return kEmpty;
    auto it = obj.find(k);
    return it == obj.end() ? kEmpty : it->second;
  }
  int as_int(int def = 0) const { return kind == kInt ? static_cast<int>(i) : def; }
  bool as_bool(bool def = false) const { return kind == kBool ? b : def; }
  std::string as_str(const std::string& def = "") const { return kind == kStr ? s : def; }
};

class JParser {
 public:
  explicit JParser(const std::string& src) : s_(src) {}
  JVal parse() {
    skip_ws();
    return parse_val();
  }

 private:
  const std::string& s_;
  size_t pos_ = 0;

  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }
  char peek() { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  char next() { return pos_ < s_.size() ? s_[pos_++] : '\0'; }

  JVal parse_val() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_obj();
    if (c == '[') return parse_arr();
    if (c == '"') {
      JVal v;
      v.kind = JVal::kStr;
      v.s = parse_str();
      return v;
    }
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      JVal v;
      v.kind = JVal::kBool;
      v.b = true;
      return v;
    }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      JVal v;
      v.kind = JVal::kBool;
      v.b = false;
      return v;
    }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return JVal{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      size_t start = pos_;
      if (c == '-') ++pos_;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      JVal v;
      v.kind = JVal::kInt;
      v.i = std::stoll(s_.substr(start, pos_ - start));
      return v;
    }
    throw std::runtime_error("JSON parse error at pos " + std::to_string(pos_));
  }

  std::string parse_str() {
    next();  // '"'
    std::string out;
    while (pos_ < s_.size()) {
      char c = next();
      if (c == '"') return out;
      if (c == '\\') {
        char e = next();
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else out.push_back(e);
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JVal parse_arr() {
    next();  // '['
    JVal v;
    v.kind = JVal::kArr;
    skip_ws();
    if (peek() == ']') {
      next();
      return v;
    }
    while (true) {
      v.arr.push_back(parse_val());
      skip_ws();
      if (peek() == ',') {
        next();
        continue;
      }
      if (peek() == ']') {
        next();
        return v;
      }
      throw std::runtime_error("Expected ',' or ']' in array");
    }
  }

  JVal parse_obj() {
    next();  // '{'
    JVal v;
    v.kind = JVal::kObj;
    skip_ws();
    if (peek() == '}') {
      next();
      return v;
    }
    while (true) {
      skip_ws();
      if (peek() != '"') throw std::runtime_error("Expected string key");
      std::string k = parse_str();
      skip_ws();
      if (next() != ':') throw std::runtime_error("Expected ':'");
      v.obj[std::move(k)] = parse_val();
      skip_ws();
      if (peek() == ',') {
        next();
        continue;
      }
      if (peek() == '}') {
        next();
        return v;
      }
      throw std::runtime_error("Expected ',' or '}' in object");
    }
  }
};

std::string json_escape(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}
template <typename Cont>
void write_int_arr(std::ostringstream& os, const Cont& c) {
  os << '[';
  for (size_t i = 0; i < c.size(); ++i) {
    if (i > 0) os << ',';
    os << static_cast<int>(c[i]);
  }
  os << ']';
}

const char* phase_name(int ph) {
  switch (ph) {
    case kPhaseSetupCorp: return "SetupCorp";
    case kPhaseSetupPrelude: return "SetupPrelude";
    case kPhaseSetupKeep: return "SetupKeep";
    case kPhasePlayPrelude: return "PlayPrelude";
    case kPhaseDraftPick: return "DraftPick";
    case kPhaseBuyCards: return "BuyCards";
    case kPhaseMain: return "Main";
    case kPhasePay: return "Pay";
    case kPhaseChooseBranch: return "ChooseBranch";
    case kPhaseSelectHex: return "SelectHex";
    case kPhaseSelectPlayer: return "SelectPlayer";
    case kPhaseSelectCardRes: return "SelectCardRes";
    case kPhaseDiscardHand: return "DiscardHand";
    case kPhaseSellPatents: return "SellPatents";
    case kPhaseSelectAmount: return "SelectAmount";
    case kPhaseSelectLowestProd: return "SelectLowestProd";
    case kPhaseLastForest: return "LastForest";
    case kPhaseGameOver: return "GameOver";
    default: return "Unknown";
  }
}

std::string build_query_json(const TMState& st, const TMRules& rules) {
  const auto& d = st.data;
  std::ostringstream os;
  os << "{";
  os << "\"ok\":true,";
  os << "\"map_id\":" << static_cast<int>(d.map_id) << ",";
  os << "\"phase\":" << static_cast<int>(d.phase) << ",";
  os << "\"phase_name\":" << json_escape(phase_name(d.phase)) << ",";
  os << "\"gen\":" << static_cast<int>(d.gen) << ",";
  os << "\"current_player\":" << static_cast<int>(d.current_player) << ",";
  os << "\"first_player\":" << static_cast<int>(d.first_player) << ",";
  os << "\"action_step\":" << static_cast<int>(d.action_step) << ",";
  os << "\"game_over\":" << (st.is_terminal() ? "true" : "false") << ",";
  os << "\"temp\":" << static_cast<int>(d.temp) << ",";
  os << "\"oxy\":" << static_cast<int>(d.oxy) << ",";
  os << "\"oceans\":" << static_cast<int>(d.oceans) << ",";
  os << "\"deck_size\":" << static_cast<int>(d.deck_size) << ",";
  os << "\"discard_size\":" << static_cast<int>(d.discard_size) << ",";
  os << "\"prelude_deck_size\":" << static_cast<int>(d.prelude_deck_size) << ",";

  if (d.op_top > 0) {
    const PendingOp op = st.top_op();
    os << "\"top_op\":{\"kind\":" << static_cast<int>(op.kind)
       << ",\"player\":" << static_cast<int>(op.player)
       << ",\"card_id\":" << static_cast<int>(op.card_id)
       << ",\"param0\":" << static_cast<int>(op.param0)
       << ",\"param1\":" << static_cast<int>(op.param1)
       << ",\"flags\":" << static_cast<int>(op.flags) << "},";
  } else {
    os << "\"top_op\":null,";
  }

  if (d.phase == kPhasePay) {
    os << "\"pay\":{\"rem\":" << static_cast<int>(d.pay_rem)
       << ",\"allow_steel\":" << static_cast<int>(d.pay_allow_steel)
       << ",\"allow_titanium\":" << static_cast<int>(d.pay_allow_titanium)
       << ",\"allow_heat\":" << static_cast<int>(d.pay_allow_heat)
       << ",\"allow_microbe\":" << static_cast<int>(d.pay_allow_microbe) << "},";
  }

  const auto acts = rules.legal_actions(st);
  bool has_pass = false, has_skip = false, has_done = false, has_decline = false;
  bool has_heat = false, has_plant = false;
  std::vector<int> stan, miles, awards, plays, act_cards, act_corps;
  std::vector<int> hexes, t_players, t_cards, disc_cards, acq_cards, branches, amounts, corps, preludes;
  for (ActionId a : acts) {
    if (a == kActPass) has_pass = true;
    else if (a == kActSkipSecond) has_skip = true;
    else if (a == kActDone) has_done = true;
    else if (a == kActDecline) has_decline = true;
    else if (a == kActHeatToTemp) has_heat = true;
    else if (a == kActPlantToGreenery) has_plant = true;
    else if (a >= kActStanProjBase && a < kActStanProjBase + kNumStanProj) stan.push_back(a - kActStanProjBase);
    else if (a >= kActMilestoneBase && a < kActAwardBase) miles.push_back(a - kActMilestoneBase);
    else if (a >= kActAwardBase && a < kActBranchBase) awards.push_back(a - kActAwardBase);
    else if (a >= kActBranchBase && a < kActTargetPlayerBase) branches.push_back(a - kActBranchBase);
    else if (a >= kActTargetPlayerBase && a < kActSelectAmountBase) t_players.push_back(a - kActTargetPlayerBase);
    else if (a >= kActSelectAmountBase && a < kActHexBase) amounts.push_back(a - kActSelectAmountBase);
    else if (a >= kActHexBase && a < kActCorpBase) hexes.push_back(a - kActHexBase);
    else if (a >= kActCorpBase && a < kActPreludeBase) corps.push_back(a - kActCorpBase);
    else if (a >= kActPreludeBase && a < kActAcquireCardBase) preludes.push_back(a - kActPreludeBase);
    else if (a >= kActAcquireCardBase && a < kActPlayCardBase) acq_cards.push_back(a - kActAcquireCardBase);
    else if (a >= kActPlayCardBase && a < kActDiscardCardBase) plays.push_back(a - kActPlayCardBase);
    else if (a >= kActDiscardCardBase && a < kActTargetCardBase) disc_cards.push_back(a - kActDiscardCardBase);
    else if (a >= kActTargetCardBase && a < kActActivateCardBase) t_cards.push_back(a - kActTargetCardBase);
    else if (a >= kActActivateCardBase && a < kActActivateCorpBase) act_cards.push_back(a - kActActivateCardBase);
    else if (a >= kActActivateCorpBase && a < kNumActions) act_corps.push_back(a - kActActivateCorpBase);
  }

  os << "\"legal\":{";
  os << "\"raw\":"; write_int_arr(os, acts);
  os << ",\"pass\":" << (has_pass ? "true" : "false");
  os << ",\"skip_second\":" << (has_skip ? "true" : "false");
  os << ",\"done\":" << (has_done ? "true" : "false");
  os << ",\"decline\":" << (has_decline ? "true" : "false");
  os << ",\"heat_to_temp\":" << (has_heat ? "true" : "false");
  os << ",\"plant_to_greenery\":" << (has_plant ? "true" : "false");
  os << ",\"stan_proj\":"; write_int_arr(os, stan);
  os << ",\"milestones\":"; write_int_arr(os, miles);
  os << ",\"awards\":"; write_int_arr(os, awards);
  os << ",\"play_cards\":"; write_int_arr(os, plays);
  os << ",\"activate_cards\":"; write_int_arr(os, act_cards);
  os << ",\"activate_corps\":"; write_int_arr(os, act_corps);
  os << ",\"hexes\":"; write_int_arr(os, hexes);
  os << ",\"target_players\":"; write_int_arr(os, t_players);
  os << ",\"target_cards\":"; write_int_arr(os, t_cards);
  os << ",\"discard_cards\":"; write_int_arr(os, disc_cards);
  os << ",\"acquire_cards\":"; write_int_arr(os, acq_cards);
  os << ",\"branches\":"; write_int_arr(os, branches);
  os << ",\"amounts\":"; write_int_arr(os, amounts);
  os << ",\"corps\":"; write_int_arr(os, corps);
  os << ",\"preludes\":"; write_int_arr(os, preludes);
  os << "},";

  os << "\"players\":[";
  for (int p = 0; p < d.num_players; ++p) {
    if (p > 0) os << ",";
    std::vector<int> hand_c, played_c, dpool, dkept, dpeek, pplayed, phand, ppeek;
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d.hand[p][c] != 0) hand_c.push_back(c);
      if (d.played_by[c] == p) played_c.push_back(c);
    }
    for (int i = 0; i < kMaxDraftCards; ++i) {
      if (d.draft_pool[p][i] >= 0) dpool.push_back(d.draft_pool[p][i]);
      if (d.draft_kept[p][i] >= 0) dkept.push_back(d.draft_kept[p][i]);
    }
    for (int i = 0; i < d.draw_peek_count[p] && i < kMaxPeekCards; ++i) {
      if (d.draw_peek[p][i] >= 0) dpeek.push_back(d.draw_peek[p][i]);
    }
    for (int i = 0; i < d.played_prelude_count[p] && i < kMaxPreludeHand; ++i) {
      if (d.played_preludes[p][i] >= 0) pplayed.push_back(d.played_preludes[p][i]);
    }
    for (int i = 0; i < kMaxPreludeHand; ++i) {
      if (d.prelude_hand[p][i] >= 0) phand.push_back(d.prelude_hand[p][i]);
    }
    for (int i = 0; i < kMaxPreludePeek; ++i) {
      if (d.prelude_peek[p][i] >= 0) ppeek.push_back(d.prelude_peek[p][i]);
    }
    os << "{";
    os << "\"corp\":" << static_cast<int>(d.corp_of[p]) << ",";
    os << "\"tr\":" << static_cast<int>(d.tr[p]) << ",";
    os << "\"passed\":" << (d.passed[p] != 0 ? "true" : "false") << ",";
    os << "\"res\":"; write_int_arr(os, d.res[p]); os << ",";
    os << "\"prod\":"; write_int_arr(os, d.prod[p]); os << ",";
    os << "\"tags\":"; write_int_arr(os, d.tags[p]); os << ",";
    os << "\"event_count\":" << static_cast<int>(d.event_count[p]) << ",";
    os << "\"hand\":"; write_int_arr(os, hand_c); os << ",";
    os << "\"played\":"; write_int_arr(os, played_c); os << ",";
    os << "\"played_preludes\":"; write_int_arr(os, pplayed); os << ",";
    os << "\"prelude_hand\":"; write_int_arr(os, phand); os << ",";
    os << "\"prelude_peek\":"; write_int_arr(os, ppeek); os << ",";
    os << "\"draft_pool\":"; write_int_arr(os, dpool); os << ",";
    os << "\"draft_kept\":"; write_int_arr(os, dkept); os << ",";
    os << "\"draw_peek\":"; write_int_arr(os, dpeek); os << ",";
    os << "\"card_res\":{";
    bool first_cr = true;
    for (int c : played_c) {
      if (kCards[c].holds_res != TMResType::kResNone || d.card_res[c] != 0) {
        if (!first_cr) os << ",";
        first_cr = false;
        os << "\"" << c << "\":" << static_cast<int>(d.card_res[c]);
      }
    }
    os << "}}";
  }
  os << "],";

  os << "\"milestones\":"; write_int_arr(os, d.milestone_owner); os << ",";
  os << "\"awards\":"; write_int_arr(os, d.award_funded_by); os << ",";
  os << "\"hex_tile\":"; write_int_arr(os, d.hex_tile); os << ",";
  os << "\"hex_owner\":"; write_int_arr(os, d.hex_owner); os << ",";
  os << "\"land_claim\":"; write_int_arr(os, d.land_claim);

  if (st.is_terminal()) {
    os << ",\"vp\":[";
    for (int p = 0; p < d.num_players; ++p) {
      if (p > 0) os << ",";
      const auto bd = st.compute_vp_breakdown(p);
      os << "{\"tr\":" << bd.tr << ",\"milestones\":" << bd.milestones
         << ",\"awards\":" << bd.awards << ",\"greeneries\":" << bd.greeneries
         << ",\"cities\":" << bd.cities << ",\"static_cards\":" << bd.static_cards
         << ",\"dynamic_cards\":" << bd.dynamic_cards
         << ",\"total\":" << bd.total()
         << ",\"tiebreak_mc\":" << bd.tiebreak_mc << "}";
    }
    os << "],\"winners\":";
    write_int_arr(os, st.winners());
  }
  os << "}";
  return os.str();
}
void cmd_init(TMState& st, const JVal& req) {
  tm_diff_clear_reshuffles();
  TMConfig cfg;
  cfg.num_players = 2;
  cfg.map_id = req.get("map_id").as_int(0);
  cfg.corporate_era = req.get("corporate_era").as_bool(true);
  cfg.draft = req.get("draft").as_bool(true);
  cfg.beginner_corp = req.get("beginner_corp").as_bool(false);
  cfg.prelude = req.get("prelude").as_bool(false);
  cfg.mix_prelude_prob_pct = cfg.prelude ? 100 : 0;

  st.set_config(cfg);
  st.reset_with_seed(1ULL);
  auto& d = st.data;
  d.map_id = static_cast<std::int8_t>(cfg.map_id);
  d.opt_prelude = cfg.prelude ? 1 : 0;
  d.first_player = static_cast<std::int8_t>(req.get("first_player").as_int(0));
  d.deck.fill(-1);
  d.deck_size = 0;
  d.discard.fill(0);
  d.discard_size = 0;
  d.prelude_deck.fill(-1);
  d.prelude_deck_size = 0;

  for (int p = 0; p < kNumPlayers; ++p) {
    d.hand[p].fill(0);
    d.hand_count[p] = 0;
    d.setup_corps[p].fill(-1);
    d.setup_deal[p].fill(-1);
    d.setup_kept[p].fill(-1);
    d.setup_corp_choice[p] = -1;
    d.setup_kept_count[p] = 0;
    d.setup_done[p] = 0;
    d.prelude_deal[p].fill(-1);
    d.prelude_hand[p].fill(-1);
    d.prelude_peek[p].fill(-1);
    d.played_preludes[p].fill(-1);
    d.played_prelude_count[p] = 0;
  }

  const auto& deals = req.get("setup_deal");
  if (cfg.beginner_corp) {
    for (int p = 0; p < kNumPlayers; ++p) {
      d.corp_of[p] = 0;
      d.res[p][kStdMC] = static_cast<std::int16_t>(kCorps[0].starting_mc);
      d.setup_done[p] = 1;
      if (deals.kind == JVal::kArr && p < static_cast<int>(deals.arr.size())) {
        for (const auto& v : deals.arr[p].arr) {
          const int cid = v.as_int(-1);
          if (cid >= 0 && cid < kNumProjectCards && d.hand[p][cid] == 0) {
            d.hand[p][cid] = 1;
            ++d.hand_count[p];
          }
        }
      }
    }
    d.phase = kPhaseMain;
    d.current_player = d.first_player;
    d.action_step = 0;
  } else {
    const auto& corps = req.get("setup_corps");
    for (int p = 0; p < kNumPlayers; ++p) {
      if (corps.kind == JVal::kArr && p < static_cast<int>(corps.arr.size())) {
        std::vector<int> cs;
        for (const auto& v : corps.arr[p].arr) cs.push_back(v.as_int(-1));
        std::sort(cs.begin(), cs.end());
        for (int i = 0; i < kMaxSetupCorps && i < static_cast<int>(cs.size()); ++i) {
          d.setup_corps[p][i] = static_cast<std::int16_t>(cs[i]);
        }
      }
      if (deals.kind == JVal::kArr && p < static_cast<int>(deals.arr.size())) {
        std::vector<int> ds;
        for (const auto& v : deals.arr[p].arr) ds.push_back(v.as_int(-1));
        std::sort(ds.begin(), ds.end());
        for (int i = 0; i < kMaxSetupDeal && i < static_cast<int>(ds.size()); ++i) {
          d.setup_deal[p][i] = static_cast<std::int16_t>(ds[i]);
        }
      }
      if (cfg.prelude) {
        const auto& pdeals = req.get("prelude_deal");
        if (pdeals.kind == JVal::kArr && p < static_cast<int>(pdeals.arr.size())) {
          std::vector<int> ps;
          for (const auto& v : pdeals.arr[p].arr) ps.push_back(v.as_int(-1));
          std::sort(ps.begin(), ps.end());
          for (int i = 0; i < kMaxPreludeDeal && i < static_cast<int>(ps.size()); ++i) {
            d.prelude_deal[p][i] = static_cast<std::int8_t>(ps[i]);
          }
        }
      }
    }
    d.phase = kPhaseSetupCorp;
    d.current_player = 0;
  }

  if (cfg.prelude) {
    const auto& pdeck_arr = req.get("prelude_deck");
    if (pdeck_arr.kind == JVal::kArr) {
      const int pn = std::min(static_cast<int>(pdeck_arr.arr.size()), kNumPreludes);
      for (int i = 0; i < pn; ++i) d.prelude_deck[i] = static_cast<std::int8_t>(pdeck_arr.arr[i].as_int(-1));
      d.prelude_deck_size = static_cast<std::int8_t>(pn);
    }
  }

  const auto& deck_arr = req.get("deck");
  if (deck_arr.kind == JVal::kArr) {
    const int n = std::min(static_cast<int>(deck_arr.arr.size()), kNumProjectCards);
    for (int i = 0; i < n; ++i) d.deck[i] = static_cast<std::int16_t>(deck_arr.arr[i].as_int(-1));
    d.deck_size = static_cast<std::int16_t>(n);
  }
  const auto& disc_arr = req.get("discard");
  if (disc_arr.kind == JVal::kArr) {
    for (const auto& v : disc_arr.arr) {
      const int cid = v.as_int(-1);
      if (cid >= 0 && cid < kNumProjectCards && d.discard[cid] == 0) {
        d.discard[cid] = 1;
        ++d.discard_size;
      }
    }
  }
  viz::init_viz(st, TMState::schema());
}

void cmd_sync_deck(TMState& st, const JVal& req) {
  auto& d = st.data;
  if (req.has("deck")) {
    d.deck.fill(-1);
    const auto& deck_arr = req.get("deck");
    const int n = std::min(static_cast<int>(deck_arr.arr.size()), kNumProjectCards);
    for (int i = 0; i < n; ++i) d.deck[i] = static_cast<std::int16_t>(deck_arr.arr[i].as_int(-1));
    d.deck_size = static_cast<std::int16_t>(n);
    for (int i = 0; i < kNumProjectCards; ++i) viz::reset_to_base(st, "deck", TMState::schema(), {i});
  }
  if (req.has("discard")) {
    d.discard.fill(0);
    d.discard_size = 0;
    for (const auto& v : req.get("discard").arr) {
      const int cid = v.as_int(-1);
      if (cid >= 0 && cid < kNumProjectCards && d.discard[cid] == 0) {
        d.discard[cid] = 1;
        ++d.discard_size;
      }
    }
    for (int c = 0; c < kNumProjectCards; ++c) viz::reset_to_base(st, "discard", TMState::schema(), {c});
  }
  if (req.has("reshuffles")) {
    for (const auto& r : req.get("reshuffles").arr) {
      std::vector<int> vec;
      vec.reserve(r.arr.size());
      for (const auto& v : r.arr) vec.push_back(v.as_int(-1));
      tm_diff_push_reshuffle(std::move(vec));
    }
  }
}

void exec_validated(TMState& st, const TMRules& rules, ActionId a, std::mt19937_64& rng) {
  if (!rules.validate_action(st, a)) {
    throw std::runtime_error("Illegal C++ action " + std::to_string(a) +
                             " in phase " + phase_name(st.data.phase) +
                             " player " + std::to_string(st.data.current_player));
  }
  rules.do_action_fast(st, a, rng);
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  TMState st;
  TMRules rules;
  std::mt19937_64 rng(0xD1FF544DULL);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    try {
      JVal req = JParser(line).parse();
      const std::string cmd = req.get("cmd").as_str();
      if (cmd == "init") {
        cmd_init(st, req);
        std::cout << (req.get("query").as_bool(true) ? build_query_json(st, rules) : "{\"ok\":true}") << "\n" << std::flush;
      } else if (cmd == "sync_deck") {
        cmd_sync_deck(st, req);
        std::cout << "{\"ok\":true}\n" << std::flush;
      } else if (cmd == "query") {
        std::cout << build_query_json(st, rules) << "\n" << std::flush;
      } else if (cmd == "step") {
        exec_validated(st, rules, req.get("action").as_int(-1), rng);
        std::cout << (req.get("query").as_bool(true) ? build_query_json(st, rules) : "{\"ok\":true}") << "\n" << std::flush;
      } else if (cmd == "step_seq") {
        for (const auto& v : req.get("actions").arr) {
          exec_validated(st, rules, v.as_int(-1), rng);
        }
        std::cout << (req.get("query").as_bool(true) ? build_query_json(st, rules) : "{\"ok\":true}") << "\n" << std::flush;
      } else if (cmd == "step_pay") {
        const int s = req.get("steel").as_int(0);
        const int t = req.get("titanium").as_int(0);
        const int h = req.get("heat").as_int(0);
        const int m = req.get("microbes").as_int(0);
        for (int i = 0; i < s; ++i) exec_validated(st, rules, kActPaySteel, rng);
        for (int i = 0; i < t; ++i) exec_validated(st, rules, kActPayTitanium, rng);
        for (int i = 0; i < h; ++i) exec_validated(st, rules, kActPayHeat, rng);
        for (int i = 0; i < m; ++i) exec_validated(st, rules, kActPayMicrobe, rng);
        exec_validated(st, rules, kActPayConfirmMC, rng);
        std::cout << (req.get("query").as_bool(true) ? build_query_json(st, rules) : "{\"ok\":true}") << "\n" << std::flush;
      } else if (cmd == "quit") {
        std::cout << "{\"ok\":true}\n" << std::flush;
        break;
      } else {
        std::cout << "{\"ok\":false,\"error\":\"unknown cmd\"}\n" << std::flush;
      }
    } catch (const std::exception& e) {
      std::cout << "{\"ok\":false,\"error\":" << json_escape(e.what()) << "}\n" << std::flush;
    }
  }
  return 0;
}
