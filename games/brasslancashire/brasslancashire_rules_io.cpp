#include "brasslancashire_rules.h"

#include <algorithm>
#include <any>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/viz_runtime.h"

namespace board_ai::brasslancashire {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

const char* phase_name_str(int phase) {
  switch (phase) {
    case kPhaseChooseAction: return "choose_action";
    case kPhaseBuildPickCard: return "build_pick_card";
    case kPhaseDoubleBuildPickCard1: return "double_build_pick_card1";
    case kPhaseDoubleBuildPickCard2: return "double_build_pick_card2";
    case kPhaseBuildPickSlot: return "build_pick_slot";
    case kPhaseBuildPickIndustry: return "build_pick_industry";
    case kPhaseDiscardFuelCard: return "discard_fuel_card";
    case kPhaseNetworkPickLink1: return "network_pick_link1";
    case kPhaseNetworkPickLink2: return "network_pick_link2";
    case kPhaseDevelopPick1: return "develop_pick1";
    case kPhaseDevelopPick2: return "develop_pick2";
    case kPhaseSellPickMill: return "sell_pick_mill";
    case kPhaseSellPickTarget: return "sell_pick_target";
    case kPhasePickCoalSource: return "pick_coal_source";
    case kPhasePickIronSource: return "pick_iron_source";
    case kPhaseShortfallSell: return "shortfall_sell";
    default: return "unknown";
  }
}

const char* industry_display_name(int ind) {
  switch (ind) {
    case kIndCottonMill: return "Cotton Mill";
    case kIndPort: return "Port";
    case kIndShipyard: return "Shipyard";
    case kIndIronWorks: return "Iron Works";
    case kIndCoalMine: return "Coal Mine";
    default: return "Unknown";
  }
}

std::string to_lower_ascii(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

int parse_industry_str(const std::string& raw) {
  const std::string s = to_lower_ascii(raw);
  if (s == "cotton" || s == "cotton_mill" || s == "cotton mill") return kIndCottonMill;
  if (s == "port") return kIndPort;
  if (s == "shipyard") return kIndShipyard;
  if (s == "iron" || s == "iron_works" || s == "iron works") return kIndIronWorks;
  if (s == "coal" || s == "coal_mine" || s == "coal mine") return kIndCoalMine;
  return -1;
}

int parse_card_type_str(const std::string& raw) {
  const std::string s = to_lower_ascii(raw);
  for (int ct = 0; ct < kNumCardTypes; ++ct) {
    if (s == to_lower_ascii(kCardTypeNames[at(ct)])) return ct;
  }
  for (int c = 0; c < kNumCities; ++c) {
    if (s == to_lower_ascii(kLocations[at(c)].display_name)) return c;
  }
  const int ind = parse_industry_str(raw);
  return ind >= 0 ? (kCardTypeIndBase + ind) : -1;
}

struct JVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
  bool b = false;
  double n = 0.0;
  std::string s;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  bool is_null() const { return type == kNull; }
  bool is_str() const { return type == kStr; }
  bool is_arr() const { return type == kArr; }
  bool is_obj() const { return type == kObj; }
  int as_int(int def = 0) const {
    if (type == kNum) return static_cast<int>(n);
    if (type == kBool) return b ? 1 : 0;
    if (type == kStr && !s.empty()) return std::atoi(s.c_str());
    return def;
  }
  std::uint64_t as_u64(std::uint64_t def = 0) const {
    if (type == kNum && n >= 0.0) return static_cast<std::uint64_t>(n);
    if (type == kStr && !s.empty()) return std::strtoull(s.c_str(), nullptr, 10);
    return def;
  }
  bool as_bool(bool def = false) const {
    if (type == kBool) return b;
    if (type == kNum) return n != 0.0;
    return def;
  }
  const JVal* get(const std::string& k) const {
    if (type != kObj) return nullptr;
    const auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
  }
  int get_int(const std::string& k, int def) const {
    const JVal* v = get(k);
    return (v && !v->is_null()) ? v->as_int(def) : def;
  }
  bool get_bool(const std::string& k, bool def) const {
    const JVal* v = get(k);
    return (v && !v->is_null()) ? v->as_bool(def) : def;
  }
  std::string get_str(const std::string& k, const std::string& def = "") const {
    const JVal* v = get(k);
    return (v && v->is_str()) ? v->s : def;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}
  JVal parse() {
    skip_ws();
    JVal v = parse_val();
    skip_ws();
    if (p_ != s_.size()) throw std::invalid_argument("brasslancashire json: trailing chars");
    return v;
  }

 private:
  const std::string& s_;
  std::size_t p_ = 0;

  void skip_ws() {
    while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
  }
  char peek() const { return p_ < s_.size() ? s_[p_] : '\0'; }
  char take() {
    if (p_ >= s_.size()) throw std::invalid_argument("brasslancashire json: unexpected EOF");
    return s_[p_++];
  }
  void expect(char c) {
    skip_ws();
    if (take() != c) throw std::invalid_argument(std::string("brasslancashire json: expected ") + c);
  }
  std::string parse_str() {
    expect('"');
    std::string out;
    while (p_ < s_.size()) {
      const char c = take();
      if (c == '"') return out;
      if (c == '\\') {
        const char e = take();
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'b') out.push_back('\b');
        else if (e == 'f') out.push_back('\f');
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u') {
          if (p_ + 4 > s_.size()) throw std::invalid_argument("brasslancashire json: bad \\u");
          p_ += 4;
          out.push_back('?');
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("brasslancashire json: unterminated string");
  }
  JVal parse_val() {
    skip_ws();
    const char c = peek();
    if (c == '"') {
      JVal v;
      v.type = JVal::kStr;
      v.s = parse_str();
      return v;
    }
    if (c == '[') {
      take();
      JVal v;
      v.type = JVal::kArr;
      skip_ws();
      if (peek() == ']') { take(); return v; }
      while (true) {
        v.arr.push_back(parse_val());
        skip_ws();
        if (peek() == ',') { take(); continue; }
        expect(']');
        return v;
      }
    }
    if (c == '{') {
      take();
      JVal v;
      v.type = JVal::kObj;
      skip_ws();
      if (peek() == '}') { take(); return v; }
      while (true) {
        skip_ws();
        std::string k = parse_str();
        expect(':');
        v.obj.emplace(std::move(k), parse_val());
        skip_ws();
        if (peek() == ',') { take(); continue; }
        expect('}');
        return v;
      }
    }
    if (s_.compare(p_, 4, "true") == 0) { p_ += 4; JVal v; v.type = JVal::kBool; v.b = true; return v; }
    if (s_.compare(p_, 5, "false") == 0) { p_ += 5; JVal v; v.type = JVal::kBool; v.b = false; return v; }
    if (s_.compare(p_, 4, "null") == 0) { p_ += 4; return JVal{}; }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const char* start = s_.c_str() + p_;
      char* end = nullptr;
      const double val = std::strtod(start, &end);
      if (end == start) throw std::invalid_argument("brasslancashire json: bad number");
      p_ = static_cast<std::size_t>(end - s_.c_str());
      JVal v;
      v.type = JVal::kNum;
      v.n = val;
      return v;
    }
    throw std::invalid_argument("brasslancashire json: unexpected token");
  }
};

}  // namespace

namespace {

template <int NPlayers>
int alloc_card_id(int ct, std::array<bool, BrassLancashireConfig<NPlayers>::kDeckSize>& used) {
  if (ct < 0 || ct >= kNumCardTypes) {
    throw std::invalid_argument("brasslancashire: invalid card_type " + std::to_string(ct));
  }
  const int cnt = kCardTypeCounts<NPlayers>[at(ct)];
  const int first = kCardTypeFirstId<NPlayers>[at(ct)];
  for (int i = 0; i < cnt; ++i) {
    const int cid = first + i;
    if (!used[at(cid)]) {
      used[at(cid)] = true;
      return cid;
    }
  }
  throw std::invalid_argument("brasslancashire: exhausted physical cards for type " + std::to_string(ct));
}

template <int NPlayers>
bool infer_card_type_mode(const JVal& root, const std::vector<const JVal*>& arrays) {
  if (const JVal* flag = root.get("hands_are_card_types")) return flag->as_bool(false);
  const std::string mode = to_lower_ascii(root.get_str("card_mode"));
  if (mode == "type" || mode == "card_type") return true;
  if (mode == "id" || mode == "card_id") return false;

  std::array<int, kMaxDeckSize> seen{};
  bool has_dup = false;
  for (const JVal* arr : arrays) {
    if (!arr || !arr->is_arr()) continue;
    for (const JVal& item : arr->arr) {
      if (item.is_str()) return true;
      const int v = item.as_int(-1);
      if (v < 0) continue;
      if (v >= kNumCardTypes) return false;
      if (kCardTypeCounts<NPlayers>[at(v)] == 0) return false;
      if (++seen[at(v)] > 1) has_dup = true;
    }
  }
  return has_dup;
}

template <int NPlayers>
int resolve_card_val(const JVal& item,
                     bool type_mode,
                     std::array<bool, BrassLancashireConfig<NPlayers>::kDeckSize>& used) {
  constexpr int kDeck = BrassLancashireConfig<NPlayers>::kDeckSize;
  if (item.is_str()) {
    const int ct = parse_card_type_str(item.s);
    if (ct < 0) throw std::invalid_argument("brasslancashire: unknown card name '" + item.s + "'");
    return alloc_card_id<NPlayers>(ct, used);
  }
  const int v = item.as_int(-1);
  if (v < 0) return -1;
  if (type_mode) return alloc_card_id<NPlayers>(v, used);
  if (v >= kDeck || used[at(v)]) {
    throw std::invalid_argument("brasslancashire: invalid or duplicate card_id " + std::to_string(v));
  }
  used[at(v)] = true;
  return v;
}

template <int NPlayers>
std::vector<int> remaining_shuffled_pool(
    const std::array<bool, BrassLancashireConfig<NPlayers>::kDeckSize>& used,
    std::uint64_t seed) {
  std::vector<int> pool;
  for (int c = 0; c < BrassLancashireConfig<NPlayers>::kDeckSize; ++c) {
    if (!used[at(c)]) pool.push_back(c);
  }
  std::mt19937_64 rng(seed == 0 ? 0xB8A51A01ULL : seed);
  for (int i = static_cast<int>(pool.size()) - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(pool[at(i)], pool[at(j)]);
  }
  return pool;
}

template <int NPlayers>
std::uint32_t open_cities_mask(const BrassLancashireData<NPlayers>& d) {
  std::uint32_t m = 0;
  for (int c = 0; c < kNumCities; ++c) {
    const auto& ls = kLocations[at(c)];
    for (int s = ls.slot_start; s < ls.slot_start + ls.slot_count; ++s) {
      if (d.slot_owner[at(s)] < 0) { m |= (1u << c); break; }
    }
  }
  return m;
}

}  // namespace

template <int NPlayers>
std::vector<PublicEvent> extract_events_brasslancashire(const IGameState& before,
                                                       ActionId action,
                                                       const IGameState& after,
                                                       int /*perspective*/) {
  const auto& b = checked_cast<BrassLancashireState<NPlayers>>(before).data;
  const auto& a = checked_cast<BrassLancashireState<NPlayers>>(after).data;
  std::vector<PublicEvent> events;

  const int actor = b.current_player;
  const int macro = static_cast<int>(b.pending_action >= 0 ? b.pending_action : action);
  const std::uint32_t open_mask = open_cities_mask(b);

  auto emit_discard = [&](int p, int ct) {
    AnyMap payload;
    payload["player"] = std::any(p);
    payload["card_id"] = std::any(ct);
    payload["card_type"] = std::any(ct);
    payload["card_name"] = std::any(std::string(kCardTypeNames[at(ct)]));
    payload["macro_action"] = std::any(macro);
    payload["era"] = std::any(static_cast<int>(b.era));
    payload["round"] = std::any(static_cast<int>(b.round));
    int target_loc = -1;
    int target_ind = -1;
    if (b.pending_slot >= 0 && b.pending_slot < kNumBoardSlots) {
      target_loc = kBoardSlots[at(b.pending_slot)].city;
    } else if (b.pending_link1 >= 0 && b.pending_link1 < kNumLinks) {
      target_loc = kLinks[at(b.pending_link1)].a;
    }
    if (b.pending_ind >= 0) target_ind = b.pending_ind;
    const bool in_net = (target_loc >= 0) && ((player_network_mask(b, p) & (1u << target_loc)) != 0);
    payload["target_loc"] = std::any(target_loc);
    payload["target_ind"] = std::any(target_ind);
    payload["in_network"] = std::any(in_net ? 1 : 0);
    payload["open_cities_mask"] = std::any(static_cast<int>(open_mask));
    events.emplace_back("card_discarded", std::move(payload));
  };

  if (a.era == b.era) {
    for (int p = 0; p < NPlayers; ++p) {
      for (int i = b.public_discard_count[at(p)]; i < a.public_discard_count[at(p)]; ++i) {
        emit_discard(p, a.public_discard[at(p)][at(i)]);
      }
    }
  } else if (b.phase == kPhaseDiscardFuelCard && action >= kActCardBase && action < kActCardBase + kNumCardTypes) {
    emit_discard(actor, action - kActCardBase);
  }

  for (int s = 0; s < kNumBoardSlots; ++s) {
    if (a.slot_owner[at(s)] >= 0 &&
        (a.slot_owner[at(s)] != b.slot_owner[at(s)] ||
         a.slot_level[at(s)] != b.slot_level[at(s)] ||
         a.slot_industry[at(s)] != b.slot_industry[at(s)])) {
      const int owner = a.slot_owner[at(s)];
      const int city = kBoardSlots[at(s)].city;
      AnyMap payload;
      payload["player"] = std::any(owner);
      payload["slot"] = std::any(s);
      payload["city"] = std::any(city);
      payload["industry"] = std::any(static_cast<int>(a.slot_industry[at(s)]));
      payload["level"] = std::any(static_cast<int>(a.slot_level[at(s)]));
      payload["in_network"] = std::any((player_network_mask(b, owner) & (1u << city)) ? 1 : 0);
      payload["is_double"] = std::any((b.pending_action == kActDoubleBuild) ? 1 : 0);
      payload["era"] = std::any(static_cast<int>(b.era));
      payload["round"] = std::any(static_cast<int>(b.round));
      events.emplace_back("tile_built", std::move(payload));
    }
  }

  if (b.phase == kPhaseNetworkPickLink1 || (b.phase == kPhaseNetworkPickLink2 && action != kActFinishSubAction)) {
    const int l = action - kActLinkBase;
    if (l >= 0 && l < kNumLinks) {
      AnyMap payload;
      payload["player"] = std::any(actor);
      payload["link"] = std::any(l);
      payload["city_a"] = std::any(static_cast<int>(kLinks[at(l)].a));
      payload["city_b"] = std::any(static_cast<int>(kLinks[at(l)].b));
      payload["era"] = std::any(static_cast<int>(b.era));
      payload["round"] = std::any(static_cast<int>(b.round));
      events.emplace_back("link_built", std::move(payload));
    }
  }

  if (a.era == b.era) {
    for (int p = 0; p < NPlayers; ++p) {
      const int disc_delta =
          static_cast<int>(a.public_discard_count[at(p)]) - static_cast<int>(b.public_discard_count[at(p)]);
      const int drawn =
          (static_cast<int>(a.hand_size[at(p)]) - static_cast<int>(b.hand_size[at(p)])) + disc_delta;
      if (drawn > 0) {
        AnyMap payload;
        payload["player"] = std::any(p);
        payload["count"] = std::any(drawn);
        payload["hand_size_after"] = std::any(static_cast<int>(a.hand_size[at(p)]));
        payload["era"] = std::any(static_cast<int>(a.era));
        payload["round"] = std::any(static_cast<int>(a.round));
        events.emplace_back("cards_drawn", std::move(payload));
      }
    }
  }

  if (a.era > b.era) {
    AnyMap payload;
    payload["era"] = std::any(static_cast<int>(a.era));
    payload["round"] = std::any(static_cast<int>(a.round));
    events.emplace_back("era_changed", std::move(payload));
  }
  return events;
}

namespace {

template <int NPlayers>
void init_blank_data(BrassLancashireData<NPlayers>& d) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  d = BrassLancashireData<NPlayers>{};
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    d.turn_order[at(p)] = static_cast<std::int8_t>(p);
    d.money[at(p)] = kInitialMoney;
    d.income_space[at(p)] = kInitialIncomeSpace;
    d.links_left[at(p)] = kLinksPerPlayer;
    d.public_discard[at(p)].fill(-1);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      for (int lv = 0; lv < kNumTileLevelSlots; ++lv) {
        d.mat_counts[at(p)][at(ind)][at(lv)] = tile_spec(ind, lv).count;
      }
    }
  }
  d.distant_discards.fill(kDcmEmptySlot);
  d.slot_owner.fill(-1);
  d.slot_industry.fill(-1);
  d.link_owner.fill(-1);
  d.deck.fill(-1);
  d.under_deck.fill(-1);
  d.distant_deck.fill(kDcmEmptySlot);
}

template <int NPlayers>
void apply_reset_setup_json(BrassLancashireState<NPlayers>& st, const JVal& root) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  std::array<std::int8_t, Cfg::kPlayers> order{};
  for (int p = 0; p < Cfg::kPlayers; ++p) order[at(p)] = static_cast<std::int8_t>(p);
  if (const JVal* to = root.get("turn_order"); to && to->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kPlayers, static_cast<int>(to->arr.size())); ++i) {
      order[at(i)] = static_cast<std::int8_t>(to->arr[at(i)].as_int(i));
    }
  }
  const std::uint64_t rseed = root.get("reshuffle_seed")
      ? root.get("reshuffle_seed")->as_u64(1)
      : (root.get("seed") ? root.get("seed")->as_u64(1) : 1ULL);
  const bool vlink = root.get_bool("virtual_link_enabled", false);

  st.reset_step_count_base();
  st.undo_stack_.clear();
  auto& d = st.data;
  init_blank_data(d);
  d.reshuffle_seed = rseed;
  d.virtual_link_enabled = vlink;
  d.turn_order = order;
  d.current_player = order[0];
  d.actions_left = 1;

  std::vector<const JVal*> card_arrs;
  const JVal* hands_v = root.get("hands");
  if (hands_v && hands_v->is_arr()) {
    for (const auto& h : hands_v->arr) card_arrs.push_back(&h);
  }
  const JVal* deck_v = root.get("deck");
  const JVal* under_v = root.get("under_deck");
  if (deck_v) card_arrs.push_back(deck_v);
  if (under_v) card_arrs.push_back(under_v);
  const bool type_mode = infer_card_type_mode<NPlayers>(root, card_arrs);

  std::array<bool, Cfg::kDeckSize> used{};
  if (hands_v && hands_v->is_arr()) {
    for (int p = 0; p < std::min<int>(Cfg::kPlayers, static_cast<int>(hands_v->arr.size())); ++p) {
      const auto& h = hands_v->arr[at(p)];
      if (!h.is_arr()) continue;
      for (const auto& item : h.arr) {
        const int cid = resolve_card_val<NPlayers>(item, type_mode, used);
        if (cid >= 0) {
          d.hand_cards[at(p)][at(cid)] = 1;
          d.hand_size[at(p)] += 1;
        }
      }
    }
  }
  if (under_v && under_v->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kRailRothschildCount, static_cast<int>(under_v->arr.size())); ++i) {
      const int cid = resolve_card_val<NPlayers>(under_v->arr[at(i)], type_mode, used);
      if (cid >= 0) d.under_deck[at(d.under_deck_size++)] = static_cast<std::int8_t>(cid);
    }
  }
  if (deck_v && deck_v->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kDeckSize, static_cast<int>(deck_v->arr.size())); ++i) {
      const int cid = resolve_card_val<NPlayers>(deck_v->arr[at(i)], type_mode, used);
      if (cid >= 0) d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(cid);
    }
  }
  auto pool = remaining_shuffled_pool<NPlayers>(used, rseed);
  int pidx = 0;
  if (!under_v) {
    while (d.under_deck_size < Cfg::kCanalUnderDeckCount && pidx < static_cast<int>(pool.size())) {
      d.under_deck[at(d.under_deck_size++)] = static_cast<std::int8_t>(pool[at(pidx++)]);
    }
  }
  if (!deck_v) {
    while (pidx < static_cast<int>(pool.size())) {
      d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(pool[at(pidx++)]);
    }
  }
  d.deck_at_round_start = d.deck_size;

  if (const JVal* dcm_v = root.get("distant_deck"); dcm_v && dcm_v->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kNumDcmTiles, static_cast<int>(dcm_v->arr.size())); ++i) {
      d.distant_deck[at(d.distant_deck_size++)] = static_cast<std::int8_t>(dcm_v->arr[at(i)].as_int(0));
    }
  } else {
    d.distant_deck = initial_dcm_tiles<NPlayers>();
    d.distant_deck_size = Cfg::kNumDcmTiles;
  }
  st.reinit_viz();
}

template <int NPlayers>
void apply_set_rail_decks_json(BrassLancashireState<NPlayers>& st, const JVal& root) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  auto& d = st.data;
  if (const JVal* to = root.get("turn_order"); to && to->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kPlayers, static_cast<int>(to->arr.size())); ++i) {
      d.turn_order[at(i)] = static_cast<std::int8_t>(to->arr[at(i)].as_int(i));
    }
  }
  if (const JVal* rs = root.get("reshuffle_seed")) d.reshuffle_seed = rs->as_u64(d.reshuffle_seed);
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    d.hand_cards[at(p)].fill(0);
    d.hand_size[at(p)] = 0;
    d.public_discard_count[at(p)] = 0;
    d.public_discard[at(p)].fill(-1);
  }
  d.under_deck.fill(-1);
  d.under_deck_size = 0;
  d.deck.fill(-1);
  d.deck_size = 0;

  std::vector<const JVal*> card_arrs;
  const JVal* hands_v = root.get("hands");
  if (hands_v && hands_v->is_arr()) {
    for (const auto& h : hands_v->arr) card_arrs.push_back(&h);
  }
  const JVal* deck_v = root.get("deck");
  if (deck_v) card_arrs.push_back(deck_v);
  const bool type_mode = infer_card_type_mode<NPlayers>(root, card_arrs);

  std::array<bool, Cfg::kDeckSize> used{};
  if (hands_v && hands_v->is_arr()) {
    for (int p = 0; p < std::min<int>(Cfg::kPlayers, static_cast<int>(hands_v->arr.size())); ++p) {
      const auto& h = hands_v->arr[at(p)];
      if (!h.is_arr()) continue;
      for (const auto& item : h.arr) {
        const int cid = resolve_card_val<NPlayers>(item, type_mode, used);
        if (cid >= 0) {
          d.hand_cards[at(p)][at(cid)] = 1;
          d.hand_size[at(p)] += 1;
        }
      }
    }
  }
  if (deck_v && deck_v->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kDeckSize, static_cast<int>(deck_v->arr.size())); ++i) {
      const int cid = resolve_card_val<NPlayers>(deck_v->arr[at(i)], type_mode, used);
      if (cid >= 0) d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(cid);
    }
  } else {
    auto pool = remaining_shuffled_pool<NPlayers>(used, d.reshuffle_seed);
    for (int cid : pool) d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(cid);
  }
  if (const JVal* dcm_v = root.get("distant_deck"); dcm_v && dcm_v->is_arr()) {
    d.distant_market_pos = 0;
    d.distant_discard_count = 0;
    d.distant_discards.fill(kDcmEmptySlot);
    d.distant_deck.fill(kDcmEmptySlot);
    d.distant_deck_size = 0;
    for (int i = 0; i < std::min<int>(Cfg::kNumDcmTiles, static_cast<int>(dcm_v->arr.size())); ++i) {
      d.distant_deck[at(d.distant_deck_size++)] = static_cast<std::int8_t>(dcm_v->arr[at(i)].as_int(0));
    }
  }
  d.era = kEraRail;
  d.round = 1;
  d.turn_idx = 0;
  d.current_player = d.turn_order[0];
  d.actions_left = 2;
  d.deck_at_round_start = d.deck_size;
  st.reinit_viz();
}

}  // namespace

namespace {

template <int NPlayers>
void apply_bga_state_json(BrassLancashireState<NPlayers>& st, const JVal& root) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  const std::uint64_t seed = root.get("seed") ? root.get("seed")->as_u64(1) : 1ULL;
  st.reset_step_count_base();
  st.undo_stack_.clear();
  auto& d = st.data;
  init_blank_data(d);
  d.reshuffle_seed = root.get("reshuffle_seed") ? root.get("reshuffle_seed")->as_u64(seed) : seed;

  if (const JVal* ev = root.get("era")) {
    d.era = (ev->is_str() && to_lower_ascii(ev->s) == "rail") ? static_cast<std::int8_t>(kEraRail)
          : (ev->is_str() && to_lower_ascii(ev->s) == "canal") ? static_cast<std::int8_t>(kEraCanal)
          : static_cast<std::int8_t>(ev->as_int(0));
  }
  d.round = static_cast<std::int8_t>(root.get_int("round", 1));
  if (const JVal* to = root.get("turn_order"); to && to->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kPlayers, static_cast<int>(to->arr.size())); ++i) {
      d.turn_order[at(i)] = static_cast<std::int8_t>(to->arr[at(i)].as_int(i));
    }
  }
  d.turn_idx = static_cast<std::int8_t>(root.get_int("turn_idx", 0));
  d.actions_left = static_cast<std::int8_t>(root.get_int("actions_left", (d.era == kEraCanal && d.round == 1) ? 1 : 2));
  if (const JVal* rs = root.get("round_spent"); rs && rs->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kPlayers, static_cast<int>(rs->arr.size())); ++i) {
      d.round_spent[at(i)] = rs->arr[at(i)].as_int(0);
    }
  }
  d.virtual_link_enabled = root.get_bool("virtual_link_enabled", false);
  d.game_over = root.get_bool("game_over", root.get_bool("is_terminal", false));
  d.winner = static_cast<std::int8_t>(root.get_int("winner", -1));
  d.ply = root.get_int("ply", 0);
  d.coal_market = static_cast<std::int8_t>(root.get_int("coal_market", kCoalMarketInit));
  d.iron_market = static_cast<std::int8_t>(root.get_int("iron_market", kIronMarketInit));
  d.distant_market_pos = static_cast<std::int8_t>(root.get_int("distant_market_pos", 0));

  const JVal* drev = root.get("distant_revealed") ? root.get("distant_revealed") : root.get("distant_discards");
  const auto init_dcm = initial_dcm_tiles<NPlayers>();
  std::vector<int> rem_dcm(init_dcm.begin(), init_dcm.end());
  if (drev && drev->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kNumDcmTiles, static_cast<int>(drev->arr.size())); ++i) {
      const int v = drev->arr[at(i)].as_int(0);
      d.distant_discards[at(d.distant_discard_count++)] = static_cast<std::int8_t>(v);
      auto it = std::find(rem_dcm.begin(), rem_dcm.end(), v);
      if (it != rem_dcm.end()) rem_dcm.erase(it);
    }
  }
  if (const JVal* ddeck = root.get("distant_deck"); ddeck && ddeck->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kNumDcmTiles, static_cast<int>(ddeck->arr.size())); ++i) {
      d.distant_deck[at(d.distant_deck_size++)] = static_cast<std::int8_t>(ddeck->arr[at(i)].as_int(0));
    }
  } else {
    std::mt19937_64 drng(seed ^ 0xDC11ULL);
    for (int i = static_cast<int>(rem_dcm.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(drng() % static_cast<std::uint64_t>(i + 1));
      std::swap(rem_dcm[at(i)], rem_dcm[at(j)]);
    }
    const int want_dcm = std::min<int>(static_cast<int>(rem_dcm.size()),
                                       root.get_int("distant_deck_size", static_cast<int>(rem_dcm.size())));
    for (int i = 0; i < want_dcm; ++i) {
      d.distant_deck[at(d.distant_deck_size++)] = static_cast<std::int8_t>(rem_dcm[at(i)]);
    }
  }

  if (const JVal* slots = root.get("slots"); slots && slots->is_arr()) {
    for (int s = 0; s < std::min<int>(kNumBoardSlots, static_cast<int>(slots->arr.size())); ++s) {
      const auto& sj = slots->arr[at(s)];
      if (!sj.is_obj()) continue;
      d.slot_owner[at(s)] = static_cast<std::int8_t>(sj.get_int("owner", -1));
      if (const JVal* iv = sj.get("industry")) {
        d.slot_industry[at(s)] = static_cast<std::int8_t>(
            iv->is_str() ? parse_industry_str(iv->s) : iv->as_int(-1));
      }
      d.slot_level[at(s)] = static_cast<std::int8_t>(sj.get_int("level", 0));
      d.slot_flipped[at(s)] = static_cast<std::int8_t>(sj.get_int("flipped", 0));
      d.slot_cubes[at(s)] = static_cast<std::int8_t>(sj.get_int("cubes", sj.get_int("resources", 0)));
    }
  }
  if (const JVal* links = root.get("links"); links && links->is_arr()) {
    for (int l = 0; l < std::min<int>(kNumLinks, static_cast<int>(links->arr.size())); ++l) {
      const auto& lj = links->arr[at(l)];
      d.link_owner[at(l)] = static_cast<std::int8_t>(lj.is_obj() ? lj.get_int("owner", -1) : lj.as_int(-1));
    }
  }

  std::vector<const JVal*> card_arrs;
  const JVal* players_v = root.get("players");
  if (players_v && players_v->is_arr()) {
    for (int p = 0; p < std::min<int>(Cfg::kPlayers, static_cast<int>(players_v->arr.size())); ++p) {
      const auto& pj = players_v->arr[at(p)];
      if (const JVal* hc = pj.get("hand_cards")) card_arrs.push_back(hc);
    }
  }
  const JVal* deck_v = root.get("deck");
  const JVal* under_v = root.get("under_deck");
  if (deck_v) card_arrs.push_back(deck_v);
  if (under_v) card_arrs.push_back(under_v);
  const bool type_mode = infer_card_type_mode<NPlayers>(root, card_arrs);

  std::array<bool, Cfg::kDeckSize> used{};
  std::array<int, Cfg::kPlayers> known_hand{};
  // Pass 1: claim explicit hand_cards, under_deck, and deck before public_discard allocates matching physical IDs.
  if (players_v && players_v->is_arr()) {
    for (int p = 0; p < std::min<int>(Cfg::kPlayers, static_cast<int>(players_v->arr.size())); ++p) {
      const auto& pj = players_v->arr[at(p)];
      if (!pj.is_obj()) continue;
      d.money[at(p)] = pj.get_int("money", kInitialMoney);
      d.income_space[at(p)] = static_cast<std::int8_t>(pj.get_int("income_space", kInitialIncomeSpace));
      d.vp[at(p)] = pj.get_int("vp", 0);
      if (pj.get("round_spent")) d.round_spent[at(p)] = pj.get_int("round_spent", d.round_spent[at(p)]);
      int used_links = 0;
      for (int l = 0; l < kNumLinks; ++l) {
        if (d.link_owner[at(l)] == p) ++used_links;
      }
      d.links_left[at(p)] = static_cast<std::int8_t>(pj.get_int("links_left", kLinksPerPlayer - used_links));

      if (const JVal* hc = pj.get("hand_cards"); hc && hc->is_arr()) {
        for (const auto& item : hc->arr) {
          const int cid = resolve_card_val<NPlayers>(item, type_mode, used);
          if (cid >= 0) {
            d.hand_cards[at(p)][at(cid)] = 1;
            ++known_hand[at(p)];
          }
        }
        d.hand_size[at(p)] = static_cast<std::int8_t>(pj.get_int("hand_size", static_cast<int>(hc->arr.size())));
      } else {
        d.hand_size[at(p)] = static_cast<std::int8_t>(pj.get_int("hand_size", 0));
      }
      if (const JVal* mc = pj.get("mat_counts"); mc && mc->is_arr()) {
        for (int ind = 0; ind < std::min<int>(kNumIndustries, static_cast<int>(mc->arr.size())); ++ind) {
          const auto& row = mc->arr[at(ind)];
          if (!row.is_arr()) continue;
          for (int lv = 0; lv < std::min<int>(kNumTileLevelSlots, static_cast<int>(row.arr.size())); ++lv) {
            d.mat_counts[at(p)][at(ind)][at(lv)] = static_cast<std::int8_t>(row.arr[at(lv)].as_int(0));
          }
        }
      }
      if (const JVal* sb = pj.get("score_breakdown"); sb && sb->is_arr()) {
        for (int c = 0; c < std::min<int>(kNumScoreCategories, static_cast<int>(sb->arr.size())); ++c) {
          d.score_breakdown[at(p)][at(c)] = sb->arr[at(c)].as_int(0);
        }
      }
    }
  }

  if (under_v && under_v->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kRailRothschildCount, static_cast<int>(under_v->arr.size())); ++i) {
      const int cid = resolve_card_val<NPlayers>(under_v->arr[at(i)], type_mode, used);
      if (cid >= 0) d.under_deck[at(d.under_deck_size++)] = static_cast<std::int8_t>(cid);
    }
  }
  if (deck_v && deck_v->is_arr()) {
    for (int i = 0; i < std::min<int>(Cfg::kDeckSize, static_cast<int>(deck_v->arr.size())); ++i) {
      const int cid = resolve_card_val<NPlayers>(deck_v->arr[at(i)], type_mode, used);
      if (cid >= 0) d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(cid);
    }
  }

  // Pass 2: record public_discard and claim matching physical card IDs from remaining pool.
  if (players_v && players_v->is_arr()) {
    for (int p = 0; p < std::min<int>(Cfg::kPlayers, static_cast<int>(players_v->arr.size())); ++p) {
      const auto& pj = players_v->arr[at(p)];
      if (!pj.is_obj()) continue;
      if (const JVal* pd = pj.get("public_discard"); pd && pd->is_arr()) {
        for (const auto& item : pd->arr) {
          if (d.public_discard_count[at(p)] >= BrassLancashireData<NPlayers>::kMaxPlayerDiscards) break;
          int ct = -1;
          if (item.is_str()) {
            ct = parse_card_type_str(item.s);
            if (ct >= 0) (void)alloc_card_id<NPlayers>(ct, used);
          } else {
            const int v = item.as_int(-1);
            if (v >= 0 && v < kNumCardTypes && (type_mode || v >= Cfg::kDeckSize || kCardTypeCounts<NPlayers>[at(v)] > 0)) {
              ct = v;
              (void)alloc_card_id<NPlayers>(ct, used);
            } else if (v >= 0 && v < Cfg::kDeckSize && !used[at(v)]) {
              used[at(v)] = true;
              ct = kCardIdToType<NPlayers>[at(v)];
            }
          }
          if (ct >= 0) d.public_discard[at(p)][at(d.public_discard_count[at(p)]++)] = static_cast<std::int8_t>(ct);
        }
      }
    }
  }

  d.phase = static_cast<std::int8_t>(root.get_int("phase", kPhaseChooseAction));
  d.resume_kind = static_cast<std::int8_t>(root.get_int("resume_kind", kResumeNone));
  d.pending_action = static_cast<std::int8_t>(root.get_int("pending_action", -1));
  d.pending_card1 = static_cast<std::int8_t>(root.get_int("pending_card1", -1));
  d.pending_card2 = static_cast<std::int8_t>(root.get_int("pending_card2", -1));
  d.pending_slot = static_cast<std::int8_t>(root.get_int("pending_slot", -1));
  d.pending_ind = static_cast<std::int8_t>(root.get_int("pending_ind", -1));
  d.pending_link1 = static_cast<std::int8_t>(root.get_int("pending_link1", -1));
  d.pending_link2 = static_cast<std::int8_t>(root.get_int("pending_link2", -1));
  d.pending_coal_left = static_cast<std::int8_t>(root.get_int("pending_coal_left", 0));
  d.pending_iron_left = static_cast<std::int8_t>(root.get_int("pending_iron_left", 0));
  d.pending_sell_count = static_cast<std::int8_t>(root.get_int("pending_sell_count", 0));
  d.pending_develop_count = static_cast<std::int8_t>(root.get_int("pending_develop_count", 0));
  d.pending_shortfall_player = static_cast<std::int8_t>(root.get_int("pending_shortfall_player", -1));
  d.pending_shortfall_owed = root.get_int("pending_shortfall_owed", 0);
  d.pending_shortfall_next = static_cast<std::int8_t>(root.get_int("pending_shortfall_next", 0));
  d.current_player = static_cast<std::int8_t>(
      root.get_int("current_player", d.turn_order[at(std::clamp<int>(d.turn_idx, 0, Cfg::kPlayers - 1))]));

  auto pool = remaining_shuffled_pool<NPlayers>(used, seed);
  int pidx = 0;
  for (int p = 0; p < Cfg::kPlayers; ++p) {
    while (known_hand[at(p)] < d.hand_size[at(p)] && pidx < static_cast<int>(pool.size())) {
      d.hand_cards[at(p)][at(pool[at(pidx++)])] = 1;
      ++known_hand[at(p)];
    }
  }
  if (!under_v) {
    const int want_under = root.get_int("under_deck_size", d.era == kEraCanal ? Cfg::kCanalUnderDeckCount : 0);
    while (d.under_deck_size < want_under && pidx < static_cast<int>(pool.size())) {
      d.under_deck[at(d.under_deck_size++)] = static_cast<std::int8_t>(pool[at(pidx++)]);
    }
  }
  if (!deck_v) {
    const int rem_avail = static_cast<int>(pool.size()) - pidx;
    const int want_deck = std::min(rem_avail, root.get_int("deck_size", rem_avail));
    for (int i = 0; i < want_deck; ++i) {
      d.deck[at(d.deck_size++)] = static_cast<std::int8_t>(pool[at(pidx++)]);
    }
  }
  d.deck_at_round_start = static_cast<std::int8_t>(root.get_int("deck_at_round_start", d.deck_size));
  st.reinit_viz();
}

}  // namespace

template <int NPlayers>
void load_external_state_brasslancashire(IGameState& state, const std::string& payload) {
  auto& st = checked_cast<BrassLancashireState<NPlayers>>(state);
  std::size_t pos = 0;
  while (pos < payload.size() && std::isspace(static_cast<unsigned char>(payload[pos]))) ++pos;
  if (pos < payload.size() && payload[pos] == '{') {
    const JVal root = JsonParser(payload).parse();
    if (!root.is_obj()) throw std::invalid_argument("brasslancashire: expected JSON object");
    const std::string cmd = root.get_str("cmd");
    if (cmd == "reset_setup") apply_reset_setup_json(st, root);
    else if (cmd == "set_rail_decks") apply_set_rail_decks_json(st, root);
    else if (cmd.empty() || cmd == "load_bga_state") apply_bga_state_json(st, root);
    else throw std::invalid_argument("brasslancashire external_state_loader: unknown cmd '" + cmd + "'");
    return;
  }

  std::istringstream iss(payload);
  std::string cmd;
  iss >> cmd;
  if (cmd == "setup") {
    using Cfg = BrassLancashireConfig<NPlayers>;
    std::array<std::int8_t, Cfg::kDeckSize> deck_order{};
    std::array<std::int8_t, Cfg::kNumDcmTiles> dcm_order{};
    std::array<std::int8_t, Cfg::kPlayers> order{};
    std::uint64_t rseed = 1;
    int vlink = 0;
    for (int i = 0; i < Cfg::kDeckSize; ++i) { int v = 0; iss >> v; deck_order[at(i)] = static_cast<std::int8_t>(v); }
    for (int i = 0; i < Cfg::kNumDcmTiles; ++i) { int v = 0; iss >> v; dcm_order[at(i)] = static_cast<std::int8_t>(v); }
    for (int i = 0; i < Cfg::kPlayers; ++i) { int v = 0; iss >> v; order[at(i)] = static_cast<std::int8_t>(v); }
    if (iss >> rseed) { (void)(iss >> vlink); }
    st.reset_from_setup(deck_order, dcm_order, order, rseed, vlink != 0);
    return;
  }
  throw std::invalid_argument("brasslancashire external_state_loader: unknown command '" + cmd + "'");
}

template <int NPlayers>
AnyMap serialize_brasslancashire_state_for_viewer(const IGameState& state, int viewer) {
  using Cfg = BrassLancashireConfig<NPlayers>;
  const auto& d = checked_cast<BrassLancashireState<NPlayers>>(state).data;
  AnyMap m;
  m["num_players"] = std::any(NPlayers);
  m["era"] = std::any(static_cast<int>(d.era));
  m["era_name"] = std::any(std::string(d.era == kEraCanal ? "Canal" : "Rail"));
  m["round"] = std::any(static_cast<int>(d.round));
  m["max_rounds"] = std::any(Cfg::kRoundsPerEra);
  std::vector<int> torder;
  torder.reserve(NPlayers);
  for (int i = 0; i < NPlayers; ++i) torder.push_back(static_cast<int>(d.turn_order[at(i)]));
  m["turn_order"] = std::any(std::move(torder));
  m["turn_idx"] = std::any(static_cast<int>(d.turn_idx));
  m["current_player"] = std::any(static_cast<int>(d.current_player));
  m["actions_left"] = std::any(static_cast<int>(d.actions_left));
  m["phase"] = std::any(static_cast<int>(d.phase));
  m["phase_name"] = std::any(std::string(phase_name_str(d.phase)));
  m["deck_size"] = std::any(static_cast<int>(d.deck_size));
  m["under_deck_size"] = std::any(static_cast<int>(d.under_deck_size));
  m["deck_at_round_start"] = std::any(static_cast<int>(d.deck_at_round_start));
  m["loans_allowed"] = std::any(loans_allowed(d));
  m["virtual_link_enabled"] = std::any(d.virtual_link_enabled);
  m["is_terminal"] = std::any(d.game_over);
  m["game_over"] = std::any(d.game_over);
  m["winner"] = std::any(static_cast<int>(d.winner));
  m["ply"] = std::any(d.ply);

  AnyMap pending;
  pending["resume_kind"] = std::any(static_cast<int>(d.resume_kind));
  pending["action"] = std::any(static_cast<int>(d.pending_action));
  pending["card1"] = std::any(static_cast<int>(d.pending_card1));
  pending["card2"] = std::any(static_cast<int>(d.pending_card2));
  pending["slot"] = std::any(static_cast<int>(d.pending_slot));
  pending["ind"] = std::any(static_cast<int>(d.pending_ind));
  pending["link1"] = std::any(static_cast<int>(d.pending_link1));
  pending["link2"] = std::any(static_cast<int>(d.pending_link2));
  pending["coal_left"] = std::any(static_cast<int>(d.pending_coal_left));
  pending["iron_left"] = std::any(static_cast<int>(d.pending_iron_left));
  pending["sell_count"] = std::any(static_cast<int>(d.pending_sell_count));
  pending["develop_count"] = std::any(static_cast<int>(d.pending_develop_count));
  pending["shortfall_player"] = std::any(static_cast<int>(d.pending_shortfall_player));
  pending["shortfall_owed"] = std::any(d.pending_shortfall_owed);
  m["pending"] = std::any(std::move(pending));

  m["coal_market"] = std::any(static_cast<int>(d.coal_market));
  m["coal_buy_price"] = std::any(coal_buy_price(d.coal_market));
  m["iron_market"] = std::any(static_cast<int>(d.iron_market));
  m["iron_buy_price"] = std::any(iron_buy_price(d.iron_market));
  const int dcm_pos = std::clamp<int>(d.distant_market_pos, 0, kDcmTrackSize - 1);
  m["distant_market_pos"] = std::any(static_cast<int>(d.distant_market_pos));
  m["distant_market_income"] = std::any(kDcmTrack[at(dcm_pos)]);
  m["distant_deck_size"] = std::any(static_cast<int>(d.distant_deck_size));
  std::vector<int> dcm_rev;
  for (int i = 0; i < d.distant_discard_count; ++i) {
    dcm_rev.push_back(static_cast<int>(d.distant_discards[at(i)]));
  }
  m["distant_revealed"] = std::any(std::move(dcm_rev));

  std::vector<AnyMap> slots;
  slots.reserve(kNumBoardSlots);
  for (int s = 0; s < kNumBoardSlots; ++s) {
    const auto& bspec = kBoardSlots[at(s)];
    AnyMap sm;
    sm["slot"] = std::any(s);
    sm["city_id"] = std::any(static_cast<int>(bspec.city));
    sm["city"] = std::any(std::string(kLocations[at(bspec.city)].name));
    sm["city_display"] = std::any(std::string(kLocations[at(bspec.city)].display_name));
    sm["local_idx"] = std::any(static_cast<int>(bspec.local_idx));
    sm["allowed_mask"] = std::any(static_cast<int>(bspec.allowed_mask));
    std::vector<std::any> allowed;
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      if ((bspec.allowed_mask & ind_bit(ind)) != 0) allowed.emplace_back(std::string(kIndustryNames[at(ind)]));
    }
    sm["allowed_industries"] = std::any(std::move(allowed));
    sm["owner"] = std::any(static_cast<int>(d.slot_owner[at(s)]));
    const int ind = d.slot_industry[at(s)];
    sm["industry"] = std::any(ind);
    sm["industry_name"] = std::any(
        (ind >= 0 && ind < kNumIndustries) ? std::string(kIndustryNames[at(ind)]) : std::string());
    sm["level"] = std::any(static_cast<int>(d.slot_level[at(s)]));
    sm["flipped"] = std::any(static_cast<int>(d.slot_flipped[at(s)]));
    sm["cubes"] = std::any(static_cast<int>(d.slot_cubes[at(s)]));
    slots.push_back(std::move(sm));
  }
  m["slots"] = std::any(std::move(slots));

  std::vector<AnyMap> links;
  links.reserve(kNumLinks);
  for (int l = 0; l < kNumLinks; ++l) {
    AnyMap lm;
    lm["link"] = std::any(l);
    lm["city_a_id"] = std::any(static_cast<int>(kLinks[at(l)].a));
    lm["city_b_id"] = std::any(static_cast<int>(kLinks[at(l)].b));
    lm["city_a"] = std::any(std::string(kLocations[at(kLinks[at(l)].a)].name));
    lm["city_b"] = std::any(std::string(kLocations[at(kLinks[at(l)].b)].name));
    lm["canal"] = std::any(kLinks[at(l)].canal);
    lm["rail"] = std::any(kLinks[at(l)].rail);
    lm["owner"] = std::any(static_cast<int>(d.link_owner[at(l)]));
    links.push_back(std::move(lm));
  }
  m["links"] = std::any(std::move(links));

  std::vector<AnyMap> players;
  std::vector<int> scores;
  players.reserve(NPlayers);
  scores.reserve(NPlayers);
  for (int p = 0; p < NPlayers; ++p) {
    AnyMap pm;
    pm["player"] = std::any(p);
    pm["money"] = std::any(d.money[at(p)]);
    pm["income_space"] = std::any(static_cast<int>(d.income_space[at(p)]));
    pm["income_level"] = std::any(income_level(d.income_space[at(p)]));
    pm["vp"] = std::any(d.vp[at(p)]);
    scores.push_back(d.vp[at(p)]);
    pm["round_spent"] = std::any(d.round_spent[at(p)]);
    pm["links_left"] = std::any(static_cast<int>(d.links_left[at(p)]));
    pm["hand_size"] = std::any(static_cast<int>(d.hand_size[at(p)]));

    bool masked = (viewer >= 0 && viewer < NPlayers && p != viewer);
    if (!masked) {
      for (int c = 0; c < Cfg::kDeckSize; ++c) {
        const std::int8_t v = d.hand_cards[at(p)][at(c)];
        if (v != 0 && v != 1) { masked = true; break; }
      }
    }
    if (masked) {
      const int hs = std::max<int>(0, d.hand_size[at(p)]);
      pm["hand_cards"] = std::any(std::vector<int>(hs, -1));
      pm["hand_card_ids"] = std::any(std::vector<int>(hs, -1));
      pm["hand_card_names"] = std::any(std::vector<std::any>(hs, std::any(std::string("?"))));
    } else {
      std::vector<int> htypes;
      std::vector<int> hids;
      std::vector<std::any> hnames;
      for (int c = 0; c < Cfg::kDeckSize; ++c) {
        if (d.hand_cards[at(p)][at(c)] == 1) {
          const int ct = kCardIdToType<NPlayers>[at(c)];
          htypes.push_back(ct);
          hids.push_back(c);
          hnames.emplace_back(std::string(kCardTypeNames[at(ct)]));
        }
      }
      pm["hand_cards"] = std::any(std::move(htypes));
      pm["hand_card_ids"] = std::any(std::move(hids));
      pm["hand_card_names"] = std::any(std::move(hnames));
    }

    std::vector<int> pdisc;
    std::vector<std::any> pdisc_names;
    for (int i = 0; i < d.public_discard_count[at(p)]; ++i) {
      const int ct = d.public_discard[at(p)][at(i)];
      pdisc.push_back(ct);
      pdisc_names.emplace_back(std::string((ct >= 0 && ct < kNumCardTypes) ? kCardTypeNames[at(ct)] : "?"));
    }
    pm["public_discard"] = std::any(std::move(pdisc));
    pm["public_discard_names"] = std::any(std::move(pdisc_names));

    std::vector<std::vector<int>> mat;
    mat.reserve(kNumIndustries);
    for (int ind = 0; ind < kNumIndustries; ++ind) {
      std::vector<int> row;
      row.reserve(kNumTileLevelSlots);
      for (int lv = 0; lv < kNumTileLevelSlots; ++lv) {
        row.push_back(static_cast<int>(d.mat_counts[at(p)][at(ind)][at(lv)]));
      }
      mat.push_back(std::move(row));
    }
    pm["mat_counts"] = std::any(std::move(mat));

    std::vector<int> sb(d.score_breakdown[at(p)].begin(), d.score_breakdown[at(p)].end());
    pm["score_breakdown"] = std::any(std::move(sb));
    players.push_back(std::move(pm));
  }
  m["players"] = std::any(std::move(players));
  m["scores"] = std::any(std::move(scores));
  return m;
}

template <int NPlayers>
AnyMap serialize_brasslancashire_state(const IGameState& state) {
  return serialize_brasslancashire_state_for_viewer<NPlayers>(state, -1);
}

template <int NPlayers>
AnyMap describe_brasslancashire_action(ActionId action) {
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));
  static constexpr const char* kCtrlNames[11] = {
      "build", "double_build", "network", "develop", "sell",
      "loan10", "loan20", "loan30", "pass", "distant_market", "done"};
  static constexpr const char* kCtrlLabels[11] = {
      "Build", "Double Build", "Network", "Develop", "Sell",
      "Loan £10", "Loan £20", "Loan £30", "Pass", "Sell -> Distant Market", "Done"};
  if (action >= 0 && action <= kActFinishSubAction) {
    m["type"] = std::any(std::string(
        action == kActSellToDistantMarket ? "sell_target" :
        (action == kActFinishSubAction ? "control" : "action")));
    m["name"] = std::any(std::string(kCtrlNames[action]));
    m["label"] = std::any(std::string(kCtrlLabels[action]));
  } else if (action >= kActCardBase && action < kActCardBase + kNumCardTypes) {
    const int ct = action - kActCardBase;
    const std::string cname = kCardTypeNames[at(ct)];
    m["type"] = std::any(std::string("card"));
    m["card_type"] = std::any(ct);
    m["name"] = std::any(cname);
    m["label"] = std::any("Card: " + cname);
  } else if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
    const int s = action - kActSlotBase;
    const auto& bspec = kBoardSlots[at(s)];
    const std::string city = kLocations[at(bspec.city)].name;
    m["type"] = std::any(std::string("slot"));
    m["slot"] = std::any(s);
    m["city"] = std::any(city);
    m["local_idx"] = std::any(static_cast<int>(bspec.local_idx));
    std::string label = "Slot #" + std::to_string(s) + ": " + city;
    if (bspec.is_single) {
      label += std::string(" (") + industry_display_name(bspec.ind0) + ")";
    }
    m["label"] = std::any(std::move(label));
  } else if (action >= kActLinkBase && action < kActLinkBase + kNumLinks) {
    const int l = action - kActLinkBase;
    const std::string ca = kLocations[at(kLinks[at(l)].a)].name;
    const std::string cb = kLocations[at(kLinks[at(l)].b)].name;
    m["type"] = std::any(std::string("link"));
    m["link"] = std::any(l);
    m["city_a"] = std::any(ca);
    m["city_b"] = std::any(cb);
    m["label"] = std::any("Link #" + std::to_string(l) + ": " + ca + " - " + cb);
  } else if (action >= kActIndBase && action < kActIndBase + kNumIndustries) {
    const int ind = action - kActIndBase;
    m["type"] = std::any(std::string("industry"));
    m["industry"] = std::any(ind);
    m["name"] = std::any(std::string(kIndustryNames[at(ind)]));
    m["label"] = std::any(std::string("Industry: ") + industry_display_name(ind));
  } else {
    m["type"] = std::any(std::string("invalid"));
    m["label"] = std::any(std::string("Invalid"));
  }
  return m;
}

template <int NPlayers>
AnyMap describe_brasslancashire_action_in_state(const IGameState& state, ActionId action) {
  AnyMap m = describe_brasslancashire_action<NPlayers>(action);
  const auto& d = checked_cast<BrassLancashireState<NPlayers>>(state).data;
  if (action >= kActSlotBase && action < kActSlotBase + kNumBoardSlots) {
    const int s = action - kActSlotBase;
    const std::string city = kLocations[at(kBoardSlots[at(s)].city)].name;
    if (d.slot_owner[at(s)] >= 0 && d.slot_industry[at(s)] >= 0) {
      m["label"] = std::any("Slot #" + std::to_string(s) + ": " + city + " (" +
                            industry_display_name(d.slot_industry[at(s)]) + " Lv" +
                            std::to_string(d.slot_level[at(s)]) + ")");
    } else if (d.phase == kPhaseBuildPickSlot && kBoardSlots[at(s)].is_single) {
      const int ind = kBoardSlots[at(s)].ind0;
      const int lv = d.lowest_level(d.current_player, ind);
      if (lv >= 0) {
        m["label"] = std::any("Slot #" + std::to_string(s) + ": " + city + " (" +
                              industry_display_name(ind) + " Lv" + std::to_string(lv) + ")");
      }
    }
  }
  return m;
}

#define BL_INSTANTIATE_IO(N)                                                                       \
  template std::vector<PublicEvent> extract_events_brasslancashire<N>(                              \
      const IGameState&, ActionId, const IGameState&, int);                                        \
  template void load_external_state_brasslancashire<N>(IGameState&, const std::string&);           \
  template AnyMap serialize_brasslancashire_state<N>(const IGameState&);                           \
  template AnyMap serialize_brasslancashire_state_for_viewer<N>(const IGameState&, int);           \
  template AnyMap describe_brasslancashire_action<N>(ActionId);                                    \
  template AnyMap describe_brasslancashire_action_in_state<N>(const IGameState&, ActionId)

BL_INSTANTIATE_IO(2);
BL_INSTANTIATE_IO(3);
BL_INSTANTIATE_IO(4);

#undef BL_INSTANTIATE_IO

}  // namespace board_ai::brasslancashire
