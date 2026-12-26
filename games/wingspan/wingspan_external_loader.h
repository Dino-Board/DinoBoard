#pragma once

#include <algorithm>
#include <any>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/viz_runtime.h"
#include "wingspan_belief.h"
#include "wingspan_data.h"
#include "wingspan_state.h"

namespace board_ai::wingspan {
namespace ext_json {

struct JVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
  bool b = false;
  double n = 0.0;
  std::string s;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;

  bool is_null() const { return type == kNull; }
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
    auto it = obj.find(k);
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
};

class Parser {
 public:
  explicit Parser(const std::string& src) : s_(src) {}
  JVal parse() {
    skip_ws();
    JVal v = parse_val();
    skip_ws();
    if (p_ != s_.size()) throw std::invalid_argument("wingspan json: trailing chars");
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
    if (p_ >= s_.size()) throw std::invalid_argument("wingspan json: unexpected EOF");
    return s_[p_++];
  }
  void expect(char c) {
    skip_ws();
    if (take() != c) throw std::invalid_argument(std::string("wingspan json: expected ") + c);
  }
  std::string parse_str() {
    expect('"');
    std::string out;
    while (p_ < s_.size()) {
      char c = take();
      if (c == '"') return out;
      if (c == '\\') {
        char e = take();
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'b') out.push_back('\b');
        else if (e == 'f') out.push_back('\f');
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u') {
          if (p_ + 4 > s_.size()) throw std::invalid_argument("wingspan json: bad \\u");
          p_ += 4;
          out.push_back('?');
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("wingspan json: unterminated string");
  }
  JVal parse_val() {
    skip_ws();
    char c = peek();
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
      if (peek() == ']') {
        take();
        return v;
      }
      while (true) {
        v.arr.push_back(parse_val());
        skip_ws();
        if (peek() == ',') {
          take();
          continue;
        }
        expect(']');
        return v;
      }
    }
    if (c == '{') {
      take();
      JVal v;
      v.type = JVal::kObj;
      skip_ws();
      if (peek() == '}') {
        take();
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_str();
        expect(':');
        v.obj.emplace(std::move(k), parse_val());
        skip_ws();
        if (peek() == ',') {
          take();
          continue;
        }
        expect('}');
        return v;
      }
    }
    if (s_.compare(p_, 4, "true") == 0) {
      p_ += 4;
      JVal v;
      v.type = JVal::kBool;
      v.b = true;
      return v;
    }
    if (s_.compare(p_, 5, "false") == 0) {
      p_ += 5;
      JVal v;
      v.type = JVal::kBool;
      v.b = false;
      return v;
    }
    if (s_.compare(p_, 4, "null") == 0) {
      p_ += 4;
      return JVal{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const char* start = s_.c_str() + p_;
      char* end = nullptr;
      double val = std::strtod(start, &end);
      if (end == start) throw std::invalid_argument("wingspan json: bad number");
      p_ = static_cast<std::size_t>(end - s_.c_str());
      JVal v;
      v.type = JVal::kNum;
      v.n = val;
      return v;
    }
    throw std::invalid_argument("wingspan json: unexpected token");
  }
};

inline std::vector<int> int_vec(const JVal* v) {
  std::vector<int> out;
  if (!v || !v->is_arr()) return out;
  out.reserve(v->arr.size());
  for (const auto& x : v->arr) out.push_back(x.as_int(0));
  return out;
}

}  // namespace ext_json

inline void load_wingspan_external(IGameState& state, const std::string& json_str) {
  using ext_json::int_vec;
  using ext_json::JVal;
  auto& st = checked_cast<WingspanState>(state);
  const JVal root = ext_json::Parser(json_str).parse();
  if (!root.is_obj()) throw std::invalid_argument("wingspan external_state_loader: expected JSON object");

  const int gb = std::clamp(root.get_int("goal_board_type", st.data.goal_board_type), 0, 1);
  const int lb = root.get_int("include_lang_bonuses", st.data.include_lang_bonuses) != 0 ? 1 : 0;
  const int pm = std::clamp(root.get_int("powerful_birds_mode", st.data.powerful_birds_mode), 0, 2);
  const int ss = root.get_int("include_swift_start", st.data.include_swift_start) != 0 ? 1 : 0;
  const JVal* seed_v = root.get("seed");
  const std::uint64_t seed = seed_v ? seed_v->as_u64(0x57494E475350414EULL) : 0x57494E475350414EULL;

  // Reset first so viz_ tensors match WingspanState::schema(), then clear into blank slate.
  st.reset_with_seed_and_options(seed, gb, lb, pm, ss);
  st.undo_stack_.clear();
  auto& d = st.data;
  d = WingspanData{};
  st.configure_options(gb, lb, pm, ss);
  d.round_goals.fill(-1);
  d.feeder_dice.fill(-1);
  d.tray_birds.fill(-1);
  d.display_birds.fill(-1);
  d.bird_known_discarded.fill(0);
  d.bird_known_tucked.fill(0);
  d.bonus_known_discarded.fill(0);
  d.pink_q_player.fill(-1);
  d.pink_q_slot.fill(-1);
  d.pink_q_kind.fill(0);
  d.bird_deck.fill(-1);
  d.bird_discard.fill(-1);
  d.bonus_deck.fill(-1);
  d.bonus_discard.fill(-1);
  for (int p = 0; p < kNumPlayers; ++p) {
    d.hand_known_public[static_cast<std::size_t>(p)].fill(0);
    d.hand_maybe_public[static_cast<std::size_t>(p)].fill(0);
    d.setup_dealt_birds[static_cast<std::size_t>(p)].fill(-1);
    d.setup_dealt_bonuses[static_cast<std::size_t>(p)].fill(-1);
    d.pending_commits[static_cast<std::size_t>(p)].fill(0);
    d.hand_has_bird[static_cast<std::size_t>(p)].fill(0);
    d.bonus_has_card[static_cast<std::size_t>(p)].fill(0);
    d.pending_bonus_choices[static_cast<std::size_t>(p)].fill(-1);
    d.seen_discarded_bonuses[static_cast<std::size_t>(p)].fill(0);
    for (int h = 0; h < kNumHabitats; ++h) {
      d.slot_bird[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)].fill(-1);
      d.slot_eggs[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)].fill(0);
      d.slot_cached[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)].fill(0);
      d.slot_tucked[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)].fill(0);
      d.pink_used[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)].fill(0);
    }
  }

  int observer = root.get_int("perspective", root.get_int("observer", root.get_int("viewer_seat", 0)));
  observer = std::clamp(observer, 0, kNumPlayers - 1);
  const int opp = 1 - observer;

  d.phase = static_cast<std::int8_t>(std::clamp(root.get_int("phase", kPhaseMainTurn), 0, 25));
  d.round = static_cast<std::int8_t>(std::clamp(root.get_int("round", 0), 0, kNumRounds - 1));
  d.ply = std::max(0, root.get_int("ply", 0));
  d.terminal = root.get_bool("terminal", false);
  d.winner = static_cast<std::int8_t>(std::clamp(root.get_int("winner", -1), -1, 1));
  d.first_player = static_cast<std::int8_t>(std::clamp(root.get_int("first_player", 0), 0, 1));
  d.current_player = static_cast<std::int8_t>(std::clamp(root.get_int("current_player", observer), 0, 1));
  d.turn_owner = static_cast<std::int8_t>(std::clamp(root.get_int("turn_owner", d.current_player), 0, 1));

  if (const JVal* am = root.get("acts_mask"); am && am->is_arr() && am->arr.size() >= 2) {
    d.acts_mask[0] = static_cast<std::int8_t>(am->arr[0].as_int(0) != 0 ? 1 : 0);
    d.acts_mask[1] = static_cast<std::int8_t>(am->arr[1].as_int(0) != 0 ? 1 : 0);
  } else if (d.phase == kPhaseSetup) {
    d.acts_mask = {1, 1};
  } else {
    d.acts_mask = {0, 0};
    d.acts_mask[static_cast<std::size_t>(d.current_player)] = 1;
  }

  const int def_cubes = std::max(1, 8 - static_cast<int>(d.round));
  if (const JVal* cl = root.get("cubes_left"); cl && cl->is_arr() && cl->arr.size() >= 2) {
    d.cubes_left[0] = static_cast<std::int8_t>(std::clamp(cl->arr[0].as_int(def_cubes), 0, 8));
    d.cubes_left[1] = static_cast<std::int8_t>(std::clamp(cl->arr[1].as_int(def_cubes), 0, 8));
  } else {
    d.cubes_left = {static_cast<std::int8_t>(def_cubes), static_cast<std::int8_t>(def_cubes)};
  }

  const auto rg = int_vec(root.get("round_goals"));
  for (int r = 0; r < kNumRounds && r < static_cast<int>(rg.size()); ++r) {
    if (rg[static_cast<std::size_t>(r)] >= -1 && rg[static_cast<std::size_t>(r)] < 16) {
      d.round_goals[static_cast<std::size_t>(r)] = static_cast<std::int8_t>(rg[static_cast<std::size_t>(r)]);
    }
  }
  if (const JVal* rgp = root.get("round_goal_pts"); rgp && rgp->is_arr() && rgp->arr.size() >= 2) {
    for (int p = 0; p < kNumPlayers; ++p) {
      const auto pv = int_vec(&rgp->arr[static_cast<std::size_t>(p)]);
      for (int r = 0; r < kNumRounds && r < static_cast<int>(pv.size()); ++r) {
        d.round_goal_pts[static_cast<std::size_t>(p)][static_cast<std::size_t>(r)] =
            static_cast<std::int8_t>(std::clamp(pv[static_cast<std::size_t>(r)], 0, 15));
      }
    }
  }

  const auto fd = int_vec(root.get("feeder_dice"));
  int fc = 0;
  for (int face : fd) {
    if (face >= 0 && face <= kDieInvOrSeed && fc < kNumFeederDice) {
      d.feeder_dice[static_cast<std::size_t>(fc++)] = static_cast<std::int8_t>(face);
    }
  }
  d.feeder_count = static_cast<std::int8_t>(fc);
  st.canonicalize_feeder();

  const auto tb = int_vec(root.get("tray_birds"));
  for (int i = 0; i < kTraySize && i < static_cast<int>(tb.size()); ++i) {
    const int b = tb[static_cast<std::size_t>(i)];
    d.tray_birds[static_cast<std::size_t>(i)] = (b >= 0 && b < kNumBirds) ? static_cast<std::int16_t>(b) : -1;
  }

  const auto db = int_vec(root.get("display_birds"));
  int disp_valid = 0;
  for (int i = 0; i < kMaxDisplayBirds && i < static_cast<int>(db.size()); ++i) {
    const int b = db[static_cast<std::size_t>(i)];
    if (b >= 0 && b < kNumBirds) {
      d.display_birds[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(b);
      ++disp_valid;
    }
  }
  d.display_picks_left = static_cast<std::int8_t>(
      std::clamp(root.get_int("display_picks_left", d.phase == kPhaseDraftDisplay ? disp_valid : 0), 0, 3));

  auto parse_card_flag_array = [](const JVal* arr_v, auto& dst, int n_cards) {
    if (!arr_v || !arr_v->is_arr()) return;
    if (static_cast<int>(arr_v->arr.size()) == n_cards) {
      bool looks_mask = true;
      for (const auto& x : arr_v->arr) {
        const int v = x.as_int(0);
        if (v != 0 && v != 1) { looks_mask = false; break; }
      }
      if (looks_mask) {
        for (int i = 0; i < n_cards; ++i) {
          dst[static_cast<std::size_t>(i)] =
              static_cast<std::int8_t>(arr_v->arr[static_cast<std::size_t>(i)].as_int(0));
        }
        return;
      }
    }
    for (const auto& x : arr_v->arr) {
      const int id = x.as_int(-1);
      if (id >= 0 && id < n_cards) dst[static_cast<std::size_t>(id)] = 1;
    }
  };
  parse_card_flag_array(root.get("bird_known_discarded"), d.bird_known_discarded, kNumBirds);
  std::array<std::int8_t, kNumBirds> req_bird_tucked{};
  parse_card_flag_array(root.get("bird_known_tucked"), req_bird_tucked, kNumBirds);
  std::array<std::int8_t, kNumBonuses> req_bonus_disc{};
  parse_card_flag_array(root.get("bonus_known_discarded"), req_bonus_disc, kNumBonuses);
  std::array<std::vector<int>, kNumPlayers> req_known_hand{};
  std::array<std::vector<int>, kNumPlayers> req_maybe_hand{};
  if (const JVal* hkp = root.get("hand_known_public"); hkp && hkp->is_arr() && hkp->arr.size() >= 2) {
    for (int p = 0; p < kNumPlayers; ++p) {
      std::array<std::int8_t, kNumBirds> tmp{};
      parse_card_flag_array(&hkp->arr[static_cast<std::size_t>(p)], tmp, kNumBirds);
      for (int b = 0; b < kNumBirds; ++b) if (tmp[static_cast<std::size_t>(b)]) req_known_hand[static_cast<std::size_t>(p)].push_back(b);
    }
  }
  if (const JVal* hmp = root.get("hand_maybe_public"); hmp && hmp->is_arr() && hmp->arr.size() >= 2) {
    for (int p = 0; p < kNumPlayers; ++p) {
      std::array<std::int8_t, kNumBirds> tmp{};
      parse_card_flag_array(&hmp->arr[static_cast<std::size_t>(p)], tmp, kNumBirds);
      for (int b = 0; b < kNumBirds; ++b) if (tmp[static_cast<std::size_t>(b)]) req_maybe_hand[static_cast<std::size_t>(p)].push_back(b);
    }
  }
  auto load_2d_3x5 = [&](const JVal* arr_v, auto& dst, int def_val) {
    if (!arr_v || !arr_v->is_arr()) return;
    if (arr_v->arr.size() == 15 && !arr_v->arr[0].is_arr()) {
      for (int idx = 0; idx < 15; ++idx) {
        dst[static_cast<std::size_t>(idx / 5)][static_cast<std::size_t>(idx % 5)] =
            static_cast<typename std::remove_reference_t<decltype(dst[0][0])>>(
                arr_v->arr[static_cast<std::size_t>(idx)].as_int(def_val));
      }
    } else {
      for (int h = 0; h < kNumHabitats && h < static_cast<int>(arr_v->arr.size()); ++h) {
        const auto row = int_vec(&arr_v->arr[static_cast<std::size_t>(h)]);
        for (int c = 0; c < kMaxHabitatSlots && c < static_cast<int>(row.size()); ++c) {
          dst[static_cast<std::size_t>(h)][static_cast<std::size_t>(c)] =
              static_cast<typename std::remove_reference_t<decltype(dst[0][0])>>(
                  row[static_cast<std::size_t>(c)]);
        }
      }
    }
  };

  auto load_player = [&](int p, const JVal& pj) {
    const auto sp = static_cast<std::size_t>(p);
    const auto fv = int_vec(pj.get("food"));
    for (int f = 0; f < kNumFoods && f < static_cast<int>(fv.size()); ++f) {
      d.food[sp][static_cast<std::size_t>(f)] =
          static_cast<std::int8_t>(std::max(0, fv[static_cast<std::size_t>(f)]));
    }
    load_2d_3x5(pj.get("slot_bird"), d.slot_bird[sp], -1);
    load_2d_3x5(pj.get("slot_eggs"), d.slot_eggs[sp], 0);
    load_2d_3x5(pj.get("slot_cached"), d.slot_cached[sp], 0);
    load_2d_3x5(pj.get("slot_tucked"), d.slot_tucked[sp], 0);
    load_2d_3x5(pj.get("pink_used"), d.pink_used[sp], 0);
    if (const JVal* slots = pj.get("slots"); slots && slots->is_arr()) {
      for (int idx = 0; idx < 15 && idx < static_cast<int>(slots->arr.size()); ++idx) {
        const JVal& sj = slots->arr[static_cast<std::size_t>(idx)];
        if (!sj.is_obj()) continue;
        const std::size_t h = static_cast<std::size_t>(idx / 5);
        const std::size_t c = static_cast<std::size_t>(idx % 5);
        const int b = sj.get_int("bird", -1);
        d.slot_bird[sp][h][c] = (b >= 0 && b < kNumBirds) ? static_cast<std::int16_t>(b) : -1;
        d.slot_eggs[sp][h][c] = static_cast<std::int8_t>(std::max(0, sj.get_int("eggs", 0)));
        d.slot_cached[sp][h][c] = static_cast<std::int8_t>(std::max(0, sj.get_int("cached", 0)));
        d.slot_tucked[sp][h][c] = static_cast<std::int8_t>(std::max(0, sj.get_int("tucked", 0)));
        d.pink_used[sp][h][c] = static_cast<std::int8_t>(sj.get_int("pink_used", 0) != 0 ? 1 : 0);
      }
    }
    for (int h = 0; h < kNumHabitats; ++h) {
      const auto sh = static_cast<std::size_t>(h);
      int cnt = 0;
      for (int c = 0; c < kMaxHabitatSlots; ++c) {
        const int b = d.slot_bird[sp][sh][static_cast<std::size_t>(c)];
        if (b >= 0 && b < kNumBirds) cnt = c + 1;
        else d.slot_bird[sp][sh][static_cast<std::size_t>(c)] = -1;
      }
      d.hab_count[sp][sh] = static_cast<std::int8_t>(cnt);
    }

    const JVal* hb_v = pj.get("hand_birds") ? pj.get("hand_birds") : pj.get("hand");
    int hb_cnt = 0;
    for (int b : int_vec(hb_v)) {
      if (b >= 0 && b < kNumBirds && d.hand_has_bird[sp][static_cast<std::size_t>(b)] == 0) {
        d.hand_has_bird[sp][static_cast<std::size_t>(b)] = 1;
        ++hb_cnt;
      }
    }
    d.hand_count[sp] = static_cast<std::int8_t>(std::max(hb_cnt, pj.get_int("hand_count", hb_cnt)));

    const JVal* bc_v = pj.get("bonus_cards") ? pj.get("bonus_cards") : pj.get("bonuses");
    int bc_cnt = 0;
    for (int bn : int_vec(bc_v)) {
      if (bn >= 0 && bn < kNumBonuses && d.bonus_has_card[sp][static_cast<std::size_t>(bn)] == 0) {
        d.bonus_has_card[sp][static_cast<std::size_t>(bn)] = 1;
        ++bc_cnt;
      }
    }
    d.bonus_count[sp] = static_cast<std::int8_t>(std::max(bc_cnt, pj.get_int("bonus_count", bc_cnt)));

    const auto sdb = int_vec(pj.get("setup_dealt_birds"));
    for (int i = 0; i < kStartDealBirds && i < static_cast<int>(sdb.size()); ++i) {
      const int b = sdb[static_cast<std::size_t>(i)];
      d.setup_dealt_birds[sp][static_cast<std::size_t>(i)] =
          (b >= 0 && b < kNumBirds) ? static_cast<std::int16_t>(b) : -1;
    }
    const auto sdbn = int_vec(pj.get("setup_dealt_bonuses"));
    for (int i = 0; i < kStartDealBonuses && i < static_cast<int>(sdbn.size()); ++i) {
      const int bn = sdbn[static_cast<std::size_t>(i)];
      d.setup_dealt_bonuses[sp][static_cast<std::size_t>(i)] =
          (bn >= 0 && bn < kNumBonuses) ? static_cast<std::int8_t>(bn) : -1;
    }
    const auto pc = int_vec(pj.get("pending_commits"));
    for (int i = 0; i < 3 && i < static_cast<int>(pc.size()); ++i) {
      d.pending_commits[sp][static_cast<std::size_t>(i)] =
          static_cast<std::int8_t>(pc[static_cast<std::size_t>(i)]);
    }
    const auto pbc = int_vec(pj.get("pending_bonus_choices"));
    for (int i = 0; i < kMaxBonusDrawChoices && i < static_cast<int>(pbc.size()); ++i) {
      const int bn = pbc[static_cast<std::size_t>(i)];
      d.pending_bonus_choices[sp][static_cast<std::size_t>(i)] =
          (bn >= 0 && bn < kNumBonuses) ? static_cast<std::int8_t>(bn) : -1;
    }
    for (int bn : int_vec(pj.get("seen_discarded_bonuses"))) {
      if (bn >= 0 && bn < kNumBonuses) d.seen_discarded_bonuses[sp][static_cast<std::size_t>(bn)] = 1;
    }
    for (int b : int_vec(pj.get("known_hand"))) {
      if (b >= 0 && b < kNumBirds) req_known_hand[sp].push_back(b);
    }
    for (int b : int_vec(pj.get("hand_known_public"))) {
      if (b >= 0 && b < kNumBirds) req_known_hand[sp].push_back(b);
    }
    for (int b : int_vec(pj.get("maybe_hand"))) {
      if (b >= 0 && b < kNumBirds) req_maybe_hand[sp].push_back(b);
    }
    for (int b : int_vec(pj.get("hand_maybe_public"))) {
      if (b >= 0 && b < kNumBirds) req_maybe_hand[sp].push_back(b);
    }
  };
  if (const JVal* pl = root.get("players"); pl && pl->is_arr()) {
    for (int p = 0; p < kNumPlayers && p < static_cast<int>(pl->arr.size()); ++p) {
      if (pl->arr[static_cast<std::size_t>(p)].is_obj()) {
        load_player(p, pl->arr[static_cast<std::size_t>(p)]);
      }
    }
  }
  for (int b : int_vec(root.get("known_opp_hand"))) {
    if (b >= 0 && b < kNumBirds) req_known_hand[static_cast<std::size_t>(opp)].push_back(b);
  }
  for (int b : int_vec(root.get("maybe_opp_hand"))) {
    if (b >= 0 && b < kNumBirds) req_maybe_hand[static_cast<std::size_t>(opp)].push_back(b);
  }

  if (d.phase == kPhaseSetup) {
    d.acts_mask = {1, 1};
    const auto so = static_cast<std::size_t>(observer);
    if (d.setup_dealt_birds[so][0] < 0) {
      int idx = 0;
      for (int b = 0; b < kNumBirds && idx < kStartDealBirds; ++b) {
        if (d.hand_has_bird[so][static_cast<std::size_t>(b)] == 1) {
          d.setup_dealt_birds[so][static_cast<std::size_t>(idx++)] = static_cast<std::int16_t>(b);
        }
      }
      if (idx == 0) {
        d.setup_dealt_birds[so].fill(WingspanState::kPlaceholderInt16);
      }
    }
    if (d.setup_dealt_bonuses[so][0] < 0 && d.setup_dealt_bonuses[so][1] < 0) {
      int idx = 0;
      for (int bn = 0; bn < kNumBonuses && idx < kStartDealBonuses; ++bn) {
        if (d.bonus_has_card[so][static_cast<std::size_t>(bn)] == 1) {
          d.setup_dealt_bonuses[so][static_cast<std::size_t>(idx++)] = static_cast<std::int8_t>(bn);
        }
      }
      if (idx == 0) {
        d.setup_dealt_bonuses[so][0] = WingspanState::kPlaceholderInt8;
      }
    }
    for (int p = 0; p < kNumPlayers; ++p) {
      const auto sp = static_cast<std::size_t>(p);
      d.hand_has_bird[sp].fill(0);
      d.bonus_has_card[sp].fill(0);
      d.hand_count[sp] = 0;
      d.bonus_count[sp] = 0;
      int fsum = 0;
      for (int f = 0; f < kNumFoods; ++f) fsum += d.food[sp][static_cast<std::size_t>(f)];
      if (fsum == 0) d.food[sp] = {1, 1, 1, 1, 1};
    }
  } else if (!d.terminal) {
    d.acts_mask[static_cast<std::size_t>(d.current_player)] = 1;
    if (d.cubes_left[static_cast<std::size_t>(d.turn_owner)] <= 0) {
      d.cubes_left[static_cast<std::size_t>(d.turn_owner)] = 1;
    }
    if (d.cubes_left[static_cast<std::size_t>(d.current_player)] <= 0) {
      d.cubes_left[static_cast<std::size_t>(d.current_player)] = 1;
    }
  }

  d.resume_point = static_cast<std::int8_t>(root.get_int("resume_point", kResumeTurnEnd));
  d.active_habitat = static_cast<std::int8_t>(root.get_int("active_habitat", kHabNone));
  d.brown_col = static_cast<std::int8_t>(root.get_int("brown_col", -1));
  d.active_slot = static_cast<std::int8_t>(root.get_int("active_slot", -1));
  d.active_spec_bird = static_cast<std::int16_t>(root.get_int("active_spec_bird", -1));
  d.pending_bird = static_cast<std::int16_t>(root.get_int("pending_bird", -1));
  d.pending_hab = static_cast<std::int8_t>(root.get_int("pending_hab", kHabNone));
  d.pending_forced_hab = static_cast<std::int8_t>(root.get_int("pending_forced_hab", kHabNone));
  d.pending_is_additional = static_cast<std::int8_t>(root.get_int("pending_is_additional", 0));
  d.pending_trade = static_cast<std::int8_t>(root.get_int("pending_trade", 0));
  d.pending_count = static_cast<std::int8_t>(root.get_int("pending_count", 0));
  d.pending_cache_dest = static_cast<std::int8_t>(root.get_int("pending_cache_dest", 0));
  d.pending_food_mask = static_cast<std::uint8_t>(root.get_int("pending_food_mask", 0));
  d.pending_can_reroll = static_cast<std::int8_t>(root.get_int("pending_can_reroll", st.can_reroll_feeder() ? 1 : 0));
  d.pending_nest_filter = static_cast<std::int8_t>(root.get_int("pending_nest_filter", kNestNone));
  d.pending_hab_filter = static_cast<std::int8_t>(root.get_int("pending_hab_filter", kHabNone));
  d.pending_exclude_slot = static_cast<std::int8_t>(root.get_int("pending_exclude_slot", -1));
  d.pending_laid_slot_mask = static_cast<std::uint16_t>(root.get_int("pending_laid_slot_mask", 0));
  d.pending_second_actor = static_cast<std::int8_t>(root.get_int("pending_second_actor", -1));
  const auto pfr = int_vec(root.get("pending_food_rem"));
  for (int f = 0; f < kNumFoods && f < static_cast<int>(pfr.size()); ++f) {
    d.pending_food_rem[static_cast<std::size_t>(f)] = static_cast<std::int8_t>(pfr[static_cast<std::size_t>(f)]);
  }
  d.pending_wild_rem = static_cast<std::int8_t>(root.get_int("pending_wild_rem", 0));
  d.pending_is_or_cost = static_cast<std::int8_t>(root.get_int("pending_is_or_cost", 0));
  d.pending_sub_half = static_cast<std::int8_t>(root.get_int("pending_sub_half", 0));
  d.turn_gained_food_mask = static_cast<std::uint8_t>(root.get_int("turn_gained_food_mask", 0));
  d.pending_eot_discards = static_cast<std::int8_t>(root.get_int("pending_eot_discards", 0));

  // Sub-phase safety guards so partial live DOM scraping never leaves 0 legal actions or invalid indices.
  if (!d.terminal) {
    const auto cp = static_cast<std::size_t>(d.current_player);
    if (d.phase == kPhasePowerChooseBonus &&
        d.pending_bonus_choices[cp][0] < 0 && d.pending_bonus_choices[cp][1] < 0) {
      d.pending_bonus_choices[cp][0] = WingspanState::kPlaceholderInt8;
    }
    if (d.feeder_count <= 0 &&
        (d.phase == kPhaseGainFeederDie || d.phase == kPhasePowerGainFeederDie || d.phase == kPhasePinkResolve)) {
      d.feeder_dice = {0, 1, 2, 3, 4};
      d.feeder_count = 5;
    }
    if (d.pending_food_mask == 0 &&
        (d.phase == kPhasePowerChooseSupplyFood || d.phase == kPhasePowerGainFeederDie || d.phase == kPhasePowerPayFood)) {
      d.pending_food_mask = 0x1Fu;
    }
    if (d.phase == kPhasePowerMoveHabitat || d.phase == kPhasePowerChooseRepeatTarget) {
      if (d.active_slot < 0 || d.active_slot >= kNumBoardSlots) {
        int h = (d.active_habitat >= 0 && d.active_habitat < kNumHabitats) ? d.active_habitat : 0;
        int c = std::max(0, static_cast<int>(d.hab_count[cp][static_cast<std::size_t>(h)]) - 1);
        d.active_slot = static_cast<std::int8_t>(h * kMaxHabitatSlots + c);
      }
      if (d.active_spec_bird < 0 || d.active_spec_bird >= kNumBirds) {
        const int sb = d.slot_bird[cp][static_cast<std::size_t>(d.active_slot / kMaxHabitatSlots)]
                                      [static_cast<std::size_t>(d.active_slot % kMaxHabitatSlots)];
        d.active_spec_bird = (sb >= 0 && sb < kNumBirds) ? static_cast<std::int16_t>(sb) : 0;
      }
    }
    if (d.phase == kPhaseLayEggs) {
      bool room = false;
      for (int h = 0; h < kNumHabitats && !room; ++h) {
        for (int c = 0; c < d.hab_count[cp][static_cast<std::size_t>(h)]; ++c) {
          const int b = d.slot_bird[cp][static_cast<std::size_t>(h)][static_cast<std::size_t>(c)];
          if (b >= 0 && d.slot_eggs[cp][static_cast<std::size_t>(h)][static_cast<std::size_t>(c)] < kBirdSpecs[static_cast<std::size_t>(b)].egg_limit) room = true;
        }
      }
      if (!room) d.phase = kPhasePowerLayEggs;
    }
    if (d.phase == kPhaseTradePayFood && st.total_food_supply(d.current_player) <= 0) {
      d.food[cp] = {1, 1, 1, 1, 1};
    }
    if ((d.phase == kPhasePlayPayEggs || d.phase == kPhaseTradePayEgg)) {
      bool any_egg = false;
      int first_h = -1, first_c = -1;
      for (int h = 0; h < kNumHabitats; ++h) {
        for (int c = 0; c < d.hab_count[cp][static_cast<std::size_t>(h)]; ++c) {
          if (first_h < 0) { first_h = h; first_c = c; }
          if (d.slot_eggs[cp][static_cast<std::size_t>(h)][static_cast<std::size_t>(c)] > 0) any_egg = true;
        }
      }
      if (!any_egg) {
        if (first_h >= 0) d.slot_eggs[cp][static_cast<std::size_t>(first_h)][static_cast<std::size_t>(first_c)] = 1;
        else d.phase = kPhasePowerPayEgg;
      }
    }
    if (d.phase == kPhaseTradeDiscardCard || d.phase == kPhaseDiscardHand) {
      bool any_hb = false;
      for (int b = 0; b < kNumBirds; ++b) if (d.hand_has_bird[cp][static_cast<std::size_t>(b)] == 1) { any_hb = true; break; }
      if (!any_hb) d.phase = (d.phase == kPhaseTradeDiscardCard) ? kPhaseGainFeederDie : kPhasePowerTuckFromHand;
    }
    if (d.phase == kPhaseDraftDisplay && d.display_birds[0] < 0) {
      int idx = 0;
      for (int tb_id : d.tray_birds) if (tb_id >= 0 && idx < kMaxDisplayBirds) d.display_birds[static_cast<std::size_t>(idx++)] = tb_id;
      if (idx == 0) d.display_birds[0] = 0;
      if (d.display_picks_left <= 0) d.display_picks_left = 1;
    }
    if (d.phase == kPhasePlayPayFood) {
      int rsum = d.pending_wild_rem;
      for (int f = 0; f < kNumFoods; ++f) rsum += d.pending_food_rem[static_cast<std::size_t>(f)];
      if (rsum <= 0 && d.pending_is_or_cost == 0) d.pending_wild_rem = 1;
      if (st.total_food_supply(d.current_player) <= 0) d.food[cp] = {1, 1, 1, 1, 1};
    }
  }

  d.pink_q_len = static_cast<std::int8_t>(std::clamp(root.get_int("pink_q_len", 0), 0, kMaxPinkQueue));
  const auto pqp = int_vec(root.get("pink_q_player"));
  const auto pqs = int_vec(root.get("pink_q_slot"));
  const auto pqk = int_vec(root.get("pink_q_kind"));
  for (int i = 0; i < d.pink_q_len; ++i) {
    const auto si = static_cast<std::size_t>(i);
    if (si < pqp.size()) d.pink_q_player[si] = static_cast<std::int8_t>(pqp[si]);
    if (si < pqs.size()) d.pink_q_slot[si] = static_cast<std::int8_t>(pqs[si]);
    if (si < pqk.size()) d.pink_q_kind[si] = static_cast<std::int8_t>(pqk[si]);
  }

  // Exact card-pool conservation for randomize_unseen across all 24 option combinations.
  int enabled_birds = 0, known_disc_cnt = 0, known_tucked_cnt = 0, visible_birds = 0, tucked_total = 0;
  std::array<std::uint8_t, kNumBirds> acc_b{};
  for (int b = 0; b < kNumBirds; ++b) {
    if (!d.is_bird_enabled(b)) {
      acc_b[static_cast<std::size_t>(b)] = 1;
      d.bird_known_discarded[static_cast<std::size_t>(b)] = 0;
      continue;
    }
    ++enabled_birds;
    if (d.hand_has_bird[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)]) {
      acc_b[static_cast<std::size_t>(b)] = 1;
      d.bird_known_discarded[static_cast<std::size_t>(b)] = 0;
    }
  }
  for (int i = 0; i < kStartDealBirds; ++i) {
    int sb = d.setup_dealt_birds[static_cast<std::size_t>(observer)][static_cast<std::size_t>(i)];
    if (sb >= 0 && sb < kNumBirds) {
      acc_b[static_cast<std::size_t>(sb)] = 1;
      d.bird_known_discarded[static_cast<std::size_t>(sb)] = 0;
    }
  }
  for (int tb_id : d.tray_birds) {
    if (tb_id >= 0 && tb_id < kNumBirds) {
      acc_b[static_cast<std::size_t>(tb_id)] = 1;
      d.bird_known_discarded[static_cast<std::size_t>(tb_id)] = 0;
    }
  }
  for (int db_id : d.display_birds) {
    if (db_id >= 0 && db_id < kNumBirds) {
      acc_b[static_cast<std::size_t>(db_id)] = 1;
      d.bird_known_discarded[static_cast<std::size_t>(db_id)] = 0;
    }
  }
  if (d.pending_bird >= 0 && d.pending_bird < kNumBirds) {
    acc_b[static_cast<std::size_t>(d.pending_bird)] = 1;
    d.bird_known_discarded[static_cast<std::size_t>(d.pending_bird)] = 0;
  }
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int h = 0; h < kNumHabitats; ++h) {
      for (int c = 0; c < d.hab_count[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)]; ++c) {
        int sb = d.slot_bird[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)][static_cast<std::size_t>(c)];
        if (sb >= 0 && sb < kNumBirds) {
          acc_b[static_cast<std::size_t>(sb)] = 1;
          d.bird_known_discarded[static_cast<std::size_t>(sb)] = 0;
        }
        tucked_total += d.slot_tucked[static_cast<std::size_t>(p)][static_cast<std::size_t>(h)][static_cast<std::size_t>(c)];
      }
    }
  }
  for (int b = 0; b < kNumBirds; ++b) {
    if (d.bird_known_discarded[static_cast<std::size_t>(b)]) {
      acc_b[static_cast<std::size_t>(b)] = 1;
      ++known_disc_cnt;
    }
  }
  if (d.phase != kPhaseSetup) {
    for (int b : req_known_hand[static_cast<std::size_t>(observer)]) {
      if (b >= 0 && b < kNumBirds &&
          d.hand_has_bird[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)] == 1) {
        d.hand_known_public[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)] = 1;
      }
    }
  }
  int valid_known_opp = 0;
  std::vector<int> clean_known_opp;
  for (int b : req_known_hand[static_cast<std::size_t>(opp)]) {
    if (d.phase != kPhaseSetup && b >= 0 && b < kNumBirds && !acc_b[static_cast<std::size_t>(b)] &&
        d.hand_known_public[static_cast<std::size_t>(opp)][static_cast<std::size_t>(b)] == 0 &&
        valid_known_opp < d.hand_count[static_cast<std::size_t>(opp)]) {
      acc_b[static_cast<std::size_t>(b)] = 1;
      d.hand_known_public[static_cast<std::size_t>(opp)][static_cast<std::size_t>(b)] = 1;
      clean_known_opp.push_back(b);
      ++valid_known_opp;
    }
  }
  int free_before_tuck = 0;
  for (int b = 0; b < kNumBirds; ++b) {
    if (!acc_b[static_cast<std::size_t>(b)]) ++free_before_tuck;
  }
  const int opp_need_b = (d.phase == kPhaseSetup ? kStartDealBirds : std::max(0, static_cast<int>(d.hand_count[static_cast<std::size_t>(opp)]) - valid_known_opp));
  const int max_known_tucked = std::max(0, free_before_tuck - opp_need_b);
  for (int b = 0; b < kNumBirds; ++b) {
    if (req_bird_tucked[static_cast<std::size_t>(b)] != 0 && !acc_b[static_cast<std::size_t>(b)] &&
        known_tucked_cnt < max_known_tucked) {
      d.bird_known_tucked[static_cast<std::size_t>(b)] = 1;
      acc_b[static_cast<std::size_t>(b)] = 1;
      ++known_tucked_cnt;
    }
  }
  if (d.phase != kPhaseSetup) {
    int obs_known_cnt = 0;
    for (int b = 0; b < kNumBirds; ++b) {
      if (d.hand_known_public[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)] == 1) ++obs_known_cnt;
    }
    if (d.hand_count[static_cast<std::size_t>(observer)] > obs_known_cnt) {
      for (int b : req_maybe_hand[static_cast<std::size_t>(observer)]) {
        if (b >= 0 && b < kNumBirds &&
            d.hand_known_public[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)] == 0 &&
            (d.hand_has_bird[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)] == 1 ||
             !acc_b[static_cast<std::size_t>(b)])) {
          d.hand_maybe_public[static_cast<std::size_t>(observer)][static_cast<std::size_t>(b)] = 1;
        }
      }
    }
    if (d.hand_count[static_cast<std::size_t>(opp)] > valid_known_opp) {
      for (int b : req_maybe_hand[static_cast<std::size_t>(opp)]) {
        if (b >= 0 && b < kNumBirds && !acc_b[static_cast<std::size_t>(b)]) {
          d.hand_maybe_public[static_cast<std::size_t>(opp)][static_cast<std::size_t>(b)] = 1;
        }
      }
    }
  }
  for (int b = 0; b < kNumBirds; ++b) if (!acc_b[static_cast<std::size_t>(b)]) ++visible_birds;  // unseen_birds count
  const int unrev_tucked = std::max(0, tucked_total - known_tucked_cnt);
  const int avail_b = std::max(0, visible_birds - unrev_tucked - opp_need_b);
  int req_bdeck = root.get_int("bird_deck_size", -1);
  if (req_bdeck < 0) {
    int req_bdisc = std::max(known_disc_cnt, root.get_int("bird_discard_size", known_disc_cnt));
    int unrev_disc = std::min(avail_b, req_bdisc - known_disc_cnt);
    d.bird_deck_size = static_cast<std::int16_t>(avail_b - unrev_disc);
    d.bird_discard_size = static_cast<std::int16_t>(known_disc_cnt + unrev_disc);
  } else {
    d.bird_deck_size = static_cast<std::int16_t>(std::clamp(req_bdeck, 0, avail_b));
    d.bird_discard_size = static_cast<std::int16_t>(known_disc_cnt + (avail_b - d.bird_deck_size));
  }

  for (int p = 0; p < kNumPlayers; ++p) {
    for (int bn = 0; bn < kNumBonuses; ++bn) {
      if (d.seen_discarded_bonuses[static_cast<std::size_t>(p)][static_cast<std::size_t>(bn)] != 0) {
        req_bonus_disc[static_cast<std::size_t>(bn)] = 1;
      }
    }
  }
  std::array<std::uint8_t, kNumBonuses> acc_bn{};
  std::array<std::uint8_t, kNumBonuses> conflict_bn{};
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!d.is_bonus_enabled(bn)) {
      acc_bn[static_cast<std::size_t>(bn)] = 1;
      conflict_bn[static_cast<std::size_t>(bn)] = 1;
      continue;
    }
    if (d.bonus_has_card[static_cast<std::size_t>(observer)][static_cast<std::size_t>(bn)]) {
      acc_bn[static_cast<std::size_t>(bn)] = 1;
      conflict_bn[static_cast<std::size_t>(bn)] = 1;
    }
    if (d.bonus_has_card[static_cast<std::size_t>(opp)][static_cast<std::size_t>(bn)]) {
      conflict_bn[static_cast<std::size_t>(bn)] = 1;
    }
  }
  for (int bn : d.setup_dealt_bonuses[static_cast<std::size_t>(observer)]) {
    if (bn >= 0 && bn < kNumBonuses) {
      acc_bn[static_cast<std::size_t>(bn)] = 1;
      conflict_bn[static_cast<std::size_t>(bn)] = 1;
    }
  }
  for (int bn : d.setup_dealt_bonuses[static_cast<std::size_t>(opp)]) {
    if (bn >= 0 && bn < kNumBonuses) conflict_bn[static_cast<std::size_t>(bn)] = 1;
  }
  for (int bn : d.pending_bonus_choices[static_cast<std::size_t>(observer)]) {
    if (bn >= 0 && bn < kNumBonuses) {
      acc_bn[static_cast<std::size_t>(bn)] = 1;
      conflict_bn[static_cast<std::size_t>(bn)] = 1;
    }
  }
  for (int bn : d.pending_bonus_choices[static_cast<std::size_t>(opp)]) {
    if (bn >= 0 && bn < kNumBonuses) conflict_bn[static_cast<std::size_t>(bn)] = 1;
  }
  const int opp_need_bn = static_cast<int>(d.bonus_count[static_cast<std::size_t>(opp)]) +
      (d.phase == kPhaseSetup ? kStartDealBonuses : 0) +
      ((d.phase == kPhasePowerChooseBonus && d.current_player == opp) ? kMaxBonusDrawChoices : 0);
  int free_bn_before_disc = 0;
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (!acc_bn[static_cast<std::size_t>(bn)]) ++free_bn_before_disc;
  }
  const int max_known_bdisc = std::max(0, free_bn_before_disc - opp_need_bn);
  int seen_bdisc = 0, unseen_bn = 0;
  for (int p = 0; p < kNumPlayers; ++p) d.seen_discarded_bonuses[static_cast<std::size_t>(p)].fill(0);
  for (int bn = 0; bn < kNumBonuses; ++bn) {
    if (req_bonus_disc[static_cast<std::size_t>(bn)] != 0 &&
        !conflict_bn[static_cast<std::size_t>(bn)] && !acc_bn[static_cast<std::size_t>(bn)] &&
        seen_bdisc < max_known_bdisc) {
      d.bonus_known_discarded[static_cast<std::size_t>(bn)] = 1;
      d.seen_discarded_bonuses[0][static_cast<std::size_t>(bn)] = 1;
      d.seen_discarded_bonuses[1][static_cast<std::size_t>(bn)] = 1;
      acc_bn[static_cast<std::size_t>(bn)] = 1;
      ++seen_bdisc;
    }
  }
  for (int bn = 0; bn < kNumBonuses; ++bn) if (!acc_bn[static_cast<std::size_t>(bn)]) ++unseen_bn;
  const int avail_bn = std::max(0, unseen_bn - opp_need_bn);
  int req_bndeck = root.get_int("bonus_deck_size", -1);
  if (req_bndeck < 0) {
    int req_bndisc = std::max(seen_bdisc, root.get_int("bonus_discard_size", seen_bdisc));
    int unrev_bndisc = std::min(avail_bn, req_bndisc - seen_bdisc);
    d.bonus_deck_size = static_cast<std::int8_t>(avail_bn - unrev_bndisc);
    d.bonus_discard_size = static_cast<std::int8_t>(seen_bdisc + unrev_bndisc);
  } else {
    d.bonus_deck_size = static_cast<std::int8_t>(std::clamp(req_bndeck, 0, avail_bn));
    d.bonus_discard_size = static_cast<std::int8_t>(seen_bdisc + (avail_bn - d.bonus_deck_size));
  }

  WingspanBeliefTracker tracker;
  AnyMap tk_payload;
  tk_payload[opp == 0 ? "known_hand_p0" : "known_hand_p1"] = std::any(clean_known_opp);
  tracker.init(st, observer, tk_payload);
  std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
  tracker.randomize_unseen(st, observer, rng);
  st.update_public_vp();
  if (d.terminal) st.finalize_game_scores();
}

}  // namespace board_ai::wingspan
