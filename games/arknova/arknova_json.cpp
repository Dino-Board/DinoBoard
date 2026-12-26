#include "arknova_json.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <mutex>
#include <unordered_map>

#include "arknova_internal.h"
#include "arknova_state.h"

namespace board_ai::arknova {
namespace {

// ---- a minimal JSON value, parser and writer ---------------------------------------------

struct J {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } t = kNull;
  bool b = false;
  long long num = 0;
  std::string s;
  std::vector<J> arr;
  std::vector<std::pair<std::string, J>> obj;

  bool is_null() const { return t == kNull; }
  const J* find(const std::string& key) const {
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  const J& at(const std::string& key) const {
    const J* v = find(key);
    if (!v) throw std::runtime_error("arknova json: missing key " + key);
    return *v;
  }
  long long i() const {
    if (t != kNum) throw std::runtime_error("arknova json: expected a number");
    return num;
  }
  bool boolean() const {
    if (t != kBool) throw std::runtime_error("arknova json: expected a bool");
    return b;
  }
  const std::string& str() const {
    if (t != kStr) throw std::runtime_error("arknova json: expected a string");
    return s;
  }
  const std::vector<J>& list() const {
    if (t != kArr) throw std::runtime_error("arknova json: expected a list");
    return arr;
  }
};

class Parser {
 public:
  explicit Parser(const std::string& text) : p_(text.c_str()), end_(text.c_str() + text.size()) {}
  J parse() {
    J v = value();
    ws();
    if (p_ != end_) fail("trailing characters");
    return v;
  }

 private:
  const char* p_;
  const char* end_;

  [[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("arknova json parse: ") + what); }
  void ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }
  bool lit(const char* w) {
    std::size_t n = std::strlen(w);
    if (static_cast<std::size_t>(end_ - p_) >= n && std::strncmp(p_, w, n) == 0) {
      p_ += n;
      return true;
    }
    return false;
  }
  std::string string() {
    if (*p_ != '"') fail("expected a string");
    ++p_;
    std::string out;
    while (p_ < end_ && *p_ != '"') {
      if (*p_ == '\\') {
        ++p_;
        if (p_ >= end_) fail("bad escape");
        char c = *p_;
        if (c == 'n') out += '\n';
        else if (c == 't') out += '\t';
        else if (c == 'u') {
          if (end_ - p_ < 5) fail("bad unicode escape");
          unsigned code = static_cast<unsigned>(std::stoul(std::string(p_ + 1, p_ + 5), nullptr, 16));
          if (code < 0x80) out += static_cast<char>(code);
          else if (code < 0x800) {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
          } else {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
          }
          p_ += 4;
        } else out += c;
        ++p_;
      } else {
        out += *p_++;
      }
    }
    if (p_ >= end_) fail("unterminated string");
    ++p_;
    return out;
  }
  J value() {
    ws();
    if (p_ >= end_) fail("unexpected end");
    J v;
    char c = *p_;
    if (c == '{') {
      v.t = J::kObj;
      ++p_;
      ws();
      if (*p_ == '}') {
        ++p_;
        return v;
      }
      while (true) {
        ws();
        std::string key = string();
        ws();
        if (*p_ != ':') fail("expected ':'");
        ++p_;
        v.obj.emplace_back(key, value());
        ws();
        if (*p_ == ',') {
          ++p_;
          continue;
        }
        if (*p_ == '}') {
          ++p_;
          return v;
        }
        fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      v.t = J::kArr;
      ++p_;
      ws();
      if (*p_ == ']') {
        ++p_;
        return v;
      }
      while (true) {
        v.arr.push_back(value());
        ws();
        if (*p_ == ',') {
          ++p_;
          continue;
        }
        if (*p_ == ']') {
          ++p_;
          return v;
        }
        fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      v.t = J::kStr;
      v.s = string();
      return v;
    }
    if (lit("null")) return v;
    if (lit("true")) {
      v.t = J::kBool;
      v.b = true;
      return v;
    }
    if (lit("false")) {
      v.t = J::kBool;
      return v;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      char* stop = nullptr;
      v.t = J::kNum;
      v.num = std::strtoll(p_, &stop, 10);
      if (stop == p_) fail("bad number");
      p_ = stop;
      return v;
    }
    fail("unexpected character");
  }
};

class Writer {
 public:
  std::string out;
  void raw(const std::string& s) { out += s; }
  void str(const std::string& s) {
    out += '"';
    for (char c : s) {
      if (c == '"' || c == '\\') out += '\\';
      out += c;
    }
    out += '"';
  }
  void num(long long v) { out += std::to_string(v); }
  void boolean(bool v) { out += v ? "true" : "false"; }
  void null() { out += "null"; }
  void key(const std::string& k) {
    sep();
    str(k);
    out += ':';
  }
  void begin(char c) {
    sep();
    out += c;
  }
  void end(char c) { out += c; }
  // Called before every value or key: a comma unless this is the first item of its container.
  void sep() {
    if (!out.empty() && out.back() != '[' && out.back() != '{' && out.back() != ':') out += ',';
  }
};

// Value writers: each writes a separator first.
void w_num(Writer& w, long long v) {
  w.sep();
  w.num(v);
}
void w_bool(Writer& w, bool v) {
  w.sep();
  w.boolean(v);
}
void w_str(Writer& w, const std::string& v) {
  w.sep();
  w.str(v);
}
void w_null(Writer& w) {
  w.sep();
  w.null();
}
void w_card(Writer& w, CardIdx c) {
  if (c == kNoCard) {
    w_null(w);
  } else {
    w_str(w, card_id_string(c));
  }
}
template <class It>
void w_cards(Writer& w, It first, It last) {
  w.begin('[');
  for (It it = first; it != last; ++it) w_card(w, *it);
  w.end(']');
}
void w_cells(Writer& w, CellMask cells) {
  w.begin('[');
  for (int c = 0; c < kMapCells; ++c) {
    if (!(cells >> c & 1)) continue;
    w.begin('[');
    w_num(w, map_cell(c).q);
    w_num(w, map_cell(c).r);
    w.end(']');
  }
  w.end(']');
}

CardIdx parse_card(const J& v) {
  if (v.is_null()) return kNoCard;
  return card_by_id(std::stoi(v.str()));
}

int name_index(const std::string& name, const char* const* names, int n, const char* what) {
  for (int i = 0; i < n; ++i) {
    if (name == names[i]) return i;
  }
  throw std::runtime_error(std::string("arknova json: unknown ") + what + " " + name);
}
int action_index(const std::string& name) { return name_index(name, kActionNames, kNumActions, "action"); }
int kind_index(const std::string& name) {
  return name_index(name, kBuildingKindNames, static_cast<int>(BuildingKind::kNumKinds), "building kind");
}

CellMask parse_cells(const J& v) {
  CellMask m = 0;
  for (const J& c : v.list()) {
    int idx = cell_index(static_cast<int>(c.list().at(0).i()), static_cast<int>(c.list().at(1).i()));
    if (idx < 0) throw std::runtime_error("arknova json: cell off the map");
    m |= CellMask{1} << idx;
  }
  return m;
}

// ---- frame data descriptors ---------------------------------------------------------------

struct Field {
  const char* name;
  char type;  // I int, B bool, C card, L card list, P player list, A action, M action list, K kinds list,
              // T task list, H animals phase, O "only" card list
  int off;
  int off2;
};

const std::vector<Field>& frame_fields(FrameKind k) {
  static const std::map<FrameKind, std::vector<Field>> table = {
      {FrameKind::ab_boost, {{"action", 'A', fd::boost_action, 0}}},
      {FrameKind::ab_dig, {{"left", 'I', fd::left, 0}, {"rescue", 'B', fd::dig_rescue, 0}}},
      {FrameKind::ab_shark, {{"left", 'I', fd::left, 0}, {"appeal", 'I', fd::shark_appeal, 0}}},
      {FrameKind::continent_marker, {{"any", 'B', fd::marker_any, 0}, {"areas", 'I', fd::marker_areas, 0}}},
      {FrameKind::drawn_effect, {{"effect", 'I', fd::drawn_kind, 0}, {"amount", 'I', fd::drawn_amount, 0}}},
      {FrameKind::ab_sun, {{"left", 'I', fd::left, 0}}},
      {FrameKind::ab_pouch, {{"left", 'I', fd::left, 0}}},
      {FrameKind::ab_hunter, {{"cards", 'L', fd::cards_n, fd::cards_list}}},
      {FrameKind::ab_resist, {{"cards", 'L', fd::cards_n, fd::cards_list}}},
      {FrameKind::ab_hypnosis_pick, {{"candidates", 'P', fd::candidates_n, fd::candidates}, {"reach", 'I', fd::hypnosis_reach, 0}}},
      {FrameKind::ab_pilfer_pick, {{"candidates", 'P', fd::candidates_n, fd::candidates}}},
      {FrameKind::ab_pick, {{"cards", 'L', fd::pick_n, fd::pick_cards}, {"count", 'I', fd::pick_count, 0}}},
      {FrameKind::ab_pilfer, {{"thief", 'I', fd::pilfer_thief, 0}}},
      {FrameKind::ab_project, {{"only", 'O', fd::project_only, 0}}},
      {FrameKind::ab_snap,
       {{"left", 'I', fd::left, 0}, {"can_replenish", 'B', fd::snap_can_replenish, 0},
        {"replenish_between", 'B', fd::snap_replenish_between, 0}}},
      {FrameKind::act_animals,
       {{"remaining", 'I', fd::animals_remaining, 0}, {"played", 'I', fd::animals_played, 0},
        {"phase", 'H', fd::animals_phase, 0}, {"all_small", 'B', fd::animals_all_small, 0},
        {"upgraded", 'B', fd::animals_upgraded, 0}, {"can_a1", 'B', fd::animals_can_a1, 0}}},
      {FrameKind::act_association,
       {{"strength", 'I', fd::assoc_strength, 0}, {"remaining", 'I', fd::assoc_remaining, 0},
        {"used", 'T', fd::assoc_used, 0}, {"donated", 'B', fd::assoc_donated, 0}, {"side2", 'B', fd::assoc_side2, 0}}},
      {FrameKind::act_build,
       {{"budget", 'I', fd::build_budget, 0}, {"built", 'K', fd::build_built_n, fd::build_built},
        {"upgraded", 'B', fd::build_upgraded, 0}, {"normal_done", 'B', fd::build_normal_done, 0},
        {"engineer_used", 'B', fd::build_engineer_used, 0}, {"extra_used", 'B', fd::build_extra_used, 0}}},
      {FrameKind::act_cards,
       {{"draw", 'I', fd::cards_draw, 0}, {"discard", 'I', fd::cards_discard, 0}, {"may_snap", 'I', fd::cards_may_snap, 0},
        {"upgraded", 'B', fd::cards_upgraded, 0}, {"drawn", 'I', fd::cards_drawn, 0},
        {"snap_left", 'I', fd::cards_snap_left, 0}}},
      {FrameKind::act_sponsors,
       {{"strength", 'I', sponsors_strength, 0}, {"budget", 'I', sponsors_budget, 0},
        {"played", 'I', sponsors_played, 0}, {"upgraded", 'B', sponsors_upgraded, 0},
        {"bonus_used", 'B', sponsors_bonus_used, 0}}},
      // Marine Worlds choice frames
      {FrameKind::setup_draft, {{"round", 'I', 0, 0}, {"done", 'I', 1, 0}}},
      {FrameKind::rep_bonus_tile, {{"overflow", 'I', 0, 0}}},
      {FrameKind::ab_trade, {{"side2", 'B', 0, 0}}},
      {FrameKind::ab_glide, {{"left", 'I', fd::left, 0}, {"icons", 'I', 1, 0}}},
      {FrameKind::ab_glide_bonus, {{"left", 'I', fd::left, 0}}},
      {FrameKind::ab_scuba, {{"cards", 'L', fd::cards_n, fd::cards_list}}},
      {FrameKind::ab_symbiosis, {{"self", 'C', 0, 0}}},
      {FrameKind::ab_reef, {{"cards", 'L', fd::cards_n, fd::cards_list}}},
      {FrameKind::ab_recon_remove,
       {{"left", 'I', 0, 0}, {"n", 'I', 1, 0},
        {"b0_kind", 'I', 3, 0}, {"b0_size", 'I', 4, 0}, {"b0_occupied", 'I', 5, 0}, {"b0_used", 'I', 6, 0}, {"b0_name", 'I', 7, 0},
        {"b1_kind", 'I', 8, 0}, {"b1_size", 'I', 9, 0}, {"b1_occupied", 'I', 10, 0}, {"b1_used", 'I', 11, 0}, {"b1_name", 'I', 12, 0},
        {"b2_kind", 'I', 13, 0}, {"b2_size", 'I', 14, 0}, {"b2_occupied", 'I', 15, 0}, {"b2_used", 'I', 16, 0}, {"b2_name", 'I', 17, 0}}},
      {FrameKind::ab_recon_place,
       {{"n", 'I', 0, 0}, {"free_pav", 'I', 1, 0}, {"free_kiosk", 'I', 2, 0},
        {"b0_kind", 'I', 3, 0}, {"b0_size", 'I', 4, 0}, {"b0_occupied", 'I', 5, 0}, {"b0_used", 'I', 6, 0}, {"b0_name", 'I', 7, 0},
        {"b1_kind", 'I', 8, 0}, {"b1_size", 'I', 9, 0}, {"b1_occupied", 'I', 10, 0}, {"b1_used", 'I', 11, 0}, {"b1_name", 'I', 12, 0},
        {"b2_kind", 'I', 13, 0}, {"b2_size", 'I', 14, 0}, {"b2_occupied", 'I', 15, 0}, {"b2_used", 'I', 16, 0}, {"b2_name", 'I', 17, 0}}},
      {FrameKind::act_animals_bonus, {{"mode", 'I', 0, 0}, {"val", 'I', 1, 0}}},
      {FrameKind::act_sponsors_bonus, {{"variant", 'I', 0, 0}, {"side2", 'B', 1, 0}, {"stage", 'I', 2, 0}}},
      {FrameKind::act_build_extra, {{"kind", 'I', 0, 0}, {"cost", 'I', 1, 0}}},
      {FrameKind::break_, {{"phase", 'I', fd::phase, 0}, {"order", 'P', fd::break_order_n, fd::break_order}}},
      {FrameKind::conservation_tile, {{"space", 'I', fd::tile_space, 0}}},
      {FrameKind::discard_hand, {{"count", 'I', fd::discard_count, 0}, {"limit", 'I', fd::discard_limit, 0}}},
      {FrameKind::extra_action,
       {{"actions", 'M', fd::extra_actions, 0}, {"optional", 'B', fd::extra_optional, 0}, {"owner", 'I', fd::extra_owner, 0}}},
      {FrameKind::extra_end,
       {{"phase", 'I', fd::phase, 0}, {"owner", 'I', fd::extra_end_owner, 0}, {"no_multiplier", 'B', fd::no_multiplier, 0}}},
      {FrameKind::final_scoring, {{"phase", 'I', fd::phase, 0}}},
      {FrameKind::free_build, {{"kinds", 'K', fd::free_build_n, fd::free_build_kinds}, {"extra_appeal", 'B', fd::free_build_extra_appeal, 0}}},
      {FrameKind::move_animals, {{"building", 'I', move_animals_building, 0}}},
      {FrameKind::paid_sponsor, {{"from_gray", 'B', 0, 0}}},
      {FrameKind::sponsor_building, {{"card", 'C', sponsor_building_card, 0}}},
      {FrameKind::turn_end, {{"phase", 'I', fd::phase, 0}, {"no_multiplier", 'B', fd::no_multiplier, 0}}},
  };
  static const std::vector<Field> none;
  auto it = table.find(k);
  return it == table.end() ? none : it->second;
}

constexpr const char* kAnimalPhases[] = {"play", "bonus", "take"};

void write_frame_data(Writer& w, const Frame& f) {
  w.begin('{');
  for (const Field& fl : frame_fields(f.kind)) {
    std::int16_t v = f.d[fl.off];
    if (v == kNull) continue;
    w.key(fl.name);
    switch (fl.type) {
      case 'I': w_num(w, v); break;
      case 'B': w_bool(w, v != 0); break;
      case 'C': w_card(w, v); break;
      case 'A': w_str(w, kActionNames[v]); break;
      case 'H': w_str(w, kAnimalPhases[v]); break;
      case 'O':
        w.begin('[');
        w_card(w, v);
        w.end(']');
        break;
      case 'L': w_cards(w, f.d + fl.off2, f.d + fl.off2 + v); break;
      case 'P':
        w.begin('[');
        for (int i = 0; i < v; ++i) w_num(w, f.d[fl.off2 + i]);
        w.end(']');
        break;
      case 'M':
        w.begin('[');
        for (int a = 0; a < kNumActions; ++a) {
          if (v >> a & 1) w_str(w, kActionNames[a]);
        }
        w.end(']');
        break;
      case 'T':
        w.begin('[');
        for (int t = 0; t < kNumTasks; ++t) {
          if (v >> t & 1) w_str(w, kTaskNames[t]);
        }
        w.end(']');
        break;
      case 'K':
        w.begin('[');
        for (int i = 0; i < v; ++i) {
          w.begin('[');
          w_str(w, kBuildingKindNames[f.d[fl.off2 + 2 * i]]);
          w_num(w, f.d[fl.off2 + 2 * i + 1]);
          w.end(']');
        }
        w.end(']');
        break;
      default: throw std::logic_error("bad frame field type");
    }
  }
  w.end('}');
}

void write_frame(Writer& w, const Frame& f) {
  w.begin('{');
  w.key("kind");
  w_str(w, frame_kind_name(f.kind));
  w.key("player");
  w_num(w, f.player);
  w.key("data");
  write_frame_data(w, f);
  w.end('}');
}

FrameKind frame_kind_from(const std::string& name) {
  for (int k = 0; k < static_cast<int>(FrameKind::kNumFrameKinds); ++k) {
    if (name == frame_kind_name(static_cast<FrameKind>(k))) return static_cast<FrameKind>(k);
  }
  throw std::runtime_error("arknova json: unknown frame kind " + name);
}

Frame read_frame(const J& v) {
  Frame f;
  f.kind = frame_kind_from(v.at("kind").str());
  f.player = static_cast<std::int8_t>(v.at("player").i());
  const J& data = v.at("data");
  for (const auto& kv : data.obj) {
    const Field* fl = nullptr;
    for (const Field& c : frame_fields(f.kind)) {
      if (kv.first == c.name) fl = &c;
    }
    if (!fl) throw std::runtime_error("arknova json: unknown data key " + kv.first + " for " + v.at("kind").str());
    const J& x = kv.second;
    if (x.is_null()) continue;
    std::int16_t& slot = f.d[fl->off];
    switch (fl->type) {
      case 'I': slot = static_cast<std::int16_t>(x.i()); break;
      case 'B': slot = x.boolean(); break;
      case 'C': slot = parse_card(x); break;
      case 'A': slot = static_cast<std::int16_t>(action_index(x.str())); break;
      case 'H': slot = static_cast<std::int16_t>(name_index(x.str(), kAnimalPhases, 3, "animals phase")); break;
      case 'O':
        if (x.list().size() != 1) throw std::runtime_error("arknova json: 'only' must hold one card");
        slot = parse_card(x.list()[0]);
        break;
      case 'L':
        slot = static_cast<std::int16_t>(x.list().size());
        for (std::size_t i = 0; i < x.list().size(); ++i) f.d[fl->off2 + i] = parse_card(x.list()[i]);
        break;
      case 'P':
        slot = static_cast<std::int16_t>(x.list().size());
        for (std::size_t i = 0; i < x.list().size(); ++i) f.d[fl->off2 + i] = static_cast<std::int16_t>(x.list()[i].i());
        break;
      case 'M':
        slot = 0;
        for (const J& a : x.list()) slot |= static_cast<std::int16_t>(1 << action_index(a.str()));
        break;
      case 'T':
        slot = 0;
        for (const J& t : x.list()) slot |= static_cast<std::int16_t>(1 << name_index(t.str(), kTaskNames, kNumTasks, "task"));
        break;
      case 'K':
        slot = static_cast<std::int16_t>(x.list().size());
        for (std::size_t i = 0; i < x.list().size(); ++i) {
          f.d[fl->off2 + 2 * i] = static_cast<std::int16_t>(kind_index(x.list()[i].list().at(0).str()));
          f.d[fl->off2 + 2 * i + 1] = static_cast<std::int16_t>(x.list()[i].list().at(1).i());
        }
        break;
      default: throw std::logic_error("bad frame field type");
    }
  }
  return f;
}

// ---- turn context ------------------------------------------------------------------------

void write_turn(Writer& w, const State& s, int depth) {
  w.begin('{');
  if (depth > 0) {
    const TurnCtx& t = s.turns[depth - 1];
    w.key("action");
    w_str(w, kActionNames[t.action]);
    w.key("after");
    w.begin('[');
    for (int i = 0; i < t.n_after; ++i) {
      w.begin('[');
      w_str(w, frame_kind_name(t.after[i].kind));
      w_num(w, t.after[i].player);
      write_frame_data(w, t.after[i]);
      w.end(']');
    }
    w.end(']');
    w.key("xtoken");
    w_bool(w, t.xtoken);
    if (t.has_strength) {
      w.key("strength");
      w_num(w, t.strength);
      w.key("base_strength");
      w_num(w, t.base_strength);
    }
    if (depth > 1) {
      w.key("outer");
      write_turn(w, s, depth - 1);
    }
  }
  w.end('}');
}

void read_turn(State& s, const J& v, int depth_from_top, std::vector<TurnCtx>& out) {
  if (v.obj.empty()) return;
  TurnCtx t;
  t.action = static_cast<std::int8_t>(action_index(v.at("action").str()));
  t.xtoken = v.at("xtoken").boolean();
  if (const J* st = v.find("strength")) {
    t.strength = static_cast<std::int8_t>(st->i());
    const J* base = v.find("base_strength");
    t.base_strength = static_cast<std::int8_t>(base ? base->i() : t.strength);
    t.has_strength = true;
  }
  for (const J& a : v.at("after").list()) {
    J frame_json;
    frame_json.t = J::kObj;
    frame_json.obj.emplace_back("kind", a.list().at(0));
    frame_json.obj.emplace_back("player", a.list().at(1));
    frame_json.obj.emplace_back("data", a.list().at(2));
    if (t.n_after >= kMaxAfter) throw std::runtime_error("arknova json: too many deferred frames");
    t.after[t.n_after++] = read_frame(frame_json);
  }
  if (const J* outer = v.find("outer")) read_turn(s, *outer, depth_from_top + 1, out);
  out.push_back(t);
}

// ---- players ------------------------------------------------------------------------------

void write_player(Writer& w, const Player& pl) {
  w.begin('{');
  w.key("appeal"); w_num(w, pl.appeal);
  w.key("money"); w_num(w, pl.money);
  w.key("conservation"); w_num(w, pl.conservation);
  w.key("reputation"); w_num(w, pl.reputation);
  w.key("xtokens"); w_num(w, pl.xtokens);
  w.key("upgraded");
  w.begin('[');
  for (int a = 0; a < kNumActions; ++a) {
    if (pl.is_upgraded(a)) w_str(w, kActionNames[a]);
  }
  w.end(']');
  w.key("workers"); w_num(w, pl.workers);
  w.key("workers_out");
  w.begin('{');
  for (int t = 0; t < kNumTasks; ++t) {
    if (!pl.workers_out[t]) continue;
    w.key(kTaskNames[t]);
    w_num(w, pl.workers_out[t]);
  }
  w.end('}');
  w.key("partner_zoos");
  w.begin('[');
  for (int i = 0; i < pl.n_partner_zoos; ++i) w_str(w, kContinentNames[pl.partner_zoos[i]]);
  w.end(']');
  w.key("universities");
  w.begin('[');
  for (int i = 0; i < pl.n_universities; ++i) w_str(w, kUniversityNames[pl.universities[i]]);
  w.end(']');
  w.key("tokens");
  w.begin('[');
  for (bool t : pl.tokens) w_bool(w, t);
  w.end(']');
  std::vector<CardIdx> hand = pl.hand_cards(), known;
  for (CardIdx c : hand) {
    if (pl.hand_known[c]) known.push_back(c);
  }
  w.key("hand"); w_cards(w, hand.begin(), hand.end());
  w.key("public_hand"); w_cards(w, known.begin(), known.end());
  w.key("zoo_cards"); w_cards(w, pl.zoo_cards, pl.zoo_cards + pl.n_zoo_cards);
  w.key("final_cards"); w_cards(w, pl.final_cards, pl.final_cards + pl.n_final);
  w.key("housing");
  w.begin('{');
  {
    std::array<std::uint8_t, kCardSlots> seen_housing{};
    for (int i = 0; i < pl.n_housing; ++i) {
      const CardIdx hc = pl.housing[i].card;
      if (hc >= 0 && hc < kCardSlots) {
        if (seen_housing[static_cast<std::size_t>(hc)]) continue;
        seen_housing[static_cast<std::size_t>(hc)] = 1;
      }
      w.key(card_id_string(hc));
      w.begin('[');
      w_num(w, pl.housing[i].building);
      w_num(w, pl.housing[i].used);
      w.end(']');
    }
  }
  w.end('}');
  w.key("action_tokens");
  w.begin('{');
  for (int a = 0; a < kNumActions; ++a) {
    if (!pl.n_action_tokens[a]) continue;
    w.key(kActionNames[a]);
    w.begin('[');
    for (int i = 0; i < pl.n_action_tokens[a]; ++i) w_str(w, kTokenKindNames[static_cast<int>(pl.action_tokens[a][i])]);
    w.end(']');
  }
  w.end('}');
  w.key("card_tokens");
  w.begin('{');
  CardIdx waza = card_by_id(227);
  for (int i = 0; i < pl.n_card_tokens; ++i) {
    const CardTokens& t = pl.card_tokens[i];
    w.key(card_id_string(t.card));
    if (t.card == waza) {
      w_str(w, t.n == kWazaSmall ? "small" : "large");
    } else {
      w_num(w, t.n);
    }
  }
  w.end('}');
  w.key("tucked"); w_cards(w, pl.tucked, pl.tucked + pl.n_tucked);
  {
    std::vector<CardIdx> kt, mt;
    for (int c = 0; c < num_cards(); ++c) {
      if (pl.known_tucked[c]) kt.push_back(static_cast<CardIdx>(c));
      if (pl.maybe_tucked[c]) mt.push_back(static_cast<CardIdx>(c));
    }
    if (!kt.empty()) {
      w.key("known_tucked"); w_cards(w, kt.begin(), kt.end());
    }
    if (!mt.empty()) {
      w.key("maybe_tucked"); w_cards(w, mt.begin(), mt.end());
    }
  }
  w.key("map_pack");
  w.begin('{');
  w.key("continent_markers");
  w.begin('[');
  for (int c = 0; c < kNumContinents; ++c) {
    if (pl.continent_markers >> c & 1) w_str(w, kContinentNames[c]);
  }
  w.end(']');
  w.key("rescued"); w_cards(w, pl.rescued, pl.rescued + pl.n_rescued);
  w.key("stored"); w_cards(w, pl.stored, pl.stored + pl.n_stored);
  w.key("concealed"); w_num(w, pl.concealed);
  w.key("quarters");
  w.begin('[');
  for (int a = 0; a < kDrawingBoardAreas; ++a) {
    if (pl.quarters >> a & 1) w_num(w, a);
  }
  w.end(']');
  w.key("hand_boost"); w_str(w, kHandBoostNames[pl.hand_boost]);
  w.end('}');
  w.key("full_cover_scored"); w_bool(w, pl.full_cover_scored);
  w.key("last_action");
  if (pl.last_action < 0) {
    w_null(w);
  } else {
    w_str(w, pl.last_action == kLastActionXtoken ? "xtoken" : kActionNames[pl.last_action]);
  }
  w.key("slots");
  w.begin('[');
  for (int a : pl.slots) w_str(w, kActionNames[a]);
  w.end(']');
  w.key("buildings");
  w.begin('[');
  for (int b = 0; b < pl.zoo.n_buildings; ++b) {
    const Building& bb = pl.zoo.buildings[b];
    w.begin('{');
    w.key("id"); w_num(w, b);
    w.key("kind"); w_str(w, kBuildingKindNames[static_cast<int>(bb.kind)]);
    w.key("size"); w_num(w, bb.size);
    w.key("cells"); w_cells(w, bb.cells);
    w.key("occupied"); w_bool(w, bb.occupied);
    w.key("used"); w_num(w, bb.used);
    w.key("name"); w_card(w, bb.name);
    w.key("extra_size"); w_num(w, bb.extra_size);
    w.end('}');
  }
  w.end(']');
  if (pl.marine_worlds) {
    w.key("marine_worlds");
    w.begin('{');
    w.key("action_variant");
    w.begin('[');
    for (int a = 0; a < kNumActions; ++a) w_num(w, pl.action_variant[a]);
    w.end(']');
    w.key("gray_tiles"); w_num(w, pl.gray_tiles);
    w.key("hand_plus1"); w_bool(w, pl.hand_plus1);
    w.key("no_placement_bonuses"); w_bool(w, pl.no_placement_bonuses);
    w.key("donations_made"); w_num(w, pl.donations_made);
    w.key("camouflage_left"); w_num(w, pl.camouflage_left);
    w.key("landscape_xtoken_used"); w_bool(w, pl.landscape_xtoken_used);
    w.key("draft_pool");
    w.begin('[');
    for (int i = 0; i < 3; ++i) w_num(w, pl.draft_pool[i]);
    w.end(']');
    w.key("draft_kept");
    w.begin('[');
    for (int i = 0; i < 3; ++i) w_num(w, pl.draft_kept[i]);
    w.end(']');
    w.key("draft_seen");
    w.begin('[');
    for (int i = 0; i < 4; ++i) w_num(w, pl.draft_seen[i]);
    w.end(']');
    // Lossless multi-aquarium housing list when any animal occupies >1 aquarium
    w.key("housing_list");
    w.begin('[');
    for (int i = 0; i < pl.n_housing; ++i) {
      w.begin('[');
      w_card(w, pl.housing[i].card);
      w_num(w, pl.housing[i].building);
      w_num(w, pl.housing[i].used);
      w.end(']');
    }
    w.end(']');
    w.end('}');
  }
  w.end('}');
}

template <class T, std::size_t N>
std::int8_t fill_list(T (&dst)[N], const std::vector<T>& src, const char* what) {
  if (src.size() > N) throw std::runtime_error(std::string("arknova json: too many ") + what);
  std::copy(src.begin(), src.end(), dst);
  return static_cast<std::int8_t>(src.size());
}

std::vector<CardIdx> parse_cards(const J& v) {
  std::vector<CardIdx> out;
  for (const J& c : v.list()) out.push_back(parse_card(c));
  return out;
}

void read_player(Player& pl, const J& v, int map) {
  pl = Player{};
  pl.zoo.map = static_cast<std::int8_t>(map);
  pl.appeal = static_cast<std::int16_t>(v.at("appeal").i());
  pl.money = static_cast<std::int16_t>(v.at("money").i());
  pl.conservation = static_cast<std::int16_t>(v.at("conservation").i());
  pl.reputation = static_cast<std::int8_t>(v.at("reputation").i());
  pl.xtokens = static_cast<std::int8_t>(v.at("xtokens").i());
  for (const J& a : v.at("upgraded").list()) pl.upgraded |= static_cast<std::uint8_t>(1u << action_index(a.str()));
  pl.workers = static_cast<std::int8_t>(v.at("workers").i());
  for (const auto& kv : v.at("workers_out").obj) {
    pl.workers_out[name_index(kv.first, kTaskNames, kNumTasks, "task")] = static_cast<std::int8_t>(kv.second.i());
  }
  for (const J& c : v.at("partner_zoos").list()) {
    if (pl.n_partner_zoos >= kMaxPartnerZoos) throw std::runtime_error("arknova json: too many partner zoos");
    pl.partner_zoos[pl.n_partner_zoos++] = static_cast<std::int8_t>(name_index(c.str(), kContinentNames, kNumContinents, "continent"));
  }
  for (const J& u : v.at("universities").list()) {
    if (pl.n_universities >= kMaxPlayerUniversities) throw std::runtime_error("arknova json: too many universities");
    pl.universities[pl.n_universities++] =
        static_cast<std::int8_t>(name_index(u.str(), kUniversityNames, kNumUniversities, "university"));
  }
  const auto& tokens = v.at("tokens").list();
  if (tokens.size() != kNumMapTokens) throw std::runtime_error("arknova json: map token count");
  for (int i = 0; i < kNumMapTokens; ++i) pl.tokens[i] = tokens[i].boolean();
  for (CardIdx c : parse_cards(v.at("hand"))) {
    if (c >= 0 && c < num_cards()) pl.hand[c] = 1;
    ++pl.hand_size;
  }
  if (const J* hs = v.find("hand_size"); hs && hs->t == J::kNum) {
    pl.hand_size = static_cast<std::int16_t>(std::clamp(std::max<int>(pl.hand_size, static_cast<int>(hs->i())), 0, num_cards()));
  }
  for (CardIdx c : parse_cards(v.at("public_hand"))) {
    if (c >= 0 && c < num_cards() && pl.hand[c]) pl.hand_known[c] = 1;
  }
  pl.n_zoo_cards = fill_list(pl.zoo_cards, parse_cards(v.at("zoo_cards")), "zoo cards");
  pl.n_final = fill_list(pl.final_cards, parse_cards(v.at("final_cards")), "final cards");
  for (const auto& kv : v.at("housing").obj) {
    const CardIdx cid = card_by_id(std::stoi(kv.first));
    const auto& lst = kv.second.list();
    if (!lst.empty() && lst[0].t == J::kArr) {
      for (const J& e : lst) {
        if (pl.n_housing >= kMaxHousing) throw std::runtime_error("arknova json: too many housed animals");
        HousingEntry& h = pl.housing[pl.n_housing++];
        h.card = cid;
        h.building = static_cast<std::int8_t>(e.list().at(0).i());
        h.used = static_cast<std::int8_t>(e.list().at(1).i());
      }
    } else {
      if (pl.n_housing >= kMaxHousing) throw std::runtime_error("arknova json: too many housed animals");
      HousingEntry& h = pl.housing[pl.n_housing++];
      h.card = cid;
      h.building = static_cast<std::int8_t>(lst.at(0).i());
      h.used = static_cast<std::int8_t>(lst.at(1).i());
    }
  }
  for (const auto& kv : v.at("action_tokens").obj) {
    int a = action_index(kv.first);
    for (const J& t : kv.second.list()) {
      if (pl.n_action_tokens[a] >= kMaxActionTokens) throw std::runtime_error("arknova json: too many action tokens");
      pl.action_tokens[a][pl.n_action_tokens[a]++] =
          static_cast<TokenKind>(name_index(t.str(), kTokenKindNames, 3, "action token"));
    }
  }
  for (const auto& kv : v.at("card_tokens").obj) {
    CardIdx c = card_by_id(std::stoi(kv.first));
    int n = kv.second.t == J::kStr ? (kv.second.str() == "small" ? kWazaSmall : kWazaLarge) : static_cast<int>(kv.second.i());
    card_tokens_set(pl, c, n);
  }
  pl.n_tucked = fill_list(pl.tucked, parse_cards(v.at("tucked")), "tucked cards");
  if (const J* kt = v.find("known_tucked")) {
    for (CardIdx c : parse_cards(*kt)) {
      if (c >= 0 && c < num_cards()) pl.known_tucked[c] = 1;
    }
  }
  if (const J* mt = v.find("maybe_tucked")) {
    for (CardIdx c : parse_cards(*mt)) {
      if (c >= 0 && c < num_cards()) pl.maybe_tucked[c] = 1;
    }
  }
  // The Zoo Map Packs' fields: required on their maps, optional elsewhere (all at their defaults).
  const J* pack = v.find("map_pack");
  if (!pack && map_def(map).rule >= MapRule::kGeographical) throw std::runtime_error("arknova json: player without map_pack");
  if (pack) {
    for (const J& c : pack->at("continent_markers").list()) {
      pl.continent_markers |= static_cast<std::uint8_t>(1u << name_index(c.str(), kContinentNames, kNumContinents, "continent"));
    }
    pl.n_rescued = fill_list(pl.rescued, parse_cards(pack->at("rescued")), "rescued animals");
    for (int i = 0; i < pl.n_rescued; ++i) {
      if (!pl.in_zoo(pl.rescued[i])) throw std::runtime_error("arknova json: a rescued animal is not among the zoo cards");
    }
    pl.n_stored = fill_list(pl.stored, parse_cards(pack->at("stored")), "stored cards");
    pl.concealed = static_cast<std::int8_t>(pack->at("concealed").i());
    if (pl.concealed < 0 || pl.concealed > 4) throw std::runtime_error("arknova json: concealed slots out of range");
    for (const J& a : pack->at("quarters").list()) {
      if (a.i() < 0 || a.i() >= kDrawingBoardAreas) throw std::runtime_error("arknova json: bad Drawing Board area");
      pl.quarters |= static_cast<std::uint8_t>(1u << a.i());
    }
    pl.hand_boost = static_cast<std::int8_t>(name_index(pack->at("hand_boost").str(), kHandBoostNames, 3, "hand boost"));
  }
  pl.full_cover_scored = v.at("full_cover_scored").boolean();
  const J& last = v.at("last_action");
  pl.last_action = last.is_null() ? -1 : last.str() == "xtoken" ? kLastActionXtoken : static_cast<std::int8_t>(action_index(last.str()));
  const auto& slots = v.at("slots").list();
  if (slots.size() != kNumActions) throw std::runtime_error("arknova json: slot count");
  for (int i = 0; i < kNumActions; ++i) pl.slots[i] = static_cast<std::int8_t>(action_index(slots[i].str()));
  for (const J& b : v.at("buildings").list()) {
    if (b.at("id").i() != pl.zoo.n_buildings) throw std::runtime_error("arknova json: building ids out of order");
    int id = pl.zoo.place(static_cast<BuildingKind>(kind_index(b.at("kind").str())), static_cast<int>(b.at("size").i()),
                          parse_cells(b.at("cells")), parse_card(b.at("name")), nullptr);
    Building& bb = pl.zoo.buildings[id];
    bb.occupied = b.at("occupied").boolean();
    bb.used = static_cast<std::int8_t>(b.at("used").i());
    bb.extra_size = static_cast<std::int8_t>(b.at("extra_size").i());
    if (bb.extra_size == 0) bb.extra_size = static_cast<std::int8_t>(map_outdoor_extra_size(pl, bb.kind, bb.cells));
  }
  if (const J* mwj = v.find("marine_worlds")) {
    pl.marine_worlds = true;
    if (const J* av = mwj->find("action_variant")) {
      for (int a = 0; a < kNumActions && a < static_cast<int>(av->list().size()); ++a) {
        pl.action_variant[a] = static_cast<std::int8_t>(av->list()[a].i());
      }
    }
    if (const J* gt = mwj->find("gray_tiles")) pl.gray_tiles = static_cast<std::uint8_t>(gt->i());
    if (const J* hp = mwj->find("hand_plus1")) pl.hand_plus1 = hp->boolean();
    if (const J* np = mwj->find("no_placement_bonuses")) pl.no_placement_bonuses = np->boolean();
    if (const J* dm = mwj->find("donations_made")) pl.donations_made = static_cast<std::int8_t>(dm->i());
    if (const J* cl = mwj->find("camouflage_left")) pl.camouflage_left = static_cast<std::int8_t>(cl->i());
    if (const J* lx = mwj->find("landscape_xtoken_used")) pl.landscape_xtoken_used = lx->boolean();
    if (const J* dp = mwj->find("draft_pool")) {
      for (int i = 0; i < 3 && i < static_cast<int>(dp->list().size()); ++i) {
        pl.draft_pool[i] = static_cast<std::int8_t>(dp->list()[i].i());
      }
    }
    if (const J* dk = mwj->find("draft_kept")) {
      for (int i = 0; i < 3 && i < static_cast<int>(dk->list().size()); ++i) {
        pl.draft_kept[i] = static_cast<std::int8_t>(dk->list()[i].i());
      }
    }
    if (const J* ds = mwj->find("draft_seen")) {
      for (int i = 0; i < 4 && i < static_cast<int>(ds->list().size()); ++i) {
        pl.draft_seen[i] = static_cast<std::int8_t>(ds->list()[i].i());
      }
    }
    pl.n_draft_pool = pl.n_draft_kept = 0;
    for (int i = 0; i < 3; ++i) {
      if (pl.draft_pool[i] >= 0) ++pl.n_draft_pool;
      if (pl.draft_kept[i] >= 0) ++pl.n_draft_kept;
    }
    if (const J* hl = mwj->find("housing_list")) {
      pl.n_housing = 0;
      for (const J& e : hl->list()) {
        if (pl.n_housing >= kMaxHousing) throw std::runtime_error("arknova json: too many housed animals");
        HousingEntry& h = pl.housing[pl.n_housing++];
        h.card = parse_card(e.list().at(0));
        h.building = static_cast<std::int8_t>(e.list().at(1).i());
        h.used = static_cast<std::int8_t>(e.list().at(2).i());
      }
    }
  }
}

void w_opt_int(Writer& w, int v) {
  if (v < 0) {
    w_null(w);
  } else {
    w_num(w, v);
  }
}

}  // namespace

std::string card_id_string(CardIdx c) {
  char buf[8];
  std::snprintf(buf, sizeof buf, "%03d", card(c).id);
  return buf;
}

std::string state_to_json(const State& s) {
  Writer w;
  w.begin('{');
  w.key("map"); w_str(w, map_def(s.map).key);
  w.key("players");
  w.begin('[');
  for (const Player& pl : s.players) write_player(w, pl);
  w.end(']');
  w.key("current"); w_num(w, s.current);
  w.key("turn_flags");
  w.begin('{');
  if (s.harbor_used) {
    w.key("harbor");
    w_bool(w, true);
  }
  w.end('}');
  w.key("deck"); w_cards(w, s.deck.begin(), s.deck.end());
  bool all_public_known = true;
  for (std::size_t i = 0; i < s.discard.size(); ++i) {
    const std::uint8_t vis = i < s.discard_vis.size() ? s.discard_vis[i] : kDiscardVisPublic;
    if (s.discard[i] < 0 || vis != kDiscardVisPublic) {
      all_public_known = false;
      break;
    }
  }
  if (all_public_known) {
    std::vector<CardIdx> discard = s.discard;
    std::sort(discard.begin(), discard.end());
    w.key("discard"); w_cards(w, discard.begin(), discard.end());
  } else {
    w.key("discard"); w_cards(w, s.discard.begin(), s.discard.end());
    w.key("discard_vis");
    w.begin('[');
    for (std::size_t i = 0; i < s.discard.size(); ++i) {
      w_num(w, i < s.discard_vis.size() ? s.discard_vis[i] : kDiscardVisPublic);
    }
    w.end(']');
  }
  if (!s.discard_next.empty()) {
    w.key("discard_next"); w_cards(w, s.discard_next.begin(), s.discard_next.end());
  }
  w.key("display"); w_cards(w, s.display, s.display + kDisplaySize);
  w.key("display_marks");
  w.begin('[');
  for (std::int8_t q : s.display_mark) w_opt_int(w, q);
  w.end(']');
  w.key("final_deck"); w_cards(w, s.final_deck.begin(), s.final_deck.end());
  w.key("break_pos"); w_num(w, s.break_pos);
  w.key("break_by"); w_opt_int(w, s.break_by);
  w.key("base_projects"); w_cards(w, s.base_projects, s.base_projects + s.n_base_projects);
  std::vector<CardIdx> bpd = s.base_project_deck;
  std::sort(bpd.begin(), bpd.end());
  w.key("base_project_deck"); w_cards(w, bpd.begin(), bpd.end());
  w.key("borrowed");
  if (s.borrowed_action < 0) {
    w_null(w);
  } else {
    w.begin('[');
    w_str(w, kActionNames[s.borrowed_action]);
    w_bool(w, s.borrowed_upgraded);
    w.end(']');
  }
  w.key("projects"); w_cards(w, s.projects, s.projects + s.n_projects);
  w.key("project_tokens");
  w.begin('{');
  for (int i = 0; i < s.n_project_tokens; ++i) {
    const ProjectTokens& t = s.project_tokens[i];
    w.key(card_id_string(t.project));
    w.begin('{');
    for (int k = 0; k < 3; ++k) {
      if (t.slot[k] < 0) continue;
      w.key(std::to_string(k + 1));
      if (t.slot[k] == kBlocked) {
        w_str(w, "blocked");
      } else {
        w_num(w, t.slot[k]);
      }
    }
    w.end('}');
  }
  w.end('}');
  w.key("donations"); w_num(w, s.donations);
  w.key("partner_zoos_available");
  w.begin('[');
  for (int c = 0; c < kNumContinents; ++c) {
    if (s.partner_zoos_available >> c & 1) w_str(w, kContinentNames[c]);
  }
  w.end(']');
  w.key("universities_available");
  w.begin('[');
  for (int u = 0; u < kBaseUniversities; ++u) {
    if (s.universities_available >> u & 1) w_str(w, kUniversityNames[u]);
  }
  w.end(']');
  if (s.marine_worlds) {
    w.key("marine_worlds");
    w.begin('{');
    w.key("generic_uni_available"); w_bool(w, s.generic_uni_available);
    w.key("new_unis_available");
    w.begin('[');
    for (int i = 0; i < kNumNewUniversities; ++i) {
      if (s.new_unis_available >> i & 1) w_str(w, kUniversityNames[kBaseUniversities + i]);
    }
    w.end(']');
    w.key("rep_bonus_tile");
    if (s.rep_bonus_tile < 0) w_null(w); else w_str(w, kBonusTileNames[s.rep_bonus_tile]);
    w.key("sponsors2_money_gained"); w_bool(w, s.sponsors2_money_gained);
    w.key("sponsors3_discount"); w_num(w, s.sponsors3_discount);
    w.key("ignore3_active"); w_bool(w, s.ignore3_active);
    w.key("wild_icon_active"); w_bool(w, s.wild_icon_active);
    w.key("build4_terrain_used"); w_bool(w, s.build4_terrain_used);
    w.key("partner_zoo_supply");
    w.begin('[');
    for (int c = 0; c < kNumContinents; ++c) w_num(w, s.partner_zoo_supply[c]);
    w.end(']');
    w.key("base_uni_supply");
    w.begin('[');
    for (int u = 0; u < kBaseUniversities; ++u) w_num(w, s.base_uni_supply[u]);
    w.end(']');
    w.end('}');
  }
  w.key("bonus_tiles");
  w.begin('{');
  for (int t = 0; t < 2; ++t) {
    w.key(std::to_string(kConservationTileSpaces[t]));
    w.begin('[');
    for (int i = 0; i < s.n_bonus_tiles[t]; ++i) w_str(w, kBonusTileNames[s.bonus_tiles[t][i]]);
    w.end(']');
  }
  w.end('}');
  w.key("final_card_discarded"); w_bool(w, s.final_card_discarded);
  w.key("end_by"); w_opt_int(w, s.end_by);
  w.key("final_turns"); w_opt_int(w, s.final_turns);
  w.key("over"); w_bool(w, s.over);
  if (s.promos) {
    w.key("promos"); w_bool(w, true);
  }
  w.key("scores");
  if (!s.over) {
    w_null(w);
  } else {
    w.begin('[');
    for (int p = 0; p < kPlayers; ++p) w_num(w, s.scores[p]);
    w.end(']');
  }
  w.key("turn");
  write_turn(w, s, s.turn_depth);
  w.key("stack");
  w.begin('[');
  for (int i = 0; i < s.stack_n; ++i) write_frame(w, s.stack[i]);
  w.end(']');
  w.end('}');
  return w.out;
}

void state_from_json(State& s, const std::string& json) {
  registry();
  J v = Parser(json).parse();
  s = State{};
  if (v.find("map")) {
    const int m = map_by_key(v.at("map").str());
    if (m < 0) throw std::runtime_error("arknova json: unknown map " + v.at("map").str());
    s.map = static_cast<std::int8_t>(m);
  }
  const auto& players = v.at("players").list();
  if (players.size() != kPlayers) throw std::runtime_error("arknova json: player count");
  for (int p = 0; p < kPlayers; ++p) read_player(s.players[p], players[p], s.map);
  s.current = static_cast<std::int8_t>(v.at("current").i());
  if (v.find("turn_flags")) {
    for (const auto& kv : v.at("turn_flags").obj) {
      if (kv.first != "harbor") throw std::runtime_error("arknova json: unknown turn flag " + kv.first);
      s.harbor_used = kv.second.boolean();
    }
  }
  s.deck = parse_cards(v.at("deck"));
  s.discard = parse_cards(v.at("discard"));
  s.discard_vis.assign(s.discard.size(), kDiscardVisPublic);
  for (std::size_t i = 0; i < s.discard.size(); ++i) {
    if (s.discard[i] == kNoCard) s.discard_vis[i] = kDiscardVisNone;
  }
  if (const J* dvis = v.find("discard_vis")) {
    const std::size_t n = std::min(dvis->list().size(), s.discard.size());
    for (std::size_t i = 0; i < n; ++i) {
      s.discard_vis[i] = static_cast<std::uint8_t>(dvis->list()[i].i() & 0x3);
    }
  }
  // Checked when drawn: a card may reach the discard pile later in the turn being replayed.
  if (const J* next = v.find("discard_next")) s.discard_next = parse_cards(*next);
  const auto& display = v.at("display").list();
  if (display.size() != kDisplaySize) throw std::runtime_error("arknova json: display size");
  for (int i = 0; i < kDisplaySize; ++i) s.display[i] = parse_card(display[i]);
  if (const J* marks = v.find("display_marks")) {
    if (marks->list().size() != kDisplaySize) throw std::runtime_error("arknova json: display_marks size");
    for (int i = 0; i < kDisplaySize; ++i) {
      const J& m = marks->list()[i];
      if (m.is_null()) continue;
      if (m.i() < 0 || m.i() >= kPlayers || s.display[i] == kNoCard) throw std::runtime_error("arknova json: bad display mark");
      s.display_mark[i] = static_cast<std::int8_t>(m.i());
    }
  } else if (map_def(s.map).rule >= MapRule::kGeographical) {
    throw std::runtime_error("arknova json: state without display_marks");
  }
  s.final_deck = parse_cards(v.at("final_deck"));
  s.break_pos = static_cast<std::int8_t>(v.at("break_pos").i());
  s.break_by = v.at("break_by").is_null() ? -1 : static_cast<std::int8_t>(v.at("break_by").i());
  s.n_base_projects = fill_list(s.base_projects, parse_cards(v.at("base_projects")), "base projects");
  s.base_project_deck = parse_cards(v.at("base_project_deck"));
  const J& borrowed = v.at("borrowed");
  if (!borrowed.is_null()) {
    s.borrowed_action = static_cast<std::int8_t>(action_index(borrowed.list().at(0).str()));
    s.borrowed_upgraded = borrowed.list().at(1).boolean();
  }
  s.n_projects = fill_list(s.projects, parse_cards(v.at("projects")), "projects");
  for (const auto& kv : v.at("project_tokens").obj) {
    if (s.n_project_tokens >= kMaxProjectsInPlay + 2) throw std::runtime_error("arknova json: too many projects");
    ProjectTokens& t = s.project_tokens[s.n_project_tokens++];
    t.project = card_by_id(std::stoi(kv.first));
    for (const auto& slot : kv.second.obj) {
      int pos = std::stoi(slot.first);
      t.slot[pos - 1] = slot.second.t == J::kStr ? kBlocked : static_cast<std::int8_t>(slot.second.i());
    }
  }
  s.donations = static_cast<std::int8_t>(v.at("donations").i());
  for (const J& c : v.at("partner_zoos_available").list()) {
    s.partner_zoos_available |= static_cast<std::uint8_t>(1u << name_index(c.str(), kContinentNames, kNumContinents, "continent"));
  }
  for (const J& u : v.at("universities_available").list()) {
    s.universities_available |=
        static_cast<std::uint8_t>(1u << name_index(u.str(), kUniversityNames, kNumUniversities, "university"));
  }
  for (int t = 0; t < 2; ++t) {
    const J* tiles = v.at("bonus_tiles").find(std::to_string(kConservationTileSpaces[t]));
    if (!tiles) continue;
    for (const J& name : tiles->list()) {
      if (s.n_bonus_tiles[t] >= 2) throw std::runtime_error("arknova json: too many bonus tiles");
      s.bonus_tiles[t][s.n_bonus_tiles[t]++] =
          static_cast<std::int8_t>(name_index(name.str(), kBonusTileNames, kNumBonusTiles, "bonus tile"));
    }
  }
  s.final_card_discarded = v.at("final_card_discarded").boolean();
  s.end_by = v.at("end_by").is_null() ? -1 : static_cast<std::int8_t>(v.at("end_by").i());
  s.final_turns = v.at("final_turns").is_null() ? -1 : static_cast<std::int8_t>(v.at("final_turns").i());
  s.over = v.at("over").boolean();
  if (v.find("promos")) s.promos = v.at("promos").boolean();
  if (const J* mwj = v.find("marine_worlds")) {
    s.marine_worlds = true;
    for (Player& pl : s.players) pl.marine_worlds = true;
    if (const J* g = mwj->find("generic_uni_available")) s.generic_uni_available = g->boolean();
    if (const J* nu = mwj->find("new_unis_available")) {
      s.new_unis_available = 0;
      for (const J& u : nu->list()) {
        int idx = name_index(u.str(), kUniversityNames, kNumUniversities, "university") - kBaseUniversities;
        if (idx >= 0 && idx < kNumNewUniversities) s.new_unis_available |= static_cast<std::uint8_t>(1u << idx);
      }
    }
    if (const J* rt = mwj->find("rep_bonus_tile")) {
      s.rep_bonus_tile = rt->is_null()
                             ? std::int8_t{-1}
                             : static_cast<std::int8_t>(name_index(rt->str(), kBonusTileNames, kNumBonusTiles, "bonus tile"));
    }
    if (const J* f2 = mwj->find("sponsors2_money_gained")) s.sponsors2_money_gained = f2->boolean();
    if (const J* f3 = mwj->find("sponsors3_discount")) s.sponsors3_discount = static_cast<std::int8_t>(f3->i());
    if (const J* ig = mwj->find("ignore3_active")) s.ignore3_active = ig->boolean();
    if (const J* wi = mwj->find("wild_icon_active")) s.wild_icon_active = wi->boolean();
    if (const J* b4 = mwj->find("build4_terrain_used")) s.build4_terrain_used = b4->boolean();
    if (const J* pzs = mwj->find("partner_zoo_supply")) {
      for (int c = 0; c < kNumContinents && c < static_cast<int>(pzs->list().size()); ++c) {
        s.partner_zoo_supply[c] = static_cast<std::int8_t>(pzs->list()[c].i());
      }
    }
    if (const J* bus = mwj->find("base_uni_supply")) {
      for (int u = 0; u < kBaseUniversities && u < static_cast<int>(bus->list().size()); ++u) {
        s.base_uni_supply[u] = static_cast<std::int8_t>(bus->list()[u].i());
      }
    }
  }
  if (!v.at("scores").is_null()) {
    for (int p = 0; p < kPlayers; ++p) s.scores[p] = static_cast<std::int16_t>(v.at("scores").list().at(p).i());
  }
  std::vector<TurnCtx> turns;
  read_turn(s, v.at("turn"), 0, turns);
  if (turns.size() > kMaxTurnDepth) throw std::runtime_error("arknova json: turn nesting too deep");
  s.turn_depth = static_cast<std::int8_t>(turns.size());
  for (std::size_t i = 0; i < turns.size(); ++i) s.turns[i] = turns[i];
  for (const J& f : v.at("stack").list()) {
    int fi = push(s, FrameKind::turn, 0);
    std::uint16_t uid = s.stack[fi].uid;
    s.stack[fi] = read_frame(f);
    s.stack[fi].uid = uid;
  }
  const J* unk_j = v.find("unknown_discard");
  const int unknown_discard = unk_j ? static_cast<int>(unk_j->i()) : 0;
  if (unknown_discard < 0) throw std::runtime_error("arknova json: negative unknown_discard");
  const bool has_null_discard = std::any_of(s.discard.begin(), s.discard.end(), [](CardIdx c) { return c == kNoCard; });
  if (has_null_discard || unknown_discard > 0) {
    std::vector<std::uint8_t> used(static_cast<std::size_t>(num_cards()), 0);
    auto mark_card = [&](int c) {
      if (c >= 0 && c < num_cards()) used[static_cast<std::size_t>(c)] = 1;
    };
    for (int c = 0; c < num_cards(); ++c) {
      if (!mw::card_in_game(s, static_cast<CardIdx>(c))) mark_card(c);
    }
    for (CardIdx c : s.deck) mark_card(c);
    for (CardIdx c : s.discard) mark_card(c);
    for (CardIdx c : s.discard_next) mark_card(c);
    for (CardIdx c : s.display) mark_card(c);
    for (int i = 0; i < s.n_base_projects; ++i) mark_card(s.base_projects[i]);
    for (CardIdx c : s.base_project_deck) mark_card(c);
    for (int i = 0; i < s.n_projects; ++i) mark_card(s.projects[i]);
    for (const Player& pl : s.players) {
      for (int c = 0; c < num_cards(); ++c) {
        if (pl.hand[c] || pl.known_tucked[c]) mark_card(c);
      }
      for (int i = 0; i < pl.n_zoo_cards; ++i) mark_card(pl.zoo_cards[i]);
      for (int i = 0; i < pl.n_tucked; ++i) mark_card(pl.tucked[i]);
      for (int i = 0; i < pl.n_stored; ++i) mark_card(pl.stored[i]);
      for (int i = 0; i < pl.n_rescued; ++i) mark_card(pl.rescued[i]);
    }
    auto mark_frame_cards = [&](const Frame& f) {
      for (const Field& fl : frame_fields(f.kind)) {
        if (fl.type == 'C' || fl.type == 'O') {
          mark_card(f.d[fl.off]);
        } else if (fl.type == 'L') {
          for (int j = 0; j < f.d[fl.off]; ++j) mark_card(f.d[fl.off2 + j]);
        }
      }
    };
    for (int i = 0; i < s.stack_n; ++i) mark_frame_cards(s.stack[i]);
    for (int d = 0; d < s.turn_depth; ++d) {
      for (int i = 0; i < s.turns[d].n_after; ++i) mark_frame_cards(s.turns[d].after[i]);
    }
    std::vector<CardIdx> unplaced_regular;
    for (int c = 0; c < num_cards(); ++c) {
      const CardIdx ci = static_cast<CardIdx>(c);
      if (!used[static_cast<std::size_t>(c)] && card(ci).type != CardType::kEndgame) {
        unplaced_regular.push_back(ci);
      }
    }
    std::size_t next_unplaced = 0;
    for (std::size_t i = 0; i < s.discard.size(); ++i) {
      if (s.discard[i] == kNoCard) {
        if (next_unplaced >= unplaced_regular.size()) {
          throw std::runtime_error("arknova json: no unplaced regular card for null discard slot");
        }
        s.discard[i] = unplaced_regular[next_unplaced++];
        s.discard_vis[i] = kDiscardVisNone;
      }
    }
    if (unknown_discard > 0) {
      std::size_t hidden_opp_needed = 0;
      for (const Player& pl : s.players) {
        int known_hand = 0;
        for (int c = 0; c < num_cards(); ++c) {
          if (pl.hand[c]) ++known_hand;
        }
        int known_tucked_total = 0;
        for (int i = 0; i < pl.n_tucked; ++i) {
          if (pl.tucked[i] >= 0) ++known_tucked_total;
        }
        for (int c = 0; c < num_cards(); ++c) {
          if (!pl.known_tucked[c]) continue;
          bool in_tucked = false;
          for (int i = 0; i < pl.n_tucked; ++i) {
            if (pl.tucked[i] == c) {
              in_tucked = true;
              break;
            }
          }
          if (!in_tucked) ++known_tucked_total;
        }
        int known_stored = 0;
        for (int i = 0; i < pl.n_stored; ++i) {
          if (pl.stored[i] >= 0) ++known_stored;
        }
        hidden_opp_needed += static_cast<std::size_t>(std::max(0, static_cast<int>(pl.hand_size) - known_hand));
        hidden_opp_needed += static_cast<std::size_t>(std::max(0, static_cast<int>(pl.n_tucked) - known_tucked_total));
        hidden_opp_needed += static_cast<std::size_t>(std::max(0, static_cast<int>(pl.n_stored) - known_stored));
      }
      const std::size_t avail_unplaced = unplaced_regular.size() - next_unplaced;
      const std::size_t free_unplaced = avail_unplaced > hidden_opp_needed ? avail_unplaced - hidden_opp_needed : 0;
      if (free_unplaced >= static_cast<std::size_t>(unknown_discard)) {
        for (int k = 0; k < unknown_discard; ++k) {
          s.discard.push_back(unplaced_regular[next_unplaced++]);
          s.discard_vis.push_back(kDiscardVisNone);
        }
      } else {
        if (static_cast<std::size_t>(unknown_discard) > s.deck.size()) {
          throw std::runtime_error("arknova json: unknown_discard exceeds deck");
        }
        for (int k = 0; k < unknown_discard; ++k) {
          s.discard.push_back(s.deck.back());
          s.deck.pop_back();
          s.discard_vis.push_back(kDiscardVisNone);
        }
      }
    }
  }

  if (const J* tm = v.find("tracker_memory"); tm && !tm->is_null()) {
    if (tm->t != J::kObj) throw std::runtime_error("arknova json: tracker_memory must be an object");
    auto mem = std::make_shared<ArknovaPublicMemory>();
    if (const J* pm = tm->find("public_memory")) {
      const auto& lst = pm->list();
      constexpr std::size_t kPerPlayer = 1 + 3 + 5 + kNumIcons + 1 + 6;
      auto read_player_pm = [&](int p, const std::vector<J>& vals, std::size_t& at) {
        mem->active_discards[p] = static_cast<int>(vals[at++].i());
        for (int i = 0; i < 3; ++i) mem->discard_type[p][i] = static_cast<int>(vals[at++].i());
        for (int i = 0; i < 5; ++i) mem->discard_animal_size[p][i] = static_cast<int>(vals[at++].i());
        for (int i = 0; i < kNumIcons; ++i) mem->discard_icons[p][i] = static_cast<int>(vals[at++].i());
        mem->discard_cost_sum[p] = static_cast<int>(vals[at++].i());
        mem->fresh_blind_draws[p] = static_cast<int>(vals[at++].i());
        mem->total_blind_draws[p] = static_cast<int>(vals[at++].i());
        mem->display_takes[p] = static_cast<int>(vals[at++].i());
        mem->animal_turns[p] = static_cast<int>(vals[at++].i());
        mem->sponsor_turns[p] = static_cast<int>(vals[at++].i());
        mem->assoc_turns[p] = static_cast<int>(vals[at++].i());
      };
      if (lst.size() == kPlayers * kPerPlayer) {
        std::size_t at = 0;
        for (int p = 0; p < kPlayers; ++p) read_player_pm(p, lst, at);
      } else if (lst.size() == kPlayers && lst[0].t == J::kArr) {
        for (int p = 0; p < kPlayers; ++p) {
          const auto& sub = lst[static_cast<std::size_t>(p)].list();
          if (sub.size() != kPerPlayer) throw std::runtime_error("arknova json: tracker_memory.public_memory row size");
          std::size_t at = 0;
          read_player_pm(p, sub, at);
        }
      } else {
        throw std::runtime_error("arknova json: tracker_memory.public_memory size");
      }
    }
    if (const J* dd = tm->find("dark_discards")) {
      const auto& lst = dd->list();
      if (lst.size() != kPlayers) throw std::runtime_error("arknova json: tracker_memory.dark_discards size");
      for (int p = 0; p < kPlayers; ++p) mem->dark_discards[p] = static_cast<int>(lst[p].i());
    }
    if (const J* lhb = tm->find("last_dark_hand_before")) {
      const auto& lst = lhb->list();
      if (lst.size() != kPlayers) throw std::runtime_error("arknova json: tracker_memory.last_dark_hand_before size");
      for (int p = 0; p < kPlayers; ++p) mem->last_dark_hand_before[p] = static_cast<int>(lst[p].i());
    }
    if (const J* tc = tm->find("take_clock")) {
      mem->take_clock = static_cast<int>(tc->i());
    }
    auto read_card_matrix = [&](const char* key, std::array<std::array<int, kCardSlots>, kPlayers>& dst) {
      const J* node = tm->find(key);
      if (!node) return;
      const auto& lst = node->list();
      if (lst.size() == static_cast<std::size_t>(kPlayers) * kCardSlots) {
        for (int p = 0; p < kPlayers; ++p) {
          for (int c = 0; c < kCardSlots; ++c) {
            dst[p][c] = static_cast<int>(lst[static_cast<std::size_t>(p * kCardSlots + c)].i());
          }
        }
      } else if (lst.size() == kPlayers && lst[0].t == J::kArr) {
        for (int p = 0; p < kPlayers; ++p) {
          const auto& sub = lst[static_cast<std::size_t>(p)].list();
          if (sub.size() != kCardSlots) throw std::runtime_error(std::string("arknova json: tracker_memory.") + key + " row size");
          for (int c = 0; c < kCardSlots; ++c) dst[p][c] = static_cast<int>(sub[c].i());
        }
      } else {
        throw std::runtime_error(std::string("arknova json: tracker_memory.") + key + " size");
      }
    };
    read_card_matrix("public_take_dark_epoch", mem->public_take_dark_epoch);
    read_card_matrix("public_take_seq", mem->public_take_seq);
    store_parsed_tracker_memory(&s, state_tracker_fingerprint(s), std::move(mem));
  } else {
    store_parsed_tracker_memory(&s, 0, nullptr);
  }
}

namespace {
struct TrackerMemEntry {
  std::uint64_t fp = 0;
  std::shared_ptr<const ArknovaPublicMemory> mem;
  std::uint64_t seq = 0;
};
std::mutex& tracker_mem_mutex() {
  static std::mutex m;
  return m;
}
std::unordered_map<const State*, TrackerMemEntry>& tracker_mem_map() {
  static std::unordered_map<const State*, TrackerMemEntry> mp;
  return mp;
}
std::deque<std::pair<const State*, std::uint64_t>>& tracker_mem_fifo() {
  static std::deque<std::pair<const State*, std::uint64_t>> q;
  return q;
}
std::uint64_t& tracker_mem_seq() {
  static std::uint64_t seq = 0;
  return seq;
}
}  // namespace

std::uint64_t state_tracker_fingerprint(const State& s) {
  std::uint64_t h = 0x9e3779b97f4a7c15ULL;
  auto mix = [&](std::uint64_t x) {
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  };
  mix(static_cast<std::uint64_t>(s.map));
  mix(static_cast<std::uint64_t>(s.current));
  mix(static_cast<std::uint64_t>(s.break_pos));
  mix(static_cast<std::uint64_t>(s.deck.size()));
  mix(static_cast<std::uint64_t>(s.discard.size()));
  mix(static_cast<std::uint64_t>(s.final_deck.size()));
  for (int p = 0; p < kPlayers; ++p) {
    mix(static_cast<std::uint64_t>(s.players[p].money));
    mix(static_cast<std::uint64_t>(s.players[p].hand_size));
    mix(static_cast<std::uint64_t>(s.players[p].n_zoo_cards));
  }
  for (std::size_t i = 0; i < s.deck.size() && i < 8; ++i) mix(static_cast<std::uint64_t>(s.deck[i]));
  for (int i = 0; i < kDisplaySize; ++i) mix(static_cast<std::uint64_t>(s.display[i]));
  for (CardIdx c : s.final_deck) mix(static_cast<std::uint64_t>(c));
  return h;
}

void store_parsed_tracker_memory(const State* core_ptr, std::uint64_t fp,
                                 std::shared_ptr<const ArknovaPublicMemory> mem) {
  std::lock_guard<std::mutex> lk(tracker_mem_mutex());
  auto& mp = tracker_mem_map();
  auto& q = tracker_mem_fifo();
  if (!mem) {
    mp.erase(core_ptr);
  } else {
    const std::uint64_t seq = ++tracker_mem_seq();
    mp[core_ptr] = TrackerMemEntry{fp, std::move(mem), seq};
    q.emplace_back(core_ptr, seq);
    while ((mp.size() > 256 || q.size() > 1024) && !q.empty()) {
      auto [old_ptr, old_seq] = q.front();
      q.pop_front();
      auto it = mp.find(old_ptr);
      if (it != mp.end() && it->second.seq == old_seq) mp.erase(it);
    }
  }
}

std::shared_ptr<const ArknovaPublicMemory> lookup_parsed_tracker_memory(const State* core_ptr, std::uint64_t fp) {
  std::lock_guard<std::mutex> lk(tracker_mem_mutex());
  const auto& mp = tracker_mem_map();
  auto it = mp.find(core_ptr);
  if (it == mp.end() || it->second.fp != fp) return nullptr;
  return it->second.mem;
}

// ---- option keys ---------------------------------------------------------------------------

std::string option_to_json(const State& s, const Option& o) {
  Writer w;
  w.begin('[');
  w_str(w, head_name(o.head));
  FrameKind top = s.stack_n ? s.top().kind : FrameKind::turn;
  auto card_args = [&](int n) {
    for (int i = 0; i < n; ++i) w_card(w, o.a[i]);
  };
  switch (o.head) {
    case Head::act:
      w_str(w, kActionNames[o.a[0]]);
      w_num(w, o.a[1]);
      break;
    case Head::repeat:
      if (o.n) {
        w_str(w, kActionNames[o.a[0]]);
        w_num(w, o.a[1]);
      }
      break;
    case Head::xtoken: case Head::upgrade: case Head::clever: case Head::multiplier:
      w_str(w, kActionNames[o.a[0]]);
      break;
    case Head::keep: case Head::discard_final: case Head::discard: case Head::pick: case Head::sell: case Head::tuck:
    case Head::move: case Head::hand_boost: case Head::store:
      card_args(o.n);
      break;
    case Head::discard_hand:  // Rescue Station's Digging: then whether the animal is rescued
      w_card(w, o.a[0]);
      if (o.n == 2) w_bool(w, o.a[1] == 1);
      break;
    case Head::discard_display:
      w_num(w, o.a[0]);
      if (o.n == 2) w_bool(w, o.a[1] == 1);
      break;
    case Head::tile: w_str(w, kBonusTileNames[o.a[0]]); break;
    case Head::bonus:  // the space, then its bonus
      w_num(w, o.a[0]);
      w_str(w, kPlacementBonusNames[s.players[s.top().player].zoo.cell(o.a[0]).bonus]);
      break;
    case Head::display: case Head::snap: case Head::take_small: case Head::target: case Head::boost:
    case Head::unstore: case Head::mark: case Head::shark: case Head::cut_down:
      w_num(w, o.a[0]);
      break;
    case Head::shift: w_str(w, kTaskNames[o.a[0]]); break;
    case Head::continent:
      w_str(w, kContinentNames[o.a[0]]);
      w_str(w, kGeoBonusNames[o.a[1]]);
      break;
    case Head::take:
      if (top == FrameKind::ab_snap) {
        w_num(w, o.a[0]);
      } else {
        w_card(w, o.a[0]);
      }
      break;
    case Head::partner_zoo: w_str(w, kContinentNames[o.a[0]]); break;
    case Head::university: w_str(w, kUniversityNames[o.a[0]]); break;
    case Head::kind: w_str(w, o.a[0] == kWazaSmall ? "small" : "large"); break;
    case Head::place: case Head::build: case Head::engineer: case Head::build_extra:
      if (o.n >= 2) {
        w_str(w, kBuildingKindNames[o.a[0]]);
        w_num(w, o.a[1]);
      }
      w_cells(w, o.cells);
      break;
    case Head::play:
      w_card(w, o.a[0]);
      if (o.n >= 2) w_num(w, o.a[1]);
      break;
    case Head::play_split:
      w_card(w, o.a[0]);
      for (int i = 1; i < o.n; ++i) w_num(w, o.a[i]);
      break;
    case Head::play_display_split:
      for (int i = 0; i < o.n; ++i) w_num(w, o.a[i]);
      break;
    case Head::draft:
      w_num(w, o.a[0]);
      if (o.n >= 2) w_num(w, o.a[1]);
      break;
    case Head::gray_tile: case Head::recon_remove:
      w_num(w, o.a[0]);
      break;
    case Head::reef: case Head::expedition:
    case Head::sponsor_disc_m: case Head::sponsor_disc_lvl:
      w_card(w, o.a[0]);
      break;
    case Head::symbiosis:
      w_card(w, o.a[0]);
      w_num(w, o.a[1]);
      break;
    case Head::enlarge:
      w_num(w, o.a[0]);
      w_cells(w, o.cells);
      break;
    case Head::sponsor_disc_snap:
      w_card(w, o.a[0]);
      w_num(w, o.a[1]);
      break;
    case Head::sponsor_break_play:
      w_card(w, o.a[0]);
      w_card(w, o.a[1]);
      break;
    case Head::harbor: w_card(w, o.a[0]); break;
    case Head::play_display:
      w_num(w, o.a[0]);
      if (o.n >= 2) w_num(w, o.a[1]);
      break;
    case Head::support: case Head::release: case Head::play_project: case Head::play_release:
    case Head::play_project_display: case Head::play_release_display:
      if (o.head == Head::play_project_display || o.head == Head::play_release_display) {
        w_num(w, o.a[0]);
      } else {
        w_card(w, o.a[0]);
      }
      w_num(w, o.a[1]);
      w_num(w, o.a[2]);
      if (o.a[3] == kExtraRelease) w_card(w, o.a[4]);
      if (o.a[3] == kExtraToken) w_str(w, "token:" + card_id_string(o.a[4]));
      break;
    default:
      break;
  }
  w.end(']');
  return w.out;
}

// ---- activity feed -------------------------------------------------------------------------

thread_local Feed* g_feed = nullptr;

std::string json_string(const std::string& s) {
  Writer w;
  w.str(s);
  return w.out;
}

namespace {

void feed_entry(const std::string& head, int p, const std::string& middle) {
  g_feed->ledger.push_back("[\"" + head + "\"," + std::to_string(p) + "," + middle + "," +
                           (g_feed->causes.empty() ? "null" : g_feed->causes.back()) + "]");
}

}  // namespace

void feed_gain(int p, EffectKind kind, int amount) {
  feed_entry("gain", p, json_string(kEffectKindNames[static_cast<int>(kind)]) + "," + std::to_string(amount));
}

void feed_note(int p, const char* what, int detail) {
  feed_entry("note", p, json_string(what) + "," + (detail == kNull ? "null" : std::to_string(detail)));
}

std::string feed_json(const Feed& f) {
  std::string out = "{\"ledger\":[";
  for (std::size_t i = 0; i < f.ledger.size(); ++i) out += (i ? "," : "") + f.ledger[i];
  out += "],\"log\":[";
  for (std::size_t i = 0; i < f.log.size(); ++i) out += (i ? "," : "") + json_string(f.log[i]);
  return out + "]}";
}

// ---- the board's rule questions -------------------------------------------------------------

namespace {

// Cells next to any of `cells`, `cells` themselves included when they touch each other.
CellMask touching(CellMask cells) {
  CellMask out = 0;
  for (int c = 0; c < kMapCells; ++c) {
    if (!(cells >> c & 1)) continue;
    for (int n : map_cell(c).nbr) {
      if (n >= 0) out |= CellMask{1} << n;
    }
  }
  return out;
}

bool feeds_kiosk(BuildingKind k, bool occupied) {
  return k == BuildingKind::kPavilion || k == BuildingKind::kUnique || is_special(k) ||
         (k == BuildingKind::kEnclosure && occupied);
}

// What placing a `kind` building on `cells` would bring player p, without playing it (there can be
// hundreds of placements): [{"k": what, "n": how much}], as ark-nova-ai's board names them.
std::string place_preview(const State& s, int p, BuildingKind kind, CellMask cells) {
  const Player& pl = s.players[p];
  const Zoo& zoo = pl.zoo;
  const MapDef& md = zoo.def();
  const CellMask covered = zoo.covered();
  Writer w;
  w.begin('[');
  auto item = [&](const std::string& k, int n) {
    w.begin('{');
    w.key("k");
    w.str(k);
    w.key("n");
    w.num(n);
    w.end('}');
  };
  const bool twice = pl.in_zoo(card_by_id(221));  // Archaeologist: border bonus spaces pay twice
  for (int c = 0; c < kMapCells; ++c) {
    if ((cells >> c & 1) && md.cells[c].bonus != kPBNone) {
      item(std::string("bonus:") + kPlacementBonusNames[md.cells[c].bonus], twice && map_cell(c).border ? 2 : 1);
    }
  }
  if (kind == BuildingKind::kPavilion) item("appeal", 1);
  if (!pl.full_cover_scored && (md.buildable & ~(covered | cells)) == 0) item("full_cover", kFullCoverAppeal);
  std::vector<int> near;
  const CellMask around = touching(cells);
  for (int c = 0; c < kMapCells; ++c) {
    const int b = zoo.cell_owner[c];
    if ((around >> c & 1) && b != kNoBuilding && std::find(near.begin(), near.end(), b) == near.end()) near.push_back(b);
  }
  int income = 0;
  for (int b : near) {
    const Building& o = zoo.buildings[b];
    if (kind == BuildingKind::kKiosk) {
      income += feeds_kiosk(o.kind, o.occupied);
    } else if (feeds_kiosk(kind, false)) {
      income += o.kind == BuildingKind::kKiosk;
    }
  }
  if (income) item("kiosk_income", income);
  for (auto [id, terrain, name] : {std::tuple{241, Terrain::kWater, "next_to_water"}, {242, Terrain::kRock, "next_to_rock"}}) {
    if (!pl.in_zoo(card_by_id(id))) continue;
    int n = 0;
    for (int c = 0; c < kMapCells; ++c) {
      if (!(cells >> c & 1)) continue;
      bool next = false;
      for (int m : map_cell(c).nbr) next |= m >= 0 && md.cells[m].terrain == terrain;
      n += next;
    }
    if (n) item(name, n);
  }
  const CellMask site = md.rule_cells;
  const bool touches = (around & site) != 0;
  const bool covers_new = (cells & site) && !(covered & site);
  switch (md.rule) {
    case MapRule::kObservationTower:
      if (kind == BuildingKind::kEnclosure && touches) item("tower", 2);
      break;
    case MapRule::kOutdoorArea:
      if (kind == BuildingKind::kEnclosure && touches) item("outdoor", 2);
      break;
    case MapRule::kHarbor:
      if (covers_new) item("harbour", kHarborMoney);
      break;
    case MapRule::kParkRestaurant: {
      int n = 0;
      for (int r = 0; r < kMapCells; ++r) {
        if (!(site >> r & 1)) continue;
        for (int c : map_cell(r).nbr) n += c >= 0 && (cells >> c & 1);
      }
      if (n) item("restaurant_income", n);
      break;
    }
    case MapRule::kResearchInstitute:
      if (covers_new) item("institute", 1);
      break;
    case MapRule::kIceCream: {
      const int kiosks = zoo.count(BuildingKind::kKiosk) + (kind == BuildingKind::kKiosk);
      const bool done_before = (site & ~covered) == 0;
      if (site && !done_before && (site & ~(covered | cells)) == 0) {
        item("ice_cream_income", kiosks);
      } else if (site && done_before && kind == BuildingKind::kKiosk) {
        item("ice_cream_income", 1);
      }
      break;
    }
    case MapRule::kHollywood: {
      const int n = popcount(cells & site);
      if (n) {
        item("hollywood", n);
        if ((site & ~(covered | cells)) == 0) item("hollywood_all", 1);
      }
      break;
    }
    default:
      break;
  }
  w.end(']');
  return w.out;
}

}  // namespace

std::string rules_answer(const std::string& state_json, const std::string& question_json) {
  State s;
  state_from_json(s, state_json);
  const J q = Parser(question_json).parse();
  const std::string& what = q.at("q").str();
  if (what == "winners") {
    std::string out = "[";
    for (int w : winners(s)) out += (out.size() > 1 ? "," : "") + std::to_string(w);
    return out + "]";
  }
  const int p = static_cast<int>(q.at("p").i());
  if (p < 0 || p >= kPlayers) throw std::runtime_error("rules_answer: no player " + std::to_string(p));
  const Player& pl = s.players[p];
  auto yes = [](bool b) { return std::string(b ? "true" : "false"); };
  if (what == "animals_count") return std::to_string(animal_count(s, p, static_cast<int>(q.at("strength").i())));
  if (what == "workers_needed") {
    const int need = workers_needed(pl, name_index(q.at("task").str(), kTaskNames, kNumTasks, "task"));
    return need < 0 ? "null" : std::to_string(need);
  }
  if (what == "place_preview") {
    return place_preview(s, p, static_cast<BuildingKind>(kind_index(q.at("kind").str())), parse_cells(q.at("cells")));
  }
  const CardIdx c = parse_card(q.at("card"));
  if (what == "requirements_ok") return yes(sr::requirements_ok(s, p, c));
  if (what == "animal_allowed") return yes(sr::animal_allowed(pl, c));
  if (what == "can_house") return yes(!housings(pl, c).empty());
  if (what == "animal_cost") return std::to_string(animal_cost(pl, c));
  if (what == "sponsor_level") return std::to_string(sr::sponsor_level(s, p, c));
  if (what == "can_play_sponsor") return yes(can_play_sponsor(s, p, c));
  throw std::runtime_error("rules_answer: unknown question " + what);
}

// ---- option texts (ark-nova-ai's Option labels) -----------------------------------------------

namespace {

std::string name_of(CardIdx c) { return card(c).name; }

std::string num(int v) { return std::to_string(v); }

// Python's repr of cells_key: a sorted tuple of (q, r) tuples.
std::string cells_repr(CellMask cells) {
  std::string out = "(";
  int n = 0;
  for (int c = 0; c < kMapCells; ++c) {
    if (!(cells >> c & 1)) continue;
    if (n++) out += ", ";
    out += "(" + num(map_cell(c).q) + ", " + num(map_cell(c).r) + ")";
  }
  return out + (n == 1 ? ",)" : ")");
}

std::string act_label(const State& s, int owner, int action, int x) {
  const int penalty = has_token(s, owner, action, TokenKind::kConstriction) ? kConstrictionPenalty : 0;
  const int strength = s.players[owner].strength(action) - penalty + x;
  return std::string(kActionNames[action]) + " at strength " + num(strength) + (x ? " (+" + num(x) + " X)" : "");
}

std::string support_extra(const Option& o) {
  if (o.a[3] == kExtraToken) return ", using a token from " + name_of(o.a[4]);
  if (o.a[3] == kExtraRelease) return ", release " + name_of(o.a[4]);
  return "";
}

std::string done_label(FrameKind top) {
  switch (top) {
    case FrameKind::act_animals: case FrameKind::act_sponsors: case FrameKind::act_association: return "Finish";
    case FrameKind::act_build: return "Done building";
    case FrameKind::move_animals: return "Finish moving animals";
    case FrameKind::ab_sun: case FrameKind::ab_dig: case FrameKind::ab_pouch: case FrameKind::ab_shark:
    case FrameKind::ab_glide: case FrameKind::ab_recon_remove: return "Done";
    default: engine_error(std::string("no 'done' text for frame ") + frame_kind_name(top));
  }
}

}  // namespace

std::string option_label(const State& s, const Option& o) {
  if (!s.stack_n) engine_error("option_label: no pending decision");
  const Frame& f = s.top();
  const int p = f.player;
  const FrameKind top = f.kind;
  switch (o.head) {
    case Head::keep: {
      if (top == FrameKind::ab_resist) return "Keep final scoring card " + card_id_string(o.a[0]);
      std::string out = "Keep ";
      for (int i = 0; i < o.n; ++i) out += (i ? ", " : "") + card_id_string(o.a[i]);
      return out;
    }
    case Head::act:
      return act_label(s, top == FrameKind::extra_action ? f.d[fd::extra_owner] : p, o.a[0], o.a[1]);
    case Head::xtoken: return std::string("Take an X-token with ") + kActionNames[o.a[0]];
    case Head::repeat:
      if (o.n) {
        return std::string("Use the x2 token: ") + kActionNames[o.a[0]] + " again at strength " +
               num(s.turn().base_strength + hand_boost_strength(s.players[p]) + o.a[1]) +
               (o.a[1] ? " (" + num(o.a[1]) + " X-token)" : "");
      }
      return std::string("Use the x2 token: ") + kActionNames[s.turn().action] + " again";
    case Head::skip: return "Skip";
    case Head::done: return done_label(top);
    case Head::upgrade: return std::string("Upgrade ") + kActionNames[o.a[0]];
    case Head::worker: return "Hire an association worker";
    case Head::money:
      if (top == FrameKind::ab_pilfer) return "Give up to 5 money";
      return "Take " + num(kConservationTileMoney) + " money";
    case Head::card: return "Give a random hand card";
    case Head::tile: return std::string("Take bonus tile ") + kBonusTileNames[o.a[0]];
    case Head::deck: return "Draw from the deck";
    case Head::display: return "Take folder " + num(o.a[0] + 1);
    case Head::snap: return "Snap folder " + num(o.a[0] + 1);
    case Head::clever: return std::string("Move ") + kActionNames[o.a[0]] + " to slot 1";
    case Head::multiplier: return std::string("Put the x2 token on ") + kActionNames[o.a[0]];
    case Head::partner_zoo: return std::string("Partner zoo: ") + kContinentNames[o.a[0]];
    case Head::university: return std::string("University: ") + kUniversityNames[o.a[0]];
    case Head::discard_final: return "Discard final scoring card " + card_id_string(o.a[0]);
    case Head::discard: return "Discard " + card_id_string(o.a[0]);
    case Head::place:
      if (o.n >= 2) return std::string("Build ") + kBuildingKindNames[o.a[0]] + " at " + cells_repr(o.cells);
      return "Place the building at " + cells_repr(o.cells);
    case Head::build:
      return std::string("Build ") + kBuildingKindNames[o.a[0]] + " " + num(o.a[1]) + " at " + cells_repr(o.cells) +
             " for " + num(kBuildCostPerSpace * o.a[1]);
    case Head::engineer:
      return std::string("Engineer: build another ") + kBuildingKindNames[o.a[0]] + " " + num(o.a[1]) + " at " +
             cells_repr(o.cells) + " for " + num(kBuildCostPerSpace * o.a[1]);
    case Head::play:
      if (top == FrameKind::act_animals) {
        return "Play " + name_of(o.a[0]) + " into building " + num(o.a[1]) + " for " +
               num(animal_cost(s.players[p], o.a[0]));
      }
      if (top == FrameKind::paid_sponsor) {
        return "Play " + name_of(o.a[0]) + " for " + num(sr::sponsor_level(s, p, o.a[0])) + " money";
      }
      return "Play " + name_of(o.a[0]);
    case Head::play_display: {
      const CardIdx c = s.display[o.a[0]];
      if (top == FrameKind::act_animals) {
        return "Play " + name_of(c) + " into building " + num(o.a[1]) + " for " +
               num(animal_cost(s.players[p], c) + o.a[0] + 1);
      }
      return "Play " + name_of(c);
    }
    case Head::take_small: return "Take " + name_of(s.display[o.a[0]]) + " from folder " + num(o.a[0] + 1);
    case Head::reputation: return "Reputation +" + num(kTaskReputationGain);
    case Head::donate: return "Donate " + num(next_donation_cost(s)) + " money for 1 conservation";
    case Head::support: case Head::release:
      return "Support " + name_of(o.a[0]) + " (slot " + num(o.a[1]) + ", token " + num(o.a[2]) + support_extra(o) + ")";
    case Head::play_project: case Head::play_release:
      return "Play " + name_of(o.a[0]) + " and support it (slot " + num(o.a[1]) + ", token " + num(o.a[2]) +
             support_extra(o) + ")";
    case Head::play_project_display: case Head::play_release_display:
      return "Play " + name_of(s.display[o.a[0]]) + " from folder " + num(o.a[0] + 1) + " and support it (slot " +
             num(o.a[1]) + ", token " + num(o.a[2]) + support_extra(o) + ")";
    case Head::break_: return "Break " + num(f.d[sponsors_strength]) + " and take money";
    case Head::pick: return "Keep " + name_of(o.a[0]);
    case Head::take:
      if (top == FrameKind::ab_snap) return "Take display folder " + num(o.a[0] + 1);
      if (top == FrameKind::ab_project) return "Take base project " + name_of(o.a[0]);
      return "Take " + name_of(o.a[0]);
    case Head::target: return "Target player " + num(o.a[0]);
    case Head::move: {
      const BuildingKind k = s.players[p].zoo.buildings[f.d[move_animals_building]].kind;
      return "Move " + name_of(o.a[0]) + " into the new " + kBuildingKindNames[static_cast<int>(k)];
    }
    case Head::boost:
      return std::string("Place ") + kActionNames[f.d[fd::boost_action]] + " on slot " + num(o.a[0]);
    case Head::yes: return "Remove a token and play a sponsor card for its level";
    case Head::no: return "Do not use Okapi Stable";
    case Head::replenish: return "Replenish the display";
    case Head::kind: return o.a[0] == kWazaSmall ? "Small animals (size 2 or less)" : "Large animals (size 4 or more)";
    case Head::discard_display:
      if (o.n == 2 && o.a[1] == 1) return "Rescue " + name_of(s.display[o.a[0]]) + " from folder " + num(o.a[0] + 1);
      return "Discard display folder " + num(o.a[0] + 1);
    case Head::discard_hand:
      if (o.n == 2 && o.a[1] == 1) return "Rescue " + name_of(o.a[0]) + " from the hand and draw";
      return "Discard " + name_of(o.a[0]) + " and draw";
    case Head::hand_boost: return "Discard " + name_of(o.a[0]) + " for +1 strength on the next action";
    case Head::store: return "Store " + name_of(o.a[0]);
    case Head::unstore: return "Take back stored card " + num(o.a[0] + 1);
    case Head::mark: return "Mark " + name_of(s.display[o.a[0]]) + " in folder " + num(o.a[0] + 1);
    case Head::shark: return "Shark attack: discard " + name_of(s.display[o.a[0]]) + " from folder " + num(o.a[0] + 1);
    case Head::cut_down: return "Cut down enclosure " + num(o.a[0]);
    case Head::shift: return std::string("Extra shift: take back the worker from ") + kTaskNames[o.a[0]];
    case Head::continent:
      return std::string("Remove the ") + kContinentNames[o.a[0]] + " marker for " + kGeoBonusNames[o.a[1]];
    case Head::sell: return "sell " + name_of(o.a[0]);
    case Head::tuck: return "tuck " + name_of(o.a[0]);
    case Head::harbor: return "Harbour: discard " + name_of(o.a[0]) + " for " + num(kHarborMoney) + " money";
    case Head::bonus:
      return std::string("Archaeologist: take the ") + kPlacementBonusNames[s.players[p].zoo.cell(o.a[0]).bonus] +
             " placement bonus (space " + num(o.a[0]) + ")";
    // Marine Worlds labels
    case Head::draft:
      return o.n >= 2 ? "Keep action cards " + num(o.a[0]) + " and " + num(o.a[1])
                      : "Draft action card " + num(o.a[0]);
    case Head::gray_tile: return "Use gray bonus tile #" + num(o.a[0]);
    case Head::trade_x: return "Trade 1 X-token for 5 money";
    case Head::trade_m: return "Trade 5 money for 1 X-token";
    case Head::trade_rep_x: return "Pay 1 X-token for +1 reputation";
    case Head::trade_rep_m: return "Pay 5 money for +1 reputation";
    case Head::glide_rep: return "Glide: +1 reputation";
    case Head::glide_appeal: return "Glide: +2 appeal";
    case Head::glide_kiosk: return "Glide: free kiosk";
    case Head::symbiosis: return "Symbiosis: copy " + name_of(o.a[0]);
    case Head::reef: return "Reef Dweller: resolve " + name_of(o.a[0]);
    case Head::expedition: return "Expedition: discard " + name_of(o.a[0]) + " for +1 conservation";
    case Head::scuba: return "Expedition: Scuba Dive 3";
    case Head::enlarge: return "Expand enclosure " + num(o.a[0]) + " to " + cells_repr(o.cells);
    case Head::recon_remove: return "Reconstruction: lift building " + num(o.a[0]);
    case Head::pay_appeal: return "Pay 2 money for +1 appeal";
    case Head::hire_worker: return "Association 2: hire a worker";
    case Head::assoc_det: return "Association 4: Determination";
    case Head::assoc_draw: return "Association 4 II: draw 1 card instead of donating";
    case Head::build_extra:
      return std::string("Extra ") + kBuildingKindNames[o.a[0]] + " at " + cells_repr(o.cells);
    case Head::sponsor_disc_m: return "Discard " + name_of(o.a[0]) + " for +4 money";
    case Head::sponsor_disc_lvl: return "Discard " + name_of(o.a[0]) + " for -2 sponsor level";
    case Head::sponsor_disc_snap: return "Discard " + name_of(o.a[0]) + " to snap folder " + num(o.a[1] + 1);
    case Head::sponsor_break_play: return "Discard " + name_of(o.a[0]) + " to play " + name_of(o.a[1]);
    case Head::play_split: return "Play " + name_of(o.a[0]) + " split across aquariums";
    case Head::play_display_split: return "Play " + name_of(s.display[o.a[0]]) + " split across aquariums";
    default: engine_error(std::string("no text for option head ") + head_name(o.head));
  }
}

}  // namespace board_ai::arknova
