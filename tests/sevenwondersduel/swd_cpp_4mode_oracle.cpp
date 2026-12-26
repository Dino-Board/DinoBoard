#include <algorithm>
#include <array>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/swd_core.h"
#include "core/swd_core_rules.h"
#include "swd_actions.h"
#include "swd_rules.h"
#include "swd_state.h"

namespace swd = board_ai::sevenwondersduel;
namespace core = board_ai::sevenwondersduel::core;

namespace {

std::vector<std::string> Split(const std::string& s, char sep) {
  std::vector<std::string> out;
  if (s.empty()) return out;
  std::size_t start = 0;
  while (true) {
    std::size_t pos = s.find(sep, start);
    if (pos == std::string::npos) {
      out.push_back(s.substr(start));
      break;
    }
    out.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

std::vector<core::MaterialIndex> ParseIndices(const std::string& csv) {
  std::vector<core::MaterialIndex> res;
  if (csv.empty()) return res;
  for (const auto& tok : Split(csv, ',')) {
    if (!tok.empty()) {
      res.push_back(static_cast<core::MaterialIndex>(std::stoi(tok)));
    }
  }
  return res;
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

swd::SwdMixMode MixModeForMask(std::uint8_t mask) {
  switch (mask) {
    case core::kExpNone: return swd::SwdMixMode::kFixedBase;
    case core::kExpPantheon: return swd::SwdMixMode::kFixedPantheon;
    case core::kExpAgora: return swd::SwdMixMode::kFixedAgora;
    default: return swd::SwdMixMode::kFixedPA;
  }
}

void ConsumeChanceEvents(core::DuelState& state, int num_events, int& cursor) {
  for (int i = 0; i < num_events; ++i) {
    std::string line;
    if (!std::getline(std::cin, line)) {
      throw std::runtime_error("Unexpected EOF reading chance event");
    }
    auto parts = Split(line, '\t');
    if (parts.size() < 4) {
      throw std::runtime_error("Malformed chance event line");
    }
    int scope_id = std::stoi(parts[0]);
    std::uint32_t inv_idx = static_cast<std::uint32_t>(std::stoul(parts[1]));
    auto cands = ParseIndices(parts[2]);
    auto outcome = ParseIndices(parts[3]);
    std::vector<core::MaterialIndex> sorted_out = outcome;
    std::sort(sorted_out.begin(), sorted_out.end());
    if (sorted_out != cands) {
      throw std::runtime_error("Chance outcome is not a permutation of candidates");
    }
    if (cands.size() <= 1) {
      const auto cnt = state.Data().chance_invocation_counters.at(scope_id);
      if (cnt < inv_idx + 1) {
        throw std::runtime_error("Deterministic chance invocation counter mismatch");
      }
      ++cursor;
      continue;
    }
    if (!state.Data().pending_shuffle.has_value()) {
      throw std::runtime_error("C++ state has no pending_shuffle for chance event");
    }
    const auto& ps = *state.Data().pending_shuffle;
    if (static_cast<int>(ps.scope) != scope_id || ps.invocation_index != inv_idx) {
      throw std::runtime_error("Chance scope or invocation_index mismatch");
    }
    if (ps.initial_candidates != cands) {
      throw std::runtime_error("Chance initial_candidates mismatch");
    }
    for (std::size_t k = 0; k + 1 < outcome.size(); ++k) {
      const auto& rem = state.Data().pending_shuffle->remaining;
      auto it = std::find(rem.begin(), rem.end(), outcome[k]);
      if (it == rem.end()) {
        throw std::runtime_error("Chance target not found in remaining");
      }
      state.ApplyAction(static_cast<core::Action>(it - rem.begin()));
    }
    ++cursor;
  }
  if (state.IsChanceNode()) {
    throw std::runtime_error("C++ remained at chance node after consuming events");
  }
}

void VerifyDinoBoardWrapper(const core::DuelState& cs, std::uint8_t mask) {
  const swd::SwdMixMode mode = MixModeForMask(mask);
  swd::SevenWondersDuelState st(mode);
  st.core = cs;
  st.prefix.clear();
  st.absorb_core();
  if (st.expansion_mask() != mask) {
    throw std::runtime_error("SevenWondersDuelState expansion_mask mismatch");
  }
  std::vector<int> pub_vec;
  st.pack_public(pub_vec);
  if (pub_vec.size() < 2 || pub_vec[0] != 0x7D04 || pub_vec[1] != static_cast<int>(mask)) {
    throw std::runtime_error("pack_public 0x7D04 header mismatch");
  }
  swd::SevenWondersDuelState unpacked(mode);
  unpacked.unpack_public(pub_vec);
  if (unpacked.expansion_mask() != mask) {
    throw std::runtime_error("unpack_public expansion_mask mismatch");
  }
  swd::SevenWondersDuelRules rules;
  if (cs.IsTerminal()) {
    if (!st.is_terminal() || !rules.legal_actions(st).empty()) {
      throw std::runtime_error("DinoBoard terminal state mismatch");
    }
    const auto& term = cs.Terminal();
    if (term.reason == core::TerminalReason::kDraw) {
      if (st.winner() != -1) throw std::runtime_error("DinoBoard draw winner mismatch");
    } else if (st.winner() != term.winner) {
      throw std::runtime_error("DinoBoard winner mismatch");
    }
  } else {
    if (st.is_terminal() || st.current_player() != cs.CurrentPlayer()) {
      throw std::runtime_error("DinoBoard active player mismatch");
    }
    const auto legal_atoms = rules.legal_actions(st);
    if (legal_atoms.empty()) {
      throw std::runtime_error("DinoBoard non-terminal state has no legal atoms");
    }
    const auto dec = swd::current_decision(cs);
    if (dec.options.size() != cs.LegalActions().size() || dec.atoms.size() != dec.options.size()) {
      throw std::runtime_error("DinoBoard current_decision bijection mismatch");
    }
  }
}

void EmitStateJson(const core::DuelState& cs, int cursor) {
  const auto& d = cs.Data();
  std::ostringstream os;
  os << "{\"ok\":true,\"chance_cursor\":" << cursor;
  os << ",\"expansion_mask\":" << static_cast<int>(d.expansion_mask);
  os << ",\"current\":[" << static_cast<int>(d.current.kind) << ","
     << static_cast<int>(d.current.actor) << "," << d.current.source << "]";
  os << ",\"pending\":[";
  for (std::size_t i = 0; i < d.pending.size(); ++i) {
    if (i > 0) os << ",";
    os << "[" << static_cast<int>(d.pending[i].kind) << ","
       << static_cast<int>(d.pending[i].actor) << "," << d.pending[i].source << "]";
  }
  os << "],\"pending_turn\":";
  if (d.pending_turn.has_value()) {
    os << "[" << static_cast<int>(d.pending_turn->actor) << ","
       << (d.pending_turn->extra_turn ? "true" : "false") << "]";
  } else {
    os << "null";
  }
  os << ",\"players\":[[" << d.players[0].coins << "," << d.players[0].astarte_coins
     << "],[" << d.players[1].coins << "," << d.players[1].astarte_coins << "]]";
  os << ",\"referee_players\":[";
  for (int p = 0; p < 2; ++p) {
    if (p > 0) os << ",";
    const auto res = core::rules::ProducedResources(d, p);
    const auto cats = core::rules::ScoreCategories(d, p);
    int cat_sum = 0;
    for (int c = 0; c < 10; ++c) cat_sum += cats[c];
    if ((d.terminal.reason == core::TerminalReason::kCivilian ||
         d.terminal.reason == core::TerminalReason::kDraw) &&
        cat_sum != core::rules::CivilianScore(d, p)) {
      throw std::runtime_error("ScoreCategories sum != CivilianScore at game end");
    }
    os << "{\"produced_resources\":[" << res[0] << "," << res[1] << "," << res[2]
       << "," << res[3] << "," << res[4] << "],\"science_symbols\":"
       << core::rules::DistinctScientificSymbols(d, p) << ",\"score_categories\":[";
    for (int c = 0; c < 10; ++c) {
      if (c > 0) os << ",";
      os << cats[c];
    }
    os << "],\"score_total\":" << cat_sum << "}";
  }
  os << "],\"tracks\":[" << static_cast<int>(d.tracks.age) << ","
     << static_cast<int>(d.tracks.game_start_player) << ","
     << static_cast<int>(d.tracks.age_start_player) << ","
     << static_cast<int>(d.tracks.conflict_position) << ",";
  if (d.tracks.minerva_position.has_value()) {
    os << static_cast<int>(*d.tracks.minerva_position);
  } else {
    os << "null";
  }
  os << ",[" << static_cast<int>(d.tracks.military_tokens[0]) << ","
     << static_cast<int>(d.tracks.military_tokens[1]) << ","
     << static_cast<int>(d.tracks.military_tokens[2]) << ","
     << static_cast<int>(d.tracks.military_tokens[3]) << "]]";
  os << ",\"senate_influence\":[";
  for (int p = 0; p < 2; ++p) {
    if (p > 0) os << ",";
    os << "[";
    for (int ch = 0; ch < 6; ++ch) {
      if (ch > 0) os << ",";
      os << static_cast<int>(d.senate_influence[p][ch]);
    }
    os << "]";
  }
  os << "],\"senate_reserve\":[" << static_cast<int>(d.senate_reserve[0]) << ","
     << static_cast<int>(d.senate_reserve[1]) << "]";
  os << ",\"materials\":[";
  for (std::size_t m = 0; m < d.materials.size(); ++m) {
    if (m > 0) os << ",";
    const auto& pl = d.materials[m];
    os << "[" << static_cast<int>(pl.zone) << "," << pl.position << ","
       << static_cast<int>(pl.owner) << "," << static_cast<int>(pl.known_to)
       << "," << pl.flags << "]";
  }
  const auto rets = cs.Returns();
  os << "],\"terminal\":[" << static_cast<int>(d.terminal.reason) << ","
     << static_cast<int>(d.terminal.winner) << "],\"returns\":["
     << static_cast<int>(rets[0]) << "," << static_cast<int>(rets[1]) << "]";
  os << ",\"legal_actions\":[";
  if (!cs.IsTerminal()) {
    const auto actor = cs.CurrentPlayer();
    const auto acts = cs.LegalActions();
    for (std::size_t i = 0; i < acts.size(); ++i) {
      if (i > 0) os << ",";
      os << "\"" << JsonEscape(cs.ActionToString(actor, acts[i])) << "\"";
    }
  }
  os << "]}";
  std::cout << os.str() << "\n" << std::flush;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  core::DuelState state(core::kExpBoth);
  std::uint8_t current_mask = core::kExpBoth;
  int chance_cursor = 0;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    try {
      auto parts = Split(line, '\t');
      if (parts.empty()) continue;
      if (parts[0] == "INIT") {
        current_mask = static_cast<std::uint8_t>(std::stoi(parts.at(1)));
        int num_events = std::stoi(parts.at(2));
        chance_cursor = 0;
        state.ResetToInitial(current_mask);
        ConsumeChanceEvents(state, num_events, chance_cursor);
        VerifyDinoBoardWrapper(state, current_mask);
        EmitStateJson(state, chance_cursor);
      } else if (parts[0] == "STEP") {
        const std::string& canonical = parts.at(1);
        int num_events = std::stoi(parts.at(2));
        const auto actor = state.CurrentPlayer();
        bool found = false;
        for (core::Action act : state.LegalActions()) {
          if (state.ActionToString(actor, act) == canonical) {
            state.ApplyAction(act);
            found = true;
            break;
          }
        }
        if (!found) {
          throw std::runtime_error("Illegal C++ action: " + canonical);
        }
        ConsumeChanceEvents(state, num_events, chance_cursor);
        VerifyDinoBoardWrapper(state, current_mask);
        EmitStateJson(state, chance_cursor);
      } else {
        throw std::runtime_error("Unknown command: " + parts[0]);
      }
    } catch (const std::exception& e) {
      std::cout << "{\"ok\":false,\"error\":\"" << JsonEscape(e.what()) << "\"}\n"
                << std::flush;
    }
  }
  return 0;
}
