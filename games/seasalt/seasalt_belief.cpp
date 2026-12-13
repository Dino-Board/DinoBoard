#include "seasalt_belief.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "../../engine/core/viz_runtime.h"
#include "seasalt_rules.h"

namespace board_ai::seasalt {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

int get_int(const AnyMap& m, const char* key) {
  const auto it = m.find(key);
  if (it == m.end()) {
    throw std::invalid_argument(std::string("seasalt belief missing key: ") + key);
  }
  return std::any_cast<int>(it->second);
}

}  // namespace

std::vector<PublicEvent> extract_events_seasalt(const IGameState& before, ActionId action,
                                                const IGameState& after, int /*perspective*/) {
  const auto& db = checked_cast<SeaSaltState>(before).data;
  const auto& da = checked_cast<SeaSaltState>(after).data;
  const int actor = db.current_player;
  const int opp = 1 - actor;
  std::vector<PublicEvent> events;

  if (da.round > db.round) {
    AnyMap p;
    p["top0"] = std::any(static_cast<int>(da.discard_top[0]));
    p["top1"] = std::any(static_cast<int>(da.discard_top[1]));
    events.emplace_back("round_reset", std::move(p));
    return events;
  }

  switch (static_cast<SeaSaltPhase>(db.phase)) {
    case kPhaseDraw: {
      if (action == kActTakeDiscard0 || action == kActTakeDiscard1) {
        const int pile = action - kActTakeDiscard0;
        AnyMap p;
        p["actor"] = std::any(actor);
        p["pile"] = std::any(pile);
        p["arch"] = std::any(static_cast<int>(db.discard_top[at(pile)]));
        events.emplace_back("take_top", std::move(p));
      } else if (action == kActDrawDeck) {
        AnyMap p;
        p["actor"] = std::any(actor);
        p["top0"] = std::any(static_cast<int>(db.discard_size[0] > 0 ? db.discard_top[0] : -1));
        p["top1"] = std::any(static_cast<int>(db.discard_size[1] > 0 ? db.discard_top[1] : -1));
        events.emplace_back("pass_top", std::move(p));
      }
      break;
    }
    case kPhaseDiscardDrawn: {
      const int pile = action - kActDiscardPile0;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["pile"] = std::any(pile);
      p["arch"] = std::any(static_cast<int>(da.discard_top[at(pile)]));
      events.emplace_back("discard_card", std::move(p));
      break;
    }
    case kPhasePlay: {
      if (action >= kActPlayDuoBase && action < kActPlayDuoBase + kNumDuos) {
        const auto& duo = all_duos()[at(action - kActPlayDuoBase)];
        AnyMap p;
        p["actor"] = std::any(actor);
        p["arch1"] = std::any(static_cast<int>(duo.arch1));
        p["arch2"] = std::any(static_cast<int>(duo.arch2));
        p["stole_random"] = std::any(da.hand_size[at(opp)] < db.hand_size[at(opp)] ? 1 : 0);
        events.emplace_back("play_duo", std::move(p));
      } else if (action >= kActPlaceShieldBase && action < kActPlaceShieldBase + kNumShellArchs) {
        AnyMap p;
        p["actor"] = std::any(actor);
        events.emplace_back("place_shield", std::move(p));
      }
      break;
    }
    case kPhaseTrioDuo: {
      const auto& duo = all_duos()[at(action - kActPlayTrioDuoBase)];
      int sf_arch = kFirstStarfishArch;
      for (int s = 0; s < kNumStarfishArchs; ++s) {
        const int cand = kFirstStarfishArch + s;
        if (da.played_trio_card_counts[at(actor)][at(cand)] >
            db.played_trio_card_counts[at(actor)][at(cand)]) {
          sf_arch = cand;
          break;
        }
      }
      AnyMap p;
      p["actor"] = std::any(actor);
      p["arch1"] = std::any(static_cast<int>(duo.arch1));
      p["arch2"] = std::any(static_cast<int>(duo.arch2));
      p["sf_arch"] = std::any(sf_arch);
      events.emplace_back("play_trio", std::move(p));
      break;
    }
    case kPhaseCrabCard: {
      const int pile = db.pending_pile;
      const int known_arch =
          (da.discard_top[at(pile)] != db.discard_top[at(pile)]) ? db.discard_top[at(pile)] : -1;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["pile"] = std::any(pile);
      p["known_arch"] = std::any(known_arch);
      events.emplace_back("crab_take", std::move(p));
      break;
    }
    case kPhaseSwapGive: {
      AnyMap p;
      p["actor"] = std::any(actor);
      p["target"] = std::any(opp);
      events.emplace_back("swap_cards", std::move(p));
      break;
    }
    case kPhaseAngelfish: {
      const int pile = action - kActAngelfishPile0;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["pile"] = std::any(pile);
      p["arch"] = std::any(static_cast<int>(db.discard_top[at(pile)]));
      events.emplace_back("take_top", std::move(p));
      break;
    }
    default:
      break;
  }
  return events;
}

void SeaSaltBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  auto& d = checked_cast<SeaSaltState>(state).data;
  if (perspective >= 0 && perspective < kNumPlayers) {
    auto load_vec = [&](const char* key, std::array<std::int8_t, kNumArchetypes>& dst) {
      const auto it = payload.find(key);
      if (it != payload.end()) {
        const auto vec = any_int_list(it->second, key);
        if (static_cast<int>(vec.size()) == kNumArchetypes) {
          for (int a = 0; a < kNumArchetypes; ++a) dst[at(a)] = static_cast<std::int8_t>(vec[at(a)]);
        }
      }
    };
    load_vec("own_hand", d.hand_counts[at(perspective)]);
    load_vec("own_drawn", d.drawn_counts[at(perspective)]);
    const auto it_pend = payload.find("own_pending_arch");
    if (it_pend != payload.end()) {
      d.private_pending_arch[at(perspective)] =
          static_cast<std::int8_t>(std::any_cast<int>(it_pend->second));
    }
    const auto it_sh = payload.find("own_shield_arch");
    if (it_sh != payload.end()) {
      d.shield_arch[at(perspective)] = static_cast<std::int8_t>(std::any_cast<int>(it_sh->second));
    }
  }

  mem_ = SeaSaltBeliefMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (d.discard_top[0] >= 0) mem_.pile_seen_counts[0][at(d.discard_top[0])] = 1;
  if (d.discard_top[1] >= 0) mem_.pile_seen_counts[1][at(d.discard_top[1])] = 1;

  const auto it_k = payload.find("min_known_flat");
  if (it_k != payload.end()) {
    const auto flat = any_int_list(it_k->second, "min_known_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumArchetypes) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          mem_.min_known_hand[at(p)][at(a)] =
              static_cast<std::int8_t>(flat[at(p * kNumArchetypes + a)]);
        }
      }
    }
  }
  const auto it_ps = payload.find("pile_seen_flat");
  if (it_ps != payload.end()) {
    const auto flat = any_int_list(it_ps->second, "pile_seen_flat");
    if (static_cast<int>(flat.size()) == 2 * kNumArchetypes) {
      for (int pile = 0; pile < 2; ++pile) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          mem_.pile_seen_counts[at(pile)][at(a)] =
              static_cast<std::int8_t>(flat[at(pile * kNumArchetypes + a)]);
        }
      }
    }
  }
  const auto it_dc = payload.find("discard_colors_flat");
  if (it_dc != payload.end()) {
    const auto flat = any_int_list(it_dc->second, "discard_colors_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumColors) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumColors; ++c) {
          mem_.discard_color_counts[at(p)][at(c)] =
              static_cast<std::int8_t>(flat[at(p * kNumColors + c)]);
        }
      }
    }
  }
  const auto it_tc = payload.find("take_colors_flat");
  if (it_tc != payload.end()) {
    const auto flat = any_int_list(it_tc->second, "take_colors_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumColors) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumColors; ++c) {
          mem_.take_color_counts[at(p)][at(c)] =
              static_cast<std::int8_t>(flat[at(p * kNumColors + c)]);
        }
      }
    }
  }
  const auto it_pc = payload.find("pass_colors_flat");
  if (it_pc != payload.end()) {
    const auto flat = any_int_list(it_pc->second, "pass_colors_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumColors) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumColors; ++c) {
          mem_.pass_top_color_counts[at(p)][at(c)] =
              static_cast<std::int8_t>(flat[at(p * kNumColors + c)]);
        }
      }
    }
  }
  auto load_kinds_flat = [&](const char* key,
                             std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers>& dst) {
    const auto it = payload.find(key);
    if (it != payload.end()) {
      const auto flat = any_int_list(it->second, key);
      if (static_cast<int>(flat.size()) == kNumPlayers * kNumCardKinds) {
        for (int p = 0; p < kNumPlayers; ++p) {
          for (int k = 0; k < kNumCardKinds; ++k) {
            dst[at(p)][at(k)] = static_cast<std::int8_t>(flat[at(p * kNumCardKinds + k)]);
          }
        }
      }
    }
  };
  load_kinds_flat("take_kinds_flat", mem_.take_kind_counts);
  load_kinds_flat("discard_kinds_flat", mem_.discard_kind_counts);
  load_kinds_flat("pass_kinds_flat", mem_.pass_top_kind_counts);
}

AnyMap SeaSaltBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out;
  const auto& d = checked_cast<SeaSaltState>(gt_state).data;
  if (perspective >= 0 && perspective < kNumPlayers) {
    std::vector<int> own_hand(kNumArchetypes, 0);
    std::vector<int> own_drawn(kNumArchetypes, 0);
    for (int a = 0; a < kNumArchetypes; ++a) {
      own_hand[at(a)] = static_cast<int>(d.hand_counts[at(perspective)][at(a)]);
      own_drawn[at(a)] = static_cast<int>(d.drawn_counts[at(perspective)][at(a)]);
    }
    out["own_hand"] = std::any(std::move(own_hand));
    out["own_drawn"] = std::any(std::move(own_drawn));
    out["own_pending_arch"] = std::any(static_cast<int>(d.private_pending_arch[at(perspective)]));
    out["own_shield_arch"] = std::any(static_cast<int>(d.shield_arch[at(perspective)]));
  }

  std::vector<int> mk_flat(kNumPlayers * kNumArchetypes, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      mk_flat[at(p * kNumArchetypes + a)] = static_cast<int>(mem_.min_known_hand[at(p)][at(a)]);
    }
  }
  out["min_known_flat"] = std::any(std::move(mk_flat));

  std::vector<int> ps_flat(2 * kNumArchetypes, 0);
  if (d.ply == 0) {
    if (d.discard_top[0] >= 0) ps_flat[at(d.discard_top[0])] = 1;
    if (d.discard_top[1] >= 0) ps_flat[at(kNumArchetypes + d.discard_top[1])] = 1;
  } else {
    for (int pile = 0; pile < 2; ++pile) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        ps_flat[at(pile * kNumArchetypes + a)] =
            static_cast<int>(mem_.pile_seen_counts[at(pile)][at(a)]);
      }
    }
  }
  out["pile_seen_flat"] = std::any(std::move(ps_flat));

  std::vector<int> dc_flat(kNumPlayers * kNumColors, 0);
  std::vector<int> tc_flat(kNumPlayers * kNumColors, 0);
  std::vector<int> pc_flat(kNumPlayers * kNumColors, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumColors; ++c) {
      dc_flat[at(p * kNumColors + c)] = static_cast<int>(mem_.discard_color_counts[at(p)][at(c)]);
      tc_flat[at(p * kNumColors + c)] = static_cast<int>(mem_.take_color_counts[at(p)][at(c)]);
      pc_flat[at(p * kNumColors + c)] = static_cast<int>(mem_.pass_top_color_counts[at(p)][at(c)]);
    }
  }
  out["discard_colors_flat"] = std::any(std::move(dc_flat));
  out["take_colors_flat"] = std::any(std::move(tc_flat));
  out["pass_colors_flat"] = std::any(std::move(pc_flat));

  std::vector<int> tk_flat(kNumPlayers * kNumCardKinds, 0);
  std::vector<int> dk_flat(kNumPlayers * kNumCardKinds, 0);
  std::vector<int> pk_flat(kNumPlayers * kNumCardKinds, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kNumCardKinds; ++k) {
      tk_flat[at(p * kNumCardKinds + k)] = static_cast<int>(mem_.take_kind_counts[at(p)][at(k)]);
      dk_flat[at(p * kNumCardKinds + k)] = static_cast<int>(mem_.discard_kind_counts[at(p)][at(k)]);
      pk_flat[at(p * kNumCardKinds + k)] = static_cast<int>(mem_.pass_top_kind_counts[at(p)][at(k)]);
    }
  }
  out["take_kinds_flat"] = std::any(std::move(tk_flat));
  out["discard_kinds_flat"] = std::any(std::move(dk_flat));
  out["pass_kinds_flat"] = std::any(std::move(pk_flat));
  return out;
}

void SeaSaltBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                                const std::vector<PublicEvent>& events) {
  auto dec_known = [&](int p, int a) {
    if (a >= 0 && a < kNumArchetypes && mem_.min_known_hand[at(p)][at(a)] > 0) {
      --mem_.min_known_hand[at(p)][at(a)];
    }
  };

  for (const auto& [kind, payload] : events) {
    if (kind == "round_reset") {
      mem_ = SeaSaltBeliefMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
      const int t0 = get_int(payload, "top0");
      const int t1 = get_int(payload, "top1");
      if (t0 >= 0) mem_.pile_seen_counts[0][at(t0)] = 1;
      if (t1 >= 0) mem_.pile_seen_counts[1][at(t1)] = 1;
    } else if (kind == "take_top") {
      const int p = get_int(payload, "actor");
      const int pile = get_int(payload, "pile");
      const int arch = get_int(payload, "arch");
      if (arch >= 0 && arch < kNumArchetypes) {
        ++mem_.min_known_hand[at(p)][at(arch)];
        if (mem_.pile_seen_counts[at(pile)][at(arch)] > 0) {
          --mem_.pile_seen_counts[at(pile)][at(arch)];
        }
        const int col = kArchetypes[at(arch)].color;
        if (mem_.take_color_counts[at(p)][at(col)] < 60) ++mem_.take_color_counts[at(p)][at(col)];
        const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
        if (k_idx >= 0 && k_idx < kNumCardKinds && mem_.take_kind_counts[at(p)][at(k_idx)] < 60) {
          ++mem_.take_kind_counts[at(p)][at(k_idx)];
        }
      }
    } else if (kind == "discard_card") {
      const int p = get_int(payload, "actor");
      const int pile = get_int(payload, "pile");
      const int arch = get_int(payload, "arch");
      if (arch >= 0 && arch < kNumArchetypes) {
        ++mem_.pile_seen_counts[at(pile)][at(arch)];
        const int col = kArchetypes[at(arch)].color;
        if (mem_.discard_color_counts[at(p)][at(col)] < 60) {
          ++mem_.discard_color_counts[at(p)][at(col)];
        }
        const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
        if (k_idx >= 0 && k_idx < kNumCardKinds && mem_.discard_kind_counts[at(p)][at(k_idx)] < 60) {
          ++mem_.discard_kind_counts[at(p)][at(k_idx)];
        }
      }
    } else if (kind == "pass_top") {
      const int p = get_int(payload, "actor");
      for (const char* tkey : {"top0", "top1"}) {
        const int arch = get_int(payload, tkey);
        if (arch >= 0 && arch < kNumArchetypes) {
          const int col = kArchetypes[at(arch)].color;
          if (mem_.pass_top_color_counts[at(p)][at(col)] < 60) {
            ++mem_.pass_top_color_counts[at(p)][at(col)];
          }
          const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
          if (k_idx >= 0 && k_idx < kNumCardKinds &&
              mem_.pass_top_kind_counts[at(p)][at(k_idx)] < 60) {
            ++mem_.pass_top_kind_counts[at(p)][at(k_idx)];
          }
        }
      }
    } else if (kind == "play_duo") {
      const int p = get_int(payload, "actor");
      dec_known(p, get_int(payload, "arch1"));
      dec_known(p, get_int(payload, "arch2"));
      if (get_int(payload, "stole_random") != 0) {
        const int opp = 1 - p;
        for (int a = 0; a < kNumArchetypes; ++a) dec_known(opp, a);
      }
    } else if (kind == "place_shield") {
      const int p = get_int(payload, "actor");
      for (int sh = 0; sh < kNumShellArchs; ++sh) dec_known(p, kFirstShellArch + sh);
    } else if (kind == "play_trio") {
      const int p = get_int(payload, "actor");
      dec_known(p, get_int(payload, "arch1"));
      dec_known(p, get_int(payload, "arch2"));
      dec_known(p, get_int(payload, "sf_arch"));
    } else if (kind == "crab_take") {
      const int p = get_int(payload, "actor");
      const int pile = get_int(payload, "pile");
      const int ka = get_int(payload, "known_arch");
      if (ka >= 0 && ka < kNumArchetypes) {
        ++mem_.min_known_hand[at(p)][at(ka)];
        if (mem_.pile_seen_counts[at(pile)][at(ka)] > 0) {
          --mem_.pile_seen_counts[at(pile)][at(ka)];
        }
      }
    } else if (kind == "swap_cards") {
      const int p = get_int(payload, "actor");
      const int t = get_int(payload, "target");
      for (int a = 0; a < kNumArchetypes; ++a) {
        dec_known(p, a);
        dec_known(t, a);
      }
    }
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
}

AnyMap SeaSaltBeliefTracker::serialize() const {
  AnyMap m;
  std::vector<std::vector<int>> known(kNumPlayers, std::vector<int>(kNumArchetypes, 0));
  std::vector<std::vector<int>> disc_col(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> take_col(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> pass_col(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> take_kind(kNumPlayers, std::vector<int>(kNumCardKinds, 0));
  std::vector<std::vector<int>> disc_kind(kNumPlayers, std::vector<int>(kNumCardKinds, 0));
  std::vector<std::vector<int>> pass_kind(kNumPlayers, std::vector<int>(kNumCardKinds, 0));
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      known[at(p)][at(a)] = static_cast<int>(mem_.min_known_hand[at(p)][at(a)]);
    }
    for (int c = 0; c < kNumColors; ++c) {
      disc_col[at(p)][at(c)] = static_cast<int>(mem_.discard_color_counts[at(p)][at(c)]);
      take_col[at(p)][at(c)] = static_cast<int>(mem_.take_color_counts[at(p)][at(c)]);
      pass_col[at(p)][at(c)] = static_cast<int>(mem_.pass_top_color_counts[at(p)][at(c)]);
    }
    for (int k = 0; k < kNumCardKinds; ++k) {
      take_kind[at(p)][at(k)] = static_cast<int>(mem_.take_kind_counts[at(p)][at(k)]);
      disc_kind[at(p)][at(k)] = static_cast<int>(mem_.discard_kind_counts[at(p)][at(k)]);
      pass_kind[at(p)][at(k)] = static_cast<int>(mem_.pass_top_kind_counts[at(p)][at(k)]);
    }
  }
  m["min_known_hand"] = std::any(std::move(known));
  m["discard_color_counts"] = std::any(std::move(disc_col));
  m["take_color_counts"] = std::any(std::move(take_col));
  m["pass_top_color_counts"] = std::any(std::move(pass_col));
  m["take_kind_counts"] = std::any(std::move(take_kind));
  m["discard_kind_counts"] = std::any(std::move(disc_kind));
  m["pass_top_kind_counts"] = std::any(std::move(pass_kind));
  return m;
}

void SeaSaltBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                            std::mt19937_64& rng) const {
  if (observer < 0 || observer >= kNumPlayers) return;
  auto& st = checked_cast<SeaSaltState>(state);
  const bool use_neural = samples_ && !samples_->empty() && samples_observer_ == observer &&
                          samples_state_ == state.state_hash_for_perspective(observer);
  const SeaSaltData base_data = st.data;
  for (int t = 0; t < 256; ++t) {
    if (t > 0) st.data = base_data;
    if (try_sample_world(st, observer, use_neural && (t < 16), rng)) return;
  }
  throw std::runtime_error("seasalt randomize_unseen: failed to sample consistent world");
}

bool SeaSaltBeliefTracker::try_sample_world(SeaSaltState& st, int observer, bool use_neural_samples,
                                            std::mt19937_64& rng) const {
  auto& d = st.data;
  const int opp = 1 - observer;

  std::array<int, kNumArchetypes> pool{};
  for (int a = 0; a < kNumArchetypes; ++a) pool[at(a)] = kArchetypes[at(a)].copies;

  const auto& duos = all_duos();
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(p)][at(i)];
      if (cnt > 0) {
        pool[at(duos[at(i)].arch1)] -= cnt;
        pool[at(duos[at(i)].arch2)] -= cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.played_trio_card_counts[at(p)][at(a)]));
    }
  }
  for (int pile = 0; pile < 2; ++pile) {
    if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] >= 0) {
      --pool[at(d.discard_top[at(pile)])];
    }
  }

  // Subtract observer-owned private cards.
  for (int a = 0; a < kNumArchetypes; ++a) {
    pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(observer)][at(a)]));
    pool[at(a)] -= std::max(0, static_cast<int>(d.drawn_counts[at(observer)][at(a)]));
  }
  if (d.current_player == observer && d.phase == kPhaseDiscardDrawn &&
      d.private_pending_arch[at(observer)] >= 0) {
    --pool[at(d.private_pending_arch[at(observer)])];
  }
  if (d.has_shield[at(observer)] && d.shield_arch[at(observer)] >= 0) {
    --pool[at(d.shield_arch[at(observer)])];
  }

  // Check dynamic reveals on opp hand and discard buried counts.
  const auto& hv = viz::viz_get(st, "hand_counts");
  const bool opp_hand_vis =
      (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + observer)] != 0);
  if (opp_hand_vis) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    }
  }

  const auto& bv = viz::viz_get(st, "discard_buried_counts");
  std::array<bool, 2> buried_vis{
      bv.data[at((0 * kNumArchetypes + 0) * kNumPlayers + observer)] != 0,
      bv.data[at((1 * kNumArchetypes + 0) * kNumPlayers + observer)] != 0,
  };
  for (int pile = 0; pile < 2; ++pile) {
    if (buried_vis[at(pile)]) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        pool[at(a)] -= std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      }
    }
  }

  for (int a = 0; a < kNumArchetypes; ++a) {
    if (pool[at(a)] < 0) return false;
  }

  // 1. Sample opp face-down Coral Reef shield if present.
  if (d.has_shield[at(opp)]) {
    std::vector<int> shells;
    for (int sh = 0; sh < kNumShellArchs; ++sh) {
      const int a = kFirstShellArch + sh;
      if (pool[at(a)] > 0) shells.push_back(a);
    }
    if (shells.empty()) return false;
    const int pick = shells[at(static_cast<int>(rng() % shells.size()))];
    d.shield_arch[at(opp)] = static_cast<std::int8_t>(pick);
    --pool[at(pick)];
  } else {
    d.shield_arch[at(opp)] = -1;
  }

  // 2. Sample opp hand if hidden.
  if (!opp_hand_vis) {
    d.hand_counts[at(opp)].fill(0);
    int placed = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      const int n = mem_.min_known_hand[at(opp)][at(a)];
      if (n > pool[at(a)]) return false;
      d.hand_counts[at(opp)][at(a)] = static_cast<std::int8_t>(n);
      pool[at(a)] -= n;
      placed += n;
    }
    if (d.current_player == opp && d.phase == kPhaseTrioDuo) {
      std::vector<int> held_sf;
      for (int s = 0; s < kNumStarfishArchs; ++s) {
        if (d.hand_counts[at(opp)][at(kFirstStarfishArch + s)] > 0) {
          held_sf.push_back(kFirstStarfishArch + s);
        }
      }
      if (held_sf.empty()) {
        std::vector<int> avail_sf;
        for (int s = 0; s < kNumStarfishArchs; ++s) {
          if (pool[at(kFirstStarfishArch + s)] > 0) avail_sf.push_back(kFirstStarfishArch + s);
        }
        if (avail_sf.empty()) return false;
        const int sf = avail_sf[at(static_cast<int>(rng() % avail_sf.size()))];
        ++d.hand_counts[at(opp)][at(sf)];
        --pool[at(sf)];
        ++placed;
        d.private_pending_arch[at(opp)] = static_cast<std::int8_t>(sf);
      } else {
        d.private_pending_arch[at(opp)] =
            static_cast<std::int8_t>(held_sf[at(static_cast<int>(rng() % held_sf.size()))]);
      }
    }
    const int rem = d.hand_size[at(opp)] - placed;
    if (rem < 0) return false;
    if (rem > 0) {
      bool applied_neural = false;
      if (use_neural_samples && samples_ && !samples_->empty()) {
        const auto& deal = (*samples_)[at(static_cast<int>(rng() % samples_->size()))];
        if (!deal.empty() && static_cast<int>(deal[0].size()) == rem) {
          std::array<int, kNumArchetypes> need_arch{};
          bool ok = true;
          for (int cid : deal[0]) {
            if (cid < 0 || cid >= kNumCards) { ok = false; break; }
            const int a = kCardIdToArch[at(cid)];
            if (++need_arch[at(a)] > pool[at(a)]) { ok = false; break; }
          }
          if (ok) {
            for (int a = 0; a < kNumArchetypes; ++a) {
              if (need_arch[at(a)] > 0) {
                d.hand_counts[at(opp)][at(a)] =
                    static_cast<std::int8_t>(d.hand_counts[at(opp)][at(a)] + need_arch[at(a)]);
                pool[at(a)] -= need_arch[at(a)];
              }
            }
            applied_neural = true;
          }
        }
      }
      if (!applied_neural) {
        std::vector<int> flat;
        for (int a = 0; a < kNumArchetypes; ++a) {
          for (int k = 0; k < pool[at(a)]; ++k) flat.push_back(a);
        }
        if (static_cast<int>(flat.size()) < rem) return false;
        std::shuffle(flat.begin(), flat.end(), rng);
        for (int i = 0; i < rem; ++i) {
          ++d.hand_counts[at(opp)][at(flat[at(i)])];
          --pool[at(flat[at(i)])];
        }
      }
    }
  } else if (d.current_player == opp && d.phase == kPhaseTrioDuo) {
    std::vector<int> held_sf;
    for (int s = 0; s < kNumStarfishArchs; ++s) {
      if (d.hand_counts[at(opp)][at(kFirstStarfishArch + s)] > 0) {
        held_sf.push_back(kFirstStarfishArch + s);
      }
    }
    if (held_sf.empty()) return false;
    d.private_pending_arch[at(opp)] =
        static_cast<std::int8_t>(held_sf[at(static_cast<int>(rng() % held_sf.size()))]);
  }

  // 3. Sample opp mid-turn transient private slots.
  d.drawn_counts[at(opp)].fill(0);
  if (!(d.current_player == opp && d.phase == kPhaseTrioDuo)) {
    d.private_pending_arch[at(opp)] = -1;
  }
  if (d.current_player == opp && d.phase == kPhaseKeepDrawn) {
    std::vector<int> flat;
    for (int a = 0; a < kNumArchetypes; ++a) {
      for (int k = 0; k < pool[at(a)]; ++k) flat.push_back(a);
    }
    if (static_cast<int>(flat.size()) < d.pending_drawn_count) return false;
    std::shuffle(flat.begin(), flat.end(), rng);
    for (int i = 0; i < d.pending_drawn_count; ++i) {
      ++d.drawn_counts[at(opp)][at(flat[at(i)])];
      --pool[at(flat[at(i)])];
    }
  } else if (d.current_player == opp && d.phase == kPhaseDiscardDrawn) {
    std::vector<int> flat;
    for (int a = 0; a < kNumArchetypes; ++a) {
      for (int k = 0; k < pool[at(a)]; ++k) flat.push_back(a);
    }
    if (flat.empty()) return false;
    const int pick = flat[at(static_cast<int>(rng() % flat.size()))];
    d.private_pending_arch[at(opp)] = static_cast<std::int8_t>(pick);
    --pool[at(pick)];
  } else if (d.current_player == opp && d.phase == kPhaseSwapGive) {
    std::vector<int> obs_hand;
    for (int a = 0; a < kNumArchetypes; ++a) {
      for (int k = 0; k < d.hand_counts[at(observer)][at(a)]; ++k) obs_hand.push_back(a);
    }
    if (obs_hand.empty()) return false;
    d.private_pending_arch[at(opp)] =
        static_cast<std::int8_t>(obs_hand[at(static_cast<int>(rng() % obs_hand.size()))]);
  }

  // 4. Sample discard buried cards and order.
  for (int pile = 0; pile < 2; ++pile) {
    const int sz = d.discard_size[at(pile)];
    d.discard_pile[at(pile)].fill(-1);
    if (sz <= 0) {
      d.discard_buried_counts[at(pile)].fill(0);
      continue;
    }
    if (sz == 1) {
      d.discard_buried_counts[at(pile)].fill(0);
      d.discard_pile[at(pile)][0] = d.discard_top[at(pile)];
      continue;
    }
    const int need_b = sz - 1;
    std::vector<int> buried_vec;
    buried_vec.reserve(at(need_b));
    if (buried_vis[at(pile)]) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        for (int k = 0; k < d.discard_buried_counts[at(pile)][at(a)]; ++k) buried_vec.push_back(a);
      }
      if (static_cast<int>(buried_vec.size()) != need_b) return false;
    } else {
      d.discard_buried_counts[at(pile)].fill(0);
      std::vector<int> hist_cands;
      for (int a = 0; a < kNumArchetypes; ++a) {
        const int top_sub = (a == d.discard_top[at(pile)]) ? 1 : 0;
        const int cap = std::min(pool[at(a)],
                                 std::max(0, static_cast<int>(mem_.pile_seen_counts[at(pile)][at(a)]) - top_sub));
        for (int k = 0; k < cap; ++k) hist_cands.push_back(a);
      }
      std::shuffle(hist_cands.begin(), hist_cands.end(), rng);
      const int take_h = std::min(need_b, static_cast<int>(hist_cands.size()));
      for (int i = 0; i < take_h; ++i) {
        const int a = hist_cands[at(i)];
        ++d.discard_buried_counts[at(pile)][at(a)];
        --pool[at(a)];
        buried_vec.push_back(a);
      }
      if (take_h < need_b) {
        std::vector<int> rem_pool;
        for (int a = 0; a < kNumArchetypes; ++a) {
          for (int k = 0; k < pool[at(a)]; ++k) rem_pool.push_back(a);
        }
        if (static_cast<int>(rem_pool.size()) < need_b - take_h) return false;
        std::shuffle(rem_pool.begin(), rem_pool.end(), rng);
        for (int i = 0; i < need_b - take_h; ++i) {
          const int a = rem_pool[at(i)];
          ++d.discard_buried_counts[at(pile)][at(a)];
          --pool[at(a)];
          buried_vec.push_back(a);
        }
      }
    }
    std::shuffle(buried_vec.begin(), buried_vec.end(), rng);
    for (int i = 0; i < need_b; ++i) {
      d.discard_pile[at(pile)][at(i)] = static_cast<std::int8_t>(buried_vec[at(i)]);
    }
    d.discard_pile[at(pile)][at(sz - 1)] = d.discard_top[at(pile)];
  }

  // 5. Fill unseen draw deck with exact remaining unseen cards.
  d.deck.fill(-1);
  std::vector<int> deck_vec;
  for (int a = 0; a < kNumArchetypes; ++a) {
    for (int k = 0; k < pool[at(a)]; ++k) deck_vec.push_back(a);
  }
  if (static_cast<int>(deck_vec.size()) != d.deck_size) return false;
  std::shuffle(deck_vec.begin(), deck_vec.end(), rng);
  for (int i = 0; i < d.deck_size; ++i) {
    d.deck[at(i)] = static_cast<std::int8_t>(deck_vec[at(i)]);
  }

  // 6. Fill unseen event deck.
  d.event_deck.fill(0);
  std::vector<int> ev_vec;
  for (int ev = 1; ev <= kNumEvents; ++ev) {
    if (ev == d.table_event || ev == d.player_event[0] || ev == d.player_event[1]) continue;
    if ((d.event_discard_mask & (1 << (ev - 1))) != 0) continue;
    ev_vec.push_back(ev);
  }
  if (static_cast<int>(ev_vec.size()) != d.event_deck_size) return false;
  std::shuffle(ev_vec.begin(), ev_vec.end(), rng);
  for (int i = 0; i < d.event_deck_size; ++i) {
    d.event_deck[at(i)] = static_cast<std::int8_t>(ev_vec[at(i)]);
  }

  if (!d.terminal && SeaSaltRules().legal_actions(st).empty()) return false;
  return true;
}

namespace {

std::array<int, kNumArchetypes> compute_unseen_archetype_pool(const SeaSaltState& st,
                                                              int observer,
                                                              bool* out_opp_vis) {
  const auto& d = st.data;
  const int opp = 1 - observer;
  std::array<int, kNumArchetypes> pool{};
  for (int a = 0; a < kNumArchetypes; ++a) pool[at(a)] = kArchetypes[at(a)].copies;

  const auto& duos = all_duos();
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(p)][at(i)];
      if (cnt > 0) {
        pool[at(duos[at(i)].arch1)] -= cnt;
        pool[at(duos[at(i)].arch2)] -= cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.played_trio_card_counts[at(p)][at(a)]));
    }
  }
  for (int pile = 0; pile < 2; ++pile) {
    if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] >= 0) {
      --pool[at(d.discard_top[at(pile)])];
    }
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(observer)][at(a)]));
    pool[at(a)] -= std::max(0, static_cast<int>(d.drawn_counts[at(observer)][at(a)]));
  }
  if (d.current_player == observer && d.phase == kPhaseDiscardDrawn &&
      d.private_pending_arch[at(observer)] >= 0) {
    --pool[at(d.private_pending_arch[at(observer)])];
  }
  if (d.has_shield[at(observer)] && d.shield_arch[at(observer)] >= 0) {
    --pool[at(d.shield_arch[at(observer)])];
  }

  const auto& hv = viz::viz_get(st, "hand_counts");
  const bool opp_vis =
      (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + observer)] != 0);
  if (out_opp_vis != nullptr) *out_opp_vis = opp_vis;
  if (opp_vis) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    }
  }

  const auto& bv = viz::viz_get(st, "discard_buried_counts");
  for (int pile = 0; pile < 2; ++pile) {
    if (bv.data[at((pile * kNumArchetypes + 0) * kNumPlayers + observer)] != 0) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        pool[at(a)] -= std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      }
    }
  }
  for (int a = 0; a < kNumArchetypes; ++a) pool[at(a)] = std::max(0, pool[at(a)]);
  return pool;
}

}  // namespace

void SeaSaltBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                            const IBeliefFeatureExtractor* extractor,
                                            const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumCards || layout.segments != 1) {
    throw std::logic_error("seasalt tracker: unexpected belief sequence layout");
  }

  const auto& st = checked_cast<SeaSaltState>(root_state);
  if (st.is_terminal()) return;
  const int opp = 1 - root_player;
  bool opp_vis = false;
  auto pool_arch = compute_unseen_archetype_pool(st, root_player, &opp_vis);
  if (opp_vis) return;

  int known_cnt = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int k = std::min(pool_arch[at(a)],
                           std::max(0, static_cast<int>(mem_.min_known_hand[at(opp)][at(a)])));
    pool_arch[at(a)] -= k;
    known_cnt += k;
  }
  const int need_unknown = static_cast<int>(st.data.hand_size[at(opp)]) - known_cnt;
  if (need_unknown <= 0) return;

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumCards), 0);
  std::array<int, kNumArchetypes> emitted{};
  int total_pool = 0;
  for (int cid = 0; cid < kNumCards; ++cid) {
    const int a = kCardIdToArch[at(cid)];
    if (emitted[at(a)] < pool_arch[at(a)]) {
      problem.pool[at(cid)] = 1;
      ++emitted[at(a)];
      ++total_pool;
    }
  }
  if (need_unknown > total_pool) return;
  problem.sizes = {need_unknown};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("seasalt tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x53454153414c5442ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

void SeaSaltBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                            int perspective_player,
                                            const IBeliefTracker* tracker,
                                            std::vector<float>* out) const {
  out->assign(at(kBeliefFeatureDim), 0.0f);
  if (perspective_player < 0 || perspective_player >= kNumPlayers) return;
  const auto& st = checked_cast<SeaSaltState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* bt = dynamic_cast<const SeaSaltBeliefTracker*>(tracker);

  std::array<std::array<int, kNumArchetypes>, 2> tbl{};
  const auto& duos = all_duos();
  for (int seat = 0; seat < kNumPlayers; ++seat) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(seat)][at(i)];
      if (cnt > 0) {
        tbl[at(seat)][at(duos[at(i)].arch1)] += cnt;
        tbl[at(seat)][at(duos[at(i)].arch2)] += cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      tbl[at(seat)][at(a)] += std::max(0, static_cast<int>(d.played_trio_card_counts[at(seat)][at(a)]));
    }
  }
  bool opp_vis = false;
  const auto pool_arch = compute_unseen_archetype_pool(st, me, &opp_vis);
  std::array<int, kNumArchetypes> opp_mk{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (opp_vis) {
      opp_mk[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    } else if (bt != nullptr) {
      opp_mk[at(a)] = std::max(0, static_cast<int>(bt->memory().min_known_hand[at(opp)][at(a)]));
    }
  }

  int off = 0;
  // 1. 6 * 54 = 324 archetype vectors.
  for (int a = 0; a < kNumArchetypes; ++a) {
    (*out)[at(off++)] = static_cast<float>(std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)]))) / 4.0f;
  }
  for (int a = 0; a < kNumArchetypes; ++a) (*out)[at(off++)] = static_cast<float>(tbl[at(me)][at(a)]) / 4.0f;
  for (int a = 0; a < kNumArchetypes; ++a) (*out)[at(off++)] = static_cast<float>(tbl[at(opp)][at(a)]) / 4.0f;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int rem_pool = opp_vis ? pool_arch[at(a)] : std::max(0, pool_arch[at(a)] - opp_mk[at(a)]);
    (*out)[at(off++)] = static_cast<float>(rem_pool) / 4.0f;
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    (*out)[at(off++)] = static_cast<float>(opp_mk[at(a)]) / 4.0f;
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int ps = (bt != nullptr) ? (static_cast<int>(bt->memory().pile_seen_counts[0][at(a)]) +
                                      static_cast<int>(bt->memory().pile_seen_counts[1][at(a)]))
                                   : 0;
    (*out)[at(off++)] = static_cast<float>(ps) / 4.0f;
  }

  // 2. Opponent behavioral kind vectors (3 * 19 = 57).
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int tk = (bt != nullptr) ? static_cast<int>(bt->memory().take_kind_counts[at(opp)][at(k)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(tk) / 4.0f);
  }
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int dk = (bt != nullptr) ? static_cast<int>(bt->memory().discard_kind_counts[at(opp)][at(k)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(dk) / 4.0f);
  }
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int pk = (bt != nullptr) ? static_cast<int>(bt->memory().pass_top_kind_counts[at(opp)][at(k)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(pk) / 5.0f);
  }

  // 3. Color behavioral vectors (5 * 11 = 55).
  for (int seat : {me, opp}) {
    for (int c = 0; c < kNumColors; ++c) {
      const int tc = (bt != nullptr) ? static_cast<int>(bt->memory().take_color_counts[at(seat)][at(c)]) : 0;
      (*out)[at(off++)] = std::min(1.5f, static_cast<float>(tc) / 5.0f);
    }
    for (int c = 0; c < kNumColors; ++c) {
      const int dc = (bt != nullptr) ? static_cast<int>(bt->memory().discard_color_counts[at(seat)][at(c)]) : 0;
      (*out)[at(off++)] = std::min(1.5f, static_cast<float>(dc) / 5.0f);
    }
  }
  for (int c = 0; c < kNumColors; ++c) {
    const int pc = (bt != nullptr) ? static_cast<int>(bt->memory().pass_top_color_counts[at(opp)][at(c)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(pc) / 5.0f);
  }

  // 4. Proper 12-dim one-hot event vectors + event_discard_mask (4 * 12 = 48).
  for (int ev = 1; ev <= kNumEvents; ++ev) (*out)[at(off++)] = (d.table_event == ev) ? 1.0f : 0.0f;
  for (int ev = 1; ev <= kNumEvents; ++ev) (*out)[at(off++)] = (d.player_event[at(me)] == ev) ? 1.0f : 0.0f;
  for (int ev = 1; ev <= kNumEvents; ++ev) (*out)[at(off++)] = (d.player_event[at(opp)] == ev) ? 1.0f : 0.0f;
  for (int ev = 1; ev <= kNumEvents; ++ev) {
    (*out)[at(off++)] = ((d.event_discard_mask & (1 << (ev - 1))) != 0) ? 1.0f : 0.0f;
  }

  // 5. Visible discard_top[0/1] presence / kind-category / color features (15).
  for (int pile = 0; pile < 2; ++pile) {
    const int top_a = (d.discard_size[at(pile)] > 0) ? static_cast<int>(d.discard_top[at(pile)]) : -1;
    const bool present = (top_a >= 0 && top_a < kNumArchetypes);
    (*out)[at(off++)] = present ? 1.0f : 0.0f;
    const int cat_idx = present ? ((kArchetypes[at(top_a)].kind / 10) - 1) : -1;
    for (int cat = 0; cat < 5; ++cat) {
      (*out)[at(off++)] = (cat_idx == cat) ? 1.0f : 0.0f;
    }
    (*out)[at(off++)] = present ? (static_cast<float>(kArchetypes[at(top_a)].color + 1) / 11.0f) : 0.0f;
  }
  const bool same_top_col = (d.discard_size[0] > 0 && d.discard_size[1] > 0 &&
                             d.discard_top[0] >= 0 && d.discard_top[1] >= 0 &&
                             kArchetypes[at(d.discard_top[0])].color ==
                                 kArchetypes[at(d.discard_top[1])].color);
  (*out)[at(off++)] = same_top_col ? 1.0f : 0.0f;

  // 6. Match / round / hand / deck / shield / stunned / turn scalars (13 -> total 512).
  (*out)[at(off++)] = static_cast<float>(d.scores[at(me)]) / 40.0f;
  (*out)[at(off++)] = static_cast<float>(d.scores[at(opp)]) / 40.0f;
  (*out)[at(off++)] = static_cast<float>(d.hand_size[at(me)]) / 16.0f;
  (*out)[at(off++)] = static_cast<float>(d.hand_size[at(opp)]) / 16.0f;
  (*out)[at(off++)] = static_cast<float>(d.deck_size) / 66.0f;
  (*out)[at(off++)] = static_cast<float>(d.discard_size[0]) / 33.0f;
  (*out)[at(off++)] = static_cast<float>(d.discard_size[1]) / 33.0f;
  (*out)[at(off++)] = static_cast<float>(d.round) / 12.0f;
  (*out)[at(off++)] = d.has_shield[at(me)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = d.has_shield[at(opp)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = d.stunned[at(me)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = d.stunned[at(opp)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = (d.turn_player == me) ? 1.0f : 0.0f;
  if (off != kBeliefFeatureDim) {
    throw std::logic_error("seasalt belief feature offset mismatch");
  }
}

void SeaSaltBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                          std::vector<std::vector<int>>* out_hand_counts,
                                          std::vector<int>* out_remaining,
                                          std::vector<int>* out_alive) const {
  out_hand_counts->assign(1, std::vector<int>(at(kNumCards), 0));
  out_remaining->assign(at(kNumCards), 0);
  out_alive->assign(1, 0);
  if (observer < 0 || observer >= kNumPlayers) return;

  const auto& st = checked_cast<SeaSaltState>(truth_state);
  const auto& d = st.data;
  const int opp = 1 - observer;
  bool opp_vis = false;
  const auto pool_arch = compute_unseen_archetype_pool(st, observer, &opp_vis);

  std::array<int, kNumArchetypes> emitted_pool{};
  std::array<int, kNumArchetypes> emitted_hand{};
  int held = 0;
  for (int cid = 0; cid < kNumCards; ++cid) {
    const int a = kCardIdToArch[at(cid)];
    if (emitted_pool[at(a)] < pool_arch[at(a)]) {
      (*out_remaining)[at(cid)] = 1;
      ++emitted_pool[at(a)];
      if (!opp_vis && emitted_hand[at(a)] < std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]))) {
        (*out_hand_counts)[0][at(cid)] = 1;
        ++emitted_hand[at(a)];
        ++held;
      }
    }
  }
  (*out_alive)[0] = (held > 0) ? 1 : 0;
}

}  // namespace board_ai::seasalt
