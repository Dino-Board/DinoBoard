#include "seasalt_state.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/rng_salt.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::seasalt {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

enum : viz::FieldId {
  kFCurrentPlayer = 0,
  kFWinner,
  kFTerminal,
  kFPly,
  kFRound,
  kFPhase,
  kFTurnPlayer,
  kFCaller,
  kFAnnouncement,
  kFPendingEffect,
  kFPendingEndAction,
  kFPendingPile,
  kFPendingPilesMask,
  kFPendingDrawnCount,
  kFScores,
  kFLastRoundScores,
  kFCumScoreBreakdown,
  kFTableEvent,
  kFPlayerEvent,
  kFEventDeckSize,
  kFEventDiscardMask,
  kFieldExtraSalt,
  kFieldExtraPepper,
  kFieldBgaRules,
  kFDeckSize,
  kFDiscardSize,
  kFDiscardTop,
  kFHandSize,
  kFHasShield,
  kFStunned,
  kFRevealed,
  kFPlayedDuoCounts,
  kFPlayedTrioCardCounts,
  kFPlayedTrioCount,
  kFHandCounts,
  kFDrawnCounts,
  kFPeekedOppHand,
  kFPrivatePendingArch,
  kFShieldArch,
  kFDiscardBuriedCounts,
  kFDiscardPile,
  kFDeck,
  kFEventDeck,
};

int collector_points(int kind, int count, bool dance_shells, bool kraken) {
  if (count <= 0) return 0;
  if (kind == kKindShell) return dance_shells ? (2 * count) : (2 * std::max(0, count - 1));
  if (kind == kKindOctopus) return kraken ? count : (3 * std::max(0, count - 1));
  if (kind == kKindPenguin) return 2 * count - 1;
  if (kind == kKindSailor) return count >= 2 ? 5 : 0;
  return 0;
}

}  // namespace

bool player_has_event(const SeaSaltData& d, int p, int event_id) {
  if (d.extra_pepper == 0) return false;
  return d.table_event == event_id || d.player_event[at(p)] == event_id;
}

int mermaids_to_win(const SeaSaltData& d, int p) {
  return player_has_event(d, p, kEventDanceMermaids) ? 3 : 4;
}

int points_to_end_round(const SeaSaltData& d, int p) {
  return player_has_event(d, p, kEventTreasureChest) ? 10 : 7;
}

bool is_protected(const SeaSaltData& d, int p) {
  return d.revealed[at(p)] != 0 || d.has_shield[at(p)] != 0;
}

int total_played_duos(const SeaSaltData& d, int p) {
  int s = 0;
  for (int i = 0; i < kNumDuos; ++i) s += d.played_duo_counts[at(p)][at(i)];
  return s;
}

SeaSaltScoreBreakdown compute_score_breakdown(const SeaSaltData& d, int p) {
  std::array<int, kNumArchetypes> total_arch{};
  std::array<int, kNumArchetypes> duo_pool_arch{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int hc = std::max(0, static_cast<int>(d.hand_counts[at(p)][at(a)]));
    const int tc = std::max(0, static_cast<int>(d.played_trio_card_counts[at(p)][at(a)]));
    total_arch[at(a)] += hc + tc;
    duo_pool_arch[at(a)] += hc;
  }
  const auto& duos = all_duos();
  for (int i = 0; i < kNumDuos; ++i) {
    const int cnt = d.played_duo_counts[at(p)][at(i)];
    if (cnt > 0) {
      total_arch[at(duos[at(i)].arch1)] += cnt;
      total_arch[at(duos[at(i)].arch2)] += cnt;
      duo_pool_arch[at(duos[at(i)].arch1)] += cnt;
      duo_pool_arch[at(duos[at(i)].arch2)] += cnt;
    }
  }

  auto kind_sum = [](const std::array<int, kNumArchetypes>& arr, int kind) {
    int s = 0;
    for (int a = 0; a < kNumArchetypes; ++a) {
      if (kArchetypes[at(a)].kind == kind) s += arr[at(a)];
    }
    return s;
  };

  SeaSaltScoreBreakdown out;
  if (d.bga_rules != 0) {
    std::array<int, kNumArchetypes> hand_arch{};
    for (int a = 0; a < kNumArchetypes; ++a) {
      hand_arch[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(p)][at(a)]));
    }
    const int played_pairs = total_played_duos(d, p);
    const int hand_crabs = kind_sum(hand_arch, kKindCrab);
    const int hand_lobsters = (d.extra_salt != 0) ? kind_sum(hand_arch, kKindLobster) : 0;
    const int hand_swimmers = kind_sum(hand_arch, kKindSwimmer);
    const int hand_sharks = kind_sum(hand_arch, kKindShark);
    const int hand_jellies = (d.extra_salt != 0) ? kind_sum(hand_arch, kKindJellyfish) : 0;
    const int unplayed_hand_pairs =
        ((hand_crabs + std::min(hand_crabs, hand_lobsters)) / 2) +
        (kind_sum(hand_arch, kKindBoat) / 2) +
        (kind_sum(hand_arch, kKindFish) / 2) +
        std::min(hand_swimmers, hand_sharks + hand_jellies);
    const int hand_sf =
        (d.extra_salt != 0)
            ? (hand_arch[at(kFirstStarfishArch)] + hand_arch[at(kFirstStarfishArch + 1)] +
               hand_arch[at(kFirstStarfishArch + 2)])
            : 0;
    out.pairs = 3 * static_cast<int>(d.played_trio_count[at(p)]) + played_pairs +
                unplayed_hand_pairs + 2 * std::min(hand_sf, unplayed_hand_pairs);
  } else {
    out.pairs = 3 * static_cast<int>(d.played_trio_count[at(p)]);
    const int crabs = kind_sum(duo_pool_arch, kKindCrab);
    const int lobsters = kind_sum(duo_pool_arch, kKindLobster);
    out.pairs += (crabs + std::min(crabs, lobsters)) / 2;
    out.pairs += kind_sum(duo_pool_arch, kKindBoat) / 2;
    out.pairs += kind_sum(duo_pool_arch, kKindFish) / 2;

    const int swimmers = kind_sum(duo_pool_arch, kKindSwimmer);
    const int sharks = kind_sum(duo_pool_arch, kKindShark);
    const int jellies = kind_sum(duo_pool_arch, kKindJellyfish);
    const bool rodeo = player_has_event(d, p, kEventWaterRodeo);
    int best_ssj = 0;
    for (int f = 0; f <= std::min(swimmers, jellies); ++f) {
      for (int h = 0; h <= std::min(swimmers - f, sharks); ++h) {
        const int extra = rodeo ? (((swimmers - f - h) / 2) + ((sharks - h) / 2)) : 0;
        best_ssj = std::max(best_ssj, f + h + extra);
      }
    }
    out.pairs += best_ssj;
  }

  const bool dance_shells = player_has_event(d, p, kEventDanceShells);
  const bool kraken = player_has_event(d, p, kEventKraken);
  const bool has_seahorse = total_arch[at(kSeahorseArch)] > 0;
  constexpr int kColKinds[4] = {kKindShell, kKindOctopus, kKindPenguin, kKindSailor};
  constexpr int kColMax[4] = {6, 5, 3, 2};
  constexpr int kColCap[4] = {10, 12, 5, 5};
  for (int i = 0; i < 4; ++i) {
    const int c = kind_sum(total_arch, kColKinds[i]);
    const int r = collector_points(kColKinds[i], c, dance_shells, kraken);
    out.collection += r;
    if (has_seahorse && c > 0 && c < kColMax[i]) {
      const int nxt = std::min(kColCap[i],
                               collector_points(kColKinds[i], c + 1, dance_shells, kraken));
      out.seahorse = std::max(out.seahorse, nxt - r);
    }
  }

  out.multiplier += kind_sum(total_arch, kKindLighthouse) * kind_sum(total_arch, kKindBoat) * 1;
  out.multiplier += kind_sum(total_arch, kKindShoalFish) * kind_sum(total_arch, kKindFish) * 1;
  out.multiplier +=
      kind_sum(total_arch, kKindPenguinColony) * kind_sum(total_arch, kKindPenguin) * 2;
  out.multiplier += kind_sum(total_arch, kKindCaptain) * kind_sum(total_arch, kKindSailor) * 3;
  out.multiplier += kind_sum(total_arch, kKindCastCrabs) * kind_sum(total_arch, kKindCrab) * 1;

  std::array<int, kNumColors> color_counts{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    color_counts[at(kArchetypes[at(a)].color)] += total_arch[at(a)];
  }
  std::sort(color_counts.begin(), color_counts.end(), std::greater<int>());
  out.color_bonus = color_counts[0];

  if (!player_has_event(d, p, kEventTornado)) {
    const int m = std::min(kNumColors, total_arch[at(kMermaidArch)]);
    for (int i = 0; i < m; ++i) out.mermaid += color_counts[at(i)];
  }
  out.total = out.pairs + out.collection + out.seahorse + out.multiplier + out.mermaid;
  return out;
}

int compute_card_points(const SeaSaltData& d, int p) {
  return compute_score_breakdown(d, p).total;
}

int compute_color_bonus(const SeaSaltData& d, int p) {
  return compute_score_breakdown(d, p).color_bonus;
}

int draw_top_card(SeaSaltData& d) {
  if (d.deck_size <= 0) return -1;
  const int c = d.deck[at(d.deck_size - 1)];
  if (c < 0) {
    throw std::runtime_error(
        "seasalt: draw from masked deck (randomize_unseen was not applied)");
  }
  --d.deck_size;
  return c;
}

void push_discard(SeaSaltData& d, int pile, int arch) {
  if (d.discard_size[at(pile)] > 0) {
    ++d.discard_buried_counts[at(pile)][at(d.discard_top[at(pile)])];
  }
  d.discard_pile[at(pile)][at(d.discard_size[at(pile)])] = static_cast<std::int8_t>(arch);
  ++d.discard_size[at(pile)];
  d.discard_top[at(pile)] = static_cast<std::int8_t>(arch);
}

int pop_discard_top(SeaSaltData& d, int pile) {
  const int sz = d.discard_size[at(pile)];
  if (sz <= 0) return -1;
  const int top = d.discard_pile[at(pile)][at(sz - 1)];
  --d.discard_size[at(pile)];
  if (d.discard_size[at(pile)] == 0) {
    d.discard_top[at(pile)] = -1;
  } else {
    const int new_top = d.discard_pile[at(pile)][at(d.discard_size[at(pile)] - 1)];
    if (new_top < 0) {
      throw std::runtime_error("seasalt: pop exposed masked buried discard card");
    }
    d.discard_top[at(pile)] = static_cast<std::int8_t>(new_top);
    --d.discard_buried_counts[at(pile)][at(new_top)];
  }
  return top;
}

bool remove_discard_arch(SeaSaltData& d, int pile, int arch) {
  const int sz = d.discard_size[at(pile)];
  int found = -1;
  for (int i = 0; i < sz; ++i) {
    if (d.discard_pile[at(pile)][at(i)] == arch) {
      found = i;
      break;
    }
  }
  if (found < 0) {
    // Fallback if discard_pile order is masked in deterministic dry-run but top or buried count matches.
    if (sz > 0 && d.discard_top[at(pile)] == arch && d.discard_buried_counts[at(pile)][at(arch)] <= 0) {
      pop_discard_top(d, pile);
      return true;
    }
    return false;
  }
  if (found == sz - 1) {
    pop_discard_top(d, pile);
    return true;
  }
  for (int i = found; i + 1 < sz; ++i) {
    d.discard_pile[at(pile)][at(i)] = d.discard_pile[at(pile)][at(i + 1)];
  }
  --d.discard_size[at(pile)];
  --d.discard_buried_counts[at(pile)][at(arch)];
  d.discard_top[at(pile)] = d.discard_pile[at(pile)][at(d.discard_size[at(pile)] - 1)];
  return true;
}

const viz::VisibilitySchema& SeaSaltState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;
    viz::declare_field(sc, "current_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "terminal", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "ply", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "round", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "turn_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "caller", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "announcement", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_effect", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_end_action", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_pile", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_piles_mask", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_drawn_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "scores", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "last_round_scores", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(
        sc, "cum_score_breakdown",
        viz::all_public({kNumPlayers, SeaSaltData::kNumScoreCategories}, kNumPlayers));
    viz::declare_field(sc, "table_event", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "player_event", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "event_deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "event_discard_mask", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "extra_salt", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "extra_pepper", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "bga_rules", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "discard_size", viz::all_public({2}, kNumPlayers));
    viz::declare_field(sc, "discard_top", viz::all_public({2}, kNumPlayers));
    viz::declare_field(sc, "hand_size", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "has_shield", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "stunned", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "revealed", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "played_duo_counts",
                       viz::all_public({kNumPlayers, kNumDuos}, kNumPlayers));
    viz::declare_field(sc, "played_trio_card_counts",
                       viz::all_public({kNumPlayers, kNumArchetypes}, kNumPlayers));
    viz::declare_field(sc, "played_trio_count", viz::all_public({kNumPlayers}, kNumPlayers));

    viz::declare_field(sc, "hand_counts",
                       viz::owner_only_first_axis({kNumPlayers, kNumArchetypes}, kNumPlayers),
                       viz::VizSync::kAllViewers);
    viz::declare_field(sc, "drawn_counts",
                       viz::owner_only_first_axis({kNumPlayers, kNumArchetypes}, kNumPlayers),
                       viz::VizSync::kAllViewers);
    viz::declare_field(sc, "peeked_opp_hand",
                       viz::owner_only_first_axis({kNumPlayers, kNumArchetypes}, kNumPlayers),
                       viz::VizSync::kAllViewers);
    viz::declare_field(sc, "private_pending_arch",
                       viz::owner_only_first_axis({kNumPlayers}, kNumPlayers),
                       viz::VizSync::kAllViewers);
    viz::declare_field(sc, "shield_arch",
                       viz::owner_only_first_axis({kNumPlayers}, kNumPlayers),
                       viz::VizSync::kAllViewers);

    viz::declare_field(sc, "discard_buried_counts",
                       viz::all_hidden({2, kNumArchetypes}, kNumPlayers),
                       viz::VizSync::kAllViewers);
    viz::declare_field(sc, "discard_pile", viz::all_hidden({2, kNumCards}, kNumPlayers));
    viz::declare_field(sc, "deck", viz::all_hidden({kNumCards}, kNumPlayers));
    viz::declare_field(sc, "event_deck", viz::all_hidden({kNumEvents}, kNumPlayers));
    return sc;
  }();
  return s;
}

SeaSaltState::SeaSaltState(int default_extra_salt, int default_extra_pepper,
                           bool randomize_on_reset, int default_bga_rules)
    : default_extra_salt_(default_extra_salt ? 1 : 0),
      default_extra_pepper_(default_extra_pepper ? 1 : 0),
      default_bga_rules_(default_bga_rules ? 1 : 0),
      randomize_on_reset_(randomize_on_reset) {
  data.extra_salt = default_extra_salt_;
  data.extra_pepper = default_extra_pepper_;
  data.bga_rules = default_bga_rules_;
  viz::init_viz(*this, schema());
}

void SeaSaltState::start_new_round(int starting_player, std::mt19937_64& rng) {
  auto& d = data;
  d.turn_player = static_cast<std::int8_t>(starting_player);
  d.current_player = starting_player;
  d.phase = kPhaseDraw;
  d.caller = -1;
  d.announcement = kAnnNone;
  d.pending_effect = kEffNone;
  d.pending_end_action = kEndTurn;
  d.pending_pile = -1;
  d.pending_piles_mask = 0;
  d.pending_drawn_count = 0;
  d.last_round_scores = {0, 0};

  for (int p = 0; p < kNumPlayers; ++p) {
    d.hand_size[at(p)] = 0;
    d.has_shield[at(p)] = 0;
    d.stunned[at(p)] = 0;
    d.revealed[at(p)] = 0;
    d.played_duo_counts[at(p)].fill(0);
    d.played_trio_card_counts[at(p)].fill(0);
    d.played_trio_count[at(p)] = 0;
    d.hand_counts[at(p)].fill(0);
    d.drawn_counts[at(p)].fill(0);
    d.peeked_opp_hand[at(p)].fill(0);
    d.private_pending_arch[at(p)] = -1;
    d.shield_arch[at(p)] = -1;
  }

  auto fy_shuffle = [&rng](auto* ptr, int len) {
    for (int i = len - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(ptr[i], ptr[j]);
    }
  };

  const bool use_extra_salt = d.extra_salt != 0;
  const int total_cards = active_num_cards(use_extra_salt);
  d.deck.fill(0);
  int pos = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int copies = active_arch_copies(a, use_extra_salt);
    for (int k = 0; k < copies; ++k) {
      d.deck[at(pos++)] = static_cast<std::int8_t>(a);
    }
  }
  fy_shuffle(d.deck.data(), total_cards);
  d.deck_size = static_cast<std::int8_t>(total_cards);

  for (int pile = 0; pile < 2; ++pile) {
    d.discard_size[at(pile)] = 0;
    d.discard_top[at(pile)] = -1;
    d.discard_buried_counts[at(pile)].fill(0);
    d.discard_pile[at(pile)].fill(-1);
  }
  push_discard(d, 0, draw_top_card(d));
  push_discard(d, 1, draw_top_card(d));

  if (d.extra_pepper != 0) {
    if (d.event_deck_size == 0) {
      int ecnt = 0;
      for (int ev = 1; ev <= kNumEvents; ++ev) {
        if ((d.event_discard_mask & (1 << (ev - 1))) != 0) {
          d.event_deck[at(ecnt++)] = static_cast<std::int8_t>(ev);
        }
      }
      fy_shuffle(d.event_deck.data(), ecnt);
      d.event_deck_size = static_cast<std::int8_t>(ecnt);
      d.event_discard_mask = 0;
    }
    if (d.event_deck_size > 0) {
      d.table_event = d.event_deck[at(--d.event_deck_size)];
    }
  } else {
    d.table_event = 0;
    d.event_deck_size = 0;
    d.event_discard_mask = 0;
    d.player_event = {0, 0};
  }
}

void SeaSaltState::reset_with_seed(std::uint64_t seed) {
  int es = default_extra_salt_;
  int ep = default_extra_pepper_;
  int br = default_bga_rules_;
  if (randomize_on_reset_) {
    std::uint64_t z = seed ^ 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    const int rule = static_cast<int>(z & 3ULL);
    es = rule & 1;
    ep = (rule >> 1) & 1;

    std::uint64_t zb = seed ^ 0xD1B54A32D192ED03ULL;
    zb = (zb ^ (zb >> 30)) * 0xBF58476D1CE4E5B9ULL;
    zb = (zb ^ (zb >> 27)) * 0x94D049BB133111EBULL;
    zb = zb ^ (zb >> 31);
    br = static_cast<int>(zb & 1ULL);
  }
  reset_with_seed_and_options(seed, es, ep, br);
}

void SeaSaltState::reset_with_seed_and_options(std::uint64_t seed, int extra_salt,
                                               int extra_pepper, int bga_rules) {
  IGameState::reset_step_count_base();
  std::mt19937_64 rng;
  rng.seed(board_ai::rng::derive_subseed(seed, "seasalt.setup"));
  data = SeaSaltData{};
  undo_stack.clear();
  data.extra_salt = extra_salt ? 1 : 0;
  data.extra_pepper = extra_pepper ? 1 : 0;
  data.bga_rules = (bga_rules < 0) ? default_bga_rules_ : (bga_rules ? 1 : 0);

  if (data.extra_pepper != 0) {
    for (int ev = 1; ev <= kNumEvents; ++ev) {
      data.event_deck[at(ev - 1)] = static_cast<std::int8_t>(ev);
    }
    for (int i = kNumEvents - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(data.event_deck[at(i)], data.event_deck[at(j)]);
    }
    data.event_deck_size = kNumEvents;
    data.event_discard_mask = 0;
  } else {
    data.table_event = 0;
    data.player_event = {0, 0};
    data.event_deck_size = 0;
    data.event_discard_mask = 0;
    data.event_deck.fill(0);
  }
  data.round = 1;

  const int first_p = static_cast<int>(rng() % kNumPlayers);
  start_new_round(first_p, rng);
  viz::init_viz(*this, schema());
}

void SeaSaltState::reset_from_setup(const std::vector<int>& deck_top_first,
                                    const std::vector<int>& event_top_first,
                                    int first_player,
                                    int extra_salt,
                                    int extra_pepper,
                                    int bga_rules) {
  IGameState::reset_step_count_base();
  const int dsz = static_cast<int>(deck_top_first.size());
  const int esz = static_cast<int>(event_top_first.size());

  int es = extra_salt < 0 ? -1 : (extra_salt ? 1 : 0);
  if (es < 0) {
    if (dsz == kNumCards) {
      es = 1;
    } else if (dsz == kNumBaseCards) {
      es = 0;
    } else {
      throw std::invalid_argument("seasalt reset_from_setup: cannot infer extra_salt from deck size");
    }
  }
  if (dsz != active_num_cards(es != 0)) {
    throw std::invalid_argument("seasalt reset_from_setup: invalid deck length");
  }
  for (int arch : deck_top_first) {
    if (arch < 0 || arch >= kNumArchetypes || (es == 0 && arch >= kNumBaseArchetypes)) {
      throw std::invalid_argument("seasalt reset_from_setup: invalid card archetype for extra_salt");
    }
  }

  int ep = extra_pepper < 0 ? -1 : (extra_pepper ? 1 : 0);
  if (ep < 0) {
    if (esz == 0) {
      ep = 0;
    } else if (esz == kNumEvents) {
      ep = 1;
    } else {
      throw std::invalid_argument("seasalt reset_from_setup: cannot infer extra_pepper from event size");
    }
  }
  if (esz != (ep ? kNumEvents : 0)) {
    throw std::invalid_argument("seasalt reset_from_setup: invalid event deck length");
  }

  data = SeaSaltData{};
  undo_stack.clear();
  data.extra_salt = static_cast<std::int8_t>(es);
  data.extra_pepper = static_cast<std::int8_t>(ep);
  data.bga_rules = bga_rules ? 1 : 0;

  if (ep != 0) {
    for (int i = 0; i < kNumEvents; ++i) {
      data.event_deck[at(kNumEvents - 1 - i)] = static_cast<std::int8_t>(event_top_first[at(i)]);
    }
    data.event_deck_size = kNumEvents;
    data.table_event = data.event_deck[at(--data.event_deck_size)];
  } else {
    data.table_event = 0;
    data.player_event = {0, 0};
    data.event_deck_size = 0;
    data.event_discard_mask = 0;
    data.event_deck.fill(0);
  }

  for (int i = 0; i < dsz; ++i) {
    data.deck[at(dsz - 1 - i)] = static_cast<std::int8_t>(deck_top_first[at(i)]);
  }
  data.deck_size = static_cast<std::int8_t>(dsz);
  for (int pile = 0; pile < 2; ++pile) {
    data.discard_size[at(pile)] = 0;
    data.discard_top[at(pile)] = -1;
    data.discard_buried_counts[at(pile)].fill(0);
    data.discard_pile[at(pile)].fill(-1);
  }
  push_discard(data, 0, draw_top_card(data));
  push_discard(data, 1, draw_top_card(data));

  data.round = 1;
  data.turn_player = static_cast<std::int8_t>(first_player);
  data.current_player = first_player;
  data.phase = kPhaseDraw;
  viz::init_viz(*this, schema());
}

void SeaSaltState::sync_hidden_decks(const std::vector<int>& deck_top_first,
                                     const std::vector<int>& event_top_first) {
  const int dsz = static_cast<int>(deck_top_first.size());
  if (dsz != data.deck_size) {
    throw std::invalid_argument("seasalt sync_hidden_decks: deck size mismatch");
  }
  for (int i = 0; i < dsz; ++i) {
    data.deck[at(dsz - 1 - i)] = static_cast<std::int8_t>(deck_top_first[at(i)]);
  }
  if (!event_top_first.empty()) {
    const int esz = static_cast<int>(event_top_first.size());
    if (esz != data.event_deck_size) {
      throw std::invalid_argument("seasalt sync_hidden_decks: event deck size mismatch");
    }
    for (int i = 0; i < esz; ++i) {
      data.event_deck[at(esz - 1 - i)] = static_cast<std::int8_t>(event_top_first[at(i)]);
    }
  }
}

StateHash64 SeaSaltState::state_hash() const {
  Hasher h;
  for (int p = 0; p < kNumPlayers; ++p) h.add(state_hash_for_perspective(p));
  return h.finalize();
}

void SeaSaltState::hash_field_slot(Hasher& h, viz::FieldId fid,
                                   const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kFCurrentPlayer: h.add(d.current_player); return;
    case kFWinner: h.add(d.winner + 2); return;
    case kFTerminal: h.add(static_cast<int>(d.terminal)); return;
    case kFPly: h.add(d.ply); return;
    case kFRound: h.add(d.round); return;
    case kFPhase: h.add(static_cast<int>(d.phase)); return;
    case kFTurnPlayer: h.add(static_cast<int>(d.turn_player)); return;
    case kFCaller: h.add(static_cast<int>(d.caller) + 2); return;
    case kFAnnouncement: h.add(static_cast<int>(d.announcement)); return;
    case kFPendingEffect: h.add(static_cast<int>(d.pending_effect)); return;
    case kFPendingEndAction: h.add(static_cast<int>(d.pending_end_action)); return;
    case kFPendingPile: h.add(static_cast<int>(d.pending_pile) + 2); return;
    case kFPendingPilesMask: h.add(static_cast<int>(d.pending_piles_mask)); return;
    case kFPendingDrawnCount: h.add(static_cast<int>(d.pending_drawn_count)); return;
    case kFScores: h.add(d.scores[at(idx[0])]); return;
    case kFLastRoundScores: h.add(d.last_round_scores[at(idx[0])]); return;
    case kFCumScoreBreakdown:
      h.add(d.cum_score_breakdown[at(idx[0])][at(idx[1])]);
      return;
    case kFTableEvent: h.add(static_cast<int>(d.table_event)); return;
    case kFPlayerEvent: h.add(static_cast<int>(d.player_event[at(idx[0])])); return;
    case kFEventDeckSize: h.add(static_cast<int>(d.event_deck_size)); return;
    case kFEventDiscardMask: h.add(d.event_discard_mask); return;
    case kFieldExtraSalt: h.add(static_cast<int>(d.extra_salt)); return;
    case kFieldExtraPepper: h.add(static_cast<int>(d.extra_pepper)); return;
    case kFieldBgaRules: h.add(static_cast<int>(d.bga_rules)); return;
    case kFDeckSize: h.add(static_cast<int>(d.deck_size)); return;
    case kFDiscardSize: h.add(static_cast<int>(d.discard_size[at(idx[0])])); return;
    case kFDiscardTop: h.add(static_cast<int>(d.discard_top[at(idx[0])]) + 2); return;
    case kFHandSize: h.add(static_cast<int>(d.hand_size[at(idx[0])])); return;
    case kFHasShield: h.add(static_cast<int>(d.has_shield[at(idx[0])])); return;
    case kFStunned: h.add(static_cast<int>(d.stunned[at(idx[0])])); return;
    case kFRevealed: h.add(static_cast<int>(d.revealed[at(idx[0])])); return;
    case kFPlayedDuoCounts: h.add(static_cast<int>(d.played_duo_counts[at(idx[0])][at(idx[1])])); return;
    case kFPlayedTrioCardCounts:
      h.add(static_cast<int>(d.played_trio_card_counts[at(idx[0])][at(idx[1])]));
      return;
    case kFPlayedTrioCount: h.add(static_cast<int>(d.played_trio_count[at(idx[0])])); return;
    case kFHandCounts: h.add(static_cast<int>(d.hand_counts[at(idx[0])][at(idx[1])])); return;
    case kFDrawnCounts: h.add(static_cast<int>(d.drawn_counts[at(idx[0])][at(idx[1])])); return;
    case kFPeekedOppHand:
      h.add(static_cast<int>(d.peeked_opp_hand[at(idx[0])][at(idx[1])]));
      return;
    case kFPrivatePendingArch: h.add(static_cast<int>(d.private_pending_arch[at(idx[0])]) + 2); return;
    case kFShieldArch: h.add(static_cast<int>(d.shield_arch[at(idx[0])]) + 2); return;
    case kFDiscardBuriedCounts:
      h.add(static_cast<int>(d.discard_buried_counts[at(idx[0])][at(idx[1])]));
      return;
    case kFDiscardPile: h.add(static_cast<int>(d.discard_pile[at(idx[0])][at(idx[1])]) + 2); return;
    case kFDeck: h.add(static_cast<int>(d.deck[at(idx[0])]) + 2); return;
    case kFEventDeck: h.add(static_cast<int>(d.event_deck[at(idx[0])]) + 2); return;
  }
}

void SeaSaltState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  auto& d = data;
  switch (fid) {
    case kFHandCounts: d.hand_counts[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFDrawnCounts: d.drawn_counts[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFPeekedOppHand: d.peeked_opp_hand[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFPrivatePendingArch: d.private_pending_arch[at(idx[0])] = kPlaceholderInt8; return;
    case kFShieldArch: d.shield_arch[at(idx[0])] = kPlaceholderInt8; return;
    case kFDiscardBuriedCounts:
      d.discard_buried_counts[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kFDiscardPile: d.discard_pile[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFDeck: d.deck[at(idx[0])] = kPlaceholderInt8; return;
    case kFEventDeck: d.event_deck[at(idx[0])] = kPlaceholderInt8; return;
    default: return;
  }
}

std::any SeaSaltState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kFCurrentPlayer: return std::any(d.current_player);
    case kFWinner: return std::any(d.winner);
    case kFTerminal: return std::any(static_cast<int>(d.terminal));
    case kFPly: return std::any(d.ply);
    case kFRound: return std::any(d.round);
    case kFPhase: return std::any(static_cast<int>(d.phase));
    case kFTurnPlayer: return std::any(static_cast<int>(d.turn_player));
    case kFCaller: return std::any(static_cast<int>(d.caller));
    case kFAnnouncement: return std::any(static_cast<int>(d.announcement));
    case kFPendingEffect: return std::any(static_cast<int>(d.pending_effect));
    case kFPendingEndAction: return std::any(static_cast<int>(d.pending_end_action));
    case kFPendingPile: return std::any(static_cast<int>(d.pending_pile));
    case kFPendingPilesMask: return std::any(static_cast<int>(d.pending_piles_mask));
    case kFPendingDrawnCount: return std::any(static_cast<int>(d.pending_drawn_count));
    case kFScores: return std::any(d.scores[at(idx[0])]);
    case kFLastRoundScores: return std::any(d.last_round_scores[at(idx[0])]);
    case kFCumScoreBreakdown: return std::any(d.cum_score_breakdown[at(idx[0])][at(idx[1])]);
    case kFTableEvent: return std::any(static_cast<int>(d.table_event));
    case kFPlayerEvent: return std::any(static_cast<int>(d.player_event[at(idx[0])]));
    case kFEventDeckSize: return std::any(static_cast<int>(d.event_deck_size));
    case kFEventDiscardMask: return std::any(d.event_discard_mask);
    case kFieldExtraSalt: return std::any(static_cast<int>(d.extra_salt));
    case kFieldExtraPepper: return std::any(static_cast<int>(d.extra_pepper));
    case kFieldBgaRules: return std::any(static_cast<int>(d.bga_rules));
    case kFDeckSize: return std::any(static_cast<int>(d.deck_size));
    case kFDiscardSize: return std::any(static_cast<int>(d.discard_size[at(idx[0])]));
    case kFDiscardTop: return std::any(static_cast<int>(d.discard_top[at(idx[0])]));
    case kFHandSize: return std::any(static_cast<int>(d.hand_size[at(idx[0])]));
    case kFHasShield: return std::any(static_cast<int>(d.has_shield[at(idx[0])]));
    case kFStunned: return std::any(static_cast<int>(d.stunned[at(idx[0])]));
    case kFRevealed: return std::any(static_cast<int>(d.revealed[at(idx[0])]));
    case kFPlayedDuoCounts: return std::any(static_cast<int>(d.played_duo_counts[at(idx[0])][at(idx[1])]));
    case kFPlayedTrioCardCounts:
      return std::any(static_cast<int>(d.played_trio_card_counts[at(idx[0])][at(idx[1])]));
    case kFPlayedTrioCount: return std::any(static_cast<int>(d.played_trio_count[at(idx[0])]));
    case kFHandCounts: return std::any(static_cast<int>(d.hand_counts[at(idx[0])][at(idx[1])]));
    case kFDrawnCounts: return std::any(static_cast<int>(d.drawn_counts[at(idx[0])][at(idx[1])]));
    case kFPeekedOppHand:
      return std::any(static_cast<int>(d.peeked_opp_hand[at(idx[0])][at(idx[1])]));
    case kFPrivatePendingArch: return std::any(static_cast<int>(d.private_pending_arch[at(idx[0])]));
    case kFShieldArch: return std::any(static_cast<int>(d.shield_arch[at(idx[0])]));
    case kFDiscardBuriedCounts:
      return std::any(static_cast<int>(d.discard_buried_counts[at(idx[0])][at(idx[1])]));
    case kFDiscardPile: return std::any(static_cast<int>(d.discard_pile[at(idx[0])][at(idx[1])]));
    case kFDeck: return std::any(static_cast<int>(d.deck[at(idx[0])]));
    case kFEventDeck: return std::any(static_cast<int>(d.event_deck[at(idx[0])]));
  }
  throw std::out_of_range("seasalt read_field_slot: unknown fid");
}

void SeaSaltState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx,
                                    const std::any& value) {
  auto& d = data;
  const int v = std::any_cast<int>(value);
  switch (fid) {
    case kFCurrentPlayer: d.current_player = v; return;
    case kFWinner: d.winner = v; return;
    case kFTerminal: d.terminal = static_cast<std::int8_t>(v); return;
    case kFPly: d.ply = v; return;
    case kFRound: d.round = v; return;
    case kFPhase: d.phase = static_cast<std::int8_t>(v); return;
    case kFTurnPlayer: d.turn_player = static_cast<std::int8_t>(v); return;
    case kFCaller: d.caller = static_cast<std::int8_t>(v); return;
    case kFAnnouncement: d.announcement = static_cast<std::int8_t>(v); return;
    case kFPendingEffect: d.pending_effect = static_cast<std::int8_t>(v); return;
    case kFPendingEndAction: d.pending_end_action = static_cast<std::int8_t>(v); return;
    case kFPendingPile: d.pending_pile = static_cast<std::int8_t>(v); return;
    case kFPendingPilesMask: d.pending_piles_mask = static_cast<std::int8_t>(v); return;
    case kFPendingDrawnCount: d.pending_drawn_count = static_cast<std::int8_t>(v); return;
    case kFScores: d.scores[at(idx[0])] = v; return;
    case kFLastRoundScores: d.last_round_scores[at(idx[0])] = v; return;
    case kFCumScoreBreakdown: d.cum_score_breakdown[at(idx[0])][at(idx[1])] = v; return;
    case kFTableEvent: d.table_event = static_cast<std::int8_t>(v); return;
    case kFPlayerEvent: d.player_event[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFEventDeckSize: d.event_deck_size = static_cast<std::int8_t>(v); return;
    case kFEventDiscardMask: d.event_discard_mask = v; return;
    case kFieldExtraSalt: d.extra_salt = static_cast<std::int8_t>(v); return;
    case kFieldExtraPepper: d.extra_pepper = static_cast<std::int8_t>(v); return;
    case kFieldBgaRules: d.bga_rules = static_cast<std::int8_t>(v); return;
    case kFDeckSize: d.deck_size = static_cast<std::int8_t>(v); return;
    case kFDiscardSize: d.discard_size[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFDiscardTop: d.discard_top[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFHandSize: d.hand_size[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFHasShield: d.has_shield[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFStunned: d.stunned[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFRevealed: d.revealed[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFPlayedDuoCounts:
      d.played_duo_counts[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v);
      return;
    case kFPlayedTrioCardCounts:
      d.played_trio_card_counts[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v);
      return;
    case kFPlayedTrioCount: d.played_trio_count[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFHandCounts: d.hand_counts[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFDrawnCounts: d.drawn_counts[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFPeekedOppHand:
      d.peeked_opp_hand[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v);
      return;
    case kFPrivatePendingArch: d.private_pending_arch[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFShieldArch: d.shield_arch[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFDiscardBuriedCounts:
      d.discard_buried_counts[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v);
      return;
    case kFDiscardPile: d.discard_pile[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFDeck: d.deck[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFEventDeck: d.event_deck[at(idx[0])] = static_cast<std::int8_t>(v); return;
  }
  throw std::out_of_range("seasalt write_field_slot: unknown fid");
}

}  // namespace board_ai::seasalt
