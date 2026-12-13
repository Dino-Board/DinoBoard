#include "ttr_state.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::tickettoride {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

enum : viz::FieldId {
  kFCurrentPlayer = 0,
  kFWinner,
  kFTerminal,
  kFPly,
  kFPhase,
  kFFirstPlayer,
  kFActsMask,
  kFPendingRoute,
  kFPendingTicketCount,
  kFFinalTurnsLeft,
  kFConsecutivePasses,
  kFRouteOwner,
  kFFaceUpCounts,
  kFDiscardCounts,
  kFTrainDeckSize,
  kFTicketDeckSize,
  kFTrainsLeft,
  kFRouteVp,
  kFFinalVp,
  kFTicketVp,
  kFLongestBonusVp,
  kFHandCount,
  kFTicketCount,
  kFPendingCommits,
  kFHandCounts,
  kFOfferedTickets,
  kFPlayerTickets,
  kFBuriedAbove,
  kFTrainDeck,
  kFTicketDeck,
};

void reshuffle_discard_into_deck(TicketToRideData& d, std::mt19937_64& rng) {
  int n = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    const int cnt = d.discard_counts[at(c)];
    for (int k = 0; k < cnt; ++k) {
      d.train_deck[at(n++)] = static_cast<std::int8_t>(c);
    }
    d.discard_counts[at(c)] = 0;
  }
  for (int i = n; i < kTrainDeckSize; ++i) d.train_deck[at(i)] = -1;
  for (int i = n - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(d.train_deck[at(i)], d.train_deck[at(j)]);
  }
  d.train_deck_size = static_cast<std::int8_t>(n);
}

int count_available_non_wild(const TicketToRideData& d) {
  int non_wild = 0;
  for (int c = 0; c < kNumColors; ++c) {
    non_wild += d.face_up_counts[at(c)] + d.discard_counts[at(c)];
  }
  for (int i = 0; i < d.train_deck_size; ++i) {
    const int c = d.train_deck[at(i)];
    if (c >= 0 && c < kNumColors) ++non_wild;
  }
  return non_wild;
}

}  // namespace

int draw_one_train_card(TicketToRideData& d, std::mt19937_64& rng) {
  if (d.train_deck_size == 0) {
    if (d.discard_total() == 0) return -1;
    reshuffle_discard_into_deck(d, rng);
  }
  if (d.train_deck_size <= 0) return -1;
  const int idx = --d.train_deck_size;
  const int card = d.train_deck[at(idx)];
  d.train_deck[at(idx)] = -1;
  return card;
}

void refill_face_up(TicketToRideData& d, std::mt19937_64& rng) {
  constexpr int kMaxResets = 24;
  for (int attempt = 0; attempt <= kMaxResets; ++attempt) {
    while (d.face_up_total() < kNumFaceUp) {
      const int c = draw_one_train_card(d, rng);
      if (c < 0) break;
      d.face_up_counts[at(c)] += 1;
    }
    if (d.face_up_counts[kColorWild] < 3) return;
    // Three-Locomotive rule: discard all face-up cards and deal 5 new ones,
    // unless fewer than 3 non-wild cards exist across face-up + deck + discard
    // (official FAQ infinite-loop safeguard).
    if (count_available_non_wild(d) < 3) return;
    if (attempt == kMaxResets) return;
    for (int c = 0; c < kNumCardTypes; ++c) {
      d.discard_counts[at(c)] += d.face_up_counts[at(c)];
      d.face_up_counts[at(c)] = 0;
    }
  }
}

TicketToRideState::TicketToRideState() { reset_with_seed(1); }

const viz::VisibilitySchema& TicketToRideState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;

    // 0..10: public control & phase
    viz::declare_field(sc, "current_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "terminal", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "ply", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "first_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "acts_mask", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "pending_route", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pending_ticket_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "final_turns_left", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "consecutive_passes", viz::all_public({}, kNumPlayers));

    // 11..15: public board & supply
    viz::declare_field(sc, "route_owner", viz::all_public({kNumRoutes}, kNumPlayers));
    viz::declare_field(sc, "face_up_counts", viz::all_public({kNumCardTypes}, kNumPlayers));
    viz::declare_field(sc, "discard_counts", viz::all_public({kNumCardTypes}, kNumPlayers));
    viz::declare_field(sc, "train_deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "ticket_deck_size", viz::all_public({}, kNumPlayers));

    // 16..22: public player summaries
    viz::declare_field(sc, "trains_left", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "route_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "final_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "ticket_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "longest_bonus_vp", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "hand_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "ticket_count", viz::all_public({kNumPlayers}, kNumPlayers));

    // 23..27: owner-only private state
    viz::declare_field(sc, "pending_commits",
                       viz::owner_only_first_axis({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "hand_counts",
                       viz::owner_only_first_axis({kNumPlayers, kNumCardTypes}, kNumPlayers));
    viz::declare_field(sc, "offered_tickets",
                       viz::owner_only_first_axis({kNumPlayers, 3}, kNumPlayers));
    viz::declare_field(sc, "player_tickets",
                       viz::owner_only_first_axis({kNumPlayers, kNumTickets}, kNumPlayers));
    viz::declare_field(sc, "buried_above",
                       viz::owner_only_first_axis({kNumPlayers, kNumTickets}, kNumPlayers));

    // 28..29: all-hidden decks
    viz::declare_field(sc, "train_deck", viz::all_hidden({kTrainDeckSize}, kNumPlayers));
    viz::declare_field(sc, "ticket_deck", viz::all_hidden({kNumTickets}, kNumPlayers));

    return sc;
  }();
  return s;
}

void TicketToRideState::reset_from_setup(
    const std::array<std::int8_t, kTrainDeckSize>& train_deck_order,
    const std::array<std::int8_t, kNumTickets>& ticket_deck_order,
    int forced_first_player, std::uint64_t reshuffle_seed) {
  IGameState::reset_step_count_base();

  TicketToRideData d{};
  d.current_player = 0;
  d.winner = -1;
  d.terminal = 0;
  d.ply = 0;
  d.phase = kPhaseInitTickets;
  d.first_player = -1;
  d.acts_mask = {1, 1};
  d.pending_route = -1;
  d.pending_ticket_count = 0;
  d.final_turns_left = -1;
  d.consecutive_passes = 0;
  d.route_owner.fill(-1);
  d.face_up_counts.fill(0);
  d.discard_counts.fill(0);
  d.trains_left = {kInitialTrains, kInitialTrains};
  d.route_vp = {0, 0};
  d.final_vp = {0, 0};
  d.ticket_vp = {0, 0};
  d.longest_bonus_vp = {0, 0};
  d.hand_count = {0, 0};
  d.ticket_count = {0, 0};
  d.pending_commits = {0, 0};
  for (int p = 0; p < kNumPlayers; ++p) {
    d.hand_counts[at(p)].fill(0);
    d.offered_tickets[at(p)].fill(-1);
    d.player_tickets[at(p)].fill(0);
    d.buried_above[at(p)].fill(-1);
  }
  d.train_deck = train_deck_order;
  d.train_deck_size = kTrainDeckSize;
  d.ticket_deck = ticket_deck_order;
  d.ticket_deck_size = kNumTickets;
  d.forced_first_player = static_cast<std::int8_t>(forced_first_player);

  std::mt19937_64 rng;
  rng.seed(reshuffle_seed);

  // Deal 4 train cards to each player (popped from top of train_deck).
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kInitialHandSize; ++k) {
      const int c = draw_one_train_card(d, rng);
      if (c < 0 || c >= kNumCardTypes) {
        throw std::logic_error("tickettoride setup: invalid train card in deck");
      }
      d.hand_counts[at(p)][at(c)] += 1;
    }
    d.hand_count[at(p)] = kInitialHandSize;
  }

  // Flip 5 face-up train cards (applying Three-Locomotive reset if needed).
  refill_face_up(d, rng);

  // Deal 3 initial destination tickets to each player (sorted ascending for canonical display).
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kInitialTicketsDealt; ++k) {
      const int idx = --d.ticket_deck_size;
      const int tid = d.ticket_deck[at(idx)];
      d.ticket_deck[at(idx)] = -1;
      if (tid < 0 || tid >= kNumTickets) {
        throw std::logic_error("tickettoride setup: invalid ticket id in deck");
      }
      d.offered_tickets[at(p)][at(k)] = static_cast<std::int8_t>(tid);
    }
    std::sort(d.offered_tickets[at(p)].begin(), d.offered_tickets[at(p)].end());
  }

  data = d;
  viz::init_viz(*this, schema());
}

void TicketToRideState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  std::mt19937_64 rng;
  rng.seed(seed);
  auto fy_shuffle = [&rng](auto& arr) {
    for (int i = static_cast<int>(arr.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(arr[at(i)], arr[at(j)]);
    }
  };
  std::array<std::int8_t, kTrainDeckSize> tdeck{};
  int pos = 0;
  for (int c = 0; c < kNumCardTypes; ++c) {
    for (int k = 0; k < kTotalCardsPerType[at(c)]; ++k) {
      tdeck[at(pos++)] = static_cast<std::int8_t>(c);
    }
  }
  fy_shuffle(tdeck);

  std::array<std::int8_t, kNumTickets> ddeck{};
  for (int t = 0; t < kNumTickets; ++t) ddeck[at(t)] = static_cast<std::int8_t>(t);
  fy_shuffle(ddeck);

  const std::uint64_t refill_seed = rng();
  reset_from_setup(tdeck, ddeck, -1, refill_seed);
}

StateHash64 TicketToRideState::state_hash() const {
  return state_hash_for_perspective(current_player());
}

void TicketToRideState::hash_field_slot(Hasher& h, viz::FieldId fid,
                                        const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kFCurrentPlayer: h.add(d.current_player); return;
    case kFWinner: h.add(d.winner + 2); return;
    case kFTerminal: h.add(static_cast<int>(d.terminal)); return;
    case kFPly: h.add(d.ply); return;
    case kFPhase: h.add(static_cast<int>(d.phase)); return;
    case kFFirstPlayer: h.add(static_cast<int>(d.first_player) + 2); return;
    case kFActsMask: h.add(static_cast<int>(d.acts_mask[at(idx[0])])); return;
    case kFPendingRoute: h.add(static_cast<int>(d.pending_route) + 2); return;
    case kFPendingTicketCount: h.add(static_cast<int>(d.pending_ticket_count)); return;
    case kFFinalTurnsLeft: h.add(static_cast<int>(d.final_turns_left) + 2); return;
    case kFConsecutivePasses: h.add(static_cast<int>(d.consecutive_passes)); return;
    case kFRouteOwner: h.add(static_cast<int>(d.route_owner[at(idx[0])]) + 2); return;
    case kFFaceUpCounts: h.add(static_cast<int>(d.face_up_counts[at(idx[0])])); return;
    case kFDiscardCounts: h.add(static_cast<int>(d.discard_counts[at(idx[0])])); return;
    case kFTrainDeckSize: h.add(static_cast<int>(d.train_deck_size)); return;
    case kFTicketDeckSize: h.add(static_cast<int>(d.ticket_deck_size)); return;
    case kFTrainsLeft: h.add(static_cast<int>(d.trains_left[at(idx[0])])); return;
    case kFRouteVp: h.add(d.route_vp[at(idx[0])] + 1000); return;
    case kFFinalVp: h.add(d.final_vp[at(idx[0])] + 1000); return;
    case kFTicketVp: h.add(d.ticket_vp[at(idx[0])] + 1000); return;
    case kFLongestBonusVp: h.add(d.longest_bonus_vp[at(idx[0])]); return;
    case kFHandCount: h.add(static_cast<int>(d.hand_count[at(idx[0])])); return;
    case kFTicketCount: h.add(static_cast<int>(d.ticket_count[at(idx[0])])); return;
    case kFPendingCommits: h.add(static_cast<int>(d.pending_commits[at(idx[0])])); return;
    case kFHandCounts: h.add(static_cast<int>(d.hand_counts[at(idx[0])][at(idx[1])])); return;
    case kFOfferedTickets: h.add(static_cast<int>(d.offered_tickets[at(idx[0])][at(idx[1])]) + 2); return;
    case kFPlayerTickets: h.add(static_cast<int>(d.player_tickets[at(idx[0])][at(idx[1])])); return;
    case kFBuriedAbove: h.add(static_cast<int>(d.buried_above[at(idx[0])][at(idx[1])]) + 2); return;
    case kFTrainDeck: h.add(static_cast<int>(d.train_deck[at(idx[0])]) + 2); return;
    case kFTicketDeck: h.add(static_cast<int>(d.ticket_deck[at(idx[0])]) + 2); return;
  }
}

void TicketToRideState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                                        int perspective) const {
  const auto& d = data;
  const std::size_t p_off = static_cast<std::size_t>(perspective);
  const std::size_t nv = static_cast<std::size_t>(v.viewer_count());

  switch (fid) {
    case kFRouteOwner: {
      for (int i = 0; i < kNumRoutes; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        if (v.data[at(i) * nv + p_off]) {
          h.add(static_cast<int>(d.route_owner[at(i)]) + 2);
        } else {
          h.combine(kHiddenHashSentinel);
        }
      }
      return;
    }
    case kFHandCounts: {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumCardTypes; ++c) {
          const std::size_t slot = static_cast<std::size_t>(p * kNumCardTypes + c);
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(c);
          if (v.data[slot * nv + p_off]) {
            h.add(static_cast<int>(d.hand_counts[at(p)][at(c)]));
          } else {
            h.combine(kHiddenHashSentinel);
          }
        }
      }
      return;
    }
    case kFPlayerTickets: {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int t = 0; t < kNumTickets; ++t) {
          const std::size_t slot = static_cast<std::size_t>(p * kNumTickets + t);
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(t);
          if (v.data[slot * nv + p_off]) {
            h.add(static_cast<int>(d.player_tickets[at(p)][at(t)]));
          } else {
            h.combine(kHiddenHashSentinel);
          }
        }
      }
      return;
    }
    case kFBuriedAbove: {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int t = 0; t < kNumTickets; ++t) {
          const std::size_t slot = static_cast<std::size_t>(p * kNumTickets + t);
          h.add(static_cast<std::size_t>(fid));
          h.add(p);
          h.add(t);
          if (v.data[slot * nv + p_off]) {
            h.add(static_cast<int>(d.buried_above[at(p)][at(t)]) + 2);
          } else {
            h.combine(kHiddenHashSentinel);
          }
        }
      }
      return;
    }
    case kFTrainDeck: {
      for (int i = 0; i < kTrainDeckSize; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        if (v.data[at(i) * nv + p_off]) {
          h.add(static_cast<int>(d.train_deck[at(i)]) + 2);
        } else {
          h.combine(kHiddenHashSentinel);
        }
      }
      return;
    }
    case kFTicketDeck: {
      for (int i = 0; i < kNumTickets; ++i) {
        h.add(static_cast<std::size_t>(fid));
        h.add(i);
        if (v.data[at(i) * nv + p_off]) {
          h.add(static_cast<int>(d.ticket_deck[at(i)]) + 2);
        } else {
          h.combine(kHiddenHashSentinel);
        }
      }
      return;
    }
    default:
      IGameState::hash_field_bulk(h, fid, v, perspective);
      return;
  }
}

void TicketToRideState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  auto& d = data;
  switch (fid) {
    case kFPendingCommits:
      d.pending_commits[at(idx[0])] = kPlaceholderInt8;
      return;
    case kFHandCounts:
      d.hand_counts[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kFOfferedTickets:
      d.offered_tickets[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kFPlayerTickets:
      d.player_tickets[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kFBuriedAbove:
      d.buried_above[at(idx[0])][at(idx[1])] = kPlaceholderInt8;
      return;
    case kFTrainDeck:
      d.train_deck[at(idx[0])] = kPlaceholderInt8;
      return;
    case kFTicketDeck:
      d.ticket_deck[at(idx[0])] = kPlaceholderInt8;
      return;
    default:
      return;
  }
}

void TicketToRideState::mask_field_bulk(viz::FieldId fid, const viz::VizTensor& v,
                                        int perspective) {
  auto& d = data;
  const std::size_t p_off = static_cast<std::size_t>(perspective);
  const std::size_t nv = static_cast<std::size_t>(v.viewer_count());

  switch (fid) {
    case kFTrainDeck: {
      for (int i = 0; i < kTrainDeckSize; ++i) {
        if (!v.data[at(i) * nv + p_off]) d.train_deck[at(i)] = kPlaceholderInt8;
      }
      return;
    }
    case kFTicketDeck: {
      for (int i = 0; i < kNumTickets; ++i) {
        if (!v.data[at(i) * nv + p_off]) d.ticket_deck[at(i)] = kPlaceholderInt8;
      }
      return;
    }
    case kFPlayerTickets: {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int t = 0; t < kNumTickets; ++t) {
          const std::size_t slot = static_cast<std::size_t>(p * kNumTickets + t);
          if (!v.data[slot * nv + p_off]) d.player_tickets[at(p)][at(t)] = kPlaceholderInt8;
        }
      }
      return;
    }
    case kFBuriedAbove: {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int t = 0; t < kNumTickets; ++t) {
          const std::size_t slot = static_cast<std::size_t>(p * kNumTickets + t);
          if (!v.data[slot * nv + p_off]) d.buried_above[at(p)][at(t)] = kPlaceholderInt8;
        }
      }
      return;
    }
    case kFHandCounts: {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumCardTypes; ++c) {
          const std::size_t slot = static_cast<std::size_t>(p * kNumCardTypes + c);
          if (!v.data[slot * nv + p_off]) d.hand_counts[at(p)][at(c)] = kPlaceholderInt8;
        }
      }
      return;
    }
    default:
      IGameState::mask_field_bulk(fid, v, perspective);
      return;
  }
}

std::any TicketToRideState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kFCurrentPlayer: return std::any(d.current_player);
    case kFWinner: return std::any(d.winner);
    case kFTerminal: return std::any(static_cast<int>(d.terminal));
    case kFPly: return std::any(d.ply);
    case kFPhase: return std::any(static_cast<int>(d.phase));
    case kFFirstPlayer: return std::any(static_cast<int>(d.first_player));
    case kFActsMask: return std::any(static_cast<int>(d.acts_mask[at(idx[0])]));
    case kFPendingRoute: return std::any(static_cast<int>(d.pending_route));
    case kFPendingTicketCount: return std::any(static_cast<int>(d.pending_ticket_count));
    case kFFinalTurnsLeft: return std::any(static_cast<int>(d.final_turns_left));
    case kFConsecutivePasses: return std::any(static_cast<int>(d.consecutive_passes));
    case kFRouteOwner: return std::any(static_cast<int>(d.route_owner[at(idx[0])]));
    case kFFaceUpCounts: return std::any(static_cast<int>(d.face_up_counts[at(idx[0])]));
    case kFDiscardCounts: return std::any(static_cast<int>(d.discard_counts[at(idx[0])]));
    case kFTrainDeckSize: return std::any(static_cast<int>(d.train_deck_size));
    case kFTicketDeckSize: return std::any(static_cast<int>(d.ticket_deck_size));
    case kFTrainsLeft: return std::any(static_cast<int>(d.trains_left[at(idx[0])]));
    case kFRouteVp: return std::any(d.route_vp[at(idx[0])]);
    case kFFinalVp: return std::any(d.final_vp[at(idx[0])]);
    case kFTicketVp: return std::any(d.ticket_vp[at(idx[0])]);
    case kFLongestBonusVp: return std::any(d.longest_bonus_vp[at(idx[0])]);
    case kFHandCount: return std::any(static_cast<int>(d.hand_count[at(idx[0])]));
    case kFTicketCount: return std::any(static_cast<int>(d.ticket_count[at(idx[0])]));
    case kFPendingCommits: return std::any(static_cast<int>(d.pending_commits[at(idx[0])]));
    case kFHandCounts: return std::any(static_cast<int>(d.hand_counts[at(idx[0])][at(idx[1])]));
    case kFOfferedTickets: return std::any(static_cast<int>(d.offered_tickets[at(idx[0])][at(idx[1])]));
    case kFPlayerTickets: return std::any(static_cast<int>(d.player_tickets[at(idx[0])][at(idx[1])]));
    case kFBuriedAbove: return std::any(static_cast<int>(d.buried_above[at(idx[0])][at(idx[1])]));
    case kFTrainDeck: return std::any(static_cast<int>(d.train_deck[at(idx[0])]));
    case kFTicketDeck: return std::any(static_cast<int>(d.ticket_deck[at(idx[0])]));
  }
  return {};
}

void TicketToRideState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx,
                                         const std::any& value) {
  auto& d = data;
  const int v = std::any_cast<int>(value);
  switch (fid) {
    case kFCurrentPlayer: d.current_player = v; return;
    case kFWinner: d.winner = v; return;
    case kFTerminal: d.terminal = static_cast<std::int8_t>(v); return;
    case kFPly: d.ply = v; return;
    case kFPhase: d.phase = static_cast<std::int8_t>(v); return;
    case kFFirstPlayer: d.first_player = static_cast<std::int8_t>(v); return;
    case kFActsMask: d.acts_mask[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFPendingRoute: d.pending_route = static_cast<std::int8_t>(v); return;
    case kFPendingTicketCount: d.pending_ticket_count = static_cast<std::int8_t>(v); return;
    case kFFinalTurnsLeft: d.final_turns_left = static_cast<std::int8_t>(v); return;
    case kFConsecutivePasses: d.consecutive_passes = static_cast<std::int8_t>(v); return;
    case kFRouteOwner: d.route_owner[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFFaceUpCounts: d.face_up_counts[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFDiscardCounts: d.discard_counts[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFTrainDeckSize: d.train_deck_size = static_cast<std::int8_t>(v); return;
    case kFTicketDeckSize: d.ticket_deck_size = static_cast<std::int8_t>(v); return;
    case kFTrainsLeft: d.trains_left[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFRouteVp: d.route_vp[at(idx[0])] = v; return;
    case kFFinalVp: d.final_vp[at(idx[0])] = v; return;
    case kFTicketVp: d.ticket_vp[at(idx[0])] = v; return;
    case kFLongestBonusVp: d.longest_bonus_vp[at(idx[0])] = v; return;
    case kFHandCount: d.hand_count[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFTicketCount: d.ticket_count[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFPendingCommits: d.pending_commits[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFHandCounts: d.hand_counts[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFOfferedTickets: d.offered_tickets[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFPlayerTickets: d.player_tickets[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFBuriedAbove: d.buried_above[at(idx[0])][at(idx[1])] = static_cast<std::int8_t>(v); return;
    case kFTrainDeck: d.train_deck[at(idx[0])] = static_cast<std::int8_t>(v); return;
    case kFTicketDeck: d.ticket_deck[at(idx[0])] = static_cast<std::int8_t>(v); return;
  }
}

}  // namespace board_ai::tickettoride
