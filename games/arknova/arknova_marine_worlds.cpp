// Marine Worlds expansion rules and choice frames:
//   - 2-player Asymmetric Action Card draft (setup_draft)
//   - Reputation 15 bonus tile choice (rep_bonus_tile)
//   - Reef Dweller triggers & Symbiosis (ab_reef, ab_symbiosis)
//   - Trade, Glide, Scuba Dive, Monkey Gang / 4th University deck search (ab_trade, ab_glide*, ab_scuba)
//   - Marine Research Expedition (S270), Horse Whisperer (S275), Conference on Australia (S269),
//     Reconstruction (S280) (ab_expedition, ab_search_pet, ab_increase_size, ab_recon_*)
//   - Asymmetric Action Card bonus frames (act_animals_bonus, act_sponsors_bonus, act_cards_clever,
//     act_build_extra)
//   - Gray one-time bonus tiles, Management Plans (P134..P139), MW card overrides (S250, P131, F001..)

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

#include "arknova_internal.h"

namespace board_ai::arknova {

int effective_capacity(const Player& pl, const Building& b) {
  int base = b.size;
  if (b.kind == BuildingKind::kEnclosure && b.size == 3 && sr::has(pl, 272)) {
    // S272 Expansion Area: any 3-space enclosure touching >= 1 border cell counts as size 5.
    for (int c = 0; c < kMapCells; ++c) {
      if ((b.cells >> c & 1) && map_cell(c).border) {
        base = 5;
        break;
      }
    }
  }
  return base + b.extra_size;
}

int action_variant(const State& s, int p, int action) {
  if (!s.marine_worlds) return 0;
  if (s.borrowed_action >= 0 && s.borrowed_action == action) {
    return s.players[1 - p].action_variant[action];
  }
  return s.players[p].action_variant[action];
}

namespace mw {

namespace {

// Frame data offsets for Marine Worlds frames.
constexpr int kDraftPhase = 0;  // 0 = round 1 pick, 1 = round 2 pick, 2 = keep 2 of 3
constexpr int kTradeSponsorsSide2 = 0;
constexpr int kGlideLeft = 0, kGlidePending = 1;
constexpr int kSymbiosisSelf = 0;
constexpr int kReconCount = 0;  // ab_recon_remove: removed count (0..3)
// ab_recon_place: d[0]=n_left, d[1]=free_pav_done, d[2]=free_kiosk_done,
//                 d[3 + 5*i + {0:kind, 1:size, 2:occupied, 3:used, 4:name}]
constexpr int kReconPlaceN = 0, kReconFreePav = 1, kReconFreeKiosk = 2, kReconEntries = 3;
constexpr int kReconStride = 5;
constexpr int kSponBonusVariant = 0, kSponBonusSide2 = 1, kSponBonusStage = 2;  // stage: 0=pre, 1=post, 2=break
constexpr int kBuildExtraKind = 0, kBuildExtraCost = 1;

void push_free_kiosk_or_pavilion(State& s, int p, int count) {
  for (int i = 0; i < count; ++i) {
    int fi = push(s, FrameKind::free_build, p);
    Frame& f = frame(s, fi);
    f.d[fd::free_build_n] = 2;
    f.d[fd::free_build_kinds + 0] = static_cast<std::int16_t>(BuildingKind::kKiosk);
    f.d[fd::free_build_kinds + 1] = 1;
    f.d[fd::free_build_kinds + 2] = static_cast<std::int16_t>(BuildingKind::kPavilion);
    f.d[fd::free_build_kinds + 3] = 1;
  }
}

void push_free_kiosk(State& s, int p) {
  int fi = push(s, FrameKind::free_build, p);
  Frame& f = frame(s, fi);
  f.d[fd::free_build_n] = 1;
  f.d[fd::free_build_kinds + 0] = static_cast<std::int16_t>(BuildingKind::kKiosk);
  f.d[fd::free_build_kinds + 1] = 1;
}

void push_free_pavilion(State& s, int p) {
  int fi = push(s, FrameKind::free_build, p);
  Frame& f = frame(s, fi);
  f.d[fd::free_build_n] = 1;
  f.d[fd::free_build_kinds + 0] = static_cast<std::int16_t>(BuildingKind::kPavilion);
  f.d[fd::free_build_kinds + 1] = 1;
}

// ---- 1. Asymmetric Action Card Draft (setup_draft) --------------------------------------

void draft_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const int p = f.player;
  const Player& pl = s.players[p];
  const int phase = f.d[kDraftPhase];
  if (phase == 0 || phase == 1) {
    for (int i = 0; i < 3; ++i) {
      if (pl.draft_pool[i] >= 0) out.push_back(opt(Head::draft, pl.draft_pool[i]));
    }
    return;
  }
  // phase == 2: keep 2 of the 3 drafted cards with different action types.
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      int c1 = pl.draft_kept[i], c2 = pl.draft_kept[j];
      if (c1 >= 0 && c2 >= 0 && (c1 / 4) != (c2 / 4)) {
        if (c1 > c2) std::swap(c1, c2);
        out.push_back(opt(Head::draft, c1, c2));
      }
    }
  }
  if (out.empty()) {
    // Fallback safety: allow keeping just 1 card if somehow all 3 match.
    out.push_back(opt(Head::draft, pl.draft_kept[0], -1));
  }
}

void refresh_draft_counts(Player& pl) {
  int np = 0, nk = 0;
  for (int i = 0; i < 3; ++i) {
    if (pl.draft_pool[i] >= 0) ++np;
    if (pl.draft_kept[i] >= 0) ++nk;
  }
  pl.n_draft_pool = static_cast<std::int8_t>(np);
  pl.n_draft_kept = static_cast<std::int8_t>(nk);
}

void ensure_two_action_types(State& s, int p, Chance& ch) {
  Player& pl = s.players[p];
  if (pl.draft_kept[0] < 0 || pl.draft_kept[1] < 0 || pl.draft_kept[2] < 0) return;
  int a0 = pl.draft_kept[0] / 4, a1 = pl.draft_kept[1] / 4, a2 = pl.draft_kept[2] / 4;
  if (a0 != a1 || a1 != a2) return;
  // Rulebook p.8: if all 3 drafted cards are the same action type, draw 1 random alternate card
  // of another action type from those not in the draft (using ch.pick on dummy CardIdx values).
  std::vector<CardIdx> cands;
  for (int code = 0; code < 20; ++code) {
    if (code / 4 == a0) continue;
    bool used = false;
    for (int q = 0; q < kPlayers; ++q) {
      for (int k = 0; k < 3; ++k) {
        if (s.players[q].draft_kept[k] == code) used = true;
      }
      if (s.players[q].draft_seen[2] == code) used = true;
    }
    if (!used) cands.push_back(static_cast<CardIdx>(code));
  }
  if (!cands.empty()) {
    pl.draft_seen[2] = pl.draft_kept[2];
    pl.draft_kept[2] = static_cast<std::int8_t>(ch.pick(cands));
  }
}

void draft_apply(State& s, int fi, const Option& o, Chance& ch) {
  const Frame f = frame(s, fi);
  const int p = f.player;
  const int phase = f.d[kDraftPhase];
  pop(s, fi);
  Player& pl = s.players[p];
  if (phase == 0 || phase == 1) {
    int chosen = o.a[0];
    pl.draft_kept[phase] = static_cast<std::int8_t>(chosen);
    for (int i = 0; i < 3; ++i) {
      if (pl.draft_pool[i] == chosen) {
        pl.draft_pool[i] = -1;
        break;
      }
    }
    refresh_draft_counts(pl);
    // Check if the other player has also picked for this round (i.e. no other setup_draft frame
    // of this phase remains on the stack).
    bool other_pending = false;
    for (int k = 0; k < s.stack_n; ++k) {
      if (s.stack[k].kind == FrameKind::setup_draft && s.stack[k].d[kDraftPhase] == phase) {
        other_pending = true;
        break;
      }
    }
    if (!other_pending) {
      if (phase == 0) {
        // Record the 2 cards each player is passing to the opponent before swapping pools.
        for (int q = 0; q < kPlayers; ++q) {
          int at = 0;
          for (int i = 0; i < 3; ++i) {
            if (s.players[q].draft_pool[i] >= 0 && at < 2) {
              s.players[q].draft_seen[at++] = s.players[q].draft_pool[i];
            }
          }
        }
      }
      // Swap remaining draft_pool cards between P0 and P1.
      std::swap(s.players[0].draft_pool, s.players[1].draft_pool);
      for (int q = 0; q < kPlayers; ++q) refresh_draft_counts(s.players[q]);
      if (phase == 0) {
        // Round 2: each player picks 1 of the 2 received cards.
        for (int q = kPlayers - 1; q >= 0; --q) {
          int nf = push(s, FrameKind::setup_draft, q);
          frame(s, nf).d[kDraftPhase] = 1;
        }
      } else {
        // Round 2 done: remaining 1 card in each player's pool becomes their 3rd drafted card.
        for (int q = 0; q < kPlayers; ++q) {
          for (int i = 0; i < 3; ++i) {
            if (s.players[q].draft_pool[i] >= 0) {
              s.players[q].draft_kept[2] = s.players[q].draft_pool[i];
              s.players[q].draft_pool[i] = -1;
              break;
            }
          }
          ensure_two_action_types(s, q, ch);
          refresh_draft_counts(s.players[q]);
        }
        // Keep phase: each player chooses 2 of their 3 drafted cards (different action types).
        for (int q = kPlayers - 1; q >= 0; --q) {
          int nf = push(s, FrameKind::setup_draft, q);
          frame(s, nf).d[kDraftPhase] = 2;
        }
      }
    }
    return;
  }
  // phase == 2: store chosen 2 cards privately in draft_kept[0..1] until BOTH players have chosen,
  // then simultaneously reveal action_variant for both players so the first mover leaks nothing.
  const int c0 = o.n >= 1 ? o.a[0] : -1;
  const int c1 = o.n >= 2 ? o.a[1] : -1;
  for (int i = 0; i < 3; ++i) {
    const int kc = pl.draft_kept[i];
    if (kc >= 0 && kc != c0 && kc != c1) pl.draft_seen[3] = static_cast<std::int8_t>(kc);
  }
  pl.draft_kept[0] = static_cast<std::int8_t>(c0);
  pl.draft_kept[1] = static_cast<std::int8_t>(c1);
  pl.draft_kept[2] = -1;
  std::fill(std::begin(pl.draft_pool), std::end(pl.draft_pool), std::int8_t{-1});
  refresh_draft_counts(pl);

  bool any_draft_pending = false;
  for (int k = 0; k < s.stack_n; ++k) {
    if (s.stack[k].kind == FrameKind::setup_draft) {
      any_draft_pending = true;
      break;
    }
  }
  if (!any_draft_pending) {
    for (int q = 0; q < kPlayers; ++q) {
      Player& pq = s.players[q];
      for (int i = 0; i < 2; ++i) {
        int code = pq.draft_kept[i];
        if (code >= 0) {
          pq.action_variant[code / 4] = static_cast<std::int8_t>((code % 4) + 1);
        }
      }
      std::fill(std::begin(pq.draft_pool), std::end(pq.draft_pool), std::int8_t{-1});
      std::fill(std::begin(pq.draft_kept), std::end(pq.draft_kept), std::int8_t{-1});
      std::fill(std::begin(pq.draft_seen), std::end(pq.draft_seen), std::int8_t{-1});
      refresh_draft_counts(pq);
    }
  }
}

// ---- 2. Reputation 15 Bonus Tile (rep_bonus_tile) ---------------------------------------

void rep_tile_options(State& s, int, std::vector<Option>& out) {
  if (s.rep_bonus_tile >= 0) out.push_back(opt(Head::tile, s.rep_bonus_tile));
  out.push_back(opt(Head::no));
}

void rep_tile_apply(State& s, int fi, const Option& o, Chance& ch) {
  const Frame f = frame(s, fi);
  const int p = f.player;
  const int overflow = (f.d[0] != kNull && f.d[0] > 1) ? f.d[0] : 1;
  pop(s, fi);
  if (o.head == Head::tile && s.rep_bonus_tile >= 0) {
    auto tile = static_cast<BonusTile>(s.rep_bonus_tile);
    s.rep_bonus_tile = -1;
    if (overflow > 1) gain(s, p, EffectKind::kEffAppeal, overflow - 1);
    award_bonus_tile(s, p, tile, ch);
  } else {
    gain(s, p, EffectKind::kEffAppeal, overflow);
  }
}

// ---- 3. Trade (ab_trade) ----------------------------------------------------------------

void trade_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  bool s1_side2 = f.d[kTradeSponsorsSide2] != 0;
  if (pl.xtokens >= 1) out.push_back(opt(Head::trade_x));
  if (pl.money >= 5 && pl.xtokens < kMaxXtokens) out.push_back(opt(Head::trade_m));
  if (s1_side2) {
    if (pl.xtokens >= 1) out.push_back(opt(Head::trade_rep_x));
    if (pl.money >= 5) out.push_back(opt(Head::trade_rep_m));
  }
  out.push_back(opt_skip());
}

void trade_apply(State& s, int fi, const Option& o, Chance&) {
  int p = frame(s, fi).player;
  pop(s, fi);
  Player& pl = s.players[p];
  if (o.head == Head::trade_x) {
    --pl.xtokens;
    gain(s, p, EffectKind::kEffMoney, 5);
  } else if (o.head == Head::trade_m) {
    pl.money -= 5;
    gain(s, p, EffectKind::kEffXtoken, 1);
  } else if (o.head == Head::trade_rep_x) {
    --pl.xtokens;
    gain(s, p, EffectKind::kEffReputation, 1);
  } else if (o.head == Head::trade_rep_m) {
    pl.money -= 5;
    gain(s, p, EffectKind::kEffReputation, 1);
  }
}

// ---- 4. Glide (ab_glide, ab_glide_bonus) ------------------------------------------------

void glide_options(State& s, int fi, std::vector<Option>& out) {
  int p = frame(s, fi).player;
  for (CardIdx c : s.players[p].hand_cards()) out.push_back(opt(Head::discard_hand, c));
  out.push_back(opt(Head::done));
}

void glide_apply(State& s, int fi, const Option& o, Chance&) {
  Frame& f = frame(s, fi);
  int p = f.player;
  if (o.head == Head::discard_hand) {
    CardIdx c = o.a[0];
    remove_from_hand(s, p, c);
    push_discard(s, c, kDiscardVisPublic);
    f.d[kGlidePending] += card(c).tags[kIcon_sea_animal];
    --f.d[kGlideLeft];
    if (f.d[kGlideLeft] > 0 && s.players[p].hand_size > 0) return;
  }
  int pending = f.d[kGlidePending];
  pop(s, fi);
  if (pending > 0) {
    int bf = push(s, FrameKind::ab_glide_bonus, p);
    frame(s, bf).d[fd::left] = static_cast<std::int16_t>(pending);
  }
}

bool can_place_free_kiosk(const Player& pl) {
  PlacementQuery q;
  q.kind = BuildingKind::kKiosk;
  q.size = 1;
  q.build2 = pl.is_upgraded(kBuild);
  q.any_terrain = sr::ignores_terrain(pl);
  return !pl.zoo.legal_placements(q).empty();
}

void glide_bonus_options(State& s, int fi, std::vector<Option>& out) {
  const Player& pl = s.players[frame(s, fi).player];
  out.push_back(opt(Head::glide_rep));
  out.push_back(opt(Head::glide_appeal));
  if (can_place_free_kiosk(pl)) out.push_back(opt(Head::glide_kiosk));
}

void glide_bonus_apply(State& s, int fi, const Option& o, Chance&) {
  Frame& f = frame(s, fi);
  int p = f.player;
  --f.d[fd::left];
  if (f.d[fd::left] <= 0) pop(s, fi);
  if (o.head == Head::glide_rep) {
    gain(s, p, EffectKind::kEffReputation, 1);
  } else if (o.head == Head::glide_appeal) {
    gain(s, p, EffectKind::kEffAppeal, 2);
  } else if (o.head == Head::glide_kiosk) {
    push_free_kiosk(s, p);
  }
}

// ---- 5. Scuba Dive (ab_scuba) -----------------------------------------------------------

void scuba_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  int n = f.d[fd::cards_n];
  for (int i = 0; i < n; ++i) {
    CardIdx c = f.d[fd::cards_list + i];
    if (is_sponsor(c)) out.push_back(opt(Head::take, c));
  }
  if (out.empty()) out.push_back(opt_skip());
}

void scuba_apply(State& s, int fi, const Option& o, Chance&) {
  const Frame f = frame(s, fi);
  pop(s, fi);
  int n = f.d[fd::cards_n];
  std::vector<CardIdx> revealed(f.d + fd::cards_list, f.d + fd::cards_list + n);
  if (o.head == Head::take) {
    auto it = std::find(revealed.begin(), revealed.end(), o.a[0]);
    if (it != revealed.end()) revealed.erase(it);
    to_hand(s, f.player, o.a[0], true);
  }
  append_discard(s, revealed, discard_vis_owner(f.player));
}

// ---- 6. Symbiosis (ab_symbiosis) --------------------------------------------------------

void symbiosis_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  CardIdx self_card = f.d[kSymbiosisSelf];
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    CardIdx c = pl.zoo_cards[i];
    if (c == self_card || !is_animal(c) || card(c).tags[kIcon_sea_animal] <= 0) continue;
    const CardDef& d = card(c);
    for (int k = 0; k < d.n_abilities; ++k) {
      Keyword kw = d.abilities[k].keyword;
      if (kw == Keyword::kSYMBIOSIS || kw == Keyword::kHELPFUL || kw == Keyword::kNone) continue;
      out.push_back(opt(Head::symbiosis, c, k));
    }
  }
  if (out.empty()) out.push_back(opt_skip());
}

void symbiosis_apply(State& s, int fi, const Option& o, Chance& ch) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head != Head::symbiosis) return;
  const Ability& ab = card(o.a[0]).abilities[o.a[1]];
  resolve_keyword(s, p, ab.keyword, ab.value, ch);
}

// ---- 7. Reef Dwellers (ab_reef) ---------------------------------------------------------

void reef_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  int n = f.d[fd::cards_n];
  for (int i = 0; i < n; ++i) out.push_back(opt(Head::reef, f.d[fd::cards_list + i]));
  if (out.empty()) out.push_back(opt_skip());
}

void reef_apply(State& s, int fi, const Option& o, Chance& ch) {
  Frame& f = frame(s, fi);
  int p = f.player;
  if (o.head != Head::reef) {
    pop(s, fi);
    return;
  }
  CardIdx chosen = o.a[0];
  int n = f.d[fd::cards_n];
  int pos = -1;
  for (int i = 0; i < n; ++i) {
    if (f.d[fd::cards_list + i] == chosen) {
      pos = i;
      break;
    }
  }
  if (pos >= 0) {
    for (int i = pos + 1; i < n; ++i) f.d[fd::cards_list + i - 1] = f.d[fd::cards_list + i];
    f.d[fd::cards_list + n - 1] = kNull;
    f.d[fd::cards_n] = static_cast<std::int16_t>(n - 1);
  }
  if (f.d[fd::cards_n] <= 0) pop(s, fi);
  resolve_reef_effect(s, p, card(chosen).reef, ch);
}

// ---- 8. Marine Research Expedition (S270, ab_expedition) --------------------------------

void expedition_options(State& s, int fi, std::vector<Option>& out) {
  const Player& pl = s.players[frame(s, fi).player];
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    CardIdx c = pl.zoo_cards[i];
    if (is_sponsor(c) && card(c).human) out.push_back(opt(Head::expedition, c));
  }
  if (!s.deck.empty() || !s.discard.empty()) out.push_back(opt(Head::scuba));
  out.push_back(opt_skip());
}

void expedition_apply(State& s, int fi, const Option& o, Chance& ch) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head == Head::expedition) {
    CardIdx c = o.a[0];
    remove_zoo_card(s.players[p], c);
    push_discard(s, c, kDiscardVisPublic);
    gain(s, p, EffectKind::kEffConservation, 1);
  } else if (o.head == Head::scuba) {
    push_scuba_dive(s, p, 3, ch);
  }
}

// ---- 9. Horse Whisperer (S275, ab_search_pet) -------------------------------------------

void search_pet_options(State& s, int, std::vector<Option>& out) {
  for (CardIdx c : search_pet_candidates(s)) {
    out.push_back(opt(Head::take, c));
  }
  if (out.empty()) out.push_back(opt_skip());
}

void search_pet_apply(State& s, int fi, const Option& o, Chance&) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head != Head::take) return;
  if (s.discard_vis.size() < s.discard.size()) s.discard_vis.resize(s.discard.size(), kDiscardVisPublic);
  for (std::size_t i = 0; i < s.discard.size(); ++i) {
    if (s.discard[i] == o.a[0] && s.discard_vis[i] == kDiscardVisPublic) {
      s.discard.erase(s.discard.begin() + static_cast<std::ptrdiff_t>(i));
      s.discard_vis.erase(s.discard_vis.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  to_hand(s, p, o.a[0], true);
}

// ---- 10. Conference on Australia (S269, ab_increase_size) -------------------------------

void increase_size_options(State& s, int fi, std::vector<Option>& out) {
  const Player& pl = s.players[frame(s, fi).player];
  const Zoo& zoo = pl.zoo;
  CellMask owned = zoo.covered();
  bool build2 = pl.is_upgraded(kBuild);
  bool any_terrain = sr::ignores_terrain(pl);
  for (int b = 0; b < zoo.n_buildings; ++b) {
    const Building& bb = zoo.buildings[b];
    if (bb.kind != BuildingKind::kEnclosure || bb.size < 1 || bb.size >= 5) continue;
    int next_size = bb.size + 1;
    const Shape& shape = standard_shape(BuildingKind::kEnclosure, next_size);
    CellMask other_owned = owned & ~bb.cells;
    for (const ShapePosition& pos : shape_positions(shape, zoo.map)) {
      if ((pos.cells & bb.cells) != bb.cells) continue;
      if (pos.cells & other_owned) continue;
      CellMask added_cells = pos.cells & ~bb.cells;
      if ((added_cells & ~zoo.def().buildable) && !any_terrain) continue;
      if (pos.has_build2 && !build2) continue;
      Option o = opt(Head::enlarge, b);
      o.cells = pos.cells;
      out.push_back(o);
    }
  }
  if (out.empty()) out.push_back(opt_skip());
}

void increase_size_apply(State& s, int fi, const Option& o, Chance& ch) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head != Head::enlarge) return;
  Player& pl = s.players[p];
  int b = o.a[0];
  Building& bb = pl.zoo.buildings[b];
  CellMask added_mask = o.cells & ~bb.cells;
  bb.size = static_cast<std::int8_t>(bb.size + 1);
  bb.cells = o.cells;
  const MapDef& md = pl.zoo.def();
  std::vector<PlacementBonus> bonuses;
  for (int c = 0; c < kMapCells; ++c) {
    if (!(added_mask >> c & 1)) continue;
    pl.zoo.cell_owner[c] = static_cast<std::int8_t>(b);
    if (md.cells[c].bonus != kPBNone) bonuses.push_back(md.cells[c].bonus);
  }
  after_build_hooks(s, p, b, ch, added_mask);
  map_quarters_changed(s, p, ch);
  if (bb.occupied) gain(s, p, EffectKind::kEffAppeal, 2);
  if (!pl.full_cover_scored && md.rule != MapRule::kDrawingBoard && pl.zoo.is_fully_covered()) {
    pl.full_cover_scored = true;
    gain(s, p, EffectKind::kEffAppeal, kFullCoverAppeal);
  }
  if (!pl.no_placement_bonuses) {
    for (auto it = bonuses.rbegin(); it != bonuses.rend(); ++it) {
      Effect e = placement_bonus_effect(*it);
      if (e.amount) gain(s, p, e.kind, e.amount);
    }
  }
}

// ---- 11. Reconstruction (S280, ab_recon_remove & ab_recon_place) ------------------------

namespace {

bool recon_entry_occupied(const Frame& f, int slot) {
  int off = kReconEntries + slot * kReconStride;
  return f.d[off + 2] != 0 || f.d[off + 3] > 0;
}

PlacementQuery recon_query(const State& s, const Player& pl, const Frame& f, int slot, Shape& card_sh) {
  int off = kReconEntries + slot * kReconStride;
  auto kind = static_cast<BuildingKind>(f.d[off + 0]);
  int size = f.d[off + 1];
  CardIdx name = f.d[off + 4];
  PlacementQuery q;
  q.kind = kind;
  q.size = size;
  q.build2 = pl.is_upgraded(kBuild);
  q.adjacent = false;  // Reconstruction allows separating buildings
  q.ignore_unique_limit = true;
  q.any_terrain = sr::ignores_terrain(pl);
  if (kind == BuildingKind::kUnique && name != kNoCard) {
    card_sh = card_shape(name);
    q.shape = &card_sh;
    const BuildingSpec& spec = card(name).building;
    q.need_rock = spec.rock;
    q.need_water = (s.marine_worlds && card(name).id == 250) ? 2 : spec.water;
    q.min_border = spec.min_border;
    if (card(name).id == 279) q.water_only = true;
  }
  return q;
}

bool recon_can_place_remaining(const State& s, const Player& pl, const Zoo& zoo, const Frame& f, int max_slot,
                               bool occupied_only) {
  int slot = max_slot;
  while (slot >= 0 && occupied_only && !recon_entry_occupied(f, slot)) --slot;
  if (slot < 0) return true;
  int off = kReconEntries + slot * kReconStride;
  CardIdx name = f.d[off + 4];
  Shape card_sh;
  PlacementQuery q = recon_query(s, pl, f, slot, card_sh);
  std::vector<CellMask> cands = zoo.legal_placements(q);
  if (cands.empty()) return false;
  int next_slot = slot - 1;
  while (next_slot >= 0 && occupied_only && !recon_entry_occupied(f, next_slot)) --next_slot;
  if (next_slot < 0) return true;
  for (CellMask cells : cands) {
    if (zoo.n_buildings >= kMaxBuildings) break;
    Zoo trial = zoo;
    trial.place(q.kind, q.size, cells, name, nullptr);
    if (recon_can_place_remaining(s, pl, trial, f, next_slot, occupied_only)) return true;
  }
  return false;
}

}  // namespace

void recon_remove_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  if (f.d[kReconCount] < 3) {
    for (int b = 0; b < pl.zoo.n_buildings; ++b) {
      const Building& saved = pl.zoo.buildings[b];
      if (saved.occupied || saved.used > 0) {
        Frame trial_f = f;
        int slot = trial_f.d[kReconCount]++;
        int off = kReconEntries + slot * kReconStride;
        trial_f.d[off + 0] = static_cast<std::int16_t>(saved.kind);
        trial_f.d[off + 1] = saved.size;
        trial_f.d[off + 2] = saved.occupied ? 1 : 0;
        trial_f.d[off + 3] = saved.used;
        trial_f.d[off + 4] = saved.name;
        Zoo trial_zoo = pl.zoo;
        trial_zoo.remove(b);
        if (!recon_can_place_remaining(s, pl, trial_zoo, trial_f, slot, /*occupied_only=*/true)) continue;
      }
      out.push_back(opt(Head::recon_remove, b));
    }
  }
  out.push_back(opt(Head::done));
}

void recon_remove_apply(State& s, int fi, const Option& o, Chance&) {
  Frame& f = frame(s, fi);
  int p = f.player;
  Player& pl = s.players[p];
  if (o.head == Head::recon_remove) {
    int b = o.a[0];
    Building saved = pl.zoo.buildings[b];
    int slot = f.d[kReconCount]++;
    // Temporarily park housing references to this building at negative sentinel (-10 - slot).
    for (int h = 0; h < pl.n_housing; ++h) {
      if (pl.housing[h].building == b) {
        pl.housing[h].building = static_cast<std::int8_t>(-10 - slot);
      } else if (pl.housing[h].building > b) {
        --pl.housing[h].building;
      }
    }
    pl.zoo.remove(b);
    int off = kReconEntries + slot * kReconStride;
    f.d[off + 0] = static_cast<std::int16_t>(saved.kind);
    f.d[off + 1] = saved.size;
    f.d[off + 2] = saved.occupied ? 1 : 0;
    f.d[off + 3] = saved.used;
    f.d[off + 4] = saved.name;
    if (f.d[kReconCount] < 3 && pl.zoo.n_buildings > 0) return;
  }
  // Done removing: push ab_recon_place to put removed buildings back + optional free pavilion/kiosk.
  int n = f.d[kReconCount];
  Frame copy = f;
  pop(s, fi);
  if (n > 0) {
    int pf = push(s, FrameKind::ab_recon_place, p);
    Frame& pfr = frame(s, pf);
    pfr.d[kReconPlaceN] = static_cast<std::int16_t>(n);
    pfr.d[kReconFreePav] = 0;
    pfr.d[kReconFreeKiosk] = 0;
    for (int i = 0; i < n * kReconStride; ++i) {
      pfr.d[kReconEntries + i] = copy.d[kReconEntries + i];
    }
  } else {
    push_free_kiosk(s, p);
    push_free_pavilion(s, p);
  }
}

void recon_place_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  int idx = f.d[kReconPlaceN] - 1;
  int off = kReconEntries + idx * kReconStride;
  auto kind = static_cast<BuildingKind>(f.d[off + 0]);
  int size = f.d[off + 1];
  CardIdx name = f.d[off + 4];
  Shape card_sh;
  PlacementQuery q = recon_query(s, pl, f, idx, card_sh);
  std::vector<CellMask> all_cands = pl.zoo.legal_placements(q);
  std::vector<CellMask> filtered;
  if (idx > 0 && !all_cands.empty()) {
    auto filter_with = [&](bool occupied_only) {
      std::vector<CellMask> keep;
      for (CellMask cells : all_cands) {
        Zoo trial = pl.zoo;
        trial.place(q.kind, q.size, cells, name, nullptr);
        if (recon_can_place_remaining(s, pl, trial, f, idx - 1, occupied_only)) keep.push_back(cells);
      }
      return keep;
    };
    filtered = filter_with(false);
    if (filtered.empty()) filtered = filter_with(true);
  }
  const std::vector<CellMask>& cands = filtered.empty() ? all_cands : filtered;
  for (CellMask cells : cands) {
    Option o = opt(Head::place, static_cast<int>(kind), size);
    o.cells = cells;
    out.push_back(o);
  }
  if (out.empty()) out.push_back(opt_skip());
}

void recon_place_apply(State& s, int fi, const Option& o, Chance& ch) {
  Frame& f = frame(s, fi);
  int p = f.player;
  Player& pl = s.players[p];
  int idx = f.d[kReconPlaceN] - 1;
  int off = kReconEntries + idx * kReconStride;
  auto kind = static_cast<BuildingKind>(f.d[off + 0]);
  int size = f.d[off + 1];
  bool occupied = f.d[off + 2] != 0;
  std::int8_t used = static_cast<std::int8_t>(f.d[off + 3]);
  CardIdx name = f.d[off + 4];
  --f.d[kReconPlaceN];
  bool done = f.d[kReconPlaceN] <= 0;
  if (done) pop(s, fi);
  const auto parked = static_cast<std::int8_t>(-10 - idx);
  if (o.head == Head::place) {
    int b = pl.zoo.place(kind, size, o.cells, name, nullptr);
    pl.zoo.buildings[b].occupied = occupied;
    pl.zoo.buildings[b].used = used;
    pl.zoo.buildings[b].extra_size = static_cast<std::int8_t>(map_outdoor_extra_size(pl, kind, o.cells));
    for (int h = 0; h < pl.n_housing; ++h) {
      if (pl.housing[h].building == parked) {
        pl.housing[h].building = static_cast<std::int8_t>(b);
      }
    }
  } else {
    // Defensive invariant: never leave an animal in pl.zoo_cards without valid housing.
    for (int h = pl.n_housing - 1; h >= 0; --h) {
      if (pl.housing[h].building != parked) continue;
      CardIdx animal = pl.housing[h].card;
      for (int i = h + 1; i < pl.n_housing; ++i) pl.housing[i - 1] = pl.housing[i];
      --pl.n_housing;
      bool still_housed = false;
      for (int i = 0; i < pl.n_housing; ++i) {
        if (pl.housing[i].card == animal) {
          still_housed = true;
          break;
        }
      }
      if (!still_housed) {
        remove_zoo_card(pl, animal);
        pl.appeal = static_cast<std::int16_t>(std::max(0, pl.appeal - card(animal).appeal));
        push_discard(s, animal, kDiscardVisPublic);
      }
    }
  }
  if (done) {
    // Also may place 1 pavilion and/or 1 kiosk for free (no placement bonuses since no_placement_bonuses is set).
    push_free_kiosk(s, p);
    push_free_pavilion(s, p);
    map_quarters_changed(s, p, ch);
  }
}

// ---- 12. Asymmetric Action Card Bonus Frames --------------------------------------------

void animals_bonus_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  if (f.d[0] == 2) {  // Animals 2: Hunter 4/6 if 0 animal cards in hand
    bool any_animal = false;
    for (CardIdx c : pl.hand_cards()) {
      if (is_animal(c)) {
        any_animal = true;
        break;
      }
    }
    if (!any_animal) out.push_back(opt(Head::yes));
    out.push_back(opt_skip());
    return;
  }
  if (pl.money >= 2) out.push_back(opt(Head::pay_appeal));
  out.push_back(opt_skip());
}

void animals_bonus_apply(State& s, int fi, const Option& o, Chance& ch) {
  const Frame f = frame(s, fi);
  int p = f.player;
  pop(s, fi);
  if (f.d[0] == 2) {
    if (o.head == Head::yes) hunter(s, p, f.d[1], ch);
    return;
  }
  if (o.head == Head::pay_appeal && s.players[p].money >= 2) {
    s.players[p].money -= 2;
    gain(s, p, EffectKind::kEffAppeal, 1);
  }
}

void cards_clever_options(State& s, int fi, std::vector<Option>& out) {
  const Player& pl = s.players[frame(s, fi).player];
  if (pl.money >= 2) {
    for (int a = 0; a < kNumActions; ++a) out.push_back(opt(Head::clever, a));
  }
  out.push_back(opt_skip());
}

void cards_clever_apply(State& s, int fi, const Option& o, Chance&) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head == Head::clever && s.players[p].money >= 2) {
    s.players[p].money -= 2;
    Player& pl = s.players[p];
    auto* it = std::find(pl.slots, pl.slots + kNumActions, o.a[0]);
    if (it != pl.slots + kNumActions) std::rotate(pl.slots, it, it + 1);
  }
}

void build_extra_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  auto kind = static_cast<BuildingKind>(f.d[kBuildExtraKind]);
  int cost = f.d[kBuildExtraCost];
  if (pl.money >= cost) {
    PlacementQuery q;
    q.kind = kind;
    q.size = 1;
    q.build2 = pl.is_upgraded(kBuild);
    q.any_terrain = sr::ignores_terrain(pl);
    for (CellMask cells : pl.zoo.legal_placements(q)) {
      Option o = opt(Head::place, static_cast<int>(kind), 1);
      o.cells = cells;
      out.push_back(o);
    }
  }
  out.push_back(opt_skip());
}

void build_extra_apply(State& s, int fi, const Option& o, Chance& ch) {
  const Frame f = frame(s, fi);
  int p = f.player;
  pop(s, fi);
  if (o.head == Head::place) {
    s.players[p].money -= f.d[kBuildExtraCost];
    place_building(s, p, static_cast<BuildingKind>(o.a[0]), 1, o.cells, ch);
  }
}

void sponsors_bonus_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  const Player& pl = s.players[f.player];
  int variant = f.d[kSponBonusVariant];
  bool side2 = f.d[kSponBonusSide2] != 0;
  int stage = f.d[kSponBonusStage];
  if (variant == 1) {
    if (pl.xtokens >= 1) out.push_back(opt(Head::trade_x));
    if (pl.money >= 5 && pl.xtokens < kMaxXtokens) out.push_back(opt(Head::trade_m));
    if (side2) {
      if (pl.xtokens >= 1) out.push_back(opt(Head::trade_rep_x));
      if (pl.money >= 5) out.push_back(opt(Head::trade_rep_m));
    }
  } else if (variant == 3) {
    for (CardIdx c : pl.hand_cards()) {
      if (side2 || is_sponsor(c)) {
        out.push_back(opt(Head::sponsor_disc_m, c));
        if (side2 && stage == 0) out.push_back(opt(Head::sponsor_disc_lvl, c));
      }
    }
  } else if (variant == 4) {
    if (stage == 2 && side2) {
      // Sponsors 4 Side II on Break: discard ANY card to play a Sponsor from hand paying X = level.
      for (CardIdx disc : pl.hand_cards()) {
        for (CardIdx sp : pl.hand_cards()) {
          if (sp == disc) continue;
          if (can_play_sponsor(s, f.player, sp) && pl.money >= sr::sponsor_level(s, f.player, sp)) {
            out.push_back(opt(Head::sponsor_break_play, disc, sp));
          }
        }
      }
    } else if (!side2) {
      // Sponsors 4 Side I: discard 1 Sponsor card from hand to snap 1 Sponsor card from display.
      for (CardIdx disc : pl.hand_cards()) {
        if (!is_sponsor(disc)) continue;
        for (int i = 0; i < kDisplaySize; ++i) {
          if (s.display[i] != kNoCard && is_sponsor(s.display[i])) {
            out.push_back(opt(Head::sponsor_disc_snap, disc, i));
          }
        }
      }
    }
  }
  out.push_back(opt_skip());
}

void sponsors_bonus_apply(State& s, int fi, const Option& o, Chance& ch) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head != Head::skip) {
    // Mark enclosing act_sponsors (if still on stack) as having used its once-per-action bonus.
    for (int i = s.stack_n - 1; i >= 0; --i) {
      if (s.stack[i].kind == FrameKind::act_sponsors && s.stack[i].player == p) {
        s.stack[i].d[sponsors_bonus_used] = 1;
        break;
      }
    }
  }
  Player& pl = s.players[p];
  if (o.head == Head::trade_x) {
    --pl.xtokens;
    gain(s, p, EffectKind::kEffMoney, 5);
  } else if (o.head == Head::trade_m) {
    pl.money -= 5;
    gain(s, p, EffectKind::kEffXtoken, 1);
  } else if (o.head == Head::trade_rep_x) {
    --pl.xtokens;
    gain(s, p, EffectKind::kEffReputation, 1);
  } else if (o.head == Head::trade_rep_m) {
    pl.money -= 5;
    gain(s, p, EffectKind::kEffReputation, 1);
  } else if (o.head == Head::sponsor_disc_m) {
    dark_discard_from_hand(s, p, o.a[0]);
    gain(s, p, EffectKind::kEffMoney, 4);
  } else if (o.head == Head::sponsor_disc_lvl) {
    dark_discard_from_hand(s, p, o.a[0]);
    s.sponsors3_discount = 2;
  } else if (o.head == Head::sponsor_disc_snap) {
    dark_discard_from_hand(s, p, o.a[0]);
    to_hand(s, p, take_from_display(s, o.a[1]), true);
  } else if (o.head == Head::sponsor_break_play) {
    CardIdx disc = o.a[0], sp = o.a[1];
    dark_discard_from_hand(s, p, disc);
    pl.money -= sr::sponsor_level(s, p, sp);
    remove_from_hand(s, p, sp);
    play_sponsor(s, p, sp, ch);
  }
}

}  // namespace

// ---- public Marine Worlds API -----------------------------------------------------------

void start_draft(State& s, std::mt19937_64& rng) {
  std::vector<int> deck(20);
  std::iota(deck.begin(), deck.end(), 0);
  for (int i = 19; i > 0; --i) {
    int j = std::uniform_int_distribution<int>(0, i)(rng);
    std::swap(deck[i], deck[j]);
  }
  for (int p = 0; p < kPlayers; ++p) {
    for (int k = 0; k < 3; ++k) {
      s.players[p].draft_pool[k] = static_cast<std::int8_t>(deck[3 * p + k]);
      s.players[p].draft_kept[k] = -1;
    }
    std::fill(std::begin(s.players[p].draft_seen), std::end(s.players[p].draft_seen), std::int8_t{-1});
    refresh_draft_counts(s.players[p]);
  }
  for (int p = kPlayers - 1; p >= 0; --p) {
    int fi = push(s, FrameKind::setup_draft, p);
    frame(s, fi).d[kDraftPhase] = 0;
  }
}

bool can_place_free_pavilion(const Player& pl) {
  PlacementQuery q;
  q.kind = BuildingKind::kPavilion;
  q.size = 1;
  q.build2 = pl.is_upgraded(kBuild);
  q.any_terrain = sr::ignores_terrain(pl);
  return !pl.zoo.legal_placements(q).empty();
}

bool reef_effect_feasible(const State& s, int p, ReefKind rk) {
  const Player& pl = s.players[p];
  switch (rk) {
    case ReefKind::kReefNone:
    case ReefKind::kReefHelpful: return false;
    case ReefKind::kReefTrade:
      return pl.xtokens >= 1 || (pl.money >= 5 && pl.xtokens < kMaxXtokens);
    case ReefKind::kReefPosturing1:
      return can_place_free_kiosk(pl) || can_place_free_pavilion(pl);
    case ReefKind::kReefSharkAttack1:
      return std::any_of(std::begin(s.display), std::end(s.display),
                         [](CardIdx c) { return c != kNoCard && is_animal(c); });
    case ReefKind::kReefMark:
      return std::any_of(std::begin(s.display), std::end(s.display),
                         [](CardIdx c) { return c != kNoCard; });
    default: return true;
  }
}

namespace {

bool reef_can_auto_resolve(const State& s, int p, ReefKind rk, bool has_trade) {
  const Player& pl = s.players[p];
  switch (rk) {
    case ReefKind::kReefMoney3:
    case ReefKind::kReefAppeal2:
      return true;
    case ReefKind::kReefInventive1:
      return pl.xtokens < kMaxXtokens || !has_trade;
    case ReefKind::kReefReputation1: {
      if (pl.reputation >= kReputationMax) return true;
      if (pl.reputation >= kReputationCapWithoutCardsII && !pl.is_upgraded(kCards)) return true;
      int next = pl.reputation + 1;
      if (next == 5 || next == 8 || next == 10 || next == 11 || next == 13 || next == 14) return false;
      if ((next == 12 || next == 15) && pl.xtokens >= kMaxXtokens && has_trade) return false;
      return true;
    }
    case ReefKind::kReefConservation1: {
      if (pl.conservation >= kConservationMax) return true;
      int next = pl.conservation + 1;
      return next != kConservationTileSpaces[0] && next != kConservationTileSpaces[1] &&
             next != kConservationUpgradeOrWorker && next != kConservationFinalCardDiscard;
    }
    case ReefKind::kReefMark:
    case ReefKind::kReefBoostSponsors:
    case ReefKind::kReefClever:
      return s.turn_depth > 0;
    default:
      return false;
  }
}

}  // namespace

void push_reef_triggers(State& s, int p, CardIdx /*played_card*/, Chance& ch) {
  const Player& pl = s.players[p];
  bool has_trade = false;
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    if (card(pl.zoo_cards[i]).reef == ReefKind::kReefTrade) {
      has_trade = true;
      break;
    }
  }
  std::vector<CardIdx> deferred_reefs;
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    CardIdx c = pl.zoo_cards[i];
    ReefKind rk = card(c).reef;
    if (rk == ReefKind::kReefNone || rk == ReefKind::kReefHelpful) continue;
    if (!g_upstream_rules && reef_can_auto_resolve(s, p, rk, has_trade)) {
      if (reef_effect_feasible(s, p, rk)) resolve_reef_effect(s, p, rk, ch);
      continue;
    }
    deferred_reefs.push_back(c);
  }
  std::vector<CardIdx> reefs;
  for (CardIdx c : deferred_reefs) {
    if (!g_upstream_rules && !reef_effect_feasible(s, p, card(c).reef)) continue;
    reefs.push_back(c);
  }
  if (reefs.empty()) return;
  if (!g_upstream_rules && reefs.size() == 1) {
    resolve_reef_effect(s, p, card(reefs[0]).reef, ch);
    return;
  }
  int fi = push(s, FrameKind::ab_reef, p);
  Frame& f = frame(s, fi);
  f.d[fd::cards_n] = static_cast<std::int16_t>(reefs.size());
  for (std::size_t i = 0; i < reefs.size(); ++i) f.d[fd::cards_list + i] = reefs[i];
}

void resolve_reef_effect(State& s, int p, ReefKind rk, Chance& ch) {
  switch (rk) {
    case ReefKind::kReefNone:
    case ReefKind::kReefHelpful: break;
    case ReefKind::kReefMark: gain(s, p, EffectKind::kEffMark, 1); break;
    case ReefKind::kReefAppeal2: gain(s, p, EffectKind::kEffAppeal, 2); break;
    case ReefKind::kReefTrade: push_trade(s, p, false); break;
    case ReefKind::kReefPosturing1: push_free_kiosk_or_pavilion(s, p, 1); break;
    case ReefKind::kReefMoney3: gain(s, p, EffectKind::kEffMoney, 3); break;
    case ReefKind::kReefBoostSponsors: resolve_keyword(s, p, Keyword::kBOOST_SPONSORS, -1, ch); break;
    case ReefKind::kReefDraw1: gain(s, p, EffectKind::kEffCard, 1); break;
    case ReefKind::kReefInventive1: gain(s, p, EffectKind::kEffXtoken, 1); break;
    case ReefKind::kReefClever: gain(s, p, EffectKind::kEffClever, 1); break;
    case ReefKind::kReefReputation1: gain(s, p, EffectKind::kEffReputation, 1); break;
    case ReefKind::kReefDigging1: resolve_keyword(s, p, Keyword::kDIGGING, 1, ch); break;
    case ReefKind::kReefExtraShift: gain(s, p, EffectKind::kEffExtraShift, 1); break;
    case ReefKind::kReefConservation1: gain(s, p, EffectKind::kEffConservation, 1); break;
    case ReefKind::kReefSharkAttack1: gain(s, p, EffectKind::kEffSharkAttack, 1); break;
  }
}

void push_trade(State& s, int p, bool sponsors1_side2) {
  const Player& pl = s.players[p];
  bool can = pl.xtokens >= 1 || (pl.money >= 5 && (pl.xtokens < kMaxXtokens || sponsors1_side2));
  if (!can) return;
  int fi = push(s, FrameKind::ab_trade, p);
  frame(s, fi).d[kTradeSponsorsSide2] = sponsors1_side2 ? 1 : 0;
}

void push_glide(State& s, int p, int max_discard) {
  if (max_discard <= 0 || s.players[p].hand_size == 0) return;
  int fi = push(s, FrameKind::ab_glide, p);
  frame(s, fi).d[kGlideLeft] = static_cast<std::int16_t>(max_discard);
  frame(s, fi).d[kGlidePending] = 0;
}

void push_scuba_dive(State& s, int p, int count, Chance& ch) {
  if (count <= 0) return;
  std::vector<CardIdx> revealed;
  for (int i = 0; i < count; ++i) {
    CardIdx c = draw_from_deck(s, ch);
    if (c == kNoCard) break;
    revealed.push_back(c);
  }
  if (revealed.empty()) return;
  bool any_sponsor = std::any_of(revealed.begin(), revealed.end(), is_sponsor);
  if (!any_sponsor) {
    append_discard(s, revealed, discard_vis_owner(p));
    return;
  }
  int fi = push(s, FrameKind::ab_scuba, p);
  Frame& f = frame(s, fi);
  int limit = std::min<int>(static_cast<int>(revealed.size()), kFrameData - fd::cards_list);
  f.d[fd::cards_n] = static_cast<std::int16_t>(limit);
  for (int i = 0; i < limit; ++i) f.d[fd::cards_list + i] = revealed[i];
  for (int i = limit; i < static_cast<int>(revealed.size()); ++i) push_discard(s, revealed[i], discard_vis_owner(p));
}

void push_symbiosis(State& s, int p, CardIdx self_card) {
  const Player& pl = s.players[p];
  bool any = false;
  for (int i = 0; i < pl.n_zoo_cards && !any; ++i) {
    CardIdx c = pl.zoo_cards[i];
    if (c == self_card || !is_animal(c) || card(c).tags[kIcon_sea_animal] <= 0) continue;
    for (int k = 0; k < card(c).n_abilities; ++k) {
      Keyword kw = card(c).abilities[k].keyword;
      if (kw != Keyword::kSYMBIOSIS && kw != Keyword::kHELPFUL && kw != Keyword::kNone) {
        any = true;
        break;
      }
    }
  }
  if (!any) return;
  int fi = push(s, FrameKind::ab_symbiosis, p);
  frame(s, fi).d[kSymbiosisSelf] = self_card;
}

void push_expedition(State& s, int p, Chance& /*ch*/) {
  if (!g_upstream_rules) {
    const Player& pl = s.players[p];
    bool has_human = false;
    for (int i = 0; i < pl.n_zoo_cards; ++i) {
      CardIdx c = pl.zoo_cards[i];
      if (is_sponsor(c) && card(c).human) {
        has_human = true;
        break;
      }
    }
    if (!has_human && s.deck.empty() && s.discard.empty()) return;
  }
  push(s, FrameKind::ab_expedition, p);
}

std::vector<CardIdx> search_pet_candidates(const State& s) {
  std::vector<CardIdx> pets;
  for (std::size_t i = 0; i < s.discard.size(); ++i) {
    if (i < s.discard_vis.size() && s.discard_vis[i] != kDiscardVisPublic) continue;
    const CardIdx c = s.discard[i];
    if (c >= 0 && c < num_cards() && is_animal(c) && card(c).tags[kIcon_pet] > 0) {
      pets.push_back(c);
    }
  }
  std::sort(pets.begin(), pets.end());
  pets.erase(std::unique(pets.begin(), pets.end()), pets.end());
  return pets;
}

void push_search_pet(State& s, int p) {
  if (s.discard_vis.size() < s.discard.size()) s.discard_vis.resize(s.discard.size(), kDiscardVisPublic);
  bool any = false;
  for (std::size_t i = 0; i < s.discard.size(); ++i) {
    const CardIdx c = s.discard[i];
    if (c >= 0 && c < num_cards() && is_animal(c) && card(c).tags[kIcon_pet] > 0) {
      any = true;
      s.discard_vis[i] = kDiscardVisPublic;
    }
  }
  if (!any) return;
  push(s, FrameKind::ab_search_pet, p);
}

void push_increase_size(State& s, int p) {
  std::vector<Option> probe;
  int fi = push(s, FrameKind::ab_increase_size, p);
  increase_size_options(s, fi, probe);
  if (probe.size() == 1 && probe[0].head == Head::skip) pop(s, fi);
}

void push_reconstruction(State& s, int p) {
  s.players[p].no_placement_bonuses = true;
  if (s.players[p].zoo.n_buildings == 0) {
    push_free_kiosk(s, p);
    push_free_pavilion(s, p);
    return;
  }
  int fi = push(s, FrameKind::ab_recon_remove, p);
  frame(s, fi).d[kReconCount] = 0;
}

void reveal_until_icon(State& s, int p, Icon icon, Chance& ch) {
  reveal_until_icon_tuck_bottom(s, p, icon, ch);
}

// Official MW rule for Monkey Gang, 4th Research Universities, and Management Plans Slot 3:
// Reveal cards from top of deck until finding a card with `icon` (Animal or Sponsor),
// take it into hand (public), and tuck all other revealed cards under the deck in order.
void reveal_until_icon_tuck_bottom(State& s, int p, Icon icon, Chance& ch) {
  std::vector<CardIdx> revealed;
  bool reshuffled = false;
  CardIdx found = kNoCard;
  while (true) {
    if (s.deck.empty()) {
      if (reshuffled || s.discard.empty()) break;
      reshuffled = true;
      reshuffle_discard_into_deck(s, ch);
    }
    if (s.deck.empty()) break;
    CardIdx c = s.deck.back();
    s.deck.pop_back();
    const IconCounts ci = effective_card_icons(s, c);
    if (ci[icon] > 0) {
      found = c;
      break;
    }
    revealed.push_back(c);
  }
  // Tuck revealed cards under the deck (index 0 is bottom of deck, back() is top of deck).
  if (!revealed.empty()) {
    s.deck.insert(s.deck.begin(), revealed.rbegin(), revealed.rend());
  }
  if (found != kNoCard) to_hand(s, p, found, true);
}

void resolve_plan_play_bonus(State& s, int p, CardIdx project, Chance& ch) {
  switch (card(project).id) {
    case 134: hunter(s, p, icons(s.players[p])[kIcon_predator], ch); break;
    case 135: push_free_kiosk_or_pavilion(s, p, 1); break;
    case 136: resolve_keyword(s, p, Keyword::kSUN_BATHING, 2, ch); break;
    case 137: resolve_keyword(s, p, Keyword::kDIGGING, 2, ch); break;
    case 138: gain(s, p, EffectKind::kEffReputation, 1); break;
    case 139: gain(s, p, EffectKind::kEffClever, 1); break;
    default: break;
  }
}

void resolve_plan_slot_bonus(State& s, int p, CardIdx project, int slot_index, Chance& ch) {
  const CardDef& pj = card(project);
  if (pj.proj_category != ProjCategory::kProjPlan) return;
  if (slot_index == 0) {
    switch (pj.id) {
      case 134: hunter(s, p, icons(s.players[p])[kIcon_predator], ch); break;
      case 135: push_free_kiosk_or_pavilion(s, p, 1); break;
      case 136: resolve_keyword(s, p, Keyword::kSUN_BATHING, 2, ch); break;
      case 137: resolve_keyword(s, p, Keyword::kDIGGING, 2, ch); break;
      case 138: push_reef_triggers(s, p, kNoCard, ch); break;
      case 139: gain(s, p, EffectKind::kEffClever, 1); break;
      default: break;
    }
  } else if (slot_index == 1) {
    int rep = icons(s.players[p])[kIcon_science] / 2;
    if (rep > 0) gain(s, p, EffectKind::kEffReputation, rep);
  } else if (slot_index == 2) {
    if (project_icon_is_plain(pj.proj_icon)) {
      reveal_until_icon_tuck_bottom(s, p, project_icon(pj.proj_icon), ch);
    }
  }
}

bool can_use_gray_tile(const State& s, int p, int bit);

void award_bonus_tile(State& s, int p, BonusTile tile, Chance&) {
  Player& pl = s.players[p];
  switch (tile) {
    case kTileSponsorGray: pl.gray_tiles |= (1u << kGraySponsor); break;
    case kTileIgnore3: pl.gray_tiles |= (1u << kGrayIgnore3); break;
    case kTileExtraShift: pl.gray_tiles |= (1u << kGrayExtraShift); break;
    case kTileWildIcon: pl.gray_tiles |= (1u << kGrayWildIcon); break;
    case kTilePosturing3: push_free_kiosk_or_pavilion(s, p, 3); break;
    case kTileAdapt3: gain(s, p, EffectKind::kEffAdapt, 3); break;
    case kTileHandPlus1: {
      pl.hand_plus1 = true;
      int fi = push(s, FrameKind::ab_snap, p);
      frame(s, fi).d[fd::left] = 1;
      frame(s, fi).d[fd::snap_can_replenish] = 0;
      frame(s, fi).d[fd::snap_replenish_between] = 0;
      break;
    }
    default: {
      Effect e = bonus_tile_effect(tile);
      if (e.amount) gain(s, p, e.kind, e.amount);
      break;
    }
  }
}

bool card_in_game(const State& s, CardIdx c) {
  const CardDef& d = card(c);
  if (d.marine_world) return s.marine_worlds;
  if (d.id == 274) return s.marine_worlds || s.promos;
  if (d.id == 281) return s.promos;
  return true;
}

IconCounts effective_card_icons(const State& s, CardIdx c) {
  IconCounts ci{};
  const auto& base = card_icons(c);
  for (int k = 0; k < kNumIcons; ++k) ci[k] = base[k];
  // S250 Sea Turtle Tank in Marine Worlds: gains SeaAnimal icon + 2 water req (1 more water icon).
  if (s.marine_worlds && card(c).id == 250) {
    ci[kIcon_sea_animal] += 1;
    ci[kIcon_water] = 2;
  }
  return ci;
}

int effective_project_slot_req(const State& s, CardIdx project, int slot_idx) {
  const CardDef& pj = card(project);
  int req = pj.slots[slot_idx].required;
  // P131 Large Animals in Marine Worlds: thresholds 3/2/1 instead of 4/3/2.
  if (s.marine_worlds && pj.id == 131 && req > 1) return req - 1;
  return req;
}

// ---- Gray one-time bonus tiles usable anytime during own turn ---------------------------

bool can_use_gray_tile(const State& s, int p, int bit) {
  const Player& pl = s.players[p];
  if (!(pl.gray_tiles >> bit & 1)) return false;
  if (bit == kGraySponsor) {
    const FrameKind tk = s.top().kind;
    if (tk != FrameKind::turn && tk != FrameKind::extra_action && tk != FrameKind::multiplier_repeat) return false;
    for (CardIdx c : pl.hand_cards()) {
      if (can_play_sponsor(s, p, c) && pl.money >= sr::sponsor_level(s, p, c)) return true;
    }
    return false;
  }
  if (bit == kGrayIgnore3) {
    if (s.ignore3_active || s.top().kind != FrameKind::act_animals) return false;
    const int fi = s.stack_n - 1;
    if (s.stack[fi].d[fd::animals_phase] == fd::kAnimalsTake) return false;
    OptionsFn fn = registry().options[static_cast<int>(FrameKind::act_animals)];
    State tmp0 = s;
    tmp0.stack[fi].d[fd::animals_can_a1] = 0;
    std::vector<Option> opts0, opts1;
    fn(tmp0, fi, opts0);
    State tmp1 = tmp0;
    tmp1.ignore3_active = true;
    fn(tmp1, fi, opts1);
    for (const Option& o : opts1) {
      if (o.head != Head::done && std::find(opts0.begin(), opts0.end(), o) == opts0.end()) return true;
    }
    return false;
  }
  if (bit == kGrayExtraShift) {
    if (!harbor_allowed_frame(s.top().kind)) return false;
    for (int t = 0; t < kNumTasks; ++t) {
      if (pl.workers_out[t] > 0) return true;
    }
    return false;
  }
  if (bit == kGrayWildIcon) {
    if (s.wild_icon_active || s.top().kind != FrameKind::act_association) return false;
    const int fi = s.stack_n - 1;
    if (s.stack[fi].d[fd::assoc_remaining] < 5) return false;
    OptionsFn fn = registry().options[static_cast<int>(FrameKind::act_association)];
    State tmp0 = s;
    std::vector<Option> opts0, opts1;
    fn(tmp0, fi, opts0);
    State tmp1 = s;
    tmp1.wild_icon_active = true;
    fn(tmp1, fi, opts1);
    for (const Option& o : opts1) {
      if (o.head == Head::support && std::find(opts0.begin(), opts0.end(), o) == opts0.end()) return true;
    }
    return false;
  }
  return false;
}

void turn_options(State& s, std::vector<Option>& out) {
  if (!s.marine_worlds || s.stack_n == 0) return;
  const Frame& f = s.top();
  if (f.player != s.current) return;
  if (f.kind == FrameKind::setup_keep || f.kind == FrameKind::setup_draft ||
      f.kind == FrameKind::discard_final || f.kind == FrameKind::discard_hand || f.kind == FrameKind::break_) {
    return;
  }
  // Allow gray tiles only on clean turn-level or action frames (avoid during opponent/break/draft).
  for (int i = 0; i < s.stack_n; ++i) {
    if (s.stack[i].kind == FrameKind::break_ || s.stack[i].kind == FrameKind::final_scoring) return;
  }
  for (int bit = 0; bit < kNumGrayTiles; ++bit) {
    if (can_use_gray_tile(s, f.player, bit)) out.push_back(opt(Head::gray_tile, bit));
  }
}

bool is_turn_option(const Option& o) { return o.head == Head::gray_tile; }

void turn_apply(State& s, const Option& o, Chance&) {
  int p = s.top().player;
  int bit = o.a[0];
  s.players[p].gray_tiles &= static_cast<std::uint8_t>(~(1u << bit));
  if (bit == kGraySponsor) {
    const int fi = push(s, FrameKind::paid_sponsor, p);
    frame(s, fi).d[0] = 1;
  } else if (bit == kGrayIgnore3) {
    s.ignore3_active = true;
  } else if (bit == kGrayExtraShift) {
    gain(s, p, EffectKind::kEffExtraShift, 1);
  } else if (bit == kGrayWildIcon) {
    s.wild_icon_active = true;
  }
}

int final_scoring_thresholds(int printed_id, int count) {
  auto score4 = [&](int t1, int t2, int t3, int t4) {
    return count >= t4 ? 4 : count >= t3 ? 3 : count >= t2 ? 2 : count >= t1 ? 1 : 0;
  };
  switch (printed_id) {
    case 1: return score4(1, 2, 3, 4);   // Large Animal Zoo (MW: 1/2/3/4)
    case 3: return score4(3, 4, 5, 7);   // Research Zoo (MW: 3/4/5/7)
    case 5: return score4(2, 3, 4, 5);   // Conservation Zoo (MW: 2/3/4/5)
    case 8: return score4(3, 5, 7, 9);   // Sponsored Zoo (MW: 3/5/7/9)
    case 10: return score4(1, 3, 5, 6);  // Naturalists Zoo (MW: 1/3/5/6)
    case 11: return score4(2, 4, 6, 7);  // Aquatic Zoo (MW: 2/4/6/7)
    default: return -1;
  }
}

}  // namespace mw

void register_marine_worlds_frames() {
  register_choice(FrameKind::setup_draft, mw::draft_options, mw::draft_apply);
  register_choice(FrameKind::rep_bonus_tile, mw::rep_tile_options, mw::rep_tile_apply);
  register_choice(FrameKind::ab_trade, mw::trade_options, mw::trade_apply);
  register_choice(FrameKind::ab_glide, mw::glide_options, mw::glide_apply);
  register_choice(FrameKind::ab_glide_bonus, mw::glide_bonus_options, mw::glide_bonus_apply);
  register_choice(FrameKind::ab_scuba, mw::scuba_options, mw::scuba_apply);
  register_choice(FrameKind::ab_symbiosis, mw::symbiosis_options, mw::symbiosis_apply);
  register_choice(FrameKind::ab_reef, mw::reef_options, mw::reef_apply);
  register_choice(FrameKind::ab_expedition, mw::expedition_options, mw::expedition_apply);
  register_choice(FrameKind::ab_search_pet, mw::search_pet_options, mw::search_pet_apply);
  register_choice(FrameKind::ab_increase_size, mw::increase_size_options, mw::increase_size_apply);
  register_choice(FrameKind::ab_recon_remove, mw::recon_remove_options, mw::recon_remove_apply);
  register_choice(FrameKind::ab_recon_place, mw::recon_place_options, mw::recon_place_apply);
  register_choice(FrameKind::act_animals_bonus, mw::animals_bonus_options, mw::animals_bonus_apply);
  register_choice(FrameKind::act_sponsors_bonus, mw::sponsors_bonus_options, mw::sponsors_bonus_apply);
  register_choice(FrameKind::act_cards_clever, mw::cards_clever_options, mw::cards_clever_apply);
  register_choice(FrameKind::act_build_extra, mw::build_extra_options, mw::build_extra_apply);
}

}  // namespace board_ai::arknova
