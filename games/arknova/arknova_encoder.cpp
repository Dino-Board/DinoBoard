#include "arknova_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "arknova_belief.h"
#include "arknova_internal.h"

namespace board_ai::arknova {

namespace {

using Enc = ArknovaTokenEncoder;

constexpr int kNumFrameKinds = static_cast<int>(FrameKind::kNumFrameKinds);
constexpr int kNumKeywords = static_cast<int>(Keyword::kTRADE);  // Keyword 1 .. kTRADE
constexpr int kNumProjIcons = static_cast<int>(ProjIcon::kPIconAnimalSize4);
constexpr int kNumProjCategories = static_cast<int>(ProjCategory::kProjPlan);
constexpr int kNumBuildingKinds = static_cast<int>(BuildingKind::kNumKinds);

// The feature tables' widths against the enums they hold.
static_assert(gf::pending_last - gf::pending + 1 == kNumFrameKinds);
static_assert(gf::partner_zoo_available_last - gf::partner_zoo_available + 1 == kNumContinents);
static_assert(gf::university_available_last - gf::university_available + 1 == kNumUniversities);
static_assert(gf::bonus_tiles_last - gf::bonus_tiles + 1 == 2 * kNumBonusTiles);
static_assert(gf::rep_bonus_tile_last - gf::rep_bonus_tile + 1 == kNumBonusTiles);
static_assert(gf::linked_slots_last - gf::linked_slots + 1 == kMaxLinkedSlots * ARKNOVA_SIDE_EFFECT_WIDTH);
static_assert(df::frame_last - df::frame + 1 == kNumFrameKinds);
static_assert(df::turn_action_last - df::turn_action + 1 == kNumActions);
static_assert(df::tasks_used_last - df::tasks_used + 1 == kNumTasks);
static_assert(df::built_last - df::built + 1 == atom::kBuildingTypes);
static_assert(df::offered_last - df::offered + 1 == atom::kBuildingTypes);
static_assert(df::chosen_verb_last - df::chosen_verb + 1 == atom::kBuildVerbs);
static_assert(df::chosen_type_last - df::chosen_type + 1 == atom::kBuildingTypes);
static_assert(df::chosen_map_token_last - df::chosen_map_token + 1 == kNumMapTokens);
static_assert(df::my_draft_pool_last - df::my_draft_pool + 1 == kDraftCards);
static_assert(df::my_draft_kept_last - df::my_draft_kept + 1 == kDraftCards);
static_assert(df::marker_areas_last - df::marker_areas + 1 == kNumContinents);
static_assert(pf::workers_out_last - pf::workers_out + 1 == kNumTasks);
static_assert(pf::partner_zoos_last - pf::partner_zoos + 1 == kNumContinents);
static_assert(pf::universities_last - pf::universities + 1 == kNumUniversities);
static_assert(pf::icons_last - pf::icons + 1 == kNumIcons);
static_assert(af::action_last - af::action + 1 == kNumActions);
static_assert(af::slot_last - af::slot + 1 == kNumActions);
static_assert(cf::tags_last - cf::tags + 1 == kNumIcons);
static_assert(cf::req_last - cf::req + 1 == kNumReqs);
static_assert(cf::ability_last - cf::ability + 1 == kNumKeywords);
static_assert(jf::icon_last - jf::icon + 1 == kNumProjIcons);
static_assert(jf::category_last - jf::category + 1 == kNumProjCategories);
static_assert(ARKNOVA_EFFECT_WIDTH == static_cast<int>(EffectKind::kNumEffectKinds));
static_assert(rf::index_last - rf::index + 1 == kNumMapTokens);
static_assert(pf::buildings_last - pf::buildings + 1 == kNumBuildingKinds);
static_assert(xf::kind_last - xf::kind + 1 == kNumBuildingKinds);
static_assert(ef::kind_last - ef::kind + 1 == kNumBuildingKinds);
static_assert(cf::trigger_icon_last - cf::trigger_icon + 1 == kNumIcons);
// Card and project tokens share the location block.
static_assert(static_cast<int>(jf::my_hand) == static_cast<int>(cf::my_hand) &&
              static_cast<int>(jf::in_range) == static_cast<int>(cf::in_range) &&
              static_cast<int>(jf::in_play) == static_cast<int>(cf::in_range) + 1 &&
              static_cast<int>(cf::unknown) == static_cast<int>(cf::in_range) + 1);
static_assert(gf::kCount <= Enc::kFeatures && df::kCount <= Enc::kFeatures && pf::kCount <= Enc::kFeatures &&
              af::kCount <= Enc::kFeatures && cf::kCount <= Enc::kFeatures && jf::kCount <= Enc::kFeatures &&
              xf::kCount <= Enc::kFeatures && ef::kCount <= Enc::kFeatures && rf::kCount <= Enc::kFeatures);
// The discard and unseen pools share one block layout.
constexpr int kPoolWidth = gf::discard_conservation_last - gf::discard_type + 1;
static_assert(pf::unseen_conservation_last - pf::unseen_type + 1 == kPoolWidth);
static_assert(gf::discard_icons_last - gf::discard_icons + 1 == kNumIcons);
static_assert(gf::discard_project_category_last - gf::discard_project_category + 1 == kNumProjCategories);
constexpr int kAnimalSizes = gf::discard_animal_size_last - gf::discard_animal_size + 1;
constexpr int kLowestSponsorLevel = 3;  // sponsor level columns: 3 or less, 4, 5, 6 or more
constexpr int kSponsorLevels = gf::discard_sponsor_level_last - gf::discard_sponsor_level + 1;
constexpr int kFinalCardTypes = pf::unseen_final_last - pf::unseen_final + 1;

bool valid_card(int v) { return v >= 0 && v < num_cards(); }

// The Conservation track's spaces with an effect: 2 an upgrade or a worker, 5 and 8 a bonus tile,
// 10 the Final Scoring card discard.
constexpr int kConservationBonusSpaces[] = {2, 5, 8, 10};

using PoolRow = std::array<float, kPoolWidth>;

// Per CardIdx, what the card adds to each pool column: its count (or value) in the column's bucket
// over that bucket's count (or sum) among all regular cards of the active variant; zero for final scoring cards.
const std::vector<PoolRow>& pool_shares(bool marine_worlds, bool promos) {
  auto build = [](bool mw_flag, bool promo_flag) {
    State proto{};
    proto.marine_worlds = mw_flag;
    proto.promos = promo_flag;
    auto at = [](int feature) { return feature - gf::discard_type; };
    std::vector<PoolRow> rows(static_cast<std::size_t>(num_cards()), PoolRow{});
    PoolRow total{};
    for (int i = 0; i < num_cards(); ++i) {
      const CardIdx c = static_cast<CardIdx>(i);
      if (!mw::card_in_game(proto, c)) continue;
      const CardDef& d = card(c);
      PoolRow& r = rows[static_cast<std::size_t>(i)];
      switch (d.type) {
        case CardType::kAnimal:
          r[at(gf::discard_type)] = 1.0f;
          r[at(gf::discard_animal_size) + d.size - 1] = 1.0f;
          r[at(gf::discard_appeal)] = d.appeal;
          r[at(gf::discard_conservation)] = d.conservation;
          break;
        case CardType::kSponsor:
          r[at(gf::discard_type) + 1] = 1.0f;
          r[at(gf::discard_sponsor_level) +
            std::clamp(d.level - kLowestSponsorLevel, 0, kSponsorLevels - 1)] = 1.0f;
          break;
        case CardType::kProject:
          r[at(gf::discard_type) + 2] = 1.0f;
          r[at(gf::discard_project_category) + static_cast<int>(d.proj_category) - 1] = 1.0f;
          break;
        case CardType::kEndgame:
          continue;
      }
      const IconCounts ic = mw::effective_card_icons(proto, c);
      for (int k = 0; k < kNumIcons; ++k) r[at(gf::discard_icons) + k] = ic[k];
      for (int k = 0; k < kPoolWidth; ++k) total[k] += r[k];
    }
    for (PoolRow& r : rows) {
      for (int k = 0; k < kPoolWidth; ++k) r[k] = total[k] > 0.0f ? r[k] / total[k] : 0.0f;
    }
    return rows;
  };
  static const std::vector<PoolRow> shares[2][2] = {
      {build(false, false), build(false, true)},
      {build(true, false), build(true, true)},
  };
  return shares[marine_worlds ? 1 : 0][promos ? 1 : 0];
}

// Per CardIdx, the unseen_final column of a final scoring card (they come in CardIdx order), or -1.
const std::vector<int>& final_columns() {
  static const std::vector<int> columns = [] {
    std::vector<int> out(static_cast<std::size_t>(num_cards()), -1);
    int n = 0;
    for (int i = 0; i < num_cards(); ++i) {
      if (card(static_cast<CardIdx>(i)).type == CardType::kEndgame) out[static_cast<std::size_t>(i)] = n++;
    }
    return out;
  }();
  return columns;
}

int lowest_cell(CellMask cells) { return __builtin_ctzll(cells); }

// An effect block (ARKNOVA_EFFECT_WIDTH columns at f); amount 0 is nothing.
void put_effect(float* f, const Effect& e) {
  if (e.amount <= 0) return;
  const float scale = e.kind == EffectKind::kEffMoney ? 10.0f : e.kind == EffectKind::kEffEnclosure ? 5.0f : 3.0f;
  f[static_cast<int>(e.kind)] = e.amount / scale;
}

int side_effect_slot(EffectKind k) {
  switch (k) {
    case EffectKind::kEffMoney: return 0;
    case EffectKind::kEffConservation: return 1;
    case EffectKind::kEffReputation: return 2;
    case EffectKind::kEffXtoken: return 3;
    case EffectKind::kEffWorker: return 4;
    case EffectKind::kEffUpgrade: return 5;
    case EffectKind::kEffCard: return 6;
    case EffectKind::kEffClever: return 7;
    case EffectKind::kEffExtraShift: return 8;
    case EffectKind::kEffStrength: return 9;
    default: return -1;
  }
}

void put_side_effect(float* f, const Effect& e) {
  if (e.amount <= 0) return;
  const int idx = side_effect_slot(e.kind);
  if (idx < 0 || idx >= ARKNOVA_SIDE_EFFECT_WIDTH) {
    throw std::logic_error("arknova encoder: side-panel effect outside ARKNOVA_SIDE_EFFECT_WIDTH");
  }
  f[idx] = e.amount / (e.kind == EffectKind::kEffMoney ? 10.0f : 3.0f);
}

// Cells next to some cell of `cells`, those cells included when next to another one (the
// adjacency the map rules test).
CellMask touching(CellMask cells) {
  CellMask out = 0;
  for (CellMask m = cells; m; m &= m - 1) {
    for (int n : map_cell(lowest_cell(m)).nbr) {
      if (n >= 0) out |= CellMask{1} << n;
    }
  }
  return out;
}

// The X of "keyword X", or -1. Iconic Animal stores a continent there, which is one of the card's
// own continent icons (check_card_table), so it has no number of its own.
int ability_number(const Ability& ab) { return ab.keyword == Keyword::kICONIC_ANIMAL ? -1 : ab.value; }

float reef_scalar_value(ReefKind rk) {
  switch (rk) {
    case ReefKind::kReefMoney3: return 1.5f;
    case ReefKind::kReefAppeal2: return 2.0f;
    case ReefKind::kReefReputation1: return 2.0f;
    case ReefKind::kReefConservation1: return 3.0f;
    case ReefKind::kReefDraw1: return 2.0f;
    case ReefKind::kReefInventive1:
    case ReefKind::kReefClever:
    case ReefKind::kReefMark:
    case ReefKind::kReefBoostSponsors:
    case ReefKind::kReefPosturing1:
    case ReefKind::kReefDigging1:
    case ReefKind::kReefExtraShift:
    case ReefKind::kReefSharkAttack1: return 1.5f;
    case ReefKind::kReefTrade: return 1.0f;
    default: return 0.0f;
  }
}

bool is_s279_water(const Zoo& zoo, int c) {
  if (zoo.def().cells[c].terrain != Terrain::kWater) return false;
  const int owner = zoo.cell_owner[c];
  if (owner == kNoBuilding) return true;
  const Building& b = zoo.buildings[owner];
  return b.kind == BuildingKind::kUnique && b.name != kNoCard && card(b.name).id == 279;
}

bool has_flock_keyword(CardIdx c) {
  const CardDef& d = card(c);
  for (int i = 0; i < d.n_abilities; ++i) {
    if (d.abilities[i].keyword == Keyword::kFLOCK_ANIMAL) return true;
  }
  return false;
}

bool kiosk_eligible_neighbor(const Building& o) {
  return o.kind == BuildingKind::kPavilion || o.kind == BuildingKind::kUnique || is_special(o.kind) ||
         (o.kind == BuildingKind::kEnclosure && o.occupied);
}

// A card token's place: location feature, anchor index and pointer atoms (or -1), display index.
struct Where {
  int loc;
  int anchor = -1;
  ActionId take = -1;
  ActionId discard = -1;
  int display = -1;
};

class Writer {
 public:
  Writer(const ArknovaState& st, int me, const IBeliefTracker* tracker, std::vector<float>* out)
      : st_(st), s_(st.synced_core()), me_(me), opp_(1 - me), out_(out) {
    if (s_.stack_n) top_ = &s_.top();
    for (int i : cards_in_range(s_, me_)) in_range_[i] = true;
    for (int i : cards_in_range(s_, opp_)) opp_in_range_[i] = true;
    int rank = 0;
    for (int i = 0; i < kDisplaySize; ++i) {
      if (s_.display[i] != kNoCard) display_rank_[i] = ++rank;
    }
    if (const auto* ark_tracker = dynamic_cast<const ArknovaBeliefTracker*>(tracker)) {
      mem_ = &ark_tracker->memory();
    } else if (st_.external_tracker_memory) {
      ext_mem_ = st_.external_tracker_memory;
    }
    auto add_proj_rel = [&](CardIdx pc, bool in_play) {
      if (!valid_card(pc) || card(pc).type != CardType::kProject) return;
      if (proj_rel_key_[pc] > 0 || static_cast<int>(rel_projects_.size()) >= 12) return;
      const int rk = 121 + static_cast<int>(rel_projects_.size());
      proj_rel_key_[pc] = rk;
      rel_projects_.push_back({pc, rk, in_play});
    };
    for (int i = 0; i < s_.n_base_projects; ++i) add_proj_rel(s_.base_projects[i], true);
    for (int i = 0; i < s_.n_projects; ++i) add_proj_rel(s_.projects[i], true);
    for (int ci = 0; ci < num_cards(); ++ci) {
      if (st_.hand[me_][ci] == 1) add_proj_rel(static_cast<CardIdx>(ci), false);
    }
    for (int i = 0; i < s_.players[me_].n_final && i < kMaxFinalCards; ++i) {
      const int fc = st_.final_cards[me_][i];
      if (valid_card(fc)) my_finals_.push_back({static_cast<CardIdx>(fc), 140 + i});
    }
    init_greedy_budget();
  }

  // Appends a token and returns its features; valid until the next token is appended. `anchor` is
  // an anchor index (ArknovaTokenEncoder::kAnchor*) or -1, `pos_cell` the map cell it sits at or -1.
  float* add(int type, int entity, int anchor, int pos_cell = -1, float board_group = 1.0f) {
    const std::size_t at = out_->size();
    out_->resize(at + Enc::kTokenDim, 0.0f);
    float* t = out_->data() + at;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity);
    t[2] = static_cast<float>(anchor + 1);
    t[3] = static_cast<float>(type);
    if (pos_cell >= 0) {
      t[4] = board_group;
      t[5] = static_cast<float>(map_cell(pos_cell).q);
      t[6] = static_cast<float>(map_cell(pos_cell).r);
    }
    return t + Enc::kHeader;
  }

  static int enclosure_rel_key(int mine_flag, int b) { return (mine_flag ? 1 : 1 + kMaxBuildings) + b; }
  static void set_rel_key(float* f, int key) { f[Enc::kFeatures] = static_cast<float>(key); }
  static void set_rel_link(float* f, int slot, int key) {
    if (slot >= 0 && slot < Enc::kRelLinkCount) f[Enc::kFeatures + 1 + slot] = static_cast<float>(key);
  }

  bool chosen(ActionId a) const { return std::find(st_.prefix.begin(), st_.prefix.end(), a) != st_.prefix.end(); }

  void global_token() {
    float* f = add(Enc::kGlobalToken, 0, -1);
    f[gf::break_pos] = s_.break_pos / static_cast<float>(kBreakTrack);
    if (s_.break_by == me_) f[gf::break_by] = 1.0f;
    if (s_.break_by == opp_) f[gf::break_by + 1] = 1.0f;
    f[gf::deck] = static_cast<float>(s_.deck.size()) / 200.0f;
    f[gf::discard] = static_cast<float>(s_.discard.size()) / 200.0f;
    f[gf::final_deck] = static_cast<float>(s_.final_deck.size()) / 12.0f;
    f[gf::donations] = s_.donations / 5.0f;
    f[gf::donation_cost] = next_donation_cost(s_) / 12.0f;
    if (s_.end_by == me_) f[gf::end_by] = 1.0f;
    if (s_.end_by == opp_) f[gf::end_by + 1] = 1.0f;
    f[gf::final_turns] = s_.final_turns >= 0 ? s_.final_turns / 2.0f : 0.0f;
    f[gf::final_card_discarded] = s_.final_card_discarded ? 1.0f : 0.0f;
    f[gf::my_turn] = s_.current == me_ ? 1.0f : 0.0f;
    for (int c = 0; c < kNumContinents; ++c) f[gf::partner_zoo_available + c] = s_.partner_zoos_available >> c & 1;
    for (int u = 0; u < kNumUniversities; ++u) {
      f[gf::university_available + u] = is_new_university(u)
                                            ? ((s_.new_unis_available >> (u - kBaseUniversities) & 1) && s_.generic_uni_available)
                                            : (s_.universities_available >> u & 1);
    }
    for (int sp = 0; sp < 2; ++sp) {
      for (int i = 0; i < s_.n_bonus_tiles[sp]; ++i) f[gf::bonus_tiles + sp * kNumBonusTiles + s_.bonus_tiles[sp][i]] = 1.0f;
    }
    f[gf::base_pile] = static_cast<float>(s_.base_project_deck.size()) / 10.0f;
    // The frames below the pending decision: what still has to be resolved after it.
    f[gf::stack_depth] = std::min<int>(s_.stack_n, 10) / 10.0f;
    int below[kNumFrameKinds] = {};
    for (int i = 0; i + 1 < s_.stack_n; ++i) {
      const Frame& fr = s_.stack[i];
      ++below[static_cast<int>(fr.kind)];
      if (!is_auto(fr.kind) && fr.player == opp_) f[gf::pending_opponent] = 1.0f;
    }
    for (int k = 0; k < kNumFrameKinds; ++k) f[gf::pending + k] = std::min(below[k], 4) / 4.0f;
    // "After finishing" effects queued by the turns in progress.
    int after[5] = {};
    for (int d = 0; d < s_.turn_depth; ++d) {
      const TurnCtx& t = s_.turns[d];
      for (int i = 0; i < t.n_after; ++i) {
        switch (t.after[i].kind) {
          case FrameKind::clever:
          case FrameKind::act_cards_clever: ++after[0]; break;
          case FrameKind::ab_boost: ++after[1]; break;
          case FrameKind::extra_action: ++after[2]; break;
          case FrameKind::ab_mark: ++after[3]; break;
          case FrameKind::act_animals_bonus:
          case FrameKind::act_sponsors_bonus:
          case FrameKind::act_build_extra: ++after[4]; break;
          default: throw std::logic_error("arknova encoder: unexpected deferred frame");
        }
      }
    }
    f[gf::after_clever] = std::min(after[0], 4) / 4.0f;
    f[gf::after_boost] = std::min(after[1], 4) / 4.0f;
    f[gf::after_extra_action] = std::min(after[2], 4) / 4.0f;
    f[gf::after_mark] = std::min(after[3], 4) / 4.0f;
    f[gf::after_mw_bonus] = std::min(after[4], 4) / 4.0f;
    // The discard pile (public). Unseen pool & unseen_final live on me_'s player token for width balance.
    const std::vector<PoolRow>& share = pool_shares(s_.marine_worlds, s_.promos);
    for (CardIdx c : s_.discard) {
      if (c < 0 || c >= num_cards()) continue;
      const PoolRow& r = share[static_cast<std::size_t>(c)];
      for (int k = 0; k < kPoolWidth; ++k) f[gf::discard_type + k] += r[k];
    }
    const int steps = std::max(1, kBreakTrack - static_cast<int>(s_.break_pos));
    auto can_break = [&](int p) {
      const int x = s_.players[p].xtokens;
      return (steps <= 2 && effective_strength(s_, p, kCards) + x >= 1) ||
             (effective_strength(s_, p, kSponsors) + x >= steps);
    };
    f[gf::steps_to_break] = (kBreakTrack - s_.break_pos) / static_cast<float>(kBreakTrack);
    f[gf::me_can_break_now] = can_break(me_) ? 1.0f : 0.0f;
    f[gf::opp_can_break_now] = can_break(opp_) ? 1.0f : 0.0f;
    const float lead_vp = static_cast<float>(std::max(s_.players[0].victory_points(), s_.players[1].victory_points()));
    f[gf::est_breaks_left] = std::clamp(-lead_vp / 22.0f, 0.0f, 5.0f) / 5.0f;
    f[gf::projected_vp_diff] = std::clamp((projected_vp_of(me_) - projected_vp_of(opp_)) / 30.0f, -1.0f, 1.0f);
    f[gf::trade_used] = s_.harbor_used ? 1.0f : 0.0f;
    f[gf::marine_worlds] = s_.marine_worlds ? 1.0f : 0.0f;
    if (s_.marine_worlds) {
      f[gf::generic_uni_available] = s_.generic_uni_available ? 1.0f : 0.0f;
      for (int i = 0; i < kNumNewUniversities; ++i) {
        f[gf::new_unis_available + i] = s_.new_unis_available >> i & 1 ? 1.0f : 0.0f;
      }
      if (s_.rep_bonus_tile >= 0 && s_.rep_bonus_tile < kNumBonusTiles) {
        f[gf::rep_bonus_tile + s_.rep_bonus_tile] = 1.0f;
      }
      for (int c = 0; c < kNumContinents; ++c) f[gf::partner_zoo_supply + c] = s_.partner_zoo_supply[c] / 3.0f;
      for (int u = 0; u < kBaseUniversities; ++u) f[gf::base_uni_supply + u] = s_.base_uni_supply[u] / 3.0f;
      f[gf::mw_turn_flags + 0] = s_.sponsors2_money_gained ? 1.0f : 0.0f;
      f[gf::mw_turn_flags + 1] = s_.sponsors3_discount / 2.0f;
      f[gf::mw_turn_flags + 2] = s_.ignore3_active ? 1.0f : 0.0f;
      f[gf::mw_turn_flags + 3] = s_.wild_icon_active ? 1.0f : 0.0f;
      f[gf::mw_turn_flags + 4] = s_.build4_terrain_used ? 1.0f : 0.0f;
    }
    const MapDef& md = s_.players[me_].zoo.def();
    for (int i = 0; i < kMaxLinkedSlots; ++i) {
      put_side_effect(f + gf::linked_slots + i * ARKNOVA_SIDE_EFFECT_WIDTH, md.linked_slots[i]);
    }
  }

  void decision_token() {
    float* f = add(Enc::kDecisionToken, 0, -1);
    f[df::to_move] = st_.current_player() == me_ ? 1.0f : 0.0f;
    f[df::prefix_len] = static_cast<float>(st_.prefix.size()) / kMaxPrefix;
    if (s_.turn_depth > 0) {
      const TurnCtx& tc = s_.turn();
      if (tc.action >= 0) f[df::turn_action + tc.action] = 1.0f;
      if (tc.has_strength) f[df::turn_strength] = tc.strength / 10.0f;
      f[df::turn_xtoken] = tc.xtoken ? 1.0f : 0.0f;
    }
    f[df::turn_depth] = s_.turn_depth / static_cast<float>(kMaxTurnDepth);
    f[df::turn_borrowed] = s_.borrowed_action >= 0 ? 1.0f : 0.0f;
    for (ActionId a : st_.prefix) {
      if (a >= atom::kBuildingType && a < atom::kBuildingType + atom::kBuildVerbs * atom::kBuildingTypes) {
        int i = a - atom::kBuildingType;
        f[df::chosen_verb + i / atom::kBuildingTypes] = 1.0f;
        f[df::chosen_type + i % atom::kBuildingTypes] = 1.0f;
      } else if (a >= atom::kPosition && a < atom::kPosition + 3) {
        f[df::chosen_position + (a - atom::kPosition)] = 1.0f;
      } else if (a >= atom::kMapToken && a < atom::kMapToken + kNumMapTokens) {
        f[df::chosen_map_token + (a - atom::kMapToken)] = 1.0f;
      } else if (a == atom::kHarbor) {
        f[df::chosen_harbor] = 1.0f;
      }
    }
    if (!top_) return;
    for (int i = s_.stack_n - 2; i >= 0; --i) {
      const Frame& pf_below = s_.stack[i];
      auto pd = [&pf_below](int off) {
        return pf_below.d[off] == kNull ? 0 : static_cast<int>(pf_below.d[off]);
      };
      int grp = -1;
      float rem = 0.0f;
      switch (pf_below.kind) {
        case FrameKind::act_cards:
          grp = 0;
          rem = std::max(0, pd(fd::cards_draw) - pd(fd::cards_drawn)) / 4.0f;
          break;
        case FrameKind::act_build:
          grp = 1;
          rem = std::max(0, pd(fd::build_budget)) / 5.0f;
          break;
        case FrameKind::act_animals:
          grp = 2;
          rem = std::max(0, pd(fd::animals_remaining)) / 2.0f;
          break;
        case FrameKind::act_association:
          grp = 3;
          rem = std::max(0, pd(fd::assoc_remaining)) / 5.0f;
          break;
        case FrameKind::act_sponsors:
          grp = 4;
          rem = std::max(0, pd(sponsors_budget)) / 5.0f;
          break;
        default:
          break;
      }
      if (grp >= 0) {
        f[df::parent_act_group + grp] = 1.0f;
        f[df::parent_rem_budget] = std::clamp(rem, 0.0f, 1.0f);
        break;
      }
    }
    bool no_mult = false;
    for (int i = s_.stack_n - 1; i >= 0; --i) {
      if (s_.stack[i].kind == FrameKind::turn_end || s_.stack[i].kind == FrameKind::extra_end) {
        no_mult = s_.stack[i].d[fd::no_multiplier] == 1;
        break;
      }
    }
    f[df::no_multiplier] = no_mult ? 1.0f : 0.0f;
    const Frame& t = *top_;
    const int p = t.player;
    f[df::frame + static_cast<int>(t.kind)] = 1.0f;
    // Frame data by kind (the layouts of arknova_internal.h); kNull reads as 0.
    auto d = [&t](int off) { return t.d[off] == kNull ? 0 : static_cast<int>(t.d[off]); };
    auto type_list = [&](int at, int n_off, int first) {
      for (int i = 0; i < d(n_off); ++i) {
        f[at + building_type(static_cast<BuildingKind>(t.d[first + 2 * i]), t.d[first + 2 * i + 1])] = 1.0f;
      }
    };
    switch (t.kind) {
      case FrameKind::act_cards: {
        const bool mid_snap = d(fd::cards_may_snap) == 2;
        f[df::remaining] = (d(fd::cards_draw) - d(fd::cards_drawn)) / 5.0f;
        f[df::done_count] = d(fd::cards_drawn) / 5.0f;
        f[df::side2] = d(fd::cards_upgraded) ? 1.0f : 0.0f;
        f[df::discard_after] = d(fd::cards_discard) / 2.0f;
        f[df::may_snap] = ((d(fd::cards_may_snap) && d(fd::cards_drawn) == 0) || mid_snap) ? 1.0f : 0.0f;
        f[df::snap_left] = d(fd::cards_snap_left) / 2.0f;
        f[df::mid_multi_snap] = mid_snap ? 1.0f : 0.0f;
        break;
      }
      case FrameKind::act_build:
        f[df::budget] = d(fd::build_budget) / 10.0f;
        f[df::done_count] = d(fd::build_built_n) / 5.0f;
        f[df::side2] = d(fd::build_upgraded) ? 1.0f : 0.0f;
        f[df::normal_done] = d(fd::build_normal_done) ? 1.0f : 0.0f;
        f[df::engineer_used] = d(fd::build_engineer_used) ? 1.0f : 0.0f;
        f[df::build_extra_used] = d(fd::build_extra_used) ? 1.0f : 0.0f;
        type_list(df::built, fd::build_built_n, fd::build_built);
        break;
      case FrameKind::act_animals:
        f[df::remaining] = d(fd::animals_remaining) / 5.0f;
        f[df::done_count] = d(fd::animals_played) / 5.0f;
        f[df::side2] = is_upgraded(s_, p, kAnimals) ? 1.0f : 0.0f;
        f[df::animals_phase + d(fd::animals_phase)] = 1.0f;
        f[df::all_small] = d(fd::animals_all_small) ? 1.0f : 0.0f;
        break;
      case FrameKind::act_association:
        f[df::budget] = d(fd::assoc_remaining) / 10.0f;
        f[df::side2] = d(fd::assoc_side2) ? 1.0f : 0.0f;
        for (int task = 0; task < kNumTasks; ++task) f[df::tasks_used + task] = d(fd::assoc_used) >> task & 1;
        f[df::donated] = d(fd::assoc_donated) ? 1.0f : 0.0f;
        break;
      case FrameKind::act_sponsors:
        f[df::budget] = d(sponsors_budget) / 10.0f;
        f[df::done_count] = d(sponsors_played) / 5.0f;
        f[df::side2] = is_upgraded(s_, p, kSponsors) ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_sun: case FrameKind::ab_pouch:
        f[df::remaining] = d(fd::left) / 5.0f;
        break;
      case FrameKind::ab_dig:
        f[df::remaining] = d(fd::left) / 5.0f;
        f[df::dig_rescue] = d(fd::dig_rescue) ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_shark:
        f[df::shark_active] = 1.0f;
        f[df::remaining] = d(fd::left) / 5.0f;
        f[df::shark_appeal] = d(fd::shark_appeal) / 20.0f;
        f[df::shark_appeal_odd] = (d(fd::shark_appeal) & 1) ? 1.0f : 0.0f;
        break;
      case FrameKind::continent_marker:
        f[df::marker_any] = d(fd::marker_any) ? 1.0f : 0.0f;
        for (int c = 0; c < kNumContinents; ++c) f[df::marker_areas + c] = (d(fd::marker_areas) >> c & 1) ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_hypnosis_pick:
        f[df::list_len] = d(fd::candidates_n) / 10.0f;
        f[df::hypnosis_reach] = d(fd::hypnosis_reach) / 5.0f;
        break;
      case FrameKind::ab_pilfer_pick:
        f[df::list_len] = d(fd::candidates_n) / 10.0f;
        break;
      case FrameKind::ab_snap:
        f[df::remaining] = d(fd::left) / 5.0f;
        f[df::can_replenish] = d(fd::snap_can_replenish) ? 1.0f : 0.0f;
        f[df::replenish_between] = d(fd::snap_replenish_between) ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_pick:
        f[df::remaining] = d(fd::pick_count) / 5.0f;
        f[df::list_len] = d(fd::pick_n) / 10.0f;
        break;
      case FrameKind::ab_hunter: case FrameKind::ab_scuba: case FrameKind::ab_resist:
        f[df::list_len] = d(fd::cards_n) / 10.0f;
        break;
      case FrameKind::ab_project:
        f[df::list_len] = static_cast<float>(s_.base_project_deck.size()) / 10.0f;
        f[df::only_one] = t.d[fd::project_only] != kNull ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_search_pet: {
        const std::vector<CardIdx> pets = mw::search_pet_candidates(s_);
        f[df::list_len] = static_cast<float>(pets.size()) / 10.0f;
        break;
      }
      case FrameKind::discard_hand: {
        // At a break the frame holds the hand limit, after a Cards action the number to discard.
        const int hand = s_.players[p].hand_size;
        const int left = t.d[fd::discard_limit] != kNull ? std::max(0, hand - d(fd::discard_limit))
                         : t.d[fd::discard_count] == kNull ? 1 : d(fd::discard_count);
        f[df::remaining] = std::min(left, hand) / 5.0f;
        break;
      }
      case FrameKind::extra_action:
        f[df::optional] = d(fd::extra_optional) ? 1.0f : 0.0f;
        for (int a = 0; a < kNumActions; ++a) f[df::extra_actions + a] = d(fd::extra_actions) >> a & 1;
        f[df::extra_from_opponent] = d(fd::extra_owner) != p ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_boost:
        f[df::boost_action + d(fd::boost_action)] = 1.0f;
        break;
      case FrameKind::conservation_tile:
        f[df::tile_space + (d(fd::tile_space) == kConservationTileSpaces[0] ? 0 : 1)] = 1.0f;
        break;
      case FrameKind::ab_pilfer:
        f[df::pilfer_money] = std::min<int>(5, s_.players[p].money) / 5.0f;
        break;
      case FrameKind::free_build:
        type_list(df::offered, fd::free_build_n, fd::free_build_kinds);
        f[df::free_build_extra_appeal] = d(fd::free_build_extra_appeal) ? 1.0f : 0.0f;
        break;
      case FrameKind::paid_sponsor:
        f[df::from_gray] = d(0) ? 1.0f : 0.0f;
        break;
      case FrameKind::setup_draft:
        if (d(0) >= 0 && d(0) < 3) f[df::draft_phase + d(0)] = 1.0f;
        for (int i = 0; i < kDraftSlots; ++i) {
          const int dp = st_.draft_pool[me_][i];
          const int dk = st_.draft_kept[me_][i];
          if (dp >= 0 && dp < kDraftCards) f[df::my_draft_pool + dp] = 1.0f;
          if (dk >= 0 && dk < kDraftCards) f[df::my_draft_kept + dk] = 1.0f;
        }
        break;
      case FrameKind::ab_trade:
        f[df::side2] = d(0) ? 1.0f : 0.0f;
        break;
      case FrameKind::ab_glide:
        f[df::remaining] = d(0) / 5.0f;
        f[df::done_count] = d(1) / 5.0f;
        break;
      case FrameKind::ab_glide_bonus:
        f[df::remaining] = d(fd::left) / 5.0f;
        break;
      case FrameKind::ab_reef:
        f[df::list_len] = d(fd::cards_n) / 10.0f;
        break;
      case FrameKind::ab_recon_remove:
        f[df::done_count] = d(0) / 3.0f;
        f[df::remaining] = std::max(0, 3 - d(0)) / 3.0f;
        break;
      case FrameKind::ab_recon_place:
        f[df::remaining] = d(0) / 3.0f;
        f[df::normal_done] = d(1) ? 1.0f : 0.0f;
        f[df::engineer_used] = d(2) ? 1.0f : 0.0f;
        break;
      case FrameKind::act_sponsors_bonus:
        if (d(0) >= 0 && d(0) < 5) f[df::mw_variant + d(0)] = 1.0f;
        f[df::side2] = d(1) ? 1.0f : 0.0f;
        if (d(2) >= 0 && d(2) < 3) f[df::mw_stage + d(2)] = 1.0f;
        break;
      case FrameKind::act_build_extra:
        f[df::offered + building_type(static_cast<BuildingKind>(d(0)), 1)] = 1.0f;
        f[df::mw_extra_cost] = d(1) / 10.0f;
        break;
      case FrameKind::act_animals_bonus:
        f[df::side2] = is_upgraded(s_, p, kAnimals) ? 1.0f : 0.0f;
        f[df::mw_variant + std::clamp(action_variant(s_, p, kAnimals), 0, 4)] = 1.0f;
        break;
      case FrameKind::act_cards_clever:
        f[df::side2] = is_upgraded(s_, p, kCards) ? 1.0f : 0.0f;
        f[df::mw_variant + std::clamp(action_variant(s_, p, kCards), 0, 4)] = 1.0f;
        break;
      default:
        break;  // no data, or data shown elsewhere (sponsor_building: card flag, move_animals: building flag)
    }
  }

  void player_token(int p) {
    const Player& pl = s_.players[p];
    float* f = add(Enc::kPlayerToken, 0, -1);
    f[p == me_ ? pf::me : pf::opponent] = 1.0f;
    f[pf::to_move] = st_.current_player() == p ? 1.0f : 0.0f;
    f[pf::appeal] = pl.appeal / 100.0f;
    f[pf::money] = std::min<int>(pl.money, 50) / 50.0f;
    f[pf::money_extra] = std::min<int>(std::max<int>(0, pl.money - 50), 100) / 100.0f;
    f[pf::conservation] = pl.conservation / 40.0f;
    f[pf::reputation] = pl.reputation / static_cast<float>(kReputationMax);
    f[pf::xtokens] = pl.xtokens / static_cast<float>(kMaxXtokens);
    f[pf::workers] = pl.workers / static_cast<float>(kMaxWorkers);
    f[pf::active_workers] = pl.active_workers() / static_cast<float>(kMaxWorkers);
    for (int i = 0; i < kNumTasks; ++i) f[pf::workers_out + i] = pl.workers_out[i] / static_cast<float>(kMaxWorkers);
    f[pf::hand_size] = pl.hand_size / 20.0f;
    f[pf::hand_limit] = pl.hand_limit() / 5.0f;
    f[pf::zoo_cards] = pl.n_zoo_cards / 30.0f;
    f[pf::tucked] = pl.n_tucked / 10.0f;
    f[pf::final_cards] = pl.n_final / static_cast<float>(kMaxFinalCards);
    for (int i = 0; i < pl.n_partner_zoos; ++i) f[pf::partner_zoos + pl.partner_zoos[i]] = 1.0f;
    for (int i = 0; i < pl.n_universities; ++i) f[pf::universities + pl.universities[i]] = 1.0f;
    IconCounts ic = icons(pl);
    for (int i = 0; i < kNumIcons; ++i) f[pf::icons + i] = ic[i] / 10.0f;
    f[pf::victory_points] = std::clamp(pl.victory_points() / 100.0f, -1.0f, 1.0f);
    f[pf::poisoned] = has_venom(s_, p) ? 1.0f : 0.0f;
    f[pf::covered_cells] = popcount(pl.zoo.covered()) / 50.0f;
    int b_cnt[9] = {};
    for (int b = 0; b < pl.zoo.n_buildings; ++b) {
      const int bk = static_cast<int>(pl.zoo.buildings[b].kind);
      if (bk >= 0 && bk < 9) ++b_cnt[bk];
    }
    for (int k = 0; k < 9; ++k) f[pf::buildings + k] = std::min(15, b_cnt[k]) / 15.0f;
    f[pf::kiosk_income] = pl.zoo.kiosk_income() / 10.0f;
    f[pf::appeal_income] = appeal_income(pl.appeal) / 40.0f;
    f[pf::display_range] = reputation_folders(pl.reputation) / static_cast<float>(kDisplaySize);
    for (const KindSize& ks : placeable_buildings(s_, p)) f[pf::placeable + building_type(ks.kind, ks.size)] = 1.0f;
    // The side panel: what the next partner zoo, the next university and the last worker give.
    const MapDef& md = pl.zoo.def();
    if (pl.n_partner_zoos < kMaxPartnerZoos) put_side_effect(f + pf::next_partner_zoo, md.partner_zoo_slots[pl.n_partner_zoos]);
    if (pl.n_universities < kMaxPlayerUniversities) put_side_effect(f + pf::next_university, md.university_slots[pl.n_universities]);
    if (pl.workers < kMaxWorkers) put_side_effect(f + pf::next_worker, md.worker_slots[pl.workers]);
    const int pairs = std::min<int>(pl.n_partner_zoos, pl.n_universities);
    f[pf::linked_pairs] = pairs / static_cast<float>(kMaxLinkedSlots);
    for (int k = 0; k < kMaxLinkedSlots; ++k) {
      if (k < pairs) f[pf::linked_claimed + k] = 1.0f;
      else if (md.linked_slots[k].amount > 0) f[pf::linked_available + k] = 1.0f;
    }
    if (pairs < kMaxLinkedSlots) put_side_effect(f + pf::next_linked, md.linked_slots[pairs]);
    // Where the map's special rule stands for this zoo.
    f[pf::map_income] = total_map_break_money(pl) / 5.0f;
    f[pf::can_trade] = harbor_active(pl) ? 1.0f : 0.0f;
    f[pf::ignore_conditions] = static_cast<float>(map_condition_allowance(pl)) / 4.0f;
    f[pf::sponsor_discount] = static_cast<float>(-map_sponsor_level_delta(pl)) / 4.0f;
    if (md.rule == MapRule::kIceCream || md.rule == MapRule::kHollywood) {
      f[pf::group_left] = popcount(md.rule_cells & ~pl.zoo.covered()) / 3.0f;
    }

    // Points not yet on the tracks: end-of-game effects, and the most one action could gain now.
    const Endgame eg = endgame_points(p);
    f[pf::endgame_final] = static_cast<float>(eg.final_cp) / 4.0f;
    f[pf::endgame_cards] = static_cast<float>(eg.card_cp) / 4.0f;
    f[pf::endgame_appeal] = static_cast<float>(eg.card_appeal) / 10.0f;
    const int end_appeal = pl.appeal + static_cast<int>(std::lround(eg.card_appeal));
    const int end_conservation = pl.conservation + static_cast<int>(std::lround(eg.final_cp + eg.card_cp));
    f[pf::projected_vp] = std::clamp(victory_points(end_appeal, end_conservation) / 100.0f, -1.0f, 1.0f);
    const auto [project_cp, project_lost] = best_project(p);
    const auto [animal_appeal, animal_cp] = best_animals(p);
    f[pf::best_project] = project_cp / 5.0f;
    f[pf::best_project_release] = project_lost / 10.0f;
    f[pf::best_animals] = animal_appeal / 15.0f;
    const int gain = std::max(victory_points(pl.appeal - project_lost, pl.conservation + project_cp),
                              victory_points(pl.appeal + animal_appeal, pl.conservation + animal_cp)) -
                     pl.victory_points();
    const int best_turn_gain = std::max(gain, 0);
    f[pf::best_turn_vp] = best_turn_gain / 15.0f;
    f[pf::break_excess_cards] = std::max(0, static_cast<int>(pl.hand_size) - pl.hand_limit()) / 5.0f;
    f[pf::gap_to_crossover] = std::clamp(-pl.victory_points(), 0, 100) / 100.0f;
    f[pf::post_cross_vp] = std::clamp(pl.victory_points(), -30, 45) / 30.0f;
    f[pf::can_close_now] = pl.victory_points() + best_turn_gain >= 0 ? 1.0f : 0.0f;
    std::vector<int> hand_eg_cps;
    for (int c = 0; c < num_cards(); ++c) {
      const CardIdx ci = static_cast<CardIdx>(c);
      if (st_.hand[p][c] != 1 || card(ci).type != CardType::kSponsor || !has_endgame(ci)) continue;
      if (p == me_) {
        if (!is_card_allocated(ci)) continue;
      } else {
        if (unmet_requirements(s_, p, ci) != 0) continue;
        bool has_b = false;
        if (building_spots(s_, p, ci, &has_b).empty() && has_b) continue;
        if (s_.end_by >= 0 && effective_strength(s_, p, kSponsors) + pl.xtokens < sponsor_strength_needed(s_, p, ci)) {
          continue;
        }
      }
      State& x = scratch();
      Player& xpl = x.players[p];
      const bool added = xpl.n_zoo_cards < kMaxZooCards;
      if (added) add_zoo_card(xpl, ci);
      hand_eg_cps.push_back(endgame_yield(x, ci, p).second);
      if (added) --xpl.n_zoo_cards;
    }
    std::sort(hand_eg_cps.begin(), hand_eg_cps.end(), std::greater<int>());
    const int eg_cap = std::max(0, s_.end_by >= 0 ? (p == me_ ? rem_turns_me_ : rem_main_turns_of(p)) : 2);
    int hand_cp = 0;
    for (int i = 0; i < static_cast<int>(hand_eg_cps.size()) && i < eg_cap; ++i) hand_cp += hand_eg_cps[i];
    f[pf::hand_endgame_cp] = hand_cp / 6.0f;
    int reefs = 0;
    for (int i = 0; i < pl.n_zoo_cards; ++i) reefs += card(pl.zoo_cards[i]).reef != ReefKind::kReefNone;
    f[pf::reef_dwellers] = reefs / 6.0f;
    if (p == me_) {
      const std::vector<PoolRow>& share = pool_shares(s_.marine_worlds, s_.promos);
      const std::vector<std::uint8_t> known = known_cards(st_, me_, false);
      const Player& opp = s_.players[opp_];
      for (int c = 0; c < num_cards(); ++c) {
        if (known[static_cast<std::size_t>(c)] || opp.maybe_tucked[c] || opp.known_tucked[c]) continue;
        const int final_column = final_columns()[static_cast<std::size_t>(c)];
        if (final_column >= 0) {
          f[pf::unseen_final + final_column] = 1.0f;
        } else {
          const PoolRow& r = share[static_cast<std::size_t>(c)];
          for (int k = 0; k < kPoolWidth; ++k) f[pf::unseen_type + k] += r[k];
        }
      }
    }
    // Track bonuses still ahead: conservation 2, 5, 8 and 10; reputation (9 at most before Cards II).
    for (int t : kConservationBonusSpaces) {
      if (pl.conservation < t) {
        f[pf::conservation_to_bonus] = (t - pl.conservation) / 5.0f;
        break;
      }
    }
    const int reputation_top = pl.is_upgraded(kCards) ? kReputationMax : kReputationCapWithoutCardsII;
    for (int r = pl.reputation + 1; r <= reputation_top; ++r) {
      bool present = false;
      reputation_bonus(r, &present);
      if (present) {
        f[pf::reputation_to_bonus] = (r - pl.reputation) / 5.0f;
        break;
      }
    }
    f[pf::reputation_capped] = !pl.is_upgraded(kCards) && pl.reputation >= kReputationCapWithoutCardsII ? 1.0f : 0.0f;
    f[pf::break_income] = break_income(s_, p) / 40.0f;
    // The Zoo Map Packs' and Tournament 1's state.
    for (int c = 0; c < kNumContinents; ++c) f[pf::continent_markers + c] = pl.continent_markers >> c & 1 ? 1.0f : 0.0f;
    f[pf::rescued] = pl.n_rescued / static_cast<float>(kMapPackSlots);
    f[pf::stored] = pl.n_stored / static_cast<float>(kMapPackSlots);
    f[pf::concealed] = pl.concealed / 4.0f;
    for (int a = 0; a < kDrawingBoardAreas; ++a) f[pf::quarters + a] = pl.quarters >> a & 1 ? 1.0f : 0.0f;
    const bool is_t1 = md.rule == MapRule::kTournament;
    f[pf::hand_boost] = is_t1 && !pl.tokens[0] && pl.hand_boost == kBoostFree ? 1.0f : 0.0f;
    f[pf::hand_boost_pending] = pl.hand_boost == kBoostPending ? 1.0f : 0.0f;
    f[pf::hand_boost_map] = is_t1 ? 1.0f : 0.0f;
    f[pf::hand_boost_free] = is_t1 && pl.hand_boost == kBoostFree ? 1.0f : 0.0f;
    f[pf::hand_boost_used] = is_t1 && pl.hand_boost == kBoostUsed ? 1.0f : 0.0f;
    bool snap_avail = false, snap_active = false;
    for (int i = 0; i < kNumMapTokens; ++i) {
      if (md.tokens[i].ability != Keyword::kSNAPPING_1) continue;
      if (pl.tokens[i]) snap_avail = true;
      else snap_active = true;
    }
    f[pf::snapping_available] = snap_avail ? 1.0f : 0.0f;
    f[pf::snapping_active] = snap_active ? 1.0f : 0.0f;
    if (s_.marine_worlds) {
      for (int g = 0; g < kNumGrayTiles; ++g) f[pf::gray_tiles + g] = pl.gray_tiles >> g & 1 ? 1.0f : 0.0f;
      f[pf::hand_plus1] = pl.hand_plus1 ? 1.0f : 0.0f;
      f[pf::no_placement_bonuses] = pl.no_placement_bonuses ? 1.0f : 0.0f;
      f[pf::donations_made] = pl.donations_made / 5.0f;
      f[pf::camouflage_left] = pl.camouflage_left / 3.0f;
      f[pf::landscape_xtoken_used] = pl.landscape_xtoken_used ? 1.0f : 0.0f;
    }
    f[pf::plain_cells_left] = popcount(md.buildable & ~pl.zoo.covered()) / 40.0f;
    f[pf::conservation_region_3x] = pl.conservation >= 2 ? 1.0f : 0.0f;
    f[pf::next_cons_bonus_dist] = f[pf::conservation_to_bonus];
    int final_cp_cross = 0;
    if (p == me_) {
      std::vector<int> f_ys;
      for (int i = 0; i < pl.n_final; ++i) {
        const int fc = st_.final_cards[me_][i];
        if (valid_card(fc)) f_ys.push_back(endgame_yield(scratch(), static_cast<CardIdx>(fc), me_).second);
      }
      if (!f_ys.empty()) {
        if (!s_.final_card_discarded && f_ys.size() > 1) {
          final_cp_cross = *std::max_element(f_ys.begin(), f_ys.end());
        } else {
          for (int y : f_ys) final_cp_cross += y;
        }
      }
    } else {
      final_cp_cross = std::clamp(static_cast<int>(std::lround(eg.final_cp)), 0, 4);
    }
    const int cross_c = std::min<int>(kConservationMax, pl.conservation + final_cp_cross);
    f[pf::projected_gap_to_cross] = std::clamp((target_appeal(cross_c) - pl.appeal) / 100.0f, -1.0f, 1.0f);
    int total_mults = 0, total_poisons = 0;
    for (int a = 0; a < kNumActions; ++a) {
      for (int i = 0; i < pl.n_action_tokens[a]; ++i) {
        if (pl.action_tokens[a][i] == TokenKind::kMultiplier) ++total_mults;
        else ++total_poisons;
      }
    }
    f[pf::multipliers_on_cards] = total_mults / 5.0f;
    f[pf::poison_on_cards] = total_poisons / 5.0f;
    f[pf::hand_over_limit] = std::max(0, static_cast<int>(pl.hand_size) - pl.hand_limit()) / 10.0f;
    float reef_val = 0.0f;
    for (int i = 0; i < pl.n_zoo_cards; ++i) reef_val += reef_scalar_value(card(pl.zoo_cards[i]).reef);
    f[pf::reef_dwellers_count] = reefs / 6.0f;
    f[pf::reef_cascade_value] = reef_val / 10.0f;
    auto fill_mem = [&](const auto& m) {
      f[pf::mem_dark_discards] = std::min(m.dark_discards[p], 20) / 20.0f;
      f[pf::mem_active_discards] = std::min(m.active_discards[p], 20) / 20.0f;
      f[pf::mem_public_takes] = std::min(m.display_takes[p], 16) / 16.0f;
      if (m.active_discards[p] > 0) {
        f[pf::mem_discard_animals_ratio] =
            static_cast<float>(m.discard_type[p][0]) / static_cast<float>(m.active_discards[p]);
        f[pf::mem_discard_avg_cost] =
            static_cast<float>(m.discard_cost_sum[p]) / (30.0f * static_cast<float>(m.active_discards[p]));
      }
    };
    if (mem_) fill_mem(*mem_);
    else if (ext_mem_) fill_mem(*ext_mem_);
  }

  void reward_tokens() {
    const MapDef& md = s_.players[me_].zoo.def();
    for (int i = 0; i < kNumMapTokens; ++i) {
      float* f = add(Enc::kRewardToken, 0, Enc::kAnchorMapReward + i);
      const MapToken& mt = md.tokens[i];
      f[rf::index + i] = 1.0f;
      put_effect(f + rf::effect, mt.effect);
      f[rf::repeats] = mt.repeats ? 1.0f : 0.0f;
      f[rf::taken_me] = s_.players[me_].tokens[i] ? 0.0f : 1.0f;
      f[rf::taken_opp] = s_.players[opp_].tokens[i] ? 0.0f : 1.0f;
      f[rf::chosen] = chosen(atom::kMapToken + i) ? 1.0f : 0.0f;
      f[rf::has_ability] = mt.ability != Keyword::kNone ? 1.0f : 0.0f;
      f[rf::snapping] = mt.ability == Keyword::kSNAPPING_1 ? 1.0f : 0.0f;
      f[rf::determination] = mt.ability == Keyword::kDETERMINATION ? 1.0f : 0.0f;
      f[rf::pouch] = mt.ability == Keyword::kPOUCH ? (mt.ability_value > 0 ? mt.ability_value / 3.0f : 1.0f) : 0.0f;
      f[rf::triggers_hand_boost] = (i == 0 && md.rule == MapRule::kTournament) ? 1.0f : 0.0f;
    }
  }

  void action_card_tokens(int p) {
    const Player& pl = s_.players[p];
    const bool poisoned = has_venom(s_, p);
    // The card of the action in progress: the turn player's, or the other player's when borrowed.
    int used_action = -1, used_owner = -1;
    if (s_.turn_depth > 0) {
      used_action = s_.turn().action;
      used_owner = s_.borrowed_action == used_action ? 1 - s_.current : s_.current;
    }
    for (int a = 0; a < kNumActions; ++a) {
      float* f = add(Enc::kActionCardToken, Enc::kEntityAction + a, p == me_ ? Enc::kAnchorActionCard + a : -1);
      f[p == me_ ? af::mine : af::opponent] = 1.0f;
      f[af::action + a] = 1.0f;
      const int slot = static_cast<int>(std::find(pl.slots, pl.slots + kNumActions, a) - pl.slots);
      f[af::slot + slot] = 1.0f;
      f[af::strength] = pl.strength(a) / 5.0f;  // Artificial Intelligence: up to 6
      const int eff = effective_strength(s_, p, a);
      f[af::effective_strength] = eff / 5.0f;
      const int steps = std::max(1, kBreakTrack - static_cast<int>(s_.break_pos));
      f[af::triggers_break] = ((a == kCards && steps <= 2 && eff >= 1) || (a == kSponsors && eff >= steps)) ? 1.0f : 0.0f;
      f[af::upgraded] = pl.is_upgraded(a) ? 1.0f : 0.0f;
      const bool venom = has_token(s_, p, a, TokenKind::kVenom);
      f[af::venom] = venom ? 1.0f : 0.0f;
      const bool constrict = has_token(s_, p, a, TokenKind::kConstriction);
      f[af::constriction] = constrict ? 1.0f : 0.0f;
      int multipliers = 0;
      for (int i = 0; i < pl.n_action_tokens[a]; ++i) multipliers += pl.action_tokens[a][i] == TokenKind::kMultiplier;
      f[af::multiplier] = multipliers / static_cast<float>(kMaxActionTokens);
      f[af::venom_cost] = poisoned && !venom ? 1.0f : 0.0f;
      f[af::in_use] = p == used_owner && a == used_action ? 1.0f : 0.0f;
      f[af::variant + std::clamp<int>(pl.action_variant[a], 0, 4)] = 1.0f;
      f[af::max_strength_with_x] = std::min<int>(10, eff + pl.xtokens) / 10.0f;
      f[af::is_constricted_or_venomed] = (venom || constrict) ? 1.0f : 0.0f;
      f[af::shift_cards_ahead] = slot / 4.0f;
      f[af::break_money_if_sponsors] = (a == kSponsors) ? (eff / 10.0f) : 0.0f;
    }
  }

  // One token for a card at a place: a project token for a conservation project, else a card token.
  float* card_token(int c, const Where& w) {
    const bool known = valid_card(c);
    const bool project = known && card(static_cast<CardIdx>(c)).type == CardType::kProject;
    // Zoos hold animals and sponsors, final cards come from the final scoring deck, the projects in
    // play are projects; a token type without the location's feature would set another feature.
    const bool card_place = w.loc == cf::my_zoo || w.loc == cf::opp_zoo || w.loc == cf::my_final;
    if (project ? card_place : w.loc == jf::in_play) {
      throw std::logic_error("arknova encoder: a card at a place its token type has no feature for");
    }
    Enc::TokenType tt = Enc::kCardToken;
    if (project) {
      tt = Enc::kProjectToken;
    } else if (w.loc == cf::display) {
      tt = Enc::kDisplayCardToken;
    } else if (w.loc == cf::my_zoo) {
      tt = Enc::kMyZooCardToken;
    } else if (w.loc == cf::opp_hand || w.loc == cf::opp_maybe_tucked ||
               w.loc == cf::opp_tucked || w.loc == cf::opp_zoo) {
      tt = Enc::kOppCardToken;
    }
    float* f = add(tt, known ? Enc::kEntityCard + c : 0, w.anchor);
    f[w.loc] = 1.0f;
    if (w.take >= 0 && chosen(w.take)) f[cf::chosen] = 1.0f;
    if (w.discard >= 0 && chosen(w.discard)) f[cf::chosen_discard] = 1.0f;
    if (w.display >= 0) {
      f[cf::display_pos] = (w.display + 1) / static_cast<float>(kDisplaySize);
      f[cf::in_range] = in_range_[w.display] ? 1.0f : 0.0f;
    }
    if (!known) {
      f[cf::unknown] = 1.0f;
      return f;
    }
    const bool in_zoo = w.loc == cf::my_zoo || w.loc == cf::opp_zoo;
    if (!project) {
      if (w.display >= 0 && s_.display_mark[w.display] >= 0) {
        f[s_.display_mark[w.display] == me_ ? cf::marked_me : cf::marked_opp] = 1.0f;
      }
      if (in_zoo && is_rescued(s_.players[w.loc == cf::my_zoo ? me_ : opp_], static_cast<CardIdx>(c))) f[cf::rescued] = 1.0f;
    }
    // The sponsor whose unique building is being placed, Symbiosis awaiting its partner, or Reef Dwellers queued.
    if (in_zoo && top_) {
      bool is_pending = (top_->kind == FrameKind::sponsor_building && top_->d[sponsor_building_card] == c) ||
                        (top_->kind == FrameKind::ab_symbiosis && top_->d[0] == c);
      if (!is_pending && top_->kind == FrameKind::ab_reef &&
          top_->player == (w.loc == cf::my_zoo ? me_ : opp_)) {
        for (int i = 0; i < top_->d[fd::cards_n]; ++i) {
          if (top_->d[fd::cards_list + i] == c) {
            is_pending = true;
            break;
          }
        }
      }
      if (is_pending) f[cf::pending] = 1.0f;
    }
    if (project) {
      project_features(f, static_cast<CardIdx>(c), w);
    } else {
      card_features(f, static_cast<CardIdx>(c), w);
    }
    return f;
  }

  void cell_tokens() {
    const Player& pl = s_.players[me_];
    const Zoo& zoo = pl.zoo;
    const CellMask covered = zoo.covered();
    const CellMask adjacent = neighbor_mask(covered);
    const bool build2 = is_upgraded(s_, me_, kBuild);
    const bool any_terrain = sr::ignores_terrain(pl);
    const bool allow_one_terrain = action_variant(s_, me_, kBuild) == 4 && !s_.build4_terrain_used;
    const MapDef& md = zoo.def();
    const CellMask rule = md.rule_cells, near_rule = touching(rule);
    const Zoo& opp_zoo = s_.players[opp_].zoo;
    const CellMask opp_adjacent = neighbor_mask(opp_zoo.covered());
    const bool has_s241 = sr::has(pl, 241), has_s242 = sr::has(pl, 242);
    for (int c = 0; c < kMapCells; ++c) {
      const MapCell& mc = map_cell(c);
      const MapTerrain& mt = md.cells[c];
      float* f = add(Enc::kCellToken, 0, Enc::kAnchorCell + c, c);
      const CellMask bit = CellMask{1} << c;
      f[xf::terrain + static_cast<int>(mt.terrain)] = 1.0f;
      f[xf::build2_only] = mt.build2_only ? 1.0f : 0.0f;
      f[xf::border] = mc.border ? 1.0f : 0.0f;
      if (mt.bonus != kPBNone) put_effect(f + xf::bonus, placement_bonus_effect(mt.bonus));
      f[xf::covered] = covered & bit ? 1.0f : 0.0f;
      f[xf::adjacent] = adjacent & bit ? 1.0f : 0.0f;
      const bool free_terrain = mt.terrain == Terrain::kPlain || any_terrain || allow_one_terrain;
      f[xf::buildable] = !(covered & bit) && free_terrain && (!mt.build2_only || build2) ? 1.0f : 0.0f;
      f[xf::landmark] = rule & bit ? 1.0f : 0.0f;
      switch (md.rule) {
        case MapRule::kObservationTower:
          if (near_rule & bit) f[xf::fill_appeal] = kObservationAppeal / 2.0f;
          break;
        case MapRule::kOutdoorArea:
          if (near_rule & bit) f[xf::extra_capacity] = kOutdoorExtraSize / 2.0f;
          break;
        case MapRule::kParkRestaurant:
          f[xf::break_money] = popcount(neighbor_mask(bit) & rule) / 3.0f;
          break;
        case MapRule::kHarbor:
          if (rule & bit) f[xf::unlocks_trade] = 1.0f;
          break;
        case MapRule::kResearchInstitute:
          if (rule & bit) f[xf::unlocks_condition] = 1.0f;
          break;
        case MapRule::kIceCream:
          if (rule & bit) f[xf::group] = f[xf::group_kiosk_income] = 1.0f;
          break;
        case MapRule::kHollywood:
          if (rule & bit) f[xf::cover_draw_sponsor] = f[xf::group] = f[xf::group_sponsor_discount] = 1.0f;
          break;
        case MapRule::kGeographical:
          for (int k = 0; k < md.n_areas; ++k) {
            if (!(md.areas[k] & bit)) continue;
            f[xf::continent_area + k] = 1.0f;
            f[xf::marker_left] = pl.continent_markers >> k & 1 ? 1.0f : 0.0f;
          }
          break;
        case MapRule::kDrawingBoard:
          for (int a = 0; a < md.n_areas; ++a) {
            if (!(md.areas[a] & bit)) continue;
            f[xf::quarter + a] = 1.0f;
            f[xf::quarter_covered] = pl.quarters >> a & 1 ? 1.0f : 0.0f;
          }
          break;
        case MapRule::kNone: case MapRule::kRescue: case MapRule::kCaves: case MapRule::kAI: case MapRule::kLagoon:
        case MapRule::kTournament:
          break;
      }
      if (opp_zoo.cell_owner[c] >= 0) f[xf::opp_kind + static_cast<int>(opp_zoo.buildings[opp_zoo.cell_owner[c]].kind)] = 1.0f;
      f[xf::opp_adjacent] = opp_adjacent & bit ? 1.0f : 0.0f;
      const int b = zoo.cell_owner[c];
      if (b >= 0) {
        // The cells of one building share its kind and point at its lowest cell (where an
        // enclosure's token sits).
        const Building& bb = zoo.buildings[b];
        const MapCell& low = map_cell(lowest_cell(bb.cells));
        f[xf::kind + static_cast<int>(bb.kind)] = 1.0f;
        f[xf::anchor] = lowest_cell(bb.cells) == c ? 1.0f : 0.0f;
        f[xf::anchor_dq] = (low.q - mc.q) / 4.0f;
        f[xf::anchor_dr] = (low.r - mc.r) / 4.0f;
        if (bb.kind == BuildingKind::kKiosk) f[xf::kiosk_income] = zoo.kiosk_income_of(b) / 6.0f;
      }
      int rock = 0, water = 0, kiosks = 0, occ_nbrs = 0, pot_kiosk = 0, water_s279 = 0;
      for (int nb : mc.nbr) {
        if (nb < 0) continue;
        const int nb_owner = zoo.cell_owner[nb];
        rock += nb_owner == kNoBuilding && md.cells[nb].terrain == Terrain::kRock;
        water += nb_owner == kNoBuilding && md.cells[nb].terrain == Terrain::kWater;
        water_s279 += is_s279_water(zoo, nb);
        if (nb_owner >= 0) {
          ++occ_nbrs;
          const Building& ob = zoo.buildings[nb_owner];
          kiosks += ob.kind == BuildingKind::kKiosk;
          pot_kiosk += kiosk_eligible_neighbor(ob);
        }
      }
      f[xf::rock_neighbors] = rock / 6.0f;
      f[xf::water_neighbors] = water / 6.0f;
      f[xf::kiosks_adjacent] = kiosks / 3.0f;
      bool kiosk_ok = f[xf::buildable] > 0.5f && (zoo.n_buildings == 0 ? mc.border : (adjacent & bit) != 0);
      for (int kc = 0; kc < kMapCells && kiosk_ok; ++kc) {
        if (zoo.cell_owner[kc] >= 0 && zoo.buildings[zoo.cell_owner[kc]].kind == BuildingKind::kKiosk &&
            hex_distance(c, kc) < 3) {
          kiosk_ok = false;
        }
      }
      f[xf::kiosk_legal] = kiosk_ok ? 1.0f : 0.0f;
      f[xf::potential_kiosk_income] = pot_kiosk / 6.0f;
      f[xf::occupied_neighbors] = occ_nbrs / 6.0f;
      f[xf::uncovered_rock_adj] = rock > 0 ? 1.0f : 0.0f;
      f[xf::uncovered_water_adj] = water_s279 > 0 ? 1.0f : 0.0f;
      if (!(covered & bit)) {
        const int eng_cash = (has_s241 && water_s279 > 0 ? 1 : 0) + (has_s242 && rock > 0 ? 1 : 0);
        f[xf::engineer_cash_bonus] = eng_cash / 6.0f;
      }
    }
  }

  // The buildings that house animals. A kiosk, pavilion or unique building has no token: on my
  // map its cells show it, and each player token counts the buildings by kind.
  void enclosure_tokens(int p) {
    const Player& pl = s_.players[p];
    const Zoo& zoo = pl.zoo;
    const bool mine = p == me_;
    int target = -1;  // the new special enclosure animals may move into
    if (top_ && top_->kind == FrameKind::move_animals && top_->player == p) target = top_->d[move_animals_building];
    const bool recon_remove = mine && top_ && top_->kind == FrameKind::ab_recon_remove;
    bool hand_matches[kMaxBuildings] = {};
    for (int c = 0; c < num_cards(); ++c) {
      const CardIdx ci = static_cast<CardIdx>(c);
      if (st_.hand[p][c] != 1 || !is_animal(ci) || !effective_animal_req_ok(p, ci)) continue;
      for (const Housing& h : housings(pl, ci)) {
        if (h.n_split >= 2) {
          for (int k = 0; k < h.n_split; ++k) {
            if (h.split_b[k] >= 0 && h.split_b[k] < kMaxBuildings) hand_matches[h.split_b[k]] = true;
          }
        } else if (h.building >= 0 && h.building < kMaxBuildings) {
          hand_matches[h.building] = true;
        }
      }
    }
    for (int b = 0; b < zoo.n_buildings; ++b) {
      const Building& bb = zoo.buildings[b];
      const bool special_or_aq = is_special(bb.kind) || is_aquarium(bb);
      if (bb.kind != BuildingKind::kEnclosure && !special_or_aq && !recon_remove) continue;
      float* f = add(Enc::kEnclosureToken, 0, mine ? Enc::kAnchorBuilding + b : -1,
                     bb.cells ? lowest_cell(bb.cells) : -1, mine ? 1.0f : 0.0f);
      set_rel_key(f, enclosure_rel_key(mine, b));
      f[mine ? ef::mine : ef::opponent] = 1.0f;
      f[ef::kind + static_cast<int>(bb.kind)] = 1.0f;
      f[ef::size] = bb.size / 5.0f;
      if (bb.kind == BuildingKind::kEnclosure) {
        const int cap = effective_capacity(pl, bb);
        f[ef::capacity] = cap / 5.0f;
        f[ef::occupied] = bb.occupied ? 1.0f : 0.0f;
        f[ef::free] = bb.occupied ? 0.0f : cap / 5.0f;
      } else if (special_or_aq) {
        const int cap = effective_capacity(pl, bb);
        f[ef::capacity] = cap / 5.0f;
        f[ef::used] = bb.used / 5.0f;
        f[ef::free] = std::max(0, cap - bb.used) / 5.0f;
      }
      f[ef::rock] = zoo.adjacent_terrain(bb.cells, Terrain::kRock) / 6.0f;
      f[ef::water] = zoo.adjacent_terrain(bb.cells, Terrain::kWater) / 6.0f;
      int kiosks = 0;
      for (int a : zoo.adjacent_buildings(b)) kiosks += zoo.buildings[a].kind == BuildingKind::kKiosk;
      f[ef::kiosks_adjacent] = kiosks / 3.0f;
      int animals = 0;
      for (int i = 0; i < pl.n_housing; ++i) animals += pl.housing[i].building == b;
      f[ef::animals] = animals / 4.0f;
      f[ef::target] = b == target ? 1.0f : 0.0f;
      f[ef::matches_hand_animal] = hand_matches[b] ? 1.0f : 0.0f;
      if (mine) {
        const int cap = effective_capacity(pl, bb);
        const bool has_free = bb.kind == BuildingKind::kEnclosure ? !bb.occupied : (special_or_aq && cap > bb.used);
        if (has_free) {
          int n_rel = 0;
          for (const FinalRel& fr : my_finals_) {
            const int fid = card(fr.card).id;
            if ((fid == 1 && cap >= 4) || fid == 2) {
              if (n_rel < Enc::kRelLinkCount) set_rel_link(f, n_rel++, fr.rel_key);
            }
          }
        }
      }
    }
  }

  const ArknovaState& st_;
  const State& s_;
  int me_, opp_;
  const Frame* top_ = nullptr;

 private:
  // Whose card it is for the "what would it do now" features: the opponent's for its hand,
  // maybe-tucked and zoo cards, mine otherwise.
  int holder_of(const Where& w) const {
    return w.loc == cf::opp_hand || w.loc == cf::opp_maybe_tucked || w.loc == cf::opp_tucked || w.loc == cf::opp_zoo
               ? opp_
               : me_;
  }

  // Strength points the action card holder would use lacks for it now, before X-tokens, / 5.
  float strength_short(int holder, int action, int needed) const {
    int owner = holder;
    if (top_ && top_->kind == FrameKind::extra_action && top_->player == holder &&
        top_->d[fd::extra_owner] != kNull && (top_->d[fd::extra_actions] >> action & 1)) {
      owner = top_->d[fd::extra_owner];
    } else if (s_.borrowed_action == action && holder == s_.current) {
      owner = 1 - holder;
    }
    return std::clamp(needed - effective_strength(s_, owner, action), 0, 5) / 5.0f;
  }

  struct Endgame {
    double final_cp = 0, card_cp = 0, card_appeal = 0;
  };

  // What p's end-of-game effects would score now: its zoo cards', and its Final Scoring cards'
  // (scored by one card each; while no one has discarded, the worst is still to go). Mine I know;
  // the opponent's are hidden, so the expectation over the final cards I have not seen.
  Endgame endgame_points(int p) {
    const Player& pl = s_.players[p];
    Endgame e;
    for (int i = 0; i < pl.n_zoo_cards; ++i) {
      if (!has_endgame(pl.zoo_cards[i])) continue;
      const auto [appeal, conservation] = endgame_yield(scratch(), pl.zoo_cards[i], p);
      e.card_appeal += appeal;
      e.card_cp += conservation;
    }
    const bool one_to_go = !s_.final_card_discarded;
    std::vector<int> ys;
    if (p == me_) {
      for (int i = 0; i < pl.n_final; ++i) {
        const int c = st_.final_cards[me_][i];
        if (valid_card(c)) ys.push_back(endgame_yield(scratch(), static_cast<CardIdx>(c), p).second);
      }
      double sum = 0;
      for (int y : ys) sum += y;
      if (one_to_go && ys.size() >= 2) sum -= *std::min_element(ys.begin(), ys.end());
      e.final_cp = sum;
      return e;
    }
    const std::vector<std::uint8_t> known = known_cards(st_, me_, false);
    for (int c = 0; c < num_cards(); ++c) {
      if (final_columns()[static_cast<std::size_t>(c)] < 0 || known[static_cast<std::size_t>(c)]) continue;
      ys.push_back(endgame_yield(scratch(), static_cast<CardIdx>(c), p).second);
    }
    const int held = pl.n_final;
    if (held == 0 || ys.empty()) return e;
    double mean = 0;
    for (int y : ys) mean += y;
    mean /= static_cast<double>(ys.size());
    if (ys.size() >= 2 && (one_to_go ? held >= 2 : held >= 1)) {
      double best_of_two = 0;
      int pairs = 0;
      for (std::size_t i = 0; i < ys.size(); ++i) {
        for (std::size_t j = i + 1; j < ys.size(); ++j, ++pairs) best_of_two += std::max(ys[i], ys[j]);
      }
      e.final_cp = best_of_two / pairs + (held - (one_to_go ? 2 : 1)) * mean;
    } else {
      e.final_cp = held * mean;
    }
    return e;
  }

  int projected_vp_of(int p) {
    const Player& pl = s_.players[p];
    const Endgame eg = endgame_points(p);
    return victory_points(pl.appeal + static_cast<int>(std::lround(eg.card_appeal)),
                          pl.conservation + static_cast<int>(std::lround(eg.final_cp + eg.card_cp)));
  }

  bool supported_base_proj_icon(int p, ProjIcon picon) const {
    for (int i = 0; i < s_.n_base_projects; ++i) {
      const CardIdx pc = s_.base_projects[i];
      if (card(pc).proj_icon != picon) continue;
      if (const ProjectTokens* t = s_.tokens_of(pc)) {
        for (int k = 0; k < 3; ++k) {
          if (t->slot[k] == p) return true;
        }
      }
    }
    return false;
  }

  int final_card_metric(CardIdx c, int p) const { return final_card_metric_on(s_, c, p); }

  int final_card_metric_on(const State& st_ref, CardIdx c, int p) const {
    const Player& pl = st_ref.players[p];
    const Zoo& zoo = pl.zoo;
    const IconCounts have = icons(pl);
    auto count_zoo = [&](bool (*fn)(CardIdx)) {
      int n = 0;
      for (int i = 0; i < pl.n_zoo_cards; ++i) n += fn(pl.zoo_cards[i]);
      return n;
    };
    auto unconn_terrain = [&](Terrain t) {
      int unc = 0;
      for (int cell = 0; cell < kMapCells; ++cell) {
        if (zoo.cell(cell).terrain != t || zoo.cell_owner[cell] != kNoBuilding) continue;
        bool adj = false;
        for (int nb : map_cell(cell).nbr) adj |= (nb >= 0 && zoo.cell_owner[nb] != kNoBuilding);
        unc += !adj;
      }
      return unc;
    };
    switch (card(c).id) {
      case 1: return count_zoo(is_large);
      case 2: return count_zoo(is_small);
      case 3: return have[kIcon_science];
      case 4: {
        bool border_ok = true;
        for (int cell = 0; cell < kMapCells; ++cell) {
          if (zoo.cell(cell).terrain == Terrain::kPlain && zoo.cell_owner[cell] == kNoBuilding && map_cell(cell).border) {
            border_ok = false;
          }
        }
        return (unconn_terrain(Terrain::kWater) == 0) + (unconn_terrain(Terrain::kRock) == 0) + border_ok +
               zoo.is_fully_covered();
      }
      case 5: return pl.projects_supported();
      case 6: {
        int empty = 0;
        for (int cell = 0; cell < kMapCells; ++cell) {
          empty += (zoo.cell(cell).terrain == Terrain::kPlain && zoo.cell_owner[cell] == kNoBuilding);
        }
        return empty;
      }
      case 7: return pl.reputation;
      case 8: return count_zoo(is_sponsor);
      case 9: {
        const IconCounts theirs = icons(st_ref.players[1 - p]);
        int more = 0;
        for (int k = 0; k < kNumAnimalCategories; ++k) more += have[k] > theirs[k];
        if (st_ref.marine_worlds) more += have[kIcon_sea_animal] > theirs[kIcon_sea_animal];
        return more;
      }
      case 10: return have[kIcon_rock];
      case 11: return have[kIcon_water];
      case 12: {
        std::vector<std::vector<std::pair<int, int>>> shapes;
        for (int b = 0; b < zoo.n_buildings; ++b) {
          std::vector<std::pair<int, int>> pts, best;
          for (int cell = 0; cell < kMapCells; ++cell) {
            if ((zoo.buildings[b].cells >> cell) & 1) pts.push_back({map_cell(cell).q, map_cell(cell).r});
          }
          for (int refl = 0; refl < 2; ++refl) {
            auto cur = pts;
            if (refl) for (auto& [q, r] : cur) std::swap(q, r);
            for (int rot = 0; rot < 6; ++rot) {
              auto norm = cur;
              std::sort(norm.begin(), norm.end());
              if (!norm.empty()) {
                const int q0 = norm[0].first, r0 = norm[0].second;
                for (auto& [q, r] : norm) { q -= q0; r -= r0; }
              }
              if (best.empty() || norm < best) best = norm;
              for (auto& [q, r] : cur) { const int nq = q + r, nr = -q; q = nq; r = nr; }
            }
          }
          if (std::find(shapes.begin(), shapes.end(), best) == shapes.end()) shapes.push_back(std::move(best));
        }
        return static_cast<int>(shapes.size());
      }
      case 13: {
        static constexpr ProjIcon kCont[kNumContinents] = {ProjIcon::kPIcon_africa, ProjIcon::kPIcon_americas,
                                                           ProjIcon::kPIcon_asia, ProjIcon::kPIcon_australia,
                                                           ProjIcon::kPIcon_europe};
        int best = 0;
        for (int k = 0; k < kNumContinents; ++k) {
          if (!supported_base_proj_icon(p, kCont[k])) best = std::max<int>(best, have[kContinentIcon0 + k]);
        }
        return best;
      }
      case 14: {
        static constexpr ProjIcon kCat[kNumAnimalCategories] = {
            ProjIcon::kPIcon_bird, ProjIcon::kPIcon_herbivore, ProjIcon::kPIcon_predator, ProjIcon::kPIcon_primate,
            ProjIcon::kPIcon_reptile, ProjIcon::kNone, ProjIcon::kNone};
        int best = 0;
        for (int k = 0; k < kNumAnimalCategories; ++k) {
          if (kCat[k] == ProjIcon::kNone || !supported_base_proj_icon(p, kCat[k])) best = std::max<int>(best, have[k]);
        }
        if (st_ref.marine_worlds && !supported_base_proj_icon(p, ProjIcon::kPIcon_sea_animal)) {
          best = std::max<int>(best, have[kIcon_sea_animal]);
        }
        return best;
      }
      case 15: return std::min(zoo.count(BuildingKind::kKiosk), zoo.count(BuildingKind::kPavilion));
      case 16: {
        int total = 0;
        for (int i = 0; i < pl.n_zoo_cards; ++i) {
          for (int r = 0; r < kNumReqs; ++r) total += card(pl.zoo_cards[i]).req[r];
        }
        return total;
      }
      case 17: {
        const IconCounts theirs = icons(st_ref.players[1 - p]);
        int more = 0;
        for (int k = 0; k < kNumContinents; ++k) {
          more += (have[kContinentIcon0 + k] + pl.partner_zoo_count(k)) > theirs[kContinentIcon0 + k];
        }
        return more;
      }
      default: return 0;
    }
  }

  bool animal_req_ok(int p, CardIdx c, bool use_ignore3) {
    if (!sr::animal_allowed(s_.players[p], c)) return false;
    if (s_.ignore3_active == use_ignore3) return sr::requirements_ok(s_, p, c);
    State& x = scratch();
    const bool saved = x.ignore3_active;
    x.ignore3_active = use_ignore3;
    const bool ok = sr::requirements_ok(x, p, c);
    x.ignore3_active = saved;
    return ok;
  }

  bool effective_ignore3(int p) const {
    return s_.marine_worlds &&
           ((p == s_.current && s_.ignore3_active) || (s_.players[p].gray_tiles & (1u << kGrayIgnore3)));
  }

  bool effective_animal_req_ok(int p, CardIdx c) { return animal_req_ok(p, c, effective_ignore3(p)); }

  bool effective_wild_icon(int p) const {
    return s_.marine_worlds &&
           ((p == s_.current && s_.wild_icon_active) || (s_.players[p].gray_tiles & (1u << kGrayWildIcon)));
  }

  std::array<bool, 3> effective_supportable_levels(int p, CardIdx project) {
    const bool wild = effective_wild_icon(p);
    if (s_.wild_icon_active == wild) return supportable_levels(s_, p, project);
    State& x = scratch();
    const bool saved = x.wild_icon_active;
    x.wild_icon_active = wild;
    const std::array<bool, 3> res = supportable_levels(x, p, project);
    x.wild_icon_active = saved;
    return res;
  }

  std::array<int, 3> effective_support_appeal_lost(int p, CardIdx project) {
    const bool wild = effective_wild_icon(p);
    if (s_.wild_icon_active == wild) return support_appeal_lost(s_, p, project);
    State& x = scratch();
    const bool saved = x.wild_icon_active;
    x.wild_icon_active = wild;
    const std::array<int, 3> res = support_appeal_lost(x, p, project);
    x.wild_icon_active = saved;
    return res;
  }

  // The best project level one Association action could support for p now ({conservation, appeal
  // the release takes}, the most victory points net): one it could support (in play, in its hand
  // as far as I know it, on the display within range with Association II), with a worker free for
  // it and the strength, X-tokens included.
  std::pair<int, int> best_project(int p) {
    const Player& pl = s_.players[p];
    const int workers = workers_needed(pl, kTaskProject);
    if (workers < 0 || workers > pl.active_workers()) return {0, 0};
    if (effective_strength(s_, p, kAssociation) + pl.xtokens < project_strength_needed(pl)) return {0, 0};
    std::vector<CardIdx> projects(s_.base_projects, s_.base_projects + s_.n_base_projects);
    projects.insert(projects.end(), s_.projects, s_.projects + s_.n_projects);
    for (int c = 0; c < num_cards(); ++c) {
      if (st_.hand[p][c] == 1 && card(static_cast<CardIdx>(c)).type == CardType::kProject) {
        projects.push_back(static_cast<CardIdx>(c));
      }
    }
    if (is_upgraded(s_, p, kAssociation)) {
      for (int i : cards_in_range(s_, p)) {
        const CardIdx c = s_.display[i];
        if (c != kNoCard && card(c).type == CardType::kProject && pl.money >= i + 1) projects.push_back(c);
      }
    }
    std::pair<int, int> best{0, 0};
    int best_vp = 0;
    bool found = false;
    for (CardIdx c : projects) {
      const std::array<int, 3> lost = effective_support_appeal_lost(p, c);
      const CardDef& d = card(c);
      for (int k = 0; k < d.n_slots; ++k) {
        if (lost[k] < 0) continue;
        int cp = 0;
        for (int i = 0; i < d.slots[k].n_rewards; ++i) {
          if (d.slots[k].rewards[i].reward == Reward::kRewardConservation) cp += d.slots[k].rewards[i].amount;
        }
        const int vp = victory_points(pl.appeal - lost[k], pl.conservation + cp);
        if (!found || vp > best_vp || (vp == best_vp && cp > best.first)) {
          best = {cp, lost[k]};
          best_vp = vp;
          found = true;
        }
      }
    }
    return best;
  }

  // The most appeal one Animals action could bring p now ({appeal, conservation printed with it}):
  // as many animals as its strength (X-tokens included) plays, from its hand as far as I know it
  // and from the display within range with Animals II, each playable, paid for and housed, no two
  // in one standard enclosure nor more than a special enclosure's free spaces in it.
  std::pair<int, int> best_animals(int p) {
    const Player& pl = s_.players[p];
    const int strength = std::clamp(effective_strength(s_, p, kAnimals) + pl.xtokens, 1, 5);
    const int n = animal_count(s_, p, strength);
    if (n <= 0) return {0, 0};
    const bool has_ign3 = effective_ignore3(p);
    struct Candidate {
      int appeal, conservation, cost;
      bool needs_ignore3;
      std::vector<Housing> homes;
    };
    std::vector<Candidate> cands;
    auto consider = [&](CardIdx c, int extra) {
      const CardDef& d = card(c);
      if (d.type != CardType::kAnimal) return;
      const bool ok_base = animal_req_ok(p, c, false);
      const bool ok_ign3 = !ok_base && has_ign3 && animal_req_ok(p, c, true);
      if (!ok_base && !ok_ign3) return;
      std::vector<Housing> homes = housings(pl, c);
      const int cost = animal_cost(pl, c) + extra;
      if (!homes.empty() && cost <= pl.money) {
        cands.push_back({d.appeal, d.conservation, cost, !ok_base, std::move(homes)});
      }
    };
    for (int c = 0; c < num_cards(); ++c) {
      if (st_.hand[p][c] == 1) consider(static_cast<CardIdx>(c), 0);
    }
    if (is_upgraded(s_, p, kAnimals)) {
      for (int i : cards_in_range(s_, p)) {
        if (s_.display[i] != kNoCard) consider(s_.display[i], i + 1);
      }
    }
    // Standard enclosures taken and special enclosure spaces used by the animals chosen so far. An
    // occupied standard enclosure is a home only for a flock animal joining it, which takes nothing.
    const Zoo& zoo = pl.zoo;
    std::vector<bool> taken(static_cast<std::size_t>(zoo.n_buildings), false);
    std::vector<int> used(static_cast<std::size_t>(zoo.n_buildings), 0);
    std::pair<int, int> best{0, 0};
    auto search = [&](auto&& self, std::size_t from, int left, int money, int appeal, int conservation,
                      bool ign3_left) -> void {
      if (std::make_pair(appeal, conservation) > best) best = {appeal, conservation};
      if (left == 0) return;
      for (std::size_t i = from; i < cands.size(); ++i) {
        const Candidate& a = cands[i];
        if (a.cost > money || (a.needs_ignore3 && !ign3_left)) continue;
        const bool next_ign3 = ign3_left && !a.needs_ignore3;
        for (const Housing& h : a.homes) {
          if (h.n_split >= 2) {
            bool fits = true;
            for (int k = 0; k < h.n_split; ++k) {
              const int sb = h.split_b[k];
              const Building& bb = zoo.buildings[sb];
              if (effective_capacity(pl, bb) - bb.used - used[static_cast<std::size_t>(sb)] < h.split_u[k]) {
                fits = false;
                break;
              }
            }
            if (!fits) continue;
            for (int k = 0; k < h.n_split; ++k) used[static_cast<std::size_t>(h.split_b[k])] += h.split_u[k];
            self(self, i + 1, left - 1, money - a.cost, appeal + a.appeal, conservation + a.conservation, next_ign3);
            for (int k = 0; k < h.n_split; ++k) used[static_cast<std::size_t>(h.split_b[k])] -= h.split_u[k];
            continue;
          }
          const Building& b = zoo.buildings[h.building];
          const auto at = static_cast<std::size_t>(h.building);
          if (b.kind == BuildingKind::kEnclosure) {
            if (b.occupied) {
              self(self, i + 1, left - 1, money - a.cost, appeal + a.appeal, conservation + a.conservation, next_ign3);
              break;
            }
            if (taken[at]) continue;
            taken[at] = true;
            self(self, i + 1, left - 1, money - a.cost, appeal + a.appeal, conservation + a.conservation, next_ign3);
            taken[at] = false;
          } else {
            if (effective_capacity(pl, b) - b.used - used[at] < h.spaces) continue;
            used[at] += h.spaces;
            self(self, i + 1, left - 1, money - a.cost, appeal + a.appeal, conservation + a.conservation, next_ign3);
            used[at] -= h.spaces;
          }
        }
      }
    };
    search(search, 0, n, pl.money, 0, 0, has_ign3);
    return best;
  }

  // Printed facts of an animal, sponsor or final scoring card, and what they mean now for its holder.
  void card_features(float* f, CardIdx c, const Where& w) {
    const CardDef& d = card(c);
    const int holder = holder_of(w);
    const bool animal = d.type == CardType::kAnimal, sponsor = d.type == CardType::kSponsor;
    f[cf::type + (animal ? 0 : sponsor ? 1 : 2)] = 1.0f;
    f[cf::cost] = d.cost / 36.0f;
    f[cf::size] = d.size / 5.0f;
    f[cf::appeal] = d.appeal / 10.0f;
    f[cf::conservation] = d.conservation / 5.0f;
    f[cf::reputation] = d.reputation / 5.0f;
    f[cf::level] = d.level / 6.0f;
    f[cf::human] = d.human ? 1.0f : 0.0f;
    const bool s250_mw = s_.marine_worlds && d.id == 250;
    f[cf::rock] = d.enc_rock / 2.0f;
    f[cf::water] = (s250_mw ? 2 : d.enc_water) / 2.0f;
    f[cf::no_standard] = animal && d.enc_standard < 0 ? 1.0f : 0.0f;
    for (int k = 0; k < d.n_special; ++k) {
      const int kind = static_cast<int>(d.special[k].kind) - 1;  // reptile house, aviary, petting zoo, aquarium
      f[cf::special + 2 * kind] = 1.0f;
      f[cf::special + 2 * kind + 1] = d.special[k].size / 5.0f;
    }
    const IconCounts eff_icons = mw::effective_card_icons(s_, c);
    for (int i = 0; i < kNumIcons; ++i) f[cf::tags + i] = eff_icons[i] / 2.0f;
    for (int r = 0; r < kNumReqs; ++r) {
      if (!d.req[r]) continue;
      f[cf::req + r] = r == kReqReputation ? d.min_reputation / static_cast<float>(kReputationMax)
                       : r == kReqAppeal ? d.max_appeal / 50.0f
                                         : d.req[r] / 2.0f;
    }
    for (int i = 0; i < d.n_abilities; ++i) {
      // One feature per keyword: 1 for a keyword without a number, (X + 1) / 6 for "keyword X".
      const Ability& ab = d.abilities[i];
      f[cf::ability + static_cast<int>(ab.keyword) - 1] = ability_number(ab) >= 0 ? (ab.value + 1) / 6.0f : 1.0f;
    }
    f[cf::effect + 0] = has_immediate(c) ? 1.0f : 0.0f;
    f[cf::effect + 1] = has_icon_trigger(c) ? 1.0f : 0.0f;
    f[cf::effect + 2] = has_income(c) ? 1.0f : 0.0f;
    f[cf::effect + 3] = has_endgame(c) ? 1.0f : 0.0f;
    f[cf::effect + 4] = d.lasting_effect ? 1.0f : 0.0f;
    {
      const int id = d.id;
      const bool icon_trig = has_icon_trigger(c);
      const bool build_hook = (id == 221 || id == 241 || id == 242 || id == 279);
      // cf::lasting_cat[0..11]: multi-label passive/lasting effect taxonomy (indices 244..255).
      if (icon_trig) f[cf::lasting_cat + 0] = 1.0f;
      switch (id) {
        case 210: case 211: case 213: case 217: case 219: case 221: case 241: case 242:
        case 269: case 279: case 280:
          f[cf::lasting_cat + 1] = 1.0f;  // Build / placement passive & free-build triggers
          break;
        default: break;
      }
      switch (id) {
        case 212: case 214: case 221: case 227: case 248: case 250: case 252: case 253:
        case 270: case 273:
          f[cf::lasting_cat + 2] = 1.0f;  // Action-card / token / post-action hooks
          break;
        default: break;
      }
      switch (id) {
        case 217: case 219: case 228: case 229: case 230: case 263:
          f[cf::lasting_cat + 3] = 1.0f;  // Requirement waiver / cost discount passive
          break;
        default: break;
      }
      switch (id) {
        case 202: case 203: case 204: case 206: case 215: case 216: case 218: case 224:
        case 268: case 270: case 273:
          f[cf::lasting_cat + 4] = 1.0f;  // Association / conservation project / donation modifier
          break;
        default: break;
      }
      switch (id) {
        case 201: case 202: case 249: case 252: case 268:
          f[cf::lasting_cat + 5] = 1.0f;  // Reputation / display / draw-reveal passive
          break;
        default: break;
      }
      if (has_income(c) && id != 220) f[cf::lasting_cat + 6] = 1.0f;  // Non-money / non-linear break income
      switch (id) {
        case 219: case 228: case 229: case 230: case 253: case 263: case 269: case 272: case 279:
          f[cf::lasting_cat + 7] = 1.0f;  // Special enclosure / animal-holding / housing passive
          break;
        default: break;
      }
      if (id == 215 || id == 218 || id == 227 || id == 253 || d.n_scoring > 0 ||
          (s_.marine_worlds && d.type == CardType::kEndgame && mw::final_scoring_thresholds(id, 0) >= 0)) {
        f[cf::lasting_cat + 8] = 1.0f;  // Card-token / threshold counter passive
      }
      switch (id) {
        case 13: case 17: case 207: case 210: case 211: case 212: case 213: case 214:
        case 225: case 226: case 262: case 268: case 269:
          f[cf::lasting_cat + 9] = 1.0f;  // Continent-linked passive
          break;
        default: break;
      }
      switch (id) {
        case 9: case 14: case 207: case 208:
        case 231: case 232: case 233: case 234: case 235: case 236: case 237: case 238: case 239: case 240:
        case 243: case 244: case 247: case 248: case 249: case 250: case 251: case 252: case 253:
        case 261: case 262: case 266: case 270: case 275:
          f[cf::lasting_cat + 10] = 1.0f;  // Animal-category-linked passive
          break;
        default: break;
      }
      switch (id) {
        case 3: case 17: case 201: case 202: case 203: case 204: case 208: case 209: case 222: case 273:
          f[cf::lasting_cat + 11] = 1.0f;  // Science / partner-zoo / university-linked passive
          break;
        default: break;
      }
      // cf::imm_inc_filter[0..3]: immediate/income/trigger/endgame filter (indices 256..259).
      bool scaling_imm = false;
      switch (id) {
        case 203: case 204: case 206: case 207: case 208: case 210: case 211: case 212: case 213: case 214:
        case 219: case 222: case 228: case 229: case 230: case 231: case 232: case 233: case 234: case 235:
        case 241: case 242: case 258: case 259: case 260: case 262: case 264: case 267: case 268: case 273:
        case 276:
          scaling_imm = true;
          break;
        default: break;
      }
      f[cf::imm_inc_filter + 0] = scaling_imm ? 1.0f : 0.0f;
      f[cf::imm_inc_filter + 1] = has_income(c) ? 1.0f : 0.0f;
      f[cf::imm_inc_filter + 2] = (icon_trig || build_hook) ? 1.0f : 0.0f;
      f[cf::imm_inc_filter + 3] = has_endgame(c) ? 1.0f : 0.0f;
    }
    if (d.building.present) {
      f[cf::building + 0] = 1.0f;
      f[cf::building + 1] = d.building.size / 5.0f;
      f[cf::building + 2] = d.building.rock / 2.0f;
      f[cf::building + 3] = (s250_mw ? 2 : d.building.water) / 2.0f;
      f[cf::building + 4] = d.building.min_border / 2.0f;
      f[cf::building + 5] = d.building.needs_adjacency ? 1.0f : 0.0f;
    }
    if (s_.marine_worlds && d.type == CardType::kEndgame && mw::final_scoring_thresholds(d.id, 0) >= 0) {
      for (int i = 0; i < 4; ++i) {
        int thresh = 24;
        for (int cnt = 1; cnt <= 24; ++cnt) {
          if (mw::final_scoring_thresholds(d.id, cnt) >= i + 1) {
            thresh = cnt;
            break;
          }
        }
        f[cf::scoring + 2 * i] = thresh / 24.0f;
        f[cf::scoring + 2 * i + 1] = (i + 1) / 4.0f;
      }
    } else {
      for (int i = 0; i < d.n_scoring; ++i) {
        f[cf::scoring + 2 * i] = d.scoring[i].threshold / 24.0f;
        f[cf::scoring + 2 * i + 1] = d.scoring[i].conservation / 4.0f;
      }
    }
    for (int p = 0; p < kPlayers; ++p) {
      const int n = card_tokens_get(s_.players[p], c);
      if (n <= 0) continue;
      if (d.id == 227) {
        if (n == kWazaSmall || n == kWazaLarge) f[cf::waza_mode + (n - 1)] = 1.0f;
      } else {
        f[cf::tokens] = n / 5.0f;
      }
    }

    const bool held = w.loc == cf::my_zoo || w.loc == cf::opp_zoo || w.loc == cf::my_final;
    int n_rel_linked = 0;
    if (w.loc == cf::my_final) {
      for (const FinalRel& fr : my_finals_) {
        if (fr.card == c) { set_rel_key(f, fr.rel_key); break; }
      }
    }
    if (w.display >= 0) {
      f[cf::post_refill_pos] = display_rank_[w.display] / static_cast<float>(kDisplaySize);
      f[cf::dies_on_break] = (display_rank_[w.display] > 0 && display_rank_[w.display] <= 2) ? 1.0f : 0.0f;
      if (w.display <= 1 || display_rank_[w.display] <= 2) {
        int waves_ahead = 0;
        for (int s = w.display + 1; s < kDisplaySize; ++s) {
          if (s_.display[s] != kNoCard && card(s_.display[s]).wave) ++waves_ahead;
        }
        const bool imm_break = (kBreakTrack - static_cast<int>(s_.break_pos)) <= 2;
        f[cf::wave_flush_risk] = imm_break ? 1.0f : std::min(1.0f, waves_ahead / 2.0f);
      }
    }
    if ((w.loc == cf::my_zoo || w.loc == cf::opp_zoo) && animal) {
      const int zp = w.loc == cf::my_zoo ? me_ : opp_;
      const Player& zpl = s_.players[zp];
      int home = -1;
      for (int i = 0; i < zpl.n_housing; ++i) {
        if (zpl.housing[i].card != c) continue;
        const int hb = zpl.housing[i].building;
        if (hb < 0 || hb >= zpl.zoo.n_buildings) continue;
        if (home < 0) home = hb;
        if (n_rel_linked < Enc::kRelLinkCount) set_rel_link(f, n_rel_linked++, enclosure_rel_key(zp == me_, hb));
      }
      if (home >= 0 && zpl.zoo.buildings[home].kind == BuildingKind::kEnclosure) {
        int occupants = 0;
        for (int i = 0; i < zpl.n_housing; ++i) occupants += zpl.housing[i].building == home;
        if (occupants == 1) {
          int fits = -1, sized = -1;
          for (int b = 0; b < zpl.zoo.n_buildings; ++b) {
            const Building& bb = zpl.zoo.buildings[b];
            if (bb.kind != BuildingKind::kEnclosure || !bb.occupied || effective_capacity(zpl, bb) < d.enc_standard) continue;
            if (sized < 0 || effective_capacity(zpl, bb) < effective_capacity(zpl, zpl.zoo.buildings[sized])) sized = b;
            if (terrain_ok(zpl, bb, d) &&
                (fits < 0 || effective_capacity(zpl, bb) < effective_capacity(zpl, zpl.zoo.buildings[fits]))) {
              fits = b;
            }
          }
          const int vac_b = fits >= 0 ? fits : sized >= 0 ? sized : home;
          const Building& vb = zpl.zoo.buildings[vac_b];
          f[cf::vacates_size] = effective_capacity(zpl, vb) / 5.0f;
          f[cf::vacates_rock] = zpl.zoo.adjacent_terrain(vb.cells, Terrain::kRock) > 0 ? 1.0f : 0.0f;
          f[cf::vacates_water] = zpl.zoo.adjacent_terrain(vb.cells, Terrain::kWater) > 0 ? 1.0f : 0.0f;
        }
      }
    }
    const bool me_hs = is_me_hand_or_stored(w);
    const bool me_alloc = !me_hs || is_card_allocated(c);
    f[cf::in_budget_plan] = (me_hs && is_card_allocated(c)) ? 1.0f : 0.0f;
    if (!held && (animal || sponsor)) {
      f[cf::unmet] = unmet_requirements(s_, holder, c) / 3.0f;
      play_features(f, c, holder, w.display, kHolderPlay);
      if (w.loc == cf::display) {
        f[cf::opp_in_range] = opp_in_range_[w.display] ? 1.0f : 0.0f;
        play_features(f, c, opp_, w.display, kOpponentPlay);
      }
      if (animal) {
        if (w.loc == cf::my_hand || w.loc == cf::display || w.loc == cf::public_list ||
            w.loc == cf::private_list || w.loc == cf::my_stored) {
          int linked[Enc::kRelLinkCount] = {-1, -1, -1, -1};
          auto add_b = [&](int b) {
            if (b < 0 || b >= kMaxBuildings || n_rel_linked >= Enc::kRelLinkCount) return;
            for (int k = 0; k < n_rel_linked; ++k) if (linked[k] == b) return;
            linked[n_rel_linked] = b;
            set_rel_link(f, n_rel_linked++, enclosure_rel_key(true, b));
          };
          for (const Housing& h : housings(s_.players[me_], c)) {
            if (h.n_split >= 2) {
              for (int k = 0; k < h.n_split; ++k) add_b(h.split_b[k]);
            } else {
              add_b(h.building);
            }
          }
        }
        const bool has_pl_now = f[cf::has_place] > 0.5f;
        if (has_pl_now) {
          f[cf::can_build_place] = 1.0f;
        } else {
          const bool b4 = s_.marine_worlds && action_variant(s_, holder, kBuild) == 4 && !s_.build4_terrain_used;
          const bool b1_plain = animal_placeable_mode(holder, c, false, false);
          const bool b1_all = b4 ? animal_placeable_mode(holder, c, false, true) : b1_plain;
          const bool b2_all = animal_placeable_mode(holder, c, true, b4);
          f[cf::can_build_place] = (b1_all || b2_all) ? 1.0f : 0.0f;
          f[cf::needs_build2_for_place] = (!b1_plain && (b1_all || b2_all)) ? 1.0f : 0.0f;
        }
        const Player& hpl = s_.players[holder];
        const int money_raw = (w.display >= 0 ? w.display + 1 : 0) + animal_cost(hpl, c);
        const bool has_pl = f[cf::has_place] > 0.5f, req_ok = f[cf::req_ok] > 0.5f;
        const int enc_sz = std::max(1, d.enc_standard > 0 ? static_cast<int>(d.enc_standard)
                                                          : (d.n_special ? static_cast<int>(d.special[0].size) : 0));
        const int raw_bnp = (has_pl ? 0 : 2 * enc_sz) + money_raw;
        f[cf::build_and_play_cost] = std::min(raw_bnp, 80) / 40.0f;
        f[cf::can_build_and_play] = (req_ok && hpl.money >= raw_bnp) ? 1.0f : 0.0f;
        if (w.loc == cf::display) {
          const Player& opl = s_.players[opp_];
          const int opp_money_raw = (w.display + 1) + animal_cost(opl, c);
          const bool opp_has_pl = f[cf::opp_has_place] > 0.5f, opp_req = f[cf::opp_req_ok] > 0.5f;
          const int opp_raw_bnp = (opp_has_pl ? 0 : 2 * enc_sz) + opp_money_raw;
          f[cf::opp_build_and_play_cost] = std::min(opp_raw_bnp, 80) / 40.0f;
          f[cf::opp_can_build_and_play] = (opp_req && opl.money >= opp_raw_bnp) ? 1.0f : 0.0f;
        }
        const int foe = 1 - holder;
        const Player& fpl = s_.players[foe];
        if (affected(s_, foe) && fpl.camouflage_left == 0) {
          bool hits = false;
          for (int i = 0; i < d.n_abilities; ++i) {
            switch (d.abilities[i].keyword) {
              case Keyword::kVENOM:
              case Keyword::kPILFERING_1:
              case Keyword::kHYPNOSIS:
                hits |= fpl.appeal > hpl.appeal;
                break;
              case Keyword::kCONSTRICTION:
                hits |= (fpl.appeal > hpl.appeal || fpl.conservation > hpl.conservation);
                break;
              case Keyword::kPILFERING_2:
                hits |= (fpl.appeal > hpl.appeal || (fpl.conservation >= 1 && fpl.conservation > hpl.conservation));
                break;
              default: break;
            }
          }
          f[cf::hits_opp_now] = hits ? 1.0f : 0.0f;
        }
      }
    }
    if (d.type == CardType::kEndgame && (w.loc == cf::my_final || w.loc == cf::private_list)) {
      const int metric = final_card_metric(c, holder);
      int cur_cp = 0, needed = 0, delta = 0;
      if (s_.marine_worlds && mw::final_scoring_thresholds(d.id, 0) >= 0) {
        cur_cp = std::min(4, mw::final_scoring_thresholds(d.id, metric));
        if (cur_cp < 4) {
          for (int cnt = metric + 1; cnt <= 24; ++cnt) {
            const int pts = std::min(4, mw::final_scoring_thresholds(d.id, cnt));
            if (pts > cur_cp) { needed = cnt - metric; delta = pts - cur_cp; break; }
          }
        }
      } else if (d.n_scoring > 0) {
        for (int i = 0; i < d.n_scoring; ++i) {
          if (metric >= d.scoring[i].threshold) {
            cur_cp = d.scoring[i].conservation;
          } else {
            needed = d.scoring[i].threshold - metric;
            delta = d.scoring[i].conservation - cur_cp;
            break;
          }
        }
      } else {
        cur_cp = std::min(4, metric);
        if (cur_cp < 4) { needed = 1; delta = 1; }
      }
      f[cf::final_progress] = std::min(metric, 30) / 15.0f;
      f[cf::final_to_next] = std::min(needed, 12) / 6.0f;
      f[cf::final_next_cp] = delta / 2.0f;
    }
    // What the card's end-of-game effect would score right now for the player holding it (me for
    // my final cards and the ones I am offered); a sponsor not yet in a zoo as if played now.
    if (has_endgame(c) && (held || w.loc == cf::private_list || (sponsor && me_alloc))) {
      State& x = scratch();
      Player& pl = x.players[holder];
      const bool add = sponsor && !held && pl.n_zoo_cards < kMaxZooCards;
      if (add) add_zoo_card(pl, c);
      const auto [appeal, conservation] = endgame_yield(x, c, holder);
      if (add) --pl.n_zoo_cards;
      f[cf::yield + 0] = conservation / 4.0f;
      f[cf::yield + 1] = appeal / 10.0f;
    }
    if (sponsor) sponsor_features(f, c, w, held);
    const bool me_cand = (w.loc == cf::my_hand || w.loc == cf::display || w.loc == cf::public_list ||
                          w.loc == cf::private_list || w.loc == cf::my_stored);
    if ((me_cand || w.loc == cf::my_zoo) && (animal || sponsor)) {
      const bool in_zoo_flag = (w.loc == cf::my_zoo);
      int proj_matches = 0;
      for (const ProjRel& pr : rel_projects_) {
        if (!proj_open_for_me(pr.card)) continue;
        if (card_advances_project(c, pr.card, in_zoo_flag)) {
          ++proj_matches;
          if (n_rel_linked < Enc::kRelLinkCount) set_rel_link(f, n_rel_linked++, pr.rel_key);
        }
      }
      if (me_cand && proj_matches > 0) f[cf::project_synergy] = std::min(1.0f, proj_matches / 3.0f);
      bool final_hit = false;
      for (const FinalRel& fr : my_finals_) {
        if (card_advances_final(c, fr.card, in_zoo_flag)) {
          final_hit = true;
          if (n_rel_linked < Enc::kRelLinkCount) set_rel_link(f, n_rel_linked++, fr.rel_key);
        }
      }
      if (final_hit) f[cf::final_card_synergy] = 1.0f;
    }
    f[cf::wave] = d.wave ? 1.0f : 0.0f;
    if (d.reef != ReefKind::kReefNone) f[cf::reef + static_cast<int>(d.reef) - 1] = 1.0f;
  }

  // Where play_features writes: the holder's columns, or the opponent's for a display card.
  struct PlayAt {
    int money_now, affordable, req_ok, has_place, strength_short;
  };
  static constexpr PlayAt kHolderPlay{cf::money_now, cf::affordable, cf::req_ok, cf::has_place, cf::strength_short};
  static constexpr PlayAt kOpponentPlay{cf::opp_money_now, cf::opp_affordable, cf::opp_req_ok, cf::opp_has_place,
                                        cf::opp_strength_short};

  // What playing animal or sponsor c now would take player p: money (with p's discounts and the
  // display folder), its conditions, a place for it in p's zoo, and action card strength.
  void play_features(float* f, CardIdx c, int p, int display, const PlayAt& at) {
    const Player& pl = s_.players[p];
    const bool animal = card(c).type == CardType::kAnimal;
    const int money = (display >= 0 ? display + 1 : 0) + (animal ? animal_cost(pl, c) : 0);
    f[at.money_now] = money / 36.0f;
    f[at.affordable] = pl.money >= money ? 1.0f : 0.0f;
    bool req_ok, has_place;
    if (animal) {
      req_ok = effective_animal_req_ok(p, c);
      has_place = !housings(pl, c).empty();
      f[at.strength_short] = strength_short(p, kAnimals, animals_strength_needed(pl));
    } else {
      req_ok = unmet_requirements(s_, p, c) == 0;
      bool has_building = false;
      const bool spot = !building_spots(s_, p, c, &has_building).empty();
      has_place = !has_building || spot;
      f[at.strength_short] = strength_short(p, kSponsors, sponsor_strength_needed(s_, p, c));
    }
    f[at.req_ok] = req_ok ? 1.0f : 0.0f;
    f[at.has_place] = has_place ? 1.0f : 0.0f;
  }

  // A sponsor's effects, measured by running the rules' effect code on a copy of the state: what
  // its immediate effect would give its holder if played now, what its break income pays the
  // holder (as if in its zoo when not yet there), and what each icon that triggers it brings.
  void sponsor_features(float* f, CardIdx c, const Where& w, bool held) {
    auto part = [](int v, float top) { return std::min(static_cast<float>(std::max(v, 0)), top) / top; };
    const bool income = has_income(c), immediate = !held && has_immediate(c);
    if (income || immediate) {
      const int p = holder_of(w);
      auto guard = guarded_scratch();
      State& x = guard.x;
      Player& pl = x.players[p];
      if (!held) add_zoo_card(pl, c);  // the effects run with the card in the zoo
      struct Mark { int money, appeal, conservation, xtokens, workers, frames; };
      auto mark = [&] { return Mark{pl.money, pl.appeal, pl.conservation, pl.xtokens, pl.workers, x.stack_n}; };
      // Cards to take and free buildings come as frames pushed on the stack.
      auto pushed = [&](const Mark& m, FrameKind kind) {
        int n = 0;
        for (int i = m.frames; i < x.stack_n; ++i) n += x.stack[i].kind == kind && x.stack[i].player == p;
        return n;
      };
      if (income) {
        const Mark m = mark();
        income_effect(x, c, p);
        f[cf::income + 0] = part(pl.money - m.money, 10.0f);
        f[cf::income + 1] = part(pl.conservation - m.conservation, 2.0f);
        f[cf::income + 2] = part(pl.xtokens - m.xtokens, 2.0f);
        f[cf::income + 3] = part(pushed(m, FrameKind::take_card), 2.0f);
      }
      if (immediate) {
        const Mark m = mark();
        immediate_effect(x, c, p);
        f[cf::immediate + 0] = part(pl.money - m.money, 20.0f);
        f[cf::immediate + 1] = part(pl.appeal - m.appeal, 10.0f);
        f[cf::immediate + 2] = part(pl.conservation - m.conservation, 5.0f);
        f[cf::immediate + 3] = part(pushed(m, FrameKind::take_card), 2.0f);
        f[cf::immediate + 4] = part(pl.workers - m.workers, 2.0f);
        f[cf::immediate + 5] = part(pushed(m, FrameKind::free_build), 2.0f);
      }
    }
    if (has_icon_trigger(c)) {
      const IconTriggerSpec t = icon_trigger_spec(c);
      if (t.icon >= 0) f[cf::trigger_icon + t.icon] = 1.0f;
      f[cf::trigger_any] = t.any_zoo ? 1.0f : 0.0f;
      if (t.amount > 0) {
        switch (t.kind) {
          case EffectKind::kEffMoney: f[cf::trigger_gain + 0] = t.amount / 3.0f; break;
          case EffectKind::kEffAppeal: f[cf::trigger_gain + 1] = t.amount / 2.0f; break;
          case EffectKind::kEffConservation: f[cf::trigger_gain + 2] = static_cast<float>(t.amount); break;
          case EffectKind::kEffReputation: f[cf::trigger_gain + 3] = static_cast<float>(t.amount); break;
          case EffectKind::kEffXtoken: f[cf::trigger_gain + 4] = static_cast<float>(t.amount); break;
          default: throw std::logic_error("arknova encoder: an icon trigger gain without a feature");
        }
      } else {
        f[cf::trigger_gain + (t.free_building ? 5 : t.card_pick ? 6 : 7)] = 1.0f;  // 7: an ability
      }
    }
  }

  void project_features(float* f, CardIdx c, const Where& w) {
    const CardDef& d = card(c);
    if (proj_rel_key_[c] > 0) set_rel_key(f, proj_rel_key_[c]);
    const Player& mine = s_.players[me_];
    f[jf::category + static_cast<int>(d.proj_category) - 1] = 1.0f;
    f[jf::icon + static_cast<int>(d.proj_icon) - 1] = 1.0f;
    for (int k = 0; k < d.n_slots; ++k) {
      const ProjectSlot& slot = d.slots[k];
      const int req = mw::effective_project_slot_req(s_, c, k);
      if (req >= 0) f[jf::level_required + k] = req / 8.0f;
      if (slot.size_min >= 0) f[jf::level_size_min + k] = slot.size_min / 5.0f;
      if (slot.size_max >= 0) f[jf::level_size_max + k] = slot.size_max / 5.0f;
      for (int i = 0; i < slot.n_rewards; ++i) {
        const int at = slot.rewards[i].reward == Reward::kRewardConservation ? jf::level_conservation : jf::level_reputation;
        f[at + k] += slot.rewards[i].amount / 5.0f;
      }
    }
    if (d.id >= 134 && d.id <= 139) f[jf::plan_bonus + (d.id - 134)] = 1.0f;
    for (int i = 0; i < d.n_play_bonus; ++i) {
      const Effect& e = d.play_bonus[i];
      if (e.kind != EffectKind::kEffMoney && e.kind != EffectKind::kEffAppeal &&
          e.kind != EffectKind::kEffConservation && e.kind != EffectKind::kEffReputation) {
        continue;
      }
      const int at = e.kind == EffectKind::kEffMoney ? 0 : e.kind == EffectKind::kEffAppeal ? 1
                     : e.kind == EffectKind::kEffConservation ? 2 : 3;
      f[jf::play_bonus + at] += e.amount / (at < 2 ? 10.0f : 5.0f);
    }
    if (const ProjectTokens* pt = s_.tokens_of(c)) {
      for (int k = 0; k < d.n_slots; ++k) {
        const int at = pt->slot[k] == -1 ? jf::occupied_free : pt->slot[k] == me_ ? jf::occupied_me
                       : pt->slot[k] == opp_ ? jf::occupied_opp : jf::occupied_blocked;
        f[at + k] = 1.0f;
      }
    }
    const bool p_managed = (w.loc == jf::in_play || w.loc == cf::my_hand || w.loc == cf::my_stored || w.loc == cf::display);
    f[jf::in_budget_plan] = (p_managed && alloc_proj_[c]) ? 1.0f : 0.0f;
    const std::array<bool, 3> can_me = effective_supportable_levels(me_, c),
                              can_opp = effective_supportable_levels(opp_, c);
    for (int k = 0; k < 3; ++k) {
      f[jf::can_me + k] = can_me[k] ? 1.0f : 0.0f;
      f[jf::can_opp + k] = can_opp[k] ? 1.0f : 0.0f;
    }
    const Player& opp = s_.players[opp_];
    const int have_me = project_icon_count(mine, d.proj_icon);
    const int have_opp = project_icon_count(opp, d.proj_icon);
    f[jf::count_me] = have_me / 8.0f;
    f[jf::count_opp] = have_opp / 8.0f;
    for (int k = 0; k < d.n_slots; ++k) {
      const int req = mw::effective_project_slot_req(s_, c, k);
      if (req >= 0) {
        f[jf::deficit_me + k] = std::max(0, req - have_me) / 5.0f;
        f[jf::deficit_opp + k] = std::max(0, req - have_opp) / 5.0f;
      }
    }
    const bool raw_aff = (w.display < 0 || mine.money >= w.display + 1);
    f[jf::affordable] = raw_aff ? 1.0f : 0.0f;
    const int holder = holder_of(w);
    f[jf::strength_short] = strength_short(holder, kAssociation, project_strength_needed(s_.players[holder]));
    const bool opp_aff = w.display < 0 || opp.money >= w.display + 1;
    f[jf::opp_affordable] = opp_aff ? 1.0f : 0.0f;
    f[jf::opp_strength_short] = strength_short(opp_, kAssociation, project_strength_needed(opp));
    f[jf::opp_assoc_strength] = effective_strength(s_, opp_, kAssociation) / 5.0f;
    f[jf::opp_active_workers] = opp.active_workers() / static_cast<float>(kMaxWorkers);
    const bool opp_has_worker = workers_needed(opp, kTaskProject) >= 0;
    const bool opp_has_str = effective_strength(s_, opp_, kAssociation) + opp.xtokens >= project_strength_needed(opp);
    bool opp_can_any = false;
    for (int k = 0; k < 3; ++k) opp_can_any |= can_opp[k];
    f[jf::opp_project_ready] = (opp_has_worker && opp_has_str && opp_aff && opp_can_any) ? 1.0f : 0.0f;
    const std::array<int, 3> lost_me = effective_support_appeal_lost(me_, c),
                             lost_opp = effective_support_appeal_lost(opp_, c);
    for (int k = 0; k < 3; ++k) {
      f[jf::appeal_lost + k] = std::max(0, lost_me[k]) / 10.0f;
      f[jf::opp_appeal_lost + k] = std::max(0, lost_opp[k]) / 10.0f;
    }
    f[jf::worker_cost_two] = mine.workers_out[kTaskProject] > 0 ? 1.0f : 0.0f;
    const ProjectTokens* pt = s_.tokens_of(c);
    int top_open = -1;
    for (int k = 0; k < d.n_slots; ++k) {
      if (!pt || pt->slot[k] == -1) { top_open = k; break; }
    }
    if (top_open >= 0 && top_open < 3 && can_opp[top_open]) f[jf::opp_can_snipe_top] = 1.0f;
    const bool is_rel = d.proj_category == ProjCategory::kProjRelease;
    f[jf::is_release_project] = is_rel ? 1.0f : 0.0f;
    if (is_rel) {
      int min_loss = 999, best_k = -1;
      for (int k = 0; k < d.n_slots; ++k) {
        if (can_me[k] && lost_me[k] >= 0 && lost_me[k] < min_loss) {
          min_loss = lost_me[k];
          best_k = k;
        }
      }
      if (best_k >= 0) {
        f[jf::has_releasable_animal] = 1.0f;
        f[jf::release_min_appeal_loss] = std::min(min_loss, 15) / 15.0f;
        CardIdx best_a = alloc_proj_rel_[c] > 0 ? static_cast<CardIdx>(alloc_proj_rel_[c] - 1) : kNoCard;
        if (best_a == kNoCard) {
          int best_app = 999;
          for (CardIdx a : sr::releasable(mine, c, best_k)) {
            const int app = std::min<int>(mine.appeal, card(a).appeal);
            if (app < best_app) { best_app = app; best_a = a; }
          }
        }
        if (best_a != kNoCard) {
          bool flips = false;
          for (int i = 0; i < mine.n_housing; ++i) {
            if (mine.housing[i].card != best_a) continue;
            const int hb = mine.housing[i].building;
            if (hb >= 0 && hb < mine.zoo.n_buildings && mine.zoo.buildings[hb].kind == BuildingKind::kEnclosure) {
              const bool leaver_flock = has_flock_keyword(best_a);
              bool kept = false;
              for (int j = 0; j < mine.n_housing; ++j) {
                if (j == i || mine.housing[j].building != hb) continue;
                if (leaver_flock || !has_flock_keyword(mine.housing[j].card)) { kept = true; break; }
              }
              if (!kept) { flips = true; break; }
            }
          }
          f[jf::release_flips_enclosure] = flips ? 1.0f : 0.0f;
        }
      }
    }
    if (proj_open_for_me(c)) {
      int n_rel = 0;
      bool has_rep_reward = false;
      for (int k = 0; k < d.n_slots; ++k) {
        if (pt && pt->slot[k] != -1) continue;
        for (int i = 0; i < d.slots[k].n_rewards; ++i) {
          if (d.slots[k].rewards[i].reward == Reward::kRewardReputation) has_rep_reward = true;
        }
      }
      for (const FinalRel& fr : my_finals_) {
        const int fid = card(fr.card).id;
        if (fid == 5 || (fid == 7 && has_rep_reward)) {
          if (n_rel < Enc::kRelLinkCount) set_rel_link(f, n_rel++, fr.rel_key);
        }
      }
    }
  }

  bool has_legal_placement(int p, BuildingKind kind, int size, int need_rock, int need_water,
                           bool build2, bool allow_one_terrain) {
    const std::uint64_t key = (static_cast<std::uint64_t>(p) & 1ull) |
                              ((static_cast<std::uint64_t>(kind) & 0xfull) << 1) |
                              ((static_cast<std::uint64_t>(size) & 0xfull) << 5) |
                              ((static_cast<std::uint64_t>(need_rock) & 0x3ull) << 9) |
                              ((static_cast<std::uint64_t>(need_water) & 0x3ull) << 11) |
                              ((build2 ? 1ull : 0ull) << 13) |
                              ((allow_one_terrain ? 1ull : 0ull) << 14);
    for (const auto& e : place_cache_) if (e.key == key) return e.ok;
    const Player& pl = s_.players[p];
    PlacementQuery q;
    q.kind = kind;
    q.size = size;
    q.need_rock = need_rock;
    q.need_water = need_water;
    q.build2 = build2;
    q.any_terrain = sr::ignores_terrain(pl);
    q.allow_one_terrain = allow_one_terrain;
    const bool ok = !pl.zoo.legal_placements(q).empty();
    place_cache_.push_back({key, ok});
    return ok;
  }

  bool animal_placeable_mode(int p, CardIdx c, bool build2, bool allow_one_terrain) {
    const CardDef& d = card(c);
    if (d.enc_standard > 0) {
      const int nw = (s_.marine_worlds && d.id == 250) ? 2 : d.enc_water;
      if (has_legal_placement(p, BuildingKind::kEnclosure, d.enc_standard, d.enc_rock, nw, build2, allow_one_terrain)) {
        return true;
      }
    }
    for (int k = 0; k < d.n_special; ++k) {
      switch (d.special[k].kind) {
        case SpecialKind::kPettingZoo:
          if (has_legal_placement(p, BuildingKind::kPettingZoo, 3, 0, 0, build2, allow_one_terrain)) return true;
          break;
        case SpecialKind::kReptileHouse:
          if (build2 && has_legal_placement(p, BuildingKind::kReptileHouse, 5, 0, 0, true, allow_one_terrain)) return true;
          break;
        case SpecialKind::kAviary:
          if (build2 && has_legal_placement(p, BuildingKind::kAviary, 5, 0, 0, true, allow_one_terrain)) return true;
          break;
        case SpecialKind::kAquarium:
          if (s_.marine_worlds && d.special[k].size <= 2 &&
              has_legal_placement(p, BuildingKind::kSmallAquarium, 2, 0, 1, build2, allow_one_terrain)) return true;
          if (s_.marine_worlds &&
              has_legal_placement(p, BuildingKind::kLargeAquarium, 5, 0, 1, build2, allow_one_terrain)) return true;
          break;
        default: break;
      }
    }
    return false;
  }

  bool proj_open_for_me(CardIdx pc) const {
    const ProjectTokens* pt = s_.tokens_of(pc);
    if (!pt) return true;
    const CardDef& pj = card(pc);
    bool mine = false, has_open = false;
    for (int k = 0; k < pj.n_slots; ++k) {
      if (pt->slot[k] == me_) mine = true;
      if (pt->slot[k] == -1) has_open = true;
    }
    if (!has_open) return false;
    if (mine && !(pj.proj_category == ProjCategory::kProjRelease && sr::multi_support_release(s_.players[me_]))) {
      return false;
    }
    return true;
  }

  bool card_advances_project(CardIdx c, CardIdx pc, bool in_my_zoo) const {
    const CardDef& d = card(c);
    const CardDef& pj = card(pc);
    if (d.type != CardType::kAnimal && d.type != CardType::kSponsor) return false;
    const ProjectTokens* pt = s_.tokens_of(pc);
    if (pj.proj_category == ProjCategory::kProjRelease) {
      if (d.type != CardType::kAnimal || !project_icon_is_plain(pj.proj_icon) ||
          !d.tags[project_icon(pj.proj_icon)]) return false;
      for (int k = 0; k < pj.n_slots; ++k) {
        if (pt && pt->slot[k] != -1) continue;
        const int lo = pj.slots[k].size_min >= 0 ? pj.slots[k].size_min : 0;
        const int hi = pj.slots[k].size_max >= 0 ? pj.slots[k].size_max : 99;
        if (d.size >= lo && d.size <= hi) return true;
      }
      return false;
    }
    if (in_my_zoo) return false;
    if (pj.proj_category == ProjCategory::kProjBreed) {
      return d.type == CardType::kAnimal && project_icon_is_plain(pj.proj_icon) && d.tags[project_icon(pj.proj_icon)] > 0;
    }
    const IconCounts eff = mw::effective_card_icons(s_, c);
    if (project_icon_is_plain(pj.proj_icon)) return eff[project_icon(pj.proj_icon)] > 0;
    if (pj.proj_icon == ProjIcon::kPIconAllAnimals) {
      const IconCounts have = icons(s_.players[me_]);
      for (int k = 0; k < kNumAnimalCategories; ++k) if (eff[k] > 0 && have[k] == 0) return true;
      return s_.marine_worlds && eff[kIcon_sea_animal] > 0 && have[kIcon_sea_animal] == 0;
    }
    if (pj.proj_icon == ProjIcon::kPIconAllContinents) {
      const IconCounts have = icons(s_.players[me_]);
      for (int k = 0; k < kNumContinents; ++k) {
        if (eff[kContinentIcon0 + k] > 0 && have[kContinentIcon0 + k] == 0) return true;
      }
      return false;
    }
    if (pj.proj_icon == ProjIcon::kPIconAnimalSize2) return d.type == CardType::kAnimal && d.size <= 2;
    if (pj.proj_icon == ProjIcon::kPIconAnimalSize4) return d.type == CardType::kAnimal && d.size >= 4;
    return false;
  }

  bool card_advances_final(CardIdx c, CardIdx fc, bool in_my_zoo) {
    const CardDef& d = card(c);
    const int fid = card(fc).id;
    if (fid == 7 && d.reputation > 0) return true;
    if (fid == 12 && d.building.present) return true;
    State& x = scratch();
    Player& xpl = x.players[me_];
    if (!in_my_zoo) {
      if (xpl.n_zoo_cards >= kMaxZooCards) return false;
      const int m0 = final_card_metric_on(x, fc, me_);
      add_zoo_card(xpl, c);
      const int m1 = final_card_metric_on(x, fc, me_);
      --xpl.n_zoo_cards;
      return m1 > m0;
    }
    int pos = -1;
    for (int i = 0; i < xpl.n_zoo_cards; ++i) {
      if (xpl.zoo_cards[i] == c) { pos = i; break; }
    }
    if (pos < 0) return false;
    const int m1 = final_card_metric_on(x, fc, me_);
    for (int i = pos + 1; i < xpl.n_zoo_cards; ++i) xpl.zoo_cards[i - 1] = xpl.zoo_cards[i];
    --xpl.n_zoo_cards;
    const int m0 = final_card_metric_on(x, fc, me_);
    for (int i = xpl.n_zoo_cards; i > pos; --i) xpl.zoo_cards[i] = xpl.zoo_cards[i - 1];
    xpl.zoo_cards[pos] = c;
    ++xpl.n_zoo_cards;
    return m1 > m0;
  }

  // A private copy of the core for end-of-game effects, which write the score they award.
  State& scratch() {
    if (!scratch_) scratch_.emplace(s_);
    return *scratch_;
  }

  struct ScratchGuard {
    State& x;
    const State& s;
    ~ScratchGuard() { x = s; }
  };

  // Borrows scratch() assuming it equals s_, and restores it to s_ on scope exit.
  ScratchGuard guarded_scratch() { return {scratch(), s_}; }

  int rem_main_turns_of(int p) const {
    if (s_.end_by < 0) return 99;
    bool has_turn = (s_.stack_n == 0 && s_.current == p);
    int extra = 0;
    for (int i = 0; i < s_.stack_n; ++i) {
      const Frame& fr = s_.stack[i];
      if (fr.player != p) continue;
      if (fr.kind == FrameKind::turn) has_turn = true;
      if (fr.kind == FrameKind::extra_action) ++extra;
    }
    if (s_.current == p) {
      for (int d = 0; d < s_.turn_depth; ++d) {
        for (int i = 0; i < s_.turns[d].n_after; ++i) {
          if (s_.turns[d].after[i].kind == FrameKind::extra_action) ++extra;
        }
      }
    }
    const int base = (s_.current == p) ? (has_turn ? 1 : 0) : ((s_.final_turns > 0 && s_.end_by != p) ? 1 : 0);
    return base + extra;
  }

  int sponsor_est_vp(int p, CardIdx c, double* out_score = nullptr) {
    const Player& pl = s_.players[p];
    const CardDef& d = card(c);
    int da = d.appeal, dc = d.conservation, dm = 0;
    if (has_endgame(c)) {
      State& x = scratch();
      Player& xpl = x.players[p];
      const bool added = xpl.n_zoo_cards < kMaxZooCards;
      if (added) add_zoo_card(xpl, c);
      const auto [ea, ec] = endgame_yield(x, c, p);
      if (added) --xpl.n_zoo_cards;
      da += ea;
      dc += ec;
    }
    if (has_immediate(c)) {
      auto guard = guarded_scratch();
      State& x = guard.x;
      Player& xpl = x.players[p];
      if (xpl.n_zoo_cards < kMaxZooCards) add_zoo_card(xpl, c);
      immediate_effect(x, c, p);
      da += std::max(0, xpl.appeal - pl.appeal);
      dc += std::max(0, xpl.conservation - pl.conservation);
      dm += std::max(0, xpl.money - pl.money);
    }
    if (out_score) *out_score = da + 3.0 * dc + 0.5 * d.reputation + 0.1 * dm - 0.05 * d.level;
    return victory_points(pl.appeal + da, pl.conservation + dc) - pl.victory_points();
  }

  void init_greedy_budget() {
    const Player& mine = s_.players[me_];
    rem_turns_me_ = rem_main_turns_of(me_);
    int active_anim_plays = 0, active_spon_plays = 0, active_spon_bud = 0, active_assoc_bud = 0;
    bool active_assoc_proj = false;
    for (int i = 0; i < s_.stack_n; ++i) {
      const Frame& fr = s_.stack[i];
      if (fr.player != me_) continue;
      if (fr.kind == FrameKind::act_animals) active_anim_plays += std::max<int>(0, fr.d[fd::animals_remaining]);
      if (fr.kind == FrameKind::act_sponsors) {
        active_spon_plays = std::max(active_spon_plays, is_upgraded(s_, me_, kSponsors) ? 3 : 1);
        active_spon_bud = std::max<int>(active_spon_bud, fr.d[sponsors_budget]);
      }
      if (fr.kind == FrameKind::paid_sponsor) { ++active_spon_plays; active_spon_bud = 99; }
      if (fr.kind == FrameKind::act_association && !(fr.d[fd::assoc_used] >> kTaskProject & 1)) {
        active_assoc_proj = true;
        active_assoc_bud = std::max<int>(active_assoc_bud, fr.d[fd::assoc_remaining]);
      }
      if (fr.kind == FrameKind::ab_project) { active_assoc_proj = true; active_assoc_bud = 99; }
    }
    if (s_.end_by >= 0) {
      allow_anim_turns_ = allow_spon_turns_ = allow_assoc_turns_ = 0;
      if (rem_turns_me_ > 0) {
        const auto [aa, ac] = best_animals(me_);
        const int vp_anim = (aa > 0 || ac > 0)
                                ? std::max(0, victory_points(mine.appeal + aa, mine.conservation + ac) - mine.victory_points())
                                : -1;
        const auto [pc, plost] = best_project(me_);
        const int vp_assoc = (pc > 0)
                                 ? std::max(0, victory_points(mine.appeal - plost, mine.conservation + pc) - mine.victory_points())
                                 : -1;
        int vp_spon = -1;
        for (int c = 0; c < num_cards(); ++c) {
          const CardIdx ci = static_cast<CardIdx>(c);
          if (st_.hand[me_][c] != 1 || card(ci).type != CardType::kSponsor) continue;
          if (unmet_requirements(s_, me_, ci) != 0) continue;
          bool has_b = false;
          if (building_spots(s_, me_, ci, &has_b).empty() && has_b) continue;
          if (effective_strength(s_, me_, kSponsors) + mine.xtokens < sponsor_strength_needed(s_, me_, ci)) continue;
          vp_spon = std::max(vp_spon, std::max(0, sponsor_est_vp(me_, ci)));
        }
        struct Cat { int vp, tie; int* dst; };
        std::array<Cat, 3> cats = {{{vp_anim, 2, &allow_anim_turns_},
                                    {vp_assoc, 1, &allow_assoc_turns_},
                                    {vp_spon, 0, &allow_spon_turns_}}};
        std::sort(cats.begin(), cats.end(), [](const Cat& a, const Cat& b) {
          return a.vp != b.vp ? a.vp > b.vp : a.tie > b.tie;
        });
        int left = rem_turns_me_;
        for (auto& cat : cats) {
          if (left > 0 && cat.vp >= 0) { *cat.dst = 1; --left; }
        }
      }
    }
    init_greedy_cards_and_projects(active_anim_plays, active_spon_plays, active_spon_bud,
                                   active_assoc_proj, active_assoc_bud);
  }

  void init_greedy_cards_and_projects(int active_anim_plays, int active_spon_plays, int active_spon_bud,
                                      bool active_assoc_proj, int active_assoc_bud) {
    const Player& mine = s_.players[me_];
    int rem_x = mine.xtokens, rem_money = mine.money;
    const int anim_str = std::clamp(effective_strength(s_, me_, kAnimals) + rem_x, 1, 5);
    const int anim_per_turn = std::max(1, animal_count(s_, me_, anim_str));
    int rem_anim_plays = (s_.end_by >= 0) ? (active_anim_plays + allow_anim_turns_ * anim_per_turn) : 99;
    int rem_spon_plays = (s_.end_by >= 0)
                             ? (active_spon_plays + allow_spon_turns_ * (is_upgraded(s_, me_, kSponsors) ? 2 : 1))
                             : 3;
    int rem_bnp = (s_.end_by < 0) ? 2 : ((rem_turns_me_ >= 2 && allow_anim_turns_ > 0) ? 1 : 0);
    bool used_std[kMaxBuildings] = {};
    int rem_spec[kMaxBuildings] = {};
    for (int b = 0; b < mine.zoo.n_buildings; ++b) {
      const Building& bb = mine.zoo.buildings[b];
      if (bb.kind != BuildingKind::kEnclosure) rem_spec[b] = std::max(0, effective_capacity(mine, bb) - bb.used);
    }
    struct Cand { CardIdx c; double score; };
    std::vector<Cand> cands;
    bool seen[kCardSlots] = {};
    auto push_cand = [&](int raw_c) {
      if (!valid_card(raw_c) || seen[raw_c]) return;
      const CardIdx ci = static_cast<CardIdx>(raw_c);
      const CardDef& d = card(ci);
      if (d.type != CardType::kAnimal && d.type != CardType::kSponsor) return;
      seen[raw_c] = true;
      double sc = 0.0;
      if (d.type == CardType::kAnimal) {
        sc = d.appeal + 3.0 * d.conservation + 0.5 * d.reputation - 0.1 * animal_cost(mine, ci);
      } else {
        sponsor_est_vp(me_, ci, &sc);
      }
      int proj_matches = 0;
      if (!rel_projects_.empty()) {
        for (const ProjRel& pr : rel_projects_) {
          if (proj_open_for_me(pr.card) && card_advances_project(ci, pr.card, false)) ++proj_matches;
        }
      } else {
        bool p_seen[kCardSlots] = {};
        auto chk_p = [&](CardIdx pc) {
          if (!valid_card(pc) || card(pc).type != CardType::kProject || p_seen[pc]) return;
          p_seen[pc] = true;
          if (proj_open_for_me(pc) && card_advances_project(ci, pc, false)) ++proj_matches;
        };
        for (int i = 0; i < s_.n_base_projects; ++i) chk_p(s_.base_projects[i]);
        for (int i = 0; i < s_.n_projects; ++i) chk_p(s_.projects[i]);
        for (int c = 0; c < num_cards(); ++c) if (st_.hand[me_][c] == 1) chk_p(static_cast<CardIdx>(c));
        for (int i = 0; i < mine.n_stored; ++i) chk_p(static_cast<CardIdx>(st_.stored[me_][i]));
      }
      bool final_hit = false;
      for (const FinalRel& fr : my_finals_) {
        if (card_advances_final(ci, fr.card, false)) { final_hit = true; break; }
      }
      sc += 3.0 * proj_matches + (final_hit ? 3.0 : 0.0);
      cands.push_back({ci, sc});
    };
    for (int c = 0; c < num_cards(); ++c) if (st_.hand[me_][c] == 1) push_cand(c);
    for (int i = 0; i < mine.n_stored; ++i) push_cand(st_.stored[me_][i]);
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
      return a.score != b.score ? a.score > b.score : a.c < b.c;
    });
    bool ign3_avail = effective_ignore3(me_), anim_x_paid = (active_anim_plays > 0);
    for (const Cand& item : cands) {
      allocate_one_card(item.c, rem_money, rem_x, rem_anim_plays, rem_spon_plays, rem_bnp,
                        active_spon_plays, active_spon_bud, used_std, rem_spec, ign3_avail, anim_x_paid);
    }
    init_greedy_projects(active_assoc_proj, active_assoc_bud, rem_money, rem_x);
  }

  void allocate_one_card(CardIdx c, int& rem_money, int& rem_x, int& rem_anim_plays, int& rem_spon_plays,
                         int& rem_bnp, int active_spon_plays, int& active_spon_bud, bool* used_std,
                         int* rem_spec, bool& ign3_avail, bool& anim_x_paid) {
    const Player& mine = s_.players[me_];
    const CardDef& d = card(c);
    if (d.type == CardType::kSponsor) {
      if (rem_spon_plays <= 0 || unmet_requirements(s_, me_, c) != 0) return;
      bool has_b = false;
      if (building_spots(s_, me_, c, &has_b).empty() && has_b) return;
      const int need_s = sponsor_strength_needed(s_, me_, c);
      if (active_spon_plays > 0) {
        if (need_s > active_spon_bud) return;
        if (is_upgraded(s_, me_, kSponsors)) active_spon_bud -= need_s;
      } else {
        const int base_s = s_.end_by >= 0 ? effective_strength(s_, me_, kSponsors)
                                          : std::max(5, effective_strength(s_, me_, kSponsors));
        const int lack_x = std::max(0, need_s - base_s);
        if (lack_x > rem_x) return;
        if (s_.end_by >= 0) rem_x -= lack_x;
      }
      --rem_spon_plays;
      alloc_sponsor_[c] = true;
      return;
    }
    if (rem_anim_plays <= 0) return;
    const bool ok_base = animal_req_ok(me_, c, false);
    const bool ok_ign3 = !ok_base && ign3_avail && animal_req_ok(me_, c, true);
    if (!ok_base && !ok_ign3) return;
    const int lack_anim_x = (s_.end_by >= 0 && !anim_x_paid)
                                ? std::max(0, animals_strength_needed(mine) - effective_strength(s_, me_, kAnimals))
                                : 0;
    if (lack_anim_x > rem_x) return;
    const int cost = animal_cost(mine, c);
    const std::vector<Housing> homes = housings(mine, c);
    if (cost <= rem_money) {
      for (const Housing& h : homes) {
        if (h.n_split >= 2) {
          bool ok = true;
          for (int k = 0; k < h.n_split; ++k) ok &= rem_spec[h.split_b[k]] >= h.split_u[k];
          if (!ok) continue;
          for (int k = 0; k < h.n_split; ++k) rem_spec[h.split_b[k]] -= h.split_u[k];
        } else if (mine.zoo.buildings[h.building].kind == BuildingKind::kEnclosure) {
          if (!mine.zoo.buildings[h.building].occupied) {
            if (used_std[h.building]) continue;
            used_std[h.building] = true;
          }
        } else {
          if (rem_spec[h.building] < h.spaces) continue;
          rem_spec[h.building] -= h.spaces;
        }
        rem_money -= cost;
        rem_x -= lack_anim_x;
        if (s_.end_by >= 0) anim_x_paid = true;
        if (ok_ign3) ign3_avail = false;
        --rem_anim_plays;
        alloc_place_[c] = true;
        return;
      }
    }
    if ( homes.empty() && rem_bnp > 0) {
      const bool b4 = s_.marine_worlds && action_variant(s_, me_, kBuild) == 4 && !s_.build4_terrain_used;
      const bool can_b = (b4 ? animal_placeable_mode(me_, c, false, true) : animal_placeable_mode(me_, c, false, false)) ||
                         (is_upgraded(s_, me_, kBuild) && animal_placeable_mode(me_, c, true, b4));
      const int enc_sz = std::max(1, d.enc_standard > 0 ? static_cast<int>(d.enc_standard)
                                                        : (d.n_special ? static_cast<int>(d.special[0].size) : 0));
      const int build_lack_x = std::max(0, enc_sz - effective_strength(s_, me_, kBuild));
      const int raw_bnp = 2 * enc_sz + cost;
      if (can_b && build_lack_x <= rem_x && rem_money >= raw_bnp) {
        rem_money -= raw_bnp;
        rem_x -= build_lack_x;
        --rem_bnp;
        --rem_anim_plays;
        if (ok_ign3) ign3_avail = false;
        alloc_bnp_[c] = true;
      }
    }
  }

  void init_greedy_projects(bool active_assoc_proj, int active_assoc_bud, int& rem_money, int& rem_x) {
    const Player& mine = s_.players[me_];
    const bool free_ab = top_ && top_->kind == FrameKind::ab_project && top_->player == me_;
    const int need_str = project_strength_needed(mine);
    const int lack_x = active_assoc_proj ? (active_assoc_bud >= need_str ? 0 : 99)
                                         : std::max(0, need_str - effective_strength(s_, me_, kAssociation));
    const bool str_ok = free_ab || (lack_x <= rem_x);
    int rem_assoc = (s_.end_by >= 0) ? ((active_assoc_proj || free_ab ? 1 : 0) + allow_assoc_turns_) : 99;
    if (!str_ok || rem_assoc <= 0) return;
    struct PCand { CardIdx c; int cp, disp; };
    std::vector<PCand> pcands;
    bool seen[kCardSlots] = {};
    auto add_p = [&](CardIdx pc, int disp) {
      if (!valid_card(pc) || card(pc).type != CardType::kProject || seen[pc]) return;
      seen[pc] = true;
      const auto can = effective_supportable_levels(me_, pc);
      const CardDef& d = card(pc);
      int best_cp = -1;
      for (int k = 0; k < d.n_slots; ++k) {
        if (!can[k]) continue;
        int cp = 0;
        for (int i = 0; i < d.slots[k].n_rewards; ++i) {
          if (d.slots[k].rewards[i].reward == Reward::kRewardConservation) cp += d.slots[k].rewards[i].amount;
        }
        best_cp = std::max(best_cp, cp);
      }
      if (best_cp >= 0) pcands.push_back({pc, best_cp, disp});
    };
    for (int i = 0; i < s_.n_base_projects; ++i) add_p(s_.base_projects[i], -1);
    for (int i = 0; i < s_.n_projects; ++i) add_p(s_.projects[i], -1);
    for (int c = 0; c < num_cards(); ++c) if (st_.hand[me_][c] == 1) add_p(static_cast<CardIdx>(c), -1);
    for (int i = 0; i < mine.n_stored; ++i) add_p(static_cast<CardIdx>(st_.stored[me_][i]), -1);
    if (is_upgraded(s_, me_, kAssociation)) {
      for (int i : cards_in_range(s_, me_)) if (s_.display[i] != kNoCard) add_p(s_.display[i], i);
    }
    std::sort(pcands.begin(), pcands.end(), [](const PCand& a, const PCand& b) {
      return a.cp != b.cp ? a.cp > b.cp : a.c < b.c;
    });
    finish_greedy_projects(pcands, free_ab, lack_x, rem_assoc, rem_money, rem_x);
  }

  template <typename Vec>
  void finish_greedy_projects(const Vec& pcands, bool free_ab, int lack_x, int rem_assoc,
                              int& rem_money, int& rem_x) {
    Player sim_pl = s_.players[me_];
    bool used_rel_zoo[kCardSlots] = {};
    bool paid_x = false;
    for (const auto& item : pcands) {
      if (rem_assoc <= 0) break;
      const int need_w = free_ab ? 0 : workers_needed(sim_pl, kTaskProject);
      if (need_w < 0 || need_w > sim_pl.active_workers()) break;
      if (item.disp >= 0 && rem_money < item.disp + 1) continue;
      if (!paid_x && !free_ab && lack_x > rem_x) break;
      auto can = effective_supportable_levels(me_, item.c);
      CardIdx chosen_rel = kNoCard;
      if (card(item.c).proj_category == ProjCategory::kProjRelease) {
        int best_loss = 999;
        for (int k = 0; k < 3; ++k) {
          if (!can[k]) continue;
          CardIdx lvl_a = kNoCard;
          int lvl_app = 999;
          for (CardIdx a : sr::releasable(s_.players[me_], item.c, k)) {
            if (used_rel_zoo[a]) continue;
            const int app = std::min<int>(s_.players[me_].appeal, card(a).appeal);
            if (app < lvl_app) { lvl_app = app; lvl_a = a; }
          }
          if (lvl_a == kNoCard) can[k] = false;
          else if (lvl_app < best_loss) { best_loss = lvl_app; chosen_rel = lvl_a; }
        }
      }
      if (!can[0] && !can[1] && !can[2]) continue;
      alloc_proj_[item.c] = true;
      alloc_proj_can_[item.c] = can;
      if (chosen_rel != kNoCard) {
        used_rel_zoo[chosen_rel] = true;
        alloc_proj_rel_[item.c] = 1 + static_cast<int>(chosen_rel);
      }
      if (item.disp >= 0) rem_money -= (item.disp + 1);
      if (!paid_x && !free_ab) { rem_x -= lack_x; paid_x = true; }
      if (!free_ab) sim_pl.workers_out[kTaskProject] += need_w;
      --rem_assoc;
      free_ab = false;
    }
    const int next_w = workers_needed(sim_pl, kTaskProject);
    proj_workers_left_ok_ = (rem_assoc > 0 && next_w >= 0 && next_w <= sim_pl.active_workers());
  }

  bool is_me_hand_or_stored(const Where& w) const { return w.loc == cf::my_hand || w.loc == cf::my_stored; }
  bool is_card_allocated(CardIdx c) const { return alloc_place_[c] || alloc_bnp_[c] || alloc_sponsor_[c]; }

  int rem_turns_me_ = 99, allow_anim_turns_ = 99, allow_spon_turns_ = 99, allow_assoc_turns_ = 99;
  bool alloc_place_[kCardSlots] = {}, alloc_bnp_[kCardSlots] = {}, alloc_sponsor_[kCardSlots] = {};
  bool alloc_proj_[kCardSlots] = {}, proj_workers_left_ok_ = false;
  std::array<bool, 3> alloc_proj_can_[kCardSlots] = {};
  int alloc_proj_rel_[kCardSlots] = {};
  struct ProjRel { CardIdx card; int rel_key; bool in_play; };
  struct FinalRel { CardIdx card; int rel_key; };
  struct PlaceCacheEntry { std::uint64_t key; bool ok; };
  std::vector<float>* out_;
  const ArknovaBeliefTracker::PublicMemory* mem_ = nullptr;
  std::shared_ptr<const ArknovaPublicMemory> ext_mem_;
  int proj_rel_key_[kCardSlots] = {};
  std::vector<ProjRel> rel_projects_;
  std::vector<FinalRel> my_finals_;
  std::vector<PlaceCacheEntry> place_cache_;
  bool in_range_[kDisplaySize] = {};
  bool opp_in_range_[kDisplaySize] = {};
  int display_rank_[kDisplaySize] = {};
  std::optional<State> scratch_;
};

// The encoding relies on these properties of the card table; a card that breaks one would be
// encoded ambiguously, so refuse to start.
void check_card_table() {
  int valued[kNumKeywords + 1] = {};  // 0 unseen, 1 always with a number, 2 never
  int final_cards = 0;
  for (int i = 0; i < num_cards(); ++i) {
    const CardDef& d = card(static_cast<CardIdx>(i));
    const std::string name = d.name;
    final_cards += d.type == CardType::kEndgame;
    if (d.type == CardType::kAnimal && (d.size < 1 || d.size > kAnimalSizes)) {
      throw std::logic_error("arknova encoder: animal size outside the pool columns: " + name);
    }
    for (int k = 0; k < d.n_abilities; ++k) {
      const int kw = static_cast<int>(d.abilities[k].keyword);
      if (kw < 1 || kw > kNumKeywords) throw std::logic_error("arknova encoder: unknown ability keyword on " + name);
      if (d.abilities[k].keyword == Keyword::kICONIC_ANIMAL) {
        const int continent = d.abilities[k].value;
        if (continent < 0 || continent >= kNumContinents || !d.tags[kContinentIcon0 + continent]) {
          throw std::logic_error("arknova encoder: an Iconic Animal without its continent icon: " + name);
        }
      }
      const int v = ability_number(d.abilities[k]);
      if (v > 5) throw std::logic_error("arknova encoder: ability number above 5 on " + name);
      const int kind = v >= 0 ? 1 : 2;
      if (valued[kw] && valued[kw] != kind) {
        throw std::logic_error("arknova encoder: a keyword appears with and without a number: " + name);
      }
      valued[kw] = kind;
    }
    for (int k = 0; k < d.n_special; ++k) {
      if (d.special[k].kind == SpecialKind::kNone) throw std::logic_error("arknova encoder: bad special enclosure on " + name);
    }
    if (d.type == CardType::kSponsor && has_icon_trigger(static_cast<CardIdx>(i))) {
      const IconTriggerSpec t = icon_trigger_spec(static_cast<CardIdx>(i));
      const bool step = t.kind == EffectKind::kEffConservation || t.kind == EffectKind::kEffReputation ||
                        t.kind == EffectKind::kEffXtoken;
      if (t.icon >= kNumIcons || (t.kind == EffectKind::kEffMoney && t.amount > 3) ||
          (t.kind == EffectKind::kEffAppeal && t.amount > 2) || (step && t.amount > 1) ||
          (t.amount > 0 && !step && t.kind != EffectKind::kEffMoney && t.kind != EffectKind::kEffAppeal)) {
        throw std::logic_error("arknova encoder: icon trigger outside its features: " + name);
      }
    }
    if (d.type != CardType::kProject) continue;
    if (d.proj_category == ProjCategory::kNone || d.proj_icon == ProjIcon::kNone || d.n_slots != 3) {
      throw std::logic_error("arknova encoder: project without category, icon or 3 levels: " + name);
    }
    for (int k = 0; k < d.n_play_bonus; ++k) {
      const EffectKind e = d.play_bonus[k].kind;
      if (d.proj_category != ProjCategory::kProjPlan && e != EffectKind::kEffMoney && e != EffectKind::kEffAppeal &&
          e != EffectKind::kEffConservation && e != EffectKind::kEffReputation) {
        throw std::logic_error("arknova encoder: play bonus kind without a feature: " + name);
      }
    }
  }
  if (final_cards != kFinalCardTypes) throw std::logic_error("arknova encoder: unseen_final needs one column per final card");
}

struct FeatureDesc {
  const char* name;
  int offset;
  int width;
};
#define ARKNOVA_DESC_TABLE(table, ns, FEATURES)                \
  const FeatureDesc table[] = {FEATURES(ARKNOVA_DESC_##ns)};
#define ARKNOVA_DESC_gf(name, width) {#name, gf::name, width},
#define ARKNOVA_DESC_df(name, width) {#name, df::name, width},
#define ARKNOVA_DESC_pf(name, width) {#name, pf::name, width},
#define ARKNOVA_DESC_af(name, width) {#name, af::name, width},
#define ARKNOVA_DESC_cf(name, width) {#name, cf::name, width},
#define ARKNOVA_DESC_jf(name, width) {#name, jf::name, width},
#define ARKNOVA_DESC_xf(name, width) {#name, xf::name, width},
#define ARKNOVA_DESC_ef(name, width) {#name, ef::name, width},
#define ARKNOVA_DESC_rf(name, width) {#name, rf::name, width},
ARKNOVA_DESC_TABLE(kGlobalDesc, gf, ARKNOVA_GLOBAL_FEATURES)
ARKNOVA_DESC_TABLE(kDecisionDesc, df, ARKNOVA_DECISION_FEATURES)
ARKNOVA_DESC_TABLE(kPlayerDesc, pf, ARKNOVA_PLAYER_FEATURES)
ARKNOVA_DESC_TABLE(kActionCardDesc, af, ARKNOVA_ACTION_CARD_FEATURES)
ARKNOVA_DESC_TABLE(kCardDesc, cf, ARKNOVA_CARD_FEATURES)
ARKNOVA_DESC_TABLE(kProjectDesc, jf, ARKNOVA_PROJECT_FEATURES)
ARKNOVA_DESC_TABLE(kCellDesc, xf, ARKNOVA_CELL_FEATURES)
ARKNOVA_DESC_TABLE(kEnclosureDesc, ef, ARKNOVA_ENCLOSURE_FEATURES)
ARKNOVA_DESC_TABLE(kRewardDesc, rf, ARKNOVA_REWARD_FEATURES)
#undef ARKNOVA_DESC_TABLE

template <std::size_t N>
void append_type(std::string& out, const char* name, const FeatureDesc (&table)[N]) {
  out += std::string("{\"name\":\"") + name + "\",\"features\":[";
  for (std::size_t i = 0; i < N; ++i) {
    if (i) out += ',';
    out += std::string("[\"") + table[i].name + "\"," + std::to_string(table[i].offset) + "," +
           std::to_string(table[i].width) + "]";
  }
  out += "]}";
}

void append_range(std::string& out, const char* name, int base, int count, bool last = false) {
  out += std::string("[\"") + name + "\"," + std::to_string(base) + "," + std::to_string(count) + "]";
  if (!last) out += ',';
}

}  // namespace

ArknovaTokenEncoder::ArknovaTokenEncoder() {
  static_assert(kTokenDim <= 272, "ArknovaTokenEncoder::kTokenDim must stay <= 272");
  static_assert(kTokenDim % 8 == 0, "ArknovaTokenEncoder::kTokenDim must stay 8-aligned");
  check_card_table();
  layout_.variable_tokens = true;
  layout_.token_positions = true;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kTokenTypeCount;
  layout_.num_entity_ids = kNumEntities;
  layout_.num_pointer_heads = kNumHeads;
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.action_token.assign(atom::kNumAtoms, -1);
  layout_.action_head.assign(atom::kNumAtoms, -1);
  layout_.num_anchor_ids = kNumAnchors;
  layout_.anchor_action.assign(static_cast<std::size_t>(kNumAnchors * kNumHeads), -1);
  auto bind = [this](int anchor, int head, int a) {
    layout_.anchor_action[static_cast<std::size_t>(anchor * kNumHeads + head)] = a;
  };
  for (int c = 0; c < kCardSlots; ++c) {
    bind(kAnchorHand + c, kHeadTake, atom::kHand + c);
    bind(kAnchorHand + c, kHeadDiscard, atom::kHandDiscard + c);
    bind(kAnchorZoo + c, kHeadTake, atom::kZoo + c);
    bind(kAnchorZoo + c, kHeadDiscard, atom::kZooGive + c);
  }
  for (int i = 0; i < kDisplaySize; ++i) {
    bind(kAnchorDisplay + i, kHeadTake, atom::kDisplayTake + i);
    bind(kAnchorDisplay + i, kHeadDiscard, atom::kDisplayDiscard + i);
    bind(kAnchorDisplay + i, kHeadSnap, atom::kDisplaySnap + i);
    bind(kAnchorDisplay + i, kHeadMark, atom::kDisplayMark + i);
  }
  for (int i = 0; i < atom::kProjectSlots; ++i) bind(kAnchorProject + i, kHeadTake, atom::kProject + i);
  for (int i = 0; i < atom::kPublicSlots; ++i) bind(kAnchorPublic + i, kHeadTake, atom::kPublic + i);
  for (int i = 0; i < kPrivateCards; ++i) bind(kAnchorPrivate + i, kHeadTake, atom::kPrivate + i);
  for (int i = 0; i < kMaxFinalCards; ++i) bind(kAnchorFinal + i, kHeadDiscard, atom::kFinal + i);
  for (int i = 0; i < kMapPackSlots; ++i) bind(kAnchorStored + i, kHeadTake, atom::kStored + i);
  for (int b = 0; b < kMaxBuildings; ++b) bind(kAnchorBuilding + b, kHeadTake, atom::kBuilding + b);
  for (int c = 0; c < kMapCells; ++c) {
    for (int h = 0; h < atom::kCellHeads; ++h) bind(kAnchorCell + c, h, atom::cell(c, h));
  }
  for (int act = 0; act < kNumActions; ++act) {
    for (int x = 0; x < atom::kMaxX; ++x) bind(kAnchorActionCard + act, x, atom::kAct + act * atom::kMaxX + x);
  }
  for (int r = 0; r < kNumMapTokens; ++r) bind(kAnchorMapReward + r, kHeadTake, atom::kMapToken + r);
}

std::string ArknovaTokenEncoder::layout_json() {
  std::string out = "{\"token_dim\":" + std::to_string(kTokenDim) + ",\"header\":" + std::to_string(kHeader) +
                    ",\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"has_position\",\"q\",\"r\"]," +
                    "\"num_heads\":" + std::to_string(kNumHeads) + ",\"types\":[";
  append_type(out, "global", kGlobalDesc);
  out += ',';
  append_type(out, "decision", kDecisionDesc);
  out += ',';
  append_type(out, "player", kPlayerDesc);
  out += ',';
  append_type(out, "action_card", kActionCardDesc);
  out += ',';
  append_type(out, "card", kCardDesc);
  out += ',';
  append_type(out, "project", kProjectDesc);
  out += ',';
  append_type(out, "cell", kCellDesc);
  out += ',';
  append_type(out, "enclosure", kEnclosureDesc);
  out += ',';
  append_type(out, "reward", kRewardDesc);
  out += ',';
  append_type(out, "display_card", kCardDesc);
  out += ',';
  append_type(out, "my_zoo_card", kCardDesc);
  out += ',';
  append_type(out, "opp_card", kCardDesc);
  out += "],\"entities\":[";
  append_range(out, "card", kEntityCard, kCardSlots);
  append_range(out, "action_card", kEntityAction, kNumActions, true);
  out += "],\"anchors\":[";  // anchor ids, i.e. 1 + index
  append_range(out, "hand", 1 + kAnchorHand, kCardSlots);
  append_range(out, "zoo", 1 + kAnchorZoo, kCardSlots);
  append_range(out, "display", 1 + kAnchorDisplay, kDisplaySize);
  append_range(out, "project", 1 + kAnchorProject, atom::kProjectSlots);
  append_range(out, "public_list", 1 + kAnchorPublic, atom::kPublicSlots);
  append_range(out, "private_list", 1 + kAnchorPrivate, kPrivateCards);
  append_range(out, "final", 1 + kAnchorFinal, kMaxFinalCards);
  append_range(out, "stored", 1 + kAnchorStored, kMapPackSlots);
  append_range(out, "enclosure", 1 + kAnchorBuilding, kMaxBuildings);
  append_range(out, "cell", 1 + kAnchorCell, kMapCells);
  append_range(out, "action_card", 1 + kAnchorActionCard, kNumActions);
  append_range(out, "map_reward", 1 + kAnchorMapReward, kNumMapTokens, true);
  out += "],\"relation_key_column\":" + std::to_string(kRelKeyCol) +
         ",\"relation_link_column\":" + std::to_string(kRelLinkCol) +
         ",\"relation_link_count\":" + std::to_string(kRelLinkCount) +
         ",\"relation_max_id\":" + std::to_string(kRelMaxId) + "}";
  return out;
}

void ArknovaTokenEncoder::encode_features(const IGameState& masked_state, int perspective_player,
                                          const IBeliefTracker* tracker, std::vector<float>* out) const {
  const auto& st = checked_cast<ArknovaState>(masked_state);
  if (perspective_player < 0 || perspective_player >= kPlayers) {
    throw std::invalid_argument("arknova encoder: perspective out of range");
  }
  const State& s = st.synced_core();
  const int me = perspective_player, opp = 1 - me;
  Writer w(st, me, tracker, out);

  w.global_token();
  w.decision_token();
  w.player_token(me);
  w.player_token(opp);
  w.action_card_tokens(me);
  w.action_card_tokens(opp);

  for (int c = 0; c < num_cards(); ++c) {
    if (st.hand[me][c] == 1) w.card_token(c, {cf::my_hand, kAnchorHand + c, atom::kHand + c, atom::kHandDiscard + c});
  }
  int unseen = s.players[opp].hand_size;
  for (int c = 0; c < num_cards(); ++c) {
    if (st.hand[opp][c] != 1) continue;
    w.card_token(c, {cf::opp_hand});
    --unseen;
  }
  if (unseen < 0) throw std::logic_error("arknova encoder: more seen opponent hand cards than its hand size");
  for (int i = 0; i < unseen; ++i) w.card_token(kHiddenCard, {cf::opp_hand});
  for (int c = 0; c < num_cards(); ++c) {
    if (s.players[opp].maybe_tucked[c]) w.card_token(c, {cf::opp_maybe_tucked});
    if (s.players[opp].known_tucked[c]) w.card_token(c, {cf::opp_tucked});
  }
  for (int i = 0; i < kDisplaySize; ++i) {
    if (s.display[i] == kNoCard) continue;
    w.card_token(s.display[i], {cf::display, kAnchorDisplay + i, atom::kDisplayTake + i, -1, i});
  }
  for (int p : {me, opp}) {
    const Player& pl = s.players[p];
    for (int i = 0; i < pl.n_zoo_cards; ++i) {
      const int c = pl.zoo_cards[i];
      if (p == me) {
        w.card_token(c, {cf::my_zoo, kAnchorZoo + c, atom::kZoo + c});
      } else {
        w.card_token(c, {cf::opp_zoo});
      }
    }
  }
  if (w.top_) {
    const Frame& f = *w.top_;
    std::vector<int> list;
    if (f.kind == FrameKind::ab_hunter || (f.kind == FrameKind::ab_scuba && f.player == me)) {
      for (int j = 0; j < f.d[fd::cards_n]; ++j) list.push_back(f.d[fd::cards_list + j]);
    } else if (f.kind == FrameKind::ab_project) {
      list.assign(s.base_project_deck.begin(), s.base_project_deck.end());
    } else if (f.kind == FrameKind::ab_search_pet) {
      const std::vector<CardIdx> pets = mw::search_pet_candidates(s);
      list.assign(pets.begin(), pets.end());
    }
    // A Hunter reveal is a frame list, so it has at most kPublicSlots cards; the base project
    // pile only shrinks from the base project cards left after setup.
    if (static_cast<int>(list.size()) > atom::kPublicSlots) {
      throw std::logic_error("arknova encoder: public list longer than its slots");
    }
    for (int j = 0; j < static_cast<int>(list.size()); ++j) {
      w.card_token(list[j], {cf::public_list, kAnchorPublic + j, atom::kPublic + j});
    }
    // ab_scuba can reveal > kPrivateCards (Scuba Dive X), so its owner uses public_list / atom::kPublic.
    if (is_private_frame(f.kind) && f.kind != FrameKind::ab_scuba && f.player == me) {
      std::vector<int> frames = private_frames_of(s, me);
      const auto it = std::find(frames.begin(), frames.end(), s.stack_n - 1);
      if (it != frames.end()) {
        const int k = static_cast<int>(it - frames.begin());
        int n_off = -1, list_off = -1;
        private_list_offsets(f.kind, &n_off, &list_off);
        const int n = n_off >= 0 ? std::min<int>(f.d[n_off], kPrivateCards) : 0;
        for (int j = 0; j < n; ++j) {
          w.card_token(st.private_cards[me][k][j], {cf::private_list, kAnchorPrivate + j, atom::kPrivate + j});
        }
      }
    }
  }
  for (int i = 0; i < s.players[me].n_final; ++i) {
    w.card_token(st.final_cards[me][i], {cf::my_final, kAnchorFinal + i});
  }
  for (int i = 0; i < s.players[me].n_stored; ++i) {
    w.card_token(st.stored[me][i], {cf::my_stored, kAnchorStored + i, atom::kStored + i});
  }
  for (int i = 0; i < s.n_base_projects; ++i) {
    w.card_token(s.base_projects[i], {jf::in_play, kAnchorProject + i, atom::kProject + i});
  }
  for (int i = 0; i < s.n_projects; ++i) {
    const int slot = kBaseProjects + i;
    w.card_token(s.projects[i], {jf::in_play, kAnchorProject + slot, atom::kProject + slot});
  }
  w.cell_tokens();
  w.enclosure_tokens(me);
  w.enclosure_tokens(opp);
  w.reward_tokens();
}

}  // namespace board_ai::arknova
