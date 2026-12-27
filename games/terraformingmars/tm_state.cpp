#include "tm_state.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../../engine/core/masked_state.h"
#include "../../engine/core/schema_hash.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::terraformingmars {

namespace {

enum TMField : viz::FieldId {
  kFieldNumPlayers = 0,
  kFieldMapId,
  kFieldOptCorporateEra,
  kFieldOptDraft,
  kFieldOptBeginnerCorp,
  kFieldOptPrelude,
  kFieldGen,
  kFieldTemp,
  kFieldOxy,
  kFieldOceans,
  kFieldPhase,
  kFieldGameOver,
  kFieldWinner,
  kFieldCurrentPlayer,
  kFieldFirstPlayer,
  kFieldActionStep,
  kFieldDraftRound,
  kFieldDraftDir,
  kFieldDeckSize,
  kFieldDiscardSize,
  kFieldPreludeDeckSize,
  kFieldMilestonesClaimedCount,
  kFieldAwardsFundedCount,
  kFieldFreeCardPlayFlag,
  kFieldPayRem,
  kFieldPayMinRes,
  kFieldPayAllowSteel,
  kFieldPayAllowTitanium,
  kFieldPayAllowHeat,
  kFieldPayAllowMicrobe,
  kFieldPaySteelUsed,
  kFieldPayTitaniumUsed,
  kFieldPayHeatUsed,
  kFieldPayMicrobeUsed,
  kFieldPickMinCard,
  kFieldPickCount,
  kFieldOpTop,
  kFieldOpKind,
  kFieldOpPlayer,
  kFieldOpCardId,
  kFieldOpParam0,
  kFieldOpParam1,
  kFieldOpFlags,
  kFieldHexTile,
  kFieldHexOwner,
  kFieldLandClaim,
  kFieldMilestoneOwner,
  kFieldAwardFundedBy,
  kFieldPassed,
  kFieldSetupDone,
  kFieldDraftDone,
  kFieldLastForestDone,
  kFieldCorpOf,
  kFieldTr,
  kFieldRes,
  kFieldProd,
  kFieldTags,
  kFieldHandCount,
  kFieldEventCount,
  kFieldDrawPeekCount,
  kFieldIndenturedDiscount,
  kFieldReqLeewayNext,
  kFieldTerraformedThisGen,
  kFieldPlayedBy,
  kFieldCardRes,
  kFieldActiveUsed,
  kFieldCorpActive,
  kFieldPlayedPreludes,
  kFieldPlayedPreludeCount,
  kFieldHand,
  kFieldSetupCorps,
  kFieldSetupDeal,
  kFieldSetupKept,
  kFieldSetupCorpChoice,
  kFieldSetupKeptCount,
  kFieldPreludeDeal,
  kFieldPreludeHand,
  kFieldPreludePeek,
  kFieldDraftPool,
  kFieldDraftKept,
  kFieldDrawPeek,
  kFieldDiscard,
  kFieldDeck,
  kFieldPreludeDeck,
  kFieldCount,
};

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

void init_empty_data(TMStateData& d, const TMConfig& cfg) {
  d = TMStateData{};
  d.num_players = static_cast<std::int8_t>(cfg.num_players);
  d.map_id = (cfg.map_id >= 0 && cfg.map_id < kNumMaps) ? static_cast<std::int8_t>(cfg.map_id) : 0;
  d.opt_corporate_era = cfg.corporate_era ? 1 : 0;
  d.opt_draft = cfg.draft ? 1 : 0;
  d.opt_beginner_corp = cfg.beginner_corp ? 1 : 0;
  d.opt_prelude = cfg.prelude ? 1 : 0;

  d.op_player.fill(-1);
  d.op_card_id.fill(-1);
  d.hex_tile.fill(kTileEmpty);
  d.hex_owner.fill(-1);
  d.land_claim.fill(-1);
  d.milestone_owner.fill(-1);
  d.award_funded_by.fill(-1);

  d.played_by.fill(-1);
  d.card_res.fill(0);
  d.active_used.fill(0);
  d.corp_active.fill(0);
  d.played_prelude_count.fill(0);
  d.discard.fill(0);
  d.deck.fill(-1);
  d.prelude_deck.fill(-1);

  for (int p = 0; p < kNumPlayers; ++p) {
    d.corp_of[at(p)] = -1;
    d.tr[at(p)] = 20;
    d.res[at(p)].fill(0);
    d.prod[at(p)].fill(cfg.corporate_era ? 0 : 1);
    d.tags[at(p)].fill(0);
    d.played_preludes[at(p)].fill(-1);
    d.hand[at(p)].fill(0);
    d.setup_corps[at(p)].fill(-1);
    d.setup_deal[at(p)].fill(-1);
    d.setup_kept[at(p)].fill(-1);
    d.setup_corp_choice[at(p)] = -1;
    d.setup_kept_count[at(p)] = 0;
    d.prelude_deal[at(p)].fill(-1);
    d.prelude_hand[at(p)].fill(-1);
    d.prelude_peek[at(p)].fill(-1);
    d.draft_pool[at(p)].fill(-1);
    d.draft_kept[at(p)].fill(-1);
    d.draw_peek[at(p)].fill(-1);
  }
}

template <typename Array2D>
void hash_owner_only_2d(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                        int perspective, const Array2D& arr, int rows, int cols) {
  h.add(fid);
  const std::size_t stride = static_cast<std::size_t>(v.viewer_count());
  for (int p = 0; p < rows; ++p) {
    h.add(p);
    bool row_all_vis = true;
    const std::size_t base_slot = static_cast<std::size_t>(p) * static_cast<std::size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      if (v.data[(base_slot + static_cast<std::size_t>(c)) * stride + static_cast<std::size_t>(perspective)] == 0) {
        row_all_vis = false;
        break;
      }
    }
    if (row_all_vis) {
      h.add_pod_array(arr[at(p)].data(), static_cast<std::size_t>(cols));
    } else {
      for (int c = 0; c < cols; ++c) {
        if (v.data[(base_slot + static_cast<std::size_t>(c)) * stride + static_cast<std::size_t>(perspective)]) {
          h.add(arr[at(p)][at(c)]);
        } else {
          h.combine(kHiddenHashSentinel);
        }
      }
    }
  }
}

}  // namespace

const viz::VisibilitySchema& TMState::schema() {
  static const viz::VisibilitySchema s = []() {
    viz::VisibilitySchema sc;
    sc.n_players = kNumPlayers;
    viz::declare_field(sc, "num_players", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "map_id", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "opt_corporate_era", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "opt_draft", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "opt_beginner_corp", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "opt_prelude", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "gen", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "temp", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "oxy", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "oceans", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "phase", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "game_over", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "winner", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "current_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "first_player", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "action_step", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "draft_round", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "draft_dir", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "discard_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "prelude_deck_size", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "milestones_claimed_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "awards_funded_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "free_card_play_flag", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_rem", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_min_res", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_allow_steel", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_allow_titanium", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_allow_heat", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_allow_microbe", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_steel_used", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_titanium_used", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_heat_used", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pay_microbe_used", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pick_min_card", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "pick_count", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "op_top", viz::all_public({}, kNumPlayers));
    viz::declare_field(sc, "op_kind", viz::all_public({kMaxPendingOps}, kNumPlayers));
    viz::declare_field(sc, "op_player", viz::all_public({kMaxPendingOps}, kNumPlayers));
    viz::declare_field(sc, "op_card_id", viz::all_public({kMaxPendingOps}, kNumPlayers));
    viz::declare_field(sc, "op_param0", viz::all_public({kMaxPendingOps}, kNumPlayers));
    viz::declare_field(sc, "op_param1", viz::all_public({kMaxPendingOps}, kNumPlayers));
    viz::declare_field(sc, "op_flags", viz::all_public({kMaxPendingOps}, kNumPlayers));
    viz::declare_field(sc, "hex_tile", viz::all_public({kNumTharsisHexes}, kNumPlayers));
    viz::declare_field(sc, "hex_owner", viz::all_public({kNumTharsisHexes}, kNumPlayers));
    viz::declare_field(sc, "land_claim", viz::all_public({kNumTharsisHexes}, kNumPlayers));
    viz::declare_field(sc, "milestone_owner", viz::all_public({kMilestonesCount}, kNumPlayers));
    viz::declare_field(sc, "award_funded_by", viz::all_public({kAwardsCount}, kNumPlayers));
    viz::declare_field(sc, "passed", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "setup_done", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "draft_done", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "last_forest_done", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "corp_of", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "tr", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "res", viz::all_public({kNumPlayers, kNumStdRes}, kNumPlayers));
    viz::declare_field(sc, "prod", viz::all_public({kNumPlayers, kNumStdRes}, kNumPlayers));
    viz::declare_field(sc, "tags", viz::all_public({kNumPlayers, kNumTags}, kNumPlayers));
    viz::declare_field(sc, "hand_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "event_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "draw_peek_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "indentured_discount", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "req_leeway_next", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "terraformed_this_gen", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "played_by", viz::all_public({kNumProjectCards}, kNumPlayers));
    viz::declare_field(sc, "card_res", viz::all_public({kNumProjectCards}, kNumPlayers));
    viz::declare_field(sc, "active_used", viz::all_public({kNumProjectCards}, kNumPlayers));
    viz::declare_field(sc, "corp_active", viz::all_public({kNumCorporations}, kNumPlayers));
    viz::declare_field(sc, "played_preludes", viz::all_public({kNumPlayers, kMaxPreludeHand}, kNumPlayers));
    viz::declare_field(sc, "played_prelude_count", viz::all_public({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "hand", viz::owner_only_first_axis({kNumPlayers, kNumProjectCards}, kNumPlayers));
    viz::declare_field(sc, "setup_corps", viz::owner_only_first_axis({kNumPlayers, kMaxSetupCorps}, kNumPlayers));
    viz::declare_field(sc, "setup_deal", viz::owner_only_first_axis({kNumPlayers, kMaxSetupDeal}, kNumPlayers));
    viz::declare_field(sc, "setup_kept", viz::owner_only_first_axis({kNumPlayers, kMaxSetupDeal}, kNumPlayers));
    viz::declare_field(sc, "setup_corp_choice", viz::owner_only_first_axis({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "setup_kept_count", viz::owner_only_first_axis({kNumPlayers}, kNumPlayers));
    viz::declare_field(sc, "prelude_deal", viz::owner_only_first_axis({kNumPlayers, kMaxPreludeDeal}, kNumPlayers));
    viz::declare_field(sc, "prelude_hand", viz::owner_only_first_axis({kNumPlayers, kMaxPreludeHand}, kNumPlayers));
    viz::declare_field(sc, "prelude_peek", viz::owner_only_first_axis({kNumPlayers, kMaxPreludePeek}, kNumPlayers));
    viz::declare_field(sc, "draft_pool", viz::owner_only_first_axis({kNumPlayers, kMaxDraftCards}, kNumPlayers));
    viz::declare_field(sc, "draft_kept", viz::owner_only_first_axis({kNumPlayers, kMaxDraftCards}, kNumPlayers));
    viz::declare_field(sc, "draw_peek", viz::owner_only_first_axis({kNumPlayers, kMaxPeekCards}, kNumPlayers));
    viz::declare_field(sc, "discard", viz::all_hidden({kNumProjectCards}, kNumPlayers));
    viz::declare_field(sc, "deck", viz::all_hidden({kNumProjectCards}, kNumPlayers));
    viz::declare_field(sc, "prelude_deck", viz::all_hidden({kNumPreludes}, kNumPlayers));
    if (sc.fields.size() != static_cast<std::size_t>(kFieldCount)) {
      throw std::logic_error("TMState::schema field count mismatch");
    }
    return sc;
  }();
  return s;
}

TMState::TMState(TMConfig cfg) : config_(cfg) {
  reset_with_seed(0x544D3250ULL);
}

void TMState::reset_with_seed(std::uint64_t seed) {
  IGameState::reset_step_count_base();
  if (config_.num_players != kNumPlayers) {
    throw std::invalid_argument("TMState V1 supports num_players == 2");
  }
  init_empty_data(data, config_);

  std::mt19937_64 rng(board_ai::sanitize_seed(seed));
  auto fy_shuffle = [&rng](auto& vec) {
    for (int i = static_cast<int>(vec.size()) - 1; i > 0; --i) {
      const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
      std::swap(vec[at(i)], vec[at(j)]);
    }
  };

  if (config_.map_id >= 0 && config_.map_id < kNumMaps) {
    data.map_id = static_cast<std::int8_t>(config_.map_id);
  } else {
    data.map_id = static_cast<std::int8_t>(rng() % static_cast<std::uint64_t>(kNumMaps));
  }

  if (!config_.prelude || config_.mix_prelude_prob_pct <= 0) {
    data.opt_prelude = 0;
  } else if (config_.mix_prelude_prob_pct >= 100) {
    data.opt_prelude = 1;
  } else {
    const int pct = static_cast<int>(rng() % 100ULL);
    data.opt_prelude = (pct < config_.mix_prelude_prob_pct) ? 1 : 0;
  }
  const bool prelude_enabled = (data.opt_prelude != 0);

  std::vector<int> proj_pool;
  proj_pool.reserve(kNumProjectCards);
  for (int c = 0; c < kNumProjectCards; ++c) {
    if ((config_.corporate_era || !kCards[c].is_corporate_era) &&
        (prelude_enabled || !kCards[c].is_prelude_card)) {
      proj_pool.push_back(c);
    }
  }
  fy_shuffle(proj_pool);

  int proj_idx = 0;
  if (config_.beginner_corp) {
    for (int p = 0; p < kNumPlayers; ++p) {
      data.corp_of[at(p)] = 0;
      data.res[at(p)][kStdMC] = static_cast<std::int16_t>(kCorps[0].starting_mc);
      data.setup_done[at(p)] = 1;
      for (int k = 0; k < kMaxSetupDeal; ++k) {
        const int cid = proj_pool[at(proj_idx++)];
        data.hand[at(p)][at(cid)] = 1;
      }
      data.hand_count[at(p)] = kMaxSetupDeal;
    }
    data.phase = kPhaseMain;
    data.current_player = 0;
    data.action_step = 0;
  } else {
    std::vector<int> corp_pool;
    corp_pool.reserve(kNumCorporations - 1);
    for (int c = 1; c < kNumCorporations; ++c) {
      if ((config_.corporate_era || !kCorps[c].is_corporate_era) &&
          (prelude_enabled || !kCorps[c].is_prelude_corp)) {
        corp_pool.push_back(c);
      }
    }
    fy_shuffle(corp_pool);

    int corp_idx = 0;
    for (int p = 0; p < kNumPlayers; ++p) {
      std::array<std::int16_t, kMaxSetupCorps> dealt_corps{
          static_cast<std::int16_t>(corp_pool[at(corp_idx++)]),
          static_cast<std::int16_t>(corp_pool[at(corp_idx++)]),
      };
      std::sort(dealt_corps.begin(), dealt_corps.end());
      data.setup_corps[at(p)] = dealt_corps;

      std::array<std::int16_t, kMaxSetupDeal> dealt_cards{};
      for (int k = 0; k < kMaxSetupDeal; ++k) {
        dealt_cards[at(k)] = static_cast<std::int16_t>(proj_pool[at(proj_idx++)]);
      }
      std::sort(dealt_cards.begin(), dealt_cards.end());
      data.setup_deal[at(p)] = dealt_cards;
    }
    data.phase = kPhaseSetupCorp;
    data.current_player = 0;
  }

  if (prelude_enabled) {
    std::vector<int> prelude_pool(kNumPreludes);
    std::iota(prelude_pool.begin(), prelude_pool.end(), 0);
    fy_shuffle(prelude_pool);
    int pre_idx = 0;
    if (!config_.beginner_corp) {
      for (int p = 0; p < kNumPlayers; ++p) {
        std::array<std::int8_t, kMaxPreludeDeal> dealt_pre{};
        for (int k = 0; k < kMaxPreludeDeal; ++k) {
          dealt_pre[at(k)] = static_cast<std::int8_t>(prelude_pool[at(pre_idx++)]);
        }
        std::sort(dealt_pre.begin(), dealt_pre.end());
        data.prelude_deal[at(p)] = dealt_pre;
      }
    }
    const int pre_rem = static_cast<int>(prelude_pool.size()) - pre_idx;
    data.prelude_deck_size = static_cast<std::int8_t>(pre_rem);
    for (int i = 0; i < pre_rem; ++i) {
      data.prelude_deck[at(i)] = static_cast<std::int8_t>(prelude_pool[at(pre_idx + i)]);
    }
  }

  const int rem = static_cast<int>(proj_pool.size()) - proj_idx;
  data.deck_size = static_cast<std::int16_t>(rem);
  for (int i = 0; i < rem; ++i) {
    data.deck[at(i)] = static_cast<std::int16_t>(proj_pool[at(proj_idx + i)]);
  }

  viz::init_viz(*this, schema());
}

StateHash64 TMState::state_hash() const {
  return state_hash_for_perspective(data.current_player);
}

void TMState::hash_field_slot(Hasher& h, viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kFieldNumPlayers:            h.add(d.num_players); return;
    case kFieldMapId:                 h.add(d.map_id); return;
    case kFieldOptCorporateEra:       h.add(d.opt_corporate_era); return;
    case kFieldOptDraft:              h.add(d.opt_draft); return;
    case kFieldOptBeginnerCorp:       h.add(d.opt_beginner_corp); return;
    case kFieldOptPrelude:            h.add(d.opt_prelude); return;
    case kFieldGen:                   h.add(d.gen); return;
    case kFieldTemp:                  h.add(d.temp); return;
    case kFieldOxy:                   h.add(d.oxy); return;
    case kFieldOceans:                h.add(d.oceans); return;
    case kFieldPhase:                 h.add(d.phase); return;
    case kFieldGameOver:              h.add(d.game_over); return;
    case kFieldWinner:                h.add(d.winner); return;
    case kFieldCurrentPlayer:         h.add(d.current_player); return;
    case kFieldFirstPlayer:           h.add(d.first_player); return;
    case kFieldActionStep:            h.add(d.action_step); return;
    case kFieldDraftRound:            h.add(d.draft_round); return;
    case kFieldDraftDir:              h.add(d.draft_dir); return;
    case kFieldDeckSize:              h.add(d.deck_size); return;
    case kFieldDiscardSize:           h.add(d.discard_size); return;
    case kFieldPreludeDeckSize:       h.add(d.prelude_deck_size); return;
    case kFieldMilestonesClaimedCount: h.add(d.milestones_claimed_count); return;
    case kFieldAwardsFundedCount:     h.add(d.awards_funded_count); return;
    case kFieldFreeCardPlayFlag:      h.add(d.free_card_play_flag); return;
    case kFieldPayRem:                h.add(d.pay_rem); return;
    case kFieldPayMinRes:             h.add(d.pay_min_res); return;
    case kFieldPayAllowSteel:         h.add(d.pay_allow_steel); return;
    case kFieldPayAllowTitanium:      h.add(d.pay_allow_titanium); return;
    case kFieldPayAllowHeat:          h.add(d.pay_allow_heat); return;
    case kFieldPayAllowMicrobe:       h.add(d.pay_allow_microbe); return;
    case kFieldPaySteelUsed:          h.add(d.pay_steel_used); return;
    case kFieldPayTitaniumUsed:       h.add(d.pay_titanium_used); return;
    case kFieldPayHeatUsed:           h.add(d.pay_heat_used); return;
    case kFieldPayMicrobeUsed:        h.add(d.pay_microbe_used); return;
    case kFieldPickMinCard:           h.add(d.pick_min_card); return;
    case kFieldPickCount:             h.add(d.pick_count); return;
    case kFieldOpTop:                 h.add(d.op_top); return;
    case kFieldOpKind:                h.add(d.op_kind[at(idx[0])]); return;
    case kFieldOpPlayer:              h.add(d.op_player[at(idx[0])]); return;
    case kFieldOpCardId:              h.add(d.op_card_id[at(idx[0])]); return;
    case kFieldOpParam0:              h.add(d.op_param0[at(idx[0])]); return;
    case kFieldOpParam1:              h.add(d.op_param1[at(idx[0])]); return;
    case kFieldOpFlags:               h.add(d.op_flags[at(idx[0])]); return;
    case kFieldHexTile:               h.add(d.hex_tile[at(idx[0])]); return;
    case kFieldHexOwner:              h.add(d.hex_owner[at(idx[0])]); return;
    case kFieldLandClaim:             h.add(d.land_claim[at(idx[0])]); return;
    case kFieldMilestoneOwner:        h.add(d.milestone_owner[at(idx[0])]); return;
    case kFieldAwardFundedBy:         h.add(d.award_funded_by[at(idx[0])]); return;
    case kFieldPassed:                h.add(d.passed[at(idx[0])]); return;
    case kFieldSetupDone:             h.add(d.setup_done[at(idx[0])]); return;
    case kFieldDraftDone:             h.add(d.draft_done[at(idx[0])]); return;
    case kFieldLastForestDone:        h.add(d.last_forest_done[at(idx[0])]); return;
    case kFieldCorpOf:                h.add(d.corp_of[at(idx[0])]); return;
    case kFieldTr:                    h.add(d.tr[at(idx[0])]); return;
    case kFieldRes:                   h.add(d.res[at(idx[0])][at(idx[1])]); return;
    case kFieldProd:                  h.add(d.prod[at(idx[0])][at(idx[1])]); return;
    case kFieldTags:                  h.add(d.tags[at(idx[0])][at(idx[1])]); return;
    case kFieldHandCount:             h.add(d.hand_count[at(idx[0])]); return;
    case kFieldEventCount:            h.add(d.event_count[at(idx[0])]); return;
    case kFieldDrawPeekCount:         h.add(d.draw_peek_count[at(idx[0])]); return;
    case kFieldIndenturedDiscount:    h.add(d.indentured_discount[at(idx[0])]); return;
    case kFieldReqLeewayNext:         h.add(d.req_leeway_next[at(idx[0])]); return;
    case kFieldTerraformedThisGen:    h.add(d.terraformed_this_gen[at(idx[0])]); return;
    case kFieldPlayedBy:              h.add(d.played_by[at(idx[0])]); return;
    case kFieldCardRes:               h.add(d.card_res[at(idx[0])]); return;
    case kFieldActiveUsed:            h.add(d.active_used[at(idx[0])]); return;
    case kFieldCorpActive:            h.add(d.corp_active[at(idx[0])]); return;
    case kFieldPlayedPreludes:        h.add(d.played_preludes[at(idx[0])][at(idx[1])]); return;
    case kFieldPlayedPreludeCount:    h.add(d.played_prelude_count[at(idx[0])]); return;
    case kFieldHand:                  h.add(d.hand[at(idx[0])][at(idx[1])]); return;
    case kFieldSetupCorps:            h.add(d.setup_corps[at(idx[0])][at(idx[1])]); return;
    case kFieldSetupDeal:             h.add(d.setup_deal[at(idx[0])][at(idx[1])]); return;
    case kFieldSetupKept:             h.add(d.setup_kept[at(idx[0])][at(idx[1])]); return;
    case kFieldSetupCorpChoice:       h.add(d.setup_corp_choice[at(idx[0])]); return;
    case kFieldSetupKeptCount:        h.add(d.setup_kept_count[at(idx[0])]); return;
    case kFieldPreludeDeal:           h.add(d.prelude_deal[at(idx[0])][at(idx[1])]); return;
    case kFieldPreludeHand:           h.add(d.prelude_hand[at(idx[0])][at(idx[1])]); return;
    case kFieldPreludePeek:           h.add(d.prelude_peek[at(idx[0])][at(idx[1])]); return;
    case kFieldDraftPool:             h.add(d.draft_pool[at(idx[0])][at(idx[1])]); return;
    case kFieldDraftKept:             h.add(d.draft_kept[at(idx[0])][at(idx[1])]); return;
    case kFieldDrawPeek:              h.add(d.draw_peek[at(idx[0])][at(idx[1])]); return;
    case kFieldDiscard:               h.add(d.discard[at(idx[0])]); return;
    case kFieldDeck:                  h.add(d.deck[at(idx[0])]); return;
    case kFieldPreludeDeck:           h.add(d.prelude_deck[at(idx[0])]); return;
    default:                          return;
  }
}

void TMState::hash_field_bulk(Hasher& h, viz::FieldId fid, const viz::VizTensor& v,
                              int perspective) const {
  const auto& d = data;
  switch (fid) {
    case kFieldOpKind:       h.add(fid); h.add_pod_array(d.op_kind.data(), d.op_kind.size()); return;
    case kFieldOpPlayer:     h.add(fid); h.add_pod_array(d.op_player.data(), d.op_player.size()); return;
    case kFieldOpCardId:     h.add(fid); h.add_pod_array(d.op_card_id.data(), d.op_card_id.size()); return;
    case kFieldOpParam0:     h.add(fid); h.add_pod_array(d.op_param0.data(), d.op_param0.size()); return;
    case kFieldOpParam1:     h.add(fid); h.add_pod_array(d.op_param1.data(), d.op_param1.size()); return;
    case kFieldOpFlags:      h.add(fid); h.add_pod_array(d.op_flags.data(), d.op_flags.size()); return;
    case kFieldHexTile:      h.add(fid); h.add_pod_array(d.hex_tile.data(), d.hex_tile.size()); return;
    case kFieldHexOwner:     h.add(fid); h.add_pod_array(d.hex_owner.data(), d.hex_owner.size()); return;
    case kFieldLandClaim:    h.add(fid); h.add_pod_array(d.land_claim.data(), d.land_claim.size()); return;
    case kFieldMilestoneOwner: h.add(fid); h.add_pod_array(d.milestone_owner.data(), d.milestone_owner.size()); return;
    case kFieldAwardFundedBy:  h.add(fid); h.add_pod_array(d.award_funded_by.data(), d.award_funded_by.size()); return;
    case kFieldPassed:       h.add(fid); h.add_pod_array(d.passed.data(), d.passed.size()); return;
    case kFieldSetupDone:    h.add(fid); h.add_pod_array(d.setup_done.data(), d.setup_done.size()); return;
    case kFieldDraftDone:    h.add(fid); h.add_pod_array(d.draft_done.data(), d.draft_done.size()); return;
    case kFieldLastForestDone: h.add(fid); h.add_pod_array(d.last_forest_done.data(), d.last_forest_done.size()); return;
    case kFieldCorpOf:       h.add(fid); h.add_pod_array(d.corp_of.data(), d.corp_of.size()); return;
    case kFieldTr:           h.add(fid); h.add_pod_array(d.tr.data(), d.tr.size()); return;
    case kFieldRes:
      static_assert(sizeof(d.res) == kNumPlayers * kNumStdRes * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.res[0][0], kNumPlayers * kNumStdRes);
      return;
    case kFieldProd:
      static_assert(sizeof(d.prod) == kNumPlayers * kNumStdRes * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.prod[0][0], kNumPlayers * kNumStdRes);
      return;
    case kFieldTags:
      static_assert(sizeof(d.tags) == kNumPlayers * kNumTags * sizeof(std::int16_t));
      h.add(fid);
      h.add_pod_array(&d.tags[0][0], kNumPlayers * kNumTags);
      return;
    case kFieldHandCount:    h.add(fid); h.add_pod_array(d.hand_count.data(), d.hand_count.size()); return;
    case kFieldEventCount:   h.add(fid); h.add_pod_array(d.event_count.data(), d.event_count.size()); return;
    case kFieldDrawPeekCount: h.add(fid); h.add_pod_array(d.draw_peek_count.data(), d.draw_peek_count.size()); return;
    case kFieldIndenturedDiscount: h.add(fid); h.add_pod_array(d.indentured_discount.data(), d.indentured_discount.size()); return;
    case kFieldReqLeewayNext: h.add(fid); h.add_pod_array(d.req_leeway_next.data(), d.req_leeway_next.size()); return;
    case kFieldTerraformedThisGen: h.add(fid); h.add_pod_array(d.terraformed_this_gen.data(), d.terraformed_this_gen.size()); return;
    case kFieldPlayedBy:     h.add(fid); h.add_pod_array(d.played_by.data(), d.played_by.size()); return;
    case kFieldCardRes:      h.add(fid); h.add_pod_array(d.card_res.data(), d.card_res.size()); return;
    case kFieldActiveUsed:   h.add(fid); h.add_pod_array(d.active_used.data(), d.active_used.size()); return;
    case kFieldCorpActive:   h.add(fid); h.add_pod_array(d.corp_active.data(), d.corp_active.size()); return;
    case kFieldPlayedPreludes:
      static_assert(sizeof(d.played_preludes) == kNumPlayers * kMaxPreludeHand * sizeof(std::int8_t));
      h.add(fid);
      h.add_pod_array(&d.played_preludes[0][0], kNumPlayers * kMaxPreludeHand);
      return;
    case kFieldPlayedPreludeCount:
      h.add(fid);
      h.add_pod_array(d.played_prelude_count.data(), d.played_prelude_count.size());
      return;
    case kFieldHand:
      hash_owner_only_2d(h, fid, v, perspective, d.hand, kNumPlayers, kNumProjectCards);
      return;
    case kFieldSetupCorps:
      hash_owner_only_2d(h, fid, v, perspective, d.setup_corps, kNumPlayers, kMaxSetupCorps);
      return;
    case kFieldSetupDeal:
      hash_owner_only_2d(h, fid, v, perspective, d.setup_deal, kNumPlayers, kMaxSetupDeal);
      return;
    case kFieldSetupKept:
      hash_owner_only_2d(h, fid, v, perspective, d.setup_kept, kNumPlayers, kMaxSetupDeal);
      return;
    case kFieldPreludeDeal:
      hash_owner_only_2d(h, fid, v, perspective, d.prelude_deal, kNumPlayers, kMaxPreludeDeal);
      return;
    case kFieldPreludeHand:
      hash_owner_only_2d(h, fid, v, perspective, d.prelude_hand, kNumPlayers, kMaxPreludeHand);
      return;
    case kFieldPreludePeek:
      hash_owner_only_2d(h, fid, v, perspective, d.prelude_peek, kNumPlayers, kMaxPreludePeek);
      return;
    case kFieldSetupCorpChoice: {
      h.add(fid);
      const std::size_t stride = static_cast<std::size_t>(v.viewer_count());
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (v.data[static_cast<std::size_t>(p) * stride + static_cast<std::size_t>(perspective)]) {
          h.add(d.setup_corp_choice[at(p)]);
        } else {
          h.combine(kHiddenHashSentinel);
        }
      }
      return;
    }
    case kFieldSetupKeptCount: {
      h.add(fid);
      const std::size_t stride = static_cast<std::size_t>(v.viewer_count());
      for (int p = 0; p < kNumPlayers; ++p) {
        h.add(p);
        if (v.data[static_cast<std::size_t>(p) * stride + static_cast<std::size_t>(perspective)]) {
          h.add(d.setup_kept_count[at(p)]);
        } else {
          h.combine(kHiddenHashSentinel);
        }
      }
      return;
    }
    case kFieldDraftPool:
      hash_owner_only_2d(h, fid, v, perspective, d.draft_pool, kNumPlayers, kMaxDraftCards);
      return;
    case kFieldDraftKept:
      hash_owner_only_2d(h, fid, v, perspective, d.draft_kept, kNumPlayers, kMaxDraftCards);
      return;
    case kFieldDrawPeek:
      hash_owner_only_2d(h, fid, v, perspective, d.draw_peek, kNumPlayers, kMaxPeekCards);
      return;
    case kFieldDiscard:
    case kFieldDeck:
    case kFieldPreludeDeck:
      h.add(fid);
      h.combine(kHiddenHashSentinel);
      return;
    default:
      break;
  }
  IGameState::hash_field_bulk(h, fid, v, perspective);
}

std::any TMState::read_field_slot(viz::FieldId fid, const std::vector<int>& idx) const {
  const auto& d = data;
  switch (fid) {
    case kFieldNumPlayers:            return std::any(static_cast<int>(d.num_players));
    case kFieldMapId:                 return std::any(static_cast<int>(d.map_id));
    case kFieldOptCorporateEra:       return std::any(static_cast<int>(d.opt_corporate_era));
    case kFieldOptDraft:              return std::any(static_cast<int>(d.opt_draft));
    case kFieldOptBeginnerCorp:       return std::any(static_cast<int>(d.opt_beginner_corp));
    case kFieldOptPrelude:            return std::any(static_cast<int>(d.opt_prelude));
    case kFieldGen:                   return std::any(static_cast<int>(d.gen));
    case kFieldTemp:                  return std::any(static_cast<int>(d.temp));
    case kFieldOxy:                   return std::any(static_cast<int>(d.oxy));
    case kFieldOceans:                return std::any(static_cast<int>(d.oceans));
    case kFieldPhase:                 return std::any(static_cast<int>(d.phase));
    case kFieldGameOver:              return std::any(static_cast<int>(d.game_over));
    case kFieldWinner:                return std::any(static_cast<int>(d.winner));
    case kFieldCurrentPlayer:         return std::any(static_cast<int>(d.current_player));
    case kFieldFirstPlayer:           return std::any(static_cast<int>(d.first_player));
    case kFieldActionStep:            return std::any(static_cast<int>(d.action_step));
    case kFieldDraftRound:            return std::any(static_cast<int>(d.draft_round));
    case kFieldDraftDir:              return std::any(static_cast<int>(d.draft_dir));
    case kFieldDeckSize:              return std::any(static_cast<int>(d.deck_size));
    case kFieldDiscardSize:           return std::any(static_cast<int>(d.discard_size));
    case kFieldPreludeDeckSize:       return std::any(static_cast<int>(d.prelude_deck_size));
    case kFieldMilestonesClaimedCount: return std::any(static_cast<int>(d.milestones_claimed_count));
    case kFieldAwardsFundedCount:     return std::any(static_cast<int>(d.awards_funded_count));
    case kFieldFreeCardPlayFlag:      return std::any(static_cast<int>(d.free_card_play_flag));
    case kFieldPayRem:                return std::any(static_cast<int>(d.pay_rem));
    case kFieldPayMinRes:             return std::any(static_cast<int>(d.pay_min_res));
    case kFieldPayAllowSteel:         return std::any(static_cast<int>(d.pay_allow_steel));
    case kFieldPayAllowTitanium:      return std::any(static_cast<int>(d.pay_allow_titanium));
    case kFieldPayAllowHeat:          return std::any(static_cast<int>(d.pay_allow_heat));
    case kFieldPayAllowMicrobe:       return std::any(static_cast<int>(d.pay_allow_microbe));
    case kFieldPaySteelUsed:          return std::any(static_cast<int>(d.pay_steel_used));
    case kFieldPayTitaniumUsed:       return std::any(static_cast<int>(d.pay_titanium_used));
    case kFieldPayHeatUsed:           return std::any(static_cast<int>(d.pay_heat_used));
    case kFieldPayMicrobeUsed:        return std::any(static_cast<int>(d.pay_microbe_used));
    case kFieldPickMinCard:           return std::any(static_cast<int>(d.pick_min_card));
    case kFieldPickCount:             return std::any(static_cast<int>(d.pick_count));
    case kFieldOpTop:                 return std::any(static_cast<int>(d.op_top));
    case kFieldOpKind:                return std::any(static_cast<int>(d.op_kind[at(idx[0])]));
    case kFieldOpPlayer:              return std::any(static_cast<int>(d.op_player[at(idx[0])]));
    case kFieldOpCardId:              return std::any(static_cast<int>(d.op_card_id[at(idx[0])]));
    case kFieldOpParam0:              return std::any(static_cast<int>(d.op_param0[at(idx[0])]));
    case kFieldOpParam1:              return std::any(static_cast<int>(d.op_param1[at(idx[0])]));
    case kFieldOpFlags:               return std::any(static_cast<int>(d.op_flags[at(idx[0])]));
    case kFieldHexTile:               return std::any(static_cast<int>(d.hex_tile[at(idx[0])]));
    case kFieldHexOwner:              return std::any(static_cast<int>(d.hex_owner[at(idx[0])]));
    case kFieldLandClaim:             return std::any(static_cast<int>(d.land_claim[at(idx[0])]));
    case kFieldMilestoneOwner:        return std::any(static_cast<int>(d.milestone_owner[at(idx[0])]));
    case kFieldAwardFundedBy:         return std::any(static_cast<int>(d.award_funded_by[at(idx[0])]));
    case kFieldPassed:                return std::any(static_cast<int>(d.passed[at(idx[0])]));
    case kFieldSetupDone:             return std::any(static_cast<int>(d.setup_done[at(idx[0])]));
    case kFieldDraftDone:             return std::any(static_cast<int>(d.draft_done[at(idx[0])]));
    case kFieldLastForestDone:        return std::any(static_cast<int>(d.last_forest_done[at(idx[0])]));
    case kFieldCorpOf:                return std::any(static_cast<int>(d.corp_of[at(idx[0])]));
    case kFieldTr:                    return std::any(static_cast<int>(d.tr[at(idx[0])]));
    case kFieldRes:                   return std::any(static_cast<int>(d.res[at(idx[0])][at(idx[1])]));
    case kFieldProd:                  return std::any(static_cast<int>(d.prod[at(idx[0])][at(idx[1])]));
    case kFieldTags:                  return std::any(static_cast<int>(d.tags[at(idx[0])][at(idx[1])]));
    case kFieldHandCount:             return std::any(static_cast<int>(d.hand_count[at(idx[0])]));
    case kFieldEventCount:            return std::any(static_cast<int>(d.event_count[at(idx[0])]));
    case kFieldDrawPeekCount:         return std::any(static_cast<int>(d.draw_peek_count[at(idx[0])]));
    case kFieldIndenturedDiscount:    return std::any(static_cast<int>(d.indentured_discount[at(idx[0])]));
    case kFieldReqLeewayNext:         return std::any(static_cast<int>(d.req_leeway_next[at(idx[0])]));
    case kFieldTerraformedThisGen:    return std::any(static_cast<int>(d.terraformed_this_gen[at(idx[0])]));
    case kFieldPlayedBy:              return std::any(static_cast<int>(d.played_by[at(idx[0])]));
    case kFieldCardRes:               return std::any(static_cast<int>(d.card_res[at(idx[0])]));
    case kFieldActiveUsed:            return std::any(static_cast<int>(d.active_used[at(idx[0])]));
    case kFieldCorpActive:            return std::any(static_cast<int>(d.corp_active[at(idx[0])]));
    case kFieldPlayedPreludes:        return std::any(static_cast<int>(d.played_preludes[at(idx[0])][at(idx[1])]));
    case kFieldPlayedPreludeCount:    return std::any(static_cast<int>(d.played_prelude_count[at(idx[0])]));
    case kFieldHand:                  return std::any(static_cast<int>(d.hand[at(idx[0])][at(idx[1])]));
    case kFieldSetupCorps:            return std::any(static_cast<int>(d.setup_corps[at(idx[0])][at(idx[1])]));
    case kFieldSetupDeal:             return std::any(static_cast<int>(d.setup_deal[at(idx[0])][at(idx[1])]));
    case kFieldSetupKept:             return std::any(static_cast<int>(d.setup_kept[at(idx[0])][at(idx[1])]));
    case kFieldSetupCorpChoice:       return std::any(static_cast<int>(d.setup_corp_choice[at(idx[0])]));
    case kFieldSetupKeptCount:        return std::any(static_cast<int>(d.setup_kept_count[at(idx[0])]));
    case kFieldPreludeDeal:           return std::any(static_cast<int>(d.prelude_deal[at(idx[0])][at(idx[1])]));
    case kFieldPreludeHand:           return std::any(static_cast<int>(d.prelude_hand[at(idx[0])][at(idx[1])]));
    case kFieldPreludePeek:           return std::any(static_cast<int>(d.prelude_peek[at(idx[0])][at(idx[1])]));
    case kFieldDraftPool:             return std::any(static_cast<int>(d.draft_pool[at(idx[0])][at(idx[1])]));
    case kFieldDraftKept:             return std::any(static_cast<int>(d.draft_kept[at(idx[0])][at(idx[1])]));
    case kFieldDrawPeek:              return std::any(static_cast<int>(d.draw_peek[at(idx[0])][at(idx[1])]));
    case kFieldDiscard:               return std::any(static_cast<int>(d.discard[at(idx[0])]));
    case kFieldDeck:                  return std::any(static_cast<int>(d.deck[at(idx[0])]));
    case kFieldPreludeDeck:           return std::any(static_cast<int>(d.prelude_deck[at(idx[0])]));
    default:                          return {};
  }
}

void TMState::write_field_slot(viz::FieldId fid, const std::vector<int>& idx, const std::any& value) {
  auto& d = data;
  auto as_int = [&]() -> int {
    if (value.type() == typeid(int)) return std::any_cast<int>(value);
    if (value.type() == typeid(std::int16_t)) return static_cast<int>(std::any_cast<std::int16_t>(value));
    if (value.type() == typeid(std::int8_t)) return static_cast<int>(std::any_cast<std::int8_t>(value));
    if (value.type() == typeid(std::uint8_t)) return static_cast<int>(std::any_cast<std::uint8_t>(value));
    if (value.type() == typeid(bool)) return std::any_cast<bool>(value) ? 1 : 0;
    return 0;
  };
  auto as_i8 = [&]() { return static_cast<std::int8_t>(as_int()); };
  auto as_u8 = [&]() { return static_cast<std::uint8_t>(as_int()); };
  auto as_i16 = [&]() { return static_cast<std::int16_t>(as_int()); };

  switch (fid) {
    case kFieldNumPlayers:            d.num_players = as_i8(); config_.num_players = d.num_players; return;
    case kFieldMapId:                 d.map_id = as_i8(); return;
    case kFieldOptCorporateEra:       d.opt_corporate_era = as_i8(); config_.corporate_era = (d.opt_corporate_era != 0); return;
    case kFieldOptDraft:              d.opt_draft = as_i8(); config_.draft = (d.opt_draft != 0); return;
    case kFieldOptBeginnerCorp:       d.opt_beginner_corp = as_i8(); config_.beginner_corp = (d.opt_beginner_corp != 0); return;
    case kFieldOptPrelude:            d.opt_prelude = as_i8(); config_.prelude = (d.opt_prelude != 0); return;
    case kFieldGen:                   d.gen = as_i16(); return;
    case kFieldTemp:                  d.temp = as_i8(); return;
    case kFieldOxy:                   d.oxy = as_i8(); return;
    case kFieldOceans:                d.oceans = as_i8(); return;
    case kFieldPhase:                 d.phase = as_i8(); return;
    case kFieldGameOver:              d.game_over = as_i8(); return;
    case kFieldWinner:                d.winner = as_i8(); return;
    case kFieldCurrentPlayer:         d.current_player = as_i8(); return;
    case kFieldFirstPlayer:           d.first_player = as_i8(); return;
    case kFieldActionStep:            d.action_step = as_i8(); return;
    case kFieldDraftRound:            d.draft_round = as_i8(); return;
    case kFieldDraftDir:              d.draft_dir = as_i8(); return;
    case kFieldDeckSize:              d.deck_size = as_i16(); return;
    case kFieldDiscardSize:           d.discard_size = as_i16(); return;
    case kFieldPreludeDeckSize:       d.prelude_deck_size = as_i8(); return;
    case kFieldMilestonesClaimedCount: d.milestones_claimed_count = as_i8(); return;
    case kFieldAwardsFundedCount:     d.awards_funded_count = as_i8(); return;
    case kFieldFreeCardPlayFlag:      d.free_card_play_flag = as_i8(); return;
    case kFieldPayRem:                d.pay_rem = as_i16(); return;
    case kFieldPayMinRes:             d.pay_min_res = as_i8(); return;
    case kFieldPayAllowSteel:         d.pay_allow_steel = as_i8(); return;
    case kFieldPayAllowTitanium:      d.pay_allow_titanium = as_i8(); return;
    case kFieldPayAllowHeat:          d.pay_allow_heat = as_i8(); return;
    case kFieldPayAllowMicrobe:       d.pay_allow_microbe = as_i8(); return;
    case kFieldPaySteelUsed:          d.pay_steel_used = as_i16(); return;
    case kFieldPayTitaniumUsed:       d.pay_titanium_used = as_i16(); return;
    case kFieldPayHeatUsed:           d.pay_heat_used = as_i16(); return;
    case kFieldPayMicrobeUsed:        d.pay_microbe_used = as_i16(); return;
    case kFieldPickMinCard:           d.pick_min_card = as_i16(); return;
    case kFieldPickCount:             d.pick_count = as_i8(); return;
    case kFieldOpTop:                 d.op_top = as_i8(); return;
    case kFieldOpKind:                d.op_kind[at(idx[0])] = as_i8(); return;
    case kFieldOpPlayer:              d.op_player[at(idx[0])] = as_i8(); return;
    case kFieldOpCardId:              d.op_card_id[at(idx[0])] = as_i16(); return;
    case kFieldOpParam0:              d.op_param0[at(idx[0])] = as_i16(); return;
    case kFieldOpParam1:              d.op_param1[at(idx[0])] = as_i16(); return;
    case kFieldOpFlags:               d.op_flags[at(idx[0])] = as_u8(); return;
    case kFieldHexTile:               d.hex_tile[at(idx[0])] = as_i8(); return;
    case kFieldHexOwner:              d.hex_owner[at(idx[0])] = as_i8(); return;
    case kFieldLandClaim:             d.land_claim[at(idx[0])] = as_i8(); return;
    case kFieldMilestoneOwner:        d.milestone_owner[at(idx[0])] = as_i8(); return;
    case kFieldAwardFundedBy:         d.award_funded_by[at(idx[0])] = as_i8(); return;
    case kFieldPassed:                d.passed[at(idx[0])] = as_i8(); return;
    case kFieldSetupDone:             d.setup_done[at(idx[0])] = as_i8(); return;
    case kFieldDraftDone:             d.draft_done[at(idx[0])] = as_i8(); return;
    case kFieldLastForestDone:        d.last_forest_done[at(idx[0])] = as_i8(); return;
    case kFieldCorpOf:                d.corp_of[at(idx[0])] = as_i8(); return;
    case kFieldTr:                    d.tr[at(idx[0])] = as_i16(); return;
    case kFieldRes:                   d.res[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldProd:                  d.prod[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldTags:                  d.tags[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldHandCount:             d.hand_count[at(idx[0])] = as_i16(); return;
    case kFieldEventCount:            d.event_count[at(idx[0])] = as_i16(); return;
    case kFieldDrawPeekCount:         d.draw_peek_count[at(idx[0])] = as_i8(); return;
    case kFieldIndenturedDiscount:    d.indentured_discount[at(idx[0])] = as_i8(); return;
    case kFieldReqLeewayNext:         d.req_leeway_next[at(idx[0])] = as_i8(); return;
    case kFieldTerraformedThisGen:    d.terraformed_this_gen[at(idx[0])] = as_i8(); return;
    case kFieldPlayedBy:              d.played_by[at(idx[0])] = as_i8(); return;
    case kFieldCardRes:               d.card_res[at(idx[0])] = as_i16(); return;
    case kFieldActiveUsed:            d.active_used[at(idx[0])] = as_i8(); return;
    case kFieldCorpActive:            d.corp_active[at(idx[0])] = as_i8(); return;
    case kFieldPlayedPreludes:        d.played_preludes[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kFieldPlayedPreludeCount:    d.played_prelude_count[at(idx[0])] = as_i8(); return;
    case kFieldHand:                  d.hand[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kFieldSetupCorps:            d.setup_corps[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldSetupDeal:             d.setup_deal[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldSetupKept:             d.setup_kept[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldSetupCorpChoice:       d.setup_corp_choice[at(idx[0])] = as_i8(); return;
    case kFieldSetupKeptCount:        d.setup_kept_count[at(idx[0])] = as_i8(); return;
    case kFieldPreludeDeal:           d.prelude_deal[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kFieldPreludeHand:           d.prelude_hand[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kFieldPreludePeek:           d.prelude_peek[at(idx[0])][at(idx[1])] = as_i8(); return;
    case kFieldDraftPool:             d.draft_pool[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldDraftKept:             d.draft_kept[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldDrawPeek:              d.draw_peek[at(idx[0])][at(idx[1])] = as_i16(); return;
    case kFieldDiscard:               d.discard[at(idx[0])] = as_i8(); return;
    case kFieldDeck:                  d.deck[at(idx[0])] = as_i16(); return;
    case kFieldPreludeDeck:           d.prelude_deck[at(idx[0])] = as_i8(); return;
    default:                          return;
  }
}

void TMState::mask_field_slot(viz::FieldId fid, const std::vector<int>& idx) {
  switch (fid) {
    case kFieldHand:            data.hand[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFieldSetupCorps:      data.setup_corps[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kFieldSetupDeal:       data.setup_deal[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kFieldSetupKept:       data.setup_kept[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kFieldSetupCorpChoice: data.setup_corp_choice[at(idx[0])] = kPlaceholderInt8; return;
    case kFieldSetupKeptCount:  data.setup_kept_count[at(idx[0])] = kPlaceholderInt8; return;
    case kFieldPreludeDeal:     data.prelude_deal[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFieldPreludeHand:     data.prelude_hand[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFieldPreludePeek:     data.prelude_peek[at(idx[0])][at(idx[1])] = kPlaceholderInt8; return;
    case kFieldDraftPool:       data.draft_pool[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kFieldDraftKept:       data.draft_kept[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kFieldDrawPeek:        data.draw_peek[at(idx[0])][at(idx[1])] = kPlaceholderInt16; return;
    case kFieldDiscard:         data.discard[at(idx[0])] = kPlaceholderInt8; return;
    case kFieldDeck:            data.deck[at(idx[0])] = kPlaceholderInt16; return;
    case kFieldPreludeDeck:     data.prelude_deck[at(idx[0])] = kPlaceholderInt8; return;
    default:                    return;
  }
}

PendingOp TMState::top_op() const noexcept {
  if (data.op_top <= 0) return PendingOp{};
  const int idx = data.op_top - 1;
  PendingOp op;
  op.kind = static_cast<PendingOpKind>(data.op_kind[at(idx)]);
  op.player = data.op_player[at(idx)];
  op.card_id = data.op_card_id[at(idx)];
  op.param0 = data.op_param0[at(idx)];
  op.param1 = data.op_param1[at(idx)];
  op.flags = data.op_flags[at(idx)];
  return op;
}

namespace {

int pending_op_priority(PendingOpKind kind) noexcept {
  switch (kind) {
    case PendingOpKind::kNone:
    case PendingOpKind::kPlayCard:
    case PendingOpKind::kActivateCard:
    case PendingOpKind::kStanProj:
      return 0;
    case PendingOpKind::kOlympusConfTrigger:
      return 9;   // Priority.OLYMPUS_CONFERENCE
    case PendingOpKind::kBuyOrKeepPeek:
      return 11;  // Priority.DRAW_CARDS
    case PendingOpKind::kPlaceOcean:
      return 12;  // Priority.PLACE_OCEAN_TILE
    case PendingOpKind::kFloodingPenalty:
      return 13;  // Follows kPlaceOcean before DEFAULT/ATTACK
    case PendingOpKind::kPlaceGreenery:
    case PendingOpKind::kPlaceCity:
    case PendingOpKind::kPlaceSpecialTile:
    case PendingOpKind::kLandClaim:
    case PendingOpKind::kStealRes:
    case PendingOpKind::kChooseBranch:
    case PendingOpKind::kSelectAmount:
    case PendingOpKind::kFirstActionTharsis:
    case PendingOpKind::kFirstActionInventrix:
    case PendingOpKind::kViralEnhancersTrigger:
      return 15;  // Priority.DEFAULT
    case PendingOpKind::kDiscardHand:
      return 16;  // Priority.DISCARD_AND_DRAW
    case PendingOpKind::kOppDeltaProd:
    case PendingOpKind::kOppDeltaRes:
    case PendingOpKind::kRemoveCardRes:
      return 17;  // Priority.ATTACK_OPPONENT
    case PendingOpKind::kAddCardRes:
      return 18;  // Priority.GAIN_RESOURCE_OR_PRODUCTION
    case PendingOpKind::kCopyBuildingProd:
      return 21;  // Priority.ROBOTIC_WORKFORCE
    default:
      return 15;
  }
}

}  // namespace

void TMState::push_op(const PendingOp& op) {
  if (data.op_top >= kMaxPendingOps) {
    throw std::overflow_error("TMState: PendingOp stack overflow");
  }
  const int new_prio = pending_op_priority(op.kind);
  int idx = data.op_top;
  // Keep higher-priority (smaller number) and earlier-pushed equal-priority ops closer to top.
  while (idx > 0 &&
         pending_op_priority(static_cast<PendingOpKind>(data.op_kind[at(idx - 1)])) <= new_prio) {
    data.op_kind[at(idx)] = data.op_kind[at(idx - 1)];
    data.op_player[at(idx)] = data.op_player[at(idx - 1)];
    data.op_card_id[at(idx)] = data.op_card_id[at(idx - 1)];
    data.op_param0[at(idx)] = data.op_param0[at(idx - 1)];
    data.op_param1[at(idx)] = data.op_param1[at(idx - 1)];
    data.op_flags[at(idx)] = data.op_flags[at(idx - 1)];
    --idx;
  }
  ++data.op_top;
  data.op_kind[at(idx)] = static_cast<std::int8_t>(op.kind);
  data.op_player[at(idx)] = op.player;
  data.op_card_id[at(idx)] = op.card_id;
  data.op_param0[at(idx)] = op.param0;
  data.op_param1[at(idx)] = op.param1;
  data.op_flags[at(idx)] = op.flags;
}

PendingOp TMState::pop_op() {
  if (data.op_top <= 0) {
    throw std::underflow_error("TMState: PendingOp stack underflow");
  }
  const int idx = --data.op_top;
  PendingOp op;
  op.kind = static_cast<PendingOpKind>(data.op_kind[at(idx)]);
  op.player = data.op_player[at(idx)];
  op.card_id = data.op_card_id[at(idx)];
  op.param0 = data.op_param0[at(idx)];
  op.param1 = data.op_param1[at(idx)];
  op.flags = data.op_flags[at(idx)];
  data.op_kind[at(idx)] = 0;
  data.op_player[at(idx)] = -1;
  data.op_card_id[at(idx)] = -1;
  data.op_param0[at(idx)] = 0;
  data.op_param1[at(idx)] = 0;
  data.op_flags[at(idx)] = 0;
  return op;
}

int TMState::greenery_plant_cost(int player) const noexcept {
  if (player < 0 || player >= data.num_players) return 8;
  const int corp = data.corp_of[at(player)];
  if (corp >= 0 && corp < kNumCorporations) {
    return 8 - static_cast<int>(kCorps[corp].greenery_plant_discount);
  }
  return 8;
}

int TMState::compute_award_score(int award_id, int player) const noexcept {
  if (player < 0 || player >= data.num_players) return 0;
  if (award_id < 0 || award_id >= kAwardsCount) return 0;
  const int mid = (data.map_id >= 0 && data.map_id < kNumMaps) ? static_cast<int>(data.map_id) : 0;
  const auto& map_hexes = kMaps[at(mid)];
  const TMAwardKind kind = kMapAwards[at(mid)][at(award_id)].kind;
  switch (kind) {
    case TMAwardKind::kAwLandlord: {
      int cnt = 0;
      for (int h = 0; h < kNumMapHexes; ++h) {
        const auto t = static_cast<TMTileType>(data.hex_tile[at(h)]);
        if (is_real_tile(t) && !is_ocean_tile(t) && data.hex_owner[at(h)] == player) ++cnt;
      }
      return cnt;
    }
    case TMAwardKind::kAwBanker:
      return static_cast<int>(data.prod[at(player)][kStdMC]);
    case TMAwardKind::kAwScientist:
      return static_cast<int>(data.tags[at(player)][kTagScience]);
    case TMAwardKind::kAwThermalist:
      if (is_terminal()) return static_cast<int>(data.res[at(player)][kStdHeat]);
      return static_cast<int>(data.res[at(player)][kStdEnergy]) +
             static_cast<int>(data.res[at(player)][kStdHeat]) +
             static_cast<int>(data.prod[at(player)][kStdHeat]);
    case TMAwardKind::kAwMiner:
      if (is_terminal()) {
        return static_cast<int>(data.res[at(player)][kStdSteel]) +
               static_cast<int>(data.res[at(player)][kStdTitanium]);
      }
      return static_cast<int>(data.res[at(player)][kStdSteel]) +
             static_cast<int>(data.prod[at(player)][kStdSteel]) +
             static_cast<int>(data.res[at(player)][kStdTitanium]) +
             static_cast<int>(data.prod[at(player)][kStdTitanium]);
    case TMAwardKind::kAwCelebrity: {
      int cnt = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (data.played_by[at(c)] == player && kCards[c].type != TMCardType::kEvent &&
            kCards[c].cost >= 20) {
          ++cnt;
        }
      }
      return cnt;
    }
    case TMAwardKind::kAwIndustrialist:
      if (is_terminal()) {
        return static_cast<int>(data.res[at(player)][kStdSteel]) +
               static_cast<int>(data.res[at(player)][kStdEnergy]);
      }
      return static_cast<int>(data.res[at(player)][kStdSteel]) +
             static_cast<int>(data.prod[at(player)][kStdSteel]) +
             static_cast<int>(data.prod[at(player)][kStdEnergy]);
    case TMAwardKind::kAwDesertSettler: {
      int cnt = 0;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        const auto t = static_cast<TMTileType>(data.hex_tile[at(h)]);
        if (is_real_tile(t) && !is_ocean_tile(t) && data.hex_owner[at(h)] == player &&
            !map_hexes[at(h)].is_space && map_hexes[at(h)].r >= 1) {
          ++cnt;
        }
      }
      return cnt;
    }
    case TMAwardKind::kAwEstateDealer:
    case TMAwardKind::kAwHighlander: {
      const bool want_adj = (kind == TMAwardKind::kAwEstateDealer);
      int cnt = 0;
      for (int h = 0; h < kNumMapHexes; ++h) {
        const auto t = static_cast<TMTileType>(data.hex_tile[at(h)]);
        if (!is_real_tile(t) || is_ocean_tile(t) || data.hex_owner[at(h)] != player) continue;
        bool adj_ocean = false;
        for (int adj : map_hexes[at(h)].neighbors) {
          if (adj >= 0 && is_ocean_tile(static_cast<TMTileType>(data.hex_tile[at(adj)]))) {
            adj_ocean = true;
            break;
          }
        }
        if (adj_ocean == want_adj) ++cnt;
      }
      return cnt;
    }
    case TMAwardKind::kAwBenefactor:
      return static_cast<int>(data.tr[at(player)]);
    case TMAwardKind::kAwCultivator: {
      int cnt = 0;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (is_greenery_tile(static_cast<TMTileType>(data.hex_tile[at(h)])) &&
            data.hex_owner[at(h)] == player) {
          ++cnt;
        }
      }
      return cnt;
    }
    case TMAwardKind::kAwMagnate: {
      int cnt = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (data.played_by[at(c)] == player && kCards[c].type == TMCardType::kAutomated) ++cnt;
      }
      return cnt;
    }
    case TMAwardKind::kAwSpaceBaron:
      return static_cast<int>(data.tags[at(player)][kTagSpace]);
    case TMAwardKind::kAwEccentric: {
      int total = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (data.played_by[at(c)] == player) total += static_cast<int>(data.card_res[at(c)]);
      }
      return total;
    }
    case TMAwardKind::kAwContractor:
      return static_cast<int>(data.tags[at(player)][kTagBuilding]);
    case TMAwardKind::kAwTraveller:
      return static_cast<int>(data.tags[at(player)][kTagJovian]) +
             static_cast<int>(data.tags[at(player)][kTagEarth]);
    case TMAwardKind::kAwLandscaper: {
      std::array<bool, kNumMapHexes> visited{};
      std::array<int, kNumMapHexes> stack{};
      int best = 0;
      for (int h = 0; h < kNumMapHexes; ++h) {
        if (visited[at(h)]) continue;
        const auto t = static_cast<TMTileType>(data.hex_tile[at(h)]);
        if (!is_real_tile(t) || is_ocean_tile(t) || data.hex_owner[at(h)] != player) continue;
        int top = 0;
        stack[at(top++)] = h;
        visited[at(h)] = true;
        int comp = 0;
        while (top > 0) {
          const int cur = stack[at(--top)];
          ++comp;
          for (int adj : map_hexes[at(cur)].neighbors) {
            if (adj < 0 || visited[at(adj)]) continue;
            const auto at_t = static_cast<TMTileType>(data.hex_tile[at(adj)]);
            if (is_real_tile(at_t) && !is_ocean_tile(at_t) && data.hex_owner[at(adj)] == player) {
              visited[at(adj)] = true;
              stack[at(top++)] = adj;
            }
          }
        }
        if (comp > best) best = comp;
      }
      return best;
    }
    case TMAwardKind::kAwPromoter:
      return static_cast<int>(data.event_count[at(player)]);
    case TMAwardKind::kAwBlacksmith:
      return static_cast<int>(data.prod[at(player)][kStdSteel]) +
             static_cast<int>(data.prod[at(player)][kStdTitanium]);
  }
  return 0;
}

VPBreakdown TMState::compute_vp_breakdown(int player) const noexcept {
  VPBreakdown bd;
  if (player < 0 || player >= data.num_players) return bd;

  bd.tr = static_cast<int>(data.tr[at(player)]);

  for (int m = 0; m < kMilestonesCount; ++m) {
    if (data.milestone_owner[at(m)] == player) {
      bd.milestones += 5;
    }
  }

  const int n = data.num_players;
  if (n > 1) {
    for (int a = 0; a < kAwardsCount; ++a) {
      if (data.award_funded_by[at(a)] < 0) continue;
      std::array<int, kMaxPlayers> scores{};
      int max_score = std::numeric_limits<int>::min();
      for (int q = 0; q < n; ++q) {
        scores[at(q)] = compute_award_score(a, q);
        if (scores[at(q)] > max_score) max_score = scores[at(q)];
      }
#ifndef TM_DIFF_HOOK
      // Live BGA (PGameXBody.php::scoreAward: `if ($res == 0) break;`) awards 0 VP
      // when an award score is <= 0, whereas TS OSS awards 5 VP on 0-0 ties.
      if (max_score <= 0) continue;
#endif
      const int my_score = scores[at(player)];
      if (my_score == max_score) {
        bd.awards += 5;
      } else if (n > 2) {
#ifndef TM_DIFF_HOOK
        if (my_score <= 0) continue;
#endif
        int ahead = 0;
        for (int q = 0; q < n; ++q) {
          if (scores[at(q)] > my_score) ++ahead;
        }
        if (ahead == 1) {
          bd.awards += 2;
        }
      }
    }
  }

  const int mid = (data.map_id >= 0 && data.map_id < kNumMaps) ? static_cast<int>(data.map_id) : 0;
  const auto& map_hexes = kMaps[at(mid)];

  int total_cities_all = 0;
  int total_cities_on_mars = 0;
  int own_cities_all = 0;
  int own_cities_on_mars = 0;
  for (int h = 0; h < kNumMapHexes; ++h) {
    const auto t = static_cast<TMTileType>(data.hex_tile[at(h)]);
    if (is_greenery_tile(t) && data.hex_owner[at(h)] == player) {
      ++bd.greeneries;
    }
    if (is_city_tile(t)) {
      ++total_cities_all;
      const bool on_mars = !map_hexes[at(h)].is_space;
      if (on_mars) ++total_cities_on_mars;
      if (data.hex_owner[at(h)] == player) {
        ++own_cities_all;
        if (on_mars) ++own_cities_on_mars;
        for (int adj : map_hexes[at(h)].neighbors) {
          if (adj >= 0 && is_greenery_tile(static_cast<TMTileType>(data.hex_tile[at(adj)]))) {
            ++bd.cities;
          }
        }
      }
    }
  }

  for (int c = 0; c < kNumProjectCards; ++c) {
    if (data.played_by[at(c)] != player) continue;
    const TMCardVp& vp = kCards[c].vp;
    switch (vp.type) {
      case TMVpType::kVpStatic:
        bd.static_cards += static_cast<int>(vp.value);
        break;
      case TMVpType::kVpPerRes: {
        const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
        bd.dynamic_cards += (static_cast<int>(data.card_res[at(c)]) / per) * static_cast<int>(vp.value);
        break;
      }
      case TMVpType::kVpSpecial:
        // #005 Search For Life: 3 VP if >= 1 Science resource on card.
        if (data.card_res[at(c)] >= 1) {
          bd.dynamic_cards += static_cast<int>(vp.value);
        }
        break;
      case TMVpType::kVpPerJovian:
      case TMVpType::kVpPerTag: {
        const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
        // Wild tags do not count toward end-game card VP (OSS Tags.count(..., 'raw')).
        const int tag_cnt = static_cast<int>(data.tags[at(player)][vp.tag]);
        bd.dynamic_cards += (tag_cnt / per) * static_cast<int>(vp.value);
        break;
      }
      case TMVpType::kVpPerCity: {
        const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
        const int cnt = vp.all_players ? total_cities_all : own_cities_all;
        bd.dynamic_cards += (cnt / per) * static_cast<int>(vp.value);
        break;
      }
      case TMVpType::kVpPerCityOnMars: {
        const int per = vp.per > 0 ? static_cast<int>(vp.per) : 1;
        const int cnt = vp.all_players ? total_cities_on_mars : own_cities_on_mars;
        bd.dynamic_cards += (cnt / per) * static_cast<int>(vp.value);
        break;
      }
      case TMVpType::kVpPerOceanAdj: {
        int adj_oceans = 0;
        for (int h = 0; h < kNumPlanetHexes; ++h) {
          if (data.hex_tile[at(h)] == kTileCapital && data.hex_owner[at(h)] == player) {
            for (int adj : map_hexes[at(h)].neighbors) {
              if (adj >= 0 && is_ocean_tile(static_cast<TMTileType>(data.hex_tile[at(adj)]))) {
                ++adj_oceans;
              }
            }
          }
        }
        bd.dynamic_cards += adj_oceans * static_cast<int>(vp.value);
        break;
      }
      case TMVpType::kVpAdjCity: {
        int adj_cities = 0;
        for (int h = 0; h < kNumPlanetHexes; ++h) {
          if (data.hex_tile[at(h)] == kTileCommercialDistrict && data.hex_owner[at(h)] == player) {
            for (int adj : map_hexes[at(h)].neighbors) {
              if (adj >= 0 && is_city_tile(static_cast<TMTileType>(data.hex_tile[at(adj)]))) {
                ++adj_cities;
              }
            }
          }
        }
        bd.dynamic_cards += adj_cities * static_cast<int>(vp.value);
        break;
      }
      case TMVpType::kVpPerColony:
        break;
    }
  }

  if (!is_terminal()) {
    const int plant_cost = greenery_plant_cost(player);
    const int plants = static_cast<int>(data.res[at(player)][kStdPlant]);
    if (plants > 0 && plant_cost > 0) {
      bd.potential_greeneries = plants / plant_cost;
    }
  }
  bd.tiebreak_mc = static_cast<int>(data.res[at(player)][kStdMC]);
  return bd;
}

int TMState::compute_final_vp(int player) const noexcept {
  return compute_vp_breakdown(player).total();
}

std::vector<int> TMState::winners() const {
  if (!is_terminal()) return {};
  const int n = data.num_players;
  if (n <= 0) return {};

  int best_vp = std::numeric_limits<int>::min();
  int best_mc = std::numeric_limits<int>::min();
  std::vector<int> out;
  for (int p = 0; p < n; ++p) {
    const int vp = compute_final_vp(p);
    const int mc = static_cast<int>(data.res[at(p)][kStdMC]);
    if (vp > best_vp || (vp == best_vp && mc > best_mc)) {
      best_vp = vp;
      best_mc = mc;
      out.clear();
      out.push_back(p);
    } else if (vp == best_vp && mc == best_mc) {
      out.push_back(p);
    }
  }
  return out;
}

std::vector<int> TMState::losers() const {
  if (!is_terminal()) return {};
  const auto w = winners();
  std::vector<int> out;
  for (int p = 0; p < data.num_players; ++p) {
    if (std::find(w.begin(), w.end(), p) == w.end()) {
      out.push_back(p);
    }
  }
  return out;
}

int TMState::winner() const {
  const auto w = winners();
  return w.size() == 1 ? w[0] : -1;
}

void TMState::sync_winner() noexcept {
  if (!is_terminal()) {
    data.winner = -1;
    return;
  }
  const auto w = winners();
  data.winner = (w.size() == 1) ? static_cast<std::int8_t>(w[0]) : -1;
}

}  // namespace board_ai::terraformingmars
