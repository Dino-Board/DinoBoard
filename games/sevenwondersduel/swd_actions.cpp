#include "swd_actions.h"

#include <stdexcept>
#include <string>

namespace board_ai::sevenwondersduel {

namespace {

inline ActionId entity_atom(core::MaterialKind kind, std::int16_t id) {
  auto idx = core::ToMaterialIndex({kind, id});
  if (!idx) throw std::logic_error("swd_actions: invalid material ref");
  return atom::kEntityBase + static_cast<ActionId>(*idx);
}

}  // namespace

AtomSequence map_core_action_to_atoms(core::Action core_action) {
  if (auto res = core::DecodePaymentAction(core_action)) {
    return {atom::kPaymentBase + static_cast<ActionId>(*res)};
  }
  const core::generated::CanonicalAction* ca =
      core::generated::DecodeAction(static_cast<core::generated::ActionId>(core_action));
  if (!ca) throw std::logic_error("swd_actions: unknown core action " + std::to_string(core_action));

  using AK = core::generated::ActionKind;
  using MK = core::MaterialKind;
  const auto& args = ca->arguments;
  switch (ca->kind) {
    case AK::kSelectWonder:
    case AK::kDeconstructWonder:
    case AK::kDestroyConstructedWonder:
    case AK::kTakeUnconstructedWonder:
      return {entity_atom(MK::kWonder, args[0])};

    case AK::kSelectStartPlayer:
      return {atom::kStartPlayerBase + args[0]};

    case AK::kConstructBuilding:
    case AK::kChooseOpponentBuilding:
    case AK::kChooseDiscardedBuilding:
    case AK::kPlaceSnakeToken:
    case AK::kConstructBuildingFromBox:
    case AK::kDiscardAvailableCard:
    case AK::kTakeBuilding:
      return {entity_atom(MK::kBuilding, args[0])};

    case AK::kDiscardBuilding:
      return {atom::kDiscardBase + (args[0] - 1)};

    case AK::kConstructWonder:
      // Step 1: building sacrificed (public), Step 2: wonder built (public)
      return {atom::kWonderMatBase + (args[0] - 1), entity_atom(MK::kWonder, args[1])};

    case AK::kPrepareConspiracy:
      // Step 1: building sacrificed (public), Step 2: conspiracy prepared (private -> kHidden)
      return {atom::kConspMatBase + (args[0] - 1), entity_atom(MK::kConspiracy, args[1])};

    case AK::kChooseProgressToken:
    case AK::kChooseProgressTokenFromBox:
    case AK::kChooseEnkiProgressToken:
    case AK::kLockProgressToken:
      return {entity_atom(MK::kProgress, args[0])};

    case AK::kChooseAndPlaceDivinity:
      // Step 1: pantheon space 1..6 (public!), Step 2: divinity 1..15 (private -> kHidden!)
      return {atom::kPantheonSlotBase + (args[1] - 1), entity_atom(MK::kDivinity, args[0])};

    case AK::kActivateDivinity: {
      // [Entity(divinity), Entity(offering_1)..., kConfirm] — prefix-free across 0..3 offerings.
      AtomSequence seq;
      seq.reserve(static_cast<std::size_t>(ca->argument_count) + 1);
      seq.push_back(entity_atom(MK::kDivinity, args[0]));
      for (std::uint8_t i = 1; i < ca->argument_count; ++i) {
        seq.push_back(entity_atom(MK::kOffering, args[i]));
      }
      seq.push_back(atom::kConfirm);
      return seq;
    }

    case AK::kDiscardAgeCard:
      return {atom::kAgePosBase + args[0]};

    case AK::kPlaceMinervaToken:
      return {atom::kMinervaBase + (args[0] + 9)};

    case AK::kDiscardMilitaryToken:
    case AK::kApplyMilitaryToken:
      return {atom::kMilTokenBase + (args[0] - 1)};

    case AK::kChooseDivinityFromTopCards:
      return {entity_atom(MK::kDivinity, args[0])};

    case AK::kChooseDivinityDeck:
      return {atom::kDivDeckBase + (args[0] - 1)};

    case AK::kChooseDivinityFromDeck: {
      AtomSequence seq;
      seq.reserve(static_cast<std::size_t>(ca->argument_count) + 1);
      for (std::uint8_t i = 0; i < ca->argument_count; ++i) {
        seq.push_back(entity_atom(MK::kDivinity, args[i]));
      }
      seq.push_back(atom::kConfirm);
      return seq;
    }

    case AK::kChooseConspiratorPlaceInfluence:
      return {atom::kConspiratorPlace};

    case AK::kConspire:
      return {atom::kConspire};

    case AK::kChooseConspiracy:
    case AK::kTriggerConspiracy:
      return {entity_atom(MK::kConspiracy, args[0])};

    case AK::kChooseConspireRemnantPosition:
      return {atom::kRemnantBase + args[0]};

    case AK::kPlaceInfluence:
    case AK::kRemoveInfluence:
      return {atom::kChamberBase + (args[0] - 1)};

    case AK::kMoveInfluence:
      // Distinct first atom (kChamberSrcBase) from kPlaceInfluence (kSlotBase) which co-occur in SenateActions!
      return {atom::kChamberAltBase + (args[0] - 1), atom::kChamberBase + (args[1] - 1)};

    case AK::kSkipMoveInfluence:
    case AK::kSkipTriggerUnpreparedConspiracy:
    case AK::kSkipDiscardAvailableCard:
      return {atom::kConfirm};

    case AK::kMoveDecree:
      return {atom::kChamberBase + (args[0] - 1), atom::kChamberAltBase + (args[1] - 1)};

    case AK::kSwapBuilding:
      return {entity_atom(MK::kBuilding, args[0]), entity_atom(MK::kBuilding, args[1])};
  }
  throw std::logic_error("swd_actions: unhandled ActionKind");
}

Decision current_decision(const core::DuelState& core_state) {
  Decision d;
  d.options = core_state.LegalActions();
  d.atoms.reserve(d.options.size());
  for (core::Action opt : d.options) {
    d.atoms.push_back(map_core_action_to_atoms(opt));
  }
  check_factored_options(d.atoms);
  return d;
}

bool is_private_atom(const core::DuelStateData& data,
                     const std::vector<ActionId>& prefix,
                     ActionId a) {
  using NK = core::NodeKind;
  switch (data.current.kind) {
    case NK::kChooseConspiracy:
      return true;
    case NK::kChooseProgressTokenFromBox:
      return true;
    case NK::kChooseAndPlaceDivinity:
      // Step 1 (pantheon space) is public; Step 2 (divinity id) is private.
      return !prefix.empty();
    case NK::kPlayerTurn:
      // PrepareConspiracy step 1 (kConspMatBase) is public; step 2 (conspiracy id) is private.
      return !prefix.empty() &&
             prefix[0] >= atom::kConspMatBase &&
             prefix[0] < atom::kConspMatBase + atom::kBuildingCount;
    case NK::kLockProgressToken: {
      if (a >= atom::kEntityBase && a < atom::kEntityBase + atom::kMaterialCount) {
        const auto m = static_cast<core::MaterialIndex>(a - atom::kEntityBase);
        return data.materials[m].known_to != core::kKnownToBoth;
      }
      return false;
    }
    default:
      return false;
  }
}

std::string atom_name(ActionId a) {
  if (a >= atom::kEntityBase && a < atom::kEntityBase + atom::kMaterialCount) {
    auto ref = core::ToMaterialRef(static_cast<core::MaterialIndex>(a - atom::kEntityBase));
    if (!ref) return "entity_invalid";
    static const char* kKinds[] = {
        "wonder", "building", "progress", "divinity",
        "conspiracy", "decree", "mythology", "offering"};
    return std::string(kKinds[static_cast<int>(ref->kind)]) + "#" + std::to_string(ref->id);
  }
  if (a >= atom::kDiscardBase && a < atom::kDiscardBase + atom::kBuildingCount) {
    return "discard_building#" + std::to_string(a - atom::kDiscardBase + 1);
  }
  if (a >= atom::kWonderMatBase && a < atom::kWonderMatBase + atom::kBuildingCount) {
    return "wonder_sacrifice#" + std::to_string(a - atom::kWonderMatBase + 1);
  }
  if (a >= atom::kConspMatBase && a < atom::kConspMatBase + atom::kBuildingCount) {
    return "conspiracy_sacrifice#" + std::to_string(a - atom::kConspMatBase + 1);
  }
  if (a >= atom::kStartPlayerBase && a < atom::kStartPlayerBase + 2) {
    return "start_player_" + std::to_string(a - atom::kStartPlayerBase);
  }
  if (a >= atom::kChamberBase && a < atom::kChamberBase + 6) {
    return "slot_" + std::to_string(a - atom::kChamberBase + 1);
  }
  if (a >= atom::kChamberAltBase && a < atom::kChamberAltBase + 6) {
    return "chamber_alt_" + std::to_string(a - atom::kChamberAltBase + 1);
  }
  if (a >= atom::kPantheonSlotBase && a < atom::kPantheonSlotBase + 6) {
    return "pantheon_slot_" + std::to_string(a - atom::kPantheonSlotBase + 1);
  }
  if (a >= atom::kMinervaBase && a < atom::kMinervaBase + 19) {
    return "minerva_" + std::to_string((a - atom::kMinervaBase) - 9);
  }
  if (a >= atom::kAgePosBase && a < atom::kAgePosBase + 25) {
    return "age_card_pos_" + std::to_string(a - atom::kAgePosBase);
  }
  if (a >= atom::kMilTokenBase && a < atom::kMilTokenBase + 4) {
    return "military_token_" + std::to_string(a - atom::kMilTokenBase + 1);
  }
  if (a >= atom::kDivDeckBase && a < atom::kDivDeckBase + 5) {
    return "divinity_deck_" + std::to_string(a - atom::kDivDeckBase + 1);
  }
  if (a >= atom::kRemnantBase && a < atom::kRemnantBase + 2) {
    return (a == atom::kRemnantBase) ? "remnant_bottom" : "remnant_top";
  }
  if (a >= atom::kPaymentBase && a < atom::kPaymentBase + 6) {
    static const char* kRes[] = {"coin", "clay", "wood", "stone", "glass", "papyrus"};
    return std::string("pay_") + kRes[a - atom::kPaymentBase];
  }
  if (a == atom::kConfirm) return "confirm_or_skip";
  if (a == atom::kConspiratorPlace) return "conspirator_place_influence";
  if (a == atom::kConspire) return "conspire";
  if (a == atom::kHidden) return "hidden_private_choice";
  return "atom_" + std::to_string(a);
}

}  // namespace board_ai::sevenwondersduel
