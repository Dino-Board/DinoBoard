#include "twilightstruggle_belief.h"

#include <initializer_list>

namespace board_ai::twilightstruggle {

namespace {

constexpr int kRegEurope = 0;
constexpr int kRegAsia = 1;
constexpr int kRegMiddleEast = 2;
constexpr int kRegAfrica = 3;
constexpr int kRegCentralAmerica = 4;
constexpr int kRegSouthAmerica = 5;
constexpr int kRegSEAsia = 6;

void set_reg(CardStrategicMeta& m, int r) noexcept {
  if (r < 0 || r > 6) return;
  if (m.primary_region < 0) m.primary_region = static_cast<std::int8_t>(r);
  m.region_mask = static_cast<std::uint8_t>(m.region_mask | (1u << r));
}

void set_countries(CardStrategicMeta& m, std::initializer_list<std::uint8_t> cs) noexcept {
  for (std::uint8_t c : cs) {
    if (c < 84 && m.num_target_countries < m.target_countries.size()) {
      m.target_countries[m.num_target_countries++] = c;
      const auto& info = ts::MapData::get_country(c);
      const int r = static_cast<int>(info.region);
      if (r >= 0 && r < 6) set_reg(m, r);
      if (info.in_southeast_asia) set_reg(m, kRegSEAsia);
    }
  }
}

std::array<CardStrategicMeta, 111> build_card_meta_table() noexcept {
  std::array<CardStrategicMeta, 111> t{};
  using namespace ts::card_ids;
  using namespace ts::countries;

  // Regional Scoring Cards
  set_reg(t[ASIA_SCORING], kRegAsia);
  set_reg(t[EUROPE_SCORING], kRegEurope);
  set_reg(t[MIDDLE_EAST_SCORING], kRegMiddleEast);
  set_reg(t[CENTRAL_AMERICA_SCORING], kRegCentralAmerica);
  set_reg(t[SE_ASIA_SCORING], kRegSEAsia);
  set_reg(t[SE_ASIA_SCORING], kRegAsia);
  set_countries(t[SE_ASIA_SCORING], {THAILAND, VIETNAM, MALAYSIA, INDONESIA, LAOS_CAMBODIA, BURMA});
  set_reg(t[AFRICA_SCORING], kRegAfrica);
  set_reg(t[SOUTH_AMERICA_SCORING], kRegSouthAmerica);

  // Key Country & Regional Events (feeds RelationBias Card <-> Country / Region links)
  set_reg(t[THE_CHINA_CARD], kRegAsia);
  set_reg(t[SOCIALIST_GOVERNMENTS], kRegEurope);
  set_countries(t[SOCIALIST_GOVERNMENTS], {ITALY, FRANCE, WEST_GERMANY, UNITED_KINGDOM});
  set_countries(t[FIDEL], {CUBA});
  set_reg(t[VIETNAM_REVOLTS], kRegSEAsia);
  set_countries(t[VIETNAM_REVOLTS], {VIETNAM, THAILAND, LAOS_CAMBODIA});
  set_countries(t[BLOCKADE], {WEST_GERMANY});
  set_countries(t[KOREAN_WAR], {SOUTH_KOREA, NORTH_KOREA});
  set_countries(t[ROMANIAN_ABDICATION], {ROMANIA});
  set_countries(t[ARAB_ISRAELI_WAR], {ISRAEL, EGYPT, SYRIA, JORDAN});
  set_reg(t[COMECON], kRegEurope);
  set_countries(t[COMECON], {EAST_GERMANY, POLAND, CZECHOSLOVAKIA, YUGOSLAVIA});
  set_countries(t[NASSER], {EGYPT});
  set_reg(t[WARSAW_PACT], kRegEurope);
  set_countries(t[WARSAW_PACT], {EAST_GERMANY, POLAND, YUGOSLAVIA, CZECHOSLOVAKIA});
  set_countries(t[DE_GAULLE], {FRANCE});
  set_reg(t[TRUMAN_DOCTRINE], kRegEurope);
  set_reg(t[NATO], kRegEurope);
  set_countries(t[INDEPENDENT_REDS], {YUGOSLAVIA, ROMANIA, BULGARIA, HUNGARY, CZECHOSLOVAKIA});
  set_reg(t[MARSHALL_PLAN], kRegEurope);
  set_countries(t[MARSHALL_PLAN], {WEST_GERMANY, ITALY, FRANCE, UNITED_KINGDOM, SPAIN_PORTUGAL});
  set_countries(t[INDO_PAKISTANI_WAR], {INDIA, PAKISTAN});
  set_countries(t[US_JAPAN_PACT], {JAPAN});
  set_countries(t[SUEZ_CRISIS], {FRANCE, UNITED_KINGDOM, ISRAEL});
  set_reg(t[EAST_EUROPEAN_UNREST], kRegEurope);
  set_countries(t[EAST_EUROPEAN_UNREST], {EAST_GERMANY, POLAND, CZECHOSLOVAKIA});
  set_reg(t[DECOLONIZATION], kRegAfrica);
  set_reg(t[DECOLONIZATION], kRegSEAsia);
  set_countries(t[DECOLONIZATION], {ALGERIA, ANGOLA, NIGERIA, ZAIRE, THAILAND, MALAYSIA});
  set_reg(t[DE_STALINIZATION], kRegSouthAmerica);
  set_reg(t[DE_STALINIZATION], kRegAfrica);
  set_countries(t[DE_STALINIZATION], {CHILE, VENEZUELA, BRAZIL, THAILAND, FRANCE, ALGERIA});
  set_countries(t[FORMOSAN_RESOLUTION], {TAIWAN});

  set_reg(t[JUNTA], kRegSouthAmerica);
  set_reg(t[JUNTA], kRegCentralAmerica);
  set_countries(t[PORTUGUESE_EMPIRE_CRUMBLES], {ANGOLA, SE_AFRICAN_STS});
  set_countries(t[SOUTH_AFRICAN_UNREST], {SOUTH_AFRICA, ANGOLA, BOTSWANA});
  set_countries(t[ALLENDE], {CHILE});
  set_countries(t[WILLY_BRANDT], {WEST_GERMANY});
  set_reg(t[MUSLIM_REVOLUTION], kRegMiddleEast);
  set_countries(t[MUSLIM_REVOLUTION], {IRAN, IRAQ, EGYPT, LIBYA, SAUDI_ARABIA, SYRIA});
  set_reg(t[OPEC], kRegMiddleEast);
  set_countries(t[OPEC], {EGYPT, IRAN, LIBYA, SAUDI_ARABIA, IRAQ, GULF_STATES});
  set_reg(t[COLONIAL_REAR_GUARDS], kRegAfrica);
  set_reg(t[COLONIAL_REAR_GUARDS], kRegSEAsia);
  set_countries(t[PANAMA_CANAL_RETURNED], {PANAMA, COSTA_RICA, VENEZUELA});
  set_countries(t[CAMP_DAVID_ACCORDS], {ISRAEL, EGYPT, JORDAN});
  set_reg(t[LATIN_DEATH_SQUADS], kRegCentralAmerica);
  set_reg(t[LATIN_DEATH_SQUADS], kRegSouthAmerica);
  set_reg(t[OAS_FOUNDED], kRegCentralAmerica);
  set_reg(t[OAS_FOUNDED], kRegSouthAmerica);
  set_countries(t[SADAT_EXPELS_SOVIETS], {EGYPT});
  set_reg(t[SHUTTLE_DIPLOMACY], kRegMiddleEast);
  set_reg(t[SHUTTLE_DIPLOMACY], kRegAsia);
  set_reg(t[THE_VOICE_OF_AMERICA], kRegAsia);
  set_reg(t[THE_VOICE_OF_AMERICA], kRegAfrica);
  set_reg(t[THE_VOICE_OF_AMERICA], kRegSouthAmerica);
  set_reg(t[LIBERATION_THEOLOGY], kRegCentralAmerica);
  set_reg(t[USSURI_RIVER_SKIRMISH], kRegAsia);
  set_reg(t[ALLIANCE_FOR_PROGRESS], kRegCentralAmerica);
  set_reg(t[ALLIANCE_FOR_PROGRESS], kRegSouthAmerica);

  set_countries(t[IRANIAN_HOSTAGE_CRISIS], {IRAN});
  set_countries(t[THE_IRON_LADY], {ARGENTINA, UNITED_KINGDOM});
  set_countries(t[REAGAN_BOMBS_LIBYA], {LIBYA});
  set_countries(t[NORTH_SEA_OIL], {UNITED_KINGDOM});
  set_reg(t[THE_REFORMER], kRegEurope);
  set_reg(t[MARINE_BARRACKS_BOMBING], kRegMiddleEast);
  set_countries(t[MARINE_BARRACKS_BOMBING], {LEBANON});
  set_countries(t[SOVIETS_SHOOT_DOWN_KAL_007], {SOUTH_KOREA});
  set_countries(t[ORTEGA_ELECTED_IN_NICARAGUA], {NICARAGUA, CUBA});
  set_reg(t[LATIN_AMERICAN_DEBT_CRISIS], kRegSouthAmerica);
  set_countries(t[TEAR_DOWN_THIS_WALL], {EAST_GERMANY, WEST_GERMANY, POLAND});
  set_countries(t[PERSHING_II_DEPLOYED], {WEST_GERMANY, FRANCE, ITALY});
  set_countries(t[SOLIDARITY], {POLAND});
  set_countries(t[IRAN_IRAQ_WAR], {IRAN, IRAQ});
  set_countries(t[SPECIAL_RELATIONSHIP], {UNITED_KINGDOM, FRANCE, WEST_GERMANY});
  set_countries(t[NORAD], {CANADA});
  set_reg(t[CHE], kRegCentralAmerica);
  set_reg(t[CHE], kRegSouthAmerica);
  set_reg(t[CHE], kRegAfrica);
  set_countries(t[OUR_MAN_IN_TEHRAN], {IRAN});
  set_countries(t[AWACS_SALE], {SAUDI_ARABIA});

  // DEFCON droppers & improvers
  for (std::uint8_t cid : {DUCK_AND_COVER, CUBAN_MISSILE_CRISIS, SUMMIT,
                           HOW_I_LEARNED_TO_STOP_WORRYING, WE_WILL_BURY_YOU,
                           SOVIETS_SHOOT_DOWN_KAL_007, CIA_CREATED, LONE_GUNMAN,
                           GRAIN_SALES, MISSILE_ENVY, OLYMPIC_GAMES}) {
    t[cid].defcon_dropper = true;
  }
  for (std::uint8_t cid : {NUCLEAR_TEST_BAN, SALT_NEGOTIATIONS, ABM_TREATY,
                           HOW_I_LEARNED_TO_STOP_WORRYING, GLASNOST}) {
    t[cid].defcon_improver = true;
  }

  // Hand disruptors & reveals
  for (std::uint8_t cid : {FIVE_YEAR_PLAN, BLOCKADE, CIA_CREATED, UN_INTERVENTION,
                           MISSILE_ENVY, LONE_GUNMAN, GRAIN_SALES,
                           ASK_NOT_WHAT_YOUR_COUNTRY_CAN_DO_FOR_YOU, TERRORISM,
                           LATIN_AMERICAN_DEBT_CRISIS, ALDRICH_AMES,
                           THE_CAMBRIDGE_FIVE, OUR_MAN_IN_TEHRAN}) {
    t[cid].hand_disruptor = true;
  }

  // Free coup / war cards
  for (std::uint8_t cid : {KOREAN_WAR, ARAB_ISRAELI_WAR, INDO_PAKISTANI_WAR, BRUSH_WAR,
                           JUNTA, ABM_TREATY, GRAIN_SALES, ORTEGA_ELECTED_IN_NICARAGUA,
                           TEAR_DOWN_THIS_WALL, IRAN_IRAQ_WAR, CHE}) {
    t[cid].free_coup_or_war = true;
  }

  // Ops & Trap modifiers
  for (std::uint8_t cid : {VIETNAM_REVOLTS, CONTAINMENT, RED_SCARE_PURGE, NUCLEAR_SUBS,
                           QUAGMIRE, BEAR_TRAP, BREZHNEV_DOCTRINE, IRAN_CONTRA,
                           CHERNOBYL, NORTH_SEA_OIL, YURI_AND_SAMANTHA}) {
    t[cid].ops_or_trap_modifier = true;
  }

  return t;
}

}  // namespace

const CardStrategicMeta& card_strategic_meta(int card_id) noexcept {
  static const std::array<CardStrategicMeta, 111> kTable = build_card_meta_table();
  if (card_id < 1 || card_id > 110) return kTable[0];
  return kTable[static_cast<std::size_t>(card_id)];
}

}  // namespace board_ai::twilightstruggle
