#include "games/terraformingmars/tm_data.h"

#include <algorithm>
#include <cctype>
#include <string>

namespace board_ai::terraformingmars {

const TMCardDef kCards[kNumProjectCards] = {
  {0, 1, "Colonizer Training Camp", false, false, TMCardType::kAutomated, 8, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMaxOxy, 5, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {1, 2, "Asteroid Mining Consortium", true, false, TMCardType::kAutomated, 13, {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinProd, 1, kStdTitanium, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdTitanium, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {2, 3, "Deep Well Heating", false, false, TMCardType::kAutomated, 13, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 1, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {3, 4, "Cloud Seeding", false, false, TMCardType::kAutomated, 11, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 3, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-1, 0, 0, 2, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdHeat, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {4, 5, "Search For Life", false, false, TMCardType::kActive, 3, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMaxOxy, 6, 0, false}, TMResType::kResScience, {TMVpType::kVpSpecial, 3, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {5, 6, "Inventors' Guild", true, false, TMCardType::kActive, 9, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {6, 7, "Martian Rails", false, false, TMCardType::kActive, 13, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {7, 8, "Capital", false, false, TMCardType::kAutomated, 26, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqMinOcean, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpPerOceanAdj, 1, 1, 0, false}, {5, 0, 0, 0, -2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, true, true},
  {8, 9, "Asteroid", false, false, TMCardType::kEvent, 14, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 2, 0, 0, 0}, 0, 1, 0, 0, 0, 0, kStdNone, 0, kStdPlant, -3, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {9, 10, "Comet", false, false, TMCardType::kEvent, 21, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 1, 0, 1, 0, 0, kStdNone, 0, kStdPlant, -3, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {10, 11, "Big Asteroid", false, false, TMCardType::kEvent, 27, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 4, 0, 0, 0}, 0, 2, 0, 0, 0, 0, kStdNone, 0, kStdPlant, -4, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {11, 12, "Water Import From Europa", false, false, TMCardType::kActive, 25, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpPerJovian, 1, 1, kTagJovian, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {12, 13, "Space Elevator", true, false, TMCardType::kActive, 27, {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {13, 14, "Development Center", true, false, TMCardType::kActive, 11, {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {14, 15, "Equatorial Magnetizer", false, false, TMCardType::kActive, 11, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {15, 16, "Domed Crater", false, false, TMCardType::kAutomated, 24, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqMaxOxy, 7, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {3, 0, 0, 0, -1, 0}, {0, 0, 0, 3, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, false},
  {16, 17, "Noctis City", false, false, TMCardType::kAutomated, 18, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {3, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, true},
  {17, 18, "Methane From Titan", false, false, TMCardType::kAutomated, 28, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 2, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 2, 0, 2}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {18, 19, "Imported Hydrogen", false, false, TMCardType::kEvent, 16, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {19, 20, "Research Outpost", false, false, TMCardType::kActive, 18, {1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 1, 0, 0, 0, 0, 0, true, false, false, true},
  {20, 21, "Phobos Space Haven", false, false, TMCardType::kAutomated, 25, {0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 3, 1, 0, false}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, true},
  {21, 22, "Black Polar Dust", false, false, TMCardType::kAutomated, 15, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-2, 0, 0, 0, 0, 3}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {22, 23, "Arctic Algae", false, false, TMCardType::kActive, 12, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMaxTemp, -12, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {23, 24, "Predators", false, false, TMCardType::kActive, 14, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqMinOxy, 11, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {24, 25, "Space Station", true, false, TMCardType::kActive, 10, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 2, 0, 0, 0, 0, false, false, false, false},
  {25, 26, "Eos Chasma National Park", false, false, TMCardType::kAutomated, 16, {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -12, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {2, 0, 0, 0, 0, 0}, {0, 0, 0, 3, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {26, 27, "Interstellar Colony Ship", true, false, TMCardType::kEvent, 24, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqMinTag, 5, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 4, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {27, 28, "Security Fleet", true, false, TMCardType::kActive, 12, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResFighter, {TMVpType::kVpPerRes, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {28, 29, "Cupola City", false, false, TMCardType::kAutomated, 16, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqMaxOxy, 9, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {3, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, false},
  {29, 30, "Lunar Beam", false, false, TMCardType::kAutomated, 13, {0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-2, 0, 0, 0, 2, 2}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {30, 31, "Optimal Aerobraking", false, false, TMCardType::kActive, 7, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {31, 32, "Underground City", false, false, TMCardType::kAutomated, 18, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 2, 0, 0, -2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, false},
  {32, 33, "Regolith Eaters", false, false, TMCardType::kActive, 13, {0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {33, 34, "GHG Producing Bacteria", false, false, TMCardType::kActive, 8, {0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 4, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {34, 35, "Ants", false, false, TMCardType::kActive, 9, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 4, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpPerRes, 1, 2, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {35, 36, "Release of Inert Gases", false, false, TMCardType::kEvent, 14, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 2, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {36, 37, "Nitrogen-Rich Asteroid", false, false, TMCardType::kEvent, 31, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 2, 1, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {37, 38, "Rover Construction", false, false, TMCardType::kActive, 8, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {38, 39, "Deimos Down", false, false, TMCardType::kEvent, 31, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 4, 0, 0, 0, 0}, 0, 3, 0, 0, 0, 0, kStdNone, 0, kStdPlant, -8, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {39, 40, "Asteroid Mining", false, false, TMCardType::kAutomated, 30, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 2, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {40, 41, "Food Factory", false, false, TMCardType::kAutomated, 12, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {4, 0, 0, -1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {41, 42, "ArchaeBacteria", false, false, TMCardType::kAutomated, 6, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMaxTemp, -18, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {42, 43, "Carbonate Processing", false, false, TMCardType::kAutomated, 6, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, -1, 3}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {43, 44, "Natural Preserve", false, false, TMCardType::kAutomated, 9, {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMaxOxy, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {44, 45, "Nuclear Power", false, false, TMCardType::kAutomated, 10, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-2, 0, 0, 0, 3, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {45, 46, "Lightning Harvest", true, false, TMCardType::kAutomated, 8, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 3, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {1, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {46, 47, "Algae", false, false, TMCardType::kAutomated, 10, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 5, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 2, 0, 0}, {0, 0, 0, 1, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {47, 48, "Adapted Lichen", false, false, TMCardType::kAutomated, 9, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {48, 49, "Tardigrades", true, false, TMCardType::kActive, 4, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpPerRes, 1, 4, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {49, 50, "Virus", true, false, TMCardType::kEvent, 1, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {50, 51, "Miranda Resort", true, false, TMCardType::kAutomated, 12, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {51, 52, "Fish", false, false, TMCardType::kActive, 9, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqMinTemp, 2, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdPlant, -1, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {52, 53, "Lake Marineris", false, false, TMCardType::kAutomated, 18, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 2, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {53, 54, "Small Animals", false, false, TMCardType::kActive, 6, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqMinOxy, 6, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 2, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdPlant, -1, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {54, 55, "Kelp Farming", false, false, TMCardType::kAutomated, 17, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 6, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {2, 0, 0, 3, 0, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {55, 56, "Mine", true, false, TMCardType::kAutomated, 4, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {56, 57, "Vesta Shipyard", true, false, TMCardType::kAutomated, 15, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {57, 58, "Beam From A Thorium Asteroid", false, false, TMCardType::kAutomated, 32, {0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 1, kTagJovian, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 3, 3}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {58, 59, "Mangrove", false, false, TMCardType::kAutomated, 12, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, true, false, true},
  {59, 60, "Trees", false, false, TMCardType::kAutomated, 13, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 3, 0, 0}, {0, 0, 0, 1, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {60, 61, "Great Escarpment Consortium", true, false, TMCardType::kAutomated, 6, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinProd, 1, kStdSteel, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdSteel, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {61, 62, "Mineral Deposit", true, false, TMCardType::kEvent, 5, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 5, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {62, 63, "Mining Expedition", false, false, TMCardType::kEvent, 12, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 2, 0, 0, 0, 0}, 0, 0, 1, 0, 0, 0, kStdNone, 0, kStdPlant, -2, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {63, 64, "Mining Area", true, false, TMCardType::kAutomated, 4, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {64, 65, "Building Industries", true, false, TMCardType::kAutomated, 6, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 2, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {65, 66, "Land Claim", true, false, TMCardType::kEvent, 1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {66, 67, "Mining Rights", false, false, TMCardType::kAutomated, 9, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {67, 68, "Sponsors", true, false, TMCardType::kAutomated, 6, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {2, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {68, 69, "Electro Catapult", true, false, TMCardType::kActive, 17, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMaxOxy, 8, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {69, 70, "Earth Catapult", true, false, TMCardType::kActive, 23, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 2, 0, 0, 0, 0, 0, false, false, false, false},
  {70, 71, "Advanced Alloys", true, false, TMCardType::kActive, 9, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {71, 72, "Birds", false, false, TMCardType::kActive, 10, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqMinOxy, 13, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdPlant, -2, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {72, 73, "Mars University", true, false, TMCardType::kActive, 8, {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {73, 74, "Viral Enhancers", true, false, TMCardType::kActive, 9, {0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {74, 75, "Towing A Comet", false, false, TMCardType::kEvent, 23, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 1, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {75, 76, "Space Mirrors", false, false, TMCardType::kActive, 3, {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {76, 77, "Solar Wind Power", false, false, TMCardType::kAutomated, 11, {0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 2, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {77, 78, "Ice Asteroid", false, false, TMCardType::kEvent, 23, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 2, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {78, 79, "Quantum Extractor", true, false, TMCardType::kActive, 13, {0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 4, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 4, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 2, 0, 0, 0, 0, false, false, false, false},
  {79, 80, "Giant Ice Asteroid", false, false, TMCardType::kEvent, 36, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 2, 0, 2, 0, 0, kStdNone, 0, kStdPlant, -6, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {80, 81, "Ganymede Colony", false, false, TMCardType::kAutomated, 20, {0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpPerJovian, 1, 1, kTagJovian, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, true},
  {81, 82, "Callisto Penal Mines", true, false, TMCardType::kAutomated, 24, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {3, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {82, 83, "Giant Space Mirror", false, false, TMCardType::kAutomated, 17, {0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 3, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {83, 84, "Trans-Neptune Probe", true, false, TMCardType::kAutomated, 6, {0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {84, 85, "Commercial District", true, false, TMCardType::kAutomated, 16, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpAdjCity, 1, 1, 0, false}, {4, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {85, 86, "Robotic Workforce", true, false, TMCardType::kAutomated, 9, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {86, 87, "Grass", false, false, TMCardType::kAutomated, 11, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -16, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 3, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {87, 88, "Heather", false, false, TMCardType::kAutomated, 6, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -14, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 1, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {88, 89, "Peroxide Power", false, false, TMCardType::kAutomated, 7, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-1, 0, 0, 0, 2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {89, 90, "Research", true, false, TMCardType::kAutomated, 11, {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 2, 2, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {90, 91, "Gene Repair", true, false, TMCardType::kAutomated, 12, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 3, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {2, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {91, 92, "Io Mining Industries", true, false, TMCardType::kAutomated, 41, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpPerJovian, 1, 1, kTagJovian, false}, {2, 0, 2, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {92, 93, "Bushes", false, false, TMCardType::kAutomated, 10, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -10, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 2, 0, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {93, 94, "Mass Converter", true, false, TMCardType::kActive, 8, {0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 5, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 6, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 2, 0, 0, 0, 0, false, false, false, false},
  {94, 95, "Physics Complex", true, false, TMCardType::kActive, 12, {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResScience, {TMVpType::kVpPerRes, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {95, 96, "Greenhouses", false, false, TMCardType::kAutomated, 6, {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {96, 97, "Nuclear Zone", false, false, TMCardType::kAutomated, 10, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 2, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {97, 98, "Tropical Resort", true, false, TMCardType::kAutomated, 13, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {3, 0, 0, 0, 0, -2}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {98, 99, "Toll Station", true, false, TMCardType::kAutomated, 12, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {99, 100, "Fueled Generators", false, false, TMCardType::kAutomated, 1, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-1, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {100, 101, "Ironworks", false, false, TMCardType::kActive, 11, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {101, 102, "Power Grid", false, false, TMCardType::kAutomated, 18, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {102, 103, "Steelworks", false, false, TMCardType::kActive, 15, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {103, 104, "Ore Processor", false, false, TMCardType::kActive, 13, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {104, 105, "Earth Office", true, false, TMCardType::kActive, 1, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 3, 0, 0, 0, false, false, false, false},
  {105, 106, "Acquired Company", true, false, TMCardType::kAutomated, 10, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {3, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {106, 107, "Media Archives", true, false, TMCardType::kAutomated, 8, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {107, 108, "Open City", false, false, TMCardType::kAutomated, 23, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqMinOxy, 12, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {4, 0, 0, 0, -1, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, false},
  {108, 109, "Media Group", true, false, TMCardType::kActive, 6, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {109, 110, "Business Network", true, false, TMCardType::kActive, 4, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {110, 111, "Business Contacts", true, false, TMCardType::kEvent, 7, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 4, 2, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {111, 112, "Bribed Committee", true, false, TMCardType::kEvent, 7, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 2, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {112, 113, "Solar Power", false, false, TMCardType::kAutomated, 11, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {113, 114, "Breathing Filters", false, false, TMCardType::kAutomated, 11, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 7, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {114, 115, "Artificial Photosynthesis", false, false, TMCardType::kAutomated, 12, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {115, 116, "Artificial Lake", false, false, TMCardType::kAutomated, 15, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -6, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {116, 117, "Geothermal Power", false, false, TMCardType::kAutomated, 11, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {117, 118, "Farming", false, false, TMCardType::kAutomated, 16, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {2, 0, 0, 2, 0, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {118, 119, "Dust Seals", false, false, TMCardType::kAutomated, 2, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMaxOcean, 3, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {119, 120, "Urbanized Area", false, false, TMCardType::kAutomated, 10, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {2, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, true},
  {120, 121, "Sabotage", true, false, TMCardType::kEvent, 1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {121, 122, "Moss", false, false, TMCardType::kAutomated, 4, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 3, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, -1, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {122, 123, "Industrial Center", true, false, TMCardType::kActive, 4, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {123, 124, "Hired Raiders", true, false, TMCardType::kEvent, 1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {124, 125, "Hackers", true, false, TMCardType::kAutomated, 3, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -1, 1, 0, false}, {2, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdMC, -2, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {125, 126, "GHG Factories", false, false, TMCardType::kAutomated, 11, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, -1, 4}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {126, 127, "Subterranean Reservoir", false, false, TMCardType::kEvent, 11, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {127, 128, "Ecological Zone", false, false, TMCardType::kActive, 12, {0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0}, {TMReqType::kReqMinGreeneries, 1, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 2, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {128, 129, "Zeppelins", false, false, TMCardType::kAutomated, 13, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 5, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {129, 130, "Worms", false, false, TMCardType::kAutomated, 8, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {130, 131, "Decomposers", false, false, TMCardType::kActive, 5, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 3, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpPerRes, 1, 3, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {131, 132, "Fusion Power", false, false, TMCardType::kAutomated, 14, {1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 2, kTagPower, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 3, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {132, 133, "Symbiotic Fungus", false, false, TMCardType::kActive, 4, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -14, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {133, 134, "Extreme-Cold Fungus", false, false, TMCardType::kActive, 13, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMaxTemp, -10, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {134, 135, "Advanced Ecosystems", false, false, TMCardType::kAutomated, 11, {0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0}, {TMReqType::kReqSpecial, 1, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 3, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {135, 136, "Great Dam", false, false, TMCardType::kAutomated, 12, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {136, 137, "Cartel", true, false, TMCardType::kAutomated, 8, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {137, 138, "Strip Mine", false, false, TMCardType::kAutomated, 25, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 2, 1, 0, -2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 2, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {138, 139, "Wave Power", false, false, TMCardType::kAutomated, 8, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 3, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {139, 140, "Lava Flows", false, false, TMCardType::kEvent, 18, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 2, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {140, 141, "Power Plant", false, false, TMCardType::kAutomated, 4, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {141, 142, "Mohole Area", false, false, TMCardType::kAutomated, 20, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 4}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {142, 143, "Large Convoy", false, false, TMCardType::kEvent, 36, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 2, 2, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {143, 144, "Titanium Mine", true, false, TMCardType::kAutomated, 7, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {144, 145, "Tectonic Stress Power", false, false, TMCardType::kAutomated, 18, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 2, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 3, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {145, 146, "Nitrophilic Moss", false, false, TMCardType::kAutomated, 8, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 3, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 2, 0, 0}, {0, 0, 0, -2, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {146, 147, "Herbivores", false, false, TMCardType::kActive, 12, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqMinOxy, 8, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 2, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdPlant, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {147, 148, "Insects", false, false, TMCardType::kAutomated, 9, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 6, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {148, 149, "CEO's Favorite Project", true, false, TMCardType::kEvent, 1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {149, 150, "Anti-Gravity Technology", true, false, TMCardType::kActive, 14, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 7, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 3, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 2, 0, 0, 0, 0, 0, false, false, false, false},
  {150, 151, "Investment Loan", true, false, TMCardType::kEvent, 3, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {-1, 0, 0, 0, 0, 0}, {10, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {151, 152, "Insulation", false, false, TMCardType::kAutomated, 2, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {152, 153, "Adaptation Technology", false, false, TMCardType::kActive, 12, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {153, 154, "Caretaker Contract", true, false, TMCardType::kActive, 3, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {154, 155, "Designed Microorganisms", false, false, TMCardType::kAutomated, 16, {0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMaxTemp, -14, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 2, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {155, 156, "Standard Technology", true, false, TMCardType::kActive, 6, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {156, 157, "Nitrite Reducing Bacteria", false, false, TMCardType::kActive, 11, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {157, 158, "Industrial Microbes", false, false, TMCardType::kAutomated, 12, {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 1, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {158, 159, "Lichen", false, false, TMCardType::kAutomated, 7, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -24, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {159, 160, "Power Supply Consortium", true, false, TMCardType::kAutomated, 5, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 2, kTagPower, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdEnergy, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {160, 161, "Convoy From Europa", false, false, TMCardType::kEvent, 15, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 1, 1, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {161, 162, "Imported GHG", false, false, TMCardType::kEvent, 7, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 3}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {162, 163, "Imported Nitrogen", false, false, TMCardType::kEvent, 23, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 4, 0, 0}, 1, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {163, 164, "Micro-Mills", false, false, TMCardType::kAutomated, 3, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {164, 165, "Magnetic Field Generators", false, false, TMCardType::kAutomated, 20, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 2, -4, 0}, {0, 0, 0, 0, 0, 0}, 3, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {165, 166, "Shuttles", false, false, TMCardType::kActive, 10, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 5, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {2, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 2, 0, 0, 0, 0, false, false, false, false},
  {166, 167, "Import of Advanced GHG", false, false, TMCardType::kEvent, 9, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 2}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {167, 168, "Windmills", false, false, TMCardType::kAutomated, 6, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 7, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {168, 169, "Tundra Farming", false, false, TMCardType::kAutomated, 16, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -6, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {2, 0, 0, 1, 0, 0}, {0, 0, 0, 1, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {169, 170, "Aerobraked Ammonia Asteroid", false, false, TMCardType::kEvent, 26, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, 0, 3}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {170, 171, "Magnetic Field Dome", false, false, TMCardType::kAutomated, 5, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 1, -2, 0}, {0, 0, 0, 0, 0, 0}, 1, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {171, 172, "Pets", false, false, TMCardType::kActive, 10, {0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 2, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {172, 173, "Protected Habitats", true, false, TMCardType::kActive, 5, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {173, 174, "Protected Valley", false, false, TMCardType::kAutomated, 23, {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {2, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, true, false, true},
  {174, 175, "Satellites", true, false, TMCardType::kAutomated, 10, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {175, 176, "Noctis Farming", false, false, TMCardType::kAutomated, 10, {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTemp, -20, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {1, 0, 0, 0, 0, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {176, 177, "Water Splitting Plant", false, false, TMCardType::kActive, 12, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOcean, 2, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {177, 178, "Heat Trappers", false, false, TMCardType::kAutomated, 6, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -1, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdHeat, -2, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {178, 179, "Soil Factory", false, false, TMCardType::kAutomated, 9, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 1, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {179, 180, "Fuel Factory", true, false, TMCardType::kAutomated, 6, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {1, 0, 1, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {180, 181, "Ice Cap Melting", false, false, TMCardType::kEvent, 5, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqMinTemp, 2, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {181, 182, "Corporate Stronghold", true, false, TMCardType::kAutomated, 11, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -2, 1, 0, false}, {3, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, false},
  {182, 183, "Biomass Combustors", false, false, TMCardType::kAutomated, 4, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinOxy, 6, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -1, 1, 0, false}, {0, 0, 0, 0, 2, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdPlant, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {183, 184, "Livestock", false, false, TMCardType::kActive, 13, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0}, {TMReqType::kReqMinOxy, 9, 0, false}, TMResType::kResAnimal, {TMVpType::kVpPerRes, 1, 1, 0, false}, {2, 0, 0, -1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {184, 185, "Olympus Conference", true, false, TMCardType::kActive, 10, {1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResScience, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {185, 186, "Rad-Suits", true, false, TMCardType::kAutomated, 6, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinCities, 2, 0, true}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {186, 187, "Aquifer Pumping", false, false, TMCardType::kActive, 18, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {187, 188, "Flooding", false, false, TMCardType::kEvent, 7, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {188, 189, "Energy Saving", false, false, TMCardType::kAutomated, 15, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {189, 190, "Local Heat Trapping", false, false, TMCardType::kEvent, 1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqMinResource, 5, kStdHeat, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, -5}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {190, 191, "Permafrost Extraction", false, false, TMCardType::kEvent, 8, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqMinTemp, -8, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {191, 192, "Invention Contest", true, false, TMCardType::kEvent, 2, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 3, 1, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {192, 193, "Plantation", false, false, TMCardType::kAutomated, 15, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 2, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, true, false, false},
  {193, 194, "Power Infrastructure", true, false, TMCardType::kActive, 4, {1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {194, 195, "Indentured Workers", true, false, TMCardType::kEvent, 0, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {195, 196, "Lagrange Observatory", true, false, TMCardType::kAutomated, 9, {0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 1, 1, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {196, 197, "Terraforming Ganymede", true, false, TMCardType::kAutomated, 33, {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 2, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {197, 198, "Immigration Shuttles", false, false, TMCardType::kAutomated, 31, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpPerCity, 1, 3, 0, true}, {5, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {198, 199, "Restricted Area", true, false, TMCardType::kActive, 11, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, true, true},
  {199, 200, "Immigrant City", false, false, TMCardType::kActive, 13, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {200, 201, "Energy Tapping", true, false, TMCardType::kAutomated, 3, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, -1, 1, 0, false}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdEnergy, -1, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {201, 202, "Underground Detonations", false, false, TMCardType::kActive, 6, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {202, 203, "Soletta", false, false, TMCardType::kAutomated, 35, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 7}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {203, 204, "Technology Demonstration", true, false, TMCardType::kEvent, 5, {0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 2, 2, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {204, 205, "Rad-Chem Factory", false, false, TMCardType::kAutomated, 8, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 2, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {205, 206, "Special Design", false, false, TMCardType::kEvent, 4, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {206, 207, "Medical Lab", true, false, TMCardType::kAutomated, 13, {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {207, 208, "AI Central", true, false, TMCardType::kActive, 21, {1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 3, kTagScience, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {208, 209, "House Printing", false, true, TMCardType::kAutomated, 10, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {209, 210, "Lava Tube Settlement", false, true, TMCardType::kAutomated, 15, {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {2, 0, 0, 0, -1, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, true, false, false, true},
  {210, 211, "Martian Survey", false, true, TMCardType::kEvent, 9, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0}, {TMReqType::kReqMaxOxy, 4, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 2, 2, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {211, 212, "Psychrophiles", false, true, TMCardType::kActive, 2, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {TMReqType::kReqMaxTemp, -20, 0, false}, TMResType::kResMicrobe, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, true, 0, 0, 0, 0, 0, 0, false, false, false, true},
  {212, 213, "Research Coordination", false, true, TMCardType::kAutomated, 4, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {213, 214, "SF Memorial", false, true, TMCardType::kAutomated, 7, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqNone, 0, 0, false}, TMResType::kResNone, {TMVpType::kVpStatic, 1, 1, 0, false}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 1, 1, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
  {214, 215, "Space Hotels", false, true, TMCardType::kAutomated, 12, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {TMReqType::kReqMinTag, 2, kTagEarth, false}, TMResType::kResNone, {TMVpType::kVpStatic, 0, 1, 0, false}, {4, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, 0, kStdNone, 0, kStdNone, 0, false, 0, 0, 0, 0, 0, 0, false, false, false, false},
};

const TMPreludeDef kPreludes[kNumPreludes] = {
  {0, "P01", "Allied Bank", {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {4, 0, 0, 0, 0, 0}, {3, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {1, "P02", "Aquifer Turbines", {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 2, 0}, {-3, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, true},
  {2, "P03", "Biofuels", {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 1, 1, 0}, {0, 0, 0, 2, 0, 0}, 0, 0, 0, 0, 0, false},
  {3, "P04", "Biolab", {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 3, false},
  {4, "P05", "Biosphere Support", {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {-1, 0, 0, 2, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {5, "P06", "Business Empire", {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {6, 0, 0, 0, 0, 0}, {-6, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, true},
  {6, "P07", "Dome Farming", {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {2, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {7, "P08", "Donation", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {21, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {8, "P09", "Early Settlement", {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, true},
  {9, "P10", "Ecology Experts", {0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, true},
  {10, "P11", "Eccentric Sponsor", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, true},
  {11, "P12", "Experimental Forest", {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 2, true},
  {12, "P13", "Galilean Mining", {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {0, 0, 2, 0, 0, 0}, {-5, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, true},
  {13, "P14", "Great Aquifer", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 2, 0, false},
  {14, "P15", "Huge Asteroid", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {-5, 0, 0, 0, 0, 0}, 0, 3, 0, 0, 0, true},
  {15, "P16", "Io Research Outpost", {0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 1, false},
  {16, "P17", "Loan", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {-2, 0, 0, 0, 0, 0}, {30, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {17, "P18", "Martian Industries", {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 1, 0}, {6, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {18, "P19", "Metal-Rich Asteroid", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 4, 4, 0, 0, 0}, 0, 1, 0, 0, 0, false},
  {19, "P20", "Metals Company", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {20, "P21", "Mining Operations", {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 2, 0, 0, 0, 0}, {0, 4, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {21, "P22", "Mohole", {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 3}, {0, 0, 0, 0, 0, 3}, 0, 0, 0, 0, 0, false},
  {22, "P23", "Mohole Excavation", {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 2}, {0, 0, 0, 0, 0, 2}, 0, 0, 0, 0, 0, false},
  {23, "P24", "Nitrogen Shipment", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0}, {5, 0, 0, 0, 0, 0}, 1, 0, 0, 0, 0, false},
  {24, "P25", "Orbital Construction Yard", {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0}, {0, 0, 4, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {25, "P26", "Polar Industries", {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 2}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 1, 0, false},
  {26, "P27", "Power Generation", {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 3, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {27, "P28", "Research Network", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, {1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 3, false},
  {28, "P29", "Self-Sufficient Settlement", {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0}, {2, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, true},
  {29, "P30", "Smelting Plant", {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 5, 0, 0, 0, 0}, 0, 0, 2, 0, 0, false},
  {30, "P31", "Society Support", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {-1, 0, 0, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {31, "P32", "Supplier", {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 2, 0}, {0, 4, 0, 0, 0, 0}, 0, 0, 0, 0, 0, false},
  {32, "P33", "Supply Drop", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 8, 3, 3, 0, 0}, 0, 0, 0, 0, 0, false},
  {33, "P34", "UNMI Contractor", {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, 3, 0, 0, 0, 1, false},
  {34, "P35", "Acquired Space Agency", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 6, 0, 0, 0}, 0, 0, 0, 0, 2, true},
};

const TMCorpDef kCorps[kNumCorps] = {
  {0, 1, "Beginner Corporation", false, false, 42, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 10, 0, 0},
  {1, 2, "CrediCor", false, false, 57, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 0},
  {2, 3, "Ecoline", false, false, 36, {0, 0, 0, 2, 0, 0}, {0, 0, 0, 3, 0, 0}, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 1},
  {3, 4, "Helion", false, false, 42, {0, 0, 0, 0, 0, 3}, {0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 0},
  {4, 5, "Interplanetary Cinematics", false, false, 30, {0, 0, 0, 0, 0, 0}, {0, 20, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 0},
  {5, 6, "Inventrix", false, false, 45, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, true, false, 0, 0, 0, 0, 0, 0, 0},
  {6, 7, "Mining Guild", false, false, 30, {0, 1, 0, 0, 0, 0}, {0, 5, 0, 0, 0, 0}, {2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 0},
  {7, 8, "Saturn Systems", true, false, 42, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 0},
  {8, 9, "PhoboLog", false, false, 23, {0, 0, 0, 0, 0, 0}, {0, 0, 10, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 1, 0},
  {9, 10, "Teractor", true, false, 60, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, false, false, 3, 0, 0, 0, 0, 0, 0},
  {10, 11, "Tharsis Republic", false, false, 40, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, true, false, 0, 0, 0, 0, 0, 0, 0},
  {11, 12, "ThorGate", false, false, 48, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 3, 0, 0, 0, 0, 0},
  {12, 13, "United Nations Mars Initiative", false, false, 40, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, false, true, 0, 0, 0, 0, 0, 0, 0},
  {13, 19, "Point Luna", false, true, 38, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 0, 0, 0, 0, 0},
  {14, 20, "Robinson Industries", false, true, 47, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, true, 0, 0, 0, 0, 0, 0, 0},
  {15, 21, "Cheung Shing MARS", false, true, 44, {3, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, false, false, 0, 0, 2, 0, 0, 0, 0},
  {16, 22, "Valley Trust", false, true, 37, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, true, false, 0, 0, 0, 2, 0, 0, 0},
  {17, 23, "Vitor", false, true, 48, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, true, false, 0, 0, 0, 0, 0, 0, 0},
};

const TMHexDef kMaps[kNumMaps][kNumMapHexes] = {
  {
    {0, "hex_3_1@m0", "03", false, false, false, false, 0, -4, {-1, -1, 1, 6, 5, -1}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {1, "hex_4_1@m0", "04", false, true, false, false, 1, -4, {-1, -1, 2, 7, 6, 0}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {2, "hex_5_1@m0", "05", false, false, false, false, 2, -4, {-1, -1, 3, 8, 7, 1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {3, "hex_6_1@m0", "06", false, true, false, false, 3, -4, {-1, -1, 4, 9, 8, 2}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {4, "hex_7_1@m0", "07", false, true, false, false, 4, -4, {-1, -1, -1, 10, 9, 3}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {5, "hex_3_2@m0", "08", false, false, false, false, -1, -3, {-1, 0, 6, 12, 11, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {6, "hex_4_2@m0", "09", false, false, false, true, 0, -3, {0, 1, 7, 13, 12, 5}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {7, "hex_5_2@m0", "10", false, false, false, false, 1, -3, {1, 2, 8, 14, 13, 6}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {8, "hex_6_2@m0", "11", false, false, false, false, 2, -3, {2, 3, 9, 15, 14, 7}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {9, "hex_7_2@m0", "12", false, false, false, false, 3, -3, {3, 4, 10, 16, 15, 8}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {10, "hex_8_2@m0", "13", false, true, false, false, 4, -3, {4, -1, -1, 17, 16, 9}, 0, 0, 0, 2, 0, 0, 0, 0, false},
    {11, "hex_2_3@m0", "14", false, false, false, true, -2, -2, {-1, 5, 12, 19, 18, -1}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {12, "hex_3_3@m0", "15", false, false, false, false, -1, -2, {5, 6, 13, 20, 19, 11}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {13, "hex_4_3@m0", "16", false, false, false, false, 0, -2, {6, 7, 14, 21, 20, 12}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {14, "hex_5_3@m0", "17", false, false, false, false, 1, -2, {7, 8, 15, 22, 21, 13}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {15, "hex_6_3@m0", "18", false, false, false, false, 2, -2, {8, 9, 16, 23, 22, 14}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {16, "hex_7_3@m0", "19", false, false, false, false, 3, -2, {9, 10, 17, 24, 23, 15}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {17, "hex_8_3@m0", "20", false, false, false, false, 4, -2, {10, -1, -1, 25, 24, 16}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {18, "hex_2_4@m0", "21", false, false, false, true, -3, -1, {-1, 11, 19, 27, 26, -1}, 0, 1, 1, 0, 0, 0, 0, 0, false},
    {19, "hex_3_4@m0", "22", false, false, false, false, -2, -1, {11, 12, 20, 28, 27, 18}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {20, "hex_4_4@m0", "23", false, false, false, false, -1, -1, {12, 13, 21, 29, 28, 19}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {21, "hex_5_4@m0", "24", false, false, false, false, 0, -1, {13, 14, 22, 30, 29, 20}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {22, "hex_6_4@m0", "25", false, false, false, false, 1, -1, {14, 15, 23, 31, 30, 21}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {23, "hex_7_4@m0", "26", false, false, false, false, 2, -1, {15, 16, 24, 32, 31, 22}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {24, "hex_8_4@m0", "27", false, false, false, false, 3, -1, {16, 17, 25, 33, 32, 23}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {25, "hex_9_4@m0", "28", false, true, false, false, 4, -1, {17, -1, -1, 34, 33, 24}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {26, "hex_1_5@m0", "29", false, false, false, true, -4, 0, {-1, 18, 27, 35, -1, -1}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {27, "hex_2_5@m0", "30", false, false, false, false, -3, 0, {18, 19, 28, 36, 35, 26}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {28, "hex_3_5@m0", "31", false, false, true, false, -2, 0, {19, 20, 29, 37, 36, 27}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {29, "hex_4_5@m0", "32", false, true, false, false, -1, 0, {20, 21, 30, 38, 37, 28}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {30, "hex_5_5@m0", "33", false, true, false, false, 0, 0, {21, 22, 31, 39, 38, 29}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {31, "hex_6_5@m0", "34", false, true, false, false, 1, 0, {22, 23, 32, 40, 39, 30}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {32, "hex_7_5@m0", "35", false, false, false, false, 2, 0, {23, 24, 33, 41, 40, 31}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {33, "hex_8_5@m0", "36", false, false, false, false, 3, 0, {24, 25, 34, 42, 41, 32}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {34, "hex_9_5@m0", "37", false, false, false, false, 4, 0, {25, -1, -1, -1, 42, 33}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {35, "hex_2_6@m0", "38", false, false, false, false, -4, 1, {26, 27, 36, 43, -1, -1}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {36, "hex_3_6@m0", "39", false, false, false, false, -3, 1, {27, 28, 37, 44, 43, 35}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {37, "hex_4_6@m0", "40", false, false, false, false, -2, 1, {28, 29, 38, 45, 44, 36}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {38, "hex_5_6@m0", "41", false, false, false, false, -1, 1, {29, 30, 39, 46, 45, 37}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {39, "hex_6_6@m0", "42", false, false, false, false, 0, 1, {30, 31, 40, 47, 46, 38}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {40, "hex_7_6@m0", "43", false, true, false, false, 1, 1, {31, 32, 41, 48, 47, 39}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {41, "hex_8_6@m0", "44", false, true, false, false, 2, 1, {32, 33, 42, 49, 48, 40}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {42, "hex_9_6@m0", "45", false, true, false, false, 3, 1, {33, 34, -1, -1, 49, 41}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {43, "hex_2_7@m0", "46", false, false, false, false, -4, 2, {35, 36, 44, 50, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {44, "hex_3_7@m0", "47", false, false, false, false, -3, 2, {36, 37, 45, 51, 50, 43}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {45, "hex_4_7@m0", "48", false, false, false, false, -2, 2, {37, 38, 46, 52, 51, 44}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {46, "hex_5_7@m0", "49", false, false, false, false, -1, 2, {38, 39, 47, 53, 52, 45}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {47, "hex_6_7@m0", "50", false, false, false, false, 0, 2, {39, 40, 48, 54, 53, 46}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {48, "hex_7_7@m0", "51", false, false, false, false, 1, 2, {40, 41, 49, 55, 54, 47}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {49, "hex_8_7@m0", "52", false, false, false, false, 2, 2, {41, 42, -1, -1, 55, 48}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {50, "hex_3_8@m0", "53", false, false, false, false, -4, 3, {43, 44, 51, 56, -1, -1}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {51, "hex_4_8@m0", "54", false, false, false, false, -3, 3, {44, 45, 52, 57, 56, 50}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {52, "hex_5_8@m0", "55", false, false, false, false, -2, 3, {45, 46, 53, 58, 57, 51}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {53, "hex_6_8@m0", "56", false, false, false, false, -1, 3, {46, 47, 54, 59, 58, 52}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {54, "hex_7_8@m0", "57", false, false, false, false, 0, 3, {47, 48, 55, 60, 59, 53}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {55, "hex_8_8@m0", "58", false, false, false, false, 1, 3, {48, 49, -1, -1, 60, 54}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {56, "hex_3_9@m0", "59", false, false, false, false, -4, 4, {50, 51, 57, -1, -1, -1}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {57, "hex_4_9@m0", "60", false, false, false, false, -3, 4, {51, 52, 58, -1, -1, 56}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {58, "hex_5_9@m0", "61", false, false, false, false, -2, 4, {52, 53, 59, -1, -1, 57}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {59, "hex_6_9@m0", "62", false, false, false, false, -1, 4, {53, 54, 60, -1, -1, 58}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {60, "hex_7_9@m0", "63", false, true, false, false, 0, 4, {54, 55, -1, -1, -1, 59}, 0, 2, 0, 0, 0, 0, 0, 0, false},
    {61, "hex_0_1@m0", "", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {62, "hex_0_2@m0", "c02", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {63, "hex_0_3@m0", "c01", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
  },
  {
    {0, "hex_3_1@m1", "03", false, true, false, false, 0, -4, {-1, -1, 1, 6, 5, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {1, "hex_4_1@m1", "04", false, true, false, false, 1, -4, {-1, -1, 2, 7, 6, 0}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {2, "hex_5_1@m1", "05", false, true, false, false, 2, -4, {-1, -1, 3, 8, 7, 1}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {3, "hex_6_1@m1", "06", false, true, false, false, 3, -4, {-1, -1, 4, 9, 8, 2}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {4, "hex_7_1@m1", "07", false, false, false, false, 4, -4, {-1, -1, -1, 10, 9, 3}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {5, "hex_3_2@m1", "08", false, false, false, true, -1, -3, {-1, 0, 6, 12, 11, -1}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {6, "hex_4_2@m1", "09", false, false, false, false, 0, -3, {0, 1, 7, 13, 12, 5}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {7, "hex_5_2@m1", "10", false, false, false, false, 1, -3, {1, 2, 8, 14, 13, 6}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {8, "hex_6_2@m1", "11", false, true, false, false, 2, -3, {2, 3, 9, 15, 14, 7}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {9, "hex_7_2@m1", "12", false, true, false, false, 3, -3, {3, 4, 10, 16, 15, 8}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {10, "hex_8_2@m1", "13", false, false, false, false, 4, -3, {4, -1, -1, 17, 16, 9}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {11, "hex_2_3@m1", "14", false, false, false, true, -2, -2, {-1, 5, 12, 19, 18, -1}, 0, 2, 0, 0, 0, 0, 0, 0, false},
    {12, "hex_3_3@m1", "15", false, false, false, false, -1, -2, {5, 6, 13, 20, 19, 11}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {13, "hex_4_3@m1", "16", false, false, false, false, 0, -2, {6, 7, 14, 21, 20, 12}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {14, "hex_5_3@m1", "17", false, false, false, false, 1, -2, {7, 8, 15, 22, 21, 13}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {15, "hex_6_3@m1", "18", false, true, false, false, 2, -2, {8, 9, 16, 23, 22, 14}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {16, "hex_7_3@m1", "19", false, true, false, false, 3, -2, {9, 10, 17, 24, 23, 15}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {17, "hex_8_3@m1", "20", false, false, false, true, 4, -2, {10, -1, -1, 25, 24, 16}, 0, 0, 0, 3, 0, 0, 0, 0, false},
    {18, "hex_2_4@m1", "21", false, false, false, false, -3, -1, {-1, 11, 19, 27, 26, -1}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {19, "hex_3_4@m1", "22", false, false, false, false, -2, -1, {11, 12, 20, 28, 27, 18}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {20, "hex_4_4@m1", "23", false, false, false, false, -1, -1, {12, 13, 21, 29, 28, 19}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {21, "hex_5_4@m1", "24", false, true, false, false, 0, -1, {13, 14, 22, 30, 29, 20}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {22, "hex_6_4@m1", "25", false, false, false, false, 1, -1, {14, 15, 23, 31, 30, 21}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {23, "hex_7_4@m1", "26", false, true, false, false, 2, -1, {15, 16, 24, 32, 31, 22}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {24, "hex_8_4@m1", "27", false, true, false, false, 3, -1, {16, 17, 25, 33, 32, 23}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {25, "hex_9_4@m1", "28", false, false, false, false, 4, -1, {17, -1, -1, 34, 33, 24}, 1, 0, 1, 0, 0, 0, 0, 0, false},
    {26, "hex_1_5@m1", "29", false, false, false, false, -4, 0, {-1, 18, 27, 35, -1, -1}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {27, "hex_2_5@m1", "30", false, false, false, false, -3, 0, {18, 19, 28, 36, 35, 26}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {28, "hex_3_5@m1", "31", false, false, false, false, -2, 0, {19, 20, 29, 37, 36, 27}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {29, "hex_4_5@m1", "32", false, true, false, false, -1, 0, {20, 21, 30, 38, 37, 28}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {30, "hex_5_5@m1", "33", false, false, false, false, 0, 0, {21, 22, 31, 39, 38, 29}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {31, "hex_6_5@m1", "34", false, false, false, false, 1, 0, {22, 23, 32, 40, 39, 30}, 0, 0, 3, 0, 0, 0, 0, 0, false},
    {32, "hex_7_5@m1", "35", false, false, false, false, 2, 0, {23, 24, 33, 41, 40, 31}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {33, "hex_8_5@m1", "36", false, false, false, false, 3, 0, {24, 25, 34, 42, 41, 32}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {34, "hex_9_5@m1", "37", false, false, false, true, 4, 0, {25, -1, -1, -1, 42, 33}, 0, 1, 1, 0, 0, 0, 0, 0, false},
    {35, "hex_2_6@m1", "38", false, false, false, false, -4, 1, {26, 27, 36, 43, -1, -1}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {36, "hex_3_6@m1", "39", false, false, false, false, -3, 1, {27, 28, 37, 44, 43, 35}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {37, "hex_4_6@m1", "40", false, false, false, false, -2, 1, {28, 29, 38, 45, 44, 36}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {38, "hex_5_6@m1", "41", false, false, false, false, -1, 1, {29, 30, 39, 46, 45, 37}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {39, "hex_6_6@m1", "42", false, false, false, false, 0, 1, {30, 31, 40, 47, 46, 38}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {40, "hex_7_6@m1", "43", false, false, false, false, 1, 1, {31, 32, 41, 48, 47, 39}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {41, "hex_8_6@m1", "44", false, false, false, false, 2, 1, {32, 33, 42, 49, 48, 40}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {42, "hex_9_6@m1", "45", false, false, false, false, 3, 1, {33, 34, -1, -1, 49, 41}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {43, "hex_2_7@m1", "46", false, false, false, false, -4, 2, {35, 36, 44, 50, -1, -1}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {44, "hex_3_7@m1", "47", false, false, false, false, -3, 2, {36, 37, 45, 51, 50, 43}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {45, "hex_4_7@m1", "48", false, false, false, false, -2, 2, {37, 38, 46, 52, 51, 44}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {46, "hex_5_7@m1", "49", false, false, false, false, -1, 2, {38, 39, 47, 53, 52, 45}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {47, "hex_6_7@m1", "50", false, false, false, false, 0, 2, {39, 40, 48, 54, 53, 46}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {48, "hex_7_7@m1", "51", false, false, false, false, 1, 2, {40, 41, 49, 55, 54, 47}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {49, "hex_8_7@m1", "52", false, false, false, false, 2, 2, {41, 42, -1, -1, 55, 48}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {50, "hex_3_8@m1", "53", false, false, false, false, -4, 3, {43, 44, 51, 56, -1, -1}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {51, "hex_4_8@m1", "54", false, false, false, false, -3, 3, {44, 45, 52, 57, 56, 50}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {52, "hex_5_8@m1", "55", false, false, false, false, -2, 3, {45, 46, 53, 58, 57, 51}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {53, "hex_6_8@m1", "56", false, false, false, false, -1, 3, {46, 47, 54, 59, 58, 52}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {54, "hex_7_8@m1", "57", false, false, false, false, 0, 3, {47, 48, 55, 60, 59, 53}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {55, "hex_8_8@m1", "58", false, false, false, false, 1, 3, {48, 49, -1, -1, 60, 54}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {56, "hex_3_9@m1", "59", false, false, false, false, -4, 4, {50, 51, 57, -1, -1, -1}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {57, "hex_4_9@m1", "60", false, false, false, false, -3, 4, {51, 52, 58, -1, -1, 56}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {58, "hex_5_9@m1", "61", false, false, false, false, -2, 4, {52, 53, 59, -1, -1, 57}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {59, "hex_6_9@m1", "62", false, false, false, false, -1, 4, {53, 54, 60, -1, -1, 58}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {60, "hex_7_9@m1", "63", false, false, false, false, 0, 4, {54, 55, -1, -1, -1, 59}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {61, "hex_0_1@m1", "", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {62, "hex_0_2@m1", "c02", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {63, "hex_0_3@m1", "c01", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
  },
  {
    {0, "hex_3_1@m2", "03", false, true, false, false, 0, -4, {-1, -1, 1, 6, 5, -1}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {1, "hex_4_1@m2", "04", false, false, false, false, 1, -4, {-1, -1, 2, 7, 6, 0}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {2, "hex_5_1@m2", "05", false, false, false, false, 2, -4, {-1, -1, 3, 8, 7, 1}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {3, "hex_6_1@m2", "06", false, false, false, false, 3, -4, {-1, -1, 4, 9, 8, 2}, 1, 0, 1, 0, 0, 0, 0, 0, false},
    {4, "hex_7_1@m2", "07", false, false, false, false, 4, -4, {-1, -1, -1, 10, 9, 3}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {5, "hex_3_2@m2", "08", false, true, false, false, -1, -3, {-1, 0, 6, 12, 11, -1}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {6, "hex_4_2@m2", "09", false, false, false, false, 0, -3, {0, 1, 7, 13, 12, 5}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {7, "hex_5_2@m2", "10", false, false, false, false, 1, -3, {1, 2, 8, 14, 13, 6}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {8, "hex_6_2@m2", "11", false, false, false, false, 2, -3, {2, 3, 9, 15, 14, 7}, 1, 0, 1, 0, 0, 0, 0, 0, false},
    {9, "hex_7_2@m2", "12", false, false, false, false, 3, -3, {3, 4, 10, 16, 15, 8}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {10, "hex_8_2@m2", "13", false, false, false, false, 4, -3, {4, -1, -1, 17, 16, 9}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {11, "hex_2_3@m2", "14", false, true, false, false, -2, -2, {-1, 5, 12, 19, 18, -1}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {12, "hex_3_3@m2", "15", false, false, false, false, -1, -2, {5, 6, 13, 20, 19, 11}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {13, "hex_4_3@m2", "16", false, false, false, false, 0, -2, {6, 7, 14, 21, 20, 12}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {14, "hex_5_3@m2", "17", false, false, false, false, 1, -2, {7, 8, 15, 22, 21, 13}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {15, "hex_6_3@m2", "18", false, false, false, false, 2, -2, {8, 9, 16, 23, 22, 14}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {16, "hex_7_3@m2", "19", false, false, false, false, 3, -2, {9, 10, 17, 24, 23, 15}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {17, "hex_8_3@m2", "20", false, false, false, false, 4, -2, {10, -1, -1, 25, 24, 16}, 0, 0, 1, 1, 0, 0, 0, 0, false},
    {18, "hex_2_4@m2", "21", false, true, false, false, -3, -1, {-1, 11, 19, 27, 26, -1}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {19, "hex_3_4@m2", "22", false, false, false, false, -2, -1, {11, 12, 20, 28, 27, 18}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {20, "hex_4_4@m2", "23", false, false, false, false, -1, -1, {12, 13, 21, 29, 28, 19}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {21, "hex_5_4@m2", "24", false, false, false, false, 0, -1, {13, 14, 22, 30, 29, 20}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {22, "hex_6_4@m2", "25", false, false, false, false, 1, -1, {14, 15, 23, 31, 30, 21}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {23, "hex_7_4@m2", "26", false, true, false, false, 2, -1, {15, 16, 24, 32, 31, 22}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {24, "hex_8_4@m2", "27", false, true, false, false, 3, -1, {16, 17, 25, 33, 32, 23}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {25, "hex_9_4@m2", "28", false, false, false, false, 4, -1, {17, -1, -1, 34, 33, 24}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {26, "hex_1_5@m2", "29", false, false, false, false, -4, 0, {-1, 18, 27, 35, -1, -1}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {27, "hex_2_5@m2", "30", false, false, false, false, -3, 0, {18, 19, 28, 36, 35, 26}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {28, "hex_3_5@m2", "31", false, false, false, false, -2, 0, {19, 20, 29, 37, 36, 27}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {29, "hex_4_5@m2", "32", false, false, false, false, -1, 0, {20, 21, 30, 38, 37, 28}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {30, "hex_5_5@m2", "33", false, false, false, false, 0, 0, {21, 22, 31, 39, 38, 29}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {31, "hex_6_5@m2", "34", false, true, false, false, 1, 0, {22, 23, 32, 40, 39, 30}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {32, "hex_7_5@m2", "35", false, true, false, false, 2, 0, {23, 24, 33, 41, 40, 31}, 0, 0, 0, 0, 3, 0, 0, 0, false},
    {33, "hex_8_5@m2", "36", false, true, false, false, 3, 0, {24, 25, 34, 42, 41, 32}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {34, "hex_9_5@m2", "37", false, false, false, false, 4, 0, {25, -1, -1, -1, 42, 33}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {35, "hex_2_6@m2", "38", false, false, false, false, -4, 1, {26, 27, 36, 43, -1, -1}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {36, "hex_3_6@m2", "39", false, false, false, false, -3, 1, {27, 28, 37, 44, 43, 35}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {37, "hex_4_6@m2", "40", false, false, false, false, -2, 1, {28, 29, 38, 45, 44, 36}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {38, "hex_5_6@m2", "41", false, false, false, false, -1, 1, {29, 30, 39, 46, 45, 37}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {39, "hex_6_6@m2", "42", false, false, false, false, 0, 1, {30, 31, 40, 47, 46, 38}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {40, "hex_7_6@m2", "43", false, true, false, false, 1, 1, {31, 32, 41, 48, 47, 39}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {41, "hex_8_6@m2", "44", false, true, false, false, 2, 1, {32, 33, 42, 49, 48, 40}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {42, "hex_9_6@m2", "45", false, false, false, false, 3, 1, {33, 34, -1, -1, 49, 41}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {43, "hex_2_7@m2", "46", false, true, false, false, -4, 2, {35, 36, 44, 50, -1, -1}, 0, 2, 0, 0, 0, 0, 0, 0, false},
    {44, "hex_3_7@m2", "47", false, false, false, false, -3, 2, {36, 37, 45, 51, 50, 43}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {45, "hex_4_7@m2", "48", false, false, false, false, -2, 2, {37, 38, 46, 52, 51, 44}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {46, "hex_5_7@m2", "49", false, false, false, false, -1, 2, {38, 39, 47, 53, 52, 45}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {47, "hex_6_7@m2", "50", false, false, false, false, 0, 2, {39, 40, 48, 54, 53, 46}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {48, "hex_7_7@m2", "51", false, false, false, false, 1, 2, {40, 41, 49, 55, 54, 47}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {49, "hex_8_7@m2", "52", false, false, false, false, 2, 2, {41, 42, -1, -1, 55, 48}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {50, "hex_3_8@m2", "53", false, false, false, false, -4, 3, {43, 44, 51, 56, -1, -1}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {51, "hex_4_8@m2", "54", false, false, false, false, -3, 3, {44, 45, 52, 57, 56, 50}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {52, "hex_5_8@m2", "55", false, false, false, false, -2, 3, {45, 46, 53, 58, 57, 51}, 0, 0, 0, 0, 2, 0, 0, 0, false},
    {53, "hex_6_8@m2", "56", false, false, false, false, -1, 3, {46, 47, 54, 59, 58, 52}, 0, 0, 0, 0, 2, 0, 0, 0, false},
    {54, "hex_7_8@m2", "57", false, false, false, false, 0, 3, {47, 48, 55, 60, 59, 53}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {55, "hex_8_8@m2", "58", false, false, false, false, 1, 3, {48, 49, -1, -1, 60, 54}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {56, "hex_3_9@m2", "59", false, false, false, false, -4, 4, {50, 51, 57, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {57, "hex_4_9@m2", "60", false, false, false, false, -3, 4, {51, 52, 58, -1, -1, 56}, 0, 0, 0, 0, 2, 0, 0, 0, false},
    {58, "hex_5_9@m2", "61", false, false, false, false, -2, 4, {52, 53, 59, -1, -1, 57}, 0, 0, 0, 0, 0, 1, 0, 6, false},
    {59, "hex_6_9@m2", "62", false, false, false, false, -1, 4, {53, 54, 60, -1, -1, 58}, 0, 0, 0, 0, 2, 0, 0, 0, false},
    {60, "hex_7_9@m2", "63", false, false, false, false, 0, 4, {54, 55, -1, -1, -1, 59}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {61, "hex_0_1@m2", "", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {62, "hex_0_2@m2", "c02", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {63, "hex_0_3@m2", "c01", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
  },
  {
    {0, "hex_3_1@m3", "03", false, false, false, false, 0, -4, {-1, -1, 1, 6, 5, -1}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {1, "hex_4_1@m3", "04", false, false, false, false, 1, -4, {-1, -1, 2, 7, 6, 0}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {2, "hex_5_1@m3", "05", false, false, false, true, 2, -4, {-1, -1, 3, 8, 7, 1}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {3, "hex_6_1@m3", "06", false, false, false, false, 3, -4, {-1, -1, 4, 9, 8, 2}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {4, "hex_7_1@m3", "07", false, false, false, false, 4, -4, {-1, -1, -1, 10, 9, 3}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {5, "hex_3_2@m3", "08", false, false, false, false, -1, -3, {-1, 0, 6, 12, 11, -1}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {6, "hex_4_2@m3", "09", false, false, false, false, 0, -3, {0, 1, 7, 13, 12, 5}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {7, "hex_5_2@m3", "10", false, false, false, false, 1, -3, {1, 2, 8, 14, 13, 6}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {8, "hex_6_2@m3", "11", false, false, false, false, 2, -3, {2, 3, 9, 15, 14, 7}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {9, "hex_7_2@m3", "12", false, false, false, false, 3, -3, {3, 4, 10, 16, 15, 8}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {10, "hex_8_2@m3", "13", false, false, false, true, 4, -3, {4, -1, -1, 17, 16, 9}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {11, "hex_2_3@m3", "14", false, false, false, false, -2, -2, {-1, 5, 12, 19, 18, -1}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {12, "hex_3_3@m3", "15", false, true, false, false, -1, -2, {5, 6, 13, 20, 19, 11}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {13, "hex_4_3@m3", "16", false, true, false, false, 0, -2, {6, 7, 14, 21, 20, 12}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {14, "hex_5_3@m3", "17", false, false, false, false, 1, -2, {7, 8, 15, 22, 21, 13}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {15, "hex_6_3@m3", "18", false, false, false, false, 2, -2, {8, 9, 16, 23, 22, 14}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {16, "hex_7_3@m3", "19", false, false, false, false, 3, -2, {9, 10, 17, 24, 23, 15}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {17, "hex_8_3@m3", "20", false, false, false, false, 4, -2, {10, -1, -1, 25, 24, 16}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {18, "hex_2_4@m3", "21", false, false, false, true, -3, -1, {-1, 11, 19, 27, 26, -1}, 2, 0, 0, 0, 0, 0, 0, 0, false},
    {19, "hex_3_4@m3", "22", false, false, false, false, -2, -1, {11, 12, 20, 28, 27, 18}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {20, "hex_4_4@m3", "23", false, true, false, false, -1, -1, {12, 13, 21, 29, 28, 19}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {21, "hex_5_4@m3", "24", false, false, false, false, 0, -1, {13, 14, 22, 30, 29, 20}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {22, "hex_6_4@m3", "25", false, false, false, false, 1, -1, {14, 15, 23, 31, 30, 21}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {23, "hex_7_4@m3", "26", false, false, false, false, 2, -1, {15, 16, 24, 32, 31, 22}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {24, "hex_8_4@m3", "27", false, false, false, false, 3, -1, {16, 17, 25, 33, 32, 23}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {25, "hex_9_4@m3", "28", false, false, false, false, 4, -1, {17, -1, -1, 34, 33, 24}, 0, 0, 0, 0, 0, 0, 0, 0, true},
    {26, "hex_1_5@m3", "29", false, false, false, false, -4, 0, {-1, 18, 27, 35, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {27, "hex_2_5@m3", "30", false, false, false, false, -3, 0, {18, 19, 28, 36, 35, 26}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {28, "hex_3_5@m3", "31", false, true, false, false, -2, 0, {19, 20, 29, 37, 36, 27}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {29, "hex_4_5@m3", "32", false, false, false, false, -1, 0, {20, 21, 30, 38, 37, 28}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {30, "hex_5_5@m3", "33", false, false, false, false, 0, 0, {21, 22, 31, 39, 38, 29}, 0, 0, 0, 0, 0, 0, 1, 4, false},
    {31, "hex_6_5@m3", "34", false, true, false, false, 1, 0, {22, 23, 32, 40, 39, 30}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {32, "hex_7_5@m3", "35", false, true, false, false, 2, 0, {23, 24, 33, 41, 40, 31}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {33, "hex_8_5@m3", "36", false, true, false, false, 3, 0, {24, 25, 34, 42, 41, 32}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {34, "hex_9_5@m3", "37", false, false, false, false, 4, 0, {25, -1, -1, -1, 42, 33}, 0, 0, 0, 2, 0, 0, 0, 0, false},
    {35, "hex_2_6@m3", "38", false, false, false, false, -4, 1, {26, 27, 36, 43, -1, -1}, 0, 0, 0, 2, 0, 0, 0, 0, false},
    {36, "hex_3_6@m3", "39", false, false, false, false, -3, 1, {27, 28, 37, 44, 43, 35}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {37, "hex_4_6@m3", "40", false, false, false, false, -2, 1, {28, 29, 38, 45, 44, 36}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {38, "hex_5_6@m3", "41", false, true, false, false, -1, 1, {29, 30, 39, 46, 45, 37}, 0, 0, 0, 0, 2, 0, 0, 0, false},
    {39, "hex_6_6@m3", "42", false, true, false, false, 0, 1, {30, 31, 40, 47, 46, 38}, 0, 0, 1, 0, 2, 0, 0, 0, false},
    {40, "hex_7_6@m3", "43", false, true, false, false, 1, 1, {31, 32, 41, 48, 47, 39}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {41, "hex_8_6@m3", "44", false, false, false, false, 2, 1, {32, 33, 42, 49, 48, 40}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {42, "hex_9_6@m3", "45", false, false, false, false, 3, 1, {33, 34, -1, -1, 49, 41}, 0, 2, 0, 0, 0, 0, 0, 0, false},
    {43, "hex_2_7@m3", "46", false, false, false, true, -4, 2, {35, 36, 44, 50, -1, -1}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {44, "hex_3_7@m3", "47", false, false, false, false, -3, 2, {36, 37, 45, 51, 50, 43}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {45, "hex_4_7@m3", "48", false, true, false, false, -2, 2, {37, 38, 46, 52, 51, 44}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {46, "hex_5_7@m3", "49", false, true, false, false, -1, 2, {38, 39, 47, 53, 52, 45}, 0, 0, 0, 0, 2, 0, 0, 0, false},
    {47, "hex_6_7@m3", "50", false, false, false, false, 0, 2, {39, 40, 48, 54, 53, 46}, 0, 0, 2, 0, 0, 0, 0, 0, false},
    {48, "hex_7_7@m3", "51", false, false, false, false, 1, 2, {40, 41, 49, 55, 54, 47}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {49, "hex_8_7@m3", "52", false, false, false, false, 2, 2, {41, 42, -1, -1, 55, 48}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {50, "hex_3_8@m3", "53", false, false, false, false, -4, 3, {43, 44, 51, 56, -1, -1}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {51, "hex_4_8@m3", "54", false, false, false, false, -3, 3, {44, 45, 52, 57, 56, 50}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {52, "hex_5_8@m3", "55", false, false, false, false, -2, 3, {45, 46, 53, 58, 57, 51}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {53, "hex_6_8@m3", "56", false, false, false, false, -1, 3, {46, 47, 54, 59, 58, 52}, 1, 0, 1, 0, 0, 0, 0, 0, false},
    {54, "hex_7_8@m3", "57", false, false, false, false, 0, 3, {47, 48, 55, 60, 59, 53}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {55, "hex_8_8@m3", "58", false, false, false, false, 1, 3, {48, 49, -1, -1, 60, 54}, 0, 0, 1, 0, 0, 0, 0, 0, false},
    {56, "hex_3_9@m3", "59", false, false, false, false, -4, 4, {50, 51, 57, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, true},
    {57, "hex_4_9@m3", "60", false, false, false, false, -3, 4, {51, 52, 58, -1, -1, 56}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {58, "hex_5_9@m3", "61", false, false, false, false, -2, 4, {52, 53, 59, -1, -1, 57}, 0, 0, 0, 1, 0, 0, 0, 0, false},
    {59, "hex_6_9@m3", "62", false, false, false, false, -1, 4, {53, 54, 60, -1, -1, 58}, 0, 1, 0, 0, 0, 0, 0, 0, false},
    {60, "hex_7_9@m3", "63", false, false, false, false, 0, 4, {54, 55, -1, -1, -1, 59}, 1, 0, 0, 0, 0, 0, 0, 0, false},
    {61, "hex_0_1@m3", "", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {62, "hex_0_2@m3", "c02", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
    {63, "hex_0_3@m3", "c01", true, false, false, false, 127, 127, {-1, -1, -1, -1, -1, -1}, 0, 0, 0, 0, 0, 0, 0, 0, false},
  },
};

const TMMilestoneDef kMapMilestones[kNumMaps][kNumMapMilestones] = {
  {
    {TMMilestoneKind::kMsTerraformer, "Terraformer", 35},
    {TMMilestoneKind::kMsMayor, "Mayor", 3},
    {TMMilestoneKind::kMsGardener, "Gardener", 3},
    {TMMilestoneKind::kMsBuilder, "Builder", 8},
    {TMMilestoneKind::kMsPlanner, "Planner", 16},
  },
  {
    {TMMilestoneKind::kMsGeneralist, "Generalist", 1},
    {TMMilestoneKind::kMsSpecialist, "Specialist", 10},
    {TMMilestoneKind::kMsEcologist, "Ecologist", 4},
    {TMMilestoneKind::kMsTycoon, "Tycoon", 15},
    {TMMilestoneKind::kMsLegend, "Legend", 5},
  },
  {
    {TMMilestoneKind::kMsDiversifier, "Diversifier", 8},
    {TMMilestoneKind::kMsTactician, "Tactician", 5},
    {TMMilestoneKind::kMsPolarExplorer, "Polar Explorer", 3},
    {TMMilestoneKind::kMsEnergizer, "Energizer", 6},
    {TMMilestoneKind::kMsRimSettler, "Rim Settler", 3},
  },
  {
    {TMMilestoneKind::kMsAgronomist, "Agronomist", 4},
    {TMMilestoneKind::kMsEngineer, "Engineer", 10},
    {TMMilestoneKind::kMsSpacefarer, "Spacefarer", 4},
    {TMMilestoneKind::kMsGeologist, "Geologist", 3},
    {TMMilestoneKind::kMsFarmer, "Farmer", 5},
  },
};

const TMAwardDef kMapAwards[kNumMaps][kNumMapAwards] = {
  {
    {TMAwardKind::kAwLandlord, "Landlord"},
    {TMAwardKind::kAwBanker, "Banker"},
    {TMAwardKind::kAwScientist, "Scientist"},
    {TMAwardKind::kAwThermalist, "Thermalist"},
    {TMAwardKind::kAwMiner, "Miner"},
  },
  {
    {TMAwardKind::kAwCelebrity, "Celebrity"},
    {TMAwardKind::kAwIndustrialist, "Industrialist"},
    {TMAwardKind::kAwDesertSettler, "Desert Settler"},
    {TMAwardKind::kAwEstateDealer, "Estate Dealer"},
    {TMAwardKind::kAwBenefactor, "Benefactor"},
  },
  {
    {TMAwardKind::kAwCultivator, "Cultivator"},
    {TMAwardKind::kAwMagnate, "Magnate"},
    {TMAwardKind::kAwSpaceBaron, "Space Baron"},
    {TMAwardKind::kAwEccentric, "Eccentric"},
    {TMAwardKind::kAwContractor, "Contractor"},
  },
  {
    {TMAwardKind::kAwTraveller, "Traveller"},
    {TMAwardKind::kAwLandscaper, "Landscaper"},
    {TMAwardKind::kAwHighlander, "Highlander"},
    {TMAwardKind::kAwPromoter, "Promoter"},
    {TMAwardKind::kAwBlacksmith, "Blacksmith"},
  },
};

namespace {

std::string NormalizeLookupName(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (unsigned char ch : sv) {
    if (std::isalnum(ch)) {
      out.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  if (out == "ceosfavouriteproject") {
    return "ceosfavoriteproject";
  }
  if (out == "beginnercorp") {
    return "beginnercorporation";
  }
  if (out == "biolabs") {
    return "biolab";
  }
  if (out == "excentricsponsor") {
    return "eccentricsponsor";
  }
  return out;
}

}  // namespace

const TMCardDef* FindCardByName(std::string_view name) {
  for (const auto& c : kCards) {
    if (name == c.name) return &c;
  }
  const std::string target = NormalizeLookupName(name);
  if (target.empty()) return nullptr;
  for (const auto& c : kCards) {
    if (NormalizeLookupName(c.name) == target) return &c;
  }
  return nullptr;
}

int FindCardIdByName(std::string_view name) {
  const auto* c = FindCardByName(name);
  return c ? static_cast<int>(c->card_id) : -1;
}

const TMCardDef* FindCardByBgaId(int bga_id) {
  if (bga_id < 1 || bga_id > kNumProjectCards) return nullptr;
  return &kCards[bga_id - 1];
}

int FindCardIdByBgaId(int bga_id) {
  if (bga_id < 1 || bga_id > kNumProjectCards) return -1;
  return bga_id - 1;
}

const TMPreludeDef* FindPreludeByName(std::string_view name) {
  for (const auto& p : kPreludes) {
    if (name == p.name) return &p;
  }
  const std::string target = NormalizeLookupName(name);
  if (target.empty()) return nullptr;
  for (const auto& p : kPreludes) {
    if (NormalizeLookupName(p.name) == target) return &p;
  }
  return nullptr;
}

const TMPreludeDef* FindPreludeByCode(std::string_view bga_code) {
  for (const auto& p : kPreludes) {
    if (bga_code == p.bga_code) return &p;
  }
  return nullptr;
}

const TMCorpDef* FindCorpByName(std::string_view name) {
  for (const auto& c : kCorps) {
    if (name == c.name) return &c;
  }
  const std::string target = NormalizeLookupName(name);
  if (target.empty()) return nullptr;
  for (const auto& c : kCorps) {
    if (NormalizeLookupName(c.name) == target) return &c;
  }
  return nullptr;
}

const TMCorpDef* FindCorpByBgaId(int bga_id) {
  for (const auto& c : kCorps) {
    if (c.bga_id == bga_id) return &c;
  }
  return nullptr;
}

const TMHexDef* FindHexByBgaHex(std::string_view bga_hex) {
  for (int m = 0; m < kNumMaps; ++m) {
    for (const auto& h : kMaps[m]) {
      if (bga_hex == h.bga_hex) return &h;
    }
  }
  return nullptr;
}

const TMHexDef* FindHexByOssSpaceId(int map_id, std::string_view oss_space_id) {
  if (oss_space_id.empty() || map_id < 0 || map_id >= kNumMaps) return nullptr;
  for (const auto& h : kMaps[map_id]) {
    if (oss_space_id == h.oss_space_id) return &h;
  }
  return nullptr;
}

const TMHexDef* FindHexByOssSpaceId(std::string_view oss_space_id) {
  return FindHexByOssSpaceId(0, oss_space_id);
}

int FindHexIdByBgaHex(std::string_view bga_hex) {
  const auto* h = FindHexByBgaHex(bga_hex);
  return h ? static_cast<int>(h->hex_id) : -1;
}

int FindHexIdByOssSpaceId(int map_id, std::string_view oss_space_id) {
  const auto* h = FindHexByOssSpaceId(map_id, oss_space_id);
  return h ? static_cast<int>(h->hex_id) : -1;
}

int FindHexIdByOssSpaceId(std::string_view oss_space_id) {
  return FindHexIdByOssSpaceId(0, oss_space_id);
}

}  // namespace board_ai::terraformingmars
