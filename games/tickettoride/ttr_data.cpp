#include "ttr_data.h"

#include <algorithm>
#include <cstddef>

namespace board_ai::tickettoride {

const std::array<CityDef, kNumCities> kCities = {{
    { 0, "Atlanta", 0.780552f, 0.366869f},
    { 1, "Boston", 0.945173f, 0.793558f},
    { 2, "Calgary", 0.234724f, 0.871470f},
    { 3, "Charleston", 0.871931f, 0.356411f},
    { 4, "Chicago", 0.683942f, 0.596423f},
    { 5, "Dallas", 0.554548f, 0.220979f},
    { 6, "Denver", 0.390276f, 0.451056f},
    { 7, "Duluth", 0.563616f, 0.685840f},
    { 8, "El Paso", 0.377720f, 0.185421f},
    { 9, "Helena", 0.332729f, 0.677473f},
    {10, "Houston", 0.595354f, 0.162937f},
    {11, "Kansas City", 0.554897f, 0.477201f},
    {12, "Las Vegas", 0.207520f, 0.335495f},
    {13, "Little Rock", 0.623256f, 0.344384f},
    {14, "Los Angeles", 0.144740f, 0.250261f},
    {15, "Miami", 0.903669f, 0.125288f},
    {16, "Montreal", 0.875418f, 0.877745f},
    {17, "Nashville", 0.731027f, 0.418636f},
    {18, "New Orleans", 0.686035f, 0.180192f},
    {19, "New York", 0.893903f, 0.683748f},
    {20, "Oklahoma City", 0.535365f, 0.350136f},
    {21, "Omaha", 0.534668f, 0.551454f},
    {22, "Phoenix", 0.261579f, 0.240326f},
    {23, "Pittsburgh", 0.811593f, 0.617862f},
    {24, "Portland", 0.082310f, 0.690546f},
    {25, "Raleigh", 0.844727f, 0.452102f},
    {26, "Saint Louis", 0.638253f, 0.474587f},
    {27, "Salt Lake City", 0.262626f, 0.496549f},
    {28, "San Francisco", 0.068359f, 0.402426f},
    {29, "Santa Fe", 0.382952f, 0.318239f},
    {30, "Sault St. Marie", 0.688477f, 0.782577f},
    {31, "Seattle", 0.103585f, 0.766890f},
    {32, "Toronto", 0.795201f, 0.751726f},
    {33, "Vancouver", 0.108119f, 0.845848f},
    {34, "Washington", 0.901576f, 0.550931f},
    {35, "Winnipeg", 0.453404f, 0.855260f},
}};

const std::array<RouteDef, kNumRoutes> kRoutes = {{
    { 0,  0,  3, 2, kColorGray, -1, false},  // Atlanta - Charleston
    { 1,  0, 15, 5, kColBlue, -1, false},  // Atlanta - Miami
    { 2,  0, 17, 1, kColorGray, -1, false},  // Atlanta - Nashville
    { 3,  0, 18, 4, kColYellow,  4, false},  // Atlanta - New Orleans
    { 4,  0, 18, 4, kColOrange,  3, false},  // Atlanta - New Orleans
    { 5,  0, 25, 2, kColorGray, -1, true},  // Atlanta - Raleigh
    { 6,  1, 16, 2, kColorGray, -1, true},  // Boston - Montreal
    { 7,  1, 19, 2, kColYellow,  8, false},  // Boston - New York
    { 8,  1, 19, 2, kColRed,  7, false},  // Boston - New York
    { 9,  2,  9, 4, kColorGray, -1, false},  // Calgary - Helena
    {10,  2, 31, 4, kColorGray, -1, false},  // Calgary - Seattle
    {11,  2, 33, 3, kColorGray, -1, false},  // Calgary - Vancouver
    {12,  2, 35, 6, kColWhite, -1, false},  // Calgary - Winnipeg
    {13,  3, 15, 4, kColPink, -1, false},  // Charleston - Miami
    {14,  3, 25, 2, kColorGray, -1, false},  // Charleston - Raleigh
    {15,  4,  7, 3, kColRed, -1, false},  // Chicago - Duluth
    {16,  4, 21, 4, kColBlue, -1, false},  // Chicago - Omaha
    {17,  4, 23, 3, kColOrange, 18, false},  // Chicago - Pittsburgh
    {18,  4, 23, 3, kColBlack, 17, false},  // Chicago - Pittsburgh
    {19,  4, 26, 2, kColWhite, 20, false},  // Chicago - Saint Louis
    {20,  4, 26, 2, kColGreen, 19, false},  // Chicago - Saint Louis
    {21,  4, 32, 4, kColWhite, -1, false},  // Chicago - Toronto
    {22,  5,  8, 4, kColRed, -1, false},  // Dallas - El Paso
    {23,  5, 10, 1, kColorGray, -1, true},  // Dallas - Houston
    {24,  5, 13, 2, kColorGray, -1, false},  // Dallas - Little Rock
    {25,  5, 20, 2, kColorGray, -1, true},  // Dallas - Oklahoma City
    {26,  6,  9, 4, kColGreen, -1, false},  // Denver - Helena
    {27,  6, 11, 4, kColOrange, 28, false},  // Denver - Kansas City
    {28,  6, 11, 4, kColBlack, 27, false},  // Denver - Kansas City
    {29,  6, 20, 4, kColRed, -1, false},  // Denver - Oklahoma City
    {30,  6, 21, 4, kColPink, -1, false},  // Denver - Omaha
    {31,  6, 22, 5, kColWhite, -1, false},  // Denver - Phoenix
    {32,  6, 27, 3, kColYellow, 33, false},  // Denver - Salt Lake City
    {33,  6, 27, 3, kColRed, 32, false},  // Denver - Salt Lake City
    {34,  6, 29, 2, kColorGray, -1, false},  // Denver - Santa Fe
    {35,  7,  9, 6, kColOrange, -1, false},  // Duluth - Helena
    {36,  7, 21, 2, kColorGray, -1, true},  // Duluth - Omaha
    {37,  7, 30, 3, kColorGray, -1, false},  // Duluth - Sault St. Marie
    {38,  7, 32, 6, kColPink, -1, false},  // Duluth - Toronto
    {39,  7, 35, 4, kColBlack, -1, false},  // Duluth - Winnipeg
    {40,  8, 10, 6, kColGreen, -1, false},  // El Paso - Houston
    {41,  8, 14, 6, kColBlack, -1, false},  // El Paso - Los Angeles
    {42,  8, 20, 5, kColYellow, -1, false},  // El Paso - Oklahoma City
    {43,  8, 22, 3, kColorGray, -1, false},  // El Paso - Phoenix
    {44,  8, 29, 2, kColorGray, -1, false},  // El Paso - Santa Fe
    {45,  9, 21, 5, kColRed, -1, false},  // Helena - Omaha
    {46,  9, 27, 3, kColPink, -1, false},  // Helena - Salt Lake City
    {47,  9, 31, 6, kColYellow, -1, false},  // Helena - Seattle
    {48,  9, 35, 4, kColBlue, -1, false},  // Helena - Winnipeg
    {49, 10, 18, 2, kColorGray, -1, false},  // Houston - New Orleans
    {50, 11, 20, 2, kColorGray, -1, true},  // Kansas City - Oklahoma City
    {51, 11, 21, 1, kColorGray, -1, true},  // Kansas City - Omaha
    {52, 11, 26, 2, kColPink, 53, false},  // Kansas City - Saint Louis
    {53, 11, 26, 2, kColBlue, 52, false},  // Kansas City - Saint Louis
    {54, 12, 14, 2, kColorGray, -1, false},  // Las Vegas - Los Angeles
    {55, 12, 27, 3, kColOrange, -1, false},  // Las Vegas - Salt Lake City
    {56, 13, 17, 3, kColWhite, -1, false},  // Little Rock - Nashville
    {57, 13, 18, 3, kColGreen, -1, false},  // Little Rock - New Orleans
    {58, 13, 20, 2, kColorGray, -1, false},  // Little Rock - Oklahoma City
    {59, 13, 26, 2, kColorGray, -1, false},  // Little Rock - Saint Louis
    {60, 14, 22, 3, kColorGray, -1, false},  // Los Angeles - Phoenix
    {61, 14, 28, 3, kColPink, 62, false},  // Los Angeles - San Francisco
    {62, 14, 28, 3, kColYellow, 61, false},  // Los Angeles - San Francisco
    {63, 15, 18, 6, kColRed, -1, false},  // Miami - New Orleans
    {64, 16, 19, 3, kColBlue, -1, false},  // Montreal - New York
    {65, 16, 30, 5, kColBlack, -1, false},  // Montreal - Sault St. Marie
    {66, 16, 32, 3, kColorGray, -1, false},  // Montreal - Toronto
    {67, 17, 23, 4, kColYellow, -1, false},  // Nashville - Pittsburgh
    {68, 17, 25, 3, kColBlack, -1, false},  // Nashville - Raleigh
    {69, 17, 26, 2, kColorGray, -1, false},  // Nashville - Saint Louis
    {70, 19, 23, 2, kColWhite, 71, false},  // New York - Pittsburgh
    {71, 19, 23, 2, kColGreen, 70, false},  // New York - Pittsburgh
    {72, 19, 34, 2, kColOrange, 73, false},  // New York - Washington
    {73, 19, 34, 2, kColBlack, 72, false},  // New York - Washington
    {74, 20, 29, 3, kColBlue, -1, false},  // Oklahoma City - Santa Fe
    {75, 22, 29, 3, kColorGray, -1, false},  // Phoenix - Santa Fe
    {76, 23, 25, 2, kColorGray, -1, false},  // Pittsburgh - Raleigh
    {77, 23, 26, 5, kColGreen, -1, false},  // Pittsburgh - Saint Louis
    {78, 23, 32, 2, kColorGray, -1, false},  // Pittsburgh - Toronto
    {79, 23, 34, 2, kColorGray, -1, false},  // Pittsburgh - Washington
    {80, 24, 27, 6, kColBlue, -1, false},  // Portland - Salt Lake City
    {81, 24, 28, 5, kColPink, 82, false},  // Portland - San Francisco
    {82, 24, 28, 5, kColGreen, 81, false},  // Portland - San Francisco
    {83, 24, 31, 1, kColorGray, -1, true},  // Portland - Seattle
    {84, 25, 34, 2, kColorGray, -1, true},  // Raleigh - Washington
    {85, 27, 28, 5, kColWhite, 86, false},  // Salt Lake City - San Francisco
    {86, 27, 28, 5, kColOrange, 85, false},  // Salt Lake City - San Francisco
    {87, 30, 32, 2, kColorGray, -1, false},  // Sault St. Marie - Toronto
    {88, 30, 35, 6, kColorGray, -1, false},  // Sault St. Marie - Winnipeg
    {89, 31, 33, 1, kColorGray, -1, true},  // Seattle - Vancouver
}};

const std::array<TicketDef, kNumTickets> kTickets = {{
    { 0,  6,  8,  4},  // Denver - El Paso
    { 1, 10, 11,  5},  // Houston - Kansas City
    { 2,  0, 19,  6},  // Atlanta - New York
    { 3,  2, 27,  7},  // Calgary - Salt Lake City
    { 4,  4, 18,  7},  // Chicago - New Orleans
    { 5,  7, 10,  8},  // Duluth - Houston
    { 6,  9, 14,  8},  // Helena - Los Angeles
    { 7, 17, 30,  8},  // Nashville - Sault St. Marie
    { 8,  0, 16,  9},  // Atlanta - Montreal
    { 9,  4, 29,  9},  // Chicago - Santa Fe
    {10, 14, 31,  9},  // Los Angeles - Seattle
    {11, 20, 30,  9},  // Oklahoma City - Sault St. Marie
    {12,  7,  8, 10},  // Duluth - El Paso
    {13, 15, 32, 10},  // Miami - Toronto
    {14,  5, 19, 11},  // Dallas - New York
    {15,  6, 23, 11},  // Denver - Pittsburgh
    {16, 13, 35, 11},  // Little Rock - Winnipeg
    {17, 22, 24, 11},  // Phoenix - Portland
    {18,  1, 15, 12},  // Boston - Miami
    {19, 10, 35, 12},  // Houston - Winnipeg
    {20,  2, 22, 13},  // Calgary - Phoenix
    {21, 16, 18, 13},  // Montreal - New Orleans
    {22, 29, 33, 13},  // Santa Fe - Vancouver
    {23,  4, 14, 16},  // Chicago - Los Angeles
    {24,  0, 28, 17},  // Atlanta - San Francisco
    {25, 17, 24, 17},  // Nashville - Portland
    {26, 14, 15, 20},  // Los Angeles - Miami
    {27, 16, 33, 20},  // Montreal - Vancouver
    {28, 14, 19, 21},  // Los Angeles - New York
    {29, 19, 31, 22},  // New York - Seattle
}};

const MapTopology& map_topology() {
  static const MapTopology topo = []() {
    MapTopology t{};
    constexpr int kInf = 999;
    for (int i = 0; i < kNumCities; ++i) {
      for (int j = 0; j < kNumCities; ++j) {
        t.base_dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = (i == j) ? 0 : kInf;
      }
    }
    std::array<std::array<bool, kNumCities>, kNumCities> pair_seen{};
    for (int r = 0; r < kNumRoutes; ++r) {
      const auto& rd = kRoutes[static_cast<std::size_t>(r)];
      const auto a = static_cast<std::size_t>(rd.city_a);
      const auto b = static_cast<std::size_t>(rd.city_b);
      t.adj_routes[a][static_cast<std::size_t>(t.adj_count[a]++)] = r;
      t.adj_routes[b][static_cast<std::size_t>(t.adj_count[b]++)] = r;
      if (rd.length < t.base_dist[a][b]) {
        t.base_dist[a][b] = rd.length;
        t.base_dist[b][a] = rd.length;
      }
      if (!pair_seen[a][b]) {
        pair_seen[a][b] = true;
        pair_seen[b][a] = true;
        t.total_city_degree[a] += 1;
        t.total_city_degree[b] += 1;
      }
      const int cidx = (rd.color == kColorGray) ? kNumColors : rd.color;
      t.total_color_spaces[static_cast<std::size_t>(cidx)] += rd.length;
    }
    // Floyd-Warshall for all-pairs baseline distances.
    for (int k = 0; k < kNumCities; ++k) {
      for (int i = 0; i < kNumCities; ++i) {
        for (int j = 0; j < kNumCities; ++j) {
          const int via = t.base_dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] +
                          t.base_dist[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
          if (via < t.base_dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]) {
            t.base_dist[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = via;
          }
        }
      }
    }
    return t;
  }();
  return topo;
}

}  // namespace board_ai::tickettoride
