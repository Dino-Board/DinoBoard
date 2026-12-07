add_library(game_forestshuffle STATIC
    forestshuffle_data.cpp
    forestshuffle_state.cpp
    forestshuffle_rules.cpp
    forestshuffle_belief.cpp
    forestshuffle_encoder.cpp
    forestshuffle_register.cpp
    heuristic/forestshuffle_rule_heuristic.cpp
)
target_include_directories(game_forestshuffle PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_forestshuffle PUBLIC dinoboard_core)
