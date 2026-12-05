add_library(game_burgundy STATIC
    burgundy_state.cpp
    burgundy_rules.cpp
    burgundy_encoder.cpp
    burgundy_register.cpp
    heuristic/burgundy_rule_heuristic.cpp
)
target_include_directories(game_burgundy PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_burgundy PUBLIC dinoboard_core)
