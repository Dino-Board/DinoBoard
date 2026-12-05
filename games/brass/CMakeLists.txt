add_library(game_brass STATIC
    brass_state.cpp
    brass_rules.cpp
    brass_belief.cpp
    brass_encoder.cpp
    brass_register.cpp
    heuristic/brass_rule_heuristic.cpp
)
target_include_directories(game_brass PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_brass PUBLIC dinoboard_core)
