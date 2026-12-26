add_library(game_terraformingmars STATIC
    tm_data.cpp
    tm_state.cpp
    tm_rules.cpp
    tm_rules_board.cpp
    tm_rules_flow.cpp
    tm_rules_cards.cpp
    tm_rules_actions.cpp
    tm_belief.cpp
    tm_encoder.cpp
    tm_heuristic.cpp
    tm_register.cpp
)
target_include_directories(game_terraformingmars PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_terraformingmars PUBLIC dinoboard_core)
