add_library(game_tickettoride STATIC
    ttr_data.cpp
    ttr_state.cpp
    ttr_rules.cpp
    ttr_belief.cpp
    ttr_encoder.cpp
    ttr_register.cpp
    heuristic/ttr_rule_heuristic.cpp
)
target_include_directories(game_tickettoride PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_tickettoride PUBLIC dinoboard_core)
