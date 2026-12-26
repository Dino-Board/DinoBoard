add_library(game_arnak STATIC
    arnak_data.cpp
    arnak_state.cpp
    arnak_rules_core.cpp
    arnak_rules.cpp
    arnak_belief.cpp
    arnak_budget.cpp
    arnak_encoder.cpp
    heuristic/arnak_heuristic.cpp
    arnak_register.cpp
)
target_include_directories(game_arnak PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_arnak PUBLIC dinoboard_core)
