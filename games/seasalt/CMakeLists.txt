add_library(game_seasalt STATIC
    seasalt_data.cpp
    seasalt_state.cpp
    seasalt_rules.cpp
    seasalt_belief.cpp
    seasalt_net_adapter.cpp
    seasalt_register.cpp
    heuristic/seasalt_rule_heuristic.cpp
)
target_include_directories(game_seasalt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_seasalt PUBLIC dinoboard_core)
