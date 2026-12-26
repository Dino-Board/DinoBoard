add_library(game_sevenwondersduel STATIC
    core/swd_material_data.cpp
    core/swd_action_registry.cpp
    core/swd_core_rules.cpp
    core/swd_core.cpp
    core/swd_core_heuristic.cpp
    swd_actions.cpp
    swd_state.cpp
    swd_rules.cpp
    swd_encoder.cpp
    swd_belief.cpp
    swd_v2_encoder.cpp
    swd_v2_belief.cpp
    heuristic/swd_rule_heuristic.cpp
    swd_register.cpp
)
target_include_directories(game_sevenwondersduel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_sevenwondersduel PUBLIC dinoboard_core)
