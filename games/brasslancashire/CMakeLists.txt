add_library(game_brasslancashire STATIC
    brasslancashire_state.cpp
    brasslancashire_rules.cpp
    brasslancashire_rules_exec.cpp
    brasslancashire_rules_io.cpp
    brasslancashire_encoder.cpp
    brasslancashire_belief.cpp
    heuristic/brasslancashire_rule_heuristic.cpp
    brasslancashire_register.cpp
)
target_include_directories(game_brasslancashire PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_brasslancashire PUBLIC dinoboard_core)
