add_library(game_thewhitecastle STATIC
    thewhitecastle_data.cpp
    thewhitecastle_state.cpp
    thewhitecastle_rules.cpp
    thewhitecastle_belief.cpp
    thewhitecastle_encoder.cpp
    heuristic/thewhitecastle_rule_heuristic.cpp
    thewhitecastle_register.cpp
)
target_include_directories(game_thewhitecastle PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_thewhitecastle PUBLIC dinoboard_core)
