add_library(game_wingspan STATIC
    wingspan_data.cpp
    wingspan_state.cpp
    wingspan_rules.cpp
    wingspan_belief.cpp
    wingspan_encoder.cpp
    heuristic/wingspan_heuristic.cpp
    wingspan_register.cpp
)
target_include_directories(game_wingspan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_wingspan PUBLIC dinoboard_core)
