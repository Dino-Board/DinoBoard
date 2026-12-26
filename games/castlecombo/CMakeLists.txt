add_library(game_castlecombo STATIC
    castlecombo_data.cpp
    castlecombo_state.cpp
    castlecombo_rules.cpp
    castlecombo_encoder.cpp
    castlecombo_register.cpp
    ../../heuristic/castlecombo_heuristic.cpp
)
target_include_directories(game_castlecombo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_castlecombo PUBLIC dinoboard_core)
