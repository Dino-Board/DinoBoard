add_library(game_twilightstruggle STATIC
    ts_core/action_mask.cpp
    ts_core/cached_state.cpp
    ts_core/card_data.cpp
    ts_core/card_dispatcher.cpp
    ts_core/engine.cpp
    ts_core/events/early_war.cpp
    ts_core/events/mid_war.cpp
    ts_core/events/late_war.cpp
    ts_core/invariant.cpp
    ts_core/map_data.cpp
    ts_core/observation.cpp
    ts_core/ops.cpp
    ts_core/scoring.cpp
    ts_core/serialization.cpp
    ts_core/space_race.cpp
    ts_core/state_machine.cpp
    twilightstruggle_sync.cpp
    twilightstruggle_state.cpp
    twilightstruggle_rules.cpp
    twilightstruggle_card_meta.cpp
    twilightstruggle_belief.cpp
    twilightstruggle_encoder.cpp
    heuristic/twilightstruggle_rule_heuristic.cpp
    twilightstruggle_register.cpp
)
target_include_directories(game_twilightstruggle PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(game_twilightstruggle PUBLIC dinoboard_core)
