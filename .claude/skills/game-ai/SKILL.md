---
description: "Wire AI components — encoder, tracker, registration, event protocol, belief, training features, API (Phase 2 of adding a new game)"
---

# Game AI Components

Read the sub-document matching your current task:

- **IFeatureEncoder** (encode_features, masked_state, perspective): read [encoder.md](encoder.md)
- **IBeliefTracker** (init, observe, randomize_unseen): read [tracker.md](tracker.md)
- **GameBundle + GameRegistrar** (wire components, install_event_protocol): read [registration.md](registration.md)
- **Learned belief network** (unified Autoregressive Transformer belief net, tokenized public observations/history, `sequence_nll` joint deal sampling): read [belief-net.md](belief-net.md)
- **Optional training features** (heuristic, tail solver, filter, adjudicator, stats, opponent pool): read [training.md](training.md)
- **External AI integration** (observation-mode `GameSession`: initial observation, observe, decide): read [api.md](api.md)

Only read the file relevant to the current task.
