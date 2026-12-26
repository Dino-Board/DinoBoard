# Documentation Update Guide

## What to update after code changes

| Change type | Update |
|-------------|--------|
| New game added | `games/manifest.json` (sources + capabilities), one concise table row in `README.md` & `README_CN.md`, `FEATURES_OVERVIEW.md`, and `docs/games/<game>_api.md` |
| Game variant / V2 model / encoder upgraded | `games/manifest.json` and `FEATURES_OVERVIEW.md` (in `README.md` / `README_CN.md`, only flip `✗` → `✓` in existing table cells if needed — never add prose paragraphs or model/encoder notes) |
| New framework feature | `ALGORITHM_OVERVIEW.md` if it affects search/viz/protocol; relevant skill reference.md |
| Config field added/renamed | `.agents/skills/game-config/reference.md` |
| Web API changed | `.agents/skills/web-dev/api.md` |
| Training feature added | `.agents/skills/game-ai/training.md` or `.agents/skills/training/` |
| C++ interface changed | `.agents/skills/game-rules/` or `.agents/skills/game-ai/` (whichever interface) |
| Bug fixed | Nothing unless it reveals a new pitfall worth documenting in the relevant skill's "Known Issues" section |
| Test added/renamed | `.agents/skills/game-test/` if test patterns changed |
| Any skill edited | Keep `.agents/skills/`, `.claude/skills/`, and `.cursor/rules/*.mdc` in sync |

## Top-level docs (human-facing, committed to git)

| File | Purpose | Keep it |
|------|---------|---------|
| `README.md` / `README_CN.md` | External first impression | Strictly concise (~150 lines max), zero implementation/model details |
| `FEATURES_OVERVIEW.md` | Developer capability map | Concise capability overview; per-game technical highlights live here, link to skills for details |
| `ALGORITHM_OVERVIEW.md` | Algorithm introduction | Under 400 lines, concepts not code paths |
| `docs/FRAMEWORK_DESIGN_RATIONALE.md` | Design motivation | Only update if design philosophy changes |
| `docs/games/<game>_api.md` | Per-game API integration | Action encoding + events + snapshot fields |

### Keep `README.md` / `README_CN.md` strictly concise

`README.md` and `README_CN.md` are external landing pages, not release notes or model catalogs:
- In the **Games** section, keep **only the summary table and the one-line cell legend**.
- Do **not** add "Notable variants & models" blocks, internal config/model IDs (`*_tok_v2`, `*_mix`, etc.), encoder architectures (`type_pool`, `RelationBias`), belief network details, or per-game feature prose. Put per-game technical highlights in `FEATURES_OVERVIEW.md` and integration details in `docs/games/<game>_api.md`.
- Keep new sections or callout paragraphs out of the README unless explicitly requested by the user.

## Format rules

- **English only** in skills (exception: i18n code examples can have Chinese strings)
- **No hardcoded counts** — never write "8 games", "19 skills", "3552 lines". These go stale. Say "games listed in manifest.json" instead.
- **No line number references** to source code — they go stale after any edit
- **No "last updated" dates** — git blame is the source of truth
- **Keep it DRY** — each fact lives in exactly one place. Other files link, not repeat.
- **Skill reference files: 80-250 lines** — if a reference.md exceeds 250 lines, split the skill into two

## What NOT to write

- Per-game variant callouts, internal model names, or encoder/belief architecture summaries in `README.md` / `README_CN.md` (put those in `FEATURES_OVERVIEW.md`)
- Code patterns that can be derived by reading existing games (just say "mirror closest existing game")
- Git history / changelog entries (git log is canonical)
- Debugging solutions (the fix is in the code; commit message has context)
- Invariants that are already enforced by CI tests (just name the test)
- Temporary state or in-progress work
