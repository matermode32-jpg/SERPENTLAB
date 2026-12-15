# Snake — Phase 1: The World

A 20 × 20 Snake world with original pixel art drawn entirely in code
(no external assets, so no licensing concerns).

## Files

| File         | Purpose                                                                 |
|--------------|-------------------------------------------------------------------------|
| `index.html` | The game: canvas board, HUD, overlays, keyboard/touch input. Open it in any browser — no server needed. |
| `snake.js`   | Pure game rules (no DOM). Works in browser (`window.SnakeLogic`) and Node (`module.exports`). |
| `test_snake.js` | Headless rule tests. Run: `node test_snake.js` |
| `observation.js` | Phase 2 pure observation module (11-value sensory vector) |
| `test_observation.js` | Observation tests. Run: `node test_observation.js` |
| `brain.js` | Phase 3 TensorFlow.js neural network (11→64→32→3, inference only) |
| `test_brain.js` | Brain tests. Run: `node test_brain.js` |

## World rules

- **Grid:** 20 × 20. The border ring is brick wall on all four sides;
  the playable interior is 18 × 18 (coordinates 1–18).
- **Snake:** starts at length 3, head at (10,10), moving right.
- **Movement:** exactly one cell per step (150 ms, speeding up slightly per apple).
- **Apple:** one at a time, always on a random empty interior cell
  (never on the snake or in a wall). Eating grows the snake by 1.
- **Death:** hitting a wall or the snake's own body ends the attempt.
  Moving into the cell the tail is vacating this step is legal.
- **Win:** filling the entire interior ends the game in a win.
- A fast double-turn within one tick cannot reverse the snake into itself.

## Controls

| Key | Action |
|-----|--------|
| `←↑↓→` / `WASD` | Steer (starts the game from READY) |
| `Space` / `P` | Pause / resume |
| `Enter` | Start / retry |
| `R` | Restart |
| `.` (while paused) | Advance exactly one cell — debug single-step |
| `G` | Toggle debug grid + cell coordinates |
| `B` | Sound effects on/off (also in the ⚙ settings panel) |
| `V` | Observation debug mode on/off (Phase 2) |

## Audio

All audio is synthesized live with the WebAudio API — no audio files
and no background music. Sound effects only: a pitch-climbing blip on
each apple, a descending jingle on death, and short arpeggios on
start/win. Browsers require a user gesture before audio can start, so
sound begins on your first key press or click. The SFX preference
persists in `localStorage`; the engine is exposed as
`window.SnakeAudio` for debugging. The SFX toggle and the full controls
reference live in the gear (⚙) settings panel in the top-left corner —
click the gear to open, click outside or press `Esc` to close.

A touch D-pad appears on coarse-pointer devices. The game auto-pauses
when the tab is hidden.

## Verification (Phase 1 pass conditions)

- `node test_snake.js` — 18 tests: initial state, one-cell steps, eating/growth,
  wall death on all 4 sides, self-collision, tail-vacation rule, reversal
  rejection, double-turn safety, 200-seed apple-spawn stress, pause/step,
  queued-input-while-paused, consecutive apples with the `length == score + 3`
  invariant, restart-after-death state reset, game-over/win lockout, and the
  board-full win. (Phase 1 QA also re-verified the renderer in a live browser:
  directional head sprites, key-repeat guard, button blur, real button clicks,
  death → retry, and zero console errors.)

## Phase 2 — Observation system

`observation.js` is a pure, non-mutating function over the Phase 1 game
state (`window.SnakeObservation` in the browser, `require()` in Node).
`getObservation(game)` returns named fields plus `vector` — exactly 11
values, stable order:

| Index | Name | Meaning |
|---|---|---|
| 0 | `danger_straight` | Next cell ahead collides (wall/body, tail-aware) |
| 1 | `danger_right` | Next cell to the snake's right collides |
| 2 | `danger_left` | Next cell to the snake's left collides |
| 3–6 | `direction_up/down/left/right` | Absolute heading, one-hot |
| 7–10 | `food_left/right/up/down` | Apple relative to head (independent binaries; Y grows downward) |

Danger uses the engine's own `isWall` + `cellHitsBody` rules (shared
helper in `snake.js`), so the vacating-tail cell reports safe unless
the step eats. Press `V` in the game for the visual debug mode: green/
red next-cell tints (S/R/L), gold apple-direction arrows, white heading
arrow, and an OBSERVATION panel listing all 11 values. Observations are
display-only — keyboard control is unchanged and nothing auto-steers.
Tests: `node test_observation.js` (14 tests incl. all 13 specified cases).

## Phase 3 — Neural network (inference only)

`brain.js` wraps a TensorFlow.js (4.22.0, CPU backend) feed-forward
network: **11 → 64 (ReLU) → 32 (ReLU) → 3 (linear)**, fully connected,
He-normal initialization for the hidden layers and Xavier-uniform for
the output, zero biases, seeded (1234) so initialization is reproducible.
It is created once and reused; weights are never trained or updated in
this phase. `Brain.decide(game)` runs the Phase 2 observation through
the network and returns the three action scores (STRAIGHT/LEFT/RIGHT,
relative to heading — reversal is structurally impossible), the argmax
action (deterministic tie-break), and the resulting absolute direction,
which the caller applies through the normal engine queue.

In the game, the **AI PREVIEW** toolbar button toggles inference-only
mode (banner: "UNTRAINED AI — INFERENCE ONLY" above the board; keyboard
steering is ignored while on, pause/restart work in both modes). The
collapsible **AI BRAIN** panel shows the real architecture, live
input/hidden/output activations, observation vector, output scores,
and selected action. Dependencies: `npm install` (TensorFlow.js is
loaded from `node_modules` in the browser and via `require` in Node).
Tests: `node test_brain.js` (20 tests). Run everything: `npm test`.

The AI BRAIN panel renders the **real** network on a single canvas:
all 2,848 weighted connections (green = positive, red = negative,
opacity ∝ |weight| from the live model), every neuron colored by the
activations of the same forward pass that decided, a short
input→hidden→output pulse per decision, per-output score labels, and
the selected action ringed. Hover a neuron for its layer/index/
activation, hover a connection for source/destination, weight, and
current weighted contribution; click a neuron to highlight its
incoming/outgoing connections. The ⤢ button expands the view to
near-fullscreen. Below it, the episode graph (green = success rate,
red = failure rate over completed AI episodes, latest 50, success =
≥5 apples) shows `NO TRAINING DATA YET` until real episodes are
recorded — Phase 4 training will record through the same
`recordEpisode()` hook. Exact inputs, all 64+32 activations, scores,
action, weight statistics, and inference status are in the
collapsible DEVELOPER DETAILS section. Nothing is fabricated: when
weights change (Phase 4), connections and activations update
dynamically from the model.

## Phase 4 — DQN training

`training.js` implements a Double DQN (inference network + periodically
synced target network, same 11→64→32→3 architecture; the online network
**is** the Phase 3 singleton, compiled with Adam). Centralized config:
γ=0.95, lr=0.001, Huber loss, batch 64, replay capacity 10,000
(uniform sampling, copies stored), warmup 500, ε 1.00→0.05 (×0.995 per
episode), target sync every 500 gradient updates, max 2,000 steps/episode.
Rewards: step −0.01, apple +10, fifth apple +30 (episode success),
death −10; timeouts at the step limit are recorded separately as
unsuccessful. Episodes record `{apples, steps, reward, success, reason}`
and feed the success/failure graph (latest-50 window) — keyboard and
AI-preview episodes are never recorded.

The TRAINING — DQN panel (bottom of the sidebar) controls accelerated
training (1x/5x/20x, chunked so the UI stays responsive), pause/resume,
stop, reset, and brain save/load. Checkpoints (both networks' weights +
ε, update/sync counts, episode history, best score) persist in
`localStorage` (`snake-dqn-checkpoint`), auto-saved every 10 episodes
and on stop, auto-loaded on startup; the untrained Phase 3
initialization is backed up separately (`snake-brain-backup-phase3`).
The network canvas can display either the ONLINE or TARGET brain
(segmented VIEW switch). Tests: `node test_brain.js` (31 tests);
`npm test` runs all suites. Measured evaluation (100 greedy episodes,
seeds 2000–2099, before vs after 40 training episodes): success
0% → 8%, avg apples 0.08 → 1.16 — real but early learning.
(Note: Phase 5 parity testing found and fixed a latent bug in that
evaluation — episodes whose first greedy action was STRAIGHT never
left the `ready` state and timed out as no-ops — so those Phase 4.1
numbers understated the trained model; see below.)

## Phase 5 — Arena intelligence tests (evaluation only)

`arenas.js` defines 10 obstacle arenas on the standard 20×20 board
(internal obstacles are an opt-in per-game field in `snake.js`;
games without it — keyboard, preview, training — behave exactly as
before, and obstacle cells count as danger in the unchanged 11-value
observation). Every arena is BFS-validated before use (start/body
free, legal first move, single connected free space so every
spawnable apple is reachable). Evaluation is greedy (ε=0), 100
episodes per arena on fixed seed lists (arena *i*: seeds
41000+*i*·1000 … +99), 5-apple success, 2,000-step limit, terminations
recorded separately (wall / obstacle / self / success / timeout).
No training, gradient updates, replay writes, or weight changes occur
during evaluation — verified by checksum.

The **AI Intelligence Test Center** (toolbar button) shows 10 arena
cards with previews/difficulty/seeds, per-arena RUN, RUN ALL, stop,
live progress, a success-rate comparison chart, aggregate results,
and replay of the last failed episode per arena. Results persist in
`localStorage` (`snake-arena-results`) and never enter the training
graph (`checkpoints/arena_results.json` holds the canonical Node run).
The trained checkpoint is SHA-256 protected
(`checkpoints/PROTECTED_trained40_seed1234.json`, identical hash);
evaluation loads it read-only.

Measured with the fixed evaluator (trained40 checkpoint, 1,000
episodes): aggregate success **33.6%** — Arena 01 (open) 100%,
03 (U-trap) 86%, 04 (island) 78%, 02 (barrier) 27%, 05 (paths) 14%,
10 (final maze) 13%, 09 (complex) 7%, 07 (winding) 6%, 08
(bottlenecks) 3%, 06 (dead-end) 2%. Failures are overwhelmingly
timeouts (654/1,000) from looping without eating rather than
collisions (10 total). Tests: `node test_arenas.js`.
- Browser playtest: steering, pause/single-step/resume, eating (3→4 length,
  score +1, legal respawn), wall death, retry — zero console errors.
