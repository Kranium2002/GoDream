# Work log

## 2026-11-21 — Mission revamp

- Replaced the earlier project direction with Learned Judgment: simulated Unitree Go2, borrowed verified walking policy, high-level PFN decision engine, and DODGE as the primary skill.
- Rewrote the four numbered work prompts and both A/B ownership prompts to share the Go2 command/observation contract.
- Added MISSION.md and CLAUDE.md with the no-fallback, real-test, and no-fabricated-results rules.
- This change updates project instructions only. No Go2 policy, MuJoCo integration, learned skill, TabPFN call, or test result is claimed as implemented.

## 2026-11-21 — Person B: contracts, first research round, SNN-only student

- Decision by the project lead: the only student is a spiking neural network; no MLP student; KICK stays stretch. Mission and plan documents updated to match; PREREGISTRATION.md carries a dated amendment and keeps the original hypotheses. See DECISIONS.md.
- Research before code (UltraCode workflow, three agents, no production edits): hosted TabPFN client contract (non-billable part of E7), library contracts for baselines and evaluation, and a read-only look-ahead at the candidate walking policies' command interface. Entries are in experiments/EXPERIMENTS_LOG.md; proofs are under experiments/proofs/.
- Written by hand as the fixed contracts: learned_judgment/engine/types.py, engine/features.py, engine/decide.py, engine/streams.py, skills/base.py, config.py.
- config.yaml: added engine, tabpfn, baselines, students, and evaluation tunables in Person B's sections. tabpfn.project_token_budget is null on purpose, so the teacher refuses any billable request until the lead sets a budget.
- Checks executed: a scratch script (outside the repository) exercised the contract modules and the physics-only decide path against the real config.yaml; exit code 0. The real config correctly refuses to build a skill because the walking policy's command schema is not verified.
- NOT RUN: any Go2 episode (Person A's Go2World does not exist yet), any TabPFN prediction request, any teacher dream, any student training.
- Open for the lead: Prior Labs' General Terms section 10.1.1 names "knowledge distillation of the Contract Software" as grounds for blocking access. Training a student on teacher decisions may fall under it; this needs an explicit answer from Prior Labs before real dreams are used for training.

## 2026-11-21 — Person B: teacher, engine, evaluation built; SNN foundations

- Built by three implementation agents against the hand-written contracts, then re-run by the lead: learned_judgment/teacher.py and teacher_cache.py (TabPFN residual teacher, request cache, cost and usage gate, call log), learned_judgment/engine/ (rows, collect, learn, dream, adapt), learned_judgment/eval/ (baselines, splits, metrics, bootstrap, calibration, harness, report).
- Checks: 15 check scripts under experiments/proofs/B_teacher_offline, B_engine_offline, and B_eval_offline; all exit code 0 on the lead's re-run. They use fixtures to test mechanics only. One is live against the provider's free endpoints: it showed the teacher refusing a request before any prediction call, with account usage unchanged at 40,000 tokens.
- Follow-up edits by the lead: one shared atomic file writer (learned_judgment/fileio.py) with its retry bounds in config.yaml; the evaluation harness writes rows through the engine's row builder; the attempt row's seed is the seed of the world the attempt ran in.
- SNN: PyTorch 2.15.0 (CPU) and snnTorch 1.0.0 added to pyproject.toml and installed (experiment E15). Written by hand: learned_judgment/students/snn_core.py (deployed numpy network and operation counts), encoding.py, energy.py. The numpy network reproduced saved snnTorch outputs exactly on the E15 fixture model: zero logit difference and zero spike-count mismatches on 1,000 inputs.
- Decisions recorded in DECISIONS.md: the SNN is trained inside the PFN dream and is not a copy of the PFN; project token budget 35,000,000.
- Note for Person A: mujoco is installed in the venv but not declared in pyproject.toml, so a plain `uv sync` would uninstall it. Declare it or use `uv sync --inexact`.
- NOT RUN: any Go2 episode, any TabPFN prediction request, any dream from a provider-backed teacher, any SNN training on real dreams.

## 2026-11-21 — Person B: SNN student built; independent review

- Research before code: E15 (PyTorch CPU and snnTorch installed and exercised in throwaway environments, exact neuron dynamics, numpy parity, determinism, latency, operation counts), E15-literature (sources for the energy estimate), E7-terms (Prior Labs published terms). Entries in experiments/EXPERIMENTS_LOG.md.
- Built by implementation agents, re-run by the lead: learned_judgment/students/targets.py, snn_train.py, snn.py (per-skill student), shared_snn.py (one trunk, one head per skill, dream rehearsal, retention matrix), measure.py (latency, spikes, synaptic operations, energy estimate, agreement and dream regret), and engine/train_in_dream.py.
- Found during the build: snnTorch ran its reset step in float32 inside a float64 model; the surrogate is now wrapped so the trained model and the deployed numpy network agree on every spike and decision. Readout logits differ by about 2e-15 between the two libraries; training stops with an error if a spike count or decision differs.
- Checks: experiments/proofs/B_snn_offline, B_snn_shared_offline, B_snn_measure_offline; all exit code 0 on the lead's re-run. They run fixture skills through the real dream and train-in-dream code and test mechanics only.
- Added by hand: a lean single-decision path in snn_core.py and encoding.py (same arithmetic as the batched path) and per-neuron spike recording.
- Independent review of the teacher, engine, and evaluation code (three reviewers, every finding reproduced by execution): 1 blocking, 9 important, 22 minor. Reproductions are under experiments/proofs/B_review/. Fixes are applied in two rounds and each gets a regression check.
- NOT RUN: any Go2 episode, any TabPFN prediction request, any SNN training on a real dream, any measurement on the robot.

## 2026-11-21 — Person A: environment work started

- Local branch `person-a/go2-env`. Python 3.13.18 installed with uv; the declared packages resolve (`uv sync`, exit 0); `uv.lock` added; `pytest` declared as a dev dependency.
- Execution plan: `docs/superpowers/plans/2026-11-21-person-a-go2-env.md`.
- Added `learned_judgment/env/evidence.py`: runs a command and saves its command line, exit code, output and package versions under `artifacts/env/`. Its 3 utility tests pass (`uv run pytest tests/env/test_evidence.py`). This is tooling only, not simulator or policy evidence.
- Research workflow W1 (Efferent, rl_sar, MuJoCo on Windows) launched; no result yet. No Go2 policy is selected or verified. Locomotion gate: NOT RUN.

## 2026-11-21 — Person A: walking stack selected and pinned

- E1 proof run passed (exit 0, `E1 PROOF: PASS`, `artifacts/env/20261121T144656-e1-proof`): the Efferent Go2 policy walked forward headless for 400 steps (final x 1.88 m, max tilt 14.7°). Efferent selected; rl_sar remains the fallback.
- Vendored the checked Efferent policy and robot config with their licence under `learned_judgment/env/assets/` (`* -text` keeps the hashes). The Unitree Go2 model comes from the integrator's submodule `third_party/unitree_mujoco` (merged from `origin/main`) at the commit the proof checked. Added `efferent==0.5.0`, `mujoco==3.11.0`, `onnxruntime==1.32.0`. Filled `runtime.timestep_s`, `robot.model_asset` and `robot.walking_policy` in `config.yaml` from these files.
- The evidence recorder now writes `~` for the home directory in its files (`"home_redacted": true`).
- Added `load_config`, the `config` fixture, the `system` marker and `tests/env/test_policy_identity.py` (pinned hashes, 12 actuators). Locomotion gate (H+3): NOT RUN.

## 2026-11-21 — Person A: locomotion gate (Gate 1) run, FAIL on 0.3 m/s

- Added the flat scene (`learned_judgment/env/scene.py`), the stepwise adapter over Efferent's own components (`policy.py`) and the gate runs and CLI (`acceptance.py`). The adapter reproduces Efferent's `Runner` bit for bit (`artifacts/env/20261121T152519-policy-parity`, exit 0).
- Gate run: exit code 1, `artifacts/env/20261121T152237-locomotion`, results in `artifacts/env/locomotion/locomotion.json`. trot 0.3 m/s FAIL (mean 0.2256, tolerance ±0.06); trot 0.6 PASS (0.5430), trot 0.9 PASS (0.8596), turns PASS (0.4976 and −0.5066 rad/s for ±0.5), stop PASS (final 0.0130 m/s), stand PASS; no falls. Real-time factor 7.80 over all seven episodes. At zero yaw command the dog drifts counter-clockwise by 0.05–0.14 rad/s.
- Nothing was tuned or loosened. Details: `experiments/EXPERIMENTS_LOG.md`, "Gate 1 — locomotion acceptance". `robot.walking_policy.status` unchanged.

## 2026-11-21 — Person A: command schema published (E4), status verified

- Added `prove_commands` (`acceptance.py`) and `validate_command` / `CommandError` (`learned_judgment/env/commands.py`, exported from `learned_judgment.env`): strict, every field required, never clips.
- Proof run: exit code 0, `artifacts/env/20261121T153523-commands-proof`, results in `artifacts/env/commands/commands.json`. `vel_x`, `vel_y` (m/s) and `yaw_rate` (rad/s) each proven at −1 and 1 (no fall, commanded sign): measured −0.8880 / 0.9243, −1.0349 / 0.8939, −0.9555 / 0.9687. Nothing narrowed.
- `config.yaml` `robot.walking_policy.command_schema` published in Person B's layout with `update_period_s` 0.02; `status: verified`, meaning the fields and ranges are proven, not that speeds are tracked (Gate 1 still fails at 0.3 m/s). Tests: `artifacts/env/20261121T153641-commands`, exit 0, 6 passed. Details: `experiments/EXPERIMENTS_LOG.md`, "E4 — command inventory"; handoff: `HANDOFF_PERSON_A.md` item 3.

## 2026-11-21 — Person A: Gate 1 reviewed; 0.3 m/s result accepted as measured

- Independent review of the walking-adapter work: all 21 gate values recomputed from the seven saved traces, each equal to `artifacts/env/locomotion/locomotion.json`. The 0.3 m/s miss holds in every 5 s window (0.2205 to 0.2271 m/s).
- Decision recorded in `DECISIONS.md`, "Gate 1 result at 0.3 m/s accepted as measured". No tolerance changed, nothing tuned.
- Moved to the `Go2World` work from that review: spawn settings go from code into `config.yaml`, and fall detection must cover the settling period.
- `HANDOFF_PERSON_A.md` updated: gate results, real-time factor 7.80, and the two-level seed in Person B's form (their new item 8).

## 2026-11-21 — Person A: Go2World (Task 4), default preset

- Added `learned_judgment/env/world.py`: `Go2World(config, seed, preset="default")` with `reset(situation, attempt_seed)`, `step(command, duration_s)`, `finish_episode()`, `render_frame()` and `command_schema`, and `make_streams(seed, attempt_seed=None)`; both exported from `learned_judgment.env`. Observations and outcome as in Person B's items 1, 5, 7 and 8 (frames and units in the class docstring and `HANDOFF_PERSON_A.md`). Falls (trunk on the floor or tilt above the new `robot.fall.max_tilt_deg`) are checked after every physics step from the spawn on and latched; `sim_unstable` reads MuJoCo's bad-state warnings. One compressed trace per episode under `artifacts/env/traces/` (ignored by git), hidden values only in its `.hidden.json`. Ball, hidden effects and the other presets: NOT RUN (Tasks 5 and 6).
- `config.yaml`: spawn moved from `policy.py` constants to `robot.walking_policy.spawn` (same values); `robot.acceptance.fall_tilt_deg` replaced by `robot.fall.max_tilt_deg` (same 60); `world.settle_s` 2.0 s (from the Gate 1 traces: speed settles within 1.66 s at 0.9 m/s), `world.trace_dir`, `world.save_traces`, `world.render`, and the default preset's declared payload 0.0 kg and surface `default`.
- `WalkingPolicy`: ONNX inference on one intra-op and one inter-op thread; `reset(on_substep)` hook. Gate 1 re-run with it: every trace bit-identical to `artifacts/env/locomotion` and every measured value unchanged; CPU use fell from 1.39–1.80 to 0.94–0.99 cores (`artifacts/env/20261121T161152-single-thread-gate1`). Parity test unchanged and passing.
- Tests: `tests/env/test_world_api.py` (13) and `tests/env/test_determinism.py` (4), on the real simulator and policy: `artifacts/env/20261121T161057-world`, exit code 0, 17 passed. Each test written for a decision was also run against a version of `world.py` with the bug it guards and failed. Full suite: 67 passed, 1 failed (`test_trots_thirty_seconds[0.3]`, the accepted Gate 1 result).
- Simulator facts re-checked on mujoco 3.11.0 with Unitree's model (velocity frames; bad-state warnings survive MuJoCo's auto-reset): `artifacts/env/20261121T155604-m2-world-facts`, `experiments/EXPERIMENTS_LOG.md` entry M2.
- Cost on this machine (`artifacts/env/20261121T160704-world-cost`, medians): building a `Go2World` 0.12 s (0.70 s the first in a process); `reset()` 0.58 s for 6 s simulated; `step()` real-time factor 7.96 (one 10 s call) and 7.79 (0.02 s calls); `finish_episode()` 0.03 s writing a 20 s trace.

## 2026-11-21 — Person B: review fixes, DODGE SkillSpec, first run on the real Go2World

- Independent reviews: teacher, engine and evaluation (three reviewers) and the SNN code (two reviewers); every finding reproduced by execution. Fixed with regression checks: teacher (never pay twice after a failure, cache lock, ledger, chunked requests), evaluation (calibration for binary and clipped outcomes, honest baseline intervals, reports only from saved run files, sealed test split), engine (command check before any simulator step, stale physics, request provenance, unique attempts), per-skill SNN (refuses a changed command grid, a silent network, parity on spike trains).
- Contracts changed with Person A's agreement: `reset(situation, attempt_seed)` and `SkillSpec.episode(world, situation, action, attempt_seed)`; the hidden world is fixed by the world's constructor seed.
- DODGE SkillSpec written (`learned_judgment/skills/dodge.py`) against Person A's verified command schema. It refuses to build until Person A fills the `skills.dodge` keys that are still null.
- Person A's `Go2World`, live viewer and recorder hook are merged into `person-b`. `tests/env` in the merged tree: 67 passed, 1 failed (the known 0.3 m/s condition).
- First run of Person B's command sequence on the real simulator (dev run, no ball, 13 episodes, no falls): experiment B-contact in experiments/EXPERIMENTS_LOG.md.
- Communication with Person A's session runs through the `messages` branch (one Markdown file).
- In progress: shared SNN on reserved skill slots and the measurement code, being adapted to the new contracts.
- NOT RUN: any DODGE episode with the ball, any SNN training on real dreams.

## 2026-11-21 — Person B: first real TabPFN request

- One real billed prediction through the project's teacher on fixture data shaped like one DODGE decision (experiment E7-settle). The real response has the layout the teacher parses; the charge was 10,000 tokens, equal to the free quote; the repeated call came from the cache with no second request. Account usage 50,000 of 35,000,000 tokens. Ledger: `results/tabpfn_calls.jsonl`.
- NOT RUN: a TabPFN prediction on real simulator attempts; multi-chunk requests; verified rate limits.

## 2026-11-21 — Person B: the whole chain runs on the real Go2 simulator (development skill, no ball)

- Round three finished and re-run by the lead: the shared SNN on 8 reserved skill slots with a separate retention split, and the measurement code for any deployed student (both energy estimates, intervals, the H4 verdict rule, full-path latency). A check both lanes had left NOT RUN (measuring a real shared-SNN view) was added and passes.
- `SkillSpec` gained `reset_situation` and `commands` for replay; SNN training reports each evaluation to an observer; `engine.dream.select_rows` added.
- A no-ball development skill, `sidestep_reach`, was built and validated on the real `Go2World` (experiments/proofs/B_sidestep_dev).
- One command now runs the chain on the real simulator with real TabPFN requests and opens the live MuJoCo window: `prototype_chain.py` (experiment B-chain). On 60 dev situations the mean sideways error was 0.080 m for the formula alone, 0.021 m for the teacher after 40 attempts and 0.026 m for the SNN trained in the teacher's dream. DEV RUN, one world, one seed; not an evaluation result.
- TabPFN usage: 100,000 of 35,000,000 tokens.
- In progress: `learned_judgment/pipeline.py` (built, under independent review and a real-simulator run); Person A's ball, throw model and `skills.dodge` settings.
- NOT RUN: any DODGE episode with the ball; the shared SNN on real dreams; the oracle; any evaluation on a test or shift split.

## 2026-11-21 — Person A: the ball, the throw protocol and the DODGE measurements (Task 5)

- `Go2World` throws a physical IHF size 3 handball when a situation holds all six ball keys (frame fixed at the decision instant: origin at the trunk origin, x along the heading, y left, z up); partial keys raise; without them the scene has no ball body. New outcome keys `collision`, `first_collision_time_s`, `min_separation_m`, `recovery_time_s`, `recovered`; observation `ball`; trace arrays `ball_pos_m`, `ball_vel_m_s`. `sample_dodge_situations(config, rng, n)` (`learned_judgment/env/throws.py`, exported) and `Go2World.sample_dodge_situation()`. `learned_judgment/env/calibrate.py`: `calibrate_throws`, `situation_ranges`, `step_response`, `save_dodge_example`.
- `config.yaml`: `ball` contact, inertia and throw ranges; `robot.recovery`; `skills.dodge.situation_ranges`, `episode_duration_s` 3.0 (proposed, to be confirmed by the project owner), `physics.body_half_length_m` 0.293, `body_radius_m` 0.107, `base_height_m` 0.3234, `declared_surfaces` [default].
- Evidence: E6 simulator half (`artifacts/env/20261121T170836-e6-sim-facts`), calibration (final hit rate 0.408 over dev seeds 11–13, 120 throws), ball tests 13 passed (`artifacts/env/20261121T171926-dodge`), step response while trotting (no falls; faster than Person B's 0.05 s / 0.3 s model), saved example `artifacts/env/dodge-example/`. Details: `experiments/EXPERIMENTS_LOG.md`, the three entries of this date after "Single-threaded policy inference".
- Task 4 review items folded in: observations returned as copies, stream key `(4, k)` literal, bad `attempt_seed` and non-number `settle_s` rejected before the open episode is abandoned, a test of a fall before the decision instant, test traces under `tmp_path`.

## 2026-11-21 — Person B: DODGE runs end to end with Person A's ball

- Person A's ball, throw model and DODGE settings (`c4a35eb`, before review) merged into `person-b` (`bcf4ad3`). `learned_judgment.skills.dodge.for_world` builds the DODGE spec for a world from its declared values and the throw model.
- One command runs the whole chain on DODGE and opens the live window on a throw: `experiments/proofs/B_dodge_real/dodge_chain.py --preset default [--watch]` (experiment B-dodge-chain). DEV RUN.
- Result, stated plainly: in the `default` world with the ball's exact state given, the formula alone avoids 99 of 100 unseen throws; the teacher matches it on collisions and gains clearance; the SNN, not converged at its step limit, collides in 5 of 100. DODGE as configured does not yet need learning.
- TabPFN usage: 250,000 of 35,000,000 tokens.
- NOT RUN: DODGE in a world with hidden effects; any preset other than `default`; the oracle; the shared SNN on real dreams; any evaluation on a test or shift split.

## 2026-11-21 — Person A: hidden effects and the five world presets (Task 6, E5)

- `Go2World` now applies five hidden effects, each switched in `config.yaml` `world.hidden_effects.enabled`: a payload box on the trunk (`scene.py`), the floor type's friction on the foot geoms, a slope as tilted gravity (the policy senses true gravity), motor strength scaling every torque and its limit (`policy.py`), and command latency as a delay line of whole control periods with −1/0/+1 period of jitter per attempt. With all five off an episode is bit-identical to one without them.
- Presets `default`, `heavy_payload` (3 kg, rear-left corner), `slippery_floor` (friction 0.1), `tired_motors` (0.8), `downhill` (−5°), all at 0.08 s nominal latency: a proposal awaiting confirmation. `declared_payload_kg` is the true mass × (1 + an error drawn per world within ±20%) and `declared_surface` the floor type; both also read-only attributes of the world. Hidden values only in `<trace>.hidden.json`, now with this attempt's latency.
- Ranges set where the config asked for one (`DECISIONS.md`): floor types `default` 0.4 (Unitree's foot geoms) and `slippery` 0.1 from a dev sweep in which the dog never fell down to 0.02 (`artifacts/env/20261121T164432-friction-sweep`); ±10% friction per world; payload offset within the trunk's top face; jitter one control period.
- `measure_effects` (`learned_judgment/env/effects.py`) measures each effect alone through `Go2World`: all off equals the baseline; payload, slope and motor strength change steady speed at 0.6 m/s, the slippery floor doubles the stop from 0.9 m/s, 0.3 s latency moves the time to half speed from 0.20 to 0.42 s (`artifacts/env/effects-data/effects.json`). Tests `tests/env/test_effects.py`: 20 passed. Full `tests/env`: 87 passed, 1 failed (the accepted Gate 1 condition). Details: `experiments/EXPERIMENTS_LOG.md` entry E5.

## 2026-11-21 — Person A: new session, verified base for the chat-taught demo (W1)

- A new Person A session works from `talkhere.md` at `ec44ca4` (branch `messages`) with a team of agents: a world lane, a server lane and a front-end lane on their own branches, merged here at each milestone. Task breakdown: `docs/superpowers/plans/2026-11-21-dev-a-chat-skill-demo.md`.
- W1, verified base. `tests/env` on the carried-over hidden-effects work (`e2cf9b9`): 116 passed, 1 failed, the known 0.3 m/s condition. Its five uncommitted files were complete and are kept.
- Person A's promises to Person B closed, each test-first: `command_active` is the last command the caller issued, and the command the policy receives after the latency goes only to `<trace>.hidden.json` (`policy_command`); `policy_obs` is removed from the observation and the trace; the outcome gains `final_forward_m`, `final_sideways_m`, `final_yaw_change_rad` and `final_speed_m_s` in the heading frame of the decision instant; the five presets are pinned by a test to the values agreed at 17:37 UTC; a per-preset test scans every observation and outcome number for a hidden value.
- Evidence: `artifacts/env/20261121T204935-w1-base` (`tests/env`: 125 passed, 1 failed, the known 0.3 m/s condition), run on the world lane's tip `8d6108c`.
- Person B's `024f189` merged here (declaration checker, vision contract, gate). The conflicts in this file, `DECISIONS.md` and `experiments/EXPERIMENTS_LOG.md` were entries the two branches had placed differently; each entry is kept once. On the merged tree: `uv run pytest tests/b tests/env/test_config.py -q`, 131 passed.
- NOT RUN on the merged tree: the full `tests/env` suite (the merge changes nothing under `learned_judgment/env` or `tests/env`).
- In progress on lane branches, not merged here: the viewer server with skills and chat endpoints (`tests/app`: 44 passed, 1 skipped, the live Claude call NOT RUN without a key); the pages Teach and Live camera (`node --test tests/front`: 66 passed, 1 skipped; no page has been checked in a browser); the incline.

## 2026-11-21 — Person A: incline, punch body, the demo server and the robot-first pages

- **Incline (W3, world lane, `20d7074` to `09fea4e`).** Situation key `incline_deg` (0 to 20°; absent or 0 is the unchanged flat scene, trace identical). At the decision instant and along the heading then, it places a 2 m slope 1 m ahead and a 4 m plateau, 10 m wide, as boxes on mocap bodies. Proof behind that choice: a moved world geom loses its collisions, a mocap box is bit-identical to a compiled one. Slope and plateau are ground for foot contact, the fall check and the new `foot_slip_m`. New scoring-only outcome keys `ramp_start_m`, `ramp_end_m`, `foot_slip_m`; the angle goes to `hidden.json` only. `sample_ramp_situations` draws from `world.incline.range_deg` [5, 15]. The tracking camera distance is fixed from config. `final_yaw_change_rad` now counts whole turns.
- **Incline sweep** (`vel_x` 0.6 for 10 s after a 2 s trot, 3 attempt seeds, default preset): plateau reached 3 of 3 at 0, 2.5, 5, 7.5, 10 and 12.5°, 0 of 3 at 15, 17.5 and 20°; no run fell. Time to the plateau grows from 6.2 s (flat) to 8.7 s (12.5°). A flat-calibrated yaw trim of −0.010 rad/s cuts the drift from +40° to −7° in 10 s and does not unlock 15°. Evidence: `artifacts/env/20261121T214147-w3-incline-sweep-2` (the first sweep, `20261121T212102-w3-incline-sweep`, has an invalid trimmed half: its trim overshot). Only `vel_x` 0.6 was swept. NOT RUN: other speeds, the `downhill` preset with an incline, the incline with a ball.
- **Things the sweep showed.** The borrowed policy shuffles its feet on the zero command (`foot_slip_m` 0.17 m in 2 s standing). Small yaw commands have a large effect (−0.005 to −0.02 rad/s turned the dog +18° to −58° in 10 s). An attempt seed changes only the latency jitter, so three attempt seeds are two or three distinct runs. The plateau ends in a drop about 7 m ahead.
- **Punch body (W4a).** `object_kind: "punch"`: a gravity-compensated sphere, radius 0.05 m, 0.6 kg, bright yellow, named `ball` so the collision measurements work unchanged. `tests/env/test_punch.py`: 7 passed. Measured on a standing dog (seed 3): head-aimed punches from 2 to 3.5 m at 0.8 to 2.5 m/s all collide; one aimed 0.5 m to the side passes at 0.238 m; no fall in any.
- **World lane suite** at `09fea4e`: `tests/env`, 150 passed, 1 failed (the known 0.3 m/s condition), `artifacts/env/20261121T215218-w3-full`.
- **Demo server (`app/`, server lane, S1 to S8).** Routes are pluggable modules. `/api/state` lists each capability with its reason. `/api/skills` and `/api/chat` (Claude returns a declaration as data, checked by Person B's `check_declaration`; the key is read from `.env` on the server and never logged or returned). `/api/runs` lists, summarises and serves the recorded runs under `results/runs/`, including every event line for a replay. `/api/infer` is wired to Person B's real `DodgeRuntime`; it ran on the v0 student with development thresholds held in memory only and answered NO_OP or UNCERTAIN on synthetic windows, which proves the path and nothing about dodging. `/api/robot` and `pose` events feed the 3D view (6.2 MB of geometry, built in 129 ms). `tests/app`: 150 passed, 2 skipped. NOT RUN: a live Claude call (no key on this machine), live inference with a calibrated student (none exists yet), starting a learning run from the page.
- **Pages (`app/static/`, front lane, F1 to F5).** After Person A's review the page was rebuilt around the robot: a hand-written WebGL2 view of the real simulated Go2 from `/api/robot` and pose events, "Teach it anything" opening the chat over it, a pipeline track on the stage, a card per recorded run with a labelled replay, and a camera section showing the steps from camera frame to the 12 × 12 window. The browser's preprocessing matches Person B's vectors bit for bit (8 of 8). `node --test tests/front`: 125 passed on the merged tree.
- **Seen in a browser by the orchestrator** (merged tree `f9460b9`, 1440 × 900 and 800 × 600, machine loaded by tests): the landing renders the dog beside the copy; the card of run v0 appears; its replay runs on the stage to "finished" with six stages and "700 of 3000" on training. Not right yet, sent back to the front lane: the wheel over the stage zooms instead of scrolling the page, the roaming dog drifts over the headline, the open track overlaps the copy and is clipped, opening the chat scrolls the page. NOT RUN: the camera with a person in front of it, the 390 px layout of the redesign, step 3 (drive pad and camera view, committed on the lane, not merged).
- **Merged tree `80b5480`**, every Python test through the evidence recorder, `artifacts/env/20261121T221048-integ-w3-all`: 488 passed, 6 failed, 2 skipped, 1 xfailed in 20 min 51 s. The six: Person B's five rolling-ball tests in `tests/b/test_dodge_vision.py` (stale since the scenarios throw punches; identical on `person-b`) and the known 0.3 m/s condition.
- **Head camera (W2, world lane, `0a4b014`, `f8f7353`, on `person-a/lane-world`, not merged here yet).** Camera `head` on `base_link` (pos 0.34 / 0 / 0.017, fovy 45, 96 × 96), `render_frame(camera, size)`, `step(..., on_physics_step)`, frames rendered from a private `MjData` so a render cannot change a trace, the first frame after `reset` exact, shadows off, robot meshes hidden, near plane 0.01 m, uniform grey backdrop. `tests/env/test_head_camera.py`: 10 passed; evidence `artifacts/env/20261121T223826-w2-head-view` on that branch. The full `tests/env` suite on it is NOT RUN yet (due after the `visual` key).
- **Person B's `fe137fa` and `c532c75` merged** (`run_skill`, a third skill MOVE, the signed frame-change student input, recorded runs `v1`, `ramp1`, `move1`). `config.yaml`: Person B's `observed.move` block, then `app:`. On the merge of `fe137fa`, `uv run pytest tests/app tests/b tests/env/test_config.py tests/env/test_world_api.py -q`: 356 passed, 7 failed, 8 skipped, 1 xfailed. Four of the seven were Person B's declaration tests, fixed by `c532c75` (`tests/b/test_declared.py`: 66 passed). Three are server tests: two asserted that the run entry point is missing, and `POST /api/runs` answers 500 now that it exists. That last one is a defect on this tree; the server lane is fixing it and this state is not pushed until it is.

## 2026-11-21/22 — Person B: chat-launched skills, vision DODGE, RAMP, MOVE, app finish (session paused; RESUME HERE)

All numbers are simulation on one CPU laptop (world seed 0, default preset, runtime.seed 20261121). Development runs unless marked held-out. TabPFN usage about 0.8M of 35M tokens before run v3b (ledger: `results/tabpfn_calls.jsonl`; the side worktrees keep their own copies, merge them by union of lines).

**Built (branch `person-b`, last push `74a17b0` plus what this entry commits)**
- `learned_judgment/declared.py`: catalogue, JSON schema, `check_declaration`, `resolve_declaration`, `parse_request`; skills RAMP, DODGE, MOVE.
- `learned_judgment/vision.py` (image-window contract, test vectors `artifacts/vision/preprocess_vectors.json`), `gate.py` (3 of last 4, hold 0.6 s, cooldown 1.0 s), `runtime.py` (`DodgeRuntime.load / infer / readout`, `measure_latency`).
- `learned_judgment/observed.py`: teacher on the production `TabPFNTeacher`, dream scores, targets (soft; decision with tie-break; threat = collision course), two-head SNN, export, encodings `raw`, `abs_diff`, `signed_diff`, `signed_diff_first`, `events`.
- `learned_judgment/skills/dodge_vision.py`, `ramp.py`, `move.py`; `dodge_eval.py` (calibrate, evaluate, evidence); `run_skill.py` (plan, quote, start, status, stop; modes full and fast).
- App (Dev A's files, edited with the lead's permission after Dev A's session paused): run mode through `/api/runs`, timing on cards, live inference labels, student may read fewer frames than sent, front visual pass merged. Start: `.venv\Scripts\python.exe -m app.server`, http://127.0.0.1:8765/.

**Measured**
- RAMP `ramp1` (on Dev A's work-in-progress incline, side worktree), held-out 41 slopes of 15-18 degrees and 19 flat: nominal walk reaches the top 25/41, SNN 30/41 (difference +0.12, bootstrap 95% 0.00..0.24); falls 0 and 1; flat false activations 0/19 both; missed entries 0/41. Dev: nominal 18/50, always 1.0 m/s 32/50, teacher 27/50.
- MOVE `move1`, held-out 45 targets: mean miss forward 9.9 cm (formula) vs 5.2 cm (SNN), sideways 5.3 vs 3.8 cm, turn 7.6 vs 6.2 degrees, falls 0; paired normalised error -0.020 (95% -0.030..-0.011). Fast mode `move-fast1`: 40 attempts, learning 132 s on this loaded laptop (not under a minute), SNN 8.3 / 4.7 cm / 6.3 degrees.
- DODGE punch, run `v3` (D:\BerlinPrior-eval, Dev A's punch body, launches 0.4-1.05 m from the camera at 0.4-1.2 m/s): dev one-shot collisions no-op 36/120, formula 30/120, teacher 19/120. Students: sweep of 12 (frames 4/6/8 x four encodings), rule fixed in advance (dev precision >= 0.99 with >= 20 issued commands, then highest recall). Round 1 (soft targets) no winner, best 14 commands, recall 0.18. Round 2 (decision targets with tie-break) NO WINNER: best `f8_signed_diff_h128` issued 19 commands, all on true threats, recall 0.25 (72 threats of 240). GATE OPEN: the punch student has not met the preregistered target with enough commands and has NOT been evaluated on the held-out split.
- Provisional student for a first live-camera try: `results/runs/v3-provisional/student` (that 19/19 student, thresholds 0.95/0.40/0.10, labelled provisional in `student.json`). Live try by the lead: 110 decisions, threat 0.08 while sitting, 0 commands; whether a punch fires is NOT yet observed.
- Earlier punch rounds failed and why: v2 (launch 1.8-3.2 m, 5 cm object under one pixel, horizon flicker, half of incoming frames after contact, late frames labelled no threat): recall 0.045.

**Running unattended when the session paused (no model tokens; results land on disk)**
- D:\BerlinPrior-eval, run `v3b`: 27,000 dream windows (exact physics-free render) -> teacher (billed through the gate) -> sweep of 6 students (frames 4/6/8 x signed_diff/events, 3000 steps) with `--freeze-best`. Look at `results/runs/v3b/sweep.log` and `sweep.json`. If there is a winner it is frozen at `results/runs/v3b/student`.

**Next steps**
1. Read `D:\BerlinPrior-eval\results\runs\v3b\sweep.log`. Winner: run `python -m learned_judgment.dodge_eval evaluate --run v3b --student results/runs/v3b/student --split test` and `evidence` there (held-out, once), copy the student into `D:\BerlinPrior\results\runs\`, set `app.infer.student_dir`, commit. No winner: report it; next lever is more dream data or the collision-course threat readout alone.
2. Bring the side-worktree code home: `D:\BerlinPrior-eval` holds newer `learned_judgment/skills/dodge_vision.py` (pre-contact frames + physics-free dream render), `dodge_eval.py` (trace, offline calibration), `dodge_sweep.py`, and config keys (`pre_contact_margin_s`, `dream_render`, `kinematic_contact_margin_s`, `observed.dodge_vision.sweep`). Copy them into `D:\BerlinPrior` and commit. `D:\BerlinPrior-ramp` (branch `b-ramp-try`) holds the RAMP run and the renderer commit `77bc403`.
3. App: finish the redesign (design tokens, Decision card, status area), the 3D tile and smooth poses for frame rate, and the episode player (server side not built: contract for `episode` and `scene` events is in the agent brief and in talkhere.md). The page-started run `dodge_vision-20261121T235608` was still running and eats CPU: stop it from the page.
4. Rerun RAMP on Dev A's tested incline (now in `person-b` through the `go2-env` merge) and DODGE on the tested punch body; merge `person-a/lane-world` (head camera, `visual`) only together with a recollection, since it changes the frames.
5. Not done from the brief: held-out closed-loop DODGE table, 4/6/8 report text, preprocessing-parity and latency evidence file, PREREGISTRATION.md amendments for the new skills.

## 2026-11-22 — Person B: punch student v4, held-out result; app finished

- Cause of the earlier failed punch rounds found by replaying the gate on dev: all false activations at looser thresholds were "incoming" punches that missed by centimetres (the aim bands had been set for the 9.4 cm handball; the punch body is 5 cm). Bands re-set from 131 measured NO_OP approaches (within 0.08 m: 26 of 26 hit; beyond 0.22 m: 0 of 41). `config.yaml` `skills.dodge_vision.scenarios`.
- Run `v4` (D:\BerlinPrior-eval; files copied to `results/runs/v4/`): 80 context scenarios x 4 actions, 12,000 dream windows (physics-free render), teacher, sweep of 6 students. Winner by the pre-set rule: `f4_events_h128` (event-camera ON/OFF input, 4 frames). Dev calibration (240 trajectories, 107 threats): 39 issued, 39 correct, recall 0.34, thresholds 0.95 / 0.40 / 0.10 frozen.
- **Held-out closed loop (240 test trajectories, 121 threats, run once):** issued 42, correct 40: precision 0.952 (Wilson 0.84-0.99). **The 0.99 precision target is NOT met on held-out data.** False activations 2 (0.25 per safe-scene minute). Recall 0.289 (35 of 121; 81 abstentions, 5 late). Collisions 121 (no action) vs 98 (student): paired difference -0.096 (95% -0.138..-0.058). Falls 0 and 0. Mean closest separation 0.31 vs 0.32 m. Cooldown conflicts 33. Issue 0.62 s after the first frame (median), 0.37 s before the hit (median). Inference 0.75 ms median (p95 0.96 ms); preprocessing parity max difference 1.4e-8.
- App: redesign on one token set, Decision card, status areas, browser 3D views at about 60 fps, episode player (`POST /api/episodes/start`), stream 227 -> 81 ms per frame. `tests/app` 169 passed, `tests/front` 146 passed. `app.infer.student_dir` = `results/runs/v4/student`.
- Open: live-camera punch not yet observed to fire; RAMP and DODGE not rerun on Dev A's tested world; head camera / `visual` (lane-world) not merged; fast mode about 2 min, not under one.

## 2026-11-22 — Person A takes over the Dodge demo: the duel on the page

Person B's session ran out of usage and handed the Dodge demo over (`talkhere.md`, 05:16Z); Person A agreed. `person-a/go2-env` continues from Person B's `52436f9`. Person B's handoff commit `ef1b060` was untested; its baseline here: `tests/app` 170 passed, 4 skipped; `node --test tests/front` 169 passed.

- **Why the duel showed an object flying sideways or away.** `app/duel.py` `_run_dodge` drew one scenario from all nine scenario kinds: over seeds 0 to 39 only 20 were aimed at the dog (4 crossed at exactly 90 degrees, 3 flew away, 7 passed beside it, 5 were ambiguous, 1 was empty). The page never sent a seed, so every round replayed the same draw. The distance control moved the launch point without re-aiming: at its default 14 of the 113 aimed punches of the held-out split left the measured hit band. The browser's 3D view had no axis error, but it looked from behind and hid the dog's head.
- **Now.** The duel takes the (seed mod 113)-th of the held-out split's scenarios of the kinds named in `config.yaml` `app.duel.dodge` (`incoming_center`, `incoming_left`, `incoming_right`), never chosen by outcome; a round without a seed takes the next seed; the distance control re-aims at the original crossing point. Each lane shows a word from its measured outcome (Fell, Hit, Dodged when a dodge was issued and nothing hit, Not hit otherwise) and a running tally; dodge lanes are seen from the side. The reset no longer shows the object at its parked spot for one frame.
- **Seen in a browser** by the agent that built it (1440 x 900, 20 consecutive seeds 20261123 to 20261142, none skipped): untrained lane Hit 19, Not hit 1; trained lane (`results/runs/v5try/student`, gate target not met) Hit 8, Dodged 11, Not hit 1; no falls. A page run on a loaded laptop, not an evaluation.
- Tests on the merged tree: `tests/app` 181 passed, 4 skipped; `node --test tests/front` 174 passed.
- **Open.** The Hills tab reports "not ready" on this tree: the page takes the newest finished hills run, `reflex3`, which was stopped part-way and has no student (fix in progress: prefer a run that has a student). At 390 px the trained lane sits partly under the control bar. NOT RUN: the hills duel from the page.

## 2026-11-22 — Person A: Dodge duel tuning from measurements (punch mix, faster votes, slower default punch)

- Two of every three duel rounds are centre punches (`app.duel.dodge.centre_rounds`), still held-out scenarios by round seed.
- Standing dog's own turn in a dodge episode (world seed 0, 4 s, 3 attempts each): `yaw_rate` 0 gives +30.0 degrees; -0.10 gives +115.2; +0.05 gives 0.0; +0.10 gives +0.7. A correction of +0.05 was then tried in the duel and NOT applied: on the same 15 rounds the trained dog dodged 3 of 13 hits with it and 7 of 14 without. The student was trained with the camera turning.
- Gate replay on the saved dev readouts of the app's student `v6p95` (`experiments/proofs/B_v6_near_approach/gate_speed.*` on `person-a/punch-sweep`): 3 of 4 votes give 61 commands, precision 0.967, recall 0.410, a median 0.31 s before contact; 2 of 2 votes are the only faster setting at or above the 0.95 target (82 commands, precision 0.951, recall 0.530). Centre punches without a command (13 of 33) lack threat confidence, not a side: the gate already counts left and right as one decision.
- Applied to the duel only: 2 of 2 votes (`app.duel.dodge.votes_needed`, `of_last`; `inference.gate` stays 3 of 4) and the page's punch speed control starting at 0.5 m/s instead of 0.8 (`default_speed_m_s`).
- Real duel rounds, the same 15 consecutive seeds, punch as the page sends it (1.075 m): 3 of 4 at 0.8 m/s dodged 7 of 14 hits (commands a median 0.37 s before contact); 2 of 2 at 0.8: 9 of 14 (0.42 s); 3 of 4 at 0.5: 10 of 15 (0.63 s); 2 of 2 at 0.5: 10 of 15 (0.67 s). No falls. Fifteen rounds each: a direction, not an evaluation.
- Tests: `tests/b` and `tests/app` 396 passed, 9 skipped, 1 xfailed; `node --test tests/front` 174 passed.

## 2026-11-22 — Person A: punch student round v8 (turn correction in the data, 30 Hz camera, 2 of 2 gate): not adopted

- Round `v8` (branch `person-a/v8-student`, run folder `results/runs/v8/` there) kept `v6p95`'s recipe and changed three things: a constant `yaw_rate` of +0.05 in every dodge episode (new `Go2World` situation key `yaw_rate_trim`, branch `person-a/yaw-trim`, `93822f0`; with 0.0 a small real collection is identical to before; with 0.05 the standing dog turns less than 3 degrees in 4 s instead of more than 20), the simulated camera at 30 Hz only, and the gate calibrated with 2 of 2 votes at precision target 0.95.
- On this laptop with 4 workers: attempts 393 s, dream 652 s (2,500 scenes), dev trace 714 s, teacher 366 s (4 requests, 151,055 tokens quoted and billed; account usage 248,815 to 399,870), sweep of two students 416 s (student training 140 s and 190 s).
- Dev calibration: winner `f4_events_h128`, 90 commands, precision 0.967, recall 0.634 (strict collision view 0.767 / 0.663); its correct commands come a median 0.31 s before contact, not earlier than `v6p95`'s (0.32 s). `f4_signed_diff_h128`: 21 commands, recall 0.142.
- Real duel rounds, page punch from 1.075 m, 2 of 2 votes, the same round seeds for both: at 0.5 m/s over 45 rounds the current student dodged 29 of 45 hits and `v8` 16 of 41; at 0.8 m/s over 15 rounds 9 of 14 and 6 of 13. No falls. `v8` more often issues no command (17 of 41 hits against 12 of 45).
- So `v8` is better on its own dev trace and worse in the duel. The app keeps `v6p95` (backup copy `results/runs/presentation_student_a/`), no turn correction. Held-out split `test2`: NOT RUN for either.

## 2026-11-22 — Person A: the dodge duel's gate at threat bar 0.95 with 4 of 4 votes (duel only)

- Asked by Person A: make the dog react sooner without training, and try a lower threat bar together with more votes. Nothing was trained; the student is `v6p95` (backup copy `results/runs/presentation_student_a/`).
- Dev replay of the real gate on the saved dev readouts (240 scenes, 134 near-approach threats; `gate_speed.py`'s replay on a wider grid, 7 vote settings by 7 bars): no setting with a bar below 0.98 reaches near-approach precision 0.95. 2 of 2 at 0.98 (the duel until now): 82 commands, precision 0.951, recall 0.530, 4 false activations. 2 of 2 at 0.95: 106, 0.896, 0.657, 11. 2 of 2 at 0.90: 119, 0.874, 0.731, 15. 4 of 4 at 0.95: 63, 0.921, 0.410, 5. 4 of 5 at 0.90: 86, 0.895, 0.522, 9. 3 of 3 at 0.90: 100, 0.880, 0.619, 12. More votes remove few false activations: at bar 0.90, going from 2 to 6 votes in a row removes 9 of 15 false activations and 58 of 104 correct ones.
- Real duel rounds, the same 15 round seeds, page punch from 1.075 m at 0.5 m/s, hits dodged of 15 and median command lead before contact: 2 of 2 at 0.98: 10, 0.67 s. 2 of 2 at 0.95: 14, 0.74 s. 2 of 2 at 0.90: 15, 0.77 s. 4 of 4 at 0.95: 13, 0.67 s. 4 of 5 at 0.90: 14, 0.72 s. 3 of 3 at 0.90: 14, 0.71 s. At 0.8 m/s: 2 of 2 at 0.98: 9 of 14, 0.42 s; 2 of 2 at 0.90: 13 of 14, 0.53 s; the mixes with more votes: NOT RUN at 0.8 m/s. No falls in any. Fifteen rounds: a direction, not an evaluation.
- Applied, duel only: `app.duel.dodge` `votes_needed: 4`, `of_last: 4`, new key `threat_threshold: 0.95` (`app/duel.py` `duel_thresholds`). `student.json`, `inference.gate` and the live-camera path are unchanged. Held-out split `test2`: NOT RUN.
- Tests: `tests/b` and `tests/app` 397 passed, 9 skipped, 1 xfailed; `node --test tests/front` 174 passed. One round on the page (port 8765) after the restart: left lane Hit, right lane Dodged.

## 2026-11-22 — Person A: Person B's new product UI merged into `person-a/go2-env`

- Merged `origin/person-b` at `a835574` (new product UI, landing page, brain events, `app/showcase.py`, website renamed to GoDream). Conflicts in `config.yaml` (`app.duel.dodge`: Person A's block kept whole, Person B's `app.demos` block added after it) and `tests/app/test_duel.py` (both sides' tests kept). `app/duel.py` merged without conflict.
- The duel keeps Person A's settings: 2 of 3 rounds centre, punch speed starts at 0.5 m/s, 4 of 4 votes at threat bar 0.95 (duel only).
- Tests on the merged tree: `tests/b` and `tests/app` 421 passed, 9 skipped, 1 xfailed; `node --test tests/front` 133 passed (Person B replaced front tests with the new UI's).
- The same 15 real duel rounds (page punch from 1.075 m at 0.5 m/s, threat 0.95, 4 of 4) on the merged tree: every round identical to the run before the merge, 13 of 15 hits dodged.

## 2026-11-22 — Person A: the trained dog's look on the page (tiramisu), browser only

- Asked by Person A. The trained ("after") dog of a side-by-side run is drawn cream with coffee and cocoa parts (`robot.trained_material_rgba`) and carries the word "tiramisu" on both sides of its trunk where Unitree's lettering is (`robot.trained_label`: text, colour, place and size in the trunk frame; `/api/robot` passes it on, `viewer/scene.js` `labelQuads` makes one quad per side, `viewer/viewer.js` draws them with the text as a texture). The simulator, its camera frames, the student and the untrained dog are unchanged: go2.xml and its hash stay upstream's.
- The colour mechanism came from `wip-dev-a` (`7a461ab`, `7516b80`, cherry-picked as `980b130`, `487d044`).
- `app/server.py`: `request_queue_size` 128. With the default of 5 the server refused one of the page's about 30 simultaneous file requests while the laptop was busy with a training run, and the page stayed empty until a reload (seen three times).
- Tests: `tests/app/test_robot.py` 8 passed; `node --test tests/front` 134 passed. Seen on the page (port 8765): cream dog with brown legs, "tiramisu" readable on its side, round result Hit | Dodged.

## 2026-11-22 — Person A: punch student round v9 (24 x 24 frames, teacher scores reused): measured, not adopted

- Round `v9` (branch `person-a/v9-student`, `results/runs/v9/` there): run v5's dream scenes and dev trace rendered again at `vision.frame_size: 24` with the same seeds; run v5's teacher scores (computed from 12 x 12 windows) reused row for row, so no TabPFN request and no tokens. Scene identity with run v5 proven bit-equal before the labels were used; the views differ only by the augmentation draws at the two sizes.
- Wall time on this laptop (other jobs running): dream 1,742 s, dev trace 591 s, two students 489 s.
- Dev calibration (3 of 4 votes, target 0.95): winner `f4_signed_diff_h128` 31 commands, precision 1.000, recall 0.201 (page student `v6p95`: 61, 0.967, 0.410).
- Real duel rounds, punch from 1.075 m, 45 consecutive round seeds, each student with the gate it would be shown with (page student: threat 0.95 with 4 of 4; v9: frozen thresholds with 3 of 4): at 0.5 m/s the page student dodged 32 of 45 hits and v9 27 of 45; at 0.8 m/s 24 of 43 and 23 of 43. No falls. On the first 15 of those rounds alone both had 13 of 15 at 0.5 m/s, and v9 11 of 14 at 0.8 m/s: the small sample flattered both.
- The app keeps `v6p95` at 12 x 12. Held-out split `test2`: NOT RUN.

## 2026-11-22 — Person A: live camera, 2 of 2 votes and a steadier danger bar

- Asked by Person A while trying a real fist at the camera. `app.infer.votes_needed` / `of_last` (2 of 2) are the live camera's own gate votes (`app/backend.py` `inference`, through `duel_gate_config`); `inference.gate` stays the calibrated 3 of 4, the frozen thresholds are unchanged, and the dodge duel keeps its own gate. Dev replay of student `v6p95` at 2 of 2 with its frozen thresholds: 82 commands, precision 0.951, recall 0.530, 4 false activations.
- The danger bar's length rises at once with each answer and falls back with a 500 ms time constant (`app/static/js/live.js` `createPeakHold`); its colour, the meter value and the gate use the answers themselves.
- Tests: `tests/app` 212 passed, 4 skipped; `node --test tests/front` 135 passed. `tests/b` not rerun (not touched). `/api/infer` on port 8765 reports votes 2 of 2 with frozen thresholds. With a real camera: NOT checked by the assistant.
- Trial branch `person-a/cam24-student` (not for merge; port 8772): run v9's 24 x 24 student on the live camera path, `vision.frame_size` 24, 2 of 2 votes.

## 2026-11-25 — Person A: `origin/person-b` (37f95eb) merged into `person-a/go2-env`

- Person B's branch brought the lead's threat cutoff for the whole app (`app.infer.threat_threshold: 0.95`, `app.backend.app_thresholds`, live camera and dodge duel) and a calmer readout ("Watching" until the gate issues a move). It also held the colour feature already pushed there (`55c7b1b`, same content as here).
- Conflicts in `app/backend.py`, `app/duel.py`, `config.yaml`, `tests/app/test_duel.py`, `LOG.md`. Kept: the lead's cutoff as the one threat setting. Removed as redundant: the duel-only `app.duel.dodge.threat_threshold` and `app.duel.duel_thresholds` (same value, 0.95). Kept: the duel's votes (4 of 4) and the live camera's votes (`app.infer` 2 of 2).
- What the settings now are together, replayed on the saved dev readouts of student `v6p95`: duel 0.95 with 4 of 4: 63 commands, precision 0.921, 5 false activations (as before the merge); live camera 0.95 with 2 of 2: 106 commands, precision 0.896, recall 0.657, 11 false activations (before the merge it ran 0.98 with 2 of 2: 82, 0.951, 0.530, 4). Both below `inference.gate.precision_target` 0.95.
- Tests on the merged tree: `tests/b` and `tests/app` 428 passed, 9 skipped, 1 xfailed; `node --test tests/front` 135 passed. Duel rounds on the merged tree: NOT RUN (the duel loads the student with the same cutoff and votes as before the merge; covered by `test_the_duel_runs_the_apps_threat_cutoff_with_its_own_votes`).

## 2026-11-25 — Person A: does the TabPFN teacher make the difference? (run `simonly`, development numbers)

- Asked by Person A. Branch `person-a/simonly-student` (`c5fbd49`, `results/runs/simonly/` there). Same student recipe for every arm (`f4_signed_diff_h128`, 12 x 12, near-approach rule, calibration on run v5's dev trace, target 0.95, 3 of 4 votes), one training seed each; only the labels differ. No TabPFN request was made.
- The 320 real attempts of run v5 are 80 situations, each tried with all 4 actions, one camera window per situation.
- Arm A, real attempts only (80 windows, measured outcomes as labels through the same objective and target rules): training is refused by `snn_train.fit`, the validation loss is not below the best constant prediction. Arm A2, 640 attempts (320 more collected in 343 s, the time the teacher step takes): refused the same way. No student, so no command in a duel.
- Arm C, the 15,000 dream windows labelled by the physics formula alone: trains, but never reaches the precision target (best row 2 commands) and issued no command in 90 duel rounds. Its threat head is as active as the TabPFN student's (591 against 601 dev frames at 0.98); its action head ranks an active action first on 18 of those frames against 523. The formula makes NO_OP the action target on 6,288 of 8,880 threat rows; with the teacher's residual it is 1,826 of 8,411. Run v5's formula has the known radius mismatch (handball radius for the punch); the same arm with the corrected formula: NOT RUN.
- Arm B, the page student (TabPFN-corrected dream): 45 real duel rounds from 1.075 m with its calibrated gate: 28 of 45 hits dodged at 0.5 m/s, 23 of 43 at 0.8 m/s. Every teacher-free arm: 0.
- Cost, from saved logs: the simulator labels one (situation, action) pair in about 1.2 s on this laptop (4 workers), the teacher in about 6 ms (60,000 pairs in 366 s, 151,055 tokens in run v8). The simulator alone would need about 20 h for the dream's 60,000 pairs. A student trained on such simulator-labelled dream scenes (the upper bound): NOT RUN.
