# Research-Level Evidence for the Punch Dodge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn "the TabPFN-taught student dodges and the others do not" from one run on a looked-at split into a result with five training seeds, an untouched test split, confidence intervals, fair baselines and a measured teacher.

**Architecture:** Nothing new is built into the product. A protocol is frozen first (preregistration amendment), then scripts under `experiments/proofs/A_evidence/` train every arm on five seeds, evaluate each frozen student exactly once on split `test2` with the project's own `dodge_eval evaluate`, and pool the saved per-scenario records into one table. Tier 2 adds what the teacher itself is worth (cross-validated on the real attempts, checked against the real simulator on dream scenes).

**Tech Stack:** Python 3.13, the repo's `learned_judgment` package (`dodge_sweep`, `dodge_eval`, `observed`, `eval/baselines.py`), MuJoCo Go2 simulator, hosted TabPFN (Tier 2 only), pytest, Git Bash on Windows.

**Spec:** `PREREGISTRATION.md` (H1 to H7, DODGE primary loss), `03_METRICS.md` (required methods B0 to B6, T1, S1; seeds; paired bootstrap), `MISSION.md` sections "Evaluation" and "Evidence rules". The critic points this plan answers are listed below; they are the acceptance list.

| # | Critic point (state on 2026-11-28) | Answered by |
|---|---|---|
| K1 | One training run per student, no intervals | Tasks 2, 4, 6 |
| K2 | Split `test2` never run; split `test` was looked at through the page duel | Tasks 1, 5, 6 |
| K3 | The page gate (cutoff 0.95, 4 of 4) was chosen after looking at duel rounds | Task 1 (gate rule), Task 6 (labelled row) |
| K4 | The formula-only arm used the stored formula with the handball radius | Task 3 |
| K5 | Nobody measured how close the teacher is to the truth | Tasks 8, 9 |
| K6 | Development scenes and the page punch disagree (seen with runs v8 and v9) | Task 10 |
| K7 | Numbers shown on the page were not traced to their files and splits (hills: 28 of 30) | Task 7 |
| K8 | No real camera, no real robot | Task 6 (limitations text). Not fixable: the real clips were deleted and camera frames are never stored |
| K9 | "Simulations only" used a recipe made for 15,000 rows | Follow-up plan F5 |

## Global Constraints

- Simulation only. Every table says so and says on which computer it ran.
- Primary loss per episode, verbatim from `PREREGISTRATION.md`: "1 if the ball touched the dog or the dog fell, otherwise 0". Lower is better.
- "Use at least 3 seeds per configuration, 5 when budget permits" (`03_METRICS.md`; `config.yaml` `evaluation.minimum_seeds: 3`, `preferred_seeds: 5`). This plan uses 5: `20261121 20261122 20261123 20261124 20261125`.
- "report paired bootstrap 95% confidence intervals" (`03_METRICS.md`): resample scenarios, with `evaluation.bootstrap_resamples` and `evaluation.bootstrap_confidence_level` from `config.yaml`, through `learned_judgment.dodge_eval.paired_bootstrap`.
- Split `test2` of `dodge_vision` (seed code 5, 240 scenarios) is read once per frozen student, after Task 1's commit, and every read is appended to `evaluation.test_access_log` (`results/test_access_log.jsonl`). Nothing is chosen, tuned or rerun because of a `test2` number. A run that crashed (GLFW/WGL error) is repeated unchanged.
- Split `test` is not held out any more (the page duel shows its punches). Duel rounds are a secondary, labelled view.
- Thresholds come from the dev calibration only (`dodge_eval calibrate`, precision target 0.95, 3 of 4 votes).
- TabPFN (Tier 2 only): the free quote first, then Person A's go-ahead with a token cap, then the request. The key reaches a process only through `C:/Users/Strac/AppData/Local/Temp/claude/0c67f34c20b7ff74/6474607a-0557-40cb-9663-9df1e84a87ba/scratchpad/size2b/with_key.py`. Never read `.env`.
- Unexecuted checks are written "NOT RUN", never "PASS". No result number is typed by hand: tables are generated from saved files.
- Tunables live in `config.yaml`; work is recorded in `LOG.md`, decisions in `DECISIONS.md`.
- `learned_judgment/observed.py` and `dodge_eval.py` are Person B's code. Changes stay on branch `person-a/evidence` and are offered to Person B; they are not pushed to `person-b`.
- Never `git stash`, force-push or rewrite history; no push unless Person A asks. Never end a process you did not start. Long steps run in the background with at most 4 workers.
- Workspace: worktree `C:/Users/Strac/projects/hackaton/GoDream/.claude/worktrees/v9`, new branch `person-a/evidence` from `person-a/simonly-student` (`c5fbd49`). Python: `PYTHONPATH=. C:/Users/Strac/projects/hackaton/GoDream/.venv/Scripts/python.exe` (called `$PY` below). `config.yaml` has CRLF line endings: edit it with an editor tool, not `sed`.

## Review Focus

1. A student whose training is refused or whose calibration freezes no thresholds (expected for arms A, A2, C1) must stay in the comparison as "issues no command", scored with the NO_OP lane of the same scenarios. Dropping it would make the method look better. Pinned in Task 6, `test_a_seed_without_a_student_scores_as_no_op`.
2. The training seed must not move any data split. `runtime.seed` stays `20261121` everywhere. Pinned in Task 2, `test_train_seed_is_its_own_key_and_defaults_to_the_runtime_seed`.
3. A second read of `test2` for the same network, or a read before the protocol commit, must be refused, not logged twice. Pinned in Task 5, `test_a_second_read_of_the_same_network_is_refused` and `test_no_read_before_the_protocol_commit`.
4. The pooled interval must resample scenarios with all seeds of a scenario kept together. Resampling episodes would give intervals that are too narrow. Pinned in Task 6, `test_the_interval_resamples_scenarios_not_episodes`.
5. A billed teacher request must not start from a default run of a script. Pinned in Task 8, `test_without_confirm_billing_only_the_quote_is_printed`.

## File Structure

All new files are in the training tree (worktree `v9`), except Task 7's.

- `PREREGISTRATION.md`: one dated amendment (Task 1).
- `learned_judgment/observed.py`, `config.yaml`, `tests/b/test_observed_train_seed.py`: the training-seed key (Task 2).
- `experiments/proofs/A_evidence/arms.sh`: builds labels and trains and calibrates every arm and seed (Tasks 3, 4).
- `experiments/proofs/A_evidence/sealed.py` + `tests/b/test_evidence_sealed.py`: the one-read rule for `test2` (Task 5).
- `experiments/proofs/A_evidence/analyse.py` + `tests/b/test_evidence_analyse.py`: pooling, intervals, tables (Task 6).
- `experiments/proofs/A_evidence/teacher_cv.py` + `tests/b/test_evidence_teacher_cv.py`: teacher against baselines on real attempts (Task 8).
- `experiments/proofs/A_evidence/dream_truth.py`: real simulator outcomes for sampled dream scenes (Task 9).
- `experiments/proofs/A_evidence/band_grid.sh`: duel rounds over distance and speed (Task 10).
- `results/runs/evidence/`: `config.yaml`, `cfg/seed_<seed>.yaml`, one folder per `<ARM>_s<seed>`, `final_dodge_vision.json`.
- `results/final_table.md`, `RESULTS.md`: generated sections for `dodge_vision`.
- Main checkout only: `docs/evidence/page_numbers.md` (Task 7).

---

# Tier 1: have to. No tokens. About 1 working day, most of it unattended compute.

### Task 1: Freeze the protocol

**Files:**
- Modify: `PREREGISTRATION.md` (append one section)
- Modify: `DECISIONS.md` (one entry)

**Interfaces:**
- Produces: the commit hash of this task, called `PROTOCOL_COMMIT`; Task 5 refuses to read `test2` unless it is an ancestor of `HEAD`.

- [ ] **Step 1: Create the branch**

Run: `git -C C:/Users/Strac/projects/hackaton/GoDream/.claude/worktrees/v9 switch -c person-a/evidence person-a/simonly-student`
Expected: `Switched to a new branch 'person-a/evidence'`

- [ ] **Step 2: Append the amendment to `PREREGISTRATION.md`**

Heading: `## Amendment 2026-11-28 — DODGE by eye (dodge_vision): confirmatory evaluation on split test2`. It must state, in this order:

1. What was already seen: split `test` (page duel rounds, 45 seeds from 20261121); the page gate (cutoff 0.95, 4 of 4 votes) was chosen after 15 of those rounds; run `simonly` (one seed) showed 28 of 45 against 0. These are exploratory.
2. Arms, all with recipe `f4_signed_diff_h128`, 12 x 12, near-approach threat rule 0.08 m: `B` TabPFN dream (run v5's dream and teacher scores); `C1` formula dream with the stored formula; `C2` formula dream with the corrected punch radius; `A` the 80 real situations of run v5; `A2` 160 real situations (run v5 plus `results/runs/simonly/A2_equal_time/context`).
3. Seeds: training seeds `20261121` to `20261125`; data seed `runtime.seed` fixed at `20261121`.
4. Gate rule: thresholds frozen by `dodge_eval calibrate` on run v5's dev trace, precision target 0.95, 3 of 4 votes. An arm and seed without frozen thresholds issues no command.
5. Primary endpoint: failure rate (prereg primary loss) on the 240 scenarios of split `test2`, each scenario's value averaged over the five seeds.
6. Confirmatory claims: E1 `B` lower than NO_OP; E2 `B` lower than `C2`; E3 `B` lower than `A2`. Each is supported when the paired bootstrap 95% interval of the per-scenario difference lies below 0, not supported when it lies above or includes 0 with a point estimate at or above 0, otherwise inconclusive.
7. Secondary, reported without a verdict: `B` against `C1` and `A`; false activation rate on non-threat scenarios; falls; median lead before contact; share of NO_OP collisions avoided; spread over seeds (minimum, median, maximum); the page gate for `B` as a row labelled "chosen on looked-at rounds".
8. One read of `test2` per frozen network, logged; no rerun for a result.

- [ ] **Step 3: Add the `DECISIONS.md` entry** (title `2026-11-28 — The punch dodge gets a confirmatory evaluation on test2`; two sentences: why now, and that duel rounds become secondary).

- [ ] **Step 4: Commit and note the hash**

```bash
git add PREREGISTRATION.md DECISIONS.md
git commit -m "PREREGISTRATION: confirmatory evaluation of the punch dodge on split test2 (protocol frozen before any test2 read)"
git rev-parse HEAD   # this is PROTOCOL_COMMIT
```

### Task 2: A training seed that does not move the data

**Files:**
- Modify: `learned_judgment/observed.py:1617` (`seed = int(require(config, "runtime.seed"))` in the train command)
- Modify: `config.yaml` (block `observed:`; new key `train_seed: null` with a one-line comment)
- Test: `tests/b/test_observed_train_seed.py`

**Interfaces:**
- Produces: `learned_judgment.observed.train_seed(config: Mapping[str, Any]) -> int`: `observed.train_seed` when it is an int >= 0, else `runtime.seed`; `ConfigError` for a bool, float, string or negative value. Task 4 sets the key in per-seed config files.

- [ ] **Step 1: Write the failing test**

```python
import pytest
from learned_judgment import observed
from learned_judgment.config import ConfigError


def test_train_seed_is_its_own_key_and_defaults_to_the_runtime_seed():
    config = {"runtime": {"seed": 7}, "observed": {"train_seed": None}}
    assert observed.train_seed(config) == 7
    config["observed"]["train_seed"] = 11
    assert observed.train_seed(config) == 11 and config["runtime"]["seed"] == 7
    for bad in (True, 1.5, "3", -1):
        config["observed"]["train_seed"] = bad
        with pytest.raises(ConfigError):
            observed.train_seed(config)
```

- [ ] **Step 2: Run it and see it fail**

Run: `$PY -m pytest tests/b/test_observed_train_seed.py -q`
Expected: FAIL, `AttributeError: module 'learned_judgment.observed' has no attribute 'train_seed'`

- [ ] **Step 3: Implement `train_seed` in `learned_judgment/observed.py` and call it on line 1617 instead of reading `runtime.seed`.** Add `train_seed: null` under `observed:` in `config.yaml`.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/b/test_observed_train_seed.py tests/b -q`
Expected: the new test passes; the rest of `tests/b` passes as before (the key is null by default).

- [ ] **Step 5: Commit**

```bash
git add learned_judgment/observed.py config.yaml tests/b/test_observed_train_seed.py
git commit -m "observed train: observed.train_seed, a training seed of its own (default runtime.seed)"
```

### Task 3: Labels for every arm, with the corrected formula for C2

**Files:**
- Create: `experiments/proofs/A_evidence/arms.sh` (function `labels`)
- Create: `results/runs/evidence/config.yaml` (copy of `results/runs/simonly/config.yaml` with `observed.runs_dir: results/runs/evidence`)

**Interfaces:**
- Consumes: `experiments/proofs/A_simonly/build_labels.py` (`rows OUT CONFIG ROWS_DIR...` and `formula OUT CONFIG DREAM_DIR`), `experiments/proofs/B_v6_near_approach/recompute_physics.py dream SRC_DIR DST_DIR`.
- Produces: `results/runs/evidence/labels/<ARM>/scores.npz` for `C1`, `C2`, `A`, `A2`, and `results/runs/evidence/labels/C2/dream/` (run v5's dream with recomputed physics). Arm `B` uses `results/runs/v5/scores.npz` directly.

- [ ] **Step 1: Write `labels` in `arms.sh`**: C1 = `build_labels.py formula` on `results/runs/v5/dream`; C2 = `recompute_physics.py dream results/runs/v5/dream results/runs/evidence/labels/C2/dream`, then `build_labels.py formula` on that copy; A = `build_labels.py rows` on `results/runs/v5/context`; A2 = `build_labels.py rows` on `results/runs/v5/context` and `results/runs/simonly/A2_equal_time/context`.

- [ ] **Step 2: Run it**

Run: `bash experiments/proofs/A_evidence/arms.sh labels`
Expected: four `scores.npz` files; the script prints for C1 and C2 the number of threat rows whose action target is NO_OP. C1 must print `6288 of 8880` (the number run `simonly` found); C2's number is the first new fact of this plan.

- [ ] **Step 3: Check that C2 really differs**

Run: `$PY -c "import numpy as np; a=np.load('results/runs/v5/dream/dream.npz')['physics']; b=np.load('results/runs/evidence/labels/C2/dream/dream.npz')['physics']; print(a.shape==b.shape, float(np.abs(a-b).max()))"`
Expected: `True` and a maximum difference above 0.01 (the radius changes 0.0939 m to 0.05 m). `0.0` means the stored physics already used the punch radius: then C1 and C2 are one arm, say so in `LOG.md` and drop C2.

- [ ] **Step 4: Commit** (`arms.sh`, `results/runs/evidence/config.yaml`, the small label json files; `.npz` files follow the tree's `.gitignore`).

### Task 4: Train and calibrate every arm on five seeds

**Files:**
- Modify: `experiments/proofs/A_evidence/arms.sh` (function `train`)
- Create: `results/runs/evidence/cfg/seed_<seed>.yaml` for the five seeds (the evidence config with `observed.train_seed: <seed>`)

**Interfaces:**
- Consumes: Task 2's key, Task 3's labels. The sweep call is the one in `experiments/proofs/A_simonly/run_arms.sh`: `$PY -m learned_judgment.dodge_sweep _exec --config <cfg> learned_judgment.dodge_sweep --run <RUN> --dream <dream dir> --scores <scores.npz> --trace results/runs/v5/trace_dev.npz --jobs 1 --freeze-best --variants-json '{"frames":[4],"encodings":["signed_diff"],"hidden_sizes":[[128]]}'`.
- Produces: `results/runs/evidence/<ARM>_s<seed>/` for 5 arms x 5 seeds = 25 runs. Each holds either `student/student.json` (with `thresholds` when the rule froze them) or the sweep's failure record; `arms.sh train` writes one line per run to `results/runs/evidence/arms.tsv`: `run, arm, seed, state (student | no_thresholds | refused), network_sha256, commands, precision, recall, false_activations, wall_s`.

- [ ] **Step 1: Write `train` in `arms.sh`**, four runs at a time, each with its seed's config file.

- [ ] **Step 2: Run it in the background**

Run: `bash experiments/proofs/A_evidence/arms.sh train`
Expected: about 40 minutes (25 runs of about 6 minutes, 4 at a time); `arms.tsv` has 25 lines.

- [ ] **Step 3: Check reproduction of the page student**

Run: `grep -P "^B_s20261121\t" results/runs/evidence/arms.tsv`
Expected: `network_sha256` starts with `821cc5fb` and the dev row is 61 commands, precision 0.967, recall 0.410. If the hash differs (the page student was trained on another computer), write both hashes into `LOG.md`; the five `B` students of this computer are the evaluated ones and the page student is added as a sixth, labelled row in Task 6.

- [ ] **Step 4: Commit** (`arms.sh`, the five seed configs, `arms.tsv`, each run's json and student files).

### Task 5: One sealed read of test2 per frozen network

**Files:**
- Create: `experiments/proofs/A_evidence/sealed.py`
- Test: `tests/b/test_evidence_sealed.py`

**Interfaces:**
- Consumes: `arms.tsv` (Task 4), `PROTOCOL_COMMIT` (Task 1), `python -m learned_judgment.dodge_eval evaluate --run RUN --student STUDENT --split test2` (writes `<run dir>/closed_loop_test2.json` with one record per scenario: `scenario_id`, `kind`, `threat`, `collision_threat`, `t_hit`, `outcomes` for lanes `no_op` and `snn`, `issues`).
- Produces:
  - `sealed.may_read(log_lines: list[dict], network_sha256: str, split: str) -> bool`
  - `sealed.protocol_frozen(repo: Path, protocol_commit: str) -> bool` (the commit is an ancestor of `HEAD` and `git status --porcelain` shows no tracked change)
  - command line `python sealed.py PROTOCOL_COMMIT [RUN ...]`: for every run of `arms.tsv` in state `student` (or the runs named), in order: refuse or append `{"utc", "skill": "dodge_vision", "split": "test2", "run", "network_sha256", "protocol_commit", "purpose": "confirmatory evaluation, plan 2026-11-28"}` to `evaluation.test_access_log`, then run the evaluation.

- [ ] **Step 1: Write the failing tests**

```python
from experiments.proofs.A_evidence import sealed


def test_a_second_read_of_the_same_network_is_refused():
    log = [{"skill": "dodge_vision", "split": "test2", "network_sha256": "aa"}]
    assert sealed.may_read(log, "bb", "test2") is True
    assert sealed.may_read(log, "aa", "test2") is False
    assert sealed.may_read(log, "aa", "dev") is True  # dev is not sealed


def test_no_read_before_the_protocol_commit(tmp_path):
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q"); git("config", "user.email", "t@example.com"); git("config", "user.name", "t")
    (tmp_path / "f").write_text("1"); git("add", "f"); git("commit", "-qm", "one")
    first = git("rev-parse", "HEAD")
    assert sealed.protocol_frozen(tmp_path, first) is True
    (tmp_path / "f").write_text("2")  # a tracked change: not frozen
    assert sealed.protocol_frozen(tmp_path, first) is False
    git("commit", "-qam", "two")
    assert sealed.protocol_frozen(tmp_path, "0" * 40) is False  # an unknown commit
```

- [ ] **Step 2: Run them and see them fail**

Run: `$PY -m pytest tests/b/test_evidence_sealed.py -q`
Expected: FAIL, `ModuleNotFoundError` or `AttributeError` for `sealed`.

- [ ] **Step 3: Implement `sealed.py`** with the two functions and the command line above. Add empty `__init__.py` files where the import needs them.

- [ ] **Step 4: Run the tests**

Run: `$PY -m pytest tests/b/test_evidence_sealed.py -q`
Expected: 2 passed.

- [ ] **Step 5: Commit, then run the sealed evaluation in the background**

```bash
git add experiments/proofs/A_evidence/sealed.py tests/b/test_evidence_sealed.py
git commit -m "A_evidence: one logged read of split test2 per frozen network"
$PY experiments/proofs/A_evidence/sealed.py <PROTOCOL_COMMIT>
```

Expected: one `closed_loop_test2.json` per run in state `student` (at least the five `B` runs), one line each in `results/test_access_log.jsonl`. Each evaluation runs 240 scenarios in two lanes; plan 20 minutes each, so 2 to 6 hours for 5 to 15 students. Leave it overnight.

- [ ] **Step 6: Commit the records and the access log.**

### Task 6: Pool, test the claims, write the tables

**Files:**
- Create: `experiments/proofs/A_evidence/analyse.py`
- Test: `tests/b/test_evidence_analyse.py`
- Modify (generated sections only): `results/final_table.md`, `RESULTS.md`

**Interfaces:**
- Consumes: `arms.tsv`, every `closed_loop_test2.json`, `learned_judgment.dodge_eval.paired_bootstrap(differences, resamples, level, rng)`.
- Produces:
  - `analyse.failure(outcome: Mapping[str, float]) -> int`: 1 when `outcome["collision"] == 1.0` or `outcome["fall"] == 1.0`.
  - `analyse.per_scenario(arm_runs: Sequence[Sequence[dict] | None], lane: str, *, no_op_records: Sequence[dict]) -> dict[int, float]`: mean failure per `scenario_id` over an arm's seeds; a seed given as `None` (state `no_thresholds` or `refused` in `arms.tsv`: no student) is scored with the `no_op` lane of `no_op_records` (the records of any evaluated run: the NO_OP lane is the same episodes for every student).
  - `analyse.compare(a: dict[int, float], b: dict[int, float], resamples: int, level: float, rng) -> dict`: `{"mean_difference", "low", "high", "n_scenarios", "verdict"}` with the verdict rule of Task 1.
  - `results/runs/evidence/final_dodge_vision.json` and the generated sections.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from experiments.proofs.A_evidence import analyse

HIT, SAFE, FELL = {"collision": 1.0, "fall": 0.0}, {"collision": 0.0, "fall": 0.0}, {"collision": 0.0, "fall": 1.0}


def records(snn):  # three scenarios, NO_OP is hit in all of them
    return [{"scenario_id": k, "outcomes": {"no_op": HIT, "snn": o}} for k, o in enumerate(snn)]


def test_failure_is_a_touch_or_a_fall():
    assert [analyse.failure(o) for o in (HIT, SAFE, FELL)] == [1, 0, 1]


def test_a_seed_without_a_student_scores_as_no_op():
    seeds = [records([SAFE, SAFE, HIT]), None]  # the second seed has no student
    got = analyse.per_scenario(seeds, "snn", no_op_records=records([HIT, HIT, HIT]))
    assert got == {0: 0.5, 1: 0.5, 2: 1.0}


def test_the_interval_resamples_scenarios_not_episodes():
    a = {k: 0.0 for k in range(40)}; b = {k: 1.0 for k in range(40)}
    out = analyse.compare(a, b, resamples=200, level=0.95, rng=np.random.default_rng(1))
    assert out["n_scenarios"] == 40 and out["mean_difference"] == -1.0 and out["high"] < 0 and out["verdict"] == "supported"
    same = analyse.compare(a, a, resamples=200, level=0.95, rng=np.random.default_rng(1))
    assert same["verdict"] == "not supported"
```

- [ ] **Step 2: Run them and see them fail** (`$PY -m pytest tests/b/test_evidence_analyse.py -q`, expected: `ModuleNotFoundError`).

- [ ] **Step 3: Implement `analyse.py`.** Besides the three functions it prints and writes: E1 to E3 with interval and verdict; the secondary rows of Task 1 item 7; per arm the number of seeds that gave a student; the page student as a labelled row if Task 4 Step 3 found another hash. The generated `RESULTS.md` section ends with a fixed limitations list: simulation only; no real camera or robot measurement exists; one data seed and one world preset; split `test` was looked at; duel rounds are secondary.

- [ ] **Step 4: Run the tests, then the analysis**

Run: `$PY -m pytest tests/b/test_evidence_analyse.py -q && $PY experiments/proofs/A_evidence/analyse.py`
Expected: 3 passed; `final_dodge_vision.json` holds `E1`, `E2`, `E3` with `low`, `high`, `verdict`, and `n_scenarios == 240`.

- [ ] **Step 5: Commit** and add a `LOG.md` entry with the three verdicts copied from the json by the script's output.

### Task 7: Trace every number the page shows

**Files (main checkout, branch `person-a/go2-env`):**
- Create: `docs/evidence/page_numbers.md`

**Interfaces:**
- Consumes: `app/showcase.py` (it builds the shown numbers from saved run files), `config.yaml` `app.demos`, `GET /api/demos` and the story endpoint of a locally started server.

- [ ] **Step 1: List the numbers.** Start the server (`uv run --no-sync python -m app.server --port 8765`), open the landing page and both demo screens, and write one table row per shown number: the text on the page, the value, the run file and field `app/showcase.py` reads it from, the split and the number of scenarios behind it, and whether that split was still held out when the number was made (for hills: `config.yaml` says split `test` of run `reflex2` was "looked at after every round ... so no longer held out").

- [ ] **Step 2: Recompute each number from its file** with a one-off `python -c` and write "matches" or the difference.

- [ ] **Step 3: Commit `docs/evidence/page_numbers.md`.** A number from a looked-at split is reported to Person A and Person B as a finding; changing the page is their decision, not part of this task.

---

# Tier 2: should. About 60,000 tokens at most, about half a day.

### Task 8: What the teacher is worth on real attempts (H1, H2, H6 for dodge_vision)

**Files:**
- Create: `experiments/proofs/A_evidence/teacher_cv.py`
- Test: `tests/b/test_evidence_teacher_cv.py`

**Interfaces:**
- Consumes: `results/runs/v5/context/rows.npz` (keys `scenario_index`, `action`, `features`, `physics`, `measured`: 80 situations x 4 actions), `learned_judgment/eval/baselines.py` (`ConstantBiasResidual`, `GaussianProcessResidual`, `GradientBoostingResidual`), the teacher of `learned_judgment/observed.py` (`teach`), `spec.objective`.
- Produces:
  - `teacher_cv.folds(scenario_index: np.ndarray, k: int, seed: int) -> np.ndarray`: a fold number per row; all four rows of a situation share a fold.
  - command line `python teacher_cv.py [--confirm-billing]`: without the flag it runs the free methods (physics only, constant bias, Gaussian process, gradient boosting) and prints the teacher's quote; with it, it also fits the TabPFN residual teacher and the direct TabPFN without the physics columns on each fold.
  - `results/runs/evidence/teacher_cv.json`: per method, over the 5 held-out folds: mean absolute error of `min_separation_m`, Brier score of `collision`, share of situations where the method's best action equals the measured best action, mean regret in objective units, and for the teacher the coverage of its 80% interval (H6: 70 to 90%).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from experiments.proofs.A_evidence import teacher_cv


def test_all_rows_of_a_situation_share_a_fold():
    index = np.repeat(np.arange(80), 4)
    f = teacher_cv.folds(index, k=5, seed=3)
    assert f.shape == (320,) and set(f) == {0, 1, 2, 3, 4}
    assert all(len(set(f[index == s])) == 1 for s in range(80))
    assert sorted(np.bincount(f)) == [64] * 5
    assert np.array_equal(f, teacher_cv.folds(index, k=5, seed=3))


def test_without_confirm_billing_only_the_quote_is_printed(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(teacher_cv, "fit_teacher_fold", lambda *a, **k: called.append(1))
    monkeypatch.setattr(teacher_cv, "quote_folds", lambda *a, **k: {"total_quoted_tokens": 4000})  # no network in a test
    teacher_cv.main(["--free-methods", "none"])
    assert called == [] and "4000" in capsys.readouterr().out
```

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement `teacher_cv.py`** (`folds`, `quote_folds(...) -> dict` with key `total_quoted_tokens` (the free quote of all folds, as `python -m learned_judgment.observed quote` computes it), `fit_teacher_fold`, `main(argv)` with `--confirm-billing` and `--free-methods {all,none}`). The feature columns are the teacher's own: window, action, physics.

- [ ] **Step 4: Run the free part and read the quote**

Run: `$PY experiments/proofs/A_evidence/teacher_cv.py`
Expected: four method rows and a quote. Estimate: 2 teachers x 5 folds x 320 rows x 1,160 columns, about 4,000 tokens at the rate of run v8 (1 token per about 950 cells). Stop here and give Person A the quote; ask for a cap of 20,000 tokens.

- [ ] **Step 5: After the go-ahead, run with the key launcher and `--confirm-billing`**, then commit the json and a `LOG.md` entry that names the verdicts for H1, H2, H6 on `dodge_vision`.

### Task 9: The teacher against the real simulator on dream scenes

**Files:**
- Create: `experiments/proofs/A_evidence/dream_truth.py`

**Interfaces:**
- Consumes: `results/runs/v5/dream/` (dream scenes, decision times), `results/runs/v5/scores.npz` (the teacher's scores per action), the episode function that `python -m learned_judgment.skills.dodge_vision rows` uses for a context attempt.
- Produces: `results/runs/evidence/dream_truth.npz` (300 sampled dream situations, seed 20261121, measured outcomes of all 4 actions: 1,200 real episodes) and `dream_truth.json`: share of situations where the teacher's best action equals the measured best action, the same for the stored formula and the corrected formula, mean regret of each, mean absolute error of the predicted `min_separation_m`.

- [ ] **Step 1: Write `dream_truth.py`** with `--n 300 --workers 4`. It first runs 2 situations twice and stops with an error if the two runs differ (the simulator must repeat).

- [ ] **Step 2: Run it in the background**

Run: `$PY experiments/proofs/A_evidence/dream_truth.py --n 300 --workers 4`
Expected: about 25 minutes (1.2 s per episode with 4 workers on this laptop); `dream_truth.json` with three decision-agreement numbers.

- [ ] **Step 3: Commit** the json and a `LOG.md` entry.

### Task 10: How far the page punch is from the development scenes

**Files:**
- Create: `experiments/proofs/A_evidence/band_grid.sh`

**Interfaces:**
- Consumes: `results/runs/v9/duel/duel_rounds_v9.py` (run from the main checkout: `--student-dir DIR --rounds 45 --distance D --speed S --trim 0 --votes 3/4 --tag T --out FILE`), the `B_s20261121` and `C2_s20261121` students.
- Produces: `results/runs/evidence/band/<student>_d<D>_s<S>.json` for distance in `0.75 1.075 1.4` and speed in `0.5 0.8 1.1` (9 cells x 2 students = 18 runs of 45 rounds), and `band.md`: dodged of hits per cell.

- [ ] **Step 1: Write and run `band_grid.sh`**, 4 runs at a time.

Expected: about 40 minutes; 18 json files; `band.md` shows the page punch (1.075 m, 0.5 m/s) as one cell of nine. This is a secondary, exploratory table: split `test`, labelled so.

- [ ] **Step 2: Commit.**

---

# Follow-up plans: could. Not in this plan; each is its own plan.

| ID | What | Why | Cost |
|---|---|---|---|
| F1 | Student trained on dream scenes labelled by the real simulator (2,500 situations x 4 actions), against a TabPFN-labelled student on the same 2,500 | The upper bound: what TabPFN loses against the truth | about 3.5 h of simulation, no tokens |
| F2 | Learning curve: teacher from 10, 20, 40, 80 real situations, with a 2,500-situation dream | H1 at small counts; `evaluation.context_attempt_counts` | about 50,000 tokens |
| F3 | Three full repeats with new data seeds (attempts, dream, teacher, student) | Variance of the whole method, not only of training | about 450,000 to 700,000 tokens, about 1 h each |
| F4 | Frozen student under the world presets `heavy_payload`, `slippery_floor`, `tired_motors`, `downhill` | The shift sets of `03_METRICS.md` | about 20 min per preset |
| F5 | A method made for 80 samples on the real attempts (B5 of `03_METRICS.md`, and a linear model on pooled window features) | Critic point K9 | about 1 h, no tokens |
| F6 | Camera stress test in simulation: arm-shaped object, patterned backdrop, exposure drift | The nearest honest stand-in for the missing real-camera data | about half a day |

## Cost summary

| Tier | Tasks | Tokens | Person time | Unattended compute |
|---|---|---|---|---|
| 1, have to | 1 to 7 | 0 | about 4 h | about 40 min training, 2 to 6 h sealed evaluation |
| 2, should | 8 to 10 | about 4,000 expected, cap 20,000 | about 3 h | about 1.5 h |
| Follow-ups | F1 to F6 | 0 to 700,000 | separate plans | separate plans |

## Self-Review Notes

- Every critic point K1 to K9 has a task or a named follow-up; K8 has no fix and is stated as a limit in the generated text.
- The five Review Focus lines each name the test that pins them.
- Names used across tasks: `arms.tsv` columns (Task 4) are read by `sealed.py` (Task 5) and `analyse.py` (Task 6); `closed_loop_test2.json` is `dodge_eval evaluate`'s own file name for `--split test2`; `PROTOCOL_COMMIT` is defined in Task 1 and used in Task 5.
- Not decided here on purpose: the wording of the pitch or paper. The plan produces the numbers and their verdicts.
