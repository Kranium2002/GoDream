# Punch dodge: what the evidence shows

Checked on 2026-11-28 by Person A's session. Every number below was read again from its saved result file on that
day; the last column says which file. All numbers are from the simulated Go2 in MuJoCo, on Person A's laptop unless a
row says otherwise. They are development numbers: one training run per student, and the final held-out split `test2`
has not been run. Section 6 lists what is still missing, section 7 where the raw files are.

## 1. The result in one paragraph

A small spiking network (128 neurons) watches a 12 x 12 grey camera window and tells the dog when and where to dodge a
punch. It is trained on 15,000 imagined situations that the hosted TabPFN teacher scored after learning from 80 real
situations (320 real tries). On 45 real punches from the held-out split `test`, the dog with this student avoids 28
that hit the untrained dog; three students trained the same way without TabPFN avoid none.

## 2. It works on punches it never saw

Punches come from split `test` (never used for training or calibration), launched from 1.075 m. "Hits" are punches
that hit the dog when it stands still. Gate: the student's calibrated thresholds, 3 of 4 votes.

| Punch speed | Hits | Dodged | Share, 95 % range (Wilson) | No dodge issued | Falls | Source |
|---|---|---|---|---|---|---|
| 0.5 m/s | 45 | 28 | 62 % (48 to 75 %) | 14 | 0 | S1 `duel/B_s05.json` |
| 0.8 m/s | 43 | 23 | 53 % (39 to 68 %) | 8 | 0 | S1 `duel/B_s08.json` |

With the looser gate the page uses (threat cutoff 0.95, 4 of 4 votes) the same student dodges 32 of 45 and 24 of 43
(S2 `duel45/p12_page_s05.json`, `p12_page_s08.json`). That gate was chosen after looking at duel rounds, so the
calibrated-gate rows above are the clean ones.

## 3. It is the TabPFN teacher that makes the difference

Same network recipe, same training settings, same calibration procedure, same 45 punches. Only the labels differ.

| Student | Trained on | Dodged at 0.5 m/s | Dodged at 0.8 m/s | What happened | Source |
|---|---|---|---|---|---|
| TabPFN dream (the page student) | 15,000 imagined windows, teacher scores | 28 of 45 | 23 of 43 | see section 2 | S1 `duel/B_*.json` |
| Formula dream | the same 15,000 windows, physics formula only | 0 of 45 | 0 of 43 | trains, but issued no command in 90 rounds | S1 `duel/C_*.json` |
| Real tries only | 80 real situations (320 tries) | 0 (no student) | 0 (no student) | training refused: validation loss not below a constant guess | S1 `A_simonly.log` |
| Real tries only, equal time | 160 real situations (640 tries) | 0 (no student) | 0 (no student) | refused the same way | S1 `A2_equal_time.log` |

- 95 % range for 0 of 45: 0 to 8 %. It does not overlap 48 to 75 %.
- Why the formula student stands still: it sees the threat about as often as the TabPFN student (591 against 601
  development frames above the threat cutoff), but an active move is its top choice on 18 of those frames against 523
  (S1 `readout_check.json`).
- On the 240 development scenes the formula student's best threshold setting gives 2 commands (recall 0.007) and no
  setting gives more than 4; the TabPFN student gives 61 commands at recall 0.410 (S1 README; S3 `gate_speed.json`).
- Known limit of this comparison: the formula arm used the formula as stored in run v5, which takes the handball's
  radius (0.094 m) for the 0.05 m punch. The arm with the corrected formula is NOT RUN.

## 4. It does not just flail, and the dog has time

| Fact | Number | Source |
|---|---|---|
| Calibrated gate on 240 development scenes (134 threats, 106 harmless) | 61 commands, 59 correct: precision 0.967 (95 % range 0.888 to 0.991), recall 0.410, 2 false activations | S3 `gate_speed.json`, row "3 of 4, 0.98" |
| Dodges at punches that would have missed, duel at 0.5 m/s | 0 | S1 `duel/B_s05.json` |
| Falls in every duel run listed in this file | 0 | S1, S2 |
| Command before contact, median (0.5 m/s / 0.8 m/s) | 0.56 s / 0.36 s | S1 `duel/B_*.json` |
| Time the body needs to move 10 cm sideways after a command (10 runs per action) | 0.38 s left, 0.36 s right | S5 `reaction-speed/stdout.txt` |
| Student against a constant guess on 1,500 held-out imagined rows | threat loss 0.352 against 0.678, action loss 0.630 against 0.841 | `results/runs/v6p95/result.json` |
| A plain convolutional network on the same data and scenes | precision 0.973, recall 0.224 (the spiking student: 0.967, 0.410) | S3 `results/runs/v6/conv_diagnostic.json` |
| Ceiling: punches of split `test` that some action can avoid at the first decision | 114 of the 121 that hit; left sidestep 98, right 108, retreat 32; 7 cannot be avoided | S4 `results/runs/v4/ceiling_test.json` |

The ceiling was measured on another punch set than the duel (all 240 scenes of split `test` at their own distances and
speeds), so it says what the legs can do, not how close the student is.

## 5. It repeats, and it is cheap

| Fact | Number | Source |
|---|---|---|
| The same 15 duel rounds run again after the merge of Person B's new page, and once more with changed robot colours | 15 of 15 rounds identical both times | S6 (scratch runs, see section 7) |
| Run v5's imagined scenes rendered again on this laptop (v5 was made on another computer) | identity checks pass; on 30 scenes (180 windows) the stored 12 x 12 windows are reproduced bit for bit | S2 `alignment.json`, `view_decompose.json` |
| The simulator labels one (situation, action) pair in | about 1.2 s (320 tries in 393 s, 4 workers) | `results/runs/v8/README.md` on S2's branch |
| The teacher labels one pair in | about 6 ms (60,000 pairs in 366 s, 4 requests, 151,055 tokens) | `results/runs/v8/README.md` on S2's branch |
| The simulator alone for the 60,000 pairs | about 20 hours | computed from the two rows above |

## 6. What is not shown yet

- One training run per student. No repeat with other seeds, so no interval over training.
- Split `test2`, the untouched final split: NOT RUN. Split `test` was looked at through the page duel.
- How close the teacher's scores are to real outcomes: NOT MEASURED (neither on held-out real tries nor against the
  simulator on imagined scenes).
- Formula arm with the corrected punch radius: NOT RUN.
- Development scenes and the page punch do not rank students the same way. Two retrained students (runs v8 and v9)
  looked better on one of the two and were not adopted (S2 README; `LOG.md` and `DECISIONS.md`, 2026-11-22). Fifteen
  duel rounds were too few to choose a student: both looked 87 % on the first 15 and were 71 % and 60 % on 45.
- No measurement with a real camera or a real robot exists. The real clips were deleted and camera frames are never
  stored.
- The hills numbers shown on the page were not checked for this file.

The plan to close these points is `docs/superpowers/plans/2026-11-28-research-level-evidence.md` on branch
`person-a/go2-env` (five training seeds, one sealed read of `test2`, paired bootstrap intervals, teacher checks).

## 7. Where the raw files are

| Tag | Branch and commit | Folder | On the remote on 2026-11-28 |
|---|---|---|---|
| S1 | `person-a/simonly-student` `c5fbd49` | `results/runs/simonly/` (README, logs, `duel/`) | no, on Person A's laptop |
| S2 | `person-a/v9-student` `f194cda` | `results/runs/v9/` (README, `duel45/`, `alignment.json`) | no, on Person A's laptop |
| S3 | `person-a/punch-sweep` `c1889d6` | `experiments/proofs/B_v6_near_approach/`, `results/runs/v6/` | no, on Person A's laptop |
| S4 | `wip-dev-a` `7516b80` | `results/runs/v4/ceiling_test.json` | yes |
| S5 | `wip-dev-a-t1` `2d4ffe5` | `artifacts/env/20261122T063340-reaction-speed/` | no, on Person A's laptop |
| S6 | not in git | Person A's session scratch folder | no |

The page student is `results/runs/v6p95/student` (network sha256 starts `821cc5fb`), frozen thresholds threat 0.98,
action 0.4, margin 0.1.
