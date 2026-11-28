# GoDream

**A robot dog that learns judgment in minutes, from a handful of real tries.**

GoDream teaches a simulated Unitree Go2 new reflexes. It works like this:

1. The dog tries a skill a few dozen times for real.
2. **TabPFN** imagines thousands more situations from those tries.
3. A tiny **spiking neural network** learns the right move from the imagined situations.
4. The spiking network runs on a laptop CPU in **0.13 ms per decision**.

There is no reinforcement-learning marathon, no GPU, and no hand-written policy.

> **The same spiking network dodges 0 of 45 held-out punches without TabPFN, and 28 of 45 with it.**

Built for the HackLab × BRISA Robotics & AI Hackathon (Prior Labs track).

---

## The numbers

All results are from the MuJoCo simulation, with the Go2 model and its pre-trained walking policy, computed from saved run files.

### Hills: blind, it feels the slope through its legs

The dog cannot see. It feels its tilt, turn rates, joints and foot contacts, walks over gentle hills, and steers around steep ones.

| | Walking policy alone | GoDream reflex |
|---|---|---|
| Crossed the finish line on 30 unseen test hills | 12 of 30 | **28 of 30** |

| How fast it learned | |
|---|---|
| Real tries in the simulator | **48** |
| Situations imagined by TabPFN | **2,956** |
| Whole lesson, start to finish, laptop CPU | **6.5 minutes** |
| Spiking-network training | **14 seconds** |
| Decision time (median, NumPy, CPU) | **0.13 ms** |
| Spiking network size | **64 neurons**, about 99 spikes per decision |

### Dodge: it sees a punch coming and steps aside

The dog sees through a **12×12-pixel** head camera, 144 grey pixels per frame, and has to tell a real punch from background motion.

The test uses held-out punches: none of them was used for training or tuning. Every one of them hits a dog that stands still.

| Held-out punches | Untrained dog | GoDream dog |
|---|---|---|
| 45 punches at 0.5 m/s | dodged 0 | **dodged 28** (62%), **32** with the demo's faster trigger |
| 43 punches at 0.8 m/s | dodged 0 | **dodged 23** |
| Falls | | **0** |
| Dodges at punches that would have missed | | **0** |
| Moves before contact (median, 0.5 m/s) | | **0.56 s** |

| How fast it learned | |
|---|---|
| Real tries in the simulator | **320** |
| Situations imagined by TabPFN | **15,000** |
| TabPFN labelling: 60,000 situation-and-move pairs, 1,161 features each | **about 3 minutes** |
| Spiking-network training | **57 seconds** |

### Why TabPFN matters here

We trained the same spiking network three ways and gave it the same 45 held-out punches. The network, the training settings and the tuning were identical; only the teacher changed.

| What the dodge network learned from | Punches dodged |
|---|---|
| **TabPFN's imagined situations** | **28 of 45** |
| The same 15,000 situations, labelled by the physics formula alone | 0 of 45. It sees the punch, but never moves. |
| Real tries only: 320, or 640 with the same time budget | Nothing. The network cannot learn from so few tries. |

**Without TabPFN the dog never learns to dodge. With TabPFN it dodges most punches it has never seen.** TabPFN corrects the physics formula with what the real tries showed, in context, in a single forward pass.

It is also fast. TabPFN labels a situation in about **6 ms**, and the simulator needs about **1.2 s** to try one. 60,000 labels take about **6 minutes** with TabPFN, and would take about **20 hours** of simulation.

---

## How it works

```
   a few real tries          TabPFN imagines            a spiking brain learns        runs anywhere
 ┌──────────────────┐     ┌──────────────────────┐     ┌──────────────────────┐     ┌────────────────┐
 │ Go2 in MuJoCo,   │ ──► │ physics guess        │ ──► │ distilled decisions, │ ──► │ NumPy runtime, │
 │ frozen walking   │     │ + TabPFN residual    │     │ not predictions      │     │ 0.13 ms on CPU │
 │ policy           │     │ = a dream world      │     │ (snnTorch training)  │     │ quiet-safe gate│
 └──────────────────┘     └──────────────────────┘     └──────────────────────┘     └────────────────┘
```

1. **Physics proposes.** Each skill states a formula: what a command should do.
2. **TabPFN corrects.** From a few hundred real rows, TabPFN predicts the residual, that is, what reality does that the formula misses. It learns in context, so the teacher itself needs no training.
3. **TabPFN dreams.** The corrected model scores every candidate move in thousands of imagined situations, in a few batched, cached requests.
4. **The spiking network learns decisions.** It learns which move is best, not the teacher's numbers.
5. **It ships small.** The frozen network runs in pure NumPy, and its outputs match the PyTorch training graph exactly: 0 of 2,956 decisions differ, with a largest logit difference of 1.8e-15. A gate lets it act only when it is sure.

The robot's locomotion stays the borrowed, frozen Go2 walking policy. GoDream learns *judgment* on top of it: when to steer, when to step aside, and which way. It uses only the walking policy's verified command interface (`vel_x`, `vel_y`, `yaw_rate`).

---

## What makes it stand out

- **TabPFN as an imagination engine.** TabPFN usually predicts a table. Here it is a learned world model that turns a few real tries into thousands of usable training situations, at about 2 million TabPFN tokens for the whole project.
- **A spiking policy, trained in seconds.** Training the spiking network takes 14 s (hills) to 57 s (dodge) on a CPU. It is event-driven by design, which is a natural fit for neuromorphic chips and event cameras.
- **Spikes beat a standard network.** A plain convolutional network trained on the same data catches 22% of the threats in the practice scenes. The spiking network catches 41%, and both are right about 97% of the time.
- **Edge-ready inference.** The policy is small: 47 KB of weights for hills and 450 KB for dodge. It decides in pure NumPy, in under a millisecond. It needs no GPU, and it never imports PyTorch when it decides.
- **One engine, many skills.** Skills are declarations (SkillSpecs), not code branches. The same engine learned a blind body-sense reflex and a vision-based dodge.
- **Built to be trusted.** The project has:
  - deterministic seeds;
  - every TabPFN request cached by a hash of its inputs and logged, with no credentials;
  - every tunable in `config.yaml`;
  - held-out scenario splits;
  - parity checks between training and runtime;
  - **500+ automated tests** across the simulator, engine, app and browser code.

---

## See it

Start the app (setup steps in [Run it](#run-it)) and open <http://127.0.0.1:8765>.

- The landing page shows the live dog, how it learns, and the headline numbers.
- **Hills** and **Dodge** run the same situation side by side: the walking policy alone on the left, the trained dog on the right. A live readout shows each decision's time.
- **Your fist** mode lets the Dodge dog watch your webcam. Frames never leave this computer and are never saved.

You only need a TabPFN key (`PRIOR_LABS_API_KEY`, see `.env.example`) to teach new lessons. The demos run offline from the saved students.

---

## Where this goes next

- **Neuromorphic hardware.** The policy is already a spiking network. Moving it to Loihi-class or SpiNNaker-class chips is the natural next step for always-on, low-power reflexes.
- **Event cameras.** The dodge eye already reads change, the way an event camera does. A real event sensor would give finer timing at a lower data rate.
- **Real Go2 hardware.** GoDream's decisions are the three high-level velocity commands the Go2's sport mode takes (`vx`, `vy`, `vyaw`). The learned layer sits above locomotion, so it can move to the real robot without touching the walking controller.
- **Adaptation in minutes.** For a new payload, floor or tired motors: run a few real tries, let TabPFN re-imagine, and get a new spiking brain in minutes. TabPFN learns in context, so adapting never means retraining a big model.
- **More skills, one brain.** Moving and ramps already have SkillSpecs. Braking, gates and kicks are planned. Next comes a shared multi-skill spiking network with dream rehearsal, so old skills are not forgotten.
- **Fleet learning.** Many robots could pool their real tries into one TabPFN context, so each robot learns from all of them.

---

## Run it

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.13 and every dependency, with CPU-only PyTorch. Everything runs on a normal laptop CPU.

```bash
git clone --recurse-submodules https://github.com/Kranium2002/GoDream.git
cd GoDream
uv sync
uv run python -m app.server
```

Open <http://127.0.0.1:8765>. To use another port, add `--port 8080`.

The Go2 model comes from the `third_party/unitree_mujoco` submodule. If you cloned without `--recurse-submodules`, run:

```bash
git submodule update --init --depth 1 third_party/unitree_mujoco
```

What to try:

1. **Hills.** Set the mound's size and distance, then press **Run both**.
2. **Dodge.** Press **Run both**. Each round throws the next punch from the held-out set at both dogs.
3. **Dodge → Your fist.** Start the camera and push your fist toward it.

The demos need no API key.

## Test it

```bash
uv run pytest -q
node --test tests/front
```

The Python suite runs the real simulator and takes about 8 minutes on a laptop. The browser suite takes a few seconds.

| Suite | What it checks |
|---|---|
| `tests/env` | The Go2 world: the walking policy loads and walks, commands, hills, punches, determinism |
| `tests/b` | The engine: skill declarations, the gate, vision windows, spiking-network runtime parity |
| `tests/app` | The demo server: demos, duels, showcase numbers, live camera inference, run records |
| `tests/front` | The browser modules, with Node.js 18 or newer |

## Reproduce the results without TabPFN

Every TabPFN answer behind the shipped students is saved in the repository (`scores.npz`), next to the real tries and the imagined situations. So you can rebuild both spiking brains, and rerun the hills test, with no API key and no cost. These commands were run on this repository. Each one writes into a new folder under `results/runs/`.

**Retrain the hills brain** (about 25 s). The new `results/runs/my-hills/student` is bit-for-bit the shipped one: network sha256 `68073d3f…`.

```bash
uv run python -m learned_judgment.run_skill _exec --config results/runs/reflex2/config.yaml learned_judgment.observed train --run my-hills --skill reflex --dream results/runs/reflex2/round_3/dream --scores results/runs/reflex2/round_3/scores.npz
```

**Retrain the dodge brain** (about 65 s). It is also bit-for-bit the shipped one: network sha256 `821cc5fb…`.

```bash
uv run python -m learned_judgment.observed train --run my-dodge --skill dodge_vision --dream results/runs/v6p95/lesson_source/dream --scores results/runs/v6p95/lesson_source/scores.npz --frames 4 --hidden 128 --steps 1500
```

**Rerun the 30-hill test with the shipped hills brain** (about 3 min). `results/runs/my-hills-test/test_run/run.json` shows crossed the finish line 12 of 30 walking alone and 28 of 30 with the reflex, the same as the saved test.

```bash
uv run python -m learned_judgment.run_skill _exec --config results/runs/reflex2/config.yaml learned_judgment.skills.reflex run --student results/runs/reflex2/student --split test --out results/runs/my-hills-test/test_run --run my-hills-test
```

**Teach new lessons.** Copy `.env.example` to `.env` and add your `PRIOR_LABS_API_KEY`. Before any billed TabPFN request, the engine shows a free quote and the current usage. Every request is cached by a hash of its inputs.

### Data included

| Folder | What is inside |
|---|---|
| `results/runs/reflex2/` | The hills lesson. Four rounds, each with the real tries, imagined situations, TabPFN scores, the student and its test. Also the final student, the 30-hill test with every track, and the story files the app shows. |
| `results/runs/v6p95/` | The dodge student. Also 8 more trained variants (`sweep/`) and `lesson_source/`: 320 real tries, 15,000 imagined camera windows, TabPFN scores and the saved practice (dev) trace. |
| `results/runs/presentation_student_a/` | A backup copy of the dodge student, as shown in the demo. |

---

## Repository map

| Path | What is inside |
|---|---|
| `learned_judgment/` | The engine: SkillSpecs, TabPFN teacher and cache, dreams, spiking students, gate, NumPy runtime |
| `learned_judgment/skills/` | The skills: blind hill reflex, vision dodge, move, ramp |
| `learned_judgment/env/` | The Go2 world in MuJoCo, with the borrowed walking policy in `assets/` |
| `app/` | Demo server (Python standard library) and the browser app (plain ES modules, WebGL viewer) |
| `config.yaml` | Every tunable, with the reason for each value |
| `results/runs/` | Saved runs and students behind every number above |
| `experiments/proofs/` | The scripts and outputs that checked each tool, policy and API before we built on it |
| `tests/` | Simulator, engine, app and front-end tests |

## Credits

- **Walking policy:** `examples/go2_walk` from [Eximius-Labs/efferent](https://github.com/Eximius-Labs/efferent) at commit `f51e1af`, Apache-2.0. Its ONNX file is a conversion of the Go2 `robot_lab` policy from [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar), Apache-2.0. Vendored byte for byte in `learned_judgment/env/assets/`, with its licence.
- **Go2 model:** [unitreerobotics/unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD-3-Clause, as a git submodule.
- **TabPFN** by [Prior Labs](https://priorlabs.ai/), through `tabpfn-client`.
- **Simulation and training:** [MuJoCo](https://mujoco.org/) and [snnTorch](https://snntorch.readthedocs.io/).

GoDream is licensed under Apache-2.0.
