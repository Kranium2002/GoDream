"""The dodge duel: which punch a round shows, and the plain result word of each lane (app/duel.py); the brain events
of the learned lanes."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import backend
from app.duel import Duel, _demo, _read_yaml, _student_for, dodge_duel_scenario, result_word
from learned_judgment.env import load_config
from learned_judgment.skills import dodge_vision, reflex

AIMED_AT_DOG = {"incoming_center", "incoming_left", "incoming_right"}


@pytest.fixture(scope="module")
def config():
    return load_config()


def test_config_names_only_kinds_aimed_at_the_dog_from_the_held_out_split(config):
    duel = config["app"]["duel"]["dodge"]
    assert set(duel["kinds"]) <= AIMED_AT_DOG and duel["kinds"]
    assert duel["split"] == "test"


def test_config_sets_the_hills_walking_alone_yaw_trim(config):
    trim = config["app"]["duel"]["hills"]["baseline_yaw_trim_rad_s"]
    assert isinstance(trim, float) and -1.0 <= trim <= 1.0  # inside the yaw_rate command range it is added to


def test_every_seed_draws_a_held_out_scenario_aimed_at_the_dog(config):
    duel = config["app"]["duel"]["dodge"]
    split, _ = dodge_vision._split_plan(config, "test", config["observed"]["dodge_vision"]["test_scenarios"])
    pool = [s for s in split if s["kind"] in duel["kinds"]]
    seen = set()
    for seed in range(1000):
        s = dodge_duel_scenario(config, duel, seed)
        assert s["kind"] in AIMED_AT_DOG
        assert s["situation"]["ball_vel_x_m_s"] < 0  # flies toward the dog (x is ahead of it)
        assert s in pool  # a held-out scenario, picked by the seed alone
        seen.add(s["scenario_id"])
    assert len(seen) == len(pool)  # consecutive seeds walk through all of them
    assert dodge_duel_scenario(config, duel, 7) == dodge_duel_scenario(config, duel, 7)
    s = dodge_duel_scenario(config, duel, 7)
    s["situation"]["ball_rel_x_m"] = 99.0  # a round's changes never leak into the next round
    assert dodge_duel_scenario(config, duel, 7)["situation"]["ball_rel_x_m"] != 99.0


def test_two_of_every_three_rounds_come_straight_at_the_dog(config):
    duel = config["app"]["duel"]["dodge"]
    assert duel["centre_kind"] == "incoming_center" and duel["centre_rounds"] == 2
    kinds = [dodge_duel_scenario(config, duel, seed)["kind"] for seed in range(20261121, 20261121 + 300)]
    for start in range(0, 300, 3):  # every block of three consecutive rounds, wherever the count starts
        assert kinds[start:start + 3].count("incoming_center") == 2
    assert set(kinds) == AIMED_AT_DOG  # the side punches are still shown
    centre = [dodge_duel_scenario(config, duel, seed)["scenario_id"] for seed in range(30) if seed % 3 < 2]
    assert len(set(centre)) == len(centre)  # consecutive centre rounds are different punches
    for share, expected in ((0, 0), (3, 3)):
        only = {**duel, "centre_rounds": share}
        assert [dodge_duel_scenario(config, only, s)["kind"] for s in range(3)].count("incoming_center") == expected
    with pytest.raises(ValueError, match="centre_rounds"):
        dodge_duel_scenario(config, {**duel, "centre_rounds": 4}, 0)


def _crossing(situation, aim_x):
    t = (aim_x - situation["ball_rel_x_m"]) / situation["ball_vel_x_m_s"]
    return (situation["ball_rel_y_m"] + situation["ball_vel_y_m_s"] * t,
            situation["ball_rel_z_m"] + situation["ball_vel_z_m_s"] * t)


@pytest.mark.parametrize("distance", [0.75, 1.075, 1.4])
def test_the_distance_control_keeps_the_punch_aimed_where_it_was(config, distance):
    aim_x = config["skills"]["dodge_vision"]["punch"]["aim_x_m"]
    duel = config["app"]["duel"]["dodge"]
    for seed in range(40):
        s = dodge_duel_scenario(config, duel, seed)
        before = _crossing(s["situation"], aim_x)
        moved = copy.deepcopy(s)
        Duel._apply_dodge_params(moved, {"distance_m": distance, "speed_m_s": 0.8}, aim_x)
        st = moved["situation"]
        assert _crossing(st, aim_x) == pytest.approx(before, abs=1e-9)
        assert (st["ball_rel_x_m"] ** 2 + st["ball_rel_y_m"] ** 2) ** 0.5 == pytest.approx(distance)
        assert sum(st[k] ** 2 for k in ("ball_vel_x_m_s", "ball_vel_y_m_s", "ball_vel_z_m_s")) ** 0.5 == pytest.approx(0.8)


@pytest.mark.parametrize("measured, issued, word", [
    ({"collision": 1.0, "fall": 0.0}, [], "Hit"),
    ({"collision": 1.0, "fall": 0.0}, [(0.4, "SIDESTEP_LEFT")], "Hit"),
    ({"collision": 0.0, "fall": 0.0}, [(0.4, "SIDESTEP_LEFT")], "Dodged"),
    ({"collision": 0.0, "fall": 0.0}, [], "Not hit"),  # standing still is no dodge
    ({"collision": 0.0, "fall": 1.0}, [(0.4, "RETREAT")], "Fell"),
    ({"collision": 1.0, "fall": 1.0}, [], "Fell"),
])
def test_result_word_comes_from_the_measured_outcome(measured, issued, word):
    assert result_word(measured, issued) == word


def test_the_punch_speed_control_starts_at_the_configured_speed(config):
    from app.duel import _dodge_handles
    handles = {h["name"]: h for h in _dodge_handles(config)}
    speed, distance = handles["speed_m_s"], handles["distance_m"]
    assert speed["default"] == config["app"]["duel"]["dodge"]["default_speed_m_s"] == 0.5
    assert speed["min"] <= speed["default"] <= speed["max"]  # inside the band the student was trained on
    assert distance["default"] == (distance["min"] + distance["max"]) / 2  # the distance control is unchanged
    outside = copy.deepcopy(config)
    outside["app"]["duel"]["dodge"]["default_speed_m_s"] = 9.0
    with pytest.raises(ValueError, match="default_speed_m_s"):
        _dodge_handles(outside)


def test_the_duel_has_its_own_votes_and_leaves_the_calibrated_gate_alone(config):
    from app.duel import duel_gate_config
    duel = config["app"]["duel"]["dodge"]
    own = duel_gate_config(config, duel)["inference"]["gate"]
    assert (own["votes_needed"], own["of_last"]) == (duel["votes_needed"], duel["of_last"]) == (4, 4)
    assert (config["inference"]["gate"]["votes_needed"], config["inference"]["gate"]["of_last"]) == (3, 4)
    plain = {k: v for k, v in duel.items() if k not in ("votes_needed", "of_last")}
    assert duel_gate_config(config, plain) is config  # no duel votes named: the calibrated gate as it is


def test_the_duel_lowers_the_threat_bar_and_leaves_the_frozen_thresholds_alone(config):
    from app.duel import duel_gate_config, duel_thresholds
    from learned_judgment.runtime import DodgeRuntime
    duel = config["app"]["duel"]["dodge"]
    frozen = {"threat": 0.98, "action": 0.4, "margin": 0.1}
    assert duel["threat_threshold"] == 0.95
    assert duel_thresholds({"thresholds": frozen}, duel) == {"threat": 0.95, "action": 0.4, "margin": 0.1}
    assert frozen["threat"] == 0.98  # the student's own calibration is not changed
    plain = {k: v for k, v in duel.items() if k != "threat_threshold"}
    assert duel_thresholds({"thresholds": frozen}, plain) is None  # no duel bar named: the student's frozen thresholds
    assert duel_thresholds({}, duel) is None  # a student without calibration stays refused by the runtime
    student_dir = config["app"]["infer"]["student_dir"]  # the student the page shows, loaded as the duel loads it
    student = json.loads(open(f"{student_dir}/student.json", encoding="utf-8").read())
    runtime = DodgeRuntime.load(student_dir, duel_gate_config(config, duel), duel_thresholds(student, duel))
    assert runtime.thresholds == {**student["thresholds"], "threat": 0.95}
    assert (runtime.settings.votes_needed, runtime.settings.of_last) == (4, 4)
    assert DodgeRuntime.load(student_dir, config).thresholds == student["thresholds"]  # the live camera path: frozen


# ---- brain events: the learned lane's own decisions, timed --------------------------------------------------------
# The saved students of the served demos decide on seeded random windows; only the episode loop (reflex.run_episode,
# dodge_vision.closed_loop) and the head camera are stand-ins, so no simulator runs. Plumbing only: no evidence that
# anything walks or dodges.

class Announcements:
    def __init__(self):
        self.events = []

    def announce(self, name, data, latest_only=False):
        self.events.append((name, data, latest_only))


def _lane(config, demo):
    root, _ = backend.runs_dir(config)
    card = _demo(config, demo)
    if not card["available"]:
        pytest.skip(f"the {demo} demo has no run and student in this tree")
    folder = root / card["run_id"]
    student_folder = _student_for(root, card["skill"], config, folder)
    cfg = _read_yaml(folder / "config.yaml") or config
    cfg = _read_yaml(student_folder.parent / "config.yaml") or cfg  # as start_duel picks it
    return folder, student_folder, cfg, json.loads((student_folder / "student.json").read_text(encoding="utf-8"))


def _stage_worlds(cfg):
    return {side: SimpleNamespace(config=cfg, _t=lambda t=t: t) for side, t in (("before", 1.0), ("after", 2.5))}


def _brains(sim):
    found = [(data, latest) for name, data, latest in sim.events if name == "brain"]
    assert all(latest for _, latest in found)  # newest only
    return [data for data, _ in found]


def test_hills_brain_events_time_the_students_own_choice(config, monkeypatch):
    folder, student_folder, cfg, student = _lane(config, "hills")
    calls, trims = [], {}

    def episode(world, scenario, seed, policy):
        trims[world.side] = world.yaw_trim_rad_s
        rng = np.random.default_rng([seed, len(calls)])
        for _ in range(6):
            window = rng.random(student["input"]["features"]).astype(np.float32)
            calls.append((world.side, window, policy(window.copy(), {})))
        return {"outcome": {"crossed_goal_line": 1, "fall": 0, "end_s": 9.0}}

    monkeypatch.setattr(reflex, "run_episode", episode)
    sim = Announcements()
    manager = Duel(SimpleNamespace(sim=sim))
    worlds = _stage_worlds(cfg)
    duel = config["app"]["duel"]["hills"]
    manager._run_hills({"folder": folder, "student_folder": student_folder, "config": cfg, "params": {}, "duel": duel},
                       worlds["before"], worlds["after"], 7)
    # the configured trim reaches the walking-alone lane only; the learned lane's commands are the student's own
    assert trims == {"before": float(duel["baseline_yaw_trim_rad_s"]), "after": 0.0}
    after = [c for c in calls if c[0] == "after"]
    assert len(after) == 6 and [c[2] for c in calls if c[0] == "before"] == [0] * 6
    direct = reflex._StudentPolicy(student_folder, cfg)
    assert [action for _, _, action in after] == [direct(window) for _, window, _ in after]  # unchanged decisions
    brains = _brains(sim)
    assert len(brains) == len(after)
    for (_, _, action), event in zip(after, brains):
        assert set(event) == {"side", "t_s", "decision_ms", "choice"}
        assert event["side"] == "after" and event["t_s"] == 2.5 and event["decision_ms"] > 0
        assert event["choice"] == student["action_names"][action]
    assert manager.outcomes["after"]["crossed_goal_line"] == 1


def test_dodge_brain_events_time_the_runtimes_own_answer(config, monkeypatch):
    from learned_judgment.runtime import DodgeRuntime
    folder, student_folder, cfg, student = _lane(config, "dodge")
    frames, size = student["input"]["frames"], student["input"]["frame_size"]
    calls = []

    def closed_loop(world, relay, scenario, seed, policy, settings, augment_rng=None):
        rng = np.random.default_rng([seed, len(calls)])
        for i in range(8):
            window, t_s = rng.random((frames, size, size)).astype(np.float32), 0.1 * (i + 1)
            calls.append((world.side, window, t_s, policy(window.copy(), t_s)))
        return {"measured": {"collision": 0.0, "fall": 0.0, "min_separation_m": 0.3}, "issued": []}

    monkeypatch.setattr(dodge_vision, "closed_loop", closed_loop)
    monkeypatch.setattr(dodge_vision, "HeadView", lambda _cfg: SimpleNamespace(close=lambda: None))
    actions = dodge_vision._actions(cfg)
    plan = {"folder": folder, "student_folder": student_folder, "config": cfg, "params": {}, "student": student,
            "runtime": DodgeRuntime.load(student_folder, cfg), "actions": actions.commands, "no_op": actions.no_op,
            "duel": config["app"]["duel"]["dodge"]}
    sim = Announcements()
    manager = Duel(SimpleNamespace(sim=sim))
    worlds = _stage_worlds(cfg)
    manager._run_dodge(plan, worlds["before"], worlds["after"], 3)
    after = [c for c in calls if c[0] == "after"]
    assert len(after) == 8 and len([c for c in calls if c[0] == "before"]) == 8
    reference = DodgeRuntime.load(student_folder, cfg)  # a fresh runtime fed the same windows: the same answers
    for _, window, t_s, out in after:
        expected = reference.infer(window, t_s)
        assert (out["action"], out["issued"], out["command"]) == (expected["action"], expected["issued"],
                                                                  expected["command"])
    brains = _brains(sim)
    assert len(brains) == len(after)
    for (_, _, t_s, out), event in zip(after, brains):
        assert set(event) == {"side", "t_s", "decision_ms", "choice", "issued"}
        assert event["side"] == "after" and event["t_s"] == t_s and event["decision_ms"] > 0
        assert event["choice"] == out["action"] and event["issued"] is out["issued"]
    assert manager.outcomes["after"]["result"] == "Not hit"
