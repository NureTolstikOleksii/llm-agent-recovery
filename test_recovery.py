"""Модульні тести. Запуск: python -m pytest -q"""
import pytest
from recovery import Profile, Model
from experiments import run

PR = Profile(); ALL = ["fix", "retry", "replan"]


def test_no_diagnosis_for_unambiguous_codes():
    for code in ["503", "429", "down"]:
        assert Model(PR).delta_u(dict(PR.codes[code][1]), 0.75, ALL, 4000) == 0


def test_worked_example_code_400():
    m, belief = Model(PR), dict(PR.codes["400"][1])
    assert m.best(belief, ALL, 4000) == ("fix", pytest.approx(2000))
    assert m.delta_u(belief, 0.75, ALL, 4000) == pytest.approx(625)


def test_stop_when_no_action_pays_off():
    assert Model(PR).best({"permanent": 1.0}, ["retry", "fix"], 4000)[0] is None


def test_reproducibility():
    assert run((1, 1, 1, -1, 1), n=500) == run((1, 1, 1, -1, 1), n=500)


def test_first_and_best_configuration():
    assert run((-1, -1, -1, -1, -1)) == (pytest.approx(5.904608, abs=1e-6), pytest.approx(0.412333, abs=1e-6))
    assert run((1, 1, 1, -1, 1)) == (pytest.approx(4.418453, abs=1e-6), pytest.approx(0.814667, abs=1e-6))
