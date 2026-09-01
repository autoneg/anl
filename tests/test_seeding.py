"""ANL draws all of its randomness from `random` and `numpy.random`, both of
which are covered by negmas's global seeding switch (`NEGMAS_RAND_SEED` /
`negmas.helpers.rand.seed_all`). These tests pin that down."""

import random

import numpy as np
import pytest

from anl.anl2024 import mixed_scenarios

seed_all = pytest.importorskip("negmas.helpers.rand").seed_all


@pytest.fixture(autouse=True)
def _keep_global_rng_state():
    """Seeding is global, so put the interpreter back as we found it."""
    py_state, np_state = random.getstate(), np.random.get_state()
    yield
    random.setstate(py_state)
    np.random.set_state(np_state)


def _fingerprint(seed: int):
    seed_all(seed)
    return [
        (
            [
                tuple(
                    round(float(u(o)), 8) for o in s.outcome_space.enumerate_or_sample()
                )
                for u in s.ufuns
            ],
            [u.reserved_value for u in s.ufuns],
        )
        for s in mixed_scenarios(3, 8)
    ]


def test_scenario_generation_is_reproducible_under_seed_all():
    assert _fingerprint(42) == _fingerprint(42)


def test_scenario_generation_differs_across_seeds():
    assert _fingerprint(42) != _fingerprint(43)
