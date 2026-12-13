import itertools

import numpy as np
import pytest

import icu_bed_optimizer as icu


@pytest.fixture(scope="module")
def fz():
    return icu.FuzzyLogic()


def P(risk=5, age=50, comorb=1, vital=5, rec=5, need="general"):
    return icu.Patient(0, risk, age, comorb, vital, rec, need)


def test_priority_in_range(fz):
    for r, v in itertools.product(range(1, 11), range(1, 11)):
        assert 0 <= fz.calc_priority(P(risk=r, vital=v)) <= 100


def test_sickest_patient_gets_top_priority(fz):
    """Regression: risk=10 & vitals=10 used to score 5/100 (same as healthiest)."""
    sickest = fz.calc_priority(P(risk=10, vital=10))
    healthiest = fz.calc_priority(P(risk=1, vital=1))
    assert sickest >= 90
    assert sickest > healthiest + 60


@pytest.mark.parametrize("age,comorb,rec", list(itertools.product([25, 55, 80], [0, 2, 5], [1, 5, 10])))
def test_priority_never_drops_when_risk_or_vitals_rise(fz, age, comorb, rec):
    for r, v in itertools.product(range(1, 11), range(1, 11)):
        p = fz.calc_priority(P(r, age, comorb, v, rec))
        if r < 10:
            assert fz.calc_priority(P(r + 1, age, comorb, v, rec)) >= p - 1e-9
        if v < 10:
            assert fz.calc_priority(P(r, age, comorb, v + 1, rec)) >= p - 1e-9


def test_aggravating_factors_raise_priority(fz):
    base = fz.calc_priority(P(risk=7, vital=6, age=40, comorb=0, rec=3))
    worse = fz.calc_priority(P(risk=7, vital=6, age=82, comorb=5, rec=9))
    assert worse > base


@pytest.fixture(scope="module")
def scenario():
    np.random.seed(0)
    icu.random.seed(0)
    patients, beds = icu.make_data()
    fz = icu.FuzzyLogic()
    for p in patients:
        p.priority = fz.calc_priority(p)
    return patients, beds


def test_greedy_baseline_is_valid(scenario):
    patients, beds = scenario
    slots = icu.greedy_baseline(patients, beds)
    assert len(slots) == len(beds) and len({p.id for p in slots}) == len(beds)


def test_ga_assignment_is_valid_and_not_worse_than_greedy(scenario):
    patients, beds = scenario
    greedy = icu.greedy_baseline(patients, beds)
    ga = icu.GA(patients, beds, pop=40, gens=40)
    best = ga.evolve(seed_ind=[p.id for p in greedy] + [p.id for p in patients if p not in greedy],
                     verbose=False)
    assigned = ga.decode(best)
    assert len({p.id for p in assigned}) == len(beds)          # nobody gets two beds
    assert sorted(best) == sorted(p.id for p in patients)      # still a permutation
    assert icu.evaluate(assigned, beds)[0] >= icu.evaluate(greedy, beds)[0]


def test_order_crossover_keeps_permutation():
    icu.random.seed(1)
    p1, p2 = list(range(20)), list(reversed(range(20)))
    for _ in range(50):
        assert sorted(icu.GA.order_crossover(p1, p2)) == p1
