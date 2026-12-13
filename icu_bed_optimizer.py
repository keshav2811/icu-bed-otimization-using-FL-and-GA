# ============================================================================
# ICU BED ASSIGNMENT OPTIMIZATION — Fuzzy Logic + Genetic Algorithm
# Cognitive CodeQuest 2025 (revised)
# ============================================================================
# Fuzzy logic turns each patient's clinical inputs into a 0-100 priority.
# A genetic algorithm then decides WHICH patients get the 40 beds and WHICH
# bed each one gets, trading off priority, ventilator needs, specialty match
# and nurse workload. A greedy baseline is included so the GA's gain is
# measurable rather than assumed.
# ============================================================================

import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

N_PATIENTS = 150
N_BEDS = 40
SPECIALTIES = ["cardiac", "neuro", "respiratory", "general"]


# ----------------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------------

class Patient:
    def __init__(self, pid, risk, age, comorb, vital, rec, need):
        self.id = pid
        self.risk = risk          # 1-10 clinical risk score
        self.age = age            # years
        self.comorb = comorb      # number of comorbidities, 0-5
        self.vital = vital        # 1-10 vital-sign severity
        self.rec = rec            # 1-10 clinician recommendation
        self.need = need          # specialty the patient needs
        self.priority = 0.0

    @property
    def needs_ventilator(self):
        return self.vital >= 7

    @property
    def load(self):
        return (self.risk + self.vital + self.comorb) / 3


class Bed:
    def __init__(self, bid, vent, spec, nurse):
        self.id = bid
        self.ventilator = vent
        self.specialty = spec
        self.nurse_group = nurse


# ----------------------------------------------------------------------------
# Fuzzy logic (Sugeno-style inference)
# ----------------------------------------------------------------------------

class FuzzyLogic:
    """Membership functions + rule base -> priority in [0, 100]."""

    @staticmethod
    def tri(x, a, b, c):
        """Triangle that peaks (=1) at b. Endpoints a and c give 0."""
        if x <= a or x >= c:
            return 1.0 if x == b else 0.0
        return (x - a) / (b - a) if x <= b else (c - x) / (c - b)

    @staticmethod
    def left(x, a, b):
        """Left shoulder: 1 for x <= a, falls to 0 at b."""
        if x <= a:
            return 1.0
        if x >= b:
            return 0.0
        return (b - x) / (b - a)

    @staticmethod
    def right(x, a, b):
        """Right shoulder: 0 for x <= a, rises to 1 at b and STAYS 1 above it.

        The original version used triangles for the top terms, so the most
        extreme inputs (risk 10, vitals 10) got membership 0 and the sickest
        patients ended up with the lowest priority.
        """
        if x <= a:
            return 0.0
        if x >= b:
            return 1.0
        return (x - a) / (b - a)

    def fuzzify(self, p):
        return {
            "risk": {
                "low": self.left(p.risk, 2, 4),
                "medium": self.tri(p.risk, 3, 5, 7),
                "high": self.tri(p.risk, 6, 7.5, 9),
                "critical": self.right(p.risk, 8, 9),
            },
            "age": {
                "young": self.left(p.age, 30, 50),
                "middle": self.tri(p.age, 40, 55, 70),
                "elderly": self.right(p.age, 60, 75),
            },
            "vital": {
                "stable": self.left(p.vital, 3, 5),
                "moderate": self.tri(p.vital, 4, 6, 8),
                "severe": self.right(p.vital, 7, 8),
            },
            "comorb": {
                "none": self.left(p.comorb, 0, 1),
                "few": self.tri(p.comorb, 0, 1.5, 3),
                "multiple": self.right(p.comorb, 2, 3.5),
            },
            "rec": {"strong": self.right(p.rec, 6, 9)},
        }

    def calc_priority(self, p):
        f = self.fuzzify(p)
        r, a, v, c = f["risk"], f["age"], f["vital"], f["comorb"]
        # 1) Base urgency from the two acute signals (Sugeno weighted average).
        #    (firing strength, output priority)
        rules = [
            (min(r["critical"], v["severe"]), 95),
            (min(r["critical"], v["moderate"]), 85),
            (min(r["high"], v["severe"]), 85),
            (min(r["critical"], v["stable"]), 75),
            (min(r["high"], v["moderate"]), 70),
            (min(r["medium"], v["severe"]), 70),
            (min(r["high"], v["stable"]), 55),
            (min(r["medium"], v["moderate"]), 50),
            (min(r["low"], v["severe"]), 50),
            (min(r["medium"], v["stable"]), 35),
            (min(r["low"], v["moderate"]), 30),
            (min(r["low"], v["stable"]), 15),
        ]
        num = sum(w * z for w, z in rules)
        den = sum(w for w, _ in rules)
        base = num / den if den > 0 else 0.0
        # 2) Aggravating factors ADD to urgency. In the original they were
        #    averaged in as alternatives, so an elderly patient with several
        #    comorbidities could score LOWER than a younger, healthier one, and
        #    risk/vitals of 10 fell outside every membership function (score 5).
        bonus = (6 * min(a["elderly"], c["multiple"])
                 + 3 * c["multiple"]
                 + 4 * f["rec"]["strong"])
        return float(np.clip(base + bonus, 0, 100))


# ----------------------------------------------------------------------------
# Fitness shared by GA and baseline
# ----------------------------------------------------------------------------

W_PRIORITY, W_VENT, W_SPEC, W_BALANCE = 1.0, 15.0, 5.0, 40.0


def evaluate(assigned, beds):
    """assigned[i] = Patient in beds[i]. Returns (score, breakdown, workloads)."""
    workloads = {g: 0.0 for g in range(1, 5)}
    prio = vent_ok = vent_missed = spec = 0
    for p, b in zip(assigned, beds):
        prio += p.priority
        workloads[b.nurse_group] += p.load
        if p.needs_ventilator:
            if b.ventilator:
                vent_ok += 1
            else:
                vent_missed += 1
        if b.specialty == p.need:
            spec += 1
    balance = 1 / (1 + np.std(list(workloads.values())))
    score = (W_PRIORITY * prio + W_VENT * (vent_ok - 2 * vent_missed)
             + W_SPEC * spec + W_BALANCE * balance)
    return score, dict(priority=prio, vent_ok=vent_ok, vent_missed=vent_missed,
                       specialty=spec, balance=balance), workloads


# ----------------------------------------------------------------------------
# Genetic algorithm
# ----------------------------------------------------------------------------

class GA:
    """Chromosome = permutation of ALL patient ids; the first N_BEDS genes are
    admitted, gene i goes to bed i. So the GA chooses who is admitted as well
    as where. (The original fixed the top-40 patients up front, which made the
    priority objective a constant the GA could not change.)"""

    def __init__(self, patients, beds, pop=120, gens=300, mut_rt=0.3, elite=2):
        self.by_id = {p.id: p for p in patients}
        self.ids = list(self.by_id)
        self.beds = beds
        self.pop_size, self.gens, self.mut_rt, self.elite = pop, gens, mut_rt, elite
        self.history = []

    def decode(self, ind):
        return [self.by_id[i] for i in ind[: len(self.beds)]]

    def fitness(self, ind):
        return evaluate(self.decode(ind), self.beds)[0]

    def seeded(self, greedy_ids):
        ind = greedy_ids + [i for i in self.ids if i not in set(greedy_ids)]
        return ind

    def random_ind(self):
        ind = self.ids[:]
        random.shuffle(ind)
        return ind

    @staticmethod
    def order_crossover(p1, p2):
        n = len(p1)
        a, b = sorted(random.sample(range(n), 2))
        child = [None] * n
        child[a:b] = p1[a:b]
        used = set(p1[a:b])
        fill = [g for g in p2 if g not in used]
        j = 0
        for i in list(range(0, a)) + list(range(b, n)):
            child[i] = fill[j]
            j += 1
        return child

    def mutate(self, ind):
        k = len(self.beds)
        if random.random() < self.mut_rt:   # swap two beds
            i, j = random.sample(range(k), 2)
            ind[i], ind[j] = ind[j], ind[i]
        if random.random() < self.mut_rt:   # admit a waiting patient instead
            i, j = random.randrange(k), random.randrange(k, len(ind))
            ind[i], ind[j] = ind[j], ind[i]
        return ind

    def tournament(self, pop, fits, k=4):
        best = max(random.sample(range(len(pop)), k), key=lambda i: fits[i])
        return pop[best]

    def evolve(self, seed_ind=None, verbose=True):
        pop = [self.random_ind() for _ in range(self.pop_size)]
        if seed_ind:
            pop[0] = seed_ind[:]
        for gen in range(self.gens):
            fits = [self.fitness(ind) for ind in pop]
            order = np.argsort(fits)[::-1]
            self.history.append(fits[order[0]])
            if verbose and (gen % 50 == 0 or gen == self.gens - 1):
                print(f"  Gen {gen + 1:3d}: best={fits[order[0]]:.1f}  avg={np.mean(fits):.1f}")
            nxt = [pop[i][:] for i in order[: self.elite]]
            while len(nxt) < self.pop_size:
                c = self.order_crossover(self.tournament(pop, fits), self.tournament(pop, fits))
                nxt.append(self.mutate(c))
            pop = nxt
        fits = [self.fitness(ind) for ind in pop]
        return pop[int(np.argmax(fits))]


def greedy_baseline(patients, beds):
    """Admit the top-40 by priority; give ventilator beds to those who need one,
    then match specialty where possible."""
    admitted = sorted(patients, key=lambda p: p.priority, reverse=True)[: len(beds)]
    free = list(range(len(beds)))
    slots = [None] * len(beds)
    for p in sorted(admitted, key=lambda p: (not p.needs_ventilator, -p.priority)):
        def rank(i):
            b = beds[i]
            return ((b.ventilator != p.needs_ventilator), b.specialty != p.need)
        i = min(free, key=rank)
        slots[i] = p
        free.remove(i)
    return slots


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def make_data():
    patients = [
        Patient(i + 1, np.random.randint(1, 11), np.random.randint(18, 90),
                np.random.randint(0, 6), np.random.randint(1, 11),
                np.random.randint(1, 11), random.choice(SPECIALTIES))
        for i in range(N_PATIENTS)
    ]
    beds = [Bed(i + 1, random.choice([True, False]), random.choice(SPECIALTIES), (i % 4) + 1)
            for i in range(N_BEDS)]
    return patients, beds


def summarize(name, assigned, beds):
    score, br, wl = evaluate(assigned, beds)
    need = sum(p.needs_ventilator for p in assigned)
    print(f"{name:<8} score={score:8.1f} | priority={br['priority']:.0f} | "
          f"vent {br['vent_ok']}/{need} | specialty {br['specialty']}/{len(beds)} | "
          f"workload std={np.std(list(wl.values())):.2f}")
    return score, br, wl


if __name__ == "__main__":
    patients, beds = make_data()
    fz = FuzzyLogic()
    for p in patients:
        p.priority = fz.calc_priority(p)

    print("Sanity checks on fuzzy priority:")
    for args in [(10, 50, 1, 10, 5), (9, 50, 1, 9, 5), (8, 50, 1, 8, 5),
                 (5, 50, 1, 5, 5), (1, 50, 1, 1, 5), (8, 80, 4, 8, 5)]:
        print(f"  risk={args[0]:>2} vital={args[3]:>2} age={args[1]} comorb={args[2]} -> "
              f"{fz.calc_priority(Patient(0, *args, 'general')):.1f}")

    greedy = greedy_baseline(patients, beds)
    print("\nRunning GA...")
    ga = GA(patients, beds)
    best = ga.evolve(seed_ind=[p.id for p in greedy] +
                     [p.id for p in patients if p not in greedy])
    ga_assigned = ga.decode(best)

    print("\n=== Baseline vs GA ===")
    g_score, _, _ = summarize("Greedy", greedy, beds)
    s_score, br, wl = summarize("GA", ga_assigned, beds)
    print(f"GA improvement over greedy: {100 * (s_score - g_score) / g_score:+.1f}%")

    df = pd.DataFrame([{
        "Bed": b.id, "Patient": p.id, "Priority": round(p.priority, 1),
        "Risk": p.risk, "Vital": p.vital, "NeedsVent": p.needs_ventilator,
        "Ventilator": b.ventilator, "Need": p.need, "BedSpecialty": b.specialty,
        "Nurse": b.nurse_group,
    } for p, b in zip(ga_assigned, beds)])
    df.to_csv("bed_assignments.csv", index=False)
    print("\nSaved bed_assignments.csv")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ga.history)
    ax[0].axhline(g_score, ls="--", c="r", label="greedy baseline")
    ax[0].set(title="GA convergence", xlabel="generation", ylabel="fitness")
    ax[0].legend()
    pr = sorted(p.priority for p in patients)
    ax[1].hist(pr, bins=20)
    ax[1].axvline(min(p.priority for p in ga_assigned), c="r", ls="--", label="lowest admitted")
    ax[1].set(title="Fuzzy priority (all patients)")
    ax[1].legend()
    ax[2].bar([f"G{g}" for g in wl], list(wl.values()))
    ax[2].set(title="Nurse workload")
    plt.tight_layout()
    plt.savefig("results.png", dpi=110)
    print("Saved results.png")
