# ICU Bed Optimization using Fuzzy Logic and a Genetic Algorithm

Built for **Cognitive CodeQuest 2025**. 150 patients compete for 40 ICU beds:

1. **Fuzzy logic** turns each patient's risk score, vital-sign severity, age, comorbidities and clinician recommendation into an admission **priority (0–100)**.
2. A **genetic algorithm** decides **who is admitted and which bed each patient gets**, balancing priority, ventilator needs, bed specialty and nurse workload.
3. A **greedy baseline** (top-40 by priority, ventilator beds first) is reported next to the GA so its gain is measured, not assumed.

## Run

```bash
pip install numpy pandas matplotlib
python icu_bed_optimizer.py        # or open ICU_BED__ASSIGNMENT.ipynb
```

Outputs `bed_assignments.csv` and `results.png` (GA convergence, priority distribution, nurse workload).

## Results (seed 42, synthetic data)

| | Greedy baseline | Genetic algorithm |
|---|---|---|
| Ventilator needs met | 20 / 20 | 21 / 21 |
| Specialty matches | 35 / 40 | 38 / 40 |
| Nurse-workload std (units) | 2.34 | **0.17** |
| Fitness | 4030.7 | **4076.3** (+1.1%) |

**Insight:** once the fuzzy priorities are right, a simple greedy rule already gets the admissions almost right. The GA's real value is the secondary objectives: it evens out nurse workload almost completely and improves specialty matching without giving up ventilator coverage.

## Bugs fixed in this revision

| Problem | Effect | Fix |
|---|---|---|
| Top fuzzy terms (`critical`, `severe`, `elderly`, `multiple`) were triangles that end at the maximum value | Risk = 10 or vitals = 10 had membership **0**. The sickest possible patient scored **5/100**, the same as the healthiest | Right-shoulder membership functions |
| Rule outputs were averaged as alternatives | An extra weak rule lowered the score, so risk 9 / vitals 9 ranked below risk 8 | Sugeno weighted average for urgency; age, comorbidities and recommendation **add** to it. A grid test (2,700 cases) confirms priority never falls as risk or vitals rise |
| The GA only reordered a fixed top-40 | The priority objective was a constant the GA couldn't change | Chromosome = permutation of all 150 patients; the first 40 are admitted |
| Bed specialty was generated but never used | — | Specialty match is now part of fitness |
| Fitness looked patients up with a linear search | Slow | Dictionary lookup |

## Limitations

The patient data is synthetic, and the fitness weights (`W_PRIORITY`, `W_VENT`, `W_SPEC`, `W_BALANCE`) are set by hand. A real deployment would calibrate them with clinicians and re-optimise as beds free up over time.

## Files

- `icu_bed_optimizer.py`: full implementation (fuzzy system, GA, greedy baseline, plots)
- `ICU_BED__ASSIGNMENT.ipynb`: the same code as a notebook, with commentary and outputs
- `Presentation.pptx`: competition presentation
