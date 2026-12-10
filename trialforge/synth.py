"""Fixed-seed synthetic longitudinal data in the same OMOP subset the engine reads.

Everything is fictional. Four scenarios are programmed on purpose so the checks can be tested:

* null_effect     - no drug effect, no treatment-selection pattern
* confounded      - no drug effect, but healthier patients are steered to Drug A
* flawed_delayed  - no drug effect; Drug B starts much later after diagnosis, and a hospitalization
                    before the planned start cancels initiation (a diagnosis-date design therefore
                    credits Drug B with immortal, event-free time)
* missing_data    - comorbidity and baseline-utilisation fields absent; 12% of diagnosis dates missing
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BASE = np.datetime64("2012-01-01")
ADMIN_END_DAY = int((np.datetime64("2020-12-31") - BASE).astype(int))

CONCEPTS = {
    201826: ("Type 2 diabetes mellitus", "Condition", "SNOMED", "Clinical Finding"),
    316866: ("Hypertensive disorder", "Condition", "SNOMED", "Clinical Finding"),
    46271022: ("Chronic kidney disease", "Condition", "SNOMED", "Clinical Finding"),
    316139: ("Heart failure", "Condition", "SNOMED", "Clinical Finding"),
    433736: ("Obesity", "Condition", "SNOMED", "Clinical Finding"),
    443767: ("Diabetic neuropathy", "Condition", "SNOMED", "Clinical Finding"),
    1503297: ("Metformin", "Drug", "RxNorm", "Ingredient"),
    1596977: ("Insulin", "Drug", "RxNorm", "Ingredient"),
    90000001: ("Fictional Drug A", "Drug", "TrialForge-Fictional", "Ingredient"),
    90000002: ("Fictional Drug B", "Drug", "TrialForge-Fictional", "Ingredient"),
    9201: ("Inpatient Visit", "Visit", "Visit", "Visit"),
    9202: ("Outpatient Visit", "Visit", "Visit", "Visit"),
    8507: ("MALE", "Gender", "Gender", "Gender"),
    8532: ("FEMALE", "Gender", "Gender", "Gender"),
}
COMORBIDITY_IDS = [316866, 46271022, 316139, 433736, 443767]


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    description: str
    selection_strength: float = 0.0   # log-odds shift to Drug B per SD of baseline frailty
    true_rr: float = 1.0              # programmed hazard ratio, Drug A vs B (1.0 = no effect)
    delay_mean_a: float = 45.0        # mean days diagnosis -> initiation
    delay_mean_b: float = 45.0
    drop_comorbidity_and_baseline: bool = False
    null_dx_date_rate: float = 0.0
    hazard_scale: float = 1.0         # multiplies the baseline daily hospitalization hazard
    design: str = "head_to_head"      # "untreated": Drug A versus no treatment, time-varying initiation


SCENARIOS: dict[str, ScenarioConfig] = {
    "null_effect": ScenarioConfig("null_effect", "No programmed drug effect, no selection pattern."),
    "confounded": ScenarioConfig("confounded", "No drug effect; frailer patients are steered to Drug B.",
                                 selection_strength=1.3),
    "flawed_delayed": ScenarioConfig("flawed_delayed",
                                     "No drug effect; Drug B starts ~150 days after diagnosis vs ~10 for A.",
                                     delay_mean_a=10.0, delay_mean_b=150.0, hazard_scale=2.5),
    "missing_data": ScenarioConfig("missing_data",
                                   "Comorbidity + baseline visit fields absent; 12% of T2D dates missing.",
                                   selection_strength=0.6, drop_comorbidity_and_baseline=True,
                                   null_dx_date_rate=0.12),
    "untreated_effect": ScenarioConfig("untreated_effect",
                                      "Drug A vs no treatment. True hazard ratio 0.65 for Drug A. Healthier patients "
                                      "start Drug A sooner, so naive comparisons overstate the benefit.",
                                      selection_strength=1.0, true_rr=0.65, design="untreated"),
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _dates(days: np.ndarray) -> pd.Series:
    return pd.Series(pd.to_datetime(BASE + days.astype("timedelta64[D]")))


def _generate_untreated(cfg: ScenarioConfig, n: int, seed: int) -> dict[str, pd.DataFrame]:
    """Drug A versus no drug. Initiation happens at a random time after diagnosis (never for many people) and
    is faster in healthier patients; hospitalisations recur and the hazard is multiplied by true_rr while on A."""
    rng = np.random.default_rng(seed)
    pid = np.arange(1, n + 1)
    age = np.clip(rng.normal(58, 12, n), 20, 92)
    female = rng.random(n) < 0.5
    race = rng.choice([8527, 8516, 8515, 0], p=[0.62, 0.20, 0.12, 0.06], size=n)
    htn = rng.random(n) < _sigmoid(-0.2 + 0.045 * (age - 58))
    ckd = rng.random(n) < _sigmoid(-2.2 + 0.04 * (age - 58))
    hf = rng.random(n) < _sigmoid(-2.6 + 0.04 * (age - 58) + 0.5 * ckd)
    obese = rng.random(n) < 0.35
    neuro = rng.random(n) < 0.15
    raw = 0.035 * (age - 58) + 0.5 * htn + 0.8 * ckd + 1.0 * hf + 0.3 * obese + 0.4 * neuro + rng.normal(0, 0.3, n)
    zs = (raw - raw.mean()) / raw.std()
    dx_day = rng.integers(0, 3000, n)
    obs_start = dx_day - rng.integers(400, 1500, n)
    lost = rng.random(n) < 0.15
    obs_end = np.where(lost, np.minimum(dx_day + rng.integers(200, 1500, n), ADMIN_END_DAY), ADMIN_END_DAY)
    t_init = rng.exponential(450.0 * np.exp(cfg.selection_strength * zs))        # days after diagnosis
    init_day = dx_day + np.round(t_init).astype(int)
    initiates = init_day < obs_end - 1
    lam0 = 0.0005 * cfg.hazard_scale * np.exp(0.55 * zs)
    # recurrent hospitalisations as a piecewise-constant hazard process (rate changes at initiation)
    ev_rows = []
    t = (obs_start - dx_day).astype(float)           # the hospitalisation process runs over the whole observation period
    alive = np.ones(n, dtype=bool)
    for _ in range(9):
        on = initiates & (t >= t_init)
        rate = np.where(on, lam0 * cfg.true_rr, lam0)
        nxt = t + rng.exponential(1 / rate)
        cross = initiates & (t < t_init) & (nxt > t_init)          # regime changes before the next event
        nxt = np.where(cross, t_init + rng.exponential(1 / (lam0 * cfg.true_rr)), nxt)
        day = dx_day + np.floor(nxt).astype(int)
        ok = alive & (day <= obs_end) & (day >= obs_start)
        ev_rows.append(pd.DataFrame({"person_id": pid[ok], "visit_concept_id": 9201, "day": day[ok]}))
        alive &= ok
        t = nxt
    birth_day = dx_day - np.round(age * 365.25).astype(int)
    birth = _dates(birth_day)
    person = pd.DataFrame({"person_id": pid, "gender_concept_id": np.where(female, 8532, 8507),
                           "year_of_birth": birth.dt.year, "month_of_birth": birth.dt.month,
                           "day_of_birth": birth.dt.day, "race_concept_id": race, "ethnicity_concept_id": 0})
    observation_period = pd.DataFrame({"observation_period_id": pid, "person_id": pid,
                                       "observation_period_start_date": _dates(obs_start),
                                       "observation_period_end_date": _dates(obs_end)})
    die = rng.random(n) < 0.03
    death_day = dx_day + rng.integers(100, 1500, n)
    died = die & (death_day <= obs_end)
    death = pd.DataFrame({"person_id": pid[died], "death_date": _dates(death_day[died])})
    cond = [pd.DataFrame({"person_id": pid, "condition_concept_id": 201826, "condition_start_date": _dates(dx_day)})]
    for cid, flag in zip(COMORBIDITY_IDS, [htn, ckd, hf, obese, neuro]):
        off = rng.integers(30, 380, n)
        cond.append(pd.DataFrame({"person_id": pid[flag], "condition_concept_id": cid,
                                  "condition_start_date": _dates((dx_day - off)[flag])}))
    condition = pd.concat(cond, ignore_index=True).sort_values(["person_id", "condition_start_date", "condition_concept_id"]).reset_index(drop=True)
    condition.insert(0, "condition_occurrence_id", np.arange(1, len(condition) + 1))
    rows = [pd.DataFrame({"person_id": pid[initiates], "drug_concept_id": 90000001, "day": init_day[initiates]})]
    n_ref = rng.integers(0, 8, n)
    for k in range(1, 8):
        m = initiates & (n_ref >= k) & (init_day + 30 * k <= obs_end)
        rows.append(pd.DataFrame({"person_id": pid[m], "drug_concept_id": 90000001, "day": (init_day + 30 * k)[m]}))
    met = rng.random(n) < 0.65
    ins = rng.random(n) < _sigmoid(-2.2 + 0.8 * zs)
    for cid, flag in ((1503297, met), (1596977, ins)):
        off = rng.integers(1, 300, n)
        rows.append(pd.DataFrame({"person_id": pid[flag], "drug_concept_id": cid, "day": (dx_day - off)[flag]}))
    d = pd.concat(rows, ignore_index=True).sort_values(["person_id", "day", "drug_concept_id"])
    drug = pd.DataFrame({"person_id": d["person_id"].to_numpy(), "drug_concept_id": d["drug_concept_id"].to_numpy(),
                         "drug_exposure_start_date": _dates(d["day"].to_numpy()),
                         "drug_exposure_end_date": _dates(d["day"].to_numpy() + 30), "days_supply": 30}).reset_index(drop=True)
    drug.insert(0, "drug_exposure_id", np.arange(1, len(drug) + 1))
    v = list(ev_rows)
    span = (obs_end - obs_start).clip(1)
    po = rng.poisson(np.clip(3.5 + 1.2 * np.maximum(zs, -1), 0.5, None) / 365.0 * span)
    v.append(pd.DataFrame({"person_id": np.repeat(pid, po), "visit_concept_id": 9202,
                           "day": np.repeat(obs_start, po) + (rng.random(po.sum()) * np.repeat(span, po)).astype(int)}))
    visit_days = pd.concat(v, ignore_index=True).sort_values(["person_id", "day", "visit_concept_id"]).reset_index(drop=True)
    visit = pd.DataFrame({"visit_occurrence_id": np.arange(1, len(visit_days) + 1),
                          "person_id": visit_days["person_id"].to_numpy(),
                          "visit_concept_id": visit_days["visit_concept_id"].to_numpy(),
                          "visit_start_date": _dates(visit_days["day"].to_numpy()),
                          "visit_end_date": _dates(visit_days["day"].to_numpy())})
    cids = list(CONCEPTS)
    concept = pd.DataFrame({"concept_id": cids, "concept_name": [CONCEPTS[c][0] for c in cids],
                            "domain_id": [CONCEPTS[c][1] for c in cids], "vocabulary_id": [CONCEPTS[c][2] for c in cids],
                            "concept_class_id": [CONCEPTS[c][3] for c in cids], "standard_concept": "S",
                            "concept_code": [str(c) for c in cids]})
    ancestor = pd.DataFrame({"ancestor_concept_id": cids, "descendant_concept_id": cids,
                             "min_levels_of_separation": 0, "max_levels_of_separation": 0})
    return {"person": person, "observation_period": observation_period, "condition_occurrence": condition,
            "drug_exposure": drug, "visit_occurrence": visit, "death": death, "concept": concept,
            "concept_ancestor": ancestor}


def generate(scenario: str, n_patients: int = 3000, seed: int = 42) -> dict[str, pd.DataFrame]:
    cfg = SCENARIOS[scenario]
    if cfg.design == "untreated":
        return _generate_untreated(cfg, n_patients, seed)
    rng = np.random.default_rng(seed)
    n = n_patients
    pid = np.arange(1, n + 1)

    # ---- who they are ---------------------------------------------------
    age = np.clip(rng.normal(58, 12, n), 20, 92)
    minor = rng.random(n) < 0.02                       # a few under-18s so the age rule has work to do
    age[minor] = rng.uniform(12, 17.9, minor.sum())
    female = rng.random(n) < 0.5
    race = rng.choice([8527, 8516, 8515, 0], p=[0.62, 0.20, 0.12, 0.06], size=n)
    htn = rng.random(n) < _sigmoid(-0.2 + 0.045 * (age - 58))
    ckd = rng.random(n) < _sigmoid(-2.2 + 0.04 * (age - 58))
    hf = rng.random(n) < _sigmoid(-2.6 + 0.04 * (age - 58) + 0.5 * ckd)
    obese = rng.random(n) < 0.35
    neuro = rng.random(n) < 0.15
    raw = 0.035 * (age - 58) + 0.5 * htn + 0.8 * ckd + 1.0 * hf + 0.3 * obese + 0.4 * neuro \
        + rng.normal(0, 0.3, n)
    zs = (raw - raw.mean()) / raw.std()                # baseline frailty (standardised)

    # ---- treatment selection -------------------------------------------
    is_a = rng.random(n) < _sigmoid(0.3 - cfg.selection_strength * zs)

    # ---- timeline (days since 2012-01-01) ------------------------------
    dx_day = rng.integers(0, 3000, n)
    obs_start = dx_day - rng.integers(400, 1500, n)
    delay = np.where(is_a, rng.exponential(cfg.delay_mean_a, n),
                     rng.exponential(cfg.delay_mean_b, n)).round().astype(int)
    index_day = dx_day + delay

    lam0 = 0.00045 * cfg.hazard_scale * np.exp(0.55 * zs)                 # daily hospitalization hazard (annual ~15%)
    t_pre = rng.exponential(1 / lam0)                  # days after diagnosis, before any drug
    initiates = (t_pre >= delay) & (index_day < ADMIN_END_DAY)
    lam_post = lam0 * np.where(is_a, cfg.true_rr, 1.0)
    t_post = rng.exponential(1 / lam_post)

    lost = rng.random(n) < 0.12
    obs_end = np.where(lost, np.minimum(index_day + rng.integers(30, 365, n), ADMIN_END_DAY), ADMIN_END_DAY)
    die = rng.random(n) < 0.02
    death_day = index_day + rng.integers(20, 700, n)
    died = die & (death_day <= obs_end) & initiates
    obs_end = np.where(died, death_day, obs_end)

    # ---- tables ---------------------------------------------------------
    birth_day = dx_day - np.round(age * 365.25).astype(int)
    birth = _dates(birth_day)
    person = pd.DataFrame({
        "person_id": pid, "gender_concept_id": np.where(female, 8532, 8507),
        "year_of_birth": birth.dt.year, "month_of_birth": birth.dt.month, "day_of_birth": birth.dt.day,
        "race_concept_id": race, "ethnicity_concept_id": 0})
    observation_period = pd.DataFrame({
        "observation_period_id": pid, "person_id": pid,
        "observation_period_start_date": _dates(obs_start), "observation_period_end_date": _dates(obs_end)})
    death = pd.DataFrame({"person_id": pid[died], "death_date": _dates(death_day[died])})

    # conditions
    cond = [pd.DataFrame({"person_id": pid, "condition_concept_id": 201826,
                          "condition_start_date": _dates(dx_day)})]
    if not cfg.drop_comorbidity_and_baseline:
        for cid, flag in zip(COMORBIDITY_IDS, [htn, ckd, hf, obese, neuro]):
            off = rng.integers(30, 380, n)
            cond.append(pd.DataFrame({"person_id": pid[flag], "condition_concept_id": cid,
                                      "condition_start_date": _dates((dx_day - off)[flag])}))
    condition = pd.concat(cond, ignore_index=True)
    if cfg.null_dx_date_rate > 0:
        is_dx = condition["condition_concept_id"] == 201826
        hide = is_dx & (rng.random(len(condition)) < cfg.null_dx_date_rate)
        condition.loc[hide, "condition_start_date"] = pd.NaT
    condition = condition.sort_values(["person_id", "condition_start_date", "condition_concept_id"],
                                      na_position="first").reset_index(drop=True)
    condition.insert(0, "condition_occurrence_id", np.arange(1, len(condition) + 1))

    # drugs: initiation + refills, plus background metformin / insulin
    rows = []
    drug_id = np.where(is_a, 90000001, 90000002)
    ini = initiates
    rows.append(pd.DataFrame({"person_id": pid[ini], "drug_concept_id": drug_id[ini],
                              "day": index_day[ini]}))
    n_ref = rng.integers(0, 6, n)
    for k in range(1, 6):
        m = ini & (n_ref >= k) & (index_day + 30 * k <= obs_end)
        rows.append(pd.DataFrame({"person_id": pid[m], "drug_concept_id": drug_id[m],
                                  "day": (index_day + 30 * k)[m]}))
    met = rng.random(n) < 0.65
    ins = rng.random(n) < _sigmoid(-2.2 + 0.8 * zs)
    for cid, flag in ((1503297, met), (1596977, ins)):
        off = rng.integers(1, 300, n)
        rows.append(pd.DataFrame({"person_id": pid[flag], "drug_concept_id": cid,
                                  "day": (dx_day - off)[flag]}))
    d = pd.concat(rows, ignore_index=True).sort_values(["person_id", "day", "drug_concept_id"])
    drug = pd.DataFrame({"person_id": d["person_id"].to_numpy(), "drug_concept_id": d["drug_concept_id"].to_numpy(),
                         "drug_exposure_start_date": _dates(d["day"].to_numpy()),
                         "drug_exposure_end_date": _dates(d["day"].to_numpy() + 30),
                         "days_supply": 30}).reset_index(drop=True)
    drug.insert(0, "drug_exposure_id", np.arange(1, len(drug) + 1))

    # visits
    v = []
    ph = np.minimum(rng.poisson(np.exp(-1.3 + 0.55 * zs)), 4)
    po = rng.poisson(np.clip(3.5 + 1.2 * np.maximum(zs, -1), 0.5, None))
    pid_rep = np.repeat(pid, ph)
    v.append(pd.DataFrame({"person_id": pid_rep, "visit_concept_id": 9201,
                           "day": np.repeat(dx_day, ph) - rng.integers(1, 360, ph.sum())}))
    pid_rep = np.repeat(pid, po)
    v.append(pd.DataFrame({"person_id": pid_rep, "visit_concept_id": 9202,
                           "day": np.repeat(index_day, po) - rng.integers(1, 365, po.sum())}))
    pre = (t_pre < delay) & (dx_day + np.floor(t_pre) <= ADMIN_END_DAY)   # hospitalised before planned start
    v.append(pd.DataFrame({"person_id": pid[pre], "visit_concept_id": 9201,
                           "day": (dx_day + np.floor(t_pre).astype(int))[pre]}))
    ev = initiates & (index_day + np.floor(t_post) <= obs_end)            # hospitalization after initiation
    ev_day = (index_day + np.maximum(np.floor(t_post).astype(int), 1))
    ev = ev & (ev_day <= obs_end)
    v.append(pd.DataFrame({"person_id": pid[ev], "visit_concept_id": 9201, "day": ev_day[ev]}))
    n_out = np.where(initiates, rng.poisson(2.0, n), 0)
    rep = np.repeat(pid, n_out)
    out_day = np.repeat(index_day, n_out) + rng.integers(1, 300, n_out.sum())
    keep_end = np.repeat(obs_end, n_out)
    v.append(pd.DataFrame({"person_id": rep, "visit_concept_id": 9202, "day": out_day})[out_day <= keep_end])
    visit_days = pd.concat(v, ignore_index=True)
    if cfg.drop_comorbidity_and_baseline:      # baseline history was never captured
        idx_map = pd.Series(index_day, index=pid)
        visit_days = visit_days[visit_days["day"].to_numpy() >= idx_map.loc[visit_days["person_id"]].to_numpy()]
    visit_days = visit_days.sort_values(["person_id", "day", "visit_concept_id"]).reset_index(drop=True)
    visit = pd.DataFrame({"visit_occurrence_id": np.arange(1, len(visit_days) + 1),
                          "person_id": visit_days["person_id"].to_numpy(),
                          "visit_concept_id": visit_days["visit_concept_id"].to_numpy(),
                          "visit_start_date": _dates(visit_days["day"].to_numpy()),
                          "visit_end_date": _dates(visit_days["day"].to_numpy())})

    # vocabulary
    drop = set(COMORBIDITY_IDS) if cfg.drop_comorbidity_and_baseline else set()
    cids = [c for c in CONCEPTS if c not in drop]
    concept = pd.DataFrame({
        "concept_id": cids, "concept_name": [CONCEPTS[c][0] for c in cids],
        "domain_id": [CONCEPTS[c][1] for c in cids], "vocabulary_id": [CONCEPTS[c][2] for c in cids],
        "concept_class_id": [CONCEPTS[c][3] for c in cids], "standard_concept": "S",
        "concept_code": [str(c) for c in cids]})
    ancestor = pd.DataFrame({"ancestor_concept_id": cids, "descendant_concept_id": cids,
                             "min_levels_of_separation": 0, "max_levels_of_separation": 0})
    return {"person": person, "observation_period": observation_period, "condition_occurrence": condition,
            "drug_exposure": drug, "visit_occurrence": visit, "death": death, "concept": concept,
            "concept_ancestor": ancestor}


DICTIONARY = """# Synthetic data dictionary

All records are **fictional** and generated with a fixed random seed. Tables follow a small subset of
the OMOP Common Data Model so the same pipeline can read OHDSI Eunomia and these files.

| Table | Key fields | Purpose |
|---|---|---|
| person | person_id, gender_concept_id, year/month/day_of_birth, race_concept_id | age eligibility, demographics |
| observation_period | person_id, start/end date | look-back coverage and follow-up censoring |
| condition_occurrence | person_id, condition_concept_id, condition_start_date | diagnoses and comorbidities |
| drug_exposure | person_id, drug_concept_id, drug_exposure_start_date | incident exposure, washout, time zero |
| visit_occurrence | person_id, visit_concept_id (9201 inpatient, 9202 outpatient), visit_start_date | utilisation, hospitalization outcome |
| death | person_id, death_date | censoring |
| concept / concept_ancestor | vocabulary | concept names and descendants |

Fictional Drug A = concept 90000001, Fictional Drug B = concept 90000002.
Type 2 diabetes = 201826. Hospitalization = inpatient visit 9201.

## Scenario: {name}
{description}

Parameters: `{params}`

## Assumptions
* Baseline frailty drives hospitalization risk (daily hazard 0.00045 x scenario hazard scale x exp(0.55 x frailty); about 15% annual risk at scale 1).
* The programmed Drug A vs B hazard ratio is `true_rr` (1.0 = no effect in every shipped scenario).
* Initiation happens `delay` days after diagnosis; a hospitalization before the planned start cancels initiation.
* About 12% of patients are lost to follow-up, 2% die, administrative data end is 2020-12-31.
* About 2% of people are under 18, so the age rule has something to exclude.
"""


def generate_to_disk(scenario: str, out_dir: Path, n_patients: int | None = None, seed: int = 42) -> dict:
    if n_patients is None:
        n_patients = 6000 if SCENARIOS[scenario].design == "untreated" else 3000
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = generate(scenario, n_patients, seed)
    counts = {}
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        counts[name] = int(len(df))
    cfg = SCENARIOS[scenario]
    (out_dir / "data_dictionary.md").write_text(DICTIONARY.format(
        name=cfg.name, description=cfg.description, params=json.dumps(asdict(cfg))))
    log = {"scenario": scenario, "seed": seed, "n_patients": n_patients, "config": asdict(cfg),
           "row_counts": counts, "synthetic": True}
    (out_dir / "generation_log.json").write_text(json.dumps(log, indent=2))
    return log
