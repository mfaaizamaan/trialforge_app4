"""Adapter: turn almost any tabular health data into the engine's OMOP-style tables.

The researcher says which file plays which role (patients, diagnoses, drug records, visits, deaths, observation
periods) and which column holds what. Nothing is guessed silently: every assumption (for example an observation
period derived from first/last record, dates that did not parse, rows dropped because their patient is unknown)
is returned in a report that is shown to the user and saved with the dataset."""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import REQUIRED, SchemaError

ROLE_COLUMNS: dict[str, list[tuple[str, str, bool]]] = {
    # role -> [(key, label, required)]
    "patients": [("id", "Patient id", True), ("birth_date", "Date of birth", False), ("birth_year", "Year of birth", False),
                 ("sex", "Sex", True), ("race", "Race / ethnicity", False), ("death_date", "Date of death", False)],
    "conditions": [("id", "Patient id", True), ("date", "Diagnosis date", True), ("code", "Diagnosis code", True),
                   ("desc", "Description", False)],
    "drugs": [("id", "Patient id", True), ("date", "Start / dispensing date", True), ("code", "Drug code", True),
              ("desc", "Description", False), ("end_date", "End date", False)],
    "visits": [("id", "Patient id", True), ("date", "Visit date", True), ("type", "Visit type", False),
               ("end_date", "End date", False)],
    "deaths": [("id", "Patient id", True), ("date", "Date of death", True)],
    "observation": [("id", "Patient id", True), ("start", "Observation start", True), ("end", "Observation end", True)],
}
ROLE_TITLES = {"patients": "Patients (one row per person)", "conditions": "Diagnoses", "drugs": "Drug records",
               "visits": "Visits / encounters", "deaths": "Deaths", "observation": "Observation periods"}
REQUIRED_ROLES = ["patients", "drugs"]
HIERARCHY_PRESETS = {"None": [], "ICD-10 style (3, 4, 5 characters)": [3, 4, 5], "ATC style (3, 4, 5 characters)": [3, 4, 5]}
COND_BASE, DRUG_BASE, RACE_BASE, GROUP_BASE = 10_000_000, 20_000_000, 30_000_000, 40_000_000


class AdapterError(Exception):
    def __init__(self, issues: list[str]):
        super().__init__("; ".join(issues))
        self.issues = issues


@dataclass
class RoleMap:
    file: str
    cols: dict[str, str]
    filter_col: str | None = None
    filter_values: list[str] = field(default_factory=list)


@dataclass
class AdapterSpec:
    roles: dict[str, RoleMap]
    dayfirst: bool = False
    female_values: tuple[str, ...] = ("f", "female", "2", "woman", "w")
    male_values: tuple[str, ...] = ("m", "male", "1", "man")
    inpatient_values: tuple[str, ...] = ("inpatient", "ip", "i", "hospital", "admission", "inpatient visit")
    condition_hierarchy: list[int] = field(default_factory=list)
    drug_hierarchy: list[int] = field(default_factory=list)


# ---------------------------------------------------------------- reading files
def read_table(name: str, data: bytes | Path) -> pd.DataFrame:
    raw = data if isinstance(data, (bytes, bytearray)) else Path(data).read_bytes()
    low = name.lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw), dtype=str)
    if low.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw)).astype(str).replace({"None": None, "nan": None})
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", dtype=str, keep_default_na=True)


def suggest_columns(df: pd.DataFrame, role: str) -> dict[str, str]:
    """Best-effort column suggestions from header names. The user always confirms them."""
    hints = {
        "id": ["patient_id", "person_id", "patientid", "pid", "subject_id", "member_id", "mrn", "id"],
        "birth_date": ["birth_date", "dob", "date_of_birth", "birthdate", "birth"],
        "birth_year": ["birth_year", "year_of_birth", "yob"],
        "sex": ["sex", "gender"], "race": ["race", "ethnicity"],
        "death_date": ["death_date", "date_of_death", "dod", "died"],
        "date": ["date", "start_date", "event_date", "service_date", "dispensing_date", "admit_date", "visit_date", "dt"],
        "code": ["code", "icd", "icd10", "atc", "ndc", "drug_code", "diagnosis_code", "dx", "concept_id"],
        "desc": ["description", "desc", "name", "drug_name", "diagnosis", "label", "concept_name"],
        "end_date": ["end_date", "stop_date", "discharge_date"], "type": ["type", "visit_type", "setting", "class", "kind"],
        "start": ["start", "observation_start", "enrol", "enroll", "coverage_start"],
        "end": ["end", "observation_end", "disenrol", "coverage_end"],
    }
    cols = {c.lower().strip(): c for c in df.columns}
    out: dict[str, str] = {}
    for key, _label, _req in ROLE_COLUMNS[role]:
        for h in hints.get(key, []):
            hit = next((orig for low, orig in cols.items() if low == h), None) or \
                next((orig for low, orig in cols.items() if h in low and (key != "id" or "id" in low or low == "id")), None)
            if hit and hit not in out.values():
                out[key] = hit
                break
    return out


# ---------------------------------------------------------------- conversion
def _role_frame(frames: dict[str, pd.DataFrame], rm: RoleMap, role: str, issues: list[str]) -> pd.DataFrame | None:
    if rm.file not in frames:
        issues.append(f"{ROLE_TITLES[role]}: file '{rm.file}' was not provided")
        return None
    df = frames[rm.file]
    if rm.filter_col and rm.filter_values:
        if rm.filter_col not in df.columns:
            issues.append(f"{ROLE_TITLES[role]}: filter column '{rm.filter_col}' not found")
            return None
        vals = {str(v).strip().lower() for v in rm.filter_values}
        df = df[df[rm.filter_col].astype(str).str.strip().str.lower().isin(vals)]
    out = {}
    for key, label, req in ROLE_COLUMNS[role]:
        col = rm.cols.get(key)
        if not col:
            if req and not (role == "patients" and key in ("birth_date", "birth_year")):
                issues.append(f"{ROLE_TITLES[role]}: choose the column for “{label}”")
            continue
        if col not in df.columns:
            issues.append(f"{ROLE_TITLES[role]}: column '{col}' not found in {rm.file}")
            continue
        out[key] = df[col]
    if role == "patients" and "birth_date" not in out and "birth_year" not in out:
        issues.append("Patients: choose a date of birth or a year of birth column")
    return pd.DataFrame(out) if not issues else None


def _dates(s: pd.Series, dayfirst: bool) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")


def convert(frames: dict[str, pd.DataFrame], spec: AdapterSpec) -> tuple[dict[str, pd.DataFrame], dict]:
    """Returns (OMOP-style tables, report). Raises AdapterError listing everything that must be fixed."""
    issues: list[str] = []
    for r in REQUIRED_ROLES:
        if r not in spec.roles:
            issues.append(f"{ROLE_TITLES[r]} is required")
    if "conditions" not in spec.roles and "visits" not in spec.roles:
        issues.append("Provide diagnoses or visits so an outcome can be defined")
    raw: dict[str, pd.DataFrame] = {}
    for role, rm in spec.roles.items():
        before = len(issues)
        sub: list[str] = []
        f = _role_frame(frames, rm, role, sub)
        issues.extend(sub)
        if f is not None and len(issues) == before:
            raw[role] = f
    if issues:
        raise AdapterError(issues)

    rep: dict = {"tables": {}, "date_parse": {}, "dropped": {}, "assumptions": [], "warnings": []}
    # ---- people
    pt = raw["patients"].copy()
    pt["id"] = pt["id"].astype(str).str.strip()
    dup = int(pt["id"].duplicated().sum())
    if dup:
        rep["warnings"].append(f"{dup:,} duplicate patient ids in the patients file; the first row of each was kept.")
        pt = pt.drop_duplicates("id")
    try:
        order = sorted(pt["id"], key=lambda x: (0, int(x)) if re.fullmatch(r"-?\d+", x) else (1, x))
    except Exception:
        order = sorted(pt["id"])
    pmap = {pid: i + 1 for i, pid in enumerate(order)}
    pt["person_id"] = pt["id"].map(pmap)

    def pid_of(df: pd.DataFrame, label: str) -> pd.DataFrame:
        df = df.copy()
        df["person_id"] = df["id"].astype(str).str.strip().map(pmap)
        bad = int(df["person_id"].isna().sum())
        if bad:
            rep["dropped"][label] = bad
            rep["warnings"].append(f"{bad:,} {label} rows were dropped because their patient id is not in the patients file.")
        return df.dropna(subset=["person_id"]).astype({"person_id": int})

    def parse(col: pd.Series, label: str) -> pd.Series:
        d = _dates(col, spec.dayfirst)
        n = int(col.notna().sum())
        bad = int(n - d.notna().sum())
        rep["date_parse"][label] = {"values": n, "unparsed": bad, "pct_unparsed": (bad / n) if n else 0.0}
        if n and bad / n > 0.02:
            rep["warnings"].append(f"{bad / n:.1%} of '{label}' values could not be read as dates and are treated as missing.")
        return d

    if "birth_date" in pt:
        b = parse(pt["birth_date"], "date of birth")
        year, month, day = b.dt.year, b.dt.month, b.dt.day
    else:
        year = pd.to_numeric(pt["birth_year"], errors="coerce")
        month = day = pd.Series(np.nan, index=pt.index)
    fv, mv = set(spec.female_values), set(spec.male_values)
    sx = pt["sex"].astype(str).str.strip().str.lower()
    gender = np.where(sx.isin(fv), 8532, np.where(sx.isin(mv), 8507, 0))
    unk = float((gender == 0).mean())
    if unk > 0.1:
        rep["warnings"].append(f"{unk:.0%} of patients have a sex value that was not recognised as female or male.")
    concepts: list[dict] = [{"concept_id": 8507, "concept_name": "MALE", "domain_id": "Gender", "vocabulary_id": "Gender",
                             "concept_class_id": "Gender", "standard_concept": "S", "concept_code": "M"},
                            {"concept_id": 8532, "concept_name": "FEMALE", "domain_id": "Gender", "vocabulary_id": "Gender",
                             "concept_class_id": "Gender", "standard_concept": "S", "concept_code": "F"},
                            {"concept_id": 9201, "concept_name": "Inpatient Visit", "domain_id": "Visit", "vocabulary_id": "Visit",
                             "concept_class_id": "Visit", "standard_concept": "S", "concept_code": "IP"},
                            {"concept_id": 9202, "concept_name": "Outpatient Visit", "domain_id": "Visit", "vocabulary_id": "Visit",
                             "concept_class_id": "Visit", "standard_concept": "S", "concept_code": "OP"}]
    if "race" in pt:
        vals = sorted(pt["race"].dropna().astype(str).str.strip().unique())
        rmap = {v: RACE_BASE + i for i, v in enumerate(vals)}
        race = pt["race"].astype(str).str.strip().map(rmap).fillna(0).astype(int)
        concepts += [{"concept_id": i, "concept_name": v, "domain_id": "Race", "vocabulary_id": "Source",
                      "concept_class_id": "Race", "standard_concept": "S", "concept_code": v} for v, i in rmap.items()]
    else:
        race = pd.Series(0, index=pt.index)
        rep["assumptions"].append("No race column was mapped; race is recorded as unknown.")
    person = pd.DataFrame({"person_id": pt["person_id"].astype(int).to_numpy(), "gender_concept_id": gender,
                           "year_of_birth": year.to_numpy(), "month_of_birth": month.to_numpy(), "day_of_birth": day.to_numpy(),
                           "race_concept_id": race.to_numpy(), "ethnicity_concept_id": 0}).sort_values("person_id")
    if person["year_of_birth"].isna().mean() > 0.05:
        rep["warnings"].append(f"{person['year_of_birth'].isna().mean():.0%} of patients have no usable birth date or year; "
                               "they will fail the age rule.")

    # ---- coded events
    def coded(role: str, domain: str, base: int, hierarchy: list[int]):
        if role not in raw:
            return pd.DataFrame(columns=["person_id", "cid", "date", "end"]), []
        df = pid_of(raw[role], ROLE_TITLES[role].lower())
        df["code"] = df["code"].astype(str).str.strip().str.upper()
        df = df[df["code"].ne("") & df["code"].ne("NAN")]
        df["date"] = parse(df["date"], f"{ROLE_TITLES[role].lower()} date")
        df["end"] = parse(df["end_date"], f"{ROLE_TITLES[role].lower()} end date") if "end_date" in df else pd.NaT
        desc = (df.dropna(subset=["desc"]).groupby("code")["desc"].agg(lambda x: x.value_counts().index[0])
                if "desc" in df else pd.Series(dtype=str))
        codes = sorted(df["code"].unique())
        cid = {c: base + i for i, c in enumerate(codes)}
        rows = [{"concept_id": cid[c], "concept_name": (str(desc[c]).strip() if c in desc.index else c), "domain_id": domain.title(),
                 "vocabulary_id": "Source", "concept_class_id": "Source code", "standard_concept": "S", "concept_code": c}
                for c in codes]
        anc = []
        if hierarchy:
            norm = {c: c.replace(".", "") for c in codes}
            by_norm = {}
            for c, n in norm.items():
                by_norm.setdefault(n, c)
            gid = GROUP_BASE + (0 if domain == "condition" else 5_000_000)
            made: dict[str, int] = {}
            for c in codes:
                n = norm[c]
                for L in hierarchy:
                    if L < len(n):
                        pfx = n[:L]
                        if pfx in by_norm:
                            a = cid[by_norm[pfx]]
                        else:
                            if pfx not in made:
                                made[pfx] = gid + len(made)
                                rows.append({"concept_id": made[pfx], "concept_name": f"{pfx} (group)", "domain_id": domain.title(),
                                             "vocabulary_id": "Source", "concept_class_id": "Code group", "standard_concept": "S",
                                             "concept_code": pfx})
                            a = made[pfx]
                        anc.append((a, cid[c]))
        out = pd.DataFrame({"person_id": df["person_id"].to_numpy(), "cid": df["code"].map(cid).to_numpy(),
                            "date": df["date"].to_numpy(), "end": df["end"].to_numpy() if "end" in df else pd.NaT})
        rep["tables"][role] = {"rows": int(len(out)), "distinct_codes": len(codes)}
        return out, rows + [("anc", anc)]

    cond, cond_rows = coded("conditions", "condition", COND_BASE, spec.condition_hierarchy)
    drug, drug_rows = coded("drugs", "drug", DRUG_BASE, spec.drug_hierarchy)
    anc_pairs: list[tuple[int, int]] = []
    for lst in (cond_rows, drug_rows):
        for r in lst:
            if isinstance(r, tuple):
                anc_pairs += r[1]
            else:
                concepts.append(r)

    # ---- visits
    if "visits" in raw:
        v = pid_of(raw["visits"], "visit")
        v["date"] = parse(v["date"], "visit date")
        v["end"] = parse(v["end_date"], "visit end date") if "end_date" in v else v["date"]
        ipv = set(spec.inpatient_values)
        t = v["type"].astype(str).str.strip().str.lower() if "type" in v else pd.Series("outpatient", index=v.index)
        v["vc"] = np.where(t.isin(ipv), 9201, 9202)
        if "type" not in v:
            rep["assumptions"].append("No visit type column was mapped; every visit is treated as an outpatient visit.")
        visit = pd.DataFrame({"person_id": v["person_id"].to_numpy(), "visit_concept_id": v["vc"].to_numpy(),
                              "visit_start_date": v["date"].to_numpy(), "visit_end_date": v["end"].to_numpy()})
    else:
        visit = pd.DataFrame(columns=["person_id", "visit_concept_id", "visit_start_date", "visit_end_date"])
        rep["assumptions"].append("No visits were provided, so visit-based covariates and outcomes are unavailable.")
    rep["tables"]["visits"] = {"rows": int(len(visit))}

    # ---- deaths
    dts = []
    if "deaths" in raw:
        d = pid_of(raw["deaths"], "death")
        dts.append(pd.DataFrame({"person_id": d["person_id"], "death_date": parse(d["date"], "death date")}))
    if "death_date" in pt:
        d = pd.DataFrame({"person_id": pt["person_id"].astype(int), "death_date": parse(pt["death_date"], "death date (patients file)")})
        dts.append(d.dropna())
    death = (pd.concat(dts).dropna().sort_values("person_id").drop_duplicates("person_id")
             if dts else pd.DataFrame(columns=["person_id", "death_date"]))

    # ---- observation periods
    if "observation" in raw:
        o = pid_of(raw["observation"], "observation period")
        obs = pd.DataFrame({"person_id": o["person_id"].to_numpy(),
                            "observation_period_start_date": parse(o["start"], "observation start").to_numpy(),
                            "observation_period_end_date": parse(o["end"], "observation end").to_numpy()})
        obs = obs.dropna()
    else:
        parts = [x.rename(columns={"date": "d"})[["person_id", "d"]] for x in (cond, drug) if len(x)]
        if len(visit):
            parts.append(visit.rename(columns={"visit_start_date": "d"})[["person_id", "d"]])
        if len(death):
            parts.append(death.rename(columns={"death_date": "d"}))
        allv = pd.concat(parts).dropna()
        g = allv.groupby("person_id")["d"].agg(["min", "max"])
        obs = pd.DataFrame({"person_id": g.index.astype(int), "observation_period_start_date": g["min"].to_numpy(),
                            "observation_period_end_date": g["max"].to_numpy()})
        obs = obs[obs["person_id"].isin(person["person_id"])]
        rep["assumptions"].append(
            "No observation periods were provided. Each person is assumed to be observed from their first to their last "
            "record of any kind. This is an assumption: people with no records have no observation, and someone with a gap "
            "in care is treated as observed throughout. Prior-observation and follow-up rules depend on it.")
    obs.insert(0, "observation_period_id", np.arange(1, len(obs) + 1))

    # ---- assemble tables
    cdf = pd.DataFrame(concepts).drop_duplicates("concept_id")
    ids = cdf["concept_id"].tolist()
    anc = pd.DataFrame({"ancestor_concept_id": ids + [a for a, _ in anc_pairs],
                        "descendant_concept_id": ids + [d for _, d in anc_pairs],
                        "min_levels_of_separation": [0] * len(ids) + [1] * len(anc_pairs),
                        "max_levels_of_separation": [0] * len(ids) + [1] * len(anc_pairs)})
    condition = pd.DataFrame({"condition_occurrence_id": np.arange(1, len(cond) + 1), "person_id": cond["person_id"].to_numpy(),
                              "condition_concept_id": cond["cid"].to_numpy(), "condition_start_date": cond["date"].to_numpy()})
    drug_t = pd.DataFrame({"drug_exposure_id": np.arange(1, len(drug) + 1), "person_id": drug["person_id"].to_numpy(),
                           "drug_concept_id": drug["cid"].to_numpy(), "drug_exposure_start_date": drug["date"].to_numpy(),
                           "drug_exposure_end_date": drug["end"].to_numpy()})
    visit.insert(0, "visit_occurrence_id", np.arange(1, len(visit) + 1))
    tables = {"person": person, "observation_period": obs, "condition_occurrence": condition, "drug_exposure": drug_t,
              "visit_occurrence": visit, "death": death, "concept": cdf, "concept_ancestor": anc}
    missing = [t for t in REQUIRED if t not in tables]
    if missing:                                              # pragma: no cover - defensive
        raise AdapterError([f"internal: missing table {t}" for t in missing])
    rep["tables"].update({"people": int(len(person)), "observation_periods": int(len(obs)), "deaths": int(len(death))})
    if len(drug_t) == 0:
        raise AdapterError(["No usable drug records after cleaning (check the code and date columns)."])
    return tables, rep


def to_csv_files(tables: dict[str, pd.DataFrame]) -> dict[str, bytes]:
    return {f"{k}.csv": v.to_csv(index=False, date_format="%Y-%m-%d").encode() for k, v in tables.items()}


def import_mapped(name: str, frames: dict[str, pd.DataFrame], spec: AdapterSpec):
    """Convert, validate against the engine's schema, store as a user dataset together with its import report."""
    from . import datasets
    tables, rep = convert(frames, spec)
    info = datasets.import_user_dataset(name, to_csv_files(tables))
    (datasets.dataset_dir(info) / "_import_report.json").write_text(json.dumps(rep, indent=2, default=str))
    return info, rep
