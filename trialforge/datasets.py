"""Dataset registry, loading into DuckDB and schema validation.

All datasets are exposed to the engine through one small OMOP CDM subset, so the same pipeline
runs on OHDSI Eunomia and on the synthetic scenarios.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import duckdb

from .config import DATA_DIR

# table -> required columns (the engine never maps to a column that is not here)
REQUIRED: dict[str, list[str]] = {
    "person": ["person_id", "gender_concept_id", "year_of_birth", "race_concept_id"],
    "observation_period": ["person_id", "observation_period_start_date", "observation_period_end_date"],
    "condition_occurrence": ["person_id", "condition_concept_id", "condition_start_date"],
    "drug_exposure": ["person_id", "drug_concept_id", "drug_exposure_start_date"],
    "visit_occurrence": ["person_id", "visit_concept_id", "visit_start_date"],
    "death": ["person_id", "death_date"],
    "concept": ["concept_id", "concept_name", "domain_id", "concept_class_id"],
    "concept_ancestor": ["ancestor_concept_id", "descendant_concept_id"],
}
OPTIONAL = {"person": ["month_of_birth", "day_of_birth"]}
DATE_COLUMNS = {
    "observation_period": ["observation_period_start_date", "observation_period_end_date"],
    "condition_occurrence": ["condition_start_date"],
    "drug_exposure": ["drug_exposure_start_date", "drug_exposure_end_date"],
    "visit_occurrence": ["visit_start_date", "visit_end_date"],
    "death": ["death_date"],
}
EUNOMIA_URL = ("https://raw.githubusercontent.com/OHDSI/EunomiaDatasets/main/datasets/"
               "GiBleed/GiBleed_5.3.zip")
# columns kept when slimming Eunomia (all lower-cased)
EUNOMIA_KEEP = {
    "person": ["person_id", "gender_concept_id", "year_of_birth", "month_of_birth", "day_of_birth",
               "race_concept_id", "ethnicity_concept_id"],
    "observation_period": ["observation_period_id", "person_id", "observation_period_start_date",
                           "observation_period_end_date"],
    "condition_occurrence": ["condition_occurrence_id", "person_id", "condition_concept_id",
                             "condition_start_date", "condition_end_date", "visit_occurrence_id"],
    "drug_exposure": ["drug_exposure_id", "person_id", "drug_concept_id", "drug_exposure_start_date",
                      "drug_exposure_end_date", "days_supply", "visit_occurrence_id"],
    "visit_occurrence": ["visit_occurrence_id", "person_id", "visit_concept_id", "visit_start_date",
                         "visit_end_date"],
    "death": ["person_id", "death_date"],
    "concept": ["concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_class_id",
                "standard_concept", "concept_code"],
    "concept_ancestor": ["ancestor_concept_id", "descendant_concept_id", "min_levels_of_separation",
                         "max_levels_of_separation"],
}


class SchemaError(Exception):
    def __init__(self, issues: list[str]):
        super().__init__("; ".join(issues))
        self.issues = issues


class DatasetUnavailable(Exception):
    pass


@dataclass(frozen=True)
class DatasetInfo:
    id: str
    name: str
    kind: str                 # "eunomia" | "synthetic"
    description: str
    template_id: str
    scenario: str | None = None
    synthetic: bool = True    # everything shipped here is synthetic / sample data


REGISTRY: dict[str, DatasetInfo] = {d.id: d for d in [
    DatasetInfo("eunomia_gibleed", "OHDSI Eunomia GiBleed (OMOP CDM, 2,694 patients)", "eunomia",
                "Public OMOP sample: NSAIDs, osteoarthritis and GI bleeding. Real vocabulary, synthetic patients.",
                "nsaid_gi_bleed"),
    DatasetInfo("synth_null", "Synthetic T2D, null effect", "synthetic",
                "Fictional Drug A vs B. No programmed effect and no treatment-selection pattern.",
                "t2d_hospitalization", "null_effect"),
    DatasetInfo("synth_confounded", "Synthetic T2D, confounded", "synthetic",
                "No programmed effect, but healthier patients are steered to Drug A, so raw comparisons mislead.",
                "t2d_hospitalization", "confounded"),
    DatasetInfo("synth_delayed", "Synthetic T2D, delayed treatment (timing trap)", "synthetic",
                "No programmed effect; Drug B starts much later after diagnosis. A diagnosis-date design "
                "creates immortal time.", "t2d_hospitalization", "flawed_delayed"),
    DatasetInfo("synth_untreated", "Synthetic T2D, drug vs no drug", "synthetic",
                "Fictional Drug A against no treatment. True hazard ratio 0.65. Healthier patients start the drug sooner.",
                "t2d_untreated", "untreated_effect"),
    DatasetInfo("synth_missing", "Synthetic T2D, missing fields", "synthetic",
                "Comorbidity and baseline utilisation fields absent and 12% of diagnosis dates missing. "
                "Tests refusal to overstate feasibility.", "t2d_hospitalization", "missing_data"),
]}


USER_PREFIX = "user_"
TABLE_ALIASES = {t: t for t in REQUIRED}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "data"


def user_datasets() -> dict[str, DatasetInfo]:
    """Datasets the user loaded (folders data/user_*), newest first."""
    out = {}
    if not DATA_DIR.exists():
        return out
    for d in sorted(DATA_DIR.glob(USER_PREFIX + "*"), key=lambda x: x.stat().st_mtime, reverse=True):
        if d.is_dir() and all((d / f"{t}.csv").exists() for t in REQUIRED):
            nm = (d / "_name.txt").read_text().strip() if (d / "_name.txt").exists() else d.name[len(USER_PREFIX):]
            out[d.name] = DatasetInfo(d.name, nm, "user", "Your own OMOP CDM data, loaded on this machine.", "",
                                      None, False)
    return out


def all_datasets() -> dict[str, DatasetInfo]:
    return {**user_datasets(), **REGISTRY}


def resolve(dataset_id: str) -> DatasetInfo:
    if dataset_id in REGISTRY:
        return REGISTRY[dataset_id]
    users = user_datasets()
    if dataset_id in users:
        return users[dataset_id]
    raise KeyError(f"unknown dataset '{dataset_id}'")


def match_table(filename: str) -> str | None:
    stem = Path(filename).name.lower()
    stem = re.sub(r"\.(csv|tsv|txt|gz)+$", "", stem)
    return stem if stem in REQUIRED else None


def import_user_dataset(name: str, files: dict[str, bytes | Path]) -> DatasetInfo:
    """Import OMOP table files (csv/tsv, any header case) into data/user_<name>, validate, or roll back.

    `files` maps a file name (e.g. DRUG_EXPOSURE.csv) to its bytes or a path. Raises SchemaError."""
    tables = {}
    for fname, src in files.items():
        t = match_table(fname)
        if t:
            tables[t] = src
    missing = [t for t in REQUIRED if t not in tables]
    if missing:
        raise SchemaError([f"missing table file: {t}.csv" for t in missing])
    dest = DATA_DIR / (USER_PREFIX + _slug(name))
    tmp = DATA_DIR / ("_import_" + _slug(name))
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        con = duckdb.connect()
        for t, src in tables.items():
            raw = tmp / f"_raw_{t}"
            if isinstance(src, (bytes, bytearray)):
                raw.write_bytes(src)
            else:
                shutil.copyfile(src, raw)
            con.execute(f"copy (select * from read_csv('{raw}', header=true, sample_size=-1, normalize_names=true, "
                        f"ignore_errors=false)) to '{tmp / (t + '.csv')}' (header, delimiter ',')")
            raw.unlink()
        (tmp / "_name.txt").write_text(name.strip())
        probe = DatasetInfo(tmp.name, name, "user", "", "", None, False)
        c = connect(probe)          # validates tables and required columns, raises SchemaError
        c.close()
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return user_datasets()[dest.name]


def dataset_dir(info: DatasetInfo) -> Path:
    return DATA_DIR / info.id


def is_available(info: DatasetInfo) -> bool:
    d = dataset_dir(info)
    return all((d / f"{t}.csv").exists() for t in REQUIRED)


def ensure(info: DatasetInfo, seed: int = 42, allow_download: bool = False) -> Path:
    """Make sure the dataset exists on disk. Synthetic data is generated; Eunomia is downloaded."""
    if is_available(info):
        return dataset_dir(info)
    if info.kind == "synthetic":
        from .synth import generate_to_disk
        generate_to_disk(info.scenario, dataset_dir(info), seed=seed)
        return dataset_dir(info)
    if allow_download:
        fetch_eunomia()
        return dataset_dir(info)
    raise DatasetUnavailable(
        f"{info.name} is not on disk yet. Run `python -m trialforge fetch-eunomia` "
        f"(one public download from GitHub) or use the download button in the app.")


def fetch_eunomia(dest: Path | None = None) -> Path:
    """Download OHDSI Eunomia GiBleed (public sample data) and slim it into data/eunomia_gibleed."""
    info = REGISTRY["eunomia_gibleed"]
    out = dest or dataset_dir(info)
    cache = DATA_DIR / "_downloads"
    cache.mkdir(parents=True, exist_ok=True)
    zpath = cache / "GiBleed_5.3.zip"
    if not zpath.exists() or zpath.stat().st_size < 1_000_000:
        req = urllib.request.Request(EUNOMIA_URL, headers={"User-Agent": "trialforge"})
        with urllib.request.urlopen(req, timeout=120) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
    raw = cache / "GiBleed_5.3"
    if not raw.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(cache)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for table, keep in EUNOMIA_KEEP.items():
        src = next(raw.glob(f"{table.upper()}.csv"))
        con.execute(f"create or replace table t as select * from read_csv_auto('{src}', header=true, sample_size=-1)")
        cols = {r[0].lower(): r[0] for r in con.execute("describe t").fetchall()}
        sel = ", ".join(f'"{cols[c]}" as {c}' for c in keep if c in cols)
        con.execute(f"copy (select {sel} from t) to '{out / (table + '.csv')}' (header, delimiter ',')")
    return out


def connect(info: DatasetInfo) -> duckdb.DuckDBPyConnection:
    """Load a dataset into an in-memory DuckDB, validating schema. Never silently maps columns."""
    d = dataset_dir(info)
    con = duckdb.connect()
    issues: list[str] = []
    for table, req in REQUIRED.items():
        f = d / f"{table}.csv"
        if not f.exists():
            issues.append(f"missing table file: {table}.csv")
            continue
        con.execute(f"create table {table} as select * from read_csv_auto('{f}', header=true, sample_size=-1)")
        cols = {r[0] for r in con.execute(f"describe {table}").fetchall()}
        missing = [c for c in req if c not in cols]
        if missing:
            issues.append(f"table '{table}' is missing required column(s): {', '.join(missing)}")
    if issues:
        raise SchemaError(issues)
    for table, cols in DATE_COLUMNS.items():
        have = {r[0]: r[1] for r in con.execute(f"describe {table}").fetchall()}
        for c in cols:
            if c in have and have[c] != "DATE":
                con.execute(f"alter table {table} alter {c} type date using try_cast({c} as date)")
    return con


def fingerprint(info: DatasetInfo) -> str:
    """sha256 over every table file (name + bytes), so a result is tied to its exact data."""
    h = hashlib.sha256()
    d = dataset_dir(info)
    for t in sorted(REQUIRED):
        f = d / f"{t}.csv"
        h.update(t.encode())
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()


def table_summary(con: duckdb.DuckDBPyConnection) -> list[dict]:
    out = []
    for t in REQUIRED:
        n = con.execute(f"select count(*) from {t}").fetchone()[0]
        out.append({"table": t, "rows": int(n),
                    "columns": ", ".join(r[0] for r in con.execute(f"describe {t}").fetchall())})
    return out
