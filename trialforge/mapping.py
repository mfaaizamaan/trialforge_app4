"""Data Mapping agent: grounds each protocol concept in the *actual* dataset.

Rules: concepts are matched only by explicit id or exact concept name; nothing is fuzzy-mapped.
Unmatched items are red with suggestions the researcher may choose from; ambiguous items are amber
and are never auto-selected.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import duckdb
import pandas as pd

from . import config
from .revisions import Revision
from .schemas import ConceptRef, Protocol

DOMAIN_ID = {"condition": "Condition", "drug": "Drug", "visit": "Visit"}
EVENT_TABLE = {  # fixed whitelist: the only tables / columns the engine ever queries for events
    "condition": ("condition_occurrence", "condition_concept_id", "condition_start_date"),
    "drug": ("drug_exposure", "drug_concept_id", "drug_exposure_start_date"),
    "visit": ("visit_occurrence", "visit_concept_id", "visit_start_date"),
}
STATUS_RANK = {"green": 0, "amber": 1, "red": 2}


def _rows(con, sql: str, params: list | None = None) -> list:
    """Fully consumed fetch (DuckDB 2.x keeps a cursor open after fetchone)."""
    return con.execute(sql, params or []).fetchall()


def _one(con, sql: str, params: list | None = None):
    rows = _rows(con, sql, params)
    return rows[0] if rows else None


@dataclass
class MappingItem:
    key: str
    role: str                      # population | strategy | outcome | confounder
    label: str
    domain: str
    status: str                    # green | amber | red
    message: str
    essential: bool = False
    concept_ids: list[int] = field(default_factory=list)     # resolved
    expanded_ids: list[int] = field(default_factory=list)    # incl. descendants (used by the cohort)
    n_records: int = 0
    n_patients: int = 0
    pct_missing_dates: float | None = None
    first_date: str | None = None
    last_date: str | None = None
    candidates: list[dict] = field(default_factory=list)     # ambiguous matches / near-miss suggestions
    needs_choice: bool = False

    @property
    def usable(self) -> bool:
        return (self.status != "red" and not self.needs_choice
                and (self.domain in ("person", "aggregate") or bool(self.expanded_ids)))

    @property
    def blocker(self) -> bool:
        return self.essential and (self.status == "red" or self.needs_choice)


@dataclass
class MappingReport:
    items: list[MappingItem]
    issues: list[dict]
    coverage: dict

    def item(self, key: str) -> MappingItem | None:
        return next((i for i in self.items if i.key == key), None)

    def counts(self) -> dict[str, int]:
        c = {"green": 0, "amber": 0, "red": 0}
        for i in self.items:
            c[i.status] += 1
        return c

    @property
    def blockers(self) -> list[str]:
        out = [f"{i.label}: {i.message}" for i in self.items if i.blocker]
        out += [x["message"] for x in self.issues if x["severity"] == "blocker"]
        return out

    @property
    def verdict(self) -> str:
        if self.blockers:
            return "BLOCKED"
        c = self.counts()
        if c["red"] or c["amber"] or any(x["severity"] == "warn" for x in self.issues):
            return "READY WITH GAPS"
        return "READY"

    def expanded(self, key: str) -> list[int]:
        i = self.item(key)
        return list(i.expanded_ids) if i and i.usable else []

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "key": i.key, "role": i.role, "item": i.label, "status": i.status, "patients": i.n_patients,
            "records": i.n_records, "pct_missing_dates": i.pct_missing_dates, "first_date": i.first_date,
            "last_date": i.last_date, "resolved_concept_ids": ";".join(map(str, i.concept_ids)),
            "message": i.message} for i in self.items])


# ---------------------------------------------------------------------------
def make_set(con: duckdb.DuckDBPyConnection, name: str, ids: list[int]) -> None:
    """Materialise a concept set as a temp table. `name` is always built from validated ids."""
    con.register("_tmp_ids", pd.DataFrame({"concept_id": sorted({int(i) for i in ids})}, dtype="int64"))
    con.execute(f'create or replace temp table "{name}" as select concept_id from _tmp_ids')
    con.unregister("_tmp_ids")


def _descendants(con, ids: list[int]) -> list[int]:
    if not ids:
        return []
    make_set(con, "_seed", ids)
    rows = _rows(con, """select distinct descendant_concept_id from concept_ancestor
                         where ancestor_concept_id in (select concept_id from _seed)""")
    return sorted({int(r[0]) for r in rows} | set(map(int, ids)))


def resolve(con, ref: ConceptRef) -> dict:
    """Resolve a ConceptRef against the dataset vocabulary. Returns ids + problems, never guesses."""
    found, missing, unmatched, ambiguous = [], [], [], []
    dom = DOMAIN_ID[ref.domain]
    for cid in ref.concept_ids:
        row = _one(con, "select concept_id from concept where concept_id = ?", [int(cid)])
        (found if row else missing).append(int(cid))
    for term in ref.search_terms:
        rows = _rows(con, """select concept_id, concept_name, vocabulary_id, concept_class_id from concept
                             where lower(concept_name) = lower(?) and domain_id = ?""", [term, dom])
        if len(rows) == 1:
            found.append(int(rows[0][0]))
        elif len(rows) > 1:
            ambiguous.append({"term": term, "matches": [
                {"concept_id": int(r[0]), "name": r[1], "vocabulary": r[2], "class": r[3]} for r in rows]})
        else:
            unmatched.append(term)
    suggestions = []
    if unmatched:
        names = [r[0] for r in _rows(con, "select concept_name from concept where domain_id = ?", [dom])]
        for term in unmatched:
            for m in difflib.get_close_matches(term, names, n=2, cutoff=0.75):
                cid = _one(con, "select concept_id from concept where concept_name = ? and domain_id = ? limit 1",
                           [m, dom])[0]
                suggestions.append({"term": term, "concept_id": int(cid), "name": m})
    return {"ids": sorted(set(found)), "missing_ids": missing, "unmatched": unmatched,
            "ambiguous": ambiguous, "suggestions": suggestions}


def _count_events(con, domain: str, set_name: str) -> dict:
    tbl, ccol, dcol = EVENT_TABLE[domain]
    n, pts, miss, first, last = _one(con, f"""
        select count(*), count(distinct person_id), sum(case when {dcol} is null then 1 else 0 end),
               min({dcol}), max({dcol}) from {tbl} where {ccol} in (select concept_id from "{set_name}")""")
    n = int(n or 0)
    return {"n": n, "patients": int(pts or 0), "pct_missing": (float(miss or 0) / n) if n else None,
            "first": str(first) if first else None, "last": str(last) if last else None}


def _worse(a: str, b: str) -> str:
    return a if STATUS_RANK[a] >= STATUS_RANK[b] else b


def _concept_item(con, key: str, role: str, label: str, ref: ConceptRef, essential: bool,
                  thin_threshold: int = config.THIN_PATIENTS) -> MappingItem:
    res = resolve(con, ref)
    it = MappingItem(key=key, role=role, label=label, domain=ref.domain, status="green", message="",
                     essential=essential, concept_ids=res["ids"])
    notes: list[str] = []
    if res["ambiguous"]:
        it.needs_choice = True
        it.candidates = [m | {"term": a["term"]} for a in res["ambiguous"] for m in a["matches"]]
        notes.append("ambiguous name match: choose one concept (nothing is auto-selected)")
    if res["missing_ids"]:
        notes.append(f"concept id(s) {res['missing_ids']} not in this dataset's vocabulary")
    if res["unmatched"]:
        notes.append("no concept named " + ", ".join(f"'{t}'" for t in res["unmatched"]))
        it.candidates += [{"term": s["term"], "concept_id": s["concept_id"], "name": s["name"],
                           "note": "closest name, not used"} for s in res["suggestions"]]
    if not res["ids"]:
        it.status = "red"
        it.message = "; ".join(notes) or "not found"
        if not it.needs_choice:
            it.message = "not in data: " + it.message
        return it
    ids = _descendants(con, res["ids"]) if ref.include_descendants else res["ids"]
    it.expanded_ids = ids
    set_name = f"_cnt_{key.replace(':', '_')}"
    make_set(con, set_name, ids)
    cnt = _count_events(con, ref.domain, set_name)
    it.n_records, it.n_patients = cnt["n"], cnt["patients"]
    it.pct_missing_dates, it.first_date, it.last_date = cnt["pct_missing"], cnt["first"], cnt["last"]
    if cnt["n"] == 0:
        it.status = "red"
        notes.append("concept exists in the vocabulary but has no records")
    elif cnt["patients"] < thin_threshold:
        it.status = "amber"
        notes.append(f"thin: only {cnt['patients']} patient(s)")
    if cnt["pct_missing"] is not None and cnt["n"]:
        if cnt["pct_missing"] > config.MISSING_DATE_RED:
            it.status = "red"
            notes.append(f"{cnt['pct_missing']:.0%} of records have no date")
        elif cnt["pct_missing"] > config.MISSING_DATE_AMBER:
            it.status = _worse(it.status, "amber")
            notes.append(f"{cnt['pct_missing']:.0%} of records have no date")
    if res["unmatched"] or res["missing_ids"] or it.needs_choice:
        it.status = _worse(it.status, "amber")
    it.message = "; ".join(notes) if notes else f"{it.n_patients:,} patients, {it.n_records:,} records"
    return it


def _starters(con, a_ids: list[int], b_ids: list[int]) -> None:
    make_set(con, "_sA", a_ids)
    make_set(con, "_sB", b_ids)
    con.execute("""create or replace temp table _starters as
        select person_id, min(drug_exposure_start_date) tz from drug_exposure
        where drug_exposure_start_date is not null
          and (drug_concept_id in (select concept_id from _sA) or drug_concept_id in (select concept_id from _sB))
        group by 1""")


def _coverage_item(con, key, label, kind, lookback, essential, concept_item: MappingItem | None) -> MappingItem:
    """Aggregate covariates (utilisation, comorbidity burden): is baseline history even captured?"""
    n_st = _one(con, "select count(*) from _starters")[0]
    it = MappingItem(key=key, role="confounder", label=label, domain="aggregate", status="green",
                     message="", essential=essential)
    if n_st == 0:
        it.status, it.message = "red", "no starters to assess baseline coverage"
        return it
    if kind == "visit_count":
        lb = f" and v.visit_start_date >= s.tz - {int(lookback)}" if lookback else ""
        q = f"""select count(distinct s.person_id) from _starters s join visit_occurrence v on v.person_id = s.person_id
                where v.visit_start_date is not null and v.visit_start_date <= s.tz{lb}"""
    else:
        lb = f" and c.condition_start_date >= s.tz - {int(lookback)}" if lookback else ""
        q = f"""select count(distinct s.person_id) from _starters s join condition_occurrence c on c.person_id = s.person_id
                where c.condition_start_date is not null and c.condition_start_date <= s.tz
                  and c.condition_concept_id not in (select concept_id from _excl){lb}"""
    cov = _one(con, q)[0] / n_st
    it.n_patients = int(cov * n_st)
    if cov < config.BASELINE_COVERAGE_RED:
        it.status = "red"
        it.message = f"baseline history almost never captured ({cov:.0%} of starters have any record)"
    elif cov < config.BASELINE_COVERAGE_AMBER:
        it.status = "amber"
        it.message = f"baseline history captured for only {cov:.0%} of starters"
    else:
        it.message = f"baseline history captured for {cov:.0%} of starters"
    if concept_item is not None:
        it.concept_ids, it.expanded_ids = concept_item.concept_ids, concept_item.expanded_ids
        if STATUS_RANK[concept_item.status] > STATUS_RANK[it.status]:
            it.status, it.message = concept_item.status, concept_item.message
        elif concept_item.status != "green":
            it.message += f"; concept: {concept_item.message}"
        it.needs_choice = concept_item.needs_choice
        it.candidates = concept_item.candidates
    return it


def run_mapping(con: duckdb.DuckDBPyConnection, protocol: Protocol) -> MappingReport:
    items: list[MappingItem] = []
    issues: list[dict] = []
    el = protocol.eligibility
    if el.condition is not None:
        items.append(_concept_item(con, "population", "population", f"Population: {el.condition.label}",
                                   el.condition, essential=True))
    for s in protocol.strategies:
        if s.untreated:
            items.append(MappingItem(key="strategy_B", role="strategy", label=f"Strategy B: {s.label}", domain="aggregate",
                                     status="green", message="No drug to map: patients who have not started drug A on the "
                                     "same date (sequential-trial comparison).", essential=True))
            continue
        items.append(_concept_item(con, f"strategy_{s.id}", "strategy", f"Strategy {s.id}: {s.label}", s.drug,
                                   essential=True, thin_threshold=config.MIN_STARTERS_PER_ARM))
    items.append(_concept_item(con, "outcome", "outcome", f"Outcome: {protocol.outcome.label}",
                               protocol.outcome.concept, essential=True))

    ia = next(i for i in items if i.key == "strategy_A")
    ib = next(i for i in items if i.key == "strategy_B")
    out_item = next(i for i in items if i.key == "outcome")
    if set(ia.expanded_ids) & set(ib.expanded_ids):
        issues.append({"severity": "blocker", "message": "Strategy A and B concept sets overlap, so patients "
                       "cannot be assigned to one strategy."})
    _starters(con, ia.expanded_ids, ib.expanded_ids)
    excl = set(out_item.expanded_ids) if protocol.outcome.concept.domain == "condition" else set()
    pop = next((i for i in items if i.key == "population"), None)
    if pop:
        excl |= set(pop.expanded_ids)
    make_set(con, "_excl", sorted(excl))

    n_people = _one(con, "select count(*) from person")[0]
    for c in protocol.confounders:
        key = f"cov:{c.id}"
        if c.kind in ("age", "sex", "race"):
            col = {"age": "year_of_birth", "sex": "gender_concept_id", "race": "race_concept_id"}[c.kind]
            share = _one(con, f"select avg(case when {col} is not null and {col} <> 0 then 1.0 else 0.0 end) from person")[0] or 0.0
            st = "green" if share >= 0.95 else ("amber" if share >= 0.5 else "red")
            if c.kind == "race" and st == "red":
                st = "amber"
            items.append(MappingItem(key=key, role="confounder", label=c.label, domain="person", status=st,
                                     essential=c.essential, n_patients=int(share * n_people),
                                     message=f"{share:.0%} of people have a usable value"))
        elif c.kind in ("condition", "drug"):
            items.append(_concept_item(con, key, "confounder", c.label, c.concept, c.essential))
        else:  # visit_count / distinct_conditions
            cit = _concept_item(con, key, "confounder", c.label, c.concept, c.essential) if c.concept else None
            items.append(_coverage_item(con, key, c.label, c.kind, c.lookback_days, c.essential, cit))

    # A covariate that is itself a treatment strategy is pointless (a new-user design makes it constant).
    # Overlap with the *outcome* concept is legitimate (e.g. prior hospitalization): covariates are only
    # measured on or before time zero and outcomes only after it.
    for i in items:
        if i.role == "confounder" and i.domain == "drug" and i.expanded_ids:
            if set(i.expanded_ids) & (set(ia.expanded_ids) | set(ib.expanded_ids)):
                issues.append({"severity": "warn",
                               "message": f"Confounder '{i.label}' overlaps a treatment strategy; it will be "
                                          "constant in a new-user design."})

    n_st = _one(con, "select count(*) from _starters")[0]
    ranges = []
    for t, c in (("condition_occurrence", "condition_start_date"), ("drug_exposure", "drug_exposure_start_date"),
                 ("visit_occurrence", "visit_start_date")):
        ranges.append(_one(con, f"select min({c}), max({c}) from {t}"))
    lo = min((r[0] for r in ranges if r[0]), default=None)
    hi = max((r[1] for r in ranges if r[1]), default=None)
    ope = _one(con, "select max(observation_period_end_date) from observation_period")[0]
    coverage = {"n_persons": int(n_people), "first_record": str(lo) if lo else None,
                "last_record": str(hi) if hi else None,
                "last_observation_end": str(ope) if ope else None, "candidate_starters": int(n_st)}
    return MappingReport(items=items, issues=issues, coverage=coverage)


def suggest_revisions(report: MappingReport, protocol: Protocol) -> list[Revision]:
    """Mapping agent's proposals after a feasibility problem (applied only on researcher approval)."""
    revs = []
    drop = [i.key.split(":", 1)[1] for i in report.items
            if i.role == "confounder" and i.key.startswith("cov:") and (i.status == "red" or i.needs_choice)
            and not i.essential]
    if drop:
        revs.append(Revision(id="drop_unmappable", action="drop_confounders", params={"ids": drop},
                             description=f"Remove {len(drop)} confounder(s) that cannot be measured in this dataset "
                                         "from the protocol and record them as unmeasured confounding.",
                             source="mapping"))
    ess = [i.key.split(":", 1)[1] for i in report.items
           if i.role == "confounder" and i.key.startswith("cov:") and i.essential and i.blocker]
    if ess:
        revs.append(Revision(id="drop_essential_confounder", action="drop_confounders", params={"ids": ess},
                             description="ACCEPT A SERIOUS LIMITATION: continue without the essential confounder(s) "
                                         "that this dataset cannot supply. Results will be much less credible and "
                                         "the gap is recorded in the protocol assumptions.", source="mapping"))
    return revs
