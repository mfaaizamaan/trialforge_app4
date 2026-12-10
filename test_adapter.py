import pandas as pd
import pytest

from trialforge import adapter, datasets, synth, tools
from trialforge.adapter import AdapterError, AdapterSpec, RoleMap
from trialforge.builder import build_protocol
from trialforge.orchestrator import Study


def _fmt(s):
    return pd.to_datetime(s).dt.strftime("%d/%m/%Y")


@pytest.fixture(scope="module")
def omop():
    return synth.generate("null_effect", 2500, 3)


def _messy(omop, with_obs=True):
    """The same patients as a non-OMOP export: string ids, dd/mm/yyyy dates, one long events table, text codes."""
    name = dict(zip(omop["concept"]["concept_id"], omop["concept"]["concept_name"]))
    p = omop["person"]
    dob = pd.to_datetime(dict(year=p.year_of_birth, month=p.month_of_birth, day=p.day_of_birth))
    patients = pd.DataFrame({"PatientID": "P" + p.person_id.astype(str).str.zfill(6), "DOB": _fmt(dob),
                             "Sex": p.gender_concept_id.map({8532: "F", 8507: "M"}),
                             "Ethnicity": p.race_concept_id.map({8527: "White", 8516: "Black", 8515: "Asian", 0: None})})
    ev = []
    c = omop["condition_occurrence"]
    ev.append(pd.DataFrame({"pid": c.person_id, "dt": _fmt(c.condition_start_date), "kind": "dx",
                            "code": "DX" + c.condition_concept_id.astype(str), "name": c.condition_concept_id.map(name)}))
    d = omop["drug_exposure"]
    ev.append(pd.DataFrame({"pid": d.person_id, "dt": _fmt(d.drug_exposure_start_date), "kind": "rx",
                            "code": "RX" + d.drug_concept_id.astype(str), "name": d.drug_concept_id.map(name)}))
    v = omop["visit_occurrence"]
    ev.append(pd.DataFrame({"pid": v.person_id, "dt": _fmt(v.visit_start_date), "kind": "visit",
                            "code": None, "name": v.visit_concept_id.map({9201: "Inpatient", 9202: "Outpatient"})}))
    events = pd.concat(ev, ignore_index=True)
    events["pid"] = "P" + events.pid.astype(str).str.zfill(6)
    o = omop["observation_period"]
    obs = pd.DataFrame({"pid": "P" + o.person_id.astype(str).str.zfill(6), "from": _fmt(o.observation_period_start_date),
                        "to": _fmt(o.observation_period_end_date)})
    dth = omop["death"]
    deaths = pd.DataFrame({"pid": "P" + dth.person_id.astype(str).str.zfill(6), "when": _fmt(dth.death_date)})
    frames = {"patients.csv": patients, "events.csv": events, "deaths.csv": deaths, "obs.csv": obs}
    roles = {
        "patients": RoleMap("patients.csv", {"id": "PatientID", "birth_date": "DOB", "sex": "Sex", "race": "Ethnicity"}),
        "conditions": RoleMap("events.csv", {"id": "pid", "date": "dt", "code": "code", "desc": "name"}, "kind", ["dx"]),
        "drugs": RoleMap("events.csv", {"id": "pid", "date": "dt", "code": "code", "desc": "name"}, "kind", ["rx"]),
        "visits": RoleMap("events.csv", {"id": "pid", "date": "dt", "type": "name"}, "kind", ["visit"]),
        "deaths": RoleMap("deaths.csv", {"id": "pid", "date": "when"}),
    }
    if with_obs:
        roles["observation"] = RoleMap("obs.csv", {"id": "pid", "start": "from", "end": "to"})
    return frames, AdapterSpec(roles, dayfirst=True)


def _protocol(con):
    def ids(term, domain):
        hit = [h for h in tools.search_concepts(con, term, domain, 50) if h["name"].lower() == term.lower()]
        return [h["concept_id"] for h in hit]
    return build_protocol(
        title="t", question="Does Drug A versus Drug B change hospitalisation?",
        drug_a=("Drug A", ids("Fictional Drug A", "drug")), drug_b=("Drug B", ids("Fictional Drug B", "drug")),
        outcome=("Inpatient", "visit", [9201]), population=("T2D", ids("Type 2 diabetes mellitus", "condition")),
        cond_confounders=[("Hypertension", ids("Hypertensive disorder", "condition"))],
        drug_confounders=[("Metformin", ids("Metformin", "drug"))])


def _result(ds_id):
    st = Study(ds_id)
    st.set_protocol(_protocol(st.connection()))
    st.approve("pytest")
    st.run_all()
    return st


def test_messy_export_gives_the_same_study_as_the_omop_original(omop):
    orig = datasets.import_user_dataset("orig omop", adapter.to_csv_files(omop))
    frames, spec = _messy(omop)
    info, rep = adapter.import_mapped("messy export", frames, spec)
    a, b = _result(orig.id), _result(info.id)
    cols = ["step", "n_total", "n_A", "n_B", "excluded_total"]
    assert a.cohort.attrition[cols].equals(b.cohort.attrition[cols])
    assert a.analysis["arms"]["A"]["events"] == b.analysis["arms"]["A"]["events"]
    assert a.analysis["crude"]["rr"] == pytest.approx(b.analysis["crude"]["rr"])
    assert not rep["dropped"] and rep["date_parse"]["diagnoses date"]["unparsed"] == 0
    assert not any("observation periods" in x for x in rep["assumptions"])         # they were provided


def test_missing_observation_periods_is_an_explicit_assumption(omop):
    frames, spec = _messy(omop, with_obs=False)
    tables, rep = adapter.convert(frames, spec)
    assert any("observation periods" in a for a in rep["assumptions"])
    assert len(tables["observation_period"]) > 0


def test_bad_mapping_lists_everything_to_fix(omop):
    frames, spec = _messy(omop)
    spec.roles["drugs"].cols.pop("code")
    spec.roles["patients"].cols["id"] = "NoSuchColumn"
    with pytest.raises(AdapterError) as e:
        adapter.convert(frames, spec)
    text = " ".join(e.value.issues)
    assert "Drug code" in text and "NoSuchColumn" in text


def test_orphans_and_unparseable_dates_are_reported(omop):
    frames, spec = _messy(omop)
    ev = frames["events.csv"].copy()
    ev.loc[ev.index[:50], "pid"] = "UNKNOWN"
    ev.loc[ev.index[50:400], "dt"] = "not a date"
    frames["events.csv"] = ev
    _, rep = adapter.convert(frames, spec)
    assert sum(rep["dropped"].values()) >= 50
    assert any("could not be read as dates" in w for w in rep["warnings"])


def test_code_hierarchy_by_prefix():
    pat = pd.DataFrame({"id": ["a", "b", "c"], "dob": ["1960-01-01"] * 3, "sex": ["F", "M", "F"]})
    dx = pd.DataFrame({"id": ["a", "b", "c"], "d": ["2020-01-05"] * 3, "code": ["K25.1", "K25.9", "I10"], "t": ["Gastric ulcer", "Gastric ulcer 2", "HTN"]})
    rx = pd.DataFrame({"id": ["a", "b"], "d": ["2020-02-01"] * 2, "code": ["A10BA02", "A10BB12"], "t": ["metformin", "glimepiride"]})
    roles = {"patients": RoleMap("p", {"id": "id", "birth_date": "dob", "sex": "sex"}),
             "conditions": RoleMap("dx", {"id": "id", "date": "d", "code": "code", "desc": "t"}),
             "drugs": RoleMap("rx", {"id": "id", "date": "d", "code": "code", "desc": "t"})}
    tables, _ = adapter.convert({"p": pat, "dx": dx, "rx": rx},
                                AdapterSpec(roles, condition_hierarchy=[3], drug_hierarchy=[3, 4]))
    con = datasets.duckdb.connect()
    for k, v in tables.items():
        con.register(k, v)
    ulcer = con.execute("select concept_id from concept where concept_code = 'K25'").fetchall()
    assert len(ulcer) == 1                                                      # synthetic group concept for K25
    kids = con.execute("select count(*) from concept_ancestor where ancestor_concept_id = ? and min_levels_of_separation = 1",
                       [ulcer[0][0]]).fetchall()[0][0]
    assert kids == 2                                                            # K25.1 and K25.9 roll up into K25
