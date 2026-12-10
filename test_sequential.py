import dataclasses

import pytest
from pydantic import ValidationError

from trialforge import config, datasets, synth, templates
from trialforge.builder import build_protocol
from trialforge.orchestrator import Study
from trialforge.schemas import Protocol, Strategy


@pytest.fixture(autouse=True)
def few_reps(monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_REPS", 20)


def _study(dataset_id="synth_untreated", protocol=None):
    st = Study(dataset_id)
    st.set_protocol(protocol or templates.t2d_untreated())
    st.approve("pytest")
    st.run_all()
    return st


def test_schema_rules_for_untreated():
    p = templates.t2d_untreated()
    assert p.is_sequential and p.strategy("B").drug is None
    d = p.model_dump()
    d["strategies"][0]["untreated"] = True
    with pytest.raises(ValidationError):
        Protocol.model_validate(d)                                   # A cannot be 'no treatment'
    d = p.model_dump()
    d["time_zero"]["rule"] = "diagnosis_date"
    with pytest.raises(ValidationError, match="first initiation"):
        Protocol.model_validate(d)
    with pytest.raises(ValidationError):
        Strategy(id="B", label="x", untreated=True, drug=p.strategy("A").drug)


def test_builder_makes_untreated_protocol():
    p = build_protocol(title="t", question="Does Drug A versus nothing change hospitalisation?",
                       drug_a=("Drug A", [90000001]), drug_b=None, outcome=("Inpatient", "visit", [9201]),
                       population=("T2D", [201826]))
    assert p.is_sequential and "No Drug A" in p.strategy("B").label


def test_cohort_design_properties():
    st = _study()
    co = st.cohort
    rows = co.attrition.to_dict("records")
    for a, b in zip(rows[:-1], rows[1:]):                           # reconciles incl. the 'added' step
        assert b["n_total"] == a["n_total"] - b["excluded_total"] + b["added_total"]
    df = co.df
    a, b = df[df.group == "A"], df[df.group == "B"]
    assert len(b) > len(a) > 500
    # every comparator shares the time zero of the initiator it is matched to
    tz_of = a.set_index("trial_id")["time_zero"]
    assert (b["time_zero"].to_numpy() == tz_of.loc[b["matched_to"]].to_numpy()).all()
    # no comparator had started drug A on or before its time zero
    con = st.connection()
    first = con.execute("select person_id, min(drug_exposure_start_date) d from drug_exposure "
                        "where drug_concept_id = 90000001 group by 1").df().set_index("person_id")["d"]
    started = b["person_id"].map(first)
    assert not (started.notna() & (started <= b["time_zero"])).any()
    # comparators who start later are censored exactly there, never counted as event-free full follow-up
    later = b[b.end_reason == "initiated_drug_A"]
    assert len(later) > 0
    assert (later["followup_days"] < config.SEED * 0 + 365).all() and (later["event"] == 0).all()
    assert co.design["distinct_persons"] < len(df)


def test_deterministic_results():
    a = _study().manifest()["results_hash_sha256"]
    b = _study().manifest()["results_hash_sha256"]
    assert a == b


def test_checks_and_report_for_untreated():
    st = _study()
    keys = {c.id for c in st.design_checks}
    assert {"comparator_coverage", "later_initiation", "no_treatment_confounding"} <= keys
    assert not [c for c in st.design_checks if c.status == "fail"]
    from trialforge.report import build_report_html
    html = build_report_html(st)
    assert "no treatment" in html.lower() and "As assigned" in html
    for ph in config.FORBIDDEN_PHRASES:
        assert ph.lower() not in html.lower() and ph.lower() not in st.headline.lower()


def _run_custom(selection, n=4500, seed=11):
    cfg = dataclasses.replace(synth.SCENARIOS["untreated_effect"], selection_strength=selection)
    old = synth.SCENARIOS["untreated_effect"]
    synth.SCENARIOS["untreated_effect"] = cfg
    try:
        tabs = synth.generate("untreated_effect", n, seed)
    finally:
        synth.SCENARIOS["untreated_effect"] = old
    files = {f"{k}.csv": v.to_csv(index=False, date_format="%Y-%m-%d").encode() for k, v in tabs.items()}
    info = datasets.import_user_dataset(f"seq test {selection}", files)
    return _study(info.id).analysis


def test_recovers_known_effect_without_selection():
    an = _run_custom(0.0)                      # true hazard ratio 0.65 (risk ratio about 0.67), no confounding
    c = an["crude"]
    assert 0.55 < c["rr"] < 0.80 and c["lo"] < 0.70 < c["hi"] + 0.05
    assert an["sequential"]["as_assigned"]["crude"]["rr"] > c["rr"]      # keeping later initiators dilutes towards 1


def test_adjustment_reduces_bias_under_selection():
    an = _run_custom(1.0)                      # healthier people start sooner: the raw comparison is badly biased
    assert an["crude"]["rr"] < 0.55
    assert an["adjusted"]["status"] == "estimated" and an["adjusted"]["rr"] > an["crude"]["rr"] + 0.08
