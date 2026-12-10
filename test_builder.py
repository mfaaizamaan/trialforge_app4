import pytest
from pydantic import ValidationError

from trialforge.builder import build_protocol
from trialforge.orchestrator import Study


def _proto(**kw):
    args = dict(title="t", question="Does A versus B change the outcome?",
                drug_a=("Drug A", [90000001]), drug_b=("Drug B", [90000002]),
                outcome=("Inpatient stay", "visit", [9201]), population=("T2D", [201826]))
    args.update(kw)
    return build_protocol(**args)


def test_builder_makes_valid_unapproved_protocol():
    p = _proto(cond_confounders=[("Hypertension", [320128])])
    assert not p.is_approved and len(p.strategies) == 2
    ids = [c.id for c in p.confounders]
    assert len(ids) == len(set(ids)) and "prior_hypertension" in ids
    assert p.analysis.subgroup_confounder_id == "prior_hypertension"


def test_builder_rejects_same_drug_both_arms():
    with pytest.raises(ValidationError):
        _proto(drug_b=("Same", [90000001]))


def test_duplicate_labels_get_unique_ids():
    p = _proto(cond_confounders=[("Same", [1]), ("Same", [2])])
    ids = [c.id for c in p.confounders]
    assert len(ids) == len(set(ids))


def test_custom_question_runs_end_to_end():
    st = Study("synth_null")
    st.draft_protocol()
    st.set_protocol(_proto())
    st.approve("pytest")
    st.run_all()
    assert st.cohort is not None and len(st.cohort.attrition) > 2
