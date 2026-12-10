import pytest
from pydantic import ValidationError

from trialforge import templates
from trialforge.schemas import ConceptRef, Protocol


def test_template_validates_and_roundtrips():
    for tid in templates.TEMPLATES:
        p = templates.get_template(tid)
        assert Protocol.from_json(p.to_json()).content_hash() == p.content_hash()


def test_same_drug_in_both_arms_rejected():
    p = templates.nsaid_gi_bleed()
    d = p.model_dump()
    d["strategies"][1]["drug"] = d["strategies"][0]["drug"]
    with pytest.raises(ValidationError, match="different drugs"):
        Protocol.model_validate(d)


def test_unknown_subgroup_rejected():
    d = templates.nsaid_gi_bleed().model_dump()
    d["analysis"]["subgroup_confounder_id"] = "nope"
    with pytest.raises(ValidationError):
        Protocol.model_validate(d)


def test_bad_confounder_id_rejected_blocking_injection():
    d = templates.nsaid_gi_bleed().model_dump()
    d["confounders"][0]["id"] = "x; drop table person"
    with pytest.raises(ValidationError):
        Protocol.model_validate(d)


def test_concept_needs_definition():
    with pytest.raises(ValidationError):
        ConceptRef(label="x", domain="drug")


def test_extra_fields_forbidden():
    d = templates.nsaid_gi_bleed().model_dump()
    d["surprise"] = 1
    with pytest.raises(ValidationError):
        Protocol.model_validate(d)


def test_diagnosis_rule_needs_condition():
    d = templates.nsaid_gi_bleed().model_dump()
    d["time_zero"]["rule"] = "diagnosis_date"
    d["eligibility"]["condition"] = None
    with pytest.raises(ValidationError):
        Protocol.model_validate(d)


def test_approval_is_bound_to_exact_content():
    p = templates.nsaid_gi_bleed()
    assert not p.is_approved
    a = p.approved("Dr A")
    assert a.is_approved and a.approval.approved_by == "Dr A"
    edited = a.model_copy(update={"followup_days": 200})
    assert not edited.is_approved
    # approval survives a JSON round trip, and breaks if the file is tampered with
    assert Protocol.from_json(a.to_json()).is_approved
    tampered = a.to_json().replace('"followup_days": 365', '"followup_days": 364')
    assert not Protocol.from_json(tampered).is_approved
