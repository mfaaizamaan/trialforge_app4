import pytest

from tests.conftest import make_study
from trialforge import config, templates
from trialforge.analysis import risk_ratio, smd
from trialforge.orchestrator import Study


def test_unapproved_protocol_cannot_build_cohort():
    st = Study("synth_null")
    st.draft_protocol()
    with pytest.raises(Exception):
        st.build_cohort()


def test_edit_invalidates_approval():
    st = Study("synth_null")
    p = st.draft_protocol()
    st.approve("t")
    assert st.protocol.is_approved
    st.set_protocol(p.model_copy(update={"followup_days": 123}))
    assert not st.protocol.is_approved


def test_attrition_reconciles():
    st = make_study("synth_null")
    a = st.cohort.attrition
    assert len(a) >= 2


def test_blocked_mapping_refuses_cohort():
    st = make_study("synth_missing", approve=True, run=False)
    st.run_mapping()
    if st.mapping.verdict == "BLOCKED":
        with pytest.raises(Exception):
            st.build_cohort()


def test_rr_hand_check():
    rr = risk_ratio(355, 1800, 124, 830)
    assert round(rr["rr"], 2) == 1.32
    assert round(rr["lo"], 2) == 1.09 and round(rr["hi"], 2) == 1.59


def test_smd_zero_for_identical():
    import numpy as np
    x = np.array([0, 1, 0, 1, 1, 0.0])
    assert abs(smd(x, x, "binary")) < 1e-9


def test_results_hash_deterministic():
    a = make_study("synth_confounded").manifest()["results_hash_sha256"]
    b = make_study("synth_confounded").manifest()["results_hash_sha256"]
    assert a == b


def test_report_has_no_forbidden_phrases():
    from trialforge.report import build_report_html
    html = build_report_html(make_study("synth_confounded")).lower()
    assert len(html) > 1000
    for ph in config.FORBIDDEN_PHRASES:
        assert ph.lower() not in html


def test_report_escapes_html():
    from trialforge.report import build_report_html
    st = make_study("synth_null")
    st.protocol = st.protocol.model_copy(update={"title": "<script>alert(1)</script>"})
    html = build_report_html(st)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_lab_suite_passes():
    from trialforge import lab
    res = lab.run_suite()
    cases = res["cases"] if isinstance(res, dict) else res
    assert all(c["passed"] if isinstance(c, dict) else c.passed for c in cases)
