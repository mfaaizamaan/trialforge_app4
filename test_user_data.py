import pytest

from trialforge import datasets, synth
from trialforge.builder import build_protocol
from trialforge.orchestrator import Study


@pytest.fixture()
def omop_files():
    """A 'customer export': upper-case file names and headers, as OMOP exports often are."""
    out = {}
    for table, df in synth.generate("null_effect", 800, 7).items():
        d = df.copy()
        d.columns = [c.upper() for c in d.columns]
        out[table.upper() + ".csv"] = d.to_csv(index=False).encode()
    return out


def test_import_and_full_study_on_user_data(omop_files):
    info = datasets.import_user_dataset("Clinic X 2024", omop_files)
    assert info.kind == "user" and not info.synthetic and info.id in datasets.user_datasets()
    st = Study(info.id)
    with pytest.raises(ValueError):
        st.draft_protocol()                      # no template for user data: must define a study
    st.set_protocol(build_protocol(
        title="t", question="Does Drug A versus Drug B change hospitalisation?",
        drug_a=("Drug A", [90000001]), drug_b=("Drug B", [90000002]),
        outcome=("Inpatient stay", "visit", [9201]), population=("T2D", [201826])))
    st.approve("pytest")
    st.run_all()
    assert st.cohort is not None and st.analysis is not None
    from trialforge.report import build_report_html
    html = build_report_html(st)
    assert "Synthetic / sample data" not in html and "Observational analysis" in html


def test_missing_table_rejected_and_nothing_left_behind(omop_files):
    omop_files.pop("DEATH.csv")
    with pytest.raises(datasets.SchemaError, match="death"):
        datasets.import_user_dataset("broken", omop_files)
    assert not any("broken" in k for k in datasets.user_datasets())


def test_missing_column_rejected(omop_files):
    omop_files["DRUG_EXPOSURE.csv"] = omop_files["DRUG_EXPOSURE.csv"].replace(b"DRUG_EXPOSURE_START_DATE", b"START")
    with pytest.raises(datasets.SchemaError, match="drug_exposure_start_date"):
        datasets.import_user_dataset("badcols", omop_files)
    assert not any("badcols" in k for k in datasets.user_datasets())
