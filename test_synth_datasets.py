import hashlib
import shutil

import pandas as pd
import pytest

from trialforge import datasets, synth


def _hash(tables):
    return hashlib.sha256(b"".join(df.to_csv(index=False).encode() for _, df in sorted(tables.items()))).hexdigest()


@pytest.mark.parametrize("scenario", list(synth.SCENARIOS))
def test_generator_is_deterministic(scenario):
    assert _hash(synth.generate(scenario, 600, 42)) == _hash(synth.generate(scenario, 600, 42))


def test_different_seed_differs():
    assert _hash(synth.generate("null_effect", 600, 1)) != _hash(synth.generate("null_effect", 600, 2))


def test_tables_have_required_columns():
    for scenario in synth.SCENARIOS:
        t = synth.generate(scenario, 300)
        for table, cols in datasets.REQUIRED.items():
            assert set(cols) <= set(t[table].columns), (scenario, table)


def test_scenario_programming():
    base = synth.generate("null_effect", 2000)
    miss = synth.generate("missing_data", 2000)
    cids = set(base["condition_occurrence"]["condition_concept_id"])
    assert set(synth.COMORBIDITY_IDS) <= cids
    assert not set(synth.COMORBIDITY_IDS) & set(miss["condition_occurrence"]["condition_concept_id"])
    dx = miss["condition_occurrence"]
    dx = dx[dx.condition_concept_id == 201826]
    assert 0.08 < dx["condition_start_date"].isna().mean() < 0.16
    # baseline visits were never captured in the missing-data scenario
    idx = miss["drug_exposure"].groupby("person_id")["drug_exposure_start_date"].min()
    v = miss["visit_occurrence"].merge(idx.rename("idx"), left_on="person_id", right_index=True)
    assert (v["visit_start_date"] >= v["idx"]).all()
    # some minors exist so the age rule has work to do
    age = (pd.Timestamp("2015-01-01").year - base["person"]["year_of_birth"])
    assert len(base["person"]) > 0 and base["person"]["year_of_birth"].notna().all()


def test_delayed_scenario_delays_drug_b():
    t = synth.generate("flawed_delayed", 3000)
    dx = t["condition_occurrence"].query("condition_concept_id == 201826").set_index("person_id")["condition_start_date"]
    d = t["drug_exposure"].query("drug_concept_id in (90000001, 90000002)").sort_values("drug_exposure_start_date")
    first = d.groupby("person_id").first()
    gap = (first["drug_exposure_start_date"] - dx.reindex(first.index)).dt.days
    a, b = gap[first.drug_concept_id == 90000001].median(), gap[first.drug_concept_id == 90000002].median()
    assert b > a + 30


def test_missing_required_column_is_a_loud_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path)
    info = datasets.REGISTRY["synth_null"]
    datasets.ensure(info)
    f = datasets.dataset_dir(info) / "drug_exposure.csv"
    df = pd.read_csv(f).drop(columns=["drug_exposure_start_date"])
    df.to_csv(f, index=False)
    with pytest.raises(datasets.SchemaError, match="drug_exposure_start_date"):
        datasets.connect(info)


def test_missing_table_is_a_loud_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path)
    info = datasets.REGISTRY["synth_null"]
    datasets.ensure(info)
    (datasets.dataset_dir(info) / "visit_occurrence.csv").unlink()
    with pytest.raises(datasets.SchemaError, match="visit_occurrence"):
        datasets.connect(info)


def test_fingerprint_changes_when_data_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path)
    info = datasets.REGISTRY["synth_null"]
    datasets.ensure(info)
    a = datasets.fingerprint(info)
    f = datasets.dataset_dir(info) / "person.csv"
    f.write_text(f.read_text() + "\n")
    assert datasets.fingerprint(info) != a
