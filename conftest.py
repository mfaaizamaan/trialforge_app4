import os
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore")
from trialforge import config, datasets  # noqa: E402

PROJECT_EUNOMIA = config.DATA_DIR / "eunomia_gibleed"


@pytest.fixture(scope="session", autouse=True)
def isolated_data(tmp_path_factory):
    """Synthetic data is generated into a temp dir; the real Eunomia copy (if present) is linked in."""
    tmp = tmp_path_factory.mktemp("data")
    if PROJECT_EUNOMIA.exists():
        os.symlink(PROJECT_EUNOMIA, tmp / "eunomia_gibleed")
    out = tmp_path_factory.mktemp("outputs")
    old = (datasets.DATA_DIR, config.OUTPUT_DIR)
    datasets.DATA_DIR = tmp
    config.OUTPUT_DIR = out
    yield tmp
    datasets.DATA_DIR, config.OUTPUT_DIR = old


@pytest.fixture(scope="session")
def eunomia_available(isolated_data):
    return datasets.is_available(datasets.REGISTRY["eunomia_gibleed"])


def make_study(dataset_id="synth_null", edit=None, approve=True, run=True):
    from trialforge.orchestrator import Study
    st = Study(dataset_id)
    p = st.draft_protocol()
    if edit:
        st.set_protocol(edit(p))
    if approve:
        st.approve("pytest")
    if run:
        st.run_all()
    return st
