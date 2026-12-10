"""TrialForge: agentic target-trial emulation preparation. Run with:  streamlit run app.py"""
from __future__ import annotations

import warnings

import streamlit as st

warnings.filterwarnings("ignore")

from trialforge import config, datasets, llm  # noqa: E402
from trialforge.orchestrator import Study  # noqa: E402
from trialforge.ui import pages, style  # noqa: E402

st.set_page_config(page_title="TrialForge", page_icon="🧪", layout="wide", initial_sidebar_state="expanded")
style.inject()

def default_dataset() -> str:
    users = datasets.user_datasets()
    if users:
        return next(iter(users))
    return "eunomia_gibleed" if datasets.is_available(datasets.REGISTRY["eunomia_gibleed"]) else "synth_confounded"


def new_study() -> None:
    ds = st.session_state.get("dataset_id") or default_dataset()
    if ds not in datasets.all_datasets():
        ds = default_dataset()
    if st.session_state.get("dataset_id") != ds:
        st.session_state["dataset_id"] = ds
    provider = llm.get_provider(st.session_state.get("use_llm", False))
    st.session_state["study"] = Study(ds, provider=provider)
    for k in list(st.session_state):
        if k in ("question", "exported") or k.startswith(("pk_", "pks_", "pkm_", "pkc_", "b_")):
            st.session_state.pop(k, None)
    st.session_state["nav"] = "data"


if "goto" in st.session_state:
    st.session_state["nav"] = st.session_state.pop("goto")

if st.session_state.pop("switch_dataset", False):
    flash_msg = st.session_state.get("flash")
    new_study()
    if flash_msg:
        st.session_state["flash"] = flash_msg
    st.session_state["nav"] = "ask"
if "study" not in st.session_state:
    new_study()
study: Study = st.session_state["study"]

with st.sidebar:
    style.brand()
    _all = datasets.all_datasets()
    st.selectbox("Dataset", list(_all), key="dataset_id", on_change=new_study,
                 format_func=lambda d: ("" if _all[d].kind == "user" else "Sample: ") + _all[d].name)
    done = study.stage_done()
    st.session_state.setdefault("nav", "data")
    st.radio("Workflow", [p for p, _ in pages.PAGES], key="nav", label_visibility="collapsed",
             format_func=lambda p: ("✅ " if done.get(p) else "") + pages.TITLES[p])
    st.divider()
    ok, why = llm.live_available()
    use = st.toggle("Use a live LLM (optional)", key="use_llm", disabled=not ok, help=why + " Off by default.")
    if use != study.provider.live:
        study.provider = llm.get_provider(use)
    st.markdown(f'<div class="tf-mode">{style.esc(study.mode_label)}</div>', unsafe_allow_html=True)
    if not ok:
        st.caption(why + " The deterministic workflow does not need one.")
    st.button("Start over", on_click=new_study)
    with st.expander("Execution trace"):
        st.dataframe(study.trace.to_rows(), hide_index=True, width="stretch")

style.banner(study.info)
{"data": pages.page_data, "ask": pages.page_ask, "protocol": pages.page_protocol, "mapping": pages.page_mapping, "cohort": pages.page_cohort,
 "challenge": pages.page_challenge, "results": pages.page_results, "export": pages.page_export,
 "about": pages.page_about}[st.session_state["nav"]](study)
