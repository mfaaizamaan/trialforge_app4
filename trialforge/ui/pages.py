"""Streamlit pages. Each page reads and writes the single Study object held in session state."""
from __future__ import annotations

import json
import re

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from .. import config, datasets, tools
from .. import adapter
from ..builder import build_protocol
from ..orchestrator import Study
from ..schemas import ConceptRef, Confounder, Protocol
from . import charts, style

PAGES = [("data", "1 · Data"), ("ask", "2 · Study question"), ("protocol", "3 · Protocol"),
         ("mapping", "4 · Data mapping"), ("cohort", "5 · Cohort"), ("challenge", "6 · Design checks"),
         ("results", "7 · Results"), ("export", "8 · Export"), ("about", "Methods & limits")]
NEXT = {"data": "ask", "ask": "protocol", "protocol": "mapping", "mapping": "cohort", "cohort": "challenge",
        "challenge": "results", "results": "export"}
TITLES = dict(PAGES)


def go(page: str) -> None:
    """Request navigation. Applied at the top of the next run, before the sidebar radio exists."""
    st.session_state["goto"] = page


def next_button(page: str, label: str | None = None, disabled: bool = False) -> None:
    nxt = NEXT.get(page)
    if nxt:
        st.button(label or f"Next: {TITLES[nxt]} →", on_click=go, args=(nxt,), disabled=disabled, key=f"next_{page}", type="primary")


def need(ok: bool, message: str, back: str) -> bool:
    if not ok:
        st.info(message)
        st.button(f"← Go to {TITLES[back]}", on_click=go, args=(back,), key=f"back_{back}_{abs(hash(message))}")
    return ok


def header(title: str, sub: str) -> None:
    study = st.session_state.get("study")
    cur = st.session_state.get("nav", "data")
    if study is not None and cur in dict(style.STEP_LABELS):
        style.stepper(cur, study.stage_done())
    st.markdown(f'<div class="tf-eyebrow">{style.esc(sub)}</div>', unsafe_allow_html=True)
    st.header(title, anchor=False)


def flash() -> None:
    msg = st.session_state.pop("flash", None)
    if msg:
        st.success(msg)


# ===================================================================== 1. Ask
def _data_preview(study: Study) -> None:
    con = study.connection()
    rows = datasets.table_summary(con)
    st.dataframe(pd.DataFrame(rows).rename(columns={"table": "Table", "rows": "Rows", "columns": "Columns"}),
                 hide_index=True, width="stretch")
    d = datasets.dataset_dir(study.info) / "data_dictionary.md"
    if d.exists():
        with st.expander("Data dictionary"):
            st.markdown(d.read_text())


def page_data(study: Study) -> None:
    header("Data", "Stage 1 of 8")
    info = study.info
    st.markdown(f"**Active dataset:** {info.name}")
    if info.kind == "eunomia" and not datasets.is_available(info):
        st.warning("The Eunomia sample is not on disk yet. It is a public OHDSI dataset (about 7 MB) fetched once from GitHub.")
        if st.button("Download Eunomia GiBleed", type="primary"):
            with st.spinner("Downloading and preparing…"):
                try:
                    datasets.fetch_eunomia()
                    st.rerun()
                except Exception as e:
                    st.error(f"Download failed ({type(e).__name__}). Run `python -m trialforge fetch-eunomia` on a machine with internet access.")
    else:
        with st.spinner("Loading…"):
            try:
                _data_preview(study)
            except datasets.SchemaError as e:
                st.error("This dataset does not match the expected OMOP layout:\n\n- " + "\n- ".join(e.issues))
                return
        next_button("data", "Next: define your study →")
    rp = datasets.dataset_dir(info) / "_import_report.json"
    if rp.exists():
        with st.expander("Import report: what was assumed or dropped when this data was converted"):
            r = json.loads(rp.read_text())
            for a in r.get("assumptions", []):
                st.warning(a)
            for w in r.get("warnings", []):
                st.warning(w)
            if not r.get("assumptions") and not r.get("warnings"):
                st.write("Nothing needed assuming or dropping.")
            st.json({"date_parse": r.get("date_parse"), "dropped": r.get("dropped")}, expanded=False)
    st.divider()
    st.subheader("Load your own data", anchor=False)
    st.markdown("TrialForge reads **OMOP CDM** tables as CSV/TSV files (any header case). Required files: "
                + ", ".join(f"`{t}`" for t in datasets.REQUIRED) + ". "
                "`concept` and `concept_ancestor` come from your OMOP vocabulary download (Athena).")
    st.caption("Privacy: files are stored in the `data/` folder of the machine running this app and are never sent anywhere. "
               "Do not load patient-level data into an app that is hosted on a public server.")
    name = st.text_input("Name for this dataset", key="up_name", placeholder="e.g. Hospital X claims 2018-2023")
    mode = st.radio("What format is your data in?", ["OMOP tables: upload files", "OMOP tables: from a folder on this computer",
                                                       "Another format: map my columns"], key="up_mode")
    if mode.startswith("Another"):
        _mapper(study)
        return
    files: dict = {}
    if mode == "OMOP tables: upload files":
        ups = st.file_uploader("OMOP table files", type=["csv", "tsv", "txt"], accept_multiple_files=True, key="up_files")
        files = {u.name: u.getvalue() for u in ups or []}
    else:
        folder = st.text_input("Folder path", key="up_folder", placeholder=r"C:\data\omop_export")
        if folder.strip():
            from pathlib import Path
            fp = Path(folder.strip()).expanduser()
            if fp.is_dir():
                files = {f.name: f for f in fp.iterdir() if f.is_file()}
            else:
                st.error("That folder does not exist.")
    found = {datasets.match_table(n) for n in files} - {None}
    if files:
        miss = [t for t in datasets.REQUIRED if t not in found]
        st.caption(f"Recognised {len(found)} of {len(datasets.REQUIRED)} required tables" + (f"; still missing: {', '.join(miss)}" if miss else "."))
    if st.button("Load dataset", type="primary", disabled=not (name.strip() and files)):
        try:
            with st.spinner("Importing and validating…"):
                new = datasets.import_user_dataset(name, files)
        except datasets.SchemaError as e:
            st.error("Could not load this data:\n\n- " + "\n- ".join(e.issues))
        except Exception as e:
            st.error(f"Could not read the files ({type(e).__name__}: {str(e)[:200]}).")
        else:
            st.session_state["dataset_id"] = new.id
            st.session_state["flash"] = f"Loaded “{new.name}”."
            st.session_state["switch_dataset"] = True
            st.rerun()


_ROLE_HINTS = {"patients": ("patient", "person", "demog", "member"), "conditions": ("diag", "condition", "dx", "problem"),
               "drugs": ("drug", "rx", "medic", "pharm", "dispens", "prescr"), "visits": ("visit", "encounter", "admission"),
               "deaths": ("death", "mortal"), "observation": ("enrol", "observ", "coverage", "eligib")}


def _mapper(study: Study) -> None:
    st.markdown("Your data does not have to be OMOP. Upload your files, say which file plays which role and which column holds what; "
                "TrialForge converts it, tells you every assumption it had to make, and checks the result before you can use it.")
    ups = st.file_uploader("Data files (CSV, TSV, Excel or Parquet)", type=["csv", "tsv", "txt", "xlsx", "xls", "parquet"],
                           accept_multiple_files=True, key="mp_files")
    frames: dict = {}
    for u in ups or []:
        try:
            frames[u.name] = adapter.read_table(u.name, u.getvalue())
        except Exception as e:
            st.error(f"Could not read {u.name} ({type(e).__name__}: {str(e)[:120]}).")
    if not frames:
        st.caption("Roles: patients (one row per person, with sex and birth date or year), drug records, and diagnoses and/or visits. "
                   "Deaths and observation periods are optional. One file may hold several record types; filter it per role below.")
        return
    name = st.session_state.get("up_name", "")
    names = list(frames)
    roles: dict[str, adapter.RoleMap] = {}
    for role, title in adapter.ROLE_TITLES.items():
        req = role in adapter.REQUIRED_ROLES
        guess = next((n for n in names if any(h in n.lower() for h in _ROLE_HINTS[role])), None)
        with st.expander(title + ("  (required)" if req else "  (optional)"), expanded=req):
            opts = ["(not provided)"] + names
            default = opts.index(guess) if guess else (1 if len(names) == 1 else 0)
            f = st.selectbox("File", opts, index=default, key=f"mp_{role}_file")
            if f == "(not provided)":
                continue
            df = frames[f]
            sug = adapter.suggest_columns(df, role)
            cols = ["(none)"] + list(df.columns)
            chosen = {}
            grid = st.columns(3)
            for i, (key, label, rq) in enumerate(adapter.ROLE_COLUMNS[role]):
                pick = grid[i % 3].selectbox(label + (" *" if rq else ""), cols,
                                             index=cols.index(sug[key]) if key in sug else 0, key=f"mp_{role}_{f}_{key}")
                if pick != "(none)":
                    chosen[key] = pick
            fcol, fvals = None, []
            if st.checkbox("This file mixes record types: only use some rows", key=f"mp_{role}_{f}_filt"):
                fcol = st.selectbox("Column that tells the record type", list(df.columns), key=f"mp_{role}_{f}_fc")
                uniq = sorted(df[fcol].dropna().astype(str).unique())[:200]
                fvals = st.multiselect("Keep rows where it is one of", uniq, key=f"mp_{role}_{f}_fv")
            st.dataframe(df.head(5), hide_index=True, width="stretch")
            roles[role] = adapter.RoleMap(f, chosen, fcol, fvals)
    c1, c2, c3 = st.columns(3)
    dayfirst = c1.checkbox("Dates are day-first (31/12/2020)", key="mp_dayfirst")
    ch = list(adapter.HIERARCHY_PRESETS)
    ch_c = c2.selectbox("Diagnosis code groups", ch, key="mp_hc", help="Lets 'K25' include K25.1, K25.9, …")
    ch_d = c3.selectbox("Drug code groups", ch, key="mp_hd", help="Lets 'A10' include A10BA02, …")
    s1, s2 = st.columns(2)
    fem = s1.text_input("Values meaning female (comma separated)", "f, female, 2, woman", key="mp_fem")
    ipv = s2.text_input("Visit types that count as inpatient", "inpatient, ip, hospital, admission", key="mp_ipv")
    split = lambda t: tuple(x.strip().lower() for x in t.split(",") if x.strip())
    spec = adapter.AdapterSpec(roles, dayfirst, split(fem), ("m", "male", "1", "man"), split(ipv),
                               adapter.HIERARCHY_PRESETS[ch_c], adapter.HIERARCHY_PRESETS[ch_d])
    if st.button("Check my mapping", type="primary"):
        try:
            with st.spinner("Converting…"):
                tables, rep = adapter.convert(frames, spec)
            st.session_state["mp_report"] = (rep, {k: len(v) for k, v in tables.items()})
        except adapter.AdapterError as e:
            st.session_state.pop("mp_report", None)
            st.error("Fix these first:\n\n- " + "\n- ".join(e.issues))
    if "mp_report" in st.session_state:
        rep, counts = st.session_state["mp_report"]
        st.success("Mapping works. Rows per table: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
        for a in rep["assumptions"]:
            st.warning("Assumption: " + a)
        for w in rep["warnings"]:
            st.warning(w)
        if rep["dropped"]:
            st.caption("Dropped rows: " + ", ".join(f"{k}: {v:,}" for k, v in rep["dropped"].items()))
        if st.button("Import this dataset", disabled=not name.strip()):
            try:
                with st.spinner("Importing and validating…"):
                    info, _ = adapter.import_mapped(name, frames, spec)
            except (adapter.AdapterError, datasets.SchemaError) as e:
                st.error("Could not import:\n\n- " + "\n- ".join(e.issues))
                return
            st.session_state.pop("mp_report", None)
            st.session_state["dataset_id"] = info.id
            st.session_state["flash"] = f"Imported “{info.name}”."
            st.session_state["switch_dataset"] = True
            st.rerun()
        if not name.strip():
            st.caption("Give the dataset a name above to import it.")


def page_ask(study: Study) -> None:
    header("Define your study question", "Stage 2 of 8")
    flash()
    st.caption(f"Dataset: {study.info.name}")
    try:
        study.connection()
    except datasets.SchemaError as e:
        st.error("The dataset does not match the OMOP layout: " + "; ".join(e.issues))
        return
    except datasets.DatasetUnavailable:
        need(False, "This dataset is not available yet.", "data")
        return
    _builder(study)
    with st.expander("Or load a saved protocol file"):
        up = st.file_uploader("protocol.json", type="json", label_visibility="collapsed")
        if up is not None:
            try:
                study.set_protocol(Protocol.from_json(up.getvalue().decode()))
                st.session_state["flash"] = "Protocol loaded."
                go("protocol")
                st.rerun()
            except ValidationError as e:
                st.error("That file is not a valid protocol: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:4]))


# ===================================================================== question builder
def _picker(study: Study, key: str, domain: str, label: str, multi: bool, help_: str = "") -> list[tuple[str, int]]:
    """Search the dataset's own concepts and pick from them. Returns [(name, concept_id)]."""
    store = st.session_state.setdefault(f"pk_{key}", {})
    c1, c2 = st.columns([1, 2])
    term = c1.text_input(f"Search {label}", key=f"pks_{key}", help=help_ or "Type part of a name, e.g. 'aspirin' or 'bleed'.")
    hits = tools.search_concepts(study.connection(), term, domain, 25) if term.strip() else []
    opts = {f"{h['name']}  (id {h['concept_id']}, {h['patients']} patients)": h for h in hits}
    pick = c2.multiselect("Matches (click to add)" if multi else "Matches (pick one)", list(opts), key=f"pkm_{key}",
                          max_selections=None if multi else 1)
    for o in pick:
        store[opts[o]["concept_id"]] = opts[o]["name"]
    if not multi and pick:
        store.clear()
        store[opts[pick[0]]["concept_id"]] = opts[pick[0]]["name"]
    if store:
        keep = st.multiselect(f"Chosen: {label}", [f"{n} ({i})" for i, n in store.items()],
                              default=[f"{n} ({i})" for i, n in store.items()], key=f"pkc_{key}")
        for i, n in list(store.items()):
            if f"{n} ({i})" not in keep:
                store.pop(i)
    return [(n, i) for i, n in store.items()]


def _builder(study: Study) -> None:
    st.markdown("Compare two treatments for an outcome. Search the dataset's own concepts to choose the drugs, the outcome and "
                "what to adjust for; you then review and approve the protocol before anything runs.")
    st.caption("Search lists only concepts that exist in this dataset, with patient counts, so you can see up front what is answerable.")
    title = st.text_input("Study title", key="b_title", value=st.session_state.get("b_title", ""))
    question = st.text_area("Your research question", key="b_question", height=80,
                            placeholder="Among adults with <condition> starting <drug A> versus <drug B>, how do outcomes of <outcome> compare over <follow-up>?")
    st.markdown("**1. Treatment A**")
    a = _picker(study, "a", "drug", "drug A", multi=True, help_="Pick one or more codes that together define drug A.")
    a_name = st.text_input("Name for A", value=(a[0][0].split(" ")[0] if a else ""), key="b_aname")
    st.markdown("**2. Compare against**")
    vs = st.radio("Comparator", ["Another drug", "No treatment (patients who have not started drug A)"], horizontal=True,
                  key="b_vs", label_visibility="collapsed")
    untreated = vs.startswith("No treatment")
    b, b_name = [], ""
    if untreated:
        st.caption("Each person who starts drug A is compared with similar people, observed and eligible on that same date, "
                   "who have not started it. Those who start later are censored and re-weighted. This design is more exposed "
                   "to confounding than comparing two drugs; the design checks say so.")
    else:
        b = _picker(study, "b", "drug", "drug B", multi=True)
        b_name = st.text_input("Name for B", value=(b[0][0].split(" ")[0] if b else ""), key="b_bname")
    st.markdown("**3. Outcome (what you are looking for)**")
    o_kind = st.radio("Outcome is a", ["condition", "visit"], horizontal=True, key="b_okind")
    o = _picker(study, "o", o_kind, "outcome", multi=True)
    st.markdown("**4. Population (optional): only people with this condition**")
    pop = _picker(study, "pop", "condition", "population condition", multi=True)
    st.markdown("**5. Things to adjust for (confounders)**")
    cc = _picker(study, "cc", "condition", "conditions to adjust for", multi=True)
    dc = _picker(study, "dc", "drug", "drugs to adjust for", multi=True)
    c1, c2 = st.columns(2)
    fu = c1.number_input("Follow-up (days)", 7, 1825, 365, key="b_fu")
    age = c2.number_input("Minimum age", 0, 120, 18, key="b_age")
    problems = []
    if not question.strip() or len(question.strip()) < 5:
        problems.append("write your question")
    if not a:
        problems.append("pick drug A")
    if not b and not untreated:
        problems.append("pick drug B")
    if a and b and {i for _, i in a} & {i for _, i in b}:
        problems.append("drug A and drug B share a code")
    if not o:
        problems.append("pick an outcome")
    if problems:
        st.info("Still needed: " + ", ".join(problems) + ".")
    if st.button("Build protocol from my choices", type="primary", disabled=bool(problems)):
        try:
            prot = build_protocol(
                title=title or question[:80], question=question,
                drug_a=(a_name or a[0][0], [i for _, i in a]),
                drug_b=None if untreated else (b_name or b[0][0], [i for _, i in b]),
                outcome=(o[0][0], o_kind, [i for _, i in o]),
                population=(pop[0][0], [i for _, i in pop]) if pop else None,
                cond_confounders=[(n, [i]) for n, i in cc], drug_confounders=[(n, [i]) for n, i in dc],
                followup_days=int(fu), min_age=int(age))
        except ValidationError as e:
            st.error("Could not build the protocol: " + "; ".join(x["msg"] for x in e.errors()[:3]))
            return
        study.set_protocol(prot)
        study.trace.log("Protocol", "built_from_picks", protocol_hash=prot.content_hash()[:12])
        st.session_state["flash"] = "Protocol built from your choices. Review it, then approve."
        go("protocol")
        st.rerun()


# ===================================================================== 2. Protocol
def _ids(text: str) -> list[int]:
    return [int(x) for x in re.split(r"[,\s;]+", (text or "").strip()) if x]


def _terms(text: str) -> list[str]:
    return [t.strip() for t in (text or "").split(";") if t.strip()]


def _concept_row(prefix: str, ref: ConceptRef | None, domain: str, default_label: str):
    c1, c2, c3 = st.columns([2, 2, 3])
    label = c1.text_input("Label", ref.label if ref else default_label, key=f"{prefix}_label")
    ids = c2.text_input("Concept ids (comma separated)", ", ".join(map(str, ref.concept_ids)) if ref else "", key=f"{prefix}_ids")
    terms = c3.text_input("…or exact concept names (separate with ;)", "; ".join(ref.search_terms) if ref else "", key=f"{prefix}_terms")
    return label, ids, terms, domain


def _conf_frame(p: Protocol) -> pd.DataFrame:
    return pd.DataFrame([{
        "id": c.id, "label": c.label, "kind": c.kind,
        "concept_ids": ", ".join(map(str, c.concept.concept_ids)) if c.concept else "",
        "concept_names": "; ".join(c.concept.search_terms) if c.concept else "",
        "lookback_days": float(c.lookback_days) if c.lookback_days else None, "essential": c.essential}
        for c in p.confounders])


def page_protocol(study: Study) -> None:
    header("Review and approve the protocol", "Stage 3 of 8 · human approval gate")
    flash()
    if not need(study.protocol is not None, "Define your study question first.", "ask"):
        return
    p = study.protocol
    el = p.eligibility
    st.caption("Review the protocol, edit anything, then **save** and **approve**. Any later edit cancels the approval.")
    with st.form("protocol_form"):
        title = st.text_input("Title", p.title)
        question = st.text_area("Research question", p.question, height=80)
        st.subheader("Population and eligibility", anchor=False)
        c1, c2, c3, c4 = st.columns(4)
        min_age = c1.number_input("Minimum age", 0, 120, el.min_age)
        prior_obs = c2.number_input("Days of prior observation", 0, 3650, el.min_prior_observation_days)
        washout = c3.number_input("New-user washout (days)", 0, 3650, el.new_user_washout_days)
        po_on = c4.checkbox("Exclude prior outcome", value=el.exclude_prior_outcome_days is not None)
        po_days = c4.number_input("…in prior days", 1, 3650, el.exclude_prior_outcome_days or 365)
        has_pop = st.checkbox("Population defined by a condition", value=el.condition is not None)
        pop = _concept_row("pop", el.condition, "condition", "Condition")
        st.subheader("Treatment strategies (active comparator, new users)", anchor=False)
        sa = _concept_row("sa", p.strategy("A").drug, "drug", "Drug A")
        sa_name = st.text_input("Strategy A display name", p.strategy("A").label)
        b_untreated = st.checkbox("Comparator is NO treatment (drug versus no drug)", value=p.is_sequential,
                                  help="Patients who have not started drug A on the same date become the comparison group.")
        sb = _concept_row("sb", p.strategy("B").drug, "drug", "Drug B")
        sb_name = st.text_input("Strategy B display name", p.strategy("B").label)
        with st.expander("Drug versus no drug: settings", expanded=p.is_sequential):
            sq1, sq2, sq3 = st.columns(3)
            ctl_n = sq1.number_input("Comparators per initiator", 1, 20, p.sequential.controls_per_treated)
            per_d = sq2.number_input("Sampling period (days)", 7, 365, p.sequential.period_days)
            cens_on = sq3.checkbox("Censor comparators when they start the drug", value=p.sequential.censor_untreated_on_initiation)
        st.subheader("Time zero and follow-up", anchor=False)
        c1, c2, c3 = st.columns(3)
        rule = c1.selectbox("Time zero", ["first_initiation", "diagnosis_date"],
                            index=0 if p.time_zero.rule == "first_initiation" else 1,
                            format_func=lambda r: "First drug initiation (recommended)" if r == "first_initiation"
                            else "Diagnosis date (UNSAFE: assigns strategy from the future)")
        window = c2.number_input("Assignment window, days (diagnosis-date rule only)", 1, 730, p.time_zero.assignment_window_days)
        followup = c3.number_input("Follow-up days", 7, 1825, p.followup_days)
        st.subheader("Outcome", anchor=False)
        oc = p.outcome.concept
        out_domain = st.selectbox("Outcome type", ["condition", "visit"], index=0 if oc.domain == "condition" else 1)
        out = _concept_row("out", oc, out_domain, p.outcome.label)
        st.subheader("Baseline confounders (measured on or before time zero)", anchor=False)
        conf_df = st.data_editor(
            _conf_frame(p), num_rows="dynamic", width="stretch", key="conf_editor",
            column_config={
                "id": st.column_config.TextColumn("id", help="lowercase letters, digits, underscore", required=True),
                "label": st.column_config.TextColumn("label", required=True),
                "kind": st.column_config.SelectboxColumn("kind", options=["age", "sex", "race", "condition", "drug", "visit_count", "distinct_conditions"], required=True),
                "concept_ids": st.column_config.TextColumn("concept ids"),
                "concept_names": st.column_config.TextColumn("concept names (;)"),
                "lookback_days": st.column_config.NumberColumn("lookback days (blank = any time)", min_value=1),
                "essential": st.column_config.CheckboxColumn("essential"),
            })
        st.subheader("Analysis plan", anchor=False)
        c1, c2, c3 = st.columns(3)
        ids_now = [str(x) for x in conf_df["id"].dropna().tolist()]
        sg_opts = ["(none)"] + ids_now
        sg = c1.selectbox("Subgroup (yes/no split)", sg_opts, index=sg_opts.index(p.analysis.subgroup_confounder_id) if p.analysis.subgroup_confounder_id in sg_opts else 0)
        adj = c2.checkbox("Adjusted model (only if stable)", p.analysis.adjusted_model)
        ps = c3.checkbox("Propensity-score weighting (exploratory)", p.analysis.ps_weighting)
        assumptions = st.text_area("Assumptions (one per line)", "\n".join(p.assumptions), height=120)
        saved = st.form_submit_button("Save protocol", type="primary")

    if saved:
        try:
            def ref(t, domain):
                label, ids, terms, _ = t
                return ConceptRef(label=label, domain=domain, concept_ids=_ids(ids), search_terms=_terms(terms))
            confs = []
            for _, r in conf_df.iterrows():
                if not str(r["id"]).strip() or str(r["id"]) == "nan":
                    continue
                ids_, terms_ = _ids(str(r["concept_ids"]) if pd.notna(r["concept_ids"]) else ""), _terms(str(r["concept_names"]) if pd.notna(r["concept_names"]) else "")
                kind = r["kind"]
                concept = None
                if kind in ("condition", "drug") or (kind == "visit_count" and (ids_ or terms_)):
                    concept = ConceptRef(label=str(r["label"]), domain="visit" if kind == "visit_count" else kind, concept_ids=ids_, search_terms=terms_)
                lb = r["lookback_days"]
                confs.append(Confounder(id=str(r["id"]).strip(), label=str(r["label"]), kind=kind, concept=concept,
                                        lookback_days=int(lb) if pd.notna(lb) and lb else None, essential=bool(r["essential"])))
            new = Protocol.model_validate({
                "protocol_id": p.protocol_id, "title": title, "question": question,
                "eligibility": {"min_age": int(min_age), "condition": ref(pop, "condition").model_dump() if has_pop else None,
                                "condition_lookback_days": el.condition_lookback_days, "min_prior_observation_days": int(prior_obs),
                                "new_user_washout_days": int(washout), "exclude_prior_outcome_days": int(po_days) if po_on else None,
                                "require_followup_days": el.require_followup_days, "require_followup_visit_within_days": el.require_followup_visit_within_days},
                "strategies": [{"id": "A", "label": sa_name, "drug": ref(sa, "drug").model_dump()},
                               ({"id": "B", "label": sb_name, "untreated": True} if b_untreated else
                                {"id": "B", "label": sb_name, "drug": ref(sb, "drug").model_dump()})],
                "sequential": {"controls_per_treated": int(ctl_n), "period_days": int(per_d),
                               "censor_untreated_on_initiation": bool(cens_on)},
                "time_zero": {"rule": rule, "assignment_window_days": int(window)},
                "outcome": {"label": out[0], "concept": ref(out, out_domain).model_dump()},
                "followup_days": int(followup), "confounders": [c.model_dump() for c in confs],
                "analysis": {"subgroup_confounder_id": None if sg == "(none)" else sg, "adjusted_model": adj, "ps_weighting": ps},
                "assumptions": [a.strip() for a in assumptions.splitlines() if a.strip()]})
            if new.content_hash() == p.content_hash():
                st.info("No changes to save.")
            else:
                study.set_protocol(new)
                study.trace.log("Protocol", "researcher_edit", protocol_hash=new.content_hash()[:12])
                st.session_state["flash"] = "Protocol saved. Approval cleared: please approve again."
                st.rerun()
        except (ValidationError, ValueError) as e:
            msgs = [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()] if isinstance(e, ValidationError) else [str(e)]
            st.error("The protocol is not valid yet:\n\n- " + "\n- ".join(msgs[:8]))

    p = study.protocol
    st.divider()
    c1, c2 = st.columns([3, 2])
    with c1:
        if p.is_approved:
            st.success(f"Approved by **{p.approval.approved_by}** at {p.approval.approved_at}  ·  hash `{p.content_hash()[:12]}`")
        else:
            st.warning("Not approved. The cohort cannot be built until you approve this exact protocol.")
            name = st.text_input("Your name (recorded with the approval)", st.session_state.get("researcher", ""), key="researcher")
            if st.button("Approve protocol", type="primary", disabled=not name.strip()):
                study.approve(name)
                st.rerun()
    with c2:
        st.download_button("Download protocol.json", p.to_json(), "protocol.json", "application/json")
        with st.expander("Protocol JSON"):
            st.code(p.to_json(), language="json")
    next_button("protocol", disabled=not p.is_approved)


# ===================================================================== 3. Mapping
def page_mapping(study: Study) -> None:
    header("Ground the protocol in the data", "Stage 4 of 8 · feasibility")
    flash()
    if not need(study.protocol is not None, "Draft a protocol first.", "ask"):
        return
    if study.mapping is None:
        with st.spinner("Mapping agent inspecting the dataset…"):
            study.run_mapping()
    elif st.button("Re-run mapping"):
        study.run_mapping()
    m = study.mapping
    c = m.counts()
    color = {"READY": "green", "READY WITH GAPS": "amber", "BLOCKED": "red"}[m.verdict]
    st.markdown(f"**Feasibility:** {style.pill(color, m.verdict)}", unsafe_allow_html=True)
    style.tiles([(str(c["green"]), "green: found", "green"), (str(c["amber"]), "amber: thin / partial / ambiguous", "amber"),
                 (str(c["red"]), "red: not in data", "red"), (f"{m.coverage['n_persons']:,}", "people in dataset", None),
                 (f"{m.coverage['candidate_starters']:,}", "ever started either drug", None)])
    if m.blockers:
        st.error("**Cannot proceed:**\n\n" + "\n".join(f"- {b}" for b in m.blockers))
    st.caption(f"Records span {m.coverage['first_record']} to {m.coverage['last_record']}; observation ends by {m.coverage['last_observation_end']}.")
    df = m.to_frame()
    df.insert(0, " ", df["status"].map(style.ICON))
    df["missing dates"] = df["pct_missing_dates"].map(lambda x: "–" if pd.isna(x) else f"{x:.0%}")
    st.dataframe(df[[" ", "item", "status", "patients", "records", "missing dates", "message"]], hide_index=True, width="stretch")

    revs = study.suggested_revisions()
    if revs:
        st.subheader("Proposed revisions", anchor=False)
        for r in revs:
            a, b = st.columns([5, 1])
            a.markdown(f"**{r.id.replace('_', ' ').capitalize()}**  \n{r.description}")
            if b.button("Apply", key=f"rev_{r.id}"):
                study.apply_revision(r)
                st.session_state["flash"] = "Revision applied. The protocol is no longer approved: review it and approve again."
                go("protocol")
                st.rerun()
    fix = [i for i in m.items if i.candidates]
    if fix:
        st.subheader("Items with candidate concepts", anchor=False)
        st.caption("Nothing is chosen for you. Pick the concept that matches your clinical intent.")
        for i in fix:
            with st.expander(f"{style.ICON[i.status]} {i.label}"):
                for n, cnd in enumerate(i.candidates):
                    a, b = st.columns([5, 1])
                    a.write(f"**{cnd['name']}** · concept {cnd['concept_id']}" + (f" · matched '{cnd['term']}'" if cnd.get("term") else ""))
                    if b.button("Use", key=f"use_{i.key}_{cnd['concept_id']}_{n}"):
                        study.choose_concept(i.key, cnd["concept_id"], cnd.get("term"))
                        st.session_state["flash"] = "Concept chosen. Please re-approve the protocol."
                        go("protocol")
                        st.rerun()
    with st.expander("Concept explorer (search the dataset's vocabulary)"):
        d1, d2 = st.columns([1, 3])
        dom = d1.selectbox("Domain", ["condition", "drug", "visit"])
        txt = d2.text_input("Name contains", "ulcer")
        if txt.strip():
            res = tools.search_concepts(study.connection(), txt, dom)
            study.trace.log("Mapping", "tool:search_concepts", domain=dom, text=txt, results=len(res))
            st.dataframe(pd.DataFrame(res), hide_index=True, width="stretch") if res else st.write("No concept names contain that text.")
    next_button("mapping", disabled=m.verdict == "BLOCKED" or not study.protocol.is_approved)
    if not study.protocol.is_approved:
        st.caption("Approve the protocol first (stage 2).")


# ===================================================================== 4. Cohort
def page_cohort(study: Study) -> None:
    header("Build the cohort", "Stage 5 of 8 · deterministic filters")
    if not need(study.protocol is not None and study.protocol.is_approved, "The protocol must be approved before a cohort can be built.", "protocol"):
        return
    if not need(study.mapping is not None and study.mapping.verdict != "BLOCKED", "Mapping must run and must not be blocked.", "mapping"):
        return
    if study.cohort is None:
        if st.button("Build cohort", type="primary"):
            with st.spinner("Cohort agent applying approved rules…"):
                study.build_cohort()
                study.run_design_checks()
            st.rerun()
        return
    co, p = study.cohort, study.protocol
    a_l, b_l = p.strategy("A").label, p.strategy("B").label
    n = co.arm_n()
    fu = study.diag["followup"]
    style.tiles([(f"{n['A']:,}", a_l, None), (f"{n['B']:,}", b_l, None),
                 (style.pct(fu["A"]["full_followup"], 0), f"{a_l.split(' (')[0]}: full follow-up", None),
                 (style.pct(fu["B"]["full_followup"], 0), f"{b_l.split(' (')[0]}: full follow-up", None),
                 (str(len(co.skipped)), "covariates not measurable", "amber" if co.skipped else "green")])
    st.subheader("Patient flow", anchor=False)
    st.plotly_chart(charts.attrition_fig(co.attrition, a_l, b_l), width="stretch")
    att = co.attrition.copy()
    att["future"] = att["uses_future_info"].map({True: "⚠ uses future information", False: ""})
    cols = ["step", "label", "n_total", "n_A", "n_B", "excluded_total"] + (["added_total"] if att["added_total"].any() else []) + ["reason_code", "future"]
    st.dataframe(att[cols].rename(columns={
        "step": "Step", "label": "Rule", "n_total": "Left", "n_A": "A", "n_B": "B", "excluded_total": "Excluded",
        "added_total": "Added", "reason_code": "Reason code", "future": ""}), hide_index=True, width="stretch")
    rows = co.attrition.to_dict("records")
    ok = all(b["n_total"] == a["n_total"] - b["excluded_total"] + b.get("added_total", 0) for a, b in zip(rows[:-1], rows[1:]))
    st.caption("✓ Counts reconcile at every step (previous − excluded + added = remaining)." if ok else "⚠ Attrition does not reconcile.")
    if p.is_sequential:
        d = co.design
        st.caption(f"Drug versus no drug: {d['distinct_persons']:,} different people make up {len(co.df):,} person-trials "
                   f"(a person can be a comparator on several dates). {d['pct_comparators_initiated_later']:.0%} of comparators "
                   "start the drug during follow-up and are censored then.")
    st.subheader("Were the groups alike before starting?", anchor=False)
    base = pd.DataFrame(study.diag["baseline"])
    st.caption("Standardised mean difference (SMD) above 0.10 means the groups differ on that factor. Binary factors show % of patients; others show the mean.")
    show = base[["label", "A", "B", "smd"] + (["smd_weighted"] if "smd_weighted" in base else [])].rename(
        columns={"label": "Factor", "A": a_l.split(" (")[0], "B": b_l.split(" (")[0], "smd": "SMD", "smd_weighted": "SMD after weighting"})
    imb = set(base.loc[base["imbalanced"], "label"])
    sty = show.style.format({show.columns[1]: "{:.1f}", show.columns[2]: "{:.1f}", "SMD": "{:.2f}", **({"SMD after weighting": "{:.3f}"} if "SMD after weighting" in show else {})}) \
        .apply(lambda r: ["background-color: rgba(179,38,30,.16)" if r["Factor"] in imb else "" for _ in r], axis=1)
    l2, r2 = st.columns([2, 3])
    l2.dataframe(sty, hide_index=True, width="stretch")
    r2.plotly_chart(charts.balance_fig(study.diag["baseline"]), width="stretch")
    if co.skipped:
        with st.expander(f"{len(co.skipped)} planned covariate(s) skipped because the data cannot supply them", expanded=True):
            st.dataframe(pd.DataFrame(co.skipped).rename(columns={"id": "id", "label": "Covariate", "reason": "Why"}), hide_index=True, width="stretch")
    with st.expander("Row-level exclusion reasons"):
        if len(co.exclusions):
            st.dataframe(co.exclusions.groupby(["step", "reason"]).size().reset_index(name="patients"), hide_index=True, width="stretch")
            st.download_button("Download exclusions.csv", co.exclusions.to_csv(index=False), "exclusions.csv", "text/csv")
        else:
            st.write("No patients were excluded.")
    st.download_button("Download cohort.csv", co.df.to_csv(index=False), "cohort.csv", "text/csv")
    next_button("cohort")


# ===================================================================== 5. Challenge
def page_challenge(study: Study) -> None:
    header("Design checks", "Stage 6 of 8 · bias checks")
    flash()
    if not need(study.cohort is not None, "Build the cohort first.", "cohort"):
        return
    if not study.design_checks:
        study.run_design_checks()
    ch = study.design_checks
    s = {k: sum(1 for c in ch if c.status == k) for k in ("pass", "warn", "fail")}
    style.tiles([(str(s["pass"]), "pass", "pass"), (str(s["warn"]), "warn", "warn"), (str(s["fail"]), "fail", "fail")])
    if s["fail"]:
        st.error("This design has failures that make the comparison unreliable. Review the proposed revisions below.")
    st.caption("These checks look at the design and the baseline data. They never certify that a comparison is causally valid.")
    style.checks(sorted(ch, key=lambda c: {"fail": 0, "warn": 1, "pass": 2}[c.status]))
    revs = [r for r in study.suggested_revisions() if r.source and r.source != "mapping"]
    if revs:
        st.subheader("Proposed revisions", anchor=False)
        for r in revs:
            a, b = st.columns([5, 1])
            a.markdown(f"**{r.id.replace('_', ' ').capitalize()}**  \n{r.description}")
            if b.button("Apply", key=f"crev_{r.id}"):
                study.apply_revision(r)
                st.session_state["flash"] = "Revision applied. Review the protocol and approve it again, then re-run."
                go("protocol")
                st.rerun()
    next_button("challenge")


# ===================================================================== 6. Results
def page_results(study: Study) -> None:
    header("Descriptive results", "Stage 7 of 8 · exploratory, no causal claim")
    if not need(study.cohort is not None, "Build the cohort first.", "cohort"):
        return
    if study.analysis is None:
        with st.spinner("Computing outcomes…"):
            study.run_analysis()
    an, p = study.analysis, study.protocol
    a_l, b_l = p.strategy("A").label, p.strategy("B").label
    style.verdict(study.headline)
    ex = study.explain()
    if ex:
        st.info("**Plain-language explanation (live model):** " + ex)
    arms = an["arms"]
    style.tiles([(style.pct(arms["A"]["risk"]), f"{a_l.split(' (')[0]}: {arms['A']['events']:,}/{arms['A']['n']:,} had the outcome", None),
                 (style.pct(arms["B"]["risk"]), f"{b_l.split(' (')[0]}: {arms['B']['events']:,}/{arms['B']['n']:,} had the outcome", None),
                 (f"{an['crude']['rr']:.2f}" if an["crude"]["rr"] else "n/a", "unadjusted risk ratio", None),
                 (f"{an['adjusted']['rr']:.2f}" if an["adjusted"].get("rr") else "n/a", "adjusted risk ratio", None)])
    forest = [{"label": "All patients (raw)", "sub": f"A {arms['A']['events']}/{arms['A']['n']} · B {arms['B']['events']}/{arms['B']['n']}", "raw": True,
               **{k: an["crude"][k] for k in ("rr", "lo", "hi")}}]
    for s in (an.get("subgroup") or {}).get("strata", []):
        forest.append({"label": s["name"], "sub": f"A {s['A']['events']}/{s['A']['n']} · B {s['B']['events']}/{s['B']['n']}", "rr": s["rr"], "lo": s["lo"], "hi": s["hi"]})
    if an["adjusted"].get("status") == "estimated":
        forest.append({"label": "Adjusted for measured factors", **{k: an["adjusted"][k] for k in ("rr", "lo", "hi")}})
    if an["ipw"].get("status") == "estimated":
        forest.append({"label": "Propensity-score weighted", **{k: an["ipw"][k] for k in ("rr", "lo", "hi")}})
    st.plotly_chart(charts.forest_fig(forest), width="stretch")
    for key, label in (("adjusted", "Adjusted model"), ("ipw", "Propensity-score weighting")):
        r = an[key]
        if r.get("status") == "not_estimated":
            st.warning(f"**{label} not estimated:** {r['reason']}.")
    st.plotly_chart(charts.km_fig(an["km"], p.followup_days, a_l, b_l), width="stretch")
    if p.is_sequential:
        sq = an["sequential"]
        st.caption("Risks are cumulative incidence at day %d. Comparators are censored when they start the drug and re-weighted by their "
                   "baseline covariates over time; ranges come from %d bootstrap resamples of people. Shaded bands show the same ranges." % (p.followup_days, sq["bootstrap_reps"]))
        aa = sq["as_assigned"]
        with st.expander("Sensitivity: as assigned (comparators who start the drug are not censored)"):
            c, ad = aa["crude"], aa["adjusted"]
            st.markdown(f"Unadjusted risk ratio **{c['rr']:.2f}** ({c['lo']:.2f} to {c['hi']:.2f})" if c["rr"] else "Not estimable.")
            if ad.get("status") == "estimated":
                st.markdown(f"Propensity-weighted risk ratio **{ad['rr']:.2f}** ({ad['lo']:.2f} to {ad['hi']:.2f})")
            st.caption("This analysis keeps later initiators in the comparison group, so it is usually pulled towards no difference.")
    else:
        st.caption(f"Observed risk counts patients censored before day {p.followup_days} as event-free; the Kaplan–Meier curve accounts for censoring "
                   f"(A {style.pct(arms['A']['km_risk'])}, B {style.pct(arms['B']['km_risk'])}).")
    st.subheader("Result checks", anchor=False)
    style.checks(sorted(study.result_checks, key=lambda c: {"fail": 0, "warn": 1, "pass": 2}[c.status]))
    st.subheader("Limitations", anchor=False)
    for x in p.assumptions + [config.CAUSAL_STATEMENT]:
        st.markdown(f"- {x}")
    next_button("results")


# ===================================================================== 7. Export
def page_export(study: Study) -> None:
    header("Export the study package", "Stage 8 of 8")
    if not need(study.analysis is not None, "Run the analysis first.", "results"):
        return
    out = config.OUTPUT_DIR / study.info.id
    if st.button("Generate package", type="primary") or st.session_state.get("exported") == study.protocol.content_hash():
        with st.spinner("Writing files…"):
            paths = study.export(out)
        st.session_state["exported"] = study.protocol.content_hash()
        st.success(f"Wrote {len(paths)} files to `{out}`")
        cols = st.columns(3)
        mime = {".json": "application/json", ".csv": "text/csv", ".html": "text/html", ".zip": "application/zip", ".jsonl": "application/json"}
        for i, (name, pth) in enumerate(paths.items()):
            cols[i % 3].download_button(name, pth.read_bytes(), name, mime.get(pth.suffix, "application/octet-stream"), key=f"dl_{name}")
        t1, t2 = st.tabs(["Report preview", "Reproducibility manifest"])
        with t1:
            st.iframe(paths["report.html"].read_text(), height=900)
            st.caption("Open report.html in a browser and use Print → Save as PDF for a PDF copy.")
        with t2:
            st.json(json.loads(paths["manifest.json"].read_text()), expanded=1)
    else:
        st.write("Creates the protocol, mapping report, attrition and exclusions, cohort, checks, results, methods log, "
                 "an HTML report and a manifest that records the data fingerprint, protocol hash, thresholds, code hashes and seed.")


# ===================================================================== About
def page_about(study: Study) -> None:
    header("Methods and limits", "Read before reporting results")
    st.markdown(f"""
**{config.POSITIONING}**

### What is guaranteed
- **Human in the loop.** The cohort cannot be built until a person approves the exact protocol; any edit cancels approval.
- **No invented fields.** Every concept is matched by explicit id or exact name. Unmatched items are red and never fuzzily mapped.
- **No arbitrary code.** Agents call fixed, parameterised filter functions and read-only tools. Nothing generated is executed.
- **Time-zero discipline.** Eligibility, assignment and follow-up start together; baseline covariates use only records on or before time zero.
- **Reconciling counts.** Every cohort step satisfies *previous − excluded = remaining*, with a reason code per patient.
- **Reproducible.** Fixed seed, data fingerprint, protocol hash, code hashes and thresholds go in `manifest.json`; the same inputs give the same results hash.
- **Honest wording.** No check or report ever says causal validity is confirmed. This is tested.

### What it cannot do
- It cannot show that a drug works or is safe, correct for unmeasured confounding, or replace a biostatistician and clinician.
- Results depend entirely on the data's quality and coverage. Use on real patient data needs your organisation's privacy and security review, clinical oversight and a validation plan.

### Privacy
All processing is local. No patient data leaves the machine. The optional live LLM receives only the question text, concept names and
check summaries, never patient records, and is off unless you enable it and provide a key.

### Method references
Hernán & Robins, *Target trial emulation* (BMJ 2022); *Starting right: aligning eligibility and treatment assignment at time zero* (BMJ 2026);
TARGET reporting guideline (JAMA 2025).
""")
