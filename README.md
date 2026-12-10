# TrialForge

Agentic target-trial emulation on OMOP data: draft a protocol, approve it, map concepts, build a
cohort with reconciling attrition, challenge the design, analyse, and export a reproducible package.
**Not a causal-validity tool.** Results are associations under stated assumptions; the data are synthetic.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py          # the app
python -m trialforge fetch-eunomia   # optional: download OHDSI Eunomia GiBleed (needs internet)
python -m trialforge run      # CLI pipeline
python -m trialforge lab      # acceptance suite on seeded datasets with planted flaws
python -m trialforge generate # synthetic scenarios
pytest                        # tests
```

## How to use it
1. **Data** – load your OMOP CDM tables (upload files, or point to a folder). Required: person, observation_period,
   condition_occurrence, drug_exposure, visit_occurrence, death, concept, concept_ancestor. Data stays on the machine
   running the app. Data not in OMOP format (CSV/TSV/Excel/Parquet)? Choose **Another format: map my columns**, assign
   file columns to roles (patients, diagnoses, drugs, visits...), check the mapping and import. Missing observation
   periods are derived from first/last record and flagged as an assumption. (Sample datasets, including
   `synth_untreated` for drug-vs-no-drug, are in the sidebar dropdown.)
2. **Study question** – write your question and pick the two drugs, the outcome, an optional population and the
   confounders by searching the dataset's own concepts (with patient counts). Compare against another drug, or
   against **no treatment** (risk-set / sequential-trial design: each initiator is matched to untreated comparators on the
   same date; comparators who later start the drug are censored and reweighted; 95% ranges via person-level bootstrap,
   so it takes tens of seconds). Drug-vs-no-drug is more exposed to confounding by indication than drug-vs-drug.
3. **Protocol** – review, edit and approve. Approval is bound to the protocol's content hash; any edit voids it.
4. **Data mapping** – green/amber/red; unmappable confounders are shown, never silently dropped.
5. **Cohort** – attrition per step, reconciling to the person; baseline balance.
6. **Design checks** – 12 checks (time zero, immortal time, future-conditioned inclusion, balance, overlap...).
7. **Results** – crude vs adjusted vs weighted risk ratios, subgroup, cumulative incidence. Never causal wording.
8. **Export** – HTML report, manifest (data fingerprint, protocol hash, code hashes), zip package.

## Design guardrails
Fixed SQL templates over whitelisted tables (no generated code); human approval gate; no causal claims
(forbidden phrases tested); synthetic-data banner; identical inputs give an identical results hash.

## Live LLM mode
Default is a deterministic demo provider. An Anthropic provider exists (`pip install anthropic`, set
`ANTHROPIC_API_KEY`, toggle in sidebar) but **has not been tested live**.

## Deploying
- **Locally / on your own server (recommended for real data):** `docker build -t trialforge .` then
  `docker run -p 8501:8501 -v trialforge_data:/app/data trialforge`, and open http://localhost:8501.
- **Streamlit Community Cloud / Render / Railway:** push this folder to a GitHub repository, point the service at `app.py`
  (Render/Railway can use the Dockerfile). **Public hosting is for sample data only** - uploaded files are stored on the
  host's disk and there is no login. For real patient data, deploy privately behind your organisation's authentication.
