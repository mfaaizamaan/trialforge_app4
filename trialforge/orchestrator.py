"""The Study orchestrator: four agents (Protocol, Mapping, Cohort, Methodology) behind one object.

The same object drives the Streamlit app, the CLI and the scenario lab, so all three always agree.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from . import analysis as analysis_mod
from . import config, datasets, llm, mapping, methodology, templates, tools
from .cohort import CohortResult, build_cohort
from .revisions import Revision, apply_revision
from .schemas import ConceptRef, Protocol
from .trace import Trace

STAGES = ["data", "ask", "protocol", "mapping", "cohort", "challenge", "results", "export"]


class Study:
    def __init__(self, dataset_id: str = "eunomia_gibleed", seed: int = config.SEED,
                 provider: llm.LLMProvider | None = None, allow_download: bool = False) -> None:
        self.info = datasets.resolve(dataset_id)
        self.seed = seed
        self.provider = provider or llm.DemoProvider()
        self.allow_download = allow_download
        self.trace = Trace()
        self.con = None
        self.protocol: Protocol | None = None
        self._reset_downstream()
        self.trace.log("Orchestrator", "start_study", dataset=dataset_id, seed=seed, mode=self.provider.name)

    # ------------------------------------------------------------------ state
    def _reset_downstream(self) -> None:
        self.mapping: mapping.MappingReport | None = None
        self.cohort: CohortResult | None = None
        self.diag: dict | None = None
        self.design_checks: list[methodology.Check] = []
        self.analysis: dict | None = None
        self.result_checks: list[methodology.Check] = []
        self.headline: str | None = None

    @property
    def mode_label(self) -> str:
        return ("LIVE LLM: " + getattr(self.provider, "model", "model")) if self.provider.live \
            else "Rule-based workflow (no LLM)"

    def stage_done(self) -> dict[str, bool]:
        return {"data": self.con is not None, "ask": self.protocol is not None, "protocol": bool(self.protocol and self.protocol.is_approved),
                "mapping": self.mapping is not None, "cohort": self.cohort is not None,
                "challenge": bool(self.design_checks), "results": self.analysis is not None,
                "export": self.analysis is not None}

    # ------------------------------------------------------------------ data
    def connection(self):
        if self.con is None:
            with self.trace.step("Data", "load_dataset", dataset=self.info.id) as d:
                datasets.ensure(self.info, seed=self.seed, allow_download=self.allow_download)
                self.con = datasets.connect(self.info)
                d["tables"] = {t["table"]: t["rows"] for t in datasets.table_summary(self.con)}
        return self.con

    # ------------------------------------------------------------------ Protocol agent
    def draft_protocol(self, question: str | None = None) -> Protocol:
        """Protocol agent: structured draft, validated by schema. Needs researcher approval before use."""
        if not self.info.template_id:
            raise ValueError("This dataset has no starter protocol. Define the study on the Study page.")
        base = templates.get_template(self.info.template_id)
        draft, how = base, "template"
        if self.provider.live and question and question.strip() != base.question:
            con = self.connection()
            candidate, err = self._llm_protocol(question, base, con)
            if candidate is not None:
                draft, how = candidate, "live LLM draft (schema-validated)"
            else:
                how = f"template fallback (LLM draft rejected: {err})"
        elif question and question.strip() and question.strip() != base.question:
            draft = base.model_copy(update={"question": question.strip()[:600]})
            how = "template structure with the researcher's question text"
        self.trace.log("Protocol", "draft_protocol", source=how, protocol_hash=draft.content_hash()[:12])
        self.set_protocol(draft)
        return self.protocol

    def _llm_protocol(self, question: str, base: Protocol, con) -> tuple[Protocol | None, str]:
        system = ("You design target-trial protocols. Reply with ONE JSON object that follows the example's schema "
                  "exactly. Use only concept ids or exact concept names from the provided list. Do not add "
                  "causal claims.")
        names = [c["name"] for d in ("condition", "drug") for c in tools.search_concepts(con, "", d, limit=60)]
        user = (f"Research question: {question}\n\nAvailable concept names (sample): {names[:80]}\n\n"
                f"Example protocol JSON:\n{base.to_json(0)}")
        err = "no response"
        for attempt in range(2):
            data = llm.extract_json(self.provider.complete(system, user))
            if data is None:
                err = "response was not JSON"
                continue
            data.pop("approval", None)
            try:
                p = Protocol.model_validate(data)
                self.trace.log("Protocol", "llm_validate", attempt=attempt + 1)
                return p, ""
            except ValidationError as e:
                err = str(e.errors()[0]["msg"])[:120]
                user += f"\n\nYour previous JSON failed validation: {err}. Fix it and return the full JSON."
        return None, err

    def set_protocol(self, protocol: Protocol) -> None:
        """Install a (possibly edited) protocol. Changed content invalidates approval and all results."""
        if self.protocol is None or protocol.content_hash() != self.protocol.content_hash():
            self._reset_downstream()
        self.protocol = protocol

    def approve(self, by: str) -> Protocol:
        assert self.protocol is not None, "no protocol"
        self.protocol = self.protocol.approved(by)
        self.trace.log("Protocol", "researcher_approval", approved_by=self.protocol.approval.approved_by,
                       protocol_hash=self.protocol.content_hash()[:12])
        return self.protocol

    def apply_revision(self, rev: Revision) -> Protocol:
        assert self.protocol is not None
        new = apply_revision(self.protocol, rev)
        self.trace.log(rev.source or "Revision", "apply_revision", revision=rev.id, revision_action=rev.action,
                       params=rev.params, note="protocol is now unapproved; researcher must re-approve")
        self._reset_downstream()
        self.protocol = new
        return new

    def choose_concept(self, key: str, concept_id: int, term: str | None = None) -> Protocol:
        """Researcher resolves an ambiguous or missing concept by picking an id (never automatic)."""
        assert self.protocol is not None
        p = self.protocol.unapproved()

        def fix(ref: ConceptRef) -> ConceptRef:
            terms = [t for t in ref.search_terms if term is None or t.lower() != term.lower()]
            return ref.model_copy(update={"concept_ids": sorted(set(ref.concept_ids) | {int(concept_id)}),
                                          "search_terms": terms})
        if key == "population":
            p = p.model_copy(update={"eligibility": p.eligibility.model_copy(update={"condition": fix(p.eligibility.condition)})})
        elif key in ("strategy_A", "strategy_B"):
            strat = [s.model_copy(update={"drug": fix(s.drug)}) if f"strategy_{s.id}" == key else s for s in p.strategies]
            p = p.model_copy(update={"strategies": strat})
        elif key == "outcome":
            p = p.model_copy(update={"outcome": p.outcome.model_copy(update={"concept": fix(p.outcome.concept)})})
        elif key.startswith("cov:"):
            cid = key.split(":", 1)[1]
            conf = [c.model_copy(update={"concept": fix(c.concept)}) if c.id == cid and c.concept else c for c in p.confounders]
            p = p.model_copy(update={"confounders": conf})
        p = Protocol.model_validate(p.model_dump())
        self.trace.log("Mapping", "researcher_chose_concept", item=key, concept_id=int(concept_id))
        self._reset_downstream()
        self.protocol = p
        return p

    # ------------------------------------------------------------------ Mapping agent
    def run_mapping(self) -> mapping.MappingReport:
        assert self.protocol is not None, "draft a protocol first"
        con = self.connection()
        with self.trace.step("Mapping", "map_protocol_to_schema", protocol_hash=self.protocol.content_hash()[:12]) as d:
            self.mapping = mapping.run_mapping(con, self.protocol)
            d.update(self.mapping.counts() | {"verdict": self.mapping.verdict})
        return self.mapping

    def suggested_revisions(self) -> list[Revision]:
        revs = mapping.suggest_revisions(self.mapping, self.protocol) if self.mapping else []
        for c in self.design_checks + self.result_checks:
            if c.revision and c.status != "pass" and all(r.id != c.revision.id for r in revs):
                revs.append(c.revision)
        return revs

    # ------------------------------------------------------------------ Cohort agent
    def build_cohort(self) -> CohortResult:
        assert self.protocol is not None and self.mapping is not None, "run mapping first"
        with self.trace.step("Cohort", "build_cohort", protocol_hash=self.protocol.content_hash()[:12]) as d:
            self.cohort = build_cohort(self.connection(), self.protocol, self.mapping, seed=self.seed)
            d["n"] = self.cohort.arm_n()
            d["steps"] = len(self.cohort.attrition)
            d["skipped_covariates"] = [s["id"] for s in self.cohort.skipped]
        return self.cohort

    # ------------------------------------------------------------------ Methodology agent
    def run_design_checks(self) -> list[methodology.Check]:
        assert self.cohort is not None and self.mapping is not None and self.protocol is not None
        with self.trace.step("Methodology", "design_checks") as d:
            self.diag = analysis_mod.design_diagnostics(self.cohort)
            self.design_checks = methodology.design_checks(self.protocol, self.mapping, self.cohort, self.diag)
            d.update(methodology.summary(self.design_checks))
        return self.design_checks

    def run_analysis(self) -> dict:
        assert self.cohort is not None and self.protocol is not None
        if self.diag is None:
            self.run_design_checks()
        with self.trace.step("Analysis", "descriptive_outcomes") as d:
            self.analysis = analysis_mod.analyse(self.cohort, self.protocol, self.diag)
            self.result_checks = methodology.outcome_checks(self.protocol, self.cohort, self.analysis)
            self.headline = methodology.headline(self.protocol, self.analysis, self.result_checks)
            d["crude_rr"] = self.analysis["crude"]["rr"]
            d.update({"result_" + k: v for k, v in methodology.summary(self.result_checks).items()})
        return self.analysis

    def explain(self) -> str | None:
        """Optional plain-language explanation from a live model. None in demo mode."""
        if not self.provider.live:
            return None
        flagged = [{"title": c.title, "status": c.status, "rationale": c.rationale}
                   for c in self.design_checks + self.result_checks if c.status != "pass"]
        text = self.provider.complete(
            "Explain these study-design warnings to a clinician in plain language, in under 180 words. "
            "Never claim causality, validity, safety or efficacy, and never recommend treatment.", json.dumps(flagged))
        if text and llm.is_safe_text(text):
            self.trace.log("Methodology", "llm_explanation", chars=len(text))
            return text
        self.trace.log("Methodology", "llm_explanation", "rejected", reason="empty or unsafe wording")
        return None

    def run_all(self, approve_by: str | None = None) -> "Study":
        if self.protocol is None:
            self.draft_protocol()
        if approve_by and not self.protocol.is_approved:
            self.approve(approve_by)
        self.run_mapping()
        self.build_cohort()
        self.run_design_checks()
        self.run_analysis()
        return self

    # ------------------------------------------------------------------ export
    def all_checks(self) -> list[methodology.Check]:
        return self.design_checks + self.result_checks

    def checks_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"stage": c.stage, "check": c.title, "status": c.status, "rationale": c.rationale,
                              "evidence": json.dumps(c.evidence), "proposed_revision": c.revision.description if c.revision else ""}
                             for c in self.all_checks()])

    def results_core(self) -> dict:
        """Numbers used for the reproducibility hash (rounded so float noise cannot change it)."""
        a = self.analysis or {}

        def rnd(x):
            if isinstance(x, float):
                return round(x, 9)
            if isinstance(x, dict):
                return {k: rnd(v) for k, v in x.items()}
            if isinstance(x, list):
                return [rnd(v) for v in x]
            return x
        return rnd({"arms": a.get("arms"), "crude": a.get("crude"), "subgroup": a.get("subgroup"),
                    "adjusted": a.get("adjusted"), "ipw": {k: v for k, v in (a.get("ipw") or {}).items() if k != "method"},
                    "attrition": self.cohort.attrition.drop(columns=[]).to_dict("records") if self.cohort else None})

    def manifest(self) -> dict:
        code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                for p in sorted(Path(__file__).parent.glob("*.py"))}
        pkgs = {}
        for m in ("duckdb", "pandas", "numpy", "statsmodels", "pydantic", "scipy"):
            try:
                pkgs[m] = __import__(m).__version__
            except Exception:
                pkgs[m] = "?"
        thresholds = {k: getattr(config, k) for k in dir(config) if k.isupper() and isinstance(getattr(config, k), (int, float))}
        return {
            "trialforge_version": config.VERSION, "seed": self.seed,
            "dataset": {"id": self.info.id, "name": self.info.name, "synthetic": True,
                        "fingerprint_sha256": datasets.fingerprint(self.info),
                        "row_counts": {t["table"]: t["rows"] for t in datasets.table_summary(self.connection())}},
            "protocol": {"id": self.protocol.protocol_id, "content_hash_sha256": self.protocol.content_hash(),
                         "approved": self.protocol.is_approved,
                         "approved_by": self.protocol.approval.approved_by if self.protocol.approval else None,
                         "approved_at": self.protocol.approval.approved_at if self.protocol.approval else None},
            "mode": {"label": self.mode_label, "live_llm": self.provider.live},
            "thresholds": thresholds, "code_hashes": code,
            "environment": {"python": sys.version.split()[0], "platform": platform.system(), "packages": pkgs},
            "results_hash_sha256": hashlib.sha256(json.dumps(self.results_core(), sort_keys=True, default=str).encode()).hexdigest(),
            "counts": {"cohort": self.cohort.arm_n() if self.cohort else None,
                       "mapping": self.mapping.counts() if self.mapping else None,
                       "design_checks": methodology.summary(self.design_checks) if self.design_checks else None},
            "warnings": [f"{c.title}: {c.rationale}" for c in self.all_checks() if c.status != "pass"],
            "disclaimer": config.POSITIONING,
        }

    def export(self, out_dir: str | Path) -> dict[str, Path]:
        from .report import build_report_html
        assert self.analysis is not None, "run the analysis first"
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        files = {
            "protocol.json": self.protocol.to_json(),
            "mapping_report.csv": self.mapping.to_frame().to_csv(index=False),
            "attrition.csv": self.cohort.attrition.to_csv(index=False),
            "exclusions.csv": self.cohort.exclusions.to_csv(index=False),
            "cohort.csv": self.cohort.df.to_csv(index=False),
            "checks_report.csv": self.checks_frame().to_csv(index=False),
            "results.json": json.dumps({"headline": self.headline, **self.analysis_json()}, indent=2),
            "methods_log.jsonl": self.trace.to_jsonl(),
        }
        paths = {}
        for name, text in files.items():
            (out / name).write_text(text)
            paths[name] = out / name
        (out / "report.html").write_text(build_report_html(self))
        paths["report.html"] = out / "report.html"
        (out / "manifest.json").write_text(json.dumps(self.manifest(), indent=2))
        paths["manifest.json"] = out / "manifest.json"
        self.trace.log("Report", "export", files=sorted(paths))
        (out / "methods_log.jsonl").write_text(self.trace.to_jsonl())
        with zipfile.ZipFile(out / "trialforge_study_package.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name, pth in paths.items():
                z.write(pth, name)
        paths["trialforge_study_package.zip"] = out / "trialforge_study_package.zip"
        return paths

    def analysis_json(self) -> dict:
        a = json.loads(json.dumps(self.analysis, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return a
