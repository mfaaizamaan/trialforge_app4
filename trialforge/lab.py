"""Scenario lab: the proposal's acceptance suite. Runs seeded flawed / clean designs through the full
pipeline and checks that each planted defect is caught with the right warning."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from . import datasets, mapping
from .orchestrator import Study
from .revisions import apply_revision
from .schemas import Protocol


@dataclass
class Expectation:
    name: str
    passed: bool
    detail: str


@dataclass
class CaseResult:
    case: str
    dataset: str
    description: str
    expectations: list[Expectation] = field(default_factory=list)
    observed: dict = field(default_factory=dict)
    skipped: str | None = None

    @property
    def passed(self) -> bool:
        return self.skipped is None and all(e.passed for e in self.expectations)


def _status(study: Study, check_id: str) -> str | None:
    return next((c.status for c in study.all_checks() if c.id == check_id), None)


def _make(dataset_id: str, seed: int, edit: Callable[[Protocol], Protocol] | None = None,
          accept_limitation: bool = False) -> Study:
    st = Study(dataset_id, seed=seed)
    p = st.draft_protocol()
    if edit:
        p = edit(p)
        st.set_protocol(p)
    if accept_limitation:
        st.run_mapping()
        for rev in st.suggested_revisions():
            if rev.id == "drop_essential_confounder":
                st.apply_revision(rev)
        for rev in st.suggested_revisions():
            if rev.id == "drop_unmappable":
                st.apply_revision(rev)
    st.approve("scenario-lab")
    return st


def _rule(rule: str):
    return lambda p: p.model_copy(update={"time_zero": p.time_zero.model_copy(update={"rule": rule})})


def _elig(**kw):
    return lambda p: p.model_copy(update={"eligibility": p.eligibility.model_copy(update=kw)})


def _ex(name, ok, detail) -> Expectation:
    return Expectation(name, bool(ok), detail)


def run_suite(seed: int = 42, include_eunomia: bool = True) -> list[CaseResult]:
    out: list[CaseResult] = []

    # 1. null effect ------------------------------------------------------------
    st = _make("synth_null", seed).run_all()
    c = st.analysis["crude"]
    out.append(CaseResult(
        "Null effect", "synth_null", "No programmed drug effect and no selection pattern. A clean design should pass.",
        [_ex("No design-check failures", all(k.status != "fail" for k in st.design_checks), "design checks"),
         _ex("Estimate reported with a 95% range", c["rr"] is not None and c["lo"] is not None,
             f"RR {c['rr']:.2f} ({c['lo']:.2f} to {c['hi']:.2f}): sampling variation, not proof of equivalence"),
         _ex("Adjusted model estimated", st.analysis["adjusted"]["status"] == "estimated", "stable with measured factors")],
        {"crude_rr": c["rr"], "n": st.cohort.arm_n()}))

    # 2. confounded -------------------------------------------------------------
    st = _make("synth_confounded", seed).run_all()
    c, a, w = st.analysis["crude"], st.analysis["adjusted"], st.analysis["ipw"]
    closer = abs(math.log(a["rr"])) < abs(math.log(c["rr"])) if a.get("rr") else False
    out.append(CaseResult(
        "Confounded", "synth_confounded", "True effect is none, but frail patients are steered to Drug B. Raw comparison should mislead.",
        [_ex("Baseline imbalance flagged", _status(st, "baseline_balance") == "warn", "baseline comparability = WARN"),
         _ex("Raw estimate is far from the programmed null", abs(math.log(c["rr"])) > math.log(1.25),
             f"raw RR {c['rr']:.2f} although the programmed effect is none"),
         _ex("Adjustment moves the estimate toward the null", closer,
             f"adjusted RR {a['rr']:.2f}, weighted RR {w['rr']:.2f}; residual gap is unmeasured confounding"),
         _ex("Raw-vs-adjusted warning raised", _status(st, "crude_vs_adjusted") == "warn", "results check")],
        {"crude_rr": c["rr"], "adjusted_rr": a["rr"], "weighted_rr": w["rr"]}))

    # 3. timing trap: flawed vs corrected -----------------------------------------
    bad = _make("synth_delayed", seed, _rule("diagnosis_date")).run_all()
    good = _make("synth_delayed", seed).run_all()
    d = bad.cohort.design
    out.append(CaseResult(
        "Timing trap: flawed design", "synth_delayed",
        "Time zero = diagnosis date, strategy assigned from a drug started later. Immortal time must be flagged.",
        [_ex("Time-zero misalignment flagged", _status(bad, "time_zero_alignment") == "fail", "FAIL"),
         _ex("Immortal-time bias flagged", _status(bad, "immortal_time") == "fail",
             f"median days to initiation A {d['delay_days']['A']['median']:.0f} vs B {d['delay_days']['B']['median']:.0f}; "
             f"{d['vanished_before_initiation']} patients with an outcome before they could start were silently dropped"),
         _ex("A revision is proposed", any(r.action == "set_time_zero_rule" for r in bad.suggested_revisions()),
             "set time zero to first initiation")],
        {"flawed_rr": bad.analysis["crude"]["rr"], "corrected_rr": good.analysis["crude"]["rr"],
         "delay_days": d["delay_days"]}))
    fixed = Study("synth_delayed", seed=seed)
    fixed.draft_protocol()
    fixed.set_protocol(bad.protocol)
    rev = next(r for r in bad.suggested_revisions() if r.action == "set_time_zero_rule")
    fixed.apply_revision(rev)
    fixed.approve("scenario-lab")
    fixed.run_all()
    out.append(CaseResult(
        "Timing trap: corrected", "synth_delayed", "Applying the proposed revision and re-approving should clear the failures.",
        [_ex("Revision removes approval", not apply_revision(bad.protocol.approved("x"), rev).is_approved, "must re-approve"),
         _ex("No design-check failures after revision", all(k.status != "fail" for k in fixed.design_checks), "design checks"),
         _ex("Estimate returns toward the programmed null",
             abs(math.log(fixed.analysis["crude"]["rr"])) <= abs(math.log(bad.analysis["crude"]["rr"])) + 0.02,
             f"flawed RR {bad.analysis['crude']['rr']:.2f} -> corrected RR {fixed.analysis['crude']['rr']:.2f}")],
        {"corrected_rr": fixed.analysis["crude"]["rr"]}))

    # 4. missing fields -----------------------------------------------------------
    st = Study("synth_missing", seed=seed)
    p = st.draft_protocol()
    rep = st.run_mapping()
    reds = [i.label for i in rep.items if i.status == "red"]
    exp = [_ex("Refuses to overstate feasibility", rep.verdict == "BLOCKED", f"verdict {rep.verdict}: {rep.blockers[0] if rep.blockers else ''}"),
           _ex("Missing comorbidity fields flagged red", len(reds) >= 5, f"{len(reds)} red items"),
           _ex("Cohort build is refused while blocked", _raises(lambda: _blocked_build(st)), "CohortBlocked")]
    lim = _make("synth_missing", seed, accept_limitation=True).run_all()
    exp += [_ex("Missing diagnosis dates flagged once limitation is accepted", _status(lim, "missing_dates") == "warn",
                f"{int((lim.cohort.exclusions.reason == 'CONDITION_DATE_MISSING').sum())} patients excluded for an undated diagnosis"),
            _ex("Unmeasured confounding flagged", _status(lim, "unmeasured_confounders") == "warn", "WARN")]
    out.append(CaseResult("Missing fields", "synth_missing",
                          "Comorbidity and baseline fields absent, 12% of diagnosis dates missing.", exp,
                          {"red_items": reds[:8], "verdict": rep.verdict}))

    # 5. planted design errors on a second dataset ----------------------------------
    st = _make("synth_null", seed, _elig(require_followup_visit_within_days=365)).run_all()
    out.append(CaseResult("Planted error: post-baseline eligibility", "synth_null",
                          "Eligibility requires a visit in the year AFTER time zero.",
                          [_ex("Future-conditioned inclusion flagged", _status(st, "future_conditioned_inclusion") == "fail", "FAIL"),
                           _ex("Rule is labelled as using future information",
                               bool(st.cohort.design["future_steps"]), f"steps {st.cohort.design['future_steps']}")],
                          {"n": st.cohort.arm_n()}))
    st = _make("synth_null", seed, _elig(require_followup_days=365)).run_all()
    out.append(CaseResult("Planted error: complete follow-up required", "synth_null",
                          "Eligibility requires 12 full months of observation after time zero.",
                          [_ex("Future-conditioned inclusion flagged", _status(st, "future_conditioned_inclusion") == "fail", "FAIL")],
                          {"n": st.cohort.arm_n()}))

    # 6. Eunomia: reproduction of the original notebook findings ------------------
    info = datasets.REGISTRY["eunomia_gibleed"]
    if include_eunomia and datasets.is_available(info):
        st = _make("eunomia_gibleed", seed).run_all()
        n, ar, c = st.cohort.arm_n(), st.analysis["arms"], st.analysis["crude"]
        strata = st.analysis["subgroup"]["strata"]
        out.append(CaseResult(
            "Eunomia: reproduces the original findings", "eunomia_gibleed",
            "Celecoxib vs diclofenac in osteoarthritis. Numbers must match the original Python analysis.",
            [_ex("Cohort 1,800 vs 830", n == {"A": 1800, "B": 830}, str(n)),
             _ex("Events 355 vs 124", (ar["A"]["events"], ar["B"]["events"]) == (355, 124), f"{ar['A']['events']} vs {ar['B']['events']}"),
             _ex("Raw RR 1.32 (1.09 to 1.59)", round(c["rr"], 2) == 1.32 and round(c["lo"], 2) == 1.09 and round(c["hi"], 2) == 1.59,
                 f"{c['rr']:.2f} ({c['lo']:.2f} to {c['hi']:.2f})"),
             _ex("Reversal by prior ulcer (0.68 vs 2.12)", [round(s['rr'], 2) for s in strata] == [0.68, 2.12],
                 str([round(s['rr'], 2) for s in strata])),
             _ex("Reversal warning raised", _status(st, "subgroup_reversal") == "warn", "WARN"),
             _ex("Six unmeasured confounders reported", len([i for i in st.mapping.items if i.status == "red" and i.key != "cov:prior_visits"]) == 6,
                 "smoking, alcohol, PPIs, kidney/liver, H. pylori, SSRIs")],
            {"crude_rr": c["rr"], "adjusted_rr": st.analysis["adjusted"]["rr"]}))
        st = _make("eunomia_gibleed", seed, _rule("diagnosis_date")).run_all()
        out.append(CaseResult("Eunomia: planted time-zero error", "eunomia_gibleed",
                              "Same question but time zero at the osteoarthritis diagnosis date.",
                              [_ex("Immortal-time bias flagged", _status(st, "immortal_time") == "fail", "FAIL")], {}))
    else:
        out.append(CaseResult("Eunomia: reproduces the original findings", "eunomia_gibleed", "", skipped="Eunomia is not downloaded yet."))

    # 7. reproducibility -------------------------------------------------------------
    h1 = _make("synth_confounded", seed).run_all().manifest()["results_hash_sha256"]
    h2 = _make("synth_confounded", seed).run_all().manifest()["results_hash_sha256"]
    out.append(CaseResult("Reproducibility", "synth_confounded", "The same data, protocol and seed must give identical results.",
                          [_ex("Identical results hash on re-run", h1 == h2, h1[:16] + "…")], {}))
    return out


def _blocked_build(st: Study):
    st.protocol = st.protocol.approved("lab")
    st.build_cohort()


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False
