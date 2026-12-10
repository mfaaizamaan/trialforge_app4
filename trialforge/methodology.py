"""Methodology agent: explicit, rule-based design and result checks with traffic-light output.

Every check returns a rationale and evidence from the data. The agent proposes protocol revisions but
cannot apply them, and it can never certify causal validity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import config
from .cohort import CohortResult
from .mapping import MappingReport
from .revisions import Revision
from .schemas import Protocol

ORDER = {"fail": 0, "warn": 1, "pass": 2}


@dataclass
class Check:
    id: str
    title: str
    status: str            # pass | warn | fail
    rationale: str
    evidence: dict = field(default_factory=dict)
    revision: Revision | None = None
    stage: str = "design"  # design | results


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def design_checks(protocol: Protocol, mapping: MappingReport, cohort: CohortResult, diag: dict) -> list[Check]:
    el, tz = protocol.eligibility, protocol.time_zero
    out: list[Check] = []
    arms = cohort.arm_n()
    fix_tz = Revision(id="fix_time_zero", action="set_time_zero_rule", params={"rule": "first_initiation"},
                      description="Set time zero to the first recorded drug initiation, so eligibility, "
                                  "assignment and follow-up all start on the same day.", source="time_zero_alignment")

    seq = protocol.is_sequential
    # 1. time-zero alignment
    if seq:
        out.append(Check("time_zero_alignment", "Time-zero alignment", "pass",
                         "Every initiator and each of their comparators share one time zero: the initiator's start date. "
                         "Comparators are chosen from people who, on that date, meet every eligibility rule using only "
                         "records up to that date and have not started the drug, so nothing about their future is used."))
    elif tz.rule == "first_initiation":
        out.append(Check("time_zero_alignment", "Time-zero alignment", "pass",
                         "Eligibility is assessed, the strategy is assigned and follow-up starts on the same day: "
                         "the first recorded exposure to Drug A or B."))
    else:
        out.append(Check("time_zero_alignment", "Time-zero alignment", "fail",
                         f"Time zero is the diagnosis date, but each patient's strategy is only known from a drug "
                         f"started up to {tz.assignment_window_days} days later. Patients are classified using "
                         f"future information, so eligibility, assignment and follow-up do not start together.",
                         {"assignment_window_days": tz.assignment_window_days}, fix_tz))

    # 2. future-conditioned inclusion
    fut = [a for a in cohort.attrition.to_dict("records") if a["uses_future_info"] and a["step"] != "S2"]
    if fut:
        out.append(Check("future_conditioned_inclusion", "No future-conditioned inclusion", "fail",
                         "A rule requires something to happen AFTER time zero (observation or a visit) in order to "
                         "qualify. Patients who die, leave or are hospitalised early are removed, which makes the "
                         "included patients look healthier than they were at the start.",
                         {"rules": [{"step": a["step"], "label": a["label"], "excluded": a["excluded_total"],
                                     "excluded_A": a["excluded_A"], "excluded_B": a["excluded_B"]} for a in fut]},
                         Revision(id="remove_future_rules", action="remove_future_criteria",
                                  description="Remove eligibility rules that depend on events after time zero; handle "
                                              "short follow-up by censoring instead.", source="future_conditioned_inclusion")))
    else:
        out.append(Check("future_conditioned_inclusion", "No future-conditioned inclusion", "pass",
                         "No eligibility rule uses information recorded after time zero, and complete 12-month "
                         "observation is not required to enter the cohort (short follow-up is censored)."))

    # 3. immortal time
    if seq:
        out.append(Check("immortal_time", "Immortal-time bias", "pass" if not fut else "warn",
                         "Comparators are not required to stay untreated in order to qualify: someone who starts the drug "
                         "later is still a valid comparator and is censored at that point, so no event-free waiting time "
                         "is credited to the untreated group." if not fut else
                         "Time zero is aligned, but see the future-conditioned inclusion check."))
    elif tz.rule == "diagnosis_date":
        d = cohort.design.get("delay_days", {})
        van = cohort.design.get("vanished_before_initiation", 0)
        out.append(Check("immortal_time", "Immortal-time bias", "fail",
                         "Follow-up starts at diagnosis but a patient only counts for a strategy if they later start "
                         "the drug. The days between diagnosis and initiation are therefore outcome-free by design, "
                         "and patients who had the outcome before they could start drop out of the cohort altogether. "
                         "The arm with the longer delay collects more of this protected time and looks better than it is.",
                         {"median_days_to_initiation": {g: v["median"] for g, v in d.items()},
                          "patients_with_outcome_before_initiation_dropped": van}, fix_tz))
    else:
        out.append(Check("immortal_time", "Immortal-time bias", "pass" if not fut else "warn",
                         "Follow-up starts on the day the drug is started, so no unexposed or event-free waiting time "
                         "is credited to either arm." if not fut else
                         "Time zero is aligned, but see the future-conditioned inclusion check."))

    # 4. covariate timing
    out.append(Check("covariate_timing", "Baseline covariates measured before time zero", "pass",
                     "Every baseline covariate query is restricted to records dated on or before time zero, and "
                     "every outcome query to dates after it. This is enforced by the fixed filter functions and "
                     "covered by regression tests.",
                     {"covariates_used": [s.label for s in cohort.covariates]}))

    # 5. group sizes
    lo, hi = min(arms.values()), max(arms.values())
    if lo < config.MIN_STARTERS_PER_ARM:
        st, msg = "fail", f"One strategy has only {lo} patients after eligibility rules."
    elif hi / max(lo, 1) > 4:
        st, msg = "warn", f"Group sizes are very unequal ({arms['A']:,} vs {arms['B']:,})."
    else:
        st, msg = "pass", f"Both strategies have enough patients ({arms['A']:,} vs {arms['B']:,})."
    out.append(Check("group_sizes", "Group size", st, msg, {"n": arms}))

    if seq:
        d = cohort.design
        match_rate = 1 - d.get("initiators_without_comparator", 0) / max(1, arms["A"] + d.get("initiators_without_comparator", 0))
        per = d.get("comparators_per_initiator", 0)
        out.append(Check("comparator_coverage", "Comparator availability",
                         "warn" if (match_rate < 0.9 or per < 0.8 * d.get("controls_per_treated_target", 1)) else "pass",
                         (f"Each initiator has on average {per:.1f} eligible untreated comparators on the same date "
                          f"(target {d.get('controls_per_treated_target')}); {match_rate:.0%} of initiators found at least one."),
                         {"initiators_without_comparator": d.get("initiators_without_comparator", 0),
                          "comparators_per_initiator": round(per, 2)}))
        later = d.get("pct_comparators_initiated_later", 0.0)
        out.append(Check("later_initiation", "Comparators who start the drug later",
                         "warn" if later > 0.25 else "pass",
                         (f"{later:.0%} of comparators started the drug during follow-up. They are censored at that point and "
                          "the remaining comparators are re-weighted by their baseline covariates. If the people who start "
                          "early differ from those who stay untreated in ways the data do not capture, this correction is "
                          "incomplete."),
                         {"pct_comparators_initiated_later": round(later, 3),
                          "censoring_weights": "applied" if protocol.sequential.censor_untreated_on_initiation else "not applied (as-assigned analysis)"}))
        out.append(Check("no_treatment_confounding", "Treated versus untreated comparison", "warn",
                         "People who receive a drug usually differ from people who do not (healthier, more engaged with "
                         "care, or sicker with a reason to be treated), in ways routine records capture only partly. "
                         "Comparing a drug against no drug is therefore more exposed to confounding than comparing two "
                         "drugs. Treat the result as exploratory and examine the baseline differences below."))

    # 6. baseline balance
    base = [r for r in diag["baseline"] if not r["constant"]]
    imb = sorted([r for r in base if r["imbalanced"]], key=lambda r: -r["smd"])
    if imb:
        after = [r for r in imb if r.get("smd_weighted") is not None and r["smd_weighted"] > config.SMD_THRESHOLD]
        out.append(Check("baseline_balance", "Baseline comparability", "warn",
                         f"{len(imb)} of {len(base)} baseline factors differ by more than {config.SMD_THRESHOLD} "
                         "(standardised difference) between the groups. The drugs were not given to similar patients, "
                         "which is typical of confounding by indication, so a raw comparison can mislead.",
                         {"imbalanced": [{"label": r["label"], "smd": round(r["smd"], 2),
                                          "smd_after_weighting": None if r.get("smd_weighted") is None else round(r["smd_weighted"], 3)}
                                         for r in imb[:8]],
                          "still_imbalanced_after_weighting": len(after)}))
    else:
        out.append(Check("baseline_balance", "Baseline comparability", "pass",
                         f"All {len(base)} measured baseline factors are within {config.SMD_THRESHOLD} between groups. "
                         "This says nothing about unmeasured factors.", {"n_factors": len(base)}))

    # 7. unmeasured confounders
    missing = [i.label for i in mapping.items if i.role == "confounder" and (i.status == "red" or i.needs_choice)]
    dropped = [a for a in protocol.assumptions if a.startswith("Not measurable in this dataset")]
    if missing or dropped:
        rev = None
        ids = [i.key.split(":", 1)[1] for i in mapping.items if i.role == "confounder" and i.key.startswith("cov:")
               and (i.status == "red" or i.needs_choice) and not i.essential]
        if ids:
            rev = Revision(id="drop_unmappable", action="drop_confounders", params={"ids": ids},
                           description="Record these as unmeasured confounding and remove them from the protocol.",
                           source="unmeasured_confounders")
        out.append(Check("unmeasured_confounders", "Unmeasured confounding", "warn",
                         "Some clinically important factors cannot be measured in this dataset, so they cannot be "
                         "balanced or adjusted for. Residual confounding by them is likely.",
                         {"not_measurable": missing or ["(already recorded in the protocol's assumptions)"],
                          "skipped_by_cohort_agent": [s["label"] for s in cohort.skipped]}, rev))
    else:
        out.append(Check("unmeasured_confounders", "Unmeasured confounding", "warn",
                         "All planned confounders were measurable, but unmeasured confounding can never be ruled "
                         "out in observational data."))

    # 8. missing dates
    bad = [i for i in mapping.items if i.pct_missing_dates and i.pct_missing_dates > config.MISSING_DATE_AMBER]
    undated = int(cohort.exclusions[cohort.exclusions["reason"] == "CONDITION_DATE_MISSING"].shape[0]) if len(cohort.exclusions) else 0
    if bad or undated:
        out.append(Check("missing_dates", "Missing event dates", "warn",
                         "Records without a date cannot be placed before or after time zero, so they are ignored. "
                         "Patients whose only qualifying record is undated are excluded, which can bias the cohort.",
                         {"items": {i.label: _pct(i.pct_missing_dates) for i in bad},
                          "patients_excluded_for_missing_condition_date": undated}))
    else:
        out.append(Check("missing_dates", "Missing event dates", "pass", "Event dates are complete for all mapped items."))

    # 9. prior outcome
    out_ids = set(mapping.expanded("outcome"))
    handled = any(c.concept is not None and c.concept.domain == protocol.outcome.concept.domain and
                  set(mapping.expanded(f"cov:{c.id}")) & out_ids for c in protocol.confounders)
    if el.exclude_prior_outcome_days:
        out.append(Check("outcome_free_baseline", "Outcome-free at baseline", "pass",
                         f"Patients with the outcome in the prior {el.exclude_prior_outcome_days} days are excluded, "
                         "so the first outcome after time zero is a new event."))
    elif handled:
        out.append(Check("outcome_free_baseline", "Outcome-free at baseline", "pass",
                         "Prior occurrence of the outcome is not an exclusion, but it is included as a baseline "
                         "covariate (severity proxy)."))
    else:
        out.append(Check("outcome_free_baseline", "Outcome-free at baseline", "warn",
                         "People who already had the outcome are not excluded and prior outcome is not a covariate, "
                         "so recurrent events can masquerade as new ones.",
                         revision=Revision(id="exclude_prior_outcome", action="require_prior_outcome_free",
                                           params={"days": 365}, description="Exclude patients with the outcome in the prior 365 days.",
                                           source="outcome_free_baseline")))

    # 10. overlap
    ps = diag["ps"]
    if ps.get("status") != "estimated":
        out.append(Check("overlap", "Overlap / positivity", "warn",
                         f"Overlap could not be assessed: {ps.get('reason', 'propensity model unavailable')}."))
    else:
        issues = []
        if ps["pct_extreme"] > 0.05:
            issues.append(f"{ps['pct_extreme']:.0%} of patients have a very high or low chance of getting one drug")
        if ps["auc"] > 0.85:
            issues.append(f"baseline factors almost determine the drug received (c-statistic {ps['auc']:.2f})")
        out.append(Check("overlap", "Overlap / positivity", "warn" if issues else "pass",
                         ("Comparable patients may not exist in both groups: " + "; ".join(issues) + ".") if issues else
                         "Patients in both groups have comparable chances of receiving either drug, so like can be "
                         "compared with like for the measured factors.",
                         {"c_statistic": round(ps["auc"], 3), "pct_extreme_propensity": round(ps["pct_extreme"], 4),
                          "range_A": [round(v, 3) for v in ps["range_A"]], "range_B": [round(v, 3) for v in ps["range_B"]]}))

    # 11. follow-up completeness
    fu = diag["followup"]
    fa, fb = fu["A"]["full_followup"], fu["B"]["full_followup"]
    if fa is None or fb is None:
        out.append(Check("followup", "Follow-up completeness", "warn", "A strategy has no patients."))
    else:
        gap = abs(fa - fb) * 100
        low = min(fa, fb) < config.FULL_FOLLOWUP_MIN
        diff = gap > config.DIFF_CENSORING_PP
        out.append(Check("followup", "Follow-up completeness", "warn" if (low or diff) else "pass",
                         ("Follow-up is incomplete or uneven between groups, so censoring may bias the comparison."
                          if (low or diff) else
                          f"{_pct(fa)} and {_pct(fb)} of patients were followed for the full {protocol.followup_days} days "
                          "(or until the outcome); censoring is similar in both groups."),
                         {"complete_followup": {"A": _pct(fa), "B": _pct(fb)}, "gap_pp": round(gap, 1)}))

    # 12. causal guardrail (always)
    out.append(Check("causal_guardrail", "Causal interpretation", "warn", config.CAUSAL_STATEMENT))
    return out


def outcome_checks(protocol: Protocol, cohort: CohortResult, an: dict) -> list[Check]:
    out: list[Check] = []
    ev = {g: an["arms"][g]["events"] for g in ("A", "B")}
    low = min(ev.values())
    out.append(Check("events", "Number of events", "fail" if low < config.MIN_EVENTS else "pass",
                     (f"Only {low} outcome event(s) in one group; estimates are too unstable to interpret."
                      if low < config.MIN_EVENTS else f"{ev['A']:,} and {ev['B']:,} outcome events give a usable estimate."),
                     {"events": ev}, stage="results"))
    crude = an["crude"]
    sg = an.get("subgroup")
    if sg and sg.get("strata"):
        direction = None if crude["rr"] is None else (1 if crude["rr"] > 1 else -1)
        reversed_ = [s for s in sg["strata"] if s["rr"] is not None and direction is not None and
                     ((direction > 0 and s["hi"] < 1) or (direction < 0 and s["lo"] > 1))]
        opposite = [s for s in sg["strata"] if s["rr"] is not None and s["lo"] is not None and
                    ((s["hi"] < 1) or (s["lo"] > 1))]
        dirs = {1 if s["rr"] > 1 else -1 for s in opposite}
        if reversed_ or len(dirs) > 1:
            out.append(Check("subgroup_reversal", "Headline hides a subgroup reversal", "warn",
                             f"The overall comparison points one way but patients split by '{sg['label']}' show the "
                             "opposite, or conflicting, directions. This pattern (Simpson's paradox) means the overall "
                             "number is driven by who received each drug, not just by the drug. Do not report the "
                             "overall ratio on its own.",
                             {"overall_rr": round(crude["rr"], 2),
                              "strata": {s["name"]: f"{s['rr']:.2f} ({s['lo']:.2f}-{s['hi']:.2f})" for s in sg["strata"] if s["rr"] is not None}},
                             stage="results"))
        else:
            out.append(Check("subgroup_reversal", "Headline hides a subgroup reversal", "pass",
                             "Subgroup estimates point the same way as the overall estimate.", stage="results"))
        sparse = [s["name"] for s in sg["strata"] if s["sparse"]]
        out.append(Check("sparse_strata", "Sparse subgroups", "warn" if sparse else "pass",
                         ("Some subgroup cells are small (fewer than %d patients or %d events), so their ranges are unreliable."
                          % (config.MIN_CELL, config.MIN_EVENTS)) if sparse else "All subgroup cells are adequately populated.",
                         {"sparse": sparse}, stage="results"))
    adj = an["adjusted"]
    if adj.get("status") == "estimated" and crude["rr"]:
        gap = abs(math.log(adj["rr"] / crude["rr"]))
        flip = (None not in (crude["lo"], crude["hi"], adj["lo"], adj["hi"])
                and (crude["lo"] > 1 or crude["hi"] < 1) and (adj["lo"] <= 1 <= adj["hi"]))
        if gap > math.log(1 + config.CRUDE_ADJUSTED_DIVERGENCE) or flip:
            out.append(Check("crude_vs_adjusted", "Raw vs adjusted estimate", "warn",
                             "The raw and baseline-adjusted risk ratios differ materially, so the raw comparison is "
                             "not a safe summary. Adjustment only accounts for measured factors.",
                             {"crude_rr": round(crude["rr"], 2), "adjusted_rr": round(adj["rr"], 2)}, stage="results"))
        else:
            out.append(Check("crude_vs_adjusted", "Raw vs adjusted estimate", "pass",
                             "Raw and adjusted risk ratios are similar.", {"crude_rr": round(crude["rr"], 2),
                                                                            "adjusted_rr": round(adj["rr"], 2)}, stage="results"))
    elif adj.get("status") == "not_estimated":
        out.append(Check("crude_vs_adjusted", "Raw vs adjusted estimate", "warn",
                         f"The adjusted model was not estimated: {adj['reason']}.", stage="results"))
    return out


def headline(protocol: Protocol, an: dict, checks: list[Check]) -> str:
    """A cautious, rule-written summary. Never uses causal wording."""
    a, b = protocol.strategy("A").label, protocol.strategy("B").label
    ra, rb, c = an["arms"]["A"], an["arms"]["B"], an["crude"]
    if c["rr"] is None:
        return "The comparison could not be computed because a group has no patients."
    if protocol.is_sequential:
        s = (f"Within {protocol.followup_days} days, {_pct(ra['risk'])} of patients starting {a.split(' (')[0]} and "
             f"{_pct(rb['risk'])} of comparable patients who had not started it had the outcome (unadjusted risk ratio "
             f"{c['rr']:.2f}, 95% range {c['lo']:.2f} to {c['hi']:.2f}).")
    else:
        s = (f"Within {protocol.followup_days} days, {_pct(ra['risk'])} of patients starting {a} and {_pct(rb['risk'])} of those "
             f"starting {b} had the outcome (raw risk ratio {c['rr']:.2f}, 95% range {c['lo']:.2f} to {c['hi']:.2f}).")
    flagged = [k.title for k in checks if k.stage == "results" and k.status != "pass"]
    adj = an["adjusted"]
    if adj.get("status") == "estimated":
        s += f" After adjusting for measured baseline factors the ratio was {adj['rr']:.2f} ({adj['lo']:.2f} to {adj['hi']:.2f})."
    if flagged:
        s += " This raw comparison should not be reported on its own: " + "; ".join(flagged).lower() + "."
    s += " " + config.CAUSAL_STATEMENT
    return s


def summary(checks: list[Check]) -> dict[str, int]:
    c = {"pass": 0, "warn": 0, "fail": 0}
    for k in checks:
        c[k.status] += 1
    return c
