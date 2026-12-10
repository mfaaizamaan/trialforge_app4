"""Build a protocol for ANY question from picked concepts (no templates, no typed concept ids)."""
from __future__ import annotations

import re

from .schemas import (AnalysisPlan, ConceptRef, Confounder, Eligibility, Outcome, Protocol,
                      Strategy, TimeZero)


def _ref(label: str, domain: str, ids: list[int]) -> ConceptRef:
    return ConceptRef(label=label[:120], domain=domain, concept_ids=[int(i) for i in ids])


def _slug(text: str, used: set[str]) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:28] or "x"
    if not s[0].isalpha():
        s = "c_" + s
    base, n = s, 2
    while s in used:
        s, n = f"{base}_{n}", n + 1
    used.add(s)
    return s


def build_protocol(*, title: str, question: str,
                   drug_a: tuple[str, list[int]], drug_b: tuple[str, list[int]] | None,
                   outcome: tuple[str, str, list[int]],
                   population: tuple[str, list[int]] | None = None,
                   cond_confounders: list[tuple[str, list[int]]] = (),
                   drug_confounders: list[tuple[str, list[int]]] = (),
                   followup_days: int = 365, min_age: int = 18,
                   subgroup_first_condition: bool = True) -> Protocol:
    """outcome = (label, domain 'condition'|'visit', concept_ids). Returns an UNAPPROVED protocol."""
    used: set[str] = set()
    cf = [Confounder(id=_slug("age", used), label="Age at time zero", kind="age", essential=True),
          Confounder(id=_slug("sex", used), label="Female sex", kind="sex", essential=True),
          Confounder(id=_slug("race", used), label="Race", kind="race")]
    first_cond_id = None
    for label, ids in cond_confounders:
        cid = _slug("prior_" + label, used)
        first_cond_id = first_cond_id or cid
        cf.append(Confounder(id=cid, label=f"Prior {label}"[:120], kind="condition",
                             concept=_ref(label, "condition", ids)))
    for label, ids in drug_confounders:
        cf.append(Confounder(id=_slug("rx_" + label, used), label=f"{label} before"[:120], kind="drug",
                             concept=_ref(label, "drug", ids)))
    cf.append(Confounder(id=_slug("visits", used), label="Healthcare visits in the year before", kind="visit_count",
                         lookback_days=365))
    cf.append(Confounder(id=_slug("distinct_conditions", used), label="Number of distinct conditions before",
                         kind="distinct_conditions", lookback_days=365))
    return Protocol(
        title=title.strip()[:160] or "Custom study",
        question=question.strip()[:600],
        eligibility=Eligibility(min_age=min_age,
                                condition=_ref(population[0], "condition", population[1]) if population else None,
                                condition_lookback_days=None),
        strategies=[Strategy(id="A", label=drug_a[0][:80], drug=_ref(drug_a[0], "drug", drug_a[1])),
                    (Strategy(id="B", label=f"No {drug_a[0]}"[:80], untreated=True) if drug_b is None else
                     Strategy(id="B", label=drug_b[0][:80], drug=_ref(drug_b[0], "drug", drug_b[1])))],
        time_zero=TimeZero(rule="first_initiation"),
        outcome=Outcome(label=outcome[0][:120], concept=_ref(outcome[0], outcome[1], outcome[2])),
        followup_days=followup_days, confounders=cf,
        analysis=AnalysisPlan(subgroup_confounder_id=first_cond_id if subgroup_first_condition else None),
        assumptions=([
            "Time zero is the date a patient starts the drug; each comparator shares that date and has not started the drug.",
            "Comparators who later start the drug are censored at that point and re-weighted by baseline covariates.",
            "Confounders are measured on or before time zero; the outcome is counted only after time zero.",
            "Treated and untreated people differ in ways records capture only partly; results are exploratory associations.",
        ] if drug_b is None else [
            "New users only; time zero is the first recorded initiation of either study drug.",
            "Confounders are measured on or before time zero; the outcome is counted only after time zero.",
            "Unmeasured confounding is likely; results are associations, not proof of cause.",
        ]))
