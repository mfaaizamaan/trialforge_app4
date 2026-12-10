"""Starter protocols. A template is only a *draft*: the researcher edits and approves it."""
from __future__ import annotations

from .schemas import (AnalysisPlan, Confounder, ConceptRef, Eligibility, Outcome, Protocol,
                      Strategy, TimeZero)


def _c(label: str, domain: str, ids: list[int] | None = None, terms: list[str] | None = None,
       desc: bool = True) -> ConceptRef:
    return ConceptRef(label=label, domain=domain, concept_ids=ids or [],
                      search_terms=terms or [], include_descendants=desc)


def nsaid_gi_bleed() -> Protocol:
    """Celecoxib vs diclofenac in osteoarthritis, 12-month GI hemorrhage (OHDSI Eunomia GiBleed)."""
    cf = [
        Confounder(id="age", label="Age at time zero", kind="age", essential=True),
        Confounder(id="sex", label="Female sex", kind="sex", essential=True),
        Confounder(id="race", label="Race", kind="race"),
        Confounder(id="prior_peptic_ulcer", label="Prior peptic ulcer", kind="condition",
                   concept=_c("Peptic ulcer", "condition", [4027663])),
        Confounder(id="prior_angiodysplasia", label="Prior angiodysplasia", kind="condition",
                   concept=_c("Angiodysplasia of stomach", "condition", [4310024])),
        Confounder(id="prior_esophagitis", label="Prior esophagitis", kind="condition",
                   concept=_c("Esophagitis", "condition", [30753])),
        Confounder(id="prior_diverticular", label="Prior diverticular disease", kind="condition",
                   concept=_c("Diverticular disease", "condition", [4266809])),
        Confounder(id="prior_uc", label="Prior ulcerative colitis", kind="condition",
                   concept=_c("Ulcerative colitis", "condition", [81893])),
        Confounder(id="prior_heart_stroke", label="Heart disease or stroke", kind="condition",
                   concept=_c("Coronary arteriosclerosis / cerebrovascular accident", "condition",
                              [317576, 381316])),
        Confounder(id="aspirin", label="Aspirin before", kind="drug",
                   concept=_c("Aspirin", "drug", [1112807])),
        Confounder(id="clopidogrel", label="Clopidogrel before", kind="drug",
                   concept=_c("Clopidogrel", "drug", [1322184])),
        Confounder(id="anticoagulant", label="Anticoagulants before", kind="drug",
                   concept=_c("Warfarin / heparin", "drug", [1310149, 1367571])),
        Confounder(id="steroid", label="Systemic steroids before", kind="drug",
                   concept=_c("Prednisone", "drug", [1551099])),
        Confounder(id="prior_visits", label="Prior visits (365 d)", kind="visit_count",
                   lookback_days=365),
        # Clinically important, but NOT expected in the sample data -> must be flagged, never faked.
        Confounder(id="smoking", label="Smoking", kind="condition",
                   concept=_c("Smoking", "condition", terms=["Smoker", "Tobacco smoking behavior"])),
        Confounder(id="alcohol", label="Alcohol use", kind="condition",
                   concept=_c("Alcohol use", "condition", terms=["Alcohol abuse", "Alcoholic"])),
        Confounder(id="ppi", label="PPIs (stomach protection)", kind="drug",
                   concept=_c("Proton-pump inhibitors", "drug",
                              terms=["Omeprazole", "Pantoprazole", "Esomeprazole", "Lansoprazole"])),
        Confounder(id="kidney_liver", label="Kidney / liver disease", kind="condition",
                   concept=_c("Kidney or liver disease", "condition",
                              terms=["Chronic kidney disease", "Cirrhosis of liver"])),
        Confounder(id="h_pylori", label="H. pylori", kind="condition",
                   concept=_c("H. pylori infection", "condition", terms=["Helicobacter pylori infection"])),
        Confounder(id="ssri", label="SSRIs", kind="drug",
                   concept=_c("SSRIs", "drug", terms=["Sertraline", "Fluoxetine", "Citalopram",
                                                      "Escitalopram", "Paroxetine"])),
    ]
    return Protocol(
        protocol_id="nsaid_gi_bleed",
        title="Celecoxib vs diclofenac and gastrointestinal bleeding in osteoarthritis",
        question=("Among adults with osteoarthritis who newly start celecoxib (Drug A) or diclofenac "
                  "(Drug B), how do they compare for a stomach bleed within 12 months?"),
        eligibility=Eligibility(min_age=18, condition=_c("Osteoarthritis", "condition", [80180]),
                                min_prior_observation_days=365, new_user_washout_days=365,
                                exclude_prior_outcome_days=365),
        strategies=[Strategy(id="A", label="Celecoxib (Drug A)", drug=_c("Celecoxib", "drug", [1118084])),
                    Strategy(id="B", label="Diclofenac (Drug B)", drug=_c("Diclofenac", "drug", [1124300]))],
        time_zero=TimeZero(rule="first_initiation"),
        outcome=Outcome(label="Gastrointestinal hemorrhage", concept=_c("GI hemorrhage", "condition", [192671])),
        followup_days=365, confounders=cf,
        analysis=AnalysisPlan(subgroup_confounder_id="prior_peptic_ulcer"),
        assumptions=[
            "Time zero is the first recorded exposure to either drug; eligibility, assignment and "
            "follow-up start on that date.",
            "Exposure is the first prescription record; adherence and switching are not modelled.",
            "Outcome is the first recorded GI hemorrhage after time zero (day 1 onward).",
            "Confounders are measured on or before time zero only.",
        ])


def t2d_hospitalization() -> Protocol:
    """The proposal's demo question: fictional Drug A vs B in type 2 diabetes, 12-month hospitalization."""
    cf = [
        Confounder(id="age", label="Age at time zero", kind="age", essential=True),
        Confounder(id="sex", label="Female sex", kind="sex", essential=True),
        Confounder(id="race", label="Race", kind="race"),
        Confounder(id="hypertension", label="Hypertension", kind="condition",
                   concept=_c("Hypertensive disorder", "condition", [316866])),
        Confounder(id="ckd", label="Chronic kidney disease", kind="condition",
                   concept=_c("Chronic kidney disease", "condition", [46271022])),
        Confounder(id="heart_failure", label="Heart failure", kind="condition",
                   concept=_c("Heart failure", "condition", [316139])),
        Confounder(id="obesity", label="Obesity", kind="condition",
                   concept=_c("Obesity", "condition", [433736])),
        Confounder(id="neuropathy", label="Diabetic neuropathy", kind="condition",
                   concept=_c("Diabetic neuropathy", "condition", [443767])),
        Confounder(id="metformin", label="Metformin before", kind="drug",
                   concept=_c("Metformin", "drug", [1503297]), lookback_days=365),
        Confounder(id="insulin", label="Insulin before", kind="drug",
                   concept=_c("Insulin", "drug", [1596977]), lookback_days=365),
        Confounder(id="prior_hosp", label="Prior hospitalization (365 d)", kind="visit_count",
                   concept=_c("Inpatient visit", "visit", [9201]), lookback_days=365),
        Confounder(id="prior_visits", label="Prior visits, any type (365 d)", kind="visit_count",
                   lookback_days=365),
        Confounder(id="comorbidity", label="Comorbidity burden (distinct conditions, 365 d)",
                   kind="distinct_conditions", lookback_days=365, essential=True),
    ]
    return Protocol(
        protocol_id="t2d_hospitalization",
        title="Fictional Drug A vs B in type 2 diabetes and 12-month hospitalization",
        question=("Among adults with type 2 diabetes starting a new medication, how do patients "
                  "initiating fictional Drug A versus fictional Drug B compare in 12-month "
                  "hospitalization outcomes?"),
        eligibility=Eligibility(min_age=18,
                                condition=_c("Type 2 diabetes mellitus", "condition", [201826]),
                                min_prior_observation_days=365, new_user_washout_days=365,
                                exclude_prior_outcome_days=None),
        strategies=[Strategy(id="A", label="Fictional Drug A", drug=_c("Fictional Drug A", "drug", [90000001])),
                    Strategy(id="B", label="Fictional Drug B", drug=_c("Fictional Drug B", "drug", [90000002]))],
        time_zero=TimeZero(rule="first_initiation"),
        outcome=Outcome(label="First hospitalization", concept=_c("Inpatient visit", "visit", [9201])),
        followup_days=365, confounders=cf,
        analysis=AnalysisPlan(subgroup_confounder_id="prior_hosp"),
        assumptions=[
            "Drugs are fictional; no clinical evidence about any real therapy is implied.",
            "Time zero is the first recorded exposure to either drug.",
            "Outcome is the first all-cause hospitalization after time zero.",
            "Prior hospitalization is allowed at baseline and treated as a severity proxy.",
        ])


def t2d_untreated() -> Protocol:
    """Fictional Drug A versus no treatment (risk-set / sequential-trial emulation)."""
    base = t2d_hospitalization()
    return base.model_copy(update={
        "protocol_id": "t2d_untreated",
        "title": "Fictional Drug A versus no treatment in type 2 diabetes and 12-month hospitalization",
        "question": ("Among adults with type 2 diabetes, how do patients who start fictional Drug A compare with "
                     "patients who have not started it, in 12-month hospitalization outcomes?"),
        "strategies": [base.strategy("A"),
                       Strategy(id="B", label="No treatment with Drug A", untreated=True)],
        "assumptions": [
            "Drug is fictional; no clinical evidence about any real therapy is implied.",
            "Time zero is the date a patient starts Drug A. Each comparator gets the same time zero (same calendar date) "
            "and is a person who meets every eligibility rule on that date and has not started Drug A.",
            "Comparators who later start Drug A are censored at that point and re-weighted (per-protocol-style estimate); "
            "the as-assigned estimate keeps them and is shown as a sensitivity analysis.",
            "Outcome is the first all-cause hospitalization after time zero.",
        ]})


TEMPLATES = {"nsaid_gi_bleed": nsaid_gi_bleed, "t2d_hospitalization": t2d_hospitalization,
             "t2d_untreated": t2d_untreated}


def get_template(template_id: str) -> Protocol:
    return TEMPLATES[template_id]()
