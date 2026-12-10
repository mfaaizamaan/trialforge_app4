"""Central configuration: thresholds, constants and guardrail wording.

Every threshold the rule engine uses lives here so that it is visible, reviewable
and recorded in the study manifest.
"""
from __future__ import annotations

import os
from pathlib import Path

VERSION = "0.1.0"
SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TRIALFORGE_DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("TRIALFORGE_OUTPUT_DIR", ROOT / "outputs"))

# ---- mapping / feasibility thresholds -------------------------------------
THIN_PATIENTS = 20            # fewer patients than this with a code -> amber ("thin")
MISSING_DATE_AMBER = 0.05     # share of records with no event date
MISSING_DATE_RED = 0.30
BASELINE_COVERAGE_AMBER = 0.40  # share of starters with any baseline record (aggregate covariates)
BASELINE_COVERAGE_RED = 0.05
MIN_STARTERS_PER_ARM = 50     # candidate starters per strategy below this -> amber

# ---- design / analysis thresholds -----------------------------------------
SMD_THRESHOLD = 0.10          # standardised mean difference above this = imbalanced
MIN_CELL = 20                 # fewer patients than this in an arm within a subgroup = sparse
MIN_EVENTS = 10               # fewer outcome events than this in an arm = unstable
EVENTS_PER_PARAMETER = 10     # adjusted model refused below this ratio
FULL_FOLLOWUP_MIN = 0.80      # share with complete follow-up below this -> warn
DIFF_CENSORING_PP = 5.0       # percentage-point gap in complete follow-up between arms -> warn
PS_EXTREME_LOW, PS_EXTREME_HIGH = 0.05, 0.95
PS_TRUNCATE = (0.01, 0.99)    # weight truncation percentiles
CRUDE_ADJUSTED_DIVERGENCE = 0.20  # relative gap between crude and adjusted RR that triggers a warning

# ---- wording guardrails ----------------------------------------------------
SYNTHETIC_BANNER = (
    "Synthetic / sample data. Results test the method only. They say nothing about the "
    "real safety or effectiveness of any drug, and causal validity is not confirmed."
)
POSITIONING = (
    "TrialForge is a research-preparation and feasibility assistant. It does not provide medical "
    "advice, support claims adjudication, establish drug efficacy, or validate observational "
    "causal inference."
)
CAUSAL_STATEMENT = (
    "Causal interpretation is not established. Observational comparisons cannot exclude "
    "confounding, selection bias, measurement error or informative censoring."
)
# No generated text may ever assert these. Tests scan every report and check string for them.
FORBIDDEN_PHRASES = (
    "causal validity confirmed",
    "causal validity is confirmed",
    "causality confirmed",
    "proves that drug",
    "drug a is safer",
    "drug b is safer",
    "recommend prescribing",
)

# ---- sequential ("drug vs no drug") analysis ----
BOOTSTRAP_REPS = 100          # person-level bootstrap replicates for ranges of weighted estimates
PP_INTERVAL_DAYS = 30         # interval length for censoring weights (discrete-time)
