"""Typed study protocol (the contract every agent reads and writes)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ID_PATTERN = r"^[a-z][a-z0-9_]{0,40}$"
Domain = Literal["condition", "drug", "visit"]
TimeZeroRule = Literal["first_initiation", "diagnosis_date"]
ConfounderKind = Literal[
    "age", "sex", "race", "condition", "drug", "visit_count", "distinct_conditions"
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ConceptRef(_Model):
    """A clinical concept set. Resolved against the *actual* dataset by the Mapping agent."""

    label: str = Field(min_length=1, max_length=120)
    domain: Domain
    concept_ids: list[int] = Field(default_factory=list)
    search_terms: list[str] = Field(default_factory=list)
    include_descendants: bool = True

    @model_validator(mode="after")
    def _has_definition(self) -> "ConceptRef":
        if not self.concept_ids and not self.search_terms:
            raise ValueError("a concept needs concept_ids or search_terms")
        return self

    def signature(self) -> tuple:
        return (self.domain, tuple(sorted(self.concept_ids)),
                tuple(sorted(t.lower() for t in self.search_terms)))


class Strategy(_Model):
    id: Literal["A", "B"]
    label: str = Field(min_length=1, max_length=80)
    drug: Optional[ConceptRef] = None
    untreated: bool = False        # strategy B only: "no initiation of drug A" (sequential-trial comparison)

    @model_validator(mode="after")
    def _drug_or_untreated(self) -> "Strategy":
        if self.untreated:
            if self.id != "B":
                raise ValueError("only strategy B can be 'no treatment'")
            if self.drug is not None:
                raise ValueError("a 'no treatment' strategy has no drug")
        else:
            if self.drug is None:
                raise ValueError("a treatment strategy needs a drug concept")
            if self.drug.domain != "drug":
                raise ValueError("a treatment strategy must be a drug concept")
        return self


class Eligibility(_Model):
    min_age: int = Field(18, ge=0, le=120)
    condition: Optional[ConceptRef] = None
    condition_lookback_days: Optional[int] = Field(None, ge=1, le=36500)
    min_prior_observation_days: int = Field(365, ge=0, le=3650)
    new_user_washout_days: int = Field(365, ge=0, le=3650)
    exclude_prior_outcome_days: Optional[int] = Field(365, ge=1, le=3650)
    # Deliberately *supported but unsafe* options, so the Methodology agent can catch them.
    require_followup_days: Optional[int] = Field(
        None, ge=1, le=3650,
        description="UNSAFE: requires observation after time zero to qualify (future-conditioned).")
    require_followup_visit_within_days: Optional[int] = Field(
        None, ge=1, le=3650,
        description="UNSAFE: requires a visit after time zero to qualify (post-baseline eligibility).")

    @field_validator("condition")
    @classmethod
    def _cond_domain(cls, v: Optional[ConceptRef]) -> Optional[ConceptRef]:
        if v is not None and v.domain != "condition":
            raise ValueError("population condition must be a condition concept")
        return v


class TimeZero(_Model):
    rule: TimeZeroRule = "first_initiation"
    assignment_window_days: int = Field(180, ge=1, le=730)


class Outcome(_Model):
    label: str = Field(min_length=1, max_length=120)
    concept: ConceptRef

    @field_validator("concept")
    @classmethod
    def _outcome_domain(cls, v: ConceptRef) -> ConceptRef:
        if v.domain not in ("condition", "visit"):
            raise ValueError("outcome must be a condition or visit concept")
        return v


class Confounder(_Model):
    id: str = Field(pattern=ID_PATTERN)
    label: str = Field(min_length=1, max_length=120)
    kind: ConfounderKind
    concept: Optional[ConceptRef] = None
    lookback_days: Optional[int] = Field(None, ge=1, le=36500)
    essential: bool = False

    @model_validator(mode="after")
    def _kind_needs_concept(self) -> "Confounder":
        if self.kind in ("condition", "drug"):
            if self.concept is None:
                raise ValueError(f"confounder '{self.id}' of kind {self.kind} needs a concept")
            if self.concept.domain != self.kind:
                raise ValueError(f"confounder '{self.id}': concept domain must be {self.kind}")
        if self.kind == "visit_count" and self.concept is not None and self.concept.domain != "visit":
            raise ValueError(f"confounder '{self.id}': visit_count concept must be a visit concept")
        return self


class AnalysisPlan(_Model):
    subgroup_confounder_id: Optional[str] = None
    adjusted_model: bool = True
    ps_weighting: bool = True


class SequentialSpec(_Model):
    """Settings for 'drug versus no drug' (risk-set / sequential-trial emulation)."""
    controls_per_treated: int = Field(4, ge=1, le=20)
    period_days: int = Field(30, ge=7, le=365)
    censor_untreated_on_initiation: bool = True


class Approval(_Model):
    approved_by: str = Field(min_length=1, max_length=80)
    approved_at: str
    protocol_hash: str


class Protocol(_Model):
    schema_version: str = "1.0"
    protocol_id: str = Field("study_001", pattern=ID_PATTERN)
    title: str = Field(min_length=1, max_length=160)
    question: str = Field(min_length=5, max_length=600)
    eligibility: Eligibility
    strategies: list[Strategy] = Field(min_length=2, max_length=2)
    time_zero: TimeZero = Field(default_factory=TimeZero)
    outcome: Outcome
    followup_days: int = Field(365, ge=7, le=1825)
    confounders: list[Confounder] = Field(default_factory=list)
    analysis: AnalysisPlan = Field(default_factory=AnalysisPlan)
    sequential: SequentialSpec = Field(default_factory=SequentialSpec)
    assumptions: list[str] = Field(default_factory=list)
    approval: Optional[Approval] = None

    @model_validator(mode="after")
    def _consistent(self) -> "Protocol":
        ids = sorted(s.id for s in self.strategies)
        if ids != ["A", "B"]:
            raise ValueError("strategies must be exactly one 'A' and one 'B'")
        a, b = self.strategy("A"), self.strategy("B")
        if a.untreated:
            raise ValueError("strategy A must be a drug")
        if not b.untreated and a.drug.signature() == b.drug.signature():
            raise ValueError("strategies A and B must use different drugs")
        if b.untreated and self.time_zero.rule != "first_initiation":
            raise ValueError("a 'no treatment' comparison needs time zero = first initiation "
                             "(patients who never start have no diagnosis-date index)")
        cids = [c.id for c in self.confounders]
        if len(cids) != len(set(cids)):
            raise ValueError("confounder ids must be unique")
        sg = self.analysis.subgroup_confounder_id
        if sg is not None and sg not in cids:
            raise ValueError(f"subgroup confounder '{sg}' is not in the confounder list")
        if self.time_zero.rule == "first_initiation" and self.eligibility.condition is None:
            pass  # allowed: population defined by drug initiation only
        if self.time_zero.rule == "diagnosis_date" and self.eligibility.condition is None:
            raise ValueError("time zero = diagnosis date requires a population condition")
        return self

    # ---- helpers ----------------------------------------------------------
    @property
    def is_sequential(self) -> bool:
        return self.strategy("B").untreated

    def strategy(self, sid: str) -> Strategy:
        return next(s for s in self.strategies if s.id == sid)

    def content_dict(self) -> dict:
        d = self.model_dump(mode="json")
        d.pop("approval", None)
        return d

    def content_hash(self) -> str:
        blob = json.dumps(self.content_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    @property
    def is_approved(self) -> bool:
        """Approval is only valid for the exact content that was approved."""
        return self.approval is not None and self.approval.protocol_hash == self.content_hash()

    def approved(self, by: str) -> "Protocol":
        stamp = Approval(approved_by=by.strip() or "researcher",
                         approved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         protocol_hash=self.content_hash())
        return self.model_copy(update={"approval": stamp})

    def unapproved(self) -> "Protocol":
        return self.model_copy(update={"approval": None})

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "Protocol":
        return cls.model_validate_json(text)
