"""Typed protocol revisions proposed by agents. They are *proposals*: applying one returns an
unapproved protocol, so the researcher must review and approve again."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from .schemas import Protocol

Action = Literal["set_time_zero_rule", "remove_future_criteria", "drop_confounders",
                 "require_prior_outcome_free"]


class Revision(BaseModel):
    id: str
    action: Action
    params: dict = {}
    description: str
    source: str = ""          # which check or mapping item raised it


def apply_revision(protocol: Protocol, rev: Revision) -> Protocol:
    p = protocol.unapproved()
    if rev.action == "set_time_zero_rule":
        tz = p.time_zero.model_copy(update={"rule": rev.params["rule"]})
        p = p.model_copy(update={"time_zero": tz})
    elif rev.action == "remove_future_criteria":
        el = p.eligibility.model_copy(update={"require_followup_days": None,
                                              "require_followup_visit_within_days": None})
        p = p.model_copy(update={"eligibility": el})
    elif rev.action == "drop_confounders":
        ids = set(rev.params["ids"])
        labels = [c.label for c in p.confounders if c.id in ids]
        keep = [c for c in p.confounders if c.id not in ids]
        sg = p.analysis.subgroup_confounder_id
        analysis = p.analysis.model_copy(update={"subgroup_confounder_id": None if sg in ids else sg})
        note = "Not measurable in this dataset, so unmeasured confounding remains: " + ", ".join(labels) + "."
        p = p.model_copy(update={"confounders": keep, "analysis": analysis,
                                 "assumptions": [a for a in p.assumptions
                                                 if not a.startswith("Not measurable in this dataset")] + [note]})
    elif rev.action == "require_prior_outcome_free":
        el = p.eligibility.model_copy(update={"exclude_prior_outcome_days": int(rev.params.get("days", 365))})
        p = p.model_copy(update={"eligibility": el})
    return Protocol.model_validate(p.model_dump())   # re-validate every revision
