"""Cohort agent: turns an *approved* protocol into a cohort using fixed, parameterised filters.

No generated SQL or Python is ever executed. Concept ids are integers resolved by the Mapping agent;
table and column names come from a fixed whitelist. Every exclusion is reason-coded and every step
reconciles (previous n - excluded = new n).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd

from . import config
from .mapping import EVENT_TABLE, MappingReport, make_set
from .schemas import Protocol

RACE_NAMES = {8527: "White", 8516: "Black or African American", 8515: "Asian",
              8557: "Native Hawaiian or Other Pacific Islander", 8657: "American Indian or Alaska Native",
              0: "Unknown / not recorded"}


class ProtocolNotApproved(Exception):
    pass


class CohortBlocked(Exception):
    pass


@dataclass
class CovariateSpec:
    col: str
    label: str
    kind: str              # binary | continuous | count
    source_id: str
    constant: bool = False


@dataclass
class CohortResult:
    df: pd.DataFrame
    attrition: pd.DataFrame
    exclusions: pd.DataFrame
    covariates: list[CovariateSpec]
    skipped: list[dict]
    design: dict = field(default_factory=dict)

    def arm_n(self) -> dict[str, int]:
        c = self.df["group"].value_counts()
        return {"A": int(c.get("A", 0)), "B": int(c.get("B", 0))}


def _cur_counts(con) -> dict:
    return {g: int(n) for g, n in con.execute("select grp, count(*) from cur group by grp").fetchall()}


POOL_CAP = 3000      # candidate comparators drawn per calendar period (keeps the search linear in people)


def _sequential_comparators(con, conds: list[str], sp, seed: int, prev: int, log_step) -> tuple[int, dict]:
    """Risk-set sampling of 'no treatment' comparators.

    For every eligible initiator (time zero = initiation date) draw people who, on that SAME date, are observed,
    meet every eligibility rule using only records up to that date, and have not yet started drug A. Nothing about
    their future is used to pick them, so a comparator who starts the drug later is still a valid comparator
    (they are censored at initiation downstream). Sampling is seeded and deterministic."""
    K, P = int(sp.controls_per_treated), int(sp.period_days)
    M = min(POOL_CAP, max(8 * K, 40))
    con.execute(f"""create or replace temp table tper as
        select tid, person_id as tpid, tz,
               cast(floor((tz - min(tz) over ()) / {P}) as integer) as per,
               min(tz) over () + cast(floor((tz - min(tz) over ()) / {P}) as integer) * {P} as pstart
        from cur""")
    con.execute(f"""create or replace temp table pool as
        select per, person_id from (
            select p.per, o.person_id,
                   row_number() over (partition by p.per order by hash(o.person_id, p.per, {int(seed)})) as rn
            from (select distinct per, pstart from tper) p
            join (select distinct person_id, observation_period_start_date as s, observation_period_end_date as e
                  from observation_period) o on p.pstart between o.s and o.e)
        where rn <= {POOL_CAP}""")
    con.execute(f"""create or replace temp table cand as
        select * from (
            select t.tid as mtid, t.tpid, t.tz, pl.person_id,
                   row_number() over (partition by t.tid order by hash(pl.person_id, t.tid, {int(seed)})) as rk
            from tper t join pool pl on pl.per = t.per where pl.person_id <> t.tpid)
        where rk <= {M}""")
    con.execute("""create or replace temp table candx as
        select * from (
            select c.mtid, c.rk, c.person_id, c.tz, 'B' as grp, cast(null as date) as init_date, b.birth_date,
                   op.observation_period_start_date as os, op.observation_period_end_date as oe, d.death_date
            from cand c
            left join birth b on b.person_id = c.person_id
            left join observation_period op on op.person_id = c.person_id
                 and c.tz between op.observation_period_start_date and op.observation_period_end_date
            left join (select person_id, min(death_date) as death_date from death group by 1) d on d.person_id = c.person_id
            qualify row_number() over (partition by c.mtid, c.person_id order by op.observation_period_start_date) = 1)""")
    allc = " and ".join(f"coalesce(({c}), false)" for c in conds) or "true"
    con.execute(f"""create or replace temp table ctl0 as
        select * from (
            select x.*, row_number() over (partition by x.person_id, x.tz order by x.mtid, x.rk) as dd
            from candx x
            where ({allc})
              and not exists (select 1 from ex e where e.person_id = x.person_id and e.sd <= x.tz))
        where dd = 1""")
    con.execute(f"""create or replace temp table ctl as
        select * from (select *, row_number() over (partition by mtid order by rk) as k from ctl0) where k <= {K}""")
    n_cand = int(con.execute("select count(*) from cand").fetchall()[0][0])
    n_elig = int(con.execute("select count(*) from ctl0").fetchall()[0][0])
    fail = con.execute("""select person_id, grp, 'NO_ELIGIBLE_COMPARATOR' as reason from cur
                          where tid not in (select mtid from ctl)""").df()
    con.execute("create or replace temp table cur as select * from cur where tid in (select mtid from ctl)")
    prev = log_step("C1", "Initiators with at least one eligible untreated comparator on the same date",
                    "NO_ELIGIBLE_COMPARATOR", prev, fail=fail)
    con.execute("""create or replace temp table cur as
        select tid, person_id, tz, grp, init_date, birth_date, os, oe, death_date, tid as matched_to from cur
        union all
        select 1000000000 + row_number() over (order by mtid, rk) as tid, person_id, tz, grp, init_date, birth_date,
               os, oe, death_date, mtid as matched_to from ctl""")
    prev = log_step("C2", f"Add up to {K} untreated comparators per initiator (same date, eligible, not yet on drug A)",
                    "COMPARATORS_ADDED", prev, added=True)
    n_t = int(con.execute("select count(*) from cur where grp = 'A'").fetchall()[0][0])
    n_c = int(con.execute("select count(*) from cur where grp = 'B'").fetchall()[0][0])
    stats = {"controls_per_treated_target": K, "comparators_per_initiator": (n_c / n_t) if n_t else 0.0,
             "initiators_without_comparator": int(len(fail)), "candidates_drawn": n_cand, "candidates_eligible": n_elig,
             "period_days": P}
    return prev, stats


def build_cohort(con: duckdb.DuckDBPyConnection, protocol: Protocol, mapping: MappingReport,
                 seed: int = config.SEED) -> CohortResult:
    if not protocol.is_approved:
        raise ProtocolNotApproved("The protocol must be approved by the researcher (unchanged since "
                                  "approval) before a cohort can be built.")
    if mapping.verdict == "BLOCKED":
        raise CohortBlocked("; ".join(mapping.blockers))

    el, tzr = protocol.eligibility, protocol.time_zero
    seq = protocol.is_sequential
    sp = protocol.sequential
    N = int(protocol.followup_days)
    a_ids, b_ids = mapping.expanded("strategy_A"), mapping.expanded("strategy_B")
    out_ids = mapping.expanded("outcome")
    pop_ids = mapping.expanded("population") if el.condition is not None else []
    make_set(con, "set_A", a_ids)
    make_set(con, "set_B", b_ids)
    make_set(con, "set_out", out_ids)
    make_set(con, "set_pop", pop_ids)
    out_tbl, out_ccol, out_dcol = EVENT_TABLE[protocol.outcome.concept.domain]

    con.execute("""create or replace temp table ex as
        select person_id, drug_exposure_start_date as sd,
               case when drug_concept_id in (select concept_id from set_A) then 'A' else 'B' end as g
        from drug_exposure
        where drug_exposure_start_date is not null
          and (drug_concept_id in (select concept_id from set_A) or drug_concept_id in (select concept_id from set_B))""")
    con.execute(f"""create or replace temp table outc as
        select person_id, {out_dcol} as d from {out_tbl}
        where {out_dcol} is not null and {out_ccol} in (select concept_id from set_out)""")
    con.execute("""create or replace temp table birth as
        select person_id, coalesce(
            try_cast(printf('%04d-%02d-%02d', year_of_birth, coalesce(nullif(month_of_birth, 0), 1),
                            coalesce(nullif(day_of_birth, 0), 1)) as date),
            try_cast(printf('%04d-01-01', year_of_birth) as date)) as birth_date from person""")

    attr: list[dict] = []
    excl: list[pd.DataFrame] = []

    def log_step(step_id, label, reason, n_before, future=False, fail: pd.DataFrame | None = None, added=False):
        counts = _cur_counts(con)
        n_after = sum(counts.values())
        fcounts = {"A": 0, "B": 0}
        if fail is not None and len(fail):
            excl.append(fail[["person_id", "reason"]].assign(step=step_id, label=label))
            for g, n in fail["grp"].value_counts().items():
                if g in fcounts:
                    fcounts[g] = int(n)
        attr.append({"step": step_id, "label": label, "reason_code": reason,
                     "n_total": n_after, "n_A": counts.get("A", 0), "n_B": counts.get("B", 0),
                     "excluded_total": 0 if added else (n_before - n_after if n_before is not None else 0),
                     "added_total": (n_after - n_before) if added else 0,
                     "excluded_A": fcounts["A"], "excluded_B": fcounts["B"], "uses_future_info": future})
        return n_after

    n_persons = con.execute("select count(*) from person").fetchall()[0][0]
    attr.append({"step": "S0", "label": "All people in the dataset", "reason_code": "",
                 "n_total": int(n_persons), "n_A": 0, "n_B": 0, "excluded_total": 0, "added_total": 0,
                 "excluded_A": 0, "excluded_B": 0, "uses_future_info": False})
    prev = int(n_persons)

    # ------------------------------------------------------------- index / time zero / assignment
    if tzr.rule == "first_initiation":
        con.execute("""create or replace temp table idx0 as select person_id, min(sd) as tz from ex group by 1""")
        con.execute("""create or replace temp table cur as
            select i.person_id, i.tz, case when count(distinct e.g) = 1 then max(e.g) end as grp, i.tz as init_date
            from idx0 i join ex e on e.person_id = i.person_id and e.sd = i.tz group by 1, 2, 4""")
        fail = con.execute("""select p.person_id, null as grp, 'NO_RECORDED_EXPOSURE' as reason from person p
                              where p.person_id not in (select person_id from idx0)""").df()
        prev = log_step("S1", "First recorded initiation of Drug A (time zero)" if seq
                        else "First recorded exposure to Drug A or Drug B (time zero)", "NO_RECORDED_EXPOSURE",
                        prev, fail=fail)
        if not seq:
            fail = con.execute("select person_id, grp, 'EXPOSED_TO_BOTH_ON_TIME_ZERO' as reason from cur where grp is null").df()
            con.execute("create or replace temp table cur as select * from cur where grp is not null")
            prev = log_step("S2", "Started both drugs on the same day (cannot assign)", "EXPOSED_TO_BOTH_ON_TIME_ZERO",
                            prev, fail=fail)
    else:  # diagnosis_date: time zero = diagnosis; assignment uses *future* initiation (deliberately unsafe)
        con.execute("""create or replace temp table dx as
            select person_id, min(condition_start_date) as tz from condition_occurrence
            where condition_start_date is not null and condition_concept_id in (select concept_id from set_pop)
            group by 1""")
        fail = con.execute("""select p.person_id, null as grp,
              case when exists (select 1 from condition_occurrence c where c.person_id = p.person_id
                   and c.condition_start_date is null and c.condition_concept_id in (select concept_id from set_pop))
                   then 'CONDITION_DATE_MISSING' else 'CONDITION_ABSENT' end as reason
            from person p where p.person_id not in (select person_id from dx)""").df()
        con.execute("create or replace temp table cur as select person_id, tz, null::varchar as grp, tz as init_date from dx")
        prev = log_step("S1", f"Has a dated record of {el.condition.label} (time zero = first diagnosis date)",
                        "CONDITION_ABSENT / CONDITION_DATE_MISSING", prev, fail=fail)
        W = int(tzr.assignment_window_days)
        con.execute(f"""create or replace temp table init0 as
            select x.person_id, min(e.sd) as init_date from cur x join ex e on e.person_id = x.person_id
            and e.sd >= x.tz and e.sd <= x.tz + {W} group by 1""")
        con.execute("""create or replace temp table init1 as
            select i.person_id, i.init_date, case when count(distinct e.g) = 1 then max(e.g) end as grp
            from init0 i join ex e on e.person_id = i.person_id and e.sd = i.init_date group by 1, 2""")
        fail = con.execute("""select x.person_id, null as grp,
              case when x.person_id in (select person_id from init0) then 'EXPOSED_TO_BOTH_ON_INITIATION_DAY'
                   else 'NO_INITIATION_IN_WINDOW' end as reason
            from cur x where x.person_id not in (select person_id from init1 where grp is not null)""").df()
        con.execute("""create or replace temp table cur as
            select x.person_id, x.tz, i.grp, i.init_date from cur x join init1 i on i.person_id = x.person_id
            where i.grp is not null""")
        prev = log_step("S2", f"Started Drug A or B within {W} days after time zero (assignment uses FUTURE information)",
                        "NO_INITIATION_IN_WINDOW", prev, future=True, fail=fail)

    # ------------------------------------------------------------- attach observation, birth, death
    con.execute("create or replace temp table cur as select row_number() over (order by person_id) as tid, * from cur")
    con.execute("""create or replace temp table cur as
        select * from (
          select x.tid, x.person_id, x.tz, x.grp, x.init_date, b.birth_date,
                 op.observation_period_start_date as os, op.observation_period_end_date as oe, d.death_date
          from cur x
          left join birth b on b.person_id = x.person_id
          left join observation_period op on op.person_id = x.person_id
               and x.tz between op.observation_period_start_date and op.observation_period_end_date
          left join (select person_id, min(death_date) as death_date from death group by 1) d on d.person_id = x.person_id
          qualify row_number() over (partition by x.tid order by op.observation_period_start_date) = 1)""")

    # ------------------------------------------------------------- eligibility rules (fixed templates)
    steps = [("R1", f"Age {el.min_age}+ at time zero", "AGE_BELOW_MINIMUM",
              f"x.birth_date is not null and (x.tz - x.birth_date) / 365.25 >= {int(el.min_age)}", False),
             ("R2", f"At least {el.min_prior_observation_days} days of prior observation",
              "INSUFFICIENT_PRIOR_OBSERVATION",
              f"x.os is not null and (x.tz - x.os) >= {int(el.min_prior_observation_days)}", False)]
    if el.condition is not None and tzr.rule == "first_initiation":
        lb = f" and c.condition_start_date >= x.tz - {int(el.condition_lookback_days)}" if el.condition_lookback_days else ""
        steps.append(("R3", f"{el.condition.label} recorded on or before time zero", "CONDITION_ABSENT_OR_UNDATED",
                      f"""exists (select 1 from condition_occurrence c where c.person_id = x.person_id
                           and c.condition_concept_id in (select concept_id from set_pop)
                           and c.condition_start_date <= x.tz{lb})""", False))
    if el.new_user_washout_days > 0:
        steps.append(("R4", f"New user: no Drug A/B in the prior {el.new_user_washout_days} days", "NOT_A_NEW_USER",
                      f"""not exists (select 1 from ex e where e.person_id = x.person_id and e.sd < x.tz
                          and e.sd >= x.tz - {int(el.new_user_washout_days)})""", False))
    if el.exclude_prior_outcome_days:
        steps.append(("R5", f"No {protocol.outcome.label.lower()} in the prior {el.exclude_prior_outcome_days} days",
                      "PRIOR_OUTCOME",
                      f"""not exists (select 1 from outc o where o.person_id = x.person_id and o.d <= x.tz
                          and o.d >= x.tz - {int(el.exclude_prior_outcome_days)})""", False))
    if el.require_followup_days:
        steps.append(("F1", f"UNSAFE: requires {el.require_followup_days} days observed AFTER time zero",
                      "FOLLOWUP_REQUIRED_AFTER_TIME_ZERO", f"x.oe >= x.tz + {int(el.require_followup_days)}", True))
    if el.require_followup_visit_within_days:
        steps.append(("F2", f"UNSAFE: requires a visit within {el.require_followup_visit_within_days} days AFTER time zero",
                      "VISIT_REQUIRED_AFTER_TIME_ZERO",
                      f"""exists (select 1 from visit_occurrence v where v.person_id = x.person_id
                          and v.visit_start_date > x.tz and v.visit_start_date <= x.tz + {int(el.require_followup_visit_within_days)})""",
                      True))
    for sid, label, code, cond, future in steps:
        reason = ("case when x.os is null then 'NO_OBSERVATION_PERIOD_AT_TIME_ZERO' else 'INSUFFICIENT_PRIOR_OBSERVATION' end"
                  if sid == "R2" else
                  """case when exists (select 1 from condition_occurrence c where c.person_id = x.person_id
                       and c.condition_start_date is null and c.condition_concept_id in (select concept_id from set_pop))
                       then 'CONDITION_DATE_MISSING' else 'CONDITION_ABSENT' end""" if sid == "R3" else f"'{code}'")
        fail = con.execute(f"select x.person_id, x.grp, ({reason}) as reason from cur x where not coalesce(({cond}), false)").df()
        con.execute(f"create or replace temp table nxt as select * from cur x where coalesce(({cond}), false)")
        con.execute("create or replace temp table cur as select * from nxt")
        prev = log_step(sid, label, code, prev, future=future, fail=fail)

    seq_stats: dict = {}
    if seq:
        conds = [c for _, _, _, c, _ in steps]
        prev, seq_stats = _sequential_comparators(con, conds, sp, seed, prev, log_step)

    # ------------------------------------------------------------- follow-up and outcome
    censor = bool(seq and sp.censor_untreated_on_initiation)
    cens_expr = ("case when x.grp = 'B' then coalesce(x.next_init - 1, date '9999-12-31') else date '9999-12-31' end"
                 if censor else "date '9999-12-31'")
    cols_now = {r[0] for r in con.execute("describe cur").fetchall()}
    mt = "x.matched_to" if "matched_to" in cols_now else "x.tid as matched_to"
    con.execute(f"""create or replace temp table cur2 as
        select x.*, (select min(e.sd) from ex e where e.person_id = x.person_id and e.sd > x.tz) as next_init
        {"" if "matched_to" in cols_now else ", x.tid as matched_to"}
        from cur x""")
    con.execute(f"""create or replace temp table fu as
        select x.*, least(x.tz + {N}, x.oe, coalesce(x.death_date, date '9999-12-31'), {cens_expr}) as end_date,
               least(x.tz + {N}, x.oe, coalesce(x.death_date, date '9999-12-31')) as end_date_alt,
               (select min(o.d) from outc o where o.person_id = x.person_id and o.d > x.tz) as first_event
        from cur2 x""")
    con.execute(f"""create or replace temp table fu2 as
        select *, (first_event is not null and first_event <= end_date) as ev,
               (first_event is not null and first_event <= end_date_alt) as ev_alt,
               case when first_event is not null and first_event <= end_date then first_event - tz else end_date - tz end as days,
               case when first_event is not null and first_event <= end_date_alt then first_event - tz else end_date_alt - tz end as days_alt,
               case when first_event is not null and first_event <= end_date then 'event'
                    when {str(censor).lower()} and grp = 'B' and next_init is not null and end_date = next_init - 1
                         and end_date < tz + {N} and end_date < least(oe, coalesce(death_date, date '9999-12-31')) then 'initiated_drug_A'
                    when end_date = tz + {N} then 'completed_followup'
                    when death_date is not null and death_date = end_date then 'death'
                    else 'end_of_observation' end as end_reason
        from fu""")

    # ------------------------------------------------------------- baseline covariates (<= time zero)
    sel, specs, skipped = [], [], []
    make_set(con, "set_excl", sorted(set(out_ids if protocol.outcome.concept.domain == "condition" else []) | set(pop_ids)))
    for c in protocol.confounders:
        item = mapping.item(f"cov:{c.id}")
        if item is None or not item.usable:
            skipped.append({"id": c.id, "label": c.label,
                            "reason": item.message if item else "not mapped"})
            continue
        col = f"cov_{c.id}"
        lb = int(c.lookback_days) if c.lookback_days else None
        if c.kind == "age":
            sel.append(f"floor((x.tz - x.birth_date) / 365.25) as {col}")
            specs.append(CovariateSpec(col, c.label, "continuous", c.id))
        elif c.kind == "sex":
            sel.append(f"cast(coalesce(p.gender_concept_id = 8532, false) as integer) as {col}")
            specs.append(CovariateSpec(col, c.label, "binary", c.id))
        elif c.kind == "race":
            sel.append("p.race_concept_id as _race")
        elif c.kind in ("condition", "drug"):
            make_set(con, f"set_{c.id}", item.expanded_ids)
            tbl, ccol, dcol = EVENT_TABLE[c.kind]
            lbs = f" and e.{dcol} >= x.tz - {lb}" if lb else ""
            sel.append(f"""cast(exists (select 1 from {tbl} e where e.person_id = x.person_id
                 and e.{ccol} in (select concept_id from set_{c.id}) and e.{dcol} <= x.tz{lbs}) as integer) as {col}""")
            specs.append(CovariateSpec(col, c.label, "binary", c.id))
        elif c.kind == "visit_count":
            flt = ""
            if c.concept is not None:
                make_set(con, f"set_{c.id}", item.expanded_ids)
                flt = f" and e.visit_concept_id in (select concept_id from set_{c.id})"
            lbs = f" and e.visit_start_date >= x.tz - {lb}" if lb else ""
            sel.append(f"""(select count(*) from visit_occurrence e where e.person_id = x.person_id{flt}
                 and e.visit_start_date <= x.tz{lbs}) as {col}""")
            specs.append(CovariateSpec(col, c.label, "count", c.id))
        elif c.kind == "distinct_conditions":
            lbs = f" and e.condition_start_date >= x.tz - {lb}" if lb else ""
            sel.append(f"""(select count(distinct e.condition_concept_id) from condition_occurrence e
                 where e.person_id = x.person_id and e.condition_concept_id not in (select concept_id from set_excl)
                 and e.condition_start_date <= x.tz{lbs}) as {col}""")
            specs.append(CovariateSpec(col, c.label, "count", c.id))
    need_p = any("p." in s for s in sel)
    cov_sql = (", " + ", ".join(sel)) if sel else ""
    df = con.execute(f"""select x.person_id, x.grp as "group", x.tz as time_zero, x.init_date,
        cast(x.ev as integer) as event, cast(x.days as integer) as followup_days, x.end_reason,
        x.first_event as event_date, x.tid as trial_id, x.matched_to,
        cast(x.ev_alt as integer) as event_alt, cast(x.days_alt as integer) as followup_days_alt{cov_sql}
        from fu2 x {"join person p on p.person_id = x.person_id" if need_p else ""} order by x.person_id""").df()
    if "_race" in df.columns:
        race = df.pop("_race").fillna(0).astype(int)
        race_names = dict(con.execute("select concept_id, concept_name from concept where domain_id = 'Race'").fetchall())
        counts = race.value_counts()
        ref = counts.index[0]
        for code, n in counts.items():
            if code != ref and n / len(df) >= 0.01:
                col = f"cov_race_{code}"
                df[col] = (race == code).astype(int)
                specs.append(CovariateSpec(col, f"Race: {RACE_NAMES.get(code, race_names.get(code, code))}", "binary", "race"))
    df["full_followup"] = df["end_reason"].isin(["event", "completed_followup"] + (["initiated_drug_A"] if seq else [])).astype(int)
    for sp in specs:
        sp.constant = bool(df[sp.col].nunique() <= 1)

    attrition = pd.DataFrame(attr)
    if "added_total" not in attrition:
        attrition["added_total"] = 0
    exclusions = pd.concat(excl, ignore_index=True) if excl else pd.DataFrame(columns=["person_id", "reason", "step", "label"])

    design = {"rule": tzr.rule, "n_final": int(len(df)), "sequential": seq, **seq_stats}
    if seq:
        b = df[df["group"] == "B"]
        design["pct_comparators_initiated_later"] = float((b["end_reason"] == "initiated_drug_A").mean()) if len(b) else 0.0
        design["distinct_persons"] = int(df["person_id"].nunique())
    if tzr.rule == "diagnosis_date":
        gap = (pd.to_datetime(df["init_date"]) - pd.to_datetime(df["time_zero"])).dt.days
        design["delay_days"] = {g: {"median": float(gap[df["group"] == g].median()),
                                    "mean": float(gap[df["group"] == g].mean())} for g in ("A", "B")}
        W = int(tzr.assignment_window_days)
        van = con.execute(f"""select count(*) from dx d where d.person_id not in (select person_id from cur)
            and d.person_id not in (select person_id from init1 where grp is not null)
            and exists (select 1 from outc o where o.person_id = d.person_id and o.d > d.tz and o.d <= d.tz + {W})""").fetchall()[0][0]
        design["vanished_before_initiation"] = int(van)
    design["future_steps"] = [a["step"] for a in attr if a["uses_future_info"]]
    return CohortResult(df=df, attrition=attrition, exclusions=exclusions, covariates=specs,
                        skipped=skipped, design=design)
