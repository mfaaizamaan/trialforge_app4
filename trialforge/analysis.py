"""Descriptive analysis with diagnostics. Deterministic: the same cohort always gives the same numbers.

Nothing here claims causal validity. The adjusted model and weighting are exploratory sensitivity
analyses and are refused (with the reason shown) when the data cannot support them.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

from . import config
from .cohort import CohortResult
from .schemas import Protocol

Z = 1.959964


def _f(x):
    return None if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else float(x)


def risk_ratio(a: int, n1: int, b: int, n0: int) -> dict:
    """Risk ratio and difference with Wald 95% ranges. Haldane correction when a cell is zero."""
    corrected = a == 0 or b == 0
    aa, bb, nn1, nn0 = (a + 0.5, b + 0.5, n1 + 1, n0 + 1) if corrected else (a, b, n1, n0)
    if n1 == 0 or n0 == 0:
        return {"rr": None, "lo": None, "hi": None, "rd": None, "rd_lo": None, "rd_hi": None, "corrected": False}
    p1, p0 = aa / nn1, bb / nn0
    rr = p1 / p0
    se = math.sqrt(1 / aa - 1 / nn1 + 1 / bb - 1 / nn0)
    rd = a / n1 - b / n0
    se_rd = math.sqrt((a / n1) * (1 - a / n1) / n1 + (b / n0) * (1 - b / n0) / n0)
    return {"rr": rr, "lo": math.exp(math.log(rr) - Z * se), "hi": math.exp(math.log(rr) + Z * se),
            "rd": rd, "rd_lo": rd - Z * se_rd, "rd_hi": rd + Z * se_rd, "corrected": corrected}


def _wmean(x, w):
    return float(np.average(x, weights=w)) if len(x) and np.sum(w) > 0 else float("nan")


def smd(xa: np.ndarray, xb: np.ndarray, kind: str, wa=None, wb=None) -> float:
    wa = np.ones(len(xa)) if wa is None else wa
    wb = np.ones(len(xb)) if wb is None else wb
    if len(xa) == 0 or len(xb) == 0:
        return float("nan")
    ma, mb = _wmean(xa, wa), _wmean(xb, wb)
    if kind == "binary":
        va, vb = ma * (1 - ma), mb * (1 - mb)
    else:
        va = float(np.average((xa - ma) ** 2, weights=wa))
        vb = float(np.average((xb - mb) ** 2, weights=wb))
    denom = math.sqrt((va + vb) / 2)
    return 0.0 if denom == 0 else abs(ma - mb) / denom


def baseline_table(cohort: CohortResult, weights: np.ndarray | None = None) -> list[dict]:
    df = cohort.df
    ia, ib = (df["group"] == "A").to_numpy(), (df["group"] == "B").to_numpy()
    rows = []
    for sp in cohort.covariates:
        x = df[sp.col].to_numpy(dtype=float)
        wa = weights[ia] if weights is not None else None
        wb = weights[ib] if weights is not None else None
        if sp.kind == "binary":
            va, vb = _wmean(x[ia], wa if wa is not None else np.ones(ia.sum())) * 100, \
                _wmean(x[ib], wb if wb is not None else np.ones(ib.sum())) * 100
        else:
            va, vb = _wmean(x[ia], wa if wa is not None else np.ones(ia.sum())), \
                _wmean(x[ib], wb if wb is not None else np.ones(ib.sum()))
        s = smd(x[ia], x[ib], "binary" if sp.kind == "binary" else "continuous", wa, wb)
        rows.append({"col": sp.col, "id": sp.source_id, "label": sp.label, "kind": sp.kind,
                     "A": _f(va), "B": _f(vb), "smd": _f(s), "imbalanced": bool(s > config.SMD_THRESHOLD),
                     "constant": sp.constant})
    return rows


# ---------------------------------------------------------------- propensity score
def _model_columns(cohort: CohortResult) -> list[str]:
    return [sp.col for sp in cohort.covariates if not sp.constant]


def _design_matrix(cohort: CohortResult, cols: list[str]) -> np.ndarray:
    X = cohort.df[cols].to_numpy(dtype=float).copy()
    for j, c in enumerate(cols):                      # scale for numerical stability
        sd = X[:, j].std()
        if sd > 0 and cohort.df[c].nunique() > 2:
            X[:, j] = (X[:, j] - X[:, j].mean()) / sd
    return X


def fit_ps(cohort: CohortResult) -> dict:
    """Propensity of receiving Drug A given baseline covariates (outcome-blind)."""
    df = cohort.df
    cols = _model_columns(cohort)
    y = (df["group"] == "A").astype(float).to_numpy()
    if len(df) == 0 or y.sum() == 0 or y.sum() == len(y):
        return {"status": "not_estimated", "reason": "need patients in both strategies"}
    if not cols:
        return {"status": "not_estimated", "reason": "no varying baseline covariates"}
    X = sm.add_constant(_design_matrix(cohort, cols), has_constant="add")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return {"status": "not_estimated", "reason": "baseline covariates are perfectly collinear"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", PerfectSeparationWarning)
            res = sm.Logit(y, X).fit(disp=0, maxiter=200)
        ps = res.predict(X)
        method = "logistic regression"
    except Exception:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.GLM(y, X, family=sm.families.Binomial()).fit_regularized(alpha=0.001, L1_wt=0.0, maxiter=300)
            ps = 1 / (1 + np.exp(-X @ res.params))
            method = "ridge-penalised logistic regression (plain fit did not converge)"
        except Exception as e:  # pragma: no cover
            return {"status": "not_estimated", "reason": f"propensity model failed: {type(e).__name__}"}
    ps = np.clip(np.asarray(ps, dtype=float), 1e-6, 1 - 1e-6)
    r = rankdata(ps)
    n1, n0 = y.sum(), len(y) - y.sum()
    auc = float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    extreme = float(np.mean((ps < config.PS_EXTREME_LOW) | (ps > config.PS_EXTREME_HIGH)))
    pa = y.mean()
    w = np.where(y == 1, pa / ps, (1 - pa) / (1 - ps))
    lo, hi = np.percentile(w, [config.PS_TRUNCATE[0] * 100, config.PS_TRUNCATE[1] * 100])
    w = np.clip(w, lo, hi)
    return {"status": "estimated", "method": method, "ps": ps, "weights": w, "auc": auc,
            "pct_extreme": extreme, "range_A": [float(ps[y == 1].min()), float(ps[y == 1].max())],
            "range_B": [float(ps[y == 0].min()), float(ps[y == 0].max())],
            "max_weight": float(w.max()), "n_covariates": len(cols)}


def _poisson_rr(y, arm, X_extra=None, weights=None, groups=None) -> dict | None:
    X = np.column_stack([np.ones(len(y)), arm] + ([X_extra] if X_extra is not None else []))
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = {"freq_weights": weights} if weights is not None else {}
            fam = sm.GLM(y, X, family=sm.families.Poisson(), **kw)
            res = (fam.fit(cov_type="cluster", cov_kwds={"groups": np.asarray(groups)}, maxiter=200)
                   if groups is not None else fam.fit(cov_type="HC1", maxiter=200))
        if not np.isfinite(res.params[1]) or not np.isfinite(res.bse[1]):
            return None
        b, se = float(res.params[1]), float(res.bse[1])
        return {"rr": math.exp(b), "lo": math.exp(b - Z * se), "hi": math.exp(b + Z * se)}
    except Exception:
        return None


# ---------------------------------------------------------------- Kaplan-Meier
def kaplan_meier(days: np.ndarray, event: np.ndarray, horizon: int) -> dict:
    """Cumulative incidence 1 - S(t) with Greenwood 95% limits; censored patients leave the risk set."""
    order = np.argsort(days, kind="stable")
    d, e = days[order], event[order]
    t_unique = np.unique(d[e == 1])
    n_at_risk = len(d)
    s, var_sum = 1.0, 0.0
    ts, ci, lo, hi = [0.0], [0.0], [0.0], [0.0]
    for t in t_unique:
        at_risk = int(np.sum(d >= t))
        ev = int(np.sum((d == t) & (e == 1)))
        if at_risk > 0 and ev > 0:
            s *= 1 - ev / at_risk
            if at_risk > ev:
                var_sum += ev / (at_risk * (at_risk - ev))
        se = s * math.sqrt(var_sum)
        ts.append(float(t))
        ci.append(1 - s)
        lo.append(max(0.0, 1 - s - Z * se))
        hi.append(min(1.0, 1 - s + Z * se))
    ts.append(float(horizon))
    ci.append(ci[-1]); lo.append(lo[-1]); hi.append(hi[-1])
    marks = {int(m): int(np.sum(days >= m)) for m in np.linspace(0, horizon, 5).astype(int)}
    return {"t": ts, "ci": ci, "lo": lo, "hi": hi, "at_risk": marks, "risk_at_horizon": float(ci[-1])}


# ---------------------------------------------------------------- orchestration
def design_diagnostics(cohort: CohortResult) -> dict:
    """Outcome-blind diagnostics used by the design checks: balance, overlap and follow-up."""
    ps = fit_ps(cohort)
    base = baseline_table(cohort)
    if ps.get("status") == "estimated":
        after = baseline_table(cohort, ps["weights"])
        for b, a in zip(base, after):
            b["smd_weighted"] = a["smd"]
    df = cohort.df
    fu = {}
    for g in ("A", "B"):
        s = df[df["group"] == g]
        fu[g] = {"n": int(len(s)), "full_followup": _f(s["full_followup"].mean()) if len(s) else None,
                 "median_days": _f(s["followup_days"].median()) if len(s) else None,
                 "censored_early": int((s["end_reason"].isin(["end_of_observation", "death"])).sum())}
    ps_public = {k: v for k, v in ps.items() if k not in ("ps", "weights")}
    return {"baseline": base, "ps": ps_public, "followup": fu, "_ps_full": ps}


def _subgroup(cohort: CohortResult, protocol: Protocol) -> dict | None:
    sg = protocol.analysis.subgroup_confounder_id
    if not sg:
        return None
    sp = next((s for s in cohort.covariates if s.source_id == sg), None)
    conf = next(c for c in protocol.confounders if c.id == sg)
    if sp is None:
        return {"id": sg, "label": conf.label, "note": "subgroup variable not measurable in this dataset", "strata": []}
    if sp.kind == "continuous":
        return {"id": sg, "label": conf.label, "note": "subgroups need a yes/no variable", "strata": []}
    df = cohort.df
    flag = df[sp.col] > 0
    strata = []
    for name, mask in ((f"No: {conf.label}", ~flag), (f"Yes: {conf.label}", flag)):
        s = df[mask]
        a, b = s[s["group"] == "A"], s[s["group"] == "B"]
        r = risk_ratio(int(a["event"].sum()), len(a), int(b["event"].sum()), len(b))
        sparse = bool(min(len(a), len(b)) < config.MIN_CELL or
                      min(int(a["event"].sum()), int(b["event"].sum())) < config.MIN_EVENTS)
        strata.append({"name": name, "A": {"n": len(a), "events": int(a["event"].sum()),
                                          "risk": _f(a["event"].mean()) if len(a) else None},
                       "B": {"n": len(b), "events": int(b["event"].sum()),
                             "risk": _f(b["event"].mean()) if len(b) else None},
                       **{k: _f(v) if k != "corrected" else v for k, v in r.items()}, "sparse": sparse})
    return {"id": sg, "label": conf.label, "strata": strata}


# ---------------------------------------------------------------- sequential ("drug vs no drug") analysis
def _expand(days: np.ndarray, L: int):
    """Person-interval rows: one per L-day interval a trial row contributes follow-up to."""
    nint = np.where(days <= 0, 0, np.ceil(days / L).astype(int))
    ri = np.repeat(np.arange(len(days)), nint)
    starts = np.cumsum(nint) - nint
    k = np.arange(len(ri)) - np.repeat(starts, nint)
    last = k == (nint[ri] - 1)
    return ri, k, last


def _logit_fit(Z: np.ndarray, y: np.ndarray, iters: int = 25) -> np.ndarray:
    """Plain Newton-Raphson logistic regression (tiny ridge for stability); returns linear predictor weights."""
    b = np.zeros(Z.shape[1])
    for _ in range(iters):
        eta = np.clip(Z @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = (Z * W[:, None]).T @ Z + 1e-6 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, Z.T @ (y - p))
        b = b + step
        if np.max(np.abs(step)) < 1e-7:
            break
    return b


def _cens_weights(ri, k, ce, isB_row, X, n_rows) -> tuple[np.ndarray, str]:
    """Time-varying inverse-probability-of-censoring weights for comparators who start the drug.

    P(start in interval k | still uncensored, baseline covariates, k) comes from a pooled logistic model; a
    comparator's weight at interval k is 1 / prod_{j<k} (1 - p_j). Weights above their 99th percentile are capped."""
    cw = np.ones(len(ri))
    m = isB_row[ri]
    if ce[m].sum() < 5:
        return cw, "too few comparators started the drug to model censoring"
    Z = np.column_stack([np.ones(m.sum()), X[ri[m]], k[m], k[m] ** 2.0])
    try:
        b = _logit_fit(Z, ce[m].astype(float))
        p = np.clip(1 / (1 + np.exp(-np.clip(Z @ b, -30, 30))), 0, 0.95)
    except Exception as e:
        return cw, f"censoring model failed ({type(e).__name__})"
    lg = -np.log(1 - p)
    rid = ri[m]
    first = np.r_[True, rid[1:] != rid[:-1]]
    before = np.cumsum(lg) - lg
    w = np.exp(before - before[first][np.cumsum(first) - 1])
    w = np.minimum(w, np.percentile(w, 99))
    cw[m] = w
    return cw, ""


def _risk_curve(k, w, ev, K) -> np.ndarray:
    num = np.bincount(k, weights=w * ev, minlength=K)
    den = np.bincount(k, weights=w, minlength=K)
    h = np.divide(num, den, out=np.zeros(K), where=den > 0)
    return np.r_[0.0, 1 - np.cumprod(1 - h)]


def _pp_once(days, event, cens_row, isA_row, X, psw, L, K, censor):
    ri, k, last = _expand(days, L)
    ev = (last & (event[ri] == 1)).astype(float)
    ce = last & cens_row[ri] & (event[ri] == 0)
    note = ""
    cw = np.ones(len(ri))
    if censor:
        cw, note = _cens_weights(ri, k, ce, ~isA_row, X, len(days))
    out = {}
    for name, ww in (("crude", cw), ("weighted", cw * (psw[ri] if psw is not None else 1.0))):
        for g, sel in (("A", isA_row[ri]), ("B", ~isA_row[ri])):
            out[(name, g)] = _risk_curve(k[sel], ww[sel], ev[sel], K)
    return out, note


def _pp_estimate(cohort: CohortResult, protocol: Protocol, psw, event_col: str, days_col: str, censor: bool,
                 reps: int, seed: int) -> dict:
    df = cohort.df
    L, N = int(config.PP_INTERVAL_DAYS), int(protocol.followup_days)
    K = int(math.ceil(N / L))
    cols = _model_columns(cohort)
    X = _design_matrix(cohort, cols) if cols else np.zeros((len(df), 0))
    days = df[days_col].to_numpy(int)
    event = df[event_col].to_numpy(int)
    cens = (df["end_reason"] == "initiated_drug_A").to_numpy() if censor else np.zeros(len(df), bool)
    isA = (df["group"] == "A").to_numpy()
    point, note = _pp_once(days, event, cens, isA, X, psw, L, K, censor)
    pid_groups = list(df.groupby("person_id").indices.values())
    rng = np.random.default_rng(seed)
    boots = {key: [] for key in point}
    for _ in range(reps):
        draw = rng.integers(0, len(pid_groups), len(pid_groups))
        idx = np.concatenate([pid_groups[i] for i in draw])
        o, _n = _pp_once(days[idx], event[idx], cens[idx], isA[idx], X[idx], None if psw is None else psw[idx], L, K, censor)
        for key, v in o.items():
            boots[key].append(v)
    res = {"note": note, "K": K, "L": L, "reps": reps}
    for name in ("crude", "weighted"):
        ra, rb = point[(name, "A")][-1], point[(name, "B")][-1]
        rr = ra / rb if rb > 0 else None
        ba, bb = np.array(boots[(name, "A")])[:, -1], np.array(boots[(name, "B")])[:, -1]
        ok = bb > 0
        lr = np.log(np.clip(ba[ok], 1e-9, None) / bb[ok]) if ok.any() else np.array([])
        lo, hi = (float(np.exp(np.percentile(lr, 2.5))), float(np.exp(np.percentile(lr, 97.5)))) if len(lr) >= 15 and rr else (None, None)
        res[name] = {"rr": _f(rr), "lo": _f(lo), "hi": _f(hi), "risk_A": _f(ra), "risk_B": _f(rb)}
    bands = {}
    for g in ("A", "B"):
        arr = np.array(boots[("crude", g)])
        bands[g] = (np.percentile(arr, 2.5, axis=0), np.percentile(arr, 97.5, axis=0), point[("crude", g)])
    res["curves"] = bands
    return res


def _analyse_sequential(cohort: CohortResult, protocol: Protocol, diag: dict, reps: int | None = None) -> dict:
    df, N = cohort.df, protocol.followup_days
    reps = config.BOOTSTRAP_REPS if reps is None else reps
    ps = diag["_ps_full"]
    psw = ps["weights"] if ps.get("status") == "estimated" else None
    censor = bool(protocol.sequential.censor_untreated_on_initiation)
    main = _pp_estimate(cohort, protocol, psw, "event", "followup_days", censor, reps, config.SEED)
    alt = _pp_estimate(cohort, protocol, psw, "event_alt", "followup_days_alt", False, reps, config.SEED + 1)
    arms = {}
    for g in ("A", "B"):
        s = df[df["group"] == g]
        arms[g] = {"n": int(len(s)), "events": int(s["event"].sum()),
                   "risk": main["crude"]["risk_" + g], "km_risk": main["crude"]["risk_" + g]}
    method = ("censoring-weighted cumulative incidence (comparators censored when they start the drug, re-weighted "
              "by baseline covariates over time); 95% range from a bootstrap over people" if censor else
              "cumulative incidence by assigned group; 95% range from a bootstrap over people")
    crude = {**main["crude"], "method": method, "km_rr": main["crude"]["rr"]}

    def adjusted_of(block, label):
        w = block["weighted"]
        if psw is None:
            return {"status": "not_estimated", "reason": ps.get("reason", "propensity model unavailable")}
        if w["rr"] is None:
            return {"status": "not_estimated", "reason": "weighted risk could not be computed"}
        return {"status": "estimated", "method": label, "n_covariates": ps.get("n_covariates"),
                "rr": w["rr"], "lo": w["lo"], "hi": w["hi"], "risk_A": w["risk_A"], "risk_B": w["risk_B"]}
    lab = "propensity-score weighted" + (" and censoring-weighted" if censor else "") + " cumulative incidence; bootstrap range"
    adjusted = adjusted_of(main, lab) if protocol.analysis.adjusted_model or protocol.analysis.ps_weighting else {"status": "not_requested"}
    km = {}
    L = main["L"]
    ts = [float(t) for t in np.minimum(np.arange(main["K"] + 1) * L, N)]
    for g in ("A", "B"):
        lo, hi, pt = main["curves"][g]
        sg = df[df["group"] == g]
        marks = {int(m): int(np.sum(sg["followup_days"].to_numpy() >= m)) for m in np.linspace(0, N, 5).astype(int)}
        km[g] = {"t": ts, "ci": [float(x) for x in pt], "lo": [float(x) for x in lo], "hi": [float(x) for x in hi],
                 "at_risk": marks, "risk_at_horizon": float(pt[-1])}
    kept = df[df["end_reason"] != "initiated_drug_A"] if censor else df
    sub = _subgroup(CohortResult(df=kept, attrition=cohort.attrition, exclusions=cohort.exclusions,
                                 covariates=cohort.covariates, skipped=cohort.skipped, design=cohort.design), protocol)
    if sub and sub.get("strata"):
        sub["note"] = "Approximate: unweighted, comparators censored at initiation are left out."
    alt_crude = {**alt["crude"]}
    return {"arms": arms, "crude": crude, "subgroup": sub, "adjusted": adjusted, "ipw": {"status": "not_requested"},
            "ps": diag["ps"], "baseline": diag["baseline"], "km": km, "followup": diag["followup"],
            "followup_days": N, "n": int(len(df)),
            "sequential": {"censored_on_initiation": censor, "censoring_note": main["note"], "bootstrap_reps": reps,
                           "persons": int(df["person_id"].nunique()),
                           "pct_comparators_initiated_later": cohort.design.get("pct_comparators_initiated_later", 0.0),
                           "as_assigned": {"crude": alt_crude, "adjusted": adjusted_of(alt, "propensity-score weighted; bootstrap range")}}}


def analyse(cohort: CohortResult, protocol: Protocol, diag: dict | None = None) -> dict:
    df = cohort.df
    N = protocol.followup_days
    diag = diag or design_diagnostics(cohort)
    if cohort.design.get("sequential"):
        return _analyse_sequential(cohort, protocol, diag)
    ps = diag["_ps_full"]
    arms, km = {}, {}
    for g in ("A", "B"):
        s = df[df["group"] == g]
        k = kaplan_meier(s["followup_days"].to_numpy(dtype=float), s["event"].to_numpy(), N) if len(s) else None
        km[g] = k
        arms[g] = {"n": int(len(s)), "events": int(s["event"].sum()),
                   "risk": _f(s["event"].mean()) if len(s) else None,
                   "km_risk": _f(k["risk_at_horizon"]) if k else None}
    crude = risk_ratio(arms["A"]["events"], arms["A"]["n"], arms["B"]["events"], arms["B"]["n"])
    crude = {k: (_f(v) if k != "corrected" else v) for k, v in crude.items()}
    crude["km_rr"] = _f(arms["A"]["km_risk"] / arms["B"]["km_risk"]) if arms["A"]["km_risk"] and arms["B"]["km_risk"] else None

    y = df["event"].to_numpy(dtype=float)
    arm = (df["group"] == "A").astype(float).to_numpy()
    cols = _model_columns(cohort)

    adjusted = {"status": "not_requested"}
    if protocol.analysis.adjusted_model:
        n_events = int(min(y.sum(), len(y) - y.sum()))
        n_params = len(cols) + 2
        if not cols:
            adjusted = {"status": "not_estimated", "reason": "no varying baseline covariates to adjust for"}
        elif n_events / n_params < config.EVENTS_PER_PARAMETER:
            adjusted = {"status": "not_estimated",
                        "reason": f"too few events for {n_params} parameters ({n_events} events; "
                                  f"need at least {config.EVENTS_PER_PARAMETER} per parameter)"}
        else:
            r = _poisson_rr(y, arm, _design_matrix(cohort, cols))
            adjusted = ({"status": "estimated", "n_covariates": len(cols),
                         "method": "Poisson regression with robust variance (risk ratio)", **r}
                        if r else {"status": "not_estimated",
                                   "reason": "model did not converge or covariates are collinear"})

    ipw = {"status": "not_requested"}
    if protocol.analysis.ps_weighting:
        if ps.get("status") != "estimated":
            ipw = {"status": "not_estimated", "reason": ps.get("reason", "propensity model unavailable")}
        else:
            w = ps["weights"]
            r = _poisson_rr(y, arm, None, w)
            risks = {g: _f(np.average(y[(df["group"] == g).to_numpy()], weights=w[(df["group"] == g).to_numpy()]))
                     for g in ("A", "B") if (df["group"] == g).any()}
            ipw = ({"status": "estimated", "method": "stabilised propensity-score weighting (1st-99th percentile "
                    "truncation); approximate robust interval", "risk_A": risks.get("A"), "risk_B": risks.get("B"), **r}
                   if r else {"status": "not_estimated", "reason": "weighted model did not converge"})

    return {"arms": arms, "crude": crude, "subgroup": _subgroup(cohort, protocol), "adjusted": adjusted,
            "ipw": ipw, "ps": diag["ps"], "baseline": diag["baseline"], "km": km, "followup": diag["followup"],
            "followup_days": N, "n": int(len(df))}
