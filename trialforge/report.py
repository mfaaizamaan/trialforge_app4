"""Self-contained HTML report (inline SVG, no network). Use the browser's Print > Save as PDF for a PDF."""
from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone

from . import config

CSS = """
:root{--ink:#0E1F3D;--soft:#5b6477;--paper:#F5F1EA;--card:#FFFEFB;--rule:#E4DDD1;--a:#2F5BB7;--b:#FF6F61;--tint:#e8eefb;--good:#1E8A5F;--warn:#D98E04;--bad:#D0342C}
@media (prefers-color-scheme:dark){:root{--ink:#e6ebf2;--soft:#9aa8bb;--paper:#0f1722;--card:#162131;--rule:#2a3749;--a:#7ea2f0;--b:#ff8b7e;--tint:#15233f;--good:#5cc983;--warn:#e3a64a;--bad:#ff7b70}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 "Segoe UI",system-ui,-apple-system,Arial,sans-serif}
.page{max-width:1100px;margin:0 auto;padding:26px 18px 40px;display:grid;gap:14px}
h1,h2{font-family:Georgia,"Times New Roman",serif;margin:0}h1{font-size:30px;line-height:1.15}h2{font-size:19px}
.eyebrow{font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:#E5533F;font-weight:700}
.mast{border-bottom:3px solid #FF6F61;padding-bottom:12px}.sub{color:var(--soft);margin:6px 0 0;max-width:70ch}
.meta{color:var(--soft);font-size:12px;margin-top:6px}
.banner{background:#FFE9DB;border:1px solid #f1c3a8;border-left:5px solid #FF6F61;border-radius:10px;color:#5a2a20;padding:8px 14px;font-size:13px}
.card{background:var(--card);border:1px solid var(--rule);border-radius:14px;box-shadow:0 6px 18px rgba(14,31,61,.05);padding:15px 18px;min-width:0}
.card h2 .n{font:600 11px system-ui;letter-spacing:.08em;color:var(--soft);margin-right:8px}
.lead{margin:8px 0 0}.soft{color:var(--soft)}.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:8px}th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--soft);font-weight:600}.num{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}.tile{border:1px solid var(--rule);border-radius:6px;padding:8px 10px}
.tile .v{font:500 22px ui-monospace,Consolas,monospace}.tile .l{font-size:11.5px;color:var(--soft)}
.pill{display:inline-block;min-width:54px;text-align:center;font-size:10.5px;font-weight:600;letter-spacing:.06em;border-radius:4px;padding:2px 6px;color:#fff}
.pass,.green{background:var(--good)}.warn,.amber{background:var(--warn)}.fail,.red{background:var(--bad)}
.chk{display:grid;grid-template-columns:70px 1fr;gap:10px;padding:8px 0;border-bottom:1px solid var(--rule);font-size:12.5px}.chk:last-child{border:0}
.chk .t{font-weight:600}.ev{color:var(--soft);font-size:11.5px;margin-top:2px;word-break:break-word}
.verdict{background:linear-gradient(135deg,#0E1F3D,#17315E);color:#F5F1EA;border-radius:14px;padding:16px 20px}.verdict b{font-family:Georgia,serif;font-size:17px;color:#FFBE98}
.verdict p{margin:6px 0 0}.legend{display:flex;gap:14px;font-size:12px;color:var(--soft);flex-wrap:wrap;margin-top:6px}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
svg text{font-family:"Segoe UI",system-ui,Arial,sans-serif}.foot{font-size:11.5px;color:var(--soft);border-top:1px solid var(--rule);padding-top:10px}
@media (max-width:760px){.cols{grid-template-columns:1fr}.tiles{grid-template-columns:1fr 1fr}}
@media print{body{background:#fff;color:#000}.card,.banner{break-inside:avoid}.page{padding:0}}
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def pct(x, d=1) -> str:
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def fnum(x, d=2) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


# ------------------------------------------------------------------ SVG charts
def svg_attrition(att) -> str:
    rows = [r for r in att.to_dict("records") if r["step"] != "S0"]
    W, rowH = 560, 44
    mx = max([r["n_A"] for r in rows] + [r["n_B"] for r in rows] + [1])
    s = [f'<svg viewBox="0 0 {W} {len(rows) * rowH + 6}" width="100%" role="img" aria-label="Patients remaining after each rule">']
    for i, r in enumerate(rows):
        y = i * rowH
        s.append(f'<text x="0" y="{y + 12}" font-size="11.5" fill="var(--soft)">{esc(r["label"])[:80]}</text>')
        for j, (k, c) in enumerate((("n_A", "var(--a)"), ("n_B", "var(--b)"))):
            w = r[k] / mx * (W - 80)
            yy = y + 18 + j * 12
            s.append(f'<rect x="0" y="{yy}" width="{w:.1f}" height="9" rx="2" fill="{c}"/>'
                     f'<text x="{w + 6:.1f}" y="{yy + 8.5}" font-size="11" class="num" fill="var(--ink)">{r[k]:,}</text>')
    s.append("</svg>")
    return "".join(s)


def svg_love(base) -> str:
    rows = sorted([r for r in base if not r["constant"]], key=lambda r: -(r["smd"] or 0))[:16]
    W, L, rowH, top = 640, 220, 24, 30
    mx = max([0.2] + [r["smd"] or 0 for r in rows]) * 1.1
    X = lambda v: L + v / mx * (W - L - 20)
    H = top + len(rows) * rowH + 12
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Standardised differences before and after weighting">']
    s.append(f'<line x1="{X(config.SMD_THRESHOLD):.1f}" x2="{X(config.SMD_THRESHOLD):.1f}" y1="{top - 8}" y2="{H - 8}" stroke="var(--bad)" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{X(config.SMD_THRESHOLD):.1f}" y="{top - 14}" font-size="11" text-anchor="middle" fill="var(--bad)">0.10</text>')
    for t in [v / 10 for v in range(0, 11, 2) if v / 10 <= mx and v / 10 != config.SMD_THRESHOLD]:
        s.append(f'<text x="{X(t):.1f}" y="{top - 14}" font-size="11" text-anchor="middle" class="num" fill="var(--soft)">{t:.1f}</text>')
    for i, r in enumerate(rows):
        y = top + i * rowH + rowH / 2
        s.append(f'<text x="{L - 10}" y="{y + 4}" text-anchor="end" font-size="12" fill="var(--ink)">{esc(r["label"])[:34]}</text>')
        s.append(f'<circle cx="{X(r["smd"]):.1f}" cy="{y}" r="5" fill="none" stroke="var(--b)" stroke-width="2"/>')
        if r.get("smd_weighted") is not None:
            s.append(f'<circle cx="{X(r["smd_weighted"]):.1f}" cy="{y}" r="5" fill="var(--a)"/>')
    s.append("</svg>")
    return "".join(s)


def svg_forest(rows) -> str:
    rows = [r for r in rows if r.get("rr")]
    if not rows:
        return "<p class='soft'>No estimates available.</p>"
    lo = min(0.4, min(r["lo"] for r in rows) * 0.85)
    hi = max(2.5, max(r["hi"] for r in rows) * 1.15)
    W, L, R, top, rowH = 700, 210, 150, 34, 38
    lmin, lmax = math.log(lo), math.log(hi)
    X = lambda v: L + (math.log(max(min(v, hi), lo)) - lmin) / (lmax - lmin) * (W - L - R)
    H = top + len(rows) * rowH + 40
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Risk ratios, Drug A versus Drug B">']
    s.append(f'<rect x="{X(lo):.1f}" y="{top - 8}" width="{X(1) - X(lo):.1f}" height="{len(rows) * rowH}" fill="var(--tint)" opacity=".6"/>')
    ticks = [t for t in (0.25, 0.5, 1, 2, 4) if lo <= t <= hi]
    for t in ticks:
        s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 8}" y2="{top + len(rows) * rowH - 6}" stroke="{"var(--ink)" if t == 1 else "var(--rule)"}" stroke-dasharray="{"" if t == 1 else "3 3"}"/>')
        s.append(f'<text x="{X(t):.1f}" y="{top + len(rows) * rowH + 10}" text-anchor="middle" font-size="11" class="num" fill="var(--soft)">{t:g}</text>')
    s.append(f'<text x="{(X(lo) + X(1)) / 2:.1f}" y="{top + len(rows) * rowH + 30}" text-anchor="middle" font-size="11.5" fill="var(--soft)">← lower risk with A</text>')
    s.append(f'<text x="{(X(1) + X(hi)) / 2:.1f}" y="{top + len(rows) * rowH + 30}" text-anchor="middle" font-size="11.5" fill="var(--soft)">higher risk with A →</text>')
    s.append(f'<text x="{X(1):.1f}" y="14" text-anchor="middle" font-size="11" font-weight="600" fill="var(--soft)">RISK RATIO, A vs B (log scale, 95% range)</text>')
    for i, r in enumerate(rows):
        y = top + i * rowH + rowH / 2 - 8
        c = "var(--bad)" if r["rr"] > 1 else "var(--good)"
        s.append(f'<text x="0" y="{y + 4}" font-size="12.5" font-weight="600" fill="var(--ink)">{esc(r["label"])[:36]}</text>')
        if r.get("sub"):
            s.append(f'<text x="0" y="{y + 18}" font-size="10.5" fill="var(--soft)">{esc(r["sub"])[:60]}</text>')
        s.append(f'<line x1="{X(r["lo"]):.1f}" x2="{X(r["hi"]):.1f}" y1="{y + 4}" y2="{y + 4}" stroke="{c}" stroke-width="2"/>')
        shape = (f'<rect x="{X(r["rr"]) - 6:.1f}" y="{y - 2}" width="12" height="12" fill="{c}" transform="rotate(45 {X(r["rr"]):.1f} {y + 4})"/>'
                 if r.get("raw") else f'<rect x="{X(r["rr"]) - 5:.1f}" y="{y - 1}" width="10" height="10" fill="{c}"/>')
        s.append(shape)
        s.append(f'<text x="{W}" y="{y + 3}" text-anchor="end" font-size="14" class="num" fill="{c}">{r["rr"]:.2f}</text>')
        s.append(f'<text x="{W}" y="{y + 17}" text-anchor="end" font-size="10.5" class="num" fill="var(--soft)">{r["lo"]:.2f}–{r["hi"]:.2f}</text>')
    s.append("</svg>")
    return "".join(s)


def svg_km(km, horizon) -> str:
    W, H, L, B, T = 640, 260, 54, 34, 14
    ymax = max([0.05] + [k["hi"][-1] for k in km.values() if k]) * 1.1
    X = lambda t: L + t / horizon * (W - L - 16)
    Y = lambda v: T + (1 - v / ymax) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Cumulative incidence over follow-up">']
    for i in range(5):
        v = ymax * i / 4
        s.append(f'<line x1="{L}" x2="{W - 16}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--rule)"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" class="num" fill="var(--soft)">{v * 100:.0f}%</text>')
    for i in range(5):
        t = horizon * i / 4
        s.append(f'<text x="{X(t):.1f}" y="{H - 14}" text-anchor="middle" font-size="11" class="num" fill="var(--soft)">{t:.0f}</text>')
    s.append(f'<text x="{(L + W) / 2:.0f}" y="{H - 1}" text-anchor="middle" font-size="11.5" fill="var(--soft)">days since time zero</text>')
    for g, col in (("A", "var(--a)"), ("B", "var(--b)")):
        k = km.get(g)
        if not k:
            continue
        pts_hi = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(k["t"], k["hi"]))
        pts_lo = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(reversed(k["t"]), reversed(k["lo"])))
        s.append(f'<polygon points="{pts_hi} {pts_lo}" fill="{col}" opacity=".12"/>')
        path = []
        for i, (t, v) in enumerate(zip(k["t"], k["ci"])):
            path.append(f'{"M" if i == 0 else "H"}{X(t):.1f} {"" if i == 0 else f"V{Y(v):.1f}"}' if False else
                        (f"M{X(t):.1f},{Y(v):.1f}" if i == 0 else f"H{X(t):.1f} V{Y(v):.1f}"))
        s.append(f'<path d="{" ".join(path)}" fill="none" stroke="{col}" stroke-width="2"/>')
    s.append("</svg>")
    return "".join(s)


# ------------------------------------------------------------------ page
def _checks_html(checks) -> str:
    out = []
    for c in checks:
        ev = f'<div class="ev">{esc(json.dumps(c.evidence, default=str))}</div>' if c.evidence else ""
        rev = f'<div class="ev"><b>Proposed revision:</b> {esc(c.revision.description)}</div>' if c.revision else ""
        out.append(f'<div class="chk"><div><span class="pill {c.status}">{c.status.upper()}</span></div>'
                   f'<div><div class="t">{esc(c.title)}</div>{esc(c.rationale)}{ev}{rev}</div></div>')
    return "".join(out)


def build_report_html(study) -> str:
    p, m, co, an = study.protocol, study.mapping, study.cohort, study.analysis
    cnt = m.counts()
    manifest = study.manifest()
    arms = an["arms"]
    forest = [{"label": "All patients (raw)", "sub": f"A {arms['A']['events']}/{arms['A']['n']} · B {arms['B']['events']}/{arms['B']['n']}",
               "raw": True, **{k: an["crude"][k] for k in ("rr", "lo", "hi")}}]
    for s in (an.get("subgroup") or {}).get("strata", []):
        forest.append({"label": s["name"], "sub": f"A {s['A']['events']}/{s['A']['n']} · B {s['B']['events']}/{s['B']['n']}",
                       "rr": s["rr"], "lo": s["lo"], "hi": s["hi"]})
    if an["adjusted"].get("status") == "estimated":
        forest.append({"label": "Adjusted for measured factors", "sub": f"{an['adjusted']['n_covariates']} baseline factors", **{k: an["adjusted"][k] for k in ("rr", "lo", "hi")}})
    if an["ipw"].get("status") == "estimated":
        forest.append({"label": "Propensity-score weighted", "sub": "exploratory", **{k: an["ipw"][k] for k in ("rr", "lo", "hi")}})
    sq = an.get("sequential")
    if sq and sq["as_assigned"]["adjusted"].get("status") == "estimated":
        forest.append({"label": "As assigned (comparators not censored)", "sub": "sensitivity",
                       **{k: sq["as_assigned"]["adjusted"][k] for k in ("rr", "lo", "hi")}})

    el = p.eligibility
    spec = [("Population", f"Age {el.min_age}+" + (f" with {esc(el.condition.label)} on or before start" if el.condition else "")),
            ("Strategies", (f"{esc(p.strategy('A').label)} versus no treatment: up to {p.sequential.controls_per_treated} eligible "
                            f"comparators per initiator who have not started the drug on the same date" if p.is_sequential else
                            f"{esc(p.strategy('A').label)} versus {esc(p.strategy('B').label)} (new users, {el.new_user_washout_days}-day washout)")),
            ("Time zero", ("The date each patient starts the drug; each comparator shares it" if p.is_sequential else
                           "First recorded drug initiation: eligibility, assignment and follow-up start together")
             if p.time_zero.rule == "first_initiation" else
             f"Diagnosis date; strategy assigned from initiation within {p.time_zero.assignment_window_days} days (unsafe, see checks)"),
            ("Outcome", esc(p.outcome.label) + " (first occurrence after time zero)"),
            ("Follow-up", f"Until outcome, end of observation, death, or day {p.followup_days}"),
            ("Prior history", f"{el.min_prior_observation_days} days of observation before time zero" +
             (f"; no outcome in prior {el.exclude_prior_outcome_days} days" if el.exclude_prior_outcome_days else "")),
            ("Confounders", ", ".join(esc(c.label) for c in p.confounders)),
            ("Analysis", "Descriptive 12-month risk and risk ratio; stratified by " +
             (esc(next((c.label for c in p.confounders if c.id == p.analysis.subgroup_confounder_id), "n/a")) if p.analysis.subgroup_confounder_id else "n/a") +
             ". Adjusted and weighted estimates are exploratory. No causal claim.")]
    map_rows = "".join(f'<tr><td><span class="pill {i.status}">{i.status.upper()}</span></td><td>{esc(i.label)}</td>'
                       f'<td class="num">{i.n_patients:,}</td><td class="soft">{esc(i.message)}</td></tr>' for i in m.items)
    att_rows = "".join(f'<tr><td>{esc(r["step"])}</td><td>{esc(r["label"])}{" <b>(uses future information)</b>" if r["uses_future_info"] else ""}</td>'
                       f'<td class="num">{r["n_total"]:,}</td><td class="num">{("+" + format(r.get("added_total", 0), ",")) if r.get("added_total") else format(r["excluded_total"], ",")}</td>'
                       f'<td class="soft">{esc(r["reason_code"])}</td></tr>' for r in co.attrition.to_dict("records"))
    trace_rows = "".join(f'<tr><td class="num">{e.seq}</td><td>{esc(e.agent)}</td><td>{esc(e.action)}</td><td>{esc(e.status)}</td>'
                         f'<td class="soft">{esc(json.dumps(e.detail)[:160])}</td></tr>' for e in study.trace.events)
    limits = list(p.assumptions) + [config.CAUSAL_STATEMENT,
                                    "Adherence, dose and switching are not modelled.",
                                    "Only measured baseline factors can be balanced or adjusted for."]
    if co.skipped:
        limits.append("Not measured, so not adjusted for: " + ", ".join(s["label"] for s in co.skipped) + ".")
    adj, ipw = an["adjusted"], an["ipw"]
    extra = ""
    if adj.get("status") == "estimated":
        extra += f"<tr><th>Adjusted risk ratio</th><td class='num'>{adj['rr']:.2f} ({adj['lo']:.2f}–{adj['hi']:.2f})</td><td class='soft'>{esc(adj['method'])}</td></tr>"
    elif adj.get("status") == "not_estimated":
        extra += f"<tr><th>Adjusted risk ratio</th><td>Not estimated</td><td class='soft'>{esc(adj['reason'])}</td></tr>"
    if ipw.get("status") == "estimated":
        extra += f"<tr><th>Weighted risk ratio</th><td class='num'>{ipw['rr']:.2f} ({ipw['lo']:.2f}–{ipw['hi']:.2f})</td><td class='soft'>{esc(ipw['method'])}</td></tr>"
    now = datetime.now(timezone.utc).strftime("%d %B %Y")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrialForge report: {esc(p.title)}</title><style>{CSS}</style></head><body><main class="page">
<header class="mast"><div class="eyebrow">TrialForge · target-trial emulation preparation</div><h1>{esc(p.title)}</h1>
<p class="sub">{esc(p.question)}</p>
<div class="meta">Generated {now} · Dataset: {esc(study.info.name)} · Protocol {esc(p.protocol_id)} (hash {esc(p.content_hash()[:10])}) ·
{'approved by ' + esc(p.approval.approved_by) if p.approval else 'NOT APPROVED'} · {esc(study.mode_label)}</div></header>
<div class="banner">{"<b>Synthetic / sample data.</b> " + esc(config.SYNTHETIC_BANNER.split('. ', 1)[1]) if study.info.synthetic else "<b>Observational analysis.</b> " + esc(config.CAUSAL_STATEMENT)}</div>
<section class="verdict"><b>Bottom line</b><p>{esc(study.headline)}</p></section>
<section class="cols"><article class="card"><h2><span class="n">01</span>Emulated trial</h2><table>{''.join(f'<tr><th>{a}</th><td>{b}</td></tr>' for a, b in spec)}</table></article>
<article class="card"><h2><span class="n">02</span>Can the data support it?</h2>
<div class="tiles"><div class="tile"><div class="v" style="color:var(--good)">{cnt['green']}</div><div class="l">green: found</div></div>
<div class="tile"><div class="v" style="color:var(--warn)">{cnt['amber']}</div><div class="l">amber: thin or partial</div></div>
<div class="tile"><div class="v" style="color:var(--bad)">{cnt['red']}</div><div class="l">red: not in data</div></div>
<div class="tile"><div class="v">{esc(m.verdict.split()[0] if m.verdict != 'READY WITH GAPS' else 'GAPS')}</div><div class="l">feasibility verdict</div></div></div>
<table>{map_rows}</table></article></section>
<section class="card"><h2><span class="n">03</span>Study population</h2>
<div class="legend"><span><i class="sw" style="background:var(--a)"></i>{esc(p.strategy('A').label)}</span><span><i class="sw" style="background:var(--b)"></i>{esc(p.strategy('B').label)}</span></div>
<div class="cols"><div style="max-width:560px">{svg_attrition(co.attrition)}</div><table><tr><th>Step</th><th>Rule</th><th>Left</th><th>Excluded</th><th>Reason code</th></tr>{att_rows}</table></div></section>
<section class="card"><h2><span class="n">04</span>Were the groups alike before starting?</h2>
<p class="lead soft">Standardised difference of each baseline factor; above 0.10 means imbalanced. Hollow = raw groups, filled = after propensity-score weighting.</p><div style="max-width:720px">{svg_love(an['baseline'])}</div></section>
<section class="card"><h2><span class="n">05</span>Design checks</h2>{_checks_html(study.design_checks)}</section>
<section class="card"><h2><span class="n">06</span>Results</h2>
<p class="lead">{esc(study.headline)}</p><div style="max-width:780px">{svg_forest(forest)}</div>
<table><tr><th>Strategy</th><th>Patients</th><th>Events</th><th>Observed risk</th><th>Kaplan–Meier risk</th></tr>
<tr><td>{esc(p.strategy('A').label)}</td><td class="num">{arms['A']['n']:,}</td><td class="num">{arms['A']['events']:,}</td><td class="num">{pct(arms['A']['risk'])}</td><td class="num">{pct(arms['A']['km_risk'])}</td></tr>
<tr><td>{esc(p.strategy('B').label)}</td><td class="num">{arms['B']['n']:,}</td><td class="num">{arms['B']['events']:,}</td><td class="num">{pct(arms['B']['risk'])}</td><td class="num">{pct(arms['B']['km_risk'])}</td></tr></table>
<table>{extra}</table>
<h2 style="margin-top:16px;font-size:15px">Cumulative incidence</h2><div style="max-width:720px">{svg_km(an['km'], p.followup_days)}</div>
{_checks_html(study.result_checks)}</section>
<section class="card"><h2><span class="n">07</span>Limitations and assumptions</h2><ul>{''.join(f'<li>{esc(x)}</li>' for x in limits)}</ul></section>
<section class="card"><h2><span class="n">08</span>Methods log</h2><table><tr><th>#</th><th>Agent</th><th>Action</th><th>Status</th><th>Detail</th></tr>{trace_rows}</table></section>
<footer class="foot"><div>Reproducible: data fingerprint {esc(manifest['dataset']['fingerprint_sha256'][:16])}…, protocol hash {esc(manifest['protocol']['content_hash_sha256'][:16])}…, results hash {esc(manifest['results_hash_sha256'][:16])}…, seed {manifest['seed']}, TrialForge {esc(manifest['trialforge_version'])}. See manifest.json.</div>
<div style="margin-top:6px">{esc(config.POSITIONING)}</div></footer></main></body></html>"""
