"""Plotly figures for the app."""
from __future__ import annotations

import math

import plotly.graph_objects as go

from .. import config
from .style import ORANGE, TEAL

LAYOUT = dict(margin=dict(l=10, r=10, t=30, b=10), font=dict(size=13, family="DM Sans, system-ui, sans-serif", color="#1B2433"),
              legend=dict(orientation="h", y=1.12, x=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")


def attrition_fig(att, a_label: str, b_label: str) -> go.Figure:
    rows = [r for r in att.to_dict("records") if r["step"] != "S0"]
    labels = [f'{r["step"]}  {r["label"][:60]}' for r in rows]
    fig = go.Figure()
    fig.add_bar(y=labels, x=[r["n_A"] for r in rows], name=a_label, orientation="h", marker_color=TEAL,
                text=[f'{r["n_A"]:,}' for r in rows], textposition="outside")
    fig.add_bar(y=labels, x=[r["n_B"] for r in rows], name=b_label, orientation="h", marker_color=ORANGE,
                text=[f'{r["n_B"]:,}' for r in rows], textposition="outside")
    fig.update_layout(barmode="group", height=120 + 62 * len(rows), yaxis=dict(autorange="reversed"),
                      xaxis=dict(title="patients remaining", range=[0, max(r["n_A"] for r in rows) * 1.18]), **LAYOUT)
    return fig


def balance_fig(base) -> go.Figure:
    rows = sorted([r for r in base if not r["constant"]], key=lambda r: r["smd"] or 0)
    labels = [r["label"] for r in rows]
    fig = go.Figure()
    fig.add_vline(x=config.SMD_THRESHOLD, line_dash="dash", line_color="#D0342C",
                  annotation_text="0.10", annotation_position="top")
    fig.add_scatter(x=[r["smd"] for r in rows], y=labels, mode="markers", name="raw groups",
                    marker=dict(symbol="circle-open", size=11, color=ORANGE, line=dict(width=2)))
    if any(r.get("smd_weighted") is not None for r in rows):
        fig.add_scatter(x=[r.get("smd_weighted") for r in rows], y=labels, mode="markers", name="after weighting",
                        marker=dict(size=9, color=TEAL))
    fig.update_layout(height=140 + 26 * len(rows), xaxis=dict(title="standardised difference (absolute)", rangemode="tozero"), **LAYOUT)
    return fig


def forest_fig(rows: list[dict]) -> go.Figure:
    rows = [r for r in rows if r.get("rr")]
    fig = go.Figure()
    fig.add_vline(x=1, line_color="#888")
    labels = [r["label"] for r in rows]
    fig.add_scatter(
        x=[r["rr"] for r in rows], y=labels, mode="markers+text",
        marker=dict(symbol=["diamond" if r.get("raw") else "square" for r in rows], size=13,
                    color=["#D0342C" if r["rr"] > 1 else "#1E8A5F" for r in rows]),
        error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["rr"] for r in rows],
                     arrayminus=[r["rr"] - r["lo"] for r in rows], thickness=2,
                     color="rgba(120,120,120,.9)"),
        text=[f'{r["rr"]:.2f} ({r["lo"]:.2f}-{r["hi"]:.2f})' for r in rows], textposition="top center",
        hovertext=[r.get("sub", "") for r in rows], showlegend=False)
    lo = min(0.4, min(r["lo"] for r in rows) * 0.85) if rows else 0.4
    hi = max(2.5, max(r["hi"] for r in rows) * 1.2) if rows else 2.5
    fig.update_layout(height=130 + 62 * len(rows), yaxis=dict(autorange="reversed"),
                      xaxis=dict(type="log", range=[math.log10(lo), math.log10(hi)], title="risk ratio, Drug A vs Drug B (log scale, 95% range)  ←  fewer events with A | more events with A  →",
                                 tickvals=[v for v in (0.25, 0.5, 1, 2, 4) if lo <= v <= hi]), **LAYOUT)
    return fig


def km_fig(km: dict, horizon: int, a_label: str, b_label: str) -> go.Figure:
    fig = go.Figure()
    for g, col, name in (("A", TEAL, a_label), ("B", ORANGE, b_label)):
        k = km.get(g)
        if not k:
            continue
        fig.add_scatter(x=k["t"], y=k["hi"], mode="lines", line=dict(width=0, shape="hv"), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=k["t"], y=k["lo"], mode="lines", line=dict(width=0, shape="hv"), fill="tonexty",
                        fillcolor=col.replace("#", "rgba(").replace(col, col) if False else ("rgba(13,122,116,.15)" if g == "A" else "rgba(194,90,28,.15)"),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=k["t"], y=k["ci"], mode="lines", name=name, line=dict(color=col, width=2.5, shape="hv"))
    fig.update_layout(height=380, xaxis=dict(title="days since time zero", range=[0, horizon]),
                      yaxis=dict(title="cumulative incidence", tickformat=".0%", rangemode="tozero"), **LAYOUT)
    return fig
