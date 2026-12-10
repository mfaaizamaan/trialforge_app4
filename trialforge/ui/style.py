"""Shared look: palette, typography, banners, steppers, pills and tiles. All dynamic text is HTML-escaped.

Palette ("Coral & Ink"): warm cloud-white paper, deep ink navy, living-coral accent, peach highlight, a classic-blue
series colour for the first strategy and coral for the second. Status colours stay semantic and distinct from the accent.
"""
from __future__ import annotations

import html

import streamlit as st

from .. import config

INK, INK2 = "#0E1F3D", "#17315E"
CORAL, CORAL_D, PEACH = "#FF6F61", "#E5533F", "#FFBE98"
CLOUD, PAPER, LINE = "#F5F1EA", "#FFFEFB", "#E4DDD1"
BLUE = "#2F5BB7"
TEAL, ORANGE = BLUE, CORAL            # series colours: strategy A, strategy B (kept under the old names for charts)
GOOD, WARN, BAD = "#1E8A5F", "#D98E04", "#D0342C"
COLORS = {"pass": GOOD, "green": GOOD, "warn": WARN, "amber": WARN, "fail": BAD, "red": BAD}
ICON = {"pass": "🟢", "green": "🟢", "warn": "🟡", "amber": "🟡", "fail": "🔴", "red": "🔴"}

FONTS = "https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap"

CSS = f"""
<style>
@import url('{FONTS}');
:root {{ --ink:{INK}; --ink2:{INK2}; --coral:{CORAL}; --coral-d:{CORAL_D}; --peach:{PEACH}; --cloud:{CLOUD}; --paper:{PAPER}; --line:{LINE}; --blue:{BLUE}; }}
html, body, [class*="css"], .stApp {{ font-family:'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 85% -10%, rgba(255,190,152,.35), transparent 60%), var(--cloud); }}
h1, h2, h3, .tf-display {{ font-family:'Fraunces', Georgia, 'Times New Roman', serif !important; letter-spacing:-.01em; color:var(--ink); }}
h1 {{ font-weight:700; }}
h2 {{ font-weight:700; font-size:2.05rem !important; line-height:1.1; margin-top:.1rem; }}
h3 {{ font-weight:600; font-size:1.25rem !important; }}
.block-container, [data-testid="stMainBlockContainer"] {{ padding-top: 3.2rem !important; max-width: 1180px; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, var(--ink) 0%, #0A1730 100%); border-right:0; }}
[data-testid="stSidebar"] * {{ color:#EDE7DC; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] small {{ color:#9DB0D3 !important; }}
[data-testid="stSidebar"] hr {{ border-color:rgba(255,255,255,.12); }}
[data-testid="stSidebar"] div[data-baseweb="select"] > div {{ background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18); border-radius:10px; }}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{ gap:2px; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {{ padding:7px 10px; border-radius:10px; transition:background .15s; margin:0; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {{ background:rgba(255,255,255,.07); }}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{ background:rgba(255,111,97,.18); box-shadow: inset 3px 0 0 var(--coral); }}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{ display:none; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {{ font-weight:500; font-size:.95rem; }}
[data-testid="stSidebar"] .stButton > button {{ background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.2); color:#fff; }}
[data-testid="stSidebar"] .stButton > button:hover {{ border-color:var(--coral); color:#fff; }}
[data-testid="stSidebar"] [data-testid="stExpander"] {{ background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.16); }}
.tf-brand {{ display:flex; align-items:center; gap:10px; padding:6px 0 2px; }}
.tf-brand .name {{ font-family:'Fraunces', Georgia, serif; font-size:1.55rem; font-weight:700; letter-spacing:-.02em; color:#fff; line-height:1; }}
.tf-brand .tag {{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--peach); }}
.tf-swatches {{ display:flex; gap:5px; margin:10px 0 4px; }}
.tf-swatches i {{ width:100%; height:6px; border-radius:3px; display:block; }}

/* ---------- controls ---------- */
.stButton > button, .stDownloadButton > button {{ border-radius:12px; font-weight:600; border:1.5px solid var(--ink); background:var(--paper); color:var(--ink);
  padding:.45rem 1.1rem; transition:transform .12s, box-shadow .12s, background .12s; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color:var(--coral-d); color:var(--coral-d); transform:translateY(-1px); box-shadow:0 6px 16px rgba(14,31,61,.12); }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{ background:var(--coral); border-color:var(--coral); color:#fff; box-shadow:0 6px 18px rgba(255,111,97,.35); }}
.stButton > button[kind="primary"]:hover {{ background:var(--coral-d); border-color:var(--coral-d); color:#fff; }}
.stButton > button:disabled {{ opacity:.45; box-shadow:none; transform:none; }}
.stTextInput input, .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] > div {{ border-radius:10px !important; background:var(--paper); }}
.stTextInput input:focus, .stTextArea textarea:focus {{ border-color:var(--coral) !important; box-shadow:0 0 0 3px rgba(255,111,97,.22) !important; }}
[data-testid="stExpander"] {{ background:var(--paper); border:1px solid var(--line); border-radius:14px; box-shadow:0 1px 0 rgba(14,31,61,.03); }}
[data-testid="stExpander"] summary {{ font-weight:600; }}
[data-testid="stFileUploaderDropzone"] {{ border:1.5px dashed #C9BFAE; border-radius:14px; background:var(--paper); }}
[data-testid="stTabs"] [role="tab"] {{ font-weight:600; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
[data-testid="stAlert"] {{ border-radius:12px; }}

/* ---------- components ---------- */
.tf-banner {{ background:linear-gradient(90deg, rgba(255,190,152,.55), rgba(255,190,152,.18)); border:1px solid rgba(229,83,63,.25); border-left:5px solid var(--coral);
  border-radius:12px; padding:9px 16px; font-size:13px; margin-bottom:14px; color:#5a2a20; }}
.tf-eyebrow {{ font-size:11.5px; letter-spacing:.16em; text-transform:uppercase; color:var(--coral-d); font-weight:700; margin-bottom:2px; }}
.tf-steps {{ display:flex; gap:6px; margin:4px 0 16px; }}
.tf-step {{ flex:1; }}
.tf-step .bar {{ height:5px; border-radius:3px; background:#DDD5C7; }}
.tf-step.done .bar {{ background:var(--ink); }}
.tf-step.cur .bar {{ background:var(--coral); box-shadow:0 0 0 3px rgba(255,111,97,.22); }}
.tf-step .lbl {{ font-size:10.5px; letter-spacing:.04em; margin-top:5px; color:#8A8274; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.tf-step.cur .lbl {{ color:var(--coral-d); font-weight:700; }}
.tf-step.done .lbl {{ color:var(--ink); }}
.tf-pill {{ display:inline-block; min-width:58px; text-align:center; font-size:10.5px; font-weight:700; letter-spacing:.07em; border-radius:999px; padding:3px 9px; color:#fff; }}
.tf-tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:8px 0 14px; }}
.tf-tile {{ background:var(--paper); border:1px solid var(--line); border-top:4px solid var(--tile, var(--ink)); border-radius:14px; padding:12px 14px 10px;
  box-shadow:0 8px 22px rgba(14,31,61,.06); }}
.tf-tile .v {{ font-family:'Fraunces', Georgia, serif; font-size:30px; font-weight:700; line-height:1.1; letter-spacing:-.02em; }}
.tf-tile .l {{ font-size:12px; color:#6B6558; margin-top:3px; }}
.tf-check {{ display:grid; grid-template-columns:74px 1fr; gap:12px; padding:11px 14px; background:var(--paper); border:1px solid var(--line);
  border-left:4px solid var(--c, var(--line)); border-radius:12px; margin-bottom:8px; font-size:14px; }}
.tf-check .t {{ font-weight:700; color:var(--ink); }}
.tf-verdict {{ background:linear-gradient(135deg, var(--ink) 0%, var(--ink2) 100%); color:#F5F1EA; border-radius:18px; padding:18px 22px; margin:10px 0 16px;
  box-shadow:0 14px 34px rgba(14,31,61,.28); position:relative; overflow:hidden; }}
.tf-verdict::after {{ content:""; position:absolute; right:-40px; top:-40px; width:160px; height:160px; border-radius:50%; background:radial-gradient(circle, rgba(255,111,97,.55), transparent 70%); }}
.tf-verdict b {{ font-family:'Fraunces', Georgia, serif; font-size:1.15rem; color:var(--peach); letter-spacing:.01em; }}
.tf-verdict p {{ position:relative; z-index:1; line-height:1.55; }}
.tf-mode {{ border-radius:999px; padding:5px 12px; font-size:12px; border:1px solid rgba(255,255,255,.25); background:rgba(255,255,255,.06); display:inline-block; }}
.tf-chip {{ display:inline-block; border-radius:999px; padding:1px 10px; font-size:12px; border:1px solid var(--line); }}
</style>
"""

STEP_LABELS = [("data", "Data"), ("ask", "Question"), ("protocol", "Protocol"), ("mapping", "Mapping"),
               ("cohort", "Cohort"), ("challenge", "Checks"), ("results", "Results"), ("export", "Export")]


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def brand() -> None:
    st.markdown(f"""<div class="tf-brand">
<svg width="38" height="38" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="11" fill="{CORAL}"/>
<path d="M11 12h18v5h-6.5v13h-5V17H11z" fill="#fff"/><circle cx="29.5" cy="29.5" r="3.2" fill="{INK}"/></svg>
<div><div class="name">TrialForge</div><div class="tag">target trial emulation</div></div></div>
<div class="tf-swatches"><i style="background:{CORAL}"></i><i style="background:{PEACH}"></i><i style="background:{BLUE}"></i><i style="background:#EDE7DC"></i></div>""",
                unsafe_allow_html=True)


def stepper(current: str, done: dict) -> None:
    cells = ""
    for key, label in STEP_LABELS:
        cls = "cur" if key == current else ("done" if done.get(key) else "")
        cells += f'<div class="tf-step {cls}"><div class="bar"></div><div class="lbl">{esc(label)}</div></div>'
    st.markdown(f'<div class="tf-steps">{cells}</div>', unsafe_allow_html=True)


def banner(info=None) -> None:
    if info is not None and not info.synthetic:
        return
    st.markdown(f'<div class="tf-banner"><b>Synthetic / sample data.</b> {esc(config.SYNTHETIC_BANNER.split(". ", 1)[1])}</div>',
                unsafe_allow_html=True)


def pill(status: str, text: str | None = None) -> str:
    return f'<span class="tf-pill" style="background:{COLORS[status]}">{esc((text or status).upper())}</span>'


def tiles(items: list[tuple[str, str, str | None]]) -> None:
    """items: (value, label, status colour key or None)"""
    cells = "".join(
        f'<div class="tf-tile" style="--tile:{COLORS.get(c or "", INK)}"><div class="v" style="color:{COLORS.get(c or "", INK)}">{esc(v)}</div>'
        f'<div class="l">{esc(l)}</div></div>' for v, l, c in items)
    st.markdown(f'<div class="tf-tiles">{cells}</div>', unsafe_allow_html=True)


def checks(checks_list) -> None:
    for c in checks_list:
        st.markdown(f'<div class="tf-check" style="--c:{COLORS[c.status]}"><div>{pill(c.status)}</div><div><div class="t">{esc(c.title)}</div>'
                    f'{esc(c.rationale)}</div></div>', unsafe_allow_html=True)
        if c.evidence or c.revision:
            with st.expander("Evidence and proposed revision" if c.revision else "Evidence", expanded=False):
                if c.evidence:
                    st.json(c.evidence, expanded=False)
                if c.revision:
                    st.markdown(f"**Proposed revision:** {c.revision.description}")


def verdict(text: str, title: str = "Bottom line") -> None:
    st.markdown(f'<div class="tf-verdict"><b>{esc(title)}</b><p style="margin:6px 0 0">{esc(text)}</p></div>',
                unsafe_allow_html=True)


def pct(x, d: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{d}f}%"
