"""Visual theme reproducing the 'Sales Forecast Studio' reference design.

Dark navy/violet canvas, pink -> orange accents, rounded glass-like cards,
gradient KPI tiles, pill-style sidebar navigation.
"""
from __future__ import annotations

import html

import streamlit as st

PINK, ORANGE, PURPLE, GREEN, BLUE, RED = "#f2679f", "#f59b45", "#9a7cf4", "#34d399", "#5aa9ff", "#ff6b6b"
BG, SIDEBAR_BG, CARD, BORDER = "#0d0b1f", "#0a0818", "#171430", "#2b2650"
TEXT, MUTED = "#f3f1ff", "#a9a5c9"
COLORWAY = [PINK, ORANGE, PURPLE, GREEN, BLUE, "#f7d154", "#ff8fb8", "#7fe0ff"]

_ICONS = {
    "cart": '<circle cx="9" cy="20" r="1.6"/><circle cx="18" cy="20" r="1.6"/><path d="M2 3h3l2.6 12.2a1.6 1.6 0 0 0 1.6 1.3h8.5a1.6 1.6 0 0 0 1.6-1.2L21 7H6"/>',
    "calendar": '<rect x="3" y="4" width="18" height="17" rx="2.5"/><path d="M8 2v4M16 2v4M3 10h18"/><path d="M8 14h2M12 14h2M16 14h.01M8 17.5h2M12 17.5h2"/>',
    "trend": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "star": '<path d="M12 2.5l2.9 6 6.6.9-4.8 4.6 1.2 6.5L12 17.4 6.1 20.5l1.2-6.5L2.5 9.4l6.6-.9z"/>',
    "bulb": '<path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.6 10.8c.7.6 1.1 1.4 1.1 2.2h5c0-.8.4-1.6 1.1-2.2A6 6 0 0 0 12 3z"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "scale": '<path d="M12 3v18M5 21h14M5 7h14"/><path d="M5 7l-3 7a3.5 3.5 0 0 0 6 0zM19 7l-3 7a3.5 3.5 0 0 0 6 0z"/>',
    "box": '<path d="M21 8l-9-5-9 5 9 5z"/><path d="M3 8v8l9 5 9-5V8M12 13v8"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
    "chart": '<rect x="4" y="12" width="4" height="8" rx="1"/><rect x="10" y="7" width="4" height="13" rx="1"/><rect x="16" y="3" width="4" height="17" rx="1"/>',
    "alert": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18h.01"/>',
    "check": '<path d="M5 13l4 4L19 7"/>',
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 4.5a3.5 3.5 0 0 1 0 7M18 14.5a6.5 6.5 0 0 1 3.5 5.5"/>',
}


def icon(name: str, size: int = 22, color: str = "#fff") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')


LOGO_SVG = """
<svg width="92" height="84" viewBox="0 0 92 84" xmlns="http://www.w3.org/2000/svg">
 <defs><linearGradient id="lg1" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#9a7cf4"/><stop offset="1" stop-color="#f2679f"/></linearGradient>
 <linearGradient id="lg2" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#7a5af0"/><stop offset="1" stop-color="#f2679f"/></linearGradient></defs>
 <rect x="14" y="52" width="13" height="26" rx="3" fill="url(#lg2)"/>
 <rect x="33" y="42" width="13" height="36" rx="3" fill="url(#lg2)"/>
 <rect x="52" y="30" width="13" height="48" rx="3" fill="url(#lg2)"/>
 <path d="M8 44 L34 24 L48 33 L80 8" stroke="#f2679f" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
 <path d="M66 6 L82 6 L82 22" stroke="#f2679f" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

TAGLINE_ART = """
<svg width="150" height="120" viewBox="0 0 150 120" xmlns="http://www.w3.org/2000/svg">
 <defs><linearGradient id="ta" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#6a4be0"/><stop offset="1" stop-color="#f2679f"/></linearGradient></defs>
 <rect x="24" y="78" width="16" height="30" rx="3" fill="url(#ta)" opacity=".9"/>
 <rect x="50" y="64" width="16" height="44" rx="3" fill="url(#ta)" opacity=".9"/>
 <rect x="76" y="48" width="16" height="60" rx="3" fill="url(#ta)" opacity=".9"/>
 <rect x="102" y="30" width="16" height="78" rx="3" fill="url(#ta)" opacity=".9"/>
 <path d="M10 82 L50 50 L76 62 L128 14" stroke="#f2679f" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
 <path d="M108 12 L130 12 L130 34" stroke="#f2679f" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


def inject_css():
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
:root {{ --pink:{PINK}; --orange:{ORANGE}; --purple:{PURPLE}; --green:{GREEN}; --card:{CARD}; --border:{BORDER}; --muted:{MUTED}; }}
html, body, [class*="css"], .stApp, button, input, textarea, select {{ font-family:'Poppins','Segoe UI',system-ui,sans-serif !important; }}
.stApp {{ background: radial-gradient(1200px 600px at 78% -8%, rgba(242,103,159,.18), transparent 60%),
                    radial-gradient(900px 500px at 5% 105%, rgba(154,124,244,.14), transparent 60%), {BG}; color:{TEXT}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1560px; }}
h1,h2,h3,h4 {{ color:{TEXT}; letter-spacing:-.01em; }}
#MainMenu, footer {{ visibility:hidden; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ background:{SIDEBAR_BG}; border-right:1px solid {BORDER}; }}
section[data-testid="stSidebar"] > div:first-child {{ padding-top: .5rem; }}
.brand {{ text-align:center; padding: 6px 4px 4px 4px; }}
.brand h2 {{ font-size: 1.55rem; line-height:1.15; font-weight:700; margin: 6px 0 4px 0; }}
.brand p {{ color:{TEXT}; opacity:.85; font-size:.78rem; margin:0; }}
.brand hr {{ width:56px; border:0; height:2px; background:{PINK}; margin:14px auto 10px auto; border-radius:2px; }}
.tagline {{ text-align:center; font-style:italic; font-size:.95rem; color:#e8e4ff; margin-top:4px; }}
.tagline hr {{ width:48px; border:0; height:2px; background:{PINK}; margin:10px auto 0 auto; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 6px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
    background: transparent; border-radius: 12px; padding: 10px 14px; width: 100%; margin:0; cursor:pointer;
    border: 1px solid transparent; transition: background .15s; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{ background: rgba(255,255,255,.05); }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{ font-size:.95rem; font-weight:500; color:#e6e2ff; margin:0; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
    background: linear-gradient(135deg,#f58db0,#ee5c91); box-shadow: 0 6px 18px rgba(238,92,145,.35); }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{ color:#1a1230; font-weight:600; }}
/* newer Streamlit radio markup */
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{ border-radius:12px; padding:9px 14px; width:100%; cursor:pointer; border:1px solid transparent; transition:background .15s; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: rgba(255,255,255,.05); }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{ font-size:.95rem; font-weight:500; color:#e6e2ff; margin:0; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{ background: linear-gradient(135deg,#f58db0,#ee5c91); box-shadow:0 6px 18px rgba(238,92,145,.35); }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{ color:#1a1230; font-weight:600; }}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{ gap:6px; }}

/* ---------- header ---------- */
.page-title {{ font-size: 2.6rem; font-weight:700; line-height:1.1; margin:0; letter-spacing:-.02em; }}
.page-title span {{ color:{PINK}; }}
.page-sub {{ color:#d9d5f7; font-size:1.12rem; margin-top:6px; letter-spacing:.02em; }}
.page-sub i {{ color:{MUTED}; padding:0 10px; font-style:normal; }}

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{ }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: linear-gradient(160deg, rgba(34,29,70,.78), rgba(20,17,42,.92));
    border: 1px solid {BORDER}; border-radius: 20px; box-shadow: 0 10px 30px rgba(0,0,0,.28); }}
.panel-title {{ display:flex; align-items:center; gap:10px; font-size:1.18rem; font-weight:600; margin: 0 0 4px 0; }}
.panel-title .ico {{ width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
    background: linear-gradient(135deg, rgba(242,103,159,.9), rgba(245,155,69,.9)); }}
.kpi {{ position:relative; overflow:hidden; border-radius:20px; padding:20px 22px; border:1px solid rgba(255,255,255,.10);
    height:150px; box-shadow: 0 10px 30px rgba(0,0,0,.30); display:flex; gap:16px; align-items:flex-start; }}
.kpi .circle {{ flex:0 0 58px; height:58px; border-radius:50%; display:flex; align-items:center; justify-content:center; }}
.kpi .lbl {{ font-size:1.0rem; color:#efeaff; font-weight:500; }}
.kpi .val {{ font-size:2.15rem; font-weight:700; line-height:1.15; margin:2px 0 4px 0; letter-spacing:-.02em; }}
.kpi .sub {{ font-size:.9rem; color:#cfcaee; }}
.kpi .sub.up {{ color:{GREEN}; }} .kpi .sub.down {{ color:{RED}; }}
.kpi.k1 {{ background: radial-gradient(240px 140px at 90% 110%, rgba(242,103,159,.55), transparent 70%), linear-gradient(135deg,#3a2150,#241a45); }}
.kpi.k2 {{ background: radial-gradient(240px 140px at 90% 110%, rgba(245,155,69,.5), transparent 70%), linear-gradient(135deg,#3f2a35,#2b1f3d); }}
.kpi.k3 {{ background: radial-gradient(240px 140px at 90% 110%, rgba(154,124,244,.5), transparent 70%), linear-gradient(135deg,#2a2860,#1d1b45); }}
.kpi.k4 {{ background: radial-gradient(240px 140px at 90% 110%, rgba(242,103,159,.5), transparent 70%), linear-gradient(135deg,#4a2149,#2c1a47); }}
.kpi.k1 .circle {{ background: linear-gradient(135deg,#9a5cf0,#f2679f); }}
.kpi.k2 .circle {{ background: linear-gradient(135deg,#f5a04a,#f27a3d); }}
.kpi.k3 .circle {{ background: linear-gradient(135deg,#6e6af0,#8c7cf4); }}
.kpi.k4 .circle {{ background: linear-gradient(135deg,#ff8a3d,#f2679f); }}
.kpi .val.small {{ font-size:1.35rem; line-height:1.25; }}
.insight {{ display:flex; gap:14px; align-items:center; padding:12px 0; border-bottom:1px solid rgba(255,255,255,.07); }}
.insight:last-child {{ border-bottom:0; }}
.insight .dot {{ flex:0 0 50px; height:50px; border-radius:50%; display:flex; align-items:center; justify-content:center; }}
.insight .txt {{ font-size:1.0rem; line-height:1.35; color:#f0edff; }}
.insight .txt b {{ color:{PINK}; font-weight:600; }}
.export-card {{ border-radius:20px; padding:20px; min-height:100%; background: linear-gradient(135deg,#d85a8f,#9b4a9c); color:#fff; }}
.chip {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:600; margin-right:6px; }}
.chip.ok {{ background:rgba(52,211,153,.18); color:{GREEN}; }} .chip.warn {{ background:rgba(245,155,69,.2); color:{ORANGE}; }}
.chip.bad {{ background:rgba(255,107,107,.18); color:{RED}; }} .chip.info {{ background:rgba(154,124,244,.2); color:#c9b9ff; }}
.note {{ background: rgba(154,124,244,.10); border:1px solid rgba(154,124,244,.35); border-radius:14px; padding:12px 16px; color:#e5e0ff; font-size:.92rem; }}
.note.warn {{ background: rgba(245,155,69,.10); border-color: rgba(245,155,69,.4); }}
.note.bad {{ background: rgba(255,107,107,.10); border-color: rgba(255,107,107,.4); }}
.note.ok {{ background: rgba(52,211,153,.08); border-color: rgba(52,211,153,.35); }}
.muted {{ color:{MUTED}; font-size:.88rem; }}

/* ---------- widgets ---------- */
.stButton > button, .stDownloadButton > button {{ border-radius:12px; border:1px solid {BORDER}; background:#1d1941; color:{TEXT}; font-weight:500; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color:{PINK}; color:#fff; }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{ background: linear-gradient(135deg,#f58db0,#ee5c91); border:0; color:#1a1230; font-weight:600; }}
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stDateInput input {{ background:#1a1740 !important; border-color:{BORDER} !important; border-radius:12px !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; border-bottom:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ border-radius:10px 10px 0 0; padding:8px 16px; color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{PINK} !important; }}
div[data-testid="stDataFrame"] {{ border-radius:14px; overflow:hidden; border:1px solid {BORDER}; }}
details {{ border-radius:14px !important; border-color:{BORDER} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background:#15123a; border:1.5px dashed #5b4fa8; border-radius:16px; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- html components
def page_header(plain: str, accent: str, subtitle_parts: list[str]):
    sub = '<i>•</i>'.join(html.escape(p) for p in subtitle_parts)
    st.markdown(f'<div class="page-title">{html.escape(plain)} <span>{html.escape(accent)}</span></div>'
                f'<div class="page-sub">{sub}</div>', unsafe_allow_html=True)


def kpi_card(variant: str, ico: str, label: str, value: str, sub: str = "", sub_kind: str = "", small: bool = False) -> str:
    cls = f"sub {sub_kind}".strip()
    arrow = {"up": "↑ ", "down": "↓ "}.get(sub_kind, "")
    return (f'<div class="kpi {variant}"><div class="circle">{icon(ico, 28)}</div><div>'
            f'<div class="lbl">{html.escape(label)}</div>'
            f'<div class="val{" small" if small else ""}">{html.escape(value)}</div>'
            f'<div class="{cls}">{arrow}{html.escape(sub)}</div></div></div>')


def panel_title(ico: str, text: str, right_html: str = ""):
    st.markdown(f'<div class="panel-title"><span class="ico">{icon(ico, 20)}</span>{html.escape(text)}'
                f'<span style="margin-left:auto;font-size:.85rem;font-weight:400">{right_html}</span></div>',
                unsafe_allow_html=True)


def insight_html(ico: str, color: str, text_html: str) -> str:
    return (f'<div class="insight"><div class="dot" style="background:{color}">{icon(ico, 24)}</div>'
            f'<div class="txt">{text_html}</div></div>')


def note(text: str, kind: str = ""):
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def chip(text: str, kind: str = "info") -> str:
    return f'<span class="chip {kind}">{html.escape(text)}</span>'


def sidebar_brand():
    st.markdown(f'<div class="brand">{LOGO_SVG}<h2>Sales Forecast<br>Studio</h2>'
                f'<p>ML-Powered Sales Intelligence</p><hr></div>', unsafe_allow_html=True)


def sidebar_tagline():
    st.markdown(f'<div style="display:flex;justify-content:center;margin-top:18px;opacity:.95">{TAGLINE_ART}</div>'
                f'<div class="tagline">Smarter Forecasts.<br>Stronger Business.<hr></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- version-tolerant wrappers
def show_plot(fig, key=None):
    cfg = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config=cfg)


def show_df(df, key=None, height=None, hide_index=True):
    kw = {"hide_index": hide_index}
    if height:
        kw["height"] = height
    if key:
        kw["key"] = key
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def style_fig(fig, height: int = 360, legend: bool = True, margin=None):
    """Apply the dark theme to any Plotly figure."""
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, Segoe UI, sans-serif", color="#d6d2f5", size=12),
        colorway=COLORWAY, margin=margin or dict(l=10, r=10, t=30, b=10), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1d1941", bordercolor=PINK, font_color="#fff"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.1)", linecolor="rgba(255,255,255,.15)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.1)", linecolor="rgba(255,255,255,.15)")
    return fig
