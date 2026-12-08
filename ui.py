"""Tampilan dashboard: sidebar gelap, konten terang berbasis kartu, alur pemrosesan sebagai stepper."""
import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK = "#14213d"       # biru tinta (sidebar, judul)
ACCENT = "#e07a1f"    # oranye tembaga (aksen)
TEAL = "#2a7f8f"
COLORWAY = ["#2a7f8f", "#e07a1f", "#3d5a80", "#c0392b", "#6a994e", "#8e6c8a",
            "#d4a017", "#5c677d", "#1b998b", "#b5651d", "#4361ee", "#7f5539"]

pio.templates["enose"] = go.layout.Template(layout=dict(
    paper_bgcolor="white", plot_bgcolor="white",
    font=dict(family="Source Sans 3, Segoe UI, Arial, sans-serif", color="#2b2d42", size=12),
    colorway=COLORWAY,
    xaxis=dict(showgrid=True, gridcolor="#eef0f3", zeroline=False, linecolor="#c9ced6", ticks="outside", tickcolor="#c9ced6"),
    yaxis=dict(showgrid=True, gridcolor="#eef0f3", zeroline=False, linecolor="#c9ced6", ticks="outside", tickcolor="#c9ced6"),
    title=dict(font=dict(size=14, color=INK), x=0.01, xanchor="left"),
    legend=dict(font=dict(size=11)),
    hoverlabel=dict(bgcolor="white", font=dict(color=INK)),
))
pio.templates.default = "plotly_white+enose"

STEPS = ["Sinyal", "Konvolusi", "Spektrum", "Filter", "Keputusan"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea {{ font-family: 'Source Sans 3', 'Segoe UI', Arial, sans-serif; }}
.stApp {{ background: #f3f4f7; }}
.block-container {{ padding-top: 1.4rem; max-width: 1440px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- Sidebar gelap ---------- */
section[data-testid="stSidebar"] {{ background: {INK}; }}
section[data-testid="stSidebar"] * {{ color: #d9dee8; }}
section[data-testid="stSidebar"] [data-baseweb="select"] *, section[data-testid="stSidebar"] input {{ color: #14213d !important; }}
section[data-testid="stSidebar"] [data-baseweb="tag"] {{ background: {TEAL} !important; }}
section[data-testid="stSidebar"] [data-baseweb="tag"] * {{ color: #fff !important; }}
section[data-testid="stSidebar"] small, section[data-testid="stSidebar"] .stCaption p {{ color: #9aa5b8 !important; }}
.side-brand {{ display:flex; gap:.7rem; align-items:center; padding:.2rem 0 1rem; border-bottom:1px solid rgba(255,255,255,.1); }}
.side-brand .mark {{ width:38px; height:38px; border-radius:8px; background:{ACCENT}; display:grid; place-items:center;
                    font:700 .95rem 'JetBrains Mono', monospace; color:#fff !important; }}
.side-brand .t1 {{ font-weight:700; font-size:1.02rem; color:#fff !important; line-height:1.15; }}
.side-brand .t2 {{ font-size:.75rem; color:#9aa5b8 !important; }}
.side-label {{ font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; color:#7d8aa3 !important;
               font-weight:700; margin:1.1rem 0 .35rem; }}

/* navigasi: radio jadi daftar menu */
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap:2px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  width:100%; padding:.45rem .7rem; border-radius:6px; border-left:3px solid transparent; margin:0; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.06); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background: rgba(224,122,31,.16); border-left-color:{ACCENT}; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color:#fff !important; font-weight:600; }}

/* ---------- Header halaman ---------- */
.page-head {{ background:#fff; border:1px solid #e3e6ec; border-radius:10px; padding:1.1rem 1.4rem 1rem; margin-bottom:1rem;
              border-top:4px solid {ACCENT}; }}
.page-head .kicker {{ font:600 .74rem 'JetBrains Mono', monospace; color:{ACCENT}; text-transform:uppercase; letter-spacing:.08em; }}
.page-head h1 {{ font-size:1.75rem; font-weight:700; color:{INK}; margin:.15rem 0 .25rem; padding:0; }}
.page-head p {{ color:#5c677d; margin:0; font-size:.98rem; }}
.tags {{ display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.75rem; }}
.tag {{ font:500 .76rem 'JetBrains Mono', monospace; border:1px solid #dfe3ea; border-radius:4px; overflow:hidden; display:inline-flex; }}
.tag b {{ background:#f1f3f7; color:#5c677d; padding:.18rem .45rem; font-weight:500; }}
.tag span {{ color:{INK}; padding:.18rem .5rem; }}

/* stepper alur pemrosesan */
.stepper {{ display:flex; margin-top:.95rem; border:1px solid #e3e6ec; border-radius:8px; overflow:hidden; }}
.step {{ flex:1; padding:.45rem .6rem; font-size:.82rem; color:#8a94a6; background:#fafbfc; position:relative;
         border-right:1px solid #e3e6ec; white-space:nowrap; }}
.step:last-child {{ border-right:none; }}
.step .n {{ font:600 .72rem 'JetBrains Mono', monospace; margin-right:.35rem; }}
.step.done {{ color:{TEAL}; background:#f0f7f8; }}
.step.active {{ color:#fff; background:{INK}; font-weight:600; }}
.step.active .n {{ color:{ACCENT}; }}

/* ---------- Kartu ---------- */
div[data-testid="stMetric"] {{ background:#fff; border:1px solid #e3e6ec; border-radius:10px; padding:.8rem 1rem;
                               border-left:4px solid {TEAL}; }}
div[data-testid="stMetricLabel"] p {{ color:#6b7488 !important; font-size:.78rem !important; text-transform:uppercase; letter-spacing:.04em; font-weight:600; }}
div[data-testid="stMetricValue"] {{ color:{INK}; font-weight:700; font-size:1.7rem; font-family:'JetBrains Mono', monospace; }}
div[data-testid="stPlotlyChart"] {{ background:#fff; border:1px solid #e3e6ec; border-radius:10px; padding:.4rem; }}
div[data-testid="stDataFrame"] {{ border:1px solid #e3e6ec; border-radius:10px; overflow:hidden; }}
div[data-testid="stExpander"] {{ background:#fff; border-radius:10px; }}
h3 {{ color:{INK}; font-weight:700; font-size:1.15rem; margin-top:.6rem; }}
h3::before {{ content:""; display:inline-block; width:10px; height:10px; background:{ACCENT}; margin-right:.5rem; border-radius:2px; }}

/* ---------- Kontrol input di area utama: kartu putih agar tidak menyatu dengan latar ---------- */
[data-testid="stMain"] div[data-testid="stSelectbox"],
[data-testid="stMain"] div[data-testid="stMultiSelect"],
[data-testid="stMain"] div[data-testid="stSlider"],
[data-testid="stMain"] div[data-testid="stSelectSlider"],
[data-testid="stMain"] div[data-testid="stNumberInput"],
[data-testid="stMain"] div[data-testid="stTextInput"] {{
  background:#fff; border:1px solid #d5dae3; border-radius:10px; padding:.55rem .8rem .7rem;
  box-shadow:0 1px 2px rgba(20,33,61,.05);
}}
[data-testid="stMain"] div[data-testid="stCheckbox"], [data-testid="stMain"] div[data-testid="stToggle"] {{
  background:#fff; border:1px solid #d5dae3; border-radius:8px; padding:.35rem .7rem;
}}
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {{ color:{INK}; font-weight:600; }}
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="base-input"] {{ background:#f7f8fb !important; border:1px solid #c3cad6 !important; }}
/* rel slider yang belum terisi dibuat lebih gelap */
[data-testid="stMain"] [data-baseweb="slider"] > div > div {{ background-color:#c3cad6; }}
[data-testid="stMain"] [data-testid="stSliderThumbValue"] {{ color:{ACCENT}; font-weight:700; }}
[data-testid="stMain"] [role="slider"] {{ background:{ACCENT} !important; box-shadow:0 0 0 3px rgba(224,122,31,.25); }}

.stButton > button, .stDownloadButton > button {{ border-radius:6px; font-weight:600; border:1px solid {INK}; color:{INK}; background:#fff; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background:{INK}; color:#fff; border-color:{INK}; }}
button[kind="primary"] {{ background:{ACCENT} !important; border-color:{ACCENT} !important; color:#fff !important; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
.stTabs [aria-selected="true"] {{ color:{ACCENT} !important; }}
.footer {{ color:#8a94a6; font-size:.78rem; margin-top:2rem; padding-top:.6rem; border-top:1px solid #e3e6ec;
           display:flex; justify-content:space-between; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand():
    st.sidebar.markdown('<div class="side-brand"><div><div class="t1">E-Nose Signal Lab</div>'
                        '<div class="t2">SPS Lanjut · Pengolahan Sinyal</div></div></div>', unsafe_allow_html=True)


def side_label(text):
    st.sidebar.markdown(f'<div class="side-label">{text}</div>', unsafe_allow_html=True)


def _stepper(active):
    cells = []
    for i, s in enumerate(STEPS):
        cls = "active" if i == active else ("done" if i < active else "")
        cells.append(f'<div class="step {cls}"><span class="n">0{i+1}</span>{s}</div>')
    return f'<div class="stepper">{"".join(cells)}</div>'


def hero(kicker, title, subtitle="", meta=()):
    tags = []
    for m in meta:
        k, _, v = m.partition(":") if ":" in m else ("", "", m)
        if "=" in m and not v:
            k, _, v = m.partition("=")
        tags.append(f'<span class="tag"><b>{html.escape(k.strip())}</b><span>{html.escape(v.strip())}</span></span>')
    step = int(kicker.split()[-1]) - 1 if kicker.startswith("Bab") else None
    st.markdown(
        f'<div class="page-head"><div class="kicker">{kicker}</div><h1>{title}</h1>'
        f'{f"<p>{subtitle}</p>" if subtitle else ""}'
        f'{f"<div class=tags>{chr(10).join(tags)}</div>" if tags else ""}'
        f'{_stepper(step) if step is not None else ""}</div>', unsafe_allow_html=True)


def footer():
    st.markdown('<div class="footer"><span>E-Nose Signal Lab — Praktikum SPS Lanjut</span>'
                '<span>Sinyal · Konvolusi · Spektrum · Filter · Keputusan</span></div>', unsafe_allow_html=True)
