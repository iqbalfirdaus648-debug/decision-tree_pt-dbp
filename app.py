"""Dashboard Produk Pelumas Terlaris - Decision Tree (entropy, gaya C4.5) - Streamlit
Tampilan: sidebar gelap bernomor, panel hero gelap + strip spesifikasi, panel putih berbingkai,
label mono, grafik SVG beranimasi (tanpa iframe, tanpa CDN chart)."""
import html as _html
import io
import re

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Annotation
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

st.set_page_config(page_title="Produk Terlaris", layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ desain
INK, INK2, INK3 = "#0B0F14", "#141A22", "#232B36"      # gelap: sidebar, hero
BG, PANEL, LINE = "#EEF0E9", "#FFFFFF", "#DADDD2"       # terang: latar, panel, garis
TEXT, MUTED = "#0B0F14", "#646A5C"
LIME, LIMEDK, DIM = "#C6F432", "#5E7A00", "#CDD1C3"     # aksen
MONTH_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
NAV = ["Ringkasan", "Model", "Produk", "Metode"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root { color-scheme: light;
  --ink:%INK%; --ink2:%INK2%; --ink3:%INK3%; --bg:%BG%; --panel:%PANEL%; --line:%LINE%;
  --text:%TEXT%; --muted:%MUTED%; --lime:%LIME%; --limedk:%LIMEDK%; --dim:%DIM%;
  --sans:"Space Grotesk", system-ui, sans-serif; --mono:"JetBrains Mono", ui-monospace, Menlo, monospace; }
@property --v { syntax:'<integer>'; inherits:false; initial-value:0; }

html, body, .stApp, .stMarkdown, label, button, input, textarea, p, li { font-family:var(--sans); }
span[data-testid="stIconMaterial"], .material-symbols-rounded { font-family:"Material Symbols Rounded" !important; }
.stApp { background:var(--bg); color:var(--text); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display:none !important; }
.block-container { padding:1.4rem 2rem 4rem 2rem; max-width:1480px; }
.mono { font-family:var(--mono); }

/* ---------- sidebar gelap ---------- */
[data-testid="stSidebar"] { background:var(--ink); border-right:1px solid var(--ink3); min-width:280px; }
[data-testid="stSidebar"] * { color:#C9D1CB; }
.brand { display:flex; align-items:center; gap:.7rem; padding:.4rem 0 1.4rem 0; border-bottom:1px solid var(--ink3); }
.brand .mark { width:34px; height:34px; border-radius:8px; background:var(--lime); display:grid; place-items:center; }
.brand .mark svg { width:20px; height:20px; }
.brand b { display:block; color:#F2F5EF !important; font-size:1.02rem; font-weight:600; letter-spacing:-.01em; }
.brand span { font-family:var(--mono); font-size:.66rem; color:#7D877F !important; letter-spacing:.08em; }
.sb-sec { display:flex; align-items:center; gap:.55rem; font-family:var(--mono); font-size:.68rem; letter-spacing:.12em;
          color:#7D877F !important; margin:1.5rem 0 .55rem 0; }
.sb-sec i { font-style:normal; color:var(--lime) !important; }
.sb-sec::after { content:""; flex:1; height:1px; background:var(--ink3); }

[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap:2px; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] { padding:.55rem .7rem; border-radius:6px; width:100%; margin:0;
  cursor:pointer; border:1px solid transparent; transition:background .15s, border-color .15s; counter-increment:nav; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { counter-reset:nav; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div { display:flex; align-items:center; gap:.75rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display:none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div::before { content:counter(nav, decimal-leading-zero);
  font-family:var(--mono); font-size:.7rem; color:#5E6862; width:1.3rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { font-size:.95rem; color:#C9D1CB; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background:var(--ink2); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) { background:var(--ink2); border-color:var(--ink3); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] > div::before,
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) > div::before { color:var(--lime); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p { color:#F2F5EF; font-weight:600; }
[data-testid="stSidebar"] label p { font-size:.82rem; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background:var(--ink2); border:1px dashed var(--ink3); border-radius:6px; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover { border-color:var(--lime); }
[data-testid="stSidebar"] .stDownloadButton > button { width:100%; background:var(--lime); border:0; border-radius:6px; }
[data-testid="stSidebar"] .stDownloadButton > button p { color:var(--ink) !important; font-weight:600; }
[data-testid="stSidebar"] .stDownloadButton > button:hover { filter:brightness(1.07); }
.sb-foot { font-family:var(--mono); font-size:.66rem; line-height:1.6; color:#5E6862 !important; margin-top:1.4rem;
           padding-top:1rem; border-top:1px solid var(--ink3); }

/* ---------- top bar ---------- */
.crumb { font-family:var(--mono); font-size:.72rem; letter-spacing:.1em; color:var(--muted); padding-top:.55rem; }
.crumb b { color:var(--text); font-weight:600; }
.crumb .dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--limedk); margin-right:.45rem;
              box-shadow:0 0 0 3px rgba(198,244,50,.45); animation:pulse 2.4s ease-in-out infinite; }
@keyframes pulse { 50% { box-shadow:0 0 0 6px rgba(198,244,50,0); } }
[data-baseweb="input"] { background:var(--panel) !important; border:1px solid var(--line) !important; border-radius:6px !important; }
[data-baseweb="input"]:focus-within { border-color:var(--text) !important; }
[data-baseweb="input"] input { color:var(--text); font-family:var(--mono); font-size:.82rem; }

/* ---------- hero gelap ---------- */
.hero { position:relative; overflow:hidden; background:var(--ink); color:#E9EEE8; border-radius:10px; margin:.9rem 0 1.1rem 0;
        border:1px solid var(--ink3); animation:rise .6s cubic-bezier(.2,.7,.2,1) both; }
.hero::before { content:""; position:absolute; inset:0; pointer-events:none; opacity:.55;
  background-image:linear-gradient(var(--ink3) 1px, transparent 1px), linear-gradient(90deg, var(--ink3) 1px, transparent 1px);
  background-size:36px 36px; mask-image:radial-gradient(ellipse 70% 90% at 85% 30%, #000 0%, transparent 75%);
  -webkit-mask-image:radial-gradient(ellipse 70% 90% at 85% 30%, #000 0%, transparent 75%); }
.hero-in { position:relative; display:grid; grid-template-columns:1.5fr 1fr; gap:2rem; padding:1.8rem 2rem 1.6rem 2rem; }
.tag { font-family:var(--mono); font-size:.7rem; letter-spacing:.14em; color:var(--lime); }
.hero h1 { font-family:var(--sans); font-size:2.3rem; line-height:1.06; font-weight:600; letter-spacing:-.03em; margin:.7rem 0 .8rem 0;
           color:#F4F7F1; padding:0; }
.hero h1 em { font-style:normal; color:var(--lime); }
.hero p { color:#A9B3AC; font-size:.95rem; line-height:1.55; max-width:56ch; margin:0; }
.big { display:flex; flex-direction:column; justify-content:flex-end; align-items:flex-end; text-align:right; }
.big .lab { font-family:var(--mono); font-size:.7rem; letter-spacing:.12em; color:#7D877F; }
.big .num { font-size:5.2rem; line-height:.95; font-weight:500; letter-spacing:-.05em; color:#F4F7F1; font-variant-numeric:tabular-nums;
            animation:rise .8s .15s cubic-bezier(.2,.7,.2,1) both; }
.big .num small { font-size:2rem; color:var(--lime); letter-spacing:0; margin-left:.15rem; }
.vs { width:100%; max-width:320px; margin-top:.9rem; }
.vs-row { display:grid; grid-template-columns:7.5rem 1fr 3.2rem; align-items:center; gap:.6rem; font-family:var(--mono);
          font-size:.68rem; color:#9AA59D; margin-top:.35rem; }
.vs-row .tr { height:6px; background:var(--ink3); border-radius:3px; overflow:hidden; }
.vs-row .fl { height:100%; border-radius:3px; transform-origin:left; animation:grow 1.1s cubic-bezier(.2,.7,.2,1) both; }
.vs-row b { color:#E9EEE8; font-weight:500; text-align:right; }
.spec { position:relative; display:grid; grid-template-columns:repeat(6, 1fr); border-top:1px solid var(--ink3); }
.spec div { padding:.85rem 1.1rem; border-right:1px solid var(--ink3); animation:fade .5s both; }
.spec div:last-child { border-right:0; }
.spec span { display:block; font-family:var(--mono); font-size:.62rem; letter-spacing:.12em; color:#6F7972; }
.spec b { display:block; font-family:var(--mono); font-size:.9rem; font-weight:500; color:#E9EEE8; margin-top:.25rem; white-space:nowrap; }
.spec b.hi { color:var(--lime); }

/* ---------- panel putih ---------- */
div[class*="st-key-panel_"] { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:1.1rem 1.25rem 1rem 1.25rem;
  animation:rise .55s cubic-bezier(.2,.7,.2,1) both; }
.phead { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; margin-bottom:.15rem; }
.plabel { font-family:var(--mono); font-size:.68rem; letter-spacing:.12em; color:var(--muted); }
.plabel i { font-style:normal; color:var(--text); background:var(--lime); padding:.05rem .32rem; border-radius:3px; margin-right:.5rem; }
.pmeta { font-family:var(--mono); font-size:.66rem; color:var(--muted); letter-spacing:.06em; white-space:nowrap; }
.ptitle { font-size:1.18rem; font-weight:600; letter-spacing:-.015em; margin:.45rem 0 .2rem 0; color:var(--text); }
.psub { color:var(--muted); font-size:.84rem; line-height:1.5; margin-bottom:.5rem; }

/* kartu KPI */
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:1.05rem 1.2rem; height:100%;
       display:grid; grid-template-columns:auto 1fr; gap:1.1rem; align-items:center; animation:rise .55s cubic-bezier(.2,.7,.2,1) both; }
.ring { position:relative; width:86px; height:86px; }
.ring svg { width:86px; height:86px; transform:rotate(-90deg); }
.ring .arc { animation:dash 1.4s cubic-bezier(.2,.7,.2,1) both; }
.ring b { position:absolute; inset:0; display:grid; place-items:center; font-size:1.3rem; font-weight:500; font-variant-numeric:tabular-nums; }
.count { animation:cnt 1.4s cubic-bezier(.2,.7,.2,1) both; counter-reset:v var(--v); }
.count::before { content:counter(v); }
.kpi .t { font-family:var(--mono); font-size:.66rem; letter-spacing:.12em; color:var(--muted); }
.kpi .h { font-size:1.02rem; font-weight:600; margin:.2rem 0 .35rem 0; }
.kpi .d { font-size:.8rem; color:var(--muted); line-height:1.45; }
.delta { display:inline-block; font-family:var(--mono); font-size:.68rem; padding:.08rem .45rem; border-radius:4px; margin-bottom:.35rem;
         background:#EAF7C0; color:#3D5200; }
.delta.neg { background:#ECEEE6; color:var(--muted); }

/* grafik */
.chart svg { display:block; width:100%; height:auto; overflow:visible; }
.chart .grid line { stroke:var(--line); stroke-width:1; }
.chart .ax text { font-family:var(--mono); font-size:10px; fill:var(--muted); }
.chart .lbl { font-family:var(--mono); font-size:10px; fill:var(--text); animation:fade .4s both; }
.chart .line { fill:none; stroke:var(--ink); stroke-width:2; stroke-linejoin:round; stroke-dasharray:1; stroke-dashoffset:1;
               animation:draw 1.6s cubic-bezier(.45,.05,.2,1) forwards; }
.chart .area { animation:fadeup 1.2s .35s both; }
.chart .pt { fill:var(--panel); stroke:var(--ink); stroke-width:1.6; animation:pop .35s both; transform-box:fill-box; transform-origin:center; }
.chart .pt.lab { fill:var(--lime); }
.chart .pt:hover { r:6; }
.chart .cut { stroke:var(--muted); stroke-dasharray:3 4; }
.chart .zone { font-family:var(--mono); font-size:9px; letter-spacing:.12em; fill:var(--muted); }

.hbars { display:flex; flex-direction:column; gap:.48rem; margin:.5rem 0 .6rem 0; }
.hb { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,2fr) 3.4rem; gap:.75rem; align-items:center; font-size:.82rem; }
.hb .n { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--text); }
.hb .tr { height:12px; background:#F1F3EC; border-radius:2px; overflow:hidden; }
.hb .fl { height:100%; transform-origin:left; animation:grow 1s cubic-bezier(.2,.7,.2,1) both; border-radius:2px; }
.hb .v { font-family:var(--mono); font-size:.74rem; text-align:right; color:var(--text); }
.hb:hover .n { color:var(--limedk); }
.legend { display:flex; gap:1.1rem; font-family:var(--mono); font-size:.66rem; color:var(--muted); letter-spacing:.06em; margin:.2rem 0 .1rem 0; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:.4rem; vertical-align:-1px; }

.cmp { margin-top:.6rem; }
.cmp-row { padding:.55rem 0; border-top:1px solid var(--line); }
.cmp-row:first-child { border-top:0; }
.cmp-h { display:flex; justify-content:space-between; font-size:.84rem; margin-bottom:.35rem; }
.cmp-h span { font-family:var(--mono); font-size:.72rem; color:var(--muted); }
.cmp-h span b { color:var(--text); font-weight:500; }
.cmp-b { display:grid; gap:3px; }
.cmp-b .tr { height:7px; background:#F1F3EC; border-radius:2px; overflow:hidden; }
.cmp-b .fl { height:100%; transform-origin:left; animation:grow 1.1s cubic-bezier(.2,.7,.2,1) both; }
.verdict { font-size:.9rem; line-height:1.55; padding:.75rem .9rem; border-left:3px solid var(--lime); background:#F7F9F1; margin:.5rem 0 .2rem 0; }

.cm { display:grid; grid-template-columns:auto 1fr 1fr; gap:4px; margin-top:.6rem; font-family:var(--mono); }
.cm .hd { font-size:.64rem; letter-spacing:.08em; color:var(--muted); display:flex; align-items:center; justify-content:center; padding:.3rem; text-align:center; }
.cm .hd.r { justify-content:flex-end; }
.cm .c { border-radius:6px; padding:1.1rem .6rem; text-align:center; animation:pop .45s both; }
.cm .c b { display:block; font-size:1.7rem; font-weight:500; font-family:var(--sans); }
.cm .c span { font-size:.62rem; letter-spacing:.08em; }

/* tab, tombol */
[data-baseweb="tab-list"] { gap:1.3rem; }
button[role="tab"] { padding:.2rem 0; background:transparent; }
button[role="tab"] p, button[role="tab"] div { font-family:var(--mono); font-size:.72rem; letter-spacing:.06em; color:var(--muted); }
button[role="tab"][aria-selected="true"] p { color:var(--text); font-weight:600; }
[data-baseweb="tab-highlight"] { background:var(--text) !important; height:2px; }
[data-baseweb="tab-border"] { background:var(--line) !important; }
.block-container .stDownloadButton > button { background:var(--ink); border:0; border-radius:6px; }
.block-container .stDownloadButton > button p { color:#F2F5EF; font-family:var(--mono); font-size:.78rem; }
.block-container .stDownloadButton > button:hover p { color:var(--lime); }
button:focus-visible, input:focus-visible { outline:2px solid var(--limedk); outline-offset:2px; }
[data-testid="stExpander"] details { border:1px solid var(--line); border-radius:6px; }

/* animasi */
@keyframes rise { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:none; } }
@keyframes fade { from { opacity:0; } to { opacity:1; } }
@keyframes fadeup { from { opacity:0; transform:translateY(14px); } to { opacity:1; transform:none; } }
@keyframes draw { to { stroke-dashoffset:0; } }
@keyframes grow { from { transform:scaleX(0); } to { transform:scaleX(1); } }
@keyframes pop { from { opacity:0; transform:scale(.6); } to { opacity:1; transform:none; } }
@keyframes dash { from { stroke-dashoffset:var(--c); } }
@keyframes cnt { from { --v:0; } to { --v:var(--to); } }
.count { --v:var(--to); }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; } .chart .line { stroke-dashoffset:0; } }

@media (max-width: 1100px) {
  .hero-in { grid-template-columns:1fr; }
  .big { align-items:flex-start; text-align:left; }
  .spec { grid-template-columns:repeat(3, 1fr); }
  .spec div:nth-child(3) { border-right:0; }
  .spec div:nth-child(-n+3) { border-bottom:1px solid var(--ink3); }
}
@media (max-width: 640px) {
  .block-container { padding:1rem 1rem 3rem 1rem; }
  .hero h1 { font-size:1.7rem; } .big .num { font-size:3.8rem; }
  .spec { grid-template-columns:repeat(2, 1fr); }
  .spec div { border-right:0 !important; border-bottom:1px solid var(--ink3); }
  .kpi { grid-template-columns:1fr; }
}
</style>
"""
for k, v in {"%INK%": INK, "%INK2%": INK2, "%INK3%": INK3, "%BG%": BG, "%PANEL%": PANEL, "%LINE%": LINE, "%TEXT%": TEXT,
             "%MUTED%": MUTED, "%LIME%": LIME, "%LIMEDK%": LIMEDK, "%DIM%": DIM}.items():
    CSS = CSS.replace(k, v)
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ komponen tampilan
def html(s):
    """Tulis HTML tanpa baris berindentasi (agar tidak dibaca markdown sebagai blok kode)."""
    st.markdown(re.sub(r"\n\s*", " ", s), unsafe_allow_html=True)


def esc(s):
    return _html.escape(str(s))


def panel_head(num, label, title=None, sub=None, meta=None):
    html(f'<div class="phead"><div class="plabel"><i>{num}</i>{esc(label).upper()}</div>'
         + (f'<div class="pmeta">{meta}</div>' if meta else "") + "</div>"
         + (f'<div class="ptitle">{title}</div>' if title else "")
         + (f'<div class="psub">{sub}</div>' if sub else ""))


def kpi_card(tag, title, value, delta, neg, text, delay=0):
    c = 2 * np.pi * 34
    return f"""<div class="kpi" style="animation-delay:{delay}s">
<div class="ring"><svg viewBox="0 0 80 80"><circle cx="40" cy="40" r="34" fill="none" stroke="{LINE}" stroke-width="6"/>
<circle class="arc" cx="40" cy="40" r="34" fill="none" stroke="{INK}" stroke-width="6" stroke-linecap="butt"
style="--c:{c:.1f};animation-delay:{delay + .1}s" stroke-dasharray="{c:.1f}" stroke-dashoffset="{(1 - value) * c:.1f}"/>
<circle cx="40" cy="40" r="25" fill="{LIME}" opacity=".35"/></svg>
<b><span><span class="count" style="--to:{round(value * 100)};animation-delay:{delay + .1}s"></span>%</span></b></div>
<div><div class="t">{tag}</div><div class="h">{title}</div><span class="delta{' neg' if neg else ''}">{delta}</span>
<div class="d">{text}</div></div></div>"""


def line_chart(values, cutoff_idx, w=760, h=270):
    """Grafik area bulanan: garis tergambar dari kiri, titik muncul berurutan."""
    values = np.asarray(values, dtype=float)
    pl, pr, pt, pb = 44, 12, 30, 28
    top = max(values.max(), 1) * 1.18
    step = (w - pl - pr) / (len(values) - 1)
    xs = [pl + i * step for i in range(len(values))]
    ys = [pt + (1 - v / top) * (h - pt - pb) for v in values]
    base = h - pb
    line = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = line + f" L{xs[-1]:.1f},{base} L{xs[0]:.1f},{base} Z"
    ticks = np.linspace(0, top / 1.18, 4)
    grid = "".join(f'<line x1="{pl}" x2="{w - pr}" y1="{pt + (1 - t / top) * (h - pt - pb):.1f}" '
                   f'y2="{pt + (1 - t / top) * (h - pt - pb):.1f}"/>' for t in ticks)
    yl = "".join(f'<text x="{pl - 8}" y="{pt + (1 - t / top) * (h - pt - pb) + 3:.1f}" text-anchor="end">{t:,.0f}</text>' for t in ticks)
    xl = "".join(f'<text x="{x:.1f}" y="{h - 8}" text-anchor="middle">{m.upper()}</text>' for x, m in zip(xs, MONTH_ID))
    cx = (xs[cutoff_idx - 1] + xs[cutoff_idx]) / 2
    pts, lbls = "", ""
    for i, (x, y, v) in enumerate(zip(xs, ys, values)):
        d = .25 + i * 1.3 / len(values)
        pts += (f'<circle class="pt{" lab" if i >= cutoff_idx else ""}" cx="{x:.1f}" cy="{y:.1f}" r="4" '
                f'style="animation-delay:{d:.2f}s"><title>{MONTH_ID[i]}: {v:,.0f} qty</title></circle>')
        lbls += f'<text class="lbl" x="{x:.1f}" y="{y - 11:.1f}" text-anchor="middle" style="animation-delay:{d + .1:.2f}s">{v:,.0f}</text>'
    gid = f"g{abs(hash(tuple(values))) % 10**8}"
    return f"""<div class="chart"><svg viewBox="0 0 {w} {h}" role="img" aria-label="Qty per bulan">
<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{LIME}" stop-opacity=".75"/>
<stop offset="1" stop-color="{LIME}" stop-opacity=".04"/></linearGradient></defs>
<g class="grid">{grid}</g><g class="ax">{yl}{xl}</g>
<rect x="{cx:.1f}" y="{pt - 18}" width="{w - pr - cx:.1f}" height="{base - pt + 18}" fill="{BG}" opacity=".55"/>
<line class="cut" x1="{cx:.1f}" x2="{cx:.1f}" y1="{pt - 18}" y2="{base}"/>
<text class="zone" x="{cx - 8:.1f}" y="{pt - 8}" text-anchor="end">PERIODE FITUR</text>
<text class="zone" x="{cx + 8:.1f}" y="{pt - 8}">PERIODE LABEL</text>
<path class="area" d="{area}" fill="url(#{gid})"/>
<path class="line" d="{line}" pathLength="1"/>{pts}{lbls}</svg></div>"""


def hbars(rows, fmt="{:,.0f}", vmax=None):
    """rows: list (nama, nilai, warna, tooltip). Batang tumbuh dari kiri secara berurutan."""
    vmax = vmax or max([r[1] for r in rows] + [1e-9])
    out = []
    for i, (name, val, color, tip) in enumerate(rows):
        out.append(f'<div class="hb" title="{esc(tip)}"><div class="n">{esc(name)}</div>'
                   f'<div class="tr"><div class="fl" style="width:{max(val / vmax, .004) * 100:.1f}%;background:{color};'
                   f'animation-delay:{.05 + i * .05:.2f}s"></div></div><div class="v">{fmt.format(val)}</div></div>')
    return '<div class="hbars">' + "".join(out) + "</div>"

# ------------------------------------------------------------------ data
HEADER_MAP = {
    "NO. INVOICE": "invoice", "INVOICE NO": "invoice", "TANGGAL": "date", "INV. DATE": "date",
    "NO. CUSTOMER": "customer", "CUSTOMER NO": "customer", "ITEM": "item", "ITEM DESCRIPTION": "item",
    "HARGA JUAL": "amount", "EXTD. AMT.": "amount", "QTY": "qty", "UNIT": "unit",
    "HARGA LIST": "price", "PRICE LIST": "price", "DISKON%": "disc_pct", "DISC%": "disc_pct"}
COLS = ["date", "invoice", "customer", "item", "amount", "qty", "unit", "price", "disc_pct"]


def normalize_item(s):
    s = re.sub(r"(?<=\d),(?=\d)", ".", str(s).upper())
    return re.sub(r"[\s,]+", "", s)


def clean(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["qty", "price", "amount", "disc_pct"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["unit"] = df["unit"].astype(str).str.upper().str.strip()
    df = df.dropna(subset=["date", "qty", "item", "invoice"])          # buang header berulang / baris kosong
    df = df[df["qty"] > 0].copy()
    df["disc_pct"] = df["disc_pct"].fillna(0)
    df["item_key"] = df["item"].map(normalize_item)
    return df


def read_any(file):
    """Membaca format 2024 (header baris 1) maupun format laporan 2025 (header di tengah, banyak sheet)."""
    xl = pd.ExcelFile(file)
    frames = []
    for sh in xl.sheet_names:
        raw = xl.parse(sh, header=None)
        if raw.empty:
            continue
        first = raw[0].astype(str).str.strip().str.upper()
        hit = first[first.isin(["NO. INVOICE", "INVOICE NO"])]
        if hit.empty:
            continue
        d = raw.iloc[hit.index[0] + 1:].copy()
        d.columns = raw.iloc[hit.index[0]].astype(str).str.strip().str.upper()
        d = d.rename(columns=HEADER_MAP)
        if set(COLS) <= set(d.columns):
            frames.append(d[COLS])
    if not frames:
        raise ValueError("Kolom yang dibutuhkan tidak ditemukan (Invoice, Tanggal, Customer, Item, Qty, Harga, Diskon).")
    return clean(pd.concat(frames, ignore_index=True))


@st.cache_data(show_spinner=False)
def make_demo_data(seed=7):
    """Data SINTETIS (bukan data perusahaan) agar dashboard bisa dipublikasikan."""
    rng = np.random.default_rng(seed)
    n_prod = 80
    names = [f"OLI DEMO {chr(65 + i % 26)}{i // 26 + 1} {rng.choice(['10W-40', '20W-50', '5W-30', '15W-40'])} ({rng.choice(['6X1', '4X5', '6X0.8'])})"
             for i in range(n_prod)]
    base = rng.lognormal(1.3, 1.0, n_prod)
    price = rng.integers(120, 900, n_prod) * 1000
    rows = []
    for _ in range(8500):
        p = rng.choice(n_prod, p=base / base.sum())
        day = int(rng.integers(0, 366))
        w = 1 + 0.25 * np.sin(2 * np.pi * day / 366)
        if rng.random() > w / 1.25:
            continue
        q = int(rng.integers(1, 6))
        rows.append([f"INV{rng.integers(0, 3000)}", pd.Timestamp("2024-01-01") + pd.Timedelta(days=day),
                     f"C{rng.integers(0, 300)}", names[p], price[p] * q, q, "DUS", price[p], rng.choice([0, 2, 5, 7, 12])])
    d = pd.DataFrame(rows, columns=["invoice", "date", "customer", "item", "amount", "qty", "unit", "price", "disc_pct"])
    return clean(d)


# ------------------------------------------------------------------ fitur, label, model
FEATURES = ["total_qty", "total_amount", "n_transactions", "n_customers", "avg_price_list",
            "avg_disc_pct", "months_active", "qty_last2m", "share_last2m", "monthly_cv", "trend_slope"]


@st.cache_data(show_spinner=False)
def build_dataset(df, cutoff_month):
    year = int(df["date"].dt.year.mode()[0])
    d = df[df["date"].dt.year == year]
    cutoff = pd.Timestamp(year=year, month=cutoff_month, day=1)
    f = d[d["date"] < cutoff].copy()
    t = d[d["date"] >= cutoff]
    f["month"] = f["date"].dt.month
    months = list(range(1, cutoff_month))
    g = f.groupby("item_key")
    X = pd.DataFrame({
        "total_qty": g["qty"].sum(), "total_amount": g["amount"].sum(),
        "n_transactions": g["invoice"].nunique(), "n_customers": g["customer"].nunique(),
        "avg_price_list": g["price"].mean(), "avg_disc_pct": g["disc_pct"].mean(), "months_active": g["month"].nunique()})
    monthly = (f.pivot_table(index="item_key", columns="month", values="qty", aggfunc="sum", fill_value=0)
                 .reindex(columns=months, fill_value=0))
    last2 = monthly[months[-2:]].sum(axis=1)
    X["qty_last2m"] = last2
    X["share_last2m"] = (last2 / X["total_qty"]).fillna(0)
    X["monthly_cv"] = (monthly.std(axis=1) / monthly.mean(axis=1).replace(0, np.nan)).fillna(0)
    X["trend_slope"] = monthly.apply(lambda r: np.polyfit(range(len(months)), r.values, 1)[0], axis=1)
    tq = t.groupby("item_key")["qty"].sum()
    thr = float(tq.median())
    tq = tq.reindex(X.index).fillna(0)
    y = (tq >= thr).astype(int)
    meta = pd.DataFrame({"produk": d.groupby("item_key")["item"].agg(lambda s: s.value_counts().index[0]),
                         "satuan": d.groupby("item_key")["unit"].agg(lambda s: s.value_counts().index[0])}).reindex(X.index)
    meta["qty_periode_label"] = tq
    return X[FEATURES], y, thr, meta, year


@st.cache_data(show_spinner=False)
def run_model(X, y, max_depth, min_leaf):
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=max_depth, min_samples_leaf=min_leaf, random_state=42)
    cv = StratifiedKFold(int(min(5, y.value_counts().min())), shuffle=True, random_state=42)
    proba = cross_val_predict(tree, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    base = (X["total_qty"] >= X["total_qty"].median()).astype(int)           # baseline persistence
    m = lambda yt, yp: {"akurasi": accuracy_score(yt, yp), "precision": precision_score(yt, yp, zero_division=0),
                        "recall": recall_score(yt, yp, zero_division=0), "f1": f1_score(yt, yp, zero_division=0)}
    metrics = {"model": m(y, pred), "baseline": m(y, base)}
    metrics["recall_tidak_laris"] = recall_score(y, pred, pos_label=0, zero_division=0)
    metrics["baseline_recall_tidak_laris"] = recall_score(y, base, pos_label=0, zero_division=0)
    return tree.fit(X, y), pred, proba, metrics, confusion_matrix(y, pred)


# ------------------------------------------------------------------ ekspor Excel
def build_excel(result, metrics, cm, rules, monthly, params, year, thr):
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as xw:
        wb = xw.book
        head = wb.add_format({"bold": True, "bg_color": "#1F3A5F", "font_color": "white", "border": 1,
                              "align": "center", "valign": "vcenter", "text_wrap": True})
        title = wb.add_format({"bold": True, "font_size": 14})
        good = wb.add_format({"bg_color": "#D9F2E3", "font_color": "#14633A"})
        bad = wb.add_format({"bg_color": "#FBDADA", "font_color": "#9B1C1C"})

        def write(df, sheet, startrow=0, index=False):
            df.to_excel(xw, sheet_name=sheet, startrow=startrow, index=index)
            ws = xw.sheets[sheet]
            tbl = df.reset_index() if index else df
            for j, c in enumerate(tbl.columns):
                ws.write(startrow, j, c, head)
                width = max(len(str(c)), *(len(str(v)) for v in tbl[c].head(200))) + 2
                ws.set_column(j, j, min(width, 55))
            return ws

        ws = wb.add_worksheet("Ringkasan"); xw.sheets["Ringkasan"] = ws
        ws.write(0, 0, f"Ringkasan Model Decision Tree (entropy) - Produk Terlaris {year}", title)
        ws.write(2, 0, "Parameter", head); ws.write(2, 1, "Nilai", head)
        info = [("Periode fitur", f"Jan s/d bulan {params['cutoff'] - 1}"), ("Periode label", f"Bulan {params['cutoff']} s/d Des"),
                ("Ambang laris (median Qty periode label)", round(thr, 1)), ("max_depth", params["max_depth"]),
                ("min_samples_leaf", params["min_leaf"]), ("Validasi", "5-fold stratified cross-validation (level produk)")]
        for i, (k, v) in enumerate(info):
            ws.write(3 + i, 0, k); ws.write(3 + i, 1, str(v))
        met = pd.DataFrame({"Decision Tree (CV)": metrics["model"], "Baseline persistence": metrics["baseline"]}).round(3)
        met.loc["recall kelas tidak laris"] = [round(metrics["recall_tidak_laris"], 3), np.nan]
        met.index.name = "metrik"; write(met, "Ringkasan", startrow=11, index=True)
        ws.set_column(0, 0, 42); ws.set_column(1, 2, 22)

        ws = write(result, "Hasil per Produk")
        ws.freeze_panes(1, 1); ws.autofilter(0, 0, len(result), len(result.columns) - 1)
        col = list(result.columns).index("hasil")
        ws.conditional_format(1, col, len(result), col, {"type": "text", "criteria": "containing", "value": "Benar", "format": good})
        ws.conditional_format(1, col, len(result), col, {"type": "text", "criteria": "containing", "value": "Salah", "format": bad})

        cmdf = pd.DataFrame(cm, index=["Aktual: tidak laris", "Aktual: laris"], columns=["Prediksi: tidak laris", "Prediksi: laris"])
        write(cmdf, "Confusion Matrix", index=True)
        write(pd.DataFrame({"aturan_pohon_keputusan": rules.splitlines()}), "Aturan Pohon")

        ws = write(monthly, "Qty per Bulan")
        ch = wb.add_chart({"type": "column"})
        ch.add_series({"name": "Total Qty", "categories": ["Qty per Bulan", 1, 0, len(monthly), 0],
                       "values": ["Qty per Bulan", 1, 1, len(monthly), 1], "fill": {"color": "#2F6BFF"}})
        ch.set_title({"name": "Total Qty per Bulan"}); ch.set_legend({"none": True}); ch.set_size({"width": 620, "height": 320})
        ws.insert_chart("D2", ch)
    return bio.getvalue()


# ------------------------------------------------------------------ sidebar
LOGO = (f"<svg viewBox='0 0 24 24' fill='none' stroke='{INK}' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M12 3c3 4 5.5 7 5.5 10.2A5.5 5.5 0 0 1 6.5 13.2C6.5 10 9 7 12 3z'/><path d='M9.5 14.5a2.6 2.6 0 0 0 2.5 2.2'/></svg>")
with st.sidebar:
    html(f'<div class="brand"><div class="mark">{LOGO}</div><div><b>Produk Terlaris</b><span>PREDIKSI PERMINTAAN</span></div></div>')
    html('<div class="sb-sec"><i>//</i>NAVIGASI</div>')
    page = st.radio("Menu", NAV, label_visibility="collapsed", key="nav")

    html('<div class="sb-sec"><i>01</i>DATA</div>')
    upl = st.file_uploader("Berkas penjualan (.xlsx)", type=["xlsx"], label_visibility="collapsed")
    use_demo = st.toggle("Gunakan data demo sintetis", value=upl is None, disabled=upl is None)

    html('<div class="sb-sec"><i>02</i>PERIODE</div>')
    cutoff = st.slider("Label dimulai dari bulan ke-", 6, 11, 9,
                       help="Fitur dari Jan sampai bulan sebelumnya. Label laris dari bulan ini sampai Des.")

    html('<div class="sb-sec"><i>03</i>MODEL</div>')
    max_depth = st.slider("Kedalaman maksimum pohon", 2, 6, 3)
    min_leaf = st.slider("Minimum sampel per daun", 1, 15, 5)

is_demo = upl is None or use_demo
try:
    data = make_demo_data() if is_demo else read_any(upl)
except Exception as e:
    st.error(f"Berkas tidak bisa dibaca: {e}")
    st.stop()

X, y, thr, meta, year = build_dataset(data, cutoff)
if len(X) < 20 or y.value_counts().min() < 3:
    st.error("Produk terlalu sedikit atau kelas terlalu timpang untuk dimodelkan. Coba geser bulan awal label.")
    st.stop()
tree, pred, proba, metrics, cm = run_model(X, y, max_depth, min_leaf)

d_year = data[data["date"].dt.year == year].copy()
d_year["bulan"] = d_year["date"].dt.month
monthly_qty = d_year.groupby("bulan")["qty"].sum().reindex(range(1, 13), fill_value=0)

result = meta.reset_index(drop=True).copy()
result["aktual"] = np.where(y.values == 1, "Laris", "Tidak laris")
result["prediksi"] = np.where(pred == 1, "Laris", "Tidak laris")
result["prob_laris"] = proba.round(3)
result["hasil"] = np.where(result["aktual"] == result["prediksi"], "Benar", "Salah")
result = pd.concat([result, X.reset_index(drop=True).round(3)], axis=1)
rules = export_text(tree, feature_names=FEATURES)
monthly_df = pd.DataFrame({"bulan": MONTH_ID, "total_qty": monthly_qty.values})
xlsx = build_excel(result, metrics, cm, rules, monthly_df, dict(cutoff=cutoff, max_depth=max_depth, min_leaf=min_leaf), year, thr)

with st.sidebar:
    html('<div class="sb-sec"><i>04</i>EKSPOR</div>')
    st.download_button("Unduh Excel", xlsx, file_name=f"hasil_c45_{year}.xlsx", key="dl_side",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    html(f'<div class="sb-foot">DECISION TREE · ENTROPY<br>CART (SCIKIT-LEARN), MIRIP C4.5<br>'
         f'{"DATA DEMO SINTETIS" if is_demo else "DATA UNGGAHAN"} · {year}</div>')

# ------------------------------------------------------------------ top bar
f_from, f_to, l_from = MONTH_ID[0], MONTH_ID[cutoff - 2], MONTH_ID[cutoff - 1]
hl, hr = st.columns([2.2, 1])
with hl:
    html(f'<div class="crumb"><span class="dot"></span>PRODUK TERLARIS &nbsp;/&nbsp; <b>{page.upper()}</b>'
         f'&nbsp;&nbsp;·&nbsp;&nbsp;{"DATA DEMO" if is_demo else "DATA UNGGAHAN"} {year}</div>')
with hr:
    q = st.text_input("Cari produk", placeholder="Cari produk…", label_visibility="collapsed", key="q")


def matches(names):
    return names.str.contains(q.strip(), case=False, regex=False) if q.strip() else pd.Series(True, index=names.index)


mm, bb = metrics["model"], metrics["baseline"]
acc_m, acc_b = mm["akurasi"], bb["akurasi"]
diff = (acc_m - acc_b) * 100
if diff > 0.5:
    verdict = f"Model unggul {diff:.1f} poin dari baseline persistence."
elif diff < -0.5:
    verdict = (f"Baseline lebih akurat {abs(diff):.1f} poin. Aturan “yang laris tetap laris” sudah kuat, "
               "jadi model belum memberi nilai tambah.")
else:
    verdict = "Model dan baseline persistence hampir sama akurat."


def hero(title_html, desc):
    html(f"""<div class="hero"><div class="hero-in">
<div><div class="tag">// PREDIKSI PRODUK LARIS · {year}</div><h1>{title_html}</h1><p>{desc}</p></div>
<div class="big"><div class="lab">AKURASI MODEL · CV 5 LIPATAN</div>
<div class="num">{acc_m * 100:.1f}<small>%</small></div>
<div class="vs">
<div class="vs-row"><span>DECISION TREE</span><div class="tr"><div class="fl" style="width:{acc_m * 100:.1f}%;background:{LIME};animation-delay:.3s"></div></div><b>{acc_m:.3f}</b></div>
<div class="vs-row"><span>BASELINE</span><div class="tr"><div class="fl" style="width:{acc_b * 100:.1f}%;background:#7D877F;animation-delay:.45s"></div></div><b>{acc_b:.3f}</b></div>
</div></div></div>
<div class="spec">
<div style="animation-delay:.10s"><span>PRODUK</span><b>{len(X)}</b></div>
<div style="animation-delay:.16s"><span>PERIODE FITUR</span><b>{f_from.upper()}–{f_to.upper()}</b></div>
<div style="animation-delay:.22s"><span>PERIODE LABEL</span><b>{l_from.upper()}–DES</b></div>
<div style="animation-delay:.28s"><span>AMBANG LARIS</span><b>≥ {thr:,.0f} QTY</b></div>
<div style="animation-delay:.34s"><span>POHON</span><b>DEPTH {max_depth} · LEAF {min_leaf}</b></div>
<div style="animation-delay:.40s"><span>VS BASELINE</span><b class="{'hi' if diff >= 0 else ''}">{diff:+.1f} POIN</b></div>
</div></div>""")


# ================================================================== halaman: Ringkasan
if page == "Ringkasan":
    hero(f"Produk mana yang akan <em>laris</em> di <span style='white-space:nowrap'>{l_from}–Des?</span>",
         f"Pola penjualan {f_from}–{f_to} diringkas per produk, lalu Decision Tree (entropy) memprediksi apakah "
         f"Qty periode label mencapai median. {verdict}")

    d2 = (mm["f1"] - bb["f1"]) * 100
    d3 = (metrics["recall_tidak_laris"] - metrics["baseline_recall_tidak_laris"]) * 100
    k1, k2, k3 = st.columns(3)
    with k1:
        html(kpi_card("KPI 01", "Akurasi", acc_m, f"{diff:+.1f} poin vs baseline", diff < 0,
                      f"Baseline persistence {acc_b:.1%}.", 0))
    with k2:
        html(kpi_card("KPI 02", "F1 kelas laris", mm["f1"], f"{d2:+.1f} poin vs baseline", d2 < 0,
                      f"Precision {mm['precision']:.2f} · recall {mm['recall']:.2f}.", .08))
    with k3:
        html(kpi_card("KPI 03", "Recall tidak laris", metrics["recall_tidak_laris"], f"{d3:+.1f} poin vs baseline", d3 < 0,
                      f"Produk tidak laris yang dikenali. Baseline {metrics['baseline_recall_tidak_laris']:.2f}.", .16))
    st.write("")

    left, right = st.columns([1.75, 1], gap="medium")
    lab = y.rename("laris").reset_index().rename(columns={"index": "item_key"})
    tr = (d_year.merge(lab, on="item_key").groupby(["bulan", "laris"])["qty"].sum()
          .unstack(fill_value=0).reindex(range(1, 13), fill_value=0))
    zero = pd.Series(0, index=tr.index)

    with left:
        with st.container(key="panel_area"):
            panel_head("01", "Qty per bulan", "Penjualan sepanjang tahun",
                       "Titik hijau berada di periode label. Satuan DUS, BTL, dan DRM dijumlahkan.", f"JAN–DES {year}")
            tabs = st.tabs(["SEMUA", "PRODUK LARIS", "PRODUK TIDAK LARIS"])
            for tb, series in zip(tabs, [monthly_qty, tr.get(1, zero), tr.get(0, zero)]):
                with tb:
                    html(line_chart(series.values, cutoff - 1))

        st.write("")
        with st.container(key="panel_bar"):
            panel_head("03", "Produk teratas", "Qty terbesar di periode fitur", meta="TOP 12")
            html(f'<div class="legend"><span><i style="background:{LIME};outline:1px solid {LIMEDK}"></i>DIPREDIKSI LARIS</span>'
                 f'<span><i style="background:{DIM}"></i>DIPREDIKSI TIDAK LARIS</span></div>')
            tabs = st.tabs(["SEMUA", "PREDIKSI LARIS", "PREDIKSI TIDAK LARIS"])
            base_top = meta.assign(qty=X["total_qty"], prediksi=np.where(pred == 1, "Laris", "Tidak laris"))
            base_top = base_top[matches(base_top["produk"])]
            for tb, flt in zip(tabs, [None, "Laris", "Tidak laris"]):
                with tb:
                    top = base_top if flt is None else base_top[base_top["prediksi"] == flt]
                    top = top.nlargest(12, "qty")
                    if top.empty:
                        st.info("Tidak ada produk yang cocok.")
                        continue
                    html(hbars([(r.produk, r.qty, LIME if r.prediksi == "Laris" else DIM,
                                 f"{r.produk} · {r.qty:,.0f} qty · prediksi {r.prediksi.lower()}")
                                for r in top.itertuples()]))

    with right:
        with st.container(key="panel_an"):
            panel_head("02", "Analisis", "Model vs baseline")
            html(f'<div class="verdict">{verdict}</div>')
            rows = []
            for i, (lbl, k) in enumerate([("Akurasi", "akurasi"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]):
                dd = mm[k] - bb[k]
                rows.append(f"""<div class="cmp-row"><div class="cmp-h">{lbl}<span><b>{mm[k]:.3f}</b> / {bb[k]:.3f} &nbsp;
<b style="color:{LIMEDK if dd >= 0 else MUTED}">{dd:+.3f}</b></span></div><div class="cmp-b">
<div class="tr"><div class="fl" style="width:{mm[k] * 100:.1f}%;background:{INK};animation-delay:{.1 + i * .08:.2f}s"></div></div>
<div class="tr"><div class="fl" style="width:{bb[k] * 100:.1f}%;background:{DIM};animation-delay:{.15 + i * .08:.2f}s"></div></div>
</div></div>""")
            html(f'<div class="legend" style="margin-top:.7rem"><span><i style="background:{INK}"></i>DECISION TREE</span>'
                 f'<span><i style="background:{DIM}"></i>BASELINE</span></div><div class="cmp">{"".join(rows)}</div>')

        st.write("")
        with st.container(key="panel_mix"):
            n_l, n_t = int((pred == 1).sum()), int((pred == 0).sum())
            panel_head("04", "Komposisi prediksi", f"{n_l} laris · {n_t} tidak laris")
            html(f"""<div style="display:flex;height:14px;border-radius:3px;overflow:hidden;margin:.6rem 0 .5rem 0">
<div class="fl" style="width:{n_l / len(pred) * 100:.1f}%;background:{LIME};transform-origin:left;animation:grow 1s .2s cubic-bezier(.2,.7,.2,1) both"></div>
<div style="flex:1;background:{DIM}"></div></div>
<div class="psub">Kelas laris ditentukan dari median Qty {l_from}–Des ({thr:,.0f} qty), jadi porsi aktualnya mendekati separuh.
Benar {int((result['hasil'] == 'Benar').sum())} dari {len(result)} produk.</div>""")

# ================================================================== halaman: Model
elif page == "Model":
    hero("Bagaimana pohon <em>memutuskan</em>", f"Decision Tree kriteria entropy dengan kedalaman {max_depth} dan minimal "
         f"{min_leaf} produk per daun. {verdict}")
    c5, c6 = st.columns([1.8, 1], gap="medium")
    with c5:
        with st.container(key="panel_tree"):
            panel_head("01", "Pohon keputusan", "Aturan yang dipelajari model",
                       "Daun hijau memprediksi laris, daun abu-abu memprediksi tidak laris.")
            figt, ax = plt.subplots(figsize=(11, 6.4))
            plot_tree(tree, feature_names=FEATURES, class_names=["tidak laris", "laris"], filled=True, rounded=True, fontsize=9, ax=ax)
            figt.patch.set_facecolor(PANEL)
            ax.set_facecolor(PANEL)
            for t in ax.texts:
                if isinstance(t, Annotation):
                    is_laris = "class = laris" in t.get_text()
                    patch = t.get_bbox_patch()
                    if patch is not None:
                        patch.set_facecolor(LIME if is_laris else "#ECEEE6")
                        patch.set_edgecolor(INK if is_laris else LINE)
                    t.set_color(TEXT)
                    t.set_fontfamily("monospace")
                    if t.arrow_patch is not None:
                        t.arrow_patch.set_edgecolor(MUTED)
            st.pyplot(figt, width="stretch")
            plt.close(figt)
    with c6:
        with st.container(key="panel_cm"):
            panel_head("02", "Confusion matrix", sub="Validasi silang 5 lipatan, per produk.")
            mx = max(cm.max(), 1)
            cell = lambda v, ok, d: (f'<div class="c" style="background:{"rgba(198,244,50," if ok else "rgba(11,15,20,"}'
                                     f'{.18 + .82 * v / mx if ok else .06 + .3 * v / mx:.2f});animation-delay:{d}s">'
                                     f'<b>{v}</b><span>{"BENAR" if ok else "SALAH"}</span></div>')
            html(f"""<div class="cm"><div></div><div class="hd">PRED: TIDAK LARIS</div><div class="hd">PRED: LARIS</div>
<div class="hd r">AKTUAL:<br>TIDAK LARIS</div>{cell(cm[0, 0], True, .1)}{cell(cm[0, 1], False, .18)}
<div class="hd r">AKTUAL:<br>LARIS</div>{cell(cm[1, 0], False, .26)}{cell(cm[1, 1], True, .34)}</div>""")
        st.write("")
        with st.container(key="panel_imp"):
            panel_head("03", "Fitur berpengaruh", sub="Penurunan impuritas entropy pada pohon.")
            imp = pd.Series(tree.feature_importances_, index=FEATURES).sort_values(ascending=False)
            imp = imp[imp > 0]
            html(hbars([(k, v, INK if i == 0 else "#8A9182", f"{k}: {v:.3f}") for i, (k, v) in enumerate(imp.items())],
                       fmt="{:.3f}", vmax=1))

# ================================================================== halaman: Produk
elif page == "Produk":
    with st.container(key="panel_table"):
        panel_head("01", "Hasil per produk", "Tabel prediksi",
                   "Satu baris satu produk. Probabilitas berasal dari prediksi validasi silang.", f"{len(result)} PRODUK")
        flt = st.radio("Tampilkan", ["Semua", "Salah prediksi", "Prediksi laris", "Prediksi tidak laris"],
                       horizontal=True, label_visibility="collapsed", key="flt")
        view = {"Semua": result, "Salah prediksi": result[result["hasil"] == "Salah"],
                "Prediksi laris": result[result["prediksi"] == "Laris"],
                "Prediksi tidak laris": result[result["prediksi"] == "Tidak laris"]}[flt]
        view = view[matches(view["produk"])]
        if view.empty:
            st.info("Tidak ada produk yang cocok dengan filter dan pencarian ini.")
        else:
            st.dataframe(view, width="stretch", hide_index=True, height=520,
                         column_config={"prob_laris": st.column_config.ProgressColumn("prob_laris", min_value=0, max_value=1, format="%.2f")})
        b1, b2, _ = st.columns([1, 1, 3])
        b1.download_button("Unduh Excel", xlsx, file_name=f"hasil_c45_{year}.xlsx", key="dl_main",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        b2.download_button("Unduh CSV", result.to_csv(index=False).encode("utf-8"), file_name=f"hasil_c45_{year}.csv", mime="text/csv")

# ================================================================== halaman: Metode
else:
    with st.container(key="panel_method"):
        panel_head("01", "Metode", "Cara kerja")
        st.markdown(f"""
- **Satu baris satu produk.** Data transaksi diringkas per produk: total Qty, nilai penjualan, jumlah transaksi dan pelanggan, harga, diskon, jumlah bulan aktif, Qty dua bulan terakhir, variasi bulanan, dan kemiringan tren.
- **Pembagian waktu.** Fitur dari {f_from}–{f_to}, label dari {l_from}–Des. Produk disebut laris jika total Qty periode label sama dengan atau di atas median ({thr:,.0f} unit).
- **Model.** Decision Tree dengan kriteria entropy. Ini mirip C4.5, tetapi scikit-learn memakai CART, jadi bukan C4.5 asli (tanpa gain ratio dan pruning bawaan C4.5).
- **Evaluasi.** Validasi silang 5 lipatan pada tingkat produk, dibandingkan dengan baseline persistence: produk yang laris di periode fitur dianggap tetap laris.
- **Keterbatasan.** Jumlah produk kecil, sehingga selisih beberapa produk saja mengubah akurasi beberapa persen. Qty menjumlahkan satuan yang berbeda (DUS, BTL, DRM).
""")
        with st.expander("Aturan pohon dalam teks"):
            st.code(rules, language=None)
