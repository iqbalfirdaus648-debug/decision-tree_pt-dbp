"""Dashboard Produk Pelumas Terlaris - Decision Tree (entropy, gaya C4.5) - Streamlit (tema terang)"""
import io
import re
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Annotation
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

st.set_page_config(page_title="Produk Terlaris", layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ desain (terang saja)
BG, SIDE, PANEL, LINE = "#F3F4EE", "#FFFFFF", "#FFFFFF", "#E0E3D5"
TEXT, MUTED = "#1B1D14", "#6A6F5C"
LIME, LIMET, TINT, DIM = "#9AC400", "#5A7400", "#EDF4C8", "#CBCEBF"
FONT = "Jost, system-ui, sans-serif"
MONTH_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
NAV = ["Ringkasan", "Model", "Produk", "Metode"]


def icon(svg_inner):
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' "
           f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{svg_inner}</svg>")
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


ICONS = [
    icon("<rect x='3' y='3' width='7' height='7'/><rect x='14' y='3' width='7' height='7'/>"
         "<rect x='3' y='14' width='7' height='7'/><rect x='14' y='14' width='7' height='7'/>"),
    icon("<circle cx='12' cy='5' r='2.5'/><circle cx='6' cy='19' r='2.5'/><circle cx='18' cy='19' r='2.5'/>"
         "<path d='M12 7.5v4M12 11.5H6v5M12 11.5h6v5'/>"),
    icon("<rect x='3' y='4' width='18' height='16' rx='1.5'/><path d='M3 10h18M9 10v10'/>"),
    icon("<circle cx='12' cy='12' r='9'/><path d='M12 11v6M12 7.5v.5'/>"),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Jost:wght@300;400;500;600;700&display=swap');
:root { color-scheme: light; }
html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, label, button, input, textarea, p {
  font-family: Jost, system-ui, sans-serif;
}
span[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }

.stApp { background: %BG%; color: %TEXT%; }
.avatar { background:%TINT%; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display: none !important; }
.block-container { padding: 1.6rem 2.2rem 4rem 2.2rem; max-width: 1500px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: %SIDE%; border-right: 1px solid %LINE%; min-width: 290px; }
[data-testid="stSidebar"] > div:first-child { padding-top: .4rem; }
.profile { text-align:center; padding:1.2rem 0 1.4rem 0; }
.avatar { width:88px; height:88px; border-radius:50%; border:3px solid %LIME%; margin:0 auto .8rem auto;
          display:flex; align-items:center; justify-content:center; }
.avatar svg { width:44px; height:44px; }
.pname { color:%LIMET%; font-size:1.5rem; font-weight:600; letter-spacing:-.01em; }
.psub2 { color:%MUTED%; font-size:.78rem; margin-top:.1rem; }
.sb-sec { color:%MUTED%; font-size:.8rem; margin:1.6rem 0 .3rem 0; padding-top:1rem; border-top:1px solid %LINE%; }

[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap:.15rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] { padding:.62rem .8rem; border-radius:8px; width:100%; margin:0; cursor:pointer; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div { display:flex; align-items:center; gap:.8rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display:none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div::before { content:""; width:19px; height:19px; flex:none; background:%MUTED%; -webkit-mask-repeat:no-repeat; mask-repeat:no-repeat; -webkit-mask-position:center; mask-position:center; -webkit-mask-size:contain; mask-size:contain; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(1) label > div::before { -webkit-mask-image:%I1%; mask-image:%I1%; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(2) label > div::before { -webkit-mask-image:%I2%; mask-image:%I2%; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(3) label > div::before { -webkit-mask-image:%I3%; mask-image:%I3%; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(4) label > div::before { -webkit-mask-image:%I4%; mask-image:%I4%; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { font-size:1rem; color:%TEXT%; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background:%TINT%; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] { background:%TINT%; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] > div::before { background:%LIMET%; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p { color:%LIMET%; font-weight:600; }

[data-testid="stSidebar"] label p { font-size:.85rem; color:%MUTED%; }
[data-testid="stFileUploaderDropzone"] { background:%BG%; border:1px dashed %LINE%; border-radius:8px; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:%LIME%; }

/* ---------- header ---------- */
.h1 { color:%LIMET%; font-size:2rem; font-weight:600; letter-spacing:-.02em; line-height:1.05; }
.h2 { color:%MUTED%; font-size:.9rem; margin-top:.25rem; }
[data-baseweb="input"] { background:%PANEL% !important; border:1px solid %LIME% !important; border-radius:6px !important; }
[data-baseweb="input"] input { color:%TEXT%; }

/* ---------- kartu ---------- */
.rcard, div[class*="st-key-panel_"] { background:%PANEL%; border:1px solid %LINE%; border-radius:6px; }
.rcard { padding:1.1rem 1.3rem; height:100%; }
div[class*="st-key-panel_"] { padding:1.1rem 1.3rem; }
.rtitle, .ptitle { color:%LIMET%; font-size:1.25rem; font-weight:600; letter-spacing:-.01em; }
.rbody { display:flex; gap:1.1rem; align-items:center; margin-top:.9rem; }
.rtext { font-size:.88rem; color:%MUTED%; line-height:1.55; }
.pill { display:inline-block; font-size:.74rem; padding:.12rem .6rem; border:1px solid %LIMET%; border-radius:999px; color:%LIMET%; margin-bottom:.45rem; }
.pill.neg { border-color:%MUTED%; color:%MUTED%; }
.ring { position:relative; width:92px; height:92px; flex:none; }
.ring svg { width:92px; height:92px; transform:rotate(-90deg); }
.ring b { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:1.25rem; font-weight:500; color:%TEXT%; }
.psub { color:%MUTED%; font-size:.8rem; margin:.1rem 0 .4rem 0; }
.range { color:%MUTED%; font-size:.82rem; text-align:right; padding-top:.5rem; }

table.an { width:100%; border-collapse:collapse; font-size:.86rem; margin-top:.6rem; }
table.an th { color:%LIMET%; font-weight:500; text-align:right; padding:.4rem .6rem; border:1px solid %LINE%; }
table.an td { text-align:right; padding:.4rem .6rem; border:1px solid %LINE%; font-variant-numeric:tabular-nums; }
table.an th:first-child, table.an td:first-child { text-align:left; }

/* ---------- tab, tombol ---------- */
[data-baseweb="tab-list"] { gap:1.2rem; }
button[role="tab"] { padding:.2rem 0; background:transparent; }
button[role="tab"] p { font-size:.88rem; color:%MUTED%; }
button[role="tab"][aria-selected="true"] p { color:%TEXT%; font-weight:600; }
[data-baseweb="tab-highlight"] { background:%LIME% !important; height:2px; }
[data-baseweb="tab-border"] { background:%LINE% !important; }
.stButton > button, .stDownloadButton > button { background:transparent; color:%TEXT%; border:1px solid %LINE%; border-radius:6px; }
.stDownloadButton > button:hover { border-color:%LIMET%; color:%LIMET%; }
[data-testid="stSidebar"] .stDownloadButton > button { border-color:%LIMET%; color:%LIMET%; width:100%; }
button:focus-visible, input:focus-visible { outline:2px solid %LIME%; outline-offset:2px; }

@media (max-width: 900px) {
  .block-container { padding:1rem 1rem 3rem 1rem; }
  .rbody { flex-direction:column; align-items:flex-start; }
}
</style>
"""
for k, v in {"%BG%": BG, "%SIDE%": SIDE, "%PANEL%": PANEL, "%LINE%": LINE, "%TEXT%": TEXT, "%MUTED%": MUTED,
             "%LIME%": LIME, "%LIMET%": LIMET, "%TINT%": TINT, "%I1%": ICONS[0], "%I2%": ICONS[1], "%I3%": ICONS[2], "%I4%": ICONS[3]}.items():
    CSS = CSS.replace(k, v)
st.markdown(CSS, unsafe_allow_html=True)


def fig_layout(fig, height=300, legend=False):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=8, b=0), showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=12),
        xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
        yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(family=FONT, color=TEXT)),
        legend=dict(orientation="h", y=1.14, x=0, font=dict(color=TEXT)))
    return fig


def panel_head(title, sub=None):
    st.markdown(f'<div class="ptitle">{title}</div>' + (f'<div class="psub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def ring_card(title, value, pill, pill_neg, text):
    c = 2 * np.pi * 34
    return f"""
<div class="rcard"><div class="rtitle">{title}</div>
  <div class="rbody">
    <div class="ring"><svg viewBox="0 0 80 80"><circle cx="40" cy="40" r="34" fill="none" stroke="{LINE}" stroke-width="5"/>
      <circle cx="40" cy="40" r="34" fill="none" stroke="{LIME}" stroke-width="5" stroke-linecap="round"
              stroke-dasharray="{value * c:.1f} {c:.1f}"/></svg><b>{value * 100:.0f}%</b></div>
    <div class="rtext"><span class="pill{' neg' if pill_neg else ''}">{pill}</span><br>{text}</div>
  </div></div>"""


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
AVATAR = (f"<svg viewBox='0 0 24 24' fill='none' stroke='{LIMET}' stroke-width='1.5' stroke-linecap='round'>"
          "<circle cx='12' cy='8' r='4'/><path d='M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7'/></svg>")
with st.sidebar:
    st.markdown(f'<div class="profile"><div class="avatar">{AVATAR}</div><div class="pname">Produk Terlaris</div>'
                '<div class="psub2">Prediksi permintaan pelumas</div></div>', unsafe_allow_html=True)
    page = st.radio("Menu", NAV, label_visibility="collapsed", key="nav")

    st.markdown('<div class="sb-sec">Data</div>', unsafe_allow_html=True)
    upl = st.file_uploader("Berkas penjualan (.xlsx)", type=["xlsx"], label_visibility="collapsed")
    use_demo = st.toggle("Gunakan data demo sintetis", value=upl is None, disabled=upl is None)

    st.markdown('<div class="sb-sec">Periode dan model</div>', unsafe_allow_html=True)
    cutoff = st.slider("Label dimulai dari bulan ke-", 6, 11, 9,
                       help="Fitur dari Jan sampai bulan sebelumnya. Label laris dari bulan ini sampai Des.")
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
    st.markdown('<div class="sb-sec">Ekspor</div>', unsafe_allow_html=True)
    st.download_button("Unduh Excel", xlsx, file_name=f"hasil_c45_{year}.xlsx", key="dl_side",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ------------------------------------------------------------------ header + pencarian
hl, hr = st.columns([2.2, 1])
with hl:
    st.markdown(f'<div class="h1">{page if page != "Ringkasan" else "Dashboard"}</div>'
                f'<div class="h2">{"Data demo, " if is_demo else ""}{year}. Fitur Jan–{MONTH_ID[cutoff - 2]}, '
                f'label laris {MONTH_ID[cutoff - 1]}–Des.</div>', unsafe_allow_html=True)
with hr:
    q = st.text_input("Cari produk", placeholder="Cari produk", label_visibility="collapsed", key="q")


def matches(names):
    return names.str.contains(q.strip(), case=False, regex=False) if q.strip() else pd.Series(True, index=names.index)


acc_m, acc_b = metrics["model"]["akurasi"], metrics["baseline"]["akurasi"]
diff = (acc_m - acc_b) * 100
st.write("")

# ================================================================== halaman: Ringkasan
if page == "Ringkasan":
    mm, bb = metrics["model"], metrics["baseline"]
    r1, r2, r3 = st.columns(3)
    r1.markdown(ring_card("Akurasi model", acc_m, f"{diff:+.1f} poin vs baseline", diff < 0,
                          f"Validasi silang 5 lipatan pada {len(X)} produk. Baseline persistence {acc_b:.1%}."),
                unsafe_allow_html=True)
    d2 = (mm["f1"] - bb["f1"]) * 100
    r2.markdown(ring_card("F1 kelas laris", mm["f1"], f"{d2:+.1f} poin vs baseline", d2 < 0,
                          f"Precision {mm['precision']:.2f}, recall {mm['recall']:.2f}. Baseline F1 {bb['f1']:.2f}."),
                unsafe_allow_html=True)
    d3 = (metrics["recall_tidak_laris"] - metrics["baseline_recall_tidak_laris"]) * 100
    r3.markdown(ring_card("Recall tidak laris", metrics["recall_tidak_laris"], f"{d3:+.1f} poin vs baseline", d3 < 0,
                          f"Porsi produk tidak laris yang berhasil dikenali. Baseline {metrics['baseline_recall_tidak_laris']:.2f}."),
                unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.75, 1])
    lab = y.rename("laris").reset_index().rename(columns={"index": "item_key"})
    tr = (d_year.merge(lab, on="item_key").groupby(["bulan", "laris"])["qty"].sum()
          .unstack(fill_value=0).reindex(range(1, 13), fill_value=0))
    zero = pd.Series(0, index=tr.index)

    with left:
        with st.container(key="panel_area"):
            t1, t2 = st.columns([2, 1])
            t1.markdown('<div class="ptitle">Qty per bulan</div>', unsafe_allow_html=True)
            t2.markdown(f'<div class="range">Jan – Des {year}</div>', unsafe_allow_html=True)
            tabs = st.tabs(["Semua", "Produk laris", "Produk tidak laris"])
            for i, (tb, series) in enumerate(zip(tabs, [monthly_qty, tr.get(1, zero), tr.get(0, zero)])):
                with tb:
                    vals = series.values
                    fig = go.Figure(go.Scatter(
                        x=MONTH_ID, y=vals, mode="lines+markers+text", text=[f"{v:,.0f}" for v in vals],
                        textposition="top center", textfont=dict(color=LIMET, size=11),
                        line=dict(color=LIME, width=1.8), marker=dict(color=LIME, size=7),
                        fill="tozeroy", fillcolor="rgba(154,196,0,.14)",
                        hovertemplate="%{x}<br>Qty %{y:,.0f}<extra></extra>"))
                    fig_layout(fig, 300)
                    fig.update_yaxes(range=[0, max(float(vals.max()), 1) * 1.22])
                    fig.update_xaxes(range=[-0.5, 11.5])
                    fig.add_vline(x=cutoff - 1.5, line_dash="dot", line_color=MUTED)
                    st.plotly_chart(fig, width="stretch", key=f"area_{i}")
            st.caption("Garis putus-putus memisahkan periode fitur dan periode label. Satuan DUS, BTL, dan DRM dijumlahkan.")

        st.write("")
        with st.container(key="panel_bar"):
            panel_head("Produk dengan Qty terbesar", "Periode fitur. Hijau: diprediksi laris. Abu-abu: diprediksi tidak laris.")
            tabs = st.tabs(["Semua", "Prediksi laris", "Prediksi tidak laris"])
            base_top = meta.assign(qty=X["total_qty"], prediksi=np.where(pred == 1, "Laris", "Tidak laris"))
            base_top = base_top[matches(base_top["produk"])]
            for i, (tb, flt) in enumerate(zip(tabs, [None, "Laris", "Tidak laris"])):
                with tb:
                    top = base_top if flt is None else base_top[base_top["prediksi"] == flt]
                    top = top.nlargest(12, "qty")
                    if top.empty:
                        st.info("Tidak ada produk yang cocok.")
                        continue
                    fig = go.Figure(go.Bar(
                        x=top["produk"].str.slice(0, 16), y=top["qty"],
                        marker_color=[LIME if p == "Laris" else DIM for p in top["prediksi"]],
                        customdata=np.stack([top["produk"], top["prediksi"]], axis=1),
                        hovertemplate="%{customdata[0]}<br>Qty %{y:,.0f}<br>%{customdata[1]}<extra></extra>"))
                    fig_layout(fig, 300)
                    fig.update_xaxes(tickangle=-40, gridcolor="rgba(0,0,0,0)")
                    fig.update_layout(bargap=0.35)
                    st.plotly_chart(fig, width="stretch", key=f"bar_{i}")

    with right:
        with st.container(key="panel_an"):
            panel_head("Analisis")
            if diff > 0.5:
                msg = f"Model unggul {diff:.1f} poin dari baseline."
            elif diff < -0.5:
                msg = (f"Baseline lebih akurat {abs(diff):.1f} poin. Aturan “yang laris tetap laris” sudah kuat, "
                       "jadi model belum memberi nilai tambah.")
            else:
                msg = "Model dan baseline hampir sama akurat."
            st.markdown(f'<div class="rtext">{msg}</div>', unsafe_allow_html=True)
            rows = "".join(
                f"<tr><td>{lbl}</td><td>{mm[k]:.3f}</td><td>{bb[k]:.3f}</td><td>{mm[k] - bb[k]:+.3f}</td></tr>"
                for lbl, k in [("Akurasi", "akurasi"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")])
            st.markdown(f'<table class="an"><tr><th>Metrik</th><th>Model</th><th>Baseline</th><th>Selisih</th></tr>{rows}</table>',
                        unsafe_allow_html=True)
        st.write("")
        with st.container(key="panel_radar"):
            panel_head("Profil metrik", "Decision Tree dibandingkan dengan baseline.")
            cats = ["Akurasi", "Precision", "Recall", "F1"]
            keys = ["akurasi", "precision", "recall", "f1"]
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=[bb[k] for k in keys] + [bb[keys[0]]], theta=cats + [cats[0]], name="Baseline",
                                          line=dict(color=MUTED, dash="dot", width=1.5)))
            fig.add_trace(go.Scatterpolar(r=[mm[k] for k in keys] + [mm[keys[0]]], theta=cats + [cats[0]], name="Decision Tree",
                                          fill="toself", fillcolor="rgba(154,196,0,.22)", line=dict(color=LIME, width=2)))
            fig_layout(fig, 360, legend=True)
            fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                         radialaxis=dict(range=[0, 1], tickvals=[.25, .5, .75, 1], gridcolor=LINE, linecolor=LINE,
                                                         tickfont=dict(size=10, color=MUTED)),
                                         angularaxis=dict(gridcolor=LINE, linecolor=LINE, tickfont=dict(color=TEXT, size=12))),
                              margin=dict(l=70, r=70, t=20, b=50), legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", font=dict(color=TEXT)))
            st.plotly_chart(fig, width="stretch", key="radar")

# ================================================================== halaman: Model
elif page == "Model":
    c5, c6 = st.columns([1.8, 1])
    with c5:
        with st.container(key="panel_tree"):
            panel_head("Pohon keputusan", "Daun hijau memprediksi laris, daun abu-abu memprediksi tidak laris.")
            figt, ax = plt.subplots(figsize=(11, 6.4))
            plot_tree(tree, feature_names=FEATURES, class_names=["tidak laris", "laris"], filled=True, rounded=True, fontsize=9, ax=ax)
            figt.patch.set_facecolor(PANEL)
            ax.set_facecolor(PANEL)
            for t in ax.texts:
                if isinstance(t, Annotation):
                    is_laris = "class = laris" in t.get_text()
                    patch = t.get_bbox_patch()
                    if patch is not None:
                        patch.set_facecolor("#D4EA74" if is_laris else "#E6E8DE")
                        patch.set_edgecolor(LINE)
                    t.set_color(TEXT)
                    if t.arrow_patch is not None:
                        t.arrow_patch.set_edgecolor(MUTED)
            st.pyplot(figt, width="stretch")
            plt.close(figt)
    with c6:
        with st.container(key="panel_cm"):
            panel_head("Confusion matrix", "Validasi silang 5 lipatan, per produk.")
            fig = go.Figure(go.Heatmap(z=cm[::-1], x=["Tidak laris", "Laris"], y=["Laris", "Tidak laris"],
                                       colorscale=[[0, BG], [1, LIME]], showscale=False,
                                       text=cm[::-1], texttemplate="%{text}", textfont=dict(size=22, family=FONT),
                                       xgap=3, ygap=3, hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>%{z} produk<extra></extra>"))
            fig_layout(fig, 250)
            fig.update_xaxes(title_text="Prediksi", gridcolor="rgba(0,0,0,0)")
            fig.update_yaxes(title_text="Aktual", gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", key="cm")
        st.write("")
        with st.container(key="panel_imp"):
            panel_head("Fitur paling berpengaruh", "Penurunan impuritas entropy pada pohon.")
            imp = pd.Series(tree.feature_importances_, index=FEATURES).sort_values()
            imp = imp[imp > 0]
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=LIME,
                                   hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
            fig_layout(fig, 250)
            fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", key="imp")

# ================================================================== halaman: Produk
elif page == "Produk":
    with st.container(key="panel_table"):
        panel_head("Hasil per produk", "Satu baris satu produk. Probabilitas berasal dari prediksi validasi silang.")
        flt = st.radio("Tampilkan", ["Semua", "Salah prediksi", "Prediksi laris", "Prediksi tidak laris"],
                       horizontal=True, label_visibility="collapsed", key="flt")
        view = {"Semua": result, "Salah prediksi": result[result["hasil"] == "Salah"],
                "Prediksi laris": result[result["prediksi"] == "Laris"],
                "Prediksi tidak laris": result[result["prediksi"] == "Tidak laris"]}[flt]
        view = view[matches(view["produk"])]
        if view.empty:
            st.info("Tidak ada produk yang cocok dengan filter dan pencarian ini.")
        else:
            st.dataframe(view, width="stretch", hide_index=True,
                         column_config={"prob_laris": st.column_config.ProgressColumn("prob_laris", min_value=0, max_value=1, format="%.2f")})
        b1, b2, _ = st.columns([1, 1, 3])
        b1.download_button("Unduh Excel", xlsx, file_name=f"hasil_c45_{year}.xlsx", key="dl_main",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        b2.download_button("Unduh CSV", result.to_csv(index=False).encode("utf-8"), file_name=f"hasil_c45_{year}.csv", mime="text/csv")

# ================================================================== halaman: Metode
else:
    with st.container(key="panel_method"):
        panel_head("Cara kerja")
        st.markdown(f"""
- **Satu baris satu produk.** Data transaksi diringkas per produk: total Qty, nilai penjualan, jumlah transaksi dan pelanggan, harga, diskon, jumlah bulan aktif, Qty dua bulan terakhir, variasi bulanan, dan kemiringan tren.
- **Pembagian waktu.** Fitur dari Jan–{MONTH_ID[cutoff - 2]}, label dari {MONTH_ID[cutoff - 1]}–Des. Produk disebut laris jika total Qty periode label sama dengan atau di atas median ({thr:,.0f} unit).
- **Model.** Decision Tree dengan kriteria entropy. Ini mirip C4.5, tetapi scikit-learn memakai CART, jadi bukan C4.5 asli (tanpa gain ratio dan pruning bawaan C4.5).
- **Evaluasi.** Validasi silang 5 lipatan pada tingkat produk, dibandingkan dengan baseline persistence: produk yang laris di periode fitur dianggap tetap laris.
- **Keterbatasan.** Jumlah produk kecil, sehingga selisih beberapa produk saja mengubah akurasi beberapa persen. Qty menjumlahkan satuan yang berbeda (DUS, BTL, DRM).
""")
        with st.expander("Aturan pohon dalam teks"):
            st.code(rules, language=None)
