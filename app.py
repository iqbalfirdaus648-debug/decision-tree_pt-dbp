"""Dashboard Produk Pelumas Terlaris - Decision Tree (entropy, gaya C4.5) - Streamlit"""
import io
import re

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

# ------------------------------------------------------------------ desain
BG, PANEL, LINE = "#0A0F17", "#0F1622", "#1D2838"
TEXT, MUTED = "#E8EDF5", "#8393AA"
AMBER, STEEL = "#FFB224", "#6F829E"
FONT = "Sora, system-ui, sans-serif"
MONTH_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&display=swap');

html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, label, button, input, textarea, p {
  font-family: Sora, system-ui, sans-serif;
}
span[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }

.stApp { background: %BG%; color: %TEXT%; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display: none !important; }
.block-container { padding: 1.4rem 2.4rem 4rem 2.4rem; max-width: 1480px; }

/* sidebar */
[data-testid="stSidebar"] { background: %PANEL%; border-right: 1px solid %LINE%; min-width: 300px; }
[data-testid="stSidebar"] > div:first-child { padding-top: 0.6rem; }
.sb-brand { display:flex; align-items:center; gap:.7rem; padding:.4rem 0 1.2rem 0; border-bottom:1px solid %LINE%; margin-bottom:1.2rem; }
.sb-mark { width:26px; height:26px; border:2px solid %AMBER%; border-radius:50% 50% 50% 4px; transform:rotate(-45deg); flex:none; }
.sb-name { font-weight:600; font-size:.95rem; letter-spacing:-.01em; }
.sb-sub { font-size:.72rem; color:%MUTED%; }
.sb-sec { font-size:.78rem; font-weight:600; color:%TEXT%; margin:1.5rem 0 .2rem 0; padding-top:1rem; border-top:1px solid %LINE%; }
.sb-sec.first { border-top:none; padding-top:0; margin-top:.2rem; }
.sb-note { font-size:.74rem; color:%MUTED%; line-height:1.55; margin-top:1.6rem; padding-top:1rem; border-top:1px solid %LINE%; }
[data-testid="stSidebar"] label p { font-size:.8rem; color:%MUTED%; }
[data-testid="stFileUploaderDropzone"] { background:%BG%; border:1px dashed %LINE%; border-radius:10px; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:%AMBER%; }

/* header */
.topbar { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; flex-wrap:wrap;
          padding-bottom:1.1rem; border-bottom:1px solid %LINE%; margin-bottom:1.6rem; }
.t1 { font-size:1.7rem; font-weight:600; letter-spacing:-.025em; line-height:1.1; }
.t2 { font-size:.85rem; color:%MUTED%; margin-top:.35rem; }
.chips { display:flex; gap:.45rem; flex-wrap:wrap; }
.chip { font-size:.74rem; padding:.28rem .7rem; border:1px solid %LINE%; border-radius:999px; color:%MUTED%; background:%PANEL%; }
.chip.live { color:%AMBER%; border-color:rgba(255,178,36,.4); }
.chip.live::before { content:""; display:inline-block; width:6px; height:6px; border-radius:50%; background:%AMBER%; margin-right:.45rem; vertical-align:middle; }

/* hero: model vs baseline */
.hero { display:grid; grid-template-columns: minmax(260px, 1fr) 1.6fr; gap:2.5rem; padding:1.8rem 2rem;
        background:%PANEL%; border:1px solid %LINE%; border-radius:14px; margin-bottom:1.2rem; }
.hero-num { font-size:5.2rem; font-weight:300; letter-spacing:-.05em; line-height:1; font-variant-numeric:tabular-nums; }
.hero-num span { font-size:2rem; color:%MUTED%; margin-left:.15rem; }
.hero-cap { font-size:.82rem; color:%MUTED%; margin-top:.8rem; max-width:30ch; line-height:1.5; }
.meter { margin-bottom:1.15rem; }
.meter-top { display:flex; justify-content:space-between; font-size:.82rem; margin-bottom:.4rem; }
.meter-top b { font-weight:600; font-variant-numeric:tabular-nums; }
.track { height:8px; background:%BG%; border-radius:4px; overflow:hidden; border:1px solid %LINE%; }
.fill { height:100%; border-radius:4px; }
.verdict { font-size:.86rem; line-height:1.55; padding-top:.9rem; border-top:1px solid %LINE%; color:%TEXT%; }

/* stat strip */
.strip { display:grid; grid-template-columns:repeat(4, 1fr); border:1px solid %LINE%; border-radius:14px; background:%PANEL%; margin-bottom:1.2rem; overflow:hidden; }
.cell { padding:1.1rem 1.4rem; border-right:1px solid %LINE%; }
.cell:last-child { border-right:none; }
.cell-k { font-size:.76rem; color:%MUTED%; }
.cell-v { font-size:1.75rem; font-weight:500; letter-spacing:-.03em; font-variant-numeric:tabular-nums; margin:.15rem 0; }
.cell-s { font-size:.74rem; color:%MUTED%; }
.split { display:flex; height:6px; border-radius:3px; overflow:hidden; margin-top:.55rem; background:%LINE%; }

/* panel */
div[class*="st-key-panel_"] { background:%PANEL%; border:1px solid %LINE%; border-radius:14px; padding:1.2rem 1.4rem; }
.ptitle { font-size:.92rem; font-weight:600; letter-spacing:-.01em; }
.psub { font-size:.76rem; color:%MUTED%; margin:.15rem 0 .6rem 0; }

/* kontrol */
.stButton > button, .stDownloadButton > button { background:transparent; color:%TEXT%; border:1px solid %LINE%; border-radius:8px; font-size:.82rem; }
.stDownloadButton > button:hover { border-color:%AMBER%; color:%AMBER%; }
[data-testid="stRadio"] label p { font-size:.82rem; }
a:focus-visible, button:focus-visible, input:focus-visible { outline:2px solid %AMBER%; outline-offset:2px; }

@media (max-width: 900px) {
  .hero { grid-template-columns:1fr; gap:1.4rem; padding:1.3rem; }
  .strip { grid-template-columns:1fr 1fr; }
  .cell:nth-child(2) { border-right:none; }
  .cell:nth-child(-n+2) { border-bottom:1px solid %LINE%; }
  .block-container { padding:1rem 1rem 3rem 1rem; }
  .hero-num { font-size:4rem; }
}
</style>
"""
for k, v in {"%BG%": BG, "%PANEL%": PANEL, "%LINE%": LINE, "%TEXT%": TEXT, "%MUTED%": MUTED, "%AMBER%": AMBER}.items():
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
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT)))
    return fig


def panel_head(title, sub=None):
    st.markdown(f'<div class="ptitle">{title}</div>' + (f'<div class="psub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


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
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="sb-mark"></div><div><div class="sb-name">Produk Terlaris</div>'
        '<div class="sb-sub">Prediksi permintaan pelumas</div></div></div>'
        '<div class="sb-sec first">Data</div>', unsafe_allow_html=True)
    upl = st.file_uploader("Berkas penjualan (.xlsx)", type=["xlsx"], label_visibility="collapsed")
    use_demo = st.toggle("Gunakan data demo sintetis", value=upl is None, disabled=upl is None)

    st.markdown('<div class="sb-sec">Periode</div>', unsafe_allow_html=True)
    cutoff = st.slider("Label dimulai dari bulan ke-", 6, 11, 9,
                       help="Fitur dari Jan sampai bulan sebelumnya. Label laris dari bulan ini sampai Des.")
    st.caption(f"Fitur: Jan–{MONTH_ID[cutoff - 2]}. Label: {MONTH_ID[cutoff - 1]}–Des.")

    st.markdown('<div class="sb-sec">Model</div>', unsafe_allow_html=True)
    max_depth = st.slider("Kedalaman maksimum pohon", 2, 6, 3)
    min_leaf = st.slider("Minimum sampel per daun", 1, 15, 5)

    st.markdown(
        '<div class="sb-note">Decision Tree dengan kriteria entropy, mirip C4.5. Skor dihitung dengan '
        'validasi silang 5 lipatan pada tingkat produk dan dibandingkan dengan baseline tanpa model.</div>',
        unsafe_allow_html=True)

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

# ------------------------------------------------------------------ header
st.markdown(
    f'<div class="topbar"><div><div class="t1">Produk pelumas terlaris</div>'
    f'<div class="t2">Prediksi penjualan {MONTH_ID[cutoff - 1]}–Des dari pola Jan–{MONTH_ID[cutoff - 2]} {year}</div></div>'
    f'<div class="chips"><span class="chip live">{"Data demo" if is_demo else "Data unggahan"}</span>'
    f'<span class="chip">Tahun {year}</span><span class="chip">Decision Tree, entropy</span></div></div>',
    unsafe_allow_html=True)

# ------------------------------------------------------------------ hero: model vs baseline
acc_m, acc_b = metrics["model"]["akurasi"], metrics["baseline"]["akurasi"]
diff = (acc_m - acc_b) * 100
if diff > 0.5:
    verdict = f"Model unggul {diff:.1f} poin persentase dari baseline. Pola selain total penjualan memberi tambahan informasi."
elif diff < -0.5:
    verdict = (f"Baseline lebih akurat {abs(diff):.1f} poin persentase. Aturan sederhana “yang laris tetap laris” "
               f"sudah cukup kuat, jadi model belum memberi nilai tambah.")
else:
    verdict = "Model dan baseline hampir sama akurat. Aturan sederhana sudah menangkap hampir semua pola."

st.markdown(f"""
<div class="hero">
  <div>
    <div class="hero-num">{acc_m * 100:.1f}<span>%</span></div>
    <div class="hero-cap">Akurasi Decision Tree pada validasi silang, dihitung dari {len(X)} produk.</div>
  </div>
  <div>
    <div class="meter"><div class="meter-top"><span>Decision Tree</span><b>{acc_m:.1%}</b></div>
      <div class="track"><div class="fill" style="width:{acc_m * 100:.1f}%; background:{AMBER}"></div></div></div>
    <div class="meter"><div class="meter-top"><span>Baseline persistence</span><b>{acc_b:.1%}</b></div>
      <div class="track"><div class="fill" style="width:{acc_b * 100:.1f}%; background:{STEEL}"></div></div></div>
    <div class="verdict">{verdict}</div>
  </div>
</div>""", unsafe_allow_html=True)

n_lar, n_tdk = int(y.sum()), int((1 - y).sum())
st.markdown(f"""
<div class="strip">
  <div class="cell"><div class="cell-k">Produk dianalisis</div><div class="cell-v">{len(X):,}</div>
    <div class="cell-s">{n_lar} laris dan {n_tdk} tidak laris</div>
    <div class="split"><div style="width:{n_lar / len(X) * 100:.1f}%; background:{AMBER}"></div></div></div>
  <div class="cell"><div class="cell-k">Baris transaksi</div><div class="cell-v">{len(data):,}</div>
    <div class="cell-s">{data['invoice'].nunique():,} invoice</div></div>
  <div class="cell"><div class="cell-k">F1 kelas laris</div><div class="cell-v">{metrics['model']['f1']:.2f}</div>
    <div class="cell-s">Baseline {metrics['baseline']['f1']:.2f}</div></div>
  <div class="cell"><div class="cell-k">Recall kelas tidak laris</div><div class="cell-v">{metrics['recall_tidak_laris']:.2f}</div>
    <div class="cell-s">{data['customer'].nunique():,} pelanggan</div></div>
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ baris grafik 1
d_year = data[data["date"].dt.year == year].copy()
d_year["bulan"] = d_year["date"].dt.month
monthly_qty = d_year.groupby("bulan")["qty"].sum().reindex(range(1, 13), fill_value=0)

c1, c2 = st.columns([1.5, 1])
with c1:
    with st.container(key="panel_monthly"):
        panel_head("Qty per bulan", "Abu-abu biru: periode fitur. Kuning: periode label. Satuan DUS, BTL, dan DRM dijumlahkan.")
        colors = [STEEL if m < cutoff else AMBER for m in monthly_qty.index]
        fig = go.Figure([go.Bar(x=MONTH_ID, y=monthly_qty.values, marker_color=colors, name="Qty"),
                         go.Scatter(x=MONTH_ID, y=monthly_qty.rolling(3, min_periods=1).mean().values, mode="lines",
                                    line=dict(color=TEXT, width=1.5, dash="dot"), name="Rata-rata 3 bulan")])
        st.plotly_chart(fig_layout(fig, 300, legend=True), width="stretch")
with c2:
    with st.container(key="panel_top"):
        panel_head("10 produk dengan Qty terbesar", f"Periode fitur, diwarnai menurut prediksi model.")
        top = meta.assign(qty=X["total_qty"], prediksi=np.where(pred == 1, "Laris", "Tidak laris")).nlargest(10, "qty")
        top["label"] = top["produk"].str.slice(0, 24)
        top = top.iloc[::-1]
        fig = go.Figure(go.Bar(x=top["qty"], y=top["label"], orientation="h",
                               marker_color=[AMBER if p == "Laris" else STEEL for p in top["prediksi"]],
                               customdata=top["prediksi"], hovertemplate="%{y}<br>Qty %{x:,.0f}<br>%{customdata}<extra></extra>"))
        fig_layout(fig, 300)
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ baris grafik 2
st.write("")
c3, c4 = st.columns([1.5, 1])
with c3:
    with st.container(key="panel_trend"):
        panel_head("Qty bulanan menurut label aktual", "Garis putus-putus memisahkan periode fitur dan periode label.")
        lab = y.rename("laris").reset_index().rename(columns={"index": "item_key"})
        dd = d_year.merge(lab, on="item_key")
        tr = dd.groupby(["bulan", "laris"])["qty"].sum().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
        zero = pd.Series(0, index=tr.index)
        fig = go.Figure()
        fig.add_scatter(x=MONTH_ID, y=tr.get(1, zero).values, name="Laris", line=dict(color=AMBER, width=3))
        fig.add_scatter(x=MONTH_ID, y=tr.get(0, zero).values, name="Tidak laris", line=dict(color=STEEL, width=3))
        fig.add_vline(x=cutoff - 1.5, line_dash="dot", line_color=MUTED)
        st.plotly_chart(fig_layout(fig, 300, legend=True), width="stretch")
with c4:
    with st.container(key="panel_cm"):
        panel_head("Confusion matrix", "Validasi silang 5 lipatan, per produk.")
        fig = go.Figure(go.Heatmap(z=cm[::-1], x=["Tidak laris", "Laris"], y=["Laris", "Tidak laris"],
                                   colorscale=[[0, BG], [1, AMBER]], showscale=False,
                                   text=cm[::-1], texttemplate="%{text}", textfont=dict(size=22, family=FONT),
                                   xgap=3, ygap=3, hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>%{z} produk<extra></extra>"))
        fig_layout(fig, 300)
        fig.update_xaxes(title_text="Prediksi", gridcolor="rgba(0,0,0,0)")
        fig.update_yaxes(title_text="Aktual", gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ pohon + importance
st.write("")
c5, c6 = st.columns([1.8, 1])
with c5:
    with st.container(key="panel_tree"):
        panel_head("Pohon keputusan", "Daun kuning memprediksi laris, daun abu-abu biru memprediksi tidak laris.")
        figt, ax = plt.subplots(figsize=(14, 5.6))
        plot_tree(tree, feature_names=FEATURES, class_names=["tidak laris", "laris"], filled=True, rounded=True, fontsize=8, ax=ax)
        figt.patch.set_facecolor(PANEL)
        ax.set_facecolor(PANEL)
        for t in ax.texts:
            if isinstance(t, Annotation):
                is_laris = "class = laris" in t.get_text()
                patch = t.get_bbox_patch()
                if patch is not None:
                    patch.set_facecolor(AMBER if is_laris else "#243349")
                    patch.set_edgecolor(LINE)
                t.set_color(BG if is_laris else TEXT)
                if t.arrow_patch is not None:
                    t.arrow_patch.set_edgecolor(MUTED)
        st.pyplot(figt, width="stretch")
        plt.close(figt)
with c6:
    with st.container(key="panel_imp"):
        panel_head("Fitur paling berpengaruh", "Penurunan impuritas entropy pada pohon.")
        imp = pd.Series(tree.feature_importances_, index=FEATURES).sort_values()
        imp = imp[imp > 0]
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=AMBER,
                               hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
        fig_layout(fig, 360)
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ tabel hasil + unduh
result = meta.reset_index(drop=True).copy()
result["aktual"] = np.where(y.values == 1, "Laris", "Tidak laris")
result["prediksi"] = np.where(pred == 1, "Laris", "Tidak laris")
result["prob_laris"] = proba.round(3)
result["hasil"] = np.where(result["aktual"] == result["prediksi"], "Benar", "Salah")
result = pd.concat([result, X.reset_index(drop=True).round(3)], axis=1)

st.write("")
with st.container(key="panel_table"):
    panel_head("Hasil per produk", "Satu baris satu produk. Probabilitas berasal dari prediksi validasi silang.")
    flt = st.radio("Tampilkan", ["Semua", "Salah prediksi", "Prediksi laris", "Prediksi tidak laris"],
                   horizontal=True, label_visibility="collapsed")
    view = {"Semua": result, "Salah prediksi": result[result["hasil"] == "Salah"],
            "Prediksi laris": result[result["prediksi"] == "Laris"],
            "Prediksi tidak laris": result[result["prediksi"] == "Tidak laris"]}[flt]
    if view.empty:
        st.info("Tidak ada produk pada filter ini.")
    else:
        st.dataframe(view, width="stretch", hide_index=True,
                     column_config={"prob_laris": st.column_config.ProgressColumn("prob_laris", min_value=0, max_value=1, format="%.2f")})

    monthly_df = pd.DataFrame({"bulan": MONTH_ID, "total_qty": monthly_qty.values})
    rules = export_text(tree, feature_names=FEATURES)
    xlsx = build_excel(result, metrics, cm, rules, monthly_df, dict(cutoff=cutoff, max_depth=max_depth, min_leaf=min_leaf), year, thr)
    b1, b2, _ = st.columns([1, 1, 3])
    b1.download_button("Unduh Excel", xlsx, file_name=f"hasil_c45_{year}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b2.download_button("Unduh CSV", result.to_csv(index=False).encode("utf-8"), file_name=f"hasil_c45_{year}.csv", mime="text/csv")

with st.expander("Aturan pohon dalam teks"):
    st.code(rules, language=None)
st.caption("Label dibentuk per produk dari total Qty periode label (median). Fitur hanya berasal dari periode sebelumnya, "
           "jadi ini uji prediksi, bukan klasifikasi pada data yang sama.")
