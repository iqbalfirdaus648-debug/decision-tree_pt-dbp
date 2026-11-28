"""Dashboard Produk Pelumas Terlaris (Decision Tree entropy / C4.5-style) - Streamlit"""
import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

st.set_page_config(page_title="Dashboard Produk Terlaris", page_icon="🛢️", layout="wide")

ORANGE, BLUE, LIGHT, GREY = "#F28C38", "#2F6BFF", "#BFD3FF", "#D9DCE3"
MONTH_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

st.markdown(f"""
<style>
.stApp {{ background:#eceef2; }}
div[class*="st-key-card_"] {{ background:#fff; border-radius:18px; padding:1rem 1.2rem; box-shadow:0 1px 3px rgba(0,0,0,.07); }}
.kpi-title {{ font-size:.82rem; color:#6b7280; margin:0 0 .2rem 0; }}
.kpi-value {{ font-size:2rem; font-weight:700; color:#111827; line-height:1.1; }}
.kpi-sub {{ font-size:.8rem; color:#6b7280; margin-top:.25rem; }}
.card-title {{ font-weight:600; color:#111827; margin-bottom:.3rem; }}
.block-container {{ padding-top:1.6rem; }}
</style>""", unsafe_allow_html=True)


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
    """Membaca file penjualan format 2024 (header baris 1) maupun format laporan 2025 (header di tengah, banyak sheet)."""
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

        # Ringkasan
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

        # Hasil per produk
        ws = write(result, "Hasil per Produk")
        ws.freeze_panes(1, 1); ws.autofilter(0, 0, len(result), len(result.columns) - 1)
        col = list(result.columns).index("hasil")
        ws.conditional_format(1, col, len(result), col, {"type": "text", "criteria": "containing", "value": "Benar", "format": good})
        ws.conditional_format(1, col, len(result), col, {"type": "text", "criteria": "containing", "value": "Salah", "format": bad})

        # Confusion matrix
        cmdf = pd.DataFrame(cm, index=["Aktual: tidak laris", "Aktual: laris"], columns=["Prediksi: tidak laris", "Prediksi: laris"])
        write(cmdf, "Confusion Matrix", index=True)

        # Aturan pohon
        write(pd.DataFrame({"aturan_pohon_keputusan": rules.splitlines()}), "Aturan Pohon")

        # Qty per bulan + grafik bawaan Excel
        ws = write(monthly, "Qty per Bulan")
        ch = wb.add_chart({"type": "column"})
        ch.add_series({"name": "Total Qty", "categories": ["Qty per Bulan", 1, 0, len(monthly), 0],
                       "values": ["Qty per Bulan", 1, 1, len(monthly), 1], "fill": {"color": BLUE}})
        ch.set_title({"name": "Total Qty per Bulan"}); ch.set_legend({"none": True}); ch.set_size({"width": 620, "height": 320})
        ws.insert_chart("D2", ch)
    return bio.getvalue()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Pengaturan")
upl = st.sidebar.file_uploader("Unggah data penjualan (.xlsx)", type=["xlsx"])
use_demo = st.sidebar.checkbox("Pakai data demo (sintetis)", value=upl is None, disabled=upl is None)
cutoff = st.sidebar.slider("Bulan awal periode label", 6, 11, 9,
                           help="Fitur dari Jan s/d bulan sebelumnya, label laris dari bulan ini s/d Des.")
max_depth = st.sidebar.slider("max_depth pohon", 2, 6, 3)
min_leaf = st.sidebar.slider("min_samples_leaf", 1, 15, 5)
st.sidebar.caption("Decision Tree dengan criterion='entropy' (gaya C4.5). Evaluasi memakai 5-fold CV pada level produk.")

try:
    data = make_demo_data() if (upl is None or use_demo) else read_any(upl)
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

X, y, thr, meta, year = build_dataset(data, cutoff)
if len(X) < 20 or y.value_counts().min() < 3:
    st.error("Data produk terlalu sedikit atau kelas terlalu timpang untuk dimodelkan.")
    st.stop()
tree, pred, proba, metrics, cm = run_model(X, y, max_depth, min_leaf)

# ------------------------------------------------------------------ header + KPI
st.title("Dashboard Prediksi Produk Pelumas Terlaris")
st.caption(f"Data {year} · fitur Jan–{MONTH_ID[cutoff - 2]} → label laris {MONTH_ID[cutoff - 1]}–Des · "
           + ("DATA DEMO (sintetis)" if (upl is None or use_demo) else "data unggahan"))


def kpi(col, key, title, value, sub):
    with col:
        with st.container(key=f"card_kpi_{key}"):
            st.markdown(f'<div class="kpi-title">{title}</div><div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div>',
                        unsafe_allow_html=True)


k = st.columns(4)
kpi(k[0], 1, "Produk dianalisis", f"{len(X):,}", f"{int(y.sum())} laris · {int((1 - y).sum())} tidak laris")
kpi(k[1], 2, "Baris transaksi", f"{len(data):,}", f"{data['invoice'].nunique():,} invoice · {data['customer'].nunique():,} pelanggan")
kpi(k[2], 3, "Akurasi model (CV)", f"{metrics['model']['akurasi']:.1%}",
    f"Baseline persistence: {metrics['baseline']['akurasi']:.1%}")
kpi(k[3], 4, "F1 kelas laris", f"{metrics['model']['f1']:.2f}",
    f"Recall tidak laris: {metrics['recall_tidak_laris']:.2f}")

# ------------------------------------------------------------------ baris 2: donut, bulanan, top produk
d_year = data[data["date"].dt.year == year].copy()
d_year["bulan"] = d_year["date"].dt.month
monthly_qty = d_year.groupby("bulan")["qty"].sum().reindex(range(1, 13), fill_value=0)

c1, c2, c3 = st.columns([1, 1.6, 1.3])
with c1:
    with st.container(key="card_donut"):
        st.markdown('<div class="card-title">Proporsi produk (label aktual)</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Pie(labels=["Laris", "Tidak laris"], values=[int(y.sum()), int((1 - y).sum())], hole=.68,
                               marker_colors=[ORANGE, GREY], textinfo="percent", sort=False))
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-.05),
                          annotations=[dict(text=f"<b>{len(X)}</b><br>produk", showarrow=False, font_size=18)])
        st.plotly_chart(fig, width="stretch")
with c2:
    with st.container(key="card_monthly"):
        st.markdown('<div class="card-title">Total Qty per bulan</div>', unsafe_allow_html=True)
        colors = [LIGHT if m < cutoff else BLUE for m in monthly_qty.index]
        fig = go.Figure([go.Bar(x=MONTH_ID, y=monthly_qty.values, marker_color=colors, name="Qty"),
                         go.Scatter(x=MONTH_ID, y=monthly_qty.rolling(3, min_periods=1).mean().values, mode="lines+markers",
                                    line=dict(color=BLUE, width=2), name="Rata-rata 3 bulan")])
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, plot_bgcolor="white",
                          yaxis=dict(gridcolor="#eee"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Biru muda = periode fitur · biru tua = periode label. Qty campuran satuan (DUS/BTL/DRM).")
with c3:
    with st.container(key="card_top"):
        st.markdown('<div class="card-title">10 produk teratas (periode fitur)</div>', unsafe_allow_html=True)
        top = meta.assign(qty=X["total_qty"], prediksi=np.where(pred == 1, "Laris", "Tidak laris")).nlargest(10, "qty")
        top["produk"] = top["produk"].str.slice(0, 26)
        fig = px.bar(top.iloc[::-1], x="qty", y="produk", orientation="h", color="prediksi",
                     color_discrete_map={"Laris": ORANGE, "Tidak laris": BLUE})
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, plot_bgcolor="white",
                          xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ baris 3: statistik + confusion matrix
c4, c5 = st.columns([2, 1])
with c4:
    with st.container(key="card_stat"):
        st.markdown('<div class="card-title">Tren Qty bulanan: produk laris vs tidak laris (label aktual)</div>', unsafe_allow_html=True)
        lab = y.rename("laris").reset_index().rename(columns={"index": "item_key"})
        dd = d_year.merge(lab, on="item_key")
        tr = dd.groupby(["bulan", "laris"])["qty"].sum().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
        fig = go.Figure()
        fig.add_scatter(x=MONTH_ID, y=tr.get(1, pd.Series(0, index=tr.index)).values, name="Laris", line=dict(color=BLUE, width=3))
        fig.add_scatter(x=MONTH_ID, y=tr.get(0, pd.Series(0, index=tr.index)).values, name="Tidak laris", line=dict(color=ORANGE, width=3))
        fig.add_vline(x=cutoff - 1.5, line_dash="dot", line_color="gray")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", yaxis=dict(gridcolor="#eee"),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")
with c5:
    with st.container(key="card_cm"):
        st.markdown('<div class="card-title">Confusion matrix (5-fold CV)</div>', unsafe_allow_html=True)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["Tidak laris", "Laris"], y=["Tidak laris", "Laris"],
                        labels=dict(x="Prediksi", y="Aktual"))
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ baris 4: pohon + importance
c6, c7 = st.columns([2, 1])
with c6:
    with st.container(key="card_tree"):
        st.markdown('<div class="card-title">Pohon keputusan</div>', unsafe_allow_html=True)
        figt, ax = plt.subplots(figsize=(14, 5.5))
        plot_tree(tree, feature_names=FEATURES, class_names=["tidak laris", "laris"], filled=True, rounded=True, fontsize=8, ax=ax)
        st.pyplot(figt, width="stretch")
with c7:
    with st.container(key="card_imp"):
        st.markdown('<div class="card-title">Fitur paling berpengaruh</div>', unsafe_allow_html=True)
        imp = pd.Series(tree.feature_importances_, index=FEATURES).sort_values()
        imp = imp[imp > 0]
        fig = px.bar(imp, orientation="h"); fig.update_traces(marker_color=BLUE)
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, plot_bgcolor="white",
                          xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ tabel hasil + unduh
result = meta.reset_index(drop=True).copy()
result["aktual"] = np.where(y.values == 1, "Laris", "Tidak laris")
result["prediksi"] = np.where(pred == 1, "Laris", "Tidak laris")
result["prob_laris"] = proba.round(3)
result["hasil"] = np.where(result["aktual"] == result["prediksi"], "Benar", "Salah")
result = pd.concat([result, X.reset_index(drop=True).round(3)], axis=1)

with st.container(key="card_table"):
    st.markdown('<div class="card-title">Hasil per produk</div>', unsafe_allow_html=True)
    flt = st.radio("Tampilkan", ["Semua", "Salah prediksi", "Prediksi laris", "Prediksi tidak laris"], horizontal=True)
    view = {"Semua": result, "Salah prediksi": result[result["hasil"] == "Salah"],
            "Prediksi laris": result[result["prediksi"] == "Laris"],
            "Prediksi tidak laris": result[result["prediksi"] == "Tidak laris"]}[flt]
    st.dataframe(view, width="stretch", hide_index=True,
                 column_config={"prob_laris": st.column_config.ProgressColumn("prob_laris", min_value=0, max_value=1, format="%.2f")})

    monthly_df = pd.DataFrame({"bulan": MONTH_ID, "total_qty": monthly_qty.values})
    rules = export_text(tree, feature_names=FEATURES)
    xlsx = build_excel(result, metrics, cm, rules, monthly_df, dict(cutoff=cutoff, max_depth=max_depth, min_leaf=min_leaf), year, thr)
    b1, b2, _ = st.columns([1, 1, 3])
    b1.download_button("⬇️ Unduh Excel lengkap", xlsx, file_name=f"hasil_c45_{year}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b2.download_button("⬇️ Unduh CSV", result.to_csv(index=False).encode("utf-8"), file_name=f"hasil_c45_{year}.csv", mime="text/csv")

with st.expander("Aturan pohon (teks)"):
    st.code(rules)
st.caption("Catatan: label dibentuk per produk dari total Qty periode label (median). Fitur hanya dari periode sebelumnya, "
           "sehingga ini uji prediksi, bukan sekadar klasifikasi data yang sama.")
