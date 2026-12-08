"""Dashboard & GUI Pengolahan Sinyal E-Nose (SPS Lanjut).
Mengikuti alur modul: Bab 1 Sinyal -> Bab 2 Konvolusi -> Bab 3 DFT/PSD/STFT
-> Bab 4 Filter Digital -> Bab 5 Fitur, PCA, Klasifikasi.
Jalankan: streamlit run app.py
"""
import sys

# Jalankan langsung: `python app.py` (atau klik dua kali / tombol Run di editor)
# akan otomatis membuka Streamlit di browser.
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        import os
        from streamlit.web import cli as stcli
        import socket

        def _free_port(start=8501, end=8600):
            for p in range(start, end):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    try:
                        s.bind(("0.0.0.0", p))
                        return p
                    except OSError:
                        continue
            return 0

        port = _free_port()
        if port != 8501:
            print(f"[info] Port 8501 sedang dipakai, dashboard dibuka di port {port}.")
        sys.argv = ["streamlit", "run", os.path.abspath(__file__), "--server.port", str(port)]
        sys.exit(stcli.main())

import glob
import io
import zipfile
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import signal
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import loaders

st.set_page_config(page_title="E-Nose Signal Processing", layout="wide", page_icon=None, initial_sidebar_state="expanded")
import ui
ui.inject()


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Memuat dataset...")
def _load_dataset(key, version):
    return loaders.all_datasets()[key]()


def load_dataset(key):
    # versi = waktu ubah loaders.py -> cache otomatis diperbarui saat loader diubah
    import importlib
    v = os.path.getmtime(loaders.__file__)
    if getattr(loaders, "_mtime", v) != v:
        importlib.reload(loaders)
    loaders._mtime = v
    return _load_dataset(key, v)


load_dataset.clear = lambda: _load_dataset.clear()


# ---------------------------------------------------------------- DSP helpers
def moving_average(x, M):
    return np.convolve(x, np.ones(M) / M, mode="same")


def gaussian_kernel(M, sigma):
    n = np.arange(M) - (M - 1) / 2
    h = np.exp(-0.5 * (n / sigma) ** 2)
    return h / h.sum()


def hampel(x, k=3, t=3.0):
    y = x.copy()
    n = len(x)
    flags = np.zeros(n, bool)
    for i in range(n):
        w = x[max(0, i - k): i + k + 1]
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med))
        if mad > 0 and abs(x[i] - med) > t * mad:
            y[i] = med
            flags[i] = True
    return y, flags


def extract_features(df, fs, SENSORS):
    """Fitur per kanal: baseline, puncak, respons relatif, luas, kemiringan maks."""
    feats = {}
    for c in SENSORS:
        x = df[c].to_numpy(float)
        b = x[: max(3, len(x) // 10)].mean()
        feats[f"{c}_max"] = x.max()
        feats[f"{c}_dR"] = x.max() - b
        feats[f"{c}_rel"] = (x.max() - b) / (abs(b) + 1e-9)
        feats[f"{c}_area"] = np.trapezoid(x - b, dx=1 / fs)
        feats[f"{c}_slope"] = np.max(np.diff(x)) * fs if len(x) > 1 else 0
        feats[f"{c}_mean"] = x.mean()
    return feats


def apply_filter(x, kind, fs, fc, order, numtaps, zero_phase):
    if kind == "Tanpa filter":
        return x
    if kind == "Moving Average":
        return moving_average(x, max(1, numtaps))
    if kind == "Median":
        k = numtaps if numtaps % 2 else numtaps + 1
        return signal.medfilt(x, k)
    if kind == "FIR (jendela Hamming)":
        b = signal.firwin(numtaps, fc, fs=fs, window="hamming")
        return signal.filtfilt(b, [1.0], x, padlen=min(len(x) - 1, 3 * numtaps)) if zero_phase else signal.lfilter(b, [1.0], x)
    if kind == "IIR Butterworth":
        b, a = signal.butter(order, fc, fs=fs)
        return signal.filtfilt(b, a, x, padlen=min(len(x) - 1, 3 * max(len(a), len(b)))) if zero_phase else signal.lfilter(b, a, x)
    return x


def process_recording(d, sens, fs, kind, fc, order, numtaps, zp, use_hampel, detr):
    """Terapkan rantai pemrosesan ke semua kanal sensor satu rekaman."""
    out = d.copy()
    for c in sens:
        v = d[c].to_numpy(float)
        if use_hampel:
            v, _ = hampel(v, k=3, t=3)
        try:
            v = apply_filter(v, kind, fs, fc, order, numtaps, zp)
        except Exception:
            pass
        if detr:
            v = signal.detrend(v, type="linear") + v[: max(3, len(v) // 10)].mean()
        out[c] = v
    return out


def fig_layout(fig, title, h=380, xt=None, yt=None):
    fig.update_layout(title=title, height=h, margin=dict(l=40, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=-0.2), template="plotly_white+enose")
    if xt:
        fig.update_xaxes(title=xt)
    if yt:
        fig.update_yaxes(title=yt)
    return fig


# ---------------------------------------------------------------- sidebar (GUI kontrol)
ui.sidebar_brand()
ui.side_label("Dataset")
ALL = loaders.all_datasets()
ds_key = st.sidebar.selectbox("Pilih datasheet / dataset", list(ALL),
                              index=list(ALL).index(st.session_state.pop("goto_ds")) if st.session_state.get("goto_ds") in ALL else 0)
try:
    DS = load_dataset(ds_key)
except Exception as e:
    st.sidebar.error(f"Gagal memuat: {e}")
    DS = {"recs": [], "fs": 1.0, "env": [], "desc": ""}
RECS = DS["recs"]
idx = pd.DataFrame([{"name": r["name"], "label": r["label"], "i": i} for i, r in enumerate(RECS)])
ui.side_label("Navigasi")
page = st.sidebar.radio("Bab / Menu", label_visibility="collapsed", options=[
    "Ringkasan",
    "1 · Sinyal Mentah",
    "2 · Konvolusi",
    "3 · DFT / PSD / STFT",
    "4 · Filter Digital",
    "5 · Fitur, PCA & Klasifikasi",
    "6 · Sebelum vs Sesudah",
    "Kelola Datasheet",
])
if page == "Kelola Datasheet":
    import manage
    manage.render(load_dataset)
    st.stop()
if not RECS:
    st.error("Dataset ini tidak berisi rekaman yang bisa dibaca. Periksa pengaturannya di menu Kelola Datasheet.")
    st.stop()
ui.side_label("Rekaman & kanal")
lab_sel = st.sidebar.selectbox("Kelas / label", sorted(idx.label.unique()))
reps = idx[idx.label == lab_sel]
rep_name = st.sidebar.selectbox("Rekaman", reps.name.tolist())
row = reps[reps.name == rep_name].iloc[0]
rec = RECS[int(row.i)]
df = rec["df"].copy()
ENV = [c for c in DS["env"] if c in df.columns]
ALL_SENSORS = [c for c in df.columns if c not in ENV]
SENSORS = st.sidebar.multiselect("Sensor yang dipakai", ALL_SENSORS, default=ALL_SENSORS, key=f"sens_{ds_key}",
                                 help="Hanya sensor terpilih yang ditampilkan, dihitung fiturnya, dan diekspor.")
if not SENSORS:
    st.sidebar.warning("Pilih minimal satu sensor.")
    SENSORS = ALL_SENSORS[:1]
fs = st.sidebar.number_input("Frekuensi sampling fs (Hz)", 0.0001, 100.0, float(DS["fs"]), format="%.4f")
df.insert(0, "time_s", np.arange(len(df)) / fs)
ch = st.sidebar.selectbox("Kanal sensor", SENSORS, index=min(4, len(SENSORS) - 1))
x = df[ch].to_numpy(float)
st.sidebar.caption(DS["desc"])

# ================================================================= PAGES
if page == "Ringkasan":
    ui.hero("Ringkasan", "Pengolahan Sinyal Electronic Nose", DS["desc"], [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"kanal: {ch}", f"fs: {fs:g} Hz"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah rekaman", len(idx))
    c2.metric("Jumlah kelas", idx.label.nunique())
    c3.metric("Kanal sensor", f"{len(SENSORS)} / {len(ALL_SENSORS)}")
    c4.metric("Sampel / rekaman", len(df))

    st.subheader(f"Rekaman {row['name']} — semua kanal")
    norm = st.toggle("Normalisasi (x − baseline)/baseline", value=False)
    fig = go.Figure()
    for c in SENSORS:
        y = df[c].to_numpy(float)
        if norm:
            b = y[: max(3, len(y) // 10)].mean()
            y = (y - b) / (abs(b) + 1e-9)
        fig.add_trace(go.Scatter(x=df.time_s, y=y, name=c))
    st.plotly_chart(fig_layout(fig, "", 420, "waktu (s)", "respons"))

    st.subheader("Profil tiap sensor")
    ncol = 4
    nrow = int(np.ceil(len(SENSORS) / ncol))
    sm = make_subplots(rows=nrow, cols=ncol, subplot_titles=SENSORS, vertical_spacing=min(0.18, 0.9 / nrow) if nrow > 1 else 0.1,
                       horizontal_spacing=0.06)
    for i, c in enumerate(SENSORS):
        y = df[c].to_numpy(float)
        sm.add_trace(go.Scatter(x=df.time_s, y=y, mode="lines", line=dict(width=1.6, color=ui.COLORWAY[i % len(ui.COLORWAY)]),
                                fill="tozeroy", fillcolor="rgba(42,127,143,0.06)", showlegend=False, name=c),
                     i // ncol + 1, i % ncol + 1)
        sm.update_yaxes(range=[y.min() - 0.1 * (np.ptp(y) + 1e-9), y.max() + 0.1 * (np.ptp(y) + 1e-9)], row=i // ncol + 1, col=i % ncol + 1)
    sm.update_annotations(font=dict(size=12, color=ui.INK))
    sm.update_xaxes(showticklabels=False)
    st.plotly_chart(fig_layout(sm, "", 170 * nrow + 40))

    colA, colB = st.columns(2)
    with colA:
        st.subheader("Statistik kanal")
        st.dataframe(df[SENSORS].describe().T.round(2), width="stretch")
    with colB:
        st.subheader("Rata-rata respons puncak per komposisi")
        allf = []
        for r in RECS:
            d = r["df"]
            allf.append({"label": r["label"], **{c: d[c].max() - d[c].iloc[: max(3, len(d) // 10)].mean() for c in SENSORS if c in d}})
        m = pd.DataFrame(allf).groupby("label").mean()
        hm = go.Figure(go.Heatmap(z=m.values, x=m.columns, y=m.index, colorscale="Blues"))
        st.plotly_chart(fig_layout(hm, "ΔR (puncak − baseline)", 360))

elif page.startswith("1"):
    ui.hero("Bab 1", "E-Nose sebagai Sistem Pengolahan Sinyal", "Lihat sinyal mentah, kuantisasi, dan kondisi lingkungan.", [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"kanal: {ch}", f"fs: {fs:g} Hz"])
    st.latex(r"y[n] = (c * h)[n] + d[n] + s[n] + v[n]")
    st.caption("c: konsentrasi, h: respons impuls sensor, d: drift, s: spike/outlier, v: derau")
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"{ch} – sinyal", "Suhu & Kelembapan" if ENV else "Histogram amplitudo"])
    fig.add_trace(go.Scatter(x=df.time_s, y=x, name=ch, mode="lines+markers" if len(x) < 400 else "lines"), 1, 1)
    for c in ENV:
        fig.add_trace(go.Scatter(x=df.time_s, y=df[c], name=c), 1, 2)
    if not ENV:
        fig.add_trace(go.Histogram(x=x, name="histogram"), 1, 2)
    st.plotly_chart(fig_layout(fig, "", 400))
    c1, c2, c3, c4 = st.columns(4)
    d = np.diff(x)
    c1.metric("Nilai unik", len(np.unique(x)))
    c2.metric("Langkah kuantisasi", f"{np.min(np.abs(d[d != 0])) if np.any(d != 0) else 0:.3g}")
    c3.metric("% sampel berulang (hold)", f"{100 * np.mean(d == 0):.1f}%")
    c4.metric("Durasi", f"{len(x) / fs:.0f} s")
    st.subheader("Tabel data")
    st.dataframe(df, width="stretch", height=300)
    st.download_button("Unduh CSV (dengan fs)", f"# dataset={ds_key}; name={row['name']}; fs={fs}\n" + df.to_csv(index=False),
                       file_name=f"{row['name']}.csv".replace("/", "_"))

elif page.startswith("2"):
    ui.hero("Bab 2", "Konvolusi Lanjut", "Kernel penghalus, turunan, dan model sensor y = x∗h.", [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"kanal: {ch}", f"fs: {fs:g} Hz"])
    c1, c2, c3 = st.columns(3)
    kernel = c1.selectbox("Kernel penghalus", ["Moving Average", "Gaussian", "Eksponensial (orde-1)"])
    M = c2.slider("Panjang kernel M", 3, 31, 7, 2)
    sigma = c3.slider("σ Gaussian / τ eksponensial (sampel)", 0.5, 10.0, 2.0, 0.5)
    if kernel == "Moving Average":
        h = np.ones(M) / M
    elif kernel == "Gaussian":
        h = gaussian_kernel(M, sigma)
    else:
        h = np.exp(-np.arange(M) / sigma); h /= h.sum()
    y = np.convolve(x, h, mode="same")
    deriv = np.convolve(y, np.array([1, 0, -1]) * fs / 2, mode="same")
    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]],
                        subplot_titles=["Sinyal vs hasil konvolusi y = x ∗ h", "Kernel h[n]", "Turunan dy/dt (kernel beda pusat)"])
    fig.add_trace(go.Scatter(x=df.time_s, y=x, name="mentah", line=dict(color="lightgray")), 1, 1)
    fig.add_trace(go.Scatter(x=df.time_s, y=y, name="dihaluskan"), 1, 1)
    fig.add_trace(go.Bar(y=h, name="h[n]"), 2, 1)
    fig.add_trace(go.Scatter(x=df.time_s[1:-1], y=deriv[1:-1], name="dy/dt"), 2, 2)
    st.plotly_chart(fig_layout(fig, "", 650))
    st.info(f"Kernel lebih panjang ⇒ derau berkurang tetapi tepi langkah melebar. "
            f"Std residu (x − y): {np.std(x - y):.3f} · Kemiringan maks: {np.nanmax(deriv):.3f} unit/s")
    out = pd.DataFrame({"time_s": df.time_s, f"{ch}_mentah": x, f"{ch}_konvolusi": y, f"{ch}_turunan": deriv})
    st.download_button("Unduh hasil konvolusi (CSV)", out.to_csv(index=False),
                       file_name=f"konvolusi_{row['name']}_{ch}.csv".replace("/", "_"))

    st.subheader("Dekonvolusi: memperkirakan c dari y = c ∗ h")
    st.caption("Sensor dimodelkan sebagai sistem orde-1, h[n] = (1/τ)·exp(−n/τ). Dekonvolusi Wiener di domain frekuensi: "
               "Ĉ(f) = Y(f)·H*(f) / (|H(f)|² + λ). λ kecil = lebih tajam tetapi derau ikut diperkuat.")
    d1, d2, d3 = st.columns(3)
    tau_s = d1.slider("Konstanta waktu sensor τ (detik)", float(1 / fs), float(len(x) / fs / 3), float(min(10 / fs, len(x) / fs / 6)),
                      float(1 / fs), format="%.1f")
    lam_exp = d2.slider("Regularisasi λ (log10)", -4.0, 1.0, -2.0, 0.25)
    base_sub = d3.checkbox("Kurangi baseline dulu", True)
    yb = x - x[: max(3, len(x) // 10)].mean() if base_sub else x.copy()
    tau_n = tau_s * fs
    Lh = int(min(len(x), max(8, 6 * tau_n)))
    hk = np.exp(-np.arange(Lh) / tau_n); hk /= hk.sum()
    nfft_d = int(2 ** np.ceil(np.log2(len(x) + Lh)))
    Yf, Hf = np.fft.rfft(yb, nfft_d), np.fft.rfft(hk, nfft_d)
    lam = 10 ** lam_exp
    c_hat = np.fft.irfft(Yf * np.conj(Hf) / (np.abs(Hf) ** 2 + lam), nfft_d)[: len(x)]
    y_rec = np.convolve(c_hat, hk)[: len(x)]
    fd = make_subplots(rows=1, cols=2, subplot_titles=["Sinyal sensor y vs perkiraan input ĉ", "Cek model: y vs ĉ ∗ h"])
    fd.add_trace(go.Scatter(x=df.time_s, y=yb, name="y (terukur)", line=dict(color="#9aa5b8")), 1, 1)
    fd.add_trace(go.Scatter(x=df.time_s, y=c_hat, name="ĉ (dekonvolusi)"), 1, 1)
    fd.add_trace(go.Scatter(x=df.time_s, y=yb, name="y", line=dict(color="#9aa5b8"), showlegend=False), 1, 2)
    fd.add_trace(go.Scatter(x=df.time_s, y=y_rec, name="ĉ ∗ h", line=dict(dash="dash")), 1, 2)
    fd.update_xaxes(title="waktu (s)")
    st.plotly_chart(fig_layout(fd, "", 400))
    m1, m2, m3 = st.columns(3)
    t10 = lambda v: df.time_s[np.argmax(v >= v.min() + 0.9 * np.ptp(v))] if np.ptp(v) > 0 else 0
    m1.metric("Waktu naik 90% — y", f"{t10(yb):.0f} s")
    m2.metric("Waktu naik 90% — ĉ", f"{t10(c_hat):.0f} s")
    m3.metric("Galat rekonstruksi (RMSE)", f"{np.sqrt(np.mean((y_rec - yb) ** 2)):.3f}")
    st.download_button("Unduh hasil dekonvolusi (CSV)",
                       pd.DataFrame({"time_s": df.time_s, "y": yb, "c_hat": c_hat, "c_hat_conv_h": y_rec}).to_csv(index=False),
                       file_name=f"dekonvolusi_{row['name']}_{ch}.csv".replace("/", "_"))

elif page.startswith("3"):
    ui.hero("Bab 3", "DFT Lanjut: FFT, Jendela, PSD, STFT", "Analisis isi frekuensi dan perubahan spektrum terhadap waktu.", [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"kanal: {ch}", f"fs: {fs:g} Hz"])
    c1, c2, c3, c4 = st.columns(4)
    win = c1.selectbox("Jendela", ["boxcar", "hann", "hamming", "blackman"], index=1)
    nfft_mul = c2.select_slider("Zero padding (× N)", [1, 2, 4, 8], 4)
    seg = c3.slider("Segmen Welch / STFT (sampel)", 8, max(8, len(x)), min(32, len(x)), 2)
    detrend = c4.checkbox("Hapus rata-rata (DC)", True)
    xx = x - x.mean() if detrend else x
    N = len(xx)
    w = signal.get_window(win, N)
    nfft = int(2 ** np.ceil(np.log2(N * nfft_mul)))
    X = np.fft.rfft(xx * w, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    fw, Pw = signal.welch(xx, fs=fs, window=win, nperseg=seg)
    fp, Pp = signal.periodogram(xx, fs=fs, window=win)
    fig = make_subplots(rows=1, cols=2, subplot_titles=[f"|X(f)| (FFT, N={N}, NFFT={nfft})", "PSD: periodogram vs Welch"])
    fig.add_trace(go.Scatter(x=f, y=20 * np.log10(np.abs(X) + 1e-12), name="|X| dB"), 1, 1)
    fig.add_trace(go.Scatter(x=fp[1:], y=Pp[1:], name="periodogram", line=dict(color="lightgray")), 1, 2)
    fig.add_trace(go.Scatter(x=fw[1:], y=Pw[1:], name="Welch"), 1, 2)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_xaxes(title="frekuensi (Hz)")
    st.plotly_chart(fig_layout(fig, "", 400))
    c1, c2, c3 = st.columns(3)
    c1.metric("Resolusi Δf = fs/N", f"{fs / N:.4f} Hz")
    c2.metric("Frekuensi Nyquist", f"{fs / 2:.3f} Hz")
    c3.metric("Frekuensi dominan (Welch, non-DC)", f"{fw[1:][np.argmax(Pw[1:])]:.4f} Hz")
    st.subheader("STFT / Spektrogram")
    ov = st.slider("Overlap (%)", 0, 90, 75, 5)
    fs_, ts_, Z = signal.stft(xx, fs=fs, window=win, nperseg=seg, noverlap=int(seg * ov / 100))
    sp = go.Figure(go.Heatmap(x=ts_, y=fs_, z=20 * np.log10(np.abs(Z) + 1e-9), colorscale="Viridis", colorbar=dict(title="dB")))
    st.plotly_chart(fig_layout(sp, "", 380, "waktu (s)", "frekuensi (Hz)"))

elif page.startswith("4"):
    ui.hero("Bab 4", "Filter Digital Lanjut", "FIR, IIR Butterworth, median, Hampel, dan koreksi drift.", [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"kanal: {ch}", f"fs: {fs:g} Hz"])
    c1, c2, c3, c4, c5 = st.columns(5)
    kind = c1.selectbox("Jenis filter", ["IIR Butterworth", "FIR (jendela Hamming)", "Moving Average", "Median", "Tanpa filter"])
    fc = c2.slider("fc (Hz)", float(fs / 200), float(fs / 2 * 0.95), float(fs / 10), float(fs / 200), format="%.4f")
    order = c3.slider("Orde Butterworth", 1, 8, 4)
    numtaps = c4.slider("Taps FIR / panjang MA / median", 3, 41, 11, 2)
    zp = c5.checkbox("Fasa nol (filtfilt)", True)

    st.markdown("**Injeksi gangguan (untuk uji filter)**")
    g1, g2, g3 = st.columns(3)
    nspk = g1.slider("Jumlah spike", 0, 10, 0)
    noise = g2.slider("Derau putih (σ)", 0.0, float(np.std(x) + 1), 0.0)
    drift = g3.slider("Drift linear (unit total)", 0.0, float(np.ptp(x) + 1), 0.0)
    rng = np.random.default_rng(0)
    xn = x + rng.normal(0, noise, len(x)) + np.linspace(0, drift, len(x))
    if nspk:
        pos = rng.choice(len(x), nspk, replace=False)
        xn[pos] += np.ptp(x) * 0.8 * rng.choice([-1, 1], nspk)
    use_hampel = st.checkbox("Pra-proses Hampel (hapus outlier)")
    xin = xn
    if use_hampel:
        xin, flags = hampel(xn, k=3, t=3)
        st.caption(f"Hampel menandai {flags.sum()} sampel sebagai outlier")
    try:
        y = apply_filter(xin, kind, fs, fc, order, numtaps, zp)
    except Exception as e:  # sinyal terlalu pendek, dsb.
        st.error(f"Filter gagal: {e}"); y = xin
    detr = st.checkbox("Koreksi drift (detrend linear) setelah filter")
    if detr:
        y = signal.detrend(y, type="linear") + y[: max(3, len(y) // 10)].mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.time_s, y=xn, name="masukan (+gangguan)", line=dict(color="lightgray")))
    fig.add_trace(go.Scatter(x=df.time_s, y=y, name=f"keluaran {kind}"))
    st.plotly_chart(fig_layout(fig, f"Domain waktu — {ch}", 380, "waktu (s)"))

    # respons frekuensi
    if kind in ("IIR Butterworth", "FIR (jendela Hamming)", "Moving Average"):
        if kind == "IIR Butterworth":
            b, a = signal.butter(order, fc, fs=fs)
        elif kind == "FIR (jendela Hamming)":
            b, a = signal.firwin(numtaps, fc, fs=fs, window="hamming"), [1.0]
        else:
            b, a = np.ones(numtaps) / numtaps, [1.0]
        wf, H = signal.freqz(b, a, worN=1024, fs=fs)
        fr = make_subplots(rows=1, cols=3, subplot_titles=["Magnitudo (dB)", "Fasa (rad)", "Pole-Zero"])
        fr.add_trace(go.Scatter(x=wf, y=20 * np.log10(np.abs(H) + 1e-12), name="|H|"), 1, 1)
        fr.add_trace(go.Scatter(x=wf, y=np.unwrap(np.angle(H)), name="∠H"), 1, 2)
        z, p, _ = signal.tf2zpk(b, a)
        t = np.linspace(0, 2 * np.pi, 200)
        fr.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), line=dict(color="gray", dash="dot"), name="lingkar satuan"), 1, 3)
        fr.add_trace(go.Scatter(x=z.real, y=z.imag, mode="markers", marker=dict(symbol="circle-open", size=10), name="zero"), 1, 3)
        if len(p):
            fr.add_trace(go.Scatter(x=p.real, y=p.imag, mode="markers", marker=dict(symbol="x", size=10), name="pole"), 1, 3)
        fr.update_yaxes(range=[-80, 5], row=1, col=1)
        fr.update_xaxes(scaleanchor="y3", row=1, col=3)
        st.plotly_chart(fig_layout(fr, "Respons frekuensi filter", 380))
        stable = np.all(np.abs(p) < 1) if len(p) else True
        st.caption(f"Koefisien b: {len(b)}, a: {len(a)} · Stabil: {'ya' if stable else 'tidak'}")
    st.subheader("Domain frekuensi: sebelum vs sesudah filter")
    nps = int(min(len(xn), max(16, len(xn) // 4)))
    f0, P0 = signal.welch(xn - xn.mean(), fs=fs, nperseg=nps)
    f1, P1 = signal.welch(y - np.mean(y), fs=fs, nperseg=nps)
    pf = go.Figure()
    pf.add_trace(go.Scatter(x=f0[1:], y=P0[1:], name="masukan", line=dict(color="#9aa5b8")))
    pf.add_trace(go.Scatter(x=f1[1:], y=P1[1:], name="keluaran"))
    if kind in ("IIR Butterworth", "FIR (jendela Hamming)"):
        pf.add_vline(x=fc, line=dict(color=ui.ACCENT, dash="dot"), annotation_text=f"fc = {fc:g} Hz")
    pf.update_yaxes(type="log")
    st.plotly_chart(fig_layout(pf, "PSD Welch", 360, "frekuensi (Hz)", "PSD"))
    band = f0 > (fc if kind in ("IIR Butterworth", "FIR (jendela Hamming)") else fs / 10)
    p_in, p_out = np.trapezoid(P0[band], f0[band]) if band.sum() > 1 else 0, np.trapezoid(P1[band], f1[band]) if band.sum() > 1 else 0
    st.caption(f"Daya di atas frekuensi potong turun {10 * np.log10((p_in + 1e-30) / (p_out + 1e-30)):.1f} dB.")

    c1, c2 = st.columns(2)
    c1.metric("RMSE terhadap sinyal asli", f"{np.sqrt(np.mean((y - x) ** 2)):.3f}")
    c2.metric("Puncak asli → terfilter (s)", f"{df.time_s[np.argmax(x)]:.0f} → {df.time_s[np.argmax(y)]:.0f}")

    st.divider()
    st.subheader("Unduh data hasil pemrosesan")
    st.caption(f"Rantai: {'Hampel → ' if use_hampel else ''}{kind}"
               f"{' (filtfilt)' if zp and kind in ('IIR Butterworth', 'FIR (jendela Hamming)') else ''}"
               f"{' → detrend' if detr else ''}. Gangguan buatan (spike/derau/drift) tidak ikut diterapkan.")
    params = (fs, kind, fc, order, numtaps, zp, use_hampel, detr)
    d1 = process_recording(rec["df"][SENSORS + ENV], SENSORS, *params)
    d1.insert(0, "time_s", np.arange(len(d1)) / fs)
    k1, k2 = st.columns(2)
    k1.download_button("Unduh rekaman ini (CSV)", d1.to_csv(index=False),
                       file_name=f"filtered_{row['name']}.csv".replace("/", "_"))
    if k2.button(f"Proses semua {len(RECS)} rekaman (ZIP)"):
        buf = io.BytesIO()
        prog = st.progress(0.0, "Memproses...")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            info = [f"dataset={ds_key}", f"fs={fs}", f"filter={kind}", f"fc={fc}", f"orde={order}",
                    f"taps={numtaps}", f"filtfilt={zp}", f"hampel={use_hampel}", f"detrend={detr}"]
            z.writestr("parameter.txt", "\n".join(info))
            idx_rows = []
            for i, r in enumerate(RECS):
                sens = [c for c in SENSORS if c in r["df"].columns]
                d = process_recording(r["df"][sens + [c for c in ENV if c in r["df"]]], sens, *params)
                d.insert(0, "time_s", np.arange(len(d)) / fs)
                fn = f"{r['label']}/{r['name']}.csv".replace("\\", "_")
                z.writestr(fn, d.to_csv(index=False))
                idx_rows.append({"file": fn, "label": r["label"]})
                prog.progress((i + 1) / len(RECS))
            z.writestr("index.csv", pd.DataFrame(idx_rows).to_csv(index=False))
        st.session_state["zip_out"] = (ds_key, buf.getvalue(), f"processed_{ds_key.replace('Custom: ', '').split()[0]}.zip")
    if st.session_state.get("zip_out", (None,))[0] == ds_key:
        _, data, fn = st.session_state["zip_out"]
        st.download_button(f"Unduh {fn} ({len(data) / 1e6:.1f} MB)", data, file_name=fn, mime="application/zip", type="primary")

elif page.startswith("5"):
    ui.hero("Bab 5", "Dari Sinyal ke Keputusan", "Ekstraksi fitur, PCA, silhouette, dan klasifikasi.", [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"kanal: {ch}", f"fs: {fs:g} Hz"])
    c1, c2, c3 = st.columns(3)
    pre = c1.selectbox("Pra-pemrosesan sebelum ekstraksi fitur", ["Mentah", "Butterworth filtfilt", "Median"])
    model_name = c2.selectbox("Klasifikator", ["k-NN", "LDA"])
    k = c3.slider("k (k-NN)", 1, 15, 5)

    @st.cache_data(show_spinner="Ekstraksi fitur semua rekaman...")
    def feature_table(ds_key, pre, fs, sel_sens, ver=0):
        D = load_dataset(ds_key)
        env = D["env"]
        rows = []
        for r in D["recs"]:
            d = r["df"].copy()
            sens = [c for c in sel_sens if c in d.columns]
            for c in sens:
                v = d[c].to_numpy(float)
                if pre == "Butterworth filtfilt" and len(v) > 15:
                    b, a = signal.butter(2, fs / 10, fs=fs)
                    v = signal.filtfilt(b, a, v)
                elif pre == "Median":
                    v = signal.medfilt(v, 5)
                d[c] = v
            meta = {f"meta_{k}": v for k, v in (r.get("meta") or {}).items()}
            rows.append({"name": r["name"], "label": r["label"], **meta, **extract_features(d, fs, sens)})
        return pd.DataFrame(rows)

    F = feature_table(ds_key, pre, fs, tuple(SENSORS), os.path.getmtime(loaders.__file__))
    meta_cols = [c for c in F.columns if c.startswith("meta_")]
    feat_cols = [c for c in F.columns if c not in ("name", "label") and c not in meta_cols]
    groups = sorted({c.rsplit("_", 1)[1] for c in feat_cols})
    sel = st.multiselect("Jenis fitur yang dipakai", groups, default=groups)
    use = [c for c in feat_cols if c.rsplit("_", 1)[1] in sel] or feat_cols
    Xf = StandardScaler().fit_transform(F[use].replace([np.inf, -np.inf], 0).fillna(0))
    yl = F.label.to_numpy()
    Xraw = F[use].replace([np.inf, -np.inf], 0).fillna(0)
    tab_cls, tab_reg, tab_drift = st.tabs(["PCA & klasifikasi", "Regresi konsentrasi", "Drift antar-batch"])

    with tab_cls:
        pca = PCA(n_components=min(5, Xf.shape[1])).fit(Xf)
        Z = pca.transform(Xf)
        nlab = len(set(yl))
        sil = silhouette_score(Xf, yl) if 2 <= nlab < len(yl) else float('nan')
        colA, colB = st.columns([3, 2])
        with colA:
            sc = go.Figure()
            for lab in sorted(set(yl)):
                m = yl == lab
                sc.add_trace(go.Scatter(x=Z[m, 0], y=Z[m, 1], mode="markers", name=f"{lab}", text=F.name[m]))
            st.plotly_chart(fig_layout(sc, f"PCA fitur ({len(F)} rekaman)", 450,
                                       f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                                       f"PC2 ({pca.explained_variance_ratio_[1]:.1%})"), width="stretch")
        with colB:
            ev = go.Figure(go.Bar(x=[f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
                                  y=np.cumsum(pca.explained_variance_ratio_)))
            st.plotly_chart(fig_layout(ev, "Varians kumulatif", 250))
            st.metric("Koefisien silhouette (label komposisi)", f"{sil:.3f}")

        min_cls = pd.Series(yl).value_counts().min()
        if nlab < 2 or min_cls < 2:
            st.warning("Dataset ini tidak punya ≥2 rekaman per kelas, jadi klasifikasi tidak bisa divalidasi. PCA tetap ditampilkan.")
        else:
            nf = int(min(5, min_cls))
            cv = StratifiedKFold(nf, shuffle=True, random_state=0)
            clf = KNeighborsClassifier(min(k, int(len(yl) * (nf - 1) / nf) - 1)) if model_name == "k-NN" else LinearDiscriminantAnalysis()
            pipe = make_pipeline(StandardScaler(), clf)
            pred = cross_val_predict(pipe, Xraw, yl, cv=cv)
            acc = np.mean(pred == yl)
            labs = sorted(set(yl))
            cm = confusion_matrix(yl, pred, labels=labs)
            st.metric(f"Akurasi validasi silang {nf}-fold ({model_name})", f"{acc:.1%}")
            cmf = go.Figure(go.Heatmap(z=cm, x=labs, y=labs, colorscale="Blues", text=cm, texttemplate="%{text}"))
            cmf.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_layout(cmf, "Matriks konfusi", 420, "prediksi", "aktual"))
    with tab_reg:
        num_meta = [c for c in meta_cols if pd.api.types.is_numeric_dtype(F[c]) and F[c].nunique() > 2]
        targets = {c.replace("meta_", ""): F[c] for c in num_meta}
        if not targets:
            st.info("Dataset ini tidak punya nilai konsentrasi numerik, jadi regresi tidak tersedia.")
        else:
            r1, r2, r3 = st.columns(3)
            tname = r1.selectbox("Target", list(targets))
            reg_name = r2.selectbox("Model regresi", ["PLS", "Ridge", "k-NN regresi"])
            ncomp = r3.slider("Komponen PLS / alpha Ridge / k", 1, 15, 5)
            yt = targets[tname].astype(float).to_numpy()
            ok = np.isfinite(yt)
            from sklearn.cross_decomposition import PLSRegression
            from sklearn.linear_model import Ridge
            from sklearn.neighbors import KNeighborsRegressor
            from sklearn.model_selection import KFold
            from sklearn.metrics import r2_score, mean_absolute_error
            if reg_name == "PLS":
                reg = PLSRegression(n_components=min(ncomp, Xraw.shape[1]))
            elif reg_name == "Ridge":
                reg = Ridge(alpha=float(ncomp))
            else:
                reg = KNeighborsRegressor(n_neighbors=ncomp)
            pr = np.ravel(cross_val_predict(make_pipeline(StandardScaler(), reg), Xraw[ok], yt[ok],
                                            cv=KFold(5, shuffle=True, random_state=0)))
            ya = yt[ok]
            rmse = np.sqrt(np.mean((pr - ya) ** 2))
            q1, q2, q3 = st.columns(3)
            q1.metric("RMSE (5-fold)", f"{rmse:.3g}")
            q2.metric("R²", f"{r2_score(ya, pr):.3f}")
            q3.metric("MAE", f"{mean_absolute_error(ya, pr):.3g}")
            rf = go.Figure()
            rf.add_trace(go.Scatter(x=ya, y=pr, mode="markers", text=F.name[ok], marker=dict(size=7, opacity=0.7), name="rekaman"))
            lo, hi = float(np.nanmin(ya)), float(np.nanmax(ya))
            rf.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="#5c677d"), name="ideal"))
            st.plotly_chart(fig_layout(rf, f"Prediksi vs aktual — {tname}", 460, "aktual", "prediksi"))
            st.download_button("Unduh hasil regresi (CSV)",
                               pd.DataFrame({"name": F.name[ok], "aktual": ya, "prediksi": pr}).to_csv(index=False),
                               file_name=f"regresi_{ds_key.split()[0]}.csv")

    with tab_drift:
        if "meta_batch" not in F.columns:
            st.info("Analisis drift butuh informasi batch pengukuran. Saat ini tersedia untuk dataset Calibration chemicals.")
        else:
            bt = F["meta_batch"].astype(str).to_numpy()
            st.caption("Jika sensor stabil, rekaman bahan kimia yang sama dari batch berbeda harus berkumpul. "
                       "Silhouette antar-batch tinggi (> 0) berarti batch terpisah, artinya ada drift.")
            zf = go.Figure()
            symbols = ["circle", "x", "diamond", "square", "triangle-up", "cross"]
            for i, b_ in enumerate(sorted(set(bt))):
                for j, lab in enumerate(sorted(set(yl))):
                    m = (bt == b_) & (yl == lab)
                    if m.any():
                        zf.add_trace(go.Scatter(x=Z[m, 0], y=Z[m, 1], mode="markers", name=f"{lab} · {b_}",
                                                legendgroup=lab, marker=dict(symbol=symbols[i % 6], size=8,
                                                color=ui.COLORWAY[j % len(ui.COLORWAY)])))
            st.plotly_chart(fig_layout(zf, "PCA — warna = bahan kimia, simbol = batch", 520, "PC1", "PC2"))
            srows = []
            for lab in sorted(set(yl)):
                m = yl == lab
                if len(set(bt[m])) > 1 and m.sum() > len(set(bt[m])):
                    srows.append({"bahan kimia": lab, "silhouette antar-batch": silhouette_score(Xf[m], bt[m])})
            if srows:
                S = pd.DataFrame(srows).sort_values("silhouette antar-batch")
                sb = go.Figure(go.Bar(x=S["silhouette antar-batch"], y=S["bahan kimia"], orientation="h",
                                      marker_color=[ui.TEAL if v < 0.25 else ui.ACCENT for v in S["silhouette antar-batch"]]))
                st.plotly_chart(fig_layout(sb, "Silhouette antar-batch per bahan kimia (kecil = stabil, cocok untuk kalibrasi)",
                                           max(300, 28 * len(S)), "silhouette", ""))
                st.success(f"Kandidat bahan kalibrasi paling stabil: {', '.join(S['bahan kimia'].head(3))}")

    with st.expander("Tabel fitur"):
        st.dataframe(F, width="stretch")
        st.download_button("Unduh fitur CSV", F.to_csv(index=False), f"fitur_{ds_key.split()[0]}.csv")

elif page.startswith("6"):
    import compare
    compare.render(dict(ds_key=ds_key, DS=DS, RECS=RECS, SENSORS=SENSORS, ENV=ENV, df=df, fs=fs, row=row,
                        hampel=hampel, apply_filter=apply_filter, fig_layout=fig_layout))

ui.footer()
