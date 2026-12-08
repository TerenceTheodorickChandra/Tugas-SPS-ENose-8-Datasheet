"""Halaman 6 · Sebelum vs Sesudah: bandingkan sinyal mentah dengan hasil rantai pemrosesan."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import signal
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import ui


# ---------------------------------------------------------------- rantai pemrosesan
def run_chain(x, fs, cfg, hampel, apply_filter):
    v = np.asarray(x, float).copy()
    nb = max(3, len(v) // 10)
    if cfg["hampel"]:
        v, _ = hampel(v, k=3, t=3)
    if cfg["filter"] != "Tanpa filter":
        try:
            v = apply_filter(v, cfg["filter"], fs, cfg["fc"], cfg["order"], cfg["taps"], True)
        except Exception:
            pass
    if cfg["detrend"]:
        v = signal.detrend(v, type="linear") + v[:nb].mean()
    if cfg["baseline"]:
        v = v - v[:nb].mean()
    if cfg["norm"] == "Relatif (x − b)/b":
        b = np.asarray(x, float)[:nb].mean()
        v = (v if cfg["baseline"] else v - b) / (abs(b) + 1e-12)
    elif cfg["norm"] == "Z-score":
        v = (v - v.mean()) / (v.std() + 1e-12)
    elif cfg["norm"] == "Min-max [0,1]":
        v = (v - v.min()) / (np.ptp(v) + 1e-12)
    return v


# ---------------------------------------------------------------- metrik kualitas
def quality(v, fs, hampel):
    v = np.asarray(v, float)
    k = min(len(v) // 2 * 2 - 1, 5) if len(v) > 5 else 1
    smooth = signal.medfilt(v, k) if k >= 3 else v
    noise = np.std(v - smooth)
    rng = np.ptp(smooth)
    snr = 20 * np.log10((rng + 1e-12) / (noise + 1e-12)) if noise > 0 else np.inf
    _, flags = hampel(v, k=3, t=3)
    nps = int(min(len(v), max(16, len(v) // 4)))
    f, P = signal.welch(v - v.mean(), fs=fs, nperseg=nps)
    hf = P[f > fs / 10].sum() / (P[1:].sum() + 1e-30) if len(P) > 2 else 0
    return {"SNR (dB)": snr, "std derau": noise, "spike": int(flags.sum()),
            "daya HF (%)": 100 * hf}


def lag_seconds(a, b, fs):
    """Pergeseran waktu b terhadap a lewat korelasi silang (positif = b terlambat)."""
    a = signal.detrend(np.asarray(a, float)); b = signal.detrend(np.asarray(b, float))
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    c = signal.correlate(b - b.mean(), a - a.mean(), mode="full")
    lags = np.arange(-len(a) + 1, len(b))
    lim = max(1, len(a) // 4)
    m = np.abs(lags) <= lim
    return float(lags[m][np.argmax(c[m])] / fs)


# ---------------------------------------------------------------- fitur sederhana untuk uji dampak
def feats(d, cols):
    out = []
    for c in cols:
        if c not in d.columns or len(d) < 2:
            out += [0.0] * 5
            continue
        v = d[c].to_numpy(float)
        b = v[: max(3, len(v) // 10)].mean()
        out += [v.max() - b, (v.max() - b) / (abs(b) + 1e-9), v.mean(), np.trapezoid(v - b), np.max(np.diff(v)) if len(v) > 1 else 0]
    return out


def render(ctx):
    st_ = ctx
    ds_key, DS, RECS, SENSORS, ENV, df, fs, row = (ctx[k] for k in
        ("ds_key", "DS", "RECS", "SENSORS", "ENV", "df", "fs", "row"))
    hampel, apply_filter, fig_layout = ctx["hampel"], ctx["apply_filter"], ctx["fig_layout"]

    ui.hero("Perbandingan", "Sinyal Sebelum vs Sesudah Diproses",
            "Susun rantai pemrosesan, lalu bandingkan bentuk sinyal, kualitasnya, dan dampaknya pada klasifikasi.",
            [f"dataset: {ds_key}", f"label: {row['label']}", f"rekaman: {row['name']}", f"fs: {fs:g} Hz"])

    st.subheader("Rantai pemrosesan")
    a1, a2, a3, a4 = st.columns(4)
    cfg = {
        "hampel": a1.checkbox("1. Hampel (hapus spike)", True),
        "filter": a2.selectbox("2. Filter", ["IIR Butterworth", "FIR (jendela Hamming)", "Median", "Moving Average", "Tanpa filter"]),
        "detrend": a3.checkbox("3. Koreksi drift (detrend)", False),
        "baseline": a4.checkbox("4. Kurangi baseline", False),
    }
    b1, b2, b3, b4 = st.columns(4)
    cfg["fc"] = b1.slider("fc (Hz)", float(fs / 200), float(fs / 2 * 0.95), float(fs / 10), float(fs / 200), format="%.4f")
    cfg["order"] = b2.slider("Orde Butterworth", 1, 8, 4)
    cfg["taps"] = b3.slider("Taps FIR / panjang MA / median", 3, 41, 11, 2)
    cfg["norm"] = b4.selectbox("5. Normalisasi", ["Tidak", "Relatif (x − b)/b", "Z-score", "Min-max [0,1]"])
    chain = " → ".join([s for s, on in [("Hampel", cfg["hampel"]), (cfg["filter"], cfg["filter"] != "Tanpa filter"),
                                        ("detrend", cfg["detrend"]), ("baseline", cfg["baseline"]),
                                        (cfg["norm"], cfg["norm"] != "Tidak")] if on]) or "(tanpa pemrosesan)"
    st.caption(f"Rantai aktif: mentah → {chain}")

    proc = pd.DataFrame({c: run_chain(df[c], fs, cfg, hampel, apply_filter) for c in SENSORS})
    t = df["time_s"].to_numpy()

    # ---------------- grafik per sensor
    st.subheader("Bentuk sinyal per sensor")
    view = st.radio("Tampilan", ["Berdampingan (kiri mentah, kanan diproses)", "Ditumpuk (skala sendiri-sendiri)"], horizontal=True)
    show = st.multiselect("Sensor yang ditampilkan", SENSORS, default=SENSORS[: min(4, len(SENSORS))])
    if show:
        if view.startswith("Berdampingan"):
            fig = make_subplots(rows=len(show), cols=2, shared_xaxes=True, vertical_spacing=min(0.06, 0.9 / max(1, len(show))),
                                horizontal_spacing=0.07,
                                subplot_titles=[s for c in show for s in (f"{c} — mentah", f"{c} — diproses")])
            for i, c in enumerate(show):
                col = ui.COLORWAY[i % len(ui.COLORWAY)]
                fig.add_trace(go.Scatter(x=t, y=df[c], line=dict(color="#8d99ae", width=1.3), showlegend=False), i + 1, 1)
                fig.add_trace(go.Scatter(x=t, y=proc[c], line=dict(color=col, width=1.8), showlegend=False), i + 1, 2)
            fig.update_xaxes(title="waktu (s)", row=len(show))
            st.plotly_chart(fig_layout(fig, "", 210 * len(show) + 60))
        else:
            fig = make_subplots(rows=len(show), cols=1, shared_xaxes=True, vertical_spacing=min(0.05, 0.9 / max(1, len(show))),
                                specs=[[{"secondary_y": True}] for _ in show], subplot_titles=show)
            for i, c in enumerate(show):
                fig.add_trace(go.Scatter(x=t, y=df[c], name="mentah", line=dict(color="#8d99ae", width=1.3),
                                         showlegend=i == 0, legendgroup="m"), i + 1, 1, secondary_y=False)
                fig.add_trace(go.Scatter(x=t, y=proc[c], name="diproses", line=dict(color=ui.ACCENT, width=1.8),
                                         showlegend=i == 0, legendgroup="p"), i + 1, 1, secondary_y=True)
            fig.update_xaxes(title="waktu (s)", row=len(show))
            st.plotly_chart(fig_layout(fig, "Sumbu kiri = mentah, sumbu kanan = diproses", 190 * len(show) + 80))

    # ---------------- spektrum
    st.subheader("Spektrum (PSD Welch) sebelum vs sesudah")
    csp = st.selectbox("Sensor", SENSORS, key="cmp_psd")
    nps = int(min(len(df), max(16, len(df) // 4)))
    f0, P0 = signal.welch(df[csp].to_numpy(float) - df[csp].mean(), fs=fs, nperseg=nps)
    f1, P1 = signal.welch(proc[csp].to_numpy(float) - proc[csp].mean(), fs=fs, nperseg=nps)
    pf = go.Figure()
    pf.add_trace(go.Scatter(x=f0[1:], y=P0[1:] / (P0[1:].max() + 1e-30), name="mentah", line=dict(color="#8d99ae")))
    pf.add_trace(go.Scatter(x=f1[1:], y=P1[1:] / (P1[1:].max() + 1e-30), name="diproses", line=dict(color=ui.ACCENT)))
    pf.update_yaxes(type="log")
    st.plotly_chart(fig_layout(pf, "PSD ternormalisasi (puncak = 1)", 340, "frekuensi (Hz)", "PSD relatif"))

    # ---------------- metrik kualitas
    st.subheader("Kualitas sinyal: sebelum → sesudah")
    rows = []
    for c in SENSORS:
        q0, q1 = quality(df[c], fs, hampel), quality(proc[c], fs, hampel)
        rows.append({"sensor": c,
                     "SNR mentah (dB)": q0["SNR (dB)"], "SNR diproses (dB)": q1["SNR (dB)"],
                     "Δ SNR (dB)": q1["SNR (dB)"] - q0["SNR (dB)"],
                     "spike mentah": q0["spike"], "spike diproses": q1["spike"],
                     "daya HF mentah (%)": q0["daya HF (%)"], "daya HF diproses (%)": q1["daya HF (%)"],
                     "pergeseran waktu (s)": lag_seconds(df[c], proc[c], fs)})
    Q = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rata-rata SNR", f"{Q['SNR diproses (dB)'].mean():.1f} dB", f"{Q['Δ SNR (dB)'].mean():+.1f} dB")
    m2.metric("Total spike", int(Q["spike diproses"].sum()), int(Q["spike diproses"].sum() - Q["spike mentah"].sum()), delta_color="inverse")
    m3.metric("Daya frekuensi tinggi", f"{Q['daya HF diproses (%)'].mean():.1f}%",
              f"{Q['daya HF diproses (%)'].mean() - Q['daya HF mentah (%)'].mean():+.1f}%", delta_color="inverse")
    m4.metric("Pergeseran waktu maks", f"{Q['pergeseran waktu (s)'].abs().max():g} s")
    bar = go.Figure()
    bar.add_trace(go.Bar(x=Q.sensor, y=Q["SNR mentah (dB)"], name="mentah", marker_color="#8d99ae"))
    bar.add_trace(go.Bar(x=Q.sensor, y=Q["SNR diproses (dB)"], name="diproses", marker_color=ui.TEAL))
    bar.update_layout(barmode="group")
    st.plotly_chart(fig_layout(bar, "SNR per sensor", 330, "", "SNR (dB)"))
    st.dataframe(Q.round(2), width="stretch", hide_index=True)
    st.caption("SNR = rentang sinyal halus / std residu frekuensi tinggi. Daya HF = porsi daya di atas fs/10. "
               "Pergeseran waktu (dari korelasi silang) ≠ 0 berarti pemrosesan menggeser respons sensor.")

    # ---------------- dampak ke keputusan
    st.subheader("Dampak ke keputusan (semua rekaman)")
    st.caption("Fitur sederhana (ΔR, relatif, rata-rata, luas, kemiringan) dihitung dari data mentah dan dari data diproses, "
               "lalu dibandingkan dengan k-NN dan PLS memakai validasi silang 5-fold.")
    if st.button(f"Hitung dampak pada {len(RECS)} rekaman", type="primary"):
        prog = st.progress(0.0, "Memproses rekaman...")
        Xr, Xp, ys, yv = [], [], [], []
        tkey = next(iter([k for k, v in (RECS[0].get("meta") or {}).items() if isinstance(v, (int, float))]), None)
        for i, r in enumerate(RECS):
            sens = [c for c in SENSORS if c in r["df"].columns]
            d = r["df"][sens]
            Xr.append(feats(d, SENSORS))
            Xp.append(feats(pd.DataFrame({c: run_chain(d[c], fs, cfg, hampel, apply_filter) for c in sens}), SENSORS))
            ys.append(r["label"])
            yv.append((r.get("meta") or {}).get(tkey, np.nan) if tkey else np.nan)
            prog.progress((i + 1) / len(RECS))
        Xr, Xp = np.nan_to_num(np.array(Xr)), np.nan_to_num(np.array(Xp))
        ys, yv = np.array(ys), np.array(yv, float)
        res = []
        mc = pd.Series(ys).value_counts().min()
        if len(set(ys)) > 1 and mc >= 2:
            nf = int(min(5, mc))
            cv = StratifiedKFold(nf, shuffle=True, random_state=0)
            for nm, X in (("mentah", Xr), ("diproses", Xp)):
                p = cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X, ys, cv=cv)
                res.append({"data": nm, "metrik": f"Akurasi k-NN ({nf}-fold)", "nilai": np.mean(p == ys)})
        ok = np.isfinite(yv)
        if tkey and ok.sum() > 10 and len(set(yv[ok])) > 2:
            for nm, X in (("mentah", Xr), ("diproses", Xp)):
                p = np.ravel(cross_val_predict(make_pipeline(StandardScaler(), PLSRegression(min(5, X.shape[1]))),
                                               X[ok], yv[ok], cv=KFold(5, shuffle=True, random_state=0)))
                res.append({"data": nm, "metrik": f"R² regresi PLS ({tkey})", "nilai": r2_score(yv[ok], p)})
        st.session_state["cmp_res"] = (ds_key, chain, tuple(SENSORS), res)
    saved = st.session_state.get("cmp_res")
    if saved and saved[0] == ds_key:
        _, ch_used, sens_used, res = saved
        if not res:
            st.info("Dataset ini tidak punya label kelas atau konsentrasi yang bisa dipakai untuk uji dampak.")
        else:
            R = pd.DataFrame(res)
            if ch_used != chain or sens_used != tuple(SENSORS):
                st.warning("Hasil di bawah dihitung dengan pengaturan sebelumnya. Klik tombol lagi untuk memperbarui.")
            cols = st.columns(len(R.metrik.unique()))
            for c_, (mname, g) in zip(cols, R.groupby("metrik", sort=False)):
                v0 = g[g.data == "mentah"].nilai.iloc[0]
                v1 = g[g.data == "diproses"].nilai.iloc[0]
                fmt = (lambda v: f"{v:.1%}") if "Akurasi" in mname else (lambda v: f"{v:.3f}")
                c_.metric(f"{mname}: mentah → diproses", f"{fmt(v0)} → {fmt(v1)}",
                          f"{(v1 - v0) * (100 if 'Akurasi' in mname else 1):+.2f}{' poin %' if 'Akurasi' in mname else ''}")
            st.caption(f"Rantai yang diuji: {ch_used}")

    # ---------------- unduh
    st.subheader("Unduh perbandingan")
    out = pd.DataFrame({"time_s": t})
    for c in SENSORS:
        out[f"{c}_mentah"] = df[c].to_numpy()
        out[f"{c}_diproses"] = proc[c].to_numpy()
    d1, d2 = st.columns(2)
    d1.download_button("Data mentah + diproses (CSV)", out.to_csv(index=False),
                       file_name=f"perbandingan_{row['name']}.csv".replace("/", "_"))
    d2.download_button("Tabel kualitas sinyal (CSV)", Q.to_csv(index=False),
                       file_name=f"kualitas_{row['name']}.csv".replace("/", "_"))
