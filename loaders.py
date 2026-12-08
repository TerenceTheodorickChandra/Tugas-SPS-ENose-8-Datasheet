"""Loader seragam untuk semua dataset e-nose.

Setiap loader mengembalikan dict:
  recs   : list of {"name", "label", "df"}  (df = DataFrame kanal sensor, baris = sampel waktu)
  fs     : frekuensi sampling (Hz)
  unit   : satuan waktu sumbu x
  desc   : keterangan singkat
"""
import glob
import os
import re

import numpy as np
import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")


def P(*a):
    return os.path.join(BASE, *a)


def pork():
    recs = []
    cols = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temp", "Hum"]
    files = glob.glob(os.path.join(glob.escape(P("pork")), "S*_*.csv"))
    files.sort(key=lambda f: [int(n) for n in re.findall(r"\d+", os.path.basename(f))])
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        df = pd.read_csv(f, header=None, names=cols)
        recs.append({"name": name, "label": name.split("_")[0], "df": df,
                     "meta": {"persen_babi": int(name.split("_")[0][1:])}})
    return {"recs": recs, "fs": 0.5, "env": ["Temp", "Hum"],
            "desc": "Pemalsuan daging babi (S000–S100 = % babi), 8 sensor MQ + suhu/kelembapan, 60 ulangan per kelas."}


def beef():
    recs = []
    sheets = pd.read_excel(P("beef", "e-nose_dataset_12_beef_cuts.xlsx"), sheet_name=None)
    for sh, d in sheets.items():
        cut = sh.split(".", 1)[-1]
        for i, (tvc, g) in enumerate(d.groupby("TVC", sort=False)):
            recs.append({"name": f"{cut}_{i+1:02d}", "label": f"Kelas {int(g.Label.iloc[0])}",
                         "df": g.drop(columns=["Minute", "TVC", "Label"]).reset_index(drop=True),
                         "meta": {"potongan": cut, "TVC": tvc}})
    return {"recs": recs, "fs": 1 / 60, "env": [],
            "desc": "12 potongan daging sapi, 11 sensor MQ, 1 sampel/menit. Dipecah per sesi TVC; label = kelas kesegaran (1–4)."}


def calib():
    recs = []
    for f in sorted(glob.glob(os.path.join(glob.escape(P("calib")), "*", "*.txt"))):
        rows = [ln.split() for ln in open(f, encoding="utf8", errors="ignore") if ln.strip()]
        n = min(len(r) for r in rows)
        arr = np.array([[float(v) for v in r[12:n - 5]] for r in rows])
        arr = arr[1:] if np.all(arr[0] == 0) else arr
        env = np.array([[float(r[5]), float(r[6])] for r in rows])[-len(arr):]
        df = pd.DataFrame(arr, columns=[f"S{i+1}" for i in range(arr.shape[1])])
        df["Temp"], df["Hum"] = env[:, 0], env[:, 1]
        base = os.path.splitext(os.path.basename(f))[0]
        batch = os.path.basename(os.path.dirname(f))
        parts = base.split("-")
        recs.append({"name": f"{batch}/{base}", "label": parts[1], "df": df,
                     "meta": {"batch": parts[0][:6],
                              "konsentrasi (ppm)": float(re.sub(r"[^0-9.]", "", parts[2]) or "nan")}})
    return {"recs": recs, "fs": 1.0, "env": ["Temp", "Hum"],
            "desc": "Bahan kimia kalibrasi (14 jenis), larik sensor polimer, 2 batch (Des 2021 & Apr 2022), 1 Hz."}


def explosives():
    import h5py
    with h5py.File(P("explosives", "sensors_data_augmented.h5"), "r") as h:
        X = h["dataset_1"][:]
    labels = open(P("explosives", "binary_labels_augmented.txt")).read().split()
    recs = [{"name": f"sampel_{i+1:03d}", "label": labels[i],
             "df": pd.DataFrame(X[i].T, columns=[f"MOX{j+1}" for j in range(X.shape[1])])}
            for i in range(len(X))]
    return {"recs": recs, "fs": 1.0, "env": [],
            "desc": "Bahan peledak campuran: 420 sampel × 7 sensor MOX × 300 titik, label biner."}


def nh3h2(win=300):
    D = pd.read_csv(P("nh3h2.csv"))
    fcols = [c for c in D.columns if c.startswith("feature")]
    recs = []
    block = (D.Label != D.Label.shift()).cumsum()
    for _, g in D.groupby(block):
        lab = f"A{g['Gas A'].iloc[0]}_B{g['Gas B'].iloc[0]}"
        for k in range(len(g) // win):
            seg = g.iloc[k * win:(k + 1) * win]
            recs.append({"name": f"{lab}_seg{k+1}", "label": lab,
                         "meta": {"Gas A (ppm)": float(g["Gas A"].iloc[0]), "Gas B (ppm)": float(g["Gas B"].iloc[0])},
                         "df": seg[fcols].reset_index(drop=True).rename(columns=lambda c: c.replace("feature ", "F"))})
    return {"recs": recs, "fs": 1.0, "env": [],
            "desc": f"Campuran NH3/H2: 35 komposisi (Gas A/B ppm), 10 kanal; tiap komposisi dipotong jadi segmen {win} sampel."}


def ob():
    X = pd.read_excel(P("ob", "data.xlsx"), header=None).to_numpy(float)
    y = pd.read_excel(P("ob", "label.xlsx"), header=None).iloc[:, 0].to_numpy()
    recs = [{"name": f"sampel_{i+1:02d}", "label": f"Kelas {y[i]}", "df": pd.DataFrame({"respon": X[i]})}
            for i in range(len(X))]
    return {"recs": recs, "fs": 1.0, "env": [],
            "desc": "Olfactory bulb buatan dengan modulasi termal bertingkat: 98 sampel × 450 titik, 1 kanal."}


def snn():
    raw = pd.read_excel(P("snn", "snn.xlsx"), header=None)
    data = raw.iloc[2:].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    recs = []
    for k in range(data.shape[1] // 7):
        d = data.iloc[:, k * 7:(k + 1) * 7].copy()
        d.columns = [f"Sensor{j+1}" for j in range(7)]
        d = d.dropna().reset_index(drop=True)
        recs.append({"name": f"IDA{k+1}", "label": f"IDA{k+1}", "df": d})
    return {"recs": recs, "fs": 1.0, "env": [],
            "desc": "Multi-Task SNN: 8 larik IDA × 7 sensor, data mentah kontinu (tanpa label kelas)."}


def fruitveg():
    recs = []
    for item_dir in sorted(glob.glob(os.path.join(glob.escape(P("fruitveg")), "*", "*"))):
        item = os.path.basename(item_dir)
        chans = {}
        for f in glob.glob(os.path.join(glob.escape(item_dir), "*-gas-*.csv")):
            sensor = os.path.basename(f).split("-")[0].upper()
            d = pd.read_csv(f)
            if "label" not in d.columns:
                continue
            sv = d["value"].astype(str).str.split(":", n=1)
            d["sid"], d["v"] = sv.str[0], pd.to_numeric(sv.str[1], errors="coerce")
            chans[sensor] = d
        if not chans:
            continue
        keys = set.intersection(*[set(zip(d.sid, d.label)) for d in chans.values()])
        for sid, lab in sorted(keys):
            cols = {s: d[(d.sid == sid) & (d.label == lab)].v.to_numpy() for s, d in chans.items()}
            n = min(len(v) for v in cols.values())
            if n < 8:
                continue
            recs.append({"name": f"{sid}_{lab}", "label": f"{item}-{lab}",
                         "df": pd.DataFrame({s: v[:n] for s, v in cols.items()})})
    return {"recs": recs, "fs": 1 / 60, "env": [],
            "desc": "Buah & sayur (10 jenis), sensor gas MQ135/MQ4/TGS2602, label Ripe/Rotten, ±1 sampel/menit."}


DATASETS = {
    "Pork adulteration": pork,
    "Beef cuts (12 potongan)": beef,
    "Calibration chemicals": calib,
    "Mixed explosives": explosives,
    "NH3/H2 gas mixture": nh3h2,
    "Staircase thermal OB": ob,
    "Multi-Task SNN vapor": snn,
    "Fruits & Vegetables (MOS)": fruitveg,
}


# ======================================================================
# Datasheet tambahan (diunggah pengguna) — disimpan di datasets/custom/<nama>/
# ======================================================================
import json

CUSTOM_DIR = P("custom")
TABLE_EXT = (".csv", ".txt", ".tsv", ".dat", ".xlsx", ".xls")


def read_table(path):
    """Baca CSV/TXT/XLSX apa pun; header otomatis dideteksi."""
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python", encoding_errors="ignore")
    # jika nama kolom ternyata angka -> file tanpa header
    def isnum(v):
        try:
            float(str(v)); return True
        except ValueError:
            return False
    if all(isnum(c) for c in df.columns):
        if path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path, header=None)
        else:
            df = pd.read_csv(path, sep=None, engine="python", header=None, encoding_errors="ignore")
        df.columns = [f"CH{i+1}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    return df


def numeric_part(df, drop=()):
    d = df.drop(columns=[c for c in drop if c in df.columns])
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d.loc[:, d.notna().mean() > 0.8]
    return d.dropna().reset_index(drop=True)


def _label_from_name(fname, how):
    base = os.path.splitext(os.path.basename(fname))[0]
    if how == "folder":
        return os.path.basename(os.path.dirname(fname)) or base
    if how == "file":
        return re.split(r"[_\-\s]", base)[0]
    return "semua"


def make_custom_loader(folder):
    def load():
        meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf8"))
        files = sorted(f for f in glob.glob(os.path.join(glob.escape(folder), "files", "**", "*"), recursive=True)
                       if f.lower().endswith(TABLE_EXT))
        drop, env, recs = meta.get("drop", []), meta.get("env", []), []
        if meta["mode"] == "per_file":
            for f in files:
                d = numeric_part(read_table(f), drop)
                if len(d) >= 4:
                    recs.append({"name": os.path.relpath(f, os.path.join(folder, "files")).replace("\\", "/"),
                                 "label": _label_from_name(f, meta.get("label_from", "file")), "df": d})
        else:  # satu tabel berisi banyak rekaman
            seg = int(meta.get("seg_len", 0))
            lc = meta.get("label_col")
            for f in files:
                T = read_table(f)
                if lc and lc in T.columns:
                    blocks = T.groupby((T[lc] != T[lc].shift()).cumsum())
                else:
                    blocks = [(0, T)]
                for _, g in blocks:
                    lab = str(g[lc].iloc[0]) if lc and lc in g.columns else os.path.splitext(os.path.basename(f))[0]
                    d = numeric_part(g, list(drop) + ([lc] if lc else []))
                    n = len(d)
                    parts = [(0, n)] if seg <= 0 or seg >= n else [(k * seg, (k + 1) * seg) for k in range(n // seg)]
                    for j, (a, b) in enumerate(parts):
                        recs.append({"name": f"{lab}_seg{j+1}", "label": lab, "df": d.iloc[a:b].reset_index(drop=True)})
        return {"recs": recs, "fs": float(meta.get("fs", 1.0)), "env": env,
                "desc": meta.get("desc") or "Datasheet tambahan pengguna."}
    return load


def custom_datasets():
    out = {}
    for m in sorted(glob.glob(os.path.join(glob.escape(CUSTOM_DIR), "*", "meta.json"))):
        folder = os.path.dirname(m)
        out[f"Custom: {os.path.basename(folder)}"] = make_custom_loader(folder)
    return out


def all_datasets():
    return {**DATASETS, **custom_datasets()}
