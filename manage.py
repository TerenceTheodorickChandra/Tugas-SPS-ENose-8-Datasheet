"""Halaman Kelola Datasheet: unggah file baru (CSV/TXT/XLSX/ZIP) sebagai dataset."""
import io
import json
import os
import re
import shutil
import zipfile

import pandas as pd
import streamlit as st

import loaders


def _safe(name):
    return re.sub(r"[^\w\- ]", "_", name).strip() or "dataset"


def _save_uploads(files, dest):
    os.makedirs(dest, exist_ok=True)
    for up in files:
        data = up.getvalue()
        if up.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    n = info.filename.replace("\\", "/")
                    if info.is_dir() or "__MACOSX" in n or n.startswith("/") or ".." in n.split("/"):
                        continue
                    if not n.lower().endswith(loaders.TABLE_EXT):
                        continue
                    out = os.path.join(dest, *n.split("/"))
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with open(out, "wb") as fh:
                        fh.write(z.read(info))
        else:
            with open(os.path.join(dest, os.path.basename(up.name)), "wb") as fh:
                fh.write(data)


def render(load_dataset):
    import ui
    ui.hero("Data", "Kelola Datasheet", "Unggah datasheet baru atau hapus yang sudah ada.")
    st.markdown(
        "Unggah datasheet sensor baru. Format yang didukung: **CSV, TXT, TSV, XLSX**, atau **ZIP** "
        "berisi banyak file (subfolder di ZIP bisa dipakai sebagai label). Setelah disimpan, dataset "
        "muncul di menu *Pilih datasheet* dengan awalan *Custom:* dan bisa diproses di semua Bab 1–5.")

    tab_add, tab_manage = st.tabs(["Tambah baru", "Kelola datasheet tambahan"])

    with tab_add:
        name = st.text_input("Nama dataset", placeholder="mis. Kopi Arabika 2026")
        ups = st.file_uploader("File datasheet", type=["csv", "txt", "tsv", "dat", "xlsx", "xls", "zip"],
                               accept_multiple_files=True)
        if not ups:
            st.info("Pilih satu atau beberapa file untuk mulai.")
            return

        # pratinjau file pertama
        tmp = os.path.join(loaders.CUSTOM_DIR, "_preview")
        shutil.rmtree(tmp, ignore_errors=True)
        _save_uploads(ups, tmp)
        found = sorted(os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs if f.lower().endswith(loaders.TABLE_EXT))
        if not found:
            st.error("Tidak ada file tabel (CSV/TXT/XLSX) yang terbaca.")
            return
        try:
            prev = loaders.read_table(found[0])
        except Exception as e:
            st.error(f"Gagal membaca {os.path.basename(found[0])}: {e}")
            return
        st.caption(f"{len(found)} file terbaca. Pratinjau: **{os.path.relpath(found[0], tmp)}** — {prev.shape[0]} baris × {prev.shape[1]} kolom")
        st.dataframe(prev.head(10), width="stretch")

        st.subheader("Pengaturan")
        mode = st.radio("Struktur data", ["Satu file = satu rekaman", "Satu tabel berisi banyak rekaman (kolom label)"],
                        horizontal=True)
        cols = list(prev.columns)
        c1, c2 = st.columns(2)
        fs = c1.number_input("Frekuensi sampling fs (Hz)", 0.0001, 10000.0, 1.0, format="%.4f",
                             help="1 sampel/detik = 1; 1 sampel/menit = 0,0167")
        drop = c2.multiselect("Kolom yang diabaikan (waktu, ID, dsb.)", cols,
                              default=[c for c in cols if re.search(r"time|waktu|date|tanggal|minute|^id$|index", c, re.I)])
        env = st.multiselect("Kolom lingkungan (suhu/kelembapan; tidak dihitung sebagai sensor)", cols,
                             default=[c for c in cols if re.search(r"temp|suhu|hum|lembap", c, re.I)])
        meta = {"fs": fs, "drop": drop, "env": env}
        if mode.startswith("Satu file"):
            meta["mode"] = "per_file"
            lf = st.selectbox("Label kelas diambil dari", ["Awal nama file (sebelum _ atau -)", "Nama folder (di dalam ZIP)", "Tanpa label (satu kelas)"])
            meta["label_from"] = {"A": "file", "N": "folder", "T": "none"}[lf[0]]
        else:
            meta["mode"] = "table"
            meta["label_col"] = st.selectbox("Kolom label", ["(tidak ada)"] + cols)
            if meta["label_col"] == "(tidak ada)":
                meta["label_col"] = None
            meta["seg_len"] = st.number_input("Potong tiap blok label menjadi segmen sepanjang (sampel, 0 = tidak dipotong)", 0, 100000, 0)
        meta["desc"] = st.text_input("Deskripsi singkat (opsional)")

        if st.button("Simpan dataset", type="primary", disabled=not name.strip()):
            folder = os.path.join(loaders.CUSTOM_DIR, _safe(name))
            if os.path.exists(folder):
                st.error("Nama dataset sudah dipakai. Pakai nama lain atau hapus yang lama di tab Kelola.")
                return
            os.makedirs(folder, exist_ok=True)
            shutil.move(tmp, os.path.join(folder, "files"))
            with open(os.path.join(folder, "meta.json"), "w", encoding="utf8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=2)
            try:
                d = loaders.make_custom_loader(folder)()
                n, k = len(d["recs"]), len({r["label"] for r in d["recs"]})
            except Exception as e:
                st.error(f"Tersimpan, tetapi gagal dibaca: {e}")
                return
            load_dataset.clear()
            st.success(f"Dataset '{name}' tersimpan: {n} rekaman, {k} kelas.")
            if n:
                st.session_state["goto_ds"] = f"Custom: {_safe(name)}"
                st.button("Buka dataset ini", on_click=lambda: None)

    with tab_manage:
        customs = sorted(os.listdir(loaders.CUSTOM_DIR)) if os.path.isdir(loaders.CUSTOM_DIR) else []
        customs = [c for c in customs if os.path.exists(os.path.join(loaders.CUSTOM_DIR, c, "meta.json"))]
        if not customs:
            st.info("Belum ada datasheet tambahan.")
        for c in customs:
            folder = os.path.join(loaders.CUSTOM_DIR, c)
            meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf8"))
            with st.expander(f"Custom: {c}"):
                st.json(meta)
                if st.button("Hapus dataset ini", key=f"del_{c}"):
                    shutil.rmtree(folder, ignore_errors=True)
                    load_dataset.clear()
                    st.rerun()
