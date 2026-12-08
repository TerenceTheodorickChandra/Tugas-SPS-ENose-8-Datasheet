# Pemrosesan Delapan Datasheet Electronic Nose

Tugas mata kuliah **Sistem Pengolahan Sinyal (SPS)**

- **Nama:** Terence Theodorick Chandra
- **NRP:** 2042251058
- **Program Studi:** D4 Teknologi Rekayasa Instrumentasi, Departemen Teknik Instrumentasi, Fakultas Vokasi ITS

📄 **Laporan (PDF):** [laporan/2042251058_Terence Theodorick Chandra_Laporan.pdf](laporan/2042251058_Terence%20Theodorick%20Chandra_Laporan.pdf)

## Ringkasan

Delapan datasheet e-nose publik diseragamkan lalu diolah dengan alur berikut:

1. **Hampel** (k = 3, t = 3) untuk menghapus spike
2. **Butterworth orde-2 fasa nol** (`filtfilt`, fc = fs/10) untuk menghaluskan sinyal
3. **Ekstraksi 6 fitur per sensor**: puncak, ΔR, respons relatif, luas, kemiringan maksimum, rata-rata
4. **PCA, silhouette, k-NN, LDA**, dan regresi PLS

Dasbor juga menyediakan halaman konvolusi/dekonvolusi, DFT/PSD/STFT, dan perbandingan sebelum vs sesudah filter.
Inti pemrosesan ditulis ulang dalam **Rust** dan **C**. Hasil Rust identik dengan Python/SciPy (selisih relatif ≤ 5×10⁻¹³, jumlah spike sama di kedelapan dataset).

| Dataset | Rekaman | Kelas | k-NN | LDA |
|---|---:|---:|---:|---:|
| Pemalsuan daging babi | 420 | 7 | 87,6% | 91,4% |
| Potongan daging sapi | 444 | 4 | 77,0% | 81,3% |
| Bahan kimia kalibrasi | 419 | 14 | 85,0% | 93,8% |
| Bahan peledak campuran | 420 | 2 | 61,2% | 55,5% |
| Campuran gas NH₃/H₂ | 175 | 35 | 0,6% | 39,4% |
| Staircase thermal OB | 99 | 11 | 61,6% | 78,8% |
| Multi-Task SNN vapor | 8 | – | – | – |
| Buah & sayur (MOS) | 144 | 25 | 50,0% | 61,1% |

## Isi repositori

| Path | Isi |
|---|---|
| `app.py` | Dasbor Streamlit (sinyal mentah, konvolusi, DFT, filter, fitur & klasifikasi) |
| `loaders.py` | Loader seragam untuk 8 datasheet + datasheet unggahan pengguna |
| `compare.py` | Halaman perbandingan sebelum vs sesudah pemrosesan |
| `manage.py`, `ui.py` | Kelola datasheet tambahan dan tampilan |
| `sps_rust/` | Implementasi Rust (library + CLI + unit test) |
| `sps_c/` | Implementasi C (header, library, CLI) |
| `laporan/` | Sumber LaTeX, gambar, dan PDF laporan |
| `datasets/` | Delapan datasheet e-nose yang dipakai dasbor |

## Menjalankan dasbor

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Build Rust dan C

```bash
# Rust
cd sps_rust
cargo test --release
cargo build --release
./target/release/sps_enose masukan.csv 1.0 keluaran.csv

# C
cd sps_c
gcc -O2 -o sps_enose sps_enose.c main.c -lm
./sps_enose masukan.csv 1.0 keluaran.csv
```

Format masukan adalah CSV dengan satu baris header dan semua kolom numerik (satu kolom = satu sensor). Program menulis sinyal terfilter ke file keluaran dan mencetak jumlah spike, rasio roughness, serta fitur ke layar.

## Dataset

Folder `datasets/` (~258 MB) **sudah disertakan**, jadi dasbor bisa langsung dijalankan setelah clone. Sumbernya adalah delapan dataset publik berikut:

- The dataset for pork adulteration from electronic nose system
- Dataset for electronic nose from various beef cuts
- Calibration chemicals selection for electronic noses based on Silhouette coefficient
- Mixed explosives dataset
- NH3H2 Gas mixture dataset for Electronic Nose system
- Staircase thermal modulation artificial OB dataset
- Multi-Task Spiking Neural Network for Simultaneous Vapor Recognition and Concentration Estimation
- MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables

Struktur folder yang dibaca `loaders.py`:

```
datasets/
├── pork/S000_1.csv ...
├── beef/e-nose_dataset_12_beef_cuts.xlsx
├── calib/jiaozhdf/*.txt, calib/jiaozhun/*.txt
├── explosives/sensors_data_augmented.h5, binary_labels_augmented.txt
├── nh3h2.csv
├── ob/data.xlsx, ob/label.xlsx
├── snn/snn.xlsx
└── fruitveg/Fruits/..., fruitveg/Vegetables/...
```
