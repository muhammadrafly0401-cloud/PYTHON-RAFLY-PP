# Analisis Churn Pelanggan Telekomunikasi

Tugas analisis data: dataset **Iranian Churn** dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) (3.150 baris, 14 kolom, CSV).

| File | Isi |
|---|---|
| [analisis_churn.ipynb](analisis_churn.ipynb) | **Notebook lengkap**: kode per bagian + penjelasan + output + grafik (bisa dilihat langsung di GitHub) |
| [analisis_churn.py](analisis_churn.py) | Versi script Python dari notebook |
| [Laporan_IEEE_Analisis_Churn.docx](Laporan_IEEE_Analisis_Churn.docx) | Laporan format IEEE Conference |
| [Slide_Presentasi_Analisis_Churn.pptx](Slide_Presentasi_Analisis_Churn.pptx) | Slide presentasi (17 slide): alur pengerjaan 7 langkah dengan kode + output dari notebook, grafik, hasil model |
| [data/Customer Churn.csv](data/) | Dataset asli dari UCI |
| [figures/](figures/) | Grafik hasil analisis (PNG) |

## Ringkasan hasil
- **Pembersihan:** 0 nilai kosong, 300 baris duplikat dihapus → 2.850 data
- **Encoding biner:** `Status` → `Status_Aktif`, `Tariff_Plan` → `Tarif_Kontrak` (1/0)
- **Fitur baru (NIM …83):** `Indeks_Pemakaian_NIM = (Seconds_of_Use/60 + Frequency_of_SMS) × 83/100`
- **Pertanyaan 1 (bar):** pelanggan yang komplain churn 82,6% vs 9,8% yang tidak komplain
- **Pertanyaan 2 (line):** pelanggan churn menelepon 1.273–1.752 detik vs 3.255–5.589 detik
- **Pertanyaan 3 (pie):** 47,8% pelanggan churn berasal dari kelompok usia 3
- **Model Decision Tree (80:20):** akurasi uji 91,6%, precision churn 0,789, recall churn 0,629

## Cara menjalankan
```bash
pip install pandas numpy matplotlib scikit-learn
python analisis_churn.py
```
