# -*- coding: utf-8 -*-
"""Analisis Churn Pelanggan Telekomunikasi - Iranian Churn Dataset (UCI).
Versi script dari analisis_churn.ipynb. Jalankan dari folder ini: python analisis_churn.py"""

from IPython.display import display  # menampilkan tabel seperti di notebook

# # Analisis Churn Pelanggan Telekomunikasi — Iranian Churn Dataset (UCI)
#
# **Mata kuliah:** Pemrograman Python · **NIM acuan fitur:** 101012500183 (dua digit terakhir = **83**)
#
# **Dataset:** *Iranian Churn*, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
# Data diambil secara acak dari database sebuah operator telekomunikasi di Iran selama 12 bulan. Setiap baris adalah satu pelanggan.
#
# **Alur notebook**
# | Tahap | Isi |
# |---|---|
# | 1 | Memanggil data, struktur, statistik deskriptif, pembersihan data, encoding biner, fitur baru dari NIM |
# | 2 | Tiga pertanyaan analisis + tiga jenis grafik + narasi kesimpulan |
# | 3 | Model Decision Tree (80:20), evaluasi, prediksi dua data fiktif |
# | — | Catatan penggunaan AI (bagian paling bawah) |

# ## 0. Import Library dan Konstanta NIM
# - `pandas`: membaca dan mengolah tabel
# - `numpy`: operasi numerik dan array
# - `matplotlib`: membuat grafik
# - `scikit-learn`: membagi data, melatih model, dan mengevaluasinya

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dua digit terakhir NIM anggota perempuan kelompok (NIM 101012500183)
NIM_2DIGIT = 83

os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 120)
print("pandas", pd.__version__, "| numpy", np.__version__)

# ---
# # TAHAP 1 — Memanggil, Memahami, dan Membersihkan Data
#
# ## 1.1 Memanggil Data dengan Pandas

df_raw = pd.read_csv("data/Customer Churn.csv")
print("Ukuran data (baris, kolom):", df_raw.shape)
display(df_raw.head())

# ## 1.2 Merapikan Nama Kolom
# Beberapa nama kolom asli memakai **dua spasi**, misalnya `"Call  Failure"`, sehingga rawan salah ketik.
# Semua spasi diganti dengan garis bawah `_` supaya kolom mudah dipanggil.

df = df_raw.copy()
df.columns = df.columns.str.replace(r"\s+", "_", regex=True)
display(df.columns.tolist())

# ## 1.3 Memahami Setiap Kolom
# | Kolom | Tipe | Arti |
# |---|---|---|
# | `Call_Failure` | numerik | Jumlah panggilan yang gagal |
# | `Complains` | biner (0/1) | 0 = tidak pernah komplain, 1 = pernah komplain |
# | `Subscription_Length` | numerik | Lama berlangganan (bulan) |
# | `Charge_Amount` | ordinal (0–10) | Tingkat besaran tagihan (0 = paling rendah) |
# | `Seconds_of_Use` | numerik | Total durasi panggilan (detik) |
# | `Frequency_of_use` | numerik | Total jumlah panggilan |
# | `Frequency_of_SMS` | numerik | Total jumlah SMS |
# | `Distinct_Called_Numbers` | numerik | Jumlah nomor berbeda yang ditelepon |
# | `Age_Group` | ordinal (1–5) | Kelompok usia, 1 = paling muda, 5 = paling tua |
# | `Tariff_Plan` | biner (1/2) | 1 = *Pay as you go* (prabayar), 2 = *Contractual* (kontrak) |
# | `Status` | biner (1/2) | 1 = aktif, 2 = tidak aktif |
# | `Age` | numerik | Usia pelanggan |
# | `Customer_Value` | numerik | Nilai pelanggan bagi perusahaan (dihitung operator) |
# | `Churn` | biner (0/1) | **Target:** 1 = berhenti berlangganan, 0 = tetap |

# ## 1.4 Ringkasan Struktur Data
# `info()` menampilkan jumlah baris, tipe data, dan jumlah nilai non-null setiap kolom.

df.info()

# ## 1.5 Statistik Deskriptif
# `describe()` menampilkan count, mean, std, min, kuartil, dan max untuk setiap kolom numerik.

display(df.describe().T.round(2))

# ## 1.6 Pembersihan Data — Cek Nilai Kosong (Missing Value)

nilai_kosong = df.isnull().sum()
print(nilai_kosong)
print("\nTotal nilai kosong:", nilai_kosong.sum())

# **Keputusan:** dataset ini **tidak memiliki nilai kosong** (total = 0), jadi tidak perlu imputasi atau penghapusan baris.
# Seandainya ada, kolom numerik akan diisi **median**, karena median tahan terhadap outlier. Contohnya `Seconds_of_Use` sangat menceng: mean 4.472 jauh di atas median 2.990.

# ## 1.7 Pembersihan Data — Cek dan Hapus Duplikat

jumlah_duplikat = df.duplicated().sum()
print("Jumlah baris duplikat:", jumlah_duplikat)

df = df.drop_duplicates().reset_index(drop=True)
print("Ukuran setelah duplikat dihapus:", df.shape)

# **Keputusan:** **300 baris duplikat dihapus** (3.150 → 2.850 baris).
#
# **Alasan logis:**
# 1. Baris ini identik di **ke-14 kolom sekaligus**, termasuk kolom kontinu seperti `Seconds_of_Use` dan `Customer_Value` (3 angka desimal). Hampir mustahil dua pelanggan berbeda punya nilai yang persis sama di semua kolom, jadi ini kemungkinan besar data yang tercatat dua kali.
# 2. Jika dibiarkan, pelanggan yang sama bisa masuk ke data latih **dan** data uji. Model akan "menghafal" jawaban, dan akurasinya terlihat lebih tinggi dari kenyataan (*data leakage*).

# ## 1.8 Encoding Kolom Kategorikal Biner menjadi 1 dan 0
# Kolom `Status` dan `Tariff_Plan` hanya berisi dua pilihan, tetapi dikodekan **1 dan 2**. Keduanya diubah menjadi **1 dan 0** dengan `np.where()`:
# - `Status_Aktif`: 1 = aktif, 0 = tidak aktif
# - `Tarif_Kontrak`: 1 = contractual, 0 = pay as you go
#
# `Complains` dan `Churn` sudah berbentuk 0/1, jadi tidak perlu diubah.

df["Status_Aktif"]  = np.where(df["Status"] == 1, 1, 0)
df["Tarif_Kontrak"] = np.where(df["Tariff_Plan"] == 2, 1, 0)

# Cek hasil: setiap kombinasi asli -> hasil encoding
print(df.groupby(["Status", "Status_Aktif"]).size(), "\n")
print(df.groupby(["Tariff_Plan", "Tarif_Kontrak"]).size())

# ## 1.9 Fitur Baru dari Dua Digit Terakhir NIM (83)
# Fitur baru **`Indeks_Pemakaian_NIM`** menggabungkan pemakaian telepon dan SMS menjadi satu skor:
#
# $$\text{Indeks\_Pemakaian\_NIM} = \left(\frac{\text{Seconds\_of\_Use}}{60} + \text{Frequency\_of\_SMS}\right) \times \frac{83}{100}$$
#
# - `Seconds_of_Use / 60` mengubah detik menjadi **menit** supaya skalanya sebanding dengan jumlah SMS.
# - Menit telepon dan jumlah SMS dijumlahkan menjadi ukuran total aktivitas pelanggan.
# - Hasilnya dikali **83/100 = 0,83** (dua digit terakhir NIM) sebagai faktor bobot.

df["Indeks_Pemakaian_NIM"] = ((df["Seconds_of_Use"] / 60 + df["Frequency_of_SMS"]) * NIM_2DIGIT / 100).round(2)

display(df[["Seconds_of_Use", "Frequency_of_SMS", "Indeks_Pemakaian_NIM"]].head())

# Rata-rata indeks untuk pelanggan churn vs tidak churn
display(df.groupby("Churn")["Indeks_Pemakaian_NIM"].agg(["mean", "median"]).round(2))

# Pelanggan yang **tetap** memiliki rata-rata indeks **140,14**, sedangkan pelanggan **churn** hanya **36,79** (sekitar 3,8 kali lebih rendah).
# Artinya, pelanggan yang jarang menelepon dan mengirim SMS lebih berisiko berhenti berlangganan.

print("Ukuran data akhir setelah pembersihan dan fitur baru:", df.shape)
print("Distribusi target Churn:")
print(df["Churn"].value_counts().rename({0: "Tidak churn (0)", 1: "Churn (1)"}))

# ---
# # TAHAP 2 — Analisis dan Visualisasi
#
# ## Pertanyaan 1: Apakah pelanggan yang pernah komplain lebih banyak yang churn?
# Agregasi: `groupby("Complains")` lalu `agg(count, sum, mean)` pada kolom `Churn`. Rata-rata dari kolom 0/1 sama dengan **persentase churn**.

q1 = df.groupby("Complains")["Churn"].agg(jumlah_pelanggan="count", jumlah_churn="sum", tingkat_churn="mean")
q1["tingkat_churn_%"] = (q1["tingkat_churn"] * 100).round(1)
display(q1)

fig, ax = plt.subplots(figsize=(7, 4.5))
label_x = ["Tidak Komplain (0)", "Pernah Komplain (1)"]
tetap = (100 - q1["tingkat_churn_%"]).values
churn = q1["tingkat_churn_%"].values
x = np.arange(len(label_x))
lebar = 0.38

b1 = ax.bar(x - lebar/2, tetap, lebar, label="Tetap berlangganan", color="#4C78A8")
b2 = ax.bar(x + lebar/2, churn, lebar, label="Churn", color="#E45756")
ax.bar_label(b1, fmt="%.1f%%", padding=2)
ax.bar_label(b2, fmt="%.1f%%", padding=2)

ax.set_title("Gambar 1. Persentase Churn Berdasarkan Status Komplain")
ax.set_xlabel("Status Komplain Pelanggan")
ax.set_ylabel("Persentase Pelanggan (%)")
ax.set_xticks(x, label_x)
ax.set_ylim(0, 110)
ax.legend(title="Status Pelanggan")
plt.tight_layout()
plt.savefig("figures/gambar1_bar_komplain.png", dpi=150)
plt.show()

# **Kesimpulan 1:** Pelanggan yang pernah komplain memiliki tingkat churn **82,6%** (190 dari 230 pelanggan), sedangkan yang tidak pernah komplain hanya **9,8%** (256 dari 2.620).
# Risiko churn pelanggan yang komplain sekitar **8,5 kali lebih tinggi**, jadi komplain adalah sinyal peringatan dini yang paling kuat.
# Operator sebaiknya menangani setiap komplain dengan cepat untuk menahan pelanggan.

# ## Pertanyaan 2: Bagaimana rata-rata durasi pemakaian berubah sesuai lama berlangganan, untuk pelanggan churn vs tidak churn?
# Agregasi: `pd.cut()` mengelompokkan lama langganan per 10 bulan, lalu `pivot_table(aggfunc="mean")` menghitung rata-rata `Seconds_of_Use`.

df["Kel_Langganan"] = pd.cut(df["Subscription_Length"], bins=[0, 10, 20, 30, 40, 50],
                             labels=["1-10", "11-20", "21-30", "31-40", "41-50"])

q2 = df.pivot_table(index="Kel_Langganan", columns="Churn", values="Seconds_of_Use",
                    aggfunc="mean", observed=True).round(0)
q2.columns = ["Tidak churn", "Churn"]
q2["Jumlah pelanggan"] = df["Kel_Langganan"].value_counts().sort_index().values
display(q2)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(q2.index.astype(str), q2["Tidak churn"], marker="o", linewidth=2, color="#4C78A8", label="Tidak churn")
ax.plot(q2.index.astype(str), q2["Churn"], marker="s", linewidth=2, color="#E45756", label="Churn")
for i, (a, b) in enumerate(zip(q2["Tidak churn"], q2["Churn"])):
    ax.annotate(f"{a:,.0f}", (i, a), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.annotate(f"{b:,.0f}", (i, b), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)

ax.set_title("Gambar 2. Rata-rata Durasi Panggilan per Kelompok Lama Berlangganan")
ax.set_xlabel("Lama Berlangganan (bulan)")
ax.set_ylabel("Rata-rata Seconds of Use (detik)")
ax.set_ylim(0, 6500)
ax.grid(alpha=0.3)
ax.legend(title="Status Pelanggan")
plt.tight_layout()
plt.savefig("figures/gambar2_line_langganan.png", dpi=150)
plt.show()

# **Kesimpulan 2:** Di **semua** kelompok lama langganan, pelanggan churn menelepon jauh lebih sedikit, yaitu **1.273–1.752 detik**, dibanding pelanggan yang tetap (**3.255–5.589 detik**).
# Selisih terbesar ada di kelompok **41–50 bulan** (5.568 vs 1.273 detik, sekitar 4,4 kali). Di kelompok **31–40 bulan**, yang paling besar dengan 1.720 pelanggan, selisihnya juga sekitar 3,2 kali (5.589 vs 1.752 detik).
# Jadi pelanggan lama pun tetap berisiko churn bila pemakaiannya turun, sehingga penurunan pemakaian perlu dipantau tanpa melihat lama langganan.

# ## Pertanyaan 3: Dari kelompok usia mana pelanggan yang churn paling banyak berasal?
# Agregasi: filter `Churn == 1`, lalu `groupby("Age_Group").size()` untuk menghitung jumlahnya. Sebagai pembanding, tingkat churn tiap kelompok dihitung dengan `mean()`.

churn_saja = df[df["Churn"] == 1]
q3 = churn_saja.groupby("Age_Group").size().rename("jumlah_churn").to_frame()
q3["persen_dari_total_churn"] = (q3["jumlah_churn"] / q3["jumlah_churn"].sum() * 100).round(1)
q3["tingkat_churn_kelompok_%"] = (df.groupby("Age_Group")["Churn"].mean() * 100).round(1)
display(q3)

# Kelompok usia 1 tidak memiliki pelanggan churn (0), jadi tidak muncul di grafik
fig, ax = plt.subplots(figsize=(7, 5))
warna = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
label_legend = [f"Kelompok usia {g} ({n} pelanggan)" for g, n in zip(q3.index, q3["jumlah_churn"])]

wedges, _, autotexts = ax.pie(q3["jumlah_churn"], colors=warna, autopct="%1.1f%%", startangle=90,
                              pctdistance=0.75, wedgeprops=dict(edgecolor="white"))
for t in autotexts:
    t.set_fontsize(9)
ax.set_title("Gambar 3. Komposisi Pelanggan Churn Berdasarkan Kelompok Usia")
ax.legend(wedges, label_legend, title="Kelompok Usia (1 = termuda)", loc="center left", bbox_to_anchor=(1, 0.5))
ax.set_xlabel("Total pelanggan churn = 446")
plt.tight_layout()
plt.savefig("figures/gambar3_pie_usia.png", dpi=150, bbox_inches="tight")
plt.show()

# **Kesimpulan 3:** Hampir setengah pelanggan churn (**47,8%**, atau 213 orang) berasal dari **kelompok usia 3**, disusul kelompok 2 (**35,2%**, 157 orang) dan kelompok 4 (**16,6%**, 74 orang). Kelompok 5 hanya 0,4% (2 orang), dan kelompok 1 tidak ada yang churn.
# Namun jika dihitung per kelompok, tingkat churn tertinggi ada di **kelompok 4 (20,2%)**. Jadi kelompok 3 dominan karena anggotanya paling banyak, bukan karena paling rawan.
# Program retensi sebaiknya difokuskan pada usia menengah (kelompok 2–4).

# ---
# # TAHAP 3 — Machine Learning: Decision Tree Classifier
#
# ## 3.1 Memilih Fitur dan Target
# - **Target (y):** `Churn` (klasifikasi 0/1)
# - **Fitur (X):** 9 fitur numerik, termasuk hasil encoding biner (`Status_Aktif`) dan fitur baru (`Indeks_Pemakaian_NIM`)
#
# Kolom `Customer_Value` **tidak dipakai**. Nilainya dihitung operator dari data pemakaian, jadi sebagian besar informasinya sudah tercakup oleh fitur pemakaian lain.

fitur = ["Call_Failure", "Complains", "Subscription_Length", "Seconds_of_Use", "Frequency_of_use",
         "Frequency_of_SMS", "Distinct_Called_Numbers", "Status_Aktif", "Indeks_Pemakaian_NIM"]
X = df[fitur]
y = df["Churn"]
print("Jumlah fitur:", len(fitur))
display(X.head())

# ## 3.2 Membagi Data 80% Latih dan 20% Uji
# - `test_size=0.2` → 20% data uji
# - `stratify=y` → proporsi churn sama di data latih dan uji
# - `random_state=42` → hasil pembagian selalu sama setiap kali dijalankan

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Data latih:", X_train.shape, "| Data uji:", X_test.shape)

# ## 3.3 Melatih Model Decision Tree
# `max_depth=5` membatasi kedalaman pohon. Pohon tanpa batas menghafal data latih (akurasi latih 99,3%), tetapi akurasi ujinya justru tidak lebih baik (*overfitting*).

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("Model selesai dilatih.")

# ## 3.4 Evaluasi Model

y_pred = model.predict(X_test)

akurasi_uji = accuracy_score(y_test, y_pred)
akurasi_latih = accuracy_score(y_train, model.predict(X_train))
baseline = (y_test == 0).mean()

print(f"Akurasi data latih : {akurasi_latih:.3f}")
print(f"Akurasi data uji   : {akurasi_uji:.3f}")
print(f"Baseline (tebak semua 'tidak churn'): {baseline:.3f}\n")
print(classification_report(y_test, y_pred, target_names=["Tidak churn", "Churn"], digits=3))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 4.6))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], ["Tidak churn", "Churn"])
ax.set_yticks([0, 1], ["Tidak churn", "Churn"])
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Label Sebenarnya")
ax.set_title("Gambar 4. Confusion Matrix (Data Uji)")
fig.colorbar(im, ax=ax, label="Jumlah pelanggan")
plt.tight_layout()
plt.savefig("figures/gambar4_confusion_matrix.png", dpi=150)
plt.show()

pentingnya = pd.Series(model.feature_importances_, index=fitur).sort_values(ascending=False).round(3)
display(pentingnya.to_frame("feature_importance"))

# **Interpretasi skor:**
# - Akurasi data uji **91,6%**, lebih tinggi dari *baseline* 84,4% (selalu menebak "tidak churn"). Akurasi latih 93,3% hanya sedikit di atas akurasi uji, jadi model **tidak overfitting**.
# - Untuk kelas **churn**: *precision* **0,789** (dari pelanggan yang diprediksi churn, 78,9% benar-benar churn) dan *recall* **0,629** (model menemukan 56 dari 89 pelanggan churn).
# - Ada **33 pelanggan churn yang lolos** (*false negative*). Ini kelemahan utama model karena data tidak seimbang (churn hanya 15,6%).
# - Fitur paling berpengaruh adalah `Complains` (0,458), `Status_Aktif` (0,205), dan `Seconds_of_Use` (0,194). Ini sejalan dengan hasil analisis Tahap 2.

# ## 3.5 Simulasi Prediksi Dua Data Fiktif (Array NumPy 2D)
# Dua pelanggan fiktif disusun dalam **array NumPy 2 dimensi** (2 baris × 9 kolom), dengan urutan kolom sama seperti `fitur`:
# - **Pelanggan A:** sering gagal panggilan, pernah komplain, baru 12 bulan, jarang memakai, dan tidak aktif.
# - **Pelanggan B:** jarang gagal, tidak komplain, sudah 40 bulan, pemakaian tinggi, dan aktif.
#
# Kolom terakhir (`Indeks_Pemakaian_NIM`) dihitung dengan rumus yang sama seperti di bagian 1.9.

# Urutan: Call_Failure, Complains, Subscription_Length, Seconds_of_Use, Frequency_of_use,
#         Frequency_of_SMS, Distinct_Called_Numbers, Status_Aktif, Indeks_Pemakaian_NIM
pelanggan_A = [15, 1, 12,  800,  15,  5,  6, 0]
pelanggan_B = [ 2, 0, 40, 9000, 120, 60, 40, 1]

data_baru = np.array([pelanggan_A, pelanggan_B], dtype=float)
indeks = np.round((data_baru[:, 3] / 60 + data_baru[:, 5]) * NIM_2DIGIT / 100, 2)
data_baru = np.column_stack([data_baru, indeks])

print("Bentuk array:", data_baru.shape)
print(data_baru)

# Array dibungkus DataFrame hanya agar nama kolom sama dengan saat model dilatih
X_baru = pd.DataFrame(data_baru, columns=fitur)
prediksi = model.predict(X_baru)
peluang = model.predict_proba(X_baru)[:, 1]

hasil = pd.DataFrame({
    "Pelanggan": ["A", "B"],
    "Prediksi": np.where(prediksi == 1, "CHURN", "TIDAK CHURN"),
    "Peluang churn (%)": (peluang * 100).round(1),
})
display(hasil)

# **Interpretasi prediksi:** Pelanggan A punya pola yang sama dengan temuan di Tahap 2 (pernah komplain, tidak aktif, pemakaian rendah), dan model memprediksinya **churn**.
# Pelanggan B (aktif, tidak komplain, pemakaian tinggi) diprediksi **tetap berlangganan**. Jadi model menangkap pola yang masuk akal secara bisnis.

# ---
# # Catatan Penggunaan AI
#
# Sesuai ketentuan tugas, berikut catatan penggunaan bantuan AI.
#
# **Alat:** Claude (Anthropic) melalui Claude Code di VS Code / Antigravity IDE.
#
# ### Perintah (prompt) yang digunakan
# 1. *"Anda berperan sebagai analis data untuk mengolah satu dataset bertema telekomunikasi dan teknologi… (soal tugas lengkap)… buatkan juga partisi di link repo saya jangan digabungkan dengan folder sebelumnya"*
# 2. *"nim 101012500183"*: memberi dua digit terakhir NIM untuk fitur baru.
# 3. Pilihan saat AI bertanya: dataset **Iranian Churn (UCI)**, output **file Python + notebook, laporan IEEE, dan slide**.
#
# ### Bagian yang dibantu AI
# AI membantu menyusun kerangka kode, memilih dataset, memeriksa duplikat, dan menulis draf narasi. Semua angka di narasi diambil dari output kode yang benar-benar dijalankan.
#
# ### Penjelasan pemahaman kode
# | Kode | Pemahaman |
# |---|---|
# | `df.columns.str.replace(r"\s+", "_", regex=True)` | `\s+` adalah *regular expression* untuk "satu atau lebih spasi". Semua spasi di nama kolom diganti `_`. |
# | `df.duplicated().sum()` / `drop_duplicates()` | `duplicated()` memberi nilai True untuk baris yang sama persis dengan baris sebelumnya. `.sum()` menghitung jumlah True. `drop_duplicates()` menghapusnya. |
# | `np.where(kondisi, 1, 0)` | Jika kondisi benar hasilnya 1, jika salah 0. Dipakai untuk encoding biner. |
# | `groupby(...)["Churn"].mean()` | Karena Churn berisi 0/1, rata-ratanya sama dengan proporsi pelanggan churn di tiap kelompok. |
# | `pd.cut(..., bins=[0,10,20,...])` | Mengubah angka kontinu (bulan) menjadi kelompok rentang 1–10, 11–20, dan seterusnya. |
# | `pivot_table(index, columns, values, aggfunc="mean")` | Membuat tabel rata-rata dengan baris = kelompok langganan dan kolom = status churn. |
# | `train_test_split(..., test_size=0.2, stratify=y)` | Membagi data 80:20 dengan proporsi churn yang sama di data latih dan uji. |
# | `DecisionTreeClassifier(max_depth=5)` | Model pohon keputusan yang membuat aturan "jika–maka" hingga kedalaman 5 tingkat. |
# | `classification_report` | Menampilkan precision, recall, dan F1-score per kelas. |
# | `np.array([...])` + `np.column_stack` | Membuat array 2D (baris = pelanggan, kolom = fitur), lalu menambahkan satu kolom hasil hitungan. |
# | `predict_proba(X)[:, 1]` | Mengambil peluang kelas 1 (churn) untuk setiap baris. |
#
# ### Error yang muncul saat pengerjaan
# - `AttributeError: 'float' object has no attribute 'round'`: `accuracy_score()` mengembalikan `float` biasa, bukan objek NumPy/pandas, jadi tidak punya method `.round()`. **Perbaikan:** gunakan fungsi bawaan `round(nilai, 4)` atau format `f"{nilai:.3f}"`.
