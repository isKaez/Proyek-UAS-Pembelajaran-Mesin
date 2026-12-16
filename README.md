# UAS Pembelajaran Mesin (Klasifikasi & Regresi)

Framework: Felder–Silverman (32 item AX:CC, Likert 1–5).

Proyek ini mencakup klasifikasi preferensi belajar menggunakan SVM dan Random Forest, serta prediksi IPK menggunakan Linear Regression dan Random Forest.

## Menjalankan Notebook di VS Code/Jupyter

1. Ekstrak folder ZIP.
2. Salin file Excel survei `Survei_Gaya_Belajar_IPS_IPK_NO_PII.xlsx` (atau nama dengan akhiran (1)) ke folder yang sama dengan kedua notebook. File mentah tidak disertakan dalam ZIP.
3. Buat virtual environment menggunakan Python 3.11 atau 3.12:
   - `python -m venv .venv`
   - `.venv\Scripts\activate`
4. Instal dependensi: `pip install -r requirements.txt`.
5. Pilih kernel virtual environment di VS Code/Jupyter.
6. Jalankan Run All pada `Notebook_A_Klasifikasi.ipynb` dan `Notebook_B_Regresi_IPK.ipynb`.
7. Kedua notebook menghasilkan dataset dan model Joblib secara otomatis.

## Menjalankan Aplikasi Streamlit

1. Pastikan seluruh dependensi telah terinstal.
2. Pastikan file `app.py` dan kedua model Joblib berada dalam folder yang sama.
3. Jalankan perintah berikut melalui terminal:

   `streamlit run app.py`

4. Buka aplikasi melalui alamat localhost yang ditampilkan pada terminal.

## Struktur File

- `Notebook_A_Klasifikasi.ipynb`: EDA, preprocessing, training, dan evaluasi klasifikasi.
- `Notebook_B_Regresi_IPK.ipynb`: EDA, preprocessing, training, dan evaluasi regresi.
- `Dataset_klasifikasi.csv` dan `Dataset_regresi.csv`: dataset akhir untuk pemodelan.
- `Model_klasifikasi.joblib` dan `Model_regresi.joblib`: model terpilih.
- `app.py`: aplikasi Streamlit.
- `requirements.txt`: daftar dependensi.
- `README.md`: petunjuk menjalankan proyek.
- `Laporan_UAS.pdf`: ringkasan gabungan EDA, pemilihan fitur dan target, hasil model, grafik, analisis, keterbatasan, serta kontribusi anggota.
- `anggota_dan_tautan.txt`: identitas anggota, pembagian kontribusi, repository, dan tautan aplikasi.

## Catatan Pemodelan

Klasifikasi menggunakan profil unik untuk mencegah pola X identik pada data training dan testing. Regresi mempertahankan responden berbeda dengan profil X identik karena IPK merupakan pengukuran individual. IPK nol yang tidak terverifikasi dikeluarkan secara konservatif. Model dipilih berdasarkan hasil cross-validation pada data training, bukan berdasarkan hasil testing.

## Tautan Proyek

- Repository GitHub: https://github.com/isKaez/Proyek-UAS-Pembelajaran-Mesin
- Aplikasi Streamlit: https://proyek-uas-pembelajaran-mesin-kelp-aba.streamlit.app/
