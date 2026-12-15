# UAS Tahap 1 (Klasifikasi & Regresi)
Framework: Felder–Silverman (32 item AX:CC, Likert 1–5).

# Menjalankan notebook di VS Code/Jupyter
1. Ekstrak folder ZIP.
2. Salin file Excel survei yang diberikan dosen, `Survei_Gaya_Belajar_IPS_IPK_NO_PII.xlsx` (atau nama dengan akhiran (1)), ke folder yang sama dengan kedua notebook. File mentah tidak disertakan dalam ZIP.
3. Buat virtual environment menggunakan Python 3.11 atau 3.12:
   Windows: `python -m venv .venv`, lalu `.venv\Scripts\activate`.
4. Instal dependensi: `pip install -r requirements.txt`.
5. Pilih kernel virtual environment di VS Code/Jupyter.
6. Run All pada Notebook_A_Klasifikasi.ipynb dan Notebook_B_Regresi_IPK.ipynb.
7. Kedua notebook menghasilkan dataset dan model Joblib secara otomatis.

# Struktur
- Notebook_A_Klasifikasi.ipynb & Notebook_B_Regresi_IPK.ipynb: EDA, cleaning, training, evaluasi.
- Dataset_klasifikasi.csv & Dataset_regresi.csv: dataset akhir untuk modeling.
- Model_klasifikasi.joblib & Model_regresi.joblib: pipeline model terpilih.
- app.py, requirements.txt, README.md: Aplikasi Streamlit dan petunjuk menjalankannya
- Laporan_UAS.pdf:  Ringkasan gabungan ±4–6 halaman: EDA, pilihan fitur/target, hasil model, grafik,analisis, keterbatasan, kontribusi anggota
- anggota_dan_tautan.txt: Nama anggota, pembagian tugas, repository dan tautan aplikasi


Klasifikasi memakai profil unik untuk mencegah pola X identik di train dan test. Regresi mempertahankan responden berbeda dengan profil X identik, karena IPK merupakan pengukuran individual. IPK nol yang tidak terverifikasi disisihkan secara konservatif. Model dipilih dari CV training, bukan dari test.

