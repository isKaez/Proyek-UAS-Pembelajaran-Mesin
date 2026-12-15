import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PERTANYAAN = {'Active': [('Q01',
             'Saya memahami materi lebih cepat ketika dapat mendiskusikannya atau mengerjakan sesuatu secara '
             'aktif.'),
            ('Q02',
             'Belajar bersama atau memecahkan masalah secara kolaboratif membantu saya memahami konsep.'),
            ('Q03', 'Saya suka mencoba segera setelah mendapatkan penjelasan baru.'),
            ('Q04', 'Saya sering memperoleh pemahaman ketika menjelaskan ide kepada orang lain.')],
 'Reflective': [('Q05',
                 'Saya lebih suka memikirkan materi secara mendalam sebelum membicarakan atau '
                 'menerapkannya.'),
                ('Q06', 'Saya membutuhkan waktu sendiri untuk memahami konsep baru.'),
                ('Q07', 'Saya cenderung mengamati dan menganalisis sebelum ikut mencoba.'),
                ('Q08', 'Saya lebih nyaman menyusun pemahaman secara internal sebelum berdiskusi.')],
 'Sensing': [('Q09', 'Saya lebih menyukai fakta, data, contoh nyata, dan prosedur yang jelas.'),
             ('Q10', 'Saya merasa terbantu ketika tugas memiliki langkah dan kriteria yang konkret.'),
             ('Q11', 'Saya cenderung memperhatikan detail dan kondisi praktis dari suatu masalah.'),
             ('Q12', 'Saya menyukai materi yang menunjukkan hubungan langsung dengan aplikasi nyata.')],
 'Intuitive': [('Q13',
                'Saya tertarik pada kemungkinan, pola, konsep baru, atau pendekatan yang belum biasa.'),
               ('Q14', 'Saya menikmati pertanyaan yang menuntut interpretasi dan pemikiran abstrak.'),
               ('Q15', 'Saya senang menemukan hubungan konseptual yang tidak langsung terlihat.'),
               ('Q16', 'Saya cukup nyaman dengan gagasan teoritis meskipun belum ada contoh praktisnya.')],
 'Visual': [('Q17', 'Diagram, grafik, peta konsep, dan representasi visual membantu saya memahami materi.'),
            ('Q18', 'Saya lebih cepat mengingat informasi ketika ditampilkan secara visual.'),
            ('Q19', 'Saya suka melihat hubungan antarkonsep melalui gambar atau skema.'),
            ('Q20', 'Saya merasa visualisasi membantu mengurangi kerumitan suatu topik.')],
 'Verbal': [('Q21', 'Penjelasan verbal atau teks tertulis membantu saya memahami materi dengan baik.'),
            ('Q22', 'Saya suka membaca uraian atau mendengarkan penjelasan rinci tentang suatu konsep.'),
            ('Q23',
             'Saya dapat membangun pemahaman dari penjelasan kata-kata tanpa selalu membutuhkan gambar.'),
            ('Q24', 'Saya sering mengandalkan catatan tertulis atau penjelasan lisan ketika belajar.')],
 'Sequential': [('Q25',
                 'Saya lebih nyaman belajar ketika materi disusun langkah demi langkah secara berurutan.'),
                ('Q26',
                 'Saya biasanya memahami bagian-bagian kecil terlebih dahulu sebelum melihat keseluruhan.'),
                ('Q27', 'Saya merasa progres belajar lebih mudah diikuti bila urutannya jelas.'),
                ('Q28', 'Saya suka menyelesaikan satu tahap sebelum beralih ke tahap berikutnya.')],
 'Global': [('Q29', 'Kadang saya baru memahami suatu topik ketika tiba-tiba melihat gambaran besarnya.'),
            ('Q30',
             'Saya dapat melompat antarbagian materi dan kemudian menghubungkannya menjadi satu pemahaman.'),
            ('Q31', 'Saya sering memerlukan gambaran keseluruhan sebelum detail-detailnya terasa bermakna.'),
            ('Q32',
             'Saya nyaman memahami materi melalui hubungan luas antar topik, meskipun urutannya tidak selalu '
             'linear.')]}

FITUR = [fitur for kelompok in PERTANYAAN.values() for fitur, _ in kelompok]
SKALA = [1, 2, 3, 4, 5]


@st.cache_resource
def load_models():
    """Memuat pipeline yang telah dilatih di notebook UAS."""
    klasifikasi = joblib.load(BASE_DIR / "Model_klasifikasi.joblib")
    regresi = joblib.load(BASE_DIR / "Model_regresi.joblib")

    for model in (klasifikasi, regresi):
        if list(model.feature_names_in_) != FITUR:
            raise ValueError("Urutan fitur model tidak sesuai Q01-Q32.")

    return klasifikasi, regresi


def input_kuesioner(prefix):
    """Menampilkan semua item dan mengumpulkan respons Likert."""
    jawaban = {}

    for dimensi, items in PERTANYAAN.items():
        st.subheader(dimensi)

        for fitur, teks in items:
            jawaban[fitur] = st.radio(
                f"{fitur}. {teks}",
                options=SKALA,
                index=None,
                horizontal=True,
                key=f"{prefix}_{fitur}"
            )

    return jawaban


def buat_input(jawaban):
    """Membentuk satu baris DataFrame dengan kolom yang sama saat training."""
    if set(jawaban) != set(FITUR):
        raise ValueError("Daftar fitur input tidak lengkap.")

    if any(jawaban[fitur] not in SKALA for fitur in FITUR):
        raise ValueError("Lengkapi semua jawaban dengan nilai 1-5.")

    return pd.DataFrame(
        [[jawaban[fitur] for fitur in FITUR]],
        columns=FITUR,
        dtype=int
    )


def main():
    st.set_page_config(
        page_title="Preferensi Belajar dan Prediksi IPK",
        layout="centered"
    )

    st.title("Preferensi Belajar dan Prediksi IPK")
    st.write("Framework Felder–Silverman · UAS Pembelajaran Mesin")

    try:
        model_klasifikasi, model_regresi = load_models()
    except Exception as error:
        st.error(
            "Model tidak dapat dimuat. Pastikan kedua file Joblib tersedia"
            "dan versi library sesuai requirements.txt."
        )
        st.caption(str(error))
        st.stop()

    st.caption(
        "Skala jawaban: 1 = Sangat Tidak Setuju · 2 = Tidak Setuju ·"
        "3 = Netral · 4 = Setuju · 5 = Sangat Setuju"
    )

    tab_a, tab_b = st.tabs(["Klasifikasi", "Regresi IPK"])

    with tab_a:
        st.header("Klasifikasi Preferensi Belajar")
        st.caption("Model: Support Vector Machine (SVM)")
        st.write("Jawab seluruh 32 pernyataan sesuai preferensi belajarmu.")

        with st.form("form_klasifikasi"):
            jawaban_a = input_kuesioner("klasifikasi")
            submit_a = st.form_submit_button("Prediksi Preferensi Belajar")

        if submit_a:
            try:
                X = buat_input(jawaban_a)
            except ValueError as error:
                st.warning(str(error))
            else:
                hasil = model_klasifikasi.predict(X)[0]
                penjelasan = {
                    "Active": "Cenderung menyukai diskusi dan aktivitas langsung.",
                    "Reflective": "Cenderung menyukai refleksi dan pemikiran sebelum mencoba.",
                    "Setara": "Kecenderungan aktif dan reflektif relatif seimbang."
                }

                st.success(f"Hasil klasifikasi: {hasil}")
                st.write(penjelasan.get(hasil, ""))
                st.caption(
                    "Prediksi merupakan kategori operasional instrumen kelas,"
                    "bukan diagnosis atau ukuran kemampuan belajar."
                )


    with tab_b:
        st.header("Regresi Prediksi IPK")
        st.caption("Model: Random Forest Regressor")
        st.write("Jawab seluruh 32 pernyataan untuk memperoleh estimasi IPK.")

        with st.form("form_regresi"):
            jawaban_b = input_kuesioner("regresi")
            submit_b = st.form_submit_button("Prediksi IPK")

        if submit_b:
            try:
                X = buat_input(jawaban_b)
            except ValueError as error:
                st.warning(str(error))
            else:
                hasil = float(model_regresi.predict(X)[0])
                st.metric("Hasil Prediksi IPK", f"{hasil:.2f}")

                if not 0 <= hasil <= 4:
                    st.warning("Prediksi berada di luar rentang IPK 0–4.")

                st.info(
                    "Prediksi ini bukan IPK resmi atau jaminan akademik."
                    "Model memiliki keterbatasan dalam menjelaskan variasi IPK."
                )
                st.caption(
                    "Pada test set UAS, Random Forest Regressor memiliki"
                    "MAE 0,3673 dan R² -0,0239; belum mengungguli baseline."
                )


if __name__ == "__main__":
    main()
