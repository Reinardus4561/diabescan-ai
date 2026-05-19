import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------------------------
# 1. KONFIGURASI HALAMAN & TEMA
# ----------------------------------------------------
st.set_page_config(
    page_title="DiabeScan AI - Klasifikasi & Analisis Risiko Diabetes",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Kustomisasi CSS untuk Gaya Premium (Glassmorphism & HSL Colors)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Utama Gradient */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0d9488 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(to right, #38bdf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.2rem;
        opacity: 0.9;
        font-weight: 300;
    }
    
    /* Kartu Metrik Kustom */
    .metric-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        border-left: 5px solid #0d9488;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.1);
    }
    .dark-mode .metric-card {
        background: #1e293b;
        color: white;
    }
    
    /* Kartu Hasil Prediksi */
    .result-card {
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
        font-weight: 600;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
    }
    .result-low {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .result-medium {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .result-high {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Tombol Kustom */
    .stButton>button {
        background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.6rem 2rem !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 15px rgba(13, 148, 136, 0.3) !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(13, 148, 136, 0.4) !important;
    }
    
    /* Indikator Rekomendasi */
    .recommendation-item {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 0.8rem 1.2rem;
        margin-bottom: 0.8rem;
        border-radius: 0 10px 10px 0;
        font-size: 0.95rem;
    }
    .recommendation-danger {
        border-left-color: #ef4444;
        background: #fef2f2;
    }
    .recommendation-warning {
        border-left-color: #f59e0b;
        background: #fffbeb;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 2. FUNGSI PEMBANTU (HELPERS)
# ----------------------------------------------------
@st.cache_resource
def load_ml_assets():
    """Memuat model, scaler, dan dataset untuk meminimalkan latensi."""
    model = None
    scaler = None
    df = None
    metrics = None
    
    # Periksa keberadaan berkas
    if os.path.exists("diabetes_model.pkl"):
        model = joblib.load("diabetes_model.pkl")
    if os.path.exists("scaler.pkl"):
        scaler = joblib.load("scaler.pkl")
    if os.path.exists("diabetes.csv"):
        df = pd.read_csv("diabetes.csv")
    if os.path.exists("model_metrics.json"):
        with open("model_metrics.json", "r") as f:
            metrics = json.load(f)
            
    return model, scaler, df, metrics

# Memuat aset
model, scaler, df, metrics = load_ml_assets()

# Jika model belum terlatih, berikan petunjuk di UI
if model is None or scaler is None or df is None:
    st.error("⚠️ Model Machine Learning atau dataset belum siap!")
    st.info("💡 Jalankan skrip `train_model.py` terlebih dahulu untuk melatih model dan membuat dataset.")
    if st.button("🚀 Jalankan Pelatihan Model Sekarang (train_model.py)"):
        with st.spinner("Melatih model... Mohon tunggu..."):
            try:
                import subprocess
                result = subprocess.run(["python", "train_model.py"], capture_output=True, text=True)
                st.success("Model berhasil dilatih!")
                # Muat ulang aset
                st.cache_resource.clear()
                model, scaler, df, metrics = load_ml_assets()
                st.rerun()
            except Exception as e:
                st.error(f"Gagal melatih model otomatis: {e}")
    st.stop()

# ----------------------------------------------------
# 3. INTERFACE UTAMA (HERO HEADER)
# ----------------------------------------------------
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🩺 DiabeScan AI</div>
    <div class="hero-subtitle">Platform Cerdas Pendeteksi Dini & Analisis Risiko Penyakit Diabetes Berbasis Machine Learning</div>
</div>
""", unsafe_allow_html=True)

# Sidebar Navigasi
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2874/2874802.png", width=90)
st.sidebar.markdown("<h2 style='text-align: center; margin-bottom: 1.5rem;'>Navigasi Menu</h2>", unsafe_allow_html=True)
menu = st.sidebar.radio(
    "Pilih Fitur Aplikasi:",
    ["🏠 Beranda & Eksplorasi Data", "🩺 Prediksi Mandiri (Pasien)", "📁 Prediksi Massal (Unggah CSV)", "📊 Analisis Performa Model ML"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 💡 Tentang Sistem
DiabeScan AI menggunakan algoritma **Random Forest Classifier** yang dilatih di atas dataset medis *Pima Indians Diabetes* untuk mengidentifikasi kemungkinan seseorang mengidap diabetes berdasarkan 8 indikator klinis utama.
""")
st.sidebar.info("Model Accuracy: **{:.2f}%**".format(metrics['accuracy'] * 100))

# ----------------------------------------------------
# HALAMAN 1: BERANDA & EKSPLORASI DATA
# ----------------------------------------------------
if menu == "🏠 Beranda & Eksplorasi Data":
    st.markdown("### 📊 Ringkasan Dataset & Analisis Demografis")
    st.write("Eksplorasi dataset medis historis (Pima Indians Diabetes) yang digunakan untuk melatih sistem cerdas ini.")
    
    # Tampilkan Metric Cards menggunakan HTML kustom
    total_patients = len(df)
    positive_cases = len(df[df['Outcome'] == 1])
    negative_cases = len(df[df['Outcome'] == 0])
    positive_rate = (positive_cases / total_patients) * 100
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #3b82f6;">
            <h5 style="color: #64748b; margin:0;">Total Sampel Medis</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.2rem; font-weight: 700; color: #1e293b;">{total_patients} Pasien</h2>
            <p style="color: #64748b; margin:0; font-size: 0.85rem;">Populasi wanita keturunan Pima Indians</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #ef4444;">
            <h5 style="color: #64748b; margin:0;">Positif Diabetes (Outcome 1)</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.2rem; font-weight: 700; color: #b91c1c;">{positive_cases} Pasien</h2>
            <p style="color: #ef4444; margin:0; font-size: 0.85rem; font-weight: 500;">Proporsi: {positive_rate:.1f}% dari data</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #10b981;">
            <h5 style="color: #64748b; margin:0;">Negatif Diabetes (Outcome 0)</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.2rem; font-weight: 700; color: #047857;">{negative_cases} Pasien</h2>
            <p style="color: #10b981; margin:0; font-size: 0.85rem; font-weight: 500;">Proporsi: {100 - positive_rate:.1f}% dari data</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    
    # Grafik Distribusi
    st.markdown("#### 📈 Visualisasi & Distribusi Parameter Medis")
    col_feat, col_chart = st.columns([1, 2.5])
    
    with col_feat:
        st.write("Pilih parameter medis di bawah ini untuk melihat bagaimana nilainya terdistribusi antara pasien yang sehat dan pasien diabetes:")
        selected_feature = st.selectbox(
            "Parameter Medis:",
            options=[
                ('Pregnancies', 'Jumlah Kehamilan'),
                ('Glucose', 'Kadar Glukosa Plasma (2 Jam)'),
                ('BloodPressure', 'Tekanan Darah Diastolik (mmHg)'),
                ('SkinThickness', 'Ketebalan Lipatan Kulit (mm)'),
                ('Insulin', 'Kadar Insulin Serum (mu U/ml)'),
                ('BMI', 'Indeks Massa Tubuh (BMI)'),
                ('DiabetesPedigreeFunction', 'Skor Silsilah Riwayat Diabetes'),
                ('Age', 'Usia (Tahun)')
            ],
            format_func=lambda x: x[1]
        )
        
        # Penjelasan medis singkat mengenai fitur yang dipilih
        desc_dict = {
            'Pregnancies': "Jumlah kehamilan sering dihubungkan dengan risiko diabetes gestasional yang dapat berlanjut menjadi diabetes tipe 2 di kemudian hari.",
            'Glucose': "Konsentrasi glukosa plasma 2 jam setelah tes toleransi glukosa oral. Ini adalah indikator paling kritis dalam mendiagnosis diabetes.",
            'BloodPressure': "Tekanan darah diastolik (batas bawah). Tekanan darah tinggi memperparah risiko komplikasi kardiovaskular pada penderita diabetes.",
            'SkinThickness': "Ketebalan lipatan kulit trisep digunakan untuk memprediksi lemak tubuh. Pada diabetes tipe 2, resistensi insulin sering dikaitkan dengan lemak tubuh berlebih.",
            'Insulin': "Kadar hormon insulin 2 jam setelah makan. Kadar insulin yang sangat tinggi menunjukkan resistensi insulin, sementara kadar rendah menunjukkan kerusakan sel beta pankreas.",
            'BMI': "Indeks Massa Tubuh (Berat Badan kg / Tinggi Badan m²). BMI > 25 (overweight) atau > 30 (obesitas) adalah faktor risiko utama diabetes.",
            'DiabetesPedigreeFunction': "Skor kalkulasi genetika yang memperhitungkan riwayat diabetes pada anggota keluarga dekat. Semakin tinggi skor, semakin besar pengaruh keturunan.",
            'Age': "Usia pasien dalam tahun. Risiko terkena diabetes melitus tipe 2 cenderung meningkat seiring bertambahnya usia, terutama di atas 30 tahun."
        }
        st.info(f"💡 **Penjelasan Medis:** {desc_dict[selected_feature[0]]}")
        
    with col_chart:
        # Histogram Distribusi dengan Plotly
        fig = px.histogram(
            df, 
            x=selected_feature[0], 
            color='Outcome',
            color_discrete_map={0: '#10b981', 1: '#ef4444'},
            labels={'Outcome': 'Kondisi Pasien', selected_feature[0]: selected_feature[1]},
            marginal='box',
            barmode='overlay',
            opacity=0.7,
            title=f"Distribusi {selected_feature[1]} Berdasarkan Hasil Diagnosis"
        )
        fig.update_layout(
            legend=dict(
                title="Status Pasien",
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99
            ),
            legend_title_text="Keterangan",
            xaxis_title=selected_feature[1],
            yaxis_title="Frekuensi Pasien",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        # Ganti nama label legenda
        newnames = {'0': 'Sehat (Negatif)', '1': 'Diabetes (Positif)'}
        fig.for_each_trace(lambda t: t.update(name = newnames[t.name]))
        st.plotly_chart(fig, use_container_width=True)

    # Menampilkan Matriks Korelasi Fitur
    st.write("")
    st.markdown("#### 🧬 Peta Korelasi Antar Indikator Medis (Correlation Matrix)")
    
    corr = df.corr()
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        title="Korelasi Pearson Antar Parameter Medis"
    )
    fig_corr.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# ----------------------------------------------------
# HALAMAN 2: PREDIKSI MANDIRI (PASIEN)
# ----------------------------------------------------
elif menu == "🩺 Prediksi Mandiri (Pasien)":
    st.markdown("### 🩺 Deteksi & Kalkulator Risiko Diabetes Mandiri")
    st.write("Isi data klinis pasien di bawah ini. Model Machine Learning akan menganalisis risiko Anda secara personal.")
    
    # Pisahkan input menjadi kategori agar rapi dan tidak memusingkan
    st.markdown("#### 📋 Formulir Parameter Klinis Pasien")
    
    with st.form("diabetes_prediction_form"):
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown("##### 🧬 Data Vital & Demografi")
            pregnancies = st.slider("Jumlah Kehamilan (Pregnancies):", min_value=0, max_value=17, value=1, step=1,
                                    help="Jumlah kehamilan yang pernah dijalani.")
            age = st.slider("Usia Pasien (Age) - Tahun:", min_value=21, max_value=90, value=30, step=1,
                            help="Usia pasien saat ini.")
            bmi = st.slider("Indeks Massa Tubuh (BMI):", min_value=10.0, max_value=60.0, value=28.0, step=0.1,
                            help="Berat Badan (kg) / [Tinggi Badan (m)]^2")
            blood_pressure = st.slider("Tekanan Darah Diastolik (mmHg):", min_value=40, max_value=130, value=72, step=1,
                                       help="Batas tekanan darah bawah (mmHg). Normalnya berkisar antara 60-80 mmHg.")
            
        with col_right:
            st.markdown("##### 🔬 Hasil Tes Laboratorium")
            glucose = st.slider("Kadar Glukosa Plasma (Glucose) - mg/dL:", min_value=40, max_value=200, value=110, step=1,
                                help="Kadar gula darah setelah 2 jam puasa/oral test. Nilai normal di bawah 140 mg/dL.")
            skin_thickness = st.slider("Ketebalan Kulit Trisep (Skin Thickness) - mm:", min_value=5, max_value=80, value=23, step=1,
                                       help="Ketebalan lipatan kulit bagian trisep lengan atas untuk indikator lemak bawah kulit.")
            insulin = st.slider("Kadar Insulin Serum (Insulin) - mu U/ml:", min_value=10, max_value=800, value=80, step=1,
                                help="Kadar insulin dalam darah. Nilai normal berkisar antara 15-276 mu U/ml pasca oral test.")
            diabetes_pedigree = st.slider("Skor Silsilah Diabetes (Pedigree Function):", min_value=0.08, max_value=2.50, value=0.47, step=0.01,
                                          help="Skor riwayat keluarga yang menderita diabetes. Semakin tinggi skor, semakin kuat faktor genetik keluarga.")
            
        submit_button = st.form_submit_button("🚀 Prediksi & Analisis Risiko")
        
    if submit_button:
        # Susun data masukan pasien
        input_data = pd.DataFrame({
            'Pregnancies': [pregnancies],
            'Glucose': [glucose],
            'BloodPressure': [blood_pressure],
            'SkinThickness': [skin_thickness],
            'Insulin': [insulin],
            'BMI': [bmi],
            'DiabetesPedigreeFunction': [diabetes_pedigree],
            'Age': [age]
        })
        
        # 1. Standardisasi fitur input menggunakan scaler.pkl yang telah dimuat
        input_scaled = scaler.transform(input_data)
        
        # 2. Lakukan Prediksi
        pred = model.predict(input_scaled)[0]
        pred_proba = model.predict_proba(input_scaled)[0][1] # Ambil probabilitas kelas 1 (Diabetes)
        
        st.markdown("---")
        st.markdown("### 🔍 Hasil Analisis Diagnostik AI")
        
        res_col, gauge_col = st.columns([1.5, 1])
        
        with res_col:
            # Tentukan kategori risiko
            prob_percent = pred_proba * 100
            
            if prob_percent < 30:
                risk_class = "result-low"
                risk_label = "🟢 RISIKO RENDAH (NEGATIF DIABETES)"
                risk_desc = f"Berdasarkan parameter klinis yang dimasukkan, probabilitas Anda terkena diabetes adalah sebesar **{prob_percent:.1f}%**. Kondisi tubuh Anda berada di zona aman."
            elif 30 <= prob_percent < 70:
                risk_class = "result-medium"
                risk_label = "🟡 RISIKO SEDANG (WASPADA)"
                risk_desc = f"Analisis AI mendeteksi probabilitas risiko diabetes sebesar **{prob_percent:.1f}%**. Ada indikator medis yang berada di atas ambang batas normal. Anda disarankan melakukan pemantauan diet dan gaya hidup."
            else:
                risk_class = "result-high"
                risk_label = "🔴 RISIKO TINGGI (POSITIF DIABETES)"
                risk_desc = f"Peringatan! Analisis AI mendeteksi probabilitas risiko diabetes sebesar **{prob_percent:.1f}%**. Hasil menunjukkan kecenderungan tinggi mengidap Diabetes Melitus. Sangat disarankan berkonsultasi dengan Dokter Spesialis Penyakit Dalam."
                
            # Kartu hasil custom
            st.markdown(f"""
            <div class="result-card {risk_class}">
                <h3 style="margin: 0; color: white; font-weight: 700; font-size:1.6rem;">{risk_label}</h3>
                <p style="margin: 0.8rem 0 0 0; font-size: 1.05rem; font-weight: 300; line-height: 1.5; color: rgba(255,255,255,0.95);">{risk_desc}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Berikan rekomendasi kesehatan dinamis berdasarkan faktor pemicu utama pasien
            st.markdown("#### 🩺 Rekomendasi Kesehatan Spesifik Anda:")
            
            has_recommendations = False
            
            if glucose > 140:
                st.markdown("""
                <div class="recommendation-item recommendation-danger">
                    <strong>⚠️ Glukosa Plasma Sangat Tinggi ({:.0f} mg/dL):</strong> Kadar gula Anda berada di atas ambang batas toleransi (140 mg/dL). Batasi konsumsi karbohidrat olahan, gula sederhana, dan segera konsultasikan tes HbA1c ke laboratorium.
                </div>
                """.format(glucose), unsafe_allow_html=True)
                has_recommendations = True
                
            if bmi > 25.0:
                st.markdown("""
                <div class="recommendation-item recommendation-warning">
                    <strong>⚠️ Kelebihan Berat Badan / BMI ({:.1f}):</strong> BMI Anda berada di kategori overweight/obesitas. Penurunan berat badan sebesar 5-7% secara bertahap melalui defisit kalori sehat terbukti dapat menurunkan risiko diabetes tipe 2 hingga 58%.
                </div>
                """.format(bmi), unsafe_allow_html=True)
                has_recommendations = True
                
            if blood_pressure > 80:
                st.markdown("""
                <div class="recommendation-item recommendation-warning">
                    <strong>⚠️ Tekanan Darah Tinggi ({:.0f} mmHg):</strong> Tekanan darah Anda tinggi, yang meningkatkan beban kerja jantung. Batasi asumsi garam maksimal 1 sendok teh per hari, dan perbanyak makanan kaya kalium (sayuran hijau, pisang).
                </div>
                """.format(blood_pressure), unsafe_allow_html=True)
                has_recommendations = True
                
            if age > 45 and pred_proba > 0.4:
                st.markdown("""
                <div class="recommendation-item recommendation-warning">
                    <strong>⚠️ Usia di atas 45 Tahun:</strong> Risiko diabetes meningkat secara alami karena penurunan massa otot dan efektivitas insulin tubuh. Tingkatkan latihan kekuatan otot (strength training) minimal 2x seminggu untuk mengoptimalkan metabolisme gula.
                </div>""", unsafe_allow_html=True)
                has_recommendations = True
                
            if not has_recommendations:
                st.markdown("""
                <div class="recommendation-item" style="border-left-color: #10b981; background: #f0fdf4;">
                    <strong>✅ Luar Biasa!</strong> Seluruh parameter klinis utama Anda (Glukosa, BMI, Tekanan Darah) berada dalam batas optimal. Pertahankan pola makan bernutrisi seimbang dan lakukan olahraga kardio rutin minimal 150 menit seminggu.
                </div>
                """, unsafe_allow_html=True)
                
        with gauge_col:
            # Grafik Gauge Meter Risk menggunakan Plotly Graph Objects
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_percent,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Skor Probabilitas Risiko (%)", 'font': {'size': 18, 'family': 'Outfit'}},
                number = {'suffix': "%", 'font': {'size': 36, 'color': '#1e293b', 'family': 'Outfit'}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                    'bar': {'color': "#0f172a", 'thickness': 0.25},
                    'bgcolor': "#e2e8f0",
                    'borderwidth': 1,
                    'bordercolor': "#cbd5e1",
                    'steps': [
                        {'range': [0, 30], 'color': '#a7f3d0'},
                        {'range': [30, 70], 'color': '#fde68a'},
                        {'range': [70, 100], 'color': '#fca5a5'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': prob_percent
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=320,
                margin=dict(l=30, r=30, t=50, b=10)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        # Perbandingan Visual dengan Pasien Sehat vs Diabetes
        st.write("")
        st.markdown("#### 📊 Perbandingan Parameter Klinis Anda Terhadap Rata-Rata Populasi")
        st.write("Grafik di bawah ini membandingkan data Anda dengan rata-rata (median) penderita diabetes dan orang sehat dari dataset historis:")
        
        # Hitung median populasi sehat dan sakit
        median_sehat = df[df['Outcome'] == 0].median()
        median_sakit = df[df['Outcome'] == 1].median()
        
        # Normalisasi fitur untuk visualisasi radar/bar agar seimbang skalanya
        features_to_compare = ['Glucose', 'BloodPressure', 'BMI', 'Age', 'Insulin']
        user_vals = [glucose, blood_pressure, bmi, age, insulin]
        sehat_vals = [median_sehat[f] for f in features_to_compare]
        sakit_vals = [median_sakit[f] for f in features_to_compare]
        
        # Buat grafik batang komparatif berkelompok
        fig_comp = go.Figure()
        
        fig_comp.add_trace(go.Bar(
            x=features_to_compare,
            y=user_vals,
            name='Parameter Anda',
            marker_color='#3b82f6'
        ))
        fig_comp.add_trace(go.Bar(
            x=features_to_compare,
            y=sehat_vals,
            name='Rata-Rata Sehat (Negatif)',
            marker_color='#10b981'
        ))
        fig_comp.add_trace(go.Bar(
            x=features_to_compare,
            y=sakit_vals,
            name='Rata-Rata Diabetes (Positif)',
            marker_color='#ef4444'
        ))
        
        fig_comp.update_layout(
            barmode='group',
            xaxis_title='Parameter Medis',
            yaxis_title='Nilai Parameter',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_comp, use_container_width=True)

# ----------------------------------------------------
# HALAMAN 3: PREDIKSI MASSAL (BATCH)
# ----------------------------------------------------
elif menu == "📁 Prediksi Massal (Unggah CSV)":
    st.markdown("### 📁 Prediksi Risiko Diabetes Massal (Batch Prediction)")
    st.write("Unggah berkas CSV berisi data klinis beberapa pasien sekaligus untuk mendeteksi risiko secara masal. Hasil analisis dapat diekspor kembali.")
    
    # Grid petunjuk
    col_info, col_sample = st.columns([2, 1.2])
    
    with col_info:
        st.markdown("""
        ##### 📝 Format Kolom yang Diperlukan dalam CSV:
        Berkas CSV Anda harus memiliki kolom-kolom berikut dengan nama yang tepat:
        * `Pregnancies` (Jumlah kehamilan)
        * `Glucose` (Glukosa plasma)
        * `BloodPressure` (Tekanan darah)
        * `SkinThickness` (Ketebalan kulit trisep)
        * `Insulin` (Kadar insulin darah)
        * `BMI` (Indeks massa tubuh)
        * `DiabetesPedigreeFunction` (Skor silsilah genetika)
        * `Age` (Usia)
        """)
        
    with col_sample:
        st.markdown("##### 📥 Unduh Berkas Contoh CSV:")
        st.write("Gunakan contoh format berkas di bawah ini jika Anda belum memiliki data siap uji:")
        
        # Generate sample CSV
        sample_df = pd.DataFrame({
            'Pregnancies': [2, 8, 1, 0, 5],
            'Glucose': [110, 168, 85, 189, 137],
            'BloodPressure': [72, 84, 66, 92, 40],
            'SkinThickness': [23, 0, 29, 33, 35],
            'Insulin': [80, 0, 0, 300, 168],
            'BMI': [28.2, 37.8, 26.6, 31.2, 43.1],
            'DiabetesPedigreeFunction': [0.47, 0.63, 0.35, 0.58, 2.28],
            'Age': [30, 45, 22, 29, 33]
        })
        
        csv_data = sample_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Unduh Contoh Template CSV",
            data=csv_data,
            file_name="contoh_data_pasien.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    st.write("")
    st.markdown("---")
    st.markdown("#### 📂 Unggah File CSV Pasien Anda")
    
    uploaded_file = st.file_uploader("Pilih file CSV medis pasien:", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Baca data
            user_csv = pd.read_csv(uploaded_file)
            
            # Verifikasi kolom
            required_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
            missing_cols = [col for col in required_cols if col not in user_csv.columns]
            
            if len(missing_cols) > 0:
                st.error(f"❌ Berkas CSV tidak valid! Kolom berikut hilang: {', '.join(missing_cols)}")
            else:
                st.success("✅ Berkas berhasil dimuat! Memulai analisis prediktif...")
                
                # Preprocessing: Imputasi nilai 0 sama seperti di skrip latih model
                processed_csv = user_csv.copy()
                zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
                for col in zero_cols:
                    # Ganti 0 dengan median keseluruhan dari dataset latih untuk menjaga objektivitas
                    median_val = df[col].median()
                    processed_csv[col] = processed_csv[col].replace(0, median_val)
                    # Isi juga baris kosong (NaN) dengan median
                    processed_csv[col] = processed_csv[col].fillna(median_val)
                    
                # standardisasi data dengan scaler.pkl
                csv_scaled = scaler.transform(processed_csv[required_cols])
                
                # Jalankan prediksi
                predictions = model.predict(csv_scaled)
                probabilities = model.predict_proba(csv_scaled)[:, 1]
                
                # Gabungkan hasil prediksi ke tabel asli user
                user_csv['Prediksi AI'] = np.where(predictions == 1, '🔴 Positif Diabetes', '🟢 Sehat (Negatif)')
                user_csv['Probabilitas Risiko (%)'] = np.round(probabilities * 100, 2)
                
                # Tampilkan pie chart ringkasan hasil
                c_chart, c_table = st.columns([1.2, 2.5])
                
                with c_chart:
                    st.markdown("##### 📊 Proporsi Risiko Pasien")
                    positive_count = int(np.sum(predictions == 1))
                    negative_count = int(np.sum(predictions == 0))
                    
                    fig_pie = px.pie(
                        names=['Diabetes (Positif)', 'Sehat (Negatif)'],
                        values=[positive_count, negative_count],
                        color=['Diabetes (Positif)', 'Sehat (Negatif)'],
                        color_discrete_map={'Diabetes (Positif)': '#ef4444', 'Sehat (Negatif)': '#10b981'},
                        hole=0.4
                    )
                    fig_pie.update_layout(
                        showlegend=True, 
                        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
                        margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                with c_table:
                    st.markdown("##### 📋 Tabel Hasil Prediksi Deteksi Pasien")
                    st.dataframe(user_csv, use_container_width=True)
                    
                # Tombol unduh hasil klasifikasi
                res_csv = user_csv.to_csv(index=False).encode('utf-8')
                
                st.download_button(
                    label="💾 Unduh Hasil Analisis AI Lengkap (.CSV)",
                    data=res_csv,
                    file_name="hasil_analisis_diabetes_ai.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses berkas CSV: {e}")

# ----------------------------------------------------
# HALAMAN 4: ANALISIS KINERJA MODEL ML
# ----------------------------------------------------
elif menu == "📊 Analisis Performa Model ML":
    st.markdown("### 📊 Laporan & Transparansi Performa Model Machine Learning")
    st.write("Lihat bagaimana performa model **Random Forest Classifier** kami diuji menggunakan data uji (testing set) independen.")
    
    # 4 Metrik Utama Grid
    c_acc, c_pre, c_rec, c_f1 = st.columns(4)
    with c_acc:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #3b82f6; text-align: center;">
            <h5 style="color: #64748b; margin:0; font-size:0.9rem;">Akurasi (Accuracy)</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.3rem; font-weight: 700; color: #1e3a8a;">{metrics['accuracy'] * 100:.2f}%</h2>
            <p style="color: #64748b; margin:0; font-size: 0.8rem;">Ketepatan prediksi keseluruhan</p>
        </div>
        """, unsafe_allow_html=True)
    with c_pre:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #a855f7; text-align: center;">
            <h5 style="color: #64748b; margin:0; font-size:0.9rem;">Presisi (Precision)</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.3rem; font-weight: 700; color: #6b21a8;">{metrics['precision'] * 100:.2f}%</h2>
            <p style="color: #64748b; margin:0; font-size: 0.8rem;">Minimalkan alarm palsu (false alarm)</p>
        </div>
        """, unsafe_allow_html=True)
    with c_rec:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #ef4444; text-align: center;">
            <h5 style="color: #64748b; margin:0; font-size:0.9rem;">Sensitivitas (Recall)</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.3rem; font-weight: 700; color: #991b1b;">{metrics['recall'] * 100:.2f}%</h2>
            <p style="color: #64748b; margin:0; font-size: 0.8rem;">Kemampuan mendeteksi orang sakit</p>
        </div>
        """, unsafe_allow_html=True)
    with c_f1:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #10b981; text-align: center;">
            <h5 style="color: #64748b; margin:0; font-size:0.9rem;">Skor F1 (F1-Score)</h5>
            <h2 style="margin: 0.5rem 0; font-size: 2.3rem; font-weight: 700; color: #065f46;">{metrics['f1_score'] * 100:.2f}%</h2>
            <p style="color: #64748b; margin:0; font-size: 0.8rem;">Keseimbangan presisi & recall</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    st.markdown("---")
    
    # Grafik Pentingnya Fitur & Confusion Matrix
    col_left_m, col_right_m = st.columns(2)
    
    with col_left_m:
        st.markdown("#### 🎯 Faktor Penentu Utama Diabetes (Feature Importance)")
        st.write("Skor pentingnya parameter klinis menunjukkan faktor apa yang paling dipertimbangkan oleh AI dalam mendiagnosis diabetes:")
        
        # Susun feature importance dataframe
        fi = metrics['feature_importance']
        fi_df = pd.DataFrame({
            'Parameter': list(fi.keys()),
            'Tingkat Pengaruh': list(fi.values())
        }).sort_values(by='Tingkat Pengaruh', ascending=True)
        
        # Terjemahkan nama parameter ke Bahasa Indonesia untuk kemudahan
        ind_names = {
            'Pregnancies': 'Jumlah Kehamilan',
            'Glucose': 'Kadar Glukosa Plasma',
            'BloodPressure': 'Tekanan Darah',
            'SkinThickness': 'Ketebalan Kulit',
            'Insulin': 'Kadar Insulin',
            'BMI': 'Indeks Massa Tubuh (BMI)',
            'DiabetesPedigreeFunction': 'Riwayat Genetik Keluarga',
            'Age': 'Usia'
        }
        fi_df['Nama Parameter'] = fi_df['Parameter'].map(ind_names)
        
        fig_fi = px.bar(
            fi_df, 
            y='Nama Parameter', 
            x='Tingkat Pengaruh',
            orientation='h',
            color='Tingkat Pengaruh',
            color_continuous_scale='Viridis',
            labels={'Tingkat Pengaruh': 'Skor Kontribusi Pengaruh', 'Nama Parameter': 'Parameter Klinis'}
        )
        fig_fi.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=30, b=20),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        
    with col_right_m:
        st.markdown("#### 🎯 Confusion Matrix (Matriks Kebingungan)")
        st.write("Visualisasi evaluasi jumlah prediksi benar vs salah pada data uji:")
        
        cm = np.array(metrics['confusion_matrix'])
        # Tampilkan matriks kustom interaktif
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Kelas Prediksi AI", y="Kondisi Pasien Sebenarnya", color="Jumlah"),
            x=['Sehat (Negatif)', 'Diabetes (Positif)'],
            y=['Sehat (Negatif)', 'Diabetes (Positif)'],
            text_auto=True,
            color_continuous_scale='Mint'
        )
        fig_cm.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
    # Kurva ROC-AUC
    st.write("")
    st.markdown("#### 📈 Kurva Karakteristik Operasi Penerima (ROC Curve)")
    st.write("Kurva ROC mengukur sensitivitas (True Positive Rate) terhadap False Positive Rate pada berbagai ambang keputusan:")
    
    fpr = metrics['roc_curve']['fpr']
    tpr = metrics['roc_curve']['tpr']
    auc_val = metrics['roc_auc']
    
    fig_roc = go.Figure()
    
    # Plot kurva model
    fig_roc.add_trace(go.Scatter(
        x=fpr, 
        y=tpr,
        mode='lines',
        name=f'Model Random Forest (AUC = {auc_val:.4f})',
        line=dict(color='#0d9488', width=3)
    ))
    
    # Plot baseline acak
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], 
        y=[0, 1],
        mode='lines',
        name='Klasifikasi Acak (Baseline, AUC = 0.5000)',
        line=dict(color='#94a3b8', dash='dash')
    ))
    
    fig_roc.update_layout(
        xaxis_title='Tingkat Positif Palsu (False Positive Rate)',
        yaxis_title='Tingkat Positif Sebenarnya (True Positive Rate)',
        legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=30, b=20)
    )
    
    st.plotly_chart(fig_roc, use_container_width=True)
