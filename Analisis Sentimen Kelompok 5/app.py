import streamlit as st
import pickle
import re
import os
import nltk
import pandas as pd
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# --- PENGATURAN HALAMAN ---
st.set_page_config(page_title="Sentimen Signal Pro", page_icon="📊", layout="centered")

# --- CSS KUSTOM UNTUK UI ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD ASSETS (Cache agar cepat) ---
@st.cache_resource
def load_assets():
    nltk.download('stopwords')
    stop_words = set(stopwords.words('indonesian'))
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, 'models', 'model_sentimen_signal.pkl')
    tfidf_path = os.path.join(base_dir, 'models', 'vectorizer_tfidf.pkl')
    
    with open(model_path, 'rb') as f_model:
        model = pickle.load(f_model)
    with open(tfidf_path, 'rb') as f_tfidf:
        tfidf = pickle.load(f_tfidf)
        
    return stop_words, stemmer, model, tfidf

stop_words, stemmer, model, tfidf = load_assets()

# --- FUNGSI PREPROCESSING ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = stemmer.stem(text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return " ".join(tokens)

# --- HEADER ---
st.title("Analisis Sentimen: Aplikasi SIGNAL(Samsat Digital Nasional) Pada Google Play Store")
st.write("Aplikasi ini memprediksi apakah ulasan pengguna bersifat Positif, Negatif, atau Netral.")
st.markdown("---")

# --- INPUT AREA ---
with st.container():
    st.subheader(" Masukkan Ulasan Pengguna")
    ulasan = st.text_area("", placeholder="Tuliskan ulasan di sini (Contoh: Aplikasi sangat aman dan cepat!)...", height=150)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("Hasil Prediksi")

# --- LOGIKA PREDIKSI ---
if predict_btn:
    if ulasan.strip():
        with st.spinner('Sedang menganalisis teks...'):
            # 1. Proses Teks
            cleaned = clean_text(ulasan)
            vec = tfidf.transform([cleaned])
            
            # 2. Prediksi
            prediction = model.predict(vec)[0]
            probs = model.predict_proba(vec)[0]
            classes = model.classes_
            
            st.markdown("### 📊 Hasil Klasifikasi")
            
            # 3. Tampilan Visual Hasil
            if prediction == 'Positif':
                st.balloons()
                st.markdown(f'<div class="prediction-card" style="background-color: #d4edda; border: 1px solid #c3e6cb;">'
                            f'<h2 style="color: #155724;"> SENTIMEN POSITIF</h2>'
                            f'</div>', unsafe_allow_html=True)
            elif prediction == 'Negatif':
                st.markdown(f'<div class="prediction-card" style="background-color: #f8d7da; border: 1px solid #f5c6cb;">'
                            f'<h2 style="color: #721c24;"> SENTIMEN NEGATIF</h2>'
                            f'</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="prediction-card" style="background-color: #fff3cd; border: 1px solid #ffeeba;">'
                            f'<h2 style="color: #856404;"> SENTIMEN NETRAL</h2>'
                            f'</div>', unsafe_allow_html=True)

            # 4. Metrik Probabilitas
            col_a, col_b, col_c = st.columns(3)
            for i, cls in enumerate(classes):
                if i == 0: col_a.metric(f"{cls}", f"{probs[i]*100:.1f}%")
                if i == 1: col_b.metric(f"{cls}", f"{probs[i]*100:.1f}%")
                if i == 2: col_c.metric(f"{cls}", f"{probs[i]*100:.1f}%")

            # 5. Detail Diagnosis
            with st.expander("Detail Diagnosis (Informasi Teknis)"):
                st.info(f"**Teks Setelah Preprocessing:**\n\n`{cleaned}`")
                
                # Visualisasi Bar Chart Probabilitas
                chart_data = pd.DataFrame({'Sentimen': classes, 'Keyakinan': probs})
                st.bar_chart(chart_data.set_index('Sentimen'))
                
                if not cleaned:
                    st.warning("Teks ulasan hanya berisi kata-kata umum (stopword) atau simbol.")

    else:
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")

# --- FOOTER ---
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666;">
        <p>Developed with by Kelompok 5 | NLP Project 2025</p>
    </div>
    """, unsafe_allow_html=True
)