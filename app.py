# noinspection PyUnresolvedReferences
import streamlit as st
# noinspection PyUnresolvedReferences
import pandas as pd
# noinspection PyUnresolvedReferences
import numpy as np
# noinspection PyUnresolvedReferences
import pickle

# =====================================================================
# 1. ADIM: SAYFA AYARLARI (En başta olmalıdır)
# =====================================================================
st.set_page_config(
    page_title="DemandAI - Depo Tahmin Paneli",
    page_icon="📊",
    layout="wide"
)

# =====================================================================
# 2. ADIM: EĞİTİLMİŞ YAPAY ZEKA BEYNİNİ (.PKL) İÇERİ ALMA
# =====================================================================
with open('depo_tahmin_modeli.pkl', 'rb') as file:
    model = pickle.load(file)


# =====================================================================
# 3. ADIM: CANLI VERİ İÇİN ÖZELLİK MÜHENDİSLİĞİ FONKSİYONU
# =====================================================================
# =====================================================================
# 3. ADIM: CANLI VERİ İÇİN EKSİKSİZ ÖZELLİK MÜHENDİSLİĞİ FONKSİYONU
# =====================================================================
def create_live_features(date_input, store_input, item_input):
    dt = pd.to_datetime(date_input)

    # Temel Zaman Verileri
    year = dt.year
    month = dt.month
    day = dt.day
    day_of_week = dt.dayofweek
    quarter = dt.quarter

    # Kategorik / Bayrak (Flag) Verileri (1 veya 0)
    is_month_start = 1 if dt.is_month_start else 0
    is_month_end = 1 if dt.is_month_end else 0
    is_weekend = 1 if day_of_week in [5, 6] else 0

    # Döngüsel Zaman Özellikleri
    month_sin = np.sin(2 * np.pi * month / 12.0)
    month_cos = np.cos(2 * np.pi * month / 12.0)
    day_of_week_sin = np.sin(2 * np.pi * day_of_week / 7.0)
    day_of_week_cos = np.cos(2 * np.pi * day_of_week / 7.0)

    # Mevsim Hesaplama
    if month in [12, 1, 2]:
        season = 4
    elif month in [3, 4, 5]:
        season = 1
    elif month in [6, 7, 8]:
        season = 2
    else:
        season = 3

    # Modelin tam olarak beklediği 24 sütunluk sözlük yapısı
    input_data = {
        'store': store_input,
        'item': item_input,
        'year': year,
        'month': month,
        'day': day,
        'day_of_week': day_of_week,
        'is_month_start': is_month_start,
        'is_month_end': is_month_end,
        'quarter': quarter,
        'is_weekend': is_weekend,

        # Geçmiş Veriler (İnference aşamasında olmadığından güvenli ortalamalar enjekte ediyoruz)
        'sales_lag_7': 24.2,
        'sales_lag_14': 24.5,
        'sales_lag_28': 24.8,
        'sales_lag_364': 28.5,
        'sales_roll_mean_7': 24.1,
        'sales_roll_std_7': 3.5,
        'sales_roll_mean_28': 24.6,
        'season': season,
        'month_sin': month_sin,
        'month_cos': month_cos,
        'day_of_week_sin': day_of_week_sin,
        'day_of_week_cos': day_of_week_cos,
        'sales_ewma_7': 25.3,
        'store_item_sales_mean': 24.7
    }

    df_live = pd.DataFrame([input_data])

    # MODELİN TAM BEKLEDİĞİ SÜTUN SIRALAMASI (Hata Mesajındaki Sıranın Birebir Aynısı)
    expected_order = [
        'store', 'item', 'year', 'month', 'day', 'day_of_week',
        'is_month_start', 'is_month_end', 'quarter', 'is_weekend',
        'sales_lag_7', 'sales_lag_14', 'sales_lag_28', 'sales_lag_364',
        'sales_roll_mean_7', 'sales_roll_std_7', 'sales_roll_mean_28',
        'season', 'month_sin', 'month_cos', 'day_of_week_sin',
        'day_of_week_cos', 'sales_ewma_7', 'store_item_sales_mean'
    ]

    # Tabloyu tam bu sütun sırasına göre hizalıyoruz
    return df_live[expected_order]


# =====================================================================
# 4. ADIM: PREMIUM SAAS ARAYÜZ TASARIMI (UI)
# =====================================================================
st.markdown("""
    <div style='background-color:#0e1117; padding:20px; border-radius:10px; border-left: 8px solid #00dfa2; margin-bottom: 25px;'>
        <h1 style='color:#ffffff; margin:0;'>📊 DemandAI // Akıllı Depo ve Talep Tahminleme Sistemi</h1>
        <p style='color:#a3a8b4; margin:5px 0 0 0; font-size:16px;'>XGBoost Regressor ile Geleceğe Yönelik Nokta Atışı Stok Yönetimi</p>
    </div>
""", unsafe_allow_html=True)

st.info(
    "💡 **Nasıl Çalışır?** Aşağıdaki menüden mağaza, ürün ve tarih belirleyerek deponuzun o gün yapacağı satışı yapay zekaya hesaplatın.")

st.markdown("### 🛠️ Kontrol ve Seçim Paneli")

with st.container():
    col1, col2, col3 = st.columns(3)

    with col1:
        selected_store = st.selectbox(
            "🏬 Hedef Mağaza Numarası",
            options=list(range(1, 11)),
            help="Tahminleme yapılacak spesifik şube veya depo lokasyonu."
        )

    with col2:
        selected_item = st.selectbox(
            "📦 Tahmin Edilecek Ürün (SKU)",
            options=list(range(1, 51)),
            help="Stok tahmini istenen ürünün benzersiz kimlik numarası."
        )

    with col3:
        selected_date = st.date_input(
            "📅 Planlama Hedef Tarihi",
            help="Gelecekteki hangi günün talep hacmini görmek istiyorsunuz?"
        )

st.markdown("---")
st.markdown("### 📈 Yapay Zeka Analiz Çıktısı")

# =====================================================================
# 5. ADIM: TAHMİN BUTONU VEYAPAY ZEKAYI CANLANDIRMA
# =====================================================================
if st.button("🚀 SATIŞ TAHMİNİ ÜRET", use_container_width=True):
    with st.spinner("🧠 Yapay zeka veri tabanını tarıyor ve tahmin üretecektir..."):
        # Eksiksiz 24 sütunluk tabloyu üretiyoruz
        live_df = create_live_features(selected_date, selected_store, selected_item)

        # Yapay zeka tahmini hesaplıyor
        prediction = model.predict(live_df)[0]
        final_prediction = max(0, int(round(prediction)))

    st.success("✅ Analiz Başarıyla Tamamlandı!")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric(label="🎯 Öngörülen Talep (Adet)", value=f"{final_prediction} Ürün")
    with m2:
        st.metric(label="🏬 Hedef Lokasyon", value=f"Mağaza #{selected_store}")
    with m3:
        st.metric(label="📦 Ürün Kimliği (SKU)", value=f"SKU #{selected_item}")

    st.info(
        f"📋 **Depo Yönetim Tavsiyesi:** Yapay zeka tahminlerine göre, {selected_date} tarihinde Mağaza {selected_store} için stokta en az **{int(final_prediction * 1.2)}** adet ilgili üründen bulundurmanız emniyet stoku (Safety Stock) açısından önerilir.")