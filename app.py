import os
import glob
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Kestirimci Bakım (Predictive Maintenance)",
    page_icon="⚙️",
    layout="wide",
)

MODEL_PATH = "models/best_rf_model.joblib"
FIG_DIR = "reports/figures"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

PRESETS = {
    "normal": {"type": "M", "air": 298.5, "proc": 309.2, "rpm": 1550, "torque": 38.0, "wear": 65},
    "hdf": {"type": "L", "air": 303.2, "proc": 310.8, "rpm": 1310, "torque": 52.0, "wear": 110},
    "pwf": {"type": "L", "air": 300.1, "proc": 310.0, "rpm": 2650, "torque": 62.0, "wear": 90},
    "osf": {"type": "L", "air": 299.8, "proc": 309.5, "rpm": 1360, "torque": 68.5, "wear": 215},
}

if "type" not in st.session_state:
    for k, v in PRESETS["normal"].items():
        st.session_state[k] = v

def apply_preset(key: str):
    for k, v in PRESETS[key].items():
        st.session_state[k] = v

# Yan Menü: Model ve MLOps Özeti
with st.sidebar:
    st.header("Model & MLOps Bilgisi")
    st.markdown("""
    - **Algoritma:** Random Forest Pipeline
    - **Parametreler:** `n_estimators=200`, `max_depth=20`
    - **Test F1 Skoru:** `0.8455`
    - **Test Precision:** `0.9455`
    - **DVC Veri Hash:** `f0adaa9c...`
    """)
    st.divider()
    st.caption("AI4I 2020 Predictive Maintenance Veri Seti ile eğitilmiştir.")

st.title("⚙️ Kestirimci Bakım — Makine Arıza Tahmin Sistemi")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model dosyası bulunamadı: `{MODEL_PATH}`")
    st.stop()

model = load_model()

tab_pred, tab_eda = st.tabs(["🔍 Canlı Arıza Tahmini", "📊 EDA & Model Grafikleri"])

with tab_pred:
    st.subheader("Hızlı Test Senaryoları")
    c1, c2, c3, c4 = st.columns(4)
    c1.button("✅ Normal Çalışma", on_click=apply_preset, args=("normal",))
    c2.button("🌡️ Isı Dağılımı Riski (HDF)", on_click=apply_preset, args=("hdf",))
    c3.button("⚡ Güç Aşımı Riski (PWF)", on_click=apply_preset, args=("pwf",))
    c4.button("🔩 Aşırı Yük Riski (OSF)", on_click=apply_preset, args=("osf",))

    st.divider()
    col_in, col_out = st.columns([1.2, 1])

    with col_in:
        st.subheader("Sensör Parametreleri")
        p_type = st.selectbox(
            "Ürün Kalite Tipi (Type)",
            options=["L", "M", "H"],
            format_func=lambda x: {"L": "L — Düşük Kalite", "M": "M — Orta Kalite", "H": "H — Yüksek Kalite"}[x],
            key="type",
        )
        s1, s2 = st.columns(2)
        air_temp = s1.slider("Ortam Sıcaklığı [K]", 295.0, 305.0, step=0.1, key="air")
        proc_temp = s2.slider("İşlem Sıcaklığı [K]", 305.0, 315.0, step=0.1, key="proc")

        s3, s4 = st.columns(2)
        rpm = s3.slider("Dönüş Hızı [rpm]", 1100, 2900, step=10, key="rpm")
        torque = s4.slider("Tork [Nm]", 3.0, 80.0, step=0.5, key="torque")

        tool_wear = st.slider("Takım Aşınması [dk]", 0, 260, step=1, key="wear")

    # Türetilen fiziksel öznitelikler (Feature Engineering)
    power_w = torque * (rpm * 2 * np.pi / 60)
    temp_diff_k = proc_temp - air_temp
    type_encoded = {"L": 0, "M": 1, "H": 2}[p_type]

    input_df = pd.DataFrame([{
        "type": type_encoded,
        "air_temp_k": air_temp,
        "process_temp_k": proc_temp,
        "rotational_speed_rpm": rpm,
        "torque_nm": torque,
        "tool_wear_min": tool_wear,
        "power_w": power_w,
        "temp_diff_k": temp_diff_k,
    }])

    pred = int(model.predict(input_df)[0])
    prob_fail = float(model.predict_proba(input_df)[0][1])

    with col_out:
        st.subheader("Tahmin Sonucu")
        if pred == 1:
            st.error(f"🚨 **ARIZA RİSKİ TESPİT EDİLDİ** (Olasılık: **%{prob_fail * 100:.1f}**)")
        else:
            st.success(f"✅ **NORMAL ÇALIŞMA** (Arıza Olasılığı: **%{prob_fail * 100:.1f}**)")

        st.progress(min(max(prob_fail, 0.0), 1.0))

        m1, m2 = st.columns(2)
        m1.metric("Hesaplanan Güç (power_w)", f"{power_w:,.0f} W")
        m2.metric("Sıcaklık Farkı (temp_diff_k)", f"{temp_diff_k:.2f} K")

        # Fiziksel kural kontrolü
        warnings = []
        if temp_diff_k < 8.6 and rpm < 1380:
            warnings.append("Isı dağılımı eşiği aşıldı (ΔT < 8.6 K ve hız < 1380 rpm).")
        if power_w < 3500 or power_w > 9000:
            warnings.append("Güç aralığı dışında (3500 W – 9000 W dışı).")
        overstrain_limit = {"L": 11000, "M": 12000, "H": 13000}[p_type]
        if torque * tool_wear > overstrain_limit:
            warnings.append(f"Aşırı yük eşiği aşıldı (Tork × Aşınma > {overstrain_limit}).")

        if warnings:
            st.warning("**Fiziksel Eşik Uyarıları:**\n" + "\n".join(f"- {w}" for w in warnings))

        st.markdown("**Modele Giren Öznitelik Vektörü**")
        st.dataframe(input_df.round(2), hide_index=True)

with tab_eda:
    st.subheader("Üretilen EDA ve Model Değerlendirme Grafikleri")
    img_paths = sorted(glob.glob(f"{FIG_DIR}/*.png"))
    if not img_paths:
        st.info("Henüz `reports/figures/` altında kayıtlı grafik bulunamadı.")
    else:
        cols = st.columns(2)
        for idx, path in enumerate(img_paths):
            with cols[idx % 2]:
                st.image(path, caption=os.path.basename(path))
