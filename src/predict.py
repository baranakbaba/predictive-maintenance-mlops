import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/best_rf_model.joblib"
model = joblib.load(MODEL_PATH)


def tahmin_et(product_type: str, air_temp: float, process_temp: float, rpm: float, torque: float, tool_wear: float):
    power_w = torque * (rpm * 2 * np.pi / 60)
    temp_diff_k = process_temp - air_temp
    type_encoded = {"L": 0, "M": 1, "H": 2}[product_type.upper()]

    input_df = pd.DataFrame([{
        "type": type_encoded,
        "air_temp_k": air_temp,
        "process_temp_k": process_temp,
        "rotational_speed_rpm": rpm,
        "torque_nm": torque,
        "tool_wear_min": tool_wear,
        "power_w": power_w,
        "temp_diff_k": temp_diff_k,
    }])

    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])
    durum = "ARIZA RİSKİ VAR (1)" if pred == 1 else "NORMAL ÇALIŞMA (0)"
    return durum, prob


if __name__ == "__main__":
    # 1. Hazır iki senaryo ile otomatik test
    ornekler = [
        ("Normal Senaryo", ("M", 298.5, 309.2, 1550, 38.0, 65)),
        ("Aşırı Yük Senaryosu", ("L", 299.8, 309.5, 1360, 68.5, 215)),
    ]

    for ad, params in ornekler:
        durum, olasilik = tahmin_et(*params)
        print(f"[{ad}] -> {durum} | Arıza Olasılığı: %{olasilik * 100:.1f}")

    # 2. İsteğe bağlı terminalden manuel değer girişi
    print("\n--- Manuel Tahmin (Çıkmak için Enter'a basın) ---")
    secim = input("Ürün Tipi (L/M/H): ").strip()
    if secim:
        air = float(input("Ortam Sıcaklığı [K] (örn. 300.0): "))
        proc = float(input("İşlem Sıcaklığı [K] (örn. 310.0): "))
        rpm = float(input("Dönüş Hızı [rpm] (örn. 1500): "))
        torque = float(input("Tork [Nm] (örn. 40.0): "))
        wear = float(input("Takım Aşınması [dk] (örn. 100): "))

        durum, olasilik = tahmin_et(secim, air, proc, rpm, torque, wear)
        print(f"\nSonuç -> {durum} | Arıza Olasılığı: %{olasilik * 100:.1f}")