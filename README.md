# Kestirimci Bakım (Predictive Maintenance) — MLOps Projesi

AI4I 2020 veri seti kullanılarak endüstriyel makinelerde arıza tahmini yapan, **MLflow**, **DVC**, **FastAPI**, **Streamlit** ve **Docker Compose** ile uçtan uca konteynerize edilmiş MLOps projesi.

## Mimari ve Servisler

| Servis | Konteyner | Port | Açıklama |
| --- | --- | --- | --- |
| MLflow | pm-mlflow | http://localhost:5000 | Deney takibi ve Model Registry (SQLite) |
| FastAPI | pm-api | http://localhost:8001/docs | Tahmin API ve Swagger arayüzü |
| Streamlit | pm-frontend | http://localhost:8501 | Kullanıcı tahmin arayüzü |

## Kurulum ve Çalıştırma

- Başlatmak için: `docker compose up -d`
- Durum kontrolü: `docker compose ps`
- Durdurmak için: `docker compose down`

## Kullanılan Teknolojiler

- Python 3.11, Scikit-learn (Random Forest, Logistic Regression)
- MLflow & DVC
- FastAPI & Streamlit
- Docker & Docker Compose

## Geliştirici

- Kadir Baran Akbaba — [@baranakbaba](https://github.com/baranakbaba)
