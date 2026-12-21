# Kestirimci Bakım (Predictive Maintenance) — MLOps Projesi

AI4I 2020 endüstriyel arıza veri seti üzerinde geliştirilen; veri versiyonlama (**DVC**), deney takibi ve model kaydı (**MLflow**), tahmin servisi (**FastAPI**), kullanıcı arayüzü (**Streamlit**), otomatik test (**pytest**), sürekli entegrasyon (**GitHub Actions**) ve **Docker Compose** orkestrasyonunu bir araya getiren uçtan uca MLOps projesi.

## Mimari ve Servisler

| Servis | Konteyner Adı | Port / Adres | Açıklama |
| --- | --- | --- | --- |
| **MLflow** | pm-mlflow | http://localhost:5000 | Deney takibi ve Model Registry (SQLite backend) |
| **FastAPI** | pm-api | http://localhost:8001/docs | Tahmin REST API'si ve Swagger dokümantasyonu |
| **Streamlit** | pm-frontend | http://localhost:8501 | Makine sensör verileriyle etkileşimli tahmin arayüzü |

## Proje Yapısı

- `.github/workflows/ci.yml` — GitHub Actions CI Python sözdizimi kontrolü
- `api/` — FastAPI servisi (`main.py`, `schemas.py`, `requirements.txt`, `Dockerfile`)
- `frontend/` — Streamlit arayüzü (`app.py`, `requirements.txt`, `Dockerfile`)
- `mlflow_server/` — MLflow sunucusu için `Dockerfile`
- `data/raw/` — DVC ile takip edilen ham veri (`ai4i2020.csv.dvc`)
- `dvc-remote/` — Yerel DVC remote deposu
- `models/` — Eğitilmiş en iyi model (`best_rf_model.joblib`)
- `notebooks/` — Keşifçi veri analizi (`01_eda.ipynb`) ve model kayıt süreci (`02_model_registry.ipynb`)
- `reports/figures/` — EDA grafikleri, özellik önemleri ve karmaşıklık matrisleri
- `src/predict.py` — Tahmin yardımcı betiği
- `tests/test_api.py` — FastAPI temel endpoint testleri (`/health`, `/docs`)
- `docker-compose.yml` — Çoklu servis orkestrasyonu

## Modeller ve Deney Takibi

Model eğitimi ve karşılaştırma sürecinde aşağıdaki algoritmalar **MLflow** üzerinde takip edilmiş ve en iyi model **Joblib** formatında dışa aktarılmıştır:

- **DummyClassifier** (baseline)
- **LogisticRegression**
- **RandomForestClassifier** (GridSearchCV ile optimize edilen en iyi model: `models/best_rf_model.joblib`)

## Kurulum ve Çalıştırma

### 1. Docker Compose ile Çalıştırma

- Tüm servisleri ayağa kaldırmak için: `docker compose up -d`
- Değişikliklerden sonra yeniden derleyerek başlatmak için: `docker compose up -d --build`
- Çalışan servislerin durumunu kontrol etmek için: `docker compose ps`
- Servisleri durdurmak için: `docker compose down`

### 2. Veri Versiyonlama (DVC)

- Veri setini yerel remote üzerinden çekmek için: `dvc pull`
- Veri durumunu kontrol etmek için: `dvc status`

### 3. API ve Testler

- Swagger arayüzü: `http://localhost:8001/docs`
- Sağlık kontrolü (Healthcheck): `http://localhost:8001/health`
- Testleri çalıştırmak için: `pytest`

## CI/CD

`main` dalına yapılan her `push` ve `pull_request` işleminde GitHub Actions (`.github/workflows/ci.yml`) çalışarak `api`, `frontend`, `src` ve `tests` klasörlerindeki Python dosyalarının sözdizimini kontrol eder.

## Kullanılan Teknolojiler

- **Dil & ML:** Python 3.11, Scikit-learn, Pandas, Joblib
- **MLOps:** MLflow, DVC, GitHub Actions
- **Servis & Arayüz:** FastAPI, Uvicorn, Streamlit
- **Konteyner & Test:** Docker, Docker Compose, Pytest

## Geliştirici

- **Kadir Baran Akbaba** — [@baranakbaba](https://github.com/baranakbaba)
