# Kredi Riski Tahmin ve Karar Destek Sistemi (PostgreSQL + Scikit-Learn + FastAPI)

Bu proje, modern veritabanı teknolojileri ile makine öğrenmesi modellerinin **iki yönlü entegrasyonunu** göstermek amacıyla geliştirilmiş bir kredi riski sınıflandırma uygulamasıdır.

Model eğitim verisini CSV dosyasından değil doğrudan **PostgreSQL** veritabanından `INNER JOIN` sorgusuyla çeker; yeni kredi başvurularını veritabanına kaydeder ve modelin ürettiği risk tahminlerini tekrar `risk_predictions` tablosuna yazar.

---

## Sistem Mimarisi ve Veri Akışı

1. **Veritabanı Katmanı (`PostgreSQL 16-alpine` - Docker):**
   - `borrowers`: Başvuru sahibine ait demografik ve kredi geçmişi bilgileri
   - `loan_applications`: Kredi tutarı, faiz oranı, kredi amacı, notu ve başvuru sonucu (`loan_status`)
   - `risk_predictions`: ML modelinin ürettiği tahmin (`predicted_status`, `risk_probability`, `risk_level`)
2. **Veri Aktarım Katmanı (`src/seed_db.py`):**
   - Kaggle *Credit Risk Dataset* (`32.581` satır) verisini ilişkisel olarak `borrowers` ve `loan_applications` tablolarına aktarır.
3. **Makine Öğrenmesi Katmanı (`src/train_model.py`):**
   - Veriyi PostgreSQL'den `JOIN` sorgusuyla çeker (`32.581` kayıt / `1.533 sn`).
   - Eksik veri doldurma (`SimpleImputer`), aykırı değer temizliği (`src/features.py`), sayısal ölçekleme (`StandardScaler`) ve kategorik kodlama (`OneHotEncoder`) adımlarını `Pipeline` içinde uygular.
   - `LogisticRegression`, `RandomForest` ve `KNN` algoritmalarını karşılaştırır ve en iyi modeli (`RandomForest`) `models/credit_risk_model.joblib` olarak kaydeder.
4. **API ve Web Arayüzü (`src/app.py` & `static/index.html`):**
   - `POST /api/predict` uç noktası üzerinden yeni başvuruyu DB'ye kaydeder, modelden tahmin alır, sonucu `risk_predictions` tablosuna yazar ve arayüzde listeler.

---

## Proje Klasör Yapısı

```text
├── data/
│   └── credit_risk_dataset.csv
├── db/
│   └── init.sql
├── models/
│   └── metrics.json
├── src/
│   ├── app.py
│   ├── db.py
│   ├── features.py
│   ├── seed_db.py
│   └── train_model.py
├── static/
│   └── index.html
├── .env.example
├── .gitignore
├── docker-compose.yml
└── requirements.txt
```

---

## Kurulum ve Çalıştırma Adımları

### Gereksinimler
- Docker Desktop
- Python 3.8+ (Test edilen sürüm: Python 3.8.5)

### 1. Ortam Değişkenlerini Ayarlayın
`.env.example` dosyasını `.env` olarak kopyalayın:
```powershell
Copy-Item .env.example .env
```

### 2. PostgreSQL Veritabanını Başlatın (Docker)
```powershell
docker compose up -d
```
Tabloların oluştuğunu doğrulayın:
```powershell
docker exec kredi_riski_db psql -U admin -d credit_risk_db -c "\dt"
```

### 3. Python Sanal Ortamı ve Kütüphaneleri Kurun
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 4. Veri Setini Veritabanına Aktarın
```powershell
.\.venv\Scripts\python.exe src/seed_db.py
```

### 5. Makine Öğrenmesi Modelini Eğitin
```powershell
.\.venv\Scripts\python.exe src/train_model.py
```
Bu adım `models/credit_risk_model.joblib` ve `models/metrics.json` dosyalarını üretir.

### 6. Web Uygulamasını ve API'yi Başlatın
```powershell
.\.venv\Scripts\uvicorn.exe src.app:app --host 127.0.0.1 --port 8000
```
Tarayıcıdan açın:
- Web Arayüzü: `http://127.0.0.1:8000`
- Swagger API Dokümantasyonu: `http://127.0.0.1:8000/docs`

---

## Model Karşılaştırma Sonuçları

Test seti (`6.517` kayıt, `%20` stratified split) üzerindeki sonuçlar:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.8677 | 0.7692 | 0.5626 | 0.6499 | 0.8694 | 1.507 s |
| **RandomForest** | **0.9340** | **0.9742** | **0.7166** | **0.8258** | **0.9310** | 4.717 s |
| KNN | 0.8874 | 0.8461 | 0.5914 | 0.6962 | 0.8619 | 0.204 s |
