import json
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from src.db import BASE_DIR, get_connection
    from src.features import ALL_FEATURES, clean_features
except ImportError:
    from db import BASE_DIR, get_connection
    from features import ALL_FEATURES, clean_features

MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Kredi Riski Tahmin Sistemi", version="1.0")

# Statik arayüz dosyalarını sunmak için
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def load_model_and_metadata():
    """Eğitilmiş modeli ve seçilen model adını diskten yükler."""
    if not MODEL_PATH.exists():
        raise RuntimeError("Model dosyası bulunamadı. Önce src/train_model.py çalıştırın.")
    model = joblib.load(MODEL_PATH)
    best_model_name = "RandomForest"
    if METRICS_PATH.exists():
        metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        best_model_name = metrics_data.get("best_model", best_model_name)
    return model, best_model_name


MODEL, MODEL_NAME = load_model_and_metadata()


class LoanApplicationInput(BaseModel):
    """Arayüzden/API'den gelen yeni kredi başvurusu şeması."""
    person_age: int = Field(..., ge=18, le=100)
    person_income: int = Field(..., gt=0)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: Optional[float] = Field(default=None, ge=0, le=60)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60)
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: int = Field(..., gt=0)
    loan_int_rate: Optional[float] = Field(default=None, gt=0, le=50)


def classify_risk_level(prob: float) -> str:
    """Olasılık skoruna göre okunabilir risk seviyesi üretir."""
    if prob >= 0.70:
        return "HIGH"
    if prob >= 0.35:
        return "MEDIUM"
    return "LOW"


@app.get("/")
def serve_home():
    """Ana web arayüzünü döndürür."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return {"message": "API çalışıyor. static/index.html henüz oluşturulmadı."}
    return FileResponse(str(index_file))


@app.get("/api/metrics")
def get_metrics():
    """Eğitim aşamasında kaydedilen model metriklerini döndürür."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json bulunamadı.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
def predict_and_save(payload: LoanApplicationInput):
    """Başvuruyu DB'ye kaydeder, modelle tahmin üretir ve sonucu tekrar DB'ye yazar."""
    loan_percent_income = round(min(payload.loan_amnt / payload.person_income, 9.99), 2)

    feature_row = {
        "person_age": payload.person_age,
        "person_income": payload.person_income,
        "person_emp_length": payload.person_emp_length,
        "cb_person_cred_hist_length": payload.cb_person_cred_hist_length,
        "person_home_ownership": payload.person_home_ownership,
        "cb_person_default_on_file": payload.cb_person_default_on_file,
        "loan_intent": payload.loan_intent,
        "loan_grade": payload.loan_grade,
        "loan_amnt": payload.loan_amnt,
        "loan_int_rate": payload.loan_int_rate,
        "loan_percent_income": loan_percent_income,
    }

    input_df = clean_features(pd.DataFrame([feature_row])[ALL_FEATURES])
    predicted_status = int(MODEL.predict(input_df)[0])
    risk_probability = round(float(MODEL.predict_proba(input_df)[0][1]), 4)
    risk_level = classify_risk_level(risk_probability)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO borrowers (
                    person_age, person_income, person_home_ownership,
                    person_emp_length, cb_person_default_on_file, cb_person_cred_hist_length
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING borrower_id;
                """,
                (
                    payload.person_age,
                    payload.person_income,
                    payload.person_home_ownership,
                    payload.person_emp_length,
                    payload.cb_person_default_on_file,
                    payload.cb_person_cred_hist_length,
                ),
            )
            borrower_id = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO loan_applications (
                    borrower_id, loan_intent, loan_grade, loan_amnt,
                    loan_int_rate, loan_percent_income, loan_status, data_source
                )
                VALUES (%s, %s, %s, %s, %s, %s, NULL, 'app')
                RETURNING loan_id;
                """,
                (
                    borrower_id,
                    payload.loan_intent,
                    payload.loan_grade,
                    payload.loan_amnt,
                    payload.loan_int_rate,
                    loan_percent_income,
                ),
            )
            loan_id = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO risk_predictions (
                    loan_id, model_name, model_version,
                    predicted_status, risk_probability, risk_level
                )
                VALUES (%s, %s, 'v1.0', %s, %s, %s)
                RETURNING prediction_id, predicted_at;
                """,
                (loan_id, MODEL_NAME, predicted_status, risk_probability, risk_level),
            )
            prediction_id, predicted_at = cur.fetchone()

    return {
        "borrower_id": borrower_id,
        "loan_id": loan_id,
        "prediction_id": prediction_id,
        "model_name": MODEL_NAME,
        "predicted_status": predicted_status,
        "risk_probability": risk_probability,
        "risk_level": risk_level,
        "loan_percent_income": loan_percent_income,
        "predicted_at": predicted_at.isoformat(),
    }


@app.get("/api/predictions")
def list_recent_predictions(limit: int = 15):
    """Veritabanına kaydedilmiş son tahminleri 3 tabloyu JOIN ederek getirir."""
    safe_limit = max(1, min(limit, 100))
    query = """
        SELECT
            rp.prediction_id,
            la.loan_id,
            b.person_age,
            b.person_income,
            la.loan_intent,
            la.loan_grade,
            la.loan_amnt,
            rp.model_name,
            rp.predicted_status,
            rp.risk_probability,
            rp.risk_level,
            rp.predicted_at
        FROM risk_predictions rp
        INNER JOIN loan_applications la ON rp.loan_id = la.loan_id
        INNER JOIN borrowers b ON la.borrower_id = b.borrower_id
        ORDER BY rp.predicted_at DESC
        LIMIT %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (safe_limit,))
            rows = cur.fetchall()

    return [
        {
            "prediction_id": row[0],
            "loan_id": row[1],
            "person_age": row[2],
            "person_income": row[3],
            "loan_intent": row[4],
            "loan_grade": row[5],
            "loan_amnt": row[6],
            "model_name": row[7],
            "predicted_status": row[8],
            "risk_probability": float(row[9]),
            "risk_level": row[10],
            "predicted_at": row[11].isoformat(),
        }
        for row in rows
    ]