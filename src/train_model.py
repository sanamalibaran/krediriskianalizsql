import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.db import BASE_DIR, get_sqlalchemy_engine
    from src.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, clean_features
except ImportError:
    from db import BASE_DIR, get_sqlalchemy_engine
    from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, clean_features

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "credit_risk_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

TRAINING_QUERY = """
SELECT
    b.person_age,
    b.person_income,
    b.person_emp_length,
    b.cb_person_cred_hist_length,
    b.person_home_ownership,
    b.cb_person_default_on_file,
    l.loan_intent,
    l.loan_grade,
    l.loan_amnt,
    l.loan_int_rate,
    l.loan_percent_income,
    l.loan_status
FROM loan_applications l
INNER JOIN borrowers b ON l.borrower_id = b.borrower_id
WHERE l.data_source = 'seed'
  AND l.loan_status IS NOT NULL;
"""


def fetch_training_data():
    """Eğitim verisini CSV yerine doğrudan PostgreSQL üzerinden SQL JOIN ile çeker."""
    engine = get_sqlalchemy_engine()
    start_time = time.time()
    df = pd.read_sql(TRAINING_QUERY, engine)
    query_time = time.time() - start_time
    engine.dispose()
    return df, query_time


def build_preprocessor() -> ColumnTransformer:
    """Sayısal ve kategorik sütunlar için ön işleme hattı kurar."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name: str, estimator, X_train, X_test, y_train, y_test):
    """Tek bir modeli Pipeline içinde eğitir, test eder ve metriklerini döndürür."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )

    train_start = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - train_start

    predict_start = time.time()
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    predict_time = time.time() - predict_start

    metrics = {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "train_time_sec": round(train_time, 3),
        "predict_time_sec": round(predict_time, 3),
    }
    return pipeline, metrics


def train_and_save():
    """PostgreSQL'den veriyi çekip 3 modeli karşılaştırır ve en iyisini kaydeder."""
    df, query_time = fetch_training_data()
    if df.empty:
        raise RuntimeError("Veritabanında eğitim verisi bulunamadı. Önce src/seed_db.py çalıştırın.")

    print(f"PostgreSQL JOIN sorgusu ile {len(df)} kayıt {query_time:.3f} saniyede çekildi.")

    X = clean_features(df[ALL_FEATURES])
    y = df["loan_status"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    }

    results = []
    best_pipeline = None
    best_metrics = None

    print("\nModel Karşılaştırma Sonuçları:")
    print("-" * 78)
    print(f"{'Model':<20} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9} {'Süre(s)':>8}")
    print("-" * 78)

    for name, estimator in candidates.items():
        pipeline, metrics = evaluate_model(name, estimator, X_train, X_test, y_train, y_test)
        results.append(metrics)
        print(
            f"{name:<20} {metrics['accuracy']:>9.4f} {metrics['precision']:>10.4f} "
            f"{metrics['recall']:>8.4f} {metrics['f1_score']:>8.4f} "
            f"{metrics['roc_auc']:>9.4f} {metrics['train_time_sec']:>8.3f}"
        )
        if best_metrics is None or metrics["f1_score"] > best_metrics["f1_score"]:
            best_pipeline = pipeline
            best_metrics = metrics

    print("-" * 78)
    print(f"Seçilen en iyi model (F1-score'a göre): {best_metrics['model_name']} ({best_metrics['f1_score']:.4f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    summary = {
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "default_rate": round(float(y.mean()), 4),
        "db_query_time_sec": round(query_time, 3),
        "best_model": best_metrics["model_name"],
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nModel kaydedildi: {MODEL_PATH}")
    print(f"Metrik özeti kaydedildi: {METRICS_PATH}")


if __name__ == "__main__":
    train_and_save()
