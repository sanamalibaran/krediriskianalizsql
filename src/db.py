import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_db_settings():
    """Ortam değişkenlerini (.env) yükleyip bağlantı ayarlarını döndürür."""
    load_dotenv(BASE_DIR / ".env")
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5435")),
        "dbname": os.getenv("DB_NAME", "credit_risk_db"),
        "user": os.getenv("DB_USER", "admin"),
        "password": os.getenv("DB_PASSWORD", "admin123"),
    }


def get_connection():
    """Ham psycopg2 PostgreSQL bağlantısı açar."""
    cfg = _load_db_settings()
    return psycopg2.connect(**cfg)


def get_sqlalchemy_engine():
    """Pandas read_sql sorguları için SQLAlchemy engine döndürür."""
    cfg = _load_db_settings()
    url = (
        f"postgresql+psycopg2://{cfg['user']}:{cfg['password']}"
        f"@{cfg['host']}:{cfg['port']}/{cfg['dbname']}"
    )
    return create_engine(url)
