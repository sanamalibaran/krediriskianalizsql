import time
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values

from db import BASE_DIR, get_connection

CSV_PATH = BASE_DIR / "data" / "credit_risk_dataset.csv"


def to_nullable_float(value):
    """Pandas NaN değerlerini SQL NULL (None) değerine çevirir."""
    return None if pd.isna(value) else float(value)


def to_nullable_int(value):
    """Pandas NaN değerlerini SQL NULL (None) tam sayıya çevirir."""
    return None if pd.isna(value) else int(value)


def prepare_rows(df: pd.DataFrame):
    """CSV satırlarını borrowers ve loan_applications tabloları için iki listeye ayırır."""
    borrower_rows = []
    loan_rows_without_fk = []

    for row in df.itertuples(index=False):
        borrower_rows.append(
            (
                int(row.person_age),
                int(row.person_income),
                str(row.person_home_ownership),
                to_nullable_float(row.person_emp_length),
                str(row.cb_person_default_on_file),
                int(row.cb_person_cred_hist_length),
            )
        )
        loan_rows_without_fk.append(
            (
                str(row.loan_intent),
                str(row.loan_grade),
                int(row.loan_amnt),
                to_nullable_float(row.loan_int_rate),
                float(row.loan_percent_income),
                to_nullable_int(row.loan_status),
                "seed",
            )
        )

    return borrower_rows, loan_rows_without_fk


def seed_database():
    """CSV verisini ilişkisel olarak borrowers ve loan_applications tablolarına yükler."""
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV dosyası bulunamadı: {CSV_PATH}")

    start_time = time.time()

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM loan_applications WHERE data_source = 'seed';"
            )
            existing_count = cur.fetchone()[0]
            if existing_count > 0:
                print(
                    f"Veritabanında zaten {existing_count} adet 'seed' kaydı var. "
                    "Çift kayıt oluşmaması için aktarım atlandı."
                )
                return

            df = pd.read_csv(CSV_PATH)
            borrower_rows, loan_rows_without_fk = prepare_rows(df)

            borrower_insert_sql = """
                INSERT INTO borrowers (
                    person_age,
                    person_income,
                    person_home_ownership,
                    person_emp_length,
                    cb_person_default_on_file,
                    cb_person_cred_hist_length
                )
                VALUES %s
                RETURNING borrower_id;
            """
            returned_ids = execute_values(
                cur, borrower_insert_sql, borrower_rows, page_size=1000, fetch=True
            )
            borrower_ids = [item[0] for item in returned_ids]

            if len(borrower_ids) != len(loan_rows_without_fk):
                raise RuntimeError("borrower_id sayısı ile kredi başvuru sayısı eşleşmedi.")

            loan_rows = [
                (borrower_id, *loan_data)
                for borrower_id, loan_data in zip(borrower_ids, loan_rows_without_fk)
            ]

            loan_insert_sql = """
                INSERT INTO loan_applications (
                    borrower_id,
                    loan_intent,
                    loan_grade,
                    loan_amnt,
                    loan_int_rate,
                    loan_percent_income,
                    loan_status,
                    data_source
                )
                VALUES %s;
            """
            execute_values(cur, loan_insert_sql, loan_rows, page_size=1000)

    elapsed = time.time() - start_time
    print(f"Başarılı: {len(borrower_ids)} müşteri ve kredi başvurusu {elapsed:.2f} saniyede aktarıldı.")


if __name__ == "__main__":
    seed_database()
