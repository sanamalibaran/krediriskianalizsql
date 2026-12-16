-- 1. Müşteri / Başvuru Sahibi Tablosu
CREATE TABLE IF NOT EXISTS borrowers (
    borrower_id SERIAL PRIMARY KEY,
    person_age SMALLINT NOT NULL CHECK (person_age > 0),
    person_income INTEGER NOT NULL CHECK (person_income >= 0),
    person_home_ownership VARCHAR(20) NOT NULL,
    person_emp_length NUMERIC(5, 1), -- CSV'de boş değerler olduğu için NULL bırakıldı
    cb_person_default_on_file CHAR(1) NOT NULL CHECK (cb_person_default_on_file IN ('Y', 'N')),
    cb_person_cred_hist_length SMALLINT NOT NULL CHECK (cb_person_cred_hist_length >= 0),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. Kredi Başvuruları Tablosu
CREATE TABLE IF NOT EXISTS loan_applications (
    loan_id SERIAL PRIMARY KEY,
    borrower_id INTEGER NOT NULL REFERENCES borrowers(borrower_id) ON DELETE CASCADE,
    loan_intent VARCHAR(30) NOT NULL,
    loan_grade CHAR(1) NOT NULL,
    loan_amnt INTEGER NOT NULL CHECK (loan_amnt > 0),
    loan_int_rate NUMERIC(5, 2), -- CSV'de boş faiz oranları olduğu için NULL bırakıldı
    loan_percent_income NUMERIC(5, 2) NOT NULL,
    loan_status SMALLINT CHECK (loan_status IN (0, 1)), -- Yeni başvurularda başlangıçta NULL olabilir
    data_source VARCHAR(20) NOT NULL DEFAULT 'seed', -- 'seed' (Kaggle) veya 'app' (arayüzden gelen)
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Makine Öğrenmesi Tahmin Çıktıları Tablosu (İki yönlü akış)
CREATE TABLE IF NOT EXISTS risk_predictions (
    prediction_id SERIAL PRIMARY KEY,
    loan_id INTEGER NOT NULL REFERENCES loan_applications(loan_id) ON DELETE CASCADE,
    model_name VARCHAR(50) NOT NULL,
    model_version VARCHAR(20) NOT NULL DEFAULT 'v1.0',
    predicted_status SMALLINT NOT NULL CHECK (predicted_status IN (0, 1)),
    risk_probability NUMERIC(5, 4) NOT NULL CHECK (risk_probability >= 0 AND risk_probability <= 1),
    risk_level VARCHAR(15) NOT NULL,
    predicted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Performans İndeksleri
CREATE INDEX IF NOT EXISTS idx_loan_applications_borrower_id
    ON loan_applications(borrower_id);

CREATE INDEX IF NOT EXISTS idx_loan_applications_source_status
    ON loan_applications(data_source, loan_status);

CREATE INDEX IF NOT EXISTS idx_risk_predictions_loan_id
    ON risk_predictions(loan_id);

CREATE INDEX IF NOT EXISTS idx_risk_predictions_predicted_at
    ON risk_predictions(predicted_at DESC);
