import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "cb_person_cred_hist_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "cb_person_default_on_file",
    "loan_intent",
    "loan_grade",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mantıksız aykırı değerleri (ör. yaş > 100, çalışma yılı > 60) NaN'a çevirir."""
    cleaned = df.copy()
    if "person_age" in cleaned.columns:
        cleaned.loc[cleaned["person_age"] > 100, "person_age"] = np.nan
    if "person_emp_length" in cleaned.columns:
        cleaned.loc[cleaned["person_emp_length"] > 60, "person_emp_length"] = np.nan
    return cleaned
