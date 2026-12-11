from pathlib import Path
import joblib
import pandas as pd
from src.features import get_feature_columns

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# Updated paths
TEST_PATH = ROOT / "data" / "raw" / "cs-test.csv"
OUT_DIR = ROOT / "data" / "submissions"
OUT_PATH = OUT_DIR / "submission_kaggle.csv"

# Ensure the 'submissions' directory exists
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_model():
  return joblib.load(MODELS_DIR / "model.pkl")


def transform_raw(df: pd.DataFrame) -> pd.DataFrame:
  df = df.rename(columns={
      "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
      "age": "age",
      "NumberOfTime30-59DaysPastDueNotWorse": "times_30_59_dpd",
      "NumberOfTime60-89DaysPastDueNotWorse": "times_60_89_dpd",
      "NumberOfTimes90DaysLate": "times_90_dpd",
      "DebtRatio": "debt_ratio",
      "MonthlyIncome": "monthly_income",
      "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
      "NumberRealEstateLoansOrLines": "real_estate_loans",
      "NumberOfDependents": "dependents",
  })

  # Compute only total_past_due (the only approved engineered feature)
  df["total_past_due"] = (
      df["times_30_59_dpd"].fillna(0)
      + df["times_60_89_dpd"].fillna(0)
      + df["times_90_dpd"].fillna(0)
  )

  # Fixed business caps
  caps = {
      "revolving_utilization": 2.0,
      "times_30_59_dpd": 4,
      "times_60_89_dpd": 4,
      "times_90_dpd": 4,
      "debt_ratio": 3.0,
      "dependents": 4,
  }
  for col, cap in caps.items():
    if col in df.columns:
      df[col] = df[col].clip(upper=cap)

  return df


def predict_batch(df_raw: pd.DataFrame, model=None) -> pd.Series:
  if model is None:
    model = load_model()
  df_features = transform_raw(df_raw)
  FEATURES = get_feature_columns()  # Returns only the 11 approved features
  X = df_features[FEATURES]
  probs = model.predict_proba(X)[:, 1]
  return pd.Series(probs, index=X.index)


def generate_kaggle_submission(test_path: Path, out_path: Path):
  df_test = pd.read_csv(test_path)
  probs = predict_batch(df_test)
  submission = pd.DataFrame({"Id": df_test.index + 1, "Probability": probs})
  submission.to_csv(out_path, index=False)
  print(f"✅ File generated: {out_path}")


if __name__ == "__main__":
  generate_kaggle_submission(TEST_PATH, OUT_PATH)