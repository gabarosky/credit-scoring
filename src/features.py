from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "processed" / "credit_scoring.db"

CAPS = {
    "revolving_utilization": 2.0,
    "times_30_59_dpd": 4,
    "times_60_89_dpd": 4,
    "times_90_dpd": 4,
    "debt_ratio": 3.0,
    "dependents": 4,
}

TARGET = "target"
STG_TABLE = "stg_credit_applications"
FEAT_TABLE = "features_credit_applications"


APPROVED_FEATURES = [
    "revolving_utilization",
    "age",
    "times_30_59_dpd",
    "times_60_89_dpd",
    "times_90_dpd",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "real_estate_loans",
    "dependents",
    "total_past_due",
]


def _get_con(read_only: bool = False) -> duckdb.DuckDBPyConnection:
  return duckdb.connect(str(DB_PATH), read_only=read_only)


def _build_features_sql(caps: dict) -> str:
  # SQL builds the SUPERSET (all candidate features)
  return f"""
        CREATE OR REPLACE TABLE {FEAT_TABLE} AS
        WITH base AS (
            SELECT
                target,
                revolving_utilization,
                age,
                times_30_59_dpd,
                times_60_89_dpd,
                times_90_dpd,
                debt_ratio,
                monthly_income,
                open_credit_lines,
                real_estate_loans,
                dependents
            FROM {STG_TABLE}
            WHERE age > 0
        )
        SELECT
            target,
            LEAST(revolving_utilization, {caps['revolving_utilization']}) AS revolving_utilization,
            age,
            LEAST(times_30_59_dpd, {caps['times_30_59_dpd']}) AS times_30_59_dpd,
            LEAST(times_60_89_dpd, {caps['times_60_89_dpd']}) AS times_60_89_dpd,
            LEAST(times_90_dpd,    {caps['times_90_dpd']})    AS times_90_dpd,
            LEAST(debt_ratio,      {caps['debt_ratio']})      AS debt_ratio,
            monthly_income,
            open_credit_lines,
            real_estate_loans,
            CASE WHEN dependents IS NULL THEN NULL
                 ELSE LEAST(dependents, {caps['dependents']}) END AS dependents,
            
            -- Indicator flags
            CASE WHEN monthly_income IS NULL THEN 1 ELSE 0 END AS income_missing_flag,
            CASE WHEN dependents     IS NULL THEN 1 ELSE 0 END AS dependents_missing_flag,
            CASE WHEN debt_ratio > {caps['debt_ratio']}
                  AND (monthly_income IS NULL OR monthly_income = 0)
                 THEN 1 ELSE 0 END AS high_debt_missing_income_flag,

            -- Algebraic and candidate features
            CASE WHEN age >= 30 AND age <= 60 THEN 1 ELSE 0 END AS age_30_60,
            CASE WHEN dependents > 0 THEN 1 WHEN dependents = 0 THEN 0 ELSE NULL END AS has_dependents,
            COALESCE(times_30_59_dpd,0) + 10*COALESCE(times_60_89_dpd,0) + 100*COALESCE(times_90_dpd,0) AS w_dpd_1_10_100,
            COALESCE(times_30_59_dpd,0) +  5*COALESCE(times_60_89_dpd,0) +  10*COALESCE(times_90_dpd,0) AS w_dpd_1_5_10,
            (COALESCE(times_30_59_dpd,0)+1) * (COALESCE(times_60_89_dpd,0)+1) * (COALESCE(times_90_dpd,0)+1) AS dpd_mult,
            monthly_income / (COALESCE(dependents, 0) + 1.0) AS income_per_person,
            monthly_income / (COALESCE(revolving_utilization, 0) + 1.0) AS income_over_revolving,
            revolving_utilization * open_credit_lines AS revolving_x_lines,
            revolving_utilization / (COALESCE(open_credit_lines, 0) + 1.0) AS revolving_over_lines,
            COALESCE(times_30_59_dpd, 0) + COALESCE(times_60_89_dpd, 0) + COALESCE(times_90_dpd, 0) AS total_past_due
            
        FROM base
    """


def build_features(caps: dict | None = None) -> None:
  con = _get_con()
  try:
    con.execute(_build_features_sql(caps or CAPS))
  finally:
    con.close()


def get_feature_columns() -> list[str]:
  """Return ONLY the 11 approved features for the final model."""
  return APPROVED_FEATURES