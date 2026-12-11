import os
import duckdb

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Create the 'processed' directory if it does not exist to avoid errors
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)
DB_PATH = os.path.join(PROCESSED_DIR, "credit_scoring.db")
CSV_PATH = os.path.join(ROOT_DIR, "data", "raw", "cs-training.csv")


def ingest_csv_to_duckdb(csv_path: str, db_path: str, table_name: str) -> None:
  """Read a CSV file and persist it as a table in a local DuckDB database."""
  if not os.path.exists(csv_path):
    raise FileNotFoundError(f"CSV file not found: {csv_path}")
  os.makedirs(os.path.dirname(db_path), exist_ok=True)
  con = duckdb.connect(db_path)
  con.execute(f"""
        CREATE OR REPLACE TABLE {table_name} AS 
        SELECT * FROM read_csv_auto('{csv_path}', header=true);
    """)
  count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
  print(f"Table '{table_name}' created in '{db_path}' with {count:,} records.")
  con.close()


def build_stg(db_path: str = DB_PATH) -> None:
  """raw -> stg: rename columns to snake_case, cast 'NA' to NULL. No row filtering."""
  con = duckdb.connect(db_path)
  try:
    con.execute("""
            CREATE OR REPLACE TABLE stg_credit_applications AS
            SELECT
                age,
                CAST(NULLIF("NumberOfDependents", 'NA') AS INTEGER) AS dependents,
                "NumberOfOpenCreditLinesAndLoans"                   AS open_credit_lines,
                "RevolvingUtilizationOfUnsecuredLines"              AS revolving_utilization,
                CAST(NULLIF("MonthlyIncome", 'NA') AS DOUBLE)       AS monthly_income,
                "DebtRatio"                                         AS debt_ratio,
                "NumberRealEstateLoansOrLines"                      AS real_estate_loans,
                "NumberOfTime30-59DaysPastDueNotWorse"              AS times_30_59_dpd,
                "NumberOfTime60-89DaysPastDueNotWorse"              AS times_60_89_dpd,
                "NumberOfTimes90DaysLate"                           AS times_90_dpd,
                "SeriousDlqin2yrs"                                  AS target
            FROM raw_credit_applications
        """)
  finally:
    con.close()