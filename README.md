# Deployable Credit Scoring: From Interpretability to Policy Simulation

## 1. Business Problem

Credit origination requires a constant balance between **volume and risk**. Approving an applicant who will default (false negative) causes a direct loss, while rejecting a creditworthy borrower (false positive) creates an opportunity cost. To mitigate this, financial institutions use credit scoring systems that assign a probability of default (PD).

The goal of this project is to build a decision engine that not only predicts risk, but also translates that probability into **financial impact (Expected Loss)**. Using customer data with and without delinquency history, we built a Machine Learning model (LightGBM) tuned to output **calibrated probabilities**.

The project addresses the problem across three pillars:
1. **Origination policy:** Expected Loss simulation (`EL = PD × LGD × EAD`) and approval threshold definition.
2. **Explainability and auditing:** Analyzing model decisions with SHAP.
3. **Deployment (MLOps):** Artifact serialization, environment setup, and an interactive **Credit Scoring Analyst Console** in Streamlit. Live demo: [https://credit-scoringapp.streamlit.app/](https://credit-scoringapp.streamlit.app/).

## 2. External Validation and Leaderboard

We used the public **"Give Me Some Credit"** dataset (Kaggle). To ensure the pipeline has no data leakage, the model was evaluated on the original competition test set.

| Metric | AUC |
| :--- | :--- |
| Local Cross-Validation (5-fold) | 0.8661 |
| Kaggle Public Leaderboard (30% data) | 0.86195 |
| **Kaggle Private Leaderboard (70% data)** | **0.86851** |

The alignment between local validation and the private leaderboard confirms there is no overfitting. This score would place around Top 32 in the Kaggle competition using a single calibrated, explainable LightGBM model, prioritizing business utility over raw leaderboard rank.

## 3. Methodology and Model Selection

Modeling was split into two stages: an initial benchmark to select the most promising model family, followed by fine-tuning on the winner. Because the dataset has a class imbalance (6.68% defaults), we prioritized **PR-AUC** (Precision-Recall AUC) over standard ROC-AUC, as it better captures risk concentration in the upper tail.

### 3.1. Initial Benchmark (Default Parameters)
Three model families were evaluated using their default settings (no manual tuning) to measure their baseline ability to capture credit risk:

| Model (Defaults) | AUC | PR-AUC | Brier Score |
| :--- | :--- | :--- | :--- |
| Logistic Regression | 0.8538 | 0.3814 | 0.0508 |
| Random Forest | 0.8607 | 0.3963 | 0.0493 |
| **LightGBM Baseline** | **0.8645** | **0.3988** | **0.0491** |

**Decision:** LightGBM was the top-performing model family, outperforming the regulatory baseline (Logistic Regression) in discrimination (+0.011 AUC, +0.017 PR-AUC). Resampling and weighting techniques (SMOTE and `scale_pos_weight`) were dropped because they severely degraded Brier Score (calibration) without meaningful gains in PR-AUC.

### 3.2. Tuning and Final Model
On the winning model family (LightGBM), we ran `RandomizedSearchCV` (12 combinations, 5-fold CV) directly optimizing PR-AUC. Optimal hyperparameters included `learning_rate=0.01`, `n_estimators=500`, and L2 regularization (`reg_lambda=1.0`).

| Model | AUC | Gini | PR-AUC | Brier Score | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| LightGBM Baseline | 0.8645 | 0.7290 | 0.3988 | 0.0491 | Rejected |
| **Tuned LightGBM** | **0.8661** | **0.7322** | **0.4059** | **0.0488** | **Selected** |

**Calibration note:** Despite tuning, the final model did not need post-hoc calibration (Platt/Isotonic). Its `Expected Calibration Error (ECE)` was **0.0010**, showing that predicted probabilities are well-calibrated and suitable for Expected Loss calculation.

## 4. Business Logic: Expected Loss

The approval cutoff was set using the prudential Basel formula: `EL = PD × LGD × EAD`.
- **LGD:** Assumed at 60%.
- **EAD:** Reported as a percentage of the loan amount.
- **Selected policy:** Maximize approval volume subject to `bad_rate <= 5.0%`.

**Final threshold:** `0.4073`.
- **Approval rate:** 96.61%.
- **Portfolio bad rate:** 4.99%.
- **EL rate (break-even):** 3.01% of the loaned amount.

*(The notebook exports `policy_curve.csv`, allowing simulation of alternative risk appetites).*

## 5. Explainability with SHAP

To ensure model auditability, we used SHAP (SHapley Additive exPlanations).

**Global Feature Importance:**
The most influential features are revolving credit utilization (`revolving_utilization`), historical past-due counts (`total_past_due`), and age (`age`).

<p align="center">
  <img src="https://raw.githubusercontent.com/gabarosky/credit-scoring/main/assets/summary_plot.png" alt="SHAP Summary" width="800">
</p>

**Local Explainability (Waterfall):**
The model explains why a specific applicant was approved or declined, showing each feature's exact contribution to the final score.

<p align="center">
  <img src="https://raw.githubusercontent.com/gabarosky/credit-scoring/main/assets/shap_waterfall_3.png" alt="SHAP Waterfall" width="800">
</p>

## 6. Policy Simulator (Power BI)

The model does not make the final decision: it produces the frontier. The executive chooses the operating point. This Power BI dashboard lets risk leadership pick a policy and see the financial impact in real time.

**Two selectable policies:**
- **A — Maximize volume:** maximize approval rate subject to `bad_rate <= X`.
- **B — Maximize quality:** minimize bad rate subject to `approval >= Y`.

**What the simulator recomputes live:** threshold, approval rate, bad rate, Expected Loss, and estimated profit, as a function of net revenue (`R`) and exposure per loan (`EAD`).

**Two visual references:**
- The **policy frontier** (approval vs bad rate) with the selected operating point highlighted.
- The **profit curve** across all thresholds, with the optimum marked.

The dashboard is powered by `models/policy_curve.csv`, exported by the notebook. It contains ~500 candidate thresholds, so any point on the curve is reachable by moving the sliders. Because `el_rate` is stored as a fraction of `EAD`, moving the `EAD` slider rescales all dollar figures consistently.

<p align="center">
  <img src="https://raw.githubusercontent.com/gabarosky/credit-scoring/main/assets/powerbi_simulator.png" alt="Power BI Policy Simulator" width="900">
</p>

## 7. Repository Structure

```text
credit-scoring-project/
│
├── assets/                # Images and charts for the README
│   ├── shap_summary.png
│   ├── shap_waterfall.png
│   └── powerbi_simulator.png
│
├── data/                  # (Entire folder is gitignored)
│   ├── raw/               # Raw datasets downloaded from Kaggle
│   │   ├── cs-training.csv
│   │   └── cs-test.csv
│   ├── processed/         # Analytical database generated by DuckDB
│   │   └── credit_scoring.db
│   └── submissions/       # Files generated for the leaderboard
│       └── submission_kaggle.csv
│
├── notebooks/             # Jupyter Notebooks (EDA, Feature Eng, Modeling)
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling_shap.ipynb
│
├── src/                   # Modular Python source code
│   ├── __init__.py
│   ├── data_prep.py       # Initial ingestion and staging in DuckDB
│   ├── features.py        # Feature creation and business caps
│   ├── train.py           # Training, pipelines, and MLflow tracking
│   └── predict.py         # Batch inference (submission generation)
│
├── app/                   # Streamlit application (Credit Scoring Analyst Console)
│   └── app.py
│
├── powerbi/               # Policy simulator dashboard
│   └── credit_scoring_simulator.pbix
│
├── models/                # Model artifacts
│   ├── model.pkl          # Serialized pipeline
│   ├── explainer.pkl      # SHAP TreeExplainer
│   ├── feature_list.pkl   # List of the 11 final features
│   ├── metadata.json      # Configuration, metrics, and threshold
│   └── policy_curve.csv   # Trade-off curve for business simulation
│
├── mlruns/                # Local MLflow tracking (gitignored)
│
├── setup.py               # Configuration to install the local package
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. How to Run the Project Locally

### 1. Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Install the project in editable mode (so Python recognizes the `src/` module):
```bash
pip install -e .
```

### 3. Launch the Streamlit Analyst Console:
```bash
streamlit run app/app.py
```
Live demo: [https://credit-scoringapp.streamlit.app/](https://credit-scoringapp.streamlit.app/)

### 4. Open the MLflow UI (experiment history):
```bash
mlflow ui
```

### 5. Generate batch predictions (e.g., for Kaggle):
```bash
python -m src.predict
```

### 6. Open the Power BI policy simulator:
Open `powerbi/credit_scoring_simulator.pbix` in Power BI Desktop. If prompted, refresh the data source and point it to `models/policy_curve.csv`. The dashboard reads `el_rate` only; `el_per_loan` and `total_el` are ignored because they assume a fixed EAD.

## 9. Roadmap (Next Steps)

- **Done — Web Application (Streamlit):** Interactive Credit Scoring Analyst Console with preset applicant loading, explicit scoring trigger, PD/policy evaluation, and SHAP waterfall explanations ([https://credit-scoringapp.streamlit.app/](https://credit-scoringapp.streamlit.app/)).
- **In progress — Live Deployment & Monitoring:** Verify the deployed console end-to-end and track drift/latency in production.