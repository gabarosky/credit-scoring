"""
Credit Scoring — Analyst Console (Streamlit)

Two tabs:
1. Score applicant: form + derived feature readout + PD + decision + SHAP waterfall
2. Expected Loss: individual EL rate vs portfolio break-even, with R/EAD what-if sliders

All model-level parameters (threshold, LGD, portfolio break-even) are read from
models/metadata.json. Nothing model-related is hardcoded.

Run from the repo root:
    streamlit run app/app.py
"""

import json
import sys
import threading
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd
import shap
import streamlit as st

_SHAP_PLOT_LOCK = threading.Lock()

# ------------------------------------------------------------
# Matplotlib + SHAP workarounds
# ------------------------------------------------------------
try:
    plt.rcParams["text.parse_math"] = False
except Exception:
    pass


def _strip_dollar_texts(fig) -> None:
    """Remove '$' and disable math parsing on all text artists in a figure."""
    for artist in fig.findobj(Text):
        try:
            artist.set_parse_math(False)
        except Exception:
            pass
        try:
            txt = artist.get_text()
            if "$" in txt:
                artist.set_text(txt.replace("$", ""))
        except Exception:
            pass

    for ax in fig.axes:
        for t in list(ax.texts):
            try:
                t.set_parse_math(False)
            except Exception:
                pass
            txt = t.get_text()
            if "$" in txt:
                t.set_text(txt.replace("$", ""))

        for lbl in ax.get_yticklabels() + ax.get_xticklabels():
            try:
                lbl.set_parse_math(False)
            except Exception:
                pass
            txt = lbl.get_text()
            if "$" in txt:
                lbl.set_text(txt.replace("$", ""))


def plot_shap_waterfall_native(
    values, base_value, data, feature_list, title="SHAP waterfall"
):
    """Render the native shap.plots.waterfall on a fresh figure."""
    vals = np.asarray(values, dtype=float).ravel()
    base = float(np.asarray(base_value).ravel()[0])
    row_data = np.asarray(data).ravel()

    exp = shap.Explanation(
        values=vals,
        base_values=base,
        data=row_data,
        feature_names=list(feature_list),
    )

    with _SHAP_PLOT_LOCK:
        fig = plt.figure(figsize=(12, 6.5), dpi=120)
        ax = fig.add_subplot(111)
        plt.sca(ax)
        shap.plots.waterfall(exp, max_display=len(feature_list), show=False)
        fig.canvas.draw()
        _strip_dollar_texts(fig)

        if title:
            fig.suptitle(title, fontsize=12, y=0.99)

        cur_ax = plt.gca()
        x0, x1 = cur_ax.get_xlim()
        span = x1 - x0
        if span > 0:
            cur_ax.set_xlim(x0 - 0.08 * span, x1 + 0.08 * span)

        fig.canvas.draw()
        _strip_dollar_texts(fig)
        return fig


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"

# ------------------------------------------------------------
# Feature caps — must match src/features.py CAPS
# ------------------------------------------------------------
try:
    from src.features import CAPS  # noqa: F401
except ImportError:
    CAPS = {
        "revolving_utilization": 2.0,
        "times_30_59_dpd": 4,
        "times_60_89_dpd": 4,
        "times_90_dpd": 4,
        "debt_ratio": 3.0,
        "dependents": 4,
    }

# ------------------------------------------------------------
# Page config
# ------------------------------------------------------------
st.set_page_config(
    page_title="Credit Scoring — Analyst Console",
    page_icon="💳",
    layout="wide",
)

# ------------------------------------------------------------
# Load artifacts
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if not (MODELS_DIR / "model.pkl").exists():
        st.error(
            "Model artifacts not found in `models/`. Run Notebook 03 to generate "
            "`model.pkl`, `explainer.pkl`, `feature_list.pkl`, and `metadata.json`."
        )
        st.stop()

    model = joblib.load(MODELS_DIR / "model.pkl")
    explainer = joblib.load(MODELS_DIR / "explainer.pkl")
    feature_list = joblib.load(MODELS_DIR / "feature_list.pkl")
    with open(MODELS_DIR / "metadata.json") as f:
        metadata = json.load(f)
    return model, explainer, feature_list, metadata


model, explainer, feature_list, metadata = load_artifacts()


@st.cache_data(show_spinner=False)
def compute_score_and_shap(feature_values_tuple, feature_names_tuple):
    """Compute pipeline PD, coherence check, and SHAP row arrays deterministically."""
    feature_names = list(feature_names_tuple)
    X_row = pd.DataFrame([dict(zip(feature_names, feature_values_tuple))])[feature_names]

    proba = float(model.predict_proba(X_row)[0, 1])

    imputer = model.named_steps["imputer"]
    winsorizer = model.named_steps["winsorizer"]
    clf = model.named_steps["clf"]

    X_imp = imputer.transform(X_row)
    X_win = winsorizer.transform(X_imp)
    if not isinstance(X_win, pd.DataFrame):
        X_win = pd.DataFrame(X_win, columns=feature_names)

    proba_win = float(clf.predict_proba(X_win)[0, 1])

    shap_exp = explainer(X_win)
    if shap_exp.values.ndim == 3:
        values = np.asarray(shap_exp.values[0, :, 1], dtype=float)
        base_val = (
            float(shap_exp.base_values[0, 1])
            if np.ndim(shap_exp.base_values) > 1
            else float(np.ravel(shap_exp.base_values)[0])
        )
    else:
        values = np.asarray(shap_exp.values[0], dtype=float)
        base_val = float(np.ravel(shap_exp.base_values)[0])

    row_data = np.asarray(shap_exp.data[0]).tolist()
    return proba, proba_win, values.tolist(), base_val, row_data


# ------------------------------------------------------------
# Metadata parameters
# ------------------------------------------------------------
THRESHOLD = metadata.get("threshold_reference")
LGD = metadata.get("business_params", {}).get("LGD")
R_BREAKEVEN_PORTFOLIO = metadata.get("metrics_at_reference", {}).get("r_breakeven")
RESTRICTION = metadata.get("business_params", {}).get("restriction", "—")
CALIBRATION = metadata.get("calibration", "—")
MODEL_NAME = metadata.get("model_name", "—")
CREATED_AT = metadata.get("created_at", "—")
METRICS_REF = metadata.get("metrics_at_reference", {})
CV_METRICS = metadata.get("cv_metrics", {})

if THRESHOLD is None or LGD is None:
    st.error(
        "metadata.json is missing `threshold_reference` or `business_params.LGD`. "
        "Re-run Notebook 03 to regenerate."
    )
    st.stop()

# ------------------------------------------------------------
# Presets & defaults
# ------------------------------------------------------------
INPUT_KEYS = [
    "age",
    "monthly_income_declared",
    "monthly_income",
    "dependents_declared",
    "dependents",
    "revolving_balance",
    "revolving_limit",
    "monthly_debt",
    "open_credit_lines",
    "real_estate_loans",
    "times_30_59_dpd",
    "times_60_89_dpd",
    "times_90_dpd",
]

PRESETS = {
    "approved": {
        "age": 52,
        "monthly_income_declared": True,
        "monthly_income": 11543.0,
        "dependents_declared": True,
        "dependents": 0,
        "revolving_balance": 1285.0,
        "revolving_limit": 5000.0,
        "monthly_debt": 3186.0,
        "open_credit_lines": 15,
        "real_estate_loans": 1,
        "times_30_59_dpd": 0,
        "times_60_89_dpd": 0,
        "times_90_dpd": 0,
    },
    "borderline": {
        "age": 51,
        "monthly_income_declared": True,
        "monthly_income": 1767.0,
        "dependents_declared": True,
        "dependents": 1,
        "revolving_balance": 4510.0,
        "revolving_limit": 5000.0,
        "monthly_debt": 1260.0,
        "open_credit_lines": 8,
        "real_estate_loans": 1,
        "times_30_59_dpd": 2,
        "times_60_89_dpd": 1,
        "times_90_dpd": 0,
    },
    "rejected": {
        "age": 41,
        "monthly_income_declared": True,
        "monthly_income": 3000.0,
        "dependents_declared": True,
        "dependents": 3,
        "revolving_balance": 2695.0,
        "revolving_limit": 5000.0,
        "monthly_debt": 3840.0,
        "open_credit_lines": 10,
        "real_estate_loans": 2,
        "times_30_59_dpd": 5,
        "times_60_89_dpd": 0,
        "times_90_dpd": 1,
    },
}

DEFAULT_VALUES = {
    "age": 35,
    "monthly_income_declared": True,
    "monthly_income": 5000.0,
    "dependents_declared": True,
    "dependents": 0,
    "revolving_balance": 1000.0,
    "revolving_limit": 5000.0,
    "monthly_debt": 500.0,
    "open_credit_lines": 5,
    "real_estate_loans": 0,
    "times_30_59_dpd": 0,
    "times_60_89_dpd": 0,
    "times_90_dpd": 0,
}

for k, v in DEFAULT_VALUES.items():
    if k not in st.session_state:
        st.session_state[k] = v


def current_input_signature(values_dict=None):
    src = values_dict if values_dict is not None else st.session_state
    return tuple(src[k] for k in INPUT_KEYS)


def build_features_dict(values_dict):
    monthly_income_declared = bool(values_dict["monthly_income_declared"])
    monthly_income = (
        float(values_dict["monthly_income"]) if monthly_income_declared else np.nan
    )
    dependents_declared = bool(values_dict["dependents_declared"])
    dependents = int(values_dict["dependents"]) if dependents_declared else np.nan

    revolving_balance = float(values_dict["revolving_balance"])
    revolving_limit = float(values_dict["revolving_limit"])
    monthly_debt = float(values_dict["monthly_debt"])
    open_credit_lines = int(values_dict["open_credit_lines"])
    real_estate_loans = int(values_dict["real_estate_loans"])
    age = int(values_dict["age"])
    times_30_59_dpd = int(values_dict["times_30_59_dpd"])
    times_60_89_dpd = int(values_dict["times_60_89_dpd"])
    times_90_dpd = int(values_dict["times_90_dpd"])

    if revolving_limit > 0:
        revolving_utilization_raw = revolving_balance / revolving_limit
    else:
        revolving_utilization_raw = np.nan
    revolving_utilization = (
        min(revolving_utilization_raw, CAPS["revolving_utilization"])
        if not pd.isna(revolving_utilization_raw)
        else np.nan
    )

    if monthly_income_declared:
        if monthly_income > 0:
            debt_ratio_raw = monthly_debt / monthly_income
        elif monthly_debt == 0:
            debt_ratio_raw = 0.0
        else:
            debt_ratio_raw = float("inf")
    else:
        debt_ratio_raw = np.nan
    debt_ratio = (
        min(debt_ratio_raw, CAPS["debt_ratio"])
        if not pd.isna(debt_ratio_raw)
        else np.nan
    )

    total_past_due = times_30_59_dpd + times_60_89_dpd + times_90_dpd
    times_30_59_capped = min(times_30_59_dpd, CAPS["times_30_59_dpd"])
    times_60_89_capped = min(times_60_89_dpd, CAPS["times_60_89_dpd"])
    times_90_capped = min(times_90_dpd, CAPS["times_90_dpd"])
    dependents_capped = (
        min(dependents, CAPS["dependents"]) if not pd.isna(dependents) else np.nan
    )

    features_dict = {
        "revolving_utilization": revolving_utilization,
        "age": age,
        "times_30_59_dpd": times_30_59_capped,
        "times_60_89_dpd": times_60_89_capped,
        "times_90_dpd": times_90_capped,
        "debt_ratio": debt_ratio,
        "monthly_income": monthly_income,
        "open_credit_lines": open_credit_lines,
        "real_estate_loans": real_estate_loans,
        "dependents": dependents_capped,
        "total_past_due": total_past_due,
    }

    warnings = []
    if (
        not pd.isna(revolving_utilization_raw)
        and revolving_utilization_raw > CAPS["revolving_utilization"]
    ):
        warnings.append(
            f"`revolving_utilization` capped: {revolving_utilization_raw:.3f} → {CAPS['revolving_utilization']:.1f}"
        )
    if not pd.isna(debt_ratio_raw) and debt_ratio_raw > CAPS["debt_ratio"]:
        raw_str = "∞ (zero income)" if np.isinf(debt_ratio_raw) else f"{debt_ratio_raw:.3f}"
        warnings.append(f"`debt_ratio` capped: {raw_str} → {CAPS['debt_ratio']:.1f}")
    if times_30_59_dpd > CAPS["times_30_59_dpd"]:
        warnings.append(
            f"`times_30_59_dpd` capped: {times_30_59_dpd} → {CAPS['times_30_59_dpd']}"
        )
    if times_60_89_dpd > CAPS["times_60_89_dpd"]:
        warnings.append(
            f"`times_60_89_dpd` capped: {times_60_89_dpd} → {CAPS['times_60_89_dpd']}"
        )
    if times_90_dpd > CAPS["times_90_dpd"]:
        warnings.append(f"`times_90_dpd` capped: {times_90_dpd} → {CAPS['times_90_dpd']}")
    if not pd.isna(dependents) and dependents > CAPS["dependents"]:
        warnings.append(f"`dependents` capped: {dependents} → {CAPS['dependents']}")

    return (
        features_dict,
        revolving_utilization,
        debt_ratio,
        total_past_due,
        warnings,
    )


def run_scoring_from_dict(values_dict):
    features_dict, _, _, _, _ = build_features_dict(values_dict)
    feature_names_tuple = tuple(feature_list)
    feature_values_tuple = tuple(
        None if pd.isna(features_dict[name]) else float(features_dict[name])
        for name in feature_list
    )
    proba, proba_win, shap_vals, shap_base, shap_data = compute_score_and_shap(
        feature_values_tuple, feature_names_tuple
    )
    decision = "APPROVED" if proba < THRESHOLD else "DECLINED"
    return {
        "proba": proba,
        "proba_win": proba_win,
        "decision": decision,
        "shap_vals": shap_vals,
        "shap_base": shap_base,
        "shap_data": shap_data,
        "signature": current_input_signature(values_dict),
    }


def load_preset_and_score(name: str) -> None:
    preset = PRESETS[name]
    for k, v in preset.items():
        st.session_state[k] = v
    result = run_scoring_from_dict(preset)
    st.session_state["score_result"] = result
    st.session_state["last_pd"] = float(result["proba"])
    st.session_state["last_decision"] = result["decision"]


# ------------------------------------------------------------
# Sidebar — model card
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## Model card")
    st.markdown(
        f"**Model:** `{MODEL_NAME}`  \n"
        f"**Threshold:** `{THRESHOLD:.4f}`  \n"
        f"**LGD:** `{LGD:.0%}`  \n"
        f"**Calibration:** {CALIBRATION}  \n"
        f"**Created:** {CREATED_AT}"
    )

    if METRICS_REF:
        st.markdown("### Portfolio metrics (reference)")
        st.markdown(
            f"- Approval rate: **{METRICS_REF.get('approval_rate', 0):.2%}**\n"
            f"- Bad rate: **{METRICS_REF.get('bad_rate_approved', 0):.2%}**\n"
            f"- EL rate: **{METRICS_REF.get('el_rate', 0):.2%}** of EAD\n"
            f"- R break-even: **{METRICS_REF.get('r_breakeven', 0):.2%}** of EAD"
        )

    if CV_METRICS:
        st.markdown("### Model performance (CV)")
        st.markdown(
            f"- AUC: **{CV_METRICS.get('auc', 0):.4f}**\n"
            f"- PR-AUC: **{CV_METRICS.get('pr_auc', 0):.4f}**\n"
            f"- Brier: **{CV_METRICS.get('brier', 0):.4f}**"
        )

    st.divider()
    st.caption(
        "Threshold and LGD are read from `models/metadata.json`. "
        "Change the policy in the Power BI simulator, re-run Notebook 03, "
        "and this app picks up the new threshold on restart."
    )

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.title("Credit Scoring — Analyst Console")
st.caption(
    f"Policy: `{RESTRICTION}`  ·  Threshold: `{THRESHOLD:.4f}`  ·  Model: `{MODEL_NAME}`"
)

tab_score, tab_el = st.tabs(["Score applicant", "Expected Loss"])

# ============================================================
# TAB 1 — Score applicant
# ============================================================
with tab_score:
    st.markdown("#### Quick fill")
    p1, p2, p3 = st.columns(3)
    p1.button(
        "Load approved case",
        on_click=load_preset_and_score,
        args=("approved",),
        width="stretch",
    )
    p2.button(
        "Load borderline case",
        on_click=load_preset_and_score,
        args=("borderline",),
        width="stretch",
    )
    p3.button(
        "Load rejected case",
        on_click=load_preset_and_score,
        args=("rejected",),
        width="stretch",
    )

    st.divider()

    # --- Applicant profile ---
    st.markdown("#### Applicant profile")
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", min_value=18, max_value=100, key="age")

    monthly_income_declared = c2.checkbox(
        "Monthly income declared", key="monthly_income_declared"
    )
    if monthly_income_declared:
        monthly_income = c2.number_input(
            "Monthly income (USD)", min_value=0.0, step=100.0, key="monthly_income"
        )
    else:
        c2.info("Not declared — pipeline imputer fills with training median")

    dependents_declared = c3.checkbox("Dependents declared", key="dependents_declared")
    if dependents_declared:
        dependents = c3.number_input(
            "Dependents", min_value=0, max_value=20, key="dependents"
        )
    else:
        c3.info("Not declared — pipeline imputer fills with training median")

    # --- Credit history ---
    st.markdown("#### Credit history")
    d1, d2, d3 = st.columns(3)
    revolving_balance = d1.number_input(
        "Revolving balance (USD)", min_value=0.0, step=100.0, key="revolving_balance"
    )
    revolving_limit = d2.number_input(
        "Revolving limit (USD)", min_value=1.0, step=100.0, key="revolving_limit"
    )
    monthly_debt = d3.number_input(
        "Monthly debt obligations (USD)", min_value=0.0, step=100.0, key="monthly_debt"
    )

    e1, e2 = st.columns(2)
    open_credit_lines = e1.number_input(
        "Open credit lines", min_value=0, max_value=50, key="open_credit_lines"
    )
    real_estate_loans = e2.number_input(
        "Real estate loans", min_value=0, max_value=20, key="real_estate_loans"
    )

    # --- Bureau delinquency ---
    st.markdown("#### Bureau delinquency")
    f1, f2, f3 = st.columns(3)
    times_30_59_dpd = f1.number_input(
        "Times 30–59 days past due", min_value=0, max_value=50, key="times_30_59_dpd"
    )
    times_60_89_dpd = f2.number_input(
        "Times 60–89 days past due", min_value=0, max_value=50, key="times_60_89_dpd"
    )
    times_90_dpd = f3.number_input(
        "Times 90+ days past due", min_value=0, max_value=50, key="times_90_dpd"
    )

    # ============================================================
    # Derived features readout
    # ============================================================
    st.divider()
    values_now = {k: st.session_state[k] for k in INPUT_KEYS}
    _, revolving_utilization, debt_ratio, total_past_due, warnings = build_features_dict(
        values_now
    )

    st.markdown("#### Derived features")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "revolving_utilization",
        f"{revolving_utilization:.3f}" if not pd.isna(revolving_utilization) else "—",
    )
    c2.metric(
        "debt_ratio",
        f"{debt_ratio:.3f}" if not pd.isna(debt_ratio) else "—",
    )
    c3.metric("total_past_due", f"{total_past_due}")

    if warnings:
        st.warning(
            "**Caps applied** (business rules from `src/features.py`):\n- "
            + "\n- ".join(warnings)
        )

    # ============================================================
    # Calculate button & conditional Score + SHAP
    # ============================================================
    st.divider()
    if st.button("Score applicant", type="primary", width="stretch"):
        result = run_scoring_from_dict(values_now)
        st.session_state["score_result"] = result
        st.session_state["last_pd"] = float(result["proba"])
        st.session_state["last_decision"] = result["decision"]

    saved = st.session_state.get("score_result")
    is_current = saved is not None and saved.get("signature") == current_input_signature(
        values_now
    )

    if not is_current:
        st.info("Inputs changed or not scored yet. Click **Score applicant** to view PD, decision, and SHAP waterfall.")
    else:
        proba = saved["proba"]
        proba_win = saved["proba_win"]
        decision = saved["decision"]
        emoji = "✅" if decision == "APPROVED" else "❌"

        st.markdown("#### Score")
        col_pd, col_decision, col_threshold = st.columns(3)
        col_pd.metric("Probability of default (PD)", f"{proba:.4f}")
        col_decision.metric("Decision", f"{emoji} {decision}")
        col_threshold.metric("Threshold", f"{THRESHOLD:.4f}")

        st.caption(
            f"Decision rule: PD {'<' if proba < THRESHOLD else '≥'} threshold  "
            f"({proba:.4f} {'<' if proba < THRESHOLD else '≥'} {THRESHOLD:.4f}) → **{decision}**"
        )

        st.markdown("#### SHAP — local explanation")
        if abs(proba - proba_win) > 1e-6:
            st.warning(
                f"Coherence check: pipeline PD={proba:.6f} vs clf(X_win) PD={proba_win:.6f}. "
                "SHAP may not fully align with the displayed PD."
            )

        fig = plot_shap_waterfall_native(
            values=saved["shap_vals"],
            base_value=saved["shap_base"],
            data=saved["shap_data"],
            feature_list=feature_list,
            title=f"SHAP waterfall — PD={proba:.4f}",
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

# ============================================================
# TAB 2 — Expected Loss (per individual client)
# ============================================================
with tab_el:
    st.markdown("#### Expected Loss for this applicant")

    if "last_pd" not in st.session_state:
        st.info("Score an applicant first (Tab: 'Score applicant').")
    else:
        pd_current = st.session_state["last_pd"]
        el_rate_individual = pd_current * LGD
        breakeven_individual = el_rate_individual / (1 - pd_current)

        st.markdown("##### Break-even comparison")
        c_ind, c_port, c_role = st.columns(3)
        c_ind.metric(
            "Individual break-even (R)",
            f"{breakeven_individual:.2%}",
            help="PD × LGD / (1 − PD). Minimum net revenue R (as % of EAD), "
            "earned only if the client pays, required to break even.",
            )
        if R_BREAKEVEN_PORTFOLIO is not None:
            c_port.metric(
                "Portfolio break-even (R)",
                f"{R_BREAKEVEN_PORTFOLIO:.2%}",
                help="Aggregate break-even at the reference threshold (metadata.json).",
            )
            if el_rate_individual < R_BREAKEVEN_PORTFOLIO:
                role = "Net contributor"
                icon = "🟢"
                detail = (
                    f"This applicant is a **net contributor** to the cross-subsidy: "
                    f"individual break-even (**{breakeven_individual:.2%}**) is below the "
                    f"portfolio's (**{R_BREAKEVEN_PORTFOLIO:.2%}**). Approving generates "
                    "above-average margin."
                )
            else:
                role = "Net recipient"
                icon = "🔴"
                detail = (
                    f"This applicant is a **net recipient** of the cross-subsidy: "
                    f"individual break-even (**{breakeven_individual:.2%}**) is at or above "
                    f"the portfolio's (**{R_BREAKEVEN_PORTFOLIO:.2%}**). This loan requires "
                    "more revenue than average to break even, and is subsidized by the rest "
                    "of the portfolio."
                )
            c_role.metric("Role in cross-subsidy", f"{icon} {role}")
            st.markdown(detail)

        st.divider()

        st.markdown("##### What-if: revenue and exposure")
        st.caption(
            "Simulation parameters — not model outputs. "
            "Move to see how individual profit scales."
        )

        col_r, col_ead = st.columns(2)
        R_val = col_r.slider(
            "Net revenue R (% of EAD)",
            min_value=0.05,
            max_value=0.30,
            value=0.12,
            step=0.01,
            help="Interest minus costs, as a fraction of the loan amount, if the client pays.",
        )
        EAD_val = col_ead.slider(
            "EAD — Loan amount (USD)",
            min_value=1_000,
            max_value=50_000,
            value=10_000,
            step=1_000,
            help="Exposure at default: amount owed at the moment of default.",
        )

        el_individual_usd = el_rate_individual * EAD_val
        revenue_usd = R_val * EAD_val
        profit_per_loan = (1 - pd_current) * revenue_usd - el_individual_usd

        c1, c2, c3 = st.columns(3)
        c1.metric("Expected Loss (USD)", f"${el_individual_usd:,.0f}")
        c2.metric("Revenue if paid (USD)", f"${revenue_usd:,.0f}")
        c3.metric("Profit per loan (USD)", f"${profit_per_loan:,.0f}")
        if profit_per_loan < 0:
            st.caption("⚠️ Net loss at this R for this applicant.")

        st.markdown(
            f"**Break-even R for this applicant:** `{breakeven_individual:.2%}` of EAD.  \n"
            f"At R = `{R_val:.1%}`, this loan is "
            f"**{'profitable' if profit_per_loan > 0 else 'a net loss'}** in expectation."
        )

        st.markdown("##### Profit curve vs R (fixed EAD)")
        R_grid = np.linspace(0, max(0.30, breakeven_individual * 1.2), 100)
        profit_grid = ((1 - pd_current) * R_grid - el_rate_individual) * EAD_val

        fig2, ax = plt.subplots(figsize=(9, 4), dpi=100)
        ax.plot(R_grid * 100, profit_grid, color="#2E7D32", linewidth=2)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.axvline(
            breakeven_individual * 100,
            color="#7A1F1F",
            linestyle=":",
            label=f"Break-even R = {breakeven_individual:.2%}",
        )
        ax.axvline(
            R_val * 100,
            color="#1F3A5F",
            linestyle="--",
            alpha=0.7,
            label=f"Selected R = {R_val:.0%}",
        )
        ax.set_xlabel("Net revenue R (%)")
        ax.set_ylabel("Profit per loan (USD)")
        ax.set_title("Profit vs R (fixed EAD)")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)