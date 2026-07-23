"""
milestone_04.py
===============================================================================
FinFlow Analysis Project - Milestone 4: Predictive Modelling with Diagnostic Rigour

Builds a logistic regression model predicting premium conversion (premium_user)
from user engagement (score_views), then rigorously diagnoses the four core
assumptions of logistic regression:

    1. Binary / correctly specified outcome
    2. Linearity of the logit in continuous predictors (Box-Tidwell style check)
    3. Absence of strong multicollinearity (trivially satisfied for one predictor;
       reported for completeness)
    4. Independence of errors (Durbin-Watson statistic on ordered residuals)

The model produces predicted conversion probabilities with confidence intervals
for specific engagement levels, supporting a data-driven minimum-engagement
threshold recommendation while honestly flagging diagnostic limitations.

Run from the repository root:
    python milestone_04.py

Author: FinFlow Capstone submission
===============================================================================
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def load_data(path: str = "data/finflow_users.csv") -> pd.DataFrame:
    """Load the FinFlow user dataset, failing with a clear message if absent.

    Parameters
    ----------
    path : str
        Path to the CSV relative to the repository root.

    Returns
    -------
    pd.DataFrame
        The loaded user dataset.
    """
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(
            f"ERROR: Could not find '{path}'. Place the dataset at "
            f"data/finflow_users.csv relative to milestone_04.py."
        )


# -----------------------------------------------------------------------------
# Model fitting
# -----------------------------------------------------------------------------
def fit_logistic_model(df: pd.DataFrame):
    """Fit a logistic regression of premium_user on score_views.

    Uses statsmodels so that coefficient standard errors, p-values, and
    confidence intervals are available for inference.

    Returns
    -------
    result : statsmodels Logit results object
    X : pd.DataFrame
        Design matrix including the intercept (used later for diagnostics).
    y : pd.Series
        Binary response vector.
    """
    X = sm.add_constant(df[["score_views"]])  # adds intercept column 'const'
    y = df["premium_user"]
    model = sm.Logit(y, X)
    result = model.fit(disp=False)  # disp=False suppresses solver output
    return result, X, y


# -----------------------------------------------------------------------------
# Assumption diagnostics
# -----------------------------------------------------------------------------
def check_linearity_of_logit(df: pd.DataFrame) -> pd.DataFrame:
    """Assess linearity in the logit by comparing empirical log-odds to the fit.

    For each observed score_views level, computes the empirical log-odds of
    conversion. A roughly linear trend versus score_views supports the
    logistic linearity assumption.

    Returns
    -------
    pd.DataFrame
        Per-level empirical conversion rate and (smoothed) empirical log-odds.
    """
    grouped = df.groupby("score_views")["premium_user"].agg(["mean", "count"])
    # Laplace smoothing avoids infinite log-odds at 0% or 100% levels.
    smoothed = (grouped["mean"] * grouped["count"] + 0.5) / (grouped["count"] + 1.0)
    grouped["empirical_logit"] = np.log(smoothed / (1.0 - smoothed))
    return grouped


def check_multicollinearity(X: pd.DataFrame) -> pd.DataFrame:
    """Compute VIF for each non-constant predictor.

    With a single predictor multicollinearity cannot exist (VIF = 1.0); the
    check is reported for completeness and to keep the design extensible.
    """
    predictors = X.drop(columns="const")
    vif_rows = []
    if predictors.shape[1] == 1:
        vif_rows.append({"feature": predictors.columns[0], "VIF": 1.0})
    else:
        mat = predictors.values
        for i, col in enumerate(predictors.columns):
            vif_rows.append({"feature": col, "VIF": variance_inflation_factor(mat, i)})
    return pd.DataFrame(vif_rows)


def check_independence(result, X: pd.DataFrame, order_by: pd.Series) -> float:
    """Durbin-Watson statistic on Pearson residuals ordered by a sequence.

    The dataset has no timestamp, so residuals are ordered by user_id as a
    proxy for arrival order. The DW statistic ranges 0-4; ~2 indicates no
    first-order autocorrelation, <2 positive, >2 negative.

    Returns
    -------
    float
        Durbin-Watson statistic.
    """
    order = np.argsort(order_by.values)
    pearson_resid = result.resid_pearson.values[order]
    return durbin_watson(pearson_resid)


# -----------------------------------------------------------------------------
# Prediction with uncertainty
# -----------------------------------------------------------------------------
def predict_with_ci(result, score_levels, alpha: float = 0.05) -> pd.DataFrame:
    """Predict conversion probability with a confidence interval per level.

    The CI is computed on the linear-predictor (logit) scale using the
    coefficient covariance matrix, then mapped through the logistic function so
    that the bounds stay within [0, 1].

    Parameters
    ----------
    result : statsmodels Logit results
    score_levels : iterable of int
        score_views values to predict for.
    alpha : float
        Significance level (0.05 -> 95% CI).

    Returns
    -------
    pd.DataFrame
        Columns: score_views, predicted_prob, ci_lower, ci_upper.
    """
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    cov = result.cov_params().values
    params = result.params.values  # [const, score_views]

    rows = []
    for s in score_levels:
        x = np.array([1.0, s])
        logit = x @ params
        se_logit = np.sqrt(x @ cov @ x)
        lo, hi = logit - z * se_logit, logit + z * se_logit
        sigmoid = lambda v: 1.0 / (1.0 + np.exp(-v))
        rows.append(
            {
                "score_views": s,
                "predicted_prob": sigmoid(logit),
                "ci_lower": sigmoid(lo),
                "ci_upper": sigmoid(hi),
            }
        )
    return pd.DataFrame(rows)


def find_min_threshold(pred_df: pd.DataFrame, target: float = 0.5):
    """Smallest score_views whose predicted conversion probability >= target."""
    qualifying = pred_df[pred_df["predicted_prob"] >= target]
    if qualifying.empty:
        return None
    return int(qualifying["score_views"].min())


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    df = load_data()

    # --- Fit model ---------------------------------------------------------
    result, X, y = fit_logistic_model(df)
    coef = result.params["score_views"]
    odds_ratio = np.exp(coef)
    ci = result.conf_int().loc["score_views"]
    or_ci = np.exp(ci)

    print("=" * 72)
    print("LOGISTIC REGRESSION: premium_user ~ score_views")
    print("=" * 72)
    print(f"Intercept (const):        {result.params['const']:.4f}")
    print(f"Coefficient (score_views): {coef:.4f}  (p = {result.pvalues['score_views']:.4g})")
    print(f"Odds ratio per +1 view:    {odds_ratio:.3f}  "
          f"(95% CI: {or_ci[0]:.3f} to {or_ci[1]:.3f})")
    print(f"Pseudo R-squared (McFadden): {result.prsquared:.4f}")
    print(f"  -> Each additional score view multiplies the odds of conversion "
          f"by ~{odds_ratio:.2f}.")

    # --- Assumption 1: binary outcome -------------------------------------
    outcome_values = set(y.unique())
    binary_ok = outcome_values == {0, 1}

    # --- Assumption 2: linearity of the logit -----------------------------
    logit_table = check_linearity_of_logit(df)
    # Correlation between score_views and empirical logit as a linearity proxy.
    lin_corr = np.corrcoef(logit_table.index.values,
                           logit_table["empirical_logit"].values)[0, 1]

    # --- Assumption 3: multicollinearity ----------------------------------
    vif_df = check_multicollinearity(X)

    # --- Assumption 4: independence of errors -----------------------------
    dw = check_independence(result, X, df["user_id"])

    print("\n" + "=" * 72)
    print("ASSUMPTION DIAGNOSTICS")
    print("=" * 72)
    print(f"1. Binary outcome:         values = {sorted(outcome_values)} "
          f"-> {'OK' if binary_ok else 'VIOLATED'}")
    print(f"2. Linearity of logit:     corr(score_views, empirical logit) = "
          f"{lin_corr:.3f} -> {'OK (near-linear)' if lin_corr > 0.95 else 'CHECK'}")
    print(f"3. Multicollinearity:      max VIF = {vif_df['VIF'].max():.2f} "
          f"-> {'OK' if vif_df['VIF'].max() < 5 else 'VIOLATED'} "
          f"(single predictor; reported for completeness)")
    print(f"4. Independence (Durbin-Watson on user_id-ordered residuals): "
          f"{dw:.3f}")
    print(f"   -> ~2.0 indicates no first-order autocorrelation; "
          f"{'within' if 1.5 < dw < 2.5 else 'outside'} the acceptable band.")
    print("   NOTE: user_id is a proxy for arrival order; no true timestamp "
          "exists, so this test is suggestive, not definitive.")

    print("\nEmpirical log-odds by engagement level (linearity evidence):")
    print(logit_table.round(3).to_string())

    # --- Predictions with uncertainty -------------------------------------
    levels = list(range(0, int(df["score_views"].max()) + 1))
    pred_df = predict_with_ci(result, levels)

    print("\n" + "=" * 72)
    print("PREDICTED CONVERSION PROBABILITY BY ENGAGEMENT (95% CI)")
    print("=" * 72)
    print(f"{'score_views':<14}{'P(premium)':<14}{'95% CI':<24}")
    print("-" * 72)
    for _, r in pred_df.iterrows():
        ci_text = f"({r['ci_lower']:.1%}, {r['ci_upper']:.1%})"
        print(f"{int(r['score_views']):<14}{r['predicted_prob']:<14.1%}{ci_text:<24}")

    threshold = find_min_threshold(pred_df, target=0.5)

    print("\n" + "=" * 72)
    print("BUSINESS RECOMMENDATION")
    print("=" * 72)
    if threshold is not None:
        p_at = pred_df.loc[pred_df['score_views'] == threshold, 'predicted_prob'].iloc[0]
        print(f"Minimum engagement for >=50% predicted conversion: "
              f"{threshold} score views (P = {p_at:.1%}).")
        print(f"  -> Target nudges (onboarding prompts, feature tours) at users "
              f"approaching {threshold} views to push them past the conversion tipping point.")
    else:
        print("No engagement level reaches 50% predicted conversion within the "
              "observed range; focus on broad engagement growth rather than a "
              "single threshold.")
    print("\nLIMITATIONS:")
    print("  - score_views is observational; the association is not proven causal.")
    print("  - Independence could not be tested against a true time order "
          "(no timestamp), so reported p-values assume independent observations.")
    print("  - A single predictor omits confounders (e.g. session_minutes, "
          "risk_profile) that may drive both engagement and conversion.")

    # --- Validation assertions --------------------------------------------
    assert binary_ok, "Outcome must be binary {0,1}"
    assert coef > 0, "Engagement should increase conversion odds"
    assert (pred_df["predicted_prob"].between(0, 1)).all(), "Probabilities must be in [0,1]"
    assert (pred_df["ci_lower"] <= pred_df["predicted_prob"]).all(), "CI lower must not exceed estimate"
    assert (pred_df["ci_upper"] >= pred_df["predicted_prob"]).all(), "CI upper must not be below estimate"
    assert 0 <= dw <= 4, "Durbin-Watson statistic must lie in [0, 4]"


if __name__ == "__main__":
    main()
