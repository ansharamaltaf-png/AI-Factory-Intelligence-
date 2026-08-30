"""
Stage VI - Explainable AI
Uses SHAP if installed.
Falls back to permutation importance + feature_importances_.
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from data_pipeline import FEATURE_COLS, TARGET_COL

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


def _get_shap_values(explainer, X):
    """Handle different SHAP output formats across SHAP versions."""
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        # Old SHAP format: [class_0, class_1]
        return np.asarray(shap_values[1])

    values = np.asarray(shap_values)

    # New SHAP format for binary classification:
    # (samples, features, classes)
    if values.ndim == 3:
        return values[:, :, 1]

    # Normal format:
    # (samples, features)
    if values.ndim == 2:
        return values

    return np.squeeze(values)


def global_feature_importance(clf, X: pd.DataFrame, y=None):
    if HAS_SHAP:
        explainer = shap.TreeExplainer(clf)
        vals = _get_shap_values(explainer, X)

        importance = np.abs(vals).mean(axis=0)
        importance = np.asarray(importance).reshape(-1)

        method = "SHAP (TreeExplainer)"

    elif y is not None:
        result = permutation_importance(
            clf,
            X,
            y,
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )

        importance = np.asarray(
            result.importances_mean
        ).reshape(-1)

        method = "Permutation importance"

    else:
        importance = np.asarray(
            clf.feature_importances_
        ).reshape(-1)

        method = "Impurity-based feature_importances_"

    order = np.argsort(importance)[::-1]

    return {
        "method": method,
        "features": [X.columns[i] for i in order],
        "importance": [float(importance[i]) for i in order],
    }


def explain_instance(clf, x_row: pd.Series):
    """Local explanation for a single machine reading."""

    X = pd.DataFrame([x_row[FEATURE_COLS]])

    proba = float(clf.predict_proba(X)[0, 1])

    if HAS_SHAP:
        explainer = shap.TreeExplainer(clf)
        vals = _get_shap_values(explainer, X)

        # One row only
        vals = np.asarray(vals).reshape(-1)

        contribs = sorted(
            zip(FEATURE_COLS, vals),
            key=lambda t: abs(float(t[1])),
            reverse=True
        )

        method = "SHAP"

    else:
        # Fallback if SHAP is unavailable
        contribs = []
        base = proba

        for f in FEATURE_COLS:
            perturbed = X.copy()
            perturbed[f] = X[f].values[0] * 0

            new_proba = float(
                clf.predict_proba(perturbed)[0, 1]
            )

            contribs.append(
                (f, base - new_proba)
            )

        contribs = sorted(
            contribs,
            key=lambda t: abs(float(t[1])),
            reverse=True
        )

        method = "Leave-one-out perturbation (SHAP unavailable)"

    top = contribs[:5]

    narrative = human_readable_explanation(
        proba,
        top
    )

    return {
        "failure_probability": proba,
        "method": method,
        "top_contributors": [
            {
                "feature": f,
                "contribution": float(c)
            }
            for f, c in top
        ],
        "narrative": narrative,
    }


def human_readable_explanation(
    proba: float,
    top_contributors
) -> str:

    risk = (
        "HIGH"
        if proba >= 0.5
        else "ELEVATED"
        if proba >= 0.2
        else "LOW"
    )

    drivers = ", ".join(
        f"{f} ({'+' if c > 0 else ''}{float(c):.3f})"
        for f, c in top_contributors[:3]
    )

    return (
        f"Predicted failure risk is {risk} ({proba:.1%}). "
        f"The strongest signals pushing this prediction were: "
        f"{drivers}. "
        f"Positive contribution values increase failure risk; "
        f"negative values decrease it."
    )


if __name__ == "__main__":
    from data_pipeline import build_dataset
    from models import train_baseline

    feat, train, val, test = build_dataset()

    rf, _ = train_baseline(train, val)

    gfi = global_feature_importance(
        rf,
        val[FEATURE_COLS],
        val[TARGET_COL]
    )

    print(
        "Top global features:",
        list(
            zip(
                gfi["features"][:5],
                gfi["importance"][:5]
            )
        )
    )

    row = test.iloc[0]

    print(
        explain_instance(
            rf,
            row
        )["narrative"]
    )
    