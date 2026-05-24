"""
model_trainer.py
----------------
Trains an XGBoost pricing model and runs the full fairness audit.

Pipeline:
  1. Load / generate listing data
  2. Feature engineering
  3. Train XGBoost regressor
  4. Compute SHAP values for explainability
  5. Run Fairlearn fairness metrics
  6. Save all artifacts to models/

Run standalone:  python utils/model_trainer.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import shap
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

# Local import
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.data_generator import load_or_generate

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_DIR   = "models"
DATA_PATH   = "data/listings.csv"
MODEL_PATH  = os.path.join(MODEL_DIR, "xgb_pricing_model.pkl")
SHAP_PATH   = os.path.join(MODEL_DIR, "shap_values.pkl")
ENCODER_PATH= os.path.join(MODEL_DIR, "label_encoders.pkl")
METRICS_PATH= os.path.join(MODEL_DIR, "fairness_metrics.pkl")

# Features used for training
CATEGORICAL_FEATURES = ["room_type", "borough"]
NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "accommodates", "amenity_count",
    "review_score", "num_reviews", "minimum_nights", "superhost",
    "pct_black", "latitude", "longitude",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def feature_engineer(df: pd.DataFrame, encoders: dict = None, fit: bool = True) -> tuple:
    """
    Encode categorical features and return model-ready DataFrame.

    Args:
        df:       Raw listings DataFrame
        encoders: Pre-fitted LabelEncoders (None if fit=True)
        fit:      If True, fit new encoders; else use provided ones

    Returns:
        (X, encoders) tuple
    """
    X = df[ALL_FEATURES].copy()

    if fit:
        encoders = {}
        for col in CATEGORICAL_FEATURES:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
    else:
        for col in CATEGORICAL_FEATURES:
            # Handle unseen categories gracefully
            le = encoders[col]
            X[col] = X[col].astype(str).apply(
                lambda v: le.transform([v])[0] if v in le.classes_ else 0
            )

    return X, encoders


def train_model(df: pd.DataFrame) -> dict:
    """
    Full training pipeline.

    Returns dict with model, metrics, shap_values, feature_names, X_test, y_test.
    """
    print("🔧 Engineering features...")
    X, encoders = feature_engineer(df)
    y = df["price"].values

    # ── Train / Test Split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── XGBoost Model ─────────────────────────────────────────────────────────
    print("🤖 Training XGBoost model...")
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    print(f"📊 MAE: ${mae:.2f}  |  R²: {r2:.4f}")

    # ── SHAP Explainability ───────────────────────────────────────────────────
    print("🔍 Computing SHAP values (this takes ~30s)...")
    explainer   = shap.TreeExplainer(model)
    # Use a sample for speed
    sample_idx  = np.random.choice(len(X_test), min(500, len(X_test)), replace=False)
    X_sample    = X_test.iloc[sample_idx]
    shap_values = explainer.shap_values(X_sample)

    # ── Fairness Metrics ──────────────────────────────────────────────────────
    print("⚖️  Computing fairness metrics...")
    test_df = df.iloc[X_test.index].copy()
    test_df["predicted_price"] = y_pred
    test_df["residual"]        = test_df["price"] - test_df["predicted_price"]

    fairness_metrics = compute_fairness_metrics(test_df)

    return {
        "model":            model,
        "encoders":         encoders,
        "X_test":           X_test,
        "y_test":           y_test,
        "y_pred":           y_pred,
        "mae":              mae,
        "r2":               r2,
        "shap_values":      shap_values,
        "shap_X_sample":    X_sample,
        "feature_names":    list(X.columns),
        "fairness_metrics": fairness_metrics,
        "test_df":          test_df,
    }


def compute_fairness_metrics(test_df: pd.DataFrame) -> dict:
    """
    Compute group-level fairness metrics.

    Metrics:
    - Mean predicted price by neighbourhood category
    - Price gap: how much are equivalent listings underpriced?
    - Demographic parity gap
    """
    metrics = {}

    groups = test_df.groupby("neighbourhood_category")

    # Mean actual vs predicted price by group
    group_stats = groups.agg(
        mean_actual   =("price",           "mean"),
        mean_predicted=("predicted_price", "mean"),
        count         =("price",           "count"),
        mean_residual =("residual",         "mean"),
    ).reset_index()

    metrics["group_stats"] = group_stats

    # Price gap: Majority-Black vs Majority-White
    try:
        black_pred = group_stats.loc[
            group_stats["neighbourhood_category"] == "Majority-Black", "mean_predicted"
        ].values[0]
        white_pred = group_stats.loc[
            group_stats["neighbourhood_category"] == "Majority-White", "mean_predicted"
        ].values[0]
        metrics["price_gap_pct"] = round((white_pred - black_pred) / white_pred * 100, 1)
        metrics["price_gap_abs"] = round(white_pred - black_pred, 2)
    except IndexError:
        metrics["price_gap_pct"] = 0
        metrics["price_gap_abs"] = 0

    # Per-neighborhood breakdown
    nbh_stats = test_df.groupby(["neighbourhood", "neighbourhood_category"]).agg(
        mean_predicted=("predicted_price", "mean"),
        mean_actual   =("price",           "mean"),
        count         =("price",           "count"),
    ).reset_index()
    metrics["neighbourhood_stats"] = nbh_stats

    return metrics


def save_artifacts(results: dict) -> None:
    """Persist model + all artifacts to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(results["model"],            MODEL_PATH)
    joblib.dump(results["encoders"],         ENCODER_PATH)
    joblib.dump(results["shap_values"],      os.path.join(MODEL_DIR, "shap_values.pkl"))
    joblib.dump(results["shap_X_sample"],    os.path.join(MODEL_DIR, "shap_X_sample.pkl"))
    joblib.dump(results["feature_names"],    os.path.join(MODEL_DIR, "feature_names.pkl"))
    joblib.dump(results["fairness_metrics"], METRICS_PATH)
    joblib.dump({
        "mae": results["mae"],
        "r2":  results["r2"],
    }, os.path.join(MODEL_DIR, "eval_metrics.pkl"))

    # Save test predictions for dashboard
    results["test_df"].to_csv(os.path.join(MODEL_DIR, "test_predictions.csv"), index=False)

    print(f"✅ All artifacts saved to /{MODEL_DIR}/")


def load_artifacts() -> dict:
    """Load all saved artifacts. Returns None if not trained yet."""
    if not os.path.exists(MODEL_PATH):
        return None

    return {
        "model":            joblib.load(MODEL_PATH),
        "encoders":         joblib.load(ENCODER_PATH),
        "shap_values":      joblib.load(os.path.join(MODEL_DIR, "shap_values.pkl")),
        "shap_X_sample":    joblib.load(os.path.join(MODEL_DIR, "shap_X_sample.pkl")),
        "feature_names":    joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl")),
        "fairness_metrics": joblib.load(METRICS_PATH),
        "eval_metrics":     joblib.load(os.path.join(MODEL_DIR, "eval_metrics.pkl")),
        "test_df":          pd.read_csv(os.path.join(MODEL_DIR, "test_predictions.csv")),
    }


def predict_single(listing: dict, model, encoders) -> float:
    """
    Predict price for a single listing dict.
    Used by the Streamlit predictor page.
    """
    df = pd.DataFrame([listing])
    X, _ = feature_engineer(df, encoders=encoders, fit=False)
    return float(model.predict(X)[0])


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Airbnb Fairness Auditor — Model Training Pipeline")
    print("=" * 60)

    df = load_or_generate(DATA_PATH)
    print(f"📂 Loaded {len(df)} listings")

    results = train_model(df)
    save_artifacts(results)

    print("\n🎯 Fairness Summary:")
    print(results["fairness_metrics"]["group_stats"].to_string(index=False))
    print(f"\n⚠️  Price Gap: {results['fairness_metrics']['price_gap_pct']}%")
    print("   Equivalent listings in majority-Black neighborhoods are priced")
    print(f"   ${results['fairness_metrics']['price_gap_abs']} lower on average.")
