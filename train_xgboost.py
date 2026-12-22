import time
import numpy as np
import xgboost as xgb

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def build_xgboost_model(seed: int = 42) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        reg_lambda=1.5,
        gamma=0.20,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )


def compute_treeshap_ranking(model: xgb.XGBClassifier, X_sample: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    if not HAS_SHAP:
        return {}
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    else:
        mean_abs = np.abs(shap_vals).mean(axis=(0, -1)) if shap_vals.ndim == 3 else np.abs(shap_vals).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    return {feature_names[i]: round(float(mean_abs[i]), 4) for i in order}


def benchmark_single_window_latency(model: xgb.XGBClassifier, sample_15d: np.ndarray, n_iters: int = 10000) -> float:
    """Returns mean inference latency in milliseconds for a single (1, 15) feature vector."""
    x_in = sample_15d.reshape(1, -1)
    for _ in range(50):
        model.predict_proba(x_in)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model.predict_proba(x_in)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / n_iters
