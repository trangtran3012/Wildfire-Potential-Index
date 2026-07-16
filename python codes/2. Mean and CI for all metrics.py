import os
import numpy as np
import pandas as pd
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    f1_score,
)

# ==========================
# 1. Paths and configuration
# ==========================
base_dir = r"D:/wildfire prediction/Near real time Wildfire/Data"
combined_csv = os.path.join(base_dir, "all_counties_fire_nonfire_with_best_api_fixed_dates.csv")
tuning_csv = os.path.join(base_dir, "rf_grid_hgs_mfo_tuning_summary_by_county.csv")

DATE_COL = "Date"
TARGET_COL = "label"
COUNTY_COL = "County"

FEATURE_COLS = [
    "rainfall", "temperature", "rh", "ndvi",
    "lc_band1", "lc_band2", "lc_band3", "api_k095_m90"
]

counties = ["Oahu", "Hawaii", "Maui", "Kauai"]

# Add default RF here
methods_to_eval = ["RF", "RF-Grid", "RF-HGS", "RF-MFO"]

N_REPEATS = 20
TEST_SIZE = 0.3
BASE_RANDOM_STATE = 1  # base seed


# ==========================
# 2. Load data and tuning summary
# ==========================
df = pd.read_csv(combined_csv)
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL, COUNTY_COL])
df[TARGET_COL] = df[TARGET_COL].astype(int)

tuning_df = pd.read_csv(tuning_csv)


def get_best_params(county, method):

    if method == "RF":
        return None

    row = tuning_df[(tuning_df["county"] == county) & (tuning_df["method"] == method)]
    if row.empty:
        raise ValueError(f"No tuning result found for county={county}, method={method}")

    row = row.iloc[0]
    params = {
        "n_estimators": int(row["hp_n_estimators"]),
        "max_depth": int(row["hp_max_depth"]),
        "min_samples_split": int(row["hp_min_samples_split"]),
        "max_leaf_nodes": int(row["hp_max_leaf_nodes"]),
        "max_features": float(row["hp_max_features"]),
    }
    return params


def build_rf_from_params(method, params, random_state):
    if method == "RF":
        rf = RandomForestClassifier(n_jobs=-1,
            random_state=random_state,
            class_weight="balanced",)
    else:
        rf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            max_leaf_nodes=params["max_leaf_nodes"],
            max_features=params["max_features"],
            n_jobs=-1,
            random_state=random_state,
            class_weight="balanced",
        )
    return rf


def compute_metrics(y_true, y_prob, threshold=0.5):
    auc = roc_auc_score(y_true, y_prob)

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    f1 = f1_score(y_true, y_pred) if (tp + fp + fn) > 0 else np.nan

    return {
        "auc": auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


# ==========================
# 3. Repeated evaluation with train + test metrics
# ==========================
results = []

for county in counties:
    print(f"\nEvaluating county: {county}")
    df_c = df[df[COUNTY_COL] == county].copy()

    X_all = df_c[FEATURE_COLS].values
    y_all = df_c[TARGET_COL].values

    for method in methods_to_eval:
        best_params = get_best_params(county, method)

        if method == "RF":
            print(f"  Method: {method}, using default RandomForestClassifier parameters")
        else:
            print(f"  Method: {method}, best_params: {best_params}")

        for r in range(N_REPEATS):
            seed = BASE_RANDOM_STATE + r

            X_train, X_test, y_train, y_test = train_test_split(
                X_all,
                y_all,
                test_size=TEST_SIZE,
                random_state=seed,
                stratify=y_all,
            )

            rf = build_rf_from_params(method, best_params, random_state=seed)

            # ---- measure training time ----
            t0 = time.time()
            rf.fit(X_train, y_train)
            train_time = time.time() - t0  # seconds

            # ---- Training set metrics ----
            t1 = time.time()
            y_prob_train = rf.predict_proba(X_train)[:, 1]
            train_pred_time = time.time() - t1  # seconds

            train_metrics = compute_metrics(y_train, y_prob_train, threshold=0.5)

            # ---- Test set metrics + test prediction time ----
            t2 = time.time()
            y_prob_test = rf.predict_proba(X_test)[:, 1]
            test_pred_time = time.time() - t2  # seconds

            test_metrics = compute_metrics(y_test, y_prob_test, threshold=0.5)

            row = {
                "county": county,
                "method": method,
                "repeat": r,
                "random_state": seed,
                "threshold": 0.5,

                # timing
                "train_time_sec": train_time,
                "train_pred_time_sec": train_pred_time,
                "test_pred_time_sec": test_pred_time,

                # Training metrics
                "train_auc": train_metrics["auc"],
                "train_sensitivity": train_metrics["sensitivity"],
                "train_specificity": train_metrics["specificity"],
                "train_ppv": train_metrics["ppv"],
                "train_npv": train_metrics["npv"],
                "train_f1": train_metrics["f1"],
                "train_tp": train_metrics["tp"],
                "train_fp": train_metrics["fp"],
                "train_fn": train_metrics["fn"],
                "train_tn": train_metrics["tn"],

                # Test metrics
                "test_auc": test_metrics["auc"],
                "test_sensitivity": test_metrics["sensitivity"],
                "test_specificity": test_metrics["specificity"],
                "test_ppv": test_metrics["ppv"],
                "test_npv": test_metrics["npv"],
                "test_f1": test_metrics["f1"],
                "test_tp": test_metrics["tp"],
                "test_fp": test_metrics["fp"],
                "test_fn": test_metrics["fn"],
                "test_tn": test_metrics["tn"],
            }
            results.append(row)
results_df = pd.DataFrame(results)

out_csv = os.path.join(base_dir, "rf_grid_hgs_mfo_repeated_eval_train_test_by_county.csv")
results_df.to_csv(out_csv, index=False)

print("\nSaved train+test repeated evaluation results to:")
print(out_csv)



print(results_df.columns.tolist())

# total time per repeat: training + train prediction + test prediction
results_df["repeat_total_time_sec"] = (
    results_df["train_time_sec"]
    + results_df["train_pred_time_sec"]
    + results_df["test_pred_time_sec"]
)
grouped = results_df.groupby(["county", "method"])["repeat_total_time_sec"]

summary_time = pd.DataFrame({
    "total_time_sec": grouped.sum(),           # sum across repeats
    "avg_time_per_repeat_sec": grouped.mean()  # mean across repeats
}).reset_index()

print(summary_time)



###########Bootstrap 95% CI for metrics per county & method

import os
import numpy as np
import pandas as pd

# ==========================
# 1. Paths
# ==========================
base_dir = r"D:/wildfire prediction/Near real time Wildfire/Data/Significant test"
repeated_csv = os.path.join(base_dir, "rf_grid_hgs_mfo_repeated_eval_train_test_by_county.csv")

# ==========================
# 2. Load repeated-eval results
# ==========================
df = pd.read_csv(repeated_csv)


train_metrics = ["train_auc", "train_sensitivity", "train_specificity",
                 "train_ppv", "train_npv", "train_f1"]
test_metrics = ["test_auc", "test_sensitivity", "test_specificity",
                "test_ppv", "test_npv", "test_f1"]

# ==========================
# 3. Bootstrap helper
# ==========================
def bootstrap_ci_mean(x, n_boot=2000, alpha=0.05, random_state=123):

    rng = np.random.default_rng(random_state)
    x = np.array(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan

    boot_means = []
    for _ in range(n_boot):
        sample = rng.choice(x, size=n, replace=True)
        boot_means.append(sample.mean())
    boot_means = np.array(boot_means)

    lower = np.percentile(boot_means, 100 * (alpha / 2))
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    mean = x.mean()
    return mean, lower, upper

# ==========================
# 4. Compute CIs for each county & method
# ==========================
rows = []
group_cols = ["county", "method"]

for (county, method), g in df.groupby(group_cols):
    row = {
        "county": county,
        "method": method,
        "n_repeats": g["repeat"].nunique(),
    }

    # Training metrics
    for m in train_metrics:
        mean, lo, hi = bootstrap_ci_mean(g[m].values, n_boot=1000, alpha=0.05, random_state=123)
        base = m.replace("train_", "")  # e.g. "auc"
        row[f"train_{base}_mean"] = mean
        row[f"train_{base}_ci_lower"] = lo
        row[f"train_{base}_ci_upper"] = hi

    # Testing metrics
    for m in test_metrics:
        mean, lo, hi = bootstrap_ci_mean(g[m].values, n_boot=1000, alpha=0.05, random_state=123)
        base = m.replace("test_", "")  # e.g. "auc"
        row[f"test_{base}_mean"] = mean
        row[f"test_{base}_ci_lower"] = lo
        row[f"test_{base}_ci_upper"] = hi

    rows.append(row)

summary_boot_df = pd.DataFrame(rows)

# ==========================
# 5. Save summary
# ==========================
out_csv = os.path.join(base_dir, "rf_grid_hgs_mfo_train_test_bootstrap95CI_by_county.csv")
summary_boot_df.to_csv(out_csv, index=False)

print("\nSaved train+test bootstrap 95% CI summary to:")
print(out_csv)

