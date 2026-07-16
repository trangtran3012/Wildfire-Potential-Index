import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import log_loss

from mealpy import FloatVar, HGS, MFO

# =====================================
# 1. User settings
# =====================================
base_dir = r"D:/wildfire prediction/Near real time Wildfire/Data"
combined_csv = os.path.join(base_dir, "all_counties_fire_nonfire_with_best_api_fixed_dates.csv")

DATE_COL = "Date"
TARGET_COL = "label"
COUNTY_COL = "County"

FEATURE_COLS = [
    "rainfall", "temperature", "rh", "ndvi",
    "lc_band1", "lc_band2", "lc_band3", "api_k095_m90"
]

counties = ["Oahu", "Hawaii", "Maui", "Kauai"]

HP_KEYS = [
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "max_leaf_nodes",
    "max_features",
]

HYPERPARAMS = {
    "n_estimators": (30, 500),
    "max_depth": (5, 50),
    "min_samples_split": (2, 50),
    "max_leaf_nodes": (10, 250),
    "max_features": (0.1, 1.0),
}

RANDOM_STATE = 42
TEST_SIZE = 0.3

HGS_EPOCH = 100
HGS_POP = 20

MFO_EPOCH = 100
MFO_POP = 20

# =====================================
# 2. Load data
# =====================================
df = pd.read_csv(combined_csv)
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL, COUNTY_COL])
df[TARGET_COL] = df[TARGET_COL].astype(int)

if DATE_COL in df.columns:
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")


# =====================================
# 3. Utility functions
# =====================================
def build_rf_from_vector(solution):
    n_estimators = int(round(solution[0]))
    max_depth = int(round(solution[1]))
    min_samples_split = int(round(solution[2]))
    max_leaf_nodes = int(round(solution[3]))
    max_features = float(solution[4])

    n_estimators = int(np.clip(n_estimators, *HYPERPARAMS["n_estimators"]))
    max_depth = int(np.clip(max_depth, *HYPERPARAMS["max_depth"]))
    min_samples_split = int(np.clip(min_samples_split, *HYPERPARAMS["min_samples_split"]))
    max_leaf_nodes = int(np.clip(max_leaf_nodes, *HYPERPARAMS["max_leaf_nodes"]))
    max_features = float(np.clip(max_features, *HYPERPARAMS["max_features"]))

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_leaf_nodes=max_leaf_nodes,
        max_features=max_features,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    return rf


def vector_to_params(solution):
    return {
        "n_estimators": int(np.clip(round(solution[0]), *HYPERPARAMS["n_estimators"])),
        "max_depth": int(np.clip(round(solution[1]), *HYPERPARAMS["max_depth"])),
        "min_samples_split": int(np.clip(round(solution[2]), *HYPERPARAMS["min_samples_split"])),
        "max_leaf_nodes": int(np.clip(round(solution[3]), *HYPERPARAMS["max_leaf_nodes"])),
        "max_features": float(np.clip(solution[4], *HYPERPARAMS["max_features"])),
    }


def make_rf_logloss_objective(X_train, y_train, X_valid, y_valid, counter_dict):
    def obj_func(solution):
        rf = build_rf_from_vector(solution)
        counter_dict["fits"] += 1
        rf.fit(X_train, y_train)
        y_prob = rf.predict_proba(X_valid)[:, 1]
        return log_loss(y_valid, y_prob)
    return obj_func


def extract_history_values(optimizer):
    history = optimizer.history
    possible_attrs = [
        "list_global_best_fit",
        "list_current_best_fit",
        "list_global_best",
        "list_current_best",
    ]

    for attr in possible_attrs:
        if hasattr(history, attr):
            vals = getattr(history, attr)
            cleaned = []
            for v in vals:
                try:
                    cleaned.append(float(v))
                except:
                    try:
                        cleaned.append(float(v.target.fitness))
                    except:
                        try:
                            cleaned.append(float(v[-1]))
                        except:
                            pass
            if len(cleaned) > 0:
                return cleaned

    print("Available history attributes:", history.__dict__.keys())
    raise ValueError("Could not extract optimization history from optimizer.history")


def plot_optimization_history(county_name, hgs_curve, mfo_curve, save_dir):
    plt.figure(figsize=(7, 5))

    if hgs_curve is not None:
        plt.plot(
            range(1, len(hgs_curve) + 1),
            hgs_curve,
            marker="o",
            linewidth=2,
            label="HGS-RF"
        )

    if mfo_curve is not None:
        plt.plot(
            range(1, len(mfo_curve) + 1),
            mfo_curve,
            marker="s",
            linewidth=2,
            label="MFO-RF"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Best log_loss so far")
    plt.title(f"Optimization history curves - {county_name}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    fig_path = os.path.join(save_dir, f"{county_name}_HGS_MFO_logloss_history.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {fig_path}")
    plt.show()


# =====================================
# 4. Tuning function
# =====================================
def tune_models_for_county(county_name):
    print(f"\n{'='*70}")
    print(f"County: {county_name}")
    print(f"{'='*70}")

    df_c = df[df[COUNTY_COL] == county_name].copy()
    X = df_c[FEATURE_COLS].values
    y = df_c[TARGET_COL].values

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    county_results = []

    # -------------------------
    # A. RF-Grid
    # -------------------------
    print("\nRunning RF-Grid...")

    param_grid = {
        "n_estimators": [50, 100, 200, 400],
        "max_depth": [5, 10, 20, 40],
        "min_samples_split": [2, 5, 10, 20],
        "max_leaf_nodes": [50, 100, 150, 250],
        "max_features": [0.2, 0.4, 0.6, 0.8, 1.0],
    }

    rf_base = RandomForestClassifier(
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )

    start_grid = time.time()
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=3,
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X_train, y_train)
    time_grid = time.time() - start_grid

    best_params_grid = grid_search.best_params_
    best_logloss_grid_cv = -grid_search.best_score_

    best_rf_grid = RandomForestClassifier(
        **best_params_grid,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    best_rf_grid.fit(X_train, y_train)
    y_prob_grid = best_rf_grid.predict_proba(X_valid)[:, 1]
    best_logloss_grid_valid = log_loss(y_valid, y_prob_grid)

    n_combinations = (
        len(param_grid["n_estimators"]) *
        len(param_grid["max_depth"]) *
        len(param_grid["min_samples_split"]) *
        len(param_grid["max_leaf_nodes"]) *
        len(param_grid["max_features"])
    )
    n_fits_grid = n_combinations * 3

    county_results.append({
        "county": county_name,
        "method": "RF-Grid",
        "best_params": best_params_grid,
        "logloss_cv": best_logloss_grid_cv,
        "logloss_valid": best_logloss_grid_valid,
        "time_seconds": time_grid,
        "n_model_fits": n_fits_grid,
        "history_curve": None,
    })

    print("Best params (Grid):", best_params_grid)
    print("Best CV log_loss:", best_logloss_grid_cv)
    print("Validation log_loss:", best_logloss_grid_valid)
    print("Time (s):", time_grid)
    print("RF fits:", n_fits_grid)

    # -------------------------
    # B. RF-HGS
    # -------------------------
    print("\nRunning RF-HGS...")

    hgs_counter = {"fits": 0}
    hgs_obj = make_rf_logloss_objective(X_train, y_train, X_valid, y_valid, hgs_counter)

    problem_hgs = {
        "bounds": FloatVar(
            lb=[30, 5, 2, 10, 0.1],
            ub=[500, 50, 50, 250, 1.0],
            name=HP_KEYS
        ),
        "minmax": "min",
        "obj_func": hgs_obj,
    }

    start_hgs = time.time()
    optimizer_hgs = HGS.OriginalHGS(epoch=HGS_EPOCH, pop_size=HGS_POP)
    g_best_hgs = optimizer_hgs.solve(problem_hgs, seed=RANDOM_STATE)
    time_hgs = time.time() - start_hgs

    best_solution_hgs = g_best_hgs.solution
    best_fit_hgs = g_best_hgs.target.fitness
    hgs_curve = extract_history_values(optimizer_hgs)

    best_rf_hgs = build_rf_from_vector(best_solution_hgs)
    best_rf_hgs.fit(X_train, y_train)
    y_prob_hgs = best_rf_hgs.predict_proba(X_valid)[:, 1]
    best_logloss_hgs_valid = log_loss(y_valid, y_prob_hgs)

    best_params_hgs = vector_to_params(best_solution_hgs)

    county_results.append({
        "county": county_name,
        "method": "RF-HGS",
        "best_params": best_params_hgs,
        "logloss_cv": best_fit_hgs,
        "logloss_valid": best_logloss_hgs_valid,
        "time_seconds": time_hgs,
        "n_model_fits": hgs_counter["fits"],
        "history_curve": hgs_curve,
    })

    print("Best params (HGS):", best_params_hgs)
    print("Best optimizer log_loss:", best_fit_hgs)
    print("Validation log_loss:", best_logloss_hgs_valid)
    print("Time (s):", time_hgs)
    print("RF fits:", hgs_counter["fits"])

    # -------------------------
    # C. RF-MFO
    # -------------------------
    print("\nRunning RF-MFO...")

    mfo_counter = {"fits": 0}
    mfo_obj = make_rf_logloss_objective(X_train, y_train, X_valid, y_valid, mfo_counter)

    problem_mfo = {
        "bounds": FloatVar(
            lb=[30, 5, 2, 10, 0.1],
            ub=[500, 50, 50, 250, 1.0],
            name=HP_KEYS
        ),
        "minmax": "min",
        "obj_func": mfo_obj,
    }

    start_mfo = time.time()
    optimizer_mfo = MFO.OriginalMFO(epoch=MFO_EPOCH, pop_size=MFO_POP)
    g_best_mfo = optimizer_mfo.solve(problem_mfo, seed=RANDOM_STATE)
    time_mfo = time.time() - start_mfo

    best_solution_mfo = g_best_mfo.solution
    best_fit_mfo = g_best_mfo.target.fitness
    mfo_curve = extract_history_values(optimizer_mfo)

    best_rf_mfo = build_rf_from_vector(best_solution_mfo)
    best_rf_mfo.fit(X_train, y_train)
    y_prob_mfo = best_rf_mfo.predict_proba(X_valid)[:, 1]
    best_logloss_mfo_valid = log_loss(y_valid, y_prob_mfo)

    best_params_mfo = vector_to_params(best_solution_mfo)

    county_results.append({
        "county": county_name,
        "method": "RF-MFO",
        "best_params": best_params_mfo,
        "logloss_cv": best_fit_mfo,
        "logloss_valid": best_logloss_mfo_valid,
        "time_seconds": time_mfo,
        "n_model_fits": mfo_counter["fits"],
        "history_curve": mfo_curve,
    })

    print("Best params (MFO):", best_params_mfo)
    print("Best optimizer log_loss:", best_fit_mfo)
    print("Validation log_loss:", best_logloss_mfo_valid)
    print("Time (s):", time_mfo)
    print("RF fits:", mfo_counter["fits"])

    return county_results


# =====================================
# 5. Run tuning for all counties
# =====================================
all_results = []

for county in counties:
    county_res = tune_models_for_county(county)
    all_results.extend(county_res)


# =====================================
# 6. Plot AFTER tuning
# =====================================
figure_dir = os.path.join(base_dir, "optimization_history_figures")
os.makedirs(figure_dir, exist_ok=True)

for county in counties:
    county_rows = [r for r in all_results if r["county"] == county]

    hgs_curve = None
    mfo_curve = None

    for r in county_rows:
        if r["method"] == "RF-HGS":
            hgs_curve = r["history_curve"]
        elif r["method"] == "RF-MFO":
            mfo_curve = r["history_curve"]

    plot_optimization_history(
        county_name=county,
        hgs_curve=hgs_curve,
        mfo_curve=mfo_curve,
        save_dir=figure_dir
    )


# =====================================
# 7. Save summary table
# =====================================
rows = []
for r in all_results:
    row = {
        "county": r["county"],
        "method": r["method"],
        "logloss_cv": r["logloss_cv"],
        "logloss_valid": r["logloss_valid"],
        "time_seconds": r["time_seconds"],
        "n_model_fits": r["n_model_fits"],
    }
    for k, v in r["best_params"].items():
        row[f"hp_{k}"] = v
    rows.append(row)

results_df = pd.DataFrame(rows)

summary_csv = os.path.join(base_dir, "rf_grid_hgs_mfo_tuning_summary_by_county.csv")
results_df.to_csv(summary_csv, index=False)

print("\nSaved summary CSV to:")
print(summary_csv)

print("\nSummary table:")
print(results_df)