import os
import numpy as np
import pandas as pd
import shap
import matplotlib as mpl
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# =====================================================
# 0. Global plot style
# =====================================================
mpl.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "legend.title_fontsize": 15,
})

# =====================================================
# 1. Paths, configuration, and feature definitions
# =====================================================
base_dir = r"D:/wildfire prediction/Near real time Wildfire/Data"
combined_csv = os.path.join(base_dir, "all_counties_fire_nonfire_with_best_api_fixed_dates.csv")
tuning_csv = os.path.join(base_dir, "rf_grid_hgs_mfo_tuning_summary_by_county_new.csv")

TARGET_COL = "label"
COUNTY_COL = "County"

FEATURE_COLS = [
    "rainfall", "temperature", "rh", "ndvi",
    "lc_band1", "lc_band2", "lc_band3", "api_k095_m90"
]

FEATURE_LABELS = {
    "rainfall": "Rainfall",
    "temperature": "Max Temperature",
    "rh": "Relative humidity",
    "ndvi": "NDVI",
    "lc_band1": "Grass fractional cover",
    "lc_band2": "Bare fractional cover",
    "lc_band3": "Tree fractional cover",
    "api_k095_m90": "API"
}

display_names = {
    "Oahu": "Honolulu",
    "Hawaii": "Hawaiʻi",
    "Maui": "Maui",
    "Kauai": "Kauaʻi",
}

counties = ["Oahu", "Hawaii", "Maui", "Kauai"]

METHOD = "RF-MFO"
N_REPEATS = 20
TEST_SIZE = 0.3
BASE_RANDOM_STATE = 1
N_TOP_DEP = 4

summary_dir = os.path.join(base_dir, "shap_summary_by_county")
dep_dir = os.path.join(base_dir, "pure_dependence_top4_by_county")
table_dir = os.path.join(base_dir, "shap_uncertainty_tables")

os.makedirs(summary_dir, exist_ok=True)
os.makedirs(dep_dir, exist_ok=True)
os.makedirs(table_dir, exist_ok=True)

# =====================================================
# 2. Load data and tuning summary
# =====================================================
df = pd.read_csv(combined_csv)
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL, COUNTY_COL])
df[TARGET_COL] = df[TARGET_COL].astype(int)

tuning_df = pd.read_csv(tuning_csv)

def get_best_params(county, method):
    row = tuning_df[(tuning_df["county"] == county) & (tuning_df["method"] == method)]
    if row.empty:
        raise ValueError(f"No tuning result found for county={county}, method={method}")
    row = row.iloc[0]
    return {
        "n_estimators": int(row["hp_n_estimators"]),
        "max_depth": int(row["hp_max_depth"]),
        "min_samples_split": int(row["hp_min_samples_split"]),
        "max_leaf_nodes": int(row["hp_max_leaf_nodes"]),
        "max_features": float(row["hp_max_features"]),
    }

def build_rf(params, random_state):
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        max_leaf_nodes=params["max_leaf_nodes"],
        max_features=params["max_features"],
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced",
    )

# =====================================================
# 3. Fit RF-MFO repeatedly and aggregate SHAP values
#    + collect fold-level uncertainty information
# =====================================================
county_data = {}
all_uncertainty_rows = []

for county in counties:
    print(f"Processing {display_names[county]}...")
    df_c = df[df[COUNTY_COL] == county].copy()

    X_all = df_c[FEATURE_COLS].values
    y_all = df_c[TARGET_COL].values
    best_params = get_best_params(county, METHOD)

    X_test_all = []
    shap_all = []
    repeat_importance_rows = []

    for r in range(N_REPEATS):
        seed = BASE_RANDOM_STATE + r

        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all,
            test_size=TEST_SIZE,
            random_state=seed,
            stratify=y_all
        )

        model = build_rf(best_params, random_state=seed)
        model.fit(X_train, y_train)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)[1]

        X_test_all.append(X_test)
        shap_all.append(shap_values)

        repeat_mean_abs = np.mean(np.abs(shap_values), axis=0)

        for feat_raw, feat_label, val in zip(
            FEATURE_COLS,
            [FEATURE_LABELS[f] for f in FEATURE_COLS],
            repeat_mean_abs
        ):
            repeat_importance_rows.append({
                "county_raw": county,
                "county": display_names[county],
                "repeat": r + 1,
                "random_state": seed,
                "feature_raw": feat_raw,
                "feature_label": feat_label,
                "mean_abs_shap": val
            })

    X_test_all = np.vstack(X_test_all)
    shap_all = np.vstack(shap_all)

    X_df = pd.DataFrame(X_test_all, columns=[FEATURE_LABELS[f] for f in FEATURE_COLS])

    mean_abs_shap = np.mean(np.abs(shap_all), axis=0)
    importance_df = pd.DataFrame({
        "feature_raw": FEATURE_COLS,
        "feature_label": [FEATURE_LABELS[f] for f in FEATURE_COLS],
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    repeat_importance_df = pd.DataFrame(repeat_importance_rows)

    uncertainty_df = (
        repeat_importance_df
        .groupby(["county_raw", "county", "feature_raw", "feature_label"], as_index=False)
        .agg(
            mean_abs_shap_mean=("mean_abs_shap", "mean"),
            mean_abs_shap_sd=("mean_abs_shap", "std"),
            mean_abs_shap_min=("mean_abs_shap", "min"),
            mean_abs_shap_max=("mean_abs_shap", "max")
        )
    )

    uncertainty_df["cv_percent"] = (
        uncertainty_df["mean_abs_shap_sd"] / uncertainty_df["mean_abs_shap_mean"] * 100
    )

    uncertainty_df["mean_sd_text"] = uncertainty_df.apply(
        lambda row: f'{row["mean_abs_shap_mean"]:.3f} ± {row["mean_abs_shap_sd"]:.3f}',
        axis=1
    )

    uncertainty_df = uncertainty_df.sort_values(
        "mean_abs_shap_mean", ascending=False
    ).reset_index(drop=True)

    county_data[county] = {
        "X_df": X_df,
        "shap_all": shap_all,
        "importance_df": importance_df,
        "repeat_importance_df": repeat_importance_df,
        "uncertainty_df": uncertainty_df
    }

    all_uncertainty_rows.append(uncertainty_df)

    safe_county = display_names[county].replace(" ", "_").replace("ʻ", "").replace("’", "")
    repeat_out = os.path.join(table_dir, f"shap_repeat_values_{safe_county}.csv")
    uncertainty_out = os.path.join(table_dir, f"shap_uncertainty_{safe_county}.csv")

    repeat_importance_df.to_csv(repeat_out, index=False)
    uncertainty_df.to_csv(uncertainty_out, index=False)

    print(f"Saved repeat-level SHAP table: {repeat_out}")
    print(f"Saved uncertainty summary table: {uncertainty_out}")

all_uncertainty_df = pd.concat(all_uncertainty_rows, ignore_index=True)
all_uncertainty_out = os.path.join(table_dir, "shap_uncertainty_all_counties.csv")
all_uncertainty_df.to_csv(all_uncertainty_out, index=False)
print(f"Saved combined uncertainty table: {all_uncertainty_out}")

# =====================================================
# 4. Default SHAP summary plot for each county
#    with SHAP value appended to feature label
# =====================================================
for county in counties:
    county_name = display_names[county]

    X_df = county_data[county]["X_df"].copy()
    shap_all = county_data[county]["shap_all"]
    uncertainty_df = county_data[county]["uncertainty_df"].copy()

    label_map = {
        row["feature_label"]: f'{row["feature_label"]}: {row["mean_abs_shap_mean"]:.2f}'
        for _, row in uncertainty_df.iterrows()
    }

    X_df_summary = X_df.rename(columns=label_map)

    plt.figure(figsize=(9, 6.5))
    shap.summary_plot(
        shap_all,
        X_df_summary,
        plot_type="dot",
        show=False
    )

    fig = plt.gcf()
    ax = plt.gca()

    ax.set_title(county_name, fontsize=18, fontweight="bold")
    ax.tick_params(axis="both", labelsize=14)

    if len(fig.axes) > 1:
        cbar_ax = fig.axes[-1]
        cbar_ax.tick_params(labelsize=13)
        cbar_ax.set_ylabel("Feature value", fontsize=15)

    plt.tight_layout()

    safe_county = county_name.replace(" ", "_").replace("ʻ", "").replace("’", "")
    out_path = os.path.join(summary_dir, f"shap_summary_{safe_county}.svg")
    plt.savefig(out_path, dpi=800, bbox_inches="tight")
    plt.show()

    print(f"Saved summary plot: {out_path}")

# =====================================================
# 5. Pure dependence scatter helper (NO color bar)
# =====================================================
def pure_dependence_ax(ax, X_df, shap_all, feature_name):
    j = list(X_df.columns).index(feature_name)

    x = X_df[feature_name].values
    y = shap_all[:, j]

    ax.scatter(
        x, y,
        color="#1f77b4",
        s=14,
        alpha=0.7,
        linewidths=0
    )

    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel(feature_name, fontsize=15)
    ax.set_ylabel(f"SHAP value", fontsize=15)
    ax.tick_params(axis="both", labelsize=13)

# =====================================================
# 6. 2x2 pure dependence plot figure for each county
# =====================================================
for county in counties:
    county_name = display_names[county]
    X_df = county_data[county]["X_df"]
    shap_all = county_data[county]["shap_all"]
    uncertainty_df = county_data[county]["uncertainty_df"]

    top4 = uncertainty_df["feature_label"].head(N_TOP_DEP).tolist()

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    axes = axes.flatten()

    for ax, feat in zip(axes, top4):
        pure_dependence_ax(ax, X_df, shap_all, feat)
        ax.set_title(feat, fontsize=16, fontweight="bold")

    fig.suptitle(
        f"SHAP dependence plots for top 4 predictors – {county_name}",
        fontsize=20,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    safe_county = county_name.replace(" ", "_").replace("ʻ", "").replace("’", "")
    dep_path = os.path.join(dep_dir, f"pure_dependence_top4_{safe_county}.svg")
    plt.savefig(dep_path, dpi=800, bbox_inches="tight")
    plt.show()

    print(f"Saved dependence figure: {dep_path}")

print("All SHAP summary plots, dependence plots, and uncertainty tables completed.")





FEATURE_UNITS = {
    "Rainfall": "Rainfall (mm)",
    "Max Temperature": "Max Temperature (°C)",
    "Relative humidity": "Relative humidity (%)",
    "Grass fractional cover": "Grass fractional cover (%)",
    "Bare fractional cover": "Bare fractional cover (%)",
    "Tree fractional cover": "Tree fractional cover (%)",
    "NDVI": "NDVI",
    "API": "API (mm)"
}

def pure_dependence_ax(ax, X_df, shap_all, feature_name):
    j = list(X_df.columns).index(feature_name)

    x = X_df[feature_name].values
    y = shap_all[:, j]

    ax.scatter(
        x, y,
        color="#1f77b4",
        s=14,
        alpha=0.7,
        linewidths=0
    )

    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel(FEATURE_UNITS.get(feature_name, feature_name), fontsize=15)
    ax.set_ylabel("SHAP value", fontsize=15)
    ax.tick_params(axis="both", labelsize=13)

PRIORITY_FEATURES = ["API", "Rainfall", "Max Temperature"]

for county in counties:
    county_name = display_names[county]
    X_df = county_data[county]["X_df"]
    shap_all = county_data[county]["shap_all"]
    uncertainty_df = county_data[county]["uncertainty_df"]

    top4_original = uncertainty_df["feature_label"].head(N_TOP_DEP).tolist()

    ordered_features = [f for f in PRIORITY_FEATURES if f in top4_original]
    remaining_features = [f for f in top4_original if f not in ordered_features]
    top4 = ordered_features + remaining_features

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    axes = axes.flatten()

    for ax, feat in zip(axes, top4):
        pure_dependence_ax(ax, X_df, shap_all, feat)
        # ax.set_title(FEATURE_UNITS.get(feat, feat), fontsize=16, fontweight="bold")

    for ax in axes[len(top4):]:
        ax.axis("off")

    fig.suptitle(
        f"SHAP dependence plots for top 4 predictors – {county_name}",
        fontsize=20,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    safe_county = county_name.replace(" ", "_").replace("ʻ", "").replace("’", "")
    dep_path = os.path.join(dep_dir, f"updated_pure_dependence_top4_{safe_county}.svg")
    plt.savefig(dep_path, dpi=800, bbox_inches="tight")
    plt.show()

    print(f"Saved dependence figure: {dep_path}")

# =====================================================
# 6. 2x2 pure dependence plot figure for each county
#    with fixed priority order:
#    API -> Rainfall -> Max Temperature -> remaining top-4 feature
# =====================================================
PRIORITY_FEATURES = ["API", "Rainfall", "Max Temperature"]

for county in counties:
    county_name = display_names[county]
    X_df = county_data[county]["X_df"]
    shap_all = county_data[county]["shap_all"]
    uncertainty_df = county_data[county]["uncertainty_df"]

    top4_original = uncertainty_df["feature_label"].head(N_TOP_DEP).tolist()

    ordered_features = [f for f in PRIORITY_FEATURES if f in top4_original]
    remaining_features = [f for f in top4_original if f not in ordered_features]

    top4 = ordered_features + remaining_features

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    axes = axes.flatten()

    for ax, feat in zip(axes, top4):
        pure_dependence_ax(ax, X_df, shap_all, feat)
        # ax.set_title(feat, fontsize=16, fontweight="bold")

    # Hide any unused axes just in case
    for ax in axes[len(top4):]:
        ax.axis("off")

    fig.suptitle(
        f"SHAP dependence plots for top 4 predictors – {county_name}",
        fontsize=20,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    safe_county = county_name.replace(" ", "_").replace("ʻ", "").replace("’", "")
    dep_path = os.path.join(dep_dir, f"updated_pure_dependence_top4_{safe_county}.svg")
    plt.savefig(dep_path, dpi=800, bbox_inches="tight")
    plt.show()

    print(f"Saved dependence figure: {dep_path}")




