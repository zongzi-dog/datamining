

import argparse
import json
import os
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# 1. Global configuration


# Keep all randomized steps reproducible: train/test split, model sampling, etc.
RANDOM_STATE = 42
DATA_PATH = Path("data.csv")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = Path("figures")
QUICK_SAMPLE_SIZE = 20000

# Month names in the raw file are English strings. Mapping them to numbers makes
# seasonal features and monthly plots easier to build and sort.
MONTH_MAP = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}


# 2. Basic utilities


def parse_args() -> argparse.Namespace:
    """Parse command-line options.

    Use --quick when you only want to verify that the whole workflow runs.
    The full run tries a larger parameter grid and takes longer.
    """
    parser = argparse.ArgumentParser(description="Hotel booking cancellation project pipeline")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller model search for fast verification.",
    )
    return parser.parse_args()


def ensure_dirs() -> None:
    """Create output folders for tables and figures."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the hotel booking dataset from CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
    return pd.read_csv(path)


# 3. Data cleaning and feature engineering


def clean_and_engineer(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean obvious data quality issues and construct interpretable features."""
    df = raw.copy()
    info: dict[str, object] = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_before": df.isna().sum().sort_values(ascending=False).head(10).to_dict(),
    }

    # Missing-value strategy:
    # - children/country are small or simple missing cases, so they are filled.
    # - agent/company missingness has business meaning, so it is converted into
    #   indicator features rather than deleting many rows.
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)

    # Booking-meaningful features. These are easy to explain in the report and
    # connect directly to customer intent, stay length, and room assignment.
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_children"] = (df["children"] > 0).astype(int)
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["room_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_MAP).astype(int)
    df["arrival_quarter"] = ((df["arrival_month_num"] - 1) // 3 + 1).astype(int)
    df["arrival_season"] = pd.cut(
        df["arrival_month_num"],
        bins=[0, 2, 5, 8, 11, 12],
        labels=["Winter", "Spring", "Summer", "Autumn", "Winter2"],
        include_lowest=True,
        ordered=False,
    ).astype(str).replace({"Winter2": "Winter"})

    df["lead_time_group"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"],
    ).astype(str)
    df["adr_per_person"] = df["adr"] / df["total_guests"].replace(0, np.nan)
    df["adr_per_person"] = df["adr_per_person"].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Remove records that are not meaningful for hotel stays or pricing.
    invalid_guest_mask = df["total_guests"] <= 0
    negative_adr_mask = df["adr"] < 0
    info["removed_zero_guest_rows"] = int(invalid_guest_mask.sum())
    info["removed_negative_adr_rows"] = int(negative_adr_mask.sum())
    df = df.loc[~invalid_guest_mask & ~negative_adr_mask].copy()

    # Cap extreme price values at the 99th percentile. This keeps rare outliers
    # from dominating model training while preserving most observations.
    adr_cap = float(df["adr"].quantile(0.99))
    adr_per_person_cap = float(df["adr_per_person"].quantile(0.99))
    df["adr"] = df["adr"].clip(upper=adr_cap)
    df["adr_per_person"] = df["adr_per_person"].clip(upper=adr_per_person_cap)
    info["adr_99pct_cap"] = adr_cap
    info["adr_per_person_99pct_cap"] = adr_per_person_cap
    info["clean_rows"] = int(len(df))
    info["clean_columns"] = int(df.shape[1])

    return df, info


def make_quick_sample(df: pd.DataFrame, sample_size: int = QUICK_SAMPLE_SIZE) -> pd.DataFrame:
    """Take a stratified sample so --quick finishes fast but keeps class balance."""
    if len(df) <= sample_size:
        return df

    parts = []
    target_rate = df["is_canceled"].value_counts(normalize=True)
    for target_value, rate in target_rate.items():
        group = df.loc[df["is_canceled"] == target_value]
        n = int(round(sample_size * rate))
        parts.append(group.sample(n=min(n, len(group)), random_state=RANDOM_STATE))
    return pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)



# 4. Exploratory data analysis figures


def make_eda_figures(df: pd.DataFrame) -> None:
    """Generate the EDA figures used in the report."""
    sns.set_theme(style="whitegrid", font_scale=0.95)

    # Figure 1: compare cancellation rates between hotel types.
    plt.figure(figsize=(7, 4.5))
    hotel_rate = df.groupby("hotel")["is_canceled"].mean().sort_values(ascending=False)
    ax = sns.barplot(
        x=hotel_rate.index,
        y=hotel_rate.values,
        hue=hotel_rate.index,
        palette=["#4C78A8", "#F58518"],
        legend=False,
    )
    ax.set_title("Cancellation Rate by Hotel Type")
    ax.set_xlabel("Hotel type")
    ax.set_ylabel("Cancellation rate")
    ax.set_ylim(0, max(0.5, hotel_rate.max() + 0.08))
    for i, value in enumerate(hotel_rate.values):
        ax.text(i, value + 0.015, f"{value:.1%}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "01_cancellation_by_hotel.png", dpi=200)
    plt.close()

    # Figure 2: show monthly seasonality with both volume and cancellation rate.
    monthly = (
        df.groupby(["arrival_month_num", "arrival_date_month"], as_index=False)
        .agg(cancel_rate=("is_canceled", "mean"), bookings=("is_canceled", "size"))
        .sort_values("arrival_month_num")
    )
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    sns.lineplot(data=monthly, x="arrival_date_month", y="cancel_rate", marker="o", ax=ax1, color="#4C78A8")
    ax1.set_title("Monthly Booking Volume and Cancellation Rate")
    ax1.set_xlabel("Arrival month")
    ax1.set_ylabel("Cancellation rate")
    ax1.tick_params(axis="x", rotation=35)
    ax2 = ax1.twinx()
    sns.barplot(data=monthly, x="arrival_date_month", y="bookings", alpha=0.22, color="#72B7B2", ax=ax2)
    ax2.set_ylabel("Bookings")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "02_monthly_volume_cancel_rate.png", dpi=200)
    plt.close()

    # Figure 3: compare lead time distributions by cancellation outcome.
    # The plot uses a 99th-percentile clip only for readability.
    clipped = df.assign(lead_time_plot=df["lead_time"].clip(upper=df["lead_time"].quantile(0.99)))
    plt.figure(figsize=(8, 4.8))
    ax = sns.boxplot(
        data=clipped,
        x="is_canceled",
        y="lead_time_plot",
        hue="is_canceled",
        palette=["#54A24B", "#E45756"],
        legend=False,
    )
    ax.set_title("Lead Time Distribution by Cancellation Outcome")
    ax.set_xlabel("Is canceled")
    ax.set_ylabel("Lead time, clipped at 99th percentile")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Not canceled", "Canceled"])
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "03_lead_time_by_outcome.png", dpi=200)
    plt.close()

    # Figure 4: summarize several important categorical factors in one panel.
    key_cats = ["deposit_type", "market_segment", "customer_type", "total_of_special_requests"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.flat, key_cats):
        rate = df.groupby(col)["is_canceled"].agg(["mean", "count"]).sort_values("mean", ascending=False)
        rate = rate.loc[rate["count"] >= 30]
        sns.barplot(x=rate.index.astype(str), y=rate["mean"], ax=ax, color="#4C78A8")
        ax.set_title(f"Cancellation Rate by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Cancellation rate")
        ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "04_key_factor_cancel_rates.png", dpi=200)
    plt.close()



# 5. Feature matrix construction


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Separate target, remove leakage fields, and list feature types."""
    # These two fields are known after the booking outcome and would leak the
    # answer into the model. They must not be used for real prediction.
    leakage_columns = ["reservation_status", "reservation_status_date"]

    # agent/company are replaced by has_agent/has_company because their raw IDs
    # are sparse identifiers and not useful as continuous numeric variables.
    unused_columns = ["agent", "company"]
    target = "is_canceled"

    features = df.drop(columns=[target] + leakage_columns + unused_columns)
    y = df[target].astype(int)

    numeric_features = [
        "lead_time",
        "arrival_date_year",
        "arrival_date_week_number",
        "arrival_date_day_of_month",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "children",
        "babies",
        "is_repeated_guest",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "booking_changes",
        "days_in_waiting_list",
        "adr",
        "required_car_parking_spaces",
        "total_of_special_requests",
        "has_agent",
        "has_company",
        "total_nights",
        "total_guests",
        "has_children",
        "is_family",
        "room_changed",
        "arrival_month_num",
        "arrival_quarter",
        "adr_per_person",
    ]
    categorical_features = [c for c in features.columns if c not in numeric_features]
    return features, y, numeric_features, categorical_features


# 6. Preprocessing and model definitions

def onehot_encoder() -> OneHotEncoder:
    """Create a version-compatible OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True, min_frequency=20)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore")


def make_pipelines(
    numeric_features: list[str],
    categorical_features: list[str],
    quick: bool,
) -> dict[str, tuple[Pipeline, dict]]:
    """Build model pipelines and hyperparameter grids."""
    # Logistic regression needs scaled numeric features and one-hot categorical
    # features because it is a linear model.
    onehot_preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", onehot_encoder()),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    # Tree-based models do not need scaling. Ordinal encoding is used here to
    # keep the feature space compact for Random Forest and Gradient Boosting.
    tree_preprocess = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ordinal",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                                encoded_missing_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    # Each entry contains a full preprocessing+model pipeline and a small grid
    # of meaningful hyperparameters for cross-validation.
    pipelines = {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("preprocess", onehot_preprocess),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=600 if quick else 1200,
                            class_weight="balanced",
                            solver="saga",
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {"model__C": [1.0] if quick else [0.3, 1.0, 3.0]},
        ),
        "Decision Tree": (
            Pipeline(
                steps=[
                    ("preprocess", tree_preprocess),
                    ("model", DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")),
                ]
            ),
            {
                "model__max_depth": [8] if quick else [5, 8, 12],
                "model__min_samples_leaf": [80] if quick else [50, 100, 200],
            },
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("preprocess", tree_preprocess),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=40 if quick else 160,
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "model__max_depth": [12] if quick else [12, 20],
                "model__min_samples_leaf": [30] if quick else [10, 30],
            },
        ),
        "Hist Gradient Boosting": (
            Pipeline(
                steps=[
                    ("preprocess", tree_preprocess),
                    ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=True)),
                ]
            ),
            {
                "model__max_iter": [50] if quick else [80, 140],
                "model__learning_rate": [0.08] if quick else [0.05, 0.08],
                "model__max_leaf_nodes": [31] if quick else [31, 63],
            },
        ),
    }
    return pipelines



# 7. Model training and evaluation


def evaluate_model(name: str, estimator: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate one fitted model on the held-out test set."""
    y_pred = estimator.predict(x_test)
    y_proba = estimator.predict_proba(x_test)[:, 1]
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    report = classification_report(y_test, y_pred, target_names=["Not canceled", "Canceled"], output_dict=True)
    with (OUTPUT_DIR / f"classification_report_{safe_name(name)}.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return metrics


def safe_name(name: str) -> str:
    """Convert model names into file-name-safe strings."""
    return name.lower().replace(" ", "_")


def train_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    quick: bool,
) -> tuple[pd.DataFrame, dict[str, Pipeline], str]:
    """Train all models with cross-validation and return the best one."""
    pipelines = make_pipelines(numeric_features, categorical_features, quick)
    metrics_rows = []
    fitted_models: dict[str, Pipeline] = {}
    cv_results = []

    # GridSearchCV uses only the training set. The independent test set is used
    # once afterward to estimate generalization performance.
    for name, (pipeline, param_grid) in pipelines.items():
        print(f"Training {name} ...")
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=3,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(x_train, y_train)
        fitted_models[name] = search.best_estimator_
        metrics_rows.append(evaluate_model(name, search.best_estimator_, x_test, y_test))
        cv_results.append(
            {
                "model": name,
                "best_cv_roc_auc": search.best_score_,
                "best_params": search.best_params_,
            }
        )

    metrics = pd.DataFrame(metrics_rows).sort_values("roc_auc", ascending=False)
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cv_results).to_csv(OUTPUT_DIR / "cv_best_params.csv", index=False, encoding="utf-8-sig")
    best_model_name = str(metrics.iloc[0]["model"])
    return metrics, fitted_models, best_model_name



# 8. Export model figures and summary tables


def export_model_figures(
    fitted_models: dict[str, Pipeline],
    best_model_name: str,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> None:
    """Export ROC curves, confusion matrix, and feature importance plot."""
    # ROC curves compare the ranking ability of all candidate models.
    plt.figure(figsize=(7, 5.2))
    ax = plt.gca()
    for name, model in fitted_models.items():
        RocCurveDisplay.from_estimator(model, x_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curves on Test Set")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "05_model_roc_curves.png", dpi=200)
    plt.close()

    # Confusion matrix helps explain false positives and false negatives for the
    # selected best model.
    best_model = fitted_models[best_model_name]
    y_pred = best_model.predict(x_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not canceled", "Canceled"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix: {best_model_name}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "06_best_model_confusion_matrix.png", dpi=200)
    plt.close()

    # Feature importance gives the report a model-interpretation section.
    model_step = best_model.named_steps["model"]
    feature_names = numeric_features + categorical_features
    if hasattr(model_step, "feature_importances_"):
        importances = pd.DataFrame(
            {"feature": feature_names, "importance": model_step.feature_importances_}
        ).sort_values("importance", ascending=False)
    else:
        # HistGradientBoosting has no built-in feature_importances_; use a
        # simple single-feature sensitivity proxy on a deterministic sample.
        sample = x_test.sample(min(4000, len(x_test)), random_state=RANDOM_STATE)
        base_score = best_model.predict_proba(sample)[:, 1]
        rows = []
        rng = np.random.default_rng(RANDOM_STATE)
        for col in feature_names:
            shuffled = sample.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            shuffled_score = best_model.predict_proba(shuffled)[:, 1]
            rows.append({"feature": col, "importance": float(np.mean(np.abs(base_score - shuffled_score)))})
        importances = pd.DataFrame(rows).sort_values("importance", ascending=False)

    importances.to_csv(OUTPUT_DIR / "best_model_feature_importance.csv", index=False, encoding="utf-8-sig")
    top = importances.head(15).sort_values("importance", ascending=True)
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(data=top, x="importance", y="feature", color="#4C78A8")
    ax.set_title(f"Top Feature Importance: {best_model_name}")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "07_best_model_feature_importance.png", dpi=200)
    plt.close()


def export_data_summaries(raw: pd.DataFrame, clean: pd.DataFrame, clean_info: dict) -> None:
    """Save cleaning, missing-value, and group-level cancellation summaries."""
    summary = {
        **clean_info,
        "overall_cancel_rate": float(clean["is_canceled"].mean()),
        "city_hotel_cancel_rate": float(clean.loc[clean["hotel"] == "City Hotel", "is_canceled"].mean()),
        "resort_hotel_cancel_rate": float(clean.loc[clean["hotel"] == "Resort Hotel", "is_canceled"].mean()),
        "target_counts": clean["is_canceled"].value_counts().sort_index().to_dict(),
    }
    with (OUTPUT_DIR / "data_cleaning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    missing = raw.isna().sum().sort_values(ascending=False).reset_index()
    missing.columns = ["column", "missing_count"]
    missing["missing_rate"] = missing["missing_count"] / len(raw)
    missing.to_csv(OUTPUT_DIR / "missing_values.csv", index=False, encoding="utf-8-sig")

    key_rates = []
    for col in ["hotel", "deposit_type", "market_segment", "customer_type", "total_of_special_requests"]:
        rate = clean.groupby(col)["is_canceled"].agg(["count", "mean"]).reset_index()
        rate.insert(0, "feature", col)
        rate = rate.rename(columns={col: "value", "mean": "cancel_rate"})
        key_rates.append(rate)
    pd.concat(key_rates, ignore_index=True).to_csv(
        OUTPUT_DIR / "key_group_cancel_rates.csv", index=False, encoding="utf-8-sig"
    )



# 9. Main workflow


def main() -> None:
    """Run the complete project pipeline from raw CSV to report-ready outputs."""
    global OUTPUT_DIR, FIGURE_DIR

    args = parse_args()
    if args.quick:
        OUTPUT_DIR = Path("outputs_quick")
        FIGURE_DIR = Path("figures_quick")

    ensure_dirs()

    # Step 1: load, clean, summarize, and visualize the dataset.
    raw = load_data()
    clean, clean_info = clean_and_engineer(raw)
    export_data_summaries(raw, clean, clean_info)
    make_eda_figures(clean)

    # Step 2: build model-ready features and split the data.
    if args.quick:
        clean = make_quick_sample(clean)
        print(f"Quick mode: model training uses a stratified sample of {len(clean):,} rows.")

    x, y, numeric_features, categorical_features = build_feature_matrix(clean)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    split_summary = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "train_cancel_rate": float(y_train.mean()),
        "test_cancel_rate": float(y_test.mean()),
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "categorical_features": categorical_features,
    }
    with (OUTPUT_DIR / "train_test_split_summary.json").open("w", encoding="utf-8") as f:
        json.dump(split_summary, f, ensure_ascii=False, indent=2)

    # Step 3: train models, compare metrics, and export model diagnostics.
    metrics, fitted_models, best_model_name = train_models(
        x_train,
        x_test,
        y_train,
        y_test,
        numeric_features,
        categorical_features,
        quick=args.quick,
    )
    export_model_figures(fitted_models, best_model_name, x_test, y_test, numeric_features, categorical_features)

    print("\nModel metrics:")
    print(metrics.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Outputs saved to: {OUTPUT_DIR.resolve()}")
    print(f"Figures saved to: {FIGURE_DIR.resolve()}")


if __name__ == "__main__":
    main()
