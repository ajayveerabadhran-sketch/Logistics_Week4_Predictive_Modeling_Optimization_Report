"""
LOGISTICS PLANNING REPORT — COMPLETE FOUR-WEEK PYTHON PROJECT
Weeks:
1. Strategic planning and data exploration
2. Data preprocessing and cleaning
3. Exploratory data analysis and visualization
4. Predictive modeling and basic route optimization

Run:
    pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
    python logistics_planning_report.py

The script creates a reproducible simulated shipment dataset (840 shipments over
12 weeks), so all four tasks can run without downloading a dataset.
It also includes an optional loader for the UCI Online Retail II Excel dataset.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUTPUT_DIR = Path("logistics_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# WEEK 1 — STRATEGIC PLANNING AND DATA EXPLORATION
# ---------------------------------------------------------------------------

def week1_strategy():
    """Define the logistics problem, KPIs, analytics applications and roadmap."""
    print("\n" + "=" * 72)
    print("WEEK 1 — STRATEGIC PLANNING AND DATA EXPLORATION")
    print("=" * 72)

    business_problem = (
        "A delivery company wants to improve on-time delivery, reduce delivery "
        "delays and transportation cost, and use its vehicle capacity efficiently."
    )
    print("\nBusiness problem:\n", business_problem)

    kpis = pd.DataFrame({
        "KPI": [
            "On-time delivery rate (%)",
            "Average delivery time (minutes)",
            "Average transport cost per shipment",
            "Late delivery rate (%)",
            "Average distance per shipment (km)",
            "Vehicle utilization (%)",
        ],
        "Definition": [
            "On-time shipments / total shipments * 100",
            "Mean actual delivery duration",
            "Mean transport cost",
            "Late shipments / total shipments * 100",
            "Mean shipment distance",
            "Used capacity / available capacity * 100",
        ],
        "Business purpose": [
            "Measure delivery reliability",
            "Measure delivery speed",
            "Monitor operating expense",
            "Identify service problems",
            "Understand route efficiency",
            "Identify unused vehicle capacity",
        ],
    })
    print("\nKey performance indicators:\n", kpis.to_string(index=False))
    kpis.to_csv(OUTPUT_DIR / "week1_logistics_kpis.csv", index=False)

    applications = pd.DataFrame({
        "Analytics method": ["Regression", "Clustering", "Optimization"],
        "Logistics application": [
            "Predict delivery time or delay risk",
            "Group shipments or delivery areas with similar characteristics",
            "Find a shorter or lower-cost delivery route",
        ],
    })
    print("\nPotential analytics applications:\n", applications.to_string(index=False))

    roadmap = [
        ("1. Data collection", "Collect shipment, delivery, distance, cost and vehicle data."),
        ("2. Data cleaning", "Handle missing values, duplicates, invalid values and outliers."),
        ("3. Exploratory analysis", "Study distributions, trends, relationships and delivery zones."),
        ("4. Predictive modeling", "Train and evaluate a delivery-time prediction model."),
        ("5. Optimization", "Use route and capacity information to improve operations."),
        ("6. Evaluation", "Compare KPIs before and after improvements."),
    ]
    print("\nProject roadmap:")
    for step, detail in roadmap:
        print(f"- {step}: {detail}")

    # Optional public-data exploration: UCI Online Retail II.
    # Download the Excel file from the UCI Machine Learning Repository and
    # pass its local path to this function.
    print(
        "\nOptional public dataset: UCI Online Retail II. "
        "It contains retail transactions, not delivery-level logistics data. "
        "It can support demand/order exploration, but shipment-level analysis "
        "requires delivery data such as the simulated dataset used below."
    )


def load_uci_online_retail_ii(file_path, nrows=100_000):
    """Optional: load UCI Online Retail II Excel data for order/demand exploration."""
    retail = pd.read_excel(file_path, sheet_name=0, nrows=nrows)
    print("\nUCI Online Retail II preview:")
    print(retail.head())
    print("\nShape:", retail.shape)
    print("\nMissing values:\n", retail.isna().sum())
    return retail


# ---------------------------------------------------------------------------
# COMMON DATA — SIMULATED SHIPMENT DATA USED IN WEEKS 2, 3 AND 4
# ---------------------------------------------------------------------------

def create_raw_shipment_data(n=840, seed=RANDOM_STATE):
    """Create reproducible shipment records with a few realistic data-quality issues."""
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2026-01-05", periods=84, freq="D")
    dispatch_dates = rng.choice(dates, size=n)

    zones = rng.choice(
        ["Central", "North", "South", "Outer"],
        size=n,
        p=[0.30, 0.22, 0.23, 0.25],
    )
    distance = rng.gamma(shape=2.2, scale=9.0, size=n) + 3
    distance += np.where(zones == "Outer", 12, 0)

    shipment_volume = rng.uniform(1, 30, size=n)
    traffic = rng.choice(["Low", "Medium", "High"], size=n, p=[0.35, 0.45, 0.20])
    vehicle_type = rng.choice(
        ["Bike", "Van", "Truck"], size=n, p=[0.35, 0.45, 0.20]
    )

    traffic_effect = pd.Series(traffic).map(
        {"Low": 0, "Medium": 8, "High": 20}
    ).to_numpy()
    zone_effect = pd.Series(zones).map(
        {"Central": 0, "North": 3, "South": 5, "Outer": 13}
    ).to_numpy()
    vehicle_effect = pd.Series(vehicle_type).map(
        {"Bike": 4, "Van": 0, "Truck": 6}
    ).to_numpy()

    delivery_time = (
        18 + distance * 1.15 + shipment_volume * 0.35
        + traffic_effect + zone_effect + vehicle_effect
        + rng.normal(0, 7, size=n)
    )
    delivery_time = np.maximum(delivery_time, 10)

    transport_cost = (
        35 + distance * 2.4 + shipment_volume * 1.1
        + np.where(vehicle_type == "Truck", 30, 0)
        + rng.normal(0, 8, size=n)
    )
    transport_cost = np.maximum(transport_cost, 10)

    promised_time = 60
    on_time = delivery_time <= promised_time

    df = pd.DataFrame({
        "shipment_id": [f"SHP{10001+i}" for i in range(n)],
        "dispatch_date": dispatch_dates,
        "delivery_zone": zones,
        "distance_km": distance.round(2),
        "shipment_volume": shipment_volume.round(2),
        "traffic_level": traffic,
        "vehicle_type": vehicle_type,
        "delivery_time_min": delivery_time.round(2),
        "transport_cost": transport_cost.round(2),
        "promised_time_min": promised_time,
        "on_time": on_time,
    })

    # Introduce a small number of quality problems for Week 2 to resolve.
    missing_idx = rng.choice(df.index, size=18, replace=False)
    df.loc[missing_idx[:6], "distance_km"] = np.nan
    df.loc[missing_idx[6:12], "traffic_level"] = np.nan
    df.loc[missing_idx[12:], "transport_cost"] = np.nan

    duplicate_rows = df.sample(8, random_state=seed)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    # Add a few extreme values to demonstrate outlier treatment.
    outlier_idx = rng.choice(df.index, size=4, replace=False)
    df.loc[outlier_idx, "distance_km"] = df.loc[outlier_idx, "distance_km"].fillna(20) * 8

    return df


# ---------------------------------------------------------------------------
# WEEK 2 — DATA PREPROCESSING AND CLEANING
# ---------------------------------------------------------------------------

def week2_preprocessing(raw_df):
    print("\n" + "=" * 72)
    print("WEEK 2 — DATA PREPROCESSING AND CLEANING")
    print("=" * 72)

    df = raw_df.copy()
    print("\nOriginal shape:", df.shape)
    print("\nMissing values before cleaning:\n", df.isna().sum())

    # 1. Remove exact duplicate records.
    df = df.drop_duplicates()
    print("\nShape after removing duplicates:", df.shape)

    # 2. Convert dates and remove records with invalid essential fields.
    df["dispatch_date"] = pd.to_datetime(df["dispatch_date"], errors="coerce")
    df = df.dropna(subset=["shipment_id", "dispatch_date"])

    # 3. Convert numeric columns safely.
    numeric_cols = [
        "distance_km", "shipment_volume", "delivery_time_min",
        "transport_cost", "promised_time_min"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Replace impossible/non-positive numeric values with missing values.
    positive_cols = [
        "distance_km", "shipment_volume", "delivery_time_min",
        "transport_cost", "promised_time_min"
    ]
    for col in positive_cols:
        df.loc[df[col] <= 0, col] = np.nan

    # 5. Impute missing numeric values using the median.
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # 6. Impute missing categorical values using the mode.
    categorical_cols = ["delivery_zone", "traffic_level", "vehicle_type"]
    for col in categorical_cols:
        mode_value = df[col].mode(dropna=True)
        fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
        df[col] = df[col].fillna(fill_value)

    # 7. Cap extreme numeric values using the IQR rule.
    # This limits extreme observations without deleting entire shipments.
    for col in ["distance_km", "shipment_volume", "delivery_time_min", "transport_cost"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = max(0, q1 - 1.5 * iqr)
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)

    # 8. Recalculate the target flag after cleaning.
    df["on_time"] = df["delivery_time_min"] <= df["promised_time_min"]

    # 9. Add useful time features.
    df["dispatch_week"] = df["dispatch_date"].dt.isocalendar().week.astype(int)
    df["dispatch_day"] = df["dispatch_date"].dt.day_name()

    print("\nMissing values after cleaning:\n", df.isna().sum())
    print("\nCleaned shape:", df.shape)
    print("\nCleaned data preview:\n", df.head())

    df.to_csv(OUTPUT_DIR / "week2_cleaned_shipments.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# WEEK 3 — DATA ANALYSIS AND VISUALIZATION
# ---------------------------------------------------------------------------

def week3_analysis(df):
    print("\n" + "=" * 72)
    print("WEEK 3 — DATA ANALYSIS AND VISUALIZATION")
    print("=" * 72)

    # Central tendency and spread.
    summary = df[
        ["distance_km", "shipment_volume", "delivery_time_min", "transport_cost"]
    ].describe().T
    print("\nDescriptive statistics:\n", summary)
    summary.to_csv(OUTPUT_DIR / "week3_descriptive_statistics.csv")

    # KPI calculations.
    kpis = {
        "Total shipments": len(df),
        "On-time delivery rate (%)": round(df["on_time"].mean() * 100, 2),
        "Late delivery rate (%)": round((~df["on_time"]).mean() * 100, 2),
        "Average delivery time (minutes)": round(df["delivery_time_min"].mean(), 2),
        "Average transport cost": round(df["transport_cost"].mean(), 2),
        "Average distance (km)": round(df["distance_km"].mean(), 2),
    }
    print("\nLogistics KPIs:")
    for key, value in kpis.items():
        print(f"{key}: {value}")

    # 1. Delivery-time distribution.
    plt.figure(figsize=(9, 5))
    sns.histplot(df["delivery_time_min"], bins=25, kde=True)
    plt.title("Distribution of Delivery Time")
    plt.xlabel("Delivery time (minutes)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "week3_delivery_time_distribution.png", dpi=150)
    plt.close()

    # 2. Average delivery time by delivery zone.
    zone_time = df.groupby("delivery_zone")["delivery_time_min"].mean().sort_values()
    plt.figure(figsize=(8, 5))
    sns.barplot(x=zone_time.index, y=zone_time.values)
    plt.title("Average Delivery Time by Zone")
    plt.xlabel("Delivery zone")
    plt.ylabel("Average delivery time (minutes)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "week3_delivery_time_by_zone.png", dpi=150)
    plt.close()

    # 3. Transportation cost versus distance.
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df, x="distance_km", y="transport_cost",
        hue="delivery_zone", alpha=0.75
    )
    plt.title("Transportation Cost vs Distance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "week3_cost_vs_distance.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap.
    numeric_df = df.select_dtypes(include=np.number)
    plt.figure(figsize=(9, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Between Numerical Variables")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "week3_correlation_heatmap.png", dpi=150)
    plt.close()

    # 5. Late delivery rate by zone.
    late_rate = (
        df.assign(late=~df["on_time"])
          .groupby("delivery_zone")["late"]
          .mean()
          .mul(100)
          .sort_values(ascending=False)
    )
    print("\nLate delivery rate by zone (%):\n", late_rate.round(2))

    plt.figure(figsize=(8, 5))
    sns.barplot(x=late_rate.index, y=late_rate.values)
    plt.title("Late Delivery Rate by Zone")
    plt.xlabel("Delivery zone")
    plt.ylabel("Late delivery rate (%)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "week3_late_rate_by_zone.png", dpi=150)
    plt.close()

    # 6. Cluster shipment profiles using K-Means.
    cluster_features = df[["distance_km", "shipment_volume", "delivery_time_min", "transport_cost"]]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(cluster_features)

    kmeans = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
    df_clustered = df.copy()
    df_clustered["shipment_cluster"] = kmeans.fit_predict(scaled_features)

    cluster_summary = df_clustered.groupby("shipment_cluster")[
        ["distance_km", "shipment_volume", "delivery_time_min", "transport_cost"]
    ].mean().round(2)
    print("\nShipment cluster profiles:\n", cluster_summary)
    cluster_summary.to_csv(OUTPUT_DIR / "week3_cluster_summary.csv")
    df_clustered.to_csv(OUTPUT_DIR / "week3_shipments_with_clusters.csv", index=False)

    print("\nInterpretation guide:")
    print("- A zone with a high late-delivery rate should be investigated for route or capacity issues.")
    print("- A positive distance-cost relationship suggests longer journeys tend to cost more.")
    print("- Clusters can distinguish short/low-cost shipments from longer or more expensive shipments.")

    return df_clustered


# ---------------------------------------------------------------------------
# WEEK 4 — PREDICTIVE MODELING AND BASIC OPTIMIZATION
# ---------------------------------------------------------------------------

def week4_model_and_optimization(df):
    print("\n" + "=" * 72)
    print("WEEK 4 — PREDICTIVE MODELING AND OPTIMIZATION")
    print("=" * 72)

    # Predict delivery duration using operational features.
    features = [
        "distance_km", "shipment_volume", "traffic_level",
        "delivery_zone", "vehicle_type"
    ]
    target = "delivery_time_min"

    X = df[features].copy()
    y = df[target].copy()

    numeric_features = ["distance_km", "shipment_volume"]
    categorical_features = ["traffic_level", "delivery_zone", "vehicle_type"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    # Baseline: always predict the training-set average.
    baseline_predictions = np.repeat(y_train.mean(), len(y_test))
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    print("\nRidge Regression results:")
    print(f"Test MAE: {mae:.2f} minutes")
    print(f"Test RMSE: {rmse:.2f} minutes")
    print(f"Test R-squared: {r2:.3f}")
    print(f"Baseline MAE: {baseline_mae:.2f} minutes")

    metrics = pd.DataFrame({
        "Metric": ["MAE (minutes)", "RMSE (minutes)", "R-squared"],
        "Ridge model": [mae, rmse, r2],
        "Baseline": [baseline_mae, np.nan, np.nan],
    })
    metrics.to_csv(OUTPUT_DIR / "week4_model_metrics.csv", index=False)

    # Save actual vs predicted values.
    prediction_results = pd.DataFrame({
        "actual_delivery_time": y_test.to_numpy(),
        "predicted_delivery_time": predictions,
    })
    prediction_results.to_csv(OUTPUT_DIR / "week4_predictions.csv", index=False)

    plt.figure(figsize=(7, 6))
    sns.scatterplot(
        x=prediction_results["actual_delivery_time"],
        y=prediction_results["predicted_delivery_time"],
        alpha=0.7
    )
    low = min(prediction_results.min())
    high = max(prediction_results.max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual delivery time (minutes)")
    plt.ylabel("Predicted delivery time (minutes)")
    plt.title("Actual vs Predicted Delivery Time")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "week4_actual_vs_predicted.png", dpi=150)
    plt.close()

    # Basic route-order optimization using nearest neighbour.
    # This is a demonstration based on delivery coordinates, not a full
    # vehicle-routing solver with time windows, capacity and road-network data.
    route_stops = pd.DataFrame({
        "stop": ["Warehouse", "Stop A", "Stop B", "Stop C", "Stop D", "Stop E"],
        "x": [0, 3, 8, 2, 10, 6],
        "y": [0, 5, 2, 9, 8, 6],
    })

    remaining = route_stops.iloc[1:].copy()
    current_x, current_y = 0, 0
    route = ["Warehouse"]
    total_distance = 0.0

    while not remaining.empty:
        remaining["distance_from_current"] = np.sqrt(
            (remaining["x"] - current_x) ** 2
            + (remaining["y"] - current_y) ** 2
        )
        next_index = remaining["distance_from_current"].idxmin()
        next_stop = remaining.loc[next_index]
        total_distance += float(next_stop["distance_from_current"])
        current_x, current_y = float(next_stop["x"]), float(next_stop["y"])
        route.append(str(next_stop["stop"]))
        remaining = remaining.drop(index=next_index)

    # Return to warehouse.
    total_distance += float(np.sqrt(current_x ** 2 + current_y ** 2))
    route.append("Warehouse")

    print("\nNearest-neighbour route order:")
    print(" -> ".join(route))
    print(f"Total demonstration route distance: {total_distance:.2f} coordinate units")

    route_stops.to_csv(OUTPUT_DIR / "week4_route_stops.csv", index=False)
    with open(OUTPUT_DIR / "week4_route_result.txt", "w", encoding="utf-8") as file:
        file.write(" -> ".join(route) + "\n")
        file.write(f"Total route distance: {total_distance:.2f} coordinate units\n")

    print("\nEvaluation:")
    if mae < baseline_mae:
        print("The Ridge model improves on the mean-prediction baseline on this test split.")
    else:
        print("The Ridge model does not beat the baseline on this test split; review features and model choice.")

    print(
        "The route result is a nearest-neighbour demonstration. A real deployment "
        "needs road-network distances, vehicle capacity, delivery time windows, "
        "driver hours and multiple-vehicle constraints."
    )


# ---------------------------------------------------------------------------
# MAIN — RUN ALL FOUR TASKS
# ---------------------------------------------------------------------------

def main():
    week1_strategy()

    raw_df = create_raw_shipment_data(n=840)
    raw_df.to_csv(OUTPUT_DIR / "week2_raw_shipments.csv", index=False)

    clean_df = week2_preprocessing(raw_df)
    clustered_df = week3_analysis(clean_df)
    week4_model_and_optimization(clustered_df)

    print("\n" + "=" * 72)
    print("ALL FOUR WEEKS COMPLETED")
    print(f"Output files saved in: {OUTPUT_DIR.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
