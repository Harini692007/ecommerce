"""
Customer Segmentation: behavior (RFM-style) + demographics -> KMeans clusters

Usage:
    python customer_segmentation.py                  # uses synthetic demo data
    python customer_segmentation.py my_data.csv      # uses your own CSV

Expected CSV columns (rename in COLUMN_MAP below if yours differ):
    customer_id, age, gender, income, recency_days, frequency, monetary,
    avg_basket_value, preferred_category
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want interactive windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# Map your CSV's column names to the names used in this script
COLUMN_MAP = {
    # "your_col": "expected_col",
}

NUMERIC_FEATURES = [
    "age", "income", "recency_days", "frequency", "monetary", "avg_basket_value"
]
CATEGORICAL_FEATURES = ["gender", "preferred_category"]


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def make_synthetic_data(n=1500):
    rng = np.random.default_rng(RANDOM_STATE)
    # Three hidden "personas" so clustering has real structure to find
    persona = rng.choice(3, size=n, p=[0.4, 0.35, 0.25])
    age = np.where(persona == 0, rng.normal(26, 4, n),
          np.where(persona == 1, rng.normal(42, 6, n), rng.normal(58, 7, n)))
    income = np.where(persona == 0, rng.normal(35000, 8000, n),
             np.where(persona == 1, rng.normal(85000, 15000, n), rng.normal(60000, 12000, n)))
    frequency = np.where(persona == 0, rng.poisson(12, n),
                np.where(persona == 1, rng.poisson(25, n), rng.poisson(4, n))) + 1
    recency = np.where(persona == 0, rng.exponential(20, n),
              np.where(persona == 1, rng.exponential(8, n), rng.exponential(90, n)))
    avg_basket = np.where(persona == 0, rng.normal(30, 8, n),
                 np.where(persona == 1, rng.normal(95, 20, n), rng.normal(55, 15, n)))
    avg_basket = np.clip(avg_basket, 5, None)
    monetary = frequency * avg_basket
    gender = rng.choice(["F", "M", "Other"], size=n, p=[0.48, 0.48, 0.04])
    cat_pool = {0: ["Fashion", "Electronics", "Beauty"],
                1: ["Home", "Electronics", "Fitness"],
                2: ["Groceries", "Home", "Health"]}
    category = [rng.choice(cat_pool[p]) for p in persona]

    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age.clip(18, 80).round(),
        "gender": gender,
        "income": income.clip(10000, None).round(),
        "recency_days": recency.round(),
        "frequency": frequency,
        "monetary": monetary.round(2),
        "avg_basket_value": avg_basket.round(2),
        "preferred_category": category,
    })


def load_data():
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1]).rename(columns=COLUMN_MAP)
    else:
        print("No CSV supplied -> using synthetic demo data.\n")
        df = make_synthetic_data()
    return df


# ---------------------------------------------------------------------------
# 2. Clean + feature engineering
# ---------------------------------------------------------------------------
def prepare_features(df):
    df = df.drop_duplicates(subset="customer_id").copy()

    # Fill missing values
    for col in NUMERIC_FEATURES:
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Skewed spend/frequency columns: log transform tames outliers
    X_num = df[NUMERIC_FEATURES].copy()
    for col in ["frequency", "monetary", "recency_days", "avg_basket_value", "income"]:
        X_num[col] = np.log1p(X_num[col])

    X_cat = pd.get_dummies(df[CATEGORICAL_FEATURES], drop_first=False)

    X = pd.concat([X_num, X_cat], axis=1)
    X_scaled = StandardScaler().fit_transform(X)
    return df, X_scaled


# ---------------------------------------------------------------------------
# 3. Choose k (elbow + silhouette)
# ---------------------------------------------------------------------------
def choose_k(X_scaled, k_range=range(2, 11)):
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, km.labels_))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(list(k_range), inertias, marker="o")
    ax[0].set(title="Elbow Method", xlabel="k", ylabel="Inertia")
    ax[1].plot(list(k_range), sils, marker="o", color="darkorange")
    ax[1].set(title="Silhouette Score", xlabel="k", ylabel="Score")
    plt.tight_layout()
    plt.savefig("01_choose_k.png", dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(sils))]
    print(f"Best k by silhouette: {best_k} (score={max(sils):.3f})")
    return best_k


# ---------------------------------------------------------------------------
# 4. Cluster + profile
# ---------------------------------------------------------------------------
def fit_clusters(df, X_scaled, k):
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_scaled)
    df["segment"] = km.labels_
    return df


def profile_segments(df):
    summary = df.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_age=("age", "mean"),
        avg_income=("income", "mean"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        avg_basket=("avg_basket_value", "mean"),
    ).round(1)
    summary["pct_of_base"] = (summary["customers"] / len(df) * 100).round(1)
    summary["pct_of_revenue"] = (
        df.groupby("segment")["monetary"].sum() / df["monetary"].sum() * 100
    ).round(1)

    top_cat = df.groupby("segment")["preferred_category"].agg(lambda s: s.value_counts().index[0])
    top_gender = df.groupby("segment")["gender"].agg(lambda s: s.value_counts().index[0])
    summary["top_category"] = top_cat
    summary["top_gender"] = top_gender

    print("\n=== Segment Profiles ===")
    print(summary.to_string())
    summary.to_csv("segment_summary.csv")
    return summary


def label_segments(summary):
    """Heuristic, human-friendly names. Always sanity check against the profile table."""
    labels = {}
    rec_med = summary["avg_recency_days"].median()
    mon_med = summary["avg_monetary"].median()
    for seg, row in summary.iterrows():
        if row["avg_monetary"] >= mon_med and row["avg_recency_days"] <= rec_med:
            labels[seg] = "Champions / High-Value Loyal"
        elif row["avg_monetary"] >= mon_med:
            labels[seg] = "Big Spenders at Risk"
        elif row["avg_recency_days"] <= rec_med:
            labels[seg] = "Active Budget Shoppers"
        else:
            labels[seg] = "Dormant / Low Value"
    return labels


# ---------------------------------------------------------------------------
# 5. Visualize
# ---------------------------------------------------------------------------
def visualize(df, X_scaled, names):
    df["segment_name"] = df["segment"].map(names)
    palette = sns.color_palette("tab10", df["segment"].nunique())

    # PCA scatter
    pcs = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    name_palette = sns.color_palette("tab10", df["segment_name"].nunique())
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=df["segment_name"],
                    palette=name_palette, alpha=0.7, s=30)
    plt.title("Customer Segments (PCA projection)")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("02_segments_pca.png", dpi=150)
    plt.close()

    # Segment sizes
    plt.figure(figsize=(7, 4))
    df["segment_name"].value_counts().plot(kind="bar", color=palette)
    plt.title("Customers per Segment"); plt.ylabel("Customers")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("03_segment_sizes.png", dpi=150)
    plt.close()

    # Key characteristics by segment
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
        sns.boxplot(data=df, x="segment", y=col, hue="segment",
                    palette=palette, legend=False, ax=ax)
        ax.set_title(col)
    plt.suptitle("Behavior & Demographics by Segment", y=1.01)
    plt.tight_layout()
    plt.savefig("04_segment_distributions.png", dpi=150)
    plt.close()

    # Heatmap: relative index vs overall average (1.0 = average)
    idx = df.groupby("segment")[NUMERIC_FEATURES].mean() / df[NUMERIC_FEATURES].mean()
    plt.figure(figsize=(9, 4))
    sns.heatmap(idx, annot=True, fmt=".2f", cmap="RdYlGn", center=1)
    plt.title("Segment Index vs Overall Average (1.0 = average)")
    plt.tight_layout()
    plt.savefig("05_segment_heatmap.png", dpi=150)
    plt.close()

    # Category preference by segment
    ct = pd.crosstab(df["segment"], df["preferred_category"], normalize="index")
    ct.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="Set2")
    plt.title("Category Preference by Segment"); plt.ylabel("Share")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("06_category_preference.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    print(f"Loaded {len(df):,} customers\n")

    df, X_scaled = prepare_features(df)
    k = choose_k(X_scaled)          # or set manually, e.g. k = 4
    df = fit_clusters(df, X_scaled, k)

    summary = profile_segments(df)
    names = label_segments(summary)
    print("\nSuggested names:", names)

    visualize(df, X_scaled, names)
    df.to_csv("customers_segmented.csv", index=False)

    print("\nSaved: customers_segmented.csv, segment_summary.csv, and 6 PNG charts.")
    print("\nNext steps: tailor offers per segment (e.g., VIP perks for Champions, "
          "win-back discounts for At Risk, bundles for Budget Shoppers).")


if __name__ == "__main__":
    main()