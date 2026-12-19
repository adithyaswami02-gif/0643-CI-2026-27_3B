"""Reproduce the Play Store dataset cleaning, analysis and figures.

Run from the repository root: python analysis.py
Original file is never overwritten. Output is written to processed/ and figures/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "googleplaystore.csv"
OUT = ROOT / "processed"
FIG = ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
raw = pd.read_csv(DATA)
original_shape = raw.shape
original_memory = int(raw.memory_usage(deep=True).sum())
raw_missing = raw.isna().sum()
exact_duplicates = int(raw.duplicated().sum())
raw_missing.to_csv(OUT / "missing_before.csv", header=["missing_count"])
# Retain the observed schema, sample and categorical values for inspection.
pd.DataFrame({"dtype": raw.dtypes.astype(str), "non_null": raw.notna().sum(), "missing": raw_missing, "distinct_non_null": raw.nunique()}).to_csv(OUT / "raw_schema.csv")
raw.head(10).to_csv(OUT / "raw_sample.csv", index=False)
raw["Type"].value_counts(dropna=False).to_csv(OUT / "raw_types.csv", header=["count"])
print(f"Original shape: {raw.shape}; deep memory: {original_memory} bytes")
print("Columns and types:\n", raw.dtypes.to_string())
print("First five records:\n", raw.head().to_string(index=False))

# 1. Strip extra whitespace; remove only identical full rows, not similarly named apps.
df = raw.drop_duplicates().copy()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype("string").str.strip()
duplicates_after_strip = int(df.duplicated().sum())
df = df.drop_duplicates().copy()
# A malformed row has shifted fields (e.g., Category=1.9 and Rating=19).
# Remove it rather than invent values. Flag other invalid values as unknown.
malformed = ~df["Category"].str.fullmatch(r"[A-Z_]+", na=False)
malformed_count = int(malformed.sum())
df = df.loc[~malformed].copy()
df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
invalid_rating = int((df["Rating"].notna() & ~df["Rating"].between(1, 5)).sum())
df.loc[~df["Rating"].between(1, 5), "Rating"] = np.nan
# Preserve missing ratings: imputing an average would distort distributions.
df["Type"] = df["Type"].str.title().where(lambda x: x.isin(["Free", "Paid"]))
for col in ["Content Rating", "Current Ver", "Android Ver"]:
    df[col] = df[col].fillna("Unknown")
df["reviews_count"] = pd.to_numeric(df["Reviews"], errors="coerce")
df["installs_lower_bound"] = pd.to_numeric(df["Installs"].str.replace(r"[,+]", "", regex=True), errors="coerce")
df["price_usd"] = pd.to_numeric(df["Price"].str.replace("$", "", regex=False), errors="coerce")
df["updated_date"] = pd.to_datetime(df["Last Updated"], format="%B %d, %Y", errors="coerce")
size = df["Size"].str.extract(r"^([0-9.]+)([Mk])$")
size_value = pd.to_numeric(size[0], errors="coerce")
df["size_mb"] = np.where(size[1].eq("M").fillna(False), size_value, np.where(size[1].eq("k").fillna(False), size_value / 1024, np.nan))
for col in ["reviews_count", "installs_lower_bound", "price_usd", "size_mb"]:
    df.loc[df[col] < 0, col] = np.nan

# 2. Engineered features: all are retrospective descriptions of this snapshot.
# Installs are Google Play buckets, not exact counts. Ratios use bucket lower bounds.
df["update_year"] = df["updated_date"].dt.year
df["update_month"] = df["updated_date"].dt.month
df["update_weekday"] = df["updated_date"].dt.day_name()
# Fixed dataset snapshot, not today's date; reproducible and avoids future-time drift.
snapshot_date = pd.Timestamp("2018-08-08")
df["days_since_update_at_snapshot"] = (snapshot_date - df["updated_date"]).dt.days
df["log1p_reviews"] = np.log1p(df["reviews_count"])
df["log1p_installs_lower_bound"] = np.log1p(df["installs_lower_bound"])
df["reviews_per_1000_install_lower_bound"] = np.where(df["installs_lower_bound"] > 0, 1000 * df["reviews_count"] / df["installs_lower_bound"], np.nan)
df["is_paid"] = (df["Type"] == "Paid").astype("Int64").where(df["Type"].notna())
df["size_not_reported"] = df["size_mb"].isna().astype("int8")
df["genre_count"] = df["Genres"].str.split(";").str.len()
df["rating_band"] = pd.cut(df["Rating"], bins=[0, 3, 4, 4.5, 5], labels=["<=3", ">3 to 4", ">4 to 4.5", ">4.5 to 5"], include_lowest=True)
# No supervised prediction is performed. In a future model, choose features available
# at prediction time and fit transformations/splits on training data only.

# 3. Validate rather than silently hiding unexpected values.
assert df["Rating"].dropna().between(1, 5).all()
assert df["reviews_count"].dropna().ge(0).all()
assert df["installs_lower_bound"].dropna().ge(0).all()
assert df["days_since_update_at_snapshot"].dropna().ge(0).all()
assert df["genre_count"].dropna().ge(1).all()
assert not df.duplicated(subset=list(raw.columns)).any()
engineered = ["update_year", "update_month", "update_weekday", "days_since_update_at_snapshot", "log1p_reviews", "log1p_installs_lower_bound", "reviews_per_1000_install_lower_bound", "is_paid", "size_not_reported", "genre_count", "rating_band"]
validation = pd.DataFrame({"dtype": df[engineered].dtypes.astype(str), "missing_count": df[engineered].isna().sum(), "non_null_unique_values": df[engineered].nunique()})
validation.to_csv(OUT / "feature_validation.csv")
df.to_csv(OUT / "playstore_cleaned_features.csv", index=False)
numcols = ["Rating", "reviews_count", "installs_lower_bound", "price_usd", "size_mb"]
df[numcols].describe().to_csv(OUT / "numeric_summary.csv")
df[["Category", "Type", "Content Rating"]].describe().to_csv(OUT / "categorical_summary.csv")
df.isna().sum().to_csv(OUT / "missing_after.csv", header=["missing_count"])

# IQR flags are investigated, not removed: popular apps can legitimately be extreme.
q1, q3 = df["reviews_count"].quantile([.25, .75]); iqr = q3 - q1
upper = q3 + 1.5 * iqr
review_outliers = int((df["reviews_count"] > upper).sum())

# 4. Univariate, bivariate and multivariate visualizations.
def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=150, bbox_inches="tight"); plt.close()
plt.figure(figsize=(8, 4)); sns.histplot(data=df, x="Rating", bins=20, color="#2b6cb0"); plt.title("Distribution of available app ratings"); save("01_rating_distribution.png")
plt.figure(figsize=(9, 5)); order = df["Category"].value_counts().head(10).index; sns.countplot(data=df, y="Category", order=order, color="#3a8d82"); plt.title("Top 10 categories by row count"); save("02_top_categories.png")
plt.figure(figsize=(8, 4)); sns.boxplot(data=df, x="Type", y="Rating", order=["Free", "Paid"], hue="Type", legend=False); plt.title("Rating distribution by price type"); save("03_rating_by_type.png")
plt.figure(figsize=(8, 5)); plotdf = df[df["installs_lower_bound"].gt(0) & df["reviews_count"].gt(0)]; sns.scatterplot(data=plotdf, x="log1p_installs_lower_bound", y="log1p_reviews", hue="Type", alpha=.35, s=15); plt.title("Reviews vs install bucket lower bound (log scale)"); save("04_reviews_vs_installs.png")
plt.figure(figsize=(8, 5)); corr = df[["Rating", "log1p_reviews", "log1p_installs_lower_bound", "price_usd", "size_mb"]].corr(); sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1); plt.title("Pairwise correlations (available values)"); save("05_correlation_heatmap.png")
plt.figure(figsize=(10, 5)); temp = df[df["Category"].isin(order)].copy(); sns.boxplot(data=temp, y="Category", x="Rating", hue="Type", order=order, showfliers=False); plt.title("Ratings by category and free/paid type"); save("06_rating_category_type.png")
plt.figure(figsize=(8, 4)); sns.boxplot(data=df, x="log1p_reviews", color="#c77d46"); plt.title("Log-transformed review count: spread and extremes"); save("07_review_outliers.png")

# Machine-readable audit and observations; regenerated on every execution.
type_price_mismatch = int(((df["Type"].eq("Free") & df["price_usd"].gt(0)) | (df["Type"].eq("Paid") & df["price_usd"].eq(0))).sum())
n = len(df); valid_ratings = df["Rating"].dropna(); types = df["Type"].value_counts(); top = df["Category"].value_counts(); date_range = df["updated_date"].agg(["min", "max"])
summary = {"original_rows": original_shape[0], "original_columns": original_shape[1], "original_memory_bytes": original_memory, "exact_duplicate_rows": exact_duplicates, "duplicates_after_whitespace_trim": duplicates_after_strip, "malformed_rows_removed": malformed_count, "invalid_ratings_replaced": invalid_rating, "type_price_inconsistent_rows": type_price_mismatch, "cleaned_rows": n, "final_columns": len(df.columns), "missing_ratings_before": int(raw_missing["Rating"]), "missing_ratings_after": int(df["Rating"].isna().sum()), "distinct_app_names_after": int(df["App"].nunique()), "top_category": str(top.index[0]), "top_category_rows": int(top.iloc[0]), "free_rows": int(types.get("Free", 0)), "paid_rows": int(types.get("Paid", 0)), "rating_median": float(valid_ratings.median()), "rating_mean": float(valid_ratings.mean()), "rating_4_or_more_pct_among_rated": float(valid_ratings.ge(4).mean()*100), "installs_median_lower_bound": float(df["installs_lower_bound"].median()), "reviews_median": float(df["reviews_count"].median()), "review_iqr_upper_fence": float(upper), "review_outlier_rows": review_outliers, "review_install_log_correlation": float(df[["log1p_reviews", "log1p_installs_lower_bound"]].corr().iloc[0, 1]), "size_unknown_rows": int(df["size_mb"].isna().sum()), "min_update_date": str(date_range["min"].date()), "max_update_date": str(date_range["max"].date()), "multi_genre_rows": int(df["genre_count"].gt(1).sum()), "generated_features": engineered}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
