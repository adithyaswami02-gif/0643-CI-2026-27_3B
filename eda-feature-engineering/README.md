# Google Play Store: Exploratory Data Analysis and Feature Engineering

This project examines a historical snapshot of Google Play app listings, then creates interpretable variables for further analysis. It is **not a current view** of the app store; the latest valid update date in this file is 8 August 2018. The work is descriptive: relationships do not establish causation.

## Data source and scope

The original CSV is [`data/googleplaystore.csv`](data/googleplaystore.csv), obtained from the instructor-suggested [krishnaik06/playstore-Dataset repository](https://github.com/krishnaik06/playstore-Dataset) ([CSV](https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv)). The upstream repository presents a GPL-3.0 license; its license text is included as `UPSTREAM_LICENSE.txt`. The repository does not explain the original data collection methodology or sampling frame, so representativeness cannot be established.

The input contains **10,841 rows × 13 columns**, using 7,619,474 bytes in the analysis environment (deep Pandas memory usage; results can vary by version). It describes app names, categories, ratings, review counts, sizes, install buckets, free/paid types, prices, content ratings, genres, update dates, and current and Android versions. `Installs` gives a **lower bound** such as `1,000,000+`, not the precise number of installs. A row is a listing record, not necessarily a distinct application.

## Reproduce the analysis

Requires Python 3.10+ and the libraries in `requirements.txt`. From the project directory:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
```

The original dataset stays untouched. The script regenerates the cleaned CSV, diagnostic tables and JSON audit in `processed/`, and seven graphs in `figures/`. The CSV has been included as required; no online download is necessary to reproduce the work. Figures use a non-interactive backend, so the script works without a display.

## Cleaning and quality checks

1. Inspect schema, sample data, missingness, full-row duplicates and memory usage (see the input CSV and `processed/missing_before.csv`). Remove **483 identical records**. Normalize surrounding whitespace and check for additional duplicates.
2. Remove **one malformed shifted row** (it has a numeric category and rating of 19); parsing the columns as if valid would misrepresent it. Validate rating bounds 1–5. Keep missing ratings missing rather than filling with a fabricated value.
3. Parse reviews and prices as numbers, and install buckets as numerical **lower bounds**; normalize `Type` and parse dates with an explicit format. Convert sizes in M and k to MB, and leave `Varies with device` as missing. Empty version/content labels become `Unknown`; an unknown app type remains missing. Negative numeric values are treated as missing if encountered.
4. Use the 1.5×IQR rule to flag high review counts for investigation but **do not delete them**: a popular app can legitimately have a high count. Numeric summaries, categorical summaries, missing values after cleaning, feature types and missing counts are saved in `processed/`. Assertions check ranges and full-row uniqueness.
5. Non-identical rows sharing an app name are retained because the file has no reliable unique app ID. This may count the same app multiple times and should not be interpreted as a count of unique apps.

After these steps there are **10,357 rows × 29 columns** (13 original columns, 5 parsed columns and 11 engineered features); **1,465 rows have no rating**. The cleaned and transformed file is [`processed/playstore_cleaned_features.csv`](processed/playstore_cleaned_features.csv). The five parsed columns are `reviews_count`, `installs_lower_bound`, `price_usd`, `updated_date`, and `size_mb`.

## Key observations

All statistics below describe cleaned **rows**, not independent apps. Figure names link the observation to the relevant analysis; `processed/summary.json` contains exact values.

1. The largest category is **FAMILY**, with **1,943** rows ([top categories](figures/02_top_categories.png)).
2. **9,591** records are marked free, **765** paid, and one has an unknown type; free listings dominate this snapshot ([rating by type](figures/03_rating_by_type.png)).
3. Among **8,892** non-missing ratings, the median is **4.3/5** and the mean is approximately **4.19/5** ([rating histogram](figures/01_rating_distribution.png)).
4. Approximately **78.13%** of rows with a rating are rated at least 4.0. Missing ratings are excluded from this denominator ([rating histogram](figures/01_rating_distribution.png)).
5. The median number of reviews is **1,680**; the distribution is highly skewed ([outlier plot](figures/07_review_outliers.png)).
6. Using a raw-review upper IQR fence of **115,992**, **1,870** rows are flagged as high. These are potential outliers, not proven errors ([outlier plot](figures/07_review_outliers.png)).
7. The median install **lower bound** is **100,000**. The true median install count cannot be recovered from the published buckets ([scatter plot](figures/04_reviews_vs_installs.png)).
8. `log1p(reviews)` and `log1p(install lower bound)` have Pearson correlation **0.962** in available rows, including zero counts. This is an association, not proof that reviews cause installs. The scatter plot omits zero values for visual clarity ([heatmap](figures/05_correlation_heatmap.png), [scatter](figures/04_reviews_vs_installs.png)).
9. Size is unavailable or not parseable for **1,526** records; unknown size is not the same as zero ([missing after cleaning](processed/missing_after.csv)).
10. The update dates span **21 May 2010 to 8 August 2018**. These are listing update dates, not release dates or collection timestamps ([summary](processed/summary.json)).
11. **462** rows contain more than one semicolon-separated genre ([summary](processed/summary.json)).
12. The dataset contains **9,659 distinct app names** after cleaning, fewer than its 10,357 records. Names are not guaranteed to be unique identifiers.

The category/type box plot provides an additional multivariate comparison; small subgroup sizes and missing ratings limit interpretation ([figure](figures/06_rating_category_type.png)).

## Engineered features

| Feature | Logic and potential value |
|---|---|
| `update_year` | Year extracted from the last update; compare older and newer records. |
| `update_month` | Update month (1–12); examine seasonality of listing updates. |
| `update_weekday` | Day name of the last update; examine weekly patterns. |
| `days_since_update_at_snapshot` | Days between update and fixed 8 Aug 2018 reference; compares listing recency reproducibly. This date is the maximum update date, not a proven collection date. |
| `log1p_reviews` | Log(1 + review count); reduces the leverage of extreme counts while keeping zeros. |
| `log1p_installs_lower_bound` | Log(1 + install bucket lower bound); makes very different popularity levels easier to compare. |
| `reviews_per_1000_install_lower_bound` | Reviews × 1,000 / install bucket lower bound; a rough comparison only, not a true conversion rate. Left missing when the lower bound is zero. |
| `is_paid` | 1 for paid, 0 for free, missing if type is unknown. |
| `size_not_reported` | 1 if size cannot be parsed, otherwise 0; preserves information about missingness. |
| `genre_count` | Number of semicolon-separated genre labels; approximates genre breadth. |
| `rating_band` | Rating bins ≤3, >3–4, >4–4.5, >4.5–5; preserves missing ratings. |

The script checks ranges and saves each feature's type, missing count and number of distinct non-null values in [`processed/feature_validation.csv`](processed/feature_validation.csv). The new variables enable consistent time, scale, category and missingness comparisons without overwriting the original columns.

## Limitations and leakage

This historical, non-random and possibly duplicate-containing snapshot cannot establish what is true in the current Play Store or whether relationships are causal. Ratings have substantial missingness, installs are coarse lower bounds, and prices may not reflect a user's actual local currency or present price. The review-to-install-lower-bound ratio is not a conversion rate and may exceed a realistic fraction because its denominator is only a lower bound. App categories, genres and version fields can be imperfect. The 8 Aug 2018 reference is a reproducible analytical convention, not proof of when data was collected.

No predictive model is fitted here. If forecasting future outcomes or predicting success at launch, review count, installs, rating and later update dates may be unknown at the prediction point and would leak future information. Define the prediction time, exclude unavailable variables, split data appropriately (often chronologically), and fit any learned preprocessing on training data only.

## Conclusion

The historical data contains many free apps, ratings concentrated toward the upper end, and a strongly skewed review distribution. Cleaning makes malformed rows and missing data explicit; the engineered time, log-scale and category features make comparisons easier while retaining the limitations of bucketed installs and observational data.
