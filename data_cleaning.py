"""
UAC Data Cleaning & Exploratory Data Analysis
---------------------------------------------
Loads the raw UAC CSV, cleans/validates it, produces EDA plots and
summaries, and exports a calendar-complete daily CSV for the Streamlit
dashboard (with an `is_interpolated` flag preserving ground truth).

Run:  python uac_eda.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")
OUT = Path("uac_eda_outputs"); OUT.mkdir(exist_ok=True)
DATA_PATH = Path("data.csv")

COLUMN_MAPPING = {
    "Date":                                            "date",
    "Children apprehended and placed in CBP custody*": "cbp_intake",
    "Children in CBP custody":                          "cbp_custody",
    "Children transferred out of CBP custody":          "cbp_transfers",
    "Children in HHS Care":                             "hhs_care",
    "Children discharged from HHS Care":                "hhs_discharges",
}
REVERSE_MAPPING = {v: k for k, v in COLUMN_MAPPING.items()}
NUMERIC = ["cbp_intake", "cbp_custody", "cbp_transfers", "hhs_care", "hhs_discharges"]

# ============================================================
# 1. LOAD
# ============================================================
raw = pd.read_csv(DATA_PATH)
print("Original shape:", raw.shape)
print(raw.head())

# ============================================================
# 2. CLEAN
# ============================================================
df = raw.rename(columns=COLUMN_MAPPING).copy()
missing_cols = [c for c in ["date"] + NUMERIC if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")
df = df[["date"] + NUMERIC].copy()

rows_before = len(df)
df = df.dropna(how="all").copy()
blank_rows_removed = rows_before - len(df)

df["date"] = pd.to_datetime(
    df["date"].astype("string").str.strip(),
    format="%B %d, %Y", errors="coerce",
)
invalid_dates = int(df["date"].isna().sum())
df = df.dropna(subset=["date"]).copy()

for col in NUMERIC:
    df[col] = pd.to_numeric(
        df[col].astype("string").str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

no_metrics = int(df[NUMERIC].isna().all(axis=1).sum())
df = df.dropna(subset=NUMERIC, how="all").copy()

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates found. Review them.")

df = df.sort_values("date").reset_index(drop=True)

# ============================================================
# 3. DATA QUALITY REPORT
# ============================================================
calendar_days   = (df["date"].max() - df["date"].min()).days + 1
observed_days   = df["date"].nunique()
missing_cal_days = calendar_days - observed_days

quality = pd.DataFrame({
    "check": [
        "Original rows", "Blank rows removed", "Invalid dates removed",
        "Rows with all metrics missing removed", "Valid observations",
        "Calendar days", "Missing calendar dates", "Calendar coverage percent",
    ],
    "result": [
        len(raw), blank_rows_removed, invalid_dates, no_metrics, len(df),
        calendar_days, missing_cal_days,
        round(observed_days / calendar_days * 100, 2),
    ],
})
print("\nDATA QUALITY\n", quality.to_string(index=False))
print("\nMissing by column:\n", df[NUMERIC].isna().sum())
print("\nNegative counts by column:\n", (df[NUMERIC] < 0).sum())

# ============================================================
# 4. OUTLIER REVIEW (flag only)
# ============================================================
outlier_rows = []
for col in NUMERIC:
    q1, q3 = df[col].quantile([.25, .75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_rows.append({
        "column": col, "q1": q1, "q3": q3, "iqr": iqr,
        "lower_bound": lower, "upper_bound": upper,
        "flagged_count": int(((df[col] < lower) | (df[col] > upper)).sum()),
    })
print("\nIQR OUTLIER REVIEW\n", pd.DataFrame(outlier_rows).to_string(index=False))

# ============================================================
# 5. FEATURE ENGINEERING (only what is used downstream)
# ============================================================
df["total_system_load"] = df["cbp_custody"] + df["hhs_care"]
df["net_hhs_flow"]      = df["cbp_transfers"] - df["hhs_discharges"]
df["year"]              = df["date"].dt.year

# ============================================================
# 6. CALENDAR-INDEXED DAILY FRAME (gaps preserved)
# ============================================================
calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
daily = df.set_index("date").reindex(calendar).rename_axis("date")
daily["is_interpolated"]   = daily[NUMERIC].isna().any(axis=1)
daily["reported"]          = ~daily["is_interpolated"]
daily["total_system_load"] = daily["cbp_custody"] + daily["hhs_care"]
daily["net_hhs_flow"]      = daily["cbp_transfers"] - daily["hhs_discharges"]
daily["rolling_7d_load"]   = daily["total_system_load"].rolling("7D",  min_periods=1).mean()
daily["rolling_14d_load"]  = daily["total_system_load"].rolling("14D", min_periods=1).mean()

# ============================================================
# 7. UNIVARIATE EDA
# ============================================================
print("\nDESCRIPTIVE STATISTICS\n",
      df[NUMERIC + ["total_system_load", "net_hhs_flow"]].describe().T)

df[NUMERIC + ["total_system_load"]].hist(bins=30, figsize=(15, 10), edgecolor="black")
plt.suptitle("Distribution of UAC Operational Metrics")
plt.tight_layout(); plt.savefig(OUT / "01_histograms.png", dpi=150); plt.close()

melted = df[NUMERIC + ["total_system_load"]].melt(var_name="metric", value_name="children")
plt.figure(figsize=(13, 6))
sns.boxplot(data=melted, x="metric", y="children")
plt.xticks(rotation=35, ha="right")
plt.title("Boxplot and Outlier Review")
plt.tight_layout(); plt.savefig(OUT / "02_boxplots.png", dpi=150); plt.close()

# ============================================================
# 8. TIME-SERIES EDA
# ============================================================
plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["total_system_load"], label="Observed total system load")
plt.title("Total System Load Over Time"); plt.xlabel("Date"); plt.ylabel("Children")
plt.legend(); plt.tight_layout(); plt.savefig(OUT / "03_total_load.png", dpi=150); plt.close()

plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["cbp_custody"], label="CBP custody")
plt.plot(df["date"], df["hhs_care"],    label="HHS care")
plt.title("CBP Custody vs HHS Care"); plt.xlabel("Date"); plt.ylabel("Children")
plt.legend(); plt.tight_layout(); plt.savefig(OUT / "04_cbp_hhs.png", dpi=150); plt.close()

plt.figure(figsize=(14, 6))
plt.plot(daily.index, daily["total_system_load"], alpha=.35, label="Observed records")
plt.plot(daily.index, daily["rolling_7d_load"],  label="7-calendar-day mean")
plt.plot(daily.index, daily["rolling_14d_load"], label="14-calendar-day mean")
plt.title("System Load with Rolling Averages")
plt.xlabel("Date"); plt.ylabel("Children"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "05_rolling_load.png", dpi=150); plt.close()

# ============================================================
# 9. FLOW ANALYSIS
# ============================================================
plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["cbp_intake"],    label="CBP intake")
plt.plot(df["date"], df["cbp_transfers"], label="Transfers to HHS")
plt.title("CBP Intake vs Transfers")
plt.xlabel("Date"); plt.ylabel("Children per reported observation")
plt.legend(); plt.tight_layout(); plt.savefig(OUT / "06_intake_transfers.png", dpi=150); plt.close()

plt.figure(figsize=(14, 6))
plt.bar(df["date"], df["net_hhs_flow"])
plt.axhline(0, color="black")
plt.title("Net HHS Flow: Transfers minus Discharges")
plt.xlabel("Date"); plt.ylabel("Children per reported observation")
plt.tight_layout(); plt.savefig(OUT / "07_net_hhs_flow.png", dpi=150); plt.close()

# ============================================================
# 10. MONTHLY & YEARLY SUMMARIES
# ============================================================
monthly = (df.set_index("date").resample("MS").agg(
    observations=("total_system_load", "count"),
    avg_total_load=("total_system_load", "mean"),
    peak_total_load=("total_system_load", "max"),
    avg_cbp_custody=("cbp_custody", "mean"),
    avg_hhs_care=("hhs_care", "mean"),
    avg_intake=("cbp_intake", "mean"),
    avg_transfers=("cbp_transfers", "mean"),
    avg_discharges=("hhs_discharges", "mean"),
    avg_net_hhs_flow=("net_hhs_flow", "mean"),
).reset_index())

yearly = df.groupby("year").agg(
    observations=("date", "count"),
    avg_total_load=("total_system_load", "mean"),
    median_total_load=("total_system_load", "median"),
    peak_total_load=("total_system_load", "max"),
    avg_cbp_custody=("cbp_custody", "mean"),
    avg_hhs_care=("hhs_care", "mean"),
    avg_intake=("cbp_intake", "mean"),
    avg_transfers=("cbp_transfers", "mean"),
    avg_discharges=("hhs_discharges", "mean"),
    avg_net_hhs_flow=("net_hhs_flow", "mean"),
).reset_index()

print("\nMONTHLY SUMMARY\n", monthly.to_string(index=False))
print("\nYEARLY SUMMARY\n",  yearly.to_string(index=False))

plt.figure(figsize=(12, 6))
sns.lineplot(data=monthly, x="date", y="avg_total_load", marker="o")
plt.title("Monthly Average Total System Load")
plt.ylabel("Average children on observed dates")
plt.tight_layout(); plt.savefig(OUT / "08_monthly_load.png", dpi=150); plt.close()

plt.figure(figsize=(10, 6))
plt.bar(yearly["year"].astype(str), yearly["avg_total_load"])
plt.title("Yearly Average Total System Load")
plt.tight_layout(); plt.savefig(OUT / "09_yearly_load.png", dpi=150); plt.close()

# ============================================================
# 11. CORRELATION
# ============================================================
corr = df[NUMERIC + ["total_system_load", "net_hhs_flow"]].corr()
print("\nCORRELATION MATRIX\n", corr.round(3))
plt.figure(figsize=(11, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout(); plt.savefig(OUT / "10_correlation.png", dpi=150); plt.close()

# ============================================================
# 12. STOCK-FLOW RECONCILIATION (consecutive reporting days only)
# ============================================================
consecutive   = df["date"].diff().dt.days.eq(1)
cbp_expected  = df["cbp_custody"].shift(1) + df["cbp_intake"]  - df["cbp_transfers"]
hhs_expected  = df["hhs_care"].shift(1)    + df["cbp_transfers"] - df["hhs_discharges"]
cbp_res       = (df["cbp_custody"] - cbp_expected).where(consecutive)
hhs_res       = (df["hhs_care"]   - hhs_expected).where(consecutive)
print(f"CBP residual MAE: {cbp_res.abs().mean():.2f}")
print(f"HHS residual MAE: {hhs_res.abs().mean():.2f}")

# ============================================================
# 13. AUTOMATED INSIGHTS
# ============================================================
peak      = df.loc[df["total_system_load"].idxmax()]
low       = df.loc[df["total_system_load"].idxmin()]
hhs_share = (df["hhs_care"] / df["total_system_load"]).mean() * 100
p90       = df["total_system_load"].quantile(.90)
p95       = df["total_system_load"].quantile(.95)

print("\nKEY EDA INSIGHTS:")
print(f"Peak total load: {peak['total_system_load']:,.0f} on {peak['date']:%d %B %Y}")
print(f"Lowest total load: {low['total_system_load']:,.0f} on {low['date']:%d %B %Y}")
print(f"Average HHS share of total load: {hhs_share:.1f}%")
print(f"90th percentile load: {p90:,.0f}")
print(f"95th percentile load: {p95:,.0f}")
print(f"Calendar coverage: {observed_days / calendar_days * 100:.1f}%")

# ============================================================
# 14. EXPORT — CALENDAR-COMPLETE CSV FOR STREAMLIT
# ============================================================
export_daily = daily.copy()
export_daily[NUMERIC] = export_daily[NUMERIC].interpolate(
    method="time", limit_direction="both"
)

final_df = (
    export_daily.reset_index()[[
        "date", "cbp_intake", "cbp_custody", "cbp_transfers",
        "hhs_care", "hhs_discharges", "is_interpolated",
    ]]
    .copy()
)
final_df["is_interpolated"] = final_df["is_interpolated"].astype(int)  # 0/1 for CSV
final_df = final_df.rename(columns=REVERSE_MAPPING)
final_df["Date"] = final_df["Date"].dt.strftime("%B %d, %Y")

final_file = OUT / "uac_cleaned_for_streamlit.csv"
final_df.to_csv(final_file, index=False)

print("\n" + "=" * 60)
print("FINAL CLEANED DATASET")
print("=" * 60)
print("Rows:", len(final_df))
print("Columns:", list(final_df.columns))
print("Interpolated rows:", int(final_df["is_interpolated"].sum()))
print("Null values:", int(final_df.isna().sum().sum()))
print("Saved to:", final_file.resolve())