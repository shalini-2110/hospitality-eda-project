import pandas as pd
import numpy as np

pd.set_option('display.max_columns', 40)
pd.set_option('display.width', 160)

df = pd.read_csv('hotels.csv')
print("RAW SHAPE:", df.shape)
print("\nDTYPES:\n", df.dtypes)

report_lines = []
report_lines.append(f"Raw dataset shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

# ---- 1. Missing values audit ----
na_counts = df.isna().sum()
na_pct = (na_counts / len(df) * 100).round(2)
missing_summary = pd.DataFrame({'missing_count': na_counts, 'missing_pct': na_pct})
missing_summary = missing_summary[missing_summary.missing_count > 0].sort_values('missing_count', ascending=False)
print("\nMISSING VALUES:\n", missing_summary)
missing_summary.to_csv('missing_summary.csv')

# ---- 2. Duplicate rows ----
dupes = df.duplicated().sum()
print("\nDuplicate rows:", dupes)
report_lines.append(
    f"Duplicate rows found (fully identical across all 32 fields): {dupes}\n"
    "Decision: NOT removed. The dataset has no booking-ID field, and with many low-cardinality "
    "categorical columns, distinct guests can legitimately generate identical rows (e.g. two separate "
    "2-adult, no-child, BB-meal, Direct-channel bookings for the same arrival week). Blindly dropping "
    "these would risk deleting genuine bookings and understating occupancy/demand. This is documented "
    "as a known limitation of the source data rather than corrected.\n"
)

# ---- 3. Cleaning decisions ----
df_clean = df.copy()

# company: >90% missing -> drop column (not useful, mostly NULL = individual guest)
if 'company' in df_clean.columns:
    df_clean.drop(columns=['company'], inplace=True)

# agent: numeric ID with many NaN -> NaN means booking not made via agent -> fill with 0
df_clean['agent'] = pd.to_numeric(df_clean['agent'], errors='coerce').fillna(0)

# country: fill missing with 'Unknown'
df_clean['country'] = df_clean['country'].fillna('Unknown')

# children: small number missing numeric -> fill with 0 (median/mode is 0)
df_clean['children'] = df_clean['children'].fillna(0)

# ---- 4. Fix data types ----
df_clean['children'] = df_clean['children'].astype(int)
df_clean['agent'] = df_clean['agent'].astype(int)

# reservation_status_date -> datetime
df_clean['reservation_status_date'] = pd.to_datetime(df_clean['reservation_status_date'], errors='coerce')

# Build a proper arrival_date from year/month/day
month_map = {m: i for i, m in enumerate(
    ['January','February','March','April','May','June','July','August','September','October','November','December'], start=1)}
df_clean['arrival_date_month_num'] = df_clean['arrival_date_month'].map(month_map)
df_clean['arrival_date'] = pd.to_datetime(dict(
    year=df_clean['arrival_date_year'],
    month=df_clean['arrival_date_month_num'],
    day=df_clean['arrival_date_day_of_month']
), errors='coerce')

# ---- 5. Logical inconsistencies ----
# Rows where adults=0, children=0, babies=0 (no guests) -> data error
zero_guests = ((df_clean['adults'] == 0) & (df_clean['children'] == 0) & (df_clean['babies'] == 0)).sum()
print("\nRows with zero total guests:", zero_guests)
report_lines.append(f"Rows with zero total guests (data error, removed): {zero_guests}\n")
df_clean = df_clean[~((df_clean['adults'] == 0) & (df_clean['children'] == 0) & (df_clean['babies'] == 0))]

# Rows where total nights (weekend+week) = 0 -> keep but flag (day-use type bookings possible), not removed
zero_nights = ((df_clean['stays_in_weekend_nights'] == 0) & (df_clean['stays_in_week_nights'] == 0)).sum()
print("Rows with zero total nights:", zero_nights)
report_lines.append(f"Rows with zero total nights (kept, flagged as possible day-use bookings): {zero_nights}\n")

# ---- 6. Outlier detection: ADR (Average Daily Rate) ----
print("\nADR stats before cleaning:\n", df_clean['adr'].describe())
# Negative ADR is impossible -> remove
neg_adr = (df_clean['adr'] < 0).sum()
df_clean = df_clean[df_clean['adr'] >= 0]
# Extreme ADR outlier (known data issue in this dataset: one record has adr=5400)
extreme_adr = (df_clean['adr'] > 1000).sum()
print("Negative ADR rows removed:", neg_adr, "| Extreme ADR (>1000) rows removed:", extreme_adr)
report_lines.append(f"Negative ADR rows removed: {neg_adr}\n")
report_lines.append(f"Extreme ADR outlier rows (>1000, likely data-entry error) removed: {extreme_adr}\n")
df_clean = df_clean[df_clean['adr'] <= 1000]

# lead_time outliers via IQR (kept but noted, since long lead times are plausible in hospitality)
Q1, Q3 = df_clean['lead_time'].quantile([0.25, 0.75])
IQR = Q3 - Q1
upper = Q3 + 1.5 * IQR
lead_outliers = (df_clean['lead_time'] > upper).sum()
print(f"\nLead time IQR upper bound: {upper:.1f}, outlier rows beyond bound: {lead_outliers} (kept - plausible early bookings)")
report_lines.append(f"Lead-time outliers beyond IQR upper bound ({upper:.1f} days): {lead_outliers} rows - retained as plausible far-advance bookings.\n")

# ---- 7. Standardize categorical text ----
for col in ['hotel', 'meal', 'market_segment', 'distribution_channel', 'deposit_type', 'customer_type', 'reservation_status']:
    df_clean[col] = df_clean[col].astype(str).str.strip().str.title()

# meal 'Undefined' / 'Sc' both mean no meal package in original docs -> standardize
df_clean['meal'] = df_clean['meal'].replace({'Undefined': 'No Meal Package', 'Sc': 'No Meal Package'})

# ---- 8. Derived / engineered features for EDA ----
df_clean['total_nights'] = df_clean['stays_in_weekend_nights'] + df_clean['stays_in_week_nights']
df_clean['total_guests'] = df_clean['adults'] + df_clean['children'] + df_clean['babies']
df_clean['revenue'] = df_clean['adr'] * df_clean['total_nights']
df_clean['is_family'] = ((df_clean['children'] > 0) | (df_clean['babies'] > 0)).astype(int)

print("\nCLEAN SHAPE:", df_clean.shape)
report_lines.append(f"\nFinal cleaned dataset shape: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns\n")

df_clean.to_csv('hotels_clean.csv', index=False)

with open('cleaning_log.txt', 'w') as f:
    f.writelines(report_lines)

print("\n--- Cleaning complete. Saved hotels_clean.csv and cleaning_log.txt ---")
