# Exploratory Data Analysis and Data Preparation in Hospitality

Week 1 task for the Data Analytics internship: an end-to-end EDA and data
cleaning exercise on the public **Hotel Booking Demand** dataset
(Antonio, Almeida & Nunes, 2019), covering 119,390 reservations across a
City Hotel and a Resort Hotel.

## Contents
- `01_clean.py` – loads the raw CSV, audits missing values/duplicates/outliers,
  applies documented cleaning decisions, engineers features, writes `hotels_clean.csv`
  and `cleaning_log.txt`.
- `02_eda.py` – computes summary statistics and a correlation matrix, and
  generates all report figures (`figures/fig1_*.png` … `fig7_*.png`) plus
  `insights.json` with headline numbers.
- `figures/` – all charts used in the final report.
- `Hospitality_EDA_Report.docx` – the full written report (see repo root/parent).
- `cleaning_log.txt`, `summary_stats.csv`, `correlation_matrix.csv`, `missing_summary.csv` – supporting outputs referenced in the report.

## Data source
Raw data: TidyTuesday (2020-02-11) redistribution of the Hotel Booking Demand
dataset — https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv

Original citation: Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel
booking demand datasets. *Data in Brief*, 22, 41–49.

## How to run
```bash
pip install pandas numpy matplotlib seaborn
python 01_clean.py   # cleans hotels.csv -> hotels_clean.csv
python 02_eda.py     # produces figures/ and summary stats from hotels_clean.csv
```

## Key findings
- Overall cancellation rate: 37.1% (City Hotel 41.8% vs Resort Hotel 27.8%)
- Cancelled bookings have much longer average lead time (145 days vs 80 days)
- Demand peaks in August; Online Travel Agents are the dominant channel
- Only 3.15% of guests are repeat guests — a loyalty opportunity
