import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.0)
PALETTE = ["#2C6E91", "#E8873A", "#4E9A51", "#B23A48", "#7B5EA7"]
sns.set_palette(PALETTE)

df = pd.read_csv('hotels_clean.csv', parse_dates=['reservation_status_date', 'arrival_date'])

# ---------------- Summary statistics ----------------
numeric_cols = ['lead_time', 'adr', 'total_nights', 'total_guests', 'revenue',
                 'booking_changes', 'days_in_waiting_list', 'total_of_special_requests']
summary = df[numeric_cols].describe().T
summary.to_csv('summary_stats.csv')
print(summary)

cancel_rate = df['is_canceled'].mean() * 100
print(f"\nOverall cancellation rate: {cancel_rate:.2f}%")

cancel_by_hotel = df.groupby('hotel')['is_canceled'].mean() * 100
print("\nCancellation rate by hotel:\n", cancel_by_hotel)

# correlation matrix
corr_cols = ['is_canceled', 'lead_time', 'adr', 'total_nights', 'total_guests',
             'previous_cancellations', 'booking_changes', 'total_of_special_requests',
             'required_car_parking_spaces', 'days_in_waiting_list']
corr = df[corr_cols].corr()
corr.to_csv('correlation_matrix.csv')

# ============ FIGURE 1: Bookings & cancellations by hotel type ============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
hotel_counts = df['hotel'].value_counts()
axes[0].bar(hotel_counts.index, hotel_counts.values, color=PALETTE[:2])
axes[0].set_title('Total Bookings by Hotel Type')
axes[0].set_ylabel('Number of Bookings')
for i, v in enumerate(hotel_counts.values):
    axes[0].text(i, v + 500, f'{v:,}', ha='center')

cancel_by_hotel.plot(kind='bar', ax=axes[1], color=PALETTE[2:4])
axes[1].set_title('Cancellation Rate by Hotel Type')
axes[1].set_ylabel('Cancellation Rate (%)')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
for i, v in enumerate(cancel_by_hotel.values):
    axes[1].text(i, v + 0.5, f'{v:.1f}%', ha='center')
plt.tight_layout()
plt.savefig('fig1_bookings_cancellations.png', dpi=150)
plt.close()

# ============ FIGURE 2: ADR distribution (histogram + boxplot by hotel) ============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df['adr'], bins=60, color=PALETTE[0], edgecolor='white')
axes[0].set_title('Distribution of Average Daily Rate (ADR)')
axes[0].set_xlabel('ADR (EUR)')
axes[0].set_ylabel('Frequency')

sns.boxplot(data=df, x='hotel', y='adr', ax=axes[1], palette=PALETTE[:2])
axes[1].set_title('ADR by Hotel Type (Boxplot)')
axes[1].set_xlabel('')
axes[1].set_ylabel('ADR (EUR)')
plt.tight_layout()
plt.savefig('fig2_adr_distribution.png', dpi=150)
plt.close()

# ============ FIGURE 3: Monthly booking volume & seasonality ============
month_order = ['January','February','March','April','May','June','July','August','September','October','November','December']
monthly = df.groupby(['arrival_date_month', 'hotel']).size().unstack(fill_value=0)
monthly = monthly.reindex(month_order)
fig, ax = plt.subplots(figsize=(12, 5))
monthly.plot(kind='line', marker='o', ax=ax, color=PALETTE[:2])
ax.set_title('Monthly Arrival Volume by Hotel Type (Seasonality)')
ax.set_ylabel('Number of Bookings')
ax.set_xlabel('Arrival Month')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('fig3_seasonality.png', dpi=150)
plt.close()

# ============ FIGURE 4: Correlation heatmap ============
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, square=True,
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Matrix: Key Booking Variables')
plt.tight_layout()
plt.savefig('fig4_correlation_heatmap.png', dpi=150)
plt.close()

# ============ FIGURE 5: Lead time vs cancellation (scatter/relationship) ============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x='is_canceled', y='lead_time', ax=axes[0], palette=[PALETTE[2], PALETTE[3]])
axes[0].set_xticklabels(['Not Canceled', 'Canceled'])
axes[0].set_title('Lead Time vs Cancellation')
axes[0].set_ylabel('Lead Time (days)')
axes[0].set_xlabel('')

sample = df.sample(min(5000, len(df)), random_state=42)
axes[1].scatter(sample['lead_time'], sample['adr'], alpha=0.2, s=10, color=PALETTE[4])
axes[1].set_title('Lead Time vs ADR (sampled)')
axes[1].set_xlabel('Lead Time (days)')
axes[1].set_ylabel('ADR (EUR)')
plt.tight_layout()
plt.savefig('fig5_leadtime_relationships.png', dpi=150)
plt.close()

# ============ FIGURE 6: Market segment & customer type distribution ============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
seg_counts = df['market_segment'].value_counts()
axes[0].barh(seg_counts.index[::-1], seg_counts.values[::-1], color=PALETTE[0])
axes[0].set_title('Bookings by Market Segment')
axes[0].set_xlabel('Number of Bookings')

deposit_cancel = df.groupby('deposit_type')['is_canceled'].mean() * 100
axes[1].bar(deposit_cancel.index, deposit_cancel.values, color=PALETTE[1])
axes[1].set_title('Cancellation Rate by Deposit Type')
axes[1].set_ylabel('Cancellation Rate (%)')
for i, v in enumerate(deposit_cancel.values):
    axes[1].text(i, v + 1, f'{v:.1f}%', ha='center')
plt.tight_layout()
plt.savefig('fig6_segments_deposit.png', dpi=150)
plt.close()

# ============ FIGURE 7: Total nights & family distribution ============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df[df['total_nights'] <= 15]['total_nights'], bins=15, color=PALETTE[2], edgecolor='white')
axes[0].set_title('Distribution of Length of Stay (Total Nights)')
axes[0].set_xlabel('Total Nights')
axes[0].set_ylabel('Frequency')

family_counts = df['is_family'].value_counts().rename({0: 'Without Children', 1: 'With Children/Babies'})
axes[1].pie(family_counts.values, labels=family_counts.index, autopct='%1.1f%%',
            colors=[PALETTE[0], PALETTE[3]], startangle=90)
axes[1].set_title('Bookings With vs Without Children')
plt.tight_layout()
plt.savefig('fig7_stay_family.png', dpi=150)
plt.close()

print("\nAll figures saved.")

# ---------------- Key insight numbers for report ----------------
insights = {}
insights['cancel_rate_overall'] = round(cancel_rate, 2)
insights['cancel_rate_city'] = round(cancel_by_hotel.get('City Hotel', np.nan), 2)
insights['cancel_rate_resort'] = round(cancel_by_hotel.get('Resort Hotel', np.nan), 2)
insights['avg_adr'] = round(df['adr'].mean(), 2)
insights['avg_lead_time'] = round(df['lead_time'].mean(), 1)
insights['avg_lead_time_canceled'] = round(df[df['is_canceled']==1]['lead_time'].mean(), 1)
insights['avg_lead_time_not_canceled'] = round(df[df['is_canceled']==0]['lead_time'].mean(), 1)
insights['pct_no_deposit_cancel'] = round(deposit_cancel.get('No Deposit', np.nan), 2)
insights['pct_non_refund_cancel'] = round(deposit_cancel.get('Non Refund', np.nan), 2)
insights['busiest_month'] = monthly.sum(axis=1).idxmax()
insights['top_market_segment'] = seg_counts.idxmax()
insights['pct_family_bookings'] = round(df['is_family'].mean()*100, 2)
insights['top_country'] = df['country'].value_counts().idxmax()
insights['repeat_guest_pct'] = round(df['is_repeated_guest'].mean()*100, 2)
insights['corr_leadtime_cancel'] = round(corr.loc['lead_time','is_canceled'], 3)
insights['corr_specialreq_cancel'] = round(corr.loc['total_of_special_requests','is_canceled'], 3)

import json
with open('insights.json', 'w') as f:
    json.dump(insights, f, indent=2)
print(json.dumps(insights, indent=2))
