from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Load Data & Engineer Behavioral/Financial Metrics
data_path = Path(__file__).with_name('ecommerce_sales_data.csv')
if not data_path.is_file():
    raise FileNotFoundError(
        f'Dataset not found: {data_path}. '
        'Place ecommerce_sales_data.csv next to this script.'
    )

df = pd.read_csv(data_path)
df['Profit_Margin'] = df['Profit'] / df['Revenue']
df['Revenue_Per_Unit'] = df['Revenue'] / df['Units_Sold']
df['ROAS'] = df['Revenue'] / df['Ad_Spend']

features = [
    'Units_Sold',
    'Revenue',
    'Profit',
    'Customer_Rating',
    'Ad_Spend',
    'Profit_Margin',
    'ROAS',
]
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Evaluate Candidate Cluster Counts (Elbow & Silhouette Score)
for k in range(2, 7):
  km = KMeans(n_clusters=k, random_state=42, n_init=10)
  labels = km.fit_predict(X_scaled)
  sil = silhouette_score(X_scaled, labels)
  print(f'k={k} -> Inertia: {km.inertia_:.1f}, Silhouette Score: {sil:.4f}')

# 3. Fit K-Means Clustering (k=4) & Label Segments
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Segment'] = kmeans.fit_predict(X_scaled)

segment_labels = {
    0: 'High-Volume Power Buyers',
    1: 'High-Ad-Spend Mid-Tier',
    2: 'Budget / Low-Rating Buyers',
    3: 'Organic VIP / High-ROAS',
}
df['Segment_Name'] = df['Segment'].map(segment_labels)

# 4. Analyze Purchase Patterns, Category & Regional Preferences
segment_summary = (
    df.groupby('Segment_Name')
    .agg(
        Transactions=('Revenue', 'count'),
        Avg_Units=('Units_Sold', 'mean'),
        Avg_Revenue=('Revenue', 'mean'),
        Total_Revenue=('Revenue', 'sum'),
        Avg_Profit=('Profit', 'mean'),
        Total_Profit=('Profit', 'sum'),
        Avg_Margin_Pct=('Profit_Margin', lambda s: s.mean() * 100),
        Avg_Ad_Spend=('Ad_Spend', 'mean'),
        Avg_ROAS=('ROAS', 'mean'),
        Avg_Rating=('Customer_Rating', 'mean'),
    )
    .round(2)
)

print('\n--- Segment Summary ---')
print(segment_summary.to_string())

print('\n--- Category Mix (%) by Segment ---')
cat_mix = (pd.crosstab(df['Segment_Name'], df['Category'], normalize='index') * 100).round(1)
print(cat_mix.to_string())

print('\n--- Regional Mix (%) by Segment ---')
reg_mix = (pd.crosstab(df['Segment_Name'], df['Region'], normalize='index') * 100).round(1)
print(reg_mix.to_string())

# 5. Visualize Segments & Key Characteristics
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
df['PC1'] = coords[:, 0]
df['PC2'] = coords[:, 1]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    'E-Commerce Sales Segmentation & Purchase Pattern Analysis',
    fontsize=15,
    fontweight='bold',
    y=0.98,
)

palette = {
    'High-Volume Power Buyers': '#1e3a5f',
    'High-Ad-Spend Mid-Tier': '#e07a5f',
    'Budget / Low-Rating Buyers': '#e9a825',
    'Organic VIP / High-ROAS': '#2a9d8f',
}

sns.scatterplot(
    data=df,
    x='PC1',
    y='PC2',
    hue='Segment_Name',
    palette=palette,
    alpha=0.75,
    s=45,
    ax=axes[0, 0],
)
axes[0, 0].set_title(
    f'PCA Cluster Projection ({sum(pca.explained_variance_ratio_)*100:.1f}%'
    ' Variance)'
)

seg_rev = (
    df.groupby('Segment_Name')[['Revenue', 'Profit']]
    .mean()
    .sort_values('Revenue', ascending=True)
)
seg_rev.plot(kind='barh', color=['#1e3a5f', '#e07a5f'], ax=axes[0, 1])
axes[0, 1].set_title('Average Revenue & Profit per Transaction')
axes[0, 1].set_xlabel('Amount ($)')

cat_mix.plot(kind='bar', stacked=True, colormap='Set2', ax=axes[1, 0])
axes[1, 0].set_title('Category Preference (%) by Segment')
axes[1, 0].set_ylabel('Share of Transactions (%)')
axes[1, 0].tick_params(axis='x', rotation=15)
axes[1, 0].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)

reg_mix.plot(kind='bar', stacked=False, colormap='viridis', ax=axes[1, 1])
axes[1, 1].set_title('Regional Distribution (%) by Segment')
axes[1, 1].set_ylabel('Share of Transactions (%)')
axes[1, 1].tick_params(axis='x', rotation=15)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('customer_segmentation.png', dpi=150, bbox_inches='tight')
plt.show()

