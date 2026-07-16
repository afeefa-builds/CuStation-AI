import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# --- Load and clean data ---
df = pd.read_csv('customer_segmentation.csv')
df.dropna(subset=['Income'], inplace=True)

df.drop(columns=['ID', 'Year_Birth', 'Marital_Status', 'Dt_Customer', 'Education'], inplace=True)

# Z_CostContact and Z_Revenue are constant in the standard version of this dataset —
# check before dropping; if they vary in yours, remove this block.
for col in ['Z_CostContact', 'Z_Revenue']:
    if col in df.columns and df[col].nunique() <= 1:
        df.drop(columns=col, inplace=True)
        print(f"Dropped constant column: {col}")

FEATURE_COLUMNS = [
    'Income', 'Kidhome', 'Teenhome', 'Recency', 'MntWines', 'MntFruits',
    'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds',
    'NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases',
    'NumStorePurchases', 'NumWebVisitsMonth', 'Complain', 'Response'
]
# Only keep columns that actually survived the constant-check above
FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c in df.columns]

X = df[FEATURE_COLUMNS]
X_train, X_test = train_test_split(X, test_size=0.2, random_state=20)

# --- Scale ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Fit KMeans ---
kmeans_model = KMeans(n_clusters=3, random_state=20, n_init="auto")
kmeans_model.fit(X_train_scaled)

train_clusters = kmeans_model.labels_
test_clusters = kmeans_model.predict(X_test_scaled)

# --- Fit PCA for 2D visualization (used by the app to plot new customers) ---
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)

# --- Cluster profiles: inspect these to decide on meaningful names ---
profile_df = X_train.copy()
profile_df['Cluster'] = train_clusters
print("\nCluster averages (use this to name each segment):")
print(profile_df.groupby('Cluster').mean().round(1).T)

print("\nCluster sizes:")
print(profile_df['Cluster'].value_counts().sort_index())

# --- Save everything the app will need ---
joblib.dump(kmeans_model, 'kmeans_model3.pkl')
joblib.dump(scaler, 'scaler3.pkl')
joblib.dump(pca, 'pca3.pkl')
joblib.dump(FEATURE_COLUMNS, 'feature_columns3.pkl')
joblib.dump(X_train_pca, 'train_pca_points3.pkl')   # existing customers' 2D positions, for the scatter plot
joblib.dump(train_clusters, 'train_cluster_labels3.pkl')  # which cluster each existing point belongs to

print("\nModel, scaler, PCA, and supporting data saved successfully.")