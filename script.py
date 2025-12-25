# IMPORT LIBRARIES
from ucimlrepo import fetch_ucirepo
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import numpy as np


# FETCH HEART DISEASE DATASET
heart_disease = fetch_ucirepo(id=45)  
X = heart_disease.data.features        
y = heart_disease.data.targets  

print("Feature shape:", X.shape)
print(X.head())


# PRE-PROCESSING
X_clean = X.dropna()
y_clean = y.loc[X_clean.index] 

ordinal_cols = ['slope', 'thal']

nominal_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'ca']

numerical_cols = [col for col in X_clean.columns if col not in nominal_cols + ordinal_cols]


numerical_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])


nominal_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])


ordinal_transformer = Pipeline(steps=[
    ('ordinal', OrdinalEncoder())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('nom', nominal_transformer, nominal_cols),
        ('ord', ordinal_transformer, ordinal_cols)
    ]
)


X_processed = preprocessor.fit_transform(X_clean)
print("Processed feature shape:", X_processed.shape)


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_processed)


# K-MEANS CLUSTERING
sse = []
K_range = range(1, 11) 

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_processed)
    sse.append(km.inertia_)

plt.figure(figsize=(7,5))
plt.plot(K_range, sse, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("SSE")
plt.title("Elbow Plot for K-Means")
plt.show()

kmeans = KMeans(n_clusters=2, random_state=42)
labels_kmeans = kmeans.fit_predict(X_processed)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels_kmeans, cmap='viridis', alpha=0.7)
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("K-Means Clustering (k=2) on Heart Disease Dataset")
plt.show()


# HIERARCHICAL CLUSTERING
hier = AgglomerativeClustering(n_clusters=3)
labels_hier = hier.fit_predict(X_processed)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels_hier, cmap='plasma')
plt.title("Hierarchical Clustering")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()


# DBSCAN
eps_values = np.arange(0.5, 5.0, 0.3)        
min_samples_values = range(3, 15)  

results = np.zeros((len(eps_values), len(min_samples_values)))

for i, eps in enumerate(eps_values):
    for j, ms in enumerate(min_samples_values):
        db = DBSCAN(eps=eps, min_samples=ms)
        labels = db.fit_predict(X_processed)
        mask = labels != -1
        if len(np.unique(labels[mask])) > 1:
            sil = silhouette_score(X_processed[mask], labels[mask])
        else:
            sil = -1
        results[i, j] = sil

plt.figure(figsize=(12, 6))
plt.imshow(results, cmap='viridis', 
           extent=[min(min_samples_values), max(min_samples_values), 
                   eps_values[-1], eps_values[0]],
           aspect='auto')
plt.colorbar(label="Silhouette Score")
plt.xlabel("min_samples")
plt.ylabel("eps")
plt.title("DBSCAN Parameter Tuning (Silhouette Score Heatmap)")
plt.show()

max_idx = np.unravel_index(np.argmax(results), results.shape)
best_eps = eps_values[max_idx[0]]
best_min_samples = min_samples_values[max_idx[1]]
best_silhouette = results[max_idx]

print("Best eps:", best_eps)
print("Best min_samples:", best_min_samples)
print("Best silhouette score:", best_silhouette)

dbscan = DBSCAN(eps=2, min_samples=13)
labels_dbscan = dbscan.fit_predict(X_processed)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels_dbscan, cmap='coolwarm')
plt.title("DBSCAN Clustering")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

