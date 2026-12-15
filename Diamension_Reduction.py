
# ==========================================
# DIMENSIONALITY REDUCTION ASSIGNMENT
# Name: Faiza Dagnew Ali
# ID: 0776/16
# Course: Machine Learning
# Assignment: Dimensionality Reduction
# Example:Ethiopian coffee quality analaysis
# ==========================================

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.neural_network import MLPRegressor


# 2. Create sample coffee data
X, y = make_classification(
    n_samples=300,
    n_features=10,
    n_informative=7,
    n_redundant=2,
    n_classes=3,
    n_clusters_per_class=1,
    random_state=42
)

columns = [
    "Moisture", "Bean_Size", "Bean_Density", "Color_Index",
    "Farm_Altitude", "Rainfall", "Fermentation_Hours",
    "Drying_Days", "Aroma_Score", "Acidity_Score"
]

X = pd.DataFrame(X, columns=columns)

print("Dataset:")
print(X.head())
print("Dataset shape:", X.shape)


# 3. FEATURE SELECTION
# A. Filter Method: SelectKBest
print("\n===== FILTER METHOD =====")
filter_model = SelectKBest(score_func=f_classif, k=5)
X_filter = filter_model.fit_transform(X, y)
print("Selected features:", list(X.columns[filter_model.get_support()]))
print("New shape:", X_filter.shape)


# B. Wrapper Method: Recursive Feature Elimination
print("\n===== WRAPPER METHOD =====")
model = LogisticRegression(max_iter=2000)
wrapper_model = RFE(model, n_features_to_select=5)
X_wrapper = wrapper_model.fit_transform(X, y)
print("Selected features:", list(X.columns[wrapper_model.get_support()]))
print("New shape:", X_wrapper.shape)


# C. Embedded Method: Random Forest Feature Importance
print("\n===== EMBEDDED METHOD =====")
forest_model = RandomForestClassifier(n_estimators=100, random_state=42)
forest_model.fit(X, y)
importance = pd.Series(forest_model.feature_importances_, index=X.columns)
print("Feature importance:")
print(importance.sort_values(ascending=False))
selected = importance.sort_values(ascending=False).head(5).index
X_embedded = X[selected]
print("Selected features:", list(selected))
print("New shape:", X_embedded.shape)


# 4. Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 5. FEATURE EXTRACTION
# A. PCA - Principal Component Analysis
print("\n===== PCA =====")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("First five results:")
print(X_pca[:5])
print("Explained variance ratio:", pca.explained_variance_ratio_)

plt.figure(figsize=(6, 4))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y)
plt.title("PCA - Coffee Quality")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Class")
plt.tight_layout()
plt.savefig("PCA_Result.png")
plt.show()


# B. LDA - Linear Discriminant Analysis
print("\n===== LDA =====")
lda = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)
print("First five results:")
print(X_lda[:5])

plt.figure(figsize=(6, 4))
plt.scatter(X_lda[:, 0], X_lda[:, 1], c=y)
plt.title("LDA - Coffee Quality")
plt.xlabel("Discriminant 1")
plt.ylabel("Discriminant 2")
plt.colorbar(label="Class")
plt.tight_layout()
plt.savefig("LDA_Result.png")
plt.show()


# C. t-SNE
print("\n===== t-SNE =====")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)
print("First five results:")
print(X_tsne[:5])

plt.figure(figsize=(6, 4))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y)
plt.title("t-SNE - Coffee Quality")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")
plt.colorbar(label="Class")
plt.tight_layout()
plt.savefig("TSNE_Result.png")
plt.show()


# D. UMAP
print("\n===== UMAP =====")
try:
    import umap

    umap_model = umap.UMAP(n_components=2, random_state=42)
    X_umap = umap_model.fit_transform(X_scaled)
    print("First five results:")
    print(X_umap[:5])

    plt.figure(figsize=(6, 4))
    plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y)
    plt.title("UMAP - Coffee Quality")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.colorbar(label="Class")
    plt.tight_layout()
    plt.savefig("UMAP_Result.png")
    plt.show()

except ImportError:
    print("UMAP is not installed. Run: pip install umap-learn")


# E. AUTOENCODER
print("\n===== AUTOENCODER =====")
# The middle hidden layer contains 3 neurons (compressed data).
autoencoder = MLPRegressor(
    hidden_layer_sizes=(8, 3, 8),
    max_iter=1000,
    random_state=42
)
autoencoder.fit(X_scaled, X_scaled)

hidden = np.maximum(
    0,
    np.dot(X_scaled, autoencoder.coefs_[0]) + autoencoder.intercepts_[0]
)
X_autoencoder = np.maximum(
    0,
    np.dot(hidden, autoencoder.coefs_[1]) + autoencoder.intercepts_[1]
)

print("First five compressed results:")
print(X_autoencoder[:5])
print("Original shape:", X_scaled.shape)
print("Compressed shape:", X_autoencoder.shape)

plt.figure(figsize=(6, 4))
plt.scatter(X_autoencoder[:, 0], X_autoencoder[:, 1], c=y)
plt.title("Autoencoder - Coffee Quality")
plt.xlabel("Encoded Feature 1")
plt.ylabel("Encoded Feature 2")
plt.colorbar(label="Class")
plt.tight_layout()
plt.savefig("Autoencoder_Result.png")
plt.show()


# F. ICA - Independent Component Analysis
print("\n===== ICA =====")
ica = FastICA(n_components=2, random_state=42, max_iter=2000)
X_ica = ica.fit_transform(X_scaled)
print("First five results:")
print(X_ica[:5])

plt.figure(figsize=(6, 4))
plt.scatter(X_ica[:, 0], X_ica[:, 1], c=y)
plt.title("ICA - Coffee Quality")
plt.xlabel("Independent Component 1")
plt.ylabel("Independent Component 2")
plt.colorbar(label="Class")
plt.tight_layout()
plt.savefig("ICA_Result.png")
plt.show()


# 6. Final output
print("\nDIMENSIONALITY REDUCTION COMPLETED")
print("Check the generated graph files.")
