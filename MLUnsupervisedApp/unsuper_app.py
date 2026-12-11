# I used Generative AI in assistance with the coding portion of the portfolio, but all written parts (such as the ReadMe) are my own work and did not use Generative AI.
# imports all of the needed libraries for this portfolio update

#Part 1: Uploading Libraries
import pandas as pd      
import numpy as np     
import seaborn as sns          
import matplotlib.pyplot as plt  
import streamlit as st
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


#Part 2: Uploading Dataset

# Lets the user use pre-loaded dataset or upload one of their choosing 
st.title ("Unsupervised Machine Learning Application")
st.sidebar.header("Choosing the Data")
selection = st.sidebar.radio("Choose a data source:", ["Sample Dataset (Red Wine Quality)", "Upload CSV"])

# lets user use "tips" dataset or upload their own
if selection == "Sample Dataset (Red Wine Quality)":
    wine= fetch_openml(data_id=40691, as_frame=True, parser="auto")
    df = wine.frame
else:
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload a CSV file in the sidebar or select the Sample Dataset.")
        st.stop()

# provides preview of the dataset
st.subheader("Preview of Data")
st.dataframe(df.head())



# Part 3. Features and Scaling
st.sidebar.header("Features and Scaling")
nominal_cols = ["class(target)"]

for col in nominal_cols:
    if col in df.columns:
        df[col] = df[col].astype("category").cat.codes

num_cols = df.select_dtypes(include="number").columns.tolist()


feature_cols = st.sidebar.multiselect(
    "Select these features to include:",
    options = df.columns.tolist(),
    default=num_cols 
)
 
if len(feature_cols) < 2:
    st.warning("Choose at least 2 features from this sidebar!")
    st.stop()


features_df = df[feature_cols].select_dtypes(include="number").dropna().copy()


#scaling the data
scaling = st.sidebar.checkbox("Standardize features (StandardScaler)", value=True)
if scaling:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df)
else:
    X_scaled = features_df.values                              

# Reduces the data to 2 dimensions for visualization using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


#Part 4: K-Means Clustering

st.header("K-Means Clustering")
st.sidebar.header("K-Means Settings")
k = st.sidebar.slider("K-Means: Number of clusters (k)", min_value=2, max_value=10, value=3)

#kmeans
kmeans = KMeans(n_clusters=k, random_state=42, n_init = 10)
clusters = kmeans.fit_predict(X_scaled)


#silhouette score
ks = range(2, 11)  # starting from 2 clusters to 10 clusters
silhouette_scores = []  # Silhouette scores for each k

# Loop over the range of k values
for k_val in ks:
    km = KMeans(n_clusters=k_val, random_state=42, n_init = 10)
    km.fit(X_scaled)
    labels = km.labels_
    silhouette_scores.append(silhouette_score(X_scaled, labels))

#visualization
fig_sil, ax_sil = plt.subplots(figsize=(8, 6))
ax_sil.plot(ks, silhouette_scores, marker="o")
ax_sil.set_xlabel("Number of Clusters (k)")
ax_sil.set_ylabel("Silhouette Score")
ax_sil.set_title("Silhouette Score Diagnostic Across k")
ax_sil.grid(True)
st.pyplot(fig_sil)
st.write ("Information: What the silhouette score does is score from a range of -1 to +1, how well a data point fits in its own clusters in comparison to other clusters. For example, a score of -+1 means a data point is tightly within its own cluster, -1 means a data point is closer to another cluster than its own, and 0 means that it's not quite in its own cluster but is also not in another cluster. ")

#k-means plot
fig_km, ax_km = plt.subplots(figsize=(8, 6))
for cluster_label in np.unique(clusters):
    indices = np.where(clusters == cluster_label)
    ax.xm.scatter(X_pca[indices, 0], X_pca[indices, 1],
                alpha=0.7, edgecolor='k', s=60, label=f'Cluster {cluster_label}')
ax_km.set_xlabel('Principal Component 1')
ax_km.set_ylabel('Principal Component 2')
ax_km.set_title('True Labels: 2D PCA Projection')
ax_km.legend(loc='best')
ax_km.grid(True)
st.pyplot(fig_km)
st.write("Information: This shows the clusters in 2D form! ")


#Part 5: Hierarchial Clustering

st.header("Hierarchical Clustering")
st.sidebar.header("Settings for Hierarchical Clustering")
h_k = st.sidebar.slider("Hierarchical: Number of clusters", min_value=2, max_value=10, value=3)


Z = linkage(X_scaled[:100], method = "ward")


fig_dend, ax_dend = plt.subplots(figsize = (10, 4))
dendrogram(Z,truncate_mode="lastp", p=20, ax=ax_dend)
           #labels = country_names.tolist())
ax_dend.set.title("Hierarchical Clustering Dendrogram")
ax_dend.set.xlabel("Cluster Size")
ax_dend.set.ylabel("Distance")
plt.xticks(rotation=90, fontsize=6)
st.pyplot(fig_dend)
st.write("Information: Dendrograms are diagrams that look very similar to trees that shows the hierarchial relationship between objects, or in simple terms, how similar or different the object are  ")

#agglomerativeclustering
agg = AgglomerativeClustering(n_clusters = h_k, linkage = "ward")
cluster_labels = agg.fit_predict(X_scaled)

fig_agg, ax_agg = plt.subplots=(10, 7)
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='inferno', s=60, edgecolor='k', alpha=0.7)
ax_agg.set_xlabel('Principal Component 1')
ax_agg.set_ylabel('Principal Component 2')
ax_agg.set_title('Agglomerative Clustering on Dataset of Selection (via PCA)')
ax_agg.legend(*scatter.legend_elements(), title="Clusters")
ax_agg.grid(True)
st.pyplot(fig_agg)
st.write("Information: These visualization display agglomerative clustering in action, as display by the data points via the principal components")


#Part 6: PCA
st.header("3.(PCA)")
st.sidebar.header("5. Settings for PCA Settings")
n_comp = st.sidebar.slider("PCA: Number of components", min_value=2, max_value=min(X_scaled.shape[1], 10), value=2)


pca = PCA(n_components=n_comp)
X_pca = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_ * 100

fig_pca, ax_pca = plt.subplots(figsize=(8, 6))
ax_pca.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='inferno', s=60, edgecolor='k', alpha=0.7)
ax_pca.set_xlabel(f"Principal Component 1 ({explained_variance[0]:.1f}% variance)")
ax_pca.set_ylabel(f"Principal Component 2 ({explained_variance[1]:.1f}% variance)")
ax_pca.set_title(f"2D PCA Projection ({n_comp} Components Total: {sum(explained_variance):.1f}% Variance)")
ax_pca.grid(True)
st.pyplot(fig_pca)
st.write("Information: This visualization shows the projection of the pca, or Principal Component Analysis, by looking at the two principle components ")
