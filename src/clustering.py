"""
Clustering Module
Performs various clustering algorithms on latent vectors from VAE.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class ClusteringAnalyzer:
    """
    Performs clustering analysis on latent representations.
    """
    
    def __init__(self, latent_vectors: np.ndarray, normalize: bool = True):
        """
        Initialize clustering analyzer.
        
        Args:
            latent_vectors (np.ndarray): Latent vectors from VAE
            normalize (bool): Whether to normalize vectors before clustering
        """
        self.latent_vectors = latent_vectors
        
        if normalize:
            self.scaler = StandardScaler()
            self.normalized_vectors = self.scaler.fit_transform(latent_vectors)
        else:
            self.normalized_vectors = latent_vectors
            self.scaler = None
        
        self.cluster_labels = {}
        self.cluster_models = {}
    
    def kmeans_clustering(self, n_clusters: int = 10, random_state: int = 42):
        """
        Perform K-Means clustering.
        
        Args:
            n_clusters (int): Number of clusters
            random_state (int): Random seed
            
        Returns:
            np.ndarray: Cluster labels
        """
        print(f"Performing K-Means clustering with {n_clusters} clusters...")
        
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
            max_iter=300
        )
        
        labels = kmeans.fit_predict(self.normalized_vectors)
        
        self.cluster_labels['kmeans'] = labels
        self.cluster_models['kmeans'] = kmeans
        
        print(f"K-Means completed. Cluster distribution:")
        unique, counts = np.unique(labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            print(f"  Cluster {cluster}: {count} samples ({count/len(labels)*100:.1f}%)")
        
        return labels
    
    def dbscan_clustering(self, eps: float = 0.5, min_samples: int = 5):
        """
        Perform DBSCAN clustering.
        
        Args:
            eps (float): Maximum distance between samples
            min_samples (int): Minimum samples in a neighborhood
            
        Returns:
            np.ndarray: Cluster labels
        """
        print(f"Performing DBSCAN clustering (eps={eps}, min_samples={min_samples})...")
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(self.normalized_vectors)
        
        self.cluster_labels['dbscan'] = labels
        self.cluster_models['dbscan'] = dbscan
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        print(f"DBSCAN completed. Found {n_clusters} clusters and {n_noise} noise points.")
        print(f"Cluster distribution:")
        unique, counts = np.unique(labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            if cluster == -1:
                print(f"  Noise: {count} samples ({count/len(labels)*100:.1f}%)")
            else:
                print(f"  Cluster {cluster}: {count} samples ({count/len(labels)*100:.1f}%)")
        
        return labels
    
    def agglomerative_clustering(self, n_clusters: int = 10, linkage: str = 'ward'):
        """
        Perform Agglomerative (Hierarchical) clustering.
        
        Args:
            n_clusters (int): Number of clusters
            linkage (str): Linkage criterion ('ward', 'complete', 'average', 'single')
            
        Returns:
            np.ndarray: Cluster labels
        """
        print(f"Performing Agglomerative clustering with {n_clusters} clusters ({linkage} linkage)...")
        
        agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
        labels = agg.fit_predict(self.normalized_vectors)
        
        self.cluster_labels['agglomerative'] = labels
        self.cluster_models['agglomerative'] = agg
        
        print(f"Agglomerative clustering completed. Cluster distribution:")
        unique, counts = np.unique(labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            print(f"  Cluster {cluster}: {count} samples ({count/len(labels)*100:.1f}%)")
        
        return labels
    
    def elbow_method(self, k_range: range = range(2, 21), random_state: int = 42):
        """
        Determine optimal number of clusters using elbow method.
        
        Args:
            k_range (range): Range of k values to try
            random_state (int): Random seed
            
        Returns:
            Tuple[list, list]: (k_values, inertias)
        """
        print("Computing elbow curve...")
        
        inertias = []
        k_values = list(k_range)
        
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            kmeans.fit(self.normalized_vectors)
            inertias.append(kmeans.inertia_)
        
        return k_values, inertias
    
    def plot_elbow(self, k_range: range = range(2, 21), save_path: str = None):
        """
        Plot elbow curve for K-Means.
        
        Args:
            k_range (range): Range of k values to try
            save_path (str, optional): Path to save plot
        """
        k_values, inertias = self.elbow_method(k_range)
        
        plt.figure(figsize=(10, 6))
        plt.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Number of Clusters (k)', fontsize=12)
        plt.ylabel('Inertia (Within-cluster sum of squares)', fontsize=12)
        plt.title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(k_values)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Elbow plot saved to: {save_path}")
        
        plt.show()
    
    def get_cluster_labels(self, method: str) -> np.ndarray:
        """
        Get cluster labels for a specific method.
        
        Args:
            method (str): Clustering method ('kmeans', 'dbscan', 'agglomerative')
            
        Returns:
            np.ndarray: Cluster labels
        """
        if method not in self.cluster_labels:
            raise ValueError(f"Method '{method}' not found. Available: {list(self.cluster_labels.keys())}")
        
        return self.cluster_labels[method]


class BaselineComparison:
    """
    Compare VAE-based clustering with PCA baseline.
    """
    
    def __init__(self, tfidf_vectors: np.ndarray, n_components: int = 64):
        """
        Initialize baseline comparison.
        
        Args:
            tfidf_vectors (np.ndarray): Original TF-IDF vectors
            n_components (int): Number of PCA components
        """
        print(f"Creating PCA baseline with {n_components} components...")
        
        self.tfidf_vectors = tfidf_vectors
        self.n_components = n_components
        
        # Apply PCA
        self.pca = PCA(n_components=n_components, random_state=42)
        self.pca_vectors = self.pca.fit_transform(tfidf_vectors)
        
        explained_var = np.sum(self.pca.explained_variance_ratio_) * 100
        print(f"PCA explained variance: {explained_var:.2f}%")
        
        # Create clustering analyzer for PCA
        self.analyzer = ClusteringAnalyzer(self.pca_vectors, normalize=True)
    
    def perform_clustering(self, n_clusters: int = 10):
        """
        Perform clustering on PCA vectors.
        
        Args:
            n_clusters (int): Number of clusters
        """
        self.analyzer.kmeans_clustering(n_clusters)
        self.analyzer.dbscan_clustering()
        self.analyzer.agglomerative_clustering(n_clusters)
    
    def get_cluster_labels(self, method: str) -> np.ndarray:
        """Get cluster labels for a specific method."""
        return self.analyzer.get_cluster_labels(method)


def visualize_clusters_tsne(vectors: np.ndarray, labels: np.ndarray, 
                            title: str = "Cluster Visualization (t-SNE)",
                            save_path: str = None, perplexity: int = 30):
    """
    Visualize clusters using t-SNE dimensionality reduction.
    
    Args:
        vectors (np.ndarray): High-dimensional vectors
        labels (np.ndarray): Cluster labels
        title (str): Plot title
        save_path (str, optional): Path to save plot
        perplexity (int): t-SNE perplexity parameter
    """
    print(f"Computing t-SNE projection (perplexity={perplexity})...")
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
    vectors_2d = tsne.fit_transform(vectors)
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    # Get unique labels
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    # Use a colormap
    colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label == -1:
            # Noise points (for DBSCAN)
            plt.scatter(vectors_2d[mask, 0], vectors_2d[mask, 1],
                       c='gray', label='Noise', alpha=0.3, s=20)
        else:
            plt.scatter(vectors_2d[mask, 0], vectors_2d[mask, 1],
                       c=[colors[i]], label=f'Cluster {label}', alpha=0.6, s=30)
    
    plt.xlabel('t-SNE Component 1', fontsize=12)
    plt.ylabel('t-SNE Component 2', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    
    # Add legend (limit to reasonable number of items)
    if n_clusters <= 15:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()


def compare_clustering_methods(vae_analyzer: ClusteringAnalyzer, 
                               pca_baseline: BaselineComparison,
                               save_path: str = None):
    """
    Create comparison visualization of different clustering methods.
    
    Args:
        vae_analyzer (ClusteringAnalyzer): VAE-based clustering analyzer
        pca_baseline (BaselineComparison): PCA baseline comparison
        save_path (str, optional): Path to save plot
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Clustering Comparison: VAE vs PCA Baseline', fontsize=16, fontweight='bold')
    
    methods = ['kmeans', 'dbscan', 'agglomerative']
    titles = ['K-Means', 'DBSCAN', 'Agglomerative']
    
    for idx, (method, title) in enumerate(zip(methods, titles)):
        # VAE
        if method in vae_analyzer.cluster_labels:
            vae_labels = vae_analyzer.cluster_labels[method]
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            vae_2d = tsne.fit_transform(vae_analyzer.normalized_vectors[:1000])  # Subsample for speed
            
            unique_labels = np.unique(vae_labels[:1000])
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = vae_labels[:1000] == label
                axes[0, idx].scatter(vae_2d[mask, 0], vae_2d[mask, 1], 
                                    c=[colors[i]], alpha=0.6, s=20)
            
            axes[0, idx].set_title(f'VAE + {title}', fontweight='bold')
            axes[0, idx].grid(True, alpha=0.3)
        
        # PCA
        if method in pca_baseline.analyzer.cluster_labels:
            pca_labels = pca_baseline.analyzer.cluster_labels[method]
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            pca_2d = tsne.fit_transform(pca_baseline.analyzer.normalized_vectors[:1000])
            
            unique_labels = np.unique(pca_labels[:1000])
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = pca_labels[:1000] == label
                axes[1, idx].scatter(pca_2d[mask, 0], pca_2d[mask, 1],
                                    c=[colors[i]], alpha=0.6, s=20)
            
            axes[1, idx].set_title(f'PCA + {title}', fontweight='bold')
            axes[1, idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test clustering with dummy data
    print("Testing clustering module...")
    
    # Create dummy latent vectors
    n_samples = 500
    latent_dim = 64
    dummy_vectors = np.random.randn(n_samples, latent_dim)
    
    # Initialize analyzer
    analyzer = ClusteringAnalyzer(dummy_vectors)
    
    # Perform clustering
    analyzer.kmeans_clustering(n_clusters=5)
    analyzer.dbscan_clustering(eps=2.0, min_samples=10)
    analyzer.agglomerative_clustering(n_clusters=5)
    
    # Plot elbow
    analyzer.plot_elbow(k_range=range(2, 11))
    
    print("\nClustering module test completed!")
