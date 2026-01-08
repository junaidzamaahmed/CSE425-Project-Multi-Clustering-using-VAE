"""
Evaluation Module
Calculates clustering quality metrics and compares different approaches.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score, 
    calinski_harabasz_score, 
    davies_bouldin_score
)
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class ClusteringEvaluator:
    """
    Evaluates clustering quality using various metrics.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self.results = {}
    
    def evaluate_clustering(self, vectors: np.ndarray, labels: np.ndarray, 
                           method_name: str = "clustering") -> Dict[str, float]:
        """
        Evaluate clustering using multiple metrics.
        
        Args:
            vectors (np.ndarray): Feature vectors
            labels (np.ndarray): Cluster labels
            method_name (str): Name of the clustering method
            
        Returns:
            Dict[str, float]: Dictionary of metric scores
        """
        # Check if clustering is valid
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        
        # Remove noise points for DBSCAN (label -1)
        if -1 in labels:
            mask = labels != -1
            vectors_clean = vectors[mask]
            labels_clean = labels[mask]
            n_noise = np.sum(labels == -1)
        else:
            vectors_clean = vectors
            labels_clean = labels
            n_noise = 0
        
        # Check if we have enough clusters and samples
        if n_clusters < 2 or len(vectors_clean) < 2:
            print(f"Warning: {method_name} - Not enough clusters or samples for evaluation")
            return {
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'silhouette_score': np.nan,
                'calinski_harabasz_score': np.nan,
                'davies_bouldin_score': np.nan
            }
        
        # Calculate metrics
        results = {
            'method': method_name,
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'n_samples': len(vectors)
        }
        
        try:
            # Silhouette Score (range: [-1, 1], higher is better)
            # Measures how similar an object is to its own cluster compared to other clusters
            results['silhouette_score'] = silhouette_score(vectors_clean, labels_clean)
        except Exception as e:
            print(f"Warning: Could not calculate Silhouette Score for {method_name}: {e}")
            results['silhouette_score'] = np.nan
        
        try:
            # Calinski-Harabasz Index (range: [0, inf], higher is better)
            # Ratio of between-cluster dispersion to within-cluster dispersion
            results['calinski_harabasz_score'] = calinski_harabasz_score(vectors_clean, labels_clean)
        except Exception as e:
            print(f"Warning: Could not calculate Calinski-Harabasz Score for {method_name}: {e}")
            results['calinski_harabasz_score'] = np.nan
        
        try:
            # Davies-Bouldin Index (range: [0, inf], lower is better)
            # Average similarity measure of each cluster with its most similar cluster
            results['davies_bouldin_score'] = davies_bouldin_score(vectors_clean, labels_clean)
        except Exception as e:
            print(f"Warning: Could not calculate Davies-Bouldin Score for {method_name}: {e}")
            results['davies_bouldin_score'] = np.nan
        
        # Store results
        self.results[method_name] = results
        
        return results
    
    def print_results(self, method_name: str = None):
        """
        Print evaluation results.
        
        Args:
            method_name (str, optional): Specific method to print, or all if None
        """
        if method_name:
            if method_name not in self.results:
                print(f"No results found for method: {method_name}")
                return
            methods = [method_name]
        else:
            methods = list(self.results.keys())
        
        print("\n" + "=" * 80)
        print("CLUSTERING EVALUATION RESULTS")
        print("=" * 80)
        
        for method in methods:
            results = self.results[method]
            print(f"\n{results['method'].upper()}")
            print("-" * 80)
            print(f"  Number of clusters: {results['n_clusters']}")
            if results['n_noise'] > 0:
                print(f"  Noise points: {results['n_noise']}")
            print(f"  Number of samples: {results['n_samples']}")
            print(f"\n  Metrics:")
            print(f"    Silhouette Score:        {results['silhouette_score']:.4f}")
            print(f"    Calinski-Harabasz Score: {results['calinski_harabasz_score']:.2f}")
            print(f"    Davies-Bouldin Score:    {results['davies_bouldin_score']:.4f}")
            
            print(f"\n  Interpretation:")
            if not np.isnan(results['silhouette_score']):
                if results['silhouette_score'] > 0.5:
                    print(f"    ✓ Strong cluster structure (Silhouette > 0.5)")
                elif results['silhouette_score'] > 0.25:
                    print(f"    ≈ Moderate cluster structure (0.25 < Silhouette < 0.5)")
                else:
                    print(f"    ✗ Weak cluster structure (Silhouette < 0.25)")
        
        print("\n" + "=" * 80)
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get results as a pandas DataFrame.
        
        Returns:
            pd.DataFrame: Results in tabular format
        """
        if not self.results:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results).T
        df = df.reset_index(drop=True)
        
        return df
    
    def compare_methods(self, method_names: List[str] = None) -> pd.DataFrame:
        """
        Compare multiple clustering methods.
        
        Args:
            method_names (List[str], optional): Methods to compare, or all if None
            
        Returns:
            pd.DataFrame: Comparison table
        """
        if method_names is None:
            method_names = list(self.results.keys())
        
        comparison_data = []
        
        for method in method_names:
            if method in self.results:
                results = self.results[method]
                comparison_data.append({
                    'Method': results['method'],
                    'N_Clusters': results['n_clusters'],
                    'Silhouette': results['silhouette_score'],
                    'Calinski-Harabasz': results['calinski_harabasz_score'],
                    'Davies-Bouldin': results['davies_bouldin_score']
                })
        
        df = pd.DataFrame(comparison_data)
        
        return df
    
    def save_results(self, save_path: str):
        """
        Save evaluation results to CSV.
        
        Args:
            save_path (str): Path to save results
        """
        df = self.get_results_dataframe()
        df.to_csv(save_path, index=False)
        print(f"Results saved to: {save_path}")


def compare_vae_vs_pca(vae_vectors: np.ndarray, vae_labels: np.ndarray,
                       pca_vectors: np.ndarray, pca_labels: np.ndarray,
                       method_name: str = "clustering") -> pd.DataFrame:
    """
    Compare VAE-based clustering with PCA baseline.
    
    Args:
        vae_vectors (np.ndarray): VAE latent vectors
        vae_labels (np.ndarray): VAE clustering labels
        pca_vectors (np.ndarray): PCA vectors
        pca_labels (np.ndarray): PCA clustering labels
        method_name (str): Name of clustering method
        
    Returns:
        pd.DataFrame: Comparison results
    """
    evaluator = ClusteringEvaluator()
    
    # Evaluate VAE
    vae_results = evaluator.evaluate_clustering(
        vae_vectors, vae_labels, 
        method_name=f"VAE + {method_name}"
    )
    
    # Evaluate PCA
    pca_results = evaluator.evaluate_clustering(
        pca_vectors, pca_labels,
        method_name=f"PCA + {method_name}"
    )
    
    # Create comparison
    comparison = pd.DataFrame([
        {
            'Approach': 'VAE',
            'Method': method_name,
            'N_Clusters': vae_results['n_clusters'],
            'Silhouette': vae_results['silhouette_score'],
            'Calinski-Harabasz': vae_results['calinski_harabasz_score'],
            'Davies-Bouldin': vae_results['davies_bouldin_score']
        },
        {
            'Approach': 'PCA',
            'Method': method_name,
            'N_Clusters': pca_results['n_clusters'],
            'Silhouette': pca_results['silhouette_score'],
            'Calinski-Harabasz': pca_results['calinski_harabasz_score'],
            'Davies-Bouldin': pca_results['davies_bouldin_score']
        }
    ])
    
    # Calculate improvements
    if not np.isnan(vae_results['silhouette_score']) and not np.isnan(pca_results['silhouette_score']):
        improvement = {
            'Silhouette': ((vae_results['silhouette_score'] - pca_results['silhouette_score']) / 
                          abs(pca_results['silhouette_score']) * 100),
            'Calinski-Harabasz': ((vae_results['calinski_harabasz_score'] - pca_results['calinski_harabasz_score']) /
                                 pca_results['calinski_harabasz_score'] * 100),
            'Davies-Bouldin': ((pca_results['davies_bouldin_score'] - vae_results['davies_bouldin_score']) /
                              pca_results['davies_bouldin_score'] * 100)  # Inverted because lower is better
        }
        
        print(f"\n{method_name.upper()} - VAE vs PCA Comparison:")
        print("-" * 60)
        for metric, change in improvement.items():
            direction = "improvement" if change > 0 else "decrease"
            print(f"  {metric}: {abs(change):.2f}% {direction}")
    
    return comparison


def generate_evaluation_report(evaluator: ClusteringEvaluator, 
                               save_path: str = None) -> str:
    """
    Generate a comprehensive evaluation report.
    
    Args:
        evaluator (ClusteringEvaluator): Evaluator with results
        save_path (str, optional): Path to save report
        
    Returns:
        str: Report text
    """
    report = []
    report.append("=" * 80)
    report.append("CLUSTERING EVALUATION REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Get results DataFrame
    df = evaluator.get_results_dataframe()
    
    if df.empty:
        report.append("No evaluation results available.")
        return "\n".join(report)
    
    # Summary statistics
    report.append("SUMMARY")
    report.append("-" * 80)
    report.append(f"Total methods evaluated: {len(df)}")
    report.append("")
    
    # Detailed results
    report.append("DETAILED RESULTS")
    report.append("-" * 80)
    report.append(df.to_string(index=False))
    report.append("")
    
    # Best performing methods
    report.append("BEST PERFORMING METHODS")
    report.append("-" * 80)
    
    valid_df = df.dropna(subset=['silhouette_score'])
    
    if not valid_df.empty:
        best_silhouette = valid_df.loc[valid_df['silhouette_score'].idxmax()]
        best_calinski = valid_df.loc[valid_df['calinski_harabasz_score'].idxmax()]
        best_davies = valid_df.loc[valid_df['davies_bouldin_score'].idxmin()]  # Lower is better
        
        report.append(f"Best Silhouette Score: {best_silhouette['method']} ({best_silhouette['silhouette_score']:.4f})")
        report.append(f"Best Calinski-Harabasz: {best_calinski['method']} ({best_calinski['calinski_harabasz_score']:.2f})")
        report.append(f"Best Davies-Bouldin: {best_davies['method']} ({best_davies['davies_bouldin_score']:.4f})")
    
    report.append("")
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report_text)
        print(f"Report saved to: {save_path}")
    
    return report_text


if __name__ == "__main__":
    # Test evaluation with dummy data
    print("Testing evaluation module...")
    
    # Create dummy data
    n_samples = 500
    latent_dim = 64
    dummy_vectors = np.random.randn(n_samples, latent_dim)
    dummy_labels = np.random.randint(0, 5, n_samples)
    
    # Initialize evaluator
    evaluator = ClusteringEvaluator()
    
    # Evaluate
    results = evaluator.evaluate_clustering(dummy_vectors, dummy_labels, "test_method")
    
    # Print results
    evaluator.print_results()
    
    # Get DataFrame
    df = evaluator.get_results_dataframe()
    print("\nResults DataFrame:")
    print(df)
    
    print("\nEvaluation module test completed!")
