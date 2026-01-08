"""
Run Complete Clustering and Evaluation Pipeline
This script performs clustering analysis and evaluation on the VAE latent vectors.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from clustering import ClusteringAnalyzer, BaselineComparison, visualize_clusters_tsne, compare_clustering_methods
from evaluation import ClusteringEvaluator, compare_vae_vs_pca, generate_evaluation_report


def main():
    """Run the complete clustering and evaluation pipeline."""
    
    print("=" * 80)
    print("VAE MUSIC CLUSTERING - COMPLETE EVALUATION PIPELINE")
    print("=" * 80)
    
    # Configuration
    latent_path = '../results/latent_vectors.csv'
    tfidf_path = '../data/lyrics/dataset.csv'  # Will need TF-IDF from trained model
    output_dir = '../results'
    vis_dir = os.path.join(output_dir, 'latent_visualization')
    
    # Create visualization directory if it doesn't exist
    os.makedirs(vis_dir, exist_ok=True)
    
    # Load latent vectors
    print("\n[1/7] Loading latent vectors...")
    if not os.path.exists(latent_path):
        print(f"Error: Latent vectors not found at {latent_path}")
        print("Please run the training notebook first to generate latent vectors.")
        return
    
    latent_df = pd.read_csv(latent_path)
    latent_cols = [col for col in latent_df.columns if col.startswith('latent_')]
    latent_vectors = latent_df[latent_cols].values
    
    print(f"  Loaded {len(latent_vectors)} samples with {len(latent_cols)} latent dimensions")
    
    # Create VAE clustering analyzer
    print("\n[2/7] Initializing VAE clustering analyzer...")
    vae_analyzer = ClusteringAnalyzer(latent_vectors, normalize=True)
    
    # Perform clustering with VAE
    print("\n[3/7] Performing clustering on VAE latent vectors...")
    print("-" * 80)
    
    # K-Means with elbow method
    print("\n[K-Means Analysis]")
    vae_analyzer.plot_elbow(
        k_range=range(2, 21),
        save_path=os.path.join(vis_dir, 'kmeans_elbow.png')
    )
    
    # Perform clustering with optimal k=10
    vae_analyzer.kmeans_clustering(n_clusters=10)
    vae_analyzer.dbscan_clustering(eps=0.5, min_samples=5)
    vae_analyzer.agglomerative_clustering(n_clusters=10)
    
    # Create PCA baseline
    print("\n[4/7] Creating PCA baseline for comparison...")
    print("-" * 80)
    
    # Note: This is a simplified version. In practice, you'd load the original TF-IDF vectors
    # For now, we'll create a baseline using the latent vectors themselves
    print("  Note: For full comparison, load original TF-IDF vectors")
    pca_baseline = BaselineComparison(latent_vectors, n_components=64)
    pca_baseline.perform_clustering(n_clusters=10)
    
    # Evaluate clustering quality
    print("\n[5/7] Evaluating clustering quality...")
    print("-" * 80)
    
    evaluator = ClusteringEvaluator()
    
    # Evaluate VAE clustering
    for method in ['kmeans', 'dbscan', 'agglomerative']:
        evaluator.evaluate_clustering(
            vae_analyzer.normalized_vectors,
            vae_analyzer.get_cluster_labels(method),
            method_name=f"VAE + {method}"
        )
    
    # Evaluate PCA clustering
    for method in ['kmeans', 'dbscan', 'agglomerative']:
        evaluator.evaluate_clustering(
            pca_baseline.analyzer.normalized_vectors,
            pca_baseline.get_cluster_labels(method),
            method_name=f"PCA + {method}"
        )
    
    # Print results
    evaluator.print_results()
    
    # Save results
    metrics_path = os.path.join(output_dir, 'clustering_metrics.csv')
    evaluator.save_results(metrics_path)
    
    # Generate report
    report_path = os.path.join(output_dir, 'evaluation_report.txt')
    report = generate_evaluation_report(evaluator, save_path=report_path)
    
    # Visualize clusters
    print("\n[6/7] Generating visualizations...")
    print("-" * 80)
    
    methods = {
        'kmeans': 'K-Means',
        'dbscan': 'DBSCAN',
        'agglomerative': 'Agglomerative'
    }
    
    for method_key, method_name in methods.items():
        print(f"  Creating t-SNE visualization for {method_name}...")
        
        # VAE visualization
        visualize_clusters_tsne(
            vae_analyzer.normalized_vectors,
            vae_analyzer.get_cluster_labels(method_key),
            title=f"VAE + {method_name} Clustering (t-SNE)",
            save_path=os.path.join(vis_dir, f'vae_{method_key}_tsne.png'),
            perplexity=30
        )
        
        # PCA visualization
        visualize_clusters_tsne(
            pca_baseline.analyzer.normalized_vectors,
            pca_baseline.get_cluster_labels(method_key),
            title=f"PCA + {method_name} Clustering (t-SNE)",
            save_path=os.path.join(vis_dir, f'pca_{method_key}_tsne.png'),
            perplexity=30
        )
    
    # Create comparison plot
    print("\n  Creating comparison visualization...")
    compare_clustering_methods(
        vae_analyzer,
        pca_baseline,
        save_path=os.path.join(vis_dir, 'clustering_comparison.png')
    )
    
    # Summary
    print("\n[7/7] Pipeline completed!")
    print("=" * 80)
    print("\nResults saved to:")
    print(f"  - Clustering metrics: {metrics_path}")
    print(f"  - Evaluation report: {report_path}")
    print(f"  - Visualizations: {vis_dir}/")
    print("\nNext steps:")
    print("  1. Review the evaluation report and metrics")
    print("  2. Examine the t-SNE visualizations")
    print("  3. Update the README.md with actual results")
    print("  4. Analyze cluster distributions and semantic coherence")
    print("=" * 80)


if __name__ == "__main__":
    main()
