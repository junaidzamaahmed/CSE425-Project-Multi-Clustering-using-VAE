# Quick Start Guide

This guide provides step-by-step instructions to get your VAE music clustering project up and running.

## Prerequisites

- Python 3.8 or higher installed
- 4GB+ RAM recommended
- CUDA-compatible GPU (optional, for faster training)

## Step-by-Step Setup

### 1. Install Dependencies

Open a terminal in the project root directory and run:

```bash
pip install -r requirements.txt
```

This will install all required packages including PyTorch, scikit-learn, pandas, matplotlib, and NLTK.

### 2. Download NLTK Data

The first time you run the code, NLTK will automatically download required data (stopwords). Alternatively, you can manually download it:

```python
import nltk
nltk.download('stopwords')
```

### 3. Dataset

Use the existing dataset or place your new lyrics dataset at: `data/lyrics/dataset.csv`

**Required format:**

```csv
artist,song,link,text
"Artist Name","Song Title","https://...",  "Song lyrics here..."
```

**Required columns:**

- `text` (required): The song lyrics
- `artist`, `song`, `link` (optional): Metadata for reference

### 4. Train the VAE Model

Open the Jupyter notebook:

```bash
jupyter notebook notebooks/exploratory.ipynb
```

**Or** if using VS Code:

- Open `notebooks/exploratory.ipynb`
- Select a Python kernel
- Run all cells (Ctrl+Shift+Enter or click "Run All")

The notebook will:

- ✓ Load and preprocess lyrics (TF-IDF vectorization)
- ✓ Train the VAE model for 50 epochs (~5-15 minutes depending on dataset size)
- ✓ Save trained model to `results/vae_model.pth`
- ✓ Extract latent vectors to `results/latent_vectors.csv`
- ✓ Generate training loss plots

### 5. Run Clustering and Evaluation

After training completes, run the clustering pipeline:

```bash
cd notebooks
python run_clustering.py
```

This script will:

- ✓ Load the latent vectors
- ✓ Perform K-Means, DBSCAN, and Agglomerative clustering
- ✓ Create PCA baseline for comparison
- ✓ Calculate evaluation metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin)
- ✓ Generate t-SNE visualizations
- ✓ Save results to `results/clustering_metrics.csv`

### 6. View Results

Check the following files:

**Metrics and Reports:**

- `results/clustering_metrics.csv` - Numerical evaluation results
- `results/evaluation_report.txt` - Comprehensive text report

**Visualizations:**

- `results/training_loss.png` - VAE training curves
- `results/latent_visualization/vae_kmeans_tsne.png` - K-Means clustering
- `results/latent_visualization/vae_dbscan_tsne.png` - DBSCAN clustering
- `results/latent_visualization/vae_agglomerative_tsne.png` - Hierarchical clustering
- `results/latent_visualization/clustering_comparison.png` - VAE vs PCA comparison

## What to Expect

**Training Time:**

- Small dataset (< 1000 songs): 2-5 minutes
- Medium dataset (1000-10000 songs): 10-30 minutes
- Large dataset (> 10000 songs): 30-60 minutes

**Typical Results:**

- Silhouette Score: 0.15 - 0.45 (higher is better)
- VAE should outperform PCA by
- K-Means typically performs best
- DBSCAN may find 5-15 clusters + noise points

## Project Structure Reference

```
CSE425 Project - Music Latent Representation/
│
├── README.md              # Main project report (NeurIPS style)
├── QUICKSTART.md          # This file
├── requirements.txt       # Python dependencies
│
├── data/
│   └── lyrics/
│       └── dataset.csv    # Lyrics dataset
│
├── notebooks/
│   ├── exploratory.ipynb  # Main training notebook (run first)
│   └── run_clustering.py  # Clustering pipeline (run second)
│
├── src/
│   ├── dataset.py         # Data loading and TF-IDF preprocessing
│   ├── vae.py            # VAE model architecture
│   ├── clustering.py     # Clustering algorithms
│   └── evaluation.py     # Evaluation metrics
│
└── results/              # Auto-generated output folder
    ├── vae_model.pth
    ├── latent_vectors.csv
    ├── clustering_metrics.csv
    ├── training_loss.png
    └── latent_visualization/
```

**Happy Clustering! 🎵📊**
