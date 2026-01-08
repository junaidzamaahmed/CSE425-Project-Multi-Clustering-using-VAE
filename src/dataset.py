"""
Dataset Module for Lyrics Processing
Handles loading, preprocessing, and vectorization of lyrics data using TF-IDF.
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class LyricsPreprocessor:
    """
    Handles text preprocessing and TF-IDF vectorization for lyrics data.
    """
    
    def __init__(self, max_features=5000):
        """
        Initialize the preprocessor with TF-IDF vectorizer.
        
        Args:
            max_features (int): Maximum number of features for TF-IDF vectorization
        """
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2),  # Use unigrams and bigrams
            min_df=2,  # Ignore terms that appear in less than 2 documents
            max_df=0.95  # Ignore terms that appear in more than 95% of documents
        )
        self.scaler = StandardScaler()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """
        Clean and preprocess text data.
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove stopwords
        words = text.split()
        words = [word for word in words if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(words)
    
    def fit_transform(self, texts):
        """
        Fit the vectorizer and transform texts to TF-IDF vectors.
        
        Args:
            texts (list or pd.Series): Collection of text documents
            
        Returns:
            np.ndarray: TF-IDF matrix (scaled)
        """
        # Clean all texts
        cleaned_texts = [self.clean_text(text) for text in texts]
        
        # Fit and transform with TF-IDF
        tfidf_matrix = self.vectorizer.fit_transform(cleaned_texts).toarray()
        
        # Scale the TF-IDF features
        tfidf_scaled = self.scaler.fit_transform(tfidf_matrix)
        
        return tfidf_scaled
    
    def transform(self, texts):
        """
        Transform texts to TF-IDF vectors using fitted vectorizer.
        
        Args:
            texts (list or pd.Series): Collection of text documents
            
        Returns:
            np.ndarray: TF-IDF matrix (scaled)
        """
        # Clean all texts
        cleaned_texts = [self.clean_text(text) for text in texts]
        
        # Transform with fitted vectorizer
        tfidf_matrix = self.vectorizer.transform(cleaned_texts).toarray()
        
        # Scale using fitted scaler
        tfidf_scaled = self.scaler.transform(tfidf_matrix)
        
        return tfidf_scaled


class LyricsDataset(Dataset):
    """
    PyTorch Dataset for lyrics data with TF-IDF vectors.
    """
    
    def __init__(self, tfidf_vectors, metadata=None):
        """
        Initialize the dataset.
        
        Args:
            tfidf_vectors (np.ndarray): TF-IDF feature vectors
            metadata (pd.DataFrame, optional): Original metadata (artist, song, etc.)
        """
        self.tfidf_vectors = torch.FloatTensor(tfidf_vectors)
        self.metadata = metadata
        
    def __len__(self):
        return len(self.tfidf_vectors)
    
    def __getitem__(self, idx):
        return self.tfidf_vectors[idx]


def load_lyrics_data(csv_path, max_features=5000, test_split=0.2, random_state=42):
    """
    Load and preprocess lyrics data from CSV file.
    
    Args:
        csv_path (str): Path to the CSV file
        max_features (int): Maximum number of TF-IDF features
        test_split (float): Proportion of data to use for testing
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (train_dataset, test_dataset, preprocessor, metadata_df)
    """
    # Load the CSV file
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check for required columns
    if 'text' not in df.columns:
        raise ValueError("CSV must contain a 'text' column with lyrics")
    
    # Remove rows with missing lyrics
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.strip() != '']
    
    print(f"Dataset shape after removing empty lyrics: {df.shape}")
    
    # Initialize preprocessor
    preprocessor = LyricsPreprocessor(max_features=max_features)
    
    # Fit and transform the text data
    print("Preprocessing and vectorizing text...")
    tfidf_vectors = preprocessor.fit_transform(df['text'])
    
    print(f"TF-IDF matrix shape: {tfidf_vectors.shape}")
    
    # Split into train and test sets
    n_samples = len(tfidf_vectors)
    n_test = int(n_samples * test_split)
    
    # Shuffle indices
    np.random.seed(random_state)
    indices = np.random.permutation(n_samples)
    
    train_indices = indices[n_test:]
    test_indices = indices[:n_test]
    
    # Create datasets
    train_dataset = LyricsDataset(
        tfidf_vectors[train_indices],
        metadata=df.iloc[train_indices].reset_index(drop=True)
    )
    
    test_dataset = LyricsDataset(
        tfidf_vectors[test_indices],
        metadata=df.iloc[test_indices].reset_index(drop=True)
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_dataset, test_dataset, preprocessor, df


def create_data_loaders(train_dataset, test_dataset, batch_size=64, num_workers=0):
    """
    Create PyTorch DataLoader objects for training and testing.
    
    Args:
        train_dataset (LyricsDataset): Training dataset
        test_dataset (LyricsDataset): Test dataset
        batch_size (int): Batch size for training
        num_workers (int): Number of worker processes for data loading
        
    Returns:
        tuple: (train_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    # Test the dataset loading
    csv_path = "data/lyrics/dataset.csv"
    
    train_dataset, test_dataset, preprocessor, df = load_lyrics_data(
        csv_path,
        max_features=5000,
        test_split=0.2
    )
    
    train_loader, test_loader = create_data_loaders(
        train_dataset,
        test_dataset,
        batch_size=64
    )
    
    # Test loading a batch
    for batch in train_loader:
        print(f"Batch shape: {batch.shape}")
        print(f"Batch dtype: {batch.dtype}")
        break
